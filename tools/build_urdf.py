"""Compile the self-contained Agibot G1 (120s) + Ruiyan RY-H5 URDF package.

Reads G1 base kinematics, inertias, and visual meshes directly from
raw_sources/agibot_g1_120s/robot.usda, mounts both RY-H5 hands using
spec/assembly.yaml + raw_sources/ry_h5_0615/{0615L,0615R}.urdf + 42 official STLs,
and attaches calibrated camera optical frames from spec/cameras.yaml.

All referenced meshes live under compiled/urdf/meshes/ with relative paths so
compiled/urdf/ is 100% portable across ROS 2, Pinocchio, MuJoCo, Genesis, and Drake.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from tools.build_usd import _canonical_hand_name, _parse_palm_visuals, _parse_reference_hand
    from tools.common import (
        REPO_ROOT,
        camera_local_pose_opencv,
        load_specs,
        resolve_repo_path,
        rpy_xyz_from_matrix,
        sha256_file,
    )
except ImportError:
    from build_usd import _canonical_hand_name, _parse_palm_visuals, _parse_reference_hand
    from common import (
        REPO_ROOT,
        camera_local_pose_opencv,
        load_specs,
        resolve_repo_path,
        rpy_xyz_from_matrix,
        sha256_file,
    )


def _fmt(vals: list[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.12g}" for v in vals)


def _write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = vertices[faces].astype(np.float32)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12)).astype(np.float32)

    header = b"agibot-g1-ryh5-embodiment binary STL".ljust(80, b"\x00")
    records = np.zeros(
        len(tris),
        dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")],
    )
    records["n"] = normals
    records["v"] = tris
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        f.write(records.tobytes())


def _triangulate(counts, indices) -> np.ndarray:
    faces = []
    cursor = 0
    for count in counts:
        poly = indices[cursor : cursor + count]
        cursor += count
        for i in range(1, count - 1):
            faces.append((int(poly[0]), int(poly[i]), int(poly[i + 1])))
    return np.asarray(faces, dtype=np.int32)


def _extract_g1_base_from_usd(base_usd: Path, assembly: dict[str, Any], g1_mesh_dir: Path) -> tuple[list[dict], list[dict]]:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(base_usd))
    if stage is None:
        raise RuntimeError(f"Failed to open {base_usd}")
    stage.Load()
    cache = UsdGeom.XformCache()

    deactivated_prims = set(assembly["deactivated_base_prims"])
    deactivated_joints = set(assembly["deactivated_base_joints"])
    arm_limits = {**assembly["arm_joints"]["left"], **assembly["arm_joints"]["right"]}

    g1_root = stage.GetPrimAtPath("/G1")
    body_mats: dict[str, np.ndarray] = {}
    body_prims: dict[str, Any] = {}
    for ch in g1_root.GetChildren():
        name = ch.GetName()
        if name in deactivated_prims or not ch.IsActive():
            continue
        if ch.HasAPI(UsdPhysics.RigidBodyAPI):
            body_mats[name] = np.asarray(cache.GetLocalToWorldTransform(ch), dtype=np.float64)
            body_prims[name] = ch

    # Collect visual meshes per active G1 link in that link's local frame.
    link_meshes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for prim in Usd.PrimRange(g1_root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if not path.startswith("/G1/"):
            continue
        segs = path.split("/")
        if len(segs) < 3 or segs[2] not in body_mats:
            continue
        low = path.lower()
        if "/collisions" in low or "collision" in low:
            continue
        mesh = UsdGeom.Mesh(prim)
        purpose = mesh.GetPurposeAttr()
        if purpose and purpose.Get() in ("guide", "proxy"):
            continue
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not indices:
            continue
        faces = _triangulate(counts, indices)
        if len(faces) == 0:
            continue
        pts_arr = np.asarray(pts, dtype=np.float64)
        m_mesh = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        inv_body = np.linalg.inv(body_mats[segs[2]])
        m_local = m_mesh @ inv_body
        pts_h = np.column_stack((pts_arr, np.ones(len(pts_arr), dtype=np.float64)))
        local_pts = (pts_h @ m_local)[:, :3].astype(np.float32)
        link_meshes.setdefault(segs[2], []).append((local_pts, faces))

    links_out: list[dict] = []
    for name, prim in sorted(body_prims.items()):
        mass = 0.05
        com = [0.0, 0.0, 0.0]
        diag = [1e-4, 1e-4, 1e-4]
        if prim.HasAPI(UsdPhysics.MassAPI):
            ma = UsdPhysics.MassAPI(prim)
            m_val = ma.GetMassAttr().Get()
            if m_val is not None:
                m_f = float(m_val)
                if math.isfinite(m_f) and m_f > 0.0:
                    mass = m_f
            c_val = ma.GetCenterOfMassAttr().Get()
            if c_val is not None:
                c_floats = [float(c_val[0]), float(c_val[1]), float(c_val[2])]
                if all(math.isfinite(x) for x in c_floats):
                    com = c_floats
            i_val = ma.GetDiagonalInertiaAttr().Get()
            if i_val is not None:
                i_floats = [float(i_val[0]), float(i_val[1]), float(i_val[2])]
                if all(math.isfinite(x) and x >= 0.0 for x in i_floats) and any(x > 0.0 for x in i_floats):
                    diag = [x if x > 0.0 else 1e-6 for x in i_floats]

        mesh_rel = None
        if name in link_meshes:
            all_v, all_f = [], []
            offset = 0
            for v, f in link_meshes[name]:
                all_v.append(v)
                all_f.append(f + offset)
                offset += len(v)
            stl_path = g1_mesh_dir / f"{name}.stl"
            _write_binary_stl(stl_path, np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0))
            mesh_rel = f"meshes/g1/{name}.stl"

        links_out.append(
            {
                "name": name,
                "mass": mass,
                "com": com,
                "diag_inertia": diag,
                "mesh_rel": mesh_rel,
            }
        )

    joints_out: list[dict] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        jname = prim.GetName()
        if jname in deactivated_joints or not prim.IsActive():
            continue
        j = UsdPhysics.Joint(prim)
        b0 = [str(p) for p in j.GetBody0Rel().GetTargets()]
        b1 = [str(p) for p in j.GetBody1Rel().GetTargets()]
        if not b0 or not b1:
            continue
        parent = b0[0].split("/")[-1]
        child = b1[0].split("/")[-1]
        if parent not in body_mats or child not in body_mats:
            continue

        # Exact relative transform at zero pose from USD local0/local1 (or body transforms).
        p0 = np.asarray(j.GetLocalPos0Attr().Get(), dtype=np.float64)
        q0 = j.GetLocalRot0Attr().Get()
        q0_xyzw = [float(q0.GetImaginary()[0]), float(q0.GetImaginary()[1]), float(q0.GetImaginary()[2]), float(q0.GetReal())]
        p1 = np.asarray(j.GetLocalPos1Attr().Get(), dtype=np.float64)
        q1 = j.GetLocalRot1Attr().Get()
        q1_xyzw = [float(q1.GetImaginary()[0]), float(q1.GetImaginary()[1]), float(q1.GetImaginary()[2]), float(q1.GetReal())]
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, :3] = Rotation.from_quat(q0_xyzw).as_matrix()
        T0[:3, 3] = p0
        T1 = np.eye(4, dtype=np.float64)
        T1[:3, :3] = Rotation.from_quat(q1_xyzw).as_matrix()
        T1[:3, 3] = p1
        T_rel = T0 @ np.linalg.inv(T1)

        axis_map = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
        if prim.IsA(UsdPhysics.PrismaticJoint):
            pj = UsdPhysics.PrismaticJoint(prim)
            jtype = "prismatic"
            axis_xyz = axis_map[str(pj.GetAxisAttr().Get())]
            lo = float(pj.GetLowerLimitAttr().Get())
            hi = float(pj.GetUpperLimitAttr().Get())
            effort, vel = 250.0, 1.0
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            rj = UsdPhysics.RevoluteJoint(prim)
            jtype = "revolute"
            axis_xyz = axis_map[str(rj.GetAxisAttr().Get())]
            if jname in arm_limits:
                lo = float(arm_limits[jname]["lower_rad"])
                hi = float(arm_limits[jname]["upper_rad"])
            else:
                lo = math.radians(float(rj.GetLowerLimitAttr().Get()))
                hi = math.radians(float(rj.GetUpperLimitAttr().Get()))
            effort, vel = 60.0, 3.141592653589793
        else:
            jtype = "fixed"
            axis_xyz = None
            lo = hi = effort = vel = None

        joints_out.append(
            {
                "name": jname,
                "type": jtype,
                "parent": parent,
                "child": child,
                "xyz": T_rel[:3, 3].tolist(),
                "rpy": rpy_xyz_from_matrix(T_rel[:3, :3]),
                "axis": axis_xyz,
                "lower": lo,
                "upper": hi,
                "effort": effort,
                "velocity": vel,
            }
        )
    return links_out, joints_out


def _add_origin(parent_el: ET.Element, xyz: list[float], rpy: list[float]) -> None:
    ET.SubElement(parent_el, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))


def _add_inertial(link_el: ET.Element, mass: float, com: list[float], diag: list[float]) -> None:
    iner = ET.SubElement(link_el, "inertial")
    _add_origin(iner, com, [0.0, 0.0, 0.0])
    ET.SubElement(iner, "mass", value=f"{float(mass):.12g}")
    ET.SubElement(
        iner,
        "inertia",
        ixx=f"{float(diag[0]):.12g}",
        ixy="0",
        ixz="0",
        iyy=f"{float(diag[1]):.12g}",
        iyz="0",
        izz=f"{float(diag[2]):.12g}",
    )


def _add_mesh_geom(link_el: ET.Element, tag: str, filename: str, rgba: str | None = None) -> None:
    el = ET.SubElement(link_el, tag)
    _add_origin(el, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    geom = ET.SubElement(el, "geometry")
    ET.SubElement(geom, "mesh", filename=filename)
    if tag == "visual" and rgba:
        mat = ET.SubElement(el, "material", name="mat_" + rgba.replace(" ", "_").replace(".", "p"))
        ET.SubElement(mat, "color", rgba=rgba)


def _add_joint_el(robot: ET.Element, j: dict[str, Any]) -> None:
    je = ET.SubElement(robot, "joint", name=j["name"], type=j["type"])
    ET.SubElement(je, "parent", link=j["parent"])
    ET.SubElement(je, "child", link=j["child"])
    _add_origin(je, j["xyz"], j["rpy"])
    if j["type"] in ("revolute", "prismatic"):
        ET.SubElement(je, "axis", xyz=_fmt(j["axis"]))
        ET.SubElement(
            je,
            "limit",
            lower=f"{float(j['lower']):.12g}",
            upper=f"{float(j['upper']):.12g}",
            effort=f"{float(j['effort']):.12g}",
            velocity=f"{float(j['velocity']):.12g}",
        )


def build_urdf(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build self-contained compiled/urdf/ directory from spec/*.yaml + raw_sources/."""
    assembly, cameras_spec, _ = load_specs(root)
    base_usd = resolve_repo_path(assembly["sources"]["g1_base_dir"], root) / "robot.usda"
    mesh_src = resolve_repo_path(assembly["sources"]["ryh5_meshes_dir"], root)
    cal_urdf = resolve_repo_path(assembly["sources"]["calibration_assembled_urdf"], root)
    urdf_out = resolve_repo_path(assembly["outputs"]["urdf_file"], root)
    urdf_dir = urdf_out.parent
    meshes_dir = urdf_dir / "meshes"

    if meshes_dir.exists():
        shutil.rmtree(meshes_dir)
    (meshes_dir / "g1").mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        shutil.copytree(mesh_src / side, meshes_dir / side)

    g1_links, g1_joints = _extract_g1_base_from_usd(base_usd, assembly, meshes_dir / "g1")

    robot = ET.Element("robot", name=assembly["embodiment_id"])

    # 1. G1 base links & joints (full articulated torso/head/arms at zero pose).
    for linfo in g1_links:
        le = ET.SubElement(robot, "link", name=linfo["name"])
        _add_inertial(le, linfo["mass"], linfo["com"], linfo["diag_inertia"])
        if linfo["mesh_rel"]:
            _add_mesh_geom(le, "visual", linfo["mesh_rel"], "0.82 0.85 0.89 1.0")
            _add_mesh_geom(le, "collision", linfo["mesh_rel"])
    for jinfo in g1_joints:
        _add_joint_el(robot, jinfo)

    # 2. Both RY-H5 hands mounted strictly from spec/assembly.yaml.
    actuated_hand_joints = 0
    for key, urdf_key in (("left_hand", "ryh5_left_urdf"), ("right_hand", "ryh5_right_urdf")):
        mcfg = assembly["mounts"][key]
        side = mcfg["side"]
        prefix = f"{side}_h5_"

        # Intermediate calibrated frames: arm_*_end_link -> *_tcp -> *_palm -> *_h5_base_link
        ET.SubElement(robot, "link", name=mcfg["tcp_frame"])
        _add_joint_el(
            robot,
            {
                "name": f"{side}_tcp_fixed",
                "type": "fixed",
                "parent": mcfg["parent_frame"],
                "child": mcfg["tcp_frame"],
                "xyz": mcfg["tcp_in_parent"]["xyz_m"],
                "rpy": mcfg["tcp_in_parent"]["rpy_rad"],
            },
        )

        palm_el = ET.SubElement(robot, "link", name=mcfg["palm_frame"])
        for geom in _parse_palm_visuals(cal_urdf, side):
            ve = ET.SubElement(palm_el, "visual")
            _add_origin(ve, geom["xyz"], geom["rpy"])
            ge = ET.SubElement(ve, "geometry")
            gtype = geom["type"]
            attrs = {k: v for k, v in geom.items() if k not in ("xyz", "rpy", "type")}
            ET.SubElement(ge, gtype, **attrs)
        _add_joint_el(
            robot,
            {
                "name": f"{side}_palm_fixed",
                "type": "fixed",
                "parent": mcfg["tcp_frame"],
                "child": mcfg["palm_frame"],
                "xyz": mcfg["palm_in_tcp"]["xyz_m"],
                "rpy": mcfg["palm_in_tcp"]["rpy_rad"],
            },
        )

        links, joints = _parse_reference_hand(
            resolve_repo_path(assembly["sources"][urdf_key], root), mesh_src, side
        )
        for lname, linfo in links.items():
            full_name = f"{prefix}{lname}"
            le = ET.SubElement(robot, "link", name=full_name)
            _add_inertial(le, linfo["mass"], linfo["com"], linfo["diag_inertia"])
            rel_mesh = f"meshes/{side}/{linfo['mesh_path'].name}"
            _add_mesh_geom(le, "visual", rel_mesh, "0.22 0.25 0.30 1.0" if lname == "base_link" else "0.78 0.81 0.86 1.0")
            _add_mesh_geom(le, "collision", rel_mesh)

        _add_joint_el(
            robot,
            {
                "name": mcfg["mount_joint_name"],
                "type": "fixed",
                "parent": mcfg["palm_frame"],
                "child": mcfg["usd_body_frame"],
                "xyz": mcfg["h5_in_palm"]["xyz_m"],
                "rpy": mcfg["h5_in_palm"]["rpy_rad"],
            },
        )

        for j in joints:
            jtype = "fixed" if j["fixed"] else "revolute"
            if jtype == "revolute":
                actuated_hand_joints += 1
            _add_joint_el(
                robot,
                {
                    "name": f"{prefix}{j['name']}",
                    "type": jtype,
                    "parent": f"{prefix}{j['parent']}",
                    "child": f"{prefix}{j['child']}",
                    "xyz": j["xyz"],
                    "rpy": j["rpy"],
                    "axis": j["axis"],
                    "lower": j["lower"],
                    "upper": j["upper"],
                    "effort": 5.0,
                    "velocity": 3.141592653589793,
                },
            )

        # Standard fingertip site frames.
        for tip_name, parent_suffix in (
            ("thumb_fingertip", "mlink14"),
            ("index_fingertip", "slink24"),
            ("middle_fingertip", "zlink34"),
            ("ring_fingertip", "wlink44"),
            ("pinky_fingertip", "xlink54"),
        ):
            frame_name = f"{side}_{tip_name}"
            ET.SubElement(robot, "link", name=frame_name)
            _add_joint_el(
                robot,
                {
                    "name": f"{frame_name}_fixed",
                    "type": "fixed",
                    "parent": f"{prefix}{parent_suffix}",
                    "child": frame_name,
                    "xyz": [0.0, 0.0, 0.0],
                    "rpy": [0.0, 0.0, 0.0],
                },
            )

    # 3. Calibrated OpenCV camera optical frames from spec/cameras.yaml.
    for cam_name, cam_cfg in cameras_spec["cameras"].items():
        pos, rot_opt = camera_local_pose_opencv(cam_cfg)
        opt_frame = cam_cfg["optical_frame"]
        ET.SubElement(robot, "link", name=opt_frame)
        _add_joint_el(
            robot,
            {
                "name": f"{opt_frame}_fixed",
                "type": "fixed",
                "parent": cam_cfg["parent_frame"],
                "child": opt_frame,
                "xyz": pos.tolist(),
                "rpy": rpy_xyz_from_matrix(rot_opt),
            },
        )

    ET.indent(robot, space="  ")
    urdf_out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(urdf_out, encoding="utf-8", xml_declaration=True)

    summary = {
        "urdf_file": str(urdf_out.relative_to(root)),
        "urdf_sha256": sha256_file(urdf_out),
        "total_links": len(robot.findall("link")),
        "total_joints": len(robot.findall("joint")),
        "actuated_joints": sum(1 for j in robot.findall("joint") if j.attrib["type"] in ("revolute", "prismatic")),
        "actuated_hand_joints": actuated_hand_joints,
        "g1_stl_count": len(list((meshes_dir / "g1").glob("*.stl"))),
        "ryh5_stl_count": len(list((meshes_dir / "left").glob("*.STL"))) + len(list((meshes_dir / "right").glob("*.STL"))),
    }
    (urdf_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("ACCEPT_EULA", "Y")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        enable_cameras=False,
        experience="isaaclab.python.headless.kit",
        kit_args="--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0",
    )
    try:
        print(json.dumps(build_urdf(), indent=2))
    finally:
        launcher.app.close()
