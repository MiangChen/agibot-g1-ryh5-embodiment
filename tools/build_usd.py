"""Compile the self-contained Agibot G1 (120s) + Ruiyan RY-H5 OpenUSD asset.

Reads strictly from spec/{assembly,cameras,physics_baseline}.yaml and raw_sources/.
Produces a self-contained compiled/usd/ directory (with g1_base/ bundled alongside
g1_ryh5.usda) where palm shells, TCP frames, and wrist cameras live directly inside
the moving *_h5_base_link rigid-body subtrees so they track arm motion natively in
Isaac Sim, Isaac Lab, and any OpenUSD runtime.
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
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

try:
    from tools.common import (
        REPO_ROOT,
        camera_local_pose_usd,
        load_specs,
        mat4_from_xyz_rot,
        mount_transforms,
        quat_wxyz_from_matrix,
        resolve_repo_path,
        sha256_file,
    )
except ImportError:
    from common import (
        REPO_ROOT,
        camera_local_pose_usd,
        load_specs,
        mat4_from_xyz_rot,
        mount_transforms,
        quat_wxyz_from_matrix,
        resolve_repo_path,
        sha256_file,
    )


def _canonical_hand_name(name: str) -> str:
    return name.replace("wlinkt43", "wlink43")


def load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load binary STL and weld coincident vertices on a 0.05 mm grid."""
    data = path.read_bytes()
    n_tri = struct.unpack("<I", data[80:84])[0]
    raw = np.empty((n_tri * 3, 3), dtype=np.float32)
    off = 84
    for i in range(n_tri):
        vals = struct.unpack("<12fH", data[off : off + 50])
        raw[3 * i] = vals[3:6]
        raw[3 * i + 1] = vals[6:9]
        raw[3 * i + 2] = vals[9:12]
        off += 50
    quant = np.round(raw * 20000.0).astype(np.int64)
    _, unique_idx, inverse = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    vertices = raw[unique_idx].astype(np.float32)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return vertices, faces[keep]


def build_convex_hull_mesh(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute outward-oriented convex hull mesh for PhysX collision."""
    hull = ConvexHull(vertices.astype(np.float64))
    used = np.unique(hull.simplices.reshape(-1))
    remap = {int(old): idx for idx, old in enumerate(used)}
    hull_verts = vertices[used].astype(np.float32)
    centroid = hull_verts.mean(axis=0)
    hull_faces = []
    for a, b, c in hull.simplices:
        ia, ib, ic = remap[int(a)], remap[int(b)], remap[int(c)]
        p0, p1, p2 = hull_verts[ia], hull_verts[ib], hull_verts[ic]
        if np.dot(np.cross(p1 - p0, p2 - p0), p0 - centroid) < 0.0:
            ib, ic = ic, ib
        hull_faces.append((ia, ib, ic))
    return hull_verts, np.asarray(hull_faces, dtype=np.int32)


def _visual_primitives(link: ET.Element) -> list[dict[str, Any]]:
    visuals = []
    for visual in link.findall("visual"):
        origin = visual.find("origin")
        xyz = [float(x) for x in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(x) for x in (origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        geom = visual.find("geometry")
        if geom is None or not list(geom):
            continue
        el = list(geom)[0]
        if el.tag == "mesh":
            continue
        item = {"xyz": xyz, "rpy": rpy, "type": el.tag, **el.attrib}
        visuals.append(item)
    return visuals


def _parse_reference_hand(urdf_path: Path, mesh_dir: Path, side: str) -> tuple[dict[str, dict], list[dict]]:
    """Parse canonical links, inertias, meshes, and joints from official 0615L/R.urdf."""
    root = ET.parse(urdf_path).getroot()
    links: dict[str, dict] = {}
    for link in root.findall("link"):
        raw_name = link.attrib["name"]
        if raw_name != "base_link" and not raw_name.startswith(("mlink", "slink", "zlink", "wlink", "xlink")):
            continue
        canonical = _canonical_hand_name(raw_name)
        inertial = link.find("inertial")
        mass = 0.01
        com = [0.0, 0.0, 0.0]
        diag_inertia = [1e-6, 1e-6, 1e-6]
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None:
                mass = float(mass_el.attrib["value"])
            origin = inertial.find("origin")
            if origin is not None:
                com = [float(x) for x in origin.attrib.get("xyz", "0 0 0").split()]
            inertia = inertial.find("inertia")
            if inertia is not None:
                diag_inertia = [
                    float(inertia.attrib.get("ixx", "1e-6")),
                    float(inertia.attrib.get("iyy", "1e-6")),
                    float(inertia.attrib.get("izz", "1e-6")),
                ]
        mesh_path = mesh_dir / side / f"{raw_name}.STL"
        if not mesh_path.is_file():
            mesh_path = mesh_dir / side / f"{canonical}.STL"
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Missing official RY-H5 STL for {side}/{raw_name}: {mesh_path}")
        links[canonical] = {
            "name": canonical,
            "raw_name": raw_name,
            "mass": mass,
            "com": com,
            "diag_inertia": diag_inertia,
            "mesh_path": mesh_path,
        }

    joints: list[dict] = []
    for joint in root.findall("joint"):
        parent = _canonical_hand_name(joint.find("parent").attrib["link"])
        child = _canonical_hand_name(joint.find("child").attrib["link"])
        if parent not in links or child not in links:
            continue
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        xyz = [float(x) for x in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(x) for x in (origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis_xyz = [float(x) for x in (axis.attrib.get("xyz", "0 0 1") if axis is not None else "0 0 1").split()]
        lower = float(limit.attrib.get("lower", "0")) if limit is not None else 0.0
        upper = float(limit.attrib.get("upper", "0")) if limit is not None else 0.0
        jname = joint.attrib["name"]
        # Official 0615L/R tip pads (*14, *24, *34, *44, *54) are fixed at zero in assembled model.
        is_fixed = joint.attrib.get("type") == "fixed" or jname.endswith("14") or jname.endswith("24") or jname.endswith("34") or jname.endswith("44") or jname.endswith("54") or abs(upper - lower) < 1e-9
        joints.append(
            {
                "name": jname,
                "parent": parent,
                "child": child,
                "xyz": xyz,
                "rpy": rpy,
                "axis": axis_xyz,
                "lower": lower,
                "upper": upper,
                "fixed": is_fixed,
            }
        )
    return links, joints


def _parse_palm_visuals(calibration_urdf: Path, side: str) -> list[dict[str, Any]]:
    root = ET.parse(calibration_urdf).getroot()
    for link in root.findall("link"):
        if link.attrib["name"] == f"{side}_palm":
            return _visual_primitives(link)
    return []


def _primitive_mesh(geometry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kind = geometry["type"]
    if kind == "box":
        sx, sy, sz = [float(v) for v in geometry["size"].split()]
        vertices = np.asarray(
            [
                [-sx / 2, -sy / 2, -sz / 2], [sx / 2, -sy / 2, -sz / 2],
                [sx / 2, sy / 2, -sz / 2], [-sx / 2, sy / 2, -sz / 2],
                [-sx / 2, -sy / 2, sz / 2], [sx / 2, -sy / 2, sz / 2],
                [sx / 2, sy / 2, sz / 2], [-sx / 2, sy / 2, sz / 2],
            ],
            dtype=np.float32,
        )
        faces = np.asarray(
            [
                (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
                (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
            ],
            dtype=np.int32,
        )
        return vertices, faces
    if kind == "cylinder":
        radius = float(geometry["radius"])
        length = float(geometry["length"])
        segments = 32
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ring0 = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(segments, -length / 2)))
        ring1 = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(segments, length / 2)))
        vertices = np.vstack((ring0, ring1, [[0, 0, -length / 2], [0, 0, length / 2]])).astype(np.float32)
        faces = []
        for idx in range(segments):
            nxt = (idx + 1) % segments
            faces.extend([(idx, nxt, segments + nxt), (idx, segments + nxt, segments + idx)])
            faces.extend([(2 * segments, nxt, idx), (2 * segments + 1, segments + idx, segments + nxt)])
        return vertices, np.asarray(faces, dtype=np.int32)
    if kind == "sphere":
        radius = float(geometry["radius"])
        rings, segments = 12, 24
        vertices = [[0.0, 0.0, radius], [0.0, 0.0, -radius]]
        for ring in range(1, rings):
            phi = math.pi * ring / rings
            vertices.extend(
                [
                    [
                        radius * math.sin(phi) * math.cos(2 * math.pi * seg / segments),
                        radius * math.sin(phi) * math.sin(2 * math.pi * seg / segments),
                        radius * math.cos(phi),
                    ]
                    for seg in range(segments)
                ]
            )
        faces = []
        for seg in range(segments):
            nxt = (seg + 1) % segments
            faces.append((0, 1 + seg, 1 + nxt))
            base = 1 + (rings - 2) * segments
            faces.append((base + seg, base + nxt, 1 + (rings - 1) * segments))
        for ring in range(rings - 2):
            a = 1 + ring * segments
            b = a + segments
            for seg in range(segments):
                nxt = (seg + 1) % segments
                faces.extend([(a + seg, b + seg, b + nxt), (a + seg, b + nxt, a + nxt)])
        return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)
    raise ValueError(f"Unsupported URDF visual geometry: {kind}")


def _set_xform(prim, xyz: np.ndarray, quat_wxyz: tuple[float, float, float, float]) -> None:
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
    )
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))


def _create_mesh(stage, path: str, vertices: np.ndarray, faces: np.ndarray, *, purpose: str = "default"):
    from pxr import Gf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in vertices]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(idx) for tri in faces for idx in tri]))
    mesh.CreateSubdivisionSchemeAttr("none")
    if purpose != "default":
        mesh.CreatePurposeAttr(purpose)
    mn = vertices.min(axis=0)
    mx = vertices.max(axis=0)
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(mn[0]), float(mn[1]), float(mn[2])), Gf.Vec3f(float(mx[0]), float(mx[1]), float(mx[2]))])
    )
    return mesh


def _create_fixed_joint(stage, path: str, body0: str, body1: str, pos0, rot0_wxyz) -> None:
    from pxr import Gf, Sdf, UsdPhysics

    j = UsdPhysics.FixedJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    j.CreateLocalPos0Attr(Gf.Vec3f(float(pos0[0]), float(pos0[1]), float(pos0[2])))
    j.CreateLocalRot0Attr(
        Gf.Quatf(float(rot0_wxyz[0]), Gf.Vec3f(float(rot0_wxyz[1]), float(rot0_wxyz[2]), float(rot0_wxyz[3])))
    )
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    j.CreateBreakForceAttr(float("inf"))
    j.CreateBreakTorqueAttr(float("inf"))


def _create_revolute_joint(
    stage,
    path: str,
    body0: str,
    body1: str,
    pos0,
    rot0_mat: np.ndarray,
    axis,
    lower_rad: float,
    upper_rad: float,
    *,
    drive_cfg: dict[str, Any],
    joint_defaults: dict[str, Any],
) -> None:
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics

    j = UsdPhysics.RevoluteJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])

    axis_vec = np.asarray(axis, dtype=np.float64)
    axis_vec = axis_vec / np.linalg.norm(axis_vec)
    rot1_mat = np.eye(3, dtype=np.float64)
    if np.allclose(axis_vec, [0.0, 0.0, 1.0], atol=1e-6):
        axis_name = "Z"
    elif np.allclose(axis_vec, [0.0, 0.0, -1.0], atol=1e-6):
        # Flip BOTH localRot0 and localRot1 by Rx(pi) so:
        #   - at q = 0: localRot0' @ inv(localRot1') == localRot0 (zero pose unflipped)
        #   - at q > 0: Rz'(+q) == Rx(pi) @ Rz(+q) @ Rx(-pi) == Rz(-q) (rotates around -Z).
        axis_name = "Z"
        flip_x = Rotation.from_euler("x", math.pi).as_matrix()
        rot0_mat = rot0_mat @ flip_x
        rot1_mat = flip_x
    else:
        raise ValueError(f"Unsupported revolute axis {axis_vec} in {path}")

    rot0_wxyz = quat_wxyz_from_matrix(rot0_mat)
    rot1_wxyz = quat_wxyz_from_matrix(rot1_mat)
    j.CreateAxisAttr(axis_name)
    j.CreateLocalPos0Attr(Gf.Vec3f(float(pos0[0]), float(pos0[1]), float(pos0[2])))
    j.CreateLocalRot0Attr(
        Gf.Quatf(float(rot0_wxyz[0]), Gf.Vec3f(float(rot0_wxyz[1]), float(rot0_wxyz[2]), float(rot0_wxyz[3])))
    )
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr(
        Gf.Quatf(float(rot1_wxyz[0]), Gf.Vec3f(float(rot1_wxyz[1]), float(rot1_wxyz[2]), float(rot1_wxyz[3])))
    )
    j.CreateLowerLimitAttr(float(math.degrees(lower_rad)))
    j.CreateUpperLimitAttr(float(math.degrees(upper_rad)))
    j.CreateBreakForceAttr(float("inf"))
    j.CreateBreakTorqueAttr(float("inf"))

    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    drive.CreateTypeAttr(str(drive_cfg["type"]))
    drive.CreateStiffnessAttr(float(drive_cfg["stiffness"]))
    drive.CreateDampingAttr(float(drive_cfg["damping"]))
    drive.CreateMaxForceAttr(float(drive_cfg["max_force"]))
    drive.CreateTargetPositionAttr(0.0)

    pj = PhysxSchema.PhysxJointAPI.Apply(j.GetPrim())
    pj.CreateArmatureAttr(float(joint_defaults["armature"]))
    pj.CreateJointFrictionAttr(float(joint_defaults["joint_friction"]))
    pj.CreateMaxJointVelocityAttr(float(joint_defaults["max_joint_velocity_deg_s"]))


def _add_hand(
    stage,
    *,
    mount_cfg: dict[str, Any],
    flange_world_T: np.ndarray,
    hand_urdf: Path,
    mesh_dir: Path,
    calibration_urdf: Path,
    physics_spec: dict[str, Any],
    mesh_summary: dict[str, Any],
) -> dict[str, Any]:
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

    side = mount_cfg["side"]
    prefix = f"{side}_h5_"
    transforms = mount_transforms(mount_cfg)
    T_end_h5 = transforms["T_parent_h5"]
    T_h5_palm = transforms["T_h5_palm"]
    T_h5_tcp = transforms["T_h5_tcp"]

    links, joints = _parse_reference_hand(hand_urdf, mesh_dir, side)
    palm_visuals = _parse_palm_visuals(calibration_urdf, side)
    rb_cfg = physics_spec["hand_rigid_bodies"]
    phys_mat_path = physics_spec["hand_contact_material"]["usd_path"]
    jdef = physics_spec["hand_joint_defaults"]
    prox_suffixes = tuple(jdef["proximal_suffixes"])

    # Compute exact zero-pose world transform of every physical hand link.
    link_world: dict[str, np.ndarray] = {"base_link": flange_world_T @ T_end_h5}
    by_parent: dict[str, list[dict]] = {}
    for joint in joints:
        by_parent.setdefault(joint["parent"], []).append(joint)
    queue = ["base_link"]
    while queue:
        current = queue.pop(0)
        for joint in by_parent.get(current, []):
            rot = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            link_world[joint["child"]] = link_world[current] @ mat4_from_xyz_rot(joint["xyz"], rot)
            queue.append(joint["child"])

    for link_name, link_info in links.items():
        usd_name = f"{prefix}{link_name}"
        link_path = f"/G1/{usd_name}"
        prim = UsdGeom.Xform.Define(stage, link_path).GetPrim()
        T_world = link_world[link_name]
        _set_xform(prim, T_world[:3, 3], quat_wxyz_from_matrix(T_world[:3, :3]))

        UsdPhysics.RigidBodyAPI.Apply(prim)
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateDisableGravityAttr(bool(rb_cfg["disable_gravity"]))
        rb.CreateMaxDepenetrationVelocityAttr(float(rb_cfg["max_depenetration_velocity"]))

        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(link_info["mass"]))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in link_info["com"]]))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in link_info["diag_inertia"]]))

        vertices, faces = load_binary_stl(link_info["mesh_path"])
        hull_verts, hull_faces = build_convex_hull_mesh(vertices)
        _create_mesh(stage, f"{link_path}/visuals/mesh", vertices, faces)
        coll_mesh = _create_mesh(stage, f"{link_path}/collisions/hull", hull_verts, hull_faces, purpose="guide")
        coll_prim = coll_mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(coll_prim)
        UsdPhysics.MeshCollisionAPI.Apply(coll_prim).CreateApproximationAttr(str(rb_cfg["collision_approximation"]))
        px_coll = PhysxSchema.PhysxCollisionAPI.Apply(coll_prim)
        px_coll.CreateContactOffsetAttr(float(rb_cfg["contact_offset_m"]))
        px_coll.CreateRestOffsetAttr(float(rb_cfg["rest_offset_m"]))
        coll_prim.CreateRelationship("material:binding:physics").SetTargets([Sdf.Path(phys_mat_path)])

        mesh_summary[usd_name] = {
            "stl": str(link_info["mesh_path"].relative_to(mesh_dir)),
            "stl_sha256": sha256_file(link_info["mesh_path"]),
            "visual_tris": int(len(faces)),
            "hull_tris": int(len(hull_faces)),
            "mass_kg": float(link_info["mass"]),
        }

    # Nest calibrated palm & TCP directly under the moving RigidBody *_h5_base_link
    # so wrist cameras and palm visuals rigidly track arm motion in any OpenUSD runtime.
    base_body_path = f"/G1/{mount_cfg['usd_body_frame']}"
    palm_path = f"{base_body_path}/{mount_cfg['palm_frame']}"
    palm_prim = UsdGeom.Xform.Define(stage, palm_path).GetPrim()
    _set_xform(palm_prim, T_h5_palm[:3, 3], quat_wxyz_from_matrix(T_h5_palm[:3, :3]))
    for vidx, geom in enumerate(palm_visuals):
        verts, faces = _primitive_mesh(geom)
        local_vis = mat4_from_xyz_rot(geom["xyz"], Rotation.from_euler("xyz", geom["rpy"]).as_matrix())
        verts_h = np.column_stack((verts, np.ones(len(verts), dtype=np.float32)))
        verts_local = (verts_h @ local_vis.T)[:, :3].astype(np.float32)
        _create_mesh(stage, f"{palm_path}/visuals/primitive_{vidx}", verts_local, faces)

    tcp_path = f"{base_body_path}/{mount_cfg['tcp_frame']}"
    tcp_prim = UsdGeom.Xform.Define(stage, tcp_path).GetPrim()
    _set_xform(tcp_prim, T_h5_tcp[:3, 3], quat_wxyz_from_matrix(T_h5_tcp[:3, :3]))

    # Fixed joint rigidly mounting *_h5_base_link onto G1 flange link.
    flange_link_path = f"/G1/{mount_cfg['parent_frame']}"
    _create_fixed_joint(
        stage,
        f"/G1/joints/{mount_cfg['mount_joint_name']}",
        flange_link_path,
        base_body_path,
        T_end_h5[:3, 3],
        quat_wxyz_from_matrix(T_end_h5[:3, :3]),
    )

    for joint in joints:
        joint_path = f"/G1/joints/{prefix}{joint['name']}"
        body0 = f"/G1/{prefix}{joint['parent']}"
        body1 = f"/G1/{prefix}{joint['child']}"
        rot_mat = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
        if joint["fixed"]:
            _create_fixed_joint(stage, joint_path, body0, body1, joint["xyz"], quat_wxyz_from_matrix(rot_mat))
        else:
            drive_cfg = jdef["proximal_drive"] if joint["name"].endswith(prox_suffixes) else jdef["distal_drive"]
            _create_revolute_joint(
                stage,
                joint_path,
                body0,
                body1,
                joint["xyz"],
                rot_mat,
                joint["axis"],
                joint["lower"],
                joint["upper"],
                drive_cfg=drive_cfg,
                joint_defaults=jdef,
            )

    return {
        "base_body_path": base_body_path,
        "palm_path": palm_path,
        "tcp_path": tcp_path,
        "zero_world_h5": (flange_world_T @ T_end_h5)[:3, 3].tolist(),
        "zero_world_palm": (flange_world_T @ transforms["T_parent_palm"])[:3, 3].tolist(),
    }


def _add_calibrated_camera(stage, cam_name: str, cam_cfg: dict[str, Any]) -> dict[str, Any]:
    from pxr import Gf, Sdf, UsdGeom

    parent_path = str(cam_cfg["usd_parent_path"])
    camera_path = f"{parent_path}/{cam_cfg['camera_prim']}"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    prim = camera.GetPrim()
    pos, rot_usd = camera_local_pose_usd(cam_cfg)
    _set_xform(prim, pos, quat_wxyz_from_matrix(rot_usd))

    width, height = [int(v) for v in cam_cfg["resolution"]]
    K = np.asarray(cam_cfg["K"], dtype=np.float64)
    focal_mm = 1.0
    camera.CreateFocalLengthAttr(focal_mm)
    camera.CreateHorizontalApertureAttr(float(width / K[0, 0] * focal_mm))
    camera.CreateVerticalApertureAttr(float(height / K[1, 1] * focal_mm))
    camera.CreateHorizontalApertureOffsetAttr(float((K[0, 2] - width / 2.0) / K[0, 0] * focal_mm))
    camera.CreateVerticalApertureOffsetAttr(float((K[1, 2] - height / 2.0) / K[1, 1] * focal_mm))
    clip_near, clip_far = [float(v) for v in cam_cfg["clipping_range_m"]]
    camera.CreateClippingRangeAttr(Gf.Vec2f(clip_near, clip_far))

    prim.CreateAttribute("embodiment:name", Sdf.ValueTypeNames.String).Set(cam_name)
    prim.CreateAttribute("embodiment:resolution", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(width, height))
    for attr_name, val in (
        ("fx", K[0, 0]),
        ("fy", K[1, 1]),
        ("cx", K[0, 2]),
        ("cy", K[1, 2]),
        ("fovy_deg", cam_cfg["fovy_deg"]),
        ("fovx_deg", cam_cfg["fovx_deg"]),
    ):
        prim.CreateAttribute(f"embodiment:{attr_name}", Sdf.ValueTypeNames.Double).Set(float(val))
    return {"name": cam_name, "prim_path": camera_path, "parent_path": parent_path, "resolution": [width, height]}


def build_usd(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build self-contained compiled/usd/ directory from spec/*.yaml + raw_sources/."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    assembly, cameras_spec, physics = load_specs(root)
    g1_src = resolve_repo_path(assembly["sources"]["g1_base_dir"], root)
    mesh_dir = resolve_repo_path(assembly["sources"]["ryh5_meshes_dir"], root)
    cal_urdf = resolve_repo_path(assembly["sources"]["calibration_assembled_urdf"], root)
    usd_out = resolve_repo_path(assembly["outputs"]["usd_file"], root)
    usd_dir = usd_out.parent
    g1_dst = usd_dir / "g1_base"

    usd_dir.mkdir(parents=True, exist_ok=True)
    if g1_dst.exists():
        shutil.rmtree(g1_dst)
    shutil.copytree(g1_src, g1_dst)

    # Read exact zero-pose world transforms of G1 flange links from base stage.
    base_stage = Usd.Stage.Open(str(g1_dst / "robot.usda"))
    if base_stage is None:
        raise RuntimeError(f"Failed to open {g1_dst / 'robot.usda'}")
    base_stage.Load()
    xform_cache = UsdGeom.XformCache()
    flange_world = {
        "right": np.asarray(xform_cache.GetLocalToWorldTransform(base_stage.GetPrimAtPath("/G1/arm_r_end_link")), dtype=np.float64).T,
        "left": np.asarray(xform_cache.GetLocalToWorldTransform(base_stage.GetPrimAtPath("/G1/arm_l_end_link")), dtype=np.float64).T,
    }

    if usd_out.exists():
        usd_out.unlink()
    stage = Usd.Stage.CreateNew(str(usd_out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths.append("./g1_base/robot.usda")

    art_cfg = physics["articulation"]
    g1 = stage.OverridePrim(art_cfg["root_prim"])
    stage.SetDefaultPrim(g1)

    pa = PhysxSchema.PhysxArticulationAPI.Apply(g1)
    pa.CreateEnabledSelfCollisionsAttr(bool(art_cfg["enabled_self_collisions"]))
    pa.CreateSolverPositionIterationCountAttr(int(art_cfg["solver_position_iteration_count"]))
    pa.CreateSolverVelocityIterationCountAttr(int(art_cfg["solver_velocity_iteration_count"]))

    for pname in assembly["deactivated_base_prims"]:
        stage.OverridePrim(f"/G1/{pname}").SetActive(False)
    for jname in assembly["deactivated_base_joints"]:
        stage.OverridePrim(f"/G1/joints/{jname}").SetActive(False)

    # Apply exact G1 arm limits from spec/assembly.yaml.
    for side in ("left", "right"):
        for jname, jcfg in assembly["arm_joints"][side].items():
            jprim = stage.OverridePrim(f"/G1/joints/{jname}")
            rev = UsdPhysics.RevoluteJoint(jprim)
            rev.CreateLowerLimitAttr(float(math.degrees(jcfg["lower_rad"])))
            rev.CreateUpperLimitAttr(float(math.degrees(jcfg["upper_rad"])))
            rev.CreateAxisAttr("Z")

    # Compliant high-friction contact material from spec/physics_baseline.yaml.
    mat_cfg = physics["hand_contact_material"]
    mat_prim = UsdShade.Material.Define(stage, mat_cfg["usd_path"]).GetPrim()
    pmat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    pmat.CreateStaticFrictionAttr(float(mat_cfg["static_friction"]))
    pmat.CreateDynamicFrictionAttr(float(mat_cfg["dynamic_friction"]))
    pmat.CreateRestitutionAttr(float(mat_cfg["restitution"]))
    pxmat = PhysxSchema.PhysxMaterialAPI.Apply(mat_prim)
    pxmat.CreateCompliantContactStiffnessAttr(float(mat_cfg["compliant_contact_stiffness"]))
    pxmat.CreateCompliantContactDampingAttr(float(mat_cfg["compliant_contact_damping"]))
    pxmat.CreateFrictionCombineModeAttr(str(mat_cfg["friction_combine_mode"]))
    pxmat.CreateRestitutionCombineModeAttr(str(mat_cfg["restitution_combine_mode"]))

    # Deactivate inherited uncalibrated cameras before adding the three calibrated cameras.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdGeom.Camera):
            stage.OverridePrim(str(prim.GetPath())).SetActive(False)

    mesh_summary: dict[str, Any] = {}
    hand_summaries: dict[str, Any] = {}
    for key, urdf_key in (("right_hand", "ryh5_right_urdf"), ("left_hand", "ryh5_left_urdf")):
        mcfg = assembly["mounts"][key]
        hand_summaries[key] = _add_hand(
            stage,
            mount_cfg=mcfg,
            flange_world_T=flange_world[mcfg["side"]],
            hand_urdf=resolve_repo_path(assembly["sources"][urdf_key], root),
            mesh_dir=mesh_dir,
            calibration_urdf=cal_urdf,
            physics_spec=physics,
            mesh_summary=mesh_summary,
        )

    cam_summaries = {}
    for cam_name, cam_cfg in cameras_spec["cameras"].items():
        cam_summaries[cam_name] = _add_calibrated_camera(stage, cam_name, cam_cfg)

    stage.GetRootLayer().Save()

    art_roots, active_bodies, active_joints = [], [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_roots.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            active_bodies.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint):
            active_joints.append((str(prim.GetPath()), prim.GetTypeName()))

    manifest = {
        "embodiment_id": assembly["embodiment_id"],
        "version": assembly["version"],
        "usd_file": str(usd_out.relative_to(root)),
        "self_contained_base": "g1_base/robot.usda",
        "articulation_roots": art_roots,
        "active_rigid_bodies": len(active_bodies),
        "active_joints": len(active_joints),
        "ryh5_meshes": len(mesh_summary),
        "hands": hand_summaries,
        "cameras": cam_summaries,
        "spec_sha256": {
            "assembly.yaml": sha256_file(root / "spec/assembly.yaml"),
            "cameras.yaml": sha256_file(root / "spec/cameras.yaml"),
            "physics_baseline.yaml": sha256_file(root / "spec/physics_baseline.yaml"),
        },
        "mesh_summary": mesh_summary,
    }
    (usd_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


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
        print(json.dumps(build_usd(), indent=2))
    finally:
        launcher.app.close()
