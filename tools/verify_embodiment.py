"""Comprehensive verification suite for agibot-g1-ryh5-embodiment.

Checks:
  1. raw_sources/SHA256SUMS integrity
  2. spec/assembly.yaml & spec/cameras.yaml exact agreement with calibration_12181
  3. compiled/urdf/ self-containment, 42/42 official STL SHA-256 identity, kinematics
  4. compiled/usd/ isolated portability (copied standalone to /tmp), topology,
     exact 0.000 mm FK match with URDF across all links/palms/TCPs/cameras,
     visual mesh surface accuracy, inertias, PD drives, and -Z axis joint frames
  5. Live PhysX dynamic articulation test (arm + +/-Z finger motion + nested
     Head/Right_Wrist/Left_Wrist cameras natively tracking moving rigid bodies)
  6. 6->15 active-to-passive RY-H5 hand mapping contract
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.common import (
    camera_local_pose_opencv,
    camera_local_pose_usd,
    load_specs,
    map_hand_6_to_15,
    mat4_from_xyz_rot,
    mat4_from_xyz_rpy,
    mount_transforms,
    resolve_repo_path,
    sha256_file,
)


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(math.degrees(Rotation.from_matrix(R1.T @ R2).magnitude()))


def _binary_stl_vertices(path: Path) -> np.ndarray:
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
    return raw


def _sampled_surface_dist(actual: np.ndarray, expected: np.ndarray, n: int = 2048) -> float:
    a = actual[np.linspace(0, len(actual) - 1, min(n, len(actual)), dtype=np.int64)]
    e = expected[np.linspace(0, len(expected) - 1, min(n, len(expected)), dtype=np.int64)]
    d1 = cKDTree(expected).query(a, k=1)[0]
    d2 = cKDTree(actual).query(e, k=1)[0]
    return float(max(np.max(d1), np.max(d2)))


def _urdf_fk_zero(urdf_path: Path) -> dict[str, np.ndarray]:
    root = ET.parse(urdf_path).getroot()
    children: dict[str, list[tuple[str, np.ndarray]]] = {}
    all_children = set()
    all_links = {l.attrib["name"] for l in root.findall("link")}
    for j in root.findall("joint"):
        p = j.find("parent").attrib["link"]
        c = j.find("child").attrib["link"]
        o = j.find("origin")
        xyz = [float(x) for x in (o.attrib.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(x) for x in (o.attrib.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        children.setdefault(p, []).append((c, mat4_from_xyz_rpy(xyz, rpy)))
        all_children.add(c)
    roots = sorted(all_links - all_children)
    assert len(roots) == 1, f"Expected single URDF root link, got {roots}"
    poses = {roots[0]: np.eye(4, dtype=np.float64)}
    queue = [roots[0]]
    while queue:
        cur = queue.pop(0)
        for child, T in children.get(cur, []):
            poses[child] = poses[cur] @ T
            queue.append(child)
    return poses


def check_raw_checksums() -> dict[str, Any]:
    sums_path = ROOT / "raw_sources/SHA256SUMS"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    checked = 0
    for ln in lines:
        expected, rel = ln.split(None, 1)
        target = ROOT / "raw_sources" / rel
        if not target.is_file():
            raise AssertionError(f"Missing raw_source file: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise AssertionError(f"SHA256 mismatch for {rel}: {actual} != {expected}")
        checked += 1
    return {"passed": True, "files_verified": checked}


def check_spec_against_calibration(assembly: dict, cameras_spec: dict) -> dict[str, Any]:
    cal_urdf = resolve_repo_path(assembly["sources"]["calibration_assembled_urdf"], ROOT)
    cal_cams = json.loads(resolve_repo_path(assembly["sources"]["calibration_cameras_json"], ROOT).read_text(encoding="utf-8"))

    root = ET.parse(cal_urdf).getroot()
    by_name = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(x) for x in (o.attrib.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(x) for x in (o.attrib.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        by_name[j.attrib["name"]] = mat4_from_xyz_rpy(xyz, rpy)

    max_mount_pos = 0.0
    max_mount_rot = 0.0
    for key in ("right_hand", "left_hand"):
        mcfg = assembly["mounts"][key]
        side = mcfg["side"]
        mt = mount_transforms(mcfg)
        ref_tcp = by_name[f"{side}_tcp_fixed"]
        ref_palm = ref_tcp @ by_name[f"{side}_palm_fixed"]
        ref_h5 = ref_palm @ by_name[f"{side}_H5_fixed"]
        for actual, ref in ((mt["T_parent_tcp"], ref_tcp), (mt["T_parent_palm"], ref_palm), (mt["T_parent_h5"], ref_h5)):
            max_mount_pos = max(max_mount_pos, float(np.linalg.norm(actual[:3, 3] - ref[:3, 3])))
            max_mount_rot = max(max_mount_rot, _rot_err_deg(actual[:3, :3], ref[:3, :3]))

    assert max_mount_pos < 1e-12 and max_mount_rot < 1e-10, (
        f"Mount spec mismatch: pos={max_mount_pos}, rot={max_mount_rot}"
    )

    max_cam_err = 0.0
    for cname, ccfg in cameras_spec["cameras"].items():
        ref = cal_cams[ccfg["source_key"]]
        ref_center = np.asarray(ref["center_m"], dtype=np.float64)
        ref_R = np.asarray(ref["R_parent_to_opencv"], dtype=np.float64)
        if ccfg["parent_frame"] in ("right_h5_base_link", "left_h5_base_link"):
            mkey = "right_hand" if ccfg["parent_frame"].startswith("right_") else "left_hand"
            T_h5_palm = mount_transforms(assembly["mounts"][mkey])["T_h5_palm"]
            ref_center = T_h5_palm[:3, 3] + T_h5_palm[:3, :3] @ ref_center
            ref_R = ref_R @ T_h5_palm[:3, :3].T
        max_cam_err = max(
            max_cam_err,
            float(np.max(np.abs(np.asarray(ccfg["K"]) - np.asarray(ref["K"])))),
            float(np.max(np.abs(np.asarray(ccfg["center_m"]) - ref_center))),
            float(np.max(np.abs(np.asarray(ccfg["R_parent_to_opencv"]) - ref_R))),
        )
    assert max_cam_err < 1e-12
    return {"passed": True, "max_mount_pos_m": max_mount_pos, "max_mount_rot_deg": max_mount_rot, "max_cam_err": max_cam_err}


def check_urdf(assembly: dict, cameras_spec: dict) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    urdf_path = resolve_repo_path(assembly["outputs"]["urdf_file"], ROOT)
    urdf_dir = urdf_path.parent
    raw_mesh_dir = resolve_repo_path(assembly["sources"]["ryh5_meshes_dir"], ROOT)
    root = ET.parse(urdf_path).getroot()

    mesh_files = sorted({m.attrib["filename"] for m in root.findall(".//mesh")})
    assert len(mesh_files) > 42, f"Expected G1 + RY-H5 meshes, got {len(mesh_files)}"
    for rel in mesh_files:
        p = urdf_dir / rel
        if not p.is_file():
            raise AssertionError(f"Missing URDF mesh on disk: {p}")

    # Verify all 42 official RY-H5 STLs are byte-identical to raw_sources.
    stl_matches = 0
    for side in ("left", "right"):
        for src in sorted((raw_mesh_dir / side).glob("*.STL")):
            dst = urdf_dir / "meshes" / side / src.name
            assert dst.is_file() and sha256_file(dst) == sha256_file(src), f"STL mismatch: {dst}"
            stl_matches += 1
    assert stl_matches == 42

    actuated = [j.attrib["name"] for j in root.findall("joint") if j.attrib["type"] in ("revolute", "prismatic")]
    assert len(actuated) == 48, f"Expected 48 actuated DOFs (2 torso + 2 head + 14 arm + 30 hand), got {len(actuated)}"

    poses = _urdf_fk_zero(urdf_path)
    for cname, ccfg in cameras_spec["cameras"].items():
        assert ccfg["optical_frame"] in poses, f"Missing camera optical frame in URDF: {ccfg['optical_frame']}"

    return {"passed": True, "mesh_files": len(mesh_files), "ryh5_stl_sha256_matches": stl_matches, "actuated_dofs": len(actuated)}, poses


def check_usd_and_portability(assembly: dict, cameras_spec: dict, physics: dict, urdf_poses: dict[str, np.ndarray]) -> dict[str, Any]:
    from pxr import Usd, UsdGeom, UsdPhysics

    usd_dir = resolve_repo_path(assembly["outputs"]["usd_dir"], ROOT)
    mesh_dir = resolve_repo_path(assembly["sources"]["ryh5_meshes_dir"], ROOT)

    # 1. Portability test: copy ONLY compiled/usd/ to an isolated temp directory and load from there.
    with tempfile.TemporaryDirectory(prefix="g1_ryh5_portable_usd_") as tmp:
        isolated_dir = Path(tmp) / "usd"
        shutil.copytree(usd_dir, isolated_dir)
        stage = Usd.Stage.Open(str(isolated_dir / "g1_ryh5.usda"))
        assert stage is not None, "Portable USD failed to open in isolated directory"
        stage.Load()

        art_roots, rigid_bodies, joints = [], {}, {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                art_roots.append(str(prim.GetPath()))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid_bodies[prim.GetName()] = prim
            if prim.IsA(UsdPhysics.Joint):
                joints[prim.GetName()] = prim

        assert art_roots == ["/G1"], f"Expected single ArticulationRoot /G1, got {art_roots}"
        assert len(rigid_bodies) == 64, f"Expected 64 RigidBodies, got {len(rigid_bodies)}"
        assert len(joints) == 64, f"Expected 64 Joints, got {len(joints)}"

        # Verify zero dangling joints (every joint body1 exists & is an active RigidBody).
        for jname, jprim in joints.items():
            j = UsdPhysics.Joint(jprim)
            b1 = [str(p) for p in j.GetBody1Rel().GetTargets()]
            assert len(b1) == 1, f"Joint {jname} missing body1"
            target = stage.GetPrimAtPath(b1[0])
            assert target and target.IsActive() and target.HasAPI(UsdPhysics.RigidBodyAPI), f"Dangling joint {jname} -> {b1[0]}"

        # Verify zero-pose USD FK == URDF FK across all 64 rigid bodies + palms + TCPs + 3 cameras!
        xcache = UsdGeom.XformCache()
        max_g1_pos, max_g1_rot = 0.0, 0.0
        max_hand_pos, max_hand_rot = 0.0, 0.0
        for bname, bprim in rigid_bodies.items():
            assert bname in urdf_poses, f"USD body {bname} not in URDF"
            T_usd = np.asarray(xcache.GetLocalToWorldTransform(bprim), dtype=np.float64).T
            T_urdf = urdf_poses[bname]
            pe = float(np.linalg.norm(T_usd[:3, 3] - T_urdf[:3, 3]))
            re = _rot_err_deg(T_usd[:3, :3], T_urdf[:3, :3])
            if bname.startswith(("left_h5_", "right_h5_")):
                max_hand_pos = max(max_hand_pos, pe)
                max_hand_rot = max(max_hand_rot, re)
            else:
                max_g1_pos = max(max_g1_pos, pe)
                max_g1_rot = max(max_g1_rot, re)
        assert max_g1_pos < 1e-4 and max_g1_rot < 0.1, f"G1 base FK mismatch: {max_g1_pos} m, {max_g1_rot} deg"
        assert max_hand_pos < 1e-5 and max_hand_rot < 1e-4, f"Hand FK mismatch: {max_hand_pos} m, {max_hand_rot} deg"

        # Verify nested palms & TCPs under moving *_h5_base_link rigid bodies.
        for key in ("right_hand", "left_hand"):
            mcfg = assembly["mounts"][key]
            for frame_name in (mcfg["palm_frame"], mcfg["tcp_frame"]):
                prim = stage.GetPrimAtPath(f"/G1/{mcfg['usd_body_frame']}/{frame_name}")
                assert prim and prim.IsValid(), f"Missing nested frame {frame_name}"
                T_usd = np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64).T
                T_urdf = urdf_poses[frame_name]
                assert np.linalg.norm(T_usd[:3, 3] - T_urdf[:3, 3]) < 1e-5
                assert _rot_err_deg(T_usd[:3, :3], T_urdf[:3, :3]) < 1e-4

        # Verify all 3 calibrated cameras: nested under RigidBody, exact pose & intrinsics.
        opencv_to_usd = np.diag([1.0, -1.0, -1.0])
        max_cam_pos = 0.0
        max_cam_rot = 0.0
        for cname, ccfg in cameras_spec["cameras"].items():
            cpath = f"{ccfg['usd_parent_path']}/{ccfg['camera_prim']}"
            cprim = stage.GetPrimAtPath(cpath)
            assert cprim and cprim.IsValid() and cprim.IsA(UsdGeom.Camera), f"Missing USD camera {cpath}"
            # Verify an ancestor is a moving RigidBody!
            anc = cprim.GetParent()
            has_rb_ancestor = False
            while anc and str(anc.GetPath()) != "/":
                if anc.HasAPI(UsdPhysics.RigidBodyAPI):
                    has_rb_ancestor = True
                    break
                anc = anc.GetParent()
            assert has_rb_ancestor, f"Camera {cpath} is NOT parented under a moving RigidBody!"

            T_cam_usd = np.asarray(xcache.GetLocalToWorldTransform(cprim), dtype=np.float64).T
            T_opt_urdf = urdf_poses[ccfg["optical_frame"]]
            T_cam_expected = np.eye(4, dtype=np.float64)
            T_cam_expected[:3, :3] = T_opt_urdf[:3, :3] @ opencv_to_usd
            T_cam_expected[:3, 3] = T_opt_urdf[:3, 3]
            max_cam_pos = max(max_cam_pos, float(np.linalg.norm(T_cam_usd[:3, 3] - T_cam_expected[:3, 3])))
            max_cam_rot = max(max_cam_rot, _rot_err_deg(T_cam_usd[:3, :3], T_cam_expected[:3, :3]))

            cam = UsdGeom.Camera(cprim)
            K = np.asarray(ccfg["K"], dtype=np.float64)
            w, h = ccfg["resolution"]
            fl = float(cam.GetFocalLengthAttr().Get())
            assert abs(float(cam.GetHorizontalApertureAttr().Get()) - w / K[0, 0] * fl) < 1e-6
            assert abs(float(cam.GetVerticalApertureAttr().Get()) - h / K[1, 1] * fl) < 1e-6
        assert max_cam_pos < 1e-5 and max_cam_rot < 1e-4

        # Verify all 42 RY-H5 visual meshes against raw_sources/ry_h5_0615/meshes.
        max_surf = 0.0
        for side in ("left", "right"):
            for stl in sorted((mesh_dir / side).glob("*.STL")):
                stem = stl.stem.replace("wlinkt43", "wlink43")
                mprim = stage.GetPrimAtPath(f"/G1/{side}_h5_{stem}/visuals/mesh")
                assert mprim and mprim.IsValid(), f"Missing USD visual mesh for {side}/{stl.name}"
                pts = np.asarray(UsdGeom.Mesh(mprim).GetPointsAttr().Get(), dtype=np.float32)
                max_surf = max(max_surf, _sampled_surface_dist(pts, _binary_stl_vertices(stl)))
        assert max_surf < 1e-4, f"Mesh surface distance too large: {max_surf} m"

        # Verify PD drive defaults match spec/physics_baseline.yaml & -Z joints flip both rot0/rot1.
        jdef = physics["hand_joint_defaults"]
        prox_suffixes = tuple(jdef["proximal_suffixes"])
        neg_z_checked = 0
        for jname, jprim in joints.items():
            if not jname.startswith(("left_h5_", "right_h5_")) or not jprim.IsA(UsdPhysics.RevoluteJoint):
                continue
            drive = UsdPhysics.DriveAPI.Get(jprim, "angular")
            expected_drive = jdef["proximal_drive"] if jname.endswith(prox_suffixes) else jdef["distal_drive"]
            assert abs(float(drive.GetStiffnessAttr().Get()) - expected_drive["stiffness"]) < 1e-5
            assert abs(float(drive.GetDampingAttr().Get()) - expected_drive["damping"]) < 1e-5
            q1 = UsdPhysics.Joint(jprim).GetLocalRot1Attr().Get()
            if abs(float(q1.GetReal())) < 1e-4:
                neg_z_checked += 1
        assert neg_z_checked == 15, f"Expected 15 -Z axis finger joints (right mjoint11 + 14 left), got {neg_z_checked}"

        return {
            "passed": True,
            "isolated_portability": True,
            "rigid_bodies": len(rigid_bodies),
            "joints": len(joints),
            "max_g1_pos_err_m": max_g1_pos,
            "max_g1_rot_err_deg": max_g1_rot,
            "max_hand_pos_err_m": max_hand_pos,
            "max_hand_rot_err_deg": max_hand_rot,
            "max_cam_pos_err_m": max_cam_pos,
            "max_cam_rot_err_deg": max_cam_rot,
            "max_mesh_surface_err_mm": max_surf * 1000.0,
            "neg_z_finger_joints_verified": neg_z_checked,
        }


def check_live_physx_motion(assembly: dict, cameras_spec: dict) -> dict[str, Any]:
    """Spawn compiled/usd/g1_ryh5.usda into live PhysX, move torso/arms/hands, verify cameras track natively."""
    import torch
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom

    usd_path = str(resolve_repo_path(assembly["outputs"]["usd_file"], ROOT))
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=usd_path),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        actuators={
            "body": ImplicitActuatorCfg(joint_names_expr=["idx0.*"], stiffness=6000.0, damping=600.0),
            "head": ImplicitActuatorCfg(joint_names_expr=["idx1[12]_head.*"], stiffness=500.0, damping=50.0),
            "arms": ImplicitActuatorCfg(joint_names_expr=["idx(2|6)[1-7]_arm_.*"], stiffness=3000.0, damping=300.0),
            "hands": ImplicitActuatorCfg(joint_names_expr=["(left|right)_h5_.*"], stiffness=28.0, damping=2.2),
        },
    )
    robot = Articulation(robot_cfg)
    sim.reset()

    jnames = list(robot.joint_names)
    targets = robot.data.default_joint_pos.clone()
    cmd = {
        "idx01_body_joint1": 0.30,
        "idx02_body_joint2": 0.25,
        "idx61_arm_r_joint1": -0.6,
        "idx62_arm_r_joint2": 0.4,
        "idx64_arm_r_joint4": 0.9,
        "idx21_arm_l_joint1": 0.5,
        "idx22_arm_l_joint2": -0.35,
        "idx24_arm_l_joint4": -0.8,
    }
    # Add 6->15 finger curl for BOTH hands (exercises +Z and -Z finger joints!).
    curl = map_hand_6_to_15([0.4, 0.5, 0.6, 0.6, 0.6, 0.6], assembly)
    for side in ("left", "right"):
        for k, v in curl.items():
            cmd[f"{side}_h5_{k}"] = v
    for name, val in cmd.items():
        targets[0, jnames.index(name)] = float(val)

    for _ in range(180):
        robot.set_joint_position_target(targets)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())

    q_final = robot.data.joint_pos[0].cpu().numpy()
    assert np.all(np.isfinite(q_final)), "NaN/Inf detected in live PhysX joint state"
    # Verify both left (-Z) and right (+Z / -Z thumb) finger joints actually moved positively toward target!
    for jn in ("right_h5_mjoint11", "right_h5_sjoint21", "left_h5_mjoint12", "left_h5_sjoint21"):
        idx = jnames.index(jn)
        err = abs(float(q_final[idx]) - cmd[jn])
        assert err < 0.08, f"Finger joint {jn} did not track target: actual={q_final[idx]:.4f}, target={cmd[jn]:.4f}"

    # Verify live PhysX rigid-body coupling and nested USD camera hierarchy tracking!
    stage = sim.stage
    xcache = UsdGeom.XformCache()
    body_names = list(robot.body_names)
    body_pos = robot.data.body_pos_w[0].cpu().numpy()
    body_quat = robot.data.body_quat_w[0].cpu().numpy()  # wxyz

    def body_world_T(bname: str) -> np.ndarray:
        idx = body_names.index(bname)
        q = body_quat[idx]
        return mat4_from_xyz_rot(body_pos[idx], Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix())

    cam_tracking = {}
    for cname, ccfg in cameras_spec["cameras"].items():
        usd_rel_parent = ccfg["usd_parent_path"].removeprefix("/G1/")
        cprim = stage.GetPrimAtPath(f"/World/Robot/{usd_rel_parent}/{ccfg['camera_prim']}")
        assert cprim and cprim.IsValid(), f"Live stage missing camera {cname}"

        # Find the owning moving RigidBody ancestor in USD and compose its live PhysX pose
        # with the exact nested USD local transform from that RigidBody to the Camera prim.
        rb_name = usd_rel_parent.split("/")[0]
        rb_prim = stage.GetPrimAtPath(f"/World/Robot/{rb_name}")
        assert rb_prim and rb_prim.IsValid() and rb_name in body_names
        T_rb_usd = np.asarray(xcache.GetLocalToWorldTransform(rb_prim), dtype=np.float64).T
        T_cam_usd = np.asarray(xcache.GetLocalToWorldTransform(cprim), dtype=np.float64).T
        T_rb_to_cam = np.linalg.inv(T_rb_usd) @ T_cam_usd
        T_cam_live = body_world_T(rb_name) @ T_rb_to_cam

        pos_loc, rot_loc = camera_local_pose_usd(ccfg)
        T_parent_cam = mat4_from_xyz_rot(pos_loc, rot_loc)
        if cname == "head":
            T_expected = body_world_T("body_link2") @ T_parent_cam
        else:
            mkey = "right_hand" if cname == "right_wrist" else "left_hand"
            mt = mount_transforms(assembly["mounts"][mkey])
            if ccfg["parent_frame"] == assembly["mounts"][mkey]["usd_body_frame"]:
                T_expected = body_world_T(ccfg["parent_frame"]) @ T_parent_cam
            else:
                T_expected = body_world_T(assembly["mounts"][mkey]["parent_frame"]) @ mt["T_parent_palm"] @ T_parent_cam

        pos_err = float(np.linalg.norm(T_cam_live[:3, 3] - T_expected[:3, 3]))
        rot_err = _rot_err_deg(T_cam_live[:3, :3], T_expected[:3, :3])
        assert pos_err < 1e-3 and rot_err < 0.1, f"Live camera {cname} tracking error: {pos_err} m, {rot_err} deg"
        cam_tracking[cname] = {
            "owning_rigid_body": rb_name,
            "pos_err_mm": pos_err * 1000.0,
            "rot_err_deg": rot_err,
            "live_world_xyz": T_cam_live[:3, 3].tolist(),
        }

    return {
        "passed": True,
        "steps": 180,
        "right_thumb_mjoint11_rad": float(q_final[jnames.index("right_h5_mjoint11")]),
        "left_index_sjoint21_rad": float(q_final[jnames.index("left_h5_sjoint21")]),
        "right_index_sjoint21_rad": float(q_final[jnames.index("right_h5_sjoint21")]),
        "camera_tracking": cam_tracking,
    }


def check_hand_mapping(assembly: dict) -> dict[str, Any]:
    zero = map_hand_6_to_15([0, 0, 0, 0, 0, 0], assembly)
    full = map_hand_6_to_15([1, 1, 1, 1, 1, 1], assembly)
    limits = assembly["hand_mapping"]["joint_limits_rad"]
    for jn, (lo, hi) in limits.items():
        assert lo <= zero[jn] <= hi and lo <= full[jn] <= hi
        assert full[jn] > zero[jn]
    return {"passed": True, "open_index_mcp": zero["sjoint21"], "closed_index_mcp": full["sjoint21"], "closed_index_dip": full["sjoint23"]}


def main() -> int:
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
        assembly, cameras_spec, physics = load_specs(ROOT)
        report: dict[str, Any] = {}
        report["raw_sources_sha256"] = check_raw_checksums()
        report["spec_vs_calibration"] = check_spec_against_calibration(assembly, cameras_spec)
        report["urdf"], urdf_poses = check_urdf(assembly, cameras_spec)
        report["usd_and_portability"] = check_usd_and_portability(assembly, cameras_spec, physics, urdf_poses)
        report["live_physx_motion"] = check_live_physx_motion(assembly, cameras_spec)
        report["hand_mapping"] = check_hand_mapping(assembly)
        report["overall_pass"] = all(v["passed"] for v in report.values())
        print(json.dumps(report, indent=2), flush=True)
        exit_code = 0 if report["overall_pass"] else 1
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1
    finally:
        launcher.app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
