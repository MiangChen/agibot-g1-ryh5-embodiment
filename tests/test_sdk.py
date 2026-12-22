"""SDK verification tests: wheel checksums, RY-H5 mapping, URDF FK, and official GenieSim IK."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = ROOT / "sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from g1_ryh5_sdk import (
    G1Kinematics,
    get_embodiment_paths,
    load_assembly_spec,
    load_cameras_spec,
    load_physics_baseline,
    map_ryh5_6_to_15,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_sdk_wheels_checksums() -> None:
    paths = get_embodiment_paths()
    wheels_dir = paths["sdk_wheels_dir"]
    sums_file = wheels_dir / "SHA256SUMS"
    assert sums_file.is_file(), f"Missing {sums_file}"
    lines = [ln.strip() for ln in sums_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    for ln in lines:
        expected, name = ln.split(None, 1)
        whl = wheels_dir / name
        assert whl.is_file(), f"Missing wheel {whl}"
        assert _sha256(whl) == expected, f"Wheel checksum mismatch: {name}"


def test_default_loaders_and_hand_mapping() -> None:
    paths = get_embodiment_paths()
    for key in ("usd_path", "urdf_path", "ik_solver_spec", "assembly_spec", "cameras_spec", "physics_baseline_spec"):
        assert paths[key].is_file(), f"Missing {key}: {paths[key]}"
    assembly = load_assembly_spec()
    assert "hand_mapping" in assembly
    assert "cameras" in load_cameras_spec()
    assert "hand_contact_material" in load_physics_baseline()
    for side in ("left", "right"):
        mapped = map_ryh5_6_to_15([0.85, 0.5, 0.7, 0.7, 0.7, 0.7], side=side)
        assert len(mapped) == 15
        assert all(k.startswith(f"{side}_h5_") for k in mapped)


def test_official_geniesim_ik() -> None:
    kin = G1Kinematics()
    init_state = {
        "idx01_body_joint1": 0.35,
        "idx02_body_joint2": 0.50,
        "idx21_arm_l_joint1": -1.6101,
        "idx22_arm_l_joint2": 1.1156,
        "idx23_arm_l_joint3": -0.6672,
        "idx24_arm_l_joint4": 1.4855,
        "idx25_arm_l_joint5": -1.1871,
        "idx26_arm_l_joint6": -0.9356,
        "idx27_arm_l_joint7": 0.1281,
        "idx61_arm_r_joint1": 0.3751,
        "idx62_arm_r_joint2": -1.3529,
        "idx63_arm_r_joint3": -0.6762,
        "idx64_arm_r_joint4": 1.5351,
        "idx65_arm_r_joint5": 0.2536,
        "idx66_arm_r_joint6": -0.4200,
        "idx67_arm_r_joint7": 0.7780,
    }
    poses = kin.fk(init_state)
    for side in ("right", "left"):
        frame = f"{side}_h5_base_link"
        target_p = poses[frame][:3, 3] + np.array([0.04, -0.03 if side == "right" else 0.03, 0.04])
        target_r = poses[frame][:3, :3]
        q_sol, diag = kin.solve_arm_ik(
            side,
            target_p,
            target_rot_w=target_r,
            current_joints=init_state,
            target_frame=frame,
        )
        assert diag["solver"] == "geniesim_ik_solver"
        assert diag["success"], f"{side} IK failed: {diag}"
        assert len(q_sol) == 7
        assert diag["position_error_m"] < 1e-3
        assert diag["rotation_error_rad"] < 0.02
    mid, aperture = kin.compute_pinch_midpoint_local("right", map_ryh5_6_to_15([0.85, 0, 0, 0, 0, 0], side="right"))
    assert mid.shape == (3,) and aperture > 0.08


if __name__ == "__main__":
    test_sdk_wheels_checksums()
    test_default_loaders_and_hand_mapping()
    test_official_geniesim_ik()
    print("PASS | All g1_ryh5_sdk tests passed.")
