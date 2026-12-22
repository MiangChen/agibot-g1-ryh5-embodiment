"""Shared declarative spec loaders and exact kinematic/camera transforms.

Zero dependencies on any upper-level benchmark or policy framework.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "spec"


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_specs(root: Path = REPO_ROOT) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec_dir = Path(root) / "spec"
    assembly = load_yaml(spec_dir / "assembly.yaml")
    cameras = load_yaml(spec_dir / "cameras.yaml")
    physics = load_yaml(spec_dir / "physics_baseline.yaml")
    return assembly, cameras, physics


def resolve_repo_path(rel_path: str | Path, root: Path = REPO_ROOT) -> Path:
    path = Path(rel_path)
    return path if path.is_absolute() else (Path(root) / path).resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mat4_from_xyz_rot(xyz: list[float] | np.ndarray, rot_mat: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.asarray(rot_mat, dtype=np.float64)
    m[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return m


def mat4_from_xyz_rpy(xyz: list[float] | np.ndarray, rpy: list[float] | np.ndarray) -> np.ndarray:
    rot_mat = Rotation.from_euler("xyz", np.asarray(rpy, dtype=np.float64)).as_matrix()
    return mat4_from_xyz_rot(xyz, rot_mat)


def quat_wxyz_from_matrix(rot_mat: np.ndarray) -> tuple[float, float, float, float]:
    q = Rotation.from_matrix(np.asarray(rot_mat, dtype=np.float64)).as_quat(scalar_first=True)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def rpy_xyz_from_matrix(rot_mat: np.ndarray) -> list[float]:
    angles = Rotation.from_matrix(np.asarray(rot_mat, dtype=np.float64)).as_euler("xyz")
    return [float(a) for a in angles]


def mount_transforms(mount_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute exact 4x4 transforms solely from spec/assembly.yaml mount definitions."""
    T_parent_tcp = mat4_from_xyz_rpy(
        mount_cfg["tcp_in_parent"]["xyz_m"],
        mount_cfg["tcp_in_parent"]["rpy_rad"],
    )
    T_tcp_palm = mat4_from_xyz_rpy(
        mount_cfg["palm_in_tcp"]["xyz_m"],
        mount_cfg["palm_in_tcp"]["rpy_rad"],
    )
    T_palm_h5 = mat4_from_xyz_rpy(
        mount_cfg["h5_in_palm"]["xyz_m"],
        mount_cfg["h5_in_palm"]["rpy_rad"],
    )
    T_parent_palm = T_parent_tcp @ T_tcp_palm
    T_parent_h5 = T_parent_palm @ T_palm_h5
    T_h5_palm = np.linalg.inv(T_palm_h5)
    T_h5_tcp = np.linalg.inv(T_tcp_palm @ T_palm_h5)
    return {
        "T_parent_tcp": T_parent_tcp,
        "T_tcp_palm": T_tcp_palm,
        "T_palm_h5": T_palm_h5,
        "T_parent_palm": T_parent_palm,
        "T_parent_h5": T_parent_h5,
        "T_h5_palm": T_h5_palm,
        "T_h5_tcp": T_h5_tcp,
    }


def camera_local_pose_usd(cam_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (position_m, R_parent_to_usd) for OpenGL/USD (+X right, +Y up, -Z forward)."""
    R_cv = np.asarray(cam_cfg["R_parent_to_opencv"], dtype=np.float64)
    opencv_to_usd = np.diag([1.0, -1.0, -1.0])
    R_usd = R_cv.T @ opencv_to_usd
    pos = np.asarray(cam_cfg["center_m"], dtype=np.float64)
    return pos, R_usd


def camera_local_pose_opencv(cam_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (position_m, R_optical_in_parent) for ROS/OpenCV (+X right, +Y down, +Z forward)."""
    R_cv = np.asarray(cam_cfg["R_parent_to_opencv"], dtype=np.float64)
    pos = np.asarray(cam_cfg["center_m"], dtype=np.float64)
    return pos, R_cv.T


def map_hand_6_to_15(active6: list[float] | np.ndarray, assembly_spec: dict[str, Any]) -> dict[str, float]:
    """Map 6 normalized active channels [0..1] to 15 RY-H5 active revolute joint targets (rad)."""
    u = np.clip(np.asarray(active6, dtype=np.float64).reshape(6), 0.0, 1.0)
    hm = assembly_spec["hand_mapping"]
    scales = np.asarray([ch["max_deg"] for ch in hm["active_channels"]], dtype=np.float64)
    deg = u * scales
    polys = hm["pip_polynomials_deg"]
    limits = hm["joint_limits_rad"]

    raw_deg = {
        "mjoint11": deg[0],
        "mjoint12": deg[1],
        "mjoint13": float(np.polyval(polys["thumb"], deg[1])),
        "sjoint21": deg[2],
        "sjoint22": float(np.polyval(polys["index"], deg[2])),
        "sjoint23": deg[2],
        "zjoint31": deg[3],
        "zjoint32": float(np.polyval(polys["middle"], deg[3])),
        "zjoint33": deg[3],
        "wjoint41": deg[4],
        "wjoint42": float(np.polyval(polys["ring"], deg[4])),
        "wjoint43": deg[4],
        "xjoint51": deg[5],
        "xjoint52": float(np.polyval(polys["pinky"], deg[5])),
        "xjoint53": deg[5],
    }
    out: dict[str, float] = {}
    for jname in hm["joint_order"]:
        lo, hi = limits[jname]
        out[jname] = float(np.clip(math.radians(raw_deg[jname]), lo, hi))
    return out
