"""Framework-agnostic URDF FK and official GenieSim IK wrapper for Agibot G1 + RY-H5."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from g1_ryh5_sdk.paths import _load_yaml, get_embodiment_paths


def _as_vector(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return array


def _as_quaternion_wxyz(value, name: str) -> np.ndarray:
    quaternion = _as_vector(value, 4, name)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError(f"{name} must be nonzero")
    return quaternion / norm


def _transform(xyz, rpy) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_euler(
        "xyz", np.asarray(rpy, dtype=np.float64)
    ).as_matrix()
    result[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return result


def _rotation_from_wxyz(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (4,):
        quaternion = _as_quaternion_wxyz(array, name)
        return Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    if array.shape == (3, 3) and np.isfinite(array).all():
        return Rotation.from_matrix(array).as_matrix()
    raise ValueError(f"{name} must be a finite wxyz quaternion or 3x3 rotation matrix")


@dataclass(frozen=True)
class _UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray | None
    lower: float
    upper: float


class G1Kinematics:
    """URDF-derived FK and official GenieSim IK for both seven-DoF arms."""

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        ik_solver_config_path: str | Path | None = None,
    ):
        defaults = get_embodiment_paths()
        self.urdf_path = (
            Path(urdf_path).expanduser().resolve()
            if urdf_path is not None
            else defaults["urdf_path"]
        )
        self.ik_solver_config_path = (
            Path(ik_solver_config_path).expanduser().resolve()
            if ik_solver_config_path is not None
            else (
                self.urdf_path.parents[1] / "ik" / "g1_solver.yaml"
                if urdf_path is not None
                else defaults["ik_solver_spec"]
            )
        )
        self._ik_solvers: dict[str, Any] = {}
        root = ET.parse(self.urdf_path).getroot()
        self.link_names = tuple(link.attrib["name"] for link in root.findall("link"))
        link_set = set(self.link_names)
        self.joints: list[_UrdfJoint] = []
        self._joints_by_parent: dict[str, list[_UrdfJoint]] = {}
        child_links = set()
        for element in root.findall("joint"):
            origin_element = element.find("origin")
            xyz = (
                np.fromstring(origin_element.attrib.get("xyz", "0 0 0"), sep=" ")
                if origin_element is not None
                else np.zeros(3, dtype=np.float64)
            )
            rpy = (
                np.fromstring(origin_element.attrib.get("rpy", "0 0 0"), sep=" ")
                if origin_element is not None
                else np.zeros(3, dtype=np.float64)
            )
            if xyz.shape != (3,) or rpy.shape != (3,):
                raise ValueError(f"invalid origin in URDF joint {element.attrib['name']}")
            axis_element = element.find("axis")
            axis = (
                np.fromstring(axis_element.attrib["xyz"], sep=" ")
                if axis_element is not None
                else None
            )
            if axis is not None:
                if (
                    axis.shape != (3,)
                    or not np.isfinite(axis).all()
                    or np.linalg.norm(axis) < 1e-12
                ):
                    raise ValueError(f"invalid axis in URDF joint {element.attrib['name']}")
                axis = axis / np.linalg.norm(axis)
            limit_element = element.find("limit")
            if limit_element is None or element.attrib["type"] == "continuous":
                lower, upper = -math.inf, math.inf
            else:
                lower = float(limit_element.attrib.get("lower", -math.inf))
                upper = float(limit_element.attrib.get("upper", math.inf))
            parent = element.find("parent").attrib["link"]
            child = element.find("child").attrib["link"]
            if parent not in link_set or child not in link_set:
                raise ValueError(f"joint {element.attrib['name']} references an unknown link")
            joint = _UrdfJoint(
                name=element.attrib["name"],
                joint_type=element.attrib["type"],
                parent=parent,
                child=child,
                origin=_transform(xyz, rpy),
                axis=axis,
                lower=lower,
                upper=upper,
            )
            self.joints.append(joint)
            self._joints_by_parent.setdefault(parent, []).append(joint)
            child_links.add(child)
        roots = link_set - child_links
        if len(roots) != 1:
            raise ValueError(f"URDF must have one root link, found {sorted(roots)}")
        self.root_link = next(iter(roots))
        self.actuated_joint_names = tuple(
            joint.name for joint in self.joints if joint.joint_type != "fixed"
        )
        self.joint_limits = {
            joint.name: (joint.lower, joint.upper)
            for joint in self.joints
            if joint.joint_type != "fixed"
        }
        assembly_path = self.urdf_path.parents[2] / "spec" / "assembly.yaml"
        self.assembly_spec = _load_yaml(assembly_path) if assembly_path.is_file() else {}
        self.arm_joint_names = {
            side: self._assembly_arm_names(side) for side in ("left", "right")
        }
        for side, names in self.arm_joint_names.items():
            if len(names) != 7:
                raise ValueError(f"expected seven {side} arm joints")
            for name in names:
                if name not in self.joint_limits:
                    raise ValueError(f"arm joint {name} is missing from the URDF")
                assembly_limit = (
                    self.assembly_spec.get("arm_joints", {}).get(side, {}).get(name)
                )
                if assembly_limit is not None:
                    lower = max(
                        self.joint_limits[name][0], float(assembly_limit["lower_rad"])
                    )
                    upper = min(
                        self.joint_limits[name][1], float(assembly_limit["upper_rad"])
                    )
                    if lower > upper:
                        raise ValueError(f"inconsistent limits for {name}")
                    self.joint_limits[name] = (lower, upper)

    def _assembly_arm_names(self, side: str) -> tuple[str, ...]:
        configured = self.assembly_spec.get("arm_joints", {}).get(side)
        if configured:
            return tuple(configured)
        return tuple(
            joint.name
            for joint in self.joints
            if joint.joint_type != "fixed" and f"arm_{side[0]}_joint" in joint.name
        )

    def _joint_state(
        self, positions, names: Sequence[str] | None = None
    ) -> dict[str, float]:
        if isinstance(positions, Mapping):
            state = {str(name): float(value) for name, value in positions.items()}
        else:
            values = np.asarray(positions, dtype=np.float64).reshape(-1)
            target_names = tuple(names or self.actuated_joint_names)
            if values.size != len(target_names) or not np.isfinite(values).all():
                raise ValueError(
                    f"joint positions must contain {len(target_names)} finite values"
                )
            state = dict(zip(target_names, values.tolist()))
        for name, value in state.items():
            if not np.isfinite(value):
                raise ValueError(f"joint position is not finite: {name}")
        return state

    def _fk_internal(self, joint_positions, *, base_pos, base_quat_wxyz):
        state = self._joint_state(joint_positions)
        root_pose = np.eye(4, dtype=np.float64)
        root_pose[:3, :3] = Rotation.from_quat(
            _as_quaternion_wxyz(base_quat_wxyz, "base_quat_wxyz"), scalar_first=True
        ).as_matrix()
        root_pose[:3, 3] = _as_vector(base_pos, 3, "base_pos")
        poses = {self.root_link: root_pose}
        joint_frames = {}
        stack = [self.root_link]
        while stack:
            parent = stack.pop()
            for joint in self._joints_by_parent.get(parent, ()):
                joint_origin_world = poses[parent] @ joint.origin
                if joint.axis is None:
                    axis_world = None
                else:
                    axis_world = joint_origin_world[:3, :3] @ joint.axis
                value = state.get(joint.name, 0.0)
                motion = np.eye(4, dtype=np.float64)
                if joint.joint_type in {"revolute", "continuous"}:
                    motion[:3, :3] = Rotation.from_rotvec(joint.axis * value).as_matrix()
                elif joint.joint_type == "prismatic":
                    motion[:3, 3] = joint.axis * value
                poses[joint.child] = joint_origin_world @ motion
                joint_frames[joint.name] = (joint_origin_world, axis_world)
                stack.append(joint.child)
        if len(poses) != len(self.link_names):
            missing = sorted(set(self.link_names) - set(poses))
            raise ValueError(f"URDF kinematic tree did not reach links: {missing}")
        return poses, joint_frames

    def fk(
        self,
        joint_positions,
        *,
        base_pos=(0, 0, 0),
        base_quat_wxyz=(1, 0, 0, 0),
    ) -> dict[str, np.ndarray]:
        """Return world-frame homogeneous poses for every URDF link."""
        poses, _ = self._fk_internal(
            joint_positions, base_pos=base_pos, base_quat_wxyz=base_quat_wxyz
        )
        return {name: pose.copy() for name, pose in poses.items()}

    def _coerce_state(self, positions, sequence_names: Sequence[str] | None = None):
        if positions is None:
            return {}
        if isinstance(positions, Mapping):
            return self._joint_state(positions)
        values = np.asarray(positions, dtype=np.float64).reshape(-1)
        if sequence_names is not None and values.size == len(sequence_names):
            return self._joint_state(values, sequence_names)
        return self._joint_state(values)

    def _arm_limits(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        limits = [self.joint_limits[name] for name in self.arm_joint_names[side]]
        return (
            np.asarray([item[0] for item in limits]),
            np.asarray([item[1] for item in limits]),
        )

    def _state_with_arm(
        self, state: dict[str, float], side: str, values: np.ndarray
    ) -> dict[str, float]:
        result = dict(state)
        result.update(zip(self.arm_joint_names[side], values.tolist()))
        return result

    def _get_ik_solver(self, side: str):
        solver = self._ik_solvers.get(side)
        if solver is not None:
            return solver
        import ik_solver

        part = (
            ik_solver.RobotPart.RIGHT_ARM
            if side == "right"
            else ik_solver.RobotPart.LEFT_ARM
        )
        solver = ik_solver.Solver(
            part,
            str(self.urdf_path),
            str(self.ik_solver_config_path),
        )
        assert len(solver.get_current_state()) == 7
        self._ik_solvers[side] = solver
        return solver

    def solve_arm_ik(
        self,
        side,
        target_pos_w,
        target_rot_w=None,
        current_joints=None,
        *,
        target_frame=None,
        local_offset=(0, 0, 0),
        base_pos=(0, 0, 0),
        base_quat_wxyz=(1, 0, 0, 0),
        max_iters=40,
        pos_tol=1e-3,
        rot_tol=0.02,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Solve an arm target with the official GenieSim IK solver."""
        if side not in self.arm_joint_names:
            raise ValueError("side must be 'left' or 'right'")
        if max_iters <= 0 or pos_tol <= 0 or rot_tol <= 0:
            raise ValueError("max_iters and IK tolerances must be positive")
        target_position = _as_vector(target_pos_w, 3, "target_pos_w")
        offset = _as_vector(local_offset, 3, "local_offset")
        target_rotation = (
            None
            if target_rot_w is None
            else _rotation_from_wxyz(target_rot_w, "target_rot_w")
        )
        frame_name = target_frame or f"{side}_h5_base_link"
        if frame_name not in self.link_names:
            raise ValueError(f"unknown target frame: {frame_name}")
        end_link = "arm_r_end_link" if side == "right" else "arm_l_end_link"
        arm_names = self.arm_joint_names[side]
        state = self._coerce_state(current_joints, arm_names)
        lower, upper = self._arm_limits(side)
        q_init = np.asarray(
            [state.get(name, 0.0) for name in arm_names], dtype=np.float64
        )
        if not np.isfinite(q_init).all():
            raise ValueError("current_joints must contain finite values")
        q_init = np.clip(q_init, lower, upper)

        poses = self.fk(state, base_pos=base_pos, base_quat_wxyz=base_quat_wxyz)
        if target_rotation is None:
            target_rotation = poses[frame_name][:3, :3].copy()
        target_rotation = Rotation.from_matrix(target_rotation).as_matrix()

        if frame_name != end_link:
            path = [(end_link, ())]
            fixed_path = None
            while path:
                parent, joints = path.pop()
                for joint in self._joints_by_parent.get(parent, ()):
                    next_joints = joints + (joint,)
                    if joint.child == frame_name:
                        fixed_path = next_joints
                        break
                    path.append((joint.child, next_joints))
                if fixed_path is not None:
                    break
            if fixed_path is None or any(
                joint.joint_type != "fixed" for joint in fixed_path
            ):
                raise ValueError(
                    f"target frame must be rigidly fixed relative to {end_link}: {frame_name}"
                )

        t_world_arm_base = poses["arm_base_link"]
        t_end_to_frame = np.linalg.inv(poses[end_link]) @ poses[frame_name]
        t_frame_to_point = np.eye(4, dtype=np.float64)
        t_frame_to_point[:3, 3] = offset
        t_end_to_point = t_end_to_frame @ t_frame_to_point
        t_world_point = np.eye(4, dtype=np.float64)
        t_world_point[:3, :3] = target_rotation
        t_world_point[:3, 3] = target_position
        t_arm_base_end = (
            np.linalg.inv(t_world_arm_base)
            @ t_world_point
            @ np.linalg.inv(t_end_to_point)
        )

        solver = self._get_ik_solver(side)
        solver.sync_target_with_joints(q_init)
        solver.update_target_mat(t_arm_base_end[:3, 3], t_arm_base_end[:3, :3])

        def evaluate(values):
            full_state = self._state_with_arm(state, side, values)
            current_poses = self.fk(
                full_state, base_pos=base_pos, base_quat_wxyz=base_quat_wxyz
            )
            frame_pose = current_poses[frame_name]
            point_pose = frame_pose @ t_frame_to_point
            position_error = float(np.linalg.norm(target_position - point_pose[:3, 3]))
            rotation_error = float(
                np.linalg.norm(
                    Rotation.from_matrix(
                        target_rotation @ frame_pose[:3, :3].T
                    ).as_rotvec()
                )
            )
            return position_error, rotation_error, full_state

        q_result = q_init
        position_error, rotation_error, result_state = evaluate(q_result)
        iterations = 0
        for iteration in range(1, int(max_iters) + 1):
            q = np.asarray(solver.solve(), dtype=np.float64).reshape(-1)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise RuntimeError("GenieSim IK solver returned a non-finite 7-DoF state")
            q_result = np.clip(q, lower, upper)
            position_error, rotation_error, result_state = evaluate(q_result)
            iterations = iteration
            if not np.isfinite(position_error) or not np.isfinite(rotation_error):
                raise RuntimeError("GenieSim IK solver produced non-finite diagnostics")
            if position_error <= pos_tol and rotation_error <= rot_tol:
                break

        joint_result = {name: float(result_state[name]) for name in arm_names}
        diagnostics = {
            "solver": "geniesim_ik_solver",
            "success": position_error <= pos_tol and rotation_error <= rot_tol,
            "position_error_m": position_error,
            "rotation_error_rad": rotation_error,
            "iterations": iterations,
            "target_frame": frame_name,
            "target_position_w": target_position.tolist(),
            "target_rotation_w": target_rotation.tolist(),
        }
        return joint_result, diagnostics

    def compute_pinch_midpoint_local(
        self,
        side,
        hand_joints_15,
        current_joints=None,
    ) -> tuple[np.ndarray, float]:
        """Return the pinch midpoint and aperture in the selected H5 base frame."""
        if side not in {"left", "right"}:
            raise ValueError("side must be 'left' or 'right'")
        joint_order = self.assembly_spec.get("hand_mapping", {}).get("joint_order")
        if not joint_order or len(joint_order) != 15:
            raise ValueError("assembly spec does not define the 15-joint RY-H5 order")
        full_names = [f"{side}_h5_{name}" for name in joint_order]
        if isinstance(hand_joints_15, Mapping):
            hand_state = {}
            for bare_name, full_name in zip(joint_order, full_names):
                if full_name in hand_joints_15:
                    hand_state[full_name] = float(hand_joints_15[full_name])
                elif bare_name in hand_joints_15:
                    hand_state[full_name] = float(hand_joints_15[bare_name])
                else:
                    raise ValueError(f"missing hand joint: {full_name}")
        else:
            values = np.asarray(hand_joints_15, dtype=np.float64).reshape(-1)
            if values.size != 15 or not np.isfinite(values).all():
                raise ValueError("hand_joints_15 must contain 15 finite values")
            hand_state = dict(zip(full_names, values.tolist()))
        state = self._coerce_state(current_joints, self.arm_joint_names[side])
        state.update(hand_state)
        poses = self.fk(state)
        base_name = f"{side}_h5_base_link"
        thumb_name = f"{side}_thumb_fingertip"
        index_name = f"{side}_index_fingertip"
        middle_name = f"{side}_middle_fingertip"
        for name in (base_name, thumb_name, index_name, middle_name):
            if name not in poses:
                raise ValueError(f"URDF is missing required pinch frame: {name}")
        base_inverse = np.linalg.inv(poses[base_name])

        def local_point(name):
            point = np.ones(4, dtype=np.float64)
            point[:3] = poses[name][:3, 3]
            return (base_inverse @ point)[:3]

        thumb = local_point(thumb_name)
        finger_midpoint = 0.5 * (local_point(index_name) + local_point(middle_name))
        return 0.5 * (thumb + finger_midpoint), float(
            np.linalg.norm(thumb - finger_midpoint)
        )
