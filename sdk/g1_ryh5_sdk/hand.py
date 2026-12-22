"""RY-H5 dexterous hand 6-to-15 coupled joint mapping."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from g1_ryh5_sdk.paths import load_assembly_spec


def map_ryh5_6_to_15(
    channels_6,
    assembly_spec: Mapping[str, Any] | None = None,
    *,
    side: str = "right",
) -> dict[str, float]:
    """Map normalized RY-H5 active channels [0..1]^6 to clipped joint angles in radians."""
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    spec = load_assembly_spec() if assembly_spec is None else assembly_spec
    channels = np.clip(np.asarray(channels_6, dtype=np.float64).reshape(6), 0.0, 1.0)
    hand_mapping = spec["hand_mapping"]
    scales = np.asarray(
        [channel["max_deg"] for channel in hand_mapping["active_channels"]],
        dtype=np.float64,
    )
    degrees = channels * scales
    polynomials = hand_mapping["pip_polynomials_deg"]
    raw_degrees = {
        "mjoint11": degrees[0],
        "mjoint12": degrees[1],
        "mjoint13": float(np.polyval(polynomials["thumb"], degrees[1])),
        "sjoint21": degrees[2],
        "sjoint22": float(np.polyval(polynomials["index"], degrees[2])),
        "sjoint23": degrees[2],
        "zjoint31": degrees[3],
        "zjoint32": float(np.polyval(polynomials["middle"], degrees[3])),
        "zjoint33": degrees[3],
        "wjoint41": degrees[4],
        "wjoint42": float(np.polyval(polynomials["ring"], degrees[4])),
        "wjoint43": degrees[4],
        "xjoint51": degrees[5],
        "xjoint52": float(np.polyval(polynomials["pinky"], degrees[5])),
        "xjoint53": degrees[5],
    }
    result: dict[str, float] = {}
    for joint_name in hand_mapping["joint_order"]:
        lower, upper = hand_mapping["joint_limits_rad"][joint_name]
        radians = math.radians(raw_degrees[joint_name])
        result[f"{side}_h5_{joint_name}"] = float(np.clip(radians, lower, upper))
    return result
