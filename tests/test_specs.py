"""Pure-Python specification, checksum, and URDF consistency tests (no Isaac Sim required)."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.common import load_specs, map_hand_6_to_15, mount_transforms, resolve_repo_path, sha256_file


def test_raw_sources_checksums() -> None:
    sums = ROOT / "raw_sources/SHA256SUMS"
    lines = [ln.strip() for ln in sums.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 61, f"Expected 61 raw source entries, got {len(lines)}"
    for ln in lines:
        expected, rel = ln.split(None, 1)
        target = ROOT / "raw_sources" / rel
        assert target.is_file(), f"Missing {target}"
        assert sha256_file(target) == expected, f"Checksum mismatch: {rel}"


def test_specs_match_calibration_truth() -> None:
    assembly, cameras_spec, physics = load_specs(ROOT)
    cal_cams = json.loads(resolve_repo_path(assembly["sources"]["calibration_cameras_json"], ROOT).read_text(encoding="utf-8"))
    for cname, ccfg in cameras_spec["cameras"].items():
        ref = cal_cams[ccfg["source_key"]]
        ref_center = np.asarray(ref["center_m"], dtype=np.float64)
        ref_R = np.asarray(ref["R_parent_to_opencv"], dtype=np.float64)
        if ccfg["parent_frame"] in ("right_h5_base_link", "left_h5_base_link"):
            mkey = "right_hand" if ccfg["parent_frame"].startswith("right_") else "left_hand"
            T_h5_palm = mount_transforms(assembly["mounts"][mkey])["T_h5_palm"]
            ref_center = T_h5_palm[:3, 3] + T_h5_palm[:3, :3] @ ref_center
            ref_R = ref_R @ T_h5_palm[:3, :3].T
        assert np.allclose(ccfg["K"], ref["K"], atol=1e-12)
        assert np.allclose(ccfg["center_m"], ref_center, atol=1e-12)
        assert np.allclose(ccfg["R_parent_to_opencv"], ref_R, atol=1e-12)
        assert ccfg["usd_parent_path"].startswith("/G1/")

    for key in ("right_hand", "left_hand"):
        mt = mount_transforms(assembly["mounts"][key])
        assert np.allclose(mt["T_parent_h5"] @ mt["T_h5_palm"], mt["T_parent_palm"], atol=1e-12)
        assert np.allclose(mt["T_parent_h5"] @ mt["T_h5_tcp"], mt["T_parent_tcp"], atol=1e-12)

    assert physics["hand_joint_defaults"]["proximal_drive"]["stiffness"] == physics["actuators"]["hand_proximal"]["stiffness"]
    assert physics["hand_joint_defaults"]["distal_drive"]["stiffness"] == physics["actuators"]["hand_distal"]["stiffness"]


def test_hand_mapping_contract() -> None:
    assembly, _, _ = load_specs(ROOT)
    open_q = map_hand_6_to_15([0, 0, 0, 0, 0, 0], assembly)
    mid_q = map_hand_6_to_15([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], assembly)
    closed_q = map_hand_6_to_15([1, 1, 1, 1, 1, 1], assembly)
    assert len(open_q) == 15
    for jn, (lo, hi) in assembly["hand_mapping"]["joint_limits_rad"].items():
        assert lo <= open_q[jn] <= mid_q[jn] <= closed_q[jn] <= hi


def test_compiled_urdf_self_contained() -> None:
    assembly, _, _ = load_specs(ROOT)
    urdf_path = resolve_repo_path(assembly["outputs"]["urdf_file"], ROOT)
    assert urdf_path.is_file(), "Run tools/build_all.py first"
    root = ET.parse(urdf_path).getroot()
    meshes = {m.attrib["filename"] for m in root.findall(".//mesh")}
    assert len(meshes) >= 50
    for rel in meshes:
        assert (urdf_path.parent / rel).is_file(), f"Missing mesh {rel}"
    for link in root.findall("link"):
        iner = link.find("inertial")
        if iner is None:
            continue
        lname = link.attrib["name"]
        orig = iner.find("origin")
        if orig is not None:
            for attr in ("xyz", "rpy"):
                vals = [float(v) for v in orig.attrib.get(attr, "0 0 0").split()]
                assert len(vals) == 3 and all(np.isfinite(vals)), f"Non-finite inertial {attr} on {lname}: {vals}"
        mass_el = iner.find("mass")
        if mass_el is not None:
            m = float(mass_el.attrib["value"])
            assert np.isfinite(m) and m >= 0.0, f"Invalid inertial mass on {lname}: {m}"
        inertia_el = iner.find("inertia")
        if inertia_el is not None:
            for attr in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                v = float(inertia_el.attrib[attr])
                assert np.isfinite(v), f"Non-finite inertia {attr} on {lname}: {v}"
            for attr in ("ixx", "iyy", "izz"):
                assert float(inertia_el.attrib[attr]) >= 0.0, f"Negative {attr} on {lname}"


if __name__ == "__main__":
    test_raw_sources_checksums()
    test_specs_match_calibration_truth()
    test_hand_mapping_contract()
    test_compiled_urdf_self_contained()
    print("PASS | All pure-Python embodiment tests passed.")
