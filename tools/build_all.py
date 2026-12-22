"""Single-command compiler for all agibot-g1-ryh5-embodiment artifacts.

Compiles spec/*.yaml + raw_sources/ into:
  - compiled/usd/   (self-contained OpenUSD + bundled g1_base/)
  - compiled/urdf/  (self-contained URDF + meshes/{g1,left,right}/)
  - compiled/manifest.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_urdf import build_urdf
from tools.build_usd import build_usd
from tools.common import load_specs, sha256_file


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
        assembly, _, _ = load_specs(ROOT)
        usd_summary = build_usd(ROOT)
        urdf_summary = build_urdf(ROOT)
        manifest = {
            "embodiment_id": assembly["embodiment_id"],
            "version": assembly["version"],
            "spec_sha256": {
                "assembly.yaml": sha256_file(ROOT / "spec/assembly.yaml"),
                "cameras.yaml": sha256_file(ROOT / "spec/cameras.yaml"),
                "physics_baseline.yaml": sha256_file(ROOT / "spec/physics_baseline.yaml"),
            },
            "compiled": {
                "usd": {
                    "path": usd_summary["usd_file"],
                    "active_rigid_bodies": usd_summary["active_rigid_bodies"],
                    "active_joints": usd_summary["active_joints"],
                    "cameras": usd_summary["cameras"],
                },
                "urdf": urdf_summary,
                "ik_solver": {
                    "path": assembly["outputs"]["ik_solver_config"],
                    "sha256": sha256_file(ROOT / assembly["outputs"]["ik_solver_config"]),
                },
            },
        }
        out_path = ROOT / assembly["outputs"]["manifest_file"]
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return 0
    finally:
        launcher.app.close()


if __name__ == "__main__":
    raise SystemExit(main())
