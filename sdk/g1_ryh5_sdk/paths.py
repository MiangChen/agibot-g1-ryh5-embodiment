"""Read-only path and declarative YAML loaders for agibot-g1-ryh5-embodiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


EMBODIMENT_ROOT: Path = Path(__file__).resolve().parents[2]


def _load_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return value


def get_embodiment_paths(root: str | Path | None = None) -> dict[str, Path]:
    """Return canonical resolved paths for the embodiment assets and specs."""
    base = Path(root).expanduser().resolve() if root is not None else EMBODIMENT_ROOT
    return {
        "embodiment_root": base,
        "usd_path": base / "compiled" / "usd" / "g1_ryh5.usda",
        "urdf_path": base / "compiled" / "urdf" / "g1_ryh5.urdf",
        "ik_solver_spec": base / "compiled" / "ik" / "g1_solver.yaml",
        "assembly_spec": base / "spec" / "assembly.yaml",
        "cameras_spec": base / "spec" / "cameras.yaml",
        "physics_baseline_spec": base / "spec" / "physics_baseline.yaml",
        "sdk_wheels_dir": base / "sdk" / "wheels",
    }


def load_assembly_spec(root: str | Path | None = None) -> dict[str, Any]:
    return _load_yaml(get_embodiment_paths(root)["assembly_spec"])


def load_cameras_spec(root: str | Path | None = None) -> dict[str, Any]:
    return _load_yaml(get_embodiment_paths(root)["cameras_spec"])


def load_physics_baseline(root: str | Path | None = None) -> dict[str, Any]:
    return _load_yaml(get_embodiment_paths(root)["physics_baseline_spec"])
