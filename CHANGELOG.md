# Changelog

## v1.0.0 (2026-12-22)

- Initial standalone, framework-agnostic release of the Agibot G1 (120s) + Ruiyan RY-H5 (0615L/0615R) + 3-camera embodiment package.
- Locked all 61 upstream source files under `raw_sources/` with `SHA256SUMS` (official Agibot G1 120s base USD, official 42 RY-H5 0615L/0615R STLs + URDF/XML inertias, and episode_12181 calibration reference).
- Consolidated all assembly mounts, camera extrinsics/intrinsics, finger 6→15 mapping, and PhysX baseline defaults into declarative `spec/*.yaml`.
- Compiled self-contained `compiled/usd/g1_ryh5.usda` (with bundled `g1_base/`) featuring:
  - Native moving RigidBody parenting for `right_palm`, `left_palm`, `right_tcp`, `left_tcp`, `Head_Camera`, `Right_Wrist_Camera`, and `Left_Wrist_Camera`.
  - Properly mirrored `localRot0` + `localRot1` frames for all 15 `-Z` revolute finger joints (right thumb `mjoint11` and 14 left-hand finger joints), verified in live PhysX.
  - Unified hand PD drive defaults matching `spec/physics_baseline.yaml`.
- Compiled self-contained `compiled/urdf/g1_ryh5.urdf` (48 actuated DOFs + bundled G1 and 42 RY-H5 STLs) with exact 0.000 mm zero-pose FK agreement with OpenUSD.
