# agibot-g1-ryh5-embodiment

Independent, framework-agnostic, versioned robot embodiment package for **Agibot G1 (120s)** + dual **Ruiyan RY-H5 (0615L/0615R)** dexterous hands + **3 calibrated cameras** (head, left wrist, right wrist).

## Design Principles

1. **Zero upper-platform dependency**: No RUABench, policy, VLM, scene, or task logic belongs in this repository. Upper-level benchmark/control frameworks consume `compiled/` read-only through a thin adapter config (world base pose, task-specific PD overrides, action spaces).
2. **Single Declarative Source of Truth (`spec/`)**:
   - `spec/assembly.yaml`: wrist-to-hand mounting chains (`arm_*_end_link -> *_tcp -> *_palm -> *_h5_base_link`), G1 arm joint limits, RY-H5 6→15 active-to-passive finger mapping.
   - `spec/cameras.yaml`: calibrated native resolutions, intrinsics `K`, distortion, and OpenCV/USD extrinsics for `head`, `right_wrist`, `left_wrist`.
   - `spec/physics_baseline.yaml`: PhysX articulation solver settings, compliant contact material, and baseline hand PD/armature/friction defaults.
3. **One-way compilation (`raw_sources/` + `spec/` → `compiled/`)**: Never edit files under `compiled/` by hand. Edit `spec/*.yaml` and re-run `tools/build_all.py`.
4. **Native moving camera hierarchy in OpenUSD**:
   - `/G1/body_link2/Head_Camera`
   - `/G1/right_h5_base_link/right_palm/Right_Wrist_Camera`
   - `/G1/left_h5_base_link/left_palm/Left_Wrist_Camera`
   All three cameras (and both palm shells / TCP frames) are nested directly inside moving PhysX rigid bodies, so they track torso and wrist motion natively in Isaac Sim, Isaac Lab, and any OpenUSD runtime without runtime reverse-kinematics workarounds.
5. **Portable self-contained deliverables**:
   - Copy `compiled/usd/` anywhere on its own (`g1_ryh5.usda` + bundled `g1_base/`).
   - Copy `compiled/urdf/` anywhere on its own (`g1_ryh5.urdf` + bundled `meshes/{g1,left,right}/`).

## Directory Layout

```text
agibot-g1-ryh5-embodiment/
├── VERSION
├── CHANGELOG.md
├── raw_sources/                  # Read-only upstream truth + SHA256SUMS
│   ├── agibot_g1_120s/           # Official Agibot G1 120s USD layers
│   ├── ry_h5_0615/               # Official Ruiyan RY-H5 0615L/0615R URDF/XML + 42 STLs
│   └── calibration_12181/        # Episode 12181 fixed-housing calibration reference
├── spec/                         # Only human-edited declarative specifications
│   ├── assembly.yaml
│   ├── cameras.yaml
│   └── physics_baseline.yaml
├── compiled/                     # Auto-generated portable robot deliverables
│   ├── usd/                      # Self-contained OpenUSD (g1_ryh5.usda + g1_base/)
│   ├── urdf/                     # Self-contained URDF (g1_ryh5.urdf + meshes/)
│   ├── ik/                       # Official GenieSim IK solver config (g1_solver.yaml)
│   └── manifest.json             # Input spec SHA-256 & compiled artifact metadata
├── sdk/                          # Framework-agnostic control SDK + official IK wheels
│   ├── wheels/                   # Official GenieSim ik_solver wheels + SHA256SUMS
│   └── g1_ryh5_sdk/              # Pure-Python SDK (G1Kinematics, map_ryh5_6_to_15, loaders)
├── pyproject.toml                # Editable / wheel install metadata for g1-ryh5-sdk
├── tools/                        # Standalone offline compiler & verifier
│   ├── common.py
│   ├── build_usd.py
│   ├── build_urdf.py
│   ├── build_all.py
│   └── verify_embodiment.py
└── tests/
    ├── test_specs.py             # Pure-Python spec & checksum tests (no Isaac Sim needed)
    └── test_sdk.py               # SDK, RY-H5 mapping, and official GenieSim IK tests
```

## Quick Usage

### 1. Consume in Isaac Sim / Isaac Lab
Point your platform's robot USD path to:
```
compiled/usd/g1_ryh5.usda
```
- Articulation root: `/G1` (64 active rigid bodies, 64 active joints, 48 actuated DOFs: 2 torso + 2 head + 14 dual-arm + 30 dual-hand).
- Calibrated USD cameras:
  - `/G1/body_link2/Head_Camera` (`1280x800`)
  - `/G1/right_h5_base_link/right_palm/Right_Wrist_Camera` (`848x480`)
  - `/G1/left_h5_base_link/left_palm/Left_Wrist_Camera` (`848x480`)

### 2. Consume in ROS 2 / Pinocchio / MuJoCo / Genesis / Drake
Load:
```
compiled/urdf/g1_ryh5.urdf
```
- All visual/collision STL paths are relative to `compiled/urdf/meshes/`.
- Camera optical frames (OpenCV convention: `+X` right, `+Y` down, `+Z` forward): `head_fit_optical`, `right_wrist_fit_optical`, `left_wrist_fit_optical`.
- Fingertip frames: `{left,right}_{thumb,index,middle,ring,pinky}_fingertip`.

### 3. Install & Use the Control SDK (`g1_ryh5_sdk` + Official GenieSim `ik_solver`)
```bash
# 1. Install the official GenieSim C++ IK wheel matching your Python version (cp311 / cp312)
pip install ./sdk/wheels/ik_solver-0.4.3-cp311-cp311-linux_x86_64.whl

# 2. Install the framework-agnostic control SDK in editable mode
pip install --no-deps -e .
```
```python
from g1_ryh5_sdk import G1Kinematics, map_ryh5_6_to_15

kin = G1Kinematics()  # loads compiled/urdf/g1_ryh5.urdf + compiled/ik/g1_solver.yaml
hand_q15 = map_ryh5_6_to_15([0.85, 0.65, 0.82, 0.82, 0.82, 0.82], side="right")
```

### 4. Rebuild & Verify After Editing `spec/*.yaml`
```bash
# Pure-Python spec & checksum verification (no Isaac Sim required)
python3 tests/test_specs.py

# SDK + official GenieSim IK verification
python tests/test_sdk.py

# Full compile (requires Python environment with OpenUSD / pxr)
python tools/build_all.py

# Full verification including isolated portability, URDF==USD FK, and live PhysX motion
python tools/verify_embodiment.py
```

## Provenance & Hardware Truth
- **Agibot G1 (120s)** base kinematics, collision/visual meshes, and physics layers: `raw_sources/agibot_g1_120s/`.
- **Ruiyan RY-H5 (0615L / 0615R)** 42 STL meshes, link masses/inertias, and finger kinematics: `raw_sources/ry_h5_0615/`.
- **Wrist-to-palm-to-H5 mounting & 3-camera extrinsics/intrinsics**: `raw_sources/calibration_12181/` (fixed-housing visual calibration from `episode_12181`).
