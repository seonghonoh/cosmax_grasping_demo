# COSMAX Sim-to-Real Grasping

This staging repository preserves the current COSMAX simulation-to-real grasping workflow without flattening or renaming the original project folders. It is intended for sharing a reproducible pipeline with another lab member:

1. generate or optimize grasp poses,
2. validate generated poses with floating-hand simulation,
3. run Panda + Tesollo simulation,
4. export the trajectory for one manually selected grasp index,
5. adapt the exported candidate for real-robot testing.

## Project Roles

- `cosmax_grasp_gen/`: grasp pose generation, optimization, diagnostics, and newer floating-hand validation scripts.
- `cosmax_multigrasp/`: earlier floating-hand loading, grasp validation, and DG-5F-M diagnostic scripts.
- `cosmax_panda_tesollo/`: Panda + Tesollo simulation, USD/URDF build helpers, recording utilities, and selected-grasp trajectory export.
- `examples/`: small demo artifacts copied from verified local runs.
- `external/`: notes for dependencies and assets intentionally not committed.

## Environment Assumptions

IsaacSim and IsaacLab must be installed locally. Simulation commands use the `isaaclab` conda environment. Grasp synthesis uses the separate `grasp_synth` environment.

Third-party repositories are not committed. Restore them according to `external/README.md` before running scripts that import those packages.

## Asset Policy

This repository includes source assets required to reproduce the current workflow: DG-5F-M URDF/USD, visual meshes, collision geometry, contact candidate JSON, object USD/mesh assets, Panda + Tesollo build scripts, and selected example artifacts under `examples/`. Local IsaacSim Panda assets are not committed; restore `cosmax_panda_tesollo/assets/panda/panda_arm.urdf` and `cosmax_panda_tesollo/assets/panda/meshes/` before rebuilding Panda USDs. Generated USDs, logs, videos, and trajectory outputs under `outputs/` are not committed because they can be regenerated; only curated demo artifacts are kept under `examples/`.

## System Flow and Modeling Assumptions

Grasp poses are generated in `cosmax_grasp_gen` with simplified DG-5F-M collision geometry from `dg5f_right_primitive.urdf` and contact candidates from `dg5fm_contact_candidates.json`; the current example pool is a 6 cm cube C11 init-reset run. A grasp candidate is manually selected by `--idx`. `step5_planning_to_lift.py` converts the selected object-relative wrist pose into a world-frame target wrist SE(3), then drives the Panda with IK-based interpolation/ramping through home, pre-grasp, grasp, lift, and hold; this is not a full collision-aware motion planner. The Tesollo hand closes from the generated grasp `q` with close and squeeze margins under PD control, the arm lifts after closure, and the script can export the executed single-run trajectory to NPZ for real-robot review.

## Regenerate Grasp Poses

From `cosmax_grasp_gen/`, use the C11 synthesis script as the current cube baseline:

```bash
conda activate grasp_synth
bash scripts/run_c11_init_reset_synth.sh
```

To change cube size, review `GRASP_SYNTH_CUBE_HALF`, object code, and script-level cube-size assumptions before running synthesis. For non-cube objects, use the existing object assets and object-specific run scripts as references.

## Floating-Hand Validation

Run validation from `cosmax_grasp_gen/` after generating a grasp pool:

```bash
conda activate isaaclab
bash scripts/run_c11_lift_verify.sh
```

Older import and validation paths remain under `cosmax_multigrasp/scripts/`, especially `06_import_grasp.py`, `07_grasp_trajectory.py`, and `14_grasp_phased.py`.

## Panda + Tesollo Simulation

Before rebuilding Panda + Tesollo USD assets, restore local Panda assets from an IsaacSim/IsaacLab installation into:

- `cosmax_panda_tesollo/assets/panda/panda_arm.urdf`
- `cosmax_panda_tesollo/assets/panda/meshes/`

Use the helper script with either a source directory argument or `PANDA_ASSET_DIR`. The source directory must contain `panda_arm.urdf` and `meshes/`. Restored Panda assets are ignored by git.

```bash
cd cosmax_panda_tesollo
bash scripts/restore_panda_assets_local.sh /path/to/panda/assets
```

Local development example only, using the original workspace as the asset source:

```bash
cd /home/shnoh/projects/cosmax-sim2real-grasping/cosmax_panda_tesollo
bash scripts/restore_panda_assets_local.sh /home/shnoh/projects/cosmax_panda_tesollo/assets/panda
```

Then rebuild USD assets from `cosmax_panda_tesollo/`:

```bash
conda activate isaaclab
PYTHONPATH=. python scripts/build_panda_cosmax_hand_usd.py
PYTHONPATH=. python scripts/rebuild_arm_usd.py
```

Then run the selected-grasp simulator:

```bash
PYTHONPATH=. python scripts/step5_planning_to_lift.py --idx 0 --hold_seconds 2
```

## Export Selected-Grasp Trajectory

The exporter records the trajectory already executed by the simulator for one selected grasp index:

```bash
cd cosmax_panda_tesollo
conda activate isaaclab
PYTHONPATH=. python scripts/step5_planning_to_lift.py \
  --idx 0 \
  --headless \
  --hold_seconds 1 \
  --export_trajectory outputs/trajectories/demo_idx0.npz
```

This is not batch grasp export, automatic grasp selection, or a real-robot planner.

## NPZ Schema

Exported trajectories contain:

- `time_s`: timestamps in seconds.
- `phase_id`, `phase_name`: simulator phase labels.
- `panda_joint_names`, `tesollo_joint_names`: joint order.
- `panda_q_cmd_rad`, `tesollo_q_cmd_rad`: command candidates in radians.
- `panda_q_meas_rad`, `tesollo_q_meas_rad`: simulated measured joint positions in radians.
- `panda_link7_pose_world`, `dg5fm_mount_pose_world`, `object_pose_world`: world poses as position meters plus quaternion `wxyz`.
- `metadata_json`: source grasp index, source grasp pool, object settings, timing, units, frames, and warnings.

## Real-Robot Safety

The NPZ command arrays are real-robot trajectory candidates only. Before robot execution, confirm joint names and order, joint limits, velocity and acceleration limits, timing, controller mode, collision scene, object placement, emergency stop behavior, and Tesollo command conventions. Start with slow no-object dry runs.

## Known Portability Issues

Some copied scripts still contain absolute local paths from the original workspace. Panda assets may need to be restored from the local IsaacSim installation. Generated USD files under `outputs/` were intentionally excluded unless later confirmed to contain non-reproducible manual edits.
