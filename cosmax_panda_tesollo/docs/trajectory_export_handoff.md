# Trajectory Export Handoff

## Goal

Export the trajectory executed by the current Panda + Tesollo simulator for one manually selected grasp index. This is not batch grasp export, automatic grasp selection, or a real-robot planner.

## System Flow and Modeling Assumptions

The example grasp pool was generated for a 6 cm cube using simplified DG-5F-M collision geometry from `cosmax_grasp_gen/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf` and contact candidates from `dg5fm_contact_candidates.json`. A single candidate is selected manually with `--idx`; no automatic grasp selection is performed in this exporter. The selected grasp stores an object-relative wrist pose, which `step5_planning_to_lift.py` converts into a world-frame wrist target before computing Panda link7 targets. Panda motion is IK-based interpolation/ramping through home, pre-grasp, grasp, lift, and hold, not a full collision-aware planner. Tesollo closes from the generated grasp `q` with additional close/squeeze margins using PD control. After closure, the Panda lifts and the exporter records the executed command/measured trajectory for that single run.

## Modified Source File

- `scripts/step5_planning_to_lift.py`
- Added optional `--export_trajectory` support for single-run NPZ export.

## Main Export Commands

Headless trajectory export:

```bash
cd cosmax_panda_tesollo
PYTHONPATH=. python scripts/step5_planning_to_lift.py \
  --idx 0 \
  --headless \
  --hold_seconds 1 \
  --export_trajectory outputs/trajectories/demo_idx0.npz
```

GUI visual check:

```bash
PYTHONPATH=. python scripts/step5_planning_to_lift.py \
  --idx 0 \
  --hold_seconds 2 \
  --export_trajectory outputs/trajectories/demo_idx0_gui_check.npz
```

Recording run:

```bash
PYTHONPATH=. python scripts/step5_planning_to_lift.py \
  --idx 0 \
  --headless \
  --hold_seconds 2 \
  --record \
  --record_dir outputs/videos/demo_idx0_lift \
  --export_trajectory outputs/trajectories/demo_idx0_record_check.npz
```

## Generated Artifacts

Trajectory files:

- `outputs/trajectories/demo_idx0.npz`
- `outputs/trajectories/demo_idx0_gui_check.npz`
- `outputs/trajectories/demo_idx0_record_check.npz`

Video and still outputs:

- `outputs/videos/demo_idx0_lift/front.mp4`
- `outputs/videos/demo_idx0_lift/iso.mp4`
- `outputs/videos/demo_idx0_lift/side.mp4`
- `outputs/videos/demo_idx0_lift/top.mp4`
- `outputs/videos/demo_idx0_lift/stills/`

Recommended canonical handoff artifacts:

- Use `outputs/trajectories/demo_idx0.npz` as the primary real-robot trajectory candidate.
- Share `outputs/videos/demo_idx0_lift/iso.mp4` first unless another view is clearer for the reviewer.

## NPZ Schema

- `time_s`: sample timestamps.
- `phase_id`: integer phase labels.
- `phase_name`: human-readable phase labels.
- `panda_joint_names`: Panda joint order.
- `panda_q_cmd_rad`: Panda commanded joint positions.
- `panda_q_meas_rad`: Panda measured simulated joint positions.
- `tesollo_joint_names`: Tesollo joint order.
- `tesollo_q_cmd_rad`: Tesollo commanded joint positions.
- `tesollo_q_meas_rad`: Tesollo measured simulated joint positions.
- `panda_link7_pose_world`: Panda link7 world pose.
- `dg5fm_mount_pose_world`: computed DG-5F-M mount world pose.
- `object_pose_world`: cube/object world pose.
- `metadata_json`: source, units, frame, frequency, and safety metadata.

## Units and Conventions

- Time: seconds.
- Joint position: radians.
- Position: meters.
- Quaternion convention: `wxyz`.
- Coordinate frame: IsaacLab world frame, Z-up.
- Simulation/control frequency: 60 Hz.

## Verification Summary

- Headless export succeeded and wrote `demo_idx0.npz`.
- GUI run launched successfully for visual inspection and wrote `demo_idx0_gui_check.npz`.
- Recording run produced four MP4 camera views plus phase stills.
- IsaacSim shutdown prints the existing watchdog message: `watchdog: shutdown >10s, force exit`.
- In the verified export, object pose increased in world z during lift.
- Observed Tesollo command/measured gap: max abs gap about `0.468 rad`, mean abs gap about `0.022 rad`; contact/closure likely caused the peak.

## Real-Robot Safety Notes

The NPZ is a real-robot trajectory candidate only. Before replaying on hardware:

- Confirm Panda joint order.
- Confirm Tesollo joint order.
- Check joint limits, velocity limits, acceleration limits, timing, controller mode, and safety interlocks.
- Verify frame/tool convention against the physical Panda + DG-5F-M mount.
- Start with slow no-object dry runs before any object-contact test.

## GitHub Portability Issues

- `cosmax_panda_tesollo` is not currently a git repository.
- The exporter change must be preserved before cleanup or restructuring.
- `metadata_json` currently contains an absolute local path to the source grasp pool.
- For GitHub sharing, convert that source path to a repo-relative path later.
- `outputs/` should generally stay out of git; selected demo artifacts can be copied to `examples/` later.
