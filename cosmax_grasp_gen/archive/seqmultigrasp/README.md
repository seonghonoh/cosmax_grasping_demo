# archive/seqmultigrasp

Frozen evidence from the SeqMultiGrasp-generator era, kept right before
the switch to GraspQP. **Read-only — do not edit. Future runs use
GraspQP; this directory is the reproducibility receipt.**

Pre-transition checkpoint commit: `0865403` (Stage 2.4: Task D succeeds).

## Layout

- `SETTINGS.md` — verified configs, thresholds, env vars
- `PROJECT_SUMMARY.md` — full project history at the transition point (copy)
- `synth_batches/`
  - `cube_6cm_v8.npy` + `config_v8.yaml` + `info_v8.csv`
    — original 4-finger side-grasp batch (idx 16 verified)
  - `cube_6cm_d.npy` + `config_d.yaml` + `info_d.csv`
    — top-down + levitate 5-finger form-closure batch (idx 64 verified)
- `videos/`
  - `v15_TABLE_LIFT_SUCCESS.mp4` — μ=2.0 idx 16 sim viewport recording
  - `v8_idx25_LIFT_SUCCESS.mp4` — earlier sphere-tips lift evidence
- `verification_logs/`
  - `d_idx64_mu0.5/` — form-closure lift at μ_eff=0.5 (THE success case)
  - `c1_idx16/` — Stage-2 reproduction in the clean scene
  - `friction_sweep.png`, `effort_at_mu05.png` — sensitivity plots
  - `run_d_topdown_float.log` — D synthesis run log

## Why this exists

SeqMultiGrasp produced two reasonable cube grasps (4-finger side, 5-finger
cage) but the synthesizer's own success metric was tuned for side-grasps
only, so the D batch reports `synth_success_rate=0` despite producing
geometrically valid form-closure cages. GraspQP is expected to do better
on this — but we keep the SeqMultiGrasp configs / numpy batches around so
the lift verification path can be re-run for comparison.
