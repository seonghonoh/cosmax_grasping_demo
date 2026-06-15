#!/usr/bin/env bash
# Stage 2 — c1_lift: reproduce the verified idx 16 grasp+lift inside the
# clean c0_scene (visible cuboid table + iso camera).
#
# Reuses scripts/b0_lift.py with --visible_table + --iso_view added in
# Stage 2; ALL grip + lift parameters are the same as the verified
# success (idx 16, μ=2.0, kd=0.5, effort 0.5×, slow lift 0.05m/8s).
#
# Outputs: outputs/c1_lift/ (timeline plot, scene PNGs, run.log)
#
# Usage:
#   bash scripts/c1_lift.sh                # headless
#   bash scripts/c1_lift.sh --gui          # GUI window (for ffmpeg x11grab)
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

# Adopted synth batch (preserved checkpoint copy).
# 2026-05-29: outputs/ reorganized into legacy/synth/lift/ subtree; the
# original outputs/result path was moved to outputs/legacy/result/ via mv
# (no deletion). The synth batch contents are byte-identical.
NPY="$PROJ/outputs/legacy/result/synth_batch/cube_6cm.npy"
TAG="c1_idx16"

python -u scripts/b0_lift.py \
    --npy "$NPY" \
    --idx 16 \
    --tag "$TAG" \
    --cube_size 0.06 \
    --table \
    --visible_table \
    --iso_view \
    --out_dir outputs/lift/cube_regression/c1_idx16 \
    --damping 0.5 \
    --grip_effort_thumb_flex 0.30 \
    --grip_effort_thumb_opp  0.25 \
    --grip_effort_fingers    0.15 \
    --lift_dz 0.05 \
    --n_lift_sec 8.0 \
    --n_hold_sec 2.0 \
    --n_warmup_sec 1.5 \
    --n_settle_sec 0.5 \
    --n_traj_sec 4.0 \
    --approach_dz 0.10 \
    "$@"
