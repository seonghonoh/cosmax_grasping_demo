#!/usr/bin/env bash
# Task D — lift the form-closure cage grasps from the new top-down + levitate
# batch at realistic friction. If even μ_eff=0.5 holds, that's the real
# transfer signal (form closure carries the cube weight geometrically).
#
# Defaults: idx=64 (visual best — 5-finger cage, cube nearly fully encapsulated).
#
# Usage:
#   bash scripts/c1_d_lift.sh                  # headless, idx 64, μ=0.5
#   bash scripts/c1_d_lift.sh --idx 81         # different entry
#   bash scripts/c1_d_lift.sh --friction 0.3   # even lower μ
#   bash scripts/c1_d_lift.sh --gui            # GUI inspect
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/third_party/SeqMultiGrasp/data/experiments/b0d_dg5fm_topdown_float/results/cube_6cm.npy"
IDX_DEFAULT=64
FRIC_DEFAULT=0.5

# Allow simple override of idx / friction without rewriting the whole arg
# list. Anything else is passed through.
IDX="$IDX_DEFAULT"
FRIC="$FRIC_DEFAULT"
PASSTHRU=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --idx) IDX="$2"; shift 2 ;;
        --friction) FRIC="$2"; shift 2 ;;
        *) PASSTHRU+=("$1"); shift ;;
    esac
done

OUT="outputs/c1_lift/d_topdown_float/idx${IDX}_mu${FRIC}"
mkdir -p "$OUT"

python -u scripts/b0_lift.py \
    --npy "$NPY" \
    --idx "$IDX" \
    --tag "d_idx${IDX}_mu${FRIC}" \
    --cube_size 0.06 \
    --table \
    --visible_table \
    --iso_view \
    --out_dir "$OUT" \
    --friction "$FRIC" \
    --cube_z_offset 0.020 \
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
    --record_mp4 --record_fps 30 \
    "${PASSTHRU[@]}"
