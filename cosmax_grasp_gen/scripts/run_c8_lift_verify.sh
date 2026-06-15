#!/usr/bin/env bash
# C8 lift verify — top-3 TIM tip-pure + idx 118 (c7 같은 idx 비교).
# 같은 조건 (μ=0.70, default grip, rigid cube).
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/synth/c8_soft_pull_w1/cube_6cm.npy"
OUTROOT="$PROJ/outputs/lift/c8_verify"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

ENTRIES=(
  "58   TIM-tip-1-LEV  1"
  "95   TIM-tip-2-LEV  1"
  "31   TIM-tip-3-LEV  1"
  "118  TIM-tip-4-GND  0"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  IDX=$1; LABEL=$2; LEV=$3
  OUTDIR="$OUTROOT/idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN idx=$IDX label=$LABEL lev=$LEV" | tee -a "$RUNLOG"

  EXTRA=""
  if [ "$LEV" = "1" ]; then EXTRA="--cube_z_offset 0.030 --object_z_lower 0.000"; fi

  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "c8_idx${IDX}" \
      --cube_size 0.06 --friction 0.70 --visible_table --iso_view \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] idx=$IDX failed" | tee -a "$RUNLOG"
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c8 lift verify."
