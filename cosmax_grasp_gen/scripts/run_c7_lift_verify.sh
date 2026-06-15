#!/usr/bin/env bash
# C7 lift verify — 3 top TIM tip-pure entries (analogous to c6 idx 0/70/118
# pattern, which user found visually best). All same conditions as c6 verify.
# Goal: confirm grasp quality preserved (HELD ratio, yaw) + visually confirm
# non-contact fingers stay at natural neutral pose (no more reverse-twist).
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/synth/c7_freeze_noncontact/cube_6cm.npy"
OUTROOT="$PROJ/outputs/lift/c7_verify"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

# (idx label lev_flag)  — top-3 TIM tip-pure by E_fc
ENTRIES=(
  "118  TIM-tip-best-GND  0"
  "9    TIM-tip-2nd-LEV   1"
  "58   TIM-tip-3rd-LEV   1"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  IDX=$1; LABEL=$2; LEV=$3
  OUTDIR="$OUTROOT/idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN idx=$IDX label=$LABEL lev=$LEV" | tee -a "$RUNLOG"

  EXTRA=""
  if [ "$LEV" = "1" ]; then
    EXTRA="--cube_z_offset 0.030 --object_z_lower 0.000"
  fi

  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "c7_idx${IDX}" \
      --cube_size 0.06 --friction 0.70 --visible_table --iso_view \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] idx=$IDX failed" | tee -a "$RUNLOG"
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c7 lift verify complete. outputs in $OUTROOT"
