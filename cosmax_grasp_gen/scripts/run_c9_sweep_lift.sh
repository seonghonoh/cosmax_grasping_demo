#!/usr/bin/env bash
# c9 sweep lift — top entries from w=3 and w=5 batches.
# Compare HELD rates + morphology (true opp vs wedge vs 1-face).
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

OUTROOT="$PROJ/outputs/lift/c9_sweep"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

# (batch idx label lev_flag)
ENTRIES=(
  "c9v2_w3   118  3-OPP-GND      0"
  "c9v2_w3   123  3-WEDGE-LEV    1"
  "c9v2_w3   0    3-1FACE-LEV    1"
  "c9v2_w5   62   5-OPP-GND      0"
  "c9v2_w5   22   5-WEDGE-LEV    1"
  "c9v2_w5   123  5-WEDGE2-LEV   1"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  BATCH=$1; IDX=$2; LABEL=$3; LEV=$4
  NPY="$PROJ/outputs/synth/${BATCH}/cube_6cm.npy"
  OUTDIR="$OUTROOT/${BATCH}_idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN batch=${BATCH} idx=${IDX} label=${LABEL} lev=${LEV}" | tee -a "$RUNLOG"
  EXTRA=""
  if [ "$LEV" = "1" ]; then EXTRA="--cube_z_offset 0.030 --object_z_lower 0.000"; fi
  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "${BATCH}_idx${IDX}" \
      --cube_size 0.06 --friction 0.70 --visible_table --iso_view \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] ${BATCH} idx=${IDX} failed" | tee -a "$RUNLOG"
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c9 sweep lift."
