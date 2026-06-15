#!/usr/bin/env bash
# C6 pose survey — lift ~10 promising entries from c6 npy spanning combos
# (T/I/M, T/I/R, T/M/R, T/R/P, T/I/M distal-M). Same conditions as c6
# verify (μ=0.7, default grip, rigid cube, headless+record).
#
# Reference (already lifted in outputs/lift/c6_natural_verify/):
#   idx 70  TIM tip-pure  E_fc 0.034  HELD 23.1° follow 94%
#   idx 46  TIR tip-pure  E_fc 0.176  HELD 42.4° follow 92%
#   idx 117 TIP tip-pure  E_fc 0.179  HELD 28.9° follow 96%
#   idx 84  TIM distal-M  E_fc 0.191  SLIPPED  21.7°
#
# Output: outputs/lift/c6_pose_survey/idx{N}_{LABEL}/...
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/synth/c6_natural/cube_6cm.npy"
OUTROOT="$PROJ/outputs/lift/c6_pose_survey"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

# (idx label lev_flag)  lev_flag=1 if WRJTz > 0.10 (cube levitated in synth)
ENTRIES=(
  "0    TIM-tip-2  1"
  "87   TIM-tip-3  1"
  "53   TIM-tip-4  0"
  "118  TIM-tip-5  0"
  "74   TIR-tip-2  1"
  "101  TIR-tip-3  1"
  "38   TMR-tip-1  1"
  "97   TMR-tip-2  1"
  "127  TRP-tip-1  1"
  "57   TIM-distM-1 1"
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
      --npy "$NPY" \
      --idx "$IDX" \
      --tag "c6_idx${IDX}" \
      --cube_size 0.06 \
      --friction 0.70 \
      --visible_table \
      --iso_view \
      --record_mp4 \
      --out_dir "$OUTDIR" \
      $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] idx=$IDX run failed (see $OUTDIR/full.log)" | tee -a "$RUNLOG"

  # Pull verdict lines into runner.log
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done

echo "[done] c6 pose survey complete. outputs in $OUTROOT"
