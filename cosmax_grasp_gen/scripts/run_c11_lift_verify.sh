#!/usr/bin/env bash
# C11 lift verify — top-4 TIM tip-pure by E_fc.
#
# Torque ceiling explicitly passed (NOT trusting c2_lift.py default).
# Validation gap-history: the original c11 batch verify used `c2_lift.py`'s
# default `motor_torque_max=7.5` Nm (= 3.75× Tesollo stall, spec-out fake)
# *because* this script did not pass `--motor_torque_max`. Tests that
# implicitly depend on a tool's default get silently re-targeted when the
# default later moves. Principle: validation scripts must pin every value
# they depend on; never rely on the test target's default for a calibrated
# parameter. See docs/cube_grasp_baseline_c11.md "검증 빈 구멍" section.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
conda activate isaaclab
NPY="$PROJ/outputs/synth/c11_init_reset/cube_6cm.npy"
OUTROOT="$PROJ/outputs/lift/c11_verify"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"
ENTRIES=(
  "95   TIM-tip-1-LEV  1"
  "22   TIM-tip-2-LEV  1"
  "0    TIM-tip-3-LEV  1"
  "90   TIM-tip-4-LEV  1"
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
      --npy "$NPY" --idx "$IDX" --tag "c11_idx${IDX}" \
      --cube_size 0.06 --friction 0.70 --visible_table --iso_view \
      --motor_torque_max 2.0 --torque_margin 1.0 \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] idx=$IDX failed" | tee -a "$RUNLOG"
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c11 lift verify."
