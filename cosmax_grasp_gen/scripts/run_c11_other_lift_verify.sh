#!/usr/bin/env bash
# c11 generality verify — lift c12 (can) and c13 (lemon) top entries
# using c2_lift's --object_usd path. Same lift conditions as c11 cube:
# μ=0.70, position-PD grip, headless+record.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

OUTROOT="$PROJ/outputs/lift/c11_other_verify"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

# (batch idx label object_npy object_usd cube_size_for_iso object_z_lower lev)
# Top entries selected from c12/c13 by E_fc.
# For can: mesh bounds Z = ±0.034m. Diameter ≈ 0.069m.
# For lemon: mesh bounds Z = ±0.030m. Roughly 0.060m diameter.
ENTRIES=(
  "c12_can    92   TRP-GND  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  0.068  -0.034  0"
  "c12_can    8    TIM-GND  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  0.068  -0.034  0"
  "c12_can    101  TIR-LEV  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  0.068  -0.034  1"
  "c13_lemon  32   TIR-GND  014_lemon.npy            lemon/lemon.usd            0.060  -0.030  0"
  "c13_lemon  91   TIR-LEV  014_lemon.npy            lemon/lemon.usd            0.060  -0.030  1"
  "c13_lemon  117  TIP-LEV  014_lemon.npy            lemon/lemon.usd            0.060  -0.030  1"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  BATCH=$1; IDX=$2; LABEL=$3; OBJ_NPY=$4; OBJ_USD=$5; CUBE_SZ=$6; OBJ_ZL=$7; LEV=$8
  NPY="$PROJ/outputs/synth/${BATCH}/${OBJ_NPY}"
  USD="$PROJ/assets/objects/${OBJ_USD}"
  OUTDIR="$OUTROOT/${BATCH}_idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN batch=${BATCH} idx=${IDX} label=${LABEL} obj=${OBJ_USD}" | tee -a "$RUNLOG"

  EXTRA=""
  if [ "$LEV" = "1" ]; then
    EXTRA="--cube_z_offset 0.030"
  fi

  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "${BATCH}_idx${IDX}" \
      --cube_size "$CUBE_SZ" \
      --object_usd "$USD" --object_z_lower "$OBJ_ZL" \
      --friction 0.70 --visible_table --iso_view \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] ${BATCH} idx=${IDX} failed" | tee -a "$RUNLOG"
  grep -E "max rotation|follow ratio|VERDICT" "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c11 other-object lift."
