#!/usr/bin/env bash
# c11 other-object lift verify v2 — fixed object handling:
#   (1) --mesh_for_bounds: auto-detect cube_size + object_z_lower from
#       the actual synth mesh (no hardcoded cube assumption)
#   (2) --n_settle_sec 0: skip Phase 0 gravity settle to prevent cylinder
#       roll-out before grasp closes (can axially symmetric → rolls easily)
# Same 6 entries as v1 (3 can + 3 lemon, c11 generation pool).
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

OUTROOT="$PROJ/outputs/lift/c11_other_verify_v2"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

CAN_MESH="$PROJ/third_party/SeqMultiGrasp/data/meshdata/005_tomato_soup_can/coacd/decomposed.obj"
LEMON_MESH="$PROJ/third_party/SeqMultiGrasp/data/meshdata/014_lemon/coacd/decomposed.obj"

# (batch idx label object_npy object_usd mesh_for_bounds lev)
ENTRIES=(
  "c12_can    92   TRP-GND  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH    0"
  "c12_can    8    TIM-GND  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH    0"
  "c12_can    101  TIR-LEV  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH    1"
  "c13_lemon  32   TIR-GND  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH  0"
  "c13_lemon  91   TIR-LEV  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH  1"
  "c13_lemon  117  TIP-LEV  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH  1"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  BATCH=$1; IDX=$2; LABEL=$3; OBJ_NPY=$4; OBJ_USD=$5; MESH=$6; LEV=$7
  NPY="$PROJ/outputs/synth/${BATCH}/${OBJ_NPY}"
  USD="$PROJ/assets/objects/${OBJ_USD}"
  OUTDIR="$OUTROOT/${BATCH}_idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN batch=${BATCH} idx=${IDX} label=${LABEL}" | tee -a "$RUNLOG"

  EXTRA=""
  if [ "$LEV" = "1" ]; then
    EXTRA="--cube_z_offset 0.030"
  fi

  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "${BATCH}_idx${IDX}" \
      --object_usd "$USD" \
      --mesh_for_bounds "$MESH" \
      --n_settle_sec 0.0 \
      --friction 0.70 --visible_table --iso_view \
      --record_mp4 --out_dir "$OUTDIR" $EXTRA \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] ${BATCH} idx=${IDX} failed" | tee -a "$RUNLOG"
  # Grab diagnostic gap lines + verdict
  grep -E "mesh_for_bounds|bounds|object_z_lower|min gap|max rotation|follow ratio|VERDICT" \
       "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c11 other-object lift v2."
