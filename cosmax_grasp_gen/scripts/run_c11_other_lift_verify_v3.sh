#!/usr/bin/env bash
# c11 other-object lift verify v3 — drop the bogus --cube_z_offset 0.030
# for "LEV" entries.
#
# Diagnosis: c11 / c12 / c13 all synth'd with levitate=false (confirmed in
# their config.yaml). The cube_z_offset hack was for OLDER batches that
# used levitate=true (e.g. cube idx 64 D batch). For levitate=false the
# object sits at world (0,0,0) and hand is at raw WRJ pose. Setting
# cube_z_offset=0.030 for "LEV-classified" entries (WRJTz > 0.10) was
# wrong — it spawned the object 30 mm above the table, causing it to
# fall during sim and break the synth-assumed contact geometry.
#
# v3 = v2 (auto mesh bounds + n_settle_sec 0) MINUS the cube_z_offset.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

OUTROOT="$PROJ/outputs/lift/c11_other_verify_v3"
mkdir -p "$OUTROOT"
RUNLOG="$OUTROOT/runner.log"
: > "$RUNLOG"

CAN_MESH="$PROJ/third_party/SeqMultiGrasp/data/meshdata/005_tomato_soup_can/coacd/decomposed.obj"
LEMON_MESH="$PROJ/third_party/SeqMultiGrasp/data/meshdata/014_lemon/coacd/decomposed.obj"

ENTRIES=(
  "c12_can    92   TRP  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH"
  "c12_can    8    TIM  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH"
  "c12_can    101  TIR  005_tomato_soup_can.npy  tomato_can/tomato_can.usd  $CAN_MESH"
  "c13_lemon  32   TIR  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH"
  "c13_lemon  91   TIR  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH"
  "c13_lemon  117  TIP  014_lemon.npy            lemon/lemon.usd            $LEMON_MESH"
)
for entry in "${ENTRIES[@]}"; do
  set -- $entry
  BATCH=$1; IDX=$2; LABEL=$3; OBJ_NPY=$4; OBJ_USD=$5; MESH=$6
  NPY="$PROJ/outputs/synth/${BATCH}/${OBJ_NPY}"
  USD="$PROJ/assets/objects/${OBJ_USD}"
  OUTDIR="$OUTROOT/${BATCH}_idx${IDX}_${LABEL}"
  mkdir -p "$OUTDIR"
  echo "RUN batch=${BATCH} idx=${IDX} label=${LABEL}" | tee -a "$RUNLOG"
  python -u scripts/c2_lift.py \
      --npy "$NPY" --idx "$IDX" --tag "${BATCH}_idx${IDX}" \
      --object_usd "$USD" \
      --mesh_for_bounds "$MESH" \
      --n_settle_sec 0.0 \
      --friction 0.70 --visible_table --iso_view \
      --motor_torque_max 2.0 --torque_margin 1.0 \
      --record_mp4 --out_dir "$OUTDIR" \
      > "$OUTDIR/full.log" 2>&1 \
    || echo "  [WARN] ${BATCH} idx=${IDX} failed" | tee -a "$RUNLOG"
  grep -E "mesh_for_bounds|bounds|object_z_lower|min gap|max rotation|follow ratio|VERDICT" \
       "$OUTDIR/full.log" 2>/dev/null | tee -a "$RUNLOG" || true
  echo "===" | tee -a "$RUNLOG"
done
echo "[done] c11 other-object lift v3."
