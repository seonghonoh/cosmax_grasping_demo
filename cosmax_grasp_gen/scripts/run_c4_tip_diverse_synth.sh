#!/bin/bash
# C4 synthesis — conditions 2 + 3 combined:
#   2: rubber tip soft weight (tip=1.0, _4=0.1, else=0)
#   3: per-finger diversity — stratified init (≥1 contact per finger 1-5)
#      + within-finger contact switching in annealing.
set -e

PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1       # ← condition 2
export GRASP_SYNTH_FINGER_DIVERSE=1   # ← condition 3

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c4_tip_diverse"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c4_tip_diverse \
    object_code=cube \
    n_contact=5 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

# Copy raw npy to a stable location
SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c4_tip_diverse/results/cube.npy
if [ -f "$SRC" ]; then
    cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
fi
echo "[c4] done. outputs in $OUTDIR"
