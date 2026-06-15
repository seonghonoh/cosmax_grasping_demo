#!/bin/bash
# C5 synthesis — conditions 2 + 3 (3F-soft):
#   2: rubber tip soft weight (tip=1.0, _4=0.1, else=0)
#   3: n_contact=3, stratified — each contact on a DIFFERENT finger.
#      Matches the survey best (idx 41/35 3F-TIM-OPP) pattern.
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1       # condition 2
export GRASP_SYNTH_FINGER_DIVERSE=1   # condition 3

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c5_3F_diverse"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c5_3F_diverse \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c5_3F_diverse/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c5] done. outputs in $OUTDIR"
