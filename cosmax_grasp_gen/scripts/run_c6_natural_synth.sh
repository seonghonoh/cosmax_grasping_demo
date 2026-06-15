#!/bin/bash
# C6 synthesis — conditions 2 + 3 + B (adjacent prior) + 1 (opposition):
#   2: rubber tip soft weight (tip=1.0, _4=0.1, else=0)
#   3: stratified — n_contact=3 distinct fingers
#   B: adjacent prior — thumb forced + non-thumb biased toward index(2.5)/middle(2.0)
#      > ring(1.0)/pinky(1.0)
#   1: E_opposition = ReLU(thumb_mean_n · other_mean_n)² with w_opposition=10
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1
export GRASP_SYNTH_FINGER_DIVERSE=1
export GRASP_SYNTH_ADJACENT_PRIOR=1
export GRASP_SYNTH_OPPOSITION=1
export GRASP_SYNTH_W_OPPOSITION=10.0

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c6_natural"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c6_natural \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c6_natural/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c6] done. outputs in $OUTDIR"
