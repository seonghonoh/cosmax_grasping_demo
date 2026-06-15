#!/bin/bash
# C3 synthesis — DFC with condition 2 (rubber tip soft weight):
#   tip = 1.0, _4 distal = 0.1, all others (palm/knuckle/intermediate) = 0.0
# Activated via env var GRASP_SYNTH_RUBBER_TIP=1.
#
# Same base config as b0_synthesis (n_contact=5 stratified, batch_size=128,
# n_iter=6000, w_dis=500, multi_grasp init, opposition qpos_loc).
#
# Output: outputs/synth/c3_rubber_tip/
set -e

PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1   # ← condition 2 toggle

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c3_rubber_tip"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c3_rubber_tip \
    object_code=cube \
    n_contact=5 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

# Copy the produced npy(s) into a stable, indexable spot
RESULT_DIR=$(ls -1dt "$PROJ"/third_party/SeqMultiGrasp/grasp_generation/experiments/c3_rubber_tip 2>/dev/null | head -1)
if [ -n "$RESULT_DIR" ] && [ -d "$RESULT_DIR/result" ]; then
    cp -v "$RESULT_DIR/result/"*.npy "$OUTDIR/" || true
fi
echo "[c3] done. outputs in $OUTDIR"
