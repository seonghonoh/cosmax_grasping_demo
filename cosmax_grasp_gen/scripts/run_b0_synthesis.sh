#!/bin/bash
# B0 diagnostic synthesis: single cube, small batch.
# Uses the corrected per-link-aware contact_candidates.json (thumb pulp = +Z).
set -e

PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

# qpos_loc: 20-dim. Order = DG5FM_JOINT_NAMES (rj_dg_{1..5}_{1..4}).
# Initial guess: opposition thumb (rj_dg_1_2 = -1.7 from prior run), light flex on
# fingers (rj_dg_*_2 ≈ 0.5 for MCP flex; rest = 0).
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

mkdir -p "$PROJ/outputs/synth_b0"
LOG="$PROJ/outputs/synth_b0/run.log"

# B0-v3 (2026-05-21): finger-stratified contact init (D2).
# n_contact=5 so each finger gets exactly one contact = full cage
# (no degenerate "all-4-contacts-on-one-finger" results).
# Same w_dis/n_iter/batch as v2.
python scripts/grasp_synth_runner.py \
    name=b0v3_dg5fm_cube \
    object_code=cube \
    n_contact=5 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
