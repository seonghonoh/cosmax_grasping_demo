#!/bin/bash
# B0-v12 (2026-05-22): top-down power grasp synth.
# - sphere-tip URDF + Z-up ground patch + Allegro defaults
# - wrist biased strongly above cube (GRASP_SYNTH_TOPDOWN=1)
# - qpos_loc with medium finger curl (cage-ready)
# Goal: cage poses where palm/fingers above cube cap form closure.
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_TOPDOWN=1

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
# qpos_loc: medium curl (cage-ready) — Stage 1 inspired close_q × 0.6
# Order: rj_dg_{1..5}_{1..4} (thumb is 1, then 2..5 = index/middle/ring/pinky)
# thumb_2 -1.7 (deep opposition), thumb_3 0.4, thumb_4 0.25
# fingers MCP 1.0, PIP 0.5, DIP 0.3 (cage-ready, not fully closed)
QPOS_LOC='[0,-1.7,0.4,0.25,  0,1.0,0.5,0.3,  0,1.0,0.5,0.3,  0,1.0,0.5,0.3,  0,1.0,0.5,0.3]'

mkdir -p "$PROJ/outputs/synth_b0"
LOG="$PROJ/outputs/synth_b0/run_v12_topdown.log"

python scripts/grasp_synth_runner.py \
    name=b0v12_dg5fm_topdown \
    object_code=cube_6cm \
    n_contact=5 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=100.0 \
    levitate=false \
    ground_offset=0.005 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
