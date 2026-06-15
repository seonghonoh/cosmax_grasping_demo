#!/bin/bash
# Task D — Re-synthesis for top-down + cube floated, so fingers can wrap
# UNDER the cube and create geometric form closure (not pure friction).
#
# Key differences from v8 (verified idx 16 batch) and v12 (failed
# top-down on-ground attempt):
#   - GRASP_SYNTH_TOPDOWN=1            wrist biased above cube
#   - levitate=true                    no ground constraint in synth →
#                                       fingers CAN reach below cube_bottom
#   - n_contact=5                      use every finger (more pressure points
#                                       + bottom contacts feasible)
#   - 6000 iter, batch 128
#
# Goal: entries with thumb on top/side + at least one finger pulp UNDER
# the cube → grip geometry supports cube weight without relying on μ.
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_TOPDOWN=1

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
# qpos_loc with DEEPER curl than v12 — encourage fingers to bend through
# below the cube. PIP/DIP raised so fingertips reach UNDER cube_bottom.
QPOS_LOC='[0,-1.7,0.4,0.25,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5]'

mkdir -p "$PROJ/outputs/synth_d"
LOG="$PROJ/outputs/synth_d/run_d_topdown_float.log"

python scripts/grasp_synth_runner.py \
    name=b0d_dg5fm_topdown_float \
    object_code=cube_6cm \
    n_contact=5 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=100.0 \
    levitate=true \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
