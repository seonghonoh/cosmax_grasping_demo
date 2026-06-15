#!/bin/bash
# B0-v8 (2026-05-21): cube_6cm + all v7 fixes (sphere-tip + Z-up ground).
# Tests whether bigger cube gives more stable cage poses (4.2cm cube
# produced rotated/skewed lifts; user diagnosis: too small for 5-finger
# antipodal grip).
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

mkdir -p "$PROJ/outputs/synth_b0"
LOG="$PROJ/outputs/synth_b0/run_v8_cube6cm.log"

python scripts/grasp_synth_runner.py \
    name=b0v8_dg5fm_cube6cm \
    object_code=cube_6cm \
    n_contact=4 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=100.0 \
    levitate=false \
    ground_offset=0.005 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
