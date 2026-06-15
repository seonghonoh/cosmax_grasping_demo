#!/bin/bash
# B0-v5 (2026-05-21): bigger object (bunny_v2, 6.3cm) — test whether
# 4.2cm cube was too small for DG-5F-M 5-finger reach. Allegro defaults
# everywhere (w_dis=100, n_iter=6000, batch=128, n_contact=4) so the only
# variable vs v2 is object size.
set -e

PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

mkdir -p "$PROJ/outputs/synth_b0"
LOG="$PROJ/outputs/synth_b0/run_v5_bunny.log"

python scripts/grasp_synth_runner.py \
    name=b0v5_dg5fm_bunny \
    object_code=bunny_v2 \
    n_contact=4 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=100.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
