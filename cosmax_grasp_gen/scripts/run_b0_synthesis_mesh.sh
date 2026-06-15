#!/bin/bash
# B0-v4 (2026-05-21): mesh-collision synth via DG5FMHandModel.
# Tests the hypothesis that 70% high_pen entries are box-AABB cheating —
# the optimiser thinks the box envelope doesn't penetrate while the real
# mesh would. Switching to mesh collision should drop E_pen drastically.
#
# Same w_dis=500, n_iter=6000, batch=128 as v3 for direct comparison.
# n_contact back to 4 (vanilla — finger stratification didn't help and the
# optimizer broke it anyway via switch_possibility).
set -e

PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

# Switch URDF to the mesh-collision version.
export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_mesh.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
# Enable the mesh-collision HandModel subclass.
export GRASP_SYNTH_USE_MESH=1

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

mkdir -p "$PROJ/outputs/synth_b0"
LOG="$PROJ/outputs/synth_b0/run_v4_mesh.log"

python scripts/grasp_synth_runner.py \
    name=b0v4_dg5fm_cube_mesh \
    object_code=cube \
    n_contact=4 \
    batch_size=64 \
    n_iter=3000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"
