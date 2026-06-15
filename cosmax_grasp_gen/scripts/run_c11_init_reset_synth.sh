#!/bin/bash
# C11 synthesis — (I) init-reset only: kill init jitter on non-contact
# finger joints. Closest implementation of user's "원인 제거 not 누르기".
#
# Cause traced (diagnostic 1단계):
#   init jitter (σ=0.1×joint_range ≈ 0.3 rad) randomizes ALL joints,
#   including non-contact fingers, putting them in unnatural curled/
#   reversed poses at step 0. Then E_pen+E_spen amplify if they then
#   collide with cube/adjacent fingers.
# Fix:
#   reset non-contact finger joints to qpos_loc (natural curl) AFTER
#   orig_init's jitter. Gradient stays free (no mask) — opt can adjust
#   them if it really needs to. Starting natural ⇒ no penetration ⇒
#   E_pen/E_spen don't fire ⇒ no pushing force on non-contact ⇒ they
#   stay close to natural through opt.
#
# Conditions vs c6 (everything else identical):
#   c6:  RUBBER_TIP + FINGER_DIVERSE + ADJ_PRIOR + OPPOSITION(w=10) only.
#   c11: c6 + INIT_RESET_NONCONTACT=1.  (No freeze. No soft_pull. No align.)
set -e
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1
export GRASP_SYNTH_FINGER_DIVERSE=1
export GRASP_SYNTH_ADJACENT_PRIOR=1
export GRASP_SYNTH_OPPOSITION=1
export GRASP_SYNTH_W_OPPOSITION=10.0
export GRASP_SYNTH_INIT_RESET_NONCONTACT=1   # NEW — option (I) only
export GRASP_SYNTH_FREEZE_NONCONTACT=0       # off — no mask
export GRASP_SYNTH_SOFT_PULL=0               # off — no anchor cost
export GRASP_SYNTH_NORMAL_ALIGN=0            # off — no align cost

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c11_init_reset"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c11_init_reset \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c11_init_reset/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c11] done. outputs in $OUTDIR"
