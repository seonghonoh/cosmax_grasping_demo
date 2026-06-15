#!/bin/bash
# C8 synthesis — option (C) soft pull on non-contact finger joints.
#
# c6 baseline:  자연 자세 ×  / grasp 품질 ★★★ (HELD 3/3, E_fc 0.034)
# c7 freeze(A): 자연 자세 ★★★ / grasp 품질 ×   (HELD 0/3, E_fc 0.270)
# c8 soft(C):   자연 자세 ?    / grasp 품질 ?  — 사이 절충 시도
#
# E_neutral = w_neutral × Σ_{f: non-contact} (q_{f} - qpos_loc_{f})²  per batch.
# 비접촉 관절 자유도 살리되 자연 자세로 약하게 끌어당김. 첫 시도값
# w_neutral = 1.0 (= E_joints weight 수준). 결과 보고 사용자 조정.
#
# 활성: GRASP_SYNTH_SOFT_PULL=1, GRASP_SYNTH_W_NEUTRAL=1.0
# FREEZE_NONCONTACT=0 (꺼짐 — soft pull과 동시 사용 안 함).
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
export GRASP_SYNTH_FREEZE_NONCONTACT=0   # off — using soft pull instead
export GRASP_SYNTH_SOFT_PULL=1           # NEW — option (C)
export GRASP_SYNTH_W_NEUTRAL=1.0         # first try

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c8_soft_pull_w1"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c8_soft_pull_w1 \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c8_soft_pull_w1/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c8] done. outputs in $OUTDIR"
