#!/bin/bash
# C9 synthesis — add E_normal_align (condition 5) for face-perpendicular
# opposition pinch. Combined with existing E_opposition forces:
#   엄지 한 면 수직 + 맞은편 2손가락 수직  ← 사용자 원하는 안정적 파지 형상
#
# c6/c7/c8 사후 분석: trade-off 곡선 위 점일 뿐 (자연 자세 vs HELD). 사용자가
# 원하는 grasp 형상(opposition + normal 정렬)은 새 조건이 필요.
#
# 비교:
#   c6  : no anchor          → 자연× HELD ★★★ E_fc 0.034
#   c7  : freeze (A)         → 자연★★★ HELD ×   E_fc 0.270
#   c8  : soft pull w=1.0(C) → 사이값            E_fc 0.199
#   c9  : + normal align(5) — 새 조건. 자연 자세는 soft pull w=0.3 (약하게).
#
# 활성:
#   GRASP_SYNTH_NORMAL_ALIGN=1, W_NORMAL_ALIGN=10.0 (E_opposition와 동일)
#   GRASP_SYNTH_SOFT_PULL=1, W_NEUTRAL=0.3 (약하게)
#   FREEZE_NONCONTACT=0 (꺼짐)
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
export GRASP_SYNTH_NORMAL_ALIGN=1                # NEW — condition 5
export GRASP_SYNTH_W_NORMAL_ALIGN=10.0
export GRASP_SYNTH_FREEZE_NONCONTACT=0
export GRASP_SYNTH_SOFT_PULL=1
export GRASP_SYNTH_W_NEUTRAL=0.3                 # weak — secondary

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c9v2_normal_align_pos"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c9v2_normal_align_pos \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c9v2_normal_align_pos/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c9] done. outputs in $OUTDIR"
