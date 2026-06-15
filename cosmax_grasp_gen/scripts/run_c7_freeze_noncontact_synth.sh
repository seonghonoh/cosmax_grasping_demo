#!/bin/bash
# C7 synthesis — c6 + freeze + reset non-contact finger joints (refinement).
#
# c6 review (idx 0/70/118 영상): 비접촉 손가락이 init pose 에서 벗어나 반대로
# 꺾여 자연스럽지 않은 경우 발생. 원인 분석:
#   (1) energy.py 에 분산 cost term 자체가 존재하지 않는다. condition 3 분산은
#       contact_point_indices 의 init/switching 제약일 뿐.
#   (2) orig initialize_multi_grasp 은 jitter_strength=0.1 × joint_range 의 큰
#       잡음을 모든 관절에 적용 → 비접촉 관절도 init부터 0.3 rad± 흔들림.
#   (3) Annealing 중 E_pen+E_spen+E_joints 의 gradient 가 anchor 없는 비접촉
#       관절에 흘러서 추가 drift.
# 해법:
#   (1) stratified_init 안에서 비접촉 finger 의 4 관절을 qpos_loc 값으로 직접
#       덮어쓰기 (init jitter 제거).
#   (2) Annealing.try_step 의 hand_pose.grad 를 비접촉 관절에서 0 으로 마스킹
#       (drift 방지).
# 접촉 grasp(품질, E_fc) 에는 영향 없음 — 접촉 관절은 자유롭게 최적화됨.
#
# 활성: GRASP_SYNTH_FREEZE_NONCONTACT=1 (default ON when FINGER_DIVERSE=1).
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1            # condition 2
export GRASP_SYNTH_FINGER_DIVERSE=1        # condition 3 (stratified)
export GRASP_SYNTH_ADJACENT_PRIOR=1        # condition B (thumb + I/M bias)
export GRASP_SYNTH_OPPOSITION=1            # condition 1
export GRASP_SYNTH_W_OPPOSITION=10.0
export GRASP_SYNTH_FREEZE_NONCONTACT=1     # NEW — non-contact joint freeze

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

OUTDIR="$PROJ/outputs/synth/c7_freeze_noncontact"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/run.log"

python scripts/grasp_synth_runner.py \
    name=c7_freeze_noncontact \
    object_code=cube \
    n_contact=3 \
    batch_size=128 \
    n_iter=6000 \
    w_dis=500.0 \
    initialization_method=multi_grasp \
    active_links="$DG5FM_LINKS" \
    qpos_loc="$QPOS_LOC" \
    2>&1 | tee "$LOG"

SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/c7_freeze_noncontact/results/cube.npy
[ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
echo "[c7] done. outputs in $OUTDIR"
