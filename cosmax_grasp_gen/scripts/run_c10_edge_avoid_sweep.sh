#!/bin/bash
# c10 sweep — edge-avoid mode, w_align ∈ {3, 5, 7}.
#
# Mode change vs c9v2: face-center metric (정중앙 강제) → edge-avoid
# (모서리 회피만, 안쪽 50%는 안전 영역). threshold=0.5 means safe region
# = 3x3 cm inside each 6x6 cm face; only the outer 1.5 cm strip incurs
# penalty. Aligns with user intent: "면 어디든 모서리에서 떨어지면 안정".
set -e
PROJ=/home/shnoh/projects/cosmax_grasp_gen
cd "$PROJ"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp_synth

export GRASP_SYNTH_HAND_URDF="$PROJ/assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
export GRASP_SYNTH_CONTACT_CANDS="$PROJ/assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
export GRASP_SYNTH_RUBBER_TIP=1 GRASP_SYNTH_FINGER_DIVERSE=1 GRASP_SYNTH_ADJACENT_PRIOR=1
export GRASP_SYNTH_OPPOSITION=1 GRASP_SYNTH_W_OPPOSITION=10.0
export GRASP_SYNTH_NORMAL_ALIGN=1
export GRASP_SYNTH_NORMAL_ALIGN_MODE=edge_avoid
export GRASP_SYNTH_EDGE_THRESHOLD=0.5
export GRASP_SYNTH_CUBE_HALF=0.03
export GRASP_SYNTH_FREEZE_NONCONTACT=0
export GRASP_SYNTH_SOFT_PULL=1 GRASP_SYNTH_W_NEUTRAL=0.3

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

for W in 3 5 7; do
    NAME="c10_edge_w${W}"
    OUTDIR="$PROJ/outputs/synth/${NAME}"
    mkdir -p "$OUTDIR"
    export GRASP_SYNTH_W_NORMAL_ALIGN=${W}.0
    echo "=== ${NAME} (w_align=${W}, edge_avoid threshold=0.5) ==="
    python scripts/grasp_synth_runner.py \
        name=${NAME} object_code=cube n_contact=3 batch_size=128 n_iter=6000 \
        w_dis=500.0 initialization_method=multi_grasp \
        active_links="$DG5FM_LINKS" qpos_loc="$QPOS_LOC" \
        2>&1 | tee "$OUTDIR/run.log"
    SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/${NAME}/results/cube.npy
    [ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
done
echo "[sweep] done."
