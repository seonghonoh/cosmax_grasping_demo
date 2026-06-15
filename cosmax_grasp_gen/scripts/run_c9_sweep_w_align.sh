#!/bin/bash
# c9 weight sweep: w_align ∈ {3, 5} — try lower alignment pressure to
# recover HELD rate while keeping some face-center bias.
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
export GRASP_SYNTH_FREEZE_NONCONTACT=0
export GRASP_SYNTH_SOFT_PULL=1 GRASP_SYNTH_W_NEUTRAL=0.3

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'
QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

for W in 3 5; do
    NAME="c9v2_w${W}"
    OUTDIR="$PROJ/outputs/synth/${NAME}"
    mkdir -p "$OUTDIR"
    export GRASP_SYNTH_W_NORMAL_ALIGN=${W}.0
    echo "=== synthesizing ${NAME} (w_align=${W}) ==="
    python scripts/grasp_synth_runner.py \
        name=${NAME} object_code=cube n_contact=3 batch_size=128 n_iter=6000 \
        w_dis=500.0 initialization_method=multi_grasp \
        active_links="$DG5FM_LINKS" qpos_loc="$QPOS_LOC" \
        2>&1 | tee "$OUTDIR/run.log"
    SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/${NAME}/results/cube.npy
    [ -f "$SRC" ] && cp -v "$SRC" "$OUTDIR/cube_6cm.npy"
done
echo "[sweep] done."
