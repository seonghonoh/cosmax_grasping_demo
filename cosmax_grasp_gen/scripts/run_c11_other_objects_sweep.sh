#!/bin/bash
# c11 generality test — apply c11 bare conditions to non-cube objects.
#
# c11 = (RUBBER_TIP + FINGER_DIVERSE + ADJACENT_PRIOR + OPPOSITION w=10 +
#        INIT_RESET_NONCONTACT). Object-agnostic by construction; this
#        confirms generality by running ON lemon (curved) and tomato_can
#        (cylinder) with ZERO condition changes.
#
# c12 = c11 on 005_tomato_soup_can  (cylinder, axially symmetric)
# c13 = c11 on 014_lemon            (asymmetric curved, biconvex)
#
# Same hyperparams as c11_init_reset: n_contact=3, batch_size=128,
# n_iter=6000, w_dis=500.0, qpos_loc identical.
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
export GRASP_SYNTH_INIT_RESET_NONCONTACT=1
export GRASP_SYNTH_FREEZE_NONCONTACT=0
export GRASP_SYNTH_SOFT_PULL=0
export GRASP_SYNTH_NORMAL_ALIGN=0

DG5FM_LINKS='[base_link,link_13.0,rl_dg_1_2,rl_dg_1_3,rl_dg_1_4,rl_dg_1_tip,rl_dg_2_1,rl_dg_2_2,rl_dg_2_3,rl_dg_2_4,rl_dg_2_tip,rl_dg_3_1,rl_dg_3_2,rl_dg_3_3,rl_dg_3_4,rl_dg_3_tip,rl_dg_4_1,rl_dg_4_2,rl_dg_4_3,rl_dg_4_4,rl_dg_4_tip,rl_dg_5_1,rl_dg_5_2,rl_dg_5_3,rl_dg_5_4,rl_dg_5_tip]'

QPOS_LOC='[0,-1.7,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0,  0,0.5,0,0]'

# (NAME object_code)
RUNS=(
  "c12_can    005_tomato_soup_can"
  "c13_lemon  014_lemon"
)
for r in "${RUNS[@]}"; do
    set -- $r
    NAME=$1; OBJ=$2
    OUTDIR="$PROJ/outputs/synth/${NAME}"
    mkdir -p "$OUTDIR"
    echo "=== ${NAME} (object=${OBJ}, c11 bare conditions) ==="
    python scripts/grasp_synth_runner.py \
        name=${NAME} \
        object_code=${OBJ} \
        n_contact=3 batch_size=128 n_iter=6000 \
        w_dis=500.0 initialization_method=multi_grasp \
        active_links="$DG5FM_LINKS" qpos_loc="$QPOS_LOC" \
        2>&1 | tee "$OUTDIR/run.log"

    SRC=$PROJ/third_party/SeqMultiGrasp/data/experiments/${NAME}/results/cube.npy
    if [ -f "$SRC" ]; then
        cp -v "$SRC" "$OUTDIR/${OBJ}.npy"
    fi
done
echo "[sweep] done."
