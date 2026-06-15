#!/usr/bin/env bash
# Task B — Task A established that effort cannot rescue a friction-limited
# grip at μ_eff=0.5. Test whether using more contact points (5-finger
# entries from the existing batch) provides enough normal-force surfaces
# to bridge the friction gap.
#
# Candidates (5-finger entries from top_opposition ranking, low E_fc):
#   idx 79   opp_dot 0.833   E_fc 0.001
#   idx 35   opp_dot 0.817   E_fc 0.000
#   idx 127  opp_dot 0.786   E_fc 0.002
#   idx 30   opp_dot 0.845   E_fc 0.114  (high — likely already poor)
#
# Config: μ_set=0.5 (μ_eff≈0.5), default 0.5× effort (the verified Stage-2
# settings — only the synth entry varies).
#
# Outputs: outputs/c1_lift/five_finger_at_mu05/idx_{N}/
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/result/synth_batch/cube_6cm.npy"
MU=0.5

IDXS=(79 35 127 30)

for IDX in "${IDXS[@]}"; do
    SUB="outputs/c1_lift/five_finger_at_mu05/idx_${IDX}"
    mkdir -p "$SUB"
    echo "============================================================"
    echo " idx = $IDX   μ_set = $MU   (μ_eff ≈ 0.5)"
    echo " → $SUB"
    echo "============================================================"

    if grep -q "^VERDICT:" "$SUB/run.log" 2>/dev/null; then
        echo "[skip] $SUB already has VERDICT"
        grep -E "cube rose|follow ratio|hold jitter|max rotation|VERDICT|friction\]" "$SUB/run.log" || true
        continue
    fi

    python -u scripts/b0_lift.py \
        --npy "$NPY" \
        --idx "$IDX" \
        --tag "idx${IDX}_mu${MU}" \
        --cube_size 0.06 \
        --table \
        --visible_table \
        --iso_view \
        --out_dir "$SUB" \
        --friction "$MU" \
        --damping 0.5 \
        --grip_effort_thumb_flex 0.30 \
        --grip_effort_thumb_opp  0.25 \
        --grip_effort_fingers    0.15 \
        --lift_dz 0.05 \
        --n_lift_sec 8.0 \
        --n_hold_sec 2.0 \
        --n_warmup_sec 1.5 \
        --n_settle_sec 0.5 \
        --n_traj_sec 4.0 \
        --approach_dz 0.10 \
        > "$SUB/run.log" 2>&1
    grep -E "cube rose|follow ratio|hold jitter|max rotation|VERDICT|friction\]|saturation" \
        "$SUB/run.log" || true
done

echo ""
echo "[sweep] 5-finger @ μ=0.5 done."
