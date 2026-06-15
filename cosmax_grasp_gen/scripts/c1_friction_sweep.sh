#!/usr/bin/env bash
# μ sensitivity sweep — does the verified idx 16 grasp still lift at
# realistic friction values? Hand uses PhysX default μ ~0.5, so with the
# 'average' combine mode, effective μ at finger↔cube contact ≈
# (μ_set + 0.5) / 2. The verified baseline μ_set=2.0 → effective ~1.25.
#
# Sweep values cover real polymer-on-plastic / rubber-on-plastic range
# (effective ~0.65–1.25).
#
# Outputs per μ: outputs/c1_lift/mu_{X.X}/
#   c1_idx16_run.log  + scene_p*.png + trajectory.png + rotlog.pkl
# Combined summary: outputs/c1_lift/friction_sweep.png (made by sweep parser).
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/result/synth_batch/cube_6cm.npy"

MUS=(2.0 1.5 1.2 1.0 0.8)

for MU in "${MUS[@]}"; do
    SUB="outputs/c1_lift/mu_${MU}"
    mkdir -p "$SUB"
    echo "============================================================"
    echo " μ_set = $MU   (effective μ ≈ $(python -c "print(f'{($MU + 0.5)/2:.2f}')"))"
    echo " → $SUB"
    echo "============================================================"

    if grep -q "^VERDICT:" "$SUB/run.log" 2>/dev/null; then
        echo "[skip] $SUB already has VERDICT in run.log; rerun by deleting it"
        grep -E "cube rose|follow ratio|hold jitter|max rotation|VERDICT|friction\]" "$SUB/run.log" || true
        continue
    fi

    python -u scripts/b0_lift.py \
        --npy "$NPY" \
        --idx 16 \
        --tag "c1_idx16_mu${MU}" \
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
    grep -E "cube rose|follow ratio|hold jitter|max rotation|VERDICT|friction\]" \
        "$SUB/run.log" || true
done

echo ""
echo "[sweep] all runs done. parse + plot:"
echo "  python -u grasp_gen/diagnostic/plot_friction_sweep.py"
