#!/usr/bin/env bash
# Task A — at realistic effective μ ≈ 0.5 (μ_set = 0.5 with PhysX 'average'
# combine + hand μ default 0.5), sweep grip-effort scale to find any config
# that still lifts the cube without tossing it.
#
# Effort scale applied uniformly:
#   thumb_flex = 0.60 * scale
#   thumb_opp  = 0.50 * scale
#   fingers    = 0.30 * scale
#
# Baseline verified-at-μ_eff=1.25 used scale=0.5 (the verified Stage 2 numbers).
#
# Sweep points: 0.5 / 0.7 / 1.0 / 1.3 / 1.5 . Higher pushes toward the
# "cube tossing" region (joint effort_limit_sim is 7.5 Nm; verified run
# peaked at 3.16 Nm so we have headroom).
#
# Outputs per scale: outputs/c1_lift/effort_at_mu05/eff_{X.X}/
#   scene_p*.png + trajectory + rotlog + run.log
# Summary plot via grasp_gen/diagnostic/plot_effort_sweep.py.
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

NPY="$PROJ/outputs/result/synth_batch/cube_6cm.npy"
MU=0.5

SCALES=(0.5 0.7 1.0 1.3 1.5)

for S in "${SCALES[@]}"; do
    TF=$(python -c "print(f'{0.60 * $S:.3f}')")
    TO=$(python -c "print(f'{0.50 * $S:.3f}')")
    FE=$(python -c "print(f'{0.30 * $S:.3f}')")

    SUB="outputs/c1_lift/effort_at_mu05/eff_${S}"
    mkdir -p "$SUB"
    echo "============================================================"
    echo " effort scale = ${S}×   μ_set = ${MU}   (μ_eff ≈ 0.5)"
    echo " thumb_flex=${TF}  thumb_opp=${TO}  fingers=${FE}"
    echo " → $SUB"
    echo "============================================================"

    if grep -q "^VERDICT:" "$SUB/run.log" 2>/dev/null; then
        echo "[skip] $SUB already has VERDICT — delete run.log to re-run"
        grep -E "cube rose|follow ratio|hold jitter|max rotation|VERDICT|friction\]" "$SUB/run.log" || true
        continue
    fi

    python -u scripts/b0_lift.py \
        --npy "$NPY" \
        --idx 16 \
        --tag "eff${S}_mu${MU}" \
        --cube_size 0.06 \
        --table \
        --visible_table \
        --iso_view \
        --out_dir "$SUB" \
        --friction "$MU" \
        --damping 0.5 \
        --grip_effort_thumb_flex "$TF" \
        --grip_effort_thumb_opp  "$TO" \
        --grip_effort_fingers    "$FE" \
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
echo "[sweep] effort@μ=0.5 done. plot:"
echo "  python -u grasp_gen/diagnostic/plot_effort_sweep.py"
