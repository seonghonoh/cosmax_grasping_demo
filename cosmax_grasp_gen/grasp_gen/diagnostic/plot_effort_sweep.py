"""Parse outputs/c1_lift/effort_at_mu05/eff_*/run.log → effort_at_mu05.png.

At fixed μ_eff ≈ 0.5 (μ_set=0.5), each effort scale is one data point.
Plots cube_rose / follow / rotation / jitter / peak torque vs effort scale.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SWEEP_DIR = PROJECT_ROOT / "outputs/c1_lift/effort_at_mu05"
OUT_PNG = PROJECT_ROOT / "outputs/c1_lift/effort_at_mu05.png"

PATTERNS = {
    "rose":   re.compile(r"cube rose\s*:\s*([+-]?[\d.]+)\s*mm"),
    "follow": re.compile(r"follow ratio\s*:\s*([\d.]+)\s*%"),
    "rot":    re.compile(r"cube max rotation\s*:\s*([\d.]+)\s*deg"),
    "jit":    re.compile(r"cube hold jitter\s*:\s*([\d.]+)\s*mm"),
    "tau":    re.compile(r"max\|τ\| during lift = ([\d.]+) Nm"),
    "verdict": re.compile(r"VERDICT:\s*(.+)"),
}


def parse_one(log_path: Path):
    txt = log_path.read_text(errors="ignore")
    out = {}
    for k, pat in PATTERNS.items():
        m = pat.search(txt)
        out[k] = (m.group(1).strip() if k == "verdict" else float(m.group(1))) if m else None
    return out


def main():
    rows = []
    for sub in sorted(SWEEP_DIR.glob("eff_*")):
        m = re.match(r"eff_([\d.]+)", sub.name)
        if not m:
            continue
        scale = float(m.group(1))
        log_path = sub / "run.log"
        if not log_path.exists():
            print(f"[skip] {sub.name}  no run.log")
            continue
        d = parse_one(log_path)
        d["scale"] = scale
        rows.append(d)
        held = d["verdict"] and "HELD" in d["verdict"]
        print(f"  scale={scale:.2f}×  rose={d['rose']}mm  follow={d['follow']}%  "
              f"rot={d['rot']}°  τ_peak={d['tau']}Nm  → {'HELD' if held else 'FAIL'}")

    rows.sort(key=lambda r: r["scale"])
    if not rows:
        print("[error] no sweep results in", SWEEP_DIR)
        return

    scales = [r["scale"] for r in rows]
    colors = ["green" if (r["verdict"] and "HELD" in r["verdict"]) else "red"
              for r in rows]

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

    def panel(ax, ys, ylabel, hline=None, ok_above=True):
        ax.plot(scales, ys, "-", color="C0", linewidth=2)
        for x, y, c in zip(scales, ys, colors):
            if y is None: continue
            ax.plot(x, y, "o", color=c, markersize=10, zorder=5)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if hline is not None:
            ax.axhline(hline, color="r", linestyle="--", alpha=0.5,
                       label=f"threshold ({hline})")
            ax.legend(loc="best", fontsize=8)

    panel(axs[0, 0], [r["rose"] for r in rows], "cube rose (mm)", 30)
    panel(axs[0, 1], [r["follow"] for r in rows], "follow ratio (%)", 80)
    panel(axs[0, 2], [r["rot"] for r in rows], "max cube rotation (deg)", 30)
    panel(axs[1, 0], [r["jit"] for r in rows], "hold jitter (mm)", 5)
    panel(axs[1, 1], [r["tau"] for r in rows], "peak |τ| during lift (Nm)", 7.5)
    axs[1, 2].axis("off")
    axs[1, 2].text(
        0.1, 0.5,
        "Sweep config:\n"
        "  μ_set = 0.5 (μ_eff ≈ 0.5)\n"
        "  idx 16, --table --visible_table\n"
        "  scaled efforts:\n"
        "    thumb_flex = 0.60 × scale\n"
        "    thumb_opp  = 0.50 × scale\n"
        "    fingers    = 0.30 × scale\n"
        "  effort_limit_sim = 7.5 Nm\n"
        "  green = HELD, red = FAILED",
        fontsize=10, family="monospace", va="center",
    )

    for ax in axs[1, :2]:
        ax.set_xlabel("effort scale")
    fig.suptitle(
        "c1_lift — effort sweep at realistic μ_eff ≈ 0.5 (idx 16)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"\nsaved {OUT_PNG}")


if __name__ == "__main__":
    main()
