"""Parse outputs/c1_lift/mu_*/run.log into a friction sensitivity plot.

For each μ:
  cube_rose (mm) — main grip-success metric
  rotation (deg) — stability proxy
  jitter   (mm) — settle stability
  follow ratio (%) — does cube track the mount?

Plots a 4-panel summary vs μ_set, with a secondary x-axis showing the
effective μ (= (μ_set + 0.5) / 2) at the finger↔cube contact under PhysX
'average' combine mode (hand defaults to 0.5).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SWEEP_DIR = PROJECT_ROOT / "outputs/c1_lift"
OUT_PNG = SWEEP_DIR / "friction_sweep.png"

PATTERNS = {
    "rose":   re.compile(r"cube rose\s*:\s*([+-]?[\d.]+)\s*mm"),
    "follow": re.compile(r"follow ratio\s*:\s*([\d.]+)\s*%"),
    "rot":    re.compile(r"cube max rotation\s*:\s*([\d.]+)\s*deg"),
    "jit":    re.compile(r"cube hold jitter\s*:\s*([\d.]+)\s*mm"),
    "verdict": re.compile(r"VERDICT:\s*(.+)"),
}


def parse_one(log_path: Path):
    txt = log_path.read_text(errors="ignore")
    out = {}
    for k, pat in PATTERNS.items():
        m = pat.search(txt)
        out[k] = (m.group(1) if k == "verdict" else float(m.group(1))) if m else None
    return out


def main():
    rows = []
    for sub in sorted(SWEEP_DIR.glob("mu_*")):
        m = re.match(r"mu_([\d.]+)", sub.name)
        if not m:
            continue
        mu_set = float(m.group(1))
        log_path = sub / "run.log"
        if not log_path.exists():
            print(f"[skip] {sub.name}  no run.log")
            continue
        d = parse_one(log_path)
        d["mu_set"] = mu_set
        d["mu_eff"] = (mu_set + 0.5) / 2  # PhysX 'average' + hand default 0.5
        rows.append(d)
        print(f"  μ_set={mu_set:.2f}  eff={d['mu_eff']:.2f}  "
              f"rose={d['rose']}mm  follow={d['follow']}%  "
              f"rot={d['rot']}°  jit={d['jit']}mm  → {d['verdict']}")

    rows.sort(key=lambda r: r["mu_set"])
    if not rows:
        print("[error] no sweep results found in", SWEEP_DIR)
        return

    mus = [r["mu_set"] for r in rows]
    effs = [r["mu_eff"] for r in rows]

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    def plot_panel(ax, ys, ylabel, ylim=None, h_thresh=None, ok_above=True):
        ax.plot(mus, ys, "o-", color="C0", linewidth=2, markersize=8)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)
        if h_thresh is not None:
            ax.axhline(h_thresh, color="r", linestyle="--", alpha=0.6,
                       label=f"threshold ({h_thresh})")
            ax.legend(loc="best", fontsize=8)
        # Color points by VERDICT
        for x, y, r in zip(mus, ys, rows):
            if y is None:
                continue
            held = r["verdict"] and "HELD" in r["verdict"]
            ax.plot(x, y, "o", color="green" if held else "red",
                    markersize=10, zorder=5)

    plot_panel(axs[0, 0], [r["rose"] for r in rows],
               "cube rose (mm)", h_thresh=30, ok_above=True)
    plot_panel(axs[0, 1], [r["follow"] for r in rows],
               "follow ratio (%)", h_thresh=80, ok_above=True)
    plot_panel(axs[1, 0], [r["rot"] for r in rows],
               "max cube rotation (deg)", h_thresh=30, ok_above=False)
    plot_panel(axs[1, 1], [r["jit"] for r in rows],
               "hold jitter (mm)", h_thresh=5, ok_above=False)

    for ax in axs[1, :]:
        ax.set_xlabel(r"$\mu_{\rm set}$ on cube/table/ground (HI_FRIC)")

    # Secondary x-axis showing effective μ
    for ax in axs.flat:
        sec = ax.secondary_xaxis(
            "top",
            functions=(lambda x: (x + 0.5) / 2,
                       lambda y: 2 * y - 0.5),
        )
        sec.set_xlabel(r"effective $\mu$ at finger↔cube (avg w/ hand $\mu$=0.5)",
                       fontsize=9)

    fig.suptitle(
        "c1_lift — friction sensitivity sweep (idx 16, table, slow lift)\n"
        "green = grasp HELD, red = grasp lost",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"\nsaved {OUT_PNG}")


if __name__ == "__main__":
    main()
