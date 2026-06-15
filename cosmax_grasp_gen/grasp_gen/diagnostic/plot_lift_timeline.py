"""Plot the high-freq cube + joint dynamics over the lift timeline.

Reads the saved trajectory pickle from a b0_lift run and produces a
plot with phase boundaries marked so we can pinpoint exactly when
shaking starts/stops.
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rot_log", required=True, help="path to rot_log pickle")
    ap.add_argument("--phases", required=True,
                    help="comma-separated phase boundary times in seconds, "
                         "e.g. '4.0,4.5,6.0,8.0' for traj/settle/warmup/hold ends")
    ap.add_argument("--phase_names", default="traj,settle,warmup,hold,lift",
                    help="comma-separated names for phases between boundaries")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.rot_log, "rb") as f:
        log = pickle.load(f)
    phase_t = [float(x) for x in args.phases.split(",")]
    phase_names = args.phase_names.split(",")

    ts = np.array([r["t"] for r in log])
    cube_xy = np.array([(r["x"], r["y"]) for r in log])
    cube_z  = np.array([r["z"]  for r in log])
    angle   = np.array([r["angle_deg"] for r in log])

    # Compute jitter (delta cube position per step)
    cube_dx = np.linalg.norm(np.diff(cube_xy, axis=0), axis=1) * 1000  # mm
    ts_dx = (ts[:-1] + ts[1:]) / 2

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax0, ax1, ax2 = axes
    for ax in axes:
        for i, pt in enumerate(phase_t):
            ax.axvline(pt, color="gray", linestyle="--", linewidth=0.7)
            # label between boundaries
        # phase names: positions between t-boundaries
    # Add phase name labels at top
    edges = [ts.min()] + phase_t + [ts.max()]
    for i, name in enumerate(phase_names):
        if i + 1 < len(edges):
            mid = (edges[i] + edges[i + 1]) / 2
            ax0.text(mid, ax0.get_ylim()[1] if ax0.get_ylim()[1] != 0 else 1,
                     name, ha="center", va="bottom", fontsize=9, color="darkblue")

    ax0.plot(ts, angle, "b-", linewidth=0.8)
    ax0.set_ylabel("Cube angle (deg)")
    ax0.set_title("Cube orientation drift")
    ax0.grid(alpha=0.3)

    ax1.plot(ts, cube_xy[:, 0] * 1000, label="cube x (mm)")
    ax1.plot(ts, cube_xy[:, 1] * 1000, label="cube y (mm)")
    ax1.plot(ts, cube_z * 1000, label="cube z (mm)")
    ax1.set_ylabel("Cube position (mm)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    ax2.plot(ts_dx, cube_dx, "r-", linewidth=0.6)
    ax2.set_ylabel("Cube xy per-step delta (mm/step)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Cube motion magnitude (jitter indicator)")
    ax2.grid(alpha=0.3)

    # Re-add phase labels with corrected ylim
    ymax = ax0.get_ylim()[1]
    for i, name in enumerate(phase_names):
        if i + 1 < len(edges):
            mid = (edges[i] + edges[i + 1]) / 2
            ax0.text(mid, ymax * 0.95, name, ha="center", va="top", fontsize=9,
                     color="darkblue", fontweight="bold")

    fig.suptitle("Lift timeline (phase boundaries marked)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
