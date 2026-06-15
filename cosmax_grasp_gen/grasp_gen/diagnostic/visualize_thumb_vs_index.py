"""Side-by-side thumb chain vs index chain: shows the pulp-axis convention
mismatch that places thumb contact candidates on the wrong face.

For each link, plots mesh point cloud (light blue), collision AABB box
(gray), and contact candidates (red), with link-local axes (RGB = XYZ).

Expectation:
  - Index chain (rl_dg_2_*): pulp = +X face. Candidates should land on +X.
  - Thumb chain (rl_dg_1_*): pulp = +Z face (mesh asymmetric in Z).
    Candidates currently land on +X, which is the *lateral side* — wrong.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from urdf_parser_py.urdf import URDF

sys.path.insert(0, str(Path(__file__).parent))
from visualize_candidates import box_corners, BOX_EDGES  # noqa


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
CAND_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
MESH_DIR = PROJECT_ROOT / "assets/hands/dg5fm/visual"
OUT = PROJECT_ROOT / "outputs/thumb_vs_index_link_local.png"


def load_mesh_verts(name: str) -> np.ndarray:
    scene = trimesh.load(str(MESH_DIR / f"{name}.dae"))
    if hasattr(scene, "geometry"):
        return np.concatenate([np.asarray(g.vertices) for g in scene.geometry.values()], 0)
    return np.asarray(scene.vertices)


def plot_link(ax, link_name, robot_links, cand_per_link):
    verts = load_mesh_verts(link_name)
    link = next(l for l in robot_links if l.name == link_name)
    size = link.collision.geometry.size
    oxyz = getattr(link.collision.origin, "xyz", None) or [0, 0, 0]
    orpy = getattr(link.collision.origin, "rpy", None) or [0, 0, 0]
    bc = box_corners(size, oxyz, orpy)
    cands = np.asarray(cand_per_link[link_name]) if cand_per_link[link_name] else np.zeros((0, 3))

    ax.scatter(verts[::3, 0], verts[::3, 1], verts[::3, 2],
               c="lightblue", s=1, alpha=0.4)
    for a, b in BOX_EDGES:
        ax.plot([bc[a, 0], bc[b, 0]], [bc[a, 1], bc[b, 1]], [bc[a, 2], bc[b, 2]],
                color="gray", linewidth=0.8, alpha=0.6)
    if len(cands) > 0:
        ax.scatter(cands[:, 0], cands[:, 1], cands[:, 2],
                   c="red", s=40, edgecolors="black", linewidths=0.5)
    L = 0.015
    ax.quiver(0, 0, 0, L, 0, 0, color="red",   linewidth=2)
    ax.quiver(0, 0, 0, 0, L, 0, color="green", linewidth=2)
    ax.quiver(0, 0, 0, 0, 0, L, color="blue",  linewidth=2)

    all_pts = np.concatenate([verts, bc] + ([cands] if len(cands) > 0 else []), axis=0)
    lo, hi = all_pts.min(0), all_pts.max(0)
    c = (lo + hi) / 2
    r = max(hi - lo) / 2 + 0.005
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_xlabel("X (red)"); ax.set_ylabel("Y (green)"); ax.set_zlabel("Z (blue)")
    ax.view_init(elev=20, azim=35)
    bx = hi - lo
    return f"mesh X={bx[0]*1000:.0f} Y={bx[1]*1000:.0f} Z={bx[2]*1000:.0f}mm"


def main():
    robot = URDF.from_xml_file(str(URDF_PATH))
    cand_per_link = json.loads(CAND_PATH.read_text())

    thumb = ["rl_dg_1_2", "rl_dg_1_3", "rl_dg_1_4", "rl_dg_1_tip"]
    index = ["rl_dg_2_2", "rl_dg_2_3", "rl_dg_2_4", "rl_dg_2_tip"]
    roles = ["proximal", "intermediate", "distal", "tip"]

    fig = plt.figure(figsize=(20, 9))
    for col, (t_link, i_link, role) in enumerate(zip(thumb, index, roles)):
        ax_t = fig.add_subplot(2, 4, col + 1, projection="3d")
        info_t = plot_link(ax_t, t_link, robot.links, cand_per_link)
        ax_t.set_title(f"THUMB {role}\n{t_link}  ({info_t})", fontsize=10)

        ax_i = fig.add_subplot(2, 4, col + 5, projection="3d")
        info_i = plot_link(ax_i, i_link, robot.links, cand_per_link)
        ax_i.set_title(f"INDEX {role}\n{i_link}  ({info_i})", fontsize=10)

    fig.suptitle("THUMB chain (top) vs INDEX chain (bottom) — link-local frame.\n"
                 "Red dots = contact candidates. Light blue = mesh point cloud. Gray = AABB box.\n"
                 "Index tip mesh is asymmetric in +X (pulp side). Thumb tip mesh is asymmetric in +Z (pulp side).\n"
                 "Both chains have candidates on +X face — INDEX correct, THUMB on lateral side (wrong).",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
