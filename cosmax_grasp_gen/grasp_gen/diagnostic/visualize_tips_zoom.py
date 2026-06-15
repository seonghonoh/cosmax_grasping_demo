"""Per-fingertip zoomed view: visual mesh + box + contact candidates.

Compares the actual surface mesh against where contact candidates land
on each tip. Critical for spotting orientation-convention mismatches
between thumb and 4-finger tips.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
import transforms3d
from urdf_parser_py.urdf import URDF

sys.path.insert(0, str(Path(__file__).parent))
from visualize_candidates import build_fk, box_corners, BOX_EDGES  # noqa


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
CAND_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
MESH_DIR = PROJECT_ROOT / "assets/hands/dg5fm/visual"
OUT = PROJECT_ROOT / "outputs/tips_zoom.png"


def load_mesh_verts(name: str) -> np.ndarray:
    scene = trimesh.load(str(MESH_DIR / f"{name}.dae"))
    if hasattr(scene, "geometry"):
        all_v = []
        for g in scene.geometry.values():
            all_v.append(np.asarray(g.vertices))
        return np.concatenate(all_v, axis=0)
    return np.asarray(scene.vertices)


def main():
    robot = URDF.from_xml_file(str(URDF_PATH))
    T_world = build_fk(robot, {})
    cand_per_link = json.loads(CAND_PATH.read_text())

    coll_box = {}
    for link in robot.links:
        if link.collision and hasattr(link.collision.geometry, "size"):
            size = link.collision.geometry.size
            oxyz = getattr(link.collision.origin, "xyz", None) or [0, 0, 0]
            orpy = getattr(link.collision.origin, "rpy", None) or [0, 0, 0]
            coll_box[link.name] = (size, oxyz, orpy)

    tips = ["rl_dg_1_tip", "rl_dg_2_tip", "rl_dg_3_tip", "rl_dg_4_tip", "rl_dg_5_tip"]
    titles = ["Thumb (1_tip)", "Index (2_tip)", "Middle (3_tip)", "Ring (4_tip)", "Pinky (5_tip)"]

    fig = plt.figure(figsize=(20, 8))

    for i, (link_name, title) in enumerate(zip(tips, titles)):
        # work in LINK-LOCAL frame (no FK applied) so we can compare conventions
        verts_local = load_mesh_verts(link_name)
        size, oxyz, orpy = coll_box[link_name]
        cands = np.asarray(cand_per_link[link_name])

        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        # mesh (light)
        ax.scatter(verts_local[::3, 0], verts_local[::3, 1], verts_local[::3, 2],
                   c="lightblue", s=1, alpha=0.3, label="mesh")
        # collision box
        bc = box_corners(size, oxyz, orpy)
        for a, b in BOX_EDGES:
            ax.plot([bc[a, 0], bc[b, 0]], [bc[a, 1], bc[b, 1]], [bc[a, 2], bc[b, 2]],
                    color="gray", linewidth=0.8, alpha=0.5)
        # candidates
        ax.scatter(cands[:, 0], cands[:, 1], cands[:, 2],
                   c="red", s=50, edgecolors="black", linewidths=0.6, label="contact_cand")
        # axes arrows from link origin
        L = 0.012
        ax.quiver(0, 0, 0, L, 0, 0, color="red",   linewidth=2)
        ax.quiver(0, 0, 0, 0, L, 0, color="green", linewidth=2)
        ax.quiver(0, 0, 0, 0, 0, L, color="blue",  linewidth=2)
        ax.text(L*1.05, 0, 0, "+X", color="red",   fontsize=9)
        ax.text(0, L*1.05, 0, "+Y", color="green", fontsize=9)
        ax.text(0, 0, L*1.05, "+Z", color="blue",  fontsize=9)

        # equal aspect
        all_pts = np.concatenate([verts_local, cands, bc], axis=0)
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        c = (lo + hi) / 2
        r = max(hi - lo) / 2 + 0.003
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)

        bx = hi - lo
        ax.set_title(f"{title}\nmesh extents X={bx[0]*1000:.0f}mm Y={bx[1]*1000:.0f}mm Z={bx[2]*1000:.0f}mm",
                     fontsize=10)
        ax.view_init(elev=20, azim=45)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

    fig.suptitle("Per-fingertip link-local frame: visual mesh (blue dots), AABB box (gray), contact candidates (red).\n"
                 "Candidates should land on the **palm-side pulp face** of each tip.",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print(f"Wrote {OUT}")

    print()
    print("Per-tip mesh asymmetry (tells us which axis is the pulp face):")
    for link_name, title in zip(tips, titles):
        verts = load_mesh_verts(link_name)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        print(f"  {title}: X=[{lo[0]:+.4f}, {hi[0]:+.4f}]  Y=[{lo[1]:+.4f}, {hi[1]:+.4f}]  Z=[{lo[2]:+.4f}, {hi[2]:+.4f}]")
        # Identify probable pulp face: the axis where the mesh extends asymmetrically
        # (one side at ~0 and other side extended)
        cands = np.asarray(cand_per_link[link_name])
        c_mean = cands.mean(axis=0)
        print(f"    candidate mean = ({c_mean[0]:+.4f}, {c_mean[1]:+.4f}, {c_mean[2]:+.4f})")


if __name__ == "__main__":
    main()
