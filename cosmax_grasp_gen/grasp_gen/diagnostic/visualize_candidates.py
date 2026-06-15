"""Visualize DG-5F-M contact candidates on the hand at rest pose.

Renders the hand collision boxes (from primitive URDF) + candidate
scatter points in 4 views and writes to outputs/. Purpose: verify
candidates land on each fingertip surface before running synthesis.

No SeqMultiGrasp dependency; uses urdf_parser_py for FK at zero joints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import transforms3d
from urdf_parser_py.urdf import URDF


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
CAND_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
OUT_DIR = PROJECT_ROOT / "outputs"


def origin_to_T(origin) -> np.ndarray:
    T = np.eye(4)
    if origin is None:
        return T
    xyz = getattr(origin, "xyz", None) or [0, 0, 0]
    rpy = getattr(origin, "rpy", None) or [0, 0, 0]
    T[:3, :3] = transforms3d.euler.euler2mat(*rpy)
    T[:3, 3] = xyz
    return T


def axis_angle_to_T(axis, angle) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = transforms3d.axangles.axangle2mat(axis, angle)
    return T


def build_fk(robot: URDF, joint_values: dict[str, float]) -> dict[str, np.ndarray]:
    """Return link_name -> 4x4 world transform. Root link at identity."""
    parent_of: dict[str, tuple[str, object]] = {}
    for j in robot.joints:
        parent_of[j.child] = (j.parent, j)

    root = None
    children_set = {j.child for j in robot.joints}
    for link in robot.links:
        if link.name not in children_set:
            root = link.name
            break
    assert root is not None, "no root link found"

    T_world: dict[str, np.ndarray] = {root: np.eye(4)}

    def compute(link_name: str) -> np.ndarray:
        if link_name in T_world:
            return T_world[link_name]
        parent_name, joint = parent_of[link_name]
        T_p = compute(parent_name)
        T_origin = origin_to_T(joint.origin)
        if joint.type in ("revolute", "continuous"):
            angle = joint_values.get(joint.name, 0.0)
            T_j = axis_angle_to_T(joint.axis, angle)
        elif joint.type == "prismatic":
            d = joint_values.get(joint.name, 0.0)
            T_j = np.eye(4)
            T_j[:3, 3] = np.array(joint.axis) * d
        else:  # fixed
            T_j = np.eye(4)
        T = T_p @ T_origin @ T_j
        T_world[link_name] = T
        return T

    for link in robot.links:
        compute(link.name)
    return T_world


def box_corners(size, origin_xyz, origin_rpy) -> np.ndarray:
    sx, sy, sz = size
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    corners = np.array([
        [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
        [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
    ])
    R = transforms3d.euler.euler2mat(*(origin_rpy or [0, 0, 0]))
    corners = corners @ R.T + np.array(origin_xyz or [0, 0, 0])
    return corners


BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR / "candidates_4view.png"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    robot = URDF.from_xml_file(str(URDF_PATH))
    cand_per_link: dict[str, list[list[float]]] = json.loads(CAND_PATH.read_text())

    T_world = build_fk(robot, joint_values={})

    boxes_world: list[np.ndarray] = []
    fingertip_corners: dict[str, np.ndarray] = {}
    for link in robot.links:
        coll = link.collision
        if coll is None or not hasattr(coll.geometry, "size"):
            continue
        size = coll.geometry.size
        oxyz = getattr(coll.origin, "xyz", None) or [0, 0, 0]
        orpy = getattr(coll.origin, "rpy", None) or [0, 0, 0]
        corners_local = box_corners(size, oxyz, orpy)
        T = T_world[link.name]
        corners_w = (corners_local @ T[:3, :3].T) + T[:3, 3]
        boxes_world.append(corners_w)
        if link.name.endswith("_tip"):
            fingertip_corners[link.name] = corners_w

    cand_world: dict[str, np.ndarray] = {}
    for link_name, pts in cand_per_link.items():
        if not pts:
            continue
        pts_l = np.asarray(pts, dtype=float)
        if link_name not in T_world:
            continue
        T = T_world[link_name]
        pts_w = (pts_l @ T[:3, :3].T) + T[:3, 3]
        cand_world[link_name] = pts_w

    print(f"{'link':<14} {'n_cand':>6}  {'cand_center (world)':<35}  {'box_center (world)':<35}")
    print("-" * 100)
    role_color = {}
    for link_name, pts_w in cand_world.items():
        center = pts_w.mean(axis=0)
        T = T_world[link_name]
        box_origin_l = np.zeros(3)
        for link in robot.links:
            if link.name == link_name and link.collision is not None:
                oxyz = getattr(link.collision.origin, "xyz", None) or [0, 0, 0]
                box_origin_l = np.array(oxyz)
                break
        box_center_w = T[:3, :3] @ box_origin_l + T[:3, 3]
        marker = " <-- TIP" if link_name.endswith("_tip") else ""
        print(f"{link_name:<14} {len(pts_w):>6}  {tuple(np.round(center, 4))!s:<35}  {tuple(np.round(box_center_w, 4))!s:<35}{marker}")

    fig = plt.figure(figsize=(16, 14))
    views = [
        ("top (+Z)",   (90, -90)),
        ("front (+X)", (0, 0)),
        ("side (+Y)",  (0, 90)),
        ("iso",        (30, -60)),
    ]

    all_pts = np.concatenate([c for c in boxes_world], axis=0)
    all_pts = np.concatenate([all_pts] + [v for v in cand_world.values()], axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    pad = 0.01
    center = (lo + hi) / 2
    span = max(hi - lo) / 2 + pad

    finger_color = {
        "1": "#d62728",
        "2": "#ff7f0e",
        "3": "#2ca02c",
        "4": "#1f77b4",
        "5": "#9467bd",
    }

    def cand_color(link_name: str) -> str:
        if link_name == "base_link":
            return "#8c564b"
        if link_name.startswith("rl_dg_") and len(link_name) > 6:
            digit = link_name.split("_")[2]
            return finger_color.get(digit, "#000000")
        return "#000000"

    for i, (title, (elev, azim)) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        for corners in boxes_world:
            for a, b in BOX_EDGES:
                ax.plot([corners[a, 0], corners[b, 0]],
                        [corners[a, 1], corners[b, 1]],
                        [corners[a, 2], corners[b, 2]],
                        color="gray", alpha=0.35, linewidth=0.6)
        for link_name, pts in cand_world.items():
            c = cand_color(link_name)
            is_tip = link_name.endswith("_tip")
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       c=c, s=24 if is_tip else 10,
                       marker="o" if is_tip else "^",
                       edgecolors="black" if is_tip else "none",
                       linewidths=0.5,
                       label=link_name if i == 3 and is_tip else None)
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(center[2] - span, center[2] + span)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_title(title)
        ax.view_init(elev=elev, azim=azim)
        if i == 3:
            ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), fontsize=7)

    fig.suptitle("DG-5F-M contact candidates @ joint=0 (rest). Tips: filled circles. Phalanges: triangles.",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nWrote {args.out}")

    n_tips = sum(1 for k in cand_per_link if k.endswith("_tip"))
    n_tip_pts = sum(len(cand_per_link[k]) for k in cand_per_link if k.endswith("_tip"))
    n_total = sum(len(v) for v in cand_per_link.values())
    print(f"\nSummary: {n_total} candidate points across {sum(1 for v in cand_per_link.values() if v)} links")
    print(f"  fingertips: {n_tips} links, {n_tip_pts} pts total")


if __name__ == "__main__":
    main()
