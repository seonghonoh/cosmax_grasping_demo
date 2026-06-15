"""Visualize a synthesized grasp pose: hand + cube in 4 views.

Loads a .npy entry, applies FK with the entry's qpos + wrist pose,
plots hand collision boxes + visual mesh point clouds + cube mesh in
top / front / side / iso views. Used for B0 diagnostic judgement —
"does the hand actually wrap the cube?".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import transforms3d
import trimesh
from urdf_parser_py.urdf import URDF

sys.path.insert(0, str(Path(__file__).parent))
from visualize_candidates import box_corners, BOX_EDGES, origin_to_T, axis_angle_to_T  # noqa


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
MESH_DIR = PROJECT_ROOT / "assets/hands/dg5fm/visual"
RESULT_NPY = (PROJECT_ROOT
              / "third_party/SeqMultiGrasp/data/experiments/b0_dg5fm_cube/results/cube.npy")
CUBE_MESH = (PROJECT_ROOT
             / "third_party/SeqMultiGrasp/data/meshdata/cube/coacd/decomposed.obj")
OUT = PROJECT_ROOT / "outputs/synth_fixed_4view.png"


JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]


def root_T_from_qpos(q: dict) -> np.ndarray:
    """Convert WRJR* / WRJT* in qpos dict into a 4x4 transform.
    Euler convention is sxyz (matches grasp_synth_runner)."""
    rx, ry, rz = q["WRJRx"], q["WRJRy"], q["WRJRz"]
    tx, ty, tz = q["WRJTx"], q["WRJTy"], q["WRJTz"]
    T = np.eye(4)
    T[:3, :3] = transforms3d.euler.euler2mat(rx, ry, rz, axes="sxyz")
    T[:3, 3] = [tx, ty, tz]
    return T


def build_fk_with_root(robot: URDF, joint_values: dict[str, float],
                       T_root: np.ndarray) -> dict[str, np.ndarray]:
    parent_of: dict[str, tuple[str, object]] = {}
    for j in robot.joints:
        parent_of[j.child] = (j.parent, j)
    children_set = {j.child for j in robot.joints}
    root = None
    for link in robot.links:
        if link.name not in children_set:
            root = link.name; break
    T_world: dict[str, np.ndarray] = {root: T_root}

    def compute(name: str) -> np.ndarray:
        if name in T_world:
            return T_world[name]
        parent_name, joint = parent_of[name]
        T_p = compute(parent_name)
        T_origin = origin_to_T(joint.origin)
        if joint.type in ("revolute", "continuous"):
            angle = joint_values.get(joint.name, 0.0)
            T_j = axis_angle_to_T(joint.axis, angle)
        elif joint.type == "prismatic":
            d = joint_values.get(joint.name, 0.0)
            T_j = np.eye(4); T_j[:3, 3] = np.array(joint.axis) * d
        else:
            T_j = np.eye(4)
        T = T_p @ T_origin @ T_j
        T_world[name] = T
        return T
    for link in robot.links:
        compute(link.name)
    return T_world


def load_visual_verts(name: str) -> np.ndarray:
    scene = trimesh.load(str(MESH_DIR / f"{name}.dae"))
    if hasattr(scene, "geometry"):
        return np.concatenate([np.asarray(g.vertices) for g in scene.geometry.values()], 0)
    return np.asarray(scene.vertices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0, help="0=best entry by total energy")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cube_size", type=float, default=0.05,
                    help="cube half-extent multiplier; mesh built with scale=1.0 → 5cm cube")
    args = ap.parse_args()

    data = np.load(RESULT_NPY, allow_pickle=True)
    order = sorted(range(len(data)), key=lambda i: data[i]["energy"])
    idx = order[args.rank]
    entry = data[idx]
    qpos = entry["qpos"]
    print(f"Visualizing rank={args.rank} (idx={idx}/{len(data)})")
    print(f"  energy={entry['energy']:.3f}  E_fc={entry['E_fc']:.4f}  "
          f"E_dis={entry['E_dis']:.4f}  E_pen={entry['E_pen']:.4f}  "
          f"E_spen={entry['E_spen']:.3f}")
    contact_idx = entry["contact_point_indices"]

    robot = URDF.from_xml_file(str(URDF_PATH))
    T_root = root_T_from_qpos(qpos)
    joint_vals = {jn: qpos.get(jn, 0.0) for jn in JOINT_NAMES}
    T_world = build_fk_with_root(robot, joint_vals, T_root)

    # Cube mesh (scale 1.0 = 5 cm? check by loading)
    cube_mesh = trimesh.load(str(CUBE_MESH), force="mesh")
    cube_verts = np.asarray(cube_mesh.vertices) * entry["scale"]
    cube_bounds = (cube_verts.min(0), cube_verts.max(0))
    cube_extent = cube_bounds[1] - cube_bounds[0]
    print(f"  cube extent (m): {cube_extent}")

    # Per-link boxes (collision) and mesh-vertex point clouds, transformed
    boxes_world: list[np.ndarray] = []
    pts_world: list[np.ndarray] = []
    finger_pts: dict[str, np.ndarray] = {}
    for link in robot.links:
        T = T_world[link.name]
        # collision box
        if link.collision is not None and hasattr(link.collision.geometry, "size"):
            size = link.collision.geometry.size
            oxyz = getattr(link.collision.origin, "xyz", None) or [0, 0, 0]
            orpy = getattr(link.collision.origin, "rpy", None) or [0, 0, 0]
            corners = box_corners(size, oxyz, orpy)
            corners_w = (corners @ T[:3, :3].T) + T[:3, 3]
            boxes_world.append(corners_w)
        # visual mesh (only for fingertips, for clarity)
        if link.name.endswith("_tip"):
            try:
                v = load_visual_verts(link.name)
                vw = (v @ T[:3, :3].T) + T[:3, 3]
                finger_pts[link.name] = vw
                pts_world.append(vw)
            except Exception as e:
                print(f"warn: could not load mesh for {link.name}: {e}")

    # Fingertip-cube distances (cube origin)
    print("\nFingertip distances to cube center (m):")
    cube_center = (cube_bounds[0] + cube_bounds[1]) / 2
    for tip in ["rl_dg_1_tip", "rl_dg_2_tip", "rl_dg_3_tip",
                "rl_dg_4_tip", "rl_dg_5_tip"]:
        T = T_world[tip]
        tip_p = T[:3, 3]
        d = np.linalg.norm(tip_p - cube_center)
        # Distance to nearest cube face (clamp into AABB)
        clamped = np.clip(tip_p, cube_bounds[0], cube_bounds[1])
        d_face = np.linalg.norm(tip_p - clamped)
        print(f"  {tip}: origin={np.round(tip_p,3)}, "
              f"dist_to_center={d*1000:.1f}mm, "
              f"dist_to_surface={d_face*1000:.1f}mm")

    # Plot
    fig = plt.figure(figsize=(18, 14))
    views = [("top (+Z)", (90, -90)),
             ("front (+X)", (0, 0)),
             ("side (+Y)", (0, 90)),
             ("iso", (25, -55))]

    all_pts = np.concatenate(
        [c for c in boxes_world] + [cube_verts] +
        ([p for p in pts_world] if pts_world else []),
        axis=0)
    lo, hi = all_pts.min(0), all_pts.max(0)
    c = (lo + hi) / 2
    span = max(hi - lo) / 2 + 0.02

    finger_color = {"1": "#d62728", "2": "#ff7f0e", "3": "#2ca02c",
                    "4": "#1f77b4", "5": "#9467bd"}

    for i, (title, (elev, azim)) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        # cube faces
        cube_face_corners = np.array([
            [cube_bounds[0][0], cube_bounds[0][1], cube_bounds[0][2]],
            [cube_bounds[1][0], cube_bounds[0][1], cube_bounds[0][2]],
            [cube_bounds[1][0], cube_bounds[1][1], cube_bounds[0][2]],
            [cube_bounds[0][0], cube_bounds[1][1], cube_bounds[0][2]],
            [cube_bounds[0][0], cube_bounds[0][1], cube_bounds[1][2]],
            [cube_bounds[1][0], cube_bounds[0][1], cube_bounds[1][2]],
            [cube_bounds[1][0], cube_bounds[1][1], cube_bounds[1][2]],
            [cube_bounds[0][0], cube_bounds[1][1], cube_bounds[1][2]],
        ])
        for a, b in BOX_EDGES:
            ax.plot([cube_face_corners[a, 0], cube_face_corners[b, 0]],
                    [cube_face_corners[a, 1], cube_face_corners[b, 1]],
                    [cube_face_corners[a, 2], cube_face_corners[b, 2]],
                    color="black", linewidth=2.0)
        # hand boxes
        for corners in boxes_world:
            for a, b in BOX_EDGES:
                ax.plot([corners[a, 0], corners[b, 0]],
                        [corners[a, 1], corners[b, 1]],
                        [corners[a, 2], corners[b, 2]],
                        color="gray", alpha=0.35, linewidth=0.5)
        # fingertip vertex clouds
        for link_name, pts in finger_pts.items():
            digit = link_name.split("_")[2]
            ax.scatter(pts[::3, 0], pts[::3, 1], pts[::3, 2],
                       c=finger_color.get(digit, "#000"), s=3, alpha=0.7)

        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(c[2] - span, c[2] + span)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=11)

    fig.suptitle(f"B0 synthesis result — rank {args.rank} (idx={idx}/{len(data)}), "
                 f"E_fc={entry['E_fc']:.3f} E_dis={entry['E_dis']:.3f} "
                 f"E_pen={entry['E_pen']:.4f}\n"
                 f"thumb=red  index=orange  middle=green  ring=blue  pinky=purple. "
                 f"Black=cube. Gray boxes=hand collision AABBs.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
