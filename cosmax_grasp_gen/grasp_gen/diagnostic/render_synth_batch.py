"""Render every grasp pose in a synth-result .npy as a 4-view PNG.

Generic version of visualize_synth_result.py — accepts arbitrary object
mesh + npy + output dir instead of hard-coded cube.
"""
from __future__ import annotations

import argparse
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

JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]


def root_T_from_qpos(q):
    rx, ry, rz = q["WRJRx"], q["WRJRy"], q["WRJRz"]
    tx, ty, tz = q["WRJTx"], q["WRJTy"], q["WRJTz"]
    T = np.eye(4)
    T[:3, :3] = transforms3d.euler.euler2mat(rx, ry, rz, axes="sxyz")
    T[:3, 3] = [tx, ty, tz]
    return T


def build_fk_with_root(robot, joint_values, T_root):
    parent_of = {}
    for j in robot.joints:
        parent_of[j.child] = (j.parent, j)
    children_set = {j.child for j in robot.joints}
    root = next(l.name for l in robot.links if l.name not in children_set)
    T_world = {root: T_root}

    def compute(name):
        if name in T_world:
            return T_world[name]
        parent_name, joint = parent_of[name]
        T_p = compute(parent_name)
        T_origin = origin_to_T(joint.origin)
        if joint.type in ("revolute", "continuous"):
            T_j = axis_angle_to_T(joint.axis, joint_values.get(joint.name, 0.0))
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


def load_visual_verts(name):
    scene = trimesh.load(str(MESH_DIR / f"{name}.dae"))
    if hasattr(scene, "geometry"):
        return np.concatenate(
            [np.asarray(g.vertices) for g in scene.geometry.values()], 0)
    return np.asarray(scene.vertices)


def render_one(entry, robot, object_verts, object_faces, out_path, title_extra=""):
    qpos = entry["qpos"]
    T_root = root_T_from_qpos(qpos)
    joint_vals = {jn: qpos.get(jn, 0.0) for jn in JOINT_NAMES}
    T_world = build_fk_with_root(robot, joint_vals, T_root)

    obj_verts = object_verts * float(entry["scale"])

    boxes_world = []
    finger_pts = {}
    for link in robot.links:
        T = T_world[link.name]
        if link.collision is not None and hasattr(link.collision.geometry, "size"):
            size = link.collision.geometry.size
            oxyz = getattr(link.collision.origin, "xyz", None) or [0, 0, 0]
            orpy = getattr(link.collision.origin, "rpy", None) or [0, 0, 0]
            corners = box_corners(size, oxyz, orpy)
            boxes_world.append((corners @ T[:3, :3].T) + T[:3, 3])
        if link.name.endswith("_tip"):
            try:
                v = load_visual_verts(link.name)
                finger_pts[link.name] = (v @ T[:3, :3].T) + T[:3, 3]
            except Exception:
                pass

    fig = plt.figure(figsize=(14, 11))
    views = [("top (+Z)", (90, -90)), ("front (+X)", (0, 0)),
             ("side (+Y)", (0, 90)), ("iso", (25, -55))]

    all_pts = np.concatenate(
        boxes_world + [obj_verts] + list(finger_pts.values()), axis=0)
    lo, hi = all_pts.min(0), all_pts.max(0)
    c = (lo + hi) / 2
    span = max(hi - lo) / 2 + 0.02

    finger_color = {"1": "#d62728", "2": "#ff7f0e", "3": "#2ca02c",
                    "4": "#1f77b4", "5": "#9467bd"}

    # subsample object edges for speed (every k-th face)
    k_face = max(1, len(object_faces) // 400)
    face_subset = object_faces[::k_face]

    for i, (vtitle, (elev, azim)) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        # object as wireframe
        for tri in face_subset:
            pts = obj_verts[tri]
            ax.plot([pts[0, 0], pts[1, 0], pts[2, 0], pts[0, 0]],
                    [pts[0, 1], pts[1, 1], pts[2, 1], pts[0, 1]],
                    [pts[0, 2], pts[1, 2], pts[2, 2], pts[0, 2]],
                    color="black", linewidth=0.4, alpha=0.5)
        # hand collision boxes
        for corners in boxes_world:
            for a, b in BOX_EDGES:
                ax.plot([corners[a, 0], corners[b, 0]],
                        [corners[a, 1], corners[b, 1]],
                        [corners[a, 2], corners[b, 2]],
                        color="gray", alpha=0.35, linewidth=0.5)
        for link_name, pts in finger_pts.items():
            digit = link_name.split("_")[2]
            ax.scatter(pts[::3, 0], pts[::3, 1], pts[::3, 2],
                       c=finger_color.get(digit, "#000"), s=3, alpha=0.7)

        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(c[2] - span, c[2] + span)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(vtitle, fontsize=10)

    if "energy" in entry:
        energy_line = (
            f"E={entry['energy']:.3f}  E_fc={entry['E_fc']:.3f}  "
            f"E_dis={entry['E_dis']:.4f}  E_pen={entry['E_pen']:.4f}")
    else:
        energy_line = f"orig_idx={entry.get('original_idx', '?')}"
    fig.suptitle(
        f"{title_extra}  {energy_line}\n"
        f"thumb=red  index=orange  middle=green  ring=blue  pinky=purple",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True, help="synth result .npy")
    ap.add_argument("--object_mesh", required=True, help="object .obj")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_n", type=int, default=0,
                    help="render only top N (by energy); 0 = all")
    args = ap.parse_args()

    data = np.load(args.npy, allow_pickle=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "energy" in data[0]:
        order = sorted(range(len(data)), key=lambda i: data[i]["energy"])
    else:
        order = list(range(len(data)))  # success.npy: already filtered, no energy field
    if args.top_n > 0:
        order = order[:args.top_n]

    robot = URDF.from_xml_file(str(URDF_PATH))
    obj_mesh = trimesh.load(args.object_mesh, force="mesh")
    object_verts = np.asarray(obj_mesh.vertices)
    object_faces = np.asarray(obj_mesh.faces)
    print(f"object mesh: {len(object_verts)} verts, {len(object_faces)} faces")
    print(f"rendering {len(order)}/{len(data)} entries -> {out_dir}")

    for rank, idx in enumerate(order):
        entry = data[idx]
        if "energy" in entry:
            name = f"rank{rank:03d}_idx{idx:03d}_E{entry['energy']:.3f}.png"
        else:
            name = f"rank{rank:03d}_origidx{entry.get('original_idx', idx):03d}.png"
        out_path = out_dir / name
        render_one(entry, robot, object_verts, object_faces, out_path,
                   title_extra=f"rank {rank}/{len(order)-1} (idx {idx})")
        if rank % 10 == 0 or rank == len(order) - 1:
            print(f"  [{rank+1:3d}/{len(order)}] {name}")
    print(f"done. {len(order)} PNGs in {out_dir}")


if __name__ == "__main__":
    main()
