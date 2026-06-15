"""Color-coded finger render for verifying tip(_tip) vs distal phalanx(_4)
region split, with contact_point_indices marked on the hand at a synth pose.

Used to decide whether the USD collision split tip vs phalanx aligns with
the real DG-5F-M rubber pulp region before patching the USD (option A in
the lift refactor plan).

Colors:
  red   = rl_dg_F_tip mesh (PROPOSED rubber region — to be verified vs real)
  gray  = rl_dg_F_4 mesh   (distal housing, would stay rigid)
  light = all other phalanges + palm (rigid)
  green = contact point world positions (from entry["contact_point_indices"])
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from urdf_parser_py.urdf import URDF

sys.path.insert(0, str(Path(__file__).parent))
from visualize_candidates import origin_to_T, axis_angle_to_T  # noqa

PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
VISUAL_DIR = PROJECT_ROOT / "assets/hands/dg5fm/visual"
CAND_JSON = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"

JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]


def root_T(q):
    T = np.eye(4)
    T[:3, :3] = transforms3d.euler.euler2mat(
        q["WRJRx"], q["WRJRy"], q["WRJRz"], axes="sxyz")
    T[:3, 3] = [q["WRJTx"], q["WRJTy"], q["WRJTz"]]
    return T


def fk(robot, qpos, T_r):
    parent_of = {j.child: (j.parent, j) for j in robot.joints}
    children_set = {j.child for j in robot.joints}
    root_link = next(l.name for l in robot.links if l.name not in children_set)
    T_world = {root_link: T_r}

    def compute(name):
        if name in T_world:
            return T_world[name]
        pname, j = parent_of[name]
        T_p = compute(pname)
        T_o = origin_to_T(j.origin)
        if j.type in ("revolute", "continuous"):
            T_j = axis_angle_to_T(j.axis, qpos.get(j.name, 0.0))
        elif j.type == "prismatic":
            T_j = np.eye(4)
            T_j[:3, 3] = np.array(j.axis) * qpos.get(j.name, 0.0)
        else:
            T_j = np.eye(4)
        T_world[name] = T_p @ T_o @ T_j
        return T_world[name]

    for link in robot.links:
        compute(link.name)
    return T_world


def load_mesh_verts_faces(link_name):
    p = VISUAL_DIR / f"{link_name}.dae"
    if not p.exists():
        return None, None
    scene = trimesh.load(str(p), force="scene")
    if hasattr(scene, "geometry"):
        all_verts = []
        all_faces = []
        offset = 0
        for g in scene.geometry.values():
            v = np.asarray(g.vertices)
            f = np.asarray(g.faces) + offset
            all_verts.append(v)
            all_faces.append(f)
            offset += len(v)
        if not all_verts:
            return None, None
        return np.concatenate(all_verts), np.concatenate(all_faces)
    return np.asarray(scene.vertices), np.asarray(scene.faces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default=None,
                    help="ignored when --rest_pose is given")
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--rest_pose", action="store_true",
                    help="open hand at world origin (qpos=0, wrist=identity); "
                         "no contact points")
    args = ap.parse_args()

    robot = URDF.from_xml_file(str(URDF_PATH))
    if args.rest_pose:
        T_r = np.eye(4)
        joints = {jn: 0.0 for jn in JOINT_NAMES}
        cpi = []
        print("[rest_pose] open hand at origin")
    else:
        if args.npy is None or args.idx is None:
            ap.error("--npy and --idx required unless --rest_pose")
        data = np.load(args.npy, allow_pickle=True)
        entry = data[args.idx]
        q = entry["qpos"]
        cpi = list(entry["contact_point_indices"])
        print(f"entry idx={args.idx}  contact_point_indices={cpi}")
        T_r = root_T(q)
        joints = {jn: q.get(jn, 0.0) for jn in JOINT_NAMES}
    T_world = fk(robot, joints, T_r)

    with open(CAND_JSON) as f:
        cands = json.load(f)
    idx_to_link = []
    idx_to_local = []
    for link, pts in cands.items():
        idx_to_link.extend([link] * len(pts))
        idx_to_local.extend(pts)

    contact_world = []
    contact_link = []
    for cand_idx in cpi:
        link = idx_to_link[cand_idx]
        local = np.asarray(idx_to_local[cand_idx])
        T = T_world.get(link)
        if T is None:
            continue
        world = T[:3, :3] @ local + T[:3, 3]
        contact_world.append(world)
        contact_link.append(link)
    contact_world = np.array(contact_world) if contact_world else np.empty((0, 3))

    # Categorize each link by render group
    TIP_COLOR = "#e63946"
    DISTAL4_COLOR = "#6a87ad"
    PHAL_OTHER_COLOR = "#cfd5db"
    PALM_COLOR = "#a8b1bb"

    def link_color(name):
        if name.endswith("_tip"):
            return TIP_COLOR, 0.95     # tip = red (PROPOSED rubber)
        if name.endswith("_4"):
            return DISTAL4_COLOR, 0.90  # distal housing = blue-gray
        if name.startswith("rl_dg_") and len(name) > 6 and name[6].isdigit():
            return PHAL_OTHER_COLOR, 0.85  # other phalanges
        return PALM_COLOR, 0.85         # palm/base

    fig = plt.figure(figsize=(20, 16))
    views = [("top (+Z)", (90, -90)),
             ("front (+X)", (0, 0)),
             ("side (+Y)", (0, 90)),
             ("iso", (28, -50))]

    # Collect all verts to set common bounds
    all_world_verts = []
    poly_data = []   # (verts_world, faces, color, alpha)
    for link in robot.links:
        v, f = load_mesh_verts_faces(link.name)
        if v is None:
            continue
        T = T_world.get(link.name)
        if T is None:
            continue
        vw = (T[:3, :3] @ v.T).T + T[:3, 3]
        all_world_verts.append(vw)
        col, alpha = link_color(link.name)
        poly_data.append((vw, f, col, alpha))

    all_pts = np.concatenate(all_world_verts + [contact_world]
                              if len(contact_world) else all_world_verts, axis=0)
    lo, hi = all_pts.min(0), all_pts.max(0)
    c = (lo + hi) / 2
    span = max(hi - lo) / 2 + 0.01

    for i, (title, (elev, azim)) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        for vw, f, col, alpha in poly_data:
            tris = vw[f]
            pc = Poly3DCollection(
                tris, facecolor=col, edgecolor="none", alpha=alpha,
                linewidth=0)
            ax.add_collection3d(pc)
        # Contact points
        if len(contact_world) > 0:
            ax.scatter(contact_world[:, 0], contact_world[:, 1], contact_world[:, 2],
                       c="#00ff00", s=120, edgecolor="#003300", linewidth=1.5,
                       depthshade=False, zorder=20, label="contact point")
            for j, link in enumerate(contact_link):
                ax.text(contact_world[j, 0], contact_world[j, 1],
                        contact_world[j, 2] + 0.005,
                        link.replace("rl_dg_", ""), fontsize=7,
                        color="darkgreen", zorder=21)
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(c[2] - span, c[2] + span)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=11)

    legend_text = (
        f"{args.title}\n"
        f"RED = rl_dg_*_tip mesh (PROPOSED rubber region)   "
        f"BLUE-GRAY = rl_dg_*_4 distal housing\n"
        f"LIGHT GRAY = other phalanges/palm   "
        f"GREEN dots = contact_point_indices world positions\n"
        f"contact links: {sorted(set(contact_link))}"
    )
    fig.suptitle(legend_text, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
