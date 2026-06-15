"""Rank synth entries by thumb-vs-fingers opposition strength.

For each multi-finger entry:
  - thumb pulp world position
  - mean of contacting non-thumb finger pulps
  - opposition_dot = -(thumb_dir · fingers_dir) / (norms), where dir = pulp - cube_center
  - +1 means thumb and fingers are antipodal across the cube (cage blocks
    escape in the perpendicular direction); -1 means same side.

Also compute escape direction: the unit vector orthogonal to (thumb - fingers)
that has fewest contacts nearby. For top-down grasps, escape = +Z (cube can
squirt upward) if no contacts above cube center.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot
from urdf_parser_py.urdf import URDF


PROJ = Path(__file__).resolve().parents[2]
URDF_PATH = PROJ / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"

TIP_OFFSETS = {
    "rl_dg_1_4": (0.0, 0.0363, 0.0),
    "rl_dg_2_4": (0.0, 0.0, 0.0255),
    "rl_dg_3_4": (0.0, 0.0, 0.0255),
    "rl_dg_4_4": (0.0, 0.0, 0.0255),
    "rl_dg_5_4": (0.0, 0.0, 0.0363),
}
PULP_OFFSETS = {
    "rl_dg_1_4": (0.0,    0.0088, 0.0096),
    "rl_dg_2_4": (0.0096, 0.0,    0.0088),
    "rl_dg_3_4": (0.0096, 0.0,    0.0088),
    "rl_dg_4_4": (0.0096, 0.0,    0.0088),
    "rl_dg_5_4": (0.0096, 0.0,    0.0088),
}
DISTAL = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
LABELS = ["thumb", "index", "middle", "ring", "pinky"]


def origin_to_T(origin):
    T = np.eye(4)
    if origin is None: return T
    xyz = getattr(origin, "xyz", None) or [0, 0, 0]
    rpy = getattr(origin, "rpy", None) or [0, 0, 0]
    T[:3, :3] = ScipyRot.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def aa_T(axis, angle):
    T = np.eye(4)
    T[:3, :3] = ScipyRot.from_rotvec(np.array(axis) * angle).as_matrix()
    return T


def build_fk_with_root(robot, joint_vals, T_root):
    parent_of = {j.child: (j.parent, j) for j in robot.joints}
    children_set = {j.child for j in robot.joints}
    root = next(l.name for l in robot.links if l.name not in children_set)
    T_world = {root: T_root}
    def compute(name):
        if name in T_world: return T_world[name]
        pn, j = parent_of[name]
        T_p = compute(pn)
        T_o = origin_to_T(j.origin)
        if j.type in ("revolute", "continuous"):
            T_j = aa_T(j.axis, joint_vals.get(j.name, 0.0))
        else:
            T_j = np.eye(4)
        T_world[name] = T_p @ T_o @ T_j
        return T_world[name]
    for l in robot.links: compute(l.name)
    return T_world


def root_T(q):
    rx, ry, rz = q["WRJRx"], q["WRJRy"], q["WRJRz"]
    tx, ty, tz = q["WRJTx"], q["WRJTy"], q["WRJTz"]
    T = np.eye(4)
    T[:3, :3] = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_matrix()
    T[:3, 3] = [tx, ty, tz]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--cube_size", type=float, default=0.06)
    ap.add_argument("--gap_thresh_mm", type=float, default=15.0)
    args = ap.parse_args()

    robot = URDF.from_xml_file(str(URDF_PATH))
    data = np.load(args.npy, allow_pickle=True)
    cube_half = args.cube_size / 2

    rows = []
    for i, entry in enumerate(data):
        q = entry["qpos"]
        joint_vals = {jn: float(q.get(jn, 0.0))
                      for jn in [f"rj_dg_{f}_{j}" for f in range(1, 6) for j in range(1, 5)]}
        T_world = build_fk_with_root(robot, joint_vals, root_T(q))
        pulps = []
        gaps = []
        for body in DISTAL:
            T = T_world[body]
            R, p = T[:3, :3], T[:3, 3]
            tip_w = p + R @ np.array(TIP_OFFSETS[body])
            pulp_w = tip_w + R @ np.array(PULP_OFFSETS[body])
            pulps.append(pulp_w)
            clamped = np.clip(pulp_w, -cube_half, cube_half)
            gap_mm = float(np.linalg.norm(clamped - pulp_w) * 1000)
            inside = bool(np.all(pulp_w > -cube_half) and np.all(pulp_w < cube_half))
            gaps.append(0.0 if inside else gap_mm)
        pulps = np.array(pulps)  # (5, 3)
        contact = [g < args.gap_thresh_mm for g in gaps]
        if not contact[0]:
            continue  # need thumb in contact
        non_thumb_contact = [j for j in range(1, 5) if contact[j]]
        if len(non_thumb_contact) < 2:
            continue  # need at least 2 fingers besides thumb
        thumb_dir = pulps[0]  # cube center at origin
        fingers_mean = pulps[non_thumb_contact].mean(axis=0)
        # opposition_dot = -(thumb_dir . fingers_mean_dir) / (norms)
        td_n = thumb_dir / (np.linalg.norm(thumb_dir) + 1e-9)
        fm_n = fingers_mean / (np.linalg.norm(fingers_mean) + 1e-9)
        opp = -float(np.dot(td_n, fm_n))
        # Z spread: thumb_z - fingers_mean_z (positive = thumb above)
        z_split = float(thumb_dir[2] - fingers_mean[2])
        # Escape: which axis has smallest |pulp.coord|? For top-down with
        # thumb&fingers in xy plane, escape = z.
        pulp_in_contact = pulps[contact]
        coord_var = pulp_in_contact.var(axis=0)
        # smallest variance axis = direction with little contact spread,
        # which is the opposition direction
        opposition_axis = int(np.argmin(coord_var))
        # the perpendicular plane to opposition = escape candidate
        escape_axes = [a for a in range(3) if a != opposition_axis]
        # contact extent along escape axes
        escape_extents = [pulp_in_contact[:, a].ptp() for a in escape_axes]
        rows.append({
            "idx": i,
            "n_contact": sum(contact),
            "fingers": "+".join(LABELS[j] for j in range(5) if contact[j]),
            "opp_dot": opp,
            "z_split_mm": z_split * 1000,
            "thumb_xyz_mm": (thumb_dir * 1000).round(1).tolist(),
            "fingers_mean_xyz_mm": (fingers_mean * 1000).round(1).tolist(),
            "E_dis_mm": float(entry["E_dis"]) * 1000,
            "E_pen_mm": float(entry["E_pen"]) * 1000,
            "E_fc": float(entry["E_fc"]),
            "energy": float(entry["energy"]),
        })

    rows.sort(key=lambda r: -r["opp_dot"])
    print(f"\n{Path(args.npy).name}  multi-finger entries with thumb (gap<{args.gap_thresh_mm}mm):")
    print(f"  total: {len(rows)}")
    print(f"\n  {'idx':>4} {'fingers':<26} {'opp_dot':>8} {'thumb (mm)':<24} {'fingers_mean (mm)':<24} "
          f"{'E_fc':>7} {'E_dis':>6} {'E_pen':>6}")
    print("  " + "-" * 130)
    for r in rows[:20]:
        print(f"  {r['idx']:>4} {r['fingers']:<26} {r['opp_dot']:>+.3f} "
              f"{str(r['thumb_xyz_mm']):<24} "
              f"{str(r['fingers_mean_xyz_mm']):<24} "
              f"{r['E_fc']:>7.3f} {r['E_dis_mm']:>5.1f}mm {r['E_pen_mm']:>5.1f}mm")


if __name__ == "__main__":
    main()
