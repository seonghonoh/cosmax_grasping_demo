"""Batch quality audit: classify every entry in a synth .npy by pose
quality categories. Pure numpy/urdf_parser_py FK — no IsaacLab spawn,
so all 128 entries process in <30s.

Categories (priority order, first-match wins):
  abnormal   — thumb INSIDE cube AABB while other fingers all > 50mm away
  high_pen   — E_pen > 0.010 (= 10mm penetration depth)
  multi3+    — thumb + 2+ other fingers in contact (gap < 15mm), penetration < 5mm
  pinch2     — thumb + 1 finger in contact, penetration < 5mm
  degenerate — only thumb in contact (or one finger, no thumb)
  other      — anything else

Output:
  outputs/synth_b0/pose_audit_<tag>.csv     — per-entry rows
  outputs/synth_b0/pose_audit_<tag>.txt     — category histogram + recommended entries
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot
from urdf_parser_py.urdf import URDF


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"

# Tip offsets in distal-link frame (from URDF rj_dg_*_tip joint origin)
TIP_OFFSETS = {
    "rl_dg_1_4": (0.0, 0.0363, 0.0),
    "rl_dg_2_4": (0.0, 0.0, 0.0255),
    "rl_dg_3_4": (0.0, 0.0, 0.0255),
    "rl_dg_4_4": (0.0, 0.0, 0.0255),
    "rl_dg_5_4": (0.0, 0.0, 0.0363),
}
# Pulp offset in tip-link frame (matches inspect_pose.py)
PULP_OFFSETS = {
    "rl_dg_1_4": (0.0,    0.0088, 0.0096),
    "rl_dg_2_4": (0.0096, 0.0,    0.0088),
    "rl_dg_3_4": (0.0096, 0.0,    0.0088),
    "rl_dg_4_4": (0.0096, 0.0,    0.0088),
    "rl_dg_5_4": (0.0096, 0.0,    0.0088),
}
FINGER_LABELS = ["thumb", "index", "middle", "ring", "pinky"]
DISTAL_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]

CUBE_HALF = 0.021  # 4.2cm cube → ±21mm AABB

CONTACT_GAP_MM = 15.0
HIGH_PEN_M = 0.010


def origin_to_T(origin) -> np.ndarray:
    T = np.eye(4)
    if origin is None: return T
    xyz = getattr(origin, "xyz", None) or [0, 0, 0]
    rpy = getattr(origin, "rpy", None) or [0, 0, 0]
    Rm = ScipyRot.from_euler("xyz", rpy).as_matrix()
    T[:3, :3] = Rm
    T[:3, 3] = xyz
    return T


def axis_angle_to_T(axis, angle) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = ScipyRot.from_rotvec(np.array(axis) * angle).as_matrix()
    return T


def build_fk_with_root(robot, joint_vals: dict, T_root: np.ndarray):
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
            T_j = axis_angle_to_T(j.axis, joint_vals.get(j.name, 0.0))
        else:
            T_j = np.eye(4)
        T = T_p @ T_o @ T_j
        T_world[name] = T
        return T
    for l in robot.links:
        compute(l.name)
    return T_world


def root_T(q):
    rx, ry, rz = q["WRJRx"], q["WRJRy"], q["WRJRz"]
    tx, ty, tz = q["WRJTx"], q["WRJTy"], q["WRJTz"]
    T = np.eye(4)
    T[:3, :3] = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_matrix()
    T[:3, 3] = [tx, ty, tz]
    return T


def link_for_global_idx(g: int) -> int:
    if g < 12: return -1   # palm/base (no finger)
    if g < 46: return 0    # F1 thumb
    if g < 80: return 1    # F2 index
    if g < 114: return 2   # F3 middle
    if g < 148: return 3   # F4 ring
    return 4               # F5 pinky


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--tag", required=True, help="output suffix (e.g. v3)")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / "outputs/synth_b0"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"pose_audit_{args.tag}.csv"
    txt_path = out_dir / f"pose_audit_{args.tag}.txt"

    robot = URDF.from_xml_file(str(URDF_PATH))
    data = np.load(args.npy, allow_pickle=True)
    print(f"Auditing {len(data)} entries from {Path(args.npy).name}")

    rows = []
    cat_counter = defaultdict(list)
    for i, entry in enumerate(data):
        q = entry["qpos"]
        joint_vals = {jn: float(q.get(jn, 0.0))
                      for jn in [f"rj_dg_{f}_{j}" for f in range(1, 6) for j in range(1, 5)]}
        T_world = build_fk_with_root(robot, joint_vals, root_T(q))

        # Per-finger pulp world position + gap to cube AABB
        gaps = []
        inside_flags = []
        for body_name in DISTAL_BODIES:
            T = T_world[body_name]
            R = T[:3, :3]
            origin_w = T[:3, 3]
            tip_off = np.array(TIP_OFFSETS[body_name])
            tip_w = origin_w + R @ tip_off
            # tip-link frame coincides with distal frame (rj_*_tip is rpy=0)
            pulp_off = np.array(PULP_OFFSETS[body_name])
            pulp_w = tip_w + R @ pulp_off
            clamped = np.clip(pulp_w, -CUBE_HALF, CUBE_HALF)
            gap_mm = float(np.linalg.norm(clamped - pulp_w) * 1000)
            inside = bool(np.all(pulp_w > -CUBE_HALF) and np.all(pulp_w < CUBE_HALF))
            gaps.append(gap_mm)
            inside_flags.append(inside)

        contact_mask = [g < CONTACT_GAP_MM or ins for g, ins in zip(gaps, inside_flags)]
        n_contact_fingers = sum(contact_mask)
        thumb_contact = contact_mask[0]
        non_thumb_far = all(g > 50.0 for g in gaps[1:])

        # Distinct fingers represented in contact_point_indices
        cps = entry["contact_point_indices"]
        cp_links = [link_for_global_idx(int(c)) for c in cps]
        # Count distinct finger ids (ignore palm = -1)
        cp_distinct = len(set([l for l in cp_links if l >= 0]))

        # Categorise
        E_pen = float(entry["E_pen"])
        E_dis = float(entry["E_dis"])
        E_fc  = float(entry["E_fc"])

        # Priority: abnormal → high_pen → multi3+ → pinch2 → degenerate → other
        if inside_flags[0] and non_thumb_far:
            cat = "abnormal"
        elif E_pen > HIGH_PEN_M:
            cat = "high_pen"
        elif thumb_contact and n_contact_fingers >= 3:
            cat = "multi3+"
        elif thumb_contact and n_contact_fingers == 2:
            cat = "pinch2"
        elif n_contact_fingers <= 1:
            cat = "degenerate"
        else:
            cat = "other"

        cat_counter[cat].append(i)
        rows.append({
            "idx": i,
            "category": cat,
            "n_contact_fingers": n_contact_fingers,
            "thumb_inside": inside_flags[0],
            "contacts": "+".join(FINGER_LABELS[k] for k, m in enumerate(contact_mask) if m) or "-",
            "thumb_gap_mm": f"{gaps[0]:.1f}",
            "index_gap_mm": f"{gaps[1]:.1f}",
            "middle_gap_mm": f"{gaps[2]:.1f}",
            "ring_gap_mm": f"{gaps[3]:.1f}",
            "pinky_gap_mm": f"{gaps[4]:.1f}",
            "cp_distinct_fingers": cp_distinct,
            "E_dis_mm": f"{E_dis * 1000:.2f}",
            "E_pen_mm": f"{E_pen * 1000:.2f}",
            "E_fc": f"{E_fc:.3f}",
            "energy": f"{entry['energy']:.3f}",
        })

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV: {csv_path}")

    # Histogram + representative entries
    lines = []
    total = len(rows)
    lines.append(f"=== Pose audit: {Path(args.npy).name}  ({total} entries) ===")
    lines.append("")
    lines.append("Category histogram:")
    order = ["multi3+", "pinch2", "degenerate", "abnormal", "high_pen", "other"]
    for c in order:
        n = len(cat_counter.get(c, []))
        pct = 100 * n / total
        lines.append(f"  {c:<12} {n:>4} ({pct:>5.1f}%)")
    lines.append("")
    # Best entries per category by energy
    for c in order:
        ids = cat_counter.get(c, [])
        if not ids: continue
        sorted_ids = sorted(ids, key=lambda i: float(rows[i]["energy"]))
        lines.append(f"--- {c} (top 5 by energy) ---")
        for i in sorted_ids[:5]:
            r = rows[i]
            lines.append(
                f"  idx={r['idx']:>3}  fingers={r['contacts']:<26}  "
                f"E_dis={r['E_dis_mm']:>6}mm  E_pen={r['E_pen_mm']:>6}mm  "
                f"E_fc={r['E_fc']:>6}  thumb={r['thumb_gap_mm']}mm")
        lines.append("")

    out_txt = "\n".join(lines)
    print()
    print(out_txt)
    txt_path.write_text(out_txt)
    print(f"TXT: {txt_path}")


if __name__ == "__main__":
    main()
