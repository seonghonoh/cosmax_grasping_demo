"""Compute static yaw torque Σ (r_i × f_i)_z for c5 grasps.

For each contact i:
  - r_i = contact point world position (cube center at origin → r_i = p_i)
  - n_i = outward normal at cube surface — nearest cube face normal,
          inferred from the axis where |p_i| is largest (assumes contact
          near cube surface; cube half-extent = 3 cm)
  - f_i = unit force toward cube center = -n_i (each contact contributes
          equal unit force; force magnitude not estimated here, so the
          torque is in "per-unit-force" units)
  - yaw torque = (r_i × f_i)_z = -(r_i × n_i)_z

Net yaw torque T_z = Σ τ_yaw,i. Static "ideal" force closure has T_z = 0.
|T_z| > 0 means even if all forces are equal magnitude, there is a residual
yaw moment that should spin the cube about Z.

Reports per-entry T_z and saves to JSON for downstream lift-correlation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import transforms3d
from urdf_parser_py.urdf import URDF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "grasp_gen/diagnostic"))
from visualize_candidates import origin_to_T, axis_angle_to_T  # noqa


URDF_PATH = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
CAND_JSON = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
CUBE_HALF = 0.03  # 6 cm cube half-extent


def root_T(q: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = transforms3d.euler.euler2mat(
        q["WRJRx"], q["WRJRy"], q["WRJRz"], axes="sxyz")
    T[:3, 3] = [q["WRJTx"], q["WRJTy"], q["WRJTz"]]
    return T


def fk(robot, qpos: dict, T_root: np.ndarray) -> dict:
    parent_of = {j.child: (j.parent, j) for j in robot.joints}
    children_set = {j.child for j in robot.joints}
    root_link = next(l.name for l in robot.links if l.name not in children_set)
    T_world: dict = {root_link: T_root}

    def compute(name: str) -> np.ndarray:
        if name in T_world:
            return T_world[name]
        pname, j = parent_of[name]
        T_p = compute(pname)
        T_o = origin_to_T(j.origin)
        if j.type in ("revolute", "continuous"):
            T_j = axis_angle_to_T(j.axis, qpos.get(j.name, 0.0))
        else:
            T_j = np.eye(4)
        T_world[name] = T_p @ T_o @ T_j
        return T_world[name]

    for link in robot.links:
        compute(link.name)
    return T_world


def outward_normal(p: np.ndarray) -> np.ndarray:
    """Nearest cube face normal for a point near the cube surface.
    Axis with max |component| picks the face; sign of that component picks ±."""
    ax = int(np.argmax(np.abs(p)))
    n = np.zeros(3)
    n[ax] = np.sign(p[ax]) if p[ax] != 0 else 1.0
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--cube_z_offset_auto", action="store_true",
                    help="auto-detect cube center Z from synth: if WRJTz > 0.10 "
                         "use cube_z = 0.030 (levitated entries), else 0.0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    robot = URDF.from_xml_file(str(URDF_PATH))
    cands = json.load(open(CAND_JSON))
    idx_to_link: list[str] = []
    idx_to_local: list[list[float]] = []
    for link, pts in cands.items():
        idx_to_link.extend([link] * len(pts))
        idx_to_local.extend(pts)

    data = np.load(args.npy, allow_pickle=True)
    rows = []
    for i, e in enumerate(data):
        q = e["qpos"]
        cpi = list(e["contact_point_indices"])
        T_root = root_T(q)
        joints = {jn: q.get(jn, 0.0) for jn in q
                  if jn.startswith("rj_dg_")}
        T_world = fk(robot, joints, T_root)

        # Adjust cube center: if levitated, cube center at z=0.030, else 0.0
        if args.cube_z_offset_auto:
            cube_z = 0.030 if q["WRJTz"] > 0.10 else 0.0
        else:
            cube_z = 0.0
        cube_center = np.array([0.0, 0.0, cube_z])

        # Compute per-contact contributions
        T_z = 0.0
        contact_records = []
        for ci in cpi:
            link = idx_to_link[int(ci)]
            local = np.array(idx_to_local[int(ci)])
            T = T_world.get(link)
            if T is None:
                continue
            p_world = T[:3, :3] @ local + T[:3, 3]
            r = p_world - cube_center
            n_out = outward_normal(r)
            f = -n_out                          # toward cube center
            tau = np.cross(r, f)
            T_z += float(tau[2])
            contact_records.append({
                "link": link,
                "r": r.tolist(),
                "n_out": n_out.tolist(),
                "tau_z": float(tau[2]),
            })

        rows.append({
            "idx": i,
            "E_fc": float(e.get("E_fc", 0.0)),
            "energy": float(e.get("energy", 0.0)),
            "T_z": T_z,
            "T_z_abs": abs(T_z),
            "n_contacts_resolved": len(contact_records),
            "contacts": contact_records,
        })

    rows_sorted = sorted(rows, key=lambda r: r["T_z_abs"])
    print(f"{'rank':>4} {'idx':>4} {'T_z':>10} {'|T_z|':>9} "
          f"{'E_fc':>8} {'energy':>8}  contacts (link)")
    for k, r in enumerate(rows_sorted[:8]):
        print(f"  {k:<4} {r['idx']:>4} {r['T_z']:>+9.4f} {r['T_z_abs']:>9.4f} "
              f"{r['E_fc']:>8.4f} {r['energy']:>8.2f}  "
              + ", ".join(c["link"] for c in r["contacts"]))
    print(" ...")
    for k, r in enumerate(rows_sorted[-5:]):
        idx_global = len(rows) - 5 + k
        print(f"  {idx_global:<4} {r['idx']:>4} {r['T_z']:>+9.4f} {r['T_z_abs']:>9.4f} "
              f"{r['E_fc']:>8.4f} {r['energy']:>8.2f}  "
              + ", ".join(c["link"] for c in r["contacts"]))

    Tz = np.array([r["T_z"] for r in rows])
    print(f"\nT_z distribution: mean={Tz.mean():+.4f} std={Tz.std():.4f} "
          f"|T_z|.mean={np.abs(Tz).mean():.4f} max|T_z|={np.abs(Tz).max():.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "contacts"}
                   for r in rows], f, indent=2)
    print(f"\nsaved → {args.out}")


if __name__ == "__main__":
    main()
