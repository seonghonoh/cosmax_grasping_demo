"""Diagnose whether each contact candidate sits ON the link's collision
box surface, INSIDE it (mesh-shrunk inside the box AABB), or OUTSIDE it.

If candidates are INSIDE the box, the synth's optimisation is self-
inconsistent: it pushes the finger to bring the candidate point onto the
cube surface, but the surrounding box AABB protrudes outward → the
finger box penetrates the cube. This would explain the 70% high_pen
result regardless of energy weights.

Reads:
  assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf
  assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json
Optional Allegro comparison:
  third_party/SeqMultiGrasp/robot_models/urdf/allegro_hand_description/...urdf
  third_party/SeqMultiGrasp/robot_models/meta/allegro/contact_candidates.json

Output:
  outputs/synth_b0/candidate_box_coherence.txt
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


PROJ = Path(__file__).resolve().parents[2]
SMG = PROJ / "third_party/SeqMultiGrasp"


def parse_xyz(s): return [float(v) for v in s.split()]


def read_box_links(urdf_path: Path) -> dict[str, dict]:
    """Return dict link_name -> {kind: 'box'|'sphere', ...params}."""
    tree = ET.parse(urdf_path)
    out = {}
    for link in tree.getroot().findall("link"):
        name = link.get("name")
        coll = link.find("collision")
        if coll is None: continue
        orig = coll.find("origin")
        xyz = parse_xyz(orig.get("xyz", "0 0 0")) if orig is not None else [0, 0, 0]
        box = coll.find("geometry/box")
        sph = coll.find("geometry/sphere")
        if box is not None:
            size = parse_xyz(box.get("size"))
            out[name] = {"kind": "box", "size": size, "origin": xyz}
        elif sph is not None:
            r = float(sph.get("radius"))
            out[name] = {"kind": "sphere", "radius": r, "origin": xyz}
    return out


def point_box_relation(pt, box):
    """Return (signed_dist_to_surface_mm, status_str).
    Negative = inside, positive = outside, ~0 = on surface."""
    p = np.asarray(pt)
    if box["kind"] == "sphere":
        c = np.asarray(box["origin"])
        r = box["radius"]
        d = float(np.linalg.norm(p - c)) - r
        return d * 1000, ("INSIDE" if d < 0 else "OUTSIDE")
    cx, cy, cz = box["origin"]
    sx, sy, sz = box["size"]
    lo = np.array([cx - sx/2, cy - sy/2, cz - sz/2])
    hi = np.array([cx + sx/2, cy + sy/2, cz + sz/2])
    if np.all(p >= lo) and np.all(p <= hi):
        inner = np.minimum(p - lo, hi - p).min()
        return -inner * 1000, "INSIDE"
    else:
        clamped = np.clip(p, lo, hi)
        return float(np.linalg.norm(p - clamped) * 1000), "OUTSIDE"


def analyse(urdf_path: Path, cands_path: Path, label: str) -> str:
    lines = []
    lines.append(f"=== {label} ===")
    lines.append(f"  URDF: {urdf_path.name}")
    lines.append(f"  Cands: {cands_path.name}")
    lines.append("")
    boxes = read_box_links(urdf_path)
    cands = json.loads(cands_path.read_text())

    overall = []
    per_link_summary = []
    for link, pts in cands.items():
        if not pts: continue
        if link not in boxes:
            lines.append(f"  {link:<14}  ★ NO COLLISION BOX (skipped)")
            continue
        box = boxes[link]
        dists = []
        statuses = []
        for pt in pts:
            d, s = point_box_relation(pt, box)
            dists.append(d)
            statuses.append(s)
            overall.append(d)
        d_arr = np.array(dists)
        n_inside = sum(1 for s in statuses if s == "INSIDE")
        n_outside = sum(1 for s in statuses if s == "OUTSIDE")
        per_link_summary.append(
            (link, len(pts), n_inside, n_outside,
             float(d_arr.mean()), float(d_arr.min()), float(d_arr.max()))
        )

    lines.append(f"  {'link':<14} {'n_pts':>5} {'in':>3} {'out':>3} "
                 f"{'mean(mm)':>9} {'min(mm)':>9} {'max(mm)':>9}")
    lines.append("  " + "-" * 70)
    for link, n, ni, no, dm, dmin, dmax in per_link_summary:
        lines.append(f"  {link:<14} {n:>5} {ni:>3} {no:>3} "
                     f"{dm:>9.3f} {dmin:>9.3f} {dmax:>9.3f}")
    lines.append("")
    overall = np.array(overall)
    lines.append(f"  Overall: {len(overall)} candidates")
    lines.append(f"    distance-to-box-surface (mm, signed: <0 inside, >0 outside)")
    lines.append(f"    mean = {overall.mean():.3f}  min = {overall.min():.3f}  "
                 f"max = {overall.max():.3f}")
    n_inside = int((overall < -0.05).sum())  # >0.05mm inside
    n_on = int((np.abs(overall) <= 0.05).sum())
    n_outside = int((overall > 0.05).sum())
    lines.append(f"    n_inside (>0.05mm in)  = {n_inside}")
    lines.append(f"    n_on_surface (±0.05mm) = {n_on}")
    lines.append(f"    n_outside (>0.05mm out)= {n_outside}")
    if overall.min() < -1.0:
        lines.append(f"  ★ WARNING: some candidates are >1mm INSIDE the box.")
        lines.append(f"    Synth pushes mesh point to touch cube → box AABB "
                     f"extends >1mm beyond → high_pen guaranteed.")
    lines.append("")
    return "\n".join(lines)


def main():
    out_lines = []
    out_lines.append(analyse(
        PROJ / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf",
        PROJ / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json",
        "DG-5F-M (ours)",
    ))
    # Allegro reference
    allegro_urdf = (SMG / "robot_models/urdf/allegro_hand_description"
                    / "allegro_hand_description_right.urdf")
    allegro_cands = SMG / "robot_models/meta/allegro/contact_candidates.json"
    if allegro_urdf.exists() and allegro_cands.exists():
        out_lines.append(analyse(allegro_urdf, allegro_cands, "Allegro (reference)"))
    else:
        out_lines.append(f"\n[Allegro URDF not found at {allegro_urdf}]")

    txt = "\n".join(out_lines)
    out_path = PROJ / "outputs/synth_b0/candidate_box_coherence.txt"
    out_path.write_text(txt)
    print(txt)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
