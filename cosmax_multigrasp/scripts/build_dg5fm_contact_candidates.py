"""Build DG-5F-M contact_candidates.json for SeqMultiGrasp.

Mirrors Allegro's per-link contact-point pattern, scaled to each
DG-5F-M link's box AABB (read from assets/dg5f_right_primitive.urdf).

Per-link layout (link-local frame, +X = palm-facing surface):
  knuckle / wrist            : 0 points (not a contact link)
  proximal (X_2, X_2 for thumb is MCP):   8 = 2 (y) × 4 (z)
  intermediate (X_3)         : 6 = 2 (y) × 3 (z)
  distal (X_4)               : 5 = same as Allegro's distal pattern
  fingertip (X_tip)          : 15 = 3 z-layers × radial (rounded tip)
  palm (base_link)           : 12 = 4 (y) × 3 (z) (top of palm) + 4 (cup)

Output: assets/dg5fm_contact_candidates.json (commit).
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URDF_IN = PROJECT_ROOT / "assets/dg5f_right_primitive.urdf"
OUT = PROJECT_ROOT / "assets/dg5fm_contact_candidates.json"

# DG-5F-M link role classification (using URDF rename: rl_dg_palm -> base_link,
# rl_dg_1_1 -> link_13.0).
# Allegro contact-point counts:
#   palm (base_link)                12
#   proximal phalanx                 8
#   intermediate phalanx             6
#   distal phalanx                   5
#   fingertip                       15
#   knuckle / wrist (rest)           0
ROLE = {
    # palm
    "base_link":   "palm",
    # mount + base + thumb knuckle (link_13.0): not contact links
    "rl_dg_mount": "empty",
    "rl_dg_base":  "empty",
    "link_13.0":   "empty",  # renamed from rl_dg_1_1 (thumb knuckle)
    # thumb (finger 1) chain
    "rl_dg_1_2":   "proximal",
    "rl_dg_1_3":   "intermediate",
    "rl_dg_1_4":   "distal",
    "rl_dg_1_tip": "tip",
    # fingers 2..5 (index, middle, ring, pinky)
    **{f"rl_dg_{f}_1": "empty" for f in (2, 3, 4, 5)},  # knuckles
    **{f"rl_dg_{f}_2": "proximal"     for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_3": "intermediate" for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_4": "distal"       for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_tip": "tip"        for f in (2, 3, 4, 5)},
}


def parse_xyz(s: str) -> list[float]:
    return [float(v) for v in s.split()]


def read_box_links(urdf_path: Path) -> dict[str, dict]:
    """Parse the primitive URDF and return per-link box geometry."""
    tree = ET.parse(urdf_path)
    result = {}
    for link in tree.getroot().findall("link"):
        name = link.get("name")
        coll = link.find("collision")
        if coll is None:
            continue
        box = coll.find("geometry/box")
        if box is None:
            continue
        size = parse_xyz(box.get("size"))
        orig = coll.find("origin")
        xyz = parse_xyz(orig.get("xyz", "0 0 0")) if orig is not None else [0, 0, 0]
        result[name] = {"size": size, "origin": xyz}
    return result


def linspace(a: float, b: float, n: int) -> list[float]:
    if n == 1:
        return [(a + b) / 2]
    step = (b - a) / (n - 1)
    return [a + step * i for i in range(n)]


def sample_phalanx(box: dict, n_z: int) -> list[list[float]]:
    """2-y × n_z grid on the +X face, scaled to Allegro's ratios:
      y = ±box.y / 6   (= ±half-y × 1/3)
      z = box-center ± box.z × 0.3
    """
    ex, ey, ez = box["size"]
    cx, cy, cz = box["origin"]
    x = cx + ex / 2
    y_lo = cy - ey / 6
    y_hi = cy + ey / 6
    zs = linspace(cz - ez * 0.3, cz + ez * 0.3, n_z)
    pts = []
    for y in (y_lo, y_hi):
        for z in zs:
            pts.append([x, y, z])
    return pts


def sample_distal(box: dict) -> list[list[float]]:
    """Distal phalanx, 5 points. Allegro pattern: 1 (y=0) row × 5 (z) plus a
    couple of off-axis. Simplified: 5 z-values along the link, y=0."""
    ex, ey, ez = box["size"]
    cx, cy, cz = box["origin"]
    x = cx + ex / 2
    zs = linspace(cz - ez * 0.3, cz + ez * 0.3, 5)
    return [[x, cy, z] for z in zs]


def sample_tip(box: dict) -> list[list[float]]:
    """Rounded fingertip, 15 points = 3 z-layers × (6, 5, 4) radial,
    matching Allegro's tip layout (`link_*.0_tip`)."""
    ex, ey, ez = box["size"]
    cx, cy, cz = box["origin"]
    # tip's +X face = cx + ex/2 is the *near* edge; the tip surface is
    # actually distal of the link origin and curls inward in -Z. We anchor
    # at the +X face and place layers at z = cz ± ez * fraction.
    layers = [
        (cz - ez * 0.30, 6, ey * 0.5),  # near-base ring, larger radius
        (cz, 5, ey * 0.4),
        (cz + ez * 0.30, 4, ey * 0.2),  # near-tip ring, smaller radius
    ]
    pts = []
    for z, n_phi, r in layers:
        for k in range(n_phi):
            phi = math.pi * (k + 0.5) / n_phi - math.pi / 2  # span [-pi/2, +pi/2]
            y = r * math.sin(phi)
            x = cx + ex / 2 - r * (1 - math.cos(phi)) * 0.3
            pts.append([x, y, z])
    return pts


def sample_palm(box: dict) -> list[list[float]]:
    """Palm, 12 points. Allegro pattern is a 4×3-ish grid on the +X face,
    with the wrist-side rows narrower in y."""
    ex, ey, ez = box["size"]
    cx, cy, cz = box["origin"]
    x = cx + ex / 2
    # Allegro uses z values at [-0.015, -0.035, -0.055, -0.075] relative to
    # palm-link origin. Translate to our box: 4 z rows, evenly spread along
    # the palm length.
    zs = linspace(cz - ez * 0.4, cz + ez * 0.4, 4)
    ys_wide = [cy - ey / 3, cy - ey / 9, cy + ey / 9, cy + ey / 3]
    ys_narrow = [cy - ey / 3, cy - ey / 12]  # cup-narrowing toward wrist
    pts = []
    for i, z in enumerate(zs):
        ys = ys_wide if i < 2 else ys_narrow
        for y in ys:
            pts.append([x, y, z])
    return pts  # 2 × 4 + 2 × 2 = 12


def main() -> None:
    boxes = read_box_links(URDF_IN)
    candidates: dict[str, list] = {}
    for name, box in boxes.items():
        role = ROLE.get(name, "empty")
        if role == "empty":
            candidates[name] = []
        elif role == "palm":
            candidates[name] = sample_palm(box)
        elif role == "proximal":
            candidates[name] = sample_phalanx(box, n_z=4)
        elif role == "intermediate":
            candidates[name] = sample_phalanx(box, n_z=3)
        elif role == "distal":
            candidates[name] = sample_distal(box)
        elif role == "tip":
            candidates[name] = sample_tip(box)
        else:
            raise ValueError(role)

    OUT.write_text(json.dumps(candidates, indent=2))
    total = sum(len(v) for v in candidates.values())
    print(f"  {'link':<14} {'role':<13} {'n_pts':>5}")
    print("  " + "-" * 38)
    for name in candidates:
        print(f"  {name:<14} {ROLE.get(name, 'empty'):<13} {len(candidates[name]):>5}")
    print()
    print(f"  Wrote {OUT.relative_to(PROJECT_ROOT)}  (total {total} pts, {len(candidates)} links)")


if __name__ == "__main__":
    main()
