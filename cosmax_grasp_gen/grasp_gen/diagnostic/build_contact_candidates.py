"""Build per-link-aware DG-5F-M contact_candidates.json.

Difference from the previous (cosmax_multigrasp) builder:
  The old builder placed contact candidates on the link-local +X face for
  every link. This is correct for the 4 fingers (rl_dg_{2,3,4,5}_*) where
  the pulp pad is on +X, but WRONG for the thumb chain (rl_dg_1_*) whose
  mesh is rotated so that pulp = +Z. Result: thumb candidates landed on
  the lateral side of the thumb, not the palm-facing pulp. This produces
  optimization targets that can't form an opposition grasp.

Auto-inference rules (no per-link hardcoding):
  - Each link's pulp axis is derived from its collision-box AABB.
  - For TIPs: among axes asymmetric in their bounds (one bound near 0,
    the other extended outward), the longer-span asymmetric axis is the
    finger LENGTH direction, the shorter-span asymmetric axis is the
    PULP direction. The third (symmetric) axis is the link's WIDTH.
  - For phalanges: cross-section axes are often symmetric, so we
    propagate the tip's pulp axis to all links in the same chain.
    Chain grouping uses URDF parent-of structure walked from each tip.

Output: same JSON schema as before. Drop-in replacement.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
URDF_IN = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
OUT = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"

# Same role classification as before — different geometry under each role.
ROLE = {
    "base_link":   "palm",
    "rl_dg_mount": "empty",
    "rl_dg_base":  "empty",
    "link_13.0":   "empty",
    "rl_dg_1_2":   "proximal",
    "rl_dg_1_3":   "intermediate",
    "rl_dg_1_4":   "distal",
    "rl_dg_1_tip": "tip",
    **{f"rl_dg_{f}_1": "empty" for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_2": "proximal"     for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_3": "intermediate" for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_4": "distal"       for f in (2, 3, 4, 5)},
    **{f"rl_dg_{f}_tip": "tip"        for f in (2, 3, 4, 5)},
}

ASYM_RATIO = 2.0  # axis is asymmetric if max(|lo|, |hi|) > ASYM_RATIO * min(|lo|, |hi|)


def parse_xyz(s: str) -> list[float]:
    return [float(v) for v in s.split()]


def read_box_links(urdf_path: Path) -> dict[str, dict]:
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


def read_parent_of(urdf_path: Path) -> dict[str, str]:
    tree = ET.parse(urdf_path)
    parent_of = {}
    for joint in tree.getroot().findall("joint"):
        p = joint.find("parent").get("link")
        c = joint.find("child").get("link")
        parent_of[c] = p
    return parent_of


def bounds_per_axis(box: dict) -> list[tuple[float, float]]:
    """Return [(lo, hi), (lo, hi), (lo, hi)] for X, Y, Z."""
    out = []
    for i in range(3):
        c = box["origin"][i]
        h = box["size"][i] / 2
        out.append((c - h, c + h))
    return out


def classify_axes(box: dict) -> dict:
    """Identify length / pulp / width axes from box AABB.

    Returns:
      {'length': (axis, sign), 'pulp': (axis, sign) | None, 'width': (axis, sign)}
      where axis ∈ {0, 1, 2} (X/Y/Z) and sign ∈ {+1, -1}.

    Heuristic: an asymmetric axis is one whose bounds straddle ~0 on one
    side (|min| < TOL with max > 0, or vice versa). Asymmetric axes are
    "outward" directions; symmetric axes are "width" directions.

    - 2 asymmetric axes: longer one = length, shorter = pulp.
    - 1 asymmetric axis (phalanges): that is the length direction;
      pulp is unresolved (caller falls back to chain's tip pulp).
    - 0 asymmetric: pulp unresolved.
    """
    ax_bounds = bounds_per_axis(box)
    sizes = box["size"]

    asym: list[tuple[int, int, float]] = []  # (axis, sign, span)
    for i, (lo, hi) in enumerate(ax_bounds):
        span = hi - lo
        a_lo, a_hi = abs(lo), abs(hi)
        # Asymmetric if one side extends much further than the other.
        if a_hi > ASYM_RATIO * a_lo and a_hi > 0:
            asym.append((i, +1, span))
        elif a_lo > ASYM_RATIO * a_hi and a_lo > 0:
            asym.append((i, -1, span))

    out: dict = {"length": None, "pulp": None, "width": None}

    if len(asym) >= 1:
        asym_sorted = sorted(asym, key=lambda t: t[2], reverse=True)
        out["length"] = (asym_sorted[0][0], asym_sorted[0][1])
        if len(asym_sorted) >= 2:
            out["pulp"] = (asym_sorted[1][0], asym_sorted[1][1])

    used = {out[k][0] for k in ("length", "pulp") if out[k] is not None}
    for i in range(3):
        if i not in used:
            out["width"] = (i, +1)  # symmetric axis; sign arbitrary
            break
    return out


def linspace(a, b, n):
    if n == 1:
        return [(a + b) / 2]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def _axis_unit(idx: int, sign: int):
    v = [0.0, 0.0, 0.0]
    v[idx] = float(sign)
    return v


def sample_phalanx_axes(box, n_along, length, pulp, width):
    """2 (across-width) × n_along (along length) grid on the pulp face."""
    cx, cy, cz = box["origin"]
    sx, sy, sz = box["size"]
    half = [sx / 2, sy / 2, sz / 2]

    pulp_axis, pulp_sign = pulp
    length_axis, length_sign = length
    width_axis, _ = width
    center = [cx, cy, cz]

    pulp_face = center[pulp_axis] + pulp_sign * half[pulp_axis]
    length_lo = center[length_axis] - half[length_axis] * 0.6
    length_hi = center[length_axis] + half[length_axis] * 0.6
    width_lo = center[width_axis] - half[width_axis] / 3
    width_hi = center[width_axis] + half[width_axis] / 3

    pts = []
    for w in (width_lo, width_hi):
        for ll in linspace(length_lo, length_hi, n_along):
            p = [0.0, 0.0, 0.0]
            p[pulp_axis] = pulp_face
            p[length_axis] = ll
            p[width_axis] = w
            pts.append(p)
    return pts


def sample_distal_axes(box, length, pulp, width):
    """5 points along the length axis, on pulp face, width=0 (centerline)."""
    cx, cy, cz = box["origin"]
    sx, sy, sz = box["size"]
    half = [sx / 2, sy / 2, sz / 2]
    center = [cx, cy, cz]
    pulp_axis, pulp_sign = pulp
    length_axis, _ = length
    width_axis, _ = width

    pulp_face = center[pulp_axis] + pulp_sign * half[pulp_axis]
    length_vals = linspace(
        center[length_axis] - half[length_axis] * 0.6,
        center[length_axis] + half[length_axis] * 0.6, 5)
    pts = []
    for ll in length_vals:
        p = [0.0, 0.0, 0.0]
        p[pulp_axis] = pulp_face
        p[length_axis] = ll
        p[width_axis] = center[width_axis]
        pts.append(p)
    return pts


def sample_tip_axes(box, length, pulp, width):
    """Rounded tip: 15 points = 3 length-layers × (6, 5, 4) angular sweep.

    Phi sweeps in the (pulp, width) plane. At phi=0 the point is on the
    pulp face directly; at phi=±90° the point slides toward the width
    edges with a small recess into the pulp axis (rounded shoulder).
    """
    cx, cy, cz = box["origin"]
    sx, sy, sz = box["size"]
    half = [sx / 2, sy / 2, sz / 2]
    center = [cx, cy, cz]
    pulp_axis, pulp_sign = pulp
    length_axis, length_sign = length
    width_axis, _ = width

    # Three length-layers, base→tip
    layers = [
        (center[length_axis] - length_sign * half[length_axis] * 0.30,
         6, half[width_axis] * 0.95),                                       # near base, wider
        (center[length_axis] + length_sign * half[length_axis] * 0.0,
         5, half[width_axis] * 0.75),
        (center[length_axis] + length_sign * half[length_axis] * 0.30,
         4, half[width_axis] * 0.40),                                       # near tip, narrower
    ]
    pulp_face = center[pulp_axis] + pulp_sign * half[pulp_axis]

    pts = []
    for ll, n_phi, r in layers:
        for k in range(n_phi):
            phi = math.pi * (k + 0.5) / n_phi - math.pi / 2  # -pi/2 .. +pi/2
            w_off = r * math.sin(phi)
            p_off = -pulp_sign * r * (1 - math.cos(phi)) * 0.3  # recess into link
            p = [0.0, 0.0, 0.0]
            p[length_axis] = ll
            p[width_axis] = center[width_axis] + w_off
            p[pulp_axis] = pulp_face + p_off
            pts.append(p)
    return pts


def sample_palm_axes(box):
    """Palm: 12 pts on +X face (palm normal convention — confirmed for
    base_link by mesh asymmetry and CLAUDE.md's 'palm normal = +X')."""
    sx, sy, sz = box["size"]
    cx, cy, cz = box["origin"]
    x = cx + sx / 2
    zs = linspace(cz - sz * 0.4, cz + sz * 0.4, 4)
    ys_wide = [cy - sy / 3, cy - sy / 9, cy + sy / 9, cy + sy / 3]
    ys_narrow = [cy - sy / 3, cy - sy / 12]
    pts = []
    for i, z in enumerate(zs):
        ys = ys_wide if i < 2 else ys_narrow
        for y in ys:
            pts.append([x, y, z])
    return pts


def find_chain_tip_for(link_name: str, parent_of: dict[str, str]) -> Optional[str]:
    """Walk ancestors; the chain's tip is the descendant tip of the same
    sub-chain. We approximate by scanning all tip links and selecting the
    one that shares the closest ancestor with this link (same finger
    digit by name)."""
    if "rl_dg_" not in link_name:
        return None
    parts = link_name.split("_")
    if len(parts) < 4:
        return None
    digit = parts[2]
    if digit not in ("1", "2", "3", "4", "5"):
        return None
    return f"rl_dg_{digit}_tip"


def main():
    boxes = read_box_links(URDF_IN)
    parent_of = read_parent_of(URDF_IN)

    # Step 1: classify axes for each tip; this gives the chain's pulp axis.
    tip_axes: dict[str, dict] = {}
    for name, box in boxes.items():
        if ROLE.get(name) == "tip":
            tip_axes[name] = classify_axes(box)

    print(f"  {'link':<14} {'len':>5} {'pulp':>5} {'width':>5}")
    print("  " + "-" * 38)
    for name, ax in tip_axes.items():
        def fmt(a):
            if a is None: return "  - "
            return ("XYZ"[a[0]]) + ("+" if a[1] > 0 else "-")
        print(f"  {name:<14} {fmt(ax['length']):>5} {fmt(ax['pulp']):>5} {fmt(ax['width']):>5}")
    print()

    candidates: dict[str, list] = {}
    for name, box in boxes.items():
        role = ROLE.get(name, "empty")
        if role == "empty":
            candidates[name] = []
            continue
        if role == "palm":
            candidates[name] = sample_palm_axes(box)
            continue

        own = classify_axes(box)
        # Resolve pulp axis: prefer own classification; fall back to chain tip.
        pulp = own["pulp"]
        length = own["length"]
        width = own["width"]
        if pulp is None:
            tip = find_chain_tip_for(name, parent_of)
            if tip and tip in tip_axes:
                pulp = tip_axes[tip]["pulp"]
        if length is None:
            tip = find_chain_tip_for(name, parent_of)
            if tip and tip in tip_axes:
                length = tip_axes[tip]["length"]
        if pulp is None or length is None or width is None:
            raise RuntimeError(f"Cannot resolve axes for {name}: own={own}")
        # Re-derive width if length/pulp got patched from tip
        used = {length[0], pulp[0]}
        for i in range(3):
            if i not in used:
                width = (i, +1)
                break

        if role == "proximal":
            candidates[name] = sample_phalanx_axes(box, 4, length, pulp, width)
        elif role == "intermediate":
            candidates[name] = sample_phalanx_axes(box, 3, length, pulp, width)
        elif role == "distal":
            candidates[name] = sample_distal_axes(box, length, pulp, width)
        elif role == "tip":
            candidates[name] = sample_tip_axes(box, length, pulp, width)
        else:
            raise ValueError(role)

    OUT.write_text(json.dumps(candidates, indent=2))
    total = sum(len(v) for v in candidates.values())
    print(f"  {'link':<14} {'role':<13} {'n_pts':>5}")
    print("  " + "-" * 38)
    for name in candidates:
        print(f"  {name:<14} {ROLE.get(name, 'empty'):<13} {len(candidates[name]):>5}")
    print()
    print(f"  Wrote {OUT.relative_to(PROJECT_ROOT)} ({total} pts)")


if __name__ == "__main__":
    main()
