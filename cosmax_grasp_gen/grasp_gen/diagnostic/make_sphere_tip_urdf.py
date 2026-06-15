"""Generate a synth-only URDF where each fingertip's <collision> is a
sphere bounding its contact candidates exactly.

For each tip link in the primitive URDF:
  - read the candidates from contact_candidates.json
  - sphere center = candidates centroid (link-local frame)
  - sphere radius = max distance from centroid to any candidate
  → every candidate lies ON the sphere surface → synth's E_dis and
    E_pen are consistent (candidate touching cube ⇔ sphere touching
    cube, no protruding AABB box).

Other link collisions (palm, phalanges, knuckles) stay as boxes.
IsaacLab USD is NOT modified — this URDF is only used by SeqMultiGrasp
during synthesis (env var GRASP_SYNTH_HAND_URDF).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


PROJ = Path(__file__).resolve().parents[2]
URDF_IN = PROJ / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"
URDF_OUT = PROJ / "assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf"
CANDS = PROJ / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"


TIP_LINKS = ["rl_dg_1_tip", "rl_dg_2_tip", "rl_dg_3_tip",
             "rl_dg_4_tip", "rl_dg_5_tip"]


def main():
    cands = json.loads(CANDS.read_text())
    tree = ET.parse(URDF_IN)
    root = tree.getroot()

    print(f"{'tip':<14} {'n_cands':>7} {'center (x,y,z)':<32} {'radius_mm':>10}")
    print("-" * 70)
    for tip in TIP_LINKS:
        pts = np.asarray(cands[tip])
        center = pts.mean(axis=0)
        # Inscribed sphere — radius = MIN distance from centroid to any
        # candidate. Every candidate then lies ON or OUTSIDE the sphere.
        # → candidate touching cube ⇒ sphere does NOT extend into cube ⇒
        # E_pen cannot blow up from the tip alone (it can still penalize
        # the rest of the finger which keeps its box collision).
        r = float(np.linalg.norm(pts - center, axis=1).min())
        print(f"{tip:<14} {len(pts):>7} "
              f"({center[0]:+.4f},{center[1]:+.4f},{center[2]:+.4f})  "
              f"{r * 1000:>9.3f}")

        # Find the link element and replace its collision geometry
        link_el = root.find(f"link[@name='{tip}']")
        if link_el is None:
            raise RuntimeError(f"link {tip} not in URDF")
        coll = link_el.find("collision")
        if coll is None:
            raise RuntimeError(f"link {tip} has no collision")
        # remove existing geometry children
        geom = coll.find("geometry")
        for child in list(geom):
            geom.remove(child)
        sphere = ET.SubElement(geom, "sphere")
        sphere.set("radius", f"{r:.6f}")
        # origin
        orig = coll.find("origin")
        if orig is None:
            orig = ET.SubElement(coll, "origin")
            orig.set("rpy", "0 0 0")
        orig.set("xyz", f"{center[0]:.6f} {center[1]:.6f} {center[2]:.6f}")

    tree.write(URDF_OUT, xml_declaration=False, encoding="unicode")
    print()
    print(f"Wrote {URDF_OUT}")


if __name__ == "__main__":
    main()
