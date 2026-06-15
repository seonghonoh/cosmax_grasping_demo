"""Create scaled cube meshdata entries for SeqMultiGrasp.

Loads the existing 4.2cm cube mesh, scales to target edge length, and
writes the result to a new meshdata directory (e.g. cube_6cm).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import trimesh


PROJ = Path(__file__).resolve().parents[2]
SRC = PROJ / "third_party/SeqMultiGrasp/data/meshdata/cube/coacd/decomposed.obj"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge_cm", type=float, required=True,
                    help="target cube edge length in cm (e.g. 5, 6)")
    ap.add_argument("--name", type=str, default=None,
                    help="meshdata folder name (default: cube_{edge_cm}cm)")
    args = ap.parse_args()

    name = args.name or f"cube_{int(args.edge_cm)}cm"
    out_dir = PROJ / "third_party/SeqMultiGrasp/data/meshdata" / name / "coacd"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "decomposed.obj"

    mesh = trimesh.load(str(SRC), force="mesh")
    current_edge_m = float((mesh.bounds[1] - mesh.bounds[0]).max())
    target_edge_m = args.edge_cm / 100.0
    scale = target_edge_m / current_edge_m
    mesh.apply_scale(scale)
    mesh.export(out_path)
    print(f"  src extent : {current_edge_m * 100:.2f} cm")
    print(f"  scale      : {scale:.4f}")
    print(f"  new extent : {(mesh.bounds[1] - mesh.bounds[0]).max() * 100:.2f} cm")
    print(f"  bounds     : {mesh.bounds}")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
