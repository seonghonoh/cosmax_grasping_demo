"""Convert an OBJ mesh to a minimal USD file for IsaacLab spawn.

Outputs:
  - <name>.usd with a Mesh prim built from the OBJ vertices/faces
  - sets MeshCollisionAPI with approximation=convexHull (matches the
    DG-5F-M USD's collision style; PhysX handles cube/bunny consistently).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh


def write_usda(obj_path: Path, usd_path: Path, scale: float = 1.0,
               approximation: str = "convexHull"):
    mesh = trimesh.load(str(obj_path), force="mesh")
    verts = (np.asarray(mesh.vertices) * scale).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    n_faces = len(faces)
    face_vert_counts = [3] * n_faces
    face_vert_indices = faces.flatten().tolist()

    pts_str = ", ".join(f"({v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f})" for v in verts)
    fvc_str = ", ".join(str(c) for c in face_vert_counts)
    fvi_str = ", ".join(str(i) for i in face_vert_indices)

    name = usd_path.stem.replace(" ", "_")
    usda = f'''#usda 1.0
(
    defaultPrim = "{name}"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "{name}" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = 0.1
    point3f physics:centerOfMass = (0, 0, 0)
    float physics:density = 0.0

    def Mesh "geom" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {{
        uniform token physics:approximation = "{approximation}"
        bool physics:collisionEnabled = 1

        int[] faceVertexCounts = [{fvc_str}]
        int[] faceVertexIndices = [{fvi_str}]
        point3f[] points = [{pts_str}]
        uniform token subdivisionScheme = "none"
    }}
}}
'''
    usd_path.write_text(usda)
    print(f"  vertices : {len(verts)}")
    print(f"  faces    : {n_faces}")
    print(f"  bounds   : min={verts.min(axis=0)}  max={verts.max(axis=0)}")
    print(f"  wrote {usd_path}  ({usd_path.stat().st_size // 1024} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", required=True, help="input OBJ path")
    ap.add_argument("--usd", required=True, help="output USDA path")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--approximation", default="convexHull",
                    choices=["convexHull", "convexDecomposition", "boundingCube",
                             "boundingSphere", "meshSimplification", "sdf"])
    args = ap.parse_args()
    write_usda(Path(args.obj), Path(args.usd), args.scale, args.approximation)


if __name__ == "__main__":
    main()
