"""Inspect upstream DG-5F-M USD to determine collision approximation
that IsaacLab will use at sim time.

Synthesis used box-AABB collisions (assets/.../primitive.urdf). The
IsaacLab sim uses the USD at third_party/delto_m_ros2/dg_isaacsim/...
The two can differ; this script reports the IsaacLab side.
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

print("[diag] app launched, importing pxr", flush=True)
from pxr import Usd, UsdPhysics  # noqa: E402
print("[diag] pxr imported", flush=True)

UPSTREAM_USD = ("/home/shnoh/projects/cosmax_multigrasp/third_party/"
                "delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd")


def main():
    stage = Usd.Stage.Open(UPSTREAM_USD)
    print("=" * 70)
    print(f"USD: {UPSTREAM_USD}")
    print("=" * 70)
    if not stage:
        print("FAILED to open"); simulation_app.close(); return

    coll_prims = []
    approx_counts: dict[str, int] = {}
    mesh_coll_prims = []

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            coll_prims.append(prim)
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                mc = UsdPhysics.MeshCollisionAPI(prim)
                approx = mc.GetApproximationAttr().Get() or "<unset>"
                approx_counts[approx] = approx_counts.get(approx, 0) + 1
                mesh_coll_prims.append((prim, approx))

    print(f"Prims with CollisionAPI: {len(coll_prims)}")
    print(f"Prims with MeshCollisionAPI: {len(mesh_coll_prims)}")
    print(f"Approximations: {approx_counts}")
    print()
    print("Per-link collision details (first 30):")
    print(f"  {'prim path':<60} {'type':<14} {'approx':<14}")
    print("  " + "-" * 90)
    for prim, approx in mesh_coll_prims[:30]:
        print(f"  {str(prim.GetPath()):<60} {str(prim.GetTypeName()):<14} {approx:<14}")
    if len(mesh_coll_prims) > 30:
        print(f"  ... +{len(mesh_coll_prims) - 30} more")

    # Also tally CollisionAPI prims that DON'T have MeshCollisionAPI
    # (primitive shapes — Cube, Sphere, Capsule)
    print()
    print("CollisionAPI prims WITHOUT MeshCollisionAPI (primitives):")
    non_mesh = [p for p in coll_prims if not p.HasAPI(UsdPhysics.MeshCollisionAPI)]
    for p in non_mesh[:10]:
        print(f"  {p.GetPath()}  type={p.GetTypeName()}")
    if not non_mesh:
        print("  (none — all collisions are MeshCollisionAPI)")

    simulation_app.close()


if __name__ == "__main__":
    main()
