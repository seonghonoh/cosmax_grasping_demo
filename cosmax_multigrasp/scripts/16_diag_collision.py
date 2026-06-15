"""Diagnostic: inspect collision representation used by PhysX for the hand
links and cube. Traverses prototypes (since hand visuals/collisions are
instanceable) to find approximation tokens.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher
import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema


CUBE_SIZE = (0.05, 0.05, 0.05)
CUBE_POS = (0.0, 0.0, 0.025)
DT = 1.0 / 120.0


def get_approx_for_mesh(prim):
    """Return approximation token for a Mesh prim if set, else None."""
    meshapi = UsdPhysics.MeshCollisionAPI(prim)
    if meshapi:
        attr = meshapi.GetApproximationAttr()
        if attr.IsValid():
            val = attr.Get()
            if val is not None and val != "":
                return str(val)
    # Check PhysX-specific APIs
    apis = []
    if prim.HasAPI(PhysxSchema.PhysxConvexHullCollisionAPI):
        apis.append("convexHull(PhysX)")
    if prim.HasAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI):
        apis.append("convexDecomp(PhysX)")
    if prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI):
        apis.append("SDF(PhysX)")
    if prim.HasAPI(PhysxSchema.PhysxTriangleMeshCollisionAPI):
        apis.append("triMesh(PhysX)")
    if apis:
        return "+".join(apis)
    return "(unset)"


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

    cube_cfg = RigidObjectCfg(
        prim_path="/World/cube",
        spawn=sim_utils.CuboidCfg(
            size=CUBE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
    )
    cube = RigidObject(cube_cfg)
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    sim.reset()

    stage = sim.stage

    print()
    print("=" * 80)
    print("Collision representation diagnostic (incl. prototypes)")
    print("=" * 80)

    # Cube first (simple case)
    print()
    print("--- /World/cube ---")
    cube_prim = stage.GetPrimAtPath("/World/cube")
    for p in Usd.PrimRange(cube_prim):
        if p.GetTypeName() in ("Cube", "Mesh") and p.HasAPI(UsdPhysics.CollisionAPI):
            print(f"  {p.GetPath()}  type={p.GetTypeName()}")
            print(f"    approximation: {get_approx_for_mesh(p)}")
            bb = UsdGeom.Imageable(p).ComputeWorldBound(0.0, "default")
            r = bb.ComputeAlignedRange()
            if not r.IsEmpty():
                mn, mx = r.GetMin(), r.GetMax()
                print(f"    world bbox: ({mn[0]:+.4f},{mn[1]:+.4f},{mn[2]:+.4f}) to "
                      f"({mx[0]:+.4f},{mx[1]:+.4f},{mx[2]:+.4f})")

    # Hand: each rl_dg_*/collisions is an Instance referencing a prototype.
    # Get the prototype for each link's collision instance.
    print()
    print("--- /World/dg5f_right/rl_dg_*/collisions (via prototypes) ---")
    hand_prim = stage.GetPrimAtPath("/World/dg5f_right")

    # Map instance path → prototype
    instance_to_proto = {}
    for p in Usd.PrimRange(hand_prim):
        if p.IsInstance() and "collisions" in str(p.GetPath()):
            proto = p.GetPrototype()
            instance_to_proto[str(p.GetPath())] = proto

    # Sample paths to inspect approximation
    target_links = [
        "rl_dg_mount", "rl_dg_1_1", "rl_dg_1_2", "rl_dg_1_3", "rl_dg_1_4",
        "rl_dg_2_1", "rl_dg_2_2", "rl_dg_2_3", "rl_dg_2_4",
        "rl_dg_3_4", "rl_dg_5_4",
    ]
    for link in target_links:
        ipath = f"/World/dg5f_right/{link}/collisions"
        if ipath not in instance_to_proto:
            print(f"  {link}: no instance found at {ipath}")
            continue
        proto = instance_to_proto[ipath]
        # Find Mesh prim inside prototype
        meshes = []
        for q in Usd.PrimRange(proto):
            if q.GetTypeName() == "Mesh":
                meshes.append(q)
        for q in meshes:
            approx = get_approx_for_mesh(q)
            # Count vertices for context
            mesh_geom = UsdGeom.Mesh(q)
            n_verts = len(mesh_geom.GetPointsAttr().Get() or [])
            n_faces = len(mesh_geom.GetFaceVertexCountsAttr().Get() or [])
            print(f"  {link:<12} -> {proto.GetPath().pathString}/{q.GetName()}  "
                  f"approx={approx:<25} v={n_verts:>5} f={n_faces:>5}")

    # Also check visuals to see if collision geometry differs from visual
    print()
    print("--- Visual mesh extent vs collision extent (sample fingertips) ---")
    for link in ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4"]:
        vis_instance = stage.GetPrimAtPath(f"/World/dg5f_right/{link}/visuals")
        col_instance = stage.GetPrimAtPath(f"/World/dg5f_right/{link}/collisions")
        for which, inst in [("visual", vis_instance), ("collision", col_instance)]:
            if not inst.IsValid() or not inst.IsInstance():
                print(f"  {link}/{which}: not an instance")
                continue
            proto = inst.GetPrototype()
            mesh = None
            for q in Usd.PrimRange(proto):
                if q.GetTypeName() == "Mesh":
                    mesh = q
                    break
            if mesh is None:
                print(f"  {link}/{which}: no Mesh in prototype")
                continue
            mesh_geom = UsdGeom.Mesh(mesh)
            pts = mesh_geom.GetPointsAttr().Get()
            if pts is None or len(pts) == 0:
                print(f"  {link}/{which}: no points")
                continue
            # Local AABB
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; zs = [p[2] for p in pts]
            ext = (max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs))
            approx_str = ""
            if which == "collision":
                approx_str = f" approx={get_approx_for_mesh(mesh)}"
            print(f"  {link}/{which:<10} verts={len(pts):>5}  local AABB extent=({ext[0]:.4f},{ext[1]:.4f},{ext[2]:.4f}){approx_str}")

    simulation_app.close()


if __name__ == "__main__":
    main()
