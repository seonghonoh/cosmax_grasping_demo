"""Generate a flattened DG-5F-M USD where each finger's _tip collider is
SEPARATED from the distal phalanx housing collider, and a rubber compliant
material is applied to the tip colliders only.

Option A of the lift refactor plan:
  - In upstream USD, each `/dg5f_right/rl_dg_F_4/collisions` is a single
    MeshCollisionAPI (convexHull) merging both `_4_c` (housing) and
    `_tip_c` (pulp) child meshes into ONE collider.
  - Cannot bind material per-region in that structure.
  - This script splits collision per child Xform:
      _4_c    → rigid convexHull (default material)
      _tip_c  → compliant convexHull, bound to /World/Materials/Rubber

The rubber material physical params are placeholder estimates for
grasping-grade Shore A 40-60 silicone. TODO: replace with vendor spec
(Tesollo support@tesollo.com may provide DG-5F-M pulp Shore A).

USAGE:
  python patch_usd_rubber_tips.py
    → writes assets/hands/dg5fm/dg5f_right_rubber_tips.usd

Then point envs/dg5fm/__init__.py DG5F_RIGHT_USD at the new file.
"""
from __future__ import annotations

from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = PROJECT_ROOT / ("third_party/delto_m_ros2/dg_isaacsim/"
                          "dg5f_right/dg5f_right.usd")
OUTPUT = PROJECT_ROOT / "assets/hands/dg5fm/dg5f_right_rubber_tips.usd"

# Rubber material params — placeholders for grasping-grade silicone.
# TODO §9.4 / Tesollo spec confirmation.
RUBBER = {
    "static_friction": 0.9,
    "dynamic_friction": 0.7,
    "restitution": 0.05,
    # PhysX compliant contact — soft spring response when load is applied,
    # approximates rubber's load-deformation behavior under rigid PhysX
    # contact (no soft body required).
    #
    # 2026-05-30: updated to spec-grounded estimates.
    #   k = E·A/L for Shore A 40-50 silicone:
    #     E ≈ 2 MPa (Shore A 50), contact patch ~1 cm² = 1e-4 m², L ~1 mm
    #     k = 2e6 × 1e-4 / 1e-3 = 2e5 N/m   ← matches grasping-grade rubber
    #   c = 2·sqrt(k·m_eff) for ~critical damping (m_eff ~0.1 kg load):
    #     c_crit = 2·sqrt(2e5 × 0.1) = 283 N·s/m → 250 ≈ 88% of critical
    # Previous (1e5, 100) was Shore A 40 + under-damped placeholder.
    "compliant_contact_stiffness": 2.0e5,   # N/m, Shore A 50 spec-grounded
    "compliant_contact_damping": 2.5e2,     # N·s/m, ~88% of critical
    "compliant_contact_acceleration_spring": False,
}


def main():
    print(f"open upstream: {UPSTREAM}")
    src_stage = Usd.Stage.Open(str(UPSTREAM))
    assert src_stage, f"failed to open {UPSTREAM}"

    # Flatten resolves instances → concrete prims we can modify.
    print("flattening upstream USD (resolves prototypes)…")
    flat_layer = src_stage.Flatten()
    out_stage = Usd.Stage.Open(flat_layer)

    # Free the root joint so the wrapper-style "free root" works too.
    # Also move the ArticulationRootAPI from root_joint to /dg5f_right
    # (same edit as dg5f_right_free.usd does, baked into this file).
    dg_root = out_stage.GetPrimAtPath("/dg5f_right")
    if dg_root and not dg_root.HasAPI(UsdPhysics.ArticulationRootAPI):
        UsdPhysics.ArticulationRootAPI.Apply(dg_root)
        print("  applied ArticulationRootAPI to /dg5f_right")
    rj = out_stage.GetPrimAtPath("/dg5f_right/root_joint")
    if rj and rj.HasAPI(UsdPhysics.ArticulationRootAPI):
        rj.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        print("  removed ArticulationRootAPI from /dg5f_right/root_joint")
    if rj:
        rj.SetActive(False)
        print("  deactivated /dg5f_right/root_joint")

    # Create the rubber material UNDER /dg5f_right so it's inside the reference
    # scope when IsaacLab spawns the USD at /World/dg5f_right. If placed at
    # /Materials (global), the binding relationship targets a path outside the
    # reference scope and PhysX silently ignores the material at spawn time
    # ("relationship target ... refers to a path outside the scope of the
    # reference ... Ignoring." in the omni.usd warnings).
    mats_path = "/dg5f_right/Materials"
    rubber_path = mats_path + "/Rubber"
    if not out_stage.GetPrimAtPath(mats_path):
        UsdGeom.Scope.Define(out_stage, mats_path)
    rubber_prim = out_stage.DefinePrim(rubber_path, "Material")
    mat_api = UsdPhysics.MaterialAPI.Apply(rubber_prim)
    mat_api.CreateStaticFrictionAttr(RUBBER["static_friction"])
    mat_api.CreateDynamicFrictionAttr(RUBBER["dynamic_friction"])
    mat_api.CreateRestitutionAttr(RUBBER["restitution"])
    # ★ PhysxMaterialAPI must be applied (not just UsdPhysics.MaterialAPI) for
    # PhysX to actually read the compliantContact* attributes. Without it,
    # PhysX ignores compliance and uses default rigid contact — even though
    # the attribute values are present in the USD.
    # Prim.AddAppliedSchema() requires the schema to be registered in pxr;
    # PhysxSchema is only registered inside IsaacSim's runtime. In the
    # patch-time grasp_synth env we don't have PhysxSchema, so we write the
    # apiSchemas metadata directly via Sdf.
    rubber_spec = out_stage.GetRootLayer().GetPrimAtPath(rubber_prim.GetPath())
    # Sdf-level write of the apiSchemas metadata. The "explicit items" list
    # form is what carries through file save/reload reliably (vs prepended).
    rubber_spec.SetInfo(
        "apiSchemas",
        Sdf.TokenListOp.Create(
            explicitItems=["PhysicsMaterialAPI", "PhysxMaterialAPI"]))
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float,
        custom=False).Set(RUBBER["compliant_contact_stiffness"])
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float,
        custom=False).Set(RUBBER["compliant_contact_damping"])
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactAccelerationSpring",
        Sdf.ValueTypeNames.Bool, custom=False
    ).Set(RUBBER["compliant_contact_acceleration_spring"])
    print(f"  created {rubber_path} (rubber, μ_s={RUBBER['static_friction']}, "
          f"μ_d={RUBBER['dynamic_friction']}, "
          f"k_comp={RUBBER['compliant_contact_stiffness']:.0e})")

    # Walk each finger's distal collision and split.
    n_split = 0
    for F in (1, 2, 3, 4, 5):
        col_path = f"/dg5f_right/rl_dg_{F}_4/collisions"
        col_prim = out_stage.GetPrimAtPath(col_path)
        if not col_prim or not col_prim.IsValid():
            print(f"  WARN {col_path} not found")
            continue
        # Un-instance so we can edit children. The collisions Xform is an
        # instance proxy of a prototype; clearing instanceable on the parent
        # converts the subtree to concrete prims we can modify.
        if col_prim.IsInstance():
            col_prim.SetInstanceable(False)
        # Remove parent's collision APIs so each child collider is independent.
        if col_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            col_prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        if col_prim.HasAPI(UsdPhysics.CollisionAPI):
            col_prim.RemoveAPI(UsdPhysics.CollisionAPI)
        # Apply per-child collision API.
        for child_name in (f"rl_dg_{F}_4_c", f"rl_dg_{F}_tip_c"):
            child = out_stage.GetPrimAtPath(f"{col_path}/{child_name}")
            if not child or not child.IsValid():
                print(f"    WARN child {child_name} not found")
                continue
            ucol = UsdPhysics.CollisionAPI.Apply(child)
            ucol.CreateCollisionEnabledAttr(True)
            umesh = UsdPhysics.MeshCollisionAPI.Apply(child)
            umesh.CreateApproximationAttr("convexHull")
            # Bind rubber to tip child only.
            if child_name.endswith("_tip_c"):
                mbapi = UsdShade.MaterialBindingAPI.Apply(child)
                mbapi.Bind(UsdShade.Material(rubber_prim),
                           bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                           materialPurpose="physics")
                print(f"    {child.GetPath()}  collider + RUBBER")
            else:
                print(f"    {child.GetPath()}  collider (rigid, default mat)")
        n_split += 1

    print(f"\nsplit {n_split} finger distals")

    out_stage.SetDefaultPrim(dg_root)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out_stage.GetRootLayer().Export(str(OUTPUT))
    print(f"\nwrote {OUTPUT} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
