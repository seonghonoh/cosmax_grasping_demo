#!/usr/bin/env python3
"""Apply cosmax-style rubber compliant material to the tip colliders of our
combined panda+dg5fm USD.

Source structure (post-UrdfConverter): each finger has
  /panda_dg5fm/rl_dg_F_4/collisions/rl_dg_F_4_c/...   (housing collider)
  /panda_dg5fm/rl_dg_F_4/collisions/rl_dg_F_tip_c/... (tip collider)

This script binds a PhysxMaterialAPI rubber compliant material to the
`rl_dg_F_tip_c` collider, matching cosmax patch_usd_rubber_tips.py params:
  compliant_contact_stiffness = 2.0e5  (Shore A 50, spec-grounded)
  compliant_contact_damping   = 2.5e2  (~88% critical)

USAGE:
  python scripts/patch_arm_usd_rubber_tips.py [--in PATH] [--out PATH]

By default reads outputs/usd_panda_dg5fm/panda_dg5fm.usd and writes
outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJ = Path(__file__).resolve().parent.parent
DEFAULT_IN = PROJ / "outputs/usd_panda_dg5fm/panda_dg5fm.usd"
DEFAULT_OUT = PROJ / "outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"

# Match cosmax patch_usd_rubber_tips.py RUBBER dict
RUBBER = {
    "static_friction": 0.9,
    "dynamic_friction": 0.7,
    "restitution": 0.05,
    "compliant_contact_stiffness": 2.0e5,
    "compliant_contact_damping": 2.5e2,
    "compliant_contact_acceleration_spring": False,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_usd", type=str, default=str(DEFAULT_IN))
    ap.add_argument("--out_usd", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()

    # Need AppLauncher to pull pxr in
    from isaaclab.app import AppLauncher
    al = AppLauncher({"headless": True})
    app = al.app
    err = None
    try:
        _patch(args)
    except BaseException as e:  # noqa
        import traceback
        err = e
        traceback.print_exc()
    finally:
        import threading, time
        def _wd():
            time.sleep(6.0)
            os._exit(0 if err is None else 1)
        threading.Thread(target=_wd, daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


def _patch(args):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf

    in_path = Path(args.in_usd)
    out_path = Path(args.out_usd)
    print(f"[patch] in : {in_path}")
    print(f"[patch] out: {out_path}")
    if not in_path.exists():
        raise SystemExit(f"input USD not found: {in_path}")

    # Open + flatten the input so instance proxies become concrete prims we
    # can author against (cosmax patch_usd_rubber_tips.py uses the same trick).
    src_stage = Usd.Stage.Open(str(in_path))
    if not src_stage:
        raise SystemExit(f"failed to open {in_path}")
    print("[patch] flattening (resolves instance prototypes)...")
    flat_layer = src_stage.Flatten()
    stage = Usd.Stage.Open(flat_layer)

    robot_root_path = "/panda_dg5fm"
    if not stage.GetPrimAtPath(robot_root_path).IsValid():
        # Try alternate root
        for p in stage.GetPseudoRoot().GetChildren():
            print(f"  candidate root: {p.GetPath()}")
        raise SystemExit(f"{robot_root_path} not found in USD")

    # ---- Create rubber material under /panda_dg5fm/Materials ----
    mats_path = robot_root_path + "/Materials"
    rubber_path = mats_path + "/Rubber"
    if not stage.GetPrimAtPath(mats_path):
        UsdGeom.Scope.Define(stage, mats_path)
    rubber_prim = stage.DefinePrim(rubber_path, "Material")
    mat_api = UsdPhysics.MaterialAPI.Apply(rubber_prim)
    mat_api.CreateStaticFrictionAttr(RUBBER["static_friction"])
    mat_api.CreateDynamicFrictionAttr(RUBBER["dynamic_friction"])
    mat_api.CreateRestitutionAttr(RUBBER["restitution"])

    # PhysxMaterialAPI applied via Sdf direct write (PhysxSchema may not be
    # registered in this env). Match cosmax patch convention.
    rubber_spec = stage.GetRootLayer().GetPrimAtPath(rubber_prim.GetPath())
    # Use prependedItems (newer USD ListOp signature; explicit kwarg removed)
    rubber_spec.SetInfo(
        "apiSchemas",
        Sdf.TokenListOp.Create(
            prependedItems=["PhysicsMaterialAPI", "PhysxMaterialAPI"]))
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactStiffness",
        Sdf.ValueTypeNames.Float, custom=False
    ).Set(RUBBER["compliant_contact_stiffness"])
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactDamping",
        Sdf.ValueTypeNames.Float, custom=False
    ).Set(RUBBER["compliant_contact_damping"])
    rubber_prim.CreateAttribute(
        "physxMaterial:compliantContactAccelerationSpring",
        Sdf.ValueTypeNames.Bool, custom=False
    ).Set(RUBBER["compliant_contact_acceleration_spring"])
    print(f"  created {rubber_path} "
          f"(k_comp={RUBBER['compliant_contact_stiffness']:.0e}, "
          f"c={RUBBER['compliant_contact_damping']:.0f})")

    # ---- Disable instancing along the path to each tip prim, then bind ----
    def _disable_instancing_ancestors(prim):
        cur = prim
        while cur and cur.GetPath() != Sdf.Path("/"):
            if cur.IsInstance():
                cur.SetInstanceable(False)
                print(f"    [un-instance] {cur.GetPath()}")
            cur = cur.GetParent()

    n_bound = 0
    for F in (1, 2, 3, 4, 5):
        tip_c_path = f"{robot_root_path}/rl_dg_{F}_4/collisions/rl_dg_{F}_tip_c"
        tip_c = stage.GetPrimAtPath(tip_c_path)
        if not tip_c or not tip_c.IsValid():
            print(f"  WARN {tip_c_path} not found")
            continue
        _disable_instancing_ancestors(tip_c)
        # Re-fetch prim by path — original reference becomes expired after
        # SetInstanceable(False) on an ancestor.
        tip_c = stage.GetPrimAtPath(tip_c_path)
        if not tip_c or not tip_c.IsValid():
            print(f"  WARN {tip_c_path} expired after un-instance")
            continue
        mbapi = UsdShade.MaterialBindingAPI.Apply(tip_c)
        mbapi.Bind(UsdShade.Material(rubber_prim),
                   bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                   materialPurpose="physics")
        n_bound += 1
        print(f"  bound rubber → {tip_c_path}")
    print(f"[patch] rubber bound to {n_bound} tip colliders")

    # ---- Save to output path ----
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out_path))
    print(f"[patch] wrote {out_path}")


if __name__ == "__main__":
    main()
