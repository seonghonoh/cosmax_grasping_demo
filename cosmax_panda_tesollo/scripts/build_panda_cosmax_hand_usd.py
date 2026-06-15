#!/usr/bin/env python3
"""Build a combined USD: Panda arm (UrdfConverter from panda_arm.urdf) +
cosmax dg5f_right_rubber_tips.usd referenced as the hand subtree, joined by
a single fixed bridge joint panda_link8 -> rl_dg_mount.

Why: our URDF-route hand suffers a mount-frame orientation mismatch with
cosmax. By referencing cosmax's verified hand USD directly, mount frame
orientation matches cosmax c2_lift exactly. Eliminates the 11mm thumb FK
divergence in our prior measurement and any catch-cause from mount frame
mismatch.

Steps:
  1. Panda-only URDF -> panda_arm.usd via UrdfConverter (no Tesollo)
     merge_fixed_joints=False so panda_link8 is preserved.
  2. Create new USD stage; reference panda_arm.usd at /World/Robot/panda,
     cosmax hand USD at /World/Robot/hand.
  3. Disable child ArticulationRootAPIs, apply a fresh one at /World/Robot.
  4. Add PhysicsFixedJoint panda_link8 -> rl_dg_mount with identity transform.
  5. Save final USD.

Output: outputs/usd_panda_cosmax/panda_cosmax_hand.usd
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ.parent
PANDA_URDF = PROJ / "assets/panda/panda_arm.urdf"
COSMAX_HAND_USD = REPO_ROOT / "cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd"

PANDA_ONLY_DIR = PROJ / "outputs/usd_panda_only"
PANDA_ONLY_USD = PANDA_ONLY_DIR / "panda_arm.usd"
COMBINED_DIR = PROJ / "outputs/usd_panda_cosmax"
COMBINED_USD = COMBINED_DIR / "panda_cosmax_hand.usd"


def main():
    from isaaclab.app import AppLauncher
    al = AppLauncher({"headless": True})
    app = al.app
    err = None
    try:
        _run()
    except BaseException as e:
        import traceback
        err = e
        traceback.print_exc()
    finally:
        import threading, time
        threading.Thread(target=lambda: (time.sleep(8), os._exit(0 if err is None else 1)),
                         daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


def _run():
    import re
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf

    # Pre-step: rewrite panda_arm.urdf mesh paths to absolute (same trick as
    # build_combined_urdf.py). IsaacLab importer can't resolve
    # package://franka_description/... otherwise.
    print(f"[pre] Rewriting panda_arm.urdf mesh paths to absolute...")
    panda_urdf_text = Path(PANDA_URDF).read_text()
    mesh_root = (PROJ / "assets/panda").resolve()
    def _abs_repl(m):
        rel = m.group(1)  # meshes/visual/link0.dae or meshes/collision/...
        return f'filename="{mesh_root}/{rel}"'
    panda_urdf_text_abs = re.sub(
        r'filename="package://franka_description/([^"]+)"',
        _abs_repl,
        panda_urdf_text,
    )
    PANDA_ONLY_DIR.mkdir(parents=True, exist_ok=True)
    tmp_urdf = PANDA_ONLY_DIR / "panda_arm_abs.urdf"
    tmp_urdf.write_text(panda_urdf_text_abs)
    print(f"[pre] Wrote {tmp_urdf}")

    # Step 1: Panda-only USD
    print(f"[step1] Converting Panda-only URDF -> USD...")
    panda_cfg = UrdfConverterCfg(
        asset_path=str(tmp_urdf),
        usd_dir=str(PANDA_ONLY_DIR),
        usd_file_name="panda_arm.usd",
        force_usd_conversion=True,
        fix_base=True,
        merge_fixed_joints=False,  # keep panda_link8 separate for bridge
        self_collision=False,
        collider_type="convex_hull",
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=400.0, damping=40.0),
        ),
    )
    conv = UrdfConverter(panda_cfg)
    panda_usd_actual = Path(conv.usd_path)
    print(f"[step1] Panda USD: {panda_usd_actual}")
    if not panda_usd_actual.exists():
        raise SystemExit(f"Panda USD not produced at {panda_usd_actual}")

    # Verify cosmax USD exists
    cosmax_path = Path(COSMAX_HAND_USD)
    if not cosmax_path.exists():
        raise SystemExit(f"cosmax USD not found: {cosmax_path}")
    print(f"[step1] cosmax USD: {cosmax_path}")

    # Step 2: Build combined USD via references
    print(f"[step2] Building combined USD...")
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    if COMBINED_USD.exists():
        COMBINED_USD.unlink()

    stage = Usd.Stage.CreateNew(str(COMBINED_USD))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Root xform — this is the ArticulationRoot. Use a top-level prim
    # (/Robot) as default so IsaacLab's UsdFileCfg can spawn it cleanly.
    robot_xform = UsdGeom.Xform.Define(stage, "/Robot")
    stage.SetDefaultPrim(robot_xform.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(robot_xform.GetPrim())
    print(f"  applied ArticulationRootAPI to /Robot")

    # Reference Panda USD
    panda_ref = stage.DefinePrim("/Robot/panda", "Xform")
    panda_ref.GetReferences().AddReference(str(panda_usd_actual.resolve()))
    print(f"  referenced panda USD at /Robot/panda")

    # Reference cosmax hand USD
    hand_ref = stage.DefinePrim("/Robot/hand", "Xform")
    hand_ref.GetReferences().AddReference(str(cosmax_path.resolve()))
    print(f"  referenced cosmax hand USD at /Robot/hand")

    # Disable child ArticulationRoots (one at /Robot only)
    for p in ["/Robot/panda", "/Robot/hand"]:
        prim = stage.GetPrimAtPath(p)
        if prim and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            try:
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                print(f"  removed ArticulationRootAPI from {p}")
            except Exception as e:
                print(f"  WARN: failed to remove ArticulationRootAPI on {p}: {e}")
        # Also check children one level deep for the API
        for ch in prim.GetChildren():
            if ch.HasAPI(UsdPhysics.ArticulationRootAPI):
                try:
                    ch.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                    print(f"  removed ArticulationRootAPI from {ch.GetPath()}")
                except Exception as e:
                    print(f"  WARN: failed: {e}")

    # Step 3: Bridge fixed joint panda_link8 -> rl_dg_mount
    # panda_link8 is the flange in the Panda URDF (panda_link7 -> panda_link8 via
    # panda_joint8 fixed xyz=(0,0,0.107)). When referenced, its full path is
    # /World/Robot/panda/panda_link8 (assuming default prim heirarchy).
    # rl_dg_mount path in cosmax USD is /dg5f_right/rl_dg_mount; under reference
    # at /World/Robot/hand, it becomes /World/Robot/hand/rl_dg_mount.
    bridge_path = "/Robot/joints"
    UsdGeom.Scope.Define(stage, bridge_path)
    joint = UsdPhysics.FixedJoint.Define(stage, f"{bridge_path}/panda_to_hand")
    joint.GetBody0Rel().SetTargets(["/Robot/panda/panda_link8"])
    joint.GetBody1Rel().SetTargets(["/Robot/hand/rl_dg_mount"])
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.GetLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    print(f"  bridge fixed joint: panda_link8 -> rl_dg_mount")

    stage.Save()
    print(f"[step2] Saved {COMBINED_USD}")


if __name__ == "__main__":
    main()
