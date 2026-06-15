#!/usr/bin/env python3
"""Rebuild arm USD after MOUNT_RPY change in build_combined_urdf.py.

Steps:
  1. Run build_combined_urdf.py via subprocess (generates URDF)
  2. Use UrdfConverter (force) to (re)build panda_dg5fm.usd
  3. Run patch_arm_usd_rubber_tips.py via subprocess (rubber overlay)
"""
import os
import sys
import subprocess
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
URDF_BUILD = PROJ / "scripts/build_combined_urdf.py"
RUBBER_PATCH = PROJ / "scripts/patch_arm_usd_rubber_tips.py"
URDF_PATH = PROJ / "urdf/panda_dg5fm.urdf"
USD_DIR = PROJ / "outputs/usd_panda_dg5fm"
USD_FILE = "panda_dg5fm.usd"
USD_PATH = USD_DIR / USD_FILE


def main():
    # Step 1: regenerate URDF
    print("[rebuild] step 1: regenerate URDF")
    r = subprocess.run([sys.executable, str(URDF_BUILD)], capture_output=True, text=True)
    print(r.stdout.strip());
    if r.returncode != 0:
        print("URDF build failed:", r.stderr); sys.exit(1)

    # Step 2: launch IsaacSim once, do USD conversion + rubber patch in same app
    from isaaclab.app import AppLauncher
    al = AppLauncher({"headless": True})
    app = al.app
    err = None
    try:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
        print("[rebuild] step 2: URDF → USD (force)")
        # Clear cached USD first so converter writes fresh
        if USD_PATH.exists():
            USD_PATH.unlink()
        urdf_cfg = UrdfConverterCfg(
            asset_path=str(URDF_PATH),
            usd_dir=str(USD_DIR),
            usd_file_name=USD_FILE,
            force_usd_conversion=True,
            fix_base=True,
            merge_fixed_joints=True,
            self_collision=False,
            collider_type="convex_hull",
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=200.0, damping=20.0)),
        )
        conv = UrdfConverter(urdf_cfg)
        print(f"[rebuild]   USD written: {conv.usd_path}")

        # Step 3: rubber patch (in-app, by calling the patch logic directly)
        print("[rebuild] step 3: apply rubber tip patch")
        # Re-import patch script's _patch function
        sys.path.insert(0, str(PROJ / "scripts"))
        from patch_arm_usd_rubber_tips import _patch
        class _Args:
            in_usd = str(USD_PATH)
            out_usd = str(USD_DIR / "panda_dg5fm_rubber.usd")
        # Remove old rubber USD
        out = Path(_Args.out_usd)
        if out.exists():
            out.unlink()
        _patch(_Args())
        print(f"[rebuild]   rubber USD: {_Args.out_usd}")
    except BaseException as e:
        import traceback; err = e; traceback.print_exc()
    finally:
        import threading, time
        threading.Thread(target=lambda: (time.sleep(6), os._exit(0 if err is None else 1)),
                         daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


if __name__ == "__main__":
    main()
