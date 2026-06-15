#!/usr/bin/env python3
"""Trace why two USDs spawned with identical (identity) ArticulationCfg.init_state
produce different mount world orientations.

Three questions:
1. Where is each USD's ArticulationRootAPI?
2. What are the cumulative xformOps from each USD's root prim down to rl_dg_mount?
3. Is there a root_joint, fixed_joint, or other transform between them?
"""
import os, sys
from isaaclab.app import AppLauncher
al = AppLauncher({"headless": True})
app = al.app
try:
    from pxr import Usd, UsdGeom, UsdPhysics, Gf

    USDS = {
        "cosmax": "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd",
        "arm":    "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd",
    }
    for name, p in USDS.items():
        print(f"\n{'='*60}")
        print(f"[{name}] {p}")
        print('='*60)
        stage = Usd.Stage.Open(p)
        # default prim
        defp = stage.GetDefaultPrim()
        print(f"  default prim: {defp.GetPath() if defp else 'NONE'}")

        # Find ArticulationRootAPI holders
        roots = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.append(prim.GetPath())
        print(f"  ArticulationRootAPI prims: {[str(r) for r in roots]}")

        # Find rl_dg_mount
        mount_paths = [str(p.GetPath()) for p in stage.Traverse()
                       if p.GetName() == "rl_dg_mount"]
        print(f"  rl_dg_mount prims: {mount_paths}")
        if not mount_paths:
            continue
        mount_path = mount_paths[0]

        # Walk from stage root down to mount, printing xformOps + APIs at each level
        parts = mount_path.split("/")[1:]
        cum_path = ""
        for part in parts:
            cum_path += "/" + part
            prim = stage.GetPrimAtPath(cum_path)
            if not prim:
                print(f"  {cum_path}: PRIM NOT FOUND")
                continue
            xf = UsdGeom.Xformable(prim)
            ops = xf.GetOrderedXformOps() if xf else []
            apis = list(prim.GetAppliedSchemas())
            op_str = " | ".join(f"{op.GetOpName()}={op.Get()}" for op in ops) or "<none>"
            print(f"  {cum_path}")
            print(f"    type={prim.GetTypeName()}  apis={apis}")
            print(f"    xformOps: {op_str}")

        # Check root_joint (cosmax patch deactivates it; what about arm?)
        rj_candidates = [str(p.GetPath()) for p in stage.Traverse()
                         if p.GetName() == "root_joint"]
        print(f"  root_joint prims: {rj_candidates}")
        for rjp in rj_candidates:
            rj = stage.GetPrimAtPath(rjp)
            if rj:
                print(f"    {rjp}: active={rj.IsActive()}")

        # Look for fixed joints involving mount or panda_link8
        print(f"  fixed joints touching mount/link8:")
        for prim in stage.Traverse():
            if "Joint" not in prim.GetTypeName():
                continue
            j = UsdPhysics.Joint(prim)
            if not j: continue
            b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            if any("rl_dg_mount" in x or "panda_link8" in x for x in b0+b1):
                print(f"    {prim.GetPath()}  type={prim.GetTypeName()}")
                print(f"      body0={b0}  pos0={j.GetLocalPos0Attr().Get()}  rot0={j.GetLocalRot0Attr().Get()}")
                print(f"      body1={b1}  pos1={j.GetLocalPos1Attr().Get()}  rot1={j.GetLocalRot1Attr().Get()}")
finally:
    import threading, time
    threading.Thread(target=lambda: (time.sleep(5), os._exit(0)), daemon=True).start()
    try: app.close()
    except: pass
    os._exit(0)
