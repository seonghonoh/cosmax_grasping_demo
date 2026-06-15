#!/usr/bin/env python3
"""Inspect our arm USD hand subtree to plan rubber-tip patching."""
import os, sys
from isaaclab.app import AppLauncher
app_launcher = AppLauncher({"headless": True})
simulation_app = app_launcher.app
try:
    from pxr import Usd, UsdPhysics
    usd_path = "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm.usd"
    stage = Usd.Stage.Open(usd_path)
    print("=== root prims ===")
    for prim in stage.GetPseudoRoot().GetChildren():
        print(f"  {prim.GetPath()}  {prim.GetTypeName()}")

    print()
    print("=== /panda_dg5fm/rl_dg_1_4 subtree via Traverse (handles instances) ===")
    prefix = "/panda_dg5fm/rl_dg_1_4"
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        p = str(prim.GetPath())
        if p == prefix or p.startswith(prefix + "/"):
            depth = p.count("/") - prefix.count("/")
            apis = list(prim.GetAppliedSchemas())
            type_name = prim.GetTypeName()
            print(f"{'  ' * depth}- {prim.GetName():25s} type={type_name:12s} apis={apis}")
finally:
    try: simulation_app.close()
    except: pass
    os._exit(0)
