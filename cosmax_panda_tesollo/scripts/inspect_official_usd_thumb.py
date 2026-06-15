#!/usr/bin/env python3
"""Read official Tesollo USD thumb chain joint origins.

Compare to official URDF xyz="-0.0162 0.019 0.0128" for rj_dg_1_1.
"""
import os, sys
from isaaclab.app import AppLauncher
al = AppLauncher({"headless": True})
app = al.app
try:
    from pxr import Usd, UsdPhysics, UsdGeom, Gf
    paths = [
        "/home/shnoh/projects/cosmax_grasp_gen/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd",
        "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd",
    ]
    for p in paths:
        print(f"\n=== {p} ===")
        if not os.path.exists(p):
            print(" file not found")
            continue
        stage = Usd.Stage.Open(p)
        if not stage:
            print(" cannot open")
            continue
        # Traverse looking for joint prims with rj_dg_1_*
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if "rj_dg_1" not in path and "rl_dg_1" not in path:
                continue
            tname = prim.GetTypeName()
            if tname in ("PhysicsRevoluteJoint", "PhysicsFixedJoint"):
                # joint props: relative pose attrs
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if any(k in a.GetName().lower()
                                for k in ("pos", "rot", "axis", "translation"))}
                print(f"  JOINT {path}  type={tname}")
                for k, v in attrs.items():
                    print(f"    {k} = {v}")
            elif tname == "Xform" and "rl_dg_1_1" in path.split("/")[-1]:
                # Body xform — check local translation
                tr = UsdGeom.Xformable(prim).MakeMatrixXform().Get()
                print(f"  BODY  {path}  local xform = {tr}")
        # Also dump joints that have body0/body1 → rl_dg_1_*
        print(" --- physics joints touching thumb chain ---")
        for prim in stage.Traverse():
            tname = prim.GetTypeName()
            if "Joint" not in tname:
                continue
            joint = UsdPhysics.Joint(prim)
            if not joint:
                continue
            b0 = joint.GetBody0Rel().GetTargets()
            b1 = joint.GetBody1Rel().GetTargets()
            paths_str = [str(p) for p in list(b0) + list(b1)]
            if not any("dg_1" in p or "13.0" in p for p in paths_str):
                continue
            pos0 = joint.GetLocalPos0Attr().Get()
            pos1 = joint.GetLocalPos1Attr().Get()
            rot0 = joint.GetLocalRot0Attr().Get()
            rot1 = joint.GetLocalRot1Attr().Get()
            print(f"  {prim.GetName()} ({tname})")
            print(f"    body0={paths_str[0] if paths_str else '?'}  pos0={pos0} rot0={rot0}")
            print(f"    body1={paths_str[1] if len(paths_str)>1 else '?'}  pos1={pos1} rot1={rot1}")
finally:
    import threading, time
    threading.Thread(target=lambda: (time.sleep(5), os._exit(0)), daemon=True).start()
    try: app.close()
    except: pass
    os._exit(0)
