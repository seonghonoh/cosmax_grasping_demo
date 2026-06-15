#!/usr/bin/env python3
import os, sys
from isaaclab.app import AppLauncher
al = AppLauncher({"headless": True})
app = al.app
try:
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open("/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd")
    found = False
    for prim in stage.Traverse():
        if prim.GetName() == "rj_dg_1_1":
            found = True
            joint = UsdPhysics.Joint(prim)
            if joint:
                sys.stdout.write(f"PATH: {prim.GetPath()}\n")
                sys.stdout.write(f"  body0 = {[str(t) for t in joint.GetBody0Rel().GetTargets()]}\n")
                sys.stdout.write(f"  body1 = {[str(t) for t in joint.GetBody1Rel().GetTargets()]}\n")
                sys.stdout.write(f"  pos0  = {joint.GetLocalPos0Attr().Get()}\n")
                sys.stdout.write(f"  pos1  = {joint.GetLocalPos1Attr().Get()}\n")
                sys.stdout.write(f"  rot0  = {joint.GetLocalRot0Attr().Get()}\n")
                rev = UsdPhysics.RevoluteJoint(prim)
                if rev:
                    sys.stdout.write(f"  axis  = {rev.GetAxisAttr().Get()}\n")
                sys.stdout.flush()
    if not found:
        sys.stdout.write("NOT FOUND rj_dg_1_1 in arm USD\n")
finally:
    import threading, time
    threading.Thread(target=lambda: (time.sleep(5), os._exit(0)), daemon=True).start()
    try: app.close()
    except: pass
    os._exit(0)
