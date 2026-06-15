#!/usr/bin/env python3
"""Print thumb chain body xformOps for both USDs."""
import os, sys
from isaaclab.app import AppLauncher
al = AppLauncher({"headless": True})
app = al.app
try:
    from pxr import Usd, UsdGeom
    USDS = {
        "cosmax": "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd",
        "arm":    "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd",
    }
    for name, p in USDS.items():
        sys.stdout.write(f"=== {name} thumb chain bodies ===\n")
        stage = Usd.Stage.Open(p)
        # All finger bodies + mount + (palm equiv)
        TARGETS = set([
            "rl_dg_mount", "rl_dg_base", "base_link",  # mount/palm chain
            "link_13_0", "rl_dg_1_1",                   # thumb_1 (renamed)
            "rl_dg_1_2", "rl_dg_1_3", "rl_dg_1_4",      # thumb 2/3/4
            "rl_dg_2_1", "rl_dg_2_2", "rl_dg_2_3", "rl_dg_2_4",
            "rl_dg_3_1", "rl_dg_3_2", "rl_dg_3_3", "rl_dg_3_4",
            "rl_dg_4_1", "rl_dg_4_2", "rl_dg_4_3", "rl_dg_4_4",
            "rl_dg_5_1", "rl_dg_5_2", "rl_dg_5_3", "rl_dg_5_4",
            # panda chain ends + bridge
            "panda_link7", "panda_link8",
        ])
        for prim in stage.Traverse():
            pn = prim.GetName()
            if pn in TARGETS:
                xf = UsdGeom.Xformable(prim)
                if xf:
                    ops = xf.GetOrderedXformOps()
                    ops_s = " ; ".join(f"{op.GetOpName()}={op.Get()}" for op in ops) if ops else "<none>"
                    sys.stdout.write(f"  {prim.GetPath()}\n    {ops_s}\n")
                    sys.stdout.flush()
finally:
    import threading, time
    threading.Thread(target=lambda: (time.sleep(5), os._exit(0)), daemon=True).start()
    try: app.close()
    except: pass
    os._exit(0)
