#!/usr/bin/env python3
"""Read the cosmax USD's local Xform for rl_dg_mount (relative to root prim).

We need the rotation that baked-in cosmax_USD applies between its
articulation root (`/dg5f_right`) and the `rl_dg_mount` body. Our arm bridge
joint assumes identity but cosmax has a non-identity rotation here, causing
the mount-frame mismatch we observed in diag_fk_identity_spawn (mount quat
(0.479, 0.811, -0.313, 0.124) when spawned at identity root).
"""
import os, sys
from isaaclab.app import AppLauncher
al = AppLauncher({"headless": True})
app = al.app
try:
    from pxr import Usd, UsdGeom, Gf

    paths = [
        "/home/shnoh/projects/cosmax_grasp_gen/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd",
        "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd",
    ]
    for p in paths:
        print(f"\n=== {p} ===")
        if not os.path.exists(p):
            print("  not found")
            continue
        stage = Usd.Stage.Open(p)
        # Find root
        root_path = "/dg5f_right"
        mount_path = root_path + "/rl_dg_mount"
        root_prim = stage.GetPrimAtPath(root_path)
        mount_prim = stage.GetPrimAtPath(mount_path)
        if not root_prim:
            print(f"  no root prim at {root_path}")
            continue
        # Show XformOps on root and mount
        print(f"  ROOT {root_path} xformOps:")
        xf = UsdGeom.Xformable(root_prim)
        for op in xf.GetOrderedXformOps():
            print(f"    {op.GetOpName()}  type={op.GetOpType()}  value={op.Get()}")
        if mount_prim:
            print(f"  MOUNT {mount_path} xformOps:")
            xf = UsdGeom.Xformable(mount_prim)
            for op in xf.GetOrderedXformOps():
                print(f"    {op.GetOpName()}  type={op.GetOpType()}  value={op.Get()}")
            # Local transform matrix
            time = Usd.TimeCode.Default()
            m = UsdGeom.Xformable(mount_prim).GetLocalTransformation(time)
            print(f"  MOUNT local 4x4 matrix:")
            for row in m.GetRowMajor4():
                print(f"    {row}")
            # World transform
            mw = UsdGeom.Xformable(mount_prim).ComputeLocalToWorldTransform(time)
            print(f"  MOUNT world 4x4:")
            for row in mw.GetRowMajor4():
                print(f"    {row}")
        else:
            print(f"  no mount prim at {mount_path}")

        # Also check if there's a root_joint that contributes
        root_joint = stage.GetPrimAtPath(f"{root_path}/root_joint")
        if root_joint:
            print(f"  root_joint exists: active={root_joint.IsActive()}")
finally:
    import threading, time
    threading.Thread(target=lambda: (time.sleep(5), os._exit(0)), daemon=True).start()
    try: app.close()
    except: pass
    os._exit(0)
