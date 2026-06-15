#!/usr/bin/env python3
"""Rigorous FK comparison: spawn both USDs at identity wrist orientation,
apply same finger qpos, measure fingertip world position directly.

Identity wrist orientation isolates the FK from any wrist-frame-orientation
mismatch: if mount frame == identity in both cases, then tip world pos
diff IS the link-transform diff (no projection ambiguity).

Both USDs are spawned in the same sim, far apart to avoid interference.
"""
import math
import os
import sys
from pathlib import Path

COSMAX_USD = "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd"
ARM_USD = "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"
NPY = "/home/shnoh/projects/cosmax_grasp_gen/outputs/synth/c11_init_reset/cube_6cm.npy"
IDX = 0


def main():
    from isaaclab.app import AppLauncher
    al = AppLauncher({"headless": True})
    app = al.app
    err = None
    try:
        _run()
    except BaseException as e:
        import traceback; err = e; traceback.print_exc()
    finally:
        import threading, time
        threading.Thread(target=lambda: (time.sleep(8), os._exit(0 if err is None else 1)),
                         daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


def _run():
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg

    d = np.load(NPY, allow_pickle=True)
    q = d[IDX]["qpos"]
    finger_qpos = {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")}
    # cosmax USD limits — clamp ring_1 to (-0.559, 0.262) range
    safe_qpos = {k: max(-1.5, min(1.5, v)) for k, v in finger_qpos.items()}

    sim = SimulationContext(SimulationCfg(dt=1.0/60.0, gravity=(0.0, 0.0, 0.0)))
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light",
                                                  sim_utils.DomeLightCfg(intensity=1500.0))

    # Both USDs spawned at identity orientation, far apart
    cosmax_pos = (0.0, 0.0, 1.0)
    arm_pos    = (0.0, 5.0, 1.0)
    IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)

    cosmax_cfg = ArticulationCfg(
        prim_path="/World/cosmax",
        spawn=sim_utils.UsdFileCfg(
            usd_path=COSMAX_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=cosmax_pos, rot=IDENTITY_QUAT,
            joint_pos={k: 0.0 for k in safe_qpos.keys()},
        ),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=["rj_dg_.*"],
                                              stiffness=20.0, damping=0.5,
                                              effort_limit_sim=2.0,
                                              velocity_limit_sim=3.14)},
    )
    cosmax = Articulation(cosmax_cfg)

    PANDA_REST = {"panda_joint1": 0.0, "panda_joint2": -0.785,
                  "panda_joint3": 0.0, "panda_joint4": -2.356,
                  "panda_joint5": 0.0, "panda_joint6": 1.571,
                  "panda_joint7": 0.785}
    arm_init = {**PANDA_REST, **safe_qpos}
    arm_cfg = ArticulationCfg(
        prim_path="/World/arm",
        spawn=sim_utils.UsdFileCfg(
            usd_path=ARM_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=arm_pos, rot=IDENTITY_QUAT, joint_pos=arm_init,
        ),
        actuators={
            "panda": ImplicitActuatorCfg(joint_names_expr=["panda_joint.*"],
                                         stiffness=400.0, damping=40.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["rj_dg_.*"],
                                        stiffness=20.0, damping=0.5,
                                        effort_limit_sim=2.0,
                                        velocity_limit_sim=3.14)},
    )
    arm = Articulation(arm_cfg)
    sim.reset()

    # Set finger qpos via write_joint_state (bypasses init validation)
    dt = sim.get_physics_dt()
    cn = {n: i for i, n in enumerate(cosmax.joint_names)}
    an = {n: i for i, n in enumerate(arm.joint_names)}

    cqp = cosmax.data.default_joint_pos.clone()
    for n, v in finger_qpos.items():
        if n in cn:
            cqp[0, cn[n]] = v
    cosmax.write_joint_state_to_sim(cqp, cosmax.data.default_joint_vel.clone() * 0.0)
    cosmax.set_joint_position_target(cqp)

    aqp = arm.data.default_joint_pos.clone()
    for n, v in finger_qpos.items():
        if n in an:
            aqp[0, an[n]] = v
    arm.write_joint_state_to_sim(aqp, arm.data.default_joint_vel.clone() * 0.0)
    arm.set_joint_position_target(aqp)
    arm.write_data_to_sim()
    cosmax.write_data_to_sim()

    for _ in range(int(0.3 / dt)):
        cosmax.set_joint_position_target(cqp)
        arm.set_joint_position_target(aqp)
        cosmax.write_data_to_sim(); arm.write_data_to_sim()
        sim.step()
        cosmax.update(dt); arm.update(dt)

    # Measure mount + tips for both
    cbi = {n: i for i, n in enumerate(cosmax.body_names)}
    abi = {n: i for i, n in enumerate(arm.body_names)}

    def report(name, robot, bidx, mount_name, mount_offset=None, link7_name=None):
        if mount_name and mount_name in bidx:
            mount_w = robot.data.body_pos_w[0, bidx[mount_name]].cpu().numpy()
            mount_q = robot.data.body_quat_w[0, bidx[mount_name]].cpu().numpy()
        elif link7_name and link7_name in bidx:
            link7_w = robot.data.body_pos_w[0, bidx[link7_name]].cpu().numpy()
            link7_q = robot.data.body_quat_w[0, bidx[link7_name]].cpu().numpy()
            w, x, y, z = link7_q
            R = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                 [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
            off_w = (R[0][2]*mount_offset, R[1][2]*mount_offset, R[2][2]*mount_offset)
            mount_w = (link7_w[0]+off_w[0], link7_w[1]+off_w[1], link7_w[2]+off_w[2])
            mount_q = link7_q
        else:
            print(f"  [{name}] no mount reference"); return None
        print(f"  [{name}] mount world pos  = ({mount_w[0]:+.4f},{mount_w[1]:+.4f},{mount_w[2]:+.4f})")
        print(f"  [{name}] mount world quat = ({mount_q[0]:+.4f},{mount_q[1]:+.4f},{mount_q[2]:+.4f},{mount_q[3]:+.4f})")
        w, x, y, z = mount_q
        R = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        def rotT(v):
            return (R[0][0]*v[0] + R[1][0]*v[1] + R[2][0]*v[2],
                    R[0][1]*v[0] + R[1][1]*v[1] + R[2][1]*v[2],
                    R[0][2]*v[0] + R[1][2]*v[1] + R[2][2]*v[2])
        tips = {}
        for tn, lbl in [("rl_dg_1_4","thumb"),("rl_dg_2_4","index"),
                        ("rl_dg_3_4","middle"),("rl_dg_4_4","ring"),
                        ("rl_dg_5_4","pinky")]:
            if tn not in bidx: continue
            tip_w = robot.data.body_pos_w[0, bidx[tn]].cpu().numpy()
            diff = (float(tip_w[0])-mount_w[0], float(tip_w[1])-mount_w[1], float(tip_w[2])-mount_w[2])
            local = rotT(diff)
            tips[lbl] = (tuple(float(x) for x in tip_w), local)
            print(f"  [{name}] {lbl:7s} world=({tip_w[0]:+.4f},{tip_w[1]:+.4f},{tip_w[2]:+.4f}) "
                  f"mount_local=({local[0]:+.4f},{local[1]:+.4f},{local[2]:+.4f})")
        return tips

    print("=" * 60)
    print("[diag] identity spawn — fingertips in mount frame")
    print("=" * 60)
    print(f"[diag] === COSMAX (mount=rl_dg_mount body) ===")
    cosmax_tips = report("COSMAX", cosmax, cbi, mount_name="rl_dg_mount")
    print()
    print(f"[diag] === ARM (mount synth from panda_link7 + 0.107 along link7 Z) ===")
    arm_tips = report("ARM   ", arm, abi, mount_name="rl_dg_mount",
                      mount_offset=0.107, link7_name="panda_link7")

    print()
    print("[diag] === SIDE-BY-SIDE (mount-local fingertip) ===")
    for lbl in ("thumb","index","middle","ring","pinky"):
        c = cosmax_tips.get(lbl); a = arm_tips.get(lbl) if arm_tips else None
        if not c or not a: continue
        cw, cl = c; aw, al = a
        # World-pos diff
        wdiff_mm = (((cw[0]-aw[0])**2 + (cw[1]-aw[1])**2 + (cw[2]-aw[2])**2) ** 0.5) * 1000
        # Local-pos diff (in respective mount frames)
        ldiff_mm = (((cl[0]-al[0])**2 + (cl[1]-al[1])**2 + (cl[2]-al[2])**2) ** 0.5) * 1000
        # If both mount frames have identical orientation, world diff should be
        # cosmax_pos - arm_pos magnitude (spawn offset) + tip local diff.
        spawn_diff_mm = math.sqrt((0-0)**2 + (0-5)**2 + (1-1)**2) * 1000  # 5000
        wdiff_excluding_spawn = wdiff_mm - spawn_diff_mm
        print(f"  {lbl:7s}  cosmax_local=({cl[0]:+.4f},{cl[1]:+.4f},{cl[2]:+.4f})  "
              f"arm_local=({al[0]:+.4f},{al[1]:+.4f},{al[2]:+.4f})  "
              f"local_diff={ldiff_mm:.2f}mm")


if __name__ == "__main__":
    main()
