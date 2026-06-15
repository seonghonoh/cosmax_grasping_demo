#!/usr/bin/env python3
"""Forward-kinematics comparison: cosmax floating-hand USD vs our arm USD.

Spawns each of:
  - cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd
  - outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd  (Panda + hand merged)

Forces:
  - wrist (rl_dg_mount) at the c11 idx 0 grasp pose (cube-frame transform)
  - finger qpos at c11 idx 0 j_target
  - cube at (0.45, 0, 0.53) (axis-aligned, same as Step 4 scene)

Then measures fingertip body world position, converts to cube-local frame,
and reports min gap to cube surface. If FK is identical the two should
agree within ~mm. A 13+mm divergence implicates the URDF-route conversion
(arm USD) vs direct USD conversion (cosmax) at the hand link transforms.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

COSMAX_USD = "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd"
ARM_USD = "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"
NPY = "/home/shnoh/projects/cosmax_grasp_gen/outputs/synth/c11_init_reset/cube_6cm.npy"
IDX = 0

CUBE_POS_W = (0.45, 0.0, 0.53)
CUBE_HALF = 0.03
WRIST_OFFSET_LINK7 = (0.0, 0.0, 0.107)  # for arm USD


def _euler_sxyz_to_quat_wxyz(rx, ry, rz):
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    qx = (cx, sx, 0.0, 0.0)
    qy = (cy, 0.0, sy, 0.0)
    qz = (cz, 0.0, 0.0, sz)
    def mul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return (w1*w2-x1*x2-y1*y2-z1*z2,
                w1*x2+x1*w2+y1*z2-z1*y2,
                w1*y2-x1*z2+y1*w2+z1*x2,
                w1*z2+x1*y2-y1*x2+z1*w2)
    return mul(mul(qz, qy), qx)


def _load_grasp():
    import numpy as np
    d = np.load(NPY, allow_pickle=True)
    e = d[IDX]
    q = e["qpos"]
    return {
        "wrist_pos_cube": (q["WRJTx"], q["WRJTy"], q["WRJTz"]),
        "wrist_euler": (q["WRJRx"], q["WRJRy"], q["WRJRz"]),
        "finger_qpos": {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")},
    }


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
        threading.Thread(target=lambda: (time.sleep(8.0), os._exit(0 if err is None else 1)),
                         daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


def _measure_tips(robot, name_to_bidx, finger_names, label, mount_name="rl_dg_mount"):
    """For each fingertip, print world pos and pos in wrist(rl_dg_mount) frame.
    Comparing tip-in-wrist-frame across two USDs isolates FK differences from
    wrist-placement differences."""
    results = {}
    if mount_name in name_to_bidx:
        mount_w = robot.data.body_pos_w[0, name_to_bidx[mount_name]].cpu().numpy()
        mount_q = robot.data.body_quat_w[0, name_to_bidx[mount_name]].cpu().numpy()  # wxyz
        print(f"  [{label}] mount({mount_name}) world pos = "
              f"({mount_w[0]:+.4f},{mount_w[1]:+.4f},{mount_w[2]:+.4f})")
        print(f"  [{label}] mount({mount_name}) world quat = "
              f"({mount_q[0]:+.4f},{mount_q[1]:+.4f},{mount_q[2]:+.4f},{mount_q[3]:+.4f})")
    else:
        print(f"  [{label}] WARN mount '{mount_name}' not in body_names — "
              f"using world frame instead")
        mount_w = (0.0, 0.0, 0.0)
        mount_q = (1.0, 0.0, 0.0, 0.0)
    # Rotation matrix from mount quat (wxyz)
    w, x, y, z = mount_q
    R = [
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),     1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),     2*(y*z+x*w),   1-2*(x*x+y*y)],
    ]
    def rotT(v):  # R^T @ v
        return (R[0][0]*v[0] + R[1][0]*v[1] + R[2][0]*v[2],
                R[0][1]*v[0] + R[1][1]*v[1] + R[2][1]*v[2],
                R[0][2]*v[0] + R[1][2]*v[1] + R[2][2]*v[2])
    for tip_name, lbl in finger_names.items():
        if tip_name not in name_to_bidx:
            print(f"  [{label}] WARN {tip_name} not in body_names")
            continue
        tip_w = robot.data.body_pos_w[0, name_to_bidx[tip_name]].cpu().numpy()
        diff = (float(tip_w[0]) - mount_w[0],
                float(tip_w[1]) - mount_w[1],
                float(tip_w[2]) - mount_w[2])
        local_in_wrist = rotT(diff)
        results[lbl] = local_in_wrist
        print(f"  [{label}] {lbl:7s} world=({tip_w[0]:+.4f},{tip_w[1]:+.4f},{tip_w[2]:+.4f}) "
              f"in_wrist_frame=({local_in_wrist[0]:+.4f},{local_in_wrist[1]:+.4f},{local_in_wrist[2]:+.4f})")
    return results


def _run():
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg

    grasp = _load_grasp()
    wrist_quat_wxyz = _euler_sxyz_to_quat_wxyz(*grasp["wrist_euler"])
    wrist_pos_w = (
        CUBE_POS_W[0] + grasp["wrist_pos_cube"][0],
        CUBE_POS_W[1] + grasp["wrist_pos_cube"][1],
        CUBE_POS_W[2] + grasp["wrist_pos_cube"][2],
    )
    print(f"[diag] c11 idx 0 grasp:")
    print(f"  wrist_pos_cube = {grasp['wrist_pos_cube']}")
    print(f"  wrist_euler    = {grasp['wrist_euler']}")
    print(f"  wrist_quat_wxyz = {wrist_quat_wxyz}")
    print(f"  cube world     = {CUBE_POS_W}")
    print(f"  wrist target world = {wrist_pos_w}")

    sim_cfg = SimulationCfg(dt=1.0/60.0, gravity=(0.0, 0.0, 0.0))
    sim = SimulationContext(sim_cfg)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light",
                                                  sim_utils.DomeLightCfg(intensity=1500.0))

    finger_tip_names = {
        "rl_dg_1_4": "thumb", "rl_dg_2_4": "index", "rl_dg_3_4": "middle",
        "rl_dg_4_4": "ring",  "rl_dg_5_4": "pinky",
    }

    # ------------ COSMAX floating hand USD ------------
    print()
    print("=" * 60)
    print("[diag] COSMAX floating-hand USD")
    print("=" * 60)
    # cosmax USD joint limits differ slightly from the mesh URDF — clamp
    # init values to plausible bounds. We will then re-apply true qpos via
    # write_joint_state_to_sim (which bypasses init validation).
    safe_qpos = {k: max(-1.5, min(1.5, v)) for k, v in grasp["finger_qpos"].items()}
    cosmax_cfg = ArticulationCfg(
        prim_path="/World/cosmax_hand",
        spawn=sim_utils.UsdFileCfg(
            usd_path=COSMAX_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=wrist_pos_w,
            rot=wrist_quat_wxyz,
            joint_pos={k: 0.0 for k in safe_qpos.keys()},  # zeros first
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["rj_dg_.*"],
                stiffness=20.0, damping=0.5,
                effort_limit_sim=2.0, velocity_limit_sim=3.14),
        },
    )
    cosmax_hand = Articulation(cosmax_cfg)

    # Spawn arm USD too (away from cosmax) BEFORE reset
    PANDA_REST_POSE = {
        "panda_joint1":  0.000, "panda_joint2": -0.785,
        "panda_joint3":  0.000, "panda_joint4": -2.356,
        "panda_joint5":  0.000, "panda_joint6":  1.571,
        "panda_joint7":  0.785,
    }
    arm_init_qpos = {**PANDA_REST_POSE, **safe_qpos}
    arm_cfg = ArticulationCfg(
        prim_path="/World/arm",
        spawn=sim_utils.UsdFileCfg(
            usd_path=ARM_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 2.0, 0.40),  # 2m away
            joint_pos=arm_init_qpos,
        ),
        actuators={
            "panda": ImplicitActuatorCfg(joint_names_expr=["panda_joint.*"],
                                         stiffness=400.0, damping=40.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["rj_dg_.*"],
                                        stiffness=20.0, damping=0.5,
                                        effort_limit_sim=2.0,
                                        velocity_limit_sim=3.14),
        },
    )
    arm_robot = Articulation(arm_cfg)

    sim.reset()
    dt = sim.get_physics_dt()
    cosmax_name_to_jidx = {n: i for i, n in enumerate(cosmax_hand.joint_names)}
    cosmax_name_to_bidx = {n: i for i, n in enumerate(cosmax_hand.body_names)}
    print(f"[diag] cosmax joints({len(cosmax_hand.joint_names)}): {cosmax_hand.joint_names}")
    print(f"[diag] cosmax bodies({len(cosmax_hand.body_names)}): {cosmax_hand.body_names}")

    # Hard-set fingers to j_target via write_joint_state, hold via PD target.
    cosmax_init = cosmax_hand.data.default_joint_pos.clone()
    for n, v in grasp["finger_qpos"].items():
        if n in cosmax_name_to_jidx:
            cosmax_init[0, cosmax_name_to_jidx[n]] = v
    cosmax_hand.write_joint_state_to_sim(
        cosmax_init, cosmax_hand.data.default_joint_vel.clone() * 0.0)
    cosmax_hand.set_joint_position_target(cosmax_init)
    cosmax_hand.write_data_to_sim()
    # Few settle steps with gravity off — should hold exact pose
    for _ in range(int(0.3 / dt)):
        cosmax_hand.set_joint_position_target(cosmax_init)
        cosmax_hand.write_data_to_sim()
        sim.step()
        cosmax_hand.update(dt)

    # Verify wrist actually landed where requested
    root_pose_w = cosmax_hand.data.root_pose_w[0].cpu().numpy()
    print(f"[diag] cosmax root world pos  = ({root_pose_w[0]:+.4f},{root_pose_w[1]:+.4f},{root_pose_w[2]:+.4f})")
    print(f"[diag] cosmax root world quat = ({root_pose_w[3]:+.4f},{root_pose_w[4]:+.4f},{root_pose_w[5]:+.4f},{root_pose_w[6]:+.4f})")
    pos_err = ((root_pose_w[0]-wrist_pos_w[0])**2 + (root_pose_w[1]-wrist_pos_w[1])**2 +
               (root_pose_w[2]-wrist_pos_w[2])**2) ** 0.5
    print(f"[diag] cosmax wrist-target pos err = {pos_err*1000:.2f} mm")

    print(f"[diag] === cosmax fingertip world positions ===")
    cosmax_results = _measure_tips(cosmax_hand, cosmax_name_to_bidx,
                                   finger_tip_names, "COSMAX")

    # ------------ ARM USD measurement ------------
    print()
    print("=" * 60)
    print("[diag] ARM USD (Panda + Tesollo merged)")
    print("=" * 60)
    arm_name_to_jidx = {n: i for i, n in enumerate(arm_robot.joint_names)}
    arm_name_to_bidx = {n: i for i, n in enumerate(arm_robot.body_names)}
    print(f"[diag] arm bodies({len(arm_robot.body_names)}): {arm_robot.body_names}")

    # Set arm finger qpos to grasp's finger_qpos (no clamp needed; mesh URDF has wider limits)
    arm_init_qp = arm_robot.data.default_joint_pos.clone()
    for n, v in grasp["finger_qpos"].items():
        if n in arm_name_to_jidx:
            arm_init_qp[0, arm_name_to_jidx[n]] = v
    arm_robot.write_joint_state_to_sim(arm_init_qp,
                                       arm_robot.data.default_joint_vel.clone() * 0.0)
    arm_robot.set_joint_position_target(arm_init_qp)
    arm_robot.write_data_to_sim()
    for _ in range(int(0.3 / dt)):
        arm_robot.set_joint_position_target(arm_init_qp)
        arm_robot.write_data_to_sim()
        sim.step()
        arm_robot.update(dt)
        cosmax_hand.update(dt)  # keep cosmax stable too

    print(f"[diag] === arm fingertip world positions ===")
    # arm doesn't have rl_dg_mount as a separate body (merged into panda_link7).
    # Use panda_link7 + offset (0,0,0.107) as the wrist frame origin.
    if "rl_dg_mount" in arm_name_to_bidx:
        arm_results = _measure_tips(arm_robot, arm_name_to_bidx,
                                    finger_tip_names, "ARM   ",
                                    mount_name="rl_dg_mount")
    else:
        # Synthesize mount frame from panda_link7 + (0,0,0.107) in link7 local
        link7_id = arm_name_to_bidx["panda_link7"]
        link7_w = arm_robot.data.body_pos_w[0, link7_id].cpu().numpy()
        link7_q = arm_robot.data.body_quat_w[0, link7_id].cpu().numpy()  # wxyz
        # rotate (0,0,0.107) by link7_q
        w, x, y, z = link7_q
        R = [
            [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
            [2*(x*y+z*w),     1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w),     2*(y*z+x*w),   1-2*(x*x+y*y)],
        ]
        off_w = (R[0][2]*0.107, R[1][2]*0.107, R[2][2]*0.107)
        mount_w = (link7_w[0]+off_w[0], link7_w[1]+off_w[1], link7_w[2]+off_w[2])
        # mount quat == link7 quat (identity bridge)
        mount_q = link7_q
        print(f"  [ARM   ] mount (synth from panda_link7+offset) world pos = "
              f"({mount_w[0]:+.4f},{mount_w[1]:+.4f},{mount_w[2]:+.4f})")
        # Compute fingertip in mount frame manually
        def rotT(v):
            return (R[0][0]*v[0] + R[1][0]*v[1] + R[2][0]*v[2],
                    R[0][1]*v[0] + R[1][1]*v[1] + R[2][1]*v[2],
                    R[0][2]*v[0] + R[1][2]*v[1] + R[2][2]*v[2])
        arm_results = {}
        for tip_name, lbl in finger_tip_names.items():
            if tip_name not in arm_name_to_bidx:
                continue
            tip_w = arm_robot.data.body_pos_w[0, arm_name_to_bidx[tip_name]].cpu().numpy()
            diff = (float(tip_w[0]) - mount_w[0],
                    float(tip_w[1]) - mount_w[1],
                    float(tip_w[2]) - mount_w[2])
            local_in_wrist = rotT(diff)
            arm_results[lbl] = local_in_wrist
            print(f"  [ARM   ] {lbl:7s} world=({tip_w[0]:+.4f},{tip_w[1]:+.4f},{tip_w[2]:+.4f}) "
                  f"in_wrist_frame=({local_in_wrist[0]:+.4f},{local_in_wrist[1]:+.4f},{local_in_wrist[2]:+.4f})")

    # ----- Side-by-side comparison in wrist frame -----
    print()
    print("[diag] === SIDE-BY-SIDE fingertip in wrist(rl_dg_mount) frame ===")
    print(f"  {'finger':7s}  {'cosmax(m)':28s}  {'arm(m)':28s}  {'diff(mm)':s}")
    for lbl in ("thumb", "index", "middle", "ring", "pinky"):
        c = cosmax_results.get(lbl)
        a = arm_results.get(lbl)
        if c is None or a is None:
            print(f"  {lbl:7s}  missing")
            continue
        diff_mm = (((c[0]-a[0])**2 + (c[1]-a[1])**2 + (c[2]-a[2])**2) ** 0.5) * 1000.0
        cs = f"({c[0]:+.4f},{c[1]:+.4f},{c[2]:+.4f})"
        as_ = f"({a[0]:+.4f},{a[1]:+.4f},{a[2]:+.4f})"
        print(f"  {lbl:7s}  {cs:28s}  {as_:28s}  {diff_mm:.2f} mm")


if __name__ == "__main__":
    main()
