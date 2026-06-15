#!/usr/bin/env python3
"""Diagnose: position vs orientation difference per finger body, between
cosmax USD and arm USD (with MOUNT_RPY=0 reverted).

For each finger_1 body (link_13_0/rl_dg_1_1 and rl_dg_2..5_1):
  - position in mount-local frame (3D xyz)
  - orientation in mount-local frame (quat)

Reports diffs separated. Lets us see if catch is:
  - pure position offset (mount/link xyz mismatch)
  - pure rotation (each finger's default orient differs)
  - both
"""
import os, sys
import math
from pathlib import Path

COSMAX_USD = "/home/shnoh/projects/cosmax_grasp_gen/assets/hands/dg5fm/dg5f_right_rubber_tips.usd"
ARM_USD = "/home/shnoh/projects/cosmax_panda_tesollo/outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"
NPY = "/home/shnoh/projects/cosmax_grasp_gen/outputs/synth/c11_init_reset/cube_6cm.npy"
IDX = 0


def quat_conj(q):
    w, x, y, z = q
    return (w, -x, -y, -z)


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return (w1*w2-x1*x2-y1*y2-z1*z2,
            w1*x2+x1*w2+y1*z2-z1*y2,
            w1*y2-x1*z2+y1*w2+z1*x2,
            w1*z2+x1*y2-y1*x2+z1*w2)


def quat_to_axisangle_deg(q):
    w, x, y, z = q
    w = max(-1.0, min(1.0, w))
    angle_rad = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w*w))
    if s < 1e-9:
        return (0.0, 0.0, 0.0, 0.0)  # no rotation
    ax = x/s; ay = y/s; az = z/s
    return (ax, ay, az, math.degrees(angle_rad))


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
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg

    d = np.load(NPY, allow_pickle=True)
    q = d[IDX]["qpos"]
    finger_qpos = {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")}
    safe_qpos = {k: max(-1.5, min(1.5, v)) for k, v in finger_qpos.items()}

    sim = SimulationContext(SimulationCfg(dt=1.0/60.0, gravity=(0.0, 0.0, 0.0)))
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light",
                                                  sim_utils.DomeLightCfg(intensity=1500.0))

    IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
    cosmax_cfg = ArticulationCfg(
        prim_path="/World/cosmax",
        spawn=sim_utils.UsdFileCfg(usd_path=COSMAX_USD,
                                    activate_contact_sensors=False,
                                    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0), rot=IDENTITY_QUAT,
            joint_pos={k: 0.0 for k in safe_qpos.keys()}),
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
        spawn=sim_utils.UsdFileCfg(usd_path=ARM_USD,
                                    activate_contact_sensors=False,
                                    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 5.0, 0.40), rot=IDENTITY_QUAT, joint_pos=arm_init),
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
    dt = sim.get_physics_dt()

    cqp = cosmax.data.default_joint_pos.clone()
    cn = {n: i for i, n in enumerate(cosmax.joint_names)}
    for n, v in finger_qpos.items():
        if n in cn: cqp[0, cn[n]] = v
    cosmax.write_joint_state_to_sim(cqp, cosmax.data.default_joint_vel.clone() * 0.0)
    aqp = arm.data.default_joint_pos.clone()
    an = {n: i for i, n in enumerate(arm.joint_names)}
    for n, v in finger_qpos.items():
        if n in an: aqp[0, an[n]] = v
    arm.write_joint_state_to_sim(aqp, arm.data.default_joint_vel.clone() * 0.0)
    cosmax.set_joint_position_target(cqp); arm.set_joint_position_target(aqp)
    cosmax.write_data_to_sim(); arm.write_data_to_sim()
    for _ in range(int(0.3 / dt)):
        cosmax.set_joint_position_target(cqp); arm.set_joint_position_target(aqp)
        cosmax.write_data_to_sim(); arm.write_data_to_sim()
        sim.step(); cosmax.update(dt); arm.update(dt)

    cbi = {n: i for i, n in enumerate(cosmax.body_names)}
    abi = {n: i for i, n in enumerate(arm.body_names)}

    # Body name pairs to compare (cosmax → arm)
    PAIRS = [
        ("rl_dg_1_1", "link_13_0", "thumb_1"),    # thumb base (renamed in arm)
        ("rl_dg_1_2", "rl_dg_1_2", "thumb_2"),
        ("rl_dg_1_3", "rl_dg_1_3", "thumb_3"),
        ("rl_dg_1_4", "rl_dg_1_4", "thumb_tip"),
        ("rl_dg_2_1", "rl_dg_2_1", "index_1"),
        ("rl_dg_2_4", "rl_dg_2_4", "index_tip"),
        ("rl_dg_3_1", "rl_dg_3_1", "middle_1"),
        ("rl_dg_3_4", "rl_dg_3_4", "middle_tip"),
        ("rl_dg_4_1", "rl_dg_4_1", "ring_1"),
        ("rl_dg_5_1", "rl_dg_5_1", "pinky_1"),
    ]

    # cosmax mount frame: rl_dg_mount body
    c_mount_pos = cosmax.data.body_pos_w[0, cbi["rl_dg_mount"]].cpu().numpy()
    c_mount_quat = tuple(cosmax.data.body_quat_w[0, cbi["rl_dg_mount"]].cpu().numpy().tolist())
    # arm mount frame: synth from panda_link7 + (0,0,0.107) along link7 Z
    a_link7_pos = arm.data.body_pos_w[0, abi["panda_link7"]].cpu().numpy()
    a_link7_quat = tuple(arm.data.body_quat_w[0, abi["panda_link7"]].cpu().numpy().tolist())
    w, x, y, z = a_link7_quat
    R_link7 = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
               [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
               [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]]
    off_w = (R_link7[0][2]*0.107, R_link7[1][2]*0.107, R_link7[2][2]*0.107)
    a_mount_pos = (a_link7_pos[0]+off_w[0], a_link7_pos[1]+off_w[1], a_link7_pos[2]+off_w[2])
    a_mount_quat = a_link7_quat  # identity bridge

    print(f"[diag] cosmax mount world: pos={c_mount_pos.tolist()}  quat={c_mount_quat}")
    print(f"[diag] arm    mount world: pos={a_mount_pos}  quat={a_mount_quat}")

    def to_mount_local(pos_w, quat_w, m_pos, m_quat):
        """Convert world pos & quat to mount-local."""
        # pos in mount frame
        w_, x_, y_, z_ = m_quat
        # R_mount^T
        R = [[1-2*(y_*y_+z_*z_), 2*(x_*y_-z_*w_), 2*(x_*z_+y_*w_)],
             [2*(x_*y_+z_*w_), 1-2*(x_*x_+z_*z_), 2*(y_*z_-x_*w_)],
             [2*(x_*z_-y_*w_), 2*(y_*z_+x_*w_), 1-2*(x_*x_+y_*y_)]]
        diff = (pos_w[0]-m_pos[0], pos_w[1]-m_pos[1], pos_w[2]-m_pos[2])
        local_pos = (R[0][0]*diff[0]+R[1][0]*diff[1]+R[2][0]*diff[2],
                     R[0][1]*diff[0]+R[1][1]*diff[1]+R[2][1]*diff[2],
                     R[0][2]*diff[0]+R[1][2]*diff[1]+R[2][2]*diff[2])
        # quat in mount frame: q_mount^-1 * q_w
        local_quat = quat_mul(quat_conj(m_quat), quat_w)
        return local_pos, local_quat

    print()
    print("=" * 80)
    print(f"{'body':12s} {'pos_diff(mm)':14s}  {'cosmax_quat':30s}  {'arm_quat':30s}  {'q_diff_axis_angle (deg)'}")
    print("=" * 80)
    for c_name, a_name, label in PAIRS:
        if c_name not in cbi or a_name not in abi:
            print(f"  {label:12s} MISSING")
            continue
        c_pos = cosmax.data.body_pos_w[0, cbi[c_name]].cpu().numpy()
        c_q = tuple(cosmax.data.body_quat_w[0, cbi[c_name]].cpu().numpy().tolist())
        a_pos = arm.data.body_pos_w[0, abi[a_name]].cpu().numpy()
        a_q = tuple(arm.data.body_quat_w[0, abi[a_name]].cpu().numpy().tolist())
        c_pl, c_ql = to_mount_local(c_pos.tolist(), c_q, c_mount_pos.tolist(), c_mount_quat)
        a_pl, a_ql = to_mount_local(a_pos.tolist(), a_q, list(a_mount_pos), a_mount_quat)
        # pos diff
        pdiff = math.sqrt((c_pl[0]-a_pl[0])**2 + (c_pl[1]-a_pl[1])**2 + (c_pl[2]-a_pl[2])**2) * 1000.0
        # quat diff: a_local_to_c_local = c_ql * a_ql^-1
        qdiff = quat_mul(c_ql, quat_conj(a_ql))
        ax, ay, az, angle = quat_to_axisangle_deg(qdiff)
        c_qs = f"({c_ql[0]:+.3f},{c_ql[1]:+.3f},{c_ql[2]:+.3f},{c_ql[3]:+.3f})"
        a_qs = f"({a_ql[0]:+.3f},{a_ql[1]:+.3f},{a_ql[2]:+.3f},{a_ql[3]:+.3f})"
        print(f"  {label:12s} {pdiff:8.2f} mm   {c_qs}  {a_qs}  axis=({ax:+.2f},{ay:+.2f},{az:+.2f}) angle={angle:.1f}°")


if __name__ == "__main__":
    main()
