#!/usr/bin/env python3
"""
Step 4 — c2_lift-style sequence on the arm:
  Phase 0  settle cube on table (1.0 s)
  Phase 1  pre-grasp:  IK wrist to (grasp_pos + 0.15 * +Z_world), fingers OPEN
  Phase 2  descend:    IK wrist to grasp_pos, fingers slowly close j_open -> j_target
  Phase 3  squeeze:    fingers j_target -> q_grip (= j_target + curl * grip_offset
                       on contact joints, c2_lift convention)
  Phase 4  lift:       IK wrist +0.15 m in world Z, fingers stay at q_grip

The cosmax c2_lift mechanism is reused unchanged:
  - contact joints from entry["contact_point_indices"] -> links -> fingers
  - EFFORT_JOINTS = rj_dg_{F}_{2,3,4}  (J=1 = abduction, not curl)
  - URDF_CURL_SIGN parsed from joint limits (one-sided limits define sign)
  - grip_offset 0.15 rad applied to contact joints only

Run:
  python scripts/step4_lift.py --idx 90 [--no_lift]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COSMAX_GRASP_GEN_ROOT = REPO_ROOT / "cosmax_grasp_gen"
EXAMPLES_ROOT = REPO_ROOT / "examples"

# Reuse Step 2/3 scene constants
ROBOT_BASE_SIZE = (0.40, 0.40, 0.40)
ROBOT_BASE_CENTER = (0.0, 0.0, 0.20)
PANDA_MOUNT_Z = 0.40

TABLE_SIZE = (0.80, 1.20, 0.50)
TABLE_CENTER = (0.70, 0.0, 0.25)
TABLE_TOP_Z = 0.50

CUBE_SIZE = 0.06
CUBE_INIT_XYZ = (0.45, 0.0, TABLE_TOP_Z + 0.06)

PANDA_REST_POSE = {
    "panda_joint1":  0.000,
    "panda_joint2": -0.785,
    "panda_joint3":  0.000,
    "panda_joint4": -2.356,
    "panda_joint5":  0.000,
    "panda_joint6":  1.571,
    "panda_joint7":  0.785,
}
WRIST_OFFSET_LINK7 = (0.0, 0.0, 0.107)

COSMAX_C11_NPY = str(EXAMPLES_ROOT / "grasp_pools/cube_6cm.npy")
DG5FM_URDF = str(COSMAX_GRASP_GEN_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_mesh.urdf")
DG5FM_CANDS = str(COSMAX_GRASP_GEN_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json")


# Phase durations — wrist-finishes-first per c2_lift convention.
# v2 (run4 diagnosed as catch not wedge — fingers were closing while wrist
# was still 8mm away → contacted air, then cube fell into the gap during
# lift). Separated descend (wrist only) from close (after wrist parks).
PHASE_DURATIONS = {
    "settle":   1.0,
    "pre":      2.5,
    "descend":  2.0,   # wrist descends to grasp; fingers stay OPEN
    "close":    1.5,   # wrist parked; fingers ramp j_open -> j_target
    "squeeze":  0.8,
    "lift":     2.5,
}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=90)
    ap.add_argument("--npy", type=str, default=COSMAX_C11_NPY)
    ap.add_argument("--grip_offset", type=float, default=0.15)
    ap.add_argument("--pre_grasp_offset", type=float, default=0.15,
                    help="world +Z distance from grasp_pos for pre-grasp waypoint")
    ap.add_argument("--lift_height", type=float, default=0.15,
                    help="world +Z distance to lift after grasp")
    ap.add_argument("--no_lift", action="store_true",
                    help="stop after squeeze; skip lift phase (verify grasp pose only)")
    ap.add_argument("--force_wrist", action="store_true",
                    help="DIAGNOSTIC: after Phase 2 IK, write the IK-output "
                         "Panda joint values directly via write_joint_state_to_sim "
                         "(bypass PD), forcing wrist to ~0mm precision. Use to "
                         "test whether finger gap is caused by wrist residual.")
    ap.add_argument("--hold_seconds", type=float, default=20.0)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher({"headless": False})
    simulation_app = app_launcher.app

    err = None
    try:
        _run(args, simulation_app)
    except BaseException as e:  # noqa: BLE001
        import traceback
        err = e
        sys.stderr.write("[step4] _run raised — full traceback below:\n")
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        import threading, time
        def _watchdog():
            time.sleep(8.0)
            sys.stderr.write("[step4] watchdog: shutdown >8s, force exit\n")
            os._exit(0 if err is None else 1)
        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            simulation_app.close()
        except BaseException:
            pass
        os._exit(0 if err is None else 1)


def _euler_sxyz_to_quat_wxyz(rx, ry, rz):
    # Same as step3 (corrected): extrinsic XYZ -> q = qz * qy * qx.
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    qx = (cx, sx, 0.0, 0.0)
    qy = (cy, 0.0, sy, 0.0)
    qz = (cz, 0.0, 0.0, sz)
    def mul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    return mul(mul(qz, qy), qx)


def _load_grasp(npy_path, idx):
    import numpy as np
    data = np.load(npy_path, allow_pickle=True)
    entry = data[idx]
    q = entry["qpos"]
    return {
        "wrist_pos_cube": (q["WRJTx"], q["WRJTy"], q["WRJTz"]),
        "wrist_euler_sxyz": (q["WRJRx"], q["WRJRy"], q["WRJRz"]),
        "finger_qpos": {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")},
        "cpi": list(entry["contact_point_indices"]),
        "E_fc": float(entry.get("E_fc", -1.0)),
        "E_dis": float(entry.get("E_dis", -1.0)),
    }


def _build_contact_set(cpi):
    """cosmax c2_lift convention: cpi -> link -> finger index (0..4)."""
    with open(DG5FM_CANDS) as f:
        cands = json.load(f)
    idx_to_link = []
    for link, pts in cands.items():
        idx_to_link.extend([link] * len(pts))

    contact_set = set()
    for cand_idx in cpi:
        link = idx_to_link[int(cand_idx)]
        if (link.startswith("rl_dg_") and len(link) > 6
                and link[6].isdigit()):
            f = int(link[6])
            if 1 <= f <= 5:
                contact_set.add(f - 1)
    return contact_set


def _parse_curl_signs():
    """Per c2_lift: URDF limits define curl-in direction sign.

    For rj_dg_{F}_{J} with J in {2,3,4} (EFFORT_JOINTS = inner curl joints).
    """
    tree = ET.parse(DG5FM_URDF)
    joint_meta = {}
    for j in tree.findall("joint"):
        if j.attrib.get("type") not in ("revolute", "continuous"):
            continue
        name = j.attrib["name"]
        lim = j.find("limit")
        lo = float(lim.attrib["lower"]) if lim is not None and "lower" in lim.attrib else None
        hi = float(lim.attrib["upper"]) if lim is not None and "upper" in lim.attrib else None
        joint_meta[name] = (lo, hi)
    signs = {}
    for F in (1, 2, 3, 4, 5):
        for J in (2, 3, 4):
            jn = f"rj_dg_{F}_{J}"
            lo, hi = joint_meta.get(jn, (None, None))
            if lo is None or hi is None:
                signs[jn] = +1
                continue
            tol = 1e-3
            if abs(lo) < tol and hi > tol:
                signs[jn] = +1
            elif abs(hi) < tol and lo < -tol:
                signs[jn] = -1
            else:
                signs[jn] = +1
    return signs


def _run(args, simulation_app):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils.math import subtract_frame_transforms, quat_apply

    proj = Path(__file__).resolve().parent.parent
    # Reverted to the URDF-route rubber-tip USD (run9 build) after USD
    # composition (run11) caused arm/hand to vibrate — articulation didn't
    # consolidate cleanly across reference boundaries. The thumb 11mm FK
    # mismatch is being addressed by a more rigorous diag (same-orientation
    # spawn for both USDs).
    usd_path = proj / "outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"

    grasp = _load_grasp(args.npy, args.idx)
    contact_set = _build_contact_set(grasp["cpi"])
    curl_signs = _parse_curl_signs()

    finger_labels = ["thumb", "index", "middle", "ring", "pinky"]
    print(f"[step4] idx={args.idx} E_fc={grasp['E_fc']:.3f} E_dis={grasp['E_dis']:.4f}")
    print(f"[step4] cpi={grasp['cpi']}  contact fingers={[finger_labels[f] for f in sorted(contact_set)]}")

    # ----- scene -----
    sim_cfg = SimulationCfg(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((1.0, -1.0, 0.95), (0.45, 0.0, 0.55))
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light",
                                                  sim_utils.DomeLightCfg(intensity=1500.0))
    base_cfg = sim_utils.CuboidCfg(
        size=ROBOT_BASE_SIZE, rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.45)))
    base_cfg.func("/World/RobotBase", base_cfg, translation=ROBOT_BASE_CENTER)
    table_cfg = sim_utils.CuboidCfg(
        size=TABLE_SIZE, rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.30)))
    table_cfg.func("/World/Table", table_cfg, translation=TABLE_CENTER)
    cube_cfg = RigidObjectCfg(
        prim_path="/World/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.2))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_INIT_XYZ))
    cube = RigidObject(cube_cfg)

    # Contact sensor on all 5 fingertip bodies — reads PhysX-calculated
    # contact forces between fingertips and any other collider (cube/table).
    # This is the authoritative answer to "did finger touch cube?", not an
    # AABB/offset estimate.
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    finger_contact_cfg = ContactSensorCfg(
        prim_path="/World/Robot/rl_dg_[1-5]_4",
        update_period=0.0,
        history_length=3,
        filter_prim_paths_expr=["/World/Cube"],  # only report cube contact
    )
    finger_contacts = ContactSensor(finger_contact_cfg)

    art_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, PANDA_MOUNT_Z), joint_pos=PANDA_REST_POSE),
        actuators={
            "panda": ImplicitActuatorCfg(joint_names_expr=["panda_joint.*"],
                                         stiffness=400.0, damping=40.0),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["rj_dg_.*"],
                # Verified in cosmax_grasp_gen/envs/dg5fm: stiffness=20 /
                # damping=0.5 is the IK-friendly, transfer-defensible setpoint.
                stiffness=20.0,
                damping=0.5,
                # effort_limit_sim = motor stall × 1.0 = 2.0 Nm (Tesollo spec
                # stall, transfer-safe upper bound). 7.5 was the cosmax
                # default but was spec-out fake (stall × 3.75); not used.
                # Verified at c11 idx 0 in cosmax_grasp_gen/outputs/lift/
                # c11_idx0_t20: 2.0 Nm forms a real thumb+middle wedge.
                effort_limit_sim=2.0,
                velocity_limit_sim=3.14)})
    robot = Articulation(art_cfg)

    # per-body gravity: arm OFF, hand ON
    import omni.usd as _ous
    from pxr import PhysxSchema as _PxS, UsdPhysics as _UPh
    _stage = _ous.get_context().get_stage()
    for prim in _stage.Traverse():
        ppath = str(prim.GetPath())
        if not ppath.startswith("/World/Robot/"):
            continue
        if not prim.HasAPI(_UPh.RigidBodyAPI):
            continue
        bname = ppath.split("/")[-1]
        _PxS.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(
            bname.startswith("panda_link"))

    sim.reset()
    dt = sim.get_physics_dt()
    name_to_jidx = {n: i for i, n in enumerate(robot.joint_names)}
    name_to_bidx = {n: i for i, n in enumerate(robot.body_names)}
    panda_joint_ids = [name_to_jidx[f"panda_joint{i}"] for i in range(1, 8)]
    finger_joint_names = [n for n in robot.joint_names if n.startswith("rj_dg_")]
    finger_joint_ids = [name_to_jidx[n] for n in finger_joint_names]
    ee_body_id = name_to_bidx["panda_link7"]
    ee_jacobi_idx = ee_body_id - 1

    # ----- init: panda at rest, fingers OPEN (zeros) -----
    init_pos = robot.data.default_joint_pos.clone()
    for fid in finger_joint_ids:
        init_pos[0, fid] = 0.0
    robot.write_joint_state_to_sim(init_pos, robot.data.default_joint_vel.clone())
    cur_target = init_pos.clone()
    robot.set_joint_position_target(cur_target)
    robot.write_data_to_sim()

    # ----- Phase 0: settle cube -----
    _run_phase(robot, cube, sim, dt, PHASE_DURATIONS["settle"],
               panda_targets=None, hand_targets=cur_target[:, finger_joint_ids].clone(),
               panda_joint_ids=panda_joint_ids, finger_joint_ids=finger_joint_ids,
               label="0:settle")
    cube_pos_w = cube.data.root_pos_w[0].cpu().numpy()
    print(f"[step4] cube rest pos = ({cube_pos_w[0]:.4f}, {cube_pos_w[1]:.4f}, "
          f"{cube_pos_w[2]:.4f})")

    # ----- compute targets -----
    wx, wy, wz = grasp["wrist_pos_cube"]
    grasp_pos_w = (float(cube_pos_w[0]) + wx,
                   float(cube_pos_w[1]) + wy,
                   float(cube_pos_w[2]) + wz)
    grasp_quat_w = _euler_sxyz_to_quat_wxyz(*grasp["wrist_euler_sxyz"])
    pre_pos_w = (grasp_pos_w[0], grasp_pos_w[1], grasp_pos_w[2] + args.pre_grasp_offset)
    lift_pos_w = (grasp_pos_w[0], grasp_pos_w[1], grasp_pos_w[2] + args.lift_height)
    print(f"[step4] pre-grasp target = {pre_pos_w}")
    print(f"[step4] grasp     target = {grasp_pos_w}")
    print(f"[step4] lift      target = {lift_pos_w}")

    # j_target = synth qpos for all hand joints
    j_target = cur_target.clone()
    for jn, val in grasp["finger_qpos"].items():
        if jn in name_to_jidx:
            j_target[0, name_to_jidx[jn]] = val
    # q_grip = j_target + curl_sign * grip_offset on EFFORT_JOINTS of contact fingers
    q_grip = j_target.clone()
    contact_joint_names = []
    for f in sorted(contact_set):
        for J in (2, 3, 4):
            jn = f"rj_dg_{f+1}_{J}"
            if jn in name_to_jidx:
                contact_joint_names.append(jn)
                q_grip[0, name_to_jidx[jn]] = (j_target[0, name_to_jidx[jn]]
                                               + curl_signs[jn] * args.grip_offset)
    print(f"[step4] contact_joint_names ({len(contact_joint_names)}): {contact_joint_names}")

    # Configure IK
    import torch as _t
    WRIST_OFFSET = _t.tensor([list(WRIST_OFFSET_LINK7)], device=sim.device, dtype=_t.float32)
    grasp_quat_t = _t.tensor([list(grasp_quat_w)], device=sim.device, dtype=_t.float32)
    ik_cfg = DifferentialIKControllerCfg(command_type="pose",
                                         use_relative_mode=False, ik_method="dls")
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)

    def _set_ik_target(wrist_pos_w_tuple):
        wp = _t.tensor([list(wrist_pos_w_tuple)], device=sim.device, dtype=_t.float32)
        offset_w = quat_apply(grasp_quat_t, WRIST_OFFSET)
        link7_target_pos = wp - offset_w
        root_pose_w = robot.data.root_pose_w
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], link7_target_pos, grasp_quat_t)
        ik.set_command(_t.cat([target_pos_b, target_quat_b], dim=-1))
        return wp

    # ----- Phase 1: pre-grasp (IK), fingers stay open -----
    print(f"[step4] === Phase 1: pre-grasp waypoint ===")
    wrist_target_t = _set_ik_target(pre_pos_w)
    hand_open = j_target.clone(); hand_open[0, finger_joint_ids] = 0.0
    _run_ik_phase(robot, cube, sim, dt, PHASE_DURATIONS["pre"],
                  ik=ik, ee_body_id=ee_body_id, ee_jacobi_idx=ee_jacobi_idx,
                  panda_joint_ids=panda_joint_ids,
                  finger_joint_ids=finger_joint_ids,
                  finger_target=hand_open[:, finger_joint_ids].clone(),
                  wrist_offset=WRIST_OFFSET, wrist_target_w=wrist_target_t,
                  label="1:pre")

    # ----- Phase 2: wrist-only descend (fingers stay OPEN — c2_lift order) -----
    print(f"[step4] === Phase 2: wrist descend (fingers OPEN) ===")
    wrist_target_t = _set_ik_target(grasp_pos_w)
    open_vec = _t.zeros((1, len(finger_joint_ids)), device=sim.device, dtype=_t.float32)
    j_target_fingers = j_target[:, finger_joint_ids].clone()
    _run_ik_phase(robot, cube, sim, dt, PHASE_DURATIONS["descend"],
                  ik=ik, ee_body_id=ee_body_id, ee_jacobi_idx=ee_jacobi_idx,
                  panda_joint_ids=panda_joint_ids,
                  finger_joint_ids=finger_joint_ids,
                  finger_target=open_vec.clone(),
                  wrist_offset=WRIST_OFFSET, wrist_target_w=wrist_target_t,
                  label="2:descend")

    if args.force_wrist:
        # DIAGNOSTIC: force Panda joints to whatever the IK was commanding
        # (last set_joint_position_target value). Bypassing PD removes
        # tracking lag; wrist should land at IK's analytical target (~0 mm).
        print("[step4-diag] === force_wrist: writing Panda joints to bypass PD ===")
        cur_targets = robot.data.joint_pos_target.clone()  # shape (1, n_dof)
        cur_state = robot.data.joint_pos.clone()
        forced = cur_state.clone()
        for jid in panda_joint_ids:
            forced[0, jid] = cur_targets[0, jid]
        robot.write_joint_state_to_sim(forced, robot.data.joint_vel.clone() * 0.0)
        robot.set_joint_position_target(forced)
        robot.write_data_to_sim()
        # let physx settle 1 frame
        for _ in range(int(0.1 / dt)):
            robot.set_joint_position_target(forced)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
            cube.update(dt)
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        wrist_actual_w = ee_pose_w[:, 0:3] + quat_apply(
            ee_pose_w[:, 3:7], WRIST_OFFSET.expand(1, 3))
        err = float((wrist_actual_w[0] - wrist_target_t[0]).norm())
        # Orientation difference: wrist quat == link7 quat (fixed bridge,
        # identity rotation). Compare to grasp target quat.
        actual_quat = ee_pose_w[0, 3:7]
        target_quat = grasp_quat_t[0]
        dot = abs(float((actual_quat * target_quat).sum()))
        dot = min(1.0, max(-1.0, dot))
        ori_err_rad = 2.0 * math.acos(dot)
        ori_err_deg = math.degrees(ori_err_rad)
        print(f"[step4-diag] after force_wrist: "
              f"wrist_pos_err = {err * 1000:.2f} mm   "
              f"wrist_ori_err = {ori_err_deg:.2f} deg")
        print(f"  target_quat = {target_quat.tolist()}")
        print(f"  actual_quat = {actual_quat.tolist()}")
        # Geometric multiplier: if a finger tip is L (~0.10 m) from wrist
        # frame, a wrist orientation error θ rad causes tip displacement
        # ≈ L · sin θ. Print expected tip error from orientation alone.
        L_tip = 0.10  # rough finger-tip distance from rl_dg_mount
        tip_disp_mm = 1000.0 * L_tip * math.sin(ori_err_rad)
        print(f"  expected fingertip displacement from ori_err: "
              f"{tip_disp_mm:.1f} mm (tip L={L_tip} m × sin θ)")

    # ----- Phase 3: fingers close j_open -> j_target (wrist parked) -----
    print(f"[step4] === Phase 3: finger close (wrist parked at grasp) ===")
    if args.force_wrist:
        # Freeze Panda joints via write_joint_state each step; ramp fingers.
        _run_frozen_panda_with_finger_ramp(
            robot, cube, sim, dt, PHASE_DURATIONS["close"],
            frozen_panda_pos=forced[:, panda_joint_ids].clone(),
            panda_joint_ids=panda_joint_ids,
            finger_joint_ids=finger_joint_ids,
            finger_start=open_vec, finger_end=j_target_fingers,
            wrist_offset=WRIST_OFFSET, ee_body_id=ee_body_id,
            wrist_target_w=wrist_target_t, label="3:close(frozen)")
    else:
        _run_ik_phase_with_finger_ramp(
            robot, cube, sim, dt, PHASE_DURATIONS["close"],
            descend_dur=PHASE_DURATIONS["close"],
            ik=ik, ee_body_id=ee_body_id, ee_jacobi_idx=ee_jacobi_idx,
            panda_joint_ids=panda_joint_ids, finger_joint_ids=finger_joint_ids,
            finger_start=open_vec, finger_end=j_target_fingers,
            wrist_offset=WRIST_OFFSET, wrist_target_w=wrist_target_t,
            label="3:close")

    # ----- Phase 4 squeeze: ramp j_target -> q_grip on contact joints -----
    print(f"[step4] === Phase 4: squeeze (grip_offset {args.grip_offset:.2f}) ===")
    q_grip_fingers = q_grip[:, finger_joint_ids].clone()
    if args.force_wrist:
        _run_frozen_panda_with_finger_ramp(
            robot, cube, sim, dt, PHASE_DURATIONS["squeeze"],
            frozen_panda_pos=forced[:, panda_joint_ids].clone(),
            panda_joint_ids=panda_joint_ids,
            finger_joint_ids=finger_joint_ids,
            finger_start=j_target_fingers, finger_end=q_grip_fingers,
            wrist_offset=WRIST_OFFSET, ee_body_id=ee_body_id,
            wrist_target_w=wrist_target_t, label="4:squeeze(frozen)")
    else:
        _run_ik_phase_with_finger_ramp(
            robot, cube, sim, dt, PHASE_DURATIONS["squeeze"],
            descend_dur=PHASE_DURATIONS["squeeze"],
            ik=ik, ee_body_id=ee_body_id, ee_jacobi_idx=ee_jacobi_idx,
            panda_joint_ids=panda_joint_ids, finger_joint_ids=finger_joint_ids,
            finger_start=j_target_fingers, finger_end=q_grip_fingers,
            wrist_offset=WRIST_OFFSET, wrist_target_w=wrist_target_t,
            label="4:squeeze")

    # Print fingertip gap right after squeeze (pre-lift) for diagnostic
    _print_finger_gaps(robot, cube, name_to_bidx, label="post-squeeze")
    _print_contact_forces(finger_contacts, label="post-squeeze")

    if args.no_lift:
        _hold(robot, cube, sim, dt, args.hold_seconds,
              panda_joint_ids=panda_joint_ids, finger_joint_ids=finger_joint_ids,
              finger_target=q_grip_fingers, label="no-lift")
        return

    # ----- Phase 5: lift -----
    print(f"[step4] === Phase 5: lift (+{args.lift_height:.2f} m) ===")
    wrist_target_t = _set_ik_target(lift_pos_w)
    _run_ik_phase(robot, cube, sim, dt, PHASE_DURATIONS["lift"],
                  ik=ik, ee_body_id=ee_body_id, ee_jacobi_idx=ee_jacobi_idx,
                  panda_joint_ids=panda_joint_ids,
                  finger_joint_ids=finger_joint_ids,
                  finger_target=q_grip_fingers.clone(),
                  wrist_offset=WRIST_OFFSET, wrist_target_w=wrist_target_t,
                  label="5:lift")

    # Print fingertip gap after lift
    _print_finger_gaps(robot, cube, name_to_bidx, label="post-lift")
    _print_contact_forces(finger_contacts, label="post-lift")

    # Report: HELD?
    cube_z = float(cube.data.root_pos_w[0, 2])
    cube_lift_dz = cube_z - float(cube_pos_w[2])
    expected_lift = args.lift_height * 0.5  # at least half of attempted lift
    print(f"[step4] === lift result ===")
    print(f"  cube rest z (Phase 0) = {cube_pos_w[2]:.4f}")
    print(f"  cube final z (post-lift) = {cube_z:.4f}")
    print(f"  cube lifted by dz = {cube_lift_dz * 1000:.1f} mm "
          f"(attempted {args.lift_height * 1000:.0f} mm)")
    print(f"  VERDICT: {'HELD' if cube_lift_dz > expected_lift else 'SLIPPED'} "
          f"(threshold {expected_lift * 1000:.0f} mm)")

    _hold(robot, cube, sim, dt, args.hold_seconds,
          panda_joint_ids=panda_joint_ids, finger_joint_ids=finger_joint_ids,
          finger_target=q_grip_fingers, label="after-lift")


def _run_phase(robot, cube, sim, dt, duration, *, panda_targets, hand_targets,
               panda_joint_ids, finger_joint_ids, label):
    """No-IK phase: just hold targets."""
    steps = max(1, int(duration / dt))
    if panda_targets is None:
        panda_targets = robot.data.default_joint_pos[:, panda_joint_ids].clone()
    print(f"[step4] phase {label}  steps={steps}")
    for _ in range(steps):
        robot.set_joint_position_target(panda_targets, joint_ids=panda_joint_ids)
        robot.set_joint_position_target(hand_targets, joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)


def _run_ik_phase(robot, cube, sim, dt, duration, *, ik, ee_body_id, ee_jacobi_idx,
                  panda_joint_ids, finger_joint_ids, finger_target,
                  wrist_offset, wrist_target_w, label):
    import torch as _t
    from isaaclab.utils.math import subtract_frame_transforms, quat_apply
    steps = max(1, int(duration / dt))
    root_pose_w = robot.data.root_pose_w
    print(f"[step4] phase {label}  steps={steps}")
    last_err = None
    for step in range(steps):
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, panda_joint_ids]
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        joint_pos = robot.data.joint_pos[:, panda_joint_ids]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
        joint_pos_des = ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        robot.set_joint_position_target(joint_pos_des, joint_ids=panda_joint_ids)
        robot.set_joint_position_target(finger_target, joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
        if step % max(1, int(0.5 / dt)) == 0:
            wrist_actual = ee_pose_w[:, 0:3] + quat_apply(ee_pose_w[:, 3:7], wrist_offset)
            err = float((wrist_actual[0] - wrist_target_w[0]).norm())
            last_err = err
            print(f"[step4]   {label} t={step*dt:.2f}s wrist_err={err*1000:.1f} mm")
    if last_err is not None:
        print(f"[step4]   {label} final wrist_err = {last_err*1000:.1f} mm")


def _smootherstep(t):
    """6t^5 - 15t^4 + 10t^3. Zero velocity AND acceleration at endpoints.
    Matches cosmax c2_lift.py _smootherstep convention. Replaces linear ramp
    which gives nonzero end-velocity → momentum kick on cube at contact."""
    t = max(0.0, min(1.0, t))
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def _run_ik_phase_with_finger_ramp(robot, cube, sim, dt, duration, *, descend_dur,
                                   ik, ee_body_id, ee_jacobi_idx,
                                   panda_joint_ids, finger_joint_ids,
                                   finger_start, finger_end, wrist_offset,
                                   wrist_target_w, label):
    """IK phase where fingers ramp via smootherstep from finger_start to
    finger_end over `descend_dur` (then hold at finger_end for the remainder).
    Smootherstep matches c2_lift: zero velocity/acceleration at endpoints,
    no jerk → saturated PD settles cleanly into contact instead of
    momentum-kicking the cube on linear-ramp end."""
    import torch as _t
    from isaaclab.utils.math import subtract_frame_transforms, quat_apply
    steps = max(1, int(duration / dt))
    ramp_steps = max(1, int(descend_dur / dt))
    root_pose_w = robot.data.root_pose_w
    print(f"[step4] phase {label}  steps={steps} ramp_steps={ramp_steps} (smootherstep)")
    for step in range(steps):
        alpha = _smootherstep(step / float(ramp_steps))
        finger_target = (1.0 - alpha) * finger_start + alpha * finger_end
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, panda_joint_ids]
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        joint_pos = robot.data.joint_pos[:, panda_joint_ids]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
        joint_pos_des = ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        robot.set_joint_position_target(joint_pos_des, joint_ids=panda_joint_ids)
        robot.set_joint_position_target(finger_target, joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
        if step % max(1, int(0.5 / dt)) == 0:
            wrist_actual = ee_pose_w[:, 0:3] + quat_apply(ee_pose_w[:, 3:7], wrist_offset)
            err = float((wrist_actual[0] - wrist_target_w[0]).norm())
            print(f"[step4]   {label} t={step*dt:.2f}s wrist_err={err*1000:.1f} mm "
                  f"alpha={alpha:.2f}")


def _run_frozen_panda_with_finger_ramp(robot, cube, sim, dt, duration, *,
                                       frozen_panda_pos, panda_joint_ids,
                                       finger_joint_ids, finger_start, finger_end,
                                       wrist_offset, ee_body_id, wrist_target_w,
                                       label):
    """Hold Panda joints at frozen_panda_pos via write_joint_state each step
    (bypass PD lag, so wrist is exactly where IK math says). Fingers ramp."""
    import torch as _t
    from isaaclab.utils.math import quat_apply
    steps = max(1, int(duration / dt))
    print(f"[step4] phase {label}  steps={steps} (smootherstep)")
    for step in range(steps):
        alpha = _smootherstep(step / float(steps))
        finger_target = (1.0 - alpha) * finger_start + alpha * finger_end
        # Build full joint state: panda frozen, fingers at their actual pos
        full_pos = robot.data.joint_pos.clone()
        for i, jid in enumerate(panda_joint_ids):
            full_pos[0, jid] = frozen_panda_pos[0, i]
        full_vel = robot.data.joint_vel.clone() * 0.0
        robot.write_joint_state_to_sim(full_pos, full_vel)
        # PD target: hold panda + finger ramp
        full_target = robot.data.joint_pos_target.clone()
        for i, jid in enumerate(panda_joint_ids):
            full_target[0, jid] = frozen_panda_pos[0, i]
        for i, fid in enumerate(finger_joint_ids):
            full_target[0, fid] = finger_target[0, i]
        robot.set_joint_position_target(full_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
        if step % max(1, int(0.5 / dt)) == 0:
            ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
            wrist_actual_w = ee_pose_w[:, 0:3] + quat_apply(
                ee_pose_w[:, 3:7], wrist_offset.expand(1, 3))
            err = float((wrist_actual_w[0] - wrist_target_w[0]).norm())
            print(f"[step4]   {label} t={step*dt:.2f}s wrist_err={err*1000:.1f} mm "
                  f"alpha={alpha:.2f}")


def _print_contact_forces(finger_contacts, *, label):
    """Authoritative contact check: PhysX-computed contact force per
    fingertip body vs the cube (filtered by filter_prim_paths_expr)."""
    finger_contacts.update(0.0)
    data = finger_contacts.data
    # net forces (E, B, 3) for sensors. With filter, force_matrix is per-pair.
    # Simpler: net_forces_w[env, body, 3]
    forces = data.net_forces_w
    if forces is None:
        print(f"[step4-contact] ({label}) no force data")
        return
    # body ordering = sensor prim order (rl_dg_1_4 → rl_dg_5_4 per regex)
    finger_labels = ["thumb", "index", "middle", "ring", "pinky"]
    print(f"[step4-contact] === finger ↔ cube contact force ({label}) [PhysX, authoritative] ===")
    for i, lbl in enumerate(finger_labels):
        if i >= forces.shape[1]:
            continue
        f = forces[0, i].cpu().numpy()
        mag = float((f[0]**2 + f[1]**2 + f[2]**2) ** 0.5)
        tag = "★ TOUCHING" if mag > 0.01 else "(no contact)"
        print(f"  {lbl:7s}  F=({f[0]:+.3f}, {f[1]:+.3f}, {f[2]:+.3f}) N  |F|={mag:.3f} N  {tag}")


def _print_finger_gaps(robot, cube, name_to_bidx, *, label):
    """Measure gap from each fingertip to cube surface.

    URDF tip-link offsets (merged into _4 body via fixed joint, so the body
    origin is *inside* the actual tip mesh by 25-36 mm). Without this
    offset, gap measurements are ~25-36 mm too large — exactly the catch-
    looking gaps we'd been chasing. Confirmed by GUI observation: all 3
    fingers actually touch the cube while body-origin gap reads 14-27 mm.

    Per dg5f_right_mesh.urdf:
      rj_dg_1_tip: (0, +0.0363, 0) on rl_dg_1_4 frame (thumb)
      rj_dg_2_tip..5_tip: (0, 0, +0.0255) on rl_dg_*_4 frame (others)
    """
    from isaaclab.utils.math import subtract_frame_transforms as _sft, quat_apply
    cube_pose_w = cube.data.root_pose_w
    half = CUBE_SIZE / 2.0
    # body name → label + tip local offset on the body's frame
    # v2 (2026-06-01): URDF tip-joint origin + mesh AABB distal max. The
    # rj_dg_*_tip origin is the tip link's *origin*; the tip mesh itself
    # extends another ~17.6 mm in its local +Y (thumb) or +Z (others).
    # Without the mesh AABB term, gap reads 12 mm even when fingers visually
    # touch the cube — see GUI observation. Using link origin + mesh max:
    #   thumb:  0.0363 + 0.01761 = 0.0539 m on body +Y
    #   others: 0.0255 + 0.01761 = 0.0431 m on body +Z
    finger_tip_meta = {
        "rl_dg_1_4": ("thumb",  (0.0, 0.0539, 0.0)),
        "rl_dg_2_4": ("index",  (0.0, 0.0, 0.0431)),
        "rl_dg_3_4": ("middle", (0.0, 0.0, 0.0431)),
        "rl_dg_4_4": ("ring",   (0.0, 0.0, 0.0431)),
        "rl_dg_5_4": ("pinky",  (0.0, 0.0, 0.0431)),
    }
    identity_quat = cube_pose_w.new_tensor([[1.0, 0.0, 0.0, 0.0]])
    print(f"[step4] === fingertip → cube surface gap ({label}) "
          f"[with URDF tip offset] ===")
    for body_name, (lbl, tip_local_off) in finger_tip_meta.items():
        if body_name not in name_to_bidx:
            continue
        bid = name_to_bidx[body_name]
        body_pos_w = robot.data.body_pos_w[:, bid]
        body_quat_w = robot.data.body_quat_w[:, bid]
        # rotate tip_local_off by body quat to get world delta
        off_tensor = body_pos_w.new_tensor([list(tip_local_off)])
        off_w = quat_apply(body_quat_w, off_tensor)
        tip_w = body_pos_w + off_w
        tip_local, _ = _sft(cube_pose_w[:, 0:3], cube_pose_w[:, 3:7], tip_w,
                            identity_quat)
        x, y, z = float(tip_local[0, 0]), float(tip_local[0, 1]), float(tip_local[0, 2])
        # signed: positive if outside, 0 if at surface, negative if inside
        ox = abs(x) - half; oy = abs(y) - half; oz = abs(z) - half
        if ox > 0 or oy > 0 or oz > 0:
            dx = max(ox, 0.0); dy = max(oy, 0.0); dz = max(oz, 0.0)
            gap_mm = (dx * dx + dy * dy + dz * dz) ** 0.5 * 1000.0
            sign = "+"
        else:
            # inside cube: report deepest penetration (max negative)
            gap_mm = -min(-ox, -oy, -oz) * 1000.0  # negative value
            sign = ""
        tag = "★ INSIDE/CONTACT" if gap_mm < 1.0 else ("near (<5mm)" if gap_mm < 5 else "")
        print(f"  {lbl:7s}  tip_local=({x:+.4f},{y:+.4f},{z:+.4f}) "
              f"gap={sign}{gap_mm:.2f} mm  {tag}")


def _hold(robot, cube, sim, dt, duration, *, panda_joint_ids, finger_joint_ids,
          finger_target, label):
    print(f"[step4] hold ({label}) for {duration:.1f} s")
    steps = max(1, int(duration / dt))
    for _ in range(steps):
        robot.set_joint_position_target(finger_target, joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
    print("[step4] done.")


if __name__ == "__main__":
    main()
