#!/usr/bin/env python3
"""Step 5 — end-to-end: planning (cartesian waypoints + IK) → grasp → lift.

(B) plan after cuRobo install partial — IsaacLab DifferentialIKController
+ cartesian waypoints with smootherstep timing. Same controller as Step 4
so the grasp/lift segment is the verified code, untouched.

Phases:
  0  settle cube (1 s)
  1a planning: home → pre-grasp wrist (linear cartesian, smootherstep timing)
  1b planning: pre-grasp → grasp wrist (linear cartesian)
  -- transition: collision filter (cube no longer obstacle); fingers OPEN ---
  2  finger close 0 → j_target (smootherstep, 1.5 s)
  3  squeeze j_target → q_grip (smootherstep, 0.8 s)
  4  lift wrist +Z 0.15 m (linear cartesian via IK)
  5  hold

Verification:
  - Contact force at fingertips (PhysX ContactSensor)
  - cube lift dz / attempted (HELD if > 75 mm)
  - GUI: smooth motion, no table/self collision, no rotation during lift

Run: python scripts/step5_planning_to_lift.py --idx 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COSMAX_GRASP_GEN_ROOT = REPO_ROOT / "cosmax_grasp_gen"
EXAMPLES_ROOT = REPO_ROOT / "examples"

# Reuse Step 4 constants
ROBOT_BASE_SIZE = (0.40, 0.40, 0.40)
ROBOT_BASE_CENTER = (0.0, 0.0, 0.20)
PANDA_MOUNT_Z = 0.40
TABLE_SIZE = (0.80, 1.20, 0.50)
TABLE_CENTER = (0.70, 0.0, 0.25)
TABLE_TOP_Z = 0.50
CUBE_SIZE = 0.06
CUBE_INIT_XYZ = (0.45, 0.0, TABLE_TOP_Z + 0.06)
PANDA_REST_POSE = {
    "panda_joint1": 0.000, "panda_joint2": -0.785,
    "panda_joint3": 0.000, "panda_joint4": -2.356,
    "panda_joint5": 0.000, "panda_joint6":  1.571,
    "panda_joint7": 0.785,
}
WRIST_OFFSET_LINK7 = (0.0, 0.0, 0.107)
COSMAX_C11_NPY = str(EXAMPLES_ROOT / "grasp_pools/cube_6cm.npy")
DG5FM_URDF = str(COSMAX_GRASP_GEN_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_mesh.urdf")
DG5FM_CANDS = str(COSMAX_GRASP_GEN_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json")

PHASE_DURATIONS = {
    "settle":      1.0,
    "plan_to_pre": 2.5,
    "plan_to_grasp": 2.0,
    "close":       1.5,
    "squeeze":     0.8,
    "lift":        2.5,
}


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--npy", type=str, default=COSMAX_C11_NPY)
    ap.add_argument("--grip_offset", type=float, default=0.15)
    ap.add_argument("--pre_grasp_offset", type=float, default=0.15)
    ap.add_argument("--lift_height", type=float, default=0.15)
    ap.add_argument("--hold_seconds", type=float, default=15.0)
    ap.add_argument("--record", action="store_true",
                    help="Render 4 camera views per phase step, save to mp4 grid.")
    ap.add_argument("--record_dir", type=str,
                    default="outputs/videos/step5_ik_smoothing")
    ap.add_argument("--headless", action="store_true",
                    help="Disable GUI viewport (faster headless recording)")
    ap.add_argument("--export_trajectory", type=str, default=None,
                    help="Optional .npz path for the single selected grasp trajectory.")
    return ap.parse_args()


def main():
    args = _parse_args()
    from isaaclab.app import AppLauncher
    al = AppLauncher({
        "headless": bool(args.headless),
        "enable_cameras": bool(args.record),
    })
    app = al.app
    err = None
    try:
        _run(args, app)
    except BaseException as e:
        import traceback; err = e
        sys.stderr.write("[step5] _run raised\n"); traceback.print_exc(); sys.stderr.flush()
    finally:
        import threading, time
        def _wd():
            time.sleep(10.0)
            sys.stderr.write("[step5] watchdog: shutdown >10s, force exit\n")
            os._exit(0 if err is None else 1)
        threading.Thread(target=_wd, daemon=True).start()
        try: app.close()
        except: pass
        os._exit(0 if err is None else 1)


def _smootherstep(t):
    t = max(0.0, min(1.0, t))
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def _euler_sxyz_to_quat_wxyz(rx, ry, rz):
    cx, sx = math.cos(rx/2), math.sin(rx/2)
    cy, sy = math.cos(ry/2), math.sin(ry/2)
    cz, sz = math.cos(rz/2), math.sin(rz/2)
    def mul(a, b):
        w1,x1,y1,z1 = a; w2,x2,y2,z2 = b
        return (w1*w2-x1*x2-y1*y2-z1*z2,
                w1*x2+x1*w2+y1*z2-z1*y2,
                w1*y2-x1*z2+y1*w2+z1*x2,
                w1*z2+x1*y2-y1*x2+z1*w2)
    qx = (cx, sx, 0.0, 0.0)
    qy = (cy, 0.0, sy, 0.0)
    qz = (cz, 0.0, 0.0, sz)
    return mul(mul(qz, qy), qx)


def _slerp(q0, q1, t):
    """Quaternion slerp wxyz. q0, q1 are tuples (w, x, y, z)."""
    dot = q0[0]*q1[0] + q0[1]*q1[1] + q0[2]*q1[2] + q0[3]*q1[3]
    if dot < 0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    if dot > 0.9995:
        # linear
        r = (q0[0] + t*(q1[0]-q0[0]), q0[1] + t*(q1[1]-q0[1]),
             q0[2] + t*(q1[2]-q0[2]), q0[3] + t*(q1[3]-q0[3]))
        n = math.sqrt(sum(x*x for x in r))
        return tuple(x/n for x in r)
    th = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(th)
    a = math.sin((1-t)*th) / s
    b = math.sin(t*th) / s
    return (a*q0[0]+b*q1[0], a*q0[1]+b*q1[1], a*q0[2]+b*q1[2], a*q0[3]+b*q1[3])


def _load_grasp(npy, idx):
    import json
    import numpy as np
    data = np.load(npy, allow_pickle=True)
    entry = data[idx]
    q = entry["qpos"]
    cpi = list(entry["contact_point_indices"])
    return {
        "wrist_pos_cube": (q["WRJTx"], q["WRJTy"], q["WRJTz"]),
        "wrist_euler_sxyz": (q["WRJRx"], q["WRJRy"], q["WRJRz"]),
        "finger_qpos": {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")},
        "cpi": cpi,
    }


def _build_contact_set(cpi):
    import json
    with open(DG5FM_CANDS) as f:
        cands = json.load(f)
    idx_to_link = []
    for link, pts in cands.items():
        idx_to_link.extend([link] * len(pts))
    s = set()
    for ci in cpi:
        link = idx_to_link[int(ci)]
        if link.startswith("rl_dg_") and len(link) > 6 and link[6].isdigit():
            f = int(link[6])
            if 1 <= f <= 5:
                s.add(f - 1)
    return s


def _parse_curl_signs():
    import xml.etree.ElementTree as ET
    tree = ET.parse(DG5FM_URDF)
    meta = {}
    for j in tree.findall("joint"):
        if j.attrib.get("type") not in ("revolute", "continuous"):
            continue
        n = j.attrib["name"]
        lim = j.find("limit")
        lo = float(lim.attrib["lower"]) if lim is not None and "lower" in lim.attrib else None
        hi = float(lim.attrib["upper"]) if lim is not None and "upper" in lim.attrib else None
        meta[n] = (lo, hi)
    signs = {}
    for F in (1, 2, 3, 4, 5):
        for J in (2, 3, 4):
            jn = f"rj_dg_{F}_{J}"
            lo, hi = meta.get(jn, (None, None))
            if lo is None or hi is None:
                signs[jn] = +1
            else:
                tol = 1e-3
                if abs(lo) < tol and hi > tol:
                    signs[jn] = +1
                elif abs(hi) < tol and lo < -tol:
                    signs[jn] = -1
                else:
                    signs[jn] = +1
    return signs


def _run(args, app):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils.math import subtract_frame_transforms, quat_apply
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    proj = Path(__file__).resolve().parent.parent
    usd_path = proj / "outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd"

    grasp = _load_grasp(args.npy, args.idx)
    contact_set = _build_contact_set(grasp["cpi"])
    curl_signs = _parse_curl_signs()
    finger_labels = ["thumb", "index", "middle", "ring", "pinky"]
    print(f"[step5] idx={args.idx}  contact fingers="
          f"{[finger_labels[f] for f in sorted(contact_set)]}")

    # ----- sim + scene -----
    sim_cfg = SimulationCfg(dt=1.0/60.0, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((1.4, -1.2, 1.1), (0.50, 0.0, 0.55))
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

    art_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, PANDA_MOUNT_Z), joint_pos=PANDA_REST_POSE),
        actuators={
            "panda": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint.*"], stiffness=400.0, damping=40.0),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["rj_dg_.*"],
                stiffness=20.0, damping=0.5,
                effort_limit_sim=2.0, velocity_limit_sim=3.14)})
    robot = Articulation(art_cfg)

    finger_contact_cfg = ContactSensorCfg(
        prim_path="/World/Robot/rl_dg_[1-5]_4",
        update_period=0.0, history_length=3,
        filter_prim_paths_expr=["/World/Cube"])
    finger_contacts = ContactSensor(finger_contact_cfg)

    # Optional: cameras for recording
    cameras = {}
    if args.record:
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim.spawners.sensors import PinholeCameraCfg as _PinCfg
        CAM_VIEWS = {
            "iso":   ((1.4, -1.2, 1.1),  (0.45, 0.0, 0.55)),
            "front": ((1.4, 0.0, 0.65),  (0.45, 0.0, 0.55)),
            "side":  ((0.45, -1.4, 0.70),(0.45, 0.0, 0.55)),
            "top":   ((0.45, 0.0, 1.55), (0.45, 0.0, 0.53)),
        }
        for name, (pos, look) in CAM_VIEWS.items():
            ccfg = CameraCfg(
                prim_path=f"/World/RecCam/{name}",
                update_period=0.0,
                height=1080, width=1920,        # FHD
                data_types=["rgb"],
                spawn=_PinCfg(focal_length=24.0, clipping_range=(0.05, 30.0)),
                offset=CameraCfg.OffsetCfg(pos=pos, rot=(1.0, 0.0, 0.0, 0.0)),
            )
            cameras[name] = Camera(ccfg)
            # set its initial pose by look-at via update — handled after reset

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

    # After reset, point each camera at its look-at target via set_world_poses
    if args.record:
        import torch as _t
        from isaaclab.utils.math import quat_from_matrix
        CAM_LOOK = {
            "iso":   (1.4, -1.2, 1.1, 0.45, 0.0, 0.55),
            "front": (1.4, 0.0, 0.65, 0.45, 0.0, 0.55),
            "side":  (0.45, -1.4, 0.70, 0.45, 0.0, 0.55),
            "top":   (0.45, 0.0, 1.55, 0.45, 0.0, 0.53),
        }
        for name, cam in cameras.items():
            eye_x, eye_y, eye_z, look_x, look_y, look_z = CAM_LOOK[name]
            cam.set_world_poses_from_view(
                eyes=_t.tensor([[eye_x, eye_y, eye_z]], device=sim.device),
                targets=_t.tensor([[look_x, look_y, look_z]], device=sim.device),
            )
    # record buffers
    cam_frames = {name: [] for name in cameras} if args.record else {}

    name_to_jidx = {n: i for i, n in enumerate(robot.joint_names)}
    name_to_bidx = {n: i for i, n in enumerate(robot.body_names)}
    panda_joint_ids = [name_to_jidx[f"panda_joint{i}"] for i in range(1, 8)]
    finger_joint_names = [n for n in robot.joint_names if n.startswith("rj_dg_")]
    finger_joint_ids = [name_to_jidx[n] for n in finger_joint_names]
    ee_body_id = name_to_bidx["panda_link7"]
    ee_jacobi_idx = ee_body_id - 1
    WRIST_OFFSET = torch.tensor([list(WRIST_OFFSET_LINK7)], device=sim.device, dtype=torch.float32)
    phase_id_to_name = {
        0: "settle",
        1: "home_to_pre_grasp",
        2: "pre_grasp_to_grasp",
        3: "close_hand",
        4: "squeeze",
        5: "lift",
        6: "hold",
    }
    traj = None
    if args.export_trajectory:
        traj = {
            "time_s": [],
            "phase_id": [],
            "phase_name": [],
            "panda_q_cmd_rad": [],
            "panda_q_meas_rad": [],
            "tesollo_q_cmd_rad": [],
            "tesollo_q_meas_rad": [],
            "panda_link7_pose_world": [],
            "dg5fm_mount_pose_world": [],
            "object_pose_world": [],
        }

    def _np_env0(tensor):
        return tensor[0].detach().cpu().numpy().copy()

    def _record_sample(phase_id, panda_cmd, tesollo_cmd):
        if traj is None:
            return
        phase_name = phase_id_to_name[int(phase_id)]
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        mount_pos_w = ee_pose_w[:, 0:3] + quat_apply(ee_pose_w[:, 3:7], WRIST_OFFSET)
        mount_pose_w = torch.cat([mount_pos_w, ee_pose_w[:, 3:7]], dim=-1)
        sample_i = len(traj["time_s"])
        traj["time_s"].append(sample_i * dt)
        traj["phase_id"].append(int(phase_id))
        traj["phase_name"].append(phase_name)
        traj["panda_q_cmd_rad"].append(_np_env0(panda_cmd))
        traj["panda_q_meas_rad"].append(_np_env0(robot.data.joint_pos[:, panda_joint_ids]))
        traj["tesollo_q_cmd_rad"].append(_np_env0(tesollo_cmd))
        traj["tesollo_q_meas_rad"].append(_np_env0(robot.data.joint_pos[:, finger_joint_ids]))
        traj["panda_link7_pose_world"].append(_np_env0(ee_pose_w))
        traj["dg5fm_mount_pose_world"].append(_np_env0(mount_pose_w))
        traj["object_pose_world"].append(_np_env0(cube.data.root_pose_w))

    # init
    init_pos = robot.data.default_joint_pos.clone()
    for fid in finger_joint_ids:
        init_pos[0, fid] = 0.0
    robot.write_joint_state_to_sim(init_pos, robot.data.default_joint_vel.clone())
    cur_target = init_pos.clone()
    robot.set_joint_position_target(cur_target)
    robot.write_data_to_sim()

    # ----- helpers defined early so settle / phase prints can call them -----
    def _save_stills(label):
        """Save one PNG per camera, organized under stills/<label>/<view>.png."""
        if not args.record or not cameras:
            return
        try:
            import imageio.v2 as imageio
        except ImportError:
            import imageio
        out_dir = Path(args.record_dir) / "stills" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, cam in cameras.items():
            cam.update(dt)
            rgb = cam.data.output.get("rgb")
            if rgb is None:
                continue
            imageio.imwrite(str(out_dir / f"{name}.png"), rgb[0].cpu().numpy())
        print(f"[step5-rec] stills {label}/ saved")

    # ----- Phase 0: settle -----
    for _ in range(int(PHASE_DURATIONS["settle"] / dt)):
        robot.set_joint_position_target(cur_target)
        robot.write_data_to_sim()
        sim.step(); robot.update(dt); cube.update(dt)
        _record_sample(0, cur_target[:, panda_joint_ids], cur_target[:, finger_joint_ids])
    cube_pos_w = cube.data.root_pos_w[0].cpu().numpy()
    print(f"[step5] cube rest: ({cube_pos_w[0]:.3f},{cube_pos_w[1]:.3f},{cube_pos_w[2]:.3f})")
    _save_stills("01_after_settle")

    # ----- compute targets -----
    wx, wy, wz = grasp["wrist_pos_cube"]
    grasp_pos = (float(cube_pos_w[0])+wx, float(cube_pos_w[1])+wy, float(cube_pos_w[2])+wz)
    grasp_quat = _euler_sxyz_to_quat_wxyz(*grasp["wrist_euler_sxyz"])
    pre_pos = (grasp_pos[0], grasp_pos[1], grasp_pos[2] + args.pre_grasp_offset)
    lift_pos = (grasp_pos[0], grasp_pos[1], grasp_pos[2] + args.lift_height)
    print(f"[step5] pre_pos={pre_pos}  grasp_pos={grasp_pos}  lift_pos={lift_pos}")

    # finger targets
    import torch as _t
    j_target = cur_target.clone()
    for jn, val in grasp["finger_qpos"].items():
        if jn in name_to_jidx:
            j_target[0, name_to_jidx[jn]] = val
    q_grip = j_target.clone()
    contact_joint_names = []
    for f in sorted(contact_set):
        for J in (2, 3, 4):
            jn = f"rj_dg_{f+1}_{J}"
            if jn in name_to_jidx:
                contact_joint_names.append(jn)
                q_grip[0, name_to_jidx[jn]] = (j_target[0, name_to_jidx[jn]]
                                               + curl_signs[jn] * args.grip_offset)
    open_vec = _t.zeros((1, len(finger_joint_ids)), device=sim.device, dtype=_t.float32)
    j_target_fingers = j_target[:, finger_joint_ids].clone()
    q_grip_fingers = q_grip[:, finger_joint_ids].clone()
    print(f"[step5] contact_joints: {contact_joint_names}")

    # IK controller
    ik_cfg = DifferentialIKControllerCfg(command_type="pose",
                                         use_relative_mode=False, ik_method="dls")
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)

    def _set_ik_target(wrist_pos_w, wrist_quat_w):
        wp = _t.tensor([list(wrist_pos_w)], device=sim.device, dtype=_t.float32)
        wq = _t.tensor([list(wrist_quat_w)], device=sim.device, dtype=_t.float32)
        offset_w = quat_apply(wq, WRIST_OFFSET)
        link7_pos = wp - offset_w
        rpose = robot.data.root_pose_w
        tpos, tquat = subtract_frame_transforms(
            rpose[:, 0:3], rpose[:, 3:7], link7_pos, wq)
        ik.set_command(_t.cat([tpos, tquat], dim=-1))
        return wp, wq

    cap_counter = {"n": 0}
    CAP_EVERY = 2  # sim 60Hz → 30fps mp4

    def _capture_cameras():
        if not cameras:
            return
        cap_counter["n"] += 1
        if (cap_counter["n"] % CAP_EVERY) != 0:
            return
        for name, cam in cameras.items():
            cam.update(dt)
            rgb = cam.data.output.get("rgb")
            if rgb is None:
                continue
            cam_frames[name].append(rgb[0].cpu().numpy())

    def _step_ik(panda_target_fingers, phase_id):
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, panda_joint_ids]
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        joint_pos = robot.data.joint_pos[:, panda_joint_ids]
        rpose = robot.data.root_pose_w
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            rpose[:, 0:3], rpose[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
        joint_pos_des = ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        robot.set_joint_position_target(joint_pos_des, joint_ids=panda_joint_ids)
        robot.set_joint_position_target(panda_target_fingers, joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step(); robot.update(dt); cube.update(dt)
        _record_sample(phase_id, joint_pos_des, panda_target_fingers)
        if args.record:
            sim.render()
            _capture_cameras()

    def _wrist_ramp(p0, q0, p1, q1, duration, finger_target, label, phase_id):
        """Move wrist from (p0, q0) to (p1, q1) over `duration` with
        smootherstep timing on the linear cartesian + slerp."""
        steps = max(1, int(duration / dt))
        print(f"[step5] === {label} ({steps} steps, smootherstep) ===")
        for s in range(steps):
            t = _smootherstep((s + 1) / steps)
            p = (p0[0] + t*(p1[0]-p0[0]),
                 p0[1] + t*(p1[1]-p0[1]),
                 p0[2] + t*(p1[2]-p0[2]))
            q = _slerp(q0, q1, t)
            _set_ik_target(p, q)
            _step_ik(finger_target, phase_id)
            if s % max(1, int(0.5 / dt)) == 0:
                ee = robot.data.body_pose_w[:, ee_body_id]
                wact = ee[:, 0:3] + quat_apply(ee[:, 3:7], WRIST_OFFSET)
                wtgt = _t.tensor([list(p)], device=sim.device, dtype=_t.float32)
                err = float((wact[0] - wtgt[0]).norm())
                print(f"  {label} t={s*dt:.2f}s  alpha={t:.2f}  "
                      f"wrist_err={err*1000:.1f} mm")

    # current ee pose from default pose (after settle)
    ee_now = robot.data.body_pose_w[0, ee_body_id].cpu().numpy()
    wrist_now_w = (
        float(ee_now[0]) + quat_apply(
            _t.tensor([[ee_now[3], ee_now[4], ee_now[5], ee_now[6]]],
                      device=sim.device, dtype=_t.float32),
            WRIST_OFFSET).cpu().numpy()[0, 0],
        float(ee_now[1]) + quat_apply(
            _t.tensor([[ee_now[3], ee_now[4], ee_now[5], ee_now[6]]],
                      device=sim.device, dtype=_t.float32),
            WRIST_OFFSET).cpu().numpy()[0, 1],
        float(ee_now[2]) + quat_apply(
            _t.tensor([[ee_now[3], ee_now[4], ee_now[5], ee_now[6]]],
                      device=sim.device, dtype=_t.float32),
            WRIST_OFFSET).cpu().numpy()[0, 2],
    )
    wrist_now_q = (float(ee_now[3]), float(ee_now[4]), float(ee_now[5]), float(ee_now[6]))
    print(f"[step5] wrist current world: pos={wrist_now_w}")

    # ----- Phase 1a: home → pre-grasp (planning, fingers OPEN) -----
    _wrist_ramp(wrist_now_w, wrist_now_q, pre_pos, grasp_quat,
                PHASE_DURATIONS["plan_to_pre"], open_vec, "1a:plan→pre", 1)
    _save_stills("02_pre_grasp")

    # ----- Phase 1b: pre-grasp → grasp (planning, fingers OPEN) -----
    _wrist_ramp(pre_pos, grasp_quat, grasp_pos, grasp_quat,
                PHASE_DURATIONS["plan_to_grasp"], open_vec, "1b:plan→grasp", 2)
    _save_stills("03_grasp_pose_fingers_open")

    # ----- Phase 2: finger close (wrist parked at grasp, smootherstep ramp) -----
    print(f"[step5] === 2:close ({int(PHASE_DURATIONS['close']/dt)} steps, smootherstep) ===")
    _set_ik_target(grasp_pos, grasp_quat)
    close_steps = int(PHASE_DURATIONS["close"] / dt)
    for s in range(close_steps):
        alpha = _smootherstep(s / float(close_steps))
        ft = (1.0 - alpha) * open_vec + alpha * j_target_fingers
        _step_ik(ft, 3)
    _save_stills("04_after_close")

    # ----- Phase 3: squeeze (smootherstep) -----
    print(f"[step5] === 3:squeeze ({int(PHASE_DURATIONS['squeeze']/dt)} steps) ===")
    sq_steps = int(PHASE_DURATIONS["squeeze"] / dt)
    for s in range(sq_steps):
        alpha = _smootherstep(s / float(sq_steps))
        ft = (1.0 - alpha) * j_target_fingers + alpha * q_grip_fingers
        _step_ik(ft, 4)
    _save_stills("05_after_squeeze")

    # Contact verify post-squeeze
    _print_contact("post-squeeze", finger_contacts, finger_labels)

    # ----- Phase 4: lift (linear cartesian, smootherstep timing, fingers q_grip) -----
    _wrist_ramp(grasp_pos, grasp_quat, lift_pos, grasp_quat,
                PHASE_DURATIONS["lift"], q_grip_fingers, "4:lift", 5)
    _save_stills("06_after_lift")

    _print_contact("post-lift", finger_contacts, finger_labels)

    cube_z = float(cube.data.root_pos_w[0, 2])
    cube_lift_dz = cube_z - float(cube_pos_w[2])
    print(f"[step5] === lift result ===")
    print(f"  cube rest z = {cube_pos_w[2]:.4f}")
    print(f"  cube post-lift z = {cube_z:.4f}")
    print(f"  lifted dz = {cube_lift_dz*1000:.1f} mm  attempted {args.lift_height*1000:.0f} mm")
    print(f"  VERDICT: {'HELD' if cube_lift_dz > 0.5*args.lift_height else 'SLIPPED'}")

    # hold
    print(f"[step5] hold for {args.hold_seconds:.1f} s")
    _set_ik_target(lift_pos, grasp_quat)
    for _ in range(int(args.hold_seconds / dt)):
        _step_ik(q_grip_fingers, 6)
    _save_stills("07_hold_end")

    if traj is not None:
        import numpy as np
        out_path = Path(args.export_trajectory)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "source_script": "scripts/step5_planning_to_lift.py",
            "source_grasp_index": int(args.idx),
            "source_grasp_pose_file": str(args.npy),
            "object_type": "cube",
            "object_size_m": float(CUBE_SIZE) if "CUBE_SIZE" in globals() else 0.06,
            "sim_dt": float(dt),
            "control_frequency_hz": float(1.0 / dt),
            "units": {
                "time": "seconds",
                "joint_position": "radians",
                "position": "meters",
                "force": "newtons",
            },
            "quaternion_convention": "wxyz",
            "coordinate_frame": "IsaacLab world frame, Z-up",
            "exported_env_index": 0,
            "phase_id_to_name": {str(k): v for k, v in phase_id_to_name.items()},
            "warning": (
                "Real-robot trajectory candidate only; not guaranteed directly "
                "executable without checking controller format, joint order, "
                "limits, timing, and safety."
            ),
        }
        np.savez_compressed(
            out_path,
            time_s=np.asarray(traj["time_s"], dtype=np.float64),
            phase_id=np.asarray(traj["phase_id"], dtype=np.int32),
            phase_name=np.asarray(traj["phase_name"], dtype=str),
            panda_joint_names=np.asarray([f"panda_joint{i}" for i in range(1, 8)], dtype=str),
            panda_q_cmd_rad=np.asarray(traj["panda_q_cmd_rad"], dtype=np.float64),
            panda_q_meas_rad=np.asarray(traj["panda_q_meas_rad"], dtype=np.float64),
            tesollo_joint_names=np.asarray(finger_joint_names, dtype=str),
            tesollo_q_cmd_rad=np.asarray(traj["tesollo_q_cmd_rad"], dtype=np.float64),
            tesollo_q_meas_rad=np.asarray(traj["tesollo_q_meas_rad"], dtype=np.float64),
            panda_link7_pose_world=np.asarray(traj["panda_link7_pose_world"], dtype=np.float64),
            dg5fm_mount_pose_world=np.asarray(traj["dg5fm_mount_pose_world"], dtype=np.float64),
            object_pose_world=np.asarray(traj["object_pose_world"], dtype=np.float64),
            metadata_json=np.asarray(json.dumps(metadata, indent=2)),
        )
        print(f"[step5-export] wrote {out_path} ({len(traj['time_s'])} samples)")

    # Save recordings
    if args.record:
        out_dir = Path(args.record_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio
        except ImportError:
            import imageio
        for name, frames in cam_frames.items():
            if not frames:
                print(f"[step5-rec] {name}: no frames")
                continue
            out_path = out_dir / f"{name}.mp4"
            imageio.mimsave(str(out_path), frames, fps=30, macro_block_size=1)
            print(f"[step5-rec] wrote {out_path} ({len(frames)} frames)")

    print("[step5] done.")


def _print_contact(label, sensor, finger_labels):
    sensor.update(0.0)
    forces = sensor.data.net_forces_w
    print(f"[step5-contact] === fingertip ↔ cube contact ({label}) ===")
    for i, lbl in enumerate(finger_labels):
        if forces is None or i >= forces.shape[1]:
            continue
        f = forces[0, i].cpu().numpy()
        mag = float((f[0]**2 + f[1]**2 + f[2]**2) ** 0.5)
        tag = "★ TOUCHING" if mag > 0.01 else "(no contact)"
        print(f"  {lbl:7s} |F|={mag:.3f} N  {tag}")


if __name__ == "__main__":
    main()
