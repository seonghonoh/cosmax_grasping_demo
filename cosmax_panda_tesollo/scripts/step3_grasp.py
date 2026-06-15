#!/usr/bin/env python3
"""
Step 3 — drive Panda + Tesollo to a cosmax-generated grasp pose.

Input: cosmax c11 pool `outputs/synth/c11_init_reset/cube_6cm.npy` (in the
sibling cosmax_grasp_gen project). Each entry has:
  qpos: dict with 20 finger joints (rj_dg_*_*) + 6 wrist params:
    WRJTx, WRJTy, WRJTz   -- wrist position in OBJECT frame
    WRJRx, WRJRy, WRJRz   -- wrist orientation as Euler sxyz (extrinsic XYZ)
  E_fc, E_dis, ...        -- generation metrics

Transform pipeline:
  T_cube_wrist  = make_T(WRJR sxyz, WRJT)
  T_world_cube  = (cube_pos, identity)              # cube is axis-aligned
  T_world_wrist = T_world_cube @ T_cube_wrist
  link7_target  = wrist_target - R(wrist_quat) @ (0, 0, 0.107)

Wrist frame ≡ rl_dg_mount, which after merge_fixed_joints sits at
panda_link7 + (0, 0, 0.107) (verified in step2). Same offset → IK TCP and
cosmax wrist frame coincide. ★

The 20 Tesollo finger joints are snapped directly via write_joint_state_to_sim
(grasp pose, no PD trajectory), then held with set_joint_position_target.

Run:
  python scripts/step3_grasp.py --idx 90
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_ROOT = REPO_ROOT / "examples"

# Same scene constants as step2_scene.py (single robot+table+cube setup)
ROBOT_BASE_SIZE = (0.40, 0.40, 0.40)
ROBOT_BASE_CENTER = (0.0, 0.0, 0.20)
PANDA_MOUNT_Z = 0.40

TABLE_SIZE = (0.80, 1.20, 0.50)
TABLE_CENTER = (0.70, 0.0, 0.25)
TABLE_TOP_Z = 0.50

CUBE_SIZE = 0.06
CUBE_INIT_XYZ = (0.45, 0.0, TABLE_TOP_Z + 0.06)
CUBE_EXPECTED_REST_Z = TABLE_TOP_Z + CUBE_SIZE / 2.0  # 0.53

# Same verified IsaacLab-friendly rest pose as step2.
PANDA_REST_POSE = {
    "panda_joint1":  0.000,
    "panda_joint2": -0.785,
    "panda_joint3":  0.000,
    "panda_joint4": -2.356,
    "panda_joint5":  0.000,
    "panda_joint6":  1.571,
    "panda_joint7":  0.785,
}

# Wrist frame offset in panda_link7 local (post-merge). Verified step2.
WRIST_OFFSET_LINK7 = (0.0, 0.0, 0.107)

COSMAX_C11_NPY = str(EXAMPLES_ROOT / "grasp_pools/cube_6cm.npy")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=90,
                    help="entry in the c11 pool (default 90, HELD wedge)")
    ap.add_argument("--npy", type=str, default=COSMAX_C11_NPY)
    ap.add_argument("--hold_seconds", type=float, default=20.0)
    ap.add_argument("--ik_seconds", type=float, default=3.0)
    ap.add_argument("--no_ik", action="store_true",
                    help="skip IK; only set fingers + show rest pose for "
                         "wrist-pose preview at the target.")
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
        sys.stderr.write("[step3] _run raised — full traceback below:\n")
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        import threading, time
        def _watchdog():
            time.sleep(8.0)
            sys.stderr.write("[step3] watchdog: shutdown >8s, force exit\n")
            os._exit(0 if err is None else 1)
        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            simulation_app.close()
        except BaseException:
            pass
        os._exit(0 if err is None else 1)


def _euler_sxyz_to_quat_wxyz(rx: float, ry: float, rz: float) -> tuple:
    """Static (extrinsic) XYZ Euler -> quaternion wxyz.

    Matches transforms3d.euler.euler2mat(rx, ry, rz, axes='sxyz') used by
    cosmax (see grasp_gen/diagnostic/visualize_pulp_region.py:42-43).

    Extrinsic XYZ = rotate about world X first, then world Y, then world Z.
    R_total = R_z(rz) @ R_y(ry) @ R_x(rx)  (rightmost applied first).
    For active rotation via quaternion (v' = q v q^-1), the corresponding
    composition is q_total = q_z * q_y * q_x. The previous version had it
    reversed (q_x * q_y * q_z) and that flipped the palm orientation by an
    incorrect rotation — observed as "palm facing up" in step3 run1.
    """
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    qx = (cx, sx, 0.0, 0.0)
    qy = (cy, 0.0, sy, 0.0)
    qz = (cz, 0.0, 0.0, sz)
    def mul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )
    return mul(mul(qz, qy), qx)


def _load_grasp(npy_path: str, idx: int) -> dict:
    import numpy as np
    data = np.load(npy_path, allow_pickle=True)
    if idx < 0 or idx >= len(data):
        raise SystemExit(f"idx {idx} out of range [0, {len(data)})")
    entry = data[idx]
    if not isinstance(entry, dict) or "qpos" not in entry:
        raise SystemExit(f"unexpected entry structure at idx {idx}: {type(entry)}")
    q = entry["qpos"]
    grasp = {
        "wrist_pos_cube": (q["WRJTx"], q["WRJTy"], q["WRJTz"]),
        "wrist_euler_sxyz": (q["WRJRx"], q["WRJRy"], q["WRJRz"]),
        "finger_qpos": {k: float(v) for k, v in q.items() if k.startswith("rj_dg_")},
        "E_fc": float(entry.get("E_fc", -1.0)),
        "E_dis": float(entry.get("E_dis", -1.0)),
    }
    return grasp


def _run(args, simulation_app) -> None:
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils.math import subtract_frame_transforms, quat_apply

    proj = Path(__file__).resolve().parent.parent
    usd_path = proj / "outputs/usd_panda_dg5fm/panda_dg5fm.usd"

    grasp = _load_grasp(args.npy, args.idx)
    print(f"[step3] grasp src: {args.npy}")
    print(f"[step3] idx={args.idx}  E_fc={grasp['E_fc']:.3f}  E_dis={grasp['E_dis']:.4f}")
    print(f"[step3] wrist pos (cube frame)   = {grasp['wrist_pos_cube']}")
    print(f"[step3] wrist euler sxyz (rad)   = {grasp['wrist_euler_sxyz']}")

    # ----- sim & scene -----
    sim_cfg = SimulationCfg(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((1.0, -1.0, 0.95), (0.45, 0.0, 0.55))
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light",
                                                  sim_utils.DomeLightCfg(intensity=1500.0))

    # base + table (same constants as step2)
    base_cfg = sim_utils.CuboidCfg(
        size=ROBOT_BASE_SIZE, rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.45)),
    )
    base_cfg.func("/World/RobotBase", base_cfg, translation=ROBOT_BASE_CENTER)
    table_cfg = sim_utils.CuboidCfg(
        size=TABLE_SIZE, rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.30)),
    )
    table_cfg.func("/World/Table", table_cfg, translation=TABLE_CENTER)

    cube_cfg = RigidObjectCfg(
        prim_path="/World/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_INIT_XYZ),
    )
    cube = RigidObject(cube_cfg)

    # robot
    art_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, PANDA_MOUNT_Z),
            joint_pos=PANDA_REST_POSE,
        ),
        actuators={
            "panda": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint.*"], stiffness=400.0, damping=40.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["rj_dg_.*"], stiffness=80.0, damping=8.0,
            ),
        },
    )
    robot = Articulation(art_cfg)

    # per-body gravity: arm OFF (Panda gravity comp), hand ON (Tesollo no comp)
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
        api = _PxS.PhysxRigidBodyAPI.Apply(prim)
        api.CreateDisableGravityAttr(bname.startswith("panda_link"))

    sim.reset()
    dt = sim.get_physics_dt()
    name_to_jidx = {n: i for i, n in enumerate(robot.joint_names)}
    name_to_bidx = {n: i for i, n in enumerate(robot.body_names)}
    panda_joint_ids = [name_to_jidx[f"panda_joint{i}"] for i in range(1, 8)]
    finger_joint_ids = [name_to_jidx[n] for n in robot.joint_names if n.startswith("rj_dg_")]
    finger_joint_names = [n for n in robot.joint_names if n.startswith("rj_dg_")]
    ee_body = "panda_link7"
    ee_body_id = name_to_bidx[ee_body]
    ee_jacobi_idx = ee_body_id - 1

    # ----- force initial state: arm at rest pose, fingers at grasp qpos -----
    init_pos = robot.data.default_joint_pos.clone()
    for i, n in enumerate(finger_joint_names):
        if n in grasp["finger_qpos"]:
            init_pos[0, finger_joint_ids[i]] = grasp["finger_qpos"][n]
    init_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(init_pos, init_vel)

    holding_target = init_pos.clone()
    robot.set_joint_position_target(holding_target)
    robot.write_data_to_sim()

    # settle cube
    for _ in range(int(1.0 / dt)):
        robot.set_joint_position_target(holding_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)

    cube_pos_w = cube.data.root_pos_w[0].cpu().numpy()
    print(f"[step3] cube rest pos (world) = "
          f"({cube_pos_w[0]:.4f}, {cube_pos_w[1]:.4f}, {cube_pos_w[2]:.4f})")

    # ----- compute world wrist target from grasp pose -----
    wx, wy, wz = grasp["wrist_pos_cube"]
    wrx, wry, wrz = grasp["wrist_euler_sxyz"]
    wrist_quat_wxyz = _euler_sxyz_to_quat_wxyz(wrx, wry, wrz)
    wrist_pos_w = (
        float(cube_pos_w[0]) + wx,
        float(cube_pos_w[1]) + wy,
        float(cube_pos_w[2]) + wz,
    )
    print(f"[step3] wrist target (world) pos  = {wrist_pos_w}")
    print(f"[step3] wrist target (world) quat = {wrist_quat_wxyz}")

    # numeric reachability
    joint1_world = (0.0, 0.0, PANDA_MOUNT_Z)
    wrist_dist = math.sqrt(sum((wrist_pos_w[i] - joint1_world[i]) ** 2 for i in range(3)))
    print(f"[step3] dist joint1 -> wrist target = {wrist_dist:.3f} m "
          f"(Panda spec reach 0.855 m)")

    if args.no_ik:
        _hold_and_exit(robot, cube, sim, dt, args.hold_seconds, holding_target,
                       label="preview")
        return

    # ----- IK to wrist target (link7 target = wrist - R(quat) @ offset) -----
    import torch as _t
    WRIST_OFFSET = _t.tensor([list(WRIST_OFFSET_LINK7)],
                             device=sim.device, dtype=_t.float32)
    wrist_pos_t = _t.tensor([list(wrist_pos_w)], device=sim.device, dtype=_t.float32)
    wrist_quat_t = _t.tensor([list(wrist_quat_wxyz)], device=sim.device, dtype=_t.float32)
    offset_w = quat_apply(wrist_quat_t, WRIST_OFFSET)
    link7_target_pos_w = wrist_pos_t - offset_w
    link7_target_quat_w = wrist_quat_t

    root_pose_w = robot.data.root_pose_w
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], link7_target_pos_w, link7_target_quat_w
    )
    ik_cfg = DifferentialIKControllerCfg(command_type="pose",
                                         use_relative_mode=False, ik_method="dls")
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)
    ik.set_command(_t.cat([target_pos_b, target_quat_b], dim=-1))

    print(f"[step3] link7 target (world) pos = {link7_target_pos_w[0].tolist()}")
    print(f"[step3] running IK for {args.ik_seconds:.1f} s...")

    steps = max(1, int(args.ik_seconds / dt))
    for step in range(steps):
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, panda_joint_ids]
        ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
        joint_pos = robot.data.joint_pos[:, panda_joint_ids]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        joint_pos_des = ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        robot.set_joint_position_target(joint_pos_des, joint_ids=panda_joint_ids)
        # keep fingers at grasp qpos
        robot.set_joint_position_target(
            holding_target[:, finger_joint_ids], joint_ids=finger_joint_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
        if step % max(1, int(0.5 / dt)) == 0:
            wrist_actual_w = ee_pose_w[:, 0:3] + quat_apply(ee_pose_w[:, 3:7], WRIST_OFFSET)
            err = float((wrist_actual_w[0] - wrist_pos_t[0]).norm())
            print(f"[step3]   t={step * dt:.2f}s  wrist_err = {err * 1000:.1f} mm")

    # Final report
    ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
    wrist_actual_w = ee_pose_w[:, 0:3] + quat_apply(ee_pose_w[:, 3:7], WRIST_OFFSET)
    err = float((wrist_actual_w[0] - wrist_pos_t[0]).norm())
    print(f"[step3] === IK result ===")
    print(f"  final wrist pos (world) = {wrist_actual_w[0].tolist()}")
    print(f"  wrist target    (world) = {wrist_pos_t[0].tolist()}")
    print(f"  wrist error = {err * 1000:.2f} mm")
    print(f"  VERDICT: {'REACHED (<10mm)' if err < 0.010 else 'NOT REACHED (>=10mm)'}")

    _hold_and_exit(robot, cube, sim, dt, args.hold_seconds, holding_target,
                   label="after-IK")


def _hold_and_exit(robot, cube, sim, dt, hold_seconds, holding_target, *, label):
    print(f"[step3] holding pose ({label}) for {hold_seconds:.1f} s.")
    # For preview/IK: keep finger target at grasp pose so they don't drift.
    finger_ids = [i for i, n in enumerate(robot.joint_names) if n.startswith("rj_dg_")]
    steps = max(1, int(hold_seconds / dt))
    for _ in range(steps):
        if label == "preview":
            robot.set_joint_position_target(holding_target)
        else:
            robot.set_joint_position_target(
                holding_target[:, finger_ids], joint_ids=finger_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
    print("[step3] done.")


if __name__ == "__main__":
    main()
