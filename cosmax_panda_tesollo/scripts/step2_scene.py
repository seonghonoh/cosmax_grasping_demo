#!/usr/bin/env python3
"""
Step 2 — robot base + table + object scene, with reachability check.

Scene (units = meters, +Z up):
  - robot_base   cuboid  size 0.40 x 0.40 x 0.40, center at (0, 0, 0.20),
                                                  top   at z = 0.40
  - panda_dg5fm  articulation, fixed at (0, 0, 0.40), top of robot_base
  - table        cuboid  size 0.80 x 1.20 x 0.75, center at (0.70, 0, 0.375),
                                                  top   at z = 0.75
  - cube         rigid body 0.06^3 cube, spawned at (0.60, 0, 0.81) and let
                 settle onto the table top (final z ~= 0.78).

Numeric reachability check:
  - Panda spec max reach (link7 origin) ~ 0.855 m from joint1 axis. We pick
    cube placement so the wrist + a 15 cm vertical pre-grasp offset both stay
    under 0.82 m → comfortable margin.

GUI reachability check:
  - After settle, run the IsaacLab DifferentialIKController for ~2 s with the
    pre-grasp pose as target (15 cm above cube, palm-down). Report whether
    the end-effector position error converges below 1 cm.
  - GUI shows the robot, base, table, and cube; the arm should drift from
    its initial pose toward the pre-grasp target.

★ MOUNT ASSUMPTION still identity (panda_link8 -> rl_dg_mount, xyz=0 rpy=0).
  We use the post-merge body `panda_link7` as the IK end-effector. Once the
  real adapter offset is known, either (a) update MOUNT_XYZ/RPY in
  build_combined_urdf.py and re-convert, or (b) account for it in target
  pose composition at Step 3.

Run:
  python scripts/step2_scene.py [--no_ik] [--hold_seconds 20]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path


# ----- scene constants (single source of truth) -----
# v3 (2026-06-01): user-specified table size (0.80 x 1.20 x 0.50). Reverted
# rest pose to IsaacLab's verified FRANKA_PANDA_CFG init (run1: 689->75 mm
# convergence). The "Franka home" [0,-pi/4,0,-3pi/4,0,pi/2,pi/4] tried in v2
# put the IK in a singularity (IK diverged 909->1153 mm). Lesson saved as
# [[feedback-isaaclab-franka-rest-pose]].
ROBOT_BASE_SIZE = (0.40, 0.40, 0.40)
ROBOT_BASE_CENTER = (0.0, 0.0, 0.20)
PANDA_MOUNT_Z = 0.40  # top of robot_base

# Table: user-specified 0.80 x 1.20 x 0.50. Top z = 0.50 (10 cm above Panda
# mount). Center at x=+0.70 -> near edge at x=+0.30 (30 cm forearm clearance
# from Panda joint1 axis).
TABLE_SIZE = (0.80, 1.20, 0.50)
TABLE_CENTER = (0.70, 0.0, 0.25)
TABLE_TOP_Z = 0.50

CUBE_SIZE = 0.06
# Cube on the Panda-side half of the table top, 15 cm in from the near edge
# (x=0.45 = table_near + 0.15). Comfortable approach-from-above target.
CUBE_INIT_XYZ = (0.45, 0.0, TABLE_TOP_Z + 0.06)
CUBE_EXPECTED_REST_Z = TABLE_TOP_Z + CUBE_SIZE / 2.0  # 0.53 after settle

PANDA_REACH_SPEC = 0.855  # meters, panda spec sheet, joint1 -> link7

# Standard Franka "ready" pose — arm up, forearm forward, wrist palm-down
# (ㄷ자 configuration). All angles inside their one-sided limits. Used for
# mount-orientation diagnostic: in this canonical pose, the Panda flange
# Z axis points downward, so the Tesollo hand (palm normal along flange Z)
# should also point downward. If hand looks turned inward, MOUNT_RPY (in
# build_combined_urdf.py) is off.
PANDA_REST_POSE = {
    "panda_joint1":  0.000,
    "panda_joint2": -0.785,  # -pi/4
    "panda_joint3":  0.000,
    "panda_joint4": -2.356,  # -3pi/4
    "panda_joint5":  0.000,
    "panda_joint6":  1.571,  #  pi/2
    "panda_joint7":  0.785,  #  pi/4
}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_ik", action="store_true",
                    help="just spawn scene and let cube settle; skip IK reach test.")
    ap.add_argument("--hold_seconds", type=float, default=15.0,
                    help="seconds to hold final pose after IK (or settle) for inspection.")
    ap.add_argument("--ik_seconds", type=float, default=3.0)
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
        sys.stderr.write("[step2] _run raised — full traceback below:\n")
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        # Watchdog: simulation_app.close() in IsaacSim 5.1 sometimes hangs in
        # native GPU/USD teardown (zombie process problem). Spawn a daemon
        # thread that force-exits after a fixed window. This is os._exit from
        # within the process, not external SIGKILL.
        import threading, time
        def _watchdog():
            time.sleep(8.0)
            sys.stderr.write("[step2] watchdog: shutdown >8s, force exit\n")
            os._exit(0 if err is None else 1)
        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            simulation_app.close()
        except BaseException:
            pass
        os._exit(0 if err is None else 1)


def _run(args, simulation_app) -> None:
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.utils.math import subtract_frame_transforms, combine_frame_transforms

    proj = Path(__file__).resolve().parent.parent
    usd_path = proj / "outputs/usd_panda_dg5fm/panda_dg5fm.usd"
    if not usd_path.exists():
        raise SystemExit(f"USD not found — run step1c_gui_verify.py first: {usd_path}")

    sim_cfg = SimulationCfg(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((1.4, -1.2, 1.1), (0.50, 0.0, 0.55))

    # Ground + light
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.9)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.9))
    )

    # ----- robot base: static cuboid -----
    base_cfg = sim_utils.CuboidCfg(
        size=ROBOT_BASE_SIZE,
        rigid_props=None,  # static
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.45)),
    )
    base_cfg.func("/World/RobotBase", base_cfg, translation=ROBOT_BASE_CENTER)

    # ----- table: static cuboid -----
    table_cfg = sim_utils.CuboidCfg(
        size=TABLE_SIZE,
        rigid_props=None,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.30)),
    )
    table_cfg.func("/World/Table", table_cfg, translation=TABLE_CENTER)

    # ----- cube: rigid body, gravity on -----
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

    # ----- robot -----
    art_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=False,
            # Default rigid-body props (gravity ON) at spawn time. We will
            # selectively disable gravity on the Panda arm bodies AFTER spawn
            # (Panda has real-life gravity compensation; Tesollo hand does
            # not, so finger phalanges keep gravity).
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, PANDA_MOUNT_Z),
            joint_pos=PANDA_REST_POSE,
        ),
        actuators={
            "panda": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint.*"],
                stiffness=400.0, damping=40.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["rj_dg_.*"],
                stiffness=80.0, damping=8.0,
            ),
        },
    )
    robot = Articulation(art_cfg)

    # ----- per-body gravity: arm OFF (Panda gravity comp), hand ON (real) -----
    # Panda has a real-life low-level gravity-compensation controller, so arm
    # links carry no perceived self-weight to the joints. Tesollo has no such
    # compensation -> finger phalanges feel real gravity. With the URDF
    # converter's merge_fixed_joints, the palm + flange + dg5f_mount/base all
    # merged into panda_link7, so "arm-side mass" = panda_link*. Finger
    # phalanges remain separate bodies (link_13_0 + rl_dg_*_*) — gravity on.
    #
    # We traverse the USD stage directly because robot.body_names is not
    # populated until after sim.reset() binds the physx view.
    import omni.usd as _ous
    from pxr import PhysxSchema as _PxS, UsdPhysics as _UPh
    _stage = _ous.get_context().get_stage()
    arm_bodies_off = []
    hand_bodies_on = []
    for prim in _stage.Traverse():
        ppath = str(prim.GetPath())
        if not ppath.startswith("/World/Robot/"):
            continue
        if not prim.HasAPI(_UPh.RigidBodyAPI):
            continue
        bname = ppath.split("/")[-1]
        is_arm = bname.startswith("panda_link")
        api = _PxS.PhysxRigidBodyAPI.Apply(prim)
        api.CreateDisableGravityAttr(True if is_arm else False)
        (arm_bodies_off if is_arm else hand_bodies_on).append(bname)
    print(f"[step2] gravity OFF (arm, gravity-comp model): {arm_bodies_off}")
    print(f"[step2] gravity ON  (hand, no comp):           {hand_bodies_on}")

    sim.reset()
    dt = sim.get_physics_dt()

    # ----- force the rest pose into physics state -----
    # init_state.joint_pos only seeds default_joint_pos; if we only set the PD
    # target, gravity on the forearm + hand (~1.3 kg) drags panda_joint4 from
    # -2.356 toward -1.0 (delta 1.3 rad observed in run7 with stiffness=400).
    # Write the joint state directly so the arm starts already in the rest
    # pose, then hold it with the target.
    init_pos = robot.data.default_joint_pos.clone()
    init_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(init_pos, init_vel)

    holding_target = init_pos.clone()
    robot.set_joint_position_target(holding_target)
    robot.write_data_to_sim()
    name_to_jidx = {n: i for i, n in enumerate(robot.joint_names)}
    name_to_bidx = {n: i for i, n in enumerate(robot.body_names)}

    panda_joint_ids = [name_to_jidx[f"panda_joint{i}"] for i in range(1, 8)]
    ee_body = "panda_link7"  # post-merge tail of arm chain (mount + hand merged here)
    if ee_body not in name_to_bidx:
        raise SystemExit(f"EE body {ee_body} not in body_names; got {robot.body_names}")
    ee_body_id = name_to_bidx[ee_body]
    # For fixed-base articulations, the root body isn't in get_jacobians, so subtract 1
    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id

    print(f"[step2] robot fixed base = {robot.is_fixed_base}; "
          f"EE body = {ee_body} (body_id={ee_body_id}, jacobi_idx={ee_jacobi_idx})")
    print(f"[step2] Panda joint ids = {panda_joint_ids}")

    # ----- diagnostic: flange (panda_link7) world orientation in rest pose -----
    # First step a few frames so the rest pose is realized in physics.
    for _ in range(int(0.5 / dt)):
        robot.set_joint_position_target(holding_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)

    # Print actual joint values for the Panda arm — confirms init_state landed.
    panda_now = robot.data.joint_pos[0, panda_joint_ids].cpu().numpy()
    panda_target = holding_target[0, panda_joint_ids].cpu().numpy()
    print("[step2-diag] panda joints (actual vs target):")
    for i, jn in enumerate([f"panda_joint{k}" for k in range(1, 8)]):
        print(f"  {jn}: actual={panda_now[i]:+.4f}  target={panda_target[i]:+.4f}  "
              f"delta={(panda_now[i] - panda_target[i]):+.4f}")

    ee_pose_w0 = robot.data.body_pose_w[:, ee_body_id]  # (1, 7) pos+quat (wxyz)
    pos0 = ee_pose_w0[0, 0:3].cpu().numpy()
    quat0 = ee_pose_w0[0, 3:7].cpu().numpy()  # wxyz
    # Rotation matrix from quaternion (wxyz)
    w, x, y, z = quat0
    R = [
        [1 - 2 * (y * y + z * z),   2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),       1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),       2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ]
    flange_x = (R[0][0], R[1][0], R[2][0])
    flange_y = (R[0][1], R[1][1], R[2][1])
    flange_z = (R[0][2], R[1][2], R[2][2])
    print(f"[step2-diag] panda_link7 rest world pos  = "
          f"({pos0[0]:.3f}, {pos0[1]:.3f}, {pos0[2]:.3f})")
    print(f"[step2-diag] panda_link7 rest world quat = "
          f"(w={quat0[0]:.3f}, x={quat0[1]:.3f}, y={quat0[2]:.3f}, z={quat0[3]:.3f})")
    print(f"[step2-diag] flange world X = "
          f"({flange_x[0]:+.3f}, {flange_x[1]:+.3f}, {flange_x[2]:+.3f})")
    print(f"[step2-diag] flange world Y = "
          f"({flange_y[0]:+.3f}, {flange_y[1]:+.3f}, {flange_y[2]:+.3f})")
    print(f"[step2-diag] flange world Z = "
          f"({flange_z[0]:+.3f}, {flange_z[1]:+.3f}, {flange_z[2]:+.3f})  "
          f"<- hand palm normal direction (expect ~ (0,0,-1) for palm-down)")

    # ----- settle cube on table -----
    print("[step2] settling cube on table (1.0 s)...")
    for _ in range(int(1.0 / dt)):
        robot.set_joint_position_target(holding_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)

    cube_pos = cube.data.root_pos_w[0].cpu().numpy()
    print(f"[step2] cube rest pos (world) = "
          f"({cube_pos[0]:.4f}, {cube_pos[1]:.4f}, {cube_pos[2]:.4f}) "
          f"(expected z ~= {CUBE_EXPECTED_REST_Z:.4f})")

    # ----- numeric reachability check -----
    joint1_world = (0.0, 0.0, PANDA_MOUNT_Z)
    pre_grasp_xyz = (float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2]) + 0.15)
    cube_dist = math.sqrt(sum((cube_pos[i] - joint1_world[i]) ** 2 for i in range(3)))
    pre_dist = math.sqrt(sum((pre_grasp_xyz[i] - joint1_world[i]) ** 2 for i in range(3)))
    print(f"[step2] joint1 axis world = {joint1_world}")
    print(f"[step2] dist joint1 -> cube     = {cube_dist:.3f} m (spec reach {PANDA_REACH_SPEC:.3f} m)")
    print(f"[step2] dist joint1 -> pre-grasp = {pre_dist:.3f} m")
    if pre_dist > PANDA_REACH_SPEC:
        print(f"[step2] WARNING: pre-grasp is outside spec reach ({PANDA_REACH_SPEC} m).")
    else:
        print(f"[step2] pre-grasp is within spec reach. OK.")

    if args.no_ik:
        _hold_and_exit(robot, cube, sim, dt, args.hold_seconds, label="settle-only")
        return

    # ----- IK reach test: target = pre-grasp at wrist frame, palm-down -----
    # cosmax_grasp_gen convention: "wrist" = URDF root link of DG-5F-M =
    # rl_dg_mount. After URDF merge_fixed_joints, rl_dg_mount is offset
    # (0, 0, 0.107) in panda_link7's local frame (= panda_joint8 fixed xyz +
    # our bridge joint xyz). So:
    #   T_wrist_world = T_link7_world * T_link7_to_wrist
    # IsaacLab's DifferentialIKController only drives a single body frame
    # (panda_link7 in our setup), so we convert wrist_target -> link7_target
    # before sending to the controller, and convert link7_actual -> wrist
    # _actual when reporting residual.
    import torch as _t
    from isaaclab.utils.math import quat_apply
    WRIST_OFFSET_IN_LINK7 = _t.tensor([[0.0, 0.0, 0.107]], device=sim.device,
                                      dtype=_t.float32)

    # Palm-down quaternion (180 deg about world X) — applied as the wrist
    # orientation target.
    wrist_target_pos_w = _t.tensor(
        [[pre_grasp_xyz[0], pre_grasp_xyz[1], pre_grasp_xyz[2]]],
        device=sim.device, dtype=_t.float32)
    wrist_target_quat_w = _t.tensor([[0.0, 1.0, 0.0, 0.0]], device=sim.device,
                                    dtype=_t.float32)

    # link7_target = wrist_target - R(wrist_quat) @ wrist_offset
    offset_in_world = quat_apply(wrist_target_quat_w, WRIST_OFFSET_IN_LINK7)
    target_pos_w = wrist_target_pos_w - offset_in_world
    target_quat_w = wrist_target_quat_w  # fixed joint, same orientation

    # Express link7 target in robot root frame (for the controller).
    root_pose_w = robot.data.root_pose_w  # (1, 7) pos+quat
    target_pos_b, target_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], target_pos_w, target_quat_w
    )

    ik_cfg = DifferentialIKControllerCfg(command_type="pose",
                                         use_relative_mode=False,
                                         ik_method="dls")
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)
    cmd = _t.cat([target_pos_b, target_quat_b], dim=-1)
    ik.set_command(cmd)

    print(f"[step2] wrist target (world)     = pos={wrist_target_pos_w[0].tolist()} "
          f"quat={wrist_target_quat_w[0].tolist()}")
    print(f"[step2] link7 target (world)     = pos={target_pos_w[0].tolist()} "
          f"(= wrist - R*wrist_offset)")
    print(f"[step2] link7 target (root frame) = pos={target_pos_b[0].tolist()} "
          f"quat={target_quat_b[0].tolist()}")
    print(f"[step2] running IK for {args.ik_seconds:.1f} s...")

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
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
        if step % max(1, int(0.5 / dt)) == 0:
            # Convert link7 actual -> wrist actual for residual reporting
            wrist_actual_pos_w = ee_pose_w[:, 0:3] + quat_apply(
                ee_pose_w[:, 3:7], WRIST_OFFSET_IN_LINK7)
            err_pos_wrist = float((wrist_actual_pos_w[0] - wrist_target_pos_w[0]).norm())
            err_pos_link7 = float((ee_pose_w[0, 0:3] - target_pos_w[0]).norm())
            print(f"[step2]   t={step * dt:.2f}s  wrist_err = {err_pos_wrist * 1000:.1f} mm  "
                  f"(link7_err = {err_pos_link7 * 1000:.1f} mm)")

    # Final report
    ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
    wrist_actual_pos_w = ee_pose_w[:, 0:3] + quat_apply(
        ee_pose_w[:, 3:7], WRIST_OFFSET_IN_LINK7)
    err_wrist = float((wrist_actual_pos_w[0] - wrist_target_pos_w[0]).norm())
    err_link7 = float((ee_pose_w[0, 0:3] - target_pos_w[0]).norm())
    print(f"[step2] === IK result ===")
    print(f"  final link7 pos (world) = {ee_pose_w[0, 0:3].tolist()}")
    print(f"  final wrist pos (world) = {wrist_actual_pos_w[0].tolist()}")
    print(f"  wrist target    (world) = {wrist_target_pos_w[0].tolist()}")
    print(f"  link7 error = {err_link7 * 1000:.2f} mm   "
          f"wrist error = {err_wrist * 1000:.2f} mm")
    print(f"  VERDICT (wrist): "
          f"{'REACHED (<10mm)' if err_wrist < 0.010 else 'NOT REACHED (>=10mm)'}")

    _hold_and_exit(robot, cube, sim, dt, args.hold_seconds, label="after-IK")


def _hold_and_exit(robot, cube, sim, dt: float, hold_seconds: float, *, label: str) -> None:
    print(f"[step2] holding pose ({label}) for {hold_seconds:.1f} s. "
          f"Inspect scene visually.")
    # For settle-only mode (no IK ran), keep holding the rest pose so the
    # actuator doesn't drift to its default zero target. For after-IK mode
    # the last set_joint_position_target from the IK loop persists.
    hold_target = robot.data.default_joint_pos.clone() if label == "settle-only" else None
    steps = max(1, int(hold_seconds / dt))
    for _ in range(steps):
        if hold_target is not None:
            robot.set_joint_position_target(hold_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cube.update(dt)
    print("[step2] done.")


if __name__ == "__main__":
    main()
