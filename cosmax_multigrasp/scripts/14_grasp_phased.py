"""Stage 1 grasp baseline — phased rewrite of 04_scripted_grasp.py.

Phases (incrementally added):
  0. Spawn — hand at cube_top + 15cm, fingers open. Mount anchored every
     step. Verify hand stays put, cube doesn't move (no penetration).
  1a. Approach descent — wrist linearly descends to cube_top + 3cm,
     fingers stay open. Verify cube drift=0 (open fingers don't graze cube).
  1b. Pre-grasp curl — fingers go from open (0) to closure*0.3 while wrist
     stays at the descended target. Verify tip-cube min stays positive
     (2-4cm clearance ideal).

Closure target patterns + TCP convention come from 04 (kept as reference).
Mount anchor every step is from 06/07 (the SeqMultiGrasp import path).

Usage:
  PYTHONPATH=. python scripts/14_grasp_phased.py --headless
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--n_settle_sec", type=float, default=0.3,
                    help="how long to hold spawn pose (s)")
parser.add_argument("--max_phase", default="1b",
                    choices=["0", "1a", "1b", "2dir", "2a", "2", "2cage", "3a", "4"],
                    help="run up to this phase (incremental verification)")
parser.add_argument("--n_hold_sec", type=float, default=1.5,
                    help="Phase 3a hold duration (s) after cube anchor release")
parser.add_argument("--n_lift_sec", type=float, default=1.0,
                    help="Phase 4 mount-z ramp duration (s)")
parser.add_argument("--lift_dz", type=float, default=0.30,
                    help="Phase 4 mount-z lift amount (m)")
parser.add_argument("--n_close_sec", type=float, default=1.5,
                    help="Phase 2 close ramp duration (s)")
parser.add_argument("--contact_eps", type=float, default=0.003,
                    help="freeze a finger's joint target when its tip "
                         "comes within this distance of cube surface (m)")
parser.add_argument("--n_approach_sec", type=float, default=1.0,
                    help="Phase 1a descent duration (s)")
parser.add_argument("--n_curl_sec", type=float, default=1.0,
                    help="Phase 1b finger curl duration (s)")
parser.add_argument("--screenshot", default=None,
                    help="if set, render a 2x2 multi-view RGB composite to "
                         "this path after the last phase (PNG)")
parser.add_argument("--no_ground", action="store_true",
                    help="skip GroundPlane spawn (Stage 1 floating hand, "
                         "cube anchored — ground is just an obstacle for thumb)")
parser.add_argument("--grip_effort", type=float, default=0.0,
                    help="UNIFORM effort baseline (Nm). If > 0 and per-group "
                         "args are all 0, applies the same magnitude to all "
                         "13 flex joints. Useful for legacy/comparison runs; "
                         "prefer per-group args below for balanced grasp.")
parser.add_argument("--grip_effort_thumb_flex", type=float, default=0.0,
                    help="effort on rj_dg_1_3, rj_dg_1_4 (Nm, +inward). "
                         "Sized to counter the 9-joint 4-finger force.")
parser.add_argument("--grip_effort_thumb_opp", type=float, default=0.0,
                    help="effort magnitude on rj_dg_1_2 (thumb opposition). "
                         "Applied with NEGATIVE sign (toward close_q=-1.7 "
                         "direction = thumb pressing cube -x face).")
parser.add_argument("--grip_effort_fingers", type=float, default=0.0,
                    help="effort on each of the 9 index/middle/ring/pinky "
                         "flex joints (Nm, +inward). 4× number of joints vs "
                         "thumb-flex, so keep smaller per-joint magnitude.")
parser.add_argument("--n_effort_warmup_sec", type=float, default=0.3,
                    help="effort warmup duration after Phase 2cage closure "
                         "(cube anchor still ON). Use to verify ejection-free "
                         "before releasing anchor in Phase 3a.")
parser.add_argument("--thumb_opp", type=float, default=-1.1,
                    help="close_q value for rj_dg_1_2 (thumb opposition). "
                         "Range [-2.705, 0]. More negative = deeper opposition "
                         "(thumb reaches further to opposite side of cube).")
parser.add_argument("--thumb_13", type=float, default=0.6,
                    help="close_q value for rj_dg_1_3 (thumb proximal flex)")
parser.add_argument("--thumb_14", type=float, default=0.4,
                    help="close_q value for rj_dg_1_4 (thumb distal flex)")
parser.add_argument("--thumb_11", type=float, default=0.0,
                    help="close_q value for rj_dg_1_1 (thumb CMC abduct). "
                         "Range [-0.384, 1.344].")
parser.add_argument("--cube_size", type=float, default=0.07,
                    help="cube edge length (m). 0.07 = 7cm (default), "
                         "0.05 = 5cm. CUBE_POS and APPROACH_MOUNT z scale "
                         "automatically.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.gui:
    args.headless = True

if args.screenshot:
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
if args.screenshot:
    import numpy as np
    from PIL import Image, ImageDraw
    from isaaclab.sensors import Camera, CameraCfg

from envs.dg5fm import DG5F_RIGHT_CFG


DT = 1.0 / 120.0

# Scene — cube size from CLI (--cube_size). CUBE_POS z scales so cube
# rests on the floor; CUBE_TOP_Z auto-derives.
CUBE_SIZE = (args.cube_size, args.cube_size, args.cube_size)
CUBE_POS = (0.0, 0.0, args.cube_size / 2)
CUBE_TOP_Z = CUBE_POS[2] + CUBE_SIZE[2] / 2

# Mount→TCP offset in world frame (from 04 / CLAUDE.md; valid under the
# pre-grasp curl baked into envs/dg5fm default_joint_pos). For "fingers
# fully open" the offset is approximate but adequate for the spawn target.
MOUNT_TO_TCP_W = (+0.155, +0.030, -0.055)

# Phase 0: spawn pose
SPAWN_TCP_H = 0.15                                # TCP 15 cm above cube top
SPAWN_TCP = (CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + SPAWN_TCP_H)
SPAWN_MOUNT = (SPAWN_TCP[0] - MOUNT_TO_TCP_W[0],
               SPAWN_TCP[1] - MOUNT_TO_TCP_W[1],
               SPAWN_TCP[2] - MOUNT_TO_TCP_W[2])

# Phase 1a: descended approach pose (wrist target).
# Step 1b: align palm bottom face centre over cube xy centre, with mount z
# such that palm bottom face is ~1.5 cm above cube top.
# MOUNT_TO_PALM_BOTTOM_CENTER_W = (+0.1233, +0.002, -0.027) in world.
# For palm bottom z = cube_top + 0.015:
#   mount_xform_z = cube_top + 0.015 + 0.027 = cube_top + 0.042
# With cube_top = 0.07 (7 cm cube), mount_xform_z = 0.112.
# (Previous 5 cm cube used 0.100. Scaling +0.012 m.)
MOUNT_TO_PALM_BOTTOM_CENTER_W = (+0.1233, +0.002, -0.027)
APPROACH_MOUNT = (0.0 - MOUNT_TO_PALM_BOTTOM_CENTER_W[0],
                  0.0 - MOUNT_TO_PALM_BOTTOM_CENTER_W[1],
                  CUBE_TOP_Z + 0.042)
APPROACH_TCP = (APPROACH_MOUNT[0] + MOUNT_TO_TCP_W[0],
                APPROACH_MOUNT[1] + MOUNT_TO_TCP_W[1],
                APPROACH_MOUNT[2] + MOUNT_TO_TCP_W[2])  # for logging only
APPROACH_TCP_H = APPROACH_TCP[2] - CUBE_TOP_Z  # for logging only

# Closure target patterns (from 04). For Phase 1b we use these × 0.3.
CLOSURE_PATTERNS = {
    "rj_dg_[2-5]_2": 1.0,
    "rj_dg_[2-5]_3": 1.0,
    "rj_dg_[2-5]_4": 0.6,
    "rj_dg_1_1":     1.0,
    "rj_dg_1_2":    -1.0,
    "rj_dg_1_3":    -1.0,
    "rj_dg_1_4":    -0.6,
}
PREGRASP_RATIO = 0.3

CUBE_CFG = RigidObjectCfg(
    prim_path="/World/cube",
    spawn=sim_utils.CuboidCfg(
        size=CUBE_SIZE,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
)


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.4, 0.4, 0.30], target=[0.0, 0.0, 0.10])
    if not args.no_ground:
        sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    cube = RigidObject(CUBE_CFG)

    camera = None
    if args.screenshot:
        for i in range(4):
            sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
        cam_cfg = CameraCfg(
            prim_path="/World/Cam_.*/Sensor",
            update_period=0, height=480, width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
            ),
        )
        camera = Camera(cfg=cam_cfg)

    sim.reset()

    device = hand.device
    # Open fingers: all joint targets at 0. The envs/dg5fm default has
    # pre-curl baked in; we override here so Phase 0 starts from a true
    # fully-open pose, well clear of the cube.
    if args.screenshot:
        import numpy as np  # local for use below
    open_q = torch.zeros_like(hand.data.default_joint_pos)

    # held_q: joint position target captured at the END of Phase 2cage close
    # ramp (= actual joint_pos at that moment, since cube collision blocks PD
    # from reaching close_q). Using held_q as the position target in 3a/4
    # hold + lift makes PD push ≈ 0 there, so grip force comes purely from
    # effort feedforward → no jitter from PD fighting the contact constraint.
    # Stays None unless we ran Phase 2cage.
    held_q = None

    # Build mount pose tensor (translation + quat). Reuse the default
    # rotation from envs/dg5fm (set at spawn time before reset).
    root_quat = hand.data.root_quat_w.clone()
    pose = torch.cat(
        [torch.tensor([SPAWN_MOUNT], device=device, dtype=torch.float),
         root_quat], dim=-1)

    # Apply spawn pose + open joints.
    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(open_q.clone())

    TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]
    # Tip offsets from each distal phalanx's body origin to the actual
    # fingertip surface, in the distal LINK frame (from URDF rj_dg_*_tip
    # origin). thumb tip extends in +Y; index/middle/ring/pinky in +Z.
    TIP_OFFSETS_LOCAL = [
        (0.0, 0.0363, 0.0),    # thumb  rj_dg_1_tip
        (0.0, 0.0, 0.0255),    # index  rj_dg_2_tip
        (0.0, 0.0, 0.0255),    # middle rj_dg_3_tip
        (0.0, 0.0, 0.0255),    # ring   rj_dg_4_tip
        (0.0, 0.0, 0.0363),    # pinky  rj_dg_5_tip
    ]
    TIP_OFFSETS_T = torch.tensor(TIP_OFFSETS_LOCAL, device=device, dtype=torch.float)

    def actual_tips_world():
        """Return (5, 3) tensor of true fingertip-surface world positions,
        correcting body_pos_w (which is the distal body origin = PIP joint)
        by the per-finger local offset rotated into world via body_quat_w."""
        body_pos = hand.data.body_pos_w[0, TIP_IDX]      # (5, 3)
        body_quat = hand.data.body_quat_w[0, TIP_IDX]    # (5, 4) wxyz
        # Rotate each local offset by its body's world quaternion.
        # quat_apply(v, q) where q=(w,x,y,z), v=(x,y,z):
        #   t = 2 * cross(q.xyz, v)
        #   v' = v + q.w * t + cross(q.xyz, t)
        qw = body_quat[:, 0:1]
        qxyz = body_quat[:, 1:]
        t = 2.0 * torch.cross(qxyz, TIP_OFFSETS_T, dim=1)
        rotated = TIP_OFFSETS_T + qw * t + torch.cross(qxyz, t, dim=1)
        return body_pos + rotated

    def report(label, target_mount):
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        # Corrected fingertip-surface positions (per-link tip offset rotated
        # by body_quat). Replaces previous body-origin (PIP joint) distance.
        tips_w = actual_tips_world()
        dists = [float((tips_w[i] - cp_t).norm()) for i in range(5)]
        cmd_err = sum((rp[i] - target_mount[i]) ** 2 for i in range(3)) ** 0.5
        cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        print(f"  [{label:16s}] mount=({rp[0]:+.4f},{rp[1]:+.4f},{rp[2]:+.4f})  "
              f"cube=({cp[0]:+.4f},{cp[1]:+.4f},{cp[2]:+.4f})  "
              f"tip-cube min={min(dists):.3f}  cmd-err={cmd_err:.5f}  "
              f"cube-drift={cube_drift:.5f}")

    # Build closure_q + pregrasp_q (closure × 0.3) for Phase 1b.
    closure_q = torch.zeros_like(open_q)
    for pattern, value in CLOSURE_PATTERNS.items():
        pat = re.compile(pattern)
        for i, name in enumerate(hand.joint_names):
            if pat.fullmatch(name):
                closure_q[0, i] = value
    pregrasp_q = closure_q * PREGRASP_RATIO

    def make_pose(mount_xyz):
        return torch.cat(
            [torch.tensor([mount_xyz], device=device, dtype=torch.float),
             root_quat], dim=-1)

    # Hard anchor: write_root_pose_to_sim sets position only; write_root_-
    # velocity_to_sim zeros the linear+angular velocity so joint-torque
    # reactions don't accumulate momentum on the root each step.
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    # Grip-effort feedforward map (used by Phase 2cage effort warmup + 3a/4
    # loops + screenshot/GUI hold). Per-group magnitudes so thumb (2 flex
    # joints) can produce force comparable to 4-fingers (9 joints) — uniform
    # effort produces 4.5:1 imbalance that pushes cube off-axis.
    THUMB_FLEX_JOINTS = ["rj_dg_1_3", "rj_dg_1_4"]
    THUMB_OPP_JOINT = "rj_dg_1_2"  # negative effort = press toward cube -x
    FINGER_FLEX_JOINTS = [
        "rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4",
        "rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4",
        "rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4",
        "rj_dg_5_3", "rj_dg_5_4",
    ]

    e_thumb_flex   = max(args.grip_effort_thumb_flex, 0.0)
    e_thumb_opp    = max(args.grip_effort_thumb_opp, 0.0)
    e_fingers      = max(args.grip_effort_fingers, 0.0)
    use_per_group  = (e_thumb_flex + e_thumb_opp + e_fingers) > 0.0
    use_uniform    = (not use_per_group) and args.grip_effort > 0.0

    grip_effort_t = torch.zeros_like(open_q)
    if use_per_group:
        for n in THUMB_FLEX_JOINTS:
            grip_effort_t[0, hand.joint_names.index(n)] = e_thumb_flex
        grip_effort_t[0, hand.joint_names.index(THUMB_OPP_JOINT)] = -e_thumb_opp
        for n in FINGER_FLEX_JOINTS:
            grip_effort_t[0, hand.joint_names.index(n)] = e_fingers
    elif use_uniform:
        for n in THUMB_FLEX_JOINTS + FINGER_FLEX_JOINTS:
            grip_effort_t[0, hand.joint_names.index(n)] = args.grip_effort

    grip_effort_active = use_per_group or use_uniform

    def apply_grip_effort(scale=1.0):
        """Apply feedforward effort. scale ∈ [0, 1] ramps to avoid step
        chatter. Per-group magnitudes (thumb-flex / thumb-opp / fingers)
        balance the 4.5:1 joint-count asymmetry."""
        if not grip_effort_active:
            return
        if scale >= 1.0 - 1e-9:
            hand.set_joint_effort_target(grip_effort_t)
        else:
            hand.set_joint_effort_target(grip_effort_t * float(scale))

    # Cube anchor (--no_ground mode): without a ground plane the cube
    # would otherwise fall under gravity, so we anchor it the same way
    # as the hand mount — pose + zero velocity every step. Explicitly
    # reset cube to its init position now so the anchor snapshot is
    # the intended spawn pose, not a post-reset drift.
    cube_init_pose = torch.tensor(
        [[CUBE_POS[0], CUBE_POS[1], CUBE_POS[2], 1.0, 0.0, 0.0, 0.0]],
        device=device, dtype=torch.float)
    cube_zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float)
    if args.no_ground:
        cube.write_root_pose_to_sim(cube_init_pose)
        cube.write_root_velocity_to_sim(cube_zero_vel)
    cube_anchor_pose = cube_init_pose
    # Wrap in list so inner function can mutate (Phase 3a releases anchor).
    anchor_cube_state = [args.no_ground]

    def anchor_cube_step():
        if anchor_cube_state[0]:
            cube.write_root_pose_to_sim(cube_anchor_pose)
            cube.write_root_velocity_to_sim(cube_zero_vel)

    def step_phase(n_steps, mount_from, mount_to, q_from, q_to, label_prefix,
                   report_every=0.25):
        samples = [int(n_steps * f) for f in (0.25, 0.5, 0.75, 1.0)]
        for k in range(n_steps):
            t = (k + 1) / n_steps
            m = tuple(mount_from[i] + (mount_to[i] - mount_from[i]) * t
                      for i in range(3))
            q = q_from + (q_to - q_from) * t
            hand.write_root_pose_to_sim(make_pose(m))
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            if (k + 1) in samples:
                report(f"{label_prefix} t={(k + 1) * DT:.2f}s", m)
        return mount_to, q_to

    print()
    print("=" * 80)
    print(f"Phased Stage 1 (up to phase {args.max_phase})")
    print("=" * 80)
    print(f"  cube         : pos={CUBE_POS}  size={CUBE_SIZE[0]}m  top_z={CUBE_TOP_Z}")
    print(f"  spawn TCP    : {SPAWN_TCP}  (cube_top + {SPAWN_TCP_H}m)")
    print(f"  spawn mount  : {SPAWN_MOUNT}")
    print(f"  approach TCP : {APPROACH_TCP}  (cube_top + {APPROACH_TCP_H}m)")
    print(f"  approach mnt : {APPROACH_MOUNT}")
    print(f"  pregrasp_ratio={PREGRASP_RATIO}  closure_pattern={CLOSURE_PATTERNS}")
    print()
    report("spawn", SPAWN_MOUNT)

    # ---- Phase 0: settle at spawn ----
    n_settle = int(args.n_settle_sec / DT)
    step_phase(n_settle, SPAWN_MOUNT, SPAWN_MOUNT, open_q, open_q, "P0 settle")
    rp0 = hand.data.root_pos_w[0].cpu().tolist()
    cp0 = cube.data.root_pos_w[0].cpu().tolist()
    p0_mount_drift = sum((rp0[i] - SPAWN_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
    p0_cube_drift = sum((cp0[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
    p0_ok = p0_mount_drift < 1e-3 and p0_cube_drift < 1e-3
    print(f"\nPhase 0 result: mount_drift={p0_mount_drift:.5f}  "
          f"cube_drift={p0_cube_drift:.5f}  -> {'PASS' if p0_ok else 'FAIL'}\n")

    if args.max_phase == "0":
        if args.gui:
            print("GUI open — close to exit.")
            while simulation_app.is_running():
                hand.write_root_pose_to_sim(pose)
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(open_q)
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                sim.step()
                hand.update(DT)
                cube.update(DT)
        simulation_app.close()
        return

    # ---- Phase 1a: wrist descent, fingers stay open ----
    n_approach = int(args.n_approach_sec / DT)
    step_phase(n_approach, SPAWN_MOUNT, APPROACH_MOUNT, open_q, open_q,
               "P1a descend")
    rp = hand.data.root_pos_w[0].cpu().tolist()
    cp = cube.data.root_pos_w[0].cpu().tolist()
    p1a_mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
    p1a_cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
    p1a_ok = p1a_mount_err < 1e-3 and p1a_cube_drift < 1e-3
    print(f"\nPhase 1a result: mount_err={p1a_mount_err:.5f}  "
          f"cube_drift={p1a_cube_drift:.5f}  -> {'PASS' if p1a_ok else 'FAIL'}\n")

    if args.max_phase == "1a":
        if args.gui:
            print("GUI open — close to exit.")
            while simulation_app.is_running():
                hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(open_q)
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                sim.step()
                hand.update(DT)
                cube.update(DT)
        simulation_app.close()
        return

    # ---- Phase 1b: finger pre-grasp curl (open -> closure*0.3) ----
    n_curl = int(args.n_curl_sec / DT)
    step_phase(n_curl, APPROACH_MOUNT, APPROACH_MOUNT, open_q, pregrasp_q,
               "P1b curl")
    rp = hand.data.root_pos_w[0].cpu().tolist()
    cp = cube.data.root_pos_w[0].cpu().tolist()
    cp_t = cube.data.root_pos_w[0]
    tips_w = actual_tips_world()
    dists = [float((tips_w[i] - cp_t).norm()) for i in range(5)]
    p1b_mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
    p1b_cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
    p1b_min_tip = min(dists)
    p1b_ok = (p1b_mount_err < 1e-3 and p1b_cube_drift < 1e-3
              and p1b_min_tip > 0.02)
    print(f"\nPhase 1b result: mount_err={p1b_mount_err:.5f}  "
          f"cube_drift={p1b_cube_drift:.5f}  tip-cube min={p1b_min_tip:.3f}  "
          f"-> {'PASS' if p1b_ok else 'FAIL'}")
    print(f"  per-finger tip-cube: thumb={dists[0]:.3f}  index={dists[1]:.3f}  "
          f"middle={dists[2]:.3f}  ring={dists[3]:.3f}  pinky={dists[4]:.3f}")
    # Palm bottom centre vs cube xy alignment check (Step 1b metric).
    palm_bottom_world = (
        rp[0] + MOUNT_TO_PALM_BOTTOM_CENTER_W[0],
        rp[1] + MOUNT_TO_PALM_BOTTOM_CENTER_W[1],
        rp[2] + MOUNT_TO_PALM_BOTTOM_CENTER_W[2])
    palm_cube_xy_dist = (
        (palm_bottom_world[0] - cp[0]) ** 2
        + (palm_bottom_world[1] - cp[1]) ** 2) ** 0.5
    print(f"  palm bottom centre world: ({palm_bottom_world[0]:+.4f},"
          f"{palm_bottom_world[1]:+.4f},{palm_bottom_world[2]:+.4f})")
    print(f"  palm-cube xy distance: {palm_cube_xy_dist:.4f} m  "
          f"(target < 0.02 m)")

    # ---- Phase 2cage: 5-finger enveloping closure with contact freeze ----
    if args.max_phase in ("2cage", "3a", "4"):
        # Moderate close target. Stronger (max-flex) variants ejected the
        # cube; weaker doesn't contact at all. This is the goldilocks zone.
        close_q = pregrasp_q.clone()
        close_q[0, hand.joint_names.index("rj_dg_1_1")] = args.thumb_11
        close_q[0, hand.joint_names.index("rj_dg_1_2")] = args.thumb_opp
        close_q[0, hand.joint_names.index("rj_dg_1_3")] = args.thumb_13
        close_q[0, hand.joint_names.index("rj_dg_1_4")] = args.thumb_14
        for f in (2, 3, 4):
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_2")] = 1.6
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_3")] = 0.8
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_4")] = 0.5
        close_q[0, hand.joint_names.index("rj_dg_5_1")] = 0.5
        close_q[0, hand.joint_names.index("rj_dg_5_3")] = 1.5
        close_q[0, hand.joint_names.index("rj_dg_5_4")] = 0.5

        # Per-finger joints we'll freeze on contact.
        FINGER_JOINTS = {
            "thumb":  ["rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4"],
            "index":  ["rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4"],
            "middle": ["rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4"],
            "ring":   ["rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4"],
            "pinky":  ["rj_dg_5_1", "rj_dg_5_3", "rj_dg_5_4"],
        }
        FINGER_TIP_IDX = {"thumb": 0, "index": 1, "middle": 2,
                          "ring": 3, "pinky": 4}
        joint_idx_per_finger = {
            f: [hand.joint_names.index(n) for n in names]
            for f, names in FINGER_JOINTS.items()
        }

        CUBE_HALF = CUBE_SIZE[0] / 2
        def dist_to_cube_surface(p):
            cx, cy, cz = cube.data.root_pos_w[0].cpu().tolist()
            dx = max(abs(p[0] - cx) - CUBE_HALF, 0.0)
            dy = max(abs(p[1] - cy) - CUBE_HALF, 0.0)
            dz = max(abs(p[2] - cz) - CUBE_HALF, 0.0)
            return (dx * dx + dy * dy + dz * dz) ** 0.5

        n_close = int(args.n_close_sec / DT)
        frozen_q = pregrasp_q.clone()
        finger_frozen = {f: False for f in FINGER_JOINTS}

        print()
        print("Phase 2cage — 5-finger enveloping closure (no_ground + cube anchor)")
        sample_steps = [int(n_close * f) for f in (0.25, 0.5, 0.75, 1.0)]
        for k in range(n_close):
            t = (k + 1) / n_close
            q = pregrasp_q + (close_q - pregrasp_q) * t
            for f, names in FINGER_JOINTS.items():
                if finger_frozen[f]:
                    for ji in joint_idx_per_finger[f]:
                        q[0, ji] = frozen_q[0, ji]
            hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            tips = actual_tips_world().cpu().numpy()
            for f, tip_i in FINGER_TIP_IDX.items():
                if finger_frozen[f]:
                    continue
                d_surf = dist_to_cube_surface(tips[tip_i])
                if d_surf < args.contact_eps:
                    finger_frozen[f] = True
                    for ji in joint_idx_per_finger[f]:
                        frozen_q[0, ji] = hand.data.joint_pos[0, ji]
                    print(f"  [t={t * args.n_close_sec:.2f}s] FREEZE {f:<6} "
                          f"(tip d_surf={d_surf:.4f})")
            if (k + 1) in sample_steps:
                rp = hand.data.root_pos_w[0].cpu().tolist()
                cp = cube.data.root_pos_w[0].cpu().tolist()
                d_surf_all = [dist_to_cube_surface(tips[i]) for i in range(5)]
                cmd_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
                cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
                print(f"  [t={(k + 1) * DT:.2f}s] tip-cube_surface min={min(d_surf_all):.4f}  "
                      f"thumb_z={tips[0][2]:+.4f}  "
                      f"cmd_err={cmd_err:.5f}  cube_drift={cube_drift:.5f}  "
                      f"frozen={sum(finger_frozen.values())}/5")

        # Capture joint_pos at end of close ramp IMMEDIATELY (before any
        # settle phase). This is the position PD reached against the cube
        # collision — using it as the target makes PD push ≈ 0, so the only
        # restoring force is damping, which then absorbs the contact-induced
        # oscillation. (Earlier attempt held target = close_q during settle,
        # but close_q is unreachable past the cube surface, so PD kept
        # pushing through every settle step and the oscillation never died.)
        held_q = hand.data.joint_pos.clone()

        # Post-close settle: target = held_q (PD push 0), cube anchor on,
        # no effort yet. Damping (0.2) takes a few hundred ms to drain
        # contact-bounce kinetic energy. Joint_pos may drift slightly but
        # held_q reference stays put.
        n_post_settle = int(0.6 / DT)
        for k in range(n_post_settle):
            hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(held_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)

        # Final report
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        tips = actual_tips_world().cpu().numpy()
        dists_surface = [dist_to_cube_surface(tips[i]) for i in range(5)]
        p2_mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
        p2_cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        n_contact = sum(1 for f in finger_frozen if finger_frozen[f])
        cage_ok = p2_cube_drift < 0.010 and n_contact >= 3
        print()
        print("Phase 2cage final result:")
        print(f"  mount_err     = {p2_mount_err:.5f}  (target < 0.005)")
        print(f"  cube_drift    = {p2_cube_drift:.5f}  (target < 0.01)")
        print(f"  cube center   : ({cp[0]:+.4f},{cp[1]:+.4f},{cp[2]:+.4f})")
        print(f"  fingers frozen: {n_contact}/5 ({finger_frozen})")
        print(f"  cage verdict  : {'OK' if cage_ok else 'INSUFFICIENT'}")
        print(f"  per-finger:")
        names = ["thumb", "index", "middle", "ring", "pinky"]
        for nm, t, ds in zip(names, tips, dists_surface):
            print(f"    {nm:<6} tip=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})  "
                  f"d_surface={ds:.4f}")
        # thumb z check (ground avoidance verification)
        print()
        print(f"  thumb_tip z = {tips[0][2]:+.4f}  "
              f"(ground reference: --no_ground means no collider, but kinematic z still tracked)")

        # ---- Effort warmup (between 2cage close end and 3a release) ----
        # Cube anchor STILL ON here — verifies effort doesn't blow up the
        # articulation before we test against gravity. Skipped if
        # --grip_effort = 0 (legacy behavior).
        if args.max_phase in ("3a", "4") and grip_effort_active:
            print()
            if use_per_group:
                print(f"Effort warmup — per-group: thumb_flex={e_thumb_flex:.3f}, "
                      f"thumb_opp={-e_thumb_opp:.3f}, fingers={e_fingers:.3f} Nm "
                      f"for {args.n_effort_warmup_sec:.2f}s (anchor ON)")
            else:
                print(f"Effort warmup — uniform grip_effort={args.grip_effort:.3f} Nm "
                      f"to 13 flex joints for {args.n_effort_warmup_sec:.2f}s "
                      f"(cube anchor STILL ON)")
            cube_before = cube.data.root_pos_w[0].cpu().tolist()
            mount_before = hand.data.root_pos_w[0].cpu().tolist()
            n_warm = int(args.n_effort_warmup_sec / DT)
            for k in range(n_warm):
                # Linear ramp 0 → 1 over the warmup duration so effort doesn't
                # step-input on contacting fingers (avoids initial chatter).
                scale = (k + 1) / n_warm
                hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(held_q)
                apply_grip_effort(scale=scale)
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                anchor_cube_step()
                sim.step()
                hand.update(DT)
                cube.update(DT)
            cube_after = cube.data.root_pos_w[0].cpu().tolist()
            mount_after = hand.data.root_pos_w[0].cpu().tolist()
            cube_warm_drift = sum((cube_after[i] - cube_before[i]) ** 2
                                  for i in range(3)) ** 0.5
            mount_warm_err = sum((mount_after[i] - APPROACH_MOUNT[i]) ** 2
                                 for i in range(3)) ** 0.5
            # NOTE: cube anchor is ON during warmup so cube_drift here will
            # generally be ~0 by construction. The signal is mount_err + any
            # articulation instability symptoms (large drift > 0.01 = ejection
            # of cube against anchor enforcement, sign of over-strong effort).
            print(f"  cube drift during warmup = {cube_warm_drift:.5f}  "
                  f"(anchored — should be ~0)")
            print(f"  mount err during warmup  = {mount_warm_err:.5f}  "
                  f"(target < 0.005)")

        # ---- Phase 3a / 4: release cube anchor, hold ----
        if args.max_phase in ("3a", "4"):
            print()
            print(f"Phase 3a — RELEASE cube anchor, hold {args.n_hold_sec}s (gravity on cube)")
            anchor_cube_state[0] = False
            # Snapshot cube z at anchor release.
            cube_z0 = cube.data.root_pos_w[0, 2].item()
            cube_xy0 = cube.data.root_pos_w[0, :2].cpu().tolist()
            print(f"  cube z at release: {cube_z0:+.4f}")
            # Hold finger target at close_q so PD continues to apply grip
            # force. Mount stays anchored.
            n_hold = int(args.n_hold_sec / DT)
            sample_steps = [int(n_hold * f) for f in (0.1, 0.3, 0.5, 0.7, 1.0)]
            for k in range(n_hold):
                hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(held_q)
                apply_grip_effort()
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                anchor_cube_step()  # no-op now (anchor released)
                sim.step()
                hand.update(DT)
                cube.update(DT)
                if (k + 1) in sample_steps:
                    cp = cube.data.root_pos_w[0].cpu().tolist()
                    rp = hand.data.root_pos_w[0].cpu().tolist()
                    dz = cp[2] - cube_z0
                    dxy = ((cp[0] - cube_xy0[0]) ** 2 + (cp[1] - cube_xy0[1]) ** 2) ** 0.5
                    cmd_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
                    print(f"  [t={(k + 1) * DT:.2f}s] cube=({cp[0]:+.4f},{cp[1]:+.4f},{cp[2]:+.4f})  "
                          f"Δz={dz:+.4f}  Δxy={dxy:+.4f}  mount_err={cmd_err:.5f}")
            # Final report
            cp_final = cube.data.root_pos_w[0].cpu().tolist()
            rp_final = hand.data.root_pos_w[0].cpu().tolist()
            tips_final = actual_tips_world().cpu().numpy()
            d_surf_final = [dist_to_cube_surface(tips_final[i]) for i in range(5)]
            cube_dz = cp_final[2] - cube_z0
            cube_fall_speed_avg = abs(cube_dz) / args.n_hold_sec
            free_fall_dz = -0.5 * 9.81 * args.n_hold_sec ** 2  # gravity-only baseline
            print()
            print("Phase 3a final result:")
            print(f"  cube release z       = {cube_z0:+.4f}")
            print(f"  cube z after {args.n_hold_sec}s = {cp_final[2]:+.4f}  "
                  f"(Δz = {cube_dz:+.4f})")
            print(f"  free-fall baseline   = Δz = {free_fall_dz:+.4f}  "
                  f"(if no grip at all, cube would fall this much)")
            print(f"  cube xy drift        = ({cp_final[0]:+.4f},{cp_final[1]:+.4f})")
            print(f"  mount_err            = {sum((rp_final[i]-APPROACH_MOUNT[i])**2 for i in range(3))**0.5:.5f}")
            for nm, ds in zip(["thumb","index","middle","ring","pinky"], d_surf_final):
                print(f"  {nm:<6} d_surface = {ds:.4f}")
            held = abs(cube_dz) < 0.02 and cp_final[2] > -0.05  # didn't fall far
            print(f"  HOLD verdict         = {'CUBE HELD' if held else 'CUBE FELL'}")

        # ---- Phase 4: lift mount z, cube should follow if grasp is solid ----
        if args.max_phase == "4":
            mount_lift = (APPROACH_MOUNT[0], APPROACH_MOUNT[1],
                          APPROACH_MOUNT[2] + args.lift_dz)
            n_lift = int(args.n_lift_sec / DT)
            cube_at_lift_start = cube.data.root_pos_w[0].cpu().tolist()
            print()
            print(f"Phase 4 — lift mount z by {args.lift_dz:.2f}m over "
                  f"{args.n_lift_sec:.1f}s (cube anchor stays released)")
            print(f"  mount target end: {mount_lift}")
            print(f"  cube z at lift start: {cube_at_lift_start[2]:+.4f}")
            sample_steps = [int(n_lift * f) for f in (0.25, 0.5, 0.75, 1.0)]
            for k in range(n_lift):
                t = (k + 1) / n_lift
                mz = APPROACH_MOUNT[2] + args.lift_dz * t
                mount_pose_now = make_pose((APPROACH_MOUNT[0], APPROACH_MOUNT[1], mz))
                hand.write_root_pose_to_sim(mount_pose_now)
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(held_q)
                apply_grip_effort()
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                anchor_cube_step()  # no-op, cube free
                sim.step()
                hand.update(DT)
                cube.update(DT)
                if (k + 1) in sample_steps:
                    cp = cube.data.root_pos_w[0].cpu().tolist()
                    rp = hand.data.root_pos_w[0].cpu().tolist()
                    cube_lift_so_far = cp[2] - cube_at_lift_start[2]
                    print(f"  [lift t={(k + 1) * DT:.2f}s] mount_z={rp[2]:+.4f}  "
                          f"cube_z={cp[2]:+.4f}  cube_lift_Δ={cube_lift_so_far:+.4f}  "
                          f"cube_xy=({cp[0]:+.4f},{cp[1]:+.4f})")

            # Lifted hold: keep mount at lifted height, verify cube stays.
            n_lh = int(0.5 / DT)
            for _ in range(n_lh):
                hand.write_root_pose_to_sim(make_pose(mount_lift))
                hand.write_root_velocity_to_sim(zero_root_vel)
                hand.set_joint_position_target(held_q)
                apply_grip_effort()
                hand.write_data_to_sim()
                cube.write_data_to_sim()
                anchor_cube_step()
                sim.step()
                hand.update(DT)
                cube.update(DT)

            # Final lift verdict
            cp_end = cube.data.root_pos_w[0].cpu().tolist()
            cube_lift_total = cp_end[2] - CUBE_POS[2]  # vs original cube spawn z
            rp_end = hand.data.root_pos_w[0].cpu().tolist()
            tips_end = actual_tips_world().cpu().numpy()
            d_surf_end = [dist_to_cube_surface(tips_end[i]) for i in range(5)]
            print()
            print("Phase 4 final result:")
            print(f"  mount z end       = {rp_end[2]:+.4f}  (target {mount_lift[2]:+.4f})")
            print(f"  cube z end        = {cp_end[2]:+.4f}  (init {CUBE_POS[2]:+.4f})")
            print(f"  cube lift total   = {cube_lift_total:+.4f} m  (target > 0.075)")
            print(f"  cube xy end       = ({cp_end[0]:+.4f},{cp_end[1]:+.4f})")
            for nm, ds in zip(["thumb","index","middle","ring","pinky"], d_surf_end):
                print(f"  {nm:<6} d_surface = {ds:.4f}")
            lift_ok = cube_lift_total > 0.075
            print(f"  LIFT verdict      = {'STAGE 1 GRASP OK' if lift_ok else 'CUBE NOT LIFTED'}")

    # ---- Phase 2: full tripod closure with per-finger contact freeze ----
    if args.max_phase == "2":
        # Strong tripod close target.
        close_q = pregrasp_q.clone()  # carry over the pre-grasp curl on others
        close_q[0, hand.joint_names.index("rj_dg_1_2")] = -1.1
        close_q[0, hand.joint_names.index("rj_dg_1_3")] = 0.6
        close_q[0, hand.joint_names.index("rj_dg_1_4")] = 0.4
        for f in (2, 3):
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_2")] = 1.6
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_3")] = 0.8
            close_q[0, hand.joint_names.index(f"rj_dg_{f}_4")] = 0.5
        # ring + pinky: keep pregrasp values

        # Per-finger joint indices (the ones we ramp + freeze on contact).
        FINGER_JOINTS = {
            "thumb":  ["rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4"],
            "index":  ["rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4"],
            "middle": ["rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4"],
        }
        FINGER_TIP_IDX = {"thumb": 0, "index": 1, "middle": 2}  # into TIP_IDX
        joint_idx_per_finger = {
            f: [hand.joint_names.index(n) for n in names]
            for f, names in FINGER_JOINTS.items()
        }

        CUBE_HALF = CUBE_SIZE[0] / 2
        def dist_to_cube_surface(p):
            cx, cy, cz = cube.data.root_pos_w[0].cpu().tolist()
            dx = max(abs(p[0] - cx) - CUBE_HALF, 0.0)
            dy = max(abs(p[1] - cy) - CUBE_HALF, 0.0)
            # cube z extent: [cz - half, cz + half]
            dz = max(abs(p[2] - cz) - CUBE_HALF, 0.0)
            return (dx * dx + dy * dy + dz * dz) ** 0.5

        n_close = int(args.n_close_sec / DT)
        frozen_q = pregrasp_q.clone()       # value at last update for frozen fingers
        finger_frozen = {f: False for f in FINGER_JOINTS}
        finger_frozen_t = {f: 1.0 for f in FINGER_JOINTS}  # ramp fraction when frozen

        print()
        print("Phase 2 — full tripod closure (ramp open→close, freeze on contact)")
        sample_steps = [int(n_close * f) for f in (0.25, 0.5, 0.75, 1.0)]
        for k in range(n_close):
            t = (k + 1) / n_close
            # Build target: pregrasp -> close, but freeze each finger's
            # joints at frozen_q values if that finger is in contact.
            q = pregrasp_q + (close_q - pregrasp_q) * t
            for f, names in FINGER_JOINTS.items():
                if finger_frozen[f]:
                    for ji in joint_idx_per_finger[f]:
                        q[0, ji] = frozen_q[0, ji]
            hand.write_root_pose_to_sim(make_pose(APPROACH_MOUNT))
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            # Per-finger contact check on actual tip surface.
            tips = actual_tips_world().cpu().numpy()
            for f, tip_i in FINGER_TIP_IDX.items():
                if finger_frozen[f]:
                    continue
                d_surf = dist_to_cube_surface(tips[tip_i])
                if d_surf < args.contact_eps:
                    finger_frozen[f] = True
                    finger_frozen_t[f] = t
                    # Snapshot current joint values to hold at.
                    for ji in joint_idx_per_finger[f]:
                        frozen_q[0, ji] = hand.data.joint_pos[0, ji]
                    print(f"  [t={t * args.n_close_sec:.2f}s] FREEZE {f:<6} "
                          f"(tip d_surf={d_surf:.4f})")
            if (k + 1) in sample_steps:
                rp = hand.data.root_pos_w[0].cpu().tolist()
                cp = cube.data.root_pos_w[0].cpu().tolist()
                cp_t = cube.data.root_pos_w[0]
                dists = [float((torch.tensor(tips[i], device=device) - cp_t).norm()) for i in range(5)]
                d_surf_min = min(dist_to_cube_surface(tips[i]) for i in range(5))
                cmd_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
                cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
                print(f"  [t={(k + 1) * DT:.2f}s] tip-cube_center min={min(dists):.3f}  "
                      f"tip-cube_surface min={d_surf_min:.4f}  "
                      f"cmd_err={cmd_err:.5f}  cube_drift={cube_drift:.5f}")

        # Final report.
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        tips = actual_tips_world().cpu().numpy()
        dists_center = [float(((torch.tensor(tips[i], device=device)) - cp_t).norm()) for i in range(5)]
        dists_surface = [dist_to_cube_surface(tips[i]) for i in range(5)]
        p2_mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
        p2_cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        n_contact = sum(1 for f in finger_frozen if finger_frozen[f])
        print()
        print("Phase 2 final result:")
        print(f"  mount_err     = {p2_mount_err:.5f}  (target < 0.005)")
        print(f"  cube_drift    = {p2_cube_drift:.5f}  (small = wrap, large = push)")
        print(f"  cube center   : ({cp[0]:+.4f},{cp[1]:+.4f},{cp[2]:+.4f})")
        print(f"  fingers frozen: {n_contact}/3 thumb+index+middle ({finger_frozen})")
        print(f"  per-finger:")
        names = ["thumb", "index", "middle", "ring", "pinky"]
        for nm, t, dc, ds in zip(names, tips, dists_center, dists_surface):
            print(f"    {nm:<6} tip=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})  "
                  f"d_center={dc:.3f}  d_surface={ds:.4f}")
        # Opposition check: thumb vs (index, middle) on opposite sides of cube
        thumb_x = tips[0][0] - cp[0]
        index_x = tips[1][0] - cp[0]
        middle_x = tips[2][0] - cp[0]
        opp_x = thumb_x * index_x < 0 and thumb_x * middle_x < 0
        thumb_y = tips[0][1] - cp[1]
        index_y = tips[1][1] - cp[1]
        opp_y = thumb_y * index_y < 0
        print(f"  opposition check (x-axis): thumb_x={thumb_x:+.3f} "
              f"index_x={index_x:+.3f} middle_x={middle_x:+.3f} "
              f"-> opposite_x={opp_x}")
        print(f"  opposition check (y-axis): thumb_y={thumb_y:+.3f} "
              f"index_y={index_y:+.3f} -> opposite_y={opp_y}")

        # ---- Yaw analysis ----
        # Approach vectors (xy projection): from finger tip toward cube
        # center. For true opposition, thumb_vec and fingers_vec should be
        # ~180° apart in the XY plane.
        import math
        thumb_vec_xy = (cp[0] - tips[0][0], cp[1] - tips[0][1])
        index_vec_xy = (cp[0] - tips[1][0], cp[1] - tips[1][1])
        middle_vec_xy = (cp[0] - tips[2][0], cp[1] - tips[2][1])
        # Average of index + middle
        fingers_vec_xy = ((index_vec_xy[0] + middle_vec_xy[0]) / 2,
                          (index_vec_xy[1] + middle_vec_xy[1]) / 2)

        def angle_deg(v):
            return math.degrees(math.atan2(v[1], v[0]))

        def signed_angle_between(a, b):
            # Returns angle from a to b in degrees, range (-180, 180].
            cross = a[0] * b[1] - a[1] * b[0]
            dot   = a[0] * b[0] + a[1] * b[1]
            return math.degrees(math.atan2(cross, dot))

        a_thumb = angle_deg(thumb_vec_xy)
        a_fingers = angle_deg(fingers_vec_xy)
        between = signed_angle_between(thumb_vec_xy, fingers_vec_xy)
        print()
        print("  Yaw analysis (XY plane, vectors from tip toward cube):")
        print(f"    thumb_approach_dir   = ({thumb_vec_xy[0]:+.3f},{thumb_vec_xy[1]:+.3f})  "
              f"angle={a_thumb:+.1f}°")
        print(f"    fingers_approach_dir = ({fingers_vec_xy[0]:+.3f},{fingers_vec_xy[1]:+.3f})  "
              f"angle={a_fingers:+.1f}°")
        print(f"    signed angle (thumb -> fingers): {between:+.1f}°  "
              f"(target ±180° for true opposition)")
        # Required hand yaw rotation (about world Z) so that thumb ends up
        # on the opposite side of fingers (i.e., the angle becomes 180°).
        # Rotating the hand by +yaw rotates BOTH thumb and fingers approach
        # vectors by +yaw. So `between` is invariant under yaw — we need to
        # rotate hand so the BISECTOR of thumb/fingers approach vectors
        # ends up aligned with where the missing-opposition direction is.
        # In practice, this means rotating so thumb_vec_xy ends up opposite
        # to fingers_vec_xy along the line through cube. Simpler heuristic:
        # current thumb-fingers angle is `between`. Target 180°. The yaw
        # rotation can't directly change `between` (yaw rotates both).
        # What yaw CAN do is reorient the WHOLE hand so the thumb/fingers
        # pair faces a different direction. The pair-angle stays the same,
        # but where it sits relative to cube changes.
        # Reframe: True opposition requires that thumb and fingers be on
        # opposite sides — yaw can't fix this if pair-angle is geometrically
        # ~90° (it's a hand kinematic limit). Reported here so the user can
        # judge.
        print(f"  NOTE: yaw rotates BOTH approach vectors equally. The "
              f"thumb-fingers pair-angle is a fixed hand kinematic property "
              f"under the current closure target. If pair-angle != 180°, "
              f"yaw alone cannot achieve opposition — needs different "
              f"closure target.")

    # ---- Phase 2a: Stage A — gradual thumb opposition rotation only ----
    if args.max_phase == "2a":
        # Target: rj_dg_1_2 ramps from pregrasp_q (closure*0.3 = -0.3) to -1.1.
        # All other joints stay at pregrasp_q so we isolate opposition's
        # effect on cube_drift / mount_err.
        stage_a_q = pregrasp_q.clone()
        stage_a_q[0, hand.joint_names.index("rj_dg_1_2")] = -1.1
        n_a = int(0.5 / DT)
        step_phase(n_a, APPROACH_MOUNT, APPROACH_MOUNT, pregrasp_q,
                   stage_a_q, "P2a opp")
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        tips_w = actual_tips_world()
        dists = [float((tips_w[i] - cp_t).norm()) for i in range(5)]
        tip_world = tips_w.cpu().tolist()
        p2a_mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
        p2a_cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        p2a_ok = p2a_mount_err < 0.005 and p2a_cube_drift < 0.005
        print()
        print("Phase 2a result (Stage A — gradual thumb opposition to -1.1):")
        print(f"  mount_err  = {p2a_mount_err:.5f}  (target < 0.005)")
        print(f"  cube_drift = {p2a_cube_drift:.5f}  (target < 0.005)")
        print(f"  verdict    = {'PASS' if p2a_ok else 'FAIL'}")
        print(f"  cube center: ({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})")
        for name, t, d in zip(["thumb", "index", "middle", "ring", "pinky"],
                              tip_world, dists):
            print(f"  {name:<6} tip=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})  "
                  f"d_cube={d:.3f}")

    # ---- Phase 2dir: direction verification (thumb opposition + index/middle MCP) ----
    if args.max_phase == "2dir":
        tripod_test_q = torch.zeros_like(open_q)
        # Thumb opposition (axis Z, range -3.142 to 0): -1.57 = 90° rotation
        # toward "true opposition".
        tripod_test_q[0, hand.joint_names.index("rj_dg_1_2")] = -1.57
        # Index + middle MCP flex (axis Y, range 0 to +2.0): +1.0 = ~57°
        # — should bring fingertip toward palm bottom face (cube).
        tripod_test_q[0, hand.joint_names.index("rj_dg_2_2")] = 1.0
        tripod_test_q[0, hand.joint_names.index("rj_dg_3_2")] = 1.0
        # Hold ~0.5s for PD to settle.
        n_dir = int(0.5 / DT)
        step_phase(n_dir, APPROACH_MOUNT, APPROACH_MOUNT, pregrasp_q,
                   tripod_test_q, "P2dir test")
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        tips_w = actual_tips_world()
        dists = [float((tips_w[i] - cp_t).norm()) for i in range(5)]
        # World positions of each fingertip SURFACE (offset-corrected).
        tip_world = tips_w.cpu().tolist()
        print("\nPhase 2dir direction-verification result:")
        print(f"  mount_err = {sum((rp[i] - APPROACH_MOUNT[i])**2 for i in range(3))**0.5:.5f}")
        print(f"  cube_drift = {sum((cp[i] - CUBE_POS[i])**2 for i in range(3))**0.5:.5f}")
        for name, t, d in zip(["thumb", "index", "middle", "ring", "pinky"],
                               tip_world, dists):
            print(f"  {name:<6} tip world=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})  "
                  f"dist to cube center={d:.3f}")
        # Direction sanity check: cube at (0,0,0.025).
        # Expected for proper tripod:
        #   - index/middle tip: world -Z direction motion (curl down into cube area)
        #   - thumb tip: rotated toward cube (away from initial +Y side)
        print(f"  cube center: ({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})")
        # Compare to Phase 1b world positions (from prior runs):
        #   thumb=( . , . ,~0.073), index/middle/ring/pinky pointing +X horizontal
        print("  [for reference, Phase 1b had all 5 tips ~z=0.13 horizontal +X]")

    # Pick the final joint target the rendered / held pose should display.
    # For 2cage/3a/4 with effort enabled, prefer held_q (joint_pos snapshot
    # at end of close ramp) — PD push = 0, grip = effort only, no jitter.
    # Fall back to close_q if held_q wasn't captured (e.g., legacy 2cage
    # without effort, or 2 tripod).
    if args.max_phase in ("2", "2cage", "3a", "4"):
        final_q = held_q if held_q is not None else close_q
        if args.max_phase == "4":
            final_mount = (APPROACH_MOUNT[0], APPROACH_MOUNT[1],
                           APPROACH_MOUNT[2] + args.lift_dz)
        else:
            final_mount = APPROACH_MOUNT
    elif args.max_phase == "2a":
        final_q = stage_a_q
        final_mount = APPROACH_MOUNT
    elif args.max_phase == "2dir":
        final_q = tripod_test_q
        final_mount = APPROACH_MOUNT
    else:
        final_q = pregrasp_q
        final_mount = APPROACH_MOUNT

    if args.screenshot and camera is not None:
        # 4 cameras around target (centered on cube). Hand mount at (-0.155,
        # -0.03, 0.135), cube at (0, 0, 0.025). View centre between them.
        # Center camera near palm bottom centre (= cube centre after Step 1b
        # alignment) so the actual grip region is in frame.
        target = np.array([CUBE_POS[0], CUBE_POS[1], 0.07])
        r = 0.30
        positions = torch.tensor([
            [target[0],         target[1] - r, target[2]],         # front
            [target[0] + r,     target[1],     target[2]],         # side (+X)
            [target[0],         target[1],     target[2] + r],     # top
            [target[0] + r*0.7, target[1] - r*0.7, target[2] + r*0.5],  # iso
        ], dtype=torch.float, device=device)
        targets = torch.tensor([target.tolist()] * 4,
                               dtype=torch.float, device=device)
        camera.set_world_poses_from_view(positions, targets)
        # Hold pose + render warmup
        hold_pose = make_pose(final_mount)
        for _ in range(60):
            hand.write_root_pose_to_sim(hold_pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(final_q)
            if args.max_phase in ("3a", "4"):
                apply_grip_effort()
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            camera.update(dt=DT)
        rgb = camera.data.output["rgb"].cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        h, w = 480, 640
        composite = np.zeros((2 * h, 2 * w, 3), dtype=np.uint8)
        composite[0:h,   0:w,   :] = rgb[0]
        composite[0:h,   w:2*w, :] = rgb[1]
        composite[h:2*h, 0:w,   :] = rgb[2]
        composite[h:2*h, w:2*w, :] = rgb[3]
        img = Image.fromarray(composite)
        draw = ImageDraw.Draw(img)
        for txt, pos in zip(["front (-Y)", "side (+X)", "top (-Z)", "iso"],
                            [(10, 10), (w + 10, 10), (10, h + 10), (w + 10, h + 10)]):
            draw.text(pos, txt, fill=(255, 255, 255))
        out = Path(args.screenshot)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"\n  Screenshot saved -> {out}")

    if args.gui:
        print("\nGUI open — close to exit. Live cube/mount z prints every 1s.")
        gui_step = 0
        gui_print_every = int(1.0 / DT)
        while simulation_app.is_running():
            hand.write_root_pose_to_sim(make_pose(final_mount))
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(final_q)
            if args.max_phase in ("3a", "4"):
                apply_grip_effort()
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            anchor_cube_step()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            gui_step += 1
            if gui_step % gui_print_every == 0:
                cp = cube.data.root_pos_w[0].cpu().tolist()
                rp = hand.data.root_pos_w[0].cpu().tolist()
                print(f"  [gui t={gui_step * DT:6.1f}s] "
                      f"cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
                      f"mount=({rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f})  "
                      f"anchor_cube={anchor_cube_state[0]}")

    simulation_app.close()


if __name__ == "__main__":
    main()
