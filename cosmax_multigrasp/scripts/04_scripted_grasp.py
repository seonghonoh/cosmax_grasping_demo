"""Scripted top-down grasp of a 5 cm cube with the DG-5F-M, task-space style.

The hand's **TCP** (tool center point) is the midpoint of two contact
groups: the thumb tip vs the mean of index/middle/ring/pinky tips, both
measured in the pre-grasp pose. This balances the thumb-fingers axis,
which the previous 5-tip mean did not. See scripts/03f_midpoint_tcp.py
for the measurement.

Mount -> TCP offset in world frame (constant under current rotation):
  MOUNT_TO_TCP_WORLD = (+0.155, +0.030, -0.055)
Re-measure with 03f_midpoint_tcp.py if init rot, pre-grasp curl, or
disable_gravity changes.

Phases (linear interp on the schedule, ~3.5 s total @ dt=1/120):

  Phase                TCP target (cube-top + H)   joint target
  ───────────────────  ───────────────────────────  ────────────────────
  init                 cube_top + 0.10              pre-grasp curl
  1. Approach  1.0 s   cube_top + 0.10 -> +0.03     pre-grasp curl
  2. Closure   1.0 s   cube_top + 0.03              pre-grasp -> closure
  3. Hold      0.5 s   cube_top + 0.03              closure
  4. Lift      1.0 s   cube_top + 0.03 -> +0.30     closure

At every phase boundary we print root z, cube xyz, TCP world, fingertip-
cube distance, and the |error| between the commanded mount target and
the realised mount pose (to verify write_root_pose_to_sim accuracy).
"""
import argparse
import re

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0
N_APPROACH = int(1.0 / DT)
N_CLOSURE = int(1.0 / DT)
N_HOLD = int(0.5 / DT)
N_LIFT = int(1.0 / DT)

# Cube on the ground
CUBE_POS = (0.0, 0.0, 0.025)
CUBE_TOP_Z = CUBE_POS[2] + 0.025  # 0.05

# Task-space TCP offsets above the cube top for each phase
TCP_H_PREGRASP = 0.10
TCP_H_GRASP = -0.025  # TCP at cube CENTER (z = cube_top - 0.025 = 0.025)
TCP_H_LIFT = 0.30

# Mount -> TCP offset in world frame, constant under current rotation +
# pre-grasp curl. TCP = midpoint(thumb_tip, mean(index/middle/ring/pinky tips)).
MOUNT_TO_TCP_W = (+0.155, +0.030, -0.055)

# Closure target — overrides pre-grasp curl values
CLOSURE_TARGET_PATTERNS = {
    "rj_dg_[2-5]_2": 1.0,
    "rj_dg_[2-5]_3": 1.0,
    "rj_dg_[2-5]_4": 0.6,
    "rj_dg_1_1":     1.0,
    "rj_dg_1_2":    -1.0,
    "rj_dg_1_3":    -1.0,
    "rj_dg_1_4":    -0.6,
}

CUBE_CFG = RigidObjectCfg(
    prim_path="/World/cube",
    spawn=sim_utils.CuboidCfg(
        size=(0.05, 0.05, 0.05),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
)


def tcp_to_mount(tcp_w: tuple[float, float, float]) -> tuple[float, float, float]:
    return (tcp_w[0] - MOUNT_TO_TCP_W[0],
            tcp_w[1] - MOUNT_TO_TCP_W[1],
            tcp_w[2] - MOUNT_TO_TCP_W[2])


MOUNT_PREGRASP = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_PREGRASP))
MOUNT_GRASP    = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_GRASP))
MOUNT_LIFT     = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_LIFT))


sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.4, 0.4, 0.30], target=[0.0, 0.0, 0.10])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
cube = RigidObject(CUBE_CFG)

sim.reset()

pregrasp_q = hand.data.default_joint_pos.clone()
hand.write_joint_state_to_sim(pregrasp_q.clone(), hand.data.default_joint_vel.clone())
hand.set_joint_position_target(pregrasp_q.clone())

closure_q = pregrasp_q.clone()
for pattern, value in CLOSURE_TARGET_PATTERNS.items():
    pat = re.compile(pattern)
    for i, name in enumerate(hand.joint_names):
        if pat.fullmatch(name):
            closure_q[0, i] = value

device = hand.device
root_quat = hand.data.root_quat_w.clone()
TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]


def write_mount(mount_xyz: tuple[float, float, float]) -> None:
    pos = torch.tensor([mount_xyz], device=device)
    pose = torch.cat([pos, root_quat], dim=-1)
    hand.write_root_pose_to_sim(pose)


def report(label: str, commanded_mount: tuple[float, float, float] | None) -> None:
    rp = hand.data.root_pos_w[0]
    rp_l = rp.cpu().tolist()
    cp_t = cube.data.root_pos_w[0]
    cp = cp_t.cpu().tolist()
    tcp_w = (rp_l[0] + MOUNT_TO_TCP_W[0],
             rp_l[1] + MOUNT_TO_TCP_W[1],
             rp_l[2] + MOUNT_TO_TCP_W[2])
    pos_w = hand.data.body_pos_w[0]
    dists = [float((pos_w[i] - cp_t).norm()) for i in TIP_IDX]
    min_d = min(dists)
    mean_d = sum(dists) / len(dists)
    cmd = ""
    if commanded_mount is not None:
        err = (
            (rp_l[0] - commanded_mount[0]) ** 2
            + (rp_l[1] - commanded_mount[1]) ** 2
            + (rp_l[2] - commanded_mount[2]) ** 2
        ) ** 0.5
        cmd = f"  cmd-err={err:.5f}"
    print(f"  [{label:11s}] mount=({rp_l[0]:+.3f},{rp_l[1]:+.3f},{rp_l[2]:+.3f})  "
          f"TCP=({tcp_w[0]:+.3f},{tcp_w[1]:+.3f},{tcp_w[2]:+.3f})  "
          f"cube z={cp[2]:+.3f}  tip-cube min={min_d:.3f}{cmd}")


def phase(n_steps: int, *, mount_from: tuple[float, float, float],
          mount_to: tuple[float, float, float],
          q_from: torch.Tensor, q_to: torch.Tensor, label: str) -> None:
    report(f"{label}:beg", mount_from)
    for k in range(n_steps):
        t = (k + 1) / n_steps
        m = tuple(mount_from[i] + (mount_to[i] - mount_from[i]) * t for i in range(3))
        q = q_from + (q_to - q_from) * t
        write_mount(m)
        hand.set_joint_position_target(q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)


print()
print("=" * 80)
print("Scripted top-down grasp (task-space targets)")
print("=" * 80)
print(f"  cube_top z = {CUBE_TOP_Z:.3f}")
print(f"  MOUNT_TO_TCP_W = {MOUNT_TO_TCP_W}")
print(f"  mount targets: pregrasp={MOUNT_PREGRASP}  grasp={MOUNT_GRASP}  lift={MOUNT_LIFT}")
print()

report("init", MOUNT_PREGRASP)

phase(N_APPROACH, mount_from=MOUNT_PREGRASP, mount_to=MOUNT_GRASP,
      q_from=pregrasp_q, q_to=pregrasp_q, label="approach")
phase(N_CLOSURE, mount_from=MOUNT_GRASP, mount_to=MOUNT_GRASP,
      q_from=pregrasp_q, q_to=closure_q, label="closure")
phase(N_HOLD, mount_from=MOUNT_GRASP, mount_to=MOUNT_GRASP,
      q_from=closure_q, q_to=closure_q, label="hold")
phase(N_LIFT, mount_from=MOUNT_GRASP, mount_to=MOUNT_LIFT,
      q_from=closure_q, q_to=closure_q, label="lift")

report("end", MOUNT_LIFT)
print()
final_cube_z = float(cube.data.root_pos_w[0, 2])
lift = final_cube_z - CUBE_POS[2]
status = "GRASP OK" if lift > 0.05 else "GRASP FAIL"
print(f"Final cube lift = {lift:+.4f} m   ->  {status}  (target lift > 0.05 m)")

if args.headless:
    simulation_app.close()
else:
    print("\nDone — close the GUI window to exit.")
    while simulation_app.is_running():
        sim.step()
    simulation_app.close()
