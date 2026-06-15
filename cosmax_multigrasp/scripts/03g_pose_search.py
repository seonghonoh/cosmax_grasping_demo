"""Try a heuristic pre-grasp pose and measure where each fingertip lands.

Goal of the pre-grasp pose (Stage 1 redesign): every fingertip 1-2 cm away
from a 5 cm cube's surface, ready to make contact via a minimal closure.

Each finger has a designated contact point on the cube (world frame, cube
center at (0, 0, 0.025)):
  thumb  : (-0.025, +0.000, +0.025)   # cube -X face center
  index  : (+0.025, +0.015, +0.025)   # cube +X face, slightly +Y
  middle : (+0.025, +0.000, +0.025)   # cube +X face center
  ring   : (+0.025, -0.015, +0.025)   # cube +X face, slightly -Y
  pinky  : (+0.025, -0.030, +0.025)   # cube +X face / edge, -Y

We override the default_joint_pos with the heuristic values below, write
them into the joint state, hold the target, settle, then print:
  - each fingertip world position
  - that fingertip's contact point
  - the vector and distance from fingertip to its contact point

No cube is spawned (we want pure kinematics; contact is for the next
iteration once the kinematic pose is right).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import re

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0

# Heuristic pre-grasp targets (overrides the env's init_state.joint_pos)
PREGRASP_PATTERNS = {
    "rj_dg_[2-5]_1":  0.0,
    "rj_dg_[2-5]_2":  1.5,
    "rj_dg_[2-5]_3":  1.2,
    "rj_dg_[2-5]_4":  0.5,
    "rj_dg_1_1":      1.0,
    "rj_dg_1_2":     -2.0,
    "rj_dg_1_3":     -1.0,
    "rj_dg_1_4":     -0.5,
}

# Each finger's designated contact point on the cube (world frame)
CONTACT_POINTS = {
    "thumb":  (-0.025, +0.000, +0.025),
    "index":  (+0.025, +0.015, +0.025),
    "middle": (+0.025, +0.000, +0.025),
    "ring":   (+0.025, -0.015, +0.025),
    "pinky":  (+0.025, -0.030, +0.025),
}
TIP_BODY = {"thumb": "rl_dg_1_4", "index": "rl_dg_2_4", "middle": "rl_dg_3_4",
            "ring": "rl_dg_4_4", "pinky": "rl_dg_5_4"}

sim = SimulationContext(SimulationCfg(dt=DT))
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

# Build new joint targets matching PREGRASP_PATTERNS
q = hand.data.default_joint_pos.clone()
for pattern, value in PREGRASP_PATTERNS.items():
    pat = re.compile(pattern)
    for i, name in enumerate(hand.joint_names):
        if pat.fullmatch(name):
            q[0, i] = value

hand.write_joint_state_to_sim(q.clone(), hand.data.default_joint_vel.clone())
hand.set_joint_position_target(q.clone())

# Settle so the PD reaches the target
for _ in range(360):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

mount = hand.data.body_pos_w[0, hand.body_names.index("rl_dg_mount")].cpu().tolist()

print()
print("=" * 80)
print(f"Mount world: ({mount[0]:+.4f}, {mount[1]:+.4f}, {mount[2]:+.4f})")
print("=" * 80)
print()
print(f"  {'finger':6s}  {'tip world (x, y, z)':>27s}  {'contact (x, y, z)':>22s}  {'dx, dy, dz':>22s}  {'|d|':>7s}")
print(f"  {'-'*6}  {'-'*27}  {'-'*22}  {'-'*22}  {'-'*7}")
for name, body in TIP_BODY.items():
    idx = hand.body_names.index(body)
    tip = hand.data.body_pos_w[0, idx].cpu().tolist()
    cp = CONTACT_POINTS[name]
    d = (tip[0] - cp[0], tip[1] - cp[1], tip[2] - cp[2])
    dn = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** 0.5
    print(f"  {name:6s}  ({tip[0]:+.4f}, {tip[1]:+.4f}, {tip[2]:+.4f})  "
          f"({cp[0]:+.4f}, {cp[1]:+.4f}, {cp[2]:+.4f})  "
          f"({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f})  {dn:.4f}")

# Also report the actually-achieved joint values (PD residual check)
print()
print("Achieved joint values vs target:")
for pattern, value in PREGRASP_PATTERNS.items():
    pat = re.compile(pattern)
    for i, name in enumerate(hand.joint_names):
        if pat.fullmatch(name):
            actual = float(hand.data.joint_pos[0, i])
            print(f"  {name:14s}  target={value:+.3f}  actual={actual:+.3f}  err={actual-value:+.3f}")

simulation_app.close()
