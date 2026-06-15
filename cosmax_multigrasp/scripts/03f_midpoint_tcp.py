"""Measure mount → 'thumb-vs-fingers midpoint' TCP offset for DG-5F-M.

For 5 cm cube power grasp we need a TCP that puts the thumb and the four
opposing fingers (index/middle/ring/pinky) on roughly *equal* sides of
the cube. The 5-fingertip mean was thumb-poor (4 of 5 contact points on
one side), pulling the TCP away from the thumb.

This script measures, with the pre-grasp curl held:
  - thumb fingertip world position
  - mean of index/middle/ring/pinky fingertip world positions
  - midpoint of the two groups (TCP candidate)
  - Mount → TCP offset
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0

sim = SimulationContext(SimulationCfg(dt=DT))
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

hand.write_joint_state_to_sim(
    hand.data.default_joint_pos.clone(),
    hand.data.default_joint_vel.clone(),
)
hand.set_joint_position_target(hand.data.default_joint_pos.clone())

for _ in range(240):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)


def w(name):
    return hand.data.body_pos_w[0, hand.body_names.index(name)].cpu().tolist()


mount = w("rl_dg_mount")
thumb = w("rl_dg_1_4")
others = [w(f"rl_dg_{i}_4") for i in [2, 3, 4, 5]]
others_mean = [sum(p[k] for p in others) / 4 for k in range(3)]
midpoint = [(thumb[k] + others_mean[k]) / 2 for k in range(3)]
off = [midpoint[k] - mount[k] for k in range(3)]

print()
print("=" * 60)
print(f"Mount world:    ({mount[0]:+.4f}, {mount[1]:+.4f}, {mount[2]:+.4f})")
print(f"Thumb tip world:({thumb[0]:+.4f}, {thumb[1]:+.4f}, {thumb[2]:+.4f})")
print(f"4-fingers mean: ({others_mean[0]:+.4f}, {others_mean[1]:+.4f}, {others_mean[2]:+.4f})")
print(f"Midpoint (TCP): ({midpoint[0]:+.4f}, {midpoint[1]:+.4f}, {midpoint[2]:+.4f})")
print(f"Mount -> TCP:   ({off[0]:+.4f}, {off[1]:+.4f}, {off[2]:+.4f})")
print("=" * 60)

simulation_app.close()
