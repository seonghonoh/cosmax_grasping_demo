"""Compare TCP-candidate offsets for the DG-5F-M pre-grasp pose.

Reports, in world frame (init_state.rot applied + pre-grasp curl held):
  - rl_dg_mount world position
  - All 5 finger-base (rl_dg_X_1) world positions and their mean
  - All 5 fingertip (rl_dg_X_4) world positions and their mean
  - Mount -> TCP world offset for two candidates:
      A) 5 fingertip avg     (power-grasp pinch reference)
      B) 5 finger-base avg   (palm geometric center)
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

# Settle so PD reaches equilibrium and we measure the *actually held* pose.
for _ in range(240):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)


def w(body_name):
    idx = hand.body_names.index(body_name)
    return hand.data.body_pos_w[0, idx].cpu().tolist()


mount = w("rl_dg_mount")
bases = [w(f"rl_dg_{i}_1") for i in range(1, 6)]
tips  = [w(f"rl_dg_{i}_4") for i in range(1, 6)]
name_map = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "pinky"}


def mean(points):
    return [sum(p[k] for p in points) / len(points) for k in range(3)]


bases_mean = mean(bases)
tips_mean = mean(tips)

print()
print("=" * 72)
print(f"Mount world           : ({mount[0]:+.4f}, {mount[1]:+.4f}, {mount[2]:+.4f})")
print("=" * 72)
print()
print("Finger bases (rl_dg_X_1):")
for i, p in enumerate(bases, start=1):
    print(f"  {name_map[i]:6s}  ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})")
print(f"  {'MEAN':6s}  ({bases_mean[0]:+.4f}, {bases_mean[1]:+.4f}, {bases_mean[2]:+.4f})  <-- Option B (palm center)")
print()
print("Fingertips (rl_dg_X_4):")
for i, p in enumerate(tips, start=1):
    print(f"  {name_map[i]:6s}  ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})")
print(f"  {'MEAN':6s}  ({tips_mean[0]:+.4f}, {tips_mean[1]:+.4f}, {tips_mean[2]:+.4f})  <-- Option A (5-tip avg)")
print()
print("Mount -> TCP world offsets:")
offA = [tips_mean[k] - mount[k] for k in range(3)]
offB = [bases_mean[k] - mount[k] for k in range(3)]
print(f"  Option A (5-tip avg)      = ({offA[0]:+.4f}, {offA[1]:+.4f}, {offA[2]:+.4f})")
print(f"  Option B (base avg/palm)  = ({offB[0]:+.4f}, {offB[1]:+.4f}, {offB[2]:+.4f})")
diff = [offA[k] - offB[k] for k in range(3)]
diff_norm = (diff[0]**2 + diff[1]**2 + diff[2]**2) ** 0.5
print(f"  A - B                     = ({diff[0]:+.4f}, {diff[1]:+.4f}, {diff[2]:+.4f})  |diff| = {diff_norm:.4f} m")

simulation_app.close()
