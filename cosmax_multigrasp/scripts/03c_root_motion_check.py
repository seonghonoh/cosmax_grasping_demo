"""Verify floating-hand root motion + gravity-off + PD control still work.

Checks (all printed):
  1. num_joints == 20 (articulation still recognised after fix_root_link=False).
  2. With disable_gravity=True and no commands, the hand stays at its
     init root pose over 1 s (root z drift |dz| < 1e-3 m).
  3. write_root_pose_to_sim moves the mount to z=0.30; after 1 s the root
     z is within 1 mm of the commanded value.
  4. PD still drives joints to their default pre-grasp curl.

Headless run; exits when done.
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
ONE_SEC = 120

sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.5, 0.5, 0.5], target=[0.0, 0.0, 0.25])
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

print()
print("=" * 60)
print(f"Check 1: num_joints = {hand.num_joints}  (expected 20)")
print("=" * 60)

root_init = hand.data.root_pos_w[0].cpu().tolist()
print(f"Initial root pos = ({root_init[0]:+.4f}, {root_init[1]:+.4f}, {root_init[2]:+.4f}) m")

# Idle 1 s with gravity off
for _ in range(ONE_SEC):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

root_idle = hand.data.root_pos_w[0].cpu().tolist()
dz_idle = root_idle[2] - root_init[2]
print()
print("Check 2: idle drift with gravity off (1 s)")
print(f"  root pos after idle = ({root_idle[0]:+.4f}, {root_idle[1]:+.4f}, {root_idle[2]:+.4f}) m")
print(f"  |dz| = {abs(dz_idle):.6f} m  (expected < 1e-3)")

# Commanded teleport: write root pose with z = 0.30
target_pos = torch.tensor([[root_init[0], root_init[1], 0.30]], device=hand.device)
target_rot = hand.data.root_quat_w.clone()  # keep orientation
root_pose = torch.cat([target_pos, target_rot], dim=-1)  # (1, 7) [pos | quat]
zero_vel = torch.zeros((1, 6), device=hand.device)
hand.write_root_pose_to_sim(root_pose)
hand.write_root_velocity_to_sim(zero_vel)

for _ in range(ONE_SEC):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

root_after = hand.data.root_pos_w[0].cpu().tolist()
dz_cmd = root_after[2] - 0.30
print()
print("Check 3: write_root_pose_to_sim to z = 0.30, hold 1 s")
print(f"  commanded z = 0.30")
print(f"  observed z  = {root_after[2]:+.4f}  (|err| = {abs(dz_cmd):.6f} m)")

# PD residual check
joint_err = (hand.data.joint_pos[0] - hand.data.default_joint_pos[0]).abs()
print()
print("Check 4: PD residual vs default_joint_pos")
print(f"  max |err| = {float(joint_err.max()):.4f} rad  ({float(joint_err.max()) * 57.3:.2f} deg)")
print(f"  mean      = {float(joint_err.mean()):.4f} rad")

simulation_app.close()
