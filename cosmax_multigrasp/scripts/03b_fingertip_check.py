"""Print fingertip world positions for the DG-5F-M pre-grasp pose.

Verifies that fingertip xy is close enough to cube center (0, 0) that a
pure vertical descent of the mount can land the fingertips around a cube
sitting at z=0.025. Spawns just the hand, lets the PD settle, then prints
the five fingertip world coordinates and their |xy| offset from (0, 0).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0
CUBE_XY = (0.0, 0.0)

sim = SimulationContext(SimulationCfg(dt=DT))
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

# sim.reset() seeds default_joint_pos but does not push it to the physics
# joint state — explicit write_joint_state_to_sim is needed so the spawn
# pose actually starts curled. Also set the PD target so it stays there.
hand.write_joint_state_to_sim(
    hand.data.default_joint_pos.clone(),
    hand.data.default_joint_vel.clone(),
)
hand.set_joint_position_target(hand.data.default_joint_pos.clone())

for _ in range(240):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

TIPS = {
    "thumb":  "rl_dg_1_4",
    "index":  "rl_dg_2_4",
    "middle": "rl_dg_3_4",
    "ring":   "rl_dg_4_4",
    "pinky":  "rl_dg_5_4",
}

pos_w = hand.data.body_pos_w[0]  # (num_bodies, 3)
print()
print("=" * 68)
print(f"Fingertip world positions vs cube center xy={CUBE_XY}")
print("=" * 68)
print(f"  {'finger':6s}  {'x (m)':>9s}  {'y (m)':>9s}  {'z (m)':>9s}  {'|xy offset|':>12s}")
print(f"  {'-'*6}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*12}")
for name, body in TIPS.items():
    idx = hand.body_names.index(body)
    p = pos_w[idx].cpu().tolist()
    dx = p[0] - CUBE_XY[0]
    dy = p[1] - CUBE_XY[1]
    offset = (dx * dx + dy * dy) ** 0.5
    print(f"  {name:6s}  {p[0]:+9.4f}  {p[1]:+9.4f}  {p[2]:+9.4f}  {offset:12.4f}")

simulation_app.close()
