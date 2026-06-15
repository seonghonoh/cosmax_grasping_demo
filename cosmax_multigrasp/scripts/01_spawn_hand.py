"""Spawn the DG-5F-M right hand in an empty IsaacLab scene and print asset info.

GUI window stays open until closed manually.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Imports after AppLauncher (USD/pxr setup happens during launch).
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0))
sim.set_camera_view(eye=[0.5, 0.5, 0.5], target=[0.0, 0.0, 0.2])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))

sim.reset()

print()
print("=" * 60)
print("DG-5F-M right hand spawned")
print("=" * 60)
print(f"num_bodies : {hand.num_bodies}")
print(f"num_joints : {hand.num_joints}")
print(f"joint_names ({len(hand.joint_names)}):")
for i, name in enumerate(hand.joint_names):
    print(f"  [{i:2d}] {name}")

lower = hand.data.joint_pos_limits[0, :, 0].cpu().tolist()
upper = hand.data.joint_pos_limits[0, :, 1].cpu().tolist()
print()
print("joint position limits [lower, upper] (rad):")
for name, lo, hi in zip(hand.joint_names, lower, upper):
    print(f"  {name:14s}  [{lo:+.3f}, {hi:+.3f}]")

# Sanity check: total mass should be ~1.763 kg per Tesollo DG-5F-M spec.
total_mass = float(hand.data.default_mass.sum())
print()
print(f"total mass : {total_mass:.4f} kg  (Tesollo spec: 1.763 kg)")
print("=" * 60)
print()

if args.headless:
    # In headless mode there is no window to keep open — exit after printing.
    simulation_app.close()
else:
    # GUI: idle until the user closes the window.
    while simulation_app.is_running():
        sim.step()
    simulation_app.close()
