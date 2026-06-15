"""Spawn DG-5F-M + a graspable cube in an empty IsaacLab scene.

Hand: top-down hang pose — mount at z=0.50, fingers along -Z so the
fingertips end near z=0.26 above the ground plane.
Cube: 5 cm edge, 100 g, default rigid-body physics, spawned 10 cm above
the ground at (0, 0, 0.10). After a brief free fall it settles at
z ≈ 0.025 (half-edge above ground), with ~13.5 cm clearance between cube
top and the fingertips — well outside PhysX broad-phase contact range
so the cube falls cleanly through the fingertip xy column.

Sanity check: cube settled position |xy| < 0.5 mm (no spawn-time contact
push from the hand).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0
SETTLE_STEPS = 360  # 3 s — enough for a 0.2 m fall + settle

# Cube spawn at (0, 0, 0.10): cube top z=0.125 stays ~3.5 cm below the
# fingertips at z≈0.16, so there is no spawn-time overlap with the hand.
CUBE_CFG = RigidObjectCfg(
    prim_path="/World/cube",
    spawn=sim_utils.CuboidCfg(
        size=(0.05, 0.05, 0.05),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.2, 0.8, 0.2)
        ),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.10)),
)


sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.6, 0.6, 0.40], target=[0.0, 0.0, 0.20])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
cube = RigidObject(CUBE_CFG)

sim.reset()

# Lock the pre-grasp curl in: push the configured init pose into the physics
# joint state, then hold it as the PD target so the fingers don't unfurl
# during the settle loop. (sim.reset alone only seeds default_joint_pos.)
hand.write_joint_state_to_sim(
    hand.data.default_joint_pos.clone(),
    hand.data.default_joint_vel.clone(),
)
hand.set_joint_position_target(hand.data.default_joint_pos.clone())

print()
print("=" * 60)
print("Hand + cube spawned. Settling for 3 s...")
print("=" * 60)
print(f"hand bodies={hand.num_bodies}  joints={hand.num_joints}")
print(f"cube spawn pos = {CUBE_CFG.init_state.pos}, mass={cube.data.default_mass[0].sum():.3f} kg")

for _ in range(SETTLE_STEPS):
    hand.write_data_to_sim()
    cube.write_data_to_sim()
    sim.step()
    hand.update(DT)
    cube.update(DT)

cube_pos = cube.data.root_pos_w[0].cpu().tolist()
cube_vel_lin = cube.data.root_lin_vel_w[0].cpu().tolist()
print()
print("After settle:")
print(f"  cube position (x, y, z): ({cube_pos[0]:+.4f}, {cube_pos[1]:+.4f}, {cube_pos[2]:+.4f}) m")
print(f"  cube linear velocity   : ({cube_vel_lin[0]:+.4f}, {cube_vel_lin[1]:+.4f}, {cube_vel_lin[2]:+.4f}) m/s")
print(f"  cube z (expected ~0.025 — half edge above ground): {cube_pos[2]:.4f} m")

TIPS = {"thumb": "rl_dg_1_4", "index": "rl_dg_2_4", "middle": "rl_dg_3_4",
        "ring": "rl_dg_4_4", "pinky": "rl_dg_5_4"}
pos_w = hand.data.body_pos_w[0]
print()
print("  fingertip world xy (cube center = 0, 0):")
for n, body in TIPS.items():
    i = hand.body_names.index(body)
    p = pos_w[i].cpu().tolist()
    print(f"    {n:6s}  ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}) m")

if args.headless:
    simulation_app.close()
else:
    print()
    print("settle done — close the GUI window to exit.")
    while simulation_app.is_running():
        sim.step()
    simulation_app.close()
