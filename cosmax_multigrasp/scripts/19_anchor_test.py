"""Verify cube anchor release works.

Two phases (no hand spawned):
  A. 0.5s anchored — write_root_pose + zero_velocity each step.
     Cube z should stay ≈ 0.025.
  B. 1.0s released — no writes to cube; gravity should pull cube down.
     Cube z should fall freely (≈ -4.9 m at 1s from rest).

If (B) fails (cube stays at 0.025), the anchor release isn't actually
disabling physics-driven motion → bug to find.

Also exercises both anchor styles for the diagnosis:
  --use_write_data : call cube.write_data_to_sim() each step like 14
                     does, to confirm it isn't secretly anchoring.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--use_write_data", action="store_true",
                    help="call cube.write_data_to_sim() each step (matches 14)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg


CUBE_SIZE = (0.05, 0.05, 0.05)
CUBE_POS = (0.0, 0.0, 0.025)
DT = 1.0 / 120.0


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))
    cube_cfg = RigidObjectCfg(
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
    cube = RigidObject(cube_cfg)
    sim.reset()

    device = sim.device
    cube_init_pose = torch.tensor(
        [[CUBE_POS[0], CUBE_POS[1], CUBE_POS[2], 1.0, 0.0, 0.0, 0.0]],
        device=device, dtype=torch.float)
    cube_zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    # Initial reset
    cube.write_root_pose_to_sim(cube_init_pose)
    cube.write_root_velocity_to_sim(cube_zero_vel)

    print()
    print("=" * 80)
    print("Cube anchor test (no hand, no ground)")
    print(f"  use_write_data = {args.use_write_data}")
    print("=" * 80)

    def report(label):
        p = cube.data.root_pos_w[0].cpu().tolist()
        v = cube.data.root_lin_vel_w[0].cpu().tolist()
        print(f"  [{label:18s}] pos=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f})  "
              f"vel_z={v[2]:+.4f}")

    report("init")

    # Phase A: anchored 0.5s
    n_a = int(0.5 / DT)
    for k in range(n_a):
        cube.write_root_pose_to_sim(cube_init_pose)
        cube.write_root_velocity_to_sim(cube_zero_vel)
        if args.use_write_data:
            cube.write_data_to_sim()
        sim.step()
        cube.update(DT)
    report(f"after anchor 0.5s")

    # Phase B: released 1.0s
    n_b = int(1.0 / DT)
    samples = [int(n_b * f) for f in (0.1, 0.3, 0.5, 0.8, 1.0)]
    for k in range(n_b):
        # NO cube.write_root_pose / write_root_velocity here
        if args.use_write_data:
            cube.write_data_to_sim()
        sim.step()
        cube.update(DT)
        if (k + 1) in samples:
            t = (k + 1) * DT
            p = cube.data.root_pos_w[0].cpu().tolist()
            v = cube.data.root_lin_vel_w[0].cpu().tolist()
            # Free-fall baseline from rest: z = z0 - 0.5*g*t^2
            zff = CUBE_POS[2] - 0.5 * 9.81 * t * t
            print(f"  [release t={t:.2f}s] pos=({p[0]:+.4f},{p[1]:+.4f},"
                  f"{p[2]:+.4f})  vel_z={v[2]:+.4f}  free_fall_z={zff:+.4f}")
    report("end release 1.0s")
    p_end = cube.data.root_pos_w[0, 2].item()
    p_start = CUBE_POS[2]
    print()
    print(f"  Cube z change after release: {p_end - p_start:+.4f} m")
    free_fall_z_at_1s = CUBE_POS[2] - 0.5 * 9.81 * 1.0 ** 2
    print(f"  Expected free-fall z at 1s:  {free_fall_z_at_1s:+.4f} m")
    if abs(p_end - p_start) < 0.01:
        print(f"  VERDICT: cube did NOT fall — anchor release NOT working")
    elif abs(p_end - free_fall_z_at_1s) < 0.5:
        print(f"  VERDICT: cube fell ~free-fall — anchor release WORKS")
    else:
        print(f"  VERDICT: partial fall — something else (gravity off? mass=0?)")

    simulation_app.close()


if __name__ == "__main__":
    main()
