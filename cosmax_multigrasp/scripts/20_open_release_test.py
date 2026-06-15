"""Critical diagnostic: hand present (fingers OPEN) + cube anchor release.

Reproduces the Phase 3a setup minimally — same hand pose, same mount
anchor, same cube anchor pattern — BUT fingers stay OPEN (joint = 0)
so there's no grip. Cube must free-fall under gravity.

If measurement reports cube stable → measurement bug (Phase 3a HELD
verdicts are bogus).
If measurement reports free-fall match → measurement is correct, and
the strong-closure Phase 3a's "stable cube" is real physical grip.

Mirrors 14_grasp_phased.py's setup exactly (no_ground, mount anchored
via write_root_pose + zero velocity each step, cube anchored same way
during the anchored phase).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.gui:
    args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG


CUBE_SIZE = (0.05, 0.05, 0.05)
CUBE_POS = (0.0, 0.0, 0.025)
APPROACH_MOUNT = (-0.1233, -0.002, 0.100)
DT = 1.0 / 120.0


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.3, 0.3, 0.25], target=[0.0, 0.0, 0.07])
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
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    sim.reset()

    device = hand.device
    open_q = torch.zeros_like(hand.data.default_joint_pos)
    root_quat = hand.data.root_quat_w.clone()
    mount_pose = torch.cat(
        [torch.tensor([APPROACH_MOUNT], device=device, dtype=torch.float),
         root_quat], dim=-1)
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    cube_init_pose = torch.tensor(
        [[CUBE_POS[0], CUBE_POS[1], CUBE_POS[2], 1.0, 0.0, 0.0, 0.0]],
        device=device, dtype=torch.float)
    cube_zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    # Initial: anchor both
    cube.write_root_pose_to_sim(cube_init_pose)
    cube.write_root_velocity_to_sim(cube_zero_vel)
    hand.write_root_pose_to_sim(mount_pose)
    hand.write_root_velocity_to_sim(zero_root_vel)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(open_q.clone())

    print()
    print("=" * 80)
    print("Open hand + cube anchor release test")
    print("  Expected: cube falls under gravity (~ free-fall)")
    print("  Bug indicator: cube reads stable (or anchored value)")
    print("=" * 80)

    def report(label):
        p = cube.data.root_pos_w[0].cpu().tolist()
        v = cube.data.root_lin_vel_w[0].cpu().tolist()
        h = hand.data.root_pos_w[0].cpu().tolist()
        print(f"  [{label:18s}] cube=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f})  "
              f"vel_z={v[2]:+.4f}  mount_z={h[2]:+.4f}")

    report("init")

    # Phase A: anchored 0.3s (everything anchored, same as Phase 0)
    n_a = int(0.3 / DT)
    for k in range(n_a):
        hand.write_root_pose_to_sim(mount_pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        cube.write_root_pose_to_sim(cube_init_pose)  # anchor cube
        cube.write_root_velocity_to_sim(cube_zero_vel)
        hand.set_joint_position_target(open_q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
    report("anchored 0.3s")

    # Phase B: release cube, hold 1.0s
    n_b = int(1.0 / DT)
    samples = [int(n_b * f) for f in (0.1, 0.3, 0.5, 0.8, 1.0)]
    for k in range(n_b):
        # mount stays anchored
        hand.write_root_pose_to_sim(mount_pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        hand.set_joint_position_target(open_q)
        hand.write_data_to_sim()
        # NO cube anchor writes here — cube should be free
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
        if (k + 1) in samples:
            t = (k + 1) * DT
            p = cube.data.root_pos_w[0].cpu().tolist()
            v = cube.data.root_lin_vel_w[0].cpu().tolist()
            zff = CUBE_POS[2] - 0.5 * 9.81 * t * t
            print(f"  [release t={t:.2f}s] cube=({p[0]:+.4f},{p[1]:+.4f},"
                  f"{p[2]:+.4f})  vel_z={v[2]:+.4f}  free_fall_z={zff:+.4f}")

    p_end = cube.data.root_pos_w[0, 2].item()
    free_fall_at_1s = CUBE_POS[2] - 0.5 * 9.81 * 1.0 ** 2
    print()
    print(f"  Cube z change after 1s release: {p_end - CUBE_POS[2]:+.4f} m")
    print(f"  Expected free-fall z at 1s:     {free_fall_at_1s:+.4f} m")
    if abs(p_end - CUBE_POS[2]) < 0.01:
        print("  VERDICT: cube reads STABLE — MEASUREMENT BUG (hand presence "
              "causes stale cube state?)")
    elif abs(p_end - free_fall_at_1s) < 0.5:
        print("  VERDICT: cube reads ~free-fall — measurement OK in this "
              "scenario too")
    else:
        print("  VERDICT: partial — investigate further")

    if args.gui:
        print("\nGUI open — close window to exit. Cube should be far below "
              "or invisible (fell).")
        while simulation_app.is_running():
            hand.write_root_pose_to_sim(mount_pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(open_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)
    simulation_app.close()


if __name__ == "__main__":
    main()
