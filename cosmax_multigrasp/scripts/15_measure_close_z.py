"""Measure kinematic fingertip z under a tripod close target.

Spawns hand only (no cube — we want unobstructed kinematic position),
applies the proposed Stage A+B tripod close target via gradual ramp,
and reports min/per-finger fingertip world z. Used to choose the
approach mount z so that closed fingers stay clear of the ground.

Defaults:
  mount xy = (-0.1233, -0.002)  (palm bottom centre over cube xy 0,0)
  mount z = configurable via --mount_z (default 0.100 = current)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mount_z", type=float, default=0.100,
                    help="mount xform z to test")
parser.add_argument("--n_ramp_sec", type=float, default=1.5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG


DT = 1.0 / 120.0
MOUNT_XY = (-0.1233, -0.002)


def build_tripod_close_q(hand):
    """Stage A+B tripod close target (no contact, just kinematic)."""
    q = torch.zeros_like(hand.data.default_joint_pos)
    # Thumb: opposition + flex
    q[0, hand.joint_names.index("rj_dg_1_2")] = -1.1   # opposition
    q[0, hand.joint_names.index("rj_dg_1_3")] = +0.7   # PIP flex (toward palm)
    q[0, hand.joint_names.index("rj_dg_1_4")] = +0.5   # DIP flex
    # Index + middle: MCP + PIP + DIP flex
    for f in (2, 3):
        q[0, hand.joint_names.index(f"rj_dg_{f}_2")] = +1.6  # MCP flex
        q[0, hand.joint_names.index(f"rj_dg_{f}_3")] = +1.0  # PIP flex
        q[0, hand.joint_names.index(f"rj_dg_{f}_4")] = +0.5  # DIP flex
    # ring + pinky: open (zeros)
    return q


def main():
    mount_pos = (MOUNT_XY[0], MOUNT_XY[1], args.mount_z)

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    sim.reset()

    device = hand.device
    open_q = torch.zeros_like(hand.data.default_joint_pos)
    close_q = build_tripod_close_q(hand)
    root_quat = hand.data.root_quat_w.clone()
    pose = torch.cat(
        [torch.tensor([mount_pos], device=device, dtype=torch.float),
         root_quat], dim=-1)

    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(open_q.clone())

    TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    TIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]

    # Ramp from open to close over n_ramp_sec.
    n_ramp = int(args.n_ramp_sec / DT)
    for k in range(n_ramp):
        t = (k + 1) / n_ramp
        q = open_q + (close_q - open_q) * t
        hand.write_root_pose_to_sim(pose)
        hand.set_joint_position_target(q)
        hand.write_data_to_sim()
        sim.step()
        hand.update(DT)

    # Settle a bit more so PD converges.
    for _ in range(int(0.5 / DT)):
        hand.write_root_pose_to_sim(pose)
        hand.set_joint_position_target(close_q)
        hand.write_data_to_sim()
        sim.step()
        hand.update(DT)

    pos_w = hand.data.body_pos_w[0].cpu().numpy()
    rp = hand.data.root_pos_w[0].cpu().tolist()

    print()
    print("=" * 80)
    print(f"Close-pose kinematic measurement (no cube)")
    print("=" * 80)
    print(f"  mount target  : {mount_pos}")
    print(f"  mount actual  : ({rp[0]:+.4f}, {rp[1]:+.4f}, {rp[2]:+.4f})")
    print(f"  mount_err     : {sum((rp[i] - mount_pos[i])**2 for i in range(3))**0.5:.5f}")
    print()
    print(f"  {'finger':<8} {'body':<10} {'world pos (m)':<32} {'world z':>9}")
    print("  " + "-" * 65)
    zs = []
    for name, body, idx in zip(TIP_NAMES, TIP_BODIES, TIP_IDX):
        p = pos_w[idx]
        zs.append(float(p[2]))
        print(f"  {name:<8} {body:<10} ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})       {p[2]:>+9.4f}")
    print()
    min_z = min(zs)
    print(f"  Min fingertip z = {min_z:+.4f} m  (ground = 0.000)")
    print(f"  Clearance to ground = {min_z:+.4f} m  "
          f"({'BELOW ground' if min_z < 0 else 'above ground'})")
    margin_target = 0.05
    needed_z_raise = max(0.0, margin_target - min_z)
    print(f"  To get 5 cm ground margin (target z>={margin_target}):")
    print(f"    needed mount_z raise = {needed_z_raise:+.4f} m")
    print(f"    new mount_z target   = {mount_pos[2] + needed_z_raise:+.4f} m")

    simulation_app.close()


if __name__ == "__main__":
    main()
