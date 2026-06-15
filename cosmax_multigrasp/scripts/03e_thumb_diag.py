"""Diagnose what the thumb actually does during closure.

Spawns the hand alone (no cube — we want the *kinematic* intent, not the
contact-perturbed result). After settling at the pre-grasp pose, ramps the
joint targets from pre-grasp -> closure over 1 s and logs the thumb
fingertip world position + key thumb joint values at 0 %, 25 %, 50 %, 75 %,
100 %, and post-settle.

Also reports thumb joint axes (in body frame) and how they map to world
frame under the current 90 deg Y rotation, so we can reason about which
direction `rj_dg_1_1` etc. actually move the thumb.

Cube center is fixed at world (0, 0, 0.025) for distance reference even
though no cube prim is spawned.
"""
import argparse
import re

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
N_CLOSURE = int(1.0 / DT)
CUBE_CENTER = (0.0, 0.0, 0.025)

CLOSURE_TARGET_PATTERNS = {
    "rj_dg_[2-5]_2": 1.0,
    "rj_dg_[2-5]_3": 1.0,
    "rj_dg_[2-5]_4": 0.6,
    "rj_dg_1_1":      1.0,
    "rj_dg_1_2":     -1.0,
    "rj_dg_1_3":     -1.0,
    "rj_dg_1_4":     -0.6,
}

sim = SimulationContext(SimulationCfg(dt=DT))
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

pregrasp_q = hand.data.default_joint_pos.clone()
hand.write_joint_state_to_sim(pregrasp_q.clone(), hand.data.default_joint_vel.clone())
hand.set_joint_position_target(pregrasp_q.clone())

closure_q = pregrasp_q.clone()
closure_targets_resolved = {}
for pattern, value in CLOSURE_TARGET_PATTERNS.items():
    pat = re.compile(pattern)
    for i, name in enumerate(hand.joint_names):
        if pat.fullmatch(name):
            closure_q[0, i] = value
            closure_targets_resolved[name] = value

T_TIP = hand.body_names.index("rl_dg_1_4")
M_TIP = hand.body_names.index("rl_dg_3_4")
THUMB_JOINTS = ["rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4"]
THUMB_IDX = [hand.joint_names.index(j) for j in THUMB_JOINTS]


def report(label: str) -> None:
    t_tip = hand.data.body_pos_w[0, T_TIP].cpu().tolist()
    m_tip = hand.data.body_pos_w[0, M_TIP].cpu().tolist()
    d_thumb_cube = (
        (t_tip[0] - CUBE_CENTER[0]) ** 2
        + (t_tip[1] - CUBE_CENTER[1]) ** 2
        + (t_tip[2] - CUBE_CENTER[2]) ** 2
    ) ** 0.5
    thumb_joints = [float(hand.data.joint_pos[0, i]) for i in THUMB_IDX]
    print(f"  [{label:14s}] "
          f"thumb tip=({t_tip[0]:+.4f},{t_tip[1]:+.4f},{t_tip[2]:+.4f})  "
          f"middle tip=({m_tip[0]:+.4f},{m_tip[1]:+.4f},{m_tip[2]:+.4f})  "
          f"thumb-cube={d_thumb_cube:.4f}")
    print(f"  {' ' * 17}thumb joints: 1_1={thumb_joints[0]:+.3f} "
          f"1_2={thumb_joints[1]:+.3f} 1_3={thumb_joints[2]:+.3f} "
          f"1_4={thumb_joints[3]:+.3f}")


print()
print("=" * 80)
print("Closure target on the thumb (after regex resolution):")
for name in THUMB_JOINTS:
    print(f"  {name}: {closure_targets_resolved.get(name, '(no match)')}")
print()
print("Joint axes (body frame, from USD):")
print("  rj_dg_1_1: X-axis  | with rot 90° Y -> world Z-axis (vertical)")
print("  rj_dg_1_2: Z-axis  | with rot 90° Y -> world X-axis (forward)")
print("  rj_dg_1_3: X-axis  | with rot 90° Y -> world Z-axis")
print("  rj_dg_1_4: X-axis  | with rot 90° Y -> world Z-axis")
print()
print("Tracking thumb during closure ramp:")
print("=" * 80)

# Settle at pre-grasp
for _ in range(240):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)
report("pre-grasp (0%)")

checkpoints = [25, 50, 75, 100]
cp_steps = [int(N_CLOSURE * p / 100) for p in checkpoints]
cp_idx = 0
for k in range(N_CLOSURE):
    t = (k + 1) / N_CLOSURE
    q = pregrasp_q + (closure_q - pregrasp_q) * t
    hand.set_joint_position_target(q)
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)
    if cp_idx < len(checkpoints) and (k + 1) == cp_steps[cp_idx]:
        report(f"closure {checkpoints[cp_idx]:>3d}%")
        cp_idx += 1

# Hold for 60 steps for full settle
for _ in range(120):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)
report("post-settle")

simulation_app.close()
