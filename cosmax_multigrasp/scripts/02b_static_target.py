"""Steady-state tracking test for DG-5F-M.

Two phases. Each holds a static target, settles, and prints actual-vs-target
per joint.

  Phase A: every joint commanded to 50 % of its flexion-direction limit
           (signed; for rj_dg_1_2 with limit [-2.705, 0.0] -> target -1.352).
           Settle 5 s.
  Phase B: every joint commanded to 0. Settle 10 s, with the index-finger
           joints (rj_dg_1_1, rj_dg_1_3) sampled every 1 s so we can see
           whether residual error is still decaying or has flat-lined.

Goal: distinguish "settle was too short" from "stiffness is structurally
insufficient" for the index-finger gravity-loaded steady-state error.
Run headless for speed.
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
SETTLE_STEPS_A = 600   # 5 s
SETTLE_STEPS_B = 1200  # 10 s
TRACK_EVERY = 120      # 1 s
LIMIT_FRAC = 0.5

sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.5, 0.5, 0.5], target=[0.0, 0.0, 0.2])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

lo = hand.data.joint_pos_limits[0, :, 0].to(hand.device)
hi = hand.data.joint_pos_limits[0, :, 1].to(hand.device)
# Per-joint signed flexion limit -> the limit endpoint with the larger magnitude.
signed_limit = torch.where(hi.abs() >= lo.abs(), hi, lo)

target_flex = torch.zeros((1, hand.num_joints), device=hand.device)
target_flex[0] = signed_limit * LIMIT_FRAC
target_zero = torch.zeros_like(target_flex)


def run_phase(target: torch.Tensor, label: str, settle_steps: int,
              track_index_finger: bool = False) -> None:
    print()
    print("=" * 72)
    print(f"Phase: {label}  (settle {settle_steps} steps = {settle_steps * DT:.1f} s)")
    print("=" * 72)
    hand.set_joint_position_target(target)

    track_idx = None
    samples: list[tuple[float, float, float]] = []
    if track_index_finger:
        track_idx = (hand.joint_names.index("rj_dg_1_1"),
                     hand.joint_names.index("rj_dg_1_3"))

    for step in range(settle_steps):
        hand.write_data_to_sim()
        sim.step()
        hand.update(DT)
        if track_idx is not None and (step + 1) % TRACK_EVERY == 0:
            t_sec = (step + 1) * DT
            actual_now = hand.data.joint_pos[0]
            e1 = float(actual_now[track_idx[0]] - target[0, track_idx[0]])
            e3 = float(actual_now[track_idx[1]] - target[0, track_idx[1]])
            samples.append((t_sec, e1, e3))

    actual = hand.data.joint_pos[0]
    print(f"  {'joint':14s}  {'target':>9s}  {'actual':>9s}  {'err':>9s}")
    print(f"  {'-'*14}  {'-'*9}  {'-'*9}  {'-'*9}")
    for i, name in enumerate(hand.joint_names):
        t = float(target[0, i])
        a = float(actual[i])
        e = a - t
        print(f"  {name:14s}  {t:+9.4f}  {a:+9.4f}  {e:+9.4f}")
    err_abs = (actual - target[0]).abs()
    print(f"  ----  summary:  max |err| = {float(err_abs.max()):.4f},  "
          f"mean |err| = {float(err_abs.mean()):.4f} rad")

    if samples:
        print()
        print(f"  index-finger convergence:")
        print(f"  {'t (s)':>6}  {'rj_dg_1_1 err':>15}  {'rj_dg_1_3 err':>15}")
        for t_sec, e1, e3 in samples:
            print(f"  {t_sec:6.1f}  {e1:+15.4f}  {e3:+15.4f}")


run_phase(target_flex, f"all joints -> {int(LIMIT_FRAC * 100)}% of flexion limit",
          SETTLE_STEPS_A)
run_phase(target_zero, "all joints -> 0 rad (return)",
          SETTLE_STEPS_B, track_index_finger=True)

simulation_app.close()
