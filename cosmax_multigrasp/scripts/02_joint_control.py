"""Sin-wave joint control sanity test for DG-5F-M.

Every finger joint oscillates 0 -> max-flexion-direction limit -> 0 over a 5 s
period for 5 cycles. After the run, prints max tracking error per joint and
flags any joint whose error exceeds TRACKING_TOL (likely a stiffness issue).

GUI mode keeps the window open after the trajectory finishes.
"""
import argparse
import math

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
PERIOD = 5.0
N_CYCLES = 5
TRACKING_TOL = 0.1  # rad; flag joints whose worst error exceeds this
# Stay short of joint limits — full flexion (e.g. rj_dg_1_2 at -155 deg) risks
# self-collision and isn't what grasp poses actually use.
AMP_FRAC = 0.7

sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.5, 0.5, 0.5], target=[0.0, 0.0, 0.2])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()

# Per-joint flexion amplitude: the limit (signed) with the larger magnitude.
# Trajectory:  target = amp * (1 - cos(2*pi*t / PERIOD)) / 2  -> 0..amp..0
lo = hand.data.joint_pos_limits[0, :, 0]
hi = hand.data.joint_pos_limits[0, :, 1]
amp = (torch.where(hi.abs() >= lo.abs(), hi, lo) * AMP_FRAC).to(hand.device)
target = torch.zeros((1, hand.num_joints), device=hand.device)
max_err = torch.zeros(hand.num_joints, device=hand.device)

total_steps = int(N_CYCLES * PERIOD / DT)
print(f"running {N_CYCLES} cycles of {PERIOD}s sin oscillation "
      f"({total_steps} sim steps @ dt={DT*1000:.1f} ms)...")

for step in range(total_steps):
    t = step * DT
    phase = (1.0 - math.cos(2.0 * math.pi * t / PERIOD)) * 0.5
    target[0] = amp * phase

    hand.set_joint_position_target(target)
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

    err = (hand.data.joint_pos[0] - target[0]).abs()
    max_err = torch.maximum(max_err, err)

print()
print("=" * 60)
print("max tracking error per joint (rad):")
print("=" * 60)
n_flagged = 0
for i, name in enumerate(hand.joint_names):
    e = float(max_err[i])
    a = float(amp[i])
    flag = ""
    if e > TRACKING_TOL:
        flag = "  <-- LARGE (likely insufficient stiffness)"
        n_flagged += 1
    print(f"  [{i:2d}] {name:14s}  amp={a:+.3f}  err={e:+.4f}{flag}")
print("=" * 60)
print(f"{n_flagged}/{hand.num_joints} joints exceeded tracking tolerance "
      f"{TRACKING_TOL} rad")
print()

if args.headless:
    simulation_app.close()
else:
    print("trajectory done — close the GUI window to exit.")
    while simulation_app.is_running():
        sim.step()
    simulation_app.close()
