"""Benchmark sim.step() throughput vs `solver_position_iteration_count`.

Usage (run twice, once per iter value):
    python scripts/02c_step_rate.py --solver-iter 8  --headless
    python scripts/02c_step_rate.py --solver-iter 32 --headless

Spawns DG-5F-M, resets, warms up 60 steps, then times N sim steps
(default 600 = 5 s @ dt=1/120) and reports steps/sec. Useful to estimate
the RL/MPC throughput cost of raising the position-solver iteration count.
"""
import argparse
import copy
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--solver-iter", type=int, required=True,
                    help="solver_position_iteration_count for this run")
parser.add_argument("--n-steps", type=int, default=600,
                    help="number of sim steps to time (default 600 = 5 s)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0

cfg = copy.deepcopy(DG5F_RIGHT_CFG)
cfg.prim_path = "/World/dg5f_right"
cfg.spawn.articulation_props.solver_position_iteration_count = args.solver_iter

sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.5, 0.5, 0.5], target=[0.0, 0.0, 0.2])
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

hand = Articulation(cfg)
sim.reset()

# Warm up so JIT compilation / first-iteration costs don't pollute the timing.
for _ in range(60):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)

t0 = time.perf_counter()
for _ in range(args.n_steps):
    hand.write_data_to_sim()
    sim.step()
    hand.update(DT)
t1 = time.perf_counter()

wall = t1 - t0
sps = args.n_steps / wall
print()
print("=" * 60)
print(f"BENCH  solver_iter={args.solver_iter}  steps={args.n_steps}")
print(f"  wall            : {wall:.3f} s")
print(f"  steps/sec       : {sps:.1f}")
print(f"  ms/step         : {1000.0 * wall / args.n_steps:.3f}")
print(f"  real-time ratio : {sps * DT:.2f}x")
print("=" * 60)

simulation_app.close()
