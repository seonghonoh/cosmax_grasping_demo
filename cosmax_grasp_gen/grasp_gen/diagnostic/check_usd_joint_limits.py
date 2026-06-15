"""Diagnose joint limit enforcement in the spawned articulation.

Loads the USD wrapper, spawns the hand, then queries:
  1. USD-side: each joint prim's lowerLimit/upperLimit attributes
  2. IsaacLab-side: hand.data.joint_pos_limits tensor
If either is missing, joints can spin past URDF limits (we observed
+12 rad on rj_dg_1_3 with URDF limit ±π/2).
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

print("[diag] app launched", flush=True)

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

from envs.dg5fm import DG5F_RIGHT_CFG, DG5F_RIGHT_USD  # noqa: E402


def main():
    # USD-side check (no sim needed)
    print(f"\n=== USD-side joint limits ({Path(DG5F_RIGHT_USD).name}) ===")
    stage = Usd.Stage.Open(DG5F_RIGHT_USD)
    for prim in stage.Traverse():
        t = str(prim.GetTypeName())
        if t in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            joint = UsdPhysics.RevoluteJoint(prim) if t == "PhysicsRevoluteJoint" \
                else UsdPhysics.PrismaticJoint(prim)
            lo = joint.GetLowerLimitAttr().Get()
            hi = joint.GetUpperLimitAttr().Get()
            name = str(prim.GetPath()).split("/")[-1]
            print(f"  {name:<18}  type={t}  lower={lo}  upper={hi}")
    # Also walk for prismatic just in case
    print()

    # IsaacLab-side: spawn and query
    sim = SimulationContext(SimulationCfg(dt=1/120))
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    sim.reset()

    print("=== IsaacLab articulation joint limits ===")
    print(f"  joint_pos_limits shape: {hand.data.joint_pos_limits.shape}")
    print(f"  {'joint name':<14} {'lower':>10} {'upper':>10}")
    print("  " + "-" * 40)
    for i, name in enumerate(hand.joint_names):
        lo = float(hand.data.joint_pos_limits[0, i, 0])
        hi = float(hand.data.joint_pos_limits[0, i, 1])
        print(f"  {name:<14} {lo:>10.4f} {hi:>10.4f}")

    # Self-collision setting
    print()
    print("=== Articulation self-collision setting ===")
    # From cfg
    print(f"  cfg.articulation_props.enabled_self_collisions = "
          f"{DG5F_RIGHT_CFG.spawn.articulation_props.enabled_self_collisions}")

    simulation_app.close()


if __name__ == "__main__":
    main()
