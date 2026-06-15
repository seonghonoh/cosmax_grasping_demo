"""Diagnostic: inspect upstream USD layers + composition (Mesh existence).

Opens upstream `dg5f_right.usd` directly via pxr.Usd.Stage to check:
  1. Sublayer paths
  2. References
  3. Mesh prim count via full Traverse
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, Sdf

USD_FILES = [
    "/home/shnoh/projects/cosmax_multigrasp/assets/dg5f_right_free.usd",
    "/home/shnoh/projects/cosmax_multigrasp/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd",
    "/home/shnoh/projects/cosmax_multigrasp/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/configuration/dg5f_right_base.usd",
    "/home/shnoh/projects/cosmax_multigrasp/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/configuration/dg5f_right_physics.usd",
    "/home/shnoh/projects/cosmax_multigrasp/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/configuration/dg5f_right_sensor.usd",
]


def main():
    for usd_path in USD_FILES:
        print()
        print("=" * 80)
        print(f"USD: {usd_path}")
        print("=" * 80)
        stage = Usd.Stage.Open(usd_path)
        if not stage:
            print("  FAILED to open")
            continue
        root = stage.GetRootLayer()
        print(f"  defaultPrim   : {stage.GetDefaultPrim()}")
        print(f"  metersPerUnit : {UsdGeom.GetStageMetersPerUnit(stage)}")
        print(f"  subLayerPaths : {list(root.subLayerPaths)}")
        # Count prim types via Traverse
        type_counts = {}
        for prim in stage.Traverse():
            t = prim.GetTypeName()
            type_counts[t] = type_counts.get(t, 0) + 1
        print(f"  prim count    : {sum(type_counts.values())}")
        print(f"  prim types:")
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"    {t or '<empty>':<30} {c}")
        # Find references and payloads on top-level prims
        print(f"  references / payloads on top-level prims:")
        for prim in stage.GetPseudoRoot().GetAllChildren():
            refs = prim.GetReferences()
            pls = prim.GetPayloads()
            metadata = prim.GetMetadata("references") or []
            print(f"    {prim.GetPath()}: refs metadata={metadata}")
    simulation_app.close()


if __name__ == "__main__":
    main()
