"""Diagnostic: inspect USD stage after hand+cube spawn.

Reproduces the spawn sequence of 08_visualize_static.py, then dumps:
  1. Full stage prim tree
  2. /World/dg5f_right prim existence + visibility + xform + bounds
  3. USD file path existence check
  4. Recent omni warnings/errors related to articulation/usd

Headless, no GUI.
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

import os
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG, DG5F_RIGHT_USD


CUBE_HALF = 0.021
CUBE_SIZE = (2 * CUBE_HALF,) * 3
DT = 1.0 / 120.0


def dump_stage(stage, header):
    print()
    print("=" * 80)
    print(header)
    print("=" * 80)
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        typ = prim.GetTypeName()
        active = prim.IsActive()
        valid = prim.IsValid()
        # Indent by depth
        depth = path.count("/") - 1
        indent = "  " * depth
        print(f"  {indent}{path:<70} type={typ:<20} active={active} valid={valid}")


def inspect_hand_prim(stage):
    print()
    print("=" * 80)
    print("Hand prim inspection")
    print("=" * 80)
    candidate_paths = [
        "/World/dg5f_right",
        "/World/dg5f_right/rl_dg_mount",
    ]
    for p in candidate_paths:
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            print(f"  {p}: NOT VALID (does not exist)")
            continue
        print(f"  {p}:")
        print(f"    type={prim.GetTypeName()}  active={prim.IsActive()}")
        # visibility
        from pxr import UsdGeom
        imageable = UsdGeom.Imageable(prim)
        if imageable:
            vis_attr = imageable.GetVisibilityAttr()
            vis = vis_attr.Get() if vis_attr else "<no attr>"
            print(f"    visibility attr = {vis}")
            comp = imageable.ComputeVisibility()
            print(f"    ComputeVisibility() = {comp}")
            # bounds (purposes: 'default')
            bounds = imageable.ComputeWorldBound(0.0, "default")
            r = bounds.ComputeAlignedRange()
            if r.IsEmpty():
                print(f"    world bounds: EMPTY")
            else:
                mn, mx = r.GetMin(), r.GetMax()
                print(f"    world bounds: min={mn}  max={mx}")
        # xform translate
        for attr_name in ("xformOp:translate", "xformOp:orient", "xformOp:scale"):
            attr = prim.GetAttribute(attr_name)
            if attr.IsValid():
                print(f"    {attr_name} = {attr.Get()}")
        # children count
        n_children = sum(1 for _ in prim.GetAllChildren())
        print(f"    child count: {n_children}")


def main():
    print()
    print("USD file path existence:")
    print(f"  DG5F_RIGHT_USD = {DG5F_RIGHT_USD}")
    print(f"  exists?      = {os.path.exists(DG5F_RIGHT_USD)}")
    print(f"  size (bytes) = {os.path.getsize(DG5F_RIGHT_USD) if os.path.exists(DG5F_RIGHT_USD) else 'N/A'}")

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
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
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.021)),
    )
    cube = RigidObject(cube_cfg)
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))

    # Stage dump BEFORE sim.reset() (right after spawn)
    stage = sim.stage
    dump_stage(stage, "Stage AFTER spawn (BEFORE sim.reset())")
    inspect_hand_prim(stage)

    sim.reset()

    # Stage dump AFTER reset
    dump_stage(stage, "Stage AFTER sim.reset()")
    inspect_hand_prim(stage)

    # Articulation-side info
    print()
    print("=" * 80)
    print("Articulation runtime info")
    print("=" * 80)
    print(f"  hand.body_names ({len(hand.body_names)}): {hand.body_names}")
    print(f"  hand.joint_names ({len(hand.joint_names)}): {hand.joint_names}")
    print(f"  hand.data.root_pos_w[0] = {hand.data.root_pos_w[0].cpu().tolist()}")
    print(f"  hand.data.body_pos_w shape: {tuple(hand.data.body_pos_w.shape)}")

    simulation_app.close()


if __name__ == "__main__":
    main()
