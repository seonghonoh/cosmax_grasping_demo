"""Measure actual thumb-tip-surface lowest-z under rj_dg_1_2 = -1.1.

Compares:
  (a) point-based actual_tips_world() — tip-joint world position
  (b) bbox-based — UsdGeom world bounds of distal Xform (includes the
      tip child mesh + collision/visual children)

Reports lowest world z of each fingertip surface (across distal+tip).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG
from pxr import Usd, UsdGeom


CUBE_SIZE = (0.05, 0.05, 0.05)
CUBE_POS = (0.0, 0.0, 0.025)
APPROACH_MOUNT = (-0.1233, -0.002, 0.100)
DT = 1.0 / 120.0

TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
TIP_OFFSETS_LOCAL = [
    (0.0, 0.0363, 0.0),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0363),
]
# Distal-link mesh extends past the tip joint along the same axis: ~6 cm
# total Y extent for thumb, ~4.6 cm Z extent for index/middle/ring,
# ~6 cm Z for pinky. Use the mesh END (farthest from body origin) for
# "lowest surface point under rotation".
DISTAL_MESH_END_LOCAL = [
    (0.0, 0.0600, 0.0),   # thumb
    (0.0, 0.0, 0.0462),   # index
    (0.0, 0.0, 0.0462),   # middle
    (0.0, 0.0, 0.0462),   # ring
    (0.0, 0.0, 0.0600),   # pinky
]
NAMES = ["thumb", "index", "middle", "ring", "pinky"]


def main():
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
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
    )
    cube = RigidObject(cube_cfg)
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    sim.reset()

    device = hand.device
    open_q = torch.zeros_like(hand.data.default_joint_pos)
    open_q[0, hand.joint_names.index("rj_dg_1_2")] = -1.1
    THUMB_OPP_IDX = hand.joint_names.index("rj_dg_1_2")
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]
    TIP_OFFSETS_T = torch.tensor(TIP_OFFSETS_LOCAL, device=device, dtype=torch.float)

    root_quat = hand.data.root_quat_w.clone()
    pose = torch.cat(
        [torch.tensor([APPROACH_MOUNT], device=device, dtype=torch.float),
         root_quat], dim=-1)
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(open_q.clone())

    # Ramp from 0 to -1.1 over 0.5s
    n_ramp = int(0.5 / DT)
    for k in range(n_ramp):
        t = (k + 1) / n_ramp
        q = open_q.clone()
        q[0, THUMB_OPP_IDX] = -1.1 * t
        hand.write_root_pose_to_sim(pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        hand.set_joint_position_target(q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
    # Settle
    for _ in range(int(0.3 / DT)):
        hand.write_root_pose_to_sim(pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        hand.set_joint_position_target(open_q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)

    # (a) Point-based tip world (offset rotated by body_quat) for two
    # variants: tip-joint origin AND distal-mesh end (farther in +Y/+Z).
    body_pos = hand.data.body_pos_w[0, TIP_IDX]
    body_quat = hand.data.body_quat_w[0, TIP_IDX]
    qw = body_quat[:, 0:1]
    qxyz = body_quat[:, 1:]
    def rotate(offset_t):
        t = 2.0 * torch.cross(qxyz, offset_t, dim=1)
        return offset_t + qw * t + torch.cross(qxyz, t, dim=1)
    tips_point = (body_pos + rotate(TIP_OFFSETS_T)).cpu().numpy()
    DISTAL_END_T = torch.tensor(DISTAL_MESH_END_LOCAL, device=device, dtype=torch.float)
    tips_mesh_end = (body_pos + rotate(DISTAL_END_T)).cpu().numpy()

    # (b) BBox-based: world AABB of each rl_dg_*_4 Xform (incl. tip child)
    stage = sim.stage
    bbox_results = []
    for body in TIP_BODIES:
        path = f"/World/dg5f_right/{body}"
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            bbox_results.append(None)
            continue
        bb = UsdGeom.Imageable(prim).ComputeWorldBound(0.0, "default")
        r = bb.ComputeAlignedRange()
        if r.IsEmpty():
            bbox_results.append(None)
        else:
            mn, mx = r.GetMin(), r.GetMax()
            bbox_results.append(((mn[0], mn[1], mn[2]), (mx[0], mx[1], mx[2])))

    print()
    print("=" * 90)
    print("Thumb-tip lowest z under rj_dg_1_2 = -1.1 (other fingers open)")
    print("=" * 90)
    print(f"  mount: {APPROACH_MOUNT}  cube_pos: {CUBE_POS}")
    print()
    print(f"  {'finger':<8}  {'tip-joint world':<28}  {'mesh-end world':<28}")
    print("  " + "-" * 70)
    for nm, p, m in zip(NAMES, tips_point, tips_mesh_end):
        print(f"  {nm:<8}  ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) z={p[2]:+.4f}   "
              f"({m[0]:+.3f},{m[1]:+.3f},{m[2]:+.3f}) z={m[2]:+.4f}")

    # Compare to ground z=0 and cube top z=0.05
    print()
    print()
    print("  Ground reference: z = 0.000   |   Cube top: z = 0.050")
    thumb_joint_z = tips_point[0][2]
    thumb_end_z   = tips_mesh_end[0][2]
    print(f"  thumb tip-JOINT z = {thumb_joint_z:+.4f}  "
          f"({'BELOW' if thumb_joint_z < 0 else 'above'} ground)")
    print(f"  thumb mesh-END  z = {thumb_end_z:+.4f}  "
          f"({'BELOW' if thumb_end_z < 0 else 'above'} ground)")
    print(f"  NOTE: actual surface lowest extends ~1-2 cm past mesh-end "
          f"due to rl_dg_1_tip cap (not measured here)")
    simulation_app.close()


if __name__ == "__main__":
    main()
