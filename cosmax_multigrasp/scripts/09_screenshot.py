"""Headless 4-view RGB screenshot of a SeqMultiGrasp grasp entry in IsaacLab.

Loads a `outputs/best_entries/*.json` (qpos + WRJ), spawns hand + cube,
then renders RGB images from front / side / top / iso cameras and saves
a 2×2 composite PNG. No GUI required.

Usage:
  PYTHONPATH=. python scripts/09_screenshot.py \\
      --json outputs/best_entries/mesh_wpen500_best.json \\
      --out outputs/best_entries/mesh_wpen500_visual.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--json", required=True)
parser.add_argument("--out", required=True,
                    help="output PNG path (2x2 composite)")
parser.add_argument("--cube_z_world", type=float, default=0.021)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--n_warmup", type=int, default=60,
                    help="sim steps before rendering (let camera lock onto frame)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG


MOUNT_TO_PALM_LOCAL = np.array([0.0, 0.0, 0.0738])
CUBE_HALF = 0.021
CUBE_SIZE = (2 * CUBE_HALF,) * 3
DT = 1.0 / 120.0
LABELS = ["front", "side", "top", "iso"]


def main():
    with open(args.json) as f:
        entry = json.load(f)
    qpos = entry["qpos"]

    cube_pos_world = np.array([0.0, 0.0, args.cube_z_world])
    palm_euler = np.array([qpos["WRJRx"], qpos["WRJRy"], qpos["WRJRz"]])
    palm_rot = R.from_euler("xyz", palm_euler)
    palm_pos_world = cube_pos_world + np.array(
        [qpos["WRJTx"], qpos["WRJTy"], qpos["WRJTz"]])
    mount_pos = palm_pos_world + palm_rot.apply(-MOUNT_TO_PALM_LOCAL)
    q_xyzw = palm_rot.as_quat()
    mount_quat = (q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])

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
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(cube_pos_world)),
    )
    cube = RigidObject(cube_cfg)
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))

    # 4 cameras, one per origin Xform.
    for i in range(4):
        sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
    cam_cfg = CameraCfg(
        prim_path="/World/Cam_.*/Sensor",
        update_period=0,
        height=args.height,
        width=args.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
        ),
    )
    camera = Camera(cfg=cam_cfg)

    sim.reset()

    device = hand.device
    closure_q = hand.data.default_joint_pos.clone()
    for name, value in qpos.items():
        if name.startswith("WRJ"):
            continue
        if name in hand.joint_names:
            closure_q[0, hand.joint_names.index(name)] = float(value)

    pose = torch.tensor(
        [[mount_pos[0], mount_pos[1], mount_pos[2],
          mount_quat[0], mount_quat[1], mount_quat[2], mount_quat[3]]],
        device=device, dtype=torch.float,
    )
    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(closure_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(closure_q.clone())

    # Place 4 cameras around scene, all looking at midpoint(hand, cube).
    # Hand mount ≈ (0.02, -0.08, 0.10), cube at (0, 0, 0.02). Compromise look-at:
    target_xyz = np.array([(mount_pos[0] + cube_pos_world[0]) / 2,
                           (mount_pos[1] + cube_pos_world[1]) / 2,
                           0.06])
    r = 0.35  # camera distance from target
    cam_positions = torch.tensor([
        [target_xyz[0],         target_xyz[1] - r, target_xyz[2]],         # front (looking +Y)
        [target_xyz[0] + r,     target_xyz[1],     target_xyz[2]],         # side  (looking -X)
        [target_xyz[0],         target_xyz[1],     target_xyz[2] + r],     # top   (looking -Z)
        [target_xyz[0] + r*0.7, target_xyz[1] - r*0.7, target_xyz[2] + r*0.5],  # iso
    ], dtype=torch.float, device=device)
    cam_targets = torch.tensor(
        [target_xyz.tolist()] * 4, dtype=torch.float, device=device)
    camera.set_world_poses_from_view(cam_positions, cam_targets)

    # Warm up: a few sim steps so cameras render the scene properly.
    for _ in range(args.n_warmup):
        hand.write_root_pose_to_sim(pose)
        hand.set_joint_position_target(closure_q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
        camera.update(dt=DT)

    rgb = camera.data.output["rgb"]  # (4, H, W, 3) uint8 or float
    print(f"  RGB tensor: shape={tuple(rgb.shape)}  dtype={rgb.dtype}")
    rgb_np = rgb.cpu().numpy()
    if rgb_np.dtype != np.uint8:
        rgb_np = (rgb_np * 255).clip(0, 255).astype(np.uint8)
    # Drop alpha if present.
    if rgb_np.shape[-1] == 4:
        rgb_np = rgb_np[..., :3]

    # Composite 2x2.
    h, w = args.height, args.width
    composite = np.zeros((2 * h, 2 * w, 3), dtype=np.uint8)
    composite[0:h,    0:w,    :] = rgb_np[0]  # front (top-left)
    composite[0:h,    w:2*w,  :] = rgb_np[1]  # side (top-right)
    composite[h:2*h,  0:w,    :] = rgb_np[2]  # top (bottom-left)
    composite[h:2*h,  w:2*w,  :] = rgb_np[3]  # iso (bottom-right)

    # Save with PIL + text labels via draw.
    img = Image.fromarray(composite)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    label_pos = [(10, 10), (w + 10, 10), (10, h + 10), (w + 10, h + 10)]
    for txt, pos in zip(LABELS, label_pos):
        draw.text(pos, txt, fill=(255, 255, 255))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"  saved -> {out_path}")

    simulation_app.close()


if __name__ == "__main__":
    main()
