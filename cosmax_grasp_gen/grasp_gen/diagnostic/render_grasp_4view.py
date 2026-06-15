"""Render a single grasp pose as a 4-view PNG with consistent medium-zoom
cameras. Designed for result presentation (saved to outputs/result/).
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--npy", required=True)
ap.add_argument("--idx", type=int, required=True)
ap.add_argument("--cube_size", type=float, default=0.06)
ap.add_argument("--out", required=True)
ap.add_argument("--object_usd", type=str, default=None)
ap.add_argument("--object_z_lower", type=float, default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as ScipyRot  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402

from envs.dg5fm import DG5F_RIGHT_CFG  # noqa: E402


DT = 1.0 / 120.0
DG5FM_JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]


def quat_from_euler_sxyz(rx, ry, rz):
    qxyzw = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_quat()
    return float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])


def main():
    data = np.load(args.npy, allow_pickle=True)
    entry = data[args.idx]
    q = entry["qpos"]
    root_xyz = (q["WRJTx"], q["WRJTy"], q["WRJTz"])
    quat = quat_from_euler_sxyz(q["WRJRx"], q["WRJRy"], q["WRJRz"])

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.22, 0.22, 0.18], target=[0.0, 0.0, 0.02])
    sim_utils.DistantLightCfg(intensity=3500.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3500.0))
    sim_utils.DomeLightCfg(intensity=800.0, color=(0.85, 0.85, 0.9)).func(
        "/World/Dome", sim_utils.DomeLightCfg(intensity=800.0))
    # Visible table
    obj_min_z = (args.object_z_lower if args.object_z_lower is not None
                 else -args.cube_size / 2)
    gp_cfg = sim_utils.GroundPlaneCfg(physics_material=None)
    gp_cfg.func("/World/groundPlane", gp_cfg, translation=(0, 0, obj_min_z))

    # Override env's pre-curl init to all zeros so spawn is clean
    from isaaclab.assets import ArticulationCfg as _ArtCfg
    hand_cfg = DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right")
    hand_cfg.init_state = _ArtCfg.InitialStateCfg(
        pos=hand_cfg.init_state.pos, rot=hand_cfg.init_state.rot,
        joint_pos={}, joint_vel={},
    )
    hand = Articulation(hand_cfg)
    if args.object_usd:
        cube_cfg = RigidObjectCfg(
            prim_path="/World/cube",
            spawn=sim_utils.UsdFileCfg(
                usd_path=args.object_usd,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        )
    else:
        cube_cfg = RigidObjectCfg(
            prim_path="/World/cube",
            spawn=sim_utils.CuboidCfg(
                size=(args.cube_size,) * 3,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.75, 0.30)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        )
    cube = RigidObject(cube_cfg)

    # 4 cameras: front (+X), side (+Y), top (+Z), iso. Medium distance.
    cams = [
        ("front +X",  [0.28, 0.00, 0.05]),
        ("side +Y",   [0.00, 0.28, 0.05]),
        ("top +Z",    [0.00, 0.00, 0.32]),
        ("iso",       [0.22, 0.22, 0.18]),
    ]
    for i in range(len(cams)):
        sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
    cam_cfg = CameraCfg(
        prim_path="/World/Cam_.*/Sensor",
        update_period=0, height=560, width=720, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
        ),
    )
    camera = Camera(cfg=cam_cfg)

    sim.reset()
    device = hand.device

    # All 4 cameras look at the same target near cube center
    target = torch.tensor([[0.0, 0.0, 0.02]], device=device).expand(4, 3)
    eyes = torch.tensor([c[1] for c in cams], device=device, dtype=torch.float)
    camera.set_world_poses_from_view(eyes, target)

    # Set hand to synth pose
    pose_t = torch.tensor([[*root_xyz, *quat]], device=device, dtype=torch.float)
    hand.write_root_pose_to_sim(pose_t)
    hand.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    j_target = torch.zeros_like(hand.data.default_joint_pos)
    for i, name in enumerate(hand.joint_names):
        j_target[0, i] = float(q.get(name, 0.0))
    hand.write_joint_state_to_sim(j_target, hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(j_target.clone())

    cube_init = torch.tensor([[0, 0, 0, 1, 0, 0, 0]], device=device, dtype=torch.float)
    cube_zero_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    zero_root_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    zero_joint_v = torch.zeros_like(hand.data.default_joint_vel)
    for _ in range(8):
        hand.write_root_pose_to_sim(pose_t)
        hand.write_root_velocity_to_sim(zero_root_v)
        hand.write_joint_state_to_sim(j_target, zero_joint_v)
        cube.write_root_pose_to_sim(cube_init)
        cube.write_root_velocity_to_sim(cube_zero_v)
        sim.step()
        hand.update(DT); cube.update(DT)

    camera.update(DT)
    imgs = camera.data.output["rgb"][:, :, :, :3].cpu().numpy()
    h, w = imgs.shape[1], imgs.shape[2]
    canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
    for k, (label, _) in enumerate(cams):
        r, c = k // 2, k % 2
        img = Image.fromarray(imgs[k])
        draw = ImageDraw.Draw(img)
        draw.text((12, 12), label, fill="white")
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = np.asarray(img)

    # Title bar at top
    title_h = 50
    final = np.full((h * 2 + title_h, w * 2, 3), 255, dtype=np.uint8)
    final[title_h:] = canvas
    title_img = Image.fromarray(final)
    draw = ImageDraw.Draw(title_img)
    title = (f"idx={args.idx}  "
             f"E_fc={entry['E_fc']:.3f}  "
             f"E_dis={entry['E_dis'] * 1000:.2f}mm  "
             f"E_pen={entry['E_pen'] * 1000:.2f}mm  "
             f"energy={entry['energy']:.2f}")
    draw.text((20, 14), title, fill="black")
    final = np.asarray(title_img)
    Image.fromarray(final).save(args.out)
    print(f"saved {args.out}")

    simulation_app.close()


if __name__ == "__main__":
    main()
