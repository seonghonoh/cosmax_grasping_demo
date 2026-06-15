"""Render every grasp pose in a synth-result .npy as a 4-view PNG using
IsaacSim. Generic version of render_grasp_batch.py — spawns an arbitrary
USD instead of a cube.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--npy", required=True)
ap.add_argument("--object_usd", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--top_n", type=int, default=0, help="0 = all entries")
ap.add_argument("--idxs", type=str, default=None,
                help="comma-separated specific indices (raw npy order); "
                     "overrides --top_n. e.g. '5,99'")
ap.add_argument("--cam_dist", type=float, default=0.28,
                help="camera distance from object center (m)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as ScipyRot  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402

from envs.dg5fm import DG5F_RIGHT_CFG  # noqa: E402
from isaaclab.assets import ArticulationCfg as _ArtCfg  # noqa: E402


DT = 1.0 / 120.0


def quat_from_euler_sxyz(rx, ry, rz):
    qxyzw = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_quat()
    return float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])


def main():
    data = np.load(args.npy, allow_pickle=True)
    if args.idxs:
        order = [int(s) for s in args.idxs.split(",")]
    elif args.top_n > 0:
        if "energy" in data[0]:
            order = sorted(range(len(data)), key=lambda i: data[i]["energy"])[:args.top_n]
        else:
            order = list(range(min(args.top_n, len(data))))
    else:
        order = list(range(len(data)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.22, 0.22, 0.18], target=[0.0, 0.0, 0.02])
    sim_utils.DistantLightCfg(intensity=3500.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3500.0))
    sim_utils.DomeLightCfg(intensity=800.0, color=(0.85, 0.85, 0.9)).func(
        "/World/Dome", sim_utils.DomeLightCfg(intensity=800.0))

    hand_cfg = DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right")
    hand_cfg.init_state = _ArtCfg.InitialStateCfg(
        pos=hand_cfg.init_state.pos, rot=hand_cfg.init_state.rot,
        joint_pos={}, joint_vel={},
    )
    hand = Articulation(hand_cfg)

    obj_cfg = RigidObjectCfg(
        prim_path="/World/object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(args.object_usd).resolve()),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    obj = RigidObject(obj_cfg)

    d = args.cam_dist
    cams = [
        ("front +X",  [d,   0.0, 0.05]),
        ("side +Y",   [0.0, d,   0.05]),
        ("top +Z",    [0.0, 0.0, d + 0.05]),
        ("iso",       [d * 0.78, d * 0.78, d * 0.65]),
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
    target = torch.tensor([[0.0, 0.0, 0.0]], device=device).expand(4, 3)
    eyes = torch.tensor([c[1] for c in cams], device=device, dtype=torch.float)
    camera.set_world_poses_from_view(eyes, target)

    obj_init = torch.tensor([[0, 0, 0, 1, 0, 0, 0]], device=device, dtype=torch.float)
    obj_zero_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    zero_root_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    zero_joint_v = torch.zeros_like(hand.data.default_joint_vel)

    for rank, idx in enumerate(order):
        entry = data[idx]
        q = entry["qpos"]
        root_xyz = (q["WRJTx"], q["WRJTy"], q["WRJTz"])
        quat = quat_from_euler_sxyz(q["WRJRx"], q["WRJRy"], q["WRJRz"])
        pose_t = torch.tensor([[*root_xyz, *quat]], device=device, dtype=torch.float)

        j_target = torch.zeros_like(hand.data.default_joint_pos)
        for i, name in enumerate(hand.joint_names):
            j_target[0, i] = float(q.get(name, 0.0))

        hand.write_root_pose_to_sim(pose_t)
        hand.write_root_velocity_to_sim(zero_root_v)
        hand.write_joint_state_to_sim(j_target, zero_joint_v)
        hand.set_joint_position_target(j_target.clone())
        obj.write_root_pose_to_sim(obj_init)
        obj.write_root_velocity_to_sim(obj_zero_v)

        for _ in range(6):
            hand.write_root_pose_to_sim(pose_t)
            hand.write_root_velocity_to_sim(zero_root_v)
            hand.write_joint_state_to_sim(j_target, zero_joint_v)
            obj.write_root_pose_to_sim(obj_init)
            obj.write_root_velocity_to_sim(obj_zero_v)
            sim.step()
            hand.update(DT); obj.update(DT)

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

        title_h = 50
        final = np.full((h * 2 + title_h, w * 2, 3), 255, dtype=np.uint8)
        final[title_h:] = canvas
        title_img = Image.fromarray(final)
        draw = ImageDraw.Draw(title_img)
        if "energy" in entry:
            title = (f"rank={rank} idx={idx}  "
                     f"E_fc={entry['E_fc']:.3f}  "
                     f"E_dis={entry['E_dis'] * 1000:.2f}mm  "
                     f"E_pen={entry['E_pen'] * 1000:.2f}mm  "
                     f"energy={entry['energy']:.2f}")
            fname = f"rank{rank:03d}_idx{idx:03d}_E{entry['energy']:.3f}.png"
        else:
            orig = entry.get("original_idx", idx)
            title = f"rank={rank} idx={idx}  orig_idx={orig}"
            fname = f"rank{rank:03d}_origidx{orig:03d}.png"
        draw.text((20, 14), title, fill="black")
        out_path = out_dir / fname
        Image.fromarray(np.asarray(title_img)).save(out_path)
        print(f"  [{rank+1}/{len(order)}] saved {fname}")

    # NOTE: simulation_app.close() can hang in headless camera mode after a
    # successful render (replicator pipeline never drains). Bypassing close()
    # with os._exit(0) — outputs are already saved by this point. Same pattern
    # as scripts/b0_lift.py:893.
    print("[done] all renders saved; bypassing close() to avoid replicator hang",
          flush=True)
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
