"""Pose-only inspection (no settle, no effort, no lift).

Spawns rank-K synth pose in IsaacLab, captures 6 close-up camera angles
around the hand+cube, and reports per-finger pulp-to-cube-surface gap
with direction info so we can tell whether the gap is:
  - uniform across fingers (synth converged short of contact)
  - one finger far / others close (geometry mismatch)
  - thumb side vs 4-finger side imbalance (opposition issue)
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--rank", type=int, default=0,
                help="rank in synth output (sorted by total energy)")
ap.add_argument("--idx", type=int, default=None,
                help="load entry by raw npy index instead of rank")
ap.add_argument("--npy", type=str, default=None,
                help="path to result .npy (default: b0_dg5fm_cube/results/cube.npy)")
ap.add_argument("--gui", action="store_true",
                help="open IsaacSim window; sim runs continuously until killed")
ap.add_argument("--gui_seconds", type=float, default=0,
                help="if >0 and --gui set, auto-exit after this many seconds "
                     "(useful for video recording wrapper)")
ap.add_argument("--cube_size", type=float, default=0.042)
ap.add_argument("--out_prefix", type=str, default=None,
                help="prefix for output PNGs (default: outputs/b0_lift/rank{K}_gui_check)")
ap.add_argument("--ground_z", type=float, default=None,
                help="if set, spawn a GroundPlane at this z (m). Default: "
                     "place ground just below the cube's lowest face so the "
                     "scene has a floor visible in GUI but the cube stays "
                     "free of it. Use --ground_z=disabled to skip.")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if not args.gui:
    args.headless = True
args.enable_cameras = True

if args.out_prefix is None:
    args.out_prefix = str(PROJECT_ROOT / f"outputs/b0_lift/rank{args.rank}_gui_check")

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
DEFAULT_NPY = (PROJECT_ROOT
               / "third_party/SeqMultiGrasp/data/experiments/b0_dg5fm_cube/results/cube.npy")
DG5FM_JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]

# Tip offsets from distal-link origin to fingertip surface (in distal-link
# frame). For thumb tip extends in +Y; for fingers 2-5 in +Z. Same values
# as used in cosmax_multigrasp 14_grasp_phased.py.
# The pulp surface offset is added to put the analysis at the actual
# contact face, NOT the joint origin.
TIP_FINGER_OFFSETS = {
    # body_name: (tip_origin_in_distal_frame, pulp_surface_offset_in_tip_frame)
    "rl_dg_1_4": ((0.0, 0.0363, 0.0),  (0.0,   0.0088, 0.0096)),   # thumb pulp = +Z
    "rl_dg_2_4": ((0.0, 0.0, 0.0255), (0.0096, 0.0,   0.0088)),    # index pulp = +X
    "rl_dg_3_4": ((0.0, 0.0, 0.0255), (0.0096, 0.0,   0.0088)),
    "rl_dg_4_4": ((0.0, 0.0, 0.0255), (0.0096, 0.0,   0.0088)),
    "rl_dg_5_4": ((0.0, 0.0, 0.0363), (0.0096, 0.0,   0.0088)),    # pinky tip distance smaller
}
FINGER_LABEL = {
    "rl_dg_1_4": "thumb",
    "rl_dg_2_4": "index",
    "rl_dg_3_4": "middle",
    "rl_dg_4_4": "ring",
    "rl_dg_5_4": "pinky",
}


def quat_from_euler_sxyz(rx, ry, rz):
    qxyzw = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_quat()
    return float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])


def quat_apply(q_wxyz, v):
    qw, qx, qy, qz = q_wxyz
    qv = np.array([qx, qy, qz])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def load_entry(npy_path, rank, idx):
    data = np.load(npy_path, allow_pickle=True)
    if idx is not None:
        return idx, data[idx]
    order = sorted(range(len(data)), key=lambda i: data[i]["energy"])
    return order[rank], data[order[rank]]


def main():
    npy = Path(args.npy) if args.npy else DEFAULT_NPY
    idx, entry = load_entry(npy, args.rank, args.idx)
    q = entry["qpos"]
    print(f"[inspect] npy={npy.name}  rank={args.rank if args.idx is None else 'N/A'}  "
          f"idx={idx}  E_fc={entry['E_fc']:.4f}  "
          f"E_dis={entry['E_dis']:.4f}  E_pen={entry['E_pen']:.4f}  "
          f"E_spen={entry['E_spen']:.3f}  energy={entry['energy']:.3f}")

    root_xyz = (q["WRJTx"], q["WRJTy"], q["WRJTz"])
    quat = quat_from_euler_sxyz(q["WRJRx"], q["WRJRy"], q["WRJRz"])

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.4, 0.4, 0.4], target=[0.0, 0.0, 0.0])
    sim_utils.DistantLightCfg(intensity=3500.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3500.0))
    sim_utils.DomeLightCfg(intensity=800.0, color=(0.7, 0.7, 0.9)).func(
        "/World/DomeLight", sim_utils.DomeLightCfg(intensity=800.0))

    # Ground plane below the cube. Cube center at z=0 with half-extent
    # cube_size/2, so floor at z = -cube_size/2 - small_clearance keeps
    # the cube just above floor (cube anchored, so no physics interaction).
    if args.ground_z != "disabled" and (args.ground_z is None or
                                        isinstance(args.ground_z, float)):
        gz = args.ground_z if args.ground_z is not None else (
            -args.cube_size / 2 - 0.005)
        ground_cfg = sim_utils.GroundPlaneCfg(physics_material=None)
        ground_cfg.func("/World/groundPlane", ground_cfg,
                        translation=(0.0, 0.0, gz))

    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
    cube_cfg = RigidObjectCfg(
        prim_path="/World/cube",
        spawn=sim_utils.CuboidCfg(
            size=(args.cube_size,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    cube = RigidObject(cube_cfg)

    # 6 cameras around hand + cube at fixed radius from cube center.
    cam_views = [
        ("front_+X",  [+0.20, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ("back_-X",   [-0.20, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ("side_+Y",   [0.0, +0.20, 0.0], [0.0, 0.0, 0.0]),
        ("side_-Y",   [0.0, -0.20, 0.0], [0.0, 0.0, 0.0]),
        ("top_+Z",    [0.0, 0.0, +0.25], [0.0, 0.0, 0.0]),
        ("iso",       [+0.15, +0.15, +0.15], [0.0, 0.0, 0.0]),
    ]
    for i in range(len(cam_views)):
        sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
    cam_cfg = CameraCfg(
        prim_path="/World/Cam_.*/Sensor",
        update_period=0, height=480, width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
        ),
    )
    camera = Camera(cfg=cam_cfg)

    sim.reset()
    device = hand.device

    cam_positions = torch.tensor([v[1] for v in cam_views], device=device, dtype=torch.float)
    cam_targets = torch.tensor([v[2] for v in cam_views], device=device, dtype=torch.float)
    camera.set_world_poses_from_view(cam_positions, cam_targets)

    # Spawn at synth pose.
    root_pose = torch.tensor([[*root_xyz, *quat]], device=device, dtype=torch.float)
    hand.write_root_pose_to_sim(root_pose)
    hand.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    j_target = torch.zeros_like(hand.data.default_joint_pos)
    for i, name in enumerate(hand.joint_names):
        j_target[0, i] = float(q.get(name, 0.0))
    hand.write_joint_state_to_sim(j_target, hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(j_target.clone())

    # Anchor cube and run a few step()s with anchor on so physics settles
    # the visuals (frame buffer needs fresh state). Anchor every step.
    cube_init = torch.tensor([[0, 0, 0, 1, 0, 0, 0]], device=device, dtype=torch.float)
    cube_zero_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    pose_t = torch.tensor([[root_xyz[0], root_xyz[1], root_xyz[2],
                            quat[0], quat[1], quat[2], quat[3]]],
                          device=device, dtype=torch.float)
    zero_root_v = torch.zeros((1, 6), device=device, dtype=torch.float)
    # Hard-freeze joints AND root every step — we want to inspect the
    # exact synth pose with zero physics-induced drift. Otherwise even
    # 1-2° per-joint PD drift compounds to centimetre-scale tip errors.
    zero_joint_v = torch.zeros_like(hand.data.default_joint_vel)
    for _ in range(8):
        hand.write_root_pose_to_sim(pose_t)
        hand.write_root_velocity_to_sim(zero_root_v)
        hand.write_joint_state_to_sim(j_target, zero_joint_v)
        cube.write_root_pose_to_sim(cube_init)
        cube.write_root_velocity_to_sim(cube_zero_v)
        sim.step()
        hand.update(DT)
        cube.update(DT)

    # Per-finger gap analysis
    cube_lo = np.array([-args.cube_size/2]*3)
    cube_hi = np.array([+args.cube_size/2]*3)
    cube_center = np.zeros(3)
    print()
    print(f"  {'finger':<7} {'distal pos':<28} {'tip origin (joint)':<28} "
          f"{'pulp surface':<28} {'gap_to_surf (mm)':>17}  gap_dir")
    print("  " + "-" * 130)
    finger_info = []
    for body_name, (tip_off, pulp_off) in TIP_FINGER_OFFSETS.items():
        bid = hand.body_names.index(body_name)
        bp = hand.data.body_pos_w[0, bid].cpu().numpy()
        bq = hand.data.body_quat_w[0, bid].cpu().numpy()  # (w,x,y,z)
        # tip origin in world (in distal frame)
        tip_w = bp + quat_apply(bq, np.array(tip_off))
        # pulp surface: tip frame coincides with distal frame (rj_dg_*_tip is
        # fixed at xyz=tip_off rpy=0) so quat_apply with body quat suffices.
        pulp_w = tip_w + quat_apply(bq, np.array(pulp_off))
        # Clamp pulp surface into cube AABB to get nearest surface point
        clamped = np.clip(pulp_w, cube_lo, cube_hi)
        gap_vec = clamped - pulp_w
        gap_mag = float(np.linalg.norm(gap_vec))
        gap_dir = gap_vec / (gap_mag + 1e-12)
        inside = bool(np.all(pulp_w > cube_lo) and np.all(pulp_w < cube_hi))
        flag = "(INSIDE)" if inside else ""
        finger_info.append((FINGER_LABEL[body_name], gap_mag * 1000, gap_dir, pulp_w, inside))
        print(f"  {FINGER_LABEL[body_name]:<7} "
              f"{tuple(np.round(bp, 3))!s:<28} "
              f"{tuple(np.round(tip_w, 3))!s:<28} "
              f"{tuple(np.round(pulp_w, 3))!s:<28} "
              f"{gap_mag*1000:>14.1f}    "
              f"({gap_dir[0]:+.2f},{gap_dir[1]:+.2f},{gap_dir[2]:+.2f}) {flag}")

    gaps = [g for _, g, *_ in finger_info]
    print()
    print(f"  Gap stats:  min={min(gaps):.1f}mm  max={max(gaps):.1f}mm  "
          f"mean={sum(gaps)/len(gaps):.1f}mm  spread={max(gaps)-min(gaps):.1f}mm")
    print(f"  Cube AABB: x={cube_lo[0]*1000:+.1f}..{cube_hi[0]*1000:+.1f}mm  "
          f"y={cube_lo[1]*1000:+.1f}..{cube_hi[1]*1000:+.1f}mm  "
          f"z={cube_lo[2]*1000:+.1f}..{cube_hi[2]*1000:+.1f}mm")

    # Render
    camera.update(DT)
    imgs = camera.data.output["rgb"][:, :, :, :3].cpu().numpy()
    n = len(cam_views)
    h, w = imgs.shape[1], imgs.shape[2]
    cols = 3
    rows = (n + cols - 1) // cols
    canvas = np.zeros((h * rows, w * cols, 3), dtype=np.uint8)
    for k, (label, _, _) in enumerate(cam_views):
        r, c = k // cols, k % cols
        sub = imgs[k].copy()
        # Label overlay
        img = Image.fromarray(sub)
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), label, fill="white")
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = np.asarray(img)
    out_path = f"{args.out_prefix}.png"
    Image.fromarray(canvas).save(out_path)
    print(f"\n  saved {out_path}")

    if args.gui:
        import time as _time
        if args.gui_seconds > 0:
            print(f"\n[gui] auto-exit after {args.gui_seconds:.1f}s")
        else:
            print("\n[gui] sim runs continuously; kill PID to exit")
        t_start = _time.time()
        while simulation_app.is_running():
            hand.write_root_pose_to_sim(pose_t)
            hand.write_root_velocity_to_sim(zero_root_v)
            hand.write_joint_state_to_sim(j_target, zero_joint_v)
            cube.write_root_pose_to_sim(cube_init)
            cube.write_root_velocity_to_sim(cube_zero_v)
            sim.step()
            hand.update(DT)
            cube.update(DT)
            if args.gui_seconds > 0 and (_time.time() - t_start) > args.gui_seconds:
                print("[gui] auto-exit timer elapsed")
                break

    simulation_app.close()


if __name__ == "__main__":
    main()
