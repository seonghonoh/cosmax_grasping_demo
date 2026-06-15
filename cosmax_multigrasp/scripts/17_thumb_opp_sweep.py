"""Thumb opposition sweep — vary rj_dg_1_2 incrementally to measure pair
angle (thumb vs fingers approach) and detect self-collision onset.

Other fingers stay open (joint = 0). Only thumb opposition (rj_dg_1_2)
ramps through [-1.1, -1.4, -1.7, -2.0, -2.3, -2.5].
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--screenshot", default=None)
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.gui:
    args.headless = True
if args.screenshot:
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG
if args.screenshot:
    import numpy as np
    from PIL import Image, ImageDraw
    from isaaclab.sensors import Camera, CameraCfg


CUBE_SIZE = (0.05, 0.05, 0.05)
CUBE_POS = (0.0, 0.0, 0.025)
CUBE_TOP_Z = 0.05
CUBE_HALF = 0.025

# Approach mount pose from Phase 1b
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

SWEEP_VALUES = [-1.1, -1.4, -1.7, -2.0, -2.3, -2.5]


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.3, 0.3, 0.25], target=[0.0, 0.0, 0.07])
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

    camera = None
    if args.screenshot:
        for i in range(4):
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
    open_q = torch.zeros_like(hand.data.default_joint_pos)
    THUMB_OPP_IDX = hand.joint_names.index("rj_dg_1_2")
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]
    TIP_OFFSETS_T = torch.tensor(TIP_OFFSETS_LOCAL, device=device, dtype=torch.float)

    root_quat = hand.data.root_quat_w.clone()
    pose = torch.cat(
        [torch.tensor([APPROACH_MOUNT], device=device, dtype=torch.float),
         root_quat], dim=-1)
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    # Spawn at approach
    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(open_q.clone())

    def actual_tips_world():
        body_pos = hand.data.body_pos_w[0, TIP_IDX]
        body_quat = hand.data.body_quat_w[0, TIP_IDX]
        qw = body_quat[:, 0:1]
        qxyz = body_quat[:, 1:]
        t = 2.0 * torch.cross(qxyz, TIP_OFFSETS_T, dim=1)
        rotated = TIP_OFFSETS_T + qw * t + torch.cross(qxyz, t, dim=1)
        return body_pos + rotated

    def hold_step(target_q, n):
        for _ in range(n):
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(target_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)

    # Settle at open pose first
    hold_step(open_q, int(0.5 / DT))

    print()
    print("=" * 90)
    print("Thumb opposition sweep (other fingers open)")
    print("=" * 90)
    print(f"  {'rj_dg_1_2':>10} {'mount_err':>10} {'cube_drift':>11}  "
          f"{'thumb_tip xy':<22} {'thumb_ang':>10} {'fingers_ang':>12} "
          f"{'pair_ang':>10}  notes")
    print("  " + "-" * 100)

    prev_val = 0.0
    sweep_results = []
    for val in SWEEP_VALUES:
        # Ramp rj_dg_1_2 from prev_val to val over 0.4s
        n_ramp = int(0.4 / DT)
        for k in range(n_ramp):
            t = (k + 1) / n_ramp
            q = open_q.clone()
            q[0, THUMB_OPP_IDX] = prev_val + (val - prev_val) * t
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)
        # Settle 0.2s at this value
        target_q = open_q.clone()
        target_q[0, THUMB_OPP_IDX] = val
        hold_step(target_q, int(0.2 / DT))

        # Measure
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp = cube.data.root_pos_w[0].cpu().tolist()
        tips = actual_tips_world().cpu().numpy()
        thumb_t = tips[0]
        index_t = tips[1]
        middle_t = tips[2]
        # Approach: cube_center - tip in XY
        thumb_approach = (cp[0] - thumb_t[0], cp[1] - thumb_t[1])
        index_approach = (cp[0] - index_t[0], cp[1] - index_t[1])
        middle_approach = (cp[0] - middle_t[0], cp[1] - middle_t[1])
        fingers_approach = ((index_approach[0] + middle_approach[0]) / 2,
                            (index_approach[1] + middle_approach[1]) / 2)
        a_thumb = math.degrees(math.atan2(thumb_approach[1], thumb_approach[0]))
        a_fingers = math.degrees(math.atan2(fingers_approach[1], fingers_approach[0]))
        cross = thumb_approach[0] * fingers_approach[1] - thumb_approach[1] * fingers_approach[0]
        dot = thumb_approach[0] * fingers_approach[0] + thumb_approach[1] * fingers_approach[1]
        pair = math.degrees(math.atan2(cross, dot))
        mount_err = sum((rp[i] - APPROACH_MOUNT[i]) ** 2 for i in range(3)) ** 0.5
        cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        # Self-collision flag: mount_err > 5mm or cube_drift > 5mm
        notes = []
        if mount_err > 0.005:
            notes.append("MOUNT_DRIFT")
        if cube_drift > 0.005:
            notes.append("CUBE_PUSH")
        # Also: thumb tip distance to palm body — heuristic self-collision
        palm_world = (rp[0] + 0.0738, rp[1], rp[2])  # palm origin offset
        d_thumb_palm = math.sqrt(sum((thumb_t[i] - palm_world[i])**2 for i in range(3)))
        if d_thumb_palm < 0.04:  # thumb < 4cm from palm origin: likely close
            notes.append(f"d_thumb_palm={d_thumb_palm:.3f}")
        note_str = ",".join(notes) if notes else "-"
        print(f"  {val:>+10.2f} {mount_err:>10.5f} {cube_drift:>11.5f}  "
              f"({thumb_t[0]:+.3f},{thumb_t[1]:+.3f},{thumb_t[2]:+.3f})  "
              f"{a_thumb:>+9.1f}° {a_fingers:>+11.1f}° "
              f"{pair:>+9.1f}°  {note_str}")
        sweep_results.append({
            "val": val, "thumb_tip": thumb_t.tolist(),
            "thumb_ang": a_thumb, "fingers_ang": a_fingers, "pair_ang": pair,
            "mount_err": mount_err, "cube_drift": cube_drift,
            "d_thumb_palm": d_thumb_palm, "notes": note_str,
        })
        prev_val = val

    print()
    print("Best opposition (max |pair_ang| without flags):")
    best = max(
        (r for r in sweep_results if r["notes"] == "-"),
        key=lambda r: abs(r["pair_ang"]),
        default=None,
    )
    if best:
        print(f"  rj_dg_1_2 = {best['val']:+.2f}  pair_ang={best['pair_ang']:+.1f}°  "
              f"mount_err={best['mount_err']:.5f}  cube_drift={best['cube_drift']:.5f}")
    else:
        print("  (none — all sweep values triggered a warning flag)")

    # Screenshot at final pose
    if args.screenshot and camera is not None:
        target_xyz = np.array([CUBE_POS[0], CUBE_POS[1], 0.07])
        r = 0.30
        positions = torch.tensor([
            [target_xyz[0],         target_xyz[1] - r, target_xyz[2]],
            [target_xyz[0] + r,     target_xyz[1],     target_xyz[2]],
            [target_xyz[0],         target_xyz[1],     target_xyz[2] + r],
            [target_xyz[0] + r*0.7, target_xyz[1] - r*0.7, target_xyz[2] + r*0.5],
        ], dtype=torch.float, device=device)
        targets = torch.tensor([target_xyz.tolist()] * 4,
                               dtype=torch.float, device=device)
        camera.set_world_poses_from_view(positions, targets)
        # Render warmup
        final_q = open_q.clone()
        final_q[0, THUMB_OPP_IDX] = SWEEP_VALUES[-1]
        for _ in range(60):
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(final_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)
            camera.update(dt=DT)
        rgb = camera.data.output["rgb"].cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        h, w = 480, 640
        comp = np.zeros((2*h, 2*w, 3), dtype=np.uint8)
        comp[0:h, 0:w] = rgb[0]; comp[0:h, w:2*w] = rgb[1]
        comp[h:2*h, 0:w] = rgb[2]; comp[h:2*h, w:2*w] = rgb[3]
        img = Image.fromarray(comp)
        draw = ImageDraw.Draw(img)
        for txt, p in zip(["front", "side", "top", "iso"],
                          [(10,10),(w+10,10),(10,h+10),(w+10,h+10)]):
            draw.text(p, txt, fill=(255,255,255))
        # Label thumb opp value
        draw.text((10, 2*h - 30),
                  f"final rj_dg_1_2 = {SWEEP_VALUES[-1]:+.2f}",
                  fill=(255, 255, 0))
        out = Path(args.screenshot)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"\nScreenshot saved -> {out}")

    if args.gui:
        print("\nGUI open — close window to exit.")
        final_q = open_q.clone()
        final_q[0, THUMB_OPP_IDX] = SWEEP_VALUES[-1]
        while simulation_app.is_running():
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(final_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)
    simulation_app.close()


if __name__ == "__main__":
    main()
