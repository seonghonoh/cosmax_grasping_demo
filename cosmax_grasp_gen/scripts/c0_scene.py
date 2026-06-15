"""c0_scene.py — staged-flow Stage 1: clean table + cube scene + fixed camera.

This is the foundation reused by every later stage (c1 floating lift, c2
multi-object, c3 Panda+arm, c4 full auto). The table, cube placement,
ground/material, and camera view are FIXED here so visual comparisons
across stages remain meaningful.

Layout (Z-up):
    ground z = 0               (visible plane, sanity floor)
    table center z = 0.025     (cuboid 0.6 × 0.6 × 0.05, kinematic / static collider)
    table top z = 0.05         (cube rests here)
    cube center z = 0.08       (cube_6cm sitting on table top)

Camera (iso, slightly above, user-approved Stage 1 spec):
    eye    = [0.35, 0.35, 0.25]
    target = [0,    0,    0.05]

Usage:
    # Headless — save PNG for verification:
    python scripts/c0_scene.py --out outputs/c0_scene/scene_setup.png

    # GUI — visual check (close window or Ctrl-C to stop):
    python scripts/c0_scene.py --gui --gui_seconds 15
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--gui", action="store_true", help="run interactive GUI (no PNG by default)")
ap.add_argument("--gui_seconds", type=float, default=15.0,
                help="how long to keep GUI open before quitting (s)")
ap.add_argument("--out", type=str, default="outputs/c0_scene/scene_setup.png",
                help="headless PNG output path (relative to project root)")
ap.add_argument("--cube_size", type=float, default=0.06)
ap.add_argument("--table_xy", type=float, default=0.6, help="table x = y edge length (m)")
ap.add_argument("--table_thickness", type=float, default=0.05)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()

# GUI mode → window; headless → camera sensor
if args.gui:
    args.headless = False
else:
    args.headless = True
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402


# ---- Scene constants (canonical Stage-1 values; later stages MUST reuse) ----
DT = 1.0 / 120.0
TABLE_THICKNESS = float(args.table_thickness)
TABLE_TOP_Z = TABLE_THICKNESS          # ground at 0 → top at thickness
CUBE_SIZE = float(args.cube_size)
CUBE_CENTER_Z = TABLE_TOP_Z + CUBE_SIZE / 2

CAM_EYE = (0.55, 0.55, 0.40)
CAM_TARGET = (0.0, 0.0, 0.05)


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=list(CAM_EYE), target=list(CAM_TARGET))

    # Lights
    sim_utils.DistantLightCfg(intensity=3500.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3500.0))
    sim_utils.DomeLightCfg(intensity=800.0, color=(0.85, 0.85, 0.9)).func(
        "/World/Dome", sim_utils.DomeLightCfg(intensity=800.0))

    # High-friction material (matches verified b0_lift / Stage-1 settings)
    HI_FRIC = sim_utils.RigidBodyMaterialCfg(
        static_friction=2.0, dynamic_friction=2.0, restitution=0.0
    )

    # Ground plane at z = 0 (visible sanity floor)
    gp_cfg = sim_utils.GroundPlaneCfg(physics_material=HI_FRIC)
    gp_cfg.func("/World/groundPlane", gp_cfg, translation=(0.0, 0.0, 0.0))

    # Visible cuboid table — kinematic rigid body (will not fall, has collision)
    table_cfg = RigidObjectCfg(
        prim_path="/World/table",
        spawn=sim_utils.CuboidCfg(
            size=(args.table_xy, args.table_xy, TABLE_THICKNESS),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=HI_FRIC,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.65, 0.50, 0.35)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_THICKNESS / 2)),
    )
    table = RigidObject(table_cfg)

    # Cube resting on the table top
    cube_cfg = RigidObjectCfg(
        prim_path="/World/cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=HI_FRIC,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.20, 0.75, 0.30)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, CUBE_CENTER_Z)),
    )
    cube = RigidObject(cube_cfg)

    # Headless camera (for PNG output)
    camera = None
    if not args.gui:
        sim_utils.create_prim("/World/Cam_iso", "Xform")
        cam_cfg = CameraCfg(
            prim_path="/World/Cam_iso/Sensor",
            update_period=0, height=720, width=1080, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
            ),
        )
        camera = Camera(cfg=cam_cfg)

    sim.reset()
    device = table.device

    if camera is not None:
        target_t = torch.tensor([list(CAM_TARGET)], device=device, dtype=torch.float)
        eye_t = torch.tensor([list(CAM_EYE)], device=device, dtype=torch.float)
        camera.set_world_poses_from_view(eye_t, target_t)

    print(f"[scene] table top z = {TABLE_TOP_Z:.4f}  cube center z = {CUBE_CENTER_Z:.4f}")
    print(f"[scene] camera eye={CAM_EYE}  target={CAM_TARGET}")

    # Settle for a short while (let cube fall the tiny gap & rest)
    settle_steps = 60
    for _ in range(settle_steps):
        sim.step()
        table.update(DT)
        cube.update(DT)

    cube_z = float(cube.data.root_pos_w[0, 2].item())
    drift = cube_z - CUBE_CENTER_Z
    print(f"[settle] cube center z after {settle_steps} steps: {cube_z:.4f}  "
          f"(Δ from spawn: {drift * 1000:+.2f}mm)")

    if args.gui:
        # Interactive — hold scene for user inspection
        max_steps = int(args.gui_seconds / DT)
        print(f"[gui] holding scene for {args.gui_seconds:.1f}s ({max_steps} steps); "
              f"close window or wait to exit")
        for i in range(max_steps):
            if not simulation_app.is_running():
                break
            sim.step()
            if (i + 1) % 120 == 0:
                print(f"  t = {(i + 1) * DT:.1f}s")
    else:
        # Headless — capture PNG
        camera.update(DT)
        img = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
        out_path = PROJECT_ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)

        title_h = 50
        h, w = img.shape[:2]
        final = np.full((h + title_h, w, 3), 255, dtype=np.uint8)
        final[title_h:] = img
        title_img = Image.fromarray(final)
        draw = ImageDraw.Draw(title_img)
        title = (f"c0_scene  table {args.table_xy}x{args.table_xy}x{TABLE_THICKNESS}m  "
                 f"cube {CUBE_SIZE}m  "
                 f"cam eye={CAM_EYE} target={CAM_TARGET}")
        draw.text((20, 14), title, fill="black")
        Image.fromarray(np.asarray(title_img)).save(out_path)
        print(f"[saved] {out_path}", flush=True)

    simulation_app.close()
    # IsaacLab replicator pipeline can hang after close() in headless camera
    # mode; force exit so the script terminates cleanly.
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
