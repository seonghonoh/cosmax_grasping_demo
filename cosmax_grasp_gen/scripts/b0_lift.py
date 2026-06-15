"""B0 grasp+lift pipeline: spawn at synth rank-K pose, apply Stage 1
balanced effort, lift mount upward, record cube-follows-hand trajectory.

Re-uses cosmax_multigrasp Stage 1 effort baseline (thumb_flex +0.6,
thumb_opp 0.5 inward, fingers +0.3) verified to grip a 5 cm cube with
5-finger cage. Here we test whether the same baseline works for a
synth-derived pinch (rank 0) or 4-finger grasp (rank 1).

Phases:
  settle        — position PD on rank-K qpos, cube anchored, no effort
  effort warm   — effort linearly ramps 0 → full, cube still anchored
  release       — cube anchor off, gravity now lifts/drops cube alone
  hold          — same effort, cube free; verify it stays in hand
  lift          — mount mount linearly rises by --lift_dz over --lift_sec

Outputs:
  outputs/b0_lift/trajectory.png  cube/mount z vs time
  outputs/b0_lift/scene_{start,grip,lift_top}.png  4-view RGB composites
  outputs/b0_lift/run.log
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--rank", type=int, default=0,
                help="0=best by total energy, ranks by synth output sort")
ap.add_argument("--idx", type=int, default=None,
                help="load entry by raw npy index instead of rank")
ap.add_argument("--npy", type=str, default=None,
                help="path to result .npy (default: b0_dg5fm_cube cube.npy)")
ap.add_argument("--tag", type=str, default="rank0",
                help="output filename tag (e.g. v2_idx110)")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--approach_dz", type=float, default=0.10,
                help="Phase 0 spawn altitude above synth WRJT z (m)")
ap.add_argument("--n_traj_sec", type=float, default=2.0,
                help="Phase 1 combined trajectory: mount + joints linearly "
                     "interpolated from (spawn_xyz, open) to (synth_xyz, synth_qpos)")
ap.add_argument("--n_settle_sec", type=float, default=0.3,
                help="Phase 3 settle hold (s) at synth pose, cube anchored")
ap.add_argument("--n_warmup_sec", type=float, default=0.6,
                help="Phase 4 effort ramp 0->full (s), cube anchored")
ap.add_argument("--n_hold_sec", type=float, default=1.0,
                help="Phase 5 hold after cube anchor release (s)")
ap.add_argument("--n_lift_sec", type=float, default=2.0,
                help="Phase 6 mount lift duration (s)")
ap.add_argument("--lift_dz", type=float, default=0.20)
ap.add_argument("--cube_size", type=float, default=0.042,
                help="match synth cube extent (default 4.2cm = SeqMultiGrasp cube)")
ap.add_argument("--object_usd", type=str, default=None,
                help="if set, spawn this USD as the object instead of a cube. "
                     "Use for non-cube synth entries (e.g. bunny). "
                     "Object's mesh-frame origin is placed at world origin.")
ap.add_argument("--object_z_lower", type=float, default=None,
                help="object's min-z in its own mesh frame. Used to set "
                     "ground_z so the object sits on the table from t=0 in "
                     "--table mode. If None, falls back to -cube_size/2.")
ap.add_argument("--table", action="store_true",
                help="Table scene: cube sits on ground from start (no anchor). "
                     "Removes the anchor-OFF impact spike that caused visible "
                     "shake in earlier floating-cube runs.")
ap.add_argument("--visible_table", action="store_true",
                help="Stage 2+ scene: spawn a visible cuboid table (kinematic) "
                     "directly under the cube, with the ground plane sitting "
                     "below it. Cube physics unchanged — table top = cube "
                     "bottom (obj_min_z). For c1_lift+ runs that match c0_scene.")
ap.add_argument("--visible_table_xy", type=float, default=0.6)
ap.add_argument("--visible_table_thickness", type=float, default=0.05)
ap.add_argument("--iso_view", action="store_true",
                help="Override GUI viewport camera to the c0_scene iso framing "
                     "(eye≈[0.55,0.55, obj_min_z+0.35], target=[0,0,obj_min_z]). "
                     "Reused across Stage 2+ for stable visual comparison.")
ap.add_argument("--out_dir", type=str, default=None,
                help="Output directory relative to project root. "
                     "Default: outputs/b0_lift/. Stage 2+ overrides "
                     "(e.g. outputs/c1_lift/).")
ap.add_argument("--friction", type=float, default=2.0,
                help="static/dynamic friction applied to cube + ground + "
                     "visible_table (HI_FRIC material). Default 2.0 (verified). "
                     "Note: hand uses PhysX default ~0.5; with default "
                     "combine_mode='average', effective μ at finger↔cube "
                     "contact ≈ (friction + 0.5) / 2.")
ap.add_argument("--record_mp4", action="store_true",
                help="Stream the iso camera output to {tag}_record.mp4 every "
                     "1/record_fps seconds of sim time. Cleaner than ffmpeg "
                     "x11grab — only the rendered scene, deterministic timing "
                     "covering spawn → lift end. Works in headless and GUI.")
ap.add_argument("--record_fps", type=int, default=30)
ap.add_argument("--cube_z_offset", type=float, default=0.0,
                help="Shift the cube spawn AND hand WRJT up by this much "
                     "(m). Use to FLOAT the cube above the visible_table, "
                     "matching synth that used levitate=true (fingers reach "
                     "below cube_bottom). Visible_table position unchanged; "
                     "cube sits on fingers, not on table.")
ap.add_argument("--grip_effort_thumb_flex", type=float, default=0.6)
ap.add_argument("--grip_effort_thumb_opp",  type=float, default=0.5)
ap.add_argument("--grip_effort_fingers",    type=float, default=0.3)
ap.add_argument("--tighten_initial_scale", type=float, default=1.0,
                help="Option H: effort scale at the END of Phase 3 warmup. "
                     "Then during Phase 4 hold, effort ramps from this value "
                     "to 1.0 (full) via smootherstep — 'tighten' phase. "
                     "Default 1.0 = old behavior (no tightening). "
                     "Use ~0.3 to start light (avoid cube toss) then load up "
                     "the grip before lift.")
ap.add_argument("--contact_threshold_mm",   type=float, default=15.0,
                help="finger pulp-to-cube-surface gap below this counts as "
                     "'contacting'; effort applied only to contacting fingers")
ap.add_argument("--damping", type=float, default=None,
                help="override actuator damping (kd). env default = 0.5")
ap.add_argument("--joint_clamp", action="store_true",
                help="after each sim.step, clamp joint_pos to URDF limits "
                     "(writes joint_state back). soft mechanical-limit emulation.")
ap.add_argument("--use_held_q", action="store_true",
                help="At start of Phase 3 warmup, snapshot the actual joint_pos "
                     "and use it as the position PD target for Phases 3-5 "
                     "(Stage 1 'held_q' pattern). Removes PD vs effort conflict.")
ap.add_argument("--pure_effort_contact", action="store_true",
                help="B2 (2026-05-29): for joints with non-zero effort_ff "
                     "(thumb/index/middle/etc. _2/_3/_4 in active fingers), "
                     "refresh PD target = actual joint_pos every step in "
                     "Phases 3-5. Net effect: PD ≈ 0 on contact joints "
                     "(effort-only control), held_q PD remains on non-contact "
                     "joints for posture. Requires --use_held_q.")
ap.add_argument("--contact_pd_kp", type=float, default=None,
                help="B1 (2026-05-29): lower the PhysX stiffness Kp for "
                     "contact joints (those receiving non-zero effort_ff) to "
                     "this value, while non-contact joints keep their default "
                     "(env config Kp=20). Recommended: 2.0. Effort_ff drives "
                     "squeeze; the weak PD provides minimal posture restoration "
                     "without saturating when contact reaction forces drift "
                     "joints from held_q. Set ONCE at end of Phase 2 settle "
                     "and persists through Phases 3-5.")
ap.add_argument("--a2_signs", action="store_true",
                help="A2 (2026-05-29): replace the synth_q-sign effort "
                     "heuristic with a contact-normal squeeze direction. "
                     "For each contact joint, compute world v_+q = axis × "
                     "(contact - joint_pos) at the spawn pose and choose the "
                     "sign that aligns with (object_center - contact). Robust "
                     "to near-zero synth_q (noise-dominated sign) and to "
                     "frame rotations (e.g. thumb after −104° opposition). "
                     "Without this flag, the legacy synth_q heuristic is used.")
ap.add_argument("--curl_signs", action="store_true",
                help="C (2026-05-29): use URDF-derived curl-in signs as the "
                     "squeeze direction. Skips both synth_q-sign and A2 "
                     "contact-normal heuristics. For DG-5F-M each contact "
                     "joint's curl direction is a CONSTANT determined by the "
                     "URDF joint axis + limit: one-sided limits force the "
                     "allowed sign; symmetric limits fall back to the "
                     "convention +q = curl-in (consistent with the asymmetric "
                     "MCP joints). The only non-curl effort joint is thumb "
                     "1_2 opposition (limit [-π,0] → -q). Object-/contact-"
                     "independent — regression-safe vs all SETTINGS-validated "
                     "grasps (cube idx64, etc.).")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if not args.gui:
    args.headless = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as ScipyRot  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402

from envs.dg5fm import DG5F_RIGHT_CFG  # noqa: E402


DT = 1.0 / 120.0
OUT_DIR = PROJECT_ROOT / (args.out_dir if args.out_dir else "outputs/b0_lift")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_NPY = (PROJECT_ROOT
               / "third_party/SeqMultiGrasp/data/experiments/b0_dg5fm_cube/results/cube.npy")
DG5FM_JOINT_NAMES = [f"rj_dg_{f}_{j}" for f in (1, 2, 3, 4, 5) for j in (1, 2, 3, 4)]


def load_entry(rank: int, idx: int | None, npy_path: str | None):
    path = Path(npy_path) if npy_path else DEFAULT_NPY
    data = np.load(path, allow_pickle=True)
    if idx is not None:
        return idx, data[idx]
    order = sorted(range(len(data)), key=lambda i: data[i]["energy"])
    return order[rank], data[order[rank]]


def quat_from_euler_sxyz(rx, ry, rz):
    """Return (w, x, y, z) from sxyz Euler angles.

    transforms3d's 'sxyz' = STATIC (extrinsic) XYZ rotations = scipy
    LOWERCASE 'xyz'. The uppercase 'XYZ' in scipy is intrinsic and
    produces a different matrix; using it caused the rank-0 lift run
    to spawn the hand far from the cube."""
    qxyzw = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_quat()
    return float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])


def main():
    idx, entry = load_entry(args.rank, args.idx, args.npy)
    q = entry["qpos"]
    print(f"[b0_lift] rank={args.rank}  idx={idx}  energy={entry['energy']:.3f}  "
          f"E_fc={entry['E_fc']:.4f}  E_dis={entry['E_dis']:.4f}")
    # Synth root: WRJT* + WRJR* (sxyz euler). Apply --cube_z_offset to keep
    # the synth's relative hand↔cube geometry intact while floating both
    # above the table.
    root_xyz = (q["WRJTx"], q["WRJTy"], q["WRJTz"] + args.cube_z_offset)
    quat = quat_from_euler_sxyz(q["WRJRx"], q["WRJRy"], q["WRJRz"])
    if args.cube_z_offset != 0.0:
        print(f"[cube_z_offset] cube and hand shifted up by "
              f"{args.cube_z_offset*1000:.1f}mm (floats cube above table)")
    print(f"[b0_lift] root xyz = {tuple(round(v,4) for v in root_xyz)}")
    print(f"[b0_lift] root quat (w,x,y,z) = {tuple(round(v,4) for v in quat)}")

    sim = SimulationContext(SimulationCfg(dt=DT))
    # Camera close to cube, slightly elevated, looking down ~30° so the
    # cube + finger contacts are both clearly visible. As the mount lifts
    # the cube rises through the frame center.
    if args.iso_view:
        # c0_scene iso framing translated to b0's coord frame (cube center
        # at z=0). c0 used target=(0,0,0.05) = table top (cube bottom)
        # with eye 0.35m above. Map to b0: target = obj_min_z (cube bottom).
        _iso_t_z = (args.object_z_lower if args.object_z_lower is not None
                    else -args.cube_size / 2)
        sim.set_camera_view(eye=[0.55, 0.55, _iso_t_z + 0.35],
                            target=[0.0, 0.0, _iso_t_z])
    else:
        sim.set_camera_view(eye=[0.18, 0.18, 0.12], target=[0.0, 0.0, 0.03])
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))
    # Ground plane below the cube. In --table mode, place ground at the
    # cube's bottom face (z=-cube_size/2) so when the anchor releases in
    # Phase 4, the cube has 0mm of drop → no impact spike. In floating
    # mode, ground sits 5mm below (cube falls 5mm → bounce that visibly
    # shook earlier lifts).
    # Either way, cube STAYS anchored during traj/settle/warmup so the
    # synth-generated grip pose forms around a fixed cube; only the
    # anchor-release behavior changes.
    obj_min_z = (args.object_z_lower if args.object_z_lower is not None
                 else -args.cube_size / 2)
    if args.visible_table:
        # Visible table cuboid will sit on the ground plane; its top touches
        # cube bottom (obj_min_z). Drop the ground by the table thickness so
        # the cuboid has room below it. Cube physics unchanged.
        ground_z = obj_min_z - args.visible_table_thickness
    elif args.table:
        ground_z = obj_min_z  # object bottom touches ground
    else:
        ground_z = obj_min_z - 0.005
    # Friction material for cube/ground/visible_table (NOT hand — hand uses
    # PhysX default μ~0.5). PhysX default combine_mode='average', so
    # effective μ at finger↔cube contact ≈ (args.friction + 0.5) / 2.
    # Verified baseline was --friction 2.0 → effective μ ≈ 1.25.
    HI_FRIC = sim_utils.RigidBodyMaterialCfg(
        static_friction=args.friction, dynamic_friction=args.friction,
        restitution=0.0,
    )
    print(f"[friction] HI_FRIC set μ={args.friction:.2f}  "
          f"(effective μ at finger↔cube ≈ {(args.friction + 0.5) / 2:.2f} "
          f"with PhysX 'average' combine mode + hand default 0.5)")
    gp_cfg = sim_utils.GroundPlaneCfg(physics_material=HI_FRIC)
    gp_cfg.func("/World/groundPlane", gp_cfg, translation=(0.0, 0.0, ground_z))
    print(f"[scene] ground_z={ground_z:.4f}m  "
          f"({'TABLE: cube rests on ground, 0mm drop on anchor release' if args.table else 'floating: 5mm drop on anchor release'})")

    visible_table = None
    if args.visible_table:
        table_center_z = ground_z + args.visible_table_thickness / 2
        table_cfg = RigidObjectCfg(
            prim_path="/World/visible_table",
            spawn=sim_utils.CuboidCfg(
                size=(args.visible_table_xy, args.visible_table_xy,
                      args.visible_table_thickness),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=HI_FRIC,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.65, 0.50, 0.35)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, table_center_z)),
        )
        visible_table = RigidObject(table_cfg)
        print(f"[scene] visible_table top={obj_min_z:.4f}m  center={table_center_z:.4f}m  "
              f"xy={args.visible_table_xy}m  thickness={args.visible_table_thickness}m")

    # No ground (Stage 1 floating convention). Cube anchored initially.
    # Override env's pre-grasp-curl joint_pos by *direct dict assignment*
    # (configclass.replace() on a nested config may share the same dict
    # reference, so the override via replace() can silently fail). Replace
    # the init_state field with a fresh InitialStateCfg whose joint_pos is
    # the empty dict — IsaacLab then treats every joint as default 0.
    from isaaclab.assets import ArticulationCfg as _ArtCfg
    hand_cfg = DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right")
    print(f"[diag] BEFORE override: init_state.joint_pos = "
          f"{dict(hand_cfg.init_state.joint_pos) if hand_cfg.init_state.joint_pos else '{}'}")
    hand_cfg.init_state = _ArtCfg.InitialStateCfg(
        pos=hand_cfg.init_state.pos,
        rot=hand_cfg.init_state.rot,
        joint_pos={},
        joint_vel={},
    )
    # Optional damping override (sweep without editing env file)
    if args.damping is not None:
        for grp_name, grp_cfg in hand_cfg.actuators.items():
            grp_cfg.damping = float(args.damping)
        print(f"[override] actuator damping = {args.damping}")
    print(f"[diag] AFTER override: init_state.joint_pos = "
          f"{dict(hand_cfg.init_state.joint_pos) if hand_cfg.init_state.joint_pos else '{}'}")
    hand = Articulation(hand_cfg)
    if args.object_usd:
        # Spawn an arbitrary USD as the manipulation target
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
        print(f"[scene] object USD: {args.object_usd}")
    else:
        cube_cfg = RigidObjectCfg(
            prim_path="/World/cube",
            spawn=sim_utils.CuboidCfg(
                size=(args.cube_size,) * 3,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=HI_FRIC,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        )
    cube = RigidObject(cube_cfg)

    # 4 cameras for 4-view composite. Positioned around scene.
    for i in range(4):
        sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
    # Regex restricted to digit-suffix prims so a separately spawned
    # /World/Cam_record/Sensor does NOT get picked up here (the broader
    # `/World/Cam_.*/Sensor` matched it and caused 'expected 5 got 4'
    # in set_world_poses_from_view).
    cam_cfg = CameraCfg(
        prim_path="/World/Cam_[0-9]+/Sensor",
        update_period=0, height=480, width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
        ),
    )
    camera = Camera(cfg=cam_cfg)

    # Separate single-view recording camera at the c0_scene iso position.
    # Kept distinct from the 4-cam composite (which has its own close-zoom
    # framing). When --record_mp4 is set, its rgb is streamed to mp4.
    record_camera = None
    if args.record_mp4:
        sim_utils.create_prim("/World/Cam_record", "Xform")
        rec_cam_cfg = CameraCfg(
            prim_path="/World/Cam_record/Sensor",
            update_period=0, height=720, width=1080, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
            ),
        )
        record_camera = Camera(cfg=rec_cam_cfg)

    sim.reset()

    device = hand.device
    # Camera positions: front, side, top, iso. Each looking at the cube vicinity.
    # Cameras follow scene center, NOT the hand (so frame is stable while
    # the hand lifts). Center at (0.05, 0.0, 0.05).
    target = torch.tensor([[0.05, 0.0, 0.05]], device=device).expand(4, 3)
    cam_positions = torch.tensor([
        [+0.35, 0.0, 0.05],   # front +X
        [0.05, +0.35, 0.05],  # side +Y
        [0.05, 0.0, +0.40],   # top  +Z
        [+0.30, +0.30, +0.30],  # iso
    ], device=device)
    camera.set_world_poses_from_view(cam_positions, target)

    # Recording camera + mp4 writer setup.
    record_writer = None
    record_every = 1
    record_step_count = [0]
    if record_camera is not None:
        _iso_t_z = (args.object_z_lower if args.object_z_lower is not None
                    else -args.cube_size / 2)
        record_camera.set_world_poses_from_view(
            torch.tensor([[0.55, 0.55, _iso_t_z + 0.35]], device=device, dtype=torch.float),
            torch.tensor([[0.0, 0.0, _iso_t_z]], device=device, dtype=torch.float),
        )
        import imageio
        record_path = OUT_DIR / f"{args.tag}_record.mp4"
        record_writer = imageio.get_writer(
            str(record_path), fps=args.record_fps,
            codec="libx264", pixelformat="yuv420p", quality=8,
        )
        record_every = max(1, int(round((1.0 / DT) / args.record_fps)))
        print(f"[record] streaming to {record_path}  "
              f"fps={args.record_fps}  every {record_every} sim steps", flush=True)

    # Joint targets:
    #   j_target  = synth qpos (final grasp pose)
    #   j_open    = all zeros (open hand at spawn / approach descent)
    j_target = torch.zeros_like(hand.data.default_joint_pos)
    for i, name in enumerate(hand.joint_names):
        j_target[0, i] = float(q.get(name, 0.0))
    j_open = torch.zeros_like(j_target)

    # Mount-Z trajectory:
    #   spawn_z   = synth WRJT_z + approach_dz  (Phase 0 / start of descent)
    #   target_z  = synth WRJT_z                (final pre-grasp z)
    spawn_xyz = (root_xyz[0], root_xyz[1], root_xyz[2] + args.approach_dz)

    # Set hand to spawn root pose + OPEN joints (Phase 0).
    # CRITICAL ORDER: write everything to sim BEFORE the first sim.step()
    # so the GUI's first render shows the open pose, not the env default.
    spawn_pose = torch.tensor([[spawn_xyz[0], spawn_xyz[1], spawn_xyz[2],
                                quat[0], quat[1], quat[2], quat[3]]],
                              device=device, dtype=torch.float)
    hand.write_root_pose_to_sim(spawn_pose)
    hand.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    hand.write_joint_state_to_sim(j_open.clone(), hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(j_open.clone())
    hand.set_joint_effort_target(torch.zeros_like(j_open))
    hand.write_data_to_sim()
    cube.write_root_pose_to_sim(torch.tensor([[0, 0, args.cube_z_offset, 1, 0, 0, 0]],
                                             device=device, dtype=torch.float))
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    cube.write_data_to_sim()

    # Debug: report joint name → assigned value mapping, and pre-settle
    # fingertip world positions. Compare with the matplotlib FK predicted
    # positions from visualize_synth_result.py to verify spawn-time consistency.
    print("\n[debug] hand.joint_names → assigned target:")
    for i, name in enumerate(hand.joint_names):
        print(f"  {i:2d}  {name:<14}  target={float(j_target[0, i]):+.4f}  "
              f"qpos_dict={q.get(name, 'MISSING'):+.4f}"
              if name in q else
              f"  {i:2d}  {name:<14}  target={float(j_target[0, i]):+.4f}  qpos_dict=MISSING")
    sim.step(); hand.update(DT); cube.update(DT)
    tip_bodies = ["rl_dg_1_tip", "rl_dg_2_tip", "rl_dg_3_tip", "rl_dg_4_tip", "rl_dg_5_tip"]
    body_ids = [hand.body_names.index(b) if b in hand.body_names else None for b in tip_bodies]
    print("\n[debug] body_names:", hand.body_names)
    print("\n[debug] post-spawn distal-link world positions (rl_dg_*_4):")
    distal_bodies = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    # tip offsets relative to distal LINK origin (from URDF rj_dg_*_tip origin)
    tip_offsets_local = {
        "rl_dg_1_4": (0.0, 0.0363, 0.0),    # thumb
        "rl_dg_2_4": (0.0, 0.0, 0.0255),    # index
        "rl_dg_3_4": (0.0, 0.0, 0.0255),    # middle
        "rl_dg_4_4": (0.0, 0.0, 0.0255),    # ring
        "rl_dg_5_4": (0.0, 0.0, 0.0363),    # pinky
    }
    for name in distal_bodies:
        bid = hand.body_names.index(name)
        p = hand.data.body_pos_w[0, bid].cpu().numpy()
        qwxyz = hand.data.body_quat_w[0, bid].cpu().numpy()
        # Rotate local tip offset by body quat
        offset = np.array(tip_offsets_local[name])
        # quat_apply (w,x,y,z)
        qw, qx, qy, qz = qwxyz
        qv = np.array([qx, qy, qz])
        t = 2.0 * np.cross(qv, offset)
        rotated = offset + qw * t + np.cross(qv, t)
        tip_world = p + rotated
        print(f"  {name} body: ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})  "
              f"-> tip(+offset): ({tip_world[0]:+.4f}, {tip_world[1]:+.4f}, {tip_world[2]:+.4f})")
    print(f"[debug] cube world: {cube.data.root_pos_w[0].cpu().tolist()}")
    print(f"[debug] mount world: {hand.data.root_pos_w[0].cpu().tolist()}")

    # Per-finger effort builder. Stage 1 magnitudes; sign matched to synth
    # qpos so effort pushes joints in the direction synth dictates. Only
    # fingers in `active_finger_set` (0=thumb, 1=index, ... 4=pinky) get
    # effort — others zero out so non-contact fingers don't shake the
    # articulation by pushing through air.
    THUMB_FLEX = ["rj_dg_1_3", "rj_dg_1_4"]
    THUMB_OPP = "rj_dg_1_2"
    FINGER_FLEX_BY = {
        1: ["rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4"],  # index
        2: ["rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4"],  # middle
        3: ["rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4"],  # ring
        4: ["rj_dg_5_3", "rj_dg_5_4"],               # pinky (no MCP flex on 5_2 in stage 1 ratios)
    }

    def _signed_eff(joint_name: str, magnitude: float) -> float:
        i = hand.joint_names.index(joint_name)
        qval = float(j_target[0, i])
        sign = 1.0 if qval >= 0 else -1.0
        return sign * magnitude

    def build_grip_eff(active_fingers: set[int]) -> torch.Tensor:
        eff = torch.zeros_like(j_target)
        if 0 in active_fingers:  # thumb
            for n in THUMB_FLEX:
                eff[0, hand.joint_names.index(n)] = _signed_eff(
                    n, args.grip_effort_thumb_flex)
            eff[0, hand.joint_names.index(THUMB_OPP)] = _signed_eff(
                THUMB_OPP, args.grip_effort_thumb_opp)
        for f_idx, joints in FINGER_FLEX_BY.items():
            if f_idx in active_fingers:
                for n in joints:
                    eff[0, hand.joint_names.index(n)] = _signed_eff(
                        n, args.grip_effort_fingers)
        return eff

    # Placeholder — actual contact set determined post Phase 2 from gap.
    grip_eff = torch.zeros_like(j_target)

    # Anchors
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)
    cube_init_pose = torch.tensor([[0.0, 0.0, args.cube_z_offset, 1.0, 0.0, 0.0, 0.0]],
                                  device=device, dtype=torch.float)
    cube_zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float)
    cube.write_root_pose_to_sim(cube_init_pose)
    cube.write_root_velocity_to_sim(cube_zero_vel)

    # target_mount is the LIVE mount target written every step; mutated by
    # phases (descent ramps spawn_xyz → root_xyz; lift ramps z upward).
    target_mount = list(spawn_xyz)
    # Always anchor cube during Phase 0-3 so the synth pose forms around
    # a stationary cube. Anchor releases in Phase 4 (both modes); the
    # --table flag only affects ground_z so the release has 0 drop.
    cube_anchored = [True]

    def step(label):
        # Anchor hand root (mount stays at target_mount with original quat)
        pose = torch.tensor([[target_mount[0], target_mount[1], target_mount[2],
                              quat[0], quat[1], quat[2], quat[3]]],
                            device=device, dtype=torch.float)
        hand.write_root_pose_to_sim(pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        if cube_anchored[0]:
            cube.write_root_pose_to_sim(cube_init_pose)
            cube.write_root_velocity_to_sim(cube_zero_vel)
        # Push joint targets (set via set_joint_position_target /
        # set_joint_effort_target before this call) to PhysX. Without
        # write_data_to_sim() the target buffer never reaches PhysX —
        # joints stay at whatever write_joint_state_to_sim last wrote.
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
        # mp4 frame capture (iso camera) every Nth step. Headless camera
        # rendering is fast — adds ~5% overhead at fps=30 / dt=1/120s.
        if record_writer is not None:
            record_step_count[0] += 1
            if record_step_count[0] % record_every == 0:
                record_camera.update(DT)
                rgb = record_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
                # Camera tensor may be float [0,1]; coerce to uint8.
                if rgb.dtype != "uint8":
                    rgb = (rgb.clip(0, 1) * 255).astype("uint8") if rgb.max() <= 1.0 \
                          else rgb.astype("uint8")
                record_writer.append_data(rgb)
        # Optional soft joint clamp — overwrite joint state if any joint
        # drifted past its URDF/USD limit (emulates real mechanical stop
        # without relying on PhysX limit enforcement which is unreliable
        # for revolute joints in our setup).
        if args.joint_clamp:
            jp = hand.data.joint_pos.clone()
            jv = hand.data.joint_vel.clone()
            lower = hand.data.joint_pos_limits[..., 0]
            upper = hand.data.joint_pos_limits[..., 1]
            jp_clamped = torch.clamp(jp, lower, upper)
            # Zero velocity for joints we're clamping (avoids accumulated
            # momentum bouncing the joint off the limit each step).
            clamped_mask = (jp_clamped != jp)
            jv_new = torch.where(clamped_mask, torch.zeros_like(jv), jv)
            if clamped_mask.any():
                hand.write_joint_state_to_sim(jp_clamped, jv_new)

    def diag_joints(label):
        """Print synth-target vs actual joint pos for 6 representative
        joints. Indicates whether set_joint_position_target+write_data_to_sim
        is actually moving joints toward target."""
        actual = hand.data.joint_pos[0].cpu().numpy()
        target = hand._joint_pos_target_sim[0].cpu().numpy() if hasattr(
            hand, "_joint_pos_target_sim") else None
        names_to_show = ["rj_dg_1_2", "rj_dg_2_2", "rj_dg_3_3",
                         "rj_dg_4_4", "rj_dg_5_4", "rj_dg_1_3"]
        print(f"[diag {label}]  joint actual vs synth_target:")
        for n in names_to_show:
            i = hand.joint_names.index(n)
            synth_q = float(j_target[0, i])
            act = float(actual[i])
            print(f"  {n:<14}  actual={act:+.4f}  synth_q={synth_q:+.4f}  "
                  f"diff={act - synth_q:+.4f}")

    log = []
    rot_log = []  # high-freq (t, cube_pos, cube_quat_angle_deg) during effort/lift
    # Track per-step max |applied_τ| across all joints during lift to detect
    # transient saturation (effort_limit clipping during fast mount motion).
    sat_log = {"max_abs_tau": 0.0, "n_clipped_steps": 0, "phase": ""}

    def cube_angle_deg() -> float:
        """Angle (deg) of cube orientation from identity quaternion."""
        q = cube.data.root_quat_w[0].cpu().numpy()  # (w, x, y, z)
        w = float(abs(q[0]))
        w = max(min(w, 1.0), -1.0)
        return float(np.degrees(2 * np.arccos(w)))

    def cube_rot_axis() -> tuple[float, float, float]:
        q = cube.data.root_quat_w[0].cpu().numpy()
        v = q[1:]
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            return (0.0, 0.0, 0.0)
        return (float(v[0] / n), float(v[1] / n), float(v[2] / n))

    def record(phase, t):
        cp = cube.data.root_pos_w[0].cpu().tolist()
        rp = hand.data.root_pos_w[0].cpu().tolist()
        log.append({"t": t, "phase": phase,
                    "mount_z": rp[2], "cube_z": cp[2],
                    "cube_x": cp[0], "cube_y": cp[1],
                    "mount_x": rp[0], "mount_y": rp[1],
                    "cube_angle_deg": cube_angle_deg()})

    def record_rot(t, phase):
        cp = cube.data.root_pos_w[0].cpu().numpy()
        ax = cube_rot_axis()
        rot_log.append({
            "t": t, "phase": phase,
            "x": float(cp[0]), "y": float(cp[1]), "z": float(cp[2]),
            "angle_deg": cube_angle_deg(),
            "axis_x": ax[0], "axis_y": ax[1], "axis_z": ax[2],
        })

    def capture(filename):
        camera.update(DT)
        imgs = camera.data.output["rgb"][:, :, :, :3].cpu().numpy()
        # 4 cameras → 2×2 composite
        h, w = imgs.shape[1], imgs.shape[2]
        canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
        for k in range(4):
            r, c = k // 2, k % 2
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = imgs[k]
        Image.fromarray(canvas).save(filename)
        print(f"  saved {filename}")

    # === Phase 0: spawn = open hand above synth pose (already set above).
    # Run a few render steps so the camera captures the open spawn pose
    # without the brief default-state flash. With env init_state.joint_pos
    # overridden to {} above, the default is all-zeros = open hand.
    hand.set_joint_effort_target(torch.zeros_like(grip_eff))
    for _ in range(12):
        step("spawn")
    diag_joints("p0_spawn_end (expect open ~0)")
    capture(str(OUT_DIR / f"{args.tag}_scene_p0_spawn.png"))

    # === Phase 1: COMBINED trajectory — mount AND joints linearly
    # interpolate from (spawn_xyz, j_open) to (root_xyz, j_target).
    # Single continuous motion: hand descends while fingers curl into
    # the synth pre-grasp. Cube anchored throughout.
    n_traj = int(args.n_traj_sec / DT)
    print(f"[Phase 1 traj] {n_traj} steps: spawn -> synth pose "
          f"(mount {spawn_xyz[2]:.3f}->{root_xyz[2]:.3f}, joints open->synth)")
    # Smootherstep ease: 6t^5 − 15t^4 + 10t^3. Zero velocity AND
    # acceleration at endpoints → no jerk → no PD effort spike on
    # phase transitions.
    def _smootherstep(t: float) -> float:
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    for i in range(n_traj):
        t = (i + 1) / n_traj
        s = _smootherstep(t)
        target_mount[0] = spawn_xyz[0] + (root_xyz[0] - spawn_xyz[0]) * s
        target_mount[1] = spawn_xyz[1] + (root_xyz[1] - spawn_xyz[1]) * s
        target_mount[2] = spawn_xyz[2] + (root_xyz[2] - spawn_xyz[2]) * s
        ramp = j_open * (1 - s) + j_target * s
        hand.set_joint_position_target(ramp)
        step("traj")
        if i in (n_traj // 4, n_traj // 2, 3 * n_traj // 4):
            diag_joints(f"traj s={s:.2f}")
    record("traj_end", n_traj * DT)
    diag_joints("p1_traj_end (expect ≈ synth_q)")
    capture(str(OUT_DIR / f"{args.tag}_scene_p1_traj_end.png"))

    # === Phase 2: settle — hold synth pose, cube still anchored
    n_settle = int(args.n_settle_sec / DT)
    print(f"[Phase 2 settle] {n_settle} steps at synth pose, cube anchored, no effort")
    hand.set_joint_position_target(j_target.clone())
    for i in range(n_settle):
        hand.set_joint_effort_target(torch.zeros_like(grip_eff))
        step("settle")
    record("settle_end", (n_traj + n_settle) * DT)

    # === Contact detection (B1, 2026-05-29) — read entry's
    # contact_point_indices, map each candidate idx → hand link → owning
    # finger. Authoritative source from the synthesizer; no AABB heuristic,
    # no tip-pulp assumption. Works for arbitrary object geometry and
    # arbitrary contact distributions (palm, proximal phalanges, etc.).
    # Replaced the prior cube-AABB + distal-tip-pulp gap mask which
    # silently filtered out all fingers on non-cube objects (see
    # outputs/c2_diag/full.log for the failure case it fixes).
    finger_labels = ["thumb", "index", "middle", "ring", "pinky"]
    import json as _json
    _cand_path = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
    with open(_cand_path) as _f:
        _cands_json = _json.load(_f)
    _idx_to_link = []
    for _link, _pts in _cands_json.items():
        _idx_to_link.extend([_link] * len(_pts))

    def _finger_idx_of(link_name):
        # rl_dg_{1..5}_*  → finger 0..4. palm / base / wrist → None.
        if (link_name.startswith("rl_dg_") and len(link_name) > 6
                and link_name[6].isdigit()):
            f = int(link_name[6])
            if 1 <= f <= 5:
                return f - 1
        return None

    cpi = list(entry["contact_point_indices"])
    contact_set: set[int] = set()
    print(f"[contact] entry.contact_point_indices = {cpi}")
    print("[contact] index → link → finger:")
    for cand_idx in cpi:
        link = _idx_to_link[int(cand_idx)]
        f = _finger_idx_of(link)
        if f is not None:
            contact_set.add(f)
            print(f"  idx {int(cand_idx):3d} → {link:<13} → "
                  f"{finger_labels[f]} ★ CONTACT")
        else:
            print(f"  idx {int(cand_idx):3d} → {link:<13} → "
                  f"(palm/wrist, no finger effort)")

    grip_eff = build_grip_eff(contact_set)

    # === A2 (2026-05-29): contact-normal squeeze direction ===
    # The legacy heuristic in build_grip_eff() picks effort sign = sign(synth_q),
    # which fails when |synth_q| ≈ 0 (noise sign — observed for thumb 1_3/1_4
    # in tomato can idx 101) and when frame rotations invert "+q = curl-in"
    # (thumb chain after 1_2 = −104° opposition). A2 replaces that heuristic
    # with a physically-grounded one: for each contact joint, compute the
    # world Jacobian-column velocity v_+q = axis × r at the contact point
    # (at current spawn/settle pose), and pick the sign that aligns v with
    # the desired push direction (object_center − contact). Always prints a
    # regression comparison table so we can verify validated joints
    # (index/middle curl-in +, thumb 1_2 opposition −) get the same sign.
    import xml.etree.ElementTree as _ET
    _urdf_tree = _ET.parse(str(PROJECT_ROOT
        / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"))
    _joint_meta = {}
    # _link_redirect: PhysX collapses fixed-joint chains so _tip links don't
    # exist as separate bodies in hand.body_names. Build a redirect:
    # tip_link → (parent_body_in_sim, fixed_offset_in_parent_frame).
    _link_redirect = {}
    for _j in _urdf_tree.findall("joint"):
        _name = _j.attrib["name"]
        _parent = _j.find("parent").attrib["link"]
        _child = _j.find("child").attrib["link"]
        _orig = _j.find("origin")
        _ox = ((0.0, 0.0, 0.0) if _orig is None else
               tuple(float(x) for x in _orig.attrib.get("xyz", "0 0 0").split()))
        _jtype = _j.attrib.get("type")
        if _jtype in ("revolute", "continuous"):
            _ax = tuple(float(x) for x in _j.find("axis").attrib["xyz"].split())
            _lim = _j.find("limit")
            _lo = float(_lim.attrib["lower"]) if _lim is not None and "lower" in _lim.attrib else None
            _hi = float(_lim.attrib["upper"]) if _lim is not None and "upper" in _lim.attrib else None
            _joint_meta[_name] = {"parent": _parent, "axis": _ax,
                                   "origin_xyz": _ox, "lower": _lo, "upper": _hi}
        elif _jtype == "fixed":
            # child gets merged into parent. Compose with any existing
            # redirect on the parent.
            base, base_off = _link_redirect.get(_parent, (_parent, (0.0, 0.0, 0.0)))
            _link_redirect[_child] = (base,
                                       (base_off[0] + _ox[0],
                                        base_off[1] + _ox[1],
                                        base_off[2] + _ox[2]))
    # IsaacSim/USD-specific rename: URDF "link_13.0" (thumb's first
    # revolute-child link) is exposed as "rl_dg_1_1" in body_names for
    # consistency with fingers' MCP base links. Same physical body, no
    # spatial offset.
    _link_redirect["link_13.0"] = ("rl_dg_1_1", (0.0, 0.0, 0.0))

    _idx_to_local = []
    for _link, _pts in _cands_json.items():
        _idx_to_local.extend(_pts)
    assert len(_idx_to_local) == len(_idx_to_link)

    def _quat_apply_np(qwxyz, v):
        qw, qx, qy, qz = qwxyz
        qv = np.array([qx, qy, qz])
        t = 2.0 * np.cross(qv, v)
        return v + qw * t + np.cross(qv, t)

    # Per-finger mean contact position (world, current pose). For multiple
    # contacts on the same finger (e.g. v9 idx 34 with 2 thumb_distal points),
    # we average — the mean lies on the finger's contact patch.
    finger_contact_world = {f: [] for f in range(5)}
    for cand_idx in cpi:
        link = _idx_to_link[cand_idx]
        f = _finger_idx_of(link)
        if f is None:
            continue
        local_pt = np.array(_idx_to_local[cand_idx], dtype=float)
        # Redirect _tip and other fixed-joint-collapsed links to their
        # surviving parent body; transform local point by the cumulative
        # fixed offset.
        sim_link, off = _link_redirect.get(link, (link, (0.0, 0.0, 0.0)))
        local_in_sim_link = local_pt + np.array(off, dtype=float)
        bid = hand.body_names.index(sim_link)
        bp = hand.data.body_pos_w[0, bid].cpu().numpy()
        bq = hand.data.body_quat_w[0, bid].cpu().numpy()
        finger_contact_world[f].append(bp + _quat_apply_np(bq, local_in_sim_link))
    finger_contact_mean = {f: np.mean(pts, axis=0)
                            for f, pts in finger_contact_world.items() if pts}
    obj_center_w = np.zeros(3)  # object spawned at world origin

    def _a2_sign_strength(joint_name):
        if not (joint_name.startswith("rj_dg_") and len(joint_name) >= 9
                and joint_name[6].isdigit()):
            return None, None
        f = int(joint_name[6]) - 1
        if f not in finger_contact_mean or joint_name not in _joint_meta:
            return None, None
        contact_w = finger_contact_mean[f]
        desired = obj_center_w - contact_w
        n = float(np.linalg.norm(desired))
        if n < 1e-9:
            return None, None
        desired = desired / n
        meta = _joint_meta[joint_name]
        # Redirect URDF parent name → surviving sim body, with cumulative
        # fixed-joint offset folded into the joint origin.
        sim_parent, parent_off = _link_redirect.get(
            meta["parent"], (meta["parent"], (0.0, 0.0, 0.0)))
        parent_bid = hand.body_names.index(sim_parent)
        parent_pos_w = hand.data.body_pos_w[0, parent_bid].cpu().numpy()
        parent_quat_w = hand.data.body_quat_w[0, parent_bid].cpu().numpy()
        axis_w = _quat_apply_np(parent_quat_w,
                                np.array(meta["axis"], dtype=float))
        origin_in_sim = (np.array(parent_off, dtype=float)
                         + np.array(meta["origin_xyz"], dtype=float))
        joint_pos_w = parent_pos_w + _quat_apply_np(parent_quat_w, origin_in_sim)
        r = contact_w - joint_pos_w
        v = np.cross(axis_w, r)
        d = float(np.dot(v, desired))
        if abs(d) < 1e-9:
            return 0, d
        return ((+1 if d > 0 else -1), d)

    print("\n[A2] sign-comparison diagnostic (synth_q heuristic vs contact-normal):")
    print(f"  {'joint':<14} {'synth_q':>8} {'old':>4} {'A2':>4} "
          f"{'v·d':>11}  finger")
    a2_signs = {}
    EFFORT_JOINT_CHECK = [f"rj_dg_{F}_{J}" for F in (1, 2, 3, 4, 5) for J in (2, 3, 4)]
    for jn in EFFORT_JOINT_CHECK:
        if jn not in hand.joint_names:
            continue
        i_j = hand.joint_names.index(jn)
        sq = float(j_target[0, i_j])
        old_sign = +1 if sq >= 0 else -1
        sign, d = _a2_sign_strength(jn)
        a2_signs[jn] = sign
        f = int(jn[6]) - 1
        if sign is None:
            print(f"  {jn:<14} {sq:>+8.3f} {old_sign:>+4d}  N/A   "
                  f"(no contact on finger {finger_labels[f]})")
        else:
            mark = "" if sign == old_sign else "  ← DIFF"
            print(f"  {jn:<14} {sq:>+8.3f} {old_sign:>+4d} {sign:>+4d} "
                  f"{d:>+11.6f}  finger={finger_labels[f]}{mark}")

    if args.a2_signs:
        def _signed_eff_a2(joint_name, magnitude):
            s = a2_signs.get(joint_name)
            if s is None or s == 0:
                return 0.0
            return s * magnitude
        eff = torch.zeros_like(j_target)
        if 0 in contact_set:
            for n in THUMB_FLEX:
                eff[0, hand.joint_names.index(n)] = _signed_eff_a2(
                    n, args.grip_effort_thumb_flex)
            eff[0, hand.joint_names.index(THUMB_OPP)] = _signed_eff_a2(
                THUMB_OPP, args.grip_effort_thumb_opp)
        for f_idx, joints in FINGER_FLEX_BY.items():
            if f_idx in contact_set:
                for n in joints:
                    eff[0, hand.joint_names.index(n)] = _signed_eff_a2(
                        n, args.grip_effort_fingers)
        grip_eff = eff
        print("[A2] grip_eff REPLACED with A2-signed values.")

    # === C (2026-05-29): URDF-derived curl-in signs ===
    # The hand's "close" direction is a structural constant baked into the
    # URDF (joint axis + limit), not something to infer from pose. For
    # joints with one-sided limits, the allowed direction IS the curl
    # direction. For symmetric limits, we apply the convention +q = curl-in
    # (consistent with the asymmetric MCP joints rj_dg_F_2 for F=2..4 which
    # all have limit [0, +X]). The only non-curl effort joint is thumb 1_2
    # (limit [-π, 0] → opposition direction = -q). Object/contact independent.
    def _urdf_curl_for(joint_name):
        meta = _joint_meta.get(joint_name)
        if meta is None:
            return None, "no joint meta"
        lo, hi = meta["lower"], meta["upper"]
        if lo is None or hi is None:
            return +1, "no limit → conv +1"
        tol = 1e-3
        if abs(lo) < tol and hi > tol:
            return +1, f"asym [{lo:+.3f}, {hi:+.3f}] → +1"
        if abs(hi) < tol and lo < -tol:
            return -1, f"asym [{lo:+.3f}, {hi:+.3f}] → -1"
        return +1, f"symm [{lo:+.3f}, {hi:+.3f}] → conv +1"

    print("\n[curl] URDF-derived curl-in signs (axis + limit):")
    print(f"  {'joint':<14} {'axis':>14} {'limits':>22}  curl  rule")
    URDF_CURL_SIGN = {}
    for jn in EFFORT_JOINT_CHECK:
        if jn not in _joint_meta:
            continue
        m = _joint_meta[jn]
        ax = m["axis"]
        lo, hi = m["lower"], m["upper"]
        lim_str = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "(none)"
        s, rule = _urdf_curl_for(jn)
        URDF_CURL_SIGN[jn] = s
        i_j = hand.joint_names.index(jn)
        sq = float(j_target[0, i_j])
        old_sign = +1 if sq >= 0 else -1
        a2 = a2_signs.get(jn)
        marks = []
        if s != old_sign:
            marks.append("vs synth_q")
        if a2 is not None and s != a2:
            marks.append("vs A2")
        mark_str = ("  ← DIFF " + ", ".join(marks)) if marks else ""
        ax_str = f"({ax[0]:+.0f},{ax[1]:+.0f},{ax[2]:+.0f})"
        print(f"  {jn:<14} {ax_str:>14} {lim_str:>22}  {s:>+4d}  {rule}{mark_str}")

    if args.curl_signs:
        def _signed_eff_curl(joint_name, magnitude):
            s = URDF_CURL_SIGN.get(joint_name)
            if s is None:
                return 0.0
            return s * magnitude
        eff = torch.zeros_like(j_target)
        if 0 in contact_set:
            for n in THUMB_FLEX:
                eff[0, hand.joint_names.index(n)] = _signed_eff_curl(
                    n, args.grip_effort_thumb_flex)
            eff[0, hand.joint_names.index(THUMB_OPP)] = _signed_eff_curl(
                THUMB_OPP, args.grip_effort_thumb_opp)
        for f_idx, joints in FINGER_FLEX_BY.items():
            if f_idx in contact_set:
                for n in joints:
                    eff[0, hand.joint_names.index(n)] = _signed_eff_curl(
                        n, args.grip_effort_fingers)
        grip_eff = eff
        print("[curl] grip_eff REPLACED with URDF curl-in signs.")

    print(f"[effort] contact set: {sorted(contact_set)} = "
          f"{[finger_labels[i] for i in sorted(contact_set)]}")
    _src = ("URDF curl" if args.curl_signs
            else ("A2 contact-normal" if args.a2_signs else "synth_q heuristic"))
    print(f"[effort] per-joint feedforward (Nm), source = {_src}:")
    for i, name in enumerate(hand.joint_names):
        if abs(float(grip_eff[0, i])) > 0:
            print(f"  {name:<14}  synth_q={float(j_target[0,i]):+.3f}  "
                  f"effort={float(grip_eff[0,i]):+.3f}")

    # B2 (2026-05-29): contact joint mask. Joints whose effort_ff != 0 will
    # have PD target refreshed to actual joint_pos each step → PD ≈ 0
    # contribution → pure effort_ff control on those joints. Other joints
    # keep held_q PD for posture stabilization.
    contact_joint_mask = (grip_eff.abs() > 0)
    if args.pure_effort_contact and not args.use_held_q:
        print("[pure_effort_contact] WARNING: requires --use_held_q to "
              "have a posture-PD target for non-contact joints; ignoring flag.")

    # === Phase 3: effort warmup — ramp 0→full feedforward, cube anchored
    # If --use_held_q, snapshot actual joint_pos NOW as the new PD target
    # so PD push ≈ 0 throughout Phases 3-5 (Stage 1 pattern). Otherwise
    # PD keeps pushing toward j_target (synth qpos) and fights effort.
    if args.use_held_q:
        held_q = hand.data.joint_pos[0:1].clone()
        hand.set_joint_position_target(held_q)
        print(f"[held_q] snapshotted actual joint_pos; max(|q - synth|) = "
              f"{float((held_q - j_target).abs().max()):.4f} rad")
    if args.pure_effort_contact and args.use_held_q:
        n_contact_joints = int(contact_joint_mask.sum().item())
        n_total = grip_eff.shape[-1]
        print(f"[pure_effort_contact] ACTIVE on {n_contact_joints} joints; "
              f"posture-PD held_q on remaining {n_total - n_contact_joints}")

    # B1 (2026-05-29): lower stiffness on contact joints. Persistent setting
    # — applies to Phases 3-5. Non-contact joints keep env-default Kp=20.
    if args.contact_pd_kp is not None:
        contact_joint_ids = [int(i) for i in range(grip_eff.shape[-1])
                              if bool(contact_joint_mask[0, i].item())]
        if contact_joint_ids:
            new_kp = torch.full(
                (1, len(contact_joint_ids)),
                float(args.contact_pd_kp),
                device=hand.device, dtype=torch.float,
            )
            hand.write_joint_stiffness_to_sim(new_kp, joint_ids=contact_joint_ids)
            print(f"[contact_pd_kp] stiffness lowered to {args.contact_pd_kp} "
                  f"on {len(contact_joint_ids)} contact joints "
                  f"(non-contact joints keep Kp = env default 20).")
            print(f"   joints: {[hand.joint_names[i] for i in contact_joint_ids]}")

    def _refresh_pd_target():
        """B2: for contact joints, set PD target = actual joint_pos (zero
        error → zero PD contribution). For non-contact joints, keep held_q.
        Called inside Phase 3/4/5 step loops when --pure_effort_contact +
        --use_held_q are both set."""
        if not (args.pure_effort_contact and args.use_held_q):
            return
        actual = hand.data.joint_pos[0:1]
        target = torch.where(contact_joint_mask, actual, held_q)
        hand.set_joint_position_target(target)
    n_warmup = int(args.n_warmup_sec / DT)
    s0 = float(args.tighten_initial_scale)
    print(f"[Phase 3 warmup] {n_warmup} steps, effort ramp 0 -> {s0:.2f}× full")
    for i in range(n_warmup):
        scale = s0 * (i + 1) / n_warmup
        _refresh_pd_target()
        hand.set_joint_effort_target(grip_eff * scale)
        step("warmup")
        record_rot((n_traj + n_settle + i + 1) * DT, "warmup")
    diag_joints("p3_warmup_end")
    record("warmup_end", (n_traj + n_settle + n_warmup) * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p3_grip.png"))

    # === Phase 4: cube anchor release + tighten (effort scale ramp)
    cube_anchored[0] = False
    n_hold = int(args.n_hold_sec / DT)
    t_base = (n_traj + n_settle + n_warmup)
    if abs(s0 - 1.0) > 1e-3:
        print(f"[Phase 4 hold+tighten] {n_hold} steps, effort {s0:.2f}× -> 1.00× via smootherstep")
    else:
        print(f"[Phase 4 hold] {n_hold} steps (cube released, effort full)")
    for i in range(n_hold):
        # Smootherstep ramp from s0 to 1.0 across the hold duration.
        t_hold = (i + 1) / n_hold
        s_hold = s0 + (1.0 - s0) * _smootherstep(t_hold)
        _refresh_pd_target()
        hand.set_joint_effort_target(grip_eff * s_hold)
        step("hold")
        record_rot((t_base + i + 1) * DT, "hold")
        if (i + 1) % 20 == 0:
            cp = cube.data.root_pos_w[0].cpu().tolist()
            ang = cube_angle_deg()
            print(f"    hold t={(t_base+i+1)*DT:.2f}s  "
                  f"cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
                  f"angle={ang:5.1f}deg")
        if i in (0, 5, 20, n_hold // 2):
            diag_joints(f"p4_hold i={i}")
    record("hold_end", (t_base + n_hold) * DT)

    # === Phase 5: lift mount in +Z
    n_lift = int(args.n_lift_sec / DT)
    print(f"[Phase 5 lift] {n_lift} steps; dz={args.lift_dz}")
    start_z = target_mount[2]
    t_base += n_hold
    for i in range(n_lift):
        t = (i + 1) / n_lift
        s = _smootherstep(t)
        target_mount[2] = start_z + args.lift_dz * s
        _refresh_pd_target()
        hand.set_joint_effort_target(grip_eff)
        step("lift")
        record_rot((t_base + i + 1) * DT, "lift")
        # Saturation tracking
        try:
            tau = hand.data.applied_torque[0].cpu().numpy()
            mtau = float(np.abs(tau).max())
            if mtau > sat_log["max_abs_tau"]:
                sat_log["max_abs_tau"] = mtau
                sat_log["phase"] = f"lift_t={(t_base + i + 1) * DT:.2f}s"
            if mtau >= 7.49:  # effort_limit_sim=7.5 → at clip
                sat_log["n_clipped_steps"] += 1
        except (AttributeError, RuntimeError):
            pass
        # Per-step joint diag at lift start to find clipping cause
        if i in (0, 1, 2, 5, n_lift // 4):
            jp = hand.data.joint_pos[0].cpu().numpy()
            jv = hand.data.joint_vel[0].cpu().numpy()
            jt_actual = j_target[0].cpu().numpy()
            tau_step = hand.data.applied_torque[0].cpu().numpy()
            worst_i = int(np.abs(tau_step).argmax())
            wn = hand.joint_names[worst_i]
            print(f"  [lift dbg i={i}] worst joint={wn}  "
                  f"q={jp[worst_i]:+.4f}  target={jt_actual[worst_i]:+.4f}  "
                  f"err={jt_actual[worst_i]-jp[worst_i]:+.4f}  "
                  f"qdot={jv[worst_i]:+.3f}  applied_τ={tau_step[worst_i]:+.3f}")
        if (i + 1) % 60 == 0:
            cp = cube.data.root_pos_w[0].cpu().tolist()
            ang = cube_angle_deg()
            print(f"    lift t={(t_base+i+1)*DT:.2f}s  "
                  f"mount_z={target_mount[2]:.3f}  cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
                  f"angle={ang:5.1f}deg")
    record("lift_end", (t_base + n_lift) * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p5_lift_top.png"))

    # Summary
    rp_end = hand.data.root_pos_w[0].cpu().tolist()
    cp_end = cube.data.root_pos_w[0].cpu().tolist()
    cube_rise_dz = cp_end[2] - 0.0  # cube started at z=0
    mount_rise_dz = rp_end[2] - root_xyz[2]
    cube_lateral = (cp_end[0] ** 2 + cp_end[1] ** 2) ** 0.5
    print()
    print("=" * 60)
    print("FINAL")
    print("=" * 60)
    print(f"mount lifted    : {mount_rise_dz*1000:+.1f} mm in Z (target {args.lift_dz*1000:.0f} mm)")

    # Applied joint torque snapshot at end of Phase 4 hold (just before lift).
    # For IdealPDActuator: hand.data.applied_torque is the per-joint torque
    # clipped at effort_limit and pushed to PhysX. Honest grip torque source
    # for real DG-5F-M current conversion (τ / (386.4 × η) / Kt).
    try:
        appl = hand.data.applied_torque[0].cpu().numpy()
        comp = (hand.data.computed_torque[0].cpu().numpy()
                if hasattr(hand.data, "computed_torque") else None)
        print()
        print("Per-joint applied torque (Nm) at end of hold (= τ source for grip):")
        for i, n in enumerate(hand.joint_names):
            if abs(float(grip_eff[0, i])) > 0 or abs(float(appl[i])) > 1e-3:
                comp_str = f"  computed={float(comp[i]):+.3f}" if comp is not None else ""
                print(f"  {n:<14}  applied_τ={float(appl[i]):+.3f}  "
                      f"τ_ff_cmd={float(grip_eff[0,i]):+.3f}{comp_str}")
    except (AttributeError, RuntimeError) as e:
        print(f"[warn] could not read applied_torque: {e}")

    print()
    print(f"lift saturation : max|τ| during lift = {sat_log['max_abs_tau']:.2f} Nm "
          f"(effort_limit = 7.5)  clipped steps = {sat_log['n_clipped_steps']}")
    if sat_log["n_clipped_steps"] > 0:
        print(f"  peak at {sat_log['phase']}  ← non-zero clip means lift trajectory is jerky")

    # Cube rotation summary
    if rot_log:
        angles = np.array([r["angle_deg"] for r in rot_log])
        positions = np.array([[r["x"], r["y"], r["z"]] for r in rot_log])
        max_ang = float(angles.max())
        max_ang_idx = int(angles.argmax())
        # Position jitter (high-freq stddev within a 0.1s window during hold)
        hold_mask = np.array([r["phase"] == "hold" for r in rot_log])
        if hold_mask.any():
            hold_pos = positions[hold_mask]
            hold_jitter_mm = float(np.linalg.norm(
                hold_pos - hold_pos.mean(axis=0), axis=1).std() * 1000)
        else:
            hold_jitter_mm = float("nan")
        print(f"cube max rotation : {max_ang:.1f} deg at t={rot_log[max_ang_idx]['t']:.2f}s "
              f"({rot_log[max_ang_idx]['phase']})")
        print(f"cube hold jitter  : {hold_jitter_mm:.2f} mm (positional stddev during hold)")
        # Rotation axis at peak
        peak = rot_log[max_ang_idx]
        print(f"  peak rotation axis: ({peak['axis_x']:+.3f}, {peak['axis_y']:+.3f}, "
              f"{peak['axis_z']:+.3f})")
        # Thumb-ring axis (from synth pose)
        # thumb pulp world ≈ (0.022, 0.022, -0.008)
        # ring  pulp world ≈ (-0.028, 0.003, -0.011)
        # so thumb-ring axis ≈ (0.050, 0.019, 0.003) normalised → (~0.94, 0.36, 0.06)
        tr_axis = np.array([0.050, 0.019, 0.003])
        tr_axis = tr_axis / np.linalg.norm(tr_axis)
        peak_axis = np.array([peak["axis_x"], peak["axis_y"], peak["axis_z"]])
        if np.linalg.norm(peak_axis) > 0.1:
            align = float(abs(peak_axis @ tr_axis))
            print(f"  | peak_axis · thumb_ring_axis | = {align:.3f}  "
                  f"(1.0 = perfect alignment; >0.7 = strong → 2-point rotation)")
    print(f"cube rose       : {cube_rise_dz*1000:+.1f} mm in Z")
    print(f"cube lateral    : {cube_lateral*1000:.1f} mm from origin (xy)")
    print(f"cube final pos  : ({cp_end[0]:+.3f}, {cp_end[1]:+.3f}, {cp_end[2]:+.3f})")
    follow_ratio = cube_rise_dz / max(mount_rise_dz, 1e-6)
    print(f"follow ratio    : {follow_ratio*100:.0f}% (cube_dz / mount_dz)")
    if follow_ratio > 0.7:
        print("VERDICT: grasp HELD (cube followed hand)")
    elif follow_ratio > 0.1:
        print("VERDICT: PARTIAL (cube lagged, slipped or rotated)")
    else:
        print("VERDICT: SLIPPED (cube did not follow)")

    # GUI mode: hold final state so the user can inspect. Continue stepping
    # so the window stays interactive (rotate/zoom).
    if args.gui:
        print("\n[gui] lift complete — final state held. Close window or kill PID to exit.")
        # Keep mount fixed at final target so hand doesn't drift downward
        # under (disabled) gravity. Cube is free (no anchor) so the user
        # can see whether it stays in hand or falls.
        while simulation_app.is_running():
            pose_final = torch.tensor([[target_mount[0], target_mount[1], target_mount[2],
                                        quat[0], quat[1], quat[2], quat[3]]],
                                      device=device, dtype=torch.float)
            hand.write_root_pose_to_sim(pose_final)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_effort_target(grip_eff)
            sim.step()
            hand.update(DT); cube.update(DT)

    # trajectory plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = [r["t"] for r in log]
    cz = [r["cube_z"] for r in log]
    mz = [r["mount_z"] for r in log]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ts, mz, "-o", label="mount z", color="blue")
    ax.plot(ts, cz, "-s", label="cube z", color="green")
    for r in log:
        ax.annotate(r["phase"], (r["t"], r["mount_z"]), fontsize=8,
                    textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("t (s)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"B0 lift — rank {args.rank}  cube_follow={follow_ratio*100:.0f}%")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{args.tag}_trajectory.png", dpi=120)
    print(f"trajectory plot: {OUT_DIR / f'{args.tag}_trajectory.png'}")

    # Save rot_log for offline timeline analysis
    import pickle as _pickle
    rotlog_path = OUT_DIR / f"{args.tag}_rotlog.pkl"
    with open(rotlog_path, "wb") as f:
        _pickle.dump(rot_log, f)
    print(f"rot_log pickle: {rotlog_path}", flush=True)

    if record_writer is not None:
        record_writer.close()
        print(f"[record] saved {OUT_DIR / f'{args.tag}_record.mp4'}", flush=True)

    if args.gui:
        simulation_app.close()
    else:
        # IsaacLab's replicator/camera pipeline can hang INSIDE close() in
        # headless mode after a successful run (observed in c0_scene too).
        # Putting os._exit AFTER close() does not help because close()
        # never returns. Skip close() entirely and terminate — all outputs
        # are already saved by this point. This is required for the
        # friction sweep / batch runs to make progress.
        print("[done] headless run finished; bypassing close() to avoid "
              "IsaacLab replicator hang", flush=True)
        import os
        os._exit(0)


if __name__ == "__main__":
    # SIGTERM handler — external `timeout`/parent SIGTERM normally hangs
    # in Isaac C++ shutdown (the try/except below catches Python
    # exceptions but NOT signals delivered to native code). This converts
    # SIGTERM into immediate os._exit so the process terminates cleanly
    # instead of becoming a GPU-memory-holding zombie.
    import signal as _signal
    import os as _os_signal
    _signal.signal(_signal.SIGTERM, lambda *_: _os_signal._exit(143))

    # Wrap main() so unhandled exceptions still force-exit via os._exit
    # instead of falling through Python's default atexit chain, which calls
    # simulation_app.close() — and that hangs in headless camera mode
    # (same root cause that motivated the os._exit(0) on the success path).
    # Without this wrap, a Python-level error leaves the process spinning
    # at 99% CPU in C++ destructors, unkillable by SIGTERM/SIGINT.
    try:
        main()
    except BaseException:
        import traceback as _tb
        import sys as _sys
        import os as _os
        _tb.print_exc()
        _sys.stderr.flush()
        _os._exit(1)
