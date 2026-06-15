"""C2 lift — anchor-free table approach + position-based impedance grip
+ explicit torque ceiling (motor_torque_max × torque_margin).

New file alongside scripts/b0_lift.py. b0_lift.py is preserved untouched as
the effort-feedforward baseline (cube idx 64 +77mm form-closure verified).
c2_lift.py removes two pain points of b0:
  (1) Phase 4 anchor-release transient ("violent contact") — cube is now on
      a real table from Phase 0 (no anchor).
  (2) effort-vs-PD reconciliation patches (--use_held_q, --pure_effort_contact,
      synth_q sign / A2 sign / curl sign) — single PD position control:
      contact joints are commanded to (synth_q + URDF_CURL_SIGN × grip_offset);
      the position error becomes the squeeze force via Kp.

Spec source: docs/c2_lift_refactor_guide_v3.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

DT = 1.0 / 120.0

ap = argparse.ArgumentParser()
# Entry selection (same interface as b0)
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--idx", type=int, default=None)
ap.add_argument("--npy", type=str, default=None)
ap.add_argument("--tag", type=str, default="rank0")
ap.add_argument("--gui", action="store_true")

# Phase durations (3-waypoint approach + position squeeze)
ap.add_argument("--standoff", type=float, default=0.05,
                help="pre-grasp standoff from target along approach axis (m)")
ap.add_argument("--n_settle_sec", type=float, default=0.3,
                help="Phase 0: cube settles on table under gravity")
ap.add_argument("--n_approach_sec", type=float, default=0.7,
                help="Phase 1: spawn → pre-grasp (mount only)")
ap.add_argument("--n_advance_sec", type=float, default=1.0,
                help="Phase 2 mount: pre-grasp → target. T_w in §5.")
ap.add_argument("--n_close_sec", type=float, default=1.8,
                help="Phase 2 finger: j_open → j_target. T_f. "
                     "n_close_sec > n_advance_sec required (wrist parks first).")
ap.add_argument("--n_squeeze_sec", type=float, default=0.6,
                help="Phase 3: j_target → q_grip (inward offset)")
ap.add_argument("--n_hold_sec", type=float, default=2.0)
ap.add_argument("--n_lift_sec", type=float, default=8.0)
ap.add_argument("--lift_dz", type=float, default=0.05)

# Grip + torque ceiling
ap.add_argument("--grip_offset", type=float, default=0.15,
                help="inward joint angle offset δ (rad) on contact joints. "
                     "Steady-state torque ≈ Kp·δ (clipped at effort_limit_sim).")
ap.add_argument("--contact_pd_kp", type=float, default=None,
                help="Override stiffness Kp on contact joints. If None, "
                     "env default (20.0) is used. Core knob in c2.")
ap.add_argument("--damping", type=float, default=None,
                help="override actuator damping (kd). env default = 0.5")
ap.add_argument("--motor_torque_max", type=float, default=2.0,
                help="DG-5F-M motor stall torque (Nm). Default 2.0 = Tesollo "
                     "stall (peak), transfer-safe upper bound; stall is for "
                     "brief peaks, not sustained. Previously 7.5 (≈ 3.75× "
                     "stall) — spec-out fake, removed. For margin set "
                     "--torque_margin 0.8 (1.6 Nm).")
ap.add_argument("--torque_margin", type=float, default=1.0,
                help="effort_limit_sim = motor_torque_max × torque_margin. "
                     "<1 conservative (transfer-safe with thermal margin), "
                     "=1 nominal (at-stall, transfer-safe edge), "
                     ">1 spec-violating (forbidden — sim-only fake).")

# Object / scene
ap.add_argument("--cube_size", type=float, default=0.06)
ap.add_argument("--object_usd", type=str, default=None)
ap.add_argument("--object_z_lower", type=float, default=None)
ap.add_argument("--mesh_for_bounds", type=str, default=None,
                help="Path to the OBJ mesh used by synth (e.g. "
                     "third_party/SeqMultiGrasp/data/meshdata/<obj>/coacd/"
                     "decomposed.obj). If given, --cube_size and "
                     "--object_z_lower are auto-set from the mesh bounds "
                     "(maximum extent and minimum Z). Lets c2_lift accept "
                     "non-cube objects without hardcoded sizes.")
ap.add_argument("--cube_z_offset", type=float, default=0.0,
                help="kept for synth entries that used levitate=true "
                     "(e.g. cube idx 64 D batch was synth-floated +20mm); "
                     "shifts cube and hand spawn position uniformly to "
                     "match synth's geometric assumption. Default 0 for "
                     "non-levitate entries.")
ap.add_argument("--friction", type=float, default=0.5,
                help="μ_set. PhysX 'average' combine → μ_eff ≈ (μ_set+0.5)/2. "
                     "Default 0.5 = honest contact (μ_eff ≈ 0.5).")
ap.add_argument("--deformable_cube", action="store_true",
                help="Spawn cube as PhysX FEM deformable body (Shore A 50: "
                     "E=2 MPa, ν=0.45) instead of rigid. Tests whether soft "
                     "contact patch reduces yaw settle angle. Mechanically "
                     "equivalent to soft tip + rigid cube for yaw torque arm; "
                     "chosen here because hand-articulation + deformable-tip "
                     "+ attachment is not supported by IsaacLab's default API.")
ap.add_argument("--cube_youngs_modulus", type=float, default=2.0e6,
                help="Pa. Cube Young's modulus when --deformable_cube. "
                     "Default 2 MPa = Shore A 50 silicone.")
ap.add_argument("--cube_poissons_ratio", type=float, default=0.45,
                help="Cube Poisson's ratio when --deformable_cube. "
                     "Default 0.45 = rubber typical.")
ap.add_argument("--visible_table", action="store_true",
                help="add a visible cuboid table for visualization")
ap.add_argument("--visible_table_xy", type=float, default=0.6)
ap.add_argument("--visible_table_thickness", type=float, default=0.05)
ap.add_argument("--iso_view", action="store_true",
                help="iso framing for c0-style scene shot")
ap.add_argument("--joint_clamp", action="store_true",
                help="after each sim.step, clamp joint_pos to URDF limits")

# Closed-loop pre-contact alignment (§timing 2026-05-30)
ap.add_argument("--precontact_align", action="store_true",
                help="Phase 2 close becomes per-finger gated: each contact "
                     "finger's commanded joints freeze once gap-to-cube < "
                     "precontact_gap. Phase 3 squeeze then starts from the "
                     "frozen pose (NOT j_target) so all fingers complete the "
                     "last 2mm together → simultaneous contact. Addresses the "
                     "767ms first-contact spread that drove cube rotation.")
ap.add_argument("--precontact_gap", type=float, default=0.002,
                help="m. Per-finger gap threshold for pre-contact freeze "
                     "(default 2 mm). Only used when --precontact_align.")
# Per-finger start delay for measurement-based timing correction (C in
# 2-stage plan: prove "simultaneous contact → rotation drops" before
# building geometric prediction (B)).
ap.add_argument("--finger_delay", type=str, default="",
                help="Per-finger close start delay in seconds. Format: "
                     "'thumb=0.77,middle=0.29'. Fingers not listed default "
                     "to 0. Phase 2 close phase auto-extends by max(delays) "
                     "so all fingers reach j_target before squeeze starts. "
                     "Per-finger flex joints (j2/j3/j4) follow their own "
                     "delayed smootherstep; knuckle (j1) follows the "
                     "default (slowest) so abduction reaches j_target.")

# Output
ap.add_argument("--out_dir", type=str, default=None)
ap.add_argument("--record_mp4", action="store_true")
ap.add_argument("--record_fps", type=int, default=30)

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if not args.gui:
    args.headless = True
args.enable_cameras = True

# --- Auto-detect object size/bottom from synth mesh (non-cube objects) ---
if args.mesh_for_bounds is not None:
    import numpy as _np
    # Lightweight OBJ parser: just read 'v ' lines to compute bounds.
    # Avoids requiring trimesh inside isaaclab env.
    verts = []
    with open(args.mesh_for_bounds) as _f:
        for _line in _f:
            if _line.startswith("v "):
                _parts = _line.split()
                if len(_parts) >= 4:
                    verts.append([float(_parts[1]), float(_parts[2]), float(_parts[3])])
    _v = _np.array(verts)
    _bmin = _v.min(axis=0)
    _bmax = _v.max(axis=0)
    _ext = _bmax - _bmin
    _auto_cube_size = float(_ext.max())
    _auto_z_lower = float(_bmin[2])
    if args.cube_size == 0.06:  # default unchanged → override
        args.cube_size = _auto_cube_size
    if args.object_z_lower is None:
        args.object_z_lower = _auto_z_lower
    print(f"[mesh_for_bounds] {args.mesh_for_bounds}")
    print(f"  bounds  min={_bmin.round(4).tolist()} max={_bmax.round(4).tolist()}")
    print(f"  extents  {_ext.round(4).tolist()}  -> cube_size={args.cube_size:.4f}")
    print(f"  object_z_lower={args.object_z_lower:.4f}")

assert args.n_close_sec > args.n_advance_sec, (
    "n_close_sec must be > n_advance_sec so the wrist parks at target before "
    "the fingers finish closing (back-loaded contact, §5)")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg as _ArtCfg  # noqa: E402
from isaaclab.assets import DeformableObject, DeformableObjectCfg  # noqa: E402
from isaaclab.sim.spawners.materials import DeformableBodyMaterialCfg  # noqa: E402
from isaaclab.sim.schemas import DeformableBodyPropertiesCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402

from envs.dg5fm import DG5F_RIGHT_CFG  # noqa: E402

OUT_DIR = PROJECT_ROOT / (args.out_dir if args.out_dir else "outputs/lift/c2_default")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_NPY = (PROJECT_ROOT
               / "outputs/legacy/result/synth_batch/cube_6cm.npy")


# ---------- helpers copied from b0_lift.py (verified) ----------

def load_entry(rank, idx, npy_path):
    """Copied from b0_lift.py:load_entry."""
    path = npy_path if npy_path else str(DEFAULT_NPY)
    data = np.load(path, allow_pickle=True)
    if idx is not None:
        return idx, data[idx]
    order = sorted(range(len(data)), key=lambda i: data[i]["energy"])
    return order[rank], data[order[rank]]


def quat_from_euler_sxyz(rx, ry, rz):
    """Copied from b0_lift.py:quat_from_euler_sxyz. transforms3d 'sxyz' =
    scipy lowercase 'xyz' (extrinsic). Uppercase 'XYZ' is intrinsic and
    produces a different matrix — don't change this."""
    qxyzw = ScipyRot.from_euler("xyz", [rx, ry, rz]).as_quat()
    return float(qxyzw[3]), float(qxyzw[0]), float(qxyzw[1]), float(qxyzw[2])


def _smootherstep(t):
    """Copied. 6t^5 − 15t^4 + 10t^3. Zero velocity AND acceleration at
    endpoints → no jerk on phase transitions."""
    return 6 * t**5 - 15 * t**4 + 10 * t**3


# ---------- main ----------

def main():
    idx, entry = load_entry(args.rank, args.idx, args.npy)
    q = entry["qpos"]
    print(f"[c2_lift] rank={args.rank}  idx={idx}  energy={entry.get('energy', float('nan')):.3f}  "
          f"E_fc={entry.get('E_fc', float('nan')):.4f}  E_dis={entry.get('E_dis', float('nan')):.4f}")
    root_xyz = (q["WRJTx"], q["WRJTy"], q["WRJTz"] + args.cube_z_offset)
    quat = quat_from_euler_sxyz(q["WRJRx"], q["WRJRy"], q["WRJRz"])
    if args.cube_z_offset != 0.0:
        print(f"[cube_z_offset] cube and hand shifted up by "
              f"{args.cube_z_offset*1000:.1f}mm (matches synth levitate geometry)")
    print(f"[c2_lift] target xyz = {tuple(round(v,4) for v in root_xyz)}")
    print(f"[c2_lift] target quat (w,x,y,z) = {tuple(round(v,4) for v in quat)}")

    # ---------- sim + scene (copied from b0_lift.py, anchor logic removed) ----------
    sim = SimulationContext(SimulationCfg(dt=DT))
    if args.iso_view:
        _iso_t_z = (args.object_z_lower if args.object_z_lower is not None
                    else -args.cube_size / 2)
        sim.set_camera_view(eye=[0.55, 0.55, _iso_t_z + 0.35],
                            target=[0.0, 0.0, _iso_t_z])
    else:
        sim.set_camera_view(eye=[0.18, 0.18, 0.12], target=[0.0, 0.0, 0.03])
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0))

    obj_min_z = (args.object_z_lower if args.object_z_lower is not None
                 else -args.cube_size / 2)
    if args.visible_table:
        ground_z = obj_min_z - args.visible_table_thickness
    else:
        ground_z = obj_min_z  # cube bottom rests on ground (no drop)
    HI_FRIC = sim_utils.RigidBodyMaterialCfg(
        static_friction=args.friction, dynamic_friction=args.friction,
        restitution=0.0,
    )
    print(f"[friction] μ_set={args.friction:.2f}  "
          f"μ_eff ≈ {(args.friction + 0.5) / 2:.2f}")
    gp_cfg = sim_utils.GroundPlaneCfg(physics_material=HI_FRIC)
    gp_cfg.func("/World/groundPlane", gp_cfg, translation=(0.0, 0.0, ground_z))
    print(f"[scene] ground_z={ground_z:.4f}m (cube rests on table, no anchor)")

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
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.65, 0.50, 0.35)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, table_center_z)),
        )
        visible_table = RigidObject(table_cfg)
        print(f"[scene] visible_table top={obj_min_z:.4f}m")

    hand_cfg = DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right")
    hand_cfg.init_state = _ArtCfg.InitialStateCfg(
        pos=hand_cfg.init_state.pos, rot=hand_cfg.init_state.rot,
        joint_pos={}, joint_vel={},
    )
    if args.damping is not None:
        for grp_cfg in hand_cfg.actuators.values():
            grp_cfg.damping = float(args.damping)
        print(f"[override] actuator damping = {args.damping}")
    hand = Articulation(hand_cfg)

    if args.deformable_cube:
        # FEM soft-body cube. Mechanically tests whether a contact patch
        # (formed by cube deformation around rigid tips) provides a yaw
        # friction torque arm that suppresses the 15–39° yaw settle seen
        # on all rigid opposition pinches. Tip-as-deformable would be the
        # production model but requires custom PhysxPhysicsAttachment USD
        # patching (out of IsaacLab's default API) — see project notes.
        deform_mat = DeformableBodyMaterialCfg(
            youngs_modulus=args.cube_youngs_modulus,    # 2e6 Pa = Shore A 50
            poissons_ratio=args.cube_poissons_ratio,    # 0.45
            dynamic_friction=args.friction,
            damping_scale=1.0,
            elasticity_damping=0.005,
        )
        cube_cfg = DeformableObjectCfg(
            prim_path="/World/cube",
            spawn=sim_utils.MeshCuboidCfg(
                size=(args.cube_size,) * 3,
                deformable_props=DeformableBodyPropertiesCfg(
                    self_collision=False,
                    solver_position_iteration_count=20,
                    rest_offset=0.001,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                physics_material=deform_mat,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.1, 0.7, 0.1)),
            ),
            init_state=DeformableObjectCfg.InitialStateCfg(
                pos=(0.0, 0.0, args.cube_z_offset)),
        )
        cube = DeformableObject(cube_cfg)
        print(f"[scene] DEFORMABLE cube E={args.cube_youngs_modulus:.1e} Pa, "
              f"ν={args.cube_poissons_ratio}")
    elif args.object_usd:
        cube_cfg = RigidObjectCfg(
            prim_path="/World/cube",
            spawn=sim_utils.UsdFileCfg(
                usd_path=args.object_usd,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, args.cube_z_offset)),
        )
        print(f"[scene] object USD: {args.object_usd}")
        cube = RigidObject(cube_cfg)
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
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, args.cube_z_offset)),
        )
        cube = RigidObject(cube_cfg)

    # 4-view + record cameras (copied from b0)
    for i in range(4):
        sim_utils.create_prim(f"/World/Cam_{i}", "Xform")
    cam_cfg = CameraCfg(
        prim_path="/World/Cam_[0-9]+/Sensor",
        update_period=0, height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0)),
    )
    camera = Camera(cfg=cam_cfg)
    record_camera = None
    if args.record_mp4:
        sim_utils.create_prim("/World/Cam_record", "Xform")
        rec_cam_cfg = CameraCfg(
            prim_path="/World/Cam_record/Sensor",
            update_period=0, height=720, width=1080, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.01, 100.0)),
        )
        record_camera = Camera(cfg=rec_cam_cfg)

    sim.reset()
    device = hand.device

    target = torch.tensor([[0.05, 0.0, 0.05]], device=device).expand(4, 3)
    cam_positions = torch.tensor([
        [+0.35, 0.0, 0.05],   # front +X
        [0.05, +0.35, 0.05],  # side  +Y
        [0.05, 0.0, +0.40],   # top   +Z
        [+0.30, +0.30, +0.30],  # iso
    ], device=device)
    camera.set_world_poses_from_view(cam_positions, target)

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

    # ---------- joint targets ----------
    j_target = torch.zeros_like(hand.data.default_joint_pos)
    for i, name in enumerate(hand.joint_names):
        j_target[0, i] = float(q.get(name, 0.0))
    j_open = torch.zeros_like(j_target)

    # ---------- waypoint geometry (§5 + §8) ----------
    # approach_axis_w: world direction the palm faces toward the object.
    # TODO §8: derive from quat × PALM_LOCAL_APPROACH once palm-frame
    # convention is locked in (see GraspQP wrist frame check). For now:
    # top-down (+Z above) — same as b0 --approach_dz assumption.
    approach_axis_w = np.array([0.0, 0.0, 1.0])
    target_xyz = np.array(root_xyz, dtype=float)
    pregrasp_xyz = target_xyz + approach_axis_w * args.standoff
    spawn_xyz = pregrasp_xyz + np.array([0.0, 0.0, 0.05])  # 5cm above pre-grasp

    print(f"[waypoints] spawn={tuple(round(v,4) for v in spawn_xyz)}")
    print(f"[waypoints] pre-grasp={tuple(round(v,4) for v in pregrasp_xyz)}")
    print(f"[waypoints] target={tuple(round(v,4) for v in target_xyz)}")

    # Initial spawn pose: hand at spawn_xyz with synth quat, fingers open.
    # Cube on table at world origin (free body — no anchor).
    spawn_pose = torch.tensor(
        [[spawn_xyz[0], spawn_xyz[1], spawn_xyz[2],
          quat[0], quat[1], quat[2], quat[3]]],
        device=device, dtype=torch.float)
    hand.write_root_pose_to_sim(spawn_pose)
    hand.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    hand.write_joint_state_to_sim(j_open.clone(), hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(j_open.clone())
    hand.write_data_to_sim()
    if args.deformable_cube:
        # Deformable: rest nodal positions already at spawn pos; just zero
        # nodal velocities and let physx settle. No root pose write needed
        # (would not match deformable's nodal representation anyway).
        n_nodes = cube.data.nodal_pos_w.shape[1]
        cube.write_nodal_velocity_to_sim(
            torch.zeros((1, n_nodes, 3), device=device, dtype=torch.float))
    else:
        cube.write_root_pose_to_sim(torch.tensor(
            [[0, 0, args.cube_z_offset, 1, 0, 0, 0]], device=device, dtype=torch.float))
        cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float))
    cube.write_data_to_sim()

    sim.step(); hand.update(DT); cube.update(DT)

    # ---------- contact mask: copied from b0 B1 block ----------
    finger_labels = ["thumb", "index", "middle", "ring", "pinky"]
    import json as _json
    _cand_path = PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"
    with open(_cand_path) as _f:
        _cands_json = _json.load(_f)
    _idx_to_link = []
    _idx_to_local = []
    for _link, _pts in _cands_json.items():
        _idx_to_link.extend([_link] * len(_pts))
        _idx_to_local.extend(_pts)

    def _finger_idx_of(link_name):
        if (link_name.startswith("rl_dg_") and len(link_name) > 6
                and link_name[6].isdigit()):
            f = int(link_name[6])
            if 1 <= f <= 5:
                return f - 1
        return None

    cpi = list(entry["contact_point_indices"])
    contact_set: set = set()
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

    # ---------- URDF limits + URDF_CURL_SIGN: copied from b0 curl block ----------
    import xml.etree.ElementTree as _ET
    _urdf = _ET.parse(str(
        PROJECT_ROOT / "assets/hands/dg5fm/urdf/dg5f_right_primitive.urdf"))
    _joint_meta = {}
    for _j in _urdf.findall("joint"):
        if _j.attrib.get("type") not in ("revolute", "continuous"):
            continue
        _name = _j.attrib["name"]
        _lim = _j.find("limit")
        _lo = float(_lim.attrib["lower"]) if _lim is not None and "lower" in _lim.attrib else None
        _hi = float(_lim.attrib["upper"]) if _lim is not None and "upper" in _lim.attrib else None
        _joint_meta[_name] = {"lower": _lo, "upper": _hi}

    def _urdf_curl_for(joint_name):
        meta = _joint_meta.get(joint_name)
        if meta is None:
            return +1
        lo, hi = meta["lower"], meta["upper"]
        if lo is None or hi is None:
            return +1
        tol = 1e-3
        if abs(lo) < tol and hi > tol:
            return +1
        if abs(hi) < tol and lo < -tol:
            return -1
        return +1  # symmetric → convention +q = curl-in

    EFFORT_JOINTS = [f"rj_dg_{F}_{J}" for F in (1, 2, 3, 4, 5) for J in (2, 3, 4)]
    URDF_CURL_SIGN = {jn: _urdf_curl_for(jn) for jn in EFFORT_JOINTS}

    # ---------- q_grip = j_target + curl × δ on contact joints ----------
    # Finger group → effort_joints mapping (matches FINGER_FLEX_BY in b0).
    FINGER_TO_JOINTS = {
        0: ["rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4"],  # thumb
        1: ["rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4"],
        2: ["rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4"],
        3: ["rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4"],
        4: ["rj_dg_5_2", "rj_dg_5_3", "rj_dg_5_4"],
    }
    contact_joint_names = []
    for f in sorted(contact_set):
        for jn in FINGER_TO_JOINTS[f]:
            if jn in hand.joint_names:
                contact_joint_names.append(jn)
    contact_joint_ids = [hand.joint_names.index(jn) for jn in contact_joint_names]

    q_grip = j_target.clone()
    for jn in contact_joint_names:
        i = hand.joint_names.index(jn)
        q_grip[0, i] = j_target[0, i] + URDF_CURL_SIGN[jn] * args.grip_offset
    print(f"[grip] contact joints ({len(contact_joint_names)}): {contact_joint_names}")
    print(f"[grip] grip_offset δ = {args.grip_offset:.3f} rad on each contact joint "
          f"(direction = URDF curl)")

    # ---------- B1 stiffness + torque ceiling overrides (§4.2) ----------
    if args.contact_pd_kp is not None and contact_joint_ids:
        new_kp = torch.full((1, len(contact_joint_ids)), float(args.contact_pd_kp),
                            device=hand.device, dtype=torch.float)
        hand.write_joint_stiffness_to_sim(new_kp, joint_ids=contact_joint_ids)
        print(f"[contact_pd_kp] Kp = {args.contact_pd_kp} on contact joints "
              f"(non-contact joints keep env default 20)")

    effort_limit_sim = args.motor_torque_max * args.torque_margin
    if contact_joint_ids:
        new_eff = torch.full((1, len(contact_joint_ids)), float(effort_limit_sim),
                             device=hand.device, dtype=torch.float)
        hand.write_joint_effort_limit_to_sim(new_eff, joint_ids=contact_joint_ids)
    print(f"[torque ceiling] effort_limit_sim = motor_torque_max({args.motor_torque_max}) "
          f"× margin({args.torque_margin}) = {effort_limit_sim:.2f} Nm on contact joints")
    print(f"[grip estimate] τ_ss ≈ Kp · δ = "
          f"{(args.contact_pd_kp if args.contact_pd_kp is not None else 20.0) * args.grip_offset:.2f} Nm "
          f"(clipped at {effort_limit_sim:.2f})")

    # ---------- step() — anchor-free (cube is FREE BODY throughout) ----------
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)
    target_mount = list(spawn_xyz)

    def step(label):
        # Mount kinematic anchor — same as b0. Cube is FREE (no write).
        pose = torch.tensor([[target_mount[0], target_mount[1], target_mount[2],
                              quat[0], quat[1], quat[2], quat[3]]],
                            device=device, dtype=torch.float)
        hand.write_root_pose_to_sim(pose)
        hand.write_root_velocity_to_sim(zero_root_vel)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)
        if record_writer is not None:
            record_step_count[0] += 1
            if record_step_count[0] % record_every == 0:
                record_camera.update(DT)
                rgb = record_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
                if rgb.dtype != "uint8":
                    rgb = (rgb.clip(0, 1) * 255).astype("uint8") if rgb.max() <= 1.0 \
                          else rgb.astype("uint8")
                record_writer.append_data(rgb)
        if args.joint_clamp:
            jp = hand.data.joint_pos.clone()
            jv = hand.data.joint_vel.clone()
            lower = hand.data.joint_pos_limits[..., 0]
            upper = hand.data.joint_pos_limits[..., 1]
            jp_clamped = torch.clamp(jp, lower, upper)
            clamped_mask = (jp_clamped != jp)
            jv_new = torch.where(clamped_mask, torch.zeros_like(jv), jv)
            if clamped_mask.any():
                hand.write_joint_state_to_sim(jp_clamped, jv_new)

    # ---------- recording helpers: copied from b0 ----------
    log = []
    rot_log = []
    sat_log = {"max_abs_tau": 0.0, "n_clipped_steps": 0, "phase": ""}

    def _cube_avg_quat():
        """Single quaternion summarizing cube orientation.
        Rigid: native root_quat_w. Deformable: average sim_element_quat_w
        (sign-aligned to first element to avoid double-cover cancellation).
        """
        if args.deformable_cube:
            q = cube.data.sim_element_quat_w[0].cpu().numpy()  # (N_tet, 4) (w,x,y,z)
            ref = q[0]
            dots = q @ ref
            signs = np.where(dots < 0, -1.0, 1.0)[:, None]
            q_aligned = q * signs
            qm = q_aligned.mean(axis=0)
            n = float(np.linalg.norm(qm))
            return qm / n if n > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])
        return cube.data.root_quat_w[0].cpu().numpy()

    def cube_angle_deg():
        qq = _cube_avg_quat()
        w = float(abs(qq[0]))
        w = max(min(w, 1.0), -1.0)
        return float(np.degrees(2 * np.arccos(w)))

    def cube_rot_axis():
        qq = _cube_avg_quat()
        v = qq[1:]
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
        h, w = imgs.shape[1], imgs.shape[2]
        canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
        for k in range(4):
            r, c = k // 2, k % 2
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = imgs[k]
        Image.fromarray(canvas).save(filename)
        print(f"  saved {filename}")

    def track_saturation(phase_label):
        try:
            tau = hand.data.applied_torque[0].cpu().numpy()
            mtau = float(np.abs(tau).max())
            if mtau > sat_log["max_abs_tau"]:
                sat_log["max_abs_tau"] = mtau
                sat_log["phase"] = phase_label
            if mtau >= effort_limit_sim - 0.01:
                sat_log["n_clipped_steps"] += 1
        except (AttributeError, RuntimeError):
            pass

    # Contact timing diagnostic (2026-05-30) — per-step per-finger gap to
    # cube surface during Phase 2 (advance+close) + Phase 3 (squeeze), plus
    # cube angle, to test the "non-simultaneous contact pushes cube" hypothesis.
    contact_timing_log = []
    # _tip links collapse into _4 distal in PhysX (fixed joint). Provide a
    # redirect: each _tip link → (_4 body, offset of tip origin in _4 frame).
    # Offsets are from URDF rj_dg_*_tip joint origins (b0_lift.py spawn debug).
    _TIP_TO_DISTAL_OFFSET = {
        "rl_dg_1_tip": ("rl_dg_1_4", np.array([0.0, 0.0363, 0.0])),
        "rl_dg_2_tip": ("rl_dg_2_4", np.array([0.0, 0.0, 0.0255])),
        "rl_dg_3_tip": ("rl_dg_3_4", np.array([0.0, 0.0, 0.0255])),
        "rl_dg_4_tip": ("rl_dg_4_4", np.array([0.0, 0.0, 0.0255])),
        "rl_dg_5_tip": ("rl_dg_5_4", np.array([0.0, 0.0, 0.0363])),
    }

    # Per-finger contact reference points: use the entry's contact_point_indices
    # (the synth-chosen contact location on each contact finger).
    finger_ref = {}  # f → (sim_body_name, local_xyz_in_sim_body)
    for cand_idx in cpi:
        link = _idx_to_link[int(cand_idx)]
        f = _finger_idx_of(link)
        if f is None or f in finger_ref:
            continue
        local = np.array(_idx_to_local[int(cand_idx)], dtype=float)
        if link in _TIP_TO_DISTAL_OFFSET:
            sim_body, off = _TIP_TO_DISTAL_OFFSET[link]
            local = local + off
        else:
            sim_body = link
        if sim_body in hand.body_names:
            finger_ref[f] = (sim_body, local)

    CUBE_HALF = args.cube_size / 2.0

    def _quat_apply_np(qwxyz, v):
        qw, qx, qy, qz = qwxyz
        qv = np.array([qx, qy, qz])
        t = 2.0 * np.cross(qv, v)
        return v + qw * t + np.cross(qv, t)

    def _contact_world_pos(f):
        sim_body, local = finger_ref[f]
        bid = hand.body_names.index(sim_body)
        bp = hand.data.body_pos_w[0, bid].cpu().numpy()
        bq = hand.data.body_quat_w[0, bid].cpu().numpy()
        return bp + _quat_apply_np(bq, local)

    def _gap_to_cube(world):
        clamped = np.clip(world, -CUBE_HALF, +CUBE_HALF)
        return float(np.linalg.norm(world - clamped))

    def log_contact_timing(t, phase):
        gaps = {}
        for f in finger_ref:
            try:
                gaps[f] = _gap_to_cube(_contact_world_pos(f))
            except (KeyError, ValueError):
                gaps[f] = float('nan')
        contact_timing_log.append({
            "t": t, "phase": phase,
            "cube_angle": cube_angle_deg(),
            **{f"gap_{finger_labels[f][0].upper()}": gaps[f] for f in gaps},
        })

    # ====================================================================
    # Phase 0 settle — cube falls onto table; hand holds spawn, fingers open
    # ====================================================================
    n_settle = int(args.n_settle_sec / DT)
    print(f"\n[Phase 0 settle] {n_settle} steps — cube rests on table under gravity")
    hand.set_joint_position_target(j_open.clone())
    for _ in range(n_settle):
        step("settle")
    record("settle_end", n_settle * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p0_settle.png"))

    # ====================================================================
    # Phase 1 approach — mount spawn → pre-grasp (fingers still open)
    # ====================================================================
    n_approach = int(args.n_approach_sec / DT)
    print(f"[Phase 1 approach] {n_approach} steps — spawn → pre-grasp "
          f"(mount Δz = {(pregrasp_xyz[2] - spawn_xyz[2])*1000:+.1f} mm)")
    for i in range(n_approach):
        s = _smootherstep((i + 1) / n_approach)
        for k in range(3):
            target_mount[k] = spawn_xyz[k] + (pregrasp_xyz[k] - spawn_xyz[k]) * s
        step("approach")
    record("approach_end", (n_settle + n_approach) * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p1_pregrasp.png"))

    # ====================================================================
    # Phase 2 advance+close — wrist parks first (n_advance < n_close); the
    # back-loaded smootherstep on the finger close puts most of the closing
    # motion AFTER the wrist has stopped — "still palm, fingers close".
    # ====================================================================
    # Parse --finger_delay → per-finger delay (sec). Phase 2 close phase
    # length is extended by max(delays) so the slowest finger still reaches
    # j_target by the end. Each finger interpolates with its own smootherstep
    # over (t - delay_f) / n_close_sec → all finish at t = n_close_sec + delay_f.
    FINGER_NAME_TO_IDX = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}
    finger_delays = {f: 0.0 for f in range(5)}
    if args.finger_delay:
        for kv in args.finger_delay.split(","):
            k, v = kv.split("=")
            k = k.strip()
            if k not in FINGER_NAME_TO_IDX:
                raise ValueError(f"unknown finger in --finger_delay: {k}")
            finger_delays[FINGER_NAME_TO_IDX[k]] = float(v)
    max_delay = max(finger_delays.values())
    n_close = int((args.n_close_sec + max_delay) / DT)
    n_advance = int(args.n_advance_sec / DT)
    if max_delay > 0:
        print(f"[finger_delay] " + ", ".join(
            f"{finger_labels[f]}={finger_delays[f]*1000:.0f}ms"
            for f in range(5) if finger_delays[f] > 0))
        print(f"  → close phase extended {args.n_close_sec:.2f}s → "
              f"{(args.n_close_sec + max_delay):.2f}s ({n_close} steps)")
    # Per-finger flex joints (j2/j3/j4 only — knuckle j1 follows global s_f
    # so abduction completes by end of close regardless of delay).
    FINGER_FLEX_JOINTS = {
        f: [f"rj_dg_{f+1}_{J}" for J in (2, 3, 4)] for f in range(5)
    }
    finger_flex_jids = {f: [hand.joint_names.index(jn)
                            for jn in FINGER_FLEX_JOINTS[f]
                            if jn in hand.joint_names]
                        for f in range(5)}
    print(f"[Phase 2 advance+close] mount steps={n_advance} (parks first) | "
          f"finger steps={n_close}")
    # Per-finger freeze state for --precontact_align. Key = finger idx,
    # value = frozen joint positions (full hand-joint tensor) captured at
    # the step where gap < precontact_gap. Freeze applies ONLY to flex
    # joints (FINGER_TO_JOINTS = j2/j3/j4). Knuckle abduction (j1) keeps
    # following the normal open→target interpolation — otherwise freezing
    # j1 at its mid-interpolation value forces Phase 3 to drive j1 from
    # that frozen value back to j_target[j1] in 0.6s, which can saturate
    # the knuckle effort limit (saw -7.5 Nm on rj_dg_2_1 in early test).
    finger_frozen_q = {f: None for f in finger_ref} if args.precontact_align else {}
    finger_frozen_t = {}  # for diagnostic print

    def _apply_freeze(target_tensor):
        for f, qf in finger_frozen_q.items():
            if qf is None:
                continue
            for jn in FINGER_TO_JOINTS[f]:
                if jn in hand.joint_names:
                    jid = hand.joint_names.index(jn)
                    target_tensor[0, jid] = qf[jid]
        return target_tensor

    if args.precontact_align:
        print(f"[precontact_align] enabled — per-finger freeze at gap < "
              f"{args.precontact_gap*1000:.1f}mm. Phase 3 squeeze will start "
              f"from frozen pose.")

    last_commanded_target = j_open.clone()
    for i in range(n_close):
        t_elapsed = (i + 1) * DT  # within Phase 2 close
        # Default (no delay): scalar smootherstep over extended close length.
        # This drives knuckle (j1) joints and any finger with delay=0.
        s_f_default = _smootherstep(min(1.0, t_elapsed / (args.n_close_sec + max_delay)))
        finger_target = j_open * (1 - s_f_default) + j_target * s_f_default

        # Per-finger flex-joint override: shift start by finger's delay,
        # interpolate over n_close_sec (NOT the extended length) so all
        # fingers spend the same duration in motion — just staggered starts.
        if max_delay > 0:
            for f in range(5):
                delay = finger_delays[f]
                s_f = _smootherstep(min(1.0,
                                        max(0.0, (t_elapsed - delay) / args.n_close_sec)))
                for jid in finger_flex_jids[f]:
                    finger_target[0, jid] = (j_open[0, jid] * (1 - s_f)
                                              + j_target[0, jid] * s_f)

        if args.precontact_align:
            for f in finger_frozen_q:
                if finger_frozen_q[f] is not None:
                    continue
                try:
                    gap = _gap_to_cube(_contact_world_pos(f))
                except (KeyError, ValueError):
                    continue
                if gap < args.precontact_gap:
                    finger_frozen_q[f] = hand.data.joint_pos[0].clone()
                    t_now = (n_settle + n_approach + i + 1) * DT
                    finger_frozen_t[f] = t_now
                    print(f"  [precontact] {finger_labels[f]:<7} frozen "
                          f"at t={t_now:.3f}s  gap={gap*1000:.2f}mm")
            finger_target = _apply_freeze(finger_target)

        s_w = _smootherstep(min((i + 1) / n_advance, 1.0))
        for k in range(3):
            target_mount[k] = pregrasp_xyz[k] + (target_xyz[k] - pregrasp_xyz[k]) * s_w
        hand.set_joint_position_target(finger_target)
        step("advance_close")
        log_contact_timing((n_settle + n_approach + i + 1) * DT, "close")
        last_commanded_target = finger_target.clone()
    t_base = (n_settle + n_approach + n_close)
    record("close_end", t_base * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p2_close.png"))

    if args.precontact_align:
        n_frozen = sum(1 for v in finger_frozen_q.values() if v is not None)
        print(f"[precontact_align] {n_frozen}/{len(finger_frozen_q)} fingers "
              f"frozen by end of Phase 2")
        for f, qf in finger_frozen_q.items():
            if qf is None:
                try:
                    g_end = _gap_to_cube(_contact_world_pos(f))
                    print(f"  {finger_labels[f]:<7} NOT frozen — "
                          f"end-of-close gap = {g_end*1000:.2f}mm")
                except (KeyError, ValueError):
                    print(f"  {finger_labels[f]:<7} NOT frozen — gap read failed")

    # ====================================================================
    # Phase 3 squeeze — finger target slides j_target → q_grip
    # (contact joints curl-in by grip_offset; PD position error → squeeze τ)
    # ====================================================================
    n_squeeze = int(args.n_squeeze_sec / DT)
    # With --precontact_align, Phase 3 starts from the last commanded pose
    # (= per-finger frozen for fingers that reached pre-contact, = j_target
    # for fingers that didn't). All fingers then move SYNCHRONOUSLY to q_grip
    # over n_squeeze_sec, so the final ~2mm to contact happens simultaneously.
    # Without the flag: legacy behavior (start from j_target).
    squeeze_start = (last_commanded_target if args.precontact_align
                     else j_target)
    print(f"[Phase 3 squeeze] {n_squeeze} steps — finger target "
          f"{'frozen pose' if args.precontact_align else 'j_target'} → "
          f"q_grip (δ={args.grip_offset:.3f} rad inward)")
    for i in range(n_squeeze):
        s = _smootherstep((i + 1) / n_squeeze)
        target = squeeze_start * (1 - s) + q_grip * s
        hand.set_joint_position_target(target)
        step("squeeze")
        track_saturation(f"squeeze_t={(t_base + i + 1) * DT:.2f}s")
        log_contact_timing((t_base + i + 1) * DT, "squeeze")
    t_base += n_squeeze
    record("squeeze_end", t_base * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p3_grip.png"))

    # ====================================================================
    # Phase 4 hold — q_grip steady, mount fixed, gravity is the load
    # ====================================================================
    n_hold = int(args.n_hold_sec / DT)
    print(f"[Phase 4 hold] {n_hold} steps — verify grip stability under gravity")
    hand.set_joint_position_target(q_grip)
    for i in range(n_hold):
        step("hold")
        record_rot((t_base + i + 1) * DT, "hold")
        track_saturation(f"hold_t={(t_base + i + 1) * DT:.2f}s")
    t_base += n_hold
    record("hold_end", t_base * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p4_hold.png"))

    # ====================================================================
    # Phase 5 lift — mount Z rises smoothly; cube must follow via friction
    # ====================================================================
    n_lift = int(args.n_lift_sec / DT)
    start_z = target_mount[2]
    print(f"[Phase 5 lift] {n_lift} steps — mount +Z by {args.lift_dz*1000:.0f}mm")
    hand.set_joint_position_target(q_grip)
    for i in range(n_lift):
        s = _smootherstep((i + 1) / n_lift)
        target_mount[2] = start_z + args.lift_dz * s
        step("lift")
        record_rot((t_base + i + 1) * DT, "lift")
        track_saturation(f"lift_t={(t_base + i + 1) * DT:.2f}s")
        if (i + 1) % 60 == 0:
            cp = cube.data.root_pos_w[0].cpu().tolist()
            print(f"    lift t={(t_base+i+1)*DT:.2f}s  mount_z={target_mount[2]:.3f}  "
                  f"cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
                  f"angle={cube_angle_deg():5.1f}deg")
    t_base += n_lift
    record("lift_end", t_base * DT)
    capture(str(OUT_DIR / f"{args.tag}_scene_p5_lift_top.png"))

    # ====================================================================
    # FINAL metrics (same interface as b0_lift.py)
    # ====================================================================
    rp_end = hand.data.root_pos_w[0].cpu().tolist()
    cp_end = cube.data.root_pos_w[0].cpu().tolist()
    # mount/cube rise is measured RELATIVE TO PHASE 5 LIFT START (hold_end),
    # not Phase 0 settle. Settle has mount at spawn (~10cm above target);
    # comparing against settle would make mount_rise show the WHOLE
    # descend+lift cycle (= negative since lift_dz < approach height). What
    # SETTINGS calls "cube rose" / "follow ratio" is the lift-phase response.
    hold_end_cube_z = next((r["cube_z"] for r in log if r["phase"] == "hold_end"), 0.0)
    hold_end_mount_z = next((r["mount_z"] for r in log if r["phase"] == "hold_end"),
                             float(target_xyz[2]))
    cube_rise_dz = cp_end[2] - hold_end_cube_z
    mount_rise_dz = rp_end[2] - hold_end_mount_z
    cube_lateral = (cp_end[0] ** 2 + cp_end[1] ** 2) ** 0.5

    print()
    print("=" * 60)
    print("FINAL")
    print("=" * 60)
    print(f"mount lifted    : {mount_rise_dz*1000:+.1f} mm in Z "
          f"(target ~{args.lift_dz*1000:.0f} mm + approach)")

    try:
        appl = hand.data.applied_torque[0].cpu().numpy()
        print("\nPer-joint applied torque (Nm) at end of hold/lift "
              "(= τ source for grip):")
        for i, n in enumerate(hand.joint_names):
            if n in contact_joint_names or abs(float(appl[i])) > 1e-3:
                in_contact = " [contact]" if n in contact_joint_names else ""
                print(f"  {n:<14}  applied_τ={float(appl[i]):+.3f}{in_contact}")
    except (AttributeError, RuntimeError) as e:
        print(f"[warn] could not read applied_torque: {e}")

    print()
    print(f"lift saturation : max|τ| during squeeze+hold+lift = "
          f"{sat_log['max_abs_tau']:.2f} Nm "
          f"(effort_limit_sim = {effort_limit_sim:.2f})  "
          f"clipped steps = {sat_log['n_clipped_steps']}")
    if sat_log["n_clipped_steps"] > 0:
        print(f"  ★ SATURATED: grip is at effort_limit ceiling. "
              f"grip_offset is a dead knob — tune Kp or motor_torque_max×margin.")
    else:
        print(f"  ★ UNSATURATED: τ_ss = Kp·δ regime; grip_offset and Kp "
              f"are both live knobs.")

    if rot_log:
        angles = np.array([r["angle_deg"] for r in rot_log])
        positions = np.array([[r["x"], r["y"], r["z"]] for r in rot_log])
        max_ang = float(angles.max())
        max_ang_idx = int(angles.argmax())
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
    print(f"cube rose       : {cube_rise_dz*1000:+.1f} mm in Z "
          f"(from hold_end z={hold_end_cube_z*1000:+.1f} to final z={cp_end[2]*1000:+.1f} mm)")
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

    if args.gui:
        print("\n[gui] lift complete — hold final state. Close window to exit.")
        while simulation_app.is_running():
            pose_final = torch.tensor([[target_mount[0], target_mount[1], target_mount[2],
                                        quat[0], quat[1], quat[2], quat[3]]],
                                      device=device, dtype=torch.float)
            hand.write_root_pose_to_sim(pose_final)
            hand.write_root_velocity_to_sim(zero_root_vel)
            hand.set_joint_position_target(q_grip)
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
    ax.set_title(f"C2 lift — rank={args.rank} idx={idx}  "
                 f"follow={follow_ratio*100:.0f}%  "
                 f"τ_max={sat_log['max_abs_tau']:.2f}/{effort_limit_sim:.1f}Nm")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{args.tag}_trajectory.png", dpi=120)
    print(f"trajectory plot: {OUT_DIR / f'{args.tag}_trajectory.png'}")

    import pickle as _pickle
    rotlog_path = OUT_DIR / f"{args.tag}_rotlog.pkl"
    with open(rotlog_path, "wb") as f:
        _pickle.dump(rot_log, f)
    print(f"rot_log pickle: {rotlog_path}", flush=True)

    # Contact timing diagnostic — first-contact per finger + rotation onset.
    if contact_timing_log:
        print()
        print("=" * 60)
        print("CONTACT TIMING (Phase 2 close + Phase 3 squeeze)")
        print("=" * 60)
        CONTACT_TH = 0.001  # m (1 mm). distance from pulp center to cube AABB.
        per_finger_first = {}
        rotation_first = None
        for row in contact_timing_log:
            for f in finger_ref:
                key = f"gap_{finger_labels[f][0].upper()}"
                if key in row and row[key] < CONTACT_TH and f not in per_finger_first:
                    per_finger_first[f] = row
            if rotation_first is None and row["cube_angle"] > 1.0:
                rotation_first = row
        for f in sorted(finger_ref):
            label = finger_labels[f]
            r = per_finger_first.get(f)
            if r is None:
                min_g = min(rr.get(f"gap_{label[0].upper()}", float("inf"))
                            for rr in contact_timing_log)
                print(f"  {label:<7} no contact in Phase 2-3 window. "
                      f"min gap = {min_g*1000:.2f} mm")
            else:
                print(f"  {label:<7} FIRST contact at t={r['t']:.3f}s "
                      f"({r['phase']}), cube_angle={r['cube_angle']:.2f}°, "
                      f"gap was crossing < {CONTACT_TH*1000:.1f} mm")
        if rotation_first is None:
            max_ang = max(rr["cube_angle"] for rr in contact_timing_log)
            print(f"  cube rotation: no onset > 1° in Phase 2-3 "
                  f"(max in window = {max_ang:.2f}°)")
        else:
            print(f"  cube rotation onset (>1°): t={rotation_first['t']:.3f}s "
                  f"({rotation_first['phase']}), cube_angle={rotation_first['cube_angle']:.2f}°")
        # Time gap between first finger contact and subsequent
        if per_finger_first:
            ts = sorted([(r["t"], finger_labels[f])
                          for f, r in per_finger_first.items()])
            print()
            print("  Per-finger first-contact ordering:")
            for t, label in ts:
                print(f"    t={t:.3f}s  {label}")
            if len(ts) > 1:
                spread_ms = (ts[-1][0] - ts[0][0]) * 1000
                print(f"  → first-to-last spread = {spread_ms:.1f} ms "
                      f"({'simultaneous' if spread_ms < 50 else 'NON-simultaneous'} "
                      f"per <50 ms heuristic)")
        # Save the full log for offline plotting
        ct_path = OUT_DIR / f"{args.tag}_contact_timing.pkl"
        with open(ct_path, "wb") as f:
            _pickle.dump(contact_timing_log, f)
        print(f"  contact_timing pickle: {ct_path}", flush=True)

    if record_writer is not None:
        record_writer.close()
        print(f"[record] saved {OUT_DIR / f'{args.tag}_record.mp4'}", flush=True)

    print("[done] headless run finished; bypassing close() to avoid replicator hang",
          flush=True)
    import os
    os._exit(0)


if __name__ == "__main__":
    # SIGTERM handler — external `timeout`/parent-sent SIGTERM normally never
    # reaches Python's try/except (Isaac's C++ threads hang on shutdown). This
    # handler converts the signal into an immediate os._exit so the process
    # terminates cleanly instead of becoming a GPU-memory-holding zombie.
    import signal as _signal
    import os as _os_signal
    _signal.signal(_signal.SIGTERM, lambda *_: _os_signal._exit(143))
    try:
        main()
    except BaseException:
        import traceback as _tb
        import sys as _sys
        import os as _os
        _tb.print_exc()
        _sys.stderr.flush()
        _os._exit(1)
