"""Import a SeqMultiGrasp grasp pose into IsaacLab and verify it.

Reads `<run>/results/cube_success.npy` and spawns DG-5F-M + cube so the
grasp pose lands exactly as it was synthesised. Then optionally lifts the
mount to test whether the cube comes along (Stage 1 sanity check).

Frames (important):
  Synthesis frame: cube at origin, hand pose given as
    WRJTx/y/z  -> palm (= renamed `base_link` = `rl_dg_palm`) position
    WRJRx/y/z  -> palm Euler sxyz
  DG-5F-M has fixed joints mount -> base (+0.004 Z) -> palm (+0.0698 Z),
  so palm = mount * Trans(0, 0, +0.0738), no rotation. Inversely
    mount_world = palm_world + palm_rot @ (0, 0, -0.0738)
  Cube in SeqMultiGrasp meshdata is 4.2 cm (half-extent 0.021), so we
  spawn a 4.2 cm cube here too — otherwise the grasp won't match.

Usage:
  python scripts/06_import_grasp.py --run stage1_dg5fm_relaxed \\
      --grasp_idx 0 --lift --headless
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default="stage1_dg5fm_relaxed",
                    help="experiment name under third_party/SeqMultiGrasp/data/experiments/")
parser.add_argument("--grasp_idx", type=int, default=0,
                    help="index into cube_success.npy")
parser.add_argument("--lift", action="store_true",
                    help="after settle, lift mount +0.30 m and check cube z")
parser.add_argument("--cube_z_world", type=float, default=0.021,
                    help="world z of cube center (4.2 cm cube on ground => 0.021)")
parser.add_argument("--pregrasp_ratio", type=float, default=0.4,
                    help="pre-grasp finger curl = closure * ratio (0 = open, 1 = closed)")
parser.add_argument("--static", action="store_true",
                    help="spawn directly at closure pose (skips dynamic closure)")
parser.add_argument("--json", default=None,
                    help="load a single grasp entry from this JSON file (e.g. outputs/best_entries/*.json) instead of --run/--grasp_idx")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_NPY = (PROJECT_ROOT / "third_party/SeqMultiGrasp/data/experiments"
             / args.run / "results/cube_success.npy")

# Mount -> palm static offset (rj_dg_base + rj_dg_palm fixed joints, no rot).
MOUNT_TO_PALM_LOCAL = np.array([0.0, 0.0, 0.0738])

# Synthesis cube is 4.2 cm (extents 0.042); spawn the same size.
CUBE_HALF = 0.021
CUBE_SIZE = (2 * CUBE_HALF, 2 * CUBE_HALF, 2 * CUBE_HALF)

DT = 1.0 / 120.0
N_SETTLE = int(0.5 / DT)
N_CLOSURE = int(1.0 / DT)
N_HOLD = int(0.5 / DT)
N_LIFT = int(1.0 / DT)
LIFT_DZ = 0.30


def load_grasp(idx: int) -> dict:
    arr = np.load(GRASP_NPY, allow_pickle=True)
    if idx >= len(arr):
        raise IndexError(f"grasp_idx={idx} but only {len(arr)} grasps in {GRASP_NPY}")
    return arr[idx]


def compute_mount_pose(qpos: dict, cube_pos_world: np.ndarray):
    """Synthesis frame -> world: cube at origin in synth, at cube_pos_world here.
    Returns (mount_pos_world, mount_quat_wxyz)."""
    palm_pos_synth = np.array([qpos["WRJTx"], qpos["WRJTy"], qpos["WRJTz"]])
    palm_euler_sxyz = np.array([qpos["WRJRx"], qpos["WRJRy"], qpos["WRJRz"]])
    # transforms3d sxyz = static/extrinsic XYZ; in scipy this is lowercase "xyz".
    palm_rot = R.from_euler("xyz", palm_euler_sxyz)
    palm_pos_world = cube_pos_world + palm_pos_synth   # cube has identity rotation
    # mount = palm * Trans(0,0,-0.0738)   (mount->palm is pure +Z translation)
    mount_pos_world = palm_pos_world + palm_rot.apply(-MOUNT_TO_PALM_LOCAL)
    quat_xyzw = palm_rot.as_quat()
    mount_quat_wxyz = (quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2])
    return mount_pos_world, mount_quat_wxyz, palm_pos_world


def main():
    if args.json:
        import json as _json
        with open(args.json) as f:
            entry = _json.load(f)
        qpos = entry["qpos"]
        label = entry.get("label", Path(args.json).stem)
        source_str = args.json
    else:
        grasp = load_grasp(args.grasp_idx)
        qpos = grasp["qpos"]
        label = f"{args.run} idx={args.grasp_idx}"
        source_str = str(GRASP_NPY.relative_to(PROJECT_ROOT))
    cube_pos_world = np.array([0.0, 0.0, args.cube_z_world])
    mount_pos, mount_quat, palm_pos = compute_mount_pose(qpos, cube_pos_world)

    print()
    print("=" * 80)
    print(f"Import grasp: {label}")
    print("=" * 80)
    print(f"  source: {source_str}")
    print(f"  cube  : pos={tuple(cube_pos_world.round(4))}  size={CUBE_SIZE[0]:.3f}m")
    print(f"  palm  : pos={tuple(palm_pos.round(4))}  euler_sxyz="
          f"({qpos['WRJRx']:+.3f},{qpos['WRJRy']:+.3f},{qpos['WRJRz']:+.3f})")
    print(f"  mount : pos={tuple(np.array(mount_pos).round(4))} "
          f"quat_wxyz=({mount_quat[0]:+.4f},{mount_quat[1]:+.4f},"
          f"{mount_quat[2]:+.4f},{mount_quat[3]:+.4f})")
    print()

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.3, 0.3, 0.30], target=[0.0, 0.0, 0.10])
    sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DistantLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
    )

    cube_cfg = RigidObjectCfg(
        prim_path="/World/cube",
        spawn=sim_utils.CuboidCfg(
            size=CUBE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(cube_pos_world.tolist())),
    )
    cube = RigidObject(cube_cfg)
    hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))

    sim.reset()

    device = hand.device
    closure_q = hand.data.default_joint_pos.clone()
    for name, value in qpos.items():
        if name.startswith("WRJ"):
            continue
        if name in hand.joint_names:
            closure_q[0, hand.joint_names.index(name)] = float(value)

    # Pre-grasp pose = scaled closure (same direction, smaller curl). This
    # avoids the spawn-at-closure penetration / under-contact failure modes
    # by letting fingers sweep onto the cube under PD instead of teleporting
    # contact into existence.
    if args.static:
        pregrasp_q = closure_q.clone()
    else:
        pregrasp_q = closure_q * args.pregrasp_ratio

    spawn_pose = torch.tensor(
        [[mount_pos[0], mount_pos[1], mount_pos[2],
          mount_quat[0], mount_quat[1], mount_quat[2], mount_quat[3]]],
        device=device, dtype=torch.float,
    )
    hand.write_root_pose_to_sim(spawn_pose)
    hand.write_joint_state_to_sim(pregrasp_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(pregrasp_q.clone())

    TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]
    print(f"  body_names: {hand.body_names}")
    print(f"  pregrasp_ratio={args.pregrasp_ratio}  static={args.static}")

    def report(label, commanded_mount=None):
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        cp = cp_t.cpu().tolist()
        pos_w = hand.data.body_pos_w[0]
        tip_dists = [float((pos_w[i] - cp_t).norm()) for i in TIP_IDX]
        cmd = ""
        if commanded_mount is not None:
            err = sum((rp[i] - commanded_mount[i]) ** 2 for i in range(3)) ** 0.5
            cmd = f"  cmd-err={err:.4f}"
        print(f"  [{label:12s}] mount=({rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f})  "
              f"cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
              f"tip-cube=[{min(tip_dists):.3f}..{max(tip_dists):.3f}]{cmd}")

    report("spawn", mount_pos)

    def make_mount_pose(z_offset=0.0):
        return torch.tensor(
            [[mount_pos[0], mount_pos[1], mount_pos[2] + z_offset,
              mount_quat[0], mount_quat[1], mount_quat[2], mount_quat[3]]],
            device=device, dtype=torch.float,
        )

    def step_phase(n_steps, target_fn, z_fn=lambda t: 0.0):
        for k in range(n_steps):
            t = (k + 1) / n_steps
            hand.write_root_pose_to_sim(make_mount_pose(z_fn(t)))
            hand.set_joint_position_target(target_fn(t))
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)

    # Phase 1: settle 0.5s at pre-grasp pose (mount anchored).
    step_phase(N_SETTLE, lambda t: pregrasp_q)
    report("after-settle", mount_pos)

    # Phase 2: closure 1.0s — linearly interpolate joint target pre -> closure.
    step_phase(N_CLOSURE,
               lambda t: pregrasp_q + (closure_q - pregrasp_q) * t)
    report("after-closure", mount_pos)

    # Phase 3: hold 0.5s at closure target.
    step_phase(N_HOLD, lambda t: closure_q)
    report("after-hold", mount_pos)

    if args.lift:
        # Phase 4: lift 1.0s — raise mount by LIFT_DZ, joint target stays closure.
        step_phase(N_LIFT, lambda t: closure_q, z_fn=lambda t: LIFT_DZ * t)
        mount_lift = (mount_pos[0], mount_pos[1], mount_pos[2] + LIFT_DZ)
        report("after-lift", mount_lift)
        # Phase 5: hold lifted pose 0.5s.
        step_phase(N_HOLD, lambda t: closure_q, z_fn=lambda t: LIFT_DZ)
        report("after-lifted-hold", mount_lift)

        final_cube_z = float(cube.data.root_pos_w[0, 2])
        lift = final_cube_z - args.cube_z_world
        status = "GRASP OK" if lift > 0.05 else "GRASP FAIL"
        print()
        print(f"Final cube z = {final_cube_z:+.4f}  lift = {lift:+.4f} m   -> {status}")

    if args.headless:
        simulation_app.close()
    else:
        print("\nDone — close GUI to exit.")
        while simulation_app.is_running():
            sim.step()
        simulation_app.close()


if __name__ == "__main__":
    main()
