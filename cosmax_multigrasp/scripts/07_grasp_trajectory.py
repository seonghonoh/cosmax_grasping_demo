"""4-phase grasp execution in IsaacLab, driven by a SeqMultiGrasp .npy.

Combines `04_scripted_grasp.py`'s phase structure with the wrist pose
and joint angles produced by SeqMultiGrasp's DFC optimisation.

Phases:
  1. Approach 1.0 s — mount descends along its own +X (palm normal in
     world) by `--approach_dist` to land at the synthesised wrist pose.
     Joint target stays at pre-grasp (closure * pregrasp_ratio).
  2. Closure  1.0 s — joint target lerps pre-grasp -> synthesised
     closure. Mount held at the synthesised pose.
  3. Hold     0.5 s — joint target stays at closure, mount stationary.
  4. Lift     1.0 s — mount moves +Z by `--lift_dz`, joint target stays
     at closure.

Mount is anchored every step via `write_root_pose_to_sim` to evaluate
the grasp dynamics (contact + cube response) only; we are not testing
floating-hand drift in this script.

Usage:
  PYTHONPATH=. python scripts/07_grasp_trajectory.py \\
      --run stage1_dg5fm_mesh --grasp_idx 0 --headless
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default="stage1_dg5fm_mesh",
                    help="experiment dir under SeqMultiGrasp/data/experiments/")
parser.add_argument("--grasp_idx", type=int, default=0)
parser.add_argument("--cube_z_world", type=float, default=0.021,
                    help="world z of cube centre (4.2 cm cube on ground => 0.021)")
parser.add_argument("--pregrasp_ratio", type=float, default=0.4,
                    help="pre-grasp joint = closure * ratio")
parser.add_argument("--approach_dist", type=float, default=0.10,
                    help="back off this far along palm-normal world for the approach start")
parser.add_argument("--lift_dz", type=float, default=0.30,
                    help="lift mount by this much in world +Z")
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

# Mount -> palm fixed-joint offset (no rotation): rj_dg_base (+0.004) +
# rj_dg_palm (+0.0698) in mount frame.
MOUNT_TO_PALM_LOCAL = np.array([0.0, 0.0, 0.0738])

CUBE_HALF = 0.021
CUBE_SIZE = (2 * CUBE_HALF,) * 3

DT = 1.0 / 120.0
N_APPROACH = int(1.0 / DT)
N_CLOSURE = int(1.0 / DT)
N_HOLD = int(0.5 / DT)
N_LIFT = int(1.0 / DT)
N_LIFTED_HOLD = int(0.5 / DT)


def compute_mount_pose(qpos: dict, cube_pos_world: np.ndarray):
    palm_pos_synth = np.array([qpos["WRJTx"], qpos["WRJTy"], qpos["WRJTz"]])
    palm_euler_sxyz = np.array([qpos["WRJRx"], qpos["WRJRy"], qpos["WRJRz"]])
    palm_rot = R.from_euler("xyz", palm_euler_sxyz)  # transforms3d sxyz = scipy lowercase
    palm_pos_world = cube_pos_world + palm_pos_synth  # cube orientation = identity
    mount_pos_world = palm_pos_world + palm_rot.apply(-MOUNT_TO_PALM_LOCAL)
    quat_xyzw = palm_rot.as_quat()
    mount_quat_wxyz = (quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2])
    palm_normal_world = palm_rot.apply([1.0, 0.0, 0.0])  # link +X
    return mount_pos_world, mount_quat_wxyz, palm_pos_world, palm_normal_world


def main():
    arr = np.load(GRASP_NPY, allow_pickle=True)
    if args.grasp_idx >= len(arr):
        raise IndexError(f"grasp_idx={args.grasp_idx} >= len={len(arr)}")
    grasp = arr[args.grasp_idx]
    qpos = grasp["qpos"]
    cube_pos_world = np.array([0.0, 0.0, args.cube_z_world])
    (mount_pos, mount_quat, palm_pos,
     palm_normal) = compute_mount_pose(qpos, cube_pos_world)

    # Approach start: back off along palm-normal world by `approach_dist`.
    approach_start = mount_pos - palm_normal * args.approach_dist

    print()
    print("=" * 80)
    print(f"4-phase grasp trajectory: {args.run} idx={args.grasp_idx}")
    print("=" * 80)
    print(f"  cube           : {tuple(cube_pos_world.round(4))}  size={CUBE_SIZE[0]:.3f}m")
    print(f"  synth palm     : {tuple(palm_pos.round(4))}  "
          f"normal_w={tuple(palm_normal.round(3))}")
    print(f"  synth mount    : {tuple(mount_pos.round(4))}")
    print(f"  approach start : {tuple(approach_start.round(4))}  "
          f"(backed off {args.approach_dist:.2f} m)")
    print()

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.4, 0.4, 0.30], target=[0.0, 0.0, 0.10])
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
    pregrasp_q = closure_q * args.pregrasp_ratio

    def make_mount_pose(pos_world):
        return torch.tensor(
            [[pos_world[0], pos_world[1], pos_world[2],
              mount_quat[0], mount_quat[1], mount_quat[2], mount_quat[3]]],
            device=device, dtype=torch.float,
        )

    # Spawn at approach start.
    hand.write_root_pose_to_sim(make_mount_pose(approach_start))
    hand.write_joint_state_to_sim(pregrasp_q.clone(),
                                  hand.data.default_joint_vel.clone())
    hand.set_joint_position_target(pregrasp_q.clone())

    TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]

    def report(label, commanded_mount):
        rp = hand.data.root_pos_w[0].cpu().tolist()
        cp_t = cube.data.root_pos_w[0]
        cp = cp_t.cpu().tolist()
        pos_w = hand.data.body_pos_w[0]
        tip_dists = [float((pos_w[i] - cp_t).norm()) for i in TIP_IDX]
        err = sum((rp[i] - commanded_mount[i]) ** 2 for i in range(3)) ** 0.5
        print(f"  [{label:14s}] mount=({rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f})  "
              f"cube=({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  "
              f"tip-cube=[{min(tip_dists):.3f}..{max(tip_dists):.3f}]  "
              f"cmd-err={err:.4f}")

    report("spawn", approach_start)

    def step_phase(n_steps, mount_from, mount_to, q_from, q_to):
        for k in range(n_steps):
            t = (k + 1) / n_steps
            m = mount_from + (mount_to - mount_from) * t
            q = q_from + (q_to - q_from) * t
            hand.write_root_pose_to_sim(make_mount_pose(m))
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)

    mount_grasp = mount_pos
    mount_lift = mount_pos + np.array([0.0, 0.0, args.lift_dz])

    step_phase(N_APPROACH, approach_start, mount_grasp, pregrasp_q, pregrasp_q)
    report("after-approach", mount_grasp)

    step_phase(N_CLOSURE, mount_grasp, mount_grasp, pregrasp_q, closure_q)
    report("after-closure", mount_grasp)

    step_phase(N_HOLD, mount_grasp, mount_grasp, closure_q, closure_q)
    report("after-hold", mount_grasp)

    step_phase(N_LIFT, mount_grasp, mount_lift, closure_q, closure_q)
    report("after-lift", mount_lift)

    step_phase(N_LIFTED_HOLD, mount_lift, mount_lift, closure_q, closure_q)
    report("after-lifted", mount_lift)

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
