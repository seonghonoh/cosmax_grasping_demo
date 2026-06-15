"""Static spawn of a SeqMultiGrasp grasp entry for visual inspection.

Loads a `outputs/best_entries/*.json` (qpos + WRJ pose), spawns DG-5F-M
+ cube at the synthesised pose in IsaacLab. No phase loop, no closure
progression — just spawn → report per-finger fingertip positions and
cube-relative distances. With --gui, leaves the simulation running so
the user can rotate the camera.

Usage:
  PYTHONPATH=. python scripts/08_visualize_static.py \\
      --json outputs/best_entries/mesh_wpen500_best.json
  PYTHONPATH=. python scripts/08_visualize_static.py --json ... --gui
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--json", required=True,
                    help="best_entries/*.json (qpos + WRJ)")
parser.add_argument("--cube_z_world", type=float, default=0.021,
                    help="4.2 cm cube on ground => 0.021")
parser.add_argument("--gui", action="store_true",
                    help="run with GUI window; without it, headless+exit")
parser.add_argument("--hold_steps", type=int, default=60,
                    help="hold spawn pose this many sim steps (for settling check)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.gui:
    args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG


MOUNT_TO_PALM_LOCAL = np.array([0.0, 0.0, 0.0738])
CUBE_HALF = 0.021
CUBE_SIZE = (2 * CUBE_HALF,) * 3
DT = 1.0 / 120.0


def main():
    with open(args.json) as f:
        entry = json.load(f)
    qpos = entry["qpos"]
    label = entry.get("label", Path(args.json).stem)

    cube_pos_world = np.array([0.0, 0.0, args.cube_z_world])
    palm_pos_synth = np.array([qpos["WRJTx"], qpos["WRJTy"], qpos["WRJTz"]])
    palm_euler = np.array([qpos["WRJRx"], qpos["WRJRy"], qpos["WRJRz"]])
    palm_rot = R.from_euler("xyz", palm_euler)
    palm_pos_world = cube_pos_world + palm_pos_synth
    mount_pos = palm_pos_world + palm_rot.apply(-MOUNT_TO_PALM_LOCAL)
    q_xyzw = palm_rot.as_quat()
    mount_quat = (q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])
    palm_normal_world = palm_rot.apply([1.0, 0.0, 0.0])

    print()
    print("=" * 80)
    print(f"Static visualize: {label}")
    print("=" * 80)
    print(f"  energy   E_fc={entry.get('E_fc', '?'):.3f}  "
          f"E_dis={entry.get('E_dis', '?'):.3f}  "
          f"E_pen={entry.get('E_pen', '?'):.3f}  "
          f"E_spen={entry.get('E_spen', '?'):.3f}")
    print(f"  cube     pos={tuple(cube_pos_world.round(4))}")
    print(f"  palm     pos={tuple(palm_pos_world.round(4))}  "
          f"normal_w={tuple(palm_normal_world.round(3))}")
    print(f"  mount    pos={tuple(mount_pos.round(4))}  quat_wxyz={tuple(round(v,4) for v in mount_quat)}")
    print()

    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.3, 0.3, 0.25], target=[0.0, 0.0, 0.05])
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

    TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
    FINGER_NAMES = ["thumb", "index", "middle", "ring",  "pinky"]
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]

    # Hold + write so spawn pose is realized.
    for _ in range(args.hold_steps):
        hand.write_root_pose_to_sim(pose)
        hand.set_joint_position_target(closure_q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)

    cp = cube.data.root_pos_w[0].cpu().numpy()
    pos_w = hand.data.body_pos_w[0].cpu().numpy()
    rp = hand.data.root_pos_w[0].cpu().tolist()

    print("Per-finger fingertip world position + distance to cube center:")
    print(f"  {'finger':<8} {'body':<10} {'world pos (m)':<30} {'dist to cube center':<22}")
    print("  " + "-" * 72)
    dists = []
    for name, body, idx in zip(FINGER_NAMES, TIP_BODIES, TIP_IDX):
        p = pos_w[idx]
        d = float(np.linalg.norm(p - cp))
        dists.append(d)
        print(f"  {name:<8} {body:<10} ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})       {d:.3f}")
    print()
    print(f"  Cube center: ({cp[0]:+.3f},{cp[1]:+.3f},{cp[2]:+.3f})  (cube half = {CUBE_HALF:.3f}m)")
    print(f"  Hand mount : ({rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f})")
    print()
    # Thumb opposition: thumb tip vs centroid of other 4 tips
    thumb_p = pos_w[TIP_IDX[0]]
    others_p = pos_w[TIP_IDX[1:]].mean(axis=0)
    thumb_to_others = others_p - thumb_p
    print(f"  Thumb tip      : ({thumb_p[0]:+.3f},{thumb_p[1]:+.3f},{thumb_p[2]:+.3f})")
    print(f"  4-tips centroid: ({others_p[0]:+.3f},{others_p[1]:+.3f},{others_p[2]:+.3f})")
    print(f"  Thumb->fingers : ({thumb_to_others[0]:+.3f},{thumb_to_others[1]:+.3f},{thumb_to_others[2]:+.3f})  "
          f"|diff|={np.linalg.norm(thumb_to_others):.3f}")
    # Does cube sit between thumb and fingers?
    midpoint = (thumb_p + others_p) / 2
    midpoint_to_cube = cp - midpoint
    print(f"  midpoint(thumb,fingers)->cube : "
          f"({midpoint_to_cube[0]:+.3f},{midpoint_to_cube[1]:+.3f},{midpoint_to_cube[2]:+.3f})  "
          f"|d|={np.linalg.norm(midpoint_to_cube):.3f}")
    print()
    # Classification heuristic
    min_d = min(dists)
    max_d = max(dists)
    cube_surface_d = CUBE_HALF  # distance from center to surface
    n_near = sum(1 for d in dists if d < 0.06)  # within ~3cm of cube surface
    print(f"  min tip-cube={min_d:.3f}  max tip-cube={max_d:.3f}  "
          f"n_tips within 6cm of center: {n_near}/5")

    if args.gui:
        print()
        print("GUI open — close window or Ctrl-C to exit.")
        while simulation_app.is_running():
            hand.write_root_pose_to_sim(pose)
            hand.set_joint_position_target(closure_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)
    simulation_app.close()


if __name__ == "__main__":
    main()
