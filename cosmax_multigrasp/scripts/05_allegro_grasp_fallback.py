"""Stage 1 fallback baseline: drive DG-5F-M with Allegro's best grasp pose.

Mapping (manual, treat Allegro 4 fingers as DG-5F-M's thumb + index + middle
+ ring, sync pinky to ring):
  Allegro joint_0..3   (index)    -> DG-5F-M rj_dg_2_{1,2,3,4}  (index)
  Allegro joint_4..7   (middle)   -> DG-5F-M rj_dg_3_{1,2,3,4}  (middle)
  Allegro joint_8..11  (ring)     -> DG-5F-M rj_dg_4_{1,2,3,4}  (ring)
  Allegro joint_12..15 (thumb)    -> DG-5F-M rj_dg_1_{1,2,3,4}  (thumb)
  -- no Allegro source --         -> DG-5F-M rj_dg_5_{1,2,3,4}  (pinky, = ring)

Sign / limit fixes vs Allegro values:
  rj_dg_1_1: clamped from +1.389 -> +1.344 (DG-5F-M limit 1.344).
  rj_dg_1_2: sign flipped from +0.297 -> -0.297 (DG-5F-M's MCP joint axis
             is Z and its valid range is [-2.705, 0]: flexion is negative).

Wrist pose: NOT taken from Allegro (frame conventions differ). We reuse
our existing 04 task-space schedule (pre-grasp 10 cm above the cube top,
descend to cube center, lift). Hand finger qpos is what we replace.
"""
import argparse
import re

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg

from envs.dg5fm import DG5F_RIGHT_CFG

DT = 1.0 / 120.0
N_APPROACH = int(1.0 / DT)
N_CLOSURE = int(1.0 / DT)
N_HOLD = int(0.5 / DT)
N_LIFT = int(1.0 / DT)

CUBE_POS = (0.0, 0.0, 0.025)
CUBE_TOP_Z = CUBE_POS[2] + 0.025

TCP_H_PREGRASP = 0.10
TCP_H_GRASP = -0.025  # TCP at cube center
TCP_H_LIFT = 0.30

MOUNT_TO_TCP_W = (+0.155, +0.030, -0.055)

ALLEGRO_BEST_CLOSURE = {
    # Thumb (sign/limit fixes applied)
    "rj_dg_1_1": +1.344,
    "rj_dg_1_2": -0.297,
    "rj_dg_1_3": +0.525,
    "rj_dg_1_4": +0.403,
    # Index
    "rj_dg_2_1": -0.093,
    "rj_dg_2_2": +1.006,
    "rj_dg_2_3": +0.356,
    "rj_dg_2_4": +0.261,
    # Middle
    "rj_dg_3_1": +0.094,
    "rj_dg_3_2": +1.014,
    "rj_dg_3_3": +0.424,
    "rj_dg_3_4": +0.187,
    # Ring
    "rj_dg_4_1": +0.285,
    "rj_dg_4_2": +0.963,
    "rj_dg_4_3": +0.604,
    "rj_dg_4_4": +0.333,
    # Pinky (sync to ring)
    "rj_dg_5_1": +0.285,
    "rj_dg_5_2": +0.963,
    "rj_dg_5_3": +0.604,
    "rj_dg_5_4": +0.333,
}


CUBE_CFG = RigidObjectCfg(
    prim_path="/World/cube",
    spawn=sim_utils.CuboidCfg(
        size=(0.05, 0.05, 0.05),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
)


def tcp_to_mount(tcp_w):
    return tuple(tcp_w[i] - MOUNT_TO_TCP_W[i] for i in range(3))


MOUNT_PREGRASP = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_PREGRASP))
MOUNT_GRASP    = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_GRASP))
MOUNT_LIFT     = tcp_to_mount((CUBE_POS[0], CUBE_POS[1], CUBE_TOP_Z + TCP_H_LIFT))


sim = SimulationContext(SimulationCfg(dt=DT))
sim.set_camera_view(eye=[0.4, 0.4, 0.30], target=[0.0, 0.0, 0.10])

sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.0).func(
    "/World/Light", sim_utils.DistantLightCfg(intensity=3000.0)
)

hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
cube = RigidObject(CUBE_CFG)

sim.reset()

pregrasp_q = hand.data.default_joint_pos.clone()
hand.write_joint_state_to_sim(pregrasp_q.clone(), hand.data.default_joint_vel.clone())
hand.set_joint_position_target(pregrasp_q.clone())

closure_q = pregrasp_q.clone()
for name, value in ALLEGRO_BEST_CLOSURE.items():
    i = hand.joint_names.index(name)
    closure_q[0, i] = value

device = hand.device
root_quat = hand.data.root_quat_w.clone()
TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]


def write_mount(mount_xyz):
    pos = torch.tensor([mount_xyz], device=device)
    pose = torch.cat([pos, root_quat], dim=-1)
    hand.write_root_pose_to_sim(pose)


def report(label, commanded_mount=None):
    rp = hand.data.root_pos_w[0].cpu().tolist()
    cp_t = cube.data.root_pos_w[0]
    cp = cp_t.cpu().tolist()
    tcp_w = tuple(rp[i] + MOUNT_TO_TCP_W[i] for i in range(3))
    pos_w = hand.data.body_pos_w[0]
    dists = [float((pos_w[i] - cp_t).norm()) for i in TIP_IDX]
    cmd = ""
    if commanded_mount is not None:
        err = sum((rp[i] - commanded_mount[i]) ** 2 for i in range(3)) ** 0.5
        cmd = f"  cmd-err={err:.4f}"
    print(f"  [{label:11s}] mount=({rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f})  "
          f"TCP=({tcp_w[0]:+.3f},{tcp_w[1]:+.3f},{tcp_w[2]:+.3f})  "
          f"cube z={cp[2]:+.3f}  tip-cube min={min(dists):.3f}{cmd}")


def phase(n_steps, mount_from, mount_to, q_from, q_to, label):
    report(f"{label}:beg", mount_from)
    for k in range(n_steps):
        t = (k + 1) / n_steps
        m = tuple(mount_from[i] + (mount_to[i] - mount_from[i]) * t for i in range(3))
        q = q_from + (q_to - q_from) * t
        write_mount(m)
        hand.set_joint_position_target(q)
        hand.write_data_to_sim()
        cube.write_data_to_sim()
        sim.step()
        hand.update(DT)
        cube.update(DT)


print()
print("=" * 80)
print("Allegro-best closure on DG-5F-M (fallback baseline, direction B)")
print("=" * 80)
print(f"  source pose: SeqMultiGrasp succ_2 (E_total=0.058)")
print(f"  mount targets: pre={MOUNT_PREGRASP}  grasp={MOUNT_GRASP}  lift={MOUNT_LIFT}")
print()

report("init", MOUNT_PREGRASP)

phase(N_APPROACH, MOUNT_PREGRASP, MOUNT_GRASP, pregrasp_q, pregrasp_q, "approach")
phase(N_CLOSURE,  MOUNT_GRASP,    MOUNT_GRASP, pregrasp_q, closure_q, "closure")
phase(N_HOLD,     MOUNT_GRASP,    MOUNT_GRASP, closure_q,  closure_q, "hold")
phase(N_LIFT,     MOUNT_GRASP,    MOUNT_LIFT,  closure_q,  closure_q, "lift")

report("end", MOUNT_LIFT)
print()
final_cube_z = float(cube.data.root_pos_w[0, 2])
lift = final_cube_z - CUBE_POS[2]
status = "GRASP OK" if lift > 0.05 else "GRASP FAIL"
print(f"Final cube lift = {lift:+.4f} m   ->  {status}")

if args.headless:
    simulation_app.close()
else:
    print("\nDone — close GUI to exit.")
    while simulation_app.is_running():
        sim.step()
    simulation_app.close()
