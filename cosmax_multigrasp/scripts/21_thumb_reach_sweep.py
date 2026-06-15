"""Thumb-reach sweep at 7cm cube, with the 4 other fingers in their cage
closure pose (Phase 2cage geometry). For each sweep value of rj_dg_1_2
(thumb opposition) — and optionally other thumb joints — measure thumb
tip d_surface to the 7cm cube. Goal: find (opp, flex, abduct) that
brings thumb d_surface ~ 0 (matching the 4 fingers).

All inside one IsaacSim instance (sweep in one process for speed). Cube
anchored throughout. No ground (Stage 1 floating hand convention).
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--mode",
                    choices=["opp", "opp_flex", "opp_abduct", "flex_only",
                             "deep_opp"],
                    default="opp",
                    help="sweep mode: opp only, opp combined with flex/abduct, "
                         "or flex sweep with opp fixed at -1.1 (most stable "
                         "opp from prior sweep)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.gui:
    args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG


CUBE_SIZE = (0.07, 0.07, 0.07)
CUBE_POS = (0.0, 0.0, 0.035)
CUBE_HALF = CUBE_SIZE[0] / 2
APPROACH_MOUNT = (-0.1233, -0.002, 0.112)
DT = 1.0 / 120.0

TIP_BODIES = ["rl_dg_1_4", "rl_dg_2_4", "rl_dg_3_4", "rl_dg_4_4", "rl_dg_5_4"]
TIP_OFFSETS_LOCAL = [
    (0.0, 0.0363, 0.0),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0255),
    (0.0, 0.0, 0.0363),
]


def main():
    sim = SimulationContext(SimulationCfg(dt=DT))
    sim.set_camera_view(eye=[0.3, 0.3, 0.25], target=[0.0, 0.0, 0.07])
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
    sim.reset()

    device = hand.device
    open_q = torch.zeros_like(hand.data.default_joint_pos)

    JI = {n: hand.joint_names.index(n) for n in [
        "rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4",
        "rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4",
        "rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4",
        "rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4",
        "rj_dg_5_1", "rj_dg_5_3", "rj_dg_5_4",
    ]}
    TIP_IDX = [hand.body_names.index(b) for b in TIP_BODIES]
    TIP_OFFSETS_T = torch.tensor(TIP_OFFSETS_LOCAL, device=device, dtype=torch.float)

    root_quat = hand.data.root_quat_w.clone()
    pose = torch.cat(
        [torch.tensor([APPROACH_MOUNT], device=device, dtype=torch.float),
         root_quat], dim=-1)
    zero_root_vel = torch.zeros((1, 6), device=device, dtype=torch.float)
    cube_pose = torch.tensor(
        [[CUBE_POS[0], CUBE_POS[1], CUBE_POS[2], 1.0, 0.0, 0.0, 0.0]],
        device=device, dtype=torch.float)
    cube_zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float)

    hand.write_root_pose_to_sim(pose)
    hand.write_joint_state_to_sim(open_q.clone(),
                                  hand.data.default_joint_vel.clone())
    cube.write_root_pose_to_sim(cube_pose)
    cube.write_root_velocity_to_sim(cube_zero_vel)

    def actual_tips_world():
        body_pos = hand.data.body_pos_w[0, TIP_IDX]
        body_quat = hand.data.body_quat_w[0, TIP_IDX]
        qw = body_quat[:, 0:1]
        qxyz = body_quat[:, 1:]
        t = 2.0 * torch.cross(qxyz, TIP_OFFSETS_T, dim=1)
        rotated = TIP_OFFSETS_T + qw * t + torch.cross(qxyz, t, dim=1)
        return body_pos + rotated

    def d_surf(p):
        dx = max(abs(p[0] - CUBE_POS[0]) - CUBE_HALF, 0.0)
        dy = max(abs(p[1] - CUBE_POS[1]) - CUBE_HALF, 0.0)
        dz = max(abs(p[2] - CUBE_POS[2]) - CUBE_HALF, 0.0)
        return (dx * dx + dy * dy + dz * dz) ** 0.5

    # Build the cage close_q for the 4 NON-thumb fingers, same as Phase 2cage.
    cage_q = open_q.clone()
    # 4 fingers
    for f in (2, 3, 4):
        cage_q[0, JI[f"rj_dg_{f}_2"]] = 1.6
        cage_q[0, JI[f"rj_dg_{f}_3"]] = 0.8
        cage_q[0, JI[f"rj_dg_{f}_4"]] = 0.5
    cage_q[0, JI["rj_dg_5_1"]] = 0.5
    cage_q[0, JI["rj_dg_5_3"]] = 1.5
    cage_q[0, JI["rj_dg_5_4"]] = 0.5
    # thumb starts at 0 and is set per-sweep

    def step_to(target_q, n):
        for _ in range(n):
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            cube.write_root_pose_to_sim(cube_pose)
            cube.write_root_velocity_to_sim(cube_zero_vel)
            hand.set_joint_position_target(target_q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)

    def ramp(q_from, q_to, sec):
        n = int(sec / DT)
        for k in range(n):
            t = (k + 1) / n
            q = q_from + (q_to - q_from) * t
            hand.write_root_pose_to_sim(pose)
            hand.write_root_velocity_to_sim(zero_root_vel)
            cube.write_root_pose_to_sim(cube_pose)
            cube.write_root_velocity_to_sim(cube_zero_vel)
            hand.set_joint_position_target(q)
            hand.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            hand.update(DT)
            cube.update(DT)

    # Ramp 4 fingers into cage_q first (thumb still 0). 0.4s ramp + 0.2s settle.
    target = cage_q.clone()
    ramp(open_q.clone(), target, 0.4)
    step_to(target, int(0.2 / DT))

    print()
    print("=" * 100)
    print(f"Thumb-reach sweep at 7cm cube (mode={args.mode}). 4 other fingers in cage_q.")
    print("Goal: thumb d_surface ~ 0 (same as 4 fingers).")
    print("=" * 100)
    print(f"  {'opp':>6} {'1_3':>6} {'1_4':>6} {'1_1':>6} | "
          f"{'thumb_tip xyz':<25} {'thumb_ds':>9} | "
          f"{'idx':>6} {'mid':>6} {'rng':>6} {'pky':>6} | {'drift':>8}")
    print("  " + "-" * 100)

    # Build sweep list
    if args.mode == "opp":
        # thumb_13=0.6, thumb_14=0.4 (defaults from 14), abduct=0
        sweeps = [(opp, 0.6, 0.4, 0.0) for opp in
                  (-0.8, -1.1, -1.4, -1.7, -2.0, -2.3, -2.5)]
    elif args.mode == "opp_flex":
        # vary opp and joint flex together
        sweeps = []
        for opp in (-1.4, -1.7, -2.0):
            for flex in (0.6, 1.0, 1.4):
                sweeps.append((opp, flex, flex * 0.7, 0.0))
    elif args.mode == "opp_abduct":
        sweeps = []
        for opp in (-1.4, -1.7, -2.0):
            for ab in (0.0, 0.4, 0.8):
                sweeps.append((opp, 0.6, 0.4, ab))
    elif args.mode == "flex_only":
        # opp fixed at -1.1 (cube_drift minimum from prior sweep). Ramp
        # rj_dg_1_3 (proximal flex) and rj_dg_1_4 (distal flex) together.
        sweeps = [(-1.1, 0.6, 0.4, 0.0),
                  (-1.1, 0.8, 0.6, 0.0),
                  (-1.1, 1.0, 0.7, 0.0),
                  (-1.1, 1.2, 0.9, 0.0),
                  (-1.1, 1.4, 1.0, 0.0),
                  (-1.1, 1.5, 1.1, 0.0)]
    elif args.mode == "deep_opp":
        # opp=-1.7 puts thumb tip into -x +y quadrant (opposition vs 4-finger
        # row at +x). Sweep flex to bring thumb tip toward cube -x corner.
        sweeps = [(-1.7, 0.6, 0.4, 0.0),   # baseline (sweep already saw 0.038)
                  (-1.7, 0.8, 0.6, 0.0),
                  (-1.7, 1.0, 0.7, 0.0),
                  (-1.7, 1.2, 0.9, 0.0),   # predicted -x +y corner
                  (-1.7, 1.4, 1.0, 0.0),
                  (-1.5, 1.2, 0.9, 0.0),   # bracket: less opp + same flex
                  (-1.9, 1.0, 0.7, 0.0)]   # bracket: more opp + less flex

    results = []
    for opp, j13, j14, j11 in sweeps:
        # Build target with the 4-finger cage + current thumb config
        q_target = cage_q.clone()
        q_target[0, JI["rj_dg_1_2"]] = opp
        q_target[0, JI["rj_dg_1_3"]] = j13
        q_target[0, JI["rj_dg_1_4"]] = j14
        q_target[0, JI["rj_dg_1_1"]] = j11
        # Ramp from current pos to target (0.3s) then settle (0.2s)
        cur_q = hand.data.joint_pos.clone()
        ramp(cur_q, q_target, 0.3)
        step_to(q_target, int(0.2 / DT))
        # Measure thumb + 4-finger tips + cube state
        tips = actual_tips_world().cpu().numpy()
        thumb_t = tips[0]
        ds = d_surf(thumb_t)
        ds_others = [d_surf(tips[i]) for i in (1, 2, 3, 4)]  # idx/mid/ring/pky
        cp = cube.data.root_pos_w[0].cpu().tolist()
        cube_drift = sum((cp[i] - CUBE_POS[i]) ** 2 for i in range(3)) ** 0.5
        print(f"  {opp:>+6.2f} {j13:>+6.2f} {j14:>+6.2f} {j11:>+6.2f} | "
              f"({thumb_t[0]:+.3f},{thumb_t[1]:+.3f},{thumb_t[2]:+.3f}) "
              f"{ds:>9.4f} | "
              f"{ds_others[0]:>6.4f} {ds_others[1]:>6.4f} "
              f"{ds_others[2]:>6.4f} {ds_others[3]:>6.4f} | "
              f"{cube_drift:>8.5f}")
        results.append((opp, j13, j14, j11, thumb_t.tolist(), ds, cube_drift))

    # Best (min d_surface, with cube_drift bounded)
    valid = [r for r in results if r[6] < 0.01]
    if valid:
        best = min(valid, key=lambda r: r[5])
        print()
        print(f"Best (cube_drift < 0.01): opp={best[0]:+.2f} "
              f"1_3={best[1]:+.2f} 1_4={best[2]:+.2f} 1_1={best[3]:+.2f}  "
              f"d_surface={best[5]:.4f}")
    else:
        print("\nNo valid sweep — all values pushed cube > 1cm.")

    simulation_app.close()


if __name__ == "__main__":
    main()
