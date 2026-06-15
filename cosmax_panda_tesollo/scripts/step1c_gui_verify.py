#!/usr/bin/env python3
"""
Step 1c — GUI verification of the combined Panda + DG-5F-M robot.

What this script does:
  1. Converts urdf/panda_dg5fm.urdf -> a USD using IsaacLab's UrdfConverter.
  2. Spawns it as a fixed-base Articulation in IsaacSim.
  3. Runs a slow per-joint sweep cycle:
        - 7 Panda revolute joints, one at a time, ramped to half their joint
          limit and back. (Each joint sweep visibly moves the arm.)
        - For each of 5 fingers, ramp the 4 finger joints together up and back.
  4. Holds the final pose for inspection, then exits cleanly.

WHAT TO LOOK FOR (Step 1c checklist):
  - Robot shape: Panda arm with DG-5F-M hand on the flange. No detached pieces,
    no obvious 90deg / inversion mismatch at the wrist.
  - When each panda_joint{1..7} sweeps, the hand follows (kinematic chain
    really wired through panda_link8 -> rl_dg_mount).
  - When each finger sweeps, the four joints of that finger actually move
    (Tesollo 20-DoF control survived the import).
  - Hand base frame orientation is sane relative to the arm wrist (Z out the
    palm normal direction, see CLAUDE.md hand-rest convention).
  - No self-penetration of the hand into panda_link7 / panda_hand area.

Position (offset / mm-level alignment) is acceptable to defer — only direction
+ chain + per-joint motion need to be right at this gate.

Run with:
  python scripts/step1c_gui_verify.py [--reconvert] [--no_sweep]

(Run from an environment where isaaclab is importable — e.g. `conda activate
isaaclab`.)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reconvert", action="store_true",
                    help="force re-convert URDF -> USD even if cached")
    ap.add_argument("--no_sweep", action="store_true",
                    help="just hold rest pose; useful for first-look visual.")
    ap.add_argument("--sweep_seconds_per_joint", type=float, default=1.5,
                    help="time for one joint to ramp limit-to-limit and back")
    ap.add_argument("--hold_seconds", type=float, default=20.0,
                    help="extra seconds to leave the GUI open after sweep")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()

    # Lazy import so --help doesn't need isaaclab
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher({"headless": False})
    simulation_app = app_launcher.app

    err = None
    try:
        _run(args, simulation_app)
    except BaseException as e:  # noqa: BLE001
        import traceback
        err = e
        sys.stderr.write("[step1c] _run raised — full traceback below:\n")
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        try:
            simulation_app.close()
        except BaseException:
            pass
        # User rule: simulation_app.close() -> os._exit(N). No SIGKILL.
        os._exit(0 if err is None else 1)


def _run(args, simulation_app) -> None:
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    proj = Path(__file__).resolve().parent.parent
    urdf_path = proj / "urdf/panda_dg5fm.urdf"
    if not urdf_path.exists():
        raise SystemExit(f"URDF not found, run build_combined_urdf.py first: {urdf_path}")

    usd_out_dir = proj / "outputs/usd_panda_dg5fm"
    usd_out_dir.mkdir(parents=True, exist_ok=True)

    # URDF -> USD conversion. Fix base = True since we mount Panda to a robot
    # base later; for Step 1c we just want a stable robot to sweep.
    urdf_cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(usd_out_dir),
        usd_file_name="panda_dg5fm.usd",
        force_usd_conversion=bool(args.reconvert),
        fix_base=True,
        merge_fixed_joints=True,
        self_collision=False,         # Step 1c: visual / kinematic check only
        collider_type="convex_hull",
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=200.0, damping=20.0,
            ),
        ),
    )
    converter = UrdfConverter(urdf_cfg)
    usd_path = converter.usd_path
    print(f"[step1c] USD: {usd_path}")

    # Simulation context + scene
    sim_cfg = SimulationCfg(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((1.6, 1.6, 1.2), (0.0, 0.0, 0.4))

    # A plain ground for visual reference
    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func("/World/defaultGroundPlane", cfg_ground)

    # Lights
    cfg_dome = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.9))
    cfg_dome.func("/World/Light", cfg_dome)

    # Articulation
    art_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            # Panda rest pose (from FRANKA_PANDA_CFG). Several joints
            # (joint2/4/6) have one-sided limits, so 0 is out of range and
            # the validator refuses to start. Tesollo joints default to 0
            # (within their symmetric limits).
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.569,
                "panda_joint3": 0.0,
                "panda_joint4": -2.810,
                "panda_joint5": 0.0,
                "panda_joint6": 3.037,
                "panda_joint7": 0.741,
            },
        ),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=200.0,
                damping=20.0,
            ),
        },
    )
    robot = Articulation(art_cfg)

    sim.reset()
    print(f"[step1c] joint names: {robot.joint_names}")
    print(f"[step1c] num_joints = {len(robot.joint_names)} "
          f"(expected 27 revolute: 7 Panda + 20 Tesollo)")
    print(f"[step1c] body names: {robot.body_names}")

    # Build sweep program
    panda_joints = [n for n in robot.joint_names if n.startswith("panda_joint")]
    finger_groups: dict[str, list[str]] = {}
    for n in robot.joint_names:
        if n.startswith("rj_dg_") and len(n.split("_")) >= 4:
            # e.g. rj_dg_1_2 -> finger '1' (thumb), joint '_2'
            parts = n.split("_")
            fid = parts[2]
            finger_groups.setdefault(fid, []).append(n)
    for fid in finger_groups:
        finger_groups[fid].sort()
    print(f"[step1c] panda revolute joints ({len(panda_joints)}): {panda_joints}")
    print(f"[step1c] tesollo finger groups: "
          f"{ {k: len(v) for k, v in finger_groups.items()} }")

    dt = sim.get_physics_dt()
    name_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
    n_dof = robot.num_joints
    default_pos = robot.data.default_joint_pos.clone()  # (1, n_dof)
    target = default_pos.clone()

    # Joint limit lookup
    limits = robot.data.joint_pos_limits[0]  # (n_dof, 2)

    def ramp_one(jname: str, dur: float) -> None:
        idx = name_to_idx[jname]
        lo, hi = float(limits[idx, 0]), float(limits[idx, 1])
        # 60% of the smaller-magnitude side so we don't crash limits
        amp = 0.6 * min(abs(lo), abs(hi)) if (lo < 0 < hi) else 0.6 * abs(hi - lo) / 2.0
        center = float(default_pos[0, idx])
        steps = max(1, int(dur / dt))
        for k in range(steps):
            phase = math.sin(2 * math.pi * k / steps)  # 0 -> 1 -> 0 -> -1 -> 0
            tval = center + amp * phase
            target[0, idx] = tval
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
        target[0, idx] = center  # park
        robot.set_joint_position_target(target)

    def ramp_group(jnames: list[str], dur: float) -> None:
        idxs = [name_to_idx[n] for n in jnames]
        centers = [float(default_pos[0, i]) for i in idxs]
        amps = []
        for i in idxs:
            lo, hi = float(limits[i, 0]), float(limits[i, 1])
            amps.append(0.5 * min(abs(lo), abs(hi)) if (lo < 0 < hi) else 0.5 * abs(hi - lo) / 2.0)
        steps = max(1, int(dur / dt))
        for k in range(steps):
            phase = math.sin(2 * math.pi * k / steps)
            for ji, i in enumerate(idxs):
                target[0, i] = centers[ji] + amps[ji] * phase
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
        for ji, i in enumerate(idxs):
            target[0, i] = centers[ji]
        robot.set_joint_position_target(target)

    # Brief settle at rest
    print("[step1c] settling 1s at rest pose...")
    for _ in range(int(1.0 / dt)):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

    if not args.no_sweep:
        print("[step1c] === Panda arm sweep — watch the hand follow ===")
        for jn in panda_joints:
            print(f"  sweeping {jn}")
            ramp_one(jn, args.sweep_seconds_per_joint)

        print("[step1c] === Tesollo finger sweep — watch each finger flex ===")
        finger_label = {"1": "thumb", "2": "index", "3": "middle",
                        "4": "ring", "5": "pinky"}
        for fid in sorted(finger_groups):
            label = finger_label.get(fid, f"f{fid}")
            jns = finger_groups[fid]
            print(f"  sweeping {label} ({len(jns)} joints)")
            ramp_group(jns, args.sweep_seconds_per_joint)

    print(f"[step1c] holding final pose for {args.hold_seconds:.1f} s. "
          f"Inspect orientation / chain visually.")
    steps = max(1, int(args.hold_seconds / dt))
    for _ in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

    print("[step1c] done.")


if __name__ == "__main__":
    main()
