"""ArticulationCfg for the Tesollo DG-5F-M (right hand).

The USD wraps a PhysicsFixedJoint between world and the hand base and declares
PhysicsArticulationRootAPI on that fixed joint, so the hand is anchored to
world by the asset itself — no IsaacLab-side fix_base needed.

Current gains: stiffness=20, damping=0.2, solver_position_iteration_count=32.
Fidelity target: index-finger steady-state error < 0.5° (set tighter than
RL-only because Stage 3 in-hand rearrangement uses MPC + residual RL — see
memory `project-method-mpc-residual-rl`).

Upstream value: `p: 1.5, i: 0.0, d: 0.0`, `command_interface: effort` in
`third_party/delto_m_ros2/dg5f_driver/config/dg5f_right_pid_controller.yaml`.
That is an effort-domain ros2_control PID on hardware (300 Hz, discrete
classical PID) and does NOT map 1:1 to IsaacLab's `ImplicitActuatorCfg`,
which drives PhysX's implicit PD inside the solver.

Derivation (via 02b_static_target.py, index-finger return-to-0 residual):

  stiffness  solver_iter   |err|     k_eff = grav_torque/|err|   k_eff/k_nom
  ---------  -----------   -------   ------------------------   -----------
    1.5         8          9.6°      0.95                       63 %
    5.0         8          3.1°      2.94                       59 %
   15.0         8          1.8°      5.02                       33 %
   15.0        32          0.61°    14.97                       99.8 %
   20.0        32          ~0.46° (predicted)

H1 = PhysX implicit PD applies only a fraction of nominal stiffness per
position-solver iteration. Default solver_position_iteration_count=8 is
tuned for contact-light sims; for gravity-loaded steady-state of a 21-link
articulation, k_eff degrades non-linearly as nominal k grows (33 % at k=15,
iter=8). At iter=32 effective stiffness is ~100 % of nominal, so the
classical k×err = const relation holds and the true gravity torque on the
index knuckle reads ~0.16 N·m. k=20 then gives 0.16/20 ≈ 0.5° residual.

Cost: solver_position_iteration_count scales ~linearly with sim step cost.
H2 (Featherstone chain cross-coupling) was a candidate but is ruled out —
iter 8→32 alone closed the gap, which cross-coupling wouldn't.

damping=0.2: upstream D=0 would oscillate under implicit PD. Scaled with
√(k_new/k_old) from earlier tuning rounds to preserve damping ratio.

URDF has no `<dynamics>` block; `dg5f_gz` ships only world.sdf + xacros, no
controller YAML. Effort/torque limits not specified upstream.

Validation lever: index-finger steady-state error in
`scripts/02b_static_target.py` — re-tune against it if anything changes.
"""
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Local wrapper that frees the root link. See assets/dg5f_right_free.usd
# for the override (moves PhysicsArticulationRootAPI from the FixedJoint to
# the mount link and deactivates the FixedJoint).
DG5F_RIGHT_USD = str(_PROJECT_ROOT / "assets/dg5f_right_free.usd")

DG5F_RIGHT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=DG5F_RIGHT_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            # Floating hand: a higher-level controller (Stage 2 Panda arm,
            # Stage 1 rule-based wrist) is assumed to hold the hand against
            # gravity, so we zero gravity on the hand links and only react
            # to contact forces from the object. Keeps PD-tuning meaning
            # intact (no gravity-induced steady-state error on the joints)
            # while still letting the hand feel object reaction forces.
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            # Override the USD's PhysicsFixedJoint that pins the hand to
            # world. With fix_root_link=False the mount becomes a free
            # 6-DoF rigid body and we can move it with write_root_pose_to_sim.
            fix_root_link=False,
            # 32 (default 8) — see module docstring for the H1 analysis;
            # at 8 iters effective stiffness was 33 % of nominal at k=15.
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=0,
        ),
    ),
    # Pre-grasp top-down spawn:
    #   USD rest pose: fingers along body +Z, palm normal body +X
    #   (joint axes: rj_dg_*_2/3/4 = Y → flexion bends fingertip toward +X).
    # We rotate 90 deg around Y-axis so that in world frame:
    #   palm normal:  body +X → -Z (palm faces down toward objects)
    #   fingers:      body +Z → +X (extend horizontally forward)
    #   thumb:        body +Y → +Y (stays on the side)
    # With joint flexion axis still body +Y (= world +Y after rotation), a
    # positive flex on fingers 2-5 sweeps the fingertip from +X toward -Z —
    # i.e. down toward a cube on the ground. That's the top-down grasp.
    #   quaternion (w, x, y, z) = (cos(pi/4), 0, sin(pi/4), 0)
    #                           = (0.7071,   0, 0.7071,   0)
    # Plus a pre-grasp finger curl so the fingertips already point down
    # rather than straight forward. This way pure vertical descent of the
    # mount brings the fingertips down onto the cube, and an extra closure
    # in the same joints completes the grasp.
    # Pre-grasp spawn pose, expressed in task-space:
    #   TCP = midpoint of (thumb tip) and (mean of index/middle/ring/pinky
    #   tips), measured with the pre-grasp curl below applied — see
    #   scripts/03f_midpoint_tcp.py. We previously tried the 5-fingertip
    #   mean (Option A in 03d_tcp_compare.py) but that was thumb-poor
    #   (4-of-5 contacts on one side), which pulled the TCP away from the
    #   thumb and made the thumb 17 cm from the cube — unreachable.
    #   Mount -> TCP offset in world frame (rot=(0.7071, 0, 0.7071, 0)):
    #     (+0.155, +0.030, -0.055)
    #   For TCP 10 cm above a 5 cm cube on the ground (cube_top z = 0.05),
    #   TCP_world = (0, 0, 0.15) ->
    #     mount_world = (0 - 0.155, 0 - 0.030, 0.15 - (-0.055))
    #                 = (-0.155, -0.030, 0.205).
    # Recompute via 03f_midpoint_tcp.py if rotation / pre-grasp curl /
    # disable_gravity changes.
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-0.155, -0.030, 0.205),
        rot=(0.7071, 0.0, 0.7071, 0.0),
        joint_pos={
            # Fingers 2-5 (index/middle/ring/pinky): MCP/PIP curl 0.5 rad
            # (~30°), DIP curl 0.3 rad (~17°). axis=Y, positive flex.
            "rj_dg_[2-5]_2": 0.5,
            "rj_dg_[2-5]_3": 0.5,
            "rj_dg_[2-5]_4": 0.3,
            # Thumb (finger 1): axes and limit signs differ. MCP axis=Z
            # with limit [-2.705, 0], so flexion is negative. Knuckle
            # axis=X with positive opposition range; bring the thumb a
            # bit toward palm-opposition for a pincer-ready pose.
            "rj_dg_1_1": 0.5,
            "rj_dg_1_2": -0.5,
            "rj_dg_1_3": -0.5,
            "rj_dg_1_4": -0.3,
            # Knuckle abduction on the other fingers stays at 0.
        },
    ),
    actuators={
        "fingers": ImplicitActuatorCfg(
            joint_names_expr=["rj_dg_.*"],
            stiffness=20.0,
            damping=0.2,
        ),
    },
)
