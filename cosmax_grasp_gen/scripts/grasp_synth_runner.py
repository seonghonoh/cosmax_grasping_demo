"""Wrapper that runs SeqMultiGrasp's DFC grasp synthesis without its
ManiSkill validation dependencies.

Upstream `main.py` imports `utils.validation` (ManiSkill3) and
`src.validate_tabletop` (ManiSkill3) at module load. We stub both in
sys.modules *before* loading main.py so DFC optimisation runs to
completion while the validation stages become no-ops that just copy
npys around.

IMPORTANT — naming caveat:
  Files named `*_validated.npy` or `*_tabletop_validated.npy` produced
  by this wrapper are **NOT** truly validated. The stub passes every
  pose through; only the energy thresholds (E_fc / E_dis / E_pen) are
  honest. Real grasp validation happens in IsaacLab via our own scripts.
  Consume `<object>.npy` (raw DFC) or `<object>_success.npy` (energy-
  threshold-filtered) — treat the `_validated` files as duplicates.

Stage-2 hand override:
  Set any of these env vars to override paths inside src/consts.py
  (used to point at DG-5F-M instead of Allegro):
    GRASP_SYNTH_HAND_URDF      -> HAND_URDF_PATH
    GRASP_SYNTH_CONTACT_CANDS  -> CONTACT_CANDIDATES_PATH
    GRASP_SYNTH_MESHDATA       -> MESHDATA_PATH

Usage (Step 1.h, Allegro):
  python scripts/grasp_synth_runner.py \
      name=stage1_allegro_cube \
      n_contact=4 batch_size=128 n_iter=6000
"""
from __future__ import annotations

import os
import runpy
import sys
import types
from contextlib import chdir
from pathlib import Path

import numpy as np


def _validate_grasp_stub(src_path: str, dst_path: str) -> None:
    """No-op stub. Copies src .npy -> dst .npy so the downstream np.load
    in main.py still works."""
    np.save(dst_path, np.load(src_path, allow_pickle=True), allow_pickle=True)


def _validate_tabletop_stub(data_path: str) -> list[int]:
    """No-op stub. Pretends every pose passed the tabletop check."""
    return list(range(len(np.load(data_path, allow_pickle=True))))


def _install_validation_stubs() -> None:
    val_mod = types.ModuleType("utils.validation")
    val_mod.validate_grasp = _validate_grasp_stub
    sys.modules["utils.validation"] = val_mod

    vt_mod = types.ModuleType("src.validate_tabletop")
    vt_mod.validate_one_object_tabletop = _validate_tabletop_stub
    sys.modules["src.validate_tabletop"] = vt_mod


# DG-5F-M joint name list (PhysX/chain order in our URDF: rj_dg_{1..5}_{1..4}).
# Patched into utils.misc._joint_names so hand_pose_to_dict and friends
# produce dicts keyed by our joint names instead of Allegro's joint_*.0.
DG5FM_JOINT_NAMES = [
    f"rj_dg_{finger}_{joint}"
    for finger in (1, 2, 3, 4, 5)
    for joint in (1, 2, 3, 4)
]


def _patched_hand_pose_to_dict(hand_pose):
    """Hand-pose-tensor → qpos dict for our DG-5F-M (29-DoF = 3 trans + 6 rot6d
    + 20 finger joints) instead of Allegro's hard-coded 25-DoF assumption."""
    import utils.misc as misc
    assert len(hand_pose.shape) == 1
    expected = 9 + len(misc._joint_names)
    assert hand_pose.shape[0] == expected, (
        f"hand_pose length {hand_pose.shape[0]}, expected {expected}"
    )
    hand_pose = hand_pose.detach().cpu()
    qpos = dict(zip(misc._joint_names, hand_pose[9:].tolist()))
    rot = misc.rot6d.robust_compute_rotation_matrix_from_ortho6d(
        hand_pose[3:9].unsqueeze(0)
    )[0]
    euler = misc.transforms3d.euler.mat2euler(rot, axes="sxyz")
    qpos.update(dict(zip(misc._rot_names, euler)))
    qpos.update(dict(zip(misc._translation_names, hand_pose[:3].tolist())))
    return qpos


def _install_dg5fm_init() -> None:
    """Replace SeqMultiGrasp's `initialize_multi_grasp` with a frame-
    agnostic 'look-at' initialiser.

    Upstream's init bakes in Allegro's base_link frame (palm box at -Z,
    finger forward +Z) via a hard-coded R_palm_down + translation x<0
    pattern. DG-5F-M's base_link (rl_dg_palm after rename) places the
    palm box at +Z instead, so the upstream rotation sends DG-5F-M's
    palm away from the cube on the wrong hemisphere.

    Our replacement samples a wrist direction d on the upper hemisphere
    around the cube origin, places the wrist at +d * (5..25 cm), and
    orients the hand so its palm normal (= link +X for DG-5F-M *and*
    Allegro) points toward the cube (= -d). Finger forward (link +Z)
    becomes a tangential direction. This works for any hand whose
    link-frame palm normal is +X.
    """
    import torch
    import utils.initializations as ini

    compute_ortho6d_from_rotation_matrix = ini.compute_ortho6d_from_rotation_matrix

    def initialize_multi_grasp_dg5fm(
        hand_model,
        batch_size,
        n_contact,
        contact_candidates_weight,
        qpos_loc,
        jitter_strength,
    ):
        device = hand_model.device

        # 1. Sample wrist position. With env GRASP_SYNTH_TOPDOWN=1, bias d
        # strongly to +Z (wrist directly above cube) so the resulting
        # grasp wraps from above — palm caps cube top, fingers curl
        # around sides. This produces form-closure cage poses (Stage 1
        # 0.3m lift pattern) that survive table-mode lifts where pure
        # side-friction grasps fail.
        import os as _os
        topdown = _os.environ.get("GRASP_SYNTH_TOPDOWN") == "1"
        d = torch.zeros(batch_size, 3, device=device)
        if topdown:
            d[:, 0] = (torch.rand(batch_size, device=device) - 0.5) * 0.25
            d[:, 1] = (torch.rand(batch_size, device=device) - 0.5) * 0.25
            d[:, 2] = torch.rand(batch_size, device=device) * 0.3 + 0.7  # 0.7..1.0
        else:
            d[:, 0] = torch.rand(batch_size, device=device) - 0.5
            d[:, 1] = torch.rand(batch_size, device=device) - 0.5
            d[:, 2] = torch.rand(batch_size, device=device) * 0.7 + 0.3
        d = d / (d.norm(dim=1, keepdim=True) + 1e-12)
        distance = torch.rand(batch_size, device=device) * 0.2 + 0.05
        translation = d * distance.unsqueeze(-1)

        # 2. Build R so palm_normal_world (link +X) = -d.
        palm_normal_world = -d
        up_ref = torch.tensor(
            [0.0, 0.0, 1.0], device=device, dtype=torch.float
        ).unsqueeze(0).expand(batch_size, 3)
        finger_world = torch.linalg.cross(up_ref, palm_normal_world)
        # Fall back to world +X when palm_normal_world is near vertical.
        norm = finger_world.norm(dim=1, keepdim=True)
        fallback = torch.tensor(
            [1.0, 0.0, 0.0], device=device, dtype=torch.float
        ).unsqueeze(0).expand_as(finger_world)
        finger_world = torch.where(norm < 0.1, fallback, finger_world)
        finger_world = finger_world / (finger_world.norm(dim=1, keepdim=True) + 1e-12)
        side_world = torch.linalg.cross(palm_normal_world, finger_world)
        side_world = side_world / (side_world.norm(dim=1, keepdim=True) + 1e-12)
        # Columns of R map link axes (X, Y, Z) to world.
        R = torch.stack([palm_normal_world, side_world, finger_world], dim=2)
        rot6d = compute_ortho6d_from_rotation_matrix(R)
        rot6d = rot6d + torch.normal(
            mean=0.0, std=0.1, size=rot6d.shape, device=device
        )

        # 3. Joint angles around qpos_loc with truncated normal jitter.
        joint_angles_mu = torch.tensor(qpos_loc, dtype=torch.float, device=device)
        joint_angles_sigma = jitter_strength * (
            hand_model.joints_upper - hand_model.joints_lower
        )
        joint_angles = torch.zeros(
            [batch_size, hand_model.n_dofs], dtype=torch.float, device=device
        )
        for i in range(hand_model.n_dofs):
            torch.nn.init.trunc_normal_(
                joint_angles[:, i],
                joint_angles_mu[i],
                joint_angles_sigma[i],
                hand_model.joints_lower[i] - 1e-6,
                hand_model.joints_upper[i] + 1e-6,
            )

        hand_pose = torch.cat([translation, rot6d, joint_angles], dim=1).contiguous()
        hand_pose.requires_grad_()

        # D2 (2026-05-21): finger-stratified contact sampling.
        # Vanilla multinomial(replacement=False) lets the optimizer pick
        # ≥2 contacts from the same finger (degenerate — fakes force closure
        # by clustering contacts on one fingertip's pulp). We force at most
        # one contact per finger so the resulting grasp distributes
        # thumb + 3+ fingers around the object — a true multi-finger cage.
        #
        # Per-link candidate ranges in the global 182-candidate space
        # (matches our contact_candidates JSON ordering):
        #   palm/base : [ 0, 12)
        #   F1 thumb  : [12, 46)
        #   F2 index  : [46, 80)
        #   F3 middle : [80, 114)
        #   F4 ring   : [114, 148)
        #   F5 pinky  : [148, 182)
        FINGER_RANGES = [(12, 46), (46, 80), (80, 114), (114, 148), (148, 182)]
        weight_matrix = contact_candidates_weight.unsqueeze(0).expand(
            batch_size, -1).contiguous()
        if n_contact == 5:
            # one contact per finger (thumb + 4 fingers) = full cage
            contact_point_indices = torch.zeros(
                batch_size, 5, dtype=torch.long, device=device)
            for f_i, (lo, hi) in enumerate(FINGER_RANGES):
                fw = weight_matrix[:, lo:hi] + 1e-8
                contact_point_indices[:, f_i] = (
                    torch.multinomial(fw, 1, replacement=False).squeeze(-1) + lo
                )
        else:
            assert 2 <= n_contact <= 5
            contact_point_indices = torch.zeros(
                batch_size, n_contact, dtype=torch.long, device=device)
            # Thumb first (always include thumb for opposition).
            tw = weight_matrix[:, FINGER_RANGES[0][0]:FINGER_RANGES[0][1]] + 1e-8
            contact_point_indices[:, 0] = (
                torch.multinomial(tw, 1, replacement=False).squeeze(-1)
                + FINGER_RANGES[0][0]
            )
            # Remaining n_contact-1 fingers chosen distinctly from
            # {index, middle, ring, pinky}. Weight per finger = sum of its
            # candidate weights so heavy-weight fingers are preferred.
            finger_pool_w = torch.stack([
                weight_matrix[:, lo:hi].sum(dim=-1)
                for (lo, hi) in FINGER_RANGES[1:]
            ], dim=-1) + 1e-8
            chosen_fingers = torch.multinomial(
                finger_pool_w, n_contact - 1, replacement=False
            )  # (B, n_contact-1) in [0, 4)
            for b in range(batch_size):
                for k in range(n_contact - 1):
                    f_idx = int(chosen_fingers[b, k]) + 1  # +1 to skip thumb slot
                    lo, hi = FINGER_RANGES[f_idx]
                    fw = weight_matrix[b:b + 1, lo:hi] + 1e-8
                    contact_point_indices[b, 1 + k] = (
                        torch.multinomial(fw, 1, replacement=False).squeeze(-1) + lo
                    )
        hand_model.set_parameters(hand_pose, contact_point_indices)

    ini.initialize_multi_grasp = initialize_multi_grasp_dg5fm


def _patch_trimesh_legacy_api() -> None:
    """Trimesh >= 4 removed Trimesh.remove_degenerate_faces() but the
    SeqMultiGrasp convex-hull initialisations still call it. Alias the
    old name to its new equivalent."""
    import trimesh
    if not hasattr(trimesh.Trimesh, "remove_degenerate_faces"):
        trimesh.Trimesh.remove_degenerate_faces = (
            lambda self: self.nondegenerate_faces()
        )


def _patch_energy_ground_to_z() -> None:
    """SeqMultiGrasp's `utils.energy.cal_energy` checks table/ground
    penetration using Y axis (`hand_verts[:, :, 1]`, `object_min_y`).
    The original codebase assumes a Y-up coordinate convention. We
    spawn the synth-generated poses into IsaacLab's Z-up world; without
    this patch the synth's ground term applies to the wrong axis and
    fingers freely dip into our Z<0 region (cf. user observation that
    poses dive below the table).

    Monkey-patch cal_energy so the ground term uses Z (axis 2) for
    both `hand_verts_height` and `object_min_y`. Everything else in the
    energy stays the same.
    """
    import utils.energy as energy_mod
    import torch as _torch
    _orig_cal_energy = energy_mod.cal_energy

    def _cal_energy_zup(hand_model, object_model, *, w_dis=100.0, w_pen=100.0,
                       w_spen=10.0, w_joints=1.0, levitate=False,
                       object_min_y=None, ground_offset=0.01, verbose=False):
        # Replicate the original computation with axis 2 for ground.
        from utils.energy import cal_energy as _  # noqa — module import
        # We can't easily call original with axis swap, so reimplement
        # the ground term by computing object_min_z if levitate=False.
        # Strategy: call original cal_energy with `levitate=True` (skip
        # original ground term), then add our own Z-axis ground term.
        out = _orig_cal_energy(hand_model, object_model,
                               w_dis=w_dis, w_pen=w_pen, w_spen=w_spen,
                               w_joints=w_joints, levitate=True,
                               object_min_y=None, ground_offset=ground_offset,
                               verbose=verbose)
        if levitate:
            return out  # caller wanted no ground term
        energy_t, E_fc, E_dis, E_pen, E_spen, E_joints = out
        # Compute Z-axis ground term
        # object_min_z: minimum Z over the object's surface (using mesh
        # vertices). object_model.surface_points_tensor is already a
        # tensor sample of the surface (shape: (n_objects*batch, n_samples, 3)).
        surf = object_model.surface_points_tensor  # (B, n, 3)
        # object_min_z per batch:
        object_min_z = surf[:, :, 2].min(dim=-1).values  # (B,)
        hand_verts = hand_model.get_surface_points()  # (B, n_surface_pts, 3)
        hand_verts_z = hand_verts[:, :, 2]  # Z axis
        table_pen = _torch.relu(
            object_min_z.unsqueeze(-1) + ground_offset - hand_verts_z
        ).sum(dim=-1)
        E_pen = E_pen + table_pen
        energy_t = (E_fc + w_dis * E_dis + w_pen * E_pen
                    + w_spen * E_spen + w_joints * E_joints)
        return energy_t, E_fc, E_dis, E_pen, E_spen, E_joints

    energy_mod.cal_energy = _cal_energy_zup
    # main.py imports `cal_energy` by name at module load; rebind there too
    import sys as _sys
    main_mod = _sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "cal_energy"):
        main_mod.cal_energy = _cal_energy_zup
    print("[grasp_synth_runner] patched cal_energy ground term: Y → Z axis")


def _patch_misc_for_dg5fm() -> None:
    """Replace utils.misc's Allegro-specific 16-joint list and 25-length
    hand_pose_to_dict with DG-5F-M versions. Must run before main.py imports
    those names module-locally."""
    import utils.misc as misc
    misc._joint_names = DG5FM_JOINT_NAMES
    misc.hand_pose_to_dict = _patched_hand_pose_to_dict


def _patch_hand_model_for_mesh() -> None:
    """Replace `utils.hand_model.HandModel` with `DG5FMHandModel` so the
    optimiser sees the real link meshes instead of box AABBs.

    Triggered only when `GRASP_SYNTH_USE_MESH=1` is set, so the original
    box-AABB code path stays available for Allegro / regression runs.
    """
    if os.environ.get("GRASP_SYNTH_USE_MESH") != "1":
        return
    # The subclass lives under scripts/; ensure that dir is importable.
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from dg5fm_hand_model import DG5FMHandModel
    import utils.hand_model as hand_model_mod
    hand_model_mod.HandModel = DG5FMHandModel
    # The optimiser imports HandModel as `from utils.hand_model import
    # HandModel` at module load; some places may have already cached the
    # original class. Patch those too if they exist.
    import sys as _sys
    for mod_name, mod in list(_sys.modules.items()):
        if mod_name == "utils.hand_model" or mod is None:
            continue
        if getattr(mod, "HandModel", None) is hand_model_mod.HandModel:
            continue
        if hasattr(mod, "HandModel") and getattr(mod, "HandModel").__name__ == "HandModel":
            mod.HandModel = DG5FMHandModel
    print("[grasp_synth_runner] HandModel -> DG5FMHandModel (mesh collisions)")


def _patch_normal_align_energy() -> None:
    """Condition 5: E_normal_align — push contacts to face centers
    (perpendicular contact on flat faces, not edges/corners).

    For cube (and any axis-aligned-face mesh):
      contact_normal[i] = (n_x, n_y, n_z), unit vec, outward from surface
      penalty[i] = (1 - max(|n_x|, |n_y|, |n_z|))²
        - face center  : max_abs = 1.000 → penalty = 0
        - edge         : max_abs = 0.707 → penalty = 0.086
        - corner       : max_abs = 0.577 → penalty = 0.179

    Combined with E_opposition (which forces thumb-vs-other groups to
    face each other), this yields the user-target grasp shape:
    thumb on one face, two opposing fingers on the opposite face, BOTH
    sides perpendicular to the face → stable opposition pinch with
    minimal lateral force component → reduced lift yaw.

    For irregular meshes the same surface-normal-based metric still
    rewards perpendicular contact; max_abs picks the closest axis-aligned
    face approximation.

    Activated by GRASP_SYNTH_NORMAL_ALIGN=1. Weight via
    GRASP_SYNTH_W_NORMAL_ALIGN (default 10.0, same magnitude as
    E_opposition).
    """
    if os.environ.get("GRASP_SYNTH_NORMAL_ALIGN") != "1":
        return
    import torch as _torch
    import utils.energy as energy_mod

    w_align = float(os.environ.get("GRASP_SYNTH_W_NORMAL_ALIGN", "10.0"))
    _prev_cal_energy = energy_mod.cal_energy

    # Mode selection (default = edge-avoid; user can fall back to old
    # face-center mode for comparison via env).
    mode = os.environ.get("GRASP_SYNTH_NORMAL_ALIGN_MODE", "edge_avoid")
    # cube half-extent (m). Hardcoded for 6cm cube.
    cube_half = float(os.environ.get("GRASP_SYNTH_CUBE_HALF", "0.03"))
    threshold = float(os.environ.get("GRASP_SYNTH_EDGE_THRESHOLD", "0.5"))

    def _cal_energy_with_normal_align(hand_model, object_model, **kwargs):
        out = _prev_cal_energy(hand_model, object_model, **kwargs)
        verbose = kwargs.get("verbose", False)
        if verbose:
            E_total, E_fc, E_dis, E_pen, E_spen, E_joints = out
        else:
            E_total = out

        cp = hand_model.contact_points
        cp_local = (cp - object_model.global_translation.unsqueeze(1)
                    ) @ object_model.global_rotation       # (B, n_contact, 3)

        if mode == "face_center":
            # Old metric — penalize away from face CENTER (forces dead-
            # center contacts; "정중앙만 좋다고 봄" — too aggressive).
            #   ratio = max(|x|,|y|,|z|) / ||(x,y,z)||
            #     1.000 = face center, 0.707 = edge, 0.577 = corner
            #   penalty = (1 - ratio)²
            norm = _torch.norm(cp_local, dim=-1)
            max_abs = cp_local.abs().max(dim=-1).values
            ratio = max_abs / (norm + 1e-8)
            penalty_per_contact = (1.0 - ratio).pow(2)
        else:
            # NEW (default) — edge avoid only. Anywhere INSIDE the
            # face-center safe region (threshold * cube_half on each
            # non-dominant axis) is penalty 0; only the strip near cube
            # edges incurs penalty. For cube 6cm with threshold=0.5,
            # safe region is 3x3 cm in each face (face center half by half),
            # only the outer 1.5 cm strip is penalized.
            #
            # lateral_max = max |coord| among the TWO non-dominant axes.
            # lateral_ratio = lateral_max / cube_half  ∈ [0, 1]
            #   0.0 = face center, 1.0 = on the edge
            # penalty = ReLU(lateral_ratio - threshold)²
            ar = cp_local.abs()                              # (B, n, 3)
            dom_axis = ar.argmax(dim=-1, keepdim=True)        # (B, n, 1)
            mask = _torch.zeros_like(ar).scatter_(-1, dom_axis, 1.0)
            lateral_max = (ar * (1.0 - mask)).max(dim=-1).values  # (B, n)
            lateral_ratio = lateral_max / cube_half
            penalty_per_contact = _torch.relu(
                lateral_ratio - threshold).pow(2)

        E_normal_align = penalty_per_contact.sum(dim=-1)   # (B,)

        E_total = E_total + w_align * E_normal_align
        if verbose:
            return E_total, E_fc, E_dis, E_pen, E_spen, E_joints
        return E_total

    energy_mod.cal_energy = _cal_energy_with_normal_align
    import sys as _sys
    main_mod = _sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "cal_energy"):
        main_mod.cal_energy = _cal_energy_with_normal_align
    print(f"[grasp_synth_runner] normal align (mode={mode}): w={w_align}, "
          f"threshold={threshold}, cube_half={cube_half}m")


def _patch_soft_pull_energy() -> None:
    """Option (C): E_neutral term — soft pull non-contact finger joints
    toward qpos_loc.

    E_neutral = Σ_{f: non-contact} Σ_{j=0..3} (q_{b,f,j} - qpos_loc[f,j])²

    Per-batch sum. For each batch entry, only the joints of NON-contact
    fingers contribute. Contact fingers free.

    Trade-off vs strict freeze (option A) and no anchor (c6):
      - w_neutral = 0      → c6 behavior. non-contact drifts arbitrarily,
                              including reverse-twist.
      - w_neutral = ∞      → strict freeze. lift quality drops (c7 0/3 HELD).
      - w_neutral moderate → degree of freedom preserved for contact-aware
                              adjustment of non-contact fingers, but pulled
                              back toward natural pose.

    Requires hand_model._in_contact_finger_mask + _qpos_loc_tensor set by
    _patch_finger_diverse's stratified_init.

    Activated by GRASP_SYNTH_SOFT_PULL=1. Weight via GRASP_SYNTH_W_NEUTRAL
    (default 1.0 — same magnitude as E_joints; user can tune).
    """
    if os.environ.get("GRASP_SYNTH_SOFT_PULL") != "1":
        return
    import torch as _torch
    import utils.energy as energy_mod

    w_neutral = float(os.environ.get("GRASP_SYNTH_W_NEUTRAL", "1.0"))
    _prev_cal_energy = energy_mod.cal_energy

    def _cal_energy_with_soft_pull(hand_model, object_model, **kwargs):
        out = _prev_cal_energy(hand_model, object_model, **kwargs)
        verbose = kwargs.get("verbose", False)
        if verbose:
            E_total, E_fc, E_dis, E_pen, E_spen, E_joints = out
        else:
            E_total = out

        in_contact = getattr(hand_model, "_in_contact_finger_mask", None)
        qpos_t = getattr(hand_model, "_qpos_loc_tensor", None)
        if in_contact is None or qpos_t is None:
            # stratified_init hasn't run yet (e.g. some other init path); skip.
            if verbose:
                return E_total, E_fc, E_dis, E_pen, E_spen, E_joints
            return E_total

        # joints reshaped to (B, 5_fingers, 4_joints)
        joints = hand_model.hand_pose[:, 9:].view(-1, 5, 4)
        target = qpos_t.view(5, 4).unsqueeze(0)  # (1, 5, 4)
        per_joint_sq = (joints - target) ** 2     # (B, 5, 4)
        # Only non-contact fingers contribute.
        finger_weight = (~in_contact).float().unsqueeze(-1)  # (B, 5, 1)
        E_neutral = (per_joint_sq * finger_weight).sum(dim=(1, 2))  # (B,)

        E_total = E_total + w_neutral * E_neutral
        if verbose:
            return E_total, E_fc, E_dis, E_pen, E_spen, E_joints
        return E_total

    energy_mod.cal_energy = _cal_energy_with_soft_pull
    import sys as _sys
    main_mod = _sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "cal_energy"):
        main_mod.cal_energy = _cal_energy_with_soft_pull
    print(f"[grasp_synth_runner] soft pull: w_neutral={w_neutral} "
          "(non-contact joint anchor to qpos_loc)")


def _patch_opposition_energy() -> None:
    """Condition 1: add E_opposition term to total energy.

    E_opposition = ReLU(mean(thumb_normals) · mean(other_normals))²

    Where the mean is over contacts on that finger group, evaluated on the
    object's outward normal at each contact point. For opposition pinch the
    two means point at each other (dot ≈ -1) → ReLU(dot) = 0 → no penalty.
    Same-side normals (dot > 0) → quadratic penalty proportional to dot².

    E_fc already encodes force-closure via the grasp wrench matrix, but
    opposition is a separate geometric structure: even a force-closure
    grasp can have all contacts on the same side of the object (clamp
    pinch) if the wrench math happens to balance. This explicit term
    pushes the synth toward thumb-vs-other-side grasps that match the
    real hand's natural opposition layout.

    Activated by GRASP_SYNTH_OPPOSITION=1. Weight via env
    GRASP_SYNTH_W_OPPOSITION (default 10.0).
    """
    if os.environ.get("GRASP_SYNTH_OPPOSITION") != "1":
        return
    import json
    import torch as _torch
    from src.consts import CONTACT_CANDIDATES_PATH
    import utils.energy as energy_mod

    cands_json = json.load(open(CONTACT_CANDIDATES_PATH))
    idx_to_finger_list: list[int] = []
    for link, pts in cands_json.items():
        if link.startswith("rl_dg_") and len(link) > 6 and link[6].isdigit():
            f = int(link[6])
        else:
            f = 0
        idx_to_finger_list.extend([f] * len(pts))

    w_opposition = float(os.environ.get("GRASP_SYNTH_W_OPPOSITION", "10.0"))
    _prev_cal_energy = energy_mod.cal_energy
    _cached_finger = {}

    def get_finger_tensor(device):
        if device not in _cached_finger:
            _cached_finger[device] = _torch.tensor(idx_to_finger_list,
                                                     device=device)
        return _cached_finger[device]

    def _cal_energy_with_opposition(hand_model, object_model, **kwargs):
        out = _prev_cal_energy(hand_model, object_model, **kwargs)
        verbose = kwargs.get("verbose", False)
        if verbose:
            E_total, E_fc, E_dis, E_pen, E_spen, E_joints = out
        else:
            E_total = out

        device = hand_model.device
        cpi = hand_model.contact_point_indices  # (B, n_contact)
        idx_to_finger = get_finger_tensor(device)
        fingers = idx_to_finger[cpi]  # (B, n_contact)

        _, contact_normal = object_model.cal_distance(hand_model.contact_points)
        thumb_mask = (fingers == 1).unsqueeze(-1).float()
        other_mask = ((fingers >= 2) & (fingers <= 5)).unsqueeze(-1).float()
        thumb_count = thumb_mask.sum(dim=1).clamp(min=1)
        other_count = other_mask.sum(dim=1).clamp(min=1)
        thumb_mean = (contact_normal * thumb_mask).sum(dim=1) / thumb_count
        other_mean = (contact_normal * other_mask).sum(dim=1) / other_count
        dot = (thumb_mean * other_mean).sum(dim=-1)  # (B,)
        E_opposition = _torch.relu(dot) ** 2

        E_total = E_total + w_opposition * E_opposition
        if verbose:
            return E_total, E_fc, E_dis, E_pen, E_spen, E_joints
        return E_total

    energy_mod.cal_energy = _cal_energy_with_opposition
    import sys as _sys
    main_mod = _sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "cal_energy"):
        main_mod.cal_energy = _cal_energy_with_opposition
    print(f"[grasp_synth_runner] opposition energy: w={w_opposition} "
          "(penalize thumb·other normal dot > 0)")


def _patch_rubber_tip_weight() -> None:
    """Soft-weight contact candidates so DFC samples on rubber-bound surfaces.

    Tip pulp (`rl_dg_*_tip`) weight 1.0, distal housing (`rl_dg_*_4`) weight
    0.1, all other links (palm/base_link, knuckle, intermediate phalanges)
    weight 0.0.

    Rationale (2026-05-30): only `_tip` colliders have PhysxMaterialAPI
    compliantContact via `assets/hands/dg5fm/dg5f_right_rubber_tips.usd`.
    Rigid `_4` housing kept at 0.1 (not 0) because the housing surface
    adjacent to the pulp can still legitimately contact in wrap grasps;
    a small probability lets DFC discover such grasps without making them
    the default. Palm is excluded entirely from this condition — per
    user direction this is condition 2 (rubber-tip-only).

    Activated by env var GRASP_SYNTH_RUBBER_TIP=1 so the legacy code path
    (uniform-weight everywhere, base_link 3.0) remains the default for
    regression runs.
    """
    if os.environ.get("GRASP_SYNTH_RUBBER_TIP") != "1":
        return
    import utils.misc as misc
    orig = misc.make_contact_candidates_weight

    def patched(contact_candidates, active_links=None, link_base_weight=None):
        # Build a per-link weight dict that overrides whatever main.py
        # hardcoded ({'base_link': 3.0}).
        custom = {}
        for link in contact_candidates.keys():
            if link.endswith("_tip"):
                custom[link] = 1.0
            elif link.endswith("_4"):
                custom[link] = 0.1
            else:
                custom[link] = 0.0
        return orig(
            contact_candidates=contact_candidates,
            active_links=active_links,
            link_base_weight=custom,
        )

    misc.make_contact_candidates_weight = patched
    print("[grasp_synth_runner] rubber-tip soft weights: "
          "tip=1.0, _4=0.1, others=0.0")


def _patch_finger_diverse() -> None:
    """Condition 3: force per-finger contact diversity.

    Two patches working together:

    (a) initialize_multi_grasp: stratified multinomial — each of the 5
        fingers contributes ⌊n_contact/5⌋ contacts (≥1 each when
        n_contact≥5). Extras sampled from the union weight.

    (b) Annealing.try_step: contact switching restricted to the SAME
        finger as the contact being replaced. Annealing can refine WHERE
        on a finger the contact sits (e.g. tip → distal of same finger)
        but cannot move it to a different finger. Diversity at init
        survives the full annealing run.

    Rationale (2026-05-30): the c3 rubber-tip run gave 65% 1-finger
    collapse because tip-only weights leave 75 candidates concentrated
    in 5 buckets — multinomial without stratification clumps. Diversity
    is the ONLY thing preventing collapse; stratified init alone won't
    survive 6000 annealing steps because try_step samples freely from
    the full weight on every switch. So both (a) and (b) are required.

    Activated by env GRASP_SYNTH_FINGER_DIVERSE=1.
    """
    if os.environ.get("GRASP_SYNTH_FINGER_DIVERSE") != "1":
        return
    import json
    import torch
    from src.consts import CONTACT_CANDIDATES_PATH

    cands_json = json.load(open(CONTACT_CANDIDATES_PATH))
    idx_to_finger_list: list[int] = []
    for link, pts in cands_json.items():
        if link.startswith("rl_dg_") and len(link) > 6 and link[6].isdigit():
            f = int(link[6])
        else:
            f = 0
        idx_to_finger_list.extend([f] * len(pts))

    import utils.initializations as init_mod
    import utils.optimizer as opt_mod

    orig_init = init_mod.initialize_multi_grasp

    def stratified_init(hand_model, batch_size, n_contact, contact_candidates_weight,
                         qpos_loc, jitter_strength):
        # Reuse upstream's hand_pose construction (geometry, joint angles)
        # by calling it first; then overwrite contact_point_indices via
        # stratified sampling and re-run set_parameters with the new mix.
        orig_init(hand_model, batch_size, n_contact, contact_candidates_weight,
                   qpos_loc, jitter_strength)
        device = hand_model.device
        idx_to_finger = torch.tensor(idx_to_finger_list, device=device)
        n_cands = idx_to_finger.shape[0]

        weight_matrix = contact_candidates_weight.unsqueeze(0).expand(batch_size, -1)
        indices = torch.zeros((batch_size, n_contact), dtype=torch.long, device=device)
        selected = torch.zeros((batch_size, n_cands), dtype=torch.bool, device=device)

        if n_contact <= 5:
            # n_contact distinct fingers (≥ n_contact unique). Per-batch random
            # permutation of the 5 fingers; take the first n_contact as the
            # chosen set, sample 1 contact from each.
            #
            # n_contact=3 (2026-05-30) for cube grasps — 5F was geometrically
            # over-constrained, n_contact=3 matches the baseline 3F-TIM-OPP
            # best pattern (survey idx 41/35).
            #
            # Adjacent prior (env GRASP_SYNTH_ADJACENT_PRIOR=1): force thumb
            # (finger 1) inclusion + bias non-thumb fingers toward index
            # (weight 2.5) and middle (2.0) over ring (1.0) and pinky (1.0).
            # Yields T/I/M and T/I/R style grasps preferentially — matches
            # the c5 finding that random fingers gave T/I/P (yaw 60°+)
            # while baseline best was T/I/M (yaw 17°).
            if os.environ.get("GRASP_SYNTH_ADJACENT_PRIOR") == "1":
                other_weights = torch.tensor([2.5, 2.0, 1.0, 1.0],
                                              device=device)  # I, M, R, P
                other_w_b = other_weights.unsqueeze(0).expand(batch_size, -1)
                thumb_col = torch.ones((batch_size, 1),
                                         dtype=torch.long, device=device)
                if n_contact > 1:
                    other_choice = torch.multinomial(
                        other_w_b, n_contact - 1, replacement=False)
                    other_fingers = other_choice + 2  # → finger 2..5
                    chosen_fingers = torch.cat([thumb_col, other_fingers], dim=1)
                else:
                    chosen_fingers = thumb_col
                perm = torch.argsort(torch.rand(batch_size, n_contact,
                                                  device=device), dim=1)
                chosen_fingers = torch.gather(chosen_fingers, 1, perm)
            else:
                perms = torch.argsort(torch.rand(batch_size, 5,
                                                  device=device), dim=1)
                chosen_fingers = perms[:, :n_contact] + 1  # (B, n_contact), 1..5
            for k in range(n_contact):
                cf = chosen_fingers[:, k]  # (B,)
                fmask = (idx_to_finger.unsqueeze(0) == cf.unsqueeze(1))  # (B, n_cands)
                fw = weight_matrix * fmask.float()
                row_sum = fw.sum(dim=1)
                if (row_sum < 1e-9).any():
                    fall = fmask.float()
                    bad = row_sum < 1e-9
                    fw[bad] = fall[bad]
                sample = torch.multinomial(fw, 1).squeeze(1)
                indices[:, k] = sample
                selected.scatter_(1, sample.unsqueeze(1), True)
        else:
            # n_contact > 5: ≥1 per finger, extras sampled from the union.
            per_finger = n_contact // 5
            extras = n_contact - per_finger * 5
            col = 0
            for f in range(1, 6):
                finger_mask = (idx_to_finger == f).float().unsqueeze(0)
                finger_w = weight_matrix * finger_mask
                finger_w = finger_w.masked_fill(selected, 0)
                row_sum = finger_w.sum(dim=1)
                if (row_sum < 1e-9).any():
                    fall = finger_mask.expand(batch_size, -1).clone()
                    bad = row_sum < 1e-9
                    finger_w[bad] = fall[bad]
                sample = torch.multinomial(finger_w, per_finger, replacement=False)
                indices[:, col:col + per_finger] = sample
                selected.scatter_(1, sample, True)
                col += per_finger
            if extras > 0:
                remain_w = weight_matrix.masked_fill(selected, 0)
                indices[:, col:col + extras] = torch.multinomial(
                    remain_w, extras, replacement=False)
            # For n_contact > 5 every finger contributes ≥1 — chosen_fingers
            # covers all 5; no joints to freeze. Build dense mask anyway.
            chosen_fingers = torch.arange(
                1, 6, device=device).unsqueeze(0).expand(batch_size, -1)

        # ---- attach finger-contact mask + qpos_loc tensor on hand_model ----
        # Used by:
        #   (A) GRASP_SYNTH_FREEZE_NONCONTACT (strict freeze + init reset)
        #   (C) GRASP_SYNTH_SOFT_PULL          (E_neutral pull-to-qpos_loc)
        # Joint layout (DG-5F-M, verified from URDF 2026-05-30):
        #   hand_pose[:, 9+(f-1)*4 : 9+f*4] for finger f ∈ {1..5} (T/I/M/R/P),
        #   4 joints each.
        n_dofs = hand_model.hand_pose.shape[1] - 9
        assert n_dofs == 20, (
            f"non-contact handling assumes 20 joints (5×4 DG-5F-M); got {n_dofs}")
        in_contact = torch.zeros(batch_size, 5,
                                   dtype=torch.bool, device=device)
        in_contact.scatter_(1, chosen_fingers - 1, True)  # (B, 5)
        qpos_t = torch.as_tensor(qpos_loc, dtype=torch.float, device=device)
        assert qpos_t.shape[0] == 20, (
            f"qpos_loc length 20 expected; got {qpos_t.shape[0]}")
        hand_model._in_contact_finger_mask = in_contact     # (B, 5) bool
        hand_model._qpos_loc_tensor = qpos_t                # (20,)

        # (I) Init-reset only (RECOMMENDED). Just kills the init jitter on
        # non-contact finger joints so they START at qpos_loc (natural
        # curled pose). NO gradient mask — opt is free to adjust them if
        # E_pen/E_spen actually needs to. The point: starting natural means
        # E_pen and E_spen don't FIRE on non-contact fingers (no cube
        # penetration, no self-collision at neutral curl), so no pushing
        # force activates. Matches user's "원인 제거, 누르기 아님" intent.
        # Activated by GRASP_SYNTH_INIT_RESET_NONCONTACT=1.
        #
        # (A) Strict freeze = (I) + gradient mask. EXPENSIVE on grasp
        # quality (c7 0/3 HELD); locks 8/20 non-contact joints completely.
        # Activated by GRASP_SYNTH_FREEZE_NONCONTACT=1 (implies init-reset).
        reset_init = (
            os.environ.get("GRASP_SYNTH_INIT_RESET_NONCONTACT", "0") == "1"
            or os.environ.get("GRASP_SYNTH_FREEZE_NONCONTACT", "0") == "1")
        strict_freeze = (
            os.environ.get("GRASP_SYNTH_FREEZE_NONCONTACT", "0") == "1")

        if reset_init:
            with torch.no_grad():
                for f in range(5):
                    non = ~in_contact[:, f]
                    if non.any():
                        s, e = 9 + f*4, 9 + f*4 + 4
                        hand_model.hand_pose[non, s:e] = qpos_t[f*4:f*4+4]
            print(f"[grasp_synth_runner] init-reset: cleared jitter on "
                  f"non-contact finger joints (gradient still free)")

        if strict_freeze:
            freeze_mask = torch.ones(batch_size, 9 + 20,
                                       dtype=torch.float, device=device)
            for f in range(5):
                non = ~in_contact[:, f]
                if non.any():
                    freeze_mask[non, 9 + f*4 : 9 + f*4 + 4] = 0.0
            hand_model._noncontact_freeze_mask = freeze_mask
            n_frozen = (freeze_mask[:, 9:] == 0).sum().item()
            print(f"[grasp_synth_runner] strict freeze: also masked "
                  f"{n_frozen}/{batch_size*20} non-contact joint gradients")

        # Re-set with stratified contacts. hand_pose stays the same leaf.
        hand_model.set_parameters(hand_model.hand_pose, indices)

    init_mod.initialize_multi_grasp = stratified_init
    import sys as _sys
    if "main" in _sys.modules:
        _sys.modules["main"].initialize_multi_grasp = stratified_init

    # ---- within-finger contact switching ----
    _finger_tensor_cache: dict = {}

    def get_idx_to_finger(device):
        if device not in _finger_tensor_cache:
            _finger_tensor_cache[device] = torch.tensor(
                idx_to_finger_list, device=device)
        return _finger_tensor_cache[device]

    def stratified_try_step(self, contact_candidates_weight, mask=None):
        if mask is not None:
            self.mask = mask.to(self.device)
        s = self.noise_size * self.temperature_decay ** torch.div(
            self.step, self.step_size_period, rounding_mode='floor')
        step_size = torch.zeros(*self.hand_model.hand_pose.shape,
                                  dtype=torch.float, device=self.device) + s
        masked_grad = self.hand_model.hand_pose.grad * self.mask
        # Freeze non-contact finger joints (no anchor in energy → would
        # otherwise drift). Mask built in stratified_init from chosen_fingers.
        _freeze = getattr(self.hand_model, "_noncontact_freeze_mask", None)
        if _freeze is not None:
            masked_grad = masked_grad * _freeze
        self.ema_grad_hand_pose = self.mu * (masked_grad ** 2).mean(0) + \
            (1 - self.mu) * self.ema_grad_hand_pose
        denom = torch.sqrt(self.ema_grad_hand_pose + 1e-6)
        hand_pose_update = (step_size * masked_grad) / denom.unsqueeze(0)
        hand_pose = self.hand_model.hand_pose - hand_pose_update

        batch_size, n_contact = self.hand_model.contact_point_indices.shape
        switch_mask = torch.rand(batch_size, n_contact,
                                  dtype=torch.float, device=self.device) < self.switch_possibility
        contact_point_indices = self.hand_model.contact_point_indices.clone()

        if switch_mask.any():
            idx_to_finger = get_idx_to_finger(self.device)
            old_idx_flat = contact_point_indices[switch_mask]
            old_fingers = idx_to_finger[old_idx_flat]
            finger_match = (idx_to_finger.unsqueeze(0) == old_fingers.unsqueeze(1))
            base_w = contact_candidates_weight.unsqueeze(0).expand(old_idx_flat.shape[0], -1)
            finger_w = base_w * finger_match.float()
            row_sum = finger_w.sum(dim=1)
            if (row_sum < 1e-9).any():
                fall = finger_match.float()
                bad = row_sum < 1e-9
                finger_w[bad] = fall[bad]
            new_indices = torch.multinomial(finger_w, 1).squeeze(1)
            contact_point_indices[switch_mask] = new_indices

        self.old_hand_pose = self.hand_model.hand_pose.clone()
        self.old_contact_point_indices = self.hand_model.contact_point_indices.clone()
        self.old_global_transformation = self.hand_model.global_translation.clone()
        self.old_global_rotation = self.hand_model.global_rotation.clone()
        self.old_current_status = self.hand_model.current_status
        self.old_contact_points = self.hand_model.contact_points.clone()
        self.old_grad_hand_pose = self.hand_model.hand_pose.grad.clone()

        self.hand_model.set_parameters(hand_pose, contact_point_indices)
        self.step += 1
        return s

    opt_mod.Annealing.try_step = stratified_try_step
    print("[grasp_synth_runner] finger-diverse: stratified init "
          "(≥1 contact per finger 1–5) + within-finger contact switching")


def _apply_hand_overrides() -> None:
    overrides = {
        "GRASP_SYNTH_HAND_URDF":     "HAND_URDF_PATH",
        "GRASP_SYNTH_CONTACT_CANDS": "CONTACT_CANDIDATES_PATH",
        "GRASP_SYNTH_MESHDATA":      "MESHDATA_PATH",
    }
    if not any(k in os.environ for k in overrides):
        return
    import src.consts as C
    for env_var, attr in overrides.items():
        val = os.environ.get(env_var)
        if val is not None:
            setattr(C, attr, val)
            print(f"[grasp_synth_runner] override {attr} = {val}")


def main() -> None:
    gg = (Path(__file__).resolve().parents[1]
          / "third_party" / "SeqMultiGrasp" / "grasp_generation")
    sys.path.insert(0, str(gg))
    _install_validation_stubs()
    with chdir(gg):  # hydra config_path='config' is relative to cwd
        _apply_hand_overrides()
        _patch_misc_for_dg5fm()
        _patch_trimesh_legacy_api()
        _patch_hand_model_for_mesh()
        _install_dg5fm_init()
        _patch_energy_ground_to_z()
        _patch_rubber_tip_weight()
        _patch_finger_diverse()
        _patch_opposition_energy()  # must run after ground-to-z patch (chains wrappers)
        _patch_normal_align_energy()  # chains after opposition
        _patch_soft_pull_energy()   # must run after opposition (chains wrappers)
        # Run main.py as __main__ so its @hydra.main decorator behaves
        # exactly like `python main.py` (otherwise hydra tries to import
        # 'config' as a Python package and fails).
        runpy.run_path(str(gg / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
