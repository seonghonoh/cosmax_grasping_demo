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

        # 1. Sample wrist position on upper hemisphere around origin.
        d = torch.zeros(batch_size, 3, device=device)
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

        weight_matrix = contact_candidates_weight.unsqueeze(0).expand(batch_size, -1)
        contact_point_indices = torch.multinomial(
            weight_matrix, n_contact, replacement=False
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
        # Run main.py as __main__ so its @hydra.main decorator behaves
        # exactly like `python main.py` (otherwise hydra tries to import
        # 'config' as a Python package and fails).
        runpy.run_path(str(gg / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
