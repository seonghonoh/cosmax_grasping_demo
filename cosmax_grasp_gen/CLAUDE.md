# cosmax_grasp_gen

Grasp pose generation for DG-5F-M (right hand). Spun out from
`~/projects/cosmax_multigrasp` (reference only, do not modify).

## Goal
Generate plausible single-object grasp poses for DG-5F-M that can be
spawned in IsaacLab + closed with effort control.

## Status (2026-05-21)
- B0 diagnostic PASSED. Hypothesis A (contact-candidates bug) confirmed.
  See `outputs/synth_fixed_rank0.png` / `synth_fixed_rank1.png`.
- E_fc went from prior 14 (5 fingertips 10 cm outside cube) to 0.0001
  with thumb pulp and index pulp in contact with the cube.
- Continue with SeqMultiGrasp as generator. Next: bring full 5-finger
  wrap by raising n_contact and/or per-finger weighting (currently
  n_contact=4 produces 2-3 finger pinch grasps; rank 1 already shows
  4 of 5 fingers within 25 mm).

## Status (2026-06-01) — cube generation FINALIZED
- Baseline = **c11** (init reset only). See `docs/cube_grasp_baseline_c11.md`.
- Pool: `outputs/synth/c11_init_reset/cube_6cm.npy` (128 entries).
- Conditions (env): RUBBER_TIP + FINGER_DIVERSE + ADJACENT_PRIOR + OPPOSITION(w=10)
  + `INIT_RESET_NONCONTACT=1` (★ kills init jitter on non-contact finger joints
  only — root-cause fix; no freeze, no soft pull, no normal align).
- Verified: HELD 3/4, drift mean 0.06 rad (vs c6 0.20), distribution
  preserved (TIM 33%, TIR 12%, TIP 12%, TMR 11%).
- c7 (strict freeze) and c8 (soft pull) abandoned — both push the
  contact grasp by adding counter-force; only c11's "remove the
  pushing force" approach preserved grasp quality.
- Ideal-motion reference (user-flagged): **c9v2 idx 123**, wedge
  morphology, follow 100%. mp4 at
  `outputs/lift/c9v2_verify/idx123_TIM-tip-2-LEV/c9v2_idx123_record.mp4`.
  Open question: ideal because final pose differs, or because of
  approach/close motion (the latter is set by c2_lift, not generation).

## Status (2026-06-01) — c11 generality verified, paused
- c11 conditions applied bare to can (`c12_can`) and lemon (`c13_lemon`).
  Generation metrics matched cube (drift 0.056~0.058, TIM 40%, E_dis
  0.0003~0.0004) — **generation is fully object-agnostic, no cube
  dependence**. See `docs/c11_generality_can_lemon.md`.
- c2_lift.py gained `--mesh_for_bounds` (auto-detects cube_size +
  object_z_lower from synth OBJ). Cube path unchanged when arg omitted.
- Three lift-setup bugs found and fixed in v3 of `run_c11_other_lift_verify_v3.sh`:
  (1) Phase-0 settle cylinder roll-out → `--n_settle_sec 0`
  (2) cube_z_offset 0.030 for "LEV" entries wrong — c11/c12/c13 are all
      synth'd with levitate=false (see config.yaml). Drop the offset.
  (3) cube_size hardcoded → use `--mesh_for_bounds`.
  Post-fix: all 6 lift entries (can+lemon) show contact gap < 1mm;
  HELD 2/6 (can idx 101, lemon idx 32).
- **Paused; resume at**: "classify c12 can pool by contact morphology
  (side vs top-cap vs bottom-cap vs edge-ring), compare HELD idx 101
  vs SLIPPED idx 8". Files at `outputs/synth/c12_can/`,
  `outputs/synth/c13_lemon/`, `outputs/lift/c11_other_verify_v3/`.

## Layout
```
third_party/                  external repos (SeqMultiGrasp to be cloned here)
assets/hands/dg5fm/           DG-5F-M assets (copied from cosmax_multigrasp)
  dg5f_right_free.usd         floating-root USD wrapper
  visual/*.dae                28 visual meshes
  urdf/                       URDFs + contact candidates + box.obj
    dg5f_right_primitive.urdf collision = AABB boxes (SeqMultiGrasp-compatible)
    dg5f_right_mesh.urdf      collision = original meshes
    dg5fm_contact_candidates.json  per-link contact sampling points
    meshes/box.obj            unit box used by HandModel for <box> collisions
assets/objects/               (empty — Stage 1: synthetic cube only)
assets/table/                 (empty — added when table integration starts)
envs/                         IsaacLab envs (not yet wired up)
grasp_gen/                    our own grasp-gen code
  diagnostic/                 B0 diagnostic scripts (placement viz, etc.)
scripts/                      runner scripts (synthesis wrapper to be added)
configs/                      synthesis configs
outputs/                      images, .npy grasps, etc. (gitignored)
```

## Conventions inherited from cosmax_multigrasp
- Asset coordinate frame: USD `metersPerUnit=0.01`, `upAxis=Z`.
- Hand rest pose: 4 fingers along link-frame +Z, palm normal +X, thumb
  along link-frame +Y (out the side).
- Joint naming: `rj_dg_{1=thumb, 2=index, 3=middle, 4=ring, 5=pinky}_{1..4}`.
- USD wrapper relative ref path updated for new layout
  (`../../../third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd`)
  — third_party/delto_m_ros2 not yet copied; will be needed before IsaacSim spawn.
- URDF visual mesh paths rewritten from
  `package://third_party/delto_m_ros2/.../visual/<f>.dae`
  to `package://visual/<f>.dae` (local under `assets/hands/dg5fm/visual/`),
  so SeqMultiGrasp's HandModel grandparent rule resolves correctly.

## B0 diagnostic — contact candidate placement bug (found 2026-05-21)

**`assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json` is wrong for
the thumb chain.** Build script
(`cosmax_multigrasp/scripts/build_dg5fm_contact_candidates.py`) assumes
pulp face = link-local +X for every link. That's correct for the 4
fingers (rl_dg_{2,3,4,5}_*) but **wrong for the thumb chain**
(rl_dg_1_2, _1_3, _1_4, _1_tip).

Evidence (mesh AABB asymmetry — bound at 0 on one side, positive on the
other, points to the pulp axis):
- Index tip mesh: X=[-0.0015, +0.0105], Y=[-0.0108, +0.0108], Z=[0, +0.0176].
  Asymmetric in +X → pulp = +X. ✓ matches candidate +X face.
- Thumb tip mesh: X=[-0.0108, +0.0108], Y=[0, +0.0176], Z=[-0.0015, +0.0105].
  Asymmetric in +Z → **pulp = +Z**. Candidates land on +X = the lateral
  (side-of-thumb) face. ✗

Same axis-90°-rotation pattern repeats for thumb proximal/intermediate/
distal: thumb chain pulp is +Z, build script puts candidates on +X.

Likely root cause of prior SeqMultiGrasp failure (5 fingertips 10 cm
outside cube): thumb's optimization target was its own *side* face, not
opposition pulp → optimizer cannot place thumb to wrap a cube held
between thumb and 4-finger pulps.

Diagnostic outputs:
- `outputs/candidates_4view.png` — whole-hand 4-view scatter at rest pose
- `outputs/tips_zoom.png` — per-fingertip link-local zoom with mesh
- `outputs/thumb_vs_index_link_local.png` — side-by-side thumb chain
  vs index chain (most diagnostic for the +X vs +Z mismatch)

Next step (gated on user decision): rebuild candidates JSON with
per-link aware pulp-axis convention (thumb chain → +Z face), then re-
verify with `grasp_gen/diagnostic/visualize_thumb_vs_index.py` before
running synthesis.

## B0 diagnostic — synthesis result (2026-05-21)

After rebuilding candidates JSON with `grasp_gen/diagnostic/build_contact_candidates.py`
(per-link pulp-axis auto-inference from URDF box asymmetry):

- Synthesis: 64 batch × 2500 iter, single cube, `n_contact=4`,
  `initialization_method=multi_grasp`, `qpos_loc` = opposition init
  (thumb_opp = -1.7). Wrapper: `scripts/run_b0_synthesis.sh`.
- Best entry (rank 0): E_fc=0.0001, E_dis=0.018. Thumb tip 12 mm from
  cube surface, index tip 12 mm. Other 3 fingers free (n_contact=4 was
  saturated by thumb + index pairs).
- Rank 1: 4 of 5 fingers within 25 mm (thumb 23, index 15, middle 13,
  ring 21, pinky 45). 5-finger wrap clearly achievable; energy ranking
  currently favors pinch grasps.
- Comparison: prior run with buggy candidates had E_fc=14 and ALL 5
  fingertips 10 cm outside the cube. The candidates fix moves us from
  "hand fails to reach cube" to "hand opposition-wraps cube with
  thumb pulp contact".

Next tunable knobs (B1 follow-up): n_contact >= 5, per-link contact
weight bumping fingers 2–5, possibly a `one-per-finger` contact-index
init that forces distribution across all 5 fingertips. Not in B0 scope.
