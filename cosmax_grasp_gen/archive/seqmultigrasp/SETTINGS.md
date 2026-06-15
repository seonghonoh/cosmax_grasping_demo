# SeqMultiGrasp — verified settings (DG-5F-M, cube_6cm)

Frozen snapshot taken right before the GraspQP transition.
Captures the synthesis configs and the lift-verification thresholds that
were empirically validated during the SeqMultiGrasp era.

---

## 1. Two preserved synth batches

### V8 (`synth_batches/cube_6cm_v8.npy`)
- Source experiment: `b0v8_dg5fm_cube6cm`
- 4-finger, on-ground, side-grasp synthesis
- 128 batch → 26 validated grasps (cumulative success 20.3%)
- Best entry: **idx 16** — the original verified Stage-2 lift case
- Verified in: `verification_logs/c1_idx16/` (and earlier `videos/v8_idx25_LIFT_SUCCESS.mp4`)

### D (`synth_batches/cube_6cm_d.npy`)
- Source experiment: `b0d_dg5fm_topdown_float`
- 5-finger, top-down, **levitate=true** (cube floated in synthesis →
  fingers can reach UNDER cube → geometric form closure)
- 128 batch (Note: info.csv shows synth-success metric = 0 because the
  scoring heuristic was tuned for side-grasps; the 5-finger cages are
  geometrically valid — see 4-view PNGs in poses/)
- Best entry: **idx 64** — 5-finger cage, cube nearly fully encapsulated
- Verified in: `verification_logs/d_idx64_mu0.5/`

---

## 2. Verified lift parameters (idx 64, D batch)

These are the **honest-impedance** controller settings that produced the
form-closure lift at realistic friction. They are the highest-confidence
config to inherit when the new generator (GraspQP) emits its own grasps.

```
--cube_size 0.06
--cube_z_offset 0.020             # cube re-grounded after synth-time levitation
--friction 0.5                    # μ_set=0.5 → μ_eff≈0.5 (PhysX average combine)
--damping 0.5                     # kd
--grip_effort_thumb_flex 0.30     # τ_ff Nm
--grip_effort_thumb_opp  0.25
--grip_effort_fingers    0.15
--lift_dz 0.05
--n_warmup_sec 1.5
--n_settle_sec 0.5
--n_traj_sec 4.0
--approach_dz 0.10
--n_lift_sec 8.0                  # slow 0.05m / 8s
--n_hold_sec 2.0
```

Result (`d_idx64_mu0.5`):
```
cube rose         : +77.0 mm in Z
follow ratio      : 154 % (cube_dz / mount_dz)
cube max rotation : 8.2 deg
cube hold jitter  : 0.67 mm
VERDICT           : grasp HELD (cube followed hand)
```

---

## 3. Empirically discovered lift thresholds

From the friction sweep (`verification_logs/friction_sweep.png`) and the
effort sweep (`verification_logs/effort_at_mu05.png`):

- **`cube rose > 30 mm`** → counts as a lift (not just sliding)
- **`follow ratio > 80 %`** → cube tracks the hand (not pinch-slip)
- **`max rotation < 30 deg`** → not rolling out
- **`hold jitter < 5 mm`** → grip is stable (no oscillation)
- **`peak |τ| < 7.5 Nm`** → not saturating the motor limit

Used as the verdict logic in `scripts/b0_lift.py`.

---

## 4. Grasp-quality filters that worked

Settings that survived ablation on the SeqMultiGrasp batches:

- **`opp_dot >= 0.85`** — thumb-vs-fingers opposition score, the strongest
  single predictor of side-grasp lift success.
  (`opp_dot = -(unit(thumb_pulp) · unit(non-thumb_fingers_mean))`,
  i.e. 1.0 = perfect opposition.)
- **`E_fc < 0.01`** — DFC force-closure residual; gates the rare cases
  where opp_dot looks good but the contacts are degenerate.
- **`E_dis < 0.005 m`** and **`E_pen < 0.001 m`** — synthesizer's own
  contact-distance and penetration thresholds (`thres_dis`, `thres_pen`
  in the synth yaml).

Use only the first two for ranking *after* the synthesizer's own filters.

---

## 5. Hand-friction note (real-world transfer)

PhysX `combine_mode='average'` (default):
```
μ_eff = (μ_cube_set + μ_hand_default) / 2 = (0.5 + 0.5) / 2 = 0.5
```
So `--friction 0.5` here corresponds to a realistic polymer-on-plastic
contact (μ ≈ 0.3 – 0.8). The earlier verified μ_set=2.0 case (idx 16) is
a **sim artifact** — μ_eff there is 1.25, unachievable in hardware. Do
not regress to that as the acceptance criterion.

---

## 6. Synthesis env vars (DG-5F-M)

```
GRASP_SYNTH_HAND_URDF      = assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf
GRASP_SYNTH_CONTACT_CANDS  = assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json
GRASP_SYNTH_TOPDOWN        = 1    # ← required for form-closure (D-style) grasps
```

`qpos_loc` (D batch — deep PIP/DIP curl so fingertips wrap under the
cube; thumb opposed at -1.7 rad):
```
[0,-1.7,0.4,0.25,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5,  0,1.0,0.8,0.5]
```
