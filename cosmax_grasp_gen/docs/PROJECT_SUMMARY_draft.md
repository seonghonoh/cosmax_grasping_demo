# cosmax_grasp_gen — 프로젝트 요약 초안

기술적 사실만 정리한 draft. **의사결정 맥락 / 교훈은 placeholder로 비워두었음**
(사용자가 작성). 수치·파일명·설정은 정확히 반영.

---

## 1. 프로젝트 개요

- 목표: DG-5F-M 5-finger hand 의 grasp pose 생성 + IsaacLab 검증 파이프라인.
- 합성: SeqMultiGrasp (DFC + simulated annealing) 어댑터.
- 검증: IsaacLab 2.3.2 / IsaacSim 5.1.0 의 table-scene lift.
- 결과: cube 6 cm 에 대해 channel `b0v8` 합성 128 entries 중 채택 `idx 16`
  (4-finger antipodal cage, opp_dot 0.955) 가 table-mode lift 통과
  (cube +59.9 mm, follow ratio 120 %).

[**의사결정 맥락 (왜 이 프로젝트?) — placeholder**]

---

## 2. 최종 파이프라인

```
[Synth side]                                  [Sim side]
SeqMultiGrasp                                 IsaacLab table-scene lift
↓ DFC + annealing                             ↑ cube on ground (μ=2.0)
  (sphere-tip URDF,
   Z-up ground patch,
   finger-stratified init)
↓                                             ↑
b0v8 batch (128 .npy entries)                 b0_lift.py
↓                                             ↑
audit (multi3+ / pinch2 / degenerate)         honest impedance:
↓                                             ↑   - target = synth_qpos
opposition_audit (opp_dot ≥ 0.85)             ↑   - τ_ff = grip source
↓                                             ↑   - contact-mask
adopted entry: idx 16                  ──────►↑   - smootherstep slow lift
                                              ↑   - μ=2.0 friction
                                              ↓
                                              VERDICT: grasp HELD
                                              (cube +59.9mm)
```

### Phase 순서 (`scripts/b0_lift.py`):

| Phase | 길이 (s) | 동작 | cube anchor |
|---|---|---|---|
| 0 spawn | 0.1 | hand 펴진 채로 cube 위 spawn (mount = synth_xyz + 10 cm) | ON |
| 1 traj | 4.0 | mount + joints smootherstep 보간 → synth pose | ON |
| 2 settle | 0.5 | synth pose 정착, effort 0 | ON |
| 3 warmup | 1.5 | effort 0 → full ramp | ON |
| 4 hold | 2.0 | anchor 해제, effort 유지 | OFF |
| 5 lift | 8.0 | mount smootherstep z+0.05 m | OFF |
| (final) | ∞ | 최종 state hold (GUI 검사용) | OFF |

[**파이프라인 설계 결정 — placeholder** : 왜 synth + IsaacLab 분리? 왜 phase 이 순서?]

---

## 3. 합성 조건

### Optimizer
| 항목 | 값 |
|---|---|
| 알고리즘 | DFC + simulated annealing (SeqMultiGrasp 원본) |
| n_contact | 4 |
| batch_size | 128 |
| n_iter | 6000 |
| seed | 1 |
| switch_possibility | 0.5 |
| noise_size | 0.005 rad |
| starting_temperature | 18 |
| annealing_period | 30 |
| temperature_decay | 0.95 |
| initialization | `multi_grasp` (우리 patch: finger-stratified) |
| qpos_loc | thumb opp -1.7, fingers MCP +0.5, 나머지 0 |
| jitter_strength | 0.1 |

### Energy weights
| weight | value |
|---|---|
| w_dis | 100 (Allegro default) |
| w_pen | 100 |
| w_spen | 30 |
| w_joints | 1 |

### 통과 threshold
- thres_fc 0.3 / thres_dis 5 mm / thres_pen 1 mm

### Hand 합성 모델
- URDF: `assets/hands/dg5fm/urdf/dg5f_right_sphere_tips.urdf`
- Tip 5개: inscribed sphere collision (r ≈ 0.9 mm)
- 나머지 link: AABB box collision (upstream mesh 기준)
- Contact candidates: 182점, per-link pulp axis 자동 추론
  (thumb pulp = +Z, fingers 2-5 pulp = +X)

### Object
- `cube_6cm`, 6 cm edge
- Table top = cube 바닥 면 (`object_min_z = -0.030 m`)
- 합성 시 `levitate=false`, `ground_offset=0.005`, Z axis (우리 patch)

[**합성 조건 선정 이유 — placeholder** : 왜 cube 6cm? 왜 sphere tip? 왜 Allegro default?]

---

## 4. Cost (energy) 항

```
E_total = E_fc + w_dis·E_dis + w_pen·E_pen + w_spen·E_spen + w_joints·E_joints
```

| Term | 의미 | 단위 |
|---|---|---|
| **E_fc** | Force-closure quality. 선택된 contact wrench들의 ℝ⁶ span 부족분의 norm² | 무차원 |
| **E_dis** | 선택된 contact candidate들과 cube 표면 사이 거리 합 | m |
| **E_pen** | Cube 표면 sample point의 hand mesh 내부 침투 거리 적분 (+ table penetration) | m |
| **E_spen** | 손 link끼리 mesh overlap (self-penetration) | 무차원 (kaolin sdf 기반) |
| **E_joints** | URDF joint limit 밖 slack | rad |

[**E_fc vs opp_dot 의 차이 — placeholder** : 왜 E_fc 만으로 부족? opp_dot의 역할 (escape direction 차단)]

---

## 5. 결과

### 합성 audit (128 entries)
| Metric | 통과 | 비율 |
|---|---|---|
| E_fc < 0.3 | 111 | 86.7 % |
| E_dis < 5 mm | 64 | 50.0 % |
| E_pen < 1 mm | 74 | 57.8 % |
| **전체 통과** | **26** | **20.3 %** |

| Category | 정의 | 개수 |
|---|---|---|
| multi3+ | thumb + ≥ 2 finger 접촉, E_pen < 10 mm | 44 (34.4 %) |
| pinch2 | thumb + 1 finger | 25 (19.5 %) |
| degenerate | 1 finger only | 24 (18.8 %) |
| high_pen | E_pen > 10 mm | 0 |
| other | thumb 없는 contact | 35 (27.3 %) |

### Top opposition entries (opp_dot 정렬)
| idx | fingers | opp_dot | E_fc | E_dis (mm) | E_pen (mm) |
|---|---|---|---|---|---|
| **16** ★ | thumb+index+middle+ring | 0.955 | 0.001 | 1.7 | 0.8 |
| 125 | thumb+index+middle+ring | 0.954 | 0.001 | 2.8 | 2.1 |
| 64 | thumb+middle+pinky | 0.893 | 0.000 | 1.2 | 0.4 |
| 50 | thumb+index+middle | 0.889 | 0.006 | 2.1 | 1.6 |
| 87 | thumb+index+middle+ring | 0.869 | 0.003 | 3.0 | 2.3 |
| 30 | thumb+index+middle+ring+pinky | 0.845 | 0.114 | 1.4 | 0.5 |
| 79 | thumb+index+middle+ring+pinky | 0.833 | 0.001 | 1.3 | 0.6 |
| 35 | thumb+index+middle+ring+pinky | 0.817 | 0.000 | 2.9 | 2.0 |
| 127 | thumb+index+middle+ring+pinky | 0.786 | 0.002 | 1.8 | 0.4 |
| 109 | thumb+middle+ring | 0.759 | 0.013 | 8.2 | 1.6 |
| 86 | thumb+index+middle+pinky | 0.754 | 0.001 | 0.7 | 1.3 |

★ 채택. 4-finger antipodal cage. PNG: `outputs/result/poses/idx16_4view.png`.

[**채택 기준 의사결정 — placeholder** : opp_dot 임계 0.85 결정 근거, E_fc 외 metric 추가한 이유]

---

## 6. 누적 fix 표

채택 파이프라인까지 누적된 fix들 (각각 problem → solution):

| # | 발견 | 문제 | 해결 | 효과 |
|---|---|---|---|---|
| 1 | Contact candidates pulp axis 일률적 +X 가정 | thumb pulp 옆면에 점 배치 (mesh와 90° 회전) | `build_contact_candidates.py` 가 box AABB 비대칭으로 per-link 자동 추론 | thumb candidate 정확한 pulp 면에 배치 |
| 2 | Tip collision box AABB vs mesh tip | candidate가 box 안 1.67 mm → high_pen 70 % | `make_sphere_tip_urdf.py` 가 inscribed sphere로 tip collision 교체 | high_pen 70 % → 0 % |
| 3 | Y-up vs Z-up 좌표계 mismatch | upstream ground term이 Y axis (`hand_verts[:, :, 1]`) — 우리 Z-up이라 다른 축 | `_patch_energy_ground_to_z` 가 axis 2 (Z) 로 monkey-patch | finger 바닥 안 뚫음, multi3+ 8.6 → 34.4 % |
| 4 | Cube 4.2 cm | DG-5F-M 손 크기에 너무 작음 | `make_scaled_cube.py` 로 cube_6cm 생성 | DFC pass 0 → 26 (20.3 %) |
| 5 | Annealing의 contact 재할당이 degenerate로 수렴 | 한 finger 에 contact 4개 몰림 | `_install_dg5fm_init` 의 finger-stratified initialization | 다양한 multi-finger entries |
| 6 | IsaacLab joint limit 미적용 | rj_dg_*_3 가 +12 rad 까지 회전 (URDF limit ±π/2 무시) | `solver_velocity_iteration_count=0 → 4` (env config) | joint wind-up 14× 감소 |
| 7 | `set_*_target` 만으론 PhysX 에 안 들어감 | warmup ramp 가 joints 안 움직임 | `step()` 에 `hand.write_data_to_sim()` 추가 | joint target 정상 추적 |
| 8 | Effort sign mismatch | 일률적 positive effort 가 음수 synth_qpos joint를 펴짐 방향으로 밀음 | `_signed_eff` 가 synth_qpos sign에 맞춰 effort 방향 결정 | finger curl 방향 정확 |
| 9 | 모든 finger에 effort | 안 닿은 finger 가 air에서 굴곡 → 손 출렁임 | `contact_mask` (gap < 15mm) — 닿은 finger 만 effort | hold jitter 감소 |
| 10 | Position PD overshoot push trick 거부 | sim trick (target = cube 너머) — real 과전류 | honest impedance: target = synth_qpos 그대로, τ_ff 만 grip source | real-transferable 유지 |
| 11 | Self-collision 활성 시 thumb 밀려남 | synth pose의 finger-팜 self-overlap이 PhysX self-col 으로 thumb 100 mm+ 밀어냄 | `enabled_self_collisions=False` (env config) | thumb contact 유지, 5-finger cage 가능 |
| 12 | Critical damping over-tuning | kd=1.0/2.0 에서 finger sluggish, cube 못 따라감 | kd=0.5 sweep best | 0.7 mm hold jitter |
| 13 | Anchor 해제 충격 spike | floating 모드에서 cube 5 mm 자유낙하 → bounce → grip pre-load | `--table` 모드: ground_z = cube_bottom (낙하 0 mm) | impact artifact 제거 |
| 14 | Thumb opposition 약함 → cube escape upward | E_fc 낮아도 cube가 grip에서 위로 squirt | `opp_dot ≥ 0.85` 추가 filter (thumb이 finger들 반대편 = antipodal cage) | escape direction 차단 |
| 15 | Lift 동역학 시 cube slip | smootherstep linear ramp 에서도 friction borderline | μ=0.5 default → μ=2.0 (`RigidBodyMaterialCfg`), lift_dz 0.20 → 0.05, lift_sec 2.0 → 8.0 | friction 여유, joint lag 없음 |

[**왜 이 fix들이 필요했는지 / 어떤 순서로 발견했는지 — placeholder**]

---

## 7. 검증 결과 수치

### 채택 lift (`v15_TABLE_LIFT_SUCCESS`, `scripts/b0_lift.py` 명령 §4-A 참조)

| Metric | Value |
|---|---|
| Mount lifted | +50.0 mm (target 50 mm) |
| **Cube rose** | **+59.9 mm** (mount 보다 큼) |
| **Follow ratio** | **120 %** |
| Cube max rotation | 18.7° (hold phase) |
| Cube lateral drift | 15.2 mm |
| Hold jitter | 1.8 mm |
| Lift saturation | clipped steps (effort_limit 7.5 도달) 0/480 |
| VERDICT | grasp HELD (cube followed hand) |

### Floating vs table 비교 (idx 16, 동일 효력)
| Mode | Cube rose | Cube angle | Jitter | 비고 |
|---|---|---|---|---|
| floating (anchor 해제 5 mm 낙하) | -5 mm | 22° | 1.4 mm | cube 떨어짐 (충격 pre-load 없으면 grip 못 잡음) |
| **table (낙하 0 mm)** | **+59.9 mm** | 19° | 1.8 mm | ★ honest lift |

### Effort sweep (table, idx 79, lift_dz=0.1/4s)
| Effort scale | Cube angle | Jitter | Lateral | Cube rose |
|---|---|---|---|---|
| 1.0× (Stage 1) | 92.5° | 6.8 mm | 119 mm | 0 |
| 0.5× | 31.9° | 1.0 mm | 18.8 mm | 0 |
| 0.3× | 18.7° | 1.4 mm | 12.0 mm | 0 |
| 0.2× | 10.1° | 0.7 mm | 7.8 mm | 0 |

(채택 stack은 0.5× + slow lift μ=2.0 + idx 16)

[**검증 결과 의미 / 한계 — placeholder** : 이 결과가 real DG-5F-M 으로 어디까지 transfer? 어떤 시나리오에서 한계?]

---

## 8. 검증된 산출물 위치

| 파일 | 내용 |
|---|---|
| `outputs/result/synthesis_report.md` | 합성 조건 + 결과 + 선정 기준 (한글) |
| `outputs/result/synthesis_report_en.md` | 영문판 |
| `outputs/result/poses/idx*_4view.png` | top opposition entries 4-view PNG (11개) |
| `outputs/videos/v15_TABLE_LIFT_SUCCESS.mp4` | 채택 lift 영상 (μ=2.0, 8s slow lift) |
| `outputs/b0_lift/v8_idx55_timeline.png` | anchor OFF 충격 spike 시각 (floating diagnostic) |
| `outputs/b0_lift/v9b_table_timeline.png` | table 모드 cube angle 시계열 |
| `third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy` | 합성 결과 raw (128 entries) |

---

## 9. 의사결정 맥락 / 교훈 (placeholder)

사용자가 작성. 후보 항목:

- [ ] 왜 SeqMultiGrasp 채택? 다른 합성기 (PointNetGPD, GraspIt, DexGraspNet 등) 검토 결과?
- [ ] 왜 IsaacLab? MuJoCo / SAPIEN / Bullet 비교?
- [ ] 합성 → 검증 분리 vs RL end-to-end 의사결정
- [ ] 좌표계/cube 크기/sphere-tip 등 "외부 reference (Allegro)" 와의 mismatch 발견 과정 — 디버깅 경험에서 얻은 일반 원칙
- [ ] Push trick 거부의 의미 — sim trick vs real-transferable 원칙
- [ ] opp_dot 필터의 도입 — E_fc 단일 metric의 한계와 보완
- [ ] μ=2.0 의 정당성 — real DG-5F-M finger pad / 일반 object 표면의 friction 값과 비교
- [ ] 측정 < GUI 의 의미 — 수치만 보면 놓치는 실패 mode (cube rotation/lateral) 사례
- [ ] anchor 충격 artifact 발견 — sim의 "가짜 성공" 패턴들과 검증 방법
- [ ] Stage 1 → Stage 2 → Stage 3 로 가는 길에서 이번 grasp pose generation 의 위치
- [ ] DG-5F-M kinematic 특성 (5 finger, thumb axis 다름) 이 합성/검증에 미친 영향
- [ ] Real DG-5F-M transfer 시 추가로 고려할 것 (current → torque 변환, gear efficiency, 통신 지연 등)

---

## 10. 후속 작업 후보 (range to be defined)

[**후속 작업 우선순위 / 범위 — placeholder**]

- [ ] 다른 object 합성 + lift (bunny, duck, lemon, bottle)
- [ ] Object size sweep (cube_5cm, cube_7cm) 안정 범위 측정
- [ ] Stage 2: Franka Panda + DG-5F-M arm motion planning + grasp 통합
- [ ] Stage 3: in-hand rearrangement (multi-object sequential grasp)
- [ ] Real DG-5F-M transfer + ros2_control current 매핑
- [ ] RL (dexsuite) 비교 평가
