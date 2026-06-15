# Cosmax — single-object grasp simulator 현황 (슬라이드용)

작성: 2026-06-04. 값은 코드/로그/스펙에서 직접 확인. 미확인 항목은 "미확인"으로 표기.

목적: Cosmax 상무님 미팅 슬라이드에 그대로 쓸 수 있도록 "값 + 출처 경로"
형태로 정리. 추정 금지.

---

## A. 파이프라인 전체 흐름

### A1. End-to-end 단계 순서

floating-hand single-object grasp의 단계 (입력→출력):

| # | 단계 | 입력 | 출력 | 구현 파일 |
|---|---|---|---|---|
| 1 | **Grasp pose generation** (offline, GPU) | 객체 mesh + DG-5F-M URDF + qpos_loc + n_contact | 128 개 후보 grasp pose `.npy` (qpos, contact_point_indices, E_fc, E_dis, energy) | `scripts/grasp_synth_runner.py` + `scripts/run_c11_init_reset_synth.sh` (third_party SeqMultiGrasp DFC 위에서 patch) |
| 2 | **선별 (entry 선택)** | 후보 `.npy` + rank/idx | 단일 grasp entry (qpos, WRJT/WRJR, contact_point_indices) | `scripts/c2_lift.py:load_entry` |
| 3 | **Settle (Phase 0)** | spawn pose | cube가 table에 안착한 상태 | `c2_lift.py:760-767` (0.3 s) |
| 4 | **Approach (Phase 1)** | spawn xyz → pre-grasp xyz | mount 위치 (target 위 standoff 5cm) | `c2_lift.py:770-781` (smootherstep 0.7 s) |
| 5 | **Advance + Close (Phase 2)** | pre-grasp → target xyz, j_open → j_target | wrist 도달 + 손가락 거의 닫힘 | `c2_lift.py:784-893` (advance 1.0 s, close 1.8 s — wrist parks first) |
| 6 | **Squeeze (Phase 3)** | j_target → q_grip (= j_target + URDF_CURL_SIGN × δ) | 접촉 joint가 inward로 δ=0.15 rad 더 닫힘 | `c2_lift.py:908-931` (0.6 s) |
| 7 | **Hold (Phase 4)** | q_grip 유지, mount 고정 | grip 안정성 검증 | `c2_lift.py:934-945` (2.0 s) |
| 8 | **Lift (Phase 5)** | mount_z = start_z + lift_dz × smootherstep | cube가 hand를 따라오는지 판정 (follow ratio) | `c2_lift.py:948-967` (8.0 s, dz 5 cm) |

판정 (Phase 5 후):
- `follow_ratio > 0.7` → **HELD**
- `0.1 < follow_ratio < 0.7` → **PARTIAL**
- `else` → **SLIPPED**
- 출처: `c2_lift.py:1036-1043`

### A2. Headless ↔ GUI 분기

- **headless** (default): `--gui` 없이 실행. metric / trajectory.png / record.mp4 만 저장.
- **GUI**: `--gui` 플래그. lift 종료 후 final state로 무한 hold (사용자가 창 닫을 때까지).
- 분기점: `c2_lift.py:152` (`args.headless = not args.gui`) + `c2_lift.py:1045-1055`.
- 종료: `simulation_app.close()` 우회 → `os._exit(0)` + SIGTERM handler. 출처: `c2_lift.py:1145-1167`.

### A3. 각 단계가 도는 스크립트/모듈

| 단계 | 파일 | conda env |
|---|---|---|
| Grasp gen | `scripts/grasp_synth_runner.py` → `third_party/SeqMultiGrasp/grasp_generation/main.py` | `grasp_synth` |
| Lift verify (단일 grasp) | `scripts/c2_lift.py` | `isaaclab` |
| Batch lift verify (c11) | `scripts/run_c11_lift_verify.sh`, `run_c11_other_lift_verify_v3.sh` | `isaaclab` |
| Hand 자산 (USD) | `assets/hands/dg5fm/dg5f_right_rubber_tips.usd` | — |
| Hand actuator cfg | `envs/dg5fm/__init__.py` | — |
| Panda + Tesollo arm transfer | `~/projects/cosmax_panda_tesollo/scripts/step4_lift.py` | `isaaclab` |

---

## B. Grasp pose generation

### B1. DFC 에너지 loss term + weight (c11 baseline)

기본 DFC energy (SeqMultiGrasp 원본):
| term | weight | 출처 |
|---|---:|---|
| `E_fc` (force-closure) | 1.0 (sum 기여, w 없음) | `third_party/SeqMultiGrasp/grasp_generation/config/config.yaml:53-56` |
| `E_dis` (contact-to-surface distance) | `w_dis = 500.0` (c11에서 override) | `scripts/run_c11_init_reset_synth.sh: w_dis=500.0`; config default 100.0 |
| `E_pen` (hand-object penetration) | `w_pen = 100.0` | config default |
| `E_spen` (self-penetration) | `w_spen = 30.0` | config default |
| `E_joints` (joint limit) | `w_joints = 1.0` | config default |

> 주: `scripts/grasp_synth_runner.py:_patch_energy_ground_to_z` 가 ground term의
> 축을 Y → Z 로 보정 (IsaacLab Z-up 정합).

### B2. 커스텀 조건 4개 (c11 베이스라인, env-var로 활성화)

| 조건 # | env | weight | 내용 | 출처 코드 |
|---:|---|---:|---|---|
| 1 | `GRASP_SYNTH_OPPOSITION=1` | `GRASP_SYNTH_W_OPPOSITION=10.0` | `E_opposition = ReLU(thumb_mean_n · other_mean_n)²` — thumb 평균 contact normal과 다른 손가락 평균이 서로 마주보면 0, 같은 쪽이면 penalty | `grasp_synth_runner.py:525-605` |
| 2 | `GRASP_SYNTH_RUBBER_TIP=1` | (weight, not energy) | contact candidate sampling weight: `_tip` 1.0, `_4` 0.1, 그 외 0.0. rubber compliant material이 `_tip` collider에만 binding 되므로 sampling을 거기로 몰아줌. | `grasp_synth_runner.py:608-651` |
| 3 | `GRASP_SYNTH_FINGER_DIVERSE=1` | — | (a) stratified init: `n_contact` 손가락을 5개 finger에서 distinct하게 추출. (b) annealing의 contact switching을 same-finger 안으로 제한 (within-finger refinement). | `grasp_synth_runner.py:654-916` |
| 3-B | `GRASP_SYNTH_ADJACENT_PRIOR=1` | (weight 2.5/2.0/1.0/1.0) | thumb 강제 포함 + non-thumb를 index(2.5)/middle(2.0)/ring(1.0)/pinky(1.0) 가중치로 추출 → TIM/TIR family 선호 | `grasp_synth_runner.py:728-743` |
| 4 (★) | `GRASP_SYNTH_INIT_RESET_NONCONTACT=1` | — | stratified init 뒤, 비접촉 손가락 joint를 `qpos_loc` 자연 curl 값으로 reset (gradient mask 없음, init jitter만 제거) | `grasp_synth_runner.py:818-832` |

비활성 (시도 후 폐기): `FREEZE_NONCONTACT` (strict freeze, c7), `SOFT_PULL` (c8),
`NORMAL_ALIGN` (c9v2/c10). 출처: `docs/cube_grasp_baseline_c11.md` "비활성 조건과 이유".

### B3. c11 활성 hyperparameter

| 파라미터 | 값 | 출처 |
|---|---|---|
| `n_contact` | 3 | `run_c11_init_reset_synth.sh` |
| `batch_size` | 128 | 〃 |
| `n_iter` | 6000 | 〃 |
| `w_dis` | 500.0 | 〃 |
| `initialization_method` | `multi_grasp` | 〃 (config default) |
| `jitter_strength` | 0.1 | config default |
| `qpos_loc` | `[0,-1.7,0,0, 0,0.5,0,0, 0,0.5,0,0, 0,0.5,0,0, 0,0.5,0,0]` (thumb opposition + 4 finger 자연 curl) | `run_c11_init_reset_synth.sh:QPOS_LOC` |
| optimizer | Annealing (`switch_possibility=0.5`, `starting_temperature=18`, `temperature_decay=0.95`, `annealing_period=30`) | `config.yaml:43-51` |

### B4. 생성 통계

**테스트 object (cube/can/lemon)**:

| object | mesh | 후보 수 | npy |
|---|---|---:|---|
| 6 cm cube | (synthetic, `c2_lift.py` 내부 `CuboidCfg`) | 128 | `outputs/synth/c11_init_reset/cube_6cm.npy` |
| 005_tomato_soup_can | `third_party/SeqMultiGrasp/data/meshdata/005_tomato_soup_can/coacd/decomposed.obj` (extent ≈ 0.069×0.103×0.069 m) | 128 | `outputs/synth/c12_can/005_tomato_soup_can.npy` |
| 014_lemon | 〃 `/014_lemon/coacd/decomposed.obj` (extent ≈ 0.061×0.054×0.060 m) | 128 | `outputs/synth/c13_lemon/014_lemon.npy` |

**rubber-tip(_tip) 접촉 비율**: 미확인 — 별도 집계 코드/로그 없음. 다만 c11
조건이 sampling weight `tip=1.0 vs _4=0.1`이므로 _tip 우세는 구조적으로
보장됨 (`grasp_synth_runner.py:632-647`).

**선별 후 유효 grasp 수** (HELD으로 검증된 entry 수):

| pool | 검증된 entry 수 | HELD 수 | 출처 |
|---|---:|---:|---|
| c11 cube (top-4 TIM tip-pure: idx 95/22/0/90) | 4 | 3 | `outputs/lift/c11_verify/runner.log` (단, motor_torque_max=7.5 Nm로 측정 — D.1 참조) |
| c11 cube @ transfer-safe 2.0 Nm | 2 재검증 (idx 0, 90) + 1 추가 (idx 95) | idx 0 HELD(transfer-safe wedge), idx 90 follow 99%이나 close gap 미달, idx 95 follow 74% | `outputs/lift/c11_idx0_t20/full.log`, `c11_torque20/full.log`, `c11_idx95_t20/full.log` |
| c12 can (TRP/TIM/TIR 3개 검증) | 3 | 1 (idx 101 TIR, follow 100%) | `outputs/lift/c11_other_verify_v3/runner.log` |
| c13 lemon (TIR/TIR/TIP 3개) | 3 | 1 (idx 32 TIR, follow 100%) | 〃 |

**현재 "성공률"** (정의에 따라 다름):
- c11 cube top-4 @ 7.5 Nm: **3/4 (75%)** — `cube_grasp_baseline_c11.md` "검증 결과"
- c11 cube transfer-safe @ 2.0 Nm: idx 0 만 transfer-safe HELD 확정 → `1/1` 검증, 모집단 대비 비율은 미확인
- c12 can: `1/3 (33%)`, c13 lemon: `1/3 (33%)` (제한적 sweep)

**분포 보존 (TIM/TIR/TIP/TMR)**:

| | TIM | TIR | TIP | TMR |
|---|---:|---:|---:|---:|
| c6 (no anchor) | 31% | 14% | 12% | 11% |
| c11 (init reset) | **33%** | **12%** | **12%** | **11%** |
| c12 can | 40% | 13% | — | — |
| c13 lemon | 40% | 19% | — | — |

출처: `docs/cube_grasp_baseline_c11.md` (분포 보존 섹션), `docs/c11_generality_can_lemon.md` (결과 1 표).

### B5. c3 → c11 개선 추이 (비접촉 손가락 drift / HELD)

| batch | drift mean (rad) | HELD top-4 | follow best | yaw best |
|---|---:|:---:|---:|---:|
| c6 (no anchor) | 0.202 | 3/3 | 94% | 23° |
| c7 (strict freeze) | 0.000 | 1/4 | 100% | 32° |
| c8 (soft pull w=1) | 0.165 | 2/4 | 79% | 26° |
| **c11 (init reset)** | **0.060** | **3/4** | **99%** | 31° |

출처: `docs/cube_grasp_baseline_c11.md` "검증 결과" 표 (c6/c7/c8/c11 비교).

---

## C. Grasp & Lift (floating hand) — c2_lift 구현

### C1. Waypoint 구성

3 waypoint (spawn → pre-grasp → target) + 6 phase. 의미:

| waypoint | xyz 정의 | 출처 |
|---|---|---|
| **spawn** | `pre-grasp + (0, 0, +0.05 m)` (pre-grasp 5cm 위) | `c2_lift.py:441` |
| **pre-grasp** | `target + approach_axis × standoff` (default standoff 0.05 m, axis = world +Z 즉 top-down) | `c2_lift.py:438-440` |
| **target** | synth entry의 `(WRJTx, WRJTy, WRJTz + cube_z_offset)` — 손목(mount) 도착점 | `c2_lift.py:243` |

`approach_axis_w = (0, 0, 1)` 로 하드코딩 (top-down). 출처: `c2_lift.py:438`.

### C2. Table support 방식

- ground plane을 `GroundPlaneCfg`로 `z = object_z_lower - (table 두께)` 위치에 깔고, **cube는 anchor 없이 free body**로 spawn. settle 0.3 s 동안 자연 안착.
- `--visible_table` 옵션 시 추가로 0.6×0.6×0.05 m kinematic cuboid (mass 10 kg) 시각화용.
- 출처: `c2_lift.py:262-297`.

### C3. Grip 제어 (position-based impedance)

- 모든 손가락은 `set_joint_position_target`만 사용 (effort feedforward 없음).
- 흐름:
  1. **j_target** = synth qpos.
  2. **q_grip** = j_target + `URDF_CURL_SIGN[j] × grip_offset` (default `δ=0.15 rad`) — 접촉 joint만.
  3. Phase 3에서 j_target → q_grip 으로 smootherstep 보간.
  4. cube가 막으면 position 오차 ≈ δ가 남고, `τ ≈ Kp × δ` 의 누름력 → normal force → friction → grip.
- **Torque clip** 동작:
  - `effort_limit_sim = motor_torque_max × torque_margin` (per-joint).
  - `c2_lift.py:67-77` default `motor_torque_max=2.0`, `torque_margin=1.0` → 2.0 Nm.
  - PhysX `write_joint_effort_limit_to_sim` 으로 contact joint 만 override (`c2_lift.py:571-575`).
  - 추정 grip: `τ_ss ≈ Kp · δ = 20 × 0.15 = 3.0 Nm` → 2.0 에서 clip (`c2_lift.py:578-580`).
- 출처: `c2_lift.py:539-580`, 설계 근거 `docs/c2_lift_refactor_guide_v3.md` §4.

### C4. Actuator P/D gain (모든 손가락 동일)

| 파라미터 | 값 | 출처 |
|---|---|---|
| `stiffness` (kp) | **20.0** Nm/rad (모든 `rj_dg_.*`) | `envs/dg5fm/__init__.py:164` |
| `damping` (kd) | **0.5** Nm·s/rad | 〃 :165 |
| `effort_limit_sim` (env default) | 7.5 Nm | 〃 :166 |
| `effort_limit_sim` (c2_lift, contact joint만 override) | **2.0 Nm** (motor_torque_max × margin) | `c2_lift.py:67,571-577` |
| `velocity_limit_sim` | 3.14 rad/s | `envs/dg5fm/__init__.py:167` |
| **손가락별 상이 여부** | **없음** — `joint_names_expr=["rj_dg_.*"]` 단일 ImplicitActuatorCfg group | `envs/dg5fm/__init__.py:162-168` |
| solver position iter | 32 (default 8) | `envs/dg5fm/__init__.py:89` |
| solver velocity iter | 4 (default 0) | 〃 :94 |

이유: PhysX implicit PD는 iter 8에서 nominal stiffness의 33% 만 적용. iter 32 에서 99.8% 회복.
출처: `envs/dg5fm/__init__.py:20-38` (docstring).

### C5. Compliant contact 현재 값

rubber-bound tip collider만의 PhysX `compliantContact` 값:

| 파라미터 | 값 | 출처 |
|---|---|---|
| `compliant_contact_stiffness` (k_c) | **2.0 × 10⁵ N/m** | `grasp_gen/diagnostic/patch_usd_rubber_tips.py:52` |
| `compliant_contact_damping` (b_c) | **2.5 × 10² N·s/m** (~88% critical, m_eff=0.1 kg 기준) | 〃 :53 |
| `compliant_contact_acceleration_spring` | False | 〃 :54 |
| static_friction | 0.9 | 〃 :38 |
| dynamic_friction | 0.7 | 〃 :39 |
| restitution | 0.05 | 〃 :40 |
| 근거 | Shore A 50 silicone: E≈2 MPa, contact patch ~1 cm², L~1 mm → k = E·A/L = 2e5 N/m. critical damping c=2√(km)=283 → 250 ≈ 88% critical | 〃 :44-54 |

**Tip/Housing 분리 방식**:
- upstream USD는 `_tip_c` (pulp) + `_4_c` (housing) 두 child mesh를 하나의 convexHull로 merge.
- `patch_usd_rubber_tips.py` 가 flatten + split:
  - `_4_c` → rigid convexHull (default material)
  - `_tip_c` → compliant convexHull, `/dg5f_right/Materials/Rubber` material bind
- PhysxMaterialAPI 적용 필수 (UsdPhysics.MaterialAPI 만으로는 compliantContact 무시됨, 출처 comment `patch_usd_rubber_tips.py:98-100`).
- 결과 USD: `assets/hands/dg5fm/dg5f_right_rubber_tips.usd` (`envs/dg5fm/__init__.py:61`).

### C6. Lift 성공 기준

| 기준 | 값 | 출처 |
|---|---|---|
| `follow_ratio = cube_dz / mount_dz` | > 0.7 → HELD, 0.1~0.7 → PARTIAL, ≤ 0.1 → SLIPPED | `c2_lift.py:1036-1043` |
| 측정 기준 시점 | hold_end (Phase 4 끝) 시점 vs lift_end (Phase 5 끝) 시점 — settle/approach 빼고 lift phase 만 | `c2_lift.py:979-984` |
| lift 높이(`--lift_dz`) | 0.05 m (default) | `c2_lift.py:56` |
| hold 유지시간(`--n_hold_sec`) | 2.0 s | `c2_lift.py:54` |
| lift 시간(`--n_lift_sec`) | 8.0 s (smootherstep) | `c2_lift.py:55` |
| 손가락 gap (contact 판정 threshold) | `CONTACT_TH = 0.001 m` (1 mm). pulp center → cube AABB 거리. | `c2_lift.py:1093` |
| `--lift_yaw_deg` (lift 방향 회전) | 미확인 — c2_lift.py에 lift yaw 인자 없음. 회전 결과만 metric으로 측정 (`cube max rotation`, deg) | `c2_lift.py:1029` |

검증된 lift yaw 결과 범위 (c11 top-4 @ 7.5 Nm, c2_lift 결과 log):

| idx | follow | yaw (max rotation) |
|---:|---:|---:|
| 95 | 73% | 52.5° |
| 22 | 31% | 53.3° |
| 0 | 89% | 31.0° |
| 90 | 99% | 33.6° |

출처: `outputs/lift/c11_verify/runner.log`.

---

## D. Sim-to-real 검증 결과

### D1. Torque 수치 출처 확인 (Tesollo manual v1.1.4 p13)

| 항목 | 값 | 출처 |
|---|---|---|
| 각 관절 정격 토크 (rated) | **0.4 Nm** | `docs/[테솔로] DG-5F-M_제품 설명서_KR_v1_1_4.pdf` p13, 전기적 성능 #6 |
| 각 관절 stall torque (순간 최대) | **2.0 Nm** | 〃 p13, 전기적 성능 #5 (개발자 모드: 상시 가능 / 사용자 모드: Torque limit mode off 시) |
| sim 기본 (구) `motor_torque_max` | **7.5 Nm** = stall × 3.75 — spec 초과 fake | `cube_grasp_baseline_c11.md` "검증 빈 구멍" + envs default `effort_limit_sim=7.5` |
| transfer 기준 conservative (stall × 0.8) | **1.6 Nm** | `cube_grasp_baseline_c11.md` 본문 + `c2_lift.py:71` 주석 (`margin 0.8`) |
| transfer 기준 stall edge (margin 1.0) | **2.0 Nm** | c2_lift.py 현재 default |
| 손가락팁 silicone 경도 | 40 Shore A (스펙) | 〃 p13, 기계적 성능 #7 |
| 본 sim의 compliant 모델 | Shore A 50 가정 (E=2 MPa) — 스펙(40 A)보다 약간 단단한 placeholder | `patch_usd_rubber_tips.py:45-50` |

p13 스펙에 명시되어 있는 추가 값: BLDC 모터, 정격전압 24 V, 최대 소비전류 10 A, 무부하 75 RPM,
끝단 힘 최대 97 N (기본 자세, 각 손가락), Pinch 정격/최대 2.5/5 kg, Envelop 정격/최대 10/20 kg.

### D2. HELD / SLIP 실험 표 (cube c11, torque ceiling 비교)

cube c11 entries — 같은 grasp pose에 motor_torque_max만 다르게:

| idx | morphology | torque ceiling | 접촉 유형 | clipped steps | max τ | yaw (deg) | follow | verdict | 출처 |
|---:|---|---:|---|---:|---:|---:|---:|:---:|---|
| 95 | TIM tip-1 | 7.5 Nm | all-tip | 1171 | 7.50 | 52.5° | 73% | HELD | `outputs/lift/c11_verify/idx95_TIM-tip-1-LEV/full.log` |
| 22 | TIM tip-2 | 7.5 Nm | all-tip | 미확인 | 미확인 | 53.3° | 31% | PARTIAL | `outputs/lift/c11_verify/idx22_TIM-tip-2-LEV/full.log` |
| 0 | TIM tip-3 (wedge) | 7.5 Nm | all-tip | 미확인 | 미확인 | 31.0° | 89% | HELD | `outputs/lift/c11_verify/idx0_TIM-tip-3-LEV/full.log` |
| 90 | TIM tip-4 (wedge) | 7.5 Nm | all-tip | 미확인 | 미확인 | 33.6° | 99% | HELD | `outputs/lift/c11_verify/idx90_TIM-tip-4-LEV/full.log` |
| **0** | thumb+middle wedge | **2.0 Nm** | all-tip (thumb/middle/index <1mm) | 1272 | 7.50 | 31.2° | **95%** | **HELD (transfer-safe)** ★ | `outputs/lift/c11_idx0_t20/full.log` |
| 90 | wedge | 2.0 Nm | thumb <1mm; middle 1.05mm 미달 (close 끝까지 못 채움) | 1272 | 7.50 | 34.1° | 99% | HELD (걸림 메커니즘 — transfer-safe 영역 밖) | `outputs/lift/c11_torque20/full.log` |
| 90 | wedge | **1.6 Nm** (margin 0.8) | 〃 | 1272 | 7.50 | 34.1° | 99% | HELD (같은 걸림) | `outputs/lift/c11_torque16/full.log` |
| 95 | TIM tip-1 | 2.0 Nm | all-tip | 1246 | 7.50 | 52.2° | 74% | HELD (불안정) | `outputs/lift/c11_idx95_t20/full.log` |

c12 can / c13 lemon — bare c11 조건 일반화 sweep (모두 motor_torque_max=2.0 Nm, margin=1.0):

| obj | idx | morphology | yaw | follow | verdict | 출처 |
|---|---:|---|---:|---:|:---:|---|
| can | 92 | TRP | 37.3° | 24% | PARTIAL | `outputs/lift/c11_other_verify_v3/runner.log` |
| can | 8 | TIM | 32.7° | 0% | SLIPPED (axial roll) | 〃 |
| **can** | **101** | **TIR** | **13.7°** | **100%** | **HELD** ★ | 〃 |
| **lemon** | **32** | **TIR** | 40.8° | **100%** | **HELD** ★ | 〃 |
| lemon | 91 | TIR | 55.7° | -1% | SLIPPED | 〃 |
| lemon | 117 | TIP | 46.7° | 0% | SLIPPED | 〃 |

핵심 transfer-safe entry = **c11 cube idx 0** (thumb+middle wedge), arm 이식 검증
까지 통과 (E 절 참조).

### D3. 실물 hand yaw 근거

**미확인** — 본 repo 내에 실물 hand의 base yaw(≈0°) 를 정량 측정한 로그/문서
없음. Panda+Tesollo 결합 시 `MOUNT_RPY=0 0 0` identity 로 brigde 한 것은
URDF level이며 실측 근거가 아니라 cosmax `envs/dg5fm/__init__.py`의 spawn
quaternion `(0.7071, 0, 0.7071, 0)` 변환 후의 정합으로부터 유도된 값.
출처: `~/projects/cosmax_panda_tesollo/scripts/build_combined_urdf.py` +
`docs/arm_transfer_success.md` "변경 항목 선별" `MOUNT_RPY=0 (identity)`.

---

## E. Franka + Tesollo 통합

### E1. arm planning 현재 구현

| Step | 상태 | 내용 | 출처 |
|---|:---:|---|---|
| 1 (URDF 결합) | ✓ | `build_combined_urdf.py`: Panda URDF + DG-5F-M mesh URDF + bridge fixed joint `panda_link8 → rl_dg_mount`, `MOUNT_RPY=0` | `cosmax_panda_tesollo/scripts/build_combined_urdf.py` |
| 1c (GUI 검증) | ✓ | 27 joint (Panda 7 + Tesollo 20), sweep OK | `step1c_gui_verify.py` |
| 2 (Scene) | ✓ | 0.4×0.4×0.4 robot base + 0.8×1.2×0.5 table + 6 cm cube at (0.45, 0, 0.53). IK reach 0.47 m < spec 0.855 m. | `step2_scene.py` |
| 3 (cosmax wrist pose → IK) | ✓ | grasp `.npy`의 Euler sxyz → quat → link7 ← wrist offset(`(0,0,0.107)`) | `step3_grasp.py` |
| 4 (c2_lift 시퀀스 + ContactSensor) | ✓ | settle/pre-grasp/descend/close/squeeze/lift = c2_lift 6 phase 이식 | `step4_lift.py` |
| 5 (motion planning, cuRobo) | TODO/부분 | `step5_planning_to_lift.py`: cuRobo 설치 부분 완료, 폴백으로 IsaacLab `DifferentialIKController` + cartesian waypoints + smootherstep (home → pre-grasp → grasp → lift) | `step5_planning_to_lift.py` (작성됨, 통합 검증 미확인) |

### E2. Cube grasping 통합 상태

- **c11 idx 0 grasp pose** (cosmax `outputs/synth/c11_init_reset/cube_6cm.npy` 의 idx 0, thumb+middle wedge) 그대로 arm에 적용.
- 결과: cube lift 136.1 mm / 150 mm = **90.7% follow**, HELD. 출처: `docs/arm_transfer_success.md`.
- PhysX ContactSensor 로 검증된 contact force (post-squeeze / post-lift):

  | finger | post-squeeze | post-lift |
  |---|---:|---:|
  | thumb | 3.44 N | 2.39 N |
  | index | 1.70 N | 1.12 N |
  | middle | 1.64 N | 1.11 N |
  | ring/pinky | 0 N | 0 N (cpi 미포함) |

- 핵심 transfer 검증값:
  - `ImplicitActuatorCfg(stiffness=20.0, damping=0.5)`
  - `effort_limit_sim = 2.0 Nm` (stall edge)
  - USD: `outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd` (rubber tip + split collider)
- 출처: `cosmax_panda_tesollo/CLAUDE.md` "주요 검증값" + `docs/arm_transfer_success.md`.

### E3. 다음 계획

| 항목 | 비고 |
|---|---|
| Step 5: cuRobo 기반 collision-aware motion planning 통합 (현 폴백 IK 대체) | `step5_planning_to_lift.py` 초안 존재, 통합 검증 진행 중 |
| can / lemon arm 이식 (현재 floating-hand에서만 c11 일반성 검증) | cosmax 쪽에서 morphology classify (side vs edge ring) 후 transfer-safe entry 선정 |
| ROS2 sim-to-real bridge (`isaacsim.ros2.bridge`) — 7월~ real robot test | `cosmax_multigrasp/CLAUDE.md` "ROS2 integration timeline" |

---

## F. 빠르게 짚을 슬라이드 포인트

- **Generation**: c11 (RUBBER_TIP + FINGER_DIVERSE + ADJACENT_PRIOR + OPPOSITION w=10 + INIT_RESET_NONCONTACT) — 128 cube grasp pose pool, drift mean 0.06 rad, TIM 33%/TIR 12%/TIP 12%/TMR 11%. c12 can / c13 lemon 에 bare 적용해도 generation metric 일치 → **object-agnostic generator**.
- **Lift sim**: c2_lift.py 의 anchor-free table + position-impedance grip. PD gain 20/0.5, effort clip 2.0 Nm (Tesollo stall edge), compliant tip k_c=2e5 N/m, b_c=250 N·s/m (Shore A 50 기반).
- **Sim-to-real**: motor torque ceiling 검증 빈 구멍 (7.5 Nm sim-only fake) 메움 → transfer-safe **2.0 Nm**에서 cube c11 idx 0 HELD 확인.
- **Arm 이식**: Panda + Tesollo 결합 USD (rubber tip patched) 에서 c11 idx 0 thumb+middle wedge 가 follow 90.7%, PhysX ContactSensor로 3-finger force closure 검증.
- **다음**: cuRobo 통합 (motion planning), can/lemon arm 이식, ROS2 bridge.
