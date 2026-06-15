# Cube grasp baseline — c11 (`init jitter 제거` 확정판)

목적: DG-5F-M으로 6cm cube를 안정적으로 잡는 grasp pose pool을 SeqMultiGrasp DFC로
생성. 약지(비접촉 손가락)가 자연 자세를 유지하면서 접촉 grasp 품질(HELD)을 보존.

**확정 조건**: c11 (`scripts/run_c11_init_reset_synth.sh`)
**확정 데이터**: `outputs/synth/c11_init_reset/cube_6cm.npy` (128 entries)

---

## c11 활성 조건

| env | 설명 | 값 |
|---|---|---|
| `GRASP_SYNTH_RUBBER_TIP=1` | 조건 2 — 접촉 후보를 tip(weight 1.0) / _4(0.1) / 기타(0)로 soft weight | ON |
| `GRASP_SYNTH_FINGER_DIVERSE=1` | 조건 3 — stratified init (3 distinct fingers) + within-finger switching | ON |
| `GRASP_SYNTH_ADJACENT_PRIOR=1` | 조건 B — thumb 강제 + index/middle 가중치 (2.5/2.0) > ring/pinky (1.0) | ON |
| `GRASP_SYNTH_OPPOSITION=1` | 조건 1 — `E_opposition = ReLU(thumb_mean_n · other_mean_n)²` | ON, w=10 |
| `GRASP_SYNTH_INIT_RESET_NONCONTACT=1` | 조건 I (★ 새로) — 비접촉 손가락 joint를 stratified_init에서 `qpos_loc`로 리셋 (init jitter 제거, gradient 자유) | ON |

기타 hydra config (default 유지):
- `n_contact=3`, `batch_size=128`, `n_iter=6000`, `w_dis=500.0`
- `qpos_loc = [0,-1.7,0,0, 0,0.5,0,0, 0,0.5,0,0, 0,0.5,0,0, 0,0.5,0,0]`
  (thumb opposition pose, 4 fingers 자연 curl)
- `initialization_method=multi_grasp`, `jitter_strength=0.1`

## 비활성 조건과 이유 (실험 결과 기반)

| env | 시도 batch | 결과 | 결론 |
|---|---|---|---|
| `FREEZE_NONCONTACT=1` (strict freeze, c7) | c7_freeze_noncontact | HELD 0/3, drift 0 | **누르기 — grasp 망침** |
| `SOFT_PULL=1`, `W_NEUTRAL` (anchor cost, c8) | c8_soft_pull_w1 | HELD 2/4, drift 0.17 | **누르기 위에 누르기 — 싸움, follow 79%** |
| `NORMAL_ALIGN=1` (face-center) | c9v2_normal_align_pos | HELD 1/4, lateral 0.76 | **효과 미미 — c6/c11 분포와 비슷** |
| `NORMAL_ALIGN_MODE=edge_avoid` | c10_edge_w{3,5,7} | HELD ?/?, lateral 0.66 | **ReLU+threshold가 너무 관대해 gradient 약함** |

**근본 원인 진단**: 비접촉 손가락 꺾임의 진짜 원인은 **분산 cost가 아니라**:
- (a) `initializations.py:440-446`의 init jitter (σ = 0.1×joint_range ≈ 0.3 rad, 모든 joint에 동등)
- (b) E_pen (w=100, 모든 hand vertex) + E_spen (w=10, 모든 hand pair) — init jitter로 흔들린
      비접촉 손가락이 cube/옆손가락에 닿으면 발화해 더 멀리 밀어냄

`INIT_RESET_NONCONTACT`는 (a) 해소 → (b) 발화 안 함 → 약지 자연 자세 유지. **누르는 cost
추가 X, gradient mask X — 원인만 제거.**

## 검증 결과 (c6/c7/c8/c11 비교)

### 비접촉 손가락 drift (작을수록 자연)

| | mean | median | max | p90 |
|---|---:|---:|---:|---:|
| c6 (no anchor) | 0.202 | 0.154 | 1.122 | 0.409 |
| c7 (strict freeze) | 0.000 | 0.000 | 0.000 | 0.000 |
| c8 (soft pull w=1) | 0.165 | 0.126 | 0.989 | 0.335 |
| **c11 (init reset)** | **0.060** | **0.012** | **0.419** | **0.225** |

### Lift HELD rate (top-4 TIM tip-pure)

| | HELD | best follow | best yaw |
|---|:---:|---:|---:|
| c6 (no anchor) | 3/3 (100%) | 94% | 23° |
| c7 (strict freeze) | 1/4 (25%) | 100% | 32° |
| c8 (soft pull) | 2/4 (50%) | 79% | 26° |
| **c11 (init reset)** | **3/4 (75%)** | **99%** | 31° |

### 분포 보존 (TIM/TIR/TIP/TMR 비율)
c6와 c11 모두 31~33% / 12~14% / 11~12% / 11% — **동등**.

## 사용 방법

```bash
# 1) batch 생성 (~13min, GPU)
bash scripts/run_c11_init_reset_synth.sh

# 2) IsaacLab lift 검증 (예: top TIM tip-pure entries)
bash scripts/run_c11_lift_verify.sh

# 3) 분석
ls outputs/synth/c11_init_reset/
ls outputs/lift/c11_verify/
```

raw npy: `outputs/synth/c11_init_reset/cube_6cm.npy`
- 128 entries, dtype=object array of dict (per-entry: qpos, contact_point_indices, E_fc, energy, ...)

## 대표 grasp (c11 batch)

| idx | E_fc | morphology | lift verdict | follow | yaw |
|---:|---:|---|:---|---:|---:|
| 90 | 0.56 | wedge / idx123 family | **HELD** | **99%** | 34° |
| 0 | 0.55 | wedge / idx123 family | **HELD** | 89% | 31° |
| 95 | 0.28 | (TIM tip-pure) | **HELD** | 73% | 53° |
| 22 | 0.45 | (TIM tip-pure) | PARTIAL | 31% | 53° |

영상: `outputs/lift/c11_verify/idx{90,0,95,22}_TIM-tip-*/c11_idx*_record.mp4`

★ **위 verdict는 7.5 Nm (spec 초과 fake)에서 측정됨.** 아래 "검증 빈 구멍" 참조.

---

## ★ 검증 빈 구멍 메움 (2026-06-01) — 7.5 Nm vs transfer-safe 2.0 Nm

### 빈 구멍 원인

c11 batch HELD 검증 (위 표) 시 `c2_lift.py`의 default `motor_torque_max=7.5`
Nm로 흘러갔음. 7.5 Nm은 Tesollo stall(2.0) × 3.75 = **spec 초과 fake**. real
모터는 그 토크를 못 냄. 즉 c11 idx 90 "HELD 99% follow"는 **실제 모터로
재현 불가능**한 sim-only 결과.

★ **빠진 원인 = 검증 스크립트가 `--motor_torque_max` 인자를 안 줘서
default(7.5)로 흘러간 것**. 검증값을 명시 안 하고 도구 default에 암묵 의존한
것이 빈 구멍.

★ **교훈 (원리)**: 검증 스크립트는 **calibrated parameter**(torque ceiling 등)를
도구의 default에 의존 금지. **명시**해야. default는 나중에 바뀌면 검증도 함께
재타깃되어 "정상"으로 보이지만 의미는 달라짐. 도구의 calibration이 옳든
틀리든, 검증 시점에 의도한 값이 무엇인지 스크립트에 박혀 있어야 함.

### transfer-safe 재검증 (2.0 Nm = stall edge)

같은 c11 entries를 `--motor_torque_max 2.0 --torque_margin 1.0` (effort_limit
= stall edge)로 재검증 — 결과는 grasp morphology에 강하게 의존:

| idx | morphology | 2.0 Nm verdict | finger contact | 결론 |
|---:|---|---|---|---|
| **0** | thumb+middle wedge | **HELD** follow 95%, rotation 31° | thumb+middle <1mm wedge (squeeze) | **transfer-safe** ★ |
| 90 | wedge (close family) | HELD follow 99% | thumb <1mm; middle 1.05mm 미달 (close 끝까지 못 채움) | "걸림" 메커니즘 — transfer-safe edge 밖 |
| 95 | (TIM tip) | HELD follow 74% rotation 52° | thumb 단독 | 불안정 |

**transfer-safe entry = idx 0** (그 자체가 c11 검증 + 2.0 Nm 동시 통과).
idx 90은 transfer-safe 영역 밖 (close가 2.0 Nm saturation으로 마지막 1mm
못 채움, lift 시 catch). idx 95는 morphology 자체가 불안정.

세부 메커니즘 분석: `outputs/lift/c11_torque{16,20}/` + `outputs/lift/c11_idx0_t20/`.

### Arm 이식 검증 결과 (2026-06-01) — transfer-safe wedge가 arm에서 재현

`cosmax_panda_tesollo` (Panda + Tesollo USD) 에서 c11 idx 0 + 2.0 Nm 적용:
- **HELD 90.7% follow** (cube lifted 136 mm / 150 mm)
- thumb+middle+index 모두 PhysX **ContactSensor로 실제 contact force 1-3 N
  per finger** 확인 (post-squeeze 3.4/1.7/1.6 N, post-lift 2.4/1.1/1.1 N)
- 회전 안정, 세 손가락 force closure
- 상세: `~/projects/cosmax_panda_tesollo/docs/arm_transfer_success.md`

★ **현재 c11 baseline 권장**: arm 이식엔 **idx 0**. idx 90은 7.5 Nm 환경에서만
HELD이고 transfer-safe 영역 밖이므로 arm에 쓰지 말 것.

### 변경 사항 (검증 빈 구멍 차단)

- `scripts/c2_lift.py` default `motor_torque_max`: 7.5 → **2.0** Nm (stall
  edge). 7.5 는 sim-only fake로 분류, 제거.
- `scripts/run_c11_lift_verify.sh` 및 `run_c11_other_lift_verify_v3.sh`:
  `--motor_torque_max 2.0 --torque_margin 1.0` **명시**. default 의존 차단.

---

## ★ 이상적 모션 레퍼런스 — c9v2 idx 123

사용자가 "잡히는 모션이 가장 이상적"이라 평가한 entry:

- **batch**: `c9v2_normal_align_pos` (조건: c6 + soft pull w=0.3 + face-center normal align w=10)
- **idx**: 123
- **npy**: `outputs/synth/c9v2_normal_align_pos/cube_6cm.npy`
- **lift**: `outputs/lift/c9v2_verify/idx123_TIM-tip-2-LEV/c9v2_idx123_record.mp4`
- **lift 결과**: HELD, yaw 32.3°, **follow 100%**

### 정량 특징 (c9v2 idx 123)

- E_fc = 0.7653, WRJTz = +0.1289 (levitated)
- opp_dot = +0.7071 (true opposition 아님 — wedge 형태)
- n_unique_faces = 2 (wedge 2-face morphology)
- lateral_ratio = [0.59, 0.72, 0.77] (face center 근처 ~ 모서리 약간 안)

### contacts

| finger | link | local_pos (cube frame, m) | face |
|---|---|---|---|
| T | rl_dg_1_tip | (+0.022, +0.022, -0.030) | -Z (bottom) |
| I | rl_dg_2_tip | (-0.021, -0.021, -0.020) | -X (side) |
| M | rl_dg_3_tip | (-0.023, -0.003, -0.028) | -Z (bottom) |

**morphology 해석**: thumb + middle가 cube 바닥면(-Z)에 wedge, index가 옆면(-X). 손이
위에서 내려와 cube 아랫부분을 wedge로 감싸 lift하는 wrap-from-above 패턴.

### c6/c11 풀의 idx123 유사 morphology

- c6: 33/40 TIM tip-pure (83%)이 wedge or 1-face (idx123 family). E_fc 낮은 순으로 idx 0, 48, 90, 8, 112 등.
- c11: c6와 거의 동일한 분포 (TIM 33%, 분포 보존). c11 idx 0과 idx 90이 HELD로 검증됨.

### 미해결 질문 (cube 마무리에서 보류)

"idx123이 이상적인 이유"가 다음 중 어느 쪽인지 미확인:
- **(a) 최종 pose가 더 좋아서**: 그렇다면 c11 idx 0 / idx 90 같은 wedge family로 동등 재현 가능.
- **(b) 잡는 모션(approach/close)이 더 좋아서**: generation은 최종 pose만 정함. 모션은
  c2_lift의 approach(`Phase 1-2`)/close(`Phase 2-3` 손가락 닫음) 단계가 만듦.

**구분 방법** (나중 고려):
- c11 idx 0/90 vs c9v2 idx 123의 c2_lift 궤적(`trajectory.png`, `rotlog.pkl`, `contact_timing.pkl`) 비교
- 차이가 최종 pose에 있으면 (a), 닫는 순서/속도에 있으면 (b)

## 일반성 평가

`INIT_RESET_NONCONTACT`는 **물체 무관** — cube/lemon/tomato_can 모두 적용 가능. over-fit
아님. 비접촉 손가락을 자연 자세에서 시작 → 비접촉 손가락의 push force가 발화 안 함.
다른 객체에서 c11 조건 그대로 시작 가능.

**검증됨 (2026-06-01)**: c11 조건을 그대로 can/lemon에 적용했을 때 비접촉 drift,
finger 분포, E_dis가 cube와 동등. 자세한 내용은 `docs/c11_generality_can_lemon.md`.

## c2_lift setup 버그 수정 (2026-06-01)

c11 baseline 결과는 보존됨. c2_lift.py에 add-only 변경(`--mesh_for_bounds` 인자)이
이루어졌으나 cube default path 변경 없음. can/lemon에서 발견된 setup 버그(공중 spawn
낙하, settle roll-out)는 cube에는 직접 영향이 적음(큰 평면 형상이라). 회귀 확인용
cube c11 idx 90 재실행은 `outputs/lift/c11_verify_v3/`에 별도 보관.

## 변천 요약 (어떤 조건이 c11에 들어갔나)

| batch | 변경점 vs c6 | 결과 |
|---|---|---|
| c3 | tip soft weight만 | collapse 65% |
| c4 | + finger stratified (5F) | 5F가 cube에 over-constrained |
| c5 | + 3F stratified | random fingers → T/I/P 등 잘못된 조합 |
| c6 | + adjacent prior (T 강제 + I/M 가중치) + opposition w=10 | TIM 31%, HELD 3/3, drift 0.20 |
| c7 | + freeze (strict reset + grad mask) | HELD 0/3 — 누르기 망침 |
| c8 | + soft pull anchor cost (w=1) | HELD 2/4 — 누르기-누르기 싸움 |
| c9v2 | + normal align (face-center, w=10/5/3) | HELD ranking 재배치, drift 비슷 |
| c10 | + edge avoid mode | ReLU 너무 관대, 효과 미미 |
| **c11** | + init reset only (★) | **HELD 3/4, drift 0.06 — 자연+grasp 보존** |

## 파일 위치

- 조건 코드: `scripts/grasp_synth_runner.py:687-710` (`_patch_finger_diverse` 내부의
  `INIT_RESET_NONCONTACT` 분기)
- shell runner: `scripts/run_c11_init_reset_synth.sh`
- lift verify: `scripts/run_c11_lift_verify.sh`
- 진단 trace (참고): c7_debug 시리즈에서 init jitter가 비접촉 손가락 joint를 0.3 rad
  흔든 것을 step 0 시점에서 확인.
