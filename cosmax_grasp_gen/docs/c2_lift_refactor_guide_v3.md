# `scripts/c2_lift.py` (신규) 리팩터링 가이드 v3 (Claude Code용)

> **v3 변경 (v2 대비):**
> - §9.1: 회귀 비교 friction을 b0 코드 default(2.0)가 아니라 **검증된 form-closure 성공값 μ_eff=0.5 (`--friction 0.5`)로 명시 고정.** μ=2.0은 가짜로 거부한 값이므로 비교 기준으로 쓰지 않음. (SETTINGS.md에서 idx64 +77mm의 정확한 friction 값을 읽어 확정.)
>
> **v2 변경 (v1 대비):**
> - §2: "import 또는 복사" → **복사로 확정** (b0_lift.py가 import 시점에 argparse + AppLauncher를 실행하므로 import 불가). `_lift_common.py` 분리는 옵션으로 명시.
> - §4: effort_limit을 **`motor_torque_max × torque_margin` 명시 변수**로 선언. fingertip 30N 교차검증 추가. 포화(saturation) regime 경고를 metric과 연결.
> - §7: `--motor_torque_max`, `--torque_margin` 인자 추가.
> - §9.1: 회귀 합격선을 **"+77mm 정확 재현" → "VERDICT(HELD/form closure) 유지"**로 완화. form-closure vs force-closure 구분 추가.
> - §9: grip sweep에 `peak |τ|`/clip-step 기반 regime 판별 추가.

## 0. 목표 한 줄

기존 `scripts/b0_lift.py`(anchor + effort feedforward 방식, **cube idx64 +77mm form-closure 검증됨**)는 **그대로 보존**하고, **새 파일 `scripts/c2_lift.py`** 에 **(anchor-free table + 3-waypoint approach + position-based impedance grip)** 구조를 새로 작성한다. floating-hand 조건에서 "synth grasp pose의 target q를 입력으로 initial→target 이동 후 안정적 grasp 확인"이 결과물.

> **중요:** 이것은 b0_lift.py를 수정/삭제하는 작업이 **아니다.** b0_lift.py(effort 방식)는 검증된 baseline이자 fallback으로 한 줄도 건드리지 않고 남긴다. 새 position 방식이 cube/can에서 더 나은지 **두 파일을 같은 entry로 비교**하기 위함이다.

## 1. 현재 동작 (배경 — 기존 b0_lift.py 이해, 새 파일 설계 근거)

기존 b0_lift.py 파이프라인:
- cube를 원점에 **anchor**(매 step `write_root_pose_to_sim`)해두고, 손이 내려오면서(`Phase 1 traj`) 손가락도 open→synth_q로 **동시에 닫음**.
- `Phase 4`에서 anchor를 해제(`cube_anchored[0]=False`)하는 순간 stored elastic energy가 방출되어 cube가 격렬하게 튐.
- 손가락 grip은 `set_joint_effort_target`(토크 feedforward)으로 만들고, effort 부호를 synth_q-sign / A2 contact-normal / URDF-curl 중 하나로 정함. effort가 PD와 싸우는 걸 막으려고 `--use_held_q`, `--pure_effort_contact`, `--contact_pd_kp` 등이 덕지덕지 붙어 있음.

**새 파일에서 설계로 제거할 두 가지:**
1. **anchor-release 튐** — real에는 anchor가 없다(실제 손은 table 위 free object에 다가가 잡는다). anchor는 sim 편의였고 real-transfer를 방해한다. → table 지지 + approach로 대체.
2. **effort-vs-PD 충돌의 누적 패치** — `--use_held_q`, `--pure_effort_contact` 등 화해 장치들. position 단일 제어로 통일해 충돌 자체를 없앤다.

## 2. 기존 b0_lift.py에서 재사용 — **복사한다 (import 금지)**

> **왜 import가 안 되는가:** b0_lift.py는 모듈 최상단에서 `args = ap.parse_args()` → `AppLauncher(args)`를 **import 시점에 즉시 실행**한다. `import b0_lift` 하는 순간 b0의 argparse가 c2의 인자를 먹고 sim app까지 떠버린다. 따라서 아래 함수들은 **c2_lift.py로 복사**한다.

복사 대상 (검증된 부분, 로직 변경 없이):
- `load_entry()` / synth `.npy` 로딩, `quat_from_euler_sxyz()` (sxyz/extrinsic 규약 주석 유지 — 잘못 건드리면 손이 cube에서 멀리 spawn됨).
- 카메라 4-view composite, `--record_mp4` / `--record_fps` 스트리밍, `capture()`, light 셋업.
- **contact 검출**: `entry["contact_point_indices"]` → link → finger 매핑 (`contact_set`, `contact_joint_mask`). synth가 알려주는 authoritative source.
- **URDF curl-sign 계산**: `_joint_meta`(joint limits) + `_urdf_curl_for()` + `URDF_CURL_SIGN`. squeeze 방향(inward offset 부호)으로 **재활용**한다 (§4). object/contact 독립, regression-safe.
- metric / `VERDICT` 출력부 (cube rose / follow ratio / lateral / rotation / hold jitter / **peak |τ| + clip-step 카운터**), trajectory plot, `rot_log` pickle.
- headless 종료 `os._exit(0)` 우회 (IsaacLab replicator hang 회피).
- mount(손목) anchor 방식: `step()` 안의 `hand.write_root_pose_to_sim(pose)` + `write_root_velocity_to_sim(zero)`. floating-hand kinematic 제어.

> **(옵션, 나중에) 중복 제거:** 복사가 누적되면 공용 함수를 `scripts/_lift_common.py`로 빼서 b0/c2가 둘 다 import하는 게 정석이다. 단 이는 b0의 import 라인을 바꾸므로 "b0 무수정" 원칙과 충돌한다 → **이번 작업에선 복사로 가고, common 모듈 분리는 b0 회귀가 끝난 뒤 별도 PR로 다룬다.**

## 3. 새 파일에 **가져오지 않을 것** (effort/anchor 방식 — b0_lift.py에만 남김)

c2_lift.py는 position 단일 제어이므로 다음을 **포함하지 않는다** (b0_lift.py에는 그대로 보존):

**effort 기반 grip:**
- 인자: `--grip_effort_thumb_flex/opp/fingers`, `--tighten_initial_scale`.
- 함수/블록: `THUMB_FLEX/THUMB_OPP/FINGER_FLEX_BY`, `_signed_eff()`, `build_grip_eff()`, `set_joint_effort_target(...)` 호출.

**A2 contact-normal 부호 추론:**
- `--a2_signs`, `_link_redirect`, `finger_contact_world/mean`, `obj_center_w`, `_a2_sign_strength()`, "[A2] diagnostic" 전체.
- 단 `_joint_meta`(URDF limits 파싱)는 curl-sign이 쓰므로 가져온다.

**effort-vs-PD 화해 장치:**
- `--use_held_q`, `--pure_effort_contact`, `held_q` 스냅샷, `_refresh_pd_target()`. (`contact_joint_mask` 계산은 §4에서 재사용하니 가져오되, effort 분기는 없음.)

**cube anchor:**
- `cube_anchored`, `cube_init_pose`/`cube_zero_vel` 강제 write, `step()` 안의 anchor 블록. → 새 파일은 cube가 전 구간 free.

**phase 인자:**
- `--approach_dz`, `--n_traj_sec`, `--n_warmup_sec` → 새 phase 인자로 대체 (§7).
- `--cube_z_offset`(levitate hack): table 모드 불필요. (※ levitate synth entry를 아직 쓰면 확인.)
- curl-sign은 플래그가 아니라 **기본 동작**으로 (계산 유지).

**핵심 인자로 승격:**
- `--contact_pd_kp`: grip force = `Kp × grip_offset`의 Kp. core 인자로 노출.
- `--damping`: position 제어 안정성에 직접 영향 → 유지.
- `--joint_clamp`: offset이 limit 넘을 수 있으니 옵션 유지 (default off).
- `--visible_table`: table 지지는 §6대로 기본 on, 이 플래그는 시각화용 cuboid 옵션.

## 4. grip 메커니즘 스펙 (position-based impedance grip + 명시 torque ceiling)

손가락은 전부 `set_joint_position_target`로만 제어.

### 4.1 grip target
```
q_grip = j_target.clone()                      # j_target = synth_qpos
for j in contact_joints:                        # contact_joint_mask == True인 joint
    q_grip[j] += URDF_CURL_SIGN[j] * grip_offset
```
접촉 joint를 curl-in 방향으로 `grip_offset`(rad)만큼 더 닫히는 target을 준다. object가 막으면 PD 정상상태 오차 ≈ `grip_offset`이 남고, `τ ≈ Kp·grip_offset`의 누름력 → normal force → friction → grip. 비접촉 joint는 `q_grip = synth_q` 그대로.

이것은 push-trick이 아니라 **impedance(PD) 제어**다. PD가 position 오차로 토크를 내는 건 real 모터도 똑같이 하는 일이다 (real 손가락도 물체에 막히면 그 자리에 멈추고 모터가 target까지 가려고 토크를 계속 냄). "오차로 force가 나온다"는 구조 자체가 real에 존재한다.

### 4.2 ★ torque ceiling을 명시 변수 + margin으로 선언

나오는 토크는 actuator `effort_limit`에서 clip된다. 이 clip이 곧 "torque clip"이고 실기 모터 토크 한계가 매핑되는 자리다. 이를 env 기본값(7.5)에 박아두지 말고 **명시 변수로 빼고 margin을 곱한다:**

```python
# real DG-5F-M 관절-side 최대 토크 추정값 (§9.4에서 검증 — 현재 placeholder)
REAL_JOINT_TORQUE_MAX = args.motor_torque_max     # Nm
effort_limit_sim = REAL_JOINT_TORQUE_MAX * args.torque_margin
# 모든 손가락 actuator의 effort_limit을 이 값으로 override (env 기본 7.5 대체)
# write_joint_*_to_sim 또는 actuator cfg에서 effort_limit 적용
```

- **margin 의미:** `torque_margin < 1.0` = 보수적(sim grip 천장을 real 한계 아래로 둠, transfer-safe). `= 1.0` = real 한계 그대로. `> 1.0` = 낙관(권장 안 함). default는 **1.0 × motor_torque_max=7.5 → effort_limit 7.5로 현 동작 보존**(회귀-safe). real 스펙 확인 후 motor_torque_max를 실제값으로, margin을 0.7~0.8로 내려 conservative하게 둔다.
- **why:** position+deep target의 정상상태 토크는 `min(Kp·offset, effort_limit)`로 잘린다. effort_limit이 real보다 크면 real 손이 물리적으로 못 내는 grip을 sim이 내는 것 → 낙관 편향. **천장을 real에 맞추는 게 transfer의 핵심**이고, position이든 effort든 나오는 토크 상한이 real 모터 한계여야 진짜다.

### 4.3 effort_limit 교차검증 기준 (값 정할 때 §9.4에서 사용)

현재 7.5Nm가 real인지 두 경로로 추정해 비교:
- **모터쪽:** `τ_joint ≈ I_rated × Kt × gear_ratio(386.4) × η`.
- **fingertip쪽:** spec **fingertip 30N** × 모멘트암. distal(~0.03m)→약 0.9Nm, proximal(~0.08–0.10m)→약 2.4–3.0Nm.
- → 현재 7.5Nm는 관절당 **fingertip 75–250N**에 해당 = 30N 스펙 대비 **약 2.5–8배 낙관** 가능성. (pinch 정격 2.5kg≈25N도 같은 방향.) 두 추정이 어긋나면 그 자체가 정보다.
- 참고: 386.4:1 비백드라이버블 기어는 일단 막히면 위치를 빳빳이 유지 → **position 제어 transfer엔 오히려 유리**. 위험은 grip 세기 천장 쪽이라 effort_limit에 초점이 맞다.

### 4.4 grip 손잡이와 포화(saturation) regime

- grip 세기 = `contact_pd_kp(=Kp) × grip_offset(=δ)` **두 손잡이 — 단 미포화 구간에서만.**
- `Kp·δ ≥ effort_limit_sim`이면 grip은 항상 effort_limit에 붙어 "최대 토크 일정"의 **1-knob**이 된다 (offset은 죽은 손잡이).
- 지금 regime이 뭔지는 metric의 **`peak |τ|` / clip-step 카운터**가 그대로 알려준다 (§9.3 참고). clip이 잡히면 포화 → offset sweep 무의미, Kp나 effort_limit/margin을 움직여야 한다.

## 5. 새 phase 구조 (3-waypoint approach + position squeeze)

waypoint: **spawn → pre-grasp → target(synth WRJT)**. cube는 처음부터 끝까지 free(table 위).

| Phase | mount(손목) | finger position target | 목적 |
|---|---|---|---|
| 0 settle | spawn에 고정 | `j_open` | cube가 table에 안착 (gravity). 몇십 step. |
| 1 approach | spawn → **pre-grasp** (smootherstep) | `j_open` 유지 | object 안 닿는 standoff 지점까지. 손가락 안 닫음. |
| 2 advance+close | pre-grasp → **target** (smootherstep, `n_advance`) | `j_open → j_target` (smootherstep, `n_close`) | **둘 다 t=0 동시 start, 단 `n_advance < n_close`로 wrist가 먼저 끝남.** |
| 3 squeeze | target에 고정 | `j_target → q_grip` (smootherstep) | inward offset으로 grip force 형성. |
| 4 hold | 고정 | `q_grip` 유지 | gravity 하에서 grip 안정 확인. |
| 5 lift | `mount_z = start_z + lift_dz·smootherstep` | `q_grip` 유지 | follow ratio 측정. |

**Phase 2 의사코드 (wrist-finishes-first가 핵심):**
```python
n_close   = int(args.n_close_sec   / DT)   # T_f, 손가락
n_advance = int(args.n_advance_sec / DT)   # T_w, 손목  (n_advance < n_close)
assert n_advance < n_close, "n_advance_sec must be < n_close_sec (wrist parks first)"
for i in range(n_close):
    s_f = smootherstep((i + 1) / n_close)
    finger_target = j_open * (1 - s_f) + j_target * s_f
    s_w = smootherstep(min((i + 1) / n_advance, 1.0))   # n_advance 이후 1.0 고정
    for k in range(3):
        target_mount[k] = pregrasp_xyz[k] + (target_xyz[k] - pregrasp_xyz[k]) * s_w
    hand.set_joint_position_target(finger_target)
    step("advance_close")
```
smootherstep이 앞부분에서 느리고 `n_advance < n_close`이므로, 손가락 닫힘의 대부분이 손목이 park된 `[n_advance, n_close]` 구간에 자동으로 몰린다(back-load) → "정지한 손바닥에 손가락만 닫기"에 근접 → contact 튐 최소화.

**Phase 3~5 의사코드:**
```python
# Phase 3 squeeze
for i in range(n_squeeze):
    s = smootherstep((i + 1) / n_squeeze)
    target = j_target * (1 - s) + q_grip * s
    hand.set_joint_position_target(target); step("squeeze")
# Phase 4 hold
for i in range(n_hold):
    hand.set_joint_position_target(q_grip); step("hold")
# Phase 5 lift
start_z = target_mount[2]
for i in range(n_lift):
    s = smootherstep((i + 1) / n_lift)
    target_mount[2] = start_z + args.lift_dz * s
    hand.set_joint_position_target(q_grip); step("lift")
```
`step()`에 cube anchor 코드가 없으므로 cube는 전 구간 free.

## 6. table 셋업 (anchor 대체)

cube가 떨어지지 않도록 table 지지를 **기본 on**으로:
- ground plane을 cube 바닥(`obj_min_z = -cube_size/2` 또는 `--object_z_lower`)에 맞춰 배치 (기존 `--table` 분기 로직 복사).
- cube 초기 z는 바닥이 table top에 정확히 닿도록 (penetration 0). Phase 0 settle에서 가만히 있어야 함.
- cube↔table, 손↔cube friction은 `--friction`(HI_FRIC) 유지. `--visible_table`은 시각화 옵션.

## 7. 새 / 변경 인자

추가 (phase):
- `--standoff` (float, m, default 0.05): pre-grasp가 target에서 approach 축으로 물러나는 거리.
- `--n_settle_sec` (float, default 0.3): Phase 0.
- `--n_approach_sec` (float, default 0.7): Phase 1 (spawn→pre-grasp).
- `--n_advance_sec` (float, default 1.0): Phase 2 손목 (= T_w).
- `--n_close_sec` (float, default 1.8): Phase 2 손가락 (= T_f). **n_close_sec > n_advance_sec 강제(assert).**
- `--n_squeeze_sec` (float, default 0.6): Phase 3.

추가 (grip):
- `--grip_offset` (float, rad, default 0.15): inward offset δ.
- `--motor_torque_max` (float, Nm, default 7.5): real DG-5F-M 관절-side 최대 토크 추정 (§9.4 검증 대상, 현재 placeholder).
- `--torque_margin` (float, default 1.0): 안전계수. `effort_limit_sim = motor_torque_max × torque_margin`. <1 보수적, =1 현 동작 보존.

유지/재정의: `--n_hold_sec`, `--n_lift_sec`, `--lift_dz`, `--cube_size`, `--object_usd`, `--object_z_lower`, `--friction`, `--contact_pd_kp`(core), `--damping`, `--joint_clamp`, `--rank/--idx/--npy/--tag/--gui/--out_dir/--record_mp4/--record_fps`.

## 8. ⚠️ 사용자 확인 필요 — approach 축

pre-grasp 위치:
```python
pregrasp_xyz = [target_xyz[k] - approach_axis_w[k] * args.standoff for k in range(3)]
```
`approach_axis_w`(손바닥이 object로 향하는 방향, world)를 정해야 한다.
- **기본값(우선 구현):** `approach_axis_w = (0, 0, 1)` (top-down standoff). 기존 `approach_dz`와 동일 가정.
- **TODO (일반 grasp):** `approach_axis_w = quat_apply(quat, PALM_LOCAL_APPROACH)`. `PALM_LOCAL_APPROACH`는 DG-5F-M 손 frame의 palm normal 상수 — **URDF 손 frame 규약 확인 후 채울 것** (GraspQP wrist frame 규약 확인과 같은 작업이므로 그때 함께). 확인 전까지 top-down 기본값 + TODO 주석.

spawn은 pre-grasp보다 조금 높은 곳, 또는 단순화해서 `spawn == pre-grasp` + Phase 1 짧은 hold (구현자 판단).

## 9. 검증 절차 (★ 메커니즘 변경 회귀가 핵심)

### 9.1 ★ 메커니즘 변경 회귀 (가장 중요)
dead-code 유무가 아니라 **anchor→table + effort→position-grip 메커니즘 변경 자체**가 검증된 baseline을 재현하는지 본다.
- **합격선 = "+77mm 정확 재현"이 아니라 "cube idx64의 VERDICT가 HELD(form closure 유지)인가".** position 방식은 메커니즘이 달라 같은 mm가 안 나올 수 있다(더 좋을 수도). mm를 맞추려 over-fit하지 말 것.
- **★ 비교 friction은 검증된 form-closure 성공값 = μ_eff=0.5 (`--friction 0.5`)로 명시 고정한다.**
  - 우리 cube idx64 +77mm 성공은 **μ_eff=0.5에서 나온 real-transferable 결과**다. μ=2.0(effective μ≈1.25)은 우리가 **가짜로 거부한** 값이므로 비교 기준으로 절대 쓰지 않는다.
  - b0_lift의 코드 `--friction` default가 2.0이더라도, **회귀는 검증값으로 명시 지정해 돌린다.** 먼저 `archive/seqmultigrasp/SETTINGS.md`에서 idx64 +77mm가 나온 정확한 `--friction` 값(기록상 μ=0.5)을 읽어 그 값으로 b0/c2 둘 다 고정.
  - **c2가 idx64에서 HELD를 μ=0.5로 재현해야 진짜 통과.** μ=2.0 같은 비현실 값에서만 되면 가짜다 (default로 비교하면 grip 세기가 부풀려져 무효).
- **form-closure vs force-closure:** idx64가 form-closure면 그건 **configuration이 cage를 만드는** 케이스라 position 제어가 가장 잘 재현하는 유형이다(grip 세기보다 손가락 위치가 지배). 따라서 idx64 통과는 비교적 쉽고, **진짜 grip 손잡이(grip_offset/Kp/effort_limit) 튜닝이 물리는 건 force-closure 의존 grasp(pinch류, can으로 넘어갈 때)** 다. idx64가 안 되는 채로 can을 보지 않는다.

### 9.2 anchor 제거 효과
`rot_log`/trajectory plot에서 과거 Phase 4 anchor-release 튐(격렬 transient)이 사라졌는지. hold jitter(mm)·max rotation(deg)이 줄어야 정상.

### 9.3 grip 손잡이 sweep (+ regime 판별)
`--grip_offset`·`--contact_pd_kp`를 바꿔가며 follow ratio 변화. 약하면 SLIPPED, 과하면 cube 밀어냄/penetration → 적정값 탐색. **friction은 9.1과 동일하게 μ=0.5 고정** (sweep 중 friction을 올려 "되게" 만들지 말 것).
- **먼저 metric의 `peak |τ|` / clip-step 카운터로 regime 확인:** clip-step > 0 이면 grip이 effort_limit에 포화 → `grip_offset`은 죽은 손잡이다. 이 경우 offset 대신 **Kp 또는 effort_limit(motor_torque_max×margin)** 을 움직인다. 미포화면 offset·Kp 둘 다 유효.

### 9.4 effort_limit 검증 (§4.2/4.3)
DG-5F-M 모터 최대 토크를 **모터쪽(I×Kt×ratio×η)과 fingertip쪽(30N×모멘트암) 양쪽**에서 추정해 `motor_torque_max`(현 7.5)와 비교. 7.5가 real보다 크면 `motor_torque_max`를 실제값으로 내리고 `torque_margin`을 0.7~0.8로. 자료 못 찾으면 `--motor_torque_max 7.5 --torque_margin 1.0`(현 동작) 유지 + `# TODO: motor_torque_max 검증` 주석.

### 9.5 잔여 contact 튐
그래도 튐이 남으면 cube/손 RigidBodyPropertiesCfg에 `max_depenetration_velocity`~1.0↓, `solver_position_iteration_count` 8↑, `contact_offset`~0.005 / `rest_offset`~0.001 추가 — 단 9.1~9.3 안정 뒤 별도 단계.

## 10. 산출물

- 신규 `scripts/c2_lift.py` (position-based impedance grip, anchor-free table approach, 명시 torque ceiling). **기존 b0_lift.py는 보존.**
- 기존 출력 인터페이스(metric, plot, mp4, scene png) 동일.
- 변경 요약: b0_lift.py에서 복사한 함수 / 새 phase 구조 / position-grip 스펙 / torque ceiling 변수 / 새 인자 (PR 설명용).
- 검증 결과: **cube idx64 회귀(HELD 재현, `--friction 0.5` 고정) + b0_lift vs c2_lift 비교 표** + 현재 grip regime(포화 여부).
