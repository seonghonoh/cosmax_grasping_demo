# Lift pipeline — DG-5F-M (`scripts/b0_lift.py`)

목적: synth(SeqMultiGrasp DFC)가 뱉은 grasp pose를 IsaacLab에서 spawn해
손가락을 닫고(squeeze) 들어올렸을 때(lift) cube/object가 손을 따라오는지
판정. **lift 자체는 dynamic IK가 아니라 mount(손목 root)를 직접 위로
밀어올리는 kinematic anchor 방식**.

영상에서 보이는 "처음엔 contact이 격렬하다가 안정을 찾는다"는 현상은
**Phase 4 시작 — cube anchor 해제 순간**에 발생한다.

---

## Phase 구조 (총 6단계)

| Phase | 기간(s, default) | 손(mount) 상태 | cube 상태 | 손가락 effort | 핵심 사건 |
|---|---|---|---|---|---|
| 0 spawn | 12 step (≈0.1) | synth WRJT 위 10cm + 손 열림 | **anchored at origin** | 0 | 첫 렌더용 정지 frame |
| 1 traj | 4.0 | spawn xyz → synth WRJT smootherstep, joint 0→synth_qpos 동시 보간 | **anchored** | 0 | 손이 grasp pose로 진입 |
| 2 settle | 0.5 | synth pose 유지 | **anchored** | 0 | 자세 안정화 (PD가 synth_qpos로 수렴) |
| (Contact 검출 + held_q snapshot) | 1 step | — | — | — | **contact_point_indices로 effort 받을 손가락 결정. 그 손가락 PD target = 현재 joint_pos snapshot.** |
| 3 warmup | 1.5 | mount 고정 | **anchored** | 0 → 1× ramp | effort 천천히 증가 (격렬 transient 방지) |
| 4 hold | 2.0 | mount 고정 | **anchor 해제 (free body)** ⚡ | 1× (full) | 결정적 transition: cube가 free body가 됨 → squeeze 평형 찾음 |
| 5 lift | 8.0 | mount_z = start_z + lift_dz × smootherstep | free body | 1× (full) | mount만 위로 가속 → 손가락 마찰로 cube를 끌어올림 |

```
   spawn              traj          settle    warmup   hold      lift
   |═══════════════| |═══════════| |═════|  |═════|  |═══════|  |═══════════|
   t=0             0.1         4.1     4.6     6.1      8.1         16.1 (s)
   
   손목 mount:    [+10cm 위]→[synth WRJT]──────── 정지 ────────[+5cm 위로 smootherstep]
   손가락:        [open]   →[synth qpos]──────── effort feedforward ───────
   cube:          [anchor 고정 (write_root_pose_to_sim 매 step) ───]  [free body ─────────]
                                                                     ↑
                                                                     이 순간이 "격렬→안정" transition
```

---

## "격렬한 contact"의 정체 — Phase 4 시작 transition

### Phase 0-3 동안 cube는 anchored

```python
# step() 안에서 매 sim step 호출
if cube_anchored[0]:
    cube.write_root_pose_to_sim(cube_init_pose)   # 위치 강제
    cube.write_root_velocity_to_sim(cube_zero_vel) # 속도 0 강제
```

이 동안:
- 손가락이 effort_ff로 cube를 누르지만 cube는 안 움직임 (rigid anchor).
- cube가 받은 모든 reaction force는 **무시됨** — 위치/속도를 매 step 0으로 덮어쓰니까.
- 손가락은 평형에서 약간 들떠 있을 수도, 깊이 박혀 있을 수도 있음 (PD가 held_q로 끌고, effort가 squeeze 방향으로 미는 balance에서 결정).
- **이 때 손가락 ↔ cube 사이에 "stored elastic energy"가 쌓임** — 마치 스프링을 압축해둔 상태.

### Phase 4 시작 — `cube_anchored[0] = False`

```python
cube_anchored[0] = False   # 이 한 줄로 anchor 해제
n_hold = int(args.n_hold_sec / DT)
for i in range(n_hold):
    s_hold = ...
    hand.set_joint_effort_target(grip_eff * s_hold)
    step("hold")          # 이제 write_root_pose_to_sim(cube) 안 함
```

순간적으로 cube는 free rigid body가 됨. 그러면:

1. **Stored elastic energy 방출**: Phase 0-3에서 cube에 박혀 있던 손가락이 갑자기 free된 cube를 밀어내거나 잡아당김. cube는 그 힘으로 가속.
2. **Gravity ON**: 이전엔 anchor가 중력도 막아줬는데, 이제 cube가 자유낙하 시작. (단 `--table` 옵션이면 ground plane이 받쳐줘서 표면에 안착.)
3. **불균형 contact 정정**: synth pose의 contact 위치가 정확히 0-distance가 아니어서 (E_dis 허용 5mm) 손가락 일부는 cube에 박혀 있고 일부는 들떠 있을 수 있음. cube는 박힌 손가락에 의해 떠밀려 빠져나옴 → 새 평형 contact 찾음.

이 transient가 영상의 "처음 contact가 격렬"의 정체. 시간 스케일은 보통 100~300ms (PhysX dt=1/120s, 약 12~36 step).

### "안정 찾음" — 평형 도달

격렬 transient가 잠잠해지는 메커니즘:

- **PhysX velocity damping**: 모든 rigid body는 internal linear/angular damping이 있어 free 운동이 자연 감쇠.
- **friction**: 손가락 ↔ cube contact friction이 미끄러짐을 막음. μ=0.5 + PhysX `combine_mode='average'`로 μ_eff≈0.5.
- **Cage constraint**: 4-finger TIMP 같은 cage grasp이면 cube가 손가락 사이 빈 곳에 갇혀 못 빠져나옴 → 옆방향 운동 제한 → 회전/진동만 남아 빠르게 감쇠.
- **effort_ff 지속**: 손가락이 계속 squeeze 토크를 발생시켜 cube 표면에 정상력(normal force)을 유지 → friction이 작동 → cube가 손가락 따라 정렬.

이 단계가 **Phase 4 hold (2초)** 의 역할. lift 시작 전 cube와 손가락이 평형에 도달할 시간을 줌.

---

## Lift 메커니즘 — Phase 5

### Mount은 kinematic anchor — IK 없이 직접 자세 부여

```python
def step(label):
    pose = torch.tensor([[target_mount[0], target_mount[1], target_mount[2],
                          quat[0], quat[1], quat[2], quat[3]]], ...)
    hand.write_root_pose_to_sim(pose)
    hand.write_root_velocity_to_sim(zero_root_vel)
    ...
```

매 step 손목 root pose를 **명령된 target_mount 위치 + 고정 quat** 으로 강제. PhysX는 mount을 무한 강성의 articulation root로 다룸 — 어떤 외력에도 안 흔들림.

### Lift 동작은 mount_z를 smootherstep으로 +Z 증가

```python
n_lift = int(args.n_lift_sec / DT)
start_z = target_mount[2]
for i in range(n_lift):
    t = (i + 1) / n_lift
    s = _smootherstep(t)              # 6t^5 - 15t^4 + 10t^3
    target_mount[2] = start_z + args.lift_dz * s
    hand.set_joint_effort_target(grip_eff)
    step("lift")
```

- smootherstep: 시작과 끝에서 속도 + 가속도 = 0 → jerk 없음 → 손가락 ↔ cube contact가 충격 없이 부드럽게 가속.
- mount만 움직임. quat은 그대로. 손가락 joint은 effort_ff로 squeeze 유지 (PD는 contact_pd_kp로 약하게 잡힘).
- 손가락은 articulation chain으로 mount에 매달림 → mount 따라 자동으로 들림.

### cube가 따라오는 메커니즘

mount이 위로 올라가면:
1. 손가락 끝(pulp)이 cube 표면에 일정한 normal force로 눌러져 있음 (effort_ff 덕분).
2. 이 normal force × μ = friction 상한.
3. cube를 들어올리려면 cube의 무게(mg ≈ 0.1kg × 9.81 = 1N)보다 큰 wrench (force + torque)가 필요.
4. 손가락의 normal force가 충분히 크고 friction이 cube weight을 지탱하면 cube가 손에 정지마찰로 붙어 같이 올라옴 → **follow_ratio ≈ 100%** (HELD).
5. friction이 부족하면 cube가 손가락 표면에서 미끄러져 내림 → **follow_ratio < 100%** (SLIPPED).
6. 손가락이 cube를 못 잡아두면 lift 시작 가속이 cube를 옆으로 튕겨냄 → **lateral 큰 값** (kick-out, axial closure 부족 case).

### 핵심 파라미터

| 파라미터 | 영향 |
|---|---|
| `--lift_dz` (default 0.05m) | 들어올리는 높이 |
| `--n_lift_sec` (default 8s) | lift 시간 — 짧으면 가속 ↑ → slip 가능성 ↑ |
| `--friction` (verified 0.5) | μ_set. μ_eff ≈ (μ_set + 0.5) / 2 |
| `--grip_effort_*` | 손가락별 squeeze 토크 — normal force ↑ → friction ↑ |
| `--contact_pd_kp` (B1, 새 옵션) | contact joint PD stiffness. 낮을수록 effort 주도 |
| `--use_held_q` | PD target을 synth_q 대신 actual joint_pos snapshot으로 변경 — PD vs effort 충돌 회피 |
| `--curl_signs` | URDF 기반 squeeze 방향 (synth_q 노이즈 부호 회피) |

---

## 성공/실패 판정 (`SETTINGS.md` 임계값)

`scripts/b0_lift.py` 끝에 출력되는 metric:

| metric | 의미 | threshold |
|---|---|---|
| `cube rose` | lift 끝에서의 cube Z 상승 (mm) | > 30 → 들림 |
| `follow ratio` | cube_dz / mount_dz | > 80% → 손 따라옴 |
| `cube lateral` | xy 평면에서 origin과의 거리 (mm) | 낮을수록 좋음 (squirt 없음) |
| `max rotation` | hold + lift 동안 cube의 최대 회전 (deg) | < 30 → 안정 grip |
| `cube hold jitter` | hold phase 동안 위치 stddev (mm) | < 5 → 안정 |
| `peak |τ|` (lift) | lift 중 최대 joint torque (Nm) | < 7.5 (effort_limit) |

`VERDICT`:
- `grasp HELD`: cube rose > 30mm AND follow > 80%
- `PARTIAL`: cube rose > 0 but follow < 80% (cube 일부만 따라옴)
- `SLIPPED`: cube rose ≤ 0 (안 따라오거나 떨어짐)

---

## 영상에서 무엇을 볼 것인가

| 시간대 | 보이는 현상 | 물리적 의미 |
|---|---|---|
| 0-4s | 손이 하늘에서 내려와 cube를 감쌈 | Phase 1 traj |
| 4-4.5s | 손이 cube 주위에서 정지 | Phase 2 settle |
| 4.5-6.0s | 손가락이 천천히 cube로 다가가 squeeze 시작 | Phase 3 warmup (effort ramp 0→1) |
| **6.0s 직후 짧은 순간** | **cube가 살짝 튀거나 굴러서 평형 찾음** | **Phase 4 시작 — anchor 해제 transient** |
| 6.0-8.0s | cube가 손 안에서 정지 | Phase 4 hold 안정 |
| 8.0-16.0s | mount이 위로 슬슬 올라감, cube가 따라오면 성공 / 빠지면 실패 | Phase 5 lift |

---

## 비고

- 실로봇에서는 mount이 arm flange에 붙어있고 arm IK + planner가 mount target SE(3)에 도달시키는 trajectory를 만들어야 함. sim에서는 그 단계를 생략하고 mount을 직접 강제(`write_root_pose_to_sim`).
- 손가락 effort는 sim/real 모두 motor에 직접 적용 — 단 sim의 `--grip_effort_*` (Nm 단위)는 real 모터 단위(예: Dynamixel current/voltage)로 별도 매핑 필요.
- Phase 3 warmup의 0→1 ramp은 effort step 변화로 인한 충격을 막기 위한 것. ramp 없이 바로 1× 적용하면 cube가 더 격렬하게 튐.
- `--use_held_q`는 SETTINGS 시절 발견된 trick: PD target을 synth_q에 두면 PD가 effort와 부호 다툼을 함 (cube를 누르려는데 PD가 자세를 풀어버림). actual joint_pos snapshot을 PD target으로 쓰면 PD push≈0이 되어 effort만 작용.
