# arm transfer 성공 — c11 idx 0, 2.0 Nm, thumb+middle wedge HELD

Panda + Tesollo DG-5F-M USD에서 cosmax c11 idx 0 grasp pose 적용 → cube
grasp + lift 성공. transfer-safe torque(stall edge 2.0 Nm)로 검증.

## 결과 요약

| 지표 | 값 |
|---|---|
| grasp pose | c11 idx 0 (cosmax pool, thumb+middle TIM wedge) |
| effort_limit_sim | 2.0 Nm (Tesollo stall × 1.0, transfer-safe 상한) |
| stiffness / damping | 20.0 / 0.5 (cosmax `envs/dg5fm/__init__.py` 검증값) |
| cube lift | 136.1 mm / 150 mm = **90.7% follow** |
| 회전 안정 | ✓ (GUI 거동 — 회전 없이 안정 hold) |
| VERDICT | **HELD** |

### PhysX contact force (권위 있는 답)

position 추정(AABB/offset) 아니라 PhysX ContactSensor가 매 스텝 계산한
실제 contact force:

| finger | post-squeeze \|F\| | post-lift \|F\| | 상태 |
|---|---:|---:|---|
| thumb | 3.444 N | 2.388 N | ★ touching (cube 잡음) |
| index | 1.700 N | 1.116 N | ★ touching |
| middle | 1.639 N | 1.107 N | ★ touching |
| ring | 0 N | 0 N | (의도 안 함, cpi 미포함) |
| pinky | 0 N | 0 N | (의도 안 함) |

3-finger force closure 형성. lift 중에도 contact 유지 → grip stable.

### 메커니즘

cosmax c11 idx 0의 의도된 wedge: **thumb + middle (TIM)** 가 cube를 양 옆에서
잡고, index가 보조. 이 자세가 arm Panda+Tesollo에서 그대로 재현됨.

## 사용 방법

```bash
cd /home/shnoh/projects/cosmax_panda_tesollo
source ~/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab
python -u scripts/step4_lift.py --idx 0 --hold_seconds 15
```

- USD: `outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd` (rubber tip applied)
- 시뮬레이션 phases: settle → pre-grasp → wrist descend → finger close →
  squeeze → lift (c2_lift 순서 이식)

## 변경 항목 선별 (전부 valid, 유지)

| 항목 | 상태 | 정당성 |
|---|---|---|
| URDF bridge `MOUNT_RPY` | `0 0 0` (identity) | π 시도 후 되돌림 (catch 추적이 measurement bug 였음을 모를 때 시도) |
| Tesollo USD = rubber tip patched | 유지 | real Tesollo 손가락이 고무 — 정합 |
| arm hand actuator PD | stiffness 20 / damping 0.5 | cosmax `envs/dg5fm/__init__.py` 검증값 |
| effort_limit_sim | 2.0 Nm | Tesollo stall(2.0Nm) × margin 1.0 — transfer-safe |
| finger close/squeeze ramp | smootherstep(6t⁵−15t⁴+10t³) | cosmax `c2_lift.py:226` 동일, no-jerk |
| close 단계 분리 | wrist 도달 → 손가락 close (wrist-finishes-first) | cosmax overlap 방식보다 안전, catch 검증에 활용 |
| `_print_contact_forces` 진단 | 추가 | PhysX 권위 — 측정 추정 대체 |
| `_print_finger_gaps` (tip-offset) | 유지 | 보조 진단; URDF tip joint origin + mesh AABB max |

## ★★ Measurement Bug 교훈 (반드시 기록 — 재발 방지)

catch라고 봤던 13~28mm fingertip gap은 사실 **fingertip 위치 추정 버그**:

- `step4_lift.py`의 초기 measurement: fingertip = `rl_dg_*_4` body **origin** 사용
- 실제 손가락 끝 mesh는 그보다 **25~36mm** 안쪽 (rj_dg_*_tip fixed joint origin offset)
- 추가로 mesh AABB distal +17.6mm까지 합치면 손가락이 cube에 진짜 닿음

이 measurement bug를 모르고 **100+ 회 sim 실행 + 디버깅**:
- 180° about X 회전 추정 → bridge `MOUNT_RPY=π` 적용 → 더 망쳤음
- arm USD root→mount transform 의심 → spawn artifact만 확인
- USD composition (cosmax USD를 reference) 시도 → articulation 통합 실패로 떨림
- finger frame 보정 / Step 3 Euler-quat 재시도 등

모두 **fake catch** 추적이었음.

**원리 (메모리에 박힘)**:
1. 물리 접촉 판정은 **PhysX ContactSensor**로 직접 조회 — AABB/offset/position 추정 금지.
2. 측정값과 GUI 거동이 모순되면 **측정 코드 자체를 의심**. 우리가 "측정보다 GUI" 원칙을
   입으로만 말하고 측정 버그를 의심 안 한 게 100+ 시도 원인.

이 교훈은 [feedback-contact-force-not-aabb] 와 [feedback-measurement-vs-gui] 메모리에 박힘.

## 검증 빈 구멍 메움 (cosmax 쪽 c2_lift 정정 포함)

c11 lift 검증이 `c2_lift.py`의 default `motor_torque_max=7.5`로 흘러갔음. 7.5 = Tesollo stall(2.0)
× 3.75 = spec 초과 fake. transfer-safe 상한은 2.0 (stall edge).

★ **빈 구멍 원인**: 검증 스크립트가 `--motor_torque_max` 인자를 안 줘서 default(7.5)로 흘러감.
★ **교훈**: 검증은 default 암묵 의존 금지. 검증값은 스크립트에 명시.

상세는 cosmax `docs/cube_grasp_baseline_c11.md`. arm 이식 검증값 = `2.0 Nm` (이 문서 idx 0
결과로 확정).

## 변경 파일 목록

- `scripts/build_combined_urdf.py` — MOUNT_RPY=0 유지 (π는 catch bug 추적 중 시도, 되돌림)
- `scripts/patch_arm_usd_rubber_tips.py` — rubber tip + split collider
- `scripts/rebuild_arm_usd.py` — URDF → USD (rubber patch 포함) 재빌드 helper
- `scripts/step4_lift.py` — Phase 0-5 c2_lift 순서 + tip offset measurement + ContactSensor
- `outputs/usd_panda_dg5fm/panda_dg5fm_rubber.usd` — 사용 USD
- `outputs/logs/step4_run16.log` — contact force 검증 run
