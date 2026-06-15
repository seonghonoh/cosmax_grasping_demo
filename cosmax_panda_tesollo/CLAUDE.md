# cosmax_panda_tesollo — Stage 4 (Panda + Tesollo arm)

Floating-hand grasp generation (cosmax_grasp_gen) → Panda arm 이식. 새 폴더
작업 (cosmax_grasp_gen은 reference / read-only).

## Goal

Franka Panda + Tesollo DG-5F-M (20 DoF hand) 결합 → 검증된 c11 grasp pose를
arm으로 들어올리기.

## Layout

```
assets/panda/             — symlinks to franka_description URDF + meshes
assets/tesollo/           — symlinks to cosmax_grasp_gen/.../dg5fm/{visual,collision,urdf}
urdf/                     — combined panda+dg5fm URDF (built)
outputs/usd_panda_dg5fm/  — UrdfConverter output (panda_dg5fm.usd) + rubber patch (panda_dg5fm_rubber.usd)
outputs/usd_panda_only/   — panda-only USD (composition attempt, archived)
outputs/usd_panda_cosmax/ — Panda + cosmax-USD reference composition (failed — see archive note)
outputs/logs/             — step1c/step2/step3/step4 run logs
scripts/                  — build_combined_urdf, step1c_gui_verify, step2_scene, step3_grasp,
                            step4_lift, patch_arm_usd_rubber_tips, rebuild_arm_usd, diag_*
docs/                     — arm_transfer_success.md (THIS) + diag_archive.md
```

## Status (2026-06-01) — arm transfer 완료

- **Panda + Tesollo 결합**: `build_combined_urdf.py` (Panda arm URDF + DG-5F-M
  mesh URDF + bridge fixed joint panda_link8 → rl_dg_mount, MOUNT_RPY=0
  identity). `step1c_gui_verify.py` GUI 확인 PASSED.
- **Scene (Step 2)**: 0.4×0.4×0.4 robot base + 0.8×1.2×0.5 table + 6 cm cube
  at (0.45, 0, 0.53). reachable (joint1→cube 0.47 m < spec 0.855 m).
- **Grasp + lift (Step 4)**: cosmax c11 idx 0 grasp pose 적용 → **thumb+middle**
  wedge HELD. cube lift 136 mm / 150 mm = 90.7% follow. PhysX contact force
  로 권위 있는 확인 (thumb 2.4 N, index 1.1 N, middle 1.1 N during lift).
- 상세: `docs/arm_transfer_success.md`.

### 주요 검증값 (cosmax 검증 + transfer-safe)

- hand actuator: `ImplicitActuatorCfg(stiffness=20.0, damping=0.5)`
- `effort_limit_sim = 2.0 Nm` (Tesollo stall edge, transfer-safe 상한; 7.5는
  spec 초과 fake — 거부)
- `velocity_limit_sim = 3.14`
- close/squeeze ramp: smootherstep(6t⁵−15t⁴+10t³), c2_lift `_smootherstep` 그대로
- USD: `panda_dg5fm_rubber.usd` (cosmax patch_usd_rubber_tips와 같은 split
  collider + rubber compliant material — real Tesollo 정합)

### Step 별 진행

| Step | 상태 | 핵심 결과 |
|---|---|---|
| 1 (Panda+Tesollo URDF 결합) | ✓ | `build_combined_urdf.py`, MOUNT_RPY=0 |
| 1c (GUI 검증) | ✓ | 27 joints (7 Panda + 20 Tesollo), sweep OK |
| 2 (base + table + cube + reachability) | ✓ | scene OK, IK reach < 0.85 m |
| 3 (cosmax wrist pose → arm IK) | ✓ | Euler sxyz → quat, link7 ← wrist offset |
| 4 (c2_lift sequence + ContactSensor) | ✓ | **HELD 90.7%**, contact force 확인 |
| 5 (motion planning, cuRobo) | TODO | wrist 경로 + grasp(검증된 step4 재사용) |

## ★★ Measurement Bug 교훈 (재발 방지 — 메모리에 박힘)

Step 4 디버깅 중 catch라고 봤던 fingertip gap 13~28mm는 **fingertip 위치 추정 버그**:

- `step4_lift.py`의 `_print_finger_gaps` 초기 버전: fingertip = `rl_dg_*_4` body
  **origin** 사용
- 실제 finger mesh distal은 그보다 `25~36 mm + mesh AABB 18 mm` 더 멀리 있음
- **PhysX ContactSensor**로 확인: 세 손가락 모두 cube와 진짜 contact (1-3 N force)

이 measurement bug 모르고 **100+ sim 실행**:
- 180° about X 회전 추정 → MOUNT_RPY=π → 더 망쳤음 (run12)
- USD composition (cosmax USD reference) → articulation 통합 실패로 떨림 (run11)
- Step 3 Euler-quat 재시도 / finger frame 보정 / force_wrist 등

모두 **fake catch 추적**. 실제로는 첫 grasp(run3)부터 정상 작동.

**원리** (메모리에 박힘):
1. 물리 접촉은 **PhysX ContactSensor**로 직접 — AABB/offset/position 추정 금지.
   `[[feedback-contact-force-not-aabb]]`
2. 측정값과 GUI 거동 모순 시 **측정 코드 자체를 의심**.
   `[[feedback-measurement-vs-gui]]`

## Conventions (from cosmax_grasp_gen)

- Hand rest pose: 4 fingers along link-frame +Z, palm normal +X, thumb along
  link-frame +Y.
- Joint naming: `rj_dg_{1=thumb,2=index,3=middle,4=ring,5=pinky}_{1..4}`.
- DG-5F-M effort joints (close direction): `rj_dg_F_{2,3,4}`; `_1` = abduction.
- wrist frame = `rl_dg_mount` (URDF root link of DG-5F-M); cosmax grasp pose
  WRJTx/WRJRx은 object→wrist (mount) SE(3).
- Euler convention: extrinsic XYZ ("sxyz" in transforms3d); quat composition
  `q_z * q_y * q_x` for Hamilton product wxyz.

## 코드 종료 규칙

`simulation_app.close() → os._exit(0)` + watchdog daemon thread (8 s timeout)
가 hung shutdown 시 force exit. SIGKILL 금지.
