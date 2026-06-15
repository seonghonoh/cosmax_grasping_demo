# Cosmax Multi-Object Grasping

## Project goal
- Stage 1: Floating DG-5F-M으로 single-object grasping (손목 위치는 rule-based로 이동)
- Stage 2: DG-5F-M을 Franka Panda에 부착, arm은 motion planning, hand는 grasping
- Stage 3: single object grasping + in-hand rearrangement + Sequential multi-object grasping
- Target: ICRA 2026 submission

## Environment
- IsaacSim 5.1.0 + IsaacLab 2.3.2 (pip 설치)
- Python 3.11, PyTorch 2.7.0+cu128
- Conda env name: `isaaclab`
- 설치는 scripts/setup_env.sh로
- 확정은 아니므로 다른 판단이 있다면 제안할 것

## Machines
- **노트북**: Ubuntu 24.04, RTX 4070 Laptop 8GB — 디버깅, GUI 시각화 (num_envs 1-4)
- **robot10 서버**: Ubuntu 22.04 — 학습, 대규모 시뮬 (RTX 3090) [다른 서버로 바뀔 수 있음 (RTX 4090 or 3090)

## Conventions
- third_party/는 직접 수정 대신 우리 코드에서 상속/override
- Large file은 git에 안 올림 (rsync 사용) (logs/, checkpoints/는 git 미포함)

## ROS2 integration timeline
- Stage 1-3 (sim only): ROS2 미사용. IsaacLab API 직접 사용.
- Real robot test (7월~): isaacsim.ros2.bridge로 sim↔real 통신 brige.
- Policy interface는 ROS2 message format (JointState/JointTrajectory) 친화적으로 설계.

## Hand TCP (task-space reference)
- **Stage 1 TCP** = midpoint of (thumb tip) and (mean of index/middle/ring/pinky tips) in **pre-grasp pose** (see `scripts/03f_midpoint_tcp.py`). 두 contact group의 가운데로 정의 — thumb side와 fingers side가 cube를 양옆에서 균등 접촉.
- Mount → TCP offset in world frame (under current rotation + pre-grasp curl): `(+0.155, +0.030, -0.055)`.
- Mount target = TCP target − offset. 04 grasp 시 TCP = cube center로 두면 thumb과 4-fingers가 cube 양쪽에 자연 배치.
- **거치는 실패 사례 (2026-05-19)**: 5-fingertip mean (Option A, `03d_tcp_compare.py`) → 4 fingers 쪽으로 편향, thumb이 cube에서 17cm 떨어져 closure로 도달 불가. 폐기.
- 향후 (Stage 3 in-hand): 동적 TCP (closure state에서 실시간 추적) + wrist 보정 제어로 TCP 유지. RL/MPC policy가 통합 제어. Stage 1-2 단계에선 고정 offset으로 충분.
- 변경 시 재측정: rotation / pre-grasp curl / `disable_gravity` 바뀌면 `03f_midpoint_tcp.py` 다시 돌려서 offset 업데이트.

## Stage 1 baseline (2026-05-21 확정)
- Pipeline: spawn → approach descent → pre-grasp curl → 5-finger cage closure → post-close settle → effort warmup → cube anchor release / hold → mount-z lift. Script: `scripts/14_grasp_phased.py`, `--max_phase 4 --no_ground --cube_size 0.05`.
- 결과: cube 5cm 7g, lift_dz 0.30m (target 0.075m의 4×), cube_xy 정중앙 유지 (+0.0007, -0.011), 5-finger contact 유지.
- **Position vs effort 역할 분리** (real DG-5F-M current control transfer 가능한 형태):
  - Position target = `held_q` = close ramp 끝 시점의 joint_pos. cube collision으로 close_q에 도달 못한 그 위치. PD push ≈ 0 (target = current state), damping이 contact-bounce 흡수.
  - Grip force는 **순수 effort feedforward**가 담당. 13 flex joint + thumb_opp(1_2).
  - 이전 시도들에서 PD가 unreachable close_q로 push해 grip을 만들던 sim trick은 폐기 — real 모터 transfer 시 과전류/과열.
- **Balanced effort 값** (per-group, real current 변환 기준):
  - `thumb_flex` (rj_dg_1_3, 1_4): **+0.6 Nm × 2**
  - `thumb_opp` (rj_dg_1_2): **−0.5 Nm × 1** (음수 = cube -x face 누름; close_q=−1.7 방향)
  - `fingers` (rj_dg_2_2~5_4, 9 joints): **+0.3 Nm × 9**
  - 균일 effort는 4-finger(9 joints) vs thumb(2 joints) 4.5:1 imbalance로 cube가 thumb 반대편으로 빠짐 (-x/-y). 위 비율은 cube xy 정중앙 유지하는 sweet spot.
- **close_q 값** (envs/dg5fm 기준): thumb_opp=−1.7, thumb_13/14=0.6/0.4, index/middle/ring _2/_3/_4 = 1.6/0.8/0.5, pinky 5_1=0.5, 5_3=1.5, 5_4=0.5. (sweet spot은 script 21 `--mode deep_opp` sweep 결과.)
- **Timing 핵심** (오실레이션 회피):
  - n_close_sec = 0.5 (closure ramp)
  - post-close settle = 0.6s (target = held_q, no effort, anchor on) — PD push 0인 채로 damping이 contact-bounce 에너지 소산
  - effort warmup = 0.6s, linear 0→full ramp (step 충격 방지)
- **Real DG-5F-M current 변환** (Stage 2 transition 시 캘리브레이션):
  - sim effort (Nm at joint) → motor torque = joint_effort / (gear ratio 386.4 × gear efficiency)
  - motor torque → current (A) = motor_torque / Kt (motor torque constant)
  - 위 per-joint effort 값이 변환 baseline. Kt 및 gear efficiency는 실측 필요.
- **Stage 1 핵심 교훈** (Stage 2~3 참고):
  - **측정 < GUI**: 이 단계 측정만 믿어 5번+ 빗나감 (final_q stale state, cube anchor 누락, freeze 후 grip 사라짐 등). GUI가 진실. 모든 결정은 GUI 시각 확인 우선.
  - **Floating root anchor**: `write_root_pose + write_root_velocity_to_sim(zero)` 매 step — velocity 0 안 쓰면 joint reaction torque로 root drift 누적 (22mm/Phase observed).
  - **Cube 크기 vs thumb reach**: 7cm는 thumb이 cube -x face 도달 못 함 (reach 한계). 5cm가 적정. 7cm 가려면 hand pose 자체 변경 (palm-side approach) 또는 더 작은 cube로.
  - **Opposition = force balance**: oppositional grasp는 thumb side inward force ≈ 4-fingers side inward force일 때 성립. 한쪽 우세하면 cube가 약한 쪽 방향으로 빠짐 (실험에서 4가지 escape 방향 모두 관찰).
  - **Grip control 정직성**: position PD push-against-unreachable-target은 sim trick. 진짜 real transferable grasp은 effort-only. Stage 2 Franka 부착 후 gravity-on에서도 같은 원칙 유지.
- 보존 결과물:
  - `outputs/best_entries/stage1_balanced_v2.png` (4-view at lift end)
  - `outputs/best_entries/grasp_geometry_topview.png` (실패 시 cube -x face 비어있던 7cm geometry 진단)
  - 재현 명령: `PYTHONPATH=. python scripts/14_grasp_phased.py --gui --max_phase 4 --no_ground --contact_eps 0.0 --n_close_sec 0.5 --n_effort_warmup_sec 0.6 --n_hold_sec 1.5 --n_lift_sec 3.0 --lift_dz 0.30 --cube_size 0.05 --thumb_opp -1.7 --thumb_13 0.6 --thumb_14 0.4 --grip_effort_thumb_flex 0.6 --grip_effort_thumb_opp 0.5 --grip_effort_fingers 0.3`

## Hand simulation (DG-5F-M)
- IsaacLab PD: `stiffness=20`, `damping=0.2`, `solver_position_iteration_count=32`. 검증은 `envs/dg5fm/__init__.py` docstring + memory `project-dg-isaacsim-module` 참조.
- 자세: **top-down hang** (손가락 -Z, palm normal -Y, mount는 위 z=0.30). `init_state.rot = (0, 1, 0, 0)` — 180° around X로 USD rest pose에서 회전. Stage 2 Franka end-effector convention과 정합.
- Joint naming: `rj_dg_{1=thumb, 2=index, 3=middle, 4=ring, 5=pinky}_{1..4}`. (초기 분석에서 finger 1을 검지로 잘못 추정했었음 — 정정됨.)
- PhysX implicit PD의 effective stiffness는 solver iter에 민감 — iter 8 (default) 에서 nominal stiffness의 33% 만 적용, iter 32에서 99.8% 회복. Gravity-loaded steady-state error 검증 시 iter 늘려야 결과 신뢰 가능.
- 단위 주의: 업스트림 `dg5f_driver`의 ros2_control P=1.5는 effort-domain PID. IsaacLab의 `ImplicitActuatorCfg.stiffness`는 PhysX implicit PD 게인. **두 값 1:1 매핑 X** (단위/주기/damping 모델 다름).
- Sim step rate (단일 hand, 노트북 4070): iter 8 → 500.9 steps/sec, iter 32 → 272.9 steps/sec (1.84× cost). Stage 3 MPC + residual RL 학습 시 wall time 평가에 사용.

## Hand gravity strategy

Stage 1 (floating hand): disable_gravity=True
  - 이유: scripted grasp 알고리즘 검증에 집중. PD 잔류 변수 제거.
  - 한계: real dynamics와 다름. Stage 2 transfer 시 재튜닝 필요.

Stage 2 (Panda arm 부착): disable_gravity=False
  - Panda가 dynamics 처리. Hand 무게가 Panda joint reaction으로 전달.
  - Thumb 잔류 등 자세별 PD 오차 재발생 예상.
  - 대응: PD gain 강화 or feedforward gravity comp. Stage 2 진입 시 결정.

Stage 3 (in-hand rearrangement): MPC plant model에 gravity 포함
  - Real dynamics 완전 시뮬레이션
  - Domain randomization으로 sim-to-real gap 흡수
  
## 방향 B fallback (Allegro → DG-5F-M joint mapping) — 중단
- 시도: Allegro best grasp (succ_2, E=0.058)의 16 joint values를 DG-5F-M 16 joint로 1:1 mapping + thumb sign flip (rj_dg_1_2 limit negative). Wrist는 우리 04 task-space target 그대로.
- 결과: 04 framework 자체가 articulation 발산 — closure 시 fingertip이 cube body 안 강제 진입 → contact force 폭발 → mount drift 30cm+, fingertip 1m+ 멀어짐.
- 추가 디버깅 변수: TCP_H_GRASP, closure speed, wrist frame 변환 (Allegro vs DG-5F-M), joint axis sign mapping — 각각 시행착오 필요.
- 결론: Allegro joint mapping 자체는 가능하나 wrist frame + 04 trajectory framework 두 가지 추가 디버깅 필요 → Step 2 (SeqMultiGrasp 포팅)이 진짜 해결책. DG-5F-M native grasp pose 생성 → IsaacLab에 spawn 시 frame 변환 문제 자동 해결.
- 보존 자료: `scripts/05_allegro_grasp_fallback.py`, `logs/05_allegro_*.log`. Step 2 비교 reference.

## Grasp synthesis (SeqMultiGrasp)
- Reference repo: `third_party/SeqMultiGrasp` (DFC + simulated annealing, MIT). Stage 1에서 grasp pose 생성용으로 사용.
- 별도 conda env `grasp_synth` (python 3.12, PyTorch 2.7.1+cu128). IsaacSim/ManiSkill USD/physics stack 충돌 회피.
- Wrapper: `scripts/grasp_synth_runner.py`. ManiSkill validation은 `utils.validation` + `src.validate_tabletop` 모듈을 `sys.modules` stub으로 우회 (no-op pass-through).
- Hand override: 환경변수 `GRASP_SYNTH_HAND_URDF`, `GRASP_SYNTH_CONTACT_CANDS`, `GRASP_SYNTH_MESHDATA`로 `src/consts.py` runtime patch (Step 2 DG-5F-M 전환용).
- 결과 .npy 중 `*_validated.npy`는 **stub copy** — IsaacLab에서 자체 검증해야 함. 실사용은 `<obj>_success.npy`만.
- 설치 트러블 (다음 머신에서 재현 방지):
  - `cuda-nvcc 12.8` conda install 필수 (PyTorch wheel은 runtime만, compiler 별도).
  - PyTorch3D는 nvcc 있는 상태에서 from-source build (없으면 CPU-only로 build → `Not compiled with GPU support`).
  - `numpy<2` 필수 (`transforms3d` 0.4.2가 numpy 2.0+의 `copy=False` 동작 변경과 비호환).

## DG-5F-M 포팅 (SeqMultiGrasp)
- `scripts/build_dg5fm_primitive_urdf.py` 일회성 변환 → `assets/dg5f_right_primitive.urdf` (commit). Collision = box AABB per link, visual = 원본 mesh path 유지. SeqMultiGrasp HandModel이 mesh collision 지원 안 해서 사전 변환 (γ6 옵션).
- Allegro-hardcoded 이름 매핑 (DG-5F-M 포팅용; build script + wrapper에서 처리):
  | hardcoded | 위치 | DG-5F-M 매핑 | 처리 |
  |---|---|---|---|
  | `base_link` | hand_model.py:158-161, main.py:65 | `rl_dg_mount` | URDF link rename |
  | `link_13.0` | hand_model.py:159-160 | `rl_dg_1_1` (thumb base) | URDF link rename |
  | `_joint_names` 16개 | utils/misc.py:75-78 | `rj_dg_{1..5}_{1..4}` (20개) | wrapper monkey-patch |
  | `assert shape == 25` | utils/misc.py:176 (`hand_pose_to_dict`) | 9+20=29 | wrapper에서 함수 교체 |
- 트러블슈팅 (재현 방지):
  - URDF 저장 시 `xml_declaration=True` → lxml unicode encoding 충돌. `xml_declaration=False, encoding="unicode"` 사용.
  - HandModel가 `URDF_DIR/meshes/box.obj` 의존 (Box collision을 box.obj scale로 load). Allegro의 box.obj를 `assets/meshes/box.obj`에 복사 (commit).
  - Visual mesh path: hand_model이 `dirname(dirname(URDF))/<visual_filename[10:]>` 형식 사용. URDF visual filename을 `package://dg_description/...` → `package://third_party/delto_m_ros2/dg_description/...` rewrite.
  - `pycollada` 의존성 (visual `.dae` mesh load). `pip install pycollada`.

## Collision representation per stage

- Stage 1 (single grasp): SeqMultiGrasp용 convex hull collision (단순화).
  IsaacLab 시뮬레이션은 원본 USD mesh 그대로.

- Stage 3 (in-hand rearrangement): IsaacLab RL/MPC 환경의 정확한 mesh collision 활용.
  SeqMultiGrasp이 Stage 3에도 쓰일 경우 loader 확장 또는 multi-convex decomposition 도입 검토.

핵심: 시뮬레이션 환경 (IsaacLab/IsaacSim)은 처음부터 mesh 지원. 단순화는 SeqMultiGrasp 
grasp pose generation 단계에 한정.
