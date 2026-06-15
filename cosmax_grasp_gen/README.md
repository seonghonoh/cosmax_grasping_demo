# cosmax_grasp_gen

Tesollo DG-5F-M (5-finger dexterous hand) 용 grasp pose 합성 + IsaacSim/IsaacLab
lift 검증 파이프라인.

## Generator 분기 구조

이 repo는 grasp generator를 **갈아끼우는 형태**로 운용한다. assets와 lift 검증단은
공유하고, generator 단(`scripts/grasp_synth_runner.py`, `third_party/<gen>/`,
`grasp_gen/<gen>/`, `outputs/<gen>/`)만 교체한다.

| 영역 | 경로 | 비고 |
|---|---|---|
| **공유** (assets) | `assets/hands/dg5fm/`, `assets/objects/` | URDF / mesh / contact candidates |
| **공유** (lift 검증) | `scripts/b0_lift.py`, `scripts/c0_scene.py`, `scripts/c1_lift.sh` | 어떤 generator의 출력이든 검증 가능 |
| **공유** (IsaacLab env) | `envs/dg5fm/` | `DG5F_RIGHT_CFG` ArticulationCfg |
| **SeqMultiGrasp** (기존) | `third_party/SeqMultiGrasp/`, `grasp_gen/diagnostic/` | DFC + simulated annealing |
| **GraspQP** (예정) | `third_party/GraspQP/`, `grasp_gen/graspqp/`, `outputs/graspqp/` | 전환 진행 중 |
| **Archive** | `archive/seqmultigrasp/` | SeqMultiGrasp era 성공 증거 보존 (GraspQP와 비교 baseline) |

검증된 SeqMultiGrasp baseline (전환 직전 상태):
- **4-finger 측면 grasp** — `idx 16` (opp_dot 0.955), μ=2.0 → cube +60mm honest lift
- **5-finger form-closure cage** — `idx 64` (top-down + levitate batch), **μ=0.5 (현실 마찰)** → cube +77mm
  - 진단/비디오: `archive/seqmultigrasp/verification_logs/d_idx64_mu0.5/`
  - 검증된 lift 인자: `archive/seqmultigrasp/SETTINGS.md`

---

## 1. 환경 설정

### 시스템 요건
- Ubuntu 22.04 / 24.04
- CUDA 12.x 지원 NVIDIA GPU (최소 8GB VRAM)
- X server (GUI 시각화 시) 또는 headless 가능

### 의존성
| Stack | Version |
|---|---|
| IsaacSim | 5.1.0 |
| IsaacLab | 2.3.2 (pip 설치) |
| Python | 3.11 (isaaclab) / 3.12 (grasp_synth) |
| PyTorch | 2.7.0+cu128 (isaaclab) / 2.7.1+cu128 (grasp_synth) |
| Conda env | `isaaclab` (lift 검증용) + `grasp_synth` (합성용) |

### Conda env 설치 요약

**`isaaclab` 환경** — IsaacLab 공식 가이드 (https://isaac-sim.github.io/IsaacLab/)
참조. 우리 추가 의존성:
```bash
conda activate isaaclab
pip install imageio[ffmpeg]      # GUI 영상 녹화
pip install urdf-parser-py       # 진단 스크립트 FK
```

**`grasp_synth` 환경** — SeqMultiGrasp DFC 합성용 (CUDA-compiled PyTorch3D 필요):
```bash
conda create -n grasp_synth python=3.12
conda activate grasp_synth
conda install -c conda-forge cuda-nvcc=12.8     # ★ PyTorch3D build 전 필수
pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install "numpy<2"                            # transforms3d 0.4.2 호환
pip install trimesh transforms3d urdf-parser-py pytorch_kinematics
pip install pycollada                            # .dae 시각 mesh load
pip install hydra-core omegaconf loguru kaolin   # SeqMultiGrasp 의존성
pip install --no-build-isolation \
    git+https://github.com/facebookresearch/pytorch3d.git
```

### Third-party 클론

`third_party/` 는 .gitignore 처리 — clone 후 다음을 받아둔다.

```bash
mkdir -p third_party && cd third_party

# 1) SeqMultiGrasp (기존 generator, 호환성 + 비교용 보존)
git clone https://github.com/hesic73/SeqMultiGrasp.git
#   ↑ pin: 우리 검증 시점 main (2026-05-21 기준).
#   합성 시 `scripts/grasp_synth_runner.py` 가 자동 patch 적용
#   (Z-up ground / DG5FM HandModel / finger-stratified init).

# 2) GraspQP (전환 후 generator) — 전환 작업 시 추가 예정
# git clone <GraspQP-URL>.git GraspQP
#   ↑ pin은 generator 첫 도입 시 commit hash 로 README에 박제.

# 3) DG-5F-M robot assets (visual/collision mesh, IsaacSim USD)
git clone <delto_m_ros2-URL>.git delto_m_ros2
#   사용 경로:
#     third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd
#     third_party/delto_m_ros2/dg_description/meshes/dg5f_right/{visual,collision}/
```

### Asset 재생성

`assets/` 의 mesh/usd 바이너리 (.dae / .STL / .usd / .obj) 는 .gitignore 로 빠져 있다.
clone 후 다음으로 채운다:

```bash
# 1) 시각 + 충돌 mesh: third_party/delto_m_ros2 에서 복사
cp third_party/delto_m_ros2/dg_description/meshes/dg5f_right/visual/*.dae \
   assets/hands/dg5fm/visual/
cp third_party/delto_m_ros2/dg_description/meshes/dg5f_right/collision/*.STL \
   assets/hands/dg5fm/collision/

# 2) IsaacSim USD wrapper: third_party/delto_m_ros2 의 USD 그대로 ref
#    assets/hands/dg5fm/dg5f_right_free.usd 는 git tracked URDF에 의해 재구성됨
#    (또는 cosmax_multigrasp 의 export 절차 참조)

# 3) sphere-tip URDF: 합성용 변형
python grasp_gen/diagnostic/make_sphere_tip_urdf.py    # → dg5f_right_sphere_tips.urdf

# 4) cube object (object_code=cube_6cm 합성에 사용)
python grasp_gen/diagnostic/make_scaled_cube.py --edge_cm 6

# 5) (선택) bunny / 다른 mesh 추가 시
python grasp_gen/diagnostic/obj_to_usd.py --obj <decomposed.obj> --usd assets/objects/<name>.usd
```

---

## 2. 폴더 구조

```
cosmax_grasp_gen/
├── README.md              ← 이 파일
├── CLAUDE.md              ← 프로젝트 상태/규약 (Claude Code용)
│
├── assets/
│   ├── hands/dg5fm/
│   │   ├── dg5f_right_free.usd               IsaacLab spawn용 USD (floating root)
│   │   ├── visual/*.dae                      28개 시각 mesh
│   │   ├── collision/*.STL                   28개 충돌 mesh (mesh-collision 합성용)
│   │   └── urdf/
│   │       ├── dg5f_right_primitive.urdf     ★ 모든 link box AABB collision
│   │       ├── dg5f_right_sphere_tips.urdf   ★ tip만 inscribed sphere (합성 채택)
│   │       ├── dg5f_right_mesh.urdf          모든 link mesh collision
│   │       ├── dg5fm_contact_candidates.json 182개 contact candidate
│   │       └── meshes/box.obj                SeqMultiGrasp HandModel용
│   └── objects/
│       └── bunny_v2.usd                      OBJ→USD 변환 (cube 외 객체 lift용)
│
├── envs/dg5fm/__init__.py                    IsaacLab ArticulationCfg (DG5F_RIGHT_CFG)
│
├── grasp_gen/diagnostic/                     진단·시각화·합성 도구
│   ├── audit_poses.py                        pose 카테고리/통과율 audit
│   ├── opposition_audit.py                   opp_dot 기준 ranking
│   ├── build_contact_candidates.py           link-aware contact candidate 생성
│   ├── make_sphere_tip_urdf.py               sphere-tip URDF 생성
│   ├── make_scaled_cube.py                   cube_5cm/6cm mesh 생성
│   ├── obj_to_usd.py                         OBJ→USDA (object 추가용)
│   ├── render_grasp_batch.py                 4-view PNG 일괄 render
│   ├── inspect_pose.py                       단일 pose GUI/headless 점검
│   ├── plot_lift_timeline.py                 lift 시계열 plot
│   └── check_*.py                            collision/joint-limit 진단
│
├── scripts/
│   ├── b0_lift.py                            ★ lift 메인 스크립트 (synth pose → IsaacLab)
│   ├── grasp_synth_runner.py                 SeqMultiGrasp wrapper + 우리 patch
│   ├── dg5fm_hand_model.py                   mesh-collision HandModel subclass
│   ├── gui_record.sh                         GUI x11grab 영상 녹화 헬퍼
│   ├── run_b0_synthesis.sh                   v1/v2/v3 합성 (구버전)
│   ├── run_b0v6_sphere_tips.sh               sphere-tip 합성
│   ├── run_b0v7_ground.sh                    +Z-up ground patch
│   └── run_b0v8_cube6cm.sh                   ★ 채택 합성 (cube 6cm)
│
├── third_party/                              SeqMultiGrasp 등 외부 코드 (clone)
└── outputs/
    ├── result/
    │   ├── synthesis_report.md               합성 조건/결과 정리
    │   ├── synthesis_report_en.md            영문판
    │   └── poses/*.png                       top entries 4-view PNG
    ├── b0_lift/                              lift 시뮬 PNG + log
    ├── videos/                               GUI 영상 (mp4)
    └── synth_b0/                             합성 batch log + audit txt
```

---

## 3. Grasp pose 합성 실행

### A) 채택 batch 재현 (cube 6cm, sphere-tip, Allegro defaults)

```bash
cd ~/projects/cosmax_grasp_gen
bash scripts/run_b0v8_cube6cm.sh
```

소요: ~14분 (RTX 4070), 128 poses 생성.

출력:
- `third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy`
- 합성 로그: `outputs/synth_b0/run_v8_cube6cm.log`

스크립트가 자동으로 적용하는 patch (`scripts/grasp_synth_runner.py`):
- 합성 URDF = `dg5f_right_sphere_tips.urdf` (tip이 inscribed sphere)
- Z-up ground term patch (`_patch_energy_ground_to_z`)
- DG5FM-aware HandModel + joint-name 매핑
- Finger-stratified contact init (`_install_dg5fm_init`)
- ManiSkill validation stub (no-op)

### B) Audit (pose 분류 + 통과율)

```bash
python grasp_gen/diagnostic/audit_poses.py \
    --npy third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy \
    --tag v8_cube6cm
```

출력:
- `outputs/synth_b0/pose_audit_v8_cube6cm.csv` (entry별 metric)
- `outputs/synth_b0/pose_audit_v8_cube6cm.txt` (요약 통계)

기대 결과: `multi3+ 34%`, `pinch2 19%`, `pass ALL 20%`.

### C) Opposition ranking (top entry 선정용)

```bash
python grasp_gen/diagnostic/opposition_audit.py \
    --npy third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy
```

`opp_dot` 내림차순으로 top 20개 출력. ★ 채택 idx 16 opp_dot 0.955.

### D) 4-view PNG render (top entries)

```bash
python grasp_gen/diagnostic/render_grasp_batch.py \
    --npy third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy \
    --cube_size 0.06 \
    --idxs 16,125,64,50,87,30,79,35,127,109,86 \
    --out_dir outputs/result/poses
```

소요: 단일 IsaacLab session ~50초 (11개 모두).

### E) 다른 object/cube 크기로 합성

큰 cube:
```bash
python grasp_gen/diagnostic/make_scaled_cube.py --edge_cm 5    # cube_5cm
python grasp_gen/diagnostic/make_scaled_cube.py --edge_cm 6    # cube_6cm (이미 있음)
```

이후 `scripts/run_b0v8_cube6cm.sh` 를 복사해 `object_code=cube_5cm` 등으로 수정.

다른 mesh (bunny 등):
```bash
python grasp_gen/diagnostic/obj_to_usd.py \
    --obj third_party/SeqMultiGrasp/data/meshdata/bunny_v2/coacd/decomposed.obj \
    --usd assets/objects/bunny_v2.usd
```
IsaacLab spawn 시 `b0_lift.py --object_usd assets/objects/bunny_v2.usd` 로 사용.

---

## 4. Lift 검증 실행

### A) 채택 결과 재현 (table-mode lift)

```bash
python scripts/b0_lift.py \
    --npy third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy \
    --idx 16 --tag result_repro \
    --damping 0.5 --cube_size 0.06 --table \
    --grip_effort_thumb_flex 0.3 --grip_effort_thumb_opp 0.25 --grip_effort_fingers 0.15 \
    --n_traj_sec 4.0 --n_settle_sec 0.5 --n_warmup_sec 1.5 \
    --n_hold_sec 2.0 --n_lift_sec 8.0 --lift_dz 0.05
```

기대 출력:
```
mount lifted    : +50.0 mm in Z (target 50 mm)
cube max rotation : 18.7 deg
cube hold jitter  : ~1.8 mm
cube rose       : +59.9 mm in Z
cube lateral    : ~15 mm
follow ratio    : 120% (cube_dz / mount_dz)
VERDICT: grasp HELD (cube followed hand)
```

### B) GUI 시각화 + 영상 녹화

`--gui` flag 추가 (headless 대신 IsaacSim 윈도우 띄움):
```bash
python scripts/b0_lift.py --npy ... --idx 16 --gui --table --damping 0.5 ...
```

자동 ffmpeg 녹화 wrapper:
```bash
bash scripts/gui_record.sh outputs/videos/my_lift.mp4 20 -- \
    python scripts/b0_lift.py --npy ... --idx 16 --gui --table ...
```
ffmpeg x11grab으로 IsaacSim 윈도우 region 22초간 녹화.

### C) 옵션 표

`scripts/b0_lift.py` 주요 인자:

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--npy` | (필수) | synth `.npy` 경로 |
| `--idx` | None | 특정 entry index (없으면 `--rank 0`) |
| `--rank` | 0 | energy 정렬 기준 rank |
| `--cube_size` | 0.042 | cube 모서리 (m) — 합성 시 사용한 크기와 일치 |
| `--object_usd` | None | cube 대신 USD object spawn |
| `--object_z_lower` | None | object의 mesh-frame min-z (table 높이 계산용) |
| `--table` | False | table 모드: cube가 table 위에 정좌, anchor 해제 시 낙하 0mm |
| `--damping` | None | env 기본 (0.5) override, kd ↑ → 더 over-damped |
| `--grip_effort_thumb_flex` | 0.6 | thumb 굴곡 effort (Nm) |
| `--grip_effort_thumb_opp` | 0.5 | thumb opposition effort |
| `--grip_effort_fingers` | 0.3 | 다른 finger 굴곡 effort |
| `--contact_threshold_mm` | 15.0 | gap < 이면 effort 적용 (contact-mask) |
| `--tighten_initial_scale` | 1.0 | <1.0 이면 warmup 끝 effort scale, hold 동안 1.0× 로 ramp |
| `--use_held_q` | False | Phase 3 시작 시 joint_pos snapshot → PD target (Stage 1 패턴) |
| `--joint_clamp` | False | 매 step joint_pos를 URDF limit으로 clamp (soft mechanical stop) |
| `--gui` | False | IsaacSim 윈도우 띄움 (시각화) |
| `--gui_seconds` | 0 | --gui 시 N초 후 자동 종료 (영상 wrapper용) |
| `--n_*_sec` | various | 각 phase 길이 (s) |
| `--lift_dz` | 0.20 | lift 거리 (m) |

검증된 stack (위 A의 명령) 인자를 그대로 따르는 것이 안전. 변경 시 영상으로 확인 권장.

### D) Lift 결과 산출물

`outputs/b0_lift/<tag>_*`:
- `scene_p0_spawn.png` … `scene_p5_lift_top.png` — phase별 4-view RGB
- `trajectory.png` — mount/cube z 그래프
- `rotlog.pkl` — high-freq cube 위치/각도 시계열
- `run.log` — full stdout (effort 출력, contact set, FINAL 등)

Timeline plot 생성:
```bash
python grasp_gen/diagnostic/plot_lift_timeline.py \
    --rot_log outputs/b0_lift/result_repro_rotlog.pkl \
    --phases "6.0,8.0" --phase_names "warmup,hold,lift" \
    --out outputs/b0_lift/result_timeline.png
```

---

## 5. 주의 사항 (코드 사용 시 알아야 할 것)

### 합성 측면
1. **Synth 좌표계 ≠ IsaacLab 좌표계** — SeqMultiGrasp 원본은 Y-up 가정.
   우리 `_patch_energy_ground_to_z` 가 Z-up 으로 patch. 만약 우리 wrapper 우회해서
   원본을 직접 호출하면 ground constraint 가 잘못된 axis로 적용됨.
2. **Tip collision 형상 일치 중요** — 합성 URDF tip이 box AABB이면 IsaacLab
   convex hull과 mismatch (high_pen 70%). 항상 `dg5f_right_sphere_tips.urdf`
   사용 (`scripts/run_b0v8_*.sh` 의 `GRASP_SYNTH_HAND_URDF` 참조).
3. **Contact candidates pulp axis** — 우리 candidate JSON은 link-aware
   (thumb pulp = +Z, fingers 2-5 pulp = +X). 일률적 +X 가정은 thumb pulp를
   엉뚱한 면에 놓아 합성 실패. 변경 시 `build_contact_candidates.py` 재실행.
4. **`object_min_z` 가 cube에 대해서만 자동** — bunny 등 다른 object는
   `--object_z_lower <mesh의 min Z>` 명시 필수.

### Lift 측면
1. **★ Position PD overshoot 금지** (push trick) —
   `set_joint_position_target(synth_qpos × 1.x)` 로 cube 너머 target 두지 말 것.
   PD가 cube를 unreachable target 으로 미는 sim trick = real motor 과전류 → transfer 불가.
   honest impedance: target = synth_qpos 그대로, **τ_ff (effort)** 가 grip 원천.
2. **Effort sign-matched** — `b0_lift.py` 의 `_signed_eff` 가 synth_qpos sign에
   맞춰 effort 방향 결정. 음수 joint에 양수 effort 주면 손가락 펴짐 (반대 방향).
3. **Contact-mask 유지** — 안 닿은 finger에 effort 주면 air 굴곡 → 손 출렁임.
   `--contact_threshold_mm` 로 gap 기준 effort 적용.
4. **측정 < GUI** — 수치 (jitter, follow ratio 등)만 보지 말고 GUI/영상으로 확인.
   특히 cube rotation/lateral drift 는 follow ratio 100% 보다 중요한 신호.
5. **충격 artifact 주의** — floating mode (anchor 해제 시 cube 5mm 낙하) 가
   grip을 pre-load 해서 lift 가짜 성공할 수 있음. Honest 검증은 `--table` 사용
   (cube 낙하 0mm).
6. **Self-collision OFF** — `enabled_self_collisions=False` (env config). True
   면 synth pose의 finger-팜 overlap 으로 thumb이 cube에서 100mm+ 밀려남.
   Joint position limit은 `solver_velocity_iteration_count=4` 로 enforce.
7. **Friction μ=2.0** — `RigidBodyMaterialCfg(static_friction=2.0, dynamic=2.0)`
   ground+cube 양쪽에 적용. PhysX default (~0.5) 로는 friction-only lift 미달.
8. **Lift 가속도 작게** — `lift_dz=0.05, lift_sec=8.0` (smootherstep) 이 검증됨.
   더 빠른 lift 는 joint lag/saturation 발생, cube slip.

### 디버깅
- 합성 발산 시: `outputs/synth_b0/run_v8_*.log` 의 Annealing 진행률 확인.
  `cal_energy ground term: Y → Z axis` patch 적용 메시지 있어야 정상.
- Lift slip 시: `_rotlog.pkl` 의 timeline plot, contact set 출력 (thumb 빠지면
  self-col 의심), `applied_τ` 출력 (saturation = effort_limit 7.5 도달).
- Joint wind-up (q > π/2) 시: `enabled_self_collisions=True` 시도 → 단 contact
  set 변할 수 있음.

---

## 6. 결과/문서 위치

원격(GitHub) 에 박제되는 것:
- `archive/seqmultigrasp/` — SeqMultiGrasp era 성공 증거 보존 (GraspQP 비교 baseline)
  - `README.md`, `SETTINGS.md` — 검증된 인자 / 임계값 / env 설정
  - `PROJECT_SUMMARY.md` — 전환 직전 프로젝트 요약
  - `synth_batches/` — config.yaml, info.csv (npy는 로컬에만)
  - `verification_logs/d_idx64_mu0.5/` — form-closure 성공 증거 (PNG, traj, rotlog)
  - `verification_logs/c1_idx16/` — Stage-2 reproduction
  - `verification_logs/{friction_sweep,effort_at_mu05}.png` — sensitivity plots
- `PROJECT_SUMMARY.md` — 루트 사본 (최신 상태)
- `CLAUDE.md` — 프로젝트 상태/규약
- `docs/PROJECT_SUMMARY_draft.md` — 의사결정/교훈 작성 노트

로컬에만 보존되는 것 (.gitignore 처리):
- `outputs/<generator>/` — generator별 합성/lift raw (videos/mp4, npy 포함)
  - `outputs/b0_lift/` — SeqMultiGrasp era lift 실험 raw (~136MB)
  - `outputs/c1_lift/` — Stage-2 검증 raw (sweep)
  - `outputs/graspqp/` — GraspQP 도입 후 모든 새 출력은 여기로 분리
- `third_party/` — 외부 repo (clone 으로 재현)
- `assets/**/{*.usd,*.STL,*.dae,*.obj}` — 큰 바이너리 (위 §"Asset 재생성")
- `archive/**/{*.mp4,*.npy}` — archive 안의 큰 바이너리는 로컬에만
