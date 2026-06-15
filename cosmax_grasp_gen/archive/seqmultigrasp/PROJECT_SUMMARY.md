# cosmax_grasp_gen — 프로젝트 요약

DG-5F-M 5-finger hand 의 grasp pose 생성 + IsaacLab 검증 파이프라인 요약.
기술적 사실(수치·파일명·설정)은 코드 기준으로 정확히 반영했고, 의사결정 맥락과
교훈은 개발 과정에서 얻은 것을 정리했다.

작성 분담: 기술 초안(§2~8 표/수치)은 코드 측, 의사결정·교훈(§1·2·3·4·5·6·7·9
서술 + §10)은 개발 맥락 측에서 채움.

---

## 1. 프로젝트 개요

- 목표: DG-5F-M 5-finger hand 의 grasp pose 생성 + IsaacLab 검증 파이프라인.
- 합성: SeqMultiGrasp (DFC + simulated annealing) 어댑터.
- 검증: IsaacLab 2.3.2 / IsaacSim 5.1.0 의 table-scene lift.
- 결과: cube 6 cm 에 대해 channel `b0v8` 합성 128 entries 중 채택 `idx 16`
  (4-finger antipodal cage, opp_dot 0.955) 가 table-mode lift 통과
  (cube +59.9 mm, follow ratio 120 %).

### 의사결정 맥락 (왜 이 프로젝트, 왜 이 방향)

이 프로젝트는 Stage 1(scripted single-cube grasp+lift, floating hand)을 마친 뒤,
"손으로 짠 closure를 자동 grasp pose generation으로 대체"하려는 데서 출발했다.
목표는 cube 하나가 아니라 **다양한 object를 잡는 일반적 generator**를 만드는 것이다.

핵심 설계 원칙은 처음부터 하나였다: **optimization은 "올바른 grasp geometry
(object를 둘러싸고 thumb opposition으로 빈 면을 막는 자세)"만 풀고, 마지막 contact과
grip force는 effort control이 메운다.** generator가 완벽한 contact까지 풀 필요가
없다 — pre-grasp가 1~2 mm 떠 있어도 effort가 닿게 한다. 이 원칙이 generator의 부담을
줄이고, 동시에 sim-to-real 일관성(§9 교훈 참조)을 지키는 토대가 되었다.

generator로 SeqMultiGrasp을 택한 것은 한 번 손절했다가 재도전한 결과다. 처음에는
"Allegro 기준이라 DG-5F-M에 generalization이 안 된다"고 보고 손절했으나, 실제 원인은
**contact candidate 배치 버그(thumb mesh가 다른 손가락과 90° 회전인데 일률적으로 +X
face에 candidate를 찍음)**였다. 알고리즘이 부적합한 게 아니라 우리 입력이 틀렸던
것이다. 이를 확인하고 재도전하여 §6의 fix들을 누적해 작동시켰다. (이 손절→재도전이
"외부 reference에 맞춰진 도구를 우리 hand에 옮길 때, 알고리즘을 의심하기 전에 입력
정합부터 확인한다"는 §9 교훈의 출발점이 되었다.)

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

### 파이프라인 설계 결정

**왜 synth와 IsaacLab을 분리하나.** SeqMultiGrasp은 box AABB collision으로 합성하고
IsaacLab은 convex hull로 검증한다 — 두 물리 가정이 다르다. 만약 synth가 "완벽한
contact"까지 풀려 했다면 이 mismatch가 치명적이다(초기에 실제로 그랬다 — synth에서
정밀했던 pose가 IsaacLab spawn에서 gap이 벌어졌다). 대신 synth는 "대략 둘러싸는
geometry"만 풀고 IsaacLab의 정확한 물리에서 effort로 contact을 메우게 하면, mismatch의
치명도가 낮아진다. **각 도구가 잘하는 것만** 맡기는 것이다 — synth는 자세 탐색,
IsaacLab은 contact·동역학 검증.

**왜 phase가 이 순서인가.** floating hand로 검증하는 단계라, grip 형성 동안 cube가
자유낙하하지 않게 잡아두는 장치(cube anchor)가 필요하다. spawn→traj→settle→warmup
까지 anchor ON으로 손이 grip을 만들 시간을 주고, hold에서 anchor를 풀어 "손만으로
잡히나"를 검증한 뒤 lift한다. 단 §6-13에서 보듯 **anchor를 푸는 충격이 floating
모드의 "가짜 성공"을 만들었고**, 이를 table 모드로 제거했다. table 위 cube는 table이
받쳐주므로 anchor 자체가 불필요하다 — 향후 table+Panda 단계에서는 이 phase 구조가
단순해진다(anchor ON/OFF 전환 없음).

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

### 합성 조건 선정 이유

**왜 cube 6 cm.** 처음 4.2 cm cube로는 DFC pass가 0이었다. DG-5F-M 손 크기에 비해
cube가 너무 작아 손가락들이 antipodal로 마주보는 geometry가 안 나왔다 — 손가락이
cube보다 커서 비스듬히 집게 되고, 그 결과 grip이 cube에 회전 토크를 줘 굴러버렸다.
6 cm로 키우자 DFC pass가 26(20.3 %)으로 올랐다. (bunny 6.3 cm가 작은 cube보다 합성이
잘 됐던 것이 미리 신호였다.) 즉 **object 크기를 hand에 맞추는** 것이 합성 품질의
전제였다. Stage 1의 "5 cm OK, 7 cm thumb 도달 실패" 경험과도 일치하는, 적정 크기
범위가 존재한다.

**왜 sphere tip.** DG-5F-M fingertip mesh는 둥근데, box AABB collision은 그 둥근
표면을 직육면체로 부풀려 감싼다. 그 결과 모든 tip contact candidate가 box 안쪽 1.67
mm에 위치했고, candidate를 cube 표면에 닿게 하려 손가락을 밀면 tip box가 cube를
자동으로 1.67 mm 관통해 high_pen이 70 %까지 치솟았다. Allegro는 애초에 tip에 collision
box를 두지 않아 이 문제를 우회한다. 우리는 그걸 모방하되 한 발 더 나아가, tip을
inscribed sphere로 모델링했다 — box처럼 부풀지 않고 mesh처럼 발산하지도 않으며, 둥근
fingertip에 형상이 정합한다. high_pen 70 % → 0 %.

**왜 Allegro default weights.** w_dis=100, n_contact=4 등은 SeqMultiGrasp 저자가
Allegro에 맞춰 튜닝한 값이다. 우리가 초기에 감으로 w_dis를 500까지 올리는 등 단편적
조정을 했으나 일관된 개선이 없었다. "잘 되는 reference(Allegro)의 설정을 그대로
가져오고, 우리 hand 고유의 입력 정합(candidate, tip, 좌표계, object 크기)을 맞추는"
쪽이 훨씬 효과적이었다 — weights를 우리 감으로 바꾸는 것보다, Allegro 값을 두고
입력을 고치는 게 multi-finger 비율을 0 %에서 34 %로 끌어올렸다.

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

### E_fc 만으로 부족한 이유 / opp_dot 의 역할

E_fc(force-closure quality)는 "선택된 contact wrench들이 ℝ⁶을 span하는가" — 즉 정적
force closure가 성립하는가를 본다. 그러나 **E_fc가 낮아도(force closure가 좋아도) lift
시 cube가 grip에서 위로 빠져나가는(escape upward) 경우**가 있었다. E_fc는 "현재 잡힌
상태가 평형인가"를 보지, "어느 방향으로 빠질 수 있는가"를 직접 막지 않기 때문이다.
top-down cage가 cube를 옆/아래로 둘러쌌지만 cube 위가 비어 있으면, E_fc는 좋아도
들어올릴 때 cube가 그 빈 방향으로 squirt out 했다.

opp_dot은 이 빈틈을 메운다. **thumb 접촉 방향과 나머지 finger들 접촉 방향이 얼마나
정확히 마주보는가(antipodal)**를 재는 값으로, opp_dot이 높으면 thumb이 finger들의
반대편을 눌러 cube를 사이에 끼운다 — 즉 cube의 escape 방향을 물리적으로 막는다. E_fc가
"평형 여부"라면 opp_dot은 "escape 차단 여부"다. 둘은 다른 것을 보며, 안정적 lift에는
둘 다 필요하다. (이것은 Stage 1에서 어렵게 배운 "thumb opposition으로 빈 면을 막아라"
교훈의 정량화다.)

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

★ 채택. 4-finger antipodal cage. PNG: `outputs/legacy/result/poses/idx16_4view.png`.

### 채택 기준 의사결정

**왜 opp_dot ≥ 0.85.** §4에서 보듯 E_fc만으로는 escape를 막지 못해, opp_dot으로
한 번 더 거른다. 0.85는 "thumb이 finger들과 거의 마주보는(antipodal에 가까운)" 자세를
남기는 경계로 잡았다 — opp_dot 1.0이 완전 antipodal, 0이 직교다. 0.85 이상이면 thumb
force가 finger force의 반대 성분을 충분히 가져 cube를 끼우고, 그 미만이면 thumb이
옆쪽을 눌러 escape를 못 막는 경향이 관찰됐다. 채택한 idx 16은 opp_dot 0.955로 거의
완전한 antipodal cage다.

**왜 E_fc 외 metric을 추가했나.** 합성기는 E_fc/E_dis/E_pen을 최소화하도록 최적화하지만,
그 세 가지가 다 좋아도 (i) escape 방향이 안 막히거나(→ opp_dot), (ii) lift 동역학에서
미끄러지거나(→ μ·friction), (iii) IsaacLab self-collision에서 thumb이 밀리는(→ self-col
처리) 경우가 있었다. **합성 단계의 정적 metric과 실제 lift의 동적 성공은 별개**이며,
그 격차를 메우는 추가 기준(opp_dot)과 검증 설정(μ, self-col, slow lift)이 필요했다.
이것이 §9의 "측정 < GUI / 정적 metric < 동적 검증" 교훈의 구체적 형태다.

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

### 왜 이 fix들이 필요했는지 / 어떤 순서로 발견했는지

이 fix들은 한 번에 설계된 게 아니라, **하나를 고치면 다음 문제가 드러나는** 순서로
발견됐다. 큰 노이즈를 제거할 때마다 그 아래 가려졌던 세밀한 문제가 보였다.

대략의 발견 순서와 인과:
1. **candidate 버그(#1)** → 손이 cube를 둘러쌈 (이전엔 thumb이 옆면이라 envelop 불가).
   "알고리즘이 아니라 입력이 문제"를 확인한 첫 fix.
2. **sphere tip(#2)** → high_pen 70 % → 0 %. "contact point가 collision box 위에
   있는가"라는 질문에서 출발 — tip point가 box 안쪽 1.67 mm라 닿추려면 관통하던 것.
3. **Z-up ground(#3)** → multi-finger 8.6 → 34.4 %. "바닥에 닿는 pose는 쓰면 안 된다"는
   관찰에서 ground를 넣다가, 부수적으로 Y-up/Z-up 좌표계 mismatch까지 잡힌 보너스.
4. **cube 6 cm(#4)** → DFC pass 0 → 26. cube가 작아 antipodal이 안 나오던 것.
5. **joint limit·write_data·effort sign·contact-mask(#6~9)** → IsaacLab 제어가 synth
   pose를 제대로 추종하게. (limit 미적용으로 손가락이 한 바퀴 돌고, target이 PhysX에
   안 들어가고, effort 부호가 반대고, 안 닿은 손가락이 출렁이던 것들.)
6. **honest impedance / push trick 거부(#10)** → real-transferable 유지. 막힐 때마다
   "target을 cube 너머로 줘서 미는" 손쉬운 길의 유혹이 있었으나 일관되게 거부.
7. **self-col OFF(#11)** → thumb이 100 mm+ 밀리던 것 해결, 5-finger cage 가능.
8. **damping kd=0.5(#12)** → 떨림 잡되 over-damping(cube를 못 따라감)은 피하는 sweet
   spot. "처음 안정 → 점점 발산하는 떨림"이 단서였다.
9. **anchor→table(#13)** → floating "성공"이 anchor 충격 artifact였음을 발견하고
   정직한 평가로 전환. "ON→OFF 전환이 떨림을 만드는 것 아닌가"라는 질문에서.
10. **opposition(#14)** → cube escape upward 차단. 결정타. "thumb이 finger들과
    opposition한 pose가 가장 좋을 것"이라는 관찰에서.
11. **μ=2.0 + slow lift(#15)** → friction borderline에서도 cube 유지. 마지막 동역학
    여유.

핵심은 **#13~15가 "정적으로는 좋은 grip이 왜 동적 lift에서 실패하는가"의 답**이라는
점이다. 합성 metric(E_fc 등)이 다 좋아도, anchor 충격을 빼면(#13) marginal grip이
드러났고, escape 방향을 막고(#14) friction 여유를 줘야(#15) 비로소 정직한 lift가
됐다.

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

### 검증 결과 의미 / 한계

**무엇이 검증됐나.** floating 충격이나 push trick 없이, table 위에서 effort(τ_ff)
기반으로 cube를 잡고 든 것이 검증됐다. effort 기반이라는 점이 중요하다 — DG-5F-M은
current control을 지원하고 BLDC current ∝ torque이므로, sim의 joint effort는 real
current로 변환 가능하다(τ → current = joint_torque / (Kt × gear_ratio × efficiency),
실측 calibration은 real 단계에서). position-PD push(도달 불가 target)였다면 real에서
과전류라 transfer가 안 되지만, 우리는 그것을 거부했으므로 이 lift는 **원리적으로
transfer 가능한** 형태다.

**어디까지가 한계인가.**
- **단일 검증 대상**: cube 6 cm 하나에 대한 결과다. bunny 등 다른 object는 각각
  합성·선별·lift를 다시 거쳐야 하며, table 위 grasp이 friction-only로 marginal한 점은
  object마다 다르게 나타날 수 있다.
- **μ=2.0 가정**: 검증은 friction 계수 2.0에서 성립했다. real DG-5F-M finger pad와
  일반 object 표면의 실제 μ가 이보다 낮으면 grip 여유가 줄어든다. μ 민감도(1.5/1.0)는
  아직 측정 전이며, real 표면 μ 실측이 필요하다.
- **floating mount**: 아직 손목이 floating이다. real에서는 arm(Panda)에 고정되어
  arm의 강성·관성·motion planning이 추가 변수가 된다.
- **sim 물리 가정**: convex hull collision, self-collision OFF(real에서는 기계적
  관절 한계가 대신 막아준다는 가정), solver 설정 등 sim 특유의 단순화가 있다.
- **calibration 미수행**: current↔torque 변환 계수, gear efficiency, 통신 지연 등은
  real 연결 시 실측·보정해야 한다.

요약하면, **"effort 기반의 정직한 lift가 sim에서 작동함"까지가 검증된 것**이고,
real 수치 일치는 calibration 이후의 일이다.

---

## 8. 검증된 산출물 위치

| 파일 | 내용 |
|---|---|
| `outputs/legacy/result/synthesis_report.md` | 합성 조건 + 결과 + 선정 기준 (한글) |
| `outputs/legacy/result/synthesis_report_en.md` | 영문판 |
| `outputs/legacy/result/poses/idx*_4view.png` | top opposition entries 4-view PNG (11개) |
| `outputs/legacy/videos/v15_TABLE_LIFT_SUCCESS.mp4` | 채택 lift 영상 (μ=2.0, 8s slow lift) |
| `outputs/legacy/b0_lift/v8_idx55_timeline.png` | anchor OFF 충격 spike 시각 (floating diagnostic) |
| `outputs/legacy/b0_lift/v9b_table_timeline.png` | table 모드 cube angle 시계열 |
| `third_party/SeqMultiGrasp/data/experiments/b0v8_dg5fm_cube6cm/results/cube_6cm.npy` | 합성 결과 raw (128 entries) |

---

## 9. 의사결정 맥락 / 교훈

이번 grasp pose generation을 작동시키기까지 얻은, 다음 단계와 다른 프로젝트에도
적용될 일반 교훈들.

### 9.1 측정 < GUI / 정적 metric < 동적 검증

수치 지표가 여러 번 틀렸고, GUI·물리가 진실이었다. 대표적으로:
- follow_ratio 99 %를 "성공"이라 본 결과가, 실제로는 cube가 60° 회전하고 60 mm
  쏠린 채 끌려 올라간 것이었다. 단일 지표(따라 올라갔나)는 "어떻게 잡혔나"를 못 본다.
  → 판정은 angle/lateral/jitter + lift를 함께, 그리고 GUI로.
- 합성 metric(E_fc/E_dis/E_pen)이 다 좋아도 동적 lift는 실패할 수 있다(escape,
  friction, self-col). **정적으로 좋은 grip ≠ 동적으로 드는 grip.**

원칙: 중요한 판단은 수치만으로 닫지 말고 GUI/영상으로 확인한다. headless 서버로 가면
PNG/영상 출력과 일관된 카메라 view가 더욱 중요해진다.

### 9.2 sim 부작용 = "가짜 성공"을 경계

sim에는 real에 없는 부작용으로 "성공처럼 보이는" 결과를 만드는 함정이 반복됐다:
- **push trick**: position target을 cube 너머로 줘 PD가 무한정 미는 force로 grip.
  sim에선 잡히지만 real DG-5F-M은 그 각도로 가려다 과전류. (v3, D3, F, K, M에서
  반복 제안됐고 매번 거부.)
- **anchor 충격**: floating 모드에서 cube가 5 mm 자유낙하·bounce하며 grip을 pre-load.
  이 충격이 "floating lift 성공(+98 mm)"을 만들었으나, table로 옮기자 충격이 없어
  marginal grip이 드러나며 실패. 그 "성공"은 artifact였다.

원칙: sim에서 쉽게 되는 길이 real에서 재현 가능한지 항상 묻는다. 재현 불가한
부작용에 기댄 성공은 다음 단계에서 무너진다. **정직한(real-transferable) 경로만
성공으로 친다.** push trick과 정당한 closure를 가르는 기준은 "contact에서 멈추는가"
다 — cube 표면에 닿으면 멈추는 추가 변위(residual closure)는 정당하고, cube 너머로
계속 미는 것은 push trick이다.

### 9.3 합성기는 "모르는 제약"이 있다 — 하나씩 가르쳐야

SeqMultiGrasp은 단순화된 세계(공중에 뜬 object, self-collision 없음)에서 최적화한다.
IsaacLab의 실제 제약을 모르므로, 그 제약을 하나씩 알려줘야 했다:
- self-collision (link끼리 안 부딪힘)
- ground / table (바닥 아래로 손 안 감 — 동시에 좌표계 Y-up/Z-up mismatch도 드러남)
- table 위 grasp의 본질 (아래 면을 못 받쳐 friction-only가 됨 → 공중 grasp ≠ table
  grasp)
- lift 동역학 (정적 force closure ≠ 동적 lift 유지)

원칙: generation 기반 접근에서는 "합성기가 가정한 세계"와 "검증 환경"의 gap을
체계적으로 찾아 메운다. 명확한 물리 제약(ground 등)은 합성기에 넣고, effort로 메울
수 있는 미세 오차(작은 gap)는 검증 단계에 맡긴다(§1 설계 원칙).

### 9.4 real-transfer 원칙

- **입력은 real에서 측정 가능한 것만**: 우리는 contact force feedback 기반 제어
  (OperationalSpaceController)를 검토했으나, real DG-5F-M에 force/촉각 센서가 없어
  채택하지 않았다. joint torque 기반 impedance로 갔다.
- **effort = current**: grip을 effort(torque)로 만들면 BLDC current로 변환된다.
  position-PD push는 변환이 안 되고 과전류다.
- **기계적 한계는 sim에서도 강제**: joint limit clamp는 push trick과 달리 정당하다 —
  real 모터에 실재하는 hard stop을 sim이 모사하는 것이기 때문이다.

### 9.5 외부 reference와의 mismatch는 입력부터 의심

SeqMultiGrasp은 Allegro에 맞춰 튜닝된 도구다. DG-5F-M에서 안 될 때 알고리즘을
의심하기 쉽지만(실제로 한 번 손절했다), 진짜 원인은 거의 다 **우리 hand 고유의 입력
정합 문제**였다: thumb candidate 90° 회전, tip collision 형상, 좌표계 축, object 크기.
"잘 되는 reference의 설정은 그대로 두고, 우리 쪽 입력을 reference에 정합"시키는 것이
감으로 weight를 바꾸는 것보다 효과적이었다.

### 9.6 좋은 질문이 근본 원인을 끌어낸다

이 프로젝트의 결정적 fix 7개 중 6개가 "증상 보고"가 아니라 "왜 그런가"를 묻는
관찰에서 나왔다: contact point가 box 위에 있는가(→ sphere tip), 바닥 조건은(→ ground
+ 좌표계), cube가 작은 것 아닌가(→ 6 cm), effort가 센 것 아닌가(→ 0.5×), ON→OFF
전환이 떨림을 만드는가(→ table), thumb opposition이 답 아닌가(→ opp_dot). 그리고
"closure ramp가 사실 residual 아닌가"라는 질문이, 거부했던 방향(M)을 "contact까지만"
이라는 정당한 형태로 되살렸다.

원칙: 증상(떨림, 실패)을 보고 바로 파라미터를 돌리기 전에, "무엇이 그 증상을
만드는가"를 묻는다. 떨림은 원인이 아니라 결과("cube가 틀어져서 떨린다")인 경우가
많았다.

### 9.7 Stage 로드맵에서 이 작업의 위치

- **Stage 1** (완료): scripted single-cube grasp+lift, floating hand. 검증된 제어
  스택(impedance, effort, opposition의 중요성)의 출처.
- **Stage 1.5 = 이 프로젝트** (완료): grasp pose generation(SeqMultiGrasp) +
  effort-based lift. cube 6 cm에 대해 정직한 table lift 달성.
- **Stage 2** (다음): table scene 정돈 → 다양한 object → Panda arm 부착(motion
  planning + grasp 통합) → 완전 자동.
- **Stage 3** (이후): in-hand manipulation, multi-object sequential.

또한 §9.2에서 본 residual closure 구조(synth pre-grasp + contact까지의 추가 변위)는
**residual RL로 일반화할 수 있는 형태**다 — heuristic하게 푼 closure가 작동함을
확인했으므로, 다양한 object로 갈 때 그 변위를 학습으로 대체하는 길(dexsuite 등)이
열려 있다.

### 9.8 DG-5F-M kinematic 특성의 영향

5-finger(Allegro 4-finger 대비)라 energy landscape가 더 복잡하고 degenerate 수렴이
잦았으며(→ finger-stratified init), thumb mesh가 다른 손가락과 90° 회전이라 candidate
배치(→ per-link pulp axis 자동 추론)와 self-collision 처리에 영향을 줬다. small object
에서 thumb reach가 빠듯한 점(작은 cube에서 antipodal 실패)도 DG-5F-M 손 크기 특성이다.

---

## 10. 후속 작업

### 후속 작업 우선순위 / 범위

검증된 grasp+lift 위에 하나씩 쌓는 단계 순서 (각 단계가 이전 것을 안 깨게 순차):

**1. scene 정돈 + 카메라 view** — table + cube 제대로 배치, 이후 모든 단계에서 재사용할
   일관된·보기 좋은 카메라 view 고정 (적당한 줌). headless 서버 대비.

**2. 정돈된 scene에서 floating hand grasp+lift** — 채택 idx 16 파이프라인 재현
   (scene 정돈이 grasp을 안 깼나 확인).

**3. 다양한 object** — bunny, duck, lemon, bottle 등. ★ 각 object마다 합성(sphere-tip
   + ground + 적정 크기) + opposition 선별 + lift를 다시 거쳐야 함. object마다 적정
   크기·opposition·friction이 다를 수 있어 cube처럼 바로 안 될 수 있음 (이전에 bunny
   table lift가 실패했던 전례 — 단 그때는 opposition/μ/slow lift 적용 전).

**4. Panda 부착 → grasping test** — floating mount → Panda end-effector 고정
   (floating-root override 되돌리기). arm이 손을 pre-grasp 위치로 motion planning으로
   이동 후 grasp+lift. grasp과 별개 문제이므로 1~3단계로 grasp이 안정화된 뒤 부착.

**5. 다양한 object / 완전 자동** — object 인식 → grasp 선택 → arm 이동 → grasp → lift
   → place.

병행·이후 후보:
- robustness: 다른 high-opposition entries(idx 125, 64, 79, 35, 127) 검증, friction
  민감도(μ=1.5/1.0)로 어디까지 lift 가능한지.
- object size sweep(cube_5cm, cube_7cm) 안정 범위 측정.
- residual RL(dexsuite)로 closure 변위 학습 — §9.7의 일반화.
- real DG-5F-M transfer: current↔torque calibration, gear efficiency, 통신 지연,
  실제 표면 μ 실측.
- Stage 3: in-hand rearrangement (multi-object sequential grasp).

작성 시점 진행 상태: §7의 cube 6 cm table lift까지 완료. 다음은 1단계(scene 정돈 +
카메라)부터.
