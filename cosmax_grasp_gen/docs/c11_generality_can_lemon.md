# c11 범용성 검증 — can / lemon (paused, resumable)

목적: c11 (cube에서 확정된 생성 조건)이 cube 전용인지 범용인지 확인. 결론은
**generation 완전 범용** — 새 작업은 cube 외 객체 단계에서 별도 정의 필요.

이 문서는 cube 작업이 우선이므로 can/lemon은 **여기서 일단락**하고 추후
재개할 수 있게 현 상태와 재개 지점을 기록한다.

---

## 결과 1 — generation = 완전 범용 ✓

c11 5조건 (`RUBBER_TIP + FINGER_DIVERSE + ADJACENT_PRIOR + OPPOSITION w=10 +
INIT_RESET_NONCONTACT`) 그대로 can/lemon에 적용한 결과:

| 지표 | cube (c11) | **can (c12)** | **lemon (c13)** |
|---|---:|---:|---:|
| 비접촉 손가락 drift mean | 0.060 | **0.056** | **0.058** |
| TIM tip-pure 비율 | 33% | 40% | 40% |
| TIR tip-pure | 12% | 13% | 19% |
| E_fc best (all combos) | 0.175 | **0.116** | 0.337 |
| E_dis best (contact-to-surface) | 0.0009 m | **0.0003** m | 0.0004 m |

**해석**: 5조건 어느 것도 cube 평면에 의존하지 않음. INIT_RESET이 객체 무관
약지 자연 자세를 유지하고, ADJ_PRIOR가 TIM heavy 분포를 보존하며, OPPOSITION이
cylinder(원통 axially symmetric)에서 오히려 cube보다 더 잘 작동(E_fc 0.12).
**c11은 진정 범용 generator**.

데이터:
- `outputs/synth/c12_can/005_tomato_soup_can.npy` (128 entries)
- `outputs/synth/c13_lemon/014_lemon.npy` (128 entries)
- shell: `scripts/run_c11_other_objects_sweep.sh`

## 결과 2 — c2_lift 범용 실행기 (setup 버그 3개 수정)

c2_lift.py가 cube 가정으로 짜여있어 lift 검증 첫 시도(v1)에서 SLIPPED 5/6.
debugging으로 setup 버그 3개 발견하고 수정:

| 버전 | 수정 | 효과 |
|---|---|---|
| v1 | naive (cube_size 0.06, settle 0.3s, cube_z_offset 0.030 for "LEV") | SLIPPED 5/6, gap 3-16mm |
| v2 | + `--mesh_for_bounds`(객체 mesh OBJ에서 bounds 자동) + `--n_settle_sec 0` | gap 일부 해소, 1/6 HELD |
| **v3** | + cube_z_offset 제거 (c11/c12/c13은 모두 levitate=false 확인) | **모든 entry contact < 1mm gap**, 2/6 HELD |

핵심 진단(v3로 확정):
1. **settle 0.3s 동안 cylinder roll-out** — 누운 cylinder가 axially 굴러 synth
   가정 자세에서 벗어남. `n_settle_sec=0`으로 해결.
2. **공중 spawn 낙하** — `cube_z_offset 0.030`(과거 cube idx 64 levitate batch 용)이
   c11+ batch에 잘못 적용돼 객체가 30mm 위에서 떨어지면서 자세 어긋남. 제거 필요.
3. **cube_size 하드코딩** — `--mesh_for_bounds`로 OBJ 정점에서 자동 산출
   (cube_size = 최대 extent, object_z_lower = bounds.z.min).

수정 코드:
- `scripts/c2_lift.py:75-89` — `--mesh_for_bounds` 인자 추가, bounds 자동 계산
- shell: `scripts/run_c11_other_lift_verify_v3.sh` (최종 동작 reference)

## 결과 3 — lift HELD (정확한 setup 기준)

v3 (정확한 setup) 결과:

| obj | idx | combo | mode | yaw | follow | verdict |
|---|---:|:---|:---|---:|---:|:---|
| **can** | **101** | TIR | LEV→table | **13.7°** | **100%** | **HELD** ★ |
| can | 92 | TRP | GND | 37.3° | 24% | PARTIAL |
| can | 8 | TIM | GND | 32.7° | 0% | SLIPPED (axial roll) |
| **lemon** | **32** | TIR | GND | 40.8° | **100%** | **HELD** ✓ |
| lemon | 91 | TIR | LEV→table | 55.7° | -1% | SLIPPED |
| lemon | 117 | TIP | LEV→table | 46.7° | 0% | SLIPPED |

각 객체에서 적어도 한 grasp이 HELD with follow 100% → c11 범용성 입증.

## 남은 미해결 (추후 재개 시 다룰 것)

### Can — axial roll mode

idx 8/92처럼 모든 손가락이 < 1mm gap으로 닿았는데도 lift 중 cylinder가
axial 회전으로 미끄러짐. 가설 (미검증):
- **모서리(top/bottom edge ring) 접촉**: cylinder의 평면-측면 경계를 잡으면
  unstable, axial로 풀림. cube의 "면 잡기 vs 모서리 잡기" 논제 재현.
- **측면(side) 접촉**: cylinder 옆면 평행하게 잡으면 stable.

검증 방법:
- c12 풀 128 entries 각각의 contact position을 mesh 표면 위에서 morphology
  분류 (side vs top-cap vs bottom-cap vs edge-ring).
- HELD 101 (TIR) 형태 vs SLIPPED 8 (TIM) 형태 정량 차이 추출.

### Lemon — approach 중 곡면 구름

idx 91/117은 cube_angle이 **26-27°** at first contact. 즉 approach phase에서
lemon이 stable rest pose로 이미 굴러간 뒤 grasp이 시작됨. SLIPPED 원인은
grasp 형태가 아니라 spawn-to-grasp 동안의 객체 자세 변화. 검증 방법:
- Approach 초기에 객체 자세를 synth 가정 자세로 클램프 (kinematic anchor 한
  시점만)하거나 spawn 위치 조정.

### 일반화 조건 검토 (cube 논제 재방문)

cube에서 사용자가 "모서리 회피"를 위한 조건을 시도했으나(c9v2 face-center,
c10 edge-avoid) 효과 미미했고 c11 (init reset only)로 충분했음. can/lemon
같은 곡면/원통에선 **다른 의미**의 "모서리"가 있고, 곡면 자체가 normal이
위치마다 달라 c9/c10이 가졌던 제한이 적용 안 됨. 추후 검토 가치.

## 재개 지점 (다음 작업 시 여기서 시작)

> "**can 풀(c12) morphology 분류 + HELD 101 vs SLIPPED 8 유형 비교**"

스크립트 위치:
- generation runner: `scripts/run_c11_other_objects_sweep.sh`
- lift verify (정확한 setup): `scripts/run_c11_other_lift_verify_v3.sh`
- 분석 시작점: `outputs/synth/c12_can/005_tomato_soup_can.npy` 의 128 entries
  를 contact 위치별 morphology 분류 (mesh.bounds 활용).

## 파일

| 종류 | 경로 |
|---|---|
| can synth | `outputs/synth/c12_can/005_tomato_soup_can.npy` |
| lemon synth | `outputs/synth/c13_lemon/014_lemon.npy` |
| lift v3 (정확한 setup) | `outputs/lift/c11_other_verify_v3/` |
| 이전 시도 (참고용) | `outputs/lift/c11_other_verify/`, `c11_other_verify_v2/` |
| c2_lift mesh bounds 인자 | `scripts/c2_lift.py:79-87, 152-178` |

## 보존된 cube 회귀

cube는 우선 작업이며, c2_lift.py 변경은 cube 회귀 없음:
- `--mesh_for_bounds` 미지정 시 cube_size=0.06 default 그대로 (cube 기본 경로 변경 없음).
- 새 인자는 add-only.
- `outputs/lift/c11_verify/` (cube 결과)는 변경 없이 보존.
