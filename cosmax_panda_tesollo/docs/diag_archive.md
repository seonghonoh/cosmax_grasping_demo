# 진단 스크립트 archive — Step 4 catch debug 100+ run의 기록

`step4_lift.py`의 fingertip gap 측정 버그(rl_dg_*_4 body origin을 fingertip으로
착각)로 **fake catch**를 추적하던 시기 (2026-06-01) 만든 진단 스크립트들.
PhysX ContactSensor로 실제 contact 확인 후 fake 확정 — catch는 사실 처음부터
없었음.

진단 자체는 fake catch 위에서 진행됐으나, 각각 **검증 가능한 사실**을 측정
했음. 동일한 의문이 다시 들 때 같은 측정을 다시 해보기 전에 결과를 참조할 수
있게 archive.

## scripts/diag_fk_compare.py

cosmax USD vs arm USD 같은 wrist target + 같은 finger qpos → fingertip
world position 비교. cosmax wrist target에 두 USD spawn 시도.

- **결과**: cosmax USD는 wrist target에 못 가서 mount world pos err 66mm 발생.
- **결론 (당시)**: fingertip mount-local local-frame pos diff = thumb 11mm /
  middle 1.7mm / index 1.9mm. "thumb FK 11mm 어긋남"으로 잘못 해석함 (실은
  mount frame orientation 차이).

## scripts/diag_fk_identity_spawn.py

두 USD를 identity wrist orientation으로 spawn → mount-local fingertip 비교.
mount placement 차이를 isolate.

- **결과**: cosmax mount world quat = (0.479, 0.811, -0.313, 0.124),
  arm mount world quat = (0.000, 0.924, -0.383, 0.000) — 두 mount frame이
  spawn 시 다른 orientation으로 placed.
- **결론**: cosmax USD 자체 xform = identity인데 sim spawn 시 non-identity →
  spawn artifact. 단순 quat diff를 MOUNT_RPY로 박는 것은 덧칠.

## scripts/diag_pos_vs_ori.py

손가락별 mount-local position diff vs orientation diff 분리.

- **결과**: position diff = 모든 finger_1 base에서 **0.00 mm** (mount frame +
  link 위치 완벽 일치). orientation diff = thumb_1 126°, 다른 손가락 5-6°.
- **결론 (당시)**: thumb 126° baked-in으로 잘못 해석함. 실은 quat 표현
  artifact + measurement bug 잔재.

## scripts/diag_spawn_origin.py

두 USD에서 root → mount → finger chain의 xformOps + ArticulationRoot 위치
+ root_joint 상태 비교.

- **결과**:
  - cosmax: ArticulationRoot at `/dg5f_right`, mount xform identity,
    root_joint 없음, mount는 root 바로 아래.
  - arm: ArticulationRoot at `/panda_dg5fm/root_joint`, mount는 panda_link7/
    link8 아래 nested, panda_link7 default orient = (0, 1, 0, 0) = 180° X.
- **결론**: arm USD finger bodies가 panda_link7의 180° X 회전 inherit. "180°
  bridge 보상" 가설로 잘못 흘렀음 (run12 MOUNT_RPY=π 적용 시 catch 더 악화).

## scripts/inspect_thumb_chain.py / inspect_official_usd_thumb.py / inspect_arm_rj11.py

USD 안의 thumb chain joint origin/axis + body xformOps를 prim 단위로 dump.

- **결과**: 두 USD의 thumb chain joint pos/axis는 수학적으로 동일
  (-0.0162, 0.019, 0.0866) on mount frame. 차이는 link body default orient에만
  존재 (panda_link7의 180° X inherit).

## scripts/inspect_usd.py / inspect_cosmax_mount_xform.py

arm USD 구조 dump — 어떤 prim path에 무엇이 있는지. 특히 finger_4 collision
group 안에 `_4_c` (housing) + `_tip_c` (tip) 자식으로 이미 split된 것 확인.

## scripts/build_panda_cosmax_hand_usd.py + outputs/usd_panda_cosmax/

★ **USD composition 실패 시도 — 보존**

Panda-only USD + cosmax `dg5f_right_rubber_tips.usd` reference + bridge fixed
joint composition으로 합치는 시도. 의도: cosmax 검증된 hand USD를 arm에
그대로 가져와 thumb FK mismatch 해소.

- **결과 (run11)**: spawn은 됨, 그러나 arm/hand가 **떨림 발생** + wrist_err
  9→16mm, finger gap 30mm로 더 악화. PhysX articulation 통합이 reference
  경계 너머에서 깨끗하게 안 됨 — fixed joint가 articulation chain 일관성을
  보장 안 함.
- **결론**: Panda + Tesollo는 **하나의 URDF로 합성 후 UrdfConverter로 변환**
  하는 게 옳음. USD composition은 articulation에 깨끗하지 않음.
- **archive 유지 이유**: 나중에 "Panda+hand USD composition이 더 깔끔하지
  않나?" 재시도 막기 위해. 실패 접근도 자산.

## 마무리

이 진단들이 fake catch 위에서 진행됐다는 사실이 100+ run 디버깅의 핵심 교훈.
물리 접촉 판정은 진단 측정으로 추정하지 말고 PhysX ContactSensor로 직접 묻기
([[feedback-contact-force-not-aabb]]). 측정값과 GUI 거동이 모순되면 측정 코드
자체를 의심하기 ([[feedback-measurement-vs-gui]]).
