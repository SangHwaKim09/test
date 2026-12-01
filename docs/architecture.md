# 구조

`task_manager`만 다른 노드를 호출하고, 나머지 노드끼리는 서로 부르지 않는다.

```
command_input ──/mission_command──▶ command_parser ──/task_spec──▶ task_manager ──/run_event──▶ run_logger
                                       (LLM)                          │
             ┌─────────────────────┬──────────────────┬───────────────┼──────────────────┬──────────────────┐
             ▼                     ▼                  ▼               ▼                  ▼                  ▼
     navigate_to_pose          /segment         /select_target   pick_place          /verify_placement   /emergency_stop
        (Nav2 액션)        object_segmenter    vlm_selector      arm_controller     placement_verifier    (구독)
                           (depth → 후보)      (VLM + 규칙)      (+ vla_adapter)
```

## 상태 머신

```
PARSE ─(거부)→ REJECTED
  └→ NAV_TO_SPACE(1→2→3) → SEGMENT → SELECT ─(absent: 다음 공간, 모든 공간에 없음 / 그 밖의 보류: 재관측 2회 초과)→ HOLD
                                 └→ PICK ─(실패: 재관측 후 재시도 2회 초과)→ FAIL
                                      └→ NAV_TO_BIN → PLACE → VERIFY → DONE | FAIL | UNVERIFIED
count = all 이면 NAV_TO_SPACE로 돌아가 대상이 없을 때까지 반복 (대상이 없다고 확인한 공간은 건너뜀)
비상 정지는 어느 단계에서든 SAFETY_STOP
```

재시도 규칙은 `recycle_task_manager/mission.py`에 ROS와 분리돼 있어 `test_mission.py`로 시험한다.

## 인터페이스 (recycle_interfaces)

| 이름 | 종류 | 내용 |
|---|---|---|
| MissionCommand | msg | 회차 ID, 원문 문장, 시각 |
| TaskSpec | msg | target, count(-1 = all), valid, reason, LLM 원출력 |
| ObjectCandidate | msg | 후보 ID, 3D 중심(base_link), 크기, 영상 영역, 점 수, depth_ok |
| RunEvent | msg | 회차 ID, 환경, 단계, 상태, 상세, 원출력, 재시도, 시각 |
| Segment | srv | → 후보 목록 |
| SelectTarget | srv | target + 후보 → select/hold, 후보 ID, 라벨, 사유, VLM 원출력 |
| VerifyPlacement | srv | 수거함 ID → success/fail/unknown, 근거 |
| PickPlace | action | pick(대상) / place(수거함) → 성공, 거부 사유 |

## 구현 상태

| 노드 | 상태 |
|---|---|
| command_parser, command_input | 동작 (Ollama) |
| object_segmenter | 동작 (RANSAC 수평 평면 + 격자 군집) |
| vlm_selector | 동작 (Ollama VLM + 규칙) |
| task_manager, run_logger | 동작 |
| vla_adapter | 검사 로직만, VLA 모델 연결 TODO |
| arm_controller | TODO (항상 실패 반환) |
| placement_verifier | TODO (항상 unknown) |
| Nav2 | 기본 파라미터 복사본, 지도 없음 |

## 시뮬레이션 (Isaac Sim 6.1)

`recycle_simulation/isaac/recycle_scene.py`가 발제 에셋(`recycle_simulation/assets/`, 공통 맵·받침대·수거함·물품 USD)의 `project3_layout.usda`를 불러오고, `~/waffle_mpx`의 로봇 USD와 `RosIO` 브리지를 붙인다. 회차 배치(`round`), 장애물(`obstacle`), 시작 자세(`start`)는 launch 인자로 고른다.
그래서 `/scan`, `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/clock` 토픽 이름이 실물과 같다.
컨트롤러는 `robot.launch.py mode:=isaac`가 `/isaac/joint_states` ↔ `/isaac/arm_commands`로 연결한다.
시뮬 결과는 로직 검증용이며, 실물 성공률에 합산하지 않는다 (`runs.csv`의 `environment` 열로 구분).

### 시뮬레이션 확인 결과 (2026-11-30)

- 헤드리스 기동 약 30~45초 뒤 컨트롤러 4개 active. `RECYCLE_SCENE_READY` 출력 뒤에 컨트롤러를 띄워야 한다 (먼저 띄우면 `/clock`이 없어 전환 실패).
- 공통 맵에서 로봇을 각 공간 관측 위치(받침대 중심에서 0.45 m)에 두면 `/segment`가 받침대 위 물품을 1개씩 찾는다 (공간 1 캔, 2 페트병, 3 종이팩). 받침대+물품 덩어리는 받침대 윗면을 한 번 더 빼서 나누고, 받침대 앞면·모서리 띠·작은 조각은 크기 기준으로 버린다.
- 후보 중심은 보이는 앞면의 중심이라 실제 중심보다 반지름만큼 로봇 쪽으로 치우친다 (캔 약 2.6 cm).
- ~~waffle_mpx Isaac 로봇은 앞으로 약 8.5° 숙여 서 있다~~ → 원인은 URDF 차체 질량 중심이 바퀴 축 위에 있던 것. `isaac/robot_fix.py`로 판 중심으로 옮겨 수평이 됐다(팔을 뻗어도 -0.1°). 이제 물품 전체가 카메라에 보인다.
- URDF 캐스터 상자 → 실물과 같은 지름 19 mm 볼 캐스터 2개(마찰 0 구)로 교체 (`robot_fix.replace_casters`). 팔 자세·주행 모두 기울기 0.0°.
- 바퀴 관절 armature 0.01 kg·m² (`robot_fix.add_wheel_armature`): 바퀴 관성이 너무 작아 정지 중에도 떨리며 굴러가던 문제 해결 (10초 밀림 15 mm → 0.01 mm, 관절값 변화 0.03° 이내).
- 카메라가 받침대 윗면 높이와 비슷해 윗면이 거의 안 보이므로, 받침대+물품 덩어리는 아래부터 높이를 올려 가며 깎아 물품 폭이 되는 높이 위만 남긴다(`peel_support`). 공간 1·2·3에서 캔 4.9×12.8 cm, 페트병 6.0×17.8 cm, 종이팩 5.3×8.9 cm로 실제 크기에 가깝게 잡힌다.
- `mission.launch.py sim:=true nav:=false`로 명령 → 분할 → 선택 → 보류 → 기록까지 이어지는 것을 확인했다.
- 수평 보정 후 VLM: qwen3.5:4b 페트병 3/3, 캔 → `pet`(오답), 종이팩 `unknown`. gemma4:12b 페트병 3/3, 캔·종이팩 `unknown`. (보정 전) VLM(gemma4:12b, 후보 1장씩): 페트병 → `pet` 정답, 캔·종이팩 → `unknown`. 캔은 윗부분이 잘리고 종이팩은 인쇄 없는 흰 상자라 단서가 부족하다. TODO: 라벨 텍스처, 관측 자세(팔 카메라 또는 더 높은 시점), 프롬프트 개선.
- TODO: 후보 여러 장을 한 번에 보내면 VLM이 1개만 답했다. 후보마다 따로 묻는 방식과 비교해 본다.
