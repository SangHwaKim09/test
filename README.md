# Project3 · 분리수거 로봇

TurtleBot3 Waffle + OpenMANIPULATOR-X + D435가 자연어 명령 한 번으로 캔·페트병·종이팩을 집어 종류별 수거함에 넣는다.
로봇 드라이버, 컨트롤러, Isaac 브리지는 [`~/waffle_mpx`](https://github.com/SpartaPA/waffle-mpx-lyrical)를 그대로 쓰고, 이 저장소는 그 위에 올리는 오버레이 워크스페이스다.

| 문서 | 내용 |
|---|---|
| [docs/mission_spec.md](docs/mission_spec.md) | 미션 명세 (버전·변경 이력) |
| [docs/architecture.md](docs/architecture.md) | 노드 구성, 토픽·서비스·액션 |
| [docs/test_protocol.md](docs/test_protocol.md) | 회차 ID 규칙, 시험 절차 |
| [contributions.md](contributions.md) | 개인별 Issue·PR·리뷰·시험 링크 |

## 빌드

```bash
source ~/waffle_mpx/src/tools/lyrical_env.bash   # Lyrical + waffle_mpx 오버레이
cd ~/project3
colcon build --symlink-install
source install/setup.bash
colcon test && colcon test-result --all         # 단위 테스트 + 스타일 검사
```

## 실행

새 터미널마다 위 두 `source`와 같은 `ROS_DOMAIN_ID`를 맞춘다.

**Isaac Sim (시뮬레이션)**

```bash
export ROS_DOMAIN_ID=116
ros2 launch recycle_bringup mission.launch.py sim:=true            # Isaac + 컨트롤러 + 미션 노드
ros2 run recycle_command command_input --ros-args -p environment:=sim
명령> 캔 전부 분리수거해
```

**실물**

```bash
# Pi: ros2 launch turtlebot3_manipulation_bringup robot.launch.py   (waffle_mpx README 참고)
ros2 launch recycle_bringup mission.launch.py sim:=false
ros2 run recycle_command command_input
```

| 인자 | 기본값 | 의미 |
|---|---|---|
| `sim` | false | Isaac Sim과 `config/sim` 사용 |
| `headless` | false | Isaac 창 없이 실행 |
| `round` | (기본 배치) | Isaac 회차 배치 json (`assets/usd/rounds/round_NNN.json`) |
| `obstacle` | none | Isaac 장애물: `none` · `bypass`(우회 가능) · `blocking`(우회 불가) |
| `start` | `0.55 0.55 0` | Isaac 로봇 시작 자세 `X Y YAW_DEG` (공통 맵 좌표) |
| `nav` | false | Nav2 실행 (지도 `config/<sim\|real>/map/map.yaml`을 만든 뒤 true). false면 이동 단계를 건너뛴다 |
| `llm_cpu` | sim이면 true | LLM·VLM을 CPU로 실행 (8 GB GPU에서 Isaac과 함께 쓸 때 메모리 부족 방지) |
| `record` / `record_images` | false | rosbag 녹화 (영상 포함 여부) |
| `results_dir` | ~/project3/results | 회차 기록 위치 |

## 정지·초기화

- 비상 정지: `ros2 topic pub --once /emergency_stop std_msgs/msg/Bool "{data: true}"` → 회차는 `SAFETY_STOP`으로 기록된다. 해제는 `data: false`.
- 회차 사이 초기화: 물품을 다시 배치하고 로봇을 Home에 둔다 (개입이 아니라 시작 상태 만들기).
- Isaac 회차 배치는 `round:=<json>`으로 고른다. 새 배치는 `python3 src/recycle_simulation/assets/tools/draw_round.py --seed 7` (usd-core 필요)로 만든다.

## 모델

명령 해석(LLM)과 물품 판단(VLM)은 로컬 Ollama 서버 하나로 처리한다. 모델 이름은 `src/recycle_bringup/config/common/models.yaml`.

## 디렉터리

```
docs/        미션 명세, 구조, 시험 절차, 맵 도면
src/         ROS 2 패키지 9개 (recycle_*)
tools/       replay (bag → 판정 재계산), metrics (지표), calibration (카메라·평면 확인)
results/     runs.csv (회차 원본 기록), metrics/
models/      가중치는 넣지 않음. 받는 방법과 버전만
```
