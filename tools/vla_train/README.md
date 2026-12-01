# 접근(pre-grasp) VLA 재학습

미션 명세대로 VLA는 **집기 전 접근만** 맡는다. 그리퍼를 열고 수평으로, 물품 옆면 3 cm 앞·잡을 높이에 세운다.
waffle_mpx의 색상 재학습(`learning/color-pick-place.md`)과 같은 방식이다. HF VLA(`waffle-hf-vla.pt`)의 SmolVLM2 인코더와 행동 헤드 은닉층을 고정하고, 궤적 회귀층만 새로 학습한다.
색 대신 **지시문의 물품 종류**와 **depth로 찾은 3D 위치**를 조건으로 넣는다. 평가 때 시뮬레이터 정답 좌표는 쓰지 않는다.

| 파일 | 내용 | 실행 Python |
|---|---|---|
| `teacher.py` | 역기구학 교사 (pre-grasp 목표, 위쪽 경유점 → 목표) | (모듈) |
| `approach_sim.py` | 받침대(70 mm) 위 물품 배치, 교사 시연 생성 또는 정책 평가, `--show`로 창 표시 | `~/isaacsim6_venv/bin/python` |
| `adapter.py` | 회귀 입력: 종류 원-핫 + 위치(1·2차) + VLA 특징 128 → 40스텝 관절 궤적 | `~/IsaacLab/.venv/bin/python` |
| `train_adapter.py` | 성공한 교사 시연으로 릿지 회귀 학습 | Isaac Lab |
| `adapter_worker.py` | 평가 때 `approach_sim.py`가 띄우는 정책 프로세스 | Isaac Lab |

## 재현

```bash
cd ~/project3
export OMNI_KIT_ACCEPT_EULA=YES HF_HUB_OFFLINE=1 ISAAC_LAB_PYTHON=~/IsaacLab/.venv/bin/python
SCENE=~/waffle_mpx/simulation/scene.usda
VLA=~/waffle_mpx/src/learning/checkpoints/waffle-hf-vla.pt
# 1. 교사 시연 (배치 8 × 물품 3)
~/isaacsim6_venv/bin/python tools/vla_train/approach_sim.py $SCENE results/vla_train/demos-73 --layouts 8 --seed 73
# 2. 학습
~/IsaacLab/.venv/bin/python tools/vla_train/train_adapter.py results/vla_train/demos-73 $VLA results/vla_train/approach-73.npz
# 3. 처음 보는 위치에서 평가 (창을 띄워 보기)
~/isaacsim6_venv/bin/python tools/vla_train/approach_sim.py $SCENE results/vla_train/heldout-8601 \
  --controller adapter --adapter results/vla_train/approach-73.npz --parent-vla $VLA \
  --layouts 3 --seed 8601 --show --hold 3
```

성공 기준: 최종 손끝이 pre-grasp 목표에서 2 cm 이내, 물품 이동 1 cm 이하, 기울기 10° 이하.

`--video`를 붙이면 옆에서 본 관찰 카메라 영상(오른쪽 아래에 로봇 D435 화면, 위에 시행 이름과 판정)을 `<출력>/video.mp4`로 저장한다. `--show`와 같이 쓸 수 있다.
2026-11-30 평가 영상: `results/vla_train/heldout-8601-video/video.mp4` (9회, 약 2분).

## 볼 캐스터 (2026-11-30)

URDF의 뒤 캐스터는 30 x 9 x 20 mm 상자지만, 실물은 볼 캐스터 2개다. 와플 차체 메시(`base.stl`)의 볼 단면을 재면 반지름 약 9.5 mm(지름 19 mm, 3/4인치)이고, (-0.177, ±0.064) m에서 바닥에 닿는다.
`robot_fix.py`의 `replace_casters`가 상자 충돌체(`box_3`, `box_4`)를 끄고 같은 자리에 마찰 0인 구 두 개(굴러가는 볼 흉내)를 넣는다. `fix_robot`이 질량 중심 보정과 함께 적용한다.

| `tilt_check.py` | 보정 없음 | 질량 중심 + 볼 캐스터 |
|---|---|---|
| 팔 자세 4가지 기울기 | 8.5°, 최대 10.5° | 0.0° |
| 전진 3초 (5 rad/s, 이론 49.5 cm) | 45.9 cm, 최대 8.7° 기울기 | 48.9 cm, 0.0° |
| 제자리 회전 3초 | 174.2° | 173.1° |

보정 후에도 접근 정책 v3는 처음 보는 위치 9/9 (`heldout-8601-v3-ball`).

**바퀴 떨림 (armature):** 차체가 수평으로 바퀴와 볼 캐스터 위에 서자, 정지 명령에도 바퀴가 수치적으로 떨리며(순간 0.2 rad/s) 10초에 5~15 mm 굴러갔다. 그전까지는 앞으로 숙은 차체 모서리가 브레이크 역할을 해서 가려져 있었다.
URDF 바퀴 관성(1.1e-5 kg·m²)이 너무 작아서 생긴 문제다. 구동 감쇠를 1 → 10000으로 올려도 거의 그대로였다. 실물 감속기 관성처럼 바퀴 관절 armature 0.01 kg·m²(`robot_fix.add_wheel_armature`)를 넣으면 10초 밀림 0.01 mm가 된다. 전진 3초는 49.3 cm(이론 49.5)이고, 옆으로 틀어짐은 0.1°다.

## 결과 v3: 차체 질량 중심 보정 (2026-11-30)

팔을 뻗으면 로봇이 앞으로 기우뚱하던 원인은 **URDF 차체(base_link) 질량 1.373 kg의 중심이 바퀴 축 바로 위 (0, 0, 0)**에 있었기 때문이다(ROBOTIS 공식 TurtleBot3 URDF와 같음).
팔 무게만으로 전체 질량 중심이 바퀴 축보다 앞에 와서, 평소에도 차체 앞 모서리로 8.5° 숙여 있고 팔을 뻗으면 10.5°까지 기울었다.
`src/recycle_simulation/isaac/robot_fix.py`의 `correct_base_com`이 장면을 불러온 뒤 차체 질량 중심을 판 중심 (-0.064, 0, 0.047)으로 옮긴다(합친 base_footprint 기준 (0.0006, 0.0008, 0.023) → (-0.054, 0.0008, 0.063)). waffle_mpx 원본 URDF는 바꾸지 않았다.

| 팔 자세 (`tilt_check.py`) | 보정 전 끝 / 최대 | 보정 후 |
|---|---|---|
| 관절 0 | 8.5° / 8.6° | -0.1° |
| 준비 자세 | -0.2° / 8.6° | -0.1° |
| 접근 끝 (캔) | 8.6° / 10.5° | -0.1° |
| 앞으로 최대 수평 | 8.6° / 9.5° | -0.1° |

차체가 수평이 되면서 카메라도 8.5° 덜 내려다보게 되어, 이 조건으로 다시 학습했다. 교사 시연 24/24, 처음 보는 위치 **9/9**(오차 0.1–1.4 cm). 모델 `approach-73-v3.npz`, 영상 `heldout-8601-v3/video.mp4`.

## 결과 v2: 받침대 0.27 m + 준비 자세 (2026-11-30)

로봇을 받침대에 더 붙여(받침대 중심 0.31 → 0.27 m) 물품이 팔 도달 범위 안쪽에 오게 했다. 시작 팔 자세는 손끝이 물품 뒤쪽 위(0.10, 0, 0.30)에 오는 준비 자세 `[0, -0.76, 0.073, 0.688]`로 바꿨다. 기존 시작 자세는 키 큰 페트병과 닿았다.
받침대 거리 비교(교사, seed 5, 9회): 0.31 m 8/9 → 0.27 m 9/9 → 0.24 m 9/9. 0.24 m에서는 옆쪽 물품의 depth 좌우 위치가 최대 3 cm 틀려서 0.27 m를 골랐다.

| | 시행 | 성공 |
|---|---|---|
| 교사 시연 (seed 73) | 24 | **24** |
| 학습한 접근 정책, 처음 보는 위치 (seed 8601) | 9 | **9** (오차 0.2–1.5 cm, 물품 이동 0) |

모델 `results/vla_train/approach-73-v2.npz`, 영상 `results/vla_train/heldout-8601-v2/video.mp4`. 아직 **접근(pre-grasp)까지만** 한다. 집기는 하지 않는다.

## 결과 v1 (2026-11-30, RTX 5060 Laptop, Isaac Sim 6.1)

| | 시행 | 성공 |
|---|---|---|
| 교사 시연 (seed 73) | 24 | 22 (오차 0.2–0.7 cm) |
| 기존 HF VLA (`tools/vla_check`, 같은 물품) | 3 | 0 |
| **학습한 접근 정책, 처음 보는 위치 (seed 8601)** | 9 | **7** (오차 0.5–1.9 cm) |
| 같은 위치에서 교사 | 9 | 7 |

실패 원인은 학습보다 배치 자체의 한계다.
- **도달 한계:** 로봇 중심에서 x ≥ 약 0.35 m인 낮은 물품(종이팩)은 팔꿈치 관절(joint3)이 하한에 걸려 손이 닿지 않는다. 교사도 실패한다.
- **가까운 페트병(x ≈ 0.25 m):** 키가 210 mm라 팔이 시작 자세에서 움직이자마자 병에 부딪혀 넘어뜨린다. 교사도 같다.
- 따라서 물품이 **x 0.27–0.34 m** 안에 오도록 차체를 맞춰 세운 뒤 팔 접근을 시작해야 한다. 지금 `waypoints.yaml`의 관측 위치(0.45 m)는 접근 위치로는 너무 멀다.

## 한계

- 카메라(D435)가 받침대 윗면보다 낮아서 윗면과 바닥이 거의 안 보인다. 그래서 위치 추정은 미션 명세의 받침대 높이(70 mm) 위의 점만 묶는다. 추정 중심은 보이는 앞면 기준이라 1–2 cm 로봇 쪽으로 치우치지만, 학습이 이 치우침을 흡수한다.
- 시연 22개, 평가 9개로 작은 시험이다. 물품 질량·마찰, 실제 카메라 영상과의 차이는 검증하지 않았다.
- 접근만 학습했다. 집기·놓기는 `arm_controller`(아직 미구현)가 맡는다.
