"""
물품 접근(pre-grasp) 교사: 역기구학으로 그리퍼를 물품 옆면 앞 잡을 높이에 수평으로 세운다.

역기구학 식은 waffle_mpx src/sim/color_teacher.py(Apache-2.0)의 OpenMANIPULATOR-X 치수를 따른다.
좌표는 모두 Isaac 월드 좌표 [m], 각도 [rad].
"""
import numpy as np

# 물품별 반지름(옆면까지), 바닥에서 잡을 높이 [m]
ITEM_GEOMETRY = {'can': (.0265, .067), 'pet': (.0325, .080), 'carton': (.0275, .050)}
STANDOFF = .030       # pre-grasp: 손끝 패드 중심을 옆면에서 이만큼 띄운다
PAD = .126            # IK의 손목~손끝 길이 (.138에서 측정 패드 중심 차이 12 mm를 뺀 값)
UPPER, FOREARM = np.hypot(.024, .128), .124
OPEN = .019           # 그리퍼 최대 열림


def shoulder_from_tip(tip, joints):
    """현재 손끝 위치와 관절값으로 어깨(관절2) 위치를 구한다 (color_teacher.py와 같은 식)."""
    yaw, shoulder_pitch, elbow_pitch, wrist_pitch, _ = joints
    forearm_pitch = shoulder_pitch + elbow_pitch
    tool_pitch = forearm_pitch + wrist_pitch
    reach = (.024 * np.cos(shoulder_pitch) + .128 * np.sin(shoulder_pitch)
             + .124 * np.cos(forearm_pitch) + .126 * np.cos(tool_pitch))
    height = (-.024 * np.sin(shoulder_pitch) + .128 * np.cos(shoulder_pitch)
              - .124 * np.sin(forearm_pitch) - .126 * np.sin(tool_pitch))
    return tip - [reach * np.cos(yaw), reach * np.sin(yaw), height]


def inverse_kinematics(shoulder, target, pitch):
    """패드 중심을 target에, 도구를 pitch(0 = 수평)로 두는 관절 4개."""
    offset = target[:2] - shoulder[:2]
    yaw = np.arctan2(offset[1], offset[0])
    radius = np.linalg.norm(offset) - PAD * np.cos(pitch)
    up = target[2] - shoulder[2] + PAD * np.sin(pitch)
    cosine = (radius**2 + up**2 - UPPER**2 - FOREARM**2) / (2 * UPPER * FOREARM)
    elbow = -np.arccos(np.clip(cosine, -1, 1))
    upper = np.arctan2(up, radius) - np.arctan2(FOREARM * np.sin(elbow),
                                                UPPER + FOREARM * np.cos(elbow))
    shoulder_pitch = np.arctan2(.128, .024) - upper
    elbow_pitch = -upper - elbow - shoulder_pitch
    return np.array([yaw, shoulder_pitch, elbow_pitch, pitch - shoulder_pitch - elbow_pitch])


def pregrasp_point(shoulder, item_base, item):
    """어깨에서 물품 축을 향하는 방향으로, 옆면 STANDOFF 앞·잡을 높이의 점."""
    radius, grasp_height = ITEM_GEOMETRY[item]
    direction = item_base[:2] - shoulder[:2]
    direction /= np.linalg.norm(direction)
    xy = item_base[:2] - direction * (radius + STANDOFF)
    return np.array([xy[0], xy[1], item_base[2] + grasp_height])


class Teacher:
    """시행마다 하나 만든다. 첫 호출 때 목표를 정하고, 손끝을 위쪽 경유점 → 목표로 옮긴다."""

    def __init__(self, item, item_base, decisions):
        self.item = item
        self.item_base = np.asarray(item_base)
        self.decisions = decisions
        self.start = None
        self.goal = None

    def __call__(self, step, tip, joints):
        shoulder = shoulder_from_tip(tip, joints)
        if self.start is None:
            self.start = np.array(tip, dtype=float)
            self.goal = pregrasp_point(shoulder, self.item_base, self.item)
        # 1단계(0~30%): 목표 4 cm 뒤·5 cm 위로, 2단계(30~70%): 목표로, 이후 정지
        toward_goal = self.goal[:2] - shoulder[:2]
        via = self.goal + np.r_[-.04 * toward_goal / np.linalg.norm(toward_goal), .05]
        phase = step / self.decisions
        if phase < .3:
            s = phase / .3
            target = (1 - s) * self.start + s * via
        else:
            s = min((phase - .3) / .4, 1.)
            target = (1 - s) * via + s * self.goal
        arm_joints = inverse_kinematics(shoulder, target, 0.)
        return np.r_[0., 0., arm_joints, OPEN]
