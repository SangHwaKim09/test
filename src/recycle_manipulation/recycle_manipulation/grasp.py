"""
옆에서 잡기 계획: 역기구학과 경유점 계산 (ROS와 분리해 시험한다).

좌표는 base_link 기준 [m], 각도 [rad]. shoulder는 관절2 축 위치(TF의 link3 원점)다.
역기구학 식과 치수는 tools/vla_train/teacher.py(waffle_mpx color_teacher.py)와 같다.
실물에서 이 식의 손끝 = TF end_effector_link 임을 확인했다 (2026-12-01, 오차 1 mm 이내).
"""
import math

import numpy as np

PAD = .126                                 # 손목(관절4)~손끝(그리퍼 패드 중심)
UPPER, FOREARM = math.hypot(.024, .128), .124
SHOULDER_OFFSET = math.atan2(.128, .024)   # 위팔이 꺾여 있는 각도

# URDF 관절 한계 (joint1~4) 안쪽으로 3° 여유
MARGIN = math.radians(3)
LIMITS = [(-math.pi * .9, math.pi * .9), (-math.pi * .57, math.pi * .5),
          (-math.pi * .3, math.pi * .44), (-math.pi * .57, math.pi * .65)]


def forward(shoulder, joints):
    """관절 4개 → 손끝 위치."""
    yaw, shoulder_pitch, elbow_pitch, wrist_pitch = joints
    forearm_pitch = shoulder_pitch + elbow_pitch
    tool_pitch = forearm_pitch + wrist_pitch
    reach = (.024 * math.cos(shoulder_pitch) + .128 * math.sin(shoulder_pitch)
             + FOREARM * math.cos(forearm_pitch) + PAD * math.cos(tool_pitch))
    height = (-.024 * math.sin(shoulder_pitch) + .128 * math.cos(shoulder_pitch)
              - FOREARM * math.sin(forearm_pitch) - PAD * math.sin(tool_pitch))
    return np.asarray(shoulder) + [reach * math.cos(yaw), reach * math.sin(yaw), height]


def inverse(shoulder, target, pitch=0.0):
    """손끝을 target에, 도구를 pitch(0 = 수평)로 두는 관절 4개. 닿지 않거나 한계 밖이면 None."""
    offset = np.asarray(target[:2]) - shoulder[:2]
    yaw = math.atan2(offset[1], offset[0])
    radius = np.linalg.norm(offset) - PAD * math.cos(pitch)
    up = target[2] - shoulder[2] + PAD * math.sin(pitch)
    cosine = (radius**2 + up**2 - UPPER**2 - FOREARM**2) / (2 * UPPER * FOREARM)
    if abs(cosine) > 1:
        return None
    elbow = -math.acos(cosine)
    upper = math.atan2(up, radius) - math.atan2(FOREARM * math.sin(elbow),
                                                UPPER + FOREARM * math.cos(elbow))
    shoulder_pitch = SHOULDER_OFFSET - upper
    elbow_pitch = -upper - elbow - shoulder_pitch
    joints = [yaw, shoulder_pitch, elbow_pitch, pitch - shoulder_pitch - elbow_pitch]
    for value, (low, high) in zip(joints, LIMITS):
        if not low + MARGIN <= value <= high - MARGIN:
            return None
    return joints


# 차체·카메라 금지 구역 (base_link 기준 상자). 2026-12-01 실물에서 팔이 D435와 마운트를 눌렀다.
# 카메라 몸체·마운트(URDF D435_A1_PLA.stl + d435 xacro): x 0.005~0.125, |y| 0.071, 윗면 z 0.097
# 차체 윗판·라이다는 팔 뒤쪽이라 x 하한을 넉넉히 둔다
KEEP_OUT = {'x': (-0.25, 0.125), 'y_abs': 0.16, 'z_top': 0.097}
LINK_MARGIN = 0.025   # 링크·그리퍼 몸체 반두께 + 여유
FLOOR_Z = 0.0         # base_link 기준 바닥은 약 -0.01. 손끝이 이보다 내려가면 안 된다


def link_points(shoulder, joints, samples=8):
    """위팔·아래팔·손목~손끝 선분 위의 점들 (base_link 기준)."""
    yaw, shoulder_pitch, elbow_pitch, wrist_pitch = joints
    forearm_pitch = shoulder_pitch + elbow_pitch
    tool_pitch = forearm_pitch + wrist_pitch
    corner = (.128 * math.sin(shoulder_pitch), .128 * math.cos(shoulder_pitch))
    elbow = (corner[0] + .024 * math.cos(shoulder_pitch),
             corner[1] - .024 * math.sin(shoulder_pitch))
    wrist = (elbow[0] + FOREARM * math.cos(forearm_pitch),
             elbow[1] - FOREARM * math.sin(forearm_pitch))
    tip = (wrist[0] + PAD * math.cos(tool_pitch), wrist[1] - PAD * math.sin(tool_pitch))
    points = []
    for start, end in [((0, 0), corner), (corner, elbow), (elbow, wrist), (wrist, tip)]:
        for t in np.linspace(0, 1, samples):
            reach = start[0] + (end[0] - start[0]) * t
            height = start[1] + (end[1] - start[1]) * t
            points.append(np.asarray(shoulder) + [reach * math.cos(yaw), reach * math.sin(yaw),
                                                  height])
    return np.array(points)


def collides(shoulder, joints):
    """팔 링크가 차체·카메라 금지 구역에 들어가거나 손끝이 바닥 아래로 가면 True."""
    points = link_points(shoulder, joints)
    box = KEEP_OUT
    inside = ((points[:, 0] > box['x'][0]) & (points[:, 0] < box['x'][1] + LINK_MARGIN)
              & (np.abs(points[:, 1]) < box['y_abs'])
              & (points[:, 2] < box['z_top'] + LINK_MARGIN))
    return bool(np.any(inside) or points[-1, 2] < FLOOR_Z)


def path_collides(shoulder, start, end, samples=12):
    """관절 공간 직선 보간(컨트롤러가 실제로 지나는 길) 중 한 곳이라도 부딪히면 True."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    return any(collides(shoulder, start + (end - start) * t)
               for t in np.linspace(0, 1, samples))


def object_axis(center, size, radius_range=(.02, .04)):
    """
    분할 결과(보이는 앞면의 상자)로 물체 중심축 위치와 반지름을 추정한다.

    카메라는 앞면만 보므로 축은 앞면(가장 가까운 x)에서 반지름만큼 뒤에 있다.
    반환: (축 x, 축 y, 바닥 z, 반지름, 높이)
    """
    radius = min(max(size[1] / 2, radius_range[0]), radius_range[1])
    front = center[0] - size[0] / 2
    return front + radius, center[1], center[2] - size[2] / 2, radius, size[2]


def grasp_height(bottom, height, ratio=.35, low=.03, high=.08):
    """바닥에서 잡을 높이: 물체 높이의 ratio (컵은 아래쪽이 좁다)."""
    return bottom + min(max(height * ratio, low), high)


def line(start, end, steps):
    """직선 start → end 위의 점 steps개 (start 제외, end 포함)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    return [start + (end - start) * (i / steps) for i in range(1, steps + 1)]


PITCHES = [math.radians(d) for d in range(0, 65, 5)]


def plan(shoulder, axis_xy, z, radius, standoff=.03, lift=.06, steps=5, start=None):
    """
    경유점(접근점 바로 위) → 접근점(옆면 standoff 앞) → 잡기점(축) → 들기 관절값을 만든다.

    모든 점과 점 사이 관절 보간이 닿고, 차체·카메라에 부딪히지 않는 가장 작은
    아래 기울기(PITCHES)를 고른다. start(준비 자세)를 주면 start → 경유점 경로도 검사한다.
    반환: {'approach', 'grasp', 'lift': [관절...], 'pitch'} 또는 실패 사유 문자열.
    """
    reason = ''
    for pitch in PITCHES:
        result = plan_with_pitch(shoulder, axis_xy, z, radius, standoff, lift, steps, pitch,
                                 start)
        if isinstance(result, dict):
            result['pitch'] = pitch
            return result
        reason = result
    return f'{reason} (기울기 0~60° 모두 불가)'


def plan_with_pitch(shoulder, axis_xy, z, radius, standoff, lift, steps, pitch, start):
    """plan()의 기울기 하나짜리. 반환: 관절 dict 또는 실패 사유."""
    shoulder = np.asarray(shoulder, float)
    axis = np.array([axis_xy[0], axis_xy[1], z])
    direction = axis[:2] - shoulder[:2]
    direction /= np.linalg.norm(direction)
    pregrasp = np.r_[axis[:2] - direction * (radius + standoff), z]
    via = pregrasp + [0, 0, .06]
    lifted = axis + [0, 0, lift]

    stages = {'approach': [via, pregrasp], 'grasp': line(pregrasp, axis, steps),
              'lift': line(axis, lifted, steps)}
    result = {}
    previous = start
    for name, points in stages.items():
        result[name] = []
        for point in points:
            joints = inverse(shoulder, point, pitch)
            where = f'{name} 점 {np.round(point, 3).tolist()}'
            if joints is None:
                return f'{where}에 닿지 않음'
            if collides(shoulder, joints):
                return f'{where}에서 차체·카메라와 충돌'
            if previous is not None and path_collides(shoulder, previous, joints):
                return f'{where}로 가는 길에 차체·카메라와 충돌'
            result[name].append(joints)
            previous = joints
    return result


def best_reach(shoulder, axis_y, z, radius, standoff=.03, lift=.06, start=None,
               candidates=np.arange(.18, .34, .01)):
    """
    잡을 수 있는(닿고 부딪히지 않는) 물체 축 거리 범위의 가운데 x를 고른다.

    차체를 움직이기 전에 불러서, 잡을 수 없는 물체면 아예 움직이지 않게 한다.
    반환: x [m] 또는 None.
    """
    feasible = [x for x in candidates
                if isinstance(plan(shoulder, (x, axis_y), z, radius, standoff, lift,
                                   start=start), dict)]
    return None if not feasible else float(feasible[len(feasible) // 2])
