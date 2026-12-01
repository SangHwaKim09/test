"""VLA가 낸 목표점을 팔에 보내기 전에 검사한다 (범위 밖이면 명령을 보내지 않는다)."""
import math


def check_point(point, previous, target, limits):
    """base_link 기준 점 (x, y, z)이 허용 범위인지 본다. 반환: (통과 여부, 거부 사유)."""
    x, y, z = point
    workspace = limits['workspace']
    if not all(math.isfinite(v) for v in point):
        return False, '값이 숫자가 아님'
    if not workspace['x'][0] <= x <= workspace['x'][1]:
        return False, f'x {x:.3f} 범위 밖'
    if abs(y) > workspace['y_abs']:
        return False, f'y {y:.3f} 범위 밖'
    if not workspace['z'][0] <= z <= workspace['z'][1]:
        return False, f'z {z:.3f} 범위 밖'
    if previous is not None:
        step = math.dist(point, previous)
        if step > limits['max_step']:
            return False, f'1스텝 이동 {step:.3f} m 초과'
    if target is not None:
        distance = math.dist(point, target)
        if distance > limits['max_target_distance']:
            return False, f'목표에서 {distance:.3f} m 벗어남'
    return True, ''
