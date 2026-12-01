import math

import numpy as np
from recycle_manipulation import grasp

SHOULDER = np.array([-0.08, 0.0, 0.1675])  # 실물 TF link3 원점 (2026-12-01)


def test_inverse_then_forward_returns_target():
    for target in ([0.20, 0.0, 0.10], [0.22, 0.05, 0.12], [0.18, -0.04, 0.08]):
        joints = grasp.inverse(SHOULDER, target, math.radians(20))
        assert joints is not None
        assert np.allclose(grasp.forward(SHOULDER, joints), target, atol=1e-6)


def test_out_of_reach_is_none():
    assert grasp.inverse(SHOULDER, [0.60, 0.0, 0.05]) is None


def test_object_axis_is_behind_front_face():
    x, y, bottom, radius, height = grasp.object_axis((0.40, 0.01, 0.10), (0.05, 0.07, 0.18))
    assert math.isclose(radius, 0.035)
    assert math.isclose(x, 0.40 - 0.025 + 0.035)
    assert math.isclose(bottom, 0.01) and math.isclose(height, 0.18)


READY = [0.0, -0.76, 0.073, 0.688]
REST = [0.067, -1.743, 1.344, 0.684]  # 실물 접힌 자세 (2026-12-01 /joint_states)


def test_plan_ends_at_axis_and_lifts():
    motion = grasp.plan(SHOULDER, (0.26, 0.0), 0.12, 0.033, standoff=0.03, lift=0.06,
                        start=READY)
    assert isinstance(motion, dict)
    assert np.allclose(grasp.forward(SHOULDER, motion['grasp'][-1]), [0.26, 0.0, 0.12],
                       atol=1e-6)
    assert np.allclose(grasp.forward(SHOULDER, motion['lift'][-1]), [0.26, 0.0, 0.18],
                       atol=1e-6)
    pregrasp = grasp.forward(SHOULDER, motion['approach'][-1])
    assert math.isclose(0.26 - pregrasp[0], 0.033 + 0.03, abs_tol=1e-6)


def test_plan_too_far_gives_reason():
    assert isinstance(grasp.plan(SHOULDER, (0.40, 0.0), 0.12, 0.033), str)


def test_crash_plan_of_20261201_is_rejected():
    """실물에서 D435 마운트를 누른 계획(축 0.22 m, 잡을 높이 0.058 m)은 충돌로 거부돼야 한다."""
    reason = grasp.plan(SHOULDER, (0.22, 0.0), 0.058, 0.04, start=READY)
    assert isinstance(reason, str) and '충돌' in reason


def test_floor_level_grasp_has_no_reach():
    assert grasp.best_reach(SHOULDER, 0.0, 0.06, 0.033, start=READY) is None


def test_stand_height_grasp_has_reach():
    reach = grasp.best_reach(SHOULDER, 0.0, 0.12, 0.033, start=READY)
    assert reach is not None and 0.22 <= reach <= 0.30


def test_rest_and_ready_poses_are_clear():
    assert not grasp.collides(SHOULDER, REST)
    assert not grasp.collides(SHOULDER, READY)
    assert not grasp.path_collides(SHOULDER, REST, READY)


def test_arm_over_camera_collides():
    # 손끝을 카메라 바로 위(x 0.11, z 0.10)에 두는 자세는 충돌
    joints = grasp.inverse(SHOULDER, [0.11, 0.0, 0.10], math.radians(30))
    assert joints is not None and grasp.collides(SHOULDER, joints)
