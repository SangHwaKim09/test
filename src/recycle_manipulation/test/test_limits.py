from recycle_manipulation.limits import check_point

LIMITS = {'workspace': {'x': [0.15, 0.30], 'y_abs': 0.12, 'z': [0.02, 0.15]},
          'max_step': 0.02, 'max_target_distance': 0.05}


def test_inside_passes():
    assert check_point((0.2, 0.0, 0.05), None, None, LIMITS) == (True, '')


def test_outside_workspace_rejected():
    assert not check_point((0.35, 0.0, 0.05), None, None, LIMITS)[0]
    assert not check_point((0.2, 0.2, 0.05), None, None, LIMITS)[0]
    assert not check_point((0.2, 0.0, 0.01), None, None, LIMITS)[0]


def test_step_too_large_rejected():
    ok, reason = check_point((0.2, 0.0, 0.05), (0.2, 0.05, 0.05), None, LIMITS)
    assert not ok and '스텝' in reason


def test_far_from_target_rejected():
    ok, reason = check_point((0.2, 0.0, 0.05), None, (0.28, 0.0, 0.05), LIMITS)
    assert not ok and '목표' in reason


def test_nan_rejected():
    assert not check_point((float('nan'), 0.0, 0.05), None, None, LIMITS)[0]
