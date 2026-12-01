from recycle_perception.selection import ABSENT, decide, NOT_GRASPABLE, parse_labels


def candidate(id_, x, y, width=0.05, depth_ok=True):
    return {'id': id_, 'center': (x, y), 'size': (width, width, 0.1), 'depth_ok': depth_ok}


def test_selects_nearest_match():
    candidates = [candidate(0, 0.4, 0.0), candidate(1, 0.2, 0.0), candidate(2, 0.15, 0.0)]
    labels = {0: 'can', 1: 'can', 2: 'pet'}
    result = decide('can', candidates, labels, 0.07)
    assert result['decision'] == 'select' and result['candidate_id'] == 1


def test_all_picks_any_known_label():
    candidates = [candidate(0, 0.3, 0.0), candidate(1, 0.2, 0.0)]
    result = decide('all', candidates, {0: 'carton', 1: 'unknown'}, 0.07)
    assert result['candidate_id'] == 0 and result['label'] == 'carton'


def test_hold_when_absent():
    result = decide('pet', [candidate(0, 0.3, 0.0)], {0: 'can'}, 0.07)
    assert result['decision'] == 'hold' and result['reason'] == ABSENT


def test_hold_when_too_wide_or_no_depth():
    candidates = [candidate(0, 0.3, 0.0, width=0.1), candidate(1, 0.2, 0.0, depth_ok=False)]
    result = decide('pet', candidates, {0: 'pet', 1: 'pet'}, 0.07)
    assert result['decision'] == 'hold' and result['reason'] == NOT_GRASPABLE


def test_parse_labels():
    assert parse_labels('{"objects": [{"id": 0, "label": "can"}]}') == {0: 'can'}
    assert parse_labels('garbage') == {}
    assert parse_labels('{"objects": [{"label": "can"}]}') == {}
