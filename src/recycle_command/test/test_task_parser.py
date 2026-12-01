from recycle_command.task_parser import ALL, parse_task


def test_valid_single():
    task = parse_task('{"action": "pick_and_sort", "target": "can", "count": 1, "valid": true}')
    assert task['valid'] and task['target'] == 'can' and task['count'] == 1


def test_all_count():
    task = parse_task(
        '{"action": "pick_and_sort", "target": "carton", "count": "all", "valid": true}')
    assert task['valid'] and task['count'] == ALL


def test_target_all_forces_all_count():
    task = parse_task('{"action": "pick_and_sort", "target": "all", "count": 1, "valid": true}')
    assert task['count'] == ALL


def test_rejects_unknown_target():
    task = parse_task('{"action": "pick_and_sort", "target": "cup", "count": 1, "valid": true}')
    assert not task['valid'] and 'cup' in task['reason']


def test_rejects_model_invalid():
    task = parse_task('{"valid": false, "reason": "대상이 모호함"}')
    assert not task['valid'] and task['reason'] == '대상이 모호함'


def test_rejects_broken_json():
    assert not parse_task('not json')['valid']
    assert not parse_task('')['valid']


def test_rejects_bad_count():
    for count in ('0', '-2', 'true', '"two"'):
        raw = f'{{"action": "pick_and_sort", "target": "pet", "count": {count}, "valid": true}}'
        assert not parse_task(raw)['valid'], count


def test_numeric_string_count():
    task = parse_task('{"action": "pick_and_sort", "target": "can", "count": "2", "valid": true}')
    assert task['valid'] and task['count'] == 2
