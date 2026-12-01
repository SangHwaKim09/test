"""VLM 라벨과 규칙으로 대상 하나를 고르거나 보류한다 (보류 판정은 코드가 한다)."""
import json
import math

LABELS = ('can', 'pet', 'carton')

# 보류 사유 코드 (task_manager가 이 값으로 다음 동작을 정한다)
ABSENT = 'absent'
NOT_GRASPABLE = 'not_graspable'


def parse_labels(raw):
    """VLM 원출력 {"objects": [{"id": 0, "label": "can"}, ...]}을 {id: label}로 바꾼다."""
    try:
        objects = json.loads(raw).get('objects', [])
        return {int(o['id']): str(o['label']) for o in objects}
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError):
        return {}


def graspable(candidate, max_width):
    """depth가 충분하고 그리퍼 폭 안에 들어가는 후보만 집을 수 있다."""
    width = min(candidate['size'][0], candidate['size'][1])
    return candidate['depth_ok'] and width <= max_width


def hold(reason):
    """보류 결과 dict."""
    return {'decision': 'hold', 'candidate_id': -1, 'label': '', 'reason': reason}


def decide(target, candidates, labels, max_width):
    """target에 맞는 후보 중 로봇에서 가장 가까운 집기 가능 후보를 고른다."""
    matches = []
    for c in candidates:
        label = labels.get(c['id'])
        if label in LABELS and target in ('all', label):
            matches.append(c)
    if not matches:
        return hold(ABSENT)

    ready = [c for c in matches if graspable(c, max_width)]
    if not ready:
        return hold(NOT_GRASPABLE)

    best = min(ready, key=lambda c: math.hypot(c['center'][0], c['center'][1]))
    return {'decision': 'select', 'candidate_id': best['id'],
            'label': labels[best['id']], 'reason': ''}
