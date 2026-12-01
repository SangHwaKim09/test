"""자연어 명령을 작업 JSON으로 바꾸는 프롬프트와 검증 규칙."""
import json

TARGETS = ('can', 'pet', 'carton', 'all')
ALL = -1

PROMPT = """너는 분리수거 로봇의 명령 해석기다. 아래 명령을 JSON 하나로만 바꿔라.
형식: {{"action": "pick_and_sort", "target": "can|pet|carton|all",
       "count": 정수 또는 "all", "valid": true|false, "reason": "..."}}
- can = 캔, pet = 플라스틱(페트병, 플라스틱 컵·용기), carton = 종이팩
- 물품 종류를 말하지 않으면 target은 "all"
- "전부", "다", "모두"면 count는 "all", 개수를 말하지 않으면 1
- 분리수거와 관계없거나 대상이 모호하면("저거", "컵") valid는 false, reason에 이유
명령: {text}"""


def build_prompt(text):
    """명령 문장을 넣은 프롬프트를 만든다."""
    return PROMPT.format(text=text)


def parse_task(raw):
    """LLM 원출력을 검증해 작업 dict로 만든다. 규칙에 어긋나면 valid=False."""
    def reject(reason):
        return {'action': '', 'target': '', 'count': 0, 'valid': False, 'reason': reason}

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return reject('JSON 파싱 실패')
    if not isinstance(data, dict):
        return reject('JSON 객체가 아님')
    if data.get('valid') is not True:
        return reject(str(data.get('reason') or '모델이 명령을 거부함'))
    if data.get('action') != 'pick_and_sort':
        return reject(f"지원하지 않는 action: {data.get('action')}")
    if data.get('target') not in TARGETS:
        return reject(f"목록 밖 target: {data.get('target')}")

    count = data.get('count', 1)
    if isinstance(count, str) and count.isdigit():
        count = int(count)
    if count == 'all':
        count = ALL
    elif not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return reject(f'잘못된 count: {count}')
    if data['target'] == 'all':
        count = ALL
    return {'action': 'pick_and_sort', 'target': data['target'], 'count': count,
            'valid': True, 'reason': ''}
