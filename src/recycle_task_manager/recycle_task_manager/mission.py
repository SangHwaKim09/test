"""한 회차의 공정 순서와 재시도 규칙 (ROS와 분리해 시험할 수 있게 둔다)."""
ALL = -1

# 회차 최종 상태
DONE = 'DONE'
HOLD = 'HOLD'
FAIL = 'FAIL'
UNVERIFIED = 'UNVERIFIED'
SAFETY_STOP = 'SAFETY_STOP'

ABSENT = 'absent'  # vlm_selector의 보류 사유 코드와 같은 값
DRY_RUN = 'dry_run'  # 집기 노드가 계획만 세우고 움직이지 않았다 (실패가 아니므로 재시도하지 않는다)


class SafetyStop(Exception):
    """비상 정지 요청이 들어오면 어느 단계에서든 회차를 끝낸다."""


class Mission:
    """
    steps가 실제 동작을 맡는다. 물품은 여러 공간(받침대)에 나뉘어 있어 spaces 순서대로 찾아간다.

    steps가 제공할 함수:
      navigate(name) -> bool, segment() -> list | None, select(target, candidates) -> dict,
      pick(candidate) -> bool | 'dry_run', place(bin_id) -> bool,
      verify(bin_id) -> 'success'|'fail'|'unknown',
      event(stage, status, detail='', raw='', retry=0)
    """

    def __init__(self, steps, bins, spaces, max_reobserve=2, max_grasp_retry=2):
        self.steps = steps
        self.bins = bins
        self.spaces = spaces
        self.cleared = set()  # 이번 회차에서 대상이 없다고 확인한 공간
        self.max_reobserve = max_reobserve
        self.max_grasp_retry = max_grasp_retry

    def run(self, target, count):
        """count개(ALL이면 대상이 없을 때까지) 처리하고 최종 상태를 돌려준다."""
        done = 0
        try:
            while count == ALL or done < count:
                result, reason = self.sort_one(target)
                if result == HOLD and reason == ABSENT and count == ALL:
                    break
                if result != DONE:
                    return self.finish(result, f'{done}개 처리 후 {reason}')
                done += 1
        except SafetyStop:
            return self.finish(SAFETY_STOP, f'{done}개 처리 후 비상 정지')
        return self.finish(DONE, f'{done}개 처리')

    def finish(self, state, detail):
        self.steps.event('FINAL', state, detail)
        return state

    def observe(self, target):
        """분할 → 선택을 재관측 횟수 안에서 반복한다. 반환: (후보, 라벨) 또는 (None, 보류 사유)."""
        reason = ''
        for retry in range(self.max_reobserve + 1):
            candidates = self.step('SEGMENT', self.steps.segment, retry=retry)
            if candidates is None:
                reason = 'segment_failed'
                continue
            choice = self.steps.select(target, candidates)
            if choice['decision'] == 'select':
                self.steps.event('SELECT', 'ok', choice['label'], choice.get('raw', ''), retry)
                chosen = next(c for c in candidates if c['id'] == choice['candidate_id'])
                return chosen, choice['label']
            reason = choice['reason']
            self.steps.event('SELECT', 'hold', reason, choice.get('raw', ''), retry)
        return None, reason

    def pick_here(self, target):
        """지금 공간에서 대상을 찾아 집는다. 반환: ('picked', 라벨) 또는 (상태, 사유)."""
        for retry in range(self.max_grasp_retry + 1):
            candidate, label = self.observe(target)
            if candidate is None:
                return HOLD, label  # 후보가 없으면 label 자리에 보류 사유가 온다
            result = self.step('PICK', self.steps.pick, candidate, retry=retry)
            if result == DRY_RUN:
                return HOLD, DRY_RUN
            if result:
                return 'picked', label
        return FAIL, 'grasp_failed'

    def pick_from_spaces(self, target):
        """공간을 차례로 찾아가 대상을 집는다. 반환: ('picked', 라벨) 또는 (상태, 사유)."""
        for space in self.spaces:
            if space in self.cleared:
                continue
            if not self.step('NAV_TO_SPACE', self.steps.navigate, space):
                return FAIL, 'nav_failed'
            result, label = self.pick_here(target)
            if result == 'picked' or label != ABSENT:
                return result, label
            self.cleared.add(space)  # 이 공간에는 대상이 없다 → 다음 공간
        return HOLD, ABSENT  # 모든 공간에 대상이 없다

    def sort_one(self, target):
        """물품 하나를 집어 수거함에 넣는다. 반환: (상태, 사유)."""
        result, label = self.pick_from_spaces(target)
        if result != 'picked':
            return result, label

        bin_id = self.bins[label]
        if not self.step('NAV_TO_BIN', self.steps.navigate, bin_id):
            return FAIL, 'nav_failed'
        if not self.step('PLACE', self.steps.place, bin_id):
            return FAIL, 'place_failed'
        result = self.step('VERIFY', self.steps.verify, bin_id)
        if result == 'success':
            return DONE, ''
        if result == 'fail':
            return FAIL, 'wrong_bin'
        return UNVERIFIED, 'unverified'

    def step(self, stage, action, *args, retry=0):
        """단계 진입·결과를 기록하며 action을 실행한다."""
        self.steps.event(stage, 'enter', ' '.join(map(str, args))[:200], retry=retry)
        result = action(*args)
        status = ('skip' if result == DRY_RUN
                  else 'fail' if result in (False, None, 'fail') else 'ok')
        self.steps.event(stage, status, str(result)[:200], retry=retry)
        return result
