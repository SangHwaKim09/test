from recycle_task_manager.mission import (ALL, DONE, DRY_RUN, FAIL, HOLD, Mission, SAFETY_STOP,
                                          SafetyStop)

BINS = {'can': 'bin_can', 'pet': 'bin_pet', 'carton': 'bin_paper'}
SPACES = ['space1', 'space2', 'space3']


class FakeSteps:
    """공간별 물품 목록을 들고 있는 가짜 로봇. pick_fail만큼 집기를 실패한다."""

    def __init__(self, spaces, pick_fail=0, stop_at=None, dry_run=False):
        self.dry_run = dry_run
        self.spaces = {name: list(items) for name, items in spaces.items()}
        self.pick_fail = pick_fail
        self.stop_at = stop_at
        self.here = None
        self.picked = None
        self.visits = []
        self.log = []

    def event(self, stage, status, detail='', raw='', retry=0):
        if stage == self.stop_at:
            raise SafetyStop()
        self.log.append((stage, status))

    def navigate(self, name):
        if name in self.spaces:
            self.here = name
            self.visits.append(name)
        return True

    def segment(self):
        return [{'id': i} for i in range(len(self.spaces[self.here]))]

    def select(self, target, candidates):
        items = self.spaces[self.here]
        for c in candidates:
            if target in ('all', items[c['id']]):
                return {'decision': 'select', 'candidate_id': c['id'],
                        'label': items[c['id']], 'reason': ''}
        return {'decision': 'hold', 'candidate_id': -1, 'label': '', 'reason': 'absent'}

    def pick(self, candidate):
        if self.dry_run:
            return DRY_RUN
        if self.pick_fail:
            self.pick_fail -= 1
            return False
        self.picked = candidate['id']
        return True

    def place(self, bin_id):
        self.spaces[self.here].pop(self.picked)
        return True

    def verify(self, bin_id):
        return 'success'


def test_finds_target_in_later_space():
    steps = FakeSteps({'space1': ['carton'], 'space2': ['pet'], 'space3': ['can']})
    assert Mission(steps, BINS, SPACES).run('can', 1) == DONE
    assert steps.spaces['space3'] == []
    assert steps.visits == SPACES


def test_all_visits_each_space_and_finishes():
    steps = FakeSteps({'space1': ['can'], 'space2': ['carton'], 'space3': ['can']})
    assert Mission(steps, BINS, SPACES).run('can', ALL) == DONE
    assert steps.spaces == {'space1': [], 'space2': ['carton'], 'space3': []}
    # 대상이 없다고 확인한 공간(space2)은 다시 들르지 않는다
    assert steps.visits.count('space2') == 1


def test_absent_everywhere_holds():
    steps = FakeSteps({'space1': ['can'], 'space2': [], 'space3': ['carton']})
    assert Mission(steps, BINS, SPACES).run('pet', 1) == HOLD
    # 공간마다 재관측 2회 포함 3번씩 선택을 시도한다
    assert steps.log.count(('SELECT', 'hold')) == 9


def test_grasp_retry_then_success():
    steps = FakeSteps({'space1': ['can'], 'space2': [], 'space3': []}, pick_fail=2)
    assert Mission(steps, BINS, SPACES).run('can', 1) == DONE


def test_grasp_fail_after_retries():
    steps = FakeSteps({'space1': ['can'], 'space2': [], 'space3': []}, pick_fail=3)
    assert Mission(steps, BINS, SPACES).run('can', 1) == FAIL


def test_safety_stop():
    steps = FakeSteps({'space1': ['can'], 'space2': [], 'space3': []}, stop_at='PICK')
    assert Mission(steps, BINS, SPACES).run('can', 1) == SAFETY_STOP
    assert steps.log[-1] == ('FINAL', SAFETY_STOP)


def test_dry_run_holds_without_retry():
    steps = FakeSteps({'space1': ['pet'], 'space2': [], 'space3': []}, dry_run=True)
    assert Mission(steps, BINS, SPACES).run('pet', 1) == HOLD
    assert steps.log.count(('PICK', 'skip')) == 1
    assert ('PICK', 'fail') not in steps.log
