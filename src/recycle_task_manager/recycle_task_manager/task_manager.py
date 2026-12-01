"""/task_spec을 받아 공정 전체를 순서대로 호출하는 상태 머신 노드."""
import math
import threading

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from recycle_interfaces.action import PickPlace
from recycle_interfaces.msg import ObjectCandidate, RunEvent, TaskSpec
from recycle_interfaces.srv import Segment, SelectTarget, VerifyPlacement
from recycle_task_manager.mission import DRY_RUN, Mission, SafetyStop
from std_msgs.msg import Bool

LABELS = ('can', 'pet', 'carton')  # 물품 종류 (bins.<종류> 파라미터 이름)


def wait(future, timeout):
    """future가 끝날 때까지 기다린다. 시간 초과면 None."""
    event = threading.Event()
    future.add_done_callback(lambda _: event.set())
    return future.result() if event.wait(timeout) else None


class TaskManager(Node):

    def __init__(self):
        super().__init__('task_manager')
        self.declare_parameter('environment', 'real')
        self.declare_parameter('use_nav', True)
        self.declare_parameter('max_reobserve', 2)
        self.declare_parameter('max_grasp_retry', 2)
        self.declare_parameter('service_timeout', 30.0)
        self.declare_parameter('nav_timeout', 120.0)
        self.declare_parameter('bins.can', 'bin_can')
        self.declare_parameter('bins.pet', 'bin_pet')
        self.declare_parameter('bins.carton', 'bin_paper')
        self.declare_parameter('spaces', ['space1', 'space2', 'space3'])
        bin_ids = [self.get_parameter(f'bins.{label}').value for label in LABELS]
        for name in self.get_parameter('spaces').value + bin_ids:
            self.declare_parameter(f'waypoints.{name}', [0.0, 0.0, 0.0])

        group = ReentrantCallbackGroup()
        self.events = self.create_publisher(RunEvent, 'run_event', 10)
        self.segment_client = self.create_client(
            Segment, 'segment', callback_group=group)
        self.select_client = self.create_client(
            SelectTarget, 'select_target', callback_group=group)
        self.verify_client = self.create_client(
            VerifyPlacement, 'verify_placement', callback_group=group)
        self.pick_place = ActionClient(
            self, PickPlace, 'pick_place', callback_group=group)
        self.nav = ActionClient(
            self, NavigateToPose, 'navigate_to_pose', callback_group=group)
        self.create_subscription(
            TaskSpec, 'task_spec', self.on_task, 10, callback_group=group)
        self.create_subscription(
            Bool, 'emergency_stop', self.on_stop, 10, callback_group=group)
        self.run_id = ''
        self.candidates = {}
        self.stop = False
        self.busy = threading.Lock()

    def on_stop(self, msg):
        self.stop = msg.data
        if msg.data:
            self.get_logger().error('비상 정지 요청')

    def on_task(self, spec):
        if not spec.valid:
            # 진행 중인 회차의 run_id를 건드리지 않도록 거부 기록은 따로 남긴다
            self.event('PARSE', 'fail', spec.reason, spec.raw_output, run_id=spec.run_id)
            self.event('FINAL', 'REJECTED', spec.reason, run_id=spec.run_id)
            return
        if not self.busy.acquire(blocking=False):
            self.get_logger().warning(f'[{spec.run_id}] 다른 회차 진행 중이라 무시')
            return
        threading.Thread(target=self.run, args=(spec,), daemon=True).start()

    def run(self, spec):
        try:
            self.run_id = spec.run_id
            self.stop = False
            self.event('PARSE', 'ok', f'target={spec.target} count={spec.count}', spec.raw_output)
            bins = {label: self.get_parameter(f'bins.{label}').value for label in LABELS}
            mission = Mission(self, bins, self.get_parameter('spaces').value,
                              self.get_parameter('max_reobserve').value,
                              self.get_parameter('max_grasp_retry').value)
            state = mission.run(spec.target, spec.count)
            self.get_logger().info(f'[{spec.run_id}] 종료: {state}')
        except Exception as error:  # 코드 오류가 나도 회차 결과는 남긴다
            self.get_logger().error(f'[{spec.run_id}] 예외: {error!r}')
            self.event('FINAL', 'FAIL', f'exception: {error!r}'[:200], run_id=spec.run_id)
            raise
        finally:
            self.busy.release()

    # ---- Mission이 부르는 단계 함수 ----

    def event(self, stage, status, detail='', raw='', retry=0, run_id=None):
        if self.stop and stage != 'FINAL' and run_id is None:
            raise SafetyStop()
        self.events.publish(RunEvent(
            run_id=run_id or self.run_id, environment=self.get_parameter('environment').value,
            stage=stage, status=status, detail=detail, raw_output=raw, retry=retry,
            stamp=self.get_clock().now().to_msg()))

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error(f'{client.srv_name} 서비스 없음')
            return None
        return wait(client.call_async(request), self.get_parameter('service_timeout').value)

    def act(self, client, goal, timeout):
        if not client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(f'{client._action_name} 액션 서버 없음')
            return None
        handle = wait(client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            return None
        response = wait(handle.get_result_async(), timeout)
        return None if response is None else response.result

    def navigate(self, name):
        if not self.get_parameter('use_nav').value:
            self.get_logger().warning(f'use_nav=false: {name} 이동 생략')
            return True
        x, y, yaw = self.get_parameter(f'waypoints.{name}').value
        goal = NavigateToPose.Goal(pose=PoseStamped())
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        orientation = goal.pose.pose.orientation
        orientation.z, orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        result = self.act(self.nav, goal, self.get_parameter('nav_timeout').value)
        return result is not None and result.error_code == 0

    def segment(self):
        response = self.call(self.segment_client, Segment.Request(run_id=self.run_id))
        if response is None or not response.success:
            return None
        self.candidates = {c.id: c for c in response.candidates}
        return [{'id': c.id} for c in response.candidates]

    def select(self, target, candidates):
        request = SelectTarget.Request(run_id=self.run_id, target=target,
                                       candidates=[self.candidates[c['id']] for c in candidates])
        response = self.call(self.select_client, request)
        if response is None:
            return {'decision': 'hold', 'reason': 'select_timeout'}
        return {'decision': response.decision, 'candidate_id': response.candidate_id,
                'label': response.label, 'reason': response.reason, 'raw': response.raw_output}

    def pick(self, candidate):
        target = self.candidates[candidate['id']]
        goal = PickPlace.Goal(run_id=self.run_id, mode='pick', target=target)
        result = self.act(self.pick_place, goal, 60.0)
        if result is not None and result.reject_reason.startswith(DRY_RUN):
            self.get_logger().info(f'[{self.run_id}] {result.reject_reason}')
            return DRY_RUN
        return result is not None and result.success

    def place(self, bin_id):
        goal = PickPlace.Goal(run_id=self.run_id, mode='place', target=ObjectCandidate(),
                              bin_id=bin_id)
        result = self.act(self.pick_place, goal, 60.0)
        return result is not None and result.success

    def verify(self, bin_id):
        request = VerifyPlacement.Request(run_id=self.run_id, bin_id=bin_id)
        response = self.call(self.verify_client, request)
        return 'unknown' if response is None else response.result


def main():
    try:
        with rclpy.init():
            executor = MultiThreadedExecutor()
            executor.add_node(TaskManager())
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
