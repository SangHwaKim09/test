"""
pick_place 액션 서버: 차체를 물체 앞으로 옮기고, 역기구학으로 옆에서 잡아 들어 올린다.

pick 순서
  1. 차체를 물체 쪽으로 돌린 뒤 observe_x(약 40 cm)까지 전진하고 /segment로 다시 본다
  2. 물체 축이 잡을 거리(grasp.best_reach, 약 23~28 cm)에 오도록 오도메트리만 보고 전진한다
     (이 거리에서는 카메라가 너무 가까워 depth가 나오지 않는다)
  3. 그리퍼 열기 → 준비 자세 → 경유점(접근점 위) → 접근점 → 축까지 직선 → 닫기 → 들기
안전: 모든 팔 자세와 그 사이 경로를 차체·카메라 금지 구역과 검사하고(grasp.collides),
잡을 수 없는 물체면 차체를 움직이기 전에 실패로 끝낸다. dry_run이면 계획만 로그로 남긴다.
place는 아직 미구현이다. approach 파라미터는 나중에 VLA 접근으로 바꿀 자리다 (지금은 ik만).
"""
import math
import threading
import time

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.action import ActionClient, ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from recycle_interfaces.action import PickPlace
from recycle_interfaces.srv import Segment
from recycle_manipulation import grasp
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']
GRIPPER_JOINT = 'gripper_left_joint'


def wait(future, timeout):
    """future가 끝날 때까지 기다린다. 시간 초과면 None."""
    event = threading.Event()
    future.add_done_callback(lambda _: event.set())
    return future.result() if event.wait(timeout) else None


def yaw_of(odom):
    """Odometry 자세의 yaw [rad]."""
    q = odom.pose.pose.orientation
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class PickFailed(Exception):
    """집기 중단. 메시지가 reject_reason이 된다."""


class ArmController(Node):

    def __init__(self):
        super().__init__('arm_controller_bridge')
        self.declare_parameter('approach', 'ik')        # ik | vla (vla는 미구현)
        self.declare_parameter('observe_x', 0.40)       # 다시 볼 때 물체 축까지 거리 [m]
        self.declare_parameter('max_drive', 0.8)        # 한 번에 움직일 최대 거리 [m]
        self.declare_parameter('drive_speed', 0.05)     # [m/s]
        self.declare_parameter('turn_speed', 0.3)       # [rad/s]
        self.declare_parameter('turn_threshold', 0.05)  # 이보다 작은 방향 오차는 팔 yaw로 맞춘다
        self.declare_parameter('standoff', 0.03)
        self.declare_parameter('lift', 0.06)
        self.declare_parameter('ready', [0.0, -0.76, 0.073, 0.688])
        self.declare_parameter('gripper_open', 0.019)
        self.declare_parameter('gripper_close', -0.010)
        self.declare_parameter('gripper_empty', -0.005)  # 닫은 뒤 이보다 작으면 빈손
        self.declare_parameter('move_time', 2.0)         # 큰 동작 한 번 [s]
        # 차체 앞면(waffle 충돌 상자 x 0.069)·카메라 앞면(x 0.13)에서 장애물까지 남길 최소 거리 [m]
        self.declare_parameter('body_front', 0.07)
        self.declare_parameter('camera_front', 0.13)
        self.declare_parameter('clearance_margin', 0.05)
        self.declare_parameter('inspect_pause', 0.0)     # >0이면 그리퍼를 연 채 잡기 점에서 이만큼 멈춘다 [s]
        self.declare_parameter('dry_run', True)          # true면 계획만 로그로 남기고 움직이지 않는다

        group = ReentrantCallbackGroup()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.odom = None
        self.joints = {}
        self.driven = 0.0       # 이번 집기에서 전진한 거리 (실패 시 이만큼 되돌아간다)
        self.arm_clear = True   # 팔이 준비·접힌 자세라 차체를 움직여도 되는지
        self.stop = False
        self.cmd_vel = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10, callback_group=group)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10,
                                 callback_group=group)
        self.create_subscription(Bool, 'emergency_stop', self.on_stop, 10, callback_group=group)
        self.arm = ActionClient(self, FollowJointTrajectory,
                                '/arm_controller/follow_joint_trajectory', callback_group=group)
        self.gripper = ActionClient(self, FollowJointTrajectory,
                                    '/gripper_controller/follow_joint_trajectory',
                                    callback_group=group)
        self.segment_client = self.create_client(Segment, 'segment', callback_group=group)
        ActionServer(self, PickPlace, 'pick_place', self.execute, callback_group=group)

    def param(self, name):
        return self.get_parameter(name).value

    def on_odom(self, msg):
        self.odom = msg

    def on_joints(self, msg):
        self.joints.update(zip(msg.name, msg.position))

    def on_stop(self, msg):
        self.stop = msg.data

    # ---- 액션 ----

    def execute(self, goal):
        request = goal.request
        self.feedback = lambda stage: goal.publish_feedback(PickPlace.Feedback(stage=stage))
        self.run_id = request.run_id
        if request.mode != 'pick' or self.param('approach') != 'ik':
            goal.succeed()
            reason = f"{request.mode}/{self.param('approach')} 미구현"
            self.get_logger().warning(f'[{request.run_id}] {reason}')
            return PickPlace.Result(success=False, reject_reason=reason)
        try:
            self.pick(request.target)
            goal.succeed()
            self.log('집기 성공')
            return PickPlace.Result(success=True)
        except PickFailed as error:
            self.drive_stop()
            self.get_logger().error(f'[{request.run_id}] 집기 실패: {error}')
            self.back_out()
            goal.succeed()
            return PickPlace.Result(success=False, reject_reason=str(error))

    def back_out(self):
        """
        실패하면 전진했던 길을 그대로 후진해 관측 거리로 돌아간다 (재시도 때 다시 볼 수 있게).

        2026-12-01: 빈손 뒤 컵 10 cm 앞에 머물러 depth가 안 나와 재관측이 모두 보류로 끝났다.
        온 길이라 비어 있다. 팔이 물체 근처에 있으면(arm_clear 아님) 움직이지 않는다.
        """
        if self.driven < 0.01 or self.stop:
            return
        if not self.arm_clear:
            self.get_logger().error(f'[{self.run_id}] 팔이 준비 자세가 아니라 후진하지 않음')
            return
        try:
            self.drive(-self.driven)
        except PickFailed as error:
            self.drive_stop()
            self.get_logger().error(f'[{self.run_id}] 후진 실패: {error}')

    def log(self, text):
        self.get_logger().info(f'[{self.run_id}] {text}')
        self.feedback(text)

    def reach_for(self, shoulder, axis_y, bottom, radius, height):
        """잡을 높이와 잡을 거리. 차체·카메라에 부딪히지 않고 잡을 수 없으면 PickFailed."""
        z = grasp.grasp_height(bottom, height)
        reach = grasp.best_reach(shoulder, axis_y, z, radius, self.param('standoff'),
                                 self.param('lift'), start=self.param('ready'))
        if reach is None:
            raise PickFailed(f'잡을 높이 {z:.3f} m에서는 그리퍼가 차체·카메라에 부딪혀 잡을 수 없음 '
                             '(물체를 약 7 cm 받침대 위에 두면 가능)')
        return z, reach

    def pick(self, target):
        self.driven = 0.0
        self.arm_clear = True
        if not target.depth_ok:
            raise PickFailed('후보 depth를 믿을 수 없음 (투명하거나 떠 있는 덩어리) → 움직이지 않음')
        center = (target.center.point.x, target.center.point.y, target.center.point.z)
        size = (target.size.x, target.size.y, target.size.z)
        axis_x, axis_y, bottom, radius, height = grasp.object_axis(center, size)
        self.log(f'물체 축 ({axis_x:.3f}, {axis_y:.3f}) 바닥 {bottom:.3f} 반지름 {radius:.3f} '
                 f'높이 {height:.3f}')

        # 0. 움직이기 전에 잡을 수 있는지부터 본다 (못 잡으면 차체도 팔도 움직이지 않는다)
        shoulder = self.shoulder()
        current = [self.joints.get(name) for name in ARM_JOINTS]
        if None in current:
            raise PickFailed('/joint_states 없음')
        if grasp.path_collides(shoulder, current, self.param('ready')):
            raise PickFailed('현재 자세 → 준비 자세 경로가 차체·카메라와 충돌')
        z, reach = self.reach_for(shoulder, 0.0, bottom, radius, height)
        observe = self.param('observe_x')
        clear = self.look()[1]
        total = axis_x - reach
        self.check_clearance(total, clear)
        self.log(f'계획: 잡을 높이 {z:.3f}, 축을 {reach:.2f} m에 맞춤, 다시 볼 거리 {observe:.2f} m, '
                 f'총 전진 {total:.3f} m (경로 장애물 낮은 층 {clear[0]:.2f} / 높은 층 {clear[1]:.2f} m)')
        if self.param('dry_run'):
            first = max(axis_x - observe, 0.0) if axis_x > observe + 0.03 else 0.0
            raise PickFailed(f'dry_run: 회전 {math.degrees(math.atan2(axis_y, axis_x)):.1f}°, '
                             f'전진 {first:.3f} m 후 다시 보고 약 {min(axis_x, observe) - reach:.3f} m '
                             '더 전진할 예정 (움직이지 않음)')

        # 1. 물체 쪽으로 돌고 observe_x까지 다가가 다시 본다 (새 depth 영상으로)
        axis_x, axis_y = self.face(axis_x, axis_y)
        if axis_x > observe + 0.03:
            self.drive(axis_x - observe)
            (axis_x, axis_y, bottom, radius, height), clear = self.reobserve(observe)
            axis_x, axis_y = self.face(axis_x, axis_y)
            z, reach = self.reach_for(shoulder, axis_y, bottom, radius, height)

        # 2. 오도메트리만으로 잡을 거리까지 (카메라가 너무 가까워 다시 볼 수 없다)
        final = axis_x - reach
        if final > observe - reach + 0.05:
            raise PickFailed(f'마지막 전진 {final:.3f} m가 너무 김 (위치 추정 이상)')
        self.check_clearance(final, clear)
        self.drive(final)
        axis_x = reach

        # 3. 팔
        motion = grasp.plan(shoulder, (axis_x, axis_y), z, radius, self.param('standoff'),
                            self.param('lift'), start=self.param('ready'))
        if isinstance(motion, str):
            raise PickFailed(motion)
        self.log(f"그리퍼 기울기 {math.degrees(motion['pitch']):.0f}°")
        move = self.param('move_time')
        self.move_gripper(self.param('gripper_open'), 1.0)
        self.move_arm([self.param('ready')], move)
        self.arm_clear = False
        self.move_arm(motion['approach'], move)
        self.move_arm(motion['grasp'], move)
        time.sleep(0.3)
        self.report_tip((axis_x, axis_y, z))
        if self.param('inspect_pause') > 0:
            self.log(f"잡기 점에서 {self.param('inspect_pause'):.0f}초 멈춤 (그리퍼 열린 채)")
            time.sleep(self.param('inspect_pause'))
        self.move_gripper(self.param('gripper_close'), 1.5)
        time.sleep(0.3)
        width = self.joints.get(GRIPPER_JOINT, self.param('gripper_close'))
        if width < self.param('gripper_empty'):
            # 들어온 길(검사한 경로)을 거꾸로 빠져나간 뒤 준비 자세로
            self.move_gripper(self.param('gripper_open'), 1.0)
            back = motion['grasp'][::-1][1:] + motion['approach'][::-1]
            self.move_arm(back + [self.param('ready')], move * 1.5)
            self.arm_clear = True
            raise PickFailed(f'빈손 (그리퍼 {width:.4f})')
        self.log(f'잡음 (그리퍼 {width:.4f})')
        self.move_arm(motion['lift'], move)

    # ---- 차체 ----

    def face(self, x, y):
        """물체가 정면에 오도록 제자리 회전하고, 회전 후 물체 위치를 돌려준다."""
        angle = math.atan2(y, x)
        if abs(angle) < self.param('turn_threshold'):
            return x, y
        self.turn(angle)
        distance = math.hypot(x, y)
        return distance, 0.0

    def require_odom(self):
        if self.odom is None:
            raise PickFailed('/odom 없음')
        return self.odom

    def turn(self, angle):
        self.log(f'회전 {math.degrees(angle):.1f}°')
        start = yaw_of(self.require_odom())
        speed = math.copysign(self.param('turn_speed'), angle)
        deadline = time.time() + abs(angle) / abs(speed) * 2 + 3
        while True:
            turned = math.remainder(yaw_of(self.odom) - start, math.tau)
            if abs(turned) >= abs(angle) - 0.01:
                break
            self.check(deadline)
            self.publish_velocity(0.0, speed if abs(angle - turned) > 0.1 else speed / 3)
        self.drive_stop()

    def drive(self, distance):
        if abs(distance) < 0.01:
            return
        if abs(distance) > self.param('max_drive'):
            raise PickFailed(f'이동 거리 {distance:.2f} m가 max_drive 초과')
        self.log(f'{"전진" if distance > 0 else "후진"} {abs(distance):.3f} m')
        start = self.require_odom().pose.pose.position
        speed = math.copysign(self.param('drive_speed'), distance)
        deadline = time.time() + abs(distance) / abs(speed) * 2 + 3
        moved = 0.0
        try:
            while True:
                now = self.odom.pose.pose.position
                moved = math.hypot(now.x - start.x, now.y - start.y)
                if moved >= abs(distance) - 0.003:
                    break
                self.check(deadline)
                self.publish_velocity(speed if abs(distance) - moved > 0.03 else speed / 2, 0.0)
            self.drive_stop()
        finally:
            # 중간에 멈춰도 실제로 움직인 만큼은 기록해 둔다 (실패 시 되돌아갈 거리)
            self.driven += math.copysign(moved, distance)

    def check(self, deadline):
        if self.stop:
            raise PickFailed('비상 정지')
        if time.time() > deadline:
            raise PickFailed('차체 이동 시간 초과')
        time.sleep(0.05)

    def publish_velocity(self, linear, angular):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = linear, angular
        self.cmd_vel.publish(msg)

    def drive_stop(self):
        for _ in range(3):
            self.publish_velocity(0.0, 0.0)
            time.sleep(0.05)
        time.sleep(0.3)  # 멈춘 뒤 흔들림이 가라앉을 때까지

    def look(self):
        """새 depth로 분할한다. 반환: (응답, (낮은 층, 높은 층) 경로 장애물 x)."""
        if not self.segment_client.wait_for_service(timeout_sec=5.0):
            raise PickFailed('/segment 서비스 없음')
        response = wait(self.segment_client.call_async(Segment.Request(run_id=self.run_id)), 15)
        if response is None or not response.success:
            raise PickFailed(f"분할 실패: {'시간 초과' if response is None else response.message}")
        return response, (response.clearance_low, response.clearance_high)

    def check_clearance(self, distance, clear):
        """distance만큼 전진해도 차체·카메라 앞에 장애물 여유가 남는지. 아니면 움직이기 전에 실패."""
        margin = self.param('clearance_margin')
        low_left = clear[0] - distance - self.param('body_front')
        high_left = clear[1] - distance - self.param('camera_front')
        if min(low_left, high_left) < margin:
            raise PickFailed(f'{distance:.3f} m 전진하면 장애물과 부딪힘 (남는 거리 차체 {low_left:.3f} / '
                             f'카메라 {high_left:.3f} m, 필요 {margin:.2f} m) → 움직이지 않음')

    def reobserve(self, expected_x):
        """다시 분할해 예상 위치(expected_x, 0)에 가장 가까운 후보를 고른다. 반환: (축 정보, 경로 장애물)."""
        time.sleep(1.0)  # 멈춘 뒤 흔들림이 가라앉을 때까지
        response, clear = self.look()
        candidates = [c for c in response.candidates if c.depth_ok]
        if not candidates:
            raise PickFailed('다시 볼 때 믿을 수 있는 물체 없음')
        best = None
        for c in candidates:
            found = grasp.object_axis((c.center.point.x, c.center.point.y, c.center.point.z),
                                      (c.size.x, c.size.y, c.size.z))
            error = math.hypot(found[0] - expected_x, found[1])
            if best is None or error < best[0]:
                best = (error, found)
        if best[0] > 0.10:
            raise PickFailed(f'다시 본 물체가 예상 위치에서 {best[0]:.2f} m 벗어남')
        self.log(f'다시 봄: 축 ({best[1][0]:.3f}, {best[1][1]:.3f}), 예상과 {best[0]:.3f} m 차이')
        return best[1], clear

    # ---- 팔 ----

    def report_tip(self, target):
        """잡기 점에서 실제 손끝(TF end_effector_link)과 목표의 차이를 로그로 남긴다."""
        try:
            t = self.tf.lookup_transform('base_link', 'end_effector_link', Time(),
                                         timeout=Duration(seconds=1.0)).transform.translation
        except TransformException as error:
            self.get_logger().warning(f'[{self.run_id}] 손끝 TF 없음: {error}')
            return
        error = np.array([t.x, t.y, t.z]) - np.asarray(target)
        self.log(f'손끝 실제 ({t.x:.3f}, {t.y:.3f}, {t.z:.3f}) / 목표 ({target[0]:.3f}, '
                 f'{target[1]:.3f}, {target[2]:.3f}) / 차이 x {error[0] * 100:+.1f} '
                 f'y {error[1] * 100:+.1f} z {error[2] * 100:+.1f} cm')

    def shoulder(self):
        """관절2 축 위치 = TF link3 원점 (base_link 기준)."""
        try:
            t = self.tf.lookup_transform('base_link', 'link3', Time(),
                                         timeout=Duration(seconds=2.0)).transform.translation
        except TransformException as error:
            raise PickFailed(f'TF link3 없음: {error}')
        return np.array([t.x, t.y, t.z])

    def move_arm(self, waypoints, duration):
        """관절값 목록을 duration 동안 차례로 지난다."""
        self.follow(self.arm, ARM_JOINTS, waypoints, duration)

    def move_gripper(self, position, duration):
        self.follow(self.gripper, [GRIPPER_JOINT], [[position]], duration, check=False)

    def follow(self, client, names, waypoints, duration, check=True):
        if self.stop:
            raise PickFailed('비상 정지')
        if not client.wait_for_server(timeout_sec=5.0):
            raise PickFailed(f'{client._action_name} 없음')
        trajectory = JointTrajectory(joint_names=names)
        for i, positions in enumerate(waypoints, start=1):
            point = JointTrajectoryPoint(positions=[float(p) for p in positions])
            point.time_from_start = Duration(seconds=duration * i / len(waypoints)).to_msg()
            trajectory.points.append(point)
        handle = wait(client.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory)),
                      5.0)
        if handle is None or not handle.accepted:
            raise PickFailed(f'{client._action_name} 목표 거부')
        response = wait(handle.get_result_async(), duration + 5.0)
        # 그리퍼는 물체에 막혀 목표에 못 가는 것이 정상이라 결과 코드를 보지 않는다
        if check and (response is None or response.result.error_code != 0):
            code = None if response is None else response.result.error_code
            raise PickFailed(f'{client._action_name} 실패 (error_code={code})')


def main():
    try:
        with rclpy.init():
            executor = MultiThreadedExecutor()
            executor.add_node(ArmController())
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
