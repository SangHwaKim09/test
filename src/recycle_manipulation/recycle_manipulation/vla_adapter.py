"""VLA 원출력을 검사해 통과한 점만 팔 제어로 넘기는 노드 (VLA 모델 연결은 미구현)."""
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from recycle_manipulation.limits import check_point


class VlaAdapter(Node):

    def __init__(self):
        super().__init__('vla_adapter')
        self.declare_parameter('workspace.x', [0.15, 0.30])
        self.declare_parameter('workspace.y_abs', 0.12)
        self.declare_parameter('workspace.z', [0.02, 0.15])
        self.declare_parameter('max_step', 0.02)
        self.declare_parameter('max_target_distance', 0.05)
        self.previous = None
        self.target = None
        self.approved = self.create_publisher(PointStamped, 'vla/approved_point', 10)
        self.create_subscription(PointStamped, 'vla/target_point', self.on_target, 10)
        self.create_subscription(PointStamped, 'vla/proposed_point', self.on_proposed, 10)
        # TODO: VLA 모델 추론 결과를 vla/proposed_point로 발행하는 부분 연결

    def param(self, name):
        return self.get_parameter(name).value

    def limits(self):
        return {
            'workspace': {
                'x': self.param('workspace.x'),
                'y_abs': self.param('workspace.y_abs'),
                'z': self.param('workspace.z'),
            },
            'max_step': self.param('max_step'),
            'max_target_distance': self.param('max_target_distance'),
        }

    def on_target(self, msg):
        self.target = (msg.point.x, msg.point.y, msg.point.z)
        self.previous = None

    def on_proposed(self, msg):
        point = (msg.point.x, msg.point.y, msg.point.z)
        ok, reason = check_point(point, self.previous, self.target, self.limits())
        if not ok:
            self.get_logger().warning(f'VLA 출력 거부: {reason}')
            return
        self.previous = point
        self.approved.publish(msg)


def main():
    try:
        with rclpy.init():
            rclpy.spin(VlaAdapter())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
