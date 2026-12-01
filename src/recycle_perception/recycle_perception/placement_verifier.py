"""/verify_placement 서비스: 놓은 뒤 물체가 수거함 안에 있는지 확인한다 (미구현)."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from recycle_interfaces.srv import VerifyPlacement


class PlacementVerifier(Node):

    def __init__(self):
        super().__init__('placement_verifier')
        self.create_service(VerifyPlacement, 'verify_placement', self.on_verify)

    def on_verify(self, request, response):
        # TODO: 팔을 물린 뒤 수거함 영역을 새로 관측해 물체가 안에 있는지, 그리퍼가 비었는지 확인
        response.result = 'unknown'
        response.evidence = '미구현'
        self.get_logger().warning(f'[{request.run_id}] verify_placement 미구현 → unknown')
        return response


def main():
    try:
        with rclpy.init():
            rclpy.spin(PlacementVerifier())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
