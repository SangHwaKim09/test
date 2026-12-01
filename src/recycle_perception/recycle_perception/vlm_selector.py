"""/select_target 서비스: 후보를 잘라 VLM에 보내 종류를 받고, 규칙으로 선택·보류한다."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from recycle_command.llm import chat
from recycle_interfaces.srv import SelectTarget
from recycle_perception.selection import ABSENT, decide, parse_labels
from sensor_msgs.msg import Image


class VlmSelector(Node):

    def __init__(self):
        super().__init__('vlm_selector')
        self.declare_parameter('ollama_host', 'http://localhost:11434')
        self.declare_parameter('vlm_model', 'qwen3.5:4b')
        self.declare_parameter('ollama_num_gpu', -1)
        self.declare_parameter('prompt_version', 'select_v2')
        self.declare_parameter('max_grasp_width', 0.07)
        self.bridge = CvBridge()
        self.color = None
        self.create_subscription(Image, '/camera/color/image_raw', self.on_color,
                                 qos_profile_sensor_data)
        self.create_service(SelectTarget, 'select_target', self.on_select)

    def on_color(self, msg):
        self.color = msg

    def crops(self, candidates):
        """후보마다 컬러 영상에서 잘라낸 JPEG 바이트."""
        image = self.bridge.imgmsg_to_cv2(self.color, 'bgr8')
        margin = 10
        jpegs = []
        for c in candidates:
            roi = c.roi
            crop = image[max(roi.y_offset - margin, 0):roi.y_offset + roi.height + margin,
                         max(roi.x_offset - margin, 0):roi.x_offset + roi.width + margin]
            jpegs.append(cv2.imencode('.jpg', crop)[1].tobytes())
        return jpegs

    def on_select(self, request, response):
        response.decision, response.candidate_id = 'hold', -1
        if not request.candidates:
            response.reason = ABSENT
            return response
        if self.color is None:
            response.reason = 'no_image'
            return response

        version = self.get_parameter('prompt_version').value
        prompts = Path(get_package_share_directory('recycle_perception')) / 'prompts'
        prompt_file = prompts / f'{version}.txt'
        ids = [c.id for c in request.candidates]
        prompt = prompt_file.read_text().format(count=len(ids), ids=ids)
        try:
            raw = chat(self.get_parameter('ollama_host').value,
                       self.get_parameter('vlm_model').value,
                       prompt, self.crops(request.candidates), timeout=120.0,
                       num_gpu=self.get_parameter('ollama_num_gpu').value)
        except OSError as error:
            response.reason = f'vlm_error: {error}'
            return response

        candidates = [{'id': c.id, 'depth_ok': c.depth_ok,
                       'center': (c.center.point.x, c.center.point.y),
                       'size': (c.size.x, c.size.y, c.size.z)} for c in request.candidates]
        result = decide(request.target, candidates, parse_labels(raw),
                        self.get_parameter('max_grasp_width').value)
        response.decision = result['decision']
        response.candidate_id = result['candidate_id']
        response.label = result['label']
        response.reason = result['reason']
        response.raw_output = raw
        self.get_logger().info(
            f'[{request.run_id}] {response.decision} id={response.candidate_id} '
            f'{response.label or response.reason}')
        return response


def main():
    try:
        with rclpy.init():
            rclpy.spin(VlmSelector())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
