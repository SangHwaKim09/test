"""
/segment 서비스: 요청 뒤에 새로 받은 depth 영상에서 물체 후보 목록을 만든다.

2026-12-01 실물에서 와이파이로 depth가 끊긴 동안 오래된 영상으로 답해, 차체가 같은 거리를
세 번 전진해 물체를 밀었다. 그래서 요청 이후에 도착한 영상만 쓰고, 없으면 실패로 답한다.
"""
import threading
import time

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from recycle_interfaces.msg import ObjectCandidate
from recycle_interfaces.srv import Segment
from recycle_perception.segmentation import (clearance, depth_to_points, segment,
                                             transform_matrix)
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


class ObjectSegmenter(Node):

    def __init__(self):
        super().__init__('object_segmenter')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('workspace.x', [0.10, 0.65])
        self.declare_parameter('workspace.y', [-0.20, 0.20])
        self.declare_parameter('workspace.z', [-0.05, 0.25])
        self.declare_parameter('min_points', 100)
        self.declare_parameter('max_object_size', 0.15)
        self.declare_parameter('min_object_height', 0.05)
        self.declare_parameter('depth_ok_points', 150)
        self.declare_parameter('min_fill', 0.35)  # ROI 중 depth 측정 비율 하한 (투명 물체 거르기)
        self.declare_parameter('fresh_timeout', 3.0)  # 요청 뒤 새 depth를 기다리는 시간 [s]
        self.bridge = CvBridge()
        self.depth = None
        self.info = None
        self.depth_time = 0.0  # depth를 받은 시각 (time.monotonic)
        self.new_depth = threading.Condition()
        group = ReentrantCallbackGroup()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(Image, '/camera/aligned_depth_to_color/image_raw',
                                 self.on_depth, qos_profile_sensor_data, callback_group=group)
        self.create_subscription(CameraInfo, '/camera/aligned_depth_to_color/camera_info',
                                 self.on_info, qos_profile_sensor_data, callback_group=group)
        self.create_service(Segment, 'segment', self.on_segment, callback_group=group)

    def on_depth(self, msg):
        with self.new_depth:
            self.depth = msg
            self.depth_time = time.monotonic()
            self.new_depth.notify_all()

    def wait_fresh_depth(self):
        """지금 이후에 도착하는 depth 영상을 기다린다. 시간 안에 안 오면 None."""
        asked = time.monotonic()
        with self.new_depth:
            arrived = self.new_depth.wait_for(lambda: self.depth_time > asked,
                                              self.get_parameter('fresh_timeout').value)
            return self.depth if arrived else None

    def on_info(self, msg):
        self.info = msg

    def on_segment(self, request, response):
        depth_msg = self.wait_fresh_depth()
        if depth_msg is None or self.info is None:
            response.message = 'depth 영상 없음 (요청 뒤 새 영상이 오지 않음)'
            self.get_logger().error(f'[{request.run_id}] {response.message}')
            return response
        base = self.get_parameter('base_frame').value
        try:
            tf = self.tf.lookup_transform(base, depth_msg.header.frame_id, Time())
        except TransformException as error:
            response.message = f'TF 없음: {error}'
            return response

        depth = self.bridge.imgmsg_to_cv2(depth_msg)
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) / 1000.0
        points, pixels = depth_to_points(depth, self.info.k)
        t, q = tf.transform.translation, tf.transform.rotation
        matrix = transform_matrix((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        points = points @ matrix[:3, :3].T + matrix[:3, 3]

        workspace = {axis: self.get_parameter(f'workspace.{axis}').value for axis in 'xyz'}
        blobs = segment(points, pixels, workspace,
                        min_points=self.get_parameter('min_points').value,
                        max_object_size=self.get_parameter('max_object_size').value,
                        min_object_height=self.get_parameter('min_object_height').value)
        response.clearance_low, response.clearance_high = clearance(points)
        depth_ok_points = self.get_parameter('depth_ok_points').value
        min_fill = self.get_parameter('min_fill').value

        for index, blob in enumerate(blobs):
            # depth를 믿을 수 있는 후보만 집기 대상: 점 수, 측정 비율, 받치는 면 위에 있는지
            depth_ok = (blob['num_points'] >= depth_ok_points and blob['fill'] >= min_fill
                        and blob['grounded'])
            if not depth_ok:
                self.get_logger().warning(
                    f"[{request.run_id}] 후보 {index} depth 불신: 점 {blob['num_points']}, "
                    f"측정 비율 {blob['fill']:.0%}, 받침 {'있음' if blob['grounded'] else '없음'}")
            candidate = ObjectCandidate(id=index, num_points=blob['num_points'],
                                        depth_ok=depth_ok)
            candidate.center.header.frame_id = base
            candidate.center.header.stamp = depth_msg.header.stamp
            center = candidate.center.point
            center.x, center.y, center.z = blob['center']
            candidate.size.x, candidate.size.y, candidate.size.z = blob['size']
            roi = candidate.roi
            roi.x_offset, roi.y_offset, roi.width, roi.height = blob['roi']
            response.candidates.append(candidate)
        response.success = True
        response.message = (f'후보 {len(blobs)}개, 경로 장애물 낮은 층 {response.clearance_low:.2f} m'
                            f' / 높은 층 {response.clearance_high:.2f} m')
        self.get_logger().info(f'[{request.run_id}] {response.message}')
        return response


def main():
    try:
        with rclpy.init():
            executor = MultiThreadedExecutor()
            executor.add_node(ObjectSegmenter())
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
