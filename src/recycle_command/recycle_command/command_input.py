"""터미널에서 입력한 문장을 회차 ID와 함께 /mission_command로 보낸다."""
from datetime import datetime

import rclpy
from recycle_interfaces.msg import MissionCommand


def new_run_id(prefix):
    """회차 ID: 환경-날짜-시각 (예: sim-20261130-143005)."""
    return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def main():
    try:
        with rclpy.init():
            node = rclpy.create_node('command_input')
            environment = node.declare_parameter('environment', 'real').value
            publisher = node.create_publisher(MissionCommand, 'mission_command', 10)
            while True:
                text = input('명령> ').strip()
                if not text:
                    continue
                msg = MissionCommand(run_id=new_run_id(environment), text=text,
                                     stamp=node.get_clock().now().to_msg())
                publisher.publish(msg)
                print(f'보냄: {msg.run_id}')
    except (KeyboardInterrupt, EOFError):
        pass
