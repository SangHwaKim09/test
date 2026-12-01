"""회차 기록 노드: 단계 이벤트는 회차별 CSV로, 최종 결과는 runs.csv 한 줄로 남긴다."""
import csv
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from recycle_interfaces.msg import MissionCommand, RunEvent

EVENT_FIELDS = ['time', 'stage', 'status', 'retry', 'detail', 'raw_output']
RUN_FIELDS = ['run_id', 'environment', 'command', 'result', 'detail', 'retries', 'start', 'end']


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def append_row(path, fields, row):
    """CSV에 한 줄 추가한다. 파일이 없으면 머리글부터 쓴다."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


class RunLogger(Node):

    def __init__(self):
        super().__init__('run_logger')
        self.results = Path(self.declare_parameter('results_dir', 'results').value).expanduser()
        self.commands = {}
        self.runs = {}
        self.create_subscription(MissionCommand, 'mission_command', self.on_command, 10)
        self.create_subscription(RunEvent, 'run_event', self.on_event, 100)

    def on_command(self, msg):
        self.commands[msg.run_id] = msg.text

    def on_event(self, msg):
        seconds = stamp_to_sec(msg.stamp)
        run = self.runs.setdefault(msg.run_id, {'start': seconds, 'retries': 0})
        if msg.status == 'enter' and msg.retry > 0:
            run['retries'] += 1
        append_row(self.results / 'events' / f'{msg.run_id}.csv', EVENT_FIELDS, {
            'time': f'{seconds:.3f}', 'stage': msg.stage, 'status': msg.status,
            'retry': msg.retry, 'detail': msg.detail, 'raw_output': msg.raw_output})
        if msg.stage != 'FINAL':
            return

        append_row(self.results / 'runs.csv', RUN_FIELDS, {
            'run_id': msg.run_id, 'environment': msg.environment,
            'command': self.commands.pop(msg.run_id, ''),
            'result': msg.status, 'detail': msg.detail, 'retries': run['retries'],
            'start': f"{run['start']:.3f}", 'end': f'{seconds:.3f}'})
        self.runs.pop(msg.run_id, None)
        self.get_logger().info(f'[{msg.run_id}] {msg.status} 기록')


def main():
    try:
        with rclpy.init():
            rclpy.spin(RunLogger())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
