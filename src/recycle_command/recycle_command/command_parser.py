"""/mission_command 문장을 LLM으로 해석해 /task_spec으로 발행하는 노드."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from recycle_command.llm import chat
from recycle_command.task_parser import build_prompt, parse_task
from recycle_interfaces.msg import MissionCommand, TaskSpec


class CommandParser(Node):

    def __init__(self):
        super().__init__('command_parser')
        self.declare_parameter('ollama_host', 'http://localhost:11434')
        self.declare_parameter('llm_model', 'qwen3.5:4b')
        self.declare_parameter('ollama_num_gpu', -1)
        self.publisher = self.create_publisher(TaskSpec, 'task_spec', 10)
        self.create_subscription(MissionCommand, 'mission_command', self.on_command, 10)

    def on_command(self, msg):
        host = self.get_parameter('ollama_host').value
        model = self.get_parameter('llm_model').value
        try:
            raw = chat(host, model, build_prompt(msg.text), timeout=120.0,
                       num_gpu=self.get_parameter('ollama_num_gpu').value)
        except OSError as error:
            raw = ''
            self.get_logger().error(f'LLM 호출 실패: {error}')
        task = parse_task(raw)

        spec = TaskSpec(run_id=msg.run_id, raw_output=raw, **task)
        self.publisher.publish(spec)
        state = '수락' if spec.valid else f'거부 ({spec.reason})'
        self.get_logger().info(
            f'[{msg.run_id}] "{msg.text}" → {state} target={spec.target} count={spec.count}')


def main():
    try:
        with rclpy.init():
            rclpy.spin(CommandParser())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
