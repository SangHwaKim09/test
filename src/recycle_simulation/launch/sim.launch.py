"""Isaac Sim 공통 맵을 띄우고, 준비되면 waffle_mpx 컨트롤러(mode:=isaac)를 띄운다."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessIO
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HOME = Path.home()


def isaac(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    script = Path(share('recycle_simulation')) / 'isaac/recycle_scene.py'
    cmd = [arg('isaac_python'), str(script), '--waffle-src', arg('waffle_src'),
           '--obstacle', arg('obstacle'), '--start', *arg('start').split()]
    if arg('round'):
        cmd += ['--round', arg('round')]
    if arg('headless').lower() == 'true':
        cmd.append('--headless')
    # Isaac Python에서 rclpy와 시스템 패키지를 찾게 한다
    python_path = os.environ.get('PYTHONPATH', '') + ':/usr/lib/python3/dist-packages'
    env = {'PYTHONPATH': python_path, 'OMNI_KIT_ACCEPT_EULA': 'YES'}
    isaac_process = ExecuteProcess(cmd=cmd, output='screen', additional_env=env)

    # 컨트롤러는 Isaac이 /clock을 내기 시작한 뒤에 띄운다 (먼저 뜨면 전환이 시간 초과로 실패)
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(share('turtlebot3_manipulation_bringup')) / 'launch/robot.launch.py')),
        launch_arguments={'mode': 'isaac'}.items())

    def on_output(event):
        return [robot] if b'RECYCLE_SCENE_READY' in event.text else None

    return [isaac_process,
            RegisterEventHandler(OnProcessIO(target_action=isaac_process, on_stdout=on_output))]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('isaac_python',
                              default_value=str(HOME / 'isaacsim6_venv/bin/python')),
        DeclareLaunchArgument('waffle_src', default_value=str(HOME / 'waffle_mpx/src')),
        DeclareLaunchArgument('round', default_value='',
                              description='회차 json (assets/usd/rounds/round_NNN.json)'),
        DeclareLaunchArgument('obstacle', default_value='none',
                              choices=['none', 'bypass', 'blocking']),
        DeclareLaunchArgument('start', default_value='0.55 0.55 0',
                              description='로봇 시작 자세 "X Y YAW_DEG" (맵 좌표)'),
        DeclareLaunchArgument('headless', default_value='false'),
        OpaqueFunction(function=isaac),
    ])
