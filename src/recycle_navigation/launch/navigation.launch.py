"""Nav2 실행: 저장한 지도(map)로 위치 추정 + 경로 계획."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    config = Path(share('recycle_navigation')) / 'config/nav2_params.yaml'
    bringup = Path(share('nav2_bringup')) / 'launch/bringup_launch.py'
    return LaunchDescription([
        DeclareLaunchArgument('map', description='지도 yaml 경로 (config/real|sim/map)'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('params_file', default_value=str(config)),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(bringup)), launch_arguments={
            'map': LaunchConfiguration('map'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'params_file': LaunchConfiguration('params_file'),
        }.items()),
    ])
