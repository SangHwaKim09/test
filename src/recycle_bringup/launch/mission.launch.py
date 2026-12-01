"""
미션 전체 실행. sim:=true면 Isaac Sim과 시뮬 설정, false면 실물 설정을 쓴다.

실물 로봇 드라이버(robot.launch.py mode:=hardware)는 Pi에서 따로 띄운다.
명령 입력: ros2 run recycle_command command_input --ros-args -p environment:=sim

실물에서는 노트북 터미널마다 ROS_DOMAIN_ID와 ROS_STATIC_PEERS=<Pi IP>를 맞추고,
명령 입력·rqt 같은 다른 터미널에도 아래를 export 한다 (이 launch는 자동 적용).
  P=~/project3/install/recycle_bringup/share/recycle_bringup
  export FASTDDS_DEFAULT_PROFILES_FILE=$P/config/real/fastdds_wifi.xml
"""
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# 회차 재현에 필요한 토픽 (카메라 원본은 용량이 커서 record_images:=true일 때만)
RECORD_TOPICS = ['/mission_command', '/task_spec', '/run_event', '/tf', '/tf_static', '/odom',
                 '/scan', '/joint_states', '/camera/color/camera_info']
IMAGE_TOPICS = ['/camera/color/image_raw', '/camera/aligned_depth_to_color/image_raw',
                '/camera/aligned_depth_to_color/camera_info']

# 실물: 카메라 원본 영상은 와이파이로 거의 안 오므로, Pi가 내는 압축 토픽을 노트북에서
# 원본으로 되돌려 /camera_view/... 로 내고 인식 노드가 그것을 구독한다
VIEW = '/camera_view'
COLOR = '/camera/color/image_raw'
DEPTH = '/camera/aligned_depth_to_color/image_raw'
REPUBLISH = [('compressed', COLOR), ('compressedDepth', DEPTH)]
REAL_REMAPS = {
    'object_segmenter': [(DEPTH, VIEW + DEPTH)],
    'vlm_selector': [(COLOR, VIEW + COLOR)],
}

NODES = [
    ('recycle_command', 'command_parser'),
    ('recycle_perception', 'object_segmenter'),
    ('recycle_perception', 'vlm_selector'),
    ('recycle_perception', 'placement_verifier'),
    ('recycle_manipulation', 'vla_adapter'),
    ('recycle_manipulation', 'arm_controller'),
    ('recycle_task_manager', 'task_manager'),
    ('recycle_logger', 'run_logger'),
]


def start(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    sim = arg('sim').lower() == 'true'
    use_nav = arg('nav').lower() == 'true'
    # LLM·VLM을 CPU로: 지정하지 않으면 시뮬에서만 CPU (8 GB GPU를 Isaac에 양보)
    llm_cpu = sim if arg('llm_cpu') == '' else arg('llm_cpu').lower() == 'true'
    env = 'sim' if sim else 'real'
    config = Path(share('recycle_bringup')) / 'config'
    params = [str(config / 'common' / f) for f in ('bins.yaml', 'limits.yaml', 'models.yaml')]
    params += [str(config / env / 'waypoints.yaml'),
               {'use_sim_time': sim, 'environment': env, 'results_dir': arg('results_dir'),
                'use_nav': use_nav, 'ollama_num_gpu': 0 if llm_cpu else -1}]
    remaps = {} if sim else REAL_REMAPS
    actions = [Node(package=package, executable=executable, parameters=params, output='screen',
                    remappings=remaps.get(executable, []))
               for package, executable in NODES]
    if not sim:
        # 노드를 띄우기 전에 적용해야 하므로 목록 맨 앞에 둔다
        actions.insert(0, SetEnvironmentVariable(
            'FASTDDS_DEFAULT_PROFILES_FILE', str(config / 'real' / 'fastdds_wifi.xml')))
        # Pi 카메라를 와이파이에 맞게 줄인다 (2026-12-01: 30 fps에서는 노트북에 color 1.3 Hz,
        # depth 0~0.5 Hz만 도착해 재관측이 실패했다. 6 fps로 낮추면 color 5.6 Hz, depth 2.4 Hz)
        # JPEG 화질 95 → 50 (한 장 87 → 22 KB). 프로파일은 스트림을 껐다 켜야 적용된다
        # launch 직후에는 와이파이 너머 /camera 노드를 아직 못 찾아 "Node not found"가 나므로
        # 설정마다 찾을 때까지 다시 시도한다. 스트림 켜기는 앞 단계가 실패해도 반드시 실행한다
        retry = ('set_param() { for i in $(seq 1 15); do '
                 'ros2 param set /camera "$1" "$2" >/dev/null 2>&1 '
                 '&& echo "카메라 $1 = $2" && return 0; '
                 'sleep 2; done; echo "카메라 설정 실패: $1" >&2; return 1; }; ')
        profiles = ('set_param camera.color.image_raw.compressed.jpeg_quality 50 && '
                    'set_param rgb_camera.color_profile 640,480,6 && '
                    'set_param depth_module.depth_profile 640,480,6 && '
                    'set_param enable_depth false && set_param enable_color false; ')
        enable = 'set_param enable_color true; set_param enable_depth true'
        actions.append(ExecuteProcess(cmd=['bash', '-c', retry + profiles + enable],
                                      output='screen'))
        for transport, topic in REPUBLISH:
            actions.append(Node(
                package='image_transport', executable='republish',
                name=f'republish_{transport}', output='screen',
                parameters=[{'in_transport': transport, 'out_transport': 'raw'}],
                remappings=[(f'in/{transport}', f'{topic}/{transport}'),
                            ('out', VIEW + topic)]))

    if sim:
        sim_args = {name: arg(name) for name in ('headless', 'round', 'obstacle', 'start')}
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(Path(share('recycle_simulation')) / 'launch/sim.launch.py')),
            launch_arguments=sim_args.items()))
    if use_nav:
        nav_map = arg('map') or str(config / env / 'map/map.yaml')
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(Path(share('recycle_navigation')) / 'launch/navigation.launch.py')),
            launch_arguments={'map': nav_map, 'use_sim_time': str(sim).lower()}.items()))
    if arg('record').lower() == 'true':
        topics = RECORD_TOPICS + (IMAGE_TOPICS if arg('record_images').lower() == 'true' else [])
        bag_dir = Path(arg('results_dir')).expanduser() / 'bags'
        bag_dir.mkdir(parents=True, exist_ok=True)
        name = f"{env}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        cmd = ['ros2', 'bag', 'record']
        if sim:
            cmd.append('--use-sim-time')
        cmd += ['-o', str(bag_dir / name), *topics]
        actions.append(ExecuteProcess(cmd=cmd, output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('round', default_value='', description='Isaac 회차 배치 json'),
        DeclareLaunchArgument('obstacle', default_value='none', description='Isaac 장애물'),
        DeclareLaunchArgument('start', default_value='0.55 0.55 0',
                              description='Isaac 로봇 시작 자세 "X Y YAW_DEG"'),
        DeclareLaunchArgument('nav', default_value='false',
                              description='지도(map.yaml)를 만든 뒤 true. false면 이동 단계를 건너뛴다'),
        DeclareLaunchArgument('map', default_value=''),
        DeclareLaunchArgument('llm_cpu', default_value='',
                              description='true면 LLM·VLM을 CPU로 (기본: sim일 때만 true)'),
        DeclareLaunchArgument('record', default_value='false'),
        DeclareLaunchArgument('record_images', default_value='false'),
        DeclareLaunchArgument('results_dir', default_value=str(Path.home() / 'project3/results')),
        OpaqueFunction(function=start),
    ])
