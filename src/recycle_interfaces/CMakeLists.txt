cmake_minimum_required(VERSION 3.20)
project(recycle_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MissionCommand.msg"
  "msg/TaskSpec.msg"
  "msg/ObjectCandidate.msg"
  "msg/RunEvent.msg"
  "srv/Segment.srv"
  "srv/SelectTarget.srv"
  "srv/VerifyPlacement.srv"
  "action/PickPlace.action"
  DEPENDENCIES builtin_interfaces geometry_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
