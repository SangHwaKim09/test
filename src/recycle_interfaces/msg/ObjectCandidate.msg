# depth 분할로 찾은 물체 덩어리 하나
int32 id
geometry_msgs/PointStamped center   # 3D 중심 (기본 frame: base_link)
geometry_msgs/Vector3 size          # 가로·세로·높이 [m]
sensor_msgs/RegionOfInterest roi    # 컬러 영상에서의 영역
int32 num_points
bool depth_ok                       # 점 수가 충분한지 (투명 페트병은 false가 되기 쉬움)
