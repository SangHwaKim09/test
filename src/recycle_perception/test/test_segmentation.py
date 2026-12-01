import numpy as np

from recycle_perception.segmentation import (clearance, depth_to_points, fill_ratio, grounded,
                                             segment,
                                             transform_matrix)

WORKSPACE = {'x': [0.1, 0.5], 'y': [-0.2, 0.2], 'z': [-0.05, 0.3]}


def box_points(center, size, step=0.005):
    axes = [np.arange(c - s / 2, c + s / 2 + 1e-9, step) for c, s in zip(center, size)]
    return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)


def test_two_objects_on_floor():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    can = box_points((0.25, -0.1, 0.05), (0.05, 0.05, 0.1))
    carton = box_points((0.35, 0.1, 0.05), (0.05, 0.05, 0.1))
    points = np.concatenate([floor, can, carton])
    blobs = segment(points, np.zeros((len(points), 2)), WORKSPACE)
    centers = sorted(round(b['center'][1], 2) for b in blobs)
    assert len(blobs) == 2
    assert centers == [-0.1, 0.1]


def test_empty_floor_has_no_objects():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    assert segment(floor, np.zeros((len(floor), 2)), WORKSPACE) == []


def test_depth_to_points_center_pixel():
    depth = np.full((4, 4), 2.0)
    points, pixels = depth_to_points(depth, [1, 0, 2, 0, 1, 2, 0, 0, 1], stride=1)
    center = points[(pixels[:, 0] == 2) & (pixels[:, 1] == 2)][0]
    assert np.allclose(center, [0, 0, 2])


def test_transform_matrix_yaw_90():
    q = (0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4))
    matrix = transform_matrix((1, 0, 0), q)
    assert np.allclose(matrix @ [1, 0, 0, 1], [1, 1, 0, 1])


def test_object_on_stand():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    stand_top = box_points((0.35, 0.0, 0.07), (0.2, 0.2, 0.0), 0.005)
    stand_front = box_points((0.25, 0.0, 0.035), (0.0, 0.2, 0.07), 0.005)
    can = box_points((0.35, 0.03, 0.14), (0.05, 0.05, 0.13))
    points = np.concatenate([floor, stand_top, stand_front, can])
    blobs = segment(points, np.zeros((len(points), 2)), WORKSPACE)
    assert len(blobs) == 1
    assert np.allclose(blobs[0]['center'][:2], [0.35, 0.03], atol=0.01)


def test_flat_strip_is_dropped():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    strip = box_points((0.3, 0.0, 0.01), (0.05, 0.1, 0.01), 0.005)
    points = np.concatenate([floor, strip])
    assert segment(points, np.zeros((len(points), 2)), WORKSPACE) == []


def test_vertical_face_is_dropped():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    face = box_points((0.3, 0.0, 0.035), (0.0, 0.2, 0.07), 0.005)
    points = np.concatenate([floor, face])
    assert segment(points, np.zeros((len(points), 2)), WORKSPACE) == []


def test_bottle_on_stand_seen_from_level_camera():
    # 카메라가 받침대 윗면 높이라 윗면은 거의 안 보이고 앞면 + 윗면 가장자리 몇 점 + 병만 보인다
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    stand_front = box_points((0.25, 0.0, 0.035), (0.0, 0.2, 0.07), 0.005)
    stand_edge = box_points((0.255, 0.0, 0.07), (0.01, 0.2, 0.0), 0.01)
    bottle = box_points((0.33, 0.0, 0.17), (0.065, 0.065, 0.2))
    points = np.concatenate([floor, stand_front, stand_edge, bottle])
    blobs = segment(points, np.zeros((len(points), 2)), WORKSPACE)
    assert len(blobs) == 1
    assert np.allclose(blobs[0]['center'][:2], [0.33, 0.0], atol=0.01)


def test_fill_ratio_low_for_transparent_cup():
    # 2026-12-01 투명 컵: ROI 73x105에 점 323개(stride 2) → 약 17%
    assert round(fill_ratio(323, (0, 0, 73, 105)), 2) == 0.17
    assert fill_ratio(3478, (0, 0, 137, 179)) > 0.5  # 종이 감은 컵


def test_object_on_floor_is_grounded():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    can = box_points((0.25, 0.0, 0.06), (0.05, 0.05, 0.1))
    assert grounded(can, np.concatenate([floor, can]))


def test_floating_blob_is_not_grounded():
    # 투명 컵 너머 배경 조각처럼 받침 없이 떠 있는 덩어리
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    blob = box_points((0.4, 0.0, 0.19), (0.02, 0.06, 0.09))
    assert not grounded(blob, np.concatenate([floor, blob]))


def test_segment_reports_checks():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    can = box_points((0.25, 0.0, 0.06), (0.05, 0.05, 0.1))
    points = np.concatenate([floor, can])
    pixels = np.stack([np.arange(len(points)) % 640, np.arange(len(points)) // 640], axis=1)
    blob = segment(points, pixels, WORKSPACE)[0]
    assert blob['grounded'] and 0.0 < blob['fill'] <= 1.0


def test_clearance_finds_stand_front_and_object():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    stand_front = box_points((0.43, 0.0, 0.03), (0.0, 0.3, 0.05), 0.005)
    cup = box_points((0.48, 0.0, 0.12), (0.07, 0.07, 0.13))
    low, high = clearance(np.concatenate([floor, stand_front, cup]))
    assert abs(low - 0.43) < 0.01
    assert abs(high - 0.445) < 0.01


def test_clearance_empty_path():
    floor = box_points((0.3, 0.0, 0.0), (0.4, 0.4, 0.0), 0.01)
    assert clearance(floor) == (9.9, 9.9)
