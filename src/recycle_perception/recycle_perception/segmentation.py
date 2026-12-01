"""depth 점들에서 바닥 평면을 빼고 남은 점을 물체 덩어리로 묶는다 (방법 B)."""
import cv2
import numpy as np


def depth_to_points(depth, k, stride=2):
    """Depth 영상[m]을 카메라 광학 좌표 점(N,3)과 각 점의 픽셀(N,2)로 바꾼다."""
    fx, fy, cx, cy = k[0], k[4], k[2], k[5]
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    ok = np.isfinite(z) & (z > 0.05)
    u, v, z = u[ok], v[ok], z[ok]
    points = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    return points, np.stack([u, v], axis=1)


def transform_matrix(translation, quaternion):
    """평행이동 (x, y, z)와 쿼터니언 (x, y, z, w)를 4x4 행렬로 만든다."""
    x, y, z, w = quaternion
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, 3] = translation
    return matrix


def fit_plane(points, iterations=200, threshold=0.01, min_up=0.9, rng=None):
    """
    RANSAC으로 가장 큰 수평 평면 (법선 n, d; n·p + d = 0)을 찾는다.

    바닥·테이블은 base_link 기준 수평이므로 법선의 z 성분이 min_up 이상인 평면만 본다.
    """
    rng = rng or np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-9 or abs(normal[2]) / length < min_up:
            continue
        normal /= length
        d = -normal @ sample[0]
        count = np.count_nonzero(np.abs(points @ normal + d) < threshold)
        if count > best_count:
            best, best_count = (normal, d), count
    return best


def remove_plane(points, pixels, threshold):
    """가장 큰 수평 평면(바닥, 테이블, 받침대 윗면)을 찾아 그보다 위에 있는 점만 남긴다."""
    if len(points) < 3:
        return points[:0], pixels[:0]
    plane = fit_plane(points, threshold=threshold)
    if plane is None:
        return points, pixels
    normal, d = plane
    if normal[2] < 0:
        normal, d = -normal, -d
    above = points @ normal + d > threshold
    return points[above], pixels[above]


def cluster(points, pixels, lo, hi, cell, min_points):
    """위에서 내려다본 격자로 붙어 있는 점끼리 묶는다. 반환: (점, 픽셀) 묶음 목록."""
    if len(points) == 0:
        return []
    cells = np.floor((points[:, :2] - lo[:2]) / cell).astype(int)
    shape = np.ceil((hi[:2] - lo[:2]) / cell).astype(int) + 1
    grid = np.zeros(shape, np.uint8)
    grid[cells[:, 0], cells[:, 1]] = 1
    _, labels = cv2.connectedComponents(grid, connectivity=8)
    point_labels = labels[cells[:, 0], cells[:, 1]]

    groups = []
    for label in np.unique(point_labels):
        mask = point_labels == label
        if np.count_nonzero(mask) >= min_points:
            groups.append((points[mask], pixels[mask]))
    return groups


def peel_support(points, pixels, max_object_size, step=0.005):
    """
    받침대 + 물품 덩어리를 아래부터 잘라 올라가며, 위에 남은 점의 폭이 물품 크기가 되는 높이를 찾는다.

    카메라가 받침대 윗면과 비슷한 높이라 윗면이 거의 안 보여 평면을 못 찾을 때 쓴다.
    그런 높이가 없으면(벽, 받침대 앞면만 있는 덩어리) 빈 결과를 돌려준다.
    """
    heights = points[:, 2]
    for level in np.arange(heights.min(), heights.max(), step):
        above = heights > level
        if np.count_nonzero(above) < 3:
            break
        extent = points[above, :2].max(axis=0) - points[above, :2].min(axis=0)
        if max(extent) <= max_object_size:
            return points[above], pixels[above]
    return points[:0], pixels[:0]


def fits(group, max_object_size, min_object_height):
    """덩어리가 물품 크기인지: 폭은 max_object_size 이하, 높이는 min_object_height 이상."""
    size = group[0].max(axis=0) - group[0].min(axis=0)
    return max(size[:2]) <= max_object_size and size[2] >= min_object_height


def fill_ratio(num_points, roi, stride=2):
    """
    후보 영역(ROI) 중 depth가 측정된 비율. depth_to_points가 stride 간격으로 점을 뽑는다.

    투명한 물체는 depth가 거의 안 나와 이 값이 낮다 (2026-12-01 투명 컵 약 17%).
    """
    area = roi[2] * roi[3]
    return min(num_points * stride * stride / area, 1.0) if area else 0.0


def grounded(blob, scene, margin=0.03, gap=0.03, min_support=20):
    """
    물체 바닥 바로 아래·주변(가로 margin, 아래 gap 안)에 받치는 면의 점이 있는지.

    투명한 컵 너머 배경 조각처럼 공중에 떠 있는 덩어리는 받치는 점이 없다.
    scene은 평면을 빼기 전 작업 영역 안의 모든 점이다.
    """
    low, high = blob.min(axis=0), blob.max(axis=0)
    near = (np.all(scene[:, :2] >= low[:2] - margin, axis=1)
            & np.all(scene[:, :2] <= high[:2] + margin, axis=1)
            & (scene[:, 2] >= low[2] - gap) & (scene[:, 2] < low[2] - 0.003))
    return int(np.count_nonzero(near)) >= min_support


def segment(points, pixels, workspace, cell=0.01, min_points=100, plane_threshold=0.01,
            max_object_size=0.15, min_object_height=0.05):
    """
    base_link 기준 점들에서 물체 덩어리 목록을 만든다.

    workspace = {'x': [min, max], 'y': [min, max], 'z': [min, max]}.
    max_object_size보다 넓은 덩어리는 받침대로 보고, 아래부터 깎아(peel_support) 그 위의 점만
    다시 나눈다. 그래도 물품이 없으면 가장 큰 수평면(윗면)을 빼고 다시 나눈다.
    다시 나눈 뒤에도 max_object_size보다 넓은 덩어리(벽, 받침대 앞면)와
    min_object_height보다 낮은 덩어리(받침대 모서리 띠 등)는 물품이 아니므로 버린다.
    반환: dict 목록 (center, size, roi=(x, y, w, h), num_points, fill, grounded)
    """
    lo = np.array([workspace['x'][0], workspace['y'][0], workspace['z'][0]])
    hi = np.array([workspace['x'][1], workspace['y'][1], workspace['z'][1]])
    inside = np.all((points >= lo) & (points <= hi), axis=1)
    scene = points[inside]
    points, pixels = remove_plane(points[inside], pixels[inside], plane_threshold)

    groups = []
    for group_points, group_pixels in cluster(points, pixels, lo, hi, cell, min_points):
        extent = group_points[:, :2].max(axis=0) - group_points[:, :2].min(axis=0)
        if max(extent) <= max_object_size:
            groups.append((group_points, group_pixels))
            continue
        # 받침대 + 물품 덩어리: 아래부터 깎아 물품 크기가 되는 높이 위만 남긴다
        peeled_points, peeled_pixels = peel_support(group_points, group_pixels, max_object_size)
        found = []
        for peeled_group in cluster(peeled_points, peeled_pixels, lo, hi, cell, min_points):
            if fits(peeled_group, max_object_size, min_object_height):
                found.append(peeled_group)
        if not found:
            # 넓은 테이블에 물품이 여럿이면 깎기로는 가장 높은 것만 남으니, 윗면 평면을 빼서 나눈다
            top_points, top_pixels = remove_plane(group_points, group_pixels, plane_threshold)
            found = cluster(top_points, top_pixels, lo, hi, cell, min_points)
        groups += found

    blobs = []
    for blob, uv in groups:
        if not fits((blob, uv), max_object_size, min_object_height):
            continue
        low, high = blob.min(axis=0), blob.max(axis=0)
        size = high - low
        u0, v0 = uv.min(axis=0)
        u1, v1 = uv.max(axis=0)
        roi = (int(u0), int(v0), int(u1 - u0 + 1), int(v1 - v0 + 1))
        blobs.append({
            'center': ((low + high) / 2).tolist(),
            'size': size.tolist(),
            'roi': roi,
            'num_points': len(blob),
            'fill': fill_ratio(len(blob), roi),
            'grounded': grounded(blob, scene),
        })
    return blobs


def clearance(points, y_abs=0.16, z_split=0.06, z_max=0.30, x_min=0.10, quantile=2):
    """
    차체 진행 경로(|y| < y_abs) 안 가장 가까운 장애물의 x를 낮은 층·높은 층으로 나눠 구한다.

    바닥(z 0.015 이하)은 빼고, 깊이 잡음에 흔들리지 않게 가장 가까운 점 대신 quantile% 분위를 쓴다.
    반환: (낮은 층 x, 높은 층 x). 점이 없으면 9.9.
    """
    corridor = points[(np.abs(points[:, 1]) < y_abs) & (points[:, 0] > x_min)
                      & (points[:, 2] > 0.015) & (points[:, 2] < z_max)]
    low = corridor[corridor[:, 2] < z_split, 0]
    high = corridor[corridor[:, 2] >= z_split, 0]
    nearest = [float(np.percentile(layer, quantile)) if len(layer) >= 20 else 9.9
               for layer in (low, high)]
    return nearest[0], nearest[1]
