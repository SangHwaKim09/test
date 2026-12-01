"""
팔 자세별 차체 앞뒤 기울기(pitch)를 잰다. --fix면 robot_fix.fix_robot(질량 중심 + 볼 캐스터)을 적용한다.

  ~/isaacsim6_venv/bin/python tools/vla_train/tilt_check.py ~/waffle_mpx/simulation/scene.usda [--fix]
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scene', type=Path)
parser.add_argument('--fix', action='store_true')
parser.add_argument('--only', choices=['com', 'casters'],
                    help='--fix 대신 한 가지 보정만 적용 (원인 가리기용)')
parser.add_argument('--idle', type=float, default=0., help='마지막에 이 시간[s] 동안 정지 명령으로 밀림 측정')
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True})
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/recycle_simulation/isaac'))
from robot_fix import correct_base_com, fix_robot, replace_casters  # noqa: E402

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']
POSES = {
    '관절 0 (기본)': [0, 0, 0, 0],
    '준비 자세': [0, -.76, .073, .688],
    '접근 끝 (캔)': [0, .66, .49, -1.16],
    '앞으로 최대 수평': [0, 1.4, -.94, -.25],
}

ctx = omni.usd.get_context()
ctx.open_stage(str(args.scene.resolve()))
stage = ctx.get_stage()
prims = list(stage.Traverse())
root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
base = next(p for p in prims
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() == 'base_footprint')
if args.only == 'com':
    print('TILT 보정: 질량 중심만', correct_base_com(stage, str(base.GetPath())))
elif args.only == 'casters':
    print('TILT 보정: 볼 캐스터만', replace_casters(stage, str(base.GetPath())))
elif args.fix:
    print('TILT 로봇 보정:', fix_robot(stage, str(base.GetPath())))
# 관절 추종을 approach_sim.py와 같게
for joint in prims:
    if joint.IsA(UsdPhysics.RevoluteJoint) and joint.GetName() in JOINTS:
        drive = UsdPhysics.DriveAPI.Apply(joint, 'angular')
        drive.CreateStiffnessAttr(1.75)
        drive.CreateDampingAttr(.085)
clock = omni.timeline.get_timeline_interface()
clock.set_target_framerate(60)
clock.play()
for _ in range(30):
    app.update()
body = Articulation(str(root.GetPath()))
arm = body.get_dof_indices(JOINTS)


def pitch_deg():
    w, x, y, z = body.get_world_poses()[1].numpy()[0]
    # 차체 x축의 앞쪽이 아래로 내려가면 + (앞으로 숙임)
    forward_z = 2 * (x * z - w * y)
    return math.degrees(math.asin(np.clip(-forward_z, -1, 1)))


def yaw_deg(q):
    # q = (w, x, y, z), 바닥 위에서 z축 회전만 있다고 보고 방향각을 구한다
    return math.degrees(2 * math.atan2(q[3], q[0]))


for name, values in POSES.items():
    body.set_dof_position_targets(values, dof_indices=arm)
    angles = []
    for _ in range(240):  # 4초
        app.update()
        angles.append(pitch_deg())
    print(f"TILT {name:12s} 앞으로 숙임: 끝 {angles[-1]:+.1f}°, 최대 {max(angles):+.1f}°", flush=True)

# 주행 시험: 팔은 준비 자세, 전진 3초 → 제자리 회전 3초 (바퀴 속도 목표 [rad/s])
wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
body.set_dof_position_targets(POSES['준비 자세'], dof_indices=arm)
for label, speeds in (('전진', [5., 5.]), ('제자리 회전', [-5., 5.])):
    start_p, start_q = [v.numpy()[0].copy() for v in body.get_world_poses()]
    pitches, heights = [], []
    for _ in range(180):  # 3초
        body.set_dof_velocity_targets(speeds, dof_indices=wheels)
        app.update()
        pitches.append(pitch_deg())
        heights.append(float(body.get_world_poses()[0].numpy()[0][2]))
    end_p, end_q = [v.numpy()[0] for v in body.get_world_poses()]
    moved_cm = np.linalg.norm(end_p[:2] - start_p[:2]) * 100
    turned = (yaw_deg(end_q) - yaw_deg(start_q) + 180) % 360 - 180  # -180~180°로 맞춤
    print(f'TILT {label:8s} 이동 {moved_cm:5.1f} cm, '
          f'회전 {turned:+6.1f}°, 기울기 {min(pitches):+.1f}~{max(pitches):+.1f}°, '
          f'차체 높이 {min(heights) * 1000:.1f}~{max(heights) * 1000:.1f} mm', flush=True)
body.set_dof_velocity_targets([0., 0.], dof_indices=wheels)

if args.idle:
    # 정지 명령(바퀴 속도 0)만 주고 차체가 밀리는지, 바퀴가 도는지 잰다
    for _ in range(60):
        app.update()
    start_p = body.get_world_poses()[0].numpy()[0].copy()
    start_w = body.get_dof_positions(dof_indices=wheels).numpy()[0].copy()
    peak = 0.
    for _ in range(int(args.idle * 60)):
        body.set_dof_velocity_targets([0., 0.], dof_indices=wheels)
        app.update()
        peak = max(peak, float(np.abs(body.get_dof_velocities(dof_indices=wheels).numpy()[0]).max()))
    end_p = body.get_world_poses()[0].numpy()[0]
    end_w = body.get_dof_positions(dof_indices=wheels).numpy()[0]
    turned = np.degrees(end_w - start_w)
    moved_mm = np.linalg.norm(end_p[:2] - start_p[:2]) * 1000
    print(f'TILT 정지 {args.idle:.0f}초: 차체 이동 {moved_mm:.2f} mm, 바퀴 회전 L {turned[0]:+.2f}° '
          f'R {turned[1]:+.2f}°, 바퀴 속도 최대 {peak:.3f} rad/s', flush=True)
app.close()
