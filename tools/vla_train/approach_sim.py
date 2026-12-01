"""
Isaac Sim에서 받침대 위 물품(캔·페트병·종이팩)에 접근하는 시연을 만들거나, 학습한 정책을 평가한다.

  --controller teacher : 역기구학 교사로 시연 생성 (학습 데이터)
  --controller adapter : 학습한 접근 정책 평가 (시작 영상 + depth 분할 위치 + 지시문만 사용)

장면은 waffle_mpx simulation/scene.usda, 물품은 project3 발제 에셋. 차체는 멈추고 팔만 움직인다.
waffle_mpx src/sim/evaluate_pick_place.py(Apache-2.0)의 장면 초기화·정책 연결 방식을 따른다.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ASSETS = PROJECT / 'src/recycle_simulation/assets/usd/props'
WAFFLE_SRC = Path.home() / 'waffle_mpx/src'
ITEM_USD = {'can': 'can_slim.usda', 'pet': 'pet_bottle.usda', 'carton': 'paper_pack.usda'}
INSTRUCTION = {'can': 'Approach the can.', 'pet': 'Approach the plastic bottle.',
               'carton': 'Approach the paper carton.'}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scene', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--controller', choices=['teacher', 'adapter'], default='teacher')
parser.add_argument('--adapter', type=Path, help='train_adapter.py가 만든 .npz')
parser.add_argument('--parent-vla', type=Path, help='waffle-hf-vla.pt (특징 추출용)')
parser.add_argument('--items', nargs='+', choices=list(ITEM_USD), default=list(ITEM_USD))
parser.add_argument('--layouts', type=int, default=8)
parser.add_argument('--seed', type=int, default=73)
parser.add_argument('--decisions', type=int, default=40)
parser.add_argument('--show', action='store_true')
parser.add_argument('--hold', type=float, default=2.0)
parser.add_argument('--stand-x', type=float, default=.27,
                    help='받침대 중심의 로봇 앞 거리 [m] (작을수록 로봇이 받침대에 붙어 선다)')
parser.add_argument('--ready', type=float, nargs=4, default=[0., -.76, .073, .688],
                    metavar=('J1', 'J2', 'J3', 'J4'),
                    help='시행 시작 팔 자세 [rad]. 기본: 손끝 (0.10, 0, 0.30) 수평, 물품 뒤쪽 위')
parser.add_argument('--video', action='store_true',
                    help='옆에서 본 관찰 카메라 + 로봇 카메라를 output/video.mp4로 저장')
args = parser.parse_args()
if args.controller == 'adapter' and not (args.adapter and args.parent_vla):
    parser.error('--controller adapter에는 --adapter와 --parent-vla가 필요')
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=False)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': not args.show, 'width': 1280, 'height': 720})
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WAFFLE_SRC / 'learning'))
sys.path.insert(0, str(PROJECT / 'src/recycle_perception'))
sys.path.insert(0, str(PROJECT / 'src/recycle_simulation/isaac'))
from actions import HIGH, JOINTS, LOW  # noqa: E402
from recycle_perception.segmentation import cluster  # noqa: E402
from robot_fix import fix_robot  # noqa: E402
from teacher import ITEM_GEOMETRY, pregrasp_point, shoulder_from_tip, Teacher  # noqa: E402

STAND = np.array([args.stand_x, 0.])  # 받침대 중심 (로봇 앞)
STAND_SIZE, STAND_HEIGHT = .205, .070
PARK = np.array([-1.0, 1.0])
DT = .25
# 결정 한 번에 관절이 움직일 수 있는 최대량 (팔 4개 [rad], 그리퍼 [m])
MAX_STEP = np.array([.35] * 4 + [.012]) * DT
# depth 분할 영역 (월드 좌표, 로봇 앞쪽)
WORKSPACE = {'x': [.15, .60], 'y': [-.30, .30], 'z': [-.05, .40]}


def fingertips(fingers):
    out = []
    for finger in fingers:
        p, q = finger.get_world_poses()
        w, x, y, z = q.numpy()[0]
        axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
        out.append(p.numpy()[0] + .0443 * axis)
    return np.mean(out, axis=0)


def pose_of(prim):
    p, q = prim.get_world_poses()
    return p.numpy()[0].astype(float), q.numpy()[0].astype(float)


def tilt_deg(q):
    w, x, y, _ = q
    return math.degrees(math.acos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def matrix_of(position, quaternion):
    """위치·쿼터니언(w,x,y,z)을 행벡터 규약 4x4 행렬로 (p_world = p_local @ M)."""
    w, x, y, z = quaternion
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.T
    matrix[3, :3] = position
    return matrix


def perceive(depth, focal, camera_local, base_pose):
    """depth 분할로 물품 덩어리를 찾아 월드 좌표 중심을 돌려준다 (못 찾으면 None)."""
    v, u = np.mgrid[0:480:2, 0:640:2]
    z = depth[::2, ::2]
    ok = np.isfinite(z) & (z > .05) & (z < 2.)
    u, v, z = u[ok], v[ok], z[ok]
    # 광학 좌표(x 오른쪽, y 아래, z 앞) → USD 카메라 좌표(x 오른쪽, y 위, -z 앞)
    optical = np.stack([(u - 320) * z / focal, -(v - 240) * z / focal, -z, np.ones_like(z)], 1)
    world = optical @ camera_local @ matrix_of(*base_pose)
    # 카메라가 받침대 윗면보다 낮아 윗면·바닥이 거의 안 보인다. 미션 명세의 받침대 높이(70 mm)
    # 위의 점만 남겨 물품으로 묶는다 (시뮬 정답 좌표는 쓰지 않는다)
    lo = np.array([WORKSPACE['x'][0], WORKSPACE['y'][0], STAND_HEIGHT + .005])
    hi = np.array([WORKSPACE['x'][1], WORKSPACE['y'][1], WORKSPACE['z'][1]])
    points, pixels = world[:, :3], np.stack([u, v], 1)
    inside = np.all((points >= lo) & (points <= hi), axis=1)
    groups = cluster(points[inside], pixels[inside], lo, hi, cell=.01, min_points=100)
    if not groups:
        return None, 0
    best, _ = max(groups, key=lambda g: len(g[0]))
    return (best.min(axis=0) + best.max(axis=0)) / 2, len(groups)


class Recorder:
    """옆에서 받침대를 내려다보는 관찰 카메라로 영상을 만든다 (오른쪽 아래에 로봇 D435 화면)."""

    def __init__(self, stage, robot_rgb, folder):
        camera = UsdGeom.Camera.Define(stage, '/World/VideoCamera')
        camera.CreateFocalLengthAttr(16.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        eye, target = Gf.Vec3d(.32, .62, .42), Gf.Vec3d(.24, 0., .12)
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
        product = rep.create.render_product(str(camera.GetPath()), (960, 540))
        self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        self.rgb.attach(product)
        self.robot_rgb = robot_rgb
        self.folder = folder
        self.folder.mkdir()
        self.count = 0
        self.updates = 0
        self.label = ''
        try:
            self.font = ImageFont.truetype('DejaVuSans.ttf', 24)
        except OSError:
            self.font = ImageFont.load_default()

    def grab(self):
        view = np.asarray(self.rgb.get_data())
        robot = np.asarray(self.robot_rgb.get_data())
        if view.ndim != 3 or robot.ndim != 3:
            return
        frame = Image.fromarray(view[:, :, :3])
        frame.paste(Image.fromarray(robot[:, :, :3]).resize((256, 192)), (960 - 266, 540 - 202))
        draw = ImageDraw.Draw(frame)
        draw.text((960 - 266, 540 - 228), 'robot D435', fill=(255, 255, 255), font=self.font)
        for line, text in enumerate(self.label.split('\n')):
            draw.text((16, 12 + 30 * line), text, fill=(255, 255, 0), font=self.font)
        frame.save(self.folder / f'{self.count:05d}.jpg', quality=88)
        self.count += 1

    def tick(self):
        # 타임라인 60 fps 중 3번에 한 번 = 영상 20 fps
        self.updates += 1
        if self.updates % 3 == 0:
            self.grab()

    def still(self, frames):
        for _ in range(frames):
            self.grab()

    def finish(self, path):
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '20',
                        '-i', str(self.folder / '%05d.jpg'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', str(path)], check=True)
        for frame in self.folder.glob('*.jpg'):
            frame.unlink()
        self.folder.rmdir()


def run(worker):
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(args.scene.resolve())):
        raise RuntimeError('Isaac 장면을 열 수 없음')
    stage = ctx.get_stage()
    prims = list(stage.Traverse())
    robot_root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    # URDF와 실물의 차이 보정: 차체 질량 중심, 볼 캐스터 (robot_fix.py 참고)
    base_path = next(p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)
                     and p.GetName() == 'base_footprint').GetPath()
    print('로봇 보정:', fix_robot(stage, str(base_path)), flush=True)
    camera = next(p for p in prims if p.GetName() == 'sensor_color')
    UsdGeom.Camera(camera).CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    focal = float(UsdGeom.Camera(camera).GetFocalLengthAttr().Get()) * 640 / 20
    camera_local = np.array(UsdGeom.Xformable(camera).GetLocalTransformation(Usd.TimeCode.Default()))

    stand = UsdGeom.Cube.Define(stage, '/World/EvalStand')
    stand.CreateSizeAttr(1.)
    stand.AddTranslateOp().Set(Gf.Vec3d(STAND[0], STAND[1], STAND_HEIGHT / 2))
    stand.AddScaleOp().Set(Gf.Vec3f(STAND_SIZE, STAND_SIZE, STAND_HEIGHT))
    stand.CreateDisplayColorAttr([Gf.Vec3f(.9, .9, .88)])
    UsdPhysics.CollisionAPI.Apply(stand.GetPrim())
    item_paths = {}
    for index, name in enumerate(args.items):
        prim = stage.DefinePrim(f'/World/Item_{name}', 'Xform')
        prim.GetReferences().AddReference(str(ASSETS / ITEM_USD[name]))
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(PARK[0], PARK[1] + .3 * index, 0))
        item_paths[name] = str(prim.GetPath())
    # 원본 교사 시연과 같은 팔·그리퍼 구동 강성 (관절 추종을 맞춘다)
    for joint in prims:
        if joint.IsA(UsdPhysics.RevoluteJoint) and joint.GetName() in JOINTS[:4]:
            drive = UsdPhysics.DriveAPI.Apply(joint, 'angular')
            drive.CreateStiffnessAttr(1.75)
            drive.CreateDampingAttr(.085)
        if (joint.GetName() in ('gripper_left_joint', 'gripper_right_joint')
                and joint.IsA(UsdPhysics.PrismaticJoint)):
            drive = UsdPhysics.DriveAPI.Apply(joint, 'linear')
            drive.CreateStiffnessAttr(1200.)
            drive.CreateDampingAttr(12.)

    product = rep.create.render_product(str(camera.GetPath()), (640, 480))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach(product)
    depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
    depth.attach(product)
    recorder = Recorder(stage, rgb, args.output / 'frames') if args.video else None
    clock = omni.timeline.get_timeline_interface()
    clock.set_target_framerate(60)
    clock.play()

    def advance(seconds):
        end = clock.get_current_time() + seconds
        for _ in range(math.ceil(seconds * 240) + 120):
            app.update()
            if recorder:
                recorder.tick()
            if clock.get_current_time() >= end - 1e-6:
                return
        raise RuntimeError('물리 시계가 진행되지 않음')

    def hold():
        end = time.time() + (args.hold if args.show else 0)
        while time.time() < end:
            app.update()

    advance(.5)
    body = Articulation(str(robot_root.GetPath()))
    fingers = [RigidPrim(str(next(p for p in prims if p.GetName() == f'gripper_{s}_link'
                                  and p.HasAPI(UsdPhysics.RigidBodyAPI)).GetPath()))
               for s in ('left', 'right')]
    items = {name: RigidPrim(path) for name, path in item_paths.items()}
    controls = body.get_dof_indices(JOINTS)
    right = body.get_dof_indices('gripper_right_joint')
    wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
    home_p, home_q = [v.numpy().copy() for v in body.get_world_poses()]
    # 시작 자세: 팔은 준비 자세(물품과 겹치지 않게 뒤쪽 위), 그리퍼·바퀴는 0
    home = np.zeros_like(body.get_dof_positions().numpy())
    for joint, value in zip(JOINTS[:4], args.ready):
        home[0, body.dof_names.index(joint)] = value
    if worker and json.loads(worker.stdout.readline()) != {'ready': True}:
        raise RuntimeError('정책 초기화 실패')

    rng = np.random.default_rng(args.seed)
    results = []
    for layout in range(args.layouts):
        for name in args.items:
            radius = ITEM_GEOMETRY[name][0]
            limit = STAND_SIZE / 2 - radius - .010
            xy = STAND + rng.uniform(-limit, limit, 2)
            yaw = rng.uniform(-math.pi, math.pi)
            trial = args.output / f'{layout:02d}-{name}'
            trial.mkdir()

            body.set_world_poses(home_p, home_q)
            body.set_velocities([0.] * 3, [0.] * 3)
            body.set_dof_positions(home)
            body.set_dof_velocities(home)
            body.set_dof_position_targets([*args.ready, 0.], dof_indices=controls)
            body.set_dof_velocity_targets([0., 0.], dof_indices=wheels)
            for index, (other, prim) in enumerate(items.items()):
                if other == name:
                    position = [float(xy[0]), float(xy[1]), STAND_HEIGHT + .001]
                    quaternion = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
                else:
                    position = [float(PARK[0]), float(PARK[1] + .3 * index), 0.]
                    quaternion = [1., 0., 0., 0.]
                prim.set_world_poses(position, quaternion)
                prim.set_velocities([0.] * 3, [0.] * 3)
            advance(.8)
            item_base0, item_q0 = pose_of(items[name])

            # 시작 관측: RGB 저장, depth 분할로 물품 위치 추정 (시뮬 정답 좌표는 정책에 주지 않는다)
            image = Image.fromarray(np.asarray(rgb.get_data())[:, :, :3])
            image.save(trial / 'start.png')
            # 카메라는 base_footprint 아래에 있고, 관절체 루트 자세 = base_footprint 자세
            perceived, blob_count = perceive(np.asarray(depth.get_data()), focal, camera_local,
                                             pose_of(body))
            q = body.get_dof_positions(dof_indices=controls).numpy()[0]
            linear, angular = body.get_velocities()
            state = [float(linear.numpy()[0, 0]), float(angular.numpy()[0, 2]), *q.tolist()]
            tip0 = fingertips(fingers)
            goal = pregrasp_point(shoulder_from_tip(tip0, q), item_base0, name)
            print(f'APPROACH start {trial.name}: item {np.round(item_base0, 3).tolist()} '
                  f'perceived {None if perceived is None else np.round(perceived, 3).tolist()}',
                  flush=True)
            if recorder:
                recorder.label = f'{trial.name}  [{args.controller}]  "{INSTRUCTION[name]}"'
                recorder.still(20)
            hold()

            teacher = Teacher(name, item_base0, args.decisions)
            plan = None
            if args.controller == 'adapter':
                if perceived is None:
                    plan = np.tile(np.r_[0., 0., q], (args.decisions, 1))  # 못 찾으면 움직이지 않음
                else:
                    worker.stdin.write(json.dumps(dict(
                        rgb=str(trial / 'start.png'), instruction=INSTRUCTION[name], state=state,
                        perceived=perceived.tolist())) + '\n')
                    worker.stdin.flush()
                    plan = np.array(json.loads(worker.stdout.readline()))
            trace = []
            for step in range(args.decisions):
                q = body.get_dof_positions(dof_indices=controls).numpy()[0]
                tip = fingertips(fingers)
                action = teacher(step, tip, q) if plan is None else plan[step]
                wanted = np.clip(action, LOW, HIGH)[2:]
                target = q + np.clip(wanted - q, -MAX_STEP, MAX_STEP)
                body.set_dof_position_targets(target.tolist(), dof_indices=controls)
                body.set_dof_position_targets([target[-1]], dof_indices=right)
                advance(DT)
                trace.append(dict(step=step, state=[0., 0., *q.tolist()], action=action.tolist(),
                                  tip=fingertips(fingers).tolist()))

            tip = fingertips(fingers)
            item_base, item_q = pose_of(items[name])
            perceived_list = None if perceived is None else perceived.tolist()
            result = dict(
                layout=layout, item=name, instruction=INSTRUCTION[name], yaw=yaw,
                item_start=item_base0.tolist(), perceived=perceived_list,
                blob_count=blob_count, goal=goal.tolist(), final_tip=tip.tolist(),
                error_m=round(float(np.linalg.norm(tip - goal)), 4),
                item_moved_m=round(float(np.linalg.norm(item_base[:2] - item_base0[:2])), 4),
                tilt_deg=round(tilt_deg(item_q), 1))
            result['success'] = bool(result['error_m'] <= .02 and result['item_moved_m'] <= .01
                                     and result['tilt_deg'] <= 10)
            results.append(result)
            (trial / 'trace.jsonl').write_text('\n'.join(json.dumps(t) for t in trace) + '\n')
            (trial / 'result.json').write_text(json.dumps(result, indent=2))
            Image.fromarray(np.asarray(rgb.get_data())[:, :, :3]).save(trial / 'end.png')
            print('APPROACH', trial.name, 'success' if result['success'] else 'fail',
                  f"error {result['error_m']:.3f} m, moved {result['item_moved_m']:.3f} m, "
                  f"tilt {result['tilt_deg']} deg", flush=True)
            if recorder:
                verdict = 'SUCCESS' if result['success'] else 'FAIL'
                recorder.label += (f"\n{verdict}: error {result['error_m'] * 100:.1f} cm, "
                                   f"moved {result['item_moved_m'] * 100:.1f} cm, "
                                   f"tilt {result['tilt_deg']} deg")
                recorder.still(40)
            hold()
    count = sum(r['success'] for r in results)
    report = dict(controller=args.controller, seed=args.seed, decisions=args.decisions,
                  trials=len(results), successes=count, results=results)
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('APPROACH_RESULT', count, '/', len(results), flush=True)
    if recorder:
        recorder.finish(args.output / 'video.mp4')
        print('APPROACH_VIDEO', args.output / 'video.mp4', flush=True)


try:
    if args.controller == 'teacher':
        run(None)
    else:
        env = os.environ.copy()
        env.pop('PYTHONHOME', None)
        env['PYTHONPATH'] = ''
        env['LD_LIBRARY_PATH'] = env.get('WAFFLE_WORKER_LD_LIBRARY_PATH', '')
        python = env.get('ISAAC_LAB_PYTHON', str(Path.home() / 'IsaacLab/.venv/bin/python'))
        command = [python, str(HERE / 'adapter_worker.py'), str(args.adapter.resolve()),
                   str(args.parent_vla.resolve())]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env=env) as worker:
            try:
                run(worker)
            finally:
                worker.stdin.close()
                worker.terminate()
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
