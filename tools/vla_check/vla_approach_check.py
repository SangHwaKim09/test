"""
waffle_mpx의 HF VLA(waffle-hf-vla.pt)가 캔·페트병·종이팩에 접근할 수 있는지 Isaac Sim에서 확인한다.

waffle_mpx src/sim/evaluate_pick_place.py(Apache-2.0)의 장면·정책 연결을 그대로 쓰고,
20 mm 큐브 대신 프로젝트 3 에셋 물품을 하나씩 테이블에 올린다. 차체는 멈춰 두고 팔만 움직인다.

실행 (Isaac Sim Python, --show면 창을 띄운다):
  ISAAC_LAB_PYTHON=~/IsaacLab/.venv/bin/python HF_HUB_OFFLINE=1 OMNI_KIT_ACCEPT_EULA=YES \\
  ~/isaacsim6_venv/bin/python tools/vla_check/vla_approach_check.py \\
      ~/waffle_mpx/simulation/scene.usda ~/waffle_mpx/src/learning/checkpoints/waffle-hf-vla.pt \\
      results/vla_check/<이름> --show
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

ASSETS = Path(__file__).resolve().parents[2] / 'src/recycle_simulation/assets/usd/props'
WAFFLE_SRC = Path.home() / 'waffle_mpx/src'

# 물품: USD, 바닥 중심 기준 반지름·높이 [m], 지시문
ITEMS = {
    'can': ('can_slim.usda', .0265, .134, 'Pick up the can and place it on the green square.'),
    'pet': ('pet_bottle.usda', .0325, .210,
            'Pick up the plastic bottle and place it on the green square.'),
    'carton': ('paper_pack.usda', .0275, .095,
               'Pick up the paper carton and place it on the green square.'),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scene', type=Path)
parser.add_argument('checkpoint', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--items', nargs='+', choices=list(ITEMS), default=list(ITEMS))
parser.add_argument('--decisions', type=int, default=48, help='정책 결정 횟수 (0.25 s 간격)')
parser.add_argument('--show', action='store_true', help='Isaac Sim 창을 띄운다')
parser.add_argument('--hold', type=float, default=3.0, help='창에서 볼 수 있게 시행 앞뒤로 멈추는 시간 [s]')
args = parser.parse_args()
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=False)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': not args.show, 'width': 1280, 'height': 720})
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, str(WAFFLE_SRC / 'learning'))
from actions import HIGH, JOINTS, LOW  # noqa: E402

TABLE = .040                       # 평가 테이블 높이 (원본과 같음)
GOAL = np.array([.254, .008])      # 초록 목표 사각형 (원본과 같음)
PAD = .052
START = np.array([.210, .000])     # 물품을 놓는 위치 (원본 큐브 위치 근처)
PARK = np.array([-1.0, 1.0])       # 쓰지 않는 물품을 치워 두는 곳
DT = .25


def box(stage, name, xyz, size, color):
    cube = UsdGeom.Cube.Define(stage, '/World/Eval' + name)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def fingertips(fingers):
    """두 손가락 끝의 가운데 (원본 evaluate_pick_place.py와 같은 계산)."""
    out = []
    for finger in fingers:
        p, q = finger.get_world_poses()
        w, x, y, z = q.numpy()[0]
        axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
        out.append(p.numpy()[0] + .0443 * axis)
    return np.mean(out, axis=0)


def item_axis(prim):
    """물품 바닥 중심 위치와 위쪽 방향 단위벡터."""
    p, q = prim.get_world_poses()
    w, x, y, z = q.numpy()[0]
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    return p.numpy()[0].astype(float), up


def surface_gap(tip, base, up, radius, height):
    """손가락 끝에서 물품 옆면(원기둥 근사)까지 거리. 0 이하면 닿았거나 안쪽."""
    along = np.clip(np.dot(tip - base, up), 0., height)
    return float(np.linalg.norm(tip - (base + along * up)) - radius)


def predict(worker, frame_path, state, instruction):
    worker.stdin.write(json.dumps(dict(rgb=str(frame_path), state=state,
                                       instruction=instruction)) + '\n')
    worker.stdin.flush()
    response = worker.stdout.readline()
    if not response:
        raise RuntimeError('정책 프로세스가 응답 없이 종료됨')
    return np.array(json.loads(response))


def run(worker):
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(args.scene.resolve())):
        raise RuntimeError('Isaac 장면을 열 수 없음')
    stage = ctx.get_stage()
    prims = list(stage.Traverse())
    robot_root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    camera = next(p for p in prims if p.GetName() == 'sensor_color')
    UsdGeom.Camera(camera).CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    box(stage, 'Table', (.237, 0, TABLE / 2), (.158, .17, TABLE), (.38, .38, .38))
    box(stage, 'Goal', (*GOAL, TABLE + .0005), (PAD, PAD, .001), (.03, .85, .08))

    # 물품 USD를 모두 불러와 치워 두고, 시행마다 하나만 테이블에 올린다
    paths = {}
    for index, name in enumerate(args.items):
        prim = stage.DefinePrim(f'/World/Item_{name}', 'Xform')
        prim.GetReferences().AddReference(str(ASSETS / ITEMS[name][0]))
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(PARK[0], PARK[1] + .3 * index, 0))
        paths[name] = str(prim.GetPath())

    product = rep.create.render_product(str(camera.GetPath()), (640, 480))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach(product)
    clock = omni.timeline.get_timeline_interface()
    clock.set_target_framerate(60)
    clock.play()

    def advance(seconds):
        end = clock.get_current_time() + seconds
        for _ in range(math.ceil(seconds * 240) + 120):
            app.update()
            if clock.get_current_time() >= end - 1e-6:
                return
        raise RuntimeError('물리 시계가 진행되지 않음')

    def hold():
        # 창에서 볼 수 있게 실제 시간으로 잠시 멈춘다 (물리는 계속 돈다)
        end = time.time() + (args.hold if args.show else 0)
        while time.time() < end:
            app.update()

    advance(.5)
    body = Articulation(str(robot_root.GetPath()))
    fingers = [RigidPrim(str(next(p for p in prims if p.GetName() == f'gripper_{s}_link'
                                  and p.HasAPI(UsdPhysics.RigidBodyAPI)).GetPath()))
               for s in ('left', 'right')]
    items = {name: RigidPrim(path) for name, path in paths.items()}
    controls = body.get_dof_indices(JOINTS)
    wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
    home_p, home_q = [v.numpy().copy() for v in body.get_world_poses()]
    home = np.zeros_like(body.get_dof_positions().numpy())
    frame_path = args.output / 'observation.png'
    if json.loads(worker.stdout.readline()) != {'ready': True}:
        raise RuntimeError('정책 초기화 실패')

    results = []
    for name in args.items:
        _, radius, height, instruction = ITEMS[name]
        trial = args.output / name
        trial.mkdir()
        body.set_world_poses(home_p, home_q)
        body.set_velocities([0.] * 3, [0.] * 3)
        body.set_dof_positions(home)
        body.set_dof_velocities(home)
        body.set_dof_position_targets([0.] * 5, dof_indices=controls)
        body.set_dof_velocity_targets([0., 0.], dof_indices=wheels)
        for index, (other, prim) in enumerate(items.items()):
            xy = START if other == name else PARK + [0, .3 * index]
            prim.set_world_poses([float(xy[0]), float(xy[1]), TABLE + .001 if other == name else 0.],
                                 [1., 0., 0., 0.])
            prim.set_velocities([0.] * 3, [0.] * 3)
        advance(.5)
        print(f'VLA_CHECK start {name}: "{instruction}"', flush=True)
        hold()

        base0, _ = item_axis(items[name])
        gaps, lift, trace = [], 0., []
        for step in range(args.decisions):
            image = Image.fromarray(np.asarray(rgb.get_data())[:, :, :3])
            image.save(frame_path)
            if step == 0:
                image.save(trial / 'start.png')
            q = body.get_dof_positions(dof_indices=controls).numpy()[0]
            linear, angular = body.get_velocities()
            state = [float(linear.numpy()[0, 0]), float(angular.numpy()[0, 2]), *q.tolist()]
            action = predict(worker, frame_path, state, instruction)
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError('정책 출력이 7개 유한값이 아님')
            # 원본과 같이 차체 명령은 버리고, 관절 변화량을 한 결정당 한도로 자른다
            limit = np.array([.35] * 4 + [.012]) * DT
            target = q + np.clip(np.clip(action, LOW, HIGH)[2:] - q, -limit, limit)
            body.set_dof_position_targets(target.tolist(), dof_indices=controls)
            advance(DT)
            tip = fingertips(fingers)
            base, up = item_axis(items[name])
            gap = surface_gap(tip, base, up, radius, height)
            gaps.append(gap)
            lift = max(lift, float(base[2] - base0[2]))
            trace.append(dict(step=step, gap_m=gap, tip=tip.tolist(), item=base.tolist(),
                              action=action.tolist(), applied=target.tolist()))
        Image.fromarray(np.asarray(rgb.get_data())[:, :, :3]).save(trial / 'end.png')
        base, up = item_axis(items[name])
        result = dict(
            item=name, instruction=instruction,
            start_gap_m=round(gaps[0], 4),  # 첫 결정 직후 거리 (처음부터 가까우면 접근 판정이 무의미)
            min_gap_m=round(min(gaps), 4),
            first_within_2cm_step=next((i for i, g in enumerate(gaps) if g <= .02), None),
            moved_xy_m=round(float(np.linalg.norm(base[:2] - base0[:2])), 4),
            tilt_deg=round(math.degrees(math.acos(np.clip(up[2], -1, 1))), 1),
            max_lift_m=round(lift, 4))
        # 2 cm 안으로 들어왔고, 처음보다 2 cm 이상 가까워졌을 때만 접근으로 본다
        result['approached'] = (result['min_gap_m'] <= .02
                                and result['start_gap_m'] - result['min_gap_m'] >= .02)
        result['knocked_over'] = result['tilt_deg'] > 30
        results.append(result)
        (trial / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        (trial / 'trace.jsonl').write_text('\n'.join(json.dumps(t) for t in trace) + '\n')
        print('VLA_CHECK', json.dumps(result, ensure_ascii=False), flush=True)
        hold()
    (args.output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))


try:
    env = os.environ.copy()
    # Kit이 바꾼 Python 경로를 정책 프로세스에 넘기지 않는다 (원본과 같음)
    env['PYTHONPATH'] = env.get('WAFFLE_LEARNING_DEPS', str(WAFFLE_SRC.parent / '.learning-deps'))
    env.pop('PYTHONHOME', None)
    env['LD_LIBRARY_PATH'] = env.get('WAFFLE_WORKER_LD_LIBRARY_PATH', '')
    python = env.get('ISAAC_LAB_PYTHON', str(Path.home() / 'IsaacLab/.venv/bin/python'))
    command = [python, str(WAFFLE_SRC / 'learning/pick_place_worker.py'),
               str(args.checkpoint.resolve())]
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
