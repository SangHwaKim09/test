"""
Isaac Sim 6.1에서 프로젝트 3 공통 맵과 Waffle MPX를 띄우고 ROS 토픽을 연결한다.

Isaac Sim의 Python(~/isaacsim6_venv/bin/python)으로 실행한다. 로봇 USD와 ROS 브리지(RosIO)는
~/waffle_mpx 저장소의 것을 그대로 쓰므로, 토픽 이름은 실물과 같다.
fixed_transform, camera_reader, bind_contacts는 waffle_mpx src/sim/scene.py(Apache-2.0)에서 가져왔다.
맵·물품 USD는 assets/ (발제 에셋 묶음 project3_isaac_assets, assets/README.md 참고).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

WAFFLE_SIM = Path.home() / 'waffle_mpx/simulation'
ASSETS = Path(__file__).resolve().parent.parent / 'assets'
parser = argparse.ArgumentParser()
parser.add_argument('--layout', type=Path, default=ASSETS / 'usd/project3_layout.usda')
parser.add_argument('--round', type=Path, help='draw_round.py가 만든 회차 json (없으면 기본 배치)')
parser.add_argument('--obstacle', choices=['none', 'bypass', 'blocking'], default='none')
parser.add_argument('--start', type=float, nargs=3, default=[0.55, 0.55, 0.0],
                    metavar=('X', 'Y', 'YAW_DEG'), help='로봇 시작 자세 (맵 좌표, 기본: 시작 구역)')
parser.add_argument('--waffle-src', type=Path, default=Path.home() / 'waffle_mpx/src')
parser.add_argument('--robot-usd', type=Path, default=WAFFLE_SIM / 'waffle.usda')
parser.add_argument('--urdf', type=Path, default=WAFFLE_SIM / 'waffle.urdf')
parser.add_argument('--headless', action='store_true')
parser.add_argument('--no-panel', action='store_true')
parser.add_argument('--steps', type=int, default=0, help='이 프레임 수 뒤 종료 (0이면 계속)')
args = parser.parse_args()
# sim.launch.py가 이 줄을 보고 컨트롤러를 띄운다 (/clock이 나온 뒤)
READY = 'RECYCLE_SCENE_READY'

from isaacsim import SimulationApp  # noqa: E402

# Isaac 모듈은 SimulationApp을 만든 뒤에만 import할 수 있다
app = SimulationApp({'headless': args.headless})
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

sys.path.insert(0, str(args.waffle_src / 'sim'))
from robot_fix import fix_robot  # noqa: E402
from ros_io import RosIO  # noqa: E402


def fixed_transform(frame):
    joints = {j.find('child').get('link'): j for j in ET.parse(args.urdf).findall('joint')}
    matrix = Gf.Matrix4d(1)
    while frame in joints:
        joint = joints[frame]
        assert joint.get('type') == 'fixed'
        origin = joint.find('origin')
        xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()]
        r, p, y = [math.degrees(float(v)) for v in origin.get('rpy', '0 0 0').split()]
        transform = Gf.Matrix4d(1)
        transform.SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), r) * Gf.Rotation(Gf.Vec3d.YAxis(), p)
                            * Gf.Rotation(Gf.Vec3d.ZAxis(), y))
        transform.SetTranslateOnly(Gf.Vec3d(*xyz))
        matrix *= transform
        frame = joint.find('parent').get('link')
    return matrix


def contact_material(stage, name, friction, combine):
    material = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/' + name)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction)
    physics.CreateDynamicFrictionAttr(friction)
    physics.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return material


def bind_contacts(stage, prims, base):
    # 바퀴는 마찰을 주고, 바닥에 끌리는 캐스터 상자는 마찰을 없앤다
    tire = contact_material(stage, 'tire', 1., 'max')
    caster = contact_material(stage, 'caster', 0., 'min')
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide]
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        parent = prim.GetParent()
        if parent.GetName().startswith('wheel_'):
            material = tire
        elif (str(parent.GetPath()) == base
              and bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()[2] < .01):
            material = caster
        else:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, 'physics')


def camera_reader(stage, base, stream):
    frame = f'camera_{stream}_optical_frame'
    cam = UsdGeom.Camera.Define(stage, base + '/sensor_' + stream)
    # USD 카메라는 -Z를 보고 +Y가 위, ROS 광학 좌표는 +Z 앞, +Y 아래
    flip = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), 180))
    cam.AddTransformOp().Set(flip * fixed_transform(frame))
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.0))
    cam.CreateHorizontalApertureAttr(20.0)
    cam.CreateVerticalApertureAttr(15.0)
    cam.CreateFocalLengthAttr(14.3 if stream == 'color' else 10.5)
    product = rep.create.render_product(str(cam.GetPath()), (640, 480))
    kind = 'distance_to_image_plane' if stream == 'depth' else 'rgb'
    annotator = rep.AnnotatorRegistry.get_annotator(kind)
    annotator.attach(product)
    return product, annotator, float(cam.GetFocalLengthAttr().Get()) * 640 / 20


# 회차 json의 물품 이름 → 레이아웃의 물품 프림 (project3_layout.usda와 같은 순서)
ITEM_PRIMS = {'can_slim': 'Item1', 'pet_bottle': 'Item2', 'paper_pack': 'Item3'}


def place_round(stage, round_file):
    """draw_round.py가 만든 회차 json대로 물품 3개의 위치와 방향을 바꾼다."""
    plan = json.loads(round_file.read_text())
    for item in plan['items']:
        prim = stage.GetPrimAtPath(f"/World/Project3/Items/{ITEM_PRIMS[item['item']]}")
        prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(item['x_m'], item['y_m'], 0.0705))
        prim.GetAttribute('xformOp:rotateZ').Set(item['yaw_deg'])
    print(f"회차 배치: {round_file.name} (seed {plan['seed']})", flush=True)


def build_stage():
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, '/World/Physics')
    UsdLux.DomeLight.Define(stage, '/World/DomeLight').CreateIntensityAttr(800)
    sun = UsdLux.DistantLight.Define(stage, '/World/SunLight')
    sun.CreateIntensityAttr(1500)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 0))

    # 공통 맵 + 받침대 + 수거함 + 물품 (발제 에셋, 원점 = 왼쪽 아래 외벽 기둥)
    arena = stage.DefinePrim('/World/Project3', 'Xform')
    arena.GetReferences().AddReference(str(args.layout.resolve()))
    obstacles = stage.GetPrimAtPath('/World/Project3/Obstacles')
    obstacles.GetVariantSets().GetVariantSet('obstacle').SetVariantSelection(args.obstacle)
    if args.round:
        place_round(stage, args.round)

    # 로봇: waffle_mpx가 만든 USD를 참조하고 시작 자세로 옮긴다
    robot = UsdGeom.Xform.Define(stage, '/World/Robot')
    x, y, yaw_deg = args.start
    robot.AddTranslateOp().Set(Gf.Vec3d(x, y, 0))
    robot.AddRotateZOp().Set(yaw_deg)
    robot.GetPrim().GetReferences().AddReference(str(args.robot_usd.resolve()))
    return stage, list(Usd.PrimRange(robot.GetPrim()))


def main():
    stage, prims = build_stage()
    root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    base = str(next(p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)
                    and p.GetName() == 'base_footprint').GetPath())
    # URDF와 실물의 차이 보정: 차체 질량 중심, 볼 캐스터 (robot_fix.py 참고)
    print('로봇 보정:', fix_robot(stage, base), flush=True)
    bind_contacts(stage, prims, base)

    cameras = {s: camera_reader(stage, base, s) for s in ('color', 'depth')}
    color_product, _, f = cameras['color']
    aligned = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
    aligned.attach(color_product)
    cameras['aligned_depth_to_color'] = (color_product, aligned, f)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(5):
        app.update()
    body = Articulation(str(root.GetPath()))
    bridge = RosIO(body, cameras, fixed_transform('base_scan'), robot_path='/World/Robot')
    print(READY, flush=True)
    panel = None
    if not (args.headless or args.no_panel):
        from jog_panel import JogPanel
        panel = JogPanel(body, bridge)

    count = 0
    try:
        while app.is_running() and (args.steps == 0 or count < args.steps):
            app.update()
            bridge.step(timeline.get_current_time(), count)
            if panel:
                panel.update(timeline.get_current_time())
            count += 1
    finally:
        if panel:
            panel.close()
        bridge.close()


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
