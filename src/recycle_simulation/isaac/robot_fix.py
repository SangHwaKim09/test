"""
Isaac 로봇 모델을 실물에 맞게 고친다 (장면을 불러온 뒤, 물리 시작 전에 fix_robot 호출).

1. 차체 질량 중심 (correct_base_com)

TurtleBot3 Waffle Pi URDF(ROBOTIS 공식과 waffle_mpx 모두)는 base_link 질량 1.373 kg의 중심을
바퀴 축 바로 위 (0, 0, 0)에 둔다. 충돌 상자와 판 중심은 축보다 0.064 m 뒤인데 질량만 축 위에 있어서,
OpenMANIPULATOR-X 무게만으로 전체 질량 중심이 축보다 앞에 오고 차체가 앞 모서리로 약 8° 숙인다.
팔을 앞으로 뻗으면 더 앞으로 기운다. 판 중심 (-0.064, 0, 0.047)으로 옮기면 모든 팔 자세에서
질량 중심이 바퀴 축(x = 0)과 뒤 캐스터(x = -0.177) 사이에 들어온다. (실측 전 추정값)

2. 뒤 캐스터 (replace_casters)
URDF는 캐스터를 30 x 9 x 20 mm 상자로 둔다. 실물은 볼 캐스터 2개이고, 와플 차체 메시(base.stl)의
볼 단면을 재면 지름 약 19 mm(3/4인치) 볼이 (-0.177, ±0.064)에서 바닥에 닿는다.
상자 충돌체를 끄고, 같은 자리에 마찰 0인 구(굴러가는 볼 흉내)를 넣는다.

3. 바퀴 관성 (add_wheel_armature)
URDF 바퀴 관성(1.1e-5 kg·m²)이 차체에 비해 너무 작아, 차체가 바퀴와 볼 캐스터로 수평하게 서면
정지 명령(속도 0)에도 바퀴가 수치적으로 떨리며(순간 0.2 rad/s) 10초에 5~15 mm 굴러간다.
구동 감쇠를 1 → 10000으로 올려도 거의 그대로였고, 실물 XM430-W210(감속비 약 272:1)의 감속기 관성처럼
관절 armature 0.01 kg·m²를 넣으면 0.16 mm로 멈춘다. (0.01은 근사값)
"""
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

BASE_LINK_MASS = 1.3729096           # URDF base_link 질량 [kg]
BASE_LINK_SHIFT = (-.064, 0., .047)  # URDF 값 (0, 0, 0) → 판 중심으로 옮기는 양 [m]


def correct_base_com(stage, base_path):
    """URDF에서 합쳐진 base_footprint 몸체의 질량 중심을 고친다. 반환: (이전, 이후)."""
    mass_api = UsdPhysics.MassAPI(stage.GetPrimAtPath(base_path))
    total = float(mass_api.GetMassAttr().Get())
    before = Gf.Vec3f(mass_api.GetCenterOfMassAttr().Get())
    weight = BASE_LINK_MASS / total
    after = before + Gf.Vec3f(*(weight * v for v in BASE_LINK_SHIFT))
    mass_api.GetCenterOfMassAttr().Set(after)
    return before, after


CASTER_RADIUS = .0095                       # 볼 반지름 [m] (지름 19 mm)
CASTER_CENTERS = [(-.177, .064, .0094),     # base_footprint 기준 볼 중심 [m] (바닥에 닿는 높이)
                  (-.177, -.064, .0094)]


def replace_casters(stage, base_path):
    """상자 캐스터 충돌체를 끄고 마찰 0 구 두 개를 넣는다. 반환: 끈 상자 이름 목록."""
    base = stage.GetPrimAtPath(base_path)
    removed = []
    for child in base.GetChildren():
        # URDF 캐스터 상자: base_footprint 바로 아래, x = -0.177에 있는 충돌 상자
        if not (child.IsA(UsdGeom.Cube) and child.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        translate = child.GetAttribute('xformOp:translate').Get()
        if translate is not None and abs(translate[0] + .177) < .005:
            child.SetActive(False)
            removed.append(child.GetName())

    # 볼은 굴러가므로 미끄러짐 마찰을 0으로 둔다
    material = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/ball_caster')
    material_prim = material.GetPrim()
    physics = UsdPhysics.MaterialAPI.Apply(material_prim)
    physics.CreateStaticFrictionAttr(0.)
    physics.CreateDynamicFrictionAttr(0.)
    physics.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material_prim).CreateFrictionCombineModeAttr('min')

    for name, center in zip(('ball_caster_left', 'ball_caster_right'), CASTER_CENTERS):
        ball = UsdGeom.Sphere.Define(stage, Sdf.Path(base_path).AppendChild(name))
        ball.CreateRadiusAttr(CASTER_RADIUS)
        ball.AddTranslateOp().Set(Gf.Vec3d(*center))
        ball.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    return removed


WHEEL_ARMATURE = .01   # 바퀴 관절 추가 관성 [kg·m²] (감속기 반사 관성 근사)


def add_wheel_armature(stage, armature=WHEEL_ARMATURE):
    """바퀴 관절에 감속기 관성(armature)을 넣는다. 반환: 바꾼 관절 이름 목록."""
    changed = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().startswith('wheel_'):
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr().Set(armature)
            changed.append(prim.GetName())
    return changed


def fix_robot(stage, base_path):
    """질량 중심과 캐스터를 함께 고친다. 반환: 보고용 문자열."""
    before, after = correct_base_com(stage, base_path)
    removed = replace_casters(stage, base_path)
    wheels = add_wheel_armature(stage)
    return (f'질량 중심 {tuple(round(v, 4) for v in before)} -> '
            f'{tuple(round(v, 4) for v in after)}, 캐스터 상자 {removed} -> 볼 2개, '
            f'바퀴 {wheels} armature {WHEEL_ARMATURE} kg·m²')
