#!/usr/bin/env python3
"""从同级 CoArm7 ROS 2 包构建独立 USD。只需 OpenUSD，无需启动 Isaac Sim。

当前描述把几何直接写在 Xacro 中。如果上游改用宏生成几何，用 --urdf 提供展开结果。
USD 文件中角度为度。manifest、ROS 2 和 Isaac 的 Articulation 运行时按弧度交互。
"""

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1]
ROBOT = "/CoArm7"
ARM_KP = (1150, 1030, 680, 540, 295, 260, 210)
ARM_KD = (72, 66, 28, 22, 9, 7, 6)
CAP_FILE = Path(__file__).with_name("motor_caps.json")
# 每根连杆两面的端盖三角形总数。源 STL 改版时应重新核对筛选范围。
CAP_TRIANGLES = {"2": 238, "4": 1444, "6": 406, "7": 400}
WHITE = (0.88, 0.88, 0.88)
BLACK = (0.012, 0.012, 0.012)
# 保留原有的物理材质路径和绑定，只统一原始网格的外观。
PHYSICAL_LOOKS = ("ceramic", "graphite", "metal", "left", "right")


def vector(text):
    return np.array([float(v) for v in text.split()])


def rz(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def origin(element):
    transform = np.eye(4)
    pose = element.find("origin")
    if pose is not None:
        transform[:3, 3] = vector(pose.get("xyz", "0 0 0"))
        a, b, c = vector(pose.get("rpy", "0 0 0"))
        sa, ca, sb, cb = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
        # URDF 的 RPY 为固定轴转动，这里约定齐次矩阵左乘列向量。
        transform[:3, :3] = (
            rz(c) @ [[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]] @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        )
    return transform


def quat(rotation):
    # Gf.Matrix 使用行向量表示。近平角转动用归一化四元数，避免矩阵分解误差。
    return Gf.Matrix3d(*rotation.T.ravel()).ExtractRotation().GetQuat().GetNormalized()


def transform(xform, pose):
    xform.AddTranslateOp().Set(Gf.Vec3d(*pose[:3, 3]))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat(pose[:3, :3]))


def physx(prim, schema, attrs):
    # usd-core 未注册 NVIDIA 扩展，显式写出标准 schema token，交由 Kit 解析。
    prim.AddAppliedSchema(schema)
    for key, value_type, value in attrs:
        prim.CreateAttribute(key, value_type, custom=False).Set(value)


def add_mass(prim, element):
    frame = origin(element)
    inertia = element.find("inertia").attrib
    xx, yy, zz, xy, xz, yz = (float(inertia[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    moments, axes = np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if moments[0] <= 0 or moments[0] + moments[1] < moments[2] * (1 - 1e-8):
        raise ValueError(f"{prim.GetPath()} 主惯量不满足正性或三角不等式")
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(element.find("mass").get("value")))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*frame[:3, 3].tolist()))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(quat(frame[:3, :3] @ axes)))


def materials(stage):
    result = {}
    UsdGeom.Scope.Define(stage, ROBOT + "/Looks")
    for name in (*PHYSICAL_LOOKS, "motor_cap"):
        physical = name in PHYSICAL_LOOKS
        rgb = WHITE if physical else BLACK
        path = ROBOT + "/Looks/" + name
        mat = UsdShade.Material.Define(stage, path)
        surface = UsdShade.Shader.Define(stage, path + "/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.47 if physical else 0.36)
        mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        if physical:
            physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            physics.CreateStaticFrictionAttr(1.0)
            physics.CreateDynamicFrictionAttr(0.85)
            physics.CreateRestitutionAttr(0.0)
        result[name] = mat
    return result


def material_for(name):
    if ("_4C2_" in name and name.endswith(("_3", "_4"))) or name.endswith(("Link2", "Link4")):
        return "left" if name.startswith("L_") else "right"
    if name.endswith(("Link8", "Link6", "_base_link")):
        return "graphite"
    if "_4C2_" in name or name == "base_link":
        return "metal"
    return "ceramic"


def add_mesh(stage, link, desc, looks, mesh_hashes):
    name = link.get("name")
    visual, collision = link.find("visual"), link.find("collision")
    attrs = collision.find("geometry/mesh").attrib
    if (
        len(link.findall("visual")) != 1
        or len(link.findall("collision")) != 1
        or visual.find("geometry/mesh").attrib != attrs
        or not np.allclose(origin(visual), origin(collision))
    ):
        raise ValueError(f"{name} 的外观与碰撞已分开，需分别导出几何")
    filename = Path(attrs["filename"]).name
    raw = (desc / "meshes" / filename).read_bytes()
    mesh_hashes[filename] = hashlib.sha256(raw).hexdigest()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * count or not count:
        raise ValueError(f"{filename} 需要非空的二进制 STL")
    dtype = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("unused", "<u2")])
    vertices = np.frombuffer(raw, dtype=dtype, offset=84)["points"].reshape(-1, 3)
    points, indices = np.unique(vertices, axis=0, return_inverse=True)
    points *= vector(attrs.get("scale", "1 1 1"))
    if not np.isfinite(points).all():
        raise ValueError(f"{filename} 含无效坐标")
    mesh = UsdGeom.Mesh.Define(stage, f"{ROBOT}/{name}/Mesh")
    transform(mesh, origin(visual))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32).ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(count, 3))
    bounds = np.stack([points.min(axis=0), points.max(axis=0)])
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(bounds))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*WHITE)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[material_for(name)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    # 避免对毫米级的指节套用厘米级默认接触余量。
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        [
            ("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, 0.0008),
            ("physxCollision:restOffset", Sdf.ValueTypeNames.Float, 0.0),
        ],
    )


def bind_motor_caps(stage, material):
    """按 STL 局部坐标选取已有三角面。参数为轴向距离、半径，单位毫米。"""
    limits = json.loads(CAP_FILE.read_text())
    if limits.keys() != CAP_TRIANGLES.keys():
        raise ValueError("请核对 motor_caps.json 中的连杆编号")
    for number, (z, radius) in limits.items():
        for side in "LR":
            path = f"{ROBOT}/{side}_Link{number}/Mesh"
            mesh = UsdGeom.Mesh.Get(stage, path)
            x, y, axial = np.asarray(mesh.GetPointsAttr().Get()).T * 1000
            triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            on_cap = (np.abs(axial) >= z - 0.05) & (np.hypot(x, y) <= radius + 0.05)
            selected = on_cap[triangles].all(axis=1)
            faces = np.flatnonzero(selected).astype(np.int32)
            if len(faces) != CAP_TRIANGLES[number]:
                raise ValueError(f"{path} 选中了 {len(faces)} 个端盖三角面，请复核源网格")
            # 只在原网格上绑定外观材质，保留整块网格的碰撞形状与物理属性。
            binding = UsdShade.MaterialBindingAPI(mesh.GetPrim())
            subset = binding.CreateMaterialBindSubset("MotorCaps", Vt.IntArray.FromNumpy(faces))
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            # 不解析着色器的预览器也可通过每面对应的 displayColor 显示黑白外观。
            color = mesh.GetDisplayColorPrimvar()
            color.SetInterpolation(UsdGeom.Tokens.uniform)
            color.Set([Gf.Vec3f(*WHITE), Gf.Vec3f(*BLACK)])
            color.SetIndices(Vt.IntArray.FromNumpy(selected.astype(np.int32)))


def add_joint(stage, joint, parent, child, home, manifest):
    name = joint.get("name")
    path = f"{ROBOT}/joints/{name}"
    pose = origin(joint)
    if joint.get("type") == "fixed":
        joint_usd = UsdPhysics.FixedJoint.Define(stage, path)
        flip = np.eye(3)
    elif joint.get("type") == "revolute":
        axis = vector(joint.find("axis").get("xyz"))
        if abs(axis[2]) != 1 or np.any(axis[:2]):
            raise ValueError(f"{name} 不是 ±Z 转轴，需重新定义关节局部坐标")
        # USD 只有正的 X/Y/Z 轴。负 Z 同时翻转两侧关节坐标系，角度正负保持与 URDF 一致。
        flip = np.diag([1.0, axis[2], axis[2]])
        q = float(home[name])
        limits = {k: float(joint.find("limit").get(k)) for k in ("lower", "upper", "effort", "velocity")}
        if not limits["lower"] <= q <= limits["upper"]:
            raise ValueError(f"{name} 初始角越界")
        joint_usd = UsdPhysics.RevoluteJoint.Define(stage, path)
        joint_usd.CreateAxisAttr(UsdPhysics.Tokens.z)
        joint_usd.CreateLowerLimitAttr(math.degrees(limits["lower"]))
        joint_usd.CreateUpperLimitAttr(math.degrees(limits["upper"]))
        manifest["joint_names"].append(name)
        manifest["limits"][name] = limits
        mimic = joint.find("mimic")
        if mimic is None:
            manifest["command_names"].append(name)
        else:
            master = mimic.get("joint")
            multiplier, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))
            if abs(q - (home[master] * multiplier + offset)) > 1e-9:
                raise ValueError(f"{name} 从动关节初始值不一致")
            manifest["mimic"][name] = dict(joint=master, multiplier=multiplier, offset=offset)
        if "_4C2_" in name:
            # 一爪六个驱动都接收展开的角度目标，夹持时可以分别被外物阻挡。
            kp, kd, armature = 26.0 / 6, 0.115, 0.00055
        else:
            index = int(name[-1]) - 1
            kp, kd, armature = ARM_KP[index], ARM_KD[index], 0.032
        manifest["drives"][name] = dict(stiffness=kp, damping=kd, armature=armature)
        drive = UsdPhysics.DriveAPI.Apply(joint_usd.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(math.degrees(q))
        drive.CreateTargetVelocityAttr(0.0)
        drive.CreateStiffnessAttr(kp * math.pi / 180.0)
        drive.CreateDampingAttr(kd * math.pi / 180.0)
        drive.CreateMaxForceAttr(limits["effort"])
        # 初始物理角和伺服目标是两组独立属性。仅写目标时，PhysX 仍可能从零位启动。
        physx(
            joint_usd.GetPrim(),
            "PhysicsJointStateAPI:angular",
            [
                ("state:angular:physics:position", Sdf.ValueTypeNames.Float, math.degrees(q)),
                ("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, 0.0),
            ],
        )
        physx(
            joint_usd.GetPrim(),
            "PhysxJointAPI",
            [
                ("physxJoint:armature", Sdf.ValueTypeNames.Float, armature),
                ("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, math.degrees(limits["velocity"])),
            ],
        )
    else:
        raise ValueError(f"不支持的关节 {name}")
    if parent != "coarm7_root":
        joint_usd.CreateBody0Rel().SetTargets([f"{ROBOT}/{parent}"])
    joint_usd.CreateBody1Rel().SetTargets([f"{ROBOT}/{child}"])
    joint_usd.CreateLocalPos0Attr(Gf.Vec3f(*pose[:3, 3].tolist()))
    joint_usd.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    joint_usd.CreateLocalRot0Attr(Gf.Quatf(quat(pose[:3, :3] @ flip)))
    joint_usd.CreateLocalRot1Attr(Gf.Quatf(quat(flip)))
    joint_usd.CreateCollisionEnabledAttr(False)
    if joint.get("type") == "revolute":
        pose[:3, :3] = pose[:3, :3] @ rz(q * axis[2])
    return pose


def cabinet(output):
    """A fixed cabinet with a 34 cm drawer. Local +X points towards the user."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Cabinet").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    for name in ("sektion", "drawer_handle_bottom"):
        body = UsdGeom.Xform.Define(stage, "/Cabinet/" + name).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(8.0 if name == "sektion" else 1.2)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/Cabinet/fixed")
    fixed.CreateBody1Rel().SetTargets(["/Cabinet/sektion"])
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/Cabinet/drawer_bottom_joint")
    joint.CreateBody0Rel().SetTargets(["/Cabinet/sektion"])
    joint.CreateBody1Rel().SetTargets(["/Cabinet/drawer_handle_bottom"])
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(0.34)
    for name, pos, size in (
        ("sektion/base", (0, 0, -0.114), (0.4, 0.44, 0.02)),
        ("sektion/top", (0, 0, 0.114), (0.4, 0.44, 0.02)),
        ("sektion/back", (-0.199, 0, 0), (0.02, 0.44, 0.22)),
        ("sektion/left", (0, 0.21, 0), (0.4, 0.02, 0.22)),
        ("sektion/right", (0, -0.21, 0), (0.4, 0.02, 0.22)),
        ("drawer_handle_bottom/front", (0.18, 0, 0), (0.02, 0.39, 0.19)),
        ("drawer_handle_bottom/floor", (0, 0, -0.085), (0.35, 0.39, 0.02)),
        ("drawer_handle_bottom/bar", (0.25, 0, 0), (0.018, 0.23, 0.018)),
        ("drawer_handle_bottom/left", (0.22, 0.105, 0), (0.06, 0.018, 0.018)),
        ("drawer_handle_bottom/right", (0.22, -0.105, 0), (0.06, 0.018, 0.018)),
    ):
        box = UsdGeom.Cube.Define(stage, "/Cabinet/" + name)
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*pos))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.CreateDisplayColorAttr([(0.22, 0.28, 0.38) if "sektion" in name else (0.69, 0.51, 0.34)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    stage.GetRootLayer().Export(str(output / "cabinet.usda"))


def camera(stage, name, parent, eye, target):
    prim = UsdGeom.Camera.Define(stage, f"{ROBOT}/{parent}/{name}")
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d.YAxis())
    prim.MakeMatrixXform().Set(view.GetInverse())
    prim.CreateFocalLengthAttr(13.0)
    prim.CreateClippingRangeAttr((0.01, 30.0))
    prim.GetPrim().CreateAttribute("coarm7:defaultResolution", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
    stage.GetDefaultPrim().CreateRelationship("coarm7:cameras:" + name).SetTargets([prim.GetPath()])


def layouts(path):
    """Compose the three additional layouts from the same articulation."""
    for name in ("single", "bimanual", "cell"):
        variant = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(variant, ROBOT).GetPrim()
        variant.SetDefaultPrim(root)
        UsdGeom.SetStageUpAxis(variant, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(variant, 1.0)
        root.GetReferences().AddReference(str(path.resolve()))
        if name == "single":
            root.GetRelationship("coarm7:cameras:wrist_right").SetTargets([])
            for p in list(variant.Traverse()):
                if p.IsA(UsdPhysics.Joint) and any(
                    t.name.startswith("R_") for t in UsdPhysics.Joint(p).GetBody1Rel().GetTargets()
                ):
                    p.SetActive(False)
                elif p.HasAPI(UsdPhysics.RigidBodyAPI):
                    rel = p.GetRelationship("physics:filteredPairs")
                    if rel:
                        rel.SetTargets([t for t in rel.GetTargets() if not t.name.startswith("R_")])
            for body in root.GetChildren():
                if body.GetName().startswith("R_"):
                    body.SetActive(False)
        if name == "bimanual":
            variant.GetPrimAtPath(ROBOT + "/base_link/Mesh").SetActive(False)
        if name == "cell":
            boxes = {
                "table": ((0.495, 0, 0.495), (0.73, 1.08, 0.05)),
                "back": ((-0.21, 0, 0.72), (0.02, 1.68, 1.44)),
                "left": ((0.34, 0.83, 0.72), (1.1, 0.02, 1.44)),
                "right": ((0.34, -0.83, 0.72), (1.1, 0.02, 1.44)),
            }
            for x in (-0.21, 0.89):
                for y in (-0.83, 0.83):
                    boxes[f"post{len(boxes)}"] = ((x, y, 0.72), (0.04, 0.04, 1.44))
            for label, (center, size) in boxes.items():
                box = UsdGeom.Cube.Define(variant, ROBOT + "/station/" + label)
                box.CreateSizeAttr(1.0)
                box.AddTranslateOp().Set(Gf.Vec3d(*center))
                box.AddScaleOp().Set(Gf.Vec3f(*size))
                box.CreateDisplayColorAttr([(0.35, 0.4, 0.46)])
                if label in ("left", "right", "back"):
                    box.CreateDisplayOpacityAttr([0.15])
                UsdPhysics.CollisionAPI.Apply(box.GetPrim())
            camera(variant, "ceiling", "station", (0.45, 0, 1.42), (0.45, 0, 0.52))
            light = UsdLux.RectLight.Define(variant, ROBOT + "/station/lamp")
            light.AddTranslateOp().Set((0.38, 0, 1.46))
            light.CreateIntensityAttr(350.0)
            root.CreateRelationship("coarm7:ceilingLights").SetTargets([light.GetPath()])
        layer = variant.GetRootLayer().ExportToString().replace(str(path.resolve()), "./" + path.name)
        path.with_name(name + ".usda").write_text(layer)


def build(ros, urdf, output):
    desc = ros / "coarm7_description"
    source = urdf or desc / "urdf/coarm7.urdf.xacro"
    semantic = ros / "coarm7_moveit_config/config/coarm7.srdf"
    start = desc / "config/initial_positions.yaml"
    home = {k: float(v) for k, v in yaml.safe_load(start.read_text())["initial_positions"].items()}
    document = ET.parse(source)
    links = {l.get("name"): l for l in document.findall("link")}
    joints = document.findall("joint")
    if (len(links), len(joints), len(home)) != (54, 53, 26):
        raise ValueError("请检查源关节结构，如 Xacro 已参数化，请用 --urdf 指定展开结果")
    manifest = dict(
        root=ROBOT,
        asset="usd/coarm7.usd",
        joint_names=[],
        command_names=[],
        mimic={},
        limits={},
        drives={},
        initial_positions=home,
        frame_paths={"coarm7_root": ROBOT},
        units="m, kg, s, rad, N m",
        mesh_sha256={},
        source={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, semantic, start, CAP_FILE)},
    )
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROBOT).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    physx(
        root,
        "PhysxArticulationAPI",
        [
            ("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, True),
            ("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, 16),
            ("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, 4),
        ],
    )
    UsdGeom.Scope.Define(stage, ROBOT + "/joints")
    looks = materials(stage)
    world = {"coarm7_root": np.eye(4)}
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)

    def visit(parent):
        for j in children.get(parent, []):
            child = j.find("child").get("link")
            link = links[child]
            if child in manifest["frame_paths"]:
                raise ValueError(f"重复子连杆 {child}")
            if link.find("collision") is None:
                if "_ee_link_" not in child or j.get("type") != "fixed" or child in children:
                    raise ValueError(f"未知的无碰撞连杆 {child}")
                path = f"{ROBOT}/{parent}/{child}"
                transform(UsdGeom.Xform.Define(stage, path), origin(j))
            else:
                path = f"{ROBOT}/{child}"
                local = add_joint(stage, j, parent, child, home, manifest)
                world[child] = world[parent] @ local
                xform = UsdGeom.Xform.Define(stage, path)
                transform(xform, world[child])
                prim = xform.GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
                physx(prim, "PhysxRigidBodyAPI", [("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False)])
                add_mass(prim, link.find("inertial"))
                add_mesh(stage, link, desc, looks, manifest["mesh_sha256"])
            manifest["frame_paths"][child] = path
            visit(child)

    visit("coarm7_root")
    bind_motor_caps(stage, looks["motor_cap"])
    for hand, side, y in (("L", "left", 0.032), ("R", "right", -0.032)):
        camera(stage, "head_" + side, "base_link", (0.075, y, 1.16), (0.4, y, 0.52))
        camera(stage, "wrist_" + side, hand + "_4C2_base_link", (0.06, 0, 0.03), (0, 0, 0.18))
    if (
        set(manifest["joint_names"]) != set(home)
        or len(manifest["command_names"]) != 16
        or len(manifest["mimic"]) != 10
        or len(manifest["mesh_sha256"]) != 45
    ):
        raise ValueError("CoArm7 关节或网格缺失")
    pairs = {tuple(sorted((e.get("link1"), e.get("link2")))) for e in ET.parse(semantic).findall("disable_collisions")}
    for hand in "LR":
        for finger in "lr":
            prefix = f"{hand}_4C2_{finger}_"
            # _2 的铰轴经固定座 _2_base 接入夹爪本体。凸包覆盖安装孔，PhysX
            # 会把这一处销轴误作挤压。只屏蔽该连接，保留跨指、跨臂与外物接触。
            pairs.add(tuple(sorted((f"{hand}_4C2_base_link", prefix + "2"))))
            for i in ("3", "4"):
                for j in ("2", "22"):
                    pairs.add(tuple(sorted((prefix + i, prefix + j))))
    for first, second in sorted(pairs):
        if first not in links or second not in links:
            raise ValueError(f"SRDF 排除项中存在未知连杆 {first}, {second}")
        if first not in world or second not in world:
            continue
        body = stage.GetPrimAtPath(f"{ROBOT}/{first}")
        relationship = UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel()
        relationship.AddTarget(f"{ROBOT}/{second}")
    path = output / manifest["asset"]
    path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(path), args={"format": "usdc"})
    check = Usd.Stage.Open(str(path))
    if (
        check.GetDefaultPrim().GetPath() != ROBOT
        or sum(p.IsA(UsdPhysics.RevoluteJoint) for p in check.Traverse()) != 26
        or sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in check.Traverse()) != 45
        or sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in check.Traverse()) != 45
        or sum(p.IsA(UsdGeom.Subset) for p in check.Traverse()) != 2 * len(CAP_TRIANGLES)
    ):
        raise ValueError("USD 写入或重读失败")
    layouts(path)
    cabinet(path.parent)
    manifest["usd_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{path}: 45 bodies, 26 angular drives, 16 commands and 10 followers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ros", type=Path, default=ROOT.parent / "modi_coarm7_ros2")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "src/modi_isaac_lab/data")
    args = parser.parse_args()
    build(args.ros, args.urdf, args.output)
