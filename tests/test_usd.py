"""从 URDF 和 USD 独立重建运动链。只依赖 OpenUSD、NumPy 和 PyYAML，不启动 PhysX。"""

import hashlib
import os
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import yaml


ROOT = Path(__file__).resolve().parents[1]
ROS = Path(os.environ.get("COARM7_ROS2_DIR", ROOT.parent / "modi_coarm7_ros2")).expanduser()
DESC = ROS / "coarm7_description"
USD = ROOT / "assets/usd/coarm7.usd"


def pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def urdf_origin(element):
    origin = element.find("origin")
    if origin is None:
        return np.eye(4)
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    sr, sp, sy = np.sin(rpy)
    cr, cp, cy = np.cos(rpy)
    return pose([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]], xyz)


def rotation(axis, radians):
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return pose(np.eye(3) + np.sin(radians) * skew + (1 - np.cos(radians)) * (skew @ skew),
                np.zeros(3))


def usd_rotation(quaternion):
    # Gf 对行向量做变换，测试中的齐次矩阵采用列向量。
    return np.asarray(Gf.Matrix3d(Gf.Quatd(quaternion).GetNormalized())).T


def solve_tree(edges, positions):
    """每条边表示 父坐标系 → 关节轴 → 可变转角 → 子坐标系。"""
    frames = {"coarm7_root": np.eye(4)}
    pending = dict(edges)
    while pending:
        start = len(pending)
        for name, (parent, child, before, axis, after) in list(pending.items()):
            if parent not in frames:
                continue
            if child in frames:
                raise ValueError(f"重复连接 {child}")
            motion = np.eye(4) if axis is None else rotation(axis, positions[name])
            frames[child] = frames[parent] @ before @ motion @ after
            del pending[name]
        if len(pending) == start:
            raise ValueError(f"存在断开的连杆或环路 {sorted(pending)}")
    return frames


def stl_points(path):
    """直接读取原始二进制 STL 三角面，避免复用生成器的网格处理代码。"""
    triangles = int.from_bytes(path.read_bytes()[80:84], byteorder="little")
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    if path.stat().st_size != 84 + triangles * dtype.itemsize:
        raise ValueError(f"不是预期的二进制 STL 文件 {path}")
    return np.fromfile(path, dtype=dtype, offset=84)["vertices"].reshape(-1, 3)


class TestCoArm7Asset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(USD))
        cls.manifest = json.loads((ROOT / "assets/manifest.json").read_text())
        cls.robot = ET.parse(DESC / "urdf/coarm7.urdf.xacro")
        cls.srdf = ET.parse(ROS / "coarm7_moveit_config/config/coarm7.srdf")
        cls.home = yaml.safe_load((DESC / "config/initial_positions.yaml").read_text())[
            "initial_positions"]
        cls.bodies = {p.GetName(): p for p in cls.stage.Traverse()
                      if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        cls.joints = {p.GetName(): UsdPhysics.Joint(p) for p in cls.stage.Traverse()
                      if p.IsA(UsdPhysics.Joint)}
        cls.refs = {p.GetName(): p for p in cls.stage.Traverse() if "_ee_link_" in p.GetName()
                    and p.IsA(UsdGeom.Xform)}
        cls.expected = {}
        for joint in cls.robot.findall("joint"):
            name = joint.get("name")
            axis = (np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    if joint.get("type") == "revolute" else None)
            cls.expected[name] = (joint.find("parent").get("link"),
                                  joint.find("child").get("link"),
                                  urdf_origin(joint), axis, np.eye(4))

    def test_topology_and_units(self):
        self.assertEqual(str(self.stage.GetDefaultPrim().GetPath()), "/CoArm7")
        self.assertEqual(UsdGeom.GetStageUpAxis(self.stage), "Z")
        self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(self.stage), 1.0)
        self.assertAlmostEqual(UsdPhysics.GetStageKilogramsPerUnit(self.stage), 1.0)
        self.assertEqual(sum(p.HasAPI(UsdPhysics.ArticulationRootAPI)
                             for p in self.stage.Traverse()), 1)
        self.assertTrue(self.stage.GetDefaultPrim().GetAttribute(
            "physxArticulation:enabledSelfCollisions").Get())
        self.assertEqual(len(self.bodies), 45)
        self.assertEqual(len(self.refs), 8)
        self.assertEqual(set(self.bodies) | set(self.refs) | {"coarm7_root"},
                         {link.get("name") for link in self.robot.findall("link")})
        for name, path in self.manifest["frame_paths"].items():
            expected = (self.stage.GetDefaultPrim() if name == "coarm7_root"
                        else self.bodies.get(name, self.refs.get(name)))
            self.assertEqual(self.stage.GetPrimAtPath(path), expected, name)
        self.assertEqual(set(self.joints), {n for n, edge in self.expected.items()
                                           if edge[1] in self.bodies})
        for name, joint in self.joints.items():
            parent, child, _, axis, _ = self.expected[name]
            self.assertTrue(joint.GetJointEnabledAttr().Get(), name)
            self.assertTrue(joint.GetPrim().IsA(UsdPhysics.FixedJoint if axis is None
                                                else UsdPhysics.RevoluteJoint), name)
            self.assertEqual(joint.GetBody0Rel().GetTargets(),
                             [] if parent == "coarm7_root" else [self.bodies[parent].GetPath()])
            self.assertEqual(joint.GetBody1Rel().GetTargets(), [self.bodies[child].GetPath()])

    def test_joint_commands_limits_and_drives(self):
        manifest = self.manifest
        commands = set()
        followers = {}
        for rev in self.robot.findall("joint[@type='revolute']"):
            name = rev.get("name")
            mimic = rev.find("mimic")
            if mimic is None:
                commands.add(name)
            else:
                followers[name] = {"joint": mimic.get("joint"),
                                   "multiplier": float(mimic.get("multiplier", 1)),
                                   "offset": float(mimic.get("offset", 0))}
            limits = {k: float(v) for k, v in rev.find("limit").attrib.items()}
            self.assertEqual(manifest["limits"][name], limits, name)
            joint = UsdPhysics.RevoluteJoint(self.joints[name].GetPrim())
            bounds = np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
            np.testing.assert_allclose(bounds, [limits["lower"], limits["upper"]], atol=2e-7,
                                       rtol=0, err_msg=name)
            drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
            self.assertTrue(drive, name)
            self.assertEqual(drive.GetTypeAttr().Get(), "force", name)
            self.assertGreater(drive.GetDampingAttr().Get(), 0.0, name)
            self.assertGreater(drive.GetStiffnessAttr().Get(), 0.0, name)
            # 相同物理作用力下，单位角度增益是单位弧度增益的 π/180。
            config = manifest["drives"][name]
            np.testing.assert_allclose(
                np.rad2deg([drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get()]),
                [config["stiffness"], config["damping"]], rtol=1e-6, atol=0, err_msg=name)
            self.assertAlmostEqual(joint.GetPrim().GetAttribute("physxJoint:armature").Get(),
                                   config["armature"], places=7, msg=name)
            velocity = joint.GetPrim().GetAttribute("physxJoint:maxJointVelocity").Get()
            self.assertAlmostEqual(np.deg2rad(velocity), limits["velocity"], places=5, msg=name)
            self.assertAlmostEqual(drive.GetMaxForceAttr().Get(), limits["effort"], places=5,
                                   msg=name)
            self.assertAlmostEqual(np.deg2rad(drive.GetTargetPositionAttr().Get()), self.home[name],
                                   places=6, msg=name)
            angle = joint.GetPrim().GetAttribute("state:angular:physics:position").Get()
            self.assertAlmostEqual(np.deg2rad(angle), self.home[name], places=6, msg=name)
            self.assertEqual(joint.GetPrim().GetAttribute("state:angular:physics:velocity").Get(), 0.)
        self.assertEqual((len(commands), len(followers)), (16, 10))
        self.assertCountEqual(manifest["joint_names"], self.home.keys())
        self.assertCountEqual(manifest["command_names"], commands)
        self.assertEqual(manifest["mimic"], followers)
        self.assertEqual(manifest["initial_positions"], self.home)

    def test_asset_integrity(self):
        self.assertEqual(hashlib.sha256(USD.read_bytes()).hexdigest(), self.manifest["usd_sha256"])
        self.assertEqual(len(self.manifest["mesh_sha256"]), 45)
        for mesh, digest in self.manifest["mesh_sha256"].items():
            actual = hashlib.sha256((DESC / "meshes" / mesh).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"{mesh} 发生变化，请重新生成资产")

    def test_home_and_kinematics(self):
        home = solve_tree(self.expected, self.home)
        actual = {}
        cache = UsdGeom.XformCache()
        for name, prim in {**self.bodies, **self.refs}.items():
            world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            np.testing.assert_allclose(world, home[name], atol=1e-6, rtol=0, err_msg=name)
        for name, joint in self.joints.items():
            parent = joint.GetBody0Rel().GetTargets()
            parent = parent[0].name if parent else "coarm7_root"
            child = joint.GetBody1Rel().GetTargets()[0].name
            before = pose(usd_rotation(joint.GetLocalRot0Attr().Get()), joint.GetLocalPos0Attr().Get())
            end = pose(usd_rotation(joint.GetLocalRot1Attr().Get()), joint.GetLocalPos1Attr().Get())
            axis = None
            if joint.GetPrim().IsA(UsdPhysics.RevoluteJoint):
                token = UsdPhysics.RevoluteJoint(joint.GetPrim()).GetAxisAttr().Get()
                axis = np.eye(3)["XYZ".index(token)]
            actual[name] = parent, child, before, axis, np.linalg.inv(end)
        for name, prim in self.refs.items():
            local = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation()).T
            actual[name] = prim.GetParent().GetName(), name, local, None, np.eye(4)

        # 随机姿态只验证几何，不把这些角度用作可执行的无碰撞轨迹。
        rng = np.random.default_rng(20261221)
        ready = self.srdf.find("group_state[@name='ready'][@group='both_arms']")
        poses = [self.home, {**self.home, **{j.get("name"): float(j.get("value")) for j in ready}}]
        for _ in range(6):
            sample = {n: rng.uniform(lim["lower"], lim["upper"])
                      for n, lim in self.manifest["limits"].items()}
            for name, rel in self.manifest["mimic"].items():
                sample[name] = sample[rel["joint"]] * rel["multiplier"] + rel["offset"]
            poses.append(sample)
        for i, angles in enumerate(poses):
            observed = solve_tree(actual, angles)
            for link, expected in solve_tree(self.expected, angles).items():
                np.testing.assert_allclose(observed[link], expected, atol=2e-6, rtol=0,
                                           err_msg=f"姿态 {i} 的 {link}")

    def test_mass_and_inertia(self):
        for name, body in self.bodies.items():
            inertial = self.robot.find(f"link[@name='{name}']/inertial")
            mass = UsdPhysics.MassAPI(body)
            origin = urdf_origin(inertial)
            self.assertTrue(mass, name)
            self.assertTrue(UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get(), name)
            np.testing.assert_allclose(mass.GetMassAttr().Get(),
                                       float(inertial.find("mass").get("value")),
                                       rtol=1e-6, atol=0, err_msg=name)
            np.testing.assert_allclose(mass.GetCenterOfMassAttr().Get(), origin[:3, 3],
                                       rtol=0, atol=1e-7, err_msg=name)
            coeff = inertial.find("inertia").attrib
            inertia = np.array([[float(coeff["i" + "".join(sorted((a, b)))])
                                 for b in "xyz"] for a in "xyz"])
            axes = usd_rotation(mass.GetPrincipalAxesAttr().Get())
            eigen = np.asarray(mass.GetDiagonalInertiaAttr().Get())
            self.assertTrue((eigen > 0).all(), name)
            expected = origin[:3, :3] @ inertia @ origin[:3, :3].T
            np.testing.assert_allclose(axes @ np.diag(eigen) @ axes.T, expected,
                                       rtol=0, atol=np.linalg.norm(expected) * 2e-6, err_msg=name)

    def test_collision_meshes_and_filters(self):
        ignored = set()
        for name, body in self.bodies.items():
            mesh, = [p for p in body.GetChildren() if p.IsA(UsdGeom.Mesh)]
            self.assertTrue(mesh.HasAPI(UsdPhysics.CollisionAPI), name)
            self.assertTrue(UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get(), name)
            self.assertEqual(UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get(),
                             "convexHull", name)
            vertices = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
            local = np.asarray(UsdGeom.Xformable(mesh).GetLocalTransformation()).T
            actual = vertices @ local[:3, :3].T + local[:3, 3]
            src = self.robot.find(f"link[@name='{name}']/collision")
            geometry = src.find("geometry/mesh")
            points = stl_points(DESC / "meshes" / Path(geometry.get("filename")).name)
            indices = np.asarray(UsdGeom.Mesh(mesh).GetFaceVertexIndicesAttr().Get())
            self.assertEqual(len(indices), len(points), name)
            self.assertTrue(np.all((indices >= 0) & (indices < len(vertices))), name)
            points = points * np.fromstring(geometry.get("scale", "1 1 1"), sep=" ")
            frame = urdf_origin(src)
            expected = points @ frame[:3, :3].T + frame[:3, 3]
            np.testing.assert_allclose(actual[indices], expected, atol=1e-6, rtol=0, err_msg=name)
            if body.HasAPI(UsdPhysics.FilteredPairsAPI):
                targets = UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets()
                for other in targets:
                    self.assertIn(other.name, self.bodies)
                    ignored.add(tuple(sorted((name, other.name))))
        required = {tuple(sorted((p.get("link1"), p.get("link2"))))
                    for p in self.srdf.findall("disable_collisions")
                    if p.get("link1") in self.bodies and p.get("link2") in self.bodies}
        self.assertFalse(required - ignored, required - ignored)
        self.assertFalse(any(a.startswith("L_") and b.startswith("R_") for a, b in ignored))


if __name__ == "__main__":
    unittest.main()
