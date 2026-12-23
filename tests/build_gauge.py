"""生成夹爪接触测试的独立 USD 副本，源资产保持不变。"""
import json
import hashlib
import os
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = Path(os.environ.get("COARM7_GAUGE_DIR", Path.cwd() / "var/usd-check")).expanduser().resolve()
OUTPUT = TEST_ROOT / "assets/usd/coarm7.usd"


def main():
    assets = ROOT / "assets"
    if OUTPUT.resolve() == (assets / "usd/coarm7.usd").resolve():
        raise ValueError("量规测试不能覆盖原始 USD，请更换 COARM7_GAUGE_DIR")
    manifest = json.loads((assets / "manifest.json").read_text())
    stage = Usd.Stage.Open(str(assets / manifest["asset"]))
    tcp = stage.GetPrimAtPath(manifest["frame_paths"]["L_4C2_ee_link_4"])
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(tcp)
    center = matrix.Transform(Gf.Vec3d(0., 0., -.010))
    # 量规在机器人关节树外，没有刚体驱动。物理引擎将其视为固定碰撞体。
    gauge = UsdGeom.Sphere.Define(stage, "/ContactGauge")
    gauge.CreateRadiusAttr(.012)
    gauge.AddTranslateOp().Set(center)
    UsdPhysics.CollisionAPI.Apply(gauge.GetPrim()).CreateCollisionEnabledAttr(True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(OUTPUT)):
        raise RuntimeError("写入测试副本失败")
    digest = hashlib.sha256((assets / manifest["asset"]).read_bytes()).hexdigest()
    OUTPUT.with_suffix(".sha256").write_text(digest)
    print(f"Gauge diameter 24 mm, center {center}, path {OUTPUT}")


if __name__ == "__main__":
    main()
