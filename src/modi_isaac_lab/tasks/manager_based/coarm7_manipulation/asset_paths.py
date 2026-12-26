"""Portable, offline CoArm7 asset paths."""

import json
import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
ASSETS = {"single": "single.usda", "bimanual": "bimanual.usda", "pedestal": "coarm7.usd", "cell": "cell.usda"}
CELL_WALL_COLLIDERS = {key: "station/" + key for key in ("left", "right", "back")}


def asset_usd_path(layout):
    path = Path(os.environ.get("MODI_USD_DIR", DATA / "usd")) / ASSETS[layout]
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path.resolve())
