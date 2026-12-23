"""Run with the editable or wheel installation on the active Python."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from coarm7_isaac_lab import cli


class PackageTest(unittest.TestCase):
    def setUp(self):
        self.assets = cli.ROOT / "assets"
        self.manifest = json.loads((self.assets / "manifest.json").read_text())

    def test_package_from_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as cwd:
            for args in (["check"], ["sim", "--help"]):
                subprocess.run([sys.executable, "-m", "coarm7_isaac_lab.cli", *args],
                               cwd=cwd, stdout=subprocess.PIPE, check=True)

    def test_invalid_digest(self):
        self.manifest["usd_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cli.check_manifest(self.manifest, self.assets / cli.ASSET)

    def test_invalid_mimic(self):
        name = next(iter(self.manifest["mimic"]))
        self.manifest["mimic"][name]["joint"] = name
        with self.assertRaisesRegex(ValueError, name):
            cli.check_manifest(self.manifest, self.assets / cli.ASSET)

    def test_invalid_home(self):
        self.manifest["initial_positions"]["L_joint1"] = float("nan")
        with self.assertRaisesRegex(ValueError, "L_joint1"):
            cli.check_manifest(self.manifest, self.assets / cli.ASSET)

    def test_trainers_preserve_arguments(self):
        for name, (script, _) in cli.TRAINERS.items():
            with self.subTest(task=name), contextlib.redirect_stdout(io.StringIO()) as out:
                args = ["--headless", "--out", "new run", "--iterations", "1"]
                cli.main(["--dry-run", "train", name, *args])
                self.assertEqual(shlex.split(out.getvalue()),
                                 [sys.executable, str(cli.ROOT / script), *args])
                self.assertTrue((cli.ROOT / script).is_file())

    def test_no_unknown_training_script(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["--dry-run", "train", "../other.py"])


if __name__ == "__main__":
    unittest.main()
