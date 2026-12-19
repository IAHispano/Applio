"""Build the platform wheel against the active environment's LibTorch."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class NativeBuild(build_py):
    def run(self):
        super().run()
        args = ["cargo", "build", "--release", "--locked", "--bin", "applio"]
        if os.getenv("APPLIO_HEADLESS", "1") != "0":
            args.append("--no-default-features")
        env = dict(os.environ, APPLIO_PORTABLE="1", AWS_LC_SYS_USE_SYSTEM="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        # A separate output directory prevents a wheel build from replacing
        # a developer's locally linked CLI.
        target = Path(env.get("CARGO_TARGET_DIR", ROOT / "target")) / "wheel"
        env["CARGO_TARGET_DIR"] = str(target.resolve())
        env["CARGO_PROFILE_RELEASE_STRIP"] = "symbols"
        subprocess.run(args, cwd=ROOT, env=env, check=True)
        exe = "applio.exe" if os.name == "nt" else "applio"
        package = Path(self.build_lib) / "applio_engine"
        shutil.copy2(target / "release" / exe, package / exe)
        # Ship only the enumerated validation and mute fixtures.
        for line in (ROOT / "MANIFEST.in").read_text().splitlines():
            if line.startswith("include assets/fixtures/"):
                relative = line.removeprefix("include ")
                dest = package / "data" / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, dest)


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # The CLI talks JSON over pipes, so there is no CPython ABI dependency.
        return "py3", "none", super().get_tag()[2]


setup(cmdclass={"build_py": NativeBuild, "bdist_wheel": PlatformWheel})
