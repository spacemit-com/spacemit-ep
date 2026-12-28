#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Build from the CMake-staged epc_python directory."""
from pathlib import Path

from setuptools import setup
from wheel.bdist_wheel import bdist_wheel


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


root = Path(__file__).resolve().parent
version = (root / "VERSION_NUMBER").read_text().strip()
soname_version = version.split(".", 1)[0]
libraries = [f"libspacemit_epc_runtime.so.{soname_version}", f"libspacemit_core.so.{soname_version}"]
for library in libraries:
    if not (root / "spacemit_epc" / library).is_file():
        raise RuntimeError(f"missing {library}; build the spacemit_epc_python_wheel CMake target")

setup(
    name="spacemit-epc",
    version=version,
    description="Standalone SpacemiT EPC inference for NumPy",
    author="SpacemiT",
    license="MIT",
    packages=["spacemit_epc"],
    package_data={"spacemit_epc": libraries + ["THIRD-PARTY-NOTICES.md", "LICENSES/*.txt"]},
    python_requires=">=3.9",
    install_requires=["numpy>=1.21"],
    cmdclass={"bdist_wheel": PlatformWheel},
    zip_safe=False,
)
