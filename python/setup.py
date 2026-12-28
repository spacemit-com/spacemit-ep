#!/usr/bin/env python3
# Copyright (c) 2023 SpacemiT
from setuptools import Extension, find_packages, setup, Command
import os
import subprocess
import platform
import glob

cur_dir = os.path.dirname(os.path.realpath(__file__))


def version():
    with open(os.path.join(cur_dir, "VERSION_NUMBER"), encoding="utf-8") as f:
        content = f.read()
    return content.strip()


def install_requires():
    requires = open(os.path.join(cur_dir, "requirements.txt")).readlines()
    return requires


enable_training = False
enable_training_apis = False

packages = ["onnxruntime_ep_spacemit"]

package_data = {}
ort_libs = []
data_files = []
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Operating System :: POSIX :: Linux",
    "Topic :: Scientific/Engineering",
    "Topic :: Scientific/Engineering :: Mathematics",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Software Development",
    "Topic :: Software Development :: Libraries",
    "Topic :: Software Development :: Libraries :: Python Modules",
    "Programming Language :: Python",
    "Programming Language :: Python :: 3 :: Only",
]
if platform.system() == "Linux":
    ep_lib_path = os.path.basename(glob.glob("onnxruntime_ep_spacemit/libonnxruntime_ep_spacemit.so.*")[0])
    package_data["onnxruntime_ep_spacemit"] = [ep_lib_path, "THIRD-PARTY-NOTICES.md", "LICENSES/*.txt"] + [
        os.path.basename(path) for path in glob.glob("onnxruntime_ep_spacemit/libspacemit_core.so*")
    ]

cmd_classes = {}
ext_modules = []

setup(
    author="SpacemiT",
    version=version(),
    description="SpacemiT ONNX Runtime is a runtime accelerator for Machine Learning models on SpacemiT chips",
    long_description_content_type="text/markdown",
    platforms=["Linux"],
    name="onnxruntime-ep-spacemit",
    packages=packages,
    package_data=package_data,
    data_files=data_files,
    classifiers=classifiers,
    license="MIT License",
    keywords="onnx machine learning",
    install_requires=install_requires(),
    cmdclass=cmd_classes,
    ext_modules=ext_modules,
)
