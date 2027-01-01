# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Setup.py for `aihwkit`."""

import importlib.util
import os
import re
import shlex
import subprocess
import sys

from setuptools import find_packages
from skbuild import setup

INSTALL_REQUIRES = [
    "torch{}".format(os.getenv("TORCH_VERSION_SPECIFIER", ">=1.9")),
    "torchvision",
    "scipy",
    "requests>=2.25,<3",
    "numpy>=1.22",
    "protobuf>=4.21.6",
]


def get_version() -> str:
    """Get the package version, with a ``+cu<AIHWKIT_CUDA_VERSION>`` label if that is set."""
    version_path = os.path.join(os.path.dirname(__file__), "src", "aihwkit", "VERSION.txt")
    with open(version_path, encoding="utf-8") as version_file:
        version = version_file.read().strip()

    cuda_version = os.getenv("AIHWKIT_CUDA_VERSION")
    if cuda_version:
        version = f"{version}+cu{cuda_version}"

    return version


def get_long_description() -> str:
    """Get the package long description."""
    readme_path = os.path.join(os.path.dirname(__file__), "README.md")
    with open(readme_path, encoding="utf-8") as readme_file:
        return readme_file.read().strip()


def detect_cuda_architectures() -> str:
    """Return the architectures of the installed GPUs, e.g. ``"89"`` or ``"80;90"``.

    Returns an empty string if they cannot be determined with ``nvidia-smi``.
    """
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=True,
            text=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""

    capabilities = {line.strip() for line in output.splitlines()}
    architectures = {
        int(cap.replace(".", "")) for cap in capabilities if re.fullmatch(r"\d+\.\d", cap)
    }
    return ";".join(str(arch) for arch in sorted(architectures))


def get_editable_cmake_args() -> str:
    """Return ``CMAKE_ARGS`` with the defaults for the editable install prepended.

    The options given by the user come last, and thus take precedence.
    """
    # Always pass USE_CUDA, as cmake ignores a changed environment variable once cached.
    cmake_args = [f"-DUSE_CUDA={os.getenv('USE_CUDA') or 'OFF'}"]

    architectures = detect_cuda_architectures()
    if architectures:
        print(f"Detected CUDA architectures: {architectures}", flush=True)
        cmake_args.append(f"-DRPU_CUDA_ARCHITECTURES={architectures}")

    return " ".join([shlex.join(cmake_args), os.getenv("CMAKE_ARGS", "")]).strip()


def build_inplace_for_editable_install() -> None:
    """Compile the C++/CUDA library in the source tree for ``pip install -e``.

    ``pip install -e`` uses the setuptools ``editable_wheel`` command, for which
    scikit-build does not run ``cmake``. Hence run the in-place build explicitly.
    ``USE_CUDA=ON`` in the environment enables CUDA, compiled for the GPUs of this
    machine. Other ``cmake`` options can be set with the ``CMAKE_ARGS`` variable.
    """
    if "editable_wheel" not in sys.argv:
        return

    if importlib.util.find_spec("torch") is None:
        # Always the case with build isolation: only install the dependencies.
        print(
            "WARNING: torch is not available at build time, skipping the compilation of aihwkit. "
            "Install torch first and use `pip install -e . --no-build-isolation` to compile it.",
            file=sys.stderr,
        )
        return

    result = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        env={**os.environ, "CMAKE_ARGS": get_editable_cmake_args()},
        check=False,
    )
    if result.returncode != 0:
        sys.exit("ERROR: compiling aihwkit for the editable install failed (see output above).")


build_inplace_for_editable_install()

setup(
    name="aihwkit",
    version=get_version(),
    description="IBM Analog Hardware Acceleration Kit",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/IBM/aihwkit",
    author="IBM Research",
    author_email="aihwkit@us.ibm.com",
    license="MIT",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Environment :: Console",
        "Environment :: GPU :: NVIDIA CUDA",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Typing :: Typed",
    ],
    keywords=[
        "ai",
        "analog",
        "rpu",
        "torch",
        "memristor",
        "pcm",
        "reram",
        "crossbar",
        "in-memory",
        "nvm",
        "non-von-neumann",
        "non-volatile memory",
        "phase-change material",
    ],
    package_dir={"": "src"},
    packages=find_packages("src"),
    package_data={"aihwkit": ["VERSION.txt"]},
    install_requires=INSTALL_REQUIRES,
    python_requires=">=3.12",
    zip_safe=False,
    extras_require={
        "visualization": ["matplotlib>=3.0"],
        "fitting": ["lmfit"],
        "bert": ["transformers", "evaluate", "datasets", "wandb", "tensorboard"],
    },
)
