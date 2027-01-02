# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Setup.py for `aihwkit`."""

import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from functools import partial

from setuptools import find_packages, setup as setuptools_setup

try:
    from skbuild import setup as skbuild_setup
except ImportError as error:
    sys.exit(
        f"ERROR: {error}. The build requirements of aihwkit are not installed, and pip does not "
        "install them with --no-build-isolation. Run `pip install -e .` once to install all "
        "dependencies, and then `pip install -e . --no-build-isolation` to compile."
    )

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


def move_build_options_to_environment() -> None:
    """Move ``-D<option>`` and ``-j<jobs>`` from the command line to the environment.

    Only ``scikit-build < 1`` accepts them on the command line of ``setup.py``, whereas all
    versions support the ``CMAKE_ARGS`` and ``CMAKE_BUILD_PARALLEL_LEVEL`` variables.
    """
    cmake_args = [arg for arg in sys.argv[1:] if re.match(r"-D\w", arg)]
    jobs = [arg for arg in sys.argv[1:] if re.fullmatch(r"-j\d+", arg)]
    sys.argv[1:] = [arg for arg in sys.argv[1:] if arg not in cmake_args + jobs]

    if cmake_args:
        os.environ["CMAKE_ARGS"] = f"{os.getenv('CMAKE_ARGS', '')} {shlex.join(cmake_args)}"
    if jobs:
        os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = jobs[-1][2:]


def compile_inplace() -> None:
    """Compile the C++/CUDA library and install it in the source tree with ``cmake``.

    This calls ``cmake`` directly, as scikit-build does not run it for ``pip install -e`` in
    versions < 1, and always recompiles all files in versions >= 1.

    ``USE_CUDA=ON`` in the environment enables CUDA, compiled for the GPUs of this machine.
    Other ``cmake`` options can be set with the ``CMAKE_ARGS`` variable.
    """
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None or not torch_spec.submodule_search_locations:
        # Always the case with build isolation: only install the dependencies.
        print(
            "WARNING: torch is not available at build time, skipping the compilation of aihwkit. "
            "Install torch first and use `pip install -e . --no-build-isolation` to compile it.",
            file=sys.stderr,
        )
        return
    torch_path = torch_spec.submodule_search_locations[0]

    # Find the tools of the Python environment, also if it is not activated.
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), env.get("PATH", "")])
    if shutil.which("ninja", path=env["PATH"]):
        env.setdefault("CMAKE_GENERATOR", "Ninja")
    cmake = shutil.which("cmake", path=env["PATH"])
    if cmake is None:
        sys.exit("ERROR: cmake is needed for compiling aihwkit. Run `pip install cmake`.")

    cmake_args = [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DPython3_EXECUTABLE={sys.executable}",
        f"-DTorch_DIR={os.path.join(torch_path, 'share', 'cmake', 'Torch')}",
    ]
    if os.getenv("USE_CUDA"):
        cmake_args.append(f"-DUSE_CUDA={os.environ['USE_CUDA']}")
    architectures = detect_cuda_architectures()
    if architectures:
        print(f"Detected CUDA architectures: {architectures}", flush=True)
        cmake_args.append(f"-DRPU_CUDA_ARCHITECTURES={architectures}")
    # The last one of repeated options is used, so the ones given by the user take precedence.
    cmake_args += shlex.split(os.getenv("CMAKE_ARGS", ""))

    # Start from scratch if the options changed, as cmake keeps the previous ones otherwise.
    build_dir = os.path.join("_skbuild", f"inplace-{sysconfig.get_config_var('SOABI')}")
    args_path = os.path.join(build_dir, "aihwkit_cmake_args.txt")
    if os.path.exists(build_dir):
        previous_args = None
        if os.path.exists(args_path):
            with open(args_path, encoding="utf-8") as args_file:
                previous_args = args_file.read()
        if previous_args != shlex.join(cmake_args):
            shutil.rmtree(build_dir)
    os.makedirs(build_dir, exist_ok=True)
    with open(args_path, "w", encoding="utf-8") as args_file:
        args_file.write(shlex.join(cmake_args))

    for command in (
        [cmake, "-S", ".", "-B", build_dir, "--no-warn-unused-cli", *cmake_args],
        [cmake, "--build", build_dir, "--config", "Release"],
        [cmake, "--install", build_dir, "--config", "Release", "--prefix", "src"],
    ):
        print(shlex.join(command), flush=True)
        if subprocess.run(command, env=env, check=False).returncode != 0:
            sys.exit("ERROR: compiling aihwkit failed (see output above).")


move_build_options_to_environment()

if "editable_wheel" in sys.argv or ("build_ext" in sys.argv and {"--inplace", "-i"} & {*sys.argv}):
    compile_inplace()
    # The library is compiled already, so scikit-build is not needed.
    setup = setuptools_setup
else:
    # The cmake install destinations are relative to the `src` folder.
    setup = partial(skbuild_setup, cmake_install_dir="src")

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
