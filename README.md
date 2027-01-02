# IBM Analog Hardware Acceleration Kit

![PyPI](https://img.shields.io/pypi/v/aihwkit)
[![test-and-lint](https://github.com/IBM/aihwkit/actions/workflows/test-and-lint.yml/badge.svg?branch=master)](https://github.com/IBM/aihwkit/actions/workflows/test-and-lint.yml)
[![Documentation Status](https://readthedocs.org/projects/aihwkit/badge/?version=latest)](https://aihwkit.readthedocs.io/en/latest/?badge=latest)
![PyPI - License](https://img.shields.io/pypi/l/aihwkit)
[![arXiv](https://img.shields.io/badge/arXiv-2104.02184-green.svg)](https://arxiv.org/abs/2104.02184)

## Looking for fast hardware-aware training?

Try [**AIHWKit-Lightning**](https://github.com/IBM/aihwkit-lightning): a fast
and scalable toolkit for hardware-aware training of large neural networks on
Analog In-Memory Computing (AIMC) hardware. It is the go-to option when
training speed and scale are what you need.

## Description

_IBM Analog Hardware Acceleration Kit_ is an open source Python toolkit for
exploring and using the capabilities of in-memory computing devices in the
context of artificial intelligence.

> :warning: This library is currently in beta and under active development.
> Please be mindful of potential issues and keep an eye for improvements,
> new features and bug fixes in upcoming versions.

The toolkit consists of two main components:

### Pytorch integration

A series of primitives and features that allow using the toolkit within
[`PyTorch`]:

* Analog neural network modules (fully connected layer, 1d/2d/3d convolution
  layers, LSTM layer, sequential container).
* Analog training using torch training workflow:
  * Analog torch optimizers (SGD).
  * Analog in-situ training using customizable device models and algorithms
    (Tiki-Taka).
* Analog inference using torch inference workflow:
  * State-of-the-art statistical model of a phase-change memory (PCM) array
    calibrated on hardware measurements from a 1 million PCM devices chip.
  * Hardware-aware training with hardware non-idealities and noise
    included in the forward pass to make the trained models more
    robust during inference on Analog hardware.

### Analog devices simulator

A high-performant (CUDA-capable) C++ simulator that allows for
simulating a wide range of analog devices and crossbar configurations
by using abstract functional models of material characteristics with
adjustable parameters. Features include:

* Forward pass output-referred noise and device fluctuations, as well
  as adjustable ADC and DAC discretization and bounds
* Stochastic update pulse trains for rows and columns with finite
  weight update size per pulse coincidence
* Device-to-device systematic variations, cycle-to-cycle noise and
  adjustable asymmetry during analog update
* Adjustable device behavior for exploration of material specifications for
  training and inference
* State-of-the-art dynamic input scaling, bound management, and update
  management schemes

### Other features

Along with the two main components, the toolkit includes other
functionalities such as:

* A library of device presets that are calibrated to real hardware data and
  based on models in the literature, along with a configuration that specifies a particular device and optimizer choice.
* A module for executing high-level use cases ("experiments"), such as neural
  network training with minimal code overhead.
* A utility to automatically convert a downloaded model (e.g., pre-trained) to its equivalent Analog
  model by replacing all linear/conv layers to Analog layers (e.g., for convenient hardware-aware training).
* Integration with the [AIHW Composer] platform, a no-code web experience that allows executing
  experiments in the cloud.

## How to cite?

In case you are using the _IBM Analog Hardware Acceleration Kit_ for
your research, please cite the AICAS21 paper that describes the toolkit:

> Malte J. Rasch, Diego Moreda, Tayfun Gokmen, Manuel Le Gallo, Fabio Carta,
> Cindy Goldberg, Kaoutar El Maghraoui, Abu Sebastian, Vijay Narayanan.
> ["A flexible and fast PyTorch toolkit for simulating training and inference on
> analog crossbar arrays"](https://ieeexplore.ieee.org/abstract/document/9458494) (2021 IEEE 3rd International Conference on Artificial Intelligence Circuits and Systems)
>

## Usage

### Training example

```python
from torch import Tensor
from torch.nn.functional import mse_loss

# Import the aihwkit constructs.
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD

x = Tensor([[0.1, 0.2, 0.4, 0.3], [0.2, 0.1, 0.1, 0.3]])
y = Tensor([[1.0, 0.5], [0.7, 0.3]])

# Define a network using a single Analog layer.
model = AnalogLinear(4, 2)

# Use the analog-aware stochastic gradient descent optimizer.
opt = AnalogSGD(model.parameters(), lr=0.1)
opt.regroup_param_groups(model)

# Train the network.
for epoch in range(10):
    pred = model(x)
    loss = mse_loss(pred, y)
    loss.backward()

    opt.step()
    print('Loss error: {:.16f}'.format(loss))
```

You can find more examples in the [`examples/`] folder of the project, and
more information about the library in the [documentation]. Please note that
the examples have some additional dependencies - you can install them via
`pip install "aihwkit[examples]"`.
You can find interactive notebooks and tutorials in the [`notebooks/`] directory.

### Further reading

We also recommend to take a look at the tutorial article that
describes the usage of the toolkit that can be found here:

> Manuel Le Gallo, Corey Lammie, Julian Buechel, Fabio Carta, Omobayode Fagbohungbe,
> Charles Mackin, Hsinyu Tsai, Vijay Narayanan, Abu Sebastian, Kaoutar El Maghraoui,
> Malte J. Rasch.
> ["Using the IBM Analog In-Memory Hardware Acceleration Kit for Neural Network Training and Inference"](https://doi.org/10.1063/5.0168089)
> (APL Machine Learning Journal:1(4) 2023)
>


## What is Analog AI?

In traditional hardware architecture, computation and memory are siloed in
different locations. Information is moved back and forth between computation
and memory units every time an operation is performed, creating a limitation
called the [von Neumann bottleneck].

Analog AI delivers radical performance improvements by combining compute and
memory in a single device, eliminating the von Neumann bottleneck. By leveraging
the physical properties of memory devices, computation happens at the same place
where the data is stored. Such in-memory computing hardware increases the speed
and energy efficiency needed for next-generation AI workloads.

## What is an in-memory computing chip?

An in-memory computing chip typically consists of multiple arrays of memory
devices that communicate with each other. Many types of memory devices such as
[phase-change memory] (PCM), [resistive random-access memory] (RRAM), and
[Flash memory] can be used for in-memory computing.

Memory devices have the ability to store synaptic weights in their analog
charge (Flash) or conductance (PCM, RRAM) state. When these devices are arranged
in a crossbar configuration, it allows to perform an analog matrix-vector
multiplication in a single time step, exploiting the advantages of analog
storage capability and [Kirchhoff’s circuits laws]. You can learn more about
it in our [online demo].

In deep learning, data propagation through multiple layers of a neural network
involves a sequence of matrix multiplications, as each layer can be represented
as a matrix of synaptic weights. The devices are arranged in multiple crossbar
arrays, creating an artificial neural network where all matrix multiplications
are performed in-place in an analog manner. This structure allows to run deep
learning models at reduced energy consumption.

## Awards and Media Mentions

* IBM Research blog: [Open-sourcing analog AI simulation]: <https://research.ibm.com/blog/analog-ai-for-efficient-computing>
* We are proud to share that the AIHWKIT and the companion cloud composer received the IEEE OPEN SOURCE SCIENCE [award] in 2023.
  <img width="817" alt="IEEE Award" src="https://github.com/IBM/aihwkit/assets/7916630/bd3347fe-49c0-4aa2-ba6e-455b0e2a91ce">

## Installation

### Python version requirements

The latest version of aihwkit requires **Python 3.12, 3.13 or 3.14**. Older
Python versions are not supported. With an older interpreter, `pip` either
installs an old release of aihwkit or fails with an error.

### Installing from PyPI

The preferred way to install this package is by using the
[Python package index]. Before you install, check that your Python
interpreter is a supported version:

```shell
python3 --version   # must print Python 3.12.x, 3.13.x or 3.14.x
```

If your system Python is older, install a supported version (for example with
[pyenv](https://github.com/pyenv/pyenv), your system package manager or the
installers from [python.org](https://www.python.org/downloads/)). We recommend
installing into a virtual environment created with that interpreter:

```shell
python3.12 -m venv aihwkit_env      # or python3.13 / python3.14
source aihwkit_env/bin/activate     # on Windows: aihwkit_env\Scripts\activate
python -m pip install --upgrade pip
python -m pip install aihwkit
```

Running `python -m pip` instead of plain `pip` ensures the package is installed
for the interpreter you just checked.

### Conda-based Installation
There is a conda package for aihwkit available in conda-forge. It can be
installed in a conda environment on Linux, or on WSL on Windows.

Create and activate an environment with a supported Python version
(3.12, 3.13 or 3.14), then install the package:

```shell
conda create -n aihwkit_env python=3.12   # or python=3.13 / python=3.14
conda activate aihwkit_env
conda install -c conda-forge aihwkit-gpu  # GPU, or aihwkit for CPU-only
```

If you encounter any issues during download, please take a look at the
[advanced installation] guide.

### Installation from Source

To compile the package for your environment, or to work on its code, install it
in editable mode. This needs a C++ compiler and OpenBLAS (e.g.
`sudo apt-get install libopenblas-dev` on Ubuntu), and for GPU support the CUDA
toolkit and a `torch` built for the same CUDA version.

```shell
git clone https://github.com/IBM/aihwkit.git
cd aihwkit
pip install -e .                                     # once, installs the dependencies

# Then compile, with one of:
pip install -e . --no-build-isolation                # CPU
USE_CUDA=ON pip install -e . --no-build-isolation    # GPU, for the architecture of your GPU
CMAKE_ARGS="-DRPU_BLAS=Accelerate" pip install -e . --no-build-isolation    # macOS without OpenBLAS
```

Run the second command again after changing C++ or CUDA code; only the changed
files are recompiled. See the [development setup] guide for the requirements and
all options, such as using MKL or compiling for other GPU architectures.

### Docker Installation 

For GPU support, you can also build a docker container following the [CUDA Dockerfile instructions].
You can then run a GPU enabled docker container using the follwing command from your peoject dircetory

```shell
docker run --rm -it --gpus all -v $(pwd):$HOME --name aihwkit aihwkit:cuda bash
```

## Running on AMD GPUs (ROCm/HIP)

The `RPUCuda` backend is not limited to NVIDIA hardware: the analog tile
simulator can also be built for AMD GPUs through ROCm/HIP. The port adds an
optional `USE_HIP` build that compiles the existing CUDA-spelled device sources
against HIP, hipBLAS, hipRAND and hipCUB via a single compatibility header, so
the simulator kernels (including the stochastic pulse trains of the analog
update) run natively on AMD GPUs. The CUDA path is untouched and both builds are
mutually exclusive.

From Python nothing changes: analog tiles are moved to the GPU with the usual
`.cuda()` calls, and `aihwkit.simulator.rpu_base.cuda.is_compiled()` reports the
GPU build as usual.

This work is proposed upstream in [aihwkit PR #770] and is maintained by AMD in
a separate fork, [AMD-Ecosystem/aihwkit], on the `moat-port` branch:

```shell
git clone -b moat-port https://github.com/AMD-Ecosystem/aihwkit.git
cd aihwkit
python setup.py build_ext --inplace -j16 \
    -DUSE_HIP=ON -DUSE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx90a \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
```

Set `-DCMAKE_HIP_ARCHITECTURES` to the `gfx` target of your card, which you can
look up with:

```shell
rocminfo | grep -m1 -o 'gfx[0-9a-f]*'
```

Depending on the environment you may also need `-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++`,
`-DCMAKE_PREFIX_PATH` pointing at both the `torch` cmake directory and `/opt/rocm`,
and `-DRPU_CXX_STANDARD=20` for recent PyTorch headers.

The port has been validated against the CPU tiles with the tile, bindings, torch
and inference test suites on:

| GPU               | Architecture               | OS / ROCm          |
| ----------------- | -------------------------- | ------------------ |
| Instinct MI250X   | `gfx90a` (CDNA2, wave64)   | Linux, ROCm 7.2.1  |
| Radeon Pro W7800  | `gfx1100` (RDNA3, wave32)  | Linux, ROCm 7.2.1  |
| Radeon RX 9070 XT | `gfx1201` (RDNA4, wave32)  | Windows, ROCm 7.14 |

Wave32 (RDNA) and wave64 (CDNA) devices produce the same pulse stream as the
CUDA build, as the warp-level primitives used by the bit line maker are mapped
to width-32 logical warp operations.

## Authors

IBM Research has developed IBM Analog Hardware Acceleration Kit,
with Malte Rasch, Diego Moreda, Fabio Carta, Julian Büchel, Corey Lammie, Charles Mackin, Kim Tran, Tayfun Gokmen, Manuel Le Gallo-Bourdeau, and Kaoutar El Maghraoui
as the initial core authors, along with many [contributors].

You can contact us by opening a new issue in the repository or alternatively
at the ``aihwkit@us.ibm.com`` email address.

## License

This project is licensed under [MIT License].

[MIT License 2.0]: LICENSE.txt
[Python package index]: https://pypi.org/project/aihwkit
[`PyTorch`]: https://pytorch.org/

[`examples/`]: examples/
[`notebooks/`]: notebooks/
[documentation]: https://aihwkit.readthedocs.io/
[contributors]: https://github.com/IBM/aihwkit/graphs/contributors
[advanced installation]: https://aihwkit.readthedocs.io/en/latest/advanced_install.html
[development setup]: https://aihwkit.readthedocs.io/en/latest/developer_install.html

[von Neumann bottleneck]: https://en.wikipedia.org/wiki/Von_Neumann_architecture#Von_Neumann_bottleneck
[phase-change memory]: https://en.wikipedia.org/wiki/Phase-change_memory
[resistive random-access memory]: https://en.wikipedia.org/wiki/Resistive_random-access_memory
[Flash memory]: https://en.wikipedia.org/wiki/Flash_memory
[Kirchhoff’s circuits laws]: https://en.wikipedia.org/wiki/Kirchhoff%27s_circuit_laws
[online demo]: https://aihw-composer.draco.res.ibm.com/analog-ai
[AIHW Composer]: https://aihw-composer.draco.res.ibm.com
[award]: https://conferences.computer.org/services/2023/awards/
[CUDA Dockerfile instructions]: https://github.com/IBM/aihwkit/blob/master/docs/source/developer_install.rst#via-cuda-enabled-docker-image
[aihwkit PR #770]: https://github.com/IBM/aihwkit/pull/770
[AMD-Ecosystem/aihwkit]: https://github.com/AMD-Ecosystem/aihwkit
