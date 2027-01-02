Installation
============

Python version requirements
---------------------------

The latest version of aihwkit requires **Python 3.12, 3.13 or 3.14**. Older
Python versions are not supported. With an older interpreter, ``pip`` either
installs an old release of aihwkit or fails with an error.

Installing with pip
-------------------

The preferred way to install this package is by using the `Python package index`_.
Before you install, check that your Python interpreter is a supported version::

    python3 --version   # must print Python 3.12.x, 3.13.x or 3.14.x

If your system Python is older, install a supported version first (for example
with ``pyenv``, your system package manager or the installers from python.org).
We recommend installing into a virtual environment created with that
interpreter::

    python3.12 -m venv aihwkit_env      # or python3.13 / python3.14
    source aihwkit_env/bin/activate     # on Windows: aihwkit_env\Scripts\activate
    python -m pip install --upgrade pip
    python -m pip install aihwkit

Running ``python -m pip`` instead of plain ``pip`` ensures the package is
installed for the interpreter you just checked.

Installing with Conda
---------------------

This package can also be installed using the ``Conda`` package for AIHWKIT
available in Conda-forge. Create and activate an environment with a
supported Python version (3.12, 3.13 or 3.14), then install the package::

    conda create -n aihwkit_env python=3.12   # or python=3.13 / python=3.14
    conda activate aihwkit_env
    conda install -c conda-forge aihwkit      # CPU, or aihwkit-gpu for GPU

Installing from source
----------------------

To compile the library for your environment, install it from a clone of the
repository. The first command installs the dependencies and is only needed once,
the second one compiles the library::

    git clone https://github.com/IBM/aihwkit.git
    cd aihwkit
    pip install -e .
    pip install -e . --no-build-isolation                # CPU, or
    USE_CUDA=ON pip install -e . --no-build-isolation    # GPU

See :doc:`developer_install` for the requirements and all options.

Using Docker
------------

For GPU support, you can also build a ``docker`` container following the `CUDA Dockerfile instructions`_.
You can then run a GPU enabled docker container using the following command from your project directory ::

    docker run --rm -it --gpus all -v $(pwd):$HOME --name aihwkit aihwkit:cuda bash

.. note::
    Please refer to the :doc:`developer_install` page for instructions on how to
    compile the library for your environment in case you encounter errors during
    installing from pip.

Requirements
------------

The package requires the following runtime libraries to be installed in your
system:

* `OpenBLAS`_: 0.3.3+ (not needed when compiled with ``MKL``, or with ``Accelerate`` on macOS)
* `CUDA Toolkit`_: 12.0+ (only required for the GPU-enabled simulator [#f1]_)

.. note::
    Please note that the pip wheels are compiled against a specific ``PyTorch``
    version, and might not load with a different one. In this case, please refer
    to the :doc:`developer_install` section in order to compile the library for
    your ``PyTorch`` version. More details about the ``PyTorch`` compatibility
    can be found in this `issue`_.

Optional features
-----------------

The package contains optional functionality that is not installed as part of
the default installed. In order to install the extra dependencies, the
recommended way is by specifying the extra dependencies, for example for
plotting::

    pip install "aihwkit[visualization]"

The available extras are ``visualization``, ``fitting`` (device model fitting),
``examples`` and ``dev`` (tests and lint checks).

Verifying the installation
--------------------------

If the library was installed correctly, you can use the following snippet for
creating an analog layer and predicting the output::

    from torch import Tensor
    from aihwkit.nn import AnalogLinear

    model = AnalogLinear(2, 2)
    model(Tensor([[0.1, 0.2], [0.3, 0.4]]))

If you encounter any issues during the installation or executing the snippet,
please refer to the :doc:`advanced_install` section for more details and don't
hesitate on using the `issue tracker`_ for additional support.

Next Steps
----------

You can read more about the PyTorch layers in the :doc:`using_pytorch`
section, and about the internal analog tiles in the :doc:`using_simulator`
section.

.. [#f1] Note that GPU support is not available in OSX, as it depends on a
   platform that has official CUDA support.

.. _OpenBLAS: https://www.openblas.net
.. _CUDA Toolkit: https://developer.nvidia.com/accelerated-computing-toolkit
.. _issue tracker: https://github.com/IBM/aihwkit/issues
.. _issue: https://github.com/IBM/aihwkit/issues/52
.. _Python package index: https://pypi.org/project/aihwkit/
.. _CUDA Dockerfile instructions: https://github.com/IBM/aihwkit/blob/master/docs/source/developer_install.rst#via-cuda-enabled-docker-image
