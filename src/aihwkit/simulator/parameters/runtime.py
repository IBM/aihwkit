# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

# pylint: disable=too-many-instance-attributes
# pylint: disable=too-many-lines

"""Runtime parameters for settings at simulation time."""

from dataclasses import dataclass
from typing import Union
from aihwkit.exceptions import ConfigError
from .helpers import _PrintableMixin
from .enums import RPUDataType


@dataclass
class RuntimeParameter(_PrintableMixin):
    """Parameter that define the analog-matvec (forward / backward) and
    peripheral digital input-output behavior.

    Here one can enable analog-digital conversion, dynamic input
    scaling, and define the properties of the analog-matvec
    computations, such as noise and non-idealities (e.g. IR-drop).
    """

    data_type: RPUDataType = RPUDataType.FLOAT
    """Data type to use for the C++ bindings and simulations.
    """

    on_the_fly_bindings: bool = False
    """Enable on the fly generation of some parameter bindings.

    For some post update steps (e.g. for inference tile), parameter
    bindings are generated on the fly. This is only useful if these
    parameters are vary during training and is turned off by default
    for performance reason (which typically is not supported as the
    `RPUConfig` is considered fixed once the analog tile is
    instantiated).

    If indeed parameters (e.g. ``WeightClipParameter``,
    ``WeightModifierParameter``, and ``WeightRemapParameter``) vary
    during training, this options as to be turned off to re-generate
    the bindings on the fly (that is each mini-batch).

    """

    offload_input: bool = False
    """Whether to offload the stored input for the update pass on
    CPU to save GPU memory.
    """

    offload_gradient: bool = False
    """Whether to offload the stored gradient for the update pass on
    CPU to save GPU memory.

    Note:
       Only for in case tiles are simulated with RPUCuda library.
    """

    procedural_params: Union[bool, str] = False
    """Generate static device-to-device (D2D) parameters on the fly using a
    counter-based PRNG (Philox4x32-7) instead of storing per-weight arrays in
    host RAM and GPU VRAM.

    Supported values:
       - ``False`` or ``"off"`` (default): Store per-weight parameter arrays
         explicitly (legacy behavior).
       - ``True`` or ``"on"``: Strictly procedural; avoids allocating static D2D
         parameter arrays and raises an error if ``set_hidden_parameters`` is
         called or if a device does not support procedural mode.
       - ``"auto"``: Start procedurally for all supported devices; automatically
         materialize stored parameter arrays if ``set_hidden_parameters`` is
         called with user-defined values, and fall back to stored mode for
         devices that do not support procedural generation.
    """

    def get_procedural_params_mode(self) -> int:
        """Return integer ProceduralParamsMode enum value (0=Off, 1=On, 2=Auto)."""
        val = self.procedural_params
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, str):
            low = val.lower()
            if low == "off":
                return 0
            if low == "on":
                return 1
            if low == "auto":
                return 2
        raise ConfigError(
            f"Invalid runtime.procedural_params value '{val}'. "
            "Expected False, True, 'off', 'on', or 'auto'."
        )
