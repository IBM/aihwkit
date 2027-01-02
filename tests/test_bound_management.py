# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for the bound management of the analog forward pass."""

from pytest import mark, skip
from torch import Tensor, full, manual_seed, rand, randn

from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.parameters.enums import (
    AnalogMVType,
    BoundManagementType,
    NoiseManagementType,
)
from aihwkit.simulator.rpu_base import cuda

IN_SIZE = 24
OUT_SIZE = 9
N_VECTORS = 40


def create_layer(mv_type: AnalogMVType, noise_management: NoiseManagementType) -> AnalogLinear:
    """Create a layer that only has a bound of the output (no noise, no discretization)."""
    rpu_config = SingleRPUConfig(device=ConstantStepDevice(w_max_dtod=0.0, w_min_dtod=0.0))
    io_par = rpu_config.forward
    io_par.mv_type = mv_type
    io_par.bound_management = BoundManagementType.ITERATIVE
    io_par.noise_management = noise_management
    io_par.nm_thres = 0.0
    io_par.inp_bound = 1.0
    io_par.inp_res = -1.0
    io_par.inp_noise = 0.0
    io_par.out_bound = 0.9
    io_par.out_res = -1.0
    io_par.out_noise = 0.0
    io_par.w_noise = 0.0
    io_par.bm_test_negative_bound = True
    io_par.max_bm_factor = 1000
    rpu_config.mapping.weight_scaling_omega = 0.0
    return AnalogLinear(IN_SIZE, OUT_SIZE, bias=False, rpu_config=rpu_config)


def create_input() -> Tensor:
    """Create vectors with different scales, so that only some of them exceed the bound."""
    scales = full((N_VECTORS, 1), 0.01)
    scales[::7] = 1.0
    scales[3::11] = 0.3
    return scales * (2 * rand(N_VECTORS, IN_SIZE) - 1)


@mark.parametrize("noise_management", [NoiseManagementType.NONE, NoiseManagementType.ABS_MAX])
@mark.parametrize(
    "mv_type",
    [
        AnalogMVType.ONE_PASS,
        AnalogMVType.POS_NEG_SEPARATE,
        AnalogMVType.POS_NEG_SEPARATE_DIGITAL_SUM,
    ],
)
@mark.parametrize("device", ["cpu", "cuda"])
def test_bound_management_keeps_result(
    device: str, mv_type: AnalogMVType, noise_management: NoiseManagementType
) -> None:
    """Without noise, the repetitions with a smaller input should not change the result."""
    if device == "cuda" and not cuda.is_compiled():
        skip("not compiled with CUDA support")

    manual_seed(4321)
    layer = create_layer(mv_type, noise_management)
    weight = 0.3 * randn(OUT_SIZE, IN_SIZE).clamp(-1.8, 1.8)
    layer.set_weights(weight)
    layer = layer.to(device)
    weight = layer.get_weights()[0]

    x_input = create_input()
    expected = x_input @ weight.cpu().T
    n_exceeded = int((expected.abs().max(dim=1).values > 0.9).sum())
    if noise_management == NoiseManagementType.NONE:
        assert 0 < n_exceeded < N_VECTORS // 2

    for _ in range(2):  # nothing of the first call should influence the second
        output = layer(x_input.to(device)).detach().cpu()
        assert output.allclose(expected, atol=1e-5), (output - expected).abs().max(dim=1)

    # a single vector does not use the same GPU kernels
    output = layer(x_input[:1].to(device)).detach().cpu()
    assert output.allclose(expected[:1], atol=1e-5)
