# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for the gradient at the output bound, and for the inputs of the analog update."""

# pylint: disable=missing-function-docstring, redefined-outer-name

from typing import Any

from pytest import fixture, mark, skip
from torch import Tensor, allclose, equal, manual_seed, nn, rand, randn, where, zeros_like

from aihwkit.nn import AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import ConstantStepDevice, SingleRPUConfig
from aihwkit.simulator.parameters.enums import BoundManagementType, NoiseManagementType
from aihwkit.simulator.rpu_base import cuda

OUT_BOUND = 0.5


@fixture(params=["cpu", "cuda"])
def device(request: Any) -> str:
    if request.param == "cuda" and not cuda.is_compiled():
        skip("not compiled with CUDA support")
    return request.param


def create_rpu_config(omega: float, learn_out_scaling: bool) -> SingleRPUConfig:
    """Forward pass that only clips the output."""
    rpu_config = SingleRPUConfig(device=ConstantStepDevice(w_max_dtod=0, w_min_dtod=0))
    for io_pars in (rpu_config.forward, rpu_config.backward):
        io_pars.inp_res = io_pars.out_res = -1
        io_pars.inp_bound = 0
        io_pars.out_noise = 0.0
        io_pars.noise_management = NoiseManagementType.NONE
        io_pars.bound_management = BoundManagementType.NONE
    rpu_config.forward.out_bound = OUT_BOUND
    rpu_config.backward.is_perfect = True
    rpu_config.mapping.weight_scaling_omega = omega
    rpu_config.mapping.learn_out_scaling = learn_out_scaling
    return rpu_config


@mark.parametrize("bias", [True, False])
@mark.parametrize("omega", [0.0, 0.6])
@mark.parametrize("learn_out_scaling", [True, False])
def test_gradient_is_zero_at_bound(
    device: str, bias: bool, omega: float, learn_out_scaling: bool
) -> None:
    """The gradient must not pass outputs that are clipped."""
    manual_seed(123)
    layer = AnalogLinear(
        6, 5, bias=bias, rpu_config=create_rpu_config(omega, learn_out_scaling)
    ).to(device)
    weight = 0.5 * (2 * rand(5, 6) - 1)
    layer.set_weights(weight, 0.1 * rand(5) if bias else None)
    analog_tile = next(layer.analog_tiles())
    scales = analog_tile.get_scales()
    scales = 1.0 if scales is None else scales.detach().view(1, -1).to(device)

    x_input = randn(20, 6, device=device, requires_grad=True)
    d_input = randn(20, 5, device=device)
    layer(x_input).backward(d_input)

    weight = layer.get_weights()[0].to(device)
    raw_output = (x_input.detach() @ weight.t()) / scales
    clipped = raw_output.abs() >= 0.999 * OUT_BOUND
    assert clipped.any() and not clipped.all()
    expected = where(clipped, zeros_like(d_input), d_input) @ weight
    assert allclose(x_input.grad, expected, atol=1e-5)


@mark.parametrize("conv", [True, False])
@mark.parametrize("bias", [True, False])
def test_inplace_activation(device: str, conv: bool, bias: bool) -> None:
    """An in-place activation after the layer does not change the gradient."""
    manual_seed(123)
    rpu_config = create_rpu_config(0.0, False)
    layer = (
        AnalogConv2d(2, 5, kernel_size=3, bias=bias, rpu_config=rpu_config)
        if conv
        else AnalogLinear(6, 5, bias=bias, rpu_config=rpu_config)
    ).to(device)
    x_input = randn(*((4, 2, 6, 6) if conv else (20, 6)), device=device)

    def get_gradient(inplace: bool) -> Tensor:
        x_grad = x_input.clone().requires_grad_()
        nn.ReLU(inplace=inplace)(layer(x_grad)).sum().backward()
        return x_grad.grad

    # on the GPU, the overlapping patches of a convolution are summed in a random order
    assert allclose(get_gradient(True), get_gradient(False), atol=1e-5)


@mark.parametrize("n_forward", [1, 3])
def test_update_does_not_change_inputs(device: str, n_forward: int) -> None:
    """The update uses the vectors of all forward passes, and does not overwrite them."""
    manual_seed(123)
    rpu_config = create_rpu_config(0.0, False)
    rpu_config.forward.is_perfect = True
    rpu_config.device.dw_min_dtod = rpu_config.device.dw_min_std = 0.0
    rpu_config.device.up_down_dtod = 0.0
    layer = AnalogLinear(4, 3, bias=False, rpu_config=rpu_config).to(device)
    optimizer = AnalogSGD(layer.parameters(), lr=0.01)
    inputs = [rand(8, 4, device=device) for _ in range(n_forward)]
    copies = [x_input.clone() for x_input in inputs]
    weight = layer.get_weights()[0].clone()
    for x_input in inputs:
        layer(x_input).sum().backward()
    gradients = next(layer.analog_tiles()).analog_ctx.analog_grad_output
    optimizer.step()

    assert len(gradients) == n_forward
    assert all(equal(a, b) for a, b in zip(inputs, copies))
    assert all((gradient == 1.0).all() for gradient in gradients)
    expected = -0.01 * sum(x_input.sum(dim=0) for x_input in copies).cpu()
    change = (layer.get_weights()[0] - weight).cpu()
    assert allclose(change, expected.expand(3, 4), atol=0.03)
