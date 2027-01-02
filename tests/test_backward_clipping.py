# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for the gradient at the output bound, and for the inputs of the analog update."""

# pylint: disable=missing-function-docstring, redefined-outer-name

from typing import Any

from pytest import fixture, mark, skip
from torch import Tensor, allclose, clamp, equal, manual_seed, nn, rand, randn, where, zeros_like

from aihwkit.nn import AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import (
    ConstantStepDevice,
    InferenceRPUConfig,
    SingleRPUConfig,
    TorchInferenceRPUConfig,
)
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


@mark.parametrize("mode", ["is_perfect", "abs_max_nm"])
def test_no_spurious_out_bound_clipping(device: str, mode: str) -> None:
    """is_perfect and noise-managed forwards must not clip gradients at raw out_bound."""
    manual_seed(7)
    rpu_config = create_rpu_config(0.0, False)
    rpu_config.forward.out_bound = 0.5
    if mode == "is_perfect":
        rpu_config.forward.is_perfect = True
    else:
        rpu_config.forward.noise_management = NoiseManagementType.ABS_MAX
        rpu_config.forward.bound_management = BoundManagementType.NONE
        rpu_config.forward.inp_bound = 1.0  # required by ABS_MAX noise management
        rpu_config.forward.out_bound = 12.0  # normalized |z| << 12, but raw |y| >> 12

    layer = AnalogLinear(6, 5, bias=False, rpu_config=rpu_config).to(device)
    weight = 0.5 * (2 * rand(5, 6) - 1)
    layer.set_weights(weight)

    # Large inputs ensure |y| >> out_bound even though no output saturation occurs
    x_input = (30.0 * randn(16, 6, device=device)).requires_grad_(True)
    d_input = randn(16, 5, device=device)
    out = layer(x_input)
    assert out.detach().abs().max().item() > rpu_config.forward.out_bound
    out.backward(d_input)

    expected = d_input @ layer.get_weights()[0].to(device)
    assert allclose(x_input.grad, expected, atol=1e-4)


def test_inference_tile_input_and_output_bound_grads(device: str) -> None:
    """InferenceTile x.grad and weight.grad match autograd for inp_bound and out_bound."""
    manual_seed(42)
    rpu_config = InferenceRPUConfig()
    rpu_config.forward.is_perfect = False
    rpu_config.forward.inp_res = -1
    rpu_config.forward.out_res = -1
    rpu_config.forward.out_noise = 0.0
    rpu_config.forward.inp_bound = 0.8
    rpu_config.forward.out_bound = 0.6
    rpu_config.forward.noise_management = NoiseManagementType.NONE
    rpu_config.forward.bound_management = BoundManagementType.NONE
    rpu_config.backward.is_perfect = True

    layer = AnalogLinear(6, 5, bias=False, rpu_config=rpu_config).to(device)
    weight = (0.6 * (2 * rand(5, 6) - 1)).to(device)
    layer.set_weights(weight)

    x_input = (1.5 * randn(24, 6, device=device)).requires_grad_(True)
    d_input = randn(24, 5, device=device)
    layer(x_input).backward(d_input)

    x_ref = x_input.detach().clone().requires_grad_(True)
    w_ref = layer.get_weights()[0].to(device).detach().clone().requires_grad_(True)
    x_clamped = where(
        x_ref.abs() <= 0.8, x_ref, clamp(x_ref, -0.8, 0.8).detach()
    )
    y_raw = x_clamped @ w_ref.t()
    y_clamped = where(
        y_raw.abs() < 0.999 * 0.6, y_raw, clamp(y_raw, -0.6, 0.6).detach()
    )
    y_clamped.backward(d_input)

    assert allclose(x_input.grad, x_ref.grad, atol=1e-5)
    sw_grad = layer.analog_module.shared_weights.grad
    w_grad = sw_grad.t() if device == "cuda" else sw_grad
    assert allclose(w_grad, w_ref.grad, atol=1e-5)


def test_input_range_weight_and_input_grads_and_manage_output_clipping(device: str) -> None:
    """input_range scales weight.grad properly, zeroes clipped x.grad, and uses output numel."""
    manual_seed(99)
    rpu_config = InferenceRPUConfig()
    rpu_config.forward.is_perfect = False
    rpu_config.forward.inp_res = -1
    rpu_config.forward.out_res = -1
    rpu_config.forward.out_noise = 0.0
    rpu_config.forward.inp_bound = 1.0
    rpu_config.forward.out_bound = 0.4
    rpu_config.forward.noise_management = NoiseManagementType.NONE
    rpu_config.forward.bound_management = BoundManagementType.NONE
    rpu_config.backward.is_perfect = True
    rpu_config.pre_post.input_range.enable = True
    rpu_config.pre_post.input_range.init_from_data = 0
    rpu_config.pre_post.input_range.init_value = 2.5
    rpu_config.pre_post.input_range.decay = 0.0
    rpu_config.pre_post.input_range.gradient_relative = False
    rpu_config.pre_post.input_range.manage_output_clipping = True
    rpu_config.pre_post.input_range.output_min_percentage = 0.99

    # Rectangular layer (in_size=4 != out_size=12) exercises zero_grad_msk.numel()
    # vs d_output.numel()
    layer = AnalogLinear(4, 12, bias=False, rpu_config=rpu_config).to(device)
    weight = (0.7 * (2 * rand(12, 4) - 1)).to(device)
    layer.set_weights(weight)

    x_input = (3.5 * randn(16, 4, device=device)).requires_grad_(True)
    d_input = randn(16, 12, device=device)
    layer(x_input).backward(d_input)

    r = 2.5
    w_ref = layer.get_weights()[0].to(device).detach().clone().requires_grad_(True)
    x_ref = x_input.detach().clone().requires_grad_(True)
    x_clamped = clamp(x_ref, -r, r)
    y_tile = (x_clamped / r) @ w_ref.t()
    out_clipped = y_tile.abs() >= 0.999 * 0.4
    assert out_clipped.any() and not out_clipped.all()
    d_masked = where(out_clipped, zeros_like(d_input), d_input)
    (y_tile * r).backward(d_masked)

    assert allclose(x_input.grad, x_ref.grad, atol=1e-5)
    sw_grad = layer.analog_module.shared_weights.grad
    w_grad = sw_grad.t() if device == "cuda" else sw_grad
    assert allclose(w_grad, w_ref.grad, atol=1e-5)

    # Verify input_range.grad uses zero_grad_msk.numel() (16*12), not d_output.numel() (16*4)
    d_out_unmasked = d_masked @ w_ref.detach()
    expected_ir_grad = (
        clamp((x_input.detach() >= r) * d_out_unmasked, min=None, max=0.0).sum()
        - clamp((x_input.detach() <= -r) * d_out_unmasked, min=0.0, max=None).sum()
    )
    out_pct = 1.0 - out_clipped.count_nonzero().item() / out_clipped.numel()
    assert out_pct < 0.99
    expected_ir_grad -= (1.0 - out_pct) * r
    assert allclose(
        layer.analog_module.input_range.grad.squeeze(), expected_ir_grad, atol=1e-4
    )


@mark.parametrize("use_input_range", [False, True])
@mark.parametrize("inp_res", [-1, 2**8 - 2])
def test_matches_torch_inference_tile_bounds(
    device: str, use_input_range: bool, inp_res: int
) -> None:
    """InferenceTile (perfect backward) matches TorchInferenceTile STE bounds gradients.

    TorchInferenceTile uses PyTorch autograd with straight-through quantization and exact
    input/output bound clamping. When RPUCuda InferenceTile uses perfect backward, forward
    outputs, x.grad, weight.grad, and input_range.grad should match TorchInferenceTile.
    """
    manual_seed(1234)

    def configure(rpu_config: Any) -> Any:
        rpu_config.forward.is_perfect = False
        rpu_config.forward.out_noise = 0.0
        rpu_config.forward.inp_res = inp_res
        rpu_config.forward.out_res = -1
        rpu_config.forward.inp_sto_round = False
        rpu_config.forward.out_sto_round = False
        rpu_config.forward.inp_bound = 1.0 if use_input_range else 0.8
        # Avoid mixing autograd d(clamp*r)/dr on TorchInferenceTile when input_range is on
        rpu_config.forward.out_bound = 1e6 if use_input_range else 0.6
        rpu_config.forward.noise_management = NoiseManagementType.NONE
        rpu_config.forward.bound_management = BoundManagementType.NONE
        rpu_config.backward.is_perfect = True
        if use_input_range:
            rpu_config.pre_post.input_range.enable = True
            rpu_config.pre_post.input_range.init_from_data = 0
            rpu_config.pre_post.input_range.init_value = 2.5
            rpu_config.pre_post.input_range.decay = 0.0
            rpu_config.pre_post.input_range.manage_output_clipping = False
        return rpu_config

    layer_rpu = AnalogLinear(8, 6, bias=False, rpu_config=configure(InferenceRPUConfig())).to(
        device
    )
    layer_torch = AnalogLinear(
        8, 6, bias=False, rpu_config=configure(TorchInferenceRPUConfig())
    ).to(device)

    weight = 0.6 * (2 * rand(6, 8) - 1)
    layer_rpu.set_weights(weight)
    layer_torch.set_weights(weight)

    scale = 3.5 if use_input_range else 1.5
    x_base = scale * randn(24, 8, device=device)
    if inp_res > 0 and not use_input_range:
        # Keep inputs away from the half-LSB rounding zone around +/-inp_bound, where
        # TorchInferenceTile quantizes before checking |x| <= inp_bound.
        near_bound = (x_base.abs() - 0.8).abs() < 0.02
        x_base = where(near_bound, x_base + 0.05, x_base)
    d_input = randn(24, 6, device=device)

    x_rpu = x_base.clone().requires_grad_(True)
    x_torch = x_base.clone().requires_grad_(True)

    out_rpu = layer_rpu(x_rpu)
    out_torch = layer_torch(x_torch)
    assert allclose(out_rpu.detach(), out_torch.detach(), atol=1e-5)

    out_rpu.backward(d_input)
    out_torch.backward(d_input)

    assert allclose(x_rpu.grad, x_torch.grad, atol=1e-4)

    sw_grad = layer_rpu.analog_module.shared_weights.grad
    w_grad_rpu = sw_grad.t() if device == "cuda" else sw_grad
    w_grad_torch = layer_torch.analog_module.tile.weight.grad
    # Quantized inputs (inp_res > 0) differ slightly between Torch STE (uses quantized x in dL/dW)
    # and RPUCuda pre_update (uses unquantized clamped x in dL/dW).
    w_atol = 1e-1 if inp_res > 0 else 1e-4
    assert allclose(w_grad_rpu, w_grad_torch, atol=w_atol)

    if use_input_range:
        # With inp_res > 0, TorchInferenceTile autograd through q(x/r)*r adds a tiny
        # (q(x/r) - x/r) quantization residual to input_range.grad (< 0.1% relative).
        ir_rtol = 2e-3 if inp_res > 0 else 1e-4
        ir_atol = 1e-1 if inp_res > 0 else 1e-4
        assert allclose(
            layer_rpu.analog_module.input_range.grad,
            layer_torch.analog_module.input_range.grad,
            rtol=ir_rtol,
            atol=ir_atol,
        )


def test_divided_tile_array_inplace_activation_and_bounds(device: str) -> None:
    """Divided TileModuleArray (_output_is_private + _TileArrayCombine) with bounds and ReLU_."""
    manual_seed(321)
    rpu_config = create_rpu_config(0.0, False)
    rpu_config.forward.inp_bound = 0.7
    rpu_config.forward.out_bound = 0.5
    rpu_config.mapping.max_input_size = 4
    rpu_config.mapping.max_output_size = 3

    layer = AnalogLinear(8, 6, bias=True, rpu_config=rpu_config).to(device)
    assert len(list(layer.analog_tiles())) == 4
    x_input = 1.5 * randn(16, 8, device=device)

    def get_grad(inplace: bool) -> Tensor:
        x_g = x_input.clone().requires_grad_(True)
        nn.ReLU(inplace=inplace)(layer(x_g)).sum().backward()
        return x_g.grad

    grad_inplace = get_grad(True)
    grad_outplace = get_grad(False)
    assert allclose(grad_inplace, grad_outplace, atol=1e-5)
    # Inputs strictly outside inp_bound must have zero gradient across all sub-tiles
    assert (grad_outplace[x_input.abs() > 0.7] == 0.0).all()


def test_conv2d_indexed_matches_torch_inference_tile_bounds(device: str) -> None:
    """AnalogConv2d (use_indexed) matches TorchInferenceTile for inp_bound and out_bound."""
    manual_seed(555)

    def configure(rpu_config: Any) -> Any:
        rpu_config.forward.is_perfect = False
        rpu_config.forward.out_noise = 0.0
        rpu_config.forward.inp_res = -1
        rpu_config.forward.out_res = -1
        rpu_config.forward.inp_bound = 0.75
        rpu_config.forward.out_bound = 0.55
        rpu_config.forward.noise_management = NoiseManagementType.NONE
        rpu_config.forward.bound_management = BoundManagementType.NONE
        rpu_config.backward.is_perfect = True
        return rpu_config

    conv_rpu = AnalogConv2d(
        3, 4, kernel_size=3, padding=1, bias=False, rpu_config=configure(InferenceRPUConfig())
    ).to(device)
    conv_torch = AnalogConv2d(
        3, 4, kernel_size=3, padding=1, bias=False, rpu_config=configure(TorchInferenceRPUConfig())
    ).to(device)

    w = 0.35 * (2 * rand(4, 3, 3, 3) - 1)
    conv_rpu.set_weights(w)
    conv_torch.set_weights(w)

    x_base = 1.4 * randn(4, 3, 6, 6, device=device)
    d_input = randn(4, 4, 6, 6, device=device)
    x_rpu = x_base.clone().requires_grad_(True)
    x_torch = x_base.clone().requires_grad_(True)

    out_rpu = conv_rpu(x_rpu)
    out_torch = conv_torch(x_torch)
    assert allclose(out_rpu.detach(), out_torch.detach(), atol=1e-5)

    out_rpu.backward(d_input)
    out_torch.backward(d_input)

    assert allclose(x_rpu.grad, x_torch.grad, atol=1e-4)
    sw_grad = conv_rpu.analog_module.shared_weights.grad
    w_grad_rpu = (sw_grad.t() if device == "cuda" else sw_grad).reshape(4, 3, 3, 3)
    w_grad_torch = conv_torch.analog_module.tile.weight.grad.reshape(4, 3, 3, 3)
    assert allclose(w_grad_rpu, w_grad_torch, atol=1e-4)


def test_input_range_with_sub_unit_inp_bound_and_mapping_scales(device: str) -> None:
    """input_range composes cleanly with inp_bound < 1.0 and weight_scaling_omega > 0."""
    manual_seed(777)
    rpu_config = InferenceRPUConfig()
    rpu_config.forward.is_perfect = False
    rpu_config.forward.inp_res = -1
    rpu_config.forward.out_res = -1
    rpu_config.forward.out_noise = 0.0
    rpu_config.forward.inp_bound = 0.5  # effective input clip = 0.5 * input_range = 1.0
    rpu_config.forward.out_bound = 1e6
    rpu_config.forward.noise_management = NoiseManagementType.NONE
    rpu_config.forward.bound_management = BoundManagementType.NONE
    rpu_config.backward.is_perfect = True
    rpu_config.mapping.weight_scaling_omega = 0.8
    rpu_config.pre_post.input_range.enable = True
    rpu_config.pre_post.input_range.init_from_data = 0
    rpu_config.pre_post.input_range.init_value = 2.0
    rpu_config.pre_post.input_range.decay = 0.0
    rpu_config.pre_post.input_range.manage_output_clipping = False

    layer = AnalogLinear(6, 5, bias=False, rpu_config=rpu_config).to(device)
    layer.set_weights(0.5 * (2 * rand(5, 6) - 1))

    x_input = (2.5 * randn(20, 6, device=device)).requires_grad_(True)
    d_input = randn(20, 5, device=device)
    layer(x_input).backward(d_input)

    # Inputs with |x| > 0.5 * 2.0 = 1.0 must have zero x.grad
    assert (x_input.grad[x_input.abs() > 1.0] == 0.0).all()
    # Inputs with |x| < 1.0 must have non-zero gradients matching W^T d
    w_eff = layer.get_weights()[0].to(device)
    expected_unclipped = d_input @ w_eff
    inside = x_input.abs() < 1.0
    assert inside.any()
    assert allclose(x_input.grad[inside], expected_unclipped[inside], atol=1e-4)


def test_analog_tile_update_zero_on_saturated_outputs(device: str) -> None:
    """AnalogTile weight updates do not modify rows whose outputs saturated out_bound."""
    manual_seed(888)
    rpu_config = create_rpu_config(0.0, False)
    rpu_config.forward.out_bound = 0.5
    rpu_config.device.dw_min_dtod = 0.0
    rpu_config.device.dw_min_std = 0.0
    rpu_config.device.up_down_dtod = 0.0

    layer = AnalogLinear(4, 3, bias=False, rpu_config=rpu_config).to(device)
    # Rows 0 & 2 produce +/-1.6 (>> out_bound=0.5, saturate); row 1 produces 0.2 (unsaturated).
    # All values stay within ConstantStepDevice default w_max=0.6.
    w_init = Tensor(
        [
            [0.4, 0.4, 0.4, 0.4],
            [0.05, 0.05, 0.05, 0.05],
            [-0.4, -0.4, -0.4, -0.4],
        ]
    )
    layer.set_weights(w_init)
    w_before = layer.get_weights()[0].clone()
    optimizer = AnalogSGD(layer.parameters(), lr=0.1)

    x_input = Tensor([[1.0, 1.0, 1.0, 1.0]] * 8).to(device)
    d_input = Tensor([[1.0, 1.0, 1.0]] * 8).to(device)
    layer(x_input).backward(d_input)
    optimizer.step()

    w_after = layer.get_weights()[0]
    # Saturated rows 0 and 2 must remain unchanged; unsaturated row 1 must update
    assert allclose(w_after[0], w_before[0], atol=1e-6)
    assert allclose(w_after[2], w_before[2], atol=1e-6)
    assert not allclose(w_after[1], w_before[1], atol=1e-4)


def test_two_layer_bound_gradient_flow_vs_torch_inference(device: str) -> None:
    """Two-layer InferenceTile matches TorchInferenceTile grads through inp_bound/out_bound."""
    manual_seed(999)

    def make_net(rpu_cls: Any) -> nn.Sequential:
        cfg = rpu_cls()
        cfg.forward.is_perfect = False
        cfg.forward.inp_res = -1
        cfg.forward.out_res = -1
        cfg.forward.out_noise = 0.0
        cfg.forward.inp_bound = 0.8
        cfg.forward.out_bound = 0.7
        cfg.forward.noise_management = NoiseManagementType.NONE
        cfg.forward.bound_management = BoundManagementType.NONE
        cfg.backward.is_perfect = True
        return nn.Sequential(
            AnalogLinear(6, 5, bias=True, rpu_config=cfg),
            nn.Tanh(),
            AnalogLinear(5, 4, bias=True, rpu_config=cfg),
        ).to(device)

    net_rpu = make_net(InferenceRPUConfig)
    net_torch = make_net(TorchInferenceRPUConfig)

    for idx in (0, 2):
        w, b = net_torch[idx].get_weights()
        net_rpu[idx].set_weights(w * 2.0, b)
        net_torch[idx].set_weights(w * 2.0, b)

    x_base = 1.5 * randn(20, 6, device=device)
    target = randn(20, 4, device=device)

    x_rpu = x_base.clone().requires_grad_(True)
    x_torch = x_base.clone().requires_grad_(True)

    loss_rpu = ((net_rpu(x_rpu) - target) ** 2).mean()
    loss_torch = ((net_torch(x_torch) - target) ** 2).mean()
    assert allclose(loss_rpu.detach(), loss_torch.detach(), atol=1e-5)

    loss_rpu.backward()
    loss_torch.backward()

    assert allclose(x_rpu.grad, x_torch.grad, atol=1e-4)
    for idx in (0, 2):
        sw_grad = net_rpu[idx].analog_module.shared_weights.grad
        w_grad_rpu = sw_grad.t() if device == "cuda" else sw_grad
        w_grad_torch = net_torch[idx].analog_module.tile.weight.grad
        assert allclose(w_grad_rpu, w_grad_torch, atol=1e-4)
        assert allclose(
            net_rpu[idx].analog_module.bias.grad,
            net_torch[idx].analog_module.bias.grad,
            atol=1e-4,
        )
