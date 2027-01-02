# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for optional procedural device parameter generation (off / on / auto)."""

from copy import deepcopy
from io import BytesIO
from pytest import mark, raises

import torch
from torch import allclose, manual_seed, ones_like, randn, save, load, zeros_like
from torch.cuda import is_available as cuda_is_available
from torch.nn.functional import mse_loss

from aihwkit.exceptions import ConfigError
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import (
    ConstantStepDevice,
    ExpStepDevice,
    LinearStepDevice,
    OneSidedUnitCell,
    PiecewiseStepDevice,
    PowStepDevice,
    SingleRPUConfig,
    SoftBoundsDevice,
    SoftBoundsReferenceDevice,
    TransferCompound,
    UnitCellRPUConfig,
)
from aihwkit.simulator.configs.compounds import DynamicTransferCompound
from aihwkit.simulator.parameters.enums import PulseType

DEVICES = ["cpu", "cuda"] if cuda_is_available() else ["cpu"]


def _make_config(device_cfg, procedural_params="on"):
    if isinstance(device_cfg, (OneSidedUnitCell, TransferCompound, DynamicTransferCompound)):
        cfg = UnitCellRPUConfig(device=device_cfg)
    else:
        cfg = SingleRPUConfig(device=device_cfg)
    cfg.runtime.procedural_params = procedural_params
    cfg.forward.is_perfect = True
    cfg.backward.is_perfect = True
    cfg.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    cfg.update.desired_bl = 15
    cfg.update.update_management = True
    cfg.update.update_bl_management = True
    return cfg


def test_invalid_procedural_params_raises():
    """Invalid runtime.procedural_params string raises ConfigError."""
    cfg = SingleRPUConfig(device=ConstantStepDevice())
    cfg.runtime.procedural_params = "bogus"
    with raises(ConfigError):
        AnalogLinear(4, 3, bias=False, rpu_config=cfg)


@mark.parametrize("mode", [True, "on", "auto"])
@mark.parametrize(
    "device_factory",
    [
        lambda: ConstantStepDevice(dw_min_std=0.0, construction_seed=11),
        lambda: SoftBoundsDevice(dw_min_std=0.0, construction_seed=12),
        lambda: LinearStepDevice(dw_min_std=0.0, construction_seed=13),
        lambda: SoftBoundsReferenceDevice(
            dw_min_std=0.0, subtract_symmetry_point=True, construction_seed=14
        ),
        lambda: ExpStepDevice(dw_min_std=0.0, construction_seed=15),
        lambda: PiecewiseStepDevice(
            dw_min_std=0.0,
            piecewise_up_vec=[1.2, 1.0, 0.8],
            piecewise_down_vec=[0.8, 1.0, 1.2],
            construction_seed=16,
        ),
    ],
)
def test_procedural_readback_and_cpu_cuda_parity(mode, device_factory):
    """Procedural get_hidden_parameters and updates match between CPU and CUDA."""
    cfg = _make_config(device_factory(), procedural_params=mode)
    layer_cpu = AnalogLinear(11, 13, bias=True, rpu_config=cfg)
    tile_cpu = next(layer_cpu.analog_tiles())
    assert tile_cpu.tile.has_procedural_params()

    params_cpu = tile_cpu.get_hidden_parameters()
    assert len(params_cpu) > 0

    if not cuda_is_available():
        return

    layer_cuda = deepcopy(layer_cpu).cuda()
    tile_cuda = next(layer_cuda.analog_tiles())
    assert tile_cuda.tile.has_procedural_params()

    params_cuda = tile_cuda.get_hidden_parameters()
    assert params_cpu.keys() == params_cuda.keys()
    for key in params_cpu:
        assert allclose(params_cpu[key], params_cuda[key], atol=1e-6), key

    manual_seed(0)
    x = randn(8, 11)
    y = randn(8, 13)

    opt_cpu = AnalogSGD(layer_cpu.parameters(), lr=0.1)
    opt_cuda = AnalogSGD(layer_cuda.parameters(), lr=0.1)
    for _ in range(3):
        opt_cpu.zero_grad()
        mse_loss(layer_cpu(x), y).backward()
        opt_cpu.step()

        opt_cuda.zero_grad()
        mse_loss(layer_cuda(x.cuda()), y.cuda()).backward()
        opt_cuda.step()

    w_cpu, b_cpu = layer_cpu.get_weights()
    w_cuda, b_cuda = layer_cuda.get_weights()
    assert allclose(w_cpu, w_cuda.cpu(), atol=1e-4)
    assert allclose(b_cpu, b_cuda.cpu(), atol=1e-4)


@mark.parametrize("device", DEVICES)
def test_strict_on_rejects_set_and_auto_materializes(device):
    """procedural_params=True rejects mutation; 'auto' materializes cleanly on mutation."""
    # Strict True: rejects set_hidden_parameters
    cfg_on = _make_config(SoftBoundsReferenceDevice(dw_min_std=0.0), procedural_params=True)
    layer_on = AnalogLinear(6, 5, bias=False, rpu_config=cfg_on).to(device)
    tile_on = next(layer_on.analog_tiles())
    assert tile_on.tile.has_procedural_params()
    params = tile_on.get_hidden_parameters()
    with raises(RuntimeError):
        tile_on.set_hidden_parameters(params)
    assert tile_on.tile.has_procedural_params()

    # Unsupported device: True raises, "auto" falls back to stored
    cfg_pow_on = _make_config(PowStepDevice(), procedural_params=True)
    with raises(RuntimeError):
        AnalogLinear(6, 5, bias=False, rpu_config=cfg_pow_on)

    cfg_pow_auto = _make_config(PowStepDevice(), procedural_params="auto")
    layer_pow = AnalogLinear(6, 5, bias=False, rpu_config=cfg_pow_auto).to(device)
    assert not next(layer_pow.analog_tiles()).tile.has_procedural_params()

    # Auto mode: starts procedural, runs updates, materializes on set_hidden_parameters
    cfg_auto = _make_config(
        SoftBoundsReferenceDevice(dw_min_std=0.0, subtract_symmetry_point=False),
        procedural_params="auto",
    )
    layer = AnalogLinear(6, 5, bias=False, rpu_config=cfg_auto).to(device)
    tile = next(layer.analog_tiles())
    assert tile.tile.has_procedural_params()

    opt = AnalogSGD(layer.parameters(), lr=0.5)
    x = ones_like(randn(4, 6, device=device))
    d = -ones_like(randn(4, 5, device=device))
    tile.set_weights(zeros_like(tile.get_weights()[0]))
    tile.set_learning_rate(0.5)
    tile.update(x, d)
    assert tile.tile.has_procedural_params()

    params = tile.get_hidden_parameters()
    params["max_bound"] = 0.25 * ones_like(params["max_bound"])
    params["min_bound"] = -0.25 * ones_like(params["min_bound"])
    params["dwmin_up"] = 0.05 * ones_like(params["dwmin_up"])
    params["dwmin_down"] = 0.05 * ones_like(params["dwmin_down"])
    params["reference"] = zeros_like(params["reference"])
    tile.set_hidden_parameters(params)
    assert not tile.tile.has_procedural_params()

    for _ in range(6):
        tile.update(x, d)
    w_after = tile.get_weights()[0]
    assert float(w_after.max()) <= 0.25 + 1e-5
    assert float(w_after.min()) > 0.20

    # After materialization, state_dict / deepcopy preserves the user-defined custom params
    layer_copy = deepcopy(layer)
    tile_copy = next(layer_copy.analog_tiles())
    assert not tile_copy.tile.has_procedural_params()
    assert allclose(tile_copy.get_hidden_parameters()["max_bound"], params["max_bound"])
    del opt


@mark.parametrize("device", DEVICES)
@mark.parametrize("compound_kind", ["single", "onesided", "agad"])
def test_checkpoint_deepcopy_and_device_roundtrip(device, compound_kind):
    """state_dict, deepcopy, and cpu/cuda moves stay procedural and match trajectories."""
    sub = SoftBoundsReferenceDevice(dw_min_std=0.0, subtract_symmetry_point=True)
    if compound_kind == "single":
        cfg = _make_config(sub, procedural_params="auto")
    elif compound_kind == "onesided":
        cfg = _make_config(
            OneSidedUnitCell(unit_cell_devices=[sub], copy_inverted=True),
            procedural_params="auto",
        )
    else:
        comp = DynamicTransferCompound(
            unit_cell_devices=[sub, deepcopy(sub)],
            transfer_every=2,
            units_in_mbatch=False,
            transfer_lr=0.25,
            in_chop_prob=0.0,
            out_chop_prob=0.0,
            auto_scale=False,
        )
        comp.transfer_forward.is_perfect = True
        comp.transfer_update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
        comp.transfer_update.desired_bl = 15
        cfg = _make_config(comp, procedural_params="auto")

    manual_seed(123)
    layer = AnalogLinear(9, 7, bias=False, rpu_config=cfg).to(device)
    opt = AnalogSGD(layer.parameters(), lr=0.2)

    x1 = randn(6, 9, device=device)
    y1 = randn(6, 7, device=device)
    for _ in range(3):
        opt.zero_grad()
        mse_loss(layer(x1), y1).backward()
        opt.step()

    tile_orig = next(layer.analog_tiles())
    assert tile_orig.tile.has_procedural_params()
    orig_params = tile_orig.get_hidden_parameters()

    # 1. Save & reload via state_dict
    buf = BytesIO()
    save(layer.state_dict(), buf)
    buf.seek(0)
    layer_loaded = AnalogLinear(9, 7, bias=False, rpu_config=deepcopy(cfg)).to(device)
    layer_loaded.load_state_dict(load(buf, weights_only=False))
    tile_loaded = next(layer_loaded.analog_tiles())
    assert tile_loaded.tile.has_procedural_params()

    loaded_params = tile_loaded.get_hidden_parameters()
    for key in orig_params:
        assert allclose(orig_params[key], loaded_params[key], atol=1e-6), key

    # 2. CPU <-> CUDA roundtrip preserves procedural mode, seeds, and hidden weights
    if device == "cuda":
        layer_moved = deepcopy(layer).cpu().cuda()
        tile_moved = next(layer_moved.analog_tiles())
        assert tile_moved.tile.has_procedural_params()
        moved_params = tile_moved.get_hidden_parameters()
        for key in orig_params:
            assert allclose(orig_params[key], moved_params[key], atol=1e-6), key

    # 3. Continuation training matches bit-for-bit
    x2 = randn(6, 9, device=device)
    y2 = randn(6, 7, device=device)
    opt_loaded = AnalogSGD(layer_loaded.parameters(), lr=0.2)
    for _ in range(2):
        opt.zero_grad()
        mse_loss(layer(x2), y2).backward()
        opt.step()

        opt_loaded.zero_grad()
        mse_loss(layer_loaded(x2), y2).backward()
        opt_loaded.step()

    assert allclose(layer.get_weights()[0], layer_loaded.get_weights()[0], atol=1e-5)


@mark.skipif(not cuda_is_available(), reason="CUDA required for GPU VRAM savings check")
def test_cuda_vram_savings_agad():
    """Procedural mode substantially reduces CUDA VRAM for large AGAD layers."""
    sub = SoftBoundsReferenceDevice(subtract_symmetry_point=True)
    comp = DynamicTransferCompound(unit_cell_devices=[sub, deepcopy(sub)])

    cfg_stored = _make_config(deepcopy(comp), procedural_params=False)
    cfg_proc = _make_config(deepcopy(comp), procedural_params="auto")

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()
    layer_stored = AnalogLinear(2048, 2048, bias=False, rpu_config=cfg_stored).cuda()
    torch.cuda.synchronize()
    mem_stored = torch.cuda.memory_allocated() - base_mem
    del layer_stored

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()
    layer_proc = AnalogLinear(2048, 2048, bias=False, rpu_config=cfg_proc).cuda()
    torch.cuda.synchronize()
    mem_proc = torch.cuda.memory_allocated() - base_mem
    assert next(layer_proc.analog_tiles()).tile.has_procedural_params()
    del layer_proc

    assert mem_proc < 0.45 * mem_stored, (
        f"Expected procedural VRAM ({mem_proc / 1e6:.1f} MB) < 45% of stored "
        f"({mem_stored / 1e6:.1f} MB)"
    )
