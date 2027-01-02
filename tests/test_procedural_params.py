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
    build_config,
)
from aihwkit.simulator.configs.compounds import DynamicTransferCompound
from aihwkit.simulator.parameters import RuntimeParameter
from aihwkit.simulator.parameters.enums import ProceduralParamsMode, PulseType
from aihwkit.simulator.rpu_base import cuda as rpu_cuda

HAS_CUDA = cuda_is_available() and rpu_cuda.is_compiled()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_config(device_cfg, procedural_params=ProceduralParamsMode.ON):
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
    """Invalid runtime.procedural_params value raises ConfigError."""
    cfg = SingleRPUConfig(device=ConstantStepDevice())
    cfg.runtime.procedural_params = "bogus"  # type: ignore[assignment]
    with raises(ConfigError):
        AnalogLinear(4, 3, bias=False, rpu_config=cfg)


@mark.parametrize("mode", [ProceduralParamsMode.ON, ProceduralParamsMode.AUTO])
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
            piecewise_up=[1.2, 1.0, 0.8],
            piecewise_down=[0.8, 1.0, 1.2],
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

    if not HAS_CUDA:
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
    # Strict ON: rejects set_hidden_parameters
    cfg_on = _make_config(
        SoftBoundsReferenceDevice(dw_min_std=0.0), procedural_params=ProceduralParamsMode.ON
    )
    layer_on = AnalogLinear(6, 5, bias=False, rpu_config=cfg_on).to(device)
    tile_on = next(layer_on.analog_tiles())
    assert tile_on.tile.has_procedural_params()
    params = tile_on.get_hidden_parameters()
    with raises(RuntimeError):
        tile_on.set_hidden_parameters(params)
    assert tile_on.tile.has_procedural_params()

    # Unsupported device: ON raises, AUTO falls back to stored
    cfg_pow_on = _make_config(PowStepDevice(), procedural_params=ProceduralParamsMode.ON)
    with raises(RuntimeError):
        AnalogLinear(6, 5, bias=False, rpu_config=cfg_pow_on)

    cfg_pow_auto = _make_config(PowStepDevice(), procedural_params=ProceduralParamsMode.AUTO)
    layer_pow = AnalogLinear(6, 5, bias=False, rpu_config=cfg_pow_auto).to(device)
    assert not next(layer_pow.analog_tiles()).tile.has_procedural_params()

    # Auto mode: starts procedural, runs updates, materializes on set_hidden_parameters
    cfg_auto = _make_config(
        SoftBoundsReferenceDevice(dw_min_std=0.0, subtract_symmetry_point=False),
        procedural_params=ProceduralParamsMode.AUTO,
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
        cfg = _make_config(sub, procedural_params=ProceduralParamsMode.AUTO)
    elif compound_kind == "onesided":
        cfg = _make_config(
            OneSidedUnitCell(unit_cell_devices=[sub], copy_inverted=True),
            procedural_params=ProceduralParamsMode.AUTO,
        )
    else:
        comp = DynamicTransferCompound(
            unit_cell_devices=[sub, deepcopy(sub)],
            transfer_every=2,
            units_in_mbatch=False,
            transfer_lr=0.25,
            in_chop_prob=0.5,
            in_chop_random=False,
            out_chop_prob=0.0,
            auto_scale=False,
        )
        comp.transfer_forward.is_perfect = True
        comp.transfer_update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
        comp.transfer_update.desired_bl = 15
        cfg = _make_config(comp, procedural_params=ProceduralParamsMode.AUTO)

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


@mark.skipif(not HAS_CUDA, reason="CUDA-compiled aihwkit required for GPU VRAM savings check")
def test_cuda_vram_savings_agad():
    """Procedural mode substantially reduces CUDA VRAM for large AGAD layers."""
    sub = SoftBoundsReferenceDevice(subtract_symmetry_point=True)
    comp = DynamicTransferCompound(unit_cell_devices=[sub, deepcopy(sub)])

    cfg_stored = _make_config(deepcopy(comp), procedural_params=ProceduralParamsMode.OFF)
    cfg_proc = _make_config(deepcopy(comp), procedural_params=ProceduralParamsMode.AUTO)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_before, _ = torch.cuda.mem_get_info()
    layer_stored = AnalogLinear(2048, 2048, bias=False, rpu_config=cfg_stored).cuda()
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info()
    mem_stored = free_before - free_after
    del layer_stored

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_before, _ = torch.cuda.mem_get_info()
    layer_proc = AnalogLinear(2048, 2048, bias=False, rpu_config=cfg_proc).cuda()
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info()
    mem_proc = free_before - free_after
    assert next(layer_proc.analog_tiles()).tile.has_procedural_params()
    del layer_proc

    assert mem_proc < 0.55 * mem_stored, (
        f"Expected procedural VRAM ({mem_proc / 1e6:.1f} MB) < 55% of stored "
        f"({mem_stored / 1e6:.1f} MB)"
    )


@mark.parametrize("device", DEVICES)
def test_off_vs_on_params_exact_distributions_and_exported_parity(device):
    """Compare OFF vs ON get_hidden_parameters (exact, distributional, and exported updates)."""
    # 1. Exact element-wise match when *_dtod == 0 across synapses
    zero_dtod_kwargs = {
        "dw_min": 0.015,
        "dw_min_dtod": 0.0,
        "dw_min_std": 0.0,
        "w_max": 0.9,
        "w_max_dtod": 0.0,
        "w_min": -0.5,
        "w_min_dtod": 0.0,
        "up_down": 0.15,
        "up_down_dtod": 0.0,
        "lifetime": 15.0,
        "lifetime_dtod": 0.0,
        "diffusion": 0.02,
        "diffusion_dtod": 0.0,
        "reset": 0.07,
        "reset_dtod": 0.0,
        "reset_std": 0.0,
        "construction_seed": 42,
    }
    synapse_factories = [
        lambda: ConstantStepDevice(**zero_dtod_kwargs),
        lambda: SoftBoundsReferenceDevice(
            **zero_dtod_kwargs,
            slope_up_dtod=0.0,
            slope_down_dtod=0.0,
            reference_mean=0.08,
            reference_std=0.0,
            subtract_symmetry_point=True,
        ),
        lambda: LinearStepDevice(
            **zero_dtod_kwargs,
            gamma_up=0.6,
            gamma_down=0.4,
            gamma_up_dtod=0.0,
            gamma_down_dtod=0.0,
        ),
        lambda: SoftBoundsDevice(**zero_dtod_kwargs),
        lambda: ExpStepDevice(**zero_dtod_kwargs),
        lambda: PiecewiseStepDevice(**zero_dtod_kwargs),
    ]
    for factory in synapse_factories:
        tile_off = next(
            AnalogLinear(
                9, 7, bias=True, rpu_config=_make_config(factory(), ProceduralParamsMode.OFF)
            )
            .to(device)
            .analog_tiles()
        )
        tile_on = next(
            AnalogLinear(
                9, 7, bias=True, rpu_config=_make_config(factory(), ProceduralParamsMode.ON)
            )
            .to(device)
            .analog_tiles()
        )
        p_off = tile_off.get_hidden_parameters()
        p_on = tile_on.get_hidden_parameters()
        assert p_off.keys() == p_on.keys()
        for key in p_off:
            assert allclose(p_off[key], p_on[key], atol=1e-5), key

    # 2. Fixed-seed distribution parity (mean & std) when dtod > 0 + seed determinism
    dist_dev = SoftBoundsReferenceDevice(
        dw_min=0.02,
        dw_min_dtod=0.25,
        dw_min_std=0.0,
        w_max=0.8,
        w_max_dtod=0.25,
        w_min=-0.7,
        w_min_dtod=0.25,
        up_down=0.1,
        up_down_dtod=0.05,
        slope_up_dtod=0.15,
        slope_down_dtod=0.15,
        reference_mean=0.05,
        reference_std=0.04,
        subtract_symmetry_point=True,
        lifetime=10.0,
        lifetime_dtod=0.1,
        reset=0.05,
        reset_dtod=0.05,
        reset_std=0.0,
        construction_seed=123,
    )
    t_off = next(
        AnalogLinear(
            128,
            128,
            bias=False,
            rpu_config=_make_config(deepcopy(dist_dev), ProceduralParamsMode.OFF),
        )
        .to(device)
        .analog_tiles()
    )
    t_on = next(
        AnalogLinear(
            128,
            128,
            bias=False,
            rpu_config=_make_config(deepcopy(dist_dev), ProceduralParamsMode.ON),
        )
        .to(device)
        .analog_tiles()
    )
    t_on_same = next(
        AnalogLinear(
            128,
            128,
            bias=False,
            rpu_config=_make_config(deepcopy(dist_dev), ProceduralParamsMode.ON),
        )
        .to(device)
        .analog_tiles()
    )
    p_off = t_off.get_hidden_parameters()
    p_on = t_on.get_hidden_parameters()
    p_on_same = t_on_same.get_hidden_parameters()
    for key in p_off:
        assert allclose(p_on[key], p_on_same[key], atol=0.0), key
        m_off, s_off = float(p_off[key].mean()), float(p_off[key].std())
        m_on, s_on = float(p_on[key].mean()), float(p_on[key].std())
        assert abs(m_on - m_off) <= max(1e-5, 0.06 * s_off + 0.01 * abs(m_off)), key
        assert abs(s_on - s_off) <= max(1e-5, 0.06 * s_off), key

    # 3. Export ON params into OFF tile -> identical updates and aux ops
    manual_seed(7)
    l_on = AnalogLinear(
        11, 9, bias=False, rpu_config=_make_config(deepcopy(dist_dev), ProceduralParamsMode.ON)
    ).to(device)
    l_off = AnalogLinear(
        11, 9, bias=False, rpu_config=_make_config(deepcopy(dist_dev), ProceduralParamsMode.OFF)
    ).to(device)
    tile_on = next(l_on.analog_tiles())
    tile_off = next(l_off.analog_tiles())
    tile_off.set_hidden_parameters(tile_on.get_hidden_parameters())
    w0 = 0.2 * randn(9, 11, device=device)
    tile_on.set_weights(w0)
    tile_off.set_weights(w0)
    tile_on.set_learning_rate(0.15)
    tile_off.set_learning_rate(0.15)

    for m_batch in (1, 8):
        x = randn(m_batch, 11, device=device)
        d = randn(m_batch, 9, device=device)
        tile_on.update(x, d)
        tile_off.update(x, d)

    tile_on.decay_weights()
    tile_off.decay_weights()
    tile_on.reset_columns(2, 3, 1.0)
    tile_off.reset_columns(2, 3, 1.0)
    assert allclose(tile_on.get_weights()[0], tile_off.get_weights()[0], atol=1e-4)


@mark.parametrize("device", DEVICES)
@mark.parametrize("target_mode", [ProceduralParamsMode.AUTO, ProceduralParamsMode.ON])
def test_loading_stored_checkpoint_switches_tile_to_off(device, target_mode):
    """Loading a checkpoint with explicit hidden_parameters switches tile to OFF mode."""
    dev = SoftBoundsReferenceDevice(dw_min_std=0.0, subtract_symmetry_point=True)
    layer_old = AnalogLinear(
        8, 6, bias=False, rpu_config=_make_config(deepcopy(dev), ProceduralParamsMode.OFF)
    ).to(device)
    tile_old = next(layer_old.analog_tiles())
    old_params = tile_old.get_hidden_parameters()
    old_weights = tile_old.get_weights()[0].clone()

    buf = BytesIO()
    save(layer_old.state_dict(), buf)
    buf.seek(0)
    ckpt = load(buf, weights_only=False)

    # Simulate loading an old/stored checkpoint with load_rpu_config=False into AUTO or ON
    layer_new = AnalogLinear(
        8, 6, bias=False, rpu_config=_make_config(deepcopy(dev), target_mode)
    ).to(device)
    assert next(layer_new.analog_tiles()).tile.has_procedural_params()
    layer_new.load_state_dict(deepcopy(ckpt), load_rpu_config=False)

    tile_new = next(layer_new.analog_tiles())
    assert not tile_new.tile.has_procedural_params()
    assert tile_new.rpu_config.runtime.procedural_params == ProceduralParamsMode.OFF
    assert allclose(tile_new.get_weights()[0], old_weights, atol=1e-6)
    new_params = tile_new.get_hidden_parameters()
    for key in old_params:
        assert allclose(new_params[key], old_params[key], atol=1e-6), key

    # Simulate a pre-procedural legacy checkpoint (no procedural_params attr on runtime,
    # no hidden_weights key) loaded with load_rpu_config=True into an AUTO or ON model.
    legacy_ckpt = deepcopy(ckpt)
    for key, val in legacy_ckpt.items():
        if key.endswith("analog_tile_state") and isinstance(val, dict):
            val["rpu_config"].runtime.__dict__.pop("procedural_params", None)
            val.pop("analog_tile_hidden_weights", None)
    layer_legacy = AnalogLinear(
        8, 6, bias=False, rpu_config=_make_config(deepcopy(dev), target_mode)
    ).to(device)
    layer_legacy.load_state_dict(legacy_ckpt, load_rpu_config=True)

    tile_legacy = next(layer_legacy.analog_tiles())
    assert not tile_legacy.tile.has_procedural_params()
    assert tile_legacy.rpu_config.runtime.procedural_params == ProceduralParamsMode.OFF
    assert allclose(tile_legacy.get_weights()[0], old_weights, atol=1e-6)
    legacy_params = tile_legacy.get_hidden_parameters()
    for key in old_params:
        assert allclose(legacy_params[key], old_params[key], atol=1e-6), key


def test_build_config_defaults_to_auto_procedural():
    """build_config enables ProceduralParamsMode.AUTO by default and respects runtime override."""
    for algo in ("sgd", "ttv1", "ttv2", "c-ttv2", "agad", "mp"):
        cfg = build_config(algo, device=SoftBoundsReferenceDevice(dw_min=0.05))
        assert cfg.runtime.procedural_params == ProceduralParamsMode.AUTO

    cfg_off = build_config(
        "agad",
        device=SoftBoundsReferenceDevice(dw_min=0.05),
        runtime=RuntimeParameter(procedural_params=ProceduralParamsMode.OFF),
    )
    assert cfg_off.runtime.procedural_params == ProceduralParamsMode.OFF
