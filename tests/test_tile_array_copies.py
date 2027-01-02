# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for the inputs of the tiles if a layer is divided into several tiles."""

from typing import Any, Dict, List

from pytest import fixture, skip
from torch import Tensor, allclose, manual_seed, randn

from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import ConstantStepDevice, SingleRPUConfig
from aihwkit.simulator.rpu_base import cuda


@fixture(name="device", params=["cpu", "cuda"])
def fixture_device(request: Any) -> str:
    """Device of the tiles."""
    if request.param == "cuda" and not cuda.is_compiled():
        skip("not compiled with CUDA support")
    return request.param


class RecordingTile:  # pylint: disable=too-few-public-methods
    """Forwards all calls to a C++ tile, and keeps the tensors that it gets."""

    def __init__(self, tile: Any, tensors: Dict[str, List[Tensor]]):
        self._tile = tile
        self._tensors = tensors

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._tile, name)
        if name not in ("forward", "backward", "update"):
            return attribute

        def call(*args: Any) -> Any:
            self._tensors[name] = [arg for arg in args if isinstance(arg, Tensor)]
            return attribute(*args)

        return call


def test_divided_layer_copies_inputs_once(device: str) -> None:
    """The parts of the input should not be copied again for each tile."""
    manual_seed(1)
    rpu_config = SingleRPUConfig(device=ConstantStepDevice())
    rpu_config.forward.is_perfect = True
    rpu_config.mapping.max_input_size = 6
    rpu_config.mapping.max_output_size = 5
    layer = AnalogLinear(12, 15, bias=False, rpu_config=rpu_config).to(device)
    optimizer = AnalogSGD(layer.parameters(), lr=0.1)
    optimizer.regroup_param_groups(layer)
    weight = layer.get_weights()[0].clone()

    tiles = list(layer.analog_tiles())
    assert len(tiles) == 6
    tensors: List[Dict[str, List[Tensor]]] = [{} for _ in tiles]
    for tile, tile_tensors in zip(tiles, tensors):
        tile.tile = RecordingTile(tile.tile, tile_tensors)

    x_input = randn(4, 12)
    factor = randn(4, 15)
    output = layer(x_input.to(device))
    assert allclose(output.detach().cpu(), x_input @ weight.cpu().T, atol=1e-5)
    (output * factor.to(device)).sum().backward()
    optimizer.step()

    for i, tile_tensors in enumerate(tensors):
        i_in, i_out = divmod(i, 3)
        x_tile = tile_tensors["forward"][0]
        d_bwd = tile_tensors["backward"][0]
        d_tile = tile_tensors["update"][1]
        assert x_tile.is_contiguous()
        assert d_bwd.is_contiguous()
        assert d_tile.is_contiguous()
        assert allclose(x_tile.cpu(), x_input[:, 6 * i_in : 6 * (i_in + 1)])
        assert allclose(d_bwd.cpu(), factor[:, 5 * i_out : 5 * (i_out + 1)])
        assert allclose(d_tile.cpu(), factor[:, 5 * i_out : 5 * (i_out + 1)])

        # the same memory for all tiles with this input, and for the update
        assert x_tile.data_ptr() == tensors[3 * i_in]["forward"][0].data_ptr()
        assert x_tile.data_ptr() == tile_tensors["update"][0].data_ptr()
        # the same memory for all tiles with this output chunk in update (no per-tile grad copies)
        assert d_tile.data_ptr() == tensors[i_out]["update"][1].data_ptr()
    assert not allclose(layer.get_weights()[0], weight)


def test_divided_layer_single_output_chunk_no_grad_copy(device: str) -> None:
    """When only inputs are split (n_out == 1), grad_output is shared with zero extra copies."""
    manual_seed(2)
    rpu_config = SingleRPUConfig(device=ConstantStepDevice())
    rpu_config.forward.is_perfect = True
    rpu_config.forward.out_bound = -1.0  # disable pre_backward output-bound mask allocation
    rpu_config.mapping.max_input_size = 6
    rpu_config.mapping.max_output_size = 10
    layer = AnalogLinear(12, 8, bias=True, rpu_config=rpu_config).to(device)
    optimizer = AnalogSGD(layer.parameters(), lr=0.1)
    optimizer.regroup_param_groups(layer)

    tiles = list(layer.analog_tiles())
    assert len(tiles) == 2
    tensors: List[Dict[str, List[Tensor]]] = [{} for _ in tiles]
    for tile, tile_tensors in zip(tiles, tensors):
        tile.tile = RecordingTile(tile.tile, tile_tensors)

    x_input = randn(4, 12, device=device)
    factor = randn(4, 8, device=device)
    output = layer(x_input)
    (output * factor).sum().backward()
    optimizer.step()

    d_bwd_0 = tensors[0]["backward"][0]
    d_bwd_1 = tensors[1]["backward"][0]
    assert d_bwd_0.is_contiguous()
    assert d_bwd_0.data_ptr() == d_bwd_1.data_ptr()
    assert tensors[0]["update"][1].data_ptr() == d_bwd_0.data_ptr()
    assert tensors[1]["update"][1].data_ptr() == d_bwd_1.data_ptr()
