# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Benchmark the training of a fully connected network on MNIST.

The network is the one of ``examples/03_mnist_training.py``, but with larger hidden layers: by
default, its matrices are 2048 x 784, 2048 x 2048, and 10 x 2048 (out x in), plus a bias. Each of
them is one analog tile, that is, the matrices are not split into smaller tiles, unless with
``--tile-size 512``, which is the default of aihwkit.

The learning rules (AGAD, Chopped-TTv2, TTv2), the devices, and the measurements are those of
``bench_lenet5_training.py``. In contrast to its convolutions, each layer is updated with only one
vector per image.

Example::

    python benchmarks/bench_mnist_training.py --output mnist.json
"""

import argparse

from torch import nn

from aihwkit.nn import AnalogLinear, AnalogSequential
from bench_lenet5_training import create_rpu_config, get_parser, run_benchmark

INPUT_SIZE = 784
OUTPUT_SIZE = 10
ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


def create_model(name: str, args: argparse.Namespace) -> nn.Module:
    """Fully connected network with one (large) tile per layer."""
    rpu_config = create_rpu_config(name, args)
    rpu_config.mapping.max_input_size = args.tile_size
    rpu_config.mapping.max_output_size = args.tile_size

    sizes = [INPUT_SIZE, *args.hidden_sizes, OUTPUT_SIZE]
    layers = [nn.Flatten()]
    for in_size, out_size in zip(sizes[:-1], sizes[1:]):
        layers.append(AnalogLinear(in_size, out_size, rpu_config=rpu_config))
        layers.append(ACTIVATIONS[args.activation]())
    layers[-1] = nn.LogSoftmax(dim=1)
    return AnalogSequential(*layers)


def main() -> None:
    """Benchmark the fully connected network."""
    parser = get_parser(__doc__)
    parser.add_argument("--hidden-sizes", nargs="+", type=int, default=[2048, 2048])
    parser.add_argument("--activation", choices=list(ACTIVATIONS), default="tanh")
    parser.add_argument(
        "--tile-size", type=int, default=0, help="maximal size of a tile, 0: one tile per layer"
    )
    parser.set_defaults(batch_size=64, learning_rate=0.05)
    run_benchmark(parser.parse_args(), create_model)


if __name__ == "__main__":
    main()
