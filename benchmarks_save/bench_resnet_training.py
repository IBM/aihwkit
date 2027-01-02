# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Training benchmark of AGAD, Chopped-TTv2, and TTv2 on a ResNet with CIFAR10.

This is a more realistic size than LeNet5. There are two networks:

* ``resnet18`` (default): the ResNet-18 of torchvision with the usual changes for small images
  (first convolution with a kernel of 3 x 3 and no stride, no max pooling). It has 11.2 million
  weights in 21 analog layers, with matrices of up to 512 x 4608.
* ``example``: the one of ``examples/18_cifar10_on_resnet.py``, with 0.5 million weights in 30
  analog layers, that is, many small matrices (up to 64 x 577).

The batch norm is digital. By default, only the first 12800 images are used for the training
(``--images``). With ``--synthetic``, nothing is downloaded: the images are then random patterns
with noise on top.

The network is converted to analog, as in the example. With ``--pretrain-epochs``, it is first
trained without analog tiles, and each learning rule then continues from these weights.
``--weights`` is the file that stores them: if it exists, they are loaded, and not trained again.

The learning rules (AGAD, Chopped-TTv2, TTv2), the devices, and the measurements are those of
``bench_lenet5_training.py``. By default, each layer is one analog tile. ``--tile-size 512`` splits
large layers, which is the default of aihwkit.

Example::

    python benchmarks/bench_resnet_training.py --output resnet18.json
    python benchmarks/bench_resnet_training.py --pretrain-epochs 10 --weights resnet18.pth
"""

import argparse
import importlib.util
import os
from functools import partial
from types import ModuleType
from typing import Any, Callable, Dict, Optional

import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torchvision import datasets
from torchvision.models import resnet18

from aihwkit.nn.conversion import convert_to_analog
from bench_lenet5_training import Data, create_rpu_config, get_parser, run_benchmark

EXAMPLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "examples", "18_cifar10_on_resnet.py"
)
N_CLASSES = 10
IMAGE_SHAPE = (3, 32, 32)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def load_example() -> ModuleType:
    """Import the example, whose file name is not a valid module name."""
    spec = importlib.util.spec_from_file_location("cifar10_on_resnet", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_resnet18() -> nn.Module:
    """ResNet-18 for small images."""
    model = resnet18(weights=None, num_classes=N_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def create_digital_model(args: argparse.Namespace) -> nn.Module:
    """Network before the conversion to analog."""
    return create_resnet18() if args.network == "resnet18" else load_example().create_model()


def create_model(
    name: str, args: argparse.Namespace, weights: Optional[Dict[str, Any]] = None
) -> nn.Module:
    """Network with all convolutions and the last layer on analog tiles."""
    model = create_digital_model(args)
    if weights is not None:
        model.load_state_dict(weights)

    rpu_config = create_rpu_config(name, args)
    rpu_config.mapping.max_input_size = args.tile_size
    rpu_config.mapping.max_output_size = args.tile_size
    return convert_to_analog(model, rpu_config)


def pretrain(args: argparse.Namespace, load_data: Callable) -> Dict[str, Any]:
    """Train the network without analog tiles and return its state."""
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = create_digital_model(args).to(device)
    images, labels = load_data(args, True, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    for epoch in range(args.pretrain_epochs):
        total_loss = torch.zeros((), device=device)
        batches = torch.randperm(len(images), device=device).split(128)
        for batch in batches:
            optimizer.zero_grad()
            loss = cross_entropy(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()
        print(f"pretraining, epoch {epoch + 1}: loss {total_loss.item() / len(batches):.4f}")
    return {name: value.cpu() for name, value in model.state_dict().items()}


def get_weights(args: argparse.Namespace, load_data: Callable) -> Optional[Dict[str, Any]]:
    """State of the trained network, or None to start with random weights."""
    if args.weights and os.path.exists(args.weights):
        return torch.load(args.weights, map_location="cpu", weights_only=True)
    if args.weights and not args.pretrain_epochs:
        raise FileNotFoundError(
            f"{args.weights} does not exist. Use --pretrain-epochs to create it."
        )
    if not args.pretrain_epochs:
        return None
    weights = pretrain(args, load_data)
    if args.weights:
        torch.save(weights, args.weights)
    return weights


def load_cifar10(args: argparse.Namespace, train: bool, device: torch.device) -> Data:
    """Load the normalized images and labels to the device."""
    data = datasets.CIFAR10(args.data, download=True, train=train)
    images = torch.from_numpy(data.data).to(device).permute(0, 3, 1, 2).float().div(255)
    mean = torch.tensor(MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(STD, device=device).view(3, 1, 1)
    images = ((images - mean) / std).contiguous()
    labels = torch.tensor(data.targets, device=device)
    return images[: args.images], labels[: args.images]


def create_images(
    args: argparse.Namespace, train: bool, device: torch.device, noise: float = 1.0
) -> Data:
    """One random pattern for each class, with noise that is different for each image."""
    generator = torch.Generator(device=device)
    generator.manual_seed(0)  # same patterns for training and test
    patterns = torch.randn(N_CLASSES, *IMAGE_SHAPE, device=device, generator=generator)
    generator.manual_seed(1 if train else 2)
    n_images = args.images if train else max(args.images // 10, 1)
    labels = torch.randint(N_CLASSES, (n_images,), device=device, generator=generator)
    images = noise * torch.randn(n_images, *IMAGE_SHAPE, device=device, generator=generator)
    return images + patterns[labels], labels


def main() -> None:
    """Benchmark the ResNet."""
    parser = get_parser(__doc__)
    parser.add_argument("--network", choices=["resnet18", "example"], default="resnet18")
    parser.add_argument("--images", type=int, default=12800, help="number of training images")
    parser.add_argument("--synthetic", action="store_true", help="random images, no download")
    parser.add_argument("--pretrain-epochs", type=int, default=0, help="first train without analog")
    parser.add_argument("--weights", help="file with the trained weights, see above")
    parser.add_argument(
        "--tile-size", type=int, default=0, help="maximal size of a tile, 0: one tile per layer"
    )
    parser.set_defaults(batch_size=32, learning_rate=0.05, warmup=50, phase_steps=50)
    args = parser.parse_args()
    load_data = create_images if args.synthetic else load_cifar10
    weights = get_weights(args, load_data)
    run_benchmark(args, partial(create_model, weights=weights), load_data)


if __name__ == "__main__":
    main()
