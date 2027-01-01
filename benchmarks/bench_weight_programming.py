# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Benchmark the weight programming of Fig. 4 of the AGAD paper, for several matrix sizes.

A single linear layer learns a fixed target matrix with normal distributed weights (standard
deviation 0.3) from normal distributed inputs, see Eq. (1) and Fig. 4 of Rasch et al., Nat. Commun.
15, 7133 (2024). The result is the weight error, that is, the standard deviation of the learned
weights from the target weights, together with the time it took.

The devices are ``SoftBoundsReferenceDevice`` with the parameters of the paper: bounds at +/-1, all
variations 0.3, except for no variation of the bounds of the weight matrix C, and a variation of
0.1 between up and down. By default, there is no reference offset, and devices have 50 states.

Plain in-memory SGD needs a learning rate that is inversely proportional to the matrix size to be
stable, see ``--sgd-learning-rate``. The other learning rules scale the gradient by themselves.

Example::

    python benchmarks/bench_weight_programming.py --sizes 20 128 512 2048 --output fig4.json
"""

import argparse
import json
import statistics
import time
from typing import Any, Dict, List

import torch
from torch import Tensor

from aihwkit.simulator.configs import IOParameters
from aihwkit.simulator.tiles.analog import AnalogTileWithoutPeriphery
from bench_lenet5_training import get_library_commit
from bench_transfer_update import CONFIGS, aihwkit_has_cuda, get_environment, use_paper_settings

PHASES = ("forward", "backward", "update")
TARGET_STD = 0.3


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--sizes", nargs="+", type=int, default=[20, 128, 512, 2048])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-states", type=float, default=50)
    parser.add_argument("--reference-std", type=float, default=0.0, help="offset (sigma_r)")
    parser.add_argument("--transfer-every", type=float, default=5, help="in number of vectors")
    parser.add_argument("--tail-weightening", type=float, default=1.0, help="only for AGAD")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument(
        "--sgd-learning-rate", type=float, default=0.5, help="divided by the matrix size"
    )
    parser.add_argument("--n-vectors", type=int, help="number of inputs, the same for all sizes")
    parser.add_argument("--n-sweeps", type=float, default=100, help="read-outs of each column of A")
    parser.add_argument("--min-vectors", type=int, default=50000, help="for the small matrices")
    parser.add_argument("--n-seeds", type=int, default=1, help="average over device variations")
    parser.add_argument("--io-noise", action="store_true", help="use the IO of the presets")
    parser.add_argument("--phase-steps", type=int, default=100, help="steps to time the phases")
    parser.add_argument("--n-evaluations", type=int, default=10, help="points of the error curve")
    parser.add_argument("--device", default="cuda", help="the CPU is fine for small matrices")
    parser.add_argument("--label", default="", help="free text stored in the output")
    parser.add_argument("--output", help="write all results to this JSON file")
    return parser.parse_args()


def create_rpu_config(name: str, args: argparse.Namespace, seed: int) -> Any:
    """Parameters of Fig. 4."""
    rpu_config = CONFIGS[name]()
    use_paper_settings(name, rpu_config, args.n_states)
    compound = rpu_config.device
    devices = [compound] if name == "single" else compound.unit_cell_devices
    for i, device in enumerate(devices):
        device.construction_seed = 100 * seed + i + 1
        device.up_down_dtod = 0.1
        device.reference_std = args.reference_std
    devices[-1].w_max_dtod = 0.0
    devices[-1].w_min_dtod = 0.0
    if not args.io_noise:
        rpu_config.forward = IOParameters(is_perfect=True)
        rpu_config.backward = IOParameters(is_perfect=True)
    if name != "single":
        compound.transfer_every = args.transfer_every
        if not args.io_noise:
            compound.transfer_forward = IOParameters(is_perfect=True)
    if name == "agad":
        compound.tail_weightening = args.tail_weightening
    return rpu_config


class WeightProgramming:
    """One matrix that learns the target weights."""

    def __init__(self, name: str, size: int, args: argparse.Namespace, seed: int = 0):
        self.args = args
        self.size = size
        self.device = torch.device(args.device)
        torch.manual_seed(1)  # same target and inputs for all learning rules and devices
        self.target = TARGET_STD * torch.randn(size, size, device=self.device)
        self.analog_tile = AnalogTileWithoutPeriphery(
            size, size, create_rpu_config(name, args, seed)
        )
        self.analog_tile.tile.set_weights(torch.zeros(size, size))
        is_sgd = name == "single"
        self.analog_tile.set_learning_rate(
            args.sgd_learning_rate / size if is_sgd else args.learning_rate
        )
        if self.device.type == "cuda":
            self.analog_tile = self.analog_tile.cuda(self.device)
        self.times: Dict[str, List[float]] = {phase: [] for phase in PHASES}

    def sync(self) -> None:
        """Wait for the GPU."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def get_error(self) -> float:
        """Weight error in percent."""
        weights = self.analog_tile.tile.get_weights().to(self.device)
        return 100 * (weights - self.target).square().mean().sqrt().item()

    def run_step(self, timed: bool = False) -> None:
        """SGD step with the squared deviation from the output of the target weights as loss."""
        tile = self.analog_tile.tile
        x_input = torch.randn(self.args.batch_size, self.size, device=self.device)
        expected = x_input @ self.target.T
        output: Tensor = expected

        def forward() -> None:
            nonlocal output
            output = tile.forward(x_input, False)

        def update() -> None:
            tile.update(x_input, output - expected, False)

        phases = {
            "forward": forward,
            "backward": lambda: tile.backward(output - expected, False),  # only for its time
            "update": update,
        }
        for phase, function in phases.items():
            if not timed:
                if phase != "backward":
                    function()
                continue
            self.sync()
            start = time.perf_counter()
            function()
            self.sync()
            self.times[phase].append(1e3 * (time.perf_counter() - start))

    def run(self) -> Dict[str, Any]:
        """Program the weights, and measure the error and the time."""
        args = self.args
        n_vectors = args.n_vectors or max(
            round(args.n_sweeps * args.transfer_every * self.size), args.min_vectors
        )
        n_steps = max(n_vectors // args.batch_size, 1)
        start_error = self.get_error()
        self.run_step()  # the kernel tuning is not timed
        curve, total_time, i_step = [], 0.0, 1
        for i in range(args.n_evaluations):
            next_step = max(round(n_steps * (i + 1) / args.n_evaluations), i_step)
            self.sync()
            start = time.perf_counter()
            for _ in range(i_step, next_step):
                self.run_step()
            self.sync()
            total_time += time.perf_counter() - start
            i_step = next_step
            curve.append({"n_vectors": i_step * args.batch_size, "error": self.get_error()})
        for _ in range(args.phase_steps):
            self.run_step(timed=True)
        return {
            "n_vectors": i_step * args.batch_size,
            "start_error": start_error,
            "error": curve[-1]["error"],
            "curve": curve,
            "time_s": total_time,
            "phases_ms": {name: statistics.median(values) for name, values in self.times.items()},
        }


def main() -> None:
    """Run all sizes and learning rules."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and aihwkit_has_cuda()):
        raise SystemExit("Needs a GPU and an aihwkit build with CUDA (see --device cpu).")

    environment = get_environment(device, args)
    environment["commit"] = get_library_commit()
    print(json.dumps(environment, indent=2))

    columns = ("size", "config", "vectors", "error %", "time s", *(name + " ms" for name in PHASES))
    print("\n" + "".join("{:>13}".format(column) for column in columns), flush=True)
    results = []
    for size in args.sizes:
        for name in args.configs:
            runs = [WeightProgramming(name, size, args, i).run() for i in range(args.n_seeds)]
            errors = [run["error"] for run in runs]
            result = {"config": name, "size": size, **runs[0], "errors": errors}
            result["error"] = statistics.mean(errors)
            results.append(result)
            values = [result["error"], result["time_s"], *result["phases_ms"].values()]
            print(
                "{:>13}{:>13}{:>13}".format(size, name, result["n_vectors"])
                + "".join("{:>13.3f}".format(value) for value in values),
                flush=True,
            )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump({"environment": environment, "results": results}, file, indent=2)
        print("\nWrote {}".format(args.output))


if __name__ == "__main__":
    main()
