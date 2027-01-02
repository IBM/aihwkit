# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Benchmark the training of LeNet5 on MNIST with AGAD, Chopped-TTv2, and TTv2.

Network, devices, and hyper-parameters are those of ``examples/04_lenet5_training.py``. The only
difference is that the images are kept in GPU memory, so that loading them does not take time.

For each learning rule, it measures

1. the time of a training step, and the test error, when training for some epochs,
2. the time of forward, backward, and update, with the GPU synchronized in between, and
3. the CUDA kernels that take most of the update, with the torch profiler, and
4. for whole training steps, the time of the host in calls to CUDA, torch, and the C++ tiles.

The convolutions update their (small) matrices with one vector for each position of the kernel,
so that a mini-batch of 8 images has 4608 vectors for the first layer.

Example::

    python benchmarks/bench_lenet5_training.py --output lenet5.json
"""

import argparse
import gc
import json
import os
import statistics
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Tuple

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.profiler import ProfilerActivity, profile, record_function
from torchvision import datasets

import aihwkit
from aihwkit.nn import AnalogConv2d, AnalogLinear, AnalogSequential
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import (
    FloatingPointRPUConfig,
    ProceduralParamsMode,
    SoftBoundsReferenceDevice,
    build_config,
)
from bench_transfer_update import RANGE_PREFIX, aihwkit_has_cuda, analyze_trace, get_environment

CONFIGS = {"agad": "agad", "cttv2": "c-ttv2", "ttv2": "ttv2", "fp": None}  # fp: as reference
PHASES = ("forward", "backward", "update")
Data = Tuple[Tensor, Tensor]


def get_parser(description: str) -> argparse.ArgumentParser:
    """Command line arguments of all training benchmarks."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="stop each epoch early, for a quick check")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--dw-min", type=float, default=0.05, help="step size of the devices")
    parser.add_argument("--transfer-every", type=float, help="override, in number of vectors")
    parser.add_argument(
        "--blocking",
        action="store_true",
        help="wait for the GPU at the end of each forward, backward, and update of a tile",
    )
    parser.add_argument(
        "--procedural-params",
        choices=["off", "on", "auto"],
        default="off",
        help="static D2D parameter generation mode (off, on, auto)",
    )
    parser.add_argument("--seed", type=int, default=1, help="for initial weights and shuffling")
    parser.add_argument("--warmup", type=int, default=100, help="first steps, not timed")
    parser.add_argument("--phase-steps", type=int, default=200, help="steps to time the phases")
    parser.add_argument("--profile-steps", type=int, default=5, help="0 disables the profiler")
    parser.add_argument("--top", type=int, default=8, help="number of kernels to print")
    parser.add_argument("--data", default=os.path.join("data", "DATASET"), help="image folder")
    parser.add_argument("--device", default="cuda", help="'cpu' only checks that the script runs")
    parser.add_argument("--label", default="", help="free text stored in the output")
    parser.add_argument("--output", help="write all results to this JSON file")
    return parser


def get_library_commit() -> str:
    """Commit of the aihwkit that is used, which might be in another folder than this script."""
    command = ["git", "describe", "--always", "--dirty"]
    folder = os.path.dirname(os.path.abspath(aihwkit.__file__))
    try:
        result = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def load_mnist(args: argparse.Namespace, train: bool, device: torch.device) -> Data:
    """Load all images and labels to the device."""
    data = datasets.MNIST(args.data, download=True, train=train)
    return data.data.unsqueeze(1).float().div(255).to(device), data.targets.to(device)


def create_rpu_config(name: str, args: argparse.Namespace) -> Any:
    """Create the configuration as in the example."""
    if CONFIGS[name] is None:
        return FloatingPointRPUConfig()
    rpu_config = build_config(CONFIGS[name], device=SoftBoundsReferenceDevice(dw_min=args.dw_min))
    if args.transfer_every is not None:
        rpu_config.device.transfer_every = args.transfer_every
    mode_map = {
        "off": ProceduralParamsMode.OFF,
        "on": ProceduralParamsMode.ON,
        "auto": ProceduralParamsMode.AUTO,
    }
    rpu_config.runtime.procedural_params = mode_map[args.procedural_params]
    return rpu_config


def create_network(rpu_config: Any) -> nn.Module:
    """LeNet5 of the example."""
    return AnalogSequential(
        AnalogConv2d(1, 16, kernel_size=5, stride=1, rpu_config=rpu_config),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        AnalogConv2d(16, 32, kernel_size=5, stride=1, rpu_config=rpu_config),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        nn.Tanh(),
        nn.Flatten(),
        AnalogLinear(512, 128, rpu_config=rpu_config),
        nn.Tanh(),
        AnalogLinear(128, 10, rpu_config=rpu_config),
        nn.LogSoftmax(dim=1),
    )


class TimedTile:  # pylint: disable=too-few-public-methods
    """Forwards all calls to a C++ tile, and keeps the time of the main ones."""

    METHODS = ("forward", "backward", "update")

    def __init__(self, tile: Any, times: Dict[str, List[float]]):
        self._tile = tile
        self._times = times

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._tile, name)
        if not name.startswith(self.METHODS):
            return attribute

        def timed(*args: Any) -> Any:
            start = time.perf_counter()
            result = attribute(*args)
            self._times.setdefault(name, []).append(time.perf_counter() - start)
            return result

        return timed


class Trainer:
    """Trains one network."""

    def __init__(self, model: nn.Module, train_data: Data, args: argparse.Namespace):
        self.args = args
        self.images, self.labels = train_data
        self.device = self.images.device
        self.model = model.to(self.device)
        for analog_tile in self.model.analog_tiles():
            analog_tile.non_blocking = not args.blocking
        self.optimizer = AnalogSGD(self.model.parameters(), lr=args.learning_rate)
        self.optimizer.regroup_param_groups(self.model)
        self.loss = torch.zeros((), device=self.device)

    def sync(self) -> None:
        """Wait for the GPU."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def get_batches(self) -> List[Tensor]:
        """Shuffled indices of the images, without an incomplete last mini-batch."""
        batches = torch.randperm(len(self.images), device=self.device).split(self.args.batch_size)
        n_steps = len(self.images) // self.args.batch_size
        return list(batches[: min(n_steps, self.args.max_steps or n_steps)])

    def get_phases(self, batch: Tensor) -> Dict[str, Callable]:
        """The phases of one training step, to be called one after the other."""

        def forward() -> None:
            self.optimizer.zero_grad()
            self.loss = cross_entropy(self.model(self.images[batch]), self.labels[batch])

        return {
            "forward": forward,
            "backward": lambda: self.loss.backward(),  # pylint: disable=unnecessary-lambda
            "update": self.optimizer.step,
        }

    def train_epoch(self) -> Dict[str, float]:
        """Train one epoch, and time all steps after the warm-up (kernel tuning) together."""
        self.model.train()
        batches = self.get_batches()
        warmup = min(self.args.warmup, len(batches) // 2)
        total_loss = torch.zeros((), device=self.device)
        start = 0.0
        for i, batch in enumerate(batches):
            if i == warmup:
                self.sync()
                start = time.perf_counter()
            for phase in self.get_phases(batch).values():
                phase()
            total_loss += self.loss.detach()
        self.sync()
        return {
            "step_ms": 1e3 * (time.perf_counter() - start) / (len(batches) - warmup),
            "train_loss": total_loss.item() / len(batches),
        }

    def get_test_error(self, test_data: Data) -> float:
        """Test error in percent."""
        self.model.eval()
        n_correct = 0
        with torch.no_grad():
            for images, labels in zip(*(data.split(500) for data in test_data)):
                n_correct += (self.model(images).argmax(dim=1) == labels).sum().item()
        return 100 * (1 - n_correct / len(test_data[0]))

    def time_phases(self) -> Dict[str, float]:
        """Median wall-clock time in ms of each phase, synchronized before and after."""
        self.model.train()
        times: Dict[str, List[float]] = {phase: [] for phase in PHASES}
        for batch in self.get_batches()[: self.args.phase_steps]:
            for name, phase in self.get_phases(batch).items():
                self.sync()
                start = time.perf_counter()
                phase()
                self.sync()
                times[name].append(1e3 * (time.perf_counter() - start))
        return {name: statistics.median(values) for name, values in times.items()}

    def profile_update(self) -> Dict[str, Any]:
        """Average over the CUDA kernels of the update of all layers."""
        self.model.train()
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as prof:
            for i, batch in enumerate(self.get_batches()[: self.args.profile_steps]):
                phases = self.get_phases(batch)
                phases["forward"]()
                phases["backward"]()
                self.sync()
                time.sleep(0.001)  # separates the phases, see RANGE_SLACK_US
                with record_function("{}_{}".format(RANGE_PREFIX, i)):
                    phases["update"]()
                    self.sync()
                time.sleep(0.001)
        return self.get_trace_profile(prof)

    @staticmethod
    def get_trace_profile(prof: profile) -> Dict[str, Any]:
        """Kernels and CUDA calls of the marked ranges."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_file = os.path.join(tmp_dir, "trace.json")
            prof.export_chrome_trace(trace_file)
            with open(trace_file, encoding="utf-8") as file:
                return analyze_trace(json.load(file)["traceEvents"], staged=False)

    def run_steps(self, batches: List[Tensor]) -> None:
        """Whole training steps, synchronized only at the end."""
        for batch in batches:
            for phase in self.get_phases(batch).values():
                phase()
        self.sync()

    def profile_steps(self) -> Dict[str, Any]:
        """Time per step that the host spends in calls to CUDA, torch, and the C++ tiles.

        The phases are not synchronized, so that ``cudaStreamSynchronize`` is the time the host has
        to wait during normal training (``cudaDeviceSynchronize`` is from this script).
        """
        self.model.train()
        batches = self.get_batches()
        n_steps = len(batches[: self.args.profile_steps])
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        self.sync()
        with profile(activities=activities) as prof:
            with record_function(RANGE_PREFIX):
                self.run_steps(batches[:n_steps])
        result = self.get_trace_profile(prof)
        result.pop("stages_us")
        result["gpu_busy_us"] /= n_steps
        for entry in result["kernels"] + result["cuda_api"]:
            entry["us"] /= n_steps
            entry["calls"] /= n_steps
        result["torch"] = [
            {
                "name": event.key,
                "us": event.self_cpu_time_total / n_steps,
                "calls": event.count / n_steps,
            }
            for event in prof.key_averages()
            if event.self_cpu_time_total > 0
        ]
        result["torch"].sort(key=lambda entry: -float(entry["us"]))
        result["tiles"] = self.time_tiles(batches[-200:])
        return result

    def time_tiles(self, batches: List[Tensor]) -> List[Dict[str, Any]]:
        """Host time per step in the C++ tiles, without profiler."""
        analog_tiles = list(self.model.analog_tiles())
        original_tiles = [analog_tile.tile for analog_tile in analog_tiles]
        times: Dict[str, List[float]] = {}
        for analog_tile in analog_tiles:
            analog_tile.tile = TimedTile(analog_tile.tile, times)
        try:
            self.run_steps(batches)
        finally:
            for analog_tile, tile in zip(analog_tiles, original_tiles):
                analog_tile.tile = tile
        return [
            {"name": name, "us": 1e6 * sum(v) / len(batches), "calls": len(v) / len(batches)}
            for name, v in times.items()
        ]


def run_config(
    name: str, model: nn.Module, train_data: Data, test_data: Data, args: argparse.Namespace
) -> Dict[str, Any]:
    """Train with one learning rule."""
    print("\n=== {}, batch {}".format(name, args.batch_size), flush=True)
    trainer = Trainer(model, train_data, args)
    result: Dict[str, Any] = {"config": name, "batch_size": args.batch_size, "epochs": []}
    for i in range(args.epochs):
        epoch = trainer.train_epoch()
        epoch["test_error"] = trainer.get_test_error(test_data)
        result["epochs"].append(epoch)
        print(
            "epoch {}: {:.3f} ms per step, train loss {:.4f}, test error {:.2f} %".format(
                i + 1, epoch["step_ms"], epoch["train_loss"], epoch["test_error"]
            ),
            flush=True,
        )
    result["phases_ms"] = trainer.time_phases()
    print("  ".join("{} {:.3f} ms".format(*item) for item in result["phases_ms"].items()))
    if args.profile_steps > 0:
        result["update_profile"] = trainer.profile_update()
        for kernel in result["update_profile"]["kernels"][: args.top]:
            print("{us:>10.1f} us {calls:>6.1f}x  ".format(**kernel) + kernel["name"][:110])
        result["step_profile"] = trainer.profile_steps()
        print("whole step: GPU busy {gpu_busy_us:.1f} us".format(**result["step_profile"]))
        for call in result["step_profile"]["cuda_api"][: args.top]:
            print("{us:>10.1f} us {calls:>6.1f}x  {name}".format(**call))
        for call in result["step_profile"]["tiles"]:
            print("{us:>10.1f} us {calls:>6.1f}x  C++ tile: {name}".format(**call))
    return result


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Print one line for each learning rule."""
    columns = (
        "config",
        "init ms",
        "VRAM MB",
        "step ms",
        *(phase + " ms" for phase in PHASES),
        "test error %",
    )
    print("\n" + "".join("{:>14}".format(column) for column in columns))
    for result in results:
        values = [
            result.get("init_ms", 0.0),
            result.get("vram_mb", 0.0),
            result["epochs"][-1]["step_ms"],
            *(result["phases_ms"][phase] for phase in PHASES),
            result["epochs"][-1]["test_error"],
        ]
        line = "".join("{:>14.3f}".format(value) for value in values)
        print("{:>14}".format(result["config"]) + line)


def warmup_cuda_context(device: torch.device) -> None:
    """Initialize CUDA, cuBLAS, and caching allocator once before timing/VRAM measurements."""
    if device.type != "cuda":
        return
    rpu_config = build_config("agad", device=SoftBoundsReferenceDevice(dw_min=0.05))
    layer = AnalogLinear(16, 16, rpu_config=rpu_config).to(device)
    x_in = torch.randn(4, 16, device=device)
    out = layer(x_in)
    out.sum().backward()
    opt = AnalogSGD(layer.parameters(), lr=0.01)
    opt.step()
    torch.cuda.synchronize(device)
    del opt, out, x_in, layer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def run_benchmark(
    args: argparse.Namespace,
    create_model: Callable[[str, argparse.Namespace], nn.Module],
    load_data: Callable[[argparse.Namespace, bool, torch.device], Data] = load_mnist,
) -> None:
    """Train the network with all learning rules."""
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and aihwkit_has_cuda()):
        raise SystemExit("Needs a GPU and an aihwkit build with CUDA (see --device cpu).")

    environment = get_environment(device, args)
    environment["commit"] = get_library_commit()
    print(json.dumps(environment, indent=2))
    train_data = load_data(args, True, device)
    test_data = load_data(args, False, device)
    warmup_cuda_context(device)
    results = []
    for name in args.configs:
        torch.manual_seed(args.seed)
        gc.collect()
        free_before = 0
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            free_before, _ = torch.cuda.mem_get_info(device)
        t0 = time.perf_counter()
        model = create_model(name, args).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            free_after, _ = torch.cuda.mem_get_info(device)
            vram_mb = max(0.0, (free_before - free_after) / 1e6)
        else:
            vram_mb = 0.0
        init_ms = 1e3 * (time.perf_counter() - t0)
        res = run_config(name, model, train_data, test_data, args)
        res["init_ms"] = init_ms
        res["vram_mb"] = vram_mb
        results.append(res)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print_summary(results)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump({"environment": environment, "results": results}, file, indent=2)
        print("\nWrote {}".format(args.output))


def main() -> None:
    """Benchmark LeNet5."""
    run_benchmark(
        get_parser(__doc__).parse_args(),
        lambda name, args: create_network(create_rpu_config(name, args)),
    )


if __name__ == "__main__":
    main()
