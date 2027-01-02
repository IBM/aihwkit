# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Benchmark one analog tile: forward / backward / update, for AGAD and Chopped-TTv2.

Two measurements are done for each configuration:

1. Wall-clock time of each phase, with the GPU synchronized before and after.
2. A breakdown of the same phases into single CUDA kernels, obtained with the torch
   profiler (CUPTI). No changes to the C++ / CUDA code are needed.

The update of AGAD (``DynamicTransferCompound``) and Chopped-TTv2
(``ChoppedTransferCompound``) is additionally split into its stages:

* ``fast``:     pulse trains, choppers and pulsed update of the fast matrix A
* ``scale``:    reductions and host copies for ``auto_scale``
* ``read``:     read-out of A (one-hot forward pass)
* ``digital``:  ``kernelDynamicTransfer`` / ``kernelChoppedTransfer``
* ``write``:    pulse trains and pulsed update of the slow matrix C

The synapse is by default the soft-bounds model with the parameters of the AGAD paper
(Rasch et al., Nat. Commun. 15, 7133 (2024), Eqs. (4)-(6) and Fig. 3): bounds at +/-1,
``dw_min = 2 / n_states``, all variations 0.3, no write noise, at most 5 pulses, and a
transfer every 5 vectors. ``--synapse reram-sb`` uses the unchanged ``ReRamSB`` presets.

Other ways to combine devices are selected with ``--configs``: ``ttv1`` (``TransferCompound``),
``mixed-prec`` (``MixedPrecisionCompound``), ``vector`` (``VectorUnitCell``), ``one-sided``
(``OneSidedUnitCell``) and ``one-sided-refresh`` (same, with a refresh in each update).

Example::

    python benchmarks/bench_transfer_update.py --sizes 512 2048 --batch-sizes 32 512 \
        --output agad.json

Note:
    AGAD does not write to C before ``ceil(1 / in_chop_prob) * in_size * transfer_every``
    vectors were seen. The warm-up is thus extended to pass that point, as otherwise the
    ``write`` stage would be missing. Use ``--in-chop-prob`` to shorten it.
"""

import argparse
import gc
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import aihwkit
from aihwkit.simulator.configs import (
    OneSidedUnitCell,
    ProceduralParamsMode,
    SoftBoundsReferenceDevice,
    UnitCellRPUConfig,
    VectorUnitCell,
)
from aihwkit.simulator.presets import (
    AGADReRamSBPreset,
    ChoppedTTv2ReRamSBPreset,
    MixedPrecisionReRamSBPreset,
    ReRamSBPreset,
    ReRamSBPresetDevice,
    TikiTakaReRamSBPreset,
    TTv2ReRamSBPreset,
)
from aihwkit.simulator.tiles.analog import AnalogTileWithoutPeriphery


def create_pair_config(unit_cell: Callable, **kwargs: Any) -> UnitCellRPUConfig:
    """Two devices for each weight."""
    devices = [ReRamSBPresetDevice(), ReRamSBPresetDevice()]
    preset = ReRamSBPreset()
    return UnitCellRPUConfig(
        device=unit_cell(unit_cell_devices=devices, **kwargs),
        forward=preset.forward,
        backward=preset.backward,
        update=preset.update,
    )


CONFIGS: Dict[str, Callable] = {
    "agad": AGADReRamSBPreset,
    "cttv2": ChoppedTTv2ReRamSBPreset,
    "ttv2": TTv2ReRamSBPreset,
    "single": ReRamSBPreset,  # plain pulsed SGD on one device, as reference
    "ttv1": TikiTakaReRamSBPreset,
    "mixed-prec": MixedPrecisionReRamSBPreset,
    "vector": lambda: create_pair_config(VectorUnitCell),
    "one-sided": lambda: create_pair_config(OneSidedUnitCell),
    "one-sided-refresh": lambda: create_pair_config(OneSidedUnitCell, refresh_every=1),
}
DEFAULT_CONFIGS = ["agad", "cttv2", "ttv2", "single"]
TRANSFER = ("agad", "cttv2", "ttv2", "ttv1")  # fast and slow matrix
STAGED = ("agad", "cttv2")
PHASES = ("forward", "backward", "update")
GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
RANGE_PREFIX = "bench_iter"
RANGE_SLACK_US = 200.0  # tolerance for the CPU / GPU clock alignment of the trace
DIGITAL_KERNELS = re.compile(r"kernel(Dynamic|Chopped)Transfer\b")


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=DEFAULT_CONFIGS)
    parser.add_argument(
        "--sizes", nargs="+", default=["512"], help="N or OUTxIN, e.g. 512 256x1024"
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 512])
    parser.add_argument(
        "--synapse",
        choices=["paper", "reram-sb"],
        default="paper",
        help="soft-bounds device as in the AGAD paper, or the ReRamSB presets",
    )
    parser.add_argument("--n-states", type=float, default=20, help="only for the paper synapse")
    parser.add_argument("--desired-bl", type=int, help="override the maximal number of pulses")
    parser.add_argument("--transfer-every", type=float, help="override, in number of vectors")
    parser.add_argument(
        "--units-in-mbatch",
        dest="units_in_mbatch",
        action="store_true",
        default=None,
        help="interpret --transfer-every in mini-batches (overrides preset/paper default)",
    )
    parser.add_argument(
        "--no-units-in-mbatch",
        dest="units_in_mbatch",
        action="store_false",
        help="interpret --transfer-every in fast-update vectors (overrides preset/paper default)",
    )
    parser.add_argument("--in-chop-prob", type=float, help="override of the preset value")
    parser.add_argument("--dw-min-std", type=float, help="override the pulse noise of all devices")
    parser.add_argument("--write-noise-std", type=float, help="override it for all devices")
    parser.add_argument(
        "--procedural-params",
        choices=["off", "on", "auto"],
        default="off",
        help="static D2D parameter generation mode (off, on, auto)",
    )
    parser.add_argument("--repeats", type=int, default=50, help="timed iterations per phase")
    parser.add_argument("--warmup", type=int, default=10, help="minimal number of warm-up updates")
    parser.add_argument("--profile-repeats", type=int, default=5, help="0 disables the profiler")
    parser.add_argument("--top", type=int, default=12, help="number of kernels to print")
    parser.add_argument("--device", default="cuda", help="'cpu' only checks that the script runs")
    parser.add_argument("--nvtx", action="store_true", help="mark the phases for nsys")
    parser.add_argument("--keep-traces", metavar="DIR", help="keep the chrome traces here")
    parser.add_argument("--label", default="", help="free text stored in the output")
    parser.add_argument("--output", help="write all results to this JSON file")
    return parser.parse_args()


# ---------------------------------------------------------------------------------------
# Set-up
# ---------------------------------------------------------------------------------------


def get_environment(device: torch.device, args: argparse.Namespace) -> Dict[str, Any]:
    """Collect what is needed to compare two result files."""
    try:
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "label": args.label,
        "arguments": vars(args),
        "commit": commit,
        "aihwkit": aihwkit.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "none (CPU)",
        "python": platform.python_version(),
    }


def create_paper_device(n_states: float) -> SoftBoundsReferenceDevice:
    """Soft-bounds device of the AGAD paper, without reference offset (sigma_r = 0)."""
    return SoftBoundsReferenceDevice(
        w_max=1.0,
        w_min=-1.0,
        w_max_dtod=0.3,
        w_min_dtod=0.3,
        dw_min=2.0 / n_states,
        dw_min_dtod=0.3,
        dw_min_dtod_log_normal=True,
        up_down_dtod=0.3,
        dw_min_std=0.3,
        mult_noise=False,
        write_noise_std=0.0,
        subtract_symmetry_point=True,
    )


def use_paper_settings(name: str, rpu_config: Any, n_states: float) -> None:
    """Replace the devices and the hyper-parameters by those of the AGAD paper."""
    rpu_config.update.desired_bl = 5
    if name == "single":
        rpu_config.device = create_paper_device(n_states)
        return
    compound = rpu_config.device
    if name == "mixed-prec":  # writes the digital matrix to the device in each update
        compound.device = create_paper_device(n_states)
        return
    compound.unit_cell_devices = [create_paper_device(n_states) for _ in range(2)]
    if name not in TRANSFER:
        return
    compound.transfer_every = 5
    compound.units_in_mbatch = False
    compound.fast_lr = 1.0
    if name != "ttv1":  # has no digital buffer
        compound.auto_granularity = 200
    if name in STAGED:
        compound.in_chop_prob = 0.1


def create_rpu_config(name: str, args: argparse.Namespace) -> Any:
    """Create the preset and apply the overrides."""
    rpu_config = CONFIGS[name]()
    if args.synapse == "paper":
        use_paper_settings(name, rpu_config, args.n_states)
    if args.desired_bl is not None:
        rpu_config.update.desired_bl = args.desired_bl
    if name in TRANSFER and args.transfer_every is not None:
        rpu_config.device.transfer_every = args.transfer_every
    if name in TRANSFER and args.units_in_mbatch is not None:
        rpu_config.device.units_in_mbatch = args.units_in_mbatch
    if name in STAGED and args.in_chop_prob is not None:
        rpu_config.device.in_chop_prob = args.in_chop_prob
    if name == "single":
        devices = [rpu_config.device]
    elif name == "mixed-prec":
        devices = [rpu_config.device.device]
    else:
        devices = rpu_config.device.unit_cell_devices
    for device in devices:
        if args.dw_min_std is not None:
            device.dw_min_std = args.dw_min_std
        if args.write_noise_std is not None:
            device.write_noise_std = args.write_noise_std
    mode_map = {
        "off": ProceduralParamsMode.OFF,
        "on": ProceduralParamsMode.ON,
        "auto": ProceduralParamsMode.AUTO,
    }
    rpu_config.runtime.procedural_params = mode_map[args.procedural_params]
    return rpu_config


def get_warmup(name: str, rpu_config: Any, in_size: int, m_batch: int, minimum: int) -> int:
    """Number of updates until the steady state is reached (see note in the module docs)."""
    if name != "agad":
        return minimum
    device = rpu_config.device
    if device.transfer_every <= 0 or not device.transfer_columns:
        raise ValueError("Warm-up is only known for column transfer, with a fixed period.")
    n_samples = max(math.ceil(1.0 / device.in_chop_prob), 2)
    every_vectors = (
        max(math.ceil(device.transfer_every * m_batch), 1)
        if device.units_in_mbatch
        else max(round(device.transfer_every), 1)
    )
    n_vectors = n_samples * in_size * every_vectors
    return minimum + math.ceil(n_vectors / m_batch)


# ---------------------------------------------------------------------------------------
# Trace analysis
# ---------------------------------------------------------------------------------------


def short_name(name: str) -> str:
    """Strip return type, arguments and name spaces, but keep the template arguments."""
    name = re.sub(r"\(anonymous namespace\)::", "", name)
    depth, end = 0, len(name)
    for i, char in enumerate(name):
        depth += (char == "<") - (char == ">")
        if char == "(" and depth == 0:
            end = i
            break
    name = re.sub(r"\b(?:\w+::)+", "", name[:end])
    return re.sub(r"^void ", "", name).strip()


def assign_stages(events: List[Dict]) -> List[str]:
    """Assign the GPU events of ONE update to the stages, based on their order."""
    digital = [i for i, e in enumerate(events) if DIGITAL_KERNELS.search(e["name"])]
    pulsed = [i for i, e in enumerate(events) if "WeightOutputFunctor" in e["name"]]
    if not digital or not pulsed:
        return ["fast"] * len(events)  # no transfer happened in this update

    stages = []
    for i, event in enumerate(events):
        name = event["name"]
        if re.search(r"Memcpy.*(DtoH|Device -> )", name):
            stage = "scale"
        elif i <= pulsed[0]:
            stage = "fast"
        elif i > digital[0]:
            stage = "write"
        elif i == digital[0] or re.search(r"Memcpy.*(DtoD|Device -> Device)", name):
            stage = "digital"
        elif re.search(r"reduce", name, re.I):
            stage = "scale"
        else:
            stage = "read"
        stages.append(stage)
    return stages


def busy_time(events: List[Dict]) -> float:
    """Length of the union of all event intervals."""
    total, last_end = 0.0, -math.inf
    for event in sorted(events, key=lambda e: e["ts"]):
        end = event["ts"] + event["dur"]
        total += max(0.0, end - max(event["ts"], last_end))
        last_end = max(last_end, end)
    return total


def analyze_trace(trace_events: List[Dict], staged: bool) -> Dict[str, Any]:
    """Average GPU kernels and CUDA API calls over the marked iterations (all in us)."""
    spans = [e for e in trace_events if e.get("ph") == "X" and "dur" in e]
    ranges = [
        e for e in spans if e.get("cat") == "user_annotation" and e["name"].startswith(RANGE_PREFIX)
    ]
    gpu_events = sorted((e for e in spans if e.get("cat") in GPU_CATEGORIES), key=lambda e: e["ts"])
    api_events = [e for e in spans if e.get("cat") == "cuda_runtime"]

    n_iter = max(len(ranges), 1)
    kernels: Dict = defaultdict(lambda: [0.0, 0])
    stages: Dict = defaultdict(float)
    api: Dict = defaultdict(lambda: [0.0, 0])
    gpu_busy = 0.0

    for rng in ranges:
        start, end = rng["ts"], rng["ts"] + rng["dur"]
        in_gpu = [
            e for e in gpu_events if start - RANGE_SLACK_US <= e["ts"] <= end + RANGE_SLACK_US
        ]
        gpu_busy += busy_time(in_gpu)
        for event, stage in zip(in_gpu, assign_stages(in_gpu) if staged else [""] * len(in_gpu)):
            entry = kernels[(stage, short_name(event["name"]))]
            entry[0] += event["dur"]
            entry[1] += 1
            stages[stage] += event["dur"]
        for event in api_events:
            if start <= event["ts"] <= end:
                entry = api[event["name"]]
                entry[0] += event["dur"]
                entry[1] += 1

    return {
        "gpu_busy_us": gpu_busy / n_iter,
        "stages_us": {k: v / n_iter for k, v in stages.items()} if staged else {},
        "kernels": [
            {"stage": k[0], "name": k[1], "us": v[0] / n_iter, "calls": v[1] / n_iter}
            for k, v in sorted(kernels.items(), key=lambda item: -item[1][0])
        ],
        "cuda_api": [
            {"name": k, "us": v[0] / n_iter, "calls": v[1] / n_iter}
            for k, v in sorted(api.items(), key=lambda item: -item[1][0])
        ],
    }


# ---------------------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------------------


class Runner:
    """Runs the phases of one tile with fixed inputs."""

    def __init__(
        self, rpu_config: Any, out_size: int, in_size: int, m_batch: int, device: torch.device
    ):
        torch.manual_seed(4321)
        self.device = device
        self.analog_tile = AnalogTileWithoutPeriphery(out_size, in_size, rpu_config)
        self.analog_tile.tile.set_weights(0.3 * (2 * torch.rand(out_size, in_size) - 1))
        self.analog_tile.set_learning_rate(0.1)
        if device.type == "cuda":
            self.analog_tile = self.analog_tile.cuda(device)

        # the C++ tile is called directly to exclude the overhead of autograd / periphery
        tile = self.analog_tile.tile
        x_input = torch.randn(m_batch, in_size, device=device)
        d_input = 0.1 * torch.randn(m_batch, out_size, device=device)
        self.phases: Dict[str, Callable] = {
            "forward": lambda: tile.forward(x_input, False),
            "backward": lambda: tile.backward(d_input, False),
            "update": lambda: tile.update(x_input, d_input, False),
        }

    def sync(self) -> None:
        """Wait for the GPU."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def time_phase(self, phase: str, repeats: int, nvtx: bool) -> List[float]:
        """Wall-clock times in us."""
        times = []
        for _ in range(repeats):
            self.sync()
            if nvtx:
                torch.cuda.nvtx.range_push(phase)
            start = time.perf_counter()
            self.phases[phase]()
            self.sync()
            times.append(1e6 * (time.perf_counter() - start))
            if nvtx:
                torch.cuda.nvtx.range_pop()
        return times

    def profile_phase(self, phase: str, repeats: int, staged: bool, trace_file: str) -> Dict:
        """Kernel breakdown from the torch profiler."""
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as prof:
            for i in range(repeats):
                self.sync()
                time.sleep(0.001)  # separates the iterations, see RANGE_SLACK_US
                with record_function("{}_{}".format(RANGE_PREFIX, i)):
                    self.phases[phase]()
                    self.sync()
            time.sleep(0.001)
        prof.export_chrome_trace(trace_file)
        with open(trace_file, encoding="utf-8") as file:
            return analyze_trace(json.load(file)["traceEvents"], staged)


def run_config(
    name: str, out_size: int, in_size: int, m_batch: int, args: argparse.Namespace, trace_dir: str
) -> Dict[str, Any]:
    """Benchmark one configuration."""
    device = torch.device(args.device)
    rpu_config = create_rpu_config(name, args)
    warmup = get_warmup(name, rpu_config, in_size, m_batch, args.warmup)
    gc.collect()
    free_before = 0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        free_before, _ = torch.cuda.mem_get_info(device)
    t0 = time.perf_counter()
    runner = Runner(rpu_config, out_size, in_size, m_batch, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        free_after, _ = torch.cuda.mem_get_info(device)
        vram_mb = max(0.0, (free_before - free_after) / 1e6)
    else:
        vram_mb = 0.0
    init_ms = 1e3 * (time.perf_counter() - t0)

    title = "{} {}x{} (out x in), batch {}".format(name, out_size, in_size, m_batch)
    print(
        "\n=== {} [warm-up: {} updates, init: {:.1f} ms, VRAM: {:.1f} MB]".format(
            title, warmup, init_ms, vram_mb
        ),
        flush=True,
    )
    for phase in PHASES:  # also triggers the kernel tuning of the first update
        for _ in range(warmup if phase == "update" else args.warmup):
            runner.phases[phase]()

    result: Dict[str, Any] = {
        "config": name,
        "out_size": out_size,
        "in_size": in_size,
        "batch_size": m_batch,
        "warmup": warmup,
        "init_ms": init_ms,
        "vram_mb": vram_mb,
        "phases": {},
    }
    for phase in PHASES:
        times = runner.time_phase(phase, args.repeats, args.nvtx)
        result["phases"][phase] = {
            "median_us": statistics.median(times),
            "min_us": min(times),
            "max_us": max(times),
        }
    if args.profile_repeats > 0:
        for phase in PHASES:
            file_name = "{}_{}x{}_b{}_{}.json".format(name, out_size, in_size, m_batch, phase)
            result["phases"][phase]["profile"] = runner.profile_phase(
                phase,
                args.profile_repeats,
                phase == "update" and name in STAGED,
                os.path.join(trace_dir, file_name),
            )
    print_result(result, args.top)
    return result


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------


def print_result(result: Dict[str, Any], top: int) -> None:
    """Print the tables of one configuration."""
    print(
        "{:<10}{:>12}{:>12}{:>12}{:>12}".format("phase", "median us", "min us", "GPU us", "idle %")
    )
    for phase, res in result["phases"].items():
        busy: Optional[float] = res.get("profile", {}).get("gpu_busy_us")
        line = "{:<10}{:>12.1f}{:>12.1f}".format(phase, res["median_us"], res["min_us"])
        if busy:
            # idle: wall time without the profiler, minus the time the GPU was busy
            idle = 100 * max(0.0, 1 - busy / res["median_us"])
            line += "{:>12.1f}{:>12.0f}".format(busy, idle)
        print(line)

    prof = result["phases"]["update"].get("profile")
    if not prof or not prof["kernels"]:
        return
    total = sum(k["us"] for k in prof["kernels"])
    if prof["stages_us"]:
        print("\n  update stages (GPU us):")
        for stage in ("fast", "scale", "read", "digital", "write"):
            value = prof["stages_us"].get(stage, 0.0)
            print("  {:<10}{:>10.1f}{:>7.1f} %".format(stage, value, 100 * value / total))
    print("\n  update kernels (GPU us per update):")
    for kernel in prof["kernels"][:top]:
        print(
            "  {:>10.1f}{:>7.1f} %{:>7.1f}x  {:<8} {}".format(
                kernel["us"],
                100 * kernel["us"] / total,
                kernel["calls"],
                kernel["stage"],
                kernel["name"][:110],
            )
        )
    print("\n  update CUDA API calls (host us per update, includes waiting for the GPU):")
    for call in prof["cuda_api"][:8]:
        print("  {:>10.1f}{:>7.1f}x  {}".format(call["us"], call["calls"], call["name"]))


def warmup_cuda_context(device: torch.device) -> None:
    """Initialize CUDA, cuBLAS, and caching allocator once before timing/VRAM measurements."""
    if device.type != "cuda":
        return
    runner = Runner(AGADReRamSBPreset(), 16, 16, 4, device)
    for phase in PHASES:
        runner.phases[phase]()
    runner.sync()
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def main() -> None:
    """Run all combinations."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and aihwkit_has_cuda()):
        raise SystemExit("Needs a GPU and an aihwkit build with CUDA (see --device cpu).")

    environment = get_environment(device, args)
    print(json.dumps(environment, indent=2))
    warmup_cuda_context(device)
    results = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        trace_dir = args.keep_traces or tmp_dir
        os.makedirs(trace_dir, exist_ok=True)
        for size in args.sizes:
            out_size, in_size = (int(s) for s in (size.split("x") * 2)[:2])
            for m_batch in args.batch_sizes:
                for name in args.configs:
                    results.append(run_config(name, out_size, in_size, m_batch, args, trace_dir))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump({"environment": environment, "results": results}, file, indent=2)
        print("\nWrote {}".format(args.output))


def aihwkit_has_cuda() -> bool:
    """Whether aihwkit was compiled with CUDA."""
    from aihwkit.simulator.rpu_base import cuda  # pylint: disable=import-outside-toplevel

    return cuda.is_compiled()


if __name__ == "__main__":
    main()
