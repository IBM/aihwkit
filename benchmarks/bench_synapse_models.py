# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Benchmark the pulsed update for all synapse models, to find slow CUDA kernels.

Each device model has its own code for the response to a pulse. It is timed in two cases:

* ``single``: plain pulsed SGD on one device, and
* ``agad``:   the devices are used for the matrices A and C of AGAD. The time of the update of A is
  given as well, as it is most of the work.

Bounds, step size, variations, and noise are the same for all models, and follow the AGAD paper
(see ``bench_transfer_update.py``), so that differences come from the code of the model. The model
``sb-ref`` is the one that was already optimized, and serves as reference.

Example::

    python benchmarks/bench_synapse_models.py --output synapses.json
"""

import argparse
import json
import os
import statistics
import tempfile
from typing import Any, Callable, Dict, List

import torch

from aihwkit.simulator.configs import (
    ConstantStepDevice,
    ExpStepDevice,
    LinearStepDevice,
    PiecewiseStepDevice,
    PowStepDevice,
    PowStepReferenceDevice,
    SoftBoundsDevice,
    SoftBoundsPmaxDevice,
    SoftBoundsReferenceDevice,
)
from bench_transfer_update import (
    CONFIGS,
    Runner,
    aihwkit_has_cuda,
    get_environment,
    get_warmup,
    use_paper_settings,
)

PULSED_KERNEL = "kernelUpdateW"
FAST_KERNEL = "WeightOutput"  # part of the name of the kernels for A


def get_devices(args: argparse.Namespace) -> Dict[str, Callable]:
    """Functions that create the devices."""
    pmax = {
        "p_max": args.n_states,
        "alpha": 1.0 / args.n_states,
        "range_min": -1.0,
        "range_max": 1.0,
        "w_max_dtod": 0.3,
        "w_min_dtod": 0.3,
        "dw_min_dtod": 0.3,
        "up_down_dtod": 0.3,
    }
    basic = {
        "w_max": 1.0,
        "w_min": -1.0,
        "w_max_dtod": 0.3,
        "w_min_dtod": 0.3,
        "dw_min": 2.0 / args.n_states,
        "dw_min_dtod": 0.3,
        "dw_min_dtod_log_normal": True,
        "up_down_dtod": 0.3,
        "dw_min_std": args.dw_min_std,
    }
    # constant step has no write noise. Above 0.33, it cannot simply add up the pulses
    noisy = {**basic, "write_noise_std": args.write_noise_std}
    linear = {**noisy, "gamma_up": 0.5, "gamma_down": 0.5}
    nodes = {"piecewise_up": [1.5, 1.2, 1, 0.6, 0.2], "piecewise_down": [0.2, 0.6, 1, 1.2, 1.5]}
    return {
        "sb-ref": lambda: SoftBoundsReferenceDevice(**noisy, subtract_symmetry_point=True),
        "constant": lambda: ConstantStepDevice(**basic),
        "constant-noisy": lambda: ConstantStepDevice(**{**basic, "dw_min_std": 0.5}),
        "linear": lambda: LinearStepDevice(**linear, mult_noise=True),
        "linear-add": lambda: LinearStepDevice(**linear, mult_noise=False),
        "sb": lambda: SoftBoundsDevice(**noisy),
        "sb-pmax": lambda: SoftBoundsPmaxDevice(
            **pmax, dw_min_std=args.dw_min_std, write_noise_std=args.write_noise_std
        ),
        "exp": lambda: ExpStepDevice(**noisy),
        "exp-complex": lambda: ExpStepDevice(**noisy, dw_min_std_add=0.1, dw_min_std_slope=0.1),
        "pow": lambda: PowStepDevice(**noisy, pow_gamma=2.0),
        "pow-ref": lambda: PowStepReferenceDevice(
            **basic, pow_gamma=2.0, subtract_symmetry_point=True
        ),
        "piecewise": lambda: PiecewiseStepDevice(**noisy, **nodes),
    }


DEVICE_NAMES = list(get_devices(argparse.Namespace(n_states=1, dw_min_std=0, write_noise_std=0)))


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--synapses", nargs="+", choices=DEVICE_NAMES, default=DEVICE_NAMES)
    parser.add_argument(
        "--configs", nargs="+", choices=["single", "agad"], default=["single", "agad"]
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 512])
    parser.add_argument("--n-states", type=float, default=20)
    parser.add_argument("--dw-min-std", type=float, default=0.3, help="pulse noise")
    parser.add_argument("--write-noise-std", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=30, help="timed updates")
    parser.add_argument("--warmup", type=int, default=10, help="minimal number of warm-up updates")
    parser.add_argument("--profile-repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda", help="'cpu' only checks that the script runs")
    parser.add_argument("--label", default="", help="free text stored in the output")
    parser.add_argument("--output", help="write all results to this JSON file")
    return parser.parse_args()


def create_rpu_config(config: str, synapse: str, args: argparse.Namespace) -> Any:
    """AGAD with the settings of the paper, or a single device, with another synapse model."""
    create_device = get_devices(args)[synapse]
    rpu_config = CONFIGS[config]()
    use_paper_settings(config, rpu_config, args.n_states)
    if config == "single":
        rpu_config.device = create_device()
    else:
        rpu_config.device.unit_cell_devices = [create_device(), create_device()]
    return rpu_config


def run_update(
    config: str, synapse: str, size: int, m_batch: int, args: argparse.Namespace
) -> Dict[str, Any]:
    """Time the update, and the pulsed kernels in it."""
    rpu_config = create_rpu_config(config, synapse, args)
    warmup = get_warmup(config, rpu_config, size, m_batch, args.warmup)
    runner = Runner(rpu_config, size, size, m_batch, torch.device(args.device))
    for _ in range(warmup):  # also triggers the kernel tuning of the first update
        runner.phases["update"]()
    result: Dict[str, Any] = {
        "update_us": statistics.median(runner.time_phase("update", args.repeats, False))
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        trace_file = os.path.join(tmp_dir, "trace.json")
        profile = runner.profile_phase("update", args.profile_repeats, False, trace_file)
    kernels = [kernel for kernel in profile["kernels"] if PULSED_KERNEL in kernel["name"]]
    if config == "agad":
        kernels = [kernel for kernel in kernels if FAST_KERNEL in kernel["name"]]
    result["pulsed_us"] = sum(kernel["us"] for kernel in kernels)
    result["pulsed_kernel"] = kernels[0]["name"] if kernels else ""
    result["profile"] = profile
    return result


def print_results(results: List[Dict[str, Any]]) -> None:
    """Print a table of the models for each configuration."""
    header = "{:>16}{:>14}{:>14}{:>10}  {}".format(
        "synapse", "update us", "pulses us", "relative", "kernel"
    )
    title, reference = "", 0.0
    for result in results:
        new_title = "{config} {size}x{size}, batch {batch_size}".format(**result)
        if new_title != title:
            title, reference = new_title, 0.0
            print("\n=== {}\n{}".format(title, header))
        if "error" in result:
            print("{synapse:>16}  failed: {error}".format(**result))
            continue
        reference = reference or result["pulsed_us"]  # the first model in the table
        print(
            "{synapse:>16}{update_us:>14.1f}{pulsed_us:>14.1f}".format(**result)
            + "{:>10.2f}".format(result["pulsed_us"] / reference if reference else 0.0)
            + "  {}".format(result["pulsed_kernel"][:100])
        )


def main() -> None:
    """Run all combinations."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and aihwkit_has_cuda()):
        raise SystemExit("Needs a GPU and an aihwkit build with CUDA (see --device cpu).")

    environment = get_environment(device, args)
    print(json.dumps(environment, indent=2), flush=True)
    results = []
    for config in args.configs:
        for size in args.sizes:
            for m_batch in args.batch_sizes:
                first = len(results)
                for synapse in args.synapses:
                    result = {
                        "config": config,
                        "synapse": synapse,
                        "size": size,
                        "batch_size": m_batch,
                    }
                    try:
                        result.update(run_update(config, synapse, size, m_batch, args))
                    except RuntimeError as error:  # not all models have all kernels
                        result["error"] = str(error).strip().splitlines()[-1]
                    results.append(result)
                print_results(results[first:])

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump({"environment": environment, "results": results}, file, indent=2)
        print("\nWrote {}".format(args.output))


if __name__ == "__main__":
    main()
