# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Verify the pulsed update, mainly of the fast matrix A of AGAD / Chopped-TTv2.

The tests protect changes of the (CUDA) update kernels. The numpy model applies every single
pulse one after the other, for soft-bounds devices whose step size depends on the current state.
It thus has a different result as soon as the order of the pulses on a device is changed.

* Without noise and with pulse probability 1, all numbers have to agree.
* With noise, or with random pulses, mean and variance over many devices have to agree.
* The noise of a single pulse has to be normal distributed, including its tails.
"""

from collections import defaultdict
from itertools import product
from math import erfc, sqrt
from typing import Any, Dict, List, NamedTuple, Tuple
from unittest import SkipTest, TestCase

import numpy as np
from parameterized import parameterized
from torch import Tensor, device as torch_device, from_numpy, manual_seed, zeros

from aihwkit.nn import AnalogConv2d
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import (
    ChoppedTransferCompound,
    ConstantStepDevice,
    DynamicTransferCompound,
    ExpStepDevice,
    IOParameters,
    LinearStepDevice,
    PiecewiseStepDevice,
    PowStepDevice,
    PowStepReferenceDevice,
    SingleRPUConfig,
    SoftBoundsReferenceDevice,
    UnitCellRPUConfig,
    UpdateParameters,
)
from aihwkit.simulator.parameters.enums import NoiseManagementType
from aihwkit.simulator.rpu_base import cuda
from aihwkit.simulator.tiles.analog import AnalogTileWithoutPeriphery

DW_MIN = 0.1
TAIL_WEIGHTENING = 1.0
CHOP_EVERY = 2  # regular chopper: switches with every 2nd read-out of the same column


class Setup(NamedTuple):
    """Parameters of one test case."""

    algorithm: str  # "agad" or "cttv2"
    use_cuda: bool
    n_pulses: int = 5
    transfer_every: int = 5
    chopper: bool = True
    noise: float = 0.0
    dtod: float = 0.3
    write_noise: float = 0.0
    mult_noise: bool = False
    management: bool = False  # dynamic length of the pulse trains, needs its own GPU format
    w_max: float = 1.0
    up_down: float = 0.0
    synapse: str = "sb-ref"
    corrupt: float = 0.0  # fraction of devices that are stuck at a random value
    transfer_io: Tuple[Tuple[str, float], ...] = ()  # non-perfect read-out of A


# deterministic read-out, where many values are beyond the bound
READ_IO = (
    ("inp_bound", 0.8),
    ("inp_res", 1 / 127),
    ("inp_asymmetry", 0.05),
    ("out_bound", 0.3),
    ("out_res", 1 / 127),
    ("out_scale", 0.75),
)

PIECEWISE_UP, PIECEWISE_DOWN = [1.5, 1.2, 1.0, 0.6, 0.1], [0.2, 0.7, 1.0, 1.1, 1.4]


def create_synapse(setup: Setup) -> Any:
    """Device model of the test case."""
    # pylint: disable=too-many-return-statements
    if setup.synapse == "sb-ref":
        return create_soft_bounds(setup)
    kwargs: Dict[str, Any] = {
        "w_max": setup.w_max,
        "w_min": -1.0,
        "w_max_dtod": setup.dtod,
        "w_min_dtod": setup.dtod,
        "dw_min": DW_MIN,
        "dw_min_dtod": setup.dtod,
        "dw_min_dtod_log_normal": True,
        "up_down": setup.up_down,
        "up_down_dtod": setup.dtod,
        "dw_min_std": setup.noise,
        "corrupt_devices_prob": setup.corrupt,
        "corrupt_devices_range": 1.0,
        "construction_seed": 123,
    }
    if setup.synapse == "constant":
        return ConstantStepDevice(**kwargs)
    if setup.synapse == "pow-ref":
        return PowStepReferenceDevice(
            **kwargs, pow_gamma=2.0, pow_gamma_dtod=0.1, subtract_symmetry_point=True
        )
    kwargs["write_noise_std"] = setup.write_noise
    if setup.synapse == "linear":
        return LinearStepDevice(**kwargs, gamma_up=0.5, gamma_down=0.7, mult_noise=setup.mult_noise)
    if setup.synapse == "exp":
        return ExpStepDevice(**kwargs)
    if setup.synapse == "exp-complex":  # has its own code, but is the same without noise
        return ExpStepDevice(**kwargs, dw_min_std_add=0.1, dw_min_std_slope=0.1)
    if setup.synapse == "pow":
        return PowStepDevice(**kwargs, pow_gamma=2.0, pow_gamma_dtod=0.1)
    if setup.synapse == "piecewise":
        return PiecewiseStepDevice(
            **kwargs, piecewise_up=PIECEWISE_UP, piecewise_down=PIECEWISE_DOWN
        )
    raise ValueError("Unknown synapse " + setup.synapse)


def create_soft_bounds(setup: Setup) -> SoftBoundsReferenceDevice:
    """Soft-bounds synapse as in the AGAD paper."""
    return SoftBoundsReferenceDevice(
        w_max=setup.w_max,
        w_min=-1.0,
        w_max_dtod=setup.dtod,
        w_min_dtod=setup.dtod,
        dw_min=DW_MIN,
        dw_min_dtod=setup.dtod,
        dw_min_dtod_log_normal=True,
        up_down=setup.up_down,
        up_down_dtod=setup.dtod,
        dw_min_std=setup.noise,
        write_noise_std=setup.write_noise,
        mult_noise=setup.mult_noise,
        corrupt_devices_prob=setup.corrupt,
        corrupt_devices_range=1.0,
        subtract_symmetry_point=True,
        construction_seed=123,
    )


def create_rpu_config(setup: Setup) -> UnitCellRPUConfig:
    """Transfer compound with two devices, with a fixed pulse probability."""
    transfer_io = IOParameters(is_perfect=True)
    if setup.transfer_io:
        transfer_io = IOParameters(inp_res=0.0, inp_bound=0.0, out_res=0.0, out_bound=0.0)
        transfer_io.out_noise = 0.0
        transfer_io.noise_management = NoiseManagementType.NONE
        for name, value in setup.transfer_io:
            setattr(transfer_io, name, value)
    kwargs: Dict[str, Any] = {
        "unit_cell_devices": [create_synapse(setup), create_synapse(setup)],
        "transfer_every": setup.transfer_every,
        "units_in_mbatch": False,
        "transfer_columns": True,
        "transfer_forward": transfer_io,
        "transfer_update": UpdateParameters(
            desired_bl=1, update_bl_management=False, update_management=False
        ),
        "fast_lr": DW_MIN * setup.n_pulses,  # pulse probability is |x * d|
        "scale_fast_lr": False,
        "auto_scale": False,
        "auto_granularity": 0.0,
        "buffer_granularity": 1e6,  # no write to C, the buffer just accumulates
        "in_chop_prob": 1.0 / CHOP_EVERY if setup.chopper else 0.0,
        "in_chop_random": False,
        "out_chop_prob": 0.0,
    }
    if setup.algorithm == "agad":
        device: Any = DynamicTransferCompound(tail_weightening=TAIL_WEIGHTENING, **kwargs)
    else:
        device = ChoppedTransferCompound(**kwargs)
    return UnitCellRPUConfig(
        device=device,
        update=UpdateParameters(
            desired_bl=setup.n_pulses,
            update_bl_management=setup.management,
            update_management=setup.management,
        ),
    )


class NumpyModel:
    """Sequential model of the update of A, of the choppers, and of the read-outs of A."""

    # pylint: disable=too-many-instance-attributes

    def __init__(self, setup: Setup, params: Dict[str, np.ndarray], seed: int = 1):
        self.setup = setup
        # with write noise, the update is done on the persistent weight
        name = "persistent_weights_0" if setup.write_noise > 0 else "hidden_weights_0"
        self.w_fast = params[name].astype(np.float64)
        self.params = {key: value.astype(np.float64) for key, value in params.items()}
        self.chopper = np.ones(self.w_fast.shape[1])
        self.last_chopper = self.chopper.copy()  # at the last read-out of each column
        self.readout = np.zeros_like(self.w_fast)
        self.past_mean = np.zeros_like(self.w_fast)
        self.n_vectors = 0
        self.n_transfers = 0
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def divide(weight: np.ndarray, bound: np.ndarray) -> np.ndarray:
        """Weight relative to the bound, or 0 for a bound of 0 (constant steps until clipped)."""
        return np.divide(weight, bound, out=np.zeros_like(weight), where=bound != 0)

    def get_steps(self, weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Change of the weight for an up and a down pulse, without noise."""
        par, synapse = self.params, self.setup.synapse
        dw_up, dw_down = par["dwmin_up_0"], -par["dwmin_down_0"]
        w_max, w_min = par["max_bound_0"], par["min_bound_0"]
        if synapse == "sb-ref":  # Eq. (4) of the AGAD paper
            return (
                dw_up * (1 - self.divide(weight, w_max)),
                dw_down * (1 - self.divide(weight, w_min)),
            )
        if synapse == "constant":
            return dw_up, dw_down
        if synapse == "linear":
            return dw_up + par["slope_up_0"] * weight, dw_down - par["slope_down_0"] * weight
        position = np.where(w_max > w_min, self.divide(weight - w_min, w_max - w_min), 0.5)
        if synapse in ("pow", "pow-ref"):
            return (
                dw_up * (1 - position) ** par["gamma_up_0"],
                dw_down * position ** par["gamma_down_0"],
            )
        if synapse == "piecewise":
            nodes = np.linspace(0, 1, len(PIECEWISE_UP))
            return (
                dw_up * np.interp(position, nodes, PIECEWISE_UP),
                dw_down * np.interp(position, nodes, PIECEWISE_DOWN),
            )
        device = ExpStepDevice()
        scaled = 2 * self.divide(weight, w_max - w_min) * device.a + device.b
        factor_up = 1 - device.A_up * np.exp(device.gamma_up * scaled)
        factor_down = 1 - device.A_down * np.exp(-device.gamma_down * scaled)
        return dw_up * np.maximum(factor_up, 0), dw_down * np.maximum(factor_down, 0)

    def apply_pulse(self, up_pulse: np.ndarray, down_pulse: np.ndarray) -> None:
        """Apply one pulse, where the size of the step depends on the current weight."""
        par = self.params
        reference = par.get("reference_0", np.zeros_like(self.w_fast))
        weight = self.w_fast + reference
        if self.setup.synapse == "pow-ref":  # undefined beyond the bounds
            weight = np.clip(weight, par["min_bound_0"], par["max_bound_0"])
        xi_noise = self.setup.noise * self.rng.standard_normal(weight.shape)
        step_up, step_down = self.get_steps(weight)
        if self.setup.mult_noise:
            step_up, step_down = step_up * (1 + xi_noise), step_down * (1 + xi_noise)
        else:
            step_up += par["dwmin_up_0"] * xi_noise
            step_down -= par["dwmin_down_0"] * xi_noise
        new = weight + np.where(up_pulse, step_up, 0) + np.where(down_pulse, step_down, 0)
        new = np.clip(new, par["min_bound_0"], par["max_bound_0"])
        pulse = up_pulse | down_pulse
        if self.setup.synapse in ("exp", "exp-complex", "pow", "pow-ref"):
            pulse &= par["max_bound_0"] > par["min_bound_0"]  # otherwise never changed
        self.w_fast = np.where(pulse, new - reference, self.w_fast)

    def read(self, value: np.ndarray, chopper: float) -> np.ndarray:
        """Read-out of a column of A. Only the CUDA version applies the chopper to the input."""
        sign = chopper if self.setup.use_cuda else 1.0
        if not self.setup.transfer_io:
            return value
        pars = defaultdict(float, self.setup.transfer_io)

        def convert(value: np.ndarray, name: str) -> np.ndarray:
            bound = pars[name + "_bound"] or np.inf
            if pars[name + "_res"] > 0:
                step = pars[name + "_res"] * 2 * bound  # given relative to the range
                value = np.round(value / step) * step
            return np.clip(value, -bound, bound)

        def scale_negative(value: np.ndarray, name: str) -> np.ndarray:
            return np.where(value < 0, (1 - pars[name + "_asymmetry"]) * value, value)

        x_input = scale_negative(convert(np.array(sign), "inp"), "inp")
        output = convert(scale_negative(value * x_input, "out"), "out")
        return sign * output * (pars["out_scale"] or 1.0)

    def transfer(self) -> None:
        """Read one column of A, and switch its chopper."""
        in_size = self.w_fast.shape[1]
        column, i_round = self.n_transfers % in_size, self.n_transfers // in_size
        value = self.read(self.w_fast[:, column], self.chopper[column])
        if self.setup.algorithm == "agad":  # running average without the chopper sign
            rate = min(TAIL_WEIGHTENING / CHOP_EVERY, 1.0)
            if self.chopper[column] != self.last_chopper[column]:
                self.past_mean[:, column] = self.readout[:, column]
                self.last_chopper[column] = self.chopper[column]
            self.readout[:, column] += rate * (value - self.readout[:, column])
        else:
            self.readout[:, column] += self.chopper[column] * value
        # the CPU version switches in the last round of a period, the CUDA version in the first
        switch_round = 0 if self.setup.use_cuda else CHOP_EVERY - 1
        if self.setup.chopper and i_round % CHOP_EVERY == switch_round:
            self.chopper[column] *= -1
        self.n_transfers += 1

    def update(self, x_input: np.ndarray, d_input: np.ndarray) -> None:
        """Update with one mini-batch."""
        for x_vec, d_vec in zip(x_input, d_input):
            sign = -np.outer(np.sign(d_vec), np.sign(x_vec) * self.chopper)
            for _ in range(self.setup.n_pulses):
                x_on = self.rng.random(x_vec.shape) < np.abs(x_vec)
                d_on = self.rng.random(d_vec.shape) < np.abs(d_vec)
                coincidence = np.outer(d_on, x_on)
                self.apply_pulse(coincidence & (sign > 0), coincidence & (sign < 0))
            self.n_vectors += 1
            if self.n_vectors % self.setup.transfer_every == 0:
                self.transfer()


def run_both(  # pylint: disable=too-many-positional-arguments,too-many-locals
    setup: Setup,
    shape: Tuple[int, int],
    m_batch: int,
    n_updates: int,
    magnitude: float = 1.5,  # pulse probability above 1, thus no randomness
    constant_sign: bool = False,
    empty_vectors: float = 0.0,
) -> Tuple[Dict[str, np.ndarray], NumpyModel]:
    """Update tile and numpy model with the same inputs (magnitude times -1, 0, or 1).

    A fraction of the vectors can be empty, for which the pulse train management uses 1 pulse.
    """
    if setup.use_cuda and not cuda.is_compiled():
        raise SkipTest("not compiled with CUDA support")

    manual_seed(4321)
    rng = np.random.default_rng(4321)
    out_size, in_size = shape
    device = torch_device("cuda" if setup.use_cuda else "cpu")
    analog_tile = AnalogTileWithoutPeriphery(out_size, in_size, create_rpu_config(setup))
    if setup.use_cuda:
        analog_tile = analog_tile.cuda(device)
    analog_tile.set_learning_rate(1.0)

    def get_params() -> Dict[str, np.ndarray]:
        params = analog_tile.get_hidden_parameters()
        return {key: value.cpu().numpy() for key, value in params.items()}

    model = NumpyModel(setup, get_params())
    for _ in range(n_updates):
        if constant_sign:
            # same sequence of signs for all devices
            x_input = np.ones((m_batch, in_size))
            d_input = np.repeat(rng.choice([-1, 1], (m_batch, 1)), out_size, axis=1)
        else:
            x_input = rng.choice([-1, 0, 1], (m_batch, in_size))
            d_input = rng.choice([-1, 0, 1], (m_batch, out_size))
        if empty_vectors > 0:
            x_input *= rng.random((m_batch, 1)) >= empty_vectors
        x_input = (magnitude * x_input).astype(np.float32)
        d_input = (magnitude * d_input).astype(np.float32)
        analog_tile.tile.update(
            from_numpy(x_input).to(device), from_numpy(d_input).to(device), False
        )
        model.update(x_input, d_input)
    return get_params(), model


def get_readout(setup: Setup, params: Dict[str, np.ndarray]) -> np.ndarray:
    """Get what the algorithm has accumulated from the read-outs of A."""
    if setup.algorithm == "agad":
        return params["running_mean_weight"]
    # the buffer is H += lr / (buffer_granularity * granularity) * chopper * A
    return params["buffered_FP_weight_0"] * 1e6 * DW_MIN * get_relative_granularity(setup.synapse)


def get_relative_granularity(synapse: str) -> float:
    """Average step size of a device at zero weight, relative to ``dw_min``."""
    if synapse in ("pow", "pow-ref"):
        return 0.5**2.0
    if synapse in ("exp", "exp-complex"):
        device = ExpStepDevice()
        factor_up = 1 - device.A_up * np.exp(device.gamma_up * device.b)
        factor_down = 1 - device.A_down * np.exp(-device.gamma_down * device.b)
        return (factor_up + factor_down) / 2
    return 1.0


def case_name(func: Any, _: Any, param: Any) -> str:
    """Readable name of the test cases."""
    return func.__name__ + "_" + "_".join(str(arg) for arg in param.args)


def get_n_independent(values: np.ndarray, use_cuda: bool) -> float:
    """Number of independent normal numbers, that would have the same standard errors."""
    # the CPU version draws from a fixed list of 32768 normal numbers, which has its own error
    return values.size if use_cuda else 1 / (1 / values.size + 1 / 32768)


def assert_normal(test_case: TestCase, values: np.ndarray, use_cuda: bool) -> None:
    """Independent standard normal values: compare the cumulative distribution with theory."""
    values = values.ravel()
    n_independent = get_n_independent(values, use_cuda)
    for threshold, sign in product(np.arange(0, 4.5, 0.5), [-1, 1]):
        # values in the tail. The square root of their (Poisson) count has a standard deviation
        # of 1 / 2, also if only a few values are expected
        count = np.mean(sign * values > threshold) * n_independent
        expected = erfc(threshold / sqrt(2)) / 2 * n_independent
        deviation = 2 * abs(sqrt(count + 3 / 8) - sqrt(expected + 3 / 8))
        test_case.assertLess(deviation, 5, sign * threshold)


# exponential and power function are only approximated on the GPU
TOLERANCE = defaultdict(lambda: 2e-5, {"exp": 2e-4, "exp-complex": 2e-4, "pow": 2e-4})
TOLERANCE["pow-ref"] = TOLERANCE["pow"]
SYNAPSES = ["constant", "linear", "exp", "exp-complex", "pow", "pow-ref", "piecewise"]
DEVICES = [("agad", "cpu"), ("cttv2", "cpu"), ("agad", "cuda"), ("cttv2", "cuda")]


class TransferUpdateKernelTest(TestCase):
    """Compare the update of A with the numpy model."""

    def assert_same(
        self, setup: Setup, params: Dict[str, np.ndarray], model: NumpyModel, atol: float = 2e-5
    ) -> None:
        """All devices agree, and so do the values of A at the time of the read-outs."""
        np.testing.assert_allclose(params["hidden_weights_0"], model.w_fast, atol=atol)
        scale = 1.0 if setup.algorithm == "agad" else max(1.0, np.abs(model.readout).max())
        np.testing.assert_allclose(
            get_readout(setup, params) / scale, model.readout / scale, atol=atol
        )
        if setup.algorithm == "agad":  # average of the last period, before the chopper switched
            np.testing.assert_allclose(params["past_mean_weight"], model.past_mean, atol=atol)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(
                DEVICES,
                # m_batch, transfer_every, n_pulses; including BL > 31 and transfers that are
                # not aligned with the mini-batch
                [(1, 1, 5), (1, 5, 5), (7, 5, 1), (32, 5, 5), (33, 7, 5), (70, 10, 31), (9, 5, 40)],
            )
        ],
        name_func=case_name,
    )
    def test_exact(
        self, algorithm: str, device: str, m_batch: int, transfer_every: int, n_pulses: int
    ) -> None:
        """Without any randomness, all devices have to follow the sequence of pulses."""
        setup = Setup(algorithm, device == "cuda", n_pulses, transfer_every)
        shape = (37, 11)  # not a multiple of 32, and several rounds of transfers
        n_updates = int(np.ceil(5 * shape[1] * transfer_every / m_batch))
        params, model = run_both(setup, shape, m_batch, n_updates)
        self.assertGreaterEqual(model.n_transfers, 4 * shape[1])
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(
                DEVICES, [(1, 5, 5), (7, 5, 1), (32, 1, 5), (33, 7, 5), (70, 10, 31), (70, 3, 3)]
            )
        ],
        name_func=case_name,
    )
    def test_exact_management(
        self, algorithm: str, device: str, m_batch: int, transfer_every: int, n_pulses: int
    ) -> None:
        """Same with pulse train management, where the GPU packs several vectors into one number.

        The inputs are large enough to always reach the maximal length of the pulse trains.
        """
        setup = Setup(algorithm, device == "cuda", n_pulses, transfer_every, management=True)
        shape = (37, 11)
        n_updates = int(np.ceil(5 * shape[1] * transfer_every / m_batch))
        params, model = run_both(setup, shape, m_batch, n_updates)
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(
                DEVICES, [(8, 5, 31, 40), (64, 5, 5, 10), (600, 7, 3, 2), (9000, 7, 3, 1)]
            )
        ],
        name_func=case_name,
    )
    def test_exact_management_empty(  # pylint: disable=too-many-positional-arguments
        self,
        algorithm: str,
        device: str,
        m_batch: int,
        transfer_every: int,
        n_pulses: int,
        n_updates: int,
    ) -> None:
        """Pulse trains of different lengths, as empty vectors only get a length of 1.

        The GPU has different code for the lengths of more than 512 and of more than 8192 vectors.
        """
        setup = Setup(algorithm, device == "cuda", n_pulses, transfer_every, management=True)
        params, model = run_both(setup, (37, 11), m_batch, n_updates, empty_vectors=0.3)
        self.assertGreater(model.n_transfers, 11)
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(DEVICES, [(5, False), (5, True), (40, False)])
        ],
        name_func=case_name,
    )
    def test_exact_large(
        self, algorithm: str, device: str, n_pulses: int, management: bool
    ) -> None:
        """Same for a larger matrix, which needs several blocks of threads.

        The GPU packs several vectors into one number with management, and never does so for more
        than 31 pulses. Otherwise, it picks the faster one.
        """
        setup = Setup(algorithm, device == "cuda", n_pulses, management=management)
        params, model = run_both(setup, (150, 290), 64, 3)
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(DEVICES, product(SYNAPSES, [(5, False), (5, True)]))
        ],
        name_func=case_name,
    )
    def test_exact_synapse(
        self, algorithm: str, device: str, synapse: str, numbers: Tuple[int, bool]
    ) -> None:
        """Other device models, which all have their own code for the response to a pulse."""
        n_pulses, management = numbers
        setup = Setup(algorithm, device == "cuda", n_pulses, management=management, synapse=synapse)
        params, model = run_both(setup, (70, 110), 64, 4)
        self.assert_same(setup, params, model, TOLERANCE[synapse])

    @parameterized.expand(
        [
            names + (synapse,)
            for names, synapse in product(DEVICES, SYNAPSES)
            if synapse not in ("constant", "pow-ref")  # have no write noise
        ],
        name_func=case_name,
    )
    def test_write_noise_synapse(self, algorithm: str, device: str, synapse: str) -> None:
        """Write noise does not change the persistent weight of the other device models."""
        setup = Setup(
            algorithm,
            device == "cuda",
            chopper=algorithm == "agad",
            write_noise=2.0,
            synapse=synapse,
        )
        params, model = run_both(setup, (128, 128), 32, 2, constant_sign=True)
        persistent = params["persistent_weights_0"]
        np.testing.assert_allclose(persistent, model.w_fast, atol=TOLERANCE[synapse])
        noise = (params["hidden_weights_0"] - persistent) / (setup.write_noise * DW_MIN)
        assert_normal(self, noise, setup.use_cuda)

    @parameterized.expand(
        [
            names + (synapse,)
            for names, synapse in product(DEVICES, SYNAPSES)
            if synapse not in ("constant", "exp-complex")  # have another kind of noise
        ],
        name_func=case_name,
    )
    def test_pulse_noise_synapse(self, algorithm: str, device: str, synapse: str) -> None:
        """Mean and standard deviation with pulse noise, for the other device models."""
        setup = Setup(
            algorithm,
            device == "cuda",
            chopper=algorithm == "agad",
            noise=0.3,
            dtod=0.0,
            mult_noise=True,
            synapse=synapse,
        )
        params, model = run_both(setup, (128, 128), 32, 2, constant_sign=True)
        result, reference = params["hidden_weights_0"], model.w_fast
        self.assert_same_statistics(result, reference, result.size)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_exact_zero_bound(self, algorithm: str, device: str) -> None:
        """Devices with an upper bound of 0, which can also happen by chance."""
        setup = Setup(algorithm, device == "cuda", w_max=0.0)
        params, model = run_both(setup, (37, 11), 32, 8)
        # the bounds of a device are swapped if its lower bound is above 0, which is rare
        self.assertGreater(np.mean(model.params["max_bound_0"] == 0), 0.9)
        self.assert_same(setup, params, model)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_exact_zero_step(self, algorithm: str, device: str) -> None:
        """Devices without any step in the up direction still have a valid upper bound."""
        setup = Setup(algorithm, device == "cuda", dtod=0.0, up_down=-1.0)
        params, model = run_both(setup, (37, 11), 32, 8)
        self.assertTrue(np.all(model.params["dwmin_up_0"] == 0))
        np.testing.assert_allclose(model.params["max_bound_0"], 1.0)
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(DEVICES, product(SYNAPSES + ["sb-ref"], [False, True]))
        ],
        name_func=case_name,
    )
    def test_exact_stuck(self, algorithm: str, device: str, synapse: str, management: bool) -> None:
        """Stuck devices have no range for the weight, which gives a division by 0."""
        setup = Setup(
            algorithm, device == "cuda", management=management, synapse=synapse, corrupt=0.3
        )
        params, model = run_both(setup, (70, 110), 64, 4)
        stuck = model.params["max_bound_0"] == model.params["min_bound_0"]
        self.assertAlmostEqual(stuck.mean(), setup.corrupt, delta=0.05)
        self.assertTrue(np.all(np.isfinite(params["hidden_weights_0"])))
        self.assert_same(setup, params, model, TOLERANCE[synapse])

    @parameterized.expand(
        [
            names + numbers
            for names, numbers in product(DEVICES, product([-0.3, 0.0, 0.2], [1, 32, 70]))
        ],
        name_func=case_name,
    )
    def test_exact_read(
        self, algorithm: str, device: str, out_asymmetry: float, m_batch: int
    ) -> None:
        """Read-out of A with converters, bounds, and asymmetries, but without noise."""
        transfer_io = READ_IO + (("out_asymmetry", out_asymmetry),)
        setup = Setup(algorithm, device == "cuda", transfer_every=1, transfer_io=transfer_io)
        params, model = run_both(setup, (37, 11), m_batch, int(np.ceil(60 / m_batch)))
        self.assertGreater(np.abs(model.w_fast).max(), 0.4)  # otherwise does not test the bound
        self.assert_same(setup, params, model)

    @parameterized.expand(
        [names + (every,) for names, every in product(DEVICES, [1, 64])], name_func=case_name
    )
    def test_read_noise(self, algorithm: str, device: str, n_reads: int) -> None:
        """Noise of the read-out of A, which is not affected by the asymmetry of the output."""
        # pylint: disable=too-many-locals
        if device == "cuda" and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")
        noise, scale, shape = 0.1, 0.5, (512, 64)
        transfer_io = (("out_noise", noise), ("out_scale", scale), ("out_asymmetry", 0.5))
        # all weights of A are 0, and n_reads columns are read at once
        setup = Setup(
            algorithm,
            device == "cuda",
            transfer_every=1,
            dtod=0.0,
            synapse="constant",
            transfer_io=transfer_io,
        )
        manual_seed(4321)
        analog_tile = AnalogTileWithoutPeriphery(*shape, create_rpu_config(setup))
        if device == "cuda":
            analog_tile = analog_tile.cuda()
        analog_tile.set_learning_rate(1.0)
        for _ in range(shape[1] // n_reads):
            analog_tile.tile.update(
                zeros(n_reads, shape[1], device=device),
                zeros(n_reads, shape[0], device=device),
                False,
            )
        params = analog_tile.get_hidden_parameters()
        params = {key: value.cpu().numpy() for key, value in params.items()}
        self.assertTrue(np.all(params["hidden_weights_0"] == 0))
        rate = TAIL_WEIGHTENING / CHOP_EVERY if algorithm == "agad" else 1.0
        values = get_readout(setup, params) / (rate * noise * scale)
        n_independent = get_n_independent(values, setup.use_cuda)
        self.assertLess(abs(values.mean()), 5 / np.sqrt(n_independent))
        self.assertLess(abs(values.std() - 1), 5 / np.sqrt(2 * n_independent))
        assert_normal(self, values, setup.use_cuda)
        for shift, axis in product([1, 2, 16, 32], [0, 1]):
            correlation = np.mean(values * np.roll(values, shift, axis=axis))
            self.assertLess(abs(correlation), 5 / np.sqrt(values.size))

    @parameterized.expand([("cttv2", "cpu"), ("cttv2", "cuda")], name_func=case_name)
    def test_no_chopper(self, algorithm: str, device: str) -> None:
        """Same without chopper (TTv2), AGAD always needs one."""
        setup = Setup(algorithm, device == "cuda", chopper=False)
        params, model = run_both(setup, (37, 11), 32, 9)
        self.assert_same(setup, params, model)

    def test_model_depends_on_order(self) -> None:
        """Any other order of the vectors gives a different result for the numpy model."""
        setup = Setup("agad", False, chopper=False)
        params, _ = run_both(setup, (8, 8), 1, 0)
        rng = np.random.default_rng(1)
        x_input, d_input = rng.choice([-1, 1], (20, 8)), rng.choice([-1, 1], (20, 8))
        forward, backward = NumpyModel(setup, params), NumpyModel(setup, params)
        forward.update(x_input, d_input)
        backward.update(x_input[::-1], d_input[::-1])
        self.assertGreater(np.median(np.abs(forward.w_fast - backward.w_fast)), 1e-2)

    def assert_same_statistics(
        self, result: np.ndarray, reference: np.ndarray, n_independent: int
    ) -> None:
        """Mean and standard deviation agree within 5 standard errors.

        The mean is removed for each column, as its chopper can give it another sequence of signs.
        """
        std = np.sqrt(np.mean(reference.var(axis=0)))
        error = std * np.sqrt(2 / n_independent)
        self.assertLess(abs(result.mean() - reference.mean()), 5 * error)
        self.assertLess(abs(np.sqrt(np.mean(result.var(axis=0))) - std), 5 * error)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_pulse_noise(self, algorithm: str, device: str) -> None:
        """Identical devices differ only by their pulse noise, which has to be independent."""
        chopper = algorithm == "agad"  # AGAD always needs one
        setup = Setup(algorithm, device == "cuda", chopper=chopper, noise=0.3, dtod=0.0)
        params, model = run_both(setup, (128, 128), 32, 2, constant_sign=True)
        result, reference = params["hidden_weights_0"], model.w_fast
        self.assert_same_statistics(result, reference, result.size)

        # every single column agrees, also the ones with a switched chopper
        column_error = reference.std(axis=0) * np.sqrt(2 / result.shape[0])
        difference = np.abs(result.mean(axis=0) - reference.mean(axis=0))
        self.assertLess((difference / column_error).max(), 5)

        centered = (result - result.mean(axis=0)) / result.std(axis=0)
        for shift, axis in product([1, 2, 16, 32], [0, 1]):
            correlation = np.mean(centered * np.roll(centered, shift, axis=axis))
            self.assertLess(abs(correlation), 5 / np.sqrt(result.size))

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_mult_noise(self, algorithm: str, device: str) -> None:
        """Same checks for noise that is proportional to the step size, which has its own code."""
        setup = Setup(algorithm, device == "cuda", mult_noise=True)
        params, model = run_both(setup, (150, 290), 64, 3)
        self.assert_same(setup, params, model)

        chopper = algorithm == "agad"
        setup = setup._replace(chopper=chopper, noise=0.3, dtod=0.0)
        params, model = run_both(setup, (128, 128), 32, 2, constant_sign=True)
        result, reference = params["hidden_weights_0"], model.w_fast
        self.assert_same_statistics(result, reference, result.size)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_noise_distribution(self, algorithm: str, device: str) -> None:
        """The noise of a single pulse is normal distributed."""
        setup = Setup(algorithm, device == "cuda", 1, noise=0.3, dtod=0.0)
        # large enough to use the same random generators several times on the GPU
        params, model = run_both(setup, (1024, 1024), 1, 1, constant_sign=True)
        start = model.params["hidden_weights_0"]
        reference = model.params["reference_0"]
        step = params["hidden_weights_0"] - start
        going_up = step > 0  # 1 + xi * 0.3 > 0 in nearly all cases, as is the soft-bounds factor
        self.assertIn(round(going_up.mean(), 2), [0, 1])
        bound, dw_min = ("max_bound_0", "dwmin_up_0")
        if going_up.mean() < 0.5:
            bound, dw_min, step = "min_bound_0", "dwmin_down_0", -step
        factor = 1 - (start + reference) / model.params[bound]
        assert_normal(self, (step / model.params[dw_min] - factor) / setup.noise, setup.use_cuda)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_random_pulses(self, algorithm: str, device: str) -> None:
        """Statistics for pulse trains that are only partly filled."""
        chopper = algorithm == "agad"
        setup = Setup(algorithm, device == "cuda", chopper=chopper, noise=0.3, dtod=0.0)
        params, model = run_both(setup, (256, 256), 32, 2, magnitude=0.5, constant_sign=True)
        # devices of one row / column share their pulse trains
        self.assert_same_statistics(params["hidden_weights_0"], model.w_fast, 256)

    @parameterized.expand(DEVICES, name_func=case_name)
    def test_write_noise(self, algorithm: str, device: str) -> None:
        """Write noise only changes the apparent weight, and is independent for all devices."""
        chopper = algorithm == "agad"
        write_noise = 2.0
        setup = Setup(algorithm, device == "cuda", chopper=chopper, write_noise=write_noise)
        params, model = run_both(setup, (128, 128), 32, 2, constant_sign=True)
        persistent = params["persistent_weights_0"]
        np.testing.assert_allclose(persistent, model.w_fast, atol=2e-5)

        noise = (params["hidden_weights_0"] - persistent) / (write_noise * DW_MIN)
        self.assertLess(abs(noise.mean()), 5 / np.sqrt(noise.size))
        self.assertLess(abs(noise.std() - 1), 5 / np.sqrt(2 * noise.size))
        assert_normal(self, noise, setup.use_cuda)
        for shift, axis in product([1, 2, 16, 32], [0, 1]):
            correlation = np.mean(noise * np.roll(noise, shift, axis=axis))
            self.assertLess(abs(correlation), 5 / np.sqrt(noise.size))


class HostValuesTest(TestCase):
    """Updates do not wait for the GPU, also where the host needs a result of the last update."""

    @parameterized.expand(
        product(["agad", "cttv2"], ["cpu", "cuda"], [64, 600]), name_func=case_name
    )
    def test_auto_scale(self, algorithm: str, device: str, m_batch: int) -> None:
        """The number of pulses is scaled with the average maximum of the inputs so far."""
        # pylint: disable=too-many-locals
        use_cuda = device == "cuda"
        if use_cuda and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")

        shape, max_pulses, fast_lr, momentum = (128, 128), 20, 0.1, 0.5
        # no transfer and thus no change of the chopper, which AGAD needs to have on the GPU
        setup = Setup(algorithm, use_cuda, max_pulses, 10**6, dtod=0.0, management=True)
        rpu_config = create_rpu_config(setup._replace(w_max=1e4, synapse="constant"))
        rpu_config.device.unit_cell_devices[0].w_min = -1e4
        rpu_config.device.auto_scale = True
        rpu_config.device.auto_momentum = momentum
        rpu_config.device.fast_lr = fast_lr
        manual_seed(4321)
        analog_tile = AnalogTileWithoutPeriphery(*shape, rpu_config)
        if use_cuda:
            analog_tile = analog_tile.cuda()
        analog_tile.set_learning_rate(1.0)

        def get_fast_weight() -> float:
            return analog_tile.get_hidden_parameters()["hidden_weights_0"].mean().item()

        def get_average(name: str) -> float:
            # the state of a GPU tile also has the (unused) values of the CPU version
            name = ("rpucuda_device." if use_cuda else "rpu_device.") + name
            state = analog_tile.tile.dump_extra()
            (value,) = [value for key, value in state.items() if key.endswith(name)]
            return float(np.ravel(value)[0])

        m_x, last = 0.0, get_fast_weight()
        for i, x_max in enumerate([1.0, 2.0, 2.0, 1.0, 0.5, 1.0, 2.0, 1.0]):
            x_input = np.full((m_batch, shape[1]), x_max, dtype=np.float32)
            d_input = np.full((m_batch, shape[0]), -1.0, dtype=np.float32)
            analog_tile.tile.update(
                from_numpy(x_input).to(device), from_numpy(d_input).to(device), False
            )
            # the CPU version averages for each vector, before it is used
            n_pulses, tau = 0.0, (1 - momentum) / (1 if use_cuda else m_batch)
            for _ in range(1 if use_cuda else m_batch):
                new_m_x = (1 - tau) * m_x + tau * x_max if m_x > 0 else x_max
                n_pulses += fast_lr * max_pulses * x_max / ((m_x or 1.0) if use_cuda else new_m_x)
                m_x = new_m_x
            n_pulses *= m_batch if use_cuda else 1
            # reading the weights might already finish the update, thus not in every step
            if i % 2 == 1:
                np.testing.assert_allclose(get_average("m_x"), m_x, rtol=1e-4)
                np.testing.assert_allclose(get_average("m_d"), 1.0, rtol=1e-5)
            weight = get_fast_weight()
            np.testing.assert_allclose((weight - last) / DW_MIN, n_pulses, rtol=0.05)
            last = weight

    @parameterized.expand(product(["agad", "cttv2"], ["cpu", "cuda"], [1, 8]), name_func=case_name)
    def test_non_blocking(self, algorithm: str, device: str, m_batch: int) -> None:
        """Same result if neither forward, backward, nor update waits for the GPU.

        Also writes to the slow matrix C. All pulse probabilities are 0 or 1, so that there is no
        randomness.
        """
        use_cuda = device == "cuda"
        if use_cuda and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")

        shape = (256, 192) if use_cuda else (32, 16)
        n_updates = 5 * 5 * shape[1] // m_batch  # every column of A is read 5 times
        setup = Setup(algorithm, use_cuda, dtod=0.0, management=True)
        rpu_config = create_rpu_config(setup)
        rpu_config.device.buffer_granularity = 1.0
        rpu_config.device.step = 2.0  # pulse probability above 1
        rpu_config.forward = IOParameters(is_perfect=True)
        rpu_config.backward = IOParameters(is_perfect=True)

        def train(non_blocking: bool) -> List[Tensor]:
            manual_seed(4321)
            rng = np.random.default_rng(4321)
            tile = AnalogTileWithoutPeriphery(*shape, rpu_config)
            if use_cuda:
                tile = tile.cuda()
            tile.set_learning_rate(1.0)
            tile.tile.set_weights(zeros(shape))
            outputs: List[Tensor] = []
            for i in range(n_updates):
                x_input = from_numpy(rng.choice([-1.5, 0, 1.5], (m_batch, shape[1]))).float()
                d_input = from_numpy(rng.choice([-1.5, 0, 1.5], (m_batch, shape[0]))).float()
                x_input, d_input = x_input.to(device), d_input.to(device)
                if i % 20 == 0:
                    outputs += [
                        tile.tile.forward(x_input, False, False, False, False, non_blocking),
                        tile.tile.backward(d_input, False, False, False, non_blocking),
                    ]
                tile.tile.update(x_input, d_input, False, False, False, non_blocking)
            params = tile.get_hidden_parameters()
            weights = tile.tile.get_weights()
            self.assertGreater(weights.abs().max().item(), DW_MIN)
            return outputs + [weights] + [params[key] for key in sorted(params)]

        for value, expected in zip(train(True), train(False)):
            np.testing.assert_allclose(value.cpu().numpy(), expected.cpu().numpy(), atol=1e-6)

    @parameterized.expand(product(["agad", "cttv2"], ["cpu", "cuda"]), name_func=case_name)
    def test_non_blocking_convolution(self, algorithm: str, device: str) -> None:
        """Same for the training steps of a convolution, which has its own functions on the GPU."""
        use_cuda = device == "cuda"
        if use_cuda and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")

        setup = Setup(algorithm, use_cuda, dtod=0.0, management=True)
        rpu_config = create_rpu_config(setup)
        rpu_config.device.buffer_granularity = 1.0
        rpu_config.device.step = 2.0  # pulse probability above 1
        rpu_config.forward = IOParameters(is_perfect=True)
        rpu_config.backward = IOParameters(is_perfect=True)

        def train(non_blocking: bool) -> List[Tensor]:
            rng = np.random.default_rng(4321)
            layer = AnalogConv2d(3, 16, kernel_size=3, bias=False, rpu_config=rpu_config)
            layer.set_weights(zeros(16, 3, 3, 3), None)
            layer = layer.to(device)
            optimizer = AnalogSGD(layer.parameters(), lr=1.0)
            optimizer.regroup_param_groups(layer)
            tile = next(layer.analog_tiles())
            tile.non_blocking = non_blocking
            outputs: List[Tensor] = []
            for _ in range(20):
                optimizer.zero_grad()
                x_input = from_numpy(rng.choice([-1.5, 0, 1.5], (8, 3, 12, 12))).float().to(device)
                x_input.requires_grad_()
                output = layer(x_input)
                d_input = from_numpy(rng.choice([-1.5, 0, 1.5], output.shape)).float().to(device)
                output.backward(d_input)
                optimizer.step()
                outputs += [output.detach(), x_input.grad]
            params = tile.get_hidden_parameters()
            weights = tile.get_weights()[0]
            self.assertGreater(weights.abs().max().item(), DW_MIN)
            return outputs + [weights] + [params[key] for key in sorted(params)]

        for value, expected in zip(train(True), train(False)):
            np.testing.assert_allclose(value.cpu().numpy(), expected.cpu().numpy(), atol=2e-5)

    @parameterized.expand(product(["cpu", "cuda"]), name_func=case_name)
    def test_consecutive_resets(self, device: str) -> None:
        """Each reset uses its own random numbers, although no reset waits for the one before."""
        if device == "cuda" and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")

        shape, std = (4096, 64), 0.1
        rpu_config = SingleRPUConfig(
            device=ConstantStepDevice(reset=0.0, reset_dtod=0.0, reset_std=std)
        )
        tile = AnalogTileWithoutPeriphery(*shape, rpu_config).to(device)
        tile.tile.set_weights(zeros(shape) + 0.5)
        for column in range(shape[1]):
            tile.tile.reset_columns(column, 1, 1.0)
        weights = tile.tile.get_weights().cpu().numpy()
        self.assertLess(np.abs(weights.mean(axis=0)).max(), 5 * std / np.sqrt(shape[0]))
        np.testing.assert_allclose(weights.std(axis=0), std, rtol=5 / np.sqrt(2 * shape[0]))
        correlation = np.corrcoef(weights.T) - np.eye(shape[1])
        self.assertLess(np.abs(correlation).max(), 6 / np.sqrt(shape[0]))


class SparseUpdateKernelTest(TestCase):
    """Update of a single device where most weights do not get any pulse, as in a transfer."""

    @parameterized.expand(
        product(["cpu", "cuda"], [(37, 11), (200, 300)], [1, 7, 32], [5, 40]), name_func=case_name
    )
    def test_exact(self, device: str, shape: Tuple[int, int], m_batch: int, n_pulses: int) -> None:
        """Weights follow the sequence of pulses, and do not change at all without any pulse."""
        self.check_exact("sb-ref", device, shape, m_batch, n_pulses)

    @parameterized.expand(product(SYNAPSES, ["cpu", "cuda"], [1, 32]), name_func=case_name)
    def test_exact_synapse(self, synapse: str, device: str, m_batch: int) -> None:
        """Same for the other device models."""
        self.check_exact(synapse, device, (200, 300), m_batch, 5)

    def check_exact(  # pylint: disable=too-many-positional-arguments
        self, synapse: str, device: str, shape: Tuple[int, int], m_batch: int, n_pulses: int
    ) -> None:
        """Compare with the numpy model."""
        # pylint: disable=too-many-locals
        if device == "cuda" and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")
        setup = Setup("single", device == "cuda", n_pulses, 10**9, chopper=False, synapse=synapse)
        rpu_config = SingleRPUConfig(
            device=create_synapse(setup),
            update=UpdateParameters(
                desired_bl=n_pulses, update_bl_management=False, update_management=False
            ),
        )
        manual_seed(4321)
        rng = np.random.default_rng(4321)
        analog_tile = AnalogTileWithoutPeriphery(*shape, rpu_config)
        if setup.use_cuda:
            analog_tile = analog_tile.cuda()
        analog_tile.set_learning_rate(DW_MIN * n_pulses)  # pulse probability is |x * d|

        if synapse == "pow-ref":  # with the reference, many weights start beyond their bounds
            start = rng.uniform(-1, 1, shape).astype(np.float32)
            analog_tile.tile.set_weights(from_numpy(start))

        def get_weights() -> np.ndarray:
            return analog_tile.tile.get_weights().cpu().numpy().copy()

        params = analog_tile.get_hidden_parameters()
        params = {key + "_0": value.cpu().numpy() for key, value in params.items()}
        params["hidden_weights_0"] = get_weights()
        model = NumpyModel(setup, params)
        no_pulse = np.ones(shape, dtype=bool)
        for _ in range(4):
            x_input = rng.choice([-1, 1], (m_batch, shape[1])) * (rng.random(shape[1]) < 0.1)
            d_input = rng.choice([-1, 0, 1], (m_batch, shape[0]), p=[0.1, 0.8, 0.1])
            x_input, d_input = (1.5 * x_input).astype("float32"), (1.5 * d_input).astype("float32")
            analog_tile.tile.update(
                from_numpy(x_input).to(device), from_numpy(d_input).to(device), False
            )
            model.update(x_input, d_input)
            no_pulse &= np.abs(d_input.T) @ np.abs(x_input) == 0

        weights = get_weights()
        np.testing.assert_allclose(weights, model.w_fast, atol=TOLERANCE[synapse])
        np.testing.assert_array_equal(weights[no_pulse], params["hidden_weights_0"][no_pulse])
        self.assertGreater(no_pulse.mean(), 0.3)
        self.assertLess(no_pulse.mean(), 1)


class PowStepReferenceTest(TestCase):
    """Construction of the device with power function and reference."""

    def test_symmetry_point(self) -> None:
        """The estimated symmetry point is within the bounds, also for large steps."""
        device = PowStepReferenceDevice(
            w_max=1.0,
            w_min=-1.0,
            dw_min=0.5,
            up_down=0.8,
            pow_gamma=0.3,
            subtract_symmetry_point=True,
        )
        analog_tile = AnalogTileWithoutPeriphery(50, 60, SingleRPUConfig(device=device))
        params = analog_tile.get_hidden_parameters()
        params = {key: value.numpy() for key, value in params.items()}
        self.assertTrue(np.all(params["reference"] <= params["max_bound"]))
        self.assertTrue(np.all(params["reference"] >= params["min_bound"]))


class ConstantStepUpdateKernelTest(TestCase):
    """Update of devices with constant step size, which has its own kernels."""

    @parameterized.expand(
        product(["cpu", "cuda"], [False, True], [(37, 211), (256, 256)], [32, 256]),
        name_func=case_name,
    )
    def test_pulse_noise(
        self, device: str, use_management: bool, shape: Tuple[int, int], m_batch: int
    ) -> None:
        """The number of pulses is exact, and the noise is independent for each pulse.

        With pulse train management, the GPU packs the pulses of several vectors into one
        number, so that it has pulses of both directions.
        """
        # pylint: disable=too-many-locals
        if device == "cuda" and not cuda.is_compiled():
            raise SkipTest("not compiled with CUDA support")

        dw_min, noise, n_pulses = 1e-3, 0.3, 5
        rpu_config = SingleRPUConfig(
            device=ConstantStepDevice(
                w_max=20.0,
                w_min=-20.0,
                w_max_dtod=0.0,
                w_min_dtod=0.0,
                dw_min=dw_min,
                dw_min_dtod=0.0,
                dw_min_std=noise,
                up_down_dtod=0.0,
            ),
            update=UpdateParameters(
                desired_bl=31 if use_management else n_pulses,
                update_bl_management=use_management,
                update_management=use_management,
            ),
        )
        manual_seed(4321)
        rng = np.random.default_rng(4321)
        analog_tile = AnalogTileWithoutPeriphery(*shape, rpu_config)
        if device == "cuda":
            analog_tile = analog_tile.cuda()
        analog_tile.set_learning_rate(dw_min * n_pulses)
        analog_tile.tile.set_weights(from_numpy(np.zeros(shape, dtype=np.float32)))

        n_updates, expected = 5, np.zeros(shape)
        for _ in range(n_updates):
            x_input = rng.choice([-1, 1], (m_batch, shape[1])).astype(np.float32)
            d_input = rng.choice([-1, 1], (m_batch, shape[0])).astype(np.float32)
            analog_tile.tile.update(
                from_numpy(x_input).to(device), from_numpy(d_input).to(device), False
            )
            expected -= dw_min * n_pulses * d_input.T @ x_input

        weights = analog_tile.tile.get_weights().cpu().numpy()
        n_total = n_updates * m_batch * n_pulses
        difference = (weights - expected) / (dw_min * noise * np.sqrt(n_total))
        assert_normal(self, difference, device == "cuda")
