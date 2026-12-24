# -*- coding: utf-8 -*-
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""CUDA regressions for transfer points inside a mini-batch (issue #838)."""

from math import ceil
from unittest import skipIf

import torch

from aihwkit.simulator.configs import UnitCellRPUConfig
from aihwkit.simulator.configs.compounds import BufferedTransferCompound, TransferCompound
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.parameters import IOParameters
from aihwkit.simulator.parameters.enums import PulseType
from aihwkit.simulator.tiles import AnalogTile

from .helpers.testcases import AihwkitTestCase, SKIP_CUDA_TESTS


@skipIf(SKIP_CUDA_TESTS or not torch.cuda.is_available(), "requires CUDA")
class TransferChunkTest(AihwkitTestCase):
    """Check fast-device updates independently of the transfer counter."""

    def test_transfer_chunks(self):
        """Cover aligned, crossing, multiple and variable-size launches."""
        full = [100] * 10
        short = [100, 100, 37, 100, 100]
        for device in (TransferCompound, BufferedTransferCompound):
            for pulse in (PulseType.DETERMINISTIC_IMPLICIT, PulseType.STOCHASTIC_COMPRESSED):
                for every, in_batches, sizes in (
                    (0, False, full),
                    (100, False, full),
                    (1000, False, full),
                    (101, False, full),
                    (150, False, full),
                    (51, False, full),
                    (1, True, short),
                    (1.5, True, full),
                ):
                    with self.subTest(device=device.__name__, pulse=pulse, every=every):
                        self._check_batches(device, pulse, every, in_batches, sizes)

    def _check_batches(self, device, pulse, every, in_batches, sizes):
        # BL=1 and lr=dw_min give a single step per input/output coincidence.
        step = 1.0 / 128
        fast = ConstantStepDevice(
            dw_min=step,
            dw_min_std=0.0,
            dw_min_dtod=0.0,
            up_down_dtod=0.0,
            w_min=-10.0,
            w_max=10.0,
            w_min_dtod=0.0,
            w_max_dtod=0.0,
        )
        config = UnitCellRPUConfig(
            device=device(
                unit_cell_devices=[fast, fast],
                transfer_every=every,
                units_in_mbatch=in_batches,
                transfer_forward=IOParameters(is_perfect=True),
            )
        )
        config.update.pulse_type = pulse
        config.update.desired_bl = 1
        config.update.fixed_bl = True
        config.update.update_management = False
        config.update.update_bl_management = False
        config.device.transfer_update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT

        rows, cols = 8, 64
        tile = AnalogTile(rows, cols, config).cuda()
        expected = torch.zeros(rows, cols)
        tile.set_weights(expected.clone())
        tile.set_learning_rate(step)
        seen = transfers = 0
        for size in sizes:
            # Encode each sample by its input column and output signs. Replaying
            # a batch prefix can give the right count but the wrong weights.
            ids = torch.arange(seen, seen + size)
            x = torch.zeros(size, cols)
            x[torch.arange(size), ids % cols] = 1.0
            d = torch.ones(size, rows)
            bits = ((ids[:, None] // cols) >> torch.arange(rows - 1)) & 1
            d[:, 1:] -= 2.0 * bits
            # Saturate the implicit inputs and make every nonzero stochastic
            # threshold strictly greater than the largest possible uniform draw.
            tile.update(2.0 * x.cuda(), 2.0 * d.cuda())
            expected -= step * (d.t() @ x)

            period = ceil(every * size) if in_batches else every
            if period:
                transfers += (seen + size) // period - seen // period
            seen += size
            extra = tile.dump_extra()
            key = "rpucuda.rpucuda_device."
            self.assertEqual(extra[key + "current_update_idx"][0], seen)
            self.assertEqual(extra[key + "current_slice_indices"][0], transfers % cols)
            actual = tile.get_hidden_parameters()["hidden_weights_0"].cpu()
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
