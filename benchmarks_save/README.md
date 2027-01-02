# Benchmarks

## `bench_transfer_update.py`

Times forward / backward / update of a single analog tile on the GPU, for AGAD (`agad`),
Chopped-TTv2 (`cttv2`), TTv2 (`ttv2`) and a plain pulsed device (`single`, as reference), and
breaks each phase down into its CUDA kernels. It only needs an aihwkit build with CUDA.

Use a **Release** build, which is the default of the editable install (`make build_inplace_cuda`
defaults to Debug), e.g. from the repo root:

```bash
USE_CUDA=ON pip install -e . --no-build-isolation

PYTHONPATH=src python benchmarks/bench_transfer_update.py \
    --sizes 512 2048 --batch-sizes 32 512 --label baseline --output baseline.json
```

Columns of the phase table:

- `median us`, `min us`: wall-clock time, synchronized before and after, without profiler.
- `GPU us`: time during which the GPU was busy, from the profiler run.
- `idle %`: part of the wall-clock time in which the GPU was waiting for the host.

The AGAD / Chopped-TTv2 update is also split into the stages `fast` (update of A), `scale`
(`auto_scale` statistics), `read` (read-out of A), `digital` (`kernelDynamicTransfer` /
`kernelChoppedTransfer`) and `write` (update of C).

`--device cpu` only checks that the script runs. `--nvtx` marks the phases for `nsys`.

The synapse is by default the soft-bounds model of the AGAD paper (Rasch et al., Nat. Commun. 15,
7133 (2024), Eqs. (4)-(6) and Fig. 3). `--synapse reram-sb` selects the `ReRamSB` presets, which
are also soft-bounds devices, but with other parameters (used for `baseline.json`):

|                        | `paper` (default)      | `reram-sb`              |
| ---------------------- | ---------------------- | ----------------------- |
| `w_min`, `w_max`       | -1, 1                  | -0.75, 1.25             |
| `dw_min`               | 0.1 (`--n-states 20`)  | 0.002 (1000 states)     |
| `dw_min_std`           | 0.3                    | 3.75                    |
| `write_noise_std`      | 0                      | 56                      |
| `desired_bl`           | 5                      | 31                      |
| `transfer_every`       | 5                      | 1                       |
| `in_chop_prob`         | 0.1                    | 0.02 AGAD, 0.01 c-TTv2  |
| `fast_lr`              | 1                      | 0.5                     |
| `auto_granularity`     | 200                    | 1000                    |

Other ways to combine devices are only measured if selected with `--configs`:

| `--configs`         | unit cell                                                             |
| ------------------- | --------------------------------------------------------------------- |
| `ttv1`              | `TransferCompound` (Tiki-Taka without digital buffer)                 |
| `mixed-prec`        | `MixedPrecisionCompound`                                              |
| `vector`            | `VectorUnitCell` with two devices                                     |
| `one-sided`         | `OneSidedUnitCell`                                                    |
| `one-sided-refresh` | `OneSidedUnitCell` with a refresh in each update (`refresh_every=1`)  |

```bash
python benchmarks/bench_transfer_update.py --sizes 512 2048 --batch-sizes 32 512 \
    --configs ttv1 mixed-prec vector one-sided one-sided-refresh \
    --label unit_cells --output unit_cells.json
```

`--desired-bl`, `--transfer-every` and `--in-chop-prob` override single values.

`--dw-min-std 0` and `--write-noise-std 0` switch off the pulse noise / write noise of the
devices, which shows how much of the update is spent on random numbers.

## `bench_lenet5_training.py`

Trains LeNet5 on MNIST as in `examples/04_lenet5_training.py` with AGAD, Chopped-TTv2, TTv2, and
in floating point (`fp`) as reference. It prints the time of a training step and of its forward,
backward and update, the test error, and the slowest CUDA kernels of the update:

```bash
python benchmarks/bench_lenet5_training.py --label new --output lenet5.json
```

To compare with another version of the kernels, compile that version in a second folder, and run
the same script with it:

```bash
git worktree add ../aihwkit_old <commit>
(cd ../aihwkit_old && USE_CUDA=ON python setup.py build_ext --inplace)
PYTHONPATH=../aihwkit_old/src python benchmarks/bench_lenet5_training.py \
    --label old --output lenet5_old.json
```

The host does not wait for the GPU after each forward, backward, and update of a tile. `--blocking`
switches this waiting on (`analog_tile.non_blocking = False` for all tiles), which was the default
before.

The `commit` in the output is the one of the library that was used. `--transfer-every` changes the
number of vectors between two transfers, which is 1 in the example.

`step_profile` in the output has the time of the host for whole steps, without synchronizing the
phases: in the calls to CUDA (`cudaStreamSynchronize` is the time it waits for the GPU), in the
operations of torch, and in the C++ tiles (`tiles`, measured without profiler).

## `bench_mnist_training.py`

Same measurements for a fully connected network on MNIST, as in `examples/03_mnist_training.py` but
with larger matrices (2048 x 784, 2048 x 2048, 10 x 2048 with `--hidden-sizes 2048 2048`, the
default). Each matrix is one tile, that is, it is not split into tiles of 512 x 512, unless with
`--tile-size 512`. Mini-batches have 64 images, and each layer gets one vector per image.

```bash
python benchmarks/bench_mnist_training.py --label new --output mnist.json
python benchmarks/bench_mnist_training.py --label every5 --transfer-every 5 --output mnist_every5.json
```

The first command makes one transfer per vector, as the examples. With `--transfer-every 5`, AGAD
needs several epochs until the first update of these large matrices, so only use it for the times.

## `bench_resnet_training.py`

Same for ResNet-18 with CIFAR10 (21 analog layers, 11.2 million weights). `--network example` is the
smaller network of `examples/18_cifar10_on_resnet.py` (30 analog layers, 0.5 million weights):

```bash
python benchmarks/bench_resnet_training.py --label new --output resnet18.json
```

By default, each layer is one tile, `--tile-size 512` splits the large layers. An epoch has 12800
images (`--images`). With `--synthetic`, the images are generated, so that nothing is downloaded.

To start from trained weights, train the network first without analog tiles. It is then converted to
analog for each learning rule. The second run uses the stored weights again:

```bash
python benchmarks/bench_resnet_training.py --images 50000 --pretrain-epochs 10 --weights resnet18.pth
python benchmarks/bench_resnet_training.py --weights resnet18.pth --output resnet18_trained.json
```

## `bench_weight_programming.py`

The weight programming task of Fig. 4 of the AGAD paper for several sizes of the matrix: a linear
layer learns fixed target weights from random inputs. It prints the remaining weight error and the
time, for `SoftBoundsReferenceDevice` with 50 states and without reference offset:

```bash
python benchmarks/bench_weight_programming.py --sizes 20 128 512 2048 --output fig4.json
```

`--n-states` and `--reference-std` are the axes of Fig. 4. To get the values of the figure, use
`--sizes 20 --batch-size 1 --n-vectors 50000`, which is fast enough with `--device cpu`. The input
and output of the tiles is perfect by default (`--io-noise` uses the one of the presets).

## `bench_synapse_models.py`

Time of the update for all pulsed device models, as a single device and for the matrices of AGAD,
relative to the soft-bounds device of the paper. `pulses us` is the time of the kernel that applies
the pulses (for AGAD, only those of the fast matrix A):

```bash
python benchmarks/bench_synapse_models.py --label before --output synapses.json
```
