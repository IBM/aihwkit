# Benchmarks

## `bench_transfer_update.py`

Times forward / backward / update of a single analog tile on the GPU, for AGAD (`agad`),
Chopped-TTv2 (`cttv2`), TTv2 (`ttv2`) and a plain pulsed device (`single`, as reference), and
breaks each phase down into its CUDA kernels. It only needs an aihwkit build with CUDA.

Use a **Release** build (`make build_inplace_cuda` defaults to Debug), e.g. from the repo root:

```bash
make build_inplace_cuda flags="-DCMAKE_BUILD_TYPE=Release -DRPU_CUDA_ARCHITECTURES=<arch>"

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

`--dw-min-std 0` and `--write-noise-std 0` switch off the pulse noise / write noise of the
devices, which shows how much of the update is spent on random numbers.
