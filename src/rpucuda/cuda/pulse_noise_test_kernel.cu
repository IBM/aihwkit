/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

// Only used for the tests. It is not part of the library, as it is compiled with and without
// RPU_USE_EXACT_PULSE_NOISE.

#include "pulse_noise_test_kernel.h"
#include "pwu_kernel.h"

namespace RPU {
namespace test_helper {

__global__ void kernelDrawPulseNoise(
    PulseNoiseStatistics *statistics, curandState *random_states, int n_threads, int n_pairs) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid >= n_threads) {
    return;
  }
  PulseRng local_state;
  local_state.load(random_states, tid);

  PulseNoiseStatistics s = {};
  float last = 0.0f;
  for (int i = 0; i < n_pairs; i++) {
    float z[2];
    fastNormalPair(local_state, z[0], z[1], true);
    for (int j = 0; j < 2; j++) {
      const double square = (double)z[j] * (double)z[j];
      s.sum[j] += (double)z[j];
      s.square[j] += square;
      s.fourth[j] += square * square;
      s.max_abs = fmaxf(s.max_abs, fabsf(z[j]));
      for (int k = 0; k < 3; k++) {
        s.n_above[k] += (fabsf(z[j]) > (float)(k + 1)) ? 1 : 0;
      }
    }
    s.product += (double)z[0] * (double)z[1];
    s.product_lag += (double)z[0] * (double)last;
    last = z[0];
    if (i == 0) {
      s.first = z[0];
    }
  }
  statistics[tid] = s;
  local_state.save(random_states, tid);
}

bool isExactPulseNoise() {
#ifdef RPU_USE_EXACT_PULSE_NOISE
  return true;
#else
  return false;
#endif
}

std::vector<PulseNoiseStatistics> drawPulseNoise(CudaContextPtr c, int n_threads, int n_pairs) {
  const int n_threads_per_block = 256;
  const int n_blocks = (n_threads + n_threads_per_block - 1) / n_threads_per_block;
  PulseNoiseStatistics *dev_statistics = nullptr;
  CUDA_CALL(cudaMalloc(&dev_statistics, n_threads * sizeof(PulseNoiseStatistics)));
  kernelDrawPulseNoise<<<n_blocks, n_threads_per_block, 0, c->getStream()>>>(
      dev_statistics, c->getRandomStates(n_threads), n_threads, n_pairs);
  c->synchronize();

  std::vector<PulseNoiseStatistics> statistics(n_threads);
  CUDA_CALL(cudaMemcpy(
      statistics.data(), dev_statistics, n_threads * sizeof(PulseNoiseStatistics),
      cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaFree(dev_statistics));
  return statistics;
}

} // namespace test_helper
} // namespace RPU
