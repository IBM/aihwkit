/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"
#include <vector>

namespace RPU {
namespace test_helper {

// statistics of the normal random numbers of one thread
struct PulseNoiseStatistics {
  double sum[2];      // z0, z1
  double square[2];   // z0^2, z1^2
  double fourth[2];   // z0^4, z1^4
  double product;     // z0 * z1 of the same pair
  double product_lag; // z0 * z0 of the previous pair
  float max_abs;
  float first;    // the first z0
  int n_above[3]; // number of values with an absolute value of more than 1, 2, and 3
};

// whether the kernel is compiled with RPU_USE_EXACT_PULSE_NOISE
bool isExactPulseNoise();

// Draws n_pairs times from fastNormalPair per thread. The states are saved at the end.
std::vector<PulseNoiseStatistics> drawPulseNoise(CudaContextPtr c, int n_threads, int n_pairs);

} // namespace test_helper
} // namespace RPU
