/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

// Tests the normal random numbers for the noise of the pulses. It is built twice, where
// pulse_noise_exact_test uses RPU_USE_EXACT_PULSE_NOISE.

#include "cuda_util.h"
#include "pulse_noise_test_kernel.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>

namespace {

using namespace RPU;

// number of standard errors that are accepted
constexpr double N_SE = 6.0;

TEST(PulseNoiseTest, NormalDistribution) {
  CudaContext context_container{-1, false};
  const int n_threads = 65536;
  const int n_pairs = 256;
  const auto statistics = test_helper::drawPulseNoise(&context_container, n_threads, n_pairs);

  const double n = (double)n_threads * (double)n_pairs; // for each of z0 and z1
  double product = 0.0, product_lag = 0.0, product_threads = 0.0;
  double n_above[3] = {0.0, 0.0, 0.0};
  float max_abs = 0.0f;
  for (int j = 0; j < 2; j++) {
    double mean = 0.0, square = 0.0, fourth = 0.0;
    for (const auto &s : statistics) {
      mean += s.sum[j] / n;
      square += s.square[j] / n;
      fourth += s.fourth[j] / n;
    }
    // the variances of z, z^2, and z^4 are 1, 2, and 96
    EXPECT_NEAR(mean, 0.0, N_SE / std::sqrt(n)) << "z" << j;
    EXPECT_NEAR(square, 1.0, N_SE * std::sqrt(2.0 / n)) << "z" << j;
    EXPECT_NEAR(fourth, 3.0, N_SE * std::sqrt(96.0 / n)) << "z" << j;
  }
  for (int i = 0; i < n_threads; i++) {
    const auto &s = statistics[i];
    product += s.product / n;
    product_lag += s.product_lag / n;
    product_threads += (double)s.first * (double)statistics[(i + 1) % n_threads].first / n_threads;
    max_abs = std::max(max_abs, s.max_abs);
    for (int k = 0; k < 3; k++) {
      n_above[k] += s.n_above[k] / (2.0 * n);
    }
  }
  EXPECT_NEAR(product, 0.0, N_SE / std::sqrt(n));
  EXPECT_NEAR(product_lag, 0.0, N_SE / std::sqrt(n));
  EXPECT_NEAR(product_threads, 0.0, N_SE / std::sqrt((double)n_threads));
  for (int k = 0; k < 3; k++) {
    const double expected = std::erfc((k + 1) / std::sqrt(2.0));
    const double se = std::sqrt(expected * (1.0 - expected) / (2.0 * n));
    EXPECT_NEAR(n_above[k], expected, N_SE * se) << "above " << k + 1;
  }

  // The fast numbers use 16 bits for the radius, so that they are never larger than
  // sqrt(-2 * log(0.5 / 65536)) = 4.855. About 40 of the exact ones are expected to be larger.
  if (test_helper::isExactPulseNoise()) {
    EXPECT_GT(max_abs, 4.86f);
  } else {
    EXPECT_LT(max_abs, 4.86f);
    EXPECT_GT(max_abs, 4.7f);
  }
}

TEST(PulseNoiseTest, StateIsSaved) {
  CudaContext context_container{-1, false};
  const int n_threads = 65536;
  const auto first = test_helper::drawPulseNoise(&context_container, n_threads, 1);
  const auto second = test_helper::drawPulseNoise(&context_container, n_threads, 1);
  double product = 0.0;
  int n_same = 0;
  for (int i = 0; i < n_threads; i++) {
    product += (double)first[i].first * (double)second[i].first / n_threads;
    n_same += (first[i].first == second[i].first) ? 1 : 0;
  }
  EXPECT_NEAR(product, 0.0, N_SE / std::sqrt((double)n_threads));
  EXPECT_LT(n_same, 20); // almost never by chance
}

TEST(PulseNoiseTest, CompiledAsExpected) {
#ifdef RPU_USE_EXACT_PULSE_NOISE
  EXPECT_TRUE(test_helper::isExactPulseNoise());
#else
  EXPECT_FALSE(test_helper::isExactPulseNoise());
#endif
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
