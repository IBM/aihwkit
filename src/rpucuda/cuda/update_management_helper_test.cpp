/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "bit_line_maker.h"
#include "cuda.h"
#include "cuda_util.h"
#include "rng.h"
#include "rpucuda_pulsed.h"
#include "utility_functions.h"
#include "gtest/gtest.h"
#include <chrono>
#include <memory>
#include <random>

#define TOLERANCE 1e-5

namespace {

using namespace RPU;

template <typename T> class UMHTestFixture : public ::testing::Test {
public:
  void SetUp() {

    m_batch = 10;
    size = 1000;
    K = 23; // max 31
    scaleprob = 1;

    x1 = new T[size * m_batch];
    d1 = new T[size * m_batch];

    unsigned int seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(-1., 1.);
    auto urnd = std::bind(udist, generator);

    for (int i = 0; i < size * m_batch; i++) {
      x1[i] = (num_t)urnd();
      d1[i] = (num_t)(5 * urnd());
    }
  };

  void TearDown() {
    delete[] x1;
    delete[] d1;
  };

  int m_batch, size, K;
  T scaleprob;
  T *x1, *d1;
};

typedef ::testing::Types<num_t> num_types;

TYPED_TEST_SUITE(UMHTestFixture, num_types);

TYPED_TEST(UMHTestFixture, TranslateBatchOrder64UBLM) {
  int result =
      RPU::test_helper::debugKernelTranslateTransFormatToBatchOrder64Format<TypeParam, true>(
          this->x1, this->size, this->m_batch, this->scaleprob, this->K);
  ASSERT_EQ(result, 0);
}

TYPED_TEST(UMHTestFixture, TranslateBatchOrder64) {
  int result =
      RPU::test_helper::debugKernelTranslateTransFormatToBatchOrder64Format<TypeParam, false>(
          this->x1, this->size, this->m_batch, this->scaleprob, this->K);
  ASSERT_EQ(result, 0);
}

// Computes K, scale, the cumulative sum of K, and the sums of the maximal values for batches of
// different sizes with the same helper. The large batch uses other kernels than the small ones.
template <typename T> void testComputeScaleAndK(bool update_bl_management) {

  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const int x_size = 30;
  const int d_size = 20;
  const int max_batch = 9000;
  const int BL = 31;
  const T dw_min = 0.001;
  const T lr = 0.01;

  std::default_random_engine generator{1234};
  std::uniform_real_distribution<float> udist(-1., 1.);

  // the magnitude varies, so that K is between 1 and BL, and some of the vectors are empty
  std::vector<T> x(x_size * max_batch);
  std::vector<T> d(d_size * max_batch);
  for (int i_batch = 0; i_batch < max_batch; i_batch++) {
    float x_scale = i_batch % 7 == 3 ? 0.0f : 1.0f;
    float d_scale = i_batch % 11 == 5 ? 0.0f : 5.0f * fabsf(udist(generator));
    for (int i = 0; i < x_size; i++) {
      x[i + i_batch * x_size] = (T)(x_scale * udist(generator));
    }
    for (int i = 0; i < d_size; i++) {
      d[i + i_batch * d_size] = (T)(d_scale * udist(generator));
    }
  }
  CudaArray<T> cu_x(c, x_size * max_batch, x.data());
  CudaArray<T> cu_d(c, d_size * max_batch, d.data());
  c->synchronize();

  UpdateManagementHelper<T> umh(c, x_size, d_size);
  CudaHostValues<T> host_values(c, 2);

  for (int m_batch : {10, 600, 9000, 513, 2, 8192, 8193, 1}) {
    umh.computeKandScaleValues(
        cu_x.getData(), cu_d.getData(), dw_min, lr,
        true, // update_management,
        update_bl_management, m_batch, false, false, BL, 1.0, 1.0);

    // the buffers might be larger than the batch
    std::vector<T> scale_val(max_batch), x_max_vals(max_batch), d_max_vals(max_batch);
    std::vector<int> K_val(max_batch);

    umh.getXMaxValues(x_max_vals.data());
    umh.getDMaxValues(d_max_vals.data());
    umh.getScaleValues(scale_val.data());
    if (update_bl_management) { // not set otherwise
      umh.getKValues(K_val.data());
    }

    double x_sum = 0.0;
    double d_sum = 0.0;
    std::vector<kagg_t> Kc_ref(m_batch + 1, 0);

    for (int i_batch = 0; i_batch < m_batch; i_batch++) {

      T x_val = Find_Absolute_Max<T>(x.data() + x_size * i_batch, x_size);
      T d_val = Find_Absolute_Max<T>(d.data() + d_size * i_batch, d_size);
      x_sum += (double)x_val;
      d_sum += (double)d_val;

      ASSERT_FLOAT_EQ(x_val, x_max_vals[i_batch]);
      ASSERT_FLOAT_EQ(d_val, d_max_vals[i_batch]);

      T k_val = lr * x_val * d_val / dw_min;
      T scale = 1.0;
      int K = 1;
      if (k_val > (T)0.0) {
        if (k_val > (T)BL) {
          d_val *= (T)BL / k_val;
        }
        scale = sqrtf(x_val / d_val);
        K = MIN((int)ceilf(k_val), BL);
      }
      ASSERT_NEAR(scale, scale_val[i_batch], 1e-4 * scale) << "batch " << m_batch;

      if (update_bl_management) {
        if (fabsf(k_val - roundf(k_val)) > 1e-4) { // could be rounded differently otherwise
          ASSERT_EQ(K, K_val[i_batch]) << "batch " << m_batch;
        }
        Kc_ref[i_batch + 1] = Kc_ref[i_batch] + K_val[i_batch];
      }
    }

    if (update_bl_management) {
      umh.computeKc(m_batch);
      CudaArray<kagg_t> tmp(c, m_batch + 1);
      tmp.assignFromDevice(umh.getKcValueData());
      std::vector<kagg_t> Kc = tmp.cpu();
      for (int i_batch = 0; i_batch < m_batch + 1; i_batch++) {
        ASSERT_EQ(Kc_ref[i_batch], Kc[i_batch]) << "batch " << m_batch;
      }
      ASSERT_EQ(Kc_ref[m_batch], umh.getKnValue(true, m_batch, BL));
    }

    T m_x = 0.0;
    T m_d = 0.0;
    umh.getAverageAbsMax(m_x, m_d, m_batch);
    ASSERT_NEAR(m_x, x_sum / m_batch, 1e-4);
    ASSERT_NEAR(m_d, d_sum / m_batch, 1e-4);

    T x_max = 0.0;
    T d_max = 0.0;
    umh.getAbsMax(x_max, d_max, m_batch);
    ASSERT_FLOAT_EQ(x_max, Find_Absolute_Max<T>(x.data(), x_size * m_batch));
    ASSERT_FLOAT_EQ(d_max, Find_Absolute_Max<T>(d.data(), d_size * m_batch));

    // these values are computed again after getAbsMax, which uses the same buffer
    umh.computeKandScaleValues(
        cu_x.getData(), cu_d.getData(), dw_min, lr, true, update_bl_management, m_batch, false,
        false, BL, 1.0, 1.0);

    // same values, but without waiting for the copy
    umh.copySumAbsMaxToHost(host_values, m_batch);
    const T *sums = host_values.wait();
    ASSERT_NEAR(sums[0] / m_batch, m_x, 1e-5);
    ASSERT_NEAR(sums[1] / m_batch, m_d, 1e-5);
  }
}

TYPED_TEST(UMHTestFixture, computeScaleAndK) { testComputeScaleAndK<TypeParam>(true); }

TYPED_TEST(UMHTestFixture, computeScale) { testComputeScaleAndK<TypeParam>(false); }

TYPED_TEST(UMHTestFixture, PrecomputedSprobAllModes) {
  using T = TypeParam;
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const int x_size = 24;
  const int d_size = 18;
  const int max_batch = 8500; // exceeds RPU_UMH_SINGLE_BLOCK_MAX_BATCH (8192)
  const int BL = 25;
  const T dw_min = 0.002;
  const T lr = 0.015;

  std::default_random_engine generator{9876};
  std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

  std::vector<T> x(x_size * max_batch);
  std::vector<T> d(d_size * max_batch);
  for (int b = 0; b < max_batch; b++) {
    float xs = (b % 13 == 0) ? 0.0f : (0.5f + fabsf(udist(generator)));
    float ds = (b % 17 == 0) ? 0.0f : (3.0f * fabsf(udist(generator)));
    for (int i = 0; i < x_size; i++) {
      x[i + b * x_size] = (T)(xs * udist(generator));
    }
    for (int i = 0; i < d_size; i++) {
      d[i + b * d_size] = (T)(ds * udist(generator));
    }
  }

  CudaArray<T> cu_x(c, x);
  CudaArray<T> cu_d(c, d);
  c->synchronize();

  UpdateManagementHelper<T> umh(c, x_size, d_size);

  struct Mode {
    bool um;
    bool ublm;
    T x_sp_in;
    T d_sp_in;
  };
  const std::vector<Mode> modes = {
      {true, true, (T)-1.0, (T)-1.0},
      {true, false, (T)0.35, (T)0.65},
      {true, false, (T)-1.0, (T)-1.0},
      {false, true, (T)-1.0, (T)-1.0},
  };

  for (const auto &mode : modes) {
    for (int m_batch : {37, 8500, 1}) {
      umh.computeKandScaleValues(
          cu_x.getData(), cu_d.getData(), dw_min, lr, mode.um, mode.ublm, m_batch, false, false, BL,
          (T)1.0, (T)1.0, mode.x_sp_in, mode.d_sp_in);
      c->synchronize();

      std::vector<T> scale_val(max_batch), x_sprob(max_batch), d_sprob(max_batch);
      std::vector<int> K_val(max_batch);
      umh.getScaleValues(scale_val.data());
      umh.getXSprobValues(x_sprob.data());
      umh.getDSprobValues(d_sprob.data());
      if (mode.ublm) {
        umh.getKValues(K_val.data());
      }
      c->synchronize();

      const T lr_div_dwmin = lr / dw_min;
      const T default_sp = (T)sqrtf((float)(lr_div_dwmin / (T)BL));
      for (int b = 0; b < m_batch; b++) {
        T scale = scale_val[b];
        int K = mode.ublm ? K_val[b] : BL;
        T x_sp = mode.ublm ? (T)sqrtf((float)(lr_div_dwmin / (T)K))
                           : (mode.x_sp_in >= (T)0.0 ? mode.x_sp_in : default_sp);
        T d_sp = mode.ublm ? (T)sqrtf((float)(lr_div_dwmin / (T)K))
                           : (mode.d_sp_in >= (T)0.0 ? mode.d_sp_in : default_sp);
        T expected_x = mode.um ? (x_sp / scale) : x_sp;
        T expected_d = mode.um ? (d_sp * scale) : d_sp;
        ASSERT_NEAR(expected_x, x_sprob[b], 1e-4 * MAX((float)expected_x, 1.0f))
            << "um=" << mode.um << " ublm=" << mode.ublm << " m_batch=" << m_batch << " b=" << b;
        ASSERT_NEAR(expected_d, d_sprob[b], 1e-4 * MAX((float)expected_d, 1.0f))
            << "um=" << mode.um << " ublm=" << mode.ublm << " m_batch=" << m_batch << " b=" << b;
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
