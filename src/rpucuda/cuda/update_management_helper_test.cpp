/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "bit_line_maker.h"
#include "cuda.h"
#include "cuda_util.h"
#include "io_iterator.h"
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

// The maxima of x and d are computed in one kernel, except for transposed inputs. Checks sizes
// around the number of threads that are used for each vector, all layouts, and one-hot vectors.
TYPED_TEST(UMHTestFixture, AbsMaxOfXAndD) {
  using T = TypeParam;
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const int BL = 31;
  const T dw_min = 0.001;
  const T lr = 0.01;
  const int max_batch = 300;

  std::default_random_engine generator{4321};
  std::uniform_real_distribution<float> udist(-1., 1.);

  const std::vector<std::pair<int, int>> sizes = {{1, 1},    {33, 32},   {7, 700},  {513, 2},
                                                  {64, 129}, {257, 256}, {1100, 30}};
  for (const auto &size : sizes) {
    const int x_size = size.first;
    const int d_size = size.second;
    UpdateManagementHelper<T> umh(c, x_size, d_size);
    CudaArray<uint32_t> zero_value(c, 1);

    for (int m_batch : {3, 300, 1, 64}) {

      std::vector<T> x(x_size * m_batch), x_trans(x_size * m_batch), x_ref(m_batch, (T)0.0);
      std::vector<T> d(d_size * m_batch), d_trans(d_size * m_batch), d_ref(m_batch, (T)0.0);
      for (int b = 0; b < m_batch; b++) {
        const float scale = b % 5 == 4 ? 0.0f : fabsf(udist(generator)); // some are all zero
        for (int i = 0; i < x_size; i++) {
          const T v = (T)(scale * udist(generator));
          x[i + b * x_size] = v;
          x_trans[b + i * m_batch] = v;
          x_ref[b] = MAX(x_ref[b], (T)fabsf(v));
        }
        for (int i = 0; i < d_size; i++) {
          const T v = (T)(5.0f * udist(generator));
          d[i + b * d_size] = v;
          d_trans[b + i * m_batch] = v;
          d_ref[b] = MAX(d_ref[b], (T)fabsf(v));
        }
      }
      CudaArray<T> cu_x(c, x), cu_x_trans(c, x_trans), cu_d(c, d), cu_d_trans(c, d_trans);
      c->synchronize();

      auto check = [&](const bool x_eye, const bool d_eye, const std::string &name) {
        std::vector<T> x_max(max_batch), d_max(max_batch);
        umh.getXMaxValues(x_max.data());
        umh.getDMaxValues(d_max.data());
        for (int b = 0; b < m_batch; b++) {
          ASSERT_FLOAT_EQ(x_max[b], x_eye ? (T)1.0 : x_ref[b])
              << name << " x " << x_size << " d " << d_size << " batch " << m_batch << " " << b;
          ASSERT_FLOAT_EQ(d_max[b], d_eye ? (T)1.0 : d_ref[b])
              << name << " x " << x_size << " d " << d_size << " batch " << m_batch << " " << b;
        }
        uint32_t value = 1;
        zero_value.copyTo(&value);
        ASSERT_EQ(value, (uint32_t)0) << name;
      };

      const T *x_data = cu_x.getDataConst();
      const T *d_data = cu_d.getDataConst();
      for (const bool x_is_trans : {false, true}) {
        for (const bool d_is_trans : {false, true}) {
          zero_value.setConst(7);
          umh.computeKandScaleValues(
              x_is_trans ? cu_x_trans.getDataConst() : x_data,
              d_is_trans ? cu_d_trans.getDataConst() : d_data, dw_min, lr, true, true, m_batch,
              x_is_trans, d_is_trans, BL, (T)1.0, (T)1.0, (T)-1.0, (T)-1.0, zero_value.getData());
          check(false, false, x_is_trans ? "x trans" : "x");
        }
      }

      zero_value.setConst(7);
      umh.computeKandScaleValues(
          EyeInputIterator<T>(x_size, 0), d_data, dw_min, lr, true, true, m_batch, false, false, BL,
          (T)1.0, (T)1.0, (T)-1.0, (T)-1.0, zero_value.getData());
      check(true, false, "x one-hot");

      zero_value.setConst(7);
      umh.computeKandScaleValues(
          x_data, EyeInputIterator<T>(d_size, 0), dw_min, lr, true, true, m_batch, false, false, BL,
          (T)1.0, (T)1.0, (T)-1.0, (T)-1.0, zero_value.getData());
      check(false, true, "d one-hot");
    }
  }
}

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

// Verify Stage 2 (fused single-block WO signals, including K == 0 edge case),
// Stage 3 (fused kernelUMOneHotScaleAndK), and Stage 4 (fused kernelUMGetAbsMaxTrans).
TYPED_TEST(UMHTestFixture, FusedWOSignalsAndOneHotAndTransAbsMax) {
  using T = TypeParam;
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const int x_size = 33;
  const int d_size = 27;
  const int BL = 19;
  const T dw_min = 0.002;
  const T lr = 0.02;

  std::default_random_engine generator{2026};
  std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

  // 1. Fused single-block WO signals (including K_values[0] == 0 edge case).
  {
    UpdateManagementHelper<T> umh(c, x_size, d_size);
    for (int m_batch : {1, 37, 300}) {
      for (int wo_every : {1, 3, 17}) {
        for (int wo_batch_start : {0, 2, 16}) {
          std::vector<T> x(x_size * m_batch), d(d_size * m_batch);
          for (int b = 0; b < m_batch; b++) {
            // Make b == 0 and every 5th batch all-zero so K == 0 / Kc_next == 0 is exercised
            const float s = (b == 0 || b % 5 == 0) ? 0.0f : (0.5f + fabsf(udist(generator)));
            for (int i = 0; i < x_size; i++) {
              x[b * x_size + i] = (T)(s * udist(generator));
            }
            for (int i = 0; i < d_size; i++) {
              d[b * d_size + i] = (T)(2.0f * s * udist(generator));
            }
          }
          CudaArray<T> cu_x(c, x), cu_d(c, d);
          c->synchronize();

          umh.computeKandScaleValues(
              cu_x.getDataConst(), cu_d.getDataConst(), dw_min, lr, true, true, m_batch, false,
              false, BL, (T)1.0, (T)1.0, (T)-1.0, (T)-1.0, nullptr, wo_batch_start, wo_every, true);
          c->synchronize();

          const int signals_size = umh.getBo64Batch(m_batch, BL);
          const uint32_t *dev_wo =
              umh.getPrecomputedWOSignalsData(m_batch, wo_batch_start, wo_every, signals_size);
          ASSERT_NE(dev_wo, nullptr);

          CudaArray<uint32_t> tmp_wo(c, signals_size);
          tmp_wo.assignFromDevice(dev_wo);
          std::vector<uint32_t> got_wo = tmp_wo.cpu();

          CudaArray<kagg_t> tmp_kc(c, m_batch + 1);
          tmp_kc.assignFromDevice(umh.getKcValueData());
          std::vector<kagg_t> kc = tmp_kc.cpu();

          std::vector<uint32_t> ref_wo(signals_size, 0u);
          for (int b = 0; b < m_batch; b++) {
            const kagg_t kc_next = kc[b + 1];
            if (kc_next > 0 && ((b + wo_batch_start + 1) % wo_every) == 0) {
              const kagg_t kc_end = kc_next - 1;
              ref_wo[kc_end >> 5] |= (uint32_t)1u << (kc_end & 0x1f);
            }
          }
          ASSERT_EQ(got_wo, ref_wo)
              << "m_batch=" << m_batch << " every=" << wo_every << " start=" << wo_batch_start;
        }
      }
    }
  }

  // 2. Fused one-hot Scale+K kernel (need_kc_and_sum = false) vs non-fused (need_kc_and_sum = true)
  {
    UpdateManagementHelper<T> umh_fast(c, x_size, d_size);
    UpdateManagementHelper<T> umh_ref(c, x_size, d_size);
    for (int m_batch : {1, 37, 300}) {
      std::vector<T> x(x_size * m_batch), d(d_size * m_batch);
      for (int b = 0; b < m_batch; b++) {
        const float s = (b % 7 == 0) ? 0.0f : (0.5f + fabsf(udist(generator)));
        for (int i = 0; i < x_size; i++) {
          x[b * x_size + i] = (T)(s * udist(generator));
        }
        for (int i = 0; i < d_size; i++) {
          d[b * d_size + i] = (T)(3.0f * s * udist(generator));
        }
      }
      CudaArray<T> cu_x(c, x), cu_d(c, d);
      c->synchronize();

      for (bool x_is_eye : {true, false}) {
        if (x_is_eye) {
          EyeInputIterator<T> eye(x_size, 0);
          umh_fast.computeKandScaleValues(
              eye, cu_d.getDataConst(), dw_min, lr, true, true, m_batch, false, false, BL, (T)1.0,
              (T)1.0, (T)-1.0, (T)-1.0, nullptr, 0, 0, false);
          umh_ref.computeKandScaleValues(
              eye, cu_d.getDataConst(), dw_min, lr, true, true, m_batch, false, false, BL, (T)1.0,
              (T)1.0, (T)-1.0, (T)-1.0, nullptr, 0, 0, true);
        } else {
          EyeInputIterator<T> eye(d_size, 0);
          umh_fast.computeKandScaleValues(
              cu_x.getDataConst(), eye, dw_min, lr, true, true, m_batch, false, false, BL, (T)1.0,
              (T)1.0, (T)-1.0, (T)-1.0, nullptr, 0, 0, false);
          umh_ref.computeKandScaleValues(
              cu_x.getDataConst(), eye, dw_min, lr, true, true, m_batch, false, false, BL, (T)1.0,
              (T)1.0, (T)-1.0, (T)-1.0, nullptr, 0, 0, true);
        }
        c->synchronize();

        std::vector<T> xs_f(m_batch), ds_f(m_batch), xs_r(m_batch), ds_r(m_batch);
        std::vector<int> k_f(m_batch), k_r(m_batch);
        umh_fast.getXSprobValues(xs_f.data());
        umh_fast.getDSprobValues(ds_f.data());
        umh_fast.getKValues(k_f.data());
        umh_ref.getXSprobValues(xs_r.data());
        umh_ref.getDSprobValues(ds_r.data());
        umh_ref.getKValues(k_r.data());
        c->synchronize();

        for (int b = 0; b < m_batch; b++) {
          ASSERT_EQ(k_f[b], k_r[b]) << "x_is_eye=" << x_is_eye << " m_batch=" << m_batch << " b=" << b;
          ASSERT_NEAR(xs_f[b], xs_r[b], 1e-5 * MAX((float)xs_r[b], 1.0f));
          ASSERT_NEAR(ds_f[b], ds_r[b], 1e-5 * MAX((float)ds_r[b], 1.0f));
        }
      }
    }
  }

  // 3. Fused transposed AbsMax (x_trans && d_trans && m_batch >= 256) vs non-transposed
  {
    UpdateManagementHelper<T> umh_trans(c, x_size, d_size);
    UpdateManagementHelper<T> umh_ref(c, x_size, d_size);
    for (int m_batch : {256, 313, 1024}) {
      std::vector<T> x(x_size * m_batch), x_t(x_size * m_batch);
      std::vector<T> d(d_size * m_batch), d_t(d_size * m_batch);
      for (int b = 0; b < m_batch; b++) {
        const float s = (b % 11 == 0) ? 0.0f : (0.3f + fabsf(udist(generator)));
        for (int i = 0; i < x_size; i++) {
          const T v = (T)(s * udist(generator));
          x[b * x_size + i] = v;
          x_t[i * m_batch + b] = v;
        }
        for (int i = 0; i < d_size; i++) {
          const T v = (T)(2.5f * s * udist(generator));
          d[b * d_size + i] = v;
          d_t[i * m_batch + b] = v;
        }
      }
      CudaArray<T> cu_x(c, x), cu_xt(c, x_t), cu_d(c, d), cu_dt(c, d_t);
      c->synchronize();

      umh_trans.computeKandScaleValues(
          cu_xt.getDataConst(), cu_dt.getDataConst(), dw_min, lr, true, true, m_batch, true, true,
          BL, (T)1.0, (T)1.0);
      umh_ref.computeKandScaleValues(
          cu_x.getDataConst(), cu_d.getDataConst(), dw_min, lr, true, true, m_batch, false, false,
          BL, (T)1.0, (T)1.0);
      c->synchronize();

      std::vector<T> xm_t(m_batch), dm_t(m_batch), xm_r(m_batch), dm_r(m_batch);
      umh_trans.getXMaxValues(xm_t.data());
      umh_trans.getDMaxValues(dm_t.data());
      umh_ref.getXMaxValues(xm_r.data());
      umh_ref.getDMaxValues(dm_r.data());
      c->synchronize();

      for (int b = 0; b < m_batch; b++) {
        ASSERT_FLOAT_EQ(xm_t[b], xm_r[b]) << "m_batch=" << m_batch << " b=" << b;
        ASSERT_FLOAT_EQ(dm_t[b], dm_r[b]) << "m_batch=" << m_batch << " b=" << b;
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
