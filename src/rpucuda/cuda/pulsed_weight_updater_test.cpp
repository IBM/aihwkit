/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "bit_line_maker.h"
#include "chopped_weight_output.h"
#include "cuda.h"
#include "cuda_util.h"
#include "pulsed_weight_updater.h"
#include "rng.h"
#include "rpu_constantstep_device.h"
#include "rpu_expstep_device.h"
#include "rpu_linearstep_device.h"
#include "rpu_powstep_device.h"
#include "rpu_softbounds_reference_device.h"
#include "rpucuda_constantstep_device.h"
#include "rpucuda_pulsed.h"
#include "test_helper.h"
#include "utility_functions.h"
#include "gtest/gtest.h"
#include <chrono>
#include <memory>
#include <random>

#define TOLERANCE 1e-4

namespace {

using namespace RPU;

#define NO_REFERENCE_CHECK                                                                         \
  if ((m_batch != m_batch_test) || (dw_min_std > (num_t)0.0)) {                                    \
    std::cout << BOLD_ON                                                                           \
              << "\n**WARNING: No reference check possible [adjust noise and batch settings]!\n\n" \
              << BOLD_OFF;                                                                         \
    return;                                                                                        \
  }

void transposeCounts(uint32_t *c_trans, uint32_t *c, int size, int m_batch, int nK32) {

  // reorder counts
  for (int i = 0; i < m_batch; i++) {
    for (int j = 0; j < size; j++) {
      int l = i + j * m_batch;
      int s = l % size;
      int b = l / size;
      for (int k = 0; k < nK32; k++) {
        c_trans[s + b * nK32 * size + k * size] = c[j + i * nK32 * size + k * size];
      }
    }
  }
}

int getCombinedCounts(
    uint32_t *x_counts, int x_size, uint32_t *d_counts, int d_size, int K, int x_i, int d_i) {

  int nK32 = K / 32 + 1;
  int icounts = 0;
  for (int k = 0; k < nK32; k++) {
    uint32_t c = x_counts[k * x_size + x_i] & d_counts[k * d_size + d_i];
    icounts += test_helper::getCounts(&c, 0, 31, 1, false);
  }
  int negx = x_counts[x_i] & 1;
  int negd = d_counts[d_i] & 1;

  if ((negx & negd) == 1) {
    icounts--;
  }
  icounts = ((negx ^ negd) == 1) ? -icounts : icounts;

  return icounts;
}

class UpdateKernelWTestFixture : public ::testing::TestWithParam<int> {
public:
  void SetUp() {

    if (1) {
      // large W small batch
      K = 8;
      d_size = 12;
      x_size = 32;
      m_batch = 30;
    } else {
      // small W large batch
      K = 1;
      d_size = 26;
      x_size = 16;
      m_batch = 500;
    }
    m_batch_test =
        MIN(m_batch, 50); // to speed up for testing: will result in failure if batch is too large

    nK32 = K / 32 + 1;
    x_counts = new uint32_t[x_size * nK32 * m_batch];
    d_counts = new uint32_t[d_size * nK32 * m_batch];
    x_counts_trans = new uint32_t[x_size * nK32 * m_batch];
    d_counts_trans = new uint32_t[d_size * nK32 * m_batch];

    weights = new num_t[d_size * x_size];
    ref_w = new num_t[d_size * x_size];
    ref_w_batch = new num_t[d_size * x_size];

    unsigned int seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_int_distribution<unsigned int> idist(0, ((uint32_t)1) << 31);
    auto irnd = std::bind(idist, generator);

    uint32_t lastmask = ~((uint32_t)0xffffffff << ((K + 1) & 0x1f));

    int d_offset = d_size * nK32;
    for (int i = 0; i < d_size * m_batch * nK32; i++) {
      d_counts[i] = irnd();
      if (lastmask > 0) {
        int i_nk32 = (i % d_offset) / d_size;
        if (i_nk32 == nK32 - 1)
          d_counts[i] &= lastmask;
      }
    }
    int x_offset = x_size * nK32;
    for (int j = 0; j < x_size * m_batch * nK32; j++) {
      x_counts[j] = irnd();
      if (lastmask > 0) {
        int i_nk32 = (j % x_offset) / x_size;
        if (i_nk32 == nK32 - 1)
          x_counts[j] &= lastmask;
      }
    }

    transposeCounts(x_counts_trans, x_counts, x_size, m_batch, nK32);
    transposeCounts(d_counts_trans, d_counts, d_size, m_batch, nK32);

    for (int i = 0; i < d_size * x_size; i++) {
      weights[i] = 0.0;
      ref_w_batch[i] = 0.0;
      ref_w[i] = 0.0;
    }

    dw_min = 0.01; // about 1/K
    bound = 0.1 * m_batch;
    dw_min_std = 0.0000; // no noise
    timing = 0.0;

    // calculate reference
    for (int i_batch = 0; i_batch < m_batch_test; i_batch++) {
      for (int i = 0; i < d_size; i++) {
        for (int j = 0; j < x_size; j++) {
          int k = i + d_size * j; // col major
          int n = getCombinedCounts(
              x_counts + i_batch * x_size * nK32, x_size, d_counts + i_batch * d_size * nK32,
              d_size, K, j, i);

          ref_w_batch[k] -= dw_min * (num_t)n;
          if (n < 0)
            ref_w_batch[k] = (ref_w_batch[k] > bound) ? bound : ref_w_batch[k];
          else
            ref_w_batch[k] = (ref_w_batch[k] < -bound) ? -bound : ref_w_batch[k];

          if (i_batch == 0) {
            ref_w[k] = ref_w_batch[k];
          }
        }
      }
    }
  };

  void DebugUpdateKernels(
      int x_size,
      int d_size,
      int K,
      int m_batch,
      bool trans,
      num_t dw_min,
      int use_bo64,
      PulsedUpdateMetaParameter<num_t> &up,
      ChoppedWeightOutputParameter<num_t> &cwo_par,
      num_t sparsity = 3.0,
      bool flexible_in_size = false,
      bool verbose = false) {
    auto c_container = CudaContext(-1, false);
    CudaContextPtr c = &c_container;
    CUDA_TIMING_INIT;

    int Kplus1 = K + 1;
    int nK32 = (Kplus1 + 31) / 32;
    if (use_bo64 > 0 && !trans) {
      std::cout << "Batch order 64 only implemented for nK32==1 .\n";
      return;
    }

    ConstantStepRPUDeviceMetaParameter<num_t> dp;
    dp.dw_min = dw_min;
    dp.up_down_dtod = 0.0;
    dp.up_down = 0.0;
    dp.dw_min_std = 0.0;
    dp.dw_min_dtod = 0.0;
    dp.w_max = 1e12;
    dp.w_min = -1e12;
    dp.w_max_dtod = 0.0; // turn off otherwise issue with large bound (overflow possible)
    dp.w_min_dtod = 0.0;
    dp.enforce_consistency = true;

    RealWorldRNG<num_t> rng{0};
    auto rpu_device = dp.createDeviceUnique(x_size, d_size, &rng);
    auto rpucuda_device_abstract = AbstractRPUDeviceCuda<num_t>::createFromUnique(c, *rpu_device);
    auto *rpucuda_device = static_cast<PulsedRPUDeviceCuda<num_t> *>(&*rpucuda_device_abstract);
    BitLineMaker<num_t> blm(c, x_size, d_size);
    ChoppedWeightOutput<num_t> cwo(c, x_size, d_size);
    cwo.setFlexibleInSize(flexible_in_size);
    cwo.setPar(cwo_par);

    int n_x = ((x_size * m_batch) + 31) / 32 * 32;
    int n_d = ((d_size * m_batch) + 31) / 32 * 32;

    CudaArray<float> dev_x_in_float(c, n_x);
    CudaArray<float> dev_d_in_float(c, n_d);

    CudaArray<num_t> dev_x_in(c, n_x);
    CudaArray<num_t> dev_d_in(c, n_d);

    c->randNormal(dev_x_in_float.getData(), n_x, 0.0, 1.0);
    c->randNormal(dev_d_in_float.getData(), n_d, 0.0, dw_min * (num_t)K / sparsity);
    RPU::math::elemcopy(c, dev_x_in.getData(), n_x, 1, dev_x_in_float.getDataConst(), 1);
    RPU::math::elemcopy(c, dev_d_in.getData(), n_d, 1, dev_d_in_float.getDataConst(), 1);

    bool implicit_pulses = false;
    up.desired_BL = K;

    auto kernels = rpucuda_device->getUpdateKernels(m_batch, nK32, use_bo64, trans, up);

    for (size_t i_kernel = 0; i_kernel < kernels.size(); i_kernel++) {
      auto kernel = kernels[i_kernel];

      if (cwo_par.isEnabled()) {
        kernel->ensureCWO();
      }

      if (!kernel->isValid() || kernel->isOneHot()) {
        continue; // the one-hot kernels are tested below
      }

      std::cout << std::endl;
      if (verbose) {
        kernel->print();
      }

      std::vector<num_t> res_weights;
      std::vector<num_t> res_weights_outputs;
      std::vector<num_t> ref_weights;
      std::vector<num_t> ref_weights_outputs;
      std::vector<num_t> ref_weights_batch;

      CudaArray<num_t> dev_weights(c, d_size * x_size);
      dev_weights.setConst(0.0);
      cwo.setCounter(10);
      auto rand_states = c->getRandomStates(MAX(kernel->getNStates(), 1));
      c->synchronize();
      blm.makeCounts(
          dev_x_in.getData(), dev_d_in.getData(), up, dw_min, 1.0, m_batch, trans, trans, trans,
          use_bo64, implicit_pulses);
      cwo.makeWeightOutputChoppers(&blm);

      blm.makeCounts(
          dev_x_in.getData(), dev_d_in.getData(), up, dw_min, 1.0, m_batch, trans, trans, trans,
          use_bo64, implicit_pulses);

      cwo.makeWeightOutputChoppers(&blm);
      int n_wo = cwo.getNumWeightOutputs();
      if (verbose) {
        std::cout << "\nCWO: " << std::endl;
        cwo.print();
      }
      c->synchronizeDevice();
      CUDA_TIMING_START(c);
      kernel->run(
          c->getStream(), dev_weights.getData(), m_batch, &blm, &*rpucuda_device, up, rand_states,
          0, nullptr, nullptr, &cwo);
      CUDA_TIMING_STOP(c, kernel->getName());
      c->synchronizeDevice();
      blm.getAccCountsDebug(
          cwo_par.isEnabled() ? &cwo : nullptr, ref_weights, ref_weights_outputs, ref_weights_batch,
          up, dw_min, flexible_in_size, verbose);

      dev_weights.copyTo(res_weights);
      c->synchronizeDevice();

      for (size_t i = 0; i < res_weights.size(); i++) {
        if (verbose) {
          std::cout << "X " << i / d_size << ", D " << i % d_size << ": \t" << res_weights[i]
                    << "\t[res] vs. \t" << ref_weights[i] << " \t[ref]" << std::endl;
        }
        ASSERT_NEAR(res_weights[i], ref_weights[i], TOLERANCE);
      }

      if (n_wo > 0) {
        CudaArray<num_t> tmp(c, n_wo * (cwo_par.use_columns ? d_size : x_size));
        tmp.assignFromDevice(cwo.getWeightOutputData());
        tmp.copyTo(res_weights_outputs);

        for (size_t i = 0; i < res_weights_outputs.size(); i++) {
          if (ref_weights_outputs[i] == std::numeric_limits<num_t>::max()) {
            continue;
          }
          if (verbose) {
            std::cout << "WO: I " << i << ": \t" << res_weights_outputs[i] << "\t[res] vs. \t"
                      << ref_weights_outputs[i] << " \t[ref]" << std::endl;
          }
          ASSERT_NEAR(res_weights_outputs[i], ref_weights_outputs[i], TOLERANCE);
        }
      }
    }

    cwo.releaseBuffers();

    CUDA_TIMING_DESTROY;
  }

  void TearDown() {
    delete[] weights;
    delete[] ref_w;
    delete[] ref_w_batch;
    delete[] x_counts;
    delete[] d_counts;
    delete[] x_counts_trans;
    delete[] d_counts_trans;
  };

  uint32_t *x_counts, *d_counts, *x_counts_trans, *d_counts_trans;
  num_t *weights, *ref_w, *ref_w_batch;
  num_t timing, dw_min, dw_min_std, bound;
  int K, x_size, d_size, m_batch, nK32, m_batch_test;
};

// define the tests
INSTANTIATE_TEST_SUITE_P(kernelCase, UpdateKernelWTestFixture, ::testing::Range(0, 4));

TEST_F(UpdateKernelWTestFixture, KernelUpdateW) {

  // calculate with kernel
  test_helper::debugKernelUpdateW(
      this->weights, this->x_counts, this->x_size, this->d_counts, this->d_size, this->nK32,
      this->dw_min, this->dw_min_std, this->bound, &this->timing);

  std::cout << BOLD_ON << "\nUpdate W:   " << timing << " msec\n" << BOLD_OFF << std::endl;

  NO_REFERENCE_CHECK;

  for (int i = 0; i < d_size * x_size; i++) {
    ASSERT_NEAR(ref_w[i], weights[i], 1e-5);
  }
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWBatch) {

  if (GetParam() > 2) {
    return;
  }
  // calculate with kernel
  test_helper::debugKernelUpdateWBatch(
      this->weights, this->x_counts, this->x_size, this->d_counts, this->d_size, this->nK32,
      this->m_batch, false, this->dw_min, this->dw_min_std, this->bound, GetParam(), &this->timing);

  std::cout << BOLD_ON << "\nUpdate W  [Batch]:   " << timing << " msec\n" << BOLD_OFF << std::endl;

  NO_REFERENCE_CHECK;

  for (int i = 0; i < d_size * x_size; i++) {
    ASSERT_NEAR(ref_w_batch[i], weights[i], 1e-5);
  }
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWBatchTrans) {
  if (GetParam() > 2) {
    return;
  }

  // calculate with kernel
  test_helper::debugKernelUpdateWBatch(
      this->weights, x_counts_trans, this->x_size, d_counts_trans, this->d_size, this->nK32,
      this->m_batch, true, this->dw_min, this->dw_min_std, this->bound, GetParam(), &this->timing);

  std::cout << BOLD_ON << "\nUpdate W Trans [Batch]:   " << timing << " msec\n"
            << BOLD_OFF << std::endl;

  NO_REFERENCE_CHECK;

  for (int i = 0; i < d_size * x_size; i++) {
    ASSERT_NEAR(ref_w_batch[i], weights[i], 1e-5);
  }
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWBatchShared) {

  if (GetParam() > 3 || GetParam() == 1) { // 1 is non trans 64. Not possible
    return;
  }

  // calculate with kernel
  test_helper::debugKernelUpdateWBatchShared(
      this->weights, this->x_counts, this->x_size, this->d_counts, this->d_size, this->K,
      this->m_batch, false, this->dw_min, this->dw_min_std, this->bound, GetParam(), &this->timing);

  std::cout << BOLD_ON << "\nUpdate W  Shared [Batch]:   " << timing << " msec\n"
            << BOLD_OFF << std::endl;

  NO_REFERENCE_CHECK;

  for (int i = 0; i < d_size * x_size; i++) {
    ASSERT_NEAR(ref_w_batch[i], weights[i], 1e-5);
  }
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWBatchSharedTrans) {

  if (GetParam() > 3) {
    return;
  }

  // calculate with kernel
  test_helper::debugKernelUpdateWBatchShared(
      this->weights, this->x_counts_trans, this->x_size, this->d_counts_trans, this->d_size,
      this->K, this->m_batch, true, this->dw_min, this->dw_min_std, this->bound, GetParam(),
      &this->timing);

  std::cout << BOLD_ON << "\nUpdate W  Shared Trans [Batch]:   " << timing << " msec\n"
            << BOLD_OFF << std::endl;

  NO_REFERENCE_CHECK;

  for (int i = 0; i < d_size * x_size; i++) {
    ASSERT_NEAR(ref_w_batch[i], weights[i], 1e-5);
  }
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateSingleBatch) {
  int x_size = 4;
  int d_size = 5;

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 20;
  int m_batch = 1;
  num_t dw_min = 0.01;
  bool trans = false;

  // standard without chopper
  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateSingleBatchLargeK) {
  if (GetParam() > 1) {
    return;
  }
  int x_size = 4;
  int d_size = 5;

  int use_b064 = 0;
  int ublm = GetParam() % 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 62;
  int m_batch = 1;
  num_t dw_min = 0.01;
  bool trans = false;

  // standard without chopper
  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateLargeK) {

  int x_size = 209;
  int d_size = 25;

  int use_b064 = false;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 67;
  int m_batch = 100;
  num_t dw_min = 0.01;
  bool trans = GetParam() % 2;

  // standard without chopper
  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdate) {

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 5;
  int m_batch = 302;
  num_t dw_min = 0.01;
  bool trans = true;
  int d_size = 100;
  int x_size = 124;

  // standard without CWO
  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputNoChopper) {

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 20;
  int m_batch = 200;
  num_t dw_min = 0.01;
  bool trans = true;
  int d_size = 100;
  int x_size = 124;

  cwo.every = 2;
  cwo.in_chop_prob = 0.0;
  cwo.out_chop_prob = 0.0;
  cwo.use_columns = false;
  num_t sparsity = 5;
  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo, sparsity);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputNoChopperColumn) {

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 20;
  int m_batch = 102;
  num_t dw_min = 0.01;
  bool trans = true;
  int d_size = 10;
  int x_size = 12;

  cwo.every = 2;
  cwo.in_chop_prob = 0.0;
  cwo.out_chop_prob = 0.0;
  cwo.use_columns = true;

  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutput) {

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 12;
  int m_batch = 5;
  num_t dw_min = 0.01;
  bool trans = true;
  int x_size = 4;
  int d_size = 4;

  cwo.every = 3;

  cwo.in_chop_prob = 1.0;
  cwo.out_chop_prob = 1.0;
  cwo.use_columns = false;

  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo, 3.0);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputSingleBatchLargeEvery) {

  int use_b064 = GetParam() % 2;
  int ublm = 1;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 12;
  int m_batch = 1;
  num_t dw_min = 0.01;
  bool trans = true;
  int x_size = 4;
  int d_size = 4;

  cwo.every = 3;

  cwo.in_chop_prob = 1.0;
  cwo.out_chop_prob = 1.0;
  cwo.use_columns = GetParam() / 2;

  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputBatch) {

  int use_b064 = false;
  int ublm = false;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 20;
  int m_batch = 1 + GetParam();
  num_t dw_min = 0.01;
  bool trans = true;
  int x_size = 4;
  int d_size = 4;
  num_t sparsity = 3.0;

  cwo.every = 3;

  cwo.in_chop_prob = 1.0;
  cwo.out_chop_prob = 1.0;
  cwo.use_columns = false;
  bool flexible_in_size = false;

  DebugUpdateKernels(
      x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo, sparsity, flexible_in_size,
      true);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputBatchFlexible) {

  int use_b064 = false;
  int ublm = false;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 20;
  int m_batch = 1 + GetParam();
  num_t dw_min = 0.01;
  bool trans = true;
  int x_size = 4;
  int d_size = 4;
  num_t sparsity = 3.0;
  cwo.every = 3;

  cwo.in_chop_prob = 1.0;
  cwo.out_chop_prob = 1.0;
  cwo.use_columns = false;
  int flexible_in_size = true;
  DebugUpdateKernels(
      x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo, sparsity, flexible_in_size,
      true);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputLargeK) {
  if (GetParam() > 0) {
    return;
  }
  int use_b064 = 0;
  int ublm = true;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 67;
  int m_batch = 7;
  num_t dw_min = 0.01;
  bool trans = GetParam() % 2;

  cwo.every = 3;
  cwo.in_chop_prob = 0.8;
  cwo.out_chop_prob = 0.8;
  cwo.use_columns = GetParam() / 2;

  DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo, 3.0, false);
}

TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputUseColumns) {

  if (GetParam() > 0) {
    return;
  }

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedWeightOutputParameter<num_t> cwo;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 31;
  int m_batch = 3;
  num_t dw_min = 0.01;
  bool trans = true;

  cwo.every = 2;
  cwo.in_chop_prob = 0.8;
  cwo.out_chop_prob = 0.8;
  cwo.use_columns = false;

  DebugUpdateKernels(
      this->x_size / 2 + 2, this->d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
}

// Large batches use several blocks for the pulse train management and for the signals that mark the
// time of the weight outputs
TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputLargeBatch) {

  int use_b064 = GetParam() % 2;
  int ublm = GetParam() / 2;
  PulsedUpdateMetaParameter<num_t> up;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 7;
  num_t dw_min = 0.0078125; // 1 / 128, so that the sums are exact
  bool trans = true;
  int x_size = 6;
  int d_size = 5;

  for (int m_batch : {2047, 9001}) {
    for (bool use_columns : {true, false}) {
      ChoppedWeightOutputParameter<num_t> cwo;
      cwo.every = 500;
      cwo.in_chop_prob = 0.5;
      cwo.out_chop_prob = 0.5;
      cwo.use_columns = use_columns;

      DebugUpdateKernels(x_size, d_size, BL, m_batch, trans, dw_min, use_b064, up, cwo);
      if (HasFatalFailure()) {
        return;
      }
    }
  }
}

// Targeted edge-case coverage for adaptive nthreads (LeNet5-like skinny shapes), shrunk CWO
// switching probability buffers (out_chop_prob == 0 vs > 0, in_chop_random == true vs false),
// and odd batch_load_stride shared-memory alignment with UBLM + BO64.
TEST_P(UpdateKernelWTestFixture, KernelUpdateWeightOutputEdgeCases) {
  int use_bo64 = GetParam() % 2;
  bool ublm = (GetParam() / 2) != 0;
  PulsedUpdateMetaParameter<num_t> up;
  up.update_bl_management = ublm;
  up.update_management = ublm;
  int BL = 15;
  num_t dw_min = 0.0078125;
  bool trans = true;

  struct ShapeCase {
    int x_size;
    int d_size;
    int m_batch;
  };
  const std::vector<ShapeCase> shapes = {
      {26, 16, 65},  // LeNet5 Conv1-like: triggers adaptive nthreads + odd batch_load_stride
      {16, 26, 33},  // transposed skinny shape
      {10, 129, 37}, // non-multiple-of-32 dimensions
  };

  struct CwoCase {
    bool in_chop_random;
    num_t in_chop_prob;
    num_t out_chop_prob;
    bool use_columns;
    bool flexible_in_size;
  };
  const std::vector<CwoCase> cwo_cases = {
      {true, (num_t)0.5, (num_t)0.0, true, true},   // AGAD default: shrunk in-probs, null out-probs
      {true, (num_t)0.5, (num_t)0.0, false, false}, // row-wise with null out-probs
      {true, (num_t)0.5, (num_t)0.5, true, true},   // both in and out switching probs active
      {false, (num_t)0.5, (num_t)0.0, true, false}, // deterministic in-chopper, zero sw_size
      {false, (num_t)0.5, (num_t)0.5, false, true}, // deterministic in-chopper, active out-probs
  };

  for (const auto &sh : shapes) {
    for (const auto &cc : cwo_cases) {
      ChoppedWeightOutputParameter<num_t> cwo;
      cwo.every = 3;
      cwo.in_chop_random = cc.in_chop_random;
      cwo.in_chop_prob = cc.in_chop_prob;
      cwo.out_chop_prob = cc.out_chop_prob;
      cwo.use_columns = cc.use_columns;

      DebugUpdateKernels(
          sh.x_size, sh.d_size, BL, sh.m_batch, trans, dw_min, use_bo64, up, cwo, 3.0,
          cc.flexible_in_size, false);
      if (HasFatalFailure()) {
        return;
      }
    }
  }
}

/* Creates a device without pulse noise, but with variations from device to device. */
template <typename MetaParameterT>
std::unique_ptr<AbstractRPUDeviceCuda<num_t>>
createNoiseFreeDevice(CudaContextPtr c, int x_size, int d_size) {
  MetaParameterT dp;
  dp.dw_min = 0.01;
  dp.dw_min_std = 0.0;
  dp.dw_min_dtod = 0.3;
  dp.up_down_dtod = 0.1;
  dp.w_max = 0.6;
  dp.w_min = -0.6;
  dp.w_max_dtod = 0.3;
  dp.w_min_dtod = 0.3;
  RealWorldRNG<num_t> rng{1234};
  auto rpu_device = dp.createDeviceUnique(x_size, d_size, &rng);
  return std::unique_ptr<AbstractRPUDeviceCuda<num_t>>(
      AbstractRPUDeviceCuda<num_t>::createFrom(c, *rpu_device));
}

/* Writes a matrix with one-hot vectors. The one-hot kernel has to result in exactly the same
   weights as the general kernel, which loops over all vectors for each weight. */
template <typename MetaParameterT> void testOneHotKernel() {

  CudaContext c_container{-1, false};
  CudaContextPtr c = &c_container;
  std::default_random_engine generator{4321};
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  const int x_size = 13;
  const int d_size = 37;
  auto device_abstract = createNoiseFreeDevice<MetaParameterT>(c, x_size, d_size);
  auto *device = static_cast<PulsedRPUDeviceCuda<num_t> *>(&*device_abstract);

  std::vector<num_t> w_init(x_size * d_size);
  for (auto &w : w_init) {
    w = (num_t)(0.2 * dist(generator));
  }

  for (auto pulse_type : {PulseType::StochasticCompressed, PulseType::DeterministicImplicit}) {
    for (int BL : {7, 40}) { // the second one needs two words
      for (bool x_hot : {true, false}) {
        const int hot_size = x_hot ? x_size : d_size;
        const int other_size = x_hot ? d_size : x_size;
        for (int start : {0, 5}) {
          for (int m_batch : {1, 11, hot_size, 2 * hot_size + 3, 9 * hot_size + 5}) {
            SCOPED_TRACE(
                "BL " + std::to_string(BL) + " x_hot " + std::to_string(x_hot) + " start " +
                std::to_string(start) + " m_batch " + std::to_string(m_batch) + " pulse_type " +
                std::to_string((int)pulse_type));

            PulsedUpdateMetaParameter<num_t> up;
            up.pulse_type = pulse_type;
            up.desired_BL = BL;
            up.x_res_implicit = 1.0 / 101;
            up.d_res_implicit = 1.0 / 101;
            up.initialize();
            const bool implicit = up.needsImplicitPulses();
            const num_t lr = 0.05 * BL;

            std::vector<num_t> values(other_size * m_batch);
            for (auto &v : values) {
              v = (num_t)dist(generator);
            }
            CudaArray<num_t> dev_values(c, values);
            EyeInputIterator<num_t> eye(hot_size, start * hot_size);
            c->synchronize();

            BitLineMaker<num_t> blm(c, x_size, d_size);
            if (x_hot) {
              blm.makeCounts(
                  eye, dev_values.getDataConst(), up, device->getWeightGranularity(), lr, m_batch,
                  false, false, false, 0, implicit);
            } else {
              blm.makeCounts(
                  dev_values.getDataConst(), eye, up, device->getWeightGranularity(), lr, m_batch,
                  false, false, false, 0, implicit);
            }
            ASSERT_EQ(blm.getXOneHotStart(), x_hot ? start : -1);
            ASSERT_EQ(blm.getDOneHotStart(), x_hot ? -1 : start);

            auto kernels = device->getUpdateKernels(m_batch, up.getNK32Default(), 0, false, up);
            std::vector<std::vector<num_t>> w_general, w_one_hot;
            for (auto &kernel : kernels) {
              kernel->disableCWO();
              if (!kernel->isValid() || kernel->getName().find("Sum") != std::string::npos) {
                continue; // the sum kernels only approximate the bounds
              }
              CudaArray<num_t> dev_weights(c, w_init);
              c->synchronize();
              auto *states = c->getRandomStates(MAX(kernel->getNStates(), 1));
              kernel->run(c->getStream(), dev_weights.getData(), m_batch, &blm, device, up, states);
              c->synchronizeDevice();
              std::vector<num_t> w;
              dev_weights.copyTo(w);
              (kernel->isOneHot() ? w_one_hot : w_general).push_back(w);
            }
            ASSERT_EQ(w_one_hot.size(), 1u);
            ASSERT_GT(w_general.size(), 0u);

            int n_changed = 0;
            for (size_t i = 0; i < w_init.size(); i++) {
              n_changed += w_one_hot[0][i] != w_init[i];
              for (const auto &w : w_general) {
                ASSERT_NEAR(w[i], w_one_hot[0][i], 1e-5) << "index " << i;
              }
            }
            ASSERT_GT(n_changed, 0);
          }
        }
      }
    }
  }
}

TEST(OneHotKernelTest, ConstantStep) {
  testOneHotKernel<ConstantStepRPUDeviceMetaParameter<num_t>>();
}
TEST(OneHotKernelTest, LinearStep) { testOneHotKernel<LinearStepRPUDeviceMetaParameter<num_t>>(); }
TEST(OneHotKernelTest, ExpStep) { testOneHotKernel<ExpStepRPUDeviceMetaParameter<num_t>>(); }
TEST(OneHotKernelTest, PowStep) { testOneHotKernel<PowStepRPUDeviceMetaParameter<num_t>>(); }
TEST(OneHotKernelTest, SoftBoundsReference) {
  testOneHotKernel<SoftBoundsReferenceRPUDeviceMetaParameter<num_t>>();
}

/* The updater chooses the one-hot kernel itself, also if the same updater gets one-hot and other
   vectors, one after the other, and with growing batch sizes. */
TEST(OneHotKernelTest, UpdaterSelectsKernel) {

  CudaContext c_container{-1, false};
  CudaContextPtr c = &c_container;
  std::default_random_engine generator{99};
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  const int x_size = 21;
  const int d_size = 10;
  typedef SoftBoundsReferenceRPUDeviceMetaParameter<num_t> MetaParameterT;
  auto device = createNoiseFreeDevice<MetaParameterT>(c, x_size, d_size);
  auto device_ref = createNoiseFreeDevice<MetaParameterT>(c, x_size, d_size);
  PulsedWeightUpdater<num_t> pwu(c, x_size, d_size);
  PulsedWeightUpdater<num_t> pwu_ref(c, x_size, d_size);

  PulsedUpdateMetaParameter<num_t> up;
  up.pulse_type = PulseType::DeterministicImplicit; // no random numbers
  up.desired_BL = 31;
  up.x_res_implicit = 1.0 / 101;
  up.d_res_implicit = 1.0 / 101;
  up.initialize();

  CudaArray<num_t> dev_weights(c, x_size * d_size);
  CudaArray<num_t> dev_weights_ref(c, x_size * d_size);
  dev_weights.setConst(0.0);
  dev_weights_ref.setConst(0.0);

  enum Kind { X_HOT, D_HOT, DENSE };
  const std::vector<std::pair<Kind, int>> updates = {{X_HOT, 3},  {DENSE, 5},  {X_HOT, 50},
                                                     {D_HOT, 12}, {DENSE, 40}, {D_HOT, 64}};
  int start = 0;
  for (const auto &update : updates) {
    const Kind kind = update.first;
    const int m_batch = update.second;
    SCOPED_TRACE("kind " + std::to_string(kind) + " m_batch " + std::to_string(m_batch));

    std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
    for (auto &v : x) {
      v = (num_t)dist(generator);
    }
    for (auto &v : d) {
      v = (num_t)dist(generator);
    }
    start = (start + 3) % d_size;
    EyeInputIterator<num_t> x_eye(x_size, start * x_size);
    EyeInputIterator<num_t> d_eye(d_size, start * d_size);
    for (int i = 0; i < (int)x.size() && kind == X_HOT; i++) {
      x[i] = x_eye[i];
    }
    for (int i = 0; i < (int)d.size() && kind == D_HOT; i++) {
      d[i] = d_eye[i];
    }
    CudaArray<num_t> dev_x(c, x);
    CudaArray<num_t> dev_d(c, d);
    c->synchronize();
    const num_t lr = 0.05;

    if (kind == X_HOT) {
      pwu.update(x_eye, dev_d.getDataConst(), dev_weights.getData(), &*device, up, lr, m_batch);
    } else if (kind == D_HOT) {
      pwu.update(dev_x.getDataConst(), d_eye, dev_weights.getData(), &*device, up, lr, m_batch);
    } else {
      pwu.update(
          dev_x.getDataConst(), dev_d.getDataConst(), dev_weights.getData(), &*device, up, lr,
          m_batch);
    }
    pwu_ref.update(
        dev_x.getDataConst(), dev_d.getDataConst(), dev_weights_ref.getData(), &*device_ref, up, lr,
        m_batch);
    c->synchronizeDevice();

    std::vector<num_t> w, w_ref;
    dev_weights.copyTo(w);
    dev_weights_ref.copyTo(w_ref);
    num_t w_max = 0.0;
    for (size_t i = 0; i < w.size(); i++) {
      ASSERT_NEAR(w[i], w_ref[i], 1e-5) << "index " << i;
      w_max = MAX(w_max, (num_t)fabs(w[i]));
    }
    ASSERT_GT(w_max, 0.0);
  }
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
