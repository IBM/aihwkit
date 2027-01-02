/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda.h"
#include "cuda_util.h"
#include "io_manager.h"
#include "rng.h"
#include "rpu_pulsed.h"
#include "rpucuda_constantstep_device.h"
#include "rpucuda_expstep_device.h"
#include "rpucuda_hidden_device.h"
#include "rpucuda_linearstep_device.h"
#include "rpucuda_piecewisestep_device.h"
#include "rpucuda_powstep_device.h"
#include "rpucuda_powstep_reference_device.h"
#include "rpucuda_pulsed.h"
#include "rpucuda_pulsed_device.h"
#include "rpucuda_softbounds_reference_device.h"
#include "utility_functions.h"
#include "gtest/gtest.h"
#include <chrono>
#include <iostream>
#include <memory>
#include <random>
#include <type_traits>

namespace {

using namespace RPU;

template <typename DeviceParT> void specific_settings(DeviceParT &par) {};

template <> void specific_settings(PiecewiseStepRPUDeviceMetaParameter<num_t> &par) {
  par.piecewise_up_vec = std::vector<num_t>{0.1, 0.5, 1.0, 0.3, 0.1};
  par.piecewise_down_vec = std::vector<num_t>{0.5, 0.3, 2.0, 0.6, 0.3};
};

template <> void specific_settings(SoftBoundsReferenceRPUDeviceMetaParameter<num_t> &par) {
  par.reference_mean = 0.1;
  par.reference_std = 0.4;
  par.subtract_symmetry_point = true;
};

template <typename DeviceParT> class RPUDeviceTestFixture : public ::testing::Test {
public:
  void SetUp() {

    context = &context_container;
    this->x_size = 53;
    this->d_size = 43;
    this->K = 10;

    this->refweights = Array_2D_Get<num_t>(d_size, x_size);
  }

  void populateLayers(int kernelidx) {
    repeats = 3;

    // Small updates are used for larger batches, as some of the kernels for constant step devices
    // first sum up the pulses and then check the bounds. Thus, stay away from the bounds.
    num_t bmax = m_batch > 1 ? 0.2 : 0.7;
    num_t bmin = -bmax;

    PulsedMetaParameter<num_t> p;
    DeviceParT dp;
    IOMetaParameter<num_t> p_io;

    p_io.out_noise = 0.0; // no noise in output;
    dp.dw_min_std = 0.0;
    // dp.dw_min_dtod = 0.0;
    // dp.asym_dtod = 0.0;

    p.up.desired_BL = K;

    dp.w_max = 1;
    dp.w_min = -1;
    dp.w_min_dtod = 0.1;
    dp.w_max_dtod = 0.1;

    dp.dw_min = m_batch > 1 ? 0.003 : 0.01;

    specific_settings(dp);

    // peripheral circuits specs
    p_io.inp_res = -1;
    p_io.inp_sto_round = false;
    p_io.out_res = -1;

    p_io.noise_management = NoiseManagementType::AbsMax;
    p_io.bound_management = BoundManagementType::Iterative;

    p.f_io = p_io;
    p.b_io = p_io;
    p.b_io.bound_management = BoundManagementType::None;

    p.up.update_management = true;
    p.up.update_bl_management = false;

    if (kernelidx >= 0) {
      p.up.pulse_type = PulseType::StochasticCompressed;
      p.up._debug_kernel_index = abs(kernelidx);
    } else {
      p.up.pulse_type = PulseType::DeterministicImplicit;
      p.up._debug_kernel_index = abs(kernelidx) - 1;
      // x * d * BL should never be halfway between two pulse numbers (as for a resolution of 0.01),
      // since CPU and GPU might round these cases differently
      p.up.x_res_implicit = 1.0 / 101;
      p.up.d_res_implicit = 1.0 / 101;
      p.up.desired_BL = 5 * K;
    }

    // dp.print();

    num_t lr = m_batch > 1 ? 0.01 : 0.05;

    layer_pulsed = RPU::make_unique<RPUPulsed<num_t>>(x_size, d_size);

    layer_pulsed->populateParameter(&p, &dp);
    layer_pulsed->setLearningRate(lr);
    layer_pulsed->setWeightsUniformRandom(bmin, bmax);
    // layer_pulsed->disp();

    this->layer_pulsed->getWeights(refweights[0]);

    // culayer
    culayer_pulsed = RPU::make_unique<RPUCudaPulsed<num_t>>(context, *layer_pulsed);
    // culayer_pulsed->disp();

    unsigned int seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(-2.0, 2.0);
    auto urnd = std::bind(udist, generator);

    // just assign some numbers from the weigt matrix
    rx.resize(x_size * m_batch);
    rd.resize(d_size * m_batch);
    for (int i = 0; i < x_size * m_batch; i++)
      rx[i] = (num_t)urnd();

    for (int j = 0; j < d_size * m_batch; j++) {
      rd[j] = (num_t)urnd();
    }

    x_cuvec = RPU::make_unique<CudaArray<num_t>>(this->context, this->x_size * m_batch);
    x_vec.resize(this->x_size * m_batch);

    d_cuvec = RPU::make_unique<CudaArray<num_t>>(this->context, this->d_size * m_batch);
    d_vec.resize(this->d_size * m_batch);
    this->context->synchronizeDevice();
  };

  void runLayerTest(int kernelidx, int m_batch = 1, int max_different = 0) {

    this->m_batch = m_batch;
    this->populateLayers(kernelidx);

    this->x_cuvec->assign(this->rx.data());
    this->x_vec = this->rx;

    this->d_cuvec->assign(this->rd.data());
    this->d_vec = this->rd;

    this->context->synchronizeDevice();

    // update
    int nK32 = (K + 32) / 32;
    uint32_t *x_counts32 = new uint32_t[this->x_size * nK32 * m_batch];
    uint32_t *d_counts32 = new uint32_t[this->d_size * nK32 * m_batch];

    for (int loop = 0; loop < this->repeats; loop++) {

      this->culayer_pulsed->update(
          this->x_cuvec->getData(), this->d_cuvec->getData(), false, m_batch);

      this->context->synchronizeDevice();

      if (kernelidx >= 0) { // other wise implicit update. No noise or pulses in that case
        this->culayer_pulsed->getCountsDebug(x_counts32, d_counts32);
        this->context->synchronizeDevice();
        for (int i = 0; i < m_batch; i++) { // in the order of the vectors
          this->layer_pulsed->updateVectorWithCounts(
              this->x_vec.data() + i * this->x_size, this->d_vec.data() + i * this->d_size, 1, 1,
              x_counts32 + i * this->x_size * nK32, d_counts32 + i * this->d_size * nK32);
        }
      } else {
        this->layer_pulsed->update(this->x_vec.data(), this->d_vec.data(), false, m_batch);
      }

      num_t **cuweights = this->culayer_pulsed->getWeights();
      num_t **weights = this->layer_pulsed->getWeights();
      this->context->synchronizeDevice();

      const num_t tolerance = m_batch > 1 ? 5e-5 : 1e-5; // dw_min is at least 60 times larger
      int n_different = 0;
      for (int i = 0; i < this->d_size; i++) {
        for (int j = 0; j < this->x_size; j++) {
          if (max_different == 0) {
            ASSERT_NEAR(weights[i][j], cuweights[i][j], tolerance) << "kernel " << kernelidx;
          } else if (fabsf(weights[i][j] - cuweights[i][j]) > tolerance) {
            n_different++;
          }
        }
      }
      ASSERT_LE(n_different, max_different) << "kernel " << kernelidx;
      this->context->synchronizeDevice();
    }

    num_t **cuweights = this->culayer_pulsed->getWeights();
    num_t **weights = this->layer_pulsed->getWeights();
    this->context->synchronizeDevice();

    int diff_count_rpu = 0;
    int diff_count_rpucuda = 0;
    for (int i = 0; i < this->d_size; i++) {
      for (int j = 0; j < this->x_size; j++) {
        if (fabsf(weights[i][j] - refweights[i][j]) > 1e-4) {
          diff_count_rpu++;
        }
        if (fabsf(cuweights[i][j] - refweights[i][j]) > 1e-4) {
          diff_count_rpucuda++;
        }
      }
    }
    // make sure that at least some updated happend
    ASSERT_TRUE(diff_count_rpu > 0);
    ASSERT_TRUE(diff_count_rpucuda > 0);

    delete[] x_counts32;
    delete[] d_counts32;
  };

  void TearDown() { Array_2D_Free(refweights); }

  CudaContext context_container{-1, false};
  CudaContextPtr context;
  std::unique_ptr<RPUPulsed<num_t>> layer_pulsed;
  std::unique_ptr<RPUCudaPulsed<num_t>> culayer_pulsed;
  std::vector<num_t> x_vec, d_vec, rx, rd;
  std::unique_ptr<CudaArray<num_t>> x_cuvec;
  std::unique_ptr<CudaArray<num_t>> d_cuvec;

  int x_size;
  int d_size;
  int repeats;
  int K;
  int m_batch = 1;

  num_t **refweights;
};

// types
typedef ::testing::Types<
    HiddenStepRPUDeviceMetaParameter<num_t>,
    LinearStepRPUDeviceMetaParameter<num_t>,
    ExpStepRPUDeviceMetaParameter<num_t>,
    PowStepRPUDeviceMetaParameter<num_t>,
    PowStepReferenceRPUDeviceMetaParameter<num_t>,
    ConstantStepRPUDeviceMetaParameter<num_t>,
    PiecewiseStepRPUDeviceMetaParameter<num_t>,
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t>>

    MetaPar;

TYPED_TEST_SUITE(RPUDeviceTestFixture, MetaPar);

TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate0) { this->runLayerTest(0); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate1) { this->runLayerTest(1); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate2) { this->runLayerTest(2); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate3) { this->runLayerTest(3); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate4) { this->runLayerTest(4); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate5) { this->runLayerTest(5); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate6) { this->runLayerTest(6); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate7) { this->runLayerTest(7); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate8) { this->runLayerTest(8); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate9) { this->runLayerTest(9); }
TYPED_TEST(RPUDeviceTestFixture, DeviceUpdate0Implicit) { this->runLayerTest(-1); }

// All kernels (at most 7 types and 3 formats of the pulse trains) have to apply the pulses in the
// order of the vectors. An index that is too large selects the first kernel again.
#define RPU_TEST_N_KERNELS 21

TYPED_TEST(RPUDeviceTestFixture, DeviceUpdateBatch) {
  // The visible weight of the hidden device jumps when the hidden weight reaches a threshold, which
  // rarely can happen one pulse earlier or later because of the rounding
  const int max_different =
      std::is_same<TypeParam, HiddenStepRPUDeviceMetaParameter<num_t>>::value ? 2 : 0;
  for (int m_batch : {2, 7}) {
    for (int kernelidx = 0; kernelidx < RPU_TEST_N_KERNELS; kernelidx++) {
      this->runLayerTest(kernelidx, m_batch, max_different);
      if (this->HasFatalFailure()) {
        return;
      }
    }
  }
}

// If the step size of a device is close to zero, its up and down steps can have different signs
// (without enforce_consistency). The symmetry point then is not within the bounds and is not used.
// Otherwise, a few references would be very large.
TEST(SoftBoundsReferenceDeviceTest, SymmetryPointWithinBounds) {
  for (bool enforce_consistency : {false, true}) {
    PulsedMetaParameter<num_t> p;
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    dp.subtract_symmetry_point = true;
    dp.reference_mean = 0.0;
    dp.reference_std = 0.0;
    dp.w_max_dtod = 0.1;
    dp.w_min_dtod = 0.1;
    dp.dw_min_dtod = 1.0; // many devices with very small or negative step sizes
    dp.up_down_dtod = 0.1;
    dp.enforce_consistency = enforce_consistency;

    const int x_size = 200;
    const int d_size = 200;
    RPUPulsed<num_t> layer(x_size, d_size);
    layer.populateParameter(&p, &dp);

    const auto &device =
        dynamic_cast<const SoftBoundsReferenceRPUDevice<num_t> &>(layer.getRPUDevice());
    num_t **reference = device.getReference();
    int n_used = 0;
    for (int i = 0; i < d_size * x_size; i++) {
      ASSERT_LE(fabsf(reference[0][i]), 2.0) << "enforce_consistency " << enforce_consistency;
      n_used += reference[0][i] != (num_t)0.0;
    }
    ASSERT_GT(n_used, d_size * x_size / 2);
  }
}

// Small and skinny shapes trigger adaptive nthreads (32/64/128) in BatchShared /
// BatchSharedWeightOutput kernels and odd shared-memory alignment strides.
TYPED_TEST(RPUDeviceTestFixture, SmallAndSkinnyShapesBatch) {
  const int max_different =
      std::is_same<TypeParam, HiddenStepRPUDeviceMetaParameter<num_t>>::value ? 2 : 0;
  struct Shape {
    int x_size;
    int d_size;
    int m_batch;
  };
  const std::vector<Shape> shapes = {
      {26, 16, 37},  // LeNet5 Conv1
      {10, 129, 19}, // non-multiple of 32
      {37, 11, 25},  // skinny transposed
  };
  for (const auto &sh : shapes) {
    Array_2D_Free(this->refweights);
    this->x_size = sh.x_size;
    this->d_size = sh.d_size;
    this->refweights = Array_2D_Get<num_t>(this->d_size, this->x_size);
    for (int kernelidx = 0; kernelidx < RPU_TEST_N_KERNELS; kernelidx++) {
      this->runLayerTest(kernelidx, sh.m_batch, max_different);
      if (this->HasFatalFailure()) {
        return;
      }
    }
  }
}

// Multi-word bitlines (BL > 31, nK32 > 1) exercise the multi-word count load path.
TYPED_TEST(RPUDeviceTestFixture, LargeBLMultiWord) {
  const int max_different =
      std::is_same<TypeParam, HiddenStepRPUDeviceMetaParameter<num_t>>::value ? 2 : 0;
  Array_2D_Free(this->refweights);
  this->x_size = 16;
  this->d_size = 26;
  this->K = 67; // nK32 == 3
  this->refweights = Array_2D_Get<num_t>(this->d_size, this->x_size);
  for (int kernelidx = 0; kernelidx < 10; kernelidx++) {
    this->runLayerTest(kernelidx, 13, max_different);
    if (this->HasFatalFailure()) {
      return;
    }
  }
}

// Weights that receive 0 pulses must remain bit-exact unchanged (including out-of-bounds initial
// values and devices with enterWeight/getApparentWeight reference transformations).
TYPED_TEST(RPUDeviceTestFixture, ZeroPulsesBitExactAndOutOfBounds) {
  const int x_size = 16;
  const int d_size = 26;
  const int m_batch = 19;
  const int K = 10;
  const int nK32 = (K + 32) / 32;

  std::default_random_engine generator{4242};
  std::uniform_real_distribution<float> wdist(-1.25f, 1.25f);
  std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

  std::vector<num_t> init_w(x_size * d_size);
  for (auto &v : init_w) {
    v = (num_t)wdist(generator);
  }
  std::vector<num_t> x_vec(x_size * m_batch), d_vec(d_size * m_batch);
  for (int b = 0; b < m_batch; b++) {
    for (int j = 0; j < x_size; j++) {
      x_vec[b * x_size + j] = (j % 2 == 0) ? (num_t)0.0 : (num_t)xdist(generator);
    }
    for (int i = 0; i < d_size; i++) {
      d_vec[b * d_size + i] = (i % 2 == 0) ? (num_t)0.0 : (num_t)xdist(generator);
    }
  }

  for (int kernelidx = 0; kernelidx < RPU_TEST_N_KERNELS; kernelidx++) {
    PulsedMetaParameter<num_t> p;
    TypeParam dp;
    dp.dw_min = 0.005;
    dp.dw_min_std = 0.0;
    dp.w_max = 1.0;
    dp.w_min = -1.0;
    dp.w_max_dtod = 0.1;
    dp.w_min_dtod = 0.1;
    specific_settings(dp);

    p.up.desired_BL = K;
    p.up.update_management = true;
    p.up.update_bl_management = false;
    p.up.pulse_type = PulseType::StochasticCompressed;
    p.up._debug_kernel_index = kernelidx;

    RPUPulsed<num_t> layer(x_size, d_size);
    layer.populateParameter(&p, &dp);
    layer.setLearningRate(0.02);
    layer.setWeights(init_w.data());

    RPUCudaPulsed<num_t> culayer(this->context, layer);
    this->context->synchronizeDevice();

    // Capture weights after onSetWeights/populateFrom, right before update
    std::vector<num_t> before_w(x_size * d_size);
    culayer.getWeights(before_w.data());

    CudaArray<num_t> dev_x(this->context, x_vec);
    CudaArray<num_t> dev_d(this->context, d_vec);
    this->context->synchronizeDevice();

    culayer.update(dev_x.getData(), dev_d.getData(), false, m_batch);
    this->context->synchronizeDevice();

    std::vector<uint32_t> x_counts32(x_size * nK32 * m_batch);
    std::vector<uint32_t> d_counts32(d_size * nK32 * m_batch);
    culayer.getCountsDebug(x_counts32.data(), d_counts32.data());
    this->context->synchronizeDevice();

    for (int b = 0; b < m_batch; b++) {
      layer.updateVectorWithCounts(
          x_vec.data() + b * x_size, d_vec.data() + b * d_size, 1, 1,
          x_counts32.data() + b * x_size * nK32, d_counts32.data() + b * d_size * nK32);
    }

    std::vector<num_t> cpu_w(x_size * d_size), gpu_w(x_size * d_size);
    layer.getWeights(cpu_w.data());
    culayer.getWeights(gpu_w.data());
    this->context->synchronizeDevice();

    const int max_different =
        std::is_same<TypeParam, HiddenStepRPUDeviceMetaParameter<num_t>>::value ? 2 : 0;
    int n_different = 0;
    for (int i = 0; i < d_size; i++) {
      for (int j = 0; j < x_size; j++) {
        int idx = i * x_size + j;
        if (i % 2 == 0 || j % 2 == 0) {
          ASSERT_EQ(gpu_w[idx], before_w[idx])
              << "Un-pulsed weight modified at (" << i << "," << j << ") kernel " << kernelidx;
        } else if (max_different == 0) {
          ASSERT_NEAR(cpu_w[idx], gpu_w[idx], 5e-5)
              << "Pulsed weight mismatch at (" << i << "," << j << ") kernel " << kernelidx;
        } else if (fabsf((float)(cpu_w[idx] - gpu_w[idx])) > 5e-5f) {
          n_different++;
        }
      }
    }
    ASSERT_LE(n_different, max_different) << "kernel " << kernelidx;
  }
}

// Statistical validation of PulseRng + lockstep fastNormalPair (mean, std, normal tail CDF)
// and write_noise_std > 0 with dw_min_std == 0 in BO64 mode.
TEST(RPUDeviceNoiseTest, PulseNoiseDistributionAndWriteNoise) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  const int x_size = 64;
  const int d_size = 1024;
  const int N = x_size * d_size;

  auto check_pulse_noise = [&](auto dp, num_t dw_min, num_t dw_min_std) {
    dp.dw_min = dw_min;
    dp.dw_min_std = dw_min_std;
    dp.dw_min_dtod = 0.0;
    dp.up_down = 0.0;
    dp.up_down_dtod = 0.0;
    dp.w_max = 1000.0;
    dp.w_min = -1000.0;
    dp.w_max_dtod = 0.0;
    dp.w_min_dtod = 0.0;

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::StochasticCompressed;
    p.up.update_management = false;
    p.up.update_bl_management = false;
    p.up.fixed_BL = true;
    p.up.desired_BL = 1;

    RPUPulsed<num_t> layer(x_size, d_size);
    layer.populateParameter(&p, &dp);
    std::vector<num_t> zeros(N, (num_t)0.0);
    layer.setWeights(zeros.data());
    layer.setLearningRate(dw_min);

    RPUCudaPulsed<num_t> culayer(context, layer);
    culayer.setLearningRate(dw_min);

    // m_batch = 8 with saturated +/-2 ensures 8 deterministic pulses per weight
    const int m_batch = 8;
    CudaArray<num_t> dev_x(context, x_size * m_batch);
    CudaArray<num_t> dev_d(context, d_size * m_batch);
    dev_x.setConst((num_t)2.0);
    dev_d.setConst((num_t)-2.0);
    context->synchronize();

    culayer.update(dev_x.getData(), dev_d.getData(), false, m_batch);
    context->synchronize();

    std::vector<num_t> w(N);
    culayer.getWeights(w.data());

    const double expected_mean = (double)m_batch * (double)dw_min;
    const double expected_std = std::sqrt((double)m_batch) * (double)dw_min * (double)dw_min_std;

    double sum = 0.0;
    for (int i = 0; i < N; i++) {
      ASSERT_TRUE(std::isfinite((double)w[i]));
      sum += (double)w[i];
    }
    double mean = sum / N;
    double var = 0.0;
    int tail1 = 0, tail2 = 0, tail3 = 0;
    for (int i = 0; i < N; i++) {
      double z = ((double)w[i] - expected_mean) / expected_std;
      var += ((double)w[i] - mean) * ((double)w[i] - mean);
      if (std::fabs(z) > 1.0)
        tail1++;
      if (std::fabs(z) > 2.0)
        tail2++;
      if (std::fabs(z) > 3.0)
        tail3++;
    }
    double std_emp = std::sqrt(var / (N - 1));

    EXPECT_NEAR(mean, expected_mean, 6.0 * expected_std / std::sqrt((double)N));
    EXPECT_NEAR(std_emp, expected_std, 0.05 * expected_std);

    // Compare empirical two-sided tails against exact normal erfc(t / sqrt(2))
    auto check_tail = [&](int count, double t) {
      double p_exact = std::erfc(t / std::sqrt(2.0));
      double p_emp = (double)count / N;
      double se = std::sqrt(p_exact * (1.0 - p_exact) / N);
      EXPECT_NEAR(p_emp, p_exact, std::max(6.0 * se, 0.002)) << "t=" << t;
    };
    check_tail(tail1, 1.0);
    check_tail(tail2, 2.0);
    check_tail(tail3, 3.0);
  };

  // Standard SoftBoundsReference (uses applyOne<true> + enterWeight/getApparentWeight)
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    dp.reference_mean = 0.0;
    dp.reference_std = 0.0;
    dp.subtract_symmetry_point = false;
    check_pulse_noise(dp, (num_t)0.01, (num_t)0.3);
  }
  // ConstantStepLargeNoise (dw_min_std > 0.33 triggers LargeNoise functor)
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp;
    check_pulse_noise(dp, (num_t)0.01, (num_t)0.5);
  }

  // Verify write_noise_std > 0 with dw_min_std == 0 across all write-noise functor specializations
  // (exercises the has_write_noise=true BO64 dispatch where kCanApplyOne == false).
  auto check_write_noise = [&](auto dp) {
    specific_settings(dp);
    dp.dw_min = 0.01;
    dp.dw_min_std = 0.0;
    dp.dw_min_dtod = 0.0;
    dp.up_down_dtod = 0.0;
    dp.write_noise_std = 5.0; // scaled write noise = 5.0 * 0.01 = 0.05
    dp.w_max = 10.0;
    dp.w_min = -10.0;
    dp.w_max_dtod = 0.0;
    dp.w_min_dtod = 0.0;

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::StochasticCompressed;
    p.up.update_management = false;
    p.up.update_bl_management = false;
    p.up.fixed_BL = true;
    p.up.desired_BL = 2;

    RPUPulsed<num_t> layer(x_size, d_size);
    layer.populateParameter(&p, &dp);
    std::vector<num_t> zeros(N, (num_t)0.0);
    layer.setWeights(zeros.data());
    layer.setLearningRate(0.02);

    RPUCudaPulsed<num_t> culayer(context, layer);
    culayer.setLearningRate(0.02);

    const int m_batch = 4;
    CudaArray<num_t> dev_x(context, x_size * m_batch);
    CudaArray<num_t> dev_d(context, d_size * m_batch);
    dev_x.setConst((num_t)2.0);
    dev_d.setConst((num_t)-2.0);
    context->synchronize();

    culayer.update(dev_x.getData(), dev_d.getData(), false, m_batch);
    context->synchronize();

    std::vector<num_t> w(N);
    culayer.getWeights(w.data());

    double mean = 0.0;
    for (int i = 0; i < N; i++) {
      mean += (double)w[i];
    }
    mean /= N;
    double var = 0.0;
    for (int i = 0; i < N; i++) {
      var += ((double)w[i] - mean) * ((double)w[i] - mean);
    }
    double std_emp = std::sqrt(var / (N - 1));
    EXPECT_NEAR(std_emp, 0.05, 0.005) << dp.getName();
  };

  {
    LinearStepRPUDeviceMetaParameter<num_t> dp;
    dp.ls_decrease_up = 0.0;
    dp.ls_decrease_down = 0.0;
    dp.ls_decrease_up_dtod = 0.0;
    dp.ls_decrease_down_dtod = 0.0;
    check_write_noise(dp);
  }
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    dp.reference_mean = 0.0;
    dp.reference_std = 0.0;
    dp.subtract_symmetry_point = false;
    check_write_noise(dp);
  }
  {
    ExpStepRPUDeviceMetaParameter<num_t> dp;
    check_write_noise(dp);
  }
  {
    PowStepRPUDeviceMetaParameter<num_t> dp;
    dp.ps_gamma_dtod = 0.0;
    dp.ps_gamma_up_down_dtod = 0.0;
    check_write_noise(dp);
  }
  {
    PiecewiseStepRPUDeviceMetaParameter<num_t> dp;
    check_write_noise(dp);
  }
}

// Each reset has to use its own random numbers, although no reset waits for the one before
TEST(RPUDeviceResetTest, ConsecutiveResets) {

  CudaContext context_container{-1, false};
  const int x_size = 32;
  const int d_size = 4096;
  const num_t reset_std = 0.1;

  PulsedMetaParameter<num_t> p;
  ConstantStepRPUDeviceMetaParameter<num_t> dp;
  dp.w_max = 10;
  dp.w_min = -10;
  dp.w_max_dtod = 0.0; // otherwise, some of the bounds are on the other side of zero
  dp.w_min_dtod = 0.0;
  dp.reset = 0.0;
  dp.reset_dtod = 0.0;
  dp.reset_std = reset_std;

  RPUPulsed<num_t> layer(x_size, d_size);
  layer.populateParameter(&p, &dp);
  layer.setWeightsUniformRandom(0.5, 0.6);
  RPUCudaPulsed<num_t> culayer(&context_container, layer);

  for (int i_col = 0; i_col < x_size; i_col++) {
    culayer.resetCols(i_col, 1, 1.0);
  }
  std::vector<num_t> w(x_size * d_size);
  culayer.getWeights(w.data()); // x_size major

  auto covariance = [&](int i_col, int j_col) {
    double sum = 0;
    for (int i = 0; i < d_size; i++) {
      sum += (double)w[i * x_size + i_col] * (double)w[i * x_size + j_col];
    }
    return sum / d_size / (reset_std * reset_std);
  };
  for (int i_col = 0; i_col < x_size; i_col++) {
    EXPECT_NEAR(covariance(i_col, i_col), 1.0, 6 * sqrt(2.0 / d_size));
    for (int j_col = 0; j_col < i_col; j_col++) {
      EXPECT_NEAR(covariance(i_col, j_col), 0.0, 6 * sqrt(1.0 / d_size));
    }
  }
}

// Verify lazy optional CPU/GPU parameter arrays (decay_scale, diffusion_rate, reset_bias),
// user setDeviceParameter -> CUDA propagation, and fast RealWorldRNG determinism/statistics.
TEST(RPUDeviceLazyParamsAndRNGTest, SetGetDeviceParameterPropagationAndLazyDecay) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  const int x_size = 16;
  const int d_size = 12;
  const int size = x_size * d_size;

  // 1. Tile constructed with lifetime=0, diffusion=0, reset=0, write_noise=0 (all optional arrays lazy)
  PulsedMetaParameter<num_t> p;
  ConstantStepRPUDeviceMetaParameter<num_t> dp;
  dp.w_max = 1.0;
  dp.w_min = -1.0;
  dp.w_max_dtod = 0.0;
  dp.w_min_dtod = 0.0;
  dp.dw_min = 0.05;
  dp.dw_min_dtod = 0.0;
  dp.up_down_dtod = 0.0;
  dp.lifetime = 0.0;
  dp.diffusion = 0.0;
  dp.reset = 0.0;
  dp.reset_dtod = 0.0;
  dp.write_noise_std = 0.0;

  RPUPulsed<num_t> cpu_layer(x_size, d_size);
  cpu_layer.populateParameter(&p, &dp);
  std::vector<num_t> w_init(size, (num_t)0.8);
  cpu_layer.setWeights(w_init.data());

  RPUCudaPulsed<num_t> cuda_layer(context, cpu_layer);
  context->synchronize();

  // decayWeights / diffuseWeights with lazy nullptr arrays should be safe no-op (within bounds)
  cpu_layer.decayWeights(false);
  cuda_layer.decayWeights(false);
  cpu_layer.diffuseWeights();
  cuda_layer.diffuseWeights();
  context->synchronize();

  std::vector<num_t> w_cpu(size), w_gpu(size);
  cpu_layer.getWeights(w_cpu.data());
  cuda_layer.getWeights(w_gpu.data());
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w_cpu[i], (num_t)0.8, (num_t)1e-5);
    ASSERT_NEAR(w_gpu[i], (num_t)0.8, (num_t)1e-5);
  }

  // 2. User sets custom decay_scales and reset_bias via setDeviceParameter -> must reach CUDA!
  std::vector<std::string> names;
  cuda_layer.getDeviceParameterNames(names);
  std::vector<std::vector<num_t>> params(names.size(), std::vector<num_t>(size));
  std::vector<num_t *> ptrs(names.size());
  for (size_t k = 0; k < names.size(); k++) {
    ptrs[k] = params[k].data();
  }
  cuda_layer.getDeviceParameter(ptrs);

  int idx_decay = -1, idx_rb = -1, idx_max = -1;
  for (size_t k = 0; k < names.size(); k++) {
    if (names[k] == "decay_scales") {
      idx_decay = (int)k;
    } else if (names[k] == "reset_bias") {
      idx_rb = (int)k;
    } else if (names[k] == "max_bound") {
      idx_max = (int)k;
    }
  }
  ASSERT_GE(idx_decay, 0);
  ASSERT_GE(idx_rb, 0);
  ASSERT_GE(idx_max, 0);

  // Initial defaults from lazy arrays
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(params[idx_decay][i], (num_t)1.0);
    ASSERT_FLOAT_EQ(params[idx_rb][i], (num_t)0.0);
  }

  // Mutate decay_scales to 0.5, reset_bias to 0.2, max_bound to 0.9
  for (int i = 0; i < size; i++) {
    params[idx_decay][i] = (num_t)0.5;
    params[idx_rb][i] = (num_t)0.2;
    params[idx_max][i] = (num_t)0.9;
  }
  cpu_layer.setDeviceParameter(ptrs);
  cuda_layer.setDeviceParameter(ptrs);
  context->synchronize();

  // Verify round-trip readback
  std::vector<std::vector<num_t>> readback(names.size(), std::vector<num_t>(size));
  std::vector<num_t *> rb_ptrs(names.size());
  for (size_t k = 0; k < names.size(); k++) {
    rb_ptrs[k] = readback[k].data();
  }
  cuda_layer.getDeviceParameter(rb_ptrs);
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(readback[idx_decay][i], (num_t)0.5);
    ASSERT_FLOAT_EQ(readback[idx_rb][i], (num_t)0.2);
    ASSERT_FLOAT_EQ(readback[idx_max][i], (num_t)0.9);
  }

  // Verify CUDA decayWeights applies (0.8 - 0.2) * 0.5 + 0.2 = 0.5 and matches CPU
  cpu_layer.decayWeights(false);
  cuda_layer.decayWeights(false);
  context->synchronize();
  cpu_layer.getWeights(w_cpu.data());
  cuda_layer.getWeights(w_gpu.data());
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w_cpu[i], (num_t)0.5, (num_t)1e-5);
    ASSERT_NEAR(w_gpu[i], (num_t)0.5, (num_t)1e-5);
  }

  // Verify RPUCudaPulsed copy constructor AND PulsedRPUDeviceCuda copy constructor (clone)
  // preserve lazy-allocated dev_decay_scale_ and dev_reset_bias_
  RPUCudaPulsed<num_t> cuda_copy(cuda_layer);
  cuda_copy.decayWeights(false);
  context->synchronize();
  std::vector<num_t> w_copy(size);
  cuda_copy.getWeights(w_copy.data());
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w_copy[i], (num_t)0.35, (num_t)1e-5); // (0.5 - 0.2) * 0.5 + 0.2 = 0.35
  }

  auto dev_cuda = AbstractRPUDeviceCuda<num_t>::createFromUnique(context, cpu_layer.getRPUDevice());
  auto dev_cuda_copy = std::unique_ptr<AbstractRPUDeviceCuda<num_t>>(dev_cuda->clone());
  CudaArray<num_t> dev_w_clone(context, size);
  dev_w_clone.setConst((num_t)0.5);
  dev_cuda_copy->decayWeights(dev_w_clone.getData(), false);
  context->synchronize();
  std::vector<num_t> w_clone(size);
  dev_w_clone.copyTo(w_clone);
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w_clone[i], (num_t)0.35, (num_t)1e-5);
  }

  // 3. Reset decay_scales back to 1.0 and reset_bias to 0.0 -> frees lazy arrays cleanly
  for (int i = 0; i < size; i++) {
    params[idx_decay][i] = (num_t)1.0;
    params[idx_rb][i] = (num_t)0.0;
  }
  cuda_layer.setDeviceParameter(ptrs);
  cuda_layer.decayWeights(false);
  context->synchronize();
  cuda_layer.getWeights(w_gpu.data());
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w_gpu[i], (num_t)0.5, (num_t)1e-5);
  }

  // 4. Verify fast RealWorldRNG construction_seed determinism + Gaussian distribution statistics
  SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sbr;
  sbr.w_max = 1.0;
  sbr.w_min = -1.0;
  sbr.w_max_dtod = 0.3;
  sbr.w_min_dtod = 0.3;
  sbr.dw_min = 0.02;
  sbr.dw_min_dtod = 0.3;
  sbr.up_down_dtod = 0.3;
  sbr.subtract_symmetry_point = true;
  sbr.construction_seed = 42;

  const int stat_x = 128, stat_d = 128, stat_n = stat_x * stat_d;
  RPUPulsed<num_t> t1(stat_x, stat_d), t2(stat_x, stat_d);
  t1.populateParameter(&p, &sbr);
  t2.populateParameter(&p, &sbr);

  std::vector<std::string> sbr_names;
  t1.getDeviceParameterNames(sbr_names);
  std::vector<std::vector<num_t>> p1(sbr_names.size(), std::vector<num_t>(stat_n));
  std::vector<std::vector<num_t>> p2(sbr_names.size(), std::vector<num_t>(stat_n));
  std::vector<num_t *> ptr1(sbr_names.size()), ptr2(sbr_names.size());
  for (size_t k = 0; k < sbr_names.size(); k++) {
    ptr1[k] = p1[k].data();
    ptr2[k] = p2[k].data();
  }
  t1.getDeviceParameter(ptr1);
  t2.getDeviceParameter(ptr2);

  for (size_t k = 0; k < sbr_names.size(); k++) {
    for (int i = 0; i < stat_n; i++) {
      ASSERT_FLOAT_EQ(p1[k][i], p2[k][i]) << "seed determinism failed for " << sbr_names[k];
    }
  }

  // Check w_max_bound empirical mean (~1.0) and std (~0.3)
  double sum = 0.0, sum2 = 0.0;
  for (int i = 0; i < stat_n; i++) {
    double v = (double)p1[0][i];
    sum += v;
    sum2 += v * v;
  }
  double mean = sum / stat_n;
  double std_emp = std::sqrt(sum2 / stat_n - mean * mean);
  EXPECT_NEAR(mean, 1.0, 0.03);
  EXPECT_NEAR(std_emp, 0.3, 0.03);
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
