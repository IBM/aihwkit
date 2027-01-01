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

TYPED_TEST_CASE(RPUDeviceTestFixture, MetaPar);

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

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
