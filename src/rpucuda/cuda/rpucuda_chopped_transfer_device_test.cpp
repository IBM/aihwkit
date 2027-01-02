/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_util.h"
#include "rpu_pulsed.h"
#include "rpu_linearstep_device.h"
#include "rpucuda_chopped_transfer_device.h"
#include "rpucuda_constantstep_device.h"
#include "rpucuda_pulsed.h"
#include "test_helper.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <random>

#define TOLERANCE 1e-5

namespace {

using namespace RPU;

class RPUDeviceCudaTestFixture : public ::testing::TestWithParam<int> {
public:
  void SetUp() {
    x_size = 4;
    d_size = 5;
    m_batch = 6;
    context = &context_container;

    w_ref = Array_2D_Get<num_t>(d_size, x_size);

    for (int i = 0; i < x_size * d_size; i++) {
      w_ref[0][i] = rw_rng.sampleGauss();
    }

    weights = Array_2D_Get<num_t>(d_size, x_size);
    for (int i = 0; i < d_size * x_size; i++) {
      weights[0][i] = 0;
    }

    up.pulse_type =
        PulseType::StochasticCompressed; // nodevice would skip the entire transfer mechanism
    up.update_bl_management = false;
    up.update_management = false;
    up.desired_BL = 10;
    up.initialize();

    dp_cs.dw_min = 0.1;
    dp_cs.dw_min_dtod = 0.0;
    dp_cs.dw_min_std = 0.0;
    dp_cs.up_down_dtod = 0.0;
    dp_cs.w_max = 1000;
    dp_cs.w_min = -1000;
    dp_cs.w_max_dtod = 0;
    dp_cs.w_min_dtod = 0;
    dp_cs.lifetime = 0.0;

    dp = new ChoppedTransferRPUDeviceMetaParameter<num_t>(dp_cs, 2);

    dp->gamma = 0.0;
    dp->thres_scale = (num_t)1.0 / dp_cs.dw_min;
    dp->transfer_columns = GetParam() / 2;
    dp->transfer_every = dp->transfer_columns ? d_size : x_size;
    dp->n_reads_per_transfer = 1;
    dp->units_in_mbatch = false;
    dp->forget_buffer = true;
    dp->transfer_io.inp_res = -1.0;
    dp->transfer_io.out_res = -1.0;
    dp->transfer_io.out_noise = 0.0;

    dp->transfer_up = up;
    dp->transfer_up.pulse_type = PulseType::StochasticCompressed;
    dp->transfer_up.update_bl_management = false;
    dp->transfer_up.update_management = false;
    dp->transfer_up.fixed_BL = true;
    dp->transfer_up.desired_BL = 1; // to force exactly one pulse if x*d!=0
    dp->step = 1.0;                 // step to accumulate on next device. Since
                                    // BL=1, LR=1, UM=0, and UBLM=0 it should always
                                    // be (+/-)dw_min
    dp->transfer_lr = 1.0;
    dp->scale_transfer_lr = false; // do not scale with current_lr
    dp->random_selection = false;
    dp->in_chop_random = false;
    dp->in_chop_prob = 0;
    dp->transfer_flexible_insize = GetParam() % 2;
    dp->transfer_max_vec_chunk_size = 100;

    rx.resize(x_size * m_batch);
    rd.resize(d_size * m_batch);

    unsigned int seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(-1.2, 1.2);
    auto urnd = std::bind(udist, generator);

    for (int i = 0; i < x_size * m_batch; i++) {
      rx[i] = (num_t)urnd();
    }

    for (int j = 0; j < d_size * m_batch; j++) {
      rd[j] = (num_t)urnd();
    }

    up_pwu = RPU::make_unique<PulsedWeightUpdater<num_t>>(context, x_size, d_size);

    rpu_device = this->dp->createDeviceUnique(x_size, d_size, &rw_rng);
    rpucuda_device = AbstractRPUDeviceCuda<num_t>::createFromUnique(context, *rpu_device);

    dev_weights = RPU::make_unique<CudaArray<num_t>>(context, x_size * d_size);
    dev_weights->assignTranspose(weights[0], d_size, x_size);
    context->synchronize();
  };

  void TearDown() {
    Array_2D_Free<num_t>(weights);
    Array_2D_Free<num_t>(w_ref);
    delete dp;
  };

  int x_size, d_size, colidx, m_batch;
  num_t lifetime;
  num_t **weights;
  num_t **w_ref;
  std::vector<num_t> rx, rd, d, x, w, w2;
  PulsedUpdateMetaParameter<num_t> up;
  ChoppedTransferRPUDeviceMetaParameter<num_t> *dp;
  ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
  std::unique_ptr<PulsedWeightUpdater<num_t>> up_pwu;
  std::unique_ptr<CudaArray<num_t>> dev_weights;

  CudaContext context_container{-1, false};
  CudaContextPtr context;
  RealWorldRNG<num_t> rw_rng;
  std::unique_ptr<AbstractRPUDevice<num_t>> rpu_device;
  std::unique_ptr<AbstractRPUDeviceCuda<num_t>> rpucuda_device;
};

// define the tests
INSTANTIATE_TEST_SUITE_P(RowColumn, RPUDeviceCudaTestFixture, ::testing::Values(0, 1, 2, 3));

TEST_P(RPUDeviceCudaTestFixture, createDevice) {

  ASSERT_TRUE(dynamic_cast<ChoppedTransferRPUDeviceCuda<num_t> *>(&*rpucuda_device) != nullptr);
}

TEST_P(RPUDeviceCudaTestFixture, Update) {

  dp->thres_scale = (num_t)1.0 / dp_cs.dw_min;
  dp->transfer_lr = 0; // no transfer here
  // just newly create from parameters
  rpu_device = dp->createDeviceUnique(this->x_size, this->d_size, &this->rw_rng);
  rpucuda_device = AbstractRPUDeviceCuda<num_t>::createFromUnique(context, *rpu_device);

  CudaArray<num_t> dev_x(context, this->x_size);
  dev_x.setConst(1.0);
  CudaArray<num_t> dev_d(context, this->d_size);
  dev_d.setConst(-1.0);
  context->synchronize();

  if (rpu_device->onSetWeights(this->weights)) {
    rpucuda_device->populateFrom(*rpu_device); // device pars have changed (due to onSetWeights)
  }
  context->synchronize();

  up_pwu->update(
      dev_x.getDataConst(), dev_d.getDataConst(), dev_weights->getData(), &*rpucuda_device,
      this->up,
      1.0,   // lr
      1,     // batch
      false, // trans
      false);
  // should update all weight values of the hidden weight by -0.1 (current dw_min)
  context->synchronize();
  auto w_vec =
      static_cast<ChoppedTransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();

  // update only on fast [nothing to transfer for first row]
  int size = this->d_size * this->x_size;
  // hidden weights updated (should be about 1)
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i], (num_t)1.0); // although stochastic, since A,B and BL/dwmin is 1 it
                                           // should actually be exactly one
    s += w_vec[i];
  }
  DEBUG_OUT("Average weight " << s / size << " (Expected is 0.1)");

  // visible  weights  not
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i + size], 0.0);
  }

  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);

  // reduce to weight. Only if gamma is set
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(this->weights[0][i], 0.0);
  }
}

TEST_P(RPUDeviceCudaTestFixture, UpdateAndTransfer) {

  CudaArray<num_t> dev_x(context, this->x_size);
  dev_x.setConst(1.0);
  CudaArray<num_t> dev_d(context, this->d_size);
  dev_d.setConst(-1.0);
  context->synchronize();

  if (rpu_device->onSetWeights(this->weights)) {
    rpucuda_device->populateFrom(*rpu_device); // device pars have changed (due to onSetWeights)
  }
  context->synchronize();
  int max_size = (dp->transfer_columns ? this->d_size : this->x_size);

  for (int k = 0; k < max_size; k++) {
    up_pwu->update(
        dev_x.getDataConst(), dev_d.getDataConst(), dev_weights->getData(), &*rpucuda_device,
        this->up,
        1.0,   // lr
        1,     // batch
        false, // trans
        false);
  }
  // weight values of the hidden weights should be x_size and first
  // col should be transfered once (that is set to dw_min)
  context->synchronize();
  auto w_vec =
      static_cast<ChoppedTransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();

  DEBUG_CALL(dev_weights->printMatrixValues(this->d_size));
  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);

  int size = this->d_size * this->x_size;

  DEBUG_CALL(for (int k = 0; k < 3; k++) {
    switch (k) {
    case 0:
      std::cout << " A " << k << ":" << std::endl;
      break;
    case 1:
      std::cout << " C " << k << ":" << std::endl;
      break;
    case 2:
      std::cout << " Buffer " << k << ":" << std::endl;
      break;
    }
    for (int i_x = 0; i_x < x_size; i_x++) {
      for (int i_d = 0; i_d < d_size; i_d++) {
        int i = i_x + x_size * i_d + k * size;

        if (k == 1) {
          std::cout << "\t" << weights[0][i - size];
        } else {
          std::cout << "\t" << w_vec[i];
        }
      }
      std::cout << std::endl;
    }
    std::cout << std::endl;
  });

  // update only on fast [nothing to transfer for first row]
  // hidden weights updated
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i], max_size);
    s += w_vec[i];
  }
  // only first col of  weights should be transferred

  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i + size], 0.0); // should not be used
  }

  // reduce to weight.
  std::vector<num_t> rw =
      static_cast<ChoppedTransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getReduceWeightening();

  // always fully hidden this not A in C
  for (int i = 0; i < size; i++) {
    DEBUG_OUT("[" << i / x_size << "," << i % x_size << "]: " << this->weights[0][i])
    if (dp->transfer_columns) {
      ASSERT_FLOAT_EQ(this->weights[0][i], i % x_size ? (num_t)0.0 : dp_cs.dw_min * rw[1]);
    } else {
      ASSERT_FLOAT_EQ(this->weights[0][i], i >= x_size ? (num_t)0.0 : dp_cs.dw_min * rw[1]);
    }
  }
}

TEST_P(RPUDeviceCudaTestFixture, UpdateAndTransferBatch) {

  int max_size = this->x_size * this->d_size;

  // cuda
  CudaArray<num_t> dev_x(context, this->x_size * max_size);
  dev_x.setConst(1.0);
  CudaArray<num_t> dev_d(context, this->d_size * max_size);
  dev_d.setConst(-1.0);
  context->synchronize();

  if (rpu_device->onSetWeights(this->weights)) {
    rpucuda_device->populateFrom(*rpu_device); // device pars have changed (due to onSetWeights)
  }
  context->synchronize();

  up_pwu->update(
      dev_x.getDataConst(), dev_d.getDataConst(), dev_weights->getData(), &*rpucuda_device,
      this->up,
      1.0,      // lr
      max_size, // batch
      false,    // trans
      false);

  // weight values of the hidden weights should be x_size and all
  // weights should be transfered exactly once (that is set to dw_min)
  context->synchronize();
  auto w_vec =
      static_cast<ChoppedTransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();
  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);
  context->synchronize();

  // update only on fast [nothing to transfer for first row]
  int size = this->d_size * this->x_size;
  // hidden weights updated
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    DEBUG_OUT("[" << i / x_size << "," << i % x_size << "]: " << w_vec[i]);
    ASSERT_TRUE(w_vec[i] != 0);
    s += w_vec[i];
  }
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i + size], 0.0); // should not be used
  }

  // reduce to weight.
  std::vector<num_t> rw =
      static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getReduceWeightening();

  // always fully hidden this not A in C
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(this->weights[0][i], dp_cs.dw_min * rw[1]);
  }
}

TEST_P(RPUDeviceCudaTestFixture, CUDAvsCPU) {

  PulsedMetaParameter<num_t> p;
  p.up = up;
  // CPU and GPU might round values exactly in the middle differently. Thus avoid that
  // x * d * BL is halfway between two pulse numbers (as it would be for a resolution of 0.1)
  p.up.x_res_implicit = 1.0 / 11;
  p.up.d_res_implicit = 1.0 / 11;
  p.up.desired_BL = 100;
  p.up.update_bl_management = true;
  p.up.update_management = true;
  p.up.pulse_type = PulseType::DeterministicImplicit;

  dp->in_chop_prob = 1;
  dp->out_chop_prob = 0;
  dp->in_chop_random = true;
  dp->transfer_up.desired_BL = 1;
  dp->transfer_up.pulse_type = PulseType::None;

  dp->transfer_io.is_perfect = true;
  // the fast weights are multiples of dw_min, thus the threshold should not be one
  dp->buffer_granularity = 0.7;

  CudaArray<num_t> dev_x(context, x_size * m_batch, this->rx.data());
  CudaArray<num_t> dev_d(context, d_size * m_batch, this->rd.data());
  context->synchronize();

  RPUPulsed<num_t> rpu(x_size, d_size);
  rpu.populateParameter(&p, dp);
  rpu.setWeights(this->weights[0]);
  rpu.setLearningRate(1.0);

  RPUCudaPulsed<num_t> rpucuda(context->getStream(), rpu);
  rpucuda.setLearningRate(1.0);
  context->synchronize();

  int size = this->d_size * this->x_size;
  // double check whether weights are correct
  w.resize(x_size * d_size);
  rpu.getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda.getWeights(w2.data());

  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w[i], w2[i], 1.0e-5);
  }

  context->synchronize();
  for (int k = 0; k < this->d_size * this->x_size; k++) {
    rpu.update(rx.data(), rd.data(), false, m_batch, false, false);
    rpucuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
  }

  context->synchronize();
  w.resize(x_size * d_size);
  rpu.getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda.getWeights(w2.data());

  DEBUG_OUT("CUDA vs. CPU:");
  for (int i = 0; i < size; i++) {
    DEBUG_OUT("[" << i / x_size << "," << i % x_size << "]: " << w2[i] << " \tvs. \t" << w[i]);
    EXPECT_NEAR(w[i], w2[i], 1e-4); // dw_min is 0.1
  }
}

TEST(ChoppedTransferModesTest, BO64ChopperModesZeroWOBatchesAndAutoScale) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  const int x_size = 12;
  const int d_size = 9;
  const num_t dw_min = 0.01;
  const int BL = 4;

  // Part 1: Deterministic BO64 + UBLM matching CPU across chop_mode 0 (no chop) and
  // chop_mode 1 (periodic in_chop, out_chop_prob == 0), both column/row modes, with
  // transfer_every = 17 so several consecutive batches produce n_wo == 0 interleaved with n_wo > 0.
  for (bool transfer_columns : {true, false}) {
    for (num_t in_chop_prob : {(num_t)0.0, (num_t)0.5}) {
      SCOPED_TRACE(
          "transfer_columns=" + std::to_string(transfer_columns) +
          " in_chop_prob=" + std::to_string((double)in_chop_prob));

      SoftBoundsRPUDeviceMetaParameter<num_t> dp_sb;
      dp_sb.dw_min = dw_min;
      dp_sb.dw_min_dtod = 0.0;
      dp_sb.dw_min_std = 0.0;
      dp_sb.up_down_dtod = 0.0;
      dp_sb.w_max = 1.0;
      dp_sb.w_min = -1.0;
      dp_sb.w_max_dtod = 0.0;
      dp_sb.w_min_dtod = 0.0;

      ChoppedTransferRPUDeviceMetaParameter<num_t> dp(dp_sb, 2);
      dp.gamma = 0.0;
      dp.transfer_columns = transfer_columns;
      dp.transfer_every = 17;
      dp.units_in_mbatch = false;
      dp.in_chop_prob = in_chop_prob;
      dp.in_chop_random = false;
      dp.out_chop_prob = 0.0;
      dp.auto_scale = false;
      dp.scale_fast_lr = false;
      dp.fast_lr = 16.0 * dw_min; // with ublm=true, um=false, BL=4 -> sprob=2.0 (deterministic)
      dp.transfer_lr = 0.5;
      dp.scale_transfer_lr = false;
      dp.buffer_granularity = 0.7;
      dp.transfer_io.is_perfect = true;
      dp.transfer_up.pulse_type = PulseType::None;
      dp.transfer_up.desired_BL = 1;

      PulsedMetaParameter<num_t> p;
      p.up.pulse_type = PulseType::StochasticCompressed;
      p.up.desired_BL = BL;
      p.up.update_management = false;
      p.up.update_bl_management = true;

      std::vector<num_t> w_init(x_size * d_size, (num_t)0.0);
      RPUPulsed<num_t> rpu(x_size, d_size);
      rpu.populateParameter(&p, &dp);
      rpu.setWeights(w_init.data());
      rpu.setLearningRate(1.0);

      RPUCudaPulsed<num_t> rpucuda(context, rpu);
      rpucuda.setLearningRate(1.0);
      context->synchronize();

      std::default_random_engine gen{101};
      std::uniform_int_distribution<int> idist(-1, 1);

      for (int m_batch : {3, 5, 7, 1, 2, 20, 4, 35, 6, 18}) {
        std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
        for (int b = 0; b < m_batch; b++) {
          // Include an occasional all-zero vector to exercise variable K in UBLM BO64.
          const bool zero_vec = (b == 1);
          for (int i = 0; i < x_size; i++) {
            x[b * x_size + i] = zero_vec ? (num_t)0.0 : (num_t)idist(gen);
          }
          for (int j = 0; j < d_size; j++) {
            d[b * d_size + j] = zero_vec ? (num_t)0.0 : (num_t)idist(gen);
          }
        }
        CudaArray<num_t> dev_x(context, x);
        CudaArray<num_t> dev_d(context, d);
        context->synchronize();

        rpu.update(x.data(), d.data(), false, m_batch, false, false);
        rpucuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
        context->synchronize();
      }

      std::vector<num_t> w_cpu(x_size * d_size), w_gpu(x_size * d_size);
      rpu.getWeights(w_cpu.data());
      rpucuda.getWeights(w_gpu.data());
      context->synchronize();

      double abs_sum = 0.0;
      for (int i = 0; i < x_size * d_size; i++) {
        ASSERT_NEAR(w_cpu[i], w_gpu[i], 1e-4) << "mismatch at weight " << i;
        abs_sum += std::fabs((double)w_gpu[i]);
      }
      ASSERT_GT(abs_sum, 0.0);
    }
  }

  // Part 2: Early startAutoScale + d_sparsity exact EMA and determinism check on CUDA across
  // mixed n_wo==0 / n_wo>0 batches. (Note: CPU auto_scale updates per sample inside
  // initUpdateCycle, whereas CUDA updates once per batch in startAutoScale/finishAutoScale.)
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
    dp_cs.dw_min = 0.05;
    dp_cs.dw_min_dtod = 0.0;
    dp_cs.dw_min_std = 0.0;
    dp_cs.up_down_dtod = 0.0;
    dp_cs.w_max = 10.0;
    dp_cs.w_min = -10.0;
    dp_cs.w_max_dtod = 0.0;
    dp_cs.w_min_dtod = 0.0;

    ChoppedTransferRPUDeviceMetaParameter<num_t> dp(dp_cs, 2);
    dp.gamma = 0.0;
    dp.transfer_columns = true;
    dp.transfer_every = 11;
    dp.units_in_mbatch = false;
    dp.in_chop_prob = 0.5;
    dp.in_chop_random = false;
    dp.out_chop_prob = 0.0;
    dp.auto_scale = true;
    dp.fast_lr = 0.5;
    dp.scale_fast_lr = false;
    dp.transfer_lr = 0.5;
    dp.scale_transfer_lr = false;
    dp.buffer_granularity = 0.7;
    dp.transfer_io.is_perfect = true;
    dp.transfer_up.pulse_type = PulseType::None;
    dp.transfer_up.desired_BL = 1;

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::DeterministicImplicit;
    p.up.x_res_implicit = 1.0 / 101.0;
    p.up.d_res_implicit = 1.0 / 101.0;
    p.up.desired_BL = 20;
    p.up.update_management = true;
    p.up.update_bl_management = true;
    p.up.d_sparsity = true;

    std::vector<num_t> w_init(x_size * d_size, (num_t)0.0);
    RPUPulsed<num_t> rpu(x_size, d_size);
    rpu.populateParameter(&p, &dp);
    rpu.setWeights(w_init.data());
    rpu.setLearningRate(0.2);

    RPUCudaPulsed<num_t> rpucuda1(context, rpu);
    RPUCudaPulsed<num_t> rpucuda2(context, rpu);
    rpucuda1.setLearningRate(0.2);
    rpucuda2.setLearningRate(0.2);
    context->synchronize();

    num_t ref_mx = (num_t)0.0;
    num_t ref_md = (num_t)0.0;
    std::default_random_engine gen{202};
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {3, 4, 15, 2, 24, 5, 19}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      num_t sum_x_max = (num_t)0.0;
      num_t sum_d_max = (num_t)0.0;
      for (int b = 0; b < m_batch; b++) {
        num_t xm = (num_t)0.0;
        for (int i = 0; i < x_size; i++) {
          xm = std::max(xm, (num_t)std::fabs((double)x[b * x_size + i]));
        }
        num_t dm = (num_t)0.0;
        for (int j = 0; j < d_size; j++) {
          dm = std::max(dm, (num_t)std::fabs((double)d[b * d_size + j]));
        }
        sum_x_max += xm;
        sum_d_max += dm;
      }
      dp.updateAutoScale(ref_mx, sum_x_max / (num_t)m_batch, 1);
      dp.updateAutoScale(ref_md, sum_d_max / (num_t)m_batch, 1);

      CudaArray<num_t> dev_x(context, x);
      CudaArray<num_t> dev_d(context, d);
      context->synchronize();

      rpucuda1.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
      rpucuda2.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
      context->synchronize();
    }

    RPU::state_t extra;
    rpucuda1.dumpExtra(extra, "t");
    ASSERT_TRUE(extra.count("t.rpucuda_device.m_x") > 0);
    ASSERT_TRUE(extra.count("t.rpucuda_device.m_d") > 0);
    ASSERT_TRUE(extra.count("t.rpucuda_device.d_sparsity") > 0);
    ASSERT_NEAR(extra["t.rpucuda_device.m_x"][0], (double)ref_mx, 1e-5);
    ASSERT_NEAR(extra["t.rpucuda_device.m_d"][0], (double)ref_md, 1e-5);
    ASSERT_GT(extra["t.rpucuda_device.d_sparsity"][0], 0.0);
    ASSERT_LE(extra["t.rpucuda_device.d_sparsity"][0], 1.0);

    std::vector<num_t> w1(x_size * d_size), w2(x_size * d_size);
    rpucuda1.getWeights(w1.data());
    rpucuda2.getWeights(w2.data());
    context->synchronize();

    double abs_sum = 0.0;
    for (int i = 0; i < x_size * d_size; i++) {
      ASSERT_FLOAT_EQ(w1[i], w2[i]) << "auto_scale determinism mismatch at weight " << i;
      abs_sum += std::fabs((double)w1[i]);
    }
    ASSERT_GT(abs_sum, 0.0);
  }

  // Part 3: BO64 + UBLM stress test for random in_chop (chop_mode 1) and full chop (chop_mode 2)
  // with zero-WO batches interleaved.
  for (num_t out_chop_prob : {(num_t)0.0, (num_t)0.5}) {
    ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
    dp_cs.dw_min = 0.02;
    dp_cs.dw_min_std = 0.1;
    dp_cs.w_max = 2.0;
    dp_cs.w_min = -2.0;

    ChoppedTransferRPUDeviceMetaParameter<num_t> dp(dp_cs, 2);
    dp.gamma = 0.0;
    dp.transfer_columns = true;
    dp.transfer_every = 13;
    dp.in_chop_prob = 0.3;
    dp.in_chop_random = true;
    dp.out_chop_prob = out_chop_prob;
    dp.auto_scale = true;
    dp.transfer_io.is_perfect = false;
    dp.transfer_io.out_noise = 0.01;
    dp.transfer_up.pulse_type = PulseType::StochasticCompressed;
    dp.transfer_up.update_management = true;
    dp.transfer_up.update_bl_management = true;
    dp.transfer_up.desired_BL = 5;

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::StochasticCompressed;
    p.up.update_management = true;
    p.up.update_bl_management = true;
    p.up.desired_BL = 10;

    std::vector<num_t> w_init(x_size * d_size, (num_t)0.0);
    RPUPulsed<num_t> rpu(x_size, d_size);
    rpu.populateParameter(&p, &dp);
    rpu.setWeights(w_init.data());
    rpu.setLearningRate(0.2);

    RPUCudaPulsed<num_t> rpucuda(context, rpu);
    rpucuda.setLearningRate(0.2);

    std::default_random_engine gen{303};
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {2, 4, 5, 25, 3, 40, 1, 30}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      CudaArray<num_t> dev_x(context, x);
      CudaArray<num_t> dev_d(context, d);
      context->synchronize();
      rpucuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
      context->synchronize();
    }

    std::vector<num_t> w_gpu(x_size * d_size);
    rpucuda.getWeights(w_gpu.data());
    double abs_sum = 0.0;
    for (auto v : w_gpu) {
      ASSERT_TRUE(std::isfinite((double)v));
      abs_sum += std::fabs((double)v);
    }
    ASSERT_GT(abs_sum, 0.0);
  }
}

// Verify gamma > 0 (W = gamma*(c_d⊗c_x)*A + C) matches CPU across non-square shapes,
// transfer_columns in {true, false}, active chopper flips, and zero-WO batches (n_wo == 0).
TEST(ChoppedTransferModesTest, GammaPositiveChopperCorrectionAndZeroWOBatch) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  const int x_size = 7;
  const int d_size = 5;
  const int size = x_size * d_size;

  for (bool transfer_columns : {true, false}) {
    SCOPED_TRACE("transfer_columns=" + std::to_string(transfer_columns));

    ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
    dp_cs.dw_min = 0.05;
    dp_cs.dw_min_dtod = 0.0;
    dp_cs.dw_min_std = 0.0;
    dp_cs.up_down_dtod = 0.0;
    dp_cs.w_max = 10.0;
    dp_cs.w_min = -10.0;
    dp_cs.w_max_dtod = 0.0;
    dp_cs.w_min_dtod = 0.0;

    ChoppedTransferRPUDeviceMetaParameter<num_t> dp(dp_cs, 2);
    dp.gamma = 0.25;
    dp.transfer_columns = transfer_columns;
    dp.transfer_every = 11;
    dp.units_in_mbatch = false;
    // Use in_chop_prob = 1.0, in_chop_random = true (matching RPUDeviceCudaTestFixture::CUDAvsCPU)
    // so both CPU and CUDA flip every transferred column/row on every transfer (periodic
    // in_chop_random=false has a pre-existing 1-cycle phase offset between CPU and CUDA).
    dp.in_chop_prob = 1.0;
    dp.in_chop_random = true;
    dp.out_chop_prob = 0.0;
    dp.auto_scale = false;
    dp.fast_lr = 0.5;
    dp.scale_fast_lr = false;
    dp.transfer_lr = 0.5;
    dp.scale_transfer_lr = false;
    dp.buffer_granularity = 0.7;
    dp.transfer_io.is_perfect = true;
    dp.transfer_up.pulse_type = PulseType::None;
    dp.transfer_up.desired_BL = 1;

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::DeterministicImplicit;
    p.up.x_res_implicit = 1.0 / 101.0;
    p.up.d_res_implicit = 1.0 / 101.0;
    p.up.desired_BL = 20;
    p.up.update_management = true;
    p.up.update_bl_management = true;

    std::vector<num_t> w_init(size, (num_t)0.0);
    RPUPulsed<num_t> rpu(x_size, d_size);
    rpu.populateParameter(&p, &dp);
    rpu.setWeights(w_init.data());
    rpu.setLearningRate(0.2);

    RPUCudaPulsed<num_t> rpucuda(context, rpu);
    rpucuda.setLearningRate(0.2);
    context->synchronize();

    std::default_random_engine gen{505};
    std::uniform_real_distribution<float> udist(-0.9f, 0.9f);

    // Check W after every batch, including consecutive zero-WO batches (3, 4) and multi-WO batches.
    int step = 0;
    for (int m_batch : {3, 4, 5, 15, 2, 20, 3}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      CudaArray<num_t> dev_x(context, x);
      CudaArray<num_t> dev_d(context, d);
      context->synchronize();

      rpu.update(x.data(), d.data(), false, m_batch, false, false);
      rpucuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
      context->synchronize();

      std::vector<num_t> w_cpu(size), w_gpu(size);
      rpu.getWeights(w_cpu.data());
      rpucuda.getWeights(w_gpu.data());
      context->synchronize();

      double abs_sum = 0.0;
      for (int i = 0; i < size; i++) {
        ASSERT_NEAR(w_cpu[i], w_gpu[i], 1e-4)
            << "W mismatch at step " << step << " (m_batch=" << m_batch << ") idx=" << i;
        abs_sum += std::fabs((double)w_gpu[i]);
      }
      ASSERT_GT(abs_sum, 0.0) << "W stayed zero at step " << step;
      step++;
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
