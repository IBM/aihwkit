/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_util.h"
#include "rpu_buffered_transfer_device.h"
#include "rpu_linearstep_device.h"
#include "rpu_pulsed.h"
#include "rpucuda_constantstep_device.h"
#include "rpucuda_pulsed.h"
#include "rpucuda_transfer_device.h"
#include "test_helper.h"
#include "gtest/gtest.h"
#include <chrono>
#include <memory>
#include <random>

#define TOLERANCE 1e-5

namespace {

using namespace RPU;

class RPUDeviceCudaTestFixture : public ::testing::TestWithParam<float> {
public:
  void SetUp() {

    context = &context_container;
    x_size = 5;
    d_size = 3;
    m_batch = 1;
    m_batch_large = 3;

    w_ref = Array_2D_Get<num_t>(d_size, x_size);

    for (int i = 0; i < x_size * d_size; i++) {
      w_ref[0][i] = rw_rng.sampleGauss();
    }

    weights = Array_2D_Get<num_t>(d_size, x_size);
    for (int i = 0; i < d_size * x_size; i++) {
      weights[0][i] = 0;
    }
    rx.resize(x_size * m_batch_large);
    rd.resize(d_size * m_batch_large);

    unsigned int seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(-1.2, 1.2);
    auto urnd = std::bind(udist, generator);

    // just assign some numbers from the weight matrix
    for (int i = 0; i < x_size * m_batch_large; i++)
      rx[i] = (num_t)urnd();

    for (int j = 0; j < d_size * m_batch_large; j++) {
      rd[j] = (num_t)urnd();
    }

    up.pulse_type =
        PulseType::StochasticCompressed; // nodevice would skip the entire transfer mechanism
    up.update_bl_management = false;
    up.update_management = false;
    up.desired_BL = 10;
    up.initialize();

    lifetime = 100;
    dp_cs.dw_min = 0.1;
    dp_cs.dw_min_dtod = 0.0;
    dp_cs.dw_min_std = 0.0;
    dp_cs.up_down_dtod = 0.0;
    dp_cs.w_max = 100;
    dp_cs.w_min = -100;
    dp_cs.w_max_dtod = 0;
    dp_cs.w_min_dtod = 0;
    dp_cs.lifetime = lifetime;

    dp = new TransferRPUDeviceMetaParameter<num_t>(dp_cs, 2);

    dp->gamma = GetParam(); // meaning fully hidden
    dp->transfer_lr = 1;
    dp->transfer_every = x_size;
    dp->n_reads_per_transfer = 1;
    dp->transfer_columns = true;
    dp->units_in_mbatch = false;

    dp->transfer_io.inp_res = -1;
    dp->transfer_io.out_res = -1;
    dp->transfer_io.out_noise = 0.0;

    dp->transfer_up = up;
    dp->transfer_up.pulse_type = PulseType::None; // perfect transfer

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

  CudaContext context_container{-1, false};
  CudaContextPtr context;
  int x_size, d_size, colidx, m_batch, m_batch_large;
  num_t lifetime;
  num_t **weights;
  num_t **w_ref;
  std::vector<num_t> rx, rd, w, w2;
  PulsedUpdateMetaParameter<num_t> up;
  TransferRPUDeviceMetaParameter<num_t> *dp;
  ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
  std::unique_ptr<PulsedWeightUpdater<num_t>> up_pwu;
  std::unique_ptr<CudaArray<num_t>> dev_weights;
  RealWorldRNG<num_t> rw_rng;
  std::unique_ptr<AbstractRPUDevice<num_t>> rpu_device;
  std::unique_ptr<AbstractRPUDeviceCuda<num_t>> rpucuda_device;
};

// define the tests
INSTANTIATE_TEST_SUITE_P(GammaWeightening, RPUDeviceCudaTestFixture, ::testing::Values(0.0, 0.5));

TEST_P(RPUDeviceCudaTestFixture, createDevice) {

  ASSERT_TRUE(dynamic_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device) != nullptr);
}

TEST_P(RPUDeviceCudaTestFixture, onSetWeights) {

  for (int i = 0; i < this->x_size * this->d_size; i++) {
    this->weights[0][i] = w_ref[0][i];
  }
  dev_weights = RPU::make_unique<CudaArray<num_t>>(context, x_size * d_size);
  dev_weights->assignTranspose(weights[0], d_size, x_size);
  context->synchronize();

  if (rpu_device->onSetWeights(this->weights)) {
    rpucuda_device->populateFrom(*rpu_device); // device pars have changed (due to onSetWeights)
  }
  context->synchronize();

  std::vector<num_t> w_vec =
      static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();
  std::vector<num_t> reduce_weightening =
      static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getReduceWeightening();
  int size = this->x_size * this->d_size;
  if (GetParam()) {
    for (int i = 0; i < size; i++) {
      num_t w = this->weights[0][i];
      ASSERT_FLOAT_EQ(w, w_ref[0][i]);
      ASSERT_FLOAT_EQ(w_vec[i], 0);
      ASSERT_FLOAT_EQ(w_vec[i + size], w / reduce_weightening[1]);
    }
  }
  ASSERT_FLOAT_EQ(reduce_weightening[1], 1);
  ASSERT_FLOAT_EQ(reduce_weightening[0], GetParam());
}

TEST_P(RPUDeviceCudaTestFixture, Update) {

  dp->transfer_lr = 0; // no transfer here
  // just newly create from paramerers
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
  // should update all weight values of the hidden weight by -1
  context->synchronize();
  auto w_vec = static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();

  // update only on fast [nothing to transfer for first row]
  int size = this->d_size * this->x_size;
  // hidden weights updated (should be about 1)
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i], (num_t)1.0); // although stochastic, since A,B and BL/dwmin is 1 it
                                           // should actually be exactly one
    s += w_vec[i];
  }
  // std::cout << "Average weight " << s / size << " (Expected is 1.0)" << std::endl;

  // visible  weights  not
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i + size], 0.0);
  }

  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);

  // reduce to weight. Only if gamma is set
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(this->weights[0][i], GetParam());
  }
}

TEST_P(RPUDeviceCudaTestFixture, UpdateAndTransferColumns) {

  CudaArray<num_t> dev_x(context, this->x_size);
  dev_x.setConst(1.0);
  CudaArray<num_t> dev_d(context, this->d_size);
  dev_d.setConst(-1.0);
  context->synchronize();

  if (rpu_device->onSetWeights(this->weights)) {
    rpucuda_device->populateFrom(*rpu_device); // device pars have changed (due to onSetWeights)
  }
  context->synchronize();

  for (int k = 0; k < this->x_size; k++) {
    up_pwu->update(
        dev_x.getDataConst(), dev_d.getDataConst(), dev_weights->getData(), &*rpucuda_device,
        this->up,
        1.0,   // lr
        1,     // batch
        false, // trans
        false);
  }
  // weight values of the hidden weights should be x_size and first
  // col should be transfered once (that is set to x_size also)
  context->synchronize();
  auto w_vec = static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();
  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);

  // update only on fast [nothing to transfer for first row]
  int size = this->d_size * this->x_size;
  // hidden weights updated
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i], (num_t)this->x_size);
    s += w_vec[i];
  }
  // only first col of  weights should be transferred
  // for (int i = 0; i < size; i++) {
  //   std::cout << "[" << i / x_size << "," << i % x_size << "]: " << w_vec[i] << ", "
  //  	      << w_vec[i + size] << ", " << this->weights[0][i] << std::endl;
  // }

  for (int i = 0; i < size; i++) {
    if (GetParam()) {
      ASSERT_FLOAT_EQ(w_vec[i + size], i % x_size ? (num_t)0.0 : (num_t)this->x_size);
    } else {
      ASSERT_FLOAT_EQ(w_vec[i + size], (num_t)0.0); // should not be used
    }
  }

  // reduce to weight.
  std::vector<num_t> rw =
      static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getReduceWeightening();
  // std::cout << "RW: " << rw[0] << "," << rw[1] << std::endl;
  // for (int i = 0; i < size; i++) {
  //   std::cout << "[" << i / x_size << "," << i % x_size << "]: " << w_vec[i] << ", "
  // 	      << w_vec[i + size] << ", " << this->weights[0][i] << std::endl;
  // }

  for (int i = 0; i < size; i++) {
    if (GetParam()) {
      // std::cout << "[" << i / x_size << "," << i % x_size << "]: " << w_vec[i + size] <<
      // std::endl;
      ASSERT_FLOAT_EQ(this->weights[0][i], rw[0] * w_vec[i] + rw[1] * w_vec[i + size]);
    } else {
      ASSERT_FLOAT_EQ(this->weights[0][i], i % x_size ? (num_t)0.0 : (num_t)this->x_size * rw[1]);
    }
  }
}

TEST_P(RPUDeviceCudaTestFixture, UpdateAndTransferRows) {

  dp->transfer_every = d_size;
  dp->transfer_columns = false;
  rpu_device = this->dp->createDeviceUnique(x_size, d_size, &rw_rng);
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

  for (int k = 0; k < d_size; k++) {
    up_pwu->update(
        dev_x.getDataConst(), dev_d.getDataConst(), dev_weights->getData(), &*rpucuda_device,
        this->up,
        1.0,   // lr
        1,     // batch
        false, // trans
        false);
  }
  // weight values of the hidden weights should be d_size and first
  // row should be transfered once thus also d_size
  context->synchronize();
  auto w_vec = static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getHiddenWeights();
  dev_weights->copyTo(weights[0]);
  dev_weights->assignTranspose(weights[0], x_size, d_size);
  dev_weights->copyTo(weights[0]);

  // update only on fast [nothing to transfer for first row]
  int size = this->d_size * this->x_size;
  // hidden weights updated
  num_t s = 0;
  for (int i = 0; i < size; i++) {
    ASSERT_FLOAT_EQ(w_vec[i], (num_t)this->d_size);
    s += w_vec[i];
  }
  // only first row of  weights should be transferred
  // for (int i = 0; i < size; i++) {
  //   std::cout << "[" << i / x_size << "," << i % x_size << "]: " << w_vec[i] << ", "
  //  	      << w_vec[i + size] << ", " << this->weights[0][i] << std::endl;
  // }

  for (int i = 0; i < size; i++) {
    // wvec should be x_size major
    if (GetParam()) {
      ASSERT_FLOAT_EQ(w_vec[i + size], i >= x_size ? (num_t)0.0 : (num_t)this->d_size);
    } else {
      ASSERT_FLOAT_EQ(w_vec[i + size], (num_t)0.0); // should not be used
    }
  }

  // reduce to weight.
  std::vector<num_t> rw =
      static_cast<TransferRPUDeviceCuda<num_t> *>(&*rpucuda_device)->getReduceWeightening();

  for (int i = 0; i < size; i++) {
    if (GetParam()) {
      ASSERT_FLOAT_EQ(this->weights[0][i], rw[0] * w_vec[i] + rw[1] * w_vec[i + size]);
    } else {
      ASSERT_FLOAT_EQ(this->weights[0][i], i >= x_size ? (num_t)0.0 : (num_t)this->d_size * rw[1]);
    }
  }
}

TEST_P(RPUDeviceCudaTestFixture, CUDAvsCPU) {

  PulsedMetaParameter<num_t> p;
  p.up = up;
  p.up.x_res_implicit = 0.01;
  p.up.d_res_implicit = 0.01;
  p.up.pulse_type = PulseType::DeterministicImplicit;

  dp->transfer_up.pulse_type = PulseType::DeterministicImplicit;
  dp->transfer_up.x_res_implicit = 0.01;
  dp->transfer_up.d_res_implicit = 0.01;
  dp->transfer_up.desired_BL = 1;

  dp->transfer_io.is_perfect = true;

  CudaArray<num_t> dev_x(context, x_size * m_batch, rx.data());
  CudaArray<num_t> dev_d(context, d_size * m_batch, rd.data());

  context->synchronize();

  auto *rpu = new RPUPulsed<num_t>(x_size, d_size);
  rpu->populateParameter(&p, dp);
  rpu->setWeights(this->weights[0]);

  rpu->setLearningRate(1.0);
  auto *rpucuda = new RPUCudaPulsed<num_t>(context->getStream(), *rpu);
  rpucuda->setLearningRate(1.0);
  context->synchronize();

  int size = this->d_size * this->x_size;
  // double check whether weights are correct
  w.resize(x_size * d_size);
  rpu->getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda->getWeights(w2.data());

  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w[i], w2[i], 1.0e-4);
  }

  context->synchronize();
  for (int k = 0; k < size; k++) {
    rpu->update(rx.data(), rd.data(), false, m_batch, false, false);
    rpucuda->update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
  }
  // weight values of the hidden weights should be x_size and first
  // col should be transfered once (that is set to dw_min)
  context->synchronize();
  w.resize(x_size * d_size);
  rpu->getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda->getWeights(w2.data());

  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w[i], w2[i], 1.0e-4);
  }
}

TEST_P(RPUDeviceCudaTestFixture, CUDAvsCPURows) {

  PulsedMetaParameter<num_t> p;
  p.up = up;
  p.up.x_res_implicit = 0.01;
  p.up.d_res_implicit = 0.01;
  p.up.pulse_type = PulseType::DeterministicImplicit;

  dp->transfer_columns = false;
  dp->transfer_up.pulse_type = PulseType::DeterministicImplicit;
  dp->transfer_up.x_res_implicit = 0.01;
  dp->transfer_up.d_res_implicit = 0.01;
  dp->transfer_up.desired_BL = 10;

  dp->transfer_io.is_perfect = true;

  CudaArray<num_t> dev_x(context, x_size * m_batch, rx.data());
  CudaArray<num_t> dev_d(context, d_size * m_batch, rd.data());
  context->synchronize();

  auto *rpu = new RPUPulsed<num_t>(x_size, d_size);
  rpu->populateParameter(&p, dp);
  rpu->setWeights(this->weights[0]);
  // rpu->disp();
  // rpu->dispParameter();
  rpu->setLearningRate(1.0);
  auto *rpucuda = new RPUCudaPulsed<num_t>(context->getStream(), *rpu);
  rpucuda->setLearningRate(1.0);
  context->synchronize();
  // rpucuda->disp();
  // rpucuda->dispParameter();

  int size = this->d_size * this->x_size;
  // double check whether weights are correct
  w.resize(x_size * d_size);
  rpu->getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda->getWeights(w2.data());

  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w[i], w2[i], 1.0e-4);
  }

  context->synchronize();
  for (int k = 0; k < size; k++) {
    rpu->update(rx.data(), rd.data(), false, m_batch, false, false);
    rpucuda->update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
  }
  // weight values of the hidden weights should be x_size and first
  // col should be transfered once (that is set to dw_min)
  context->synchronize();
  w.resize(x_size * d_size);
  rpu->getWeights(w.data());
  w2.resize(x_size * d_size);
  rpucuda->getWeights(w2.data());

  // std::cout << "CPU vs CUDA" << std::endl;
  // for (int i = 0; i < size; i++) {
  //   std::cout << "[" << i / x_size << "," << i % x_size << "]: " << w[i] << " vs. " << w2[i] <<
  //     std::endl;
  // }
  for (int i = 0; i < size; i++) {
    ASSERT_NEAR(w[i], w2[i], 1.0e-4);
  }
}

/* Transfers in the middle of a batch. Updating with batches has to result in the same weights as
   updating with one vector after the other, where each transfer is done at the end of a batch. The
   pulses are deterministic here: the probabilities of the pulses for the fast device are either 0
   or 1, and the transfer uses implicit pulses. */
struct BatchTransferCase {
  std::string name;
  float transfer_every;
  bool transfer_columns;
  bool buffered;
  float gamma;
  int n_devices;
  int n_reads_per_transfer;
};

class BatchTransferTest : public ::testing::TestWithParam<BatchTransferCase> {};

TEST_P(BatchTransferTest, BatchMatchesSingleVectors) {
  const auto &p = GetParam();
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;
  const int x_size = 6;
  const int d_size = 9;
  const int BL = 3;

  SoftBoundsRPUDeviceMetaParameter<num_t> dp_sb; // the order of the pulses matters
  dp_sb.dw_min = 0.01;
  dp_sb.dw_min_std = 0.0;
  dp_sb.dw_min_dtod = 0.3;
  dp_sb.up_down_dtod = 0.1;
  dp_sb.w_max = 0.6;
  dp_sb.w_min = -0.6;

  std::unique_ptr<TransferRPUDeviceMetaParameter<num_t>> dp;
  if (p.buffered) {
    dp = RPU::make_unique<BufferedTransferRPUDeviceMetaParameter<num_t>>(dp_sb, p.n_devices);
  } else {
    dp = RPU::make_unique<TransferRPUDeviceMetaParameter<num_t>>(dp_sb, p.n_devices);
  }
  dp->gamma = p.gamma;
  dp->transfer_every = p.transfer_every;
  dp->units_in_mbatch = false;
  dp->transfer_columns = p.transfer_columns;
  dp->n_reads_per_transfer = p.n_reads_per_transfer;
  dp->transfer_lr = 0.3;
  dp->scale_fast_lr = false;
  dp->fast_lr = 4.0 * BL * dp_sb.dw_min; // so that the probabilities are 0 or 1
  dp->transfer_io.is_perfect = true;
  dp->transfer_up.pulse_type = PulseType::DeterministicImplicit;
  dp->transfer_up.desired_BL = 31;
  dp->transfer_up.x_res_implicit = 1.0 / 101;
  dp->transfer_up.d_res_implicit = 1.0 / 101;
  dp->transfer_up.initialize();

  PulsedUpdateMetaParameter<num_t> up;
  up.pulse_type = PulseType::StochasticCompressed;
  up.update_bl_management = false;
  up.update_management = false;
  up.fixed_BL = true;
  up.desired_BL = BL;
  up.initialize();

  RealWorldRNG<num_t> rng{77};
  auto rpu_device = dp->createDeviceUnique(x_size, d_size, &rng);

  // 0: single vectors, 1: batches, 2: batches, but the update stops at each transfer
  const int n_modes = 3;
  std::vector<std::unique_ptr<AbstractRPUDeviceCuda<num_t>>> devices;
  std::vector<std::unique_ptr<PulsedWeightUpdater<num_t>>> pwus;
  std::vector<std::unique_ptr<CudaArray<num_t>>> dev_weights;
  for (int mode = 0; mode < n_modes; mode++) {
    devices.push_back(AbstractRPUDeviceCuda<num_t>::createFromUnique(context, *rpu_device));
    if (mode != 1) {
      dynamic_cast<TransferRPUDeviceCuda<num_t> &>(*devices.back()).disableWeightOutput();
    }
    pwus.push_back(RPU::make_unique<PulsedWeightUpdater<num_t>>(context, x_size, d_size));
    dev_weights.push_back(RPU::make_unique<CudaArray<num_t>>(context, x_size * d_size));
    dev_weights.back()->setConst(0.0);
  }

  std::default_random_engine generator{5};
  std::uniform_int_distribution<int> dist(-1, 1);

  for (int m_batch : {1, 4, 7, 16, 2, 33, 5, 90, 1, 90}) {
    SCOPED_TRACE("m_batch " + std::to_string(m_batch));
    std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
    for (auto &v : x) {
      v = (num_t)dist(generator);
    }
    for (auto &v : d) {
      v = (num_t)dist(generator);
    }
    CudaArray<num_t> dev_x(context, x);
    CudaArray<num_t> dev_d(context, d);
    context->synchronize();

    for (int mode = 0; mode < n_modes; mode++) {
      const int step = mode == 0 ? 1 : m_batch;
      for (int i = 0; i < m_batch; i += step) {
        pwus[mode]->update(
            dev_x.getDataConst() + i * x_size, dev_d.getDataConst() + i * d_size,
            dev_weights[mode]->getData(), &*devices[mode], up, (num_t)1.0, step);
      }
    }
    context->synchronizeDevice();

    std::vector<std::vector<num_t>> w(n_modes), w_hidden(n_modes);
    for (int mode = 0; mode < n_modes; mode++) {
      dev_weights[mode]->copyTo(w[mode]);
      w_hidden[mode] =
          static_cast<TransferRPUDeviceCuda<num_t> &>(*devices[mode]).getHiddenWeights();
    }
    for (int mode = 1; mode < n_modes; mode++) {
      SCOPED_TRACE("mode " + std::to_string(mode));
      ASSERT_EQ(w_hidden[0].size(), w_hidden[mode].size());
      for (size_t i = 0; i < w_hidden[0].size(); i++) {
        ASSERT_NEAR(w_hidden[0][i], w_hidden[mode][i], TOLERANCE) << "hidden weight " << i;
      }
      for (size_t i = 0; i < w[0].size(); i++) {
        ASSERT_NEAR(w[0][i], w[mode][i], TOLERANCE) << "weight " << i;
      }
    }
  }

  // test something: the slow device has changed
  std::vector<num_t> w;
  dev_weights[0]->copyTo(w);
  num_t w_max = 0.0;
  for (auto v : w) {
    w_max = MAX(w_max, (num_t)fabs(v));
  }
  ASSERT_GT(w_max, 0.01);
}

INSTANTIATE_TEST_SUITE_P(
    Cases,
    BatchTransferTest,
    ::testing::Values(
        BatchTransferCase{"Every1", 1, true, false, 0.0, 2, 1},
        BatchTransferCase{"Every5", 5, true, false, 0.0, 2, 1},
        BatchTransferCase{"Every5Rows", 5, false, false, 0.0, 2, 1},
        BatchTransferCase{"Every5Gamma", 5, true, false, 0.5, 2, 1},
        BatchTransferCase{"Every50", 50, true, false, 0.0, 2, 1},
        BatchTransferCase{"Every1Buffered", 1, true, true, 0.0, 2, 1},
        BatchTransferCase{"Every5Buffered", 5, true, true, 0.0, 2, 1},
        BatchTransferCase{"Every5BufferedRows", 5, false, true, 0.0, 2, 1},
        // these always stop at each transfer
        BatchTransferCase{"ThreeDevices", 3, true, false, 0.5, 3, 1},
        BatchTransferCase{"ThreeDevicesBuffered", 3, true, true, 0.0, 3, 1},
        BatchTransferCase{"TwoReads", 5, true, false, 0.0, 2, 2}),
    [](const auto &info) { return info.param.name; });

// Verify TTv1 fused kernelDirectDiagReadWithUM + precomputed one-hot UM matches the unfused
// (readWeightOutputs + UM) path across transfer_columns, is_perfect, zero-WO batches, and wraps.
TEST(TransferFusedDirectReadUMTest, FusedReadUMMatchesUnfused) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;
  CudaContext context_ref_container{-1, false};
  CudaContextPtr context_ref = &context_ref_container;

  // Pre-allocate random states on both contexts so they never reallocate/reseed mid-test.
  const int n_states = MAX(context->getSMCount() * context->maxThreadsPerBlock(), 4096);
  auto *states_fused = context->getRandomStates(n_states);
  auto *states_ref = context_ref->getRandomStates(n_states);

  const int x_size = 10;
  const int d_size = 8;
  const num_t dw_min = 0.01;
  const int BL = 4;

  for (bool transfer_columns : {true, false}) {
    for (bool is_perfect : {true, false}) {
      for (bool implicit_transfer : {true, false}) {
        SCOPED_TRACE(
            "transfer_columns=" + std::to_string(transfer_columns) +
            " is_perfect=" + std::to_string(is_perfect) +
            " implicit_transfer=" + std::to_string(implicit_transfer));

        // Synchronize curand states so fused and unfused paths draw identical stochastic pulses
        // when UM normalizes x_sprob = 1 / x_amax (transfer_columns=false, StochasticCompressed).
        CUDA_CALL(cudaMemcpy(
            states_ref, states_fused, (size_t)n_states * sizeof(curandState_t),
            cudaMemcpyDeviceToDevice));
        context->synchronizeDevice();

        // Use SoftBounds for DeterministicImplicit (tests exact non-saturated UM/UBLM scale & K),
        // and ConstantStep for StochasticCompressed (exercises OneHot BO32 pulse generation).
        SoftBoundsRPUDeviceMetaParameter<num_t> dp_sb;
        dp_sb.dw_min = dw_min;
        dp_sb.dw_min_std = 0.0;
        dp_sb.dw_min_dtod = 0.0;
        dp_sb.up_down_dtod = 0.0;
        dp_sb.w_max = 1.0;
        dp_sb.w_min = -1.0;
        dp_sb.w_max_dtod = 0.0;
        dp_sb.w_min_dtod = 0.0;

        ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
        dp_cs.dw_min = dw_min;
        dp_cs.dw_min_std = 0.0;
        dp_cs.dw_min_dtod = 0.0;
        dp_cs.up_down_dtod = 0.0;
        dp_cs.w_max = 1.0;
        dp_cs.w_min = -1.0;
        dp_cs.w_max_dtod = 0.0;
        dp_cs.w_min_dtod = 0.0;

        TransferRPUDeviceMetaParameter<num_t> dp(
            implicit_transfer ? static_cast<const PulsedRPUDeviceMetaParameterBase<num_t> &>(dp_sb)
                              : static_cast<const PulsedRPUDeviceMetaParameterBase<num_t> &>(dp_cs),
            2);
        dp.gamma = 0.0;
        dp.transfer_every = 5;
        dp.units_in_mbatch = false;
        dp.transfer_columns = transfer_columns;
        dp.n_reads_per_transfer = 1;
        dp.scale_fast_lr = false;
        dp.fast_lr = 16.0 * dw_min; // deterministic pulses on fast device (sprob >= 1.0)
        dp.scale_transfer_lr = false;
        // For implicit_transfer: realistic lr exercising variable K and UM scale.
        // For StochasticCompressed: large lr so d_sprob >> 1 (deterministic on d; on x when
        // transfer_columns=false, UM enforces x_sprob = 1/x_amax so synced RNG matches bit-for-bit).
        dp.transfer_lr = implicit_transfer ? (num_t)0.25 : (num_t)2.0e5 * dw_min;
        dp.transfer_io.is_perfect = is_perfect;
        if (!is_perfect) {
          dp.transfer_io.inp_bound = 0.9;
          dp.transfer_io.inp_res = 1.0 / 127.0;
          dp.transfer_io.inp_asymmetry = 0.05;
          dp.transfer_io.inp_noise = 0.0;
          dp.transfer_io.inp_sto_round = false;
          dp.transfer_io.out_bound = 0.8;
          dp.transfer_io.out_res = 1.0 / 127.0;
          dp.transfer_io.out_asymmetry = -0.05;
          dp.transfer_io.out_noise = 0.0;
          dp.transfer_io.out_sto_round = false;
          dp.transfer_io.out_scale = 0.85;
          dp.transfer_io.noise_management = NoiseManagementType::None;
          dp.transfer_io.bound_management = BoundManagementType::None;
        }
        dp.transfer_up.pulse_type =
            implicit_transfer ? PulseType::DeterministicImplicit : PulseType::StochasticCompressed;
        dp.transfer_up.desired_BL = implicit_transfer ? 20 : BL;
        dp.transfer_up.x_res_implicit = 1.0 / 101.0;
        dp.transfer_up.d_res_implicit = 1.0 / 101.0;
        dp.transfer_up.update_management = true;
        dp.transfer_up.update_bl_management = true;
        dp.transfer_up.initialize();

        PulsedUpdateMetaParameter<num_t> up;
        up.pulse_type = PulseType::StochasticCompressed;
        up.update_management = true;
        up.update_bl_management = true;
        up.desired_BL = BL;
        up.initialize();

        RealWorldRNG<num_t> rng{123};
        auto rpu_device = dp.createDeviceUnique(x_size, d_size, &rng);
        // Reference device keeps weight_output enabled (identical intermediate A snapshots) while
        // forcing tryPreparePrecomputedOneHotUM() to return false (unfused readWeightOutputs + UM).
        TransferRPUDeviceMetaParameter<num_t> dp_ref(dp);
        dp_ref.transfer_up.d_sparsity = true;
        auto rpu_device_ref = dp_ref.createDeviceUnique(x_size, d_size, &rng);

        auto dev_fused = AbstractRPUDeviceCuda<num_t>::createFromUnique(context, *rpu_device);
        auto dev_ref = AbstractRPUDeviceCuda<num_t>::createFromUnique(context_ref, *rpu_device_ref);

        PulsedWeightUpdater<num_t> pwu_fused(context, x_size, d_size);
        PulsedWeightUpdater<num_t> pwu_ref(context_ref, x_size, d_size);
        CudaArray<num_t> w_fused(context, x_size * d_size);
        CudaArray<num_t> w_ref(context_ref, x_size * d_size);
        w_fused.setConst(0.0);
        w_ref.setConst(0.0);

        std::default_random_engine gen{777};
        std::uniform_int_distribution<int> idist(-1, 1);

        // Include zero-WO batches (2, 2), partial-wrap (10, 25), and full/multi-wrap (40 or 75).
        // For stochastic transfer_columns=false, cap at n_vec <= d_size (40 -> 8) so OneHot stays
        // the sole kernel and tuneUpdate cannot pick a different out_trans layout on one context.
        const std::vector<int> batches = (!implicit_transfer && !transfer_columns)
                                             ? std::vector<int>{2, 2, 10, 1, 25, 3, 40}
                                             : std::vector<int>{2, 2, 10, 1, 25, 3, 75};
        int step_idx = 0;
        for (int m_batch : batches) {
          std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
          for (auto &v : x) {
            v = (num_t)idist(gen);
          }
          for (auto &v : d) {
            v = (num_t)idist(gen);
          }
          CudaArray<num_t> dev_x(context, x);
          CudaArray<num_t> dev_d(context, d);
          CudaArray<num_t> dev_x_ref(context_ref, x);
          CudaArray<num_t> dev_d_ref(context_ref, d);
          context->synchronize();
          context_ref->synchronize();

          pwu_fused.update(
              dev_x.getDataConst(), dev_d.getDataConst(), w_fused.getData(), &*dev_fused, up,
              (num_t)1.0, m_batch);
          pwu_ref.update(
              dev_x_ref.getDataConst(), dev_d_ref.getDataConst(), w_ref.getData(), &*dev_ref, up,
              (num_t)1.0, m_batch);
          context->synchronize();
          context_ref->synchronize();

          std::vector<num_t> hv_fused, hv_ref, wv_fused, wv_ref;
          w_fused.copyTo(wv_fused);
          w_ref.copyTo(wv_ref);
          hv_fused = static_cast<TransferRPUDeviceCuda<num_t> &>(*dev_fused).getHiddenWeights();
          hv_ref = static_cast<TransferRPUDeviceCuda<num_t> &>(*dev_ref).getHiddenWeights();
          ASSERT_EQ(hv_fused.size(), hv_ref.size());

          for (size_t i = 0; i < hv_fused.size(); i++) {
            ASSERT_NEAR(hv_fused[i], hv_ref[i], TOLERANCE)
                << "hidden mismatch at step=" << step_idx << " m_batch=" << m_batch << " idx=" << i;
          }
          for (size_t i = 0; i < wv_fused.size(); i++) {
            ASSERT_NEAR(wv_fused[i], wv_ref[i], TOLERANCE)
                << "weight mismatch at step=" << step_idx << " m_batch=" << m_batch << " idx=" << i;
          }
          step_idx++;
        }

        std::vector<num_t> wv_fused;
        w_fused.copyTo(wv_fused);
        double abs_sum = 0.0;
        for (size_t i = 0; i < wv_fused.size(); i++) {
          abs_sum += std::fabs((double)wv_fused[i]);
        }
        ASSERT_GT(abs_sum, 0.0);
      }
    }
  }

  // Also smoke-test full UM + UBLM + non-zero out_noise through fused kernelDirectDiagReadWithUM
  for (bool transfer_columns : {true, false}) {
    SoftBoundsRPUDeviceMetaParameter<num_t> dp_sb;
    dp_sb.dw_min = dw_min;
    dp_sb.dw_min_std = 0.1;

    TransferRPUDeviceMetaParameter<num_t> dp(dp_sb, 2);
    dp.gamma = 0.0;
    dp.transfer_every = 5;
    dp.transfer_columns = transfer_columns;
    dp.transfer_io.is_perfect = false;
    dp.transfer_io.out_noise = 0.02;
    dp.transfer_io.out_res = 1.0 / 127.0;
    dp.transfer_io.out_sto_round = true;
    dp.transfer_up.pulse_type = PulseType::StochasticCompressed;
    dp.transfer_up.desired_BL = 10;
    dp.transfer_up.update_management = true;
    dp.transfer_up.update_bl_management = true;
    dp.transfer_up.initialize();

    PulsedMetaParameter<num_t> p;
    p.up.pulse_type = PulseType::StochasticCompressed;
    p.up.desired_BL = 10;
    p.up.update_management = true;
    p.up.update_bl_management = true;

    std::vector<num_t> w_init(x_size * d_size, (num_t)0.0);
    RPUPulsed<num_t> rpu(x_size, d_size);
    rpu.populateParameter(&p, &dp);
    rpu.setWeights(w_init.data());
    rpu.setLearningRate(0.2);

    RPUCudaPulsed<num_t> rpucuda(context, rpu);
    rpucuda.setLearningRate(0.2);

    std::default_random_engine gen{888};
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {2, 2, 12, 65, 4}) {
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

// Verify zero-alloc implicit one-hot transfer_vecs_ (non-CWO readOneHot/writeOneHot path with
// multi-read wraparound) AND custom user-defined non-identity setTransferVecs() match CPU.
TEST(TransferOneHotZeroAllocTest, DefaultZeroAllocAndCustomTransferVecsMatchCPU) {
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  const int x_size = 7;
  const int d_size = 5;
  const num_t dw_min = 0.02;

  SoftBoundsRPUDeviceMetaParameter<num_t> dp_sb;
  dp_sb.dw_min = dw_min;
  dp_sb.dw_min_std = 0.0;
  dp_sb.dw_min_dtod = 0.0;
  dp_sb.up_down_dtod = 0.0;
  dp_sb.w_max = 1.0;
  dp_sb.w_min = -1.0;
  dp_sb.w_max_dtod = 0.0;
  dp_sb.w_min_dtod = 0.0;

  PulsedUpdateMetaParameter<num_t> up;
  up.pulse_type = PulseType::DeterministicImplicit;
  up.desired_BL = 20;
  up.x_res_implicit = 1.0 / 101.0;
  up.d_res_implicit = 1.0 / 101.0;
  up.update_management = true;
  up.update_bl_management = true;
  up.initialize();

  for (bool buffered : {false, true}) {
    for (bool transfer_columns : {true, false}) {
      for (bool custom_vecs : {false, true}) {
        for (bool is_perfect : {true, false}) {
          SCOPED_TRACE(
              "buffered=" + std::to_string(buffered) +
              " transfer_columns=" + std::to_string(transfer_columns) +
              " custom_vecs=" + std::to_string(custom_vecs) +
              " is_perfect=" + std::to_string(is_perfect));

          std::unique_ptr<TransferRPUDeviceMetaParameter<num_t>> dp;
          if (buffered) {
            auto bdp = RPU::make_unique<BufferedTransferRPUDeviceMetaParameter<num_t>>(dp_sb, 2);
            bdp->thres_scale = 0.5;
            bdp->momentum = 0.25;
            dp = std::move(bdp);
          } else {
            dp = RPU::make_unique<TransferRPUDeviceMetaParameter<num_t>>(dp_sb, 2);
          }
          dp->gamma = 0.0;
          dp->transfer_every = 2;
          dp->units_in_mbatch = false;
          dp->transfer_columns = transfer_columns;
          // n_reads_per_transfer = 3 disables CWO so CUDA exercises transfer() -> readOneHot /
          // writeOneHot (and wraparound since 7 % 3 != 0 and 5 % 3 != 0).
          dp->n_reads_per_transfer = 3;
          dp->scale_fast_lr = false;
          dp->fast_lr = 0.1;
          dp->scale_transfer_lr = false;
          dp->transfer_lr = 0.35;
          dp->transfer_io.is_perfect = is_perfect;
          if (!is_perfect) {
            dp->transfer_io.inp_bound = 1.0;
            dp->transfer_io.inp_res = 1.0 / 127.0;
            dp->transfer_io.inp_noise = 0.0;
            dp->transfer_io.inp_sto_round = false;
            dp->transfer_io.out_bound = 0.9;
            dp->transfer_io.out_res = 1.0 / 127.0;
            dp->transfer_io.out_noise = 0.0;
            dp->transfer_io.out_sto_round = false;
            dp->transfer_io.out_scale = 0.9;
            dp->transfer_io.noise_management = NoiseManagementType::None;
            dp->transfer_io.bound_management = BoundManagementType::None;
          }
          dp->transfer_up = up;

          RealWorldRNG<num_t> rng{321};
          auto rpu_dev_base = dp->createDeviceUnique(x_size, d_size, &rng);
          auto &rpu_dev = static_cast<TransferRPUDevice<num_t> &>(*rpu_dev_base);

          const int in_size = transfer_columns ? x_size : d_size;
          if (custom_vecs) {
            // Reversed-permutation + 0.5 off-diagonal non-identity transfer matrix
            std::vector<num_t> custom((size_t)in_size * in_size, (num_t)0.0);
            for (int r = 0; r < in_size; r++) {
              custom[(size_t)r * in_size + (in_size - 1 - r)] = (num_t)0.8;
              custom[(size_t)r * in_size + r] = (num_t)0.2;
            }
            rpu_dev.setTransferVecs(custom.data());
            ASSERT_FALSE(rpu_dev.hasOneHotTransferVecs());
            ASSERT_TRUE(rpu_dev.hasAllocatedTransferVecs());
          } else {
            ASSERT_TRUE(rpu_dev.hasOneHotTransferVecs());
            ASSERT_FALSE(rpu_dev.hasAllocatedTransferVecs());
          }

          num_t **w_cpu = Array_2D_Get<num_t>(d_size, x_size);
          std::fill_n(w_cpu[0], x_size * d_size, (num_t)0.0);
          rpu_dev.onSetWeights(w_cpu);

          auto cuda_dev_base = AbstractRPUDeviceCuda<num_t>::createFromUnique(context, rpu_dev);
          auto &cuda_dev = static_cast<TransferRPUDeviceCuda<num_t> &>(*cuda_dev_base);
          ASSERT_EQ(cuda_dev.hasOneHotTransferVecs(), !custom_vecs);
          ASSERT_EQ(cuda_dev.hasAllocatedTransferVecs(), custom_vecs);

          // Compare CPU and CUDA trajectories over multiple updates with wraparound.
          PulsedRPUWeightUpdater<num_t> cpu_pwu(x_size, d_size, std::make_shared<RNG<num_t>>(0));
          cpu_pwu.setUpPar(up);
          PulsedWeightUpdater<num_t> gpu_pwu(context, x_size, d_size);

          CudaArray<num_t> w_gpu(context, x_size * d_size);
          w_gpu.setConst((num_t)0.0);

          std::default_random_engine gen{555};
          std::uniform_real_distribution<float> dist(-0.9f, 0.9f);
          // Match transfer_every = 2 so DeterministicImplicit (non-chunked on CUDA) transfers at
          // identical boundaries to CPU across 12 steps (36 slices -> multiple wraparounds).
          const int m_batch = 2;
          for (int step = 0; step < 12; step++) {
            std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
            for (auto &v : x) {
              v = (num_t)dist(gen);
            }
            for (auto &v : d) {
              v = (num_t)dist(gen);
            }
            for (int b = 0; b < m_batch; b++) {
              cpu_pwu.updateVectorWithDevice(
                  w_cpu, x.data() + b * x_size, 1, d.data() + b * d_size, 1, (num_t)0.5, m_batch,
                  &rpu_dev);
            }
            CudaArray<num_t> dev_x(context, x);
            CudaArray<num_t> dev_d(context, d);
            context->synchronize();
            gpu_pwu.update(
                dev_x.getDataConst(), dev_d.getDataConst(), w_gpu.getData(), &cuda_dev, up,
                (num_t)0.5, m_batch);
            context->synchronize();
          }

          std::vector<num_t> w_gpu_host(x_size * d_size);
          w_gpu.copyTo(w_gpu_host);
          double abs_sum = 0.0;
          for (int idx = 0; idx < x_size * d_size; idx++) {
            const int d_i = idx / x_size;
            const int x_i = idx % x_size;
            // w_gpu is d-major (x_i * d_size + d_i); w_cpu is x-major (d_i * x_size + x_i)
            const num_t gval = w_gpu_host[x_i * d_size + d_i];
            const num_t cval = w_cpu[d_i][x_i];
            ASSERT_NEAR(gval, cval, (num_t)1e-4) << "idx=" << idx;
            abs_sum += std::fabs((double)gval);
          }
          ASSERT_GT(abs_sum, 0.0);
          Array_2D_Free<num_t>(w_cpu);
        }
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
