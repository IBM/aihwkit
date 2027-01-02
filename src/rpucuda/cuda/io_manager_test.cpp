/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda.h"
#include "cuda_util.h"
#include "forward_backward_pass.h"
#include "io_manager.h"
#include "noise_manager.h"
#include "rng.h"
#include "rpucuda_pulsed.h"
#include "utility_functions.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <random>

#define TOLERANCE 1e-5

namespace {

using namespace RPU;

int discretize(
    num_t *vq,
    num_t *v,
    int size,
    num_t bound,
    num_t resolution,
    bool noise_management,
    num_t bm_scale,
    num_t post_scale) {

  int exceeds_bound = 0;
  num_t scale_value = bm_scale;
  num_t bound_upper = bound;
  num_t bound_lower = -bound;

  if (noise_management)
    scale_value *= Find_Absolute_Max(v, size);

  for (int i = 0; i < size; i++) {

    num_t x;
    x = v[i];

    x /= scale_value;

    if ((x > bound_upper) || (x < bound_lower)) {
      exceeds_bound++;
    }

    x = (x > bound_upper) ? bound_upper : x;
    x = (x < bound_lower) ? bound_lower : x;

    if (resolution > (num_t)0.0) {
      x /= resolution;
      x = (num_t)RPU_ROUNDFUNF(x);
      x *= resolution;
    }
    vq[i] = x * post_scale;
  }

  return exceeds_bound;
}

void transpose(num_t *x_trans, num_t *x, int size, int m_batch) {

  for (int i = 0; i < size; i++) {
    for (int j = 0; j < m_batch; j++) {
      x_trans[j + i * m_batch] = x[i + j * size];
    }
  }
}

class IOManagerTestFixture : public ::testing::TestWithParam<bool> {
public:
  void SetUp() {

    x_size = 530;
    d_size = 490;
    m_batch = 100;

    context = &context_container;
    iom = RPU::make_unique<InputOutputManager<num_t>>(context, x_size, d_size);

    num_t bound = 0.8;
    num_t res = 0.01;

    io.inp_bound = bound;
    io.out_bound = bound;
    io.inp_res = res;
    io.out_res = res;
    io.out_noise = 0;
    io.inp_sto_round = false;
    io.max_bm_factor = 100000;

    rx = new num_t[x_size * m_batch];
    x1 = new num_t[x_size * m_batch];
    x2 = new num_t[x_size * m_batch];
    rd = new num_t[d_size * m_batch];
    rx_trans = new num_t[x_size * m_batch];
    rd_trans = new num_t[d_size * m_batch];

    rx_res = new num_t[x_size * m_batch];
    rd_res = new num_t[d_size * m_batch];

    rxq = new num_t[x_size * m_batch];
    rdq = new num_t[d_size * m_batch];
    rxq_trans = new num_t[x_size * m_batch];
    rdq_trans = new num_t[d_size * m_batch];

    W = new num_t[x_size * d_size];

    unsigned int seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(-1.2, 1.2);
    auto urnd = std::bind(udist, generator);

    // just assign some numbers from the weigt matrix
    for (int i = 0; i < x_size * m_batch; i++)
      rx[i] = (num_t)urnd();

    for (int j = 0; j < d_size * m_batch; j++) {
      rd[j] = (num_t)urnd();
    }

    std::uniform_real_distribution<float> udist2(-0.2, 1.2);
    auto urnd2 = std::bind(udist2, generator);
    for (int j = 0; j < d_size * x_size; j++) {
      W[j] = (num_t)urnd2();
    }

    transpose(rd_trans, rd, d_size, m_batch);
    transpose(rx_trans, rx, x_size, m_batch);

    curx = RPU::make_unique<CudaArray<num_t>>(context, x_size * m_batch, rx);
    curd = RPU::make_unique<CudaArray<num_t>>(context, d_size * m_batch, rd);

    curx_trans = RPU::make_unique<CudaArray<num_t>>(context, x_size * m_batch, rx_trans);
    curd_trans = RPU::make_unique<CudaArray<num_t>>(context, d_size * m_batch, rd_trans);

    dev_W = RPU::make_unique<CudaArray<num_t>>(context, d_size * x_size, W);
  }

  void TearDown() {
    delete[] rx;
    delete[] x1;
    delete[] x2;
    delete[] rd;
    delete[] rxq;
    delete[] rdq;

    delete[] rx_res;
    delete[] rd_res;

    delete[] W;
  }
  CudaContext context_container{-1, false};
  CudaContextPtr context;

  int x_size;
  int d_size;
  int m_batch;
  std::unique_ptr<InputOutputManager<num_t>> iom;
  std::unique_ptr<CudaArray<num_t>> curx, curx_trans;
  std::unique_ptr<CudaArray<num_t>> curd, curd_trans, dev_W;

  IOMetaParameter<num_t> io;
  num_t *rx, *x1, *x2, *rd, *rx_trans, *rd_trans;
  num_t *rxq, *rdq, *rxq_trans, *rdq_trans;
  num_t *rx_res, *rd_res, *W;
};

INSTANTIATE_TEST_SUITE_P(NoiseManagement, IOManagerTestFixture, ::testing::Bool());

TEST_P(IOManagerTestFixture, InputManagement) {

  CUDA_TIMING_INIT;

  // make reference
  discretize(rxq, rx, x_size, io.inp_bound, io.inp_res, GetParam(), 1.0, 1.0);
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;
  iom->initWithInput(curx->getDataConst(), io, x_size, 1, false);

  CUDA_TIMING_START((this->context));
  iom->applyToInput(curx->getDataConst());
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IM [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IM [no NM]");
  }

  iom->copyTempArrayToHost(rx_res);

  iom->releaseBuffer();
  // SR and noise is off

  for (int i = 0; i < x_size; i++) {
    ASSERT_FLOAT_EQ(rxq[i], rx_res[i]);
  }
  CUDA_TIMING_DESTROY;
}
TEST_P(IOManagerTestFixture, InputManagementBatch) {

  CUDA_TIMING_INIT;

  // make reference
  for (int i = 0; i < m_batch * x_size; i += x_size) {
    discretize(rxq + i, rx + i, x_size, io.inp_bound, io.inp_res, GetParam(), 1.0, 1.0);
  }
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;
  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, false);

  CUDA_TIMING_START((this->context));
  iom->applyToInput(curx->getDataConst());
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IM Batched [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IM Batched [no NM]");
  }

  iom->copyTempArrayToHost(rx_res);

  for (int i = 0; i < x_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rxq[i], rx_res[i]);
  }

  // trans
  transpose(rxq_trans, rxq, x_size, m_batch);
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;
  iom->initWithInput(curx_trans->getDataConst(), io, x_size, m_batch, true);

  CUDA_TIMING_START((this->context));
  iom->applyToInput(curx_trans->getDataConst());
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IM Batched Trans [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IM Batched Trans [no NM]");
  }

  iom->copyTempArrayToHost(rx_res);
  iom->releaseBuffer();
  for (int i = 0; i < x_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rxq_trans[i], rx_res[i]);
  }
  CUDA_TIMING_DESTROY;
}

TEST_P(IOManagerTestFixture, OutputManagement) {

  CUDA_TIMING_INIT;

  // make reference
  num_t scale_value = 1.0;
  if (GetParam())
    scale_value = Find_Absolute_Max(rx, x_size);

  discretize(rdq, rd, d_size, io.out_bound, io.out_res, false, 1.0, scale_value);

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;

  iom->initWithInput(curx->getDataConst(), io, x_size, 1, false);
  iom->applyToInput(curx->getDataConst()); // sets the scale values

  CUDA_TIMING_START((this->context));
  iom->applyToOutputInPlace(curd->getData(), false);
  iom->releaseBuffer();
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "OM [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "OM [no NM]");
  }

  curd->copyTo(rd_res);

  for (int i = 0; i < d_size; i++) {
    ASSERT_FLOAT_EQ(rdq[i], rd_res[i]);
  }
  CUDA_TIMING_DESTROY;
}

TEST_P(IOManagerTestFixture, OutputManagementBatch) {

  // make reference
  num_t scale_value = 1.0;
  for (int i = 0; i < m_batch; i++) {
    if (GetParam()) {
      scale_value = Find_Absolute_Max(rx + i * x_size, x_size);
    }
    discretize(
        rdq + i * d_size, rd + i * d_size, d_size, io.out_bound, io.out_res, false, 1.0,
        scale_value);
  }
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;

  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, false);
  iom->applyToInput(curx->getDataConst()); // sets the scale values
  CUDA_TIMING_INIT;

  CUDA_TIMING_START((this->context));
  iom->applyToOutputInPlace(curd->getData(), false);
  iom->releaseBuffer();

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "OM Batched [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "OM Batched [no NM]");
  }
  context->synchronize();

  curd->copyTo(rd_res);

  for (int i = 0; i < d_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rdq[i], rd_res[i]);
  }
  // trans
  transpose(rdq_trans, rdq, d_size, m_batch);
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::None;
  iom->initWithInput(curx_trans->getDataConst(), io, x_size, m_batch, true);
  iom->applyToInput(curx_trans->getDataConst()); // sets the scale values

  CUDA_TIMING_START((this->context));
  iom->applyToOutputInPlace(curd_trans->getData(), true);
  iom->releaseBuffer();
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "OM Batched Trans [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "OM Batched Trans [no NM]");
  }
  context->synchronize();
  curd_trans->copyTo(rd_res);

  for (int i = 0; i < d_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rdq_trans[i], rd_res[i]);
  }

  CUDA_TIMING_DESTROY;
}

// define the tests
TEST_P(IOManagerTestFixture, InputBoundManagementBatch) {

  CUDA_TIMING_INIT;

  CudaArray<num_t> cubu(context, d_size * m_batch);
  cubu.setConst((num_t)2.0 * io.out_bound);
  context->synchronize();

  // make reference
  for (int i = 0; i < m_batch * x_size; i += x_size) {
    discretize(rxq + i, rx + i, x_size, io.inp_bound, io.inp_res, GetParam(), 2.0, 1.0);
  }
  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;

  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, false);
  iom->applyToInput(curx->getDataConst()); // first round

  bool success = iom->applyToOutputInPlace(cubu.getData(), false); // first round
  ASSERT_EQ(success, false);

  CUDA_TIMING_START((this->context));
  iom->applyToInput(curx->getDataConst()); // second round (2.0 scaling)

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IBM Batched [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IBM Batched [no NM]");
  }

  iom->copyTempArrayToHost(rx_res);
  iom->releaseBuffer();

  for (int i = 0; i < x_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rxq[i], rx_res[i]);
  }

  // trans
  cubu.setConst((num_t)2.0 * io.out_bound);
  context->synchronize();

  transpose(rxq_trans, rxq, x_size, m_batch);

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;
  iom->initWithInput(curx_trans->getDataConst(), io, x_size, m_batch, true);
  iom->applyToInput(curx_trans->getDataConst());             // first round
  success = iom->applyToOutputInPlace(cubu.getData(), true); // first round
  ASSERT_EQ(success, false);

  CUDA_TIMING_START((this->context));
  iom->applyToInput(curx_trans->getDataConst()); // second round
  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IBM Batched Trans [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IBM Batched Trans [no NM]");
  }

  iom->copyTempArrayToHost(rx_res);
  iom->releaseBuffer();

  for (int i = 0; i < x_size * m_batch; i++) {
    ASSERT_FLOAT_EQ(rxq_trans[i], rx_res[i]);
  }
  CUDA_TIMING_DESTROY;
}

// define the tests
TEST_P(IOManagerTestFixture, OutputBoundManagementBatch) {

  CUDA_TIMING_INIT;
  io.out_bound = 2.0;

  int *exceeding = new int[m_batch];
  int selected = MIN(3, m_batch - 1); // batch selected to cross threshold

  rd[selected * d_size] = 3.0;
  curd->assign(rd);
  context->synchronize();

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;
  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, false);
  iom->applyToInput(curx->getDataConst());

  CUDA_TIMING_START((this->context));
  bool success = iom->applyToOutputInPlace(curd->getData(), false); // first round

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "OBM Batched [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "OBM Batched [no NM]");
  }

  ASSERT_EQ(success, false);
  iom->copyExceededArrayToHost(exceeding);
  if (m_batch > 1) {
    for (int i = 0; i < m_batch; i++) {
      if (i == selected) {
        ASSERT_EQ(exceeding[i], 1);
      } else {
        ASSERT_EQ(exceeding[i], 0);
      }
    }
  }
  iom->releaseBuffer();

  // trans
  transpose(rd_trans, rd, d_size, m_batch);
  curd_trans->assign(rd_trans);

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;

  iom->initWithInput(curx_trans->getDataConst(), io, x_size, m_batch, true);
  iom->applyToInput(curx_trans->getDataConst());

  CUDA_TIMING_START((this->context));
  success = iom->applyToOutputInPlace(curd_trans->getData(), true); // first round

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "OBM Batched Trans [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "OBM Batched Trans [no NM]");
  }

  ASSERT_EQ(success, false);
  iom->copyExceededArrayToHost(exceeding);
  iom->releaseBuffer();

  if (m_batch > 1) {
    for (int i = 0; i < m_batch; i++) {
      if (i == selected) {
        ASSERT_EQ(exceeding[i], 1);
      } else {
        ASSERT_EQ(exceeding[i], 0);
      }
    }
  }
}

TEST_P(IOManagerTestFixture, InputOutputBoundManagementBatch) {

  CUDA_TIMING_INIT;
  io.inp_res = -1;
  io.out_res = -1;
  io.inp_bound = 1.0;
  io.out_bound = 0.2;
  io.inp_sto_round = false;

  auto D_buffer = CudaArray<num_t>(this->context, d_size * m_batch);

  // ASSERT_EQ(d_size==x_size,true); // otherwise simplification below will fail

  for (int i = 0; i < x_size * m_batch; i++) {
    rx[i] = (float)i / (x_size * m_batch) * 2.2 - 1.1;
  };
  rx[1] = 100;

  curx->assign(rx);

  context->synchronize();

  // first make reference
  bool x_trans = false;
  RPU::math::gemm<num_t>(
      context,
      false, // d_trans
      x_trans, d_size,
      m_batch, // M
      x_size,  // K
      (num_t)1.0, dev_W->getData(),
      d_size, // col major
      curx->getDataConst(), (x_trans) ? m_batch : x_size, (num_t)0.0, D_buffer.getData(), d_size);

  D_buffer.copyTo(rd_res);

  CUDA_TIMING_START((this->context));

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;

  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, false);

  bool success = false;
  num_t *temp_x = iom->getInBuffer();
  num_t *temp_d = iom->getOutBuffer();

  while (!success) {
    iom->applyToInput(curx->getDataConst());
    const int m_part = iom->getMBatch(); // only the vectors that exceeded the bound are repeated

    x_trans = false;
    RPU::math::gemm<num_t>(
        context,
        false, // d_trans
        x_trans, d_size,
        m_part, // M
        x_size, // K
        (num_t)1.0, dev_W->getData(),
        d_size, // col major
        temp_x, (x_trans) ? m_part : x_size, (num_t)0.0, temp_d, d_size);

    success = iom->applyToOutput(curd->getData(), false); // first round
  }

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IBM + OBM Batched [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IBM + OBM Batched [no NM]");
  }

  iom->releaseBuffer();
  curd->copyTo(rd);
  for (int i = 0; i < d_size * m_batch; i++) {

    ASSERT_NEAR(rd_res[i], rd[i], 1e-3);
  }

  // trans
  transpose(rx_trans, rx, x_size, m_batch);
  curx->assign(rx_trans);
  context->synchronize();

  io.noise_management = GetParam() ? NoiseManagementType::AbsMax : NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;

  iom->initWithInput(curx->getDataConst(), io, x_size, m_batch, true);
  temp_x = iom->getInBuffer();
  temp_d = iom->getOutBuffer();

  CUDA_TIMING_START((this->context));
  success = false;
  while (!success) {
    iom->applyToInput(curx->getDataConst());
    const int m_part = iom->getMBatch();

    x_trans = true;
    RPU::math::gemm<num_t>(
        context, !x_trans, true, m_part, d_size, x_size, (num_t)1.0, temp_x,
        (x_trans) ? m_part : x_size, dev_W->getData(), d_size, (num_t)0.0, temp_d, m_part);

    success = iom->applyToOutput(curd->getData(), true); // first round
  }

  if (GetParam()) {
    CUDA_TIMING_STOP((this->context), "IBM + OBM Batched Trans [NM]");
  } else {
    CUDA_TIMING_STOP((this->context), "IBM + OBM Batched Trans [no NM]");
  }
  iom->releaseBuffer();

  curd->copyTo(rd);
  transpose(rd_trans, rd_res, d_size, m_batch);
  for (int i = 0; i < d_size * m_batch; i++) {
    ASSERT_NEAR(rd_trans[i], rd[i], 1e-3);
  }
}

// The asymmetry is applied to the output before the noise is added, as on the CPU. It thus has no
// effect on the noise, if the output is 0.
TEST_P(IOManagerTestFixture, OutputNoiseWithAsymmetry) {
  const num_t noise = 0.1;
  io.out_noise = noise;
  io.out_asymmetry = 0.5;
  io.out_bound = 10.0;
  io.out_res = -1;
  io.inp_res = -1;
  io.noise_management = NoiseManagementType::None;
  io.bound_management = GetParam() ? BoundManagementType::Iterative : BoundManagementType::None;
  const int n_repeats = 100;

  for (int m_b : {1, m_batch}) {
    for (bool trans : {false, true}) {
      const int size = d_size * m_b;
      const int n_rounds = m_b == 1 ? n_repeats : 1;
      double sum = 0.0, square = 0.0;
      for (int i_round = 0; i_round < n_rounds; i_round++) {
        curd->setConst((num_t)0.0);
        iom->initWithInput(curx->getDataConst(), io, x_size, m_b, trans);
        iom->applyToInput(curx->getDataConst());
        ASSERT_TRUE(iom->applyToOutputInPlace(curd->getData(), trans));
        iom->releaseBuffer();
        context->synchronize();
        curd->copyTo(rd_res);
        for (int i = 0; i < size; i++) {
          sum += (double)rd_res[i];
          square += (double)rd_res[i] * (double)rd_res[i];
        }
      }
      const double n = (double)size * n_rounds;
      const double mean = sum / n;
      const double std_dev = std::sqrt(square / n - mean * mean);
      // the other order gives a mean of -0.2 * noise and 0.79 * noise for the standard deviation
      EXPECT_NEAR(mean, 0.0, 6.0 * noise / std::sqrt(n)) << "m_batch " << m_b << " trans " << trans;
      EXPECT_NEAR(std_dev, noise, 6.0 * noise / std::sqrt(2.0 * n))
          << "m_batch " << m_b << " trans " << trans;
    }
  }
}

// Values below the negative bound are only ignored if bm_test_negative_bound is not set.
TEST_P(IOManagerTestFixture, BoundManagementNegativeBound) {
  io.noise_management = NoiseManagementType::None;
  io.bound_management = BoundManagementType::Iterative;
  io.bm_test_negative_bound = GetParam();

  for (int m_b : {1, m_batch}) {
    for (bool trans : {false, true}) {
      for (bool positive : {false, true}) {
        curd->setConst((num_t)(positive ? 2.0 : -2.0) * io.out_bound);
        context->synchronize();
        iom->initWithInput(curx->getDataConst(), io, x_size, m_b, trans);
        iom->applyToInput(curx->getDataConst());
        const bool success = iom->applyToOutputInPlace(curd->getData(), trans);
        iom->releaseBuffer();
        EXPECT_EQ(success, !positive && !GetParam())
            << "m_batch " << m_b << " trans " << trans << " positive " << positive;
      }
    }
  }
}

// The scales and the input are computed in one kernel if the scale is the absolute maximum. Checks
// it for sizes around the number of threads for each vector, and with all features that need the
// scales, against the reference.
TEST(InputManagementAbsMaxTest, SizesAndBatches) {
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const num_t bound = 0.8;
  const num_t out_bound = 1.0;
  const int out_size = 7;

  std::default_random_engine generator{2468};
  std::uniform_real_distribution<float> udist(-1.5f, 1.5f);

  for (int size : {1, 32, 33, 100, 513, 1100}) {
    InputOutputManager<num_t> iom(c, size, out_size);

    for (int m_batch : {17, 1, 300, 2}) {
      std::vector<num_t> x(size * m_batch), x_trans(size * m_batch);
      std::vector<num_t> out(out_size * m_batch, (num_t)0.5);
      for (int b = 0; b < m_batch; b++) {
        const float scale = b % 7 == 4 ? 0.0f : 1.0f; // some are all zero
        for (int i = 0; i < size; i++) {
          x[i + b * size] = (num_t)(scale * udist(generator));
        }
      }
      transpose(x_trans.data(), x.data(), size, m_batch);
      // only one vector exceeds the bounds in the first round
      const int b_exceeded = m_batch / 2;
      out[out_size * b_exceeded + out_size - 1] = (num_t)1.5;

      CudaArray<num_t> dev_x(c, x), dev_x_trans(c, x_trans), dev_out(c, out), dev_result(c, out);
      c->synchronize();

      for (const bool trans : {false, true}) {
        for (const bool with_bm : {false, true}) {
          for (const num_t nm_thres : {(num_t)0.0, (num_t)0.9}) {
            const std::string name = "size " + std::to_string(size) + " batch " +
                                     std::to_string(m_batch) + (trans ? " trans" : "") +
                                     (with_bm ? " bm" : "") + (nm_thres > 0 ? " thres" : "");

            IOMetaParameter<num_t> io;
            io.noise_management = NoiseManagementType::AbsMax;
            io.nm_thres = nm_thres;
            io.bound_management =
                with_bm ? BoundManagementType::Iterative : BoundManagementType::None;
            io.inp_bound = bound;
            io.inp_res = (num_t)(1.0 / 127.0);
            io.inp_sto_round = false;
            io.inp_noise = (num_t)0.0;
            io.out_bound = out_bound;
            io.out_res = (num_t)-1.0;
            io.out_noise = (num_t)0.0;
            io.out_sto_round = false;
            io.max_bm_factor = 1000;
            io.max_bm_res = (num_t)0.25;

            auto check_input = [&](const num_t factor, const int only_batch) {
              std::vector<num_t> got(size * m_batch);
              iom.copyTempArrayToHost(got.data());
              if (only_batch >= 0) { // the others are not repeated
                ASSERT_EQ(iom.getMBatch(), 1) << name;
              }
              for (int b = 0; b < m_batch; b++) {
                if (only_batch >= 0 && b != only_batch) {
                  continue;
                }
                const int n_got = iom.getMBatch();
                const int b_got = only_batch >= 0 ? 0 : b;
                num_t scale = Find_Absolute_Max<num_t>(x.data() + b * size, size);
                if (nm_thres > (num_t)0.0 && scale > nm_thres) {
                  scale = nm_thres;
                }
                scale = scale > (num_t)0.0 ? scale * factor : (num_t)1.0;
                for (int i = 0; i < size; i++) {
                  num_t v = x[i + b * size] / scale;
                  // could be rounded differently
                  const num_t r = v / io.inp_res;
                  const num_t tol =
                      fabsf(fabsf(r - roundf(r)) - 0.5f) < 1e-3f ? io.inp_res * 1.01f : 1e-5f;
                  v = io.inp_res * (num_t)RPU_ROUNDFUNF(r);
                  v = MIN(MAX(v, -bound), bound);
                  ASSERT_NEAR(v, got[trans ? b_got + i * n_got : i + b_got * size], tol)
                      << name << " vector " << b << " value " << i;
                }
              }
            };

            const num_t *input = trans ? dev_x_trans.getDataConst() : dev_x.getDataConst();
            iom.initWithInput(input, io, size, m_batch, trans);
            iom.applyToInput(input);
            check_input((num_t)1.0, -1);

            if (with_bm && x[b_exceeded * size] != (num_t)0.0) {
              // the vector beyond the bounds is done again with twice the scale
              ASSERT_FALSE(iom.applyToOutputInPlace(dev_out.getData(), false)) << name;
              iom.applyToInput(input);
              check_input((num_t)2.0, b_exceeded);
              std::vector<num_t> ok(out_size * m_batch, (num_t)0.5);
              dev_result.assign(ok.data());
              c->synchronize();
              ASSERT_TRUE(iom.applyToOutputInPlace(dev_result.getData(), false)) << name;

              // and no repetition in the next call
              iom.releaseBuffer();
              iom.initWithInput(input, io, size, m_batch, trans);
              iom.applyToInput(input);
              check_input((num_t)1.0, -1);
              dev_result.assign(ok.data());
              c->synchronize();
              ASSERT_TRUE(iom.applyToOutputInPlace(dev_result.getData(), false)) << name;
            }
            iom.releaseBuffer();

            // restore the output for the first round
            dev_out.assign(out.data());
            c->synchronize();
          }
        }
      }
    }
  }
}

// Only the vectors that exceed the bound are repeated. The others keep their first result.
TEST(BoundManagementTest, RepeatsOnlyExceededVectors) {
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  const int x_size = 30;
  const int d_size = 20;
  const int m_batch = 40;
  const num_t out_bound = 2.0;
  const num_t out_noise = 1e-3;

  std::default_random_engine generator{1357};
  std::uniform_real_distribution<float> w_dist(0.0f, 0.9f);
  std::uniform_real_distribution<float> x_dist(0.1f, 1.0f);

  std::vector<num_t> w(x_size * d_size); // d is the first index
  for (auto &value : w) {
    value = (num_t)w_dist(generator);
  }

  // Number of ones in the vector. The more, the larger is the output
  const std::map<int, int> n_ones = {{3, x_size}, {4, 10}, {17, 5}, {39, x_size}};
  std::vector<num_t> x(x_size * m_batch, (num_t)0.0), d(d_size * m_batch, (num_t)0.0);
  std::vector<int> factors(m_batch, 1); // expected increase of the scale
  for (int b = 0; b < m_batch; b++) {
    if (n_ones.count(b) > 0) {
      std::fill_n(x.begin() + b * x_size, n_ones.at(b), (num_t)1.0);
    } else { // never exceeds the bound
      x[b * x_size + b % x_size] = (num_t)1.0;
      x[b * x_size + (b + 7) % x_size] = (num_t)x_dist(generator);
    }
    num_t d_max = 0.0;
    for (int j = 0; j < d_size; j++) {
      for (int i = 0; i < x_size; i++) {
        d[b * d_size + j] += w[i * d_size + j] * x[b * x_size + i];
      }
      d_max = MAX(d_max, d[b * d_size + j]);
    }
    while (d_max / factors[b] > out_bound) {
      factors[b] *= 2;
    }
    ASSERT_GT(fabs(d_max / factors[b] - out_bound), 20 * out_noise) << "unsuitable test values";
    ASSERT_EQ(factors[b] > 1, n_ones.count(b) > 0);
  }
  const int max_factor = *std::max_element(factors.begin(), factors.end());
  ASSERT_GE(max_factor, 8); // needs to have a third repetition

  std::vector<num_t> x_trans(x), d_trans(d);
  transpose(x_trans.data(), x.data(), x_size, m_batch);
  CudaArray<num_t> dev_w(c, w), dev_x(c, x), dev_x_trans(c, x_trans), dev_d(c, d);
  InputOutputManager<num_t> iom(c, x_size, d_size);
  c->synchronize();

  for (const auto nm_type : {NoiseManagementType::None, NoiseManagementType::AbsMax}) {
    for (const bool in_trans : {false, true}) {
      for (const bool out_trans : {false, true}) {
        SCOPED_TRACE(
            "noise management " + std::to_string(nm_type == NoiseManagementType::AbsMax) +
            " in_trans " + std::to_string(in_trans) + " out_trans " + std::to_string(out_trans));

        IOMetaParameter<num_t> io;
        io.noise_management = nm_type;
        io.nm_thres = (num_t)0.0;
        io.bound_management = BoundManagementType::Iterative;
        io.inp_bound = (num_t)1.0;
        io.inp_res = (num_t)-1.0;
        io.inp_noise = (num_t)0.0;
        io.inp_sto_round = false;
        io.out_bound = out_bound;
        io.out_res = (num_t)-1.0;
        io.out_noise = out_noise;
        io.out_sto_round = false;
        io.max_bm_factor = 1000;

        const num_t *input = in_trans ? dev_x_trans.getDataConst() : dev_x.getDataConst();
        std::vector<num_t> first(d_size * m_batch), result(d_size * m_batch);

        // twice, as nothing of the first call should influence the next
        for (int i_call = 0; i_call < 2; i_call++) {
          dev_d.setConst((num_t)-100.0);
          iom.initWithInput(input, io, x_size, m_batch, in_trans);
          bool success = false;
          for (int factor = 1; !success; factor *= 2) {
            SCOPED_TRACE("factor " + std::to_string(factor));
            ASSERT_LE(factor, max_factor);
            iom.applyToInput(input);

            std::vector<int> expected; // the vectors of this round
            for (int b = 0; b < m_batch; b++) {
              if (factors[b] >= factor) {
                expected.push_back(b);
              }
            }
            const int n = (int)expected.size();
            ASSERT_EQ(iom.getMBatch(), n);
            std::vector<num_t> got(x_size * n);
            iom.copyTempArrayToHost(got.data());
            for (int k = 0; k < n; k++) {
              for (int i = 0; i < x_size; i++) {
                ASSERT_NEAR(
                    got[in_trans ? k + i * n : i + k * x_size],
                    x[expected[k] * x_size + i] / factor, 1e-5)
                    << "vector " << expected[k] << " value " << i;
              }
            }

            RPU::detail::forwardMatrix<num_t>(
                c, dev_w.getDataConst(), iom.getInBuffer(), x_size, in_trans, iom.getOutBuffer(),
                d_size, out_trans, n, (num_t)1.0, (num_t)0.0);
            success = iom.applyToOutput(dev_d.getData(), out_trans);
            ASSERT_EQ(success, factor == max_factor);
            c->synchronizeDevice();
            dev_d.copyTo(result.data());
            if (factor == 1) {
              first = result;
            }
          }
          iom.releaseBuffer();

          for (int b = 0; b < m_batch; b++) {
            for (int j = 0; j < d_size; j++) {
              const int idx = out_trans ? b + j * m_batch : j + b * d_size;
              ASSERT_NEAR(result[idx], d[b * d_size + j], 8 * factors[b] * out_noise)
                  << "vector " << b << " value " << j;
              if (factors[b] == 1) {
                ASSERT_EQ(result[idx], first[idx]) << "vector " << b << " value " << j;
              }
            }
          }
        }
      }
    }
  }
}

TEST(NoiseManagerEdgeCasesTest, AbsMaxNPSumTrans2DVariableBatch) {
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  std::default_random_engine generator{7777};
  std::uniform_real_distribution<float> udist(-1.5f, 1.5f);

  IOMetaParameter<num_t> io;
  io.noise_management = NoiseManagementType::AbsMaxNPSum;
  io.inp_bound = 1.0;
  io.out_bound = 10.0;
  io.inp_res = 1.0 / 255.0;
  io.nm_assumed_wmax = 0.6;
  io.max_bm_res = 0.25;

  // Test small size (grid_y == 1) and large size (grid_y > 1) with shrinking/growing m_batch
  for (int size : {9, 401}) {
    NoiseManager<num_t> nm_trans(c, size);
    NoiseManager<num_t> nm_ref(c, size);

    for (int m_b : {64, 13, 128, 5, 64, 1}) {
      std::vector<num_t> x(size * m_b);
      std::vector<num_t> x_trans(size * m_b);
      for (int i = 0; i < size * m_b; i++) {
        x[i] = (num_t)udist(generator);
      }
      transpose(x_trans.data(), x.data(), size, m_b);

      CudaArray<num_t> dev_x(c, x);
      CudaArray<num_t> dev_x_trans(c, x_trans);
      c->synchronize();

      nm_ref.compute(dev_x.getDataConst(), NoiseManagementType::AbsMaxNPSum, io, m_b, false);
      nm_trans.compute(dev_x_trans.getDataConst(), NoiseManagementType::AbsMaxNPSum, io, m_b, true);
      c->synchronize();

      std::vector<num_t> ref_scales(m_b), got_scales(m_b);
      CudaArray<num_t> tmp_ref(c, m_b), tmp_got(c, m_b);
      tmp_ref.assignFromDevice(nm_ref.getScaleValues());
      tmp_got.assignFromDevice(nm_trans.getScaleValues());
      tmp_ref.copyTo(ref_scales);
      tmp_got.copyTo(got_scales);
      c->synchronize();

      for (int b = 0; b < m_b; b++) {
        ASSERT_NEAR(ref_scales[b], got_scales[b], 1e-4)
            << "size=" << size << " m_b=" << m_b << " b=" << b;
      }
    }
  }
}

// Verify Stage 4: fused kernelInputManagementAbsMaxTrans (input_trans && m_batch >= 256)
// matches non-transposed InputOutputManager for both BoundManagement::None and Iterative.
TEST(NoiseManagerEdgeCasesTest, FusedTransposedInputManagementAbsMax) {
  CudaContext context_container{-1, false};
  CudaContextPtr c = &context_container;

  std::default_random_engine generator{4242};
  std::uniform_real_distribution<float> udist(-1.4f, 1.4f);

  const int in_size = 73;
  const int out_size = 41;

  for (BoundManagementType bm : {BoundManagementType::None, BoundManagementType::Iterative}) {
    for (int m_b : {256, 313, 1024}) {
      IOMetaParameter<num_t> io;
      io.noise_management = NoiseManagementType::AbsMax;
      io.bound_management = bm;
      io.inp_bound = 0.9;
      io.out_bound = 10.0;
      io.inp_res = 1.0 / 127.0;
      io.out_res = -1.0;
      io.inp_noise = 0.0;
      io.out_noise = 0.0;
      io.inp_sto_round = false;
      io.out_sto_round = false;
      io.inp_asymmetry = 0.03;

      std::vector<num_t> x(in_size * m_b), x_trans(in_size * m_b);
      for (int b = 0; b < m_b; b++) {
        // Include all-zero batches and varying scales
        const float scale = (b % 19 == 0) ? 0.0f : (0.2f + fabsf(udist(generator)));
        for (int i = 0; i < in_size; i++) {
          const num_t v = (num_t)(scale * udist(generator));
          x[b * in_size + i] = v;
          x_trans[i * m_b + b] = v;
        }
      }

      CudaArray<num_t> dev_x(c, x), dev_x_trans(c, x_trans);
      c->synchronize();

      InputOutputManager<num_t> iom_ref(c, in_size, out_size);
      InputOutputManager<num_t> iom_trans(c, in_size, out_size);

      iom_ref.initWithInput(dev_x.getDataConst(), io, in_size, m_b, false);
      iom_ref.applyToInput(dev_x.getDataConst());
      std::vector<num_t> ref_out(in_size * m_b);
      iom_ref.copyTempArrayToHost(ref_out.data());
      iom_ref.releaseBuffer();

      iom_trans.initWithInput(dev_x_trans.getDataConst(), io, in_size, m_b, true);
      iom_trans.applyToInput(dev_x_trans.getDataConst());
      std::vector<num_t> trans_out(in_size * m_b);
      iom_trans.copyTempArrayToHost(trans_out.data());
      iom_trans.releaseBuffer();
      c->synchronize();

      for (int b = 0; b < m_b; b++) {
        for (int i = 0; i < in_size; i++) {
          ASSERT_NEAR(trans_out[i * m_b + b], ref_out[b * in_size + i], 1e-5)
              << "bm=" << (int)bm << " m_b=" << m_b << " b=" << b << " i=" << i;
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
