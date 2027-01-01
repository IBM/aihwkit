/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_util.h"
#include "rpu_dynamic_transfer_device.h"
#include "rpu_pulsed.h"
#include "rpucuda_constantstep_device.h"
#include "rpucuda_dynamic_transfer_device.h"
#include "rpucuda_pulsed.h"
#include "gtest/gtest.h"
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#define TOLERANCE 1e-4

namespace {

using namespace RPU;

/* Parameters of the test. In is the direction of the transfer vectors (x for columns). */
struct TestSetting {
  bool transfer_columns;
  bool flexible_in_size;
  int transfer_every;
  int chop_period; // regular chopper, given in number of read-outs of the same column / row
  bool forget_buffer;
};

/* Sequential model of the AGAD algorithm with constant steps and without any randomness: each pulse
   train has either no pulse or changes A by exactly 1. All matrices are x_size major. */
class ReferenceModel {
public:
  ReferenceModel(
      int x_size,
      int d_size,
      const TestSetting &setting,
      num_t dw_min,
      num_t lr_scale,
      num_t momentum,
      num_t buffer_cap)
      : x_size_(x_size), d_size_(d_size), setting_(setting), dw_min_(dw_min), lr_scale_(lr_scale),
        momentum_(momentum), buffer_cap_(buffer_cap) {
    in_size_ = setting.transfer_columns ? x_size : d_size;
    out_size_ = setting.transfer_columns ? d_size : x_size;
    int size = x_size * d_size;
    a.resize(size);
    c.resize(size);
    buffer.resize(size);
    running_mean.resize(size);
    past_mean.resize(size);
    chopper_.resize(in_size_, 1);
    last_chopper_.resize(in_size_, 1);
  }

  void update(const std::vector<num_t> &x, const std::vector<num_t> &d, int m_batch) {

    // No write to C until each column / row had a full chopper period. Decided once for the batch
    int n_read_before = n_vectors_ / setting_.transfer_every;
    int n_period = setting_.chop_period * in_size_ * setting_.transfer_every;
    bool write = n_read_before > 0 && n_vectors_ + m_batch > n_period;

    for (int i_batch = 0; i_batch < m_batch; i_batch++) {
      for (int i = 0; i < d_size_; i++) {
        for (int j = 0; j < x_size_; j++) {
          int chop = chopper_[setting_.transfer_columns ? j : i];
          a[j + i * x_size_] -= chop * x[j + i_batch * x_size_] * d[i + i_batch * d_size_];
        }
      }
      n_vectors_++;
      if (n_vectors_ % setting_.transfer_every == 0) {
        transfer(write);
      }
    }
  }

  std::vector<double> a, c, buffer, running_mean, past_mean;

private:
  void transfer(bool write) {
    const int i_in = n_transfers_ % in_size_;
    const int i_round = n_transfers_ / in_size_;
    const double rate = 1.0 / setting_.chop_period;

    for (int i_out = 0; i_out < out_size_; i_out++) {
      int i = setting_.transfer_columns ? i_in + i_out * x_size_ : i_out + i_in * x_size_;

      if (chopper_[i_in] != last_chopper_[i_in]) {
        past_mean[i] = running_mean[i];
      }
      buffer[i] += chopper_[i_in] * (a[i] - past_mean[i]) * lr_scale_;

      if (std::fabs(buffer[i]) >= 1.0) {
        double n_steps = buffer[i] > 0 ? 1.0 : -1.0; // BL of the write is 1
        if (setting_.forget_buffer) {
          buffer[i] *= momentum_;
        } else {
          buffer[i] -= (1.0 - momentum_) * n_steps;
          buffer[i] = std::fmin(std::fmax(buffer[i], -buffer_cap_), buffer_cap_);
        }
        if (write) {
          c[i] += n_steps * dw_min_;
        }
      }
      running_mean[i] += rate * (a[i] - running_mean[i]);
    }
    last_chopper_[i_in] = chopper_[i_in];
    if (i_round % setting_.chop_period == 0) {
      chopper_[i_in] *= -1; // used from the next vector on
    }
    n_transfers_++;
  }

  int x_size_, d_size_, in_size_, out_size_;
  TestSetting setting_;
  double dw_min_, lr_scale_, momentum_, buffer_cap_;
  std::vector<int> chopper_, last_chopper_;
  int n_vectors_ = 0;
  int n_transfers_ = 0;
};

class DynamicTransferCudaTestFixture : public ::testing::TestWithParam<TestSetting> {};

INSTANTIATE_TEST_CASE_P(
    Settings,
    DynamicTransferCudaTestFixture,
    ::testing::Values(
        TestSetting{true, false, 1, 2, true},
        TestSetting{true, true, 1, 4, false},
        TestSetting{false, false, 1, 2, false},
        TestSetting{false, true, 1, 4, true},
        TestSetting{true, false, 5, 2, false},
        TestSetting{true, true, 5, 2, true},
        TestSetting{false, false, 5, 4, true},
        TestSetting{false, true, 5, 2, false}));

TEST_P(DynamicTransferCudaTestFixture, UpdateAndTransfer) {

  const TestSetting setting = GetParam();
  const int x_size = 4;
  const int d_size = 5;
  const num_t dw_min = 0.125;

  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  ConstantStepRPUDeviceMetaParameter<num_t> dp_cs;
  dp_cs.dw_min = dw_min;
  dp_cs.dw_min_dtod = 0.0;
  dp_cs.dw_min_std = 0.0;
  dp_cs.up_down_dtod = 0.0;
  dp_cs.w_max = 1000;
  dp_cs.w_min = -1000;
  dp_cs.w_max_dtod = 0;
  dp_cs.w_min_dtod = 0;

  DynamicTransferRPUDeviceMetaParameter<num_t> dp(dp_cs, 2);
  dp.gamma = 0.0;
  dp.transfer_columns = setting.transfer_columns;
  dp.transfer_every = setting.transfer_every;
  dp.units_in_mbatch = false;
  dp.in_chop_prob = (num_t)1.0 / setting.chop_period;
  dp.in_chop_random = false;
  dp.out_chop_prob = 0.0;
  dp.tail_weightening = 1.0;
  dp.forget_buffer = setting.forget_buffer;
  dp.momentum = 0.25;
  dp.buffer_cap = 3.0;
  dp.buffer_granularity = 40.0;
  dp.transfer_flexible_insize = setting.flexible_in_size;
  dp.transfer_io.is_perfect = true;
  dp.transfer_lr = 1.0;
  dp.scale_transfer_lr = false;
  dp.step = 1.0;
  dp.transfer_up.pulse_type = PulseType::StochasticCompressed;
  dp.transfer_up.update_bl_management = false;
  dp.transfer_up.update_management = false;
  dp.transfer_up.fixed_BL = true;
  dp.transfer_up.desired_BL = 1; // exactly one pulse

  PulsedMetaParameter<num_t> p;
  p.up.pulse_type = PulseType::StochasticCompressed;
  p.up.update_bl_management = false;
  p.up.update_management = false;
  p.up.desired_BL = 8; // the change is lr = 1 if both x and d are 1 or -1

  RPUPulsed<num_t> rpu(x_size, d_size);
  rpu.populateParameter(&p, &dp);
  std::vector<num_t> w(x_size * d_size, 0.0);
  rpu.setWeights(w.data());
  rpu.setLearningRate(1.0);

  RPUCudaPulsed<num_t> rpucuda(context, rpu);
  rpucuda.setLearningRate(1.0);

  const auto &rpucuda_device =
      dynamic_cast<const DynamicTransferRPUDeviceCuda<num_t> &>(rpucuda.getRPUDeviceCuda());

  // granularity of the constant step device is dw_min
  ReferenceModel reference(
      x_size, d_size, setting, dw_min, dp.getTransferLRScale(dw_min, dw_min, 1.0, 1.0, 1),
      dp.momentum, dp.buffer_cap);

  std::default_random_engine generator{4321};
  std::uniform_int_distribution<int> idist(-1, 1);

  for (int i_update = 0; i_update < 40; i_update++) {
    // some of the batches have more read-outs than columns or rows
    const int m_batch = std::vector<int>{1, 3, 10, 57}[i_update % 4];
    std::vector<num_t> x(x_size * m_batch);
    std::vector<num_t> d(d_size * m_batch);
    for (auto &value : x) {
      value = (num_t)idist(generator);
    }
    for (auto &value : d) {
      value = (num_t)idist(generator);
    }
    // larger values do not change the result, as the pulse probability is at most 1
    std::vector<num_t> x_input(x), d_input(d);
    for (auto &value : x_input) {
      value *= (num_t)1.5;
    }
    for (auto &value : d_input) {
      value *= (num_t)1.5;
    }
    CudaArray<num_t> dev_x(context, x_input);
    CudaArray<num_t> dev_d(context, d_input);
    context->synchronize();
    rpucuda.update(dev_x.getData(), dev_d.getData(), false, m_batch);
    context->synchronize();

    reference.update(x, d, m_batch);

    rpucuda.getWeights(w.data());
    // weights of the devices, then the buffer, the running mean, and the past mean
    const std::vector<num_t> hidden = rpucuda_device.getHiddenWeights();
    const int size = x_size * d_size;
    const int offset = (int)hidden.size() - 3 * size;
    ASSERT_GE(offset, size);

    for (int i = 0; i < size; i++) {
      ASSERT_NEAR(hidden[i], reference.a[i], TOLERANCE) << "A " << i << ", update " << i_update;
      ASSERT_NEAR(hidden[offset + i], reference.buffer[i], TOLERANCE)
          << "buffer " << i << ", update " << i_update;
      ASSERT_NEAR(hidden[offset + size + i], reference.running_mean[i], TOLERANCE)
          << "running mean " << i << ", update " << i_update;
      ASSERT_NEAR(hidden[offset + 2 * size + i], reference.past_mean[i], TOLERANCE)
          << "past mean " << i << ", update " << i_update;
      ASSERT_NEAR(w[i], reference.c[i], TOLERANCE) << "C " << i << ", update " << i_update;
    }
  }

  // otherwise the test would not test the write to C
  double sum = 0.0;
  for (auto value : reference.c) {
    sum += std::fabs(value);
  }
  ASSERT_GT(sum, dw_min);
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
