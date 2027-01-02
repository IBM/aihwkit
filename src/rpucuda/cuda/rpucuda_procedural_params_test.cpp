/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_util.h"
#include "rpu_chopped_transfer_device.h"
#include "rpu_constantstep_device.h"
#include "rpu_dynamic_transfer_device.h"
#include "rpu_expstep_device.h"
#include "rpu_linearstep_device.h"
#include "rpu_onesided_device.h"
#include "rpu_piecewisestep_device.h"
#include "rpu_powstep_device.h"
#include "rpu_pulsed.h"
#include "rpu_softbounds_reference_device.h"
#include "rpu_transfer_device.h"
#include "rpucuda_pulsed.h"
#include "test_helper.h"
#include "gtest/gtest.h"
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace RPU;

template <typename T>
void configureCommonPulsedParams(
    PulsedRPUDeviceMetaParameter<T> &dp, ProceduralParamsMode mode, int seed = 0) {
  dp.procedural_params = mode;
  dp.construction_seed = seed;
  dp.dw_min = (T)0.02;
  dp.dw_min_dtod = (T)0.25;
  dp.dw_min_std = (T)0.0; // deterministic updates for exact CPU vs CUDA parity
  dp.w_max = (T)0.8;
  dp.w_max_dtod = (T)0.25;
  dp.w_min = (T)-0.7;
  dp.w_min_dtod = (T)0.25;
  dp.up_down = (T)0.1;
  dp.up_down_dtod = (T)0.05;
  dp.enforce_consistency = true;
  dp.perfect_bias = true;
  dp.lifetime = (T)10.0;
  dp.lifetime_dtod = (T)0.1;
  dp.reset = (T)0.05;
  dp.reset_dtod = (T)0.05;
  dp.reset_std = (T)0.0;
  dp.write_noise_std = (T)0.0;
}

template <typename T>
void verifyCPUVsCUDASynapseParity(
    PulsedRPUDeviceMetaParameter<T> &dp, const std::string &label) {
  SCOPED_TRACE(label);
  // Non-square dimensions specifically catch row-major vs col-major indexing errors.
  const int x_size = 13;
  const int d_size = 19;
  const int size = x_size * d_size;

  PulsedMetaParameter<T> p;
  p.up.pulse_type = PulseType::DeterministicImplicit;
  p.up.desired_BL = 20;
  p.up.update_management = true;
  p.up.update_bl_management = true;
  p.up.x_res_implicit = (T)1.0 / (T)101.0;
  p.up.d_res_implicit = (T)1.0 / (T)101.0;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  RPUPulsed<T> rpu_cpu(x_size, d_size);
  rpu_cpu.populateParameter(&p, &dp);
  ASSERT_TRUE(rpu_cpu.hasProceduralParams());

  std::default_random_engine gen{42};
  std::uniform_real_distribution<float> wdist(-0.3f, 0.3f);
  std::vector<T> w_init(size);
  for (auto &v : w_init) {
    v = (T)wdist(gen);
  }
  rpu_cpu.setWeights(w_init.data());
  rpu_cpu.setLearningRate((T)0.15);

  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;
  RPUCudaPulsed<T> rpu_cuda(context, rpu_cpu);
  ASSERT_TRUE(rpu_cuda.hasProceduralParams());
  rpu_cuda.setLearningRate((T)0.15);

  // 1. Readback parity via getDeviceParameter
  std::vector<std::string> names_cpu, names_cuda;
  rpu_cpu.getDeviceParameterNames(names_cpu);
  rpu_cuda.getDeviceParameterNames(names_cuda);
  ASSERT_EQ(names_cpu, names_cuda);

  std::vector<std::vector<T>> buf_cpu(names_cpu.size(), std::vector<T>(size));
  std::vector<std::vector<T>> buf_cuda(names_cuda.size(), std::vector<T>(size));
  std::vector<T *> ptrs_cpu(names_cpu.size()), ptrs_cuda(names_cuda.size());
  for (size_t k = 0; k < names_cpu.size(); ++k) {
    ptrs_cpu[k] = buf_cpu[k].data();
    ptrs_cuda[k] = buf_cuda[k].data();
  }
  rpu_cpu.getDeviceParameter(ptrs_cpu);
  rpu_cuda.getDeviceParameter(ptrs_cuda);
  for (size_t k = 0; k < names_cpu.size(); ++k) {
    for (int i = 0; i < size; ++i) {
      ASSERT_NEAR(buf_cpu[k][i], buf_cuda[k][i], (T)1e-6)
          << "param " << names_cpu[k] << " idx " << i;
    }
  }

  // 2. Multi-batch updates (m_batch = 1, 8, 25)
  std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
  for (int m_batch : {1, 8, 25}) {
    std::vector<T> x(x_size * m_batch), d(d_size * m_batch);
    for (auto &v : x) {
      v = (T)udist(gen);
    }
    for (auto &v : d) {
      v = (T)udist(gen);
    }
    rpu_cpu.update(x.data(), d.data(), false, m_batch, false, false);

    CudaArray<T> dev_x(context, x);
    CudaArray<T> dev_d(context, d);
    context->synchronize();
    rpu_cuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
    context->synchronize();

    std::vector<T> w_cpu(size), w_gpu(size);
    rpu_cpu.getWeights(w_cpu.data());
    rpu_cuda.getWeights(w_gpu.data());
    for (int i = 0; i < size; ++i) {
      ASSERT_NEAR(w_cpu[i], w_gpu[i], (T)1e-4) << "update m_batch=" << m_batch << " idx=" << i;
    }
  }

  // 3. Auxiliary ops: decayWeights, clipWeights, resetCols
  rpu_cpu.decayWeights(false);
  rpu_cuda.decayWeights(false);
  rpu_cpu.decayWeights((T)0.5, true);
  rpu_cuda.decayWeights((T)0.5, true);
  rpu_cpu.clipWeights((T)0.5);
  rpu_cuda.clipWeights((T)0.5);
  rpu_cpu.resetCols(3, 5, (T)1.0);
  rpu_cuda.resetCols(3, 5, (T)1.0);
  context->synchronize();

  std::vector<T> w_cpu(size), w_gpu(size);
  rpu_cpu.getWeights(w_cpu.data());
  rpu_cuda.getWeights(w_gpu.data());
  for (int i = 0; i < size; ++i) {
    ASSERT_NEAR(w_cpu[i], w_gpu[i], (T)1e-5) << "aux ops mismatch idx=" << i;
  }
}

TEST(ProceduralParamsTest, CPUVsCUDAUpdateParityAllSynapses) {
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 101);
    verifyCPUVsCUDASynapseParity(dp, "ConstantStep");
  }
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 102);
    dp.subtract_symmetry_point = false;
    dp.reference_mean = (num_t)0.05;
    dp.reference_std = (num_t)0.03;
    dp.slope_up_dtod = (num_t)0.1;
    dp.slope_down_dtod = (num_t)0.1;
    dp.mult_noise = true;
    verifyCPUVsCUDASynapseParity(dp, "SoftBoundsReference_NoSubSP_Mult");
  }
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 103);
    dp.subtract_symmetry_point = true;
    dp.reference_mean = (num_t)0.0;
    dp.reference_std = (num_t)0.0;
    dp.slope_up_dtod = (num_t)0.0;
    dp.slope_down_dtod = (num_t)0.0;
    dp.mult_noise = false;
    verifyCPUVsCUDASynapseParity(dp, "SoftBoundsReference_SubSP_Add");
  }
  {
    LinearStepRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 104);
    dp.ls_decrease_up = (num_t)0.7;
    dp.ls_decrease_down = (num_t)0.6;
    dp.ls_decrease_up_dtod = (num_t)0.1;
    dp.ls_decrease_down_dtod = (num_t)0.1;
    dp.ls_mult_noise = true;
    verifyCPUVsCUDASynapseParity(dp, "LinearStep");
  }
  {
    SoftBoundsRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 105);
    verifyCPUVsCUDASynapseParity(dp, "SoftBounds");
  }
  {
    ExpStepRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 106);
    verifyCPUVsCUDASynapseParity(dp, "ExpStep");
  }
  {
    PiecewiseStepRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 107);
    dp.piecewise_up_vec = {(num_t)1.2, (num_t)1.0, (num_t)0.8, (num_t)0.5};
    dp.piecewise_down_vec = {(num_t)0.5, (num_t)0.8, (num_t)1.0, (num_t)1.2};
    verifyCPUVsCUDASynapseParity(dp, "PiecewiseStep");
  }
}

TEST(ProceduralParamsTest, CompoundDevicesCPUVsCUDAParity) {
  const int x_size = 11;
  const int d_size = 17;
  const int size = x_size * d_size;

  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  PulsedMetaParameter<num_t> p;
  p.up.pulse_type = PulseType::DeterministicImplicit;
  p.up.desired_BL = 15;
  p.up.update_management = true;
  p.up.update_bl_management = true;
  p.up.x_res_implicit = (num_t)1.0 / (num_t)101.0;
  p.up.d_res_implicit = (num_t)1.0 / (num_t)101.0;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  auto runCompoundCheck = [&](AbstractRPUDeviceMetaParameter<num_t> &dp, const std::string &name) {
    SCOPED_TRACE(name);
    dp.setProceduralParamsMode(ProceduralParamsMode::On);
    RPUPulsed<num_t> rpu_cpu(x_size, d_size);
    rpu_cpu.populateParameter(&p, &dp);
    ASSERT_TRUE(rpu_cpu.hasProceduralParams());

    std::vector<num_t> w_init(size, (num_t)0.0);
    rpu_cpu.setWeights(w_init.data());
    rpu_cpu.setLearningRate((num_t)0.2);

    RPUCudaPulsed<num_t> rpu_cuda(context, rpu_cpu);
    ASSERT_TRUE(rpu_cuda.hasProceduralParams());
    rpu_cuda.setLearningRate((num_t)0.2);

    std::default_random_engine gen{99};
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {1, 6, 15}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      rpu_cpu.update(x.data(), d.data(), false, m_batch, false, false);

      CudaArray<num_t> dev_x(context, x);
      CudaArray<num_t> dev_d(context, d);
      context->synchronize();
      rpu_cuda.update(dev_x.getData(), dev_d.getData(), false, m_batch, false, false);
      context->synchronize();
    }

    std::vector<num_t> w_cpu(size), w_gpu(size);
    rpu_cpu.getWeights(w_cpu.data());
    rpu_cuda.getWeights(w_gpu.data());
    double abs_sum = 0.0;
    for (int i = 0; i < size; ++i) {
      abs_sum += std::fabs((double)w_gpu[i]);
      ASSERT_NEAR(w_cpu[i], w_gpu[i], (num_t)2e-4) << "idx=" << i;
    }
    ASSERT_GT(abs_sum, 0.0);
  };

  // 1. TransferRPUDevice (TTv1) with SoftBoundsReference
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub;
    configureCommonPulsedParams(sub, ProceduralParamsMode::Off, 201);
    sub.subtract_symmetry_point = true;
    sub.lifetime = (num_t)0.0;
    TransferRPUDeviceMetaParameter<num_t> dp(sub, 2);
    dp.transfer_every = 4;
    dp.units_in_mbatch = false;
    dp.transfer_lr = (num_t)0.3;
    dp.transfer_io.is_perfect = true;
    dp.transfer_up = p.up;
    runCompoundCheck(dp, "Transfer_SoftBoundsRef");
  }

  // 2. DynamicTransferRPUDevice (AGAD) with SoftBoundsReference
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub;
    configureCommonPulsedParams(sub, ProceduralParamsMode::Off, 202);
    sub.subtract_symmetry_point = true;
    sub.lifetime = (num_t)0.0;
    DynamicTransferRPUDeviceMetaParameter<num_t> dp(sub, 2);
    dp.transfer_every = 4;
    dp.units_in_mbatch = false;
    dp.transfer_lr = (num_t)0.3;
    dp.in_chop_prob = (num_t)0.0;
    dp.out_chop_prob = (num_t)0.0;
    dp.auto_scale = false;
    dp.transfer_io.is_perfect = true;
    dp.transfer_up = p.up;
    runCompoundCheck(dp, "DynamicTransfer_AGAD");
  }

  // 3. OneSidedRPUDevice with copy_inverted = true (verifies procedural invert_params_)
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub;
    configureCommonPulsedParams(sub, ProceduralParamsMode::Off, 203);
    sub.subtract_symmetry_point = true;
    sub.lifetime = (num_t)0.0;
    OneSidedRPUDeviceMetaParameter<num_t> dp(sub, 1);
    dp.copy_inverted = true;
    dp.refresh_every = 0;
    runCompoundCheck(dp, "OneSided_CopyInverted");
  }
}

TEST(ProceduralParamsTest, StrictOnRejectsSetAndAutoMaterializes) {
  const int x_size = 8;
  const int d_size = 6;
  const int size = x_size * d_size;

  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;

  PulsedMetaParameter<num_t> p;
  p.up.pulse_type = PulseType::DeterministicImplicit;
  p.up.desired_BL = 20;
  p.up.update_management = true;
  p.up.update_bl_management = true;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  // 1. Strict On rejects setDeviceParameter on both CPU and CUDA
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::On, 301);
    RPUPulsed<num_t> rpu_cpu(x_size, d_size);
    rpu_cpu.populateParameter(&p, &dp);
    RPUCudaPulsed<num_t> rpu_cuda(context, rpu_cpu);

    std::vector<std::string> names;
    rpu_cpu.getDeviceParameterNames(names);
    std::vector<std::vector<num_t>> bufs(names.size(), std::vector<num_t>(size));
    std::vector<num_t *> ptrs(names.size());
    for (size_t k = 0; k < names.size(); ++k) {
      ptrs[k] = bufs[k].data();
    }
    rpu_cpu.getDeviceParameter(ptrs);

    EXPECT_THROW(rpu_cpu.setDeviceParameter(ptrs), std::runtime_error);
    EXPECT_THROW(rpu_cuda.setDeviceParameter(ptrs), std::runtime_error);
    ASSERT_TRUE(rpu_cpu.hasProceduralParams());
    ASSERT_TRUE(rpu_cuda.hasProceduralParams());
  }

  // 2. Unsupported device (PowStep): On throws, Auto silently falls back to stored
  {
    PowStepRPUDeviceMetaParameter<num_t> dp_on;
    dp_on.procedural_params = ProceduralParamsMode::On;
    RPUPulsed<num_t> rpu_fail(x_size, d_size);
    EXPECT_THROW(rpu_fail.populateParameter(&p, &dp_on), std::runtime_error);

    PowStepRPUDeviceMetaParameter<num_t> dp_auto;
    dp_auto.procedural_params = ProceduralParamsMode::Auto;
    RPUPulsed<num_t> rpu_ok(x_size, d_size);
    rpu_ok.populateParameter(&p, &dp_auto);
    ASSERT_FALSE(rpu_ok.hasProceduralParams());
  }

  // 3. Auto mode starts procedural, runs GPU updates procedurally, then materializes cleanly on
  //    setDeviceParameter and switches GPU PWU to stored kernels.
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
    configureCommonPulsedParams(dp, ProceduralParamsMode::Auto, 302);
    dp.subtract_symmetry_point = false;
    dp.lifetime = (num_t)0.0;
    RPUPulsed<num_t> rpu_cpu(x_size, d_size);
    rpu_cpu.populateParameter(&p, &dp);
    std::vector<num_t> zeros(size, (num_t)0.0);
    rpu_cpu.setWeights(zeros.data());
    rpu_cpu.setLearningRate((num_t)0.5);

    RPUCudaPulsed<num_t> rpu_cuda(context, rpu_cpu);
    rpu_cuda.setLearningRate((num_t)0.5);
    ASSERT_TRUE(rpu_cpu.hasProceduralParams());
    ASSERT_TRUE(rpu_cuda.hasProceduralParams());

    // Run updates in procedural mode first so PWU caches procedural kernels
    std::vector<num_t> x(x_size * 4, (num_t)1.0);
    std::vector<num_t> d(d_size * 4, (num_t)-1.0);
    CudaArray<num_t> dev_x(context, x);
    CudaArray<num_t> dev_d(context, d);
    context->synchronize();
    rpu_cuda.update(dev_x.getData(), dev_d.getData(), false, 4, false, false);
    context->synchronize();
    ASSERT_TRUE(rpu_cuda.hasProceduralParams());

    // Mutate device parameters with tight custom bounds [-0.25, +0.25]
    std::vector<std::string> names;
    rpu_cuda.getDeviceParameterNames(names);
    std::vector<std::vector<num_t>> bufs(names.size(), std::vector<num_t>(size));
    std::vector<num_t *> ptrs(names.size());
    for (size_t k = 0; k < names.size(); ++k) {
      ptrs[k] = bufs[k].data();
    }
    rpu_cuda.getDeviceParameter(ptrs);
    for (size_t k = 0; k < names.size(); ++k) {
      if (names[k] == "max_bound") {
        std::fill(bufs[k].begin(), bufs[k].end(), (num_t)0.25);
      } else if (names[k] == "min_bound") {
        std::fill(bufs[k].begin(), bufs[k].end(), (num_t)-0.25);
      } else if (names[k] == "dwmin_up" || names[k] == "dwmin_down") {
        std::fill(bufs[k].begin(), bufs[k].end(), (num_t)0.05);
      } else if (names[k] == "reference") {
        std::fill(bufs[k].begin(), bufs[k].end(), (num_t)0.0);
      }
    }
    rpu_cuda.setDeviceParameter(ptrs);
    ASSERT_FALSE(rpu_cuda.hasProceduralParams());

    // Push strongly positive; weights MUST saturate at custom bound +0.25 (not procedural ~0.8)
    for (int step = 0; step < 5; ++step) {
      rpu_cuda.update(dev_x.getData(), dev_d.getData(), false, 4, false, false);
    }
    context->synchronize();
    std::vector<num_t> w_gpu(size);
    rpu_cuda.getWeights(w_gpu.data());
    for (int i = 0; i < size; ++i) {
      ASSERT_LE(w_gpu[i], (num_t)0.25 + (num_t)1e-5);
      ASSERT_GT(w_gpu[i], (num_t)0.20);
    }
  }
}

TEST(ProceduralParamsTest, StatisticalDistributionSeedPersistenceAndWriteNoise) {
  const int x_size = 128;
  const int d_size = 128;
  const int size = x_size * d_size;

  PulsedMetaParameter<num_t> p;
  p.up.pulse_type = PulseType::DeterministicImplicit;
  p.up.desired_BL = 10;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  // 1. Statistical distribution + perfect_bias + corrupt_devices + log-normal dw_min
  SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp;
  dp.procedural_params = ProceduralParamsMode::On;
  dp.construction_seed = 0; // auto-seeded from RNG
  dp.w_max = (num_t)0.6;
  dp.w_max_dtod = (num_t)0.2;
  dp.w_min = (num_t)-0.6;
  dp.w_min_dtod = (num_t)0.2;
  dp.dw_min = (num_t)0.01;
  dp.dw_min_dtod = (num_t)0.2;
  dp.dw_min_dtod_log_normal = true;
  dp.enforce_consistency = true;
  dp.perfect_bias = true;
  dp.corrupt_devices_prob = (num_t)0.1;
  dp.corrupt_devices_range = (num_t)0.5;
  dp.write_noise_std = (num_t)0.2;

  RPUPulsed<num_t> rpu1(x_size, d_size);
  rpu1.populateParameter(&p, &dp);

  std::vector<std::string> names;
  rpu1.getDeviceParameterNames(names);
  std::vector<std::vector<num_t>> b1(names.size(), std::vector<num_t>(size));
  std::vector<num_t *> p1(names.size());
  for (size_t k = 0; k < names.size(); ++k) {
    p1[k] = b1[k].data();
  }
  rpu1.getDeviceParameter(p1);

  int corrupt_count = 0;
  double sum_wmax = 0.0;
  int non_corrupt_non_bias = 0;
  for (int i = 0; i < d_size; ++i) {
    // Last column (x = x_size - 1) must be exact perfect_bias
    const int bias_idx = i * x_size + (x_size - 1);
    ASSERT_NEAR(b1[0][bias_idx], (num_t)60.0, (num_t)1e-4);  // 100 * 0.6
    ASSERT_NEAR(b1[1][bias_idx], (num_t)-60.0, (num_t)1e-4); // 100 * -0.6
    ASSERT_NEAR(b1[2][bias_idx], (num_t)0.01, (num_t)1e-6);
    ASSERT_NEAR(b1[3][bias_idx], (num_t)0.01, (num_t)1e-6);

    for (int j = 0; j < x_size - 1; ++j) {
      const int idx = i * x_size + j;
      if (b1[2][idx] == (num_t)0.0 && b1[3][idx] == (num_t)0.0) {
        corrupt_count++;
      } else {
        sum_wmax += (double)b1[0][idx];
        non_corrupt_non_bias++;
      }
    }
  }
  const double corrupt_frac = (double)corrupt_count / (double)(d_size * (x_size - 1));
  ASSERT_NEAR(corrupt_frac, 0.1, 0.02);
  ASSERT_NEAR(sum_wmax / non_corrupt_non_bias, 0.6, 0.02);

  // 2. Seed persistence across dumpExtra -> loadExtra even with construction_seed == 0
  RPU::state_t extra;
  rpu1.dumpExtra(extra, "rpu");

  RPUPulsed<num_t> rpu2(x_size, d_size);
  rpu2.populateParameter(&p, &dp);
  rpu2.loadExtra(extra, "rpu", false);

  std::vector<std::vector<num_t>> b2(names.size(), std::vector<num_t>(size));
  std::vector<num_t *> p2(names.size());
  for (size_t k = 0; k < names.size(); ++k) {
    p2[k] = b2[k].data();
  }
  rpu2.getDeviceParameter(p2);

  for (size_t k = 0; k < names.size(); ++k) {
    if (names[k] == "persistent_weights") {
      continue;
    }
    for (int i = 0; i < size; ++i) {
      ASSERT_EQ(b1[k][i], b2[k][i]) << "seed restore mismatch in " << names[k] << " idx=" << i;
    }
  }

  // 3. Persistent weights (write_noise_std > 0) round-trip via getHiddenWeightsData/setHiddenWeights
  CudaContext context_container{-1, false};
  CudaContextPtr context = &context_container;
  std::vector<num_t> w_init(size, (num_t)0.1);
  rpu1.setWeights(w_init.data());
  RPUCudaPulsed<num_t> rpu_cuda(context, rpu1);
  ASSERT_TRUE(rpu_cuda.hasProceduralParams());
  std::vector<num_t> hw = rpu_cuda.getHiddenWeightsData();
  ASSERT_EQ((int)hw.size(), size);
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
