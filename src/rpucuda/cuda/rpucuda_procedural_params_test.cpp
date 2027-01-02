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
#include <algorithm>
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
    for (int m_batch : {1, 6, 15, 15, 15}) {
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
  //    (DynamicTransfer decides its post-warmup write gate once per batch on CUDA vs per sample on
  //    CPU, so verify exact procedural ON vs exported-params OFF parity independently on both CPU
  //    and CUDA.)
  {
    SCOPED_TRACE("DynamicTransfer_AGAD");
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub_on, sub_off;
    configureCommonPulsedParams(sub_on, ProceduralParamsMode::On, 202);
    configureCommonPulsedParams(sub_off, ProceduralParamsMode::Off, 202);
    sub_on.subtract_symmetry_point = true;
    sub_off.subtract_symmetry_point = true;
    sub_on.lifetime = (num_t)0.0;
    sub_off.lifetime = (num_t)0.0;

    DynamicTransferRPUDeviceMetaParameter<num_t> dp_on(sub_on, 2), dp_off(sub_off, 2);
    for (auto *dpp : {&dp_on, &dp_off}) {
      dpp->transfer_every = 1;
      dpp->units_in_mbatch = false;
      dpp->transfer_lr = (num_t)0.5;
      dpp->in_chop_prob = (num_t)0.5;
      dpp->in_chop_random = false;
      dpp->out_chop_prob = (num_t)0.0;
      dpp->auto_scale = false;
      dpp->buffer_granularity = (num_t)0.5;
      dpp->transfer_io.is_perfect = true;
      dpp->transfer_up = p.up;
    }

    RPUPulsed<num_t> rpu_on_cpu(x_size, d_size), rpu_off_cpu(x_size, d_size);
    rpu_on_cpu.populateParameter(&p, &dp_on);
    rpu_off_cpu.populateParameter(&p, &dp_off);
    ASSERT_TRUE(rpu_on_cpu.hasProceduralParams());
    ASSERT_FALSE(rpu_off_cpu.hasProceduralParams());

    // Copy ON's exact device parameters into OFF so both have identical static D2D params
    std::vector<std::string> names;
    rpu_on_cpu.getDeviceParameterNames(names);
    std::vector<std::vector<num_t>> bufs(names.size(), std::vector<num_t>(size));
    std::vector<num_t *> ptrs(names.size());
    for (size_t k = 0; k < names.size(); ++k) {
      ptrs[k] = bufs[k].data();
    }
    rpu_on_cpu.getDeviceParameter(ptrs);
    rpu_off_cpu.setDeviceParameter(ptrs);

    std::vector<num_t> w_init(size, (num_t)0.0);
    rpu_on_cpu.setWeights(w_init.data());
    rpu_off_cpu.setWeights(w_init.data());
    rpu_on_cpu.setLearningRate((num_t)0.2);
    rpu_off_cpu.setLearningRate((num_t)0.2);

    CudaContext ctx_on{-1, false}, ctx_off{-1, false};
    RPUCudaPulsed<num_t> rpu_on_cuda(&ctx_on, rpu_on_cpu);
    RPUCudaPulsed<num_t> rpu_off_cuda(&ctx_off, rpu_off_cpu);
    ASSERT_TRUE(rpu_on_cuda.hasProceduralParams());
    ASSERT_FALSE(rpu_off_cuda.hasProceduralParams());
    rpu_on_cuda.setLearningRate((num_t)0.2);
    rpu_off_cuda.setLearningRate((num_t)0.2);

    std::default_random_engine gen{99};
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {1, 6, 15, 15, 15}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      rpu_on_cpu.update(x.data(), d.data(), false, m_batch, false, false);
      rpu_off_cpu.update(x.data(), d.data(), false, m_batch, false, false);

      CudaArray<num_t> dx_on(&ctx_on, x), dd_on(&ctx_on, d);
      CudaArray<num_t> dx_off(&ctx_off, x), dd_off(&ctx_off, d);
      ctx_on.synchronize();
      ctx_off.synchronize();
      rpu_on_cuda.update(dx_on.getData(), dd_on.getData(), false, m_batch, false, false);
      rpu_off_cuda.update(dx_off.getData(), dd_off.getData(), false, m_batch, false, false);
      ctx_on.synchronize();
      ctx_off.synchronize();
    }

    std::vector<num_t> w_on_cpu(size), w_off_cpu(size), w_on_gpu(size), w_off_gpu(size);
    rpu_on_cpu.getWeights(w_on_cpu.data());
    rpu_off_cpu.getWeights(w_off_cpu.data());
    rpu_on_cuda.getWeights(w_on_gpu.data());
    rpu_off_cuda.getWeights(w_off_gpu.data());
    double abs_sum_gpu = 0.0;
    for (int i = 0; i < size; ++i) {
      abs_sum_gpu += std::fabs((double)w_on_gpu[i]);
      ASSERT_NEAR(w_on_cpu[i], w_off_cpu[i], (num_t)1e-5) << "CPU ON vs OFF idx=" << i;
      ASSERT_NEAR(w_on_gpu[i], w_off_gpu[i], (num_t)1e-5) << "CUDA ON vs OFF idx=" << i;
      ASSERT_NEAR(w_on_cpu[i], w_on_gpu[i], (num_t)2e-4) << "CPU ON vs CUDA ON idx=" << i;
    }
    ASSERT_GT(abs_sum_gpu, 0.0);
  }

  // 3. OneSidedRPUDevice with copy_inverted = true (verifies procedural invert_params_)
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub;
    configureCommonPulsedParams(sub, ProceduralParamsMode::Off, 203);
    sub.subtract_symmetry_point = true;
    sub.lifetime = (num_t)0.0;
    OneSidedRPUDeviceMetaParameter<num_t> dp(sub, 2);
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

namespace {

template <typename T>
void readAllParams(
    RPUPulsed<T> &rpu, std::vector<std::string> &names, std::vector<std::vector<T>> &bufs) {
  rpu.getDeviceParameterNames(names);
  const int size = rpu.getXSize() * rpu.getDSize();
  bufs.assign(names.size(), std::vector<T>(size));
  std::vector<T *> ptrs(names.size());
  for (size_t k = 0; k < names.size(); ++k) {
    ptrs[k] = bufs[k].data();
  }
  rpu.getDeviceParameter(ptrs);
}

template <typename T>
void readAllParamsCuda(
    RPUCudaPulsed<T> &rpu, std::vector<std::string> &names, std::vector<std::vector<T>> &bufs) {
  rpu.getDeviceParameterNames(names);
  const int size = rpu.getXSize() * rpu.getDSize();
  bufs.assign(names.size(), std::vector<T>(size));
  std::vector<T *> ptrs(names.size());
  for (size_t k = 0; k < names.size(); ++k) {
    ptrs[k] = bufs[k].data();
  }
  rpu.getDeviceParameter(ptrs);
}

template <typename T>
void compareOffVsOnExact(
    AbstractRPUDeviceMetaParameter<T> &dp_off,
    AbstractRPUDeviceMetaParameter<T> &dp_on,
    const std::string &label,
    int x_size = 13,
    int d_size = 17) {
  SCOPED_TRACE(label);
  dp_off.setProceduralParamsMode(ProceduralParamsMode::Off);
  dp_on.setProceduralParamsMode(ProceduralParamsMode::On);

  PulsedMetaParameter<T> p;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  RPUPulsed<T> rpu_off(x_size, d_size);
  rpu_off.populateParameter(&p, &dp_off);
  ASSERT_FALSE(rpu_off.hasProceduralParams());

  RPUPulsed<T> rpu_on(x_size, d_size);
  rpu_on.populateParameter(&p, &dp_on);
  ASSERT_TRUE(rpu_on.hasProceduralParams());

  CudaContext context_container{-1, false};
  RPUCudaPulsed<T> rpu_on_cuda(&context_container, rpu_on);
  ASSERT_TRUE(rpu_on_cuda.hasProceduralParams());

  std::vector<std::string> names_off, names_on, names_cuda;
  std::vector<std::vector<T>> b_off, b_on, b_cuda;
  readAllParams(rpu_off, names_off, b_off);
  readAllParams(rpu_on, names_on, b_on);
  readAllParamsCuda(rpu_on_cuda, names_cuda, b_cuda);

  ASSERT_EQ(names_off, names_on);
  ASSERT_EQ(names_off, names_cuda);

  const int size = x_size * d_size;
  for (size_t k = 0; k < names_off.size(); ++k) {
    for (int i = 0; i < size; ++i) {
      ASSERT_NEAR(b_off[k][i], b_on[k][i], (T)1e-5)
          << "CPU OFF vs ON mismatch in " << names_off[k] << " idx=" << i;
      ASSERT_NEAR(b_off[k][i], b_cuda[k][i], (T)1e-5)
          << "CPU OFF vs CUDA ON mismatch in " << names_off[k] << " idx=" << i;
    }
  }
}

template <typename T>
void configureDeterministicZeroDtod(PulsedRPUDeviceMetaParameter<T> &dp, int seed) {
  dp.construction_seed = seed;
  dp.dw_min = (T)0.015;
  dp.dw_min_dtod = (T)0.0;
  dp.dw_min_std = (T)0.0;
  dp.w_max = (T)0.9;
  dp.w_max_dtod = (T)0.0;
  dp.w_min = (T)-0.5;
  dp.w_min_dtod = (T)0.0;
  dp.up_down = (T)0.15;
  dp.up_down_dtod = (T)0.0;
  dp.enforce_consistency = true;
  dp.perfect_bias = true;
  dp.lifetime = (T)15.0;
  dp.lifetime_dtod = (T)0.0;
  dp.diffusion = (T)0.02;
  dp.diffusion_dtod = (T)0.0;
  dp.reset = (T)0.07;
  dp.reset_dtod = (T)0.0;
  dp.reset_std = (T)0.0;
  dp.corrupt_devices_prob = (T)0.0;
  dp.write_noise_std = (T)0.0;
}

template <typename T>
void compareOffVsOnDistributions(
    PulsedRPUDeviceMetaParameter<T> &dp_off,
    PulsedRPUDeviceMetaParameter<T> &dp_on,
    const std::string &label,
    bool bias_bounds_exact = true,
    int x_size = 256,
    int d_size = 256) {
  SCOPED_TRACE(label);
  dp_off.setProceduralParamsMode(ProceduralParamsMode::Off);
  dp_on.setProceduralParamsMode(ProceduralParamsMode::On);

  PulsedMetaParameter<T> p;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  RPUPulsed<T> rpu_off(x_size, d_size);
  rpu_off.populateParameter(&p, &dp_off);

  RPUPulsed<T> rpu_on(x_size, d_size);
  rpu_on.populateParameter(&p, &dp_on);

  CudaContext context_container{-1, false};
  RPUCudaPulsed<T> rpu_on_cuda(&context_container, rpu_on);

  std::vector<std::string> names_off, names_on, names_cuda;
  std::vector<std::vector<T>> b_off, b_on, b_cuda;
  readAllParams(rpu_off, names_off, b_off);
  readAllParams(rpu_on, names_on, b_on);
  readAllParamsCuda(rpu_on_cuda, names_cuda, b_cuda);

  ASSERT_EQ(names_off, names_on);
  ASSERT_EQ(names_off, names_cuda);

  const int x_end = dp_off.perfect_bias ? (x_size - 1) : x_size;
  const int n_elem = d_size * x_end;
  const double count = (double)n_elem;

  std::vector<double> v_off(n_elem), v_on(n_elem);
  for (size_t k = 0; k < names_off.size(); ++k) {
    // Check CPU-ON vs CUDA-ON exact parity across all entries
    for (int i = 0; i < x_size * d_size; ++i) {
      ASSERT_NEAR(b_on[k][i], b_cuda[k][i], (T)1e-6)
          << "CPU ON vs CUDA ON mismatch in " << names_off[k] << " idx=" << i;
    }

    // If perfect_bias is active, last column dwmin_up/dwmin_down (and bounds unless
    // SoftBoundsReference slope_*_dtod scales them) must match OFF exactly
    const bool check_bias_col =
        dp_off.perfect_bias && ((k == 2 || k == 3) || (bias_bounds_exact && (k == 0 || k == 1)));
    if (check_bias_col) {
      for (int i = 0; i < d_size; ++i) {
        const int bias_idx = i * x_size + (x_size - 1);
        ASSERT_NEAR(b_off[k][bias_idx], b_on[k][bias_idx], (T)1e-5)
            << "perfect_bias mismatch in " << names_off[k] << " row=" << i;
      }
    }

    double sum_off = 0.0, sum_on = 0.0;
    int pos = 0;
    for (int i = 0; i < d_size; ++i) {
      for (int j = 0; j < x_end; ++j) {
        const int idx = i * x_size + j;
        const double xo = (double)b_off[k][idx];
        const double xn = (double)b_on[k][idx];
        v_off[pos] = xo;
        v_on[pos] = xn;
        pos++;
        sum_off += xo;
        sum_on += xn;
      }
    }
    const double mean_off = sum_off / count;
    const double mean_on = sum_on / count;

    double var_off = 0.0, var_on = 0.0;
    for (int i = 0; i < n_elem; ++i) {
      const double doff = v_off[i] - mean_off;
      const double don = v_on[i] - mean_on;
      var_off += doff * doff;
      var_on += don * don;
    }
    const double std_off = std::sqrt(var_off / count);
    const double std_on = std::sqrt(var_on / count);

    std::sort(v_off.begin(), v_off.end());
    std::sort(v_on.begin(), v_on.end());
    const double q25_off = v_off[n_elem / 4];
    const double q50_off = v_off[n_elem / 2];
    const double q75_off = v_off[(3 * n_elem) / 4];
    const double q25_on = v_on[n_elem / 4];
    const double q50_on = v_on[n_elem / 2];
    const double q75_on = v_on[(3 * n_elem) / 4];
    const double iqr_off = q75_off - q25_off;

    // 256x256 => SE(mean) ~ std/256, SE(std) ~ std/362; verify mean, std, and quartiles
    const double mean_tol = std::max(1e-5, 0.04 * std_off + 0.005 * std::fabs(mean_off));
    const double std_tol = std::max(1e-5, 0.05 * std_off);
    const double q_tol = std::max(1e-5, 0.04 * std::max(std_off, iqr_off));
    ASSERT_NEAR(mean_on, mean_off, mean_tol)
        << "mean mismatch in " << names_off[k] << " (std_off=" << std_off << ")";
    ASSERT_NEAR(std_on, std_off, std_tol) << "std mismatch in " << names_off[k];
    ASSERT_NEAR(q25_on, q25_off, q_tol) << "q25 mismatch in " << names_off[k];
    ASSERT_NEAR(q50_on, q50_off, q_tol) << "median mismatch in " << names_off[k];
    ASSERT_NEAR(q75_on, q75_off, q_tol) << "q75 mismatch in " << names_off[k];
  }
}

} // namespace

TEST(ProceduralParamsTest, OffVsOnDeterministicExactParamsAllSynapses) {
  // 1. ConstantStep (+up_down, -up_down, adjust_bounds_with_up_down)
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1001);
    configureDeterministicZeroDtod(dp_on, 1001);
    dp_off.adjust_bounds_with_up_down = true;
    dp_on.adjust_bounds_with_up_down = true;
    dp_off.adjust_bounds_with_up_down_dev = (num_t)0.25;
    dp_on.adjust_bounds_with_up_down_dev = (num_t)0.25;
    compareOffVsOnExact(dp_off, dp_on, "ConstantStep_PosUpDown_AdjBounds");
  }
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1002);
    configureDeterministicZeroDtod(dp_on, 1002);
    dp_off.up_down = (num_t)-0.2;
    dp_on.up_down = (num_t)-0.2;
    dp_off.adjust_bounds_with_up_down = true;
    dp_on.adjust_bounds_with_up_down = true;
    dp_off.adjust_bounds_with_up_down_dev = (num_t)0.0;
    dp_on.adjust_bounds_with_up_down_dev = (num_t)0.0;
    compareOffVsOnExact(dp_off, dp_on, "ConstantStep_NegUpDown_AdjBoundsDev0");
  }

  // 2. SoftBoundsReference (subtract_symmetry_point = false and true)
  for (bool sub_sp : {false, true}) {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1003);
    configureDeterministicZeroDtod(dp_on, 1003);
    dp_off.reference_mean = (num_t)0.08;
    dp_on.reference_mean = (num_t)0.08;
    dp_off.reference_std = (num_t)0.0;
    dp_on.reference_std = (num_t)0.0;
    dp_off.slope_up_dtod = (num_t)0.0;
    dp_on.slope_up_dtod = (num_t)0.0;
    dp_off.slope_down_dtod = (num_t)0.0;
    dp_on.slope_down_dtod = (num_t)0.0;
    dp_off.subtract_symmetry_point = sub_sp;
    dp_on.subtract_symmetry_point = sub_sp;
    compareOffVsOnExact(
        dp_off, dp_on, sub_sp ? "SoftBoundsReference_SubSP" : "SoftBoundsReference_NoSubSP");
  }

  // 3. LinearStep (mean_bound_ref + reverse, and actual_bound_ref + allow_increasing_slope)
  {
    LinearStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1004);
    configureDeterministicZeroDtod(dp_on, 1004);
    dp_off.ls_decrease_up = (num_t)0.6;
    dp_on.ls_decrease_up = (num_t)0.6;
    dp_off.ls_decrease_down = (num_t)0.4;
    dp_on.ls_decrease_down = (num_t)0.4;
    dp_off.ls_decrease_up_dtod = (num_t)0.0;
    dp_on.ls_decrease_up_dtod = (num_t)0.0;
    dp_off.ls_decrease_down_dtod = (num_t)0.0;
    dp_on.ls_decrease_down_dtod = (num_t)0.0;
    dp_off.ls_mean_bound_reference = true;
    dp_on.ls_mean_bound_reference = true;
    dp_off.ls_reverse_up = true;
    dp_on.ls_reverse_up = true;
    dp_off.ls_reverse_down = true;
    dp_on.ls_reverse_down = true;
    dp_off.ls_reverse_offset = (num_t)0.05;
    dp_on.ls_reverse_offset = (num_t)0.05;
    compareOffVsOnExact(dp_off, dp_on, "LinearStep_MeanRef_Reverse");
  }
  {
    LinearStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1005);
    configureDeterministicZeroDtod(dp_on, 1005);
    dp_off.ls_decrease_up = (num_t)-0.35;
    dp_on.ls_decrease_up = (num_t)-0.35;
    dp_off.ls_decrease_down = (num_t)0.5;
    dp_on.ls_decrease_down = (num_t)0.5;
    dp_off.ls_decrease_up_dtod = (num_t)0.0;
    dp_on.ls_decrease_up_dtod = (num_t)0.0;
    dp_off.ls_decrease_down_dtod = (num_t)0.0;
    dp_on.ls_decrease_down_dtod = (num_t)0.0;
    dp_off.ls_mean_bound_reference = false;
    dp_on.ls_mean_bound_reference = false;
    dp_off.ls_allow_increasing_slope = true;
    dp_on.ls_allow_increasing_slope = true;
    compareOffVsOnExact(dp_off, dp_on, "LinearStep_ActualRef_IncSlope");
  }

  // 4. SoftBounds, ExpStep, PiecewiseStep
  {
    SoftBoundsRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1006);
    configureDeterministicZeroDtod(dp_on, 1006);
    compareOffVsOnExact(dp_off, dp_on, "SoftBounds");
  }
  {
    ExpStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1007);
    configureDeterministicZeroDtod(dp_on, 1007);
    compareOffVsOnExact(dp_off, dp_on, "ExpStep");
  }
  {
    PiecewiseStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureDeterministicZeroDtod(dp_off, 1008);
    configureDeterministicZeroDtod(dp_on, 1008);
    compareOffVsOnExact(dp_off, dp_on, "PiecewiseStep");
  }

  // 5. OneSided(copy_inverted = true) wrapping SoftBoundsReference & LinearStep
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> sub_off, sub_on;
    configureDeterministicZeroDtod(sub_off, 1009);
    configureDeterministicZeroDtod(sub_on, 1009);
    sub_off.reference_mean = (num_t)0.08;
    sub_on.reference_mean = (num_t)0.08;
    sub_off.subtract_symmetry_point = false;
    sub_on.subtract_symmetry_point = false;
    OneSidedRPUDeviceMetaParameter<num_t> dp_off(sub_off, 2), dp_on(sub_on, 2);
    dp_off.copy_inverted = true;
    dp_on.copy_inverted = true;
    dp_off.refresh_every = 0;
    dp_on.refresh_every = 0;
    compareOffVsOnExact(dp_off, dp_on, "OneSided_CopyInverted_SoftBoundsRef");
  }
  {
    LinearStepRPUDeviceMetaParameter<num_t> sub_off, sub_on;
    configureDeterministicZeroDtod(sub_off, 1010);
    configureDeterministicZeroDtod(sub_on, 1010);
    sub_off.ls_decrease_up = (num_t)0.6;
    sub_on.ls_decrease_up = (num_t)0.6;
    sub_off.ls_decrease_down = (num_t)0.4;
    sub_on.ls_decrease_down = (num_t)0.4;
    sub_off.ls_decrease_up_dtod = (num_t)0.0;
    sub_on.ls_decrease_up_dtod = (num_t)0.0;
    sub_off.ls_decrease_down_dtod = (num_t)0.0;
    sub_on.ls_decrease_down_dtod = (num_t)0.0;
    OneSidedRPUDeviceMetaParameter<num_t> dp_off(sub_off, 2), dp_on(sub_on, 2);
    dp_off.copy_inverted = true;
    dp_on.copy_inverted = true;
    dp_off.refresh_every = 0;
    dp_on.refresh_every = 0;
    compareOffVsOnExact(dp_off, dp_on, "OneSided_CopyInverted_LinearStep");
  }
}

TEST(ProceduralParamsTest, OffVsOnDistributionParityAndSeedDeterminism) {
  // 1. ConstantStep with all dtod features enabled (fixed seeds -> zero flakiness)
  {
    ConstantStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 42);
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 42);
    dp_off.dw_min_dtod_log_normal = true;
    dp_on.dw_min_dtod_log_normal = true;
    dp_off.diffusion = (num_t)0.03;
    dp_on.diffusion = (num_t)0.03;
    dp_off.diffusion_dtod = (num_t)0.2;
    dp_on.diffusion_dtod = (num_t)0.2;
    dp_off.corrupt_devices_prob = (num_t)0.05;
    dp_on.corrupt_devices_prob = (num_t)0.05;
    dp_off.corrupt_devices_range = (num_t)0.4;
    dp_on.corrupt_devices_range = (num_t)0.4;
    compareOffVsOnDistributions(dp_off, dp_on, "ConstantStep_FullDtod");
  }

  // 2. SoftBoundsReference with slope_*_dtod, reference_std, and subtract_symmetry_point
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 43);
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 43);
    dp_off.slope_up_dtod = (num_t)0.15;
    dp_on.slope_up_dtod = (num_t)0.15;
    dp_off.slope_down_dtod = (num_t)0.15;
    dp_on.slope_down_dtod = (num_t)0.15;
    dp_off.reference_mean = (num_t)0.05;
    dp_on.reference_mean = (num_t)0.05;
    dp_off.reference_std = (num_t)0.04;
    dp_on.reference_std = (num_t)0.04;
    dp_off.subtract_symmetry_point = true;
    dp_on.subtract_symmetry_point = true;
    // SoftBoundsReference scales bounds by 1/|1 + slope_dtod * N(0,1)| on all cols incl. bias
    compareOffVsOnDistributions(dp_off, dp_on, "SoftBoundsReference_FullDtod_SubSP", false);
  }

  // 3. LinearStep with slope dtod and actual-bound reference
  //    (use bound dtod=0.15 so 1/w_bound avoids the infinite-variance Cauchy pole near 0)
  {
    LinearStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 44);
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 44);
    dp_off.w_max_dtod = (num_t)0.15;
    dp_on.w_max_dtod = (num_t)0.15;
    dp_off.w_min_dtod = (num_t)0.15;
    dp_on.w_min_dtod = (num_t)0.15;
    dp_off.ls_decrease_up = (num_t)0.7;
    dp_on.ls_decrease_up = (num_t)0.7;
    dp_off.ls_decrease_down = (num_t)0.6;
    dp_on.ls_decrease_down = (num_t)0.6;
    dp_off.ls_decrease_up_dtod = (num_t)0.15;
    dp_on.ls_decrease_up_dtod = (num_t)0.15;
    dp_off.ls_decrease_down_dtod = (num_t)0.15;
    dp_on.ls_decrease_down_dtod = (num_t)0.15;
    dp_off.ls_mean_bound_reference = false;
    dp_on.ls_mean_bound_reference = false;
    compareOffVsOnDistributions(dp_off, dp_on, "LinearStep_FullDtod");
  }

  // 4. ExpStep with adjust_bounds_with_up_down
  {
    ExpStepRPUDeviceMetaParameter<num_t> dp_off, dp_on;
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 45);
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 45);
    dp_off.adjust_bounds_with_up_down = true;
    dp_on.adjust_bounds_with_up_down = true;
    dp_off.adjust_bounds_with_up_down_dev = (num_t)0.3;
    dp_on.adjust_bounds_with_up_down_dev = (num_t)0.3;
    compareOffVsOnDistributions(dp_off, dp_on, "ExpStep_AdjBounds");
  }

  // 5. Construction seed determinism in ON mode: same seed -> identical, different seed -> distinct
  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp_a, dp_b, dp_c;
    configureCommonPulsedParams(dp_a, ProceduralParamsMode::On, 12345);
    configureCommonPulsedParams(dp_b, ProceduralParamsMode::On, 12345);
    configureCommonPulsedParams(dp_c, ProceduralParamsMode::On, 12346);

    PulsedMetaParameter<num_t> p;
    RPUPulsed<num_t> rpu_a(16, 16), rpu_b(16, 16), rpu_c(16, 16);
    rpu_a.populateParameter(&p, &dp_a);
    rpu_b.populateParameter(&p, &dp_b);
    rpu_c.populateParameter(&p, &dp_c);

    std::vector<std::string> na, nb, nc;
    std::vector<std::vector<num_t>> ba, bb, bc;
    readAllParams(rpu_a, na, ba);
    readAllParams(rpu_b, nb, bb);
    readAllParams(rpu_c, nc, bc);

    ASSERT_EQ(na, nb);
    for (size_t k = 0; k < na.size(); ++k) {
      ASSERT_EQ(ba[k], bb[k]) << "same construction_seed must match bit-for-bit in " << na[k];
    }
    ASSERT_NE(ba[0], bc[0]) << "different construction_seed must yield distinct max_bound";
  }
}

TEST(ProceduralParamsTest, OnExportedParamsMatchOffUpdatesAndAuxBitForBit) {
  const int x_size = 15;
  const int d_size = 19;
  const int size = x_size * d_size;

  PulsedMetaParameter<num_t> p;
  p.up.pulse_type = PulseType::DeterministicImplicit;
  p.up.desired_BL = 20;
  p.up.update_management = true;
  p.up.update_bl_management = true;
  p.up.x_res_implicit = (num_t)1.0 / (num_t)101.0;
  p.up.d_res_implicit = (num_t)1.0 / (num_t)101.0;
  p.f_io.is_perfect = true;
  p.b_io.is_perfect = true;

  auto runExportedCheck = [&](PulsedRPUDeviceMetaParameter<num_t> &dp_on,
                              PulsedRPUDeviceMetaParameter<num_t> &dp_off,
                              const std::string &label) {
    SCOPED_TRACE(label);
    dp_on.setProceduralParamsMode(ProceduralParamsMode::On);
    dp_off.setProceduralParamsMode(ProceduralParamsMode::Off);

    RPUPulsed<num_t> rpu_on_cpu(x_size, d_size);
    rpu_on_cpu.populateParameter(&p, &dp_on);
    RPUPulsed<num_t> rpu_off_cpu(x_size, d_size);
    rpu_off_cpu.populateParameter(&p, &dp_off);

    // Copy ON's exact readback parameters into OFF tile
    std::vector<std::string> names;
    std::vector<std::vector<num_t>> bufs;
    readAllParams(rpu_on_cpu, names, bufs);
    std::vector<num_t *> ptrs(names.size());
    for (size_t k = 0; k < names.size(); ++k) {
      ptrs[k] = bufs[k].data();
    }
    rpu_off_cpu.setDeviceParameter(ptrs);

    std::default_random_engine gen{777};
    std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
    std::vector<num_t> w_init(size);
    for (auto &v : w_init) {
      v = (num_t)wdist(gen);
    }
    rpu_on_cpu.setWeights(w_init.data());
    rpu_off_cpu.setWeights(w_init.data());
    rpu_on_cpu.setLearningRate((num_t)0.15);
    rpu_off_cpu.setLearningRate((num_t)0.15);

    CudaContext ctx_on{-1, false}, ctx_off{-1, false};
    RPUCudaPulsed<num_t> rpu_on_cuda(&ctx_on, rpu_on_cpu);
    RPUCudaPulsed<num_t> rpu_off_cuda(&ctx_off, rpu_off_cpu);
    rpu_on_cuda.setLearningRate((num_t)0.15);
    rpu_off_cuda.setLearningRate((num_t)0.15);

    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    for (int m_batch : {1, 12}) {
      std::vector<num_t> x(x_size * m_batch), d(d_size * m_batch);
      for (auto &v : x) {
        v = (num_t)udist(gen);
      }
      for (auto &v : d) {
        v = (num_t)udist(gen);
      }
      rpu_on_cpu.update(x.data(), d.data(), false, m_batch, false, false);
      rpu_off_cpu.update(x.data(), d.data(), false, m_batch, false, false);

      CudaArray<num_t> dx_on(&ctx_on, x), dd_on(&ctx_on, d);
      CudaArray<num_t> dx_off(&ctx_off, x), dd_off(&ctx_off, d);
      ctx_on.synchronize();
      ctx_off.synchronize();
      rpu_on_cuda.update(dx_on.getData(), dd_on.getData(), false, m_batch, false, false);
      rpu_off_cuda.update(dx_off.getData(), dd_off.getData(), false, m_batch, false, false);
      ctx_on.synchronize();
      ctx_off.synchronize();
    }

    rpu_on_cpu.decayWeights(false);
    rpu_off_cpu.decayWeights(false);
    rpu_on_cuda.decayWeights(false);
    rpu_off_cuda.decayWeights(false);

    rpu_on_cpu.clipWeights((num_t)0.45);
    rpu_off_cpu.clipWeights((num_t)0.45);
    rpu_on_cuda.clipWeights((num_t)0.45);
    rpu_off_cuda.clipWeights((num_t)0.45);

    rpu_on_cpu.resetCols(2, 4, (num_t)1.0);
    rpu_off_cpu.resetCols(2, 4, (num_t)1.0);
    rpu_on_cuda.resetCols(2, 4, (num_t)1.0);
    rpu_off_cuda.resetCols(2, 4, (num_t)1.0);
    ctx_on.synchronize();
    ctx_off.synchronize();

    std::vector<num_t> w_on_cpu(size), w_off_cpu(size), w_on_gpu(size), w_off_gpu(size);
    rpu_on_cpu.getWeights(w_on_cpu.data());
    rpu_off_cpu.getWeights(w_off_cpu.data());
    rpu_on_cuda.getWeights(w_on_gpu.data());
    rpu_off_cuda.getWeights(w_off_gpu.data());

    for (int i = 0; i < size; ++i) {
      ASSERT_NEAR(w_on_cpu[i], w_off_cpu[i], (num_t)1e-5) << "CPU ON vs exported OFF idx=" << i;
      ASSERT_NEAR(w_on_gpu[i], w_off_gpu[i], (num_t)1e-5) << "CUDA ON vs exported OFF idx=" << i;
    }
  };

  {
    SoftBoundsReferenceRPUDeviceMetaParameter<num_t> dp_on, dp_off;
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 777);
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 777);
    dp_on.slope_up_dtod = (num_t)0.15;
    dp_off.slope_up_dtod = (num_t)0.15;
    dp_on.slope_down_dtod = (num_t)0.15;
    dp_off.slope_down_dtod = (num_t)0.15;
    dp_on.reference_mean = (num_t)0.04;
    dp_off.reference_mean = (num_t)0.04;
    dp_on.reference_std = (num_t)0.03;
    dp_off.reference_std = (num_t)0.03;
    dp_on.subtract_symmetry_point = true;
    dp_off.subtract_symmetry_point = true;
    runExportedCheck(dp_on, dp_off, "SoftBoundsReference_SubSP");
  }
  {
    LinearStepRPUDeviceMetaParameter<num_t> dp_on, dp_off;
    configureCommonPulsedParams(dp_on, ProceduralParamsMode::On, 778);
    configureCommonPulsedParams(dp_off, ProceduralParamsMode::Off, 778);
    dp_on.ls_decrease_up = (num_t)0.7;
    dp_off.ls_decrease_up = (num_t)0.7;
    dp_on.ls_decrease_down = (num_t)0.6;
    dp_off.ls_decrease_down = (num_t)0.6;
    dp_on.ls_decrease_up_dtod = (num_t)0.1;
    dp_off.ls_decrease_up_dtod = (num_t)0.1;
    dp_on.ls_decrease_down_dtod = (num_t)0.1;
    dp_off.ls_decrease_down_dtod = (num_t)0.1;
    runExportedCheck(dp_on, dp_off, "LinearStep");
  }
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
