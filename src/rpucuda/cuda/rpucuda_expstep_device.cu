/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_expstep_device.h"

namespace RPU {
namespace {
template <typename T> struct UpdateFunctorExpStep {

  // y = 1 - A * exp(gamma * z) with z = 2 * w / (wmax - wmin) * a + b is written as
  // y = 1 - factor * exp(slope * w), where factor and slope are only computed once per weight
  T factor_up = (T)0.0;
  T factor_down = (T)0.0;
  T slope_up = (T)0.0;
  T slope_down = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *global_pars) {
    // global_pars order (A_down, A_up, gamma_down, gamma_up, a, b, write noise, ..)
    T b_diff = (T)par_4.z - (T)par_4.x;
    T z_slope = (b_diff > (T)0.0) ? (T)2.0 * global_pars[4] / b_diff : (T)0.0;
    factor_up = global_pars[1] * (T)__expf(global_pars[3] * global_pars[5]);
    factor_down = global_pars[0] * (T)__expf(-global_pars[2] * global_pars[5]);
    slope_up = global_pars[3] * z_slope;
    slope_down = -global_pars[2] * z_slope;
  }

  __device__ __forceinline__ bool
  canUseFastOne(const param4_t &par_4, const T *global_pars) const {
    return !(global_pars[6] > (T)0.0) && ((T)par_4.z > (T)par_4.x);
  }

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T factor = (negative > 0) ? factor_up : factor_down;
    T slope = (negative > 0) ? slope_up : slope_down;
    T y = (T)1.0 - factor * (T)__expf(slope * w);
    if (y > (T)0.0) {
      if (has_noise) {
        w += y * ((T)1.0 + noise_std_dw * stoch_z) * dw;
      } else {
        w += y * dw;
      }
      w = clampBound(w, (T)par_4.x, (T)par_4.z);
    }
  }

  __device__ __forceinline__ void operator()(
      T &apparent_weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t par_2,
      T &persistent_weight,
      const T *global_pars,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state)

  {
    UNUSED(par_2);               // no used here
    UNUSED(global_params_count); // fixed anyway
    // par_4 order (min_bound, scale_down, max_bound, scale_up )

    T uw_std = global_pars[6];
    T wmax = par_4.z; //[2];
    T wmin = par_4.x; //[0];
    if (wmax <= wmin) {
      return; // only do something when bounds make sense
    }

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    // negative > 0 means going up here ...
    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y); // [3], [1]
    T factor = (negative > 0) ? factor_up : factor_down;
    T slope = (negative > 0) ? slope_up : slope_down;

    // n is larger 0 in any case. Uses a single loop (not unrolled, and no special case for n == 1),
    // so that the threads of a warp do their pulses together even if their n differs
#pragma unroll 1
    for (int i_updates = 0; i_updates < n; i_updates++) {
      T y = (T)1.0 - factor * (T)__expf(slope * w);
      if (y > (T)0.0) {
        if (noise_std_dw > (T)0.0) {
          T stoch_value = fastNormal(&local_state);
          stoch_value *= noise_std_dw;
          w += y * (stoch_value + (T)1.0) * dw;
        } else {
          w += y * dw;
        }
        w = (w > wmax) ? wmax : w;
        w = (w < wmin) ? wmin : w;
      }
    }

    // add update write noise onto apparent weight
    if (use_persistent) {
      persistent_weight = w;
      T stoch_value = fastNormal(&local_state);
      apparent_weight = w + uw_std * stoch_value;
    } else {
      apparent_weight = w;
    }
  }
};

template <typename T> struct UpdateFunctorExpStepComplexNoise {

  // y = 1 - A * exp(gamma * z) with z = 2 * w / (wmax - wmin) * a + b is written as
  // y = 1 - factor * exp(slope * w), where factor and slope are only computed once per weight
  T factor_up = (T)0.0;
  T factor_down = (T)0.0;
  T slope_up = (T)0.0;
  T slope_down = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *global_pars) {
    // global_pars order (A_down, A_up, gamma_down, gamma_up, a, b, write noise, ..)
    T b_diff = (T)par_4.z - (T)par_4.x;
    T z_slope = (b_diff > (T)0.0) ? (T)2.0 * global_pars[4] / b_diff : (T)0.0;
    factor_up = global_pars[1] * (T)__expf(global_pars[3] * global_pars[5]);
    factor_down = global_pars[0] * (T)__expf(-global_pars[2] * global_pars[5]);
    slope_up = global_pars[3] * z_slope;
    slope_down = -global_pars[2] * z_slope;
  }

  __device__ __forceinline__ bool
  canUseFastOne(const param4_t &par_4, const T *global_pars) const {
    return !(global_pars[6] > (T)0.0) && ((T)par_4.z > (T)par_4.x);
  }

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &,
      const T *global_pars,
      T noise_std_dw,
      T stoch_z) const {
    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T factor = (negative > 0) ? factor_up : factor_down;
    T slope = (negative > 0) ? slope_up : slope_down;
    T y = (T)1.0 - factor * (T)__expf(slope * w);
    if (y > (T)0.0) {
      T dw_act = y * dw;
      if (has_noise) {
        T dw_std_add = global_pars[7];
        T dw_std_slope = global_pars[8];
        w += dw_act + stoch_z * noise_std_dw * (fabs(dw_act) + dw_std_add + dw_std_slope * fabs(w));
      } else {
        w += dw_act;
      }
      w = clampBound(w, (T)par_4.x, (T)par_4.z);
    }
  }

  __device__ __forceinline__ void operator()(
      T &apparent_weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t par_2,
      T &persistent_weight,
      const T *global_pars,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state)

  {
    UNUSED(par_2);               // no used here
    UNUSED(global_params_count); // fixed anyway
    // par_4 order (min_bound, scale_down, max_bound, scale_up )

    T uw_std = global_pars[6];
    T dw_std_add = global_pars[7];
    T dw_std_slope = global_pars[8];
    T wmax = par_4.z; //[2];
    T wmin = par_4.x; //[0];
    if (wmax <= wmin) {
      return; // only do something when bounds make sense
    }

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    // negative > 0 means going up here ...
    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y); // [3], [1]
    T factor = (negative > 0) ? factor_up : factor_down;
    T slope = (negative > 0) ? slope_up : slope_down;

    // n is larger 0 in any case. Uses a single loop (not unrolled, and no special case for n == 1),
    // so that the threads of a warp do their pulses together even if their n differs
#pragma unroll 1
    for (int i_updates = 0; i_updates < n; i_updates++) {
      T y = (T)1.0 - factor * (T)__expf(slope * w);
      if (y > (T)0.0) {
        T dw_act = y * dw;
        T stoch_value = fastNormal(&local_state);
        stoch_value *= noise_std_dw * (fabs(dw_act) + dw_std_add + dw_std_slope * fabs(w));
        w += dw_act + stoch_value;
        w = (w > wmax) ? wmax : w;
        w = (w < wmin) ? wmin : w;
      }
    }

    // add update write noise onto apparent weight
    if (use_persistent) {
      persistent_weight = w;
      T stoch_value = fastNormal(&local_state);
      apparent_weight = w + uw_std * stoch_value;
    } else {
      apparent_weight = w;
    }
  }
};

} // namespace

template <typename T>
pwukpvec_t<T> ExpStepRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &pars = getPar();

  if (pars.hasComplexNoise()) {
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterSingleFunctor<T, UpdateFunctorExpStepComplexNoise<T>, 9>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchFunctor<T, UpdateFunctorExpStepComplexNoise<T>, 9>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchSharedFunctor<T, UpdateFunctorExpStepComplexNoise<T>, 9>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputFunctor<
            T, UpdateFunctorExpStepComplexNoise<T>, 9>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

  } else {
    v.push_back(
        RPU::make_unique<PWUKernelParameterSingleFunctor<T, UpdateFunctorExpStep<T>, 7>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchFunctor<T, UpdateFunctorExpStep<T>, 7>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchSharedFunctor<T, UpdateFunctorExpStep<T>, 7>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));

    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchSharedWeightOutputFunctor<T, UpdateFunctorExpStep<T>, 7>>(
            this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
            pars.getName()));
  }
  return v;
}

template class ExpStepRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class ExpStepRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class ExpStepRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
