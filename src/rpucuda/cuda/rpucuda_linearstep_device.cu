/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_linearstep_device.h"
#include <memory>

namespace RPU {

template <typename T, bool has_write_noise = false> struct UpdateFunctorLinearStepMult {

  using CanApplyOne = std::integral_constant<bool, !has_write_noise>;

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &lin_slope,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    T lin_dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T lin_a = (negative > 0) ? ((T)lin_slope.y) : (-(T)lin_slope.x);
    if (has_noise) {
      w += (lin_a * w + lin_dw) * ((T)1.0 + noise_std_dw * stoch_z);
    } else {
      w += lin_a * w + lin_dw;
    }
    w = clampBound(w, (T)par_4.x, (T)par_4.z);
  }

  __device__ __forceinline__ void operator()(
      T &apparent_weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t lin_slope,
      T &persistent_weight,
      const T *write_noise_std,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count); // fixed
    T uw_std = *write_noise_std;

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    applySamePulses(
        *this, w, n, negative, par_4, lin_slope, write_noise_std, noise_std_dw, local_state);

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

template <typename T, bool has_write_noise = false> struct UpdateFunctorLinearStepAdd {

  using CanApplyOne = std::integral_constant<bool, !has_write_noise>;

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &lin_slope,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    T lin_dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T lin_a = (negative > 0) ? ((T)lin_slope.y) : (-(T)lin_slope.x);
    if (has_noise) {
      w += lin_a * w + lin_dw * ((T)1.0 + noise_std_dw * stoch_z);
    } else {
      w += lin_a * w + lin_dw;
    }
    w = clampBound(w, (T)par_4.x, (T)par_4.z);
  }

  __device__ __forceinline__ void operator()(
      T &apparent_weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t lin_slope,
      T &persistent_weight,
      const T *write_noise_std,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count); // fixed

    T uw_std = *write_noise_std;

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    applySamePulses(
        *this, w, n, negative, par_4, lin_slope, write_noise_std, noise_std_dw, local_state);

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

template <typename T>
pwukpvec_t<T> LinearStepRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &par = getPar();
  const bool has_wn = par.usesPersistentWeight();
  if (this->isProceduralParams()) {
    procedural::LinearStepParamGen gen;
    gen.ls_decrease_up = (float)par.ls_decrease_up;
    gen.ls_decrease_down = (float)par.ls_decrease_down;
    gen.ls_decrease_up_dtod = (float)par.ls_decrease_up_dtod;
    gen.ls_decrease_down_dtod = (float)par.ls_decrease_down_dtod;
    gen.ls_reverse_offset = (float)par.ls_reverse_offset;
    uint32_t f = 0u;
    if (par.ls_allow_increasing_slope) {
      f |= procedural::LinearStepParamGen::kAllowIncSlope;
    }
    if (par.ls_mean_bound_reference) {
      f |= procedural::LinearStepParamGen::kMeanBoundRef;
    }
    if (par.ls_reverse_up) {
      f |= procedural::LinearStepParamGen::kReverseUp;
    }
    if (par.ls_reverse_down) {
      f |= procedural::LinearStepParamGen::kReverseDown;
    }
    gen.ls_flags = f;
    if (par.ls_mult_noise) {
      addWriteNoiseProceduralFunctorKernels<
          T, UpdateFunctorLinearStepMult, 1, procedural::LinearStepParamGen>(
          v, has_wn, gen, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64,
          out_trans, up, par.getName());
    } else {
      addWriteNoiseProceduralFunctorKernels<
          T, UpdateFunctorLinearStepAdd, 1, procedural::LinearStepParamGen>(
          v, has_wn, gen, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64,
          out_trans, up, par.getName());
    }
    return v;
  }
  if (par.ls_mult_noise) {
    addWriteNoiseFunctorKernels<T, UpdateFunctorLinearStepMult, 1>(
        v, has_wn, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans,
        up, par.getName());
  } else {
    addWriteNoiseFunctorKernels<T, UpdateFunctorLinearStepAdd, 1>(
        v, has_wn, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans,
        up, par.getName());
  }
  return v;
}

template class LinearStepRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class LinearStepRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class LinearStepRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
