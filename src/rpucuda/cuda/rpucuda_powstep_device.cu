/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_powstep_device.h"
#include <memory>

namespace RPU {

template <typename T, bool has_write_noise = false> struct UpdateFunctorPowStep {

  using FastOne = std::integral_constant<bool, !has_write_noise>;

  // the division is costly and thus only done once per weight
  T inv_range = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *) {
    T range = (T)par_4.z - (T)par_4.x;
    inv_range = (range != (T)0.0) ? (T)1.0 / range : (T)0.0;
  }

  __device__ __forceinline__ bool isActive() const { return inv_range != (T)0.0; }

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &gamma_down_up,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    T wmin = (T)par_4.x;
    T wmax = (T)par_4.z;
    T scale = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T gamma = (negative > 0) ? ((T)gamma_down_up.y) : ((T)gamma_down_up.x);
    T bound = (negative > 0) ? wmax : wmin;
    T inv_signed_range = (negative > 0) ? inv_range : -inv_range;
    T dw = scale * (T)__powf((bound - w) * inv_signed_range, gamma);
    if (has_noise) {
      w += dw * ((T)1.0 + noise_std_dw * stoch_z);
    } else {
      w += dw;
    }
    w = clampBound(w, wmin, wmax);
  }

  __device__ __forceinline__ void operator()(
      T &apparent_weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,         // min_bound, scale_down, max_bound, scale_up,
      const param2_t gamma_down_up, // gamma_down, gamma_up
      T &persistent_weight,
      const T *write_noise_std,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count); // fixed

    T wmin = par_4.x; // [0]
    T wmax = par_4.z; // [2]
    if (inv_range == (T)0.0) {
      return;
    }
    T uw_std = *write_noise_std;
    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    // negative > 0 means sign < 0 and thus up-direction
    T scale = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);                //[3] (up), [1] (down)
    T gamma = (negative > 0) ? ((T)gamma_down_up.y) : ((T)gamma_down_up.x); // [1] (up), [0] (down)

    // up direction: ((wmax - w) / range) ^ gamma
    // down direction:  ((w - wmin) / range) ^ gamma
    T bound = (negative > 0) ? wmax : wmin;
    T inv_signed_range = (negative > 0) ? inv_range : -inv_range;

    // n is larger 0 in any case. Uses a single loop (not unrolled, and no special case for n == 1),
    // so that the threads of a warp do their pulses together even if their n differs
#pragma unroll 1
    for (int i_updates = 0; i_updates < n; i_updates++) {
      T dw = scale * (T)__powf((bound - w) * inv_signed_range, gamma);
      if (noise_std_dw > (T)0.0) {
        T stoch_value = fastNormal(&local_state);
        stoch_value *= noise_std_dw;
        w += dw * ((T)1.0 + stoch_value);
      } else {
        w += dw;
      }
      // better always check both bounds
      w = (w > wmax) ? wmax : w;
      w = (w < wmin) ? wmin : w;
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

#define ARGS                                                                                       \
  (this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,           \
   par.getName())

#define ADD_KERNELS(FUNCTOR)                                                                       \
  v.push_back(RPU::make_unique<PWUKernelParameterSingleFunctor<T, FUNCTOR, 1>> ARGS);              \
  v.push_back(RPU::make_unique<PWUKernelParameterBatchFunctor<T, FUNCTOR, 1>> ARGS);               \
  v.push_back(RPU::make_unique<PWUKernelParameterBatchSharedFunctor<T, FUNCTOR, 1>> ARGS);         \
  v.push_back(                                                                                     \
      RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputFunctor<T, FUNCTOR, 1>> ARGS);

template <typename T>
pwukpvec_t<T> PowStepRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &par = getPar();
  if (par.usesPersistentWeight()) {
    using F = UpdateFunctorPowStep<T, true>;
    ADD_KERNELS(F);
  } else {
    using F = UpdateFunctorPowStep<T, false>;
    ADD_KERNELS(F);
  }
  return v;
}

#undef ADD_KERNELS
#undef ARGS

template class PowStepRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class PowStepRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class PowStepRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
