/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_softbounds_reference_device.h"
#include <memory>

namespace RPU {

template <typename T> struct UpdateFunctorSoftBoundsReferenceMult {

  // the divisions are costly and thus only done once per weight
  T slope_down = (T)0.0;
  T slope_up = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *) {
    T wmin = par_4.x; // [0]
    T wmax = par_4.z; // [2]
    slope_down = (wmin < (T)0.0) ? (T)par_4.y / wmin : (T)0.0;
    slope_up = (wmax > (T)0.0) ? -(T)par_4.w / wmax : (T)0.0;
  }

  __device__ __forceinline__ bool canUseFastOne(const param4_t &, const T *write_noise_std) const {
    return !(*write_noise_std > (T)0.0);
  }

  __device__ __forceinline__ void
  enterWeight(T &w, const param4_t &, const param2_t &reference_2, const T &) const {
    w += (T)reference_2.x;
  }

  __device__ __forceinline__ T
  getApparentWeight(T w, const param2_t &reference_2, const T &) const {
    return w - (T)reference_2.x;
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
    T lin_dw = (negative == 0) ? -(T)par_4.y : (T)par_4.w;
    T lin_a = (negative == 0) ? slope_down : slope_up;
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
      const param2_t reference_2,
      T &persistent_weight,
      const T *write_noise_std,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count); // fixed

    T uw_std = *write_noise_std;
    T wmax = par_4.z; // [2]
    T wmin = par_4.x; // [0]

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;
    T ref = reference_2.x;

    // negative > 0 means going up here ...
    T lin_dw = (negative == 0) ? -(T)par_4.y : (T)par_4.w;
    T lin_a = (negative == 0) ? slope_down : slope_up;

    w += ref;

    // n is larger 0 in any case. Uses a single loop (not unrolled, and no special case for n == 1),
    // so that the threads of a warp do their pulses together even if their n differs
#pragma unroll 1
    for (int i_updates = 0; i_updates < n; i_updates++) {
      if (noise_std_dw > (T)0.0) {
        T stoch_value = fastNormal(&local_state);
        stoch_value *= noise_std_dw;
        w += (lin_a * w + lin_dw) * ((T)1.0 + stoch_value);
      } else {
        w += lin_a * w + lin_dw;
      }
      // better always check both bounds
      w = (w > wmax) ? wmax : w;
      w = (w < wmin) ? wmin : w;
    }

    w -= ref;

    if (use_persistent) {
      persistent_weight = w;
      T stoch_value = fastNormal(&local_state);
      apparent_weight = w + uw_std * stoch_value;
    } else {
      apparent_weight = w;
    }
  }
};

template <typename T> struct UpdateFunctorSoftBoundsReferenceAdd {

  // the divisions are costly and thus only done once per weight
  T slope_down = (T)0.0;
  T slope_up = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *) {
    T wmin = par_4.x; // [0]
    T wmax = par_4.z; // [2]
    slope_down = (wmin < (T)0.0) ? (T)par_4.y / wmin : (T)0.0;
    slope_up = (wmax > (T)0.0) ? -(T)par_4.w / wmax : (T)0.0;
  }

  __device__ __forceinline__ bool canUseFastOne(const param4_t &, const T *write_noise_std) const {
    return !(*write_noise_std > (T)0.0);
  }

  __device__ __forceinline__ void
  enterWeight(T &w, const param4_t &, const param2_t &reference_2, const T &) const {
    w += (T)reference_2.x;
  }

  __device__ __forceinline__ T
  getApparentWeight(T w, const param2_t &reference_2, const T &) const {
    return w - (T)reference_2.x;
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
    T lin_dw = (negative == 0) ? -(T)par_4.y : (T)par_4.w;
    T lin_a = (negative == 0) ? slope_down : slope_up;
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
      const param2_t reference_2,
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
    T wmax = par_4.z; // [2]
    T wmin = par_4.x; // [0]
    T ref = reference_2.x;

    // negative > 0 means going up here ...
    T lin_dw = (negative == 0) ? -(T)par_4.y : (T)par_4.w;
    T lin_a = (negative == 0) ? slope_down : slope_up;

    w += ref;

    // n is larger 0 in any case. Uses a single loop (not unrolled, and no special case for n == 1),
    // so that the threads of a warp do their pulses together even if their n differs
#pragma unroll 1
    for (int i_updates = 0; i_updates < n; i_updates++) {
      if (noise_std_dw > (T)0.0) {
        T stoch_value = fastNormal(&local_state);
        stoch_value *= noise_std_dw;
        w += lin_a * w + lin_dw * ((T)1.0 + stoch_value);
      } else {
        w += lin_a * w + lin_dw;
      }
      // better always check both bounds
      w = (w > wmax) ? wmax : w;
      w = (w < wmin) ? wmin : w;
    }

    w -= ref;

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

template <typename T>
pwukpvec_t<T> SoftBoundsReferenceRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &par = getPar();
  if (par.mult_noise) {
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterSingleFunctor<T, UpdateFunctorSoftBoundsReferenceMult<T>, 1>> ARGS);
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchFunctor<T, UpdateFunctorSoftBoundsReferenceMult<T>, 1>> ARGS);
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchSharedFunctor<T, UpdateFunctorSoftBoundsReferenceMult<T>, 1>>
            ARGS);
    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputFunctor<
            T, UpdateFunctorSoftBoundsReferenceMult<T>, 1>> ARGS);

  } else {

    v.push_back(
        RPU::make_unique<
            PWUKernelParameterSingleFunctor<T, UpdateFunctorSoftBoundsReferenceAdd<T>, 1>> ARGS);
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchFunctor<T, UpdateFunctorSoftBoundsReferenceAdd<T>, 1>> ARGS);
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchSharedFunctor<T, UpdateFunctorSoftBoundsReferenceAdd<T>, 1>>
            ARGS);
    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputFunctor<
            T, UpdateFunctorSoftBoundsReferenceAdd<T>, 1>> ARGS);
  }
  return v;
}

#undef ARGS

template class SoftBoundsReferenceRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class SoftBoundsReferenceRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class SoftBoundsReferenceRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
