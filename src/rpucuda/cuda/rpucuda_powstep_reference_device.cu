/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_powstep_reference_device.h"
#include <memory>

namespace RPU {

template <typename T> struct UpdateFunctorPowStepReference {

  // the division is costly and thus only done once per weight
  T inv_range = (T)0.0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *) {
    T range = (T)par_4.z - (T)par_4.x;
    inv_range = (range != (T)0.0) ? (T)1.0 / range : (T)0.0;
  }

  using CanApplyOne = std::true_type;

  __device__ __forceinline__ bool isActive() const { return inv_range != (T)0.0; }

  __device__ __forceinline__ void
  enterWeight(T &w, const param4_t &par_4, const param2_t &, const T &ref) const {
    w = clampBound(w + ref, (T)par_4.x, (T)par_4.z);
  }

  __device__ __forceinline__ T getApparentWeight(T w, const param2_t &, const T &ref) const {
    return w - ref;
  }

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
      T &weight,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,         // min_bound, scale_down, max_bound, scale_up,
      const param2_t gamma_down_up, // gamma_down, gamma_up
      T &ref,
      const T *global_par,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count); // fixed

    T wmin = par_4.x; // [0]
    T wmax = par_4.z; // [2]
    if (inv_range == (T)0.0) {
      return;
    }
    // first add reference (needs to be a copy, so that the weight is kept in a register)
    T w = weight + ref;
    // the weight might be set beyond the bounds, where the power function would be NaN
    w = (w > wmax) ? wmax : w;
    w = (w < wmin) ? wmin : w;

    applySamePulses(
        *this, w, n, negative, par_4, gamma_down_up, global_par, noise_std_dw, local_state);

    // subtract reference again
    weight = w - ref;
  }
};

template <typename T>
pwukpvec_t<T> PowStepReferenceRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &par = getPar();
  addFunctorKernels<T, UpdateFunctorPowStepReference<T>, 1>(
      v, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
      par.getName());

  return v;
}

template class PowStepReferenceRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class PowStepReferenceRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class PowStepReferenceRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
