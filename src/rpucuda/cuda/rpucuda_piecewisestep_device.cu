/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_piecewisestep_device.h"
#include <memory>

namespace RPU {

namespace {

// expects global_params_count to be factor of two: 16 32 64 etc
// -- first half is piecewise up, second piecewise down
// -- last value of halves is reserved for n_points and write_std
template <typename T, int global_params_count_, bool has_write_noise = false>
struct UpdateFunctorPiecewiseStep {

  using CanApplyOne = std::integral_constant<bool, !has_write_noise>;

  // only done once per weight
  T sections_per_weight = (T)0.0;
  int last_section = 0;

  __device__ __forceinline__ void prepare(const param4_t &par_4, const T *global_pars) {
    // number of sections is the number of nodes minus one, and might be zero
    T n_sections = global_pars[global_params_count_ / 2 - 1] - (T)1.0;
    T w_range = (T)par_4.z - (T)par_4.x;
    sections_per_weight = (w_range > (T)0.0) ? n_sections / w_range : (T)0.0;
    last_section = MAX((int)((float)n_sections + 0.5f) - 1, 0);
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
    const T *piecewise_vec =
        (negative > 0) ? global_pars : global_pars + (size_t)global_params_count_ / 2;
    const T scale = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    const T wmin = (T)par_4.x;
    const T wmax = (T)par_4.z;
    // interpolate between the two closest nodes
    T w_scaled = MAX((w - wmin) * sections_per_weight, (T)0.0);
    int w_index = MIN((int)w_scaled, last_section);
    T t = MIN(w_scaled - (T)w_index, (T)1.0); // convex fraction
    T dw = scale * (((T)1.0 - t) * piecewise_vec[w_index] + t * piecewise_vec[w_index + 1]);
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
      const param4_t par_4,
      const param2_t par_2,
      T &persistent_weight,
      const T *global_pars,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    const T uw_std = global_pars[global_params_count - 1]; // always last

    const bool use_persistent = uw_std > (T)0.0;
    // needs to be a copy. With a reference, the weight could not be kept in a register
    T w = use_persistent ? persistent_weight : apparent_weight;

    applySamePulses(*this, w, n, negative, par_4, par_2, global_pars, noise_std_dw, local_state);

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

template <typename T, bool has_write_noise>
using UpdateFunctorPiecewiseStep32 = UpdateFunctorPiecewiseStep<T, 32, has_write_noise>;
template <typename T, bool has_write_noise>
using UpdateFunctorPiecewiseStep64 = UpdateFunctorPiecewiseStep<T, 64, has_write_noise>;
template <typename T, bool has_write_noise>
using UpdateFunctorPiecewiseStep128 = UpdateFunctorPiecewiseStep<T, 128, has_write_noise>;

#define ADD_KERNELS(GC)                                                                            \
  if (this->isProceduralParams()) {                                                                \
    procedural::NoExtraParamGen gen{};                                                             \
    addWriteNoiseProceduralFunctorKernels<                                                         \
        T, UpdateFunctorPiecewiseStep##GC, GC, procedural::NoExtraParamGen>(                       \
        v, has_wn, gen, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64,     \
        out_trans, up, par.getName());                                                             \
  } else {                                                                                         \
    addWriteNoiseFunctorKernels<T, UpdateFunctorPiecewiseStep##GC, GC>(                            \
        v, has_wn, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64,          \
        out_trans, up, par.getName());                                                             \
  }

template <typename T>
pwukpvec_t<T> PiecewiseStepRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;
  const auto &par = getPar();
  const bool has_wn = par.usesPersistentWeight();

  switch (gp_count_) {
  case 32:
    ADD_KERNELS(32);
    break;
  case 64:
    ADD_KERNELS(64);
    break;
  case 128:
    ADD_KERNELS(128);
    break;
  default:
    RPU_FATAL("Number of interpolation nodes (" << gp_count_ << ") not supported for GPU.");
  }
  return v;
}

#undef ADD_KERNELS

template class PiecewiseStepRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class PiecewiseStepRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class PiecewiseStepRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
