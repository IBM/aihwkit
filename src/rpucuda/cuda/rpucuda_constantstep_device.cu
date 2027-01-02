/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_constantstep_device.h"

namespace RPU {

template <typename T> struct UpdateFunctorConstantStepLargeNoise {

  using CanApplyOne = std::true_type;

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    float dw = (negative > 0) ? (float)(par_4.w) : -(float)(par_4.y);
    if (has_noise) {
      w += (T)(dw * (1.0f + (float)noise_std_dw * (float)stoch_z));
    } else {
      w += (T)dw;
    }
    w = clampBound(w, (T)par_4.x, (T)par_4.z);
  }

  __device__ __forceinline__ void operator()(
      T &w,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t par_2,
      T &par_1,
      const T *global_par,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    UNUSED(global_params_count);
    UNUSED(par_1);
    // here we assume that noise_std_dw>0 at least. Need to loop here because noise can be large and
    // hit the boundary and retract again because of sign reverse
    applySamePulses(*this, w, n, negative, par_4, par_2, global_par, noise_std_dw, local_state);
  }
};

#define ARGS(NAME)                                                                                 \
  (this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,           \
   getPar().getName() + #NAME)

template <typename T>
pwukpvec_t<T> ConstantStepRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;

  if (this->isProceduralParams()) {
    procedural::NoExtraParamGen gen{};
    if (getPar().dw_min_std > (T)0.33) {
      addProceduralFunctorKernels<
          T, UpdateFunctorConstantStepLargeNoise<T>, 1, procedural::NoExtraParamGen>(
          v, gen, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans,
          up, getPar().getName() + "FunctorLargeNoise");
    } else {
      addProceduralFunctorKernels<T, UpdateFunctorConstantStep<T>, 1, procedural::NoExtraParamGen>(
          v, gen, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans,
          up, getPar().getName() + "Functor");
    }
    return v;
  }

  if (getPar().dw_min_std > (T)0.33) { // 3 sigma
    addFunctorKernels<T, UpdateFunctorConstantStepLargeNoise<T>, 1>(
        v, this->context_, this->x_size_, this->d_size_, m_batch, nK32, use_bo64, out_trans, up,
        getPar().getName() + "FunctorLargeNoise");
  } else {
    // use summing approximation is save in this case
    // Update functor and kernels are in pwu_kernels.h
    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchSharedFunctor<T, UpdateFunctorConstantStep<T>, 1>>
            ARGS(Functor));
    v.push_back(
        RPU::make_unique<
            PWUKernelParameterBatchSharedWeightOutputFunctor<T, UpdateFunctorConstantStep<T>, 1>>
            ARGS(Functor));
    v.push_back(
        RPU::make_unique<PWUKernelParameterBatchFunctor<T, UpdateFunctorConstantStep<T>, 1>> ARGS(
            Functor));

    v.push_back(
        RPU::make_unique<PWUKernelParameterSingleFunctor<T, UpdateFunctorConstantStep<T>, 1>> ARGS(
            Functor));
    v.push_back(
        RPU::make_unique<PWUKernelParameterOneHotFunctor<T, UpdateFunctorConstantStep<T>, 1>> ARGS(
            Functor));
    v.push_back(RPU::make_unique<PWUKernelParameterBatchSharedSum<T>> ARGS(Sum));
    v.push_back(RPU::make_unique<PWUKernelParameterBatchSharedSumBoundCheck<T>> ARGS(SumBC));

    v.push_back(RPU::make_unique<PWUKernelParameterBatchSum<T>> ARGS(Sum));
    v.push_back(RPU::make_unique<PWUKernelParameterBatchSumBoundCheck<T>> ARGS(SumBC));
  }

  return v;
}

#undef ARGS

template class ConstantStepRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class ConstantStepRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class ConstantStepRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
