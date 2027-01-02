/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_math_util.h"
#include "io_iterator.h"
#include "pulsed_weight_updater.h"
#include "pwu_kernel_parameter.h"
#include "rpucuda_pulsed_device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>

namespace RPU {

/****************************************************************************************************************/
/* PULSEDWEIGHTUPDATER */
/******************************************************************************************************************/

template <typename T>
PulsedWeightUpdater<T>::PulsedWeightUpdater(CudaContextPtr c, int x_size, int d_size)
    : context_{c}, x_size_{x_size}, d_size_{d_size}

{
  blm_ = RPU::make_unique<BitLineMaker<T>>(c, x_size, d_size);

  up_context_ = nullptr;
  is_async_update_ = false;
};

template <typename T>
void PulsedWeightUpdater<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {

  RPU::state_t state;
  context_->synchronize();

  RPU::insert(state, "is_async_update", is_async_update_);
  RPU::insert(state, "update_count", update_count_);
  RPU::insert(state, "verbose", verbose_);

  blm_->dumpExtra(state, "blm");

  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void PulsedWeightUpdater<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {

  context_->synchronize();
  auto state = RPU::selectWithPrefix(extra, prefix);

  RPU::load(state, "is_async_update", is_async_update_, strict);
  RPU::load(state, "update_count", update_count_, strict);
  RPU::load(state, "verbose", verbose_, strict);

  blm_->loadExtra(state, "blm", strict);
}

template <typename T>
pwukpvec_t<T> PulsedWeightUpdater<T>::getValidUpdateKernels(
    PulsedRPUDeviceCudaBase<T> *rpucuda_device,
    int m_batch,
    const PulsedUpdateMetaParameter<T> &up,
    int one_hot_size) {
  pwukpvec_t<T> v;
  pwukpvec_t<T> v_one_hot;
  for (int use_bo64 : {1, 0}) { // omit 2 (ie bo64 translation)
    for (int out_trans : {true, false}) {

      pwukpvec_t<T> v2 =
          rpucuda_device->getUpdateKernels(m_batch, up.getNK32Default(), use_bo64, out_trans, up);
      for (int i = 0; i < v2.size(); i++) {
        if (v2[i]->isValid()) {
          (v2[i]->isOneHot() ? v_one_hot : v).push_back(v2[i]);
        }
      }
    }
  }
  if (one_hot_size > 0 && v_one_hot.size() > 0) {
    if (m_batch <= one_hot_size) {
      return v_one_hot; // each weight is written once at most: much faster than the general kernels
    }
    // The vectors write some weights several times. For small matrices and many vectors (e.g. the
    // first convolutions), the packed formats can be faster, which is decided by the tuning.
    v.insert(v.begin(), v_one_hot.begin(), v_one_hot.end());
  }
  return v;
}

template <typename T> void PulsedWeightUpdater<T>::makeUpdateAsync() {
  if (!is_async_update_) {
    is_async_update_ = true;
    up_context_ = RPU::make_unique<CudaContext>(context_->getGPUId());
  }
}

template <typename T> void PulsedWeightUpdater<T>::waitForUpdateCalculations() {
  if (is_async_update_) {
    // use the up_context event for it because context_ might be shared
    context_->recordWaitEvent(up_context_->getStream(), up_context_->getEvent());
  }
}

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void PulsedWeightUpdater<T>::executeUpdate(
    pwukp_t<T> kpars,
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    T *dev_weights,
    PulsedRPUDeviceCudaBase<T> *rpucuda_device,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    const int m_batch,
    const bool x_trans_in,
    const bool d_trans_in) {

  T pc_lr = rpucuda_device->getPulseCountLearningRate(lr, m_batch, up);
  int wo_batch_start = 0;
  int wo_every = 0;
  if (kpars->getUseBo64() > 0 && up.update_bl_management && pc_lr != (T)0.0) {
    rpucuda_device->getWeightOutputSignalParams(m_batch, up, wo_batch_start, wo_every);
  }
  blm_->makeCounts(
      x_in, d_in, up, rpucuda_device->getWeightGranularity(), pc_lr, m_batch, x_trans_in,
      d_trans_in, kpars->getOutTrans(), kpars->getUseBo64(), kpars->getImplicitPulses(),
      kpars->isOneHot(), wo_batch_start, wo_every);

  CudaContextPtr c = context_;
  if (is_async_update_) {
    up_context_->recordWaitEvent(context_->getStream(), context_->getEvent());
    c = &*up_context_;
  }
  // the original learninig rate needs to be passed
  rpucuda_device->runUpdateKernel(
      kpars, c, dev_weights, m_batch, &*blm_, up, lr, c->getRandomStates(kpars->getNStates()));
}

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void PulsedWeightUpdater<T>::tuneUpdate(
    pwukp_t<T> &opt_kernel_pars,
    pwukpvec_t<T> &v,
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    T *dev_weights,
    PulsedRPUDeviceCudaBase<T> *rpucuda_device,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    const int m_batch,
    const bool x_trans_in,
    const bool d_trans_in) {
  bool is_async_update = is_async_update_;
  is_async_update_ = false;

  CUDA_TIMING_INIT;
  const int nrounds = 2;
  const int nrepeats = 2;

  CudaArray<T> dev_tmp_weights(context_, x_size_ * d_size_);

  auto *tmp_device = rpucuda_device->clone();

  PulsedUpdateMetaParameter<T> up_tuning(up);
  up_tuning._currently_tuning = true;

  dev_tmp_weights.assignFromDevice(dev_weights);
  context_->synchronizeDevice(); // maybe other streams exist.

  for (auto &kpars : v) {
    kpars->timing = std::numeric_limits<T>::max();
  }

  // Take the fastest run of each kernel. All kernels are tried in turn, so that none of them has a
  // disadvantage if the GPU is slower in the beginning (e.g. because of a low clock rate).
  for (int i_round = 0; i_round < nrounds; i_round++) {
    for (auto &kpars : v) {
      // The first run is not used: a change of the kernel might need to (re-)allocate the pulse
      // buffers, set up more random states, or load the code of the kernel.
      for (int i = 0; i < nrepeats + 1; i++) {
        CUDA_TIMING_START(context_);
        this->executeUpdate(
            kpars, x_in, d_in, dev_tmp_weights.getData(), tmp_device, up_tuning, lr, m_batch,
            x_trans_in, d_trans_in);
        CUDA_TIMING_STOP_NO_OUTPUT(context_);
        if (i > 0) {
          kpars->timing = MIN(kpars->timing, (T)milliseconds);
        }
      }
    }
  }

  int min_i = 0;
  for (int k = 0; k < v.size(); k++) {
    if (verbose_ > 1) {
      std::cout << "\t" << BOLD_ON << v[k]->getName() << ": " << v[k]->timing << " msec" << BOLD_OFF
                << std::endl;
    }
    if (v[k]->timing < v[min_i]->timing) {
      min_i = k;
    }
  }

  CUDA_TIMING_DESTROY;
  is_async_update_ = is_async_update;

  opt_kernel_pars = v[min_i];

  delete tmp_device;

  if (verbose_ > 0) {
    std::cout << "UpdateTuner: Using " << opt_kernel_pars->getName() << " for PWU ["
              << opt_kernel_pars->timing << "]." << std::endl;
  }
  DEBUG_OUT(
      "UpdateTuner: Using " << opt_kernel_pars->getName() << " for PWU [" << opt_kernel_pars->timing
                            << "].");
  DEBUG_CALL(opt_kernel_pars->print());
}

template <typename T>
template <typename InputIteratorT>
const T *PulsedWeightUpdater<T>::copyIterator2Buffer(InputIteratorT vec, T *buffer, int size) {
  RPU::math::copyWithIterator(context_, buffer, vec, size);

  return buffer;
}

template <>
template <>
const float *
PulsedWeightUpdater<float>::copyIterator2Buffer(const float *vec, float *buffer, int size) {
  return vec;
}

#ifdef RPU_USE_DOUBLE
template <>
template <>
const double *
PulsedWeightUpdater<double>::copyIterator2Buffer(const double *vec, double *buffer, int size) {
  return vec;
}
#endif

#ifdef RPU_USE_FP16
template <>
template <>
const half_t *
PulsedWeightUpdater<half_t>::copyIterator2Buffer(const half_t *vec, half_t *buffer, int size) {
  return vec;
}
#endif

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void PulsedWeightUpdater<T>::doFPupdate(
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    T *dev_weights,
    const T lr,
    const int m_batch,
    const bool x_trans,
    const bool d_trans,
    const T beta) {

  T *fpx_buffer = context_->template getSharedBuffer<T>(RPU_BUFFER_IN, x_size_ * m_batch);
  T *fpd_buffer = context_->template getSharedBuffer<T>(RPU_BUFFER_OUT, d_size_ * m_batch);

  const T *x_out = copyIterator2Buffer(x_in, fpx_buffer, x_size_ * m_batch);
  const T *d_out = copyIterator2Buffer(d_in, fpd_buffer, d_size_ * m_batch);

  if (m_batch == 1 && beta == (T)1.0) {
    RPU::math::ger<T>(context_, d_size_, x_size_, -lr, d_out, 1, x_out, 1, dev_weights, d_size_);
  } else {

    RPU::math::gemm<T>(
        context_, d_trans, !x_trans,
        d_size_, // M
        x_size_, // N
        m_batch, // K
        -lr, d_out, d_trans ? m_batch : d_size_, x_out, x_trans ? m_batch : x_size_, beta,
        dev_weights, d_size_);
  }
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_IN);
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_OUT);
}

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void PulsedWeightUpdater<T>::doDirectUpdate(
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    AbstractRPUDeviceCuda<T> *rpucuda_device,
    T *dev_weights,
    const T lr,
    const PulsedUpdateMetaParameter<T> &up,
    const int m_batch,
    const bool x_trans,
    const bool d_trans,
    const T beta) {

  T *fpx_buffer = context_->template getSharedBuffer<T>(RPU_BUFFER_IN, x_size_ * m_batch);
  T *fpd_buffer = context_->template getSharedBuffer<T>(RPU_BUFFER_OUT, d_size_ * m_batch);

  const T *x_out = copyIterator2Buffer(x_in, fpx_buffer, x_size_ * m_batch);
  const T *d_out = copyIterator2Buffer(d_in, fpd_buffer, d_size_ * m_batch);

  if (!rpucuda_device->hasDirectUpdate()) {
    RPU_FATAL("Device does not support a direct update");
  }

  rpucuda_device->doDirectUpdate(
      x_out, d_out, dev_weights, lr, m_batch, x_trans, d_trans, beta, up,
      fpx_buffer, // this could be in-place with x_out
      fpd_buffer);

  context_->template releaseSharedBuffer<T>(RPU_BUFFER_IN);
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_OUT);
}

template <typename T>
bool PulsedWeightUpdater<T>::checkForFPUpdate(
    AbstractRPUDeviceCuda<T> *rpucuda_device_in, const PulsedUpdateMetaParameter<T> &up) {

  if (rpucuda_device_in == nullptr) {
    return true;
  }
  if (rpucuda_device_in->implements() == DeviceUpdateType::FloatingPoint) {
    return true;
  }
  if (rpucuda_device_in->isPulsedDevice() && up.pulse_type == PulseType::None) {
    return true;
  }
  if (rpucuda_device_in->hasDirectUpdate()) {
    // also FP has direct, but that is handled above
    return false;
  }
  // omitting !isPulsedDevice

  return false;
}

#define FORCE_TUNING_THRES 0

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void PulsedWeightUpdater<T>::update(
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    T *dev_weights,
    AbstractRPUDeviceCuda<T> *rpucuda_device_in,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    const int m_batch,
    const bool x_trans,
    const bool d_trans) {
  // FP update if no device is given
  if (rpucuda_device_in != nullptr && rpucuda_device_in->hasDirectUpdate()) {
    doDirectUpdate(x_in, d_in, rpucuda_device_in, dev_weights, lr, up, m_batch, x_trans, d_trans);
    return;
  } else if (
      checkForFPUpdate(rpucuda_device_in, up) || (up.pulse_type == PulseType::NoneWithDevice)) {

    doFPupdate(x_in, d_in, dev_weights, lr, m_batch, x_trans, d_trans);

    if (up.pulse_type == PulseType::NoneWithDevice) {
      // apply bounds
      rpucuda_device_in->clipWeights(dev_weights, -1.0);
    }
    return;
  }

  // safe because of isPulsedDevice
  PulsedRPUDeviceCudaBase<T> *rpucuda_device =
      static_cast<PulsedRPUDeviceCudaBase<T> *>(rpucuda_device_in);
  bool force_tuning = false;

  // check need for init (or re-init)
  DeviceUpdateType update_type = rpucuda_device->implements();
  const bool is_procedural = rpucuda_device->hasProceduralParams();
  const int one_hot_size =
      EyeIterHelper<T, XInputIteratorT>::isFastEye(x_in, x_size_, x_trans)
          ? x_size_
          : (EyeIterHelper<T, DInputIteratorT>::isFastEye(d_in, d_size_, d_trans) ? d_size_ : 0);
  if (update_type != update_type_ || one_hot_size != one_hot_size_ ||
      is_procedural != is_procedural_) {
    // we do not check for change in x_size/d_size, but they are assumed to be constant as well!

    force_tuning = true;
    update_type_ = update_type;
    one_hot_size_ = one_hot_size;
    is_procedural_ = is_procedural;

    update_count_ = 0;
    tuned_m_batch_ = 0; // reset so the m_batch check below will also retune

    // init kernels
    valid_kernels_ = getValidUpdateKernels(rpucuda_device, m_batch, up, one_hot_size);
    if (valid_kernels_.size() == 0) {
      RPU_FATAL("Cannot find valid update kernels");
    }
    kernel_pars_ = valid_kernels_[0]; // this will be modified if tuned

    if (up._debug_kernel_index >= 0) {
      // set default for debugging
      // just get a valid kpars. Mark it as tuned, otherwise it would be replaced below. Note that
      // it is still replaced if m_batch grows later
      force_tuning = false;
      tuned_m_batch_ = m_batch;
      int kidx = up._debug_kernel_index;
      if (up._debug_kernel_index >= valid_kernels_.size()) {
        DEBUG_OUT("DEBUG WARNING: kernel index out of range " << valid_kernels_.size());
        kidx = 0;
      }
      kernel_pars_ = valid_kernels_[kidx];

      if (kernel_pars_->getUseBo64() == 1) {
        DEBUG_OUT("DEBUG WARNING: cannot test BO64 direct. Set to translate ");
        kernel_pars_->forceBo64Translate();
      }
      if (kidx == 0) {
        kernel_pars_->force32();       // debug hack: might break kernel in the worst case
        kernel_pars_->forceNonTrans(); // debug hack: might break kernel in the worst case
        DEBUG_OUT("DEBUG WARNING: Kernel index 0: FORCED 32 and non-trans");
      }
      DEBUG_OUT("Selected kernel index " << kidx << "  out of " << valid_kernels_.size());
      DEBUG_CALL(kernel_pars_->print(););
    }
  }

  // Retune if m_batch has grown beyond what was used during the last tuning.
  // This prevents a kernel valid only for small m_batch (e.g. SingleFunctor,
  // which has no batch loop) from being reused incorrectly for larger batches.
  if (!force_tuning && m_batch > tuned_m_batch_) {
    force_tuning = true;
    valid_kernels_ = getValidUpdateKernels(rpucuda_device, m_batch, up, one_hot_size);
    if (valid_kernels_.size() == 0) {
      RPU_FATAL("Cannot find valid update kernels");
    }
    kernel_pars_ = valid_kernels_[0];
  }

  if (update_count_ < FORCE_TUNING_THRES) { // only once again
    update_count_ += 1;
    force_tuning = force_tuning || (update_count_ == FORCE_TUNING_THRES);
  }

  // tune if requested. Not needed if the one-hot kernel is the only one
  if (force_tuning) {
    if (valid_kernels_.size() > 1 || !valid_kernels_[0]->isOneHot()) {
      this->tuneUpdate(
          kernel_pars_, valid_kernels_, x_in, d_in, dev_weights, rpucuda_device, up, lr, m_batch,
          x_trans, d_trans);
    }
    tuned_m_batch_ = m_batch;
  }

  // do update
  this->executeUpdate(
      kernel_pars_, x_in, d_in, dev_weights, rpucuda_device, up, lr, m_batch, x_trans, d_trans);
}

#define RPU_PWU_ITER_TEMPLATE(NUM_T, XITERT, DITERT)                                               \
  template void PulsedWeightUpdater<NUM_T>::update(                                                \
      XITERT, DITERT, NUM_T *, AbstractRPUDeviceCuda<NUM_T> *,                                     \
      const PulsedUpdateMetaParameter<NUM_T> &, const NUM_T, const int, const bool, const bool);   \
  template void PulsedWeightUpdater<NUM_T>::doFPupdate(                                            \
      XITERT, DITERT, NUM_T *, const NUM_T, const int, const bool, const bool, const NUM_T);       \
  template void PulsedWeightUpdater<NUM_T>::doDirectUpdate(                                        \
      XITERT, DITERT, AbstractRPUDeviceCuda<NUM_T> *, NUM_T *, const NUM_T,                        \
      const PulsedUpdateMetaParameter<NUM_T> &, const int, const bool, const bool, const NUM_T);   \
  template void PulsedWeightUpdater<NUM_T>::tuneUpdate(                                            \
      pwukp_t<NUM_T> &, pwukpvec_t<NUM_T> &, XITERT, DITERT, NUM_T *,                              \
      PulsedRPUDeviceCudaBase<NUM_T> *, const PulsedUpdateMetaParameter<NUM_T> &, const NUM_T,     \
      const int, const bool, const bool);                                                          \
  template void PulsedWeightUpdater<NUM_T>::executeUpdate(                                         \
      pwukp_t<NUM_T>, XITERT, DITERT, NUM_T *, PulsedRPUDeviceCudaBase<NUM_T> *,                   \
      const PulsedUpdateMetaParameter<NUM_T> &, const NUM_T, const int, const bool, const bool);

#define TRANSFLOAT(TRANS) TRANS, float
template class PulsedWeightUpdater<float>;

RPU_PWU_ITER_TEMPLATE(float, IndexReaderTransInputIterator<float>, const float *);
RPU_PWU_ITER_TEMPLATE(float, IndexReaderInputIterator<float>, const float *);
RPU_PWU_ITER_TEMPLATE(float, const float *, const float *);
RPU_PWU_ITER_TEMPLATE(
    float, IndexReaderTransInputIterator<float>, PermuterTransInputIterator<float>);
RPU_PWU_ITER_TEMPLATE(float, const float *, PermuterTransInputIterator<float>);

RPU_PWU_ITER_TEMPLATE(
    float, IndexReaderSliceInputIterator<TRANSFLOAT(true)>, SliceInputIterator<TRANSFLOAT(true)>);
RPU_PWU_ITER_TEMPLATE(
    float, IndexReaderSliceInputIterator<TRANSFLOAT(false)>, SliceInputIterator<TRANSFLOAT(false)>);

RPU_PWU_ITER_TEMPLATE(float, const float *, SliceInputIterator<TRANSFLOAT(true)>);
RPU_PWU_ITER_TEMPLATE(float, const float *, SliceInputIterator<TRANSFLOAT(false)>);
RPU_PWU_ITER_TEMPLATE(float, IndexReaderSliceInputIterator<TRANSFLOAT(true)>, const float *);
RPU_PWU_ITER_TEMPLATE(float, IndexReaderSliceInputIterator<TRANSFLOAT(false)>, const float *);
RPU_PWU_ITER_TEMPLATE(float, EyeInputIterator<float>, const float *);
RPU_PWU_ITER_TEMPLATE(float, const float *, EyeInputIterator<float>);

#undef TRANSFLOAT

#ifdef RPU_USE_DOUBLE
#define TRANSDOUBLE(TRANS) TRANS, double

template class PulsedWeightUpdater<double>;

RPU_PWU_ITER_TEMPLATE(double, IndexReaderTransInputIterator<double>, const double *);
RPU_PWU_ITER_TEMPLATE(double, IndexReaderInputIterator<double>, const double *);
RPU_PWU_ITER_TEMPLATE(double, const double *, const double *);
RPU_PWU_ITER_TEMPLATE(
    double, IndexReaderTransInputIterator<double>, PermuterTransInputIterator<double>);
RPU_PWU_ITER_TEMPLATE(double, const double *, PermuterTransInputIterator<double>);

RPU_PWU_ITER_TEMPLATE(
    double,
    IndexReaderSliceInputIterator<TRANSDOUBLE(true)>,
    SliceInputIterator<TRANSDOUBLE(true)>);
RPU_PWU_ITER_TEMPLATE(
    double,
    IndexReaderSliceInputIterator<TRANSDOUBLE(false)>,
    SliceInputIterator<TRANSDOUBLE(false)>);

RPU_PWU_ITER_TEMPLATE(double, const double *, SliceInputIterator<TRANSDOUBLE(true)>);
RPU_PWU_ITER_TEMPLATE(double, const double *, SliceInputIterator<TRANSDOUBLE(false)>);
RPU_PWU_ITER_TEMPLATE(double, IndexReaderSliceInputIterator<TRANSDOUBLE(true)>, const double *);
RPU_PWU_ITER_TEMPLATE(double, IndexReaderSliceInputIterator<TRANSDOUBLE(false)>, const double *);
RPU_PWU_ITER_TEMPLATE(double, EyeInputIterator<double>, const double *);
RPU_PWU_ITER_TEMPLATE(double, const double *, EyeInputIterator<double>);

#undef TRANSDOUBLE
#endif

#ifdef RPU_USE_FP16
#define TRANSHALF(TRANS) TRANS, half_t

template class PulsedWeightUpdater<half_t>;

RPU_PWU_ITER_TEMPLATE(half_t, IndexReaderTransInputIterator<half_t>, const half_t *);
RPU_PWU_ITER_TEMPLATE(half_t, IndexReaderInputIterator<half_t>, const half_t *);
RPU_PWU_ITER_TEMPLATE(half_t, const half_t *, const half_t *);
RPU_PWU_ITER_TEMPLATE(
    half_t, IndexReaderTransInputIterator<half_t>, PermuterTransInputIterator<half_t>);
RPU_PWU_ITER_TEMPLATE(half_t, const half_t *, PermuterTransInputIterator<half_t>);

RPU_PWU_ITER_TEMPLATE(
    half_t, IndexReaderSliceInputIterator<TRANSHALF(true)>, SliceInputIterator<TRANSHALF(true)>);
RPU_PWU_ITER_TEMPLATE(
    half_t, IndexReaderSliceInputIterator<TRANSHALF(false)>, SliceInputIterator<TRANSHALF(false)>);

RPU_PWU_ITER_TEMPLATE(half_t, const half_t *, SliceInputIterator<TRANSHALF(true)>);
RPU_PWU_ITER_TEMPLATE(half_t, const half_t *, SliceInputIterator<TRANSHALF(false)>);
RPU_PWU_ITER_TEMPLATE(half_t, IndexReaderSliceInputIterator<TRANSHALF(true)>, const half_t *);
RPU_PWU_ITER_TEMPLATE(half_t, IndexReaderSliceInputIterator<TRANSHALF(false)>, const half_t *);
RPU_PWU_ITER_TEMPLATE(half_t, EyeInputIterator<half_t>, const half_t *);
RPU_PWU_ITER_TEMPLATE(half_t, const half_t *, EyeInputIterator<half_t>);

#undef TRANSHALF
#endif

#undef RPU_PWU_ITER_TEMPLATE

} // namespace RPU
