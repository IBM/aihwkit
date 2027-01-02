/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_fp16_util.h"
#include "cuda_math_util.h"
#include "io_iterator.h"
#include "rpucuda_dynamic_transfer_device.h"
#include <limits>
#include <memory>

namespace RPU {

/******************************************************************************************/
/* DefferenceRPUDeviceCuda

   CUDA implementation of TransferRPUDevice

*/
namespace {
template <typename T> __forceinline__ __device__ T atomicMaxFP(T *addr, T value);

template <> __forceinline__ __device__ float atomicMaxFP(float *addr, float value) {
  float old = *addr, assumed;
  if (old >= value)
    return old;
  do {
    assumed = old;
    old = __int_as_float(atomicCAS((int *)addr, __float_as_int(assumed), __float_as_int(value)));
  } while (old != assumed || old < value);
  return old;
}

#ifdef RPU_USE_DOUBLE
template <> __forceinline__ __device__ double atomicMaxFP(double *addr, double value) {
  double old = *addr, assumed;
  if (old >= value)
    return old;
  do {
    assumed = old;
    old = __longlong_as_double(atomicCAS(
        (unsigned long long int *)addr, __double_as_longlong(assumed),
        __double_as_longlong(value)));
  } while (old != assumed || old < value);
  return old;
}
#endif

#ifdef RPU_USE_FP16
#ifdef RPU_BFLOAT_AS_FP16
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  half_t old = *addr, assumed;
  if (old >= value)
    return old;
  do {
    assumed = old;
    old = __short_as_bfloat16(atomicCAS(
        (unsigned short *)addr, __bfloat16_as_short(assumed), __bfloat16_as_short(value)));
  } while (old != assumed || old < value);
  return old;
}
#else
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  half_t old = *addr, assumed;
  if (old >= value)
    return old;
  do {
    assumed = old;
    old = __short_as_half(
        atomicCAS((unsigned short *)addr, __half_as_short(assumed), __half_as_short(value)));
  } while (old != assumed || old < value);
  return old;
}
#endif
#endif
} // namespace

template <typename T>
DynamicTransferRPUDeviceCuda<T>::DynamicTransferRPUDeviceCuda(
    CudaContextPtr c, const DynamicTransferRPUDevice<T> &rpu_device) {
  this->context_ = c;
  populateFrom(rpu_device); // use populate to call parent
};

// copy construcutor
template <typename T>
DynamicTransferRPUDeviceCuda<T>::DynamicTransferRPUDeviceCuda(
    const DynamicTransferRPUDeviceCuda<T> &other)
    : ChoppedTransferRPUDeviceCuda<T>(other) {
  if (other.dev_running_mean_ != nullptr) {

    dev_past_mean_ = RPU::make_unique<CudaArray<T>>(*other.dev_past_mean_);
    dev_running_mean_ = RPU::make_unique<CudaArray<T>>(*other.dev_running_mean_);
    dev_feedback_ = RPU::make_unique<CudaArray<T>>(*other.dev_feedback_);

    feedback_data_ = other.feedback_data_;
    feedback_data_idx_ = other.feedback_data_idx_;
    count_lr_scale_ = other.count_lr_scale_;

    dev_transfers_since_in_chop_ =
        RPU::make_unique<CudaArray<int>>(*other.dev_transfers_since_in_chop_);
    dev_transfers_since_in_chop_tmp_ =
        RPU::make_unique<CudaArray<int>>(*other.dev_transfers_since_in_chop_tmp_);

    dev_previous_in_chopper_ = RPU::make_unique<CudaArray<chop_t>>(*other.dev_previous_in_chopper_);
    dev_previous_in_chopper_tmp_ =
        RPU::make_unique<CudaArray<chop_t>>(*other.dev_previous_in_chopper_tmp_);

    this->context_->synchronize();
  }
};

// copy assignment
template <typename T>
DynamicTransferRPUDeviceCuda<T> &
DynamicTransferRPUDeviceCuda<T>::operator=(const DynamicTransferRPUDeviceCuda<T> &other) {
  DynamicTransferRPUDeviceCuda<T> tmp(other);
  swap(*this, tmp);
  this->context_->synchronize();
  return *this;
};

// move constructor
template <typename T>
DynamicTransferRPUDeviceCuda<T>::DynamicTransferRPUDeviceCuda(
    DynamicTransferRPUDeviceCuda<T> &&other) {
  *this = std::move(other);
};

// move assignment
template <typename T>
DynamicTransferRPUDeviceCuda<T> &
DynamicTransferRPUDeviceCuda<T>::operator=(DynamicTransferRPUDeviceCuda<T> &&other) {
  ChoppedTransferRPUDeviceCuda<T>::operator=(std::move(other));

  dev_past_mean_ = std::move(other.dev_past_mean_);
  dev_running_mean_ = std::move(other.dev_running_mean_);
  dev_transfers_since_in_chop_ = std::move(other.dev_transfers_since_in_chop_);
  dev_transfers_since_in_chop_tmp_ = std::move(other.dev_transfers_since_in_chop_tmp_);
  dev_previous_in_chopper_ = std::move(other.dev_previous_in_chopper_);
  dev_previous_in_chopper_tmp_ = std::move(other.dev_previous_in_chopper_tmp_);
  dev_feedback_ = std::move(other.dev_feedback_);

  feedback_data_ = other.feedback_data_;
  feedback_data_idx_ = other.feedback_data_idx_;
  count_lr_scale_ = other.count_lr_scale_;

  return *this;
};

template <typename T>
void DynamicTransferRPUDeviceCuda<T>::populateFrom(const AbstractRPUDevice<T> &rpu_device_in) {

  const auto &rpu_device = dynamic_cast<const DynamicTransferRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("populateFrom expects DynamicTransferRPUDevice.");
  }

  ChoppedTransferRPUDeviceCuda<T>::populateFrom(rpu_device_in);

  if (this->n_devices_ != 2) {
    RPU_FATAL("Expect at exactly two devices.");
  }
  const auto &par = getPar();
  par.checkSupported();

  int size = this->x_size_ * this->d_size_;
  dev_running_mean_ = RPU::make_unique<CudaArray<T>>(this->context_, size);
  dev_past_mean_ = RPU::make_unique<CudaArray<T>>(this->context_, size);
  if (par.transfer_columns) {
    // d_major (out-size major), matching BufferedTransferRPUDeviceCuda and getHiddenWeights
    dev_running_mean_->assignTranspose(rpu_device.getRunningMean(), this->d_size_, this->x_size_);
    dev_past_mean_->assignTranspose(rpu_device.getPastMean(), this->d_size_, this->x_size_);
  } else {
    dev_running_mean_->assign(rpu_device.getRunningMean());
    dev_past_mean_->assign(rpu_device.getPastMean());
  }

  feedback_data_ = rpu_device.getFeedbackData();
  feedback_data_idx_ = rpu_device.getFeedbackIdx();

  dev_feedback_ =
      RPU::make_unique<CudaArray<T>>(this->context_, 1, &feedback_data_[FEEDBACK_ESTIMATE]);
  count_lr_scale_ = rpu_device.getCountLRScale();

  // NOTE: not everything is copied actually. The choppers / transfer / update
  // counting will begin from scratch when copied to cuda.

  dev_transfers_since_in_chop_tmp_ =
      RPU::make_unique<CudaArray<int>>(this->context_, par.getInSize());
  dev_transfers_since_in_chop_ = RPU::make_unique<CudaArray<int>>(this->context_, par.getInSize());
  dev_transfers_since_in_chop_->setConst(0);

  dev_previous_in_chopper_tmp_ =
      RPU::make_unique<CudaArray<chop_t>>(this->context_, par.getInSize());
  dev_previous_in_chopper_ = RPU::make_unique<CudaArray<chop_t>>(this->context_, par.getInSize());
  dev_previous_in_chopper_->setConst(1);

  this->context_->synchronize();
};

template <typename T>
void DynamicTransferRPUDeviceCuda<T>::setDeviceParameterFrom(
    const AbstractRPUDevice<T> &rpu_device_in, T *dev_weights) {

  const auto &rpu_device = dynamic_cast<const DynamicTransferRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("setDeviceParameterFrom expects DynamicTransferRPUDevice.");
  }

  ChoppedTransferRPUDeviceCuda<T>::setDeviceParameterFrom(rpu_device_in, dev_weights);

  // feedback, choppers and transfer counters are kept
  if (getPar().transfer_columns) {
    dev_running_mean_->assignTranspose(rpu_device.getRunningMean(), this->d_size_, this->x_size_);
    dev_past_mean_->assignTranspose(rpu_device.getPastMean(), this->d_size_, this->x_size_);
  } else {
    dev_running_mean_->assign(rpu_device.getRunningMean());
    dev_past_mean_->assign(rpu_device.getPastMean());
  }
  this->context_->synchronize();
}

template <typename T>
void DynamicTransferRPUDeviceCuda<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  ChoppedTransferRPUDeviceCuda<T>::dumpExtra(extra, prefix);

  RPU::state_t state;

  RPU::insert(state, "dev_transfers_since_in_chop", dev_transfers_since_in_chop_);
  RPU::insert(state, "dev_previous_in_chopper", dev_previous_in_chopper_);
  RPU::insert(state, "dev_feedback", dev_feedback_);
  RPU::insert(state, "feedback_data", feedback_data_);
  RPU::insert(state, "feedback_data_idx", feedback_data_idx_);
  RPU::insert(state, "count_lr_scale", count_lr_scale_);

  // all other vars are handled with the getDeviceParameter
  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void DynamicTransferRPUDeviceCuda<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  ChoppedTransferRPUDeviceCuda<T>::loadExtra(extra, prefix, strict);

  auto state = RPU::selectWithPrefix(extra, prefix);

  RPU::load(
      this->context_, state, "dev_transfers_since_in_chop", dev_transfers_since_in_chop_, strict);
  RPU::load(this->context_, state, "dev_previous_in_chopper", dev_previous_in_chopper_, strict);
  RPU::load(this->context_, state, "dev_feedback", dev_feedback_, strict);
  RPU::load(state, "feedback_data", feedback_data_, strict);
  RPU::load(state, "feedback_data_idx", feedback_data_idx_, strict);
  RPU::load(state, "count_lr_scale", count_lr_scale_, strict);
}

/*********************************************************************************/
/* partially transfer using the given "readout" transfer vectors
   (with io-managed forward) and buffer the results in
   digital. Transfer only to next device if threshold is reached. */
namespace detail {
template <typename T, bool direct_read, bool has_out_chop>
__global__ void kernelDynamicTransfer(
    T *transfer_out,
    T *buffer_weight,                      // out_size major
    T *running_mean_weight,                // out_size major
    T *past_mean_weight,                   // out_size major
    int *transfers_since_in_chop_out,      // in_size, all are written
    chop_t *previous_in_choppers_out,      // in_size, all are written
    const int *transfers_since_in_chop_in, // in_size
    const chop_t *previous_in_choppers_in, // in_size
    const T *transfer_in,
    const chop_t *in_chopper,  // size n_wo  NOTE: is already applied to transfer_in
    const chop_t *out_chopper, // size n_wo * out_size
    const int out_size,
    const FastDiv out_div,
    const int in_size,
    const int m_batch,
    const int start_read_idx,
    const T lr_scale_in,
    const T momentum,
    const int max_steps_in,
    const bool forget_buffer,
    const T sample_momentum_in,
    const T buffer_cap,
    const T max_accumulation_correction_in,
    T *feedback_ptr,
    const DirectDiagReadParams<T> read_par,
    curandState *random_states) {

  const int w_size = out_size * in_size;
  const int t_size = out_size * m_batch;
  const T max_steps = (T)max_steps_in;
  const T sample_momentum = MIN((T)sample_momentum_in, (T)1.0);
  const T one_minus_sample_momentum = (T)1.0 - sample_momentum;
  const T max_accumulation_correction = max_accumulation_correction_in;
  const T lr_scale = lr_scale_in;
  const int start_idx = start_read_idx % in_size;

  // if less than one wrap, all other elements are not part of the transfer
  const int n_elements = MIN(w_size, t_size);

  typename std::conditional<direct_read, curandState, char>::type local_state;
  int tid = 0;
  bool use_rng = false;
  if constexpr (direct_read) {
    tid = blockDim.x * blockIdx.x + threadIdx.x;
    const int total_states = MIN((int)(blockDim.x * gridDim.x), n_elements);
    use_rng = read_par.need_rng && tid < total_states;
    if (use_rng) {
      local_state = random_states[tid];
    }
  }

  // the output values are in another array, thus need to keep the values that do not change
  RPU_CUDA_1D_KERNEL_LOOP(idx, in_size) {
    int in_idx = (int)idx + start_idx;
    if (in_idx >= in_size) {
      in_idx -= in_size;
    }
    if ((int)idx >= m_batch) {
      transfers_since_in_chop_out[in_idx] = transfers_since_in_chop_in[in_idx];
      previous_in_choppers_out[in_idx] = previous_in_choppers_in[in_idx];
    }
  }

  RPU_CUDA_1D_KERNEL_LOOP(idx, n_elements) {
    // Every idx < n_elements = MIN(w_size, t_size) has at least one valid iteration (inp_idx = idx).
    int i_wo = 0;
    int out_idx_shifted = 0;
    out_div.divmod((int)idx, i_wo, out_idx_shifted);
    int in_idx = i_wo + start_idx;
    if (in_idx >= in_size) {
      in_idx -= in_size;
    }
    const int buffer_idx = in_idx * out_size + out_idx_shifted;

    T omega = buffer_weight[buffer_idx];
    T mean_w = running_mean_weight[buffer_idx];
    T past_mean_w = past_mean_weight[buffer_idx];
    int current_sample = transfers_since_in_chop_in[in_idx];
    chop_t previous_in_chop = previous_in_choppers_in[in_idx];

    for (int inp_idx = (int)idx; inp_idx < t_size; inp_idx += w_size, i_wo += in_size) {
      chop_t in_chop = in_chopper[i_wo];
      T raw_val;
      if constexpr (direct_read) {
        raw_val = readDirectDiagValue<T>(
            transfer_in, inp_idx, i_wo, out_idx_shifted, m_batch, in_chop, read_par, local_state);
      } else {
        raw_val = transfer_in[inp_idx];
      }
      T val = (in_chop < 0) ? -raw_val : raw_val; // remove the applied in_chopper (+/-1)
      bool in_chop_switch = previous_in_chop != in_chop;
      T n_steps = (T)0.0;

      // do the write calculation etc here the switch has already
      // happend on the current sample. So when not always writing
      // we need to first calculate the update and then update the
      // variables

      if (in_chop_switch) {
        // reset buffer and mean esimation, and begin new chopper phase

        if (feedback_ptr != nullptr) {
          T past_signal = fabs(past_mean_w - mean_w);
          atomicMaxFP(feedback_ptr, past_signal);
        }
        previous_in_chop = in_chop;
        past_mean_w = mean_w;
      }

      T dw = (val - past_mean_w);
      if constexpr (has_out_chop) {
        chop_t out_chop = out_chopper[inp_idx];
        dw = (in_chop != out_chop) ? -dw : dw;
      } else {
        dw = (in_chop < 0) ? -dw : dw;
      }
      if (max_accumulation_correction > (T)0.0) {
        dw /= MIN((T)(current_sample + 1), max_accumulation_correction);
      }
      omega += dw * lr_scale;

      if (fabs(omega) >= (T)1.0) {
        n_steps = MIN(MAX(trunc(omega), -max_steps), max_steps);

        if (forget_buffer) {
          omega *= momentum;
        } else {
          omega -= ((T)1.0 - momentum) * n_steps;
          if (buffer_cap > (T)0.0) {
            omega = MIN(MAX(omega, -buffer_cap), buffer_cap);
          }
        }
      }
      if (in_chop_switch) {
        current_sample = 0;
      }

      // set the output
      transfer_out[inp_idx] = -n_steps; // write sign corrected

      // update the current sample
      current_sample++;

      mean_w = mean_w * one_minus_sample_momentum + val * sample_momentum;
    }

    running_mean_weight[buffer_idx] = mean_w;
    buffer_weight[buffer_idx] = omega;
    past_mean_weight[buffer_idx] = past_mean_w;
    if (out_idx_shifted == 0) {
      transfers_since_in_chop_out[in_idx] = current_sample;
      previous_in_choppers_out[in_idx] = previous_in_chop;
    }
  }
  if constexpr (direct_read) {
    if (use_rng) {
      random_states[tid] = local_state;
    }
  }
}
} // namespace detail

template <typename T>
void DynamicTransferRPUDeviceCuda<T>::readAndUpdate(
    int to_device_idx,
    int from_device_idx,
    int i_slice_start,
    const T lr,
    const T count_lr,
    const T *vec,
    const int n_vec,
    const PulsedUpdateMetaParameter<T> &up) {
  if (lr == (T)0.0) {
    return;
  }
  if (!this->transfer_buffer_vec_.size()) {
    RPU_FATAL("First populate device.");
  }
  const auto &par = this->getPar();
  UNUSED(vec); // will use one-hot always

  int in_size = par.getInSize();
  int out_size = par.getOutSize();
  int t_size = n_vec * out_size; // transfer size
  T to_weight_granularity = this->rpucuda_device_vec_[to_device_idx]->getWeightGranularity();

  // Fuse direct diagonal readout only for single-wrap transfers (n_vec <= in_size).
  // For multi-wrap Conv2D transfers (n_vec >> in_size), keeping kernelDirectDiagRead separate
  // parallelizes RNG/quantization across all t_size elements instead of serializing per weight.
  const bool fuse_direct_read = (n_vec <= in_size) && this->cwo_->getFlexibleInSize() &&
                                detail::canUseDirectDiagRead(par.transfer_io);
  DirectDiagReadParams<T> read_par;
  T *transfer_tmp = nullptr;
  const T *transfer_in = nullptr;
  if (fuse_direct_read) {
    read_par = detail::makeDirectDiagReadParams(par.transfer_io, par.transfer_columns, (T)1.0);
    transfer_in = this->cwo_->getWeightOutputData();
  } else {
    transfer_tmp = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_0, t_size);
    // forward/backward with transfer vectors into tmp
    this->readMatrix(from_device_idx, nullptr, transfer_tmp, n_vec, (T)1.0);
    transfer_in = transfer_tmp;
  }
  T *transfer_out = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_1, t_size);
  T from_weight_granularity = this->rpucuda_device_vec_[from_device_idx]->getWeightGranularity();

  // out-size major
  int n = MIN(in_size * out_size, t_size);
  int nthreads = this->context_->getNThreads(n);
  int nblocks = this->context_->getNBlocks(n, nthreads);
  int max_steps = up.desired_BL;
  T buffer_cap = (T)max_steps * par.buffer_cap;
  T lr_scale = par.getTransferLRScale(
      from_weight_granularity, to_weight_granularity, lr, count_lr, this->cwo_->getCurrentMBatch());

  if (par.experimental_fast_lr_feedback) {
    dev_feedback_->setConst(feedback_data_[FEEDBACK_ESTIMATE]);
  }

  // need to have separate in and out arrays ... otherwise large dims will fail because of block
  // looping. The kernel writes all values.
  std::swap(dev_transfers_since_in_chop_tmp_, dev_transfers_since_in_chop_);
  std::swap(dev_previous_in_chopper_tmp_, dev_previous_in_chopper_);
  int n_samples = par.getNumInChopSamples();
  curandState *read_states =
      (read_par.enabled && read_par.need_rng)
          ? this->context_->getRandomStates(MIN(nblocks * nthreads, n))
          : nullptr;

  const FastDiv out_div(out_size);
  const bool has_out_chop = par.out_chop_prob > (T)0.0;
  cudaStream_t s = this->context_->getStream();
#define RPU_DYNAMIC_TRANSFER_ARGS                                                                  \
  transfer_out, this->transfer_buffer_vec_[from_device_idx]->getData(),                            \
      dev_running_mean_->getData(), dev_past_mean_->getData(),                                     \
      dev_transfers_since_in_chop_->getData(), dev_previous_in_chopper_->getData(),                \
      dev_transfers_since_in_chop_tmp_->getData(), dev_previous_in_chopper_tmp_->getData(),        \
      transfer_in, this->cwo_->getWeightOutputInChopperData(),                                     \
      this->cwo_->getWeightOutputOutChopperData(), out_size, out_div, in_size, n_vec,              \
      i_slice_start, lr_scale, par.momentum, max_steps, par.forget_buffer,                         \
      par.tail_weightening / (T)n_samples, buffer_cap,                                             \
      par.experimental_correct_accumulation ? (T)1.0 / from_weight_granularity : (T)0.0,           \
      par.experimental_fast_lr_feedback ? dev_feedback_->getData() : nullptr, read_par,            \
      read_states

  if (fuse_direct_read) {
    if (has_out_chop) {
      detail::kernelDynamicTransfer<T, true, true>
          <<<nblocks, nthreads, 0, s>>>(RPU_DYNAMIC_TRANSFER_ARGS);
    } else {
      detail::kernelDynamicTransfer<T, true, false>
          <<<nblocks, nthreads, 0, s>>>(RPU_DYNAMIC_TRANSFER_ARGS);
    }
  } else if (has_out_chop) {
    detail::kernelDynamicTransfer<T, false, true>
        <<<nblocks, nthreads, 0, s>>>(RPU_DYNAMIC_TRANSFER_ARGS);
  } else {
    detail::kernelDynamicTransfer<T, false, false>
        <<<nblocks, nthreads, 0, s>>>(RPU_DYNAMIC_TRANSFER_ARGS);
  }
#undef RPU_DYNAMIC_TRANSFER_ARGS

  // update according to device
  int n_period = n_samples * par.getInSize() * this->cwo_->getEvery();
  if (this->cwo_->getNWOCounter() > this->cwo_->getNumWeightOutputs() &&
      this->cwo_->getCounter() > n_period) {
    T write_lr = par.getWriteLR(to_weight_granularity);
    this->writeMatrix(to_device_idx, nullptr, transfer_out, n_vec, write_lr, up);

    if (par.experimental_fast_lr_feedback) {
      dev_feedback_->copyTo(&feedback_data_[FEEDBACK_ESTIMATE]);
    }
  }

  if (!fuse_direct_read) {
    this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_0);
  }
  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_1);
}

template <typename T>
T DynamicTransferRPUDeviceCuda<T>::getPulseCountLearningRate(
    T lr, int current_m_batch, const PulsedUpdateMetaParameter<T> &up) {

  const auto &par = getPar();

  T out_count_lr =
      ChoppedTransferRPUDeviceCuda<T>::getPulseCountLearningRate(lr, current_m_batch, up);

  par.computeCountLRFeedback(
      count_lr_scale_, feedback_data_, feedback_data_idx_, this->current_update_idx_,
      current_m_batch);

  return out_count_lr * count_lr_scale_;
}

template <typename T> std::vector<T> DynamicTransferRPUDeviceCuda<T>::getHiddenWeights() const {
  std::vector<T> data;
  if (!this->n_devices_ || !this->transfer_buffer_vec_.size()) {
    // not populated?
    return data;
  }

  // we skip the Buffered/Chopped on purpose here
  data = TransferRPUDeviceCuda<T>::getHiddenWeights();

  int offset = data.size();
  int add_n = 3;
  data.resize(offset + add_n * this->size_);

  auto copy_fun = [this](const CudaArray<T> *dev_vec, std::vector<T> *data_ptr, int &offset) {
    bool transpose = this->getPar().transfer_columns;
    std::vector<T> w_vec(this->size_);
    dev_vec->copyTo(w_vec.data());

    if (transpose) {
      for (int i = 0; i < this->size_; i++) {
        // transpose d_size maj -> x_size maj
        (*data_ptr)[offset + i] = w_vec[TRANSPOSE_X2D(i, this->x_size_, this->d_size_)];
      }
    } else {
      // already x-major
      for (int i = 0; i < this->size_; i++) {
        (*data_ptr)[offset + i] = w_vec[i];
      }
    }
    offset += this->size_;
  };

  copy_fun(&*this->transfer_buffer_vec_[0], &data, offset);
  copy_fun(&*dev_running_mean_, &data, offset);
  copy_fun(&*dev_past_mean_, &data, offset);

  return data;
}

template class DynamicTransferRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class DynamicTransferRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class DynamicTransferRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
