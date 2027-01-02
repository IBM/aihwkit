/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_fp16_util.h"
#include "forward_backward_pass.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_buffered_transfer_device.h"
#include <memory>

namespace RPU {

/******************************************************************************************/
/* BufferedTransferRPUDeviceCuda

   CUDA implementation of BufferedTransferRPUDevice

*/

template <typename T>
BufferedTransferRPUDeviceCuda<T>::BufferedTransferRPUDeviceCuda(
    CudaContextPtr c, const BufferedTransferRPUDevice<T> &rpu_device) {
  this->context_ = c;
  populateFrom(rpu_device); // use populate to call parent
};

// copy construcutor
template <typename T>
BufferedTransferRPUDeviceCuda<T>::BufferedTransferRPUDeviceCuda(
    const BufferedTransferRPUDeviceCuda<T> &other)
    : TransferRPUDeviceCuda<T>(other) {

  if (other.transfer_buffer_vec_.size()) {
    int n = other.transfer_buffer_vec_.size();
    transfer_buffer_vec_.resize(n);

    for (int i = 0; i < n; i++) {
      if (other.transfer_buffer_vec_[i]) {
        transfer_buffer_vec_[i] = RPU::make_unique<CudaArray<T>>(*(other.transfer_buffer_vec_[i]));
      }
    }
  }
  this->context_->synchronize();
};

// copy assignment
template <typename T>
BufferedTransferRPUDeviceCuda<T> &
BufferedTransferRPUDeviceCuda<T>::operator=(const BufferedTransferRPUDeviceCuda<T> &other) {
  BufferedTransferRPUDeviceCuda<T> tmp(other);
  swap(*this, tmp);
  this->context_->synchronize();
  return *this;
};

// move constructor
template <typename T>
BufferedTransferRPUDeviceCuda<T>::BufferedTransferRPUDeviceCuda(
    BufferedTransferRPUDeviceCuda<T> &&other) {
  *this = std::move(other);
};

// move assignment
template <typename T>
BufferedTransferRPUDeviceCuda<T> &
BufferedTransferRPUDeviceCuda<T>::operator=(BufferedTransferRPUDeviceCuda<T> &&other) {
  TransferRPUDeviceCuda<T>::operator=(std::move(other));

  transfer_buffer_vec_ = std::move(other.transfer_buffer_vec_);

  return *this;
};

template <typename T>
void BufferedTransferRPUDeviceCuda<T>::populateFrom(const AbstractRPUDevice<T> &rpu_device_in) {

  const auto &rpu_device = dynamic_cast<const BufferedTransferRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("populateFrom expects BufferedTransferRPUDevice.");
  }

  TransferRPUDeviceCuda<T>::populateFrom(rpu_device_in);

  std::vector<std::vector<T>> t_vec = rpu_device.getTransferBuffers();
  if (t_vec.size() != (size_t)(this->n_devices_ - 1)) {
    RPU_FATAL("Wrong number of buffers to populate from.");
  }

  transfer_buffer_vec_.resize(this->n_devices_ - 1);
  const auto &par = getPar();

  for (int k = 0; k < this->n_devices_ - 1; k++) {
    if (t_vec[k].size() != this->size_) {
      RPU_FATAL("Wrong number of elements in buffers to populate from.");
    }
    transfer_buffer_vec_[k] = RPU::make_unique<CudaArray<T>>(this->context_, this->size_);
    this->context_->synchronize();
    if (par.transfer_columns) {
      // d_major
      transfer_buffer_vec_[k]->assignTranspose(t_vec[k].data(), this->d_size_, this->x_size_);
    } else {
      // x_major in this case. Always out-size-major
      transfer_buffer_vec_[k]->assign(t_vec[k].data());
    }
  }
  this->context_->synchronize();
}

template <typename T>
void BufferedTransferRPUDeviceCuda<T>::setDeviceParameterFrom(
    const AbstractRPUDevice<T> &rpu_device_in, T *dev_weights) {

  const auto &rpu_device = dynamic_cast<const BufferedTransferRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("setDeviceParameterFrom expects BufferedTransferRPUDevice.");
  }

  TransferRPUDeviceCuda<T>::setDeviceParameterFrom(rpu_device_in, dev_weights);

  std::vector<std::vector<T>> t_vec = rpu_device.getTransferBuffers();
  if (t_vec.size() != transfer_buffer_vec_.size()) {
    RPU_FATAL("Wrong number of buffers to set from.");
  }

  const auto &par = getPar();
  for (size_t k = 0; k < t_vec.size(); k++) {
    if (t_vec[k].size() != this->size_) {
      RPU_FATAL("Wrong number of elements in buffers to set from.");
    }
    if (par.transfer_columns) {
      // d_major
      transfer_buffer_vec_[k]->assignTranspose(t_vec[k].data(), this->d_size_, this->x_size_);
    } else {
      // x_major in this case. Always out-size-major
      transfer_buffer_vec_[k]->assign(t_vec[k].data());
    }
  }
  this->context_->synchronize();
}

/* partially transfer using the given "readout" transfer vectors
   (with io-managed forward) and buffer the results in
   digital. Transfer only to next device if threshold is reached. */

template <typename T>
__global__ void kernelBufferedTransfer(
    T *transfer_out,
    T *W_buffer,
    T *transfer_in,
    const int size,
    const T transfer_lr,
    const T buffer_granularity,
    const T step,
    const T sub_momentum,
    const int desired_BL_in,
    const bool forget_buffer_in) {

  T desired_BL = (T)desired_BL_in;
  bool forget_buffer = forget_buffer_in;
  T momentum = -sub_momentum + (T)1.0;

  RPU_CUDA_1D_KERNEL_LOOP(idx, size) {
    T omega = W_buffer[idx];
    T x = transfer_in[idx];
    omega += x * transfer_lr;

    transfer_in[idx] = (T)0.0; // reset to zero for next round

    T n_steps = trunc(omega / buffer_granularity);
    n_steps = MIN(MAX(n_steps, -desired_BL), desired_BL);

    if (forget_buffer) {
      W_buffer[idx] = (n_steps != (T)0.0) ? omega * momentum : omega;
    } else {
      W_buffer[idx] = omega - sub_momentum * n_steps * buffer_granularity;
    }

    transfer_out[idx] = -n_steps; // negative because of LR has reverse meaning
  }
}

template <typename T>
void BufferedTransferRPUDeviceCuda<T>::readAndUpdate(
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

  if (!transfer_buffer_vec_.size()) {
    RPU_FATAL("First populate device.");
  }
  const auto &par = this->getPar();

  int in_size = par.getInSize();
  int out_size = par.getOutSize();
  int t_size = n_vec * out_size; // transfer size

  T *transfer_tmp = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_0, t_size);
  T *transfer_out = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_1, t_size);

  // forward/backward with transfer vectors into tmp
  T alpha = 1.0;
  // if (from_device_idx == 0 && par.fast_lr > (T)0.0 && count_lr > (T)0.0) {
  //   alpha = (T)1.0 / count_lr;
  // }
  const bool use_one_hot = this->hasOneHotTransferVecs() && vec == nullptr;
  if (use_one_hot) {
    this->readOneHot(from_device_idx, i_slice_start, transfer_tmp, n_vec, alpha);
  } else {
    this->readMatrix(from_device_idx, vec, transfer_tmp, n_vec, alpha);
  }

  // out-size major
  T *B = transfer_buffer_vec_[from_device_idx]->getData() + i_slice_start * out_size;
  T weight_granularity = this->rpucuda_device_vec_[to_device_idx]->getWeightGranularity();
  T thres = par.thres_scale * weight_granularity;
  T step = par.step;

  int nthreads = this->context_->getNThreads();
  int nblocks = this->context_->getNBlocks(t_size, nthreads);
  T sub_momentum = (T)1.0 - MAX(MIN(par.momentum, (T)1.0), (T)0.0);

  kernelBufferedTransfer<T><<<nblocks, nthreads, 0, this->context_->getStream()>>>(
      transfer_out, B, transfer_tmp, t_size, fabsf(lr), thres, step, sub_momentum, up.desired_BL,
      par.forget_buffer);

  // update according to device
  if (use_one_hot) {
    this->writeOneHot(
        to_device_idx, transfer_out, i_slice_start, n_vec, fabsf(step * weight_granularity), up);
  } else {
    this->writeMatrix(
        to_device_idx, vec, transfer_out, n_vec, fabsf(step * weight_granularity), up);
  }

  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_0);
  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_1);
}

template <typename T>
__global__ void kernelBufferedTransferDirect(
    T *transfer_out,
    T *W_buffer,
    const T *output_weights,
    const chop_t *in_chopper,
    const int out_size,
    const int in_size,
    const int n_vec,
    const int start_read_idx,
    const T transfer_lr,
    const T buffer_granularity,
    const T sub_momentum,
    const int desired_BL_in,
    const bool forget_buffer_in,
    const DirectDiagReadParams<T> read_par,
    curandState *random_states) {

  const T desired_BL = (T)desired_BL_in;
  const bool forget_buffer = forget_buffer_in;
  const T momentum = -sub_momentum + (T)1.0;
  const int w_size = out_size * in_size;
  const int t_size = out_size * n_vec;
  const int start_offset = (start_read_idx % in_size) * out_size;
  const int n_elements = MIN(w_size, t_size);

  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_states = MIN((int)(blockDim.x * gridDim.x), n_elements);
  curandState local_state;
  const bool use_rng = read_par.need_rng && tid < total_states;
  if (use_rng) {
    local_state = random_states[tid];
  }

  RPU_CUDA_1D_KERNEL_LOOP(idx, n_elements) {
    int buffer_idx = (int)idx + start_offset;
    if (buffer_idx >= w_size) {
      buffer_idx -= w_size;
    }
    T omega = W_buffer[buffer_idx];

    int i_wo = (int)idx / out_size;
    const int out_idx = (int)idx - i_wo * out_size;
    for (int inp_idx = (int)idx; inp_idx < t_size; inp_idx += w_size, i_wo += in_size) {
      const T x = detail::readDirectDiagValue<T>(
          output_weights, inp_idx, i_wo, out_idx, n_vec, in_chopper[i_wo], read_par, local_state);
      omega += x * transfer_lr;

      T n_steps = trunc(omega / buffer_granularity);
      n_steps = MIN(MAX(n_steps, -desired_BL), desired_BL);

      if (forget_buffer) {
        omega = (n_steps != (T)0.0) ? omega * momentum : omega;
      } else {
        omega -= sub_momentum * n_steps * buffer_granularity;
      }
      transfer_out[inp_idx] = -n_steps;
    }
    W_buffer[buffer_idx] = omega;
  }

  if (use_rng) {
    random_states[tid] = local_state;
  }
}

template <typename T>
void BufferedTransferRPUDeviceCuda<T>::readAndUpdateWeightOutputs(
    const ChoppedWeightOutput<T> &cwo, const T lr, const PulsedUpdateMetaParameter<T> &up) {

  const auto &par = this->getPar();
  const int in_size = par.getInSize();
  const int out_size = par.getOutSize();
  const int n_vec = cwo.getNumWeightOutputs();
  if (n_vec <= 0) {
    return;
  }
  const int t_size = n_vec * out_size;

  T *transfer_out = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_1, t_size);

  const T weight_granularity = this->rpucuda_device_vec_[1]->getWeightGranularity();
  const T sub_momentum = (T)1.0 - MAX(MIN(par.momentum, (T)1.0), (T)0.0);

  if (n_vec <= in_size && cwo.getFlexibleInSize() && detail::canUseDirectDiagRead(par.transfer_io)) {
    const auto read_par = detail::makeDirectDiagReadParams(par.transfer_io, par.transfer_columns, (T)1.0);
    const int n = MIN(in_size * out_size, t_size);
    const int nthreads = this->context_->getNThreads(n);
    const int nblocks = this->context_->getNBlocks(n, nthreads);
    curandState *read_states =
        read_par.need_rng ? this->context_->getRandomStates(MIN(nblocks * nthreads, n)) : nullptr;
    kernelBufferedTransferDirect<T><<<nblocks, nthreads, 0, this->context_->getStream()>>>(
        transfer_out, this->transfer_buffer_vec_[0]->getData(), cwo.getWeightOutputData(),
        cwo.getWeightOutputInChopperData(), out_size, in_size, n_vec, cwo.getValStart(), fabsf(lr),
        par.thres_scale * weight_granularity, sub_momentum, up.desired_BL, par.forget_buffer,
        read_par, read_states);
  } else {
    T *transfer_tmp = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_0, t_size);
    this->readWeightOutputs(cwo, transfer_tmp, (T)1.0);

    // each element of the buffer can only be used once per kernel
    int i_slice = cwo.getValStart();
    for (int i_vec = 0; i_vec < n_vec;) {
      const int n = MIN(n_vec - i_vec, in_size - i_slice);
      const int chunk_t_size = n * out_size;
      const int nthreads = this->context_->getNThreads();
      const int nblocks = this->context_->getNBlocks(chunk_t_size, nthreads);

      kernelBufferedTransfer<T><<<nblocks, nthreads, 0, this->context_->getStream()>>>(
          transfer_out + i_vec * out_size,
          this->transfer_buffer_vec_[0]->getData() + i_slice * out_size,
          transfer_tmp + i_vec * out_size, chunk_t_size, fabsf(lr),
          par.thres_scale * weight_granularity, par.step, sub_momentum, up.desired_BL,
          par.forget_buffer);
      i_vec += n;
      i_slice = 0;
    }
    this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_0);
  }

  this->writeOneHot(
      1, transfer_out, cwo.getValStart(), n_vec, fabsf(par.step * weight_granularity), up);

  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_1);
}

template <typename T> std::vector<T> BufferedTransferRPUDeviceCuda<T>::getHiddenWeights() const {
  std::vector<T> data;
  if (!this->n_devices_ || !transfer_buffer_vec_.size()) {
    // not populated?
    return data;
  }

  data = TransferRPUDeviceCuda<T>::getHiddenWeights();

  int offset = data.size();
  data.resize(offset + (this->n_devices_ - 1) * this->size_);
  bool transpose = this->getPar().transfer_columns;

  for (int k = 0; k < this->n_devices_ - 1; k++) {
    std::vector<T> w_vec(this->size_);

    transfer_buffer_vec_[k]->copyTo(w_vec.data());

    if (transpose) {
      for (int i = 0; i < this->size_; i++) {
        // transpose d_size maj -> x_size maj
        data[offset + i] = w_vec[TRANSPOSE_X2D(i, this->x_size_, this->d_size_)];
      }
    } else {
      // already x-major
      for (int i = 0; i < this->size_; i++) {
        data[offset + i] = w_vec[i];
      }
    }
    offset += this->size_;
  }

  return data;
}

template class BufferedTransferRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class BufferedTransferRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class BufferedTransferRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
