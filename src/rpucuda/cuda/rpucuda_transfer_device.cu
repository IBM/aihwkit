/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_fp16_util.h"
#include "forward_backward_pass.h"
#include "io_iterator.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_transfer_device.h"
#include <limits>
#include <memory>

namespace RPU {

/******************************************************************************************/
/* DefferenceRPUDeviceCuda

   CUDA implementation of TransferRPUDevice

*/

namespace {
template <typename T> bool isIdentity(const T *matrix, int size) {
  for (int i = 0; i < size; i++) {
    for (int j = 0; j < size; j++) {
      if (matrix[(size_t)i * size + j] != ((i == j) ? (T)1.0 : (T)0.0)) {
        return false;
      }
    }
  }
  return true;
}
} // namespace

template <typename T> void TransferRPUDeviceCuda<T>::initialize(bool transfer_columns) {
  transfer_pwu_ =
      RPU::make_unique<PulsedWeightUpdater<T>>(this->context_, this->x_size_, this->d_size_);

  if (transfer_columns) {
    transfer_iom_ =
        RPU::make_unique<InputOutputManager<T>>(this->context_, this->x_size_, this->d_size_);
  } else {
    transfer_iom_ =
        RPU::make_unique<InputOutputManager<T>>(this->context_, this->d_size_, this->x_size_);
  }
}

template <typename T>
TransferRPUDeviceCuda<T>::TransferRPUDeviceCuda(
    CudaContextPtr c, const TransferRPUDevice<T> &rpu_device) {
  this->context_ = c;
  populateFrom(rpu_device); // use populate to call parent
};

// copy construcutor
template <typename T>
TransferRPUDeviceCuda<T>::TransferRPUDeviceCuda(const TransferRPUDeviceCuda<T> &other)
    : VectorRPUDeviceCuda<T>(other) {

  if (other.transfer_vecs_ != nullptr) {
    transfer_vecs_ = RPU::make_unique<CudaArray<T>>(*other.transfer_vecs_);
  }
  if (other.transfer_fb_pass_ != nullptr) {
    transfer_fb_pass_ =
        RPU::make_unique<ForwardBackwardPassIOManagedCuda<T>>(*other.transfer_fb_pass_);
  }
  initialize(other.getPar().transfer_columns);
  current_slice_indices_ = other.current_slice_indices_;
  fully_hidden_ = other.fully_hidden_;
  has_one_hot_transfer_vecs_ = other.has_one_hot_transfer_vecs_;
  weight_output_disabled_ = other.weight_output_disabled_;
  // weight_output_ has no state that needs to be copied

  this->context_->synchronizeDevice();
};

// copy assignment
template <typename T>
TransferRPUDeviceCuda<T> &
TransferRPUDeviceCuda<T>::operator=(const TransferRPUDeviceCuda<T> &other) {
  TransferRPUDeviceCuda<T> tmp(other);
  swap(*this, tmp);
  this->context_->synchronize();
  return *this;
};

// move constructor
template <typename T>
TransferRPUDeviceCuda<T>::TransferRPUDeviceCuda(TransferRPUDeviceCuda<T> &&other) {
  *this = std::move(other);
};

// move assignment
template <typename T>
TransferRPUDeviceCuda<T> &TransferRPUDeviceCuda<T>::operator=(TransferRPUDeviceCuda<T> &&other) {
  VectorRPUDeviceCuda<T>::operator=(std::move(other));

  transfer_vecs_ = std::move(other.transfer_vecs_);

  current_slice_indices_ = other.current_slice_indices_;
  other.current_slice_indices_.clear();

  fully_hidden_ = other.fully_hidden_;
  has_one_hot_transfer_vecs_ = other.has_one_hot_transfer_vecs_;
  weight_output_disabled_ = other.weight_output_disabled_;
  weight_output_ = std::move(other.weight_output_);
  transfer_pwu_ = std::move(other.transfer_pwu_);
  transfer_iom_ = std::move(other.transfer_iom_);
  transfer_fb_pass_ = std::move(other.transfer_fb_pass_);

  return *this;
};

template <typename T>
void TransferRPUDeviceCuda<T>::populateFrom(const AbstractRPUDevice<T> &rpu_device_in) {

  const auto &rpu_device = dynamic_cast<const TransferRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("populateFrom expects TransferRPUDevice.");
  }

  VectorRPUDeviceCuda<T>::populateFrom(rpu_device_in);

  const auto &par = getPar();

  if (!par.singleDeviceUpdate()) {
    RPU_FATAL("Multiple device update not supported for Transfer Device");
  }

  if (!par.same_context) {
    RPU_FATAL("Only same context supported");
  }

  if (this->n_devices_ < 2) {
    RPU_FATAL("Expect at least two devices.");
  }

  for (int j = 1; j < this->n_devices_ - 1; j++) {
    if (par.transfer_every_vec[0] > par.transfer_every_vec[j]) {
      RPU_FATAL("Later transfer periods need to be larger than first for CUDA.");
    }
  }
  int in_size = par.getInSize();
  transfer_vecs_ = RPU::make_unique<CudaArray<T>>(
      this->context_, in_size * in_size, rpu_device.getTransferVecs());

  has_one_hot_transfer_vecs_ = isIdentity(rpu_device.getTransferVecs(), in_size);
  weight_output_ = nullptr;

  initialize(par.transfer_columns); // pwu/iom

  transfer_fb_pass_ = RPU::make_unique<ForwardBackwardPassIOManagedCuda<T>>(
      this->context_, this->x_size_, this->d_size_);
  transfer_fb_pass_->populateFrom(rpu_device.getTransferFBPass().getFBParameter());

  current_slice_indices_.resize(this->n_devices_ - 1);
  std::fill(current_slice_indices_.begin(), current_slice_indices_.end(), (int)0);

  this->current_update_idx_ = 0;

  fully_hidden_ = par.fullyHidden();
}

template <typename T>
void TransferRPUDeviceCuda<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {

  VectorRPUDeviceCuda<T>::dumpExtra(extra, prefix);

  RPU::state_t state;

  RPU::insert(state, "current_slice_indices", current_slice_indices_);
  // RPU::insert(state, "transfer_vecs", transfer_vecs_);

  transfer_fb_pass_->dumpExtra(state, "transfer_fb_pass");
  transfer_pwu_->dumpExtra(state, "transfer_pwu");
  transfer_iom_->dumpExtra(state, "transfer_iom");

  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void TransferRPUDeviceCuda<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {

  VectorRPUDeviceCuda<T>::loadExtra(extra, prefix, strict);

  auto state = RPU::selectWithPrefix(extra, prefix);

  RPU::load(state, "current_slice_indices", current_slice_indices_, strict);
  if (state.count("transfer_vecs")) {
    RPU::load(this->context_, state, "transfer_vecs", transfer_vecs_, strict);
    if (transfer_vecs_) {
      std::vector<T> transfer_vecs(transfer_vecs_->getSize());
      transfer_vecs_->copyTo(transfer_vecs.data());
      has_one_hot_transfer_vecs_ = isIdentity(transfer_vecs.data(), getPar().getInSize());
    }
  }
  transfer_fb_pass_->loadExtra(state, "transfer_fb_pass", strict);
  transfer_pwu_->loadExtra(state, "transfer_pwu", strict);
  transfer_iom_->loadExtra(state, "transfer_iom", strict);
}

/*********************************************************************************/
/* getPulseCountLearningRate */
/* Here we compute the LR for the A matrix (the SGD update). Because
   of the device properties it is beneficial to use a constant LR
   here, but scale the buffer with the scheduled SGD learning rate
   later*/
template <typename T>
T TransferRPUDeviceCuda<T>::getPulseCountLearningRate(
    T learning_rate, int current_m_batch, const PulsedUpdateMetaParameter<T> &up) {

  const auto &par = getPar();

  if (par.fast_lr > (T)0.0) {
    if (par.scale_fast_lr) {
      // scale the fast LR with the SGD learning rate
      return par.fast_lr * learning_rate;
    } else {
      return par.fast_lr;
    }
  } else {
    return PulsedRPUDeviceCudaBase<T>::getPulseCountLearningRate(
        learning_rate, current_m_batch, up);
  }
}

namespace {
inline float hostRint(float x) { return std::rint(x); }
#ifdef RPU_USE_DOUBLE
inline double hostRint(double x) { return std::rint(x); }
#endif
#ifdef RPU_USE_FP16
inline half_t hostRint(half_t x) { return (half_t)std::rint((float)x); }
#endif

template <typename T>
inline T
applyTransferInputScalar(T value, const T inp_res, const T inp_bound, const T inp_asymmetry) {
  if (inp_res > (T)0.0) {
    value /= inp_res;
    value = inp_res * hostRint(value);
  }
  value = (value > inp_bound) ? inp_bound : value;
  value = (value < -inp_bound) ? -inp_bound : value;
  if (inp_asymmetry != (T)0.0 && value < (T)0.0) {
    value *= ((T)1.0 - inp_asymmetry);
  }
  return value;
}

template <typename T> bool canUseDirectDiagRead(const IOMetaParameter<T> &io) {
  if (io.isPerfect()) {
    return true;
  }
  return (io.noise_management == NoiseManagementType::None) &&
         (io.bound_management == BoundManagementType::None) && (io.inp_noise == (T)0.0) &&
         (!io.inp_sto_round || io.inp_res <= (T)0.0) && (io.mv_type == AnalogMVType::OnePass) &&
         (io.w_noise <= (T)0.0) && (io.ir_drop <= (T)0.0) && (io.w_read_asymmetry_dtod <= (T)0.0) &&
         !io.hasVoltageOffsets() && !io.hasNLCalibration() && (io.out_noise_std <= (T)0.0);
}

// Fused O(out_size * n_vec) direct diagonal readout replacing:
//   kernelInputManagementBatch<DiagInputIterator> (O(n_vec^2)) + cuBLAS SGEMM + OutputManagement
template <typename T, bool transfer_columns, bool is_perfect>
__global__ void kernelDirectDiagRead(
    T *out_vec,
    const T *output_weights,
    const chop_t *in_chopper,
    const int out_size,
    const int n_vec,
    const T in_pos,
    const T in_neg,
    const T out_noise,
    const T out_bound,
    const T out_res,
    const bool out_sto_round,
    const T out_scale,
    const T out_asymmetry,
    curandState *random_states) {

  const int total_size = out_size * n_vec;
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;
  const bool sr = !is_perfect && out_sto_round && (out_res > (T)0.0);
  const bool stoch_if = !is_perfect && (sr || (out_noise > (T)0.0));
  const int total_states = MIN(total_threads, total_size);

  curandState local_state;
  if (stoch_if && tid < total_states) {
    local_state = random_states[tid];
  }

  for (int idx = tid; idx < total_size; idx += total_threads) {
    const int i_vec = idx / out_size;
    const T w = transfer_columns ? output_weights[idx]
                                 : output_weights[i_vec + n_vec * (idx - i_vec * out_size)];
    T value = w * ((in_chopper[i_vec] > 0) ? in_pos : in_neg);

    if (!is_perfect) {
      // same order as in the output management of the InputOutputManager
      if (out_asymmetry != (T)0.0 && value < (T)0.0) {
        value *= ((T)1.0 - out_asymmetry);
      }
      if (out_noise > (T)0.0) {
        value += out_noise * (T)curand_normal(&local_state);
      }
      if (out_res > (T)0.0) {
        value /= out_res;
        if (sr) {
          value += (T)curand_uniform(&local_state) - (T)0.5;
        }
        value = out_res * RPU_ROUNDFUN(value);
      }
      value = (value > out_bound) ? out_bound : value;
      value = (value < -out_bound) ? -out_bound : value;
    }

    out_vec[idx] = value * out_scale;
  }

  if (stoch_if && tid < total_states) {
    random_states[tid] = local_state;
  }
}
} // namespace

/*********************************************************************************/
/* Reads the weights that were put out during the update of the fast device, see
   ChoppedWeightOutput. Each output vector is one column (or row), multiplied with its in-chopper.
   max_vec_chunk_size limits the size of the matrix of one-hot vectors, if one is needed. */
template <typename T>
void TransferRPUDeviceCuda<T>::readWeightOutputs(
    const ChoppedWeightOutput<T> &cwo, T *out_vec, T alpha, int max_vec_chunk_size) {
  const auto &par = getPar();
  const int n_vec = cwo.getNumWeightOutputs();

  if (n_vec == 0) {
    return;
  }

  bool in_size_flexible = cwo.getFlexibleInSize();
  DEBUG_CALL(cwo.print());

  if (in_size_flexible && canUseDirectDiagRead(par.transfer_io)) {
    const auto &io = par.transfer_io;
    const int out_size = par.transfer_columns ? this->d_size_ : this->x_size_;
    const int total_size = out_size * n_vec;
    const T *output_weights = cwo.getWeightOutputData();
    const chop_t *wo_chopper_data = cwo.getWeightOutputInChopperData();
    const T out_scale = alpha * io.out_scale;
    const T in_pos =
        io.isPerfect()
            ? (T)1.0
            : applyTransferInputScalar<T>((T)1.0, io.inp_res, io.inp_bound, io.inp_asymmetry);
    const T in_neg =
        io.isPerfect()
            ? (T)-1.0
            : applyTransferInputScalar<T>((T)-1.0, io.inp_res, io.inp_bound, io.inp_asymmetry);

    const int nthreads = this->context_->getNThreads(total_size);
    const int nblocks = this->context_->getNStrideBlocks(total_size, nthreads);
    const bool need_rng =
        !io.isPerfect() && ((io.out_noise > (T)0.0) || (io.out_sto_round && io.out_res > (T)0.0));
    curandState *states =
        need_rng ? this->context_->getRandomStates(MIN(nblocks * nthreads, total_size)) : nullptr;
    cudaStream_t s = this->context_->getStream();

    if (io.isPerfect()) {
      if (par.transfer_columns) {
        kernelDirectDiagRead<T, true, true><<<nblocks, nthreads, 0, s>>>(
            out_vec, output_weights, wo_chopper_data, out_size, n_vec, in_pos, in_neg, (T)0.0,
            (T)0.0, (T)0.0, false, out_scale, (T)0.0, nullptr);
      } else {
        kernelDirectDiagRead<T, false, true><<<nblocks, nthreads, 0, s>>>(
            out_vec, output_weights, wo_chopper_data, out_size, n_vec, in_pos, in_neg, (T)0.0,
            (T)0.0, (T)0.0, false, out_scale, (T)0.0, nullptr);
      }
    } else {
      if (par.transfer_columns) {
        kernelDirectDiagRead<T, true, false><<<nblocks, nthreads, 0, s>>>(
            out_vec, output_weights, wo_chopper_data, out_size, n_vec, in_pos, in_neg, io.out_noise,
            io.out_bound, io.out_res, io.out_sto_round, out_scale, io.out_asymmetry, states);
      } else {
        kernelDirectDiagRead<T, false, false><<<nblocks, nthreads, 0, s>>>(
            out_vec, output_weights, wo_chopper_data, out_size, n_vec, in_pos, in_neg, io.out_noise,
            io.out_bound, io.out_res, io.out_sto_round, out_scale, io.out_asymmetry, states);
      }
    }
    return;
  }

  if (in_size_flexible) {
    // in case no input dependence, we can read out in one go

    DEBUG_CALL(cwo.printWeightOutputInChopper());
    T *output_weights = cwo.getWeightOutputData();
    chop_t *wo_chopper_data = cwo.getWeightOutputInChopperData();
    // matrix consisting of transfer vectors. each column is a one-hot vector
    // also the in-chopper is applied
    size_t max_n_vec_per_chunk =
        max_vec_chunk_size > 0 ? (max_vec_chunk_size + n_vec - 1) / n_vec : n_vec;
    size_t n_chunks = (n_vec + max_n_vec_per_chunk - 1) / max_n_vec_per_chunk;

    for (int i_chunk = 0; i_chunk < n_chunks; i_chunk++) {

      size_t n_done_vec = i_chunk * max_n_vec_per_chunk;
      size_t offset = n_done_vec * n_vec;

      DiagInputIterator<T, chop_t> diag_iter(wo_chopper_data, n_vec, offset);
      size_t m_chunk = i_chunk == n_chunks - 1 ? n_vec - n_done_vec : max_n_vec_per_chunk;

      if (par.transfer_columns) {
        this->transfer_fb_pass_->forwardMatrixIterator(
            output_weights, diag_iter, n_vec, false, out_vec + n_done_vec * this->d_size_,
            this->d_size_, false, m_chunk, alpha, *this->transfer_iom_, par.transfer_io, false);

      } else {
        // backward with transfer vectors.
        this->transfer_fb_pass_->backwardMatrixIterator(
            output_weights, diag_iter, n_vec, false, out_vec + n_done_vec * this->x_size_,
            this->x_size_, false, m_chunk, alpha, *this->transfer_iom_, par.transfer_io);
      }
    }

  } else {

    int out_size = cwo.getOutSize();
    int in_size = cwo.getInSize();
    int n_pass = (n_vec + in_size - 1) / in_size;
    int size = in_size * out_size;
    for (int i_pass = 0; i_pass < n_pass; i_pass++) {
      // we potentially need to run multiple passes in case a
      // particular col/vec is transferred twice or more, in which case
      // the weight matrix is concatenated, to not mess up the position
      // of the row/col for the analog MV.

      // NOTE: the non-read out weights might be arbitrary value. Should
      // not matter though as input is 0 for those.
      DEBUG_OUT("Chopper output: ");
      DEBUG_CALL(cwo.printWeightOutputInChopper());

      int wo_offset = i_pass * size;
      chop_t *wo_chopper_data = cwo.getWeightOutputInChopperData() + i_pass * in_size;
      DiagInputIterator<T, chop_t> diag_iter(
          wo_chopper_data, in_size, cwo.getValStart() * in_size, -cwo.getValStart());
      T *output_weights = cwo.getWeightOutputData() + wo_offset;

      DEBUG_OUT("Iterator content: ");
      DEBUG_CALL(
          CudaArray<T> dev_a(this->context_, in_size * in_size);
          math::copyWithIterator(this->context_, dev_a.getData(), diag_iter, in_size * in_size);
          this->context_->synchronize(); dev_a.printMatrixValues(in_size););

      DEBUG_OUT("Weight output content: ");
      DEBUG_CALL(
          CudaArray<T> dev_a(this->context_, in_size * out_size); math::copyWithIterator(
              this->context_, dev_a.getData(), output_weights, in_size * out_size);
          this->context_->synchronize(); dev_a.printMatrixValues(this->d_size_););

      int sub_n_vec = (i_pass < n_pass - 1) ? in_size : (n_vec - in_size * i_pass);

      DEBUG_OUT("sub_n_vec: " << sub_n_vec);
      DEBUG_OUT("n_pass: " << n_pass);
      DEBUG_OUT("i_pass: " << i_pass);
      DEBUG_OUT("in_size: " << in_size);
      DEBUG_OUT("n_vec: " << n_vec);

      if (par.transfer_columns) {
        this->transfer_fb_pass_->forwardMatrixIterator(
            output_weights, diag_iter, in_size, false, out_vec + wo_offset, out_size, false,
            sub_n_vec, alpha, *this->transfer_iom_, par.transfer_io, false);

      } else {
        // backward with transfer vectors.
        this->transfer_fb_pass_->backwardMatrixIterator(
            output_weights, diag_iter, in_size, false, out_vec + wo_offset, out_size, false,
            sub_n_vec, alpha, *this->transfer_iom_, par.transfer_io);
      }

      DEBUG_OUT("Transfer output content: ");
      DEBUG_CALL(
          CudaArray<T> dev_a(this->context_, in_size * out_size); math::copyWithIterator(
              this->context_, dev_a.getData(), out_vec + wo_offset, in_size * out_size);
          this->context_->synchronize(); dev_a.printMatrixValues(out_size););
    }
  }
}

template <typename T>
void TransferRPUDeviceCuda<T>::readMatrix(
    int device_idx, const T *in_vec, T *out_vec, int m_batch, T alpha) {
  const auto &par = getPar();

  if (par.transfer_columns) {
    // forward with transfer vectors
    transfer_fb_pass_->forwardMatrixIterator(
        this->dev_weights_ptrs_[device_idx], in_vec, this->x_size_, false, out_vec, this->d_size_,
        false, m_batch, alpha, *transfer_iom_, par.transfer_io, false);

  } else {
    // backward with transfer vectors
    transfer_fb_pass_->backwardMatrixIterator(
        this->dev_weights_ptrs_[device_idx], in_vec, this->d_size_, false, out_vec, this->x_size_,
        false, m_batch, alpha, *transfer_iom_, par.transfer_io);
  }
}

template <typename T>
void TransferRPUDeviceCuda<T>::writeMatrix(
    int device_idx,
    const T *in_vec,
    const T *out_vec,
    int m_batch,
    const T lr,
    const PulsedUpdateMetaParameter<T> &up) {
  const auto &par = getPar();
  if (has_one_hot_transfer_vecs_) {
    const int i_start = (int)((in_vec - transfer_vecs_->getDataConst()) / par.getInSize());
    writeOneHot(device_idx, out_vec, i_start, m_batch, lr, up);
    return;
  }

  // note that the ptrs might point to the current weight
  T *W = this->dev_weights_ptrs_[device_idx];

  if (par.transfer_columns) {
    transfer_pwu_->update(
        in_vec, out_vec, W, &*this->rpucuda_device_vec_[device_idx], up, fabsf(lr), m_batch, false,
        false);
  } else {
    transfer_pwu_->update(
        out_vec, in_vec, W, &*this->rpucuda_device_vec_[device_idx], up, fabsf(lr), m_batch, false,
        false);
  }
}

/* Writes columns (or rows), one after the other, starting with i_start and with wrap around */
template <typename T>
void TransferRPUDeviceCuda<T>::writeOneHot(
    int device_idx,
    const T *out_vec,
    int i_start,
    int m_batch,
    const T lr,
    const PulsedUpdateMetaParameter<T> &up) {
  const auto &par = getPar();
  // note that the ptrs might point to the current weight
  T *W = this->dev_weights_ptrs_[device_idx];
  const int in_size = par.getInSize();
  EyeInputIterator<T> eye_iter(in_size, i_start * in_size);

  if (par.transfer_columns) {
    transfer_pwu_->update(
        eye_iter, out_vec, W, &*this->rpucuda_device_vec_[device_idx], up, fabsf(lr), m_batch,
        false, false);
  } else {
    transfer_pwu_->update(
        out_vec, eye_iter, W, &*this->rpucuda_device_vec_[device_idx], up, fabsf(lr), m_batch,
        false, false);
  }
}

/*********************************************************************************/
/* partially transfer using the given "readout" transfer vectors
   (with io-managed forward) and the usualy device update */
template <typename T>
void TransferRPUDeviceCuda<T>::readAndUpdate(
    int to_device_idx,
    int from_device_idx,
    int i_col_start,
    const T lr,
    const T count_lr,
    const T *vec,
    const int n_vec,
    const PulsedUpdateMetaParameter<T> &up) {
  if (lr == (T)0.0) {
    return;
  }

  const auto &par = getPar();
  int out_size = par.getOutSize();
  int t_size = n_vec * out_size; // transfer size

  T *out_vec = this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_0, t_size);

  // forward / backward with transfer vectors. Since we need *positive*
  // update, LR needs to be negative. However, this is not supported
  // in the PWU really. Thus we scale the output by -1 and set alpha
  // accordingly
  readMatrix(from_device_idx, vec, out_vec, n_vec, -1.0);
  // update according to device
  writeMatrix(to_device_idx, vec, out_vec, n_vec, fabsf(lr), up);

  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_0);
}

/* same, but for the weights that were put out during the update */
template <typename T>
void TransferRPUDeviceCuda<T>::readAndUpdateWeightOutputs(
    const ChoppedWeightOutput<T> &cwo, const T lr, const PulsedUpdateMetaParameter<T> &up) {

  const int n_vec = cwo.getNumWeightOutputs();
  T *out_vec =
      this->context_->template getSharedBuffer<T>(RPU_BUFFER_DEVICE_0, n_vec * cwo.getOutSize());

  readWeightOutputs(cwo, out_vec, (T)-1.0); // negative, see above
  writeOneHot(1, out_vec, cwo.getValStart(), n_vec, fabsf(lr), up);

  this->context_->template releaseSharedBuffer<T>(RPU_BUFFER_DEVICE_0);
}

/*********************************************************************************/
template <typename T>
void TransferRPUDeviceCuda<T>::transfer(
    int to_device_idx,
    int from_device_idx,
    const PulsedUpdateMetaParameter<T> &current_up,
    const T current_lr,
    const T current_count_lr) {

  int i_slice = current_slice_indices_[from_device_idx];
  const auto &par = getPar();

  int in_size = par.getInSize();
  int out_size = par.getOutSize();

  if (par.random_selection) {
    i_slice = MAX(MIN(floorf((float)this->rw_rng_.sampleUniform() * in_size), in_size - 1), 0.0f);
  }

  // transfer_vecs_ is always in_size-major (that is trans==false)
  T *tvec = transfer_vecs_->getData() + i_slice * in_size;
  int n_rest = in_size - i_slice;

  T lr = par.getTransferLR(to_device_idx, from_device_idx, current_lr);

  const PulsedUpdateMetaParameter<T> *up;
  up = &par.transfer_up;

  int n_transfers = MIN(par.n_reads_per_transfer, in_size);

  if (n_rest < n_transfers) {
    // rest
    readAndUpdate(to_device_idx, from_device_idx, i_slice, lr, current_count_lr, tvec, n_rest, *up);
    // from beginning
    readAndUpdate(
        to_device_idx, from_device_idx, 0, lr, current_count_lr, transfer_vecs_->getData(),
        n_transfers - n_rest, *up);

  } else {
    readAndUpdate(
        to_device_idx, from_device_idx, i_slice, lr, current_count_lr, tvec, n_transfers, *up);
  }

  if (par.transfer_columns && this->rw_rng_.sampleUniform() < par.with_reset_prob) {
    // COL-wise prob!! device-wise reset_prob=1
    this->rpucuda_device_vec_[from_device_idx]->resetCols(
        this->dev_weights_ptrs_[from_device_idx], i_slice, n_transfers, 1);
  }

  current_slice_indices_[from_device_idx] = (i_slice + n_transfers) % in_size;
}

/*********************************************************************************/
template <typename T>
int TransferRPUDeviceCuda<T>::getTransferEvery(
    int didx, int m_batch, const PulsedUpdateMetaParameter<T> &up) const {
  UNUSED(up);
  if (getPar().units_in_mbatch) {
    return MAX((int)ceilf((float)getPar().transfer_every_vec[didx] * m_batch), 0);
  } else {
    return MAX((int)roundf(getPar().transfer_every_vec[didx]), 0);
  }
}

/*********************************************************************************/
template <typename T> inline int getNChunks(int m_batch, T every) {
  if (every <= 0) {
    return 1;
  } else {
    return MAX((int)(round((float)m_batch / every)), 1); // take next integer for period
  }
}

inline int getChunkSize(int m_batch, int nchunks) {
  return (m_batch + nchunks - 1) / nchunks; // to ensure not to have residual
}

inline uint64_t getNextTransfer(uint64_t current_update_idx, int transfer_every) {

  if (transfer_every <= 0) {
    return std::numeric_limits<uint64_t>::max();
  }
  return current_update_idx + transfer_every - (current_update_idx % transfer_every);
}

/*********************************************************************************/
template <typename T>
pwukpvec_t<T> TransferRPUDeviceCuda<T>::getUpdateKernels(
    int m_batch, int nK32, int use_bo64, bool out_trans, const PulsedUpdateMetaParameter<T> &up) {

  pwukpvec_t<T> v;

  // use the first device as the "FAST" device that gets updates with the true gradients.
  if (usesWeightOutput()) {
    v = this->rpucuda_device_vec_[0]->getUpdateKernels(m_batch, nK32, use_bo64, out_trans, up);
    for (auto &kpars : v) {
      kpars->ensureCWO();
    }
    return v;
  }

  // just get approx chunk size for tuning
  const int transfer_every = getTransferEvery(0, m_batch, up);
  int nchunks = getNChunks(m_batch, transfer_every);
  int chunk_size = getChunkSize(m_batch, nchunks);
  v = this->rpucuda_device_vec_[0]->getUpdateKernels(chunk_size, nK32, use_bo64, out_trans, up);

  // A transfer can be anywhere in the batch, unless the period is a multiple of the batch. Implicit
  // pulses do not support chunks, and then the transfer is done at the end of the batch.
  const bool any_position = m_batch > 1 && transfer_every > 0 &&
                            (!getPar().units_in_mbatch || transfer_every % m_batch != 0);
  for (auto &kpars : v) {
    if (nchunks > 1 || (any_position && !kpars->getImplicitPulses())) {
      kpars->ensureChunk();
    }
  }

  // CWO not supported
  for (auto &kpars : v) {
    kpars->disableCWO();
  }

  return v;
}

/*********************************************************************************/
/* Whether the fast device is updated with the whole batch at once. The columns (or rows) to
   transfer are then put out by the update kernel, as for the ChoppedTransferRPUDeviceCuda (here
   without choppers). Otherwise, the update stops at each transfer. */
template <typename T> bool TransferRPUDeviceCuda<T>::usesWeightOutput() const {
  const auto &par = getPar();
  return !weight_output_disabled_ && has_one_hot_transfer_vecs_ && this->n_devices_ == 2 &&
         !par.random_selection && par.n_reads_per_transfer == 1 &&
         (par.with_reset_prob <= (T)0.0 || !par.transfer_columns) &&
         dynamic_cast<const PulsedRPUDeviceCuda<T> *>(&*this->rpucuda_device_vec_[0]) != nullptr;
}

template <typename T>
void TransferRPUDeviceCuda<T>::updateWithWeightOutput(
    pwukp_t<T> kpars,
    CudaContextPtr c,
    int m_batch,
    const BitLineMaker<T> *blm,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    curandState_t *dev_states,
    int one_sided,
    int transfer_every) {
  const auto &par = getPar();

  if (!weight_output_) {
    weight_output_ =
        RPU::make_unique<ChoppedWeightOutput<T>>(this->context_, this->x_size_, this->d_size_);
    ChoppedWeightOutputParameter<T> cwo_par; // default is without choppers
    cwo_par.use_columns = par.transfer_columns;
    weight_output_->setPar(cwo_par);
    weight_output_->setFlexibleInSize(transfer_fb_pass_->checkFlexibleInSize(par.transfer_io));
  }

  const int i_slice = current_slice_indices_[0];
  weight_output_->setEvery(transfer_every);
  weight_output_->setCounter(
      (uint64_t)i_slice * transfer_every + this->current_update_idx_ % transfer_every);
  weight_output_->makeWeightOutputChoppers(blm);

  this->rpucuda_device_vec_[0]->runUpdateKernel(
      kpars, c, this->dev_weights_ptrs_[0], m_batch, blm, up, lr, dev_states, one_sided, nullptr,
      nullptr, &*weight_output_);

  if (!up._currently_tuning) {
    this->current_update_idx_ += m_batch;

    const T transfer_lr = par.getTransferLR(1, 0, lr);
    if (transfer_lr != (T)0.0) {
      readAndUpdateWeightOutputs(*weight_output_, transfer_lr, par.transfer_up);
    }
    current_slice_indices_[0] = (i_slice + weight_output_->getNumWeightOutputs()) % par.getInSize();
  }
  weight_output_->releaseBuffers();
}

/* Transfers from the devices after the first one */
template <typename T>
void TransferRPUDeviceCuda<T>::transferHigherOrder(
    int current_m_batch, int m_batch, const PulsedUpdateMetaParameter<T> &up, const T lr) {

  for (int j = 1; j < this->n_devices_ - 1; j++) {
    // all transfer periods will be rounded up to chunk_sizes
    auto next_transfer = getNextTransfer(
        this->current_update_idx_ - current_m_batch, getTransferEvery(j, m_batch, up));
    if (next_transfer <= this->current_update_idx_) {
      transfer(j + 1, j, up, lr, 1.0);
    }
  }
}

/*********************************************************************************/
template <typename T>
void TransferRPUDeviceCuda<T>::runUpdateKernel(
    pwukp_t<T> kpars,
    CudaContextPtr up_context,
    T *dev_weights,
    int m_batch,
    const BitLineMaker<T> *blm,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    curandState_t *dev_states,
    int one_sided,
    uint32_t *x_counts_chunk,
    uint32_t *d_counts_chunk,
    const ChoppedWeightOutput<T> *cwo) {
  // calling kpars->run(..,this,..) directly should cause error because  derived from abstract
  // device..
  DEBUG_OUT("start run update kernel.");
  DEBUG_CALL(kpars->print(););

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }

  // always same (up) context.
  CudaContextPtr c = up_context;

  if (x_counts_chunk != nullptr || d_counts_chunk != nullptr) {
    RPU_FATAL("Chunking not allowed here.");
  }
  if (cwo != nullptr) {
    RPU_FATAL("A given CWO not allowed here.");
  }

  // only look at first device here as it makes no sense to transfer
  // the higer order devices more often
  const int transfer_every = getTransferEvery(0, m_batch, up);
  const uint64_t final_update_idx = this->current_update_idx_ + m_batch;
  auto next_transfer = getNextTransfer(this->current_update_idx_, transfer_every);
  const bool no_counts = blm->getCurrentLR() == (T)0.0; // nothing to update

  if (next_transfer <= final_update_idx && usesWeightOutput() && !no_counts) {
    // one pass through the whole batch. The transfers can be done at the end, since the fast
    // device does not depend on the others, and the weights are read at the right time.
    updateWithWeightOutput(kpars, c, m_batch, blm, up, lr, dev_states, one_sided, transfer_every);
    if (up._currently_tuning) {
      return;
    }

  } else if (next_transfer >= final_update_idx || no_counts || !kpars->supportsChunk()) {

    // just update the whole batch we do not call kpars directly to
    // also make possible to have non-pulsed devices. Note that only
    // one device is directly updated with the gradients, thus
    // tuning kpars are always unique (and valid to that rpu_device
    // only). However, the other RPU device kernels will be tuned
    // during transfer, since we use a seperate PWU object

    if (!no_counts) {
      this->rpucuda_device_vec_[0]->runUpdateKernel(
          kpars, c, this->dev_weights_ptrs_[0], m_batch, blm, up, lr, dev_states, one_sided);
    }
    if (up._currently_tuning) {
      return;
    }

    this->current_update_idx_ = final_update_idx; // first update idx

    // transfer. Only more than one (or not exactly at the end of the batch) if there are no counts
    // or if the size of the batch changed for a transfer period given in batches.
    while (next_transfer <= final_update_idx) {
      transfer(1, 0, up, lr, blm->getCurrentLR());
      next_transfer += transfer_every;
    }
    transferHigherOrder(m_batch, m_batch, up, lr);

  } else {
    // transfer is inbetween the mbatch, we need to chunk in some way

    // need to do it chunkwise
    int batch_start = 0;
    int nK32 = blm->getNK32Current();
    auto x_counts = blm->getXCountsData();
    auto d_counts = blm->getDCountsData();

    while (batch_start < m_batch) {

      // the last chunk might end without a transfer
      const int current_m_batch =
          (int)(MIN(next_transfer, final_update_idx) - this->current_update_idx_);

      this->rpucuda_device_vec_[0]->runUpdateKernel(
          kpars,
          c, // same context since sequence important
          this->dev_weights_ptrs_[0], current_m_batch, blm, up, lr, dev_states, one_sided,
          x_counts + batch_start * this->x_size_ * nK32, // always non-trans
          d_counts + batch_start * this->d_size_ * nK32);

      if (up._currently_tuning) {
        return;
      }

      this->current_update_idx_ += current_m_batch; // first update idx
      batch_start += current_m_batch;

      // transfer
      if (next_transfer == this->current_update_idx_) {
        transfer(1, 0, up, lr, blm->getCurrentLR());
      }
      transferHigherOrder(current_m_batch, m_batch, up, lr);

      next_transfer = getNextTransfer(this->current_update_idx_, transfer_every);
    }
  }
  // only reduce at end
  this->reduceToWeights(up_context, dev_weights);
}

/*********************************************************************************/
template <typename T>
void TransferRPUDeviceCuda<T>::reduceToWeights(CudaContextPtr context, T *dev_weights) {

  if (!fully_hidden_) {
    VectorRPUDeviceCuda<T>::reduceToWeights(context, dev_weights);
  }
}

template <typename T>
void TransferRPUDeviceCuda<T>::decayWeights(T *dev_weights, T alpha, bool bias_no_decay) {

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }
  VectorRPUDeviceCuda<T>::decayWeights(dev_weights, alpha, bias_no_decay);
}

template <typename T>
void TransferRPUDeviceCuda<T>::decayWeights(T *dev_weights, bool bias_no_decay) {

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }

  VectorRPUDeviceCuda<T>::decayWeights(dev_weights, bias_no_decay);
}

template <typename T>
void TransferRPUDeviceCuda<T>::driftWeights(T *dev_weights, T time_since_last_call) {

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }

  VectorRPUDeviceCuda<T>::driftWeights(dev_weights, time_since_last_call);
}

template <typename T> void TransferRPUDeviceCuda<T>::diffuseWeights(T *dev_weights) {

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }

  VectorRPUDeviceCuda<T>::diffuseWeights(dev_weights);
}

template <typename T> void TransferRPUDeviceCuda<T>::clipWeights(T *dev_weights, T clip) {

  if (fully_hidden_) {
    this->dev_weights_ptrs_[this->n_devices_ - 1] = dev_weights;
  }

  VectorRPUDeviceCuda<T>::clipWeights(dev_weights, clip);
}

template <typename T>
void TransferRPUDeviceCuda<T>::resetCols(T *dev_weights, int start_col, int n_cols, T reset_prob) {

  // only first will be reset
  this->rpucuda_device_vec_[0]->resetCols(
      this->dev_weights_ptrs_[0], start_col, n_cols, reset_prob);
  this->reduceToWeights(this->context_, dev_weights);
}

template class TransferRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class TransferRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class TransferRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
