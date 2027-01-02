/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "rpu_dynamic_transfer_device.h"
#include "math_util.h"
#include "utility_functions.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>

namespace RPU {

/******************************************************************************************/
/* DynamicTransferRPUDeviceMetaParameter*/

template <typename T>
void DynamicTransferRPUDeviceMetaParameter<T>::printToStream(std::stringstream &ss) const {

  ss << "\t tail_weightening:\t" << tail_weightening << std::endl;

  ss << "\t buffer_cap:\t" << buffer_cap << std::endl;

  ss << "\t correct_accumulation:\t" << std::boolalpha << experimental_correct_accumulation
     << std::endl;

  if (experimental_fast_lr_feedback) {
    ss << "\t Fast LR Feedback"
       << ", target: " << experimental_feedback_target << ", mod: " << experimental_feedback_mod
       << "]" << std::endl;
  }

  ChoppedTransferRPUDeviceMetaParameter<T>::printToStream(ss);
};

template <typename T> void DynamicTransferRPUDeviceMetaParameter<T>::checkSupported() const {

  ChoppedTransferRPUDeviceMetaParameter<T>::checkSupported();

  if (this->in_chop_prob <= (T)0.0) {
    RPU_FATAL("In chopper prob needs to be positive.");
  }
  if (this->auto_momentum >= (T)1.0 || this->auto_momentum <= (T)0.0) {
    RPU_FATAL("Auto-momentum needs to be smaller than 1 and larger than 0.");
  }
}

template <typename T>
unsigned int DynamicTransferRPUDeviceMetaParameter<T>::getNumInChopSamples() const {

  T in_chop_freq = this->in_chop_prob;
  unsigned int n_samples = 2;
  if (in_chop_freq > (T)0.0) {
    n_samples = MAX((int)ceilf((T)1.0 / in_chop_freq), 2);
  }
  return n_samples;
}
template <typename T>
void DynamicTransferRPUDeviceMetaParameter<T>::computeCountLRFeedback(
    T &count_lr_scale,
    std::vector<T> &data,
    uint64_t &previous_update_idx,
    uint64_t current_update_idx,
    int current_m_batch) const {

  if (!experimental_fast_lr_feedback) {
    return;
  }

  if (current_update_idx <= (uint64_t)current_m_batch) {
    previous_update_idx = 0; // in case of counter reset
  }

  if (current_update_idx - previous_update_idx < (uint64_t)data[FEEDBACK_MOD]) {
    return;
  }

  T est_value = data[FEEDBACK_ESTIMATE];
  data[FEEDBACK_ESTIMATE] = 0.0;
  previous_update_idx = current_update_idx;

  if (est_value == (T)0.0) {
    return;
  }
  // RPU_INFO("count_lr_scale: " << count_lr_scale);
  count_lr_scale = count_lr_scale * data[FEEDBACK_TARGET] / est_value;
}

template struct DynamicTransferRPUDeviceMetaParameter<float>;
#ifdef RPU_USE_DOUBLE
template struct DynamicTransferRPUDeviceMetaParameter<double>;
#endif
#ifdef RPU_USE_FP16
template struct DynamicTransferRPUDeviceMetaParameter<half_t>;
#endif

/******************************************************************************************/
// dtor
template <typename T> DynamicTransferRPUDevice<T>::~DynamicTransferRPUDevice() {}

// ctor
template <typename T>
DynamicTransferRPUDevice<T>::DynamicTransferRPUDevice(int x_sz, int d_sz)
    : ChoppedTransferRPUDevice<T>(x_sz, d_sz) {}

template <typename T>
DynamicTransferRPUDevice<T>::DynamicTransferRPUDevice(
    int x_sz, int d_sz, const DynamicTransferRPUDeviceMetaParameter<T> &par, RealWorldRNG<T> *rng)
    : DynamicTransferRPUDevice<T>(x_sz, d_sz) {
  populate(par, rng);
}

// copy constructor
template <typename T>
DynamicTransferRPUDevice<T>::DynamicTransferRPUDevice(const DynamicTransferRPUDevice<T> &other)
    : ChoppedTransferRPUDevice<T>(other) {
  running_mean_ = other.running_mean_;
  past_mean_ = other.past_mean_;
  in_chopper_switched_ = other.in_chopper_switched_;
  transfers_since_in_chop_ = other.transfers_since_in_chop_;
  n_transfers_ = other.n_transfers_;
  batch_write_enabled_ = other.batch_write_enabled_;

  feedback_data_ = other.feedback_data_;
  feedback_data_idx_ = other.feedback_data_idx_;
  count_lr_scale_ = other.count_lr_scale_;
}

// copy assignment
template <typename T>
DynamicTransferRPUDevice<T> &
DynamicTransferRPUDevice<T>::operator=(const DynamicTransferRPUDevice<T> &other) {

  DynamicTransferRPUDevice<T> tmp(other);
  swap(*this, tmp);
  return *this;
}

// move constructor
template <typename T>
DynamicTransferRPUDevice<T>::DynamicTransferRPUDevice(
    DynamicTransferRPUDevice<T> &&other) noexcept {
  *this = std::move(other);
}

// move assignment
template <typename T>
DynamicTransferRPUDevice<T> &
DynamicTransferRPUDevice<T>::operator=(DynamicTransferRPUDevice<T> &&other) noexcept {
  ChoppedTransferRPUDevice<T>::operator=(std::move(other));
  running_mean_ = std::move(other.running_mean_);

  past_mean_ = std::move(other.past_mean_);
  in_chopper_switched_ = std::move(other.in_chopper_switched_);
  transfers_since_in_chop_ = std::move(other.transfers_since_in_chop_);
  n_transfers_ = other.n_transfers_;
  batch_write_enabled_ = other.batch_write_enabled_;

  feedback_data_ = other.feedback_data_;
  feedback_data_idx_ = other.feedback_data_idx_;
  count_lr_scale_ = other.count_lr_scale_;

  return *this;
}

/*********************************************************************************/
/* populate */

template <typename T>
void DynamicTransferRPUDevice<T>::populate(
    const DynamicTransferRPUDeviceMetaParameter<T> &p, RealWorldRNG<T> *rng) {

  ChoppedTransferRPUDevice<T>::populate(p, rng);
  const auto &par = getPar();

  T weight_granularity = this->rpu_device_vec_[0]->getWeightGranularity();

  running_mean_.resize((size_t)this->size_, 0);
  past_mean_.resize((size_t)this->size_, 0);
  in_chopper_switched_.resize((size_t)par.getInSize(), false);
  transfers_since_in_chop_.assign((size_t)par.getInSize(), 0);
  n_transfers_ = 0;
  batch_write_enabled_ = false;

  // past momentum related
  T w_max = this->rpu_device_vec_[0]->getNumStates() * weight_granularity / (T)2.0;
  T period = (T)par.getInSize() * (T)fabsf(par.transfer_every) * (T)par.getNumInChopSamples();
  count_lr_scale_ = (T)1.0;

  std::vector<T> v;
  v.resize(FEEDBACK_N);
  v[FEEDBACK_TARGET] =
      MIN(MAX((w_max - weight_granularity) * par.experimental_feedback_target, weight_granularity),
          w_max);
  v[FEEDBACK_ESTIMATE] = (T)0.0;
  v[FEEDBACK_MOD] = period * (T)par.experimental_feedback_mod;
  feedback_data_idx_ = 0;
  feedback_data_ = v;
}

template <typename T> int DynamicTransferRPUDevice<T>::resetCounters(bool force) {
  n_transfers_ = 0;
  batch_write_enabled_ = false;
  std::fill(in_chopper_switched_.begin(), in_chopper_switched_.end(), false);
  std::fill(transfers_since_in_chop_.begin(), transfers_since_in_chop_.end(), 0);
  return ChoppedTransferRPUDevice<T>::resetCounters(force);
}

template <typename T>
void DynamicTransferRPUDevice<T>::initUpdateCycle(
    T **weights,
    const PulsedUpdateMetaParameter<T> &up,
    T current_lr,
    int m_batch_info,
    const T *x_input,
    const int x_inc,
    const T *d_input,
    const int d_inc) {
  if (this->batch_sample_idx_ == 0) {
    // Match CUDA's batch-level post-warmup write gate:
    //   nwo_counter > n_wo  <=>  n_transfers_ > 0 (at least one transfer in a prior batch)
    //   cwo_counter > n_period  <=>  current_update_idx_ + m_batch > n_samples * in_size * every
    const auto &par = getPar();
    const int mb = MAX(m_batch_info, 1);
    const int every = this->getTransferEvery(0, mb, up);
    const uint64_t n_period =
        (uint64_t)par.getNumInChopSamples() * (uint64_t)par.getInSize() * (uint64_t)every;
    batch_write_enabled_ =
        (every > 0) && (n_transfers_ > 0) && (this->current_update_idx_ + (uint64_t)mb > n_period);
  }
  ChoppedTransferRPUDevice<T>::initUpdateCycle(
      weights, up, current_lr, m_batch_info, x_input, x_inc, d_input, d_inc);
}

/*********************************************************************************/
/* transfer */
template <typename T>
void DynamicTransferRPUDevice<T>::readAndUpdate(
    int to_device_idx,
    int from_device_idx,
    const T lr,
    const T *vec,
    const int n_vec,
    const T reset_prob_in,
    const int i_slice_start,
    const int m_batch_info) {

  UNUSED(reset_prob_in);

  if (lr == (T)0.0) {
    return;
  }
  // we assume that n_vec is always one (n_reads_per_transfer==1) ensured by Chopped
  if (n_vec != 1) {
    RPU_FATAL("Only single row transfer supported.");
  }

  if (to_device_idx != 1 && from_device_idx != 1) {
    RPU_FATAL("Only 2 devices supported");
  }
  const int FROM_DEVICE_IDX = 0;
  const int TO_DEVICE_IDX = 1;

  const auto &par = getPar();
  int in_size = par.getInSize();
  int out_size = par.getOutSize();
  const T to_weight_granularity = this->rpu_device_vec_[TO_DEVICE_IDX]->getWeightGranularity();
  const T from_weight_granularity = this->rpu_device_vec_[FROM_DEVICE_IDX]->getWeightGranularity();
  const T lr_abs = (T)fabsf(lr);

  // buffer weight is x_size major, we need to write out_size
  const bool use_cols = par.transfer_columns;
  const int w_inc = use_cols ? in_size : 1;
  const int i_w_start = use_cols ? i_slice_start : this->x_size_ * (i_slice_start);

  T *mean_w = running_mean_.data();

  // only n_vec=1 supported and sequential update supported
  const T *v_in = vec;
  bool in_chop = this->in_chopper_[i_slice_start];

  // Apply in_chopper to the read input vector before transfer_io (matching CUDA)
  this->transfer_tmp_.resize(out_size);
  T *v_out = this->transfer_tmp_.data();
  if (in_chop) {
    this->transfer_in_tmp_.resize(in_size);
    for (int k = 0; k < in_size; ++k) {
      this->transfer_in_tmp_[k] = -v_in[k];
    }
    this->readVector(FROM_DEVICE_IDX, this->transfer_in_tmp_.data(), v_out, 1.0);
  } else {
    this->readVector(FROM_DEVICE_IDX, v_in, v_out, 1.0);
  }

  // update running mean and std and do the actual write
  const unsigned int n_samples = par.getNumInChopSamples();
  const T sample_momentum = (T)MIN(par.tail_weightening / (T)n_samples, (T)1.0);
  const bool previously_switched = in_chopper_switched_[i_slice_start];
  in_chopper_switched_[i_slice_start] = false;
  int current_sample = transfers_since_in_chop_[i_slice_start];

  T *past_mean_w = past_mean_.data();
  T *fp_w = this->transfer_buffer_vec_[FROM_DEVICE_IDX].data();
  T lr_scale = par.getTransferLRScale(
      from_weight_granularity, to_weight_granularity, lr_abs, this->getCurrentCountLR(),
      m_batch_info);

  if (par.experimental_correct_accumulation) {
    lr_scale /= MIN((T)(current_sample + 1), (T)1.0 / from_weight_granularity);
  }

  const int max_steps = this->transfer_pwu_->getUpPar().desired_BL;
  T buffer_cap = (T)max_steps * par.buffer_cap;
  const bool forget_buffer = par.forget_buffer;
  unsigned int non_zero_count = 0;
  const T momentum = par.momentum;
  int i_w = i_w_start;

  PRAGMA_SIMD
  for (int j = 0; j < out_size; j++) {

    // Remove the applied in_chopper sign (matching CUDA's `val = (in_chop < 0) ? -raw_val : raw_val`)
    T val = in_chop ? -v_out[j] : v_out[j];
    T n_steps = 0.0;
    T omega = fp_w[i_w];
    T mu_past = past_mean_w[i_w];

    if (previously_switched) {
      // reset mean estimation, and begin new chopper phase
      T m_w = mean_w[i_w];
      if (par.experimental_fast_lr_feedback) {
        T past_signal = (T)fabsf(past_mean_w[i_w] - m_w);
        feedback_data_[FEEDBACK_ESTIMATE] = MAX(feedback_data_[FEEDBACK_ESTIMATE], past_signal);
      }
      mu_past = m_w;
      past_mean_w[i_w] = mu_past;
      // mean_w[i_w] = val;  // no reset!
    }
    // update actual value with new reference
    T dw = (val - mu_past);
    dw = (in_chop != this->out_chopper_[j]) ? -dw : dw;
    omega += dw * lr_scale;

    if ((T)fabsf(omega) >= (T)1.0) {
      n_steps = MAX(MIN(truncf(omega), max_steps), -max_steps);

      if (forget_buffer) {
        omega *= momentum;
      } else {
        omega -= ((T)1.0 - momentum) * n_steps;
        if (buffer_cap > (T)0.0) {
          omega = MIN(MAX(omega, -buffer_cap), buffer_cap);
        }
      }
      non_zero_count += 1;
    }

    fp_w[i_w] = omega;
    v_out[j] = -n_steps; // write sign corrected
    mean_w[i_w] = mean_w[i_w] * ((T)1.0 - sample_momentum) + val * sample_momentum;

    i_w += w_inc;
  }

  if (previously_switched) {
    current_sample = 0;
  }
  transfers_since_in_chop_[i_slice_start] = current_sample + 1;
  n_transfers_++;

  if ((non_zero_count > 0) && batch_write_enabled_) {
    T write_lr = par.getWriteLR(to_weight_granularity);
    this->writeVector(TO_DEVICE_IDX, v_in, v_out, write_lr, 1);
  }

  bool switch_choppers = false;
  if (par.in_chop_random) {
    if (this->rw_rng_.sampleUniform() < par.in_chop_prob) {
      switch_choppers = true;
    }
  } else {
    const uint64_t in_chop_every = MAX((int)ceilf((T)1.0 / par.in_chop_prob), 1);
    switch_choppers = (this->transfer_counter_ % in_chop_every) == 0;
  }

  if (switch_choppers) {
    // reset chopper for each.
    this->in_chopper_[i_slice_start] = !this->in_chopper_[i_slice_start];
    in_chopper_switched_[i_slice_start] = true;
  }

  if (i_slice_start == in_size - 1) {
    // only advance after full matrix transfer
    this->transfer_counter_++;
  }
}

template <typename T>
T DynamicTransferRPUDevice<T>::getPulseCountLearningRate(
    T lr, int current_m_batch, const PulsedUpdateMetaParameter<T> &up) {

  T count_lr = ChoppedTransferRPUDevice<T>::getPulseCountLearningRate(lr, current_m_batch, up);

  getPar().computeCountLRFeedback(
      count_lr_scale_, feedback_data_, feedback_data_idx_, this->current_update_idx_,
      current_m_batch);

  count_lr *= count_lr_scale_;
  this->setCurrentCountLR(count_lr);

  return count_lr;
}
/*********************************************************************************/

template <typename T>
void DynamicTransferRPUDevice<T>::getDPNames(std::vector<std::string> &names) const {

  TransferRPUDevice<T>::getDPNames(names);
  if (!this->n_devices_) {
    return;
  }
  if (this->n_devices_ != 2) {
    RPU_FATAL("Only 2 devices supported");
  }

  std::string s1 = "buffered_FP_weight";
  names.push_back(s1);

  std::string s2 = "running_mean_weight";
  names.push_back(s2);

  std::string s3 = "past_mean_weight";
  names.push_back(s3);
}

template <typename T>
void DynamicTransferRPUDevice<T>::getDeviceParameter(T **weights, std::vector<T *> &data_ptrs) {

  std::vector<std::string> names;
  getDPNames(names);

  if (data_ptrs.size() < names.size()) {
    RPU_FATAL("Expected " << names.size() << " data pointers!");
  }
  if (!this->n_devices_) {
    return;
  }
  if (this->n_devices_ != 2) {
    RPU_FATAL("Only 2 devices supported");
  }

  TransferRPUDevice<T>::getDeviceParameter(weights, data_ptrs);

  int add_n = 3;
  size_t m = names.size() - add_n;
  for (int i = 0; i < this->size_; ++i) {
    data_ptrs[m][i] = this->transfer_buffer_vec_[0][i];
    data_ptrs[m + 1][i] = running_mean_[i];
    data_ptrs[m + 2][i] = past_mean_[i];
  }
};

template <typename T> int DynamicTransferRPUDevice<T>::getHiddenWeightsCount() const {

  if (!this->n_devices_) {
    return 0;
  }
  if (this->n_devices_ != 2) {
    RPU_FATAL("Only 2 devices supported");
  }
  int add_n = 3;

  int m = TransferRPUDevice<T>::getHiddenWeightsCount();
  return m + add_n;
}

template <typename T> std::vector<T> DynamicTransferRPUDevice<T>::getHiddenWeightsData() const {
  if (!this->n_devices_) {
    return std::vector<T>();
  }
  if (this->n_devices_ != 2) {
    RPU_FATAL("Only 2 devices supported");
  }
  std::vector<T> data = TransferRPUDevice<T>::getHiddenWeightsData();
  const size_t size = (size_t)this->size_;
  data.reserve(data.size() + 3 * size);
  data.insert(data.end(), this->transfer_buffer_vec_[0].begin(), this->transfer_buffer_vec_[0].end());
  data.insert(data.end(), running_mean_.begin(), running_mean_.end());
  data.insert(data.end(), past_mean_.begin(), past_mean_.end());
  return data;
}

template <typename T>
void DynamicTransferRPUDevice<T>::setHiddenWeights(const std::vector<T> &data) {
  /* hidden weights are expected in the usual row-major format (first x_size then d_size)*/

  if (!this->n_devices_) {
    return;
  }
  if (this->n_devices_ != 2) {
    RPU_FATAL("Only 2 devices supported");
  }

  TransferRPUDevice<T>::setHiddenWeights(data);

  size_t add_n = 3;
  size_t offset = (getHiddenWeightsCount() - add_n) * this->size_;

  if (data.size() < (size_t)offset + add_n * this->size_) {
    RPU_FATAL("Size mismatch for hidden weights.");
  }
  size_t size = this->size_;

  for (size_t i = 0; i < size; i++) {
    this->transfer_buffer_vec_[0][i] = data[offset + i];
    running_mean_[i] = data[offset + i + size];
    past_mean_[i] = data[offset + i + 2 * size];
  }
}

template <typename T>
void DynamicTransferRPUDevice<T>::setDeviceParameter(
    T **out_weights, const std::vector<T *> &data_ptrs) {

  std::vector<std::string> names;
  getDPNames(names);

  if (data_ptrs.size() < names.size()) {
    RPU_FATAL("Expected " << names.size() << " data pointers!");
  }

  TransferRPUDevice<T>::setDeviceParameter(out_weights, data_ptrs);

  int add_n = 3;
  size_t m = names.size() - add_n;

  for (int i = 0; i < this->size_; i++) {
    this->transfer_buffer_vec_[0][i] = data_ptrs[m][i];
    running_mean_[i] = data_ptrs[m + 1][i];
    past_mean_[i] = data_ptrs[m + 2][i];
  }
};

template <typename T>
void DynamicTransferRPUDevice<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  ChoppedTransferRPUDevice<T>::dumpExtra(extra, prefix);

  RPU::state_t state;

  RPU::insert(state, "in_chopper_switched", in_chopper_switched_);
  RPU::insert(state, "transfers_since_in_chop", transfers_since_in_chop_);
  RPU::insert(state, "n_transfers", n_transfers_);
  RPU::insert(state, "count_lr_scale", count_lr_scale_);
  RPU::insert(state, "feedback_data", feedback_data_);
  RPU::insert(state, "feedback_data_idx", feedback_data_idx_);

  // all other vars are handled with the getDeviceParameter
  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void DynamicTransferRPUDevice<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  ChoppedTransferRPUDevice<T>::loadExtra(extra, prefix, strict);

  auto state = RPU::selectWithPrefix(extra, prefix);

  RPU::load(state, "in_chopper_switched", in_chopper_switched_, strict);
  RPU::load(state, "transfers_since_in_chop", transfers_since_in_chop_, false);
  RPU::load(state, "n_transfers", n_transfers_, false);
  RPU::load(state, "count_lr_scale", count_lr_scale_, strict);
  RPU::load(state, "feedback_data", feedback_data_, strict);
  RPU::load(state, "feedback_data_idx", feedback_data_idx_, strict);
}

template class DynamicTransferRPUDevice<float>;
#ifdef RPU_USE_DOUBLE
template class DynamicTransferRPUDevice<double>;
#endif
#ifdef RPU_USE_FP16
template class DynamicTransferRPUDevice<half_t>;
#endif

} // namespace RPU
