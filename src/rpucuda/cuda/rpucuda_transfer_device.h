/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "chopped_weight_output.h"
#include "cuda_math_util.h"
#include "forward_backward_pass.h"
#include "io_manager.h"
#include "pulsed_weight_updater.h"
#include "rpu_transfer_device.h"
#include "rpucuda_pulsed_device.h"
#include "rpucuda_vector_device.h"
#include <cmath>

namespace RPU {

template <typename T> struct DirectDiagReadParams {
  bool enabled = false;
  bool is_perfect = false;
  bool transfer_columns = true;
  bool need_rng = false;
  bool out_sto_round = false;
  T in_pos = (T)1.0;
  T in_neg = (T)-1.0;
  T out_noise = (T)0.0;
  T out_bound = (T)0.0;
  T out_res = (T)0.0;
  T out_scale = (T)1.0;
  T out_asymmetry = (T)0.0;
};

namespace detail {
inline float transferHostRint(float x) { return std::rint(x); }
#ifdef RPU_USE_DOUBLE
inline double transferHostRint(double x) { return std::rint(x); }
#endif
#ifdef RPU_USE_FP16
inline half_t transferHostRint(half_t x) { return (half_t)std::rint((float)x); }
#endif

template <typename T>
inline T
applyTransferInputScalar(T value, const T inp_res, const T inp_bound, const T inp_asymmetry) {
  if (inp_res > (T)0.0) {
    value /= inp_res;
    value = inp_res * transferHostRint(value);
  }
  value = (value > inp_bound) ? inp_bound : value;
  value = (value < -inp_bound) ? -inp_bound : value;
  if (inp_asymmetry != (T)0.0 && value < (T)0.0) {
    value *= ((T)1.0 - inp_asymmetry);
  }
  return value;
}

template <typename T> inline bool canUseDirectDiagRead(const IOMetaParameter<T> &io) {
  if (io.isPerfect()) {
    return true;
  }
  return (io.noise_management == NoiseManagementType::None) &&
         (io.bound_management == BoundManagementType::None) && (io.inp_noise == (T)0.0) &&
         (!io.inp_sto_round || io.inp_res <= (T)0.0) && (io.mv_type == AnalogMVType::OnePass) &&
         (io.w_noise <= (T)0.0) && (io.ir_drop <= (T)0.0) && (io.w_read_asymmetry_dtod <= (T)0.0) &&
         !io.hasVoltageOffsets() && !io.hasNLCalibration() && (io.out_noise_std <= (T)0.0);
}

template <typename T>
inline DirectDiagReadParams<T>
makeDirectDiagReadParams(const IOMetaParameter<T> &io, bool transfer_columns, T alpha) {
  DirectDiagReadParams<T> p;
  if (!canUseDirectDiagRead(io)) {
    return p;
  }
  p.enabled = true;
  p.is_perfect = io.isPerfect();
  p.transfer_columns = transfer_columns;
  p.out_scale = alpha * io.out_scale;
  if (p.is_perfect) {
    p.in_pos = (T)1.0;
    p.in_neg = (T)-1.0;
  } else {
    p.in_pos = applyTransferInputScalar<T>((T)1.0, io.inp_res, io.inp_bound, io.inp_asymmetry);
    p.in_neg = applyTransferInputScalar<T>((T)-1.0, io.inp_res, io.inp_bound, io.inp_asymmetry);
    p.out_noise = io.out_noise;
    p.out_bound = io.out_bound;
    p.out_res = io.out_res;
    p.out_sto_round = io.out_sto_round && (io.out_res > (T)0.0);
    p.out_asymmetry = io.out_asymmetry;
    p.need_rng = (io.out_noise > (T)0.0) || p.out_sto_round;
  }
  return p;
}

#ifdef __CUDACC__
template <typename T>
__device__ __forceinline__ T readDirectDiagValue(
    const T *output_weights,
    const int inp_idx,
    const int i_vec,
    const int out_idx,
    const int n_vec,
    const chop_t in_chop,
    const DirectDiagReadParams<T> &rp,
    curandState &local_state) {
  const T w = rp.transfer_columns ? output_weights[inp_idx]
                                  : output_weights[i_vec + n_vec * out_idx];
  T value = w * ((in_chop > 0) ? rp.in_pos : rp.in_neg);
  if (!rp.is_perfect) {
    if (rp.out_asymmetry != (T)0.0 && value < (T)0.0) {
      value *= ((T)1.0 - rp.out_asymmetry);
    }
    if (rp.out_noise > (T)0.0) {
      value += rp.out_noise * (T)curand_normal(&local_state);
    }
    if (rp.out_res > (T)0.0) {
      value /= rp.out_res;
      if (rp.out_sto_round) {
        value += (T)curand_uniform(&local_state) - (T)0.5;
      }
      value = rp.out_res * RPU_ROUNDFUN(value);
    }
    value = (value > rp.out_bound) ? rp.out_bound : value;
    value = (value < -rp.out_bound) ? -rp.out_bound : value;
  }
  return value * rp.out_scale;
}
#endif
} // namespace detail

template <typename T> class TransferRPUDeviceCuda : public VectorRPUDeviceCuda<T> {

public:
  explicit TransferRPUDeviceCuda() {};
  // explicit TransferRPUDeviceCuda(CudaContextPtr  c, int x_size, int d_size);
  explicit TransferRPUDeviceCuda(CudaContextPtr c, const TransferRPUDevice<T> &other);

  ~TransferRPUDeviceCuda() {};
  TransferRPUDeviceCuda(const TransferRPUDeviceCuda<T> &other);
  TransferRPUDeviceCuda<T> &operator=(const TransferRPUDeviceCuda<T> &other);
  TransferRPUDeviceCuda(TransferRPUDeviceCuda<T> &&other);
  TransferRPUDeviceCuda<T> &operator=(TransferRPUDeviceCuda<T> &&other);

  friend void swap(TransferRPUDeviceCuda<T> &a, TransferRPUDeviceCuda<T> &b) noexcept {
    using std::swap;
    swap(static_cast<VectorRPUDeviceCuda<T> &>(a), static_cast<VectorRPUDeviceCuda<T> &>(b));

    swap(a.transfer_vecs_, b.transfer_vecs_);
    swap(a.transfer_iom_, b.transfer_iom_);
    swap(a.transfer_pwu_, b.transfer_pwu_);
    swap(a.transfer_fb_pass_, b.transfer_fb_pass_);
    swap(a.current_slice_indices_, b.current_slice_indices_);
    swap(a.fully_hidden_, b.fully_hidden_);
    swap(a.has_one_hot_transfer_vecs_, b.has_one_hot_transfer_vecs_);
    swap(a.weight_output_disabled_, b.weight_output_disabled_);
    swap(a.weight_output_, b.weight_output_);
  };

  void populateFrom(const AbstractRPUDevice<T> &rpu_device) override;
  TransferRPUDeviceMetaParameter<T> &getPar() const {
    return static_cast<TransferRPUDeviceMetaParameter<T> &>(SimpleRPUDeviceCuda<T>::getPar());
  };
  TransferRPUDeviceCuda<T> *clone() const override { return new TransferRPUDeviceCuda<T>(*this); };

  void setHiddenUpdateIdx(int idx) override {};
  void dumpExtra(RPU::state_t &extra, const std::string prefix) override;
  void loadExtra(const RPU::state_t &extra, const std::string prefix, bool strict) override;

  void runUpdateKernel(
      pwukp_t<T> kpars,
      CudaContextPtr up_context,
      T *dev_weights,
      int m_batch,
      const BitLineMaker<T> *blm,
      const PulsedUpdateMetaParameter<T> &up,
      const T lr,
      curandState_t *dev_states,
      int one_sided = 0,
      uint32_t *x_counts_chunk = nullptr,
      uint32_t *d_counts_chunk = nullptr,
      const ChoppedWeightOutput<T> *cwo = nullptr) override;

  virtual void transfer(
      int to_device_idx,
      int from_device_idx,
      const PulsedUpdateMetaParameter<T> &current_up,
      const T current_sgd_lr,
      const T current_count_lr);

  void decayWeights(T *dev_weights, bool bias_no_decay) override;
  void decayWeights(T *dev_weights, T alpha, bool bias_no_decay) override;
  void driftWeights(T *dev_weights, T time_since_epoch) override;
  void diffuseWeights(T *dev_weights) override;
  void clipWeights(T *dev_weights, T clip) override;
  void resetCols(T *dev_weights, int start_col, int n_cols, T reset_prob) override;

  // uses the getPar().transfer_up and getPar().transfer_io to make a forward with transfer_vec and
  // update
  virtual void readAndUpdate(
      int to_device_idx,
      int from_device_idx,
      int i_slice_start,
      const T lr,
      const T count_lr,
      const T *x_input,
      const int n_vec,
      const PulsedUpdateMetaParameter<T> &up);

  virtual void writeMatrix(
      int device_idx,
      const T *in_vec,
      const T *out_vec,
      int m_batch,
      const T lr,
      const PulsedUpdateMetaParameter<T> &up);

  virtual void readMatrix(int device_idx, const T *in_vec, T *out_vec, int m_batch, T alpha);

  pwukpvec_t<T> getUpdateKernels(
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans,
      const PulsedUpdateMetaParameter<T> &up) override;

  T getPulseCountLearningRate(
      T learning_rate, int current_m_batch, const PulsedUpdateMetaParameter<T> &up) override;

  void disableWeightOutput() override { weight_output_disabled_ = true; };
  inline bool hasOneHotTransferVecs() const { return has_one_hot_transfer_vecs_; };
  inline bool hasAllocatedTransferVecs() const { return transfer_vecs_ != nullptr; };

  bool getWeightOutputSignalParams(
      int m_batch,
      const PulsedUpdateMetaParameter<T> &up,
      int &wo_batch_start,
      int &wo_every) const override {
    if (!usesWeightOutput()) {
      return false;
    }
    const int t_every = getTransferEvery(0, m_batch, up);
    if (t_every <= 0) {
      return false;
    }
    const int batch_start = (int)(this->current_update_idx_ % (uint64_t)t_every);
    if (batch_start + m_batch < t_every) {
      return false;
    }
    wo_every = t_every;
    wo_batch_start = batch_start;
    return true;
  };

protected:
  void reduceToWeights(CudaContextPtr c, T *dev_weights) override;
  virtual int
  getTransferEvery(int device_idx, int m_batch, const PulsedUpdateMetaParameter<T> &up) const;

  void readWeightOutputs(
      const ChoppedWeightOutput<T> &cwo, T *out_vec, T alpha, int max_vec_chunk_size = 0);
  void readOneHot(int device_idx, int i_start, T *out_vec, int m_batch, T alpha);
  void writeOneHot(
      int device_idx,
      const T *out_vec,
      int i_start,
      int m_batch,
      const T lr,
      const PulsedUpdateMetaParameter<T> &up);
  virtual void readAndUpdateWeightOutputs(
      const ChoppedWeightOutput<T> &cwo, const T lr, const PulsedUpdateMetaParameter<T> &up);

  std::unique_ptr<CudaArray<T>> transfer_vecs_ = nullptr;
  std::unique_ptr<InputOutputManager<T>> transfer_iom_ = nullptr;
  std::unique_ptr<PulsedWeightUpdater<T>> transfer_pwu_ = nullptr;
  std::unique_ptr<ForwardBackwardPassIOManagedCuda<T>> transfer_fb_pass_ = nullptr;
  std::vector<int> current_slice_indices_;
  bool fully_hidden_ = false;

private:
  void initialize(bool transfer_columns);
  bool usesWeightOutput() const;
  void updateWithWeightOutput(
      pwukp_t<T> kpars,
      CudaContextPtr c,
      int m_batch,
      const BitLineMaker<T> *blm,
      const PulsedUpdateMetaParameter<T> &up,
      const T lr,
      curandState_t *dev_states,
      int one_sided,
      int transfer_every);
  void transferHigherOrder(
      int current_m_batch, int m_batch, const PulsedUpdateMetaParameter<T> &up, const T lr);

  bool has_one_hot_transfer_vecs_ = false;
  bool weight_output_disabled_ = false;
  std::unique_ptr<ChoppedWeightOutput<T>> weight_output_ = nullptr;
};

} // namespace RPU
