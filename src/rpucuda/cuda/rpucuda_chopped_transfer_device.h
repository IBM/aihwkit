/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "chopped_weight_output.h"
#include "io_manager.h"
#include "pulsed_weight_updater.h"
#include "rpu_chopped_transfer_device.h"
#include "rpucuda_buffered_transfer_device.h"

namespace RPU {

template <typename T> class ChoppedTransferRPUDeviceCuda : public BufferedTransferRPUDeviceCuda<T> {

public:
  explicit ChoppedTransferRPUDeviceCuda() {};
  explicit ChoppedTransferRPUDeviceCuda(CudaContextPtr c, const ChoppedTransferRPUDevice<T> &other);

  ~ChoppedTransferRPUDeviceCuda() {};
  ChoppedTransferRPUDeviceCuda(const ChoppedTransferRPUDeviceCuda<T> &other);
  ChoppedTransferRPUDeviceCuda<T> &operator=(const ChoppedTransferRPUDeviceCuda<T> &other);
  ChoppedTransferRPUDeviceCuda(ChoppedTransferRPUDeviceCuda<T> &&other);
  ChoppedTransferRPUDeviceCuda<T> &operator=(ChoppedTransferRPUDeviceCuda<T> &&other);

  friend void
  swap(ChoppedTransferRPUDeviceCuda<T> &a, ChoppedTransferRPUDeviceCuda<T> &b) noexcept {
    using std::swap;
    swap(
        static_cast<BufferedTransferRPUDeviceCuda<T> &>(a),
        static_cast<BufferedTransferRPUDeviceCuda<T> &>(b));
    swap(a.cwo_, b.cwo_);
    swap(a.m_x_, b.m_x_);
    swap(a.m_d_, b.m_d_);
    swap(a.d_sparsity_, b.d_sparsity_);
    swap(a.h_sum_abs_max_, b.h_sum_abs_max_);
    swap(a.h_d_noz_, b.h_d_noz_);
    swap(a.pending_abs_max_m_batch_, b.pending_abs_max_m_batch_);
    swap(a.pending_d_noz_m_batch_, b.pending_d_noz_m_batch_);
  };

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

  void populateFrom(const AbstractRPUDevice<T> &rpu_device) override;

  void transfer(
      int to_device_idx,
      int from_device_idx,
      const PulsedUpdateMetaParameter<T> &current_up,
      const T current_sgd_lr,
      const T current_count_lr) override;

  void readAndUpdate(
      int to_device_idx,
      int from_device_idx,
      int i_slice_start,
      const T lr,
      const T count_lr,
      const T *x_input,
      const int n_vec,
      const PulsedUpdateMetaParameter<T> &up) override;

  void readMatrix(int device_idx, const T *in_vec, T *out_vec, int m_batch, T alpha) override;

  void writeMatrix(
      int device_idx,
      const T *in_vec,
      const T *out_vec,
      int m_batch,
      const T lr,
      const PulsedUpdateMetaParameter<T> &up) override;

  pwukpvec_t<T> getUpdateKernels(
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans,
      const PulsedUpdateMetaParameter<T> &up) override;

  ChoppedTransferRPUDeviceMetaParameter<T> &getPar() const {
    return static_cast<ChoppedTransferRPUDeviceMetaParameter<T> &>(
        SimpleRPUDeviceCuda<T>::getPar());
  };
  ChoppedTransferRPUDeviceCuda<T> *clone() const override {
    return new ChoppedTransferRPUDeviceCuda<T>(*this);
  };
  void dumpExtra(RPU::state_t &extra, const std::string prefix) override;
  void loadExtra(const RPU::state_t &extra, const std::string prefix, bool strict) override;

  bool getWeightOutputSignalParams(
      int m_batch,
      const PulsedUpdateMetaParameter<T> &up,
      int &wo_batch_start,
      int &wo_every) const override {
    UNUSED(up);
    if (!cwo_ || !cwo_->getPar().isEnabled() || cwo_->getEvery() <= 0) {
      return false;
    }
    const int every = cwo_->getEvery();
    const int batch_start = cwo_->getNextBatchStart();
    if (batch_start + m_batch < every) {
      return false;
    }
    wo_every = every;
    wo_batch_start = batch_start;
    return true;
  };

protected:
  void reduceToWeights(CudaContextPtr c, T *dev_weights) override;
  int getTransferEvery(
      int didx, int m_batch, const PulsedUpdateMetaParameter<T> &up) const override;
  T getPulseCountLearningRate(
      T lr, int current_m_batch, const PulsedUpdateMetaParameter<T> &up) override;
  std::unique_ptr<ChoppedWeightOutput<T>> cwo_ = nullptr;
  inline T getCurrentGradStrength() const {
    finishAutoScale();
    return m_x_ * m_d_;
  };
  inline T getCurrentDSparsity() const {
    finishAutoScale();
    return d_sparsity_;
  };

private:
  /* The statistics of an update are copied to the host without waiting for the device. They are
     only needed in the next update, so that m_x_, m_d_, and d_sparsity_ are updated later. Needs to
     be called before any of them is used. */
  void startAutoScale(const BitLineMaker<T> *blm, int m_batch, bool d_sparsity);
  void finishAutoScale() const;

  mutable T m_x_ = (T)0.0;
  mutable T m_d_ = (T)0.0;
  mutable T d_sparsity_ = (T)0.0;
  std::unique_ptr<CudaHostValues<T>> h_sum_abs_max_ = nullptr;
  std::unique_ptr<CudaHostValues<uint32_t>> h_d_noz_ = nullptr;
  mutable int pending_abs_max_m_batch_ = 0; // 0: nothing to read
  mutable int pending_d_noz_m_batch_ = 0;
};

} // namespace RPU
