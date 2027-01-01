/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "chopped_weight_output.h"
#include "forward_backward_pass.h"
#include "io_manager.h"
#include "pulsed_weight_updater.h"
#include "rpu_transfer_device.h"
#include "rpucuda_pulsed_device.h"
#include "rpucuda_vector_device.h"

namespace RPU {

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

protected:
  void reduceToWeights(CudaContextPtr c, T *dev_weights) override;
  virtual int
  getTransferEvery(int device_idx, int m_batch, const PulsedUpdateMetaParameter<T> &up) const;

  void readWeightOutputs(
      const ChoppedWeightOutput<T> &cwo, T *out_vec, T alpha, int max_vec_chunk_size = 0);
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
