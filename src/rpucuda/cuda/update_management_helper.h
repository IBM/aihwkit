/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"
#include "maximizer.h"
#include "rpu_pulsed_meta_parameter.h"
#ifdef __CUDACC__
#include "cuda_fp16_util.h"
#endif

namespace RPU {

#ifdef __CUDACC__
/* Scale and (if ublm) the K value of one vector. Does not change K without ublm. */
template <typename T>
__device__ __forceinline__ void getScaleAndK(
    T &scale,
    int &K,
    const T x_val,
    const T d_amax,
    const bool ublm,
    const T weight_granularity,
    const T abs_lr,
    const int Kmax,
    const T um_grad_scale) {

  T d_val = d_amax * um_grad_scale;
  T k_val = abs_lr * x_val * d_val / weight_granularity;

  if (k_val > (T)0.0) {
    if (k_val > (T)Kmax) {
      d_val *= (T)Kmax / k_val;
    }
    scale = sqrt(x_val / d_val);

    if (ublm) {
      int k = ceil(k_val);
      K = (k <= Kmax) ? k : Kmax;
    }
  } else {
    // dummy: lr, x, or d is all zero
    scale = 1;
    if (ublm) {
      K = 1;
    }
  }
}

template <typename T>
__device__ __forceinline__ void getScaleAndKSprob(
    T &scale,
    int &K,
    T &x_sprob,
    T &d_sprob,
    const T x_val,
    const T d_amax,
    const bool um,
    const bool ublm,
    const T weight_granularity,
    const T abs_lr,
    const int Kmax,
    const T um_grad_scale,
    const T x_scaleprob_in,
    const T d_scaleprob_in) {

  getScaleAndK<T>(scale, K, x_val, d_amax, ublm, weight_granularity, abs_lr, Kmax, um_grad_scale);

  const T lr_div_dwmin = abs_lr / weight_granularity;
  T x_sp;
  T d_sp;
  if (ublm) {
    T sp = (K > 0) ? (T)sqrt(lr_div_dwmin / (T)K) : (T)0.0;
    x_sp = sp;
    d_sp = sp;
  } else {
    T default_sp = (Kmax > 0) ? (T)sqrt(lr_div_dwmin / (T)Kmax) : (T)0.0;
    x_sp = (x_scaleprob_in >= (T)0.0) ? x_scaleprob_in : default_sp;
    d_sp = (d_scaleprob_in >= (T)0.0) ? d_scaleprob_in : default_sp;
  }

  if (um) {
    d_sprob = d_sp * scale;
    x_sprob = x_sp / scale;
  } else {
    d_sprob = d_sp;
    x_sprob = x_sp;
  }
}
#endif

template <typename T> struct OneHotUMParams {
  T *x_amax = nullptr;
  T *d_amax = nullptr;
  T *scale = nullptr;
  T *x_sprob = nullptr;
  T *d_sprob = nullptr;
  int *K_values = nullptr;
  bool um = false;
  bool ublm = false;
  T weight_granularity = (T)0.0;
  T abs_lr = (T)0.0;
  int Kmax = 0;
  T um_grad_scale = (T)0.0;
  T x_scaleprob = (T)0.0;
  T d_scaleprob = (T)0.0;
};

template <typename T> class UpdateManagementHelper {

public:
  explicit UpdateManagementHelper(CudaContextPtr c, int x_size, int d_size);

  template <typename XInputIteratorT, typename DInputIteratorT>
  void computeKandScaleValues(
      XInputIteratorT x_in,
      DInputIteratorT d_in,
      const T dw_min,
      const T lr,
      const bool update_management,
      const bool update_bl_management,
      const int m_batch,
      const bool x_trans,
      const bool d_trans,
      const int Kmax,
      const T um_reg_scale,
      const T um_grad_scale,
      const T x_scaleprob = (T)-1.0,
      const T d_scaleprob = (T)-1.0,
      uint32_t *zero_value = nullptr, // is set to zero (if given)
      const int wo_batch_start = 0,
      const int wo_every = 0,
      const bool need_kc_and_sum = true);

  // Centralized eligibility & setup for callers (e.g. TTv1 fused readout) that compute
  // one-hot UM/UBLM values inline before invoking computeKandScaleValues().
  // All UM-mode checks live here so adding new UM types stays localized to UpdateManagementHelper.
  bool tryPreparePrecomputedOneHotUM(
      const PulsedUpdateMetaParameter<T> &up,
      int m_batch,
      bool x_eye,
      T weight_granularity,
      T lr,
      OneHotUMParams<T> &out);

  inline uint32_t *getPrecomputedWOSignalsData(
      int m_batch, int wo_batch_start, int wo_every, int signals_size) const {
    if (wo_signals_every_ > 0 && wo_signals_m_batch_ == m_batch &&
        wo_signals_batch_start_ == wo_batch_start && wo_signals_every_ == wo_every &&
        wo_signals_size_ == signals_size && dev_wo_signals_ != nullptr) {
      return dev_wo_signals_->getData();
    }
    return nullptr;
  };

  void computeKcBlock(int m_batch);
  void computeKc(int m_batch);

  void translateTransToBatchOrder64(
      uint64_t *x_counts_bo64,
      uint64_t *d_counts_bo64,
      const uint32_t *x_counts,
      const uint32_t *d_counts,
      const int m_batch,
      const int BL,
      const bool update_bl_management);

  inline kagg_t *getKnData(bool ublm, int m_batch) const {
    if (ublm) {
      return dev_Kc_values_->getData() + m_batch;
    } else {
      return nullptr;
    }
  };
  inline kagg_t *getKcValueData() const { return dev_Kc_values_->getData(); };
  inline int getBo64Batch(int m_batch, int BL) const {
    return (m_batch * BL + 31) / 32;
  }; // this is for no UBLM

  inline int *getKValueData() const { return dev_K_values_->getData(); };
  inline kagg_t *getKcBlockData() const { return dev_Kc_block_->getData(); };
  inline kagg_t *getKcBlockAggregateData() const { return dev_Kc_block_aggregate_->getData(); };
  kagg_t getKnValue(bool ublm, int m_batch, int K) const;
  inline T *getXSprobData() const { return dev_x_sprob_values_->getData(); };
  inline T *getDSprobData() const { return dev_d_sprob_values_->getData(); };

  // for debug
  inline const CudaArray<int> &getKValues() const { return *dev_K_values_; };
  inline void getScaleValues(T *dest) const { dev_scale_values_->copyTo(dest); };
  inline void getXSprobValues(T *dest) const { dev_x_sprob_values_->copyTo(dest); };
  inline void getDSprobValues(T *dest) const { dev_d_sprob_values_->copyTo(dest); };
  inline void getKValues(int *dest) const { dev_K_values_->copyTo(dest); };
  inline void getXMaxValues(T *dest) const { x_maximizer_->copyMaxValuesToHost(dest); };
  inline void getDMaxValues(T *dest) const { d_maximizer_->copyMaxValuesToHost(dest); };

  void getAverageAbsMax(T &m_x, T &m_d, int m_batch) const;
  /* Same, but without waiting: copies the two sums over the batch */
  void copySumAbsMaxToHost(CudaHostValues<T> &host_values, int m_batch) const;
  void getAverageLogAbsMax(T &m_x, T &m_d, int m_batch) const;
  void getAbsMax(T &m_x, T &m_d, int m_batch) const;

private:
  void initializeBuffers(int m_batch);
  void computeSumAbsMax(int m_batch) const;

  CudaContextPtr context_ = nullptr;

  int x_size_ = 0;
  int d_size_ = 0;
  int buffer_m_batch_ = 0;
  int nthreads_ = 0;
  // batch size for which Kc and the sums have been computed together with the current K values
  int single_block_m_batch_ = 0;
  struct PrecomputedOneHotUM {
    bool valid = false;
    int m_batch = 0;
    bool x_eye = false;
    bool um = false;
    bool ublm = false;
    T weight_granularity = (T)0.0;
    T lr = (T)0.0;
    int Kmax = 0;
    T um_grad_scale = (T)0.0;
    T x_scaleprob = (T)0.0;
    T d_scaleprob = (T)0.0;
  };
  PrecomputedOneHotUM precomputed_one_hot_;

  int wo_signals_m_batch_ = 0;
  int wo_signals_batch_start_ = 0;
  int wo_signals_every_ = 0;
  int wo_signals_size_ = 0;

  std::unique_ptr<Maximizer<T>> x_maximizer_ = nullptr;
  std::unique_ptr<Maximizer<T>> d_maximizer_ = nullptr;

  std::unique_ptr<CudaArray<int>> dev_K_values_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_scale_values_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_x_sprob_values_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_d_sprob_values_ = nullptr;
  std::unique_ptr<CudaArray<kagg_t>> dev_Kc_values_ = nullptr;
  std::unique_ptr<CudaArray<char>> dev_Kc_temp_storage_ = nullptr;
  std::unique_ptr<CudaArray<kagg_t>> dev_Kc_block_ = nullptr;
  std::unique_ptr<CudaArray<kagg_t>> dev_Kc_block_aggregate_ = nullptr;
  std::unique_ptr<CudaArray<char>> dev_sumabsmax_temp_storage_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_sumabsmax_value_ = nullptr;
  std::unique_ptr<CudaArray<uint32_t>> dev_wo_signals_ = nullptr;
};

namespace test_helper {
template <typename T, bool ublm>
int debugKernelTranslateTransFormatToBatchOrder64Format(
    T *indata, int size, int m_batch, T scaleprob, int K);
}

} // namespace RPU
