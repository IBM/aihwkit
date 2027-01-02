/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"
#include "maximizer.h"

namespace RPU {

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
