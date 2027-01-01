/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"

namespace RPU {

struct CustomMaxAbs {
  template <typename T> __device__ __forceinline__ T operator()(const T &a, const T &b) const {
    T bval = b >= (T)0.0 ? b : -b;
    T aval = a >= (T)0.0 ? a : -a;
    return (bval > aval) ? bval : aval;
  }
};

/* Number of threads (32, 64, .., nthreads) that compute the absolute maximum of one vector. */
inline int getAbsMaxLanes(const int size, const int nthreads) {
  int n_lanes = 32;
  while (n_lanes < nthreads && n_lanes < size) {
    n_lanes *= 2;
  }
  return n_lanes;
}

#ifdef __CUDACC__
/* Absolute maximum of the part of a vector that belongs to one of n_lanes threads. */
template <typename T, typename InputIteratorT>
__device__ __forceinline__ float
laneAbsMax(const InputIteratorT &input, const int offset, const int size, const int n_lanes) {

  float max_value = 0.0f;
  for (int i = threadIdx.x % n_lanes; i < size; i += n_lanes) {
    max_value = fmaxf(max_value, fabsf((float)(T)input[offset + i]));
  }
  return max_value;
}

/* Maximum over each group of n_lanes consecutive threads. All threads of the block need to call
   it. `warp_max_values` is shared memory with one value for each warp. */
__device__ __forceinline__ float
groupMax(float max_value, const int n_lanes, float *warp_max_values) {

  for (int i_shift = 16; i_shift > 0; i_shift >>= 1) {
    max_value = fmaxf(max_value, __shfl_xor_sync(0xffffffff, max_value, i_shift));
  }
  const int n_warps = n_lanes >> 5;
  if (n_warps > 1) {
    if ((threadIdx.x & 31) == 0) {
      warp_max_values[threadIdx.x >> 5] = max_value;
    }
    __syncthreads();
    const int first_warp = (threadIdx.x / n_lanes) * n_warps;
    for (int i_warp = first_warp; i_warp < first_warp + n_warps; i_warp++) {
      max_value = fmaxf(max_value, warp_max_values[i_warp]);
    }
    __syncthreads(); // the shared memory is used again for the next vector
  }
  return max_value;
}
#endif

template <typename T> class Maximizer {

public:
  explicit Maximizer(CudaContextPtr c, int size, bool abs_if = true);

  /* computes the max/amax values */
  template <typename InputIteratorT>
  void compute(InputIteratorT dev_input, int m_batch = 1, bool trans = false);

  /* sets the computed max values to zero below thres. Caution: This
     is in-place. does not check whether compute was called. */
  void setZeroBelow(T thres);
  void saturateAbove(T thres);

  inline T *getMaxValues() { return dev_max_values_->getData(); };
  /* returns the array for the maxima of m_batch vectors, if computed elsewhere */
  inline T *initializeMaxValues(int m_batch) {
    this->initializeBatchBuffer(m_batch);
    return dev_max_values_->getData();
  };
  /* CAUTION: copies the whole buffer, which might be larger than the current batch */
  inline void copyMaxValuesToHost(T *dest) { dev_max_values_->copyTo(dest); };
  /* only the value of the first vector */
  void copyFirstMaxValueToHost(T *dest);

  void printMaxValues() { dev_max_values_->printValues(); };

private:
  void initializeBatchBuffer(int m_batch);

  int buffer_m_batch_ = 0;
  int size_ = 0;
  CudaContextPtr context_ = nullptr;

  CustomMaxAbs max_abs_op_;
  bool abs_if_ = true;

  std::unique_ptr<CudaArray<T>> dev_max_values_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_max_values0_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_offsets_ = nullptr;

  std::unique_ptr<CudaArray<char>> dev_v_temp_storage_ = nullptr;
  std::unique_ptr<CudaArray<char>> dev_m_temp_storage_ = nullptr;
};

namespace test_helper {
template <typename T>
void debugMaxBatched(const T *indata, int size, int m_batch, bool trans, T *max_values);

}

} // namespace RPU
