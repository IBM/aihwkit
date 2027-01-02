/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "maximizer.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>

#include "cuda_math_util.h"
#include "cuda_util.h"
#include "io_iterator.h"
#include "rpu_cub.h"

namespace RPU {

namespace {
template <typename T> __forceinline__ __device__ T atomicMaxFP(T *addr, T value);

template <> __forceinline__ __device__ float atomicMaxFP(float *addr, float value) {
  if (*addr >= value) {
    return *addr;
  }
  int *address_as_i = (int *)addr;
  int old = *address_as_i, assumed;
  while (__int_as_float(old) < value) {
    assumed = old;
    old = ::atomicCAS(address_as_i, assumed, __float_as_int(value));
    if (assumed == old) {
      break;
    }
  }
  return __int_as_float(old);
}

template <typename T> __forceinline__ __device__ void atomicMaxNonNegFP(T *addr, T value) {
  atomicMaxFP(addr, value);
}

template <> __forceinline__ __device__ void atomicMaxNonNegFP<float>(float *addr, float value) {
  // For non-negative IEEE-754 floats (>= +0.0f), bit representation matches int ordering.
  if (value > 0.0f && *addr < value) {
    ::atomicMax((int *)addr, __float_as_int(value));
  }
}

#ifdef RPU_USE_DOUBLE
template <> __forceinline__ __device__ double atomicMaxFP(double *addr, double value) {
  if (*addr >= value) {
    return *addr;
  }
  unsigned long long int *address_as_i = (unsigned long long int *)addr;
  unsigned long long int old = *address_as_i, assumed;
  while (__longlong_as_double(old) < value) {
    assumed = old;
    old = ::atomicCAS(address_as_i, assumed, __double_as_longlong(value));
    if (assumed == old) {
      break;
    }
  }
  return __longlong_as_double(old);
}
#endif

#ifdef RPU_USE_FP16
#ifdef RPU_BFLOAT_AS_FP16
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  if (*addr >= value) {
    return *addr;
  }
  unsigned short *address_as_i = (unsigned short *)addr;
  unsigned short old = *address_as_i, assumed;
  while (__short_as_bfloat16(old) < value) {
    assumed = old;
    old = ::atomicCAS(address_as_i, assumed, __bfloat16_as_short(value));
    if (assumed == old) {
      break;
    }
  }
  return __short_as_bfloat16(old);
}
#else
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  if (*addr >= value) {
    return *addr;
  }
  unsigned short *address_as_i = (unsigned short *)addr;
  unsigned short old = *address_as_i, assumed;
  while (__short_as_half(old) < value) {
    assumed = old;
    old = ::atomicCAS(address_as_i, assumed, __half_as_short(value));
    if (assumed == old) {
      break;
    }
  }
  return __short_as_half(old);
}
#endif
#endif
} // namespace

// 2D-grid coalesced register reduction along the outer `size` dimension for transposed input
// (layout: input[midx + j * m_batch], 0 <= midx < m_batch, 0 <= j < size).
// When gridDim.y == 1: writes directly with zero atomics.
// When gridDim.y > 1: reduces in registers and performs at most one atomicMax per thread,
// while resetting max_values0[0..buffer_m_batch-1] for the next call.
template <typename InputIteratorT, typename T, bool abs_if = true>
__global__ void kernelMaximizeBatchTrans2D(
    InputIteratorT input,
    const int size,
    const int m_batch,
    const int buffer_m_batch,
    T *max_values,
    T *max_values0,
    const T min_value) {

  const int midx = blockDim.x * blockIdx.x + threadIdx.x;

  if (gridDim.y > 1 && blockIdx.y == 0) {
    const int stride_x = blockDim.x * gridDim.x;
    for (int i = midx; i < buffer_m_batch; i += stride_x) {
      max_values0[i] = min_value;
    }
  }

  if (midx < m_batch) {
    T local_max = min_value;
    const int step = gridDim.y * m_batch;
    int idx = midx + blockIdx.y * m_batch;
    const int total_size = size * m_batch;

    for (; idx < total_size; idx += step) {
      T value = (T)input[idx];
      if (abs_if) {
        value = (value >= (T)0.0) ? value : -value;
      }
      if (value > local_max) {
        local_max = value;
      }
    }

    if (gridDim.y == 1) {
      max_values[midx] = local_max;
    } else if (local_max > min_value) {
      if (abs_if) {
        atomicMaxNonNegFP(&max_values[midx], local_max);
      } else {
        atomicMaxFP(&max_values[midx], local_max);
      }
    }
  }
}

template <typename InputIteratorT, typename T, bool abs_if = true>
__global__ void kernelMaximizeBatchTrans(
    InputIteratorT input,
    const int total_size_in,
    const int m_batch_in,
    T *max_values,
    T *max_values0,
    const T min_value) {

  // -- only use this version if m_batch < blockDim.x !!!
  // -- probably: strided version would be faster...

  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  extern __shared__ float
      block_max_values[]; // assumes that shared is of size nthreads*sizeof(float)

  const int size = total_size_in;
  const int m_batch = m_batch_in;

  block_max_values[threadIdx.x] = (float)min_value;
  __syncthreads();

  if (tid < m_batch) {
    max_values0[tid] = min_value;
  }

  if (tid < size) {

    T value = (T)input[tid];
    int midx = tid % m_batch;

    if (abs_if) {
      value = (value >= (T)0.0) ? value : -value;
    }

    atomicMaxFP(&(block_max_values[midx]), (float)value);
  }
  __syncthreads();

  int bidx = threadIdx.x;
  if (bidx < m_batch) {
    atomicMaxFP(&(max_values[bidx]), (T)block_max_values[bidx]);
  }
}

template <typename InputIteratorT, typename T, bool abs_if = true>
__global__ void kernelMaximizeBatchTrans_LargeBatch(
    InputIteratorT input,
    const int total_size_in,
    const int m_batch_in,
    T *max_values,
    T *max_values0,
    const T min_value) {

  // -- use this version if m_batch >= blockDim.x
  // -- just uses atomic on global memory

  int tid = blockDim.x * blockIdx.x + threadIdx.x;

  const int size = total_size_in;
  const int m_batch = m_batch_in;

  if (tid < m_batch) {
    max_values0[tid] = min_value;
  }

  if (tid < size) {

    T value = input[tid];

    int midx = tid % m_batch;

    if (abs_if) {
      value = (value >= (T)0.0) ? value : -value;
    }

    atomicMaxFP(&max_values[midx], value);
  }
}

template <typename T> struct IndexReader {
  __host__ __device__ IndexReader(T *data_in) { data = data_in; }
  __host__ __device__ __forceinline__ T operator()(const int &idx) const {
    return (idx > 0) ? data[idx - 1] : (T)0.0;
  }

  __host__ __device__ __forceinline__ void setData(T *data_in) { data = data_in; }

  T *data;
};

template <typename T> struct BatchTransposer {
  __host__ __device__ BatchTransposer(T *data_in, int size_in, int m_batch_in) {
    m_batch = m_batch_in;
    size = size_in;
    data = data_in;
  }
  __host__ __device__ __forceinline__ T operator()(const int &idx) const {
    return data[(idx / size) + (idx % size) * m_batch];
  }

  __host__ __device__ __forceinline__ void setSizeAndBatch(int size_in, int m_batch_in) {
    m_batch = m_batch_in;
    size = size_in;
  }

  __host__ __device__ __forceinline__ void setData(T *data_in) { data = data_in; }

  T *data;
  int size;
  int m_batch;
};

namespace test_helper {

template <typename T>
void debugMaxBatched(const T *indata, int size, int m_batch, bool trans, T *max_values) {

  int *offsets = new int[m_batch + 1];

  for (int i = 0; i <= m_batch; i++) {
    offsets[i] = i * size;
  }
  auto c_container = CudaContext(-1, false);
  CudaContextPtr c = &c_container;
  CudaArray<T> dev_in(c, size * m_batch, indata);
  CudaArray<T> dev_max_values(c, m_batch);
  dev_max_values.setConst(0);
  CudaArray<T> dev_max_values0(c, m_batch);

  CudaArray<int> dev_offsets(c, m_batch + 1, offsets);

  CUDA_CALL(cudaPeekAtLastError());
  CUDA_CALL(cudaDeviceSynchronize());

  // test transform input iterator
  int *tmp = new int[size * m_batch];
  for (int i = 0; i < size * m_batch; i++) {
    tmp[i] = i + 1;
  }
  CudaArray<int> dev_in_index(c, size * m_batch, tmp);
  CUDA_CALL(cudaDeviceSynchronize());

  IndexReader<T> idx_reader(dev_in.getData());
  RPU_CUB_NS_QUALIFIER TransformInputIterator<T, IndexReader<T>, int *> in_itr(
      dev_in_index.getData(), idx_reader);

  RPU_CUB_NS_QUALIFIER CountingInputIterator<int> index(0);
  BatchTransposer<T> batch_transposer(dev_in.getData(), size, m_batch);
  RPU_CUB_NS_QUALIFIER
  TransformInputIterator<T, BatchTransposer<T>, RPU_CUB_NS_QUALIFIER CountingInputIterator<int>>
      in_trans_itr(index, batch_transposer);

  IndexReader<int> idx_reader_host(tmp);
  RPU_CUB_NS_QUALIFIER TransformInputIterator<int, IndexReader<int>, int *> test_host(
      tmp, idx_reader_host);
  std::cout << test_host[0] << std::endl;

  CustomMaxAbs max_abs;
  // Determine temporary device storage requirements
  void *d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
      d_temp_storage, temp_storage_bytes, in_itr, dev_max_values.getData(), m_batch,
      dev_offsets.getData(), dev_offsets.getData() + 1, max_abs, (T)0.0, c->getStream());
  // Allocate temporary storage
  cudaMalloc(&d_temp_storage, temp_storage_bytes);
  CUDA_CALL(cudaDeviceSynchronize());

  int nthreads = c->getNThreads();
  int nblocks = c->getNBlocks(size * m_batch, nthreads);
  cudaStream_t s = c->getStream();

  CUDA_TIMING_INIT;
  CUDA_TIMING_START(c);

  if (trans) {

    // this works, too, but has some performance hit, because of non-aligned memory reads
    // RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(d_temp_storage, temp_storage_bytes,
    // 				   in_trans_itr, dev_max_values.getData(),
    // 				   m_batch, dev_offsets.getData(),
    // 				   dev_offsets.getData()+1, max_abs,0,c.getStream());

    if (m_batch > nthreads) {
      kernelMaximizeBatchTrans_LargeBatch<<<nblocks, nthreads, 0, s>>>(
          in_itr, size * m_batch, m_batch, dev_max_values.getData(), dev_max_values0.getData(),
          (T)0.0);

    } else {
      kernelMaximizeBatchTrans<<<nblocks, nthreads, nthreads * sizeof(float), s>>>(
          in_itr, size * m_batch, m_batch, dev_max_values.getData(), dev_max_values0.getData(),
          (T)0.0);
    }

  } else {
    // only trans==false
    // Fast Segmented reduction (much faster than loop from outside)
    RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
        d_temp_storage, temp_storage_bytes, in_itr, dev_max_values.getData(), m_batch,
        dev_offsets.getData(), dev_offsets.getData() + 1, max_abs, (T)0.0, c->getStream());
  }

  CUDA_TIMING_STOP(c, "Max Batch");

  CUDA_CALL(cudaPeekAtLastError());
  CUDA_CALL(cudaDeviceSynchronize());
  dev_max_values.copyTo(max_values);
  CUDA_CALL(cudaDeviceSynchronize());
  cudaFree(d_temp_storage);
  delete[] offsets;
  delete[] tmp;
}
template void debugMaxBatched<float>(float const *, int, int, bool, float *);
#ifdef RPU_USE_DOUBLE
template void debugMaxBatched<double>(double const *, int, int, bool, double *);
#endif
#ifdef RPU_USE_FP16
template void debugMaxBatched<half_t>(half_t const *, int, int, bool, half_t *);
#endif

} // namespace test_helper

/****************************************************************************************************************/
/* MAXIMIZER */
/******************************************************************************************************************/
#define LAUNCH_MAX_KERNEL(KNAME, SHARED_MEM, ARGS)                                                 \
  if (abs_if_) {                                                                                   \
    T min_value = 0.0;                                                                             \
    KNAME<InputIteratorT, T, true><<<nblocks, nthreads, SHARED_MEM, s>>> ARGS;                     \
  } else {                                                                                         \
    T min_value = std::numeric_limits<T>::lowest();                                                \
    KNAME<InputIteratorT, T, false><<<nblocks, nthreads, SHARED_MEM, s>>> ARGS;                    \
  }

template <typename T>
Maximizer<T>::Maximizer(CudaContextPtr c, int size, bool abs_if)
    : size_{size}, context_{c}, buffer_m_batch_{0}, abs_if_{abs_if} {
  // initialize for m_batch=1
  dev_max_values_ = RPU::make_unique<CudaArray<T>>(context_, 1);
  size_t temp_storage_bytes = 0;
  if (abs_if_) {
    RPU_CUB_NS_QUALIFIER DeviceReduce::Reduce(
        nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(), size_,
        max_abs_op_, (T)0, context_->getStream());
  } else {
    RPU_CUB_NS_QUALIFIER DeviceReduce::Max(
        nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(), size_,
        context_->getStream());
  }

  dev_v_temp_storage_ = RPU::make_unique<CudaArray<char>>(context_, temp_storage_bytes);
}

template <typename T> void Maximizer<T>::initializeBatchBuffer(int m_batch) {

  if ((m_batch > 1) && (buffer_m_batch_ < m_batch)) {
    buffer_m_batch_ = m_batch;

    dev_max_values_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_max_values0_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_max_values0_->setConst(abs_if_ ? (T)0.0 : std::numeric_limits<T>::lowest());

    int *offsets = new int[m_batch + 1];

    // not trans
    for (int i = 0; i <= m_batch; i++) {
      offsets[i] = i * size_;
    }

    dev_offsets_ = RPU::make_unique<CudaArray<int>>(context_, m_batch + 1, offsets);

    size_t temp_storage_bytes = 0;
    if (abs_if_) {
      RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
          nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(),
          m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, max_abs_op_, (T)0.0,
          context_->getStream());
    } else {
      RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Max(
          nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(),
          m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, context_->getStream());
    }
    dev_m_temp_storage_ = RPU::make_unique<CudaArray<char>>(context_, temp_storage_bytes);

    context_->synchronize();
    delete[] offsets;
  }
}

template <typename T> void Maximizer<T>::copyFirstMaxValueToHost(T *dest) {
  context_->enforceDeviceId();
  CUDA_CALL(cudaMemcpyAsync(
      dest, dev_max_values_->getDataConst(), sizeof(T), cudaMemcpyDeviceToHost,
      context_->getStream()));
  context_->synchronizeStream();
}

template <typename T> void Maximizer<T>::setZeroBelow(T thres) {
  RPU::math::elemsetbelowzero(
      context_, dev_max_values_->getData(), dev_max_values_->getSize(), (T)thres);
}

template <typename T> void Maximizer<T>::saturateAbove(T thres) {
  RPU::math::elemmin(context_, dev_max_values_->getData(), dev_max_values_->getSize(), (T)thres);
}

template <typename T>
template <typename InputIteratorT>
void Maximizer<T>::compute(InputIteratorT dev_input, int m_batch, bool trans) {

  // does not check for positive m_batch!
  if (EyeIterHelper<T, InputIteratorT>::isFastEye(dev_input, size_, trans)) {
    if (m_batch > 1 && buffer_m_batch_ < m_batch) {
      this->initializeBatchBuffer(m_batch);
    }
    dev_max_values_->setConst((T)1.0);
    return;
  }

  cudaStream_t s = context_->getStream();

  if (m_batch == 1) {
    size_t ssz = dev_v_temp_storage_->getSize();
    if (abs_if_) {
      RPU_CUB_NS_QUALIFIER DeviceReduce::Reduce(
          (void *)dev_v_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(), size_,
          max_abs_op_, (T)0, s);
    } else {
      RPU_CUB_NS_QUALIFIER DeviceReduce::Max(
          (void *)dev_v_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(), size_,
          s);
    }

  } else {

    if (buffer_m_batch_ < m_batch) {
      this->initializeBatchBuffer(m_batch);
    }

    if (trans) {

      const int nthreads = MIN(256, ((m_batch + 31) / 32) * 32);
      const int grid_x = (m_batch + nthreads - 1) / nthreads;
      const int min_items_per_thread = 16;
      const int max_grid_y = MAX(1, (size_ + min_items_per_thread - 1) / min_items_per_thread);
      const int target_blocks = context_->getSMCount() * 4;
      const int grid_y = MIN(max_grid_y, MAX(1, target_blocks / grid_x));
      if (grid_y > 1) {
        std::swap(dev_max_values_, dev_max_values0_);
      }
      dim3 nblocks(grid_x, grid_y);
      LAUNCH_MAX_KERNEL(
          kernelMaximizeBatchTrans2D, 0,
          (dev_input, size_, m_batch, buffer_m_batch_, dev_max_values_->getData(),
           dev_max_values0_->getData(), min_value));

    } else {

      // Fast Segmented reduction (much faster than loop from outside)
      size_t ssz = dev_m_temp_storage_->getSize();
      if (abs_if_) {
        RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
            (void *)dev_m_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(),
            m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, max_abs_op_, (T)0.0, s);
      } else {
        RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Max(
            (void *)dev_m_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(),
            m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, s);
      }
    }
  }
}

#define ARGS1 , int, bool

template class Maximizer<float>;
RPU_GEN_IITER_TEMPLATES(float, void, Maximizer<float>::compute, ARGS1);
template void Maximizer<float>::compute(NegateInputIterator<float> ARGS1);

#ifdef RPU_USE_DOUBLE
template class Maximizer<double>;
RPU_GEN_IITER_TEMPLATES(double, void, Maximizer<double>::compute, ARGS1);
template void Maximizer<double>::compute(NegateInputIterator<double> ARGS1);
#endif

#ifdef RPU_USE_FP16
template class Maximizer<half_t>;
RPU_GEN_IITER_TEMPLATES(half_t, void, Maximizer<half_t>::compute, ARGS1);
template void Maximizer<half_t>::compute(NegateInputIterator<half_t> ARGS1);
#endif

#undef RPU_MX_TEMPLATE
#undef LAUNCH_MAX_KERNEL
#undef ARGS1

} // namespace RPU
