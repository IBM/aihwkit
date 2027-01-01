/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once
#include <cuda_runtime.h>
#include <memory>
#include <mutex>

#if defined RPU_TORCH_CUDA_BUFFERS
#define RPU_CUB_NS_QUALIFIER ::cub::
#endif

namespace RPU {

#if defined RPU_TORCH_CUDA_BUFFERS
struct TorchBuffer; // holds the at::Tensor, defined in cuda_buffer.cu
#endif

class CudaContext;
typedef CudaContext *CudaContextPtr;
template <typename T> class CudaArray;

template <typename T> class CudaBuffer {
public:
  CudaBuffer() {};
  CudaBuffer(const CudaBuffer<T> &);
  CudaBuffer &operator=(const CudaBuffer<T> &);
  CudaBuffer(CudaBuffer<T> &&);
  CudaBuffer<T> &operator=(CudaBuffer<T> &&);
  ~CudaBuffer() = default;

  friend void swap(CudaBuffer<T> &a, CudaBuffer<T> &b) noexcept {
    using std::swap;
    const std::lock_guard<std::recursive_mutex> locka(a.mutex_);
    const std::lock_guard<std::recursive_mutex> lockb(b.mutex_);
    swap(a.buffer_, b.buffer_);
#if defined RPU_TORCH_CUDA_BUFFERS
    swap(a.tmp_context_, b.tmp_context_);
    swap(a.torch_stream_, b.torch_stream_);
#endif
  }

  T *get(CudaContextPtr context, size_t size);
  void release();

  void print(size_t size) const;

private:
#if defined RPU_TORCH_CUDA_BUFFERS
  std::shared_ptr<TorchBuffer> buffer_ = nullptr;
  CudaContextPtr tmp_context_ = nullptr;
  cudaStream_t torch_stream_ = nullptr; // stream that torch uses for the memory of the buffer
#else
  std::unique_ptr<CudaArray<T>> buffer_ = nullptr;
#endif
  std::recursive_mutex mutex_;
};
} // namespace RPU
