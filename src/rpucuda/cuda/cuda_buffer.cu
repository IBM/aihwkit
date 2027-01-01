/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_buffer.h"
#include "cuda_util.h"
#if defined(RPU_TORCH_CUDA_BUFFERS)
#include <ATen/ATen.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace RPU {

#if defined(RPU_TORCH_CUDA_BUFFERS)

/* Memory of torch's caching allocator. This is used directly, since creating a tensor takes longer
   (a buffer is requested several times for each forward, backward or update). */
struct TorchBuffer {
  c10::DataPtr data;
  size_t n_bytes;
};

template <typename T> void CudaBuffer<T>::print(size_t size) const {
  if (!buffer_) {
    return;
  }
  const size_t numel = buffer_->n_bytes / sizeof(T);
  const size_t n = numel > size ? size : numel;
  std::vector<T> values(n);
  CUDA_CALL(cudaMemcpy(values.data(), buffer_->data.get(), n * sizeof(T), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    std::cout << "[" << i << "]:" << (float)values[i] << ", ";
  }
  if (n < numel) {
    std::cout << "...";
  }
  std::cout << std::endl;
}

template <typename T> T *CudaBuffer<T>::get(CudaContextPtr c, size_t size) {
  mutex_.lock(); // need to be explicitely released to avoid multi-threading issues

  const size_t n_bytes = size * sizeof(T);
  if (!buffer_ || buffer_->n_bytes < n_bytes || c->getGPUId() != buffer_->data.device().index()) {
    // Build the buffers.
    if (buffer_ && torch_stream_ != c->getStream()) {
      c->synchronize(); // the old buffer might still be used (see release)
    }
    buffer_ = nullptr; // before the allocation, so that the memory can be used again

    static const bool is_initialized = []() { // torch initializes CUDA with the first tensor
      at::empty({1}, at::TensorOptions().device(at::kCUDA));
      return true;
    }();
    (void)is_initialized;

    const c10::cuda::CUDAGuard guard(c->getGPUId());
    buffer_ = std::make_shared<TorchBuffer>(
        TorchBuffer{c10::cuda::CUDACachingAllocator::get()->allocate(n_bytes), n_bytes});
    torch_stream_ = c10::cuda::getCurrentCUDAStream(c->getGPUId()).stream();
    if (torch_stream_ != c->getStream()) {
      // earlier work of torch on its own stream might still use the memory
      CUDA_CALL(cudaStreamSynchronize(torch_stream_));
    }
  }
  tmp_context_ = c;
  return static_cast<T *>(buffer_->data.get());
}

// copy constructor
template <typename T> CudaBuffer<T>::CudaBuffer(const CudaBuffer<T> &other) {
  if (other.buffer_) {
    buffer_ = other.buffer_;
    torch_stream_ = other.torch_stream_;
  }
}

template <typename T> void CudaBuffer<T>::release() {
  // explicitly delete to save memory (memory is cached in torch)
  if (tmp_context_ != nullptr) {
    // Torch gives the memory only to later work on the stream it was allocated for. Thus, no need
    // to wait for the work that still uses the buffer if it is on the same stream.
    if (tmp_context_->getStream() != torch_stream_) {
      tmp_context_->synchronize();
    }
    buffer_ = nullptr;
    tmp_context_ = nullptr;
  }
  mutex_.unlock();
}

// copy assignment
template <typename T> CudaBuffer<T> &CudaBuffer<T>::operator=(const CudaBuffer &other) {
  CudaBuffer tmp(other);
  swap(*this, tmp);
  if (tmp.tmp_context_ != nullptr) {
    tmp_context_->synchronize();
  }
  return *this;
}

#else

template <typename T> void CudaBuffer<T>::print(size_t size) const {
  if (buffer_ != nullptr) {
    buffer_->printValues(size);
  }
}

template <typename T> T *CudaBuffer<T>::get(CudaContextPtr c, size_t size) {
  mutex_.lock(); // need to be explicitely released to avoid multi-threading issues
  if (buffer_ == nullptr || buffer_->getSize() < size || &*(buffer_->getContext()) != &*c) {
    if (buffer_ != nullptr) {
      buffer_->synchronize();
    }
    buffer_ = RPU::make_unique<CudaArray<T>>(c, size);
    c->synchronize();
  }
  return buffer_->getData();
}

// copy constructor
template <typename T> CudaBuffer<T>::CudaBuffer(const CudaBuffer<T> &other) {
  if (other.buffer_ != nullptr) {
    buffer_ = RPU::make_unique<CudaArray<T>>(*other.buffer_);
    buffer_->synchronize();
  }
}

template <typename T> void CudaBuffer<T>::release() { mutex_.unlock(); }

// copy assignment
template <typename T> CudaBuffer<T> &CudaBuffer<T>::operator=(const CudaBuffer &other) {
  CudaBuffer tmp(other);
  swap(*this, tmp);
  if (tmp.buffer_ != nullptr) {
    tmp.buffer_->synchronize();
  }
  return *this;
}

#endif

// move constructor
template <typename T> CudaBuffer<T>::CudaBuffer(CudaBuffer<T> &&other) {
  {
    const std::lock_guard<std::recursive_mutex> lock(other.mutex_);
  }
  *this = std::move(other);
}

// move assignment
template <typename T> CudaBuffer<T> &CudaBuffer<T>::operator=(CudaBuffer<T> &&other) {

  const std::lock_guard<std::recursive_mutex> lock(other.mutex_);
  buffer_ = std::move(other.buffer_);
#if defined(RPU_TORCH_CUDA_BUFFERS)
  torch_stream_ = other.torch_stream_;
#endif
  return *this;
}

template class CudaBuffer<float>;
#ifdef RPU_USE_DOUBLE
template class CudaBuffer<double>;
#endif
#ifdef RPU_USE_FP16
template class CudaBuffer<half_t>;
#endif

} // namespace RPU
