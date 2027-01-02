/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_math_util.h"
#include <iterator>

namespace RPU {

// Precomputed unsigned 32-bit strength-reduced division (Granlund-Montgomery, Hacker's Delight
// Ch. 10). Exact for all 0 <= n < 2^32 and 1 <= divisor < 2^31 without device branches.
struct FastDiv {
  uint32_t d = 1u;
  uint32_t m = 0u;
  uint32_t sh1 = 0u;
  uint32_t sh2 = 0u;

  __host__ __device__ __forceinline__ FastDiv() = default;
  __host__ __device__ __forceinline__ explicit FastDiv(int divisor) {
    d = (divisor > 0) ? (uint32_t)divisor : 1u;
    uint32_t l = 0u;
    while (l < 32u && (1ULL << l) < (uint64_t)d) {
      l++;
    }
    m = (uint32_t)((((1ULL << l) - (uint64_t)d) << 32) / (uint64_t)d) + 1u;
    sh1 = (l < 1u) ? l : 1u;
    sh2 = (l > 1u) ? (l - 1u) : 0u;
  }

  __host__ __device__ __forceinline__ int div(int n) const {
    const uint32_t un = (uint32_t)n;
    const uint32_t t =
#ifdef __CUDA_ARCH__
        __umulhi(m, un);
#else
        (uint32_t)(((uint64_t)m * (uint64_t)un) >> 32);
#endif
    return (int)((t + ((un - t) >> sh1)) >> sh2);
  }

  __host__ __device__ __forceinline__ void divmod(int n, int &q, int &r) const {
    q = div(n);
    r = n - q * (int)d;
  }
};

struct BatchSkipper {
  explicit BatchSkipper(int skip) : skip_(skip) {};

  __device__ __forceinline__ int operator()(const int &a) const { return int(a * skip_); }
  int skip_ = 1;
};

template <typename T> struct Power2 {
  __device__ __forceinline__ T operator()(const T &a) const { return T(a * a); }
};

template <typename T> class LogInputIterator {

public:
  typedef LogInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ LogInputIterator(const T *data) { data_ = data; }
  __host__ __device__ __forceinline__ T operator[](int idx) const {
    T x = data_[idx];
    return (x > (T)0.0) ? (T)__logf((T)x) : (T)0.0;
  }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(data_ + n);
    return retval;
  }
  const T *data_;
};

template <typename T> class NegateInputIterator {

public:
  typedef NegateInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ NegateInputIterator(const T *data) { data_ = data; }
  __host__ __device__ __forceinline__ T operator[](int idx) const { return -data_[idx]; }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(data_ + n);
    return retval;
  }
  const T *data_;
};

template <typename T> class IndicatorInputIterator {
public:
  typedef IndicatorInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__
  IndicatorInputIterator(const T *data, const T indicator, const T scale) {
    data_ = data;
    indicator_ = indicator;
    scale_ = scale;
  }
  __host__ __device__ __forceinline__ T operator[](int idx) const {
    return static_cast<T>(data_[idx] == indicator_) * scale_;
  }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(data_ + n, indicator_, scale_);
    return retval;
  }
  const T *data_;
  T indicator_;
  T scale_;
};

template <typename T, typename DataT> class DiagInputIterator {
public:
  typedef DiagInputIterator<T, DataT> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__
  DiagInputIterator(const DataT *data, int dim, int offset, int diag_offset = 0) {
    data_ = data;
    dim_ = dim;
    dim2_ = dim * dim;
    offset_ = offset;
    diag_offset_ = diag_offset;
  }

  __host__ __device__ __forceinline__ T operator[](int idx) const {
    int i = (idx + offset_) % dim2_;
    int j = (diag_offset_ != 0) ? (((idx + offset_ + diag_offset_ * dim_) % dim2_) / dim_) % dim_
                                : (i / dim_) % dim_;

    return (i % dim_ == i / dim_) ? static_cast<T>(data_[j]) : static_cast<T>(0);
  }
  __host__ __device__ __forceinline__ self_type operator+(int shift_n) const {
    self_type retval(data_, dim_, shift_n + offset_, diag_offset_);
    return retval;
  }

  const DataT *data_;
  int dim_, dim2_;
  int offset_;
  int diag_offset_;
};

template <typename T> class EyeInputIterator {
public:
  typedef EyeInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ EyeInputIterator(const int n, const int offset) {
    n_ = n;
    n2_ = n * n;
    offset_ = offset;
  }
  __host__ __device__ __forceinline__ T operator[](int idx) const {
    int i = (idx + offset_) % n2_;
    return static_cast<T>(i % n_ == i / n_);
  }

  __host__ __device__ __forceinline__ self_type operator+(int shift_n) const {
    self_type retval(n_, shift_n + offset_);
    return retval;
  }
  int n_, n2_;
  int offset_;
};

template <typename T, typename IterT> struct EyeIterHelper {
  static inline bool isFastEye(const IterT &, int, bool) { return false; }
  static inline int getStartOffset(const IterT &) { return 0; }
};

template <typename T> struct EyeIterHelper<T, EyeInputIterator<T>> {
  static inline bool isFastEye(const EyeInputIterator<T> &iter, int sz, bool trans) {
    return !trans && iter.n_ == sz && iter.n_ > 0 && (iter.offset_ % iter.n_) == 0;
  }
  static inline int getStartOffset(const EyeInputIterator<T> &iter) {
    return ((iter.offset_ / iter.n_) % iter.n_ + iter.n_) % iter.n_;
  }
};

// Iterators
template <typename T> class IndexReaderInputIterator {

public:
  typedef IndexReaderInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ IndexReaderInputIterator(
      const T *data, const int *indices, int input_matrix_size, int M, int offset = 0)
      : data_(data), indices_(indices), M_(M), input_matrix_size_(input_matrix_size),
        offset_(offset), M_div_(M) {}
  __host__ __device__ __forceinline__ T operator[](int idx_in) const {
    int idx = idx_in + offset_;
    int q, r;
    M_div_.divmod(idx, q, r);
    int j = indices_[r];
    return (j <= 1) ? (T)j : data_[(j - 2) + q * input_matrix_size_];
  }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(*this);
    retval.offset_ += n;
    return retval;
  }

  const T *data_;
  const int *indices_;
  int M_, input_matrix_size_, offset_;
  FastDiv M_div_;
};

template <typename T> class IndexReaderTransInputIterator {

public:
  typedef IndexReaderTransInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ IndexReaderTransInputIterator(
      const T *data,
      const int *indices,
      int input_matrix_size,
      int m,
      int M,
      int L,
      int offset = 0)
      : data_(data), indices_(indices), M_(M), L_(L), m_(m), input_matrix_size_(input_matrix_size),
        offset_(offset), L_div_(L), m_div_(m), M_div_(M), m_divides_L_(m > 0 && (L % m) == 0) {}

  __host__ __device__ __forceinline__ T operator[](int idx_in) const {
    // here we additionally permute 132
    int idx = idx_in + offset_;
    int idx_div_L, idx_mod_L;
    L_div_.divmod(idx, idx_div_L, idx_mod_L);
    int q_m, r_m;
    m_div_.divmod(idx_mod_L, q_m, r_m);
    if (!m_divides_L_) {
      int dummy_q;
      m_div_.divmod(idx, dummy_q, r_m);
    }
    int rem = r_m + idx_div_L * m_;
    int i_div_M, i_mod_M;
    if (rem < M_) {
      i_div_M = q_m;
      i_mod_M = rem;
    } else {
      M_div_.divmod(q_m * M_ + rem, i_div_M, i_mod_M);
    }
    int j = indices_[i_mod_M];
    return (j <= 1) ? (T)j : data_[(j - 2) + i_div_M * input_matrix_size_];
  }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(*this);
    retval.offset_ += n;
    return retval;
  }

  const T *data_;
  const int *indices_; // need to be T as well...
  int M_, L_, m_, input_matrix_size_, offset_;
  FastDiv L_div_, m_div_, M_div_;
  bool m_divides_L_;
};

template <typename T> class PermuterTransInputIterator {

public:
  typedef PermuterTransInputIterator<T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__
  PermuterTransInputIterator(const T *data, int m, int M, int L, int offset = 0)
      : data_(data), M_(M), L_(L), m_(m), offset_(offset), L_div_(L), m_div_(m),
        m_divides_L_(m > 0 && (L % m) == 0) {}

  __host__ __device__ __forceinline__ T operator[](int idx_in) const {
    int idx = idx_in + offset_;
    int idx_div_L, idx_mod_L;
    L_div_.divmod(idx, idx_div_L, idx_mod_L);
    int q_m, r_m;
    m_div_.divmod(idx_mod_L, q_m, r_m);
    if (!m_divides_L_) {
      int dummy_q;
      m_div_.divmod(idx, dummy_q, r_m);
    }
    int i = q_m * M_ + r_m + idx_div_L * m_;
    return data_[i];
  }

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(*this);
    retval.offset_ += n;
    return retval;
  }

  const T *data_;
  int M_, L_, m_, offset_;
  FastDiv L_div_, m_div_;
  bool m_divides_L_;
};

template <typename T> class PermuterTransOutputIterator {

private:
  // Proxy object
  struct Reference {
    T *ptr_;

    __host__ __device__ __forceinline__ Reference(T *ptr) : ptr_(ptr) {}

    __device__ __forceinline__ T operator=(T val) {
      *ptr_ = val;
      return val;
    }
  };

public:
  __host__ __device__ __forceinline__ PermuterTransOutputIterator(T *data, int m, int M, int L)
      : data_(data), M_(M), L_(L), m_(m), L_div_(L), m_div_(m),
        m_divides_L_(m > 0 && (L % m) == 0) {}

  __host__ __device__ __forceinline__ Reference operator[](int idx) const {
    int idx_div_L, idx_mod_L;
    L_div_.divmod(idx, idx_div_L, idx_mod_L);
    int q_m, r_m;
    m_div_.divmod(idx_mod_L, q_m, r_m);
    if (!m_divides_L_) {
      int dummy_q;
      m_div_.divmod(idx, dummy_q, r_m);
    }
    int i = q_m * M_ + r_m + idx_div_L * m_;
    return Reference(data_ + i);
  }

  T *data_;
  int M_, L_, m_;
  FastDiv L_div_, m_div_;
  bool m_divides_L_;
};

template <typename T> class IndexReaderOutputIterator {

private:
  // Proxy object
  struct Reference {
    T *ptr_;

    __host__ __device__ __forceinline__ Reference(T *ptr) : ptr_(ptr) {}

    __device__ __forceinline__ T operator=(T val) {
      if (ptr_ != nullptr)
        atomicAdd(ptr_, val);
      return val;
    }
  };

public:
  __host__ __device__ __forceinline__
  IndexReaderOutputIterator(T *data, const int *indices, int output_matrix_size, int M)
      : data_(data), indices_(indices), M_(M), output_matrix_size_(output_matrix_size), M_div_(M) {}

  __host__ __device__ __forceinline__ Reference operator[](int idx_in) const {

    int q, r;
    M_div_.divmod(idx_in, q, r);
    int j = indices_[r];
    if (j <= 1)
      return Reference(nullptr);
    else
      return Reference(data_ + ((j - 2) + q * output_matrix_size_));
  }

  T *data_;
  const int *indices_;
  int M_, output_matrix_size_;
  FastDiv M_div_;
};

template <typename T> class IndexReaderTransOutputIterator {

private:
  // Proxy object
  struct Reference {
    T *ptr_;

    __host__ __device__ __forceinline__ Reference(T *ptr) : ptr_(ptr) {}

    __device__ __forceinline__ T operator=(T val) {
      if (ptr_ != nullptr)
        atomicAdd(ptr_, val);
      return val;
    }
  };

public:
  __host__ __device__ __forceinline__ IndexReaderTransOutputIterator(
      T *data, const int *indices, int output_matrix_size, int m, int M, int L)
      : data_(data), indices_(indices), M_(M), L_(L), m_(m),
        output_matrix_size_(output_matrix_size), L_div_(L), m_div_(m), M_div_(M),
        m_divides_L_(m > 0 && (L % m) == 0) {}

  __host__ __device__ __forceinline__ Reference operator[](int idx_in) const {

    // here we additionally permute 132
    int idx = idx_in;
    int idx_div_L, idx_mod_L;
    L_div_.divmod(idx, idx_div_L, idx_mod_L);
    int q_m, r_m;
    m_div_.divmod(idx_mod_L, q_m, r_m);
    if (!m_divides_L_) {
      int dummy_q;
      m_div_.divmod(idx, dummy_q, r_m);
    }
    int rem = r_m + idx_div_L * m_;
    int i_div_M, i_mod_M;
    if (rem < M_) {
      i_div_M = q_m;
      i_mod_M = rem;
    } else {
      M_div_.divmod(q_m * M_ + rem, i_div_M, i_mod_M);
    }
    int j = indices_[i_mod_M];
    if (j <= 1)
      return Reference(nullptr);
    else
      return Reference(data_ + ((j - 2) + i_div_M * output_matrix_size_));
  }

  T *data_;
  const int *indices_;
  int M_, L_, m_, output_matrix_size_;
  FastDiv L_div_, m_div_, M_div_;
  bool m_divides_L_;
};

// *****  batch slice iterator
template <bool trans> // trans true
__host__ __device__ __forceinline__ int setM(int xd_size, int m_batch, int dim3);

template <> // trans true
__host__ __device__ __forceinline__ int setM<true>(int xd_size, int m_batch, int dim3) {
  return m_batch * dim3;
}
template <> // trans false
__host__ __device__ __forceinline__ int setM<false>(int xd_size, int m_batch, int dim3) {
  return m_batch * xd_size;
}

template <bool trans> // trans true
__host__ __device__ __forceinline__ void getNewIdx(
    int &new_idx,
    int &i_dim3,
    int idx,
    const int *batch_indices,
    int xd_size,
    int m_batch_slice,
    int m_batch,
    int M);

template <> // trans true
__host__ __device__ __forceinline__ void getNewIdx<true>(
    int &new_idx,
    int &i_dim3,
    int idx,
    const int *batch_indices,
    int xd_size,
    int m_batch_slice,
    int m_batch,
    int M) {
  // order of IDX is m_batch_slice x dim3 x xd_size
  // order of DATA is m_batch x xd_size x dim3

  i_dim3 = (idx % M) / m_batch_slice;
  int i_batch_slice = idx % m_batch_slice;
  int i_xd = idx / M;
  int batch_idx =
      batch_indices[i_batch_slice + m_batch * i_dim3]; // note: batch_indices are m_batch*dim3 and
                                                       // need to be given with the correct offset.
  new_idx = batch_idx + m_batch * i_xd;
};

template <> // trans false
__host__ __device__ __forceinline__ void getNewIdx<false>(
    int &new_idx,
    int &i_dim3,
    int idx,
    const int *batch_indices,
    int xd_size,
    int m_batch_slice,
    int m_batch,
    int M) {
  // order if IDX is xd_index x m_batch_slice x dim3
  // order of data is xd_index x m_batch * dim3

  i_dim3 = idx / M;
  int i_batch_slice = (idx % M) / xd_size;
  int i_xd = idx % xd_size;
  int batch_idx = batch_indices[i_batch_slice + m_batch * i_dim3];
  new_idx = batch_idx * xd_size + i_xd;
};

template <bool trans, typename T> class IndexReaderSliceInputIterator {

public:
  typedef IndexReaderSliceInputIterator<trans, T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ IndexReaderSliceInputIterator(
      const T *data,
      const int *indices,
      const int input_matrix_size,
      const int xd_size,
      const int m_batch,
      const int dim3,
      const int m_batch_slice,
      const int *batch_indices) {

    batch_indices_ = batch_indices; // for each dim3 differently. length: m_batch_slice*dim3
    data_ = data;
    M_ = setM<trans>(xd_size, m_batch_slice, dim3);
    input_matrix_size_ = input_matrix_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
    indices_ = indices;
    offset_ = 0;
  };

  __host__ __device__ __forceinline__ IndexReaderSliceInputIterator(
      const T *data,
      const int *indices,
      const int input_matrix_size,
      const int xd_size,
      const int m_batch,
      const int M,
      const int m_batch_slice,
      const int *batch_indices,
      const int offset) {
    batch_indices_ = batch_indices;
    data_ = data;
    M_ = M;
    input_matrix_size_ = input_matrix_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
    indices_ = indices;
    offset_ = offset;
  }

  __host__ __device__ __forceinline__ T operator[](int idx_in) const {
    int idx = idx_in + offset_;
    int new_idx, i_dim3;
    getNewIdx<trans>(new_idx, i_dim3, idx, batch_indices_, xd_size_, m_batch_slice_, m_batch_, M_);

    int j = indices_[new_idx];
    return (j <= 1) ? (T)j : data_[(j - 2) + i_dim3 * input_matrix_size_];
  };

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(
        data_, indices_, input_matrix_size_, xd_size_, m_batch_, M_, m_batch_slice_, batch_indices_,
        offset_ + n);
    return retval;
  };

  const T *data_;
  const int *indices_;
  const int *batch_indices_;
  int offset_, M_, input_matrix_size_, m_batch_, m_batch_slice_, xd_size_;
};

template <bool trans, typename T> class IndexReaderSliceOutputIterator {

private:
  // Proxy object
  struct Reference {
    T *ptr_;

    __host__ __device__ __forceinline__ Reference(T *ptr) : ptr_(ptr) {}

    __device__ __forceinline__ T operator=(T val) {
      if (ptr_ != nullptr)
        atomicAdd(ptr_, val);
      return val;
    }
  };

public:
  __host__ __device__ __forceinline__ IndexReaderSliceOutputIterator(
      T *data,
      const int *indices,
      const int output_matrix_size,
      const int xd_size,
      const int m_batch,
      const int dim3,
      const int m_batch_slice,
      const int *batch_indices) {
    batch_indices_ = batch_indices; // for each dim3 differently. should be new_m
    data_ = data;
    M_ = setM<trans>(xd_size, m_batch_slice, dim3);
    output_matrix_size_ = output_matrix_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
    indices_ = indices;
  };

  __host__ __device__ __forceinline__ Reference operator[](int idx) const {

    int new_idx, i_dim3;
    getNewIdx<trans>(new_idx, i_dim3, idx, batch_indices_, xd_size_, m_batch_slice_, m_batch_, M_);

    int j = indices_[new_idx];

    if (j <= 1)
      return Reference(nullptr);
    else
      return Reference(data_ + ((j - 2) + i_dim3 * output_matrix_size_));
  };

  T *data_;
  const int *indices_;
  const int *batch_indices_;
  int M_, output_matrix_size_, m_batch_, m_batch_slice_, xd_size_;
};

template <bool trans, typename T> class SliceInputIterator {

public:
  typedef SliceInputIterator<trans, T> self_type;
  typedef int difference_type;
  typedef T value_type;
  typedef T *pointer;
  typedef T reference;
  typedef std::input_iterator_tag iterator_category;

  __host__ __device__ __forceinline__ SliceInputIterator(
      const T *data,
      const int xd_size,
      const int m_batch,
      const int dim3,
      const int m_batch_slice,
      const int *batch_indices) {

    batch_indices_ = batch_indices; // for each dim3 differently. length: m_batch_slice*dim3
    data_ = data;
    M_ = setM<trans>(xd_size, m_batch_slice, dim3);
    input_matrix_size_ = m_batch * xd_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
    offset_ = 0;
  };

  __host__ __device__ __forceinline__ SliceInputIterator(
      const T *data,
      const int input_matrix_size,
      const int xd_size,
      const int m_batch,
      const int M,
      const int m_batch_slice,
      const int *batch_indices,
      const int offset) {
    batch_indices_ = batch_indices;
    data_ = data;
    M_ = M;
    input_matrix_size_ = input_matrix_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
    offset_ = offset;
  }

  __host__ __device__ __forceinline__ T operator[](int idx_in) const {
    int idx = idx_in + offset_;
    int j, i_dim3;
    getNewIdx<trans>(j, i_dim3, idx, batch_indices_, xd_size_, m_batch_slice_, m_batch_, M_);

    return data_[j + i_dim3 * input_matrix_size_];
  };

  __host__ __device__ __forceinline__ self_type operator+(int n) const {
    self_type retval(
        data_, input_matrix_size_, xd_size_, m_batch_, M_, m_batch_slice_, batch_indices_,
        offset_ + n);
    return retval;
  };

  const T *data_;
  const int *batch_indices_;
  int offset_, M_, input_matrix_size_, m_batch_, m_batch_slice_, xd_size_;
};

template <bool trans, typename T> class SliceOutputIterator {

private:
  // Proxy object
  struct Reference {
    T *ptr_;

    __host__ __device__ __forceinline__ Reference(T *ptr) : ptr_(ptr) {}

    __device__ __forceinline__ T operator=(T val) {
      *ptr_ = val;
      return val;
    }
  };

public:
  __host__ __device__ __forceinline__ SliceOutputIterator(
      T *data,
      const int xd_size,
      const int m_batch,
      const int dim3,
      const int m_batch_slice,
      const int *batch_indices) {
    batch_indices_ = batch_indices; // for each dim3 differently. should be new_m
    data_ = data;
    M_ = setM<trans>(xd_size, m_batch_slice, dim3);
    output_matrix_size_ = m_batch * xd_size;
    xd_size_ = xd_size;
    m_batch_ = m_batch;
    m_batch_slice_ = m_batch_slice;
  };

  __host__ __device__ __forceinline__ Reference operator[](int idx) const {

    int j, i_dim3;
    getNewIdx<trans>(j, i_dim3, idx, batch_indices_, xd_size_, m_batch_slice_, m_batch_, M_);

    return Reference(data_ + (j + i_dim3 * output_matrix_size_));
  };

  T *data_;
  const int *batch_indices_;
  int M_, output_matrix_size_, m_batch_, m_batch_slice_, xd_size_;
};

} // namespace RPU
