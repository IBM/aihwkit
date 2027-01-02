/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "io_manager.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <type_traits>

#include "cuda_fp16_util.h"
#include "cuda_math_util.h"
#include "cuda_util.h"
#include "forward_backward_pass.h"
#include "io_iterator.h"

#define STOCH_DEFINITIONS(STOCHIF, SIZE)                                                           \
  int total_threads = blockDim.x * gridDim.x;                                                      \
  int total_states = MIN(total_threads, SIZE);                                                     \
  int tid = blockDim.x * blockIdx.x + threadIdx.x;                                                 \
  T bu = bound_upper;                                                                              \
  T bl = bound_lower;                                                                              \
  T stoch_value;                                                                                   \
  curandState local_state;                                                                         \
  if (STOCHIF && tid < total_states) {                                                             \
    local_state = random_states[tid];                                                              \
  }

#define STOCH_FINALIZE(STOCHIF)                                                                    \
  if (STOCHIF && tid < total_states) {                                                             \
    random_states[tid] = local_state;                                                              \
  }

#define DISCRETIZE_VALUE_STOCH                                                                     \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    if (sr) {                                                                                      \
      stoch_value = curand_uniform(&local_state);                                                  \
      value += stoch_value - (T)0.5;                                                               \
    }                                                                                              \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define ADD_NOISE                                                                                  \
  if (std > (T)0.0) {                                                                              \
    value += std * (T)curand_normal(&local_state);                                                 \
  }

#define APPLY_ASYMMETRY                                                                            \
  if (asymmetry != (T)0.0) {                                                                       \
    value = value < (T)0.0 ? value * ((T)1.0 - asymmetry) : value;                                 \
  }

#define DISCRETIZE_VALUE                                                                           \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define BOUND_CHECK                                                                                \
  {                                                                                                \
    value = (value > bu) ? bu : value;                                                             \
    value = (value < bl) ? bl : value;                                                             \
  }

#define STRIDE_LOOP(SIZE, OUTVALUE, BODY)                                                          \
  T value;                                                                                         \
  for (int i_stride = 0; i_stride < SIZE; i_stride += total_threads) {                             \
    int idx = i_stride + tid;                                                                      \
                                                                                                   \
    if (idx < SIZE) {                                                                              \
      value = input[idx];                                                                          \
      BODY;                                                                                        \
      output[idx] = OUTVALUE;                                                                      \
    }                                                                                              \
  }

// For a part of the vectors of a batch. Defines sidx (the vector in the buffer), i_vector (the
// same vector in the full batch, given by batch_index), and full_idx (the index into the input or
// output of the full batch). SIZE is the size of the part
#define STRIDE_LOOP_PART(SIZE, IN_IDX, OUT_IDX, OUTVALUE, BODY)                                    \
  T value;                                                                                         \
  for (int i_stride = 0; i_stride < SIZE; i_stride += total_threads) {                             \
    const int idx = i_stride + tid;                                                                \
                                                                                                   \
    if (idx < SIZE) {                                                                              \
      const int sidx = trans ? (idx % m_batch) : (idx / size);                                     \
      const int i_vector = (batch_index != nullptr) ? batch_index[sidx] : sidx;                    \
      const int full_idx =                                                                         \
          trans ? (idx / m_batch) * m_batch_full + i_vector : i_vector * size + idx % size;        \
      value = input[IN_IDX];                                                                       \
      BODY;                                                                                        \
      output[OUT_IDX] = OUTVALUE;                                                                  \
    }                                                                                              \
  }

// if LOCAL_NM_SCALE is zero no need to scale up, since value is zero
#define APPLY_INPUT_NOISE_MANAGMENT(LOCAL_NM_SCALE)                                                \
  {                                                                                                \
    value = LOCAL_NM_SCALE > (T)0.0 ? value / LOCAL_NM_SCALE : value;                              \
  }

#define APPLY_OUTPUT_NOISE_MANAGMENT(LOCAL_NM_SCALE)                                               \
  {                                                                                                \
    value = (LOCAL_NM_SCALE > (T)0.0) ? value * LOCAL_NM_SCALE : (T)0.0;                           \
  }

namespace RPU {

/*********************************************************************************/
/*Input Management: shortcut for no SR (no noise needed)*/
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagement_noSR(
    T *output,
    InputIteratorT input,
    const int size,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const T asymmetry) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_threads = blockDim.x * gridDim.x;

  T bu = bound_upper;
  T bl = bound_lower;
  T res = resolution;

  T local_nm_scale = (T)0.0;

  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  STRIDE_LOOP(
      size, value,

      if (noise_management) { APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale); }

      DISCRETIZE_VALUE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );
}

/*********************************************************************************/
/*Input Management Single Batch */
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagement(
    T *output,
    InputIteratorT input,
    const int size_in,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states) {
  int size = size_in;
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, size);

  T local_nm_scale = (T)0.0;
  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  STRIDE_LOOP(
      size, value,

      if (noise_management) { APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale); }

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/*Input Management Batch*/
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagementBatch(
    T *output,
    InputIteratorT input,
    const int size_in,
    const int m_batch_in,
    const bool trans_in, // true if m_batch first dimensions
    const T *nm_scale_values,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states) {
  int size = size_in;

  bool trans = trans_in;
  int m_batch = m_batch_in;
  int total_size = size * m_batch;

  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);

  STRIDE_LOOP(
      total_size, value,

      if (noise_management) {
        int bidx = (trans) ? (idx % m_batch) : (idx / size);
        T local_nm_scale = nm_scale_values[bidx];

        APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale);
      }

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/*Input Management with bound check. Single Batch */
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputBoundManagement(
    T *output,
    InputIteratorT input,
    const int size_in,
    T *nm_scale_value,
    T *scale_value_out,
    const T bm_scale,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states,
    int *bound_exceeded) {
  int size = size_in;
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T bms = bm_scale;
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, size);

  T local_scale = 1.0;
  if (noise_management) {
    local_scale = *nm_scale_value;
  }

  local_scale *= bms;

  STRIDE_LOOP(
      size, value,

      APPLY_INPUT_NOISE_MANAGMENT(local_scale);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);

  if (tid == total_threads - 1) {
    *scale_value_out = local_scale;
    *bound_exceeded = 0;
  }
}

/*********************************************************************************/
/* Helper for setting up the new bound management round: increases the scales of all vectors that
   exceeded the bound. If only these vectors are repeated, they are given by host_batch_index
   (n_batch values), which is copied to batch_index. Otherwise all vectors are tested. */
template <typename T>
__global__ void kernelUpdateScaleValuesAndInitialize(
    T *scale_values,
    int *exceeded_values,
    int *any_exceeded,
    int *batch_index,
    const int *host_batch_index, // pinned host memory, or nullptr
    const int n_batch_in,
    const T *nm_scale_values,
    const T reduction_due_to_bm_in) {

  // always called when round_number>1

  const int n_batch = n_batch_in;
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_threads = blockDim.x * gridDim.x;
  const T bm_scale = reduction_due_to_bm_in; // in respect to the first round

  for (int idx = tid; idx < n_batch; idx += total_threads) {

    int i_vector = idx;
    if (host_batch_index != nullptr) {
      i_vector = host_batch_index[idx];
      batch_index[idx] = i_vector;
    }

    if (exceeded_values[i_vector] > 0) {
      const T nmsc = (nm_scale_values != nullptr) ? nm_scale_values[i_vector] : (T)1.0;
      scale_values[i_vector] = nmsc > (T)0.0 ? nmsc * bm_scale : bm_scale;
      exceeded_values[i_vector] = 0;
    }
  }
  if (tid == 0) {
    *any_exceeded = 0; // initialize
  }
}

/*********************************************************************************/
/* Input management with bound management*/
template <typename T, typename InputIteratorT>
__global__ void kernelInputBoundManagementBatch(
    T *output,
    InputIteratorT input,
    const int size_in,
    const int m_batch_in,      // vectors to do (size of the output)
    const int m_batch_full_in, // vectors of the input
    const int *batch_index,    // vectors to do, or nullptr for all
    const bool trans_in,       // true if m_batch first dimensions
    const T *scale_values,     // already updated. Of all vectors
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states) {

  const int size = size_in;
  const int m_batch = m_batch_in;
  const int m_batch_full = m_batch_full_in;
  const bool trans = trans_in;
  const int total_size = size * m_batch;
  T std = inp_noise_std;
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);

  STRIDE_LOOP_PART(
      total_size, full_idx, idx, value,

      T svalue = scale_values[i_vector];

      APPLY_INPUT_NOISE_MANAGMENT(svalue);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;);

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/* Input management (with or without bound management) for the first round if the scale of each
   vector is its absolute maximum. Computes the maxima in the same kernel. The size is the first
   dimension of the input (not transposed). */
template <typename T, typename InputIteratorT, bool bound_management>
__global__ void kernelInputManagementAbsMax(
    T *output,
    InputIteratorT input,
    const int size_in,
    const int m_batch_in,
    const int n_lanes,    // threads for each vector: 32, 64, .., blockDim.x
    T *nm_scale_values,   // will be set
    T *scale_values,      // will be set [only bound management]
    int *exceeded_values, // will be set to zero [only bound management]
    int *any_exceeded,    // will be set to zero [only bound management]
    const T nm_thres,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states) {

  // -- each vector is done by n_lanes threads of one block.
  // -- RANDOMSTATES need to have 1 for each thread
  extern __shared__ float warp_max_values[]; // one value for each warp

  const int size = size_in;
  const int m_batch = m_batch_in;

  const T std = inp_noise_std;
  const T res = resolution;
  const bool sr = sto_round && (res > (T)0.0);
  const bool stoch_if = sr || std > (T)0.0;
  const T bu = bound_upper;
  const T bl = bound_lower;

  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int n_groups = blockDim.x / n_lanes;
  const int group = threadIdx.x / n_lanes;
  const int lane = threadIdx.x - group * n_lanes;

  T stoch_value;
  curandState local_state;
  if (stoch_if) {
    local_state = random_states[tid];
  }

  if (bound_management && tid == 0) {
    *any_exceeded = 0;
  }

  const int batch_stride = n_groups * gridDim.x;
  for (int batch_start = n_groups * blockIdx.x; batch_start < m_batch;
       batch_start += batch_stride) {

    const int i_batch = batch_start + group;
    const bool active = i_batch < m_batch;
    const int offset = i_batch * size;

    const float lane_max = active ? laneAbsMax<T>(input, offset, size, n_lanes) : 0.0f;
    T local_scale = (T)groupMax(lane_max, n_lanes, warp_max_values);

    if (!active) {
      continue;
    }

    if (nm_thres > (T)0.0 && local_scale > nm_thres) {
      local_scale = nm_thres;
    }

    if (lane == 0) {
      nm_scale_values[i_batch] = local_scale;
      if (bound_management) {
        scale_values[i_batch] = local_scale;
        exceeded_values[i_batch] = 0;
      }
    }

    for (int i = lane; i < size; i += n_lanes) {
      const int idx = offset + i;
      T value = input[idx];

      APPLY_INPUT_NOISE_MANAGMENT(local_scale);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

      output[idx] = value;
    }
  }

  if (stoch_if) {
    random_states[tid] = local_state;
  }
}

/* Transposed version of kernelInputManagementAbsMax (m_batch is the contiguous inner dimension).
   Each thread processes one or more columns (strided over m_batch) so both reads and writes are
   coalesced, eliminating separate Maximize + Memset + Memcpy + InputBoundManagement calls on
   Conv2D forward/backward passes. */
template <typename T, typename InputIteratorT, bool bound_management>
__global__ void kernelInputManagementAbsMaxTrans(
    T *output,
    InputIteratorT input,
    const int size_in,
    const int m_batch_in,
    T *nm_scale_values,   // will be set
    T *scale_values,      // will be set [only bound management]
    int *exceeded_values, // will be set to zero [only bound management]
    int *any_exceeded,    // will be set to zero [only bound management]
    const T nm_thres,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    curandState *random_states) {

  const int size = size_in;
  const int m_batch = m_batch_in;
  const int total_size = size * m_batch;

  const T std = inp_noise_std;
  const T res = resolution;
  const bool sr = sto_round && (res > (T)0.0);
  const bool stoch_if = sr || std > (T)0.0;
  const T bu = bound_upper;
  const T bl = bound_lower;

  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;

  T stoch_value;
  curandState local_state;
  if (stoch_if && tid < m_batch) {
    local_state = random_states[tid];
  }

  if (bound_management && tid == 0) {
    *any_exceeded = 0;
  }

  for (int midx = tid; midx < m_batch; midx += total_threads) {
    T local_scale = (T)0.0;
    for (int idx = midx; idx < total_size; idx += m_batch) {
      T v = input[idx];
      v = (v >= (T)0.0) ? v : -v;
      if (v > local_scale) {
        local_scale = v;
      }
    }

    if (nm_thres > (T)0.0 && local_scale > nm_thres) {
      local_scale = nm_thres;
    }

    nm_scale_values[midx] = local_scale;
    if (bound_management) {
      scale_values[midx] = local_scale;
      exceeded_values[midx] = 0;
    }

    for (int idx = midx; idx < total_size; idx += m_batch) {
      T value = input[idx];

      APPLY_INPUT_NOISE_MANAGMENT(local_scale);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

      output[idx] = value;
    }
  }

  if (stoch_if && tid < m_batch) {
    random_states[tid] = local_state;
  }
}

/*********************************************************************************/
/*Output management: single batch */
template <typename T, typename OutputIteratorT, bool noise_management>
__global__ void kernelOutputManagement(
    OutputIteratorT output,
    const T *input,
    const int size,
    const T std,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T res,
    const bool sto_round,
    const T out_scale,
    const T asymmetry,
    curandState *random_states) {
  bool sr = sto_round;
  bool stoch_if = sr || std > (T)0.0;
  STOCH_DEFINITIONS(stoch_if, size);

  T local_nm_scale = (T)0.0;
  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  RPU_CUDA_1D_KERNEL_LOOP(idx, size) {
    T value = input[idx];

    APPLY_ASYMMETRY;

    ADD_NOISE;

    DISCRETIZE_VALUE_STOCH;

    BOUND_CHECK;

    if (noise_management) {
      APPLY_OUTPUT_NOISE_MANAGMENT(local_nm_scale);
    }

    output[idx] = value * out_scale;
  }

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/* output without bound management*/
template <typename T, typename OutputIteratorT, bool noise_management>
__global__ void kernelOutputManagementBatch(
    OutputIteratorT output,
    const T *input,
    const int size,
    const int m_batch,
    const bool trans, // true if m_batch first dimensions
    const T *nm_scale_values,
    const T std, // out_noise
    const T bound_lower,
    const T bound_upper,
    const T res,
    const T sto_round,
    const T out_scale,
    const T asymmetry,
    curandState *random_states) {
  const int total_size = size * m_batch;
  const bool sr = sto_round;
  const bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);

  T local_nm_scale = (T)0.0;

  RPU_CUDA_1D_KERNEL_LOOP(idx, total_size) {

    T value = input[idx];

    if (noise_management) {
      int bidx = trans ? (idx % m_batch) : (idx / size);
      local_nm_scale = nm_scale_values[bidx];
    }

    APPLY_ASYMMETRY;

    ADD_NOISE;

    DISCRETIZE_VALUE_STOCH;

    BOUND_CHECK;

    if (noise_management) {
      APPLY_OUTPUT_NOISE_MANAGMENT(local_nm_scale);
    }

    output[idx] = value * out_scale;
  }
  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/* output with bound management*/
template <typename T, typename OutputIteratorT>
__global__ void kernelOutputBoundManagement(
    OutputIteratorT output,
    const T *input,
    const int in_size,
    const T out_noise,
    const T *dev_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T out_scale,
    const bool bm_test_negative_bound,
    const T asymmetry,
    curandState *random_states,
    int *bound_exceeded,
    int *host_exceeded) { // pinned host memory
  const int size = in_size;
  T std = out_noise;
  T res = resolution;
  T local_scale = *dev_scale_value; // set by input
  int exceeded = 0;
  const bool sr = sto_round;
  const T osc = out_scale;
  bool stoch_if = sr || std > (T)0.0;
  const bool test_neg = bm_test_negative_bound;

  STOCH_DEFINITIONS(stoch_if, size);

  STRIDE_LOOP(
      size, value * osc,

      APPLY_ASYMMETRY;

      ADD_NOISE;

      DISCRETIZE_VALUE_STOCH;

      if (value > bu) {
        value = bu;
        exceeded++;
      }

      if (value < bl) {
        value = bl;
        exceeded += test_neg ? 1 : 0;
      }

      APPLY_OUTPUT_NOISE_MANAGMENT(local_scale);

  );
  STOCH_FINALIZE(stoch_if);

  if (exceeded > 0 && atomicAdd(bound_exceeded, exceeded) == 0) {
    *host_exceeded = 1; // only once
  }
}

/*********************************************************************************/
/*Output Bound Management: Batch */

template <typename T, typename OutputIteratorT>
__global__ void kernelOutputBoundManagementBatch(
    OutputIteratorT output,
    const T *input,
    const int size_in,
    const int m_batch_in,      // vectors to do (size of the input)
    const int m_batch_full_in, // vectors of the output
    const int *batch_index,    // vectors to do, or nullptr for all
    const bool trans_in,       // true if m_batch first dimensions
    const T *scale_values,
    int *exceeded_values_out, // ASSUMES TO BE INIT TO ZERO (InputBoundM)
    int *any_exceeded_out,    // should be zero
    const T out_noise,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T out_scale,
    const bool bm_test_negative_bound,
    const T asymmetry,
    curandState *random_states,
    int *host_exceeded,          // pinned host memory
    int *host_exceeded_values) { // pinned host memory, one value for each vector

  const int m_batch = m_batch_in;
  const int m_batch_full = m_batch_full_in;
  const int size = size_in;
  const bool trans = trans_in;
  const T std = out_noise;
  const int total_size = size * m_batch;
  const T res = resolution;
  const T osc = out_scale;
  const bool sr = sto_round;
  const bool stoch_if = sr || std > (T)0.0;
  const bool test_neg = bm_test_negative_bound;

  STOCH_DEFINITIONS(stoch_if, total_size);

  int exceeded = 0;

  STRIDE_LOOP_PART(
      total_size, idx, full_idx, value * osc,

      T local_scale = scale_values[i_vector];

      APPLY_ASYMMETRY;

      ADD_NOISE;

      DISCRETIZE_VALUE_STOCH;

      bool is_exceeded = false;

      if (value > bu) {
        value = bu;
        is_exceeded = true;
      } if (value < bl) {
        value = bl;
        is_exceeded = is_exceeded || test_neg;
      }

      if (is_exceeded) {
        exceeded++;
        if (atomicExch(&exceeded_values_out[i_vector], 1) == 0) {
          host_exceeded_values[i_vector] = 1; // only once for each vector
        }
      }

      APPLY_OUTPUT_NOISE_MANAGMENT(local_scale););

  STOCH_FINALIZE(stoch_if);

  if (exceeded > 0 && atomicAdd(any_exceeded_out, 1) == 0) {
    *host_exceeded = 1; // only once
  }
}

/********************************************************************/
/* INPUTOUTPUTMANAGER */
/********************************************************************/
#define RPU_IO_USE_SINGLE_BATCH_VERSION 1
#define RPU_IO_THREADS_PER_BLOCK 512

#define LAUNCH_NM_KERNEL(KNAME, TEMP, BLOCKS, ARGS)                                                \
  if (io_->noise_management != NoiseManagementType::None) {                                        \
    KNAME<T, TEMP, true><<<BLOCKS, nthreads_, 0, s>>> ARGS;                                        \
  } else {                                                                                         \
    KNAME<T, TEMP, false><<<BLOCKS, nthreads_, 0, s>>> ARGS;                                       \
  }

template <typename T>
InputOutputManager<T>::InputOutputManager(CudaContextPtr c, int in_size, int out_size)
    : context_(c), in_size_(in_size), out_size_(out_size) {

  dev_any_exceeded_ = RPU::make_unique<CudaArray<int>>(context_, 1);
  output_maximizer_ = RPU::make_unique<Maximizer<T>>(context_, out_size_, false); // MAX
  noise_manager_ = RPU::make_unique<NoiseManager<T>>(context_, in_size_);

  // block & threads
  nthreads_ = RPU_IO_THREADS_PER_BLOCK;
  nblocks_batch_max_ = context_->getSMCount() * (context_->maxThreadsPerBlock() / nthreads_);

  bound_management_factor_ = 2.0;
  buffer_m_batch_ = 0;

  this->initializeBatchBuffer(1);
}

template <typename T> InputOutputManager<T>::~InputOutputManager() { cudaFreeHost(h_exceeded_); }

template <typename T> void InputOutputManager<T>::initializeBatchBuffer(int m_batch) {

  if (buffer_m_batch_ < m_batch) {
    buffer_m_batch_ = m_batch;

    dev_scale_values_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_bound_exceeded_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
    dev_batch_index_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
    context_->synchronizeDevice();

    // any exceeded, exceeded for each vector, and the vectors to repeat
    if (h_exceeded_ != nullptr) {
      CUDA_CALL(cudaFreeHost(h_exceeded_));
      h_exceeded_ = nullptr;
    }
    const size_t n_host = 1 + 2 * (size_t)m_batch;
    CUDA_CALL(cudaMallocHost((void **)&h_exceeded_, n_host * sizeof(int)));
    std::fill(h_exceeded_, h_exceeded_ + n_host, 0);
  }
}

/* Inits the IO management for processing. Computed max values,
   adjusts m_batch and intializes buffers and returns the output
   buffer. It should be used as:

   iom->initWithInput(d_input,...);

   T * out_buffer = iom->getOutBuffer();
   T * in_buffer = iom->getInBuffer();

   bool success = false;
   while (!success) {
     iom->applyToInput(d_input);

     // with bound management, only the vectors that exceeded the bound are
     // repeated. The buffers then only have these iom->getMBatch() vectors.
     my_compute_routine(out_buffer, in_buffer, iom->getMBatch());

     success = iom->applyToOutput(d_output,...);
   }

*/
template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::initWithInput(
    InputIteratorT dev_input,
    const IOMetaParameter<T> &io,
    const int in_size,
    const int m_batch,
    const bool input_trans,
    const T add_out_scale,
    const bool is_test) {

  // save for apply
  io_ = &io;
  temp_trans_ = input_trans;
  temp_m_batch_ = m_batch;
  temp_m_batch_part_ = m_batch;
  temp_out_scale_ = add_out_scale * io.out_scale;
  temp_is_test_ = is_test;
  temp_in_size_ = in_size;
  DEBUG_OUT("Init with in size " << in_size << " and batch " << m_batch);
  // in_size can be changed momentarily but only when noise management etc. is turned off.
  if (in_size != in_size_ && (io.noise_management != NoiseManagementType::None ||
                              io.bound_management != BoundManagementType::None)) {
    RPU_FATAL("Changing in_size not supported in the current configuration!");
  }

  if (buffer_m_batch_ < m_batch) {
    // re-initialize batch buffer
    this->initializeBatchBuffer(m_batch);
  }
  temp_input_applied_ =
      context_->template getSharedBuffer<T>(RPU_BUFFER_IN, (size_t)m_batch * (size_t)temp_in_size_);
  temp_output_applied_ =
      context_->template getSharedBuffer<T>(RPU_BUFFER_OUT, (size_t)m_batch * (size_t)out_size_);

  // noise management
  temp_absmax_scale_values_ = nullptr;
  const bool is_absmax = io.noise_management == NoiseManagementType::AbsMax;
  if (is_absmax && io.isPerfect()) {
    // scales are not used
  } else if (
      is_absmax && std::is_same<T, float>::value &&
      (!input_trans || m_batch == 1 || m_batch >= 256) &&
      !EyeIterHelper<T, InputIteratorT>::isFastEye(dev_input, in_size, input_trans)) {
    // will be computed together with the input in applyToInput
    temp_absmax_scale_values_ = this->noise_manager_->initializeAbsMax(m_batch);
  } else {
    this->noise_manager_->compute(
        dev_input, io.noise_management, io, m_batch, input_trans, is_test);
  }

  if (io.bound_management != BoundManagementType::None) {
    // add some logic for the bound management later
    bound_management_round_ = 0;
    reduction_due_to_bound_management_ = (T)1.0 / bound_management_factor_;
  }
}

template <typename T> void InputOutputManager<T>::releaseBuffer() {
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_IN);
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_OUT);
  temp_m_batch_part_ = temp_m_batch_;
  temp_input_applied_ = nullptr;
  temp_output_applied_ = nullptr;
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInputWithAbsMax(InputIteratorT dev_input) {

  const int m_batch = temp_m_batch_;
  const bool bm = io_->bound_management != BoundManagementType::None;

  if (temp_trans_ && m_batch > 1) {
    const int nthreads_trans = 256;
    const int max_blocks = context_->getSMCount() * (context_->maxThreadsPerBlock() / nthreads_trans);
    const int nblocks = MIN((m_batch + nthreads_trans - 1) / nthreads_trans, max_blocks);
    curandState *random_states = (io_->inp_sto_round || io_->inp_noise > (T)0.0)
                                     ? context_->getRandomStates(MIN(nblocks * nthreads_trans, m_batch))
                                     : nullptr;
#define ARGS_TRANS                                                                                 \
  (temp_input_applied_, dev_input, temp_in_size_, m_batch, temp_absmax_scale_values_,              \
   bm ? dev_scale_values_->getData() : nullptr, bm ? dev_bound_exceeded_->getData() : nullptr,     \
   bm ? dev_any_exceeded_->getData() : nullptr, io_->nm_thres, -io_->inp_bound, io_->inp_bound,    \
   io_->inp_res, io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry, random_states)

    if (bm) {
      kernelInputManagementAbsMaxTrans<T, InputIteratorT, true>
          <<<nblocks, nthreads_trans, 0, context_->getStream()>>> ARGS_TRANS;
    } else {
      kernelInputManagementAbsMaxTrans<T, InputIteratorT, false>
          <<<nblocks, nthreads_trans, 0, context_->getStream()>>> ARGS_TRANS;
    }
#undef ARGS_TRANS
    temp_absmax_scale_values_ = nullptr; // computed
    return;
  }

  const int n_lanes = getAbsMaxLanes(temp_in_size_, nthreads_);
  const int n_groups = nthreads_ / n_lanes;
  const int nblocks = MIN((m_batch + n_groups - 1) / n_groups, nblocks_batch_max_);
  const int shared_mem = (nthreads_ / 32) * sizeof(float);
  curandState *random_states = (io_->inp_sto_round || io_->inp_noise > (T)0.0)
                                   ? context_->getRandomStates(nblocks * nthreads_)
                                   : nullptr;

#define ARGS                                                                                       \
  (temp_input_applied_, dev_input, temp_in_size_, m_batch, n_lanes, temp_absmax_scale_values_,     \
   bm ? dev_scale_values_->getData() : nullptr, bm ? dev_bound_exceeded_->getData() : nullptr,     \
   bm ? dev_any_exceeded_->getData() : nullptr, io_->nm_thres, -io_->inp_bound, io_->inp_bound,    \
   io_->inp_res, io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry, random_states)

  if (bm) {
    kernelInputManagementAbsMax<T, InputIteratorT, true>
        <<<nblocks, nthreads_, shared_mem, context_->getStream()>>> ARGS;
  } else {
    kernelInputManagementAbsMax<T, InputIteratorT, false>
        <<<nblocks, nthreads_, shared_mem, context_->getStream()>>> ARGS;
  }
#undef ARGS

  temp_absmax_scale_values_ = nullptr; // computed
}

/* Gets the vectors that exceeded the bound in the last round from the host memory. All kernels that
   write to it have finished, see applyToOutput. */
template <typename T> void InputOutputManager<T>::selectExceededVectors() {

  const int m_batch = temp_m_batch_;
  int *exceeded = h_exceeded_ + 1;
  int *batch_index = exceeded + m_batch;

  int n = 0;
  if (bound_management_round_ > 1) {
    for (int i = 0; i < m_batch; i++) {
      if (exceeded[i] != 0) {
        batch_index[n++] = i;
      }
    }
  }
  std::fill(h_exceeded_, h_exceeded_ + 1 + m_batch, 0);

  // the two outputs are added for all vectors outside
  const bool all = io_->mv_type == AnalogMVType::PosNegSeparateDigitalSum;
  temp_m_batch_part_ = (n == 0 || all) ? m_batch : n;
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInputWithBoundManagement(InputIteratorT dev_input) {

  cudaStream_t s = context_->getStream();
  int m_batch = temp_m_batch_;

  if (temp_in_size_ != in_size_) {
    RPU_FATAL("flexible in_size not suported");
  }
  int in_size = in_size_;

  // this will be called within a loop until all are not exceeded
  reduction_due_to_bound_management_ *= bound_management_factor_;
  bound_management_round_++;
  selectExceededVectors();

  if (temp_absmax_scale_values_ != nullptr) {
    applyToInputWithAbsMax(dev_input);
    return;
  }

  if (bound_management_round_ == 2 &&
      io_->bound_management == BoundManagementType::IterativeWorstCase) {

    if (io_->noise_management != NoiseManagementType::AbsMaxNPSum) {
      // recompute.
      this->noise_manager_->compute(
          dev_input, NoiseManagementType::AbsMaxNPSum, *io_, m_batch, temp_trans_, temp_is_test_);
    }
    reduction_due_to_bound_management_ = 1.0;
  }

  if (bound_management_round_ > 20) {
    std::cout << "Bound management already at " << reduction_due_to_bound_management_ << "\n";
  }

  T *nm_scale_values = noise_manager_->getScaleValues();

  if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
    int nblocks_im = getInBlocks();
    LAUNCH_NM_KERNEL(
        kernelInputBoundManagement, InputIteratorT, nblocks_im,
        (temp_input_applied_, dev_input, in_size, nm_scale_values, dev_scale_values_->getData(),
         reduction_due_to_bound_management_, -io_->inp_bound, io_->inp_bound, io_->inp_res,
         io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
         context_->getRandomStates(MIN(nblocks_im * nthreads_, in_size)),
         dev_any_exceeded_->getData()));

  } else {
    // only the vectors that exceeded the bound are repeated
    bool nm = io_->noise_management != NoiseManagementType::None;
    const int m_batch_part = temp_m_batch_part_;
    const bool is_part = m_batch_part < m_batch;

    if (bound_management_round_ == 1) {
      dev_bound_exceeded_->setConst(0);
      dev_any_exceeded_->setConst(0);
      if (nm) {
        RPU::math::copy(context_, m_batch, nm_scale_values, 1, dev_scale_values_->getData(), 1);
      } else {
        dev_scale_values_->setConst((T)1.0);
      }
    } else {
      // first update the scale values according to the exceeded
      // information from outputBoundManagement
      int nblocks = min(context_->getNBlocks(m_batch_part, nthreads_), nblocks_batch_max_);

      kernelUpdateScaleValuesAndInitialize<T><<<nblocks, nthreads_, 0, s>>>(
          dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
          dev_any_exceeded_->getData(), dev_batch_index_->getData(),
          is_part ? h_exceeded_ + 1 + m_batch : nullptr, m_batch_part, nm_scale_values,
          reduction_due_to_bound_management_);
    }

    // run
    int nblocks_im_batch = getInBlocksBatch(m_batch_part);
    kernelInputBoundManagementBatch<<<nblocks_im_batch, nthreads_, 0, s>>>(
        temp_input_applied_, dev_input, in_size, m_batch_part, m_batch,
        is_part ? dev_batch_index_->getDataConst() : nullptr, temp_trans_,
        dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound, io_->inp_res,
        io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
        context_->getRandomStates(MIN(nblocks_im_batch * nthreads_, m_batch_part * in_size)));
  }
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInput(InputIteratorT dev_input) {
  if (io_->isPerfect()) {
    // short-cut (still need to copy though to apply the iterator)
    int m_batch = temp_m_batch_;
    RPU::math::copyWithIterator(context_, getInBuffer(), dev_input, m_batch * temp_in_size_);
    return;
  }
  if (io_->bound_management != BoundManagementType::None) {
    applyToInputWithBoundManagement(dev_input);
  } else if (temp_absmax_scale_values_ != nullptr) {
    applyToInputWithAbsMax(dev_input);
  } else {
    cudaStream_t s = context_->getStream();
    int m_batch = temp_m_batch_;
    T *nm_scale_values = noise_manager_->getScaleValues();
    int in_size = temp_in_size_; // here the in size is flexible

    // no bound management
    if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
      int nblocks_im = getInBlocks();

      if (io_->inp_sto_round || io_->inp_noise > (T)0.0) {
        LAUNCH_NM_KERNEL(
            kernelInputManagement, InputIteratorT, nblocks_im,
            (temp_input_applied_, dev_input, in_size, nm_scale_values, -io_->inp_bound,
             io_->inp_bound, io_->inp_res, io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
             context_->getRandomStates(MIN(nblocks_im * nthreads_, in_size))));
      } else {
        LAUNCH_NM_KERNEL(
            kernelInputManagement_noSR, InputIteratorT, nblocks_im,
            (temp_input_applied_, dev_input, in_size, nm_scale_values, -io_->inp_bound,
             io_->inp_bound, io_->inp_res, io_->inp_asymmetry));
      }
    } else {
      int nblocks_im_batch = getInBlocksBatch(m_batch);
      LAUNCH_NM_KERNEL(
          kernelInputManagementBatch, InputIteratorT, nblocks_im_batch,
          (temp_input_applied_, dev_input, in_size, m_batch, temp_trans_, nm_scale_values,
           -io_->inp_bound, io_->inp_bound, io_->inp_res, io_->inp_sto_round, io_->inp_noise,
           io_->inp_asymmetry,
           context_->getRandomStates(MIN(nblocks_im_batch * nthreads_, in_size * m_batch))));
    }
  }
}

template <typename T>
template <typename OutputIteratorT>
bool InputOutputManager<T>::applyToOutputWithBoundManagement(
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise) {

  cudaStream_t s = context_->getStream();
  const int m_batch = temp_m_batch_;
  const int m_batch_part = temp_m_batch_part_;

  // actual bound management
  if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
    int nblocks_om = getOutBlocks();
    kernelOutputBoundManagement<<<nblocks_om, nthreads_, 0, s>>>(
        dev_output, temp_output_applied_, out_size_, with_out_noise ? io_->out_noise : (T)0.0,
        dev_scale_values_->getData(), -io_->out_bound, io_->out_bound, io_->out_res,
        io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
        context_->getRandomStates(MIN(nblocks_om * nthreads_, out_size_)),
        dev_any_exceeded_->getData(), h_exceeded_);
  } else {
    const int nblocks_om_batch = getOutBlocksBatch(m_batch_part);
    kernelOutputBoundManagementBatch<<<nblocks_om_batch, nthreads_, 0, s>>>(
        dev_output, temp_output_applied_, out_size_, m_batch_part, m_batch,
        (m_batch_part < m_batch) ? dev_batch_index_->getDataConst() : nullptr, out_trans,
        dev_scale_values_->getData(),
        dev_bound_exceeded_->getData(), // out
        dev_any_exceeded_->getData(),   // out
        with_out_noise ? io_->out_noise : (T)0.0, -io_->out_bound, io_->out_bound, io_->out_res,
        io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
        context_->getRandomStates(MIN(nblocks_om_batch * nthreads_, out_size_ * m_batch_part)),
        h_exceeded_, h_exceeded_ + 1);
  }

  // the kernel directly writes to the host, so that only the waiting is needed
  context_->synchronizeStream();
  return (
      ((*static_cast<volatile int *>(h_exceeded_)) == 0) ||
      (reduction_due_to_bound_management_ > (T)io_->max_bm_factor) ||
      (io_->inp_res > (T)0.0 &&
       reduction_due_to_bound_management_ > io_->max_bm_res / io_->inp_res));
}

template <typename T>
template <typename OutputIteratorT>
bool InputOutputManager<T>::applyToOutput(
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise) {

  if (io_->isPerfect()) {
    // short-cut (still need to copy though to apply the iterator)
    int m_batch = temp_m_batch_;
    const T *tmp = getOutBuffer();
    RPU::math::copyWithIterator(context_, dev_output, tmp, m_batch * out_size_);
    return true;
  }

  // do the bound/ noise management (and ADC/DAC + out noise)
  if (io_->bound_management != BoundManagementType::None) {

    // bound management
    return applyToOutputWithBoundManagement(dev_output, out_trans, with_out_noise);

  } else {

    cudaStream_t s = context_->getStream();
    int m_batch = temp_m_batch_;
    int nblocks_om_batch =
        MIN(nblocks_batch_max_, this->context_->getNBlocks(out_size_ * m_batch, nthreads_));

    T *nm_scale_values = noise_manager_->getScaleValues();

    // no bound management
    if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
      int nblocks_om = MIN(context_->getNBlocks(out_size_, nthreads_), nblocks_batch_max_);
      LAUNCH_NM_KERNEL(
          kernelOutputManagement, OutputIteratorT, nblocks_om,
          (dev_output, temp_output_applied_, out_size_, with_out_noise ? io_->out_noise : (T)0.0,
           nm_scale_values, -io_->out_bound, io_->out_bound, io_->out_res, io_->out_sto_round,
           temp_out_scale_, io_->out_asymmetry,
           context_->getRandomStates(MIN(nblocks_om * nthreads_, out_size_))));

    } else {
      // batched
      LAUNCH_NM_KERNEL(
          kernelOutputManagementBatch, OutputIteratorT, nblocks_om_batch,
          (dev_output, temp_output_applied_, out_size_, m_batch, out_trans, nm_scale_values,
           with_out_noise ? io_->out_noise : (T)0.0, -io_->out_bound, io_->out_bound, io_->out_res,
           io_->out_sto_round, temp_out_scale_, io_->out_asymmetry,
           context_->getRandomStates(MIN(nblocks_om_batch * nthreads_, out_size_ * m_batch))));
    }

    return true; // no bound managment
  }
}

template <typename T>
void InputOutputManager<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  context_->synchronize();
  RPU::state_t state;

  noise_manager_->dumpExtra(state, "noise_manager");
  // output_maximizer_->dumpExtra(state, "output_maximizer");

  // will not handle buffers in to store data between applyToInput and applyToOutput
  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void InputOutputManager<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  context_->synchronize();

  auto state = RPU::selectWithPrefix(extra, prefix);

  noise_manager_->loadExtra(state, "noise_manager", strict);
  // output_maximizer_->loadExtra(state, "output_maximizer", strict);
}

// init necessary templates..
#define OARG(NUM_T) , const bool, const bool
#define IARG(NUM_T)                                                                                \
  , const IOMetaParameter<NUM_T> &, const int, const int, const bool, const NUM_T, const bool

template class InputOutputManager<float>;
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::initWithInput, IARG(float));
RPU_GEN_OITER_TEMPLATES(float, bool, InputOutputManager<float>::applyToOutput, OARG(float));

#ifdef RPU_USE_DOUBLE
template class InputOutputManager<double>;
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::initWithInput, IARG(double));
RPU_GEN_OITER_TEMPLATES(double, bool, InputOutputManager<double>::applyToOutput, OARG(double));
#endif
#ifdef RPU_USE_FP16
template class InputOutputManager<half_t>;
RPU_GEN_IITER_TEMPLATES(half_t, void, InputOutputManager<half_t>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(half_t, void, InputOutputManager<half_t>::initWithInput, IARG(half_t));
RPU_GEN_OITER_TEMPLATES(half_t, bool, InputOutputManager<half_t>::applyToOutput, OARG(half_t));
#endif

#undef OARG
#undef IARG

#undef RPU_IO_USE_SINGLE_BATCH_VERSION
#undef RPU_IO_THREADS_PER_BLOCK

#undef APPLY_OUTPUT_NOISE_MANAGMENT
#undef APPLY_INPUT_NOISE_MANAGMENT
#undef NOISE_MANAGEMENT_ZERO_VALUE

#undef STOCH_DEFINITIONS
#undef DISCRETIZE_VALUE
#undef DISCRETIZE_VALUE_STOCH
#undef STOCH_FINALIZE
#undef STRIDE_LOOP
#undef BOUND_CHECK
#undef ADD_NOISE

#undef LAUNCH_NM_KERNEL
} // namespace RPU
