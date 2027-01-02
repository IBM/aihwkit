/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

// The explicit instantiations of BitLineMaker<T>::makeCounts at the end of this
// file generate many kernels. To compile them in parallel, they are distributed
// over several compilation units: bit_line_maker_part<N>.cu defines RPU_BLM_PART
// as N and includes this file. Everything else is only compiled in part 0.
#ifndef RPU_BLM_PART
#define RPU_BLM_PART 0
#endif

#include "bit_line_maker.h"

#include <bitset>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>

#include "chopped_weight_output.h"
#include "cuda_fp16_util.h"
#include "cuda_math_util.h"
#include "cuda_util.h"
#include "io_iterator.h"

namespace RPU {

#define LASTK32MASK 0xFFFFFFFF >> ((nK32 << 5) - Kplus1)

#define RPU_BLM_DEFINE_NK32                                                                        \
  const int nK32 = (Kplus1 + 31) >> 5;                                                             \
  const int nK32m1 = nK32 - 1;

#define COMMA ,

#define RPU_BLM_SWITCH_TRANS_TEMPLATE(X_TRANS, D_TRANS, OUT_TRANS, KERNEL, ARGS, ADDTEMP)          \
  if (OUT_TRANS) {                                                                                 \
    if (X_TRANS & D_TRANS) {                                                                       \
      KERNEL<T, true, true, true ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                      \
    } else if (!X_TRANS & !D_TRANS) {                                                              \
      KERNEL<T, false, false, true ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                    \
    } else if (!X_TRANS & D_TRANS) {                                                               \
      KERNEL<T, false, true, true ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                     \
    } else {                                                                                       \
      KERNEL<T, true, false, true ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                     \
    }                                                                                              \
  } else {                                                                                         \
    if (X_TRANS & D_TRANS) {                                                                       \
      KERNEL<T, true, true, false ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                     \
    } else if (!X_TRANS & !D_TRANS) {                                                              \
      KERNEL<T, false, false, false ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                   \
    } else if (!X_TRANS & D_TRANS) {                                                               \
      KERNEL<T, false, true, false ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                    \
    } else {                                                                                       \
      KERNEL<T, true, false, false ADDTEMP><<<nblocks, nthreads_, 0, s>>> ARGS;                    \
    }                                                                                              \
  }

#define RPU_BLM_SWITCH_TRANS_TEMPLATE_UM(X_TRANS, D_TRANS, OUT_TRANS, UM, UBLM, KERNEL, ARGS)      \
  if (UM && UBLM) {                                                                                \
    RPU_BLM_SWITCH_TRANS_TEMPLATE(                                                                 \
        X_TRANS, D_TRANS, OUT_TRANS, KERNEL, ARGS, COMMA true COMMA true);                         \
  } else if (UM && !UBLM) {                                                                        \
    RPU_BLM_SWITCH_TRANS_TEMPLATE(                                                                 \
        X_TRANS, D_TRANS, OUT_TRANS, KERNEL, ARGS, COMMA true COMMA false);                        \
  } else if (!UM && !UBLM) {                                                                       \
    RPU_BLM_SWITCH_TRANS_TEMPLATE(                                                                 \
        X_TRANS, D_TRANS, OUT_TRANS, KERNEL, ARGS, COMMA false COMMA false);                       \
  } else {                                                                                         \
    RPU_BLM_SWITCH_TRANS_TEMPLATE(                                                                 \
        X_TRANS, D_TRANS, OUT_TRANS, KERNEL, ARGS, COMMA false COMMA true);                        \
  }

#define RPU_BLM_DEBUG_DEFINE_K_NO_STOROUND                                                         \
  int Kplus1 = K + 1;                                                                              \
  int nK32 = (Kplus1 + 31) / 32;

#define RPU_BLM_DEBUG_DEFINE_K                                                                     \
  RPU_BLM_DEBUG_DEFINE_K_NO_STOROUND;                                                              \
  bool sto_round = false;

#define RPU_BLM_DEBUG_DEFINE_K_BATCH                                                               \
  RPU_BLM_DEBUG_DEFINE_K;                                                                          \
  int m_batch = 1;

#define RPU_BLM_DEBUG_INIT(NSTATES)                                                                \
                                                                                                   \
  auto c_container = CudaContext(-1, false);                                                       \
  CudaContextPtr c = &c_container;                                                                 \
  CudaArray<uint32_t> dev_counts(c, size *nK32);                                                   \
  CudaArray<uint32_t> dev_d_noz(c, 1);                                                             \
  CudaArray<T> dev_indata(c, size, indata);                                                        \
  dev_d_noz.setConst(0);                                                                           \
  CudaArray<curandState> dev_states(c, NSTATES);                                                   \
  curandSetup(dev_states, size, fake_seed);                                                        \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  cudaEvent_t start, stop;                                                                         \
  CUDA_CALL(cudaEventCreate(&start));                                                              \
  CUDA_CALL(cudaEventCreate(&stop));                                                               \
  CUDA_CALL(cudaEventRecord(start, c->getStream()));

#define RPU_BLM_DEBUG_FINISH                                                                       \
  CUDA_CALL(cudaEventRecord(stop, c->getStream()));                                                \
  cudaEventSynchronize(stop);                                                                      \
  CUDA_CALL(cudaPeekAtLastError());                                                                \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  float milliseconds = 0;                                                                          \
  cudaEventElapsedTime(&milliseconds, start, stop);                                                \
                                                                                                   \
  *timing = milliseconds;                                                                          \
  dev_counts.copyTo(counts);                                                                       \
  dev_d_noz.copyTo(&d_noz);                                                                        \
  CUDA_CALL(cudaDeviceSynchronize());

#define RPU_BLM_DEBUG_BATCH_INIT(NSTATES, COUNTSTYPE)                                              \
  auto c_container = CudaContext(-1, false);                                                       \
  CudaContextPtr c = &c_container;                                                                 \
  CudaArray<uint32_t> dev_d_noz(c, 1);                                                             \
  dev_d_noz.setConst(0);                                                                           \
  CudaArray<COUNTSTYPE> dev_counts(c, size *m_batch *nK32);                                        \
  CudaArray<COUNTSTYPE> dev_counts2(c, size *m_batch *nK32);                                       \
  dev_counts.setConst(0);                                                                          \
  dev_counts2.setConst(0);                                                                         \
  T *tmp = new T[size * m_batch];                                                                  \
  for (int i = 0; i < m_batch; i++) {                                                              \
    for (int j = 0; j < size; j++) {                                                               \
      tmp[i * size + j] = indata[j];                                                               \
    }                                                                                              \
  }                                                                                                \
  CudaArray<T> dev_indata(c, size *m_batch, tmp);                                                  \
  CudaArray<T> dev_indata2(c, size *m_batch, tmp);                                                 \
                                                                                                   \
  CudaArray<curandState> dev_states(c, NSTATES);                                                   \
  curandSetup(dev_states, size, fake_seed);                                                        \
                                                                                                   \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  cudaEvent_t start, stop;                                                                         \
  CUDA_CALL(cudaEventCreate(&start));                                                              \
  CUDA_CALL(cudaEventCreate(&stop));                                                               \
  CUDA_CALL(cudaEventRecord(start, c->getStream()));

#define RPU_BLM_DEBUG_BATCH_FINISH(COUNTT)                                                         \
  CUDA_CALL(cudaEventRecord(stop, c->getStream()));                                                \
  cudaEventSynchronize(stop);                                                                      \
  CUDA_CALL(cudaPeekAtLastError());                                                                \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  float milliseconds = 0;                                                                          \
  cudaEventElapsedTime(&milliseconds, start, stop);                                                \
                                                                                                   \
  *timing = milliseconds;                                                                          \
                                                                                                   \
  COUNTT *tmp32 = new COUNTT[size * m_batch * nK32];                                               \
  dev_counts.copyTo(tmp32);                                                                        \
  dev_d_noz.copyTo(&d_noz);                                                                        \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  int batch_idx = m_batch - 1;                                                                     \
  for (int j = 0; j < size * nK32; j++) {                                                          \
    counts[j] = tmp32[(batch_idx) * size * nK32 + j];                                              \
  }                                                                                                \
                                                                                                   \
  CUDA_CALL(cudaDeviceSynchronize());                                                              \
                                                                                                   \
  delete[] tmp;                                                                                    \
  delete[] tmp32;

template <bool trans, bool out_trans, typename count_t>
__device__ __forceinline__ int
getCountsIdx(int idx, int sz, int m_batch, int count_offset, int K = 0, kagg_t Kc = 0, int nB = 0);

template <bool trans> __device__ __forceinline__ int getBatchIdx(int idx, int sz, int m_batch);
template <bool trans> __device__ __forceinline__ int getValueIdx(int idx, int sz, int m_batch);

template <bool ublm>
__device__ __forceinline__ int getK(const int *K_values, int batch_idx, int Kplus1);

template <bool ublm, typename count_t>
__device__ __forceinline__ int getnB(const kagg_t *Kn, int m_batch, int Kplus1);

template <bool ublm, typename count_t>
__device__ __forceinline__ kagg_t getKc(const kagg_t *Kc_values, int batch_idx, int Kplus1);

template <typename count_t>
__device__ __forceinline__ void getCountsSimpleLoop(
    float value,
    bool negative,
    count_t *c,
    int nK32m1,
    int K,
    curandState &local_state,
    int nK32,
    int sz,
    kagg_t Kc);

#define DISCRETIZE_VALUE_STOCH_DEFINITIONS                                                         \
  T res = resolution;                                                                              \
  bool sr = sto_round & (res > (T)0.0);                                                            \
  T stoch_value;

#define DISCRETIZE_VALUE(RES)                                                                      \
  if (RES > (T)0.0) {                                                                              \
    value /= RES;                                                                                  \
    value = RES * RPU_ROUNDFUN(value);                                                             \
  }

#define DISCRETIZE_VALUE_STOCH(STATEVAR)                                                           \
  if (sr)                                                                                          \
    stoch_value = curand_uniform(&STATEVAR);                                                       \
                                                                                                   \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    if (sr)                                                                                        \
      value += stoch_value - (T)0.5;                                                               \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define DISCRETIZE_VALUE_STOCH_LAZY                                                                \
  if (sr) {                                                                                        \
    if (!has_state) {                                                                              \
      local_state = random_states[tid];                                                            \
      has_state = true;                                                                            \
    }                                                                                              \
    stoch_value = curand_uniform(&local_state);                                                    \
  }                                                                                                \
                                                                                                   \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    if (sr)                                                                                        \
      value += stoch_value - (T)0.5;                                                               \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define NUMBER_OF_ZEROS_INIT(NOZ_PTR)                                                              \
  __shared__ uint32_t shared_noz[1];                                                               \
  const bool noz_if = NOZ_PTR != nullptr;                                                          \
  bool compute_noz_if = noz_if;                                                                    \
  if (noz_if) {                                                                                    \
    shared_noz[0] = 0;                                                                             \
    __syncthreads();                                                                               \
  }

#define NUMBER_OF_ZEROS_FINALIZE(NOZ_PTR, TID_COND)                                                \
  if (noz_if) {                                                                                    \
    __syncthreads();                                                                               \
    if (TID_COND) {                                                                                \
      atomicAdd(NOZ_PTR, shared_noz[0]);                                                           \
    }                                                                                              \
  }

#define NUMBER_OF_ZEROS_COMPUTE                                                                    \
  if (compute_noz_if && (value == (T)0.0)) {                                                       \
    atomicAdd(&shared_noz[0], (uint32_t)1);                                                        \
  }

#define NUMBER_OF_ZEROS_COMPUTE_GLOBAL(PTR)                                                        \
  if (compute_noz_if && (value == (T)0.0)) {                                                       \
    atomicAdd(&PTR[0], (uint32_t)1);                                                               \
  }

#if RPU_BLM_PART == 0
namespace test_helper {
// helper function for debugging

int getCounts(uint32_t *counts, int i, int K, int size, bool negtest) {
  int icounts = 0;
  int nK32 = (K + 1 + 31) / 32;
  uint32_t one = 1;
  uint32_t negative = counts[i] & one;
  for (int j = 0; j < nK32; j++) {
    uint32_t c = counts[i + j * size];
    for (int l = 0; l < 32; l++) {
      if ((c & (one << l)) != 0) {
        icounts++;
      };
    }
  }

  if (negtest && (negative == 1))
    return -icounts + 1;
  else
    return icounts;
}

template <typename T>
void checkCounts(
    const T *x_input,
    int x_size,
    const T *d_input,
    int d_size,
    int BL,
    T A,
    T B,
    CudaArray<uint32_t> *dev_x_counts,
    CudaArray<uint32_t> *dev_d_counts) {
  T *host_x_input = new T[x_size];
  T *host_d_input = new T[d_size];

  CUDA_CALL(cudaMemcpy(host_d_input, d_input, d_size * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(host_x_input, x_input, x_size * sizeof(T), cudaMemcpyDeviceToHost));

  uint32_t *x_counts = new uint32_t[dev_x_counts->getSize()];
  uint32_t *d_counts = new uint32_t[dev_d_counts->getSize()];

  dev_d_counts->copyTo(d_counts);
  dev_x_counts->copyTo(x_counts);
  int dzero = 0;
  int xzero = 0;

  for (int i = 0; i < d_size; i++) {
    int d = getCounts(d_counts, i, BL, d_size, true);
    if (i < 100)
      std::cout << "D[" << i << "]: " << d << " (" << (T)d / BL << ")"
                << " in: " << host_d_input[i] * A << std::endl;
    if (abs(d) == 0)
      dzero++;
  }

  for (int i = 0; i < x_size; i++) {
    int x = getCounts(x_counts, i, BL, x_size, true);

    if (abs(x) == 0)
      xzero++;

    if (i < 100)
      std::cout << "X[" << i << "]: " << x << " (" << (T)x / BL << ")"
                << " in: " << host_x_input[i] * B << std::endl;
  }

  delete[] x_counts;
  delete[] d_counts;
  delete[] host_x_input;
  delete[] host_d_input;
}
} // namespace test_helper
#endif

/******************************************************************************
 * COUNT KERNELS *
 ******************************************************************************/

// *********************************************************************************
// kernelUpdateGetCounts_Linear
template <typename T, int ITEMS_PER_THREAD, typename InputIterator>
__global__ void kernelUpdateGetCounts_Linear(
    InputIterator source_value,
    int size_in,
    T scaleprob,
    uint32_t *counts,
    uint32_t *noz,
    int Kplus1,
    curandState *random_states,
    T resolution,
    bool sto_round) {
  // call <<
  // size*Kplus1/ITEMS_PER_THREAD/RPU_THREADS_PER_BLOCK_UPDATE,RPU_THREADS_PER_BLOCK_UPDATE>>

  // 2) assume that Kplus1<= 32 !!
  // 3) assume that ITEM_PER_THREAD is power of 2
  // 4) NEEDS Kplus1/ITEM_PERT_PER_THREAD*size random states !
  // 5) assume ITEMS_PER_THREAD <= Kplus1 and mod(Kplus1,ITEMS_PER_THREAD)==0 !!

  const int Kp1 = Kplus1;
  const int size = size_in;
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int nKthreads = Kp1 / ITEMS_PER_THREAD;
  const int sourceId = tid / nKthreads;
  const int kidsub = (tid * ITEMS_PER_THREAD) % Kp1;
  const int kidthread = tid % nKthreads;
  const uint32_t one = 1;
  T value;
  bool negative;
  const bool compute_noz_if = noz != nullptr;

  if (sourceId < size) {

    DISCRETIZE_VALUE_STOCH_DEFINITIONS;

    curandState local_state;

    value = source_value[sourceId]; // not memory optimized but good  for K=32 (broadcasted)
    local_state = random_states[tid];

    // input management
    negative = value < (T)0.0;
    value = (negative) ? -value : value;

    value *= scaleprob;

    if (kidsub == 0) {      // only once per K
      counts[sourceId] = 0; // need to set zero (all Kthreads need to be inside a warp!)

      DISCRETIZE_VALUE_STOCH(local_state);

      NUMBER_OF_ZEROS_COMPUTE_GLOBAL(
          noz); // shared and syncthreads hangs for some (unknown) reason.
    }

    // need to broadcast value to within K threads
    value = __shfl_up_sync(0xFFFFFFFF, value, kidthread);

    uint32_t bitwise = 0;
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      stoch_value = curand_uniform(&local_state);
      if (stoch_value < value) {
        bitwise |= (1 << (kidsub + i));
      }
    }
    random_states[tid] = local_state;

    if (kidsub == 0) {
      bitwise = (negative) ? (bitwise | one) : (bitwise & ~one);
    }
    if (bitwise > 0)
      atomicOr(&counts[sourceId], bitwise);
  }
}

#if RPU_BLM_PART == 0
namespace test_helper {

template <typename T, int ITEMS_PER_THREAD>
int debugKernelUpdateGetCounts_Linear(
    T *indata,
    int size,
    T scaleprob,
    uint32_t *counts,
    uint32_t &d_noz,
    int K,
    T resolution,
    T *timing,
    bool fake_seed) {
  // counts should be: size*nk32;
  RPU_BLM_DEBUG_DEFINE_K;

  if ((nK32 > 1) || ((Kplus1 % ITEMS_PER_THREAD) != 0) || (Kplus1 < ITEMS_PER_THREAD) ||
      (32 % Kplus1 != 0)) {
    std::cerr << "Kplus1: ITEM_PER_THREAD combination not supported. ";
    return 1;
  }
  int n = size * (Kplus1 / ITEMS_PER_THREAD);
  dim3 nthreads = dim3(RPU_THREADS_PER_BLOCK_UPDATE);
  int nblocks = (n + RPU_THREADS_PER_BLOCK_UPDATE - 1) / RPU_THREADS_PER_BLOCK_UPDATE;

  RPU_BLM_DEBUG_INIT(n);

  kernelUpdateGetCounts_Linear<T, ITEMS_PER_THREAD, const T *>
      <<<nblocks, nthreads, 0, c->getStream()>>>(
          dev_indata.getData(), size, scaleprob, dev_counts.getData(), dev_d_noz.getData(), Kplus1,
          dev_states.getData(), resolution, sto_round);

  RPU_BLM_DEBUG_FINISH;
  return 0;
}

template int debugKernelUpdateGetCounts_Linear<float, 1>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);
template int debugKernelUpdateGetCounts_Linear<float, 2>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);
template int debugKernelUpdateGetCounts_Linear<float, 4>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);
template int debugKernelUpdateGetCounts_Linear<float, 8>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);
template int debugKernelUpdateGetCounts_Linear<float, 16>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);
template int debugKernelUpdateGetCounts_Linear<float, 32>(
    float *, int, float, uint32_t *, uint32_t &, int, float, float *, bool);

#ifdef RPU_USE_DOUBLE
template int debugKernelUpdateGetCounts_Linear<double, 1>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
template int debugKernelUpdateGetCounts_Linear<double, 2>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
template int debugKernelUpdateGetCounts_Linear<double, 4>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
template int debugKernelUpdateGetCounts_Linear<double, 8>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
template int debugKernelUpdateGetCounts_Linear<double, 16>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
template int debugKernelUpdateGetCounts_Linear<double, 32>(
    double *, int, double, uint32_t *, uint32_t &, int, double, double *, bool);
#endif

#ifdef RPU_USE_FP16
template int debugKernelUpdateGetCounts_Linear<half_t, 1>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
template int debugKernelUpdateGetCounts_Linear<half_t, 2>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
template int debugKernelUpdateGetCounts_Linear<half_t, 4>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
template int debugKernelUpdateGetCounts_Linear<half_t, 8>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
template int debugKernelUpdateGetCounts_Linear<half_t, 16>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
template int debugKernelUpdateGetCounts_Linear<half_t, 32>(
    half_t *, int, half_t, uint32_t *, uint32_t &, int, half_t, half_t *, bool);
#endif

} // namespace test_helper
#endif

// *********************************************************************************
// kernelUpdateGetCountsBatch_Loop2

#define GET_COUNTS_INNER_LOOP(SCALEPROB)                                                           \
                                                                                                   \
  negative = value < (T)0.0;                                                                       \
  value = (negative) ? -value : value;                                                             \
                                                                                                   \
  value *= SCALEPROB;                                                                              \
                                                                                                   \
  if (laneId == 0) {                                                                               \
    DISCRETIZE_VALUE_STOCH(local_state);                                                           \
    NUMBER_OF_ZEROS_COMPUTE;                                                                       \
  }                                                                                                \
  value = __shfl_sync(0xFFFFFFFF, value, 0);                                                       \
                                                                                                   \
  int isize = 0;                                                                                   \
                                                                                                   \
  PRAGMA(unroll)                                                                                   \
  for (int i = 0; i < nK32; i++) {                                                                 \
                                                                                                   \
    stoch_value = curand_uniform(&local_state);                                                    \
                                                                                                   \
    ballot = __ballot_sync(0xFFFFFFFF, stoch_value < value);                                       \
                                                                                                   \
    if (laneId == 0) {                                                                             \
      if (i == 0) {                                                                                \
        ballot = (negative) ? (ballot | one) : (ballot & ~one);                                    \
      }                                                                                            \
                                                                                                   \
      if (i == nK32m1) {                                                                           \
        ballot = ballot & lastK32mask;                                                             \
      }                                                                                            \
                                                                                                   \
      *(c + isize) = ballot;                                                                       \
      isize += sz;                                                                                 \
    }                                                                                              \
  }

#define GET_COUNTS_LOOP(PROB, SIZE, COUNTS, SCALEPROB)                                             \
  sz = SIZE;                                                                                       \
  if (sourceId < sz) {                                                                             \
    value = PROB[sourceId];                                                                        \
    c = &COUNTS[sourceId];                                                                         \
                                                                                                   \
    GET_COUNTS_INNER_LOOP(SCALEPROB);                                                              \
  }

#define GET_COUNTS_LOOP_BATCH(PROB, SIZE, COUNTS, SCALEPROB, TRANS, OUTTRANS)                      \
  {                                                                                                \
    sz = SIZE;                                                                                     \
    int counts_offset = nK32 * sz;                                                                 \
    int n = m_batch * sz;                                                                          \
    int n32 = n << 5;                                                                              \
    for (int i_stride = 0; i_stride < n32; i_stride += total_threads) {                            \
      int sourceId = (tid + i_stride) >> 5;                                                        \
      if (sourceId < n) {                                                                          \
        value = PROB[sourceId];                                                                    \
        c = &COUNTS[getCountsIdx<TRANS, OUTTRANS, uint32_t>(                                       \
            sourceId, sz, m_batch, counts_offset)];                                                \
        GET_COUNTS_INNER_LOOP(SCALEPROB);                                                          \
      }                                                                                            \
    }                                                                                              \
  }

template <
    typename T,
    bool x_trans,
    bool d_trans,
    bool out_trans,
    typename XInputIteratorT,
    typename DInputIteratorT>
__global__ void kernelUpdateGetCountsBatch_Loop2(
    XInputIteratorT x_prob,
    int x_size_in,
    T x_scaleprob,
    uint32_t *x_counts,
    DInputIteratorT d_prob,
    int d_size_in,
    T d_scaleprob,
    uint32_t *d_counts,
    uint32_t *d_noz,
    int Kplus1,
    int m_batch_in,
    curandState *random_states,
    T resolution,
    bool sto_round) {
  // call << (size (of states)/numwarpsperblock,1),warpSize*numwarpsperblock >>

  // -- let each warp compute 32 K values
  // -- no limit for K , however BLocked design might be better for larger K

  const int tid = blockDim.x * blockIdx.x + threadIdx.x; // can be larger that x_size or d_size
  const int total_threads = blockDim.x * gridDim.x;
  const int x_size = x_size_in;
  const int d_size = d_size_in;
  const int m_batch = m_batch_in;

  const int max_size = (((d_size > x_size) ? d_size : x_size) * m_batch) << 5;

  NUMBER_OF_ZEROS_INIT(d_noz);

  if (tid < max_size) {
    curandState local_state;
    local_state = random_states[tid];

    RPU_BLM_DEFINE_NK32;
    const uint32_t lastK32mask = LASTK32MASK;
    const uint32_t one = 1;

    const int laneId = threadIdx.x & 0x1f;

    DISCRETIZE_VALUE_STOCH_DEFINITIONS;

    uint32_t ballot = 0;

    T value;
    uint32_t *c;
    bool negative;
    int sz;

    // NOTE: need to re-order in update from SIZE*nK32 format, when it is trans!

    // d input
    GET_COUNTS_LOOP_BATCH(d_prob, d_size, d_counts, d_scaleprob, d_trans, out_trans);

    // x input
    compute_noz_if = false;
    GET_COUNTS_LOOP_BATCH(x_prob, x_size, x_counts, x_scaleprob, x_trans, out_trans);

    // save new random states
    random_states[tid] = local_state;
  }

  NUMBER_OF_ZEROS_FINALIZE(d_noz, threadIdx.x == 0);
}

#if RPU_BLM_PART == 0
namespace test_helper {
template <typename T>
int debugKernelUpdateGetCountsBatch_Loop2(
    T *indata,
    int size,
    T scaleprob,
    uint32_t *counts,
    uint32_t &d_noz,
    int K,
    T resolution,
    T *timing,
    bool fake_seed) {
  // counts should be: size*nk32 allocated !
  RPU_BLM_DEBUG_DEFINE_K_BATCH;

  int nthreads = RPU_THREADS_PER_BLOCK_UPDATE;
  int numwarpsperblock = RPU_THREADS_PER_BLOCK_UPDATE / 32;

  int n_items = 12;
  int m =
      MIN((size * m_batch + n_items - 1) / n_items, numwarpsperblock * 8); // stripped per thread
  int nblocks = (m + numwarpsperblock - 1) / numwarpsperblock;
  int n = m * 32;
  RPU_BLM_DEBUG_BATCH_INIT(n, uint32_t);

  kernelUpdateGetCountsBatch_Loop2<T, false, false, false>
      <<<nblocks, nthreads, 0, c->getStream()>>>(
          dev_indata.getData(), size, scaleprob, dev_counts.getData(), dev_indata2.getData(), size,
          scaleprob, dev_counts2.getData(), dev_d_noz.getData(), Kplus1, m_batch,
          dev_states.getData(), resolution, sto_round);

  RPU_BLM_DEBUG_BATCH_FINISH(uint32_t);
  return 0;
}
template int debugKernelUpdateGetCountsBatch_Loop2<float>(
    float *, int, float, unsigned int *, uint32_t &, int, float, float *, bool);
#ifdef RPU_USE_DOUBLE
template int debugKernelUpdateGetCountsBatch_Loop2<double>(
    double *, int, double, unsigned int *, uint32_t &, int, double, double *, bool);
#endif
#ifdef RPU_USE_FP16
template int debugKernelUpdateGetCountsBatch_Loop2<half_t>(
    half_t *, int, half_t, unsigned int *, uint32_t &, int, half_t, half_t *, bool);
#endif

} // namespace test_helper
#endif

// *********************************************************************************
// kernelUpdateGetCountsBatch_SimpleLoop2

template <>
__device__ __forceinline__ int getCountsIdx<false, false, uint32_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {

  return idx / sz * counts_offset + (idx % sz);
}

template <>
__device__ __forceinline__ int getCountsIdx<false, true, uint32_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  // batchidx = idx/sz;
  // x_idx = idx % sz
  int transposed_idx = idx / sz + m_batch * (idx % sz);
  return (transposed_idx / sz) * counts_offset + (transposed_idx % sz);
}

template <>
__device__ __forceinline__ int getCountsIdx<true, false, uint32_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  // batchidx * count_offset  + i_x
  return (idx % m_batch) * counts_offset + (idx / m_batch);
}

template <>
__device__ __forceinline__ int getCountsIdx<true, true, uint32_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  // idx already transposed. leave it
  return idx / sz * counts_offset + (idx % sz);
}

template <>
__device__ __forceinline__ int getCountsIdx<true, true, uint64_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  int iB = Kc >> 5;           // start word [new batch idx]
  int xd_idx = idx / m_batch; // NOTE: nK32==1 REQUIRED (and not checked!!)
  return xd_idx * nB + iB;
}
template <>
__device__ __forceinline__ int getCountsIdx<false, true, uint64_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  int iB = Kc >> 5;      // start word [new batch idx]
  int xd_idx = idx % sz; // NOTE: nK32==1 REQUIRED (and not checked!!)
  return xd_idx * nB + iB;
}

template <>
__device__ __forceinline__ int getCountsIdx<true, false, uint64_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  printf("ERROR. Not implemented\n");
  return 0;
}
template <>
__device__ __forceinline__ int getCountsIdx<false, false, uint64_t>(
    int idx, int sz, int m_batch, int counts_offset, int K, kagg_t Kc, int nB) {
  printf("ERROR. Not implemented\n");
  return 0;
}

template <> __device__ __forceinline__ int getBatchIdx<true>(int idx, int sz, int m_batch) {
  return idx % m_batch;
}

template <> __device__ __forceinline__ int getBatchIdx<false>(int idx, int sz, int m_batch) {
  return idx / sz;
}

template <> __device__ __forceinline__ int getValueIdx<true>(int idx, int sz, int m_batch) {
  return idx / m_batch;
}

template <> __device__ __forceinline__ int getValueIdx<false>(int idx, int sz, int m_batch) {
  return idx % sz;
}

template <> // UBLM
__device__ __forceinline__ int getK<true>(const int *K_values, int batch_idx, int Kplus1) {
  return K_values[batch_idx];
}

template <> // UBLM
__device__ __forceinline__ int getK<false>(const int *K_values, int batch_idx, int Kplus1) {
  return Kplus1 - 1;
}

template <> // UBLM
__device__ __forceinline__ kagg_t
getKc<true, uint64_t>(const kagg_t *Kc_values, int batch_idx, int Kplus1) {
  return Kc_values[batch_idx];
}

template <> // UBLM
__device__ __forceinline__ kagg_t
getKc<false, uint64_t>(const kagg_t *Kc_values, int batch_idx, int Kplus1) {
  return batch_idx * (Kplus1 - 1);
}

template <> // UBLM
__device__ __forceinline__ kagg_t
getKc<true, uint32_t>(const kagg_t *Kc_values, int batch_idx, int Kplus1) {
  return 0; // dummy
}

template <> // UBLM
__device__ __forceinline__ kagg_t
getKc<false, uint32_t>(const kagg_t *Kc_values, int batch_idx, int Kplus1) {
  return 0; // dummy
}

template <> // UBLM
__device__ __forceinline__ int getnB<true, uint64_t>(const kagg_t *Kn, int m_batch, int Kplus1) {
  return ((*Kn) + 31) >> 5;
}

template <> // UBLM
__device__ __forceinline__ int getnB<false, uint64_t>(const kagg_t *Kn, int m_batch, int Kplus1) {
  return (m_batch * (Kplus1 - 1) + 31) >> 5;
}

template <> // UBLM
__device__ __forceinline__ int getnB<false, uint32_t>(const kagg_t *Kn, int m_batch, int Kplus1) {
  return 1; // dummy
}
template <> // UBLM
__device__ __forceinline__ int getnB<true, uint32_t>(const kagg_t *Kn, int m_batch, int Kplus1) {
  return 1; // dummy
}

template <bool use_precomputed, typename T> struct SprobGetter {
  static __device__ __forceinline__ T get(const T *sprob_values, int batch_idx, const T fallback) {
    return fallback;
  }
};

template <typename T> struct SprobGetter<true, T> {
  static __device__ __forceinline__ T get(const T *sprob_values, int batch_idx, const T fallback) {
    return sprob_values[batch_idx];
  }
};

template <>
__device__ __forceinline__ void getCountsSimpleLoop<uint32_t>(
    float value,
    bool negative,
    uint32_t *c,
    int nK32m1,
    int K,
    curandState &local_state,
    int nK32,
    int sz,
    kagg_t Kc) {

  uint32_t ballot = (negative) ? 1u : 0u;
  int nK32m1_local = MIN(K >> 5, nK32m1);
  int nn = (nK32m1_local > 0) ? 31 : K;
  if (value >= 1.0f) {
    // All K pulses fire deterministically; avoid K RNG draws.
    // Set bits 1..nn without touching bit 0 (the negative sign bit).
    ballot |= ((0xffffffffu >> (32 - nn)) << 1);
    *c = ballot;
    if (nK32 > 1) {
      int offset = 0;
      PRAGMA(unroll)
      for (int i = 1; i < nK32; i++) {
        offset += sz;
        if (i > nK32m1_local) {
          *(c + offset) = 0;
        } else {
          nn = (i == nK32m1_local) ? (K & 0x1f) : 31;
          *(c + offset) = (0xffffffffu >> (31 - nn));
        }
      }
    }
    return;
  }

  PRAGMA(unroll)
  for (int j = 1; j <= nn; j++) {
    float stoch_value = curand_uniform(&local_state);
    ballot |= (stoch_value < value) ? (((uint32_t)1) << j) : (uint32_t)0;
  }
  *c = ballot;
  if (nK32 > 1) {
    ballot = 0;
    int offset = 0;
    PRAGMA(unroll)
    for (int i = 1; i < nK32; i++) {
      offset += sz;
      if (i > nK32m1_local) {
        *(c + offset) = 0;
      } else {
        ballot = 0;
        nn = (i == nK32m1_local) ? (K & 0x1f) : 31;
        PRAGMA(unroll)
        for (int j = 0; j <= nn; j++) {
          float stoch_value = curand_uniform(&local_state);
          ballot |= (stoch_value < value) ? (((uint32_t)1) << j) : (uint32_t)0;
        }
        *(c + offset) = ballot;
      }
    }
  }
}

template <> // count_t
__device__ __forceinline__ void getCountsSimpleLoop<uint64_t>(
    float value,
    bool negative,
    uint64_t *c,
    int nK32m1,
    int K,
    curandState &local_state,
    int nK32,
    int sz,
    kagg_t Kc) {
  static_assert(sizeof(uint64_t) == sizeof(unsigned long long int), "uint64 issue");

  // nK32m1 NEEDS TO BE 0 (otherwise not supported)
  // needs OUTTRANS!!
  int bit_pos_start = Kc & 0x1f;

  uint32_t full_mask = 0xffffffffu >> (32 - K);
  uint32_t neg_word = (negative) ? full_mask : 0u;
  uint32_t ballot = 0;

  if (value >= 1.0f) {
    ballot = full_mask;
  } else {
    PRAGMA(unroll)
    for (int j = 0; j < K; j++) { // start from zero (no negative bit)
      float stoch_value = curand_uniform(&local_state);
      ballot |= (stoch_value < value) ? (((uint32_t)1) << j) : (uint32_t)0;
    }
  }

  uint64_t ballot64 = (uint64_t)(ballot << bit_pos_start); // may overflow upper bits
  ballot64 |= (((uint64_t)(neg_word << bit_pos_start)) << 32);
  if (ballot64 != 0) {
    atomicOr((unsigned long long int *)c, (unsigned long long int)ballot64); // save
  }

  if (bit_pos_start + K > 32) {
    // in case of overflow
    ballot64 = (uint64_t)(ballot >> (32 - bit_pos_start));
    ballot64 |= (((uint64_t)(neg_word >> (32 - bit_pos_start))) << 32);
    if (ballot64 != 0) {
      atomicOr((unsigned long long int *)(c + 1), (unsigned long long int)ballot64); // save
    }
  }
}

template <typename count_t>
__device__ __forceinline__ void zeroCountsSimpleLoop(count_t *, int, int) {}

template <>
__device__ __forceinline__ void zeroCountsSimpleLoop<uint32_t>(uint32_t *c, int nK32, int sz) {
  *c = 0u;
  if (nK32 > 1) {
    int offset = 0;
    PRAGMA(unroll)
    for (int i = 1; i < nK32; i++) {
      offset += sz;
      *(c + offset) = 0u;
    }
  }
}

#define GET_COUNTS_SIMPLE_LOOP_BATCH(                                                              \
    PROB, SIZE, COUNTS, SCALEPROB, SPROB_VALUES, EYE_START, TRANS, OUTTRANS, TIDSTART, TIDEND,     \
    TIDN)                                                                                          \
  {                                                                                                \
    if ((tid >= TIDSTART) && (tid < TIDEND)) {                                                     \
      int sz = SIZE;                                                                               \
      int counts_offset = nK32 * sz;                                                               \
      if (EYE_START >= 0) {                                                                        \
        for (int i_stride = 0; i_stride < m_batch; i_stride += TIDN) {                             \
          int batch_idx = (tid - TIDSTART + i_stride);                                             \
          if (batch_idx < m_batch) {                                                               \
            int K = getK<update_bl_management>(K_values, batch_idx, Kplus1);                       \
            int i_xd = (batch_idx + EYE_START) % sz;                                               \
            int idx = batch_idx * sz + i_xd;                                                       \
            if (K == 0) {                                                                          \
              if constexpr (std::is_same<count_t, uint32_t>::value) {                              \
                count_t *c = &COUNTS[getCountsIdx<false, OUTTRANS, count_t>(                       \
                    idx, sz, m_batch, counts_offset, 0, 0, nB)];                                   \
                zeroCountsSimpleLoop(c, nK32, sz);                                                 \
              }                                                                                    \
              continue;                                                                            \
            }                                                                                      \
            T sprob = SprobGetter<update_management || update_bl_management, T>::get(              \
                SPROB_VALUES, batch_idx, SCALEPROB);                                               \
            T value = sprob;                                                                       \
            DISCRETIZE_VALUE_STOCH_LAZY;                                                           \
            if (value == (T)0.0) {                                                                 \
              if constexpr (std::is_same<count_t, uint32_t>::value) {                              \
                count_t *c = &COUNTS[getCountsIdx<false, OUTTRANS, count_t>(                       \
                    idx, sz, m_batch, counts_offset, K, 0, nB)];                                   \
                zeroCountsSimpleLoop(c, nK32, sz);                                                 \
              }                                                                                    \
              continue;                                                                            \
            }                                                                                      \
            kagg_t Kc = getKc<update_bl_management, count_t>(Kc_values, batch_idx, Kplus1);        \
            count_t *c = &COUNTS[getCountsIdx<false, OUTTRANS, count_t>(                           \
                idx, sz, m_batch, counts_offset, K, Kc, nB)];                                      \
            float fval = (float)value;                                                             \
            if (fval < 1.0f && !has_state) {                                                       \
              local_state = random_states[tid];                                                    \
              has_state = true;                                                                    \
            }                                                                                      \
            getCountsSimpleLoop<count_t>(fval, false, c, nK32m1, K, local_state, nK32, sz, Kc);    \
          }                                                                                        \
        }                                                                                          \
      } else {                                                                                     \
        int n = m_batch * sz;                                                                      \
        for (int i_stride = 0; i_stride < n; i_stride += TIDN) {                                   \
          int idx = (tid - TIDSTART + i_stride);                                                   \
          if (idx < n) {                                                                           \
            T value = PROB[idx];                                                                   \
            int batch_idx = getBatchIdx<TRANS>(idx, sz, m_batch);                                  \
            int K = getK<update_bl_management>(K_values, batch_idx, Kplus1);                       \
            if ((K == 0) || (value == (T)0.0)) {                                                   \
              NUMBER_OF_ZEROS_COMPUTE;                                                             \
              if constexpr (std::is_same<count_t, uint32_t>::value) {                              \
                count_t *c = &COUNTS[getCountsIdx<TRANS, OUTTRANS, count_t>(                       \
                    idx, sz, m_batch, counts_offset, K, 0, nB)];                                   \
                zeroCountsSimpleLoop(c, nK32, sz);                                                 \
              }                                                                                    \
              continue;                                                                            \
            }                                                                                      \
            T sprob = SprobGetter<update_management || update_bl_management, T>::get(              \
                SPROB_VALUES, batch_idx, SCALEPROB);                                               \
            bool negative = value < (T)0.0;                                                        \
            value = (negative) ? -value : value;                                                   \
            value *= sprob;                                                                        \
            DISCRETIZE_VALUE_STOCH_LAZY;                                                           \
            NUMBER_OF_ZEROS_COMPUTE;                                                               \
            if (value == (T)0.0) {                                                                 \
              if constexpr (std::is_same<count_t, uint32_t>::value) {                              \
                count_t *c = &COUNTS[getCountsIdx<TRANS, OUTTRANS, count_t>(                       \
                    idx, sz, m_batch, counts_offset, K, 0, nB)];                                   \
                zeroCountsSimpleLoop(c, nK32, sz);                                                 \
              }                                                                                    \
              continue;                                                                            \
            }                                                                                      \
            kagg_t Kc = getKc<update_bl_management, count_t>(Kc_values, batch_idx, Kplus1);        \
            count_t *c = &COUNTS[getCountsIdx<TRANS, OUTTRANS, count_t>(                           \
                idx, sz, m_batch, counts_offset, K, Kc, nB)];                                      \
            float fval = (float)value;                                                             \
            if (fval < 1.0f && !has_state) {                                                       \
              local_state = random_states[tid];                                                    \
              has_state = true;                                                                    \
            }                                                                                      \
            getCountsSimpleLoop<count_t>(fval, negative, c, nK32m1, K, local_state, nK32, sz, Kc); \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }

template <
    typename T,
    bool x_trans,
    bool d_trans,
    bool out_trans,
    bool update_management,
    bool update_bl_management,
    typename count_t,
    typename XInputIteratorT,
    typename DInputIteratorT>
__global__ void kernelUpdateGetCountsBatch_SimpleLoop2(
    XInputIteratorT x_prob,
    int x_size_in,
    T x_scaleprob_in,
    count_t *x_counts,
    DInputIteratorT d_prob,
    int d_size_in,
    T d_scaleprob_in,
    count_t *d_counts,
    uint32_t *d_noz,
    int Kplus1_in,
    int m_batch_in,
    curandState *random_states,
    T resolution,
    bool sto_round,
    const T *x_sprob_values = nullptr,
    const T *d_sprob_values = nullptr,
    const int *K_values = nullptr,
    const kagg_t *Kc_values = nullptr,
    const kagg_t *Kn = nullptr,
    const int x_eye_start = -1,
    const int d_eye_start = -1)

{
  // -- each thread computes all the  K values
  // -- no limit for number of threads. However, occupy all stream processors once should reduce
  // overhead
  // -- for UM/UBLM: x_sprob_values / d_sprob_values hold precomputed per-batch scale probabilities
  // -- ASSUMES: NGRID>1 !! (nblocks>1)
  // -- RANDOMSTATES need to have 1 for each tid.
  // -- CAUTION: counts should be set to zero!!!
  //
  // In the case of uint64_t:
  // -- using atomics to save the counts. CAUTION: counts should be set to zero!!!
  // -- ONLY for out_trans=true
  // -- only K <= 31 supported (nK32==1)
  // -- CAUTION: some bit boundardy issue? Very seldom 64 version seems one bit off.. ignore. Has no
  // relevance with noise
  //             could be just a rounding issue

  const int tid = blockDim.x * blockIdx.x + threadIdx.x; // can be larger that x_size or d_size
  const int x_size = x_size_in;
  const int d_size = d_size_in;
  const int m_batch = m_batch_in;
  const int Kplus1 = Kplus1_in;
  const int nB = getnB<update_bl_management, count_t>(Kn, m_batch, Kplus1);

  const T x_scaleprob = x_scaleprob_in;
  const T d_scaleprob = d_scaleprob_in;

  const int x_work = (x_eye_start >= 0) ? m_batch : (x_size * m_batch);
  const int d_work = (d_eye_start >= 0) ? m_batch : (d_size * m_batch);
  const int total_work = x_work + d_work;
  int nx_blocks =
      (total_work > 0) ? (int)ceilf(gridDim.x * ((float)x_work / (float)total_work)) : 1;
  int nd_blocks = gridDim.x - nx_blocks;
  if ((nd_blocks <= 0) && (d_size > 0)) {
    nx_blocks = gridDim.x - 1; // ASSUMES gridDim.x>1 !~
    nd_blocks = 1;
  }
  if ((nx_blocks <= 0) && (x_size > 0)) {
    nx_blocks = 1;
    nd_blocks = gridDim.x - 1;
  }
  const int tid_nx = nx_blocks * blockDim.x;
  const int tid_nd = nd_blocks * blockDim.x;

  NUMBER_OF_ZEROS_INIT(d_noz);

  if (((tid < tid_nx) && (tid < x_work)) || ((tid >= tid_nx) && (tid - tid_nx < d_work))) {

    curandState local_state;
    bool has_state = false;
    RPU_BLM_DEFINE_NK32;

    DISCRETIZE_VALUE_STOCH_DEFINITIONS;

    // d input
    GET_COUNTS_SIMPLE_LOOP_BATCH(
        d_prob, d_size, d_counts, d_scaleprob, d_sprob_values, d_eye_start, d_trans, out_trans,
        tid_nx, tid_nx + tid_nd, tid_nd);

    // x input
    compute_noz_if = false;
    GET_COUNTS_SIMPLE_LOOP_BATCH(
        x_prob, x_size, x_counts, x_scaleprob, x_sprob_values, x_eye_start, x_trans, out_trans, 0,
        tid_nx, tid_nx);

    // save new random states only if RNG was used
    if (has_state) {
      random_states[tid] = local_state;
    }
  }

  NUMBER_OF_ZEROS_FINALIZE(d_noz, threadIdx.x == 0 && tid >= tid_nx);
}

#if RPU_BLM_PART == 0
namespace test_helper {
template <typename T>
int debugKernelUpdateGetCountsBatch_SimpleLoop2(
    T *indata,
    int size,
    T scaleprob,
    uint32_t *counts,
    uint32_t &d_noz,
    int K,
    T resolution,
    T *timing,
    bool fake_seed) {
  // counts should be: size*nk32 allocated !
  RPU_BLM_DEBUG_DEFINE_K_BATCH;

  int nthreads = RPU_THREADS_PER_BLOCK_UPDATE;

  int m = MIN(size * m_batch, nthreads * 12);
  int nblocks = MAX((m + nthreads - 1) / nthreads, 2);
  std::cout << "nblocks, nthreads: " << nblocks << ", " << nthreads << std::endl;
  int n = m;
  RPU_BLM_DEBUG_BATCH_INIT(n, uint32_t);

  kernelUpdateGetCountsBatch_SimpleLoop2<T, false, false, false, false, false>
      <<<nblocks, nthreads, 0, c->getStream()>>>(
          dev_indata.getData(), size, scaleprob, dev_counts.getData(), dev_indata2.getData(), size,
          scaleprob, dev_counts2.getData(), dev_d_noz.getData(), Kplus1, m_batch,
          dev_states.getData(), resolution, sto_round);

  RPU_BLM_DEBUG_BATCH_FINISH(uint32_t);
  return 0;
}
template int debugKernelUpdateGetCountsBatch_SimpleLoop2<float>(
    float *, int, float, unsigned int *, uint32_t &, int, float, float *, bool);
#ifdef RPU_USE_DOUBLE
template int debugKernelUpdateGetCountsBatch_SimpleLoop2<double>(
    double *, int, double, unsigned int *, uint32_t &, int, double, double *, bool);
#endif
#ifdef RPU_USE_FP16
template int debugKernelUpdateGetCountsBatch_SimpleLoop2<half_t>(
    half_t *, int, half_t, unsigned int *, uint32_t &, int, half_t, half_t *, bool);
#endif

} // namespace test_helper
#endif

// *********************************************************************************
// kernelUpdateGetCounts_Loop2
template <typename T, typename XInputIteratorT, typename DInputIteratorT>
__global__ void kernelUpdateGetCounts_Loop2(
    XInputIteratorT x_prob,
    int x_size_in,
    T x_scaleprob,
    uint32_t *x_counts,
    DInputIteratorT d_prob,
    int d_size_in,
    T d_scaleprob,
    uint32_t *d_counts,
    uint32_t *d_noz,
    int Kplus1,
    curandState *random_states,
    T resolution,
    bool sto_round) {
  // call << (size/numwarpsperblock,1),warpSize*numwarpsperblock >>

  // -- let each warp compute 32 K values
  // -- no limit for K , however BLocked design might be better for larger K

  volatile int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int x_size = x_size_in;
  const int d_size = d_size_in;

  const int max_size = ((x_size > d_size) ? x_size : d_size) << 5;

  NUMBER_OF_ZEROS_INIT(d_noz);

  if (tid < max_size) {
    curandState local_state = random_states[tid];

    RPU_BLM_DEFINE_NK32;
    const uint32_t one = 1;
    const uint32_t lastK32mask = LASTK32MASK;

    const int laneId = threadIdx.x & 0x1f;
    // const uint32_t sourceId =  blockIdx.x*warps_per_block + warpId;
    const int sourceId = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    DISCRETIZE_VALUE_STOCH_DEFINITIONS;

    uint32_t ballot = 0;

    T value;
    uint32_t *c;
    bool negative;
    int sz;

    // d input
    GET_COUNTS_LOOP(d_prob, d_size, d_counts, d_scaleprob);

    // x input
    compute_noz_if = false;
    GET_COUNTS_LOOP(x_prob, x_size, x_counts, x_scaleprob);

    // save new random states
    random_states[tid] = local_state;
  }

  NUMBER_OF_ZEROS_FINALIZE(d_noz, threadIdx.x == 0);
}

#if RPU_BLM_PART == 0
namespace test_helper {
template <typename T>
int debugKernelUpdateGetCounts_Loop2(
    T *indata,
    int size,
    T scaleprob,
    uint32_t *counts,
    uint32_t &d_noz,
    int K,
    T resolution,
    T *timing,
    bool fake_seed) {
  // counts should be: size*nk32 allocated !
  RPU_BLM_DEBUG_DEFINE_K;

  dim3 nthreads = dim3(RPU_THREADS_PER_BLOCK_UPDATE);
  int numwarpsperblock = RPU_THREADS_PER_BLOCK_UPDATE / 32;
  dim3 nblocks = dim3((size + numwarpsperblock - 1) / numwarpsperblock);

  int n = size * 32;

  RPU_BLM_DEBUG_INIT(n);

  kernelUpdateGetCounts_Loop2<<<nblocks, nthreads, 0, c->getStream()>>>(
      dev_indata.getData(), 0, scaleprob, dev_counts.getData(), dev_indata.getData(), size,
      scaleprob, dev_counts.getData(), dev_d_noz.getData(), Kplus1, dev_states.getData(),
      resolution, sto_round);

  RPU_BLM_DEBUG_FINISH;
  return 0;
}
template int debugKernelUpdateGetCounts_Loop2<float>(
    float *, int, float, unsigned int *, uint32_t &, int, float, float *, bool);
#ifdef RPU_USE_DOUBLE
template int debugKernelUpdateGetCounts_Loop2<double>(
    double *, int, double, unsigned int *, uint32_t &, int, double, double *, bool);
#endif
#ifdef RPU_USE_FP16
template int debugKernelUpdateGetCounts_Loop2<half_t>(
    half_t *, int, half_t, unsigned int *, uint32_t &, int, half_t, half_t *, bool);
#endif

} // namespace test_helper
#endif

// *********************************************************************************
// kernelUpdateGetImplicitPulses
#define GET_COUNTS_SIMPLE_LOOP_BATCH_IMPLICIT(                                                     \
    PROB, SIZE, COUNTS, SCALEPROB, SPROB_VALUES, RES, TRANS, OUTTRANS, TIMESK, TIDSTART, TIDEND,   \
    TIDN)                                                                                          \
  {                                                                                                \
    if ((tid >= TIDSTART) && (tid < TIDEND)) {                                                     \
      int sz = SIZE;                                                                               \
      int n = m_batch * sz;                                                                        \
                                                                                                   \
      for (int i_stride = 0; i_stride < n; i_stride += TIDN) {                                     \
                                                                                                   \
        int idx = (tid - TIDSTART + i_stride);                                                     \
        if (idx < n) {                                                                             \
          T value = PROB[idx];                                                                     \
          int batch_idx = getBatchIdx<TRANS>(idx, sz, m_batch);                                    \
          int K = getK<update_bl_management>(K_values, batch_idx, Kplus1);                         \
          T *c = &COUNTS[getCountsIdx<TRANS, OUTTRANS, uint32_t>(idx, sz, m_batch, sz, K, 0, 1)];  \
          T sprob = SprobGetter<update_management || update_bl_management, T>::get(                \
              SPROB_VALUES, batch_idx, SCALEPROB);                                                 \
          value *= sprob;                                                                          \
          value = MIN(MAX(value, -(T)1.0), (T)1.0);                                                \
          DISCRETIZE_VALUE(RES);                                                                   \
          NUMBER_OF_ZEROS_COMPUTE;                                                                 \
          *c = value TIMESK;                                                                       \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }

template <
    typename T,
    bool x_trans,
    bool d_trans,
    bool out_trans,
    bool update_management,
    bool update_bl_management,
    typename XInputIteratorT,
    typename DInputIteratorT>
__global__ void kernelUpdateGetCountsBatchImplicit(
    XInputIteratorT x_prob,
    int x_size_in,
    T x_scaleprob_in,
    T x_res_in,
    T *x_counts,
    DInputIteratorT d_prob,
    int d_size_in,
    T d_scaleprob_in,
    T d_res_in,
    T *d_counts,
    uint32_t *d_noz,
    int Kplus1_in,
    int m_batch_in,
    const T *x_sprob_values = nullptr,
    const T *d_sprob_values = nullptr,
    const int *K_values = nullptr)

{
  // same as SimpleLoop2 but implicit pulses (that is no pulses, just discretization)
  const int tid = blockDim.x * blockIdx.x + threadIdx.x; // can be larger that x_size or d_size
  const int x_size = x_size_in;
  const int d_size = d_size_in;
  const int m_batch = m_batch_in;
  const int Kplus1 = Kplus1_in;

  const T x_res = x_res_in;
  const T d_res = d_res_in;
  const T x_scaleprob = x_scaleprob_in;
  const T d_scaleprob = d_scaleprob_in;

  int nx_blocks = ceilf(gridDim.x * ((float)x_size / (float)(x_size + d_size)));
  int nd_blocks = gridDim.x - nx_blocks;
  if ((nd_blocks <= 0) && (d_size > 0)) {
    nx_blocks = gridDim.x - 1; // ASSUMES gridDim.x>1 !~
    nd_blocks = 1;
  }
  const int tid_nx = nx_blocks * blockDim.x;
  const int tid_nd = nd_blocks * blockDim.x;

  NUMBER_OF_ZEROS_INIT(d_noz);

  if (((tid < tid_nx) && (tid < x_size * m_batch)) ||
      ((tid >= tid_nx) && (tid - tid_nx < d_size * m_batch))) {

    // d input
    GET_COUNTS_SIMPLE_LOOP_BATCH_IMPLICIT(
        d_prob, d_size, d_counts, d_scaleprob, d_sprob_values, d_res, d_trans, out_trans, , tid_nx,
        tid_nx + tid_nd, tid_nd);

    // x input // gets the K mult
    compute_noz_if = false;
    GET_COUNTS_SIMPLE_LOOP_BATCH_IMPLICIT(
        x_prob, x_size, x_counts, x_scaleprob, x_sprob_values, x_res, x_trans, out_trans, *(T)K, 0,
        tid_nx, tid_nx);
  }

  NUMBER_OF_ZEROS_FINALIZE(d_noz, tid >= tid_nx && threadIdx.x == 0);
}

#if RPU_BLM_PART == 0
namespace test_helper {
template <typename T>
int debugKernelUpdateGetCountsBatchImplicit(
    T *indata,
    int size,
    T scaleprob,
    T *counts,
    uint32_t &d_noz,
    int K,
    T resolution,
    T *timing,
    bool fake_seed) {
  // counts should be: size allocated !
  RPU_BLM_DEBUG_DEFINE_K_NO_STOROUND;
  int m_batch = 1;

  int nthreads = RPU_THREADS_PER_BLOCK_UPDATE;

  int m = MIN(size * m_batch, nthreads * 12);
  int nblocks = MAX((m + nthreads - 1) / nthreads, 2);
  std::cout << "nblocks, nthreads: " << nblocks << ", " << nthreads << std::endl;
  int n = m;
  RPU_BLM_DEBUG_BATCH_INIT(n, T);

  kernelUpdateGetCountsBatchImplicit<T, false, false, false, false, false>
      <<<nblocks, nthreads, 0, c->getStream()>>>(
          dev_indata.getData(), size, scaleprob, resolution, dev_counts.getData(),
          dev_indata2.getData(), size, scaleprob, resolution, dev_counts2.getData(),
          dev_d_noz.getData(), Kplus1, m_batch);

  RPU_BLM_DEBUG_BATCH_FINISH(T);
  return 0;
}
template int debugKernelUpdateGetCountsBatchImplicit<float>(
    float *, int, float, float *, uint32_t &, int, float, float *, bool);
#ifdef RPU_USE_DOUBLE
template int debugKernelUpdateGetCountsBatchImplicit<double>(
    double *, int, double, double *, uint32_t &, int, double, double *, bool);
#endif
#ifdef RPU_USE_FP16
template int debugKernelUpdateGetCountsBatchImplicit<half_t>(
    half_t *, int, half_t, half_t *, uint32_t &, int, half_t, half_t *, bool);
#endif

} // namespace test_helper
#endif

/****************************************************************************************************************/
/* BITLINEMAKER */
/******************************************************************************************************************/

template <typename T>
BitLineMaker<T>::BitLineMaker(CudaContextPtr c, int x_size, int d_size)
    : context_{c}, x_size_{x_size}, d_size_{d_size}, umh_{nullptr}, buffer_m_batch_{0} {

  int nthreads_default = MIN(context_->maxThreadsPerBlock(), RPU_THREADS_PER_BLOCK_UPDATE);
  max_block_count_ = context_->getSMCount() * (context_->maxThreadsPerSM() / nthreads_default);

  nthreads_ = nthreads_default;
}

template <typename T>
BLMOutputFormat BitLineMaker<T>::getFormat(int use_bo64, bool implicit_pulses) {

  if (implicit_pulses && use_bo64 == 0) {
    return BLMOutputFormat::FP;
  } else if (use_bo64 == 1 && !implicit_pulses) {
    return BLMOutputFormat::BO64;
  } else if (use_bo64 == 2 && !implicit_pulses) {
    return BLMOutputFormat::UI32BO64;
  } else if (use_bo64 == 0 && !implicit_pulses) {
    return BLMOutputFormat::UI32;
  } else {
    RPU_FATAL("Not able to determine BLM output format");
  }
}

template <typename T> T *BitLineMaker<T>::getXData() const {
  return format_ == BLMOutputFormat::FP ? dev_x_->getData() : nullptr;
};

template <typename T> T *BitLineMaker<T>::getDData() const {
  return format_ == BLMOutputFormat::FP ? dev_d_->getData() : nullptr;
};

template <typename T> uint32_t *BitLineMaker<T>::getXCountsData() const {
  return (format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64)
             ? dev_counts_->getData()
             : nullptr;
};

template <typename T> uint32_t *BitLineMaker<T>::getDCountsData() const {
  return (format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64)
             ? dev_counts_->getData() + getDCountsOffset(*dev_counts_)
             : nullptr;
};

template <typename T> uint64_t *BitLineMaker<T>::getXCountsBo64Data() const {
  return (format_ == BLMOutputFormat::BO64 || format_ == BLMOutputFormat::UI32BO64)
             ? dev_counts_bo64_->getData()
             : nullptr;
};

template <typename T> uint64_t *BitLineMaker<T>::getDCountsBo64Data() const {
  return (format_ == BLMOutputFormat::BO64 || format_ == BLMOutputFormat::UI32BO64)
             ? dev_counts_bo64_->getData() + getDCountsOffset(*dev_counts_bo64_)
             : nullptr;
};

template <typename T> kagg_t *BitLineMaker<T>::getKnData(bool ublm, int m_batch) const {
  return (ublm) ? umh_->getKnData(ublm, m_batch) : nullptr;
};

template <typename T> int BitLineMaker<T>::getBo64Batch(int m_batch) const {
  return umh_->getBo64Batch(m_batch, current_BL_);
};

template <typename T>
template <typename count_t>
void BitLineMaker<T>::splitCountsToHost(
    std::vector<count_t> &x_counts,
    std::vector<count_t> &d_counts,
    const CudaArray<count_t> &dev_counts) const {
  std::vector<count_t> counts = dev_counts.cpu();
  auto middle = counts.begin() + getDCountsOffset(dev_counts);
  x_counts.assign(counts.begin(), middle);
  d_counts.assign(middle, counts.end());
}

template <typename T>
template <typename count_t>
void BitLineMaker<T>::copyCountsToHost(
    count_t *dest, const CudaArray<count_t> &dev_counts, bool use_x) const {
  std::vector<count_t> x_counts, d_counts;
  splitCountsToHost(x_counts, d_counts, dev_counts);
  const auto &counts = use_x ? x_counts : d_counts;
  std::copy(counts.begin(), counts.end(), dest);
}

template <typename T> void BitLineMaker<T>::copyXCountsToHost(uint32_t *dest) const {
  if (!(format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64)) {
    RPU_FATAL("Wrong format!");
  }
  copyCountsToHost(dest, *dev_counts_, true);
};

template <typename T> void BitLineMaker<T>::copyDCountsToHost(uint32_t *dest) const {
  if (!(format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64)) {
    RPU_FATAL("Wrong format!");
  }
  copyCountsToHost(dest, *dev_counts_, false);
};

template <typename T> void BitLineMaker<T>::copyXCountsBo64ToHost(uint64_t *dest) const {
  if (!(format_ == BLMOutputFormat::BO64 || format_ == BLMOutputFormat::UI32BO64)) {
    RPU_FATAL("Wrong format!");
  }
  copyCountsToHost(dest, *dev_counts_bo64_, true);
};

template <typename T> void BitLineMaker<T>::copyDCountsBo64ToHost(uint64_t *dest) const {
  if (!(format_ == BLMOutputFormat::BO64 || format_ == BLMOutputFormat::UI32BO64)) {
    RPU_FATAL("Wrong format!");
  }
  copyCountsToHost(dest, *dev_counts_bo64_, false);
};

template <typename T>
void BitLineMaker<T>::initializeBLBuffers(
    int m_batch, int BL, int use_bo64, bool implicit_pulses, int bo64_nB) {

  buffer_m_batch_ = m_batch;
  buffer_BL_ = BL;
  format_ = getFormat(use_bo64, implicit_pulses);

  if (format_ == BLMOutputFormat::FP) {
    dev_d_ = RPU::make_unique<CudaArray<T>>(context_, d_size_ * m_batch);
    dev_x_ = RPU::make_unique<CudaArray<T>>(context_, x_size_ * m_batch);
    buffer_nB_ = 0;

  } else {
    int nK32 = BL / 32 + 1; // equivalent to ((BL+1) + 31)/32
    if (format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64) {
      dev_counts_ =
          RPU::make_unique<CudaArray<uint32_t>>(context_, (x_size_ + d_size_) * nK32 * m_batch);
    }

    if (format_ == BLMOutputFormat::BO64 || format_ == BLMOutputFormat::UI32BO64) {
      if (nK32 > 1) {
        RPU_INFO("nk32 " << nK32 << ", BL " << BL);
        RPU_FATAL("BL>31 is not supported for BO64");
      }
      buffer_nB_ = bo64_nB > 0 ? bo64_nB : MAX((m_batch * BL + 31) / 32, 1);
      dev_counts_bo64_ =
          RPU::make_unique<CudaArray<uint64_t>>(context_, (x_size_ + d_size_) * buffer_nB_);
    } else {
      buffer_nB_ = 0;
    }
  }

  context_->synchronize();

  DEBUG_OUT("BLM init BL buffers with batch " << m_batch << " and BL " << BL << ".");
}

#define CHOP_WEIGHT_OUTPUT                                                                         \
  if (n_wo > 0 && ((i_batch + batch_start + 1) % cwo_par.every) == 0) {                            \
    int wo_idx;                                                                                    \
    if (cwo_par.use_columns) {                                                                     \
      int wo_val = (val_start + i_wo) % x_size_;                                                   \
      if (i_x == wo_val) {                                                                         \
        if (verbose) {                                                                             \
          std::cout << "|";                                                                        \
        }                                                                                          \
        if (flexible_in_size) {                                                                    \
          wo_idx = i_d + d_size_ * i_wo;                                                           \
        } else {                                                                                   \
          int val_wo = (val_start + i_wo) % x_size_;                                               \
          wo_idx = i_d + d_size_ * (val_wo + i_wo / x_size_ * x_size_);                            \
        }                                                                                          \
        weights_output[wo_idx] = weights[i_d + d_size_ * i_x];                                     \
        if (cwo_par.in_chop_prob > (T)0.0) {                                                       \
          if (!cwo_par.in_chop_random) {                                                           \
            int i_every = (int)ceilf((float)((T)1.0 / cwo_par.in_chop_prob));                      \
            x_chop = (((nwo_counter_start + i_wo) / x_size_) % i_every == 0) ? -x_chop : x_chop;   \
          } else {                                                                                 \
            x_chop = (T)x_probs[i_wo] < cwo_par.in_chop_prob ? -x_chop : x_chop;                   \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      if (wo_val == x_size_ - 1 && cwo_par.out_chop_prob > (T)0.0) {                               \
        d_chop = (T)d_probs[i_d + i_wo * d_size_] < cwo_par.out_chop_prob ? -d_chop : d_chop;      \
      }                                                                                            \
    } else {                                                                                       \
      int wo_val = (val_start + i_wo) % d_size_;                                                   \
      if (i_d == wo_val) {                                                                         \
        if (verbose) {                                                                             \
          std::cout << "|";                                                                        \
        }                                                                                          \
        if (flexible_in_size) {                                                                    \
          wo_idx = i_wo + n_wo * i_x;                                                              \
        } else {                                                                                   \
          int val_wo = (val_start + i_wo) % d_size_;                                               \
          wo_idx = val_wo + d_size_ * i_x + i_wo / d_size_ * d_size_ * x_size_;                    \
        }                                                                                          \
        weights_output[wo_idx] = weights[i_d + d_size_ * i_x];                                     \
        if (cwo_par.in_chop_prob > (T)0.0) {                                                       \
          if (!cwo_par.in_chop_random) {                                                           \
            int i_every = (int)ceilf((float)((T)1.0 / cwo_par.in_chop_prob));                      \
            d_chop = (((nwo_counter_start + i_wo) / d_size_) % i_every == 0) ? -d_chop : d_chop;   \
          } else {                                                                                 \
            d_chop = (T)d_probs[i_wo] < cwo_par.in_chop_prob ? -d_chop : d_chop;                   \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      if (wo_val == d_size_ - 1 && cwo_par.out_chop_prob > (T)0.0) {                               \
        x_chop = (T)x_probs[i_x + i_wo * x_size_] < cwo_par.out_chop_prob ? -x_chop : x_chop;      \
      }                                                                                            \
    }                                                                                              \
    i_wo++;                                                                                        \
  }

/*This computes the full update compuation on CPU for debug purposes
  on the generated counts (makeCounts should be already called). It
  assumes a simple ConstantStep model with dw_min=1 without
  bounds */
template <typename T>
void BitLineMaker<T>::getAccCountsDebug(
    ChoppedWeightOutput<T> *cwo,
    std::vector<T> &weights,
    std::vector<T> &weights_output,
    std::vector<T> &weights_batch,
    const PulsedUpdateMetaParameter<T> &up,
    T dw_min,
    bool flexible_in_size,
    bool verbose) {

  // weights in col (!) major.

  weights.resize(x_size_ * d_size_, 0);
  weights_output.resize(0);
  weights_batch.resize(x_size_ * d_size_ * current_m_batch_, 0);
  int batch_start = 0;
  int val_start = 0;
  int n_wo = 0;
  uint64_t nwo_counter_start = 0;
  std::vector<chop_t> x_chopper(x_size_, 1);
  std::vector<chop_t> d_chopper(d_size_, 1);

  std::vector<float> x_probs;
  std::vector<float> d_probs;
  ChoppedWeightOutputParameter<T> cwo_par;

  if (cwo) {
    batch_start = cwo->getBatchStart();
    val_start = cwo->getValStart();
    n_wo = cwo->getNumWeightOutputs();
    nwo_counter_start = cwo->getNWOCounter() - n_wo;

    cwo_par = cwo->getPar();
    cwo->setFlexibleInSize(flexible_in_size);

    if (n_wo > 0) {
      if (cwo_par.use_columns) {
        if (cwo->getXSwitchingProbData() != nullptr) {
          CudaArray<float> tmp_x(context_, n_wo);
          tmp_x.assignFromDevice(cwo->getXSwitchingProbData());
          tmp_x.synchronize();
          tmp_x.copyTo(x_probs);
        }
        if (cwo->getDSwitchingProbData() != nullptr) {
          CudaArray<float> tmp_d(context_, d_size_ * n_wo);
          tmp_d.assignFromDevice(cwo->getDSwitchingProbData());
          tmp_d.synchronize();
          tmp_d.copyTo(d_probs);
        }
      } else {
        if (cwo->getXSwitchingProbData() != nullptr) {
          CudaArray<float> tmp_x(context_, x_size_ * n_wo);
          tmp_x.assignFromDevice(cwo->getXSwitchingProbData());
          tmp_x.synchronize();
          tmp_x.copyTo(x_probs);
        }
        if (cwo->getDSwitchingProbData() != nullptr) {
          CudaArray<float> tmp_d(context_, n_wo);
          tmp_d.assignFromDevice(cwo->getDSwitchingProbData());
          tmp_d.synchronize();
          tmp_d.copyTo(d_probs);
        }
      }
    }

    CudaArray<chop_t> tmp_c(context_, x_size_);
    tmp_c.assignFromDevice(cwo->getXChopperInData());
    tmp_c.synchronize();
    tmp_c.copyTo(x_chopper);

    CudaArray<chop_t> tmp_e(context_, d_size_);
    tmp_e.assignFromDevice(cwo->getDChopperInData());
    tmp_e.synchronize();
    tmp_e.copyTo(d_chopper);

    weights_output.resize(cwo->getWODataSize());
    std::fill(weights_output.begin(), weights_output.end(), std::numeric_limits<T>::max());
  }

  switch (format_) {
  case BLMOutputFormat::FP: {
    RPU_NOT_IMPLEMENTED;
  }
  case BLMOutputFormat::UI32: {

    std::vector<uint32_t> tmp_x;
    std::vector<uint32_t> tmp_d;

    splitCountsToHost(tmp_x, tmp_d, *dev_counts_);

    int nK32 = getNK32Current();

    auto getIdx = [this, nK32](int size, int i, int i_nk, int i_batch, int &in_idx) {
      if (current_out_trans_) {
        int batch_aligned = i_batch + current_m_batch_ * i;
        in_idx = batch_aligned / size * nK32 * size + batch_aligned % size + i_nk * size;
      } else {
        in_idx = i + size * i_nk + i_batch * nK32 * size;
      }
    };

    for (int i_x = 0; i_x < x_size_; i_x++) {
      for (int i_d = 0; i_d < d_size_; i_d++) {

        chop_t x_chop = x_chopper[i_x];
        chop_t d_chop = d_chopper[i_d];

        int i_wo = 0;
        if (verbose) {
          std::cout << "X " << i_x << ", D " << i_d << ":\t";
        }

        for (int i_batch = 0; i_batch < current_m_batch_; i_batch++) {

          if (verbose) {
            if (x_chop != d_chop) {
              std::cout << "[-]\t";
            } else {
              std::cout << "[+]\t";
            }
          }

          int out_idx = i_d + d_size_ * i_x + x_size_ * d_size_ * i_batch;
          int n = 0;
          bool sign = false;
          for (int i_nk = 0; i_nk < nK32; i_nk++) {
            int in_idx;
            getIdx(x_size_, i_x, i_nk, i_batch, in_idx);
            uint32_t val_x = tmp_x[in_idx];
            getIdx(d_size_, i_d, i_nk, i_batch, in_idx);
            uint32_t val_d = tmp_d[in_idx];

            uint32_t combined = val_d & val_x;

            if (i_nk == 0) {
              std::bitset<32> b(combined >> 1);
              n = b.count();
              sign = ((val_d & 0x1) ^ (val_x & 0x1)) > 0;
              n = sign ? -n : n;
            } else {
              std::bitset<32> b(combined);
              int m = b.count();
              n = sign ? n - m : n + m;
            }
          }
          n = x_chop != d_chop ? -n : n;
          T dw = -dw_min * (T)n;
          weights_batch[out_idx] = dw;
          weights[i_d + d_size_ * i_x] += dw;
          if (verbose) {
            std::cout << dw << "\t";
          }

          CHOP_WEIGHT_OUTPUT;
        }
        if (verbose) {
          if (x_chop != d_chop) {
            std::cout << "[-]\t";
          } else {
            std::cout << "[+]\t";
          }
          std::cout << std::endl;
        }
      }
    }
    break;
  }
  case BLMOutputFormat::UI32BO64:
  case BLMOutputFormat::BO64: {

    std::vector<uint64_t> x_counts;
    std::vector<uint64_t> d_counts;

    std::vector<uint32_t> x_counts_32;
    std::vector<uint32_t> d_counts_32;

    if (format_ == BLMOutputFormat::UI32BO64) {
      splitCountsToHost(x_counts_32, d_counts_32, *dev_counts_);
    }

    splitCountsToHost(x_counts, d_counts, *dev_counts_bo64_);
    std::vector<kagg_t> Kc_values(current_m_batch_ + 1);

    if (current_ublm_) {
      CudaArray<kagg_t> tmp_kc(context_, current_m_batch_ + 1);
      tmp_kc.assignFromDevice(umh_->getKcValueData());
      tmp_kc.copyTo(Kc_values);
    } else {
      for (int i = 0; i < current_m_batch_ + 1; i++) {
        Kc_values[i] = i * current_BL_;
      }
    }

    auto readVal = [this](
                       uint32_t &n, bool &sign, uint64_t val, uint64_t val_next, int pos_start,
                       int pos_end) {
      sign = ((val >> (32 + pos_start)) & 0x1) > 0;
      int s = 0;
      for (int k = pos_start; k <= MIN(pos_end, 31); k++) {
        uint32_t bit = (val >> k) & 0x1;
        n |= bit << s++;

        bool sign_2 = ((val >> (32 + k)) & 0x1) > 0;
        if (sign_2 != sign) {
          RPU_FATAL("B064 format is corrupted!");
        }
      }
      if (pos_end > 31) {
        // it is BL<=32
        for (int k = 0; k <= (pos_end % 32); k++) {
          uint32_t bit = (val_next >> k) & 0x1;
          n |= bit << s++;

          bool sign_2 = ((val_next >> (32 + k)) & 0x1) > 0;
          if (sign_2 != sign) {
            RPU_FATAL("B064 format is corrupted in next val!");
          }
        }
      }
    };

    // only out_trans, nK32=1
    int nB = (Kc_values[current_m_batch_] + 31) >> 5;
    for (int i_x = 0; i_x < x_size_; i_x++) {
      for (int i_d = 0; i_d < d_size_; i_d++) {

        if (verbose) {
          std::cout << "X " << i_x << ", D " << i_d << ":\t";
        }

        chop_t x_chop = x_chopper[i_x];
        chop_t d_chop = d_chopper[i_d];

        int i_wo = 0;
        for (int i_batch = 0; i_batch < current_m_batch_; i_batch++) {

          if (verbose) {
            if (x_chop != d_chop) {
              std::cout << "[-]\t";
            } else {
              std::cout << "[+]\t";
            }
          }

          int out_idx = i_d + d_size_ * i_x + x_size_ * d_size_ * i_batch;
          int iB = Kc_values[i_batch] >> 5;
          int iB_end = (Kc_values[i_batch + 1] - 1) >> 5;

          int pos_start = Kc_values[i_batch] % 32;
          int pos_end = (Kc_values[i_batch + 1] - 1) % 32;

          if (iB != iB_end) {
            pos_end += 32;
          }
          uint32_t n_x = 0;
          bool sign_x = false;
          uint64_t x_val = x_counts[iB + nB * i_x];
          uint64_t x_val_next = x_counts[MIN(iB + 1, nB - 1) + nB * i_x];
          readVal(n_x, sign_x, x_val, x_val_next, pos_start, pos_end);

          uint32_t n_d = 0;
          bool sign_d = false;
          uint64_t d_val = d_counts[iB + nB * i_d];
          uint64_t d_val_next = d_counts[MIN(iB + 1, nB - 1) + nB * i_d];
          readVal(n_d, sign_d, d_val, d_val_next, pos_start, pos_end);

          std::bitset<32> b(n_x & n_d);
          int n = b.count();
          n = (sign_x != sign_d) ? -n : n;
          n = (x_chop != d_chop) ? -n : n;
          T dw = -dw_min * (T)n;
          weights_batch[out_idx] = dw;
          weights[i_d + d_size_ * i_x] += dw;

          if (format_ == BLMOutputFormat::UI32BO64) {
            uint32_t x32 = x_counts_32[i_x * current_m_batch_ + i_batch];
            uint32_t d32 = d_counts_32[i_d * current_m_batch_ + i_batch];

            std::bitset<32> b_ref((x32 >> 1) & (d32 >> 1));
            int n_ref = b_ref.count();
            n_ref = ((((x32 & 0x1) ^ (d32 & 0x1)) > 0) != (x_chop != d_chop)) ? -n_ref : n_ref;

            if (n_ref != n) {
              std::bitset<32> bx(x32 >> 1);
              std::bitset<32> bd(d32 >> 1);
              std::bitset<32> bnx(n_x);
              std::bitset<32> bnd(n_d);
              std::cout << std::endl;
              std::cout << "x32: " << bx << std::endl;
              std::cout << "d32: " << bd << std::endl;
              std::cout << "n_x: " << bnx << std::endl;
              std::cout << "n_d: " << bnd << std::endl;

              std::cout << "n_ref " << n_ref << " versus " << n << std::endl;
              RPU_FATAL("Something's is wrong with BO64");
            }
          }

          CHOP_WEIGHT_OUTPUT;
        }

        if (verbose) {
          if (x_chop != d_chop) {
            std::cout << "[-]\t";
          } else {
            std::cout << "[+]\t";
          }
          std::cout << std::endl;
        }
      }
    }
    break;
  }
  }
}
#undef CHOP_WEIGHT_OUTPUT

template <typename T> void BitLineMaker<T>::getCountsDebug(uint32_t *x_counts, uint32_t *d_counts) {

  if (!(format_ == BLMOutputFormat::UI32 || format_ == BLMOutputFormat::UI32BO64)) {
    RPU_FATAL("Wrong format output requested!");
  }

  std::vector<uint32_t> x_counts_32, d_counts_32;
  splitCountsToHost(x_counts_32, d_counts_32, *dev_counts_);

  const int nK32 = getNK32Current();
  const int m_batch = current_m_batch_;

  auto copy = [this, nK32, m_batch](uint32_t *dest, const std::vector<uint32_t> &counts, int size) {
    for (int i_batch = 0; i_batch < m_batch; i_batch++) {
      for (int k = 0; k < nK32; k++) {
        for (int i = 0; i < size; i++) {
          int dest_idx = i + size * (k + i_batch * nK32);
          int idx = dest_idx;
          if (current_out_trans_) {
            int trans_idx = i_batch + i * m_batch;
            idx = trans_idx % size + size * (k + trans_idx / size * nK32);
          }
          dest[dest_idx] = counts[idx];
        }
      }
    }
  };
  copy(x_counts, x_counts_32, x_size_);
  copy(d_counts, d_counts_32, d_size_);
}

template <typename T> void BitLineMaker<T>::getFPCounts(T *x_counts, T *d_counts) {

  if (format_ != BLMOutputFormat::FP) {
    RPU_FATAL("Wrong format output requested!");
  }

  dev_x_->copyTo(x_counts);
  dev_d_->copyTo(d_counts);
}

template <typename T> void BitLineMaker<T>::getAbsMax(T &m_x, T &m_d) const {
  if (!current_um_ || !umh_) {
    RPU_FATAL("AbsMax needs update management to be turned on.");
  }
  umh_->getAbsMax(m_x, m_d, current_m_batch_);
}
template <typename T> void BitLineMaker<T>::getAverageAbsMax(T &m_x, T &m_d) const {
  if (!current_um_ || !umh_) {
    RPU_FATAL("AverageAbsMax needs update management to be turned on.");
  }
  umh_->getAverageAbsMax(m_x, m_d, current_m_batch_);
}

template <typename T>
void BitLineMaker<T>::copySumAbsMaxToHost(CudaHostValues<T> &host_values) const {
  if (!current_um_ || !umh_) {
    RPU_FATAL("SumAbsMax needs update management to be turned on.");
  }
  umh_->copySumAbsMaxToHost(host_values, current_m_batch_);
}

template <typename T>
void BitLineMaker<T>::copyDNozToHost(CudaHostValues<uint32_t> &host_values) const {
  if (!current_d_sparsity_) {
    RPU_FATAL("The number of non-zeros needs 'd_sparsity' to be turned on.");
  }
  host_values.copyFromDevice(dev_d_noz_->getData(), 1);
}

template <typename T> T BitLineMaker<T>::getAverageDSparsity() const {
  if (!current_d_sparsity_) {
    RPU_FATAL("Average D sparsity needs 'd_sparsity' to be turned on.");
  }
  uint32_t d_noz;
  dev_d_noz_->copyTo(&d_noz);
  return (T)d_noz / (T)(current_m_batch_ * d_size_);
}

template <typename T> void BitLineMaker<T>::getAverageLogAbsMax(T &m_x, T &m_d) const {
  if (!current_um_ || !umh_) {
    RPU_FATAL("AverageLogAbsMax needs update management to be turned on.");
  }
  umh_->getAverageLogAbsMax(m_x, m_d, current_m_batch_);
}

template <typename T>
template <typename XInputIteratorT, typename DInputIteratorT>
void BitLineMaker<T>::makeCounts(
    XInputIteratorT x_in,
    DInputIteratorT d_in,
    const PulsedUpdateMetaParameter<T> &up,
    const T weight_granularity,
    const T lr,
    const int m_batch,
    const bool x_trans,
    const bool d_trans,
    const bool out_trans,
    const int use_bo64,
    const bool implicit_pulses,
    const bool one_hot_kernel,
    const int wo_batch_start,
    const int wo_every) {
  // use_bo64==1 : direct bo64
  // use_bo64==2 : translate into bo64

  // just a double-check. In principle input implicit_pulses could
  // be omitted. However, it is a safe-guard to make sure the kpars
  // settings are correct.
  if (up.needsImplicitPulses() != implicit_pulses) {
    RPU_FATAL("mixed up implicit pulses settings");
  }

  current_m_batch_ = m_batch;
  current_out_trans_ = out_trans;
  current_ublm_ = up.update_bl_management;
  current_um_ = up.update_management;
  current_lr_ = lr; // save for rpu device if needed
  current_d_sparsity_ = up.d_sparsity;
  current_x_one_hot_start_ = EyeIterHelper<T, XInputIteratorT>::isFastEye(x_in, x_size_, x_trans)
                                 ? EyeIterHelper<T, XInputIteratorT>::getStartOffset(x_in)
                                 : -1;
  current_d_one_hot_start_ = EyeIterHelper<T, DInputIteratorT>::isFastEye(d_in, d_size_, d_trans)
                                 ? EyeIterHelper<T, DInputIteratorT>::getStartOffset(d_in)
                                 : -1;

  // Note: this is called even in case of LR=0 otherwise some memory
  // values will not get allocated correctly. Could mamke better
  // short-cut to avoid i, however, lr=0 is not a common use case
  // anyway

  bool um_if = current_um_ || current_ublm_;
  bool use_umh = um_if || use_bo64 > 0;

  uint32_t *dev_d_noz = nullptr;
  if (current_d_sparsity_) {
    if (dev_d_noz_ == nullptr) {
      dev_d_noz_ = RPU::make_unique<CudaArray<uint32_t>>(context_, 1);
      context_->synchronize();
    }
    if (!um_if) {
      dev_d_noz_->setConst(0); // needs to be zero. Otherwise done in computeKandScaleValues
    }
    dev_d_noz = dev_d_noz_->getData();
  }

  T A = 0;
  T B = 0;
  up.calculateBlAB(current_BL_, A, B, lr, weight_granularity); // will update current_BL

  bool sr = up.sto_round;
  T res = up.res;

  cudaStream_t s = this->context_->getStream();

  const bool format_changed = format_ != getFormat(use_bo64, implicit_pulses);
  const int req_nB = (use_bo64 > 0) ? MAX((m_batch * current_BL_ + 31) / 32, 1) : 0;
  if (format_changed || (buffer_BL_ / 32 < current_BL_ / 32) || (buffer_m_batch_ < m_batch) ||
      ((use_bo64 > 0) && (buffer_nB_ < req_nB))) {
    const int alloc_m_batch = format_changed ? m_batch : MAX(buffer_m_batch_, m_batch);
    const int alloc_BL = format_changed ? current_BL_ : MAX(buffer_BL_, current_BL_);
    const int alloc_nB = format_changed ? req_nB : MAX(buffer_nB_, req_nB);
    initializeBLBuffers(alloc_m_batch, alloc_BL, use_bo64, implicit_pulses, alloc_nB);
  }

  if ((use_bo64 > 0) && !out_trans) {
    RPU_FATAL("out_trans=false not supported for BO64");
  }
  T *x_sprob_values = nullptr;
  T *d_sprob_values = nullptr;
  int *K_values = nullptr;

  if (use_umh) {
    if (umh_ == nullptr) {
      umh_ = RPU::make_unique<UpdateManagementHelper<T>>(context_, x_size_, d_size_);
    }
    if (um_if) {
      const int eff_wo_every = (use_bo64 > 0 && current_ublm_) ? wo_every : 0;
      const bool need_kc_and_sum = (use_bo64 > 0) || !one_hot_kernel;
      umh_->computeKandScaleValues(
          x_in, d_in, weight_granularity, lr, current_um_, current_ublm_, m_batch, x_trans, d_trans,
          current_BL_, up.um_reg_scale, up.um_grad_scale, B, A, dev_d_noz, wo_batch_start,
          eff_wo_every, need_kc_and_sum);

      x_sprob_values = umh_->getXSprobData();
      d_sprob_values = umh_->getDSprobData();
      K_values = umh_->getKValueData();

      if (use_bo64 > 0) {
        // needed by BO64 / CWO
        umh_->computeKc(m_batch);
      }
    }
  }

  // ------- generate the requested bit lines

  switch (up.pulse_type) {

  case PulseType::DeterministicImplicit: {
    // we do not actually generate bitlines here but discretize and
    // scale x and d according to the current_um_

    // we first scale x and d explicitely (to simulate the selection
    // of the bit line from memory) and then multiply. Multplication
    // is done in the update kernel directly.

    // Note that we here also multiply with BL already (after the
    // discritezation) so that counts are simply generated by
    //
    // x_val = blm->getXData(); d_val = blm->getDData();
    //
    // n = floor(x_val*d_val + 0.4999);
    //
    // sign is seperately taken into account so that floor does the
    // right thing.

    if (format_ != BLMOutputFormat::FP) {
      RPU_FATAL("Expects to be in float mode!");
    }

    int m = (d_size_ + x_size_) * m_batch;
    int nblocks = context_->getNBlocks(m, nthreads_);
    nblocks = MAX(MIN(max_block_count_, nblocks), 2);

    RPU_BLM_SWITCH_TRANS_TEMPLATE_UM(
        x_trans, d_trans, out_trans, current_um_, current_ublm_, kernelUpdateGetCountsBatchImplicit,
        (x_in, x_size_, B, up.x_res_implicit, dev_x_->getData(), d_in, d_size_, A,
         up.d_res_implicit, dev_d_->getData(), dev_d_noz, current_BL_ + 1, m_batch, x_sprob_values,
         d_sprob_values, K_values));

  } break;

  case PulseType::StochasticCompressed: {
    // here we generate stochastic bitlines. These are either in 64
    // bit format (32 bits for sign and 32 bits for data) or
    // standard 32 bit format. In the latter case the first bit is
    // the sign bit, which iis the same for the whole word. Longer
    // bitlines can be accomodated by adding words (nK32>1; only in
    // 32-bit case).

    if (format_ == BLMOutputFormat::FP) {
      RPU_FATAL("Expects to be NOT in floating point mode!");
    }

    // always use the simple loop: fastest in any case, and the only kernel that
    // supports update management and direct bo64
    const int x_eye_start = current_x_one_hot_start_;
    const int d_eye_start = (dev_d_noz == nullptr) ? current_d_one_hot_start_ : -1;
    const int x_work = (x_eye_start >= 0) ? m_batch : (x_size_ * m_batch);
    const int d_work = (d_eye_start >= 0) ? m_batch : (d_size_ * m_batch);
    int m = x_work + d_work;
    int nblocks = context_->getNBlocks(m, nthreads_);
    nblocks = MAX(MIN(max_block_count_, nblocks), 2);

    if (use_bo64 == 1) {

      // Only zero the active BO64 slice (at most req_nB words per x/d element).
      if (req_nB >= buffer_nB_) {
        CUDA_CALL(cudaMemsetAsync(
            dev_counts_bo64_->getData(), 0, (size_t)dev_counts_bo64_->getSize() * sizeof(uint64_t),
            s));
      } else {
        CUDA_CALL(cudaMemsetAsync(
            getXCountsBo64Data(), 0, (size_t)x_size_ * (size_t)req_nB * sizeof(uint64_t), s));
        CUDA_CALL(cudaMemsetAsync(
            getDCountsBo64Data(), 0, (size_t)d_size_ * (size_t)req_nB * sizeof(uint64_t), s));
      }

      kagg_t *Kc_values = nullptr;
      kagg_t *Kn = nullptr;
      if (current_ublm_) {
        Kc_values = umh_->getKcValueData();
        Kn = umh_->getKnData(current_ublm_, m_batch);
      }
      auto *random_states = context_->getRandomStates(nthreads_ * nblocks);
      RPU_BLM_SWITCH_TRANS_TEMPLATE_UM(
          x_trans, d_trans, out_trans, current_um_, current_ublm_,
          kernelUpdateGetCountsBatch_SimpleLoop2,
          (x_in, x_size_, B, getXCountsBo64Data(), d_in, d_size_, A, getDCountsBo64Data(),
           dev_d_noz, current_BL_ + 1, m_batch, random_states, res, sr, x_sprob_values,
           d_sprob_values, K_values, Kc_values, Kn, x_eye_start, d_eye_start));
    } else {

      // Dense UI32 writes every output slot (including zeros). Only off-hot entries of one-hot
      // inputs need pre-zeroing when a non-one-hot consumer may read them.
      if (!one_hot_kernel && (x_eye_start >= 0 || d_eye_start >= 0)) {
        const size_t nK32 = (size_t)(current_BL_ / 32 + 1);
        if (x_eye_start >= 0) {
          CUDA_CALL(cudaMemsetAsync(
              getXCountsData(), 0, (size_t)x_size_ * nK32 * (size_t)m_batch * sizeof(uint32_t), s));
        }
        if (d_eye_start >= 0) {
          CUDA_CALL(cudaMemsetAsync(
              getDCountsData(), 0, (size_t)d_size_ * nK32 * (size_t)m_batch * sizeof(uint32_t), s));
        }
      }

      RPU_BLM_SWITCH_TRANS_TEMPLATE_UM(
          x_trans, d_trans, out_trans, current_um_, current_ublm_,
          kernelUpdateGetCountsBatch_SimpleLoop2,
          (x_in, x_size_, B, getXCountsData(), d_in, d_size_, A, getDCountsData(), dev_d_noz,
           current_BL_ + 1, m_batch, context_->getRandomStates(nthreads_ * nblocks), res, sr,
           x_sprob_values, d_sprob_values, K_values, nullptr, nullptr, x_eye_start, d_eye_start));
    }

    // translate to BO64 if necessary
    if (use_bo64 > 1) {
      umh_->translateTransToBatchOrder64(
          getXCountsBo64Data(), getDCountsBo64Data(), getXCountsData(), getDCountsData(), m_batch,
          current_BL_, current_ublm_);
    }

    // TODO: check this debug code
    // DEBUG_CALL(context_->synchronizeDevice(); CudaArray<T> dev_x(context_, x_size_);
    //            CudaArray<T> dev_d(context_, d_size_);
    //            RPU::math::copyWithIterator(context_, dev_x.getData(), x_in, x_size_);
    //            RPU::math::copyWithIterator(context_, dev_d.getData(), d_in, d_size_);
    //            context_->synchronizeDevice(); test_helper::checkCounts(
    //                dev_x.getData(), x_size_, dev_d.getData(), d_size_, current_BL_, A, B,
    //                getXCountsData(), getDCountsData());
    //            context_->synchronizeDevice(););
  } break;

  default:
    RPU_FATAL("PulseType not supported by BitLineMaker");
  }
};

template <typename T>
void BitLineMaker<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  // does not handle the counts.. assumimg that BLM will be called for each sample / batch
  // does not handle umh
}

template <typename T>
void BitLineMaker<T>::loadExtra(const RPU::state_t &extra, const std::string prefix, bool strict) {}

#if RPU_BLM_PART == 0
template class BitLineMaker<float>;
#ifdef RPU_USE_DOUBLE
template class BitLineMaker<double>;
#endif
#ifdef RPU_USE_FP16
template class BitLineMaker<half_t>;
#endif
#endif

#define RPU_BLM_ITER_TEMPLATE(NUM_T, XITERT, DITERT)                                               \
  template void BitLineMaker<NUM_T>::makeCounts(                                                   \
      XITERT, DITERT, const PulsedUpdateMetaParameter<NUM_T> &, const NUM_T, const NUM_T,          \
      const int, const bool, const bool, const bool, const int, const bool, const bool, const int, \
      const int);

#define TRANS(TRANS_VALUE, NUM_T) TRANS_VALUE, NUM_T

// Instantiations of each part, for one number type.
#if RPU_BLM_PART == 0
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(NUM_T, const NUM_T *, const NUM_T *);                                      \
  RPU_BLM_ITER_TEMPLATE(NUM_T, const NUM_T *, PermuterTransInputIterator<NUM_T>);
#elif RPU_BLM_PART == 1
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(NUM_T, NUM_T *, NUM_T *);                                                  \
  RPU_BLM_ITER_TEMPLATE(NUM_T, const NUM_T *, SliceInputIterator<TRANS(true, NUM_T)>);
#elif RPU_BLM_PART == 2
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(NUM_T, IndexReaderInputIterator<NUM_T>, const NUM_T *);                    \
  RPU_BLM_ITER_TEMPLATE(NUM_T, const NUM_T *, SliceInputIterator<TRANS(false, NUM_T)>);
#elif RPU_BLM_PART == 3
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(NUM_T, IndexReaderTransInputIterator<NUM_T>, const NUM_T *);               \
  RPU_BLM_ITER_TEMPLATE(NUM_T, IndexReaderSliceInputIterator<TRANS(true, NUM_T)>, const NUM_T *);
#elif RPU_BLM_PART == 4
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(                                                                           \
      NUM_T, IndexReaderTransInputIterator<NUM_T>, PermuterTransInputIterator<NUM_T>);             \
  RPU_BLM_ITER_TEMPLATE(NUM_T, IndexReaderSliceInputIterator<TRANS(false, NUM_T)>, const NUM_T *);
#elif RPU_BLM_PART == 5
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(                                                                           \
      NUM_T, IndexReaderSliceInputIterator<TRANS(true, NUM_T)>,                                    \
      SliceInputIterator<TRANS(true, NUM_T)>);                                                     \
  RPU_BLM_ITER_TEMPLATE(NUM_T, EyeInputIterator<NUM_T>, const NUM_T *);
#elif RPU_BLM_PART == 6
#define RPU_BLM_INSTANTIATE_PART(NUM_T)                                                            \
  RPU_BLM_ITER_TEMPLATE(                                                                           \
      NUM_T, IndexReaderSliceInputIterator<TRANS(false, NUM_T)>,                                   \
      SliceInputIterator<TRANS(false, NUM_T)>);                                                    \
  RPU_BLM_ITER_TEMPLATE(NUM_T, const NUM_T *, EyeInputIterator<NUM_T>);
#endif

RPU_BLM_INSTANTIATE_PART(float)
#ifdef RPU_USE_DOUBLE
RPU_BLM_INSTANTIATE_PART(double)
#endif
#ifdef RPU_USE_FP16
RPU_BLM_INSTANTIATE_PART(half_t)
#endif

#undef RPU_BLM_INSTANTIATE_PART
#undef TRANS
#undef RPU_BLM_ITER_TEMPLATE

#undef RPU_BLM_SWITCH_TRANS_TEMPLATE
#undef RPU_BLM_SWITCH_TRANS_TEMPLATE_UM
#undef LASTK32MASK
#undef RPU_BLM_DEFINE_NK32
#undef RPU_BLM_DEFINE_NK32_BATCH
#undef COMMA
#undef RPU_BLM_DEBUG_INIT
#undef RPU_BLM_DEBUG_FINISH
#undef RPU_BLM_DEBUG_BATCH_INIT
#undef RPU_BLM_DEBUG_BATCH_FINISH
#undef DISCRETIZE_VALUE_STOCH_DEFINITIONS
#undef DISCRETIZE_VALUE_STOCH
#undef DISCRETIZE_VALUE_STOCH_LAZY
#undef DISCRETIZE_VALUE
#undef GET_COUNTS_INNER_LOOP
#undef GET_COUNTS_LOOP
#undef GET_COUNTS_LOOP_BATCH
#undef GET_COUNTS_SIMPLE_LOOP_BATCH
#undef RPU_BLM_BLOCKS_PER_SM
#undef RPU_BLM_DEBUG_DEFINE_K_BATCH
#undef RPU_BLM_DEBUG_DEFINE_K_NO_STOROUND
#undef RPU_BLM_DEBUG_DEFINE_K
} // namespace RPU
