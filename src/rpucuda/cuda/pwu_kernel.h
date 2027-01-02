/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_fp16_util.h"
#include "cuda_math_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <type_traits>

namespace RPU {

/*********************************************************************************/
/* kernel update W */
/*********************************************************************************/

__device__ __forceinline__ bool testBit(uint32_t mask, int bit) {
  return (mask & (((uint32_t)1) << bit)) > 0;
}

// some helper templates
template <bool trans>
__device__ __forceinline__ int
getIdxToLoad(int batch_index, int count_index, int sz, int m_batch, int count_offset);

/*getNfromCount the "loading" functions from the two bitlines. 2
 versions for the two formats: 32 bit (first bit sign bit) or 64
 bit, where higher value BYTE word conatins all the signs.

 The non-trans count ordering is (k: nK32, x: x_size, b: m_batch)
   x  0 1 2 0 1 2 0 1 2 0 1 2
   k  0 0 0 1 1 1 0 0 0 1 1 1
   b  0 0 0 0 0 0 1 1 1 1 1 1

 The trans version is (second k is always + x_size ):
   x  0 0 1 0 0 1 1 2 2 1 2 2
   k  0 0 0 1 1 1 0 0 0 1 1 1
   b  0 1 0 0 1 0 1 0 1 1 0 1


 This formats are chosen by the type count_t which is either uint32 or uint64

 one_sided is either -1,0,1. If -1,1 only negative or positive
 values are loaded other bits discarded. Note that in the case of -1
 the negative sign is also reversed to positive so that positve
 steps are taken on the device. In case of 0 both negative and
 positive steps are kept and performed on the weights.
*/
template <int one_sided, typename count_t>
__device__ __forceinline__ void getNfromCount(
    uint32_t &n,
    uint32_t &negative,
    bool &mixed,
    count_t *x_ptr,
    count_t *d_ptr,
    int nK32,
    int shared_x_offset,
    int shared_d_offset,
    bool enforce_mixed = false); // enforces mixed if possible in the format (only U64)

template <>
__device__ __forceinline__ int
getIdxToLoad<true>(int batch_index, int count_index, int sz, int m_batch, int count_offset) {
  // batch first order: when nK32 == 1 (count_offset == sz), skip integer div/mod
  int batch_idx_aligned = batch_index + count_index * m_batch;
  if (count_offset == sz) {
    return batch_idx_aligned;
  }
  return (batch_idx_aligned / sz) * count_offset + (batch_idx_aligned % sz);
}

template <typename count_t>
__device__ __forceinline__ bool isCountZero(const count_t *ptr, int nK32) {
  UNUSED(nK32);
  return (*ptr) == (count_t)0;
}

template <> __device__ __forceinline__ bool isCountZero<uint32_t>(const uint32_t *ptr, int nK32) {
  return (nK32 == 1) && (((*ptr) >> 1) == 0u);
}

template <> __device__ __forceinline__ bool isCountZero<uint64_t>(const uint64_t *ptr, int nK32) {
  UNUSED(nK32);
  return ((uint32_t)(*ptr)) == 0u;
}

template <typename T> __device__ __forceinline__ T clampBound(T w, T wmin, T wmax) {
  w = (w > wmax) ? wmax : w;
  w = (w < wmin) ? wmin : w;
  return w;
}

template <> __device__ __forceinline__ float clampBound<float>(float w, float wmin, float wmax) {
  return fminf(fmaxf(w, wmin), wmax);
}

template <>
__device__ __forceinline__ int
getIdxToLoad<false>(int batch_index, int count_index, int sz, int m_batch, int count_offset) {
  return count_index + batch_index * count_offset;
}

#define COMMA ,
#define DEFINE_GETNFROMCOUNT32(ONE_SIDED, OS_ADD)                                                  \
  template <>                                                                                      \
  __device__ __forceinline__ void getNfromCount<ONE_SIDED COMMA uint32_t>(                         \
      uint32_t & n, uint32_t & negative, bool &mixed, uint32_t *x_ptr, uint32_t *d_ptr, int nK32,  \
      int shared_x_offset, int shared_d_offset, bool enforce_mixed) {                              \
    uint32_t x = *x_ptr;                                                                           \
    uint32_t d = *d_ptr;                                                                           \
                                                                                                   \
    /* never mixed pos/neg within one read in this format*/                                        \
    mixed = false;                                                                                 \
    negative = ((x & 1) ^ (d & 1));                                                                \
                                                                                                   \
    OS_ADD                                                                                         \
                                                                                                   \
    uint32_t x_and_d = x & d;                                                                      \
    n = __popc(x_and_d);                                                                           \
    n -= ((x_and_d) & 1);                                                                          \
                                                                                                   \
    if (nK32 > 1) {                                                                                \
      int i_d = 0;                                                                                 \
      int i_x = 0;                                                                                 \
      for (int i = 0; i < (nK32 - 1); i++) {                                                       \
        i_x += shared_x_offset;                                                                    \
        i_d += shared_d_offset;                                                                    \
        x = *(x_ptr + i_x);                                                                        \
        d = *(d_ptr + i_d);                                                                        \
        n += __popc(x & d);                                                                        \
      }                                                                                            \
    }                                                                                              \
  }

DEFINE_GETNFROMCOUNT32(0, );
DEFINE_GETNFROMCOUNT32(
    -1,
    if (negative) {
      n = 0;
      return;
    } else { negative = 1; });
DEFINE_GETNFROMCOUNT32(
    1, if (!negative) {
      n = 0;
      return;
    });
#undef DEFINE_GETNFROMCOUNT32

#define DEFINE_GETNFROMCOUNTFP(FPTYPE, ONE_SIDED, OS_ADD)                                          \
  template <>                                                                                      \
  __device__ __forceinline__ void getNfromCount<ONE_SIDED COMMA FPTYPE>(                           \
      uint32_t & n, uint32_t & negative, bool &mixed, FPTYPE *x_ptr, FPTYPE *d_ptr, int nK32,      \
      int shared_x_offset, int shared_d_offset, bool enforce_mixed) {                              \
    FPTYPE x = *x_ptr;                                                                             \
    FPTYPE d = *d_ptr;                                                                             \
                                                                                                   \
    /* never mixed pos/neg within one read in this format*/                                        \
    mixed = false;                                                                                 \
    negative = ((x < (FPTYPE)0.0) != (d < (FPTYPE)0.0)) ? 1 : 0;                                   \
    if ((x == (FPTYPE)0.0) || (d == (FPTYPE)0.0)) {                                                \
      n = 0;                                                                                       \
      return;                                                                                      \
    };                                                                                             \
                                                                                                   \
    OS_ADD                                                                                         \
                                                                                                   \
    n = (uint32_t)fabs(RPU_ROUNDFUN(d * x));                                                       \
  }

DEFINE_GETNFROMCOUNTFP(float, 0, );
DEFINE_GETNFROMCOUNTFP(
    float,
    -1,
    if (negative) {
      n = 0;
      return;
    } else { negative = 1; });
DEFINE_GETNFROMCOUNTFP(
    float, 1, if (!negative) {
      n = 0;
      return;
    });

#ifdef RPU_USE_DOUBLE
DEFINE_GETNFROMCOUNTFP(double, 0, );
DEFINE_GETNFROMCOUNTFP(
    double,
    -1,
    if (negative) {
      n = 0;
      return;
    } else { negative = 1; });
DEFINE_GETNFROMCOUNTFP(
    double, 1, if (!negative) {
      n = 0;
      return;
    });
#endif
#ifdef RPU_USE_FP16
DEFINE_GETNFROMCOUNTFP(half_t, 0, );
DEFINE_GETNFROMCOUNTFP(
    half_t,
    -1,
    if (negative) {
      n = 0;
      return;
    } else { negative = 1; });
DEFINE_GETNFROMCOUNTFP(
    half_t, 1, if (!negative) {
      n = 0;
      return;
    });
#endif

#undef DEFINE_GETNFROMCOUNTFP

#define DEFINE_GETNFROMCOUNT64(ONE_SIDED, OS_ADD)                                                  \
  template <>                                                                                      \
  __device__ __forceinline__ void getNfromCount<ONE_SIDED COMMA uint64_t>(                         \
      uint32_t & n, uint32_t & negative, bool &mixed, uint64_t *x_ptr, uint64_t *d_ptr, int nK32,  \
      int shared_x_offset, int shared_d_offset, bool enforce_mixed) {                              \
    /* -- nK32 is ignored (assumed 1). larger K will be in put into the batch order*/              \
    /* -- this is the bit-wise negative version */                                                 \
    /* -- 64 bit : upper bits have negative info*/                                                 \
                                                                                                   \
    uint64_t x = *x_ptr;                                                                           \
    uint64_t d = *d_ptr;                                                                           \
                                                                                                   \
    uint32_t neg = ((uint32_t)(x >> 32)) ^ ((uint32_t)(d >> 32));                                  \
    /* probably overkill, anyway do it explicitly*/                                                \
    uint32_t data = ((uint32_t)(x & (uint64_t)0x00000000ffffffff)) &                               \
                    ((uint32_t)(d & (uint64_t)0x00000000ffffffff));                                \
    /*uint32_t data = ((uint32_t) x) & ((uint32_t)d );*/                                           \
                                                                                                   \
    OS_ADD                                                                                         \
                                                                                                   \
    bool all_negative = (~(neg | ~data)) == 0;                                                     \
    bool all_positive = (~(~neg | ~data)) == 0;                                                    \
                                                                                                   \
    if (!enforce_mixed && (all_negative || all_positive)) {                                        \
      /* in case of all zero data both are true. Do not set negative in this case*/                \
      negative = (all_positive) ? 0 : 1;                                                           \
      n = __popc(data);                                                                            \
      mixed = false;                                                                               \
    } else {                                                                                       \
      /* some mixed pos and negative. Just return the data directly. The delta will be computed    \
       * later*/                                                                                   \
      mixed = true;                                                                                \
      negative = neg;                                                                              \
      n = data;                                                                                    \
    }                                                                                              \
  }

DEFINE_GETNFROMCOUNT64(0, );
DEFINE_GETNFROMCOUNT64(-1, data &= ~neg; neg = ~0;);
DEFINE_GETNFROMCOUNT64(1, data &= neg; neg = ~0;);
#undef DEFINE_GETNFROMCOUNT64
#undef COMMA

// Optional functor hooks (discovered via SFINAE / type traits):
// - prepare(par_4, global_par): pre-compute per-weight values once after parameters are loaded.
// - isActive(): optional per-weight active check evaluated once outside the inner pulse loop
//   (defaults to true; used by PowStep to skip degenerate zero-range weights without branching
//   inside applyOne()).
// - using CanApplyOne = std::integral_constant<bool, ...>: compile-time tag whether applyOne()
//   is all that is needed for a pulse, which is the case without (persistent) write noise. The
//   operator() is then not used for the packed 64-bit counts.
// - enterWeight(w, par_4, par_2, par_1) / getApparentWeight(w, par_2, par_1): hoist per-weight
//   reference add/sub out of the inner pulse loop.
// - applyOne<has_noise>(w, negative, par_4, par_2, global_par, noise_std_dw, stoch_z): fast
//   single-pulse update taking a pre-generated standard normal sample stoch_z.
template <typename T, typename UpdateFunctor>
__device__ __forceinline__ auto
prepareFunctor(UpdateFunctor &up_fun, const param4_t &par_4, const T *global_par, int)
    -> decltype(up_fun.prepare(par_4, global_par)) {
  up_fun.prepare(par_4, global_par);
}
template <typename T, typename UpdateFunctor>
__device__ __forceinline__ void prepareFunctor(UpdateFunctor &, const param4_t &, const T *, long) {
}

template <typename UpdateFunctor>
__device__ __forceinline__ auto isActiveFunctor(const UpdateFunctor &up_fun, int)
    -> decltype(up_fun.isActive()) {
  return up_fun.isActive();
}
template <typename UpdateFunctor>
__device__ __forceinline__ bool isActiveFunctor(const UpdateFunctor &, long) {
  return true;
}

template <typename UpdateFunctor, typename = void> struct FunctorCanApplyOne : std::false_type {};

template <typename UpdateFunctor>
struct FunctorCanApplyOne<UpdateFunctor, std::void_t<typename UpdateFunctor::CanApplyOne>>
    : UpdateFunctor::CanApplyOne {};

template <typename T, typename UpdateFunctor>
__device__ __forceinline__ auto enterWeightFunctor(
    const UpdateFunctor &up_fun,
    T &w,
    const param4_t &par_4,
    const param2_t &par_2,
    const T &par_1,
    int) -> decltype(up_fun.enterWeight(w, par_4, par_2, par_1)) {
  up_fun.enterWeight(w, par_4, par_2, par_1);
}
template <typename T, typename UpdateFunctor>
__device__ __forceinline__ void enterWeightFunctor(
    const UpdateFunctor &, T &, const param4_t &, const param2_t &, const T &, long) {}

template <typename T, typename UpdateFunctor>
__device__ __forceinline__ auto getApparentWeightFunctor(
    const UpdateFunctor &up_fun, T w, const param2_t &par_2, const T &par_1, int)
    -> decltype(up_fun.getApparentWeight(w, par_2, par_1)) {
  return up_fun.getApparentWeight(w, par_2, par_1);
}
template <typename T, typename UpdateFunctor>
__device__ __forceinline__ T
getApparentWeightFunctor(const UpdateFunctor &, T w, const param2_t &, const T &, long) {
  return w;
}

template <bool has_noise, typename T, typename UpdateFunctor>
__device__ __forceinline__ auto applyOneFunctor(
    const UpdateFunctor &up_fun,
    T &w,
    uint32_t negative,
    const param4_t &par_4,
    const param2_t &par_2,
    const T *global_par,
    T noise_std_dw,
    T stoch_z,
    int)
    -> decltype(up_fun.template applyOne<has_noise>(
        w, negative, par_4, par_2, global_par, noise_std_dw, stoch_z)) {
  up_fun.template applyOne<has_noise>(w, negative, par_4, par_2, global_par, noise_std_dw, stoch_z);
}
template <bool has_noise, typename T, typename UpdateFunctor>
__device__ __forceinline__ void applyOneFunctor(
    const UpdateFunctor &,
    T &,
    uint32_t,
    const param4_t &,
    const param2_t &,
    const T *,
    T,
    T,
    long) {}

#define RPU_FUNCTOR_INIT_VARS                                                                      \
  T w = 0;                                                                                         \
  param4_t par_4;                                                                                  \
  param2_t par_2;                                                                                  \
  T par_1 = 0;                                                                                     \
  bool use_par_1 = params_1 != nullptr;                                                            \
  UpdateFunctor up_fun;                                                                            \
  __shared__ T global_par[global_params_count];                                                    \
  if (global_params != nullptr) {                                                                  \
    for (int gidx = threadIdx.x; gidx < global_params_count; gidx += blockDim.x) {                 \
      global_par[gidx] = global_params[gidx];                                                      \
    }                                                                                              \
    __syncthreads();                                                                               \
  }

// Default zero-overhead stored parameter loader (identical PTX to direct loads).
struct StoredParamLoader {
  __device__ __forceinline__ void load(
      const param_t *params,
      const param_t *params_2,
      int idx,
      int /*d_idx*/,
      int /*x_idx*/,
      param4_t &par_4,
      param2_t &par_2) const {
    if (params != nullptr) {
      par_4 = reinterpret_cast<const param4_t *>(params)[idx];
    }
    if (params_2 != nullptr) {
      par_2 = reinterpret_cast<const param2_t *>(params_2)[idx];
    }
  }
};

// Procedural on-the-fly parameter loader (separate kernel instantiation so stored kernels keep
// unchanged register usage and occupancy).
template <typename SynapseParamGen> struct ProceduralParamLoader {
  ProceduralBaseParams base_params;
  SynapseParamGen synapse_gen;

  __device__ __forceinline__ void load(
      const param_t * /*params*/,
      const param_t * /*params_2*/,
      int /*idx*/,
      int d_idx,
      int x_idx,
      param4_t &par_4,
      param2_t &par_2) const {
    float w_min, sd, w_max, su, p2_x, p2_y;
    synapse_gen.generate(base_params, d_idx, x_idx, w_min, sd, w_max, su, p2_x, p2_y);
    par_4.x = (param_t)w_min;
    par_4.y = (param_t)sd;
    par_4.z = (param_t)w_max;
    par_4.w = (param_t)su;
    if constexpr (SynapseParamGen::kHasParam2) {
      par_2.x = (param_t)p2_x;
      par_2.y = (param_t)p2_y;
    }
  }
};

#define RPU_FUNCTOR_LOAD_PARAMS_WITH(LOADER, D_IDX, X_IDX)                                         \
  {                                                                                                \
    w = weights[idx];                                                                              \
    (LOADER).load(params, params_2, idx, (D_IDX), (X_IDX), par_4, par_2);                          \
    if (use_par_1) {                                                                               \
      par_1 = params_1[idx];                                                                       \
    }                                                                                              \
    prepareFunctor(up_fun, par_4, global_par, 0);                                                  \
  }

#define RPU_FUNCTOR_LOAD_PARAMS                                                                    \
  {                                                                                                \
    w = weights[idx];                                                                              \
    if (params != nullptr) {                                                                       \
      par_4 = reinterpret_cast<param4_t *>(params)[idx];                                           \
    }                                                                                              \
    if (params_2 != nullptr) {                                                                     \
      par_2 = reinterpret_cast<param2_t *>(params_2)[idx];                                         \
    }                                                                                              \
    if (use_par_1) {                                                                               \
      par_1 = params_1[idx];                                                                       \
    }                                                                                              \
    prepareFunctor(up_fun, par_4, global_par, 0);                                                  \
  }

// loads the random state if not yet done. Use "has_state" to decide whether it needs to be saved
#define RPU_FUNCTOR_LOAD_STATE                                                                     \
  if (noise_std_dw > (T)0.0 && !has_state) {                                                       \
    local_state.load(random_states, tid);                                                          \
    has_state = true;                                                                              \
  }

/*********************************************************************************/
/* Compact per-thread PRNG & fast normal random numbers for the noise of the pulses

   In default fast mode (without RPU_USE_EXACT_PULSE_NOISE):
   -- Uses a 64-bit PCG32 state (2 registers instead of 12 for curandStateXORWOW), seeded from
      and written back to random_states[tid] at kernel entry/exit.
   -- Uses PTX .ftz approximations for log2 and rsqrt (u >= 0.5/65536 is never subnormal,
      eliminating software subnormal guards).
   -- Provides lockstep fastNormalPair() so BO64 pulse loops generate two normals per Box-Muller
      without per-thread boxmuller_flag warp divergence.

   Compile with RPU_USE_EXACT_PULSE_NOISE to use curandState + curand_normal instead. */
struct PulseRng {
#ifdef RPU_USE_EXACT_PULSE_NOISE
  curandState state;

  __device__ __forceinline__ void load(curandState *states, uint32_t tid) { state = states[tid]; }
  __device__ __forceinline__ void save(curandState *states, uint32_t tid) const {
    states[tid] = state;
  }
#else
  uint64_t state;

  __device__ __forceinline__ void load(curandState *states, uint32_t tid) {
    const uint64_t lo = (uint64_t)states[tid].v[0];
    const uint64_t hi = (uint64_t)states[tid].v[1];
    state = (hi << 32) | lo;
  }
  __device__ __forceinline__ void save(curandState *states, uint32_t tid) const {
    states[tid].v[0] = (uint32_t)state;
    states[tid].v[1] = (uint32_t)(state >> 32);
    states[tid].d += 362437u;
  }
  __device__ __forceinline__ uint32_t next32() {
    uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
  }
#endif
};

#ifndef RPU_USE_EXACT_PULSE_NOISE
__device__ __forceinline__ float fastLg2Ftz(float x) {
  float out;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float fastSqrtFtz(float x) {
  float out;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}
#endif

__device__ __forceinline__ void
fastNormalPair(PulseRng &rng, float &z0, float &z1, bool need_second) {
#ifdef RPU_USE_EXACT_PULSE_NOISE
  z0 = curand_normal(&rng.state);
  if (need_second) {
    z1 = curand_normal(&rng.state);
  }
#else
  const uint32_t bits = rng.next32();
  // use the center of the bins, so that u is never 0, 1, or subnormal (max |z| ~ 4.85)
  const float u = fmaf((float)(bits >> 16), 1.0f / 65536.0f, 0.5f / 65536.0f);
  const float angle =
      fmaf((float)(bits & 0xffffu), 6.2831853f / 65536.0f, 0.5f * 6.2831853f / 65536.0f);
  // -2 * ln(u) = (-2 * ln(2)) * log2(u)
  const float radius = fastSqrtFtz(-1.38629436f * fastLg2Ftz(u));
  z0 = radius * __sinf(angle);
  if (need_second) {
    z1 = radius * __cosf(angle);
  }
#endif
}

__device__ __forceinline__ float fastNormal(PulseRng *rng) {
  float z0, z1;
  fastNormalPair(*rng, z0, z1, false);
  return z0;
}

// Applies the pulses given by the bits, one after the other (first bit first). Always two pulses
// per iteration, since fastNormalPair generates two normal numbers at once.
template <bool has_noise, typename T, typename UpdateFunctor>
__device__ __forceinline__ void applyPulseBits(
    const UpdateFunctor &up_fun,
    T &w,
    uint32_t bits,
    const uint32_t negative,
    const param4_t &par_4,
    const param2_t &par_2,
    const T *global_par,
    const T noise_std_dw,
    PulseRng &local_state) {
#pragma unroll 1
  while (bits != 0) {
    const int i_bit0 = __ffs(bits) - 1;
    bits &= bits - 1;
    const bool has_second = (bits != 0);
    float z0 = 0.0f, z1 = 0.0f;
    if constexpr (has_noise) {
      fastNormalPair(local_state, z0, z1, has_second);
    }
    applyOneFunctor<has_noise>(
        up_fun, w, (negative >> i_bit0) & 1u, par_4, par_2, global_par, noise_std_dw, (T)z0, 0);
    if (has_second) {
      const int i_bit1 = __ffs(bits) - 1;
      bits &= bits - 1;
      applyOneFunctor<has_noise>(
          up_fun, w, (negative >> i_bit1) & 1u, par_4, par_2, global_par, noise_std_dw, (T)z1, 0);
    }
  }
}

// Applies n pulses of the same direction, one after the other. Uses a single loop (not unrolled,
// and no special case for n == 1), so that the threads of a warp do their pulses together even if
// their n differs.
template <typename T, typename UpdateFunctor>
__device__ __forceinline__ void applySamePulses(
    const UpdateFunctor &up_fun,
    T &w,
    const uint32_t n,
    const uint32_t negative,
    const param4_t &par_4,
    const param2_t &par_2,
    const T *global_par,
    const T noise_std_dw,
    PulseRng &local_state) {
#pragma unroll 1
  for (uint32_t i_updates = 0; i_updates < n; i_updates++) {
    if (noise_std_dw > (T)0.0) {
      const T stoch_z = (T)fastNormal(&local_state);
      up_fun.template applyOne<true>(w, negative, par_4, par_2, global_par, noise_std_dw, stoch_z);
    } else {
      up_fun.template applyOne<false>(w, negative, par_4, par_2, global_par, noise_std_dw, (T)0.0);
    }
  }
}

/*********************************************************************************/
/*********************************************************************************/
/* UPDATE Functor  */
template <typename T> struct UpdateFunctorConstantStep {

  using CanApplyOne = std::true_type;

  template <bool has_noise>
  __device__ __forceinline__ void applyOne(
      T &w,
      uint32_t negative,
      const param4_t &par_4,
      const param2_t &,
      const T *,
      T noise_std_dw,
      T stoch_z) const {
    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    if (has_noise) {
      w += dw * ((T)1.0 + noise_std_dw * stoch_z);
    } else {
      w += dw;
    }
    w = clampBound(w, (T)par_4.x, (T)par_4.z);
  }

  __device__ __forceinline__ void operator()(
      T &w,
      uint32_t n,
      uint32_t negative,
      const param4_t par_4,
      const param2_t par_2,
      T &par_1,
      const T *global_par,
      const int global_params_count,
      T noise_std_dw,
      PulseRng &local_state) {

    // note that only w and par_1 will be written back when used. Thus it can be a "hidden_weights"
    // type note that we here assume that stoch_value is < 1, or if larger, then it did not hit the
    // bound.
    UNUSED(global_params_count);
    UNUSED(global_par);
    UNUSED(par_1);
    UNUSED(par_2);

    T dw = (negative > 0) ? ((T)par_4.w) : (-(T)par_4.y);
    T wmax = (T)par_4.z;
    T wmin = (T)par_4.x;
    T sigma = noise_std_dw;
    // n is larger 0 in any case
    if (n == 1) {
      if (sigma > (T)0.0) {
        T stoch_value = (T)fastNormal(&local_state);
        stoch_value *= sigma;
        w += dw * ((T)1.0 + stoch_value);
      } else {
        w += dw;
      }
    } else {
      if (sigma > (T)0.0) {
        T stoch_value = (T)fastNormal(&local_state);
        stoch_value *= sigma;
        w += dw * (T)n * ((T)1.0 + rsqrt((T)n) * stoch_value); // rsqrt(x) = 1/sqrt(x) is faster
      } else {
        w += dw * (T)n;
      }
    }

    // better always check both bounds
    w = clampBound(w, wmin, wmax);
  }
};

/*********************************************************************************/
/*********************************************************************************/
/** Single Batch versions **/

template <
    typename T,
    int one_sided,
    typename count_t,
    typename UpdateFunctor,
    int global_params_count = 1,
    typename std::enable_if<(global_params_count > 0), int>::type = 0>
__global__ void kernelUpdateWFunctor(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    param_t *params_2,
    T *params_1,
    T *global_params,
    int nK32in,
    T dw_min_std,
    curandState *random_states) {
  // call with <<< d_size*x_size/NUM_THREADS_PER_BLOCK,NUM_THREADS_PER_BLOCK>>>

  // W in col major, that is first d_ then x_
  // params expected in the following order:  (min_bound, scale_down, max_bound, scale_up )
  // params2 is expected: (slope_down, slope_up)
  const uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;

  const int xsz = x_size;
  const int dsz = d_size;
  const int sz = xsz * dsz;
  const int total_threads = blockDim.x * gridDim.x;
  const int nK32 = nK32in;

  RPU_FUNCTOR_INIT_VARS;

  const T noise_std_dw = dw_min_std;
  PulseRng local_state;
  uint32_t negative = 0;
  uint32_t n;
  bool mixed = false;

  bool has_state = false;

  for (int i_stride = 0; i_stride < sz; i_stride += total_threads) {

    int idx = tid + i_stride;

    if (idx < sz) { // stride over all elements of W

      int dIdx = idx % dsz; // first d
      int xIdx = idx / dsz;

      getNfromCount<one_sided, count_t>(
          n, negative, mixed, &x_counts[xIdx], &d_counts[dIdx], nK32, xsz, dsz);

      // only load what is needed, as often most weights do not get any pulse
      if (n > 0) {
        RPU_FUNCTOR_LOAD_PARAMS;
        RPU_FUNCTOR_LOAD_STATE;
        up_fun(
            w, n, negative, par_4, par_2, par_1, global_par, global_params_count, noise_std_dw,
            local_state);
        weights[idx] = w;
        if (use_par_1) {
          params_1[idx] = par_1;
        }
      }
    }
  }
  if (has_state) {
    local_state.save(random_states, tid);
  }
}

/*********************************************************************************/
/*********************************************************************************/
// non shared batch versions

#define RPU_UPDATE_WITH_SUM_N_INNER(BOUND_CHECK_BODY)                                              \
  if (mixed) {                                                                                     \
    BOUND_CHECK_BODY {                                                                             \
      for (int i_bit = 0; i_bit < 32; i_bit++) {                                                   \
        uint32_t bit_n = testBit(n, i_bit) ? 1 : 0;                                                \
        if (bit_n != 0) {                                                                          \
          uint32_t bit_neg = testBit(negative, i_bit) ? 1 : 0;                                     \
          if (bit_neg == last_negative) {                                                          \
            sum_n += 1;                                                                            \
          } else {                                                                                 \
            if (sum_n > 0) {                                                                       \
              up_fun(                                                                              \
                  w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw,          \
                  local_state);                                                                    \
            }                                                                                      \
            sum_n = 1;                                                                             \
            last_negative = bit_neg;                                                               \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } else {                                                                                         \
    if ((n == 0) || (last_negative == negative)) {                                                 \
      sum_n += n;                                                                                  \
    } else {                                                                                       \
      if (sum_n > 0) {                                                                             \
        up_fun(                                                                                    \
            w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);  \
      }                                                                                            \
      sum_n = n;                                                                                   \
      last_negative = negative;                                                                    \
    }                                                                                              \
  }

#define RPU_UPDATE_WITH_SUM_N_INNER_BOUND_CHECK                                                    \
  RPU_UPDATE_WITH_SUM_N_INNER(                                                                     \
      if (sum_n > 0) {                                                                             \
        up_fun(                                                                                    \
            w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);  \
      } sum_n = 0;                                                                                 \
      last_negative = 0;                                                                           \
                                                                                                   \
      int pos_n = __popc((~negative) & n); int neg_n = __popc((negative) & n);                     \
      T dw_pos = (T)pos_n; T dw_neg = (T)neg_n;                                                    \
                                                                                                   \
      if (noise_std_dw > (T)0.0) {                                                                 \
        if (pos_n > 0) {                                                                           \
          T stoch_value = (T)fastNormal(&local_state);                                             \
          dw_pos += sqrt(dw_pos) * noise_std_dw * stoch_value;                                     \
        }                                                                                          \
        if (neg_n > 0) {                                                                           \
          T stoch_value = (T)fastNormal(&local_state);                                             \
          dw_neg += sqrt(dw_neg) * noise_std_dw * stoch_value;                                     \
        }                                                                                          \
      } dw_pos *= (T)par_4.y;                                                                      \
      dw_neg *= (T)par_4.w;                                                                        \
                                                                                                   \
      if ((w - dw_pos >= (T)par_4.x) && (w + dw_neg <= (T)par_4.z)) {                              \
        w -= dw_pos - dw_neg;                                                                      \
      } else)

template <typename T, int one_sided, typename count_t, bool x_trans, bool d_trans>
__global__ void kernelUpdateWBatchSum(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    int nK32_in,
    int m_batch_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr) {
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  volatile unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;
  PulseRng local_state;
  const T noise_std_dw = dw_min_std;
  if (noise_std_dw > (T)0.0)
    local_state.load(random_states, tid);

  const int xsz = x_size;
  const int dsz = d_size;
  const int sz = xsz * dsz;
  const int nK32 = nK32_in;
  count_t *xptr, *dptr;

  T w;
  param4_t par_4;
  param2_t par_2;
  T par_1; // dummy
  UpdateFunctorConstantStep<T> up_fun;

  const int x_count_offset = xsz * nK32;
  const int d_count_offset = dsz * nK32;

  for (int i_stride = 0; i_stride < sz; i_stride += total_threads) {

    int idx = tid + i_stride;

    if (idx < sz) { // stride over all elements of W

      int dIdx = idx % dsz; // first d
      int xIdx = idx / dsz;

      par_4 = reinterpret_cast<param4_t *>(params)[idx];
      w = weights[idx];

      uint32_t sum_n = 0;
      uint32_t last_negative = 0;

      for (int i_batch = 0; i_batch < m_batch; i_batch++) {

        xptr = &x_counts[getIdxToLoad<x_trans>(i_batch, xIdx, xsz, m_batch, x_count_offset)];
        dptr = &d_counts[getIdxToLoad<d_trans>(i_batch, dIdx, dsz, m_batch, d_count_offset)];

        bool mixed;
        uint32_t negative;
        uint32_t n;

        getNfromCount<one_sided, count_t>(n, negative, mixed, xptr, dptr, nK32, xsz, dsz);

        RPU_UPDATE_WITH_SUM_N_INNER({});

      } // batch
      // last update
      if (sum_n > 0) {
        up_fun(w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);
      }

      weights[idx] = w;
    }
  }
  if (noise_std_dw > (T)0.0)
    local_state.save(random_states, tid);
}

template <typename T, int one_sided, typename count_t, bool x_trans, bool d_trans>
__global__ void kernelUpdateWBatchSumBoundCheck(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    int nK32_in,
    int m_batch_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr) {
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  volatile unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;
  PulseRng local_state;
  const T noise_std_dw = dw_min_std;
  if (noise_std_dw > (T)0.0)
    local_state.load(random_states, tid);

  const int xsz = x_size;
  const int dsz = d_size;
  const int sz = xsz * dsz;
  const int nK32 = nK32_in;
  count_t *xptr, *dptr;

  T w;
  param4_t par_4;
  param2_t par_2; // dummy
  T par_1;        // dummy
  UpdateFunctorConstantStep<T> up_fun;

  const int x_count_offset = xsz * nK32;
  const int d_count_offset = dsz * nK32;

  for (int i_stride = 0; i_stride < sz; i_stride += total_threads) {

    int idx = tid + i_stride;

    if (idx < sz) { // stride over all elements of W

      int dIdx = idx % dsz; // first d
      int xIdx = idx / dsz;

      par_4 = reinterpret_cast<param4_t *>(params)[idx];
      w = weights[idx];

      uint32_t sum_n = 0;
      uint32_t last_negative = 0;

      for (int i_batch = 0; i_batch < m_batch; i_batch++) {

        xptr = &x_counts[getIdxToLoad<x_trans>(i_batch, xIdx, xsz, m_batch, x_count_offset)];
        dptr = &d_counts[getIdxToLoad<d_trans>(i_batch, dIdx, dsz, m_batch, d_count_offset)];

        bool mixed;
        uint32_t n;
        uint32_t negative;

        getNfromCount<one_sided, count_t>(n, negative, mixed, xptr, dptr, nK32, xsz, dsz);

        RPU_UPDATE_WITH_SUM_N_INNER_BOUND_CHECK;

      } // batch
      // last update
      if (sum_n > 0) {
        up_fun(w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);
      }

      weights[idx] = w;
    }
  }
  if (noise_std_dw > (T)0.0)
    local_state.save(random_states, tid);
}

template <
    typename T,
    int one_sided,
    typename count_t,
    bool x_trans,
    bool d_trans,
    typename UpdateFunctor,
    int global_params_count = 1,
    typename std::enable_if<(global_params_count > 0), int>::type = 0>
__global__ void kernelUpdateWBatchFunctor(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    param_t *params_2,
    T *params_1,
    T *global_params,
    int nK32_in,
    int m_batch_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr) {

  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  volatile unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;
  PulseRng local_state;
  const T noise_std_dw = dw_min_std;
  bool has_state = false;

  const int xsz = x_size;
  const int dsz = d_size;
  const int sz = xsz * dsz;
  const int nK32 = nK32_in;
  count_t *xptr, *dptr;

  RPU_FUNCTOR_INIT_VARS;

  const int x_count_offset = xsz * nK32;
  const int d_count_offset = dsz * nK32;

  for (int idx = tid; idx < sz; idx += total_threads) {

    int dIdx = idx % dsz; // first d
    int xIdx = idx / dsz;

    bool mixed = false;
    uint32_t negative = 0;
    uint32_t n = 0;
    constexpr bool kUseFastBo64 =
        std::is_same<count_t, uint64_t>::value && FunctorCanApplyOne<UpdateFunctor>::value;

    // First find the first pulse. Often most weights do not get any, e.g. when only a few columns
    // are written in a transfer. In this case, the weight and its parameters are not needed.
    int i_batch = 0;
    for (; i_batch < m_batch; i_batch++) {
      xptr = &x_counts[getIdxToLoad<x_trans>(i_batch, xIdx, xsz, m_batch, x_count_offset)];
      if (isCountZero<count_t>(xptr, nK32)) {
        continue;
      }
      dptr = &d_counts[getIdxToLoad<d_trans>(i_batch, dIdx, dsz, m_batch, d_count_offset)];
      getNfromCount<one_sided, count_t>(
          n, negative, mixed, xptr, dptr, nK32, xsz, dsz, kUseFastBo64);
      if (n > 0) {
        break;
      }
    }
    if (i_batch >= m_batch) {
      continue;
    }

    // load the parameters (same for each batch)
    RPU_FUNCTOR_LOAD_PARAMS;
    if constexpr (kUseFastBo64) {
      if (!isActiveFunctor(up_fun, 0)) {
        continue;
      }
    }
    RPU_FUNCTOR_LOAD_STATE;

    const bool with_noise = noise_std_dw > (T)0.0;
    if constexpr (kUseFastBo64) {
      enterWeightFunctor(up_fun, w, par_4, par_2, par_1, 0);
    }

    while (true) {
      if constexpr (kUseFastBo64) {
        if (with_noise) {
          applyPulseBits<true>(
              up_fun, w, n, negative, par_4, par_2, global_par, noise_std_dw, local_state);
        } else {
          applyPulseBits<false>(
              up_fun, w, n, negative, par_4, par_2, global_par, noise_std_dw, local_state);
        }
      } else {
        if (mixed) {
#pragma unroll 1
          for (uint32_t bits = n; bits != 0; bits &= bits - 1) {
            const int i_bit = __ffs(bits) - 1;
            uint32_t bit_neg = (negative >> i_bit) & 1u;
            up_fun(
                w, 1, bit_neg, par_4, par_2, par_1, global_par, global_params_count, noise_std_dw,
                local_state);
          }
        } else if (n > 0) {
          up_fun(
              w, n, negative, par_4, par_2, par_1, global_par, global_params_count, noise_std_dw,
              local_state);
        }
      }

      i_batch++;
      n = 0;
      for (; i_batch < m_batch; i_batch++) {
        xptr = &x_counts[getIdxToLoad<x_trans>(i_batch, xIdx, xsz, m_batch, x_count_offset)];
        if (isCountZero<count_t>(xptr, nK32)) {
          continue;
        }
        dptr = &d_counts[getIdxToLoad<d_trans>(i_batch, dIdx, dsz, m_batch, d_count_offset)];
        getNfromCount<one_sided, count_t>(
            n, negative, mixed, xptr, dptr, nK32, xsz, dsz, kUseFastBo64);
        if (n > 0) {
          break;
        }
      }
      if (i_batch >= m_batch) {
        break;
      }
    }
    if constexpr (kUseFastBo64) {
      weights[idx] = getApparentWeightFunctor(up_fun, w, par_2, par_1, 0);
    } else {
      weights[idx] = w;
      if (use_par_1) {
        params_1[idx] = par_1;
      }
    }
  }
  if (has_state) {
    local_state.save(random_states, tid);
  }
}

/*********************************************************************************/
/* One-hot version: all x vectors (or all d vectors) are one-hot, with the position of the one
   increasing by one (with wrap around) for each vector. This is the case when writing a matrix
   column by column (or row by row).

   Each vector thus updates only a single column (or row), so that only the weights that could get
   pulses are visited, and for each weight only the vectors that write it (in the same order). In
   contrast, the other kernels test all vectors for each of the weights.

   Needs the counts to be in the non-trans format (and not BO64). */
template <
    typename T,
    int one_sided,
    typename count_t,
    bool x_hot, // whether the x vectors are one-hot, otherwise the d vectors
    typename UpdateFunctor,
    int global_params_count = 1,
    typename ParamLoader = StoredParamLoader,
    typename std::enable_if<(global_params_count > 0), int>::type = 0>
__global__ void kernelUpdateWOneHotFunctor(
    T *weights,
    count_t *x_counts,
    const int x_size,
    count_t *d_counts,
    const int d_size,
    param_t *params,
    param_t *params_2,
    T *params_1,
    T *global_params,
    const int nK32_in,
    const int m_batch_in,
    const int hot_start, // position of the one in the first vector
    const T dw_min_std,
    curandState *random_states,
    ParamLoader param_loader = StoredParamLoader{}) {

  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;

  const int xsz = x_size;
  const int dsz = d_size;
  const int nK32 = nK32_in;
  const int m_batch = m_batch_in;
  const int hot_size = x_hot ? xsz : dsz;
  const int other_size = x_hot ? dsz : xsz;

  // columns (rows) that are written. All later vectors write one of them again.
  const int n_hot = (m_batch < hot_size) ? m_batch : hot_size;
  const int n_elements = n_hot * other_size;

  // number of vectors that are loaded together. Needs at most 31 pulses, see "packed" below
  constexpr int kMaxLoad = std::is_same<count_t, uint32_t>::value ? 4 : 1;
  const int n_load = (nK32 == 1) ? kMaxLoad : 1;

  const T noise_std_dw = dw_min_std;
  PulseRng local_state;
  bool has_state = false;

  RPU_FUNCTOR_INIT_VARS;

  for (int i_element = tid; i_element < n_elements; i_element += total_threads) {

    // d is the first index of the weights, so that neighboring threads load neighboring weights
    const int i_first = x_hot ? i_element / other_size : i_element % n_hot;
    const int i_other = x_hot ? i_element % other_size : i_element / n_hot;
    int i_hot = i_first + hot_start;
    if (i_hot >= hot_size) {
      i_hot -= hot_size;
    }
    const int xIdx = x_hot ? i_hot : i_other;
    const int dIdx = x_hot ? i_other : i_hot;
    const int idx = xIdx * dsz + dIdx;
    bool is_loaded = false;

    // All vectors that write this weight, one after the other. If there are many (small matrices),
    // the pulses of a few vectors are loaded together, as otherwise each vector would need to wait
    // for the memory.
    for (int i_batch = i_first; i_batch < m_batch; i_batch += n_load * hot_size) {

      uint32_t n = 0;
      uint32_t negative = 0;
      bool mixed = false;
      uint32_t packed = 0; // 8 bits for each vector: (n << 1) | negative

      if (n_load == 1) {
        getNfromCount<one_sided, count_t>(
            n, negative, mixed, &x_counts[i_batch * nK32 * xsz + xIdx],
            &d_counts[i_batch * nK32 * dsz + dIdx], nK32, xsz, dsz);
      } else {
        count_t x_loaded[kMaxLoad];
        count_t d_loaded[kMaxLoad];
#pragma unroll
        for (int i = 0; i < kMaxLoad; i++) {
          const int j_batch = i_batch + i * hot_size;
          const bool in_range = j_batch < m_batch;
          x_loaded[i] = in_range ? x_counts[j_batch * xsz + xIdx] : (count_t)0;
          d_loaded[i] = in_range ? d_counts[j_batch * dsz + dIdx] : (count_t)0;
        }
#pragma unroll
        for (int i = 0; i < kMaxLoad; i++) {
          getNfromCount<one_sided, count_t>(
              n, negative, mixed, &x_loaded[i], &d_loaded[i], 1, xsz, dsz);
          packed |= (n > 0) ? (((n << 1) | (negative & 1u)) << (8 * i)) : 0u;
        }
        n = 0;
      }

      do {
        if (packed != 0) { // take the earliest vector with pulses
          const int shift = (__ffs(packed) - 1) & ~7;
          const uint32_t value = (packed >> shift) & 0xffu;
          packed &= ~(0xffu << shift);
          n = value >> 1;
          negative = value & 1u;
        }
        if (n > 0) {
          if (!is_loaded) {
            RPU_FUNCTOR_LOAD_PARAMS_WITH(param_loader, dIdx, xIdx);
            RPU_FUNCTOR_LOAD_STATE;
            is_loaded = true;
          }
          up_fun(
              w, n, negative, par_4, par_2, par_1, global_par, global_params_count, noise_std_dw,
              local_state);
        }
      } while (packed != 0);
    }

    if (is_loaded) {
      weights[idx] = w;
      if (use_par_1) {
        params_1[idx] = par_1;
      }
    }
  }
  if (has_state) {
    local_state.save(random_states, tid);
  }
}

/*********************************************************************************/
/*********************************************************************************/
// shared memory versions
#define D_BLOCK_SIZE RPU_UPDATE_D_BLOCK_SIZE
#define D_BLOCK_SIZE_BITS 5

#define RPU_UWBS_DEF_AND_STRIDE_LOOP(NOISEIF)                                                      \
  const int batch_stride = batch_stride_in;                                                        \
  const int xsz = x_size;                                                                          \
  const int dsz = d_size;                                                                          \
  const int nK32 = nK32_in;                                                                        \
  const int x_block_size = (blockDim.x >> D_BLOCK_SIZE_BITS);                                      \
  const int d_shared_stride = (d_trans && nK32 == 1) ? (D_BLOCK_SIZE + 1) : D_BLOCK_SIZE;          \
  const int x_shared_stride =                                                                      \
      (x_trans && nK32 == 1 && ((x_block_size & 1) == 0)) ? (x_block_size + 1) : x_block_size;     \
  const int load_d_offset = nK32 * d_shared_stride;                                                \
  const int load_x_offset = nK32 * x_shared_stride;                                                \
                                                                                                   \
  const int x_memoffset = load_d_offset * batch_stride;                                            \
  const int x_count_offset = xsz * nK32;                                                           \
  const int d_count_offset = dsz * nK32;                                                           \
                                                                                                   \
  const int d_sub_idx = (threadIdx.x & (D_BLOCK_SIZE - 1));                                        \
  const int x_sub_idx = (threadIdx.x >> D_BLOCK_SIZE_BITS);                                        \
  const int x_sub_idx_load = (threadIdx.x % x_block_size);                                         \
  const int d_load_batch_idx = (threadIdx.x >> D_BLOCK_SIZE_BITS);                                 \
  const int x_load_batch_idx = (threadIdx.x / x_block_size);                                       \
                                                                                                   \
  PulseRng local_state;                                                                            \
  const T noise_std_dw = dw_min_std;                                                               \
  const bool noiseif = NOISEIF;                                                                    \
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;                                           \
  if (noiseif) {                                                                                   \
    local_state.load(random_states, tid);                                                          \
  }                                                                                                \
  const int n_block_threads = blockDim.x * gridDim.x;                                              \
                                                                                                   \
  const int num_d_blocks = (dsz + D_BLOCK_SIZE - 1) >> D_BLOCK_SIZE_BITS;                          \
  const int num_x_blocks = (xsz + x_block_size - 1) / x_block_size;                                \
                                                                                                   \
  const int total_tid = num_d_blocks * num_x_blocks * blockDim.x;                                  \
                                                                                                   \
  for (int i_tid_stride = 0; i_tid_stride < total_tid; i_tid_stride += n_block_threads) {          \
                                                                                                   \
    int d_block_start = 0;                                                                         \
    int d_index = 0;                                                                               \
    int x_index = 0;                                                                               \
    int x_block_start = 0;                                                                         \
                                                                                                   \
    {                                                                                              \
      const int bid = blockIdx.x + i_tid_stride / blockDim.x;                                      \
      const int d_block_idx = bid % num_d_blocks;                                                  \
      const int x_block_idx = bid / num_d_blocks;                                                  \
                                                                                                   \
      d_block_start = (d_block_idx << D_BLOCK_SIZE_BITS);                                          \
      d_index = d_block_start + d_sub_idx;                                                         \
      x_block_start = x_block_size * x_block_idx;                                                  \
      x_index = x_block_start + x_sub_idx;                                                         \
                                                                                                   \
      if (x_block_start >= xsz) {                                                                  \
        if ((i_tid_stride > 0) && noiseif)                                                         \
          local_state.save(random_states, tid);                                                    \
        return;                                                                                    \
      }                                                                                            \
    }                                                                                              \
    int idx = x_index * dsz + d_index;                                                             \
    bool within_range = ((x_index < xsz) && (d_index < dsz));

#define RPU_UWBS_READ_INTO_SHARED                                                                  \
  {                                                                                                \
    const int cur_batch = MIN(batch_stride, m_batch - i_stride);                                   \
    if (d_trans && nK32 == 1 && cur_batch >= 16) {                                                 \
      const int d_limit = MIN(D_BLOCK_SIZE, dsz - d_block_start);                                  \
      for (int d_s = x_sub_idx; d_s < d_limit; d_s += x_block_size) {                              \
        const count_t *src = d_counts + (size_t)(d_block_start + d_s) * m_batch + i_stride;        \
        for (int b = d_sub_idx; b < cur_batch; b += D_BLOCK_SIZE) {                                \
          shared_d_and_x_counts[b * d_shared_stride + d_s] = src[b];                               \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      int n_load_batch = blockDim.x / D_BLOCK_SIZE;                                                \
      for (int i_load_stride = 0; i_load_stride < cur_batch; i_load_stride += n_load_batch) {      \
        if (d_index < dsz) {                                                                       \
          const int i_batch = d_load_batch_idx + i_load_stride;                                    \
          if (i_batch < cur_batch) {                                                               \
            int d_index_load_batch =                                                               \
                getIdxToLoad<d_trans>(i_batch + i_stride, d_index, dsz, m_batch, d_count_offset);  \
            const int d_shared_load_index = load_d_offset * i_batch + d_sub_idx;                   \
            int offset = 0;                                                                        \
            int org_offset = 0;                                                                    \
            for (int j = 0; j < nK32; j++) {                                                       \
              shared_d_and_x_counts[d_shared_load_index + offset] =                                \
                  d_counts[d_index_load_batch + org_offset];                                       \
              offset += D_BLOCK_SIZE;                                                              \
              org_offset += dsz;                                                                   \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
                                                                                                   \
    if (x_trans && nK32 == 1 && cur_batch >= 16) {                                                 \
      const int x_idx_l = x_block_start + x_sub_idx;                                               \
      if (x_idx_l < xsz) {                                                                         \
        const count_t *src = x_counts + (size_t)x_idx_l * m_batch + i_stride;                      \
        for (int b = d_sub_idx; b < cur_batch; b += D_BLOCK_SIZE) {                                \
          shared_d_and_x_counts[x_memoffset + b * x_shared_stride + x_sub_idx] = src[b];           \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      int n_load_batch = blockDim.x / x_block_size;                                                \
      const int x_index_load = x_block_start + (x_sub_idx_load);                                   \
      for (int i_load_stride = 0; i_load_stride < cur_batch; i_load_stride += n_load_batch) {      \
        if (x_index_load < xsz) {                                                                  \
          const int i_batch = x_load_batch_idx + i_load_stride;                                    \
          if (i_batch < cur_batch) {                                                               \
            int x_index_load_batch = getIdxToLoad<x_trans>(                                        \
                i_batch + i_stride, x_index_load, xsz, m_batch, x_count_offset);                   \
            const int x_shared_load_index =                                                        \
                x_memoffset + load_x_offset * i_batch + x_sub_idx_load;                            \
            int offset = 0;                                                                        \
            int org_offset = 0;                                                                    \
            for (int j = 0; j < nK32; j++) {                                                       \
              shared_d_and_x_counts[x_shared_load_index + offset] =                                \
                  x_counts[x_index_load_batch + org_offset];                                       \
              offset += x_block_size;                                                              \
              org_offset += xsz;                                                                   \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }

#define RPU_UWBS_LOAD_COUNTS_N(COUNT_T, ENFORCE_MIXED)                                             \
                                                                                                   \
  int d_shared_index = d_shared_offset;                                                            \
  int x_shared_index = x_shared_offset;                                                            \
  d_shared_offset += load_d_offset;                                                                \
  x_shared_offset += load_x_offset;                                                                \
                                                                                                   \
  uint32_t n = 0;                                                                                  \
  bool mixed = false;                                                                              \
  getNfromCount<one_sided, COUNT_T>(                                                               \
      n, negative, mixed, shared_d_and_x_counts + x_shared_index,                                  \
      shared_d_and_x_counts + d_shared_index, nK32, x_shared_stride, d_shared_stride,              \
      ENFORCE_MIXED);

#define RPU_UWBS_CLOSE_STRIDE_LOOP                                                                 \
  }                                                                                                \
                                                                                                   \
  if (noiseif) {                                                                                   \
    local_state.save(random_states, tid);                                                          \
  }

/*********************************************************************************/
// fast specialized version for standard pulsed update
template <typename T, int one_sided, typename count_t, bool x_trans, bool d_trans>
__global__ void kernelUpdateWBatchSharedSum(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    int nK32_in,
    int m_batch_in,
    int batch_stride_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr) {

  // -- params expected in the following order:  (min_bound, scale_down, max_bound, scale_up )
  // -- threadIdx.x will be distributed in 32 d-values rest x values.   (threadIdx.y==1)
  // -- blockDim.x like wise cover W. (blockIdx.y==1)
  // -- batch is strided. (need batch_stride * sizeof(int) * nK32 * (32 + blockDim.x/32) memory )
  // -- shared memory is used to save x and d values
  // -- nthreads needs to be divisible by 32 (D_BLOCK_SIZE)!!

  extern __shared__ __align__(sizeof(uint64_t)) uint32_t shared_d_and_x_counts_32[];
  count_t *shared_d_and_x_counts = reinterpret_cast<count_t *>(shared_d_and_x_counts_32);
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  T w = 0;
  param4_t par_4;
  param2_t par_2; // dummy
  T par_1;        // dummy
  UpdateFunctorConstantStep<T> up_fun;

  RPU_UWBS_DEF_AND_STRIDE_LOOP(noise_std_dw > (T)0.0);

  if (within_range) {
    par_4 = reinterpret_cast<param4_t *>(params)[idx];
    w = weights[idx];
  }

  for (int i_stride = 0; i_stride < m_batch; i_stride += batch_stride) { // for batch loading

    __syncthreads();
    RPU_UWBS_READ_INTO_SHARED;
    __syncthreads();

    if (within_range) {

      // loop over all batches in the batch_stride
      int d_shared_offset = d_sub_idx;
      int x_shared_offset = x_memoffset + x_sub_idx;
      uint32_t negative = 0;
      uint32_t sum_n = 0;
      uint32_t last_negative = 0;

      for (int i_batch = 0; (i_batch < batch_stride) && (i_batch + i_stride < m_batch); i_batch++) {

        RPU_UWBS_LOAD_COUNTS_N(count_t, false);

        RPU_UPDATE_WITH_SUM_N_INNER({});

      } // batch
      // last update
      if (sum_n > 0) {
        up_fun(w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);
      }

    } // within range
  } // batch strides
  if (within_range) {
    weights[idx] = w;
  }

  RPU_UWBS_CLOSE_STRIDE_LOOP;
}

template <typename T, int one_sided, typename count_t, bool x_trans, bool d_trans>
__global__ void kernelUpdateWBatchSharedSumBoundCheck(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    int nK32_in,
    int m_batch_in,
    int batch_stride_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr) {

  // -- same as kernelUpdateWBatchShared but with additional bound check

  extern __shared__ __align__(sizeof(uint64_t)) uint32_t shared_d_and_x_counts_32[];
  count_t *shared_d_and_x_counts = reinterpret_cast<count_t *>(shared_d_and_x_counts_32);
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  T w = 0;
  param4_t par_4;
  param2_t par_2;
  T par_1; // dummy
  UpdateFunctorConstantStep<T> up_fun;

  RPU_UWBS_DEF_AND_STRIDE_LOOP(noise_std_dw > (T)0.0);

  if (within_range) {
    par_4 = reinterpret_cast<param4_t *>(params)[idx];
    w = weights[idx];
  }

  for (int i_stride = 0; i_stride < m_batch; i_stride += batch_stride) { // for batch loading

    __syncthreads();
    RPU_UWBS_READ_INTO_SHARED;
    __syncthreads();

    if (within_range) {

      // loop over all batches in the batch_stride
      int d_shared_offset = d_sub_idx;
      int x_shared_offset = x_memoffset + x_sub_idx;
      uint32_t negative = 0;
      uint32_t sum_n = 0;
      uint32_t last_negative = 0;

      for (int i_batch = 0; (i_batch < batch_stride) && (i_batch + i_stride < m_batch); i_batch++) {

        RPU_UWBS_LOAD_COUNTS_N(count_t, false);

        RPU_UPDATE_WITH_SUM_N_INNER_BOUND_CHECK;

      } // batch
      // last update
      if (sum_n > 0) {
        up_fun(w, sum_n, last_negative, par_4, par_2, par_1, nullptr, 0, noise_std_dw, local_state);
      }

    } // within range
  } // batch strides

  if (within_range) {
    weights[idx] = w;
  }

  RPU_UWBS_CLOSE_STRIDE_LOOP;
}

/*********************************************************************************/
// general shared version for functor update

template <
    typename T,
    int one_sided,
    typename count_t,
    bool x_trans,
    bool d_trans,
    typename UpdateFunctor,
    int global_params_count = 1,
    typename ParamLoader = StoredParamLoader,
    typename std::enable_if<(global_params_count > 0), int>::type = 0>
__global__ __launch_bounds__(RPU_THREADS_PER_BLOCK_UPDATE, RPU_UPDATE_RESIDENT_BLOCKS)
void kernelUpdateWBatchSharedFunctor(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    param_t *params_2,
    T *params_1,
    T *global_params,
    int nK32_in,
    int m_batch_in,
    int batch_stride_in,
    const T dw_min_std,
    curandState *random_states,
    kagg_t *Kn = nullptr,
    ParamLoader param_loader = StoredParamLoader{}) {
  // -- same as kernelUpdateWBatchShared but with simple loop.
  // -- Functor needs to be specified
  // -- params expected in the following order:  (min_bound, dw_down, max_bound, dw_up )
  // -- threadIdx.x will be distributed in 32 d-values rest x values.   (threadIdx.y==1)
  // -- blockDim.x like wise cover W. (blockIdx.y==1)
  // -- batch is strided. (need batch_stride * sizeof(int) * nK32 * (32 + blockDim.x/32) memory )
  // -- shared memory is used to save x and d values
  // -- nthreads needs to be divisible by 32 (D_BLOCK_SIZE)!!

  extern __shared__ __align__(sizeof(uint64_t)) uint32_t shared_d_and_x_counts_32[];
  count_t *shared_d_and_x_counts = reinterpret_cast<count_t *>(shared_d_and_x_counts_32);
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  RPU_FUNCTOR_INIT_VARS;

  RPU_UWBS_DEF_AND_STRIDE_LOOP(noise_std_dw > (T)0.0);

  constexpr bool kUseFastBo64 =
      std::is_same<count_t, uint64_t>::value && FunctorCanApplyOne<UpdateFunctor>::value;
  bool modified = false;
  const bool with_noise = noise_std_dw > (T)0.0;
  if (within_range) {
    RPU_FUNCTOR_LOAD_PARAMS_WITH(param_loader, d_index, x_index);
  }

  for (int i_stride = 0; i_stride < m_batch; i_stride += batch_stride) { // for batch loading

    __syncthreads();
    RPU_UWBS_READ_INTO_SHARED;
    __syncthreads();

    if (within_range) {

      // loop over all batches in the batch_stride
      int d_shared_offset = d_sub_idx;
      int x_shared_offset = x_memoffset + x_sub_idx;
      uint32_t negative = 0;

      for (int i_batch = 0; (i_batch < batch_stride) && (i_batch + i_stride < m_batch); i_batch++) {

        RPU_UWBS_LOAD_COUNTS_N(count_t, kUseFastBo64);

        if constexpr (kUseFastBo64) {
          if (n != 0 && isActiveFunctor(up_fun, 0)) {
            if (!modified) {
              enterWeightFunctor(up_fun, w, par_4, par_2, par_1, 0);
              modified = true;
            }
            if (with_noise) {
              applyPulseBits<true>(
                  up_fun, w, n, negative, par_4, par_2, global_par, noise_std_dw, local_state);
            } else {
              applyPulseBits<false>(
                  up_fun, w, n, negative, par_4, par_2, global_par, noise_std_dw, local_state);
            }
          }
        } else {
          if (mixed) {
            if (n != 0) {
              modified = true;
#pragma unroll 1
              for (uint32_t bits = n; bits != 0; bits &= bits - 1) {
                const int i_bit = __ffs(bits) - 1;
                uint32_t bit_neg = (negative >> i_bit) & 1u;
                up_fun(
                    w, 1, bit_neg, par_4, par_2, par_1, global_par, global_params_count,
                    noise_std_dw, local_state);
              }
            }
          } else { // not mixed
            // now n is already the number n

            if (n > 0) {
              modified = true;
              up_fun(
                  w, n, negative, par_4, par_2, par_1, global_par, global_params_count,
                  noise_std_dw, local_state);
            }
          }
        }
      } // batch

    } // within range
  } // batch strides

  if (within_range && modified) {
    if constexpr (kUseFastBo64) {
      weights[idx] = getApparentWeightFunctor(up_fun, w, par_2, par_1, 0);
    } else {
      weights[idx] = w;
      if (use_par_1) {
        params_1[idx] = par_1;
      }
    }
  }

  RPU_UWBS_CLOSE_STRIDE_LOOP;
}

/*********************************************************************************/
// general shared version for functor update with intermediate weight output

// helper function: whether the weight belongs to the row / column that is currently read out
__device__ __forceinline__ bool isWeightOutputVal(
    const int x_index, const int d_index, const int val_weight_output, const bool wo_column) {
  // column: loops through x, all d. Otherwise: loops through d, all x
  return (wo_column ? x_index : d_index) == val_weight_output;
}

// helper function: whether after the current batch a weight output is needed
template <typename count_t>
__device__ __forceinline__ uint32_t isWeightOutputBatch(
    const int current_batch,
    const int wo_every,
    const int wo_batch_start,
    const int n_weight_outputs,
    const int K = 0,
    const uint32_t *weight_output_signals_shared = nullptr,
    const int i_load_batch = 0,
    const int org_m_batch = 0) {
  if (n_weight_outputs <= 0) {
    return 0;
  }
  return (wo_every > 0) ? ((current_batch + wo_batch_start + 1) % wo_every == 0) : 0;
}

template <>
__device__ __forceinline__ uint32_t isWeightOutputBatch<uint64_t>(
    const int current_batch,
    const int wo_every,
    const int wo_batch_start,
    const int n_weight_outputs,
    const int K,
    const uint32_t *weight_output_signals_shared,
    const int i_load_batch,
    const int org_m_batch) {
  if (n_weight_outputs <= 0) {
    return 0;
  }
  if (weight_output_signals_shared == nullptr) {
    // no ublm, but batch still in BO64 truncated format

    int i_org_batch = (current_batch * 32) / K; // org batch that might already have started earlier
    int bit_string_n = ((i_org_batch + 1) * K - 1); // up to end bit of current batch
    int iB = bit_string_n / 32;
    int end_pos = bit_string_n % 32;
    int iB_next = iB;
    uint32_t weight_output_signal = 0;

    while (i_org_batch < org_m_batch && (iB_next == iB)) {

      if (isWeightOutputBatch<uint32_t>(i_org_batch, wo_every, wo_batch_start, n_weight_outputs)) {
        weight_output_signal |= ((uint32_t)0x00000001 << end_pos);
      }

      i_org_batch += 1;
      bit_string_n += K;
      iB_next = bit_string_n / 32;
      end_pos = bit_string_n % 32;
    }
    return weight_output_signal;
  } else {
    return weight_output_signals_shared[i_load_batch];
  }
}

// helper function: gets the output index of the weight storage
__device__ __forceinline__ int getWeightOutputIdx(
    const int x_index,
    const int d_index,
    const int i_weight_output,
    const bool wo_column,
    const int x_size,
    const int d_size,
    const int n_weight_outputs,
    const int val_start,
    const bool flexible_in_size) {
  if (flexible_in_size) {
    // just col-major
    if (wo_column) {
      return d_index + d_size * i_weight_output;
    } else {
      return i_weight_output + n_weight_outputs * x_index;
    }
  } else {
    // size weight output resembles a weight matrix, we need d_size
    // major (col major) NOTE: the row/col is identical to the original
    // weight matrix. If wrapped around, then a new x_size*d_size chunk
    // is used

    if (wo_column) {
      // out size is d-size
      int val_wo = (val_start + i_weight_output) % x_size;
      return d_index + d_size * (val_wo + i_weight_output / x_size * x_size);
    } else {
      // out size is x-size
      int val_wo = (val_start + i_weight_output) % d_size;
      return val_wo + d_size * (x_index + i_weight_output / d_size * x_size);
    }
  }
}

// helper to update the chopper quantities and counters
// chop_mode: 0 = no choppers, 1 = in_chopper only (out_chop_prob == 0), 2 = full choppers
template <typename T, int chop_mode>
__device__ __forceinline__ void updateChopper(
    bool &current_chop_neg,
    const int i_weight_output,
    const int val_weight_output, // equal to (i_weight_output + val_start) % in_size
    chop_t &x_chop,
    chop_t &d_chop,
    float *x_switching_probs,
    float *d_switching_probs,
    const int x_index,
    const int d_index,
    const int x_size,
    const int d_size,
    const bool wo_column,
    const T in_chop_prob,
    const T out_chop_prob,
    const int in_chop_every,
    const uint64_t nwo_counter_start) {
  if constexpr (chop_mode == 0) {
    return;
  }
  if (wo_column) {
    // in is x, out is d
    // in chopper:
    if (x_index == val_weight_output && (chop_mode == 1 || in_chop_prob > (T)0.0)) {
      if (x_switching_probs == nullptr) {
        x_chop = (((nwo_counter_start + i_weight_output) / x_size) % in_chop_every == 0) ? -x_chop
                                                                                         : x_chop;
      } else {
        x_chop = (T)x_switching_probs[i_weight_output] < in_chop_prob ? -x_chop : x_chop;
      }
    }
    // out chopper
    if constexpr (chop_mode == 2) {
      if (val_weight_output == x_size - 1 && out_chop_prob > (T)0.0) {
        d_chop = (T)d_switching_probs[i_weight_output * d_size + d_index] < out_chop_prob ? -d_chop
                                                                                          : d_chop;
      }
    }
  } else {
    // in is d, out is x
    // in chopper:
    if (d_index == val_weight_output && (chop_mode == 1 || in_chop_prob > (T)0.0)) {
      if (d_switching_probs == nullptr) {
        d_chop = (((nwo_counter_start + i_weight_output) / d_size) % in_chop_every == 0) ? -d_chop
                                                                                         : d_chop;
      } else {
        d_chop = (T)d_switching_probs[i_weight_output] < in_chop_prob ? -d_chop : d_chop;
      }
    }
    // out chopper
    if constexpr (chop_mode == 2) {
      if (val_weight_output == d_size - 1 && out_chop_prob > (T)0.0) {
        x_chop = (T)x_switching_probs[i_weight_output * x_size + x_index] < out_chop_prob ? -x_chop
                                                                                          : x_chop;
      }
    }
  }
  if constexpr (chop_mode == 1) {
    current_chop_neg = (wo_column ? x_chop : d_chop) < 0;
  } else {
    current_chop_neg = x_chop != d_chop;
  }
}

#define RPU_SAVE_WEIGHT_OUTPUT                                                                     \
  if (isWeightOutputVal(x_index, d_index, val_weight_output, wo_column)) {                         \
    int wo_idx = getWeightOutputIdx(                                                               \
        x_index, d_index, i_weight_output, wo_column, xsz, dsz, n_wo, wo_val_start,                \
        wo_flexible_in_size);                                                                      \
    if constexpr (kIsBo64 && kCanApplyOne) {                                                       \
      weight_output[wo_idx] = modified ? getApparentWeightFunctor(up_fun, w, par_2, par_1, 0) : w; \
    } else {                                                                                       \
      weight_output[wo_idx] = w;                                                                   \
    }                                                                                              \
    if constexpr (chop_mode >= 1) {                                                                \
      int out_index = (wo_column ? d_index : x_index);                                             \
      if constexpr (chop_mode == 2) {                                                              \
        int out_size = (wo_column ? dsz : xsz);                                                    \
        weight_output_out_chopper[out_index + i_weight_output * out_size] =                        \
            wo_column ? d_chop : x_chop;                                                           \
      }                                                                                            \
      if (0 == out_index) {                                                                        \
        weight_output_in_chopper[i_weight_output] = wo_column ? x_chop : d_chop;                   \
      }                                                                                            \
    }                                                                                              \
  }                                                                                                \
  if constexpr (chop_mode >= 1) {                                                                  \
    updateChopper<T, chop_mode>(                                                                   \
        current_chop_neg, i_weight_output, val_weight_output, x_chop, d_chop, x_switching_probs,   \
        d_switching_probs, x_index, d_index, xsz, dsz, wo_column, in_chop_prob, out_chop_prob,     \
        in_chop_every, nwo_counter_start);                                                         \
  }                                                                                                \
  i_weight_output++;                                                                               \
  val_weight_output++;                                                                             \
  if (val_weight_output == wo_in_size) {                                                           \
    val_weight_output = 0;                                                                         \
  }

template <
    typename T,
    int one_sided,
    typename count_t,
    bool x_trans,
    bool d_trans,
    typename UpdateFunctor,
    int global_params_count = 1,
    bool has_noise = true,
    int chop_mode = 2,
    typename ParamLoader = StoredParamLoader,
    typename std::enable_if<(global_params_count > 0 && one_sided == 0), int>::type = 0>
__global__ __launch_bounds__(RPU_THREADS_PER_BLOCK_UPDATE, RPU_UPDATE_RESIDENT_BLOCKS)
void kernelUpdateWBatchSharedWeightOutputFunctor(
    T *weights,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    param_t *params,
    param_t *params_2,
    T *params_1,
    T *global_params,
    int BL_in,
    int m_batch_in,
    int batch_stride_in,
    const T dw_min_std,
    T *weight_output,
    chop_t *weight_output_in_chopper,  // this is of size n_wo
    chop_t *weight_output_out_chopper, // these need to be  n_wo*out_size
    int n_weight_outputs,
    uint64_t nwo_counter, // this is the END index
    const int wo_every_in,
    const bool wo_column_in, // whether col or row, column size is d_size, row size os x_size
    const int wo_val_start_in,
    const int wo_batch_start_in,
    const bool wo_flexible_in_size_in,
    const T in_chop_prob_in,
    const T out_chop_prob_in,
    const chop_t *x_chopper_in,
    const chop_t *d_chopper_in,
    chop_t *x_chopper_out, // CANNOT be in-place with x_chopper_in!
    chop_t *d_chopper_out, // CANNOT be in-place with d_chopper_in!
    float *x_switching_probs,
    float *d_switching_probs,
    curandState *random_states,
    uint32_t *weight_output_signals = nullptr, // only needed for Bo64
    int org_m_batch = 0,                       // only needed for Bo64
    kagg_t *Kn = nullptr,                      // only needed for Bo64
    ParamLoader param_loader = StoredParamLoader{}
) {
  // -- same as kernelUpdateWBatchShared but with simple loop.
  // -- Functor needs to be specified
  // -- params expected in the following order:  (min_bound, dw_down, max_bound, dw_up )
  // -- threadIdx.x will be distributed in 32 d-values rest x values.   (threadIdx.y==1)
  // -- blockDim.x like wise cover W. (blockIdx.y==1)
  // -- batch is strided. (need UBLMBO64 + batch_stride * sizeof(uint32_t) * nK32 * (32 +
  // blockDim.x/32) memory )
  // -- In case of ublm b064 only: UBLMBO64 = (batch_stride + 1)/2 * sizeof(uint64_t) to store the
  // weight_output_signals
  // -- shared memory is used to save x and d values
  // -- nthreads needs to be divisible by 32 (D_BLOCK_SIZE)!!

  // -- weight output will read transient weight rows/cols for intermedate batches

  extern __shared__ __align__(sizeof(uint64_t)) uint32_t external_mem[];
  count_t *shared_d_and_x_counts = reinterpret_cast<count_t *>(external_mem);
  uint32_t *weight_output_signals_shared = nullptr;
  const int n_wo = n_weight_outputs;
  if (std::is_same<count_t, uint64_t>::value) {
    if (n_wo > 0 && weight_output_signals != nullptr) {
      shared_d_and_x_counts = shared_d_and_x_counts + (batch_stride_in + 1) / 2;
      weight_output_signals_shared = external_mem;
    }
  }
  const int BL = BL_in;
  const int nK32_in = BL / 32 + 1;

  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }

  RPU_FUNCTOR_INIT_VARS;

  RPU_UWBS_DEF_AND_STRIDE_LOOP(has_noise && (noise_std_dw > (T)0.0));

  // in this loop the x_index / d_index change

  int i_weight_output = 0;
  chop_t x_chop = 1;
  chop_t d_chop = 1;
  bool current_chop_neg = false;
  (void)x_chop;
  (void)d_chop;
  (void)current_chop_neg;
  const bool wo_column = wo_column_in;
  const int wo_val_start = wo_val_start_in;
  const int wo_batch_start = wo_batch_start_in;
  const bool wo_flexible_in_size = wo_flexible_in_size_in;
  const int wo_every = wo_every_in;
  const T in_chop_prob = in_chop_prob_in;
  const T out_chop_prob = out_chop_prob_in;
  (void)in_chop_prob;
  (void)out_chop_prob;

  // Counters, as the modulo would be costly when evaluated for each weight and each batch
  const int wo_in_size = wo_column ? xsz : dsz;
  const int wo_in_index = wo_column ? x_index : d_index;
  const bool has_out_chop = (chop_mode == 2) && (out_chop_prob > (T)0.0);
  (void)has_out_chop;
  const int in_chop_every =
      (chop_mode >= 1 && in_chop_prob > (T)0.0) ? (int)ceilf((float)((T)1.0 / in_chop_prob)) : 1;
  (void)in_chop_every;
  const uint64_t nwo_counter_start = nwo_counter - n_weight_outputs;
  (void)nwo_counter_start;
  int val_weight_output = wo_val_start % wo_in_size;
  // number of batches until the next weight output. Zero means never
  int wo_countdown = (n_wo > 0 && wo_every > 0) ? wo_every - wo_batch_start % wo_every : 0;

  constexpr bool kIsBo64 = std::is_same<count_t, uint64_t>::value;
  constexpr bool kCanApplyOne = FunctorCanApplyOne<UpdateFunctor>::value;
  bool modified = false;
  if (within_range) {
    RPU_FUNCTOR_LOAD_PARAMS_WITH(param_loader, d_index, x_index);
    if constexpr (chop_mode == 1) {
      if (wo_column) {
        if (x_chopper_in) {
          x_chop = x_chopper_in[x_index];
        }
        current_chop_neg = x_chop < 0;
      } else {
        if (d_chopper_in) {
          d_chop = d_chopper_in[d_index];
        }
        current_chop_neg = d_chop < 0;
      }
    } else if constexpr (chop_mode == 2) {
      if (x_chopper_in) {
        x_chop = x_chopper_in[x_index];
      }
      if (d_chopper_in) {
        d_chop = d_chopper_in[d_index];
      }
      current_chop_neg = x_chop != d_chop;
    }
  }

  for (int i_stride = 0; i_stride < m_batch; i_stride += batch_stride) { // for batch loading

    __syncthreads();
    RPU_UWBS_READ_INTO_SHARED;

    // this is loaded again for each x/d stride. How to best avoid? Just load at the beginning for
    // all batches?
    if constexpr (kIsBo64) {
      if (n_wo > 0 && weight_output_signals_shared != nullptr) {
        for (int i_load_batch = threadIdx.x;
             (i_load_batch < batch_stride) && (i_load_batch + i_stride < m_batch);
             i_load_batch += blockDim.x) {
          weight_output_signals_shared[i_load_batch] =
              weight_output_signals[i_load_batch + i_stride];
        }
      }
    }
    __syncthreads();

    if (within_range) {

      // loop over all batches in the batch_stride
      int d_shared_offset = d_sub_idx;
      int x_shared_offset = x_memoffset + x_sub_idx;
      uint32_t negative = 0;

      for (int i_load_batch = 0;
           (i_load_batch < batch_stride) && (i_load_batch + i_stride < m_batch); i_load_batch++) {
        // NOTE: this "batch" is actually nB in case of u64

        RPU_UWBS_LOAD_COUNTS_N(count_t, true);

        uint32_t weight_output_signal = 0;
        if constexpr (kIsBo64) {
          weight_output_signal = isWeightOutputBatch<count_t>(
              i_load_batch + i_stride, wo_every, wo_batch_start, n_wo, BL,
              weight_output_signals_shared, i_load_batch, org_m_batch);
        } else if (wo_countdown > 0) {
          wo_countdown--;
          if (wo_countdown == 0) {
            weight_output_signal = 1;
            wo_countdown = wo_every;
          }
        }

        if constexpr (kIsBo64) {
          // Each thread jumps to its next pulse, instead of testing all bits. This keeps the order
          // of the pulses for each weight, but the threads do not need to wait for the pulses of
          // the others.

          while (true) {
            // When out_chop_prob == 0, skip all WO bits that do not belong to this thread's
            // column/row (even on words where our own column/row is hit once). This keeps longer
            // unbroken pulse runs for lockstep fastNormalPair and avoids no-op RPU_SAVE_WEIGHT_OUTPUT.
            if (!has_out_chop && weight_output_signal != 0) {
              int n_until_output = wo_in_index - val_weight_output;
              if (n_until_output < 0) {
                n_until_output += wo_in_size;
              }
              const int n_rem = __popc(weight_output_signal);
              if (n_until_output >= n_rem) {
                i_weight_output += n_rem;
                val_weight_output += n_rem;
                if (val_weight_output >= wo_in_size) { // never more than once, as n_rem < wo_in_size
                  val_weight_output -= wo_in_size;
                }
                weight_output_signal = 0;
              } else if (n_until_output > 0) {
                i_weight_output += n_until_output;
                val_weight_output = wo_in_index;
                for (int s = 0; s < n_until_output; s++) {
                  weight_output_signal &= weight_output_signal - 1;
                }
              }
            }

            // all bits up to (and including) the bit of the next weight output
            const uint32_t until_output = weight_output_signal ^ (weight_output_signal - 1);
            uint32_t bits = n & until_output;
            if (bits != 0) {
              const uint32_t neg_mask =
                  (chop_mode == 0) ? negative : (current_chop_neg ? ~negative : negative);
              if constexpr (kCanApplyOne) {
                if (isActiveFunctor(up_fun, 0)) {
                  if (!modified) {
                    enterWeightFunctor(up_fun, w, par_4, par_2, par_1, 0);
                    modified = true;
                  }
                  applyPulseBits<has_noise>(
                      up_fun, w, bits, neg_mask, par_4, par_2, global_par, noise_std_dw,
                      local_state);
                }
              } else {
                modified = true;
#pragma unroll 1
                for (; bits != 0; bits &= bits - 1) {
                  const int i_bit = __ffs(bits) - 1;
                  uint32_t bit_neg = (neg_mask >> i_bit) & 1u;
                  up_fun(
                      w, 1, bit_neg, par_4, par_2, par_1, global_par, global_params_count,
                      noise_std_dw, local_state);
                }
              }
            }
            if (weight_output_signal == 0) {
              break;
            }
            n &= ~until_output;
            weight_output_signal &= weight_output_signal - 1;

            RPU_SAVE_WEIGHT_OUTPUT;
          }
        } else { // not BO64 (uint32 or implicit float): n is already the pulse count
          if (n > 0) {
            modified = true;
            if constexpr (chop_mode > 0) {
              negative = ((negative > 0) != current_chop_neg) ? 1 : 0;
            }
            up_fun(
                w, n, negative, par_4, par_2, par_1, global_par, global_params_count, noise_std_dw,
                local_state);
          }

          if (weight_output_signal) {

            RPU_SAVE_WEIGHT_OUTPUT;
          }
        }
      } // batch

    } // within range
  } // batch strides

  if (within_range) {
    if (modified) {
      if constexpr (kIsBo64 && kCanApplyOne) {
        weights[idx] = getApparentWeightFunctor(up_fun, w, par_2, par_1, 0);
      } else {
        weights[idx] = w;
        if (use_par_1) {
          params_1[idx] = par_1;
        }
      }
    }
    if constexpr (chop_mode == 1) {
      if (wo_column) {
        if (d_index == 0 && x_chopper_out) {
          x_chopper_out[x_index] = x_chop;
        }
      } else {
        if (x_index == 0 && d_chopper_out) {
          d_chopper_out[d_index] = d_chop;
        }
      }
    } else if constexpr (chop_mode == 2) {
      if (d_index == 0 && x_chopper_out) {
        x_chopper_out[x_index] = x_chop;
      }
      if (x_index == 0 && d_chopper_out) {
        d_chopper_out[d_index] = d_chop;
      }
    }
  }
  RPU_UWBS_CLOSE_STRIDE_LOOP;
}

/* Pulse counter*/
template <typename T, int one_sided, typename count_t, bool x_trans, bool d_trans>
__global__ void kernelPulseCounter(
    uint64_t *pos_pulses,
    uint64_t *neg_pulses,
    count_t *x_counts,
    int x_size,
    count_t *d_counts,
    int d_size,
    int nK32_in,
    int m_batch_in,
    kagg_t *Kn = nullptr) {
  int m_batch = m_batch_in;
  if (Kn != nullptr) {
    m_batch = ((*Kn) + 31) / 32; // overwrite m_batch in case of BO64 UBLM
  }
  volatile unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  const int total_threads = blockDim.x * gridDim.x;

  const int xsz = x_size;
  const int dsz = d_size;
  const int sz = xsz * dsz;
  const int nK32 = nK32_in;
  count_t *xptr, *dptr;

  uint64_t n_pos = 0;
  uint64_t n_neg = 0;

  const int x_count_offset = xsz * nK32;
  const int d_count_offset = dsz * nK32;

  for (int i_stride = 0; i_stride < sz; i_stride += total_threads) {

    int idx = tid + i_stride;

    if (idx < sz) { // stride over all elements of W

      int dIdx = idx % dsz; // first d
      int xIdx = idx / dsz;

      n_pos = pos_pulses[idx];
      n_neg = neg_pulses[idx];

      uint32_t sum_n = 0;
      uint32_t last_negative = 0;

      for (int i_batch = 0; i_batch < m_batch; i_batch++) {

        xptr = &x_counts[getIdxToLoad<x_trans>(i_batch, xIdx, xsz, m_batch, x_count_offset)];
        dptr = &d_counts[getIdxToLoad<d_trans>(i_batch, dIdx, dsz, m_batch, d_count_offset)];

        bool mixed;
        uint32_t negative;
        uint32_t n;

        getNfromCount<one_sided, count_t>(n, negative, mixed, xptr, dptr, nK32, xsz, dsz);

        if (mixed) {
          for (int i_bit = 0; i_bit < 32; i_bit++) {
            uint32_t bit_n = testBit(n, i_bit) ? 1 : 0;
            if (bit_n != 0) {
              uint32_t bit_neg = testBit(negative, i_bit) ? 1 : 0;
              if (bit_neg == last_negative) {
                sum_n += 1;
              } else {
                if (sum_n > 0) {
                  if (last_negative) {
                    n_neg += sum_n;
                  } else {
                    n_pos += sum_n;
                  }
                }
                sum_n = 1;
                last_negative = bit_neg;
              }
            }
          }
        } else {
          if ((n == 0) || (last_negative == negative)) {
            sum_n += n;
          } else {
            if (sum_n > 0) {
              if (last_negative) {
                n_neg += sum_n;
              } else {
                n_pos += sum_n;
              }
            }
            sum_n = n;
            last_negative = negative;
          }
        }

      } // batch
      // last update
      if (sum_n > 0) {
        if (last_negative) {
          n_neg += sum_n;
        } else {
          n_pos += sum_n;
        }
      }
      pos_pulses[idx] = n_pos;
      neg_pulses[idx] = n_neg;
    }
  }
}

} // namespace RPU
#undef RPU_SAVE_WEIGHT_OUTPUT
#undef RPU_FUNCTOR_LOAD_PARAMS
#undef RPU_FUNCTOR_LOAD_STATE
#undef RPU_UPDATE_WITH_SUM_N_INNER
#undef RPU_UPDATE_WITH_SUM_N_INNER_BOUND_CHECK
#undef RPU_UWBS_DEF_AND_STRIDE_LOOP
#undef RPU_UWBS_READ_INTO_SHARED
#undef RPU_UWBS_LOAD_COUNTS_N
#undef RPU_UWBS_CLOSE_STRIDE_LOOP
#undef RPU_FUNCTOR_INIT_VARS
#undef D_BLOCK_SIZE
#undef D_BLOCK_SIZE_BITS
