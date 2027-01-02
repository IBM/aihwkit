/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "math_util.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <time.h>

#ifdef RPU_USE_FASTRAND
#define RPU_MAX_RAND_RANGE 0x7FFF
#define RANDFUN fastrand
#include <stdint.h>
typedef int_fast16_t randomint_t;
#else
#define RANDFUN rand
#define RPU_MAX_RAND_RANGE RAND_MAX
typedef int randomint_t;
#endif

// NEED TO BE 0x7FFF for FASTRAND!!!
#define FIXED_LIST_SIZE 32768
#define FIXED_LIST_SIZE_MSK 0x7FFF
namespace RPU {

static randomint_t g_seed;

// Used to seed the generator.
inline void fast_srand(randomint_t seed) { g_seed = seed; }
// fastrand routine returns one integer, similar output value range as C lib.
inline randomint_t fastrand() {
  g_seed = (214013 * g_seed + 2531011);
  return (g_seed >> 16) & 0x7FFF;
}

/* Shared 128-layer Ziggurat tables for exact, fast standard-normal sampling (~1.5 KB total). */
struct ZigguratNormalTable {
  uint32_t kn[128];
  float wn[128];
  float fn[128];
  ZigguratNormalTable();
};
extern const ZigguratNormalTable g_ziggurat_normal_table;

/* High-quality, fast counter-free PRNG (xoshiro256++ + 128-layer Ziggurat normal) used for
   device construction (populate) and CPU stochastic operations. Zero heap allocation per RNG. */
template <typename T> class RealWorldRNG {
public:
  explicit RealWorldRNG(unsigned int seed);
  RealWorldRNG() : RealWorldRNG(0) {};

  void setSeed(unsigned int seed);

  FORCE_INLINE T sampleGauss() {
    const uint64_t u = nextU64();
    const int32_t hz = (int32_t)(u >> 32);
    const uint32_t iz = (uint32_t)(u & 127u);
    const uint32_t ahz = (hz >= 0) ? (uint32_t)hz : (uint32_t)(0u - (uint32_t)hz);
    if (ahz < g_ziggurat_normal_table.kn[iz]) {
      return (T)((float)hz * g_ziggurat_normal_table.wn[iz]);
    }
    return (T)sampleGaussSlow(hz, iz);
  };

  FORCE_INLINE T sampleUniform() {
    // 53-bit uniform in [0, 1)
    return (T)((double)(nextU64() >> 11) * (1.0 / 9007199254740992.0));
  };

private:
  static FORCE_INLINE uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

  FORCE_INLINE uint64_t nextU64() {
    const uint64_t result = rotl(s_[0] + s_[3], 23) + s_[0];
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
  }

  float sampleGaussSlow(int32_t hz, uint32_t iz);

  unsigned int seed_ = 0;
  uint64_t s_[4] = {0, 0, 0, 0};
};

/* Faster approximative RNG for CPU. This is used for everything
 else on the CPU. Note that GPU ALWAYS uses "real world
 random numbers !
*/
template <typename T> class RNG {

public:
  explicit RNG(unsigned int seed);
  RNG() : RNG<T>(0) {};
  ~RNG();

  RNG(const RNG<T> &);
  RNG<T> &operator=(const RNG<T> &);
  RNG(RNG<T> &&) noexcept;
  RNG<T> &operator=(RNG<T> &&) noexcept;

  friend void swap(RNG<T> &a, RNG<T> &b) noexcept {
    using std::swap;
    swap(a.gauss_list_size_, b.gauss_list_size_);
    swap(a.seed_, b.seed_);
    swap(a.gauss_numbers_list_, b.gauss_numbers_list_);
  }

  void generateNewList();
  void generateNewList(int list_size);

  void randomizeSeed();
  void setSeed(unsigned int seed);

  FORCE_INLINE randomint_t sample() { return RANDFUN(); }

  FORCE_INLINE T sampleUniform() { return (float)RANDFUN() / (float)RPU_MAX_RAND_RANGE; }

  FORCE_INLINE T sampleUniform(float min_max) {
    return (((float)RANDFUN() / (float)RPU_MAX_RAND_RANGE) - 0.5f) * 2.0f * min_max;
  }

  FORCE_INLINE T sampleUniform(float min_value, float max_value) {
    return (((float)RANDFUN() / (float)RPU_MAX_RAND_RANGE) * (max_value - min_value)) + min_value;
  }

  FORCE_INLINE T sampleGauss() {
    if (gauss_numbers_list_ == nullptr) {
      generateNewList();
    }
#ifdef RPU_USE_FASTRAND
#ifdef RPU_USE_FASTMOD
    return gauss_numbers_list_[RANDFUN()]; // assume 0x7FFF for list size
#else
    return gauss_numbers_list_[RANDFUN() % gauss_list_size_];
#endif
#else
#ifdef RPU_USE_FASTMOD
    return gauss_numbers_list_[RANDFUN() & FIXED_LIST_SIZE_MSK];
#else
    return gauss_numbers_list_[RANDFUN() % gauss_list_size_];
#endif
#endif
  }

private:
  int gauss_list_size_;
  unsigned int seed_;
  float *gauss_numbers_list_ = nullptr;
};

} // namespace RPU
