/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "rng.h"
#include "utility_functions.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <math.h>
#include <memory>
#include <random>
#include <time.h>

namespace RPU {

namespace {
inline uint64_t splitmix64(uint64_t &x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

std::atomic<uint64_t> g_rng_seed_counter{1};
} // namespace

ZigguratNormalTable::ZigguratNormalTable() {
  constexpr double m1 = 2147483648.0;
  double dn = 3.442619855899;
  double tn = dn;
  constexpr double vn = 9.91256303526217e-3;
  const double q = vn / std::exp(-0.5 * dn * dn);

  kn[0] = (uint32_t)((dn / q) * m1);
  kn[1] = 0u;
  wn[0] = (float)(q / m1);
  wn[127] = (float)(dn / m1);
  fn[0] = 1.0f;
  fn[127] = (float)std::exp(-0.5 * dn * dn);

  for (int i = 126; i >= 1; --i) {
    dn = std::sqrt(-2.0 * std::log(vn / dn + std::exp(-0.5 * dn * dn)));
    kn[i + 1] = (uint32_t)((dn / tn) * m1);
    tn = dn;
    fn[i] = (float)std::exp(-0.5 * dn * dn);
    wn[i] = (float)(dn / m1);
  }
}

const ZigguratNormalTable g_ziggurat_normal_table;

/********************************************************/
/* RealWorldRNG                                         */
template <typename T> RealWorldRNG<T>::RealWorldRNG(unsigned int seed) { setSeed(seed); }

template <typename T> void RealWorldRNG<T>::setSeed(unsigned int seed) {
  uint64_t state_seed;
  if (!seed) {
    const uint64_t now =
        (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const uint64_t seq = g_rng_seed_counter.fetch_add(1, std::memory_order_relaxed);
    state_seed = now ^ (seq * 0x9e3779b97f4a7c15ULL);
    seed_ = (unsigned int)state_seed;
  } else {
    seed_ = seed;
    state_seed = (uint64_t)seed;
  }
  for (int i = 0; i < 4; ++i) {
    s_[i] = splitmix64(state_seed);
  }
}

template <typename T> float RealWorldRNG<T>::sampleGaussSlow(int32_t hz, uint32_t iz) {
  const auto &t = g_ziggurat_normal_table;
  constexpr float r = 3.442620f;
  for (;;) {
    const float x = (float)hz * t.wn[iz];
    if (iz == 0u) {
      float xx, yy;
      do {
        float u1 = (float)(nextU64() >> 40) * (1.0f / 16777216.0f);
        float u2 = (float)(nextU64() >> 40) * (1.0f / 16777216.0f);
        if (u1 <= 0.0f) {
          u1 = 1.0f / 16777216.0f;
        }
        if (u2 <= 0.0f) {
          u2 = 1.0f / 16777216.0f;
        }
        xx = -std::log(u1) * (1.0f / r);
        yy = -std::log(u2);
      } while (yy + yy < xx * xx);
      return (hz > 0) ? (r + xx) : -(r + xx);
    }
    const float u_accept = (float)(nextU64() >> 40) * (1.0f / 16777216.0f);
    if (t.fn[iz] + u_accept * (t.fn[iz - 1] - t.fn[iz]) < std::exp(-0.5f * x * x)) {
      return x;
    }
    const uint64_t u = nextU64();
    hz = (int32_t)(u >> 32);
    iz = (uint32_t)(u & 127u);
    const uint32_t ahz = (hz >= 0) ? (uint32_t)hz : (uint32_t)(0u - (uint32_t)hz);
    if (ahz < t.kn[iz]) {
      return (float)hz * t.wn[iz];
    }
  }
}

/********************************************************/
/* RNG                                                  */

template <typename T> RNG<T>::RNG(unsigned int rseed) : gauss_list_size_(FIXED_LIST_SIZE) {
  this->setSeed(rseed);
}

template <typename T> RNG<T>::~RNG() {
  if (gauss_numbers_list_ != nullptr) {
    delete[] gauss_numbers_list_;
    gauss_numbers_list_ = nullptr;
  }
}

/*********************************************************************************/
// copy constructor
template <typename T> RNG<T>::RNG(const RNG<T> &other) {
  // do never copy random numbers. Re-generate lazily only if sampleGauss() is called
  gauss_list_size_ = other.gauss_list_size_;
  this->setSeed(other.seed_);
}

// copy assignment
template <typename T> RNG<T> &RNG<T>::operator=(const RNG<T> &other) {
  RNG<T> tmp(other);
  swap(*this, tmp);
  return *this;
}
// move constructor
template <typename T> RNG<T>::RNG(RNG<T> &&other) noexcept { *this = std::move(other); }

// move assignment
template <typename T> RNG<T> &RNG<T>::operator=(RNG<T> &&other) noexcept {

  gauss_numbers_list_ = other.gauss_numbers_list_;
  other.gauss_numbers_list_ = nullptr;
  gauss_list_size_ = other.gauss_list_size_;
  seed_ = other.seed_;
  return *this;
}

template <typename T> void RNG<T>::randomizeSeed() {
  unsigned int seed =
      (unsigned int)std::chrono::high_resolution_clock::now().time_since_epoch().count();
  srand(seed);
  fast_srand((randomint_t)(rand() % RPU_MAX_RAND_RANGE));
  if (gauss_numbers_list_ != nullptr) {
    delete[] gauss_numbers_list_;
    gauss_numbers_list_ = nullptr;
  }
  seed_ = 0;
}

template <typename T> void RNG<T>::setSeed(unsigned int seed) {
  seed_ = seed;
  if (seed == 0) {
    randomizeSeed();
  } else {
    srand((randomint_t)seed);
    fast_srand((randomint_t)seed);
    if (gauss_numbers_list_ != nullptr) {
      delete[] gauss_numbers_list_;
      gauss_numbers_list_ = nullptr;
    }
  }
}

template <typename T> void RNG<T>::generateNewList() { generateNewList(gauss_list_size_); }
template <typename T> void RNG<T>::generateNewList(int list_size) {
#ifdef RPU_USE_FASTMOD
  if (list_size != FIXED_LIST_SIZE) {
    RPU_FATAL("Fast mode needs constant list size (" << FIXED_LIST_SIZE << ") got: " << list_size);
  }
#endif
  RealWorldRNG<float> generator(seed_);

  float *numbers = new float[list_size];

  for (int i = 0; i < list_size; ++i) {
    numbers[i] = generator.sampleGauss();
  }

  if (gauss_numbers_list_ != nullptr) {
    delete[] gauss_numbers_list_;
  }

  gauss_list_size_ = list_size;
  gauss_numbers_list_ = numbers;
}

template class RNG<float>;
template class RealWorldRNG<float>;
#ifdef RPU_USE_DOUBLE
template class RNG<double>;
template class RealWorldRNG<double>;
#endif
#ifdef RPU_USE_FP16
template class RNG<half_t>;
template class RealWorldRNG<half_t>;
#endif

} // namespace RPU
