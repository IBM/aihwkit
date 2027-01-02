/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <cmath>
#include <cstdint>

namespace RPU {

enum class ProceduralParamsMode : int {
  Off = 0,
  On = 1,
  Auto = 2,
};

#ifdef __CUDACC__
#define RPU_PROC_HD __host__ __device__ __forceinline__
#else
#define RPU_PROC_HD inline
#endif

#ifdef __CUDA_ARCH__
#define RPU_PROC_CONSTEXPR
#else
#define RPU_PROC_CONSTEXPR constexpr
#endif

namespace procedural {

// Stream IDs partitioning independent per-weight RNG streams for Philox4x32-7.
constexpr uint32_t kStreamBase4 = 0u;
constexpr uint32_t kStreamCorrupt = 1u;
constexpr uint32_t kStreamAux = 2u;
constexpr uint32_t kStreamSynapse = 3u;

// Packed flag bits in ProceduralBaseParams::flags.
constexpr uint32_t kFlagEnforceConsistency = 1u << 0;
constexpr uint32_t kFlagDwMinLogNormal = 1u << 1;
constexpr uint32_t kFlagAdjustBoundsWithUpDown = 1u << 2;
constexpr uint32_t kFlagPerfectBias = 1u << 3;
constexpr uint32_t kFlagInvertParams = 1u << 4;
constexpr uint32_t kFlagHasDecay = 1u << 5;
constexpr uint32_t kFlagHasDiffusion = 1u << 6;
constexpr uint32_t kFlagHasResetBias = 1u << 7;
constexpr uint32_t kFlagHasCorrupt = 1u << 8;
constexpr uint32_t kFlagSoftBoundsRef = 1u << 9;
constexpr uint32_t kFlagSubtractSymmetryPoint = 1u << 10;

struct Philox4 {
  uint32_t v0;
  uint32_t v1;
  uint32_t v2;
  uint32_t v3;
};

RPU_PROC_HD RPU_PROC_CONSTEXPR uint64_t splitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

RPU_PROC_HD RPU_PROC_CONSTEXPR void mulhilo32(uint32_t a, uint32_t b, uint32_t &hi, uint32_t &lo) {
#ifdef __CUDA_ARCH__
  lo = a * b;
  hi = __umulhi(a, b);
#else
  const uint64_t p = (uint64_t)a * (uint64_t)b;
  lo = (uint32_t)p;
  hi = (uint32_t)(p >> 32);
#endif
}

// 7-round Philox4x32 counter-based PRNG (Salmon et al., SC11).
RPU_PROC_HD RPU_PROC_CONSTEXPR Philox4
philox4x32_7(uint64_t key_idx, uint32_t stream_id, uint64_t seed) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;

  uint32_t c0 = (uint32_t)(key_idx & 0xFFFFFFFFull);
  uint32_t c1 = (uint32_t)(key_idx >> 32);
  uint32_t c2 = stream_id;
  uint32_t c3 = 0u;

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
  uint32_t k1 = (uint32_t)(seed >> 32);

#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int r = 0; r < 7; ++r) {
    uint32_t hi0 = 0u;
    uint32_t lo0 = 0u;
    uint32_t hi1 = 0u;
    uint32_t lo1 = 0u;
    mulhilo32(kM0, c0, hi0, lo0);
    mulhilo32(kM1, c2, hi1, lo1);
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
    k0 += kW0;
    k1 += kW1;
  }
  return {c0, c1, c2, c3};
}

// Uniform float strictly in (0, 1) so logf(u) is always finite.
RPU_PROC_HD float u32ToUniformOpen(uint32_t x) {
  return ((float)x + 0.5f) * 2.3283064365386963e-10f;
}

RPU_PROC_HD void boxMullerPair(uint32_t u0_bits, uint32_t u1_bits, float &g0, float &g1) {
  const float u0 = u32ToUniformOpen(u0_bits);
  const float theta = 6.2831853071795864769f * u32ToUniformOpen(u1_bits);
  const float r = sqrtf(-2.0f * logf(u0));
  float s, c;
#ifdef __CUDA_ARCH__
  sincosf(theta, &s, &c);
#else
  s = sinf(theta);
  c = cosf(theta);
#endif
  g0 = r * c;
  g1 = r * s;
}

RPU_PROC_HD RPU_PROC_CONSTEXPR uint64_t canonicalKey(int d_idx, int x_idx, int x_size) {
  return (uint64_t)d_idx * (uint64_t)x_size + (uint64_t)x_idx;
}

// Compile-time regression guard: locks down SplitMix64, canonicalKey, stream IDs, and
// Philox4x32-7 outputs so accidental edits cannot silently invalidate saved procedural
// checkpoints or construction_seed reproducibility.
#ifndef __CUDA_ARCH__
namespace golden_check {
constexpr uint64_t kSeed42 = splitMix64(42ull);
constexpr uint64_t kKey = canonicalKey(3, 5, 13);
constexpr Philox4 kBase4 = philox4x32_7(kKey, kStreamBase4, kSeed42);
constexpr Philox4 kSynapse = philox4x32_7(kKey, kStreamSynapse, kSeed42);
static_assert(kSeed42 == 0xbdd732262feb6e95ull, "splitMix64(42) golden value changed");
static_assert(kKey == 44ull, "canonicalKey(3, 5, 13) golden value changed");
static_assert(
    kBase4.v0 == 0x78efc301u && kBase4.v1 == 0xb902d332u && kBase4.v2 == 0xb3021869u &&
        kBase4.v3 == 0x438780f3u,
    "philox4x32_7(kStreamBase4) golden vector changed");
static_assert(
    kSynapse.v0 == 0xfed69ba4u && kSynapse.v1 == 0x24b95871u && kSynapse.v2 == 0x723cde90u &&
        kSynapse.v3 == 0x0cea7b8bu,
    "philox4x32_7(kStreamSynapse) golden vector changed");
} // namespace golden_check
#endif

} // namespace procedural

// Trivially-copyable POD describing all base PulsedRPUDevice procedural parameters.
// Passed by value into CUDA kernels (~104 bytes in __constant__ parameter space).
struct ProceduralBaseParams {
  uint64_t seed = 0;
  int x_size = 0;
  int d_size = 0;

  float w_max = 0.0f;
  float w_max_dtod = 0.0f;
  float w_min = 0.0f;
  float w_min_dtod = 0.0f;

  float dw_min = 0.0f;
  float dw_min_dtod = 0.0f;
  float up_down = 0.0f;
  float up_down_dtod = 0.0f;

  float adjust_bounds_with_up_down_dev = 0.0f;
  float corrupt_devices_prob = 0.0f;
  float corrupt_devices_range = 0.0f;

  float lifetime = 0.0f;
  float lifetime_dtod = 0.0f;
  float diffusion = 0.0f;
  float diffusion_dtod = 0.0f;
  float reset = 0.0f;
  float reset_dtod = 0.0f;

  // SoftBoundsReference optional adjustments mirrored here so auxiliary kernels
  // (clipWeights, decayWeights, diffuseWeights, resetCols, onSetWeights) match exactly.
  float slope_up_dtod = 0.0f;
  float slope_down_dtod = 0.0f;

  uint32_t flags = 0u;

  RPU_PROC_HD bool enforceConsistency() const {
    return (flags & procedural::kFlagEnforceConsistency) != 0u;
  }
  RPU_PROC_HD bool dwMinLogNormal() const { return (flags & procedural::kFlagDwMinLogNormal) != 0u; }
  RPU_PROC_HD bool adjustBoundsWithUpDown() const {
    return (flags & procedural::kFlagAdjustBoundsWithUpDown) != 0u;
  }
  RPU_PROC_HD bool perfectBias() const { return (flags & procedural::kFlagPerfectBias) != 0u; }
  RPU_PROC_HD bool invertParams() const { return (flags & procedural::kFlagInvertParams) != 0u; }
  RPU_PROC_HD bool hasDecay() const { return (flags & procedural::kFlagHasDecay) != 0u; }
  RPU_PROC_HD bool hasDiffusion() const { return (flags & procedural::kFlagHasDiffusion) != 0u; }
  RPU_PROC_HD bool hasResetBias() const { return (flags & procedural::kFlagHasResetBias) != 0u; }
  RPU_PROC_HD bool hasCorrupt() const { return (flags & procedural::kFlagHasCorrupt) != 0u; }
  RPU_PROC_HD bool isSoftBoundsRef() const {
    return (flags & procedural::kFlagSoftBoundsRef) != 0u;
  }
  RPU_PROC_HD bool subtractSymmetryPoint() const {
    return (flags & procedural::kFlagSubtractSymmetryPoint) != 0u;
  }
};

namespace procedural {

RPU_PROC_HD void applyInvertParam4(
    float &w_min, float &scale_down, float &w_max, float &scale_up) {
  const float tmp_s = scale_up;
  scale_up = scale_down;
  scale_down = tmp_s;
  const float tmp_b = w_max;
  w_max = -w_min;
  w_min = -tmp_b;
}

// Generates un-inverted Layer-1 base parameters (matching PulsedRPUDevice::populate).
RPU_PROC_HD void generateBaseParam4Raw(
    const ProceduralBaseParams &bp,
    int d_idx,
    int x_idx,
    float &w_min_val,
    float &sd_val,
    float &w_max_val,
    float &su_val) {
  const bool has_w_max_dtod = bp.w_max_dtod != 0.0f;
  const bool has_w_min_dtod = bp.w_min_dtod != 0.0f;
  const bool has_gain_dtod = bp.dw_min_dtod != 0.0f;
  const bool has_up_down_dtod = bp.up_down_dtod != 0.0f;

  float g_wmax = 0.0f;
  float g_wmin = 0.0f;
  float g_gain = 0.0f;
  float g_ud = 0.0f;

  const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
  if (has_w_max_dtod || has_w_min_dtod || has_gain_dtod || has_up_down_dtod) {
    const Philox4 r = philox4x32_7(key, kStreamBase4, bp.seed);
    if (has_w_max_dtod || has_w_min_dtod) {
      boxMullerPair(r.v0, r.v1, g_wmax, g_wmin);
    }
    if (has_gain_dtod || has_up_down_dtod) {
      boxMullerPair(r.v2, r.v3, g_gain, g_ud);
    }
  }

  w_max_val = has_w_max_dtod ? bp.w_max * (1.0f + bp.w_max_dtod * g_wmax) : bp.w_max;
  w_min_val = has_w_min_dtod ? bp.w_min * (1.0f + bp.w_min_dtod * g_wmin) : bp.w_min;

  float gain = 1.0f;
  if (has_gain_dtod) {
    gain = bp.dwMinLogNormal() ? expf(bp.dw_min_dtod * g_gain) : (1.0f + bp.dw_min_dtod * g_gain);
  }

  const float up_bias = bp.up_down > 0.0f ? 0.0f : bp.up_down;
  const float down_bias = bp.up_down > 0.0f ? -bp.up_down : 0.0f;
  const float r_ud = has_up_down_dtod ? (bp.up_down_dtod * g_ud) : 0.0f;
  su_val = (up_bias + gain + r_ud) * bp.dw_min;
  sd_val = (down_bias + gain - r_ud) * bp.dw_min;

  if (bp.enforceConsistency()) {
    su_val = fabsf(su_val);
    sd_val = fabsf(sd_val);
    if (w_min_val > w_max_val) {
      const float tmp = w_min_val;
      w_min_val = w_max_val;
      w_max_val = tmp;
    }
    w_max_val = fabsf(w_max_val);
    w_min_val = -fabsf(w_min_val);
  } else {
    if (w_min_val > w_max_val) {
      const float m = w_max_val + (w_min_val - w_max_val) * 0.5f;
      w_max_val = m;
      w_min_val = m;
    }
  }

  if (bp.adjustBoundsWithUpDown()) {
    if (w_min_val > w_max_val) {
      const float tmp = w_min_val;
      w_min_val = w_max_val;
      w_max_val = tmp;
    }
    const float up_down_alpha = su_val / (su_val + sd_val);
    const float mm = w_max_val - w_min_val;
    float new_min_bound = 0.0f;
    const float dev = bp.adjust_bounds_with_up_down_dev;
    if (dev > 0.0f) {
      new_min_bound = -((tanhf((up_down_alpha - 0.5f) / dev) + 1.0f) * 0.5f) * mm;
    } else {
      if (up_down_alpha < 0.5f) {
        new_min_bound = 0.0f;
      } else if (up_down_alpha == 0.5f) {
        new_min_bound = -mm * 0.5f;
      } else {
        new_min_bound = -mm;
      }
    }
    w_min_val = new_min_bound;
    w_max_val = new_min_bound + mm;
  }

  if (bp.hasCorrupt()) {
    const Philox4 rc = philox4x32_7(key, kStreamCorrupt, bp.seed);
    if (bp.corrupt_devices_prob > u32ToUniformOpen(rc.v0)) {
      const float cr = fabsf(bp.corrupt_devices_range);
      const float lo = (w_max_val < w_min_val) ? w_max_val : w_min_val;
      const float hi = (w_max_val > w_min_val) ? w_max_val : w_min_val;
      const float mn = (lo > -cr) ? lo : -cr;
      const float mx = (hi < cr) ? hi : cr;
      const float val = mn + (mx - mn) * u32ToUniformOpen(rc.v1);
      w_max_val = val;
      w_min_val = val;
      su_val = 0.0f;
      sd_val = 0.0f;
    }
  }

  if (bp.perfectBias() && (x_idx == bp.x_size - 1)) {
    su_val = bp.dw_min;
    sd_val = bp.dw_min;
    w_min_val = 100.0f * bp.w_min;
    w_max_val = 100.0f * bp.w_max;
  }
}

// Applies SoftBoundsReference slope_*_dtod bound adjustments and computes symmetry point shift.
// Returns symmetry point shift `sp` (0.0f unless subtract_symmetry_point is active and valid).
RPU_PROC_HD float applySoftBoundsRefAdjust(
    const ProceduralBaseParams &bp,
    uint64_t key,
    float &w_min,
    float sd,
    float &w_max,
    float su,
    float &g_ref_out,
    bool need_ref_gauss) {
  const bool has_sd_dtod = bp.slope_down_dtod != 0.0f;
  const bool has_su_dtod = bp.slope_up_dtod != 0.0f;
  float g_sd = 0.0f;
  float g_su = 0.0f;
  g_ref_out = 0.0f;

  if (has_sd_dtod || has_su_dtod || need_ref_gauss) {
    const Philox4 rs = philox4x32_7(key, kStreamSynapse, bp.seed);
    if (has_sd_dtod || has_su_dtod) {
      boxMullerPair(rs.v0, rs.v1, g_sd, g_su);
    }
    if (need_ref_gauss) {
      float dummy = 0.0f;
      boxMullerPair(rs.v2, rs.v3, g_ref_out, dummy);
    }
  }

  if (w_max > 0.0f && w_min < 0.0f && (has_sd_dtod || has_su_dtod)) {
    if (has_sd_dtod) {
      float slope_down = -sd / w_min;
      slope_down *= fabsf(1.0f + bp.slope_down_dtod * g_sd);
      w_min = (sd > 0.0f) ? (-sd / slope_down) : w_min;
    }
    if (has_su_dtod) {
      float slope_up = su / w_max;
      slope_up *= fabsf(1.0f + bp.slope_up_dtod * g_su);
      w_max = (su > 0.0f) ? (su / slope_up) : w_max;
    }
  }

  float sp = 0.0f;
  if (bp.subtractSymmetryPoint()) {
    const bool has_sp = (su > 0.0f) == (sd > 0.0f);
    if (has_sp && w_max > 0.0f && w_min < 0.0f) {
      sp = (su - sd) / (su / w_max - sd / w_min);
    }
  }
  return sp;
}

// Generates only final Layer-1 weight bounds (w_min, w_max) when bounds do not depend on
// step sizes (i.e. !adjustBoundsWithUpDown and no SoftBoundsReference slope_*_dtod).
// Bit-for-bit identical to generateBaseParam4's (w_min, w_max) while skipping gain/up_down draws.
RPU_PROC_HD void generateBaseBoundsOnly(
    const ProceduralBaseParams &bp,
    int d_idx,
    int x_idx,
    float &w_min_val,
    float &w_max_val) {
  if (bp.perfectBias() && (x_idx == bp.x_size - 1)) {
    w_min_val = 100.0f * bp.w_min;
    w_max_val = 100.0f * bp.w_max;
  } else {
    const bool has_w_max_dtod = bp.w_max_dtod != 0.0f;
    const bool has_w_min_dtod = bp.w_min_dtod != 0.0f;
    const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);

    float g_wmax = 0.0f;
    float g_wmin = 0.0f;
    if (has_w_max_dtod || has_w_min_dtod) {
      const Philox4 r = philox4x32_7(key, kStreamBase4, bp.seed);
      boxMullerPair(r.v0, r.v1, g_wmax, g_wmin);
    }

    w_max_val = has_w_max_dtod ? bp.w_max * (1.0f + bp.w_max_dtod * g_wmax) : bp.w_max;
    w_min_val = has_w_min_dtod ? bp.w_min * (1.0f + bp.w_min_dtod * g_wmin) : bp.w_min;

    if (bp.enforceConsistency()) {
      if (w_min_val > w_max_val) {
        const float tmp = w_min_val;
        w_min_val = w_max_val;
        w_max_val = tmp;
      }
      w_max_val = fabsf(w_max_val);
      w_min_val = -fabsf(w_min_val);
    } else if (w_min_val > w_max_val) {
      const float m = w_max_val + (w_min_val - w_max_val) * 0.5f;
      w_max_val = m;
      w_min_val = m;
    }

    if (bp.hasCorrupt()) {
      const Philox4 rc = philox4x32_7(key, kStreamCorrupt, bp.seed);
      if (bp.corrupt_devices_prob > u32ToUniformOpen(rc.v0)) {
        const float cr = fabsf(bp.corrupt_devices_range);
        const float lo = (w_max_val < w_min_val) ? w_max_val : w_min_val;
        const float hi = (w_max_val > w_min_val) ? w_max_val : w_min_val;
        const float mn = (lo > -cr) ? lo : -cr;
        const float mx = (hi < cr) ? hi : cr;
        const float val = mn + (mx - mn) * u32ToUniformOpen(rc.v1);
        w_max_val = val;
        w_min_val = val;
      }
    }
  }

  if (bp.invertParams()) {
    const float tmp_b = w_max_val;
    w_max_val = -w_min_val;
    w_min_val = -tmp_b;
  }
}

// Generates final Layer-1 param4 (including SoftBoundsReference bound adjustment & inversion).
RPU_PROC_HD void generateBaseParam4(
    const ProceduralBaseParams &bp,
    int d_idx,
    int x_idx,
    float &w_min,
    float &scale_down,
    float &w_max,
    float &scale_up) {
  generateBaseParam4Raw(bp, d_idx, x_idx, w_min, scale_down, w_max, scale_up);
  if (bp.isSoftBoundsRef() && (bp.slope_down_dtod != 0.0f || bp.slope_up_dtod != 0.0f)) {
    float dummy_ref = 0.0f;
    const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
    applySoftBoundsRefAdjust(bp, key, w_min, scale_down, w_max, scale_up, dummy_ref, false);
  }
  if (bp.invertParams()) {
    applyInvertParam4(w_min, scale_down, w_max, scale_up);
  }
}

// Generates auxiliary per-weight scalars (decay_scale, diffusion_rate, reset_bias).
// Includes SoftBoundsReference symmetry-point shift on reset_bias when active.
RPU_PROC_HD void generateBaseAux(
    const ProceduralBaseParams &bp,
    int d_idx,
    int x_idx,
    float &decay_scale,
    float &diffusion_rate,
    float &reset_bias) {
  const bool has_diff = bp.hasDiffusion();
  const bool has_diff_dtod = has_diff && (bp.diffusion_dtod != 0.0f);
  const bool has_reset = bp.hasResetBias();
  const bool has_reset_dtod = has_reset && (bp.reset_dtod != 0.0f);
  const bool has_decay = bp.hasDecay();
  const bool has_decay_dtod = has_decay && (bp.lifetime_dtod != 0.0f);

  float g_diff = 0.0f;
  float g_reset = 0.0f;
  float g_life = 0.0f;
  float g_unused = 0.0f;

  const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
  if (has_diff_dtod || has_reset_dtod || has_decay_dtod) {
    const Philox4 ra = philox4x32_7(key, kStreamAux, bp.seed);
    if (has_diff_dtod || has_reset_dtod) {
      boxMullerPair(ra.v0, ra.v1, g_diff, g_reset);
    }
    if (has_decay_dtod) {
      boxMullerPair(ra.v2, ra.v3, g_life, g_unused);
    }
  }

  if (has_diff) {
    diffusion_rate =
        has_diff_dtod ? fabsf(bp.diffusion * (1.0f + bp.diffusion_dtod * g_diff)) : bp.diffusion;
  } else {
    diffusion_rate = 0.0f;
  }

  if (has_reset) {
    reset_bias = has_reset_dtod ? (bp.reset + bp.reset_dtod * g_reset) : bp.reset;
  } else {
    reset_bias = 0.0f;
  }

  if (has_decay) {
    const float t =
        has_decay_dtod ? bp.lifetime * (1.0f + bp.lifetime_dtod * g_life) : bp.lifetime;
    decay_scale = (t > 1.0f) ? (1.0f - (1.0f / t)) : 0.0f;
  } else {
    decay_scale = 1.0f;
  }

  if (bp.isSoftBoundsRef() && bp.subtractSymmetryPoint()) {
    float w_min, sd, w_max, su, dummy_ref;
    generateBaseParam4Raw(bp, d_idx, x_idx, w_min, sd, w_max, su);
    const float sp =
        applySoftBoundsRefAdjust(bp, key, w_min, sd, w_max, su, dummy_ref, false);
    reset_bias += sp;
  }
}

// Combined helper for auxiliary weight ops (clipWeights, decayWeights, diffuseWeights, resetCols,
// onSetWeights): generates exact bounds and aux scalars in a single pass.
RPU_PROC_HD void generateWeightBoundsAndAux(
    const ProceduralBaseParams &bp,
    int d_idx,
    int x_idx,
    float &w_min,
    float &w_max,
    float &decay_scale,
    float &diffusion_rate,
    float &reset_bias) {
  float sd, su;
  generateBaseParam4Raw(bp, d_idx, x_idx, w_min, sd, w_max, su);

  const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
  float sp = 0.0f;
  if (bp.isSoftBoundsRef() &&
      (bp.slope_down_dtod != 0.0f || bp.slope_up_dtod != 0.0f || bp.subtractSymmetryPoint())) {
    float dummy_ref = 0.0f;
    sp = applySoftBoundsRefAdjust(bp, key, w_min, sd, w_max, su, dummy_ref, false);
  }
  if (bp.invertParams()) {
    applyInvertParam4(w_min, sd, w_max, su);
  }

  const bool has_diff = bp.hasDiffusion();
  const bool has_diff_dtod = has_diff && (bp.diffusion_dtod != 0.0f);
  const bool has_reset = bp.hasResetBias();
  const bool has_reset_dtod = has_reset && (bp.reset_dtod != 0.0f);
  const bool has_decay = bp.hasDecay();
  const bool has_decay_dtod = has_decay && (bp.lifetime_dtod != 0.0f);

  float g_diff = 0.0f;
  float g_reset = 0.0f;
  float g_life = 0.0f;
  float g_unused = 0.0f;
  if (has_diff_dtod || has_reset_dtod || has_decay_dtod) {
    const Philox4 ra = philox4x32_7(key, kStreamAux, bp.seed);
    if (has_diff_dtod || has_reset_dtod) {
      boxMullerPair(ra.v0, ra.v1, g_diff, g_reset);
    }
    if (has_decay_dtod) {
      boxMullerPair(ra.v2, ra.v3, g_life, g_unused);
    }
  }

  diffusion_rate = has_diff
                       ? (has_diff_dtod ? fabsf(bp.diffusion * (1.0f + bp.diffusion_dtod * g_diff))
                                        : bp.diffusion)
                       : 0.0f;
  reset_bias =
      (has_reset ? (has_reset_dtod ? (bp.reset + bp.reset_dtod * g_reset) : bp.reset) : 0.0f) + sp;
  if (has_decay) {
    const float t =
        has_decay_dtod ? bp.lifetime * (1.0f + bp.lifetime_dtod * g_life) : bp.lifetime;
    decay_scale = (t > 1.0f) ? (1.0f - (1.0f / t)) : 0.0f;
  } else {
    decay_scale = 1.0f;
  }
}

// Empty Layer-2 policy for devices that only use param4 (ConstantStep, ExpStep, PiecewiseStep).
struct NoExtraParamGen {
  static constexpr bool kHasParam2 = false;

  RPU_PROC_HD void generate(
      const ProceduralBaseParams &bp,
      int d_idx,
      int x_idx,
      float &w_min,
      float &scale_down,
      float &w_max,
      float &scale_up,
      float &p2_x,
      float &p2_y) const {
    generateBaseParam4(bp, d_idx, x_idx, w_min, scale_down, w_max, scale_up);
    p2_x = 0.0f;
    p2_y = 0.0f;
  }
};

// Layer-2 policy for SoftBoundsReferenceRPUDevice (par_2.x = w_reference, par_2.y = 0).
struct SoftBoundsRefParamGen {
  static constexpr bool kHasParam2 = true;
  float reference_mean = 0.0f;
  float reference_std = 0.0f;

  RPU_PROC_HD void generate(
      const ProceduralBaseParams &bp,
      int d_idx,
      int x_idx,
      float &w_min,
      float &scale_down,
      float &w_max,
      float &scale_up,
      float &p2_x,
      float &p2_y) const {
    generateBaseParam4Raw(bp, d_idx, x_idx, w_min, scale_down, w_max, scale_up);
    const bool has_ref_std = reference_std != 0.0f;
    const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
    float g_ref = 0.0f;
    const float sp =
        applySoftBoundsRefAdjust(bp, key, w_min, scale_down, w_max, scale_up, g_ref, has_ref_std);
    float w_ref = has_ref_std ? (reference_mean + reference_std * g_ref) : reference_mean;
    w_ref += sp;
    if (bp.invertParams()) {
      applyInvertParam4(w_min, scale_down, w_max, scale_up);
      w_ref = -w_ref;
    }
    p2_x = w_ref;
    p2_y = 0.0f;
  }
};

// Layer-2 policy for LinearStepRPUDevice / SoftBoundsRPUDevice
// (par_2.x = w_slope_down, par_2.y = w_slope_up).
struct LinearStepParamGen {
  static constexpr bool kHasParam2 = true;
  float ls_decrease_up = 0.0f;
  float ls_decrease_down = 0.0f;
  float ls_decrease_up_dtod = 0.0f;
  float ls_decrease_down_dtod = 0.0f;
  float ls_reverse_offset = 0.0f;
  uint32_t ls_flags = 0u;

  static constexpr uint32_t kAllowIncSlope = 1u << 0;
  static constexpr uint32_t kMeanBoundRef = 1u << 1;
  static constexpr uint32_t kReverseUp = 1u << 2;
  static constexpr uint32_t kReverseDown = 1u << 3;

  RPU_PROC_HD void generate(
      const ProceduralBaseParams &bp,
      int d_idx,
      int x_idx,
      float &w_min,
      float &scale_down,
      float &w_max,
      float &scale_up,
      float &p2_x,
      float &p2_y) const {
    generateBaseParam4Raw(bp, d_idx, x_idx, w_min, scale_down, w_max, scale_up);

    const bool has_up_dtod = ls_decrease_up_dtod != 0.0f;
    const bool has_down_dtod = ls_decrease_down_dtod != 0.0f;
    float g_up = 0.0f;
    float g_down = 0.0f;
    if (has_up_dtod || has_down_dtod) {
      const uint64_t key = canonicalKey(d_idx, x_idx, bp.x_size);
      const Philox4 rs = philox4x32_7(key, kStreamSynapse, bp.seed);
      boxMullerPair(rs.v0, rs.v1, g_up, g_down);
    }

    float dec_up = has_up_dtod ? (ls_decrease_up + ls_decrease_up_dtod * g_up) : ls_decrease_up;
    float dec_down =
        has_down_dtod ? (ls_decrease_down + ls_decrease_down_dtod * g_down) : ls_decrease_down;

    if ((ls_flags & kAllowIncSlope) == 0u) {
      dec_up = fabsf(dec_up);
      dec_down = fabsf(dec_down);
    }

    const bool mean_ref = (ls_flags & kMeanBoundRef) != 0u;
    const bool rev_up = (ls_flags & kReverseUp) != 0u;
    const bool rev_down = (ls_flags & kReverseDown) != 0u;
    const float w_ref_up =
        mean_ref ? (rev_up ? (bp.w_min - ls_reverse_offset) : bp.w_max)
                 : (rev_up ? (w_min - ls_reverse_offset) : w_max);
    const float w_ref_down =
        mean_ref ? (rev_down ? (bp.w_max + ls_reverse_offset) : bp.w_min)
                 : (rev_down ? (w_max + ls_reverse_offset) : w_min);

    float slope_up = (w_ref_up != 0.0f) ? (-dec_up * scale_up / w_ref_up) : 0.0f;
    float slope_down = (w_ref_down != 0.0f) ? (-dec_down * scale_down / w_ref_down) : 0.0f;

    if (bp.invertParams()) {
      applyInvertParam4(w_min, scale_down, w_max, scale_up);
      const float new_down = -slope_up;
      const float new_up = -slope_down;
      slope_down = new_down;
      slope_up = new_up;
    }
    p2_x = slope_down;
    p2_y = slope_up;
  }
};

} // namespace procedural
} // namespace RPU
