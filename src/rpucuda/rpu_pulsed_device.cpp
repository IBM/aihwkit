/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "rpu_pulsed_device.h"
#include "math_util.h"
#include "utility_functions.h"
#include <limits>
#include <memory>

namespace RPU {

/******************************************************************************************/
/* PulsedRPUDeviceMetaParameter*/

template <typename T>
void PulsedRPUDeviceMetaParameter<T>::printToStream(std::stringstream &ss) const {
  if (this->_device_parameter_mode_manual) {
    ss << "\n\t Device parameters set manually\n";
  } else {
    ss << "\t granularity (calc.):\t" << this->calcWeightGranularity() << std::endl;
    if (this->construction_seed != 0) {
      ss << "\t construction_seed:\t" << this->construction_seed << std::endl;
    }
    ss << "\t enforce_consistency:\t" << std::boolalpha << enforce_consistency << std::endl;
    ss << "\t perfect_bias:\t\t" << std::boolalpha << perfect_bias << std::endl;

    ss << "\t dw_min:\t\t" << dw_min << "\t(dtod=" << dw_min_dtod;
    if (dw_min_dtod_log_normal) {
      ss << " [log-normal]";
    }
    ss << ", ctoc=" << dw_min_std << ")" << std::endl;

    ss << "\t up_down:\t\t" << up_down << "\t(dtod=" << up_down_dtod << ")" << std::endl;

    ss << "\t w min:\t\t\t" << w_min << "\t(dtod=" << w_min_dtod << ")" << std::endl;
    ss << "\t w max:\t\t\t" << w_max << "\t(dtod=" << w_max_dtod << ")" << std::endl;

    ss << "\t resets to:\t\t" << reset << "\t(dtod=" << reset_dtod << ", ctoc=" << this->reset_std
       << ")" << std::endl;

    if (this->implementsWriteNoise() && write_noise_std > (T)0.0) {
      ss << "\t write noise std:\t" << write_noise_std << std::endl;
    }

    if (this->lifetime > (T)0.0) {
      ss << "\t lifetime [decay]:\t" << this->lifetime << "\t(dtod=" << lifetime_dtod << ")"
         << std::endl;
    }

    if (corrupt_devices_prob > (T)0.0) {
      ss << "\t corrupt_devices_prob:\t" << corrupt_devices_prob << std::endl;
      ss << "\t corrupt_devices_range:\t" << corrupt_devices_range << std::endl;
    }

    if (adjust_bounds_with_up_down) {
      ss << "\t adjusted bounds with up/down (dev=" << adjust_bounds_with_up_down_dev << ")"
         << std::endl;
    }

    if (this->drift.nu > (T)0.0) {
      this->drift.printToStream(ss);
    }

    if (this->diffusion > (T)0.0) {
      ss << "\t diffusion:\t\t" << this->diffusion << "\t(dtod=" << diffusion_dtod << ")"
         << std::endl;
      this->flicker.printToStream(ss);
    }
    if (procedural_params != ProceduralParamsMode::Off) {
      ss << "\t procedural_params:\t"
         << (procedural_params == ProceduralParamsMode::On ? "on" : "auto") << std::endl;
    }
  }
}

template struct PulsedRPUDeviceMetaParameter<float>;
template class AbstractRPUDevice<float>;

#ifdef RPU_USE_DOUBLE
template struct PulsedRPUDeviceMetaParameter<double>;
template class AbstractRPUDevice<double>;
#endif
#ifdef RPU_USE_FP16
template struct PulsedRPUDeviceMetaParameter<half_t>;
template class AbstractRPUDevice<half_t>;
#endif

/******************************************************************************************/
/* PulsedRPUDevice*/

template <typename T> void PulsedRPUDevice<T>::initialize() { allocateContainers(); }

template <typename T> void PulsedRPUDevice<T>::allocateContainers() {

  freeStaticContainers();
  int d_sz = this->d_size_;
  int x_sz = this->x_size_;

  w_max_bound_ = Array_2D_Get<T>(d_sz, x_sz);
  w_min_bound_ = Array_2D_Get<T>(d_sz, x_sz);
  w_scale_up_ = Array_2D_Get<T>(d_sz, x_sz);
  w_scale_down_ = Array_2D_Get<T>(d_sz, x_sz);
  // Optional parameter arrays are allocated lazily only when non-default values are needed
  w_decay_scale_ = nullptr;
  w_diffusion_rate_ = nullptr;
  w_reset_bias_ = nullptr;

  // Row-major contiguous initialization of the 4 core arrays
  const int sz = this->size_;
  for (int i = 0; i < sz; ++i) {
    w_max_bound_[0][i] = std::numeric_limits<T>::max();
    w_min_bound_[0][i] = std::numeric_limits<T>::min();
    w_scale_up_[0][i] = (T)0.0;
    w_scale_down_[0][i] = (T)0.0;
  }
  containers_allocated_ = true;
}

template <typename T> T **PulsedRPUDevice<T>::ensureDecayScale() {
  if (w_decay_scale_ == nullptr) {
    w_decay_scale_ = Array_2D_Get<T>(this->d_size_, this->x_size_);
    for (int i = 0; i < this->size_; ++i) {
      w_decay_scale_[0][i] = (T)1.0;
    }
  }
  return w_decay_scale_;
}

template <typename T> T **PulsedRPUDevice<T>::ensureDiffusionRate() {
  if (w_diffusion_rate_ == nullptr) {
    w_diffusion_rate_ = Array_2D_Get<T>(this->d_size_, this->x_size_);
    for (int i = 0; i < this->size_; ++i) {
      w_diffusion_rate_[0][i] = (T)0.0;
    }
  }
  return w_diffusion_rate_;
}

template <typename T> T **PulsedRPUDevice<T>::ensureResetBias() {
  if (w_reset_bias_ == nullptr) {
    w_reset_bias_ = Array_2D_Get<T>(this->d_size_, this->x_size_);
    for (int i = 0; i < this->size_; ++i) {
      w_reset_bias_[0][i] = (T)0.0;
    }
  }
  return w_reset_bias_;
}

template <typename T> T **PulsedRPUDevice<T>::ensurePersistentWeights() {
  if (w_persistent_ == nullptr) {
    w_persistent_ = Array_2D_Get<T>(this->d_size_, this->x_size_);
    for (int i = 0; i < this->size_; ++i) {
      w_persistent_[0][i] = (T)0.0;
    }
  }
  return w_persistent_;
}

template <typename T> void PulsedRPUDevice<T>::freeStaticContainers() {

  if (containers_allocated_) {

    Array_2D_Free<T>(w_max_bound_);
    Array_2D_Free<T>(w_min_bound_);
    Array_2D_Free<T>(w_scale_up_);
    Array_2D_Free<T>(w_scale_down_);
    w_max_bound_ = nullptr;
    w_min_bound_ = nullptr;
    w_scale_up_ = nullptr;
    w_scale_down_ = nullptr;
    if (w_decay_scale_ != nullptr) {
      Array_2D_Free<T>(w_decay_scale_);
      w_decay_scale_ = nullptr;
    }
    if (w_diffusion_rate_ != nullptr) {
      Array_2D_Free<T>(w_diffusion_rate_);
      w_diffusion_rate_ = nullptr;
    }
    if (w_reset_bias_ != nullptr) {
      Array_2D_Free<T>(w_reset_bias_);
      w_reset_bias_ = nullptr;
    }

    containers_allocated_ = false;
  }
}

template <typename T> void PulsedRPUDevice<T>::freeContainers() {
  freeStaticContainers();
  if (w_persistent_ != nullptr) {
    Array_2D_Free<T>(w_persistent_);
    w_persistent_ = nullptr;
  }
}

// ctor
template <typename T>
PulsedRPUDevice<T>::PulsedRPUDevice(int x_sz, int d_sz, bool allocate_containers)
    : PulsedRPUDeviceBase<T>(x_sz, d_sz) {
  if (allocate_containers) {
    initialize();
  }
}

// template <typename T>
// PulsedRPUDevice<T>::
// PulsedRPUDevice(int x_sz, int d_sz, const PulsedRPUDeviceMetaParameter<T> * par,
// 		  RealWorldRNG<T> *rng)
// {
//   initialize(x_sz,d_sz);
//   populate(par,rng);
// }

// dtor
template <typename T> PulsedRPUDevice<T>::~PulsedRPUDevice() { freeContainers(); }

// copy construcutor
template <typename T>
PulsedRPUDevice<T>::PulsedRPUDevice(const PulsedRPUDevice<T> &other)
    : PulsedRPUDeviceBase<T>(other) {

  procedural_active_ = other.procedural_active_;
  procedural_seed_ = other.procedural_seed_;
  invert_params_ = other.invert_params_;

  const int sz = this->size_;
  if (other.containers_allocated_) {
    initialize();
    for (int i = 0; i < sz; ++i) {
      w_scale_up_[0][i] = other.w_scale_up_[0][i];
      w_scale_down_[0][i] = other.w_scale_down_[0][i];
      w_max_bound_[0][i] = other.w_max_bound_[0][i];
      w_min_bound_[0][i] = other.w_min_bound_[0][i];
    }
    if (other.w_decay_scale_ != nullptr) {
      ensureDecayScale();
      for (int i = 0; i < sz; ++i) {
        w_decay_scale_[0][i] = other.w_decay_scale_[0][i];
      }
    }
    if (other.w_diffusion_rate_ != nullptr) {
      ensureDiffusionRate();
      for (int i = 0; i < sz; ++i) {
        w_diffusion_rate_[0][i] = other.w_diffusion_rate_[0][i];
      }
    }
    if (other.w_reset_bias_ != nullptr) {
      ensureResetBias();
      for (int i = 0; i < sz; ++i) {
        w_reset_bias_[0][i] = other.w_reset_bias_[0][i];
      }
    }
  }
  if (other.w_persistent_ != nullptr) {
    ensurePersistentWeights();
    for (int i = 0; i < sz; ++i) {
      w_persistent_[0][i] = other.w_persistent_[0][i];
    }
  }
}

// copy assignment
template <typename T>
PulsedRPUDevice<T> &PulsedRPUDevice<T>::operator=(const PulsedRPUDevice<T> &other) {

  PulsedRPUDevice<T> tmp(other);
  swap(*this, tmp);
  return *this;
}

// move constructor
template <typename T> PulsedRPUDevice<T>::PulsedRPUDevice(PulsedRPUDevice<T> &&other) {

  *this = std::move(other);
}

// move assignment
template <typename T>
PulsedRPUDevice<T> &PulsedRPUDevice<T>::operator=(PulsedRPUDevice<T> &&other) {

  PulsedRPUDeviceBase<T>::operator=(std::move(other));

  containers_allocated_ = other.containers_allocated_;
  procedural_active_ = other.procedural_active_;
  procedural_seed_ = other.procedural_seed_;
  invert_params_ = other.invert_params_;

  // pointers
  w_scale_up_ = other.w_scale_up_;
  w_scale_down_ = other.w_scale_down_;

  w_max_bound_ = other.w_max_bound_;
  w_min_bound_ = other.w_min_bound_;

  w_decay_scale_ = other.w_decay_scale_;
  w_diffusion_rate_ = other.w_diffusion_rate_;
  w_reset_bias_ = other.w_reset_bias_;
  w_persistent_ = other.w_persistent_;

  // set pointers to null
  other.w_scale_up_ = nullptr;
  other.w_scale_down_ = nullptr;

  other.w_max_bound_ = nullptr;
  other.w_min_bound_ = nullptr;

  other.w_decay_scale_ = nullptr;
  other.w_diffusion_rate_ = nullptr;

  other.w_reset_bias_ = nullptr;
  other.w_persistent_ = nullptr;

  return *this;
}

template <typename T>
ProceduralBaseParams PulsedRPUDevice<T>::buildProceduralBaseParams() const {
  const auto &par = getPar();
  ProceduralBaseParams bp;
  bp.seed = procedural_seed_;
  bp.x_size = this->x_size_;
  bp.d_size = this->d_size_;
  bp.w_max = (float)par.w_max;
  bp.w_max_dtod = (float)par.w_max_dtod;
  bp.w_min = (float)par.w_min;
  bp.w_min_dtod = (float)par.w_min_dtod;
  bp.dw_min = (float)par.dw_min;
  bp.dw_min_dtod = (float)par.dw_min_dtod;
  bp.up_down = (float)par.up_down;
  bp.up_down_dtod = (float)par.up_down_dtod;
  bp.adjust_bounds_with_up_down_dev = (float)par.adjust_bounds_with_up_down_dev;
  bp.corrupt_devices_prob = (float)par.corrupt_devices_prob;
  bp.corrupt_devices_range = (float)par.corrupt_devices_range;
  bp.lifetime = (float)par.lifetime;
  bp.lifetime_dtod = (float)par.lifetime_dtod;
  bp.diffusion = (float)par.diffusion;
  bp.diffusion_dtod = (float)par.diffusion_dtod;
  bp.reset = (float)par.reset;
  bp.reset_dtod = (float)par.reset_dtod;
  bp.slope_up_dtod = 0.0f;
  bp.slope_down_dtod = 0.0f;

  uint32_t flags = 0u;
  if (par.enforce_consistency) {
    flags |= procedural::kFlagEnforceConsistency;
  }
  if (par.dw_min_dtod_log_normal) {
    flags |= procedural::kFlagDwMinLogNormal;
  }
  if (par.adjust_bounds_with_up_down) {
    flags |= procedural::kFlagAdjustBoundsWithUpDown;
  }
  if (par.perfect_bias) {
    flags |= procedural::kFlagPerfectBias;
  }
  if (invert_params_) {
    flags |= procedural::kFlagInvertParams;
  }
  if (par.lifetime > (T)0.0) {
    flags |= procedural::kFlagHasDecay;
  }
  if (par.diffusion > (T)0.0) {
    flags |= procedural::kFlagHasDiffusion;
  }
  if ((par.reset != (T)0.0) || (par.reset_dtod != (T)0.0)) {
    flags |= procedural::kFlagHasResetBias;
  }
  if (par.corrupt_devices_prob > (T)0.0) {
    flags |= procedural::kFlagHasCorrupt;
  }
  bp.flags = flags;
  return bp;
}

template <typename T>
void PulsedRPUDevice<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  PulsedRPUDeviceBase<T>::dumpExtra(extra, prefix);

  if (procedural_active_ || getPar().procedural_params != ProceduralParamsMode::Off) {
    RPU::state_t state;
    RPU::insert(state, "procedural_active", (int)procedural_active_);
    RPU::insert(state, "procedural_seed_lo", (uint64_t)(procedural_seed_ & 0xFFFFFFFFull));
    RPU::insert(state, "procedural_seed_hi", (uint64_t)(procedural_seed_ >> 32));
    RPU::insert(state, "invert_params", (int)invert_params_);
    RPU::insertWithPrefix(extra, state, prefix);
  }
}

template <typename T>
void PulsedRPUDevice<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  PulsedRPUDeviceBase<T>::loadExtra(extra, prefix, strict);

  auto state = RPU::selectWithPrefix(extra, prefix);
  if (state.count("procedural_active")) {
    int pa = 0;
    uint64_t slo = 0ull;
    uint64_t shi = 0ull;
    int inv = 0;
    RPU::load(state, "procedural_active", pa, false);
    RPU::load(state, "procedural_seed_lo", slo, false);
    RPU::load(state, "procedural_seed_hi", shi, false);
    RPU::load(state, "invert_params", inv, false);
    procedural_active_ = (pa != 0);
    procedural_seed_ = ((shi & 0xFFFFFFFFull) << 32) | (slo & 0xFFFFFFFFull);
    invert_params_ = (inv != 0);
    if (procedural_active_) {
      freeStaticContainers();
    } else if (!containers_allocated_) {
      allocateContainers();
    }
  }
}

template <typename T> void PulsedRPUDevice<T>::getDPNames(std::vector<std::string> &names) const {

  names.clear();
  names.push_back(std::string("max_bound"));
  names.push_back(std::string("min_bound"));
  names.push_back(std::string("dwmin_up"));
  names.push_back(std::string("dwmin_down"));
  names.push_back(std::string("decay_scales"));
  names.push_back(std::string("diffusion_rates"));
  if (!getPar().legacy_params) {
    names.push_back(std::string("reset_bias"));
    names.push_back(
        std::string(
            "drift_nu")); // we only save the nu, not the t/w0 etc. drift will thus reset at zero
  }
  if (getPar().usesPersistentWeight()) {
    names.push_back(std::string("persistent_weights"));
  }
}

template <typename T>
void PulsedRPUDevice<T>::getDeviceParameter(T **weights, std::vector<T *> &data_ptrs) {
  // note that memory (x_sz*d_sz per ptr) assumed to be initialized from outside !!
  UNUSED(weights);

  std::vector<std::string> names;
  getDPNames(names);

  if (data_ptrs.size() < names.size()) {
    RPU_FATAL("More data pointers expected");
  }
  int n_drift = 0;
  const bool legacy = getPar().legacy_params;
  const bool uses_pw = getPar().usesPersistentWeight();
  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    for (int d_idx = 0; d_idx < this->d_size_; ++d_idx) {
      const int row_off = d_idx * this->x_size_;
      for (int x_idx = 0; x_idx < this->x_size_; ++x_idx) {
        float w_min, sd, w_max, su, ds, df, rb;
        procedural::generateBaseParam4(bp, d_idx, x_idx, w_min, sd, w_max, su);
        procedural::generateBaseAux(bp, d_idx, x_idx, ds, df, rb);
        const int i = row_off + x_idx;
        int n = 0;
        data_ptrs[n++][i] = (T)w_max;
        data_ptrs[n++][i] = (T)w_min;
        data_ptrs[n++][i] = (T)su;
        data_ptrs[n++][i] = (T)sd;
        data_ptrs[n++][i] = (T)ds;
        data_ptrs[n++][i] = (T)df;
        if (!legacy) {
          data_ptrs[n++][i] = (T)rb;
          data_ptrs[n][i] = (T)0.0;
          n_drift = n++;
        }
        if (uses_pw) {
          data_ptrs[n++][i] = w_persistent_ ? w_persistent_[0][i] : (T)0.0;
        }
      }
    }
    if (!legacy && this->hasWDrifter()) {
      this->wdrifter_->getNu(data_ptrs[n_drift]);
    }
    return;
  }
  for (int i = 0; i < this->size_; ++i) {
    int n = 0;
    data_ptrs[n++][i] = w_max_bound_[0][i];
    data_ptrs[n++][i] = w_min_bound_[0][i];
    data_ptrs[n++][i] = w_scale_up_[0][i];
    data_ptrs[n++][i] = w_scale_down_[0][i];
    data_ptrs[n++][i] = w_decay_scale_ ? w_decay_scale_[0][i] : (T)1.0;
    data_ptrs[n++][i] = w_diffusion_rate_ ? w_diffusion_rate_[0][i] : (T)0.0;
    if (!legacy) {
      data_ptrs[n++][i] = w_reset_bias_ ? w_reset_bias_[0][i] : (T)0.0;
      data_ptrs[n][i] = (T)0.0;
      n_drift = n++;
    }
    if (uses_pw) {
      data_ptrs[n++][i] = w_persistent_ ? w_persistent_[0][i] : (T)0.0;
    }
  }
  if (!legacy && this->hasWDrifter()) {
    this->wdrifter_->getNu(data_ptrs[n_drift]);
  }
};

template <typename T>
void PulsedRPUDevice<T>::setDeviceParameter(T **out_weights, const std::vector<T *> &data_ptrs) {

  if (procedural_active_) {
    if (getPar().procedural_params == ProceduralParamsMode::On) {
      RPU_FATAL(
          "Cannot set device parameters when procedural_params is 'on'. "
          "Use procedural_params='auto' or 'off' to set custom per-weight device parameters.");
    }
    // Auto mode: materialize stored parameter arrays on first user mutation.
    allocateContainers();
    procedural_active_ = false;
  }

  std::vector<std::string> names;
  getDPNames(names);

  if (data_ptrs.size() < names.size()) {
    RPU_FATAL("more data pointers expected");
  }

  T dw_min = (T)0.0;
  const bool legacy = getPar().legacy_params;
  const bool uses_pw = getPar().usesPersistentWeight();
  const int idx_decay = 4;
  const int idx_diff = 5;
  const int idx_rb = legacy ? -1 : 6;
  const int n_drift = legacy ? 0 : 7;
  const int idx_pw = uses_pw ? (legacy ? 6 : 8) : -1;

  bool has_decay = false;
  bool has_diff = false;
  bool has_rb = false;
  for (int i = 0; i < this->size_; ++i) {
    w_max_bound_[0][i] = data_ptrs[0][i];
    w_min_bound_[0][i] = data_ptrs[1][i];
    w_scale_up_[0][i] = data_ptrs[2][i];   // assumed to be positive
    w_scale_down_[0][i] = data_ptrs[3][i]; // assumed to be positive
    if (data_ptrs[idx_decay][i] != (T)1.0) {
      has_decay = true;
    }
    if (data_ptrs[idx_diff][i] != (T)0.0) {
      has_diff = true;
    }
    if (!legacy && data_ptrs[idx_rb][i] != (T)0.0) {
      has_rb = true;
    }
    dw_min += ((T)fabsf(w_scale_up_[0][i]) + (T)fabsf(w_scale_down_[0][i])) / (T)2.0;
  }

  if (has_decay) {
    ensureDecayScale();
    for (int i = 0; i < this->size_; ++i) {
      w_decay_scale_[0][i] = data_ptrs[idx_decay][i];
    }
  } else if (w_decay_scale_ != nullptr) {
    Array_2D_Free<T>(w_decay_scale_);
    w_decay_scale_ = nullptr;
  }

  if (has_diff) {
    ensureDiffusionRate();
    for (int i = 0; i < this->size_; ++i) {
      w_diffusion_rate_[0][i] = data_ptrs[idx_diff][i];
    }
  } else if (w_diffusion_rate_ != nullptr) {
    Array_2D_Free<T>(w_diffusion_rate_);
    w_diffusion_rate_ = nullptr;
  }

  if (has_rb) {
    ensureResetBias();
    for (int i = 0; i < this->size_; ++i) {
      w_reset_bias_[0][i] = data_ptrs[idx_rb][i];
    }
  } else if (w_reset_bias_ != nullptr) {
    Array_2D_Free<T>(w_reset_bias_);
    w_reset_bias_ = nullptr;
  }

  if (uses_pw) {
    ensurePersistentWeights();
    for (int i = 0; i < this->size_; ++i) {
      w_persistent_[0][i] = data_ptrs[idx_pw][i];
    }
  }

  if (!getPar().legacy_params && this->hasWDrifter()) {
    this->wdrifter_->setNu(data_ptrs[n_drift]);
  }

  dw_min /= this->size_;
  // need dw_min for update management
  if ((T)fabsf(dw_min - getPar().dw_min) / getPar().dw_min > (T)2.0 * getPar().dw_min_dtod) {
    RPU_WARNING(
        "DW min seems to have changed during hidden parameter set. Will update parameter "
        "with estimated value.");
    getPar().dw_min = dw_min; //!! update par. Should be possible since unique
    this->setWeightGranularity(getPar().calcWeightGranularity());
  }

  // update the weights according to the bounds
  this->onSetWeights(out_weights);
};

template <typename T> int PulsedRPUDevice<T>::getHiddenWeightsCount() const {
  return getPar().usesPersistentWeight() ? 1 : 0;
}

template <typename T> std::vector<T> PulsedRPUDevice<T>::getHiddenWeightsData() const {
  if (!getPar().usesPersistentWeight()) {
    return std::vector<T>();
  }
  std::vector<T> data(this->size_, (T)0.0);
  if (w_persistent_ != nullptr) {
    for (int i = 0; i < this->size_; ++i) {
      data[i] = w_persistent_[0][i];
    }
  }
  return data;
}

template <typename T> void PulsedRPUDevice<T>::setHiddenWeights(const std::vector<T> &data) {
  /* hidden weights are expected in the usual row-major format (first x_size then d_size)*/
  int m = getHiddenWeightsCount();
  if (m == 0) {
    return;
  }
  if (data.size() != (size_t)this->size_ * m || m != 1) {
    RPU_FATAL("Size mismatch for hidden weights.");
  }
  // first this device's hidden weights
  ensurePersistentWeights();
  for (int i = 0; i < this->size_; i++) {
    w_persistent_[0][i] = data[i];
  }
}

/********************************************************************************/
/* compute functions  */

template <typename T> void PulsedRPUDevice<T>::decayWeights(T **weights, bool bias_no_decay) {

  // maybe a bit overkill to check the bounds...
  T *w = getPar().usesPersistentWeight() ? ensurePersistentWeights()[0] : weights[0];

  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    const bool has_decay = bp.hasDecay();
    const int last_col = this->x_size_ - 1;
    for (int d_idx = 0; d_idx < this->d_size_; ++d_idx) {
      const int row_off = d_idx * this->x_size_;
      for (int x_idx = 0; x_idx < this->x_size_; ++x_idx) {
        float w_min, w_max, ds, df, rb;
        procedural::generateWeightBoundsAndAux(bp, d_idx, x_idx, w_min, w_max, ds, df, rb);
        const int i = row_off + x_idx;
        if (has_decay) {
          const T s = (bias_no_decay && x_idx == last_col) ? (T)1.0 : (T)ds;
          w[i] = (w[i] - (T)rb) * s + (T)rb;
        }
        w[i] = MIN(w[i], (T)w_max);
        w[i] = MAX(w[i], (T)w_min);
      }
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *max_bound = w_max_bound_[0];
  T *min_bound = w_min_bound_[0];

  if (w_decay_scale_ == nullptr) {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *wd = w_decay_scale_[0];
  T *b = w_reset_bias_ ? w_reset_bias_[0] : nullptr;

  if (!bias_no_decay) {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      T bi = b ? b[i] : (T)0.0;
      w[i] = (w[i] - bi) * wd[i] + bi;
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  } else {
    const int last_col = this->x_size_ - 1; // x-major (ie row major)
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      T bi = b ? b[i] : (T)0.0;
      T s = (i % this->x_size_ == last_col) ? (T)1.0 : wd[i];
      w[i] = (w[i] - bi) * s + bi;
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  }
  applyUpdateWriteNoise(weights);
}

template <typename T>
void PulsedRPUDevice<T>::decayWeights(T **weights, T alpha, bool bias_no_decay) {

  // maybe a bit overkill to check the bounds...
  T *w = getPar().usesPersistentWeight() ? ensurePersistentWeights()[0] : weights[0];

  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    const bool has_decay = bp.hasDecay();
    const int last_col = this->x_size_ - 1;
    for (int d_idx = 0; d_idx < this->d_size_; ++d_idx) {
      const int row_off = d_idx * this->x_size_;
      for (int x_idx = 0; x_idx < this->x_size_; ++x_idx) {
        float w_min, w_max, ds, df, rb;
        procedural::generateWeightBoundsAndAux(bp, d_idx, x_idx, w_min, w_max, ds, df, rb);
        const int i = row_off + x_idx;
        if (has_decay) {
          const T s = (bias_no_decay && x_idx == last_col)
                          ? (T)1.0
                          : ((T)1.0 + alpha * ((T)ds - (T)1.0));
          w[i] = (w[i] - (T)rb) * s + (T)rb;
        }
        w[i] = MIN(w[i], (T)w_max);
        w[i] = MAX(w[i], (T)w_min);
      }
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *max_bound = w_max_bound_[0];
  T *min_bound = w_min_bound_[0];

  if (w_decay_scale_ == nullptr) {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *wd = w_decay_scale_[0];
  T *b = w_reset_bias_ ? w_reset_bias_[0] : nullptr;

  if (!bias_no_decay) {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      T bi = b ? b[i] : (T)0.0;
      T s = (T)1.0 + alpha * (wd[i] - (T)1.0);
      w[i] = (w[i] - bi) * s + bi;
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  } else {
    const int last_col = this->x_size_ - 1; // x-major (ie row major)
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      T bi = b ? b[i] : (T)0.0;
      T s = (i % this->x_size_ == last_col) ? (T)1.0 : ((T)1.0 + alpha * (wd[i] - (T)1.0));
      w[i] = (w[i] - bi) * s + bi;
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  }
  applyUpdateWriteNoise(weights);
}

template <typename T>
void PulsedRPUDevice<T>::driftWeights(T **weights, T time_since_last_call, RNG<T> &rng) {
  if (this->hasWDrifter()) {
    T **w = getPar().usesPersistentWeight() ? ensurePersistentWeights() : weights;
    PulsedRPUDeviceBase<T>::driftWeights(w, time_since_last_call, rng);
    if (procedural_active_) {
      this->wdrifter_->saturateProcedural(w[0], buildProceduralBaseParams());
    } else {
      this->wdrifter_->saturate(w[0], w_min_bound_[0], w_max_bound_[0]);
    }
    applyUpdateWriteNoise(weights);
  }
}

template <typename T> void PulsedRPUDevice<T>::diffuseWeights(T **weights, RNG<T> &rng) {

  T *w = getPar().usesPersistentWeight() ? ensurePersistentWeights()[0] : weights[0];

  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    const bool has_diff = bp.hasDiffusion();
    for (int d_idx = 0; d_idx < this->d_size_; ++d_idx) {
      const int row_off = d_idx * this->x_size_;
      for (int x_idx = 0; x_idx < this->x_size_; ++x_idx) {
        float w_min, w_max, ds, df, rb;
        procedural::generateWeightBoundsAndAux(bp, d_idx, x_idx, w_min, w_max, ds, df, rb);
        const int i = row_off + x_idx;
        if (has_diff) {
          w[i] += (T)df * rng.sampleGauss();
        }
        w[i] = MIN(w[i], (T)w_max);
        w[i] = MAX(w[i], (T)w_min);
      }
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *max_bound = &(w_max_bound_[0][0]);
  T *min_bound = &(w_min_bound_[0][0]);

  if (w_diffusion_rate_ == nullptr) {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *diffusion_rate = &(w_diffusion_rate_[0][0]);
  PRAGMA_SIMD
  for (int i = 0; i < this->size_; ++i) {
    w[i] += diffusion_rate[i] * rng.sampleGauss();
    w[i] = MIN(w[i], max_bound[i]);
    w[i] = MAX(w[i], min_bound[i]);
  }
  applyUpdateWriteNoise(weights);
}

template <typename T> void PulsedRPUDevice<T>::clipWeights(T **weights, T clip) {
  // apply hard bounds
  T *w = getPar().usesPersistentWeight() ? ensurePersistentWeights()[0] : weights[0];
  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    for (int d_idx = 0; d_idx < this->d_size_; ++d_idx) {
      const int row_off = d_idx * this->x_size_;
      for (int x_idx = 0; x_idx < this->x_size_; ++x_idx) {
        float w_min, sd, w_max, su;
        procedural::generateBaseParam4(bp, d_idx, x_idx, w_min, sd, w_max, su);
        const int i = row_off + x_idx;
        if (clip < (T)0.0) {
          w[i] = MIN(w[i], (T)w_max);
          w[i] = MAX(w[i], (T)w_min);
        } else {
          w[i] = MIN(w[i], MIN((T)w_max, clip));
          w[i] = MAX(w[i], MAX((T)w_min, -clip));
        }
      }
    }
    applyUpdateWriteNoise(weights);
    return;
  }

  T *max_bound = &(w_max_bound_[0][0]);
  T *min_bound = &(w_min_bound_[0][0]);
  if (clip < (T)0.0) { // only apply bounds
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  } else {
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], MIN(max_bound[i], clip));
      w[i] = MAX(w[i], MAX(min_bound[i], -clip));
    }
  }
  applyUpdateWriteNoise(weights);
}

template <typename T>
void PulsedRPUDevice<T>::resetCols(
    T **weights, int start_col, int n_col_in, T reset_prob, RealWorldRNG<T> &rng) {

  T *w = getPar().usesPersistentWeight() ? ensurePersistentWeights()[0] : weights[0];
  int n_col = (n_col_in >= 0) ? n_col_in : this->x_size_;

  T reset_std = getPar().reset_std;
  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    for (int j = 0; j < this->x_size_; ++j) {
      if ((start_col + n_col <= this->x_size_ && j >= start_col && j < start_col + n_col) ||
          (start_col + n_col > this->x_size_ &&
           ((j >= start_col) || (j < n_col - (this->x_size_ - start_col))))) {
        for (int i = 0; i < this->d_size_; ++i) {
          if (reset_prob == (T)1.0 || rng.sampleUniform() < reset_prob) {
            float w_min, w_max, ds, df, rb;
            procedural::generateWeightBoundsAndAux(bp, i, j, w_min, w_max, ds, df, rb);
            int k = i * this->x_size_ + j;
            w[k] = (T)rb + (reset_std > (T)0.0 ? reset_std * rng.sampleGauss() : (T)0.0);
            w[k] = MIN(w[k], (T)w_max);
            w[k] = MAX(w[k], (T)w_min);
          }
        }
      }
    }
    applyUpdateWriteNoise(weights);
    return;
  }
  for (int j = 0; j < this->x_size_; ++j) {
    if ((start_col + n_col <= this->x_size_ && j >= start_col && j < start_col + n_col) ||
        (start_col + n_col > this->x_size_ &&
         ((j >= start_col) || (j < n_col - (this->x_size_ - start_col))))) {
      PRAGMA_SIMD
      for (int i = 0; i < this->d_size_; ++i) {
        if (reset_prob == (T)1.0 || rng.sampleUniform() < reset_prob) {
          int k = i * this->x_size_ + j;
          T rb = w_reset_bias_ ? w_reset_bias_[i][j] : (T)0.0;
          w[k] = rb + (reset_std > (T)0.0 ? reset_std * rng.sampleGauss() : (T)0.0);
          w[k] = MIN(w[k], w_max_bound_[i][j]);
          w[k] = MAX(w[k], w_min_bound_[i][j]);
        }
      }
    }
  }
  applyUpdateWriteNoise(weights);
}

template <typename T>
void PulsedRPUDevice<T>::resetAtIndices(
    T **weights, std::vector<int> x_major_indices, RealWorldRNG<T> &rng) {

  if (getPar().usesPersistentWeight()) {
    RPU_FATAL("ResetIndices is not supported with write_noise_std>0!");
  }

  T reset_std = getPar().reset_std;

  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    for (const auto &index : x_major_indices) {
      int i = index / this->x_size_;
      int j = index % this->x_size_;
      float w_min, w_max, ds, df, rb;
      procedural::generateWeightBoundsAndAux(bp, i, j, w_min, w_max, ds, df, rb);
      weights[i][j] = (T)rb + (reset_std > (T)0.0 ? reset_std * rng.sampleGauss() : (T)0.0);
      weights[i][j] = MIN(weights[i][j], (T)w_max);
      weights[i][j] = MAX(weights[i][j], (T)w_min);
    }
    return;
  }

  for (const auto &index : x_major_indices) {
    int i = index / this->x_size_;
    int j = index % this->x_size_;

    T rb = w_reset_bias_ ? w_reset_bias_[i][j] : (T)0.0;
    weights[i][j] = rb + (reset_std > (T)0.0 ? reset_std * rng.sampleGauss() : (T)0.0);
    weights[i][j] = MIN(weights[i][j], w_max_bound_[i][j]);
    weights[i][j] = MAX(weights[i][j], w_min_bound_[i][j]);
  }
}

template <typename T>
void PulsedRPUDevice<T>::copyInvertDeviceParameter(const PulsedRPUDeviceBase<T> *rpu_device) {
  if (rpu_device->getXSize() != this->x_size_ || rpu_device->getDSize() != this->d_size_) {
    RPU_FATAL("Size mismatch");
  }
  const auto *rpu = dynamic_cast<const PulsedRPUDevice<T> *>(rpu_device);
  if (rpu == nullptr) {
    RPU_FATAL("Expect RPU Pulsed device");
  }

  if (procedural_active_) {
    if (!rpu->isProceduralParams()) {
      RPU_FATAL("Cannot copyInvertDeviceParameter between procedural and non-procedural devices.");
    }
    procedural_seed_ = rpu->getProceduralSeed();
    invert_params_ = !rpu->isInvertParams();
    return;
  }

  if (!containers_allocated_) {
    RPU_FATAL("Containers empty");
  }

  T **src_su = rpu->getScaleUp();
  T **src_sd = rpu->getScaleDown();
  T **src_mx = rpu->getMaxBound();
  T **src_mn = rpu->getMinBound();
  for (int i = 0; i < this->size_; ++i) {
    // scaleup/down both have same sign
    T su_val = src_sd[0][i];
    T sd_val = src_su[0][i];
    w_scale_up_[0][i] = su_val;
    w_scale_down_[0][i] = sd_val;

    // min max have sign. mirror
    T max_val = -src_mn[0][i];
    T min_val = -src_mx[0][i];
    w_max_bound_[0][i] = max_val;
    w_min_bound_[0][i] = min_val;
  }
}

template <typename T> bool PulsedRPUDevice<T>::onSetWeights(T **weights) {

  // apply hard bounds to given weights
  T *w = weights[0];
  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    const bool needs_full_param4 =
        bp.adjustBoundsWithUpDown() ||
        (bp.isSoftBoundsRef() && (bp.slope_down_dtod != 0.0f || bp.slope_up_dtod != 0.0f));
    const bool const_bounds = !needs_full_param4 && bp.w_max_dtod == 0.0f &&
                              bp.w_min_dtod == 0.0f && !bp.hasCorrupt();
    const bool zero_safe =
        bp.enforceConsistency() && !bp.hasCorrupt() && !bp.adjustBoundsWithUpDown();
    const int d_size = this->d_size_;
    const int x_size = this->x_size_;

    if (const_bounds) {
      float c_min = bp.w_min;
      float c_max = bp.w_max;
      if (bp.invertParams()) {
        const float tmp = c_max;
        c_max = -c_min;
        c_min = -tmp;
      }
      const T t_min = (T)c_min;
      const T t_max = (T)c_max;
      const T b_min = (T)(100.0f * c_min);
      const T b_max = (T)(100.0f * c_max);
      const bool pbias = bp.perfectBias();
      for (int d_idx = 0; d_idx < d_size; ++d_idx) {
        T *row = w + (size_t)d_idx * x_size;
        const int x_lim = pbias ? (x_size - 1) : x_size;
        PRAGMA_SIMD
        for (int x_idx = 0; x_idx < x_lim; ++x_idx) {
          row[x_idx] = MIN(MAX(row[x_idx], t_min), t_max);
        }
        if (pbias && x_size > 0) {
          row[x_size - 1] = MIN(MAX(row[x_size - 1], b_min), b_max);
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (this->size_ >= 16384)
#endif
      for (int d_idx = 0; d_idx < d_size; ++d_idx) {
        const size_t row_off = (size_t)d_idx * x_size;
        for (int x_idx = 0; x_idx < x_size; ++x_idx) {
          const size_t i = row_off + x_idx;
          const T wi = w[i];
          if (zero_safe && wi == (T)0.0) {
            continue;
          }
          float w_min, w_max;
          if (needs_full_param4) {
            float sd, su;
            procedural::generateBaseParam4(bp, d_idx, x_idx, w_min, sd, w_max, su);
          } else {
            procedural::generateBaseBoundsOnly(bp, d_idx, x_idx, w_min, w_max);
          }
          T clamped = MIN(wi, (T)w_max);
          clamped = MAX(clamped, (T)w_min);
          w[i] = clamped;
        }
      }
    }
  } else {
    T *max_bound = &(w_max_bound_[0][0]);
    T *min_bound = &(w_min_bound_[0][0]);
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; ++i) {
      w[i] = MIN(w[i], max_bound[i]);
      w[i] = MAX(w[i], min_bound[i]);
    }
  }

  if (getPar().usesPersistentWeight()) {
    ensurePersistentWeights();
    PRAGMA_SIMD
    for (int i = 0; i < this->size_; i++) {
      w_persistent_[0][i] = w[i];
      weights[0][i] = w[i];
    }
    if (getPar().apply_write_noise_on_set) {
      applyUpdateWriteNoise(weights);
    }
    return true; // modified device thus true
  } else {
    return false; // whether device was changed
  }
}

template <typename T> void PulsedRPUDevice<T>::applyUpdateWriteNoise(T **weights) {
  // applies new noise to ALL weight values
  auto &par = getPar();

  if (!par.implementsWriteNoise() || !par.usesPersistentWeight()) {
    return; // nothing to be done, weights assumed to already updated
  }
  ensurePersistentWeights();
  T uw_std = getPar().getScaledWriteNoise();
  for (int i = 0; i < this->size_; i++) {
    if (uw_std > (T)0.0) {
      weights[0][i] = w_persistent_[0][i] + uw_std * write_noise_rng_.sampleGauss();
    } else {
      weights[0][i] = w_persistent_[0][i];
    }
  }
}

/*********************************************************************************/
/* populate */

template <typename T>
void PulsedRPUDevice<T>::populate(const PulsedRPUDeviceMetaParameter<T> &p, RealWorldRNG<T> *rng) {

  PulsedRPUDeviceBase<T>::populate(p, rng); // will clone and init parametrs

  auto &par = getPar();

  T up_down = par.up_down;
  T up_down_std = par.up_down_dtod;

  T up_bias = up_down > (T)0.0 ? (T)0.0 : up_down;
  T down_bias = up_down > (T)0.0 ? -up_down : (T)0.0;

  T gain_std = par.dw_min_dtod;

  if ((par.w_min > (T)0.0) || (par.w_max < (T)0.0)) {
    RPU_FATAL("The closed interval [w_min,w_max] needs to contain 0.");
  }

  if (par.shouldUseProceduralParams()) {
    procedural_active_ = true;
    invert_params_ = false;
    if (par.construction_seed != 0) {
      procedural_seed_ = procedural::splitMix64((uint64_t)par.construction_seed);
    } else {
      const uint32_t s0 = (uint32_t)(rng->sampleUniform() * 4294967296.0);
      const uint32_t s1 = (uint32_t)(rng->sampleUniform() * 4294967296.0);
      procedural_seed_ = procedural::splitMix64(((uint64_t)s1 << 32) | (uint64_t)s0);
    }
    if (procedural_seed_ == 0ull) {
      procedural_seed_ = 0x9e3779b97f4a7c15ull;
    }
    freeStaticContainers();
    if (par.usesPersistentWeight()) {
      ensurePersistentWeights();
    } else if (w_persistent_ != nullptr) {
      Array_2D_Free<T>(w_persistent_);
      w_persistent_ = nullptr;
    }
    return;
  }

  procedural_active_ = false;
  procedural_seed_ = 0;
  invert_params_ = false;
  if (!containers_allocated_) {
    allocateContainers();
  }

  const bool has_w_max_dtod = par.w_max_dtod != (T)0.0;
  const bool has_w_min_dtod = par.w_min_dtod != (T)0.0;
  const bool has_gain_dtod = gain_std != (T)0.0;
  const bool has_up_down_dtod = up_down_std != (T)0.0;
  const bool has_corrupt = par.corrupt_devices_prob > (T)0.0;
  const bool has_diffusion = par.diffusion > (T)0.0;
  const bool has_diffusion_dtod = par.diffusion_dtod != (T)0.0;
  const bool has_reset_bias = (par.reset != (T)0.0) || (par.reset_dtod != (T)0.0);
  const bool has_reset_dtod = par.reset_dtod != (T)0.0;
  const bool has_lifetime = par.lifetime > (T)0.0;
  const bool has_lifetime_dtod = par.lifetime_dtod != (T)0.0;

  if (has_diffusion) {
    ensureDiffusionRate();
  } else if (w_diffusion_rate_ != nullptr) {
    Array_2D_Free<T>(w_diffusion_rate_);
    w_diffusion_rate_ = nullptr;
  }

  if (has_reset_bias) {
    ensureResetBias();
  } else if (w_reset_bias_ != nullptr) {
    Array_2D_Free<T>(w_reset_bias_);
    w_reset_bias_ = nullptr;
  }

  if (has_lifetime) {
    ensureDecayScale();
  } else if (w_decay_scale_ != nullptr) {
    Array_2D_Free<T>(w_decay_scale_);
    w_decay_scale_ = nullptr;
  }

  if (par.usesPersistentWeight()) {
    ensurePersistentWeights();
  } else if (w_persistent_ != nullptr) {
    Array_2D_Free<T>(w_persistent_);
    w_persistent_ = nullptr;
  }

  // Row-major contiguous traversal matching Array_2D_Get(d_size_, x_size_) layout
  for (int i = 0; i < this->d_size_; ++i) {
    for (int j = 0; j < this->x_size_; ++j) {

      T w_max_val =
          has_w_max_dtod ? par.w_max * ((T)1.0 + par.w_max_dtod * rng->sampleGauss()) : par.w_max;
      T w_min_val =
          has_w_min_dtod ? par.w_min * ((T)1.0 + par.w_min_dtod * rng->sampleGauss()) : par.w_min;
      T gain = (T)1.0;
      if (has_gain_dtod) {
        if (par.dw_min_dtod_log_normal) {
          gain = expf(gain_std * rng->sampleGauss());
        } else {
          gain = ((T)1.0 + gain_std * rng->sampleGauss());
        }
      }

      T r = has_up_down_dtod ? (up_down_std * rng->sampleGauss()) : (T)0.0;
      T su_val = (up_bias + gain + r) * par.dw_min; // to reduce mults in updates
      T sd_val = (down_bias + gain - r) * par.dw_min;

      // enforce consistency
      if (par.enforce_consistency) {
        su_val = (T)fabsf(su_val);
        sd_val = (T)fabsf(sd_val);

        if (w_min_val > w_max_val) {
          std::swap(w_min_val, w_max_val);
        }
        w_max_val = (T)fabsf(w_max_val);
        w_min_val = -(T)fabsf(w_min_val);

      } else {
        // "turn off" weight if max<min
        if (w_min_val > w_max_val) {
          T m = w_max_val + (w_min_val - w_max_val) / ((T)2.0);
          w_max_val = m;
          w_min_val = m;
        }
      }

      // adjust with up_down
      if (par.adjust_bounds_with_up_down) {
        // if up_down_deviation is close to zero, up_downetric devices will be
        // close to one sided. If large, up_down all device bounds will be
        // symmetric around the 0

        if (w_min_val > w_max_val) {
          std::swap(w_min_val, w_max_val);
        }

        T up_down_alpha = su_val / (su_val + sd_val);
        T mm = w_max_val - w_min_val;

        T new_min_bound = (T)0.0;
        T up_down_deviation = par.adjust_bounds_with_up_down_dev;
        if (up_down_deviation > (T)0.0) {
          new_min_bound =
              -(((T)tanh((float)((up_down_alpha - (T)0.5) / up_down_deviation)) + (T)1.0) /
                ((T)2.0)) *
              mm;
        } else {
          if (up_down_alpha < (T)0.5)
            new_min_bound = 0;
          else if (up_down_alpha == (T)0.5)
            new_min_bound = -mm / ((T)2.0);
          else
            new_min_bound = -mm;
        }
        w_min_val = new_min_bound;
        w_max_val = new_min_bound + mm;
      }

      // corrupt devices
      if (has_corrupt && (par.corrupt_devices_prob > rng->sampleUniform())) {
        // stuck somewhere in min_max
        T mn = MAX(MIN(w_max_val, w_min_val), -(T)fabsf(par.corrupt_devices_range));
        T mx = MIN(MAX(w_max_val, w_min_val), (T)fabsf(par.corrupt_devices_range));

        T value = mn + (mx - mn) * rng->sampleUniform();
        w_max_val = value;
        w_min_val = value;
        su_val = (T)0.0;
        sd_val = (T)0.0;
      }

      // perfect bias
      if ((par.perfect_bias) && (j == this->x_size_ - 1)) {
        su_val = par.dw_min;
        sd_val = par.dw_min;
        w_min_val = (T)100. * par.w_min; // essentially no bound
        w_max_val = (T)100. * par.w_max; // essentially no bound
      }

      w_max_bound_[i][j] = w_max_val;
      w_min_bound_[i][j] = w_min_val;
      w_scale_up_[i][j] = su_val;
      w_scale_down_[i][j] = sd_val;

      //--------------------
      // diffusion
      if (has_diffusion) {
        T t = has_diffusion_dtod
                  ? (T)fabsf(par.diffusion * ((T)1.0 + par.diffusion_dtod * rng->sampleGauss()))
                  : par.diffusion;
        w_diffusion_rate_[i][j] = t;
      }

      //--------------------
      // reset
      if (has_reset_bias) { // additive dtod
        T t = has_reset_dtod ? (par.reset + par.reset_dtod * rng->sampleGauss()) : par.reset;
        w_reset_bias_[i][j] = t;
      }

      //--------------------
      // decay
      if (has_lifetime) {
        T t = has_lifetime_dtod ? par.lifetime * ((T)1.0 + par.lifetime_dtod * rng->sampleGauss())
                                : par.lifetime;
        w_decay_scale_[i][j] = (t > (T)1.0) ? (T)((T)1. - ((T)1. / t)) : (T)0.0;
      }
    }
  }
}

template <typename T> void PulsedRPUDevice<T>::printDP(int x_count, int d_count) const {
  int x_count1 = x_count;
  int d_count1 = d_count;
  if (x_count < 0 || x_count > this->x_size_) {
    x_count1 = this->x_size_;
  }

  if (d_count < 0 || d_count > this->d_size_) {
    d_count1 = this->d_size_;
  }

  bool persist_if = getPar().usesPersistentWeight();

  if (procedural_active_) {
    const ProceduralBaseParams bp = buildProceduralBaseParams();
    for (int i = 0; i < d_count1; ++i) {
      for (int j = 0; j < x_count1; ++j) {
        float w_min, sd, w_max, su, ds, df, rb;
        procedural::generateBaseParam4(bp, i, j, w_min, sd, w_max, su);
        procedural::generateBaseAux(bp, i, j, ds, df, rb);
        std::cout << "[<" << w_max << ", " << w_min << ">, <" << su << ", " << sd << "> ";
        std::cout.precision(10);
        std::cout << ds << ", ";
        std::cout.precision(6);
        std::cout << df << ", " << rb;
        if (persist_if) {
          std::cout << ", " << (w_persistent_ ? w_persistent_[i][j] : (T)0.0);
        }
        std::cout << "]";
      }
      std::cout << std::endl;
    }
    return;
  }

  for (int i = 0; i < d_count1; ++i) {
    for (int j = 0; j < x_count1; ++j) {
      std::cout << "[<" << w_max_bound_[i][j] << ", ";
      std::cout << w_min_bound_[i][j] << ">, <";
      std::cout << w_scale_up_[i][j] << ", ";
      std::cout << w_scale_down_[i][j] << "> ";
      std::cout.precision(10);
      std::cout << (w_decay_scale_ ? w_decay_scale_[i][j] : (T)1.0) << ", ";
      std::cout.precision(6);
      std::cout << (w_diffusion_rate_ ? w_diffusion_rate_[i][j] : (T)0.0) << ", ";
      std::cout << (w_reset_bias_ ? w_reset_bias_[i][j] : (T)0.0);
      if (persist_if) {
        std::cout << ", " << (w_persistent_ ? w_persistent_[i][j] : (T)0.0);
      }
      std::cout << "]";
    }
    std::cout << std::endl;
  }
}

template class PulsedRPUDevice<float>;
#ifdef RPU_USE_DOUBLE
template class PulsedRPUDevice<double>;
#endif
#ifdef RPU_USE_FP16
template class PulsedRPUDevice<half_t>;
#endif

} // namespace RPU
