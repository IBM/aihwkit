/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "pwu_kernel_parameter_base.h"
#include "rpu_softbounds_reference_device.h"
#include "rpucuda_pulsed_device.h"
#include <memory>

namespace RPU {

template <typename T> class SoftBoundsReferenceRPUDeviceCuda : public PulsedRPUDeviceCuda<T> {

public:
  BUILD_PULSED_DEVICE_CONSTRUCTORS_CUDA(
      SoftBoundsReferenceRPUDeviceCuda,
      SoftBoundsReferenceRPUDevice,
      /*ctor body*/
      dev_reference_ = nullptr;
      dev_write_noise_std_ = RPU::make_unique<CudaArray<T>>(this->context_, 1);
      ,
      /*dtor body*/
      ,
      /*copy body*/
      if (other.dev_reference_ != nullptr) {
        dev_reference_ = RPU::make_unique<CudaArray<param_t>>(this->context_, 2 * this->size_);
        dev_reference_->assign(*other.dev_reference_);
      }
      dev_write_noise_std_->assign(*other.dev_write_noise_std_);
      ,
      /*move assigment body*/
      dev_reference_ = std::move(other.dev_reference_);
      dev_write_noise_std_ = std::move(other.dev_write_noise_std_);
      ,
      /*swap body*/
      swap(a.dev_reference_, b.dev_reference_);
      swap(a.dev_write_noise_std_, b.dev_write_noise_std_);
      ,
      /*host copy from cpu (rpu_device). Parent device params are copyied automatically*/
      dev_write_noise_std_->setConst(getPar().getScaledWriteNoise());
      if (rpu_device.isProceduralParams()) {
        dev_reference_ = nullptr;
      } else {
        int d_size = this->d_size_;
        int x_size = this->x_size_;
        T **w_reference = rpu_device.getReference();
        param_t *tmp = new param_t[2 * this->size_];

        for (int i = 0; i < d_size; ++i) {
          for (int j = 0; j < x_size; ++j) {
            int kk = j * (d_size * 2) + 2 * i;
            tmp[kk] = (T)w_reference[i][j];
            tmp[kk + 1] = 0; // dummy for now
          }
        }

        if (dev_reference_ == nullptr) {
          dev_reference_ = RPU::make_unique<CudaArray<param_t>>(this->context_, 2 * this->size_);
        }
        dev_reference_->assign(tmp);
        this->context_->synchronize();
        delete[] tmp;
      });

  pwukpvec_t<T> getUpdateKernels(
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans,
      const PulsedUpdateMetaParameter<T> &up) override;
  T *getGlobalParamsData() override { return dev_write_noise_std_->getData(); };
  param_t *get2ParamsData() override { return dev_reference_ ? dev_reference_->getData() : nullptr; };
  T *get1ParamsData() override {
    return getPar().usesPersistentWeight() ? this->dev_persistent_weights_->getData() : nullptr;
  }
  T getWeightGranularityNoise() const override {
    // need to make sure that random states are enabled
    return getPar().usesPersistentWeight()
               ? PulsedRPUDeviceCuda<T>::getWeightGranularityNoise() + (T)1e-6
               : PulsedRPUDeviceCuda<T>::getWeightGranularityNoise();
  }

private:
  std::unique_ptr<CudaArray<param_t>> dev_reference_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_write_noise_std_ = nullptr;
};

} // namespace RPU
