/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "bit_line_maker.h"
#include "chopped_weight_output.h"
#include "cuda_util.h"
#include "pwu_kernel.h"
#include "pwu_kernel_parameter_base.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_pulsed_device.h"

namespace RPU {

#define DEFINE_PWU_KERNEL_PARAMETER(NAME, BASE, RUN_BODY)                                          \
  class PWUKernelParameter##NAME : public PWUKernelParameter##BASE<T> {                            \
                                                                                                   \
  public:                                                                                          \
    using PWUKernelParameter##BASE<T>::PWUKernelParameter##BASE;                                   \
                                                                                                   \
    void                                                                                           \
    run(cudaStream_t s,                                                                            \
        T *dev_weights,                                                                            \
        int m_batch,                                                                               \
        const BitLineMaker<T> *blm,                                                                \
        PulsedRPUDeviceCuda<T> *rpucuda_device,                                                    \
        const PulsedUpdateMetaParameter<T> &up,                                                    \
        curandState_t *dev_states,                                                                 \
        int one_sided = 0,                                                                         \
        uint32_t *x_counts_chunk = nullptr,                                                        \
        uint32_t *d_counts_chunk = nullptr,                                                        \
        const ChoppedWeightOutput<T> *cwo = nullptr) override {                                    \
      RUN_BODY;                                                                                    \
    };                                                                                             \
  }

#define DEFINE_PWU_KERNEL_BASE(NAME, CTOR_BODY)                                                    \
  template <typename T> class PWUKernelParameter##NAME : public PWUKernelParameterBase<T> {        \
                                                                                                   \
  public:                                                                                          \
    using PWUKernelParameterBase<T>::print;                                                        \
    using PWUKernelParameterBase<T>::run;                                                          \
                                                                                                   \
    PWUKernelParameter##NAME(                                                                      \
        CudaContextPtr construction_context,                                                       \
        int x_size,                                                                                \
        int d_size,                                                                                \
        int m_batch,                                                                               \
        int nK32,                                                                                  \
        int use_bo64,                                                                              \
        bool out_trans_in,                                                                         \
        const PulsedUpdateMetaParameter<T> &up,                                                    \
        std::string update_name)                                                                   \
        : PWUKernelParameterBase<T>(                                                               \
              construction_context,                                                                \
              x_size,                                                                              \
              d_size,                                                                              \
              m_batch,                                                                             \
              nK32,                                                                                \
              use_bo64,                                                                            \
              out_trans_in,                                                                        \
              up,                                                                                  \
              update_name + "/" + #NAME) {                                                         \
      CTOR_BODY;                                                                                   \
    }                                                                                              \
  }

#define RPU_SWITCH_TRANS_TEMPLATE_OS(                                                              \
    NUM_T, ONE_SIDED, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, ARGS)   \
  if (X_TRANS & D_TRANS) {                                                                         \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, true, true><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;      \
  } else if (!X_TRANS & !D_TRANS) {                                                                \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, false, false><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;    \
  } else if (!X_TRANS & D_TRANS) {                                                                 \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, false, true><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;     \
  } else if (X_TRANS & !D_TRANS) {                                                                 \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, true, false><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;     \
  };

#define RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_OS(                                                      \
    NUM_T, ONE_SIDED, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL,         \
    FUNCTOR, GP_COUNT, ARGS)                                                                       \
  if (X_TRANS & D_TRANS) {                                                                         \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, true, true, FUNCTOR, GP_COUNT>                               \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  } else if (!X_TRANS & !D_TRANS) {                                                                \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, false, false, FUNCTOR, GP_COUNT>                             \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  } else if (!X_TRANS & D_TRANS) {                                                                 \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, false, true, FUNCTOR, GP_COUNT>                              \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  } else if (X_TRANS & !D_TRANS) {                                                                 \
    KERNEL<NUM_T, ONE_SIDED, COUNT_T, true, false, FUNCTOR, GP_COUNT>                              \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  };

#define RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO(                                                      \
    NUM_T, COUNT_T, TRANS, HAS_NOISE, CHOP_MODE, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL,         \
    FUNCTOR, GP_COUNT, ARGS)                                                                       \
  if (HAS_NOISE) {                                                                                 \
    if (TRANS) {                                                                                   \
      KERNEL<NUM_T, 0, COUNT_T, true, true, FUNCTOR, GP_COUNT, true, CHOP_MODE>                    \
          <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                             \
    } else {                                                                                       \
      KERNEL<NUM_T, 0, COUNT_T, false, false, FUNCTOR, GP_COUNT, true, CHOP_MODE>                  \
          <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                             \
    }                                                                                              \
  } else {                                                                                         \
    if (TRANS) {                                                                                   \
      KERNEL<NUM_T, 0, COUNT_T, true, true, FUNCTOR, GP_COUNT, false, CHOP_MODE>                   \
          <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                             \
    } else {                                                                                       \
      KERNEL<NUM_T, 0, COUNT_T, false, false, FUNCTOR, GP_COUNT, false, CHOP_MODE>                 \
          <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                             \
    }                                                                                              \
  }

#define RPU_LAUNCH_BO64_FUNCTOR_WO(                                                                \
    NUM_T, HAS_NOISE, CHOP_MODE, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, FUNCTOR, GP_COUNT,      \
    ARGS)                                                                                          \
  if (HAS_NOISE) {                                                                                 \
    KERNEL<NUM_T, 0, uint64_t, true, true, FUNCTOR, GP_COUNT, true, CHOP_MODE>                     \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  } else {                                                                                         \
    KERNEL<NUM_T, 0, uint64_t, true, true, FUNCTOR, GP_COUNT, false, CHOP_MODE>                    \
        <<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;                                               \
  }

#define RPU_SWITCH_TRANS_TEMPLATE(                                                                 \
    NUM_T, ONE_SIDED, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, ARGS)   \
  if (ONE_SIDED == -1) {                                                                           \
    RPU_SWITCH_TRANS_TEMPLATE_OS(                                                                  \
        NUM_T, -1, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, ARGS);     \
  } else if (ONE_SIDED == 1) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE_OS(                                                                  \
        NUM_T, 1, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, ARGS);      \
  } else {                                                                                         \
    RPU_SWITCH_TRANS_TEMPLATE_OS(                                                                  \
        NUM_T, 0, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, ARGS);      \
  }

#define RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(                                                         \
    NUM_T, ONE_SIDED, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL,         \
    FUNCTOR, GP_COUNT, ARGS)                                                                       \
  if (ONE_SIDED == -1) {                                                                           \
    RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_OS(                                                          \
        NUM_T, -1, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, FUNCTOR,   \
        GP_COUNT, ARGS);                                                                           \
  } else if (ONE_SIDED == 1) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_OS(                                                          \
        NUM_T, 1, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, FUNCTOR,    \
        GP_COUNT, ARGS);                                                                           \
  } else {                                                                                         \
    RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_OS(                                                          \
        NUM_T, 0, COUNT_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, FUNCTOR,    \
        GP_COUNT, ARGS);                                                                           \
  }

#define RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_IMPLICIT(                                                \
    NUM_T, X_TRANS, D_TRANS, S, NBLOCKS, NTHREADS, SHARED_MEM, KERNEL, FUNCTOR, GP_COUNT, ARGS)    \
  if (X_TRANS & D_TRANS) {                                                                         \
    KERNEL<NUM_T, true, true, FUNCTOR, GP_COUNT><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;       \
  } else if (!X_TRANS & !D_TRANS) {                                                                \
    KERNEL<NUM_T, false, false, FUNCTOR, GP_COUNT><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;     \
  } else if (!X_TRANS & D_TRANS) {                                                                 \
    KERNEL<NUM_T, false, true, FUNCTOR, GP_COUNT><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;      \
  } else if (X_TRANS & !D_TRANS) {                                                                 \
    KERNEL<NUM_T, true, false, FUNCTOR, GP_COUNT><<<NBLOCKS, NTHREADS, SHARED_MEM, S>>> ARGS;      \
  };

#define COMMA ,

/********************************************************************************
 * PWUKernelParameterSingleBase
 *********************************************************************************/

DEFINE_PWU_KERNEL_BASE(
    SingleBase,
    /*ctor*/
    if ((m_batch > 1) || (use_bo64 > 0)) {
      this->valid = false;
      return;
    }

    int n32 = (this->size / 32 + 1) * 32;
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, n32);
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(this->size, this->nthreads));
    this->nstates = this->nthreads * this->nblocks;);

/********************************************************************************
 * PWUKernelParameterSingleFunctor
 *********************************************************************************/

#define START_SINGLE_FUNCTOR(COUNT_T, ARGS1)                                                       \
  if (one_sided == -1) {                                                                           \
    kernelUpdateWFunctor<T, -1, COUNT_T, FunctorT, gp_count>                                       \
        <<<this->nblocks, this->nthreads, this->shared_mem, s>>> ARGS1;                            \
  } else if (one_sided == 1) {                                                                     \
    kernelUpdateWFunctor<T, 1, COUNT_T, FunctorT, gp_count>                                        \
        <<<this->nblocks, this->nthreads, this->shared_mem, s>>> ARGS1;                            \
  } else {                                                                                         \
    kernelUpdateWFunctor<T, 0, COUNT_T, FunctorT, gp_count>                                        \
        <<<this->nblocks, this->nthreads, this->shared_mem, s>>> ARGS1;                            \
  }

template <typename T, typename FunctorT, int gp_count>
DEFINE_PWU_KERNEL_PARAMETER(
    SingleFunctor,
    SingleBase,
    /*run*/
    if (this->implicit_pulses) {
      START_SINGLE_FUNCTOR(
          T, (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
              rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
              rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1,
              rpucuda_device->getWeightGranularityNoise(), dev_states));
    } else {
      START_SINGLE_FUNCTOR(
          uint32_t,
          (dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,
           d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size,
           rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), this->nK32,
           rpucuda_device->getWeightGranularityNoise(), dev_states));
    });
#undef START_SINGLE_FUNCTOR

/********************************************************************************
 * PWUKernelParameterBatchBase
 *********************************************************************************/
DEFINE_PWU_KERNEL_BASE(
    BatchBase,
    /*ctor*/
    if (m_batch > 1000) {
      this->valid = false;
      return;
    };
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, this->size);
    this->nthreads = (this->nthreads + 31) / 32 * 32;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(this->size, this->nthreads));
    this->nstates = this->nthreads * this->nblocks;);

/********************************************************************************
 * PWUKernelParameterBatchBaseInf // no limit on size
 *********************************************************************************/
DEFINE_PWU_KERNEL_BASE(
    BatchBaseInf,
    /*ctor*/
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, this->size);
    this->nthreads = (this->nthreads + 31) / 32 * 32;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(this->size, this->nthreads));
    this->nstates = this->nthreads * this->nblocks;);

/********************************************************************************
 * PWUKernelParameterBatchFunctor
 *********************************************************************************/

template <typename T, typename FunctorT, int gp_count>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchFunctor,
    BatchBase,
    /*run*/
    if (this->implicit_pulses) {
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, T, this->out_trans, this->out_trans, s, this->nblocks, this->nthreads,
          this->shared_mem, kernelUpdateWBatchFunctor, FunctorT, gp_count,
          (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
           rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1, m_batch,
           rpucuda_device->getWeightGranularityNoise(), dev_states));
    } else if (this->use_bo64) {
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, uint64_t, this->out_trans, this->out_trans, s, this->nblocks,
          this->nthreads, this->shared_mem, kernelUpdateWBatchFunctor, FunctorT, gp_count,
          (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),
           this->d_size, rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), this->nK32,
           blm->getBo64Batch(m_batch), rpucuda_device->getWeightGranularityNoise(), dev_states,
           blm->getKnData(up.update_bl_management, m_batch)));
    } else { // standard
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, uint32_t, this->out_trans, this->out_trans, s, this->nblocks,
          this->nthreads, this->shared_mem, kernelUpdateWBatchFunctor, FunctorT, gp_count,
          (dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,
           d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size,
           rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), this->nK32,
           m_batch, rpucuda_device->getWeightGranularityNoise(), dev_states));
    });

/********************************************************************************
 * PWUKernelParameterBatchSum / BoundCheck
 *********************************************************************************/

#define RPU_PWU_START_BATCH_KERNEL(KNAME)                                                          \
  if (this->implicit_pulses) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, T, this->out_trans, this->out_trans, s, this->nblocks, this->nthreads,       \
        this->shared_mem, KNAME,                                                                   \
        (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,                \
         rpucuda_device->get4ParamsData(), 1, m_batch,                                             \
         rpucuda_device->getWeightGranularityNoise(), dev_states));                                \
  } else if (this->use_bo64) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint64_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, this->shared_mem, KNAME,                                                   \
        (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),          \
         this->d_size, rpucuda_device->get4ParamsData(), this->nK32, blm->getBo64Batch(m_batch),   \
         rpucuda_device->getWeightGranularityNoise(), dev_states,                                  \
         blm->getKnData(up.update_bl_management, m_batch)));                                       \
  } else {                                                                                         \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint32_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, this->shared_mem, KNAME,                                                   \
        (dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,       \
         d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size,                    \
         rpucuda_device->get4ParamsData(), this->nK32, m_batch,                                    \
         rpucuda_device->getWeightGranularityNoise(), dev_states));                                \
  }

template <typename T>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSum,
    BatchBase,
    /*run*/
    RPU_PWU_START_BATCH_KERNEL(kernelUpdateWBatchSum););

template <typename T>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSumBoundCheck,
    BatchBase,
    /*run*/
    RPU_PWU_START_BATCH_KERNEL(kernelUpdateWBatchSumBoundCheck););

#undef RPU_PWU_START_BATCH_KERNEL

/********************************************************************************
 * PWUKernelParameterBatchSharedBase
 *********************************************************************************/
DEFINE_PWU_KERNEL_BASE(
    BatchSharedBase,
    /*ctor*/
    if (m_batch == 1) {
      this->valid = false;
      return;
    }

    int nK32_shared = this->implicit_pulses ? 1 : nK32;
    int reserved_shared_mem = 128 * sizeof(T); // for global pars
    int sz = ((d_size + 31) / 32 * 32) * ((x_size + 15) / 16 * 16);
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, sz);
    this->nthreads = (this->nthreads + 31) / 32 * 32;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(sz, this->nthreads));
    int x_bs = this->nthreads / 32;
    int x_shared_bs = ((x_bs & 1) == 0) ? (x_bs + 1) : x_bs;
    int d_shared_bs = RPU_UPDATE_D_BLOCK_SIZE + 1; // one more, to avoid bank conflicts
    this->shared_mem_per_batch = (x_shared_bs + d_shared_bs) * this->sizeof_count * nK32_shared;
    // one more block, as some of these kernels need fewer registers
    int max_shared_mem =
        this->getMaxSharedMem(construction_context, RPU_UPDATE_RESIDENT_BLOCKS + 1) -
        reserved_shared_mem;
    this->max_batch_load_stride = MAX(max_shared_mem / this->shared_mem_per_batch, 1);
    this->shared_mem = this->shared_mem_per_batch * this->max_batch_load_stride;
    this->nstates = this->nthreads * this->nblocks;);

#define RPU_PWU_START_BATCH_SHARED_INIT                                                            \
  int nK32_in = blm->getNK32Current();                                                             \
  if (nK32_in != this->nK32) {                                                                     \
    RPU_FATAL("nK32 changed. This is not supported");                                              \
  };                                                                                               \
                                                                                                   \
  int eff_m_batch = this->use_bo64 ? MAX(blm->getBo64Batch(m_batch), 1) : m_batch;                 \
  int batch_load_stride = MIN(this->max_batch_load_stride, eff_m_batch);                           \
  int shared_mem = this->shared_mem_per_batch * batch_load_stride;

/********************************************************************************
 * PWUKernelParameterBatchSharedFunctor
 *********************************************************************************/

template <typename T, typename FunctorT, int gp_count>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSharedFunctor,
    BatchSharedBase,
    /*run*/
    RPU_PWU_START_BATCH_SHARED_INIT;
    if (this->implicit_pulses) {
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, T, this->out_trans, this->out_trans, s, this->nblocks, this->nthreads,
          shared_mem, kernelUpdateWBatchSharedFunctor, FunctorT, gp_count,
          (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
           rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1, m_batch,
           batch_load_stride, rpucuda_device->getWeightGranularityNoise(), dev_states));
    } else if (this->use_bo64) {
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, uint64_t, this->out_trans, this->out_trans, s, this->nblocks,
          this->nthreads, shared_mem, kernelUpdateWBatchSharedFunctor, FunctorT, gp_count,
          (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),
           this->d_size, rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), this->nK32,
           blm->getBo64Batch(m_batch), batch_load_stride,
           rpucuda_device->getWeightGranularityNoise(), dev_states,
           blm->getKnData(up.update_bl_management, m_batch)));
    } else {
      RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR(
          T, one_sided, uint32_t, this->out_trans, this->out_trans, s, this->nblocks,
          this->nthreads, shared_mem, kernelUpdateWBatchSharedFunctor, FunctorT, gp_count,
          (dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,
           d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size,
           rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
           rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), this->nK32,
           m_batch, batch_load_stride, rpucuda_device->getWeightGranularityNoise(), dev_states));
    });

/********************************************************************************
 * PWUKernelParameterBatchSharedSum / BoundCheck
 *********************************************************************************/
#define RPU_PWU_START_BATCH_SHARED_KERNEL(KNAME)                                                   \
  RPU_PWU_START_BATCH_SHARED_INIT;                                                                 \
  if (this->implicit_pulses) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, T, this->out_trans, this->out_trans, s, this->nblocks, this->nthreads,       \
        shared_mem, KNAME,                                                                         \
        (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,                \
         rpucuda_device->get4ParamsData(), 1, m_batch, batch_load_stride,                          \
         rpucuda_device->getWeightGranularityNoise(), dev_states));                                \
  } else if (this->use_bo64) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint64_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, shared_mem, KNAME,                                                         \
        (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),          \
         this->d_size, rpucuda_device->get4ParamsData(), this->nK32, blm->getBo64Batch(m_batch),   \
         batch_load_stride, rpucuda_device->getWeightGranularityNoise(), dev_states,               \
         blm->getKnData(up.update_bl_management, m_batch)));                                       \
  } else {                                                                                         \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint32_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, shared_mem, KNAME,                                                         \
        (dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,       \
         d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size,                    \
         rpucuda_device->get4ParamsData(), this->nK32, m_batch, batch_load_stride,                 \
         rpucuda_device->getWeightGranularityNoise(), dev_states));                                \
  }

template <typename T>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSharedSum,
    BatchSharedBase,
    /*run*/
    RPU_PWU_START_BATCH_SHARED_KERNEL(kernelUpdateWBatchSharedSum););

template <typename T>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSharedSumBoundCheck,
    BatchSharedBase,
    /*run*/
    RPU_PWU_START_BATCH_SHARED_KERNEL(kernelUpdateWBatchSharedSumBoundCheck););

/********************************************************************************
 * PWUKernelParameterOneHotFunctor
 *********************************************************************************/
DEFINE_PWU_KERNEL_BASE(
    OneHotBase,
    /*ctor*/
    this->one_hot = true;
    if ((use_bo64 > 0) || this->out_trans) {
      this->valid = false;
      return;
    }
    this->nthreads = (MIN(RPU_THREADS_PER_BLOCK_UPDATE, this->size) + 31) / 32 * 32;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(this->size, this->nthreads));
    this->nstates = this->nthreads * this->nblocks;);

#define START_ONE_HOT_KERNEL(ONE_SIDED, COUNT_T, ARGS1)                                            \
  if (x_hot) {                                                                                     \
    kernelUpdateWOneHotFunctor<T, ONE_SIDED, COUNT_T, true, FunctorT, gp_count>                    \
        <<<nblocks, this->nthreads, 0, s>>> ARGS1;                                                 \
  } else {                                                                                         \
    kernelUpdateWOneHotFunctor<T, ONE_SIDED, COUNT_T, false, FunctorT, gp_count>                   \
        <<<nblocks, this->nthreads, 0, s>>> ARGS1;                                                 \
  }

#define START_ONE_HOT(COUNT_T, ARGS1)                                                              \
  if (one_sided == -1) {                                                                           \
    START_ONE_HOT_KERNEL(-1, COUNT_T, ARGS1);                                                      \
  } else if (one_sided == 1) {                                                                     \
    START_ONE_HOT_KERNEL(1, COUNT_T, ARGS1);                                                       \
  } else {                                                                                         \
    START_ONE_HOT_KERNEL(0, COUNT_T, ARGS1);                                                       \
  }

template <typename T, typename FunctorT, int gp_count>
DEFINE_PWU_KERNEL_PARAMETER(
    OneHotFunctor,
    OneHotBase,
    /*run*/
    const bool x_hot = blm->getXOneHotStart() >= 0;
    const int hot_start = x_hot ? blm->getXOneHotStart() : blm->getDOneHotStart();
    if (hot_start < 0) { RPU_FATAL("This kernel can only be used for one-hot vectors."); }
    if (x_counts_chunk || d_counts_chunk || cwo) {
      RPU_FATAL("Chunking and weight output is not supported for one-hot vectors.");
    }
    if (!this->implicit_pulses && blm->getNK32Current() != this->nK32) {
      RPU_FATAL("nK32 changed. This is not supported");
    }

    const int n_elements = x_hot ? MIN(m_batch, this->x_size) * this->d_size
                                 : MIN(m_batch, this->d_size) * this->x_size;
    const int nblocks = MIN(this->nblocks, (n_elements + this->nthreads - 1) / this->nthreads);

    if (this->implicit_pulses) {
      START_ONE_HOT(
          T, (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
              rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
              rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1, m_batch,
              hot_start, rpucuda_device->getWeightGranularityNoise(), dev_states));
    } else {
      START_ONE_HOT(
          uint32_t, (dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                     this->d_size, rpucuda_device->get4ParamsData(),
                     rpucuda_device->get2ParamsData(), rpucuda_device->get1ParamsData(),
                     rpucuda_device->getGlobalParamsData(), this->nK32, m_batch, hot_start,
                     rpucuda_device->getWeightGranularityNoise(), dev_states));
    });
#undef START_ONE_HOT
#undef START_ONE_HOT_KERNEL

/********************************************************************************
 * PWUKernelParameterBatchSharedWeightOutputBase
 *********************************************************************************/
DEFINE_PWU_KERNEL_BASE(
    BatchSharedWeightOutputBase,
    /*ctor*/

    int nK32_shared = this->implicit_pulses ? 1 : nK32;
    int reserved_shared_mem = 128 * sizeof(T); // for global pars
    int sz = ((d_size + 31) / 32 * 32) * ((x_size + 15) / 16 * 16);
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, sz);
    this->nthreads = (this->nthreads + 31) / 32 * 32;
    this->use_cwo = true;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(sz, this->nthreads));
    int x_bs = this->nthreads / 32;
    int x_shared_bs = ((x_bs & 1) == 0) ? (x_bs + 1) : x_bs;
    int d_shared_bs = RPU_UPDATE_D_BLOCK_SIZE + 1; // one more, to avoid bank conflicts
    this->shared_mem_per_batch = (x_shared_bs + d_shared_bs) * this->sizeof_count * nK32_shared;
    if (this->use_bo64 && up.update_bl_management) {
      this->shared_mem_per_batch += sizeof(uint32_t);
    } int max_shared_mem =
        this->getMaxSharedMem(construction_context, RPU_UPDATE_RESIDENT_BLOCKS) -
        reserved_shared_mem;
    this->max_batch_load_stride = MAX(max_shared_mem / this->shared_mem_per_batch, 1);
    this->shared_mem = this->shared_mem_per_batch * this->max_batch_load_stride;
    this->nstates = this->nthreads * this->nblocks;);

#define RPU_PWU_START_BATCH_SHARED_INIT_WO                                                         \
  int nK32_in = blm->getNK32Current();                                                             \
  if (nK32_in != this->nK32) {                                                                     \
    RPU_FATAL("nK32 changed. This is not supported");                                              \
  };                                                                                               \
                                                                                                   \
  int batch_load_stride = MIN(this->max_batch_load_stride, (m_batch + 1) / 2 * 2);                 \
  int shared_mem = this->shared_mem_per_batch * batch_load_stride;

/********************************************************************************
 * PWUKernelParameterBatchSharedWeightOutputFunctor
 *********************************************************************************/

#define RPU_BO64_WO_ARGS                                                                           \
  (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(), this->d_size,  \
   rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),                             \
   rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(),   \
   blm->getBo64Batch(m_batch), batch_load_stride, dw_min_std, cwo->getWeightOutputData(),          \
   cwo->getWeightOutputInChopperData(), cwo->getWeightOutputOutChopperData(),                      \
   cwo->getNumWeightOutputs(), cwo->getNWOCounter(), cwo_par.every, cwo_par.use_columns,           \
   cwo->getValStart(), cwo->getBatchStart(), cwo->getFlexibleInSize(), cwo_par.in_chop_prob,       \
   cwo_par.out_chop_prob, cwo->getXChopperInData(), cwo->getDChopperInData(),                      \
   cwo->getXChopperOutData(), cwo->getDChopperOutData(), cwo->getXSwitchingProbData(),             \
   cwo->getDSwitchingProbData(), dev_states, cwo->getWeightOutputSignalsData(), m_batch,           \
   blm->getKnData(up.update_bl_management, m_batch))

template <typename T, typename FunctorT, int gp_count>
DEFINE_PWU_KERNEL_PARAMETER(
    BatchSharedWeightOutputFunctor,
    BatchSharedWeightOutputBase,
    /*run*/
    RPU_PWU_START_BATCH_SHARED_INIT;
    if (this->use_bo64 && up.update_bl_management && (batch_load_stride & 1)) {
      shared_mem += sizeof(uint32_t);
    }

    if (one_sided) { RPU_FATAL("One sided is not supported by weight-output kernels."); }

    if (x_counts_chunk || d_counts_chunk) {
      RPU_FATAL("Chunking and weight output is not supported together.");
    }
    // larger than zero also if only write noise is used, as the random states are needed then
    T dw_min_std = rpucuda_device->getWeightGranularityNoise();
    const bool has_noise = dw_min_std > (T)0.0;

    if (cwo) {
      const auto &cwo_par = cwo->getPar();

      if (this->implicit_pulses) {
        RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO(
            T, T, this->out_trans, has_noise, 2, s, this->nblocks, this->nthreads, shared_mem,
            kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count,
            (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
             rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
             rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1, m_batch,
             batch_load_stride, dw_min_std, cwo->getWeightOutputData(),
             cwo->getWeightOutputInChopperData(), cwo->getWeightOutputOutChopperData(),
             cwo->getNumWeightOutputs(), cwo->getNWOCounter(), cwo_par.every, cwo_par.use_columns,
             cwo->getValStart(), cwo->getBatchStart(), cwo->getFlexibleInSize(),
             cwo_par.in_chop_prob, cwo_par.out_chop_prob, cwo->getXChopperInData(),
             cwo->getDChopperInData(), cwo->getXChopperOutData(), cwo->getDChopperOutData(),
             cwo->getXSwitchingProbData(), cwo->getDSwitchingProbData(), dev_states));
      } else if (this->use_bo64) {
        // Specialize BO64 WO kernel by chopper mode:
        // 0 = no choppers (TTv1/TTv2), 1 = in_chopper only (AGAD/c-TTv2), 2 = full choppers
        const int chop_mode =
            (cwo_par.out_chop_prob > (T)0.0) ? 2 : ((cwo_par.in_chop_prob > (T)0.0) ? 1 : 0);
        if (chop_mode == 0) {
          RPU_LAUNCH_BO64_FUNCTOR_WO(
              T, has_noise, 0, s, this->nblocks, this->nthreads, shared_mem,
              kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count, RPU_BO64_WO_ARGS);
        } else if (chop_mode == 1) {
          RPU_LAUNCH_BO64_FUNCTOR_WO(
              T, has_noise, 1, s, this->nblocks, this->nthreads, shared_mem,
              kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count, RPU_BO64_WO_ARGS);
        } else {
          RPU_LAUNCH_BO64_FUNCTOR_WO(
              T, has_noise, 2, s, this->nblocks, this->nthreads, shared_mem,
              kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count, RPU_BO64_WO_ARGS);
        }
      } else {
        RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO(
            T, uint32_t, this->out_trans, has_noise, 2, s, this->nblocks, this->nthreads,
            shared_mem, kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count,
            (dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(), this->d_size,
             rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
             rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(),
             blm->getCurrentBL(), m_batch, batch_load_stride, dw_min_std,
             cwo->getWeightOutputData(), cwo->getWeightOutputInChopperData(),
             cwo->getWeightOutputOutChopperData(), cwo->getNumWeightOutputs(), cwo->getNWOCounter(),
             cwo_par.every, cwo_par.use_columns, cwo->getValStart(), cwo->getBatchStart(),
             cwo->getFlexibleInSize(), cwo_par.in_chop_prob, cwo_par.out_chop_prob,
             cwo->getXChopperInData(), cwo->getDChopperInData(), cwo->getXChopperOutData(),
             cwo->getDChopperOutData(), cwo->getXSwitchingProbData(), cwo->getDSwitchingProbData(),
             dev_states));
      }
      // no CWO given
    } else {
      if (this->implicit_pulses) {
        RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO(
            T, T, this->out_trans, has_noise, 0, s, this->nblocks, this->nthreads, shared_mem,
            kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count,
            (dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
             rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
             rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(), 1, m_batch,
             batch_load_stride, dw_min_std, nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0, false,
             (T)0, (T)0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dev_states));
      } else if (this->use_bo64) {
        RPU_LAUNCH_BO64_FUNCTOR_WO(
            T, has_noise, 0, s, this->nblocks, this->nthreads, shared_mem,
            kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count,
            (dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),
             this->d_size, rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
             rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(),
             blm->getCurrentBL(), blm->getBo64Batch(m_batch), batch_load_stride, dw_min_std,
             nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0, false, (T)0, (T)0, nullptr, nullptr,
             nullptr, nullptr, nullptr, nullptr, dev_states, nullptr, m_batch,
             blm->getKnData(up.update_bl_management, m_batch)));
      } else {
        RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO(
            T, uint32_t, this->out_trans, has_noise, 0, s, this->nblocks, this->nthreads,
            shared_mem, kernelUpdateWBatchSharedWeightOutputFunctor, FunctorT, gp_count,
            (dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(), this->d_size,
             rpucuda_device->get4ParamsData(), rpucuda_device->get2ParamsData(),
             rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(),
             blm->getCurrentBL(), m_batch, batch_load_stride, dw_min_std, nullptr, nullptr, nullptr,
             0, 0, 0, false, 0, 0, false, (T)0, (T)0, nullptr, nullptr, nullptr, nullptr, nullptr,
             nullptr, dev_states));
      }
    });
#undef RPU_BO64_WO_ARGS

/********************************************************************************
 * Helper to add all kernels for a functor. The arguments are the ones of the kernel parameters
 *********************************************************************************/

template <typename T, typename FunctorT, int gp_count, typename... Args>
void addFunctorKernels(pwukpvec_t<T> &v, const Args &...args) {
  v.push_back(RPU::make_unique<PWUKernelParameterSingleFunctor<T, FunctorT, gp_count>>(args...));
  v.push_back(RPU::make_unique<PWUKernelParameterBatchFunctor<T, FunctorT, gp_count>>(args...));
  v.push_back(
      RPU::make_unique<PWUKernelParameterBatchSharedFunctor<T, FunctorT, gp_count>>(args...));
  v.push_back(
      RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputFunctor<T, FunctorT, gp_count>>(
          args...));
  v.push_back(RPU::make_unique<PWUKernelParameterOneHotFunctor<T, FunctorT, gp_count>>(args...));
}

// same, but for functors that have a faster version without (persistent) write noise
template <typename T, template <typename, bool> class FunctorT, int gp_count, typename... Args>
void addWriteNoiseFunctorKernels(
    pwukpvec_t<T> &v, const bool has_write_noise, const Args &...args) {
  if (has_write_noise) {
    addFunctorKernels<T, FunctorT<T, true>, gp_count>(v, args...);
  } else {
    addFunctorKernels<T, FunctorT<T, false>, gp_count>(v, args...);
  }
}

/********************************************************************************
 * Procedural (on-the-fly parameter generation) kernel parameter classes
 *********************************************************************************/

DEFINE_PWU_KERNEL_BASE(
    BatchSharedProceduralBase,
    /*ctor*/
    // Allows m_batch >= 1 so procedural devices do not need separate Single/Batch instantiations.
    int nK32_shared = this->implicit_pulses ? 1 : nK32;
    int reserved_shared_mem = 128 * sizeof(T);
    int sz = ((d_size + 31) / 32 * 32) * ((x_size + 15) / 16 * 16);
    this->nthreads = MIN(RPU_THREADS_PER_BLOCK_UPDATE, sz);
    this->nthreads = (this->nthreads + 31) / 32 * 32;
    this->nblocks =
        MIN(this->max_block_count, construction_context->getNBlocks(sz, this->nthreads));
    int x_bs = this->nthreads / 32;
    int x_shared_bs = ((x_bs & 1) == 0) ? (x_bs + 1) : x_bs;
    int d_shared_bs = RPU_UPDATE_D_BLOCK_SIZE + 1;
    this->shared_mem_per_batch = (x_shared_bs + d_shared_bs) * this->sizeof_count * nK32_shared;
    int max_shared_mem =
        this->getMaxSharedMem(construction_context, RPU_UPDATE_RESIDENT_BLOCKS) -
        reserved_shared_mem;
    this->max_batch_load_stride = MAX(max_shared_mem / this->shared_mem_per_batch, 1);
    this->shared_mem = this->shared_mem_per_batch * this->max_batch_load_stride;
    this->nstates = this->nthreads * this->nblocks;);

template <typename T, typename FunctorT, int gp_count, typename SynapseParamGen>
class PWUKernelParameterBatchSharedProceduralFunctor
    : public PWUKernelParameterBatchSharedProceduralBase<T> {
public:
  PWUKernelParameterBatchSharedProceduralFunctor(
      CudaContextPtr construction_context,
      int x_size,
      int d_size,
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans_in,
      const PulsedUpdateMetaParameter<T> &up,
      std::string update_name,
      SynapseParamGen synapse_gen)
      : PWUKernelParameterBatchSharedProceduralBase<T>(
            construction_context,
            x_size,
            d_size,
            m_batch,
            nK32,
            use_bo64,
            out_trans_in,
            up,
            update_name + "Proc"),
        synapse_gen_(synapse_gen) {}

  void run(
      cudaStream_t s,
      T *dev_weights,
      int m_batch,
      const BitLineMaker<T> *blm,
      PulsedRPUDeviceCuda<T> *rpucuda_device,
      const PulsedUpdateMetaParameter<T> &up,
      curandState_t *dev_states,
      int one_sided = 0,
      uint32_t *x_counts_chunk = nullptr,
      uint32_t *d_counts_chunk = nullptr,
      const ChoppedWeightOutput<T> *cwo = nullptr) override {
    UNUSED(cwo);
    RPU_PWU_START_BATCH_SHARED_INIT;
    using LoaderT = ProceduralParamLoader<SynapseParamGen>;
    LoaderT loader{rpucuda_device->getProceduralBaseParams(), synapse_gen_};

    auto launch = [&](auto os_tag) {
      constexpr int OS = decltype(os_tag)::value;
      if (this->implicit_pulses) {
        if (this->out_trans) {
          kernelUpdateWBatchSharedFunctor<T, OS, T, true, true, FunctorT, gp_count, LoaderT>
              <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                  dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                  nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, nullptr, loader);
        } else {
          kernelUpdateWBatchSharedFunctor<T, OS, T, false, false, FunctorT, gp_count, LoaderT>
              <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                  dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                  nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, nullptr, loader);
        }
      } else if (this->use_bo64) {
        kernelUpdateWBatchSharedFunctor<T, OS, uint64_t, true, true, FunctorT, gp_count, LoaderT>
            <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),
                this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                rpucuda_device->getGlobalParamsData(), this->nK32, blm->getBo64Batch(m_batch),
                batch_load_stride, rpucuda_device->getWeightGranularityNoise(), dev_states,
                blm->getKnData(up.update_bl_management, m_batch), loader);
      } else {
        if (this->out_trans) {
          kernelUpdateWBatchSharedFunctor<T, OS, uint32_t, true, true, FunctorT, gp_count, LoaderT>
              <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                  dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(),
                  this->x_size, d_counts_chunk ? d_counts_chunk : blm->getDCountsData(),
                  this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), this->nK32, m_batch, batch_load_stride,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, nullptr, loader);
        } else {
          kernelUpdateWBatchSharedFunctor<
              T, OS, uint32_t, false, false, FunctorT, gp_count, LoaderT>
              <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                  dev_weights, x_counts_chunk ? x_counts_chunk : blm->getXCountsData(),
                  this->x_size, d_counts_chunk ? d_counts_chunk : blm->getDCountsData(),
                  this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), this->nK32, m_batch, batch_load_stride,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, nullptr, loader);
        }
      }
    };
    if (one_sided == -1) {
      launch(std::integral_constant<int, -1>{});
    } else if (one_sided == 1) {
      launch(std::integral_constant<int, 1>{});
    } else {
      launch(std::integral_constant<int, 0>{});
    }
  }

private:
  SynapseParamGen synapse_gen_;
};

template <typename T, typename FunctorT, int gp_count, typename SynapseParamGen>
class PWUKernelParameterOneHotProceduralFunctor : public PWUKernelParameterOneHotBase<T> {
public:
  PWUKernelParameterOneHotProceduralFunctor(
      CudaContextPtr construction_context,
      int x_size,
      int d_size,
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans_in,
      const PulsedUpdateMetaParameter<T> &up,
      std::string update_name,
      SynapseParamGen synapse_gen)
      : PWUKernelParameterOneHotBase<T>(
            construction_context,
            x_size,
            d_size,
            m_batch,
            nK32,
            use_bo64,
            out_trans_in,
            up,
            update_name + "Proc"),
        synapse_gen_(synapse_gen) {}

  void run(
      cudaStream_t s,
      T *dev_weights,
      int m_batch,
      const BitLineMaker<T> *blm,
      PulsedRPUDeviceCuda<T> *rpucuda_device,
      const PulsedUpdateMetaParameter<T> &up,
      curandState_t *dev_states,
      int one_sided = 0,
      uint32_t *x_counts_chunk = nullptr,
      uint32_t *d_counts_chunk = nullptr,
      const ChoppedWeightOutput<T> *cwo = nullptr) override {
    UNUSED(up);
    const bool x_hot = blm->getXOneHotStart() >= 0;
    const int hot_start = x_hot ? blm->getXOneHotStart() : blm->getDOneHotStart();
    if (hot_start < 0) {
      RPU_FATAL("This kernel can only be used for one-hot vectors.");
    }
    if (x_counts_chunk || d_counts_chunk || cwo) {
      RPU_FATAL("Chunking and weight output is not supported for one-hot vectors.");
    }
    if (!this->implicit_pulses && blm->getNK32Current() != this->nK32) {
      RPU_FATAL("nK32 changed. This is not supported");
    }

    const int n_elements = x_hot ? MIN(m_batch, this->x_size) * this->d_size
                                 : MIN(m_batch, this->d_size) * this->x_size;
    const int nblocks = MIN(this->nblocks, (n_elements + this->nthreads - 1) / this->nthreads);
    using LoaderT = ProceduralParamLoader<SynapseParamGen>;
    LoaderT loader{rpucuda_device->getProceduralBaseParams(), synapse_gen_};

    auto launch = [&](auto os_tag) {
      constexpr int OS = decltype(os_tag)::value;
      if (this->implicit_pulses) {
        if (x_hot) {
          kernelUpdateWOneHotFunctor<T, OS, T, true, FunctorT, gp_count, LoaderT>
              <<<nblocks, this->nthreads, 0, s>>>(
                  dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                  nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), 1, m_batch, hot_start,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, loader);
        } else {
          kernelUpdateWOneHotFunctor<T, OS, T, false, FunctorT, gp_count, LoaderT>
              <<<nblocks, this->nthreads, 0, s>>>(
                  dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                  nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), 1, m_batch, hot_start,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, loader);
        }
      } else {
        if (x_hot) {
          kernelUpdateWOneHotFunctor<T, OS, uint32_t, true, FunctorT, gp_count, LoaderT>
              <<<nblocks, this->nthreads, 0, s>>>(
                  dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                  this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), this->nK32, m_batch, hot_start,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, loader);
        } else {
          kernelUpdateWOneHotFunctor<T, OS, uint32_t, false, FunctorT, gp_count, LoaderT>
              <<<nblocks, this->nthreads, 0, s>>>(
                  dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                  this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), this->nK32, m_batch, hot_start,
                  rpucuda_device->getWeightGranularityNoise(), dev_states, loader);
        }
      }
    };
    if (one_sided == -1) {
      launch(std::integral_constant<int, -1>{});
    } else if (one_sided == 1) {
      launch(std::integral_constant<int, 1>{});
    } else {
      launch(std::integral_constant<int, 0>{});
    }
  }

private:
  SynapseParamGen synapse_gen_;
};

template <typename T, typename FunctorT, int gp_count, typename SynapseParamGen>
class PWUKernelParameterBatchSharedWeightOutputProceduralFunctor
    : public PWUKernelParameterBatchSharedWeightOutputBase<T> {
public:
  PWUKernelParameterBatchSharedWeightOutputProceduralFunctor(
      CudaContextPtr construction_context,
      int x_size,
      int d_size,
      int m_batch,
      int nK32,
      int use_bo64,
      bool out_trans_in,
      const PulsedUpdateMetaParameter<T> &up,
      std::string update_name,
      SynapseParamGen synapse_gen)
      : PWUKernelParameterBatchSharedWeightOutputBase<T>(
            construction_context,
            x_size,
            d_size,
            m_batch,
            nK32,
            use_bo64,
            out_trans_in,
            up,
            update_name + "Proc"),
        synapse_gen_(synapse_gen) {}

  void run(
      cudaStream_t s,
      T *dev_weights,
      int m_batch,
      const BitLineMaker<T> *blm,
      PulsedRPUDeviceCuda<T> *rpucuda_device,
      const PulsedUpdateMetaParameter<T> &up,
      curandState_t *dev_states,
      int one_sided = 0,
      uint32_t *x_counts_chunk = nullptr,
      uint32_t *d_counts_chunk = nullptr,
      const ChoppedWeightOutput<T> *cwo = nullptr) override {
    RPU_PWU_START_BATCH_SHARED_INIT;
    if (this->use_bo64 && up.update_bl_management && (batch_load_stride & 1)) {
      shared_mem += sizeof(uint32_t);
    }
    if (one_sided) {
      RPU_FATAL("One sided is not supported by weight-output kernels.");
    }
    if (x_counts_chunk || d_counts_chunk) {
      RPU_FATAL("Chunking and weight output is not supported together.");
    }

    const T dw_min_std = rpucuda_device->getWeightGranularityNoise();
    const bool has_noise = dw_min_std > (T)0.0;
    using LoaderT = ProceduralParamLoader<SynapseParamGen>;
    LoaderT loader{rpucuda_device->getProceduralBaseParams(), synapse_gen_};

    auto launch_wo = [&](auto noise_tag) {
      constexpr bool HN = decltype(noise_tag)::value;
      if (cwo) {
        const auto &cwo_par = cwo->getPar();
        if (this->implicit_pulses) {
          if (this->out_trans) {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, T, true, true, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                    nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                    dw_min_std, cwo->getWeightOutputData(), cwo->getWeightOutputInChopperData(),
                    cwo->getWeightOutputOutChopperData(), cwo->getNumWeightOutputs(),
                    cwo->getNWOCounter(), cwo_par.every, cwo_par.use_columns, cwo->getValStart(),
                    cwo->getBatchStart(), cwo->getFlexibleInSize(), cwo_par.in_chop_prob,
                    cwo_par.out_chop_prob, cwo->getXChopperInData(), cwo->getDChopperInData(),
                    cwo->getXChopperOutData(), cwo->getDChopperOutData(),
                    cwo->getXSwitchingProbData(), cwo->getDSwitchingProbData(), dev_states,
                    nullptr, 0, nullptr, loader);
          } else {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, T, false, false, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                    nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                    dw_min_std, cwo->getWeightOutputData(), cwo->getWeightOutputInChopperData(),
                    cwo->getWeightOutputOutChopperData(), cwo->getNumWeightOutputs(),
                    cwo->getNWOCounter(), cwo_par.every, cwo_par.use_columns, cwo->getValStart(),
                    cwo->getBatchStart(), cwo->getFlexibleInSize(), cwo_par.in_chop_prob,
                    cwo_par.out_chop_prob, cwo->getXChopperInData(), cwo->getDChopperInData(),
                    cwo->getXChopperOutData(), cwo->getDChopperOutData(),
                    cwo->getXSwitchingProbData(), cwo->getDSwitchingProbData(), dev_states,
                    nullptr, 0, nullptr, loader);
          }
        } else if (this->use_bo64) {
          const int chop_mode =
              (cwo_par.out_chop_prob > (T)0.0) ? 2 : ((cwo_par.in_chop_prob > (T)0.0) ? 1 : 0);
          auto launch_bo64 = [&](auto cm_tag) {
            constexpr int CM = decltype(cm_tag)::value;
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, uint64_t, true, true, FunctorT, gp_count, HN, CM, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXCountsBo64Data(), this->x_size,
                    blm->getDCountsBo64Data(), this->d_size, nullptr, nullptr,
                    rpucuda_device->get1ParamsData(), rpucuda_device->getGlobalParamsData(),
                    blm->getCurrentBL(), blm->getBo64Batch(m_batch), batch_load_stride, dw_min_std,
                    cwo->getWeightOutputData(), cwo->getWeightOutputInChopperData(),
                    cwo->getWeightOutputOutChopperData(), cwo->getNumWeightOutputs(),
                    cwo->getNWOCounter(), cwo_par.every, cwo_par.use_columns, cwo->getValStart(),
                    cwo->getBatchStart(), cwo->getFlexibleInSize(), cwo_par.in_chop_prob,
                    cwo_par.out_chop_prob, cwo->getXChopperInData(), cwo->getDChopperInData(),
                    cwo->getXChopperOutData(), cwo->getDChopperOutData(),
                    cwo->getXSwitchingProbData(), cwo->getDSwitchingProbData(), dev_states,
                    cwo->getWeightOutputSignalsData(), m_batch,
                    blm->getKnData(up.update_bl_management, m_batch), loader);
          };
          if (chop_mode == 0) {
            launch_bo64(std::integral_constant<int, 0>{});
          } else if (chop_mode == 1) {
            launch_bo64(std::integral_constant<int, 1>{});
          } else {
            launch_bo64(std::integral_constant<int, 2>{});
          }
        } else {
          if (this->out_trans) {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, uint32_t, true, true, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                    this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(), m_batch,
                    batch_load_stride, dw_min_std, cwo->getWeightOutputData(),
                    cwo->getWeightOutputInChopperData(), cwo->getWeightOutputOutChopperData(),
                    cwo->getNumWeightOutputs(), cwo->getNWOCounter(), cwo_par.every,
                    cwo_par.use_columns, cwo->getValStart(), cwo->getBatchStart(),
                    cwo->getFlexibleInSize(), cwo_par.in_chop_prob, cwo_par.out_chop_prob,
                    cwo->getXChopperInData(), cwo->getDChopperInData(), cwo->getXChopperOutData(),
                    cwo->getDChopperOutData(), cwo->getXSwitchingProbData(),
                    cwo->getDSwitchingProbData(), dev_states, nullptr, 0, nullptr, loader);
          } else {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, uint32_t, false, false, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                    this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(), m_batch,
                    batch_load_stride, dw_min_std, cwo->getWeightOutputData(),
                    cwo->getWeightOutputInChopperData(), cwo->getWeightOutputOutChopperData(),
                    cwo->getNumWeightOutputs(), cwo->getNWOCounter(), cwo_par.every,
                    cwo_par.use_columns, cwo->getValStart(), cwo->getBatchStart(),
                    cwo->getFlexibleInSize(), cwo_par.in_chop_prob, cwo_par.out_chop_prob,
                    cwo->getXChopperInData(), cwo->getDChopperInData(), cwo->getXChopperOutData(),
                    cwo->getDChopperOutData(), cwo->getXSwitchingProbData(),
                    cwo->getDSwitchingProbData(), dev_states, nullptr, 0, nullptr, loader);
          }
        }
      } else {
        // Without CWO (e.g. tuning fallback): reuse the already-instantiated chop_mode
        // specializations (2 for implicit/u32, 0 for bo64) to avoid duplicate fatbin kernels.
        if (this->implicit_pulses) {
          if (this->out_trans) {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, T, true, true, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                    nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                    dw_min_std, nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0, false, (T)0, (T)0,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dev_states, nullptr, 0,
                    nullptr, loader);
          } else {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, T, false, false, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXData(), this->x_size, blm->getDData(), this->d_size,
                    nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), 1, m_batch, batch_load_stride,
                    dw_min_std, nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0, false, (T)0, (T)0,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dev_states, nullptr, 0,
                    nullptr, loader);
          }
        } else if (this->use_bo64) {
          kernelUpdateWBatchSharedWeightOutputFunctor<
              T, 0, uint64_t, true, true, FunctorT, gp_count, HN, 0, LoaderT>
              <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                  dev_weights, blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(),
                  this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                  rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(),
                  blm->getBo64Batch(m_batch), batch_load_stride, dw_min_std, nullptr, nullptr,
                  nullptr, 0, 0, 0, false, 0, 0, false, (T)0, (T)0, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr, dev_states, nullptr, m_batch,
                  blm->getKnData(up.update_bl_management, m_batch), loader);
        } else {
          if (this->out_trans) {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, uint32_t, true, true, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                    this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(), m_batch,
                    batch_load_stride, dw_min_std, nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0,
                    false, (T)0, (T)0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    dev_states, nullptr, 0, nullptr, loader);
          } else {
            kernelUpdateWBatchSharedWeightOutputFunctor<
                T, 0, uint32_t, false, false, FunctorT, gp_count, HN, 2, LoaderT>
                <<<this->nblocks, this->nthreads, shared_mem, s>>>(
                    dev_weights, blm->getXCountsData(), this->x_size, blm->getDCountsData(),
                    this->d_size, nullptr, nullptr, rpucuda_device->get1ParamsData(),
                    rpucuda_device->getGlobalParamsData(), blm->getCurrentBL(), m_batch,
                    batch_load_stride, dw_min_std, nullptr, nullptr, nullptr, 0, 0, 0, false, 0, 0,
                    false, (T)0, (T)0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    dev_states, nullptr, 0, nullptr, loader);
          }
        }
      }
    };
    if (has_noise) {
      launch_wo(std::true_type{});
    } else {
      launch_wo(std::false_type{});
    }
  }

private:
  SynapseParamGen synapse_gen_;
};

template <typename T, typename FunctorT, int gp_count, typename SynapseParamGen, typename... Args>
void addProceduralFunctorKernels(
    pwukpvec_t<T> &v, const SynapseParamGen &synapse_gen, const Args &...args) {
  v.push_back(
      RPU::make_unique<
          PWUKernelParameterBatchSharedProceduralFunctor<T, FunctorT, gp_count, SynapseParamGen>>(
          args..., synapse_gen));
  v.push_back(
      RPU::make_unique<PWUKernelParameterBatchSharedWeightOutputProceduralFunctor<
          T, FunctorT, gp_count, SynapseParamGen>>(args..., synapse_gen));
  v.push_back(
      RPU::make_unique<
          PWUKernelParameterOneHotProceduralFunctor<T, FunctorT, gp_count, SynapseParamGen>>(
          args..., synapse_gen));
}

template <
    typename T,
    template <typename, bool> class FunctorT,
    int gp_count,
    typename SynapseParamGen,
    typename... Args>
void addWriteNoiseProceduralFunctorKernels(
    pwukpvec_t<T> &v,
    const bool has_write_noise,
    const SynapseParamGen &synapse_gen,
    const Args &...args) {
  if (has_write_noise) {
    addProceduralFunctorKernels<T, FunctorT<T, true>, gp_count, SynapseParamGen>(
        v, synapse_gen, args...);
  } else {
    addProceduralFunctorKernels<T, FunctorT<T, false>, gp_count, SynapseParamGen>(
        v, synapse_gen, args...);
  }
}

/********************************************************************************
 * PWUKernelCounter
 *********************************************************************************/

#define RPU_PWU_COUNTER_KERNEL                                                                     \
  if (this->implicit_pulses) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, T, this->out_trans, this->out_trans, s, this->nblocks, this->nthreads,       \
        this->shared_mem, kernelPulseCounter,                                                      \
        (rpucuda_device->getPosPulseCountData(), rpucuda_device->getNegPulseCountData(),           \
         blm->getXData(), this->x_size, blm->getDData(), this->d_size, 1, m_batch));               \
  } else if (this->use_bo64) {                                                                     \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint64_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, this->shared_mem, kernelPulseCounter,                                      \
        (rpucuda_device->getPosPulseCountData(), rpucuda_device->getNegPulseCountData(),           \
         blm->getXCountsBo64Data(), this->x_size, blm->getDCountsBo64Data(), this->d_size,         \
         this->nK32, blm->getBo64Batch(m_batch),                                                   \
         blm->getKnData(up.update_bl_management, m_batch)));                                       \
  } else {                                                                                         \
    RPU_SWITCH_TRANS_TEMPLATE(                                                                     \
        T, one_sided, uint32_t, this->out_trans, this->out_trans, s, this->nblocks,                \
        this->nthreads, this->shared_mem, kernelPulseCounter,                                      \
        (rpucuda_device->getPosPulseCountData(), rpucuda_device->getNegPulseCountData(),           \
         x_counts_chunk ? x_counts_chunk : blm->getXCountsData(), this->x_size,                    \
         d_counts_chunk ? d_counts_chunk : blm->getDCountsData(), this->d_size, this->nK32,        \
         m_batch));                                                                                \
  }

template <typename T>
DEFINE_PWU_KERNEL_PARAMETER(
    PulseCounter,
    BatchBaseInf,
    /*run*/
    RPU_PWU_COUNTER_KERNEL;);

#undef RPU_PWU_COUNTER_KERNEL

#undef RPU_PWU_START_BATCH_SHARED_KERNEL
#undef RPU_PWU_START_BATCH_SHARED_INIT

#undef RPU_SWITCH_TRANS_TEMPLATE
#undef RPU_SWITCH_TRANS_TEMPLATE_OS
#undef RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR
#undef RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_WO
#undef RPU_LAUNCH_BO64_FUNCTOR_WO
#undef RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_OS
#undef RPU_SWITCH_TRANS_TEMPLATE_FUNCTOR_IMPLICIT

#undef DEFINE_PWU_KERNEL_PARAMETER
#undef DEFINE_PWU_KERNEL_BASE
} // namespace RPU
