/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"

namespace RPU {

template <typename T> class PulsedRPUDeviceCuda;
template <typename T> class PulsedUpdateMetaParameter;
template <typename T> class BitLineMaker;
template <typename T> class ChoppedWeightOutput;

// base class
template <typename T> class PWUKernelParameterBase {

public:
  PWUKernelParameterBase() {}; // default
  PWUKernelParameterBase(
      CudaContextPtr construction_context,
      int x_size_in,
      int d_size_in,
      int m_batch_in,
      int nK32_in,
      int use_bo64_in,
      bool out_trans_in,
      const PulsedUpdateMetaParameter<T> &up,
      std::string update_name) {

    // returns only valid=true if kernel type is allowed with
    // given m_batch/nK32/out_trans/sizeof_count settings

    // CAUTION: nblock + nthreads is expected to NOT depend on
    // out_trans/m_batch/nK32/sizeof_count

    max_block_count = construction_context->getSMCount() * RPU_UPDATE_BLOCKS_PER_SM;

    x_size = x_size_in;
    d_size = d_size_in;
    nK32 = nK32_in;
    size = d_size * x_size;
    m_batch = m_batch_in;
    out_trans = out_trans_in;
    use_bo64 = use_bo64_in;
    valid = true;
    implicit_pulses = up.needsImplicitPulses();

    if (implicit_pulses) {

      if (sizeof(T) == sizeof(double)) {
        RPU_FATAL("Double not supported yet.");
      } else {

        sizeof_count = sizeof(float);

        if (use_bo64) {
          valid = false;
        }
      }

    } else {

      if (use_bo64 > 0) {
        sizeof_count = sizeof(uint64_t);
      } else {
        sizeof_count = sizeof(uint32_t);
      }
    }

    name = update_name;
    if (out_trans) {
      name += "/Trans";
    }
    if (use_bo64 == 1) {
      name += "/BO64direct";
    }
    if (use_bo64 > 1) {
      name += "/BO64";
    }
    if (implicit_pulses) {
      name += "/Implicit";
    }

    if (use_bo64 > 0 && (nK32 > 1)) {
      valid = false;
    }

    if (use_bo64 > 0 && (!out_trans)) { // not supported by BLM
      valid = false;
    }
    use_cwo = false;
  };

  virtual void
  run(cudaStream_t s,
      T *dev_weights,
      int m_batch,
      const BitLineMaker<T> *blm,
      PulsedRPUDeviceCuda<T> *rpucuda_device,
      const PulsedUpdateMetaParameter<T> &up,
      curandState_t *dev_states,
      int one_sided = 0,
      uint32_t *x_counts_chunk = nullptr,
      uint32_t *d_counts_chunk = nullptr,
      const ChoppedWeightOutput<T> *cwo = nullptr) = 0;

  inline int getNStates() const { return this->nstates; };
  inline void setNStates(int n) { this->nstates = n; };
  inline bool isValid() const { return this->valid; };
  inline std::string getName() const { return this->name; };
  inline bool getOutTrans() const { return this->out_trans; };
  inline int getUseBo64() const { return this->use_bo64; };
  inline int getnK32() const { return this->nK32; };
  inline int getImplicitPulses() const { return this->implicit_pulses; };

  inline void forceBo64Translate() {
    if (this->use_bo64 == 1) {
      this->use_bo64 = 2;
    }
  }; // debug hack
  inline void forceNonTrans() { this->out_trans = false; }; // debug hack
  inline void force32() { this->use_bo64 = 0; };            // debug hack

  /* only for updates where all x (or all d) vectors are one-hot, see getOneHotStart of the BLM */
  inline bool isOneHot() const { return this->one_hot; };

  /* whether it can update with a part of the vectors of the BLM */
  inline bool supportsChunk() const {
    return !(use_bo64 || out_trans || implicit_pulses || one_hot);
  };

  inline void ensureChunk() {
    if (!supportsChunk()) {
      this->valid = false;
    }
  };

  inline void ensureCWO() {
    if (!this->use_cwo) {
      this->valid = false;
    }
  };

  inline void disableCWO() {
    if (this->use_cwo) {
      this->valid = false;
    }
  };

  virtual void print() const {

    if (!isValid()) {
      std::cout << name << ": Kernel is not valid!" << std::endl;
    } else {
      std::cout << name << std::endl;
      std::cout << "\t nthreads:\t " << nthreads << std::endl;
      std::cout << "\t nblocks:\t " << nblocks << std::endl;
      std::cout << "\t shared_mem:\t " << shared_mem << std::endl;
      std::cout << "\t out_trans:\t " << out_trans << std::endl;
      std::cout << "\t sizeof_count:\t " << sizeof_count << std::endl;
      std::cout << "\t nstates:\t " << nstates << std::endl;
      std::cout << "\t batch stride:\t " << max_batch_load_stride << std::endl;
      std::cout << "\t nK32:\t\t " << nK32 << std::endl;
      std::cout << "\t m_batch:\t " << m_batch << std::endl;
      std::cout << "\t x_size:\t " << x_size << std::endl;
      std::cout << "\t d_size:\t " << d_size << std::endl;
      std::cout << "\t size:\t\t " << size << std::endl;
      std::cout << "\t timing:\t " << timing << std::endl;
      std::cout << "\t implicit:\t " << implicit_pulses << std::endl;
      std::cout << "\t use_cwo:\t " << use_cwo << std::endl;
    }
  };

public:
  T timing = 0.0;

protected:
  /* Shared memory for each block, if up to max_resident_blocks run at the same time on one SM.
     Small matrices need fewer blocks, so that each can use more. The total is limited, to leave
     enough of the L1 cache for the weights. */
  int getMaxSharedMem(CudaContextPtr context, int max_resident_blocks) const {
    const int n_sm = context->getSMCount();
    const int blocks_per_sm = MAX((nblocks + n_sm - 1) / n_sm, 1);
    const int n_blocks = MIN(blocks_per_sm, max_resident_blocks);
    return MIN(context->getSharedMemPerBlock(n_blocks), RPU_UPDATE_SHARED_MEM_PER_SM / n_blocks);
  };

  int x_size = 0;
  int d_size = 0;
  int size = 0;

  std::string name;
  int shared_mem = 0;
  int shared_mem_per_batch = 0;
  bool out_trans = false;
  bool implicit_pulses = false;
  int sizeof_count = 4;
  int use_bo64 = 0;
  int nK32 = 1;
  int m_batch = 1;
  int max_batch_load_stride = 0;
  int nstates = 0;

  int nthreads = 0;
  int nblocks = 0;
  int max_block_count = 0;
  bool use_cwo = false;
  bool one_hot = false;
  bool valid = false;
};

template <typename T> using pwukp_t = std::shared_ptr<PWUKernelParameterBase<T>>;

template <typename T> using pwukpvec_t = std::vector<pwukp_t<T>>;

} // namespace RPU
