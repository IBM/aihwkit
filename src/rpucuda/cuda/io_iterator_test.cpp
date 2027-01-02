/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "cuda_math_util.h"
#include "cuda_util.h"
#include "io_iterator.h"
#include "math_util.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>

#define TOLERANCE 1e-5

namespace {

using namespace RPU;

template <typename T> class IteratorTestFixture : public ::testing::Test {
public:
  void SetUp() {

    N = 4;  // number of images ("real" batch)
    m = 10; // number of kernbels for conv
    size = 20;
    unfolded_matrix_size = m * size; // in "conv" space without N.
    orig_matrix_size = 40;           // in "image" space without N

    index = new int[unfolded_matrix_size];
    orig_vector = new T[orig_matrix_size * N];
    orig_vector2 = new T[orig_matrix_size * N];
    unfolded_vector = new T[unfolded_matrix_size * N];
    unfolded_vector2 = new T[unfolded_matrix_size * N];

    unsigned int seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::default_random_engine generator{seed};
    std::uniform_real_distribution<float> udist(0, orig_matrix_size + 2);
    auto urnd = std::bind(udist, generator);

    for (int i = 0; i < orig_matrix_size * N; i++) {
      orig_vector[i] = (num_t)urnd(); // some random numnbers
      orig_vector2[i] = orig_vector[i];
    }
    for (int i = 0; i < unfolded_matrix_size; i++) {
      index[i] = floor(urnd()); // indices [0.. orig_matrix_size+2)
    }

    for (int i = 0; i < unfolded_matrix_size * N; i++) {
      int idx = index[i % unfolded_matrix_size];
      unfolded_vector[i] =
          idx <= 1 ? (num_t)idx
                   : (orig_vector[idx - 2 + i / unfolded_matrix_size * orig_matrix_size]);
      unfolded_vector2[i] = unfolded_vector[i];
    }
    context = &context_container;
    dev_orig_vector = RPU::make_unique<CudaArray<T>>(context, orig_matrix_size * N, orig_vector);
    dev_orig_vector2 = RPU::make_unique<CudaArray<T>>(context, orig_matrix_size * N, orig_vector2);
    dev_unfolded_vector =
        RPU::make_unique<CudaArray<T>>(context, unfolded_matrix_size * N, unfolded_vector);
    dev_unfolded_vector2 =
        RPU::make_unique<CudaArray<T>>(context, unfolded_matrix_size * N, unfolded_vector2);
    dev_index = RPU::make_unique<CudaArray<int>>(context, unfolded_matrix_size, index);

    std::vector<int> v(m);
    std::iota(v.begin(), v.end(), 0);
    m_slice = MIN(5, m);
    int s = 0;
    batch_indices = new int[m * N];

    for (int i = 0; i < N; i++) {
      std::shuffle(v.begin(), v.end(), generator);
      for (int j = 0; j < m; j++) {
        batch_indices[s++] = v[j];
      }
    }
    dev_batch_indices = RPU::make_unique<CudaArray<int>>(context, N * m, batch_indices);

    context->synchronizeDevice();
  };

  void TearDown() {
    delete[] unfolded_vector;
    delete[] unfolded_vector2;
    delete[] orig_vector;
    delete[] orig_vector2;
    delete[] index;
    delete[] batch_indices;
  };

  CudaContext context_container{-1, false};
  CudaContextPtr context;
  std::unique_ptr<CudaArray<T>> dev_orig_vector;
  std::unique_ptr<CudaArray<T>> dev_orig_vector2;
  std::unique_ptr<CudaArray<T>> dev_unfolded_vector;
  std::unique_ptr<CudaArray<T>> dev_unfolded_vector2;
  std::unique_ptr<CudaArray<int>> dev_index;
  std::unique_ptr<CudaArray<int>> dev_batch_indices;

  T *unfolded_vector, *unfolded_vector2;
  T *orig_vector, *orig_vector2;
  int *index;
  int *batch_indices;
  int unfolded_matrix_size, N, orig_matrix_size, size, m, m_slice;
};

typedef ::testing::Types<num_t> num_types;

TYPED_TEST_SUITE(IteratorTestFixture, num_types);

TYPED_TEST(IteratorTestFixture, copyWithIteratorNoIterator) {
  CUDA_TIMING_INIT;
  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(),
      this->dev_unfolded_vector2->getDataConst(), this->unfolded_matrix_size * this->N);
  CUDA_TIMING_STOP(this->context, "Copy without iterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);
  this->dev_unfolded_vector2->copyTo(this->unfolded_vector2);

  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->unfolded_vector2[i]);
  }
  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndicatorInputIterator) {
  CUDA_TIMING_INIT;

  TypeParam scale = (TypeParam)2;
  IndicatorInputIterator<TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->orig_vector[this->N], scale);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndicatorInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(
        this->unfolded_vector[i],
        (TypeParam)(this->orig_vector[this->N] == this->orig_vector[i]) * scale);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, NegateInputIterator) {
  CUDA_TIMING_INIT;

  NegateInputIterator<TypeParam> in_iter(this->dev_orig_vector->getDataConst());
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with NegateInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], -this->orig_vector[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, LogInputIterator) {
  CUDA_TIMING_INIT;

  LogInputIterator<TypeParam> in_iter(this->dev_orig_vector->getDataConst());
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with LogInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_NEAR(this->unfolded_vector[i], (float)std::log((float)this->orig_vector[i]), 1e-5);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, DiagInputIterator) {
  CUDA_TIMING_INIT;

  DiagInputIterator<TypeParam, TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->orig_matrix_size, (int)0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with DiagInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  int j = 0;
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    if (i % (this->orig_matrix_size + 1) == 0) {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->orig_vector[j++]);
    } else {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], (TypeParam)0.0);
    };
  };

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, DiagInputIteratorOffset) {
  CUDA_TIMING_INIT;

  const int offset = 10;
  DiagInputIterator<TypeParam, TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->orig_matrix_size, offset);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N - offset);

  CUDA_TIMING_STOP(this->context, "Copy with DiagInputIterator w/Offset");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference

  for (int i = offset; i < this->orig_matrix_size * this->N; i++) {
    if (i % (this->orig_matrix_size + 1) == 0) {
      ASSERT_FLOAT_EQ(
          this->unfolded_vector[i - offset], this->orig_vector[i / (this->orig_matrix_size + 1)]);
    } else {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i - offset], (TypeParam)0.0);
    }
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, DiagInputIteratorDiagOffset) {
  CUDA_TIMING_INIT;

  const int diag_offset = 2;
  DiagInputIterator<TypeParam, TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->N, 0, diag_offset);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with DiagInputIterator w/DiagOffset");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  int j = 0;
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    if ((i % (this->N * this->N)) % (this->N + 1) == 0) {
      std::cout << i << std::endl;
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->orig_vector[(diag_offset + j++) % this->N]);
    } else {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], (TypeParam)0.0);
    }
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, EyeInputIterator) {
  CUDA_TIMING_INIT;

  EyeInputIterator<TypeParam> in_iter(this->orig_matrix_size, (int)0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with EyeInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    if (i % (this->orig_matrix_size + 1) == 0) {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], (TypeParam)1.0);
    } else {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i], (TypeParam)0.0);
    };
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, EyeInputIteratorOffset) {
  CUDA_TIMING_INIT;

  int offset = 10;
  EyeInputIterator<TypeParam> in_iter(this->orig_matrix_size, offset);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->orig_matrix_size * this->N - offset);

  CUDA_TIMING_STOP(this->context, "Copy with EyeInputIterator w/Offset");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = offset; i < this->orig_matrix_size * this->N; i++) {
    if (i % (this->orig_matrix_size + 1) == 0) {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i - offset], (TypeParam)1.0);
    } else {
      ASSERT_FLOAT_EQ(this->unfolded_vector[i - offset], (TypeParam)0.0);
    };
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderInputIterator) {
  CUDA_TIMING_INIT;

  IndexReaderInputIterator<TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->dev_index->getDataConst(),
      this->orig_matrix_size, this->unfolded_matrix_size);
  this->dev_unfolded_vector->setConst(0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->unfolded_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderTransInputIterator) {
  CUDA_TIMING_INIT;

  RPU::math::permute132(
      this->unfolded_vector2, this->unfolded_vector, this->m, this->size, this->N, false);

  IndexReaderTransInputIterator<TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->dev_index->getDataConst(),
      this->orig_matrix_size, this->m, this->unfolded_matrix_size, this->m * this->N);
  this->dev_unfolded_vector->setConst(0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderTransInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->unfolded_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}
TYPED_TEST(IteratorTestFixture, PermuterTransInputIterator) {
  CUDA_TIMING_INIT;

  RPU::math::permute132(
      this->unfolded_vector, this->unfolded_vector2, this->m, this->size, this->N, false);

  PermuterTransInputIterator<TypeParam> in_iter(
      this->dev_unfolded_vector->getDataConst(), this->m, this->m * this->size, this->m * this->N);
  this->dev_unfolded_vector2->setConst(0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector2->getData(), in_iter,
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with PermuterTransInputIterator");

  this->dev_unfolded_vector2->copyTo(this->unfolded_vector2);

  // compare to reference
  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->unfolded_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, PermuterTransOutputIterator) {
  CUDA_TIMING_INIT;

  // first permute and set to device. PermuterTrans should de-permute it to match the original
  RPU::math::permute132(
      this->unfolded_vector2, this->unfolded_vector, this->m, this->size, this->N, false);

  this->dev_unfolded_vector->assign(this->unfolded_vector2);
  this->dev_unfolded_vector2->setConst(0);
  this->context->synchronizeDevice();

  PermuterTransOutputIterator<TypeParam> out_iter(
      this->dev_unfolded_vector2->getData(), this->m, this->m * this->size, this->m * this->N);

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, out_iter, this->dev_unfolded_vector->getDataConst(),
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with PermuterTransOutputIterator");

  this->dev_unfolded_vector2->copyTo(this->unfolded_vector2);

  // compare to reference
  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->unfolded_vector[i], this->unfolded_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderTransOutputIterator) {
  CUDA_TIMING_INIT;

  RPU::math::permute132(
      this->unfolded_vector2, this->unfolded_vector, this->m, this->size, this->N, false);
  this->dev_unfolded_vector->assign(this->unfolded_vector2); // now transposed

  this->dev_orig_vector2->setConst(0);
  this->context->synchronizeDevice();

  IndexReaderTransOutputIterator<TypeParam> out_iter(
      this->dev_orig_vector2->getData(), this->dev_index->getDataConst(), this->orig_matrix_size,
      this->m, this->m * this->size, this->m * this->N);

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, out_iter,
      this->dev_unfolded_vector->getDataConst(), // transposed
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderTransOutputIterator");

  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    this->orig_vector[i] = 0;
  }
  // compare to reference
  this->dev_orig_vector2->copyTo(this->orig_vector2);

  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    int idx = this->index[i % this->unfolded_matrix_size] - 2;
    if (idx >= 0) {
      int j = idx + i / this->unfolded_matrix_size * this->orig_matrix_size;
      this->orig_vector[j] += this->unfolded_vector[i]; // the not transposed one
    }
  }
  // compare to reference
  this->dev_orig_vector2->copyTo(this->orig_vector2);
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->orig_vector[i], this->orig_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderOutputIterator) {
  CUDA_TIMING_INIT;

  this->dev_orig_vector2->setConst(0);
  this->context->synchronizeDevice();

  IndexReaderOutputIterator<TypeParam> out_iter(
      this->dev_orig_vector2->getData(), this->dev_index->getDataConst(), this->orig_matrix_size,
      this->m * this->size);

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, out_iter, this->dev_unfolded_vector->getDataConst(),
      this->unfolded_matrix_size * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderOutputIterator");

  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    this->orig_vector[i] = 0;
  }

  for (int i = 0; i < this->unfolded_matrix_size * this->N; i++) {
    int idx = this->index[i % this->unfolded_matrix_size] - 2;
    if (idx >= 0) {
      int j = idx + i / this->unfolded_matrix_size * this->orig_matrix_size;
      this->orig_vector[j] += this->unfolded_vector[i];
    }
  }
  // compare to reference
  this->dev_orig_vector2->copyTo(this->orig_vector2);
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->orig_vector[i], this->orig_vector2[i]);
  }
  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderSliceInputIterator) {
  CUDA_TIMING_INIT;

  IndexReaderSliceInputIterator<false, TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->dev_index->getDataConst(),
      this->orig_matrix_size, this->size, this->m, this->N, this->m_slice,
      this->dev_batch_indices->getDataConst());

  this->dev_unfolded_vector->setConst(0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->size * this->m_slice * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderSliceInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->m_slice * this->size * this->N; i++) {

    TypeParam v = this->unfolded_vector[i];

    // no trans
    int x_idx = i % this->size;
    int mslice_idx = (i % (this->m_slice * this->size)) / this->size;
    int N_idx = i / (this->m_slice * this->size);

    int m_idx = this->batch_indices[mslice_idx + N_idx * this->m];

    TypeParam v2 =
        this->unfolded_vector2[x_idx + m_idx * this->size + this->m * this->size * N_idx];

    ASSERT_FLOAT_EQ(v2, v);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderSliceInputIteratorTrans) {
  CUDA_TIMING_INIT;

  IndexReaderSliceInputIterator<true, TypeParam> in_iter(
      this->dev_orig_vector->getDataConst(), this->dev_index->getDataConst(),
      this->orig_matrix_size, this->size, this->m, this->N, this->m_slice,
      this->dev_batch_indices->getDataConst());

  this->dev_unfolded_vector->setConst(0);
  this->context->synchronizeDevice();

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, this->dev_unfolded_vector->getData(), in_iter,
      this->size * this->m_slice * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderSliceInputIterator");

  this->dev_unfolded_vector->copyTo(this->unfolded_vector);

  // compare to reference
  for (int i = 0; i < this->m_slice * this->size * this->N; i++) {

    TypeParam v = this->unfolded_vector[i];

    // trans
    int x_idx = i / (this->m_slice * this->N);
    int mslice_idx = i % this->m_slice;
    int N_idx = (i % (this->m_slice * this->N)) / this->m_slice;

    int m_idx = this->batch_indices[mslice_idx + N_idx * this->m];

    TypeParam v2 = this->unfolded_vector2[m_idx + x_idx * this->m + this->m * this->size * N_idx];

    ASSERT_FLOAT_EQ(v2, v);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderSliceOutputIterator) {
  CUDA_TIMING_INIT;

  this->dev_orig_vector2->setConst(0);
  this->context->synchronizeDevice();

  IndexReaderSliceOutputIterator<false, TypeParam> out_iter(
      this->dev_orig_vector2->getData(), this->dev_index->getDataConst(), this->orig_matrix_size,
      this->size, this->m, this->N, this->m_slice, this->dev_batch_indices->getDataConst());

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, out_iter, this->dev_unfolded_vector->getDataConst(),
      this->size * this->m_slice * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderSliceOutputIterator");

  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    this->orig_vector[i] = 0;
  }

  for (int i = 0; i < this->size * this->m_slice * this->N; i++) {

    // no trans
    int x_idx = i % this->size;
    int mslice_idx = (i % (this->m_slice * this->size)) / this->size;
    int N_idx = i / (this->m_slice * this->size);

    int m_idx = this->batch_indices[mslice_idx + N_idx * this->m];

    int k = x_idx + m_idx * this->size + this->m * this->size * N_idx;

    int idx = this->index[k % this->unfolded_matrix_size] - 2;
    if (idx >= 0) {
      int j = idx + k / this->unfolded_matrix_size * this->orig_matrix_size;
      this->orig_vector[j] += this->unfolded_vector[i];
    }
  }
  // compare to reference
  this->dev_orig_vector2->copyTo(this->orig_vector2);

  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->orig_vector[i], this->orig_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

TYPED_TEST(IteratorTestFixture, IndexReaderSliceOutputIteratorTrans) {
  CUDA_TIMING_INIT;

  this->dev_orig_vector2->setConst(0);
  this->context->synchronizeDevice();

  IndexReaderSliceOutputIterator<true, TypeParam> out_iter(
      this->dev_orig_vector2->getData(), this->dev_index->getDataConst(), this->orig_matrix_size,
      this->size, this->m, this->N, this->m_slice, this->dev_batch_indices->getDataConst());

  CUDA_TIMING_START(this->context);
  math::copyWithIterator(
      this->context, out_iter, this->dev_unfolded_vector->getDataConst(),
      this->size * this->m_slice * this->N);

  CUDA_TIMING_STOP(this->context, "Copy with IndexReaderSliceOutputIteratorTrans");

  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    this->orig_vector[i] = 0;
  }

  for (int i = 0; i < this->size * this->m_slice * this->N; i++) {

    // trans
    int x_idx = i / (this->m_slice * this->N);
    int mslice_idx = i % this->m_slice;
    int N_idx = (i % (this->m_slice * this->N)) / this->m_slice;

    int m_idx = this->batch_indices[mslice_idx + N_idx * this->m];

    int k = m_idx + x_idx * this->m + this->m * this->size * N_idx;

    int idx = this->index[k % this->unfolded_matrix_size] - 2;
    if (idx >= 0) {
      int j = idx + k / this->unfolded_matrix_size * this->orig_matrix_size;
      this->orig_vector[j] += this->unfolded_vector[i];
    }
  }
  // compare to reference
  this->dev_orig_vector2->copyTo(this->orig_vector2);
  for (int i = 0; i < this->orig_matrix_size * this->N; i++) {
    ASSERT_FLOAT_EQ(this->orig_vector[i], this->orig_vector2[i]);
  }

  CUDA_TIMING_DESTROY;
}

// Verify Stage 4: FastDiv strength-reduced Conv2D iterators on prime and ResNet-like shapes,
// including non-zero operator+ offsets.
TYPED_TEST(IteratorTestFixture, FastDivPrimeAndResNetShapes) {
  using T = TypeParam;
  struct Shape {
    int N;
    int m;
    int size;
    int orig_size;
    int offset;
  };
  const std::vector<Shape> shapes = {
      {1, 1, 1, 3, 0},
      {17, 49, 147, 576, 13},
      {32, 196, 64, 384, 71},
      {7, 13, 29, 97, 5},
  };

  std::default_random_engine generator{5151};
  for (const auto &sh : shapes) {
    const int unfolded = sh.m * sh.size;
    const int total = unfolded * sh.N;
    const int count = total - sh.offset;
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> idist(0, sh.orig_size + 1);

    std::vector<T> orig(sh.orig_size * sh.N);
    for (auto &v : orig) {
      v = (T)fdist(generator);
    }
    std::vector<int> idx(unfolded);
    for (auto &v : idx) {
      v = idist(generator);
    }
    std::vector<T> src(total);
    for (auto &v : src) {
      v = (T)fdist(generator);
    }

    CudaArray<T> dev_orig(this->context, orig);
    CudaArray<int> dev_idx(this->context, idx);
    CudaArray<T> dev_src(this->context, src);
    CudaArray<T> dev_out(this->context, count);
    this->context->synchronize();

    // 1. IndexReaderInputIterator (with offset)
    {
      IndexReaderInputIterator<T> it(
          dev_orig.getDataConst(), dev_idx.getDataConst(), sh.orig_size, unfolded);
      math::copyWithIterator(this->context, dev_out.getData(), it + sh.offset, count);
      std::vector<T> got = dev_out.cpu();
      for (int j = 0; j < count; j++) {
        const int i = j + sh.offset;
        const int d_idx = idx[i % unfolded];
        const T ref = d_idx <= 1 ? (T)d_idx : orig[(d_idx - 2) + (i / unfolded) * sh.orig_size];
        ASSERT_FLOAT_EQ(got[j], ref) << "IndexReaderInput j=" << j;
      }
    }

    // 2. IndexReaderTransInputIterator (with offset)
    {
      const int L = sh.m * sh.N;
      IndexReaderTransInputIterator<T> it(
          dev_orig.getDataConst(), dev_idx.getDataConst(), sh.orig_size, sh.m, unfolded, L);
      math::copyWithIterator(this->context, dev_out.getData(), it + sh.offset, count);
      std::vector<T> got = dev_out.cpu();
      for (int j = 0; j < count; j++) {
        const int idx_val = j + sh.offset;
        const int i = (idx_val % L) / sh.m * unfolded + (idx_val % sh.m) + idx_val / L * sh.m;
        const int d_idx = idx[i % unfolded];
        const T ref = d_idx <= 1 ? (T)d_idx : orig[(d_idx - 2) + (i / unfolded) * sh.orig_size];
        ASSERT_FLOAT_EQ(got[j], ref) << "IndexReaderTransInput j=" << j;
      }
    }

    // 3. PermuterTransInputIterator (with offset)
    {
      const int L = sh.m * sh.N;
      PermuterTransInputIterator<T> it(dev_src.getDataConst(), sh.m, unfolded, L);
      math::copyWithIterator(this->context, dev_out.getData(), it + sh.offset, count);
      std::vector<T> got = dev_out.cpu();
      for (int j = 0; j < count; j++) {
        const int idx_val = j + sh.offset;
        const int i = (idx_val % L) / sh.m * unfolded + (idx_val % sh.m) + idx_val / L * sh.m;
        ASSERT_FLOAT_EQ(got[j], src[i]) << "PermuterTransInput j=" << j;
      }
    }

    // 4. PermuterTransOutputIterator (full scatter)
    {
      const int L = sh.m * sh.N;
      CudaArray<T> dev_perm(this->context, total);
      dev_perm.setConst((T)0.0);
      PermuterTransOutputIterator<T> out_it(dev_perm.getData(), sh.m, unfolded, L);
      math::copyWithIterator(this->context, out_it, dev_src.getDataConst(), total);
      std::vector<T> got = dev_perm.cpu();
      std::vector<T> ref(total, (T)0.0);
      for (int idx_val = 0; idx_val < total; idx_val++) {
        const int i = (idx_val % L) / sh.m * unfolded + (idx_val % sh.m) + idx_val / L * sh.m;
        ref[i] = src[idx_val];
      }
      for (int i = 0; i < total; i++) {
        ASSERT_FLOAT_EQ(got[i], ref[i]) << "PermuterTransOutput i=" << i;
      }
    }

    // 5. IndexReaderTransOutputIterator (full atomicAdd scatter)
    {
      const int L = sh.m * sh.N;
      CudaArray<T> dev_acc(this->context, sh.orig_size * sh.N);
      dev_acc.setConst((T)0.0);
      IndexReaderTransOutputIterator<T> out_it(
          dev_acc.getData(), dev_idx.getDataConst(), sh.orig_size, sh.m, unfolded, L);
      math::copyWithIterator(this->context, out_it, dev_src.getDataConst(), total);
      std::vector<T> got = dev_acc.cpu();
      std::vector<double> ref(sh.orig_size * sh.N, 0.0);
      for (int idx_val = 0; idx_val < total; idx_val++) {
        const int i = (idx_val % L) / sh.m * unfolded + (idx_val % sh.m) + idx_val / L * sh.m;
        const int d_idx = idx[i % unfolded] - 2;
        if (d_idx >= 0) {
          ref[d_idx + (i / unfolded) * sh.orig_size] += (double)src[idx_val];
        }
      }
      for (int i = 0; i < sh.orig_size * sh.N; i++) {
        ASSERT_NEAR((double)got[i], ref[i], 1e-3) << "IndexReaderTransOutput i=" << i;
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  resetCuda();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
