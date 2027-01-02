# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

# Simulator main files.
file(GLOB RPU_GPU_SRCS *.cu)
list(FILTER RPU_GPU_SRCS EXCLUDE REGEX ".*_test_kernel.cu$")
set(RPU_GPU_SRCS ${RPU_GPU_SRCS} PARENT_SCOPE)

# Simulator test files.
file(GLOB RPU_GPU_TEST_SRCS *_test.cpp)
set(RPU_GPU_TEST_SRCS ${RPU_GPU_TEST_SRCS} PARENT_SCOPE)
