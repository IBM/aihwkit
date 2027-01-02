# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

cmake_minimum_required(VERSION 3.18.0)
project(aihwkit C CXX)

# Project options.
option(BUILD_TEST "Build C++ test binaries" OFF)
option(BUILD_EXTENSION "Build additional C++ tools" OFF)
option(USE_CUDA "Build with CUDA support" $ENV{USE_CUDA})

# experimental precision flags
option(RPU_USE_FP16 "EXPERIMENTAL: Build FP16 support (only available with CUDA)" OFF)
option(RPU_USE_DOUBLE "EXPERIMENTAL: Build DOUBLE support" OFF)
option(RPU_PARAM_FP16 "EXPERIMENTAL: Use FP16 for (4 + 2) CUDA params" OFF)
option(RPU_BFLOAT_AS_FP16 "EXPERIMENTAL: Use bfloat instead of half for FP16 (only supported for A100+, CUDA 12)" OFF)

option(RPU_USE_EXACT_PULSE_NOISE "Use the exact (but slower) normal random numbers for the noise of the pulsed CUDA update" OFF)

option(RPU_DEBUG "Enable debug printing" OFF)
option(RPU_USE_FASTMOD "Use fast mod" OFF)
option(RPU_USE_FASTRAND "Use fastrand" OFF)
option(RPU_USE_TORCH_BUFFERS "Use torch buffers for RPUCuda" ON)

# C++ standard used for every target (17 or 20). Leave empty to pick it up from
# the installed torch headers (see cmake/dependencies.cmake): torch <= 2.13
# builds with C++17, torch >= 2.14 requires C++20.
set(RPU_CXX_STANDARD "" CACHE STRING "C++ standard (17, 20). Empty: detect from torch headers")

set(RPU_BLAS "OpenBLAS" CACHE STRING "BLAS backend of choice (OpenBLAS, MKL, Accelerate)")
set(RPU_CUDA_ARCHITECTURES "75;80;89;120" CACHE STRING "Target CUDA architectures")

# Append the virtualenv library path to cmake.
if(DEFINED ENV{VIRTUAL_ENV})
  include_directories("$ENV{VIRTUAL_ENV}/include")
  link_directories("$ENV{VIRTUAL_ENV}/lib")
  set(CMAKE_PREFIX_PATH "$ENV{VIRTUAL_ENV}")
endif()

# Check for dependencies.
include(cmake/dependencies.cmake)
include(cmake/dependencies_cuda.cmake)
include(cmake/dependencies_test.cmake)

# Internal variables.
set(CUDA_TARGET_PROPERTIES POSITION_INDEPENDENT_CODE ON
                           CUDA_RESOLVE_DEVICE_SYMBOLS ON
                           CUDA_SEPARABLE_COMPILATION ON
                           CXX_STANDARD ${RPU_CXX_STANDARD}
                           CUDA_STANDARD ${RPU_CXX_STANDARD})

# Set compilation flags.
if(WIN32)
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2")
  set(CMAKE_CXX_STANDARD ${RPU_CXX_STANDARD})
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wno-narrowing -Wno-strict-overflow")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -ftree-vectorize")
endif()

if (APPLE)
  string(APPEND CMAKE_CXX_FLAGS " -fvisibility=hidden")
endif()

# Add rpucuda sources and target.
add_subdirectory(src/rpucuda)
include_directories(SYSTEM src/rpucuda)

add_library(RPU_CPU ${RPU_CPU_SRCS})

target_link_libraries(RPU_CPU ${RPU_DEPENDENCY_LIBS})
if(WIN32)
  target_link_libraries(RPU_CPU c10.lib torch_cpu.lib)
endif()

set_target_properties(RPU_CPU PROPERTIES CXX_STANDARD ${RPU_CXX_STANDARD}
  POSITION_INDEPENDENT_CODE ON)

add_compile_definitions(RPU_USE_WITH_TORCH)
if (RPU_USE_DOUBLE)
  add_compile_definitions(RPU_USE_DOUBLE)
  message(STATUS "Add DOUBLE as RPU number type.")
endif(RPU_USE_DOUBLE)


if(USE_CUDA)
  add_subdirectory(src/rpucuda/cuda)
  include_directories(SYSTEM src/rpucuda/cuda)
  add_library(RPU_GPU ${RPU_GPU_SRCS})

  # Make the BLAS (MKL/OpenBLAS) headers visible to nvcc. A global
  # include_directories(SYSTEM ...) is not reliably forwarded to the CUDA host
  # compilation on all toolchains (e.g. a conda-provided nvcc), which otherwise
  # fails to find mkl.h / cblas.h while compiling the .cu sources.
  foreach(_blas_inc ${RPU_BLAS_INCLUDE_DIRS})
    if(_blas_inc)
      set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -isystem ${_blas_inc}")
    endif()
  endforeach()

  # CUDA 13 / GCC 15: nvcc's cudafe front-end re-emits some PyTorch headers
  # (e.g. ATen/core/List_inl.h) in a form that trips GCC 15's new -Wtemplate-body
  # check, which defaults to a hard error. The code itself is valid, so downgrade
  # it back to a warning for the host compilation of the .cu sources.
  # (-Wtemplate-body only exists in GCC 15+.)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
     CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-Wno-error=template-body")
  endif()

  if (RPU_USE_FP16)
    add_compile_definitions(RPU_USE_FP16)
    if (RPU_BFLOAT_AS_FP16)
      add_compile_definitions(RPU_BFLOAT_AS_FP16)
      message(STATUS "Add BFLOAT16 as RPU number type.")
    else (RPU_BFLOAT_AS_FP16)
      message(STATUS "Add FP16 as RPU number type.")
    endif (RPU_BFLOAT_AS_FP16)
  endif(RPU_USE_FP16)


  if (RPU_PARAM_FP16)
    add_compile_definitions(RPU_PARAM_FP16)
    message(STATUS "Use FP16 parameters for CUDA (for all RPU number types).")
  endif(RPU_PARAM_FP16)

  if (RPU_USE_EXACT_PULSE_NOISE)
    add_compile_definitions(RPU_USE_EXACT_PULSE_NOISE)
    message(STATUS "Use exact normal random numbers for the pulsed CUDA update.")
  endif(RPU_USE_EXACT_PULSE_NOISE)

  target_link_libraries(RPU_GPU RPU_CPU cublas curand ${RPU_DEPENDENCY_LIBS})
  if(WIN32)
    target_link_libraries(RPU_GPU c10_cuda.lib torch_cuda.lib)
  endif(WIN32)

  set_target_properties(RPU_GPU PROPERTIES ${CUDA_TARGET_PROPERTIES})
  set_property(TARGET RPU_GPU PROPERTY CUDA_ARCHITECTURES ${RPU_CUDA_ARCHITECTURES})

  if (RPU_USE_TORCH_BUFFERS)
    add_compile_definitions(RPU_TORCH_CUDA_BUFFERS)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcudafe --diag_suppress=186")
  endif(RPU_USE_TORCH_BUFFERS)

  if(${CUDAToolkit_VERSION_MAJOR} LESS 11)
    # The "cub" target only exists if cub was downloaded during build.
    if(TARGET cub)
        add_dependencies(RPU_GPU cub)
    endif()
  endif()
endif(USE_CUDA)

# Add aihwkit targets.
add_subdirectory(src/aihwkit/simulator)

# Add extension targets.
if (BUILD_EXTENSION)
  add_subdirectory(src/aihwkit/extension)

  add_library(AIHWKIT_EXTENSION_OPS ${AIHWKIT_EXTENSION_OPS_CPU_SRCS})

  set_target_properties(AIHWKIT_EXTENSION_OPS PROPERTIES CXX_STANDARD ${RPU_CXX_STANDARD}
    POSITION_INDEPENDENT_CODE ON)

  target_link_libraries(AIHWKIT_EXTENSION_OPS
    PUBLIC
      torch_python
      c10
      torch_cpu
  )
  target_include_directories(AIHWKIT_EXTENSION_OPS PRIVATE src/aihwkit/extension/extension_src)

  if(WIN32)
    target_link_libraries(AIHWKIT_EXTENSION_OPS c10.lib torch_cpu.lib)
  endif()

  if(USE_CUDA)
    add_library(AIHWKIT_EXTENSION_OPS_GPU ${AIHWKIT_EXTENSION_OPS_GPU_SRCS})
    target_link_libraries(AIHWKIT_EXTENSION_OPS_GPU
      PUBLIC
        AIHWKIT_EXTENSION_OPS
        c10_cuda
        torch_cuda
        cudart
    )
    target_include_directories(AIHWKIT_EXTENSION_OPS_GPU PRIVATE src/aihwkit/extension/extension_src)

    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcudafe --diag_suppress=186")
    set_target_properties(AIHWKIT_EXTENSION_OPS_GPU PROPERTIES ${CUDA_TARGET_PROPERTIES})
    set_property(TARGET AIHWKIT_EXTENSION_OPS_GPU PROPERTY CUDA_ARCHITECTURES ${RPU_CUDA_ARCHITECTURES})

    if(WIN32)
      target_link_libraries(AIHWKIT_EXTENSION_OPS_GPU c10_cuda.lib torch_cuda.lib)
    endif(WIN32)

  endif()

  set(extension_module_name aihwkit_extension)
  pybind11_add_module(${extension_module_name} MODULE ${EXTENSION_BINDINGS_SRCS})
  target_link_libraries(${extension_module_name} PRIVATE torch_python)
  target_include_directories(${extension_module_name} PRIVATE src/aihwkit/extension/extension_src)
  target_include_directories(${extension_module_name} PRIVATE src/aihwkit/extension/extension_src/ops)
  set_target_properties(${extension_module_name} PROPERTIES CXX_STANDARD ${RPU_CXX_STANDARD}
    POSITION_INDEPENDENT_CODE ON)

  if (USE_CUDA)
    target_link_libraries(${extension_module_name}
      PRIVATE
        AIHWKIT_EXTENSION_OPS_GPU
        AIHWKIT_EXTENSION_OPS
    )
  else()
    target_link_libraries(${extension_module_name} PRIVATE AIHWKIT_EXTENSION_OPS)
  endif()

  install(TARGETS ${extension_module_name} DESTINATION "aihwkit/extension")

  add_custom_command(TARGET ${extension_module_name} POST_BUILD
    COMMAND stubgen --module "src/aihwkit/extension" --output .
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
  )
endif(BUILD_EXTENSION)



# Add tests. They are only compiled with the target cpp_tests, and use the same
# library as the python module.
if(BUILD_TEST)

  enable_testing()
  add_custom_target(cpp_tests) # builds all tests, but not the python module

  # The CUDA libraries that were installed with torch might have another version
  # than the CUDA toolkit. Load all from torch (as in python), as mixing them
  # fails. Without such libraries in torch's environment, nothing is changed.
  file(GLOB CMAKE_BUILD_RPATH "${TORCH_LIB_DIR}/../../nvidia/*/lib")

  foreach(test_src ${RPU_CPU_TEST_SRCS} ${RPU_GPU_TEST_SRCS})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} EXCLUDE_FROM_ALL ${test_src})
    target_include_directories(${test_name} SYSTEM PRIVATE ${GTest_INCLUDE_DIRS})
    target_link_directories(${test_name} PRIVATE ${GTest_LIBRARY_DIR})
    target_link_libraries(${test_name} gtest gmock)
    target_link_libraries(${test_name} c10 torch_cpu)
    set_target_properties(${test_name} PROPERTIES CXX_STANDARD ${RPU_CXX_STANDARD}
      POSITION_INDEPENDENT_CODE ON)

    if(WIN32)
      target_link_libraries(${test_name} c10.lib torch_cpu.lib)
    endif()

    # Link to main library.
    target_link_libraries(${test_name} RPU_CPU ${RPU_DEPENDENCY_LIBS})

    if(${test_src} IN_LIST RPU_GPU_TEST_SRCS)
      # Torch can only allocate GPU memory (for the buffers) if torch_cuda is
      # loaded. Thus, link it even though none of its symbols is used directly,
      # together with the libraries it needs, as some linkers drop them otherwise.
      # Without the new dtags, LD_LIBRARY_PATH cannot override the paths above.
      if(WIN32)
        target_link_libraries(${test_name} torch_cuda c10_cuda)
      else()
        target_link_libraries(${test_name}
          -Wl,--disable-new-dtags
          -Wl,--no-as-needed,-ltorch_cuda,-ltorch_cpu,-lc10_cuda,-lc10,--as-needed)
      endif()
      target_link_libraries(${test_name} cudart)
      target_link_libraries(${test_name} RPU_GPU RPU_CPU cublas curand ${RPU_DEPENDENCY_LIBS})
      set_target_properties(${test_name} PROPERTIES ${CUDA_TARGET_PROPERTIES})
      set_property(TARGET ${test_name} PROPERTY CUDA_ARCHITECTURES ${RPU_CUDA_ARCHITECTURES})

      if(WIN32)
	target_link_libraries(${test_name} c10_cuda.lib torch_cuda.lib)
      endif(WIN32)

    endif()

    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
    set_target_properties(${test_name} PROPERTIES FOLDER tests)
    add_dependencies(${test_name} GTest)
    add_dependencies(cpp_tests ${test_name})
  endforeach()

  # The random numbers for the noise of the pulses are tested with and without
  # RPU_USE_EXACT_PULSE_NOISE, independent of how the library is compiled.
  if(USE_CUDA)
    set(pulse_noise_kernel src/rpucuda/cuda/pulse_noise_test_kernel.cu)
    target_sources(pulse_noise_test PRIVATE ${pulse_noise_kernel})

    add_executable(pulse_noise_exact_test EXCLUDE_FROM_ALL
      src/rpucuda/cuda/pulse_noise_test.cpp ${pulse_noise_kernel})
    target_compile_definitions(pulse_noise_exact_test PRIVATE RPU_USE_EXACT_PULSE_NOISE)
    target_include_directories(pulse_noise_exact_test SYSTEM PRIVATE ${GTest_INCLUDE_DIRS})
    target_link_directories(pulse_noise_exact_test PRIVATE ${GTest_LIBRARY_DIR})
    target_link_libraries(pulse_noise_exact_test
      $<TARGET_PROPERTY:pulse_noise_test,LINK_LIBRARIES>)
    set_target_properties(pulse_noise_exact_test PROPERTIES ${CUDA_TARGET_PROPERTIES}
      CXX_STANDARD ${RPU_CXX_STANDARD} POSITION_INDEPENDENT_CODE ON FOLDER tests
      CUDA_ARCHITECTURES "${RPU_CUDA_ARCHITECTURES}")
    add_test(NAME pulse_noise_exact_test COMMAND $<TARGET_FILE:pulse_noise_exact_test>)
    add_dependencies(pulse_noise_exact_test GTest)
    add_dependencies(cpp_tests pulse_noise_exact_test)
  endif()
endif()
