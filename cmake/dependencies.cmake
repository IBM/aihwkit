# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)

# For informative purposes.
if(SKBUILD)
  message(STATUS "Invoking cmake through scikit-build")
endif()

# RPATH handling
# see https://cmake.org/Wiki/CMake_RPATH_handling
if(APPLE)
  set(CMAKE_MACOSX_RPATH ON)
  set(_rpath_portable_origin "@loader_path")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
else()
  set(_rpath_portable_origin $ORIGIN)
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)
endif(APPLE)
# Use separate rpaths during build and install phases
set(CMAKE_SKIP_BUILD_RPATH  FALSE)
# Don't use the install-rpath during the build phase
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH "${_rpath_portable_origin}")


# Threads
if(USE_THREADS)
  find_package(Threads REQUIRED)
  list(APPEND RPU_DEPENDENCY_LIBS ${CMAKE_THREAD_LIBS_INIT})
endif()


# OpenMP
find_package(OpenMP QUIET)
if(OPENMP_FOUND)
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
  include_directories(SYSTEM ${OpenMP_CXX_INCLUDE_DIR})
else()
  message(STATUS "OpenMP could not be found. Disabling OpenMP support.")
endif()

# BLAS
message(STATUS "The BLAS backend of choice:" ${RPU_BLAS})

if(RPU_BLAS STREQUAL "OpenBLAS")
  find_package(OpenBLAS REQUIRED)
  include_directories(SYSTEM ${OpenBLAS_INCLUDE_DIR})
  # Remember the BLAS include dir so it can also be handed to nvcc explicitly
  # (see CMakeLists.txt): global include_directories(SYSTEM ...) is not reliably
  # forwarded to the CUDA host compilation under all toolchains.
  set(RPU_BLAS_INCLUDE_DIRS ${OpenBLAS_INCLUDE_DIR})
  list(APPEND RPU_DEPENDENCY_LIBS ${OpenBLAS_LIB})
  add_compile_definitions(RPU_USE_OPENBLAS)
elseif(RPU_BLAS STREQUAL "MKL")
  find_package(MKL REQUIRED)
  include_directories(SYSTEM ${MKL_INCLUDE_DIR})
  set(RPU_BLAS_INCLUDE_DIRS ${MKL_INCLUDE_DIR})
  list(APPEND RPU_DEPENDENCY_LIBS ${MKL_LIBRARIES} )
  if(USE_OMP)
    list(APPEND RPU_DEPENDENCY_LIBS ${MKL_OPENMP_LIBRARY} )
  endif()
  if(NOT MSVC) # not sure why this is not found for linux. Maybe also windows?
    find_package(AVX) # checks AVX and AVX2
    set(MKL_LIB_PATH "${MKL_LIBRARIES}")
    list(FILTER MKL_LIB_PATH INCLUDE REGEX ".*mkl_core.*")
    list(GET MKL_LIB_PATH 0 MKL_LIB_PATH)
    get_filename_component(MKL_LIB_PATH ${MKL_LIB_PATH} DIRECTORY)
    if(CXX_AVX2_FOUND)
      message(STATUS "AVX compiler support found")
      file(GLOB tmp "${MKL_LIB_PATH}/*mkl_avx2*")
      list(APPEND RPU_DEPENDENCY_LIBS "${tmp}")
    endif()
  endif()
  add_compile_definitions(RPU_USE_MKL)
  message(STATUS "MKL include for RPU is ${RPU_DEPENDENCY_LIBS}")
elseif(RPU_BLAS STREQUAL "Accelerate")
  if(NOT APPLE)
    message(FATAL_ERROR "RPU_BLAS=Accelerate is only available on macOS")
  endif()
  find_library(ACCELERATE_FRAMEWORK Accelerate)
  if(NOT ACCELERATE_FRAMEWORK)
    message(FATAL_ERROR "Could not find the Accelerate framework")
  endif()
  message(STATUS "Found Accelerate: ${ACCELERATE_FRAMEWORK}")
  list(APPEND RPU_DEPENDENCY_LIBS ${ACCELERATE_FRAMEWORK})
  # ACCELERATE_NEW_LAPACK selects the current CBLAS interface (macOS 13.3+), as
  # the older one is deprecated.
  add_compile_definitions(RPU_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
else()
  message(FATAL_ERROR "Invalid BLAS backend: ${RPU_BLAS}")
endif()

# Python and pybind11
# If only PYTHON_EXECUTABLE is given, FindPython would ignore it and might pick
# another installed version. Ask it for its real path, as it might be a wrapper
# script (e.g. of pyenv).
if(PYTHON_EXECUTABLE AND NOT Python3_EXECUTABLE)
  execute_process(COMMAND "${PYTHON_EXECUTABLE}" -c "import sys; print(sys.executable)"
      RESULT_VARIABLE RPU_PYTHON_RESULT
      OUTPUT_VARIABLE RPU_PYTHON_PATH
      OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND "${PYTHON_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('include'))"
      OUTPUT_VARIABLE RPU_PYTHON_INCLUDE_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT RPU_PYTHON_RESULT EQUAL 0)
    message(FATAL_ERROR "Could not run the given PYTHON_EXECUTABLE: ${PYTHON_EXECUTABLE}")
  endif()
  set(Python3_EXECUTABLE "${RPU_PYTHON_PATH}")
  # Otherwise, the headers of another version might be left from an earlier run.
  if(NOT Python3_INCLUDE_DIR AND EXISTS "${RPU_PYTHON_INCLUDE_DIR}/Python.h")
    set(Python3_INCLUDE_DIR "${RPU_PYTHON_INCLUDE_DIR}")
  endif()
  if(NOT Python_EXECUTABLE)
    set(Python_EXECUTABLE "${RPU_PYTHON_PATH}")
  endif()
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
include_directories(${Python3_INCLUDE_DIRS})  # order matters (before pybind)

set(ignoreMe "${Python3_EXECUTABLE}${Python3_FIND_REGISTRY}${Python3_INCLUDE_DIR}${Python3_NumPy_INCLUDE_DIRS}${Python3_ROOT_DIR}${Python_INCLUDE_DIR}${Python_NumPy_INCLUDE_DIRS}")
set(RPU_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")

if(NOT RPU_PYTHON_EXECUTABLE AND DEFINED PYTHON_EXECUTABLE AND NOT "${PYTHON_EXECUTABLE}" STREQUAL "")
  # Keep compatibility with legacy FindPython variables if provided by callers.
  set(RPU_PYTHON_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()

if(NOT RPU_PYTHON_EXECUTABLE)
  message(FATAL_ERROR "Could not determine a Python executable for CMake helper commands.")
endif()

# Find pybind11Config.cmake
execute_process(COMMAND "${RPU_PYTHON_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    RESULT_VARIABLE PYBIND11_CMAKE_DIR_RESULT
    OUTPUT_VARIABLE CUSTOM_PYTHON_PYBIND11_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE PYBIND11_CMAKE_DIR_ERROR)
if(NOT PYBIND11_CMAKE_DIR_RESULT EQUAL 0 OR CUSTOM_PYTHON_PYBIND11_PATH STREQUAL "")
  message(FATAL_ERROR "Failed to query pybind11 CMake dir with ${RPU_PYTHON_EXECUTABLE}: ${PYBIND11_CMAKE_DIR_ERROR}")
endif()
set(pybind11_DIR ${CUSTOM_PYTHON_PYBIND11_PATH})

find_package(pybind11 CONFIG REQUIRED)
include_directories(${pybind11_INCLUDE_DIR})

# Pytorch
find_package(Torch REQUIRED)
include_directories(${TORCH_INCLUDE_DIRS})
link_directories(${TORCH_LIB_DIR})

# C++ standard. torch's headers carry a hard requirement on the language
# standard (ATen/ATen.h: `#if __cplusplus < 202002L` / `< 201703L` followed by
# an #error): releases up to 2.13 build with C++17, 2.14 and later need C++20.
# Read the number out of that guard so the standard follows whichever torch is
# installed, unless RPU_CXX_STANDARD was given explicitly.
if(NOT RPU_CXX_STANDARD)
  set(RPU_CXX_STANDARD 17)
  set(_rpu_aten_h "")
  foreach(_dir ${TORCH_INCLUDE_DIRS})
    if(EXISTS "${_dir}/ATen/ATen.h")
      set(_rpu_aten_h "${_dir}/ATen/ATen.h")
      break()
    endif()
  endforeach()
  if(_rpu_aten_h)
    file(STRINGS "${_rpu_aten_h}" _rpu_aten_guard
      REGEX "__cplusplus[ \t]*<[ \t]*20[0-9][0-9][0-9][0-9]L" LIMIT_COUNT 1)
    if(_rpu_aten_guard MATCHES "__cplusplus[ \t]*<[ \t]*20([0-9][0-9])[0-9][0-9]L")
      set(RPU_CXX_STANDARD ${CMAKE_MATCH_1})
    endif()
  endif()
  message(STATUS "Using C++${RPU_CXX_STANDARD} (required by ${_rpu_aten_h})")
else()
  message(STATUS "Using C++${RPU_CXX_STANDARD} (from RPU_CXX_STANDARD)")
endif()

if(RPU_CXX_STANDARD GREATER 17 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
  message(WARNING "C++${RPU_CXX_STANDARD} is required by the installed torch, but GCC "
    "${CMAKE_CXX_COMPILER_VERSION} has no usable C++20 support (concepts, <compare>). "
    "Use GCC 10 or newer, or install torch <= 2.13.")
endif()

if (CMAKE_COMPILER_IS_GNUCXX)
  # Prefer ABI from Torch CMake config (works even when Python build isolation
  # makes `import torch` unavailable in helper subprocesses).
  set(OUTPUT_GNU_ABI "")
  if(DEFINED TORCH_CXX_FLAGS AND NOT "${TORCH_CXX_FLAGS}" STREQUAL "")
    string(REGEX MATCH "-D_GLIBCXX_USE_CXX11_ABI=[01]" TORCH_ABI_DEFINE "${TORCH_CXX_FLAGS}")
    if(NOT TORCH_ABI_DEFINE STREQUAL "")
      string(REGEX REPLACE ".*=([01]).*" "\\1" OUTPUT_GNU_ABI "${TORCH_ABI_DEFINE}")
    endif()
  endif()

  if(NOT OUTPUT_GNU_ABI MATCHES "^[01]$")
    # Fallback: query torch Python runtime if ABI is not present in TORCH_CXX_FLAGS.
    execute_process(COMMAND "${RPU_PYTHON_EXECUTABLE}" -c "import torch; print('1' if torch._C._GLIBCXX_USE_CXX11_ABI else '0')"
      RESULT_VARIABLE TORCH_GNU_ABI_RESULT
      OUTPUT_VARIABLE OUTPUT_GNU_ABI
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_VARIABLE TORCH_GNU_ABI_ERROR)
    if(NOT TORCH_GNU_ABI_RESULT EQUAL 0)
      message(FATAL_ERROR "Failed to determine torch CXX11 ABI. TORCH_CXX_FLAGS='${TORCH_CXX_FLAGS}'. Python probe error with ${RPU_PYTHON_EXECUTABLE}: ${TORCH_GNU_ABI_ERROR}")
    endif()
  endif()

  if(NOT OUTPUT_GNU_ABI MATCHES "^[01]$")
    message(FATAL_ERROR "Invalid torch CXX11 ABI value: '${OUTPUT_GNU_ABI}'. Expected 0 or 1.")
  endif()
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${OUTPUT_GNU_ABI})
  message(STATUS "Set _GLIBCXX_USE_CXX11_ABI=${OUTPUT_GNU_ABI} (TORCH_CXX_FLAGS='${TORCH_CXX_FLAGS}')")
endif()

# Set compile definitions
if(RPU_USE_FASTRAND)
  add_compile_definitions(RPU_USE_FASTRAND)
endif()

if(RPU_USE_FASTMOD)
  add_compile_definitions(RPU_USE_FASTMOD)
endif()

if(RPU_DEBUG)
  add_compile_definitions(RPU_DEBUG)
endif()
