# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)

if(BUILD_TEST)
  include(ExternalProject)
  # Use the same compiler and the same C++ ABI as PyTorch.
  ExternalProject_Add(GTest
    URL               https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
    URL_HASH          SHA256=40d4ec942217dcc84a9ebe2a68584ada7d4a33a8ee958755763278ea1c5e18ff
    CMAKE_ARGS        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                      "-DCMAKE_CXX_FLAGS=${TORCH_CXX_FLAGS}"
                      "-DCMAKE_BUILD_TYPE=Release"
                      "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>"
    INSTALL_COMMAND   ""
    EXCLUDE_FROM_ALL  true
    DOWNLOAD_EXTRACT_TIMESTAMP true
  )

  ExternalProject_Get_Property(GTest source_dir)
  ExternalProject_Get_Property(GTest binary_dir)
  # Only used for the tests, so that the library is compiled in the same way with
  # and without BUILD_TEST, and does not need to be recompiled for the tests.
  set(GTest_INCLUDE_DIRS ${source_dir}/googletest/include ${source_dir}/googlemock/include)
  set(GTest_LIBRARY_DIR ${binary_dir}/lib)
endif()
