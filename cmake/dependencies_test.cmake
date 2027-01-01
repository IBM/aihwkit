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
    DOWNLOAD_EXTRACT_TIMESTAMP true
  )

  ExternalProject_Get_Property(GTest source_dir)
  ExternalProject_Get_Property(GTest binary_dir)
  set(GTest_INCLUDE_DIR ${source_dir}/googletest/include)
  set(GTest_LIBRARY_DIR ${binary_dir}/lib)

  include_directories(SYSTEM ${GTest_INCLUDE_DIR})
  link_directories(SYSTEM ${GTest_LIBRARY_DIR})
 
endif()
