cmake_minimum_required(VERSION 3.20)
project(int4kern VERSION 0.1.0 LANGUAGES CXX)

option(INT4_WITH_OPENMP "Parallelize CPU kernels with OpenMP if available" ON)
option(INT4_WITH_CUDA "Build the CUDA W4A16 GEMV kernel (requires nvcc)" OFF)
option(INT4_WERROR "Treat compiler warnings as errors" OFF)
option(INT4_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(INT4_COPY_TO_PACKAGE "Copy the shared library into src/int4kern after build" ON)
option(INT4_BUILD_TESTS "Build C++ tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(int4kern SHARED csrc/cpu/kernels.cpp)
target_include_directories(int4kern PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(int4kern PRIVATE -Wall -Wextra -Wpedantic)
if(INT4_WERROR)
  target_compile_options(int4kern PRIVATE -Werror)
endif()

if(INT4_WITH_OPENMP)
  find_package(OpenMP)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(int4kern PRIVATE OpenMP::OpenMP_CXX)
else()
  target_compile_options(int4kern PRIVATE -Wno-unknown-pragmas)
endif()

if(INT4_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                      -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(int4kern PRIVATE -fsanitize=address,undefined
                         -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(int4kern PRIVATE -fsanitize=address,undefined)
endif()

if(INT4_COPY_TO_PACKAGE AND NOT INT4_SANITIZE)
  add_custom_command(TARGET int4kern POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:int4kern>
            ${CMAKE_CURRENT_SOURCE_DIR}/src/int4kern/
    COMMENT "Copying libint4kern into the Python package")
endif()

if(INT4_WITH_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
  endif()
  add_library(int4kern_cuda SHARED csrc/cuda/w4a16_gemv.cu)
  target_include_directories(int4kern_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

if(INT4_BUILD_TESTS)
  enable_testing()
  add_executable(test_kernels tests/cpp/test_kernels.cpp)
  target_link_libraries(test_kernels PRIVATE int4kern)
  target_compile_options(test_kernels PRIVATE -Wall -Wextra -Wpedantic)
  if(INT4_WERROR)
    target_compile_options(test_kernels PRIVATE -Werror)
  endif()
  add_test(NAME test_kernels COMMAND test_kernels)
endif()
