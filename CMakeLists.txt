cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(light_moe LANGUAGES CXX CUDA)

# C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find packages
find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

# CUTLASS (header-only)
set(CUTLASS_DIR "${CMAKE_SOURCE_DIR}/third_party/cutlass")
if(NOT EXISTS "${CUTLASS_DIR}/include/cutlass/cutlass.h")
    message(STATUS "CUTLASS not found, will download")
    include(FetchContent)
    FetchContent_Declare(
        cutlass
        GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
        GIT_TAG v3.5.1
        SOURCE_DIR ${CUTLASS_DIR}
    )
    FetchContent_MakeAvailable(cutlass)
endif()

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/csrc/include
    ${CUTLASS_DIR}/include
    ${CUTLASS_DIR}/tools/util/include
)

# CUDA architecture (Turing for RTX 2080 Ti)
set(CMAKE_CUDA_ARCHITECTURES 75)

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# Add subdirectory
add_subdirectory(csrc)
