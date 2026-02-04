cmake_minimum_required(VERSION 3.15)
project(TensorLibrary CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -mtune=native")

# Enable warnings
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")

# SIMD detection and flags
include(CheckCXXSourceCompiles)

# Check for AVX-512
check_cxx_source_compiles("
    #include <immintrin.h>
    int main() {
        __m512 a = _mm512_setzero_ps();
        return 0;
    }
" HAS_AVX512)

if(HAS_AVX512)
    message(STATUS "AVX-512 support detected")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mavx512dq")
else()
    # Check for AVX2
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256 a = _mm256_setzero_ps();
            return 0;
        }
    " HAS_AVX2)
    
    if(HAS_AVX2)
        message(STATUS "AVX2 support detected")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
    else()
        message(STATUS "No advanced SIMD support detected, using scalar fallback")
    endif()
endif()

# Main executable
add_executable(tensor_demo main.cpp)

# Header-only library interface
add_library(tensor INTERFACE)
target_include_directories(tensor INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# Link the demo with the library
target_link_libraries(tensor_demo PRIVATE tensor)

# Optional: Google Benchmark integration (if available)
find_package(benchmark QUIET)
if(benchmark_FOUND)
    add_executable(tensor_benchmark benchmark.cpp)
    target_link_libraries(tensor_benchmark PRIVATE tensor benchmark::benchmark)
    message(STATUS "Google Benchmark found - building benchmarks")
else()
    message(STATUS "Google Benchmark not found - skipping benchmark target")
endif()

# Installation
install(FILES tensor.hpp gemm.hpp
        DESTINATION include/tensor)

# Tests (optional)
enable_testing()
add_test(NAME tensor_demo COMMAND tensor_demo)
