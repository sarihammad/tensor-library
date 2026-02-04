CXX = g++
CXXFLAGS = -std=c++20 -O3 -march=native -mtune=native -Wall -Wextra -Wpedantic
LDFLAGS = 

# Detect SIMD capabilities
AVX512_TEST := $(shell echo '\#include <immintrin.h>\nint main(){__m512 a = _mm512_setzero_ps();return 0;}' | $(CXX) -x c++ -mavx512f - -o /dev/null 2>/dev/null && echo yes)
AVX2_TEST := $(shell echo '\#include <immintrin.h>\nint main(){__m256 a = _mm256_setzero_ps();return 0;}' | $(CXX) -x c++ -mavx2 - -o /dev/null 2>/dev/null && echo yes)

ifeq ($(AVX512_TEST),yes)
    CXXFLAGS += -mavx512f -mavx512dq
    $(info Building with AVX-512 support)
else ifeq ($(AVX2_TEST),yes)
    CXXFLAGS += -mavx2 -mfma
    $(info Building with AVX2 support)
else
    $(info Building with scalar fallback)
endif

.PHONY: all clean run

all: tensor_demo

tensor_demo: main.cpp tensor.hpp gemm.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o tensor_demo $(LDFLAGS)

run: tensor_demo
	./tensor_demo

clean:
	rm -f tensor_demo benchmark_tensor *.o

benchmark_tensor: benchmark.cpp tensor.hpp gemm.hpp
	$(CXX) $(CXXFLAGS) benchmark.cpp -o benchmark_tensor $(LDFLAGS) -lbenchmark -lpthread

benchmark: benchmark_tensor
	./benchmark_tensor
