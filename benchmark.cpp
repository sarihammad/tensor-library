#include "tensor.hpp"
#include "gemm.hpp"
#include <benchmark/benchmark.h>
#include <random>

using namespace tensor;

// Benchmark expression template evaluation
static void BM_ExpressionTemplates(benchmark::State& state) {
    Tensor<float, 1024> A, B, C, D;
    
    // Initialize with some values
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (std::size_t i = 0; i < 1024; ++i) {
        A[i] = dis(gen);
        B[i] = dis(gen);
        C[i] = dis(gen);
    }
    
    for (auto _ : state) {
        D = A + B + C;
        benchmark::DoNotOptimize(D.data());
    }
    
    state.SetItemsProcessed(state.iterations() * 1024);
    state.SetBytesProcessed(state.iterations() * 1024 * sizeof(float) * 4);
}
BENCHMARK(BM_ExpressionTemplates);

// Benchmark complex expression
static void BM_ComplexExpression(benchmark::State& state) {
    Tensor<float, 1024> A, B, C, D;
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (std::size_t i = 0; i < 1024; ++i) {
        A[i] = dis(gen);
        B[i] = dis(gen);
        C[i] = dis(gen);
    }
    
    for (auto _ : state) {
        D = (A + B) * 2.0f - C / 3.0f + A * B;
        benchmark::DoNotOptimize(D.data());
    }
    
    state.SetItemsProcessed(state.iterations() * 1024);
}
BENCHMARK(BM_ComplexExpression);

// Benchmark matrix multiplication - small
static void BM_MatMul_Small(benchmark::State& state) {
    Tensor<float, 32, 32> A, B;
    
    for (std::size_t i = 0; i < 32 * 32; ++i) {
        A[i] = static_cast<float>(i) / 1024.0f;
        B[i] = static_cast<float>(i * 7) / 1024.0f;
    }
    
    for (auto _ : state) {
        auto C = matmul(A, B);
        benchmark::DoNotOptimize(C.data());
    }
    
    // FLOPs: 2 * M * N * K
    state.SetItemsProcessed(state.iterations() * 2 * 32 * 32 * 32);
}
BENCHMARK(BM_MatMul_Small);

// Benchmark matrix multiplication - medium
static void BM_MatMul_Medium(benchmark::State& state) {
    Tensor<float, 128, 128> A, B;
    
    for (std::size_t i = 0; i < 128 * 128; ++i) {
        A[i] = static_cast<float>(i) / 16384.0f;
        B[i] = static_cast<float>(i * 7) / 16384.0f;
    }
    
    for (auto _ : state) {
        auto C = matmul(A, B);
        benchmark::DoNotOptimize(C.data());
    }
    
    state.SetItemsProcessed(state.iterations() * 2 * 128 * 128 * 128);
}
BENCHMARK(BM_MatMul_Medium);

// Benchmark matrix multiplication - large
static void BM_MatMul_Large(benchmark::State& state) {
    Tensor<float, 256, 256> A, B;
    
    for (std::size_t i = 0; i < 256 * 256; ++i) {
        A[i] = static_cast<float>(i) / 65536.0f;
        B[i] = static_cast<float>(i * 7) / 65536.0f;
    }
    
    for (auto _ : state) {
        auto C = matmul(A, B);
        benchmark::DoNotOptimize(C.data());
    }
    
    state.SetItemsProcessed(state.iterations() * 2 * 256 * 256 * 256);
}
BENCHMARK(BM_MatMul_Large);

// Benchmark double precision GEMM
static void BM_MatMul_Double(benchmark::State& state) {
    Tensor<double, 128, 128> A, B;
    
    for (std::size_t i = 0; i < 128 * 128; ++i) {
        A[i] = static_cast<double>(i) / 16384.0;
        B[i] = static_cast<double>(i * 7) / 16384.0;
    }
    
    for (auto _ : state) {
        auto C = matmul(A, B);
        benchmark::DoNotOptimize(C.data());
    }
    
    state.SetItemsProcessed(state.iterations() * 2 * 128 * 128 * 128);
}
BENCHMARK(BM_MatMul_Double);

// Benchmark transpose operation
static void BM_Transpose(benchmark::State& state) {
    const std::size_t N = state.range(0);
    
    if (N == 64) {
        Tensor<float, 64, 64> A;
        for (std::size_t i = 0; i < 64 * 64; ++i) A[i] = i;
        
        for (auto _ : state) {
            auto B = transpose(A);
            benchmark::DoNotOptimize(B.data());
        }
    } else if (N == 128) {
        Tensor<float, 128, 128> A;
        for (std::size_t i = 0; i < 128 * 128; ++i) A[i] = i;
        
        for (auto _ : state) {
            auto B = transpose(A);
            benchmark::DoNotOptimize(B.data());
        }
    }
    
    state.SetItemsProcessed(state.iterations() * N * N);
}
BENCHMARK(BM_Transpose)->Arg(64)->Arg(128);

// Benchmark memory allocation
static void BM_Allocation(benchmark::State& state) {
    for (auto _ : state) {
        Tensor<float, 1024> A;
        benchmark::DoNotOptimize(A.data());
    }
}
BENCHMARK(BM_Allocation);

// Benchmark aligned vs unaligned access
static void BM_AlignedAccess(benchmark::State& state) {
    Tensor<float, 1024> A;
    for (std::size_t i = 0; i < 1024; ++i) {
        A[i] = static_cast<float>(i);
    }
    
    float sum = 0;
    for (auto _ : state) {
        for (std::size_t i = 0; i < 1024; ++i) {
            sum += A[i];
        }
        benchmark::DoNotOptimize(sum);
    }
}
BENCHMARK(BM_AlignedAccess);

BENCHMARK_MAIN();
