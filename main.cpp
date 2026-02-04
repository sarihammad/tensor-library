#include "tensor.hpp"
#include "gemm.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cmath>

using namespace tensor;

// Helper function to print tensors
template<typename T, std::size_t... Dims>
void print_tensor(const Tensor<T, Dims...>& t, const std::string& name) {
    std::cout << name << " (shape: ";
    auto shape = t.shape();
    for (std::size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << "x";
    }
    std::cout << "):\n";
    
    constexpr std::size_t rank = sizeof...(Dims);
    
    if constexpr (rank == 1) {
        std::cout << "[";
        for (std::size_t i = 0; i < t.size(); ++i) {
            std::cout << std::setw(8) << std::setprecision(4) << t[i];
            if (i < t.size() - 1) std::cout << ", ";
        }
        std::cout << "]\n";
    } else if constexpr (rank == 2) {
        auto [rows, cols] = t.shape();
        for (std::size_t i = 0; i < rows; ++i) {
            std::cout << "[";
            for (std::size_t j = 0; j < cols; ++j) {
                std::cout << std::setw(8) << std::setprecision(4) << t(i, j);
                if (j < cols - 1) std::cout << ", ";
            }
            std::cout << "]\n";
        }
    }
    std::cout << "\n";
}

// Benchmark helper
template<typename Func>
double benchmark(Func&& func, int iterations = 100) {
    // Warm-up
    func();
    
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        func();
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    std::chrono::duration<double, std::milli> duration = end - start;
    return duration.count() / iterations;
}

void test_expression_templates() {
    std::cout << "=== Testing Expression Templates (No Intermediate Copies) ===\n\n";
    
    // Create tensors
    Tensor<float, 4> A{1.0f, 2.0f, 3.0f, 4.0f};
    Tensor<float, 4> B{5.0f, 6.0f, 7.0f, 8.0f};
    Tensor<float, 4> C{1.0f, 1.0f, 1.0f, 1.0f};
    Tensor<float, 4> D;
    
    print_tensor(A, "A");
    print_tensor(B, "B");
    print_tensor(C, "C");
    
    // Expression template evaluation: D = A + B + C
    // This creates a single expression tree and evaluates in one pass
    // No intermediate temporaries are created!
    D = A + B + C;
    print_tensor(D, "D = A + B + C");
    
    // More complex expression
    D = (A + B) * 2.0f - C / 2.0f;
    print_tensor(D, "D = (A + B) * 2 - C / 2");
    
    // Chained operations
    D = A * B + C * 3.0f - (A + B) / 2.0f;
    print_tensor(D, "D = A*B + C*3 - (A+B)/2");
}

void test_aligned_memory() {
    std::cout << "=== Testing 64-byte Aligned Memory ===\n\n";
    
    Tensor<float, 16> tensor;
    
    // Check alignment
    std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(tensor.data());
    std::cout << "Tensor data address: 0x" << std::hex << addr << std::dec << "\n";
    std::cout << "Is 64-byte aligned: " << (addr % 64 == 0 ? "YES" : "NO") << "\n\n";
}

void test_views_and_slicing() {
    std::cout << "=== Testing Views (Zero-Copy) ===\n\n";
    
    Tensor<float, 3, 4> matrix;
    
    // Fill matrix with sequential values
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            matrix(i, j) = i * 4 + j;
        }
    }
    
    print_tensor(matrix, "Original Matrix");
    
    // Create a view (no data copy)
    auto view = matrix.view();
    std::cout << "Created view (no data copy)\n";
    std::cout << "View points to same memory: " 
              << (view.data() == matrix.data() ? "YES" : "NO") << "\n\n";
    
    // Modify through view
    view[0] = 999.0f;
    print_tensor(matrix, "Matrix after modifying view[0]");
}

void test_matrix_multiplication() {
    std::cout << "=== Testing Optimized Matrix Multiplication (GEMM) ===\n\n";
    
    // Small example
    Tensor<float, 3, 4> A;
    Tensor<float, 4, 2> B;
    
    // Initialize A
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            A(i, j) = i + j;
        }
    }
    
    // Initialize B
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            B(i, j) = i * 2 + j;
        }
    }
    
    print_tensor(A, "Matrix A (3x4)");
    print_tensor(B, "Matrix B (4x2)");
    
    // Matrix multiplication
    auto C = matmul(A, B);
    print_tensor(C, "C = A * B (3x2)");
    
    // Verify result manually for first element
    float expected = 0.0f;
    for (std::size_t k = 0; k < 4; ++k) {
        expected += A(0, k) * B(k, 0);
    }
    std::cout << "Manual calculation of C(0,0): " << expected << "\n";
    std::cout << "Computed C(0,0): " << C(0, 0) << "\n";
    std::cout << "Match: " << (std::abs(C(0, 0) - expected) < 1e-5 ? "YES" : "NO") << "\n\n";
}

void benchmark_gemm() {
    std::cout << "=== Benchmarking Matrix Multiplication ===\n\n";
    
    // Medium-sized matrices
    Tensor<float, 128, 128> A, B;
    
    // Initialize with random-ish values
    for (std::size_t i = 0; i < 128 * 128; ++i) {
        A[i] = static_cast<float>(i % 100) / 100.0f;
        B[i] = static_cast<float>((i * 7) % 100) / 100.0f;
    }
    
    std::cout << "Matrix size: 128x128\n";
    std::cout << "Multiplying A (128x128) * B (128x128)\n";
    std::cout << "Operations per multiply: " << (128 * 128 * 128 * 2) << " FLOPs\n";
    
    double avg_time = benchmark([&]() {
        auto C = matmul(A, B);
        // Prevent optimization from eliminating the computation
        volatile float sink = C[0];
        (void)sink;
    }, 10);
    
    double gflops = (128.0 * 128.0 * 128.0 * 2.0) / (avg_time * 1e-3) / 1e9;
    
    std::cout << "Average time: " << avg_time << " ms\n";
    std::cout << "Performance: " << gflops << " GFLOPS\n\n";
}

void test_simd_detection() {
    std::cout << "=== SIMD Instruction Set Support ===\n\n";
    
    #ifdef __AVX512F__
        std::cout << "AVX-512: ENABLED\n";
    #else
        std::cout << "AVX-512: NOT AVAILABLE\n";
    #endif
    
    #ifdef __AVX2__
        std::cout << "AVX2: ENABLED\n";
    #else
        std::cout << "AVX2: NOT AVAILABLE\n";
    #endif
    
    #ifdef __AVX__
        std::cout << "AVX: ENABLED\n";
    #else
        std::cout << "AVX: NOT AVAILABLE\n";
    #endif
    
    #ifdef __SSE4_2__
        std::cout << "SSE4.2: ENABLED\n";
    #else
        std::cout << "SSE4.2: NOT AVAILABLE\n";
    #endif
    
    std::cout << "\n";
}

void test_transpose() {
    std::cout << "=== Testing Matrix Transpose ===\n\n";
    
    Tensor<float, 2, 3> A;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            A(i, j) = i * 3 + j + 1;
        }
    }
    
    print_tensor(A, "Original Matrix A (2x3)");
    
    auto A_T = transpose(A);
    print_tensor(A_T, "Transposed Matrix A^T (3x2)");
}

int main() {
    std::cout << "╔═══════════════════════════════════════════════════════════╗\n";
    std::cout << "║     High-Performance Tensor Library Demo                 ║\n";
    std::cout << "║     C++20 with Expression Templates & SIMD Optimization  ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════════╝\n\n";
    
    try {
        test_simd_detection();
        test_aligned_memory();
        test_expression_templates();
        test_views_and_slicing();
        test_transpose();
        test_matrix_multiplication();
        benchmark_gemm();
        
        std::cout << "All tests completed successfully!\n";
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
