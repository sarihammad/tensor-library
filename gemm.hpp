#pragma once

#include "tensor.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstring>

namespace tensor {

// ============================================================================
// SIMD-Optimized Matrix Multiplication (GEMM)
// ============================================================================

// Check if AVX-512 is available at compile time
#ifdef __AVX512F__
    #define HAS_AVX512 1
#else
    #define HAS_AVX512 0
#endif

// Check if AVX2 is available
#ifdef __AVX2__
    #define HAS_AVX2 1
#else
    #define HAS_AVX2 0
#endif

namespace detail {

// Cache blocking parameters
constexpr std::size_t BLOCK_SIZE_M = 64;
constexpr std::size_t BLOCK_SIZE_N = 64;
constexpr std::size_t BLOCK_SIZE_K = 64;

// Naive implementation (fallback)
template<typename T>
void gemm_naive(const T* A, const T* B, T* C,
                std::size_t M, std::size_t N, std::size_t K) {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            T sum = 0;
            for (std::size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// AVX-512 optimized float multiplication
#if HAS_AVX512
inline void gemm_kernel_avx512_float(const float* A, const float* B, float* C,
                                      std::size_t M, std::size_t N, std::size_t K) {
    constexpr std::size_t SIMD_WIDTH = 16; // 512 bits / 32 bits per float
    
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; j += SIMD_WIDTH) {
            __m512 sum = _mm512_setzero_ps();
            
            for (std::size_t k = 0; k < K; ++k) {
                __m512 a_val = _mm512_set1_ps(A[i * K + k]);
                __m512 b_val = _mm512_loadu_ps(&B[k * N + j]);
                sum = _mm512_fmadd_ps(a_val, b_val, sum);
            }
            
            _mm512_storeu_ps(&C[i * N + j], sum);
        }
    }
}

// AVX-512 optimized double multiplication
inline void gemm_kernel_avx512_double(const double* A, const double* B, double* C,
                                       std::size_t M, std::size_t N, std::size_t K) {
    constexpr std::size_t SIMD_WIDTH = 8; // 512 bits / 64 bits per double
    
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; j += SIMD_WIDTH) {
            __m512d sum = _mm512_setzero_pd();
            
            for (std::size_t k = 0; k < K; ++k) {
                __m512d a_val = _mm512_set1_pd(A[i * K + k]);
                __m512d b_val = _mm512_loadu_pd(&B[k * N + j]);
                sum = _mm512_fmadd_pd(a_val, b_val, sum);
            }
            
            _mm512_storeu_pd(&C[i * N + j], sum);
        }
    }
}
#endif

// AVX2 optimized float multiplication (fallback if no AVX-512)
#if HAS_AVX2
inline void gemm_kernel_avx2_float(const float* A, const float* B, float* C,
                                    std::size_t M, std::size_t N, std::size_t K) {
    constexpr std::size_t SIMD_WIDTH = 8; // 256 bits / 32 bits per float
    
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; j += SIMD_WIDTH) {
            __m256 sum = _mm256_setzero_ps();
            
            for (std::size_t k = 0; k < K; ++k) {
                __m256 a_val = _mm256_set1_ps(A[i * K + k]);
                __m256 b_val = _mm256_loadu_ps(&B[k * N + j]);
                sum = _mm256_fmadd_ps(a_val, b_val, sum);
            }
            
            _mm256_storeu_ps(&C[i * N + j], sum);
        }
    }
}

inline void gemm_kernel_avx2_double(const double* A, const double* B, double* C,
                                     std::size_t M, std::size_t N, std::size_t K) {
    constexpr std::size_t SIMD_WIDTH = 4; // 256 bits / 64 bits per double
    
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; j += SIMD_WIDTH) {
            __m256d sum = _mm256_setzero_pd();
            
            for (std::size_t k = 0; k < K; ++k) {
                __m256d a_val = _mm256_set1_pd(A[i * K + k]);
                __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                sum = _mm256_fmadd_pd(a_val, b_val, sum);
            }
            
            _mm256_storeu_pd(&C[i * N + j], sum);
        }
    }
}
#endif

// Cache-blocked GEMM with SIMD
template<typename T>
void gemm_blocked(const T* A, const T* B, T* C,
                  std::size_t M, std::size_t N, std::size_t K) {
    // Zero initialize output
    std::memset(C, 0, M * N * sizeof(T));
    
    // Block the computation for better cache utilization
    for (std::size_t i0 = 0; i0 < M; i0 += BLOCK_SIZE_M) {
        for (std::size_t j0 = 0; j0 < N; j0 += BLOCK_SIZE_N) {
            for (std::size_t k0 = 0; k0 < K; k0 += BLOCK_SIZE_K) {
                
                std::size_t i_end = std::min(i0 + BLOCK_SIZE_M, M);
                std::size_t j_end = std::min(j0 + BLOCK_SIZE_N, N);
                std::size_t k_end = std::min(k0 + BLOCK_SIZE_K, K);
                
                // Process block
                for (std::size_t i = i0; i < i_end; ++i) {
                    for (std::size_t k = k0; k < k_end; ++k) {
                        T a_val = A[i * K + k];
                        
                        // Prefetch next cache line
                        if (k + 1 < k_end) {
                            __builtin_prefetch(&A[i * K + k + 1], 0, 3);
                        }
                        
                        for (std::size_t j = j0; j < j_end; ++j) {
                            C[i * N + j] += a_val * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

// Dispatcher based on type and available SIMD
template<typename T>
void gemm_optimized(const T* A, const T* B, T* C,
                    std::size_t M, std::size_t N, std::size_t K) {
    
    #if HAS_AVX512
        if constexpr (std::is_same_v<T, float>) {
            // Handle edge cases where N is not divisible by 16
            std::size_t N_aligned = (N / 16) * 16;
            
            if (N_aligned > 0) {
                gemm_kernel_avx512_float(A, B, C, M, N_aligned, K);
            }
            
            // Handle remaining columns
            if (N_aligned < N) {
                for (std::size_t i = 0; i < M; ++i) {
                    for (std::size_t j = N_aligned; j < N; ++j) {
                        T sum = 0;
                        for (std::size_t k = 0; k < K; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, double>) {
            std::size_t N_aligned = (N / 8) * 8;
            
            if (N_aligned > 0) {
                gemm_kernel_avx512_double(A, B, C, M, N_aligned, K);
            }
            
            if (N_aligned < N) {
                for (std::size_t i = 0; i < M; ++i) {
                    for (std::size_t j = N_aligned; j < N; ++j) {
                        T sum = 0;
                        for (std::size_t k = 0; k < K; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        } else {
            gemm_blocked(A, B, C, M, N, K);
        }
    #elif HAS_AVX2
        if constexpr (std::is_same_v<T, float>) {
            std::size_t N_aligned = (N / 8) * 8;
            
            if (N_aligned > 0) {
                gemm_kernel_avx2_float(A, B, C, M, N_aligned, K);
            }
            
            if (N_aligned < N) {
                for (std::size_t i = 0; i < M; ++i) {
                    for (std::size_t j = N_aligned; j < N; ++j) {
                        T sum = 0;
                        for (std::size_t k = 0; k < K; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, double>) {
            std::size_t N_aligned = (N / 4) * 4;
            
            if (N_aligned > 0) {
                gemm_kernel_avx2_double(A, B, C, M, N_aligned, K);
            }
            
            if (N_aligned < N) {
                for (std::size_t i = 0; i < M; ++i) {
                    for (std::size_t j = N_aligned; j < N; ++j) {
                        T sum = 0;
                        for (std::size_t k = 0; k < K; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        } else {
            gemm_blocked(A, B, C, M, N, K);
        }
    #else
        gemm_blocked(A, B, C, M, N, K);
    #endif
}

} // namespace detail

// ============================================================================
// Public Matrix Multiplication API
// ============================================================================

// Matrix multiplication for 2D tensors: C = A * B
// A: M x K, B: K x N, C: M x N
template<typename T, std::size_t M, std::size_t K, std::size_t N>
Tensor<T, M, N> matmul(const Tensor<T, M, K>& A, const Tensor<T, K, N>& B) {
    Tensor<T, M, N> C;
    detail::gemm_optimized(A.data(), B.data(), C.data(), M, N, K);
    return C;
}

// In-place matrix multiplication: C += A * B
template<typename T, std::size_t M, std::size_t K, std::size_t N>
void matmul_add(Tensor<T, M, N>& C, const Tensor<T, M, K>& A, const Tensor<T, K, N>& B) {
    Tensor<T, M, N> temp;
    detail::gemm_optimized(A.data(), B.data(), temp.data(), M, N, K);
    
    for (std::size_t i = 0; i < M * N; ++i) {
        C[i] += temp[i];
    }
}

// Matrix-vector multiplication
template<typename T, std::size_t M, std::size_t N>
Tensor<T, M> matvec(const Tensor<T, M, N>& A, const Tensor<T, N>& x) {
    Tensor<T, M> y;
    
    for (std::size_t i = 0; i < M; ++i) {
        T sum = 0;
        for (std::size_t j = 0; j < N; ++j) {
            sum += A(i, j) * x[j];
        }
        y[i] = sum;
    }
    
    return y;
}

// Transpose
template<typename T, std::size_t M, std::size_t N>
Tensor<T, N, M> transpose(const Tensor<T, M, N>& A) {
    Tensor<T, N, M> result;
    
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            result(j, i) = A(i, j);
        }
    }
    
    return result;
}

} // namespace tensor
