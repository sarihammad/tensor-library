#include "tensor.hpp"
#include "gemm.hpp"
#include <iostream>

using namespace tensor;

int main() {
    // Example 1: Basic tensor operations with expression templates
    {
        std::cout << "Example 1: Expression Templates\n";
        std::cout << "================================\n\n";
        
        Tensor<float, 5> A{1, 2, 3, 4, 5};
        Tensor<float, 5> B{10, 20, 30, 40, 50};
        Tensor<float, 5> C{100, 200, 300, 400, 500};
        
        // Complex expression evaluated in single pass - no temporaries!
        Tensor<float, 5> result = (A + B) * 2.0f - C / 10.0f;
        
        std::cout << "A + B = ";
        for (std::size_t i = 0; i < 5; ++i) std::cout << result[i] << " ";
        std::cout << "\n\n";
    }
    
    // Example 2: Matrix multiplication
    {
        std::cout << "Example 2: Matrix Multiplication\n";
        std::cout << "=================================\n\n";
        
        // Create 2x3 and 3x2 matrices
        Tensor<float, 2, 3> A;
        Tensor<float, 3, 2> B;
        
        // Initialize A = [[1, 2, 3], [4, 5, 6]]
        A(0, 0) = 1; A(0, 1) = 2; A(0, 2) = 3;
        A(1, 0) = 4; A(1, 1) = 5; A(1, 2) = 6;
        
        // Initialize B = [[7, 8], [9, 10], [11, 12]]
        B(0, 0) = 7;  B(0, 1) = 8;
        B(1, 0) = 9;  B(1, 1) = 10;
        B(2, 0) = 11; B(2, 1) = 12;
        
        // Matrix multiplication: C = A × B (2x2 result)
        auto C = matmul(A, B);
        
        std::cout << "Result C:\n";
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                std::cout << C(i, j) << " ";
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
    
    // Example 3: Zero-copy views
    {
        std::cout << "Example 3: Zero-Copy Views\n";
        std::cout << "===========================\n\n";
        
        Tensor<float, 10> original;
        for (std::size_t i = 0; i < 10; ++i) {
            original[i] = i * 10;
        }
        
        // Create a view (no data copy!)
        auto view = original.view();
        
        std::cout << "Original memory address: " << original.data() << "\n";
        std::cout << "View memory address:     " << view.data() << "\n";
        std::cout << "Same address? " << (original.data() == view.data() ? "YES" : "NO") << "\n\n";
        
        // Modify through view
        view[5] = 999;
        std::cout << "After modifying view[5], original[5] = " << original[5] << "\n\n";
    }
    
    // Example 4: 3D tensors
    {
        std::cout << "Example 4: Multi-dimensional Tensors\n";
        std::cout << "=====================================\n\n";
        
        // 3D tensor: 2×3×4
        Tensor<float, 2, 3, 4> tensor3d;
        
        // Fill with values
        int counter = 0;
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                for (std::size_t k = 0; k < 4; ++k) {
                    tensor3d(i, j, k) = counter++;
                }
            }
        }
        
        std::cout << "3D Tensor dimensions: 2×3×4\n";
        std::cout << "Element at (1, 2, 3) = " << tensor3d(1, 2, 3) << "\n";
        std::cout << "Total size: " << tensor3d.size() << " elements\n\n";
    }
    
    // Example 5: Performance comparison
    {
        std::cout << "Example 5: Performance Demonstration\n";
        std::cout << "======================================\n\n";
        
        // Large matrix multiplication
        constexpr std::size_t N = 64;
        Tensor<float, N, N> A, B;
        
        // Initialize
        for (std::size_t i = 0; i < N * N; ++i) {
            A[i] = static_cast<float>(i) / (N * N);
            B[i] = static_cast<float>(i * 3) / (N * N);
        }
        
        std::cout << "Multiplying two " << N << "×" << N << " matrices...\n";
        auto C = matmul(A, B);
        std::cout << "Complete! Result is " << C.shape()[0] << "×" << C.shape()[1] << "\n";
        std::cout << "First element C(0,0) = " << C(0, 0) << "\n\n";
    }
    
    return 0;
}
