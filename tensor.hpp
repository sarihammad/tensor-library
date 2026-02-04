#pragma once

#include <array>
#include <memory>
#include <cstddef>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <functional>
#include <immintrin.h> // AVX-512 intrinsics

namespace tensor {

// ============================================================================
// Custom Aligned Allocator
// ============================================================================
template<typename T, std::size_t Alignment = 64>
class AlignedAllocator {
public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    
    AlignedAllocator() noexcept = default;
    
    template<typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}
    
    T* allocate(size_type n) {
        if (n == 0) return nullptr;
        
        void* ptr = nullptr;
        size_type size = n * sizeof(T);
        
        #ifdef _WIN32
            ptr = _aligned_malloc(size, Alignment);
        #else
            if (posix_memalign(&ptr, Alignment, size) != 0) {
                ptr = nullptr;
            }
        #endif
        
        if (!ptr) {
            throw std::bad_alloc();
        }
        
        return static_cast<T*>(ptr);
    }
    
    void deallocate(T* ptr, size_type) noexcept {
        if (ptr) {
            #ifdef _WIN32
                _aligned_free(ptr);
            #else
                free(ptr);
            #endif
        }
    }
    
    template<typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
};

template<typename T1, typename T2, std::size_t A>
bool operator==(const AlignedAllocator<T1, A>&, const AlignedAllocator<T2, A>&) {
    return true;
}

template<typename T1, typename T2, std::size_t A>
bool operator!=(const AlignedAllocator<T1, A>&, const AlignedAllocator<T2, A>&) {
    return false;
}

// ============================================================================
// Shape Helper
// ============================================================================
template<std::size_t... Dims>
struct Shape {
    static constexpr std::size_t rank = sizeof...(Dims);
    static constexpr std::array<std::size_t, rank> dims = {Dims...};
    
    static constexpr std::size_t size() {
        std::size_t result = 1;
        for (std::size_t d : dims) {
            result *= d;
        }
        return result;
    }
    
    static constexpr std::array<std::size_t, rank> strides() {
        std::array<std::size_t, rank> result{};
        std::size_t stride = 1;
        for (int i = rank - 1; i >= 0; --i) {
            result[i] = stride;
            stride *= dims[i];
        }
        return result;
    }
};

// ============================================================================
// Expression Templates
// ============================================================================

// Base expression interface
template<typename E>
struct Expression {
    const E& self() const { return static_cast<const E&>(*this); }
    E& self() { return static_cast<E&>(*this); }
    
    auto operator[](std::size_t i) const { return self()[i]; }
    std::size_t size() const { return self().size(); }
};

// Binary operation expression
template<typename Op, typename L, typename R>
class BinaryOp : public Expression<BinaryOp<Op, L, R>> {
    const L& left_;
    const R& right_;
    
public:
    BinaryOp(const L& left, const R& right) : left_(left), right_(right) {}
    
    auto operator[](std::size_t i) const {
        return Op::apply(left_[i], right_[i]);
    }
    
    std::size_t size() const { return left_.size(); }
};

// Unary operation expression
template<typename Op, typename E>
class UnaryOp : public Expression<UnaryOp<Op, E>> {
    const E& expr_;
    
public:
    UnaryOp(const E& expr) : expr_(expr) {}
    
    auto operator[](std::size_t i) const {
        return Op::apply(expr_[i]);
    }
    
    std::size_t size() const { return expr_.size(); }
};

// Scalar operation expression
template<typename Op, typename E, typename T>
class ScalarOp : public Expression<ScalarOp<Op, E, T>> {
    const E& expr_;
    T scalar_;
    
public:
    ScalarOp(const E& expr, T scalar) : expr_(expr), scalar_(scalar) {}
    
    auto operator[](std::size_t i) const {
        return Op::apply(expr_[i], scalar_);
    }
    
    std::size_t size() const { return expr_.size(); }
};

// Operation functors
struct AddOp {
    template<typename T1, typename T2>
    static auto apply(T1 a, T2 b) { return a + b; }
};

struct SubOp {
    template<typename T1, typename T2>
    static auto apply(T1 a, T2 b) { return a - b; }
};

struct MulOp {
    template<typename T1, typename T2>
    static auto apply(T1 a, T2 b) { return a * b; }
};

struct DivOp {
    template<typename T1, typename T2>
    static auto apply(T1 a, T2 b) { return a / b; }
};

struct NegOp {
    template<typename T>
    static auto apply(T a) { return -a; }
};

// ============================================================================
// TensorView - Zero-copy view into tensor data
// ============================================================================
template<typename T, std::size_t... Dims>
class TensorView : public Expression<TensorView<T, Dims...>> {
public:
    using value_type = T;
    using shape_type = Shape<Dims...>;
    static constexpr std::size_t rank = shape_type::rank;
    
private:
    T* data_;
    std::array<std::size_t, rank> shape_;
    std::array<std::size_t, rank> strides_;
    std::size_t offset_;
    
public:
    TensorView(T* data, std::array<std::size_t, rank> shape, 
               std::array<std::size_t, rank> strides, std::size_t offset = 0)
        : data_(data), shape_(shape), strides_(strides), offset_(offset) {}
    
    T& operator[](std::size_t i) { return data_[offset_ + i]; }
    const T& operator[](std::size_t i) const { return data_[offset_ + i]; }
    
    std::size_t size() const {
        std::size_t result = 1;
        for (std::size_t d : shape_) result *= d;
        return result;
    }
    
    T* data() { return data_ + offset_; }
    const T* data() const { return data_ + offset_; }
    
    const std::array<std::size_t, rank>& shape() const { return shape_; }
    const std::array<std::size_t, rank>& strides() const { return strides_; }
};

// ============================================================================
// Main Tensor Class
// ============================================================================
template<typename T, std::size_t... Dims>
class Tensor : public Expression<Tensor<T, Dims...>> {
public:
    using value_type = T;
    using allocator_type = AlignedAllocator<T, 64>;
    using shape_type = Shape<Dims...>;
    static constexpr std::size_t rank = shape_type::rank;
    
private:
    std::unique_ptr<T[], std::function<void(T*)>> data_;
    static constexpr std::size_t size_ = shape_type::size();
    static constexpr std::array<std::size_t, rank> dims_ = shape_type::dims;
    static constexpr std::array<std::size_t, rank> strides_ = shape_type::strides();
    
public:
    // Default constructor - zero initialize
    Tensor() {
        allocator_type alloc;
        T* ptr = alloc.allocate(size_);
        std::memset(ptr, 0, size_ * sizeof(T));
        data_ = std::unique_ptr<T[], std::function<void(T*)>>(
            ptr, [alloc](T* p) mutable { alloc.deallocate(p, size_); });
    }
    
    // Fill constructor
    explicit Tensor(T value) : Tensor() {
        std::fill(data_.get(), data_.get() + size_, value);
    }
    
    // Initializer list constructor (for 1D tensors)
    template<std::size_t N = rank, typename = std::enable_if_t<N == 1>>
    Tensor(std::initializer_list<T> init) : Tensor() {
        if (init.size() != size_) {
            throw std::invalid_argument("Initializer list size mismatch");
        }
        std::copy(init.begin(), init.end(), data_.get());
    }
    
    // Copy constructor
    Tensor(const Tensor& other) : Tensor() {
        std::copy(other.data_.get(), other.data_.get() + size_, data_.get());
    }
    
    // Move constructor
    Tensor(Tensor&& other) noexcept = default;
    
    // Expression template assignment
    template<typename E>
    Tensor& operator=(const Expression<E>& expr) {
        const E& e = expr.self();
        if (e.size() != size_) {
            throw std::invalid_argument("Size mismatch in assignment");
        }
        
        // Evaluate expression into this tensor
        for (std::size_t i = 0; i < size_; ++i) {
            data_[i] = e[i];
        }
        return *this;
    }
    
    // Copy assignment
    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            std::copy(other.data_.get(), other.data_.get() + size_, data_.get());
        }
        return *this;
    }
    
    // Move assignment
    Tensor& operator=(Tensor&& other) noexcept = default;
    
    // Element access
    T& operator[](std::size_t i) { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }
    
    // Multi-dimensional indexing
    template<typename... Indices>
    T& operator()(Indices... indices) {
        static_assert(sizeof...(indices) == rank, "Wrong number of indices");
        return data_[compute_index(indices...)];
    }
    
    template<typename... Indices>
    const T& operator()(Indices... indices) const {
        static_assert(sizeof...(indices) == rank, "Wrong number of indices");
        return data_[compute_index(indices...)];
    }
    
    // Data access
    T* data() { return data_.get(); }
    const T* data() const { return data_.get(); }
    
    constexpr std::size_t size() const { return size_; }
    constexpr const std::array<std::size_t, rank>& shape() const { return dims_; }
    constexpr const std::array<std::size_t, rank>& strides() const { return strides_; }
    
    // Create a view
    TensorView<T, Dims...> view() {
        return TensorView<T, Dims...>(data_.get(), dims_, strides_, 0);
    }
    
    TensorView<const T, Dims...> view() const {
        return TensorView<const T, Dims...>(data_.get(), dims_, strides_, 0);
    }
    
    // Fill with value
    void fill(T value) {
        std::fill(data_.get(), data_.get() + size_, value);
    }
    
    // Zero out
    void zero() {
        std::memset(data_.get(), 0, size_ * sizeof(T));
    }
    
private:
    template<typename... Indices>
    std::size_t compute_index(Indices... indices) const {
        std::array<std::size_t, sizeof...(indices)> idx_array = {static_cast<std::size_t>(indices)...};
        std::size_t index = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            index += idx_array[i] * strides_[i];
        }
        return index;
    }
};

// ============================================================================
// Expression Template Operators
// ============================================================================

// Binary operators
template<typename E1, typename E2>
auto operator+(const Expression<E1>& a, const Expression<E2>& b) {
    return BinaryOp<AddOp, E1, E2>(a.self(), b.self());
}

template<typename E1, typename E2>
auto operator-(const Expression<E1>& a, const Expression<E2>& b) {
    return BinaryOp<SubOp, E1, E2>(a.self(), b.self());
}

template<typename E1, typename E2>
auto operator*(const Expression<E1>& a, const Expression<E2>& b) {
    return BinaryOp<MulOp, E1, E2>(a.self(), b.self());
}

template<typename E1, typename E2>
auto operator/(const Expression<E1>& a, const Expression<E2>& b) {
    return BinaryOp<DivOp, E1, E2>(a.self(), b.self());
}

// Unary operators
template<typename E>
auto operator-(const Expression<E>& a) {
    return UnaryOp<NegOp, E>(a.self());
}

// Scalar operators
template<typename E, typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
auto operator*(const Expression<E>& a, T scalar) {
    return ScalarOp<MulOp, E, T>(a.self(), scalar);
}

template<typename E, typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
auto operator*(T scalar, const Expression<E>& a) {
    return ScalarOp<MulOp, E, T>(a.self(), scalar);
}

template<typename E, typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
auto operator/(const Expression<E>& a, T scalar) {
    return ScalarOp<DivOp, E, T>(a.self(), scalar);
}

template<typename E, typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
auto operator+(const Expression<E>& a, T scalar) {
    return ScalarOp<AddOp, E, T>(a.self(), scalar);
}

template<typename E, typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
auto operator+(T scalar, const Expression<E>& a) {
    return ScalarOp<AddOp, E, T>(a.self(), scalar);
}

} // namespace tensor
