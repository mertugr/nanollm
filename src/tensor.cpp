#include "nanollm/tensor.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace nanollm {
namespace {

f32* allocate_aligned(std::size_t numel) {
    if (numel == 0) {
        return nullptr;
    }
    if (numel > (std::numeric_limits<std::size_t>::max)() / sizeof(f32)) {
        throw std::bad_alloc();
    }
    void* ptr = nullptr;
    const std::size_t bytes = numel * sizeof(f32);
    const std::size_t aligned_bytes =
        (bytes + kCacheLineAlignment - 1) & ~(static_cast<std::size_t>(kCacheLineAlignment) - 1);
#if defined(_MSC_VER)
    ptr = _aligned_malloc(aligned_bytes, kCacheLineAlignment);
    if (!ptr) {
        throw std::bad_alloc();
    }
#else
    if (posix_memalign(&ptr, kCacheLineAlignment, aligned_bytes) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
#endif
    return static_cast<f32*>(ptr);
}

void free_aligned(f32* ptr) noexcept {
    if (!ptr) {
        return;
    }
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

Storage::Storage(std::size_t numel) : data_(allocate_aligned(numel)), capacity_(numel) {}

Storage::~Storage() { free_aligned(data_); }

Storage::Storage(Storage&& other) noexcept : data_(other.data_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.capacity_ = 0;
}

Storage& Storage::operator=(Storage&& other) noexcept {
    if (this != &other) {
        free_aligned(data_);
        data_ = other.data_;
        capacity_ = other.capacity_;
        other.data_ = nullptr;
        other.capacity_ = 0;
    }
    return *this;
}

Tensor::Tensor(std::shared_ptr<Storage> storage, f32* data, Shape shape, Strides strides)
    : storage_(std::move(storage)), data_(data), shape_(std::move(shape)), strides_(strides) {}

void Tensor::validate_shape_nonzero_rank(const Shape& shape) {
    if (shape.ndim == 0) {
        throw ShapeError("tensor rank must be >= 1");
    }
}

void Tensor::validate_indices(const index_t* indices, std::size_t count) const {
    if (count != shape_.ndim) {
        throw IndexError("expected " + std::to_string(shape_.ndim) + " indices, got " +
                         std::to_string(count));
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (indices[i] < 0 || indices[i] >= shape_[i]) {
            throw IndexError("index " + std::to_string(indices[i]) + " out of bounds for dim " +
                             std::to_string(i) + " of size " + std::to_string(shape_[i]));
        }
    }
}

Tensor Tensor::empty(const Shape& shape) {
    validate_shape_nonzero_rank(shape);
    const index_t n = shape.numel();
    auto storage = std::make_shared<Storage>(static_cast<std::size_t>(n));
    f32* ptr = storage->data();
    return Tensor(std::move(storage), ptr, shape, row_major_strides(shape));
}

Tensor Tensor::zeros(const Shape& shape) {
    Tensor t = empty(shape);
    t.fill(0.0f);
    return t;
}

Tensor Tensor::full(const Shape& shape, f32 value) {
    Tensor t = empty(shape);
    t.fill(value);
    return t;
}

Tensor Tensor::from_vector(const Shape& shape, const std::vector<f32>& values) {
    validate_shape_nonzero_rank(shape);
    if (static_cast<index_t>(values.size()) != shape.numel()) {
        throw ShapeError("from_vector size mismatch: values=" + std::to_string(values.size()) +
                         " numel=" + std::to_string(shape.numel()));
    }
    Tensor t = empty(shape);
    if (!values.empty()) {
        std::memcpy(t.data(), values.data(), values.size() * sizeof(f32));
    }
    return t;
}

Tensor Tensor::from_raw(const Shape& shape, f32* data, const Strides& strides) {
    validate_shape_nonzero_rank(shape);
    if (data == nullptr && shape.numel() != 0) {
        throw ValueError("from_raw received null data pointer");
    }
    return Tensor(nullptr, data, shape, strides);
}

Tensor Tensor::from_raw(const Shape& shape, f32* data) {
    return from_raw(shape, data, row_major_strides(shape));
}

bool Tensor::is_contiguous() const { return is_row_major_contiguous(shape_, strides_); }

index_t Tensor::offset(const index_t* indices, std::size_t count) const {
    validate_indices(indices, count);
    index_t off = 0;
    for (std::size_t i = 0; i < count; ++i) {
        off += indices[i] * strides_[i];
    }
    return off;
}

index_t Tensor::offset(std::initializer_list<index_t> indices) const {
    return offset(indices.begin(), indices.size());
}

f32& Tensor::operator[](index_t flat_index) {
    if (!is_contiguous()) {
        throw ValueError("operator[] requires a contiguous tensor; use at() or contiguous()");
    }
    if (flat_index < 0 || flat_index >= numel()) {
        throw IndexError("flat index out of range");
    }
    return data_[flat_index];
}

const f32& Tensor::operator[](index_t flat_index) const {
    if (!is_contiguous()) {
        throw ValueError("operator[] requires a contiguous tensor; use at() or contiguous()");
    }
    if (flat_index < 0 || flat_index >= numel()) {
        throw IndexError("flat index out of range");
    }
    return data_[flat_index];
}

f32& Tensor::at(std::initializer_list<index_t> indices) { return data_[offset(indices)]; }

const f32& Tensor::at(std::initializer_list<index_t> indices) const {
    return data_[offset(indices)];
}

void Tensor::fill(f32 value) {
    if (empty()) {
        return;
    }
    if (is_contiguous()) {
        std::fill(data_, data_ + numel(), value);
        return;
    }
    const index_t n = numel();
    std::vector<index_t> idx(shape_.ndim, 0);
    for (index_t flat = 0; flat < n; ++flat) {
        data_[offset(idx.data(), idx.size())] = value;
        for (std::size_t d = shape_.ndim; d-- > 0;) {
            ++idx[d];
            if (idx[d] < shape_[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}

void Tensor::copy_from(const Tensor& other) {
    if (shape_ != other.shape_) {
        throw ShapeError("copy_from shape mismatch: " + shape_.to_string() + " vs " +
                         other.shape_.to_string());
    }
    if (empty()) {
        return;
    }
    if (is_contiguous() && other.is_contiguous()) {
        std::memcpy(data_, other.data_, static_cast<std::size_t>(numel()) * sizeof(f32));
        return;
    }
    const auto values = other.to_vector();
    if (is_contiguous()) {
        std::memcpy(data_, values.data(), values.size() * sizeof(f32));
        return;
    }
    std::vector<index_t> idx(shape_.ndim, 0);
    for (index_t flat = 0; flat < numel(); ++flat) {
        data_[offset(idx.data(), idx.size())] = values[static_cast<std::size_t>(flat)];
        for (std::size_t d = shape_.ndim; d-- > 0;) {
            ++idx[d];
            if (idx[d] < shape_[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
}

Tensor Tensor::reshape(const Shape& new_shape) const {
    validate_shape_nonzero_rank(new_shape);
    if (new_shape.numel() != numel()) {
        throw ShapeError("reshape numel mismatch: " + std::to_string(numel()) + " vs " +
                         std::to_string(new_shape.numel()));
    }
    if (is_contiguous()) {
        return Tensor(storage_, data_, new_shape, row_major_strides(new_shape));
    }
    return contiguous().reshape(new_shape);
}

Tensor Tensor::view(const Shape& new_shape) const {
    if (!is_contiguous()) {
        throw ValueError("view() requires a contiguous tensor");
    }
    validate_shape_nonzero_rank(new_shape);
    if (new_shape.numel() != numel()) {
        throw ShapeError("view numel mismatch");
    }
    return Tensor(storage_, data_, new_shape, row_major_strides(new_shape));
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
    if (dim0 >= shape_.ndim || dim1 >= shape_.ndim) {
        throw IndexError("transpose dim out of range");
    }
    if (dim0 == dim1) {
        return Tensor(storage_, data_, shape_, strides_);
    }
    Shape new_shape = shape_;
    Strides new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor(storage_, data_, new_shape, new_strides);
}

Tensor Tensor::slice(std::size_t dim, index_t start, index_t end) const {
    if (dim >= shape_.ndim) {
        throw IndexError("slice dim out of range");
    }
    if (start < 0 || end > shape_[dim] || start > end) {
        throw IndexError("slice range [" + std::to_string(start) + ", " + std::to_string(end) +
                         ") invalid for dim size " + std::to_string(shape_[dim]));
    }
    Shape new_shape = shape_;
    new_shape[dim] = end - start;
    f32* new_data = data_ + start * strides_[dim];
    return Tensor(storage_, new_data, new_shape, strides_);
}

Tensor Tensor::contiguous() const {
    if (is_contiguous() && storage_) {
        return Tensor(storage_, data_, shape_, strides_);
    }
    Tensor out = empty(shape_);
    out.copy_from(*this);
    return out;
}

Tensor Tensor::clone() const {
    Tensor out = empty(shape_);
    out.copy_from(*this);
    return out;
}

std::vector<f32> Tensor::to_vector() const {
    std::vector<f32> out(static_cast<std::size_t>(numel()));
    if (empty()) {
        return out;
    }
    if (is_contiguous()) {
        std::memcpy(out.data(), data_, out.size() * sizeof(f32));
        return out;
    }
    std::vector<index_t> idx(shape_.ndim, 0);
    for (index_t flat = 0; flat < numel(); ++flat) {
        out[static_cast<std::size_t>(flat)] = data_[offset(idx.data(), idx.size())];
        for (std::size_t d = shape_.ndim; d-- > 0;) {
            ++idx[d];
            if (idx[d] < shape_[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
    return out;
}

}  // namespace nanollm
