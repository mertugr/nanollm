#pragma once

#include "nanollm/types.hpp"

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

namespace nanollm {

// Aligned owning buffer shared by tensors and their views.
class Storage {
public:
    explicit Storage(std::size_t numel);
    ~Storage();

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    Storage(Storage&& other) noexcept;
    Storage& operator=(Storage&& other) noexcept;

    f32* data() noexcept { return data_; }
    const f32* data() const noexcept { return data_; }
    std::size_t capacity() const noexcept { return capacity_; }

private:
    f32* data_ = nullptr;
    std::size_t capacity_ = 0;
};

// Row-major f32 tensor with optional strided views into shared storage.
class Tensor {
public:
    Tensor() = default;

    static Tensor empty(const Shape& shape);
    static Tensor zeros(const Shape& shape);
    static Tensor full(const Shape& shape, f32 value);
    static Tensor from_vector(const Shape& shape, const std::vector<f32>& values);
    static Tensor from_raw(const Shape& shape, f32* data, const Strides& strides);
    static Tensor from_raw(const Shape& shape, f32* data);  // contiguous view

    Shape shape() const { return shape_; }
    const Strides& strides() const { return strides_; }
    std::size_t ndim() const { return shape_.ndim; }
    index_t numel() const { return shape_.numel(); }
    index_t size(std::size_t dim) const { return shape_[dim]; }

    f32* data() { return data_; }
    const f32* data() const { return data_; }

    bool empty() const { return data_ == nullptr || numel() == 0; }
    bool is_contiguous() const;
    bool owns_storage() const { return static_cast<bool>(storage_); }

    f32& operator[](index_t flat_index);
    const f32& operator[](index_t flat_index) const;

    f32& at(std::initializer_list<index_t> indices);
    const f32& at(std::initializer_list<index_t> indices) const;

    index_t offset(std::initializer_list<index_t> indices) const;
    index_t offset(const index_t* indices, std::size_t count) const;

    void fill(f32 value);
    void copy_from(const Tensor& other);

    Tensor reshape(const Shape& new_shape) const;
    Tensor view(const Shape& new_shape) const;  // requires contiguous
    Tensor transpose(std::size_t dim0, std::size_t dim1) const;
    Tensor slice(std::size_t dim, index_t start, index_t end) const;
    Tensor contiguous() const;
    Tensor clone() const;

    // Materialize a dense vector in row-major order (handles strides).
    std::vector<f32> to_vector() const;

private:
    Tensor(std::shared_ptr<Storage> storage, f32* data, Shape shape, Strides strides);

    void validate_indices(const index_t* indices, std::size_t count) const;
    static void validate_shape_nonzero_rank(const Shape& shape);

    std::shared_ptr<Storage> storage_;
    f32* data_ = nullptr;
    Shape shape_{};
    Strides strides_{};
};

}  // namespace nanollm
