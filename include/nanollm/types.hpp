#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nanollm {

using f32 = float;
using index_t = std::int64_t;

inline constexpr std::size_t kMaxTensorDims = 4;
inline constexpr std::size_t kCacheLineAlignment = 64;

class NanoLLMError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ShapeError : public NanoLLMError {
public:
    using NanoLLMError::NanoLLMError;
};

class IndexError : public NanoLLMError {
public:
    using NanoLLMError::NanoLLMError;
};

class ValueError : public NanoLLMError {
public:
    using NanoLLMError::NanoLLMError;
};

class IoError : public NanoLLMError {
public:
    using NanoLLMError::NanoLLMError;
};

struct Shape {
    std::array<index_t, kMaxTensorDims> data{};
    std::size_t ndim = 0;

    Shape() = default;

    Shape(std::initializer_list<index_t> dims) { assign(dims.begin(), dims.end()); }

    template <typename It>
    void assign(It first, It last) {
        ndim = static_cast<std::size_t>(std::distance(first, last));
        if (ndim > kMaxTensorDims) {
            throw ShapeError("rank exceeds kMaxTensorDims (" + std::to_string(kMaxTensorDims) + ")");
        }
        std::size_t i = 0;
        for (It it = first; it != last; ++it, ++i) {
            if (*it < 0) {
                throw ShapeError("negative dimension is not allowed");
            }
            data[i] = *it;
        }
        for (; i < kMaxTensorDims; ++i) {
            data[i] = 0;
        }
    }

    index_t operator[](std::size_t i) const {
        if (i >= ndim) {
            throw IndexError("shape index out of range");
        }
        return data[i];
    }

    index_t& operator[](std::size_t i) {
        if (i >= ndim) {
            throw IndexError("shape index out of range");
        }
        return data[i];
    }

    index_t numel() const {
        if (ndim == 0) {
            return 0;
        }
        index_t n = 1;
        for (std::size_t i = 0; i < ndim; ++i) {
            if (data[i] == 0) {
                return 0;
            }
            if (n > (std::numeric_limits<index_t>::max)() / data[i]) {
                throw ShapeError("shape numel overflow");
            }
            n *= data[i];
        }
        return n;
    }

    bool operator==(const Shape& other) const {
        if (ndim != other.ndim) {
            return false;
        }
        for (std::size_t i = 0; i < ndim; ++i) {
            if (data[i] != other.data[i]) {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const Shape& other) const { return !(*this == other); }

    std::string to_string() const {
        std::string s = "[";
        for (std::size_t i = 0; i < ndim; ++i) {
            if (i > 0) {
                s += ", ";
            }
            s += std::to_string(data[i]);
        }
        s += "]";
        return s;
    }
};

using Strides = std::array<index_t, kMaxTensorDims>;

inline Strides row_major_strides(const Shape& shape) {
    Strides strides{};
    if (shape.ndim == 0) {
        return strides;
    }
    strides[shape.ndim - 1] = 1;
    for (std::size_t i = shape.ndim - 1; i > 0; --i) {
        if (strides[i] != 0 && shape[i] > (std::numeric_limits<index_t>::max)() / strides[i]) {
            throw ShapeError("stride overflow");
        }
        strides[i - 1] = strides[i] * shape[i];
    }
    return strides;
}

inline bool is_row_major_contiguous(const Shape& shape, const Strides& strides) {
    if (shape.ndim == 0) {
        return true;
    }
    const Strides expected = row_major_strides(shape);
    for (std::size_t i = 0; i < shape.ndim; ++i) {
        if (shape[i] <= 1) {
            continue;
        }
        if (strides[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

// RoPE pairing layout.
// Interleaved: rotate (0,1), (2,3), ...  (Meta / llama2.c)
// Half: HF rotate_half on (i, i+d/2) with duplicated freqs (Hugging Face Llama).
enum class RopeLayout : std::uint8_t {
    Interleaved = 0,
    Half = 1,
};

// HF-style rope_scaling.type (transformers.modeling_rope_utils).
enum class RopeScalingType : std::uint8_t {
    Default = 0,  // plain base theta
    Linear = 1,   // inv_freq /= factor
    Dynamic = 2,  // NTK-aware dynamic base (seq-length dependent)
    Yarn = 3,     // YaRN NTK-by-parts + attention_factor on cos/sin
    Longrope = 4, // per-frequency short/long factors (Phi-3 style)
};

// Parameters for non-default RoPE scaling. Unused fields are ignored for Default.
struct RopeScaling {
    RopeScalingType type = RopeScalingType::Default;
    f32 factor = 1.0f;
    // Pretrain context used by YaRN (and as dynamic floor via context_len).
    index_t original_max_position_embeddings = 0;
    f32 beta_fast = 32.0f;
    f32 beta_slow = 1.0f;
    // 0 => compute via YaRN mscale heuristic from factor.
    f32 attention_factor = 0.0f;
    f32 mscale = 0.0f;          // 0 => unused
    f32 mscale_all_dim = 0.0f;  // 0 => unused
    bool yarn_truncate = true;
    // LongRoPE: per-frequency factors, length = head_dim/2 (stored only when type=Longrope).
    std::vector<f32> long_factor;
    std::vector<f32> short_factor;
};

// Llama-style model hyperparameters. Populated in later phases when loading weights.
struct ModelConfig {
    index_t dim = 0;
    index_t n_layers = 0;
    index_t n_heads = 0;
    index_t n_kv_heads = 0;
    index_t vocab_size = 0;
    index_t ffn_dim = 0;
    index_t context_len = 0;  // max_position_embeddings
    f32 rope_theta = 10000.0f;
    f32 norm_eps = 1e-5f;
    index_t bos_token_id = 1;
    index_t eos_token_id = 2;
    index_t unk_token_id = 0;
    bool tie_embeddings = false;
    RopeLayout rope_layout = RopeLayout::Interleaved;
    // Qwen2 etc.: bias on q/k/v projections (not o_proj).
    bool has_qkv_bias = false;
    RopeScaling rope_scaling{};

    index_t head_dim() const {
        if (n_heads <= 0) {
            throw ValueError("n_heads must be positive");
        }
        if (dim % n_heads != 0) {
            throw ValueError("dim must be divisible by n_heads");
        }
        return dim / n_heads;
    }

    index_t kv_head_groups() const {
        if (n_kv_heads <= 0) {
            throw ValueError("n_kv_heads must be positive");
        }
        if (n_heads % n_kv_heads != 0) {
            throw ValueError("n_heads must be divisible by n_kv_heads (GQA)");
        }
        return n_heads / n_kv_heads;
    }
};

}  // namespace nanollm
