#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

#include <cstdint>
#include <vector>

namespace nanollm {

// Symmetric per-output-column int8 matrix for y = x @ W.
// W is stored [in_features=K, out_features=N] (same layout as Tensor linears).
// W_f32[k, n] ≈ q[k * N + n] * scale[n], with q in [-127, 127].
struct QuantMatrix {
    index_t rows = 0;  // K = in_features
    index_t cols = 0;  // N = out_features
    std::vector<std::int8_t> q;   // row-major, size rows * cols
    std::vector<f32> scale;       // size cols, scale[n] >= 0

    bool empty() const { return rows == 0 || cols == 0; }
    index_t in_features() const { return rows; }
    index_t out_features() const { return cols; }
    std::size_t numel() const { return static_cast<std::size_t>(rows * cols); }

    void validate() const;
};

// Group-wise symmetric int4 matrix (Q4_0-style).
// W[k,n] ≈ q[k,n] * scale[g,n] where g = k / group_size, q ∈ [-8, 7].
// scale[g,n] = max_|W| / 7 over the group (not /8: +max must be representable as q=7).
// Packed storage: for each row k, pairs of output columns as nibbles (low nibble = even n).
// packed size = rows * ceil_cols_bytes, scale size = num_groups * cols (layout scale[g*cols+n]).
inline constexpr index_t kDefaultInt4GroupSize = 32;

struct QuantMatrix4 {
    index_t rows = 0;
    index_t cols = 0;
    index_t group_size = kDefaultInt4GroupSize;
    std::vector<std::uint8_t> packed;
    std::vector<f32> scale;

    bool empty() const { return rows == 0 || cols == 0; }
    index_t in_features() const { return rows; }
    index_t out_features() const { return cols; }
    index_t num_groups() const {
        if (rows <= 0 || group_size <= 0) return 0;
        return (rows + group_size - 1) / group_size;
    }
    // Bytes per K-row of packed nibbles (ceil(cols/2)).
    index_t packed_row_bytes() const { return (cols + 1) / 2; }

    void validate() const;
};

QuantMatrix quantize_matrix_per_column(const Tensor& w_f32);
Tensor dequantize_matrix(const QuantMatrix& qm);
f32 quant_reconstruction_error(const Tensor& w_f32, const QuantMatrix& qm);

void matmul_f32_i8(const Tensor& a, const QuantMatrix& b, Tensor& out);
Tensor matmul_f32_i8(const Tensor& a, const QuantMatrix& b);
void linear_i8(const Tensor& x_vec, const QuantMatrix& weight, Tensor& out_vec);

// int4 group-wise API
QuantMatrix4 quantize_matrix_int4(const Tensor& w_f32, index_t group_size = kDefaultInt4GroupSize);
Tensor dequantize_matrix4(const QuantMatrix4& qm);
f32 quant4_reconstruction_error(const Tensor& w_f32, const QuantMatrix4& qm);

void matmul_f32_i4(const Tensor& a, const QuantMatrix4& b, Tensor& out);
Tensor matmul_f32_i4(const Tensor& a, const QuantMatrix4& b);
void linear_i4(const Tensor& x_vec, const QuantMatrix4& weight, Tensor& out_vec);

// Embedding row lookup for int8 matrix stored as [vocab=rows, dim=cols] with per-column scales.
// out[d] = q[token, d] * scale[d]
void embedding_lookup_i8(const QuantMatrix& emb, index_t token_id, Tensor& out);
Tensor embedding_lookup_i8(const QuantMatrix& emb, index_t token_id);

// Nibble helpers (public for tests).
inline std::int8_t i4_from_nibble(std::uint8_t nibble) {
    nibble &= 0x0Fu;
    return nibble >= 8 ? static_cast<std::int8_t>(static_cast<int>(nibble) - 16)
                       : static_cast<std::int8_t>(nibble);
}
inline std::uint8_t i4_to_nibble(std::int8_t v) {
    return static_cast<std::uint8_t>(v) & 0x0Fu;
}

}  // namespace nanollm
