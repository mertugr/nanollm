#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

#include <cstdint>
#include <vector>

namespace nanollm {

// Symmetric per-output-column int8 matrix for y = x @ W.
// W is stored [in_features=K, out_features=N] (same layout as Tensor linears).
// W_f32[k, n] ≈ q[k * N + n] * scale[n], with q in [-127, 127].
//
// Rationale: one scale per output channel keeps dequant cheap for row-vector
// matmul (scale after the int8 accumulation) and tracks weight dynamic range
// well enough for small Llama decode.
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

// Quantize a contiguous f32 matrix [K, N] with symmetric per-column scales.
QuantMatrix quantize_matrix_per_column(const Tensor& w_f32);

// Reconstruct f32 weights (for tests / debugging).
Tensor dequantize_matrix(const QuantMatrix& qm);

// Max abs |W - dequant(quant(W))| over all elements.
f32 quant_reconstruction_error(const Tensor& w_f32, const QuantMatrix& qm);

// y = x @ W_q where x is [M, K] f32, W_q is [K, N] int8+scales, y is [M, N] f32.
// Uses f32 accumulation: y[m,n] = scale[n] * sum_k x[m,k] * q[k,n].
void matmul_f32_i8(const Tensor& a, const QuantMatrix& b, Tensor& out);
Tensor matmul_f32_i8(const Tensor& a, const QuantMatrix& b);

// Linear: out[N] = x[K] @ W[K,N] (quantized W).
void linear_i8(const Tensor& x_vec, const QuantMatrix& weight, Tensor& out_vec);

}  // namespace nanollm
