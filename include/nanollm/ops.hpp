#pragma once

#include "nanollm/tensor.hpp"

namespace nanollm {

// C[M, N] = A[M, K] @ B[K, N]. Out may be preallocated or empty (then allocated).
// Optimized blocked path when all tensors are row-major contiguous.
void matmul(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul(const Tensor& a, const Tensor& b);

// Reference triple-loop matmul for numeric validation.
void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul_naive(const Tensor& a, const Tensor& b);

// out = (x / sqrt(mean(x^2) + eps)) * weight, normalized over the last dimension.
void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, f32 eps = 1e-5f);
Tensor rmsnorm(const Tensor& x, const Tensor& weight, f32 eps = 1e-5f);

// In-place stable softmax over the last dimension.
void softmax_inplace(Tensor& x);
Tensor softmax(const Tensor& x);

// out = x * sigmoid(x)
void silu(const Tensor& x, Tensor& out);
Tensor silu(const Tensor& x);
void silu_inplace(Tensor& x);

// Llama-style interleaved RoPE on the last dimension (must be even).
// Accepts rank-1 [head_dim], rank-2 [n_heads, head_dim], or rank-3 [seq, n_heads, head_dim].
// For rank-3, position `pos` is the starting absolute position of the first sequence row.
void rope_inplace(Tensor& x, index_t pos, f32 theta = 10000.0f);
Tensor rope(const Tensor& x, index_t pos, f32 theta = 10000.0f);

// out[i, :] = weight[tokens[i], :]
void embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens, Tensor& out);
Tensor embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens);

void add(const Tensor& a, const Tensor& b, Tensor& out);
Tensor add(const Tensor& a, const Tensor& b);
void add_inplace(Tensor& a, const Tensor& b);

void mul(const Tensor& a, const Tensor& b, Tensor& out);
Tensor mul(const Tensor& a, const Tensor& b);

void mul_scalar(const Tensor& x, f32 scale, Tensor& out);
Tensor mul_scalar(const Tensor& x, f32 scale);

// Maximum absolute difference; both tensors must share shape.
f32 max_abs_diff(const Tensor& a, const Tensor& b);

// Frobenius norm of (a - b).
f32 frobenius_diff(const Tensor& a, const Tensor& b);

}  // namespace nanollm
