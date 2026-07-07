#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

namespace nanollm {

void matmul(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul(const Tensor& a, const Tensor& b);

void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul_naive(const Tensor& a, const Tensor& b);

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, f32 eps = 1e-5f);
Tensor rmsnorm(const Tensor& x, const Tensor& weight, f32 eps = 1e-5f);

void softmax_inplace(Tensor& x);
Tensor softmax(const Tensor& x);

void silu(const Tensor& x, Tensor& out);
Tensor silu(const Tensor& x);
void silu_inplace(Tensor& x);

// RoPE on last dimension (must be even).
// Interleaved: Meta/llama2.c pairs (i,i+1).
// Half: HF rotate_half pairs (i, i+d/2).
// Rank-1/2/3; rank-3 uses pos as start position of first sequence row.
void rope_inplace(Tensor& x, index_t pos, f32 theta = 10000.0f,
                  RopeLayout layout = RopeLayout::Interleaved);
Tensor rope(const Tensor& x, index_t pos, f32 theta = 10000.0f,
            RopeLayout layout = RopeLayout::Interleaved);

void embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens, Tensor& out);
Tensor embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens);

void add(const Tensor& a, const Tensor& b, Tensor& out);
Tensor add(const Tensor& a, const Tensor& b);
void add_inplace(Tensor& a, const Tensor& b);

void mul(const Tensor& a, const Tensor& b, Tensor& out);
Tensor mul(const Tensor& a, const Tensor& b);

void mul_scalar(const Tensor& x, f32 scale, Tensor& out);
Tensor mul_scalar(const Tensor& x, f32 scale);

f32 max_abs_diff(const Tensor& a, const Tensor& b);
f32 frobenius_diff(const Tensor& a, const Tensor& b);

}  // namespace nanollm
