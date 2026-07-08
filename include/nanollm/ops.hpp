#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

namespace nanollm {

void matmul(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul(const Tensor& a, const Tensor& b);

void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out);
Tensor matmul_naive(const Tensor& a, const Tensor& b);

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, f32 eps = 1e-5f,
             RmsNormStyle style = RmsNormStyle::Llama);
Tensor rmsnorm(const Tensor& x, const Tensor& weight, f32 eps = 1e-5f,
               RmsNormStyle style = RmsNormStyle::Llama);

void softmax_inplace(Tensor& x);
Tensor softmax(const Tensor& x);

void silu(const Tensor& x, Tensor& out);
Tensor silu(const Tensor& x);
void silu_inplace(Tensor& x);

// HF gelu_pytorch_tanh approximate GELU (Gemma2).
void gelu_tanh(const Tensor& x, Tensor& out);
Tensor gelu_tanh(const Tensor& x);

// softcap: y = cap * tanh(x / cap); no-op if cap <= 0.
void softcap_inplace(Tensor& x, f32 cap);

// Compute inv_freq[j] for j in [0, head_dim/2) matching HF arange(0,d,2)/d convention.
// seq_len is used by Dynamic NTK (typically current sequence length, floored by context_len).
// attention_factor_out: YaRN multiplies cos/sin by this; otherwise 1.
void compute_rope_inv_freq(f32* inv_freq,
                           index_t head_dim,
                           f32 rope_theta,
                           const RopeScaling& scaling,
                           index_t max_position_embeddings,
                           index_t seq_len,
                           f32* attention_factor_out);

// RoPE on last dimension (must be even).
// Interleaved: Meta/llama2.c pairs (i,i+1).
// Half: HF rotate_half pairs (i, i+d/2).
// Rank-1/2/3; rank-3 uses pos as start position of first sequence row.
// seq_len: for Dynamic NTK; pass pos+1 (or full prompt length) at decode time.
void rope_inplace(Tensor& x,
                  index_t pos,
                  f32 theta = 10000.0f,
                  RopeLayout layout = RopeLayout::Interleaved,
                  const RopeScaling& scaling = RopeScaling{},
                  index_t max_position_embeddings = 0,
                  index_t seq_len = 0);
Tensor rope(const Tensor& x,
            index_t pos,
            f32 theta = 10000.0f,
            RopeLayout layout = RopeLayout::Interleaved,
            const RopeScaling& scaling = RopeScaling{},
            index_t max_position_embeddings = 0,
            index_t seq_len = 0);

// Convenience: use full ModelConfig fields.
void rope_inplace(Tensor& x, index_t pos, const ModelConfig& config, index_t seq_len);
Tensor rope(const Tensor& x, index_t pos, const ModelConfig& config, index_t seq_len);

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
