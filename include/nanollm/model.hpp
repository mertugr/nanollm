#pragma once

#include "nanollm/kv_cache.hpp"
#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <cstdint>
#include <string>

namespace nanollm {

// Reusable activations for one decode step (avoids per-token heap traffic).
struct ForwardScratch {
    Tensor x;          // [dim]
    Tensor x_norm;     // [dim]
    Tensor q;          // [n_heads * head_dim]
    Tensor k;          // [n_kv_heads * head_dim]
    Tensor v;          // [n_kv_heads * head_dim]
    Tensor scores;     // [context_len]
    Tensor attn_heads; // [n_heads * head_dim]
    Tensor attn_vec;   // [dim]
    Tensor attn_out;   // [dim]
    Tensor gate;       // [ffn_dim]
    Tensor up;         // [ffn_dim]
    Tensor hidden;     // [ffn_dim]
    Tensor ffn_out;    // [dim]
    Tensor logits;     // [vocab_size]

    static ForwardScratch make(const ModelConfig& config);
};

// Causal multi-head self-attention for a single decode timestep with GQA + RoPE.
// Applies residual: out = x + W_o(attn(...)). Does not commit the cache.
void attention_decode(const Tensor& x,
                      const TransformerLayerWeights& weights,
                      const ModelConfig& config,
                      index_t layer,
                      index_t pos,
                      KVCache& cache,
                      ForwardScratch& scratch,
                      Tensor& out);

void attention_decode(const Tensor& x,
                      const QuantLayerWeights& weights,
                      const ModelConfig& config,
                      index_t layer,
                      index_t pos,
                      KVCache& cache,
                      ForwardScratch& scratch,
                      Tensor& out);

// SwiGLU feed-forward with residual: out = x + W_down(silu(x_n W_gate) ⊙ (x_n W_up)).
void swiglu_ffn(const Tensor& x,
                const TransformerLayerWeights& weights,
                const ModelConfig& config,
                ForwardScratch& scratch,
                Tensor& out);

void swiglu_ffn(const Tensor& x,
                const QuantLayerWeights& weights,
                const ModelConfig& config,
                ForwardScratch& scratch,
                Tensor& out);

// One Llama transformer block.
void transformer_block_forward(const Tensor& x,
                               const TransformerLayerWeights& weights,
                               const ModelConfig& config,
                               index_t layer,
                               index_t pos,
                               KVCache& cache,
                               ForwardScratch& scratch,
                               Tensor& out);

void transformer_block_forward(const Tensor& x,
                               const QuantLayerWeights& weights,
                               const ModelConfig& config,
                               index_t layer,
                               index_t pos,
                               KVCache& cache,
                               ForwardScratch& scratch,
                               Tensor& out);

class LlamaModel {
public:
    LlamaModel(ModelConfig config, ModelWeights weights);
    LlamaModel(ModelConfig config, QuantModelWeights qweights);

    static LlamaModel with_synthetic_weights(ModelConfig config, std::uint32_t seed = 0xC0FFEE);
    static LlamaModel with_synthetic_int8_weights(ModelConfig config, std::uint32_t seed = 0xC0FFEE);
    static LlamaModel load(const std::string& path);

    const ModelConfig& config() const { return config_; }
    bool uses_int8_weights() const { return use_int8_; }
    const ModelWeights& weights() const;
    const QuantModelWeights& quant_weights() const;

    KVCache& cache() { return cache_; }
    const KVCache& cache() const { return cache_; }
    ForwardScratch& scratch() { return scratch_; }

    void reset_cache();

    // Embed token -> all layers -> final norm -> lm head, then commit cache.
    // Requires pos == cache.seq_len(). Returns logits [vocab_size].
    Tensor forward_token(index_t token_id, index_t pos);

    // Single transformer block on an explicit hidden state [dim]. Does not commit.
    Tensor forward_layer(index_t layer, const Tensor& x, index_t pos);

private:
    void ensure_cache_ready(index_t pos);

    ModelConfig config_;
    bool use_int8_ = false;
    ModelWeights weights_;
    QuantModelWeights qweights_;
    KVCache cache_;
    ForwardScratch scratch_;
};

}  // namespace nanollm
