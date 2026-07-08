#pragma once

#include "nanollm/quant.hpp"
#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

#include <cstdint>
#include <vector>

namespace nanollm {

// Weight layout convention: matrices are stored [in_features, out_features] so
// activations use row-vector matmul: y = x @ W.
struct TransformerLayerWeights {
    Tensor attn_norm;  // [dim] pre-attn (input_layernorm)
    Tensor wq;         // [dim, n_heads * head_dim]
    Tensor wk;         // [dim, n_kv_heads * head_dim]
    Tensor wv;         // [dim, n_kv_heads * head_dim]
    Tensor bq;         // [n_heads * head_dim] optional (empty if no bias)
    Tensor bk;         // [n_kv_heads * head_dim]
    Tensor bv;         // [n_kv_heads * head_dim]
    Tensor wo;         // [n_heads * head_dim, dim]
    Tensor post_attn_norm;  // [dim] Gemma2 post_attention_layernorm (empty if unused)
    Tensor ffn_norm;   // [dim] pre-ffn (post_attention for Llama; pre_feedforward for Gemma2)
    Tensor w_gate;     // [dim, ffn_dim] dense MLP (empty if MoE)
    Tensor w_up;       // [dim, ffn_dim]
    Tensor w_down;     // [ffn_dim, dim]
    Tensor post_ffn_norm;  // [dim] Gemma2 post_feedforward_layernorm (empty if unused)
    // Mixtral MoE (when config.num_experts > 0):
    Tensor moe_router;                  // [dim, num_experts]
    std::vector<Tensor> expert_w_gate;  // E x [dim, ffn_dim]
    std::vector<Tensor> expert_w_up;
    std::vector<Tensor> expert_w_down;

    void validate(const ModelConfig& config) const;
};

struct ModelWeights {
    Tensor tok_embeddings;  // [vocab_size, dim]
    std::vector<TransformerLayerWeights> layers;
    Tensor final_norm;  // [dim]
    Tensor lm_head;     // [dim, vocab_size]

    void validate(const ModelConfig& config) const;
};

// int8 quantized linears; norms (+ router) stay f32 for accuracy.
struct QuantLayerWeights {
    Tensor attn_norm;  // [dim] f32
    QuantMatrix wq;
    QuantMatrix wk;
    QuantMatrix wv;
    Tensor bq;  // f32 biases (always full precision; empty if none)
    Tensor bk;
    Tensor bv;
    QuantMatrix wo;
    Tensor post_attn_norm;  // Gemma2; empty if unused
    Tensor ffn_norm;        // [dim] f32
    QuantMatrix w_gate;     // dense MLP (empty if MoE)
    QuantMatrix w_up;
    QuantMatrix w_down;
    Tensor post_ffn_norm;  // Gemma2; empty if unused
    // Mixtral MoE: router f32, expert linears int8
    Tensor moe_router;
    std::vector<QuantMatrix> expert_w_gate;
    std::vector<QuantMatrix> expert_w_up;
    std::vector<QuantMatrix> expert_w_down;

    void validate(const ModelConfig& config) const;
};

struct QuantModelWeights {
    Tensor tok_embeddings;  // [vocab, dim] f32 when !emb_quantized
    QuantMatrix tok_embeddings_q;  // used when emb_quantized
    bool emb_quantized = false;
    std::vector<QuantLayerWeights> layers;
    Tensor final_norm;  // [dim] f32
    QuantMatrix lm_head;

    void validate(const ModelConfig& config) const;
};

// int4 group-wise linears; norms (+ router) f32.
struct Quant4LayerWeights {
    Tensor attn_norm;
    QuantMatrix4 wq;
    QuantMatrix4 wk;
    QuantMatrix4 wv;
    Tensor bq;
    Tensor bk;
    Tensor bv;
    QuantMatrix4 wo;
    Tensor post_attn_norm;
    Tensor ffn_norm;
    QuantMatrix4 w_gate;
    QuantMatrix4 w_up;
    QuantMatrix4 w_down;
    Tensor post_ffn_norm;
    Tensor moe_router;
    std::vector<QuantMatrix4> expert_w_gate;
    std::vector<QuantMatrix4> expert_w_up;
    std::vector<QuantMatrix4> expert_w_down;

    void validate(const ModelConfig& config) const;
};

struct Quant4ModelWeights {
    Tensor tok_embeddings;
    std::vector<Quant4LayerWeights> layers;
    Tensor final_norm;
    QuantMatrix4 lm_head;
    index_t group_size = kDefaultInt4GroupSize;

    void validate(const ModelConfig& config) const;
};

void validate_model_config(const ModelConfig& config);

void fill_synthetic(Tensor& tensor, std::uint32_t seed, f32 scale = 0.02f);

ModelWeights make_synthetic_weights(const ModelConfig& config, std::uint32_t seed = 0xC0FFEE);

QuantModelWeights quantize_model_weights(const ModelWeights& weights, bool quantize_embeddings = false);
ModelWeights dequantize_model_weights(const QuantModelWeights& qweights, const ModelConfig& config);

Quant4ModelWeights quantize_model_weights_int4(const ModelWeights& weights,
                                               index_t group_size = kDefaultInt4GroupSize);
ModelWeights dequantize_model_weights_int4(const Quant4ModelWeights& qweights, const ModelConfig& config);

}  // namespace nanollm
