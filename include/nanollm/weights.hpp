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
    Tensor attn_norm;  // [dim]
    Tensor wq;         // [dim, n_heads * head_dim]
    Tensor wk;         // [dim, n_kv_heads * head_dim]
    Tensor wv;         // [dim, n_kv_heads * head_dim]
    Tensor wo;         // [n_heads * head_dim, dim]
    Tensor ffn_norm;   // [dim]
    Tensor w_gate;     // [dim, ffn_dim]
    Tensor w_up;       // [dim, ffn_dim]
    Tensor w_down;     // [ffn_dim, dim]

    void validate(const ModelConfig& config) const;
};

struct ModelWeights {
    Tensor tok_embeddings;  // [vocab_size, dim]
    std::vector<TransformerLayerWeights> layers;
    Tensor final_norm;  // [dim]
    Tensor lm_head;     // [dim, vocab_size]

    void validate(const ModelConfig& config) const;
};

// int8 quantized linears; norms + token embeddings stay f32 for accuracy.
struct QuantLayerWeights {
    Tensor attn_norm;  // [dim] f32
    QuantMatrix wq;
    QuantMatrix wk;
    QuantMatrix wv;
    QuantMatrix wo;
    Tensor ffn_norm;  // [dim] f32
    QuantMatrix w_gate;
    QuantMatrix w_up;
    QuantMatrix w_down;

    void validate(const ModelConfig& config) const;
};

struct QuantModelWeights {
    Tensor tok_embeddings;  // [vocab, dim] f32
    std::vector<QuantLayerWeights> layers;
    Tensor final_norm;  // [dim] f32
    QuantMatrix lm_head;

    void validate(const ModelConfig& config) const;
};

void validate_model_config(const ModelConfig& config);

// Fill contiguous tensor with deterministic values in (-scale, scale).
void fill_synthetic(Tensor& tensor, std::uint32_t seed, f32 scale = 0.02f);

// Build a full set of deterministic synthetic weights for tests and bring-up.
ModelWeights make_synthetic_weights(const ModelConfig& config, std::uint32_t seed = 0xC0FFEE);

// Quantize all linear matrices (embeddings/norms remain f32).
QuantModelWeights quantize_model_weights(const ModelWeights& weights);

// Dequantize all linears back to f32 ModelWeights (parity tests).
ModelWeights dequantize_model_weights(const QuantModelWeights& qweights, const ModelConfig& config);

}  // namespace nanollm
