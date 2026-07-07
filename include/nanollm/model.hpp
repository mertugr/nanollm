#pragma once

#include "nanollm/kv_cache.hpp"
#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <cstdint>
#include <string>

namespace nanollm {

struct ForwardScratch {
    Tensor x;
    Tensor x_norm;
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor scores;
    Tensor attn_heads;
    Tensor attn_vec;
    Tensor attn_out;
    Tensor gate;
    Tensor up;
    Tensor hidden;
    Tensor ffn_out;
    Tensor logits;

    static ForwardScratch make(const ModelConfig& config);
};

void attention_decode(const Tensor& x, const TransformerLayerWeights& weights, const ModelConfig& config,
                      index_t layer, index_t pos, KVCache& cache, ForwardScratch& scratch, Tensor& out);
void attention_decode(const Tensor& x, const QuantLayerWeights& weights, const ModelConfig& config,
                      index_t layer, index_t pos, KVCache& cache, ForwardScratch& scratch, Tensor& out);
void attention_decode(const Tensor& x, const Quant4LayerWeights& weights, const ModelConfig& config,
                      index_t layer, index_t pos, KVCache& cache, ForwardScratch& scratch, Tensor& out);

void swiglu_ffn(const Tensor& x, const TransformerLayerWeights& weights, const ModelConfig& config,
                ForwardScratch& scratch, Tensor& out);
void swiglu_ffn(const Tensor& x, const QuantLayerWeights& weights, const ModelConfig& config,
                ForwardScratch& scratch, Tensor& out);
void swiglu_ffn(const Tensor& x, const Quant4LayerWeights& weights, const ModelConfig& config,
                ForwardScratch& scratch, Tensor& out);

void transformer_block_forward(const Tensor& x, const TransformerLayerWeights& weights,
                               const ModelConfig& config, index_t layer, index_t pos, KVCache& cache,
                               ForwardScratch& scratch, Tensor& out);
void transformer_block_forward(const Tensor& x, const QuantLayerWeights& weights, const ModelConfig& config,
                               index_t layer, index_t pos, KVCache& cache, ForwardScratch& scratch,
                               Tensor& out);
void transformer_block_forward(const Tensor& x, const Quant4LayerWeights& weights, const ModelConfig& config,
                               index_t layer, index_t pos, KVCache& cache, ForwardScratch& scratch,
                               Tensor& out);

enum class ModelWeightKind : std::uint8_t { F32 = 0, Int8 = 1, Int4 = 2 };

class LlamaModel {
public:
    LlamaModel(ModelConfig config, ModelWeights weights);
    LlamaModel(ModelConfig config, QuantModelWeights qweights);
    LlamaModel(ModelConfig config, Quant4ModelWeights q4weights);

    static LlamaModel with_synthetic_weights(ModelConfig config, std::uint32_t seed = 0xC0FFEE);
    static LlamaModel with_synthetic_int8_weights(ModelConfig config, std::uint32_t seed = 0xC0FFEE);
    static LlamaModel with_synthetic_int4_weights(ModelConfig config, std::uint32_t seed = 0xC0FFEE,
                                                  index_t group_size = kDefaultInt4GroupSize);
    static LlamaModel load(const std::string& path);

    const ModelConfig& config() const { return config_; }
    ModelWeightKind weight_kind() const { return kind_; }
    bool uses_int8_weights() const { return kind_ == ModelWeightKind::Int8; }
    bool uses_int4_weights() const { return kind_ == ModelWeightKind::Int4; }
    const ModelWeights& weights() const;
    const QuantModelWeights& quant_weights() const;
    const Quant4ModelWeights& quant4_weights() const;

    KVCache& cache() { return cache_; }
    const KVCache& cache() const { return cache_; }
    ForwardScratch& scratch() { return scratch_; }

    void reset_cache();
    Tensor forward_token(index_t token_id, index_t pos);
    Tensor forward_layer(index_t layer, const Tensor& x, index_t pos);

private:
    void ensure_cache_ready(index_t pos);

    ModelConfig config_;
    ModelWeightKind kind_ = ModelWeightKind::F32;
    ModelWeights weights_;
    QuantModelWeights qweights_;
    Quant4ModelWeights q4weights_;
    KVCache cache_;
    ForwardScratch scratch_;
};

}  // namespace nanollm
