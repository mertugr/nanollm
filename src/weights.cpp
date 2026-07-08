#include "nanollm/weights.hpp"

#include <string>

namespace nanollm {
namespace {

void require_shape(const Tensor& t, const Shape& expected, const char* name) {
    if (t.shape() != expected) {
        throw ShapeError(std::string(name) + " shape mismatch: got " + t.shape().to_string() +
                         ", expected " + expected.to_string());
    }
    if (!t.is_contiguous()) {
        throw ValueError(std::string(name) + " must be contiguous");
    }
}

void require_quant_shape(const QuantMatrix& q, index_t rows, index_t cols, const char* name) {
    if (q.rows != rows || q.cols != cols) {
        throw ShapeError(std::string(name) + " quant shape mismatch: got [" + std::to_string(q.rows) +
                         ", " + std::to_string(q.cols) + "], expected [" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "]");
    }
    q.validate();
}

void require_quant4_shape(const QuantMatrix4& q, index_t rows, index_t cols, const char* name) {
    if (q.rows != rows || q.cols != cols) {
        throw ShapeError(std::string(name) + " quant4 shape mismatch: got [" + std::to_string(q.rows) +
                         ", " + std::to_string(q.cols) + "], expected [" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "]");
    }
    q.validate();
}

void require_optional_bias(const Tensor& t, index_t expected_len, bool required, const char* name) {
    if (!required) {
        if (t.data() != nullptr && t.numel() != 0) {
            throw ValueError(std::string(name) + " must be empty when has_qkv_bias=false");
        }
        return;
    }
    require_shape(t, Shape{expected_len}, name);
}

std::uint32_t mix_seed(std::uint32_t seed, std::uint32_t salt) {
    std::uint32_t x = seed ^ (salt * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

}  // namespace

void validate_model_config(const ModelConfig& config) {
    if (config.dim <= 0 || config.n_layers <= 0 || config.n_heads <= 0 || config.n_kv_heads <= 0 ||
        config.vocab_size <= 0 || config.ffn_dim <= 0 || config.context_len <= 0) {
        throw ValueError("ModelConfig fields must be positive");
    }
    if (config.head_dim_explicit <= 0 && config.dim % config.n_heads != 0) {
        throw ValueError("dim must be divisible by n_heads when head_dim is not set");
    }
    if (config.n_heads % config.n_kv_heads != 0) {
        throw ValueError("n_heads must be divisible by n_kv_heads");
    }
    if (config.head_dim() % 2 != 0) {
        throw ValueError("head_dim must be even for RoPE");
    }
    if (!(config.rope_theta > 0.0f) || !(config.norm_eps > 0.0f)) {
        throw ValueError("rope_theta and norm_eps must be positive");
    }
    if (config.bos_token_id < 0 || config.bos_token_id >= config.vocab_size ||
        config.eos_token_id < 0 || config.eos_token_id >= config.vocab_size ||
        config.unk_token_id < 0 || config.unk_token_id >= config.vocab_size) {
        throw ValueError("special token ids must be within [0, vocab_size)");
    }
    if (config.rope_scaling.type == RopeScalingType::Longrope) {
        if (config.rope_scaling.original_max_position_embeddings <= 0) {
            throw ValueError("LongRoPE requires original_max_position_embeddings > 0");
        }
        const index_t n_freq = config.head_dim() / 2;
        if (static_cast<index_t>(config.rope_scaling.long_factor.size()) != n_freq ||
            static_cast<index_t>(config.rope_scaling.short_factor.size()) != n_freq) {
            throw ValueError("LongRoPE long_factor/short_factor must have length head_dim/2");
        }
    }
    if (config.num_experts < 0 || config.num_experts_per_tok < 0) {
        throw ValueError("MoE expert counts must be non-negative");
    }
    if (config.num_experts > 0) {
        if (config.num_experts_per_tok <= 0 || config.num_experts_per_tok > config.num_experts) {
            throw ValueError("num_experts_per_tok must be in [1, num_experts]");
        }
    }
    if (!config.layer_is_sliding.empty() &&
        static_cast<index_t>(config.layer_is_sliding.size()) != config.n_layers) {
        throw ValueError("layer_is_sliding size must equal n_layers");
    }
    if (config.sliding_window < 0) {
        throw ValueError("sliding_window must be non-negative");
    }
}

void TransformerLayerWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    const index_t dim = config.dim;
    const index_t q_dim = config.q_dim();
    const index_t kv_dim = config.kv_dim();
    require_shape(attn_norm, Shape{dim}, "attn_norm");
    require_shape(wq, Shape{dim, q_dim}, "wq");
    require_shape(wk, Shape{dim, kv_dim}, "wk");
    require_shape(wv, Shape{dim, kv_dim}, "wv");
    require_optional_bias(bq, q_dim, config.has_qkv_bias, "bq");
    require_optional_bias(bk, kv_dim, config.has_qkv_bias, "bk");
    require_optional_bias(bv, kv_dim, config.has_qkv_bias, "bv");
    require_shape(wo, Shape{q_dim, dim}, "wo");
    require_shape(ffn_norm, Shape{dim}, "ffn_norm");
    if (config.has_post_norms) {
        require_shape(post_attn_norm, Shape{dim}, "post_attn_norm");
        require_shape(post_ffn_norm, Shape{dim}, "post_ffn_norm");
    }
    if (config.num_experts > 0) {
        require_shape(moe_router, Shape{dim, config.num_experts}, "moe_router");
        if (static_cast<index_t>(expert_w_gate.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_up.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_down.size()) != config.num_experts) {
            throw ShapeError("MoE expert weight vectors must have length num_experts");
        }
        for (index_t e = 0; e < config.num_experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            require_shape(expert_w_gate[ei], Shape{dim, config.ffn_dim}, "expert_w_gate");
            require_shape(expert_w_up[ei], Shape{dim, config.ffn_dim}, "expert_w_up");
            require_shape(expert_w_down[ei], Shape{config.ffn_dim, dim}, "expert_w_down");
        }
    } else {
        require_shape(w_gate, Shape{dim, config.ffn_dim}, "w_gate");
        require_shape(w_up, Shape{dim, config.ffn_dim}, "w_up");
        require_shape(w_down, Shape{config.ffn_dim, dim}, "w_down");
    }
}

void ModelWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    require_shape(tok_embeddings, Shape{config.vocab_size, config.dim}, "tok_embeddings");
    require_shape(final_norm, Shape{config.dim}, "final_norm");
    require_shape(lm_head, Shape{config.dim, config.vocab_size}, "lm_head");
    if (static_cast<index_t>(layers.size()) != config.n_layers) {
        throw ShapeError("weights.layers size must equal n_layers");
    }
    for (const auto& layer : layers) {
        layer.validate(config);
    }
}

void QuantLayerWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    const index_t dim = config.dim;
    const index_t q_dim = config.q_dim();
    const index_t kv_dim = config.kv_dim();
    require_shape(attn_norm, Shape{dim}, "attn_norm");
    require_quant_shape(wq, dim, q_dim, "wq");
    require_quant_shape(wk, dim, kv_dim, "wk");
    require_quant_shape(wv, dim, kv_dim, "wv");
    require_optional_bias(bq, q_dim, config.has_qkv_bias, "bq");
    require_optional_bias(bk, kv_dim, config.has_qkv_bias, "bk");
    require_optional_bias(bv, kv_dim, config.has_qkv_bias, "bv");
    require_quant_shape(wo, q_dim, dim, "wo");
    require_shape(ffn_norm, Shape{dim}, "ffn_norm");
    if (config.has_post_norms) {
        require_shape(post_attn_norm, Shape{dim}, "post_attn_norm");
        require_shape(post_ffn_norm, Shape{dim}, "post_ffn_norm");
    }
    if (config.num_experts > 0) {
        require_shape(moe_router, Shape{dim, config.num_experts}, "moe_router");
        if (static_cast<index_t>(expert_w_gate.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_up.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_down.size()) != config.num_experts) {
            throw ShapeError("MoE expert quant weight vectors must have length num_experts");
        }
        for (index_t e = 0; e < config.num_experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            require_quant_shape(expert_w_gate[ei], dim, config.ffn_dim, "expert_w_gate");
            require_quant_shape(expert_w_up[ei], dim, config.ffn_dim, "expert_w_up");
            require_quant_shape(expert_w_down[ei], config.ffn_dim, dim, "expert_w_down");
        }
    } else {
        require_quant_shape(w_gate, dim, config.ffn_dim, "w_gate");
        require_quant_shape(w_up, dim, config.ffn_dim, "w_up");
        require_quant_shape(w_down, config.ffn_dim, dim, "w_down");
    }
}

void QuantModelWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    if (emb_quantized) {
        require_quant_shape(tok_embeddings_q, config.vocab_size, config.dim, "tok_embeddings_q");
    } else {
        require_shape(tok_embeddings, Shape{config.vocab_size, config.dim}, "tok_embeddings");
    }
    require_shape(final_norm, Shape{config.dim}, "final_norm");
    require_quant_shape(lm_head, config.dim, config.vocab_size, "lm_head");
    if (static_cast<index_t>(layers.size()) != config.n_layers) {
        throw ShapeError("qweights.layers size must equal n_layers");
    }
    for (const auto& layer : layers) {
        layer.validate(config);
    }
}

void fill_synthetic(Tensor& tensor, std::uint32_t seed, f32 scale) {
    if (!tensor.is_contiguous()) {
        throw ValueError("fill_synthetic requires a contiguous tensor");
    }
    if (!(scale > 0.0f)) {
        throw ValueError("fill_synthetic scale must be positive");
    }
    std::uint32_t state = seed ? seed : 1u;
    f32* data = tensor.data();
    const index_t n = tensor.numel();
    for (index_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        const f32 unit = static_cast<f32>(state >> 8) / static_cast<f32>(1u << 24);
        data[i] = (unit * 2.0f - 1.0f) * scale;
    }
}

ModelWeights make_synthetic_weights(const ModelConfig& config, std::uint32_t seed) {
    validate_model_config(config);
    ModelWeights weights;
    weights.tok_embeddings = Tensor::empty({config.vocab_size, config.dim});
    fill_synthetic(weights.tok_embeddings, mix_seed(seed, 1), 0.02f);

    weights.layers.resize(static_cast<std::size_t>(config.n_layers));
    const index_t head_dim = config.head_dim();
    const index_t q_dim = config.n_heads * head_dim;
    const index_t kv_dim = config.n_kv_heads * head_dim;

    for (index_t li = 0; li < config.n_layers; ++li) {
        auto& layer = weights.layers[static_cast<std::size_t>(li)];
        const std::uint32_t base = mix_seed(seed, static_cast<std::uint32_t>(1000 + li));
        layer.attn_norm = Tensor::full({config.dim}, 1.0f);
        layer.ffn_norm = Tensor::full({config.dim}, 1.0f);
        layer.wq = Tensor::empty({config.dim, q_dim});
        layer.wk = Tensor::empty({config.dim, kv_dim});
        layer.wv = Tensor::empty({config.dim, kv_dim});
        layer.wo = Tensor::empty({q_dim, config.dim});
        layer.w_gate = Tensor::empty({config.dim, config.ffn_dim});
        layer.w_up = Tensor::empty({config.dim, config.ffn_dim});
        layer.w_down = Tensor::empty({config.ffn_dim, config.dim});
        fill_synthetic(layer.wq, mix_seed(base, 1));
        fill_synthetic(layer.wk, mix_seed(base, 2));
        fill_synthetic(layer.wv, mix_seed(base, 3));
        fill_synthetic(layer.wo, mix_seed(base, 4));
        fill_synthetic(layer.w_gate, mix_seed(base, 5));
        fill_synthetic(layer.w_up, mix_seed(base, 6));
        fill_synthetic(layer.w_down, mix_seed(base, 7));
    }

    weights.final_norm = Tensor::full({config.dim}, 1.0f);
    weights.lm_head = Tensor::empty({config.dim, config.vocab_size});
    fill_synthetic(weights.lm_head, mix_seed(seed, 9), 0.02f);
    weights.validate(config);
    return weights;
}

QuantModelWeights quantize_model_weights(const ModelWeights& weights, bool quantize_embeddings) {
    QuantModelWeights out;
    out.emb_quantized = quantize_embeddings;
    if (quantize_embeddings) {
        // Store as [vocab, dim] int8 per-column (same layout as other [in,out] matrices).
        out.tok_embeddings_q = quantize_matrix_per_column(weights.tok_embeddings);
    } else {
        out.tok_embeddings = weights.tok_embeddings.clone();
    }
    out.final_norm = weights.final_norm.clone();
    out.lm_head = quantize_matrix_per_column(weights.lm_head);
    out.layers.resize(weights.layers.size());
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        const auto& L = weights.layers[i];
        auto& Q = out.layers[i];
        Q.attn_norm = L.attn_norm.clone();
        Q.ffn_norm = L.ffn_norm.clone();
        if (L.post_attn_norm.numel() > 0) Q.post_attn_norm = L.post_attn_norm.clone();
        if (L.post_ffn_norm.numel() > 0) Q.post_ffn_norm = L.post_ffn_norm.clone();
        Q.wq = quantize_matrix_per_column(L.wq);
        Q.wk = quantize_matrix_per_column(L.wk);
        Q.wv = quantize_matrix_per_column(L.wv);
        if (L.bq.numel() > 0) Q.bq = L.bq.clone();
        if (L.bk.numel() > 0) Q.bk = L.bk.clone();
        if (L.bv.numel() > 0) Q.bv = L.bv.clone();
        Q.wo = quantize_matrix_per_column(L.wo);
        if (L.moe_router.numel() > 0 || !L.expert_w_gate.empty()) {
            Q.moe_router = L.moe_router.clone();
            Q.expert_w_gate.resize(L.expert_w_gate.size());
            Q.expert_w_up.resize(L.expert_w_up.size());
            Q.expert_w_down.resize(L.expert_w_down.size());
            for (std::size_t e = 0; e < L.expert_w_gate.size(); ++e) {
                Q.expert_w_gate[e] = quantize_matrix_per_column(L.expert_w_gate[e]);
                Q.expert_w_up[e] = quantize_matrix_per_column(L.expert_w_up[e]);
                Q.expert_w_down[e] = quantize_matrix_per_column(L.expert_w_down[e]);
            }
        } else {
            Q.w_gate = quantize_matrix_per_column(L.w_gate);
            Q.w_up = quantize_matrix_per_column(L.w_up);
            Q.w_down = quantize_matrix_per_column(L.w_down);
        }
    }
    return out;
}

ModelWeights dequantize_model_weights(const QuantModelWeights& qweights, const ModelConfig& config) {
    (void)config;
    ModelWeights out;
    if (qweights.emb_quantized) {
        out.tok_embeddings = dequantize_matrix(qweights.tok_embeddings_q);
    } else {
        out.tok_embeddings = qweights.tok_embeddings.clone();
    }
    out.final_norm = qweights.final_norm.clone();
    out.lm_head = dequantize_matrix(qweights.lm_head);
    out.layers.resize(qweights.layers.size());
    for (std::size_t i = 0; i < qweights.layers.size(); ++i) {
        const auto& Q = qweights.layers[i];
        auto& L = out.layers[i];
        L.attn_norm = Q.attn_norm.clone();
        L.ffn_norm = Q.ffn_norm.clone();
        if (Q.post_attn_norm.numel() > 0) L.post_attn_norm = Q.post_attn_norm.clone();
        if (Q.post_ffn_norm.numel() > 0) L.post_ffn_norm = Q.post_ffn_norm.clone();
        L.wq = dequantize_matrix(Q.wq);
        L.wk = dequantize_matrix(Q.wk);
        L.wv = dequantize_matrix(Q.wv);
        if (Q.bq.numel() > 0) L.bq = Q.bq.clone();
        if (Q.bk.numel() > 0) L.bk = Q.bk.clone();
        if (Q.bv.numel() > 0) L.bv = Q.bv.clone();
        L.wo = dequantize_matrix(Q.wo);
        if (Q.moe_router.numel() > 0 || !Q.expert_w_gate.empty()) {
            L.moe_router = Q.moe_router.clone();
            L.expert_w_gate.resize(Q.expert_w_gate.size());
            L.expert_w_up.resize(Q.expert_w_up.size());
            L.expert_w_down.resize(Q.expert_w_down.size());
            for (std::size_t e = 0; e < Q.expert_w_gate.size(); ++e) {
                L.expert_w_gate[e] = dequantize_matrix(Q.expert_w_gate[e]);
                L.expert_w_up[e] = dequantize_matrix(Q.expert_w_up[e]);
                L.expert_w_down[e] = dequantize_matrix(Q.expert_w_down[e]);
            }
        } else {
            L.w_gate = dequantize_matrix(Q.w_gate);
            L.w_up = dequantize_matrix(Q.w_up);
            L.w_down = dequantize_matrix(Q.w_down);
        }
    }
    return out;
}


void Quant4LayerWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    const index_t dim = config.dim;
    const index_t q_dim = config.q_dim();
    const index_t kv_dim = config.kv_dim();
    require_shape(attn_norm, Shape{dim}, "attn_norm");
    require_quant4_shape(wq, dim, q_dim, "wq");
    require_quant4_shape(wk, dim, kv_dim, "wk");
    require_quant4_shape(wv, dim, kv_dim, "wv");
    require_optional_bias(bq, q_dim, config.has_qkv_bias, "bq");
    require_optional_bias(bk, kv_dim, config.has_qkv_bias, "bk");
    require_optional_bias(bv, kv_dim, config.has_qkv_bias, "bv");
    require_quant4_shape(wo, q_dim, dim, "wo");
    require_shape(ffn_norm, Shape{dim}, "ffn_norm");
    if (config.has_post_norms) {
        require_shape(post_attn_norm, Shape{dim}, "post_attn_norm");
        require_shape(post_ffn_norm, Shape{dim}, "post_ffn_norm");
    }
    if (config.num_experts > 0) {
        require_shape(moe_router, Shape{dim, config.num_experts}, "moe_router");
        if (static_cast<index_t>(expert_w_gate.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_up.size()) != config.num_experts ||
            static_cast<index_t>(expert_w_down.size()) != config.num_experts) {
            throw ShapeError("MoE expert quant4 weight vectors must have length num_experts");
        }
        for (index_t e = 0; e < config.num_experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            require_quant4_shape(expert_w_gate[ei], dim, config.ffn_dim, "expert_w_gate");
            require_quant4_shape(expert_w_up[ei], dim, config.ffn_dim, "expert_w_up");
            require_quant4_shape(expert_w_down[ei], config.ffn_dim, dim, "expert_w_down");
        }
    } else {
        require_quant4_shape(w_gate, dim, config.ffn_dim, "w_gate");
        require_quant4_shape(w_up, dim, config.ffn_dim, "w_up");
        require_quant4_shape(w_down, config.ffn_dim, dim, "w_down");
    }
}

void Quant4ModelWeights::validate(const ModelConfig& config) const {
    validate_model_config(config);
    require_shape(tok_embeddings, Shape{config.vocab_size, config.dim}, "tok_embeddings");
    require_shape(final_norm, Shape{config.dim}, "final_norm");
    require_quant4_shape(lm_head, config.dim, config.vocab_size, "lm_head");
    if (static_cast<index_t>(layers.size()) != config.n_layers) {
        throw ShapeError("q4weights.layers size must equal n_layers");
    }
    for (const auto& layer : layers) {
        layer.validate(config);
        if (layer.wq.group_size != group_size) {
            throw ValueError("int4 group_size mismatch across tensors");
        }
    }
    if (lm_head.group_size != group_size) {
        throw ValueError("int4 lm_head group_size mismatch");
    }
}

Quant4ModelWeights quantize_model_weights_int4(const ModelWeights& weights, index_t group_size) {
    Quant4ModelWeights out;
    out.group_size = group_size;
    out.tok_embeddings = weights.tok_embeddings.clone();
    out.final_norm = weights.final_norm.clone();
    out.lm_head = quantize_matrix_int4(weights.lm_head, group_size);
    out.layers.resize(weights.layers.size());
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        const auto& L = weights.layers[i];
        auto& Q = out.layers[i];
        Q.attn_norm = L.attn_norm.clone();
        Q.ffn_norm = L.ffn_norm.clone();
        if (L.post_attn_norm.numel() > 0) Q.post_attn_norm = L.post_attn_norm.clone();
        if (L.post_ffn_norm.numel() > 0) Q.post_ffn_norm = L.post_ffn_norm.clone();
        Q.wq = quantize_matrix_int4(L.wq, group_size);
        Q.wk = quantize_matrix_int4(L.wk, group_size);
        Q.wv = quantize_matrix_int4(L.wv, group_size);
        if (L.bq.numel() > 0) Q.bq = L.bq.clone();
        if (L.bk.numel() > 0) Q.bk = L.bk.clone();
        if (L.bv.numel() > 0) Q.bv = L.bv.clone();
        Q.wo = quantize_matrix_int4(L.wo, group_size);
        if (L.moe_router.numel() > 0 || !L.expert_w_gate.empty()) {
            Q.moe_router = L.moe_router.clone();
            Q.expert_w_gate.resize(L.expert_w_gate.size());
            Q.expert_w_up.resize(L.expert_w_up.size());
            Q.expert_w_down.resize(L.expert_w_down.size());
            for (std::size_t e = 0; e < L.expert_w_gate.size(); ++e) {
                Q.expert_w_gate[e] = quantize_matrix_int4(L.expert_w_gate[e], group_size);
                Q.expert_w_up[e] = quantize_matrix_int4(L.expert_w_up[e], group_size);
                Q.expert_w_down[e] = quantize_matrix_int4(L.expert_w_down[e], group_size);
            }
        } else {
            Q.w_gate = quantize_matrix_int4(L.w_gate, group_size);
            Q.w_up = quantize_matrix_int4(L.w_up, group_size);
            Q.w_down = quantize_matrix_int4(L.w_down, group_size);
        }
    }
    return out;
}

ModelWeights dequantize_model_weights_int4(const Quant4ModelWeights& qweights, const ModelConfig& config) {
    (void)config;
    ModelWeights out;
    out.tok_embeddings = qweights.tok_embeddings.clone();
    out.final_norm = qweights.final_norm.clone();
    out.lm_head = dequantize_matrix4(qweights.lm_head);
    out.layers.resize(qweights.layers.size());
    for (std::size_t i = 0; i < qweights.layers.size(); ++i) {
        const auto& Q = qweights.layers[i];
        auto& L = out.layers[i];
        L.attn_norm = Q.attn_norm.clone();
        L.ffn_norm = Q.ffn_norm.clone();
        if (Q.post_attn_norm.numel() > 0) L.post_attn_norm = Q.post_attn_norm.clone();
        if (Q.post_ffn_norm.numel() > 0) L.post_ffn_norm = Q.post_ffn_norm.clone();
        L.wq = dequantize_matrix4(Q.wq);
        L.wk = dequantize_matrix4(Q.wk);
        L.wv = dequantize_matrix4(Q.wv);
        if (Q.bq.numel() > 0) L.bq = Q.bq.clone();
        if (Q.bk.numel() > 0) L.bk = Q.bk.clone();
        if (Q.bv.numel() > 0) L.bv = Q.bv.clone();
        L.wo = dequantize_matrix4(Q.wo);
        if (Q.moe_router.numel() > 0 || !Q.expert_w_gate.empty()) {
            L.moe_router = Q.moe_router.clone();
            L.expert_w_gate.resize(Q.expert_w_gate.size());
            L.expert_w_up.resize(Q.expert_w_up.size());
            L.expert_w_down.resize(Q.expert_w_down.size());
            for (std::size_t e = 0; e < Q.expert_w_gate.size(); ++e) {
                L.expert_w_gate[e] = dequantize_matrix4(Q.expert_w_gate[e]);
                L.expert_w_up[e] = dequantize_matrix4(Q.expert_w_up[e]);
                L.expert_w_down[e] = dequantize_matrix4(Q.expert_w_down[e]);
            }
        } else {
            L.w_gate = dequantize_matrix4(Q.w_gate);
            L.w_up = dequantize_matrix4(Q.w_up);
            L.w_down = dequantize_matrix4(Q.w_down);
        }
    }
    return out;
}

}  // namespace nanollm
