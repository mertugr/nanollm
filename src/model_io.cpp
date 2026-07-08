#include "nanollm/model_io.hpp"
#include "nanollm/binary_io.hpp"

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace nanollm {
namespace {

constexpr const char* kWhat = "model file";

void write_bytes(std::ostream& out, const void* data, std::size_t n) {
    binary_io::write_bytes(out, data, n, kWhat);
}
template <typename T>
void write_pod(std::ostream& out, const T& value) {
    binary_io::write_pod(out, value, kWhat);
}
void read_bytes(std::istream& in, void* data, std::size_t n) {
    binary_io::read_bytes(in, data, n, kWhat);
}
template <typename T>
T read_pod(std::istream& in) {
    return binary_io::read_pod<T>(in, kWhat);
}

void write_tensor(std::ostream& out, const Tensor& tensor) {
    if (!tensor.is_contiguous()) {
        throw ValueError("save_model requires contiguous tensors");
    }
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(tensor.ndim()));
    for (std::size_t i = 0; i < kMaxTensorDims; ++i) {
        const index_t dim = i < tensor.ndim() ? tensor.size(i) : 0;
        write_pod<std::int64_t>(out, dim);
    }
    write_pod<std::int64_t>(out, tensor.numel());
    if (tensor.numel() > 0) {
        write_bytes(out, tensor.data(), static_cast<std::size_t>(tensor.numel()) * sizeof(f32));
    }
}

Tensor read_tensor(std::istream& in) {
    const auto ndim = read_pod<std::uint32_t>(in);
    if (ndim == 0 || ndim > kMaxTensorDims) {
        throw IoError("invalid tensor rank in model file");
    }
    Shape shape;
    shape.ndim = ndim;
    for (std::size_t i = 0; i < kMaxTensorDims; ++i) {
        const auto dim = read_pod<std::int64_t>(in);
        if (i < ndim) {
            if (dim < 0) {
                throw IoError("negative tensor dimension in model file");
            }
            shape.data[i] = dim;
        }
    }
    const auto numel = read_pod<std::int64_t>(in);
    if (numel != shape.numel()) {
        throw IoError("tensor numel mismatch in model file");
    }
    Tensor tensor = Tensor::empty(shape);
    if (numel > 0) {
        read_bytes(in, tensor.data(), static_cast<std::size_t>(numel) * sizeof(f32));
    }
    return tensor;
}

void write_config(std::ostream& out, const ModelConfig& config, WeightFormat weight_format) {
    write_pod<std::int64_t>(out, config.dim);
    write_pod<std::int64_t>(out, config.n_layers);
    write_pod<std::int64_t>(out, config.n_heads);
    write_pod<std::int64_t>(out, config.n_kv_heads);
    write_pod<std::int64_t>(out, config.vocab_size);
    write_pod<std::int64_t>(out, config.ffn_dim);
    write_pod<std::int64_t>(out, config.context_len);
    write_pod<f32>(out, config.rope_theta);
    write_pod<f32>(out, config.norm_eps);
    write_pod<std::int64_t>(out, config.bos_token_id);
    write_pod<std::int64_t>(out, config.eos_token_id);
    write_pod<std::int64_t>(out, config.unk_token_id);
    write_pod<std::uint8_t>(out, config.tie_embeddings ? 1 : 0);
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(config.rope_layout));
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(weight_format));
    write_pod<std::uint8_t>(out, config.has_qkv_bias ? 1 : 0);
    // v5 rope scaling
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(config.rope_scaling.type));
    write_pod<f32>(out, config.rope_scaling.factor);
    write_pod<std::int64_t>(out, config.rope_scaling.original_max_position_embeddings);
    write_pod<f32>(out, config.rope_scaling.beta_fast);
    write_pod<f32>(out, config.rope_scaling.beta_slow);
    write_pod<f32>(out, config.rope_scaling.attention_factor);
    write_pod<f32>(out, config.rope_scaling.mscale);
    write_pod<f32>(out, config.rope_scaling.mscale_all_dim);
    write_pod<std::uint8_t>(out, config.rope_scaling.yarn_truncate ? 1 : 0);
    // v6 longrope factor tables
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(config.rope_scaling.long_factor.size()));
    if (!config.rope_scaling.long_factor.empty()) {
        write_bytes(out, config.rope_scaling.long_factor.data(),
                    config.rope_scaling.long_factor.size() * sizeof(f32));
    }
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(config.rope_scaling.short_factor.size()));
    if (!config.rope_scaling.short_factor.empty()) {
        write_bytes(out, config.rope_scaling.short_factor.data(),
                    config.rope_scaling.short_factor.size() * sizeof(f32));
    }
    // v7 architecture extensions
    write_pod<std::int64_t>(out, config.head_dim_explicit);
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(config.rms_norm_style));
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(config.hidden_act));
    write_pod<f32>(out, config.query_pre_attn_scalar);
    write_pod<f32>(out, config.attn_logit_softcap);
    write_pod<f32>(out, config.final_logit_softcap);
    write_pod<f32>(out, config.embed_scale);
    write_pod<std::int64_t>(out, config.sliding_window);
    write_pod<std::uint8_t>(out, config.has_post_norms ? 1 : 0);
    write_pod<std::int64_t>(out, config.num_experts);
    write_pod<std::int64_t>(out, config.num_experts_per_tok);
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(config.layer_is_sliding.size()));
    if (!config.layer_is_sliding.empty()) {
        write_bytes(out, config.layer_is_sliding.data(), config.layer_is_sliding.size());
    }
}

void write_quant_matrix(std::ostream& out, const QuantMatrix& qm) {
    qm.validate();
    write_pod<std::int64_t>(out, qm.rows);
    write_pod<std::int64_t>(out, qm.cols);
    if (qm.cols > 0) {
        write_bytes(out, qm.scale.data(), static_cast<std::size_t>(qm.cols) * sizeof(f32));
    }
    if (!qm.q.empty()) {
        write_bytes(out, qm.q.data(), qm.q.size() * sizeof(std::int8_t));
    }
}

QuantMatrix read_quant_matrix(std::istream& in) {
    QuantMatrix qm;
    qm.rows = read_pod<std::int64_t>(in);
    qm.cols = read_pod<std::int64_t>(in);
    if (qm.rows < 0 || qm.cols < 0) {
        throw IoError("negative quant matrix dimension");
    }
    qm.scale.resize(static_cast<std::size_t>(qm.cols));
    if (qm.cols > 0) {
        read_bytes(in, qm.scale.data(), static_cast<std::size_t>(qm.cols) * sizeof(f32));
    }
    qm.q.resize(static_cast<std::size_t>(qm.rows * qm.cols));
    if (!qm.q.empty()) {
        read_bytes(in, qm.q.data(), qm.q.size() * sizeof(std::int8_t));
    }
    qm.validate();
    return qm;
}

void write_quant_matrix4(std::ostream& out, const QuantMatrix4& qm) {
    qm.validate();
    write_pod<std::int64_t>(out, qm.rows);
    write_pod<std::int64_t>(out, qm.cols);
    write_pod<std::int64_t>(out, qm.group_size);
    const auto n_scale = static_cast<std::uint64_t>(qm.scale.size());
    write_pod<std::uint64_t>(out, n_scale);
    if (n_scale > 0) {
        write_bytes(out, qm.scale.data(), static_cast<std::size_t>(n_scale) * sizeof(f32));
    }
    const auto n_packed = static_cast<std::uint64_t>(qm.packed.size());
    write_pod<std::uint64_t>(out, n_packed);
    if (n_packed > 0) {
        write_bytes(out, qm.packed.data(), static_cast<std::size_t>(n_packed));
    }
}

QuantMatrix4 read_quant_matrix4(std::istream& in) {
    QuantMatrix4 qm;
    qm.rows = read_pod<std::int64_t>(in);
    qm.cols = read_pod<std::int64_t>(in);
    qm.group_size = read_pod<std::int64_t>(in);
    if (qm.rows < 0 || qm.cols < 0 || qm.group_size <= 0) {
        throw IoError("invalid quant4 matrix header");
    }
    const auto n_scale = read_pod<std::uint64_t>(in);
    qm.scale.resize(static_cast<std::size_t>(n_scale));
    if (n_scale > 0) {
        read_bytes(in, qm.scale.data(), static_cast<std::size_t>(n_scale) * sizeof(f32));
    }
    const auto n_packed = read_pod<std::uint64_t>(in);
    qm.packed.resize(static_cast<std::size_t>(n_packed));
    if (n_packed > 0) {
        read_bytes(in, qm.packed.data(), static_cast<std::size_t>(n_packed));
    }
    qm.validate();
    return qm;
}

struct ConfigHeader {
    ModelConfig config;
    WeightFormat weight_format = WeightFormat::F32;
};

ConfigHeader read_config_fields(std::istream& in, std::uint32_t version) {
    ConfigHeader hdr;
    ModelConfig& config = hdr.config;
    config.dim = read_pod<std::int64_t>(in);
    config.n_layers = read_pod<std::int64_t>(in);
    config.n_heads = read_pod<std::int64_t>(in);
    config.n_kv_heads = read_pod<std::int64_t>(in);
    config.vocab_size = read_pod<std::int64_t>(in);
    config.ffn_dim = read_pod<std::int64_t>(in);
    config.context_len = read_pod<std::int64_t>(in);
    config.rope_theta = read_pod<f32>(in);
    config.norm_eps = read_pod<f32>(in);
    config.bos_token_id = read_pod<std::int64_t>(in);
    config.eos_token_id = read_pod<std::int64_t>(in);
    config.unk_token_id = read_pod<std::int64_t>(in);
    config.tie_embeddings = read_pod<std::uint8_t>(in) != 0;
    if (version >= 2) {
        config.rope_layout = static_cast<RopeLayout>(read_pod<std::uint8_t>(in));
    } else {
        config.rope_layout = RopeLayout::Interleaved;
    }
    if (version >= 3) {
        hdr.weight_format = static_cast<WeightFormat>(read_pod<std::uint8_t>(in));
        if (hdr.weight_format != WeightFormat::F32 && hdr.weight_format != WeightFormat::Int8PerColumn &&
            hdr.weight_format != WeightFormat::Int4Grouped) {
            throw IoError("unsupported weight_format in model file");
        }
    } else {
        hdr.weight_format = WeightFormat::F32;
    }
    if (version >= 4) {
        config.has_qkv_bias = read_pod<std::uint8_t>(in) != 0;
    } else {
        config.has_qkv_bias = false;
    }
    if (version >= 5) {
        config.rope_scaling.type = static_cast<RopeScalingType>(read_pod<std::uint8_t>(in));
        config.rope_scaling.factor = read_pod<f32>(in);
        config.rope_scaling.original_max_position_embeddings = read_pod<std::int64_t>(in);
        config.rope_scaling.beta_fast = read_pod<f32>(in);
        config.rope_scaling.beta_slow = read_pod<f32>(in);
        config.rope_scaling.attention_factor = read_pod<f32>(in);
        config.rope_scaling.mscale = read_pod<f32>(in);
        config.rope_scaling.mscale_all_dim = read_pod<f32>(in);
        config.rope_scaling.yarn_truncate = read_pod<std::uint8_t>(in) != 0;
    }
    if (version >= 6) {
        const auto n_long = read_pod<std::uint32_t>(in);
        config.rope_scaling.long_factor.resize(n_long);
        if (n_long > 0) {
            read_bytes(in, config.rope_scaling.long_factor.data(), n_long * sizeof(f32));
        }
        const auto n_short = read_pod<std::uint32_t>(in);
        config.rope_scaling.short_factor.resize(n_short);
        if (n_short > 0) {
            read_bytes(in, config.rope_scaling.short_factor.data(), n_short * sizeof(f32));
        }
    }
    if (version >= 7) {
        config.head_dim_explicit = read_pod<std::int64_t>(in);
        config.rms_norm_style = static_cast<RmsNormStyle>(read_pod<std::uint8_t>(in));
        config.hidden_act = static_cast<HiddenAct>(read_pod<std::uint8_t>(in));
        config.query_pre_attn_scalar = read_pod<f32>(in);
        config.attn_logit_softcap = read_pod<f32>(in);
        config.final_logit_softcap = read_pod<f32>(in);
        config.embed_scale = read_pod<f32>(in);
        config.sliding_window = read_pod<std::int64_t>(in);
        config.has_post_norms = read_pod<std::uint8_t>(in) != 0;
        config.num_experts = read_pod<std::int64_t>(in);
        config.num_experts_per_tok = read_pod<std::int64_t>(in);
        const auto n_slide = read_pod<std::uint32_t>(in);
        config.layer_is_sliding.resize(n_slide);
        if (n_slide > 0) {
            read_bytes(in, config.layer_is_sliding.data(), n_slide);
        }
    }
    validate_model_config(config);
    return hdr;
}

}  // namespace

void save_model(const std::string& path, const ModelConfig& config, const ModelWeights& weights) {
    validate_model_config(config);
    weights.validate(config);

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw IoError("unable to open model file for write: " + path);
    }
    write_bytes(out, kModelMagic, 4);
    write_pod<std::uint32_t>(out, kModelFormatVersion);
    write_config(out, config, WeightFormat::F32);

    write_tensor(out, weights.tok_embeddings);
    for (const auto& layer : weights.layers) {
        write_tensor(out, layer.attn_norm);
        write_tensor(out, layer.wq);
        write_tensor(out, layer.wk);
        write_tensor(out, layer.wv);
        if (config.has_qkv_bias) {
            write_tensor(out, layer.bq);
            write_tensor(out, layer.bk);
            write_tensor(out, layer.bv);
        }
        write_tensor(out, layer.wo);
        if (config.has_post_norms) {
            write_tensor(out, layer.post_attn_norm);
        }
        write_tensor(out, layer.ffn_norm);
        if (config.num_experts > 0) {
            write_tensor(out, layer.moe_router);
            for (index_t e = 0; e < config.num_experts; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                write_tensor(out, layer.expert_w_gate[ei]);
                write_tensor(out, layer.expert_w_up[ei]);
                write_tensor(out, layer.expert_w_down[ei]);
            }
        } else {
            write_tensor(out, layer.w_gate);
            write_tensor(out, layer.w_up);
            write_tensor(out, layer.w_down);
        }
        if (config.has_post_norms) {
            write_tensor(out, layer.post_ffn_norm);
        }
    }
    write_tensor(out, weights.final_norm);
    if (config.tie_embeddings) {
        write_pod<std::uint8_t>(out, 1);
    } else {
        write_pod<std::uint8_t>(out, 0);
        write_tensor(out, weights.lm_head);
    }
}

void save_model_int8(const std::string& path, const ModelConfig& config, const QuantModelWeights& qweights) {
    validate_model_config(config);
    qweights.validate(config);
    // int8 path stores an explicit lm_head always (even if source was tied).
    if (config.tie_embeddings) {
        throw ValueError("save_model_int8 requires config.tie_embeddings=false (materialize lm_head first)");
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw IoError("unable to open model file for write: " + path);
    }
    write_bytes(out, kModelMagic, 4);
    write_pod<std::uint32_t>(out, kModelFormatVersion);
    write_config(out, config, WeightFormat::Int8PerColumn);

    write_pod<std::uint8_t>(out, qweights.emb_quantized ? 1 : 0);
    if (qweights.emb_quantized) {
        write_quant_matrix(out, qweights.tok_embeddings_q);
    } else {
        write_tensor(out, qweights.tok_embeddings);
    }
    for (const auto& layer : qweights.layers) {
        write_tensor(out, layer.attn_norm);
        write_quant_matrix(out, layer.wq);
        write_quant_matrix(out, layer.wk);
        write_quant_matrix(out, layer.wv);
        if (config.has_qkv_bias) {
            write_tensor(out, layer.bq);
            write_tensor(out, layer.bk);
            write_tensor(out, layer.bv);
        }
        write_quant_matrix(out, layer.wo);
        if (config.has_post_norms) {
            write_tensor(out, layer.post_attn_norm);
        }
        write_tensor(out, layer.ffn_norm);
        if (config.num_experts > 0) {
            write_tensor(out, layer.moe_router);
            for (index_t e = 0; e < config.num_experts; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                write_quant_matrix(out, layer.expert_w_gate[ei]);
                write_quant_matrix(out, layer.expert_w_up[ei]);
                write_quant_matrix(out, layer.expert_w_down[ei]);
            }
        } else {
            write_quant_matrix(out, layer.w_gate);
            write_quant_matrix(out, layer.w_up);
            write_quant_matrix(out, layer.w_down);
        }
        if (config.has_post_norms) {
            write_tensor(out, layer.post_ffn_norm);
        }
    }
    write_tensor(out, qweights.final_norm);
    write_pod<std::uint8_t>(out, 0);  // not tied in payload
    write_quant_matrix(out, qweights.lm_head);
}


void save_model_int4(const std::string& path, const ModelConfig& config, const Quant4ModelWeights& q4weights) {
    validate_model_config(config);
    q4weights.validate(config);
    if (config.tie_embeddings) {
        throw ValueError("save_model_int4 requires config.tie_embeddings=false (materialize lm_head first)");
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw IoError("unable to open model file for write: " + path);
    }
    write_bytes(out, kModelMagic, 4);
    write_pod<std::uint32_t>(out, kModelFormatVersion);
    write_config(out, config, WeightFormat::Int4Grouped);

    write_tensor(out, q4weights.tok_embeddings);
    for (const auto& layer : q4weights.layers) {
        write_tensor(out, layer.attn_norm);
        write_quant_matrix4(out, layer.wq);
        write_quant_matrix4(out, layer.wk);
        write_quant_matrix4(out, layer.wv);
        if (config.has_qkv_bias) {
            write_tensor(out, layer.bq);
            write_tensor(out, layer.bk);
            write_tensor(out, layer.bv);
        }
        write_quant_matrix4(out, layer.wo);
        if (config.has_post_norms) {
            write_tensor(out, layer.post_attn_norm);
        }
        write_tensor(out, layer.ffn_norm);
        if (config.num_experts > 0) {
            write_tensor(out, layer.moe_router);
            for (index_t e = 0; e < config.num_experts; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                write_quant_matrix4(out, layer.expert_w_gate[ei]);
                write_quant_matrix4(out, layer.expert_w_up[ei]);
                write_quant_matrix4(out, layer.expert_w_down[ei]);
            }
        } else {
            write_quant_matrix4(out, layer.w_gate);
            write_quant_matrix4(out, layer.w_up);
            write_quant_matrix4(out, layer.w_down);
        }
        if (config.has_post_norms) {
            write_tensor(out, layer.post_ffn_norm);
        }
    }
    write_tensor(out, q4weights.final_norm);
    write_pod<std::uint8_t>(out, 0);
    write_quant_matrix4(out, q4weights.lm_head);
}

ModelFile load_model(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw IoError("unable to open model file for read: " + path);
    }
    char magic[4];
    read_bytes(in, magic, 4);
    if (std::memcmp(magic, kModelMagic, 4) != 0) {
        throw IoError("invalid model magic");
    }
    const auto version = read_pod<std::uint32_t>(in);
    if (version < 1 || version > kModelFormatVersion) {
        throw IoError("unsupported model format version");
    }

    ModelFile file;
    file.format_version = version;
    const ConfigHeader hdr = read_config_fields(in, version);
    file.config = hdr.config;
    file.weight_format = hdr.weight_format;

    if (file.weight_format == WeightFormat::Int8PerColumn) {
        // v6+: emb quant flag precedes embeddings payload.
        if (version >= 6) {
            file.qweights.emb_quantized = read_pod<std::uint8_t>(in) != 0;
            if (file.qweights.emb_quantized) {
                file.qweights.tok_embeddings_q = read_quant_matrix(in);
            } else {
                file.qweights.tok_embeddings = read_tensor(in);
            }
        } else {
            file.qweights.emb_quantized = false;
            file.qweights.tok_embeddings = read_tensor(in);
        }
        file.qweights.layers.resize(static_cast<std::size_t>(file.config.n_layers));
        for (auto& layer : file.qweights.layers) {
            layer.attn_norm = read_tensor(in);
            layer.wq = read_quant_matrix(in);
            layer.wk = read_quant_matrix(in);
            layer.wv = read_quant_matrix(in);
            if (file.config.has_qkv_bias) {
                layer.bq = read_tensor(in);
                layer.bk = read_tensor(in);
                layer.bv = read_tensor(in);
            }
            layer.wo = read_quant_matrix(in);
            if (file.config.has_post_norms) {
                layer.post_attn_norm = read_tensor(in);
            }
            layer.ffn_norm = read_tensor(in);
            if (file.config.num_experts > 0) {
                layer.moe_router = read_tensor(in);
                layer.expert_w_gate.resize(static_cast<std::size_t>(file.config.num_experts));
                layer.expert_w_up.resize(static_cast<std::size_t>(file.config.num_experts));
                layer.expert_w_down.resize(static_cast<std::size_t>(file.config.num_experts));
                for (index_t e = 0; e < file.config.num_experts; ++e) {
                    const auto ei = static_cast<std::size_t>(e);
                    layer.expert_w_gate[ei] = read_quant_matrix(in);
                    layer.expert_w_up[ei] = read_quant_matrix(in);
                    layer.expert_w_down[ei] = read_quant_matrix(in);
                }
            } else {
                layer.w_gate = read_quant_matrix(in);
                layer.w_up = read_quant_matrix(in);
                layer.w_down = read_quant_matrix(in);
            }
            if (file.config.has_post_norms) {
                layer.post_ffn_norm = read_tensor(in);
            }
        }
        file.qweights.final_norm = read_tensor(in);
        const auto tied = read_pod<std::uint8_t>(in) != 0;
        if (tied) {
            throw IoError("int8 model payload must not use tied embeddings flag");
        }
        file.qweights.lm_head = read_quant_matrix(in);
        file.config.tie_embeddings = false;
        file.qweights.validate(file.config);
        return file;
    }

    if (file.weight_format == WeightFormat::Int4Grouped) {
        file.q4weights.tok_embeddings = read_tensor(in);
        file.q4weights.layers.resize(static_cast<std::size_t>(file.config.n_layers));
        for (auto& layer : file.q4weights.layers) {
            layer.attn_norm = read_tensor(in);
            layer.wq = read_quant_matrix4(in);
            layer.wk = read_quant_matrix4(in);
            layer.wv = read_quant_matrix4(in);
            if (file.config.has_qkv_bias) {
                layer.bq = read_tensor(in);
                layer.bk = read_tensor(in);
                layer.bv = read_tensor(in);
            }
            layer.wo = read_quant_matrix4(in);
            if (file.config.has_post_norms) {
                layer.post_attn_norm = read_tensor(in);
            }
            layer.ffn_norm = read_tensor(in);
            if (file.config.num_experts > 0) {
                layer.moe_router = read_tensor(in);
                layer.expert_w_gate.resize(static_cast<std::size_t>(file.config.num_experts));
                layer.expert_w_up.resize(static_cast<std::size_t>(file.config.num_experts));
                layer.expert_w_down.resize(static_cast<std::size_t>(file.config.num_experts));
                for (index_t e = 0; e < file.config.num_experts; ++e) {
                    const auto ei = static_cast<std::size_t>(e);
                    layer.expert_w_gate[ei] = read_quant_matrix4(in);
                    layer.expert_w_up[ei] = read_quant_matrix4(in);
                    layer.expert_w_down[ei] = read_quant_matrix4(in);
                }
            } else {
                layer.w_gate = read_quant_matrix4(in);
                layer.w_up = read_quant_matrix4(in);
                layer.w_down = read_quant_matrix4(in);
            }
            if (file.config.has_post_norms) {
                layer.post_ffn_norm = read_tensor(in);
            }
        }
        file.q4weights.final_norm = read_tensor(in);
        const auto tied = read_pod<std::uint8_t>(in) != 0;
        if (tied) {
            throw IoError("int4 model payload must not use tied embeddings flag");
        }
        file.q4weights.lm_head = read_quant_matrix4(in);
        file.q4weights.group_size = file.q4weights.lm_head.group_size;
        file.config.tie_embeddings = false;
        file.q4weights.validate(file.config);
        return file;
    }

    file.weights.tok_embeddings = read_tensor(in);
    file.weights.layers.resize(static_cast<std::size_t>(file.config.n_layers));
    for (auto& layer : file.weights.layers) {
        layer.attn_norm = read_tensor(in);
        layer.wq = read_tensor(in);
        layer.wk = read_tensor(in);
        layer.wv = read_tensor(in);
        if (file.config.has_qkv_bias) {
            layer.bq = read_tensor(in);
            layer.bk = read_tensor(in);
            layer.bv = read_tensor(in);
        }
        layer.wo = read_tensor(in);
        if (file.config.has_post_norms) {
            layer.post_attn_norm = read_tensor(in);
        }
        layer.ffn_norm = read_tensor(in);
        if (file.config.num_experts > 0) {
            layer.moe_router = read_tensor(in);
            layer.expert_w_gate.resize(static_cast<std::size_t>(file.config.num_experts));
            layer.expert_w_up.resize(static_cast<std::size_t>(file.config.num_experts));
            layer.expert_w_down.resize(static_cast<std::size_t>(file.config.num_experts));
            for (index_t e = 0; e < file.config.num_experts; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                layer.expert_w_gate[ei] = read_tensor(in);
                layer.expert_w_up[ei] = read_tensor(in);
                layer.expert_w_down[ei] = read_tensor(in);
            }
        } else {
            layer.w_gate = read_tensor(in);
            layer.w_up = read_tensor(in);
            layer.w_down = read_tensor(in);
        }
        if (file.config.has_post_norms) {
            layer.post_ffn_norm = read_tensor(in);
        }
    }
    file.weights.final_norm = read_tensor(in);
    const auto tied = read_pod<std::uint8_t>(in) != 0;
    if (tied != file.config.tie_embeddings) {
        throw IoError("tie_embeddings flag mismatch in model payload");
    }
    if (file.config.tie_embeddings) {
        const index_t vocab = file.config.vocab_size;
        const index_t dim = file.config.dim;
        file.weights.lm_head = Tensor::empty({dim, vocab});
        const Tensor& emb = file.weights.tok_embeddings;
        for (index_t v = 0; v < vocab; ++v) {
            for (index_t d = 0; d < dim; ++d) {
                file.weights.lm_head.at({d, v}) = emb.at({v, d});
            }
        }
    } else {
        file.weights.lm_head = read_tensor(in);
    }
    file.weights.validate(file.config);
    return file;
}

}  // namespace nanollm
