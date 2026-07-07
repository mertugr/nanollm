#include "nanollm/model_io.hpp"

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace nanollm {
namespace {

void write_bytes(std::ostream& out, const void* data, std::size_t n) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!out) {
        throw IoError("failed writing model file");
    }
}

template <typename T>
void write_pod(std::ostream& out, const T& value) {
    write_bytes(out, &value, sizeof(T));
}

void read_bytes(std::istream& in, void* data, std::size_t n) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(n));
    if (!in || static_cast<std::size_t>(in.gcount()) != n) {
        throw IoError("failed reading model file");
    }
}

template <typename T>
T read_pod(std::istream& in) {
    T value{};
    read_bytes(in, &value, sizeof(T));
    return value;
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

void write_config(std::ostream& out, const ModelConfig& config) {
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
}

ModelConfig read_config_fields(std::istream& in, std::uint32_t version) {
    ModelConfig config;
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
    validate_model_config(config);
    return config;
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
    write_config(out, config);

    write_tensor(out, weights.tok_embeddings);
    for (const auto& layer : weights.layers) {
        write_tensor(out, layer.attn_norm);
        write_tensor(out, layer.wq);
        write_tensor(out, layer.wk);
        write_tensor(out, layer.wv);
        write_tensor(out, layer.wo);
        write_tensor(out, layer.ffn_norm);
        write_tensor(out, layer.w_gate);
        write_tensor(out, layer.w_up);
        write_tensor(out, layer.w_down);
    }
    write_tensor(out, weights.final_norm);
    if (config.tie_embeddings) {
        write_pod<std::uint8_t>(out, 1);
    } else {
        write_pod<std::uint8_t>(out, 0);
        write_tensor(out, weights.lm_head);
    }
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
    file.config = read_config_fields(in, version);
    file.weights.tok_embeddings = read_tensor(in);
    file.weights.layers.resize(static_cast<std::size_t>(file.config.n_layers));
    for (auto& layer : file.weights.layers) {
        layer.attn_norm = read_tensor(in);
        layer.wq = read_tensor(in);
        layer.wk = read_tensor(in);
        layer.wv = read_tensor(in);
        layer.wo = read_tensor(in);
        layer.ffn_norm = read_tensor(in);
        layer.w_gate = read_tensor(in);
        layer.w_up = read_tensor(in);
        layer.w_down = read_tensor(in);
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
