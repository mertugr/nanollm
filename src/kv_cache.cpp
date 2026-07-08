#include "nanollm/kv_cache.hpp"

#include <cstring>
#include <string>

namespace nanollm {

KVCache::KVCache(const ModelConfig& config, index_t max_seq_len) { resize(config, max_seq_len); }

void KVCache::reset() { seq_len_ = 0; }

void KVCache::resize(const ModelConfig& config, index_t max_seq_len) {
    validate_model_config(config);
    if (max_seq_len <= 0) {
        throw ValueError("KVCache max_seq_len must be positive");
    }
    if (config.context_len > 0 && max_seq_len > config.context_len) {
        throw ValueError("KVCache max_seq_len exceeds model context_len");
    }

    config_ = config;
    max_seq_len_ = max_seq_len;
    seq_len_ = 0;

    const index_t head_dim = config.head_dim();
    k_.clear();
    v_.clear();
    k_.reserve(static_cast<std::size_t>(config.n_layers));
    v_.reserve(static_cast<std::size_t>(config.n_layers));
    for (index_t layer = 0; layer < config.n_layers; ++layer) {
        k_.push_back(Tensor::zeros({max_seq_len, config.n_kv_heads, head_dim}));
        v_.push_back(Tensor::zeros({max_seq_len, config.n_kv_heads, head_dim}));
    }
}

void KVCache::validate_layer(index_t layer) const {
    if (layer < 0 || layer >= static_cast<index_t>(k_.size())) {
        throw IndexError("KVCache layer out of range");
    }
}

void KVCache::validate_pos(index_t pos) const {
    if (pos < 0 || pos >= max_seq_len_) {
        throw IndexError("KVCache position out of range");
    }
}

void KVCache::validate_token(const Tensor& token, const char* name) const {
    const index_t head_dim = config_.head_dim();
    if (token.ndim() != 2 || token.size(0) != config_.n_kv_heads || token.size(1) != head_dim) {
        throw ShapeError(std::string(name) + " must have shape [n_kv_heads, head_dim], got " +
                         token.shape().to_string());
    }
    if (!token.is_contiguous()) {
        throw ValueError(std::string(name) + " must be contiguous");
    }
}

void KVCache::write(index_t layer, index_t pos, const Tensor& k_token, const Tensor& v_token) {
    validate_layer(layer);
    validate_pos(pos);
    validate_token(k_token, "k_token");
    validate_token(v_token, "v_token");
    if (pos > seq_len_) {
        throw ValueError("KVCache write position must be <= seq_len (got pos=" +
                         std::to_string(pos) + ", seq_len=" + std::to_string(seq_len_) + ")");
    }

    const index_t head_dim = config_.head_dim();
    const index_t row_elems = config_.n_kv_heads * head_dim;
    const index_t offset = pos * row_elems;
    std::memcpy(k_[static_cast<std::size_t>(layer)].data() + offset, k_token.data(),
                static_cast<std::size_t>(row_elems) * sizeof(f32));
    std::memcpy(v_[static_cast<std::size_t>(layer)].data() + offset, v_token.data(),
                static_cast<std::size_t>(row_elems) * sizeof(f32));
}

void KVCache::write_range(index_t layer, index_t pos_start, const Tensor& k_tokens,
                          const Tensor& v_tokens) {
    validate_layer(layer);
    if (pos_start != seq_len_) {
        throw ValueError("KVCache::write_range requires pos_start == seq_len (got pos_start=" +
                         std::to_string(pos_start) + ", seq_len=" + std::to_string(seq_len_) + ")");
    }
    if (k_tokens.ndim() != 3 || v_tokens.ndim() != 3) {
        throw ShapeError("write_range k/v must be rank-3 [T, n_kv_heads, head_dim]");
    }
    const index_t T = k_tokens.size(0);
    const index_t head_dim = config_.head_dim();
    if (k_tokens.size(1) != config_.n_kv_heads || k_tokens.size(2) != head_dim ||
        v_tokens.size(0) != T || v_tokens.size(1) != config_.n_kv_heads ||
        v_tokens.size(2) != head_dim) {
        throw ShapeError("write_range k/v shape must be [T, n_kv_heads, head_dim]");
    }
    if (!k_tokens.is_contiguous() || !v_tokens.is_contiguous()) {
        throw ValueError("write_range k/v must be contiguous");
    }
    if (T < 0) {
        throw ValueError("write_range T must be non-negative");
    }
    if (T == 0) {
        return;
    }
    if (pos_start + T > max_seq_len_) {
        throw IndexError("write_range exceeds max_seq_len");
    }

    const index_t row_elems = config_.n_kv_heads * head_dim;
    const index_t offset = pos_start * row_elems;
    const std::size_t nbytes =
        static_cast<std::size_t>(T * row_elems) * sizeof(f32);
    std::memcpy(k_[static_cast<std::size_t>(layer)].data() + offset, k_tokens.data(), nbytes);
    std::memcpy(v_[static_cast<std::size_t>(layer)].data() + offset, v_tokens.data(), nbytes);
}

Tensor KVCache::k_upto(index_t layer, index_t pos) const {
    validate_layer(layer);
    validate_pos(pos);
    return k_[static_cast<std::size_t>(layer)].slice(0, 0, pos + 1);
}

Tensor KVCache::v_upto(index_t layer, index_t pos) const {
    validate_layer(layer);
    validate_pos(pos);
    return v_[static_cast<std::size_t>(layer)].slice(0, 0, pos + 1);
}

Tensor KVCache::k_slice(index_t layer, index_t start, index_t end) const {
    validate_layer(layer);
    if (start < 0 || end < start || end > max_seq_len_) {
        throw IndexError("KVCache::k_slice range out of bounds");
    }
    return k_[static_cast<std::size_t>(layer)].slice(0, start, end);
}

Tensor KVCache::v_slice(index_t layer, index_t start, index_t end) const {
    validate_layer(layer);
    if (start < 0 || end < start || end > max_seq_len_) {
        throw IndexError("KVCache::v_slice range out of bounds");
    }
    return v_[static_cast<std::size_t>(layer)].slice(0, start, end);
}

void KVCache::commit(index_t pos) {
    validate_pos(pos);
    if (pos != seq_len_) {
        throw ValueError("KVCache::commit requires pos == seq_len (got pos=" + std::to_string(pos) +
                         ", seq_len=" + std::to_string(seq_len_) + ")");
    }
    ++seq_len_;
}

void KVCache::commit_range(index_t pos_start, index_t count) {
    if (count < 0) {
        throw ValueError("KVCache::commit_range count must be non-negative");
    }
    if (pos_start != seq_len_) {
        throw ValueError("KVCache::commit_range requires pos_start == seq_len (got pos_start=" +
                         std::to_string(pos_start) + ", seq_len=" + std::to_string(seq_len_) + ")");
    }
    if (count == 0) {
        return;
    }
    if (pos_start + count > max_seq_len_) {
        throw IndexError("KVCache::commit_range exceeds max_seq_len");
    }
    seq_len_ = pos_start + count;
}

void KVCache::rewind(index_t new_seq_len) {
    if (new_seq_len < 0 || new_seq_len > seq_len_) {
        throw ValueError("KVCache::rewind requires 0 <= new_seq_len <= seq_len (got " +
                         std::to_string(new_seq_len) + ", seq_len=" + std::to_string(seq_len_) + ")");
    }
    seq_len_ = new_seq_len;
}

const Tensor& KVCache::k_storage(index_t layer) const {
    validate_layer(layer);
    return k_[static_cast<std::size_t>(layer)];
}

const Tensor& KVCache::v_storage(index_t layer) const {
    validate_layer(layer);
    return v_[static_cast<std::size_t>(layer)];
}

}  // namespace nanollm
