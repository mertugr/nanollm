#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <vector>

namespace nanollm {

// Per-layer key/value cache for autoregressive decode.
// Storage layout per layer: [max_seq_len, n_kv_heads, head_dim], row-major.
//
// Invariant: seq_len() is the number of valid timesteps already committed.
// A decode step at position `pos` must use pos == seq_len(), write K/V at `pos`,
// attend over [0, pos] inclusive, then commit() to set seq_len = pos + 1.
class KVCache {
public:
    KVCache() = default;
    KVCache(const ModelConfig& config, index_t max_seq_len);

    void reset();
    void resize(const ModelConfig& config, index_t max_seq_len);

    const ModelConfig& config() const { return config_; }
    index_t max_seq_len() const { return max_seq_len_; }
    index_t seq_len() const { return seq_len_; }
    index_t n_layers() const { return static_cast<index_t>(k_.size()); }

    // Write K/V for one layer at absolute position `pos`.
    // k_token/v_token shape: [n_kv_heads, head_dim], contiguous.
    void write(index_t layer, index_t pos, const Tensor& k_token, const Tensor& v_token);

    // Write T consecutive positions starting at pos_start.
    // k_tokens/v_tokens shape: [T, n_kv_heads, head_dim], contiguous.
    // Requires pos_start == seq_len() (append-only, matching single-token write rules).
    void write_range(index_t layer, index_t pos_start, const Tensor& k_tokens, const Tensor& v_tokens);

    // View of committed prefix plus the in-flight position when pos == seq_len_.
    // Returns shape [pos + 1, n_kv_heads, head_dim].
    Tensor k_upto(index_t layer, index_t pos) const;
    Tensor v_upto(index_t layer, index_t pos) const;

    // View of positions [start, end) (end exclusive). Shape [end-start, n_kv_heads, head_dim].
    Tensor k_slice(index_t layer, index_t start, index_t end) const;
    Tensor v_slice(index_t layer, index_t start, index_t end) const;

    // Commit a finished decode step: requires pos == seq_len().
    void commit(index_t pos);

    // Commit T positions starting at pos_start (batch prefill).
    // Requires pos_start == seq_len(); sets seq_len = pos_start + count.
    void commit_range(index_t pos_start, index_t count);

    // Truncate committed length (speculative decoding reject path).
    // Requires 0 <= new_seq_len <= seq_len(). Does not zero storage.
    void rewind(index_t new_seq_len);

    const Tensor& k_storage(index_t layer) const;
    const Tensor& v_storage(index_t layer) const;

private:
    void validate_layer(index_t layer) const;
    void validate_token(const Tensor& token, const char* name) const;
    void validate_pos(index_t pos) const;

    ModelConfig config_{};
    index_t max_seq_len_ = 0;
    index_t seq_len_ = 0;
    std::vector<Tensor> k_;
    std::vector<Tensor> v_;
};

}  // namespace nanollm
