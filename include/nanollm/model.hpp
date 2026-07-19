#pragma once

#include "nanollm/kv_cache.hpp"
#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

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

// Growable scratch for batch prefill / multi-seq decode (T or B rows).
struct BatchScratch {
    index_t capacity = 0;
    index_t logits_capacity = 0;
    Tensor x;          // [T, dim]
    Tensor x_norm;     // [T, dim]
    Tensor q;          // [T, n_heads * head_dim]
    Tensor k;          // [T, n_kv_heads * head_dim]
    Tensor v;          // [T, n_kv_heads * head_dim]
    Tensor attn_heads; // [T, n_heads * head_dim]
    Tensor attn_vec;   // [T, dim]
    Tensor attn_out;   // [T, dim]
    Tensor gate;       // [T, ffn_dim]
    Tensor up;         // [T, ffn_dim]
    Tensor hidden;     // [T, ffn_dim]
    Tensor ffn_out;    // [T, dim]
    Tensor logits;     // [B, vocab] — decode_batch only; sized to the (small) batch,
                       // never to the prefill token count ([T, vocab] would be GBs).

    void ensure(const ModelConfig& config, index_t rows);
    void ensure_logits(const ModelConfig& config, index_t rows);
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

    // Batch prefill: process tokens[0..T) at positions [start_pos, start_pos+T) with
    // fused causal attention (O(T^2) once per layer, not T sequential decode steps).
    // Requires start_pos == cache.seq_len(). Returns last-token logits [vocab].
    Tensor forward_tokens(const std::vector<index_t>& tokens, index_t start_pos = 0);

    // Same as forward_tokens but writes into an external KV cache (multi-seq servers).
    Tensor forward_tokens(KVCache& cache, const std::vector<index_t>& tokens, index_t start_pos);

    // Single-token decode into an external cache (multi-seq servers).
    Tensor forward_token(KVCache& cache, index_t token_id, index_t pos);

    // Same as above but uses caller-owned scratch (thread-safe when each thread has its own).
    Tensor forward_token(KVCache& cache, index_t token_id, index_t pos, ForwardScratch& scratch);

    // Multi-seq decode step: one new token per active sequence.
    // seq_ids[i] selects which sequence; tokens[i] is the new token id; each sequence's
    // cache.seq_len() is the position. Returns logits [B, vocab].
    // Sequences are independent (no duplicate seq_ids) and may be processed in parallel
    // across threads when NANOLLM_NUM_THREADS > 1 and B > 1.
    Tensor forward_decode_batch(std::vector<KVCache*>& caches,
                                const std::vector<index_t>& seq_ids,
                                const std::vector<index_t>& tokens);

    BatchScratch& batch_scratch() { return batch_scratch_; }

private:
    void ensure_cache_ready(index_t pos);
    void ensure_cache_ready(const KVCache& cache, index_t pos);

    ModelConfig config_;
    ModelWeightKind kind_ = ModelWeightKind::F32;
    ModelWeights weights_;
    QuantModelWeights qweights_;
    Quant4ModelWeights q4weights_;
    KVCache cache_;
    ForwardScratch scratch_;
    BatchScratch batch_scratch_;
};

// Multi-sequence serving helper: shared weights, independent KV caches per sequence.
class MultiSeqSession {
public:
    MultiSeqSession(LlamaModel& model, index_t n_seqs);

    index_t n_seqs() const { return static_cast<index_t>(caches_.size()); }
    KVCache& cache(index_t seq_id);
    const KVCache& cache(index_t seq_id) const;
    void reset(index_t seq_id);
    void reset_all();

    // Batch-prefill one sequence (fused attention). Returns last-token logits [vocab].
    Tensor prefill(index_t seq_id, const std::vector<index_t>& tokens, bool reset = true);

    // Decode one new token for each listed sequence. Returns [B, vocab] logits.
    Tensor decode_batch(const std::vector<index_t>& seq_ids, const std::vector<index_t>& tokens);

private:
    void validate_seq(index_t seq_id) const;

    LlamaModel* model_ = nullptr;
    std::vector<KVCache> caches_;
};

}  // namespace nanollm
