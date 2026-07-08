#pragma once

#include "nanollm/model.hpp"
#include "nanollm/sampler.hpp"
#include "nanollm/tokenizer.hpp"

#include <functional>
#include <string>
#include <vector>

namespace nanollm {

struct GenerateConfig {
    index_t max_new_tokens = 32;
    bool add_bos = true;
    bool stop_on_eos = true;
    std::vector<index_t> stop_token_ids;  // empty => use eos_token_id only
    SamplerConfig sampler;
    // Speculative decoding: draft proposes up to `speculative_gamma` tokens per step.
    // 0 disables (standard autoregressive decode).
    index_t speculative_gamma = 0;
    // If true (default), reset KV before prefill. If false, append-prefill at cache.seq_len()
    // (true multi-turn KV: pass only *new* tokens for this turn).
    bool reset_cache = true;
};

struct GenerateResult {
    std::vector<index_t> token_ids;  // this-call prompt tokens + generated
    std::string text;
    index_t prompt_tokens = 0;       // prefill tokens this call
    index_t generated_tokens = 0;
    // Speculative stats (0 when not used).
    index_t draft_proposed = 0;
    index_t draft_accepted = 0;
    // Multi-turn KV: positions prefilled from existing cache (skipped recompute).
    index_t cache_prefix_tokens = 0;
};

// Longest common prefix length of two token sequences.
index_t token_lcp_len(const std::vector<index_t>& a, const std::vector<index_t>& b);

// Align model KV to `prompt_tokens`: rewind if needed, prefill only the suffix past seq_len.
// On return, cache.seq_len() == prompt_tokens.size() and last_logits is after the last prompt token.
// Returns logits after prefill (clone).
Tensor prefill_prompt_tokens(LlamaModel& model, const std::vector<index_t>& prompt_tokens,
                             bool reset_cache);

// Autoregressive generation from a text prompt.
GenerateResult generate_text(LlamaModel& model,
                             const Tokenizer& tokenizer,
                             const std::string& prompt,
                             const GenerateConfig& config = {},
                             const std::function<void(index_t token, const std::string& piece)>& on_token = {});

// Speculative decoding: draft model proposes tokens; target verifies (Leviathan et al.).
// Requires matching vocab sizes. Draft should be cheaper (smaller) for speedups.
GenerateResult generate_text_speculative(LlamaModel& target,
                                         LlamaModel& draft,
                                         const Tokenizer& tokenizer,
                                         const std::string& prompt,
                                         const GenerateConfig& config = {},
                                         const std::function<void(index_t token, const std::string& piece)>& on_token = {});

// Prefill prompt tokens then sample up to max_new_tokens.
GenerateResult generate_tokens(LlamaModel& model,
                               const std::vector<index_t>& prompt_tokens,
                               index_t eos_token_id,
                               const GenerateConfig& config = {},
                               const std::function<void(index_t token)>& on_token = {});

GenerateResult generate_tokens_speculative(LlamaModel& target,
                                           LlamaModel& draft,
                                           const std::vector<index_t>& prompt_tokens,
                                           index_t eos_token_id,
                                           const GenerateConfig& config = {},
                                           const std::function<void(index_t token)>& on_token = {});

// Decode only newly sampled tokens (after prompt_tokens) for multi-turn history / display.
std::string decode_generated_text(const Tokenizer& tokenizer, const GenerateResult& result);

}  // namespace nanollm
