#include "nanollm/generate.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace nanollm {
namespace {

bool is_stop_token(index_t token, index_t eos_token_id, const GenerateConfig& config) {
    if (!config.stop_on_eos) {
        return false;
    }
    if (!config.stop_token_ids.empty()) {
        return std::find(config.stop_token_ids.begin(), config.stop_token_ids.end(), token) !=
               config.stop_token_ids.end();
    }
    return token == eos_token_id;
}

void emit_token(GenerateResult& result, index_t token, const std::function<void(index_t)>& on_token) {
    result.token_ids.push_back(token);
    ++result.generated_tokens;
    if (on_token) {
        on_token(token);
    }
}

// Sample residual p'(x) ∝ max(0, p(x) - q(x)) after rejecting draft token.
index_t sample_residual(Sampler& sampler, const std::vector<f32>& p, const std::vector<f32>& q) {
    if (p.size() != q.size() || p.empty()) {
        throw ValueError("sample_residual: distribution size mismatch");
    }
    std::vector<f32> res(p.size());
    f32 sum = 0.0f;
    for (std::size_t i = 0; i < p.size(); ++i) {
        res[i] = std::max(0.0f, p[i] - q[i]);
        sum += res[i];
    }
    if (!(sum > 1e-12f)) {
        // Numerical edge: fall back to target distribution.
        return sampler.sample_from_probs(p);
    }
    for (f32& v : res) {
        v /= sum;
    }
    return sampler.sample_from_probs(res);
}

std::function<void(index_t)> wrap_stream(
    const Tokenizer& tokenizer,
    const std::function<void(index_t token, const std::string& piece)>& on_token) {
    return [&tokenizer, &on_token](index_t token) {
        if (!on_token) {
            return;
        }
        if (tokenizer.is_special(token)) {
            on_token(token, "");
            return;
        }
        on_token(token, tokenizer.decode({token}, /*skip_special=*/false));
    };
}

}  // namespace

index_t token_lcp_len(const std::vector<index_t>& a, const std::vector<index_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            break;
        }
    }
    return static_cast<index_t>(i);
}

Tensor prefill_prompt_tokens(LlamaModel& model, const std::vector<index_t>& prompt_tokens,
                             bool reset_cache) {
    if (prompt_tokens.empty()) {
        throw ValueError("prompt_tokens must be non-empty");
    }
    const index_t context_len = model.config().context_len;
    const index_t n = static_cast<index_t>(prompt_tokens.size());

    if (reset_cache) {
        // Full prefill: prompt_tokens are positions [0, n).
        if (n > context_len) {
            throw ValueError("prompt exceeds context_len");
        }
        model.reset_cache();
        Tensor last_logits;
        for (index_t pos = 0; pos < n; ++pos) {
            last_logits = model.forward_token(prompt_tokens[static_cast<std::size_t>(pos)], pos);
        }
        return last_logits;
    }

    // Append-only: prompt_tokens are *new* tokens starting at current seq_len.
    const index_t pos0 = model.cache().seq_len();
    if (pos0 + n > context_len) {
        throw ValueError("append prefill exceeds context_len");
    }
    Tensor last_logits;
    for (index_t i = 0; i < n; ++i) {
        last_logits =
            model.forward_token(prompt_tokens[static_cast<std::size_t>(i)], pos0 + i);
    }
    return last_logits;
}

GenerateResult generate_tokens(LlamaModel& model,
                               const std::vector<index_t>& prompt_tokens,
                               index_t eos_token_id,
                               const GenerateConfig& config,
                               const std::function<void(index_t token)>& on_token) {
    if (prompt_tokens.empty()) {
        throw ValueError("prompt_tokens must be non-empty");
    }
    if (config.max_new_tokens < 0) {
        throw ValueError("max_new_tokens must be >= 0");
    }
    const index_t context_len = model.config().context_len;
    const index_t prefix_before = config.reset_cache ? 0 : model.cache().seq_len();
    if (config.reset_cache) {
        if (static_cast<index_t>(prompt_tokens.size()) > context_len) {
            throw ValueError("prompt exceeds context_len");
        }
    } else if (prefix_before + static_cast<index_t>(prompt_tokens.size()) > context_len) {
        throw ValueError("append prompt exceeds context_len");
    }

    Sampler sampler(config.sampler);
    GenerateResult result;
    result.token_ids = prompt_tokens;
    result.prompt_tokens = static_cast<index_t>(prompt_tokens.size());
    result.cache_prefix_tokens = prefix_before;

    Tensor last_logits = prefill_prompt_tokens(model, prompt_tokens, config.reset_cache);

    for (index_t step = 0; step < config.max_new_tokens; ++step) {
        if (model.cache().seq_len() >= context_len) {
            break;
        }
        const index_t next = sampler.sample(last_logits);
        emit_token(result, next, on_token);
        if (is_stop_token(next, eos_token_id, config)) {
            break;
        }
        last_logits = model.forward_token(next, model.cache().seq_len());
    }
    return result;
}

GenerateResult generate_tokens_speculative(LlamaModel& target,
                                           LlamaModel& draft,
                                           const std::vector<index_t>& prompt_tokens,
                                           index_t eos_token_id,
                                           const GenerateConfig& config,
                                           const std::function<void(index_t token)>& on_token) {
    if (prompt_tokens.empty()) {
        throw ValueError("prompt_tokens must be non-empty");
    }
    if (config.max_new_tokens < 0) {
        throw ValueError("max_new_tokens must be >= 0");
    }
    if (target.config().vocab_size != draft.config().vocab_size) {
        throw ValueError("speculative decoding requires matching target/draft vocab_size");
    }
    const index_t gamma = config.speculative_gamma > 0 ? config.speculative_gamma : 4;
    if (gamma <= 0) {
        throw ValueError("speculative_gamma must be positive");
    }
    const index_t context_len = std::min(target.config().context_len, draft.config().context_len);
    if (static_cast<index_t>(prompt_tokens.size()) > context_len) {
        throw ValueError("prompt exceeds context_len");
    }

    target.reset_cache();
    draft.reset_cache();
    Sampler sampler(config.sampler);
    GenerateResult result;
    result.token_ids = prompt_tokens;
    result.prompt_tokens = static_cast<index_t>(prompt_tokens.size());

    Tensor target_logits;
    Tensor draft_logits;
    for (index_t pos = 0; pos < result.prompt_tokens; ++pos) {
        const index_t tok = prompt_tokens[static_cast<std::size_t>(pos)];
        target_logits = target.forward_token(tok, pos);
        draft_logits = draft.forward_token(tok, pos);
    }

    auto resync_draft = [&](index_t base_len, Tensor draft_logits_at_base) {
        // Replay tokens that target has beyond base_len so draft KV/logits match.
        draft.cache().rewind(base_len);
        Tensor dl = std::move(draft_logits_at_base);
        const index_t total = static_cast<index_t>(result.token_ids.size());
        for (index_t i = base_len; i < total; ++i) {
            const index_t tok = result.token_ids[static_cast<std::size_t>(i)];
            if (draft.cache().seq_len() >= context_len) {
                break;
            }
            dl = draft.forward_token(tok, draft.cache().seq_len());
        }
        draft_logits = std::move(dl);
    };

    while (result.generated_tokens < config.max_new_tokens) {
        if (target.cache().seq_len() >= context_len) {
            break;
        }

        const index_t base_len = target.cache().seq_len();
        const Tensor draft_logits_at_base = draft_logits.clone();
        const index_t size_before = static_cast<index_t>(result.token_ids.size());

        // --- Draft proposes up to gamma tokens ---
        std::vector<index_t> draft_tokens;
        std::vector<std::vector<f32>> draft_probs;
        draft_tokens.reserve(static_cast<std::size_t>(gamma));
        draft_probs.reserve(static_cast<std::size_t>(gamma));

        Tensor d_logits = draft_logits;
        const index_t room = context_len - base_len;
        const index_t propose =
            std::min(gamma, std::min(room, config.max_new_tokens - result.generated_tokens));
        for (index_t i = 0; i < propose; ++i) {
            draft_probs.push_back(sampler.probs(d_logits));
            const index_t dtok = sampler.sample_from_probs(draft_probs.back());
            draft_tokens.push_back(dtok);
            ++result.draft_proposed;
            if (is_stop_token(dtok, eos_token_id, config)) {
                break;
            }
            if (draft.cache().seq_len() >= context_len) {
                break;
            }
            d_logits = draft.forward_token(dtok, draft.cache().seq_len());
        }

        if (draft_tokens.empty()) {
            break;
        }

        // --- Target verifies ---
        Tensor t_logits = target_logits;
        index_t accepted = 0;
        bool stopped = false;
        bool rejected = false;

        for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
            if (result.generated_tokens >= config.max_new_tokens ||
                target.cache().seq_len() >= context_len) {
                break;
            }
            const index_t dtok = draft_tokens[i];
            const auto p = sampler.probs(t_logits);
            const auto& q = draft_probs[i];
            const f32 p_x =
                static_cast<std::size_t>(dtok) < p.size() ? p[static_cast<std::size_t>(dtok)] : 0.0f;
            const f32 q_x =
                static_cast<std::size_t>(dtok) < q.size() ? q[static_cast<std::size_t>(dtok)] : 0.0f;

            bool accept = false;
            if (config.sampler.temperature == 0.0f) {
                accept = (Sampler::argmax(t_logits) == dtok);
            } else {
                const f32 a = std::min(1.0f, (q_x > 1e-12f) ? (p_x / q_x) : 0.0f);
                if (a <= 0.0f) {
                    accept = false;
                } else if (a >= 1.0f) {
                    accept = true;
                } else {
                    accept = (sampler.sample_from_probs({1.0f - a, a}) == 1);
                }
            }

            if (accept) {
                emit_token(result, dtok, on_token);
                ++accepted;
                ++result.draft_accepted;
                t_logits = target.forward_token(dtok, target.cache().seq_len());
                if (is_stop_token(dtok, eos_token_id, config)) {
                    stopped = true;
                    break;
                }
            } else {
                index_t alt = 0;
                if (config.sampler.temperature == 0.0f) {
                    alt = Sampler::argmax(t_logits);
                } else {
                    alt = sample_residual(sampler, p, q);
                }
                emit_token(result, alt, on_token);
                rejected = true;
                if (!is_stop_token(alt, eos_token_id, config) &&
                    target.cache().seq_len() < context_len) {
                    t_logits = target.forward_token(alt, target.cache().seq_len());
                } else {
                    stopped = is_stop_token(alt, eos_token_id, config);
                }
                break;
            }
        }

        // Bonus sample when the full draft was accepted (and not stop).
        if (!rejected && !stopped && accepted == static_cast<index_t>(draft_tokens.size()) &&
            result.generated_tokens < config.max_new_tokens &&
            target.cache().seq_len() < context_len) {
            const index_t bonus = sampler.sample(t_logits);
            emit_token(result, bonus, on_token);
            if (!is_stop_token(bonus, eos_token_id, config) &&
                target.cache().seq_len() < context_len) {
                t_logits = target.forward_token(bonus, target.cache().seq_len());
            } else {
                stopped = is_stop_token(bonus, eos_token_id, config);
            }
        }

        target_logits = std::move(t_logits);
        resync_draft(base_len, draft_logits_at_base);
        (void)size_before;

        if (stopped) {
            break;
        }
    }
    return result;
}

GenerateResult generate_text(LlamaModel& model,
                             const Tokenizer& tokenizer,
                             const std::string& prompt,
                             const GenerateConfig& config,
                             const std::function<void(index_t token, const std::string& piece)>& on_token) {
    if (tokenizer.vocab_size() != model.config().vocab_size) {
        throw ValueError("tokenizer vocab_size must match model vocab_size");
    }
    const auto prompt_tokens = tokenizer.encode(prompt, config.add_bos, /*add_eos=*/false);
    auto result = generate_tokens(model, prompt_tokens, tokenizer.eos_id(), config,
                                  wrap_stream(tokenizer, on_token));
    result.text = tokenizer.decode(result.token_ids, /*skip_special=*/true);
    return result;
}

GenerateResult generate_text_speculative(
    LlamaModel& target, LlamaModel& draft, const Tokenizer& tokenizer, const std::string& prompt,
    const GenerateConfig& config,
    const std::function<void(index_t token, const std::string& piece)>& on_token) {
    if (tokenizer.vocab_size() != target.config().vocab_size) {
        throw ValueError("tokenizer vocab_size must match model vocab_size");
    }
    const auto prompt_tokens = tokenizer.encode(prompt, config.add_bos, /*add_eos=*/false);
    auto result = generate_tokens_speculative(target, draft, prompt_tokens, tokenizer.eos_id(), config,
                                              wrap_stream(tokenizer, on_token));
    result.text = tokenizer.decode(result.token_ids, /*skip_special=*/true);
    return result;
}

std::string decode_generated_text(const Tokenizer& tokenizer, const GenerateResult& result) {
    if (result.generated_tokens <= 0 ||
        result.prompt_tokens < 0 ||
        static_cast<std::size_t>(result.prompt_tokens) > result.token_ids.size()) {
        return {};
    }
    const auto begin = result.token_ids.begin() + static_cast<std::ptrdiff_t>(result.prompt_tokens);
    std::vector<index_t> gen(begin, result.token_ids.end());
    // Drop trailing specials (eos / im_end) so history stays clean for the next turn.
    while (!gen.empty() && tokenizer.is_special(gen.back())) {
        gen.pop_back();
    }
    if (gen.empty()) {
        return {};
    }
    return tokenizer.decode(gen, /*skip_special=*/true);
}

}  // namespace nanollm
