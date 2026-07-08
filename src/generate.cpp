#include "nanollm/generate.hpp"

#include <algorithm>
#include <unordered_set>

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

}  // namespace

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
    if (static_cast<index_t>(prompt_tokens.size()) > context_len) {
        throw ValueError("prompt exceeds context_len");
    }

    model.reset_cache();
    Sampler sampler(config.sampler);
    GenerateResult result;
    result.token_ids = prompt_tokens;
    result.prompt_tokens = static_cast<index_t>(prompt_tokens.size());

    Tensor last_logits;
    for (index_t pos = 0; pos < result.prompt_tokens; ++pos) {
        last_logits = model.forward_token(prompt_tokens[static_cast<std::size_t>(pos)], pos);
    }

    for (index_t step = 0; step < config.max_new_tokens; ++step) {
        if (model.cache().seq_len() >= context_len) {
            break;
        }
        const index_t next = sampler.sample(last_logits);
        result.token_ids.push_back(next);
        ++result.generated_tokens;
        if (on_token) {
            on_token(next);
        }
        if (is_stop_token(next, eos_token_id, config)) {
            break;
        }
        last_logits = model.forward_token(next, model.cache().seq_len());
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
    auto result = generate_tokens(
        model,
        prompt_tokens,
        tokenizer.eos_id(),
        config,
        [&](index_t token) {
            if (!on_token) {
                return;
            }
            // Do not stream control tokens (e.g. <|im_end|>); final text also skips them.
            if (tokenizer.is_special(token)) {
                on_token(token, "");
                return;
            }
            on_token(token, tokenizer.decode({token}, /*skip_special=*/false));
        });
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
