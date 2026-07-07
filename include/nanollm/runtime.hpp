#pragma once

#include "nanollm/generate.hpp"
#include "nanollm/meta.hpp"
#include "nanollm/model.hpp"
#include "nanollm/tokenizer.hpp"
#include "nanollm/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nanollm {

// Single resolved runtime view so ModelConfig / ModelMeta / CLI do not silently disagree (C-9).
struct RuntimeOptions {
    bool add_bos = true;
    std::string chat_family = "raw";
    std::vector<index_t> stop_token_ids;
    bool has_chat_template = false;
    std::string source;
    std::string tokenizer_backend;
    // When true, C++ approximate chat formatters may be used despite an HF template.
    bool allow_approx_chat = false;
};

// Apply CLI overrides on top of meta defaults; fill stop ids from tokenizer if empty.
inline RuntimeOptions resolve_runtime(const ModelMeta& meta,
                                      const Tokenizer& tokenizer,
                                      bool cli_no_bos,
                                      bool cli_bos,
                                      const std::string& cli_chat_family,
                                      const std::vector<index_t>& cli_extra_stops,
                                      bool allow_approx_chat) {
    RuntimeOptions opt;
    opt.source = meta.source;
    opt.tokenizer_backend = meta.tokenizer_backend;
    opt.has_chat_template = meta.has_chat_template;
    opt.allow_approx_chat = allow_approx_chat;
    opt.chat_family = cli_chat_family.empty() ? meta.chat_family : cli_chat_family;
    if (cli_no_bos) opt.add_bos = false;
    else if (cli_bos) opt.add_bos = true;
    else opt.add_bos = meta.add_bos;

    opt.stop_token_ids = meta.stop_token_ids;
    if (opt.stop_token_ids.empty()) {
        opt.stop_token_ids.push_back(tokenizer.eos_id());
    }
    for (auto id : cli_extra_stops) {
        opt.stop_token_ids.push_back(id);
    }
    return opt;
}

inline void apply_runtime_to_generate(const RuntimeOptions& opt, GenerateConfig& cfg) {
    cfg.add_bos = opt.add_bos;
    cfg.stop_token_ids = opt.stop_token_ids;
}

// Fail closed when sidecar policy disagrees with loaded artifacts (C-4).
inline void check_artifact_consistency(const ModelConfig& config,
                                       std::uint32_t model_format_version,
                                       const Tokenizer& tokenizer,
                                       std::uint32_t tokenizer_format_version,
                                       const ModelMeta& meta) {
    if (meta.source == "huggingface") {
        if (model_format_version < 2) {
            throw ValueError(
                "HF-sourced model requires .nanollm format v2+ with explicit rope_layout; "
                "re-export required (python3 tools/export_checkpoint.py --hf ...)");
        }
        if (config.rope_layout != RopeLayout::Half && meta.tokenizer_backend.find("gpt2") != std::string::npos) {
            throw ValueError(
                "HF GPT-2-byte models require rope_layout=Half; re-export required");
        }
        if (tokenizer_format_version < 3) {
            throw ValueError(
                "HF-sourced tokenizer requires .nllmtok format v3+ with explicit backend; "
                "re-export required");
        }
    }
    if (meta.vocab_size > 0 && meta.vocab_size != tokenizer.vocab_size()) {
        throw ValueError("meta vocab_size does not match tokenizer vocab_size; re-export required");
    }
    if (meta.vocab_size > 0 && meta.vocab_size != config.vocab_size) {
        throw ValueError("meta vocab_size does not match model vocab_size; re-export required");
    }
    (void)tokenizer;
}

}  // namespace nanollm
