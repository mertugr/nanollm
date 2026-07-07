#pragma once

#include "nanollm/types.hpp"

#include <string>
#include <vector>

namespace nanollm {

struct ModelMeta {
    std::string source;
    std::string model_id;
    std::string arch;
    std::string chat_family = "raw";
    std::string tokenizer_backend;
    bool add_bos = true;
    bool add_dummy_prefix = false;
    index_t vocab_size = 0;
    index_t bos_token_id = 1;
    index_t eos_token_id = 2;
    index_t unk_token_id = 0;
    std::vector<index_t> stop_token_ids;
    bool has_chat_template = false;
    std::string chat_template_path;
    std::string rope_layout;  // "interleaved" | "half" (sidecar policy for C-4)
    std::string default_system;  // optional instruct default system prompt
    std::vector<index_t> special_token_ids;
};

// Loads the simple line-oriented sidecar written next to .meta.json as .meta.txt.
ModelMeta load_meta_txt(const std::string& path);

// Resolve default sidecar path: model.nanollm -> model.meta.txt
std::string default_meta_txt_path(const std::string& model_path);

}  // namespace nanollm
