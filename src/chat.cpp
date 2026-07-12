#include "nanollm/chat.hpp"

#include "nanollm/types.hpp"

namespace nanollm {
namespace {

void require_roles(const std::vector<ChatMessage>& messages) {
    if (messages.empty()) {
        throw ValueError("chat messages must be non-empty");
    }
    for (const auto& m : messages) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant") {
            throw ValueError("unsupported chat role: " + m.role);
        }
    }
}

}  // namespace

std::string format_chat(const std::string& family, const std::vector<ChatMessage>& messages) {
    require_roles(messages);
    if (family == "raw") {
        std::string out;
        for (const auto& m : messages) {
            out += m.content;
            if (&m != &messages.back()) {
                out.push_back('\n');
            }
        }
        return out;
    }

    if (family == "llama3") {
        std::string out = "<|begin_of_text|>";
        for (const auto& m : messages) {
            out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n";
            out += m.content;
            out += "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }

    if (family == "tinyllama") {
        std::string system;
        std::string out;
        for (const auto& m : messages) {
            if (m.role == "system") {
                if (!system.empty()) system.push_back('\n');
                system += m.content;
            }
        }
        out += "<|system|>\n" + system + "</s>\n";
        for (const auto& m : messages) {
            if (m.role == "user") {
                out += "<|user|>\n" + m.content + "</s>\n";
            } else if (m.role == "assistant") {
                out += "<|assistant|>\n" + m.content + "</s>\n";
            }
        }
        out += "<|assistant|>\n";
        return out;
    }

    if (family == "chatml") {
        std::string out;
        for (const auto& m : messages) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        return out;
    }

    if (family == "hf_jinja") {
        throw ValueError(
            "chat family hf_jinja requires rendering via tools/hf_render_chat.py "
            "(C++ cannot evaluate the HF jinja template). "
            "Example: python3 tools/hf_render_chat.py --meta model.meta.json "
            "--user '...' | ./build/nanollm generate --model ... --tokenizer ... --prompt-file - "
            "or pass a pre-rendered --prompt / --prompt-file. "
            "Approximate families: llama3|tinyllama|chatml|raw (use --allow-approx-chat for instruct models).");
    }

    throw ValueError("unknown chat family: " + family);
}

std::string format_chat_system_prefix(const std::string& family, const std::string& system) {
    if (system.empty()) {
        if (family == "llama3") {
            return "<|begin_of_text|>";
        }
        // Match format_chat("tinyllama"): always emits an empty system block.
        if (family == "tinyllama") {
            return "<|system|>\n</s>\n";
        }
        return {};
    }
    if (family == "raw") {
        return system + "\n";
    }
    if (family == "llama3") {
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + system +
               "<|eot_id|>";
    }
    if (family == "tinyllama") {
        return "<|system|>\n" + system + "</s>\n";
    }
    if (family == "chatml") {
        return "<|im_start|>system\n" + system + "<|im_end|>\n";
    }
    if (family == "hf_jinja") {
        throw ValueError("hf_jinja does not support incremental chat helpers");
    }
    throw ValueError("unknown chat family: " + family);
}

std::string format_chat_user_turn(const std::string& family, const std::string& user) {
    if (family == "raw") {
        return user;
    }
    if (family == "llama3") {
        return "<|start_header_id|>user<|end_header_id|>\n\n" + user +
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    if (family == "tinyllama") {
        return "<|user|>\n" + user + "</s>\n<|assistant|>\n";
    }
    if (family == "chatml") {
        return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
    }
    if (family == "hf_jinja") {
        throw ValueError("hf_jinja does not support incremental chat helpers");
    }
    throw ValueError("unknown chat family: " + family);
}

std::string format_chat_assistant_close(const std::string& family) {
    if (family == "raw") {
        return "\n";
    }
    if (family == "llama3") {
        return "<|eot_id|>";
    }
    if (family == "tinyllama") {
        return "</s>\n";
    }
    if (family == "chatml") {
        return "<|im_end|>\n";
    }
    if (family == "hf_jinja") {
        throw ValueError("hf_jinja does not support incremental chat helpers");
    }
    throw ValueError("unknown chat family: " + family);
}

}  // namespace nanollm