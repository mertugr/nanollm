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

}  // namespace nanollm
