#pragma once

#include <string>
#include <utility>
#include <vector>

namespace nanollm {

struct ChatMessage {
    std::string role;  // system | user | assistant
    std::string content;
};

// Format chat messages for known families: raw, llama3, tinyllama, chatml.
// Unknown families throw ValueError. Supports multi-turn history (user/assistant pairs).
std::string format_chat(const std::string& family, const std::vector<ChatMessage>& messages);

}  // namespace nanollm
