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

// Incremental multi-turn KV helpers: emit only the *new* text span to append this turn
// (avoids re-encoding prior turns so KV can stay warm).
// - format_chat_system_prefix: optional leading system block (first turn only; llama3 includes BOS).
// - format_chat_user_turn: one user message + open assistant header for generation.
// - format_chat_assistant_close: close previous assistant before the next user (if gen did not stop on eot).
std::string format_chat_system_prefix(const std::string& family, const std::string& system);
std::string format_chat_user_turn(const std::string& family, const std::string& user);
std::string format_chat_assistant_close(const std::string& family);

}  // namespace nanollm