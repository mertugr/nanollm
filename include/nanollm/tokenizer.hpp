#pragma once

#include "nanollm/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanollm {

inline constexpr char kTokenizerMagic[4] = {'N', 'T', 'O', 'K'};
inline constexpr std::uint32_t kTokenizerFormatVersion = 1;

// Minimal GPT-2-style BPE with explicit vocab strings and ordered merge rules.
// Byte fallback: unknown UTF-8 bytes map through <0xHH> tokens when present,
// otherwise unk_token_id is used.
class Tokenizer {
public:
    Tokenizer() = default;

    static Tokenizer from_vocab_and_merges(std::vector<std::string> vocab,
                                           std::vector<std::pair<std::string, std::string>> merges,
                                           index_t bos_id,
                                           index_t eos_id,
                                           index_t unk_id);

    static Tokenizer load(const std::string& path);
    void save(const std::string& path) const;

    index_t vocab_size() const { return static_cast<index_t>(vocab_.size()); }
    index_t bos_id() const { return bos_id_; }
    index_t eos_id() const { return eos_id_; }
    index_t unk_id() const { return unk_id_; }
    const std::string& token_piece(index_t id) const;

    std::vector<index_t> encode(const std::string& text, bool add_bos = false, bool add_eos = false) const;
    std::string decode(const std::vector<index_t>& tokens, bool skip_special = true) const;

    bool is_special(index_t id) const;

private:
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, index_t> token_to_id_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, int> merge_ranks_;
    index_t bos_id_ = 1;
    index_t eos_id_ = 2;
    index_t unk_id_ = 0;

    void rebuild_indexes();
    std::vector<std::string> bpe(const std::string& token) const;
    index_t id_or_unk(const std::string& piece) const;
};

// Tiny deterministic tokenizer for unit tests and synthetic end-to-end runs.
Tokenizer make_tiny_test_tokenizer();

}  // namespace nanollm
