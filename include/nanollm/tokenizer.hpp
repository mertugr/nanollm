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

// GPT-2-style BPE with explicit vocab strings and ordered merge rules.
// ASCII spaces are encoded as the atomic marker "Ġ" (U+0120) and restored on
// decode. Other whitespace is preserved via <0xHH> byte tokens.
// Unknown pieces fall back to per-byte <0xHH> tokens when present, else unk.
inline constexpr const char* kSpaceMarker = "Ġ";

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

    // True only for control tokens (unk/bos/eos/pad), never for Ġ or <0xHH>.
    bool is_special(index_t id) const;
    bool is_byte_piece(const std::string& piece) const;

private:
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, index_t> token_to_id_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, int> merge_ranks_;
    index_t bos_id_ = 1;
    index_t eos_id_ = 2;
    index_t unk_id_ = 0;

    void rebuild_indexes();
    std::vector<std::string> split_to_symbols(const std::string& text) const;
    std::vector<std::string> bpe_symbols(std::vector<std::string> symbols) const;
    void append_piece_ids(const std::string& piece, std::vector<index_t>& ids) const;
    static bool parse_byte_piece(const std::string& piece, unsigned char& byte);
    static std::string render_piece(const std::string& piece);
};

// Tiny deterministic tokenizer for unit tests and synthetic end-to-end runs.
Tokenizer make_tiny_test_tokenizer();

}  // namespace nanollm
