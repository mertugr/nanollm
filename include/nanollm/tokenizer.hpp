#pragma once

#include "nanollm/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanollm {

inline constexpr char kTokenizerMagic[4] = {'N', 'T', 'O', 'K'};
inline constexpr std::uint32_t kTokenizerFormatVersion = 2;

// GPT-2 uses U+0120 "Ġ"; SentencePiece often uses U+2581 "▁";
// llama2.c tiny checkpoints use a literal ASCII space piece " ".
inline constexpr const char* kSpaceMarkerGpt2 = "Ġ";
inline constexpr const char* kSpaceMarkerSentencePiece = "▁";
inline constexpr const char* kSpaceMarkerAscii = " ";

struct TokenizerData {
    std::vector<std::string> vocab;
    std::vector<std::pair<std::string, std::string>> merges;
    std::vector<f32> scores;  // optional; enables llama2.c-style score BPE
    index_t bos_id = 1;
    index_t eos_id = 2;
    index_t unk_id = 0;
    bool add_dummy_prefix = false;
};

class Tokenizer {
public:
    Tokenizer() = default;

    static Tokenizer from_data(TokenizerData data);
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
    bool add_dummy_prefix() const { return add_dummy_prefix_; }
    bool uses_score_bpe() const { return !scores_.empty(); }
    const std::string& space_marker() const { return space_marker_; }
    const std::string& token_piece(index_t id) const;

    std::vector<index_t> encode(const std::string& text, bool add_bos = false, bool add_eos = false) const;
    std::string decode(const std::vector<index_t>& tokens, bool skip_special = true) const;

    bool is_special(index_t id) const;
    bool is_byte_piece(const std::string& piece) const;

private:
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, index_t> token_to_id_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::vector<f32> scores_;
    std::string space_marker_;
    index_t bos_id_ = 1;
    index_t eos_id_ = 2;
    index_t unk_id_ = 0;
    bool add_dummy_prefix_ = false;

    void rebuild_indexes();
    std::vector<std::string> split_to_symbols(const std::string& text) const;
    std::vector<std::string> bpe_merge_ranks(std::vector<std::string> symbols) const;
    std::vector<index_t> bpe_scores(std::vector<index_t> tokens) const;
    void append_piece_ids(const std::string& piece, std::vector<index_t>& ids) const;
    static bool parse_byte_piece(const std::string& piece, unsigned char& byte);
    static bool starts_with_marker(const std::string& s, std::size_t pos, const std::string& marker);
    static std::string render_piece(const std::string& piece);
};

Tokenizer make_tiny_test_tokenizer();
Tokenizer make_tiny_sentencepiece_test_tokenizer();

}  // namespace nanollm
