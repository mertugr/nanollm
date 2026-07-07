#pragma once

#include "nanollm/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nanollm {

inline constexpr char kTokenizerMagic[4] = {'N', 'T', 'O', 'K'};
// v3: explicit TokenizerBackend after the v2 payload.
// v4: optional explicit special-token id list after backend.
inline constexpr std::uint32_t kTokenizerFormatVersion = 4;

// GPT-2 uses U+0120 "Ġ"; SentencePiece often uses U+2581 "▁";
// llama2.c tiny checkpoints use a literal ASCII space piece " ".
inline constexpr const char* kSpaceMarkerGpt2 = "Ġ";
inline constexpr const char* kSpaceMarkerSentencePiece = "▁";
inline constexpr const char* kSpaceMarkerAscii = " ";

// How encode/decode interpret vocab pieces.
enum class TokenizerBackend : std::uint8_t {
    // Merge-rank BPE with literal pieces; Ġ/▁/' ' space markers.
    MergeLiteral = 0,
    // llama2.c / SentencePiece-style score BPE with space markers.
    ScoreBpe = 1,
    // GPT-2 byte-level BPE (SmolLM, GPT2Tokenizer): bytes_to_unicode + merges.
    Gpt2ByteBpe = 2,
};

struct TokenizerData {
    std::vector<std::string> vocab;
    std::vector<std::pair<std::string, std::string>> merges;
    std::vector<f32> scores;  // optional; enables score BPE
    index_t bos_id = 1;
    index_t eos_id = 2;
    index_t unk_id = 0;
    bool add_dummy_prefix = false;
    // If set to a specific backend, use it; otherwise auto-detect in rebuild_indexes.
    bool backend_explicit = false;
    TokenizerBackend backend = TokenizerBackend::MergeLiteral;
    // Optional explicit special ids (C-3). Empty → derived from pieces + bos/eos/unk.
    std::vector<index_t> special_ids;
    bool special_ids_explicit = false;
    std::uint32_t format_version = kTokenizerFormatVersion;
};

// Structure note (S-1): encode backends live as private methods
// (encode_score_bpe / encode_gpt2_byte_bpe). Prefer a new method (and ideally a
// separate .cpp) for any additional backend — do not grow encode() into a monolith.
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
    bool uses_score_bpe() const { return backend_ == TokenizerBackend::ScoreBpe; }
    bool uses_gpt2_byte_bpe() const { return backend_ == TokenizerBackend::Gpt2ByteBpe; }
    TokenizerBackend backend() const { return backend_; }
    const std::string& space_marker() const { return space_marker_; }
    std::uint32_t format_version() const { return format_version_; }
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
    std::unordered_set<index_t> special_ids_;
    // Cached longest-first special pieces for atomic encode (C-8).
    std::vector<std::pair<std::string, index_t>> special_pieces_;
    index_t bos_id_ = 1;
    index_t eos_id_ = 2;
    index_t unk_id_ = 0;
    bool add_dummy_prefix_ = false;
    TokenizerBackend backend_ = TokenizerBackend::MergeLiteral;
    std::uint32_t format_version_ = kTokenizerFormatVersion;

    void rebuild_indexes(bool backend_explicit, bool special_ids_explicit,
                         const std::vector<index_t>& explicit_specials);
    void rebuild_specials(bool special_ids_explicit, const std::vector<index_t>& explicit_specials);
    TokenizerBackend detect_backend() const;
    std::vector<std::string> split_to_symbols(const std::string& text) const;
    std::vector<std::string> split_utf8_codepoints(const std::string& text) const;
    std::vector<std::string> bpe_merge_ranks(std::vector<std::string> symbols) const;
    std::vector<index_t> bpe_scores(std::vector<index_t> tokens) const;
    void append_piece_ids(const std::string& piece, std::vector<index_t>& ids) const;
    std::vector<index_t> encode_score_bpe(const std::string& text) const;
    std::vector<index_t> encode_gpt2_byte_bpe(const std::string& text) const;
    static bool parse_byte_piece(const std::string& piece, unsigned char& byte);
    static bool starts_with_marker(const std::string& s, std::size_t pos, const std::string& marker);
    static std::string render_piece_literal(const std::string& piece);
    static std::string render_piece_gpt2(const std::string& piece);
    static bool looks_like_control_piece(const std::string& piece);
};

Tokenizer make_tiny_test_tokenizer();
Tokenizer make_tiny_sentencepiece_test_tokenizer();
Tokenizer make_tiny_gpt2_byte_test_tokenizer();

// GPT-2 bytes_to_unicode tables (public for tests).
const std::string& gpt2_byte_encoder(unsigned char byte);
int gpt2_byte_decoder(char32_t ch);  // returns -1 if unmapped

}  // namespace nanollm
