#include "nanollm/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

namespace nanollm {
namespace {

void write_bytes(std::ostream& out, const void* data, std::size_t n) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!out) {
        throw IoError("failed writing tokenizer file");
    }
}

template <typename T>
void write_pod(std::ostream& out, const T& value) {
    write_bytes(out, &value, sizeof(T));
}

void read_bytes(std::istream& in, void* data, std::size_t n) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(n));
    if (!in || static_cast<std::size_t>(in.gcount()) != n) {
        throw IoError("failed reading tokenizer file");
    }
}

template <typename T>
T read_pod(std::istream& in) {
    T value{};
    read_bytes(in, &value, sizeof(T));
    return value;
}

std::string byte_token(unsigned char byte) {
    static const char* hex = "0123456789ABCDEF";
    std::string s = "<0x";
    s.push_back(hex[byte >> 4]);
    s.push_back(hex[byte & 0xF]);
    s.push_back('>');
    return s;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

std::string detect_space_marker(const std::unordered_map<std::string, index_t>& token_to_id) {
    if (token_to_id.find(kSpaceMarkerSentencePiece) != token_to_id.end()) {
        return kSpaceMarkerSentencePiece;
    }
    // llama2.c tokenizers store a literal ASCII space piece and space-prefixed words.
    if (token_to_id.find(" ") != token_to_id.end()) {
        return " ";
    }
    if (token_to_id.find(kSpaceMarkerGpt2) != token_to_id.end()) {
        return kSpaceMarkerGpt2;
    }
    throw ValueError("tokenizer vocab must include space marker ▁, ' ', or Ġ");
}

}  // namespace

bool Tokenizer::starts_with_marker(const std::string& s, std::size_t pos, const std::string& marker) {
    return !marker.empty() && pos + marker.size() <= s.size() && s.compare(pos, marker.size(), marker) == 0;
}

bool Tokenizer::parse_byte_piece(const std::string& piece, unsigned char& byte) {
    if (piece.size() != 6 || piece.rfind("<0x", 0) != 0 || piece.back() != '>') {
        return false;
    }
    const int hi = hex_value(piece[3]);
    const int lo = hex_value(piece[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    byte = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

bool Tokenizer::is_byte_piece(const std::string& piece) const {
    unsigned char byte = 0;
    return parse_byte_piece(piece, byte);
}

std::string Tokenizer::render_piece(const std::string& piece) {
    unsigned char byte = 0;
    if (parse_byte_piece(piece, byte)) {
        return std::string(1, static_cast<char>(byte));
    }
    std::string out;
    out.reserve(piece.size());
    for (std::size_t i = 0; i < piece.size();) {
        if (starts_with_marker(piece, i, kSpaceMarkerSentencePiece)) {
            out.push_back(' ');
            i += std::strlen(kSpaceMarkerSentencePiece);
        } else if (starts_with_marker(piece, i, kSpaceMarkerGpt2)) {
            out.push_back(' ');
            i += std::strlen(kSpaceMarkerGpt2);
        } else {
            out.push_back(piece[i]);
            ++i;
        }
    }
    return out;
}

void Tokenizer::rebuild_indexes() {
    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size());
    for (std::size_t i = 0; i < vocab_.size(); ++i) {
        token_to_id_.emplace(vocab_[i], static_cast<index_t>(i));
    }
    merge_ranks_.clear();
    for (std::size_t i = 0; i < merges_.size(); ++i) {
        merge_ranks_[merges_[i].first + "\x1F" + merges_[i].second] = static_cast<int>(i);
    }
    space_marker_ = detect_space_marker(token_to_id_);
    if (!scores_.empty() && scores_.size() != vocab_.size()) {
        throw ValueError("tokenizer scores size must match vocab size");
    }
    if (merges_.empty() && scores_.empty()) {
        throw ValueError("tokenizer requires merges or scores for BPE");
    }
}

Tokenizer Tokenizer::from_data(TokenizerData data) {
    if (data.vocab.empty()) {
        throw ValueError("tokenizer vocab must be non-empty");
    }
    Tokenizer tok;
    tok.vocab_ = std::move(data.vocab);
    tok.merges_ = std::move(data.merges);
    tok.scores_ = std::move(data.scores);
    tok.bos_id_ = data.bos_id;
    tok.eos_id_ = data.eos_id;
    tok.unk_id_ = data.unk_id;
    tok.add_dummy_prefix_ = data.add_dummy_prefix;
    if (tok.bos_id_ < 0 || tok.eos_id_ < 0 || tok.unk_id_ < 0 || tok.bos_id_ >= tok.vocab_size() ||
        tok.eos_id_ >= tok.vocab_size() || tok.unk_id_ >= tok.vocab_size()) {
        throw ValueError("tokenizer special ids out of range");
    }
    tok.rebuild_indexes();
    return tok;
}

Tokenizer Tokenizer::from_vocab_and_merges(std::vector<std::string> vocab,
                                           std::vector<std::pair<std::string, std::string>> merges,
                                           index_t bos_id,
                                           index_t eos_id,
                                           index_t unk_id) {
    TokenizerData data;
    data.vocab = std::move(vocab);
    data.merges = std::move(merges);
    data.bos_id = bos_id;
    data.eos_id = eos_id;
    data.unk_id = unk_id;
    data.add_dummy_prefix = false;
    return from_data(std::move(data));
}

const std::string& Tokenizer::token_piece(index_t id) const {
    if (id < 0 || id >= vocab_size()) {
        throw IndexError("token id out of range");
    }
    return vocab_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_special(index_t id) const {
    if (id == bos_id_ || id == eos_id_ || id == unk_id_) {
        return true;
    }
    const std::string& piece = token_piece(id);
    return piece == "<pad>" || piece == "<unk>" || piece == "<s>" || piece == "</s>" ||
           piece == "<|begin_of_text|>" || piece == "<|end_of_text|>";
}

std::vector<std::string> Tokenizer::split_to_symbols(const std::string& text) const {
    std::vector<std::string> symbols;
    symbols.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (starts_with_marker(text, i, kSpaceMarkerSentencePiece)) {
            symbols.emplace_back(kSpaceMarkerSentencePiece);
            i += std::strlen(kSpaceMarkerSentencePiece);
        } else if (starts_with_marker(text, i, kSpaceMarkerGpt2)) {
            symbols.emplace_back(kSpaceMarkerGpt2);
            i += std::strlen(kSpaceMarkerGpt2);
        } else {
            symbols.emplace_back(1, text[i]);
            ++i;
        }
    }
    return symbols;
}

std::vector<std::string> Tokenizer::bpe_merge_ranks(std::vector<std::string> symbols) const {
    if (symbols.size() <= 1) {
        return symbols;
    }
    while (symbols.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        std::size_t best_i = 0;
        bool found = false;
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto it = merge_ranks_.find(symbols[i] + "\x1F" + symbols[i + 1]);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found) {
            break;
        }
        symbols[best_i] += symbols[best_i + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return symbols;
}

std::vector<index_t> Tokenizer::bpe_scores(std::vector<index_t> tokens) const {
    if (tokens.size() <= 1) {
        return tokens;
    }
    while (tokens.size() > 1) {
        f32 best_score = -1e10f;
        index_t best_id = -1;
        std::size_t best_i = 0;
        bool found = false;
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
            const std::string merged =
                vocab_[static_cast<std::size_t>(tokens[i])] + vocab_[static_cast<std::size_t>(tokens[i + 1])];
            const auto it = token_to_id_.find(merged);
            if (it == token_to_id_.end()) {
                continue;
            }
            const f32 score = scores_[static_cast<std::size_t>(it->second)];
            if (!found || score > best_score) {
                best_score = score;
                best_id = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found) {
            break;
        }
        tokens[best_i] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return tokens;
}

void Tokenizer::append_piece_ids(const std::string& piece, std::vector<index_t>& ids) const {
    const auto it = token_to_id_.find(piece);
    if (it != token_to_id_.end()) {
        ids.push_back(it->second);
        return;
    }
    for (char ch : piece) {
        const auto byte = static_cast<unsigned char>(ch);
        const std::string bt = byte_token(byte);
        const auto bit = token_to_id_.find(bt);
        ids.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
    }
}

std::vector<index_t> Tokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<index_t> ids;
    if (add_bos) {
        ids.push_back(bos_id_);
    }

    std::string marked;
    marked.reserve(text.size() * 2 + space_marker_.size());
    if (add_dummy_prefix_ && !text.empty()) {
        marked += space_marker_;
    }
    for (char ch : text) {
        if (ch == ' ') {
            marked += space_marker_;
        } else {
            marked.push_back(ch);
        }
    }

    if (!scores_.empty()) {
        std::vector<index_t> pieces;
        for (const auto& symbol : split_to_symbols(marked)) {
            const auto it = token_to_id_.find(symbol);
            if (it != token_to_id_.end()) {
                pieces.push_back(it->second);
            } else {
                for (char ch : symbol) {
                    const std::string bt = byte_token(static_cast<unsigned char>(ch));
                    const auto bit = token_to_id_.find(bt);
                    pieces.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
                }
            }
        }
        const auto merged = bpe_scores(std::move(pieces));
        ids.insert(ids.end(), merged.begin(), merged.end());
    } else {
        const auto symbols = bpe_merge_ranks(split_to_symbols(marked));
        for (const auto& symbol : symbols) {
            append_piece_ids(symbol, ids);
        }
    }

    if (add_eos) {
        ids.push_back(eos_id_);
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<index_t>& tokens, bool skip_special) const {
    std::string out;
    for (index_t id : tokens) {
        if (skip_special && is_special(id)) {
            continue;
        }
        out += render_piece(token_piece(id));
    }
    return out;
}

void Tokenizer::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw IoError("unable to open tokenizer file for write: " + path);
    }
    write_bytes(out, kTokenizerMagic, 4);
    write_pod<std::uint32_t>(out, kTokenizerFormatVersion);
    write_pod<std::int64_t>(out, bos_id_);
    write_pod<std::int64_t>(out, eos_id_);
    write_pod<std::int64_t>(out, unk_id_);
    write_pod<std::uint8_t>(out, add_dummy_prefix_ ? 1 : 0);
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(vocab_.size()));
    for (const auto& piece : vocab_) {
        if (piece.size() > 0xFFFFu) {
            throw ValueError("vocab piece too long");
        }
        write_pod<std::uint16_t>(out, static_cast<std::uint16_t>(piece.size()));
        write_bytes(out, piece.data(), piece.size());
    }
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(merges_.size()));
    for (const auto& merge : merges_) {
        const auto left = token_to_id_.find(merge.first);
        const auto right = token_to_id_.find(merge.second);
        if (left == token_to_id_.end() || right == token_to_id_.end()) {
            throw ValueError("merge references unknown vocab piece");
        }
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(left->second));
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(right->second));
    }
    write_pod<std::uint8_t>(out, scores_.empty() ? 0 : 1);
    if (!scores_.empty()) {
        write_bytes(out, scores_.data(), scores_.size() * sizeof(f32));
    }
}

Tokenizer Tokenizer::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw IoError("unable to open tokenizer file for read: " + path);
    }
    char magic[4];
    read_bytes(in, magic, 4);
    if (std::memcmp(magic, kTokenizerMagic, 4) != 0) {
        throw IoError("invalid tokenizer magic");
    }
    const auto version = read_pod<std::uint32_t>(in);
    if (version != 1 && version != kTokenizerFormatVersion) {
        throw IoError("unsupported tokenizer format version");
    }
    TokenizerData data;
    data.bos_id = read_pod<std::int64_t>(in);
    data.eos_id = read_pod<std::int64_t>(in);
    data.unk_id = read_pod<std::int64_t>(in);
    if (version >= 2) {
        data.add_dummy_prefix = read_pod<std::uint8_t>(in) != 0;
    }
    const auto vocab_size = read_pod<std::uint32_t>(in);
    data.vocab.reserve(vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        const auto len = read_pod<std::uint16_t>(in);
        std::string piece(len, '\0');
        if (len > 0) {
            read_bytes(in, piece.data(), len);
        }
        data.vocab.push_back(std::move(piece));
    }
    const auto merge_count = read_pod<std::uint32_t>(in);
    data.merges.reserve(merge_count);
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        const auto left = read_pod<std::uint32_t>(in);
        const auto right = read_pod<std::uint32_t>(in);
        if (left >= vocab_size || right >= vocab_size) {
            throw IoError("merge id out of range");
        }
        data.merges.emplace_back(data.vocab[left], data.vocab[right]);
    }
    if (version >= 2) {
        const auto has_scores = read_pod<std::uint8_t>(in) != 0;
        if (has_scores) {
            data.scores.resize(vocab_size);
            read_bytes(in, data.scores.data(), vocab_size * sizeof(f32));
        }
    }
    if (data.merges.empty() && data.scores.empty()) {
        // v1 tiny tokenizers always had merges.
        throw IoError("tokenizer file missing merges and scores");
    }
    return from_data(std::move(data));
}

namespace {

void ensure_bytes(std::vector<std::string>& vocab) {
    auto ensure = [&](const std::string& piece) {
        if (std::find(vocab.begin(), vocab.end(), piece) == vocab.end()) {
            vocab.push_back(piece);
        }
    };
    for (int b = 0; b < 256; ++b) {
        ensure(byte_token(static_cast<unsigned char>(b)));
    }
}

}  // namespace

Tokenizer make_tiny_test_tokenizer() {
    std::vector<std::string> vocab = {"<unk>", "<s>", "</s>", "<pad>"};
    for (char c : std::string("abcdefghijklmnopqrstuvwxyz")) {
        vocab.emplace_back(1, c);
    }
    vocab.emplace_back(kSpaceMarkerGpt2);
    ensure_bytes(vocab);
    const std::vector<std::pair<std::string, std::string>> merges = {
        {"h", "e"}, {"l", "l"}, {"he", "ll"}, {"hell", "o"},
        {"w", "o"}, {"wo", "r"}, {"wor", "l"}, {"worl", "d"},
        {"Ġ", "y"}, {"Ġy", "o"}, {"Ġyo", "u"},
        {"Ġ", "w"}, {"Ġw", "o"}, {"Ġwo", "r"}, {"Ġwor", "l"}, {"Ġworl", "d"},
        {"a", "b"}, {"c", "d"}, {"Ġ", "a"}, {"Ġ", "b"}, {"Ġ", "c"}, {"Ġ", "h"}, {"Ġ", "t"},
    };
    auto ensure = [&](const std::string& piece) {
        if (std::find(vocab.begin(), vocab.end(), piece) == vocab.end()) vocab.push_back(piece);
    };
    for (const auto& m : merges) {
        ensure(m.first); ensure(m.second); ensure(m.first + m.second);
    }
    ensure("hello"); ensure("world"); ensure("Ġyou"); ensure("Ġworld");
    return Tokenizer::from_vocab_and_merges(std::move(vocab), merges, 1, 2, 0);
}

Tokenizer make_tiny_sentencepiece_test_tokenizer() {
    TokenizerData data;
    data.vocab = {"<unk>", "<s>", "</s>", "<pad>"};
    for (char c : std::string("abcdefghijklmnopqrstuvwxyz")) {
        data.vocab.emplace_back(1, c);
    }
    data.vocab.emplace_back(kSpaceMarkerSentencePiece);
    ensure_bytes(data.vocab);
    auto ensure = [&](const std::string& piece) {
        if (std::find(data.vocab.begin(), data.vocab.end(), piece) == data.vocab.end()) {
            data.vocab.push_back(piece);
        }
    };
    const std::vector<std::string> extras = {
        "he", "ll", "hell", "hello", "wo", "wor", "worl", "world",
        "▁y", "▁yo", "▁you", "▁w", "▁wo", "▁wor", "▁worl", "▁world", "▁a", "▁b", "▁c",
    };
    for (const auto& e : extras) ensure(e);
    data.scores.assign(data.vocab.size(), -10.0f);
    auto set_score = [&](const std::string& piece, f32 score) {
        const auto it = std::find(data.vocab.begin(), data.vocab.end(), piece);
        data.scores[static_cast<std::size_t>(it - data.vocab.begin())] = score;
    };
    f32 s = 0.0f;
    for (const auto& e : extras) {
        set_score(e, s);
        s += 1.0f;
    }
    data.bos_id = 1;
    data.eos_id = 2;
    data.unk_id = 0;
    data.add_dummy_prefix = true;
    return Tokenizer::from_data(std::move(data));
}

}  // namespace nanollm
