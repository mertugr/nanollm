#include "nanollm/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>

namespace nanollm {
namespace {

constexpr std::size_t kSpaceMarkerLen = 2;  // UTF-8 for U+0120 "Ġ"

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

bool starts_with_space_marker(const std::string& s, std::size_t pos) {
    return pos + kSpaceMarkerLen <= s.size() &&
           s.compare(pos, kSpaceMarkerLen, kSpaceMarker) == 0;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

}  // namespace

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
        if (starts_with_space_marker(piece, i)) {
            out.push_back(' ');
            i += kSpaceMarkerLen;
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
    if (token_to_id_.find(kSpaceMarker) == token_to_id_.end()) {
        throw ValueError("tokenizer vocab must include the space marker Ġ");
    }
}

Tokenizer Tokenizer::from_vocab_and_merges(std::vector<std::string> vocab,
                                           std::vector<std::pair<std::string, std::string>> merges,
                                           index_t bos_id,
                                           index_t eos_id,
                                           index_t unk_id) {
    if (vocab.empty()) {
        throw ValueError("tokenizer vocab must be non-empty");
    }
    Tokenizer tok;
    tok.vocab_ = std::move(vocab);
    tok.merges_ = std::move(merges);
    tok.bos_id_ = bos_id;
    tok.eos_id_ = eos_id;
    tok.unk_id_ = unk_id;
    if (bos_id < 0 || eos_id < 0 || unk_id < 0 || bos_id >= tok.vocab_size() ||
        eos_id >= tok.vocab_size() || unk_id >= tok.vocab_size()) {
        throw ValueError("tokenizer special ids out of range");
    }
    tok.rebuild_indexes();
    return tok;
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
    return piece == "<pad>" || piece == "<unk>" || piece == "<s>" || piece == "</s>";
}

std::vector<std::string> Tokenizer::split_to_symbols(const std::string& text) const {
    std::vector<std::string> symbols;
    symbols.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (starts_with_space_marker(text, i)) {
            symbols.emplace_back(kSpaceMarker);
            i += kSpaceMarkerLen;
            continue;
        }
        symbols.emplace_back(1, text[i]);
        ++i;
    }
    return symbols;
}

std::vector<std::string> Tokenizer::bpe_symbols(std::vector<std::string> symbols) const {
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

    // GPT-2 style: every ASCII space becomes an atomic Ġ marker. Other bytes are
    // kept as-is (tabs/newlines preserved through byte fallback if needed).
    std::string marked;
    marked.reserve(text.size() * 2);
    for (char ch : text) {
        if (ch == ' ') {
            marked += kSpaceMarker;
        } else {
            marked.push_back(ch);
        }
    }

    const auto symbols = bpe_symbols(split_to_symbols(marked));
    for (const auto& symbol : symbols) {
        append_piece_ids(symbol, ids);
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
    if (read_pod<std::uint32_t>(in) != kTokenizerFormatVersion) {
        throw IoError("unsupported tokenizer format version");
    }
    const auto bos = read_pod<std::int64_t>(in);
    const auto eos = read_pod<std::int64_t>(in);
    const auto unk = read_pod<std::int64_t>(in);
    const auto vocab_size = read_pod<std::uint32_t>(in);
    std::vector<std::string> vocab;
    vocab.reserve(vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        const auto len = read_pod<std::uint16_t>(in);
        std::string piece(len, '\0');
        if (len > 0) {
            read_bytes(in, piece.data(), len);
        }
        vocab.push_back(std::move(piece));
    }
    const auto merge_count = read_pod<std::uint32_t>(in);
    std::vector<std::pair<std::string, std::string>> merges;
    merges.reserve(merge_count);
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        const auto left = read_pod<std::uint32_t>(in);
        const auto right = read_pod<std::uint32_t>(in);
        if (left >= vocab_size || right >= vocab_size) {
            throw IoError("merge id out of range");
        }
        merges.emplace_back(vocab[left], vocab[right]);
    }
    return from_vocab_and_merges(std::move(vocab), std::move(merges), bos, eos, unk);
}

Tokenizer make_tiny_test_tokenizer() {
    std::vector<std::string> vocab = {
        "<unk>",
        "<s>",
        "</s>",
        "<pad>",
    };
    const std::string chars = "abcdefghijklmnopqrstuvwxyz";
    for (char c : chars) {
        vocab.emplace_back(1, c);
    }
    vocab.emplace_back(kSpaceMarker);
    for (int b = 0; b < 256; ++b) {
        vocab.push_back(byte_token(static_cast<unsigned char>(b)));
    }

    const std::vector<std::pair<std::string, std::string>> merges = {
        {"h", "e"},
        {"l", "l"},
        {"he", "ll"},
        {"hell", "o"},
        {"w", "o"},
        {"wo", "r"},
        {"wor", "l"},
        {"worl", "d"},
        {"Ġ", "y"},
        {"Ġy", "o"},
        {"Ġyo", "u"},
        {"Ġ", "w"},
        {"Ġw", "o"},
        {"Ġwo", "r"},
        {"Ġwor", "l"},
        {"Ġworl", "d"},
        {"a", "b"},
        {"c", "d"},
        {"Ġ", "a"},
        {"Ġ", "b"},
        {"Ġ", "c"},
        {"Ġ", "h"},
        {"Ġ", "t"},
    };

    auto ensure = [&](const std::string& piece) {
        if (std::find(vocab.begin(), vocab.end(), piece) == vocab.end()) {
            vocab.push_back(piece);
        }
    };
    for (const auto& merge : merges) {
        ensure(merge.first);
        ensure(merge.second);
        ensure(merge.first + merge.second);
    }
    ensure("hello");
    ensure("world");
    ensure("Ġyou");
    ensure("Ġworld");

    return Tokenizer::from_vocab_and_merges(std::move(vocab), merges, 1, 2, 0);
}

}  // namespace nanollm
