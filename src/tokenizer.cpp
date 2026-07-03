#include "nanollm/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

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

bool is_special_piece(const std::string& piece) {
    return piece == "<unk>" || piece == "<s>" || piece == "</s>" || piece == "<pad>" ||
           (piece.size() == 6 && piece.rfind("<0x", 0) == 0 && piece.back() == '>');
}

}  // namespace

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
    if (bos_id < 0 || eos_id < 0 || unk_id < 0 ||
        bos_id >= tok.vocab_size() || eos_id >= tok.vocab_size() || unk_id >= tok.vocab_size()) {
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
    return is_special_piece(token_piece(id));
}

index_t Tokenizer::id_or_unk(const std::string& piece) const {
    const auto it = token_to_id_.find(piece);
    if (it == token_to_id_.end()) {
        return unk_id_;
    }
    return it->second;
}

std::vector<std::string> Tokenizer::bpe(const std::string& token) const {
    if (token.empty()) {
        return {};
    }
    std::vector<std::string> word;
    word.reserve(token.size());
    for (char ch : token) {
        const auto c = static_cast<unsigned char>(ch);
        word.emplace_back(1, static_cast<char>(c));
    }
    if (word.size() == 1) {
        return word;
    }

    while (true) {
        int best_rank = std::numeric_limits<int>::max();
        std::size_t best_i = 0;
        bool found = false;
        for (std::size_t i = 0; i + 1 < word.size(); ++i) {
            const auto it = merge_ranks_.find(word[i] + "\x1F" + word[i + 1]);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found) {
            break;
        }
        word[best_i] = word[best_i] + word[best_i + 1];
        word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return word;
}

std::vector<index_t> Tokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<index_t> ids;
    if (add_bos) {
        ids.push_back(bos_id_);
    }

    std::size_t i = 0;
    bool first_word = true;
    while (i < text.size()) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i >= text.size()) {
            break;
        }
        const std::size_t start = i;
        while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        std::string word = text.substr(start, i - start);
        if (!first_word) {
            word = "Ġ" + word;
        }
        first_word = false;

        const auto parts = bpe(word);
        for (const auto& part : parts) {
            const auto it = token_to_id_.find(part);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
                continue;
            }
            for (char ch : part) {
                const auto byte = static_cast<unsigned char>(ch);
                const std::string bt = byte_token(byte);
                const auto bit = token_to_id_.find(bt);
                ids.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
            }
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
        if (skip_special && is_special(id) && id != unk_id_) {
            continue;
        }
        const std::string& piece = token_piece(id);
        if (piece.rfind("<0x", 0) == 0 && piece.size() == 6 && piece.back() == '>') {
            auto hex_val = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex_val(piece[3]);
            const int lo = hex_val(piece[4]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                continue;
            }
        }
        if (piece.rfind("Ġ", 0) == 0) {
            out.push_back(' ');
            out.append(piece.substr(std::strlen("Ġ")));
        } else {
            out += piece;
        }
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
    };
    const std::string chars = "abcdefghijklmnopqrstuvwxyz ";
    for (char c : chars) {
        vocab.emplace_back(1, c);
    }
    vocab.push_back("Ġ");
    for (int b = 0; b < 256; ++b) {
        vocab.push_back(byte_token(static_cast<unsigned char>(b)));
    }

    const std::vector<std::pair<std::string, std::string>> merges = {
        {"h", "e"},
        {"l", "l"},
        {"he", "ll"},
        {"hell", "o"},
        {"Ġ", "y"},
        {"Ġy", "o"},
        {"Ġyo", "u"},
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
    ensure("Ġyou");

    return Tokenizer::from_vocab_and_merges(std::move(vocab), merges, 1, 2, 0);
}

}  // namespace nanollm
