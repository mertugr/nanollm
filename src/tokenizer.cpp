#include "nanollm/tokenizer.hpp"
#include "nanollm/binary_io.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace nanollm {
namespace {

constexpr const char* kWhat = "tokenizer file";
void write_bytes(std::ostream& out, const void* data, std::size_t n) {
    binary_io::write_bytes(out, data, n, kWhat);
}
template <typename T>
void write_pod(std::ostream& out, const T& value) {
    binary_io::write_pod(out, value, kWhat);
}
void read_bytes(std::istream& in, void* data, std::size_t n) {
    binary_io::read_bytes(in, data, n, kWhat);
}
template <typename T>
T read_pod(std::istream& in) {
    return binary_io::read_pod<T>(in, kWhat);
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

// --- GPT-2 bytes_to_unicode ---
struct Gpt2Tables {
    std::array<std::string, 256> encode{};  // byte -> unicode string (usually 1 codepoint as utf-8)
    std::unordered_map<std::string, int> decode;  // utf-8 char sequence -> byte
    Gpt2Tables() {
        std::vector<int> bs;
        // GPT-2 printable ranges: !..~ , ¡..¬ , ®..ÿ (code points as ints)
        for (int i = 33; i <= 126; ++i) bs.push_back(i);
        for (int i = 161; i <= 172; ++i) bs.push_back(i);
        for (int i = 174; i <= 255; ++i) bs.push_back(i);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (std::size_t i = 0; i < bs.size(); ++i) {
            const int code = cs[i];
            std::string utf8;
            if (code < 0x80) {
                utf8.assign(1, static_cast<char>(code));
            } else if (code < 0x800) {
                utf8.push_back(static_cast<char>(0xC0 | (code >> 6)));
                utf8.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
                utf8.push_back(static_cast<char>(0xE0 | (code >> 12)));
                utf8.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                utf8.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            encode[static_cast<std::size_t>(bs[i])] = utf8;
            decode[utf8] = bs[i];
        }
    }
};

const Gpt2Tables& gpt2_tables() {
    static const Gpt2Tables tables;
    return tables;
}

std::string detect_space_marker(const std::unordered_map<std::string, index_t>& token_to_id,
                                TokenizerBackend backend) {
    // Policy by backend (L2C-2):
    // - Gpt2ByteBpe: prefer Ġ (GPT-2 bytes_to_unicode space)
    // - ScoreBpe (llama2.c / SPM scores): prefer ASCII " " when present (run.c), then ▁, then Ġ
    // - MergeLiteral: prefer ▁, then Ġ, then " "
    const bool has_sp = token_to_id.find(kSpaceMarkerSentencePiece) != token_to_id.end();
    const bool has_gpt2 = token_to_id.find(kSpaceMarkerGpt2) != token_to_id.end();
    const bool has_ascii = token_to_id.find(kSpaceMarkerAscii) != token_to_id.end();

    if (backend == TokenizerBackend::Gpt2ByteBpe) {
        if (has_gpt2) return kSpaceMarkerGpt2;
        if (has_ascii) return kSpaceMarkerAscii;
        if (has_sp) return kSpaceMarkerSentencePiece;
    } else if (backend == TokenizerBackend::ScoreBpe) {
        // llama2.c run.c uses str_lookup(" ", vocab) for dummy prefix / spaces.
        if (has_ascii) return kSpaceMarkerAscii;
        if (has_sp) return kSpaceMarkerSentencePiece;
        if (has_gpt2) return kSpaceMarkerGpt2;
    } else {
        if (has_sp) return kSpaceMarkerSentencePiece;
        if (has_gpt2) return kSpaceMarkerGpt2;
        if (has_ascii) return kSpaceMarkerAscii;
    }
    throw ValueError("tokenizer vocab must include space marker ▁, Ġ, or ' '");
}

// UTF-8 helpers for pretok
bool utf8_next(const std::string& s, std::size_t& i, char32_t& cp) {
    if (i >= s.size()) return false;
    const auto c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80) {
        cp = static_cast<char32_t>(c0);
        ++i;
        return true;
    }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        const unsigned u = (static_cast<unsigned>(c0 & 0x1F) << 6) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 1]) & 0x3F));
        cp = static_cast<char32_t>(u);
        i += 2;
        return true;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        const unsigned u = (static_cast<unsigned>(c0 & 0x0F) << 12) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 2]) & 0x3F));
        cp = static_cast<char32_t>(u);
        i += 3;
        return true;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        const unsigned u = (static_cast<unsigned>(c0 & 0x07) << 18) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                           (static_cast<unsigned>(static_cast<unsigned char>(s[i + 3]) & 0x3F));
        cp = static_cast<char32_t>(u);
        i += 4;
        return true;
    }
    cp = static_cast<char32_t>(c0);
    ++i;
    return true;
}

bool is_letter_cp(char32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    // Broad non-ASCII "letter-like" for GPT-2 \p{L} approximation.
    if (cp >= 0x00C0 && cp <= 0x024F) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 && cp <= 0x2FEF) return true;
    if (cp >= 0x3040 && cp <= 0xD7FF) return true;
    return false;
}
bool is_number_cp(char32_t cp) { return cp >= '0' && cp <= '9'; }
bool is_space_cp(char32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0C;
}

// GPT-2 pretokenizer (approximate HF regex).
// C-6: letter class is an English-oriented stand-in for \p{L}; full Unicode
// property tables are intentionally out of scope unless a parity corpus needs them.
std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    std::vector<std::string> out;
    std::size_t i = 0;
    const std::size_t n = text.size();
    auto starts_with = [&](const char* lit) {
        const std::size_t len = std::strlen(lit);
        return i + len <= n && text.compare(i, len, lit) == 0;
    };
    while (i < n) {
        // contractions
        bool matched = false;
        for (const char* lit : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
                                "'S", "'T", "'Re", "'VE", "'M", "'LL", "'D"}) {
            if (starts_with(lit)) {
                const std::size_t len = std::strlen(lit);
                out.push_back(text.substr(i, len));
                i += len;
                matched = true;
                break;
            }
        }
        if (matched) continue;

        std::size_t j = i;
        char32_t cp = 0;
        // optional space
        bool lead_space = false;
        if (j < n && text[j] == ' ') {
            lead_space = true;
            ++j;
        }
        std::size_t k = j;
        if (k < n) {
            std::size_t t = k;
            if (utf8_next(text, t, cp) && is_letter_cp(cp)) {
                k = t;
                while (k < n) {
                    std::size_t t2 = k;
                    if (!utf8_next(text, t2, cp) || !is_letter_cp(cp)) break;
                    k = t2;
                }
                out.push_back(text.substr(i, k - i));
                i = k;
                continue;
            }
        }
        k = j;
        if (k < n) {
            std::size_t t = k;
            if (utf8_next(text, t, cp) && is_number_cp(cp)) {
                k = t;
                while (k < n) {
                    std::size_t t2 = k;
                    if (!utf8_next(text, t2, cp) || !is_number_cp(cp)) break;
                    k = t2;
                }
                out.push_back(text.substr(i, k - i));
                i = k;
                continue;
            }
        }
        // optional space + non-space non-letter non-number run
        k = j;
        if (k < n) {
            std::size_t t = k;
            if (utf8_next(text, t, cp) && !is_space_cp(cp) && !is_letter_cp(cp) && !is_number_cp(cp)) {
                k = t;
                while (k < n) {
                    std::size_t t2 = k;
                    if (!utf8_next(text, t2, cp) || is_space_cp(cp) || is_letter_cp(cp) || is_number_cp(cp)) break;
                    k = t2;
                }
                out.push_back(text.substr(i, k - i));
                i = k;
                continue;
            }
        }
        // whitespace run
        if (lead_space || (i < n && is_space_cp(static_cast<unsigned char>(text[i])))) {
            k = i;
            while (k < n) {
                std::size_t t = k;
                if (!utf8_next(text, t, cp) || !is_space_cp(cp)) break;
                k = t;
            }
            // Prefer not to consume final single spaces that should attach to next word:
            // GPT-2 pattern \s+(?!\S)|\s+ — greedy spaces.
            out.push_back(text.substr(i, k - i));
            i = k;
            continue;
        }
        // fallback one byte
        out.push_back(text.substr(i, 1));
        ++i;
    }
    return out;
}

std::string utf8_bytes_to_gpt2_unicode(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() * 2);
    const auto& tables = gpt2_tables();
    for (char ch : raw) {
        out += tables.encode[static_cast<unsigned char>(ch)];
    }
    return out;
}

}  // namespace

const std::string& gpt2_byte_encoder(unsigned char byte) { return gpt2_tables().encode[byte]; }

int gpt2_byte_decoder(char32_t ch) {
    std::string utf8;
    if (ch < 0x80) utf8.assign(1, static_cast<char>(ch));
    else if (ch < 0x800) {
        utf8.push_back(static_cast<char>(0xC0 | (ch >> 6)));
        utf8.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
    } else {
        utf8.push_back(static_cast<char>(0xE0 | (ch >> 12)));
        utf8.push_back(static_cast<char>(0x80 | ((ch >> 6) & 0x3F)));
        utf8.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
    }
    const auto it = gpt2_tables().decode.find(utf8);
    return it == gpt2_tables().decode.end() ? -1 : it->second;
}

bool Tokenizer::starts_with_marker(const std::string& s, std::size_t pos, const std::string& marker) {
    return !marker.empty() && pos + marker.size() <= s.size() && s.compare(pos, marker.size(), marker) == 0;
}

bool Tokenizer::parse_byte_piece(const std::string& piece, unsigned char& byte) {
    if (piece.size() != 6 || piece.rfind("<0x", 0) != 0 || piece.back() != '>') return false;
    const int hi = hex_value(piece[3]);
    const int lo = hex_value(piece[4]);
    if (hi < 0 || lo < 0) return false;
    byte = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

bool Tokenizer::is_byte_piece(const std::string& piece) const {
    unsigned char byte = 0;
    return parse_byte_piece(piece, byte);
}

std::string Tokenizer::render_piece_literal(const std::string& piece) {
    unsigned char byte = 0;
    if (parse_byte_piece(piece, byte)) return std::string(1, static_cast<char>(byte));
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

std::string Tokenizer::render_piece_gpt2(const std::string& piece) {
    unsigned char byte = 0;
    if (parse_byte_piece(piece, byte)) return std::string(1, static_cast<char>(byte));
    // Special control-looking tokens kept as UTF-8 text.
    if (piece.size() >= 3 && piece.front() == '<' && piece.back() == '>') {
        // Still try byte-map first for pure-mapped pieces; special tokens are ASCII
        // and map 1:1 for printable range.
    }
    std::string bytes;
    bytes.reserve(piece.size());
    const auto& dec = gpt2_tables().decode;
    for (std::size_t i = 0; i < piece.size();) {
        bool matched = false;
        // Longest match up to 3 utf-8 bytes for one mapped codepoint.
        for (std::size_t len = std::min<std::size_t>(3, piece.size() - i); len >= 1; --len) {
            const std::string sub = piece.substr(i, len);
            const auto it = dec.find(sub);
            if (it != dec.end()) {
                bytes.push_back(static_cast<char>(it->second));
                i += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            // Fallback: keep raw byte (should be rare for GPT-2 vocabs).
            bytes.push_back(piece[i]);
            ++i;
        }
    }
    return bytes;  // raw bytes interpreted as UTF-8 text by caller via string
}

TokenizerBackend Tokenizer::detect_backend() const {
    if (!scores_.empty() && merges_.empty()) return TokenizerBackend::ScoreBpe;
    // GPT-2 byte vocab contains single-char piece for newline stand-in U+010A (Ċ).
    const std::string newline_piece = gpt2_tables().encode[10];  // Ċ
    if (token_to_id_.find(newline_piece) != token_to_id_.end() &&
        token_to_id_.find(kSpaceMarkerGpt2) != token_to_id_.end() && !merges_.empty()) {
        return TokenizerBackend::Gpt2ByteBpe;
    }
    if (!merges_.empty()) return TokenizerBackend::MergeLiteral;
    if (!scores_.empty()) return TokenizerBackend::ScoreBpe;
    throw ValueError("tokenizer requires merges or scores");
}

bool Tokenizer::looks_like_control_piece(const std::string& piece) {
    if (piece.size() < 3 || piece.front() != '<' || piece.back() != '>') return false;
    unsigned char byte = 0;
    if (parse_byte_piece(piece, byte)) return false;
    return true;
}

void Tokenizer::rebuild_specials(bool special_ids_explicit, const std::vector<index_t>& explicit_specials) {
    special_ids_.clear();
    special_pieces_.clear();
    if (special_ids_explicit) {
        for (index_t id : explicit_specials) {
            if (id < 0 || id >= vocab_size()) throw ValueError("special id out of range");
            special_ids_.insert(id);
        }
    } else {
        special_ids_.insert(bos_id_);
        special_ids_.insert(eos_id_);
        special_ids_.insert(unk_id_);
        static const char* kKnown[] = {
            "<pad>", "<unk>", "<s>", "</s>",
            "<|begin_of_text|>", "<|end_of_text|>",
            "<|im_start|>", "<|im_end|>", "<|eot_id|>",
            "<|start_header_id|>", "<|end_header_id|>",
        };
        for (const char* name : kKnown) {
            const auto it = token_to_id_.find(name);
            if (it != token_to_id_.end()) special_ids_.insert(it->second);
        }
        for (std::size_t i = 0; i < vocab_.size(); ++i) {
            if (looks_like_control_piece(vocab_[i])) {
                special_ids_.insert(static_cast<index_t>(i));
            }
        }
    }
    for (index_t id : special_ids_) {
        const std::string& piece = vocab_[static_cast<std::size_t>(id)];
        if (piece.size() >= 3 && piece.front() == '<' && piece.back() == '>') {
            special_pieces_.emplace_back(piece, id);
        }
    }
    std::sort(special_pieces_.begin(), special_pieces_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

void Tokenizer::rebuild_indexes(bool backend_explicit, bool special_ids_explicit,
                                const std::vector<index_t>& explicit_specials) {
    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size());
    for (std::size_t i = 0; i < vocab_.size(); ++i) token_to_id_.emplace(vocab_[i], static_cast<index_t>(i));
    merge_ranks_.clear();
    for (std::size_t i = 0; i < merges_.size(); ++i) {
        merge_ranks_[merges_[i].first + "\x1F" + merges_[i].second] = static_cast<int>(i);
    }
    if (!scores_.empty() && scores_.size() != vocab_.size()) {
        throw ValueError("tokenizer scores size must match vocab size");
    }
    if (!backend_explicit) backend_ = detect_backend();
    space_marker_ = detect_space_marker(token_to_id_, backend_);
    if (merges_.empty() && scores_.empty()) throw ValueError("tokenizer requires merges or scores for BPE");
    rebuild_specials(special_ids_explicit, explicit_specials);
}

Tokenizer Tokenizer::from_data(TokenizerData data) {
    if (data.vocab.empty()) throw ValueError("tokenizer vocab must be non-empty");
    Tokenizer tok;
    tok.vocab_ = std::move(data.vocab);
    tok.merges_ = std::move(data.merges);
    tok.scores_ = std::move(data.scores);
    tok.bos_id_ = data.bos_id;
    tok.eos_id_ = data.eos_id;
    tok.unk_id_ = data.unk_id;
    tok.add_dummy_prefix_ = data.add_dummy_prefix;
    tok.backend_ = data.backend;
    tok.format_version_ = data.format_version;
    if (tok.bos_id_ < 0 || tok.eos_id_ < 0 || tok.unk_id_ < 0 || tok.bos_id_ >= static_cast<index_t>(tok.vocab_.size()) ||
        tok.eos_id_ >= static_cast<index_t>(tok.vocab_.size()) || tok.unk_id_ >= static_cast<index_t>(tok.vocab_.size())) {
        throw ValueError("tokenizer special ids out of range");
    }
    tok.rebuild_indexes(data.backend_explicit, data.special_ids_explicit, data.special_ids);
    return tok;
}

Tokenizer Tokenizer::from_vocab_and_merges(std::vector<std::string> vocab,
                                           std::vector<std::pair<std::string, std::string>> merges,
                                           index_t bos_id, index_t eos_id, index_t unk_id) {
    TokenizerData data;
    data.vocab = std::move(vocab);
    data.merges = std::move(merges);
    data.bos_id = bos_id;
    data.eos_id = eos_id;
    data.unk_id = unk_id;
    return from_data(std::move(data));
}

const std::string& Tokenizer::token_piece(index_t id) const {
    if (id < 0 || id >= vocab_size()) throw IndexError("token id out of range");
    return vocab_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_special(index_t id) const {
    return special_ids_.find(id) != special_ids_.end();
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

std::vector<std::string> Tokenizer::split_utf8_codepoints(const std::string& text) const {
    // llama2.c run.c processes one UTF-8 codepoint at a time (L2C-4).
    std::vector<std::string> out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (starts_with_marker(text, i, space_marker_) && space_marker_.size() > 1) {
            out.push_back(space_marker_);
            i += space_marker_.size();
            continue;
        }
        const auto c0 = static_cast<unsigned char>(text[i]);
        std::size_t len = 1;
        if ((c0 & 0x80) == 0) len = 1;
        else if ((c0 & 0xE0) == 0xC0) len = 2;
        else if ((c0 & 0xF0) == 0xE0) len = 3;
        else if ((c0 & 0xF8) == 0xF0) len = 4;
        if (i + len > text.size()) len = 1;
        // Validate continuation bytes; fall back to single byte on malformed UTF-8.
        for (std::size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) {
                len = 1;
                break;
            }
        }
        out.emplace_back(text.substr(i, len));
        i += len;
    }
    return out;
}

std::vector<std::string> Tokenizer::bpe_merge_ranks(std::vector<std::string> symbols) const {
    if (symbols.size() <= 1) return symbols;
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
        if (!found) break;
        symbols[best_i] += symbols[best_i + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return symbols;
}

std::vector<index_t> Tokenizer::encode_gpt2_byte_bpe(const std::string& text) const {
    // Specials are scanned once in encode() for all backends (#44). This method
    // only tokenizes a non-special span.
    std::vector<index_t> ids;
    for (const auto& pretok : gpt2_pretokenize(text)) {
        const std::string mapped = utf8_bytes_to_gpt2_unicode(pretok);
        std::vector<std::string> symbols;
        for (std::size_t i = 0; i < mapped.size();) {
            bool matched = false;
            for (std::size_t len = std::min<std::size_t>(3, mapped.size() - i); len >= 1; --len) {
                const std::string sub = mapped.substr(i, len);
                if (gpt2_tables().decode.find(sub) != gpt2_tables().decode.end()) {
                    symbols.push_back(sub);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                symbols.push_back(mapped.substr(i, 1));
                ++i;
            }
        }
        auto merged = bpe_merge_ranks(std::move(symbols));
        for (const auto& piece : merged) {
            const auto it = token_to_id_.find(piece);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                for (char ch : piece) {
                    const std::string bt = byte_token(static_cast<unsigned char>(ch));
                    const auto bit = token_to_id_.find(bt);
                    ids.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
                }
            }
        }
    }
    return ids;
}

std::vector<index_t> Tokenizer::bpe_scores(std::vector<index_t> tokens) const {
    if (tokens.size() <= 1) return tokens;
    while (tokens.size() > 1) {
        f32 best_score = -1e10f;
        index_t best_id = -1;
        std::size_t best_i = 0;
        bool found = false;
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
            const std::string merged = vocab_[static_cast<std::size_t>(tokens[i])] +
                                       vocab_[static_cast<std::size_t>(tokens[i + 1])];
            const auto it = token_to_id_.find(merged);
            if (it == token_to_id_.end()) continue;
            const f32 score = scores_[static_cast<std::size_t>(it->second)];
            if (!found || score > best_score) {
                best_score = score; best_id = it->second; best_i = i; found = true;
            }
        }
        if (!found) break;
        tokens[best_i] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return tokens;
}

void Tokenizer::append_piece_ids(const std::string& piece, std::vector<index_t>& ids) const {
    const auto it = token_to_id_.find(piece);
    if (it != token_to_id_.end()) { ids.push_back(it->second); return; }
    for (char ch : piece) {
        const std::string bt = byte_token(static_cast<unsigned char>(ch));
        const auto bit = token_to_id_.find(bt);
        ids.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
    }
}

std::vector<index_t> Tokenizer::encode_score_bpe(const std::string& text) const {
    // Align with llama2.c run.c encode (L2C-2, L2C-4):
    // 1) optional dummy prefix as space_marker_ (ASCII " " for llama2.c vocabs)
    // 2) rewrite ' ' -> space_marker_
    // 3) UTF-8 codepoint lookup; if missing, per-byte raw piece then <0xHH> then unk
    // 4) score-based pair merges
    std::string marked;
    marked.reserve(text.size() * 2 + space_marker_.size());
    if (add_dummy_prefix_ && !text.empty()) marked += space_marker_;
    for (char ch : text) {
        if (ch == ' ') marked += space_marker_;
        else marked.push_back(ch);
    }
    std::vector<index_t> pieces;
    for (const auto& symbol : split_utf8_codepoints(marked)) {
        const auto it = token_to_id_.find(symbol);
        if (it != token_to_id_.end()) {
            pieces.push_back(it->second);
            continue;
        }
        // Fallback: each raw byte as a 1-char vocab piece (llama2.c style), else <0xHH>, else unk.
        for (char ch : symbol) {
            const std::string one(1, ch);
            const auto rit = token_to_id_.find(one);
            if (rit != token_to_id_.end()) {
                pieces.push_back(rit->second);
                continue;
            }
            const std::string bt = byte_token(static_cast<unsigned char>(ch));
            const auto bit = token_to_id_.find(bt);
            pieces.push_back(bit != token_to_id_.end() ? bit->second : unk_id_);
        }
    }
    return bpe_scores(std::move(pieces));
}

std::vector<index_t> Tokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<index_t> ids;
    if (add_bos) ids.push_back(bos_id_);

    // Atomic longest-first special matching for ALL backends (#44).
    // special_pieces_ is longest-first, built once in rebuild_specials (C-8).
    auto encode_span = [&](const std::string& span) {
        if (span.empty()) return;
        if (backend_ == TokenizerBackend::Gpt2ByteBpe) {
            auto part = encode_gpt2_byte_bpe(span);
            ids.insert(ids.end(), part.begin(), part.end());
        } else if (backend_ == TokenizerBackend::ScoreBpe) {
            auto part = encode_score_bpe(span);
            ids.insert(ids.end(), part.begin(), part.end());
        } else {
            std::string marked;
            marked.reserve(span.size() * 2 + space_marker_.size());
            if (add_dummy_prefix_ && !span.empty()) marked += space_marker_;
            for (char ch : span) {
                if (ch == ' ') marked += space_marker_;
                else marked.push_back(ch);
            }
            const auto symbols = bpe_merge_ranks(split_to_symbols(marked));
            for (const auto& symbol : symbols) append_piece_ids(symbol, ids);
        }
    };

    std::size_t cursor = 0;
    while (cursor < text.size()) {
        bool ate_special = false;
        for (const auto& sp : special_pieces_) {
            const auto& piece = sp.first;
            if (cursor + piece.size() <= text.size() &&
                text.compare(cursor, piece.size(), piece) == 0) {
                ids.push_back(sp.second);
                cursor += piece.size();
                ate_special = true;
                break;
            }
        }
        if (ate_special) continue;

        std::size_t end = cursor + 1;
        while (end < text.size()) {
            bool at_special = false;
            for (const auto& sp : special_pieces_) {
                if (end + sp.first.size() <= text.size() &&
                    text.compare(end, sp.first.size(), sp.first) == 0) {
                    at_special = true;
                    break;
                }
            }
            if (at_special) break;
            ++end;
        }
        encode_span(text.substr(cursor, end - cursor));
        cursor = end;
    }

    if (add_eos) ids.push_back(eos_id_);
    return ids;
}

std::string Tokenizer::decode(const std::vector<index_t>& tokens, bool skip_special) const {
    if (backend_ == TokenizerBackend::Gpt2ByteBpe) {
        std::string bytes;
        for (index_t id : tokens) {
            if (skip_special && is_special(id)) continue;
            const std::string& piece = token_piece(id);
            // Special tokens with angle brackets: emit UTF-8 text of the piece as-is
            // (ASCII maps 1:1 through GPT-2 for printable range, so byte path is fine too).
            bytes += render_piece_gpt2(piece);
        }
        // bytes is raw UTF-8 payload
        return bytes;
    }
    std::string out;
    for (index_t id : tokens) {
        if (skip_special && is_special(id)) continue;
        out += render_piece_literal(token_piece(id));
    }
    return out;
}

void Tokenizer::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw IoError("unable to open tokenizer file for write: " + path);
    write_bytes(out, kTokenizerMagic, 4);
    write_pod<std::uint32_t>(out, kTokenizerFormatVersion);
    write_pod<std::int64_t>(out, bos_id_);
    write_pod<std::int64_t>(out, eos_id_);
    write_pod<std::int64_t>(out, unk_id_);
    write_pod<std::uint8_t>(out, add_dummy_prefix_ ? 1 : 0);
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(vocab_.size()));
    for (const auto& piece : vocab_) {
        if (piece.size() > 0xFFFFu) throw ValueError("vocab piece too long");
        write_pod<std::uint16_t>(out, static_cast<std::uint16_t>(piece.size()));
        write_bytes(out, piece.data(), piece.size());
    }
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(merges_.size()));
    for (const auto& merge : merges_) {
        const auto left = token_to_id_.find(merge.first);
        const auto right = token_to_id_.find(merge.second);
        if (left == token_to_id_.end() || right == token_to_id_.end())
            throw ValueError("merge references unknown vocab piece");
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(left->second));
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(right->second));
    }
    write_pod<std::uint8_t>(out, scores_.empty() ? 0 : 1);
    if (!scores_.empty()) write_bytes(out, scores_.data(), scores_.size() * sizeof(f32));
    write_pod<std::uint8_t>(out, static_cast<std::uint8_t>(backend_));
    // v4: explicit special id list (sorted for deterministic files)
    std::vector<index_t> specials(special_ids_.begin(), special_ids_.end());
    std::sort(specials.begin(), specials.end());
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(specials.size()));
    for (index_t id : specials) {
        write_pod<std::int64_t>(out, id);
    }
}

Tokenizer Tokenizer::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw IoError("unable to open tokenizer file for read: " + path);
    char magic[4];
    read_bytes(in, magic, 4);
    if (std::memcmp(magic, kTokenizerMagic, 4) != 0) throw IoError("invalid tokenizer magic");
    const auto version = read_pod<std::uint32_t>(in);
    if (version < 1 || version > kTokenizerFormatVersion) throw IoError("unsupported tokenizer format version");
    TokenizerData data;
    data.bos_id = read_pod<std::int64_t>(in);
    data.eos_id = read_pod<std::int64_t>(in);
    data.unk_id = read_pod<std::int64_t>(in);
    if (version >= 2) data.add_dummy_prefix = read_pod<std::uint8_t>(in) != 0;
    const auto vocab_size = read_pod<std::uint32_t>(in);
    data.vocab.reserve(vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        const auto len = read_pod<std::uint16_t>(in);
        std::string piece(len, '\0');
        if (len > 0) read_bytes(in, piece.data(), len);
        data.vocab.push_back(std::move(piece));
    }
    const auto merge_count = read_pod<std::uint32_t>(in);
    data.merges.reserve(merge_count);
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        const auto left = read_pod<std::uint32_t>(in);
        const auto right = read_pod<std::uint32_t>(in);
        if (left >= vocab_size || right >= vocab_size) throw IoError("merge id out of range");
        data.merges.emplace_back(data.vocab[left], data.vocab[right]);
    }
    if (version >= 2) {
        if (read_pod<std::uint8_t>(in) != 0) {
            data.scores.resize(vocab_size);
            read_bytes(in, data.scores.data(), vocab_size * sizeof(f32));
        }
    }
    if (version >= 3) {
        data.backend = static_cast<TokenizerBackend>(read_pod<std::uint8_t>(in));
        data.backend_explicit = true;
    }
    data.format_version = version;
    if (version >= 4) {
        const auto n_special = read_pod<std::uint32_t>(in);
        data.special_ids.reserve(n_special);
        for (std::uint32_t i = 0; i < n_special; ++i) {
            data.special_ids.push_back(read_pod<std::int64_t>(in));
        }
        data.special_ids_explicit = true;
    }
    if (data.merges.empty() && data.scores.empty()) throw IoError("tokenizer file missing merges and scores");
    return from_data(std::move(data));
}

namespace {
void ensure_bytes(std::vector<std::string>& vocab) {
    for (int b = 0; b < 256; ++b) {
        const std::string p = byte_token(static_cast<unsigned char>(b));
        if (std::find(vocab.begin(), vocab.end(), p) == vocab.end()) vocab.push_back(p);
    }
}
}  // namespace

Tokenizer make_tiny_test_tokenizer() {
    std::vector<std::string> vocab = {"<unk>", "<s>", "</s>", "<pad>"};
    for (char c : std::string("abcdefghijklmnopqrstuvwxyz")) vocab.emplace_back(1, c);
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
    for (const auto& m : merges) { ensure(m.first); ensure(m.second); ensure(m.first + m.second); }
    ensure("hello"); ensure("world"); ensure("Ġyou"); ensure("Ġworld");
    TokenizerData data;
    data.vocab = std::move(vocab);
    data.merges = merges;
    data.bos_id = 1; data.eos_id = 2; data.unk_id = 0;
    data.backend = TokenizerBackend::MergeLiteral;
    data.backend_explicit = true;
    return Tokenizer::from_data(std::move(data));
}

Tokenizer make_tiny_sentencepiece_test_tokenizer() {
    TokenizerData data;
    data.vocab = {"<unk>", "<s>", "</s>", "<pad>"};
    for (char c : std::string("abcdefghijklmnopqrstuvwxyz")) data.vocab.emplace_back(1, c);
    data.vocab.emplace_back(kSpaceMarkerSentencePiece);
    ensure_bytes(data.vocab);
    auto ensure = [&](const std::string& piece) {
        if (std::find(data.vocab.begin(), data.vocab.end(), piece) == data.vocab.end()) data.vocab.push_back(piece);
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
    for (const auto& e : extras) { set_score(e, s); s += 1.0f; }
    data.bos_id = 1; data.eos_id = 2; data.unk_id = 0;
    data.add_dummy_prefix = true;
    data.backend = TokenizerBackend::ScoreBpe;
    data.backend_explicit = true;
    return Tokenizer::from_data(std::move(data));
}

Tokenizer make_tiny_gpt2_byte_test_tokenizer() {
    // Minimal GPT-2-style vocab: full byte unicode alphabet + merges for "Hello" / " world" / newline.
    TokenizerData data;
    data.vocab = {"<unk>", "<s>", "</s>"};
    // Add all 256 GPT-2 unicode single-byte pieces
    for (int b = 0; b < 256; ++b) {
        data.vocab.push_back(gpt2_tables().encode[static_cast<unsigned char>(b)]);
    }
    auto ensure = [&](const std::string& piece) {
        if (std::find(data.vocab.begin(), data.vocab.end(), piece) == data.vocab.end()) data.vocab.push_back(piece);
    };
    // Build simple merges for Hello and Ġworld (Ġ is encode[32])
    const std::string G = gpt2_tables().encode[32];
    const std::string NL = gpt2_tables().encode[10];
    // letters
    auto ch = [&](char c) { return gpt2_tables().encode[static_cast<unsigned char>(c)]; };
    std::vector<std::pair<std::string, std::string>> merges = {
        {ch('H'), ch('e')}, {ch('H') + ch('e'), ch('l')}, {ch('H') + ch('e') + ch('l'), ch('l')},
        {ch('H') + ch('e') + ch('l') + ch('l'), ch('o')},
        {G, ch('w')}, {G + ch('w'), ch('o')}, {G + ch('w') + ch('o'), ch('r')},
        {G + ch('w') + ch('o') + ch('r'), ch('l')}, {G + ch('w') + ch('o') + ch('r') + ch('l'), ch('d')},
    };
    for (const auto& m : merges) { ensure(m.first); ensure(m.second); ensure(m.first + m.second); }
    data.merges = merges;
    data.bos_id = 1; data.eos_id = 2; data.unk_id = 0;
    data.backend = TokenizerBackend::Gpt2ByteBpe;
    data.backend_explicit = true;
    data.add_dummy_prefix = false;
    return Tokenizer::from_data(std::move(data));
}

}  // namespace nanollm
