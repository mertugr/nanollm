#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

#include <filesystem>
#include <string>
#include <vector>

using namespace nanollm;

namespace {

std::string expected_decode(const Tokenizer& tok, const std::string& text) {
    if (tok.add_dummy_prefix() && !text.empty()) {
        return " " + text;
    }
    return text;
}

void expect_exact_roundtrip(const Tokenizer& tok, const std::string& text) {
    const auto ids = tok.encode(text, /*add_bos=*/false, /*add_eos=*/false);
    const std::string decoded = tok.decode(ids, /*skip_special=*/true);
    EXPECT_TRUE(decoded == expected_decode(tok, text));
}

}  // namespace

NANOLLM_TEST(tokenizer_preserves_single_spaces_exactly) {
    Tokenizer tok = make_tiny_test_tokenizer();
    expect_exact_roundtrip(tok, "hello world");
    expect_exact_roundtrip(tok, "hello you");
    expect_exact_roundtrip(tok, "a b c");
    const std::string hello_world = tok.decode(tok.encode("hello world", false, false), true);
    EXPECT_TRUE(hello_world != "helloworld");
    EXPECT_TRUE(hello_world == "hello world");
}

NANOLLM_TEST(tokenizer_preserves_multiple_leading_trailing_spaces) {
    Tokenizer tok = make_tiny_test_tokenizer();
    expect_exact_roundtrip(tok, "hello  world");
    expect_exact_roundtrip(tok, "hello   you");
    expect_exact_roundtrip(tok, " hello");
    expect_exact_roundtrip(tok, "hello ");
    expect_exact_roundtrip(tok, "  hello  world  ");
    expect_exact_roundtrip(tok, " ");
    expect_exact_roundtrip(tok, "   ");
    expect_exact_roundtrip(tok, "");
}

NANOLLM_TEST(tokenizer_preserves_tabs_and_newlines) {
    Tokenizer tok = make_tiny_test_tokenizer();
    expect_exact_roundtrip(tok, "hello\tworld");
    expect_exact_roundtrip(tok, "hello\nworld");
    expect_exact_roundtrip(tok, "a b\tc\nd");
}

NANOLLM_TEST(tokenizer_encode_decode_with_specials_strips_only_controls) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto ids = tok.encode("hello you", /*add_bos=*/true, /*add_eos=*/true);
    EXPECT_TRUE(ids.size() >= 3);
    EXPECT_TRUE(ids.front() == tok.bos_id());
    EXPECT_TRUE(ids.back() == tok.eos_id());
    EXPECT_TRUE(tok.decode(ids, /*skip_special=*/true) == "hello you");
    EXPECT_TRUE(tok.decode(ids, /*skip_special=*/false) == "<s>hello you</s>");
}

NANOLLM_TEST(tokenizer_space_marker_is_atomic_not_byte_split) {
    Tokenizer tok = make_tiny_test_tokenizer();
    // Use "z" so BPE cannot merge Ġ with the following letter.
    const auto ids = tok.encode("a z", false, false);
    EXPECT_TRUE(ids.size() == 3);
    EXPECT_TRUE(tok.token_piece(ids[0]) == "a");
    EXPECT_TRUE(tok.token_piece(ids[1]) == kSpaceMarkerGpt2);
    EXPECT_TRUE(tok.token_piece(ids[2]) == "z");
    for (index_t id : ids) {
        EXPECT_TRUE(!tok.is_byte_piece(tok.token_piece(id)));
        const std::string& piece = tok.token_piece(id);
        EXPECT_TRUE(piece != "<0xC4>");
        EXPECT_TRUE(piece != "<0xA0>");
    }
    EXPECT_TRUE(tok.decode(ids, true) == "a z");
}

NANOLLM_TEST(tokenizer_byte_fallback_roundtrip) {
    Tokenizer tok = make_tiny_test_tokenizer();
    expect_exact_roundtrip(tok, "z");
    expect_exact_roundtrip(tok, std::string("hello") + "\x01\x02" + "world");
}

NANOLLM_TEST(tokenizer_save_load_roundtrip_exact) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_tok_test.nllmtok").string();
    tok.save(path);
    Tokenizer loaded = Tokenizer::load(path);
    EXPECT_TRUE(loaded.vocab_size() == tok.vocab_size());
    EXPECT_TRUE(loaded.bos_id() == tok.bos_id());
    EXPECT_TRUE(loaded.eos_id() == tok.eos_id());
    EXPECT_TRUE(loaded.unk_id() == tok.unk_id());

    const std::vector<std::string> samples = {
        "hello world",
        "hello you",
        "hello  world",
        " a b c ",
        "hello\tyou\n",
    };
    for (const auto& sample : samples) {
        const auto a = tok.encode(sample, true, true);
        const auto b = loaded.encode(sample, true, true);
        EXPECT_TRUE(a.size() == b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_TRUE(a[i] == b[i]);
        }
        EXPECT_TRUE(tok.decode(a, true) == sample);
        EXPECT_TRUE(loaded.decode(b, true) == sample);
        EXPECT_TRUE(loaded.decode(a, true) == tok.decode(a, true));
    }
    std::filesystem::remove(path);
}

NANOLLM_TEST(tokenizer_special_ids_do_not_include_byte_or_space_marker) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto space_ids = tok.encode(" ", false, false);
    EXPECT_TRUE(space_ids.size() == 1);
    EXPECT_TRUE(!tok.is_special(space_ids[0]));
    EXPECT_TRUE(tok.token_piece(space_ids[0]) == kSpaceMarkerGpt2);

    const auto tab_ids = tok.encode("\t", false, false);
    EXPECT_TRUE(tab_ids.size() == 1);
    EXPECT_TRUE(!tok.is_special(tab_ids[0]));
    EXPECT_TRUE(tok.is_byte_piece(tok.token_piece(tab_ids[0])));
}

NANOLLM_TEST(tokenizer_sentencepiece_preserves_spaces_with_dummy_prefix) {
    Tokenizer tok = make_tiny_sentencepiece_test_tokenizer();
    EXPECT_TRUE(tok.space_marker() == kSpaceMarkerSentencePiece);
    EXPECT_TRUE(tok.uses_score_bpe());
    EXPECT_TRUE(tok.add_dummy_prefix());
    expect_exact_roundtrip(tok, "hello world");
    expect_exact_roundtrip(tok, "hello  world");
    expect_exact_roundtrip(tok, "hello you");
    const std::string decoded = tok.decode(tok.encode("hello world", false, false), true);
    EXPECT_TRUE(decoded == " hello world");
    EXPECT_TRUE(decoded != "helloworld");
    EXPECT_TRUE(decoded != "hello world");  // dummy prefix must remain as leading space
}

NANOLLM_TEST(tokenizer_v2_save_load_preserves_scores_and_prefix_flag) {
    Tokenizer tok = make_tiny_sentencepiece_test_tokenizer();
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_sp_tok.nllmtok").string();
    tok.save(path);
    Tokenizer loaded = Tokenizer::load(path);
    EXPECT_TRUE(loaded.uses_score_bpe());
    EXPECT_TRUE(loaded.add_dummy_prefix());
    EXPECT_TRUE(loaded.space_marker() == kSpaceMarkerSentencePiece);
    const std::string sample = "hello you";
    const auto a = tok.encode(sample, true, true);
    const auto b = loaded.encode(sample, true, true);
    EXPECT_TRUE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(a[i] == b[i]);
    }
    EXPECT_TRUE(loaded.decode(b, true) == expected_decode(loaded, sample));
    std::filesystem::remove(path);
}

NANOLLM_TEST(tokenizer_gpt2_byte_maps_newline_not_glyph) {
    Tokenizer tok = make_tiny_gpt2_byte_test_tokenizer();
    EXPECT_TRUE(tok.uses_gpt2_byte_bpe());
    // encode a string with newline and space
    const std::string text = "Hello\n world";
    const auto ids = tok.encode(text, false, false);
    const std::string decoded = tok.decode(ids, true);
    EXPECT_TRUE(decoded == text);
    EXPECT_TRUE(decoded.find("Ċ") == std::string::npos);
    EXPECT_TRUE(decoded.find('\n') != std::string::npos);
}

NANOLLM_TEST(tokenizer_gpt2_byte_encoder_tables) {
    // newline byte 10 -> Ċ stand-in, and reverse maps back
    const std::string enc = gpt2_byte_encoder(10);
    EXPECT_TRUE(!enc.empty());
    EXPECT_TRUE(enc != "\n");
    // space
    EXPECT_TRUE(gpt2_byte_encoder(32) == std::string(kSpaceMarkerGpt2));
}

// --- Contract tests for known bug classes (M-2 / L2C-2) ---

NANOLLM_TEST(tokenizer_score_bpe_prefers_ascii_space_over_gpt2_marker) {
    // L2C-2: when both " " and Ġ exist, ScoreBpe must use ASCII space (llama2.c).
    TokenizerData data;
    data.vocab = {"<unk>", "<s>", "</s>", "a", "b", " ", std::string(kSpaceMarkerGpt2), "ab"};
    data.scores.assign(data.vocab.size(), -10.0f);
    data.scores[7] = 1.0f;
    data.bos_id = 1;
    data.eos_id = 2;
    data.unk_id = 0;
    data.add_dummy_prefix = true;
    data.backend = TokenizerBackend::ScoreBpe;
    data.backend_explicit = true;
    Tokenizer tok = Tokenizer::from_data(std::move(data));
    EXPECT_TRUE(tok.space_marker() == " ");
    EXPECT_TRUE(tok.space_marker() != kSpaceMarkerGpt2);
    const auto ids = tok.encode("a b", /*add_bos=*/true, /*add_eos=*/false);
    EXPECT_TRUE(!ids.empty());
    EXPECT_TRUE(ids.front() == tok.bos_id());
    for (index_t id : ids) {
        EXPECT_TRUE(tok.token_piece(id) != kSpaceMarkerGpt2);
    }
}

NANOLLM_TEST(tokenizer_gpt2_contract_newline_is_not_visible_glyph) {
    Tokenizer tok = make_tiny_gpt2_byte_test_tokenizer();
    const auto ids = tok.encode("a\nb", false, false);
    const std::string decoded = tok.decode(ids, true);
    EXPECT_TRUE(decoded == "a\nb");
    EXPECT_TRUE(decoded.find("Ċ") == std::string::npos);
}

NANOLLM_TEST(tokenizer_v4_roundtrip_preserves_special_set) {
    Tokenizer tok = make_tiny_test_tokenizer();
    EXPECT_TRUE(tok.is_special(tok.bos_id()));
    EXPECT_TRUE(tok.is_special(tok.eos_id()));
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_tok_v4.nllmtok").string();
    tok.save(path);
    Tokenizer loaded = Tokenizer::load(path);
    EXPECT_TRUE(loaded.format_version() == kTokenizerFormatVersion);
    EXPECT_TRUE(loaded.is_special(loaded.bos_id()));
    EXPECT_TRUE(loaded.is_special(loaded.eos_id()));
    std::filesystem::remove(path);
}

// --- #44: atomic special matching on ScoreBpe / MergeLiteral (not only GPT-2) ---

namespace {

Tokenizer make_score_bpe_with_chat_specials() {
    TokenizerData data;
    data.vocab = {
        "<unk>", "<s>", "</s>",
        "<|user|>", "<|im_start|>", "<|system|>",
        "a", "b", "c", " ", "ab",
    };
    data.scores.assign(data.vocab.size(), -10.0f);
    // Prefer merge of a+b so non-special text still BPE-merges.
    data.scores[10] = 1.0f;  // "ab"
    data.bos_id = 1;
    data.eos_id = 2;
    data.unk_id = 0;
    data.add_dummy_prefix = false;
    data.backend = TokenizerBackend::ScoreBpe;
    data.backend_explicit = true;
    return Tokenizer::from_data(std::move(data));
}

Tokenizer make_merge_literal_with_chat_specials() {
    TokenizerData data;
    data.vocab = {
        "<unk>", "<s>", "</s>",
        "<|user|>", "<|im_start|>", "<|system|>",
        "a", "b", "c", std::string(kSpaceMarkerGpt2), "ab",
    };
    data.merges = {{"a", "b"}};
    data.bos_id = 1;
    data.eos_id = 2;
    data.unk_id = 0;
    data.add_dummy_prefix = false;
    data.backend = TokenizerBackend::MergeLiteral;
    data.backend_explicit = true;
    return Tokenizer::from_data(std::move(data));
}

void expect_atomic_special_at(const Tokenizer& tok, const std::vector<index_t>& ids,
                              std::size_t pos, const std::string& piece) {
    EXPECT_TRUE(pos < ids.size());
    EXPECT_TRUE(tok.token_piece(ids[pos]) == piece);
    EXPECT_TRUE(tok.is_special(ids[pos]));
}

}  // namespace

NANOLLM_TEST(tokenizer_score_bpe_encodes_chat_specials_atomically) {
    Tokenizer tok = make_score_bpe_with_chat_specials();
    EXPECT_TRUE(tok.uses_score_bpe());

    const auto user_only = tok.encode("<|user|>", false, false);
    EXPECT_TRUE(user_only.size() == 1);
    expect_atomic_special_at(tok, user_only, 0, "<|user|>");

    const auto im = tok.encode("<|im_start|>", false, false);
    EXPECT_TRUE(im.size() == 1);
    expect_atomic_special_at(tok, im, 0, "<|im_start|>");

    // Special mid-string: must be a single id, not character-split.
    const auto mid = tok.encode("a<|user|>b", false, false);
    EXPECT_TRUE(mid.size() == 3);
    EXPECT_TRUE(tok.token_piece(mid[0]) == "a");
    expect_atomic_special_at(tok, mid, 1, "<|user|>");
    EXPECT_TRUE(tok.token_piece(mid[2]) == "b");

    // Longest-first: <|im_start|> is one token (not a shorter control prefix).
    const auto mixed = tok.encode("<|im_start|>ab", false, false);
    EXPECT_TRUE(mixed.size() >= 2);
    expect_atomic_special_at(tok, mixed, 0, "<|im_start|>");
    // Remaining "ab" should merge to one piece when score prefers it.
    EXPECT_TRUE(tok.token_piece(mixed[1]) == "ab" || mixed.size() == 3);
}

NANOLLM_TEST(tokenizer_merge_literal_encodes_chat_specials_atomically) {
    Tokenizer tok = make_merge_literal_with_chat_specials();
    EXPECT_TRUE(!tok.uses_score_bpe());
    EXPECT_TRUE(!tok.uses_gpt2_byte_bpe());

    const auto user_only = tok.encode("<|user|>", false, false);
    EXPECT_TRUE(user_only.size() == 1);
    expect_atomic_special_at(tok, user_only, 0, "<|user|>");

    const auto im = tok.encode("<|im_start|>", false, false);
    EXPECT_TRUE(im.size() == 1);
    expect_atomic_special_at(tok, im, 0, "<|im_start|>");

    const auto mid = tok.encode("a<|user|>b", false, false);
    EXPECT_TRUE(mid.size() == 3);
    EXPECT_TRUE(tok.token_piece(mid[0]) == "a");
    expect_atomic_special_at(tok, mid, 1, "<|user|>");
    EXPECT_TRUE(tok.token_piece(mid[2]) == "b");

    const auto prefix = tok.encode("<|system|>ab", false, false);
    expect_atomic_special_at(tok, prefix, 0, "<|system|>");
    EXPECT_TRUE(tok.token_piece(prefix[1]) == "ab");
}
