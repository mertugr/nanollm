#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

#include <filesystem>
#include <string>

using namespace nanollm;

NANOLLM_TEST(tokenizer_encode_decode_roundtrip_hello_you) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto ids = tok.encode("hello you", /*add_bos=*/true, /*add_eos=*/true);
    EXPECT_TRUE(!ids.empty());
    EXPECT_TRUE(ids.front() == tok.bos_id());
    EXPECT_TRUE(ids.back() == tok.eos_id());
    const std::string text = tok.decode(ids, /*skip_special=*/true);
    EXPECT_TRUE(text == "hello you" || (text.find("hello") != std::string::npos && text.find("you") != std::string::npos));
}

NANOLLM_TEST(tokenizer_byte_fallback_and_unk) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto ids = tok.encode("z", false, false);
    EXPECT_TRUE(ids.size() == 1);
    const std::string piece = tok.token_piece(ids[0]);
    EXPECT_TRUE(piece == "z" || piece.rfind("<0x", 0) == 0 || ids[0] == tok.unk_id());
}

NANOLLM_TEST(tokenizer_save_load_roundtrip) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_tok_test.nllmtok").string();
    tok.save(path);
    Tokenizer loaded = Tokenizer::load(path);
    EXPECT_TRUE(loaded.vocab_size() == tok.vocab_size());
    EXPECT_TRUE(loaded.bos_id() == tok.bos_id());
    const auto a = tok.encode("hello you", true, false);
    const auto b = loaded.encode("hello you", true, false);
    EXPECT_TRUE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(a[i] == b[i]);
    }
    EXPECT_TRUE(loaded.decode(a, true) == tok.decode(a, true));
    std::filesystem::remove(path);
}
