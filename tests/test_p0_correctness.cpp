#include "nanollm/chat.hpp"
#include "nanollm/generate.hpp"
#include "nanollm/model.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/tokenizer.hpp"
#include "nanollm/weights.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace nanollm;

namespace {

ModelConfig small_cfg(const Tokenizer& tok, index_t context = 128) {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = tok.vocab_size();
    cfg.ffn_dim = 32;
    cfg.context_len = context;
    cfg.bos_token_id = tok.bos_id();
    cfg.eos_token_id = tok.eos_id();
    cfg.unk_token_id = tok.unk_id();
    return cfg;
}

}  // namespace

// ---------- LCP / multi-turn KV ----------

NANOLLM_TEST(token_lcp_len_basic_and_edges) {
    EXPECT_TRUE(token_lcp_len({}, {}) == 0);
    EXPECT_TRUE(token_lcp_len({1, 2, 3}, {}) == 0);
    EXPECT_TRUE(token_lcp_len({1, 2, 3}, {1, 2, 9}) == 2);
    EXPECT_TRUE(token_lcp_len({1, 2, 3}, {1, 2, 3, 4}) == 3);
    EXPECT_TRUE(token_lcp_len({5}, {6}) == 0);
}

NANOLLM_TEST(generate_kv_append_matches_full_prefill_greedy) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = small_cfg(tok, 96);
    auto model_a = LlamaModel::with_synthetic_weights(cfg, 42);
    auto model_b = LlamaModel::with_synthetic_weights(cfg, 42);

    GenerateConfig g;
    g.max_new_tokens = 6;
    g.sampler.temperature = 0.0f;
    g.stop_on_eos = false;
    g.add_bos = true;

    // Turn 1 full
    const auto p1 = tok.encode("hello", /*add_bos=*/true, false);
    auto r1a = generate_tokens(model_a, p1, tok.eos_id(), g);
    auto r1b = generate_tokens(model_b, p1, tok.eos_id(), g);
    EXPECT_TRUE(r1a.token_ids == r1b.token_ids);

    // Turn 2: model_a continues with KV; model_b resets and runs full concatenated prompt.
    std::vector<index_t> full = r1a.token_ids;  // prompt+gen
    const auto p2 = tok.encode(" world", /*add_bos=*/false, false);
    full.insert(full.end(), p2.begin(), p2.end());

    GenerateConfig g_app = g;
    g_app.reset_cache = false;
    g_app.add_bos = false;
    auto r2a = generate_tokens(model_a, p2, tok.eos_id(), g_app);

    GenerateConfig g_full = g;
    g_full.reset_cache = true;
    auto r2b = generate_tokens(model_b, full, tok.eos_id(), g_full);

    // Generated tokens after p2 prefill should match full path generations.
    EXPECT_TRUE(r2a.generated_tokens == r2b.generated_tokens);
    for (index_t i = 0; i < r2a.generated_tokens; ++i) {
        const auto ta = r2a.token_ids[static_cast<std::size_t>(r2a.prompt_tokens + i)];
        const auto tb = r2b.token_ids[static_cast<std::size_t>(r2b.prompt_tokens + i)];
        EXPECT_TRUE(ta == tb);
    }
    EXPECT_TRUE(r2a.cache_prefix_tokens == static_cast<index_t>(r1a.token_ids.size()));
    EXPECT_TRUE(model_a.cache().seq_len() == model_b.cache().seq_len());
}

NANOLLM_TEST(generate_kv_append_rejects_overflow) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = small_cfg(tok, 12);
    auto model = LlamaModel::with_synthetic_weights(cfg, 1);
    GenerateConfig g;
    g.max_new_tokens = 2;
    g.sampler.temperature = 0.0f;
    g.stop_on_eos = false;
    const auto p1 = tok.encode("hello", true, false);
    generate_tokens(model, p1, tok.eos_id(), g);
    GenerateConfig g2 = g;
    g2.reset_cache = false;
    // Force huge append that exceeds context
    std::vector<index_t> many(20, tok.unk_id());
    EXPECT_THROW(generate_tokens(model, many, tok.eos_id(), g2));
}

NANOLLM_TEST(chat_incremental_helpers_match_format_chat_chatml) {
    std::vector<ChatMessage> msgs = {{"system", "sys"}, {"user", "hi"}};
    const std::string full = format_chat("chatml", msgs);
    std::string inc = format_chat_system_prefix("chatml", "sys");
    inc += format_chat_user_turn("chatml", "hi");
    EXPECT_TRUE(full == inc);

    // Second turn append
    msgs.push_back({"assistant", "yo"});
    msgs.push_back({"user", "again"});
    const std::string full2 = format_chat("chatml", msgs);
    std::string inc2 = format_chat_system_prefix("chatml", "sys");
    inc2 += format_chat_user_turn("chatml", "hi");
    // After assistant content, full format includes assistant message + im_end
    // Incremental path uses close + next user; content differs by construction for assistant body.
    // Verify helpers are non-empty and well-formed.
    const std::string close = format_chat_assistant_close("chatml");
    EXPECT_TRUE(close.find("im_end") != std::string::npos);
    const std::string u2 = format_chat_user_turn("chatml", "again");
    EXPECT_TRUE(u2.find("again") != std::string::npos);
    EXPECT_TRUE(full2.find("again") != std::string::npos);
    (void)inc2;
}

// ---------- Sliding window + long context ----------

NANOLLM_TEST(sliding_window_changes_logits_past_window) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = small_cfg(tok, 64);
    cfg.n_layers = 1;
    cfg.sliding_window = 4;
    cfg.layer_is_sliding = {1};

    ModelConfig cfg_full = cfg;
    cfg_full.sliding_window = 0;
    cfg_full.layer_is_sliding.clear();

    auto w = make_synthetic_weights(cfg_full, 777);
    // Same weights for both configs
    LlamaModel m_slide(cfg, w);
    LlamaModel m_full(cfg_full, w);

    // Prefill 10 tokens so pos has early history outside window=4
    std::vector<index_t> ids;
    for (index_t i = 0; i < 10; ++i) {
        ids.push_back((i + 3) % tok.vocab_size());
        if (ids.back() == tok.eos_id()) ids.back() = tok.unk_id();
    }
    m_slide.reset_cache();
    m_full.reset_cache();
    Tensor ls, lf;
    for (index_t p = 0; p < 10; ++p) {
        ls = m_slide.forward_token(ids[static_cast<std::size_t>(p)], p);
        lf = m_full.forward_token(ids[static_cast<std::size_t>(p)], p);
    }
    // At pos=9 with window=4, sliding ignores t<6; full sees all — logits should differ
    // (synthetic random weights almost surely produce different scores).
    EXPECT_TRUE(max_abs_diff(ls, lf) > 1e-5f);
}

NANOLLM_TEST(sliding_window_mixed_layers_and_long_context_smoke) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = small_cfg(tok, 80);
    cfg.n_layers = 2;
    cfg.sliding_window = 8;
    cfg.layer_is_sliding = {1, 0};  // layer0 sliding, layer1 full
    ModelConfig dense = cfg;
    dense.sliding_window = 0;
    dense.layer_is_sliding.clear();
    auto w = make_synthetic_weights(dense, 9);
    LlamaModel model(cfg, std::move(w));
    model.reset_cache();
    for (index_t p = 0; p < 40; ++p) {
        const index_t tok_id = (p * 3 + 1) % tok.vocab_size();
        Tensor logits = model.forward_token(tok_id == tok.eos_id() ? tok.unk_id() : tok_id, p);
        EXPECT_TRUE(logits.numel() == cfg.vocab_size);
    }
    EXPECT_TRUE(model.cache().seq_len() == 40);
}

NANOLLM_TEST(sliding_window_zero_means_full_attention) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = small_cfg(tok, 32);
    cfg.sliding_window = 0;
    cfg.layer_is_sliding = {1, 1};  // flags ignored when window==0
    EXPECT_TRUE(!cfg.layer_uses_sliding(0));
    EXPECT_TRUE(!cfg.layer_uses_sliding(1));
}

// ---------- Tokenizer edge cases ----------

NANOLLM_TEST(tokenizer_empty_and_bos_eos_combos) {
    Tokenizer tok = make_tiny_test_tokenizer();
    auto e0 = tok.encode("", false, false);
    EXPECT_TRUE(e0.empty());
    auto e1 = tok.encode("", true, false);
    EXPECT_TRUE(e1.size() == 1 && e1[0] == tok.bos_id());
    auto e2 = tok.encode("", false, true);
    EXPECT_TRUE(e2.size() == 1 && e2[0] == tok.eos_id());
    auto e3 = tok.encode("", true, true);
    EXPECT_TRUE(e3.size() == 2 && e3[0] == tok.bos_id() && e3[1] == tok.eos_id());
    // decode empty
    EXPECT_TRUE(tok.decode({}, true).empty());
}

NANOLLM_TEST(tokenizer_utf8_multibyte_and_invalid_bytes) {
    Tokenizer tok = make_tiny_test_tokenizer();
    // Valid multi-byte UTF-8 (may fall back to bytes / unk depending on vocab)
    const std::string cafe = "caf\xc3\xa9";  // café
    auto ids = tok.encode(cafe, false, false);
    EXPECT_TRUE(!ids.empty());
    // Should not crash; decode returns something
    (void)tok.decode(ids, true);

    // Invalid UTF-8 continuation bytes
    const std::string bad = "a\x80\xbfz";
    auto ids2 = tok.encode(bad, false, false);
    EXPECT_TRUE(!ids2.empty());
    (void)tok.decode(ids2, true);

    // Truncated multi-byte sequence
    const std::string trunc = "x\xc3";
    auto ids3 = tok.encode(trunc, false, false);
    EXPECT_TRUE(!ids3.empty());
}

NANOLLM_TEST(tokenizer_special_ids_out_of_range_safe) {
    Tokenizer tok = make_tiny_test_tokenizer();
    EXPECT_TRUE(!tok.is_special(-1));
    EXPECT_TRUE(!tok.is_special(tok.vocab_size()));
    EXPECT_TRUE(tok.is_special(tok.bos_id()));
    EXPECT_TRUE(tok.is_special(tok.eos_id()));
}

NANOLLM_TEST(tokenizer_repeated_encode_deterministic) {
    Tokenizer tok = make_tiny_test_tokenizer();
    const std::string s = "hello  world\n\tyou";
    const auto a = tok.encode(s, true, false);
    const auto b = tok.encode(s, true, false);
    EXPECT_TRUE(a == b);
}
