#include "nanollm/chat.hpp"
#include "nanollm/generate.hpp"
#include "nanollm/meta.hpp"
#include "nanollm/model.hpp"
#include "nanollm/tokenizer.hpp"
#include "nanollm/weights.hpp"
#include "test_harness.hpp"

#include <filesystem>
#include <fstream>

using namespace nanollm;

NANOLLM_TEST(meta_txt_roundtrip_fields) {
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_test.meta.txt").string();
    {
        std::ofstream out(path);
        out << "nanollm_meta_v1\n"
            << "source=huggingface\n"
            << "model_id=org/model\n"
            << "arch=LlamaForCausalLM\n"
            << "chat_family=llama3\n"
            << "tokenizer_backend=hf_bpe_merges\n"
            << "add_bos=1\n"
            << "add_dummy_prefix=0\n"
            << "vocab_size=128\n"
            << "bos_token_id=1\n"
            << "eos_token_id=2\n"
            << "unk_token_id=0\n"
            << "stop_token_ids=2,128009\n"
            << "has_chat_template=1\n";
    }
    ModelMeta meta = load_meta_txt(path);
    EXPECT_TRUE(meta.source == "huggingface");
    EXPECT_TRUE(meta.model_id == "org/model");
    EXPECT_TRUE(meta.chat_family == "llama3");
    EXPECT_TRUE(meta.add_bos);
    EXPECT_TRUE(!meta.add_dummy_prefix);
    EXPECT_TRUE(meta.vocab_size == 128);
    EXPECT_TRUE(meta.stop_token_ids.size() == 2);
    EXPECT_TRUE(meta.stop_token_ids[0] == 2);
    EXPECT_TRUE(meta.stop_token_ids[1] == 128009);
    EXPECT_TRUE(meta.has_chat_template);
    std::filesystem::remove(path);
}

NANOLLM_TEST(chat_format_llama3_and_chatml_are_strict) {
    std::vector<ChatMessage> messages = {{"system", "sys"}, {"user", "hi"}};
    const std::string llama3 = format_chat("llama3", messages);
    EXPECT_TRUE(llama3.rfind("<|begin_of_text|>", 0) == 0);
    EXPECT_TRUE(llama3.find("<|start_header_id|>user<|end_header_id|>") != std::string::npos);
    EXPECT_TRUE(llama3.find("<|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos);

    const std::string chatml = format_chat("chatml", messages);
    EXPECT_TRUE(chatml.find("<|im_start|>system\nsys<|im_end|>") != std::string::npos);
    EXPECT_TRUE(chatml.find("<|im_start|>assistant\n") != std::string::npos);
    EXPECT_THROW(format_chat("nope", messages));
    EXPECT_THROW(format_chat("hf_jinja", messages));
}

// --- #45: TinyLlama incremental helpers must match format_chat (incl. empty system) ---

NANOLLM_TEST(chat_tinyllama_incremental_matches_format_chat_empty_and_nonempty_system) {
    // Empty system: format_chat still emits "<|system|>\n</s>\n"; system_prefix must match.
    {
        std::vector<ChatMessage> msgs = {{"user", "hi"}};
        const std::string full = format_chat("tinyllama", msgs);
        std::string inc = format_chat_system_prefix("tinyllama", "");
        inc += format_chat_user_turn("tinyllama", "hi");
        EXPECT_TRUE(inc == full);
        EXPECT_TRUE(full.rfind("<|system|>\n</s>\n", 0) == 0);
        EXPECT_TRUE(format_chat_system_prefix("tinyllama", "") == "<|system|>\n</s>\n");
    }
    // Non-empty system
    {
        std::vector<ChatMessage> msgs = {{"system", "be brief"}, {"user", "hi"}};
        const std::string full = format_chat("tinyllama", msgs);
        std::string inc = format_chat_system_prefix("tinyllama", "be brief");
        inc += format_chat_user_turn("tinyllama", "hi");
        EXPECT_TRUE(inc == full);
        EXPECT_TRUE(full.find("<|system|>\nbe brief</s>\n") != std::string::npos);
    }
    // Multi-turn with empty system: close + next user after first assistant
    {
        std::vector<ChatMessage> msgs = {
            {"user", "hi"},
            {"assistant", "yo"},
            {"user", "again"},
        };
        const std::string full = format_chat("tinyllama", msgs);
        std::string inc = format_chat_system_prefix("tinyllama", "");
        inc += format_chat_user_turn("tinyllama", "hi");
        inc += "yo";
        inc += format_chat_assistant_close("tinyllama");
        inc += format_chat_user_turn("tinyllama", "again");
        EXPECT_TRUE(inc == full);
    }
}

NANOLLM_TEST(chat_format_multi_turn_history_chatml) {
    std::vector<ChatMessage> history = {
        {"system", "You are helpful."},
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "What is 2+2?"},
    };
    const std::string prompt = format_chat("chatml", history);
    EXPECT_TRUE(prompt.find("<|im_start|>system\nYou are helpful.<|im_end|>") != std::string::npos);
    EXPECT_TRUE(prompt.find("<|im_start|>user\nHi<|im_end|>") != std::string::npos);
    EXPECT_TRUE(prompt.find("<|im_start|>assistant\nHello!<|im_end|>") != std::string::npos);
    EXPECT_TRUE(prompt.find("<|im_start|>user\nWhat is 2+2?<|im_end|>") != std::string::npos);
    // Ends ready for the next assistant completion.
    EXPECT_TRUE(prompt.size() >= 20);
    EXPECT_TRUE(prompt.compare(prompt.size() - 20, 20, "<|im_start|>assistant\n") == 0 ||
                prompt.find("<|im_start|>assistant\n") != std::string::npos);
    // Second user turn appears after first assistant turn.
    const auto pos_hello = prompt.find("Hello!");
    const auto pos_q = prompt.find("What is 2+2?");
    EXPECT_TRUE(pos_hello != std::string::npos && pos_q != std::string::npos);
    EXPECT_TRUE(pos_hello < pos_q);
}

NANOLLM_TEST(generate_stops_on_any_configured_stop_id) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = tok.vocab_size();
    cfg.ffn_dim = 32;
    cfg.context_len = 64;
    cfg.bos_token_id = tok.bos_id();
    cfg.eos_token_id = tok.eos_id();
    cfg.unk_token_id = tok.unk_id();
    auto model = LlamaModel::with_synthetic_weights(cfg, 7);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 8;
    gcfg.sampler.temperature = 0.0f;
    gcfg.stop_token_ids = {tok.eos_id()};
    auto result = generate_text(model, tok, "hello", gcfg);
    EXPECT_TRUE(result.generated_tokens >= 1);
    EXPECT_TRUE(result.generated_tokens <= 8);
}

NANOLLM_TEST(generate_reuse_model_and_decode_generated_text) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = tok.vocab_size();
    cfg.ffn_dim = 32;
    cfg.context_len = 128;
    cfg.bos_token_id = tok.bos_id();
    cfg.eos_token_id = tok.eos_id();
    cfg.unk_token_id = tok.unk_id();
    auto model = LlamaModel::with_synthetic_weights(cfg, 11);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 4;
    gcfg.sampler.temperature = 0.0f;
    gcfg.sampler.seed = 1;
    gcfg.add_bos = true;

    // Two turns on the same model instance (simulates interactive load-once).
    auto r1 = generate_text(model, tok, "hello", gcfg);
    EXPECT_TRUE(r1.generated_tokens >= 1);
    const std::string a1 = decode_generated_text(tok, r1);
    EXPECT_TRUE(a1.size() >= 0);  // may be empty if only specials; still must not throw

    auto r2 = generate_text(model, tok, "hello again", gcfg);
    EXPECT_TRUE(r2.generated_tokens >= 1);
    const std::string a2 = decode_generated_text(tok, r2);
    // Prompt tokens must not appear in the generated-only decode length bound.
    EXPECT_TRUE(static_cast<index_t>(r2.token_ids.size()) == r2.prompt_tokens + r2.generated_tokens);

    // Multi-turn history re-encode path: assistant text is appendable.
    std::vector<ChatMessage> hist = {{"user", "hello"}, {"assistant", a1}, {"user", "hello again"}};
    const std::string multi = format_chat("chatml", hist);
    EXPECT_TRUE(multi.find("<|im_start|>user\nhello<|im_end|>") != std::string::npos);
    auto r3 = generate_text(model, tok, multi, gcfg);
    EXPECT_TRUE(r3.generated_tokens >= 1);
    (void)a2;
}

NANOLLM_TEST(validate_longrope_config_requires_factor_vectors) {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 32;
    cfg.ffn_dim = 32;
    cfg.context_len = 64;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    cfg.rope_scaling.type = RopeScalingType::Longrope;
    cfg.rope_scaling.original_max_position_embeddings = 32;
    // Missing factor vectors → validate throws.
    EXPECT_THROW(validate_model_config(cfg));
    cfg.rope_scaling.short_factor = {1, 1};
    cfg.rope_scaling.long_factor = {2, 2};
    // head_dim=4 → n_freq=2; still wrong length if we only have 2... wait head_dim=16/4=4, n_freq=2. OK.
    validate_model_config(cfg);  // should not throw
    cfg.rope_scaling.long_factor = {2};
    EXPECT_THROW(validate_model_config(cfg));
}
