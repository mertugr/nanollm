#include "nanollm/generate.hpp"
#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/sampler.hpp"
#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <filesystem>

using namespace nanollm;

NANOLLM_TEST(sampler_argmax_and_greedy_temperature_zero) {
    Tensor logits = Tensor::from_vector({4}, {0.1f, 2.5f, 2.5f, -1.0f});
    EXPECT_TRUE(Sampler::argmax(logits) == 1);  // lowest index on tie
    Sampler s(SamplerConfig{0.0f, 0, 1.0f, 1});
    EXPECT_TRUE(s.sample(logits) == 1);
}

NANOLLM_TEST(sampler_is_deterministic_with_seed) {
    Tensor logits = Tensor::from_vector({5}, {0.2f, 0.5f, 0.1f, 1.2f, -0.3f});
    Sampler a(SamplerConfig{0.9f, 3, 0.9f, 123});
    Sampler b(SamplerConfig{0.9f, 3, 0.9f, 123});
    Sampler c(SamplerConfig{0.9f, 3, 0.9f, 999});
    const index_t ta = a.sample(logits);
    const index_t tb = b.sample(logits);
    const index_t tc = c.sample(logits);
    EXPECT_TRUE(ta == tb);
    EXPECT_TRUE(ta >= 0 && ta < 5);
    EXPECT_TRUE(tc >= 0 && tc < 5);
}

NANOLLM_TEST(generate_tokens_respects_max_and_eos_behavior) {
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

    auto model = LlamaModel::with_synthetic_weights(cfg, 42);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 8;
    gcfg.add_bos = true;
    gcfg.stop_on_eos = true;
    gcfg.sampler.temperature = 0.0f;
    gcfg.sampler.seed = 1;

    auto result = generate_text(model, tok, "hello", gcfg);
    EXPECT_TRUE(result.prompt_tokens >= 1);
    EXPECT_TRUE(result.generated_tokens >= 1);
    EXPECT_TRUE(result.generated_tokens <= 8);
    EXPECT_TRUE(static_cast<index_t>(result.token_ids.size()) ==
                result.prompt_tokens + result.generated_tokens);
    EXPECT_TRUE(!result.text.empty());
}

NANOLLM_TEST(generate_end_to_end_from_saved_files) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = tok.vocab_size();
    cfg.ffn_dim = 32;
    cfg.context_len = 64;
    cfg.bos_token_id = tok.bos_id();
    cfg.eos_token_id = tok.eos_id();
    cfg.unk_token_id = tok.unk_id();
    auto weights = make_synthetic_weights(cfg, 7);

    const auto model_path = (std::filesystem::temp_directory_path() / "nanollm_e2e.nanollm").string();
    const auto tok_path = (std::filesystem::temp_directory_path() / "nanollm_e2e.nllmtok").string();
    save_model(model_path, cfg, weights);
    tok.save(tok_path);

    auto model = LlamaModel::load(model_path);
    auto tokenizer = Tokenizer::load(tok_path);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 5;
    gcfg.sampler.temperature = 0.0f;
    auto result = generate_text(model, tokenizer, "hello you", gcfg);
    EXPECT_TRUE(result.generated_tokens == 5 ||
                (!result.token_ids.empty() && result.token_ids.back() == tokenizer.eos_id()));

    std::filesystem::remove(model_path);
    std::filesystem::remove(tok_path);
}
