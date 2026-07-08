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

    const std::string prompt = "hello";
    auto result = generate_text(model, tok, prompt, gcfg);
    const auto prompt_ids = tok.encode(prompt, /*add_bos=*/true, /*add_eos=*/false);
    EXPECT_TRUE(result.prompt_tokens == static_cast<index_t>(prompt_ids.size()));
    EXPECT_TRUE(result.generated_tokens >= 1);
    EXPECT_TRUE(result.generated_tokens <= 8);
    EXPECT_TRUE(static_cast<index_t>(result.token_ids.size()) ==
                result.prompt_tokens + result.generated_tokens);
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
        EXPECT_TRUE(result.token_ids[i] == prompt_ids[i]);
    }
    EXPECT_TRUE(tok.decode(prompt_ids, true) == prompt);
    const bool stopped_on_eos = result.token_ids.back() == tok.eos_id();
    if (stopped_on_eos) {
        EXPECT_TRUE(result.generated_tokens <= 8);
    } else {
        EXPECT_TRUE(result.generated_tokens == 8);
    }
    EXPECT_TRUE(result.text.size() >= prompt.size());
    EXPECT_TRUE(result.text.compare(0, prompt.size(), prompt) == 0);
}

NANOLLM_TEST(speculative_greedy_matches_target_when_draft_identical) {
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

    auto target = LlamaModel::with_synthetic_weights(cfg, 12345);
    auto draft = LlamaModel::with_synthetic_weights(cfg, 12345);  // identical weights
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 12;
    gcfg.add_bos = true;
    gcfg.stop_on_eos = false;
    gcfg.sampler.temperature = 0.0f;
    gcfg.sampler.seed = 1;
    gcfg.speculative_gamma = 4;

    const std::string prompt = "hello";
    auto baseline = generate_text(target, tok, prompt, gcfg);
    // fresh models for speculative (baseline consumed target cache)
    auto target2 = LlamaModel::with_synthetic_weights(cfg, 12345);
    auto draft2 = LlamaModel::with_synthetic_weights(cfg, 12345);
    auto spec = generate_text_speculative(target2, draft2, tok, prompt, gcfg);
    EXPECT_TRUE(spec.token_ids.size() == baseline.token_ids.size());
    for (std::size_t i = 0; i < baseline.token_ids.size(); ++i) {
        EXPECT_TRUE(spec.token_ids[i] == baseline.token_ids[i]);
    }
    // Identical draft should accept nearly everything proposed.
    EXPECT_TRUE(spec.draft_proposed > 0);
    EXPECT_TRUE(spec.draft_accepted == spec.draft_proposed);
}

NANOLLM_TEST(speculative_with_weaker_draft_runs_and_stays_within_budget) {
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
    ModelConfig dcfg = cfg;
    dcfg.n_layers = 1;

    auto target = LlamaModel::with_synthetic_weights(cfg, 7);
    auto draft = LlamaModel::with_synthetic_weights(dcfg, 99);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 10;
    gcfg.stop_on_eos = false;
    gcfg.sampler.temperature = 0.0f;
    gcfg.speculative_gamma = 3;
    auto spec = generate_text_speculative(target, draft, tok, "hi", gcfg);
    EXPECT_TRUE(spec.generated_tokens == 10);
    EXPECT_TRUE(spec.draft_proposed > 0);
    EXPECT_TRUE(spec.draft_accepted <= spec.draft_proposed);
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
    const std::string prompt = "hello you";
    auto result = generate_text(model, tokenizer, prompt, gcfg);
    const auto prompt_ids = tokenizer.encode(prompt, /*add_bos=*/true, /*add_eos=*/false);
    EXPECT_TRUE(result.prompt_tokens == static_cast<index_t>(prompt_ids.size()));
    EXPECT_TRUE(static_cast<index_t>(result.token_ids.size()) ==
                result.prompt_tokens + result.generated_tokens);
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
        EXPECT_TRUE(result.token_ids[i] == prompt_ids[i]);
    }
    EXPECT_TRUE(tokenizer.decode(prompt_ids, true) == prompt);
    const bool stopped_on_eos = result.token_ids.back() == tokenizer.eos_id();
    if (stopped_on_eos) {
        EXPECT_TRUE(result.generated_tokens >= 1);
        EXPECT_TRUE(result.generated_tokens <= 5);
    } else {
        EXPECT_TRUE(result.generated_tokens == 5);
    }
    EXPECT_TRUE(result.text.compare(0, prompt.size(), prompt) == 0);

    std::filesystem::remove(model_path);
    std::filesystem::remove(tok_path);
}
