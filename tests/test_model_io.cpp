#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

#include <filesystem>
#include <fstream>

using namespace nanollm;

namespace {

ModelConfig io_config(index_t vocab) {
    ModelConfig c;
    c.dim = 16;
    c.n_layers = 1;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.vocab_size = vocab;
    c.ffn_dim = 32;
    c.context_len = 32;
    c.bos_token_id = 1;
    c.eos_token_id = 2;
    c.unk_token_id = 0;
    return c;
}

}  // namespace

NANOLLM_TEST(model_io_roundtrip_preserves_weights) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = io_config(tok.vocab_size());
    auto weights = make_synthetic_weights(cfg, 123);
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_model_test.nanollm").string();
    save_model(path, cfg, weights);

    auto loaded = load_model(path);
    EXPECT_TRUE(loaded.config.dim == cfg.dim);
    EXPECT_TRUE(loaded.config.vocab_size == cfg.vocab_size);
    EXPECT_NEAR(max_abs_diff(loaded.weights.tok_embeddings, weights.tok_embeddings), 0.0f, 0.0f);
    EXPECT_NEAR(max_abs_diff(loaded.weights.layers[0].wq, weights.layers[0].wq), 0.0f, 0.0f);
    EXPECT_NEAR(max_abs_diff(loaded.weights.lm_head, weights.lm_head), 0.0f, 0.0f);

    auto model = LlamaModel::load(path);
    Tensor logits = model.forward_token(3, 0);
    EXPECT_TRUE(logits.shape() == Shape({cfg.vocab_size}));
    std::filesystem::remove(path);
}

NANOLLM_TEST(model_io_tied_embeddings) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg = io_config(tok.vocab_size());
    cfg.tie_embeddings = true;
    auto weights = make_synthetic_weights(cfg, 9);
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_model_tied.nanollm").string();
    save_model(path, cfg, weights);
    auto loaded = load_model(path);
    EXPECT_TRUE(loaded.config.tie_embeddings);
    for (index_t v = 0; v < cfg.vocab_size; ++v) {
        for (index_t d = 0; d < cfg.dim; ++d) {
            EXPECT_NEAR(loaded.weights.lm_head.at({d, v}), loaded.weights.tok_embeddings.at({v, d}), 0.0f);
        }
    }
    std::filesystem::remove(path);
}

NANOLLM_TEST(model_io_rejects_bad_magic) {
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_bad.nanollm").string();
    {
        std::ofstream out(path, std::ios::binary);
        out << "XXXX";
    }
    EXPECT_THROW(load_model(path));
    std::filesystem::remove(path);
}
