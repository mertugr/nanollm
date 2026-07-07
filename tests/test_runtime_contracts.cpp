#include "nanollm/meta.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/runtime.hpp"
#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

using namespace nanollm;

NANOLLM_TEST(runtime_hf_source_requires_model_v2) {
    ModelConfig cfg;
    cfg.dim = 8;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.vocab_size = 16;
    cfg.ffn_dim = 16;
    cfg.context_len = 8;
    cfg.rope_layout = RopeLayout::Half;
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelMeta meta;
    meta.source = "huggingface";
    meta.tokenizer_backend = "gpt2_byte_bpe";
    meta.vocab_size = 0;
    EXPECT_THROW(check_artifact_consistency(cfg, /*model_format_version=*/1, tok, /*tok_ver=*/3, meta));
}

NANOLLM_TEST(runtime_llama2c_source_allows_v2_interleaved) {
    ModelConfig cfg;
    cfg.dim = 8;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.vocab_size = 16;
    cfg.ffn_dim = 16;
    cfg.context_len = 8;
    cfg.rope_layout = RopeLayout::Interleaved;
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelMeta meta;
    meta.source = "llama2c";
    meta.vocab_size = 0;
    check_artifact_consistency(cfg, 2, tok, 4, meta);
}
