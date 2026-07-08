#include "nanollm/kv_cache.hpp"
#include "nanollm/weights.hpp"
#include "test_harness.hpp"

using namespace nanollm;

namespace {

ModelConfig tiny_config() {
    ModelConfig c;
    c.dim = 8;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.vocab_size = 16;
    c.ffn_dim = 16;
    c.context_len = 8;
    c.rope_theta = 10000.0f;
    c.norm_eps = 1e-5f;
    return c;
}

}  // namespace

NANOLLM_TEST(kv_cache_rewind_truncates_seq_len) {
    ModelConfig cfg;
    cfg.dim = 8;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 16;
    cfg.ffn_dim = 16;
    cfg.context_len = 32;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    KVCache cache(cfg, 16);
    const index_t hd = cfg.head_dim();
    Tensor k = Tensor::zeros({cfg.n_kv_heads, hd});
    Tensor v = Tensor::zeros({cfg.n_kv_heads, hd});
    cache.write(0, 0, k, v);
    cache.commit(0);
    cache.write(0, 1, k, v);
    cache.commit(1);
    EXPECT_TRUE(cache.seq_len() == 2);
    cache.rewind(1);
    EXPECT_TRUE(cache.seq_len() == 1);
    cache.rewind(0);
    EXPECT_TRUE(cache.seq_len() == 0);
    EXPECT_THROW(cache.rewind(1));
}

NANOLLM_TEST(kv_cache_write_prefix_commit) {
    const ModelConfig cfg = tiny_config();
    KVCache cache(cfg, cfg.context_len);
    EXPECT_TRUE(cache.seq_len() == 0);

    Tensor k0 = Tensor::full({cfg.n_kv_heads, cfg.head_dim()}, 1.0f);
    Tensor v0 = Tensor::full({cfg.n_kv_heads, cfg.head_dim()}, 2.0f);
    cache.write(0, 0, k0, v0);
    cache.write(1, 0, k0, v0);

    Tensor kp = cache.k_upto(0, 0);
    EXPECT_TRUE(kp.shape() == Shape({1, cfg.n_kv_heads, cfg.head_dim()}));
    EXPECT_NEAR(kp.at({0, 0, 0}), 1.0f, 0.0f);
    EXPECT_NEAR(cache.v_upto(1, 0).at({0, 1, 0}), 2.0f, 0.0f);

    cache.commit(0);
    EXPECT_TRUE(cache.seq_len() == 1);
    EXPECT_THROW(cache.commit(0));

    Tensor k1 = Tensor::full({cfg.n_kv_heads, cfg.head_dim()}, 3.0f);
    Tensor v1 = Tensor::full({cfg.n_kv_heads, cfg.head_dim()}, 4.0f);
    cache.write(0, 1, k1, v1);
    auto prefix = cache.k_upto(0, 1);
    EXPECT_TRUE(prefix.shape() == Shape({2, cfg.n_kv_heads, cfg.head_dim()}));
    EXPECT_NEAR(prefix.at({0, 0, 0}), 1.0f, 0.0f);
    EXPECT_NEAR(prefix.at({1, 0, 0}), 3.0f, 0.0f);
    cache.commit(1);
    EXPECT_TRUE(cache.seq_len() == 2);
}

NANOLLM_TEST(kv_cache_rejects_bad_inputs) {
    const ModelConfig cfg = tiny_config();
    KVCache cache(cfg, cfg.context_len);
    Tensor bad = Tensor::zeros({cfg.n_kv_heads, cfg.head_dim() + 1});
    Tensor ok = Tensor::zeros({cfg.n_kv_heads, cfg.head_dim()});
    EXPECT_THROW(cache.write(0, 0, bad, ok));
    EXPECT_THROW(cache.write(9, 0, ok, ok));
    EXPECT_THROW(cache.write(0, 1, ok, ok));
    EXPECT_THROW(cache.commit(1));
    cache.reset();
    EXPECT_TRUE(cache.seq_len() == 0);
}

NANOLLM_TEST(kv_cache_write_range_and_commit_range) {
    const ModelConfig cfg = tiny_config();
    KVCache cache(cfg, cfg.context_len);
    const index_t hd = cfg.head_dim();
    const index_t T = 3;
    Tensor k = Tensor::empty({T, cfg.n_kv_heads, hd});
    Tensor v = Tensor::empty({T, cfg.n_kv_heads, hd});
    k.fill(1.5f);
    v.fill(2.5f);
    k.at({1, 0, 0}) = 9.0f;
    cache.write_range(0, 0, k, v);
    cache.write_range(1, 0, k, v);
    auto kup = cache.k_upto(0, 2);
    EXPECT_TRUE(kup.shape() == Shape({3, cfg.n_kv_heads, hd}));
    EXPECT_NEAR(kup.at({1, 0, 0}), 9.0f, 0.0f);
    EXPECT_NEAR(cache.v_slice(0, 1, 2).at({0, 0, 0}), 2.5f, 0.0f);
    cache.commit_range(0, T);
    EXPECT_TRUE(cache.seq_len() == T);
    EXPECT_THROW(cache.write_range(0, 0, k, v));  // pos_start must equal seq_len
}
