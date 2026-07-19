#include "nanollm/model.hpp"
#include "nanollm/ops.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <cstdlib>
#include <vector>

using namespace nanollm;

namespace {

ModelConfig tiny_config(index_t n_layers = 1) {
    ModelConfig c;
    c.dim = 8;
    c.n_layers = n_layers;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.vocab_size = 12;
    c.ffn_dim = 16;
    c.context_len = 8;
    c.rope_theta = 10000.0f;
    c.norm_eps = 1e-5f;
    return c;
}

Tensor matvec_ref(const Tensor& x, const Tensor& w) {
    return matmul_naive(x.view({1, x.numel()}), w).view({w.size(1)});
}

void rope_ref(std::vector<f32>& vec, index_t head_dim, index_t pos, f32 theta) {
    for (index_t i = 0; i < head_dim; i += 2) {
        const f32 freq = 1.0f / std::pow(theta, static_cast<f32>(i) / static_cast<f32>(head_dim));
        const f32 angle = static_cast<f32>(pos) * freq;
        const f32 c = std::cos(angle);
        const f32 s = std::sin(angle);
        const f32 x0 = vec[static_cast<std::size_t>(i)];
        const f32 x1 = vec[static_cast<std::size_t>(i + 1)];
        vec[static_cast<std::size_t>(i)] = x0 * c - x1 * s;
        vec[static_cast<std::size_t>(i + 1)] = x0 * s + x1 * c;
    }
}

Tensor rmsnorm_ref(const Tensor& x, const Tensor& w, f32 eps) {
    return rmsnorm(x, w, eps);
}

Tensor attention_ref(const Tensor& x,
                     const TransformerLayerWeights& weights,
                     const ModelConfig& config,
                     index_t pos,
                     const std::vector<std::vector<f32>>& k_hist,
                     const std::vector<std::vector<f32>>& v_hist) {
    const index_t dim = config.dim;
    const index_t head_dim = config.head_dim();
    const index_t n_heads = config.n_heads;
    const index_t n_kv = config.n_kv_heads;
    const index_t groups = config.kv_head_groups();
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(head_dim));

    Tensor xn = rmsnorm_ref(x, weights.attn_norm, config.norm_eps);
    Tensor q = matvec_ref(xn, weights.wq);
    Tensor k = matvec_ref(xn, weights.wk);
    Tensor v = matvec_ref(xn, weights.wv);

    auto qv = q.to_vector();
    auto kv = k.to_vector();
    auto vv = v.to_vector();
    for (index_t h = 0; h < n_heads; ++h) {
        std::vector<f32> head(qv.begin() + h * head_dim, qv.begin() + (h + 1) * head_dim);
        rope_ref(head, head_dim, pos, config.rope_theta);
        for (index_t d = 0; d < head_dim; ++d) {
            qv[static_cast<std::size_t>(h * head_dim + d)] = head[static_cast<std::size_t>(d)];
        }
    }
    for (index_t h = 0; h < n_kv; ++h) {
        std::vector<f32> head(kv.begin() + h * head_dim, kv.begin() + (h + 1) * head_dim);
        rope_ref(head, head_dim, pos, config.rope_theta);
        for (index_t d = 0; d < head_dim; ++d) {
            kv[static_cast<std::size_t>(h * head_dim + d)] = head[static_cast<std::size_t>(d)];
        }
    }

    std::vector<std::vector<f32>> ks = k_hist;
    std::vector<std::vector<f32>> vs = v_hist;
    ks.push_back(kv);
    vs.push_back(vv);
    const index_t tlen = static_cast<index_t>(ks.size());

    std::vector<f32> attn(static_cast<std::size_t>(n_heads * head_dim), 0.0f);
    for (index_t h = 0; h < n_heads; ++h) {
        const index_t kv_h = h / groups;
        std::vector<f32> scores(static_cast<std::size_t>(tlen));
        f32 max_s = -1e30f;
        for (index_t t = 0; t < tlen; ++t) {
            f32 dot = 0.0f;
            for (index_t d = 0; d < head_dim; ++d) {
                dot += qv[static_cast<std::size_t>(h * head_dim + d)] *
                       ks[static_cast<std::size_t>(t)][static_cast<std::size_t>(kv_h * head_dim + d)];
            }
            scores[static_cast<std::size_t>(t)] = dot * scale;
            max_s = std::max(max_s, scores[static_cast<std::size_t>(t)]);
        }
        f32 sum = 0.0f;
        for (index_t t = 0; t < tlen; ++t) {
            scores[static_cast<std::size_t>(t)] = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
            sum += scores[static_cast<std::size_t>(t)];
        }
        for (index_t t = 0; t < tlen; ++t) {
            const f32 p = scores[static_cast<std::size_t>(t)] / sum;
            for (index_t d = 0; d < head_dim; ++d) {
                attn[static_cast<std::size_t>(h * head_dim + d)] +=
                    p * vs[static_cast<std::size_t>(t)][static_cast<std::size_t>(kv_h * head_dim + d)];
            }
        }
    }

    Tensor attn_t = Tensor::from_vector({dim}, attn);
    Tensor proj = matvec_ref(attn_t, weights.wo);
    return add(x, proj);
}

Tensor ffn_ref(const Tensor& x, const TransformerLayerWeights& weights, const ModelConfig& config) {
    Tensor xn = rmsnorm_ref(x, weights.ffn_norm, config.norm_eps);
    Tensor gate = silu(matvec_ref(xn, weights.w_gate));
    Tensor up = matvec_ref(xn, weights.w_up);
    Tensor hidden = mul(gate, up);
    Tensor down = matvec_ref(hidden, weights.w_down);
    return add(x, down);
}

}  // namespace

NANOLLM_TEST(model_synthetic_weights_validate) {
    const ModelConfig cfg = tiny_config(2);
    ModelWeights w = make_synthetic_weights(cfg, 123);
    w.validate(cfg);
    EXPECT_TRUE(static_cast<index_t>(w.layers.size()) == 2);
    EXPECT_THROW(validate_model_config(ModelConfig{}));
}

NANOLLM_TEST(model_swiglu_matches_reference) {
    const ModelConfig cfg = tiny_config(1);
    auto weights = make_synthetic_weights(cfg, 7);
    auto scratch = ForwardScratch::make(cfg);
    Tensor x = Tensor::empty({cfg.dim});
    fill_synthetic(x, 99, 0.5f);

    Tensor out;
    swiglu_ffn(x, weights.layers[0], cfg, scratch, out);
    Tensor ref = ffn_ref(x, weights.layers[0], cfg);
    EXPECT_NEAR(max_abs_diff(out, ref), 0.0f, 1e-5f);
}

NANOLLM_TEST(model_single_layer_attention_matches_reference) {
    const ModelConfig cfg = tiny_config(1);
    auto model = LlamaModel::with_synthetic_weights(cfg, 42);
    const auto& layer = model.weights().layers[0];
    auto scratch = ForwardScratch::make(cfg);

    Tensor x0 = Tensor::empty({cfg.dim});
    Tensor x1 = Tensor::empty({cfg.dim});
    fill_synthetic(x0, 1, 0.3f);
    fill_synthetic(x1, 2, 0.3f);

    std::vector<std::vector<f32>> k_hist;
    std::vector<std::vector<f32>> v_hist;

    Tensor out0;
    attention_decode(x0, layer, cfg, 0, 0, model.cache(), scratch, out0);
    Tensor ref0 = attention_ref(x0, layer, cfg, 0, k_hist, v_hist);
    EXPECT_NEAR(max_abs_diff(out0, ref0), 0.0f, 1e-5f);

    // Rebuild history from cache written values.
    auto k0 = model.cache().k_upto(0, 0).to_vector();
    auto v0 = model.cache().v_upto(0, 0).to_vector();
    k_hist.push_back(std::vector<f32>(k0.begin(), k0.end()));
    v_hist.push_back(std::vector<f32>(v0.begin(), v0.end()));
    model.cache().commit(0);

    Tensor out1;
    attention_decode(x1, layer, cfg, 0, 1, model.cache(), scratch, out1);
    Tensor ref1 = attention_ref(x1, layer, cfg, 1, k_hist, v_hist);
    EXPECT_NEAR(max_abs_diff(out1, ref1), 0.0f, 2e-5f);
    model.cache().commit(1);
    EXPECT_TRUE(model.cache().seq_len() == 2);
}

NANOLLM_TEST(model_block_and_token_decode_smoke) {
    const ModelConfig cfg = tiny_config(2);
    auto model = LlamaModel::with_synthetic_weights(cfg, 11);

    Tensor x = Tensor::empty({cfg.dim});
    fill_synthetic(x, 5, 0.2f);
    Tensor layer_out = model.forward_layer(0, x, 0);
    EXPECT_TRUE(layer_out.shape() == Shape({cfg.dim}));
    EXPECT_TRUE(std::isfinite(layer_out[0]));
    // Second layer at same pos before commit.
    Tensor layer_out2 = model.forward_layer(1, layer_out, 0);
    EXPECT_TRUE(std::isfinite(layer_out2[0]));
    model.cache().commit(0);

    model.reset_cache();
    Tensor logits0 = model.forward_token(3, 0);
    EXPECT_TRUE(logits0.shape() == Shape({cfg.vocab_size}));
    EXPECT_TRUE(model.cache().seq_len() == 1);
    Tensor logits1 = model.forward_token(7, 1);
    EXPECT_TRUE(logits1.shape() == Shape({cfg.vocab_size}));
    EXPECT_TRUE(model.cache().seq_len() == 2);
    EXPECT_TRUE(max_abs_diff(logits0, logits1) > 0.0f);

    EXPECT_THROW(model.forward_token(0, 1));  // pos must equal seq_len (2)
    EXPECT_THROW(model.forward_token(99, 2));
}

NANOLLM_TEST(model_gqa_multi_step_determinism) {
    const ModelConfig cfg = tiny_config(1);
    auto model = LlamaModel::with_synthetic_weights(cfg, 1234);
    std::vector<Tensor> logits;
    for (index_t pos = 0; pos < 4; ++pos) {
        logits.push_back(model.forward_token(pos % cfg.vocab_size, pos));
    }

    auto model2 = LlamaModel::with_synthetic_weights(cfg, 1234);
    for (index_t pos = 0; pos < 4; ++pos) {
        Tensor y = model2.forward_token(pos % cfg.vocab_size, pos);
        EXPECT_NEAR(max_abs_diff(y, logits[static_cast<std::size_t>(pos)]), 0.0f, 0.0f);
    }

    // Cached decode at pos=3 must depend on prior tokens.
    auto model3 = LlamaModel::with_synthetic_weights(cfg, 1234);
    model3.forward_token(0, 0);
    model3.forward_token(1, 1);
    model3.forward_token(2, 2);
    Tensor alt = model3.forward_token(5, 3);
    EXPECT_TRUE(max_abs_diff(alt, logits[3]) > 0.0f);
}

NANOLLM_TEST(model_full_block_matches_attention_plus_ffn_reference) {
    const ModelConfig cfg = tiny_config(1);
    auto model = LlamaModel::with_synthetic_weights(cfg, 77);
    const auto& layer = model.weights().layers[0];

    Tensor x = Tensor::empty({cfg.dim});
    fill_synthetic(x, 8, 0.4f);

    Tensor out = model.forward_layer(0, x, 0);

    std::vector<std::vector<f32>> kh, vh;
    Tensor attn = attention_ref(x, layer, cfg, 0, kh, vh);
    Tensor ref = ffn_ref(attn, layer, cfg);
    EXPECT_NEAR(max_abs_diff(out, ref), 0.0f, 2e-5f);
}

NANOLLM_TEST(model_qkv_bias_changes_logits_vs_zero_bias) {
    ModelConfig cfg = tiny_config(1);
    cfg.has_qkv_bias = false;
    ModelWeights w = make_synthetic_weights(cfg, 11);
    // Attach non-zero biases and enable the flag.
    const index_t q_dim = cfg.n_heads * cfg.head_dim();
    const index_t kv_dim = cfg.n_kv_heads * cfg.head_dim();
    for (auto& layer : w.layers) {
        layer.bq = Tensor::empty({q_dim});
        layer.bk = Tensor::empty({kv_dim});
        layer.bv = Tensor::empty({kv_dim});
        fill_synthetic(layer.bq, 1, 0.1f);
        fill_synthetic(layer.bk, 2, 0.1f);
        fill_synthetic(layer.bv, 3, 0.1f);
    }
    cfg.has_qkv_bias = true;
    w.validate(cfg);
    LlamaModel with_bias(cfg, w);

    ModelConfig cfg0 = tiny_config(1);
    cfg0.has_qkv_bias = false;
    ModelWeights w0 = make_synthetic_weights(cfg0, 11);
    LlamaModel no_bias(cfg0, w0);

    Tensor a = with_bias.forward_token(1, 0);
    Tensor b = no_bias.forward_token(1, 0);
    // Same W matrices, different bias application → logits should differ.
    EXPECT_TRUE(max_abs_diff(a, b) > 1e-4f);
}

NANOLLM_TEST(model_batch_prefill_matches_token_loop) {
    ModelConfig cfg = tiny_config(2);
    cfg.context_len = 16;
    auto batch = LlamaModel::with_synthetic_weights(cfg, 42);
    auto loop = LlamaModel::with_synthetic_weights(cfg, 42);

    const std::vector<index_t> tokens = {1, 3, 5, 7, 2, 4};
    Tensor y_batch = batch.forward_tokens(tokens, 0);

    Tensor y_loop;
    for (index_t i = 0; i < static_cast<index_t>(tokens.size()); ++i) {
        y_loop = loop.forward_token(tokens[static_cast<std::size_t>(i)], i);
    }
    EXPECT_TRUE(batch.cache().seq_len() == static_cast<index_t>(tokens.size()));
    EXPECT_TRUE(loop.cache().seq_len() == static_cast<index_t>(tokens.size()));
    EXPECT_NEAR(max_abs_diff(y_batch, y_loop), 0.0f, 2e-4f);

    // Decode one more token after batch prefill must match sequential path.
    Tensor nb = batch.forward_token(9, batch.cache().seq_len());
    Tensor nl = loop.forward_token(9, loop.cache().seq_len());
    EXPECT_NEAR(max_abs_diff(nb, nl), 0.0f, 2e-4f);
}

NANOLLM_TEST(model_batch_prefill_int8_matches_token_loop) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 12;
    auto batch = LlamaModel::with_synthetic_int8_weights(cfg, 99);
    auto loop = LlamaModel::with_synthetic_int8_weights(cfg, 99);
    const std::vector<index_t> tokens = {0, 2, 4, 6};
    Tensor yb = batch.forward_tokens(tokens, 0);
    Tensor yl;
    for (index_t i = 0; i < 4; ++i) {
        yl = loop.forward_token(tokens[static_cast<std::size_t>(i)], i);
    }
    EXPECT_NEAR(max_abs_diff(yb, yl), 0.0f, 2e-4f);
}

NANOLLM_TEST(model_batch_prefill_longrope_matches_token_loop) {
    // LongRoPE selects short vs long factor tables per position (seq_len > orig_max);
    // batch prefill must match the per-token path across the switch boundary.
    ModelConfig cfg = tiny_config(2);
    cfg.context_len = 16;
    cfg.rope_scaling.type = RopeScalingType::Longrope;
    cfg.rope_scaling.original_max_position_embeddings = 4;
    const index_t n_freq = cfg.head_dim() / 2;
    cfg.rope_scaling.short_factor.assign(static_cast<std::size_t>(n_freq), 1.0f);
    cfg.rope_scaling.long_factor.assign(static_cast<std::size_t>(n_freq), 2.5f);
    auto batch = LlamaModel::with_synthetic_weights(cfg, 42);
    auto loop = LlamaModel::with_synthetic_weights(cfg, 42);

    // Crosses orig_max=4 mid-prompt: positions 0..3 use short factors, 4..7 long.
    const std::vector<index_t> tokens = {1, 3, 5, 7, 2, 4, 6, 8};
    Tensor y_batch = batch.forward_tokens(tokens, 0);
    Tensor y_loop;
    for (index_t i = 0; i < static_cast<index_t>(tokens.size()); ++i) {
        y_loop = loop.forward_token(tokens[static_cast<std::size_t>(i)], i);
    }
    EXPECT_NEAR(max_abs_diff(y_batch, y_loop), 0.0f, 2e-4f);

    // The cached K geometry is where wrong factor selection shows up (last-token
    // logits can damp it on tiny models): compare caches directly, every layer.
    const index_t last = static_cast<index_t>(tokens.size()) - 1;
    for (index_t layer = 0; layer < cfg.n_layers; ++layer) {
        EXPECT_NEAR(max_abs_diff(batch.cache().k_upto(layer, last), loop.cache().k_upto(layer, last)),
                    0.0f, 2e-4f);
    }

    // Decode after batch prefill must also match.
    Tensor nb = batch.forward_token(9, batch.cache().seq_len());
    Tensor nl = loop.forward_token(9, loop.cache().seq_len());
    EXPECT_NEAR(max_abs_diff(nb, nl), 0.0f, 2e-4f);
}

NANOLLM_TEST(model_decode_batch_duplicate_seq_id_throws) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 16;
    auto model = LlamaModel::with_synthetic_weights(cfg, 7);
    MultiSeqSession session(model, /*n_seqs=*/2);
    session.prefill(0, {1, 2, 3});
    EXPECT_THROW(session.decode_batch({0, 0}, {5, 6}));
    // Rejected up front: no token was committed for seq 0.
    EXPECT_TRUE(session.cache(0).seq_len() == 3);
}

NANOLLM_TEST(model_decode_batch_parallel_matches_serial) {
    // Parallel multi-seq decode must match the single-thread path bit-for-bit on
    // synthetic f32 weights (same math, per-seq scratch, independent KV).
    ModelConfig cfg = tiny_config(2);
    cfg.context_len = 32;
    cfg.dim = 16;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.ffn_dim = 32;
    cfg.vocab_size = 24;

    auto model = LlamaModel::with_synthetic_weights(cfg, 12345);
    MultiSeqSession serial(model, /*n_seqs=*/4);
    MultiSeqSession parallel(model, /*n_seqs=*/4);

    const std::vector<std::vector<index_t>> prompts = {
        {1, 2, 3},
        {4, 5},
        {6, 7, 8, 9},
        {10, 11, 12},
    };
    for (index_t s = 0; s < 4; ++s) {
        serial.prefill(s, prompts[static_cast<std::size_t>(s)]);
        parallel.prefill(s, prompts[static_cast<std::size_t>(s)]);
        EXPECT_TRUE(serial.cache(s).seq_len() == parallel.cache(s).seq_len());
    }

    const std::vector<index_t> seq_ids = {0, 1, 2, 3};
    const std::vector<index_t> tokens = {13, 14, 15, 16};

    setenv("NANOLLM_NUM_THREADS", "1", 1);
    Tensor y_serial = serial.decode_batch(seq_ids, tokens);
    EXPECT_TRUE(y_serial.shape() == Shape({4, cfg.vocab_size}));

    setenv("NANOLLM_NUM_THREADS", "4", 1);
    Tensor y_parallel = parallel.decode_batch(seq_ids, tokens);
    EXPECT_TRUE(y_parallel.shape() == Shape({4, cfg.vocab_size}));
    EXPECT_NEAR(max_abs_diff(y_serial, y_parallel), 0.0f, 1e-5f);

    for (index_t s = 0; s < 4; ++s) {
        EXPECT_TRUE(serial.cache(s).seq_len() == parallel.cache(s).seq_len());
        EXPECT_TRUE(serial.cache(s).seq_len() ==
                    static_cast<index_t>(prompts[static_cast<std::size_t>(s)].size()) + 1);
    }

    // Second step (mixed active set) must also match.
    setenv("NANOLLM_NUM_THREADS", "1", 1);
    Tensor y2s = serial.decode_batch({0, 2, 3}, {17, 18, 19});
    setenv("NANOLLM_NUM_THREADS", "4", 1);
    Tensor y2p = parallel.decode_batch({0, 2, 3}, {17, 18, 19});
    EXPECT_NEAR(max_abs_diff(y2s, y2p), 0.0f, 1e-5f);

    setenv("NANOLLM_NUM_THREADS", "1", 1);
}

NANOLLM_TEST(model_decode_batch_parallel_int8_matches_serial) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 16;
    cfg.dim = 16;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.ffn_dim = 32;
    cfg.vocab_size = 20;

    auto model = LlamaModel::with_synthetic_int8_weights(cfg, 99);
    MultiSeqSession serial(model, /*n_seqs=*/3);
    MultiSeqSession parallel(model, /*n_seqs=*/3);
    serial.prefill(0, {1, 2});
    serial.prefill(1, {3, 4, 5});
    serial.prefill(2, {6});
    parallel.prefill(0, {1, 2});
    parallel.prefill(1, {3, 4, 5});
    parallel.prefill(2, {6});

    setenv("NANOLLM_NUM_THREADS", "1", 1);
    Tensor ys = serial.decode_batch({0, 1, 2}, {7, 8, 9});
    setenv("NANOLLM_NUM_THREADS", "4", 1);
    Tensor yp = parallel.decode_batch({0, 1, 2}, {7, 8, 9});
    EXPECT_NEAR(max_abs_diff(ys, yp), 0.0f, 1e-5f);
    setenv("NANOLLM_NUM_THREADS", "1", 1);
}

NANOLLM_TEST(model_forward_token_external_scratch_matches) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 8;
    auto a = LlamaModel::with_synthetic_weights(cfg, 7);
    auto b = LlamaModel::with_synthetic_weights(cfg, 7);
    Tensor ya = a.forward_token(3, 0);
    auto scratch = ForwardScratch::make(cfg);
    Tensor yb = b.forward_token(b.cache(), 3, 0, scratch);
    EXPECT_NEAR(max_abs_diff(ya, yb), 0.0f, 1e-6f);
}

NANOLLM_TEST(model_multi_seq_session_independent_caches) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 16;
    auto model = LlamaModel::with_synthetic_weights(cfg, 7);
    MultiSeqSession session(model, /*n_seqs=*/3);

    Tensor a = session.prefill(0, {1, 2, 3});
    Tensor b = session.prefill(1, {4, 5});
    EXPECT_TRUE(session.cache(0).seq_len() == 3);
    EXPECT_TRUE(session.cache(1).seq_len() == 2);
    EXPECT_TRUE(session.cache(2).seq_len() == 0);
    EXPECT_TRUE(max_abs_diff(a, b) > 0.0f);

    // Decode batch on seq 0 and 1
    Tensor logits = session.decode_batch({0, 1}, {6, 7});
    EXPECT_TRUE(logits.shape() == Shape({2, cfg.vocab_size}));
    EXPECT_TRUE(session.cache(0).seq_len() == 4);
    EXPECT_TRUE(session.cache(1).seq_len() == 3);

    // Reset one sequence only
    session.reset(0);
    EXPECT_TRUE(session.cache(0).seq_len() == 0);
    EXPECT_TRUE(session.cache(1).seq_len() == 3);
}

NANOLLM_TEST(model_append_prefill_batch) {
    ModelConfig cfg = tiny_config(1);
    cfg.context_len = 16;
    auto m = LlamaModel::with_synthetic_weights(cfg, 55);
    m.forward_tokens({1, 2}, 0);
    EXPECT_TRUE(m.cache().seq_len() == 2);
    Tensor y = m.forward_tokens({3, 4, 5}, /*start_pos=*/2);
    EXPECT_TRUE(m.cache().seq_len() == 5);
    EXPECT_TRUE(y.shape() == Shape({cfg.vocab_size}));
}
