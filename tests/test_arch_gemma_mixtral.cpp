#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/weights.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

using namespace nanollm;

NANOLLM_TEST(ops_gelu_tanh_and_softcap) {
    Tensor x = Tensor::from_vector({4}, {0.0f, 1.0f, -1.0f, 2.0f});
    Tensor y = gelu_tanh(x);
    // gelu_tanh(0)=0, gelu_tanh(1)≈0.841, gelu_tanh(-1)≈-0.159
    EXPECT_NEAR(y.at({0}), 0.0f, 1e-5f);
    EXPECT_TRUE(y.at({1}) > 0.8f && y.at({1}) < 0.9f);
    EXPECT_TRUE(y.at({2}) < 0.0f);
    Tensor z = x.clone();
    softcap_inplace(z, 2.0f);
    EXPECT_NEAR(z.at({0}), 0.0f, 1e-5f);
    EXPECT_TRUE(std::fabs(z.at({3})) < 2.0f + 1e-5f);
    EXPECT_NEAR(z.at({3}), 2.0f * std::tanh(2.0f / 2.0f), 1e-5f);
}

NANOLLM_TEST(ops_rmsnorm_gemma_style_uses_one_plus_weight) {
    Tensor x = Tensor::from_vector({2}, {3.0f, 4.0f});
    Tensor w = Tensor::from_vector({2}, {1.0f, 1.0f});
    Tensor llama = rmsnorm(x, w, 1e-6f, RmsNormStyle::Llama);
    Tensor gemma = rmsnorm(x, w, 1e-6f, RmsNormStyle::Gemma);
    // Gemma multiplies by (1+w); with w=1 that is 2x the Llama scale.
    EXPECT_NEAR(gemma.at({0}), llama.at({0}) * 2.0f, 1e-4f);
    EXPECT_NEAR(gemma.at({1}), llama.at({1}) * 2.0f, 1e-4f);
}

NANOLLM_TEST(model_gemma2_like_forward_and_io_roundtrip) {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim_explicit = 4;
    cfg.vocab_size = 32;
    cfg.ffn_dim = 32;
    cfg.context_len = 64;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    cfg.rope_layout = RopeLayout::Half;
    // Build dense synthetic first, then enable Gemma2 knobs + post-norms.
    auto weights = make_synthetic_weights(cfg, 0x63E2A2);
    cfg.rms_norm_style = RmsNormStyle::Gemma;
    cfg.hidden_act = HiddenAct::GeluTanh;
    cfg.query_pre_attn_scalar = 16.0f;
    cfg.attn_logit_softcap = 50.0f;
    cfg.final_logit_softcap = 30.0f;
    cfg.embed_scale = 4.0f;  // sqrt(16)
    cfg.has_post_norms = true;
    cfg.sliding_window = 8;
    cfg.layer_is_sliding = {1, 0};
    for (auto& L : weights.layers) {
        L.post_attn_norm = Tensor::full({cfg.dim}, 1.0f);
        L.post_ffn_norm = Tensor::full({cfg.dim}, 1.0f);
    }
    weights.validate(cfg);
    LlamaModel model(cfg, weights);
    model.reset_cache();
    Tensor logits = model.forward_token(3, 0);
    EXPECT_TRUE(logits.numel() == cfg.vocab_size);
    // softcap bounds final logits
    for (index_t i = 0; i < logits.numel(); ++i) {
        EXPECT_TRUE(std::fabs(logits.data()[i]) <= 30.0f + 1e-3f);
    }
    // second token with sliding window layer
    Tensor logits2 = model.forward_token(4, 1);
    EXPECT_TRUE(logits2.numel() == cfg.vocab_size);

    const auto path = (std::filesystem::temp_directory_path() / "nanollm_gemma2_test.nanollm").string();
    save_model(path, cfg, weights);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.config().has_post_norms);
    EXPECT_TRUE(loaded.config().hidden_act == HiddenAct::GeluTanh);
    EXPECT_TRUE(loaded.config().rms_norm_style == RmsNormStyle::Gemma);
    loaded.reset_cache();
    Tensor l2 = loaded.forward_token(3, 0);
    EXPECT_TRUE(max_abs_diff(logits, l2) < 1e-4f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(model_mixtral_like_moe_forward_and_io) {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 32;
    cfg.ffn_dim = 32;
    cfg.context_len = 32;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    cfg.rope_layout = RopeLayout::Half;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.hidden_act = HiddenAct::Silu;

    // Build dense synthetic then convert layer 0 to MoE.
    ModelConfig dense = cfg;
    dense.num_experts = 0;
    dense.num_experts_per_tok = 0;
    auto base = make_synthetic_weights(dense, 0x717A1);
    ModelWeights weights;
    weights.tok_embeddings = base.tok_embeddings.clone();
    weights.final_norm = base.final_norm.clone();
    weights.lm_head = base.lm_head.clone();
    weights.layers.resize(1);
    auto& L = weights.layers[0];
    L.attn_norm = base.layers[0].attn_norm.clone();
    L.wq = base.layers[0].wq.clone();
    L.wk = base.layers[0].wk.clone();
    L.wv = base.layers[0].wv.clone();
    L.wo = base.layers[0].wo.clone();
    L.ffn_norm = base.layers[0].ffn_norm.clone();
    L.moe_router = Tensor::empty({cfg.dim, cfg.num_experts});
    fill_synthetic(L.moe_router, 99, 0.05f);
    L.expert_w_gate.resize(static_cast<std::size_t>(cfg.num_experts));
    L.expert_w_up.resize(static_cast<std::size_t>(cfg.num_experts));
    L.expert_w_down.resize(static_cast<std::size_t>(cfg.num_experts));
    for (index_t e = 0; e < cfg.num_experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        L.expert_w_gate[ei] = Tensor::empty({cfg.dim, cfg.ffn_dim});
        L.expert_w_up[ei] = Tensor::empty({cfg.dim, cfg.ffn_dim});
        L.expert_w_down[ei] = Tensor::empty({cfg.ffn_dim, cfg.dim});
        fill_synthetic(L.expert_w_gate[ei], static_cast<std::uint32_t>(10 + e));
        fill_synthetic(L.expert_w_up[ei], static_cast<std::uint32_t>(20 + e));
        fill_synthetic(L.expert_w_down[ei], static_cast<std::uint32_t>(30 + e));
    }
    weights.validate(cfg);
    LlamaModel model(cfg, weights);
    model.reset_cache();
    Tensor logits = model.forward_token(5, 0);
    EXPECT_TRUE(logits.numel() == cfg.vocab_size);

    const auto path = (std::filesystem::temp_directory_path() / "nanollm_mixtral_test.nanollm").string();
    save_model(path, cfg, weights);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.config().num_experts == 4);
    EXPECT_TRUE(loaded.config().num_experts_per_tok == 2);
    loaded.reset_cache();
    Tensor l2 = loaded.forward_token(5, 0);
    EXPECT_TRUE(max_abs_diff(logits, l2) < 1e-4f);
    std::filesystem::remove(path);
}

namespace {

ModelConfig make_gemma2_cfg() {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim_explicit = 4;
    cfg.vocab_size = 32;
    cfg.ffn_dim = 32;
    cfg.context_len = 32;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    cfg.rope_layout = RopeLayout::Half;
    cfg.tie_embeddings = false;
    cfg.rms_norm_style = RmsNormStyle::Gemma;
    cfg.hidden_act = HiddenAct::GeluTanh;
    cfg.query_pre_attn_scalar = 16.0f;
    cfg.attn_logit_softcap = 50.0f;
    cfg.final_logit_softcap = 30.0f;
    cfg.embed_scale = 4.0f;
    cfg.has_post_norms = true;
    cfg.sliding_window = 8;
    cfg.layer_is_sliding = {1};
    return cfg;
}

ModelWeights make_gemma2_weights(const ModelConfig& cfg, std::uint32_t seed) {
    ModelConfig dense = cfg;
    dense.has_post_norms = false;
    dense.layer_is_sliding.clear();
    dense.sliding_window = 0;
    dense.rms_norm_style = RmsNormStyle::Llama;
    dense.hidden_act = HiddenAct::Silu;
    dense.attn_logit_softcap = 0;
    dense.final_logit_softcap = 0;
    dense.embed_scale = 1.0f;
    dense.query_pre_attn_scalar = 0;
    auto w = make_synthetic_weights(dense, seed);
    for (auto& L : w.layers) {
        L.post_attn_norm = Tensor::full({cfg.dim}, 1.0f);
        L.post_ffn_norm = Tensor::full({cfg.dim}, 1.0f);
    }
    w.validate(cfg);
    return w;
}

ModelConfig make_mixtral_cfg() {
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 32;
    cfg.ffn_dim = 32;
    cfg.context_len = 32;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    cfg.unk_token_id = 0;
    cfg.rope_layout = RopeLayout::Half;
    cfg.tie_embeddings = false;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    return cfg;
}

ModelWeights make_mixtral_weights(const ModelConfig& cfg, std::uint32_t seed) {
    ModelConfig dense = cfg;
    dense.num_experts = 0;
    dense.num_experts_per_tok = 0;
    auto base = make_synthetic_weights(dense, seed);
    ModelWeights w;
    w.tok_embeddings = base.tok_embeddings.clone();
    w.final_norm = base.final_norm.clone();
    w.lm_head = base.lm_head.clone();
    w.layers.resize(1);
    auto& L = w.layers[0];
    L.attn_norm = base.layers[0].attn_norm.clone();
    L.wq = base.layers[0].wq.clone();
    L.wk = base.layers[0].wk.clone();
    L.wv = base.layers[0].wv.clone();
    L.wo = base.layers[0].wo.clone();
    L.ffn_norm = base.layers[0].ffn_norm.clone();
    L.moe_router = Tensor::empty({cfg.dim, cfg.num_experts});
    fill_synthetic(L.moe_router, 99, 0.05f);
    L.expert_w_gate.resize(static_cast<std::size_t>(cfg.num_experts));
    L.expert_w_up.resize(static_cast<std::size_t>(cfg.num_experts));
    L.expert_w_down.resize(static_cast<std::size_t>(cfg.num_experts));
    for (index_t e = 0; e < cfg.num_experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        L.expert_w_gate[ei] = Tensor::empty({cfg.dim, cfg.ffn_dim});
        L.expert_w_up[ei] = Tensor::empty({cfg.dim, cfg.ffn_dim});
        L.expert_w_down[ei] = Tensor::empty({cfg.ffn_dim, cfg.dim});
        fill_synthetic(L.expert_w_gate[ei], static_cast<std::uint32_t>(10 + e));
        fill_synthetic(L.expert_w_up[ei], static_cast<std::uint32_t>(20 + e));
        fill_synthetic(L.expert_w_down[ei], static_cast<std::uint32_t>(30 + e));
    }
    w.validate(cfg);
    return w;
}

}  // namespace

NANOLLM_TEST(quant_int8_gemma2_forward_close_and_io) {
    ModelConfig cfg = make_gemma2_cfg();
    ModelWeights w = make_gemma2_weights(cfg, 0x62C8A1);
    LlamaModel f32(cfg, w);
    auto q = quantize_model_weights(w, false);
    q.validate(cfg);
    LlamaModel i8(cfg, q);
    f32.reset_cache();
    i8.reset_cache();
    Tensor a = f32.forward_token(3, 0);
    Tensor b = i8.forward_token(3, 0);
    // Softcap keeps logits in a small range; int8 error should still be modest.
    EXPECT_TRUE(max_abs_diff(a, b) < 0.5f);

    const auto path = (std::filesystem::temp_directory_path() / "nanollm_gemma2_i8.nanollm").string();
    save_model_int8(path, cfg, q);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.uses_int8_weights());
    EXPECT_TRUE(loaded.config().has_post_norms);
    loaded.reset_cache();
    Tensor c = loaded.forward_token(3, 0);
    EXPECT_TRUE(max_abs_diff(b, c) < 1e-5f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(quant_int4_gemma2_forward_and_io) {
    ModelConfig cfg = make_gemma2_cfg();
    ModelWeights w = make_gemma2_weights(cfg, 0x62C4A1);
    auto q4 = quantize_model_weights_int4(w, 32);
    q4.validate(cfg);
    LlamaModel i4(cfg, q4);
    i4.reset_cache();
    Tensor logits = i4.forward_token(7, 0);
    EXPECT_TRUE(logits.numel() == cfg.vocab_size);
    for (index_t i = 0; i < logits.numel(); ++i) {
        EXPECT_TRUE(std::fabs(logits.data()[i]) <= 30.0f + 1e-2f);
    }
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_gemma2_i4.nanollm").string();
    save_model_int4(path, cfg, q4);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.uses_int4_weights());
    loaded.reset_cache();
    Tensor c = loaded.forward_token(7, 0);
    EXPECT_TRUE(max_abs_diff(logits, c) < 1e-5f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(quant_int8_mixtral_forward_close_and_io) {
    ModelConfig cfg = make_mixtral_cfg();
    ModelWeights w = make_mixtral_weights(cfg, 0xE8A001);
    LlamaModel f32(cfg, w);
    auto q = quantize_model_weights(w, false);
    q.validate(cfg);
    EXPECT_TRUE(q.layers[0].expert_w_gate.size() == 4);
    LlamaModel i8(cfg, q);
    f32.reset_cache();
    i8.reset_cache();
    Tensor a = f32.forward_token(5, 0);
    Tensor b = i8.forward_token(5, 0);
    EXPECT_TRUE(max_abs_diff(a, b) < 0.75f);

    const auto path = (std::filesystem::temp_directory_path() / "nanollm_mixtral_i8.nanollm").string();
    save_model_int8(path, cfg, q);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.config().num_experts == 4);
    loaded.reset_cache();
    Tensor c = loaded.forward_token(5, 0);
    EXPECT_TRUE(max_abs_diff(b, c) < 1e-5f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(quant_int4_mixtral_forward_and_io) {
    ModelConfig cfg = make_mixtral_cfg();
    ModelWeights w = make_mixtral_weights(cfg, 0xE4A001);
    auto q4 = quantize_model_weights_int4(w, 32);
    q4.validate(cfg);
    LlamaModel i4(cfg, q4);
    i4.reset_cache();
    Tensor logits = i4.forward_token(9, 0);
    EXPECT_TRUE(logits.numel() == cfg.vocab_size);
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_mixtral_i4.nanollm").string();
    save_model_int4(path, cfg, q4);
    auto loaded = LlamaModel::load(path);
    EXPECT_TRUE(loaded.uses_int4_weights());
    loaded.reset_cache();
    Tensor c = loaded.forward_token(9, 0);
    EXPECT_TRUE(max_abs_diff(logits, c) < 1e-5f);
    std::filesystem::remove(path);
}
