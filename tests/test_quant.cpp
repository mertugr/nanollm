#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/quant.hpp"
#include "nanollm/weights.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <vector>

using namespace nanollm;

namespace {

ModelConfig tiny_config() {
    ModelConfig c;
    c.dim = 16;
    c.n_layers = 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.vocab_size = 32;
    c.ffn_dim = 32;
    c.context_len = 16;
    c.rope_theta = 10000.0f;
    c.norm_eps = 1e-5f;
    c.tie_embeddings = false;
    return c;
}

Tensor make_matrix(index_t rows, index_t cols, std::uint32_t seed) {
    Tensor t = Tensor::empty({rows, cols});
    fill_synthetic(t, seed, 0.05f);
    return t;
}

}  // namespace

NANOLLM_TEST(quant_per_column_reconstruction_bound) {
    Tensor w = make_matrix(17, 13, 0xABCDu);
    QuantMatrix q = quantize_matrix_per_column(w);
    EXPECT_TRUE(q.rows == 17);
    EXPECT_TRUE(q.cols == 13);
    const f32 err = quant_reconstruction_error(w, q);
    // Symmetric int8: each element error <= scale/2 <= max_abs/127 / 2 * 2 wait:
    // |w - q*scale| <= scale/2 for proper rounding, and scale = max_abs/127,
    // so err <= max_abs / 254. For our synthetic range ~0.05, err << 1e-3.
    // Conservative bound: err <= max_abs(w) / 127 + tiny eps.
    f32 max_abs = 0.0f;
    for (index_t i = 0; i < w.numel(); ++i) {
        max_abs = std::max(max_abs, std::fabs(w.data()[i]));
    }
    EXPECT_TRUE(err <= max_abs / 127.0f + 1e-6f);
}

NANOLLM_TEST(quant_matmul_matches_dequant_f32_matmul) {
    Tensor a = make_matrix(3, 17, 11);
    Tensor w = make_matrix(17, 9, 22);
    QuantMatrix qw = quantize_matrix_per_column(w);
    Tensor w_hat = dequantize_matrix(qw);

    Tensor y_ref = matmul(a, w_hat);
    Tensor y_q = matmul_f32_i8(a, qw);
    const f32 err = max_abs_diff(y_ref, y_q);
    // Exact match of matmul against dequantized weights (same math path intent).
    EXPECT_TRUE(err < 1e-5f);
}

NANOLLM_TEST(quant_matmul_close_to_original_f32_weights) {
    Tensor a = make_matrix(2, 32, 7);
    Tensor w = make_matrix(32, 24, 9);
    QuantMatrix qw = quantize_matrix_per_column(w);
    Tensor y_f32 = matmul(a, w);
    Tensor y_i8 = matmul_f32_i8(a, qw);
    const f32 err = max_abs_diff(y_f32, y_i8);
    // Allow modest absolute error from weight quantization.
    EXPECT_TRUE(err < 0.05f);
}

NANOLLM_TEST(quant_model_forward_close_to_f32_baseline) {
    ModelConfig cfg = tiny_config();
    ModelWeights w = make_synthetic_weights(cfg, 0xC0FFEE);
    QuantModelWeights qw = quantize_model_weights(w);
    qw.validate(cfg);

    LlamaModel f32_model(cfg, w);
    LlamaModel i8_model(cfg, qw);
    EXPECT_TRUE(!f32_model.uses_int8_weights());
    EXPECT_TRUE(i8_model.uses_int8_weights());

    // Multi-token greedy path comparison on logits.
    const std::vector<index_t> tokens = {1, 3, 5, 7, 2};
    f32 max_logit_err = 0.0f;
    f32 max_logit_rel = 0.0f;
    for (index_t pos = 0; pos < static_cast<index_t>(tokens.size()); ++pos) {
        Tensor l_f = f32_model.forward_token(tokens[static_cast<std::size_t>(pos)], pos);
        Tensor l_q = i8_model.forward_token(tokens[static_cast<std::size_t>(pos)], pos);
        const f32 err = max_abs_diff(l_f, l_q);
        max_logit_err = std::max(max_logit_err, err);
        // relative to f32 max abs
        f32 denom = 0.0f;
        for (index_t i = 0; i < l_f.numel(); ++i) {
            denom = std::max(denom, std::fabs(l_f.data()[i]));
        }
        if (denom > 1e-6f) {
            max_logit_rel = std::max(max_logit_rel, err / denom);
        }
        // Argmax should usually match on tiny synthetic; require high agreement.
        index_t arg_f = 0, arg_q = 0;
        f32 best_f = l_f.data()[0], best_q = l_q.data()[0];
        for (index_t i = 1; i < l_f.numel(); ++i) {
            if (l_f.data()[i] > best_f) {
                best_f = l_f.data()[i];
                arg_f = i;
            }
            if (l_q.data()[i] > best_q) {
                best_q = l_q.data()[i];
                arg_q = i;
            }
        }
        // For this controlled synthetic seed, argmax should match every step.
        EXPECT_TRUE(arg_f == arg_q);
    }
    // Absolute logit error bound for int8 weight noise on tiny model.
    EXPECT_TRUE(max_logit_err < 0.15f);
    EXPECT_TRUE(max_logit_rel < 0.25f);
}

NANOLLM_TEST(quant_model_io_roundtrip_preserves_forward) {
    ModelConfig cfg = tiny_config();
    ModelWeights w = make_synthetic_weights(cfg, 42);
    QuantModelWeights qw = quantize_model_weights(w);
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_int8_test.nanollm").string();
    save_model_int8(path, cfg, qw);

    ModelFile loaded = load_model(path);
    EXPECT_TRUE(loaded.weight_format == WeightFormat::Int8PerColumn);
    EXPECT_TRUE(loaded.format_version == kModelFormatVersion);

    LlamaModel a(cfg, qw);
    LlamaModel b(loaded.config, loaded.qweights);
    a.reset_cache();
    b.reset_cache();
    Tensor la = a.forward_token(3, 0);
    Tensor lb = b.forward_token(3, 0);
    EXPECT_TRUE(max_abs_diff(la, lb) < 1e-6f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(quant_dequantize_model_weights_roundtrip_shape) {
    ModelConfig cfg = tiny_config();
    ModelWeights w = make_synthetic_weights(cfg, 99);
    QuantModelWeights qw = quantize_model_weights(w);
    ModelWeights back = dequantize_model_weights(qw, cfg);
    back.validate(cfg);
    // Reconstruction error on one layer matrix.
    const f32 err = quant_reconstruction_error(w.layers[0].wq, qw.layers[0].wq);
    EXPECT_TRUE(err < 0.001f);
    EXPECT_TRUE(max_abs_diff(back.layers[0].wq, dequantize_matrix(qw.layers[0].wq)) < 1e-6f);
}

NANOLLM_TEST(quant4_nibble_roundtrip) {
    for (int v = -8; v <= 7; ++v) {
        const auto n = i4_to_nibble(static_cast<std::int8_t>(v));
        EXPECT_TRUE(i4_from_nibble(n) == v);
    }
}

NANOLLM_TEST(quant4_reconstruction_and_matmul) {
    Tensor w = make_matrix(64, 33, 0xBEEFu);  // odd N exercises padding nibble
    QuantMatrix4 q = quantize_matrix_int4(w, 32);
    EXPECT_TRUE(q.group_size == 32);
    EXPECT_TRUE(q.num_groups() == 2);
    const f32 err = quant4_reconstruction_error(w, q);
    f32 max_abs = 0.0f;
    for (index_t i = 0; i < w.numel(); ++i) max_abs = std::max(max_abs, std::fabs(w.data()[i]));
    // scale = max/7 (q∈[-8,7]); per-element error is at most ~scale (half-step ~scale/2).
    EXPECT_TRUE(err <= max_abs / 7.0f + 1e-5f);

    Tensor a = make_matrix(2, 64, 3);
    Tensor w_hat = dequantize_matrix4(q);
    Tensor y_ref = matmul(a, w_hat);
    Tensor y_q = matmul_f32_i4(a, q);
    EXPECT_TRUE(max_abs_diff(y_ref, y_q) < 1e-5f);
}

NANOLLM_TEST(quant4_model_forward_close_to_f32) {
    ModelConfig cfg = tiny_config();
    // Prefer dims divisible by group size for cleaner groups.
    cfg.dim = 32;
    cfg.ffn_dim = 64;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 48;
    ModelWeights w = make_synthetic_weights(cfg, 0x1234);
    Quant4ModelWeights q4 = quantize_model_weights_int4(w, 32);
    q4.validate(cfg);

    LlamaModel f32_model(cfg, w);
    LlamaModel i4_model(cfg, q4);
    EXPECT_TRUE(i4_model.uses_int4_weights());

    const std::vector<index_t> tokens = {1, 4, 7, 2};
    f32 max_err = 0.0f;
    int argmax_match = 0;
    for (index_t pos = 0; pos < static_cast<index_t>(tokens.size()); ++pos) {
        Tensor lf = f32_model.forward_token(tokens[static_cast<std::size_t>(pos)], pos);
        Tensor lq = i4_model.forward_token(tokens[static_cast<std::size_t>(pos)], pos);
        max_err = std::max(max_err, max_abs_diff(lf, lq));
        index_t af = 0, aq = 0;
        f32 bf = lf.data()[0], bq = lq.data()[0];
        for (index_t i = 1; i < lf.numel(); ++i) {
            if (lf.data()[i] > bf) { bf = lf.data()[i]; af = i; }
            if (lq.data()[i] > bq) { bq = lq.data()[i]; aq = i; }
        }
        if (af == aq) ++argmax_match;
    }
    // int4 is coarser than int8; allow larger error but expect mostly matching argmax.
    EXPECT_TRUE(max_err < 0.5f);
    EXPECT_TRUE(argmax_match >= 3);
}

NANOLLM_TEST(quant4_model_io_roundtrip) {
    ModelConfig cfg = tiny_config();
    cfg.dim = 32;
    cfg.ffn_dim = 64;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    ModelWeights w = make_synthetic_weights(cfg, 7);
    Quant4ModelWeights q4 = quantize_model_weights_int4(w, 32);
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_int4_test.nanollm").string();
    save_model_int4(path, cfg, q4);
    ModelFile loaded = load_model(path);
    EXPECT_TRUE(loaded.weight_format == WeightFormat::Int4Grouped);
    LlamaModel a(cfg, q4);
    LlamaModel b(loaded.config, loaded.q4weights);
    Tensor la = a.forward_token(2, 0);
    Tensor lb = b.forward_token(2, 0);
    EXPECT_TRUE(max_abs_diff(la, lb) < 1e-6f);
    std::filesystem::remove(path);
}

NANOLLM_TEST(quant_embedding_lookup_i8_matches_dequant_row) {
    Tensor emb = make_matrix(32, 16, 99);  // vocab x dim
    QuantMatrix q = quantize_matrix_per_column(emb);
    for (index_t id : {0, 3, 31}) {
        Tensor row_q = embedding_lookup_i8(q, id);
        Tensor full = dequantize_matrix(q);
        Tensor row_ref = Tensor::empty({16});
        for (index_t d = 0; d < 16; ++d) row_ref.data()[d] = full.at({id, d});
        EXPECT_TRUE(max_abs_diff(row_q, row_ref) < 1e-6f);
    }
    EXPECT_THROW(embedding_lookup_i8(q, 32));
    EXPECT_THROW(embedding_lookup_i8(q, -1));
}

NANOLLM_TEST(quant_model_with_quantized_embeddings_forward) {
    ModelConfig cfg = tiny_config();
    cfg.dim = 16;
    cfg.ffn_dim = 32;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 32;
    ModelWeights w = make_synthetic_weights(cfg, 5);
    QuantModelWeights q = quantize_model_weights(w, /*quantize_embeddings=*/true);
    EXPECT_TRUE(q.emb_quantized);
    q.validate(cfg);
    LlamaModel m(cfg, q);
    Tensor logits = m.forward_token(2, 0);
    EXPECT_TRUE(logits.numel() == cfg.vocab_size);
}
