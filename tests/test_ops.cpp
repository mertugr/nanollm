#include "nanollm/ops.hpp"
#include "nanollm/weights.hpp"
#include "nanollm/tensor.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <numeric>
#include <vector>

using namespace nanollm;

namespace {

Tensor make_seq(index_t m, index_t n, f32 start = 0.0f, f32 step = 1.0f) {
    std::vector<f32> values(static_cast<std::size_t>(m * n));
    f32 v = start;
    for (f32& x : values) {
        x = v;
        v += step;
    }
    return Tensor::from_vector({m, n}, values);
}

Tensor rmsnorm_reference(const Tensor& x, const Tensor& weight, f32 eps) {
    const auto xv = x.to_vector();
    const auto wv = weight.to_vector();
    const index_t cols = weight.numel();
    const index_t rows = x.numel() / cols;
    std::vector<f32> out(xv.size());
    for (index_t r = 0; r < rows; ++r) {
        f32 sum_sq = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            const f32 v = xv[static_cast<std::size_t>(r * cols + c)];
            sum_sq += v * v;
        }
        const f32 scale = 1.0f / std::sqrt(sum_sq / static_cast<f32>(cols) + eps);
        for (index_t c = 0; c < cols; ++c) {
            const std::size_t i = static_cast<std::size_t>(r * cols + c);
            out[i] = xv[i] * scale * wv[static_cast<std::size_t>(c)];
        }
    }
    return Tensor::from_vector(x.shape(), out);
}

Tensor softmax_reference(const Tensor& x) {
    const auto xv = x.to_vector();
    const index_t cols = x.size(x.ndim() - 1);
    const index_t rows = x.numel() / cols;
    std::vector<f32> out(xv.size());
    for (index_t r = 0; r < rows; ++r) {
        f32 max_v = xv[static_cast<std::size_t>(r * cols)];
        for (index_t c = 1; c < cols; ++c) {
            max_v = std::max(max_v, xv[static_cast<std::size_t>(r * cols + c)]);
        }
        f32 sum = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            const std::size_t i = static_cast<std::size_t>(r * cols + c);
            out[i] = std::exp(xv[i] - max_v);
            sum += out[i];
        }
        for (index_t c = 0; c < cols; ++c) {
            out[static_cast<std::size_t>(r * cols + c)] /= sum;
        }
    }
    return Tensor::from_vector(x.shape(), out);
}

void rope_reference_vec(std::vector<f32>& x, index_t head_dim, index_t pos, f32 theta) {
    for (index_t i = 0; i < head_dim; i += 2) {
        const f32 freq = 1.0f / std::pow(theta, static_cast<f32>(i) / static_cast<f32>(head_dim));
        const f32 angle = static_cast<f32>(pos) * freq;
        const f32 c = std::cos(angle);
        const f32 s = std::sin(angle);
        const f32 x0 = x[static_cast<std::size_t>(i)];
        const f32 x1 = x[static_cast<std::size_t>(i + 1)];
        x[static_cast<std::size_t>(i)] = x0 * c - x1 * s;
        x[static_cast<std::size_t>(i + 1)] = x0 * s + x1 * c;
    }
}

}  // namespace

NANOLLM_TEST(ops_matmul_matches_naive_small) {
    Tensor a = make_seq(3, 4, 0.5f, 0.25f);
    Tensor b = make_seq(4, 5, -1.0f, 0.1f);
    Tensor fast = matmul(a, b);
    Tensor slow = matmul_naive(a, b);
    EXPECT_TRUE(fast.shape() == Shape({3, 5}));
    EXPECT_NEAR(max_abs_diff(fast, slow), 0.0f, 1e-5f);
}

NANOLLM_TEST(ops_matmul_identity_and_ones) {
    Tensor i = Tensor::from_vector({3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    Tensor x = make_seq(3, 3, 1.0f, 1.0f);
    Tensor y = matmul(x, i);
    EXPECT_NEAR(max_abs_diff(x, y), 0.0f, 1e-6f);

    Tensor a = Tensor::full({2, 4}, 1.0f);
    Tensor b = Tensor::full({4, 3}, 2.0f);
    Tensor c = matmul(a, b);
    for (index_t i = 0; i < c.numel(); ++i) {
        EXPECT_NEAR(c[i], 8.0f, 1e-6f);
    }
}

NANOLLM_TEST(ops_matmul_blocked_larger_vs_naive) {
    Tensor a = make_seq(97, 81, 0.01f, 0.001f);
    Tensor b = make_seq(81, 65, -0.02f, 0.0007f);
    Tensor fast = matmul(a, b);
    Tensor slow = matmul_naive(a, b);
    EXPECT_NEAR(max_abs_diff(fast, slow), 0.0f, 2e-3f);
    EXPECT_NEAR(frobenius_diff(fast, slow), 0.0f, 5e-2f);
}

NANOLLM_TEST(ops_matmul_strided_transpose_inputs) {
    Tensor a_raw = make_seq(4, 3, 1.0f, 1.0f);
    Tensor b_raw = make_seq(5, 4, 0.5f, 0.5f);
    Tensor a = a_raw.transpose(0, 1);  // 3x4
    Tensor b = b_raw.transpose(0, 1);  // 4x5
    Tensor fast = matmul(a, b);
    Tensor slow = matmul_naive(a.contiguous(), b.contiguous());
    EXPECT_NEAR(max_abs_diff(fast, slow), 0.0f, 1e-5f);
}

NANOLLM_TEST(ops_matmul_shape_errors_and_zero_k) {
    EXPECT_THROW(matmul(Tensor::zeros({2, 3}), Tensor::zeros({4, 2})));
    EXPECT_THROW(matmul(Tensor::zeros({2, 3, 1}), Tensor::zeros({1, 2})));
    Tensor a = Tensor::zeros({2, 0});
    Tensor b = Tensor::zeros({0, 3});
    Tensor c = matmul(a, b);
    EXPECT_TRUE(c.shape() == Shape({2, 3}));
    for (index_t i = 0; i < c.numel(); ++i) {
        EXPECT_NEAR(c[i], 0.0f, 0.0f);
    }
}

NANOLLM_TEST(ops_rmsnorm_matches_reference) {
    Tensor x = make_seq(2, 4, 1.0f, 0.5f);
    Tensor w = Tensor::from_vector({4}, {1.0f, 0.5f, 1.5f, 2.0f});
    Tensor y = rmsnorm(x, w, 1e-5f);
    Tensor ref = rmsnorm_reference(x, w, 1e-5f);
    EXPECT_NEAR(max_abs_diff(y, ref), 0.0f, 1e-6f);

    Tensor zero = Tensor::zeros({1, 8});
    Tensor ones = Tensor::full({8}, 1.0f);
    Tensor z = rmsnorm(zero, ones, 1e-5f);
    for (index_t i = 0; i < z.numel(); ++i) {
        EXPECT_NEAR(z[i], 0.0f, 1e-6f);
    }
    EXPECT_THROW(rmsnorm(x, Tensor::zeros({3}), 1e-5f));
    EXPECT_THROW(rmsnorm(x, w, 0.0f));
}

NANOLLM_TEST(ops_softmax_stable_and_properties) {
    Tensor x = Tensor::from_vector({2, 3}, {1000.0f, 1001.0f, 1002.0f, -1000.0f, -1000.0f, -1000.0f});
    Tensor y = softmax(x);
    EXPECT_TRUE(std::isfinite(y[0]));
    EXPECT_TRUE(std::isfinite(y[1]));
    EXPECT_NEAR(y[0] + y[1] + y[2], 1.0f, 1e-5f);
    EXPECT_NEAR(y[3], 1.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(y[4], 1.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(y[5], 1.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(max_abs_diff(y, softmax_reference(x)), 0.0f, 1e-6f);

    Tensor single = softmax(Tensor::from_vector({1}, {42.0f}));
    EXPECT_NEAR(single[0], 1.0f, 0.0f);
}

NANOLLM_TEST(ops_silu_values) {
    Tensor x = Tensor::from_vector({4}, {0.0f, 1.0f, -1.0f, 2.0f});
    Tensor y = silu(x);
    EXPECT_NEAR(y[0], 0.0f, 1e-6f);
    EXPECT_NEAR(y[1], 1.0f / (1.0f + std::exp(-1.0f)), 1e-6f);
    EXPECT_NEAR(y[2], -1.0f / (1.0f + std::exp(1.0f)), 1e-6f);
    const f32 s2 = 1.0f / (1.0f + std::exp(-2.0f));
    EXPECT_NEAR(y[3], 2.0f * s2, 1e-6f);

    Tensor inplace = x.clone();
    silu_inplace(inplace);
    EXPECT_NEAR(max_abs_diff(inplace, y), 0.0f, 0.0f);
}

NANOLLM_TEST(ops_rope_matches_reference_and_odd_dim_fails) {
    Tensor x = Tensor::from_vector({2, 4}, {1, 0, 0, 1, 0.5f, -0.5f, 0.25f, -0.25f});
    Tensor y = rope(x, /*pos=*/3, /*theta=*/10000.0f);

    auto ref0 = std::vector<f32>{1, 0, 0, 1};
    auto ref1 = std::vector<f32>{0.5f, -0.5f, 0.25f, -0.25f};
    rope_reference_vec(ref0, 4, 3, 10000.0f);
    rope_reference_vec(ref1, 4, 3, 10000.0f);
    EXPECT_NEAR(y.at({0, 0}), ref0[0], 1e-6f);
    EXPECT_NEAR(y.at({0, 1}), ref0[1], 1e-6f);
    EXPECT_NEAR(y.at({0, 2}), ref0[2], 1e-6f);
    EXPECT_NEAR(y.at({0, 3}), ref0[3], 1e-6f);
    EXPECT_NEAR(y.at({1, 0}), ref1[0], 1e-6f);
    EXPECT_NEAR(y.at({1, 3}), ref1[3], 1e-6f);

    Tensor seq = Tensor::from_vector({2, 1, 4}, {1, 0, 0, 1, 1, 0, 0, 1});
    Tensor seq_rope = rope(seq, /*pos=*/5, 10000.0f);
    auto p5 = std::vector<f32>{1, 0, 0, 1};
    auto p6 = std::vector<f32>{1, 0, 0, 1};
    rope_reference_vec(p5, 4, 5, 10000.0f);
    rope_reference_vec(p6, 4, 6, 10000.0f);
    EXPECT_NEAR(seq_rope.at({0, 0, 0}), p5[0], 1e-6f);
    EXPECT_NEAR(seq_rope.at({1, 0, 0}), p6[0], 1e-6f);

    EXPECT_THROW(rope(Tensor::zeros({3}), 0));
    EXPECT_THROW(rope(x, -1));
}

NANOLLM_TEST(ops_embedding_lookup) {
    Tensor weight = make_seq(5, 3, 0.0f, 1.0f);
    Tensor out = embedding_lookup(weight, {0, 4, 2});
    EXPECT_TRUE(out.shape() == Shape({3, 3}));
    EXPECT_NEAR(out.at({0, 0}), 0.0f, 0.0f);
    EXPECT_NEAR(out.at({1, 0}), 12.0f, 0.0f);
    EXPECT_NEAR(out.at({2, 2}), 8.0f, 0.0f);
    EXPECT_THROW(embedding_lookup(weight, {5}));
    EXPECT_THROW(embedding_lookup(weight, {-1}));
    Tensor empty = embedding_lookup(weight, {});
    EXPECT_TRUE(empty.shape() == Shape({0, 3}));
}

NANOLLM_TEST(ops_add_mul_and_diffs) {
    Tensor a = Tensor::from_vector({2, 2}, {1, 2, 3, 4});
    Tensor b = Tensor::from_vector({2, 2}, {4, 3, 2, 1});
    Tensor s = add(a, b);
    Tensor p = mul(a, b);
    Tensor scaled = mul_scalar(a, 0.5f);
    EXPECT_NEAR(s[0], 5.0f, 0.0f);
    EXPECT_NEAR(p[3], 4.0f, 0.0f);
    EXPECT_NEAR(scaled[2], 1.5f, 0.0f);

    Tensor a_t = a.transpose(0, 1);
    Tensor b_t = b.transpose(0, 1);
    Tensor s_t = add(a_t, b_t);
    EXPECT_NEAR(s_t.at({0, 1}), 5.0f, 0.0f);

    EXPECT_NEAR(max_abs_diff(a, a), 0.0f, 0.0f);
    EXPECT_NEAR(frobenius_diff(a, b), std::sqrt(9.0f + 1.0f + 1.0f + 9.0f), 1e-6f);
    EXPECT_THROW(add(a, Tensor::zeros({2, 3})));
}

NANOLLM_TEST(ops_numeric_stress_determinism) {
    Tensor a = make_seq(32, 32, -0.5f, 0.002f);
    Tensor b = make_seq(32, 32, 0.25f, -0.001f);
    Tensor c1 = matmul(a, b);
    Tensor c2 = matmul(a, b);
    EXPECT_NEAR(max_abs_diff(c1, c2), 0.0f, 0.0f);

    Tensor x = make_seq(4, 64, -2.0f, 0.05f);
    Tensor w = Tensor::full({64}, 1.0f);
    Tensor n1 = rmsnorm(x, w);
    Tensor n2 = rmsnorm(x, w);
    EXPECT_NEAR(max_abs_diff(n1, n2), 0.0f, 0.0f);
    const auto probs = softmax(n1).to_vector();
    for (index_t r = 0; r < 4; ++r) {
        f32 sum = 0.0f;
        for (index_t c = 0; c < 64; ++c) {
            const f32 p = probs[static_cast<std::size_t>(r * 64 + c)];
            EXPECT_TRUE(p >= 0.0f);
            sum += p;
        }
        EXPECT_NEAR(sum, 1.0f, 1e-5f);
    }
}

NANOLLM_TEST(ops_rope_half_matches_rotate_half_formula) {
    // head_dim=4, pos=2, theta=10000
    Tensor x = Tensor::from_vector({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    Tensor y = rope(x, 2, 10000.0f, RopeLayout::Half);
    const f32 inv_dim = 1.0f / 4.0f;
    const f32 f0 = 1.0f / std::pow(10000.0f, 0.0f * inv_dim);
    const f32 f1 = 1.0f / std::pow(10000.0f, 2.0f * inv_dim);
    const f32 a0 = 2.0f * f0;
    const f32 a1 = 2.0f * f1;
    const f32 c0 = std::cos(a0), s0 = std::sin(a0);
    const f32 c1 = std::cos(a1), s1 = std::sin(a1);
    // x=[1,2,3,4], half pairs (1,3) and (2,4)
    EXPECT_NEAR(y[0], 1.0f * c0 + (-3.0f) * s0, 1e-5f);
    EXPECT_NEAR(y[2], 3.0f * c0 + 1.0f * s0, 1e-5f);
    EXPECT_NEAR(y[1], 2.0f * c1 + (-4.0f) * s1, 1e-5f);
    EXPECT_NEAR(y[3], 4.0f * c1 + 2.0f * s1, 1e-5f);
    // Interleaved must differ at this pos
    Tensor z = rope(x, 2, 10000.0f, RopeLayout::Interleaved);
    EXPECT_TRUE(max_abs_diff(y, z) > 1e-3f);
}

NANOLLM_TEST(ops_rope_linear_scaling_matches_inv_freq_div_factor) {
    // inv_freq_linear[j] = inv_freq_default[j] / factor
    const index_t dim = 64;
    f32 inv_def[32];
    f32 inv_lin[32];
    f32 af = 0;
    RopeScaling def{};
    def.type = RopeScalingType::Default;
    compute_rope_inv_freq(inv_def, dim, 10000.0f, def, 2048, 2048, &af);
    RopeScaling lin{};
    lin.type = RopeScalingType::Linear;
    lin.factor = 4.0f;
    compute_rope_inv_freq(inv_lin, dim, 10000.0f, lin, 2048, 2048, &af);
    for (index_t j = 0; j < 32; ++j) {
        const f32 expect = inv_def[j] / 4.0f;
        EXPECT_TRUE(std::fabs(inv_lin[j] - expect) < 1e-6f * std::max(1.0f, std::fabs(expect)));
    }
}

NANOLLM_TEST(ops_rope_dynamic_ntk_unchanged_at_max_pos) {
    // When seq_len == max_pos, dynamic base scale factor is 1 → same as default.
    const index_t dim = 64;
    f32 inv_def[32];
    f32 inv_dyn[32];
    f32 af = 0;
    RopeScaling def{};
    compute_rope_inv_freq(inv_def, dim, 10000.0f, def, 2048, 2048, &af);
    RopeScaling dyn{};
    dyn.type = RopeScalingType::Dynamic;
    dyn.factor = 8.0f;
    compute_rope_inv_freq(inv_dyn, dim, 10000.0f, dyn, 2048, 2048, &af);
    for (index_t j = 0; j < 32; ++j) {
        EXPECT_TRUE(std::fabs(inv_dyn[j] - inv_def[j]) < 1e-5f * std::max(1.0f, std::fabs(inv_def[j])));
    }
}

NANOLLM_TEST(ops_rope_dynamic_ntk_changes_when_seq_grows) {
    const index_t dim = 64;
    f32 inv_short[32];
    f32 inv_long[32];
    f32 af = 0;
    RopeScaling dyn{};
    dyn.type = RopeScalingType::Dynamic;
    dyn.factor = 4.0f;
    compute_rope_inv_freq(inv_short, dim, 10000.0f, dyn, 2048, 2048, &af);
    compute_rope_inv_freq(inv_long, dim, 10000.0f, dyn, 2048, 8192, &af);
    // Lower frequencies (larger j) should differ when base increases.
    f32 max_rel = 0.0f;
    for (index_t j = 0; j < 32; ++j) {
        max_rel = std::max(max_rel, std::fabs(inv_long[j] - inv_short[j]) /
                                        std::max(1e-12f, std::fabs(inv_short[j])));
    }
    EXPECT_TRUE(max_rel > 1e-3f);
}

NANOLLM_TEST(ops_rope_yarn_matches_hf_formula_sample) {
    // Cross-check a few inv_freq values against transformers.modeling_rope_utils logic (reimplemented).
    const index_t dim = 64;
    const f32 base = 10000.0f;
    const f32 factor = 8.0f;
    const index_t orig_max = 4096;
    f32 inv[32];
    f32 af = 0;
    RopeScaling yarn{};
    yarn.type = RopeScalingType::Yarn;
    yarn.factor = factor;
    yarn.original_max_position_embeddings = orig_max;
    yarn.beta_fast = 32.0f;
    yarn.beta_slow = 1.0f;
    yarn.yarn_truncate = true;
    compute_rope_inv_freq(inv, dim, base, yarn, /*max_pos=*/32768, /*seq_len=*/0, &af);
    EXPECT_TRUE(af > 1.0f);  // mscale for factor 8

    // Manual HF blend for j=0 (highest frequency): often near extrapolation end of ramp.
    auto find_corr = [&](f32 num_rot) {
        return (static_cast<f32>(dim) *
                std::log(static_cast<f32>(orig_max) / (num_rot * 2.0f * 3.14159265358979323846f))) /
               (2.0f * std::log(base));
    };
    f32 low = std::floor(find_corr(32.0f));
    f32 high = std::ceil(find_corr(1.0f));
    low = std::max(low, 0.0f);
    high = std::min(high, static_cast<f32>(dim - 1));
    for (index_t j : {0, 8, 16, 31}) {
        const f32 pos_freq = std::pow(base, static_cast<f32>(2 * j) / static_cast<f32>(dim));
        const f32 inv_ext = 1.0f / pos_freq;
        const f32 inv_int = 1.0f / (factor * pos_freq);
        f32 ramp = 0.0f;
        if (high != low) {
            ramp = (static_cast<f32>(j) - low) / (high - low);
            if (ramp < 0) ramp = 0;
            if (ramp > 1) ramp = 1;
        }
        const f32 inv_ext_factor = 1.0f - ramp;
        const f32 expect = inv_int * (1.0f - inv_ext_factor) + inv_ext * inv_ext_factor;
        EXPECT_TRUE(std::fabs(inv[j] - expect) < 1e-5f * std::max(1.0f, std::fabs(expect)));
    }
}

NANOLLM_TEST(ops_rope_yarn_attention_factor_scales_rotation) {
    // With attention_factor=2, rotated vector should match default applied twice on the trig scale.
    Tensor x = Tensor::from_vector({8}, {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f});
    Tensor a = x.clone();
    Tensor b = x.clone();
    RopeScaling def{};
    rope_inplace(a, 7, 10000.0f, RopeLayout::Half, def, 2048, 8);
    RopeScaling yarn{};
    yarn.type = RopeScalingType::Yarn;
    yarn.factor = 1.0f;  // inv_freq same as default when factor=1
    yarn.original_max_position_embeddings = 2048;
    yarn.attention_factor = 2.0f;
    rope_inplace(b, 7, 10000.0f, RopeLayout::Half, yarn, 2048, 8);
    // Not equal to a; attention_factor multiplies cos/sin.
    EXPECT_TRUE(max_abs_diff(a, b) > 1e-4f);
}

NANOLLM_TEST(ops_rope_longrope_switches_factors_by_seq_len) {
    const index_t dim = 8;
    const index_t nfreq = 4;
    RopeScaling sc{};
    sc.type = RopeScalingType::Longrope;
    sc.original_max_position_embeddings = 100;
    sc.factor = 2.0f;
    sc.short_factor = {1.0f, 1.0f, 1.0f, 1.0f};
    sc.long_factor = {2.0f, 2.0f, 2.0f, 2.0f};
    f32 inv_s[4], inv_l[4], af = 0;
    compute_rope_inv_freq(inv_s, dim, 10000.0f, sc, 200, /*seq_len=*/50, &af);
    compute_rope_inv_freq(inv_l, dim, 10000.0f, sc, 200, /*seq_len=*/150, &af);
    // long factors double the denominator → inv_freq halves
    for (index_t j = 0; j < nfreq; ++j) {
        EXPECT_TRUE(std::fabs(inv_l[j] * 2.0f - inv_s[j]) < 1e-5f * std::max(1.0f, std::fabs(inv_s[j])));
    }
}

NANOLLM_TEST(ops_matmul_thread_env_smoke) {
    // Ensure multi-thread path produces same result as single-thread for a larger matmul.
    // N>=256 and M*N*K >= 1<<18 to hit the parallel branch + thread pool.
    setenv("NANOLLM_NUM_THREADS", "1", 1);
    Tensor a = Tensor::empty({8, 256});
    Tensor b = Tensor::empty({256, 256});
    fill_synthetic(a, 1, 0.01f);
    fill_synthetic(b, 2, 0.01f);
    Tensor y1 = matmul(a, b);
    setenv("NANOLLM_NUM_THREADS", "4", 1);
    Tensor y4 = matmul(a, b);
    EXPECT_TRUE(max_abs_diff(y1, y4) < 1e-4f);
    // Pool reuse: second parallel call must also match.
    Tensor y4b = matmul(a, b);
    EXPECT_TRUE(max_abs_diff(y1, y4b) < 1e-4f);
    setenv("NANOLLM_NUM_THREADS", "2", 1);
    Tensor y2 = matmul(a, b);
    EXPECT_TRUE(max_abs_diff(y1, y2) < 1e-4f);
    setenv("NANOLLM_NUM_THREADS", "1", 1);
}

NANOLLM_TEST(ops_fused_attention_causal_matches_manual) {
    // Tq=Tk=3, n_heads=2, n_kv=1, head_dim=4 — GQA
    const index_t T = 3, nh = 2, nkv = 1, hd = 4;
    std::vector<f32> qv(static_cast<std::size_t>(T * nh * hd));
    std::vector<f32> kv(static_cast<std::size_t>(T * nkv * hd));
    std::vector<f32> vv(static_cast<std::size_t>(T * nkv * hd));
    for (std::size_t i = 0; i < qv.size(); ++i) qv[i] = 0.01f * static_cast<f32>(i + 1);
    for (std::size_t i = 0; i < kv.size(); ++i) {
        kv[i] = 0.02f * static_cast<f32>(i + 1);
        vv[i] = 0.03f * static_cast<f32>(i + 1);
    }
    Tensor q = Tensor::from_vector({T, nh, hd}, qv);
    Tensor k = Tensor::from_vector({T, nkv, hd}, kv);
    Tensor v = Tensor::from_vector({T, nkv, hd}, vv);
    Tensor out;
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(hd));
    fused_attention_causal(q, k, v, out, scale, /*q_pos0=*/0, /*kv_pos0=*/0);

    // Manual reference for query t=2, head 0
    std::vector<f32> scores(static_cast<std::size_t>(T));
    f32 max_s = -1e30f;
    for (index_t t = 0; t < T; ++t) {
        f32 dot = 0.0f;
        for (index_t d = 0; d < hd; ++d) {
            dot += q.at({2, 0, d}) * k.at({t, 0, d});
        }
        scores[static_cast<std::size_t>(t)] = dot * scale;
        max_s = std::max(max_s, scores[static_cast<std::size_t>(t)]);
    }
    f32 sum = 0.0f;
    for (index_t t = 0; t < T; ++t) {
        scores[static_cast<std::size_t>(t)] = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
        sum += scores[static_cast<std::size_t>(t)];
    }
    std::vector<f32> ref(static_cast<std::size_t>(hd), 0.0f);
    for (index_t t = 0; t < T; ++t) {
        const f32 p = scores[static_cast<std::size_t>(t)] / sum;
        for (index_t d = 0; d < hd; ++d) {
            ref[static_cast<std::size_t>(d)] += p * v.at({t, 0, d});
        }
    }
    for (index_t d = 0; d < hd; ++d) {
        EXPECT_NEAR(out.at({2, 0, d}), ref[static_cast<std::size_t>(d)], 1e-5f);
    }
    // Causal: query 0 only attends to key 0 — recompute quickly
    {
        f32 s0 = 0.0f;
        for (index_t d = 0; d < hd; ++d) s0 += q.at({0, 1, d}) * k.at({0, 0, d});
        s0 *= scale;
        // softmax of single score is 1
        for (index_t d = 0; d < hd; ++d) {
            EXPECT_NEAR(out.at({0, 1, d}), v.at({0, 0, d}), 1e-5f);
        }
        (void)s0;
    }
}

NANOLLM_TEST(ops_hsum_helpers_match_scalar) {
    std::vector<f32> vals = {1.0f, -2.0f, 3.5f, 0.25f, -0.5f, 4.0f, 1.5f, -1.0f, 2.0f};
    f32 ref_sq = 0.0f, ref_sum = 0.0f, ref_max = vals[0];
    for (f32 v : vals) {
        ref_sq += v * v;
        ref_sum += v;
        ref_max = std::max(ref_max, v);
    }
    EXPECT_NEAR(hsum_sq(vals.data(), static_cast<index_t>(vals.size())), ref_sq, 1e-5f);
    EXPECT_NEAR(hsum(vals.data(), static_cast<index_t>(vals.size())), ref_sum, 1e-5f);
    EXPECT_NEAR(hmax(vals.data(), static_cast<index_t>(vals.size())), ref_max, 0.0f);
}
