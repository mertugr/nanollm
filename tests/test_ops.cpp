#include "nanollm/ops.hpp"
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
