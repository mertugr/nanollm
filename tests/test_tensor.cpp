#include "nanollm/ops.hpp"
#include "nanollm/tensor.hpp"
#include "test_harness.hpp"

#include <vector>

using namespace nanollm;

NANOLLM_TEST(tensor_zeros_and_shape) {
    Tensor t = Tensor::zeros({2, 3});
    EXPECT_TRUE(t.ndim() == 2);
    EXPECT_TRUE(t.size(0) == 2);
    EXPECT_TRUE(t.size(1) == 3);
    EXPECT_TRUE(t.numel() == 6);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_TRUE(t.owns_storage());
    for (index_t i = 0; i < t.numel(); ++i) {
        EXPECT_NEAR(t[i], 0.0f, 0.0f);
    }
}

NANOLLM_TEST(tensor_from_vector_and_at) {
    Tensor t = Tensor::from_vector({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    EXPECT_NEAR(t.at({0, 0}), 1.0f, 0.0f);
    EXPECT_NEAR(t.at({0, 1}), 2.0f, 0.0f);
    EXPECT_NEAR(t.at({1, 0}), 3.0f, 0.0f);
    EXPECT_NEAR(t.at({1, 1}), 4.0f, 0.0f);
    EXPECT_THROW(t.at({2, 0}));
    EXPECT_THROW(Tensor::from_vector({2, 2}, {1.0f}));
}

NANOLLM_TEST(tensor_reshape_view_clone) {
    Tensor t = Tensor::from_vector({2, 3}, {0, 1, 2, 3, 4, 5});
    Tensor r = t.reshape({3, 2});
    EXPECT_TRUE(r.shape() == Shape({3, 2}));
    EXPECT_NEAR(r.at({2, 1}), 5.0f, 0.0f);
    EXPECT_TRUE(r.data() == t.data());

    Tensor v = t.view({6});
    EXPECT_TRUE(v.numel() == 6);
    EXPECT_THROW(t.reshape({4, 2}));

    Tensor c = t.clone();
    EXPECT_TRUE(c.data() != t.data());
    c[0] = 99.0f;
    EXPECT_NEAR(t[0], 0.0f, 0.0f);
}

NANOLLM_TEST(tensor_transpose_slice_contiguous) {
    Tensor t = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor tr = t.transpose(0, 1);
    EXPECT_TRUE(tr.shape() == Shape({3, 2}));
    EXPECT_TRUE(!tr.is_contiguous());
    EXPECT_NEAR(tr.at({0, 1}), 4.0f, 0.0f);
    EXPECT_NEAR(tr.at({2, 0}), 3.0f, 0.0f);
    EXPECT_THROW((void)tr[0]);

    Tensor c = tr.contiguous();
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_NEAR(c.at({0, 0}), 1.0f, 0.0f);
    EXPECT_NEAR(c.at({0, 1}), 4.0f, 0.0f);
    EXPECT_NEAR(c.at({1, 0}), 2.0f, 0.0f);
    EXPECT_NEAR(c.at({2, 1}), 6.0f, 0.0f);

    Tensor row = t.slice(0, 1, 2);
    EXPECT_TRUE(row.shape() == Shape({1, 3}));
    EXPECT_NEAR(row.at({0, 0}), 4.0f, 0.0f);
    EXPECT_THROW(t.slice(0, 0, 3));
    EXPECT_THROW(t.slice(0, 2, 1));
}

NANOLLM_TEST(tensor_fill_copy_raw_view) {
    Tensor a = Tensor::empty({2, 2});
    a.fill(3.5f);
    for (index_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(a[i], 3.5f, 0.0f);
    }

    Tensor b = Tensor::zeros({2, 2});
    b.copy_from(a);
    EXPECT_NEAR(max_abs_diff(a, b), 0.0f, 0.0f);
    EXPECT_THROW(b.copy_from(Tensor::zeros({2, 3})));

    std::vector<f32> raw = {9, 8, 7, 6};
    Tensor view = Tensor::from_raw({2, 2}, raw.data());
    EXPECT_TRUE(!view.owns_storage());
    EXPECT_NEAR(view.at({1, 1}), 6.0f, 0.0f);
    view.at({0, 0}) = 1.0f;
    EXPECT_NEAR(raw[0], 1.0f, 0.0f);
}

NANOLLM_TEST(tensor_shape_edge_cases) {
    EXPECT_THROW(Tensor::empty(Shape{}));
    EXPECT_THROW(Shape({-1, 2}));
    Tensor z = Tensor::zeros({0, 4});
    EXPECT_TRUE(z.numel() == 0);
    EXPECT_TRUE(z.empty());

    ModelConfig cfg;
    cfg.dim = 64;
    cfg.n_heads = 8;
    cfg.n_kv_heads = 2;
    EXPECT_TRUE(cfg.head_dim() == 8);
    EXPECT_TRUE(cfg.kv_head_groups() == 4);
    cfg.n_heads = 7;
    EXPECT_THROW(cfg.head_dim());
}

NANOLLM_TEST(tensor_to_vector_strided) {
    Tensor t = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6}).transpose(0, 1);
    const auto values = t.to_vector();
    EXPECT_TRUE(values.size() == 6);
    EXPECT_NEAR(values[0], 1.0f, 0.0f);
    EXPECT_NEAR(values[1], 4.0f, 0.0f);
    EXPECT_NEAR(values[2], 2.0f, 0.0f);
    EXPECT_NEAR(values[5], 6.0f, 0.0f);
}
