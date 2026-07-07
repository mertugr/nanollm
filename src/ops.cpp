#include "nanollm/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace nanollm {
namespace {

constexpr index_t kBlockM = 64;
constexpr index_t kBlockN = 64;
constexpr index_t kBlockK = 64;

void require_same_shape(const Tensor& a, const Tensor& b, const char* op) {
    if (a.shape() != b.shape()) {
        throw ShapeError(std::string(op) + " shape mismatch: " + a.shape().to_string() + " vs " +
                         b.shape().to_string());
    }
}

void ensure_out_shape(Tensor& out, const Shape& shape) {
    if (out.data() == nullptr || out.shape() != shape) {
        out = Tensor::empty(shape);
        return;
    }
    if (!out.is_contiguous()) {
        throw ValueError("output tensor must be contiguous");
    }
}

f32 load_strided(const Tensor& t, index_t i0, index_t i1) {
    return t.data()[i0 * t.strides()[0] + i1 * t.strides()[1]];
}

void store_strided(Tensor& t, index_t i0, index_t i1, f32 v) {
    t.data()[i0 * t.strides()[0] + i1 * t.strides()[1]] = v;
}

void matmul_blocked_contiguous(const f32* a, const f32* b, f32* c, index_t M, index_t N, index_t K) {
    std::memset(c, 0, static_cast<std::size_t>(M * N) * sizeof(f32));

    for (index_t i0 = 0; i0 < M; i0 += kBlockM) {
        const index_t i_max = std::min(i0 + kBlockM, M);
        for (index_t j0 = 0; j0 < N; j0 += kBlockN) {
            const index_t j_max = std::min(j0 + kBlockN, N);
            for (index_t k0 = 0; k0 < K; k0 += kBlockK) {
                const index_t k_max = std::min(k0 + kBlockK, K);
                for (index_t i = i0; i < i_max; ++i) {
                    const f32* a_row = a + i * K;
                    f32* c_row = c + i * N;
                    for (index_t k = k0; k < k_max; ++k) {
                        const f32 aik = a_row[k];
                        const f32* b_row = b + k * N;
                        index_t j = j0;
                        for (; j + 3 < j_max; j += 4) {
                            c_row[j] += aik * b_row[j];
                            c_row[j + 1] += aik * b_row[j + 1];
                            c_row[j + 2] += aik * b_row[j + 2];
                            c_row[j + 3] += aik * b_row[j + 3];
                        }
                        for (; j < j_max; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

void matmul_strided(const Tensor& a, const Tensor& b, Tensor& out) {
    const index_t M = a.size(0);
    const index_t K = a.size(1);
    const index_t N = b.size(1);
    for (index_t i = 0; i < M; ++i) {
        for (index_t j = 0; j < N; ++j) {
            f32 sum = 0.0f;
            for (index_t k = 0; k < K; ++k) {
                sum += load_strided(a, i, k) * load_strided(b, k, j);
            }
            store_strided(out, i, j, sum);
        }
    }
}

void validate_matmul_shapes(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw ShapeError("matmul expects rank-2 tensors");
    }
    if (a.size(1) != b.size(0)) {
        throw ShapeError("matmul inner dimensions mismatch: " + a.shape().to_string() + " @ " +
                         b.shape().to_string());
    }
}

index_t last_dim(const Tensor& t) {
    if (t.ndim() == 0) {
        throw ShapeError("expected rank >= 1");
    }
    return t.size(t.ndim() - 1);
}

index_t outer_numel(const Tensor& t) {
    const index_t ld = last_dim(t);
    if (ld == 0) {
        return 0;
    }
    return t.numel() / ld;
}

void apply_unary_contiguous(const Tensor& x, Tensor& out, f32 (*fn)(f32)) {
    const index_t n = x.numel();
    const f32* in = x.data();
    f32* o = out.data();
    for (index_t i = 0; i < n; ++i) {
        o[i] = fn(in[i]);
    }
}

f32 silu_scalar(f32 v) {
    const f32 sig = 1.0f / (1.0f + std::exp(-v));
    return v * sig;
}

void apply_rope_interleaved(f32* x, index_t head_dim, index_t pos, f32 theta) {
    // Meta / llama2.c: rotate pairs (0,1), (2,3), ...
    const f32 inv_dim = 1.0f / static_cast<f32>(head_dim);
    for (index_t i = 0; i < head_dim; i += 2) {
        const f32 freq = 1.0f / std::pow(theta, static_cast<f32>(i) * inv_dim);
        const f32 angle = static_cast<f32>(pos) * freq;
        const f32 c = std::cos(angle);
        const f32 s = std::sin(angle);
        const f32 x0 = x[i];
        const f32 x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

void apply_rope_half(f32* x, index_t head_dim, index_t pos, f32 theta) {
    // Hugging Face Llama: rotate_half on (i, i+d/2) with freqs for arange(0,d,2)/d.
    // Use a stack buffer — head_dim is small (typically 64–256). Avoids per-head heap (C-7).
    constexpr index_t kMaxHeadDim = 512;
    if (head_dim > kMaxHeadDim) {
        throw ValueError("apply_rope_half head_dim exceeds stack buffer (512); increase kMaxHeadDim");
    }
    const index_t half = head_dim / 2;
    const f32 inv_dim = 1.0f / static_cast<f32>(head_dim);
    f32 orig[kMaxHeadDim];
    std::memcpy(orig, x, static_cast<std::size_t>(head_dim) * sizeof(f32));
    for (index_t i = 0; i < half; ++i) {
        const f32 freq = 1.0f / std::pow(theta, static_cast<f32>(2 * i) * inv_dim);
        const f32 angle = static_cast<f32>(pos) * freq;
        const f32 c = std::cos(angle);
        const f32 s = std::sin(angle);
        const f32 x1 = orig[static_cast<std::size_t>(i)];
        const f32 x2 = orig[static_cast<std::size_t>(i + half)];
        // q * cos + rotate_half(q) * sin, rotate_half = cat(-x2, x1)
        x[i] = x1 * c + (-x2) * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

void apply_rope_vector(f32* x, index_t head_dim, index_t pos, f32 theta, RopeLayout layout) {
    if (head_dim % 2 != 0) {
        throw ValueError("RoPE head_dim must be even");
    }
    if (layout == RopeLayout::Half) {
        apply_rope_half(x, head_dim, pos, theta);
    } else {
        apply_rope_interleaved(x, head_dim, pos, theta);
    }
}

}  // namespace

void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out) {
    validate_matmul_shapes(a, b);
    const Shape out_shape{a.size(0), b.size(1)};
    ensure_out_shape(out, out_shape);
    matmul_strided(a, b, out);
}

Tensor matmul_naive(const Tensor& a, const Tensor& b) {
    Tensor out;
    matmul_naive(a, b, out);
    return out;
}

void matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    validate_matmul_shapes(a, b);
    const index_t M = a.size(0);
    const index_t K = a.size(1);
    const index_t N = b.size(1);
    ensure_out_shape(out, Shape{M, N});

    if (M == 0 || N == 0) {
        return;
    }
    if (K == 0) {
        out.fill(0.0f);
        return;
    }

    if (a.is_contiguous() && b.is_contiguous() && out.is_contiguous()) {
        matmul_blocked_contiguous(a.data(), b.data(), out.data(), M, N, K);
        return;
    }

    const Tensor a_c = a.contiguous();
    const Tensor b_c = b.contiguous();
    if (out.is_contiguous()) {
        matmul_blocked_contiguous(a_c.data(), b_c.data(), out.data(), M, N, K);
    } else {
        Tensor tmp = Tensor::empty(Shape{M, N});
        matmul_blocked_contiguous(a_c.data(), b_c.data(), tmp.data(), M, N, K);
        out.copy_from(tmp);
    }
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    Tensor out;
    matmul(a, b, out);
    return out;
}

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, f32 eps) {
    if (weight.ndim() != 1) {
        throw ShapeError("rmsnorm weight must be rank-1");
    }
    if (last_dim(x) != weight.size(0)) {
        throw ShapeError("rmsnorm last dim must match weight length");
    }
    if (eps <= 0.0f) {
        throw ValueError("rmsnorm eps must be positive");
    }
    ensure_out_shape(out, x.shape());

    const index_t cols = last_dim(x);
    const index_t rows = outer_numel(x);
    const Tensor x_c = x.contiguous();
    const Tensor w_c = weight.contiguous();
    f32* o = out.data();
    const f32* in = x_c.data();
    const f32* w = w_c.data();

    for (index_t r = 0; r < rows; ++r) {
        const f32* row = in + r * cols;
        f32* out_row = o + r * cols;
        f32 sum_sq = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            sum_sq += row[c] * row[c];
        }
        const f32 scale = 1.0f / std::sqrt(sum_sq / static_cast<f32>(cols) + eps);
        for (index_t c = 0; c < cols; ++c) {
            out_row[c] = row[c] * scale * w[c];
        }
    }
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, f32 eps) {
    Tensor out;
    rmsnorm(x, weight, out, eps);
    return out;
}

void softmax_inplace(Tensor& x) {
    if (x.empty()) {
        return;
    }
    Tensor cont = x.is_contiguous() ? x : x.contiguous();
    const index_t cols = last_dim(cont);
    const index_t rows = outer_numel(cont);
    f32* data = cont.data();

    for (index_t r = 0; r < rows; ++r) {
        f32* row = data + r * cols;
        f32 max_v = row[0];
        for (index_t c = 1; c < cols; ++c) {
            max_v = std::max(max_v, row[c]);
        }
        f32 sum = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            row[c] = std::exp(row[c] - max_v);
            sum += row[c];
        }
        const f32 inv = (sum == 0.0f) ? 0.0f : 1.0f / sum;
        for (index_t c = 0; c < cols; ++c) {
            row[c] *= inv;
        }
    }

    if (!x.is_contiguous()) {
        x.copy_from(cont);
    }
}

Tensor softmax(const Tensor& x) {
    Tensor out = x.contiguous().clone();
    softmax_inplace(out);
    return out;
}

void silu(const Tensor& x, Tensor& out) {
    ensure_out_shape(out, x.shape());
    if (x.is_contiguous() && out.is_contiguous()) {
        apply_unary_contiguous(x, out, silu_scalar);
        return;
    }
    const auto values = x.to_vector();
    Tensor tmp = Tensor::from_vector(x.shape(), values);
    apply_unary_contiguous(tmp, tmp, silu_scalar);
    out.copy_from(tmp);
}

Tensor silu(const Tensor& x) {
    Tensor out;
    silu(x, out);
    return out;
}

void silu_inplace(Tensor& x) { silu(x, x); }

void rope_inplace(Tensor& x, index_t pos, f32 theta, RopeLayout layout) {
    if (x.ndim() < 1 || x.ndim() > 3) {
        throw ShapeError("rope expects rank 1, 2, or 3");
    }
    if (pos < 0) {
        throw ValueError("rope position must be non-negative");
    }
    if (!(theta > 0.0f)) {
        throw ValueError("rope theta must be positive");
    }

    Tensor cont = x.is_contiguous() ? x : x.contiguous();
    const index_t head_dim = last_dim(cont);
    if (head_dim % 2 != 0) {
        throw ValueError("RoPE last dimension must be even");
    }

    if (cont.ndim() == 1) {
        apply_rope_vector(cont.data(), head_dim, pos, theta, layout);
    } else if (cont.ndim() == 2) {
        const index_t n_heads = cont.size(0);
        for (index_t h = 0; h < n_heads; ++h) {
            apply_rope_vector(cont.data() + h * head_dim, head_dim, pos, theta, layout);
        }
    } else {
        const index_t seq = cont.size(0);
        const index_t n_heads = cont.size(1);
        for (index_t t = 0; t < seq; ++t) {
            for (index_t h = 0; h < n_heads; ++h) {
                f32* row = cont.data() + (t * n_heads + h) * head_dim;
                apply_rope_vector(row, head_dim, pos + t, theta, layout);
            }
        }
    }

    if (!x.is_contiguous()) {
        x.copy_from(cont);
    } else if (cont.data() != x.data()) {
        x.copy_from(cont);
    }
}

Tensor rope(const Tensor& x, index_t pos, f32 theta, RopeLayout layout) {
    Tensor out = x.contiguous().clone();
    rope_inplace(out, pos, theta, layout);
    return out;
}

void embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens, Tensor& out) {
    if (weight.ndim() != 2) {
        throw ShapeError("embedding weight must be rank-2 [vocab, dim]");
    }
    const index_t vocab = weight.size(0);
    const index_t dim = weight.size(1);
    const index_t n = static_cast<index_t>(tokens.size());
    ensure_out_shape(out, Shape{n, dim});
    if (n == 0) {
        return;
    }

    const Tensor w = weight.contiguous();
    for (index_t i = 0; i < n; ++i) {
        const index_t id = tokens[static_cast<std::size_t>(i)];
        if (id < 0 || id >= vocab) {
            throw IndexError("embedding token id " + std::to_string(id) + " out of range [0, " +
                             std::to_string(vocab) + ")");
        }
        std::memcpy(out.data() + i * dim, w.data() + id * dim,
                    static_cast<std::size_t>(dim) * sizeof(f32));
    }
}

Tensor embedding_lookup(const Tensor& weight, const std::vector<index_t>& tokens) {
    Tensor out;
    embedding_lookup(weight, tokens, out);
    return out;
}

void add(const Tensor& a, const Tensor& b, Tensor& out) {
    require_same_shape(a, b, "add");
    ensure_out_shape(out, a.shape());
    if (a.is_contiguous() && b.is_contiguous() && out.is_contiguous()) {
        const index_t n = a.numel();
        const f32* pa = a.data();
        const f32* pb = b.data();
        f32* po = out.data();
        for (index_t i = 0; i < n; ++i) {
            po[i] = pa[i] + pb[i];
        }
        return;
    }
    const auto va = a.to_vector();
    const auto vb = b.to_vector();
    std::vector<f32> vo(va.size());
    for (std::size_t i = 0; i < va.size(); ++i) {
        vo[i] = va[i] + vb[i];
    }
    out.copy_from(Tensor::from_vector(a.shape(), vo));
}

Tensor add(const Tensor& a, const Tensor& b) {
    Tensor out;
    add(a, b, out);
    return out;
}

void add_inplace(Tensor& a, const Tensor& b) { add(a, b, a); }

void mul(const Tensor& a, const Tensor& b, Tensor& out) {
    require_same_shape(a, b, "mul");
    ensure_out_shape(out, a.shape());
    if (a.is_contiguous() && b.is_contiguous() && out.is_contiguous()) {
        const index_t n = a.numel();
        const f32* pa = a.data();
        const f32* pb = b.data();
        f32* po = out.data();
        for (index_t i = 0; i < n; ++i) {
            po[i] = pa[i] * pb[i];
        }
        return;
    }
    const auto va = a.to_vector();
    const auto vb = b.to_vector();
    std::vector<f32> vo(va.size());
    for (std::size_t i = 0; i < va.size(); ++i) {
        vo[i] = va[i] * vb[i];
    }
    out.copy_from(Tensor::from_vector(a.shape(), vo));
}

Tensor mul(const Tensor& a, const Tensor& b) {
    Tensor out;
    mul(a, b, out);
    return out;
}

void mul_scalar(const Tensor& x, f32 scale, Tensor& out) {
    ensure_out_shape(out, x.shape());
    if (x.is_contiguous() && out.is_contiguous()) {
        const index_t n = x.numel();
        const f32* px = x.data();
        f32* po = out.data();
        for (index_t i = 0; i < n; ++i) {
            po[i] = px[i] * scale;
        }
        return;
    }
    auto values = x.to_vector();
    for (f32& v : values) {
        v *= scale;
    }
    out.copy_from(Tensor::from_vector(x.shape(), values));
}

Tensor mul_scalar(const Tensor& x, f32 scale) {
    Tensor out;
    mul_scalar(x, scale, out);
    return out;
}

f32 max_abs_diff(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b, "max_abs_diff");
    const auto va = a.to_vector();
    const auto vb = b.to_vector();
    f32 m = 0.0f;
    for (std::size_t i = 0; i < va.size(); ++i) {
        m = std::max(m, std::fabs(va[i] - vb[i]));
    }
    return m;
}

f32 frobenius_diff(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b, "frobenius_diff");
    const auto va = a.to_vector();
    const auto vb = b.to_vector();
    f32 sum = 0.0f;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const f32 d = va[i] - vb[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

}  // namespace nanollm
