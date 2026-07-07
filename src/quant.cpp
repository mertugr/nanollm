#include "nanollm/quant.hpp"

#include "nanollm/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace nanollm {
namespace {

constexpr f32 kQMax = 127.0f;

void require_contiguous_matrix(const Tensor& t, const char* name) {
    if (t.ndim() != 2) {
        throw ShapeError(std::string(name) + " must be rank-2");
    }
    if (!t.is_contiguous()) {
        throw ValueError(std::string(name) + " must be contiguous");
    }
}

}  // namespace

void QuantMatrix::validate() const {
    if (rows < 0 || cols < 0) {
        throw ValueError("QuantMatrix dimensions must be non-negative");
    }
    if (empty()) {
        if (!q.empty() || !scale.empty()) {
            throw ValueError("empty QuantMatrix must not carry payload");
        }
        return;
    }
    if (q.size() != numel()) {
        throw ShapeError("QuantMatrix q size mismatch");
    }
    if (static_cast<index_t>(scale.size()) != cols) {
        throw ShapeError("QuantMatrix scale size must equal cols");
    }
    for (f32 s : scale) {
        if (!(s >= 0.0f) || !std::isfinite(s)) {
            throw ValueError("QuantMatrix scales must be finite and non-negative");
        }
    }
}

QuantMatrix quantize_matrix_per_column(const Tensor& w_f32) {
    require_contiguous_matrix(w_f32, "quantize_matrix_per_column input");
    const index_t K = w_f32.size(0);
    const index_t N = w_f32.size(1);
    QuantMatrix qm;
    qm.rows = K;
    qm.cols = N;
    qm.q.assign(static_cast<std::size_t>(K * N), 0);
    qm.scale.assign(static_cast<std::size_t>(N), 0.0f);

    const f32* w = w_f32.data();
    for (index_t n = 0; n < N; ++n) {
        f32 max_abs = 0.0f;
        for (index_t k = 0; k < K; ++k) {
            max_abs = std::max(max_abs, std::fabs(w[k * N + n]));
        }
        // scale = max/127 so q fits in int8; zero column stays zero.
        const f32 scale = (max_abs == 0.0f) ? 0.0f : (max_abs / kQMax);
        qm.scale[static_cast<std::size_t>(n)] = scale;
        if (scale == 0.0f) {
            continue;
        }
        const f32 inv = 1.0f / scale;
        for (index_t k = 0; k < K; ++k) {
            const f32 v = w[k * N + n] * inv;
            // Round-to-nearest, ties away from zero via std::round; clamp to [-127,127].
            f32 r = std::round(v);
            if (r > kQMax) r = kQMax;
            if (r < -kQMax) r = -kQMax;
            qm.q[static_cast<std::size_t>(k * N + n)] = static_cast<std::int8_t>(r);
        }
    }
    qm.validate();
    return qm;
}

Tensor dequantize_matrix(const QuantMatrix& qm) {
    qm.validate();
    Tensor out = Tensor::empty({qm.rows, qm.cols});
    if (qm.empty()) {
        return out;
    }
    f32* o = out.data();
    for (index_t k = 0; k < qm.rows; ++k) {
        for (index_t n = 0; n < qm.cols; ++n) {
            const auto qi = qm.q[static_cast<std::size_t>(k * qm.cols + n)];
            o[k * qm.cols + n] = static_cast<f32>(qi) * qm.scale[static_cast<std::size_t>(n)];
        }
    }
    return out;
}

f32 quant_reconstruction_error(const Tensor& w_f32, const QuantMatrix& qm) {
    require_contiguous_matrix(w_f32, "quant_reconstruction_error");
    if (w_f32.size(0) != qm.rows || w_f32.size(1) != qm.cols) {
        throw ShapeError("quant_reconstruction_error shape mismatch");
    }
    const Tensor recon = dequantize_matrix(qm);
    return max_abs_diff(w_f32, recon);
}

void matmul_f32_i8(const Tensor& a, const QuantMatrix& b, Tensor& out) {
    b.validate();
    if (a.ndim() != 2) {
        throw ShapeError("matmul_f32_i8 requires rank-2 activation matrix");
    }
    if (a.size(1) != b.rows) {
        throw ShapeError("matmul_f32_i8 inner dimension mismatch: a.cols=" +
                         std::to_string(a.size(1)) + " b.rows=" + std::to_string(b.rows));
    }
    const index_t M = a.size(0);
    const index_t K = b.rows;
    const index_t N = b.cols;
    if (out.data() == nullptr || out.shape() != Shape{M, N} || !out.is_contiguous()) {
        out = Tensor::empty({M, N});
    }
    if (M == 0 || N == 0) {
        return;
    }
    if (K == 0) {
        out.fill(0.0f);
        return;
    }

    const Tensor a_c = a.is_contiguous() ? a : a.contiguous();
    const f32* A = a_c.data();
    const std::int8_t* Q = b.q.data();
    const f32* S = b.scale.data();
    f32* O = out.data();

    // y[m,n] = scale[n] * sum_k A[m,k] * Q[k,n]
    for (index_t m = 0; m < M; ++m) {
        const f32* a_row = A + m * K;
        f32* o_row = O + m * N;
        for (index_t n = 0; n < N; ++n) {
            f32 acc = 0.0f;
            for (index_t k = 0; k < K; ++k) {
                acc += a_row[k] * static_cast<f32>(Q[k * N + n]);
            }
            o_row[n] = acc * S[n];
        }
    }
}

Tensor matmul_f32_i8(const Tensor& a, const QuantMatrix& b) {
    Tensor out;
    matmul_f32_i8(a, b, out);
    return out;
}

void linear_i8(const Tensor& x_vec, const QuantMatrix& weight, Tensor& out_vec) {
    weight.validate();
    if (out_vec.ndim() != 1 || out_vec.size(0) != weight.cols) {
        throw ShapeError("linear_i8 output must have shape [" + std::to_string(weight.cols) + "]");
    }
    if (!out_vec.is_contiguous()) {
        throw ValueError("linear_i8 output must be contiguous");
    }
    // Accept [K] or [1,K]
    Tensor x_row;
    if (x_vec.ndim() == 1) {
        if (x_vec.size(0) != weight.rows) {
            throw ShapeError("linear_i8 input dim mismatch");
        }
        x_row = (x_vec.is_contiguous() ? x_vec : x_vec.contiguous()).view({1, weight.rows});
    } else if (x_vec.ndim() == 2 && x_vec.size(0) == 1 && x_vec.size(1) == weight.rows) {
        x_row = x_vec.is_contiguous() ? x_vec : x_vec.contiguous();
    } else {
        throw ShapeError("linear_i8 expects vector [K] or [1,K]");
    }
    Tensor out_row = out_vec.view({1, weight.cols});
    matmul_f32_i8(x_row, weight, out_row);
}

}  // namespace nanollm
