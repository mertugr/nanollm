#include "nanollm/quant.hpp"

#include "nanollm/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define NANOLLM_HAS_NEON 1
#else
#define NANOLLM_HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define NANOLLM_HAS_AVX2 1
#else
#define NANOLLM_HAS_AVX2 0
#endif

namespace nanollm {
namespace {

constexpr f32 kQMax = 127.0f;
constexpr index_t kBlockN = 64;
constexpr index_t kBlockK = 64;

void require_contiguous_matrix(const Tensor& t, const char* name) {
    if (t.ndim() != 2) {
        throw ShapeError(std::string(name) + " must be rank-2");
    }
    if (!t.is_contiguous()) {
        throw ValueError(std::string(name) + " must be contiguous");
    }
}

#if NANOLLM_HAS_NEON
// Load 8 int8 → float32x4_t lo / hi
inline void load_i8x8_as_f32(const std::int8_t* p, float32x4_t& lo, float32x4_t& hi) {
    const int8x8_t v = vld1_s8(p);
    const int16x8_t v16 = vmovl_s8(v);
    lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16)));
    hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16)));
}
#endif

// Decode hot path: y[N] = scale ⊙ (x[K] @ Q[K,N]).
void gemv_f32_i8(const f32* x, const std::int8_t* q, const f32* scale, f32* y,
                 index_t K, index_t N) {
    std::memset(y, 0, static_cast<std::size_t>(N) * sizeof(f32));

    for (index_t k = 0; k < K; ++k) {
        const f32 xk = x[k];
        const std::int8_t* q_row = q + k * N;
        index_t n = 0;

#if NANOLLM_HAS_NEON
        const float32x4_t xk_v = vdupq_n_f32(xk);
        for (; n + 15 < N; n += 16) {
            float32x4_t q0, q1, q2, q3;
            load_i8x8_as_f32(q_row + n, q0, q1);
            load_i8x8_as_f32(q_row + n + 8, q2, q3);
            float32x4_t y0 = vld1q_f32(y + n);
            float32x4_t y1 = vld1q_f32(y + n + 4);
            float32x4_t y2 = vld1q_f32(y + n + 8);
            float32x4_t y3 = vld1q_f32(y + n + 12);
            y0 = vmlaq_f32(y0, xk_v, q0);
            y1 = vmlaq_f32(y1, xk_v, q1);
            y2 = vmlaq_f32(y2, xk_v, q2);
            y3 = vmlaq_f32(y3, xk_v, q3);
            vst1q_f32(y + n, y0);
            vst1q_f32(y + n + 4, y1);
            vst1q_f32(y + n + 8, y2);
            vst1q_f32(y + n + 12, y3);
        }
#elif NANOLLM_HAS_AVX2
        const __m256 xk_v = _mm256_set1_ps(xk);
        for (; n + 15 < N; n += 16) {
            // Load 16 int8, sign-extend to 32-bit ints, convert to float.
            __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_row + n));
            __m256i q32_lo = _mm256_cvtepi8_epi32(q8);
            __m256i q32_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8));
            __m256 y_lo = _mm256_loadu_ps(y + n);
            __m256 y_hi = _mm256_loadu_ps(y + n + 8);
            y_lo = _mm256_fmadd_ps(xk_v, _mm256_cvtepi32_ps(q32_lo), y_lo);
            y_hi = _mm256_fmadd_ps(xk_v, _mm256_cvtepi32_ps(q32_hi), y_hi);
            _mm256_storeu_ps(y + n, y_lo);
            _mm256_storeu_ps(y + n + 8, y_hi);
        }
#endif
        for (; n + 7 < N; n += 8) {
            y[n] += xk * static_cast<f32>(q_row[n]);
            y[n + 1] += xk * static_cast<f32>(q_row[n + 1]);
            y[n + 2] += xk * static_cast<f32>(q_row[n + 2]);
            y[n + 3] += xk * static_cast<f32>(q_row[n + 3]);
            y[n + 4] += xk * static_cast<f32>(q_row[n + 4]);
            y[n + 5] += xk * static_cast<f32>(q_row[n + 5]);
            y[n + 6] += xk * static_cast<f32>(q_row[n + 6]);
            y[n + 7] += xk * static_cast<f32>(q_row[n + 7]);
        }
        for (; n < N; ++n) {
            y[n] += xk * static_cast<f32>(q_row[n]);
        }
    }

    // Apply scales.
    index_t n = 0;
#if NANOLLM_HAS_NEON
    for (; n + 15 < N; n += 16) {
        float32x4_t y0 = vld1q_f32(y + n);
        float32x4_t y1 = vld1q_f32(y + n + 4);
        float32x4_t y2 = vld1q_f32(y + n + 8);
        float32x4_t y3 = vld1q_f32(y + n + 12);
        y0 = vmulq_f32(y0, vld1q_f32(scale + n));
        y1 = vmulq_f32(y1, vld1q_f32(scale + n + 4));
        y2 = vmulq_f32(y2, vld1q_f32(scale + n + 8));
        y3 = vmulq_f32(y3, vld1q_f32(scale + n + 12));
        vst1q_f32(y + n, y0);
        vst1q_f32(y + n + 4, y1);
        vst1q_f32(y + n + 8, y2);
        vst1q_f32(y + n + 12, y3);
    }
#elif NANOLLM_HAS_AVX2
    for (; n + 15 < N; n += 16) {
        __m256 y_lo = _mm256_loadu_ps(y + n);
        __m256 y_hi = _mm256_loadu_ps(y + n + 8);
        y_lo = _mm256_mul_ps(y_lo, _mm256_loadu_ps(scale + n));
        y_hi = _mm256_mul_ps(y_hi, _mm256_loadu_ps(scale + n + 8));
        _mm256_storeu_ps(y + n, y_lo);
        _mm256_storeu_ps(y + n + 8, y_hi);
    }
#endif
    for (; n + 7 < N; n += 8) {
        y[n] *= scale[n];
        y[n + 1] *= scale[n + 1];
        y[n + 2] *= scale[n + 2];
        y[n + 3] *= scale[n + 3];
        y[n + 4] *= scale[n + 4];
        y[n + 5] *= scale[n + 5];
        y[n + 6] *= scale[n + 6];
        y[n + 7] *= scale[n + 7];
    }
    for (; n < N; ++n) {
        y[n] *= scale[n];
    }
}

void gemm_f32_i8_blocked(const f32* a, const std::int8_t* q, const f32* scale, f32* c,
                         index_t M, index_t N, index_t K) {
    // Row-wise gemv reuses the optimized path (M is small outside rare batch use).
    for (index_t m = 0; m < M; ++m) {
        gemv_f32_i8(a + m * K, q, scale, c + m * N, K, N);
    }
    (void)kBlockN;
    (void)kBlockK;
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
        const f32 scale = (max_abs == 0.0f) ? 0.0f : (max_abs / kQMax);
        qm.scale[static_cast<std::size_t>(n)] = scale;
        if (scale == 0.0f) {
            continue;
        }
        const f32 inv = 1.0f / scale;
        for (index_t k = 0; k < K; ++k) {
            const f32 v = w[k * N + n] * inv;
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

    if (M == 1) {
        gemv_f32_i8(A, Q, S, O, K, N);
        return;
    }
    gemm_f32_i8_blocked(A, Q, S, O, M, N, K);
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

// ---------------- int4 group-wise ----------------

namespace {

// q ∈ [-8, 7] (16 codes). Scale must be max_abs/7 so that ±max_abs map to ±7
// without clamping. Using /8 maps +max_abs → q=8 which was clamped to 7, a
// systematic 12.5% under-estimate of every group peak (hurts FFN/SwiGLU badly).
constexpr f32 kI4AbsMax = 7.0f;

void gemv_f32_i4(const f32* x, const QuantMatrix4& b, f32* y) {
    const index_t K = b.rows;
    const index_t N = b.cols;
    const index_t gs = b.group_size;
    const index_t row_bytes = b.packed_row_bytes();
    const std::uint8_t* packed = b.packed.data();
    const f32* scale = b.scale.data();

    std::memset(y, 0, static_cast<std::size_t>(N) * sizeof(f32));

    // Two-pass friendly structure: accumulate unscaled int4*x into y, then
    // for each group apply scales. For correctness with per-(g,n) scales we
    // must scale inside the k-loop (scale changes every group).
    for (index_t k = 0; k < K; ++k) {
        const f32 xk = x[k];
        const index_t g = k / gs;
        const f32* scale_row = scale + g * N;
        const std::uint8_t* prow = packed + k * row_bytes;
        index_t n = 0;
#if NANOLLM_HAS_NEON
        const float32x4_t xk_v = vdupq_n_f32(xk);
        for (; n + 7 < N; n += 8) {
            // 4 packed bytes → 8 nibbles
            const std::uint8_t b0 = prow[n / 2];
            const std::uint8_t b1 = prow[n / 2 + 1];
            const std::uint8_t b2 = prow[n / 2 + 2];
            const std::uint8_t b3 = prow[n / 2 + 3];
            alignas(16) f32 qf[8] = {
                static_cast<f32>(i4_from_nibble(b0)),
                static_cast<f32>(i4_from_nibble(b0 >> 4)),
                static_cast<f32>(i4_from_nibble(b1)),
                static_cast<f32>(i4_from_nibble(b1 >> 4)),
                static_cast<f32>(i4_from_nibble(b2)),
                static_cast<f32>(i4_from_nibble(b2 >> 4)),
                static_cast<f32>(i4_from_nibble(b3)),
                static_cast<f32>(i4_from_nibble(b3 >> 4)),
            };
            float32x4_t q0 = vld1q_f32(qf);
            float32x4_t q1 = vld1q_f32(qf + 4);
            float32x4_t s0 = vld1q_f32(scale_row + n);
            float32x4_t s1 = vld1q_f32(scale_row + n + 4);
            float32x4_t y0 = vld1q_f32(y + n);
            float32x4_t y1 = vld1q_f32(y + n + 4);
            // y += (scale * q) * xk
            y0 = vmlaq_f32(y0, xk_v, vmulq_f32(s0, q0));
            y1 = vmlaq_f32(y1, xk_v, vmulq_f32(s1, q1));
            vst1q_f32(y + n, y0);
            vst1q_f32(y + n + 4, y1);
        }
#endif
        for (; n + 1 < N; n += 2) {
            const std::uint8_t byte = prow[n / 2];
            const std::int8_t q0 = i4_from_nibble(byte);
            const std::int8_t q1 = i4_from_nibble(byte >> 4);
            y[n] += scale_row[n] * xk * static_cast<f32>(q0);
            y[n + 1] += scale_row[n + 1] * xk * static_cast<f32>(q1);
        }
        if (n < N) {
            const std::uint8_t byte = prow[n / 2];
            const std::int8_t q0 = i4_from_nibble(byte);
            y[n] += scale_row[n] * xk * static_cast<f32>(q0);
        }
    }
}

}  // namespace

void QuantMatrix4::validate() const {
    if (rows < 0 || cols < 0) {
        throw ValueError("QuantMatrix4 dimensions must be non-negative");
    }
    if (group_size <= 0) {
        throw ValueError("QuantMatrix4 group_size must be positive");
    }
    if (empty()) {
        if (!packed.empty() || !scale.empty()) {
            throw ValueError("empty QuantMatrix4 must not carry payload");
        }
        return;
    }
    const index_t expect_packed = rows * packed_row_bytes();
    if (static_cast<index_t>(packed.size()) != expect_packed) {
        throw ShapeError("QuantMatrix4 packed size mismatch");
    }
    if (static_cast<index_t>(scale.size()) != num_groups() * cols) {
        throw ShapeError("QuantMatrix4 scale size mismatch");
    }
    for (f32 s : scale) {
        if (!(s >= 0.0f) || !std::isfinite(s)) {
            throw ValueError("QuantMatrix4 scales must be finite and non-negative");
        }
    }
}

QuantMatrix4 quantize_matrix_int4(const Tensor& w_f32, index_t group_size) {
    require_contiguous_matrix(w_f32, "quantize_matrix_int4 input");
    if (group_size <= 0) {
        throw ValueError("int4 group_size must be positive");
    }
    const index_t K = w_f32.size(0);
    const index_t N = w_f32.size(1);
    QuantMatrix4 qm;
    qm.rows = K;
    qm.cols = N;
    qm.group_size = group_size;
    const index_t G = qm.num_groups();
    const index_t row_bytes = qm.packed_row_bytes();
    qm.packed.assign(static_cast<std::size_t>(K * row_bytes), 0);
    qm.scale.assign(static_cast<std::size_t>(G * N), 0.0f);

    const f32* w = w_f32.data();
    // Temporary full q buffer for one column group path — fill scales first, then pack.
    std::vector<std::int8_t> qfull(static_cast<std::size_t>(K * N), 0);

    for (index_t n = 0; n < N; ++n) {
        for (index_t g = 0; g < G; ++g) {
            const index_t k0 = g * group_size;
            const index_t k1 = std::min(k0 + group_size, K);
            f32 max_abs = 0.0f;
            for (index_t k = k0; k < k1; ++k) {
                max_abs = std::max(max_abs, std::fabs(w[k * N + n]));
            }
            const f32 scale = (max_abs == 0.0f) ? 0.0f : (max_abs / kI4AbsMax);
            qm.scale[static_cast<std::size_t>(g * N + n)] = scale;
            if (scale == 0.0f) {
                continue;
            }
            const f32 inv = 1.0f / scale;
            for (index_t k = k0; k < k1; ++k) {
                f32 r = std::round(w[k * N + n] * inv);
                if (r > 7.0f) r = 7.0f;
                if (r < -8.0f) r = -8.0f;
                qfull[static_cast<std::size_t>(k * N + n)] = static_cast<std::int8_t>(r);
            }
        }
    }

    for (index_t k = 0; k < K; ++k) {
        std::uint8_t* prow = qm.packed.data() + k * row_bytes;
        for (index_t n = 0; n < N; n += 2) {
            const std::int8_t q0 = qfull[static_cast<std::size_t>(k * N + n)];
            const std::int8_t q1 =
                (n + 1 < N) ? qfull[static_cast<std::size_t>(k * N + n + 1)] : static_cast<std::int8_t>(0);
            prow[n / 2] = static_cast<std::uint8_t>(i4_to_nibble(q0) | (i4_to_nibble(q1) << 4));
        }
    }
    qm.validate();
    return qm;
}

Tensor dequantize_matrix4(const QuantMatrix4& qm) {
    qm.validate();
    Tensor out = Tensor::empty({qm.rows, qm.cols});
    if (qm.empty()) {
        return out;
    }
    f32* o = out.data();
    const index_t K = qm.rows;
    const index_t N = qm.cols;
    const index_t gs = qm.group_size;
    const index_t row_bytes = qm.packed_row_bytes();
    for (index_t k = 0; k < K; ++k) {
        const index_t g = k / gs;
        const f32* scale_row = qm.scale.data() + g * N;
        const std::uint8_t* prow = qm.packed.data() + k * row_bytes;
        for (index_t n = 0; n < N; n += 2) {
            const std::uint8_t byte = prow[n / 2];
            o[k * N + n] = static_cast<f32>(i4_from_nibble(byte)) * scale_row[n];
            if (n + 1 < N) {
                o[k * N + n + 1] = static_cast<f32>(i4_from_nibble(byte >> 4)) * scale_row[n + 1];
            }
        }
    }
    return out;
}

f32 quant4_reconstruction_error(const Tensor& w_f32, const QuantMatrix4& qm) {
    require_contiguous_matrix(w_f32, "quant4_reconstruction_error");
    if (w_f32.size(0) != qm.rows || w_f32.size(1) != qm.cols) {
        throw ShapeError("quant4_reconstruction_error shape mismatch");
    }
    return max_abs_diff(w_f32, dequantize_matrix4(qm));
}

void matmul_f32_i4(const Tensor& a, const QuantMatrix4& b, Tensor& out) {
    b.validate();
    if (a.ndim() != 2) {
        throw ShapeError("matmul_f32_i4 requires rank-2 activation matrix");
    }
    if (a.size(1) != b.rows) {
        throw ShapeError("matmul_f32_i4 inner dimension mismatch");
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
    f32* O = out.data();
    for (index_t m = 0; m < M; ++m) {
        gemv_f32_i4(A + m * K, b, O + m * N);
    }
}

Tensor matmul_f32_i4(const Tensor& a, const QuantMatrix4& b) {
    Tensor out;
    matmul_f32_i4(a, b, out);
    return out;
}

void embedding_lookup_i8(const QuantMatrix& emb, index_t token_id, Tensor& out) {
    emb.validate();
    if (token_id < 0 || token_id >= emb.rows) {
        throw IndexError("embedding token id out of range");
    }
    if (out.ndim() != 1 || out.size(0) != emb.cols || !out.is_contiguous()) {
        out = Tensor::empty({emb.cols});
    }
    const std::int8_t* row = emb.q.data() + token_id * emb.cols;
    const f32* scale = emb.scale.data();
    f32* o = out.data();
    index_t d = 0;
#if NANOLLM_HAS_NEON
    for (; d + 15 < emb.cols; d += 16) {
        float32x4_t q0, q1, q2, q3;
        load_i8x8_as_f32(row + d, q0, q1);
        load_i8x8_as_f32(row + d + 8, q2, q3);
        vst1q_f32(o + d, vmulq_f32(q0, vld1q_f32(scale + d)));
        vst1q_f32(o + d + 4, vmulq_f32(q1, vld1q_f32(scale + d + 4)));
        vst1q_f32(o + d + 8, vmulq_f32(q2, vld1q_f32(scale + d + 8)));
        vst1q_f32(o + d + 12, vmulq_f32(q3, vld1q_f32(scale + d + 12)));
    }
#endif
    for (; d < emb.cols; ++d) {
        o[d] = static_cast<f32>(row[d]) * scale[d];
    }
}

Tensor embedding_lookup_i8(const QuantMatrix& emb, index_t token_id) {
    Tensor out;
    embedding_lookup_i8(emb, token_id, out);
    return out;
}

void linear_i4(const Tensor& x_vec, const QuantMatrix4& weight, Tensor& out_vec) {
    weight.validate();
    if (out_vec.ndim() != 1 || out_vec.size(0) != weight.cols) {
        throw ShapeError("linear_i4 output must have shape [" + std::to_string(weight.cols) + "]");
    }
    if (!out_vec.is_contiguous()) {
        throw ValueError("linear_i4 output must be contiguous");
    }
    Tensor x_row;
    if (x_vec.ndim() == 1) {
        if (x_vec.size(0) != weight.rows) {
            throw ShapeError("linear_i4 input dim mismatch");
        }
        x_row = (x_vec.is_contiguous() ? x_vec : x_vec.contiguous()).view({1, weight.rows});
    } else if (x_vec.ndim() == 2 && x_vec.size(0) == 1 && x_vec.size(1) == weight.rows) {
        x_row = x_vec.is_contiguous() ? x_vec : x_vec.contiguous();
    } else {
        throw ShapeError("linear_i4 expects vector [K] or [1,K]");
    }
    Tensor out_row = out_vec.view({1, weight.cols});
    matmul_f32_i4(x_row, weight, out_row);
}

}  // namespace nanollm

