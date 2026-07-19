#include "nanollm/ops.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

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

constexpr index_t kBlockM = 64;
constexpr index_t kBlockN = 64;
constexpr index_t kBlockK = 64;

#if NANOLLM_HAS_NEON
inline f32 neon_hsum_f32(float32x4_t v) {
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    s = vpadd_f32(s, s);
    return vget_lane_f32(s, 0);
}
inline f32 neon_hmax_f32(float32x4_t v) {
    float32x2_t s = vmax_f32(vget_low_f32(v), vget_high_f32(v));
    s = vpmax_f32(s, s);
    return vget_lane_f32(s, 0);
}
#endif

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

// Panel over columns [j0, j_max); tiles j by kBlockN for cache locality.
// Inner product uses NEON/AVX2 FMLA when available (f32 GEMM extension of int GEMV paths).
void matmul_blocked_panel(const f32* a, const f32* b, f32* c, index_t M, index_t N, index_t K,
                          index_t j0, index_t j_max) {
    for (index_t jb = j0; jb < j_max; jb += kBlockN) {
        const index_t j_end = std::min(jb + kBlockN, j_max);
        for (index_t i0 = 0; i0 < M; i0 += kBlockM) {
            const index_t i_max = std::min(i0 + kBlockM, M);
            for (index_t k0 = 0; k0 < K; k0 += kBlockK) {
                const index_t k_max = std::min(k0 + kBlockK, K);
                for (index_t i = i0; i < i_max; ++i) {
                    const f32* a_row = a + i * K;
                    f32* c_row = c + i * N;
                    for (index_t k = k0; k < k_max; ++k) {
                        const f32 aik = a_row[k];
                        const f32* b_row = b + k * N;
                        index_t j = jb;
#if NANOLLM_HAS_NEON
                        const float32x4_t aik_v = vdupq_n_f32(aik);
                        for (; j + 15 < j_end; j += 16) {
                            float32x4_t c0 = vld1q_f32(c_row + j);
                            float32x4_t c1 = vld1q_f32(c_row + j + 4);
                            float32x4_t c2 = vld1q_f32(c_row + j + 8);
                            float32x4_t c3 = vld1q_f32(c_row + j + 12);
                            c0 = vmlaq_f32(c0, aik_v, vld1q_f32(b_row + j));
                            c1 = vmlaq_f32(c1, aik_v, vld1q_f32(b_row + j + 4));
                            c2 = vmlaq_f32(c2, aik_v, vld1q_f32(b_row + j + 8));
                            c3 = vmlaq_f32(c3, aik_v, vld1q_f32(b_row + j + 12));
                            vst1q_f32(c_row + j, c0);
                            vst1q_f32(c_row + j + 4, c1);
                            vst1q_f32(c_row + j + 8, c2);
                            vst1q_f32(c_row + j + 12, c3);
                        }
                        for (; j + 3 < j_end; j += 4) {
                            float32x4_t c0 = vld1q_f32(c_row + j);
                            c0 = vmlaq_f32(c0, aik_v, vld1q_f32(b_row + j));
                            vst1q_f32(c_row + j, c0);
                        }
#elif NANOLLM_HAS_AVX2
                        const __m256 aik_v = _mm256_set1_ps(aik);
                        for (; j + 15 < j_end; j += 16) {
                            __m256 c0 = _mm256_loadu_ps(c_row + j);
                            __m256 c1 = _mm256_loadu_ps(c_row + j + 8);
                            c0 = _mm256_fmadd_ps(aik_v, _mm256_loadu_ps(b_row + j), c0);
                            c1 = _mm256_fmadd_ps(aik_v, _mm256_loadu_ps(b_row + j + 8), c1);
                            _mm256_storeu_ps(c_row + j, c0);
                            _mm256_storeu_ps(c_row + j + 8, c1);
                        }
                        for (; j + 3 < j_end; j += 4) {
                            c_row[j] += aik * b_row[j];
                            c_row[j + 1] += aik * b_row[j + 1];
                            c_row[j + 2] += aik * b_row[j + 2];
                            c_row[j + 3] += aik * b_row[j + 3];
                        }
#else
                        for (; j + 3 < j_end; j += 4) {
                            c_row[j] += aik * b_row[j];
                            c_row[j + 1] += aik * b_row[j + 1];
                            c_row[j + 2] += aik * b_row[j + 2];
                            c_row[j + 3] += aik * b_row[j + 3];
                        }
#endif
                        for (; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

// Nesting depth: when > 0 on this thread, matmul stays single-threaded.
thread_local int g_matmul_serial_depth = 0;

unsigned env_compute_threads() {
    // NANOLLM_NUM_THREADS=1 disables parallelism; default = hardware concurrency (capped).
    // Re-read env each call so tests/users can change it without process restart.
    const char* env = std::getenv("NANOLLM_NUM_THREADS");
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    if (env == nullptr || env[0] == '\0') {
        return std::min(hw, 8u);
    }
    const int v = std::atoi(env);
    if (v <= 1) return 1;
    return static_cast<unsigned>(std::min<int>(v, static_cast<int>(hw)));
}

unsigned matmul_thread_count() {
    if (g_matmul_serial_depth > 0) {
        return 1;
    }
    return env_compute_threads();
}

// Process-wide job-queue pool: avoids spawn/join on every large matmul.
class MatmulThreadPool {
public:
    static MatmulThreadPool& instance() {
        static MatmulThreadPool pool;
        return pool;
    }

    void parallel(unsigned ntasks, const std::function<void(unsigned)>& fn) {
        if (ntasks <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            pending_ = static_cast<int>(ntasks);
            for (unsigned i = 0; i < ntasks; ++i) {
                jobs_.push([&, i]() { fn(i); });
            }
        }
        cv_job_.notify_all();
        std::unique_lock<std::mutex> lock(mu_);
        cv_idle_.wait(lock, [&]() { return pending_ == 0; });
    }

    ~MatmulThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_job_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

private:
    MatmulThreadPool() {
        unsigned n = std::thread::hardware_concurrency();
        if (n == 0) n = 4;
        n = std::min(n, 8u);
        workers_.reserve(n);
        for (unsigned i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    void worker_loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_job_.wait(lock, [&]() { return stop_ || !jobs_.empty(); });
                if (stop_ && jobs_.empty()) return;
                if (jobs_.empty()) continue;
                job = std::move(jobs_.front());
                jobs_.pop();
            }
            job();
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (--pending_ == 0) {
                    cv_idle_.notify_all();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_job_;
    std::condition_variable cv_idle_;
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> jobs_;
    int pending_ = 0;
    bool stop_ = false;
};

}  // namespace

unsigned num_compute_threads() {
    return env_compute_threads();
}

MatmulSerialScope::MatmulSerialScope() {
    ++g_matmul_serial_depth;
}

MatmulSerialScope::~MatmulSerialScope() {
    --g_matmul_serial_depth;
}

namespace {

void matmul_blocked_contiguous(const f32* a, const f32* b, f32* c, index_t M, index_t N, index_t K) {
    std::memset(c, 0, static_cast<std::size_t>(M * N) * sizeof(f32));
    const unsigned nthreads = matmul_thread_count();
    // Parallelize over output columns when the panel is large enough.
    const bool parallel = nthreads > 1 && N >= 256 && (M * N * K) >= (1 << 18);
    if (!parallel) {
        matmul_blocked_panel(a, b, c, M, N, K, 0, N);
        return;
    }
    const index_t chunk =
        (N + static_cast<index_t>(nthreads) - 1) / static_cast<index_t>(nthreads);
    MatmulThreadPool::instance().parallel(nthreads, [&](unsigned t) {
        const index_t j0 = static_cast<index_t>(t) * chunk;
        if (j0 >= N) return;
        const index_t j_max = std::min(j0 + chunk, N);
        matmul_blocked_panel(a, b, c, M, N, K, j0, j_max);
    });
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


f32 yarn_get_mscale(f32 scale, f32 mscale) {
    if (scale <= 1.0f) return 1.0f;
    return 0.1f * mscale * std::log(scale) + 1.0f;
}

f32 yarn_find_correction_dim(f32 num_rotations, index_t dim, f32 base, index_t max_pos) {
    constexpr f32 kPi = 3.14159265358979323846f;
    return (static_cast<f32>(dim) *
            std::log(static_cast<f32>(max_pos) / (num_rotations * 2.0f * kPi))) /
           (2.0f * std::log(base));
}

void yarn_find_correction_range(f32 low_rot, f32 high_rot, index_t dim, f32 base, index_t max_pos,
                                bool truncate, f32& low_out, f32& high_out) {
    f32 low = yarn_find_correction_dim(low_rot, dim, base, max_pos);
    f32 high = yarn_find_correction_dim(high_rot, dim, base, max_pos);
    if (truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    low_out = std::max(low, 0.0f);
    high_out = std::min(high, static_cast<f32>(dim - 1));
}

f32 yarn_linear_ramp(f32 min_v, f32 max_v, index_t i) {
    if (min_v == max_v) max_v += 0.001f;
    const f32 t = (static_cast<f32>(i) - min_v) / (max_v - min_v);
    if (t < 0.0f) return 0.0f;
    if (t > 1.0f) return 1.0f;
    return t;
}

constexpr index_t kRopeMaxHeadDim = 512;

void apply_rope_interleaved_freqs(f32* x, index_t head_dim, index_t pos, const f32* inv_freq,
                                  f32 attention_factor) {
    const index_t half_pairs = head_dim / 2;
    index_t j = 0;
#if NANOLLM_HAS_NEON
    // Process 2 pairs (4 floats) at a time: layout [x0,x1,x2,x3] with pairs (0,1),(2,3).
    for (; j + 1 < half_pairs; j += 2) {
        const f32 a0 = static_cast<f32>(pos) * inv_freq[j];
        const f32 a1 = static_cast<f32>(pos) * inv_freq[j + 1];
        const f32 c0 = std::cos(a0) * attention_factor;
        const f32 s0 = std::sin(a0) * attention_factor;
        const f32 c1 = std::cos(a1) * attention_factor;
        const f32 s1 = std::sin(a1) * attention_factor;
        const index_t i = 2 * j;
        float32x4_t xv = vld1q_f32(x + i);
        // [x0,x1,x2,x3] → out0=x0*c0-x1*s0, out1=x0*s0+x1*c0, out2=x2*c1-x3*s1, out3=x2*s1+x3*c1
        const f32 x0 = vgetq_lane_f32(xv, 0);
        const f32 x1 = vgetq_lane_f32(xv, 1);
        const f32 x2 = vgetq_lane_f32(xv, 2);
        const f32 x3 = vgetq_lane_f32(xv, 3);
        alignas(16) f32 out_buf[4] = {
            x0 * c0 - x1 * s0,
            x0 * s0 + x1 * c0,
            x2 * c1 - x3 * s1,
            x2 * s1 + x3 * c1,
        };
        vst1q_f32(x + i, vld1q_f32(out_buf));
    }
#endif
    for (; j < half_pairs; ++j) {
        const index_t i = 2 * j;
        const f32 angle = static_cast<f32>(pos) * inv_freq[j];
        const f32 c = std::cos(angle) * attention_factor;
        const f32 s = std::sin(angle) * attention_factor;
        const f32 x0 = x[i];
        const f32 x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

void apply_rope_half_freqs(f32* x, index_t head_dim, index_t pos, const f32* inv_freq,
                           f32 attention_factor) {
    if (head_dim > kRopeMaxHeadDim) {
        throw ValueError("apply_rope_half head_dim exceeds stack buffer (512)");
    }
    const index_t half = head_dim / 2;
    f32 orig[kRopeMaxHeadDim];
    std::memcpy(orig, x, static_cast<std::size_t>(head_dim) * sizeof(f32));
    index_t i = 0;
#if NANOLLM_HAS_NEON
    for (; i + 3 < half; i += 4) {
        float32x4_t x1 = vld1q_f32(orig + i);
        float32x4_t x2 = vld1q_f32(orig + i + half);
        alignas(16) f32 cbuf[4], sbuf[4];
        for (index_t t = 0; t < 4; ++t) {
            const f32 angle = static_cast<f32>(pos) * inv_freq[i + t];
            cbuf[t] = std::cos(angle) * attention_factor;
            sbuf[t] = std::sin(angle) * attention_factor;
        }
        float32x4_t c = vld1q_f32(cbuf);
        float32x4_t s = vld1q_f32(sbuf);
        // out_lo = x1 * c - x2 * s; out_hi = x2 * c + x1 * s
        float32x4_t lo = vmlsq_f32(vmulq_f32(x1, c), x2, s);
        float32x4_t hi = vmlaq_f32(vmulq_f32(x2, c), x1, s);
        vst1q_f32(x + i, lo);
        vst1q_f32(x + i + half, hi);
    }
#endif
    for (; i < half; ++i) {
        const f32 angle = static_cast<f32>(pos) * inv_freq[i];
        const f32 c = std::cos(angle) * attention_factor;
        const f32 s = std::sin(angle) * attention_factor;
        const f32 x1 = orig[static_cast<std::size_t>(i)];
        const f32 x2 = orig[static_cast<std::size_t>(i + half)];
        x[i] = x1 * c + (-x2) * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

void apply_rope_vector(f32* x, index_t head_dim, index_t pos, const f32* inv_freq, f32 attention_factor,
                       RopeLayout layout) {
    if (head_dim % 2 != 0) {
        throw ValueError("RoPE head_dim must be even");
    }
    if (layout == RopeLayout::Half) {
        apply_rope_half_freqs(x, head_dim, pos, inv_freq, attention_factor);
    } else {
        apply_rope_interleaved_freqs(x, head_dim, pos, inv_freq, attention_factor);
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

f32 hsum_sq(const f32* x, index_t n) {
    f32 sum = 0.0f;
    index_t i = 0;
#if NANOLLM_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 7 < n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        acc0 = vmlaq_f32(acc0, v0, v0);
        acc1 = vmlaq_f32(acc1, v1, v1);
    }
    sum = neon_hsum_f32(vaddq_f32(acc0, acc1));
#elif NANOLLM_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    sum = _mm_cvtss_f32(lo);
#endif
    for (; i < n; ++i) {
        sum += x[i] * x[i];
    }
    return sum;
}

f32 hmax(const f32* x, index_t n) {
    if (n <= 0) return 0.0f;
    f32 m = x[0];
    index_t i = 1;
#if NANOLLM_HAS_NEON
    if (n >= 4) {
        float32x4_t acc = vld1q_f32(x);
        i = 4;
        for (; i + 3 < n; i += 4) {
            acc = vmaxq_f32(acc, vld1q_f32(x + i));
        }
        m = neon_hmax_f32(acc);
    }
#endif
    for (; i < n; ++i) {
        m = std::max(m, x[i]);
    }
    return m;
}

f32 hsum(const f32* x, index_t n) {
    f32 sum = 0.0f;
    index_t i = 0;
#if NANOLLM_HAS_NEON
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 3 < n; i += 4) {
        acc = vaddq_f32(acc, vld1q_f32(x + i));
    }
    sum = neon_hsum_f32(acc);
#endif
    for (; i < n; ++i) {
        sum += x[i];
    }
    return sum;
}

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, f32 eps, RmsNormStyle style) {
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
    const bool gemma = style == RmsNormStyle::Gemma;

    for (index_t r = 0; r < rows; ++r) {
        const f32* row = in + r * cols;
        f32* out_row = o + r * cols;
        const f32 sum_sq = hsum_sq(row, cols);
        const f32 scale = 1.0f / std::sqrt(sum_sq / static_cast<f32>(cols) + eps);
        index_t c = 0;
#if NANOLLM_HAS_NEON
        const float32x4_t scale_v = vdupq_n_f32(scale);
        if (gemma) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            for (; c + 3 < cols; c += 4) {
                float32x4_t xv = vld1q_f32(row + c);
                float32x4_t wv = vaddq_f32(one, vld1q_f32(w + c));
                vst1q_f32(out_row + c, vmulq_f32(vmulq_f32(xv, scale_v), wv));
            }
        } else {
            for (; c + 3 < cols; c += 4) {
                float32x4_t xv = vld1q_f32(row + c);
                float32x4_t wv = vld1q_f32(w + c);
                vst1q_f32(out_row + c, vmulq_f32(vmulq_f32(xv, scale_v), wv));
            }
        }
#endif
        for (; c < cols; ++c) {
            const f32 ww = gemma ? (1.0f + w[c]) : w[c];
            out_row[c] = row[c] * scale * ww;
        }
    }
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, f32 eps, RmsNormStyle style) {
    Tensor out;
    rmsnorm(x, weight, out, eps, style);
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
        const f32 max_v = hmax(row, cols);
        // exp is scalar (no portable NEON exp); vectorize the normalize pass.
        f32 sum = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            row[c] = std::exp(row[c] - max_v);
            sum += row[c];
        }
        const f32 inv = (sum == 0.0f) ? 0.0f : 1.0f / sum;
        index_t c = 0;
#if NANOLLM_HAS_NEON
        const float32x4_t inv_v = vdupq_n_f32(inv);
        for (; c + 3 < cols; c += 4) {
            vst1q_f32(row + c, vmulq_f32(vld1q_f32(row + c), inv_v));
        }
#endif
        for (; c < cols; ++c) {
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

namespace {
inline f32 gelu_tanh_scalar(f32 x) {
    // HF gelu_pytorch_tanh / GELUTanh
    constexpr f32 k0 = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr f32 k1 = 0.044715f;
    const f32 x3 = x * x * x;
    return 0.5f * x * (1.0f + std::tanh(k0 * (x + k1 * x3)));
}
}  // namespace

void gelu_tanh(const Tensor& x, Tensor& out) {
    ensure_out_shape(out, x.shape());
    if (x.is_contiguous() && out.is_contiguous()) {
        apply_unary_contiguous(x, out, gelu_tanh_scalar);
        return;
    }
    const auto values = x.to_vector();
    Tensor tmp = Tensor::from_vector(x.shape(), values);
    apply_unary_contiguous(tmp, tmp, gelu_tanh_scalar);
    out.copy_from(tmp);
}

Tensor gelu_tanh(const Tensor& x) {
    Tensor out;
    gelu_tanh(x, out);
    return out;
}

void softcap_inplace(Tensor& x, f32 cap) {
    if (!(cap > 0.0f) || x.empty()) {
        return;
    }
    Tensor cont = x.is_contiguous() ? x : x.contiguous();
    f32* d = cont.data();
    const index_t n = cont.numel();
    const f32 inv = 1.0f / cap;
    for (index_t i = 0; i < n; ++i) {
        d[i] = cap * std::tanh(d[i] * inv);
    }
    if (!x.is_contiguous()) {
        x.copy_from(cont);
    }
}

void compute_rope_inv_freq(f32* inv_freq,
                           index_t head_dim,
                           f32 rope_theta,
                           const RopeScaling& scaling,
                           index_t max_position_embeddings,
                           index_t seq_len,
                           f32* attention_factor_out) {
    if (head_dim < 2 || head_dim % 2 != 0) {
        throw ValueError("head_dim must be even and >= 2 for RoPE");
    }
    if (!(rope_theta > 0.0f)) {
        throw ValueError("rope_theta must be positive");
    }
    const index_t dim = head_dim;
    const index_t n_freq = dim / 2;
    f32 attention_factor = 1.0f;

    auto fill_default = [&](f32 base) {
        for (index_t j = 0; j < n_freq; ++j) {
            inv_freq[j] = 1.0f / std::pow(base, static_cast<f32>(2 * j) / static_cast<f32>(dim));
        }
    };

    if (scaling.type == RopeScalingType::Default) {
        fill_default(rope_theta);
        if (attention_factor_out) *attention_factor_out = 1.0f;
        return;
    }

    if (scaling.type == RopeScalingType::Linear) {
        const f32 factor = scaling.factor > 0.0f ? scaling.factor : 1.0f;
        fill_default(rope_theta);
        for (index_t j = 0; j < n_freq; ++j) inv_freq[j] /= factor;
        if (attention_factor_out) *attention_factor_out = 1.0f;
        return;
    }

    if (scaling.type == RopeScalingType::Dynamic) {
        if (max_position_embeddings <= 0) {
            throw ValueError("dynamic RoPE requires max_position_embeddings (context_len) > 0");
        }
        const f32 factor = scaling.factor > 0.0f ? scaling.factor : 1.0f;
        index_t sl = seq_len > 0 ? seq_len : max_position_embeddings;
        if (sl < max_position_embeddings) sl = max_position_embeddings;
        const f32 dim_f = static_cast<f32>(dim);
        const f32 scale =
            (factor * static_cast<f32>(sl) / static_cast<f32>(max_position_embeddings)) - (factor - 1.0f);
        const f32 base = rope_theta * std::pow(std::max(scale, 1e-12f), dim_f / (dim_f - 2.0f));
        fill_default(base);
        if (attention_factor_out) *attention_factor_out = 1.0f;
        return;
    }

    if (scaling.type == RopeScalingType::Yarn) {
        const index_t orig_max = scaling.original_max_position_embeddings > 0
                                     ? scaling.original_max_position_embeddings
                                     : max_position_embeddings;
        if (orig_max <= 0) {
            throw ValueError("YaRN requires original_max_position_embeddings or context_len");
        }
        f32 factor = scaling.factor;
        if (!(factor > 0.0f) && max_position_embeddings > 0) {
            factor = static_cast<f32>(max_position_embeddings) / static_cast<f32>(orig_max);
        }
        if (!(factor > 0.0f)) factor = 1.0f;

        if (scaling.attention_factor > 0.0f) {
            attention_factor = scaling.attention_factor;
        } else if (scaling.mscale > 0.0f && scaling.mscale_all_dim > 0.0f) {
            attention_factor = yarn_get_mscale(factor, scaling.mscale) /
                               yarn_get_mscale(factor, scaling.mscale_all_dim);
        } else {
            attention_factor = yarn_get_mscale(factor, 1.0f);
        }

        const f32 beta_fast = scaling.beta_fast > 0.0f ? scaling.beta_fast : 32.0f;
        const f32 beta_slow = scaling.beta_slow > 0.0f ? scaling.beta_slow : 1.0f;
        f32 low = 0.0f, high = 0.0f;
        yarn_find_correction_range(beta_fast, beta_slow, dim, rope_theta, orig_max, scaling.yarn_truncate,
                                   low, high);

        for (index_t j = 0; j < n_freq; ++j) {
            const f32 pos_freq =
                std::pow(rope_theta, static_cast<f32>(2 * j) / static_cast<f32>(dim));
            const f32 inv_ext = 1.0f / pos_freq;
            const f32 inv_int = 1.0f / (factor * pos_freq);
            const f32 ramp = yarn_linear_ramp(low, high, j);
            const f32 inv_ext_factor = 1.0f - ramp;
            inv_freq[j] = inv_int * (1.0f - inv_ext_factor) + inv_ext * inv_ext_factor;
        }
        if (attention_factor_out) *attention_factor_out = attention_factor;
        return;
    }

    if (scaling.type == RopeScalingType::Longrope) {
        const index_t orig_max = scaling.original_max_position_embeddings > 0
                                     ? scaling.original_max_position_embeddings
                                     : max_position_embeddings;
        if (orig_max <= 0) {
            throw ValueError("LongRoPE requires original_max_position_embeddings");
        }
        f32 factor = scaling.factor;
        if (!(factor > 0.0f) && max_position_embeddings > 0) {
            factor = static_cast<f32>(max_position_embeddings) / static_cast<f32>(orig_max);
        }
        if (!(factor > 0.0f)) factor = 1.0f;

        if (scaling.attention_factor > 0.0f) {
            attention_factor = scaling.attention_factor;
        } else if (factor <= 1.0f) {
            attention_factor = 1.0f;
        } else {
            attention_factor = std::sqrt(1.0f + std::log(factor) / std::log(static_cast<f32>(orig_max)));
        }

        const bool use_long = seq_len > 0 && seq_len > orig_max;
        const auto& factors = use_long ? scaling.long_factor : scaling.short_factor;
        if (static_cast<index_t>(factors.size()) != n_freq) {
            throw ValueError("LongRoPE long_factor/short_factor must have length head_dim/2");
        }
        for (index_t j = 0; j < n_freq; ++j) {
            const f32 ext = factors[static_cast<std::size_t>(j)];
            inv_freq[j] =
                1.0f / (ext * std::pow(rope_theta, static_cast<f32>(2 * j) / static_cast<f32>(dim)));
        }
        if (attention_factor_out) *attention_factor_out = attention_factor;
        return;
    }

    throw ValueError("unsupported RopeScalingType");
}

bool rope_inv_freq_depends_on_seq_len(const RopeScaling& scaling) {
    // Longrope switches short/long factor tables at seq_len > original_max.
    // Dynamic scales with seq_len above context_len (clamped below it, but kept
    // here so the batch path can never diverge from per-token decode).
    return scaling.type == RopeScalingType::Longrope || scaling.type == RopeScalingType::Dynamic;
}

void rope_inplace(Tensor& x, index_t pos, f32 theta, RopeLayout layout, const RopeScaling& scaling,
                  index_t max_position_embeddings, index_t seq_len) {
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
    if (head_dim / 2 > kRopeMaxHeadDim / 2) {
        throw ValueError("head_dim too large for inv_freq buffer");
    }

    f32 inv_freq[kRopeMaxHeadDim / 2];
    f32 attention_factor = 1.0f;
    compute_rope_inv_freq(inv_freq, head_dim, theta, scaling, max_position_embeddings, seq_len,
                          &attention_factor);

    if (cont.ndim() == 1) {
        apply_rope_vector(cont.data(), head_dim, pos, inv_freq, attention_factor, layout);
    } else if (cont.ndim() == 2) {
        const index_t n_heads = cont.size(0);
        for (index_t h = 0; h < n_heads; ++h) {
            apply_rope_vector(cont.data() + h * head_dim, head_dim, pos, inv_freq, attention_factor, layout);
        }
    } else {
        const index_t seq = cont.size(0);
        const index_t n_heads = cont.size(1);
        for (index_t t = 0; t < seq; ++t) {
            for (index_t h = 0; h < n_heads; ++h) {
                f32* row = cont.data() + (t * n_heads + h) * head_dim;
                apply_rope_vector(row, head_dim, pos + t, inv_freq, attention_factor, layout);
            }
        }
    }

    if (!x.is_contiguous()) {
        x.copy_from(cont);
    } else if (cont.data() != x.data()) {
        x.copy_from(cont);
    }
}

Tensor rope(const Tensor& x, index_t pos, f32 theta, RopeLayout layout, const RopeScaling& scaling,
            index_t max_position_embeddings, index_t seq_len) {
    Tensor out = x.contiguous().clone();
    rope_inplace(out, pos, theta, layout, scaling, max_position_embeddings, seq_len);
    return out;
}

void rope_inplace(Tensor& x, index_t pos, const ModelConfig& config, index_t seq_len) {
    const index_t sl = seq_len > 0 ? seq_len : (pos + 1);
    rope_inplace(x, pos, config.rope_theta, config.rope_layout, config.rope_scaling, config.context_len,
                 sl);
}

Tensor rope(const Tensor& x, index_t pos, const ModelConfig& config, index_t seq_len) {
    Tensor out = x.contiguous().clone();
    rope_inplace(out, pos, config, seq_len);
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

namespace {

// Dot product with NEON acceleration (used by fused attention).
f32 dot_f32(const f32* a, const f32* b, index_t n) {
    f32 sum = 0.0f;
    index_t i = 0;
#if NANOLLM_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 7 < n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    sum = neon_hsum_f32(vaddq_f32(acc0, acc1));
#elif NANOLLM_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    sum = _mm_cvtss_f32(lo);
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void axpy_f32(f32* y, const f32* x, f32 a, index_t n) {
    index_t i = 0;
#if NANOLLM_HAS_NEON
    const float32x4_t av = vdupq_n_f32(a);
    for (; i + 3 < n; i += 4) {
        float32x4_t yv = vld1q_f32(y + i);
        yv = vmlaq_f32(yv, av, vld1q_f32(x + i));
        vst1q_f32(y + i, yv);
    }
#endif
    for (; i < n; ++i) {
        y[i] += a * x[i];
    }
}

}  // namespace

void fused_attention_causal(const Tensor& q,
                            const Tensor& k,
                            const Tensor& v,
                            Tensor& out,
                            f32 scale,
                            index_t q_pos0,
                            index_t kv_pos0,
                            index_t sliding_window,
                            f32 softcap) {
    if (q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3) {
        throw ShapeError("fused_attention_causal expects q/k/v rank-3 [T, heads, head_dim]");
    }
    if (!q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous()) {
        throw ValueError("fused_attention_causal requires contiguous q/k/v");
    }
    const index_t Tq = q.size(0);
    const index_t n_heads = q.size(1);
    const index_t head_dim = q.size(2);
    const index_t Tk = k.size(0);
    const index_t n_kv = k.size(1);
    if (v.size(0) != Tk || v.size(1) != n_kv || v.size(2) != head_dim) {
        throw ShapeError("fused_attention_causal k/v shape mismatch");
    }
    if (n_heads <= 0 || n_kv <= 0 || head_dim <= 0) {
        throw ValueError("fused_attention_causal invalid head geometry");
    }
    if (n_heads % n_kv != 0) {
        throw ValueError("fused_attention_causal n_heads must be divisible by n_kv_heads");
    }
    if (q_pos0 < 0 || kv_pos0 < 0) {
        throw ValueError("fused_attention_causal positions must be non-negative");
    }
    ensure_out_shape(out, Shape{Tq, n_heads, head_dim});
    if (Tq == 0) {
        return;
    }

    const index_t groups = n_heads / n_kv;
    const f32* q_base = q.data();
    const f32* k_base = k.data();
    const f32* v_base = v.data();
    f32* o_base = out.data();
    const index_t q_stride = n_heads * head_dim;
    const index_t kv_stride = n_kv * head_dim;

    // Per-query score buffer (Tk floats). Reused across heads.
    std::vector<f32> scores(static_cast<std::size_t>(std::max<index_t>(Tk, 1)));

    for (index_t tq = 0; tq < Tq; ++tq) {
        const index_t abs_q = q_pos0 + tq;
        // Causal end: last key absolute pos that may be attended = abs_q.
        // Key index t maps to abs pos kv_pos0 + t.
        const index_t t_end = std::min(Tk, abs_q - kv_pos0 + 1);
        index_t t_start = 0;
        if (sliding_window > 0) {
            const index_t win_start_abs = std::max<index_t>(0, abs_q - sliding_window + 1);
            t_start = std::max<index_t>(0, win_start_abs - kv_pos0);
        }
        if (t_end <= 0) {
            // No keys in range (should not happen for valid prefill); zero heads.
            std::memset(o_base + tq * q_stride, 0, static_cast<std::size_t>(q_stride) * sizeof(f32));
            continue;
        }
        if (t_start >= t_end) {
            std::memset(o_base + tq * q_stride, 0, static_cast<std::size_t>(q_stride) * sizeof(f32));
            continue;
        }

        for (index_t h = 0; h < n_heads; ++h) {
            const index_t kv_h = h / groups;
            const f32* q_h = q_base + tq * q_stride + h * head_dim;
            f32* scores_h = scores.data();

            for (index_t t = 0; t < t_end; ++t) {
                if (t < t_start) {
                    scores_h[t] = -1e9f;
                    continue;
                }
                const f32* k_t = k_base + t * kv_stride + kv_h * head_dim;
                scores_h[t] = dot_f32(q_h, k_t, head_dim) * scale;
            }
            // Softcap on active span then re-mask.
            if (softcap > 0.0f) {
                const f32 inv_cap = 1.0f / softcap;
                for (index_t t = t_start; t < t_end; ++t) {
                    scores_h[t] = softcap * std::tanh(scores_h[t] * inv_cap);
                }
            }
            for (index_t t = 0; t < t_start; ++t) {
                scores_h[t] = -1e9f;
            }

            // Softmax over [0, t_end) (masked prefix is ~0 after exp).
            f32 max_v = scores_h[0];
            for (index_t t = 1; t < t_end; ++t) {
                max_v = std::max(max_v, scores_h[t]);
            }
            f32 sum = 0.0f;
            for (index_t t = 0; t < t_end; ++t) {
                scores_h[t] = std::exp(scores_h[t] - max_v);
                sum += scores_h[t];
            }
            const f32 inv = (sum == 0.0f) ? 0.0f : 1.0f / sum;
            for (index_t t = 0; t < t_end; ++t) {
                scores_h[t] *= inv;
            }

            f32* out_h = o_base + tq * q_stride + h * head_dim;
            std::memset(out_h, 0, static_cast<std::size_t>(head_dim) * sizeof(f32));
            for (index_t t = t_start; t < t_end; ++t) {
                const f32* v_t = v_base + t * kv_stride + kv_h * head_dim;
                axpy_f32(out_h, v_t, scores_h[t], head_dim);
            }
        }
    }
}

}  // namespace nanollm
