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

// Panel over columns [j0, j_max); tiles j by kBlockN for cache locality.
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
                        for (; j + 3 < j_end; j += 4) {
                            c_row[j] += aik * b_row[j];
                            c_row[j + 1] += aik * b_row[j + 1];
                            c_row[j + 2] += aik * b_row[j + 2];
                            c_row[j + 3] += aik * b_row[j + 3];
                        }
                        for (; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

unsigned matmul_thread_count() {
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
    for (index_t j = 0; j < half_pairs; ++j) {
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
    for (index_t i = 0; i < half; ++i) {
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
        f32 sum_sq = 0.0f;
        for (index_t c = 0; c < cols; ++c) {
            sum_sq += row[c] * row[c];
        }
        const f32 scale = 1.0f / std::sqrt(sum_sq / static_cast<f32>(cols) + eps);
        for (index_t c = 0; c < cols; ++c) {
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

}  // namespace nanollm
