#include "nanollm/sampler.hpp"

#include "nanollm/ops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

namespace nanollm {

Sampler::Sampler(SamplerConfig config) : config_(config), state_(config.seed ? config.seed : 1ULL) {
    if (config_.temperature < 0.0f) {
        throw ValueError("temperature must be >= 0");
    }
    if (config_.top_k < 0) {
        throw ValueError("top_k must be >= 0");
    }
    if (!(config_.top_p > 0.0f) || config_.top_p > 1.0f) {
        throw ValueError("top_p must be in (0, 1]");
    }
}

void Sampler::set_seed(std::uint64_t seed) {
    config_.seed = seed;
    state_ = seed ? seed : 1ULL;
}

std::uint64_t Sampler::next_u64() {
    // splitmix64
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

f32 Sampler::next_f32() {
    return static_cast<f32>(next_u64() >> 40) / static_cast<f32>(1ULL << 24);
}

index_t Sampler::argmax(const Tensor& logits) {
    if (logits.ndim() != 1 || logits.numel() <= 0) {
        throw ShapeError("argmax expects non-empty rank-1 logits");
    }
    const auto values = logits.to_vector();
    index_t best = 0;
    f32 best_v = values[0];
    for (index_t i = 1; i < static_cast<index_t>(values.size()); ++i) {
        if (values[static_cast<std::size_t>(i)] > best_v) {
            best_v = values[static_cast<std::size_t>(i)];
            best = i;
        }
    }
    return best;
}

index_t Sampler::sample(const Tensor& logits) {
    if (logits.ndim() != 1 || logits.numel() <= 0) {
        throw ShapeError("sample expects non-empty rank-1 logits");
    }
    if (config_.temperature == 0.0f) {
        return argmax(logits);
    }

    auto values = logits.to_vector();
    const index_t n = static_cast<index_t>(values.size());
    const f32 inv_temp = 1.0f / config_.temperature;
    for (f32& v : values) {
        v *= inv_temp;
    }

    std::vector<index_t> indices(static_cast<std::size_t>(n));
    std::iota(indices.begin(), indices.end(), 0);

    if (config_.top_k > 0 && config_.top_k < n) {
        std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(config_.top_k),
                          indices.end(), [&](index_t a, index_t b) {
                              return values[static_cast<std::size_t>(a)] > values[static_cast<std::size_t>(b)];
                          });
        indices.resize(static_cast<std::size_t>(config_.top_k));
    } else {
        std::sort(indices.begin(), indices.end(), [&](index_t a, index_t b) {
            return values[static_cast<std::size_t>(a)] > values[static_cast<std::size_t>(b)];
        });
    }

    f32 max_v = values[static_cast<std::size_t>(indices[0])];
    std::vector<f32> probs(indices.size());
    f32 sum = 0.0f;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        probs[i] = std::exp(values[static_cast<std::size_t>(indices[i])] - max_v);
        sum += probs[i];
    }
    for (f32& p : probs) {
        p /= sum;
    }

    if (config_.top_p < 1.0f) {
        f32 cum = 0.0f;
        std::size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            cum += probs[keep];
            if (cum >= config_.top_p) {
                ++keep;
                break;
            }
        }
        keep = std::max<std::size_t>(keep, 1);
        indices.resize(keep);
        probs.resize(keep);
        sum = std::accumulate(probs.begin(), probs.end(), 0.0f);
        for (f32& p : probs) {
            p /= sum;
        }
    }

    f32 r = next_f32();
    if (r >= 1.0f) {
        r = std::nextafter(1.0f, 0.0f);
    }
    f32 cum = 0.0f;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (r < cum) {
            return indices[i];
        }
    }
    return indices.back();
}

}  // namespace nanollm
