#pragma once

#include "nanollm/tensor.hpp"
#include "nanollm/types.hpp"

#include <cstdint>
#include <vector>

namespace nanollm {

struct SamplerConfig {
    f32 temperature = 1.0f;
    index_t top_k = 0;      // 0 disables
    f32 top_p = 1.0f;       // 1.0 disables
    std::uint64_t seed = 0xDEADBEEFCAFEULL;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config = {});

    const SamplerConfig& config() const { return config_; }
    void set_seed(std::uint64_t seed);

    // logits: rank-1 [vocab]. Returns sampled token id.
    index_t sample(const Tensor& logits);

    // Greedy argmax, ties broken by lowest index.
    static index_t argmax(const Tensor& logits);

private:
    std::uint64_t next_u64();
    f32 next_f32();

    SamplerConfig config_;
    std::uint64_t state_ = 0;
};

}  // namespace nanollm
