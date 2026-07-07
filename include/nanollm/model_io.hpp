#pragma once

#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <string>

namespace nanollm {

inline constexpr char kModelMagic[4] = {'N', 'L', 'L', 'M'};
inline constexpr std::uint32_t kModelFormatVersion = 2;

struct ModelFile {
    ModelConfig config;
    ModelWeights weights;
    std::uint32_t format_version = kModelFormatVersion;
};

void save_model(const std::string& path, const ModelConfig& config, const ModelWeights& weights);
ModelFile load_model(const std::string& path);

}  // namespace nanollm
