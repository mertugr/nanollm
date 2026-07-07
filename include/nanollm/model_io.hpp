#pragma once

#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <cstdint>
#include <string>

namespace nanollm {

inline constexpr char kModelMagic[4] = {'N', 'L', 'L', 'M'};
// v2: rope_layout
// v3: weight_format after rope_layout (0=f32, 1=int8 per-column linears)
inline constexpr std::uint32_t kModelFormatVersion = 3;

enum class WeightFormat : std::uint8_t {
    F32 = 0,
    Int8PerColumn = 1,
};

struct ModelFile {
    ModelConfig config;
    WeightFormat weight_format = WeightFormat::F32;
    ModelWeights weights;           // valid when weight_format == F32
    QuantModelWeights qweights;     // valid when weight_format == Int8PerColumn
    std::uint32_t format_version = kModelFormatVersion;
};

void save_model(const std::string& path, const ModelConfig& config, const ModelWeights& weights);
void save_model_int8(const std::string& path, const ModelConfig& config, const QuantModelWeights& qweights);
ModelFile load_model(const std::string& path);

}  // namespace nanollm
