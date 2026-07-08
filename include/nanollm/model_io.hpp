#pragma once

#include "nanollm/types.hpp"
#include "nanollm/weights.hpp"

#include <cstdint>
#include <string>

namespace nanollm {

inline constexpr char kModelMagic[4] = {'N', 'L', 'L', 'M'};
// v2: rope_layout
// v3: weight_format after rope_layout (0=f32, 1=int8 per-column, 2=int4 grouped)
// v4: has_qkv_bias after weight_format; optional bq/bk/bv per layer after wv
// v5: rope_scaling block after has_qkv_bias
// v6: longrope factor vectors + int8 emb quant flag
// v7: Gemma2 (post-norms, GeGLU, softcap, sliding) + Mixtral MoE
inline constexpr std::uint32_t kModelFormatVersion = 7;

enum class WeightFormat : std::uint8_t {
    F32 = 0,
    Int8PerColumn = 1,
    Int4Grouped = 2,
};

struct ModelFile {
    ModelConfig config;
    WeightFormat weight_format = WeightFormat::F32;
    ModelWeights weights;
    QuantModelWeights qweights;
    Quant4ModelWeights q4weights;
    std::uint32_t format_version = kModelFormatVersion;
};

void save_model(const std::string& path, const ModelConfig& config, const ModelWeights& weights);
void save_model_int8(const std::string& path, const ModelConfig& config, const QuantModelWeights& qweights);
void save_model_int4(const std::string& path, const ModelConfig& config, const Quant4ModelWeights& q4weights);
ModelFile load_model(const std::string& path);

}  // namespace nanollm
