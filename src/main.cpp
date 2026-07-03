#include "nanollm/generate.hpp"
#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/tokenizer.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " generate --model <file> --tokenizer <file> --prompt <text> [options]\n"
        << "  " << argv0 << " write-synthetic --model-out <file> --tokenizer-out <file> [options]\n"
        << "\ngenerate options:\n"
        << "  --max-tokens N       default 32\n"
        << "  --temperature F      default 0.8 (0 = greedy)\n"
        << "  --top-k N            default 0 (disabled)\n"
        << "  --top-p F            default 0.95\n"
        << "  --seed N             default 42\n"
        << "  --no-bos             do not prepend BOS\n"
        << "\nwrite-synthetic options:\n"
        << "  --seed N             default 0xC0FFEE\n"
        << "  --dim N --layers N --heads N --kv-heads N --ffn N --context N\n"
        << "\nReal small checkpoints (Phase 3):\n"
        << "  tools/fetch_tiny_model.sh models/tiny\n"
        << "  python3 tools/export_checkpoint.py --llama2c models/tiny/stories15M.bin \\\n"
        << "      --tokenizer-bin models/tiny/tokenizer.bin \\\n"
        << "      --model-out models/tiny/stories15M.nanollm \\\n"
        << "      --tokenizer-out models/tiny/stories15M.nllmtok\n";
}

bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            return true;
        }
    }
    return false;
}

std::string require_arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            return argv[i + 1];
        }
    }
    throw std::runtime_error(std::string("missing required argument ") + flag);
}

std::string get_arg(int argc, char** argv, const char* flag, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

long long get_ll(int argc, char** argv, const char* flag, long long fallback) {
    const std::string s = get_arg(argc, argv, flag, "");
    return s.empty() ? fallback : std::stoll(s);
}

float get_f(int argc, char** argv, const char* flag, float fallback) {
    const std::string s = get_arg(argc, argv, flag, "");
    return s.empty() ? fallback : std::stof(s);
}

int cmd_generate(int argc, char** argv) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const std::string tok_path = require_arg(argc, argv, "--tokenizer");
    const std::string prompt = require_arg(argc, argv, "--prompt");

    auto file = nanollm::load_model(model_path);
    nanollm::LlamaModel model(file.config, std::move(file.weights));
    nanollm::Tokenizer tokenizer = nanollm::Tokenizer::load(tok_path);
    if (tokenizer.vocab_size() != model.config().vocab_size) {
        throw std::runtime_error("tokenizer vocab_size does not match model vocab_size");
    }

    nanollm::GenerateConfig cfg;
    cfg.max_new_tokens = static_cast<nanollm::index_t>(get_ll(argc, argv, "--max-tokens", 32));
    cfg.add_bos = !has_flag(argc, argv, "--no-bos");
    cfg.sampler.temperature = get_f(argc, argv, "--temperature", 0.8f);
    cfg.sampler.top_k = static_cast<nanollm::index_t>(get_ll(argc, argv, "--top-k", 0));
    cfg.sampler.top_p = get_f(argc, argv, "--top-p", 0.95f);
    cfg.sampler.seed = static_cast<std::uint64_t>(get_ll(argc, argv, "--seed", 42));

    const auto t0 = std::chrono::steady_clock::now();
    const auto result = nanollm::generate_text(model, tokenizer, prompt, cfg,
                                               [](nanollm::index_t, const std::string& piece) {
                                                   std::cout << piece << std::flush;
                                               });
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\n";
    std::cerr << "prompt_tokens=" << result.prompt_tokens
              << " generated_tokens=" << result.generated_tokens
              << " secs=" << secs;
    if (result.generated_tokens > 0 && secs > 0.0) {
        std::cerr << " tok/s=" << (static_cast<double>(result.generated_tokens) / secs);
    }
    std::cerr << " space_marker=" << tokenizer.space_marker()
              << " score_bpe=" << (tokenizer.uses_score_bpe() ? "1" : "0") << "\n";
    return 0;
}

int cmd_write_synthetic(int argc, char** argv) {
    const std::string model_out = require_arg(argc, argv, "--model-out");
    const std::string tok_out = require_arg(argc, argv, "--tokenizer-out");

    nanollm::Tokenizer tokenizer = nanollm::make_tiny_test_tokenizer();
    nanollm::ModelConfig config;
    config.dim = get_ll(argc, argv, "--dim", 32);
    config.n_layers = get_ll(argc, argv, "--layers", 2);
    config.n_heads = get_ll(argc, argv, "--heads", 4);
    config.n_kv_heads = get_ll(argc, argv, "--kv-heads", 2);
    config.vocab_size = tokenizer.vocab_size();
    config.ffn_dim = get_ll(argc, argv, "--ffn", 64);
    config.context_len = get_ll(argc, argv, "--context", 128);
    config.bos_token_id = tokenizer.bos_id();
    config.eos_token_id = tokenizer.eos_id();
    config.unk_token_id = tokenizer.unk_id();
    const auto seed = static_cast<std::uint32_t>(get_ll(argc, argv, "--seed", 0xC0FFEE));

    auto weights = nanollm::make_synthetic_weights(config, seed);
    nanollm::save_model(model_out, config, weights);
    tokenizer.save(tok_out);
    std::cerr << "wrote " << model_out << " and " << tok_out
              << " (vocab=" << config.vocab_size << ")\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage(argv[0]);
            return 2;
        }
        const std::string cmd = argv[1];
        if (cmd == "generate") {
            return cmd_generate(argc, argv);
        }
        if (cmd == "write-synthetic") {
            return cmd_write_synthetic(argc, argv);
        }
        print_usage(argv[0]);
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
