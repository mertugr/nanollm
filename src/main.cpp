#include "nanollm/chat.hpp"
#include "nanollm/generate.hpp"
#include "nanollm/meta.hpp"
#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/tokenizer.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " generate --model <file> --tokenizer <file> (--prompt <text> | --prompt-file <path>) [options]\n"
        << "  " << argv0 << " chat --model <file> --tokenizer <file> --user <text> [options]\n"
        << "  " << argv0 << " encode --tokenizer <file> --prompt <text> [--no-bos]\n"
        << "  " << argv0 << " dump-logits --model <file> --tokenizer <file> --prompt <text> --out <file> [--no-bos]\n"
        << "  " << argv0 << " write-synthetic --model-out <file> --tokenizer-out <file> [options]\n"
        << "\nHF options:\n"
        << "  --meta <file.meta.txt>   load stop ids / add_bos / chat_family defaults\n"
        << "  --chat-family <name>     raw|llama3|tinyllama|chatml\n"
        << "  --system <text>          optional system message for chat\n"
        << "  --stop-ids 1,2,3         extra/override stop token ids\n"
        << "\nExport (Python):\n"
        << "  python3 tools/export_checkpoint.py --hf <model_id> --model-out m.nanollm --tokenizer-out t.nllmtok\n"
        << "  python3 tools/hf_parity.py --hf <model_id> --model m.nanollm --tokenizer t.nllmtok --bin ./build/nanollm\n";
}

bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return true;
    }
    return false;
}

std::string require_arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    throw std::runtime_error(std::string("missing required argument ") + flag);
}

std::string get_arg(int argc, char** argv, const char* flag, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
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

std::string read_prompt(int argc, char** argv) {
    const std::string file = get_arg(argc, argv, "--prompt-file", "");
    if (!file.empty()) {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("unable to read --prompt-file");
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }
    return require_arg(argc, argv, "--prompt");
}

nanollm::ModelMeta load_meta_optional(int argc, char** argv, const std::string& model_path) {
    const std::string explicit_meta = get_arg(argc, argv, "--meta", "");
    const std::string path = explicit_meta.empty() ? nanollm::default_meta_txt_path(model_path) : explicit_meta;
    std::ifstream in(path);
    if (!in) {
        nanollm::ModelMeta meta;
        meta.chat_family = get_arg(argc, argv, "--chat-family", "raw");
        return meta;
    }
    auto meta = nanollm::load_meta_txt(path);
    const std::string family_override = get_arg(argc, argv, "--chat-family", "");
    if (!family_override.empty()) meta.chat_family = family_override;
    return meta;
}

std::vector<nanollm::index_t> parse_stop_ids(const std::string& s) {
    std::vector<nanollm::index_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(static_cast<nanollm::index_t>(std::stoll(item)));
    }
    return out;
}

void apply_generate_options(int argc, char** argv, const nanollm::ModelMeta& meta,
                            const nanollm::Tokenizer& tokenizer, nanollm::GenerateConfig& cfg) {
    cfg.max_new_tokens = static_cast<nanollm::index_t>(get_ll(argc, argv, "--max-tokens", 32));
    if (has_flag(argc, argv, "--no-bos")) cfg.add_bos = false;
    else if (has_flag(argc, argv, "--bos")) cfg.add_bos = true;
    else cfg.add_bos = meta.add_bos;
    cfg.sampler.temperature = get_f(argc, argv, "--temperature", 0.8f);
    cfg.sampler.top_k = static_cast<nanollm::index_t>(get_ll(argc, argv, "--top-k", 0));
    cfg.sampler.top_p = get_f(argc, argv, "--top-p", 0.95f);
    cfg.sampler.seed = static_cast<std::uint64_t>(get_ll(argc, argv, "--seed", 42));
    cfg.stop_token_ids = meta.stop_token_ids;
    if (cfg.stop_token_ids.empty()) cfg.stop_token_ids.push_back(tokenizer.eos_id());
    const std::string extra = get_arg(argc, argv, "--stop-ids", "");
    if (!extra.empty()) {
        for (auto id : parse_stop_ids(extra)) cfg.stop_token_ids.push_back(id);
    }
}

void ensure_vocab(const nanollm::Tokenizer& tokenizer, const nanollm::LlamaModel& model) {
    if (tokenizer.vocab_size() != model.config().vocab_size) {
        throw std::runtime_error("tokenizer vocab_size does not match model vocab_size");
    }
}

int cmd_encode(int argc, char** argv) {
    const std::string tok_path = require_arg(argc, argv, "--tokenizer");
    const std::string prompt = require_arg(argc, argv, "--prompt");
    nanollm::Tokenizer tokenizer = nanollm::Tokenizer::load(tok_path);
    const bool add_bos = !has_flag(argc, argv, "--no-bos");
    const auto ids = tokenizer.encode(prompt, add_bos, false);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << ids[i];
    }
    std::cout << "\n";
    return 0;
}

int cmd_dump_logits(int argc, char** argv) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const std::string tok_path = require_arg(argc, argv, "--tokenizer");
    const std::string prompt = require_arg(argc, argv, "--prompt");
    const std::string out_path = require_arg(argc, argv, "--out");
    auto file = nanollm::load_model(model_path);
    nanollm::LlamaModel model(file.config, std::move(file.weights));
    nanollm::Tokenizer tokenizer = nanollm::Tokenizer::load(tok_path);
    ensure_vocab(tokenizer, model);
    const bool add_bos = !has_flag(argc, argv, "--no-bos");
    const auto ids = tokenizer.encode(prompt, add_bos, false);
    if (ids.empty()) throw std::runtime_error("empty prompt tokenization");
    model.reset_cache();
    nanollm::Tensor logits;
    for (nanollm::index_t pos = 0; pos < static_cast<nanollm::index_t>(ids.size()); ++pos) {
        logits = model.forward_token(ids[static_cast<std::size_t>(pos)], pos);
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("unable to write logits file");
    const auto n = static_cast<std::uint64_t>(logits.numel());
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(n * sizeof(float)));
    std::cerr << "wrote logits n=" << n << " prompt_tokens=" << ids.size() << " to " << out_path << "\n";
    return 0;
}

int run_generate_prompt(int argc, char** argv, const std::string& prompt) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const std::string tok_path = require_arg(argc, argv, "--tokenizer");
    auto file = nanollm::load_model(model_path);
    nanollm::LlamaModel model(file.config, std::move(file.weights));
    nanollm::Tokenizer tokenizer = nanollm::Tokenizer::load(tok_path);
    ensure_vocab(tokenizer, model);
    const auto meta = load_meta_optional(argc, argv, model_path);
    nanollm::GenerateConfig cfg;
    apply_generate_options(argc, argv, meta, tokenizer, cfg);

    const auto t0 = std::chrono::steady_clock::now();
    const auto result = nanollm::generate_text(model, tokenizer, prompt, cfg,
                                               [](nanollm::index_t, const std::string& piece) {
                                                   if (!piece.empty()) {
                                                       std::cout << piece << std::flush;
                                                   }
                                               });
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\n";
    std::cerr << "prompt_tokens=" << result.prompt_tokens
              << " generated_tokens=" << result.generated_tokens << " secs=" << secs;
    if (result.generated_tokens > 0 && secs > 0.0) {
        std::cerr << " tok/s=" << (static_cast<double>(result.generated_tokens) / secs);
    }
    std::cerr << " chat_family=" << meta.chat_family
              << " space_marker=" << tokenizer.space_marker()
              << " score_bpe=" << (tokenizer.uses_score_bpe() ? 1 : 0) << "\n";
    return 0;
}

int cmd_generate(int argc, char** argv) {
    return run_generate_prompt(argc, argv, read_prompt(argc, argv));
}

int cmd_chat(int argc, char** argv) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const auto meta = load_meta_optional(argc, argv, model_path);
    const std::string user = require_arg(argc, argv, "--user");
    const std::string system = get_arg(argc, argv, "--system", "");
    std::vector<nanollm::ChatMessage> messages;
    if (!system.empty()) messages.push_back({"system", system});
    messages.push_back({"user", user});
    const std::string prompt = nanollm::format_chat(meta.chat_family, messages);
    return run_generate_prompt(argc, argv, prompt);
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
    auto weights = nanollm::make_synthetic_weights(config, static_cast<std::uint32_t>(get_ll(argc, argv, "--seed", 0xC0FFEE)));
    nanollm::save_model(model_out, config, weights);
    tokenizer.save(tok_out);
    std::cerr << "wrote " << model_out << " and " << tok_out << " (vocab=" << config.vocab_size << ")\n";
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
        if (cmd == "generate") return cmd_generate(argc, argv);
        if (cmd == "chat") return cmd_chat(argc, argv);
        if (cmd == "encode") return cmd_encode(argc, argv);
        if (cmd == "dump-logits") return cmd_dump_logits(argc, argv);
        if (cmd == "write-synthetic") return cmd_write_synthetic(argc, argv);
        print_usage(argv[0]);
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
