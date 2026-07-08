#include "nanollm/chat.hpp"
#include "nanollm/cli_args.hpp"
#include "nanollm/generate.hpp"
#include "nanollm/meta.hpp"
#include "nanollm/model.hpp"
#include "nanollm/model_io.hpp"
#include "nanollm/runtime.hpp"
#include "nanollm/tokenizer.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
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
        << "  " << argv0 << " quantize --model-in <f32.nanollm> --model-out <q.nanollm> [--bits 8|4] [--group-size 32] [--quantize-embeddings]\n"
        << "  " << argv0 << " chat --interactive ...\n"
        << "\nHF options:\n"
        << "  --meta <file.meta.txt>   load stop ids / add_bos / chat_family defaults\n"
        << "  --chat-family <name>     raw|llama3|tinyllama|chatml\n"
        << "  --system <text>          optional system message for chat\n"
        << "  --stop-ids 1,2,3         extra/override stop token ids\n"
        << "  --allow-approx-chat      allow C++ chatml/llama3 formatters when HF jinja exists\n"
        << "  --no-history             interactive: do not accumulate multi-turn history\n"
        << "  --reencode-history       interactive: full re-prefill each turn (no KV reuse)\n"
        << "\nSpeculative decoding:\n"
        << "  --draft-model <file>     smaller draft model (same vocab as --model)\n"
        << "  --spec-gamma <N>         draft tokens per step (default 4)\n"
        << "\nExport (Python):\n"
        << "  python3 tools/export_checkpoint.py --hf <model_id> --model-out m.nanollm --tokenizer-out t.nllmtok\n"
        << "  python3 tools/hf_parity.py --hf <model_id> --model m.nanollm --tokenizer t.nllmtok --bin ./build/nanollm\n"
        << "  python3 tools/hf_render_chat.py ...  # preferred for instruct models with chat_template\n";
}

using nanollm::get_arg;
using nanollm::get_f;
using nanollm::get_ll;
using nanollm::has_flag;
using nanollm::require_arg;

std::string read_prompt(int argc, char** argv) {
    const std::string file = get_arg(argc, argv, "--prompt-file", "");
    if (!file.empty()) {
        if (file == "-") {
            std::ostringstream ss;
            ss << std::cin.rdbuf();
            return ss.str();
        }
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


nanollm::LlamaModel make_model_from_file(nanollm::ModelFile file) {
    if (file.weight_format == nanollm::WeightFormat::Int8PerColumn) {
        return nanollm::LlamaModel(std::move(file.config), std::move(file.qweights));
    }
    if (file.weight_format == nanollm::WeightFormat::Int4Grouped) {
        return nanollm::LlamaModel(std::move(file.config), std::move(file.q4weights));
    }
    return nanollm::LlamaModel(std::move(file.config), std::move(file.weights));
}

void ensure_vocab(const nanollm::Tokenizer& tokenizer, const nanollm::LlamaModel& model) {
    if (tokenizer.vocab_size() != model.config().vocab_size) {
        throw std::runtime_error("tokenizer vocab_size does not match model vocab_size");
    }
}

nanollm::RuntimeOptions resolve_from_cli(int argc, char** argv, const nanollm::ModelMeta& meta,
                                         const nanollm::Tokenizer& tokenizer) {
    const std::string extra = get_arg(argc, argv, "--stop-ids", "");
    std::vector<nanollm::index_t> extra_stops;
    if (!extra.empty()) extra_stops = parse_stop_ids(extra);
    return nanollm::resolve_runtime(
        meta, tokenizer, has_flag(argc, argv, "--no-bos"), has_flag(argc, argv, "--bos"),
        get_arg(argc, argv, "--chat-family", ""), extra_stops,
        has_flag(argc, argv, "--allow-approx-chat"));
}

void apply_sampler_cli(int argc, char** argv, nanollm::GenerateConfig& cfg) {
    cfg.max_new_tokens = static_cast<nanollm::index_t>(get_ll(argc, argv, "--max-tokens", 32));
    cfg.sampler.temperature = get_f(argc, argv, "--temperature", 0.8f);
    cfg.sampler.top_k = static_cast<nanollm::index_t>(get_ll(argc, argv, "--top-k", 0));
    cfg.sampler.top_p = get_f(argc, argv, "--top-p", 0.95f);
    cfg.sampler.seed = static_cast<std::uint64_t>(get_ll(argc, argv, "--seed", 42));
    if (!get_arg(argc, argv, "--draft-model", "").empty()) {
        cfg.speculative_gamma = static_cast<nanollm::index_t>(get_ll(argc, argv, "--spec-gamma", 4));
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
    const auto format_version = file.format_version;
    nanollm::LlamaModel model = make_model_from_file(std::move(file));
    nanollm::Tokenizer tokenizer = nanollm::Tokenizer::load(tok_path);
    ensure_vocab(tokenizer, model);
    const auto meta = load_meta_optional(argc, argv, model_path);
    nanollm::check_artifact_consistency(model.config(), format_version, tokenizer,
                                        tokenizer.format_version(), meta);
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

struct GenerateSession {
    nanollm::LlamaModel model;
    nanollm::Tokenizer tokenizer;
    nanollm::ModelMeta meta;
    nanollm::RuntimeOptions runtime;
    nanollm::GenerateConfig cfg;
    // Optional draft model for speculative decoding (heap so optional).
    std::unique_ptr<nanollm::LlamaModel> draft;

    GenerateSession(nanollm::LlamaModel m, nanollm::Tokenizer t)
        : model(std::move(m)), tokenizer(std::move(t)) {}
};

GenerateSession load_generate_session(int argc, char** argv) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const std::string tok_path = require_arg(argc, argv, "--tokenizer");
    auto file = nanollm::load_model(model_path);
    const auto format_version = file.format_version;
    GenerateSession session(make_model_from_file(std::move(file)), nanollm::Tokenizer::load(tok_path));
    ensure_vocab(session.tokenizer, session.model);
    session.meta = load_meta_optional(argc, argv, model_path);
    nanollm::check_artifact_consistency(session.model.config(), format_version, session.tokenizer,
                                        session.tokenizer.format_version(), session.meta);
    session.runtime = resolve_from_cli(argc, argv, session.meta, session.tokenizer);
    apply_sampler_cli(argc, argv, session.cfg);
    nanollm::apply_runtime_to_generate(session.runtime, session.cfg);

    const std::string draft_path = get_arg(argc, argv, "--draft-model", "");
    if (!draft_path.empty()) {
        auto dfile = nanollm::load_model(draft_path);
        session.draft = std::make_unique<nanollm::LlamaModel>(make_model_from_file(std::move(dfile)));
        if (session.draft->config().vocab_size != session.model.config().vocab_size) {
            throw std::runtime_error("draft model vocab_size must match target model");
        }
        if (session.cfg.speculative_gamma <= 0) {
            session.cfg.speculative_gamma = 4;
        }
    }
    return session;
}

nanollm::GenerateResult run_generate_on_session(GenerateSession& session, const std::string& prompt,
                                                bool print_stats) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto on_piece = [](nanollm::index_t, const std::string& piece) {
        if (!piece.empty()) {
            std::cout << piece << std::flush;
        }
    };
    nanollm::GenerateResult result;
    if (session.draft) {
        result = nanollm::generate_text_speculative(session.model, *session.draft, session.tokenizer,
                                                    prompt, session.cfg, on_piece);
    } else {
        result = nanollm::generate_text(session.model, session.tokenizer, prompt, session.cfg, on_piece);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\n";
    if (print_stats) {
        std::cerr << "prompt_tokens=" << result.prompt_tokens
                  << " generated_tokens=" << result.generated_tokens << " secs=" << secs;
        if (result.generated_tokens > 0 && secs > 0.0) {
            std::cerr << " tok/s=" << (static_cast<double>(result.generated_tokens) / secs);
        }
        if (result.draft_proposed > 0) {
            const double acc = static_cast<double>(result.draft_accepted) /
                               static_cast<double>(result.draft_proposed);
            std::cerr << " draft_proposed=" << result.draft_proposed
                      << " draft_accepted=" << result.draft_accepted
                      << " accept_rate=" << acc;
        }
        std::cerr << " chat_family=" << session.runtime.chat_family
                  << " space_marker=" << session.tokenizer.space_marker()
                  << " backend=" << static_cast<int>(session.tokenizer.backend())
                  << " score_bpe=" << (session.tokenizer.uses_score_bpe() ? 1 : 0) << "\n";
    }
    return result;
}

int run_generate_prompt(int argc, char** argv, const std::string& prompt) {
    auto session = load_generate_session(argc, argv);
    run_generate_on_session(session, prompt, /*print_stats=*/true);
    return 0;
}

int cmd_generate(int argc, char** argv) {
    return run_generate_prompt(argc, argv, read_prompt(argc, argv));
}

std::string resolve_chat_family(int argc, char** argv, const nanollm::ModelMeta& meta) {
    const std::string override = get_arg(argc, argv, "--chat-family", "");
    if (!override.empty()) return override;
    // Keep hf_jinja as-is so fail-closed policy can still hard-error before any remap.
    return meta.chat_family.empty() ? "chatml" : meta.chat_family;
}

int cmd_chat(int argc, char** argv) {
    const std::string model_path = require_arg(argc, argv, "--model");
    const auto meta_peek = load_meta_optional(argc, argv, model_path);
    const bool allow_approx = has_flag(argc, argv, "--allow-approx-chat");
    const bool interactive = has_flag(argc, argv, "--interactive") || has_flag(argc, argv, "-i");
    const bool no_history = has_flag(argc, argv, "--no-history");
    const bool reencode_history = has_flag(argc, argv, "--reencode-history");
    std::string family = resolve_chat_family(argc, argv, meta_peek);

    // Phi-3 and other full-jinja models: refuse approximate formatters unless allowed.
    if (family == "hf_jinja" && !allow_approx) {
        throw std::runtime_error(
            "this model needs the full HF jinja chat_template. "
            "Use: python3 tools/hf_render_chat.py --meta <model.meta.json> --user '...' --out p.txt && "
            + std::string(argv[0]) + " generate --prompt-file p.txt ... "
            "Or pass --allow-approx-chat --chat-family chatml.");
    }
    if (family == "hf_jinja") family = "chatml";  // only after allow_approx

    // Prefer embedded default system so C++ chatml is usable without Python for ChatML models.
    const bool can_use_embedded =
        (family == "chatml" || family == "llama3" || family == "tinyllama" || family == "raw") &&
        (!meta_peek.has_chat_template || !meta_peek.default_system.empty() || allow_approx);

    if (meta_peek.has_chat_template && !can_use_embedded && !allow_approx) {
        std::cerr << "warning: using C++ chat formatter; for exact HF template quality use "
                     "tools/hf_render_chat.py (or ensure default_system is in meta).\n";
    }

    auto resolve_system = [&](const std::string& cli_system) -> std::string {
        if (!cli_system.empty()) return cli_system;
        return meta_peek.default_system;
    };

    // Load model/tokenizer once for single-shot and interactive paths.
    auto session = load_generate_session(argc, argv);
    const std::string system = resolve_system(get_arg(argc, argv, "--system", ""));

    if (interactive) {
        const bool kv_multiturn = !no_history && !reencode_history;
        std::cerr << "nanollm interactive chat (family=" << family
                  << (no_history ? ", no-history"
                                 : (kv_multiturn ? ", multi-turn KV" : ", multi-turn reencode"))
                  << "). Empty line or Ctrl-D to exit.\n";
        std::vector<nanollm::ChatMessage> history;
        if (!system.empty()) {
            history.push_back({"system", system});
        }
        // Token stream currently resident in model KV (true multi-turn path).
        std::vector<nanollm::index_t> session_tokens;
        bool first_turn = true;
        std::string line;
        while (true) {
            std::cerr << "user> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) break;

            std::cerr << "assistant> " << std::flush;
            try {
                if (kv_multiturn) {
                    // Append-only: encode only the new turn text so KV stays warm.
                    std::string delta;
                    if (first_turn) {
                        delta += nanollm::format_chat_system_prefix(family, system);
                        first_turn = false;
                    } else {
                        // Close previous assistant if generation did not emit a stop token.
                        if (!session_tokens.empty()) {
                            const auto last = session_tokens.back();
                            const bool closed = session.tokenizer.is_special(last) ||
                                                (std::find(session.cfg.stop_token_ids.begin(),
                                                           session.cfg.stop_token_ids.end(),
                                                           last) != session.cfg.stop_token_ids.end()) ||
                                                last == session.tokenizer.eos_id();
                            if (!closed) {
                                delta += nanollm::format_chat_assistant_close(family);
                            }
                        }
                    }
                    delta += nanollm::format_chat_user_turn(family, line);
                    // BOS only for first encode when runtime wants it (llama3 embeds BOS in text).
                    const bool add_bos =
                        session_tokens.empty() && session.cfg.add_bos && family != "llama3";
                    auto new_ids = session.tokenizer.encode(delta, add_bos, /*add_eos=*/false);
                    if (new_ids.empty()) {
                        throw std::runtime_error("empty tokenization for chat turn");
                    }
                    const auto ctx = session.model.config().context_len;
                    if (static_cast<nanollm::index_t>(session_tokens.size() + new_ids.size()) +
                            session.cfg.max_new_tokens >
                        ctx) {
                        throw std::runtime_error(
                            "context full for multi-turn KV; restart chat or use --reencode-history");
                    }

                    nanollm::GenerateConfig gcfg = session.cfg;
                    gcfg.reset_cache = session_tokens.empty();  // first turn full prefill
                    // Subsequent turns: append prefill at cache.seq_len().
                    if (!session_tokens.empty()) {
                        // Ensure cache matches session_tokens length.
                        if (session.model.cache().seq_len() !=
                            static_cast<nanollm::index_t>(session_tokens.size())) {
                            // Recover by full re-prefill of session_tokens + new_ids.
                            session.model.reset_cache();
                            std::vector<nanollm::index_t> all = session_tokens;
                            all.insert(all.end(), new_ids.begin(), new_ids.end());
                            gcfg.reset_cache = true;
                            auto result = nanollm::generate_tokens(
                                session.model, all, session.tokenizer.eos_id(), gcfg,
                                [&](nanollm::index_t tok) {
                                    if (session.tokenizer.is_special(tok)) return;
                                    const auto piece =
                                        session.tokenizer.decode({tok}, /*skip_special=*/false);
                                    if (!piece.empty()) std::cout << piece << std::flush;
                                });
                            // Rebuild session from all prompt + gen
                            session_tokens = all;
                            for (nanollm::index_t i = 0; i < result.generated_tokens; ++i) {
                                session_tokens.push_back(
                                    result.token_ids[static_cast<std::size_t>(
                                        result.prompt_tokens + i)]);
                            }
                            const std::string reply =
                                nanollm::decode_generated_text(session.tokenizer, result);
                            history.push_back({"user", line});
                            history.push_back({"assistant", reply});
                            std::cout << "\n";
                            continue;
                        }
                        gcfg.reset_cache = false;
                    }

                    auto result = nanollm::generate_tokens(
                        session.model, new_ids, session.tokenizer.eos_id(), gcfg,
                        [&](nanollm::index_t tok) {
                            if (session.tokenizer.is_special(tok)) return;
                            const auto piece =
                                session.tokenizer.decode({tok}, /*skip_special=*/false);
                            if (!piece.empty()) std::cout << piece << std::flush;
                        });
                    session_tokens.insert(session_tokens.end(), new_ids.begin(), new_ids.end());
                    for (nanollm::index_t i = 0; i < result.generated_tokens; ++i) {
                        session_tokens.push_back(result.token_ids[static_cast<std::size_t>(
                            result.prompt_tokens + i)]);
                    }
                    const std::string reply =
                        nanollm::decode_generated_text(session.tokenizer, result);
                    history.push_back({"user", line});
                    history.push_back({"assistant", reply});
                    std::cout << "\n";
                } else {
                    // Full text history re-encode (+ optional reset each turn).
                    std::vector<nanollm::ChatMessage> messages;
                    if (no_history) {
                        if (!system.empty()) messages.push_back({"system", system});
                        messages.push_back({"user", line});
                        session.model.reset_cache();
                    } else {
                        history.push_back({"user", line});
                        messages = history;
                    }
                    const std::string prompt = nanollm::format_chat(family, messages);
                    const auto result =
                        run_generate_on_session(session, prompt, /*print_stats=*/false);
                    if (!no_history) {
                        const std::string reply =
                            nanollm::decode_generated_text(session.tokenizer, result);
                        history.push_back({"assistant", reply});
                    }
                }
            } catch (const std::exception& ex) {
                std::cerr << "\nerror: " << ex.what()
                          << " (try --no-history, --reencode-history, or a larger context)\n";
                if (!no_history && !history.empty() && history.back().role == "user") {
                    history.pop_back();
                }
            }
        }
        return 0;
    }

    const std::string user = require_arg(argc, argv, "--user");
    std::vector<nanollm::ChatMessage> messages;
    if (!system.empty()) messages.push_back({"system", system});
    messages.push_back({"user", user});
    run_generate_on_session(session, nanollm::format_chat(family, messages), /*print_stats=*/true);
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
    auto weights = nanollm::make_synthetic_weights(config, static_cast<std::uint32_t>(get_ll(argc, argv, "--seed", 0xC0FFEE)));
    nanollm::save_model(model_out, config, weights);
    tokenizer.save(tok_out);
    std::cerr << "wrote " << model_out << " and " << tok_out << " (vocab=" << config.vocab_size << ")\n";
    return 0;
}


int cmd_quantize(int argc, char** argv) {
    const std::string model_in = require_arg(argc, argv, "--model-in");
    const std::string model_out = require_arg(argc, argv, "--model-out");
    const long long bits = get_ll(argc, argv, "--bits", 8);
    const long long group_size = get_ll(argc, argv, "--group-size", nanollm::kDefaultInt4GroupSize);
    const bool quant_emb = has_flag(argc, argv, "--quantize-embeddings");
    if (quant_emb && bits != 8) {
        throw std::runtime_error("--quantize-embeddings is only supported with --bits 8");
    }
    auto file = nanollm::load_model(model_in);
    if (file.weight_format != nanollm::WeightFormat::F32) {
        throw std::runtime_error("input model is already non-f32; only f32 -> int8/int4 supported");
    }
    nanollm::ModelConfig cfg = file.config;
    nanollm::ModelWeights weights = std::move(file.weights);
    if (cfg.tie_embeddings) {
        cfg.tie_embeddings = false;
    }

    std::uint64_t f32_bytes = 0;
    auto add_f32 = [&](const nanollm::Tensor& t) {
        f32_bytes += static_cast<std::uint64_t>(t.numel()) * sizeof(float);
    };
    for (const auto& L : weights.layers) {
        add_f32(L.wq); add_f32(L.wk); add_f32(L.wv); add_f32(L.wo);
        add_f32(L.w_gate); add_f32(L.w_up); add_f32(L.w_down);
    }
    add_f32(weights.lm_head);

    if (bits == 8) {
        auto qweights = nanollm::quantize_model_weights(weights, quant_emb);
        qweights.validate(cfg);
        nanollm::save_model_int8(model_out, cfg, qweights);
        std::uint64_t q_bytes = 0;
        auto add_q = [&](const nanollm::QuantMatrix& q) {
            q_bytes += static_cast<std::uint64_t>(q.numel()) * sizeof(std::int8_t);
            q_bytes += static_cast<std::uint64_t>(q.cols) * sizeof(float);
        };
        for (const auto& L : qweights.layers) {
            add_q(L.wq); add_q(L.wk); add_q(L.wv); add_q(L.wo);
            add_q(L.w_gate); add_q(L.w_up); add_q(L.w_down);
        }
        add_q(qweights.lm_head);
        std::cerr << "quantized int8 " << model_in << " -> " << model_out
                  << " (linear f32_bytes=" << f32_bytes << " q_payload_bytes=" << q_bytes
                  << " ratio=" << (static_cast<double>(q_bytes) / static_cast<double>(f32_bytes)) << ")\n";
        return 0;
    }
    if (bits == 4) {
        auto q4 = nanollm::quantize_model_weights_int4(weights, static_cast<nanollm::index_t>(group_size));
        q4.validate(cfg);
        nanollm::save_model_int4(model_out, cfg, q4);
        std::uint64_t q_bytes = 0;
        auto add_q4 = [&](const nanollm::QuantMatrix4& q) {
            q_bytes += static_cast<std::uint64_t>(q.packed.size());
            q_bytes += static_cast<std::uint64_t>(q.scale.size()) * sizeof(float);
        };
        for (const auto& L : q4.layers) {
            add_q4(L.wq); add_q4(L.wk); add_q4(L.wv); add_q4(L.wo);
            add_q4(L.w_gate); add_q4(L.w_up); add_q4(L.w_down);
        }
        add_q4(q4.lm_head);
        std::cerr << "quantized int4 group_size=" << group_size << " " << model_in << " -> " << model_out
                  << " (linear f32_bytes=" << f32_bytes << " q_payload_bytes=" << q_bytes
                  << " ratio=" << (static_cast<double>(q_bytes) / static_cast<double>(f32_bytes)) << ")\n";
        return 0;
    }
    throw std::runtime_error("--bits must be 8 or 4");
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
        if (cmd == "quantize") return cmd_quantize(argc, argv);
        print_usage(argv[0]);
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
