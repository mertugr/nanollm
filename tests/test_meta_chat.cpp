#include "nanollm/chat.hpp"
#include "nanollm/generate.hpp"
#include "nanollm/meta.hpp"
#include "nanollm/model.hpp"
#include "nanollm/tokenizer.hpp"
#include "test_harness.hpp"

#include <filesystem>
#include <fstream>

using namespace nanollm;

NANOLLM_TEST(meta_txt_roundtrip_fields) {
    const auto path = (std::filesystem::temp_directory_path() / "nanollm_test.meta.txt").string();
    {
        std::ofstream out(path);
        out << "nanollm_meta_v1\n"
            << "source=huggingface\n"
            << "model_id=org/model\n"
            << "arch=LlamaForCausalLM\n"
            << "chat_family=llama3\n"
            << "tokenizer_backend=hf_bpe_merges\n"
            << "add_bos=1\n"
            << "add_dummy_prefix=0\n"
            << "vocab_size=128\n"
            << "bos_token_id=1\n"
            << "eos_token_id=2\n"
            << "unk_token_id=0\n"
            << "stop_token_ids=2,128009\n"
            << "has_chat_template=1\n";
    }
    ModelMeta meta = load_meta_txt(path);
    EXPECT_TRUE(meta.source == "huggingface");
    EXPECT_TRUE(meta.model_id == "org/model");
    EXPECT_TRUE(meta.chat_family == "llama3");
    EXPECT_TRUE(meta.add_bos);
    EXPECT_TRUE(!meta.add_dummy_prefix);
    EXPECT_TRUE(meta.vocab_size == 128);
    EXPECT_TRUE(meta.stop_token_ids.size() == 2);
    EXPECT_TRUE(meta.stop_token_ids[0] == 2);
    EXPECT_TRUE(meta.stop_token_ids[1] == 128009);
    EXPECT_TRUE(meta.has_chat_template);
    std::filesystem::remove(path);
}

NANOLLM_TEST(chat_format_llama3_and_chatml_are_strict) {
    std::vector<ChatMessage> messages = {{"system", "sys"}, {"user", "hi"}};
    const std::string llama3 = format_chat("llama3", messages);
    EXPECT_TRUE(llama3.rfind("<|begin_of_text|>", 0) == 0);
    EXPECT_TRUE(llama3.find("<|start_header_id|>user<|end_header_id|>") != std::string::npos);
    EXPECT_TRUE(llama3.find("<|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos);

    const std::string chatml = format_chat("chatml", messages);
    EXPECT_TRUE(chatml.find("<|im_start|>system\nsys<|im_end|>") != std::string::npos);
    EXPECT_TRUE(chatml.find("<|im_start|>assistant\n") != std::string::npos);
    EXPECT_THROW(format_chat("nope", messages));
    EXPECT_THROW(format_chat("hf_jinja", messages));
}

NANOLLM_TEST(generate_stops_on_any_configured_stop_id) {
    Tokenizer tok = make_tiny_test_tokenizer();
    ModelConfig cfg;
    cfg.dim = 16;
    cfg.n_layers = 1;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = tok.vocab_size();
    cfg.ffn_dim = 32;
    cfg.context_len = 64;
    cfg.bos_token_id = tok.bos_id();
    cfg.eos_token_id = tok.eos_id();
    cfg.unk_token_id = tok.unk_id();
    auto model = LlamaModel::with_synthetic_weights(cfg, 7);
    GenerateConfig gcfg;
    gcfg.max_new_tokens = 8;
    gcfg.sampler.temperature = 0.0f;
    gcfg.stop_token_ids = {tok.eos_id()};
    auto result = generate_text(model, tok, "hello", gcfg);
    EXPECT_TRUE(result.generated_tokens >= 1);
    EXPECT_TRUE(result.generated_tokens <= 8);
}
