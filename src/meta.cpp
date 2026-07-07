#include "nanollm/meta.hpp"

#include <fstream>
#include <sstream>

namespace nanollm {
namespace {

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size() && s[i] == ' ') {
        ++i;
    }
    return s.substr(i);
}

std::vector<index_t> parse_id_list(const std::string& s) {
    std::vector<index_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) {
            continue;
        }
        out.push_back(static_cast<index_t>(std::stoll(item)));
    }
    return out;
}

}  // namespace

std::string default_meta_txt_path(const std::string& model_path) {
    const auto pos = model_path.rfind('.');
    if (pos == std::string::npos) {
        return model_path + ".meta.txt";
    }
    return model_path.substr(0, pos) + ".meta.txt";
}

ModelMeta load_meta_txt(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw IoError("unable to open meta file: " + path);
    }
    ModelMeta meta;
    std::string line;
    if (!std::getline(in, line) || trim(line).rfind("nanollm_meta_v", 0) != 0) {
        throw IoError("invalid meta header in " + path);
    }
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        if (key == "source") meta.source = val;
        else if (key == "model_id") meta.model_id = val;
        else if (key == "arch") meta.arch = val;
        else if (key == "chat_family") meta.chat_family = val;
        else if (key == "tokenizer_backend") meta.tokenizer_backend = val;
        else if (key == "add_bos") meta.add_bos = (val != "0");
        else if (key == "add_dummy_prefix") meta.add_dummy_prefix = (val != "0");
        else if (key == "vocab_size") meta.vocab_size = std::stoll(val);
        else if (key == "bos_token_id") meta.bos_token_id = std::stoll(val);
        else if (key == "eos_token_id") meta.eos_token_id = std::stoll(val);
        else if (key == "unk_token_id") meta.unk_token_id = std::stoll(val);
        else if (key == "stop_token_ids") meta.stop_token_ids = parse_id_list(val);
        else if (key == "has_chat_template") meta.has_chat_template = (val != "0");
        else if (key == "rope_layout") meta.rope_layout = val;
        else if (key == "default_system") meta.default_system = val;
        else if (key == "special_token_ids") meta.special_token_ids = parse_id_list(val);
    }
    if (meta.stop_token_ids.empty()) {
        meta.stop_token_ids.push_back(meta.eos_token_id);
    }
    const auto pos = path.rfind('.');
    if (pos != std::string::npos) {
        meta.chat_template_path = path.substr(0, pos) + ".chat_template.jinja";
        // path is foo.meta.txt -> want foo.chat_template.jinja
        const auto meta_pos = path.rfind(".meta.txt");
        if (meta_pos != std::string::npos) {
            meta.chat_template_path = path.substr(0, meta_pos) + ".chat_template.jinja";
        }
    }
    return meta;
}

}  // namespace nanollm
