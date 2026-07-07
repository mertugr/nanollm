#pragma once

#include <cstring>
#include <stdexcept>
#include <string>

namespace nanollm {

// Tiny argv helpers for the CLI. Keep this surface small (M-1: do not grow into a framework).

inline bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return true;
    }
    return false;
}

inline std::string require_arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    throw std::runtime_error(std::string("missing required argument ") + flag);
}

inline std::string get_arg(int argc, char** argv, const char* flag, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    return fallback;
}

inline long long get_ll(int argc, char** argv, const char* flag, long long fallback) {
    const std::string s = get_arg(argc, argv, flag, "");
    return s.empty() ? fallback : std::stoll(s);
}

inline float get_f(int argc, char** argv, const char* flag, float fallback) {
    const std::string s = get_arg(argc, argv, flag, "");
    return s.empty() ? fallback : std::stof(s);
}

}  // namespace nanollm
