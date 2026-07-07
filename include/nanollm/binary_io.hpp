#pragma once

#include "nanollm/types.hpp"

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <type_traits>

namespace nanollm {
namespace binary_io {

// Shared little-endian POD / blob helpers for .nanollm and .nllmtok I/O.

inline void write_bytes(std::ostream& out, const void* data, std::size_t n, const char* what = "file") {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!out) {
        throw IoError(std::string("failed writing ") + what);
    }
}

template <typename T>
void write_pod(std::ostream& out, const T& value, const char* what = "file") {
    static_assert(std::is_trivially_copyable_v<T>, "write_pod requires trivially copyable type");
    write_bytes(out, &value, sizeof(T), what);
}

inline void read_bytes(std::istream& in, void* data, std::size_t n, const char* what = "file") {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(n));
    if (!in || static_cast<std::size_t>(in.gcount()) != n) {
        throw IoError(std::string("failed reading ") + what);
    }
}

template <typename T>
T read_pod(std::istream& in, const char* what = "file") {
    static_assert(std::is_trivially_copyable_v<T>, "read_pod requires trivially copyable type");
    T value{};
    read_bytes(in, &value, sizeof(T), what);
    return value;
}

}  // namespace binary_io
}  // namespace nanollm
