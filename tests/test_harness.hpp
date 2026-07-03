#pragma once

#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace nanollm::test {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back(TestCase{name, fn}); }
};

struct Stats {
    int passed = 0;
    int failed = 0;
};

inline Stats& stats() {
    static Stats s;
    return s;
}

inline void expect_true(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        ++stats().failed;
        std::cerr << "  FAIL " << file << ":" << line << " EXPECT_TRUE(" << expr << ")\n";
        throw std::runtime_error("assertion failed");
    }
}

inline void expect_near(float a, float b, float tol, const char* file, int line) {
    const float diff = std::fabs(a - b);
    if (!(diff <= tol) && !(std::isnan(a) && std::isnan(b))) {
        ++stats().failed;
        std::cerr << "  FAIL " << file << ":" << line << " EXPECT_NEAR(" << a << ", " << b
                  << ", tol=" << tol << ") diff=" << diff << "\n";
        throw std::runtime_error("assertion failed");
    }
}

template <typename Fn>
inline void expect_throw(Fn&& fn, const char* file, int line) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    } catch (...) {
        threw = true;
    }
    if (!threw) {
        ++stats().failed;
        std::cerr << "  FAIL " << file << ":" << line << " EXPECT_THROW did not throw\n";
        throw std::runtime_error("assertion failed");
    }
}

inline int run_all() {
    std::cout << "Running " << registry().size() << " tests\n";
    for (const TestCase& tc : registry()) {
        try {
            tc.fn();
            ++stats().passed;
            std::cout << "  PASS " << tc.name << "\n";
        } catch (const std::exception& ex) {
            std::cerr << "  FAIL " << tc.name << " exception: " << ex.what() << "\n";
            if (stats().failed == 0) {
                ++stats().failed;
            }
        } catch (...) {
            std::cerr << "  FAIL " << tc.name << " unknown exception\n";
            if (stats().failed == 0) {
                ++stats().failed;
            }
        }
    }
    std::cout << "\n" << stats().passed << " passed, " << stats().failed << " failed\n";
    return stats().failed == 0 ? 0 : 1;
}

}  // namespace nanollm::test

#define NANOLLM_TEST(name)                                                  \
    static void name();                                                     \
    static ::nanollm::test::Registrar registrar_##name(#name, &name);        \
    static void name()

#define EXPECT_TRUE(expr) \
    ::nanollm::test::expect_true(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
#define EXPECT_NEAR(a, b, tol) ::nanollm::test::expect_near((a), (b), (tol), __FILE__, __LINE__)
#define EXPECT_THROW(stmt) \
    ::nanollm::test::expect_throw([&]() { stmt; }, __FILE__, __LINE__)
