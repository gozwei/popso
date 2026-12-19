#pragma once
// Tiny std-only unit test harness. Tests register themselves at static
// initialization time:
//
//   TEST(sparse_transpose) { CHECK(x == 1); CHECK_NEAR(a, b, 1e-9); REQUIRE(ok); }
//
// CHECK* record a failure and continue; REQUIRE aborts the current test.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <vector>

// Address-sanitizer builds (POPSO_SANITIZE: ASan + UBSan) run the solver several times slower. The longest
// randomized tests run fewer instances there (sanitized_count), with the same checks on each; the normal builds run
// them unchanged. The public CI's linux-sanitizers job has 60 minutes (T-0084).
#if defined(__SANITIZE_ADDRESS__)
#define MILP_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MILP_TEST_SANITIZED 1
#endif
#endif
#ifndef MILP_TEST_SANITIZED
#define MILP_TEST_SANITIZED 0
#endif

namespace milp_test {

constexpr bool kSanitized = MILP_TEST_SANITIZED != 0;

// n, or n / div (at least 1) in a sanitizer build.
constexpr int sanitized_count(int n, int div) { return kSanitized ? (n / div > 0 ? n / div : 1) : n; }

// The memory cap of the regression tests' solves (SolveParams::mem_limit_mb): a guard against a runaway search,
// not what the tests check. The search tests it on the whole process's resident size, and a sanitizer build runs
// every test in one process that grows to more than 2 GB (the public CI's linux-sanitizers job of v0.15.2: 1.8 to
// 2.3 GB, eight tests stopped at MEMORY_LIMIT; T-0176). There the solver's default (4096 MB) applies instead.
constexpr long long kTestMemLimitMb = kSanitized ? 4096 : 1024;

struct TestCase {
  const char* name;
  const char* file;
  void (*fn)();
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct Registrar {
  Registrar(const char* name, const char* file, void (*fn)()) { registry().push_back({name, file, fn}); }
};

struct Context {
  int checks = 0;
  int failures = 0;
  const char* test = "-";  // the running test's name (tests/test_main.cpp)
};

inline Context& context() {
  static Context ctx;
  return ctx;
}

struct RequireFailed {};

// Flushes stdout first: in a log that takes both streams, the failure and the lines a test writes to stderr after it
// then stand between whole lines of stdout, not inside one (the fuzz logs are read per line: tools/fuzz_compare.py).
inline void report_failure(const char* file, int line, const std::string& what) {
  ++context().failures;
  std::fflush(stdout);
  std::fprintf(stderr, "  %s:%d: FAILED: %s\n", file, line, what.c_str());
}

inline bool check(bool ok, const char* file, int line, const char* expr) {
  ++context().checks;
  if (!ok) report_failure(file, line, expr);
  return ok;
}

inline bool check_near(double a, double b, double tol, const char* file, int line, const char* ea, const char* eb) {
  ++context().checks;
  const bool ok = (a == b) || std::abs(a - b) <= tol;
  if (!ok) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s ~= %s (%.17g vs %.17g, tol %g)", ea, eb, a, b, tol);
    report_failure(file, line, buf);
  }
  return ok;
}

// Sets or unsets an environment variable (nullptr: unset).
inline void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Scope guard for switches: sets environment variables and restores their previous values (or
// unsets them) when the scope ends, so a test's switches do not leak into the tests after it.
// The test runner fails a test that leaves a MILP_* variable changed.
class ScopedEnv {
 public:
  ScopedEnv() = default;
  ScopedEnv(const char* name, const char* value) { set(name, value); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ~ScopedEnv() {
    for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
      set_env_var(it->name.c_str(), it->had ? it->value.c_str() : nullptr);
    }
  }
  // Sets (value != nullptr) or unsets the variable; the first change of a name saves its value.
  ScopedEnv& set(const char* name, const char* value) {
    const char* old = std::getenv(name);
    saved_.push_back({name, old != nullptr && *old != '\0', old ? old : ""});
    set_env_var(name, value);
    return *this;
  }

 private:
  struct Saved {
    std::string name;
    bool had;
    std::string value;
  };
  std::vector<Saved> saved_;
};

}  // namespace milp_test

#define MILP_TEST_CAT2(a, b) a##b
#define MILP_TEST_CAT(a, b) MILP_TEST_CAT2(a, b)

#define TEST(name)                                                                            \
  static void MILP_TEST_CAT(milp_test_fn_, name)();                                           \
  static const ::milp_test::Registrar MILP_TEST_CAT(milp_test_reg_, name)(#name, __FILE__,    \
                                                                          &MILP_TEST_CAT(milp_test_fn_, name)); \
  static void MILP_TEST_CAT(milp_test_fn_, name)()

#define CHECK(cond) ::milp_test::check(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

#define CHECK_EQ(a, b) ::milp_test::check((a) == (b), __FILE__, __LINE__, #a " == " #b)

#define CHECK_NEAR(a, b, tol) \
  ::milp_test::check_near(static_cast<double>(a), static_cast<double>(b), (tol), __FILE__, __LINE__, #a, #b)

#define REQUIRE(cond)                                                                    \
  do {                                                                                   \
    if (!::milp_test::check(static_cast<bool>(cond), __FILE__, __LINE__, #cond)) throw ::milp_test::RequireFailed{}; \
  } while (0)

// Passes if `expr` throws an exception of type `ex` (or derived).
#define CHECK_THROWS(expr, ex)                                                            \
  do {                                                                                    \
    bool milp_test_threw = false;                                                         \
    try {                                                                                 \
      (void)(expr);                                                                       \
    } catch (const ex&) {                                                                 \
      milp_test_threw = true;                                                             \
    } catch (...) {                                                                       \
    }                                                                                     \
    ::milp_test::check(milp_test_threw, __FILE__, __LINE__, "throws " #ex ": " #expr);   \
  } while (0)
