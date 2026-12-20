// Test runner: `popso_tests [substring]` runs all tests whose name contains
// the substring (`--exact NAME...`: those tests; `--shard i/n`: the i-th of n parts; `--list`: the names), one line per test with its wall seconds and the process's resident size after it
// (milp::resident_bytes: the memory checks of the search read the same). Returns nonzero if any test fails. A test that leaves a MILP_* environment
// variable different from before it ran fails (switches must not leak into the next tests:
// use milp_test::ScopedEnv).

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <set>
#include <string>

#include "judge_process.hpp"
#include "milp/core/memory.hpp"
#include "test_framework.hpp"

#if MILP_TEST_SANITIZED
// ASan's default quarantine (256 MB of freed blocks held back to catch late uses) made the process's physical
// footprint on macOS grow by about 0.4 GB per long test, past the solver's default memory limit of 4 GB over a
// whole run: the searches of later tests stopped at MEMORY_LIMIT (19 failed tests, T-0084). With 16 MB it stays
// near 150 MB. On Linux the resident size reached 2.3 GB in the public CI of v0.15.2 (T-0176), so the same
// setting applies there. ASAN_OPTIONS given at run time still win.
extern "C" const char* __asan_default_options() { return "quarantine_size_mb=16"; }
#endif

#ifdef _WIN32
#include <stdlib.h>
#define MILP_TEST_ENVIRON _environ
#else
extern char** environ;
#define MILP_TEST_ENVIRON environ
#endif

namespace {

// The MILP_* variables of the process with non-empty values (an empty value counts as unset, as
// on Windows, where _putenv_s with "" removes the variable).
std::map<std::string, std::string> milp_env() {
  std::map<std::string, std::string> env;
  for (char** e = MILP_TEST_ENVIRON; e && *e; ++e) {
    if (std::strncmp(*e, "MILP_", 5) != 0) continue;
    const char* eq = std::strchr(*e, '=');
    if (!eq || eq[1] == '\0') continue;
    env[std::string(*e, static_cast<size_t>(eq - *e))] = eq + 1;
  }
  return env;
}

// "i/n" with 1 <= i <= n, digits only; false for anything else.
bool parse_shard(const char* text, int& index, int& count) {
  int value[2] = {0, 0};
  for (int part = 0; part < 2; ++part) {
    const char* start = text;
    for (; *text >= '0' && *text <= '9'; ++text) {
      value[part] = 10 * value[part] + (*text - '0');
      if (value[part] > 1000000) return false;
    }
    if (text == start || *text != (part == 0 ? '/' : '\0')) return false;
    if (part == 0) ++text;
  }
  index = value[0];
  count = value[1];
  return index >= 1 && index <= count;
}

// `--shard i/n`: every n-th test from the i-th on, so that n machines share one run (the public CI's sanitizer
// job: T-0645); `--shard i/n --list`: their names. A shard without a test is an error, not an empty green run.
// Returns the exit code when there is nothing to run, otherwise -1 with the names filled in.
int select_shard(int argc, char** argv, std::set<std::string>& names) {
  const bool list = argc == 4 && std::strcmp(argv[3], "--list") == 0;
  int index = 0, count = 0;
  if ((argc != 3 && !list) || !parse_shard(argv[2], index, count)) {
    std::fprintf(stderr, "usage: popso_tests --shard i/n [--list], with 1 <= i <= n\n");
    return 2;
  }
  int position = 0;
  for (const auto& t : milp_test::registry()) {
    if (position++ % count == index - 1) names.insert(t.name);
  }
  if (names.empty()) {
    std::fprintf(stderr, "shard %d/%d has no test (%d tests in all)\n", index, count, position);
    return 1;
  }
  if (!list) return -1;
  for (const auto& t : milp_test::registry()) {
    if (names.count(t.name)) std::printf("%s\n", t.name);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // `--list`: every test's name, one per line, in the order they run; `--exact NAME...`: exactly those tests
  // (tools/ci_linux.sh --quick runs each test as its own process, many side by side: T-0341).
  if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
    for (const auto& t : milp_test::registry()) std::printf("%s\n", t.name);
    return 0;
  }
  // The process of a fuzz test's judge, started by the test itself (judge_process.hpp).
  if (argc == 2 && std::strcmp(argv[1], "--judge-process") == 0) return milp_test::judge_main();
  const bool shard = argc > 1 && std::strcmp(argv[1], "--shard") == 0;
  const bool exact = shard || (argc > 1 && std::strcmp(argv[1], "--exact") == 0);
  const char* filter = exact ? "" : argc > 1 ? argv[1] : "";
  std::set<std::string> names;
  if (shard) {
    const int rc = select_shard(argc, argv, names);
    if (rc >= 0) return rc;
  } else if (exact) {
    names.insert(argv + 2, argv + argc);
  }
  int run = 0, failed = 0;
  for (const auto& t : milp_test::registry()) {
    if (exact ? !names.count(t.name) : *filter && !std::strstr(t.name, filter)) continue;
    ++run;
    milp_test::context().test = t.name;
    const auto start = std::chrono::steady_clock::now();
    const int before = milp_test::context().failures;
    const std::map<std::string, std::string> env_before = milp_env();
    try {
      t.fn();
    } catch (const milp_test::RequireFailed&) {
      // already reported
    } catch (const std::exception& e) {
      milp_test::report_failure(t.file, 0, std::string("unexpected exception: ") + e.what());
    } catch (...) {
      milp_test::report_failure(t.file, 0, "unexpected unknown exception");
    }
    const std::map<std::string, std::string> env_after = milp_env();
    if (env_after != env_before) {
      std::string what = "the test changed the environment:";
      for (const auto& [k, v] : env_after) {
        auto it = env_before.find(k);
        if (it == env_before.end() || it->second != v) what += " " + k + "=" + v;
      }
      for (const auto& [k, v] : env_before) {
        if (!env_after.count(k)) what += " " + k + " (unset, was " + v + ")";
      }
      milp_test::report_failure(t.file, 0, what);
      // Restore, so the leak does not change the tests after this one.
      for (const auto& [k, v] : env_after) {
        if (!env_before.count(k)) milp_test::set_env_var(k.c_str(), nullptr);
      }
      for (const auto& [k, v] : env_before) milp_test::set_env_var(k.c_str(), v.c_str());
    }
    const bool ok = milp_test::context().failures == before;
    if (!ok) ++failed;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("[%s] %s (%.2f s, %lld MB resident)\n", ok ? " OK " : "FAIL", t.name, secs,
                milp::resident_bytes() >> 20);
    std::fflush(stdout);
  }
  std::printf("\n%d tests, %d passed, %d failed (%d checks, %d failed)\n", run, run - failed, failed,
              milp_test::context().checks, milp_test::context().failures);
  if (run == 0 && exact) std::printf("no tests matched the names given\n");
  if (run == 0 && !exact) std::printf("no tests matched filter '%s'\n", filter);
  return failed == 0 && run > 0 ? 0 : 1;
}
