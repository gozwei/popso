// Test runner: `popso_tests [substring]` runs all tests whose name contains
// the substring (`--exact NAME...`: those tests; `--shard i/n`: the i-th of n parts; `--list`: the names), one line per test with its wall seconds and the process's resident size after it
// (milp::resident_bytes: the memory checks of the search read the same). Returns nonzero if any test fails. A test that leaves a MILP_* environment
// variable different from before it ran fails (switches must not leak into the next tests:
// use milp_test::ScopedEnv).
// Two variables of the development gate (tools/gate.sh, T-0803), unset otherwise: POPSO_TESTS_STOP=1 ends the run at
// the first test that fails; POPSO_TESTS_FIRST=<file> runs the tests named in the file, one per line, before the
// others (not on Windows), each in a process of its own: the solver reads many switches once per process, and a test
// moved to the front of the shared process could fix one of them for every test after it.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "judge_process.hpp"
#include "milp/core/memory.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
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
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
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

// Runs one test and prints its line; false if it failed.
bool run_test(const milp_test::TestCase& t) {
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
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("[%s] %s (%.2f s, %lld MB resident)\n", ok ? " OK " : "FAIL", t.name, secs,
              milp::resident_bytes() >> 20);
  std::fflush(stdout);
  return ok;
}

// The tests that POPSO_TESTS_FIRST's file names, in its order; a name without a test, or twice, is passed over.
std::vector<const milp_test::TestCase*> tests_to_run_first() {
  std::vector<const milp_test::TestCase*> first;
#ifndef _WIN32
  const char* path = std::getenv("POPSO_TESTS_FIRST");
  if (!path || !*path) return first;
  std::map<std::string, const milp_test::TestCase*> by_name;
  for (const auto& t : milp_test::registry()) by_name[t.name] = &t;
  std::ifstream in(path);
  for (std::string name; std::getline(in, name);) {
    const auto it = by_name.find(name);
    if (it == by_name.end()) continue;
    first.push_back(it->second);
    by_name.erase(it);
  }
#endif
  return first;
}

#ifndef _WIN32
// run_test in a process of its own (this one has no other thread yet), its checks added to this process's counts.
bool run_test_alone(const milp_test::TestCase& t) {
  int fd[2];
  if (::pipe(fd) != 0) return run_test(t);
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(fd[0]);
    ::close(fd[1]);
    return run_test(t);
  }
  int counts[2] = {0, 0};  // checks, failures
  if (pid == 0) {
    ::close(fd[0]);
    milp_test::context().checks = milp_test::context().failures = 0;
    run_test(t);
    counts[0] = milp_test::context().checks;
    counts[1] = milp_test::context().failures;
    const bool told = ::write(fd[1], counts, sizeof counts) == static_cast<ssize_t>(sizeof counts);
    ::_exit(told ? 0 : 1);
  }
  ::close(fd[1]);
  const bool told = ::read(fd[0], counts, sizeof counts) == static_cast<ssize_t>(sizeof counts);
  ::close(fd[0]);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  milp_test::context().checks += counts[0];
  milp_test::context().failures += counts[1];
  if (told) return counts[1] == 0;
  milp_test::context().test = t.name;
  milp_test::report_failure(t.file, 0, WIFSIGNALED(status) ? "its process ended by signal " +
                                                                 std::to_string(WTERMSIG(status))
                                                           : std::string("its process ended before the test did"));
  std::printf("[FAIL] %s\n", t.name);
  std::fflush(stdout);
  return false;
}
#else
bool run_test_alone(const milp_test::TestCase& t) { return run_test(t); }
#endif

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
  const auto selected = [&](const milp_test::TestCase& t) {
    return exact ? names.count(t.name) > 0 : !*filter || std::strstr(t.name, filter) != nullptr;
  };
  const char* stop_env = std::getenv("POPSO_TESTS_STOP");
  const bool stop = stop_env && std::strcmp(stop_env, "1") == 0;
  int run = 0, failed = 0, left = 0;
  std::set<const milp_test::TestCase*> done;
  for (const milp_test::TestCase* t : tests_to_run_first()) {
    if (!selected(*t) || (stop && failed > 0)) continue;
    done.insert(t);
    ++run;
    if (!run_test_alone(*t)) ++failed;
  }
  for (const auto& t : milp_test::registry()) {
    if (!selected(t) || done.count(&t)) continue;
    if (stop && failed > 0) {
      ++left;
      continue;
    }
    ++run;
    if (!run_test(t)) ++failed;
  }
  // A fuzz run's log says how often its solves came to the LP over the recession cone (MILP_LP_RAY_CONE, T-0795).
  if (const milp::RecessionCounts c = milp::recession_counts(); c.calls > 0) {
    std::printf("recession cones: %lld (%lld with a ray, %lld without, %lld undecided), %lld LPs, %lld iterations, work %lld\n",
                c.calls, c.rays, c.none, c.undecided, c.lps, c.iterations, c.work);
  }
  // And how often an unbounded answer after presolve was judged on the model itself (MILP_UNBD_ORIG, T-0840).
  if (const milp::UnboundedOriginalCounts c = milp::unbounded_original_counts(); c.claims > 0) {
    std::printf("unbounded answers judged: %lld (%lld with a ray, %lld unbounded without presolve, %lld numeric; %lld judged"
                " exactly)\n", c.claims, c.rays, c.again, c.numeric, c.exact);
  }
  // And how often a NUMERIC answer was asked for a ray of the model (MILP_LP_BAND_RAY, T-0957).
  if (const milp::BandRayCounts c = milp::band_ray_counts(); c.checked > 0) {
    std::printf("numeric answers asked for a ray: %lld (%lld a single column; %lld cones judged exactly, %lld by their LP:"
                " %lld with a ray, %lld not confirmed), work %lld\n",
                c.checked, c.columns, c.exact, c.lps, c.rays, c.unconfirmed, c.work);
  }
  // And how often an unbounded answer was asked for a ray in exact arithmetic (MILP_UNBD_CONFIRM, T-0983).
  if (const milp::UnboundedConfirmCounts c = milp::unbounded_confirm_counts(); c.asked > 0) {
    std::printf("unbounded answers asked for an exact ray: %lld (%lld a single column, %lld by the solve's own ray; %lld"
                " cones judged exactly, %lld by their LP: %lld with a ray, %lld exact ones without; %lld kept without a proof), work"
                " %lld\n",
                c.asked, c.columns, c.claimed, c.exact, c.lps, c.rays, c.refuted, c.kept, c.work);
  }
  // And the nodes branched on without a bound, whatever the switch (MILP_NODE_BAND_RAY, T-0984).
  if (const milp::NodeBandRayCounts c = milp::node_band_ray_counts(); c.nodes + c.sub_nodes > 0) {
    std::printf("nodes without a bound branched on: %lld (%lld by an LP that gave none), %lld in sub-MIPs (%lld searches"
                " asked for a ray, %lld with one, %lld ended numeric), work %lld\n", c.nodes, c.failed, c.sub_nodes, c.asked,
                c.rays, c.stops, c.work);
  }
  // The same for the refinement steps after the first (MILP_LP_REFINE_STEPS, T-0846): always with the switch.
  if (const milp::DualSimplex::CheckCounts c = milp::DualSimplex::check_counts();
      milp::DualSimplex::refine_steps() > 0 || c.refine_again > 0 || c.refine_open > 0) {
    std::printf("LP values refined again: %lld verdicts checked, %lld refined, %lld took a second step, %lld a third, %lld "
                "steps after the first, %lld not settled; %lld with a first step that raises the objective\n",
                c.refine_checked, c.refine_applied, c.refine_again, c.refine_third, c.refine_steps, c.refine_open,
                c.refine_other);
  }
  // And the first steps that the bound ruled out (MILP_LP_REFINE_SKIP, T-1392; =2 computes them all and aborts on a wrong one).
  if (const milp::DualSimplex::CheckCounts c = milp::DualSimplex::check_counts();
      milp::DualSimplex::refine_skip() != 0 || c.refine_small > 0) {
    std::printf("LP refinement steps ruled out by a bound: %lld of %lld verdicts checked\n", c.refine_small, c.refine_checked);
  }
  // And what the exact miss decided in the place of the rounding allowance (MILP_ACCEPT_EXACT; MILP_ACCEPT_EXACT_FIXED, T-0855).
  {
    const milp::AcceptExactCounts c = milp::accept_exact_counts();
    const long long refused = c.refused[0] + c.refused[1] + c.refused[2], taken = c.taken[0] + c.taken[1] + c.taken[2];
    if (refused + taken + c.verdicts > 0) {
      std::printf("rows' exact miss: %lld points refused, %lld taken, %lld nodes given up, %lld fixed-integer LPs infeasible\n",
                  refused, taken, c.nodes, c.verdicts);
    }
  }
  if (left > 0) std::printf("\nstopped at the first failure: %d tests not run (POPSO_TESTS_STOP)\n", left);
  std::printf("\n%d tests, %d passed, %d failed (%d checks, %d failed)\n", run, run - failed, failed,
              milp_test::context().checks, milp_test::context().failures);
  if (run == 0 && exact) std::printf("no tests matched the names given\n");
  if (run == 0 && !exact) std::printf("no tests matched filter '%s'\n", filter);
  return failed == 0 && run > 0 ? 0 : 1;
}
