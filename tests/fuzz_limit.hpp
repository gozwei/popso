#pragma once
// The endings of a fuzz test's solves that are no verdict of the search: the time limit (T-0667) and the answer check
// (T-0670).
//
// The time limit: a solve that does not end costs the fuzz one case, not the seed. A root LP that makes no node is not
// stopped by the node limit (near_parallel 6650001 #6939 ran until its job's limit of 7200 s, and the seed had no
// verdict), so every solve of the presolve and search fuzz has MILP_FUZZ_TIME_LIMIT seconds: 300 by default, far above
// what a case takes (milliseconds to seconds), so that a loaded machine skips nothing it would have judged; 0 is no
// limit. A text that is no number >= 0 counts as not set.
//
// A case with a solve at the limit is skipped like one at the node limit (its "skipped" line and count), and is named
// once more on stdout, with every solve of it that the limit ended:
//   "  [scaled <name> |search <family> ]case <it> time limit: <test> seed <seed>: <solve>[, <solve>...] (limit <s> s)"
// and counted at the end of the test's summary line, "; time limit: <n>". tools/fuzz_compare.py reads both.
//
// The answer check (MILP_ANSWER_EXACT): a solve whose point misses a row with a term of 2^34 or more by more than 1e-6
// exactly ends NUMERIC and keeps its answer. The fuzz judges that answer as it would without the check: fuzz_solve puts
// back the status the search ended with, so a wrong answer is a failure as before, and a right one is none. The case is
// named and counted apart (after the time limit's count, "; answer check: <n>"), with the answers kept:
//   "  [scaled <name> |search <family> ]case <it> answer check: <test> seed <seed>: <solve> <answer>[, ...] (NUMERIC,
//   the answer kept)"
// A solve NUMERIC for any other reason (LP trouble) is no verdict, as ever.
//
// A case in which MILP_PRIMAL_CYCLE_EXIT ended an LP is named too (T-0672; its verdict is unchanged; the judge's process
// is not counted):
//   "  [scaled <name> |search <family> ]case <it> primal cycles stopped: <test> seed <seed>: <n>"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

namespace milp_test {

constexpr double kFuzzTimeLimit = 300.0;

// Seconds; infinity for no limit. Read at every call (the tests set it with ScopedEnv).
inline double fuzz_time_limit() {
  const char* e = std::getenv("MILP_FUZZ_TIME_LIMIT");
  if (!e || !*e) return kFuzzTimeLimit;
  char* end = nullptr;
  const double v = std::strtod(e, &end);
  if (end == e || *end != '\0' || !(v >= 0.0)) return kFuzzTimeLimit;
  return v > 0.0 ? v : std::numeric_limits<double>::infinity();
}

// For a test's identity line: nothing at the default, so that logs with and without the limit have the same settings.
inline std::string fuzz_time_limit_setting() {
  const double v = fuzz_time_limit();
  if (v == kFuzzTimeLimit) return "";
  if (std::isinf(v)) return ", no time limit";
  char buf[64];
  std::snprintf(buf, sizeof buf, ", time limit %g s", v);
  return buf;
}

// One case of a fuzz test, for the time of its scope: collects its solves that ended at the time limit (note) or by the
// answer check (note_check), and names and counts the case at the end. Cases nest (a test's loop around a comparison
// that has its own): the outer one counts.
class FuzzCase {
 public:
  // who: "scaled <name>" or "search <family>", "" for a standard test. limit: the solves' own, in seconds.
  FuzzCase(const std::string& who, const std::string& seed, int it, double limit = fuzz_time_limit())
      : who_(who), seed_(seed), it_(it), limit_(limit), outer_(current()) {
    if (!outer_) current() = this;
  }
  FuzzCase(const FuzzCase&) = delete;
  FuzzCase& operator=(const FuzzCase&) = delete;
  ~FuzzCase() {
    if (outer_) return;
    current() = nullptr;
    if (const long long n = cycle_exits() - cycles0_; n > 0) {
      std::printf("  %s%scase %d primal cycles stopped: %s seed %s: %lld\n", who_.c_str(), who_.empty() ? "" : " ", it_,
                  context().test, seed_.c_str(), n);
      std::fflush(stdout);
    }
    char limit[48];
    std::snprintf(limit, sizeof limit, "limit %g s", limit_);
    print("time limit", solves_, limit, limits());
    print("answer check", checked_, "NUMERIC, the answer kept", checks());
  }

  // Whether r ended at the time limit; the running case (if any) then remembers the solve, once per name.
  static bool note(const milp::SolveResult& r, const std::string& solve) {
    if (r.status != milp::Status::TimeLimit) return false;
    if (FuzzCase* c = current(); c && !noted(solve)) c->solves_.push_back({solve, solve});
    return true;
  }

  // Whether the running case has noted this solve at the time limit.
  static bool noted(const std::string& solve) {
    const FuzzCase* c = current();
    return c && has(c->solves_, solve);
  }

  // The answer check ended the solve r, whose status is the search's again: the running case (if any) remembers the
  // solve and its answer, once per name.
  static void note_check(const milp::SolveResult& r, const std::string& solve) {
    FuzzCase* c = current();
    if (!c || has(c->checked_, solve)) return;
    char answer[64];
    if (r.status == milp::Status::Optimal) std::snprintf(answer, sizeof answer, "optimal %.12g", r.objective);
    else std::snprintf(answer, sizeof answer, "%s", milp::to_string(r.status));
    c->checked_.push_back({solve, solve + " " + answer});
  }

  // Whether the answer check ended this solve of the running case.
  static bool checked(const std::string& solve) {
    const FuzzCase* c = current();
    return c && has(c->checked_, solve);
  }

  // The running test's cases at the time limit (with a solve that the answer check ended) since the last call.
  static int take_count() { return limits().take(); }
  static int take_checks() { return checks().take(); }

 private:
  struct Solve {
    std::string name, text;
  };
  // Cases of one test: those of a test that takes no count (a directed one) do not reach the next test's.
  struct Count {
    std::string test;
    int n = 0;
    void add() {
      if (test != context().test) test = context().test, n = 0;
      ++n;
    }
    int take() {
      const int k = test == context().test ? n : 0;
      n = 0;
      return k;
    }
  };
  static bool has(const std::vector<Solve>& list, const std::string& name) {
    for (const Solve& s : list) {
      if (s.name == name) return true;
    }
    return false;
  }
  void print(const char* what, const std::vector<Solve>& list, const char* why, Count& count) const {
    if (list.empty()) return;
    count.add();
    std::string text;
    for (const Solve& s : list) text += (text.empty() ? "" : ", ") + s.text;
    std::printf("  %s%scase %d %s: %s seed %s: %s (%s)\n", who_.c_str(), who_.empty() ? "" : " ", it_, what,
                context().test, seed_.c_str(), text.c_str(), why);
    std::fflush(stdout);
  }
  static FuzzCase*& current() {
    static FuzzCase* c = nullptr;
    return c;
  }
  static Count& limits() {
    static Count c;
    return c;
  }
  static Count& checks() {
    static Count c;
    return c;
  }
  static long long cycle_exits() { return milp::DualSimplex::check_counts().primal_cycle_exits; }

  std::string who_, seed_;
  int it_;
  double limit_;
  FuzzCase* outer_;
  long long cycles0_ = cycle_exits();
  std::vector<Solve> solves_, checked_;
};

// The end of a test's summary line: its cases at the time limit and those that the answer check ended.
inline std::string fuzz_endings() {
  const int limits = FuzzCase::take_count(), checks = FuzzCase::take_checks();
  return "; time limit: " + std::to_string(limits) + "; answer check: " + std::to_string(checks);
}

// solve(m, p) with the status the search ended with, whatever the answer check made of it (checked: whether it made it
// NUMERIC). The point and the objective are the solve's own: the check changes neither.
inline milp::SolveResult solve_unchecked(const milp::Model& m, const milp::SolverParams& p, bool* checked = nullptr) {
  milp::answer_exact_take_replaced();
  milp::SolveResult r = milp::solve(m, p);
  const std::optional<milp::Status> before = milp::answer_exact_take_replaced();
  if (before) r.status = *before;
  if (checked) *checked = before.has_value();
  return r;
}

// MILP_FUZZ_GAP=<g> (T-0896): every fuzz_solve at the relative gap g instead of the case's own (the unbounded fuzz at
// the benchmarks' 1e-6, where MILP_SAFE_CONTOBJ's margin is narrower than the old trust on every LP). -1: unset.
inline double fuzz_gap() {
  static const double g = [] {
    const char* e = std::getenv("MILP_FUZZ_GAP");
    const double v = e != nullptr && *e != '\0' ? std::strtod(e, nullptr) : -1.0;
    if (v >= 0.0) std::printf("  fuzz: MILP_FUZZ_GAP %g (every fuzz_solve at this relative gap)\n", v);
    return v;
  }();
  return g;
}

// A solve of a fuzz case, by its name in the case's lines ("no presolve", "full pipeline", ...): the file's comment.
inline milp::SolveResult fuzz_solve(const milp::Model& m, const milp::SolverParams& p_in, const std::string& solve) {
  milp::SolverParams p = p_in;
  if (fuzz_gap() >= 0.0) p.mip_rel_gap = fuzz_gap();
  bool checked = false;
  const milp::SolveResult r = solve_unchecked(m, p, &checked);
  if (checked) FuzzCase::note_check(r, solve);
  return r;
}

}  // namespace milp_test
