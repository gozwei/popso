// MILP_COEF_TIGHT_ROUND (T-1089; on by default since T-1092): a coefficient tightening never leaves a coefficient below
// the gap it computed. The step |a| - gap rounds to a multiple of ulp(|a|) / 2, and where the column's bound is 0 the row's
// margin does not hold |a|: a coefficient of 1e11 or more on a cover's binary came out short, and that binary alone no
// longer met its row.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

const Logger kQuiet(0);

SolverParams quiet(int threads, bool deterministic) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// T-1086's witness: min 5 y + 9 x, 2^37 y + 4.04 x >= 4.05323929 over binaries; 5 at y = 1, x = 0. The gap 4.05323929 (and
// a margin of 8e-13) is no multiple of 2^-16 = ulp(2^37) / 2: tightened, y's coefficient is 4.0532379150390625, 1.37e-6
// short, y = 1 alone misses the row by more than the tolerance, and the answer is 14.
const char* const kCover =
    "NAME coef\nROWS\n N OBJ\n G r6\nCOLUMNS\n M0 'MARKER' 'INTORG'\n"
    " c9 OBJ 5\n c9 r6 137438953472.0\n c11 OBJ 9\n c11 r6 4.04\n M1 'MARKER' 'INTEND'\n"
    "RHS\n RHS r6 4.05323929\nBOUNDS\n BV BND c9\n BV BND c11\nENDATA\n";
// The same row negated.
const char* const kCoverNegated =
    "NAME coefneg\nROWS\n N OBJ\n L r6\nCOLUMNS\n M0 'MARKER' 'INTORG'\n"
    " c9 OBJ 5\n c9 r6 -137438953472.0\n c11 OBJ 9\n c11 r6 -4.04\n M1 'MARKER' 'INTEND'\n"
    "RHS\n RHS r6 -4.05323929\nBOUNDS\n BV BND c9\n BV BND c11\nENDATA\n";
// The same with -c9 in [-1, 0] for c9: the other sign's branch, where the bound that counts is the upper one.
const char* const kCoverMirrored =
    "NAME coefmir\nROWS\n N OBJ\n G r6\nCOLUMNS\n M0 'MARKER' 'INTORG'\n"
    " c9 OBJ -5\n c9 r6 -137438953472.0\n c11 OBJ 9\n c11 r6 4.04\n M1 'MARKER' 'INTEND'\n"
    "RHS\n RHS r6 4.05323929\nBOUNDS\n LO BND c9 -1\n UP BND c9 0\n BV BND c11\nENDATA\n";

PresolveStats presolve_stats(const Model& m, const PresolveOptions& o) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, o, kQuiet);
  return pre.stats();
}

// A cover M y + sum a_j x_j >= b of binaries at the cost f y + sum c_j x_j, its data in ten-thousandths; `negated`: written
// as <=. The optimum by enumeration, in integers.
struct Cover {
  std::int64_t big = 0, b = 0;
  int f = 0;
  std::vector<std::int64_t> a;
  std::vector<int> c;

  Model model(bool negated) const {
    const double s = negated ? -1.0 : 1.0;
    ModelBuilder m;
    const Index r = m.add_row("r", negated ? -kInf : static_cast<double>(b) / 1e4, negated ? -(static_cast<double>(b) / 1e4) : kInf);
    const Index y = m.add_col("y", f, 0.0, 1.0, VarType::Integer);
    m.add_coef(r, y, s * static_cast<double>(big));
    for (size_t j = 0; j < a.size(); ++j) {
      const Index x = m.add_col("x" + std::to_string(j), c[j], 0.0, 1.0, VarType::Integer);
      m.add_coef(r, x, s * (static_cast<double>(a[j]) / 1e4));
    }
    return m.build();
  }
  int optimum() const {
    int best = f;  // y = 1 meets the row alone
    for (unsigned set = 0; set < 1u << a.size(); ++set) {
      std::int64_t sum = 0;
      int cost = 0;
      for (size_t j = 0; j < a.size(); ++j) {
        if (set >> j & 1u) sum += a[j], cost += c[j];
      }
      if (sum >= b) best = std::min(best, cost);
    }
    return best;
  }
};

}  // namespace

TEST(coef_tight_round_witness) {
  milp_test::ScopedEnv env("MILP_COEF_TIGHT_ROUND", "0");
  for (const char* const text : {kCover, kCoverNegated, kCoverMirrored}) {
    const Model m = read_mps_string(text);
    PresolveOptions off;
    off.coef_tight_round = false;
    PresolveOptions on = off;
    on.coef_tight_round = true;
    const PresolveStats a = presolve_stats(m, off), b = presolve_stats(m, on);
    CHECK(a.coef_changes > 0 && a.coef_tight_round == 0);
    CHECK(b.coef_changes > 0 && b.coef_tight_round == 1);
    // The whole solve, at 1 and 4 threads, deterministic or not.
    for (int s = 0; s < 4; ++s) {
      const SolverParams params = quiet(s & 1 ? 4 : 1, s & 2);
      const long long before = Presolver::coef_tight_round_total();
      env.set("MILP_COEF_TIGHT_ROUND", "0");
      const SolveResult r0 = solve(m, params);
      // Without the switch: the short coefficient's answer. This documents the case; a later fix elsewhere may move it.
      if (!CHECK(r0.status == Status::Optimal && std::abs(r0.objective - 14.0) <= 1e-6)) {
        std::printf("  off, %.12s, setting %d: %s %.17g\n", text, s, to_string(r0.status), r0.objective);
      }
      CHECK(Presolver::coef_tight_round_total() == before);
      env.set("MILP_COEF_TIGHT_ROUND", nullptr);  // the default
      const SolveResult r1 = solve(m, params);
      if (!CHECK(r1.status == Status::Optimal && r1.has_solution && std::abs(r1.objective - 5.0) <= 1e-6)) {
        std::printf("  on, %.12s, setting %d: %s %.17g\n", text, s, to_string(r1.status), r1.objective);
      }
      CHECK(r1.has_solution && m.violation(r1.x).max() <= 1e-6);
      CHECK(Presolver::coef_tight_round_total() > before);
    }
  }
}

TEST(coef_tight_round_covers) {
  // T-1086's plain family (5 items, four decimals; about 1 in 10 wrong at default from 1e12 on), the row as >= and as <=.
  milp_test::ScopedEnv env("MILP_COEF_TIGHT_ROUND", nullptr);  // the default
  std::mt19937_64 rng(1089);
  const auto draw = [&](std::int64_t lo, std::int64_t hi) {
    return lo + static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(hi - lo + 1));
  };
  const SolverParams params = quiet(1, true);
  const long long before = Presolver::coef_tight_round_total();
  int wrong = 0;
  for (const std::int64_t big : {100000000000LL, 1000000000000LL, 10000000000000LL}) {
    for (int t = 0; t < 100; ++t) {
      Cover k;
      k.big = big, k.b = draw(20000, 200000), k.f = static_cast<int>(draw(1, 30));
      for (int j = 0; j < 5; ++j) k.a.push_back(draw(10000, 90000)), k.c.push_back(static_cast<int>(draw(1, 9)));
      const int best = k.optimum();
      for (const bool negated : {false, true}) {
        const SolveResult r = solve(k.model(negated), params);
        if (r.status == Status::Optimal && std::abs(r.objective - best) <= 1e-6) continue;
        ++wrong;
        std::printf("  M %.0e, model %d%s: %s %.17g, not %d\n", static_cast<double>(big), t, negated ? " negated" : "",
                    to_string(r.status), r.objective, best);
      }
    }
  }
  CHECK_EQ(wrong, 0);
  CHECK(Presolver::coef_tight_round_total() > before);
}
