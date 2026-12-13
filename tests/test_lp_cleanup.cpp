// Tests for primal_loop's rules in the clean-up after the perturbation's removal (DualSimplex::CleanupRules, T-0512):
// the hand-over to primal2_loop after a number of zero steps in all, the pivot floor relative to the entering
// column's largest entry, and the ratio test's first pass without a negative limit. None may change an LP's optimum.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

// min c^T x, A x >= 1, 0 <= x <= u with A 0/1 and costs near 1 that differ by 1e-7 to 1e-5 (the perturbed costs order
// them otherwise than the true ones, so the clean-up has dual infeasibilities to repair), or A x = 1 with the
// columns of a transportation problem: degenerate vertices, so many of the clean-up's steps are zero.
Lp degenerate_lp(std::mt19937& rng, Index m, Index n, bool equations) {
  Lp lp;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<Index> J, I;
  std::vector<double> V;
  if (equations) {
    lp.m = 2 * m, lp.n = m * m;
    for (Index j = 0; j < lp.n; ++j) {
      J.push_back(j), I.push_back(j / m), V.push_back(1.0);
      J.push_back(j), I.push_back(m + j % m), V.push_back(1.0);
    }
  } else {
    lp.m = m, lp.n = n;
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < m; ++i) {
        if (rng() % 100 < 15 || i == j % m) J.push_back(j), I.push_back(i), V.push_back(1.0);
      }
    }
  }
  for (Index j = 0; j < lp.n; ++j) {
    lp.c.push_back(1.0 + std::pow(10.0, -7.0 + 2.0 * u(rng)));
    lp.cl.push_back(0.0);
    lp.cu.push_back(rng() % 3 == 0 && !equations ? 1.0 : kInf);
  }
  for (Index i = 0; i < lp.m; ++i) {
    lp.rl.push_back(1.0);
    lp.ru.push_back(equations ? 1.0 : kInf);
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, J, I, V);
  return lp;
}

struct RulesGuard {
  explicit RulesGuard(const DualSimplex::CleanupRules& r) : old(DualSimplex::set_cleanup_rules(r)) {}
  ~RulesGuard() { DualSimplex::set_cleanup_rules(old); }
  DualSimplex::CleanupRules old;
};

// The clean-up is primal2_loop's from its start (MILP_LP_PRIMAL2=1), or no clean-up is the first primal loop.
bool other_cleanup() {
  const char* p2 = std::getenv("MILP_LP_PRIMAL2");
  const char* cold = std::getenv("MILP_LP_PRIMAL_COLD");
  return (p2 && std::atoi(p2) == 1) || (cold && std::atof(cold) != 0.0);
}

struct Tally {
  int solved = 0, agree = 0;
  long long cleanups = 0, handed = 0;
};

Tally run_family(const DualSimplex::CleanupRules& rules) {
  Tally t;
  std::mt19937 rng(512);
  for (int k = 0; k < 120; ++k) {
    const Lp lp = degenerate_lp(rng, 8 + rng() % 20, 30 + rng() % 120, k % 2 == 1);
    double ref = 0.0;
    {
      const RulesGuard off({});
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      if (s.solve(LpOptions{}) != LpStatus::Optimal) continue;
      ref = s.objective();
    }
    const RulesGuard on(rules);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    const LpStatus st = s.solve(LpOptions{});
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    ++t.solved;
    t.agree += st == LpStatus::Optimal && std::abs(s.objective() - ref) <= 1e-6 * (1.0 + std::abs(ref));
    t.cleanups += c1.cleanups - c0.cleanups;
    t.handed += c1.cleanup_handed - c0.cleanup_handed;
  }
  return t;
}

}  // namespace

TEST(lp_cleanup_hands_over_after_zero_steps_in_all) {
  const Tally off = run_family({});
  std::printf("  off: %d LPs, %lld clean-ups, %lld handed over\n", off.solved, off.cleanups, off.handed);
  CHECK(off.agree == off.solved);
  CHECK(off.solved >= 100);
  for (const long long total : {1, 3, 10}) {
    DualSimplex::CleanupRules r;
    r.total = total;
    const Tally t = run_family(r);
    std::printf("  after %lld zero steps: %d LPs, %lld clean-ups, %lld handed over\n", total, t.solved, t.cleanups, t.handed);
    CHECK(t.solved == off.solved);
    CHECK(t.agree == t.solved);
    if (!other_cleanup()) CHECK(t.handed >= 10);
  }
}

TEST(lp_cleanup_pivot_floor_and_ratio_keep_the_optimum) {
  for (const bool ratio : {false, true}) {
    for (const double pivot : {0.0, 1e-9, 1e-5}) {
      for (const long long total : {0, 2}) {
        DualSimplex::CleanupRules r;
        r.total = total, r.pivot = pivot, r.ratio = ratio;
        const Tally t = run_family(r);
        CHECK(t.solved >= 100);
        CHECK(t.agree == t.solved);
        if (total == 0) CHECK(t.handed == 0 || std::getenv("MILP_LP_PRIMAL2") != nullptr);
      }
    }
  }
}
