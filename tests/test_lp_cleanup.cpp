// Tests for primal_loop's rules in the clean-up after the perturbation's removal (DualSimplex::CleanupRules, T-0512):
// the hand-over to primal2_loop after a number of zero steps in all, the pivot floor relative to the entering
// column's largest entry, and the ratio test's first pass without a negative limit. None may change an LP's optimum.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"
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

namespace {

struct Primal2RootGuard {
  explicit Primal2RootGuard(int mode) { DualSimplex::set_primal2_root(mode); }
  ~Primal2RootGuard() { DualSimplex::set_primal2_root(-1); }
};

struct Primal2RestartGuard {
  explicit Primal2RestartGuard(int mode) { DualSimplex::set_primal2_restart(mode); }
  ~Primal2RestartGuard() { DualSimplex::set_primal2_restart(-1); }
};

struct RootTally {
  int solved = 0;
  long long all = 0, first_loop = 0, root = 0;  // clean-ups: all, primal_loop's, those counted as the first root LP's
  long long restart = 0, restart_pivots = 0;    // those counted as a restarted root's first LP's, and their pivots
  std::vector<double> obj;
};

// The LPs with MILP_LP_PRIMAL2_ROOT at `mode` and MILP_LP_PRIMAL2_RESTART at `restart_mode`, marked as the first root's
// (`marked`) or as a restarted root's (`restart_marked`).
RootTally run_marked(int mode, bool marked, int restart_mode = 0, bool restart_marked = false) {
  const Primal2RootGuard guard(mode);
  const Primal2RestartGuard restart_guard(restart_mode);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  RootTally t;
  std::mt19937 rng(1133);
  for (int k = 0; k < 120; ++k) {
    const Lp lp = degenerate_lp(rng, 8 + rng() % 20, 30 + rng() % 120, k % 2 == 1);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    LpOptions o;
    o.first_root = marked;
    o.restart_root = restart_marked;
    const bool ok = s.solve(o) == LpStatus::Optimal;
    t.solved += ok;
    t.obj.push_back(ok ? s.objective() : kInf);
  }
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  t.all = c1.cleanup_all - c0.cleanup_all;
  t.first_loop = c1.cleanups - c0.cleanups;
  t.root = c1.cleanup_root - c0.cleanup_root;
  t.restart = c1.cleanup_restart - c0.cleanup_restart;
  t.restart_pivots = c1.cleanup_restart_iterations - c0.cleanup_restart_iterations;
  return t;
}

}  // namespace

// MILP_LP_PRIMAL2_ROOT (T-1133): the clean-ups of a marked solve are primal2_loop's, with the switch only; those of an
// unmarked one never. The optimum is the same.
TEST(lp_primal2_root_takes_the_marked_solve_only) {
  const RootTally off = run_marked(0, true), unmarked = run_marked(1, false), on = run_marked(1, true);
  std::printf("  clean-ups (all / primal_loop / first root LP): off %lld / %lld / %lld, unmarked %lld / %lld / %lld, on %lld / %lld /"
              " %lld\n", off.all, off.first_loop, off.root, unmarked.all, unmarked.first_loop, unmarked.root, on.all, on.first_loop,
              on.root);
  CHECK(off.root == 0);
  CHECK(unmarked.root == 0);
  CHECK(unmarked.all == off.all);
  CHECK(unmarked.first_loop == off.first_loop);
  CHECK(unmarked.obj == off.obj);
  CHECK(on.first_loop == 0);
  CHECK(on.root == on.all);
  if (!other_cleanup()) {
    CHECK(off.first_loop >= 10);
    CHECK(on.root >= 10);
  }
  CHECK(off.solved == 120);
  CHECK(on.solved == 120);
  for (size_t k = 0; k < off.obj.size(); ++k) CHECK_NEAR(on.obj[k], off.obj[k], 1e-6 * (1.0 + std::abs(off.obj[k])));
}

// The root cut loop marks its initial solve when it is the main search's first (CutLoopOptions::first_root), and none
// of its re-solves: with cut rounds the count is the one without.
TEST(lp_primal2_root_marks_the_cut_loops_initial_solve_only) {
  const Primal2RootGuard guard(1);
  long long root[2][2] = {}, all[2][2] = {};
  int cut_rounds = 0;
  for (const bool first : {false, true}) {
    for (const bool rounds : {false, true}) {
      std::mt19937 rng(1133);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      for (int k = 0; k < 120; ++k) {
        const Lp lp = degenerate_lp(rng, 8 + rng() % 20, 30 + rng() % 120, k % 2 == 1);
        MipProblem p;
        p.A = lp.A, p.cost = lp.c, p.col_lb = lp.cl, p.col_ub = lp.cu, p.row_lb = lp.rl, p.row_ub = lp.ru;
        p.is_int.assign(static_cast<size_t>(lp.n), 1);
        DualSimplex s;
        s.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
        CutLoopOptions o;
        o.first_root = first;
        o.max_rounds = rounds ? 5 : 0;
        if (!rounds) o.max_rounds_cheap = 0;
        const CutLoopStats st = cut_loop(p, s, o, Logger(0), Timer(), kInf);
        if (first) cut_rounds += st.rounds;
      }
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      root[first][rounds] = c1.cleanup_root - c0.cleanup_root;
      all[first][rounds] = c1.cleanup_all - c0.cleanup_all;
    }
  }
  std::printf("  first root: %lld of %lld clean-ups without cut rounds, %lld of %lld with %d; another loop: %lld and %lld\n",
              root[1][0], all[1][0], root[1][1], all[1][1], cut_rounds, root[0][0], root[0][1]);
  CHECK(root[0][0] == 0);
  CHECK(root[0][1] == 0);
  CHECK(root[1][0] == all[1][0]);
  CHECK(root[1][1] == root[1][0]);
  CHECK(cut_rounds > 0);
  if (!other_cleanup()) CHECK(root[1][0] >= 5);
}

// MILP_LP_PRIMAL2_RESTART (T-1251): the same for a solve marked as a restarted root's. Neither switch acts on the other's
// mark, and a marked solve without its switch is the unmarked one.
TEST(lp_primal2_restart_takes_the_marked_solve_only) {
  const RootTally plain = run_marked(0, false), off = run_marked(0, false, 0, true), unmarked = run_marked(0, false, 1);
  const RootTally first = run_marked(0, true, 1), root_switch = run_marked(1, false, 0, true), on = run_marked(0, false, 1, true);
  std::printf("  clean-ups (all / primal_loop / restarted root's): off %lld / %lld / %lld, on %lld / %lld / %lld (%lld pivots)\n",
              off.all, off.first_loop, off.restart, on.all, on.first_loop, on.restart, on.restart_pivots);
  for (const RootTally* t : {&off, &unmarked, &first, &root_switch}) {
    CHECK(t->restart == 0);
    CHECK(t->root == 0);
    CHECK(t->all == plain.all);
    CHECK(t->first_loop == plain.first_loop);
    CHECK(t->obj == plain.obj);
  }
  CHECK(on.root == 0);
  CHECK(on.first_loop == 0);
  CHECK(on.restart == on.all);
  if (!other_cleanup()) {
    CHECK(off.first_loop >= 10);
    CHECK(on.restart >= 10);
    CHECK(on.restart_pivots > 0);
  }
  CHECK(plain.solved == 120);
  CHECK(on.solved == 120);
  for (size_t k = 0; k < plain.obj.size(); ++k) {
    CHECK_NEAR(on.obj[k], plain.obj[k], 1e-6 * (1.0 + std::abs(plain.obj[k])));
  }
  // With nothing set the switch is on (T-1256).
  if (std::getenv("MILP_LP_PRIMAL2_RESTART") == nullptr) {
    const RootTally unset = run_marked(0, false, -1, true);
    CHECK(unset.first_loop == 0);
    CHECK(unset.restart == on.restart);
    CHECK(unset.restart_pivots == on.restart_pivots);
    CHECK(unset.obj == on.obj);
  }
}

// A restarted root's cut loop (CutLoopOptions::restart_root) marks its initial solve and none of its re-solves.
TEST(lp_primal2_restart_marks_the_cut_loops_initial_solve_only) {
  const Primal2RootGuard root_guard(0);
  const Primal2RestartGuard guard(1);
  long long restart[2][2] = {}, all[2][2] = {};
  int cut_rounds = 0;
  for (const bool marked : {false, true}) {
    for (const bool rounds : {false, true}) {
      std::mt19937 rng(1133);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      for (int k = 0; k < 120; ++k) {
        const Lp lp = degenerate_lp(rng, 8 + rng() % 20, 30 + rng() % 120, k % 2 == 1);
        MipProblem p;
        p.A = lp.A, p.cost = lp.c, p.col_lb = lp.cl, p.col_ub = lp.cu, p.row_lb = lp.rl, p.row_ub = lp.ru;
        p.is_int.assign(static_cast<size_t>(lp.n), 1);
        DualSimplex s;
        s.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
        CutLoopOptions o;
        o.restart_root = marked;
        o.max_rounds = rounds ? 5 : 0;
        if (!rounds) o.max_rounds_cheap = 0;
        const CutLoopStats st = cut_loop(p, s, o, Logger(0), Timer(), kInf);
        if (marked) cut_rounds += st.rounds;
      }
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      restart[marked][rounds] = c1.cleanup_restart - c0.cleanup_restart;
      all[marked][rounds] = c1.cleanup_all - c0.cleanup_all;
      CHECK(c1.cleanup_root == c0.cleanup_root);
    }
  }
  std::printf("  restarted root: %lld of %lld clean-ups without cut rounds, %lld of %lld with %d; another loop: %lld and %lld\n",
              restart[1][0], all[1][0], restart[1][1], all[1][1], cut_rounds, restart[0][0], restart[0][1]);
  CHECK(restart[0][0] == 0);
  CHECK(restart[0][1] == 0);
  CHECK(restart[1][0] == all[1][0]);
  CHECK(restart[1][1] == restart[1][0]);
  CHECK(cut_rounds > 0);
  if (!other_cleanup()) CHECK(restart[1][0] >= 5);
}

namespace {

struct RootPertGuard {
  explicit RootPertGuard(const DualSimplex::RootPertRule& r) : old(DualSimplex::set_root_pert_rule(r)) {}
  ~RootPertGuard() { DualSimplex::set_root_pert_rule(old); }
  DualSimplex::RootPertRule old;
};

struct PertTally {
  int solved = 0;
  long long acted = 0;
  std::vector<double> obj;
  std::vector<long long> iters;
};

PertTally run_pert(int mode, long long min_nnz, Index max_row, bool marked) {
  const RootPertGuard guard({mode, min_nnz, max_row});
  const long long c0 = DualSimplex::check_counts().root_pert;
  PertTally t;
  std::mt19937 rng(1140);
  for (int k = 0; k < 60; ++k) {
    const Lp lp = degenerate_lp(rng, 8 + rng() % 20, 30 + rng() % 120, k % 2 == 1);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    LpOptions o;
    o.first_root = marked;
    const bool ok = s.solve(o) == LpStatus::Optimal;
    t.solved += ok;
    t.obj.push_back(ok ? s.objective() : kInf);
    t.iters.push_back(s.iterations());
  }
  t.acted = DualSimplex::check_counts().root_pert - c0;
  return t;
}

}  // namespace

// MILP_LP_PERT_NNZ_ROOT (T-1140): the weighted perturbation acts on a marked solve of a large LP with short rows, with
// the switch only; elsewhere the solve is the one without it. The optimum is the same.
TEST(lp_pert_nnz_root_acts_by_shape_and_mark) {
  {
    const RootPertGuard guard(DualSimplex::RootPertRule{});
    CHECK(DualSimplex::root_pert_shape(350000, 1500));
    CHECK(!DualSimplex::root_pert_shape(349999, 1500));
    CHECK(!DualSimplex::root_pert_shape(350000, 1501));
  }
  const Index any = 1 << 30;
  const PertTally off = run_pert(0, 0, any, true), on = run_pert(1, 0, any, true);
  std::printf("  acted: off %lld, on %lld of 60\n", off.acted, on.acted);
  CHECK(off.acted == 0);
  CHECK(on.acted == 60);
  CHECK(off.solved == 60);
  CHECK(on.solved == 60);
  for (size_t k = 0; k < off.obj.size(); ++k) CHECK_NEAR(on.obj[k], off.obj[k], 1e-6 * (1.0 + std::abs(off.obj[k])));
  if (!std::getenv("MILP_LP_PERT_NNZ")) CHECK(on.iters != off.iters);  // the weights change paths
  const PertTally unmarked = run_pert(1, 0, any, false), few = run_pert(1, 1000000, any, true), wide = run_pert(1, 0, 1, true);
  for (const PertTally* t : {&unmarked, &few, &wide}) {
    CHECK(t->acted == 0);
    CHECK(t->obj == off.obj);
    CHECK(t->iters == off.iters);
  }
}
