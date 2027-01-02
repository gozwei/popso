// MILP_DUALS_BASIS (T-1387): the duals of an LP recovered from the basis of its presolved LP. Every answer is checked
// against the LP as read (lp_duals_check.hpp), on random LPs with a known optimum and every kind of bound.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "lp_duals_check.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::check_lp_duals;
using milp_test::LpDualsCheck;
using milp_test::ScopedEnv;

namespace {

struct KnownLp {
  Model model;
  std::vector<double> x, y;  // an optimal point and optimal row duals, in the model's sense
};

enum class Kind { Bounded, Unbounded, Infeasible };

// An LP made around a point x and row duals y that prove it optimal: c = A^T y + d, with y and d of the sign that the
// side or bound at x allows and often 0 (degenerate). Columns: free, one-sided, boxed, fixed, empty. Rows: equations,
// one-sided, ranged, free, empty, singletons, doubletons, multiples of another row. All data are small integers and
// quarters: x and y hold exactly.
KnownLp known_lp(std::mt19937& rng, Index n, Index m, Kind kind) {
  KnownLp k;
  ModelBuilder b;
  const auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  std::vector<double> d(static_cast<size_t>(n));
  std::vector<char> empty(static_cast<size_t>(n));
  k.x.resize(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) {
    const double x = k.x[j] = pick(-4, 4);
    double lo = x, hi = x;  // where x is: at the lower bound (0), at the upper one (1), between them (2)
    const int at = pick(0, 2);
    const double mult = rng() % 3 == 0 ? 0.0 : pick(1, 5);
    empty[j] = rng() % 12 == 0;
    switch (pick(0, 5)) {
      case 0: lo = -kInf, hi = kInf, d[j] = 0.0; break;               // free
      case 1: lo = at == 0 ? x : x - pick(1, 4), hi = kInf, d[j] = at == 0 ? mult : 0.0; break;
      case 2: lo = -kInf, hi = at == 1 ? x : x + pick(1, 4), d[j] = at == 1 ? -mult : 0.0; break;
      case 3: d[j] = pick(-3, 3); break;                              // fixed
      default:                                                        // boxed
        if (at != 0) lo = x - pick(1, 4);
        if (at != 1) hi = x + pick(1, 4);
        d[j] = at == 0 ? mult : at == 1 ? -mult : 0.0;
    }
    b.add_col("x" + std::to_string(j), 0.0, lo, hi, VarType::Continuous);
  }
  std::vector<std::vector<double>> rows;
  for (Index i = 0; i < m; ++i) {
    std::vector<double> a(static_cast<size_t>(n), 0.0);
    const int shape = pick(0, 9);
    if (shape == 0) {  // empty
    } else if (shape == 1) {
      a[rng() % n] = pick(1, 3);
    } else if (shape == 2) {
      a[rng() % n] = 1.0;
      a[rng() % n] = pick(1, 8) / 4.0;
    } else if (shape == 3 && !rows.empty()) {
      a = rows[rng() % rows.size()];
      for (double& v : a) v *= -2.0;
    } else {
      for (int t = 0; t < 5; ++t) a[rng() % n] = pick(-4, 4);
    }
    double act = 0.0;
    for (Index j = 0; j < n; ++j) {
      if (empty[j]) a[j] = 0.0;
      act += a[j] * k.x[j];
    }
    double lo = act, hi = act, y = 0.0;
    const double mult = rng() % 3 == 0 ? 0.0 : pick(1, 4);
    switch (pick(0, 6)) {
      case 0: y = rng() % 2 ? mult : -mult; break;           // equation
      case 1: hi = kInf, y = mult; break;                    // at the lower side
      case 2: lo = -kInf, y = -mult; break;                  // at the upper side
      case 3: hi = act + pick(1, 3), y = mult; break;        // ranged, at one side
      case 4: lo = act - pick(1, 3), y = -mult; break;
      case 5: lo = act - pick(0, 2), hi = act + pick(1, 3); break;
      default: lo = -kInf, hi = kInf;                        // free
    }
    const Index r = b.add_row("r" + std::to_string(i), lo, hi);
    for (Index j = 0; j < n; ++j) {
      if (a[j] != 0.0) b.add_coef(r, j, a[j]);
      d[j] += y * a[j];  // the cost so far
    }
    rows.push_back(a);
    k.y.push_back(y);
  }
  if (kind == Kind::Unbounded) {  // a column that improves without end: in one row, towards its infinite side
    const Index j = b.add_col("ray", 0.0, 0.0, kInf, VarType::Continuous);
    const Index r = b.add_row("ray_row", 0.0, kInf);
    b.add_coef(r, j, 1.0);
    d.push_back(-1.0);
  } else if (kind == Kind::Infeasible) {  // two columns of [0, 1] with a sum of 3
    const Index r = b.add_row("no_row", 3.0, kInf);
    for (int t = 0; t < 2; ++t) {
      b.add_coef(r, b.add_col("no" + std::to_string(t), 0.0, 0.0, 1.0, VarType::Continuous), 1.0);
      d.push_back(1.0);
    }
  }
  k.model = b.build();
  k.model.obj = d;
  k.model.obj_offset = pick(-3, 3);
  if (rng() % 2 == 0) {  // the same LP as a maximization
    k.model.sense = ObjSense::Maximize;
    for (double& c : k.model.obj) c = -c;
    for (double& v : k.y) v = -v;
  }
  return k;
}

SolverParams dual_params(bool presolve) {
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = 1;
  sp.duals = 1;
  sp.presolve = presolve;
  return sp;
}

// The relaxation of a facility location problem: n demands met from n / 2 sites, x_ij <= y_j. Most rows are met with
// equality at 0 on both sides: degenerate, with a basis that the point alone does not tell.
Model facility(std::mt19937& rng, Index n) {
  const Index sites = n / 2;
  const auto cost = [&](double least) { return least + static_cast<double>(rng() % 100); };
  ModelBuilder b;
  std::vector<Index> open, demand;
  for (Index j = 0; j < sites; ++j) {
    open.push_back(b.add_col("y" + std::to_string(j), cost(5.0), 0.0, 1.0, VarType::Continuous));
  }
  for (Index i = 0; i < n; ++i) demand.push_back(b.add_row("d" + std::to_string(i), 1.0, 1.0));
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < sites; ++j) {
      const std::string name = std::to_string(i) + "_" + std::to_string(j);
      const Index x = b.add_col("x" + name, cost(1.0), 0.0, kInf, VarType::Continuous);
      const Index r = b.add_row("l" + name, -kInf, 0.0);
      b.add_coef(demand[i], x, 1.0);
      b.add_coef(r, x, 1.0);
      b.add_coef(r, open[j], -1.0);
    }
  }
  return b.build();
}

}  // namespace

TEST(lp_duals_check_takes_the_right_and_refuses_the_wrong) {
  // The check itself: the pairs that the LPs were made from pass exactly, and a point or duals moved by 1e-4 do not.
  std::mt19937 rng(1387);
  int moved_x = 0, moved_y = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const KnownLp k = known_lp(rng, 4 + static_cast<Index>(rng() % 9), 3 + static_cast<Index>(rng() % 8), Kind::Bounded);
    const LpDualsCheck c = check_lp_duals(k.model, k.x, k.y);
    CHECK(c.ok(0.0));
    CHECK(!check_lp_duals(k.model, {}, k.y).ok());
    CHECK(!check_lp_duals(k.model, k.x, std::vector<double>(k.y.size() + 1, 0.0)).ok());
    // A column moved past its bound, or within them at a cost: primal or gap.
    for (Index j = 0; j < k.model.num_cols(); ++j) {
      std::vector<double> x = k.x;
      x[j] += 0.01;
      const bool past = x[j] > k.model.col_ub[j];
      if (!past && k.model.obj[j] == 0.0) continue;
      CHECK(!check_lp_duals(k.model, x, k.y).ok());
      ++moved_x;
    }
    // A row's dual moved: a reduced cost against an infinite bound, or a dual objective that is not the primal's. A row
    // whose side is met by every column's own active bound may take another dual, so only a clear case is asked for: a
    // free row must have none.
    for (Index i = 0; i < k.model.num_rows(); ++i) {
      if (is_finite(k.model.row_lb[i]) || is_finite(k.model.row_ub[i])) continue;
      std::vector<double> y = k.y;
      y[i] = 0.01;
      CHECK(!check_lp_duals(k.model, k.x, y).ok());
      ++moved_y;
    }
  }
  CHECK(moved_x > 500);
  CHECK(moved_y > 50);
}

TEST(lp_duals_basis_random) {
  // Presolve on, the switch off and on: the known optimum, and duals that the check takes. The recovery starts from the
  // presolved LP's basis in every LP with the switch, in none without.
  std::mt19937 rng(20261231);
  int optimal = 0, started = 0;
  long long iterations[2] = {0, 0};
  for (int trial = 0; trial < 400; ++trial) {
    const Kind kind = trial % 20 == 7 ? Kind::Unbounded : trial % 20 == 13 ? Kind::Infeasible : Kind::Bounded;
    const Index n = 3 + static_cast<Index>(rng() % 28), m = 2 + static_cast<Index>(rng() % 24);
    const KnownLp k = known_lp(rng, n, m, kind);
    Status status[2] = {};
    for (int on = 0; on < 2; ++on) {
      ScopedEnv env("MILP_DUALS_BASIS", on ? "1" : "0");
      const SolveResult r = solve(k.model, dual_params(true));
      status[on] = r.status;
      if (kind != Kind::Bounded) {
        CHECK(!r.has_duals);
        CHECK(r.status == Status::InfeasibleOrUnbounded ||
              r.status == (kind == Kind::Unbounded ? Status::Unbounded : Status::Infeasible));
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      const double best = k.model.objective_value(k.x);
      CHECK_NEAR(r.objective, best, 1e-9 * std::max(1.0, std::abs(best)));
      REQUIRE(r.has_duals);
      const LpDualsCheck c = check_lp_duals(k.model, r.x, r.row_dual);
      CHECK(c.ok(1e-9));
      if (!c.ok(1e-9)) {
        std::printf("  trial %d switch %d: primal %.3g dual %.3g gap %.3g\n", trial, on, c.primal, c.dual, c.gap);
      }
      CHECK(r.stats.dual_from_basis == (on == 1));
      iterations[on] += r.stats.dual_iterations;
      optimal += on, started += r.stats.dual_from_basis;
    }
    CHECK(status[0] == status[1]);
  }
  CHECK(optimal == 360);
  CHECK(started == 360);
  CHECK(iterations[1] <= iterations[0]);
}

TEST(lp_duals_basis_without_presolve) {
  // No presolve: the root LP's basis is the LP's own, and the recovery has nothing left to do.
  std::mt19937 rng(77);
  ScopedEnv env("MILP_DUALS_BASIS", "1");
  for (int trial = 0; trial < 60; ++trial) {
    const KnownLp k = known_lp(rng, 12, 10, Kind::Bounded);
    const SolveResult r = solve(k.model, dual_params(false));
    REQUIRE(r.status == Status::Optimal && r.has_duals);
    CHECK(check_lp_duals(k.model, r.x, r.row_dual).ok(1e-9));
    CHECK(r.stats.dual_from_basis);
    CHECK_EQ(r.stats.dual_iterations, 0);
  }
}

TEST(postsolved_basis_is_square) {
  // postsolve_basis: as many basics as rows, whatever presolve did. A substituted column whose row stayed in the reduced
  // LP, with the column's bounds as its sides, is basic only if that row's logical is.
  std::mt19937 rng(4242);
  int reduced = 0, removed_all = 0, substituted = 0, row_stayed = 0, at_bound = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const KnownLp k = known_lp(rng, 5 + static_cast<Index>(rng() % 26), 4 + static_cast<Index>(rng() % 20), Kind::Bounded);
    MipProblem p;
    REQUIRE(MipProblem::from_model(k.model, &p));
    Presolver pre;
    REQUIRE(pre.run(p, PresolveOptions(), Logger(0)) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    Basis b;
    b.status.assign(static_cast<size_t>(q.num_cols() + q.num_rows()), VarStatus::Basic);
    if (q.num_cols() > 0) {
      DualSimplex lp;
      lp.load(q.A, q.cost, q.col_lb, q.col_ub, q.row_lb, q.row_ub);
      REQUIRE(lp.solve(LpOptions()) == LpStatus::Optimal);
      b = lp.get_basis();
      ++reduced;
    } else {
      ++removed_all;
    }
    const Basis mapped = postsolve_basis(p, pre, b);
    REQUIRE(mapped.status.size() == static_cast<size_t>(p.num_cols() + p.num_rows()));
    CHECK_EQ(std::count(mapped.status.begin(), mapped.status.end(), VarStatus::Basic),
             static_cast<std::ptrdiff_t>(p.num_rows()));
    for (const Presolver::Step& s : pre.steps()) {
      if (s.row < 0) continue;
      ++substituted;
      if (std::find(pre.row_map().begin(), pre.row_map().end(), s.row) == pre.row_map().end()) continue;
      ++row_stayed;
      at_bound += mapped.status[s.col] != VarStatus::Basic;
    }
    // A basis that is not the reduced LP's gives none.
    Basis wrong = b;
    wrong.status.push_back(VarStatus::Basic);
    CHECK(postsolve_basis(p, pre, wrong).empty());
  }
  CHECK(reduced > 100);
  CHECK(removed_all > 0);
  CHECK(substituted > 100);
  CHECK(row_stayed > 20);
  CHECK(at_bound > 10);
}

TEST(lp_duals_basis_saves_the_second_solve) {
  // A degenerate LP on which the recovery without the basis costs about what the solve does.
  std::mt19937 rng(5);
  long long solve_it = 0, off = 0, on = 0;
  for (int trial = 0; trial < 3; ++trial) {
    const Model md = facility(rng, 40);
    double objective[2] = {};
    for (int k = 0; k < 2; ++k) {
      ScopedEnv env("MILP_DUALS_BASIS", k ? "1" : "0");
      const SolveResult r = solve(md, dual_params(true));
      REQUIRE(r.status == Status::Optimal && r.has_duals);
      CHECK(check_lp_duals(md, r.x, r.row_dual).ok());
      objective[k] = r.objective;
      (k ? on : off) += r.stats.dual_iterations;
      if (k) solve_it += r.stats.lp_iterations;
    }
    CHECK_NEAR(objective[1], objective[0], 1e-9 * std::abs(objective[0]));
  }
  std::printf("  solve %lld iterations; recovery %lld without the basis, %lld with it\n", solve_it, off, on);
  CHECK(2 * off >= solve_it);
  CHECK(5 * on <= off);
}
