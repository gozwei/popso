// Tests for the primal heuristics: Feasibility Jump, 1-opt, local branching,
// mutation and propagating dives. Every reported point must be feasible; FJ
// must be reproducible.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <thread>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/diving.hpp"
#include "milp/heuristics/fj.hpp"
#include "milp/heuristics/lattice.hpp"
#include "milp/heuristics/lmip.hpp"
#include "milp/heuristics/localsearch.hpp"
#include "milp/heuristics/rounding.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedEnv;

namespace {

MipProblem make_problem(const Model& m) {
  MipProblem p;
  bool ok = MipProblem::from_model(m, &p);
  REQUIRE(ok);
  return p;
}

// Random set cover: min c^T x, each row covered by >= 1 of its columns.
MipProblem set_cover(unsigned seed, int rows, int cols) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  for (int j = 0; j < cols; ++j) b.add_col("x" + std::to_string(j), 1.0 + rng() % 20, 0, 1, VarType::Binary);
  for (int i = 0; i < rows; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), 1.0, kInf);
    for (int t = 0; t < 4; ++t) b.add_coef(r, static_cast<Index>(rng() % cols), 1.0);
  }
  return make_problem(b.build());
}

// Random mixed problem: general integers, binaries and bounded continuous
// variables with equality, ranged and one-sided rows. Feasible by construction
// (rows are built around a random point).
MipProblem mixed(unsigned seed) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  const int n = 12 + static_cast<int>(rng() % 10);
  std::vector<double> x0(n);
  for (int j = 0; j < n; ++j) {
    const int kind = static_cast<int>(rng() % 3);
    const double c = static_cast<double>(static_cast<int>(rng() % 21) - 10);
    if (kind == 0) b.add_col("b" + std::to_string(j), c, 0, 1, VarType::Binary), x0[j] = rng() % 2;
    else if (kind == 1) b.add_col("i" + std::to_string(j), c, -3, 5, VarType::Integer), x0[j] = -3.0 + rng() % 9;
    else b.add_col("c" + std::to_string(j), c, 0, 4), x0[j] = (rng() % 400) / 100.0;
  }
  const int m = 6 + static_cast<int>(rng() % 6);
  for (int i = 0; i < m; ++i) {
    std::vector<std::pair<Index, double>> terms;
    double act = 0.0;
    for (int t = 0; t < 4; ++t) {
      const Index j = static_cast<Index>(rng() % n);
      const double a = static_cast<double>(static_cast<int>(rng() % 11) - 5);
      if (a == 0.0) continue;
      terms.emplace_back(j, a);
      act += a * x0[j];
    }
    const int type = static_cast<int>(rng() % 3);
    const double lo = type == 1 ? -kInf : act - (type == 2 ? 0.0 : rng() % 3);
    const double up = type == 0 ? kInf : act + (type == 2 ? 0.0 : rng() % 3);
    const Index r = b.add_row("r" + std::to_string(i), lo, up);
    for (auto& [j, a] : terms) b.add_coef(r, j, a);
  }
  return make_problem(b.build());
}

}  // namespace

// ZI rounding shifts within row slacks where both lock directions are blocked for simple rounding:
// 0.5 <= x1 + x2 <= 1.5, x in {0, 1}^2, LP point (0.25, 0.25).
TEST(zi_rounding_uses_row_slack) {
  ModelBuilder b;
  b.add_col("x1", 1.0, 0, 1, VarType::Binary);
  b.add_col("x2", 1.0, 0, 1, VarType::Binary);
  const Index r = b.add_row("r", 0.5, 1.5);
  b.add_coef(r, 0, 1.0);
  b.add_coef(r, 1, 1.0);
  const MipProblem p = make_problem(b.build());
  const double x[2] = {0.25, 0.25};
  std::vector<double> out;
  CHECK(!SimpleRounding(p).run(x, out));
  long long work = 0;
  CHECK(ZiRounding(p).run(x, out, &work));
  CHECK(out[0] + out[1] == 1.0);
  CHECK(work > 0);
  // An equation leaves no slack: (0.5, 0.5) on x1 + x2 = 1 stays fractional.
  ModelBuilder e;
  e.add_col("x1", 1.0, 0, 1, VarType::Binary);
  e.add_col("x2", 1.0, 0, 1, VarType::Binary);
  const Index q = e.add_row("q", 1.0, 1.0);
  e.add_coef(q, 0, 1.0);
  e.add_coef(q, 1, 1.0);
  const MipProblem pe = make_problem(e.build());
  const double y[2] = {0.5, 0.5};
  CHECK(!ZiRounding(pe).run(y, out));
}

// Every point ZI rounding returns is feasible (random mixed problems, random LP-like points inside the
// bounds: only the feasible ones count).
TEST(zi_rounding_points_feasible) {
  int found = 0;
  for (unsigned seed = 1; seed <= 200; ++seed) {
    const MipProblem p = mixed(seed);
    std::mt19937 rng(seed * 7u);
    std::vector<double> x(p.num_cols());
    for (Index j = 0; j < p.num_cols(); ++j) {
      const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
      x[j] = p.col_lb[j] + u * (p.col_ub[j] - p.col_lb[j]);
    }
    std::vector<double> out;
    if (!ZiRounding(p).run(x.data(), out)) continue;
    ++found;
    CHECK(p.max_violation(out) <= 1e-6);
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.is_int[j]) CHECK(out[j] == std::round(out[j]));
    }
  }
  CHECK(found > 0);
}

TEST(fj_set_cover_feasible_and_improving) {
  for (unsigned seed = 1; seed <= 20; ++seed) {
    MipProblem p = set_cover(seed, 60, 40);
    FjLimits lim;
    lim.effort = 2000000;
    lim.seed = seed;
    double last = kInf;
    int sols = 0;
    bool ok = feasibility_jump(p, lim, [&](const std::vector<double>& x, double obj) {
      CHECK(p.max_violation(x) <= 1e-6);
      CHECK(obj < last);
      CHECK_NEAR(obj, p.objective(x) - p.offset, 1e-9);
      last = obj;
      ++sols;
    });
    CHECK(ok);
    CHECK(sols >= 1);
  }
}

TEST(fj_mixed_feasible) {
  int found = 0;
  for (unsigned seed = 1; seed <= 60; ++seed) {
    MipProblem p = mixed(seed);
    FjLimits lim;
    lim.effort = 1000000;
    lim.seed = seed;
    found += feasibility_jump(p, lim, [&](const std::vector<double>& x, double) {
      CHECK(p.max_violation(x) <= 1e-6);
    });
  }
  CHECK(found >= 40);  // all are feasible; FJ is incomplete but should find most
}

TEST(fj_deterministic) {
  MipProblem p = set_cover(7, 200, 120);
  auto run = [&](std::vector<double>& objs) {
    FjLimits lim;
    lim.effort = 3000000;
    lim.seed = 3;
    FjStats st;
    feasibility_jump(p, lim, [&](const std::vector<double>&, double obj) { objs.push_back(obj); }, &st);
    objs.push_back(static_cast<double>(st.moves));
  };
  std::vector<double> a, b;
  run(a);
  run(b);
  CHECK(a == b);
}

TEST(fj_infeasible_terminates) {
  // x + y >= 3 with binaries: infeasible; FJ must stop on its budget.
  ModelBuilder b;
  b.add_col("x", 1, 0, 1, VarType::Binary);
  b.add_col("y", 1, 0, 1, VarType::Binary);
  const Index r = b.add_row("r", 3, kInf);
  b.add_coef(r, 0, 1);
  b.add_coef(r, 1, 1);
  MipProblem p = make_problem(b.build());
  FjLimits lim;
  lim.effort = 100000;
  CHECK(!feasibility_jump(p, lim, [](const std::vector<double>&, double) {}));
}

TEST(one_opt_keeps_feasibility) {
  for (unsigned seed = 1; seed <= 20; ++seed) {
    MipProblem p = set_cover(seed, 30, 30);
    std::vector<double> x(p.num_cols(), 1.0);  // all-ones covers everything
    REQUIRE(p.max_violation(x) <= 1e-9);
    const double before = p.objective(x);
    CHECK(one_opt(p, x));
    CHECK(p.max_violation(x) <= 1e-9);
    CHECK(p.objective(x) < before);
  }
  for (unsigned seed = 1; seed <= 60; ++seed) {
    MipProblem p = mixed(seed);
    FjLimits lim;
    lim.effort = 1000000;
    std::vector<double> x;
    feasibility_jump(p, lim, [&](const std::vector<double>& s, double) { x = s; });
    if (x.empty()) continue;
    const double before = p.objective(x);
    one_opt(p, x);
    CHECK(p.max_violation(x) <= 1e-6);
    CHECK(p.objective(x) <= before + 1e-9);
  }
}

TEST(local_branching_neighbourhood) {
  MipProblem p = set_cover(11, 40, 30);
  std::vector<double> inc(p.num_cols(), 1.0);
  SubMipLimits lim;
  lim.node_limit = 1000;
  std::vector<double> sol;
  REQUIRE(local_branching(p, inc, 5, p.objective(inc), lim, sol));
  CHECK(p.max_violation(sol) <= 1e-6);
  CHECK(p.objective(sol) < p.objective(inc));
  double dist = 0.0;
  for (Index j = 0; j < p.num_cols(); ++j) dist += std::abs(sol[j] - inc[j]);
  CHECK(dist <= 5.0 + 1e-6);
}

TEST(fj_row_of_fixed_columns_terminates) {
  // x fixed at 0 makes x + y >= 2 unsatisfiable (y <= 1): FJ must stop on its effort budget.
  ModelBuilder b;
  b.add_col("x", 1, 0, 0, VarType::Integer);
  b.add_col("y", 1, 0, 1, VarType::Binary);
  const Index r = b.add_row("r", 2, kInf);
  b.add_coef(r, 0, 1);
  b.add_coef(r, 1, 1);
  const Index r2 = b.add_row("only_fixed", 1, kInf);
  b.add_coef(r2, 0, 1);
  MipProblem p = make_problem(b.build());
  FjLimits lim;
  lim.effort = 100000;
  CHECK(!feasibility_jump(p, lim, [](const std::vector<double>&, double) {}));
}

TEST(mutation_neighbourhood) {
  MipProblem p = set_cover(13, 40, 30);
  std::vector<double> inc(p.num_cols(), 1.0);
  for (double frac : {0.3, 0.6}) {
    SubMipStats st;
    SubMipLimits lim;
    lim.node_limit = 1000;
    lim.stats = &st;
    std::vector<double> sol;
    REQUIRE(mutation(p, inc, frac, 5, p.objective(inc), lim, sol));
    CHECK(p.max_violation(sol) <= 1e-6);
    CHECK(p.objective(sol) < p.objective(inc));
    CHECK(st.solves == 1);
    CHECK(st.fixed == static_cast<Index>(frac * p.num_cols()));
  }
  // Nothing (or everything) to fix: rejected without a solve.
  SubMipStats st;
  SubMipLimits lim;
  lim.stats = &st;
  std::vector<double> sol;
  CHECK(!mutation(p, inc, 1.0, 5, kInf, lim, sol));
  CHECK(st.solves == 0);
}

TEST(graph_mutation_neighbourhood) {
  MipProblem p = set_cover(17, 40, 30);
  std::vector<double> inc(p.num_cols(), 1.0);
  SubMipStats st;
  SubMipLimits lim;
  lim.node_limit = 1000;
  lim.stats = &st;
  std::uint64_t fp = 0;
  lim.fingerprint = &fp;
  std::vector<double> sol;
  REQUIRE(graph_mutation(p, inc, 0.5, 7, p.objective(inc), lim, sol));
  CHECK(p.max_violation(sol) <= 1e-6);
  CHECK(p.objective(sol) < p.objective(inc));
  CHECK(st.solves == 1);
  CHECK(st.fixed == 15);
  // The same neighbourhood again (same seed): skipped by its fingerprint, without a solve.
  const std::vector<std::uint64_t> skip{fp};
  SubMipStats st2;
  lim.stats = &st2;
  lim.skip = &skip;
  CHECK(!graph_mutation(p, inc, 0.5, 7, p.objective(inc), lim, sol));
  CHECK(st2.solves == 0);
}

TEST(proximity_search_improves_by_target) {
  MipProblem p = set_cover(19, 40, 30);
  std::vector<double> inc(p.num_cols(), 1.0);
  SubMipLimits lim;
  lim.node_limit = 1000;
  lim.solution_limit = 1;
  std::vector<double> sol;
  const double target = p.objective(inc) - 5.0;
  REQUIRE(proximity(p, inc, target, lim, sol));
  CHECK(p.max_violation(sol) <= 1e-6);
  CHECK(p.objective(sol) <= target + 1e-6);
  // Facility location (12 binaries, continuous flows) from "all open, each customer at its cheapest
  // facility": the point must improve by the step; its flows are polished to the LP optimum for its
  // open facilities, so the objective is at most the one with the flows the sub-MIP chose.
  std::mt19937 rng(23);
  ModelBuilder b;
  const int nf = 12, nc = 6;
  std::vector<double> fixed_cost(nf), demand(nc), ship(nf * nc);
  for (int i = 0; i < nf; ++i) b.add_col("y" + std::to_string(i), fixed_cost[i] = 20.0 + rng() % 30, 0, 1, VarType::Binary);
  for (int i = 0; i < nf; ++i) {
    for (int k = 0; k < nc; ++k) b.add_col("x" + std::to_string(i) + "_" + std::to_string(k), ship[i * nc + k] = 1.0 + rng() % 9, 0, kInf);
  }
  for (int k = 0; k < nc; ++k) {
    demand[k] = 1.0 + rng() % 5;
    const Index r = b.add_row("d" + std::to_string(k), demand[k], demand[k]);
    for (int i = 0; i < nf; ++i) b.add_coef(r, nf + i * nc + k, 1.0);
  }
  for (int i = 0; i < nf; ++i) {
    for (int k = 0; k < nc; ++k) {
      const Index r = b.add_row("c" + std::to_string(i) + "_" + std::to_string(k), -kInf, 0.0);  // x_ik <= d_k y_i
      b.add_coef(r, nf + i * nc + k, 1.0);
      b.add_coef(r, i, -demand[k]);
    }
  }
  MipProblem q = make_problem(b.build());
  std::vector<double> start(q.num_cols(), 0.0);
  for (int i = 0; i < nf; ++i) start[i] = 1.0;
  for (int k = 0; k < nc; ++k) {
    int best = 0;
    for (int i = 1; i < nf; ++i) best = ship[i * nc + k] < ship[best * nc + k] ? i : best;
    start[nf + best * nc + k] = demand[k];
  }
  REQUIRE(q.max_violation(start) <= 1e-9);
  SubMipLimits pl;
  pl.node_limit = 1000;
  pl.solution_limit = 1;
  std::vector<double> better;
  const double t = q.objective(start) - 1.0;
  REQUIRE(proximity(q, start, t, pl, better));
  CHECK(q.max_violation(better) <= 1e-6);
  CHECK(q.objective(better) <= t + 1e-6);
  // Polished: every customer is served by its cheapest open facility.
  double flows = 0.0;
  for (int k = 0; k < nc; ++k) {
    double c = kInf;
    for (int i = 0; i < nf; ++i) {
      if (better[i] > 0.5) c = std::min(c, ship[i * nc + k]);
    }
    flows += c * demand[k];
  }
  double open = 0.0;
  for (int i = 0; i < nf; ++i) open += better[i] > 0.5 ? fixed_cost[i] : 0.0;
  CHECK(std::abs(q.objective(better) - (open + flows)) <= 1e-6);
}

TEST(sub_mip_solution_limit) {
  // Stops at its first incumbent: the point is feasible, and the sub-MIP did not finish, unless that
  // incumbent already meets the root LP bound (the root-gap stop ends the search optimal there).
  MipProblem p = set_cover(29, 60, 40);
  SubMipStats st, full_st;
  SubMipLimits lim;
  lim.node_limit = 100000;
  lim.solution_limit = 1;
  lim.stats = &st;
  std::vector<double> sol, opt;
  REQUIRE(solve_sub_mip(p, p.col_lb, p.col_ub, kInf, lim, sol));
  CHECK(p.max_violation(sol) <= 1e-6);
  SubMipLimits full = lim;
  full.solution_limit = 0;
  full.stats = &full_st;
  REQUIRE(solve_sub_mip(p, p.col_lb, p.col_ub, kInf, full, opt));
  CHECK(full_st.exhausted);
  CHECK(st.nodes <= full_st.nodes);
  if (st.exhausted) CHECK(std::abs(p.objective(sol) - p.objective(opt)) <= 1e-6);
}

TEST(propagating_dive_feasible_and_restores_bounds) {
  int found = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    MipProblem p = mixed(seed);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    SimpleRounding rounding(p);
    DomainPropagator prop(p);
    for (DiveRule rule : {DiveRule::Fractional, DiveRule::Coefficient, DiveRule::VectorLength}) {
      REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);  // a dive leaves the LP where it ended
      std::vector<double> sol;
      long long its = 0;
      if (dive(p, lp, rule, rounding, nullptr, DiveLimits{}, sol, &its, &prop)) {
        CHECK(p.max_violation(sol) <= 1e-6);
        ++found;
      }
      for (Index j = 0; j < p.num_cols(); ++j) {
        CHECK(lp.col_lower(j) == p.col_lb[j]);
        CHECK(lp.col_upper(j) == p.col_ub[j]);
      }
    }
  }
  CHECK(found >= 30);
}

TEST(repair_infeasible_point) {
  // All ones except the columns of row 0, which is then uncovered: repair frees
  // that row's neighbourhood and covers it again.
  for (unsigned seed = 1; seed <= 10; ++seed) {
    MipProblem p = set_cover(seed, 40, 30);
    const SparseMatrix rows = p.A.transpose();
    std::vector<double> x(p.num_cols(), 1.0);
    for (Index k = rows.begin(0); k < rows.end(0); ++k) x[rows.index[k]] = 0.0;
    REQUIRE(p.max_violation(x) > 1e-6);
    SubMipStats st;
    SubMipLimits lim;
    lim.node_limit = 1000;
    lim.stats = &st;
    std::vector<double> sol;
    REQUIRE(repair(p, x, kInf, lim, sol));
    CHECK(p.max_violation(sol) <= 1e-6);
    CHECK(st.solves == 1);
    CHECK(st.fixed > 0);
  }
}

TEST(rins_target_fixing) {
  MipProblem p = set_cover(19, 40, 30);
  std::vector<double> inc(p.num_cols(), 1.0), lp(p.num_cols(), 0.5);
  for (Index j = 0; j < 10; ++j) lp[j] = 1.0;  // agrees on 10 of 30 columns
  for (Index j = 10; j < p.num_cols(); ++j) lp[j] = 0.5 + 0.01 * static_cast<double>(j);  // closer later
  SubMipStats st;
  SubMipLimits lim;
  lim.node_limit = 1000;
  lim.stats = &st;
  lim.min_fixed_fraction = 0.0;
  std::vector<double> sol;
  rins(p, lp.data(), inc, p.objective(inc), lim, sol, 0.6);
  CHECK(st.solves == 1);
  CHECK(st.fixed == 18);  // 0.6 * 30: the 10 agreeing plus the 8 closest (columns 22..29)
}

// MILP_RINS_FIXSET (T-1109). Six general integers in [0, 10], x4 + x5 >= 8 and x0 + x1 + x2 + x3 >= need. The LP point
// has x4 and x5 fractional: RENS fixes x0..x3 and holds x4 in {3, 4}, x5 in {4, 5}; RINS with an incumbent that
// agrees on x0..x3 fixes the same four and leaves x4 and x5 in [0, 10].
namespace {

MipProblem fixset_model(double need) {
  ModelBuilder b;
  const double cost[6] = {1, 1, 1, 1, 1, 3};
  for (int j = 0; j < 6; ++j) b.add_col("x" + std::to_string(j), cost[j], 0, 10, VarType::Integer);
  const Index r = b.add_row("free", 8.0, kInf), s = b.add_row("fixed", need, kInf);
  for (int j = 0; j < 6; ++j) b.add_coef(j < 4 ? s : r, j, 1.0);
  return make_problem(b.build());
}

const std::vector<double> kFixsetLp = {1, 2, 3, 0, 3.5, 4.5};
const std::vector<double> kFixsetInc = {1, 2, 3, 0, 6, 6};
const std::vector<double> kFixsetCost = {4, 3, 2, 1, 0, 0};  // RENS's retries keep x0, then x1 fixed

// The root heuristics' RENS task with the object.
bool fixset_rens(RinsFixset& f, const MipProblem& p, double cutoff, std::vector<double>& sol) {
  SubMipStats ss;
  SubMipLimits lim;
  lim.stats = &ss;
  f.record(lim);
  const bool ok = rens(p, kFixsetLp.data(), cutoff, lim, sol, &kFixsetCost);
  f.finished(ok, ss);
  return ok;
}

struct FixsetRins {
  bool found = false;
  SubMipStats ss;
  FixedIntsCheck check;
  std::vector<double> sol;
};

// The RINS task of LNS round `round`.
FixsetRins fixset_rins(const RinsFixset& f, const MipProblem& p, const std::vector<double>& lp,
                       const std::vector<double>& inc, int round) {
  FixsetRins r;
  SubMipLimits lim;
  lim.stats = &r.ss;
  lim.min_fixed_fraction = 0.0;
  f.check(lim, round, r.check);
  r.found = rins(p, lp.data(), inc, p.objective(inc), lim, r.sol);
  return r;
}

}  // namespace

TEST(rins_fixset_skips_the_same_integers) {
  const MipProblem p = fixset_model(6);
  RinsFixset f(true);
  std::vector<double> sol;
  REQUIRE(fixset_rens(f, p, kInf, sol));
  CHECK(sol[4] == 4.0 && sol[5] == 4.0);  // the best with x4 in {3, 4}
  // Nothing to compare with before the batch has joined.
  FixsetRins r = fixset_rins(f, p, kFixsetLp, kFixsetInc, 0);
  CHECK(r.found && r.ss.solves == 1 && !r.check.compared);
  // The wider domains hold a better point: the skip is a bet, not a proof.
  CHECK(r.sol[4] == 8.0 && r.sol[5] == 0.0);
  REQUIRE(f.publish());
  r = fixset_rins(f, p, kFixsetLp, kFixsetInc, 0);
  CHECK(r.check.compared && r.check.matched);
  CHECK(!r.found && r.sol.empty());
  CHECK(r.ss.solves == 0 && r.ss.nodes == 0 && r.ss.lp_work == 0 && r.ss.lp_iterations == 0 && !r.ss.exhausted);
  // A later round's RINS is not compared.
  r = fixset_rins(f, p, kFixsetLp, kFixsetInc, 1);
  CHECK(r.found && r.ss.solves == 1 && !r.check.compared);
  // The mutation of the skipped round: the same slot (statistics of its own) and seed give the same sub-MIP.
  SubMipStats ms[2];
  std::vector<double> mx[2];
  for (int k = 0; k < 2; ++k) {
    if (k == 1) CHECK(fixset_rins(f, p, kFixsetLp, kFixsetInc, 0).check.matched);
    SubMipLimits lim;
    lim.stats = &ms[k];
    REQUIRE(mutation(p, kFixsetInc, 0.7, 7919u + 15485863u + 1u, p.objective(kFixsetInc), lim, mx[k]));
  }
  CHECK(ms[1].solves == 1 && ms[0].fixed == ms[1].fixed && ms[0].nodes == ms[1].nodes && mx[0] == mx[1]);
}

TEST(rins_fixset_other_integers_are_solved) {
  const MipProblem p = fixset_model(6);
  RinsFixset f(true);
  std::vector<double> sol;
  REQUIRE(fixset_rens(f, p, kInf, sol));
  REQUIRE(f.publish());
  // Four integers fixed as well, x0 at another value.
  std::vector<double> lp = kFixsetLp, inc = kFixsetInc;
  lp[0] = inc[0] = 2.0;
  FixsetRins r = fixset_rins(f, p, lp, inc, 0);
  CHECK(r.check.compared && !r.check.matched && r.found && r.ss.solves == 1 && r.ss.fixed == 4);
  // Four again: x4 for x3.
  lp = kFixsetLp, inc = kFixsetInc;
  inc[3] = 5.0, lp[4] = 6.0;
  r = fixset_rins(f, p, lp, inc, 0);
  CHECK(r.check.compared && !r.check.matched && r.ss.solves == 1 && r.ss.fixed == 4);
  // Signed zeros are equal; the set is by column.
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  lb[3] = ub[3] = -0.0;
  const FixedInts minus = fixed_ints(p, lb, ub);
  lb[3] = ub[3] = 0.0;
  CHECK(minus == fixed_ints(p, lb, ub));
  CHECK(minus == FixedInts({{3, 0.0}}));
}

TEST(rins_fixset_keeps_the_last_attempt) {
  // x0..x3 at the LP's values miss the row: the first attempt is infeasible, the retry with 70% of the four fixed
  // (x0, x1) finds a point.
  const MipProblem p = fixset_model(7);
  RinsFixset f(true);
  std::vector<double> sol;
  REQUIRE(fixset_rens(f, p, kInf, sol));
  REQUIRE(f.publish());
  const std::vector<double> inc = {1, 2, 4, 1, 6, 6};
  // An incumbent that agrees on x0..x2 as the first attempt did is another set, one that agrees on x0 and x1 the same.
  std::vector<double> lp = {1, 2, 4, 0, 3.5, 4.5};
  FixsetRins r = fixset_rins(f, p, lp, inc, 0);
  CHECK(r.check.compared && !r.check.matched && r.ss.solves == 1);
  r = fixset_rins(f, p, kFixsetLp, inc, 0);
  CHECK(r.check.compared && r.check.matched && r.ss.solves == 0);
}

TEST(rins_fixset_needs_a_finished_rens_with_a_point) {
  const MipProblem p = fixset_model(6);
  std::vector<double> sol;
  {
    // A set kept by an earlier RENS does not survive one that finds nothing (cutoff below every point) ...
    RinsFixset f(true);
    REQUIRE(fixset_rens(f, p, kInf, sol));
    CHECK(!fixset_rens(f, p, 0.0, sol));
    CHECK(!f.publish());
    CHECK(!fixset_rins(f, p, kFixsetLp, kFixsetInc, 0).check.compared);
  }
  {
    // ... nor a batch without a RENS, nor another call of the root heuristics (an object of its own).
    RinsFixset f(true), next(true);
    REQUIRE(fixset_rens(f, p, kInf, sol));
    CHECK(f.publish());
    CHECK(!next.publish());
    CHECK(!fixset_rins(next, p, kFixsetLp, kFixsetInc, 0).check.compared);
    CHECK(!f.publish());
    CHECK(!fixset_rins(f, p, kFixsetLp, kFixsetInc, 0).check.compared);
  }
  {
    // Off: nothing is recorded or compared.
    RinsFixset f(false);
    SubMipLimits lim;
    f.record(lim);
    CHECK(!lim.fixed_out);
    REQUIRE(fixset_rens(f, p, kInf, sol));
    CHECK(!f.publish());
  }
  // A RENS that a limit ended keeps nothing, with a point or not.
  int capped = 0;
  for (unsigned seed = 1; seed <= 40 && capped == 0; ++seed) {
    const MipProblem q = set_cover(seed, 80, 60);
    std::vector<double> lp(q.num_cols(), 0.5);
    for (Index j = 0; j < 20; ++j) lp[j] = 1.0;
    SubMipStats ss;
    SubMipLimits lim;
    lim.solution_limit = 1;
    lim.stats = &ss;
    RinsFixset f(true);
    f.record(lim);
    const bool ok = rens(q, lp.data(), kInf, lim, sol);
    f.finished(ok, ss);
    CHECK(f.publish() == (ok && ss.exhausted));
    capped += ok && !ss.exhausted;
  }
  CHECK(capped > 0);
}

TEST(crossover_fixes_agreeing_columns) {
  // Two feasible covers (all ones, and all ones but the first 8 columns where removable):
  // crossover fixes the columns where they agree and must return a feasible, better point.
  MipProblem p = set_cover(23, 40, 30);
  std::vector<double> a(p.num_cols(), 1.0), b = a;
  for (Index j = 0; j < 8; ++j) {
    b[j] = 0.0;
    if (p.max_violation(b) > 1e-6) b[j] = 1.0;
  }
  Index agree = 0;
  for (Index j = 0; j < p.num_cols(); ++j) agree += a[j] == b[j];
  SubMipStats st;
  SubMipLimits lim;
  lim.node_limit = 1000;
  lim.min_fixed_fraction = 0.0;
  lim.stats = &st;
  std::vector<double> sol;
  const double cut = std::min(p.objective(a), p.objective(b));
  const bool ok = crossover(p, {&a, &b}, cut, lim, sol);
  CHECK(st.solves == 1);
  CHECK(st.fixed == agree);
  if (ok) {
    CHECK(p.max_violation(sol) <= 1e-6);
    CHECK(p.objective(sol) < cut);
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (a[j] == b[j]) CHECK(sol[j] == a[j]);
    }
  }
  // A single point, or identical points (nothing left free), is rejected without a solve.
  SubMipStats st2;
  lim.stats = &st2;
  CHECK(!crossover(p, {&a}, kInf, lim, sol));
  CHECK(!crossover(p, {&a, &a}, kInf, lim, sol));
  CHECK(st2.solves == 0);
}

// Local-MIP style search (heuristics/lmip.hpp): every reported point is feasible, objectives
// strictly decrease, the run is reproducible for a seed and budget.
TEST(lmip_set_cover_feasible_and_improving) {
  for (unsigned seed = 1; seed <= 20; ++seed) {
    MipProblem p = set_cover(seed, 60, 40);
    LocalMipLimits lim;
    lim.effort = 2000000;
    lim.seed = seed;
    double last = kInf;
    int sols = 0;
    bool ok = local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
      CHECK(p.max_violation(x) <= 1e-6);
      CHECK(obj < last);
      CHECK_NEAR(obj, p.objective(x) - p.offset, 1e-9);
      last = obj;
      ++sols;
    });
    CHECK(ok);
    CHECK(sols >= 1);
  }
}

TEST(lmip_mixed_feasible) {
  int found = 0;
  for (unsigned seed = 1; seed <= 60; ++seed) {
    MipProblem p = mixed(seed);
    LocalMipLimits lim;
    lim.effort = 1000000;
    lim.seed = seed;
    found += local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
      CHECK(p.max_violation(x) <= 1e-6);
      CHECK_NEAR(obj, p.objective(x) - p.offset, 1e-6);
    });
  }
  CHECK(found >= 40);
}

TEST(lmip_start_and_cutoff) {
  // From a feasible start with its value as the cutoff, only strictly better points are reported.
  for (unsigned seed = 1; seed <= 10; ++seed) {
    MipProblem p = set_cover(seed, 40, 30);
    std::vector<double> start(p.num_cols(), 1.0);
    const double c0 = p.objective(start) - p.offset;
    LocalMipLimits lim;
    lim.effort = 1000000;
    lim.seed = seed;
    lim.start = &start;
    lim.cutoff = c0;
    bool any = local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
      CHECK(p.max_violation(x) <= 1e-6);
      CHECK(obj < c0);
    });
    CHECK(any);  // all-ones is far from optimal
  }
}

TEST(lmip_deterministic) {
  for (unsigned s : {7u, 8u}) {
    MipProblem p = s == 7 ? set_cover(s, 200, 120) : mixed(s);
    auto run = [&](std::vector<double>& out) {
      LocalMipLimits lim;
      lim.effort = 3000000;
      lim.seed = 3;
      LocalMipStats st;
      local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
        out.push_back(obj);
        out.insert(out.end(), x.begin(), x.end());
      }, &st);
      out.push_back(static_cast<double>(st.steps));
      out.push_back(static_cast<double>(st.effort));
    };
    std::vector<double> a, b;
    run(a);
    run(b);
    CHECK(a == b);
  }
}

namespace {

// max y (+ 3 w with extra), y <= M x, y <= M (1 - x), x binary, M = 2^e: y = 0 in every solution, but at x = 1 the
// plain sum y + M rounds to M for y up to half an ulp of M. extra: w integer in [0, 4], w + v <= 4, v >= 0.
MipProblem rounding_gadget(int e, bool extra) {
  const double M = std::ldexp(1.0, e);
  ModelBuilder b;
  const Index y = b.add_col("y", -1.0, 0.0, kInf), x = b.add_col("x", 0.0, 0.0, 1.0, VarType::Binary);
  const Index r0 = b.add_row("a", -kInf, 0.0), r1 = b.add_row("b", -kInf, M);
  b.add_coef(r0, y, 1.0), b.add_coef(r0, x, -M), b.add_coef(r1, y, 1.0), b.add_coef(r1, x, M);
  if (extra) {
    const Index w = b.add_col("w", -3.0, 0.0, 4.0, VarType::Integer), v = b.add_col("v", 1.0, 0.0, kInf);
    const Index r2 = b.add_row("c", -kInf, 4.0);
    b.add_coef(r2, w, 1.0), b.add_coef(r2, v, 1.0);
  }
  return make_problem(b.build());
}

}  // namespace

// MILP_LMIP_EXACT (T-0760, on by default since T-0771): no point is reported that only the rounding of a row's plain sum
// makes feasible, and the search goes on after the refusal. Control: with the switch off such points are reported.
TEST(lmip_exact_refuses_points_feasible_by_rounding) {
  for (const bool extra : {false, true}) {
    // (At the objective -12 a better point is 1.2e-4 below: more than half an ulp of M up to 2^39.)
    for (int e = extra ? 44 : 36; e <= 52; e += 4) {
      const MipProblem p = rounding_gadget(e, extra);
      const double opt = extra ? -12.0 : 0.0;
      int missed[2] = {0, 0};
      for (int on = 0; on < 2; ++on) {
        const ScopedEnv env("MILP_LMIP_EXACT", on ? "1" : "0");
        for (unsigned seed = 0; seed < 5; ++seed) {
          LocalMipLimits lim;
          lim.effort = 2000000;
          lim.seed = seed;
          LocalMipStats st;
          double best = kInf;
          const LocalMipExactCounts c0 = lmip_exact_counts();
          CHECK(local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
            CHECK(p.max_violation(x) <= 1e-6);
            missed[on] += p.max_violation_exact(x, 0.0) > 1e-6;
            best = obj;
          }, &st));
          const LocalMipExactCounts c = lmip_exact_counts();
          CHECK(c.refused - c0.refused == st.refused);
          CHECK(c.runs - c0.runs == (st.refused > 0 ? 1 : 0));
          if (on) {
            CHECK(st.refused > 0);
            // The optimum, up to the 1e-6 of each of the two rows with M.
            if (!CHECK(std::abs(best - opt) <= 2.1e-6)) std::printf("  e %d seed %u: %.17g\n", e, seed, best);
          } else {
            CHECK(st.refused == 0);
          }
        }
      }
      CHECK(missed[0] > 0);
      CHECK(missed[1] == 0);
    }
  }
}

// A run that refuses nothing is the same run with the switch on: the same points, steps and effort.
TEST(lmip_exact_same_run_without_a_refusal) {
  int points = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    const MipProblem p = seed % 2 ? set_cover(seed, 60, 40) : mixed(seed);
    std::vector<double> out[2];
    for (int on = 0; on < 2; ++on) {
      const ScopedEnv env("MILP_LMIP_EXACT", on ? "1" : "0");
      LocalMipLimits lim;
      lim.effort = 1000000;
      lim.seed = seed;
      LocalMipStats st;
      local_mip(p, lim, [&](const std::vector<double>& x, double obj) {
        out[on].push_back(obj);
        out[on].insert(out[on].end(), x.begin(), x.end());
        points += on;
      }, &st);
      out[on].push_back(static_cast<double>(st.steps));
      out[on].push_back(static_cast<double>(st.effort));
      CHECK(st.refused == 0);
    }
    CHECK(out[0] == out[1]);
  }
  CHECK(points > 40);
}

TEST(lmip_infeasible_terminates) {
  // x fixed at 0 makes x + y >= 2 unsatisfiable: the search must stop on its effort budget.
  ModelBuilder b;
  b.add_col("x", 1, 0, 0, VarType::Integer);
  b.add_col("y", 1, 0, 1, VarType::Binary);
  const Index r = b.add_row("r", 2, kInf);
  b.add_coef(r, 0, 1);
  b.add_coef(r, 1, 1);
  MipProblem p = make_problem(b.build());
  LocalMipLimits lim;
  lim.effort = 100000;
  CHECK(!local_mip(p, lim, [](const std::vector<double>&, double) {}));
  // With random restarts on stalls it still ends on the effort budget.
  lim.stall_effort = 1000;
  lim.stall_restart = true;
  LocalMipStats st;
  CHECK(!local_mip(p, lim, [](const std::vector<double>&, double) {}, &st));
  CHECK(st.restarts >= 2);
  CHECK(st.effort >= lim.effort && st.effort < lim.effort + 100000);
}

TEST(lmip_stall_restart_mixed_feasible) {
  // Short stalls with restarts: every point reported is still feasible.
  int found = 0;
  for (unsigned seed = 1; seed <= 30; ++seed) {
    MipProblem p = mixed(seed);
    LocalMipLimits lim;
    lim.effort = 500000;
    lim.stall_effort = 5000;
    lim.stall_restart = true;
    lim.seed = seed;
    found += local_mip(p, lim, [&](const std::vector<double>& x, double) { CHECK(p.max_violation(x) <= 1e-6); });
  }
  CHECK(found >= 20);
}

namespace {

// `pad` continuous columns in [0, 1] in one loose row: from 20000 on solve_sub_mip presolves the problem
// (MILP_SUBMIP_PRESOLVE_NNZ).
void add_pad(ModelBuilder& b, int pad) {
  if (pad <= 0) return;
  const Index r = b.add_row("pad", -kInf, 1e9);
  for (int k = 0; k < pad; ++k) b.add_coef(r, b.add_col("w" + std::to_string(k), 0.0, 0, 1), 1.0);
}

// Lights out on an n x n grid (enlight): pressing a cell toggles it and its neighbours; every light
// starts on and must end off (press sum over the neighbourhood = 1 + 2 y); minimize the presses. Its
// LP accepts fixings that are infeasible together. `pad`: as add_pad.
// `triangles`: as many triples of binaries beside it, no two of a triple together, at a profit: the LP has them at 1/2,
// so a dive that is to fix them too makes LP iterations.
MipProblem lights_out(int n, int pad = 0, int triangles = 0) {
  ModelBuilder b;
  auto x = [n](int i, int j) { return static_cast<Index>(i * n + j); };
  for (int k = 0; k < n * n; ++k) b.add_col("x" + std::to_string(k), 1.0, 0.0, 1.0, VarType::Binary);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const Index y = b.add_col("y" + std::to_string(x(i, j)), 0.0, 0.0, 2.0, VarType::Integer);
      const Index r = b.add_row("c" + std::to_string(x(i, j)), 1.0, 1.0);
      b.add_coef(r, x(i, j), 1.0);
      if (i > 0) b.add_coef(r, x(i - 1, j), 1.0);
      if (i + 1 < n) b.add_coef(r, x(i + 1, j), 1.0);
      if (j > 0) b.add_coef(r, x(i, j - 1), 1.0);
      if (j + 1 < n) b.add_coef(r, x(i, j + 1), 1.0);
      b.add_coef(r, y, -2.0);
    }
  }
  for (int t = 0; t < triangles; ++t) {
    Index v[3];
    for (int k = 0; k < 3; ++k) v[k] = b.add_col("t" + std::to_string(3 * t + k), -1.0, 0.0, 1.0, VarType::Binary);
    for (int k = 0; k < 3; ++k) {
      const Index r = b.add_row("e" + std::to_string(3 * t + k), -kInf, 1.0);
      b.add_coef(r, v[k], 1.0), b.add_coef(r, v[(k + 1) % 3], 1.0);
    }
  }
  add_pad(b, pad);
  return make_problem(b.build());
}

// A random set cover: 60 binaries, 45 rows of 5 of them. Its dive's fixings leave every row a column, so presolve has
// nothing to refuse.
MipProblem padded_cover(unsigned seed, int pad) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  for (int j = 0; j < 60; ++j) b.add_col("x" + std::to_string(j), 1.0 + static_cast<double>(rng() % 9), 0, 1, VarType::Binary);
  for (int i = 0; i < 45; ++i) {
    const Index r = b.add_row("c" + std::to_string(i), 1.0, kInf);
    std::vector<Index> in;
    while (in.size() < 5) {
      const Index j = static_cast<Index>(rng() % 60);
      if (std::find(in.begin(), in.end(), j) == in.end()) in.push_back(j);
    }
    for (Index j : in) b.add_coef(r, j, 1.0);
  }
  add_pad(b, pad);
  return make_problem(b.build());
}

// One call of lp_rens with MILP_LP_RENS_LATE at `late`, all it returned, and the thread's Work.
struct LpRensRun {
  bool ok = false;
  std::vector<double> x;
  LpRensStats st;
  SubMipStats ss;
  long long work = 0;
  long long used_iterations() const { return ss.lp_iterations - st.again_iterations; }  // what its budget saw
};
LpRensRun run_lp_rens(const MipProblem& p, const DualSimplex& lp, const char* late, SubMipLimits lim, int attempts,
                      bool stop_blind, std::function<void()> after_dive = {}) {
  ScopedEnv env("MILP_LP_RENS_LATE", late);
  LpRensRun r;
  r.st.after_dive = std::move(after_dive);
  lim.stats = &r.ss;
  const long long work0 = work::now();
  r.ok = lp_rens(p, lp, kInf, lim, r.x, 0.7, attempts, &r.st, stop_blind);
  r.work = work::now() - work0;
  return r;
}

// The same attempts with the same results: what MILP_LP_RENS_LATE must leave as it is.
bool same_attempts(const LpRensRun& a, const LpRensRun& b) {
  return a.ok == b.ok && a.x == b.x && a.st.attempts == b.st.attempts && a.st.last_rate == b.st.last_rate &&
         a.st.dive_iterations == b.st.dive_iterations && a.st.stopped_blind == b.st.stopped_blind &&
         a.ss.solves == b.ss.solves && a.ss.nodes == b.ss.nodes && a.used_iterations() == b.used_iterations();
}

SubMipLimits lp_rens_limits() {
  SubMipLimits lim;
  lim.node_limit = 200;
  lim.time_limit = 1e9;
  lim.iteration_limit = 200000;
  lim.deterministic = true;
  return lim;
}

DualSimplex solved_root(const MipProblem& p) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
  return lp;
}

}  // namespace

// The root-LP sub-MIP's stop rule (stop_blind): a first sub-MIP that is exhausted ends the call (one
// sub-MIP); otherwise the same as without it; points found are feasible either way.
TEST(lp_rens_stop_after_blind_first_attempt) {
  int stopped = 0;
  for (int n : {6, 7, 8, 9, 10}) {
    MipProblem p = lights_out(n);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
    SubMipLimits lim;
    lim.node_limit = 200;
    lim.time_limit = 1e9;
    lim.iteration_limit = 200000;
    std::vector<double> sol, sol_plain;
    LpRensStats st, plain;
    const bool ok = lp_rens(p, lp, kInf, lim, sol, 0.7, 4, &st, true);
    const bool ok_plain = lp_rens(p, lp, kInf, lim, sol_plain, 0.7, 4, &plain, false);
    if (ok) CHECK(p.max_violation(sol) <= 1e-6);
    if (ok_plain) CHECK(p.max_violation(sol_plain) <= 1e-6);
    CHECK(!plain.stopped_blind);
    if (st.stopped_blind) {
      ++stopped;
      CHECK(!ok);
      CHECK_EQ(st.attempts, 1);
      CHECK(plain.attempts >= 1);
    } else {
      CHECK(ok == ok_plain);  // the first attempt did not end exhausted: the same call
      CHECK_EQ(st.attempts, plain.attempts);
    }
  }
  CHECK(stopped >= 1);
}

TEST(lp_rens_feasible_and_deterministic) {
  // The root-LP sub-MIP must only report feasible points below the cutoff, leave the root LP as it
  // was, and (iteration limits only) return the same point on a rerun.
  int found = 0;
  for (unsigned seed = 1; seed <= 30; ++seed) {
    MipProblem p = seed % 2 ? mixed(seed) : set_cover(seed, 60, 40);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const double obj0 = lp.objective();
    SubMipLimits lim;
    lim.node_limit = 200;
    lim.time_limit = 1e9;
    lim.iteration_limit = 200000;
    SubMipStats ss;
    lim.stats = &ss;
    std::vector<double> sol, sol2;
    LpRensStats st;
    const bool ok = lp_rens(p, lp, kInf, lim, sol, 0.7, 4, &st);
    CHECK(lp.objective() == obj0);
    for (Index j = 0; j < p.num_cols(); ++j) CHECK(lp.col_lower(j) == p.col_lb[j] && lp.col_upper(j) == p.col_ub[j]);
    if (!ok) continue;
    ++found;
    CHECK(p.max_violation(sol) <= 1e-6);
    CHECK(st.attempts >= 1);
    CHECK(ss.solves >= 1);
    // A cutoff at the found value: anything returned must be strictly better.
    const double cut = p.objective(sol);
    if (lp_rens(p, lp, cut, lim, sol2, 0.7, 4)) CHECK(p.objective(sol2) < cut);
    std::vector<double> again;
    REQUIRE(lp_rens(p, lp, kInf, lim, again, 0.7, 4));
    CHECK(again == sol);
  }
  CHECK(found >= 10);
}

// MILP_LP_RENS_LATE where presolve refuses fixings that the LP accepts: the late attempt is judged infeasible, by one
// check (pad 0) or by the sub-MIP's presolve (pad 20000), and done again with the checks: the attempt without the switch.
TEST(lp_rens_late_infeasible_done_again) {
  for (const int pad : {0, 20000}) {
    int once = 0;
    for (int n : {5, 6, 7}) {
      const MipProblem p = lights_out(n, pad);
      const DualSimplex lp = solved_root(p);
      for (const bool stop_blind : {true, false}) {
        const LpRensRun off = run_lp_rens(p, lp, nullptr, lp_rens_limits(), 4, stop_blind);
        const LpRensRun on = run_lp_rens(p, lp, "1", lp_rens_limits(), 4, stop_blind);
        CHECK(off.st.postponed == 0 && off.st.again == 0 && off.st.again_iterations == 0);
        if (!CHECK(same_attempts(off, on) && on.st.presolve_rejects == off.st.presolve_rejects)) {
          std::printf("  n %d pad %d: attempts %d %d, rejects %d %d, rate %g %g, again %d\n", n, pad, off.st.attempts,
                      on.st.attempts, off.st.presolve_rejects, on.st.presolve_rejects, off.st.last_rate, on.st.last_rate,
                      on.st.again);
        }
        CHECK(on.st.again <= on.st.attempts);
        if (off.st.presolve_rejects > 0) CHECK(on.st.again >= 1);
        if (on.st.again != 1 || on.st.attempts != 1) continue;
        ++once;
        CHECK(off.st.presolve_rejects > 0);
        CHECK(on.st.postponed > 0);
        CHECK_EQ(on.st.checks, off.st.checks + (pad ? 0 : 1));  // the judgement is the sub-MIP's own presolve, or one check
        CHECK(on.ss.lp_work >= off.ss.lp_work && on.work > off.work);  // the dive that was done again is counted
      }
    }
    if (!CHECK(once >= 1)) std::printf("  pad %d: no call with one attempt, done again\n", pad);
  }
}

// MILP_LP_RENS_LATE where presolve refuses nothing: no check on the way, one at the end of a dive whose sub-MIP is not
// presolved, none otherwise; the same point.
TEST(lp_rens_late_nothing_refused) {
  for (const int pad : {0, 20000}) {
    int found = 0;
    for (unsigned seed = 1; seed <= 6; ++seed) {
      const MipProblem p = padded_cover(seed, pad);
      const DualSimplex lp = solved_root(p);
      const LpRensRun off = run_lp_rens(p, lp, "0", lp_rens_limits(), 4, true);
      const LpRensRun on = run_lp_rens(p, lp, "1", lp_rens_limits(), 4, true);
      if (off.st.attempts == 0) continue;  // the LP's vertex is integral, or all columns got fixed
      CHECK_EQ(off.st.presolve_rejects, 0);
      CHECK(off.st.checks > off.st.attempts);
      CHECK(same_attempts(off, on));
      CHECK_EQ(on.st.again, 0);
      CHECK_EQ(on.st.postponed, off.st.checks);
      CHECK_EQ(on.st.checks, pad ? 0 : on.st.attempts);
      CHECK(on.work < off.work);
      if (on.ok) CHECK(p.max_violation(on.x) <= 1e-6);
      found += on.ok;
    }
    if (!CHECK(found >= 3)) std::printf("  pad %d: found %d\n", pad, found);
  }
}

// MILP_LP_RENS_LATE under a budget of LP iterations or of Work that ends the call between two attempts: it sees the dives
// that it sees without the switch. The iterations and the Work of a dive that is done again are outside it, and in the
// call's totals.
TEST(lp_rens_late_budget) {
  for (const bool by_work : {false, true}) {
    int bound = 0, outside = 0;
    for (int n : {5, 6, 7}) {
      const MipProblem p = lights_out(n, 0, 4 * n);
      const DualSimplex lp = solved_root(p);
      SubMipLimits lim = lp_rens_limits();
      const LpRensRun all = run_lp_rens(p, lp, nullptr, lim, 4, false);
      const auto used = [&](const LpRensRun& r) { return by_work ? r.ss.lp_work : r.ss.lp_iterations; };
      // Limits just past what the first attempts used: the next attempt starts, unless a repeat is charged to the budget.
      for (int first = 1; first <= 3; ++first) {
        lim = lp_rens_limits();
        const long long limit = used(run_lp_rens(p, lp, nullptr, lim, first, false)) + 1;
        const long long charged = used(run_lp_rens(p, lp, "1", lim, first, false));  // with the repeats
        lim.iteration_limit = by_work ? -1 : limit;
        lim.work_limit = by_work ? limit : -1;
        const LpRensRun off = run_lp_rens(p, lp, nullptr, lim, 4, false);
        const LpRensRun on = run_lp_rens(p, lp, "1", lim, 4, false);
        if (!CHECK(same_attempts(off, on))) {
          std::printf("  n %d, %s %lld: attempts %d %d, dive iterations %lld %lld, again %d\n", n, by_work ? "Work" : "iterations",
                      limit, off.st.attempts, on.st.attempts, off.st.dive_iterations, on.st.dive_iterations, on.st.again);
        }
        CHECK_EQ(on.ss.lp_iterations, off.ss.lp_iterations + on.st.again_iterations);
        CHECK(on.st.again_iterations == 0 || on.ss.lp_work > off.ss.lp_work);
        bound += off.st.attempts < all.st.attempts;
        outside += off.st.attempts > first && charged >= limit;
      }
    }
    if (!CHECK(bound >= 1 && outside >= 1)) std::printf("  by %s: bound %d, outside %d\n", by_work ? "Work" : "iterations", bound, outside);
  }
}

// MILP_LP_RENS_LATE and the thread's work stop, which the checks obey with MILP_PRESOLVE_DEADLINE=2 (once it is reached they
// refuse nothing): an attempt done again has what the stop left before the late one, and so have the attempts after it.
TEST(lp_rens_late_work_stop) {
  ScopedEnv env("MILP_PRESOLVE_DEADLINE", "2");
  int cut = 0, again = 0;
  for (int n : {5, 6, 7}) {
    const MipProblem p = lights_out(n, 0, 4 * n);
    const DualSimplex lp = solved_root(p);
    const LpRensRun all = run_lp_rens(p, lp, nullptr, lp_rens_limits(), 2, false);
    for (int k = 1; k <= 8; ++k) {
      LpRensRun run[2];
      for (const int late : {0, 1}) {
        const work::StopScope scope(work::now() + all.work * k / 8);
        run[late] = run_lp_rens(p, lp, late ? "1" : "0", lp_rens_limits(), 2, false);
      }
      const LpRensRun &off = run[0], &on = run[1];
      if (on.st.again == 0 || on.st.again < on.st.attempts) continue;  // an attempt that ended late: the stop saw less of it
      ++again;
      cut += off.st.checks != all.st.checks || off.st.presolve_rejects != all.st.presolve_rejects;
      if (!CHECK(same_attempts(off, on) && on.st.presolve_rejects == off.st.presolve_rejects)) {
        std::printf("  n %d, %d/8: attempts %d %d, rejects %d %d, again %d\n", n, k, off.st.attempts, on.st.attempts,
                    off.st.presolve_rejects, on.st.presolve_rejects, on.st.again);
      }
      CHECK_EQ(on.st.checks, off.st.checks + on.st.again);
    }
  }
  if (!CHECK(again >= 1 && cut >= 1)) std::printf("  again %d, cut %d\n", again, cut);
}

// MILP_LP_RENS_LATE and the end of a call that falls into its late dive: a stop, a time limit that has run out, or the
// thread's work stop. Nothing is judged and nothing done again; the call ends as it does without the switch.
TEST(lp_rens_late_stopped) {
  enum { Stop, Time, WorkStop, kEnds };
  for (const int pad : {0, 20000}) {
    const MipProblem p = lights_out(6, pad);
    const DualSimplex lp = solved_root(p);
    REQUIRE(run_lp_rens(p, lp, "1", lp_rens_limits(), 4, false).st.again >= 1);  // without the end: done again
    for (int end = 0; end < kEnds; ++end) {
      LpRensRun run[2];
      for (const int late : {0, 1}) {
        std::atomic<bool> stop{false};
        int dives = 0;
        SubMipLimits lim = lp_rens_limits();
        lim.stop = &stop;
        if (end == Time) lim.time_limit = 0.2;
        const long long work_end = 1000000000000LL;
        const work::StopScope scope(end == WorkStop ? work::now() + work_end : -1);
        run[late] = run_lp_rens(p, lp, late ? "1" : "0", lim, 4, false, [&] {
          ++dives;
          if (end == Stop) stop = true;
          if (end == Time) std::this_thread::sleep_for(std::chrono::milliseconds(250));
          if (end == WorkStop) work::add(work_end);
        });
        if (end != WorkStop) CHECK_EQ(dives, 1);
      }
      const LpRensRun &off = run[0], &on = run[1];
      CHECK(!off.ok && !on.ok);
      CHECK_EQ(on.st.again, 0);
      CHECK_EQ(on.st.checks, 0);
      if (!CHECK(on.st.attempts == off.st.attempts)) std::printf("  pad %d, end %d: %d %d\n", pad, end, off.st.attempts, on.st.attempts);
    }
  }
}

// Dive outcome: a dive cut by its iteration budget reports limit_hit (and no point); a dive with room
// either finds a point or ends infeasible / at the cutoff, never at its limit.
TEST(dive_outcome_limit_hit) {
  int limited = 0, finished = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    MipProblem p = mixed(seed);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    SimpleRounding rounding(p);
    for (long long budget : {1LL, 100000LL}) {
      REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
      DiveLimits lim;
      lim.iteration_budget = budget;
      std::vector<double> sol;
      long long its = 0;
      DiveOutcome out;
      const bool ok = dive(p, lp, DiveRule::Fractional, rounding, nullptr, lim, sol, &its, nullptr, &out);
      CHECK(out.steps >= 0);
      if (ok) {
        CHECK(p.max_violation(sol) <= 1e-6);
        CHECK(!out.limit_hit);
      }
      if (budget > 1) {
        CHECK(!out.limit_hit);
        finished += out.steps > 0;
      } else if (out.limit_hit) {
        CHECK(!ok);
        ++limited;
      }
    }
  }
  CHECK(limited >= 5);
  CHECK(finished >= 5);
}

// Tree dive budget (MILP_DIVE_ADAPT): 10% of the LP iterations without it; with it SCIP's success
// rule (capped at the old share) and whole dives only.
TEST(tree_dive_budget_rule) {
  TreeDiveHistory h;
  bool wait = true;
  CHECK_EQ(tree_dive_budget(h, 100000, 0, false, 0.1, &wait), 11000);
  CHECK(!wait);
  CHECK_EQ(tree_dive_budget(h, 100000, 12000, false, 0.1), -1000);  // used up
  CHECK_EQ(tree_dive_budget(h, 100000, 0, true, 0.1), 11000);        // no dives yet: the cap
  for (int k = 0; k < 99; ++k) h.record(100, false, false);
  CHECK_EQ(h.calls, 99);
  CHECK_EQ(h.done, 99);
  // 99 dives without a new incumbent: 5% x (1 + 10 / 100) = 5.5%.
  CHECK_EQ(tree_dive_budget(h, 1000000, 0, true, 0.1, &wait), 1000 + 55000);
  CHECK(!wait);
  h.record(100, true, false);  // a new incumbent: 5% x (1 + 20 / 101)
  CHECK_EQ(tree_dive_budget(h, 1000000, 0, true, 1.0), 1000 + static_cast<long long>(0.05 * (1.0 + 20.0 / 101.0) * 1e6));
  // Whole dives: the budget must cover the mean of the finished dives (100 here) ...
  CHECK_EQ(tree_dive_budget(h, 0, 950, true, 0.1, &wait), 0);
  CHECK(wait);
  CHECK_EQ(tree_dive_budget(h, 0, 900, true, 0.1, &wait), 100);
  CHECK(!wait);
  // ... and after a limit hit twice that dive's iterations, until a dive finishes again.
  h.record(400, false, true);
  CHECK_EQ(h.need, 800);
  CHECK_EQ(tree_dive_budget(h, 0, 300, true, 0.1, &wait), 0);
  CHECK(wait);
  CHECK_EQ(tree_dive_budget(h, 0, 200, true, 0.1, &wait), 800);
  h.record(500, false, false);
  CHECK_EQ(h.need, 0);
  CHECK_EQ(tree_dive_budget(h, 0, 900, true, 0.1, &wait), 0);  // budget 100, finished mean 103
  CHECK(wait);
}

// Sub-MIP statistics: the iterations of the sub-MIPs' own dives and pumps are part of their LP iterations.
TEST(sub_mip_heuristic_statistics) {
  int solved = 0;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    MipProblem p = seed % 2 ? mixed(seed) : set_cover(seed, 60, 40);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    SubMipStats ss;
    SubMipLimits lim;
    lim.node_limit = 200;
    lim.time_limit = 1e9;
    lim.min_fixed_fraction = 0.0;
    lim.stats = &ss;
    std::vector<double> sol;
    rens(p, lp.x(), kInf, lim, sol);
    CHECK(ss.dive_iterations + ss.fp_iterations <= ss.lp_iterations);
    CHECK(ss.fp_wins <= ss.fp_runs);
    solved += ss.solves;
  }
  CHECK(solved >= 1);
}

// The near-parallel gadget (T-0578): s + (8 - 2^-30) p - 8 q = 3 + 7 * 2^-30, p, q in [-1e6, 1e6], s in [0, 10].
// At integers, with delta = p - q: 8 delta - 2^-30 p + s = 3 + 7 * 2^-30, so p = 2^30 (8 delta + s - 3) - 7: in
// bounds only at 8 delta + s = 3, the point (s, p, q) = (3, -7, -7). The detection finds the pair in the gadget's
// row only; the step finds the point from an LP-like x far from it, with the folded row exact.
TEST(lattice_pair_detection_and_step) {
  const double d = std::ldexp(1.0, -30);
  ModelBuilder b;
  const Index s = b.add_col("s", 1, 0, 10, VarType::Integer);
  const Index p = b.add_col("p", -1, -1e6, 1e6, VarType::Integer);
  const Index q = b.add_col("q", 0, -1e6, 1e6, VarType::Integer);
  const Index t = b.add_col("t", 0, 0, 10, VarType::Integer);
  const Index u = b.add_col("u", 0, 0, 10, VarType::Integer);
  const Index c = b.add_col("c", 0, 0, 10);
  const Index e = b.add_row("e", 3 + 7 * d, 3 + 7 * d);
  b.add_coef(e, s, 1.0), b.add_coef(e, p, 8 - d), b.add_coef(e, q, -8.0);
  // Not scanned or skipped: an inequality, a row with a continuous column, a rest whose coefficients are not
  // multiples of the smallest (1.5 of 1), a pair with |a_j| < 1. All hold at t = u = 0, c = 5 with the point.
  const Index r1 = b.add_row("ineq", -kInf, 100);
  b.add_coef(r1, t, 8 - d), b.add_coef(r1, u, -8.0);
  const Index r2 = b.add_row("cont", 5, 5);
  b.add_coef(r2, t, 8 - d), b.add_coef(r2, u, -8.0), b.add_coef(r2, c, 1.0);
  const Index r3 = b.add_row("rest", -7.5, -7.5);
  b.add_coef(r3, t, 8 - d), b.add_coef(r3, u, -8.0), b.add_coef(r3, s, 1.0), b.add_coef(r3, q, 1.5);
  const Index r4 = b.add_row("small", 0.75, 0.75);
  b.add_coef(r4, t, 0.5 - d / 4), b.add_coef(r4, u, -0.5), b.add_coef(r4, s, 0.25);
  MipProblem mp = make_problem(b.build());

  const LatticePairs lp = find_lattice_pairs(mp);
  REQUIRE(lp.pairs.size() == 1u);
  CHECK_EQ(lp.rows, 1);
  CHECK_EQ(lp.eq_rows, 3);  // e, rest, small
  const LatticePair& lpair = lp.pairs[0];
  CHECK_EQ(lpair.row, e);
  CHECK_EQ(lpair.j, p);
  CHECK_EQ(lpair.k, q);
  CHECK_EQ(lpair.sg, 1.0);
  CHECK_EQ(lpair.d, -d);
  CHECK_EQ(lpair.G, 1.0);

  // An x as the LP's: the row holds, the pair far from the window (moving (p, q) by t changes the row by d t).
  std::vector<double> x(mp.num_cols(), 0.0);
  x[s] = 2.6, x[p] = 1000.3, x[q] = 1000.2, x[t] = 5, x[u] = 5;
  SubMipLimits lim;
  lim.node_limit = 200;
  lim.time_limit = 1e9;
  lim.min_fixed_fraction = 0.0;
  lim.work_limit = 1000000000;
  lim.deterministic = true;
  for (int rep = 0; rep < 2; ++rep) {
    std::vector<double> sol;
    LatticeStats st;
    REQUIRE(lattice_pair_step(mp, lp, x.data(), kInf, lim, 6, sol, &st));
    CHECK_EQ(st.tried, 1);
    CHECK_EQ(sol[s], 3.0);
    CHECK_EQ(sol[p], -7.0);
    CHECK_EQ(sol[q], -7.0);
  }
}

// A search without its root cut loop (SearchOptions::root_cuts = false, sub-MIPs with MILP_SUB_CUTS) still
// solves to the same optimum.
TEST(search_without_root_cuts_keeps_optimum) {
  int solved = 0;
  for (unsigned seed = 1; seed <= 16; ++seed) {
    MipProblem p = seed % 2 ? mixed(seed) : set_cover(seed, 60, 40);
    SolverParams sp;
    sp.threads = 1;
    sp.verbosity = 0;
    sp.mip_rel_gap = 0.0;
    sp.mip_abs_gap = 1e-9;
    Logger log(0);
    double obj[2] = {kInf, kInf};
    Status st[2] = {Status::Unknown, Status::Unknown};
    for (int cuts = 0; cuts < 2; ++cuts) {
      SearchOptions opts;
      opts.sub_mip_heuristics = false;
      opts.check_resident = false;
      opts.root_cuts = cuts == 1;
      Timer timer;
      const MipResult r = branch_and_bound(p, sp, log, timer, opts);
      st[cuts] = r.status;
      obj[cuts] = r.objective;
      if (r.has_solution) CHECK(p.max_violation(r.x) <= 1e-6);
    }
    CHECK(st[0] == st[1]);
    if (st[0] == Status::Optimal && st[1] == Status::Optimal) {
      CHECK(std::abs(obj[0] - obj[1]) <= 1e-6 * std::max(1.0, std::abs(obj[1])));
      ++solved;
    }
  }
  CHECK(solved >= 8);
}

// Nested presolve options (T-0289). Every switch that PresolveOptions::from_env() reads, at a value other than its
// default, and the field it sets; `nested`: what sub_mip_presolve_options makes of it ("carried": the parent's value;
// otherwise the override named in sub_mip_presolve_options).
namespace {

struct PresolveSwitch {
  const char* name;
  const char* value;
  bool (*set)(const PresolveOptions&);  // the field has the switch's value
  const char* nested;
};

const PresolveSwitch kPresolveSwitches[] = {
    {"MILP_PROBING_EFFORT", "0.5", [](const PresolveOptions& o) { return o.probing_effort == 0.5; }, "scaled by 0.2"},
    {"MILP_PROBING_PASSES", "1", [](const PresolveOptions& o) { return o.probing_passes == 1; }, "carried"},
    {"MILP_PROBE_PAR", "2", [](const PresolveOptions& o) { return o.probing_batch == 2; }, "override: -1"},
    {"MILP_GROUP_PROP", "0", [](const PresolveOptions& o) { return !o.group_prop; }, "carried"},
    {"MILP_INT_DIV", "0", [](const PresolveOptions& o) { return !o.int_divisors; }, "carried"},
    {"MILP_KEEP_MEMBERS", "0", [](const PresolveOptions& o) { return !o.keep_members; }, "carried"},
    {"MILP_LIFT_LIVE", "0", [](const PresolveOptions& o) { return !o.lift_live; }, "carried"},
    {"MILP_LIFT_CARRY", "0", [](const PresolveOptions& o) { return !o.lift_carry; }, "carried"},
    {"MILP_LIFT_SYM", "0", [](const PresolveOptions& o) { return o.lift_sym == 0; }, "override: off"},
    {"MILP_LIFT_SYM", "1", [](const PresolveOptions& o) { return o.lift_sym == 1; }, "override: off"},
    {"MILP_LIFT_DYADIC", "1", [](const PresolveOptions& o) { return o.lift_dyadic; }, "carried"},
    {"MILP_PROBE_EXACT_SLACK", "0", [](const PresolveOptions& o) { return o.probe_exact_slack == 0; }, "carried"},
    {"MILP_PROBE_EXACT_BOUNDS", "1", [](const PresolveOptions& o) { return o.probe_exact_bounds; }, "carried"},
    {"MILP_UNIT_ROWS", "1", [](const PresolveOptions& o) { return o.unit_rows; }, "carried"},
    {"MILP_DUALBD_ROWEPS", "0", [](const PresolveOptions& o) { return !o.dual_bound_row_eps; }, "carried"},
    {"MILP_DUALBD_ERR", "0", [](const PresolveOptions& o) { return !o.dual_bound_err; }, "carried"},
    {"MILP_DOM_CARRY", "0", [](const PresolveOptions& o) { return !o.dominated_carry; }, "carried"},
    {"MILP_DOM_CARRY_ROUND", "0", [](const PresolveOptions& o) { return !o.dominated_carry_round; }, "carried"},
    {"MILP_REDUNDANT_ABS", "1", [](const PresolveOptions& o) { return o.redundant_abs; }, "carried"},
    {"MILP_IMPLIED_ABS", "1", [](const PresolveOptions& o) { return o.implied_abs; }, "carried"},
    {"MILP_PRESOLVE_CARRY_GAIN", "0", [](const PresolveOptions& o) { return !o.carry_gain; }, "carried"},
    {"MILP_PARALLEL_CROSS", "1", [](const PresolveOptions& o) { return o.parallel_cross; }, "carried"},
    {"MILP_PARALLEL_CARRY", "0", [](const PresolveOptions& o) { return !o.parallel_carry; }, "carried"},
    {"MILP_PARALLEL_EQ", "0", [](const PresolveOptions& o) { return !o.parallel_equation; }, "carried"},
    {"MILP_PARALLEL_CARRY_OUT", "0", [](const PresolveOptions& o) { return !o.parallel_carry_out; }, "carried"},
    {"MILP_DOMCOL_RESUME", "1", [](const PresolveOptions& o) { return o.dominated_resume; }, "carried"},
    {"MILP_AGG_PIVOT", "0", [](const PresolveOptions& o) { return !o.agg_pivot; }, "override: off"},
    {"MILP_AGG_PIVOT_MAX", "50", [](const PresolveOptions& o) { return o.agg_pivot_max == 50.0; }, "carried"},
    {"MILP_AGG_ROUND", "0", [](const PresolveOptions& o) { return !o.agg_round; }, "carried"},
    {"MILP_AGG_ROUND", "2", [](const PresolveOptions& o) { return o.agg_round && o.agg_round_exact; }, "carried"},
    {"MILP_PARCOL_ROUND", "0", [](const PresolveOptions& o) { return !o.parcol_round; }, "carried"},
    {"MILP_SPARSIFY_TOL", "0", [](const PresolveOptions& o) { return !o.sparsify_tol; }, "carried"},
    {"MILP_SPARSIFY_PARALLEL", "0", [](const PresolveOptions& o) { return !o.sparsify_parallel; }, "carried"},
    {"MILP_SINGLETON_CARRY", "0", [](const PresolveOptions& o) { return !o.singleton_carry; }, "carried"},
    {"MILP_SINGLETON_OUT", "0", [](const PresolveOptions& o) { return !o.singleton_out; }, "carried"},
    {"MILP_SINGLETON_INT", "1", [](const PresolveOptions& o) { return o.singleton_int; }, "carried"},
    {"MILP_GROUP_TOL", "0", [](const PresolveOptions& o) { return !o.group_tol; }, "carried"},
    {"MILP_SIDE_EXACT", "1", [](const PresolveOptions& o) { return o.side_exact; }, "carried"},
    {"MILP_FIX_SIDE_EXACT", "0", [](const PresolveOptions& o) { return !o.fix_side_exact; }, "carried"},
    {"MILP_FIXED_SIDE_EXACT", "0", [](const PresolveOptions& o) { return o.fixed_side_exact == 0; }, "carried"},
    {"MILP_FIXED_SIDE_EXACT", "1", [](const PresolveOptions& o) { return o.fixed_side_exact == 1; }, "carried"},
    {"MILP_FIXED_VALUE_ERR", "0", [](const PresolveOptions& o) { return !o.fixed_value_err; }, "carried"},
    {"MILP_COEF_ERR_RANGE", "0", [](const PresolveOptions& o) { return !o.coef_err_range; }, "carried"},
    {"MILP_PROP_SIDE_CARRY", "1", [](const PresolveOptions& o) { return o.prop_side_carry; }, "carried"},
    {"MILP_SIDE_RECORD", "0", [](const PresolveOptions& o) { return o.side_record == 0; }, "carried"},
    {"MILP_SIDE_NEAREST", "0", [](const PresolveOptions& o) { return !o.side_nearest; }, "carried"},
    {"MILP_IMPLINT_ROWDIST", "0", [](const PresolveOptions& o) { return !o.implied_int_row_dist; }, "carried"},
    {"MILP_PRESOLVE_DEADLINE", "0", [](const PresolveOptions& o) { return o.deadline == 0; }, "carried"},
    {"MILP_PRESOLVE_DEADLINE", "2", [](const PresolveOptions& o) { return o.deadline == 2; }, "carried"},
    {"MILP_CLIQUE_MERGE_KEEP", "0", [](const PresolveOptions& o) { return !o.clique_merge_keep; }, "carried"},
    {"MILP_SUBST_INDEX", "0", [](const PresolveOptions& o) { return o.subst_index == 0; }, "carried"},
    {"MILP_SUBST_INDEX", "2", [](const PresolveOptions& o) { return o.subst_index == 2; }, "carried"},
    {"MILP_PROBE_CARRY", "0", [](const PresolveOptions& o) { return !o.probe_carry; }, "carried"},
    {"MILP_PROBE_CARRY_ROUND", "0", [](const PresolveOptions& o) { return !o.probe_carry_round; }, "carried"},
    {"MILP_FORCING_LOCKS", "0", [](const PresolveOptions& o) { return o.forcing_locks == 0; }, "carried"},
    {"MILP_FORCING_LOCKS", "1", [](const PresolveOptions& o) { return o.forcing_locks == 1; }, "carried"},
    {"MILP_FORCING_LOCKS", "2", [](const PresolveOptions& o) { return o.forcing_locks == 2; }, "carried"},
    {"MILP_FORCING_EXACT", "0", [](const PresolveOptions& o) { return !o.forcing_exact; }, "carried"},
    {"MILP_ROW_INFEAS_ABS", "0", [](const PresolveOptions& o) { return !o.row_infeas_abs; }, "carried"},
    {"MILP_SUBST_EXACT", "1", [](const PresolveOptions& o) { return o.subst_exact; }, "carried"},
    {"MILP_COPY_DIFF", "1", [](const PresolveOptions& o) { return o.copy_diff; }, "carried"},
    {"MILP_COPY_DIFF_LAST", "1", [](const PresolveOptions& o) { return o.copy_diff_last; }, "override: off"},
    {"MILP_SUBST_ROUNDOFF", "0", [](const PresolveOptions& o) { return !o.subst_roundoff; }, "carried"},
    {"MILP_COST_CANCEL_ROUND", "1", [](const PresolveOptions& o) { return o.cost_cancel_round; }, "carried"},
    {"MILP_FREE_COLS", "0", [](const PresolveOptions& o) { return o.free_cols == 0; }, "carried"},
    {"MILP_COEF_TIGHT_ROUND", "0", [](const PresolveOptions& o) { return !o.coef_tight_round; }, "carried"},
    {"MILP_EXACT_SIDE_RECORD", "1", [](const PresolveOptions& o) { return o.exact_side_record; }, "carried"},
    {"MILP_IMPLIED_MARGIN", "1", [](const PresolveOptions& o) { return o.implied_margin; }, "carried"},
    {"MILP_PARITY_FIX", "0", [](const PresolveOptions& o) { return !o.parity_fix; }, "override: off"},
    {"MILP_PARITY_INFEAS", "0", [](const PresolveOptions& o) { return o.parity_infeas == 0; }, "override: off"},
    {"MILP_PARITY_INFEAS", "1", [](const PresolveOptions& o) { return o.parity_infeas == 1; }, "override: off"},
    {"MILP_NEAR_ROWS", "1", [](const PresolveOptions& o) { return o.near_rows; }, "override: off"},
    {"MILP_PRESOLVE_DUAL_EQ", "1", [](const PresolveOptions& o) { return o.dual_eq == 1; }, "carried"},
    {"MILP_PRESOLVE_DUAL_EQ", "2", [](const PresolveOptions& o) { return o.dual_eq == 2; }, "carried"},
    {"MILP_VI_AGG", "0", [](const PresolveOptions& o) { return o.vi_agg == 0; }, "carried"},
    {"MILP_VI_AGG", "2", [](const PresolveOptions& o) { return o.vi_agg == 2; }, "carried"},
    {"MILP_VI_BINARY_EARLY", "0", [](const PresolveOptions& o) { return !o.vi_binary_early; }, "override: off"},
    {"MILP_VI_PROP", "1", [](const PresolveOptions& o) { return o.vi_prop == 1; }, "carried"},
    {"MILP_VI_PROP", "2", [](const PresolveOptions& o) { return o.vi_prop == 2; }, "carried"},
    {"MILP_VI_PROP", "3", [](const PresolveOptions& o) { return o.vi_prop == 3; }, "carried"},
    {"MILP_MERGE_ITEMS", "0", [](const PresolveOptions& o) { return !o.merge_items; }, "override: off"},
    {"MILP_PRODUCT_PARTITION", "0", [](const PresolveOptions& o) { return o.product_partition == 0; }, "override: off"},
    {"MILP_PRODUCT_PARTITION", "1", [](const PresolveOptions& o) { return o.product_partition == 1; }, "override: off"},
    {"MILP_PRESOLVE_ON", "subst_bounded,probing_cliques",
     [](const PresolveOptions& o) { return o.substitution_bounded && o.probing_cliques; }, "carried"},
    {"MILP_PRESOLVE_OFF", "cost_cancel,forcing_price,subst_keep,implint_frac",
     [](const PresolveOptions& o) { return !o.cost_cancel && !o.forcing_price && !o.subst_keep && !o.implied_int_frac; },
     "carried"},
    {"MILP_PRESOLVE_OFF", "all",
     [](const PresolveOptions& o) {
       return !o.bound_tightening && !o.coef_tightening && !o.parallel_rows && !o.dominated_cols && !o.dual_fixing &&
              !o.aggregation && !o.substitution && !o.probing && !o.sparsify && !o.clique_merging && !o.implied_int &&
              !o.group_prop && !o.int_divisors && !o.parity_fix && o.parity_infeas == 0 && !o.near_rows && !o.merge_items &&
              o.dual_eq == 0 && o.product_partition == 0 && o.free_cols == 0 && o.vi_agg == 0 && !o.vi_binary_early && o.cost_cancel &&
              o.forcing_price && o.subst_keep && o.implied_int_frac;
     },
     "carried"},
};

// No presolve switch set (whatever the environment of the test run).
void clear_presolve_switches(ScopedEnv& env) {
  for (const PresolveSwitch& s : kPresolveSwitches) env.set(s.name, nullptr);
}

// What sub_mip_presolve_options must give for `parent`: the parent with the overrides.
PresolveOptions nested_expected(const PresolveOptions& parent) {
  PresolveOptions o = parent;
  o.probing_effort = 0.2 * parent.probing_effort;
  o.threads = 1;
  o.probing_batch = -1;
  o.agg_pivot = false;
  o.copy_diff_last = false;
  o.exact_side_keep = false;
  o.parity_fix = false;
  o.parity_infeas = 0;
  o.near_rows = false;
  o.merge_items = false;
  o.vi_binary_early = false;
  o.product_partition = 0;
  o.lift_sym = 0;
  o.lift_sym_time = kInf;
  o.lift_sym_share = 1.0;
  o.stop = nullptr;
  o.time_limit = kInf;
  o.obj_lower = -kInf, o.obj_upper = kInf;  // the parent's objective is not the sub-MIP's cutoff
  return o;
}

// Binaries x, y, z with x + y >= 2 and y + z <= 0: infeasible, which presolve proves by its reductions (forcing
// rows, bound tightening, parallel rows), not by the activity range of a single row. With `pad`, also `pad`
// continuous columns in [0, 1] in one loose row, so that solve_sub_mip presolves the problem (at least 20000
// nonzeros, MILP_SUBMIP_PRESOLVE_NNZ).
MipProblem presolve_infeasible_problem(int pad) {
  ModelBuilder b;
  const Index x = b.add_col("x", 1, 0, 1, VarType::Binary), y = b.add_col("y", 1, 0, 1, VarType::Binary),
              z = b.add_col("z", 1, 0, 1, VarType::Binary);
  const Index r1 = b.add_row("r1", 2.0, kInf), r2 = b.add_row("r2", -kInf, 0.0);
  b.add_coef(r1, x, 1.0), b.add_coef(r1, y, 1.0), b.add_coef(r2, y, 1.0), b.add_coef(r2, z, 1.0);
  if (pad > 0) {
    const Index r = b.add_row("pad", -kInf, 1e9);
    for (int k = 0; k < pad; ++k) b.add_coef(r, b.add_col("w" + std::to_string(k), 0.0, 0, 1), 1.0);
  }
  return make_problem(b.build());
}

}  // namespace

// With no switch set, from_env() is the default-constructed struct, field by field, and the nested presolve's
// options are exactly those the sub-MIPs built before T-0289 (the defaults with a fifth of the probing effort and,
// since T-0252, no threshold pivoting; since T-0898, T-0993, T-1210, T-1317, T-1389 and T-1422, whose defaults they are,
// without the parity equations, the item merge, the early merge of binary bounds, the rows of product partitions, the
// symmetry of liftings and the proof by parity equations, which only the first presolve of the caller's model asks for):
// nothing else differs.
TEST(presolve_options_from_env_defaults) {
  ScopedEnv env;
  clear_presolve_switches(env);
  CHECK(PresolveOptions::from_env() == PresolveOptions{});
  const PresolveOptions shipped;  // the defaults since T-1389 and T-1422
  CHECK_EQ(shipped.deadline, 1);
  CHECK_EQ(shipped.parity_infeas, 2);
  CHECK(shipped.clique_merge_keep);
  CHECK_EQ(shipped.subst_index, 1);
  CHECK_EQ(shipped.free_cols, 3);
  CHECK_EQ(shipped.lift_sym, 3);
  PresolveOptions before;  // submip.cpp's construction before T-0289
  before.probing_effort = 0.2;
  before.agg_pivot = false;
  before.exact_side_keep = false;  // T-0926; acts only with exact_side_record
  before.parity_fix = false;
  before.parity_infeas = 0;
  before.merge_items = false;
  before.vi_binary_early = false;
  before.product_partition = 0;
  before.lift_sym = 0;
  CHECK(sub_mip_presolve_options(PresolveOptions::from_env()) == before);
}

// Each switch at its non-default value reaches the nested presolve's options, or is one of the overrides listed in
// sub_mip_presolve_options; every other field is the parent's.
TEST(sub_mip_presolve_options_carry_switches) {
  for (const PresolveSwitch& s : kPresolveSwitches) {
    ScopedEnv env;
    clear_presolve_switches(env);
    env.set(s.name, s.value);
    const PresolveOptions parent = PresolveOptions::from_env();
    if (!CHECK(s.set(parent) && !(parent == PresolveOptions{}))) std::printf("  %s=%s: from_env\n", s.name, s.value);
    const PresolveOptions nested = sub_mip_presolve_options(parent);
    if (!CHECK(nested == nested_expected(parent))) std::printf("  %s=%s: nested\n", s.name, s.value);
    const std::string how = s.nested;
    if (how == "carried") {
      if (!CHECK(s.set(nested))) std::printf("  %s=%s: not carried\n", s.name, s.value);
    } else if (how == "scaled by 0.2") {
      CHECK(nested.probing_effort == 0.2 * 0.5);
    }  // else an override, which nested_expected checked
  }
  // The overrides hold whatever the switch says (MILP_AGG_PIVOT=0's value is the override's own, so also the other
  // way): threshold pivoting stays off and probing unbatched in nested presolves.
  {
    ScopedEnv env;
    clear_presolve_switches(env);
    env.set("MILP_AGG_PIVOT", "1");
    env.set("MILP_PROBE_PAR", "2");
    const PresolveOptions top = PresolveOptions::from_env();
    CHECK(top.agg_pivot && top.probing_batch == 2);
    const PresolveOptions nested = sub_mip_presolve_options(top);
    CHECK(!nested.agg_pivot && nested.probing_batch == -1);
  }
  // A parent with the top level's threads, a stop flag and a time limit: the nested presolve has its own.
  PresolveOptions parent;
  std::atomic<bool> flag{false};
  parent.threads = 8;
  parent.stop = &flag;
  parent.time_limit = 3.0;
  parent.max_rounds = 7;
  const PresolveOptions nested = sub_mip_presolve_options(parent);
  CHECK(nested == nested_expected(parent));
  CHECK(nested.threads == 1 && nested.stop == nullptr && nested.time_limit == kInf && nested.max_rounds == 7);
}

// The two nested presolves read the environment: MILP_PRESOLVE_OFF=all turns their reductions off as it turns off
// the top level's (before T-0289 they ran with the struct's defaults whatever the switches said).
TEST(sub_mip_presolve_switch_arrives) {
  const MipProblem small = presolve_infeasible_problem(0);
  const MipProblem large = presolve_infeasible_problem(20000);
  REQUIRE(large.A.nnz() >= 20000);
  for (const bool off : {false, true}) {
    ScopedEnv env;
    clear_presolve_switches(env);
    if (off) env.set("MILP_PRESOLVE_OFF", "all");
    // lp_rens' check of its fixings.
    CHECK(sub_mip_presolve_infeasible(small, small.col_lb, small.col_ub) == !off);
    // A sub-MIP's own presolve: the search proves the infeasibility instead when presolve's reductions are off.
    SubMipStats st;
    SubMipLimits lim;
    lim.stats = &st;
    lim.time_limit = 60.0;
    std::vector<double> sol;
    CHECK(!solve_sub_mip(large, large.col_lb, large.col_ub, kInf, lim, sol));
    CHECK(st.solves == 1 && st.exhausted);
    if (!CHECK(st.presolve_infeasible == (off ? 0 : 1))) std::printf("  off %d: %d\n", off, st.presolve_infeasible);
  }
}

namespace {

// A sub-MIP whose point is lost by its postsolve. Presolve takes s = b - sum(u) out by the equation (row "g" implies
// s >= 0), and the reduced row "g" may then be missed by the 5e-7 that the LP's tolerance of 1e-6 allows: s would be
// -5e-7, postsolve gives it its bound 0, and row "t", tight and with 100 on s, is 5e-5 off.
// The three u add up to 1.5 and b = 1.5 - 5e-7. What repairs the point:
// - Reduced: each u is to be 0.5, or a dear column h of its own makes up for it, which the LP at 1e-9 uses for the 5e-7.
// - Unreduced: their pairwise sums are at least 1. No point exists, which the reduced LP at 1e-9 sees; the unreduced LP
//   at 1e-6 has one within its tolerance, row "e" 5e-7 off and s = 0.
// - Nothing: as Unreduced, but b = 1.5 - 5e-6, which row "g" scaled by 0.1 still allows (5e-7 off), and the pairwise
//   sums scaled by 10: s >= 0, "e" and the sums can take up 2.2e-6 of the 5e-6 at a tolerance of 1e-6.
// The integer n is 1.3 in the LP and may be rounded up: the search re-solves an integral LP point at 1e-9 itself
// (polish_integral_lp), but not the point of its rounding heuristic. Every number is far from the tolerance it is
// compared with.
enum class RepairedBy { Reduced, Unreduced, Nothing };
MipProblem postsolve_loses(RepairedBy by) {
  const bool repairable = by == RepairedBy::Reduced, never = by == RepairedBy::Nothing;
  const double b0 = 1.5 - (never ? 5e-6 : 5e-7), gs = never ? 0.1 : 1.0, us = never ? 10.0 : 1.0;
  ModelBuilder b;
  const Index s = b.add_col("s", 0.0, 0, kInf), g = b.add_col("g", 5.0, 0, 1), t = b.add_col("t", -1.0, 0, 1000);
  const Index y = b.add_col("y", 1.0, 0, 1, VarType::Binary), z = b.add_col("z", 1.5, 0, 1, VarType::Binary),
              n = b.add_col("n", 0.01, 0, 10, VarType::Integer);
  const Index e = b.add_row("e", b0, b0);
  b.add_coef(e, s, 1.0);
  Index u[3];
  for (int k = 0; k < 3; ++k) {
    u[k] = b.add_col("u" + std::to_string(k), 200.0 + k, 0, 1);
    b.add_coef(e, u[k], 1.0);
  }
  for (int k = 0; k < 3; ++k) {
    const Index r = b.add_row("need" + std::to_string(k), repairable ? 0.5 : us, kInf);
    b.add_coef(r, u[k], us);
    b.add_coef(r, repairable ? b.add_col("h" + std::to_string(k), 1000.0 + k, 0, 1) : u[(k + 1) % 3], us);
  }
  const Index rg = b.add_row("g", 0.0, kInf), rt = b.add_row("t", -kInf, 500.0), rc = b.add_row("cover", 1.0, kInf),
              r2 = b.add_row("t2", -kInf, 900.0);
  b.add_coef(rg, s, gs), b.add_coef(rg, g, -gs);
  b.add_coef(rt, s, 100.0), b.add_coef(rt, t, 1.0);
  b.add_coef(rc, g, 1.0), b.add_coef(rc, y, 1.0), b.add_coef(rc, z, 1.0);
  const Index rn = b.add_row("n", 0.0, kInf);
  b.add_coef(rn, n, 1.0), b.add_coef(rn, u[0], -2.6);
  b.add_coef(r2, t, 1.0), b.add_coef(r2, g, 300.0), b.add_coef(r2, z, 300.0);
  const Index pad = b.add_row("pad", -kInf, 1e9);  // so that solve_sub_mip presolves (as above)
  for (int k = 0; k < 20000; ++k) b.add_coef(pad, b.add_col("w" + std::to_string(k), 0.0, 0, 1), 1.0);
  return make_problem(b.build());
}

}  // namespace

// MILP_SUBMIP_REPAIR (T-1292): a sub-MIP's point more than 1e-6 off after its postsolve is dropped with the switch off;
// with it on, the default since T-1304, it is kept once the reduced problem's LP at 1e-9 or else the unreduced problem's at
// 1e-6 has repaired it, and dropped if neither does.
TEST(sub_mip_repairs_postsolved_point) {
  for (const RepairedBy by : {RepairedBy::Reduced, RepairedBy::Unreduced, RepairedBy::Nothing}) {
    const bool repairable = by != RepairedBy::Nothing;
    const MipProblem p = postsolve_loses(by);
    REQUIRE(p.A.nnz() >= 20000);
    for (const bool deterministic : {false, true}) {
      for (const char* on : {static_cast<const char*>(nullptr), "", "0", "1"}) {
        ScopedEnv env;
        clear_presolve_switches(env);
        // The substitution alone: the other reductions would solve a problem this small.
        env.set("MILP_PRESOLVE_OFF", "bounds,coef,parallel,parallel_cols,dominated,dual,dual_agg,aggregation,cliques,"
                                     "cliqueext,probing,sparsify,implint,group_prop,int_div,vi_agg");
        env.set("MILP_SUBMIP_REPAIR", on);
        const bool repair = !(on && on[0] == '0');
        const SubMipRepairCounts before = sub_mip_repair_counts();
        SubMipStats st;
        SubMipLimits lim;
        lim.stats = &st;
        lim.time_limit = 60.0;
        lim.deterministic = deterministic;
        std::vector<double> sol;
        const bool found = solve_sub_mip(p, p.col_lb, p.col_ub, kInf, lim, sol);
        const SubMipRepairCounts after = sub_mip_repair_counts();
        CHECK(st.solves == 1 && st.presolve_infeasible == 0);
        if (!CHECK(found == (repair && repairable))) {
          std::printf("  case %d, deterministic %d, switch %s: found %d\n", static_cast<int>(by), deterministic,
                      on ? on : "unset", found);
        }
        CHECK(after.off - before.off == (repair ? 1 : 0));  // the point was off: the test tests what it says
        CHECK(after.late == before.late);
        CHECK(after.reduced - before.reduced == (repair && by == RepairedBy::Reduced ? 1 : 0));
        CHECK(after.unreduced - before.unreduced == (repair && by == RepairedBy::Unreduced ? 1 : 0));
        CHECK((after.work > before.work) == repair);
        if (found) CHECK(p.max_violation(sol) <= 1e-6);
      }
    }
  }
}
