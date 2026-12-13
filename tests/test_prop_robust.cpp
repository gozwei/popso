// T-0459, MILP_PROP_ROBUST (on by default since T-0490; propagation.hpp): the search's propagators, the linear
// conflicts' own propagation and the clauses learned from a propagation failure cover the rounding of their activity
// sums. Found by the search fuzz (T-0457; conflict 2305003 #4934, MILP_LMIP=0): rows with coefficients of 2e-9 and
// 9e-8 on a free column f bound it by 8.9e11; row def (50.6 f = -256.57) then computes f's residual activity as
// 4.5e13 - 4.5e13 = -0.0028 for 0, f's implied bounds cross by 5.5e-5, and the node holding the optimum -6 closed:
// OPTIMAL -3. (That residual needs a fused multiply-add, the arm64 builds; the first tests below cancel a sum, on
// every platform.)
//
// The sums below: a * b rounds to c, off by delta = a b - c = -0.0039, so over the columns f = b and z = 1 the terms
// a f - c z sum to 0 where the truth is delta.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/conflict.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"
#include "milp/search/trail.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kA = 50.6095229324633, kB = 894072033832.0;

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

// Sets the switch for the scope (0 off, 1 on), then back to the environment.
struct PropRobust {
  explicit PropRobust(int on) { set_prop_robust(on); }
  ~PropRobust() { set_prop_robust(-1); }
};

// MILP_PROP_ROBUST_DD likewise.
struct PropRobustDd {
  explicit PropRobustDd(int on) { set_prop_robust_dd(on); }
  ~PropRobustDd() { set_prop_robust_dd(-1); }
};

}  // namespace

// The default: on when the environment does not set MILP_PROP_ROBUST (since T-0490; read once per process).
TEST(prop_robust_default_on) {
  if (std::getenv("MILP_PROP_ROBUST") != nullptr) return;
  CHECK(prop_robust_enabled());
  set_prop_robust(0);
  CHECK(!prop_robust_enabled());
  set_prop_robust(1);
  CHECK(prop_robust_enabled());
  set_prop_robust(-1);
  CHECK(prop_robust_enabled());
}

// A row a f - c z <= delta, met exactly at f = b, z = 1 (both fixed): it fails as computed, and not with `robust`.
TEST(prop_robust_row) {
  const double c = kA * kB, delta = std::fma(kA, kB, -c);
  REQUIRE(delta < -1e-3);
  ModelBuilder b;
  b.add_col("f", 0.0, kB, kB);
  b.add_col("z", 0.0, 1.0, 1.0, VarType::Binary);
  const Index r = b.add_row("r", -kInf, delta);
  b.add_coef(r, 0, kA);
  b.add_coef(r, 1, -c);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  for (int on = 0; on < 2; ++on) {
    DomainPropagator prop(p);
    prop.robust = on != 0;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    std::vector<Index> t;
    CHECK_EQ(prop.propagate(lb, ub, {0, 1}, t), on != 0);
  }
}

// The same sum in a linear conflict: the infeasibility test, and a bound (x = 1 meets the second one exactly).
TEST(prop_robust_linear_conflict) {
  const double c = kA * kB, delta = std::fma(kA, kB, -c);
  const std::vector<char> is_int = {0, 1, 1};
  for (int on = 0; on < 2; ++on) {
    PropRobust sw(on);
    Conflict q;
    q.idx = {0, 1}, q.val = {kA, -c}, q.rhs = delta;
    std::vector<double> lb = {kB, 1.0, 0.0}, ub = {kB, 1.0, 1.0};
    CHECK_EQ(propagate_conflict(q, is_int, lb, ub, nullptr, nullptr), on != 0);
    q.idx = {0, 1, 2}, q.val = {kA, -c, 0.008}, q.rhs = delta + 0.008;
    CHECK(propagate_conflict(q, is_int, lb, ub, nullptr, nullptr));
    CHECK_EQ(ub[2], on ? 1.0 : 0.0);
  }
}

// A row a f - c z + 10 x + 5 y <= 10 + delta, which x = y = 1 violates by 5 - delta and x = 1, y = 0 meets exactly.
// The failure's margin as computed, 5.0039, let the analysis drop y from the clause: "not x". On, both stay.
TEST(prop_robust_clause) {
  const double c = kA * kB, delta = std::fma(kA, kB, -c);
  ModelBuilder b;
  b.add_col("f", 0.0, kB, kB);
  b.add_col("z", 0.0, 1.0, 1.0, VarType::Binary);
  b.add_col("x", 0.0, 0.0, 1.0, VarType::Binary);
  b.add_col("y", 0.0, 0.0, 1.0, VarType::Binary);
  const Index r = b.add_row("r", -kInf, 10.0 + delta);
  b.add_coef(r, 0, kA);
  b.add_coef(r, 1, -c);
  b.add_coef(r, 2, 10.0);
  b.add_coef(r, 3, 5.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  for (int on = 0; on < 2; ++on) {
    PropRobust sw(on);
    DomainPropagator prop(p);
    prop.robust = on != 0;
    BoundTrail trail;
    trail.init(p.num_cols(), 100);
    prop.trail = &trail;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    for (Index j : {2, 3}) {
      ++trail.level;
      lb[j] = 1.0;
      trail.push(j, false, 1.0, BoundTrail::kDecision);
    }
    std::vector<Index> t;
    if (!CHECK(!prop.propagate(lb, ub, {2, 3}, t))) continue;
    std::vector<Conflict> out;
    analyze_propagation_conflict(trail, prop.rows(), prop.row_lb(), prop.row_ub(), p.is_int, p.col_lb, p.col_ub, 100, 1,
                                 out);
    if (!CHECK_EQ(out.size(), static_cast<size_t>(1))) continue;
    CHECK(out[0].violated_by({kB, 1.0, 1.0, 1.0}));
    CHECK_EQ(out[0].violated_by({kB, 1.0, 1.0, 0.0}), on == 0);
  }
}

// MILP_PROP_ROBUST_DD (T-0569) on near_parallel 1430005 #8885's presolved row (T-0567): at x1 = x2 = 50917797, x0 in
// [913905515, 913905518], x0 = 913905518.0176 in exact arithmetic, so the node holds no integer point. The plain slack
// closes it; the robust one (1.35 for a rounding of 2.2e-4) fixes x0 at 913905518 and keeps it; the recheck closes it.
TEST(prop_robust_dd_near_parallel8885) {
  constexpr double c1 = 602949.9999999404, c2 = -602950.0, rhs = 1827811033.0001976, x12 = 50917797.0;
  // In exact arithmetic x0 = 913905518 misses the row by -0.0351: 2 x0 - rhs (exact by Sterbenz) + c1 x12 + c2 x12
  // (c1 x12 = p + pe exactly; p + c2 x12 exact by Sterbenz, c2 x12 an integer below 2^53).
  {
    const double p = c1 * x12, pe = std::fma(c1, x12, -p);
    const double miss = (2.0 * 913905518.0 - rhs) + (p + c2 * x12) + pe;
    CHECK(miss < -0.035 && miss > -0.0352);
  }
  ModelBuilder b;
  b.add_col("x0", 0.0, 913905515.0, 913905518.0, VarType::Integer);
  b.add_col("x1", 0.0, x12, x12, VarType::Integer);
  b.add_col("x2", 0.0, x12, x12, VarType::Integer);
  const Index r = b.add_row("r", rhs, rhs);
  b.add_coef(r, 0, 2.0);
  b.add_coef(r, 1, c1);
  b.add_coef(r, 2, c2);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  for (int mode = 0; mode < 3; ++mode) {  // plain, robust, robust with the recheck
    PropRobustDd sw(mode == 2 ? 1 : 0);
    DomainPropagator prop(p);
    prop.robust = mode != 0;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    std::vector<Index> t;
    const bool ok = prop.propagate(lb, ub, {0, 1, 2}, t);
    CHECK_EQ(ok, mode == 1);
    if (mode == 1) {
      CHECK_EQ(lb[0], 913905518.0);
      CHECK_EQ(ub[0], 913905518.0);
    }
    CHECK_EQ(prop.dd_rechecks > 0, mode == 2);
  }
}

// The recheck keeps what holds: kA f - c z + x <= delta with f = kB, z = 1 fixed and x integer in [0, 10] is met
// exactly at x = 0 (kA kB - c = delta, see the top). As computed the residual of x is 0, so the plain slack bounds x by
// floor(delta + 1e-6) = -1 (and the row as computed fails at x = 0: the plain form closes the node); the robust slack
// keeps x <= 1; the recheck gives x <= 0, the true bound.
TEST(prop_robust_dd_keeps_valid) {
  const double c = kA * kB, delta = std::fma(kA, kB, -c);
  REQUIRE(delta < -1e-3);
  ModelBuilder b;
  b.add_col("f", 0.0, kB, kB);
  b.add_col("z", 0.0, 1.0, 1.0, VarType::Binary);
  b.add_col("x", 0.0, 0.0, 10.0, VarType::Integer);
  const Index r = b.add_row("r", -kInf, delta);
  b.add_coef(r, 0, kA);
  b.add_coef(r, 1, -c);
  b.add_coef(r, 2, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  for (int mode = 0; mode < 3; ++mode) {
    PropRobustDd sw(mode == 2 ? 1 : 0);
    DomainPropagator prop(p);
    prop.robust = mode != 0;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    std::vector<Index> t;
    const bool ok = prop.propagate(lb, ub, {0, 1, 2}, t);
    CHECK_EQ(ok, mode != 0);
    if (mode == 1) CHECK_EQ(ub[2], 1.0);
    if (mode == 2) CHECK_EQ(ub[2], 0.0);
  }
}

// #4934 itself: the node y0 = y1 = 0, y2 = 1 holds the planted optimum. Its verdict with the switch off depends on
// the platform (see above) and is only printed. Then the solves: -6. (This process solves with the
// local search that finds -6 first in some modes; tests/cli/test_regressions.py runs the fuzz's MILP_LMIP=0.)
TEST(prop_robust_conflict4934) {
  const Model m = read_mps(regression_file("t0459_conflict4934.mps"));
  std::vector<double> xs;
  std::ifstream in(regression_file("t0459_conflict4934.sol"));
  for (double v; in >> v;) xs.push_back(v);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  REQUIRE(static_cast<Index>(xs.size()) == p.num_cols());
  // on: 0 plain, 1 robust, 2 robust with MILP_PROP_ROBUST_DD (T-0569): the bounds the recheck accepts on these rows
  // keep the optimum too.
  for (int on = 0; on < 3; ++on) {
    PropRobustDd dd(on == 2 ? 1 : 0);
    DomainPropagator prop(p);
    prop.continuous = true;
    prop.robust = on != 0;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    ub[0] = ub[1] = 0.0;
    lb[2] = 1.0;
    std::vector<Index> t;
    const bool ok = prop.propagate(lb, ub, {0, 1, 2}, t);
    if (!on) {
      std::printf("  MILP_PROP_ROBUST off: the node that holds the optimum %s\n", ok ? "stays open" : "fails");
      continue;
    }
    if (on == 2) std::printf("  MILP_PROP_ROBUST_DD: %lld rechecks, %lld tighter\n", prop.dd_rechecks, prop.dd_tighter);
    if (!CHECK(ok)) continue;
    for (Index j = 0; j < p.num_cols(); ++j) {
      CHECK(xs[j] >= lb[j] - 1e-6);
      CHECK(xs[j] <= ub[j] + 1e-6);
    }
  }
  PropRobust sw(1);
  for (int det = 0; det < 2; ++det) {
    for (int threads = 1; threads <= 2; ++threads) {
      SolverParams params;
      params.verbosity = 0;
      params.presolve = false;
      params.deterministic = det != 0;
      params.threads = threads;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -6.0, 1e-6);
    }
  }
}
