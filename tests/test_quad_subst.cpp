// MILP_QP_SUBST (T-1013, solver/quad_subst.hpp): a quadratic objective that is convex only on the rows, solved with the
// equations of its columns without a square put into their cross terms.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/qp/qp.hpp"
#include "milp/solver/quad_subst.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 1e-6;
  p.time_limit = 10.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// x_0 .. x_(n+1) with x_0 = 1, x_(n+1) = 2 and x_k >= 3 in the middle, u_k free:
//   min x_0^2 + x_(n+1)^2 + sum 2 x_k^2 - x_k x_(k+1) + h/2 x_k u_k + x_k,  h u_k = 2 x_k - x_(k-1) - x_(k+1) + h.
// The shape of QPLIB_8515: no u_k^2, so Q is not positive semidefinite; on the rows the term is
// x_k (2 x_k - x_(k-1) - x_(k+1) + h) / 2. direct: that objective, written in x.
Model chain(int n, double h, bool direct, bool maximize = false) {
  ModelBuilder b;
  const double sense = maximize ? -1.0 : 1.0;
  for (int k = 0; k <= n + 1; ++k) {
    const double lb = k == 0 ? 1.0 : k == n + 1 ? 2.0 : k == (n + 1) / 2 ? 3.0 : -kInf;
    const bool end = k == 0 || k == n + 1;
    b.add_col("x" + std::to_string(k), sense * (end ? 0.0 : 1.0 + (direct ? h / 2.0 : 0.0)), lb, end ? lb : kInf);
  }
  for (int k = 1; k <= n; ++k) b.add_col("u" + std::to_string(k), 0.0, -kInf, kInf);
  for (int k = 1; k <= n; ++k) {
    b.add_row("r" + std::to_string(k), h, h);  // h u - 2 x_k + x_(k-1) + x_(k+1) = h
    b.add_coef(k - 1, n + 1 + k, h);
    b.add_coef(k - 1, k, -2.0), b.add_coef(k - 1, k - 1, 1.0), b.add_coef(k - 1, k + 1, 1.0);
  }
  Model m = b.build();
  if (maximize) m.sense = ObjSense::Maximize;
  m.add_q(0, 0, sense * 2.0), m.add_q(n + 1, n + 1, sense * 2.0);  // x_0^2 and x_(n+1)^2
  for (int k = 1; k <= n; ++k) {
    m.add_q(k, k, sense * 4.0), m.add_q(k, k + 1, -sense);
    if (direct) {
      m.add_q(k, k, sense * 2.0), m.add_q(k, k - 1, -sense * 0.5), m.add_q(k, k + 1, -sense * 0.5);
    } else {
      m.add_q(k, n + 1 + k, sense * h / 2.0);
    }
  }
  return m;
}

}  // namespace

// QPLIB_8515 in small: with tiny u columns (MILP_COL_UNIT_QUAD brings them to ordinary units, where the
// cross term is no rounding error) and with ordinary ones, the minimum and the maximum: OPTIMAL at the value of the
// objective written in x, proven by the duals (MILP_QP_BOUND). The duals are the model's own.
TEST(quad_subst_chain) {
  milp_test::ScopedEnv env;
  env.set("MILP_COL_UNIT_QUAD", nullptr).set("MILP_QP_BOUND", nullptr);
  const int n = 20;
  for (const double h : {std::ldexp(1.0, -26), 1.0}) {
    for (const bool maximize : {false, true}) {
      env.set("MILP_QP_SUBST", "0");
      const SolveResult want = solve(chain(n, h, true, maximize), quiet());
      REQUIRE(want.status == Status::Optimal);
      env.set("MILP_QP_SUBST", nullptr);
      CHECK(quad_subst_enabled());  // unset: on (T-1016)
      const Model m = chain(n, h, false, maximize);
      const SolveResult r = solve(m, quiet());
      std::printf("  h %.3g%s: %s %.10g, bound %.10g (%.10g)\n", h, maximize ? ", max" : "", to_string(r.status),
                  r.objective, r.bound, want.objective);
      CHECK(r.status == Status::Optimal);
      const double size = std::max(1.0, std::abs(want.objective)), sense = maximize ? -1.0 : 1.0;
      CHECK_NEAR(r.objective, want.objective, 1e-6 * size);
      CHECK_NEAR(r.objective, m.objective_value(r.x), 1e-9 * size);
      CHECK(sense * (want.objective - r.bound) >= -1e-6 * size);
      CHECK_NEAR(r.bound, r.objective, 2e-6 * size);
      // Stationarity: gradient = A'y + d, and d = 0 in the free columns.
      REQUIRE(r.has_duals);
      const SparseMatrix Q = m.q_lower();
      std::vector<double> g = m.obj;
      for (Index j = 0; j < m.num_cols(); ++j) {
        for (Index k = Q.begin(j); k < Q.end(j); ++k) {
          g[Q.index[k]] += Q.value[k] * r.x[j];
          if (Q.index[k] != j) g[j] += Q.value[k] * r.x[Q.index[k]];
        }
        for (Index k = m.A.begin(j); k < m.A.end(j); ++k) g[j] -= m.A.value[k] * r.row_dual[m.A.index[k]];
      }
      for (Index j = 0; j < m.num_cols(); ++j) {
        CHECK_NEAR(g[j], r.reduced_cost[j], 1e-5);
        if (!std::isfinite(m.col_lb[j])) CHECK(std::abs(g[j]) <= 1e-5);
      }
    }
  }
}

// The point of the solve with the equations put in is not lost to the solve that follows where its objective moved (T-1016):
//   min x^2 + y^2 + 2 h x u,  h u + y = 0,  1000 <= x <= 1e9,  that is (x - y)^2, optimum 0.
// The terms cancel (x of the point is about 1e8), and their plain sum is 2.6 off. As it is popso takes the model for
// nonconvex: at node limit 0 the second solve ends NODE_LIMIT with 998001, which was the answer for both h. With h = 1 the
// objective summed without rounding has not moved; with the tiny unit the solve in ordinary units has the plain sum in its
// bound, so the model is still solved again.
TEST(quad_subst_keeps_the_first_point) {
  milp_test::ScopedEnv env;
  env.set("MILP_COL_UNIT_QUAD", nullptr).set("MILP_QP_BOUND", nullptr).set("MILP_QP_SUBST", nullptr);
  for (const double h : {1.0, std::ldexp(1.0, -20)}) {
    for (const bool maximize : {false, true}) {
      const double sense = maximize ? -1.0 : 1.0;
      ModelBuilder b;
      b.add_col("x", 0.0, 1000.0, 1e9), b.add_col("y", 0.0, -kInf, kInf), b.add_col("u", 0.0, -kInf, kInf);
      b.add_row("r", 0.0, 0.0);
      b.add_coef(0, 1, 1.0), b.add_coef(0, 2, h);
      Model m = b.build();
      if (maximize) m.sense = ObjSense::Maximize;
      m.add_q(0, 0, sense * 2.0), m.add_q(1, 1, sense * 2.0), m.add_q(0, 2, sense * 2.0 * h);
      SolverParams p = quiet();
      p.node_limit = 0;
      const SolveResult r = solve(m, p);
      std::printf("  h %.3g%s: %s %.10g, bound %.10g\n", h, maximize ? ", max" : "", to_string(r.status), r.objective, r.bound);
      CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, 0.0, 1e-3);
      CHECK(sense * r.bound <= 1e-3);
    }
  }
}

// The substitution alone: what the convexity test says before and after, and the models it leaves as they are.
TEST(quad_subst_rules) {
  const Logger log(0);
  const double tiny = std::ldexp(1.0, -26);
  Model out;
  const ConvexityResult small = check_convexity(chain(6, tiny, false).q_lower(), true);
  CHECK(small.convex && small.perturbed);  // taken for a rounding error
  CHECK(!check_convexity(chain(6, 1.0, false).q_lower(), true).convex);
  for (const double h : {tiny, 1.0}) {
    const Model m = chain(6, h, false);
    const QuadSubstitution s = substitute_cross_terms(m, &out, log);
    CHECK(s.cols.size() == 6);
    const ConvexityResult cv = check_convexity(out.q_lower(), true);
    CHECK(cv.convex && !cv.perturbed);
    // The same objective on the rows.
    std::vector<double> x = {1.0, -2.0, 0.5, 3.0, 4.0, -1.0, 2.5, 2.0};
    for (int k = 1; k <= 6; ++k) x.push_back((2.0 * x[k] - x[k - 1] - x[k + 1] + h) / h);
    REQUIRE(m.violation(x).row <= 1e-9);
    CHECK_NEAR(out.objective_value(x), m.objective_value(x), 1e-9);
  }
  // No equation (an inequality is none), two such columns in one term, a term that stays indefinite with its equation, a
  // convex model as it is, logical constraints.
  Model m = chain(6, 1.0, false);
  m.row_ub[2] = kInf;
  CHECK(!substitute_cross_terms(m, &out, log).active());
  m = chain(6, 1.0, false);
  m.add_q(8, 9, 1.0);
  CHECK(!substitute_cross_terms(m, &out, log).active());
  m = chain(6, 1.0, false);
  for (double& v : m.q_val) v = -v;
  CHECK(!substitute_cross_terms(m, &out, log).active());
  CHECK(!substitute_cross_terms(chain(6, 1.0, true), &out, log).active());
  m = chain(6, 1.0, false);
  m.sos.push_back({"s", 1, {1, 2}, {1.0, 2.0}});
  CHECK(!substitute_cross_terms(m, &out, log).active());
}
