// MILP_OBJ_EXACT (T-0426; on, 0: the plain sum): the final report's objective is the point's, summed error-free. Models whose
// objective is the small rest of large terms that cancel, so the plain sum is off by the large terms' rounding.

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 0.0;
  p.time_limit = 30.0;
  return p;
}

// min 0.1546 + 8348.47 a - 8348.47 b + 2 y + 3 z, a = b fixed at -773742327.6443024: the two terms of 6.5e12 (an ulp
// of 9.8e-4 and products with a rest) cancel exactly, so the optimum is 0.1546 + 2 (y = 1).
Model cancelling(bool maximize) {
  Model m = read_lp_string(
      "Minimize\n obj: 8348.47 a - 8348.47 b + 2 y + 3 z\n"
      "Subject To\n c1: y + z >= 1\n c2: a + y + z <= 0\n"
      "Bounds\n a = -773742327.6443024\n b = -773742327.6443024\n y <= 5\n z <= 5\n"
      "Generals\n y z\nEnd\n");
  m.obj_offset = 0.1546;
  if (maximize) {
    m.sense = ObjSense::Maximize;
    m.obj_offset = -m.obj_offset;
    for (double& c : m.obj) c = -c;
  }
  return m;
}

}  // namespace

// Products that are not representable, each term against its negative in another place, and a rest known exactly.
TEST(obj_exact_sum) {
  std::mt19937_64 rng(426);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int rep = 0; rep < 50; ++rep) {
    const int pairs = 1 + static_cast<int>(rng() % 20);
    const bool quad = rep % 2 == 1;
    const double mag = std::pow(10.0, static_cast<double>(rng() % 7));
    ModelBuilder b;
    std::vector<double> x;
    auto add = [&](double cost, double value) {
      x.push_back(value);
      return b.add_col("x" + std::to_string(x.size()), cost, -kInf, kInf);
    };
    struct Term {
      double c, v;
    };
    std::vector<Term> terms;
    for (int k = 0; k < pairs; ++k) {
      const double c = mag * u(rng), v = 1e6 * u(rng);
      terms.push_back({c, v});
      terms.push_back({-c, v});
    }
    const double rest = static_cast<double>(1 + rng() % 1000000) / 1048576.0;  // exact, and no cancellation in it
    terms.push_back({rest, 1.0});
    std::shuffle(terms.begin(), terms.end(), rng);
    const double offset = std::ldexp(static_cast<double>(1 + rng() % 1000), 30);
    terms.push_back({-offset, 1.0});
    Objective o;
    o.offset = offset;
    for (const Term& t : terms) {
      o.cols.push_back(add(t.c, t.v));
      o.coefs.push_back(t.c);
    }
    const double v = 1e3 * u(rng), w = 1e3 * u(rng);
    const Index n = add(0.0, v);
    add(0.0, w), add(0.0, v), add(0.0, w);
    Model m = b.build();
    m.obj_offset = offset;
    m.objectives.push_back(o);
    if (quad) {  // q x_i x_j against -q x_k x_l with the same two values, and q/2 x_i^2 likewise
      const double q = mag * u(rng);
      m.add_q(n + 1, n, q);
      m.add_q(n, n, q);
      m.add_q(n + 3, n + 2, -q);
      m.add_q(n + 2, n + 2, -q);
    }
    CHECK_NEAR(m.exact_objective_value(0, x), rest, 1e-12 * rest);
    CHECK_NEAR(m.exact_objective_value(1, x), rest, 1e-12 * rest);
  }
}

// A product whose rounding error nothing cancels: against a constant equal to the rounded product, that error is all
// that is left (in the test above every product meets its negative, and the errors cancel in pairs).
TEST(obj_exact_product_error) {
  std::mt19937_64 rng(429);
  std::uniform_real_distribution<double> u(1.0, 2.0);
  int inexact = 0, inexact_q = 0;
  for (int rep = 0; rep < 50; ++rep) {
    const double c = 8e3 * u(rng), v = -7e8 * u(rng);
    ModelBuilder b;
    b.add_col("x", c, -kInf, kInf);
    Model m = b.build();
    m.obj_offset = -(c * v);
    Objective o;
    o.cols = {0};
    o.coefs = {c};
    o.offset = m.obj_offset;
    m.objectives.push_back(o);
    const double want = std::fma(c, v, -(c * v));
    inexact += want != 0.0;
    CHECK(m.exact_objective_value(0, {v}) == want);
    CHECK(m.exact_objective_value(1, {v}) == want);

    // q x y: the error of q x, times y, and the error of that product by y.
    const double q = 8.0 * u(rng), x = 1e6 * u(rng), y = -1e6 * u(rng);
    const double qx = q * x, e1 = std::fma(q, x, -qx) * y, e2 = std::fma(qx, y, -(qx * y));
    ModelBuilder bq;
    bq.add_col("x", 0.0, -kInf, kInf);
    bq.add_col("y", 0.0, -kInf, kInf);
    Model mq = bq.build();
    mq.add_q(1, 0, q);
    mq.obj_offset = -(qx * y);
    inexact_q += e1 != 0.0 && e2 != 0.0;
    CHECK_NEAR(mq.exact_objective_value(0, {x, y}), e1 + e2, 1e-12);
  }
  CHECK(inexact > 40);
  CHECK(inexact_q > 40);
}

TEST(obj_exact_reported_value) {
  const Model m = cancelling(false);
  const std::vector<double> x = {-773742327.6443024, -773742327.6443024, 1.0, 0.0};
  const double plain = m.objective_value(x);
  CHECK(std::abs(plain - 2.1546) > 1e-6);
  {
    milp_test::ScopedEnv env("MILP_OBJ_EXACT", "0");
    CHECK(!Model::exact_objective_report());
    CHECK(m.reported_objective(0, x, plain) == plain);
    env.set("MILP_OBJ_EXACT", "1");
    CHECK_NEAR(m.reported_objective(0, x, plain), 2.1546, 1e-12);
  }
  milp_test::ScopedEnv env("MILP_OBJ_EXACT", nullptr);  // the default
  CHECK(Model::exact_objective_report());
  CHECK_NEAR(m.reported_objective(0, x, plain), 2.1546, 1e-12);
  // A value right to 1e-12 stays, to the bit (an objective that equals its bound goes on equalling it).
  const double close = 2.1546 * (1.0 + 4e-13);
  CHECK(m.reported_objective(0, x, close) == close);
  // An infinite value, and a point that is too short: the value as given.
  std::vector<double> y = x;
  y[0] = std::numeric_limits<double>::infinity();
  CHECK(m.reported_objective(0, y, -7.0) == -7.0);
  y.resize(2);
  CHECK(m.reported_objective(0, y, -7.0) == -7.0);
}

// The whole solve: with the switch on only the objective differs, and the callback's last one is the result's.
TEST(obj_exact_solve) {
  // Without MILP_OBJ_SHIFT, which shifts this model and then holds the Bound to the reported objective.
  milp_test::ScopedEnv unshifted("MILP_OBJ_SHIFT", "0");
  for (const bool maximize : {false, true}) {
    const Model m = cancelling(maximize);
    const double want = maximize ? -2.1546 : 2.1546;
    SolveResult r[2];
    double last[2] = {0.0, 0.0};
    for (int on = 0; on < 2; ++on) {
      milp_test::ScopedEnv env("MILP_OBJ_EXACT", on ? nullptr : "0");
      SolverParams p = quiet();
      p.on_incumbent = [&](const std::vector<double>&, double obj, double) {
        last[on] = obj;
        return false;
      };
      r[on] = solve(m, p);
      REQUIRE(r[on].has_solution);
      CHECK(last[on] == r[on].objective);
    }
    CHECK(r[0].status == r[1].status);
    CHECK(r[0].x == r[1].x);
    CHECK(r[0].bound == r[1].bound);  // the Bound stays, also where the objective now lies beyond it
    CHECK(r[0].stats.nodes == r[1].stats.nodes);
    CHECK(r[0].objective == m.objective_value(r[0].x));
    CHECK_NEAR(r[1].objective, want, 1e-12);
  }
}

// Several objectives: the values reported are exact, the stages (their rows) as without the switch.
TEST(obj_exact_multi_objective) {
  Model m = cancelling(false);
  m.obj_priority = 2;
  Objective o;
  o.name = "second";
  o.cols = {0, 1, 3};
  o.coefs = {8348.47, -8348.47, -1.0};
  o.offset = 0.3;
  o.priority = 1;
  m.objectives.push_back(o);
  SolveResult r[2];
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_OBJ_EXACT", on ? nullptr : "0");
    r[on] = solve(m, quiet());
    REQUIRE(r[on].has_solution);
    REQUIRE(r[on].objective_values.size() == 2u);
  }
  CHECK(r[0].status == r[1].status);
  CHECK(r[0].x == r[1].x);
  CHECK(r[0].objective_values[0] == m.objective_value(0, r[0].x));
  CHECK(r[0].objective_values[1] == m.objective_value(1, r[0].x));
  CHECK_NEAR(r[1].objective, 0.1546 + 2.0 * r[1].x[2] + 3.0 * r[1].x[3], 1e-12);
  CHECK(r[1].objective_values[0] == r[1].objective);
  CHECK_NEAR(r[1].objective_values[1], 0.3 - r[1].x[3], 1e-12);
}
