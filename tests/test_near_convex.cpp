// MILP_NEAR_CONVEX (T-1361, solver/near_convex.hpp): a quadratic form that is convex only with a raised diagonal is not
// taken as convex. The models are small, by hand, with their optima; with the switch at 0 most of them get a wrong
// OPTIMAL or INFEASIBLE, which is said here and not tested.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/qp/qp.hpp"
#include "milp/solver/near_convex.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolverParams quiet(int threads) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = threads == 1;
  p.time_limit = 300.0;  // one case needs 130 to 200 nodes: more than 30 s on a slow machine or with a sanitizer (T-1441)
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// x^2 - 2.000001 x y + y^2 = (x - y)^2 - 1e-6 x y: -100 at x = y = 10,000, and 0 is the least value of the raised form.
const char* const kForm = "x ^2 - 2.000001 x * y + y ^2";

std::string whole_pair(const std::string& cost, const std::string& rows, const std::string& binaries) {
  return "Minimize\n cost: " + cost + "\nSubject To\n" + rows + "Bounds\n 0 <= x <= 10000\n 0 <= y <= 10000\nGenerals\n x y\n" +
         (binaries.empty() ? "" : "Binaries\n " + binaries + "\n") + "End\n";
}

struct Case {
  std::string name, text;
  double optimum;
};

std::vector<Case> cases() {
  const std::string form = kForm;
  std::vector<Case> all;
  // Whole columns, the objective: -100 / 2 (off: OPTIMAL -49.90005).
  all.push_back({"objective", whole_pair("[ " + form + " ] / 2", " pair: x + y >= 0\n", ""), -50.0});
  // The row: 1e-6 x y >= 80 + (x - y)^2 (off: INFEASIBLE).
  all.push_back({"row", whole_pair("x + y", " near: [ " + form + " ] <= -80\n", ""), 17890.0});
  // The same, written as >= and maximized.
  all.push_back({"row, other side",
                 "Maximize\n cost: - x - y\nSubject To\n near: [ - x ^2 + 2.000001 x * y - y ^2 ] >= 80\nBounds\n"
                 " 0 <= x <= 10000\n 0 <= y <= 10000\nGenerals\n x y\nEnd\n",
                 -17890.0});
  // Continuous columns beside a binary (off: OPTIMAL 0).
  all.push_back({"objective beside a binary",
                 "Minimize\n cost: 5 z + [ " + form + " ] / 2\nSubject To\n openx: x - 10000 z <= 0\n openy: y - 10000 z <= 0\n"
                 "Bounds\n 0 <= x <= 10000\n 0 <= y <= 10000\nBinaries\n z\nEnd\n",
                 -45.0});
  // Both objectives maximized, with the opposite signs.
  all.push_back({"objective, maximized",
                 "Maximize\n cost: [ - x ^2 + 2.000001 x * y - y ^2 ] / 2\nSubject To\n pair: x + y >= 0\nBounds\n"
                 " 0 <= x <= 10000\n 0 <= y <= 10000\nGenerals\n x y\nEnd\n",
                 50.0});
  all.push_back({"objective beside a binary, maximized",
                 "Maximize\n cost: - 5 z + [ - x ^2 + 2.000001 x * y - y ^2 ] / 2\nSubject To\n openx: x - 10000 z <= 0\n"
                 " openy: y - 10000 z <= 0\nBounds\n 0 <= x <= 10000\n 0 <= y <= 10000\nBinaries\n z\nEnd\n",
                 45.0});
  // z = 1 gives the row up for 20,000 (off: OPTIMAL 20000).
  all.push_back({"row with a way out", whole_pair("x + y + 20000 z", " near: - 100 z + [ " + form + " ] <= -80\n", "z"), 17890.0});
  // Continuous, beside a quadratic row (off: OPTIMAL 0).
  all.push_back({"continuous beside a row",
                 "Minimize\n cost: [ 2 x ^2 - 4.000002 x * y + 2 y ^2 ] / 2\nSubject To\n idle: [ x ^2 + y ^2 ] <= 300000000\n"
                 "Bounds\n 0 <= x <= 10000\n 0 <= y <= 10000\nEnd\n",
                 -100.0});
  // A defect of 4.5e-8, seen by the tangent at the conic method's point (off: OPTIMAL -5.2045). With d = x - y and
  // x = 100,000 the row is d^2 + 0.009 d <= 904.
  all.push_back({"tangent at the conic point",
                 "Minimize\n cost: y - x + 5 z\nSubject To\n near: - 100 z + [ x ^2 - 2.00000009 x * y + y ^2 ] <= 4\nBounds\n"
                 " 0 <= x <= 100000\n 0 <= y <= 100000\nBinaries\n z\nEnd\n",
                 -30.062093});
  // The tangent at the bounds' point nearest 0, which a product brings to x = 10, y = 0 (off: INFEASIBLE). The pair as
  // above with x - y >= 10: -1000 - 30.062093; the product: k = 1, r = 2, 3.5.
  all.push_back({"tangent at the bounds' point",
                 "Minimize\n cost: y - 1.01 x + r + 1.5 k\nSubject To\n near: [ x ^2 - 2.00000009 x * y + y ^2 ] <= 4\n"
                 " apart: x - y >= 10\n prod: [ k * r ] = 2\nBounds\n 0 <= x <= 100000\n 0 <= y <= 100000\n 0 <= r <= 4\n"
                 " 1 <= k <= 100000\nGenerals\n k\nEnd\n",
                 -1026.562093});
  return all;
}

// The conic form of a row is F'F, and what is left of the diagonal below 0 is dropped if it is at most 1e-7 of it
// (conic/relaxation.cpp): the cone is smaller than the row, and with the switch at 0 a continuous model's OPTIMAL, the
// certificate cuts and a leaf's INFEASIBLE take the one for the other (T-1366). The row here is (x - y)^2 <= 4 + 9e-8 x y.
// At x = 100,000 it holds up to x - y = 30.062093, where d^2 + 0.009 d = 904, and its conic form up to 2.0045.
std::vector<Case> conic_cases() {
  const auto model = [](const std::string& cost, const std::string& rows, int ball) {
    std::string text = "Minimize\n cost: " + cost, sum, bounds;
    for (int k = 1; k <= ball; ++k) {
      const std::string u = "u" + std::to_string(k);
      text += " - " + u;
      sum += (k > 1 ? " + " : "") + u + " ^2";
      bounds += " " + u + " <= 1\n";
    }
    text += "\nSubject To\n near: [ x ^2 - 2.00000009 x * y + y ^2 ] <= 4\n" + rows;
    if (ball > 0) text += " ball: [ " + sum + " ] <= 1\n";
    text += "Bounds\n 0 <= x <= 100000\n 0 <= y <= 100000\n" + bounds;
    return text + (rows.empty() ? "" : "Binaries\n z\n") + "End\n";
  };
  const double d = 30.062093;
  const std::string binary = "y - 1.01 x + 20 z", apart = " apart: x - y + z >= 10\n";
  return {
      {"continuous, along the row", model("y - x", "", 0), -d},                                      // off: OPTIMAL -2
      {"continuous", model("y - 1.01 x", "", 0), -1000.0 - d},                                       // off: OPTIMAL -1001.9955
      {"a binary lifts the other row", model(binary, " far: x - y + 10 z >= 10\n", 0), -1000.0 - d},  // off: OPTIMAL -983.2315
      {"no point in the conic form", model(binary, apart, 0), -1000.0 - d},                          // off: INFEASIBLE
      {"beside a ball of 36", model(binary, apart, 36), -1006.0 - d},                                // off: INFEASIBLE
      {"beside a ball of 16", model(binary, apart, 16), -1004.0 - d},                                // off: INFEASIBLE
  };
}

// The activity of row i, or of the objective (-1), at x.
double value(const Model& m, Index i, const std::vector<double>& x) {
  if (i < 0) return m.objective_value(x);
  double a = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      if (m.A.index[k] == i) a += m.A.value[k] * x[j];
    }
  }
  for (size_t k = 0; k < m.qr_val.size(); ++k) {
    if (m.qr_row[k] == i) a += m.qr_val[k] * x[m.qr_i[k]] * x[m.qr_j[k]];
  }
  return a;
}

// The tangent of row i at z, at the point x: what an outer approximation puts in the row's place.
double tangent(const Model& m, Index i, const std::vector<double>& z, const std::vector<double>& x) {
  double a = value(m, i, x);
  for (size_t k = 0; k < m.qr_val.size(); ++k) {
    if (m.qr_row[k] != i) continue;
    const Index p = m.qr_i[k], q = m.qr_j[k];
    a -= m.qr_val[k] * (x[p] - z[p]) * (x[q] - z[q]);
  }
  return a;
}

// The right optimum with the switch, with 1 thread and with the race of 2.
void check_right(const std::vector<Case>& all) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1");
  for (const Case& c : all) {
    const Model m = read_lp_string(c.text);
    const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    for (const int threads : {1, 2}) {
      const SolveResult r = solve(m, quiet(threads));
      std::printf("  %s, %d threads: %s %.10g, bound %.10g (%.10g), %lld nodes\n", c.name.c_str(), threads,
                  to_string(r.status), r.objective, r.bound, c.optimum, static_cast<long long>(r.stats.nodes));
      const double tol = 1.1e-4 * std::abs(c.optimum);
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK(static_cast<Index>(r.x.size()) == m.num_cols());
      CHECK_NEAR(r.objective, c.optimum, tol);
      CHECK_NEAR(r.objective, m.objective_value(r.x), 1e-9 * std::abs(c.optimum));
      CHECK(sense * (r.bound - c.optimum) <= 1e-6 * std::abs(c.optimum));
      // The rows by the program's own rule, summed without rounding error (solver/quad_answer.hpp): 1e-6 plus 4 ulp of the
      // row's largest term. At x = 100,000 the row `near` has terms of 2e10 and a side of 4: a plain sum of them is a
      // multiple of 1.9e-6, and says 3.8e-6 of a point that misses by less than 1e-6 (T-1427).
      const QuadAnswer q = check_quad_answer_twice(m, r.x);
      if (!CHECK(q.holds())) {
        std::fprintf(stderr, "    case \"%s\", %d threads, seed %u: %s\n", c.name.c_str(), threads, quiet(threads).seed,
                     q.text(m).c_str());
      }
    }
  }
}

}  // namespace

TEST(near_convex_right_answers) { check_right(cases()); }

TEST(near_convex_conic_form) { check_right(conic_cases()); }

// The measure of check_right at the point of the one failure seen (T-1427; 2 threads, 1 solve of 130): it misses the row
// by 5.9e-7, where a plain sum says 3.8e-6. With x 1e-6 lower the row is missed by 6.1e-5, and the measure says so.
TEST(near_convex_measure) {
  const Model m = read_lp_string(conic_cases()[1].text);
  const double x = 99969.827130197067, y = 99999.889190118905;
  CHECK(check_quad_answer_twice(m, {x, y}).holds());
  const QuadAnswer missed = check_quad_answer_twice(m, {x - 1e-6, y});
  CHECK(!missed.holds());
  CHECK_NEAR(missed.worst(), 6.07e-5, 1e-7);
  CHECK(missed.text(m).find("near") != std::string::npos);
}

// The chords make the objective all but flat along x = y, and the tree of quadratic programs does not settle its one node:
// the split form decides (found on T-1361's set; NUMERIC before).
TEST(near_convex_unsettled_chords) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1");
  const Model m = read_lp_string(
      "Minimize\n cost: 0.006252 z + 0.125 x - 0.125 y + [ x ^2 - 2.000000006 x * y + y ^2 ] / 2\nSubject To\n"
      " openx: x - 30 z <= 0\n openy: y - 30 z <= 0\nBounds\n 0 <= x <= 30\n 0 <= y <= 30\nBinaries\n z\nEnd\n");
  // With y = 30 and x = 30 - s: 0.006252 - 0.125 s + s^2 / 2 - 3e-9 * 30 (30 - s), least at s = 0.125 - 9e-8.
  const double s = 0.125 - 9e-8, optimum = 0.006252 - 0.125 * s + 0.5 * s * s - 9e-8 * (30.0 - s);
  for (const int threads : {1, 2}) {
    const SolveResult r = solve(m, quiet(threads));
    std::printf("  %d threads: %s %.10g, bound %.10g (%.10g)\n", threads, to_string(r.status), r.objective, r.bound, optimum);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, optimum, 1.1e-6);
    CHECK(r.bound <= optimum + 1e-9);
  }
}

// The chords leave the gap open, and without spatial branch-and-bound the split form ends NONCONVEX with no bound of its own:
// the answer keeps the bound of the first solve, in either sense (obj-081 of T-1361's set; the review found the maximization
// with its bound on the point, a gap of 0). The pair a, b is worth 1e-6 * 1000^2 = 1 at a = b = 1000. The pair c, d at c = 99,
// d = 100 is worth -0.5 + 1.5 and 1e-8 * 9900 - 1.25e-7 * 199 more; c = 98 gives 8.75e-7 less.
TEST(near_convex_bound_without_spatial) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1").set("MILP_SPATIAL", "0");
  const std::string rest =
      "\nSubject To\n idle0: a + b >= 0\n idle1: c + d >= 0\nBounds\n 0 <= a <= 1000\n 0 <= b <= 1000\n 0 <= c <= 100\n"
      " 0 <= d <= 100\nGenerals\n a b c d\nEnd\n";
  const double best = 2.000074125;
  for (const double sense : {1.0, -1.0}) {
    const Model m = read_lp_string(
        (sense > 0.0 ? "Minimize\n cost: 1.500000125 c - 1.499999875 d + [ 10 a ^2 - 20.000002 a * b + 10 b ^2 + c ^2 "
                       "- 2.00000002 c * d + d ^2 ] / 2"
                     : "Maximize\n cost: - 1.500000125 c + 1.499999875 d + [ - 10 a ^2 + 20.000002 a * b - 10 b ^2 - c ^2 "
                       "+ 2.00000002 c * d - d ^2 ] / 2") +
        rest);
    // The columns in the order of the objective: c, d, a, b.
    REQUIRE(std::abs(m.objective_value({99.0, 100.0, 1000.0, 1000.0}) + sense * best) <= 1e-8);
    const SolveResult r = solve(m, quiet(1));
    std::printf("  %s: %s %.10g, bound %.10g (%.10g)\n", sense > 0.0 ? "min" : "max", to_string(r.status), r.objective, r.bound,
                -sense * best);
    CHECK(r.status == Status::NonConvex);
    CHECK(std::isfinite(r.bound));
    CHECK(sense * r.bound <= -best + 1e-8);
  }
}

// The same form in a continuous model, whose tangents at the conic method's point are the fault without the conic form's
// own claim (MILP_CONIC=0; off: the first LP stands at -2.0045). No wrong answer; right it is -30.0621.
TEST(near_convex_continuous_row) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1").set("MILP_CONIC", "0");
  const Model m = read_lp_string(
      "Minimize\n cost: y - x\nSubject To\n near: [ x ^2 - 2.00000009 x * y + y ^2 ] <= 4\nBounds\n 0 <= x <= 100000\n"
      " 0 <= y <= 100000\nEnd\n");
  const SolveResult r = solve(m, quiet(1));
  CHECK(r.status != Status::Infeasible);
  CHECK(r.bound <= -30.062);
  if (r.status == Status::Optimal) CHECK_NEAR(r.objective, -30.062093, 4e-3);
}

// The tangent at x = y = 0 of the row as given says 0 <= -80 and cuts off every point, x = y = 10,000 among them, where the
// row is -100. Of the row that the switch puts in its place no tangent cuts that point off.
TEST(near_convex_tangent_side) {
  const Model m = read_lp_string(whole_pair("x + y", std::string(" near: [ ") + kForm + " ] <= -80\n", ""));
  const std::vector<double> feasible = {10000.0, 10000.0};
  REQUIRE(value(m, 0, feasible) <= -80.0);
  CHECK(tangent(m, 0, {0.0, 0.0}, feasible) > -80.0);
  NearConvex nc(m);
  REQUIRE(nc.active());
  CHECK(!nc.objective());
  const Model g = nc.rewrite(m, m.col_lb, m.col_ub, 1e-7, 5e-5);
  CHECK(nc.split() == 1);
  CHECK(g.num_cols() == 3);
  REQUIRE(g.num_rows() == 2);
  const std::vector<double> x = nc.extend(feasible);
  REQUIRE(x.size() == 3);
  for (const double a : {0.0, 1.0, 5000.0, 8945.0, 10000.0}) {
    for (const double b : {0.0, 3.0, 8945.0, 9999.0}) {
      CHECK(tangent(g, 0, nc.extend({a, b}), x) <= g.row_ub[0] + 1e-6);
    }
  }
}

// Forms of random rank with a defect of 1e-9 to 1e-6, as the objective and as a row of either side, over whole, binary,
// fixed, semi-continuous, continuous and unbounded columns: a point of the model is one of the new model with an objective
// that is not worse, and the forms of the new model need no raise but in the rows of the new columns.
TEST(near_convex_is_a_relaxation) {
  std::mt19937 rng(1361);
  const auto real = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  const auto whole = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  int active = 0, split = 0, chords = 0;
  for (int round = 0; round < 200; ++round) {
    const int n = whole(2, 7);
    const double range = std::pow(10.0, whole(0, 4)), sense = whole(0, 1) ? 1.0 : -1.0, dir = whole(0, 1) ? 1.0 : -1.0;
    ModelBuilder b;
    for (int j = 0; j < n; ++j) {
      const double lo = real(-range, range);
      const int kind = whole(0, 5);
      if (kind == 0) b.add_col("b" + std::to_string(j), real(-1, 1), 0.0, 1.0, VarType::Integer);
      else if (kind == 1) b.add_col("i" + std::to_string(j), real(-1, 1), std::floor(lo), std::floor(lo) + whole(1, 9), VarType::Integer);
      else if (kind == 2) b.add_col("f" + std::to_string(j), real(-1, 1), lo, lo);
      else if (kind == 3) b.add_col("s" + std::to_string(j), real(-1, 1), 1.0, 1.0 + range, VarType::SemiContinuous);
      else if (kind == 4) b.add_col("c" + std::to_string(j), real(-1, 1), lo, lo + range);
      else b.add_col("u" + std::to_string(j), real(-1, 1), -kInf, kInf);
    }
    b.add_row("q", -kInf, kInf);
    b.add_coef(0, 0, 1.0);
    Model m = b.build();
    m.sense = sense > 0.0 ? ObjSense::Minimize : ObjSense::Maximize;
    // F'F with fewer rows than columns, less a part of its diagonal: semidefinite but for that part.
    const double defect = std::pow(10.0, real(-9.0, -6.3));
    const int rank = whole(1, n - 1);
    std::vector<std::vector<double>> F(static_cast<size_t>(rank), std::vector<double>(static_cast<size_t>(n)));
    for (auto& f : F) {
      for (double& v : f) v = whole(-5, 5);
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j <= i; ++j) {
        double h = 0.0;
        for (const auto& f : F) h += f[i] * f[j];
        if (i == j) h *= 1.0 - defect;
        if (h == 0.0) continue;
        m.add_q(i, j, sense * h);
        m.add_qrow(0, i, j, dir * (i == j ? 0.5 : 1.0) * h);
      }
    }
    const auto point = [&] {
      std::vector<double> x(static_cast<size_t>(n));
      for (int j = 0; j < n; ++j) {
        const double lo = std::isfinite(m.col_lb[j]) ? m.col_lb[j] : -range, hi = std::isfinite(m.col_ub[j]) ? m.col_ub[j] : range;
        x[j] = whole(0, 3) == 0 ? lo : real(lo, hi);
        if (m.col_type[j] == VarType::Integer) x[j] = std::round(x[j]);
        if (m.col_type[j] == VarType::SemiContinuous && whole(0, 2) == 0) x[j] = 0.0;
      }
      return x;
    };
    const std::vector<double> at = point();
    (dir > 0.0 ? m.row_ub : m.row_lb)[0] = value(m, 0, at);  // the row holds with equality at one point
    NearConvex nc(m);
    if (!nc.active()) continue;
    ++active;
    const Model g = nc.rewrite(m, m.col_lb, m.col_ub, 1e-7, 5e-5);
    split += nc.split() > 0, chords += nc.objective_charge() > 0.0;
    REQUIRE(g.num_cols() == n + nc.split());
    for (int k = 0; k < 20; ++k) {
      const std::vector<double> x = k == 0 ? at : point(), y = nc.extend(x);
      double size = 1.0;
      for (const double v : x) size = std::max(size, 200.0 * v * v);
      CHECK(sense * (g.objective_value(y) - m.objective_value(x)) <= 1e-12 * size);
      const double room = dir > 0.0 ? m.row_ub[0] - value(m, 0, x) : value(m, 0, x) - m.row_lb[0];
      const double left = dir > 0.0 ? g.row_ub[0] - value(g, 0, y) : value(g, 0, y) - g.row_lb[0];
      CHECK(left >= room - 1e-12 * size);
      for (Index i = 1; i < g.num_rows(); ++i) CHECK(value(g, i, y) >= -1e-12 * size);
      for (Index j = n; j < g.num_cols(); ++j) CHECK(y[j] >= 0.0 && y[j] <= g.col_ub[j]);
    }
    const NearConvex again(g);
    CHECK(!again.active());
  }
  std::printf("  %d of 200 models have a raised form, %d with one split, %d with chords in the objective\n", active, split, chords);
  CHECK(active >= 100);
  CHECK(split >= 20 && chords >= 5);
}

// Binaries lose nothing: the new objective is the old one at each of the 2^8 points, and there is no new column.
TEST(near_convex_binaries_are_exact) {
  const int n = 8;
  ModelBuilder b;
  for (int j = 0; j < n; ++j) b.add_col("b" + std::to_string(j), j % 3 - 1.0, 0.0, 1.0, VarType::Integer);
  Model m = b.build();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) m.add_q(i, j, (i + 1.0) * (j + 1.0) / 7.0 * (i == j ? 1.0 - 1e-7 : 1.0));
  }
  NearConvex nc(m);
  REQUIRE(nc.active() && nc.objective());
  CHECK(nc.wide(m).empty());
  const Model g = nc.rewrite(m, m.col_lb, m.col_ub, 1e-7, 0.0);
  CHECK(nc.split() == 0);
  CHECK(nc.objective_charge() == 0.0);
  REQUIRE(g.num_cols() == n);
  double least = kInf;
  for (int set = 0; set < 1 << n; ++set) {
    std::vector<double> x(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) x[j] = (set >> j) & 1;
    CHECK_NEAR(g.objective_value(x), m.objective_value(x), 1e-12);
    least = std::min(least, m.objective_value(x));
  }
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1");
  const SolveResult r = solve(m, quiet(1));
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, least, 1e-4 * std::max(1.0, std::abs(least)));
}

// Beside a logical constraint there is no spatial branch-and-bound: a form that has to be split gets no answer (off:
// OPTIMAL at -49.9 for an optimum of -50).
TEST(near_convex_logical_makes_no_claim) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "1");
  const std::string text = whole_pair(std::string("[ ") + kForm + " ] / 2", " on: z = 1 -> x + y <= 5\n", "z");
  const Model m = read_lp_string(text);
  REQUIRE(m.has_logical());
  const SolveResult r = solve(m, quiet(1));
  std::printf("  %s, bound %g\n", to_string(r.status), r.bound);
  CHECK(r.status == Status::NonConvex);
  CHECK(r.bound <= -50.0);
  // Maximized, with the opposite signs: the bound is no better than the optimum of 50.
  const Model up = read_lp_string("Maximize\n cost: [ - x ^2 + 2.000001 x * y - y ^2 ] / 2\n" + text.substr(text.find("Subject To")));
  REQUIRE(up.has_logical() && up.sense == ObjSense::Maximize);
  const SolveResult s = solve(up, quiet(1));
  std::printf("  maximized: %s, bound %g\n", to_string(s.status), s.bound);
  CHECK(s.status == Status::NonConvex);
  CHECK(s.bound >= 50.0);
}

// A model whose forms are convex as they are is solved as without the switch, to the last bit and the same work.
TEST(near_convex_leaves_convex_models) {
  const Model m = read_lp_string(
      "Minimize\n cost: - 7 x - 5 y + z + [ 3 x ^2 - 2 x * y + 4 y ^2 ] / 2\nSubject To\n ball: [ x ^2 + x * y + y ^2 ] <= 40\n"
      " line: x + 2 y - z <= 6\nBounds\n x <= 50\n y <= 50\n z <= 9\nGenerals\n x y\nEnd\n");
  CHECK(!NearConvex(m).active());
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "0");
  CHECK(!near_convex_enabled());
  const SolveResult off = solve(m, quiet(1));
  env.set("MILP_NEAR_CONVEX", nullptr);  // on by default since T-1389, at 2 since T-1422
  CHECK(near_convex_enabled());
  const SolveResult on = solve(m, quiet(1));
  CHECK(off.status == Status::Optimal && on.status == Status::Optimal);
  CHECK(on.objective == off.objective && on.bound == off.bound && on.x == off.x);
  CHECK(on.stats.nodes == off.stats.nodes && on.stats.lp_iterations == off.stats.lp_iterations);
}

// Level 2 (T-0961): a defect below 1e-10 of the diagonal. The strict test sees it, and passes semidefinite forms however
// singular they are: G'G of integers has the least eigenvalue 0 exactly.
TEST(near_convex_strict_test) {
  const auto pair = [](double cross) { return SparseMatrix::from_triplets(2, 2, {0, 0, 1}, {0, 1, 1}, {2.0, cross, 2.0}); };
  for (const double miss : {9e-11, 5e-11, 3e-12, 1e-13, 2e-14}) {
    const SparseMatrix Q = pair(-2.0 * (1.0 + miss));
    CHECK(check_convexity(Q, true).convex && !check_convexity(Q, true).perturbed);
    const ConvexityResult cv = check_convexity(Q, true, true);
    CHECK(cv.convex && cv.perturbed);
    REQUIRE(cv.diag_shift.size() == 2);
    CHECK(cv.diag_shift[0] >= 2.0 * miss && cv.diag_shift[0] <= 25.0 * miss);
  }
  CHECK(!check_convexity(pair(-2.0), true, true).perturbed);
  CHECK(!check_convexity(pair(-2.0 * (1.0 - 1e-15)), true, true).perturbed);
  // A cross term without squares is indefinite however small it is.
  const SparseMatrix tiny = SparseMatrix::from_triplets(3, 3, {0, 1}, {0, 2}, {1.0, 1e-13});
  CHECK(!check_convexity(tiny, true).perturbed);
  CHECK(check_convexity(tiny, true, true).perturbed);
  std::mt19937 rng(961);
  const auto whole = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  for (int round = 0; round < 200; ++round) {
    const int n = whole(2, 40), rank = whole(1, n - 1);
    std::vector<std::vector<double>> G(static_cast<size_t>(rank), std::vector<double>(static_cast<size_t>(n)));
    for (auto& g : G) {
      for (double& v : g) v = whole(0, 2) ? 0.0 : whole(-9, 9);
    }
    std::vector<Index> J, I;
    std::vector<double> V;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j <= i; ++j) {
        double h = 0.0;
        for (const auto& g : G) h += g[i] * g[j];
        if (h != 0.0) J.push_back(j), I.push_back(i), V.push_back(h);
      }
    }
    const ConvexityResult cv = check_convexity(SparseMatrix::from_triplets(n, n, J, I, V), true, true);
    CHECK(cv.convex && !cv.perturbed);
  }
}

// The answers of level 2: a row (T-1333's q23; 0 and 1: OPTIMAL -2), a continuous objective with linear rows (T-0862's
// review; 0 and 1: OPTIMAL 0) in both senses, and one beside a binary (0 and 1: OPTIMAL 0).
TEST(near_convex_below_1e10) {
  milp_test::ScopedEnv env;
  env.set("MILP_NEAR_CONVEX", "2");
  const std::string box = "\nBounds\n 0 <= x <= 1000000\n 0 <= y <= 1000000\n";
  const std::string form = "x ^2 - 2.0000000001 x * y + y ^2";
  const std::vector<Case> all = {
      {"row", "Minimize\n cost: y - x\nSubject To\n near: [ " + form + " ] <= 4" + box + "End\n", -10.19799},
      {"objective", "Minimize\n cost: [ " + form + " ] / 2\nSubject To\n idle: x + y >= 0" + box + "End\n", -50.0},
      {"objective, maximized",
       "Maximize\n cost: [ - x ^2 + 2.0000000001 x * y - y ^2 ] / 2\nSubject To\n idle: x + y >= 0" + box + "End\n", 50.0},
      {"objective beside a binary",
       "Minimize\n cost: 5 z + [ " + form + " ] / 2\nSubject To\n openx: x - 1000000 z <= 0\n openy: y - 1000000 z <= 0" + box +
           "Binaries\n z\nEnd\n",
       -45.0},
  };
  for (const Case& c : all) {
    const Model m = read_lp_string(c.text);
    const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    for (const int threads : {1, 2}) {
      const SolveResult r = solve(m, quiet(threads));
      std::printf("  %s, %d threads: %s %.10g, bound %.10g (%.10g), %lld nodes\n", c.name.c_str(), threads,
                  to_string(r.status), r.objective, r.bound, c.optimum, static_cast<long long>(r.stats.nodes));
      const double tol = 1.2e-4 * std::abs(c.optimum);
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, c.optimum, tol);
      CHECK(sense * (r.bound - c.optimum) <= 2e-5 * std::abs(c.optimum));
    }
  }
}

// Level 2 leaves alone what is convex, and what lacks less than the tolerances in the columns' bounds; level 1 leaves both.
TEST(near_convex_below_1e10_active) {
  milp_test::ScopedEnv env;
  const auto model = [](const std::string& form, const std::string& most) {
    return read_lp_string("Minimize\n cost: y - x\nSubject To\n near: [ " + form + " ] <= 4\nBounds\n 0 <= x <= " + most +
                          "\n 0 <= y <= " + most + "\nEnd\n");
  };
  const std::string near = "x ^2 - 2.0000000001 x * y + y ^2";
  env.set("MILP_NEAR_CONVEX", "1");
  CHECK(!NearConvex(model(near, "1000000")).active());
  env.set("MILP_NEAR_CONVEX", "2");
  CHECK(NearConvex(model(near, "1000000")).active());
  CHECK(!NearConvex(model(near, "10")).active());
  CHECK(!NearConvex(model("x ^2 - 2 x * y + y ^2", "1000000")).active());
  const Model m = model(near, "1000000");
  NearConvex nc(m);
  const Model g = nc.rewrite(m, m.col_lb, m.col_ub, 1e-7, 5e-5);
  CHECK(!NearConvex(g).active());
}
