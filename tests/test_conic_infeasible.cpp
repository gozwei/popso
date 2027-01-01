// The conic method's infeasibility claim proven on the model's rows (conic/infeasible.hpp, MILP_CONIC_INFEAS, T-0856;
// on by default, so nothing is set here).

#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/conic/infeasible.hpp"
#include "milp/core/exact_sum.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolveResult solve_on(const std::string& text, double time_limit = kInf) {
  const milp_test::ScopedEnv on("MILP_CONIC_INFEAS", nullptr);  // on by default
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.time_limit = time_limit;
  return solve(read_lp_string(text), p);
}

std::string col(size_t i) { return " x" + std::to_string(i); }

// sum_i w_i (x_i - x_{i+1})^2 <= r over k columns written out, x_0 = 0 and x_{k-1} >= D: the row's least is
// D^2 / sum(1 / w_i) and r is half of it (or side). The others in [-10 D, 10 D] or free. (T-0856's review: a sum of k - 1
// squares over k columns, and one of them fixed.)
std::string chain(const std::vector<int>& w, double d, bool bounded, double side = 0.0) {
  const size_t k = w.size() + 1;
  std::vector<int> diag(k, 0);
  double inv = 0.0;
  for (size_t i = 0; i + 1 < k; ++i) diag[i] += w[i], diag[i + 1] += w[i], inv += 1.0 / w[i];
  std::string s = "min\n x0\nst\n q: [";
  for (size_t i = 0; i < k; ++i) s += (i ? " + " : " ") + std::to_string(diag[i]) + col(i) + "^2";
  for (size_t i = 0; i + 1 < k; ++i) s += " - " + std::to_string(2 * w[i]) + col(i) + " *" + col(i + 1);
  s += " ] <= " + std::to_string(side > 0.0 ? side : 0.5 * d * d / inv) + "\nbounds\n x0 = 0\n";
  const std::string far = std::to_string(10.0 * d);
  for (size_t i = 1; i + 1 < k; ++i) s += bounded ? " -" + far + " <=" + col(i) + " <= " + far + "\n" : col(i) + " free\n";
  s += " " + std::to_string(d) + " <=" + col(k - 1) + " <= " + (bounded ? far : std::string("inf")) + "\nend\n";
  return s;
}

// (a'x)^2 <= c^2 / 4 written out with a'x >= c, the columns in [-10 c, 10 c]: one square over all of them.
std::string rank_one(const std::vector<int>& a, double c) {
  std::string s = "min\n x0\nst\n q: [";
  for (size_t i = 0; i < a.size(); ++i) {
    s += (i ? " + " : " ") + std::to_string(a[i] * a[i]) + col(i) + "^2";
    for (size_t j = i + 1; j < a.size(); ++j) s += " + " + std::to_string(2 * a[i] * a[j]) + col(i) + " *" + col(j);
  }
  s += " ] <= " + std::to_string(c * c / 4.0) + "\n l:";
  for (size_t i = 0; i < a.size(); ++i) s += (i ? " + " : " ") + std::to_string(a[i]) + col(i);
  s += " >= " + std::to_string(c) + "\nbounds\n";
  const std::string far = std::to_string(10.0 * c);
  for (size_t i = 0; i < a.size(); ++i) s += " -" + far + " <=" + col(i) + " <= " + far + "\n";
  return s + "end\n";
}

using Terms = std::vector<std::pair<Index, double>>;

struct Linear {
  Terms a;
  double lo, hi;
};

// Columns in their bounds, linear rows, quadratic rows; no costs, no integers.
MipProblem problem(const std::vector<std::pair<double, double>>& bounds, const std::vector<Linear>& rows,
                   const std::vector<QuadRow>& quad) {
  MipProblem p;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (size_t i = 0; i < rows.size(); ++i) {
    for (const auto& [j, v] : rows[i].a) J.push_back(j), I.push_back(static_cast<Index>(i)), V.push_back(v);
    p.row_lb.push_back(rows[i].lo), p.row_ub.push_back(rows[i].hi);
  }
  for (const auto& [lo, hi] : bounds) p.col_lb.push_back(lo), p.col_ub.push_back(hi);
  p.cost.assign(bounds.size(), 0.0);
  p.is_int.assign(bounds.size(), 0);
  p.A = SparseMatrix::from_triplets(static_cast<Index>(bounds.size()), static_cast<Index>(rows.size()), J, I, V);
  p.quad_rows = quad;
  return p;
}

struct Product {
  Index i, j;
  double c;
};

QuadRow quad_row(const Terms& lin, const std::vector<Product>& quad, double lo, double hi) {
  QuadRow q;
  for (const auto& [j, v] : lin) q.idx.push_back(j), q.val.push_back(v);
  for (const Product& t : quad) q.qi.push_back(std::max(t.i, t.j)), q.qj.push_back(std::min(t.i, t.j)), q.qc.push_back(t.c);
  q.lo = lo, q.hi = hi;
  return q;
}

// x_0^2 + ... + x_{head-1}^2 + gamma <= x_head^2 with x_head >= 0.
QuadRow cone_row(Index head, double gamma) {
  QuadRow q;
  for (Index j = 0; j < head; ++j) {
    q.qi.push_back(j), q.qj.push_back(j), q.qc.push_back(1.0);
    q.cone_a.push_back({{j, 1.0}});
    q.cone_b.push_back(0.0);
  }
  q.qi.push_back(head), q.qj.push_back(head), q.qc.push_back(-1.0);
  q.hi = -gamma;
  q.cone = true;
  q.cone_h = {{head, 1.0}};
  q.cone_gamma = gamma;
  return q;
}

// The verdict on the conic method's own claim, which must be one of infeasibility.
InfeasProof::Verdict on_claim(const MipProblem& p) {
  ConicProblem cp;
  ConicMap map;
  REQUIRE(conic_relaxation(p, cp, nullptr, &map));
  const ConicResult r = solve_conic(cp, ConicOptions());
  REQUIRE(r.status == ConicStatus::PrimalInfeasible);
  const InfeasProof proof = prove_infeasible(p, cp, map, r.z, 10.0);
  if (proof.verdict == InfeasProof::Refuted) CHECK(p.max_violation(proof.x) <= 1e-9);
  return proof.verdict;
}

}  // namespace

TEST(conic_infeas_feasible_models_are_not_infeasible) {
  // 9 x^2 + 3599998 x <= -359927600040 with x <= -200000: x from -(3599998 + sqrt(2591998564)) / 18 = -202828.36 on.
  const SolveResult a = solve_on("min\n 3 x\nst\n c: 3599998 x + [ 9 x^2 ] <= -359927600040\nbounds\n -inf <= x <= -200000\nend\n");
  CHECK(a.status == Status::Optimal);
  CHECK_NEAR(a.objective, -(3599998.0 + std::sqrt(2591998564.0)) / 6.0, 0.7);
  // plant-r1-76-row-c, unbounded by the free y; feasible at x = 0, t = 82656250000.
  const SolveResult b = solve_on("min\n t + 100 y\nst\n r: -3 x = 0\n c: 575000 x - t + [ x^2 ] <= -82656250000\nbounds\n"
                                 " 0 <= x <= 100\n y free\n t free\nend\n");
  CHECK(b.status != Status::Infeasible);
  CHECK(b.status != Status::InfeasibleOrUnbounded);
  CHECK(b.status != Status::Optimal);
}

// The conic method's claim refused, the outer approximation calls the model infeasible: no answer either. The row is
// (2.48 x1 - 2.5 x2 + ...)^2 written out, feasible at (-346566.83, 535525), the corner of the bounds.
TEST(conic_infeas_outer_approximation_after_a_refused_claim) {
  const SolveResult r = solve_on("min\n 3 x1 - 2 x2\nst\n c: 10903559.262464 x1 - 10991491.192 x2 + [ 6.1504 x1^2 - 12.4 x1 * x2"
                                 " + 6.25 x2^2 ] <= -4832515144952.543\nbounds\n -693134.66 <= x1 <= -346566.83\n"
                                 " x2 >= 535525\nend\n");
  CHECK(r.status != Status::Infeasible);
  CHECK(r.status != Status::InfeasibleOrUnbounded);
}

// Rows convex only within the tolerance, feasible as written at y = 1e7 and at x = y = 1e4.
TEST(conic_infeas_rows_convex_within_the_tolerance) {
  const QuadRow d = quad_row({}, {{0, 0, 1.0}, {1, 1, -1e-13}}, -kInf, -5.0);
  const QuadRow h = quad_row({}, {{0, 0, 1.0}, {1, 0, -2.0}, {1, 1, 0.9999999}}, -kInf, -5.0);
  CHECK(on_claim(problem({{-3.0, 3.0}, {0.0, 1e7}}, {}, {d})) != InfeasProof::Proven);
  CHECK(on_claim(problem({{0.0, 1e4}, {0.0, 1e4}}, {}, {h})) != InfeasProof::Proven);
  // y without a bound.
  CHECK(on_claim(problem({{-3.0, 3.0}, {0.0, kInf}}, {}, {d})) != InfeasProof::Proven);
  CHECK(on_claim(problem({{0.0, 1e4}, {0.0, kInf}}, {}, {h})) != InfeasProof::Proven);
  // Bounds at which the term does not reach the side: infeasible, and proven.
  CHECK(on_claim(problem({{-3.0, 3.0}, {0.0, 1e6}}, {}, {d})) == InfeasProof::Proven);
  CHECK(on_claim(problem({{0.0, 1e2}, {0.0, 1e2}}, {}, {h})) == InfeasProof::Proven);
  CHECK(solve_on("min\n x\nst\n c: [ x^2 - 2 x * y + 0.9999999 y^2 ] <= -5\nbounds\n x <= 10000\n y <= 10000\nend\n").status !=
        Status::Infeasible);
}

// A column without bounds, where the LP's combination of tangents has to cancel: x^2 + 18 x is at least -81.
TEST(conic_infeas_one_free_column) {
  const std::pair<double, double> free{-kInf, kInf};
  for (const double side : {-243.0, -82.0, -81.01}) {
    CHECK(on_claim(problem({free}, {}, {quad_row({{0, 18.0}}, {{0, 0, 1.0}}, -kInf, side)})) == InfeasProof::Proven);
  }
}

TEST(conic_infeas_fewer_squares_than_columns) {
  // Squares written out over free columns, the row's least value 0 and its side -1: convex, but only just.
  const std::pair<double, double> free{-kInf, kInf};
  for (const double c : {1.0, 0.7}) {  // c (x + 2 y)^2
    const QuadRow q = quad_row({}, {{0, 0, c}, {1, 0, 4.0 * c}, {1, 1, 4.0 * c}}, -kInf, -1.0);
    CHECK(on_claim(problem({free, free}, {}, {q})) == InfeasProof::Proven);
  }
  // (3 x)^2 + (x - y - 3 z)^2; as a lower side too.
  const std::vector<Product> two = {{0, 0, 10.0}, {1, 0, -2.0}, {2, 0, -6.0}, {1, 1, 1.0}, {2, 1, 6.0}, {2, 2, 9.0}};
  CHECK(on_claim(problem({free, free, free}, {}, {quad_row({}, two, -kInf, -1.0)})) == InfeasProof::Proven);
  std::vector<Product> neg = two;
  for (Product& t : neg) t.c = -t.c;
  CHECK(on_claim(problem({free, free, free}, {}, {quad_row({}, neg, 1.0, kInf)})) == InfeasProof::Proven);
  // One bit less on y^2 and the row has points, with y near 5e7.
  const QuadRow less = quad_row({}, {{0, 0, 1.0}, {1, 0, 4.0}, {1, 1, std::nextafter(4.0, 0.0)}}, -kInf, -1.0);
  CHECK(on_claim(problem({free, free}, {}, {less})) != InfeasProof::Proven);
}

// 0.7 (x + 909.988)^2 <= (t - 774.223)^2 written out, t fixed next to the apex: the constant left by the completed squares is
// their rounding alone, and taken for the row's own it keeps x off the apex, the only point.
TEST(conic_infeas_shifted_cone_at_its_apex) {
  const std::string row = "min\n t\nst\n c: 1273.9832 x + 1548.446 t + [ 0.7 x^2 - t^2 ] <= 19766.54162819999\nbounds\n";
  const std::string t = " 774.2230000000001 <= t <= 774.2230000000001\nend\n";
  const SolveResult a = solve_on(row + " -919.988 <= x <= -899.988\n" + t);
  CHECK(a.status == Status::Optimal);
  CHECK_NEAR(a.objective, 774.223, 1e-6);
  // x >= -909: the row's left side is at least 0.7 * 0.988^2 = 0.68 above its right side.
  CHECK(solve_on(row + " -909 <= x <= -899.988\n" + t).status == Status::Infeasible);
}

// 0.7 (x0 + 11221.5)^2 + (x1 + 67488.558)^2 <= (t - 51862.138)^2 - 0.99999993 written out: at t's upper bound the row's
// points are within 3e-4 of the apex, and the cones' constants lowered by their rounding (2e-5) gave a point that missed the
// row and an objective 0.009 below the optimum (175618.75339, exact; with the row relaxed by 1e-6, 175618.75159). Without a
// claim the method's run is that of the switch off.
TEST(conic_infeas_no_claim_keeps_the_default_cones) {
  const std::string m = "min\n x0 - 2 x1 + t\nst\n q: 15710.099999999999 x0 + 134977.116 x1 + 103724.276 t + [ 0.7 x0^2 + x1^2"
                        " - t^2 ] <= -1953169547.5633206\nbounds\n -11231.5 <= x0 <= -11211.5\n -67498.558 <= x1 <= -67478.558\n"
                        " 51862.138000000006 <= t <= 51863.138\nend\n";
  const SolveResult on = solve_on(m);
  CHECK(on.status == Status::Optimal);
  CHECK(on.objective >= 175618.7515);
  CHECK(on.objective <= 175618.7535);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const milp_test::ScopedEnv env("MILP_CONIC_INFEAS", "0");
  const SolveResult off = solve(read_lp_string(m), p);
  CHECK(off.status == on.status);
  CHECK(off.objective == on.objective);
}

// nc fuzz 85612-204 (q0 nonconvex: spatial branching on x1 = sqrt(5.5) at x0 = 1): 236 nodes with every integer fixed and
// x1 within 1e-7 below sqrt(5.5) miss q0's lifted row by 1.1e-6, and their claims were left open (products, and the LP at
// 1e-6 took them for points): every node dropped, NUMERIC. Proven at 1e-9, as the search with the switch off prunes them:
// OPTIMAL.
TEST(conic_infeas_nodes_with_products_proven) {
  const std::string m = "min\n - 5 x0 + 2 x1\nst\n q0: x0 + [ 2 x1^2 ] >= 12\n q1: [ x0^2 ] <= 25\n"
                        " q2: - 3 x0 - 2 x1 + [ - 2 x1^2 - 2 x0 * x1 - 3 x0^2 ] <= 3\n l0: - 4 x0 + 2 x1 <= 1\n"
                        " l1: - 3 x0 - 2 x1 <= 7\nbounds\n 0 <= x0 <= 1\n 0 <= x1 <= 4\ngeneral\n x0\nend\n";
  const milp_test::ScopedEnv on("MILP_CONIC_INFEAS", nullptr);  // on by default
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mip_rel_gap = 1e-6;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(read_lp_string(m), p);
  CHECK(r.status == Status::Optimal);
  CHECK(std::abs(r.objective - (2.0 * std::sqrt(5.5) - 5.0)) <= 1e-6);
}

// The switches that ask for a proof of the claim themselves (T-0993) take MILP_CONIC_INFEAS's. With MILP_OA_PROOF the model
// above has products, where solve_fixed_conic_proven gives up; with MILP_QUAD_INT_SLACK the fold leaves its leaves no
// quadratic row: NUMERIC, every such node dropped. The chain's free columns are out of conic_infeasible_proven's reach.
TEST(conic_infeas_proof_taken_by_the_other_switches) {
  const std::string m = "min\n - 5 x0 + 2 x1\nst\n q0: x0 + [ 2 x1^2 ] >= 12\n q1: [ x0^2 ] <= 25\n"
                        " q2: - 3 x0 - 2 x1 + [ - 2 x1^2 - 2 x0 * x1 - 3 x0^2 ] <= 3\n l0: - 4 x0 + 2 x1 <= 1\n"
                        " l1: - 3 x0 - 2 x1 <= 7\nbounds\n 0 <= x0 <= 1\n 0 <= x1 <= 4\ngeneral\n x0\nend\n";
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mip_rel_gap = 1e-6;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  milp_test::ScopedEnv env("MILP_CONIC_INFEAS", "1");
  for (const char* oa : {"0", "1"}) {
    for (const char* slack : {"0", "1"}) {
      env.set("MILP_OA_PROOF", oa);
      env.set("MILP_QUAD_INT_SLACK", slack);
      const SolveResult r = solve(read_lp_string(m), p);
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective - (2.0 * std::sqrt(5.5) - 5.0)) <= 1e-6);
      CHECK(solve_on(chain(std::vector<int>(59, 1), 100.0, false)).status == Status::Infeasible);
    }
  }
}

TEST(conic_infeas_infeasible_models_stay_infeasible) {
  CHECK(solve_on("min\n x\nst\n c: [ x^2 + y^2 ] <= -1\nbounds\n -5 <= x <= 5\n -5 <= y <= 5\nend\n").status ==
        Status::Infeasible);
  // The first model above with its side below the minimum of 9 x^2 + 3599998 x, -(3599998^2) / 36 = -359999600000.1.
  CHECK(solve_on("min\n 3 x\nst\n c: 3599998 x + [ 9 x^2 ] <= -360100000000\nbounds\n -inf <= x <= -100000\nend\n").status ==
        Status::Infeasible);
  // A cone: |(x, y)| <= t <= 1 with x + y >= 2.
  CHECK(solve_on("min\n t\nst\n c: [ x^2 + y^2 - t^2 ] <= 0\n d: x + y >= 2\nbounds\n x free\n y free\n 0 <= t <= 1\nend\n")
            .status == Status::Infeasible);
}

TEST(conic_infeas_claims_proven_or_refuted) {
  // A row without cross terms over free columns: x^2 + y^2 - t <= 0, x + y = 4, t <= 8 - d.
  for (const double d : {1.0, 1e-2, 1e-4}) {
    const QuadRow q = quad_row({{2, -1.0}}, {{0, 0, 1.0}, {1, 1, 1.0}}, -kInf, 0.0);
    CHECK(on_claim(problem({{-kInf, kInf}, {-kInf, kInf}, {-kInf, 8.0 - d}}, {{{{0, 1.0}, {1, 1.0}}, 4.0, 4.0}}, {q})) ==
          InfeasProof::Proven);
    // The same with a lower side.
    const QuadRow n = quad_row({{2, 1.0}}, {{0, 0, -1.0}, {1, 1, -1.0}}, 0.0, kInf);
    CHECK(on_claim(problem({{-kInf, kInf}, {-kInf, kInf}, {-kInf, 8.0 - d}}, {{{{0, 1.0}, {1, 1.0}}, 4.0, 4.0}}, {n})) ==
          InfeasProof::Proven);
    // Cross terms: x^2 + x y + y^2 - t <= 0 with x + y = 4 has t >= 12.
    const QuadRow c = quad_row({{2, -1.0}}, {{0, 0, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}}, -kInf, 0.0);
    CHECK(on_claim(problem({{-kInf, kInf}, {-kInf, kInf}, {-kInf, 12.0 - d}}, {{{{0, 1.0}, {1, 1.0}}, 4.0, 4.0}}, {c})) ==
          InfeasProof::Proven);
    // Cones: |(x, y)| <= t with x + y = 4 has t >= sqrt(8); |(x, y, 1)| <= t has t >= 3.
    CHECK(on_claim(problem({{-kInf, kInf}, {-kInf, kInf}, {0.0, std::sqrt(8.0) - d}}, {{{{0, 1.0}, {1, 1.0}}, 4.0, 4.0}},
                           {cone_row(2, 0.0)})) == InfeasProof::Proven);
    CHECK(on_claim(problem({{-kInf, kInf}, {-kInf, kInf}, {0.0, 3.0 - d}}, {{{{0, 1.0}, {1, 1.0}}, 4.0, 4.0}},
                           {cone_row(2, 1.0)})) == InfeasProof::Proven);
  }
  // Two wrong claims: the models of the first test.
  MipProblem one = problem({{-kInf, -200000.0}}, {}, {quad_row({{0, 3599998.0}}, {{0, 0, 9.0}}, -kInf, -359927600040.0)});
  one.cost = {3.0};
  CHECK(on_claim(one) == InfeasProof::Refuted);
  MipProblem plant = problem({{0.0, 100.0}, {-kInf, kInf}, {-kInf, kInf}}, {{{{0, -3.0}}, 0.0, 0.0}},
                             {quad_row({{0, 575000.0}, {1, -1.0}}, {{0, 0, 1.0}}, -kInf, -82656250000.0)});
  plant.cost = {0.0, 1.0, 100.0};
  CHECK(on_claim(plant) == InfeasProof::Refuted);
}

TEST(conic_infeas_no_proof_of_a_feasible_model) {
  // Whatever the certificate says: random models through a point, rows tight or nearly so there, random multipliers.
  std::mt19937_64 rng(856);
  const auto uni = [&](double a, double b) { return a + (b - a) * static_cast<double>(rng() >> 11) * 0x1.0p-53; };
  const int count = milp_test::sanitized_count(300, 6);
  int refuted = 0;
  for (int t = 0; t < count; ++t) {
    const Index n = 2 + static_cast<Index>(rng() % 4);
    const double size = std::pow(10.0, static_cast<double>(rng() % 6));
    std::vector<double> x0(static_cast<size_t>(n));
    std::vector<std::pair<double, double>> bounds;
    for (double& v : x0) {
      v = std::round(uni(-size, size));
      const int kind = static_cast<int>(rng() % 4);
      bounds.push_back({kind & 1 ? -kInf : v - std::round(uni(0.0, size)), kind & 2 ? kInf : v + std::round(uni(0.0, size))});
    }
    std::vector<QuadRow> quad;
    const int form = static_cast<int>(rng() % 3);
    if (form == 2) {  // a cone over the first n - 1 columns: its head the norm rounded up
      double s = 0.0;
      for (Index j = 0; j + 1 < n; ++j) s += x0[static_cast<size_t>(j)] * x0[static_cast<size_t>(j)];
      const double head = std::ceil(std::sqrt(s)) + 1.0;
      x0.back() = head;
      bounds.back() = {0.0, rng() % 2 ? head : kInf};
      quad.push_back(cone_row(n - 1, 0.0));
    } else {  // sum d x^2 + c x (+ 2 x_0 x_1, with the diagonal 2 or more there) <= its value at x0
      QuadRow q;
      double value = 0.0;
      const auto add = [&](Index i, Index j, double c) {
        q.qi.push_back(i), q.qj.push_back(j), q.qc.push_back(c);
        value += c * x0[static_cast<size_t>(i)] * x0[static_cast<size_t>(j)];
      };
      for (Index j = 0; j < n; ++j) {
        if (j > 1 && rng() % 3 == 0) continue;  // linear there
        add(j, j, static_cast<double>(2 + rng() % 5));
      }
      if (form == 1) add(1, 0, 2.0);
      for (Index j = 0; j < n; ++j) {
        const double c = std::round(uni(-9.0, 9.0) * size);
        if (c == 0.0) continue;
        q.idx.push_back(j), q.val.push_back(c);
        value += c * x0[static_cast<size_t>(j)];
      }
      q.hi = value + (rng() % 2 ? 0.0 : 1.0);  // integers below 2^53: exact
      quad.push_back(std::move(q));
    }
    std::vector<Linear> rows;
    for (int i = 0; i < 2; ++i) {
      Linear r{{}, -kInf, 0.0};
      for (Index j = 0; j < n; ++j) {
        const double a = std::round(uni(-9.0, 9.0));
        if (a == 0.0) continue;
        r.a.push_back({j, a});
        r.hi += a * x0[static_cast<size_t>(j)];
      }
      if (rng() % 2) r.lo = r.hi;
      rows.push_back(r);
    }
    const MipProblem p = problem(bounds, rows, quad);
    REQUIRE(p.max_violation(x0) <= 1e-9);
    ConicProblem cp;
    ConicMap map;
    REQUIRE(conic_relaxation(p, cp, nullptr, &map));
    std::vector<double> z(static_cast<size_t>(cp.G.num_minor));
    for (double& v : z) v = t % 10 == 0 ? std::numeric_limits<double>::quiet_NaN() : t % 10 == 1 ? 0.0 : uni(-1.0, 1.0);
    const InfeasProof proof = prove_infeasible(p, cp, map, z, 10.0);
    CHECK(proof.verdict != InfeasProof::Proven);
    if (proof.verdict != InfeasProof::Refuted) continue;
    ++refuted;
    CHECK(p.max_violation(proof.x) <= 1e-9);
  }
  CHECK(refuted > count / 2);
}

TEST(conic_infeas_no_proof_on_squares_written_with_few_digits) {
  // Fewer squares than columns, their products' coefficients rounded to 6 to 12 digits: convex only within the tolerance. The
  // point is near the squares' common zero, where the rounding decides, and the side is the written row's value there.
  std::mt19937_64 rng(8561);
  const auto uni = [&](double a, double b) { return a + (b - a) * static_cast<double>(rng() >> 11) * 0x1.0p-53; };
  const int count = milp_test::sanitized_count(400, 10);
  int claims = 0;
  for (int t = 0; t < count; ++t) {
    const size_t n = 2 + rng() % 3;
    const double size = std::pow(10.0, static_cast<double>(2 + rng() % 5)), digits = std::pow(10.0, 6.0 + 2.0 * static_cast<double>(rng() % 4));
    std::vector<double> a(n), x0(n);
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) {
      const double sign = rng() % 2 ? 1.0 : -1.0;
      a[j] = sign * uni(0.5, 3.0);
      x0[j] = j + 1 < n ? uni(-size, size) : -sum / a[j];
      sum += a[j] * x0[j];
    }
    QuadRow q;
    ExactSum value(0.0);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j <= i; ++j) {
        const double c = std::round(a[i] * a[j] * (i == j ? 1.0 : 2.0) * digits) / digits;
        q.qi.push_back(static_cast<Index>(i)), q.qj.push_back(static_cast<Index>(j)), q.qc.push_back(c);
        value.add_product(c, x0[i], x0[j]);
      }
    }
    q.hi = std::nextafter(value.value(), kInf);
    std::vector<std::pair<double, double>> bounds;
    for (const double v : x0) {
      const bool open = rng() % 5 == 0;
      bounds.push_back({v - std::abs(v), open ? kInf : v + std::abs(v)});
    }
    const MipProblem p = problem(bounds, {}, {q});
    ConicProblem cp;
    ConicMap map;
    if (!conic_relaxation(p, cp, nullptr, &map)) continue;
    const ConicResult r = solve_conic(cp, ConicOptions());
    if (r.status != ConicStatus::PrimalInfeasible) continue;
    ++claims;
    CHECK(prove_infeasible(p, cp, map, r.z, 10.0).verdict != InfeasProof::Proven);
  }
  CHECK(claims > count / 20);
}

// Rows that are sums of fewer squares than columns (T-0856's review: 35 of 58 such models NUMERIC with the switch). A chain
// is convex only as a whole: its block without the fixed x_0 is positive definite, the whole has a zero eigenvalue, and the
// certificate's point is known only up to a shift along (1, ..., 1). The tangent's slopes on the free columns are then the
// rounding of that point, and a ray that holds them proves nothing (they are taken out of the row with their least
// eigenvalue). The test of convexity is exact on the integer weights (weak diagonal dominance).
TEST(conic_infeas_chains_with_a_fixed_end) {
  for (const bool bounded : {false, true}) {
    for (const double side : {1.0, 0.0}) {  // the review's chain-u15 (the row needs 1e4 / 14), and half of what it needs
      CHECK(solve_on(chain(std::vector<int>(14, 1), 100.0, bounded, side)).status == Status::Infeasible);
    }
  }
  std::mt19937_64 rng(8562);
  const int count = milp_test::sanitized_count(4, 2);
  for (const int k : {20, 60, 500}) {
    for (int t = 0; t < count; ++t) {
      std::vector<int> w(static_cast<size_t>(k - 1));
      for (int& v : w) v = 1 + static_cast<int>(rng() % 9);
      const double d = std::pow(10.0, static_cast<double>(1 + rng() % 3));
      for (const bool bounded : {false, true}) CHECK(solve_on(chain(w, d, bounded)).status == Status::Infeasible);
    }
  }
}

// One square over 101 bounded columns: the row's matrix is singular and its minors outgrow the doubles; it is convex by the
// exact elimination (the test had stopped at 100 columns).
TEST(conic_infeas_one_square_over_many_columns) {
  std::mt19937_64 rng(8563);
  for (int t = 0; t < milp_test::sanitized_count(3, 3); ++t) {
    std::vector<int> a(101);
    for (int& v : a) v = 1 + static_cast<int>(rng() % 9);
    CHECK(solve_on(rank_one(a, 100.0)).status == Status::Infeasible);
  }
}

TEST(conic_infeas_no_proof_at_the_least_of_a_chain) {
  // sum_i w_i (x_i - x_{i+1} + s_i)^2 <= r, x_0 fixed and x_{k-1} >= its value at a point where every w_i (x_i - x_{i+1} + s_i)
  // is -2520: the row's least under these bounds, an integer, and r is that. Feasible there and only there, all of it in
  // integers below 2^53. The multipliers of that point, as they are and with noise in its digits (the slopes on the free
  // columns that the proof takes out of the row), never prove it infeasible, and do prove it with r a thousandth lower.
  std::mt19937_64 rng(8566);
  const auto pick = [&](long long a, long long b) { return a + static_cast<long long>(rng() % static_cast<unsigned long long>(b - a + 1)); };
  const int count = milp_test::sanitized_count(60, 4);
  int proven = 0;
  for (int t = 0; t < count; ++t) {
    const size_t k =static_cast<size_t>(pick(3, 40));
    const long long size = t % 3 ? 1000 : 1;
    std::vector<long long> x0{pick(-size, size)}, lin(k, 0);
    std::map<std::pair<Index, Index>, long long> quad;
    long long side = 0;
    // w (a'x + b)^2 written out, its constant on the side.
    const auto square = [&](const std::vector<std::pair<size_t, long long>>& a, long long w, long long b) {
      for (const auto& [i, ai] : a) {
        lin[i] += 2 * w * b * ai;
        for (const auto& [j, aj] : a) {
          if (j <= i) quad[{static_cast<Index>(i), static_cast<Index>(j)}] += w * ai * aj * (i == j ? 1 : 2);
        }
      }
      side -= w * b * b;
    };
    long long least = 0;
    for (size_t i = 0; i + 1 < k; ++i) {
      const long long w = pick(1, 9), s = pick(-size, size);
      x0.push_back(x0[i] + s + 2520 / w);
      square({{i, 1}, {i + 1, -1}}, w, s);
      least += 2520 * (2520 / w);
    }
    if (t % 2) {  // one more, 0 at the point
      const size_t i = static_cast<size_t>(pick(0, static_cast<long long>(k) - 3));
      const long long a = pick(1, 3), b = -pick(1, 3), c = pick(1, 3);
      square({{i, a}, {i + 1, b}, {k - 1, c}}, 1, -(a * x0[i] + b * x0[i + 1] + c * x0[k - 1]));
    }
    side += least;
    std::vector<std::pair<double, double>> bounds;
    for (size_t j = 0; j < k; ++j) {
      const bool open = j > 0 && rng() % 4 != 0;
      const double v = static_cast<double>(x0[j]);
      bounds.push_back({open ? -kInf : v - static_cast<double>(pick(0, 9)), open ? kInf : v + static_cast<double>(pick(0, 9))});
    }
    bounds.front() = {static_cast<double>(x0[0]), static_cast<double>(x0[0])};
    bounds.back() = {static_cast<double>(x0[k - 1]), kInf};
    Terms a;
    std::vector<Product> products;
    long long value = 0;
    for (size_t j = 0; j < k; ++j) {
      if (lin[j]) a.push_back({static_cast<Index>(j), static_cast<double>(lin[j])});
      value += lin[j] * x0[j];
    }
    for (const auto& [ij, c] : quad) {
      if (c) products.push_back({ij.first, ij.second, static_cast<double>(c)});
      value += c * x0[static_cast<size_t>(ij.first)] * x0[static_cast<size_t>(ij.second)];
    }
    REQUIRE(value == side);
    const MipProblem p = problem(bounds, {}, {quad_row(a, products, -kInf, static_cast<double>(side))});
    const MipProblem lower = problem(bounds, {}, {quad_row(a, products, -kInf, static_cast<double>(side - least / 1000))});
    ConicProblem cp;
    ConicMap map;
    REQUIRE(conic_relaxation(p, cp, nullptr, &map));
    REQUIRE(cp.cones.size() == 1);
    for (const int digits : {0, 15, 13, 11, 9, 7}) {
      // The cone's multipliers (1, 1, -2 F y) times l, F the row's factor (-G's rows in the cone) and y the point with noise.
      const double l = 1000.0 / static_cast<double>(least);
      std::vector<double> z(static_cast<size_t>(cp.G.num_minor), 0.0);
      for (size_t j = 0; j < k; ++j) {
        const double noise = digits ? std::pow(10.0, -digits) * static_cast<double>(pick(-1000, 1000)) : 0.0;
        const double y = static_cast<double>(x0[j]) + noise;
        for (Index e = cp.G.begin(static_cast<Index>(j)); e < cp.G.end(static_cast<Index>(j)); ++e) {
          z[static_cast<size_t>(cp.G.index[e])] += 2.0 * l * cp.G.value[e] * y;
        }
      }
      std::fill(z.begin(), z.begin() + cp.l, 0.0);
      z[static_cast<size_t>(cp.l)] = z[static_cast<size_t>(cp.l) + 1] = l;
      const InfeasProof has = prove_infeasible(p, cp, map, z, 10.0), none = prove_infeasible(lower, cp, map, z, 10.0);
      CHECK(has.verdict != InfeasProof::Proven);
      proven += none.verdict == InfeasProof::Proven;
      // With a bound on its work a proof keeps a row's matrix by its entries (T-1326). A bound out of reach: the same proof.
      const ProofWork far{1e15, 0.0};
      const InfeasProof has2 = prove_infeasible(p, cp, map, z, 10.0, Tolerances{}.primal_feas, far);
      const InfeasProof none2 = prove_infeasible(lower, cp, map, z, 10.0, Tolerances{}.primal_feas, far);
      CHECK(has2.verdict == has.verdict && has2.rounds == has.rounds && has2.x == has.x);
      CHECK(none2.verdict == none.verdict && none2.rounds == none.rounds && none2.x == none.x);
    }
  }
  CHECK(proven > 4 * count);  // (of 6 count; 759 of 900 with a count of 150)
}

// A chain of 2,000 columns: the dense factorization of its matrix had taken 2.3 s a test, and the claim within a time limit
// of 1 s ended at 3.4 s with TIME_LIMIT. The tests of convexity follow the profile and stop at the proof's limit.
TEST(conic_infeas_long_chain_within_the_time_limit) {
  CHECK(solve_on(chain(std::vector<int>(1999, 1), 100.0, true), milp_test::kSanitized ? 30.0 : 1.0).status ==
        Status::Infeasible);
}

// T-0991, I-102-28 of T-0856's third review: infeasible (q's side is below the least of its squares over
// the row l). The claim is left open, and the search ended OPTIMAL at a point far out that breaks a row within 4 ulp of its
// terms.
TEST(conic_infeas_broken_point_after_an_open_claim) {
  const std::string m =
      "min\n x0\nst\n q: 30 x0 - 24 x1 + 24 x2 + 16 x3 + 36 x4 - 36 x6 - 4 x7 + [ 39 x0^2 - 36 x1 * x0 + 30 x1^2"
      " + 36 x2 * x0 - 60 x2 * x1 + 39 x2^2 + 36 x3 * x0 - 36 x3 * x1 + 36 x3 * x2 + 14 x3^2 + 6 x4 * x2 + 55 x4^2"
      " - 6 x5 * x2 - 2 x5 * x4 + 1 x5^2 - 108 x6 * x4 + 54 x6^2 + 12 x7 * x1 - 12 x7 * x2 - 4 x7 * x3 + 2 x7^2 ] <= 22\n"
      " l: - 12 x0 + 6 x1 - 12 x2 - 6 x3 + 7 x4 + 2 x5 - 9 x6 >= 20\nbounds\n -3 <= x0 <= 4\n -inf <= x1 <= 4\n x2 free\n"
      " x3 free\n x4 free\n x5 >= -2\n x6 free\n x7 free\nend\n";
  const SolveResult r = solve_on(m);
  CHECK(r.status == Status::NumericalError || r.status == Status::Infeasible);
}
