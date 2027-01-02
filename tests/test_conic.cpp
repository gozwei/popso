// The second-order cone interior-point method (conic/socp.hpp): known optima, certificates of infeasibility and
// unboundedness.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/conic/recentre.hpp"
#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/core/exact_sum.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Builds a ConicProblem from dense rows (A: p x n, G: m x n).
ConicProblem make(const std::vector<double>& c, const std::vector<std::vector<double>>& A, const std::vector<double>& b,
                  const std::vector<std::vector<double>>& G, const std::vector<double>& h, Index l,
                  const std::vector<Index>& cones) {
  ConicProblem p;
  p.n = static_cast<Index>(c.size());
  p.c = c;
  p.b = b;
  p.h = h;
  p.l = l;
  p.cones = cones;
  auto csc = [&](const std::vector<std::vector<double>>& M) {
    std::vector<Index> J, I;
    std::vector<double> V;
    for (size_t i = 0; i < M.size(); ++i) {
      for (size_t j = 0; j < M[i].size(); ++j) {
        if (M[i][j] != 0.0) J.push_back(static_cast<Index>(j)), I.push_back(static_cast<Index>(i)), V.push_back(M[i][j]);
      }
    }
    return SparseMatrix::from_triplets(p.n, static_cast<Index>(M.size()), J, I, V);
  };
  p.A = csc(A);
  p.G = csc(G);
  return p;
}

}  // namespace

TEST(conic_lp_and_cone_optima) {
  ConicOptions opt;
  // LP: min -x - 2y s.t. x + y <= 1, x, y >= 0 (as G rows): -2 at (0, 1).
  {
    const ConicProblem p = make({-1, -2}, {}, {}, {{1, 1}, {-1, 0}, {0, -1}}, {1, 0, 0}, 3, {});
    const ConicResult r = solve_conic(p, opt);
    CHECK(r.status == ConicStatus::Optimal);
    CHECK_NEAR(r.pobj, -2.0, 1e-7);
    CHECK_NEAR(r.dobj, -2.0, 1e-7);
    CHECK_NEAR(r.x[1], 1.0, 1e-6);
  }
  // SOC: min t s.t. ||(x, y)|| <= t, x + y = 2 (A): sqrt(2) at x = y = 1. Variables (t, x, y); s = (t, x, y) = -G v.
  {
    const ConicProblem p = make({1, 0, 0}, {{0, 1, 1}}, {2}, {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}, {0, 0, 0}, 0, {3});
    const ConicResult r = solve_conic(p, opt);
    CHECK(r.status == ConicStatus::Optimal);
    CHECK_NEAR(r.pobj, std::sqrt(2.0), 1e-7);
    CHECK_NEAR(r.x[1], 1.0, 1e-6);
    CHECK_NEAR(r.x[2], 1.0, 1e-6);
  }
  // Two cones and the orthant: min x + y s.t. ||(1, x - 2)|| <= y (cone 1), ||(x, y)|| <= 3 (cone 2), x >= 0.
  // On cone 1's boundary y = sqrt(1 + (x - 2)^2); x + y minimal where 1 + (x - 2) / y = 0 -> x - 2 = -y ->
  // y^2 = 1 + y^2 impossible: the minimum is at x = 0 (the orthant), y = sqrt(5).
  {
    // variables (x, y); cone 1 rows: s = (y, 1, x - 2) -> G = (0,-1), (0,0), (-1,0); h = (0, 1, -2).
    // cone 2 rows: s = (3, x, y) -> G = (0,0), (-1,0), (0,-1); h = (3, 0, 0). Orthant: s = x -> G = (-1, 0), h = 0.
    const ConicProblem p = make({1, 1}, {}, {},
                                {{-1, 0}, {0, -1}, {0, 0}, {-1, 0}, {0, 0}, {-1, 0}, {0, -1}},
                                {0, 0, 1, -2, 3, 0, 0}, 1, {3, 3});
    const ConicResult r = solve_conic(p, opt);
    CHECK(r.status == ConicStatus::Optimal);
    CHECK_NEAR(r.pobj, std::sqrt(5.0), 1e-7);
    CHECK_NEAR(r.x[0], 0.0, 1e-6);
  }
}

// The iterate returned at reduced accuracy (tolerances of 0: the method ends stalled), and ConicOptions::residual_weight
// (MILP_QP_BOUND=3, T-1013): with a weight on the residuals it is never one with larger residuals, and still within 1e-6.
TEST(conic_reduced_accuracy_iterate) {
  std::mt19937 rng(1013);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int other = 0;
  for (int t = 0; t < 40; ++t) {
    // min c'v, A v = b in a ball of radius 3 and a box, entries of 1e-3 to 1e3.
    const int n = 6, rows = 2;
    std::vector<double> c, b, h(2 * n, 1.5), inside;
    std::vector<std::vector<double>> A(rows), G;
    for (int j = 0; j < n; ++j) c.push_back(u(rng)), inside.push_back(u(rng));
    for (int i = 0; i < rows; ++i) {
      double at = 0.0;
      for (int j = 0; j < n; ++j) A[i].push_back(u(rng) * std::pow(10.0, 3.0 * u(rng))), at += A[i][j] * inside[j];
      b.push_back(at);
    }
    for (int j = 0; j < 2 * n; ++j) {
      G.emplace_back(n, 0.0);
      G.back()[j / 2] = j % 2 ? 1.0 : -1.0;
    }
    h.push_back(3.0), G.emplace_back(n, 0.0);
    for (int j = 0; j < n; ++j) h.push_back(0.0), G.emplace_back(n, 0.0), G.back()[j] = -1.0;
    const ConicProblem p = make(c, A, b, G, h, 2 * n, {n + 1});
    ConicOptions opt;
    const double want = solve_conic(p, opt).pobj;
    opt.feastol = opt.abstol = opt.reltol = 0.0;
    const ConicResult plain = solve_conic(p, opt);
    opt.residual_weight = 100.0;
    const ConicResult r = solve_conic(p, opt);
    CHECK(plain.status == ConicStatus::Optimal && plain.reduced_accuracy);
    CHECK(r.status == ConicStatus::Optimal && r.reduced_accuracy);
    CHECK(std::max(r.pres, r.dres) <= std::max(plain.pres, plain.dres));
    CHECK_NEAR(r.pobj, want, 1e-5);
    other += r.pobj != plain.pobj;
  }
  std::printf("  another iterate in %d of 40\n", other);
  CHECK(other > 0);
}

TEST(conic_certificates) {
  ConicOptions opt;
  // Infeasible: x >= 1 and x <= 0.
  {
    const ConicProblem p = make({1}, {}, {}, {{-1}, {1}}, {-1, 0}, 2, {});
    CHECK(solve_conic(p, opt).status == ConicStatus::PrimalInfeasible);
  }
  // Infeasible cone: ||(x, 1)|| <= t, t <= 0.5 (variables t, x).
  {
    const ConicProblem p = make({0, 0}, {}, {}, {{1, 0}, {-1, 0}, {0, 0}, {0, -1}}, {0.5, 0, 1, 0}, 1, {3});
    CHECK(solve_conic(p, opt).status == ConicStatus::PrimalInfeasible);
  }
  // Unbounded: min -x s.t. ||y|| <= x (variables x, y).
  {
    const ConicProblem p = make({-1, 0}, {}, {}, {{-1, 0}, {0, -1}}, {0, 0}, 0, {2});
    CHECK(solve_conic(p, opt).status == ConicStatus::DualInfeasible);
  }
}

TEST(conic_quadratic_objective) {
  ConicOptions opt;
  // min 1/2 (x^2 + y^2) - x - 2y s.t. x + y <= 1: on x + y = 1 the objective is x^2 - 1.5: -1.5 at (0, 1).
  ConicProblem p = make({-1, -2}, {}, {}, {{1, 1}}, {1}, 1, {});
  p.P = SparseMatrix::from_triplets(2, 2, {0, 1}, {0, 1}, {1.0, 1.0});
  const ConicResult r = solve_conic(p, opt);
  CHECK(r.status == ConicStatus::Optimal);
  CHECK_NEAR(r.pobj, -1.5, 1e-7);
  CHECK_NEAR(r.dobj, -1.5, 1e-7);
  CHECK_NEAR(r.x[0], 0.0, 1e-6);
  CHECK_NEAR(r.x[1], 1.0, 1e-6);
  // With a cone: min 1/2 x^2 + t s.t. ||(x - 2)|| <= t (cone (t, x - 2)): x - 2 + ... on x < 2: 1/2 x^2 + 2 - x,
  // minimal at x = 1: 1.5. Variables (x, t); s = (t, x - 2) = h - G v with G = (0,-1), (-1,0), h = (0, -2).
  ConicProblem q = make({0, 1}, {}, {}, {{0, -1}, {-1, 0}}, {0, -2}, 0, {2});
  q.P = SparseMatrix::from_triplets(2, 2, {0}, {0}, {1.0});
  const ConicResult s = solve_conic(q, opt);
  CHECK(s.status == ConicStatus::Optimal);
  CHECK_NEAR(s.pobj, 1.5, 1e-7);
  CHECK_NEAR(s.x[0], 1.0, 1e-6);
  // Unbounded only along a direction P does not see: min 1/2 x^2 - y, y free -> dual infeasible.
  ConicProblem u = make({0, -1}, {}, {}, {{-1, 0}}, {10}, 1, {});
  u.P = SparseMatrix::from_triplets(2, 2, {0}, {0}, {1.0});
  CHECK(solve_conic(u, opt).status == ConicStatus::DualInfeasible);
}

// MILP_OA_PROOF (T-0839): "primal infeasible" counts only where its certificate holds on the model's rows and bounds.
TEST(conic_infeasible_proven) {
  // Columns x, y in [lo, hi] and one row lo <= a x + b y <= hi.
  auto problem = [](double lo, double hi, double a, double b, double rlo, double rhi) {
    MipProblem p;
    p.cost = {0.0, 0.0}, p.col_lb = {lo, lo}, p.col_ub = {hi, hi}, p.is_int = {0, 0};
    p.row_lb = {rlo}, p.row_ub = {rhi};
    p.A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {a, b});
    return p;
  };
  auto judged = [](const MipProblem& p, double tol) {
    ConicProblem cp;
    ConicMap map;
    REQUIRE(conic_relaxation(p, cp, nullptr, &map));
    const ConicResult r = solve_conic(cp, ConicOptions());
    CHECK(r.status == ConicStatus::PrimalInfeasible);
    return r.status == ConicStatus::PrimalInfeasible && conic_infeasible_proven(p, cp, map, r, tol);
  };
  CHECK(judged(problem(0.0, 1.0, 1.0, 1.0, 3.0, kInf), 1e-6));   // x + y >= 3 over [0, 1]^2
  CHECK(!judged(problem(0.0, 1.0, 1.0, 1.0, 3.0, kInf), 0.5));   // not where the tolerance covers the miss
  // x^2 + y^2 <= 1 with x + y >= 3: the cone's part of the certificate.
  {
    MipProblem p = problem(-5.0, 5.0, 1.0, 1.0, 3.0, kInf);
    QuadRow q;
    q.qi = {0, 1}, q.qj = {0, 1}, q.qc = {1.0, 1.0}, q.hi = 1.0;
    p.quad_rows.push_back(q);
    CHECK(judged(p, 1e-6));
  }
  // A tangent row of the epigraph column: 2 x - eta <= 1 with x in [1, 5]. The conic form holds eta at 0, where that row
  // has no x; the model is feasible.
  {
    MipProblem p = problem(1.0, 5.0, 2.0, -1.0, -kInf, 1.0);
    p.col_lb[1] = -kInf, p.col_ub[1] = kInf;
    QuadRow q;
    q.qi = {0}, q.qj = {0}, q.qc = {1.0}, q.idx = {1}, q.val = {-1.0}, q.hi = 0.0, q.epigraph = 1;
    p.quad_rows.push_back(q);
    CHECK(!judged(p, 1e-6));
  }
  // A certificate made by hand: x in [0, 1], x >= 1 + 1e-3, its residual and its value as a method may leave them.
  {
    MipProblem p = problem(0.0, 1.0, 1.0, 0.0, 1.001, kInf);
    ConicProblem cp;
    ConicMap map;
    REQUIRE(conic_relaxation(p, cp, nullptr, &map));
    REQUIRE(cp.l == 5 && cp.b.empty());  // -x <= 0, x <= 1, -y <= 0, y <= 1, -x - 0 y <= -1.001
    ConicResult r;
    r.status = ConicStatus::PrimalInfeasible;
    r.z = {0.0, 1000.0, 0.0, 0.0, 1000.0};
    CHECK(conic_infeasible_proven(p, cp, map, r, 1e-6));
    r.z[4] = 1000.0 + 0.5;  // x's residual -0.5 is charged at x = 1: still -1.0005
    CHECK(conic_infeasible_proven(p, cp, map, r, 1e-6));
    r.z[4] = 999.0;  // the residual 1 at x = 0: 1000 - 999 * 1.001 = 0.001 > 0, no proof
    CHECK(!conic_infeasible_proven(p, cp, map, r, 1e-6));
    r.z[4] = 1000.0, p.col_lb[0] = -kInf, r.z[1] = 1000.0 + 1e-7;  // a residual on a column with no bound on that side
    CHECK(!conic_infeasible_proven(p, cp, map, r, 1e-6));
  }
}

// MILP_CONIC_SPARSE (T-0954, off): the factorization of a quadratic row on its nonzeros.
namespace {

// The cone rows of x'Sx <= hi over the free columns 0..k-1; S as monomials c x_i x_j, i <= j.
struct QuadForm {
  Index k = 0;
  std::map<std::pair<Index, Index>, double> c;
  void square(const std::vector<std::pair<Index, double>>& a, double w) {  // + w (a'x)^2
    for (size_t s = 0; s < a.size(); ++s) {
      for (size_t t = s; t < a.size(); ++t) {
        const auto [i, j] = std::minmax(a[s].first, a[t].first);
        c[{i, j}] += (s == t ? 1.0 : 2.0) * w * a[s].second * a[t].second;
      }
    }
  }
  MipProblem problem(double hi) const {
    MipProblem p;
    const size_t n = static_cast<size_t>(k);
    p.cost.assign(n, 0.0), p.col_lb.assign(n, -kInf), p.col_ub.assign(n, kInf), p.is_int.assign(n, 0);
    p.A = SparseMatrix::from_triplets(k, 0, {}, {}, {});
    QuadRow q;
    for (const auto& [ij, v] : c) q.qi.push_back(ij.first), q.qj.push_back(ij.second), q.qc.push_back(v);
    q.hi = hi;
    p.quad_rows.push_back(q);
    return p;
  }
};

// The largest entry of |F'F - S| over the largest diagonal entry of S; the factor's rows in *rows.
double factor_error(const QuadForm& f, const ConicProblem& cp, Index* rows) {
  std::vector<std::vector<std::pair<Index, double>>> by_row(static_cast<size_t>(cp.G.num_minor));
  for (Index j = 0; j < cp.G.num_major; ++j) {
    for (Index t = cp.G.begin(j); t < cp.G.end(j); ++t) by_row[cp.G.index[t]].emplace_back(j, cp.G.value[t]);
  }
  std::map<std::pair<Index, Index>, double> d = f.c;
  double top = 0.0, worst = 0.0;
  for (const auto& [ij, v] : f.c) top = std::max(top, ij.first == ij.second ? v : 0.0);
  *rows = 0;
  for (size_t r = static_cast<size_t>(cp.l) + 2; r < by_row.size(); ++r, ++*rows) {
    for (const auto& [i, a] : by_row[r]) {
      for (const auto& [j, b] : by_row[r]) {
        if (i <= j) d[{i, j}] -= (i == j ? 1.0 : 2.0) * a * b;
      }
    }
  }
  for (const auto& [ij, v] : d) worst = std::max(worst, std::abs(v));
  return worst / top;
}

std::string format_g(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

}  // namespace

TEST(conic_sparse_factor) {
  std::mt19937 rng(954);
  auto draw = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  for (int rep = 0; rep < 60; ++rep) {
    // Sums of squares of sparse forms, fewer than columns in two of three (a singular S), weights over up to nine decades.
    QuadForm f;
    f.k = static_cast<Index>(draw(3, 40));
    const int squares = rep % 3 == 0 ? 2 * f.k : draw(1, static_cast<int>(f.k));
    for (int s = 0; s < squares; ++s) {
      std::vector<std::pair<Index, double>> a;
      std::set<Index> used;
      for (int t = draw(2, 5); t > 0; --t) {
        const Index j = static_cast<Index>(draw(0, static_cast<int>(f.k) - 1));
        if (used.insert(j).second) a.emplace_back(j, draw(1, 9) * (draw(0, 1) ? 1.0 : -1.0));
      }
      f.square(a, std::pow(10.0, rep % 2 ? draw(-6, 3) : 0));
    }
    const MipProblem p = f.problem(1.0);
    ConicProblem dense, sparse;
    std::string why;
    REQUIRE(conic_relaxation(p, dense, &why));
    Index nd = 0, ns = 0;
    const double ed = factor_error(f, dense, &nd);
    milp_test::ScopedEnv env("MILP_CONIC_SPARSE", "2");
    REQUIRE(conic_relaxation(p, sparse, &why));
    const double es = factor_error(f, sparse, &ns);
    CHECK(ed < 1e-11);
    CHECK(es < 1e-11);
    CHECK(ns <= f.k);
  }
  // Not positive semidefinite: -x1^2 in the last pivot, and a product left on zero diagonals.
  milp_test::ScopedEnv env("MILP_CONIC_SPARSE", "2");
  for (const double last : {1.0 - 1e-3, 0.0}) {
    QuadForm f;
    f.k = 3;
    f.c = {{{0, 0}, 1.0}, {{0, 1}, last == 0.0 ? 0.0 : 2.0}, {{1, 1}, last}, {{1, 2}, last == 0.0 ? 1.0 : 0.0}};
    ConicProblem cp;
    std::string why;
    CHECK(!conic_relaxation(f.problem(1.0), cp, &why));
    CHECK(why == "a quadratic row is not positive semidefinite");
  }
}

// One row sum (x_i - x_{i+1})^2 <= r over 5,000 columns, x_0 = 0, the last at least 100: possible from r = 1e4 / 4999 on.
TEST(conic_sparse_wide_row) {
  QuadForm f;
  f.k = 5000;
  for (Index i = 0; i + 1 < f.k; ++i) f.square({{i, 1.0}, {i + 1, -1.0}}, 1.0);
  for (const bool possible : {false, true}) {
    MipProblem p = f.problem(possible ? 4.0 : 1.0);
    p.col_lb.assign(5000, 0.0), p.col_ub.assign(5000, 1000.0);
    p.col_ub[0] = 0.0, p.col_lb[4999] = 100.0;
    ConicProblem cp;
    ConicMap map;
    std::string why;
    CHECK(!conic_relaxation(p, cp, &why, &map));  // off: the cap counts 5000^3 / 3
    CHECK(why == "a dense quadratic row is too large for the conic form");
    milp_test::ScopedEnv env("MILP_CONIC_SPARSE", "1");
    REQUIRE(conic_relaxation(p, cp, &why, &map));
    CHECK(cp.G.index.size() < 30000);
    const ConicResult r = solve_conic(cp, ConicOptions());
    CHECK(r.status == (possible ? ConicStatus::Optimal : ConicStatus::PrimalInfeasible));
    CHECK(map.sparse && map.cone_gap.size() == 1 && map.cone_gap[0] > 0.0 && map.cone_gap[0] < 1e-3);
    if (!possible) CHECK(conic_infeasible_proven(p, cp, map, r, 1e-6));
    if (possible) CHECK(p.max_violation(std::vector<double>(r.x.begin(), r.x.begin() + 5000)) <= 1e-6);
    if (possible) continue;
    // The same row up to 1e4: the certificate's own multipliers of the bounds leave it 1e-4 of its worth.
    p.col_ub.assign(5000, 10000.0), p.col_ub[0] = 0.0;
    REQUIRE(conic_relaxation(p, cp, &why, &map));
    const ConicResult far = solve_conic(cp, ConicOptions());
    CHECK(far.status == ConicStatus::PrimalInfeasible && conic_infeasible_proven(p, cp, map, far, 1e-6));
    // The factor's error is charged: with one of the row's own size nothing is left of the proof.
    ConicMap loose = map;
    loose.cone_gap[0] = 2.0;
    CHECK(!conic_infeasible_proven(p, cp, loose, far, 1e-6));
    // A free column: its residual, and the factor's error, may be anything.
    p.col_ub[17] = kInf;
    REQUIRE(conic_relaxation(p, cp, &why, &map));
    CHECK(std::isinf(map.cone_gap[0]));
    const ConicResult open = solve_conic(cp, ConicOptions());
    CHECK(open.status != ConicStatus::PrimalInfeasible || !conic_infeasible_proven(p, cp, map, open, 1e-6));
  }
}

// Feasible models with a sparse row and data around 1e5 to 1e9 (a grid's squares of differences, all columns near one value,
// that point optimal): the method calls some of them primal infeasible, and none of those claims is proven.
TEST(conic_sparse_false_claims) {
  std::mt19937 rng(9540);
  auto draw = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  milp_test::ScopedEnv env("MILP_CONIC_SPARSE", "2");
  int claims = 0;
  for (int rep = 0; rep < 60; ++rep) {
    const Index side = 20;
    QuadForm f;
    f.k = side * side;
    for (Index i = 0; i < side; ++i) {
      for (Index j = 0; j < side; ++j) {
        const Index at = i * side + j;
        if (j + 1 < side) f.square({{at, 1.0}, {at + 1, -1.0}}, std::pow(10.0, draw(0, 4)));
        if (i + 1 < side) f.square({{at, 1.0}, {at + side, -1.0}}, std::pow(10.0, draw(0, 4)));
      }
    }
    const double c0 = draw(1, 1000) * std::pow(10.0, draw(3, 6));
    std::vector<double> x;
    for (Index j = 0; j < f.k; ++j) x.push_back(c0 + draw(-1, 1));
    MipProblem p = f.problem(0.0);
    QuadRow& q = p.quad_rows[0];
    for (size_t t = 0; t < q.qc.size(); ++t) {
      p.cost[q.qi[t]] -= q.qc[t] * x[q.qj[t]], p.cost[q.qj[t]] -= q.qc[t] * x[q.qi[t]];
    }
    double value = 0.0;  // by differences: exact
    for (const auto& [ij, v] : f.c) {
      if (ij.first != ij.second) value += -0.5 * v * (x[ij.first] - x[ij.second]) * (x[ij.first] - x[ij.second]);
    }
    for (Index j = 0; j < f.k; j += 5) {
      const double a = draw(1, 5) * (draw(0, 1) ? 1.0 : -1.0);
      q.idx.push_back(j), q.val.push_back(a), p.cost[j] -= a, value += a * x[j];
    }
    q.hi = value;
    if (rep % 2) {
      for (Index j = 0; j < f.k; ++j) p.col_lb[j] = x[j] - draw(1, 100), p.col_ub[j] = x[j] + draw(1, 100);
    }
    ConicProblem cp;
    ConicMap map;
    std::string why;
    REQUIRE(conic_relaxation(p, cp, &why, &map));
    const ConicResult r = solve_conic(cp, ConicOptions());
    if (r.status != ConicStatus::PrimalInfeasible) continue;
    ++claims;
    CHECK(!conic_infeasible_proven(p, cp, map, r, 1e-6));
  }
  std::printf("  claims of infeasibility on feasible models: %d of 60, none proven\n", claims);
  CHECK(claims > 0);
}

// Tangents of a chain's row far from 0, with a linear part, for the upper and the negated lower side: a feasible point that
// holds the row with equality (steps of 1/32, every number exact) stays inside with QuadRow::exact_side. Plain sums cut it off.
TEST(conic_sparse_tangent_side) {
  std::mt19937 rng(9541);
  auto draw = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  const Index n = 257;
  int plain = 0;
  for (int rep = 0; rep < 200; ++rep) {
    const double c0 = std::ldexp(1.0, draw(16, 30)), sign = rep % 2 ? -1.0 : 1.0;
    QuadRow q;
    std::vector<double> x, at;
    for (Index j = 0; j < n; ++j) x.push_back(c0 + j / 32.0), at.push_back(x[j] + draw(-1000, 1000) * 1e-3);
    double side = (n - 1) / 1024.0;
    for (Index j = 0; j < n; ++j) {
      q.qi.push_back(j), q.qj.push_back(j), q.qc.push_back(sign * (j == 0 || j + 1 == n ? 1.0 : 2.0));
      if (j > 0) q.qi.push_back(j), q.qj.push_back(j - 1), q.qc.push_back(-2.0 * sign);
    }
    q.idx = {3, 200}, q.val = {2.0 * sign, -2.0 * sign}, side += 2.0 * (x[3] - x[200]);
    (sign > 0.0 ? q.hi : q.lo) = sign * side;
    std::vector<double> grad(static_cast<size_t>(n), 0.0);
    std::vector<std::pair<Index, double>> g;
    for (const bool exact : {false, true}) {
      q.exact_side = exact;
      double rhs = 0.0;
      REQUIRE(q.linearize(at.data(), grad, g, rhs));
      ExactSum over(-rhs);
      for (const auto& [j, v] : g) over.add_product(v, x[j]);
      if (exact) CHECK(over.value() <= 0.0);
      if (exact) CHECK(q.linearize(x.data(), grad, g, rhs) && std::abs(rhs) < 1e12);
      if (!exact) plain += over.value() > 1e-6;
    }
  }
  std::printf("  tangents that cut a feasible point off by over 1e-6 with plain sums: %d of 200\n", plain);
  CHECK(plain > 0);
}

// The same chain over 4,097 columns from 2^30 on, side 4: the point x_i = 2^30 + i / 32 holds it. The conic method's point
// misses by more than the tolerance, and the tangents there made the first LP infeasible.
TEST(conic_sparse_far_chain) {
  const double c0 = std::ldexp(1.0, 30), w = std::ldexp(1.0, -10);
  std::string text = "Minimize\n obj: x1\nSubject To\n c: [ ";
  for (int j = 0; j < 4097; ++j) {
    text += (j ? "+ " : "") + format_g(j == 0 || j == 4096 ? w : 2.0 * w) + " x" + std::to_string(j) + " ^ 2 ";
    if (j) text += "- " + format_g(2.0 * w) + " x" + std::to_string(j - 1) + " * x" + std::to_string(j) + " ";
    text += "\n ";
  }
  text += "] <= " + format_g(4.0 * w) + "\nBounds\n x0 = " + format_g(c0) + "\n";
  for (int j = 1; j < 4097; ++j) {
    text += " " + format_g(j < 4096 ? c0 - 256.0 : c0 + 128.0) + " <= x" + std::to_string(j) + " <= " + format_g(c0 + 384.0) + "\n";
  }
  milp_test::ScopedEnv env("MILP_CONIC_SPARSE", "1");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 10.0;
  CHECK(solve(read_lp_string(text + "End\n"), params).status != Status::Infeasible);
}

// MILP_OA_SIDE_EXACT (T-0973; on by default since T-1317, at 2 since T-1389, at 3 since T-1422): without it the same fault
// on a narrow chain (t0954's tight-2-58). 209 columns around 65,536, x_i = 65536 + i / 8 with x_0 fixed and the last at
// least its value: the one feasible point. The conic method's point misses the row a little, its tangent's plain side cut
// the feasible point off: INFEASIBLE.
TEST(oa_side_exact_far_chain) {
  const int n = 209;
  const double c0 = 65536.0;
  std::map<int, double> cost = {{20, 2},  {208, 3}, {13, -2}, {67, -1},  {64, 3},  {14, -3},  {79, -1}, {56, -2},
                                {30, -2}, {196, 1}, {193, -1}, {181, 3}, {113, 2}, {203, -2}, {27, -1}};
  std::string text = "Minimize\n obj:";
  double planted = 0.0;
  for (const auto& [j, v] : cost) {
    text += (v < 0.0 ? " - " : " + ") + format_g(std::abs(v)) + " x" + std::to_string(j);
    planted += v * (c0 + j / 8.0);
  }
  text += "\nSubject To\n c: [ ";
  for (int j = 0; j < n; ++j) {
    text += std::string(j ? "+ " : "") + (j == 0 || j + 1 == n ? "1" : "2") + " x" + std::to_string(j) + " ^ 2 ";
    if (j) text += "- 2 x" + std::to_string(j - 1) + " * x" + std::to_string(j) + " ";
    text += "\n ";
  }
  text += "] <= " + format_g((n - 1) / 64.0) + "\nBounds\n x0 = " + format_g(c0) + "\n";
  for (int j = 1; j < n; ++j) {
    const double x = c0 + j / 8.0;
    text += " " + format_g(j + 1 < n ? x - 256.0 : x) + " <= x" + std::to_string(j) + " <= " + format_g(x + 256.0) + "\n";
  }
  const Model m = read_lp_string(text + "End\n");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  for (const char* on : {"0", "1", "2", "3", static_cast<const char*>(nullptr)}) {  // 3 is the default
    milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", on);
    const SolveResult r = solve(m, params);
    std::printf("  MILP_OA_SIDE_EXACT %s: %s\n", on ? on : "unset", to_string(r.status));
    if (on && on[0] == '0') continue;  // INFEASIBLE when this was written: the fault
    CHECK(r.status != Status::Infeasible);
    if (r.status == Status::Optimal) CHECK(std::abs(r.objective - planted) <= 1e-4 * std::abs(planted));
  }
}

// The other half of the switch (T-1302): with the exact tangents a point stays outside by what the row really misses, and
// the miss must be measured as exactly. t0956's far-5-1-0-f-2^30-9563-151: every column at 2^30 gives 0 <= 1. The search
// took a point that misses the row by thousands beside terms of 1e19 for a solution, and "nothing better" was INFEASIBLE.
TEST(oa_side_exact_far_feasible) {
  const Model m = read_lp_string(
      "min\n obj: - 7 x0 - 8 x1 - 5 x2 + 5 x3 + 15 x4\nst\n q: [ 3 x0^2 - 6 x0 * x1 + 12 x1^2 - 18 x1 * x2 + 14 x2^2"
      " - 10 x2 * x3 + 13 x3^2 - 16 x3 * x4 + 8 x4^2 ] <= 1.0\nbounds\n x0 = 1073741824\n x1 free\n x2 free\n x3 free\n"
      " x4 free\nend\n");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const SolveResult r = solve(m, params);
  std::printf("  %s %.9g\n", to_string(r.status), r.objective);
  CHECK(r.status != Status::Infeasible);
  CHECK(r.status != Status::InfeasibleOrUnbounded);
  if (r.status == Status::Optimal) CHECK_NEAR(r.objective, -12.2253153, 1e-3);  // -sqrt(c' Q^-1 c) without x0
}

// t0956's far-15-100-1-f-2^31-9564-34: sum w_i (x_i - x_{i+1})^2 <= 100 with x_0 near 2^31, where the columns are 5e-7
// apart. The relaxation around its own point is right and misses the row by 4e-6, 4e-8 of its side; judged by 1e-6 as it
// is, the point was refused and the search ended without one. With the costs' sums C_i = c_0 + .. + c_i, all of them 0 in
// the end, the optimum is -sqrt(100 sum C_i^2 / w_i).
TEST(oa_side_exact_far_point_by_its_side) {
  constexpr int kLinks = 14;
  const int w[kLinks] = {9, 8, 5, 6, 1, 3, 3, 4, 4, 4, 5, 1, 8, 7};
  const int c[kLinks + 1] = {2, 2, 5, -5, -7, 3, -6, -5, 9, -2, -3, -9, -7, 4, 19};
  auto term = [](int v, const std::string& of) { return (v < 0 ? " - " : " + ") + std::to_string(std::abs(v)) + " " + of; };
  std::string obj = " obj:", q = " q: [", free;
  double part = 0.0, total = 0.0;
  for (int i = 0; i <= kLinks; ++i) {
    const std::string x = "x" + std::to_string(i);
    obj += term(c[i], x);
    q += term((i > 0 ? w[i - 1] : 0) + (i < kLinks ? w[i] : 0), x + "^2");
    if (i > 0) free += " " + x + " free\n";
    if (i == kLinks) break;
    q += term(-2 * w[i], x + " * x" + std::to_string(i + 1));
    part += c[i], total += part * part / w[i];
  }
  const Model m = read_lp_string("min\n" + obj + "\nst\n" + q + " ] <= 100\nbounds\n 2147483648 <= x0 <= 2147483649\n" +
                                 free + "end\n");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const SolveResult r = solve(m, params);
  std::printf("  %s %.9g, expected %.9g\n", to_string(r.status), r.objective, -std::sqrt(100.0 * total));
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, -std::sqrt(100.0 * total), 1e-3);
  REQUIRE(r.x.size() == kLinks + 1);
  CHECK(quad_point_miss(m, r.x).miss <= 1e-6 * 100.0);
}

// The conic relaxation around a point of its own (conic/recentre.hpp): a chain of 65 columns, sum 64 (x_i - x_{i+1})^2 <=
// side, x_0 = 2^27 and the last at least 2^27 + 1, has a point from side = 64 / 64 on. The shifted model is the same one
// (its linear part exact, its side rounded outwards), short of that side it is proven infeasible, and beyond it a point
// holds.
TEST(recentred_conic_far_chain) {
  constexpr Index n = 65;
  const double c0 = std::ldexp(1.0, 27);
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) {
    b.add_col("x" + std::to_string(j), 0.0, j == 0 ? c0 : j + 1 == n ? c0 + 1.0 : c0 - 256.0, j == 0 ? c0 : c0 + 256.0);
  }
  b.add_coef(b.add_row("r", -kInf, c0 + 0.5), 1, 1.0);
  const Model m = b.build();
  for (const double side : {0.99, 1.0625}) {
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    QuadRow q;
    for (Index j = 0; j < n; ++j) {
      q.qi.push_back(j), q.qj.push_back(j), q.qc.push_back(j == 0 || j + 1 == n ? 64.0 : 128.0);
      if (j > 0) q.qi.push_back(j), q.qj.push_back(j - 1), q.qc.push_back(-128.0);
    }
    q.hi = side, q.exact_side = q.exact_miss = true;
    p.quad_rows.push_back(q);
    std::vector<double> at(static_cast<size_t>(n));
    for (size_t j = 0; j < at.size(); ++j) at[j] = c0 + 0.1 * static_cast<double>(j % 7);
    Recentred r;
    REQUIRE(recentre(p, at, r));
    CHECK(r.exact);
    // A point has the same miss in both, but for the side's rounding outwards.
    std::vector<double> x(at.size()), y(at.size());
    for (size_t j = 0; j < x.size(); ++j) x[j] = c0 + static_cast<double>(j * j % 11) / 8.0, y[j] = x[j] - r.centre[j];
    const QuadRow &here = p.quad_rows[0], &moved = r.p.quad_rows[0];
    const double miss = here.violation(x.data()) * here.side_scale(), there = moved.violation(y.data()) * moved.side_scale();
    CHECK(miss > 600.0);
    CHECK(there <= miss && miss - there < 1e-6);
    ConicOptions co;
    co.time_limit = 10.0;
    const Logger log(0);
    const auto measure = [&](const std::vector<double>& pt) { return p.max_violation(pt); };
    const RecentredConic c = recentred_conic(p, at, co, measure, 1e-6, log);
    std::printf("  side %g: %s, violation %.2e\n", side, c.infeasible ? "infeasible" : "a point", c.violation);
    CHECK(c.infeasible == (side < 1.0));
    if (side < 1.0) continue;
    REQUIRE(c.x.size() == at.size());
    CHECK(c.violation <= 1e-6);
    CHECK(p.quad_rows[0].violation(c.x.data()) <= 1e-6);
    CHECK(c.cr.status == ConicStatus::Optimal);  // the run that the point is of, for the caller's bound
    CHECK(c.cr.x == c.x);
  }
  // Decimal coefficients: the new linear part is rounded, so nothing may be proven of the model. A cone is not moved.
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  QuadRow q;
  q.qi = {0, 1, 1}, q.qj = {0, 0, 1}, q.qc = {0.1, -0.2, 0.1};
  q.hi = 1.0;
  p.quad_rows.push_back(q);
  std::vector<double> at(static_cast<size_t>(n), c0 + 1.0 / 3.0);
  Recentred r;
  REQUIRE(recentre(p, at, r));
  CHECK(!r.exact);
  p.quad_rows[0].cone = true;
  CHECK(!recentre(p, at, r));
}

// Two chains of t0956-set on which the conic method stops, also around its own points. slack 956030203: nearly parallel
// exact tangents ended the search's LP without a point, though it had been at the optimum with a miss of 4.5e-6 of the
// side; that point is moved onto the row (MipResult::missed_x). low 956001127: x_14 is at least 246960 and x_0 = 0, so the
// 14 squares sum to at least 246960^2 / 14 = 4356374400, above the side; the stopped run's multipliers prove it.
TEST(oa_side_exact_conic_stops) {
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const Model m = read_lp_string(
      "min\n obj: x7\nst\n q: - 2898 x0 + 12754 x1 - 23986 x2 + 23454 x3 - 10908 x4 + 3584 x5 + 840 x6 - 2840 x7"
      " + [ 9 x0^2 - 18 x0 * x1 + 17 x1^2 - 16 x1 * x2 + 17 x2^2 - 18 x2 * x3 + 18 x3^2 - 18 x3 * x4 + 11 x4^2"
      " - 4 x4 * x5 + 7 x5^2 - 10 x5 * x6 + 7 x6^2 - 4 x6 * x7 + 2 x7^2 ] <= -2115319\nbounds\n x0 = -39\n"
      " -19920 <= x1 <= 20080\n -18989 <= x2 <= 21011\n -19494 <= x3 <= 20506\n -18696 <= x4 <= 21304\n"
      " -17832 <= x5 <= 22168\n -17128 <= x6 <= 22872\n 4842 <= x7 <= 24842\nend\n");
  SolveResult r = solve(m, params);
  std::printf("  %s %.9g\n", to_string(r.status), r.objective);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 4842.0, 1e-3);
  REQUIRE(r.x.size() == 8);
  CHECK(quad_point_miss(m, r.x).miss <= 1e-6 * 2115319.0);

  std::string text = "min\n obj: x14\nst\n q: [ x0^2", box = " x0 = 0\n";
  for (int j = 1; j <= 14; ++j) {
    const std::string x = "x" + std::to_string(j);
    text += " - 2 x" + std::to_string(j - 1) + " * " + x + (j < 14 ? " + 2 " : " + ") + x + "^2";
    const double lo = 17640.0 * j - 10010.0;
    box += " " + format_g(j < 14 ? lo : 246960.0) + " <= " + x + " <= " + format_g(lo + 20020.0) + "\n";
  }
  r = solve(read_lp_string(text + " ] <= 4352018025\nbounds\n" + box + "end\n"), params);
  std::printf("  %s\n", to_string(r.status));
  CHECK(r.status == Status::Infeasible);
}

// t0956-set's infeas-60-1-1-I-9561-100, cut down to the 23 columns that show the fault: the form is a'x squared / 2 plus
// 3/2 of b'x squared, and the model is infeasible. The search without objective took a point far out for a
// solution, whose miss of the row is small beside its terms only, and the ray from there made the answer UNBOUNDED.
TEST(oa_side_exact_infeasible_is_not_unbounded) {
  constexpr int kN = 23;
  const int a[kN] = {8, 12, -9, -12, -7, -1, 10, 10, -15, -11, 0, -9, 4, -8, -5, 13, -7, 0, -1, 4, -3, 0, 3};
  const int b[kN] = {0, 4, -5, -4, 5, 3, 2, 2, -3, 1, 8, -5, -4, 0, 7, 1, 5, -8, -5, -4, -7, -8, 7};
  const int lin[kN] = {-16, -48, 48, 48, -16, -16, -32, -32, 48, 16, -48, 48, 16, 16, -32, -32, -16, 48, 32, 16, 48,
      48, -48};
  const int row[kN] = {-106, -234, 213, 234, -1, -43, -170, -170, 255, 127, -150, 213, 22, 106, -65, -191, -1, 150,
      107, 22, 171, 150, -171};
  const double lo[kN] = {-kInf, -6, -kInf, -4, -kInf, -kInf, -kInf, -1, -kInf, -kInf, -6, -1, -kInf, -kInf, -kInf,
      -2, -kInf, -kInf, -kInf, 1, -kInf, -kInf, -5};
  const double hi[kN] = {kInf, kInf, kInf, 3, kInf, kInf, kInf, -1, kInf, kInf, -1, -1, -1, kInf, kInf, 3, kInf,
      kInf, kInf, 1, -1, kInf, kInf};
  auto term = [](double v, const std::string& of) { return (v < 0.0 ? " - " : " + ") + format_g(std::abs(v)) + " " + of; };
  std::string q = " q:", l = " l:", box;
  for (int i = 0; i < kN; ++i) {
    const std::string x = "x" + std::to_string(i);
    if (lin[i]) q += term(lin[i], x);
    l += term(row[i], x);
    const auto end = [](double v) { return is_finite(v) ? format_g(v) : std::string(v < 0.0 ? "-inf" : "inf"); };
    box += " " + end(lo[i]) + " <= " + x + " <= " + end(hi[i]) + "\n";
  }
  q += " + [";
  for (int i = 0; i < kN; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double v = (i == j ? 0.5 : 1.0) * (a[i] * a[j] + 3 * b[i] * b[j]);
      if (v != 0.0) q += term(v, "x" + std::to_string(i) + (i == j ? " ^ 2" : " * x" + std::to_string(j)));
    }
    q += "\n";
  }
  const Model m = read_lp_string("min\n obj: x0\nst\n" + q + " ] <= 2346\n" + l + " >= 1112\nbounds\n" + box + "end\n");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const SolveResult r = solve(m, params);
  std::printf("  %s\n", to_string(r.status));
  CHECK(r.status != Status::Unbounded);
  CHECK(r.status != Status::Optimal);
}

// A start that misses a row by what is small beside its terms only bounds no search. The first model (T-1302's review; feasible
// with room at 2^28 + (4, 1/4, 0, 0, -5, -47/8, 7, -1, -1)) is searched again from the conic rounding's point, 4.9e-4 of the
// side outside: its objective -50.63617 as the cutoff pruned the optimum -50.636013, INFEASIBLE. In the second the start given
// misses by 3, with the objective -2: the start repair keeps y = 0 and finds -1, and nothing better than -2 made that OPTIMAL.
TEST(oa_side_exact_start_that_misses) {
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const Model again = read_lp_string(
      "min\n obj: - 7 x3 + 4 x5 + 2 x8 + 268435456\nst\n r0: 20 x4 - 26 x5 - 4 x6 + 10 x7 + [ 2 x0^2 - 4 x0 * x1 + 66 x1^2"
      " - 128 x1 * x2 + 65 x2^2 - 2 x2 * x3 + 2 x3^2 - 2 x3 * x4 + 6 x4^2 - 10 x4 * x5 + 6 x5^2 - 2 x5 * x6 + 2 x6^2"
      " - 2 x6 * x7 + 3 x7^2 - 4 x7 * x8 + 2 x8^2 ] <= 307\n r1: x0 - 3 x3 - x5 - 3 x1 <= -1610612726\n"
      " r2: 2 x2 + 2 x5 - x4 - 3 x0 <= -18\nbounds\n x0 = 268435460\n x1 free\n x2 >= 268435456\n x3 free\n"
      " x4 = 268435451\n 268435450 <= x5 <= 268435457\n 268435462 <= x6 <= 268436462\n x7 free\n x8 free\n"
      "general\n x0 x2\nend\n");
  SolveResult r = solve(again, params);
  std::printf("  %s %.10g\n", to_string(r.status), r.objective);
  CHECK(r.status != Status::Infeasible);
  CHECK(r.status != Status::InfeasibleOrUnbounded);
  if (r.status == Status::Optimal) CHECK_NEAR(r.objective, -50.636013, 1e-3);

  const Model first = read_lp_string(
      "min\n obj: x0 - x1 - 0.5 y\nst\n q: [ x0^2 - 2 x0 * x1 + x1^2 ] <= 1\n one: y + z = 1\nbounds\n"
      " 268435200 <= x0 <= 268435712\n x1 = 268435456\nbinary\n y z\nend\n");
  REQUIRE(first.num_cols() == 4 && first.col_names[2] == "y");
  r = solve(first, params, {268435454.0, 268435456.0, 0.0, 1.0});
  std::printf("  %s %.10g\n", to_string(r.status), r.objective);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, -1.5, 1e-3);
}

// Integers at 2^13 folded into the side of a row (MILP_QUAD_INT_SLACK) make it 1.8e9 where the row's is 67684: the search took
// a point that misses the row by 1826, and the answer was that point moved onto the row, -108.26 with a bound of -169.21.
TEST(oa_side_exact_folded_side) {
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 20.0, params.deterministic = true;
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "1"), cap("MILP_QC_SIDE_CAP", "1");
  const Model m = read_lp_string(
      "min\n obj: 3 x2 - 5 x3 + 2 x5 - 4 x7 - 2 x8 + 49152\nst\n r0: 4 x0 - 2 x3 + 19 x4 - 12 x5 - 16 x6 + 15 x8"
      " + [ 5 x0^2 - 10 x0 * x1 + 6 x1^2 - 2 x1 * x2 + 3 x2^2 - 2 x2 * x3 - 2 x2 * x9 + 33 x3^2 - 64 x3 * x4 + 96 x4^2"
      " - 128 x4 * x5 + 65 x5^2 - 2 x5 * x6 + 2 x6^2 - 2 x6 * x7 + 2 x7^2 - 2 x7 * x8 + 65 x8^2 - 128 x8 * x9 + 65 x9^2 ]"
      " <= 67684\n r1: - 3 x7 <= -24557\n r2: 3 x4 <= 24571\n r3: 2 x9 + 3 x2 + 3 x6 <= 65532\nbounds\n x0 free\n x1 free\n"
      " -inf <= x2 <= 9189\n x3 free\n -inf <= x4 <= 8191\n -inf <= x5 <= 8191\n -inf <= x6 <= 8204\n 8181 <= x7 <= 9186\n"
      " 8181 <= x8 <= 9186\n x9 = 8184\ngeneral\n x0 x4 x6\nend\n");
  const SolveResult r = solve(m, params);
  std::printf("  %s %.10g\n", to_string(r.status), r.objective);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, -169.19827, 1e-2);
}

// sum w_i (x_i+1 - x_i)^2 <= side, x_0 = first, the last at least `last`, every column within [first - 256, last + 256].
static SolveResult solve_chain(const std::vector<double>& w, double first, double last, double side) {
  const size_t n = w.size() + 1;
  std::string text = "Minimize\n obj: x1\nSubject To\n c: [ ";
  for (size_t j = 0; j < n; ++j) {
    const double left = j ? w[j - 1] : 0.0, right = j + 1 < n ? w[j] : 0.0;
    text += (j ? "+ " : "") + format_g(left + right) + " x" + std::to_string(j) + " ^ 2 ";
    if (j) text += "- " + format_g(2.0 * left) + " x" + std::to_string(j - 1) + " * x" + std::to_string(j) + " ";
    text += "\n ";
  }
  text += "] <= " + format_g(side) + "\nBounds\n x0 = " + format_g(first) + "\n";
  for (size_t j = 1; j < n; ++j) {
    text += " " + format_g(j + 1 < n ? first - 256.0 : last) + " <= x" + std::to_string(j) + " <= " + format_g(last + 256.0) + "\n";
  }
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 60.0, params.deterministic = true;
  return solve(read_lp_string(text + "End\n"), params);
}

// conic_sparse_far_chain's chain over n = 2^k + 1 columns, its last at least 2^30 + (n - 1) / 32 and its side `share` of the
// least that has a point: at 1 the one point is x_i = 2^30 + i / 32 (Cauchy-Schwarz), below it there is none.
static SolveResult far_chain(int n, double share) {
  const double c0 = std::ldexp(1.0, 30), w = std::ldexp(1.0, -10);
  return solve_chain(std::vector<double>(static_cast<size_t>(n - 1), w), c0, c0 + (n - 1) / 32.0, share * (n - 1) * w / 1024.0);
}

// MILP_OA_SIDE_EXACT=2 (T-1326): the proof of infeasibility for the 4,097 columns, which have a point, took 200 LPs with
// tangents as long as the row and a matrix of its columns squared (value 1: Work 8.8e8, 0.8 GB, 3.3 s). Counted, not timed.
// Just short of its side the chain is still proven to have no point. The default, 3 (T-1422), does the same here.
TEST(oa_side_exact_bounded_proof) {
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", nullptr), sparse("MILP_CONIC_SPARSE", "1");
  for (const char* value : {static_cast<const char*>(nullptr), "2"}) {
    env.set("MILP_OA_SIDE_EXACT", value);
    const SolveResult r = far_chain(4097, 1.0);
    std::printf("  %s %.10g, work %lld\n", to_string(r.status), r.objective, static_cast<long long>(r.stats.work));
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, std::ldexp(1.0, 30) + 1.0 / 32.0, 1.0);
    CHECK(r.stats.work < 20'000'000);
    CHECK(far_chain(4097, 0.99).status == Status::Infeasible);
  }
}

// ... and the 2,049 columns that MILP_OA_SIDE_EXACT=0 calls infeasible have their point with 2 as with 1 (Work 4.9e8 there).
TEST(oa_side_exact_bounded_keeps_the_point) {
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "2");
  const SolveResult r = far_chain(2049, 1.0);
  std::printf("  %s %.10g, work %lld\n", to_string(r.status), r.objective, static_cast<long long>(r.stats.work));
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, std::ldexp(1.0, 30) + 1.0 / 32.0, 1.0);
  CHECK(r.stats.work < 50'000'000);
}

// ... and where the conic method claims that a chain has no point, MILP_CONIC_INFEAS's proof of that is bounded too (T-1326's
// review): 1,025 columns, weights of two decimals, the side 0.9 of the least that has a point, so there is none. The two
// proofs asked for find none and took Work 3.9e9 at 1; at 2 each has 2e8 units, and as many for its convexity tests.
TEST(oa_side_exact_bounded_claim) {
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", "2");
  std::mt19937 rng(16);
  std::vector<double> w(1024);
  double inverse = 0.0;
  for (double& v : w) v = static_cast<double>(10 + rng() % 291) / 100.0, inverse += 1.0 / v;
  const double first = 1048576.0, length = 256.0;
  const SolveResult r = solve_chain(w, first, first + length, 0.9 * length * length / inverse);
  std::printf("  %s, work %lld\n", to_string(r.status), static_cast<long long>(r.stats.work));
  CHECK(r.status == Status::Infeasible || r.status == Status::NumericalError);
  CHECK(r.stats.work < 1'000'000'000);
}

// MILP_OA_SIDE_EXACT=3 (T-1360): a chain of 4,097 columns without a point. Its row is too long for the conic form, so only the
// search's rounds of tangents are left, and at 1 and 2 they went on for 200 LPs of hundreds of pivots each. Each run of
// rounds has 2e8 units now, and nothing is claimed for the stop. (Work 1.2e11 at 2, 2.8e9 at 3.)
TEST(oa_side_exact_bounded_rounds) {
  milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", nullptr), sparse("MILP_CONIC_SPARSE", nullptr);  // (the default)
  std::mt19937 rng(16);
  std::vector<double> w(4096);
  double inverse = 0.0;
  for (double& v : w) v = static_cast<double>(10 + rng() % 291) / 100.0, inverse += 1.0 / v;
  const double first = 1048576.0, length = 1024.0;
  const SolveResult r = solve_chain(w, first, first + length, 0.9 * length * length / inverse);
  std::printf("  %s, work %lld\n", to_string(r.status), static_cast<long long>(r.stats.work));
  CHECK(r.status == Status::Infeasible || r.status == Status::NumericalError);
  CHECK(r.stats.work < 10'000'000'000);
}

// ... and a row as long whose problem has an optimum keeps all its rounds, and the answer: minimize -c'x over five of 2,200
// columns in sum a_i x_i^2 + x_0 x_1 / 2 <= 1, 0 <= x <= 1. The optimum is -sqrt(sum c_i^2 / a_i), its x_i below 1.
TEST(oa_side_exact_bounded_rounds_keep_the_answer) {
  milp_test::ScopedEnv sparse("MILP_CONIC_SPARSE", nullptr);
  const double cost[] = {1.0, 1.5, 0.75, 2.0, 1.25};
  std::string text = "Minimize\n obj: ", row = "Subject To\n c: [ 0.5 x0 * x1 ", bounds = "Bounds\n";
  double square = 0.0;
  for (int j = 0; j < 2200; ++j) {
    const double a = static_cast<double>(80 + j * 37 % 121) / 100.0;
    row += "+ " + format_g(a) + " x" + std::to_string(j) + " ^ 2\n ";
    bounds += " 0 <= x" + std::to_string(j) + " <= 1\n";
    if (j % 400 != 200 || j > 2000) continue;
    const double c = cost[j / 400];
    text += "- " + format_g(c) + " x" + std::to_string(j) + " ";
    square += c * c / a;
  }
  const Model m = read_lp_string(text + "\n" + row + "] <= 1\n" + bounds + "End\n");
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 60.0, params.deterministic = true;
  long long work[2] = {0, 0};
  for (const int value : {2, 3}) {
    milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", value == 2 ? "2" : "3");
    const SolveResult r = solve(m, params);
    std::printf("  %d: %s %.10g (%.10g), work %lld\n", value, to_string(r.status), r.objective, -std::sqrt(square),
                static_cast<long long>(r.stats.work));
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -std::sqrt(square), 1e-4);
    work[value - 2] = static_cast<long long>(r.stats.work);
  }
  CHECK(work[0] == work[1]);
}

// The exact side of a short row whose columns stand far apart in the model: the tangent of (x - y)^2 <= 1/64 at
// (2^30 + 1/2, 2^30) is x - y <= 1/2 - 1/4 + 1/64, and the scratch is left zero.
TEST(oa_side_exact_short_row) {
  const Index i = 7, j = 99999;
  std::vector<double> x(100000, 3.0), grad(x.size(), 0.0);
  x[i] = std::ldexp(1.0, 30) + 0.5, x[j] = std::ldexp(1.0, 30);
  QuadRow q;
  q.qi = {i, j, j}, q.qj = {i, i, j}, q.qc = {1.0, -2.0, 1.0};
  q.hi = 1.0 / 64.0;
  q.exact_side = true;
  std::vector<std::pair<Index, double>> g;
  double rhs = 0.0;
  for (int rep = 0; rep < 2; ++rep) {
    REQUIRE(q.linearize(x.data(), grad, g, rhs));
    std::sort(g.begin(), g.end());
    REQUIRE(g.size() == 2);
    CHECK(g[0] == std::make_pair(i, 1.0) && g[1] == std::make_pair(j, -1.0));
    CHECK(rhs >= 0.265625 && rhs <= 0.265625 + 1e-9);
    CHECK(std::all_of(grad.begin(), grad.end(), [](double v) { return v == 0.0; }));
  }
}

// sum (x_i - x_{i+1})^2 <= r over 3,000 columns, x_0 = 0, the last at least 100, the rest free: possible from
// r = 1e4 / 2999 on. conic_infeasible_proven has no proof on free columns; with MILP_CONIC_INFEAS (the default)
// its proof is the one asked.
TEST(conic_sparse_free_chain_with_infeas) {
  milp_test::ScopedEnv sparse("MILP_CONIC_SPARSE", "1"), infeas("MILP_CONIC_INFEAS", nullptr);
  SolverParams params;
  params.verbosity = 0, params.threads = 1, params.time_limit = 30.0;
  for (const bool possible : {false, true}) {
    std::string text = "Minimize\n obj: x0\nSubject To\n c: [ ";
    for (int j = 0; j < 3000; ++j) {
      text += std::string(j ? "+ " : "") + (j == 0 || j == 2999 ? "1" : "2") + " x" + std::to_string(j) + " ^ 2 ";
      if (j) text += "- 2 x" + std::to_string(j - 1) + " * x" + std::to_string(j) + " ";
      text += "\n ";
    }
    text += std::string("] <= ") + (possible ? "4" : "1") + "\nBounds\n x0 = 0\n";
    for (int j = 1; j < 2999; ++j) text += " x" + std::to_string(j) + " free\n";
    const Status st = solve(read_lp_string(text + " x2999 >= 100\nEnd\n"), params).status;
    if (!possible) CHECK(st == Status::Infeasible);
    if (possible) CHECK(st != Status::Infeasible);
  }
}
