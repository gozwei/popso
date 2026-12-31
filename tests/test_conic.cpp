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

#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/core/exact_sum.hpp"
#include "milp/io/lp_reader.hpp"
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

// MILP_OA_SIDE_EXACT (T-0973, off): the same fault on a narrow chain at default settings (t0954's tight-2-58). 209 columns
// around 65,536, x_i = 65536 + i / 8 with x_0 fixed and the last at least its value: the one feasible point. The conic
// method's point misses the row a little, its tangent's plain side cut the feasible point off: INFEASIBLE.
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
  for (const char* on : {static_cast<const char*>(nullptr), "1"}) {
    milp_test::ScopedEnv env("MILP_OA_SIDE_EXACT", on);
    const SolveResult r = solve(m, params);
    std::printf("  MILP_OA_SIDE_EXACT %s: %s\n", on ? on : "unset", to_string(r.status));
    if (!on) continue;  // INFEASIBLE when this was written: the fault
    CHECK(r.status != Status::Infeasible);
    if (r.status == Status::Optimal) CHECK(std::abs(r.objective - planted) <= 1e-4 * std::abs(planted));
  }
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
