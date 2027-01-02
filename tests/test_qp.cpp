// Tests for quadratic objectives: model, readers / writer, convexity test, the barrier on
// convex QPs (against a dense active-set enumeration) and the MIQP branch-and-bound (against
// enumeration of the integer values).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/exact_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/barrier.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_active.hpp"
#include "milp/qp/qp_presolve.hpp"
#include "milp/qp/quad_ray.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Dense = std::vector<std::vector<double>>;

// Full symmetric Q from the model's lower triangle triplets.
Dense dense_q(const Model& m) {
  const Index n = m.num_cols();
  Dense Q(n, std::vector<double>(n, 0.0));
  for (size_t k = 0; k < m.q_val.size(); ++k) {
    Q[m.q_row[k]][m.q_col[k]] += m.q_val[k];
    if (m.q_row[k] != m.q_col[k]) Q[m.q_col[k]][m.q_row[k]] += m.q_val[k];
  }
  return Q;
}

double q_entry(const Model& m, Index i, Index j) { return dense_q(m)[i][j]; }

// Solves the dense system M z = r by Gaussian elimination with partial pivoting; false if singular.
bool dense_solve(Dense M, std::vector<double> r, std::vector<double>& z) {
  const size_t n = r.size();
  for (size_t c = 0; c < n; ++c) {
    size_t p = c;
    for (size_t i = c + 1; i < n; ++i)
      if (std::abs(M[i][c]) > std::abs(M[p][c])) p = i;
    if (std::abs(M[p][c]) < 1e-11) return false;
    std::swap(M[p], M[c]);
    std::swap(r[p], r[c]);
    for (size_t i = c + 1; i < n; ++i) {
      const double f = M[i][c] / M[c][c];
      if (f == 0.0) continue;
      for (size_t k = c; k < n; ++k) M[i][k] -= f * M[c][k];
      r[i] -= f * r[c];
    }
  }
  z.assign(n, 0.0);
  for (size_t c = n; c-- > 0;) {
    double s = r[c];
    for (size_t k = c + 1; k < n; ++k) s -= M[c][k] * z[k];
    z[c] = s / M[c][c];
  }
  return true;
}

// Reference for a small strictly convex QP (dense rows): every combination of active sides of
// the rows and bounds is solved as an equality-constrained QP; the best feasible solution is the
// optimum (Q positive definite). Returns +inf if infeasible.
double reference_qp(const Model& m, std::vector<double>* xbest = nullptr) {
  const Index n = m.num_cols(), mr = m.num_rows();
  const Dense Q = dense_q(m);
  Dense A(mr, std::vector<double>(n, 0.0));
  for (Index j = 0; j < n; ++j)
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) A[m.A.index[p]][j] = m.A.value[p];
  // Constraint sides: rows then columns; state 0 inactive, 1 at lower, 2 at upper.
  const Index K = mr + n;
  std::vector<int> state(K, 0);
  double best = kInf;
  for (;;) {
    std::vector<std::vector<double>> rows;
    std::vector<double> rhs;
    bool ok = true;
    for (Index k = 0; k < K && ok; ++k) {
      if (state[k] == 0) continue;
      std::vector<double> a(n, 0.0);
      double b;
      if (k < mr) {
        a = A[k];
        b = state[k] == 1 ? m.row_lb[k] : m.row_ub[k];
      } else {
        a[k - mr] = 1.0;
        b = state[k] == 1 ? m.col_lb[k - mr] : m.col_ub[k - mr];
      }
      if (!std::isfinite(b)) ok = false;
      rows.push_back(a);
      rhs.push_back(b);
    }
    if (ok && rows.size() <= static_cast<size_t>(n)) {
      const size_t s = rows.size(), N = static_cast<size_t>(n) + s;
      Dense M(N, std::vector<double>(N, 0.0));
      std::vector<double> r(N, 0.0), z;
      for (Index i = 0; i < n; ++i) {
        for (Index j = 0; j < n; ++j) M[i][j] = Q[i][j];
        r[i] = -m.obj[i];
      }
      for (size_t t = 0; t < s; ++t) {
        for (Index j = 0; j < n; ++j) M[n + t][j] = M[j][n + t] = rows[t][j];
        r[n + t] = rhs[t];
      }
      if (dense_solve(M, r, z)) {
        std::vector<double> x(z.begin(), z.begin() + n);
        if (m.violation(x).max() <= 1e-9) {
          const double v = m.objective_value(x);
          if (v < best) {
            best = v;
            if (xbest) *xbest = x;
          }
        }
      }
    }
    Index k = 0;
    while (k < K && state[k] == 2) state[k++] = 0;
    if (k == K) break;
    ++state[k];
  }
  return best;
}

// Random small strictly convex QP: Q = F F^T + 0.1 I, a few ranged / one-sided rows, boxes.
Model random_qp(std::mt19937& rng, Index n, Index m) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  ModelBuilder b;
  std::vector<double> x0(n);
  for (Index j = 0; j < n; ++j) {
    x0[j] = u(rng);
    const int kind = static_cast<int>(rng() % 4);
    const double lo = kind == 3 ? -kInf : x0[j] - std::abs(u(rng)) - 0.1;
    const double hi = kind == 2 ? kInf : x0[j] + std::abs(u(rng)) + 0.1;
    b.add_col("x" + std::to_string(j), 3.0 * u(rng), lo, hi);
  }
  for (Index i = 0; i < m; ++i) {
    double act = 0.0;
    std::vector<double> a(n);
    for (Index j = 0; j < n; ++j) a[j] = rng() % 3 == 0 ? 0.0 : u(rng), act += a[j] * x0[j];
    const int kind = static_cast<int>(rng() % 3);
    const double lo = kind == 1 ? -kInf : act - std::abs(u(rng));
    const double hi = kind == 2 ? kInf : act + std::abs(u(rng));
    const Index r = b.add_row("r" + std::to_string(i), lo, hi);
    for (Index j = 0; j < n; ++j)
      if (a[j] != 0.0) b.add_coef(r, j, a[j]);
  }
  Model md = b.build();
  Dense F(n, std::vector<double>(n));
  for (auto& row : F)
    for (double& v : row) v = u(rng);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j <= i; ++j) {
      double s = i == j ? 0.1 : 0.0;
      for (Index k = 0; k < n; ++k) s += F[i][k] * F[j][k];
      md.add_q(i, j, s);
    }
  }
  return md;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  return p;
}

bool expect_error(const std::string& text, bool lp, const std::string& part) {
  try {
    if (lp) read_lp_string(text);
    else read_mps_string(text);
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(part) != std::string::npos) return true;
    std::printf("  error message was: %s\n", e.what());
    return false;
  }
  std::printf("  no error\n");
  return false;
}

}  // namespace

TEST(qp_model_objective_value) {
  ModelBuilder b;
  b.add_col("x", 1.0, -kInf, kInf);
  b.add_col("y", -2.0, -kInf, kInf);
  Model m = b.build();
  CHECK(!m.has_quadratic());
  m.add_q(0, 0, 2.0);  // x^2
  m.add_q(0, 1, 3.0);  // stored as (1, 0): 3 x y
  m.add_q(1, 1, 4.0);  // 2 y^2
  CHECK(m.has_quadratic());
  CHECK_EQ(m.q_row[1], 1);
  CHECK_EQ(m.q_col[1], 0);
  // 1*1 - 2*2 + 1 + 3*2 + 2*4 = 12
  CHECK_NEAR(m.objective_value({1.0, 2.0}), 12.0, 1e-12);
  const SparseMatrix L = m.q_lower();
  CHECK_EQ(L.nnz(), 3);
  m.q_row.push_back(0);  // upper triangle entry: invalid
  m.q_col.push_back(1);
  m.q_val.push_back(1.0);
  CHECK_THROWS(m.validate(), std::runtime_error);
}

TEST(qp_mps_sections) {
  const std::string head = "NAME q\nROWS\n N obj\n G c\nCOLUMNS\n x obj 1 c 1\n y obj 1 c 1\nRHS\n rhs c 1\n";
  const Model a = read_mps_string(head + "QUADOBJ\n x x 2\n x y 1\n y y 4\nENDATA\n");
  const Model b = read_mps_string(head + "QMATRIX\n x x 2\n x y 1\n y x 1\n y y 4\nENDATA\n");
  const Model c = read_mps_string(head + "QSECTION obj\n x x 2\n x y 1\n y x 1\n y y 4\nENDATA\n");
  const Model d = read_mps_string(head + "QSECTION\n x x 2\n y x 1\n x y 1\n y y 4\nENDATA\n");
  for (const Model* m : {&a, &b, &c, &d}) {
    CHECK_NEAR(q_entry(*m, 0, 0), 2.0, 1e-15);
    CHECK_NEAR(q_entry(*m, 0, 1), 1.0, 1e-15);
    CHECK_NEAR(q_entry(*m, 1, 1), 4.0, 1e-15);
  }
  CHECK(read_mps_string(head + "QSECTION c\n x x 1\nENDATA\n").has_quadratic_rows());  // a quadratic constraint
  CHECK(expect_error(head + "QSECTION z\n x x 1\nENDATA\n", false, "QSECTION for unknown row 'z'"));
  CHECK(expect_error(head + "QUADOBJ\n x z 1\nENDATA\n", false, "column 'z' in QUADOBJ"));
  CHECK(expect_error(head + "QUADOBJ\n x y\nENDATA\n", false, "QUADOBJ: expected"));
  // Round trip through the writer.
  const Model e = read_mps_string(write_mps_string(a));
  CHECK_EQ(e.q_lower().nnz(), 3);
  for (Index i = 0; i < 2; ++i)
    for (Index j = 0; j < 2; ++j) CHECK_NEAR(q_entry(e, i, j), q_entry(a, i, j), 0.0);
}

TEST(qp_lp_format_objective) {
  const Model m = read_lp_string("min\n obj: 3 x + [ 2 x ^ 2 + 3 x * y + y*y - z * x ] / 2 + 1\nst\n c: x + y + z >= 1\nend\n");
  // Objective 3x + x^2 + 1.5 xy + 0.5 y^2 - 0.5 xz + 1: Q_xx = 2, Q_xy = 1.5, Q_yy = 1, Q_xz = -0.5.
  CHECK_NEAR(m.obj[0], 3.0, 0.0);
  CHECK_NEAR(m.obj_offset, 1.0, 0.0);
  CHECK_NEAR(q_entry(m, 0, 0), 2.0, 1e-15);
  CHECK_NEAR(q_entry(m, 0, 1), 1.5, 1e-15);
  CHECK_NEAR(q_entry(m, 1, 1), 1.0, 1e-15);
  CHECK_NEAR(q_entry(m, 0, 2), -0.5, 1e-15);
  const std::vector<double> x = {1.0, 2.0, 3.0};
  CHECK_NEAR(m.objective_value(x), 3.0 + 1.0 + 3.0 + 2.0 - 1.5 + 1.0, 1e-12);
  // No divisor, and a negative bracket.
  const Model n = read_lp_string("max\n - [ x ^ 2 ]\nst\n x >= 1\nend\n");
  CHECK_NEAR(q_entry(n, 0, 0), -2.0, 1e-15);
  // The same model in MPS form.
  const Model r = read_mps_string(write_mps_string(m));
  CHECK_NEAR(r.objective_value(x), m.objective_value(x), 1e-12);
}

TEST(qp_convexity_test) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 40; ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 7), k = 1 + static_cast<Index>(rng() % static_cast<unsigned>(n));
    Dense F(n, std::vector<double>(k));
    for (auto& row : F)
      for (double& v : row) v = u(rng);
    // PSD (possibly singular): F F^T; indefinite: F F^T - G G^T with a clearly negative part.
    const bool indefinite = trial % 2 == 1;
    std::vector<Index> J, I;
    std::vector<double> V;
    std::vector<double> g(n);
    for (double& v : g) v = u(rng);
    for (Index j = 0; j < n; ++j) {
      for (Index i = j; i < n; ++i) {
        double s = 0.0;
        for (Index t = 0; t < k; ++t) s += F[i][t] * F[j][t];
        if (indefinite) s -= 0.5 * g[i] * g[j] * n;  // a rank-one negative term outside span(F) in general
        J.push_back(j), I.push_back(i), V.push_back(s);
      }
    }
    const SparseMatrix Q = SparseMatrix::from_triplets(n, n, J, I, V);
    const ConvexityResult r = check_convexity(Q);
    if (!indefinite) {
      CHECK(r.convex);
    } else if (k < n) {
      CHECK(!r.convex);  // F F^T is singular: subtracting any rank-one term outside its range goes negative
    }
  }
  // Hand-made cases.
  auto make = [](Index n, std::vector<Index> J, std::vector<Index> I, std::vector<double> V) {
    return SparseMatrix::from_triplets(n, n, J, I, V);
  };
  CHECK(!check_convexity(make(2, {0, 0}, {0, 1}, {0.0, 1.0})).convex);         // [[0 1][1 0]]
  CHECK(!check_convexity(make(2, {0, 1}, {0, 1}, {1.0, -1.0})).convex);        // diag(1, -1)
  CHECK(check_convexity(make(2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.0, 1.0})).convex);  // [[1 1][1 1]]
  CHECK(!check_convexity(make(2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.1, 1.0})).convex);
  const ConvexityResult p = check_convexity(make(2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.0 + 1e-8, 1.0}));
  CHECK(p.convex && p.perturbed);  // PSD up to 1e-8: accepted with a diagonal shift
  CHECK(check_convexity(make(3, {}, {}, {})).convex);
  // Badly scaled but PSD: diag(1e-6, 1e6) with the largest cross term.
  CHECK(check_convexity(make(2, {0, 0, 1}, {0, 1, 1}, {1e-6, 1.0, 1e6})).convex);
  CHECK(!check_convexity(make(2, {0, 0, 1}, {0, 1, 1}, {1e-6, 1.001, 1e6})).convex);
}

TEST(qp_barrier_matches_dense_reference) {
  std::mt19937 rng(11);
  int solved = 0;
  for (int trial = 0; trial < 60; ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 4), m = static_cast<Index>(rng() % 4);
    Model md = random_qp(rng, n, m);
    std::vector<double> xr;
    const double ref = reference_qp(md, &xr);
    SolveResult r = solve(md, quiet());
    if (!std::isfinite(ref)) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    CHECK(r.status == Status::Optimal);
    if (r.status != Status::Optimal) continue;
    ++solved;
    CHECK(md.violation(r.x).max() <= 1e-7);
    CHECK_NEAR(r.objective, ref, 1e-7 * (1.0 + std::abs(ref)));
    // Maximization of the negated objective.
    Model mx = md;
    mx.sense = ObjSense::Maximize;
    for (double& c : mx.obj) c = -c;
    for (double& v : mx.q_val) v = -v;
    const SolveResult rx = solve(mx, quiet());
    CHECK(rx.status == Status::Optimal);
    CHECK_NEAR(rx.objective, -ref, 1e-7 * (1.0 + std::abs(ref)));
  }
  CHECK(solved >= 40);
}

TEST(qp_kkt_paths) {
  // A diagonal Hessian (normal equations allowed) and the same problem forced onto the augmented
  // system agree; free variables with a positive curvature need no bounds.
  ModelBuilder b;
  for (int j = 0; j < 5; ++j) b.add_col("x" + std::to_string(j), j - 2.0, -kInf, kInf);
  const Index r = b.add_row("s", 1.0, 1.0);
  for (int j = 0; j < 5; ++j) b.add_coef(r, j, 1.0);
  Model m = b.build();
  for (int j = 0; j < 5; ++j) m.add_q(j, j, 1.0 + j);
  const double ref = reference_qp(m);
  const SolveResult a = solve(m, quiet());
  CHECK(a.status == Status::Optimal);
  CHECK_NEAR(a.objective, ref, 1e-8);
  // Same with a zero off-diagonal entry structurally present (augmented system).
  m.add_q(4, 0, 1e-300);
  m.add_q(4, 0, -1e-300);
  m.add_q(3, 1, 0.25);
  const double ref2 = reference_qp(m);
  const SolveResult c = solve(m, quiet());
  CHECK(c.status == Status::Optimal);
  CHECK_NEAR(c.objective, ref2, 1e-8);
}

TEST(qp_statuses) {
  // Nonconvex: x^2 - y^2.
  {
    ModelBuilder b;
    b.add_col("x", 0.0, -1.0, 1.0);
    b.add_col("y", 0.0, -1.0, 1.0);
    Model m = b.build();
    m.add_q(0, 0, 2.0);
    m.add_q(1, 1, -2.0);
    // Bounded factors: spatial branch-and-bound (v0.10). min x^2 - y^2 over the box is -1, its max 1.
    const SolveResult lo = solve(m, quiet());
    CHECK(lo.status == Status::Optimal);
    CHECK_NEAR(lo.objective, -1.0, 1e-5);
    m.sense = ObjSense::Maximize;
    const SolveResult hi = solve(m, quiet());
    CHECK(hi.status == Status::Optimal);
    CHECK_NEAR(hi.objective, 1.0, 1e-5);
    m.q_val[0] = -2.0;  // concave: -x^2 - y^2, maximized
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 0.0, 1e-7);
  }
  // Infeasible rows.
  {
    ModelBuilder b;
    b.add_col("x", 1.0, 0.0, kInf);
    b.add_col("y", 1.0, 0.0, kInf);
    const Index r = b.add_row("c", -kInf, -1.0);
    b.add_coef(r, 0, 1.0);
    b.add_coef(r, 1, 1.0);
    Model m = b.build();
    m.add_q(0, 0, 1.0);
    CHECK(solve(m, quiet()).status == Status::Infeasible);
  }
  // Unbounded: min x^2 - y, y free above (Q singular along y).
  {
    ModelBuilder b;
    b.add_col("x", 0.0, -kInf, kInf);
    b.add_col("y", -1.0, 0.0, kInf);
    const Index r = b.add_row("c", -kInf, 5.0);
    b.add_coef(r, 0, 1.0);
    b.add_coef(r, 1, -1.0);
    Model m = b.build();
    m.add_q(0, 0, 1.0);
    const Status st = solve(m, quiet()).status;
    CHECK(st == Status::Unbounded);
  }
  // Bounded thanks to the quadratic term along the ray direction: min (x - y)^2 - y + x, x - y <= 5.
  {
    ModelBuilder b;
    b.add_col("x", 1.0, -kInf, kInf);
    b.add_col("y", -1.0, 0.0, kInf);
    Model m = b.build();
    m.add_q(0, 0, 2.0);
    m.add_q(1, 0, -2.0);
    m.add_q(1, 1, 2.0);
    // Objective (x-y)^2 + (x - y) has its minimum -1/4 along the whole line x - y = -1/2.
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -0.25, 1e-6);
  }
}

namespace {

// Brute force over the integer values (small boxes) of a model whose continuous part is solved
// by reference_qp with the integers fixed.
double reference_miqp(const Model& m) {
  std::vector<Index> ints;
  for (Index j = 0; j < m.num_cols(); ++j)
    if (is_integral_type(m.col_type[j])) ints.push_back(j);
  std::vector<double> v(ints.size());
  for (size_t t = 0; t < ints.size(); ++t) v[t] = m.col_lb[ints[t]];
  double best = kInf;
  for (;;) {
    Model f = m;
    for (size_t t = 0; t < ints.size(); ++t) {
      f.col_lb[ints[t]] = f.col_ub[ints[t]] = v[t];
      f.col_type[ints[t]] = VarType::Continuous;
    }
    best = std::min(best, reference_qp(f));
    size_t t = 0;
    while (t < ints.size() && v[t] == m.col_ub[ints[t]]) v[t] = m.col_lb[ints[t]], ++t;
    if (t == ints.size()) break;
    v[t] += 1.0;
  }
  return best;
}

// The dual active-set method of the MIQP nodes: cold start (empty working set), warm starts
// from the previous solve after tightening a bound (cached factorization reused), and the safe
// bound never above the optimum.
void active_set_matches_reference() {
  std::mt19937 rng(23);
  int solved = 0, warm = 0;
  for (int trial = 0; trial < 80; ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 4), m = static_cast<Index>(rng() % 4);
    Model md = random_qp(rng, n, m);
    if (trial % 3 == 0) {
      // A column without curvature (singular Q) with a finite box.
      md.q_row.clear(), md.q_col.clear(), md.q_val.clear();
      Model tmp = random_qp(rng, n, m);
      for (size_t k = 0; k < tmp.q_val.size(); ++k)
        if (tmp.q_row[k] != 0 && tmp.q_col[k] != 0) md.add_q(tmp.q_row[k], tmp.q_col[k], tmp.q_val[k]);
      md.col_lb[0] = -1.0, md.col_ub[0] = 2.0;
    }
    MipProblem p;
    CHECK(MipProblem::from_model(md, &p));
    ActiveSetQp as(p, {});
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    WorkingSet ws;
    std::vector<double> center(static_cast<size_t>(n), 0.0);
    uint64_t state = 0;
    for (int step = 0; step < 3; ++step) {
      Model mt = md;
      mt.col_lb = lb, mt.col_ub = ub;
      double ref;
      if (trial % 3 == 0) {
        // Singular Q: the barrier is the reference.
        const SolveResult r = solve(mt, quiet());
        ref = r.status == Status::Optimal ? r.objective : r.status == Status::Infeasible ? kInf : std::nan("");
        if (std::isnan(ref)) break;
      } else {
        ref = reference_qp(mt);
      }
      const ActiveSetResult a = as.solve(lb, ub, ws, center, 1000000000LL, state);
      if (!std::isfinite(ref)) {
        CHECK(a.status != ActiveSetResult::Status::Optimal);
        break;
      }
      CHECK(a.status == ActiveSetResult::Status::Optimal);
      if (a.status != ActiveSetResult::Status::Optimal) break;
      ++solved;
      if (step > 0) ++warm;
      CHECK(mt.violation(a.x).max() <= 1e-7);
      CHECK_NEAR(a.objective, ref, 1e-6 * (1.0 + std::abs(ref)));
      CHECK(a.safe.bound <= ref + 1e-7 * (1.0 + std::abs(ref)));
      CHECK(a.safe.bound >= ref - 1e-5 * (1.0 + std::abs(ref)));
      // Tighten the bound of a column through its current value (a branching).
      const Index j = static_cast<Index>(rng() % n);
      const double v = a.x[j];
      if (rng() % 2) ub[j] = v - 0.3;
      else lb[j] = v + 0.3;
      if (lb[j] > ub[j]) break;
      ws = a.ws, center = a.x, state = a.state;
    }
  }
  CHECK(solved >= 120);
  CHECK(warm >= 40);
}

void miqp_against_enumeration() {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int checked = 0;
  for (int trial = 0; trial < 30; ++trial) {
    const Index n = 3 + static_cast<Index>(rng() % 3), m = static_cast<Index>(rng() % 3);
    Model md = random_qp(rng, n, m);
    // Two or three integer columns with small boxes around the feasible region.
    const Index nint = 2 + static_cast<Index>(rng() % 2);
    for (Index j = 0; j < nint; ++j) {
      md.col_type[j] = VarType::Integer;
      md.col_lb[j] = -2.0;
      md.col_ub[j] = 2.0;
    }
    md.obj[0] += 2.0 * u(rng);  // move the continuous optimum off the integers
    const double ref = reference_miqp(md);
    SolverParams p = quiet();
    p.mip_rel_gap = 1e-9;
    p.mip_abs_gap = 1e-9;
    const SolveResult r = solve(md, p);
    if (std::getenv("QPDUMP") && (r.status != Status::Optimal || std::abs(r.objective - ref) > 1e-6)) {
      write_mps(md, std::string(std::getenv("QPDUMP")) + "/miqp" + std::to_string(trial) + ".mps");
      std::printf("trial %d status %s obj %.10g ref %.10g\n", trial, to_string(r.status), r.objective, ref);
    }
    if (!std::isfinite(ref)) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    CHECK(r.status == Status::Optimal);
    if (r.status != Status::Optimal) continue;
    ++checked;
    CHECK(md.violation(r.x).max() <= 1e-6);
    CHECK_NEAR(r.objective, ref, 1e-6 * (1.0 + std::abs(ref)));
    CHECK(r.bound <= r.objective + 1e-9);
  }
  CHECK(checked >= 15);
}

}  // namespace

TEST(qp_active_set_matches_reference) { active_set_matches_reference(); }

TEST(miqp_matches_enumeration) { miqp_against_enumeration(); }

TEST(miqp_without_check_matches_reference_and_enumeration) {
  milp_test::ScopedEnv env("MILP_MIQP_CHECK", "0");
  active_set_matches_reference();
  miqp_against_enumeration();
}

// T-0779: small convex MIQPs in ordinary units on which the MIQP search ended OPTIMAL above the optimum (every release
// since v0.7.1). The active-set method called points optimal that miss a row of their own working set (by 2e-6 on the
// optimum's node of 5-151, by 2.9 on 5-829), the completion was refused as infeasible, and the node, all of its
// integers fixed, was dropped without a trace; on 77002-88 it was the only node with a point: INFEASIBLE. The optima
// are the objectives of points that are feasible in exact arithmetic, found by the outer approximation
// (MILP_MIQP_OA=1). 22-83-half (T-0770; nonconvex, maximized, 7.3671875 at x0 = 0, x1 = 10.25 by hand) needs the check
// of the working set's rows: the last relaxation ended "optimal" below the optimum, a false bound that closed the
// search at 6.6826. 5-946 is right with and without the switch.
// Two big-M models, min f z + (x - t)^2 with x <= M z: at the root z = t / M is integral within the tolerance and
// rounds to x = 0, z = 0, a feasible point that says nothing about z = 1. bigm2e6 (0.5 at z = 1, x = 1) is right
// without the switch, and was answered 1 while the switch accepted that point for the whole node. bigm1e8 (40 at
// z = 1, x = 10) also needs the signs of the multipliers checked after a new factorization: x = 1e8 was "optimal",
// with a multiplier of 2e8 for the wrong side of the row, and the answer 100.
// Four models with an SOS set (sos1-60, sos1-242, sos2-100) or an indicator row (ind-151) from T-0770's review: the same
// fault, after the reformulation with binaries.
// The others ended NUMERIC while the check was built. 7795-775: the root's relaxation is older than the box that the
// root's reduced costs leave. 77941-237: infeasible boxes without an interior (x <= M z with z = 0, sum of x = 4.25)
// defeat both QP methods; bound propagation proves them empty. Boxes up to 1e6 (wide-4401-32) and 1e9 (wide-4410-66,
// optimum 0): the bound's allowance for rounding, taken over the whole box, left the gap open. wide-5521-190 (1e9): no
// double near the relaxation's solution has reduced costs small enough; only the double-double bound closes it.
// wide-5521-240 (1e9): the active-set method refused the root (a row of x = 2e8 off by its rounding), and the barrier's
// estimate 2.68 was reported as the bound of an optimum of 0.
TEST(miqp_check_keeps_the_optimum) {
  struct Case {
    const char* name;
    double opt;
    bool lost;  // without the switch
  };
  const Case cases[] = {{"5-151", 929.7545939, true}, {"5-829", 810.21844, true},    {"6-168", 6857.8858, true},
                        {"77002-88", 79.689812, true}, {"22-83-half", 7.3671875, true}, {"5-946", 5289.9028, false},
                        {"bigm2e6", 0.5, false},       {"bigm1e8", 40.0, true},
                        {"sos1-60", -28.3877551, true}, {"sos1-242", -1.5625, true}, {"sos2-100", -58.75, true},
                        {"ind-151", -110.5138158, true},
                        {"7795-775", -5.271484375, false}, {"77941-237", 602.81274414, false},
                        {"wide-4401-32", 23.08783633, false}, {"wide-4410-66", 0.0, false},
                        {"wide-5521-190", 0.0, false}, {"wide-5521-240", 0.0, false}};
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/";
  int lost = 0;
  for (const Case& c : cases) {
    const Model m = read_mps(dir + c.name + ".mps");
    const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet();
      p.presolve = presolve;
      p.mip_rel_gap = 1e-6;
      const double tol = std::max(1e-6, 1e-5 * std::abs(c.opt));
      {
        milp_test::ScopedEnv env("MILP_MIQP_CHECK", nullptr);  // the default is on (T-0792)
        const SolveResult r = solve(m, p);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, c.opt, tol);
        CHECK(sense * (r.bound - c.opt) <= tol);
        CHECK(r.has_solution && m.violation(r.x).max() <= 1e-6);
      }
      milp_test::ScopedEnv env("MILP_MIQP_CHECK", "0");
      const SolveResult r = solve(m, p);
      if (c.lost)
        lost += r.status == Status::Infeasible || (r.status == Status::Optimal && sense * (r.objective - c.opt) > tol);
      else
        CHECK_NEAR(r.objective, c.opt, tol);
    }
  }
  CHECK(lost >= 1);  // the control: 20 of 20 on arm64
}

// MILP_MIQP_ROW_RULE (T-0831): x + M z <= M, min -x - 5 z - 2 y + y^2 / 2, x <= 0.05: -7 at x = 0, z = 1, y = 2. The
// active-set method held the row within 1e-13 M^2, so that x = 0.05 at z = 1 gave the node a bound of -7.05 and the
// search ended NUMERIC. With presolve the answer also needs MILP_QP_PRESOLVE_ROWS: without it presolve drops the row of
// 1e9 as redundant and -7.05 is returned as OPTIMAL (T-0786). Both are the default (T-0836); the control has both at 0.
TEST(miqp_row_rule_big_m_row) {
  const Model file = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/bigm-row-1e9.lp");
  int lost = 0;
  for (const double big : {1e6, 1e7, 1e8, 1e9}) {
    ModelBuilder b;
    const Index x = b.add_col("x", -1.0, 0.0, 0.05);
    const Index z = b.add_col("z", -5.0, 0.0, 1.0, VarType::Integer);
    const Index y = b.add_col("y", -2.0, 0.0, 5.0);
    const Index c = b.add_row("c1", -kInf, big);
    b.add_coef(c, x, 1.0);
    b.add_coef(c, z, big);
    Model built = b.build();
    built.add_q(y, y, 1.0);  // y^2 / 2
    const Model& m = big == 1e9 ? file : built;
    for (const bool det : {false, true}) {
      SolverParams p = quiet();
      p.presolve = false;
      p.deterministic = det;
      p.mip_rel_gap = 1e-6;
      for (const bool presolve : {false, true}) {
        milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", nullptr);
        milp_test::ScopedEnv rows("MILP_QP_PRESOLVE_ROWS", nullptr);
        p.presolve = presolve;
        const SolveResult r = solve(m, p);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, -7.0, 1e-5);
        CHECK_NEAR(r.bound, -7.0, 2e-5);
        CHECK(r.has_solution && m.violation(r.x).max() <= 1e-6);
      }
      p.presolve = false;
      milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", "0");
      milp_test::ScopedEnv rows("MILP_QP_PRESOLVE_ROWS", "0");
      const SolveResult r = solve(m, p);
      CHECK(r.status != Status::Optimal || std::abs(r.objective + 7.0) <= 1e-5);
      lost += r.status == Status::NumericalError;
    }
  }
  CHECK(lost >= 1);  // the control
}

// MILP_MIQP_ROW_RULE, three big-M rows of 1e8: the root's active-set solve fails, the barrier's point has z2 = 1.25e-9 and
// x2 = 0.125, and reduced costs then fix all integers. The node's box is solved once more before its bound is given up.
TEST(miqp_row_rule_fixed_integers_again) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/bigm-rows-1e8.mps");
  for (const bool det : {false, true}) {
    SolverParams p = quiet();
    p.presolve = false;
    p.deterministic = det;
    p.mip_rel_gap = 1e-6;
    milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", nullptr);
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -10.1015625, 1e-5);
    CHECK_NEAR(r.bound, -10.1015625, 2e-5);
    CHECK(r.has_solution && m.violation(r.x).max() <= 1e-6);
  }
}

// MILP_MIQP_GAP_BOUND (T-1362): the tree's reduced-cost tightening dropped the optimum, which is better than the incumbent
// by less than the gap, and the bound shown was the incumbent's value: 1001.2 for 1001.16, and 1.2 for 1.16 at a gap of
// 0.1. With the switch the bound is at most the optimum, and the answer and the search are the same.
TEST(miqp_gap_bound_not_above_optimum) {
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/";
  struct Case {
    const char* file;
    double gap, opt;
  };
  int above = 0;
  for (const Case& c : {Case{"gap-bound-1000.lp", 1e-4, 1001.16}, Case{"gap-bound-lock.lp", 0.1, 1.16}}) {
    const Model m = read_lp(dir + c.file);
    for (const double gap : {c.gap, 0.0}) {
      SolverParams p = quiet();
      p.deterministic = true;
      p.threads = 1;
      p.mip_rel_gap = gap;
      SolveResult r[2];
      for (const int on : {0, 1}) {
        milp_test::ScopedEnv env("MILP_MIQP_GAP_BOUND", on ? "1" : nullptr);
        r[on] = solve(m, p);
        CHECK(r[on].status == Status::Optimal);
        CHECK(r[on].objective >= c.opt - 1e-6 && r[on].objective - c.opt <= gap * r[on].objective + 1e-6);
      }
      above += r[0].bound > c.opt + 1e-3;
      CHECK(r[1].bound <= c.opt + 1e-9 * c.opt);
      CHECK(r[1].objective - r[1].bound <= gap * r[1].objective + 1e-6);
      CHECK(r[1].objective == r[0].objective);
      CHECK(r[1].stats.nodes == r[0].stats.nodes);
      CHECK(!r[1].gap_open);
      if (gap == 0.0) CHECK(r[1].bound == r[0].bound);
    }
    // The race: whichever side ends first, its bound is a bound.
    SolverParams p = quiet();
    p.deterministic = false;
    p.threads = 2;
    p.mip_rel_gap = c.gap;
    milp_test::ScopedEnv env("MILP_MIQP_GAP_BOUND", "1");
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal);
    CHECK(r.bound <= c.opt + 1e-6);
  }
  CHECK(above >= 1);  // the control: without the switch both are above
}

// T-1402: the dropped points' bounds alone put 999.3675 and 0.46345 here, for bounds that were right: the optima. The dropped
// boxes are searched after the tree, and the bound is the one without the switch again.
TEST(miqp_gap_bound_keeps_a_right_bound) {
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/";
  struct Case {
    const char* file;
    double gap, opt;
  };
  for (const Case& c : {Case{"gap-bound-right-g001.lp", 1e-4, 999.3825}, Case{"gap-bound-right-g052.lp", 0.1, 0.47}}) {
    const Model m = read_lp(dir + c.file);
    SolverParams p = quiet();
    p.deterministic = true;
    p.threads = 1;
    p.mip_rel_gap = c.gap;
    SolveResult r[2];
    for (const int on : {0, 1}) {
      milp_test::ScopedEnv env("MILP_MIQP_GAP_BOUND", on ? "1" : nullptr);
      r[on] = solve(m, p);
      CHECK(r[on].status == Status::Optimal);
      CHECK_NEAR(r[on].objective, c.opt, 1e-6);
      CHECK_NEAR(r[on].bound, c.opt, 1e-6);
    }
    CHECK(r[1].objective == r[0].objective);
    CHECK(r[1].stats.nodes == r[0].stats.nodes);
  }
}

// box_proven_empty: x + 1e9 z <= 1e9 at z = 1 and x >= lo. The proof must beat what the rule lets a point miss: 1e-6 and
// 4 ulp of 1e9 (0.9e-6) for the row, 1e-6 for x's bound.
TEST(box_proven_empty_beyond_the_rule) {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0.0, 0.5);
  const Index z = b.add_col("z", 0.0, 0.0, 1.0, VarType::Integer);
  const Index c = b.add_row("c", -kInf, 1e9);
  b.add_coef(c, x, 1.0);
  b.add_coef(c, z, 1e9);
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  auto proven = [&](double y, double lo, double hi, double zlo = 1.0) {
    return box_proven_empty(p, {y}, {lo, zlo}, {hi, 1.0});
  };
  CHECK(proven(-1.0, 0.125, 0.5));
  CHECK(proven(-1e-7, 0.125, 0.5) && proven(-1e7, 0.125, 0.5));  // the multipliers' scale does not matter
  CHECK(proven(-1.0, 4e-6, 0.5));
  CHECK(!proven(-1.0, 2e-6, 0.5));  // empty, but x = 1e-6 with a miss of 1e-6 passes for an answer
  CHECK(!proven(-1.0, 0.0, 0.5));   // x = 0 is in the box
  CHECK(!proven(-1.0, 0.125, 0.5, 0.0));  // z is free
  CHECK(!proven(1.0, 0.125, 0.5) && !proven(0.0, 0.125, 0.5));  // no lower side; no proof
  CHECK(proven(-1.0, 0.125, kInf));  // only the end that counts must be finite
  CHECK(!proven(-1.0, -kInf, 0.5));
  CHECK(!proven(-kInf, 0.125, 0.5) && !proven(std::nan(""), 0.125, 0.5));
  CHECK(!box_proven_empty(p, {}, {0.125, 1.0}, {0.5, 1.0}));  // not a vector of the rows
}

// A column without a lower bound: at x = -2 the rows' terms are 2e10, and each row may be missed by 1.9e-5. x = -2 misses
// two of them by 1.5e-5, so there is no proof, though the only finite end of the box is 0.
TEST(box_proven_empty_open_column) {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, -kInf, 0.0, VarType::Integer);
  const double off = 4.0 * std::ldexp(1.0, -18);  // 4 ulp of 2e10
  auto build = [&](double miss) {
    ModelBuilder c = b;
    c.add_coef(c.add_row("le", -kInf, -2e10 - miss), x, 1e10);
    c.add_coef(c.add_row("ge", -2e10 + miss, kInf), x, 1e10);
    c.add_coef(c.add_row("low", -5.0, kInf), x, 1.0);
    MipProblem p;
    CHECK(MipProblem::from_model(c.build(), &p));
    return p;
  };
  const MipProblem p = build(off);
  CHECK(!box_proven_empty(p, {-100.0, 100.0, 1e-8}, {-kInf}, {0.0}));
  CHECK(!box_proven_empty(p, {-100.0, 100.0, 0.0}, {-kInf}, {0.0}));
  CHECK(box_proven_empty(build(1.0), {-100.0, 100.0, 1.0}, {-kInf}, {0.0}));  // beyond the rule, and the slope is enough
}

// MILP_MIQP_BOX_PROOF (T-0838): small big-M models that ended NUMERIC at the optimum, one per cause. lower: the box z = 1,
// x >= 0.125 is empty, and the certificate's gap of 0.125 was below 1e-9 times its largest terms. open: a step of 1.09 was
// taken for 0 beside a fixed binary's 1e18, and a box with points called empty. restart: x1 <= 1e8 z stayed in the working
// set at z = 1. dependent: a working set that could not be factored. rounding: a bound missed by 9e-9, where no proof can
// exist. cycle: two constraints took turns up to the iteration limit.
TEST(miqp_box_proof_big_m) {
  const std::pair<const char*, double> models[] = {{"bigm-box-lower-1e9.lp", -4.125},
                                                   {"bigm-box-open-1e9.lp", 1.75},
                                                   {"bigm-box-restart-1e8.lp", -4.154375},
                                                   {"bigm-box-dependent-1e9.lp", -7.20625},
                                                   {"bigm-box-rounding-1e9.lp", 3.775},
                                                   {"bigm-box-cycle-1e8.lp", -1.0903125}};
  milp_test::ScopedEnv rule("MILP_MIQP_ROW_RULE", "1");
  milp_test::ScopedEnv rows("MILP_QP_PRESOLVE_ROWS", "1");
  milp_test::ScopedEnv oa("MILP_OA_PROOF", "1");
  int lost = 0;
  for (const auto& [file, opt] : models) {
    const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/" + file);
    for (const bool det : {false, true}) {
      for (const bool presolve : {false, true}) {
        SolverParams p = quiet();
        p.presolve = presolve;
        p.deterministic = det;
        p.mip_rel_gap = 1e-6;
        {
          milp_test::ScopedEnv env("MILP_MIQP_BOX_PROOF", "1");
          const SolveResult r = solve(m, p);
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, opt, 1e-5);
          CHECK_NEAR(r.bound, opt, 2e-5);
          CHECK(r.has_solution && m.violation(r.x).max() <= 2e-6);
        }
        milp_test::ScopedEnv env("MILP_MIQP_BOX_PROOF", nullptr);
        const SolveResult r = solve(m, p);
        CHECK(r.status != Status::Optimal || std::abs(r.objective - opt) <= 1e-5);
        lost += r.status == Status::NumericalError;
      }
    }
  }
  CHECK(lost >= 1);  // the control
}

// MILP_MIQP_CHECK: over a box of 1e9 the safe bound goes through double-double arithmetic. Q is [1 1+1e-7; 1+1e-7 1],
// convex only with the shift of its diagonal: a bound that forgot the shift would miss it by 1e7 here.
TEST(qp_safe_bound_wide_box_with_shift) {
  milp_test::ScopedEnv env("MILP_MIQP_CHECK", "1");
  ModelBuilder b;
  b.add_col("x", 0.0, -1e9, 1e9);
  b.add_col("y", 0.0, -1e9, 1e9);
  Model m = b.build();
  m.add_q(0, 0, 1.0);
  m.add_q(1, 1, 1.0);
  m.add_q(1, 0, 1.0 + 1e-7);
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  const std::vector<double> shift = {1e-6, 1e-6}, none;
  const std::vector<double> t = {30000.3, -20000.7};  // the minimum over the box, by the choice of c
  p.cost[0] = -((1.0 + 1e-6) * t[0] + (1.0 + 1e-7) * t[1]);
  p.cost[1] = -((1.0 + 1e-7) * t[0] + (1.0 + 1e-6) * t[1]);
  const double opt = qp_objective_dd(p, t, shift);
  ActiveSetQp as(p, shift);
  std::vector<double> qx;
  as.q_times(t, qx);
  const SafeBound at_t = qp_safe_bound(p, qx, t, {}, p.col_lb, p.col_ub, true, shift);
  CHECK(at_t.bound <= opt + 1e-6 && at_t.bound >= opt - 1.0);
  CHECK(!(qp_safe_bound(p, qx, t, {}, p.col_lb, p.col_ub, true, none).bound >= opt - 1e3));  // the control
  const ActiveSetResult r = as.solve(p.col_lb, p.col_ub, {}, {0.0, 0.0}, 1000000000LL);
  CHECK(r.status == ActiveSetResult::Status::Optimal);
  CHECK(r.safe.bound <= opt + 1e-6 && r.safe.bound >= opt - 1e-6 * (1.0 + std::abs(opt)));
  CHECK(r.sharpened >= 1);
}

TEST(miqp_pure_binary_and_limits) {
  // min sum (x_j - t_j)^2 + coupling, sum x <= 3, binary x: enumeration of all 2^8 points.
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  ModelBuilder b;
  const Index n = 8;
  for (Index j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), -2.0 * u(rng), 0.0, 1.0, VarType::Binary);
  const Index r = b.add_row("card", -kInf, 3.0);
  for (Index j = 0; j < n; ++j) b.add_coef(r, j, 1.0);
  Model m = b.build();
  for (Index j = 0; j < n; ++j) {
    m.add_q(j, j, 1.0);
    if (j > 0) m.add_q(j, j - 1, 0.3);
  }
  double best = kInf;
  for (unsigned mask = 0; mask < (1u << n); ++mask) {
    std::vector<double> x(n);
    for (Index j = 0; j < n; ++j) x[j] = (mask >> j) & 1u;
    if (m.violation(x).max() <= 0.0) best = std::min(best, m.objective_value(x));
  }
  SolverParams p = quiet();
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  const SolveResult s = solve(m, p);
  CHECK(s.status == Status::Optimal);
  CHECK_NEAR(s.objective, best, 1e-7);
  // A node limit stops the search with a valid bound.
  p.node_limit = 1;
  const SolveResult t = solve(m, p);
  CHECK(t.bound <= best + 1e-7);
  CHECK(t.status == Status::NodeLimit || t.status == Status::Optimal);
  // Deterministic: the same result twice.
  p.node_limit = -1;
  const SolveResult a = solve(m, p), c = solve(m, p);
  CHECK(a.stats.nodes == c.stats.nodes && a.objective == c.objective);
}

TEST(miqp_semicontinuous_and_start) {
  // min (x - 0.5)^2 + (y - 3)^2 with y semi-continuous in {0} u [2, 5], x + y <= 4.
  ModelBuilder b;
  b.add_col("x", -1.0, 0.0, 10.0);
  b.add_col("y", -6.0, 2.0, 5.0, VarType::SemiContinuous);
  const Index r = b.add_row("c", -kInf, 4.0);
  b.add_coef(r, 0, 1.0);
  b.add_coef(r, 1, 1.0);
  Model m = b.build();
  m.obj_offset = 0.25 + 9.0;
  m.add_q(0, 0, 2.0);
  m.add_q(1, 1, 2.0);
  const SolveResult s = solve(m, quiet());
  CHECK(s.status == Status::Optimal);
  // Optimum: y = 3, x = 0.5 (x + y = 3.5 <= 4): objective 0.
  CHECK_NEAR(s.objective, 0.0, 1e-6);
  // A start solution is accepted (and is not worse than the optimum).
  const SolveResult t = solve(m, quiet(), {0.5, 3.0});
  CHECK(t.status == Status::Optimal);
  CHECK_NEAR(t.objective, 0.0, 1e-6);
}

TEST(barrier_fixed_columns_in_inequality_rows) {
  // min x + y + z s.t. 2 <= x + y <= 5, x + z >= 4 with x fixed at 1: y = 1, z = 3 (the slack
  // bounds of a row with a fixed column used to be shifted twice).
  const SparseMatrix A = SparseMatrix::from_triplets(3, 2, {0, 0, 1, 2}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, 1.0});
  IpmOptions o;
  const IpmResult r = ipm_solve(A, {1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}, {1.0, kInf, kInf}, {2.0, 4.0}, {5.0, kInf}, o);
  CHECK(r.status == IpmStatus::Optimal);
  CHECK_NEAR(r.objective, 5.0, 1e-7);
  CHECK(r.primal_infeas <= 1e-8);
  // The same with a Hessian on the free columns (QP): min x + y + z + y^2 + z^2.
  const SparseMatrix Q = SparseMatrix::from_triplets(3, 3, {1, 2}, {1, 2}, {2.0, 2.0});
  const IpmResult q = ipm_solve(A, {1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}, {1.0, kInf, kInf}, {2.0, 4.0}, {5.0, kInf}, o, &Q);
  CHECK(q.status == IpmStatus::Optimal);
  CHECK_NEAR(q.objective, 1.0 + 1.0 + 1.0 + 3.0 + 9.0, 1e-6);
}

TEST(qp_large_duals_yao) {
  // Maros-Meszaros YAO, generated: min 1/2 |x - t|^2, t_j = sin((j + 1) / n), with convex second
  // differences x_j - 2 x_{j+1} + x_{j+2} >= 0, x_0 >= 0.08 and the last two columns fixed at 0.
  // The optimal duals are ~1e5 against costs <= 1: with the dual regularization in the primal
  // equations the barrier stalled at the iteration limit. Optimum: 197.70425594 - 273.125.
  const Index n = 2002;
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) {
    const double lb = j == 0 ? 0.08 : j >= n - 2 ? 0.0 : -kInf, ub = j >= n - 2 ? 0.0 : kInf;
    b.add_col("x" + std::to_string(j), -std::sin((j + 1.0) / n), lb, ub);
  }
  for (Index i = 0; i + 2 < n; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), 0.0, kInf);
    b.add_coef(r, i, 1.0);
    b.add_coef(r, i + 1, -2.0);
    b.add_coef(r, i + 2, 1.0);
  }
  Model m = b.build();
  for (Index j = 0; j < n; ++j) m.add_q(j, j, 1.0);
  const SolveResult r = solve(m, quiet());
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 197.70425594031065 - 273.125, 1e-6 * 75.42);
  CHECK(m.violation(r.x).max() <= 1e-7);
  CHECK(r.stats.barrier_iterations <= 100);
}

namespace {

// Random convex QP with structure the QP presolve acts on: fixed columns (also inside Q), columns
// without Hessian entries (boxed), an empty column, singleton rows, a free row and rows implied
// by the bounds, besides general ranged / one-sided rows. Feasible by construction (x0).
Model random_structured_qp(std::mt19937& rng, Index n, Index m) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  ModelBuilder b;
  std::vector<double> x0(n), lo(n), hi(n);
  std::vector<char> inq(n);
  for (Index j = 0; j < n; ++j) {
    x0[j] = u(rng);
    const int kind = static_cast<int>(rng() % 6);
    inq[j] = rng() % 3 != 0;
    lo[j] = kind == 3 && inq[j] ? -kInf : x0[j] - std::abs(u(rng)) - 0.1;
    hi[j] = kind == 2 && inq[j] ? kInf : x0[j] + std::abs(u(rng)) + 0.1;
    if (kind == 5) lo[j] = hi[j] = x0[j];  // fixed
    b.add_col("x" + std::to_string(j), 3.0 * u(rng), lo[j], hi[j]);
  }
  const Index empty = b.add_col("e", u(rng), -1.0, 1.0);
  for (Index i = 0; i < m; ++i) {
    const int kind = static_cast<int>(rng() % 8);
    if (kind == 0) {  // singleton row
      const Index j = static_cast<Index>(rng() % n);
      const double a = rng() % 2 ? 2.0 : -0.5;
      const double r = b.add_row("s" + std::to_string(i), a * x0[j] - 0.3 * std::abs(u(rng)),
                                 rng() % 2 ? kInf : a * x0[j] + 0.3 * std::abs(u(rng)));
      b.add_coef(static_cast<Index>(r), j, a);
      continue;
    }
    double act = 0.0, amax = 0.0;
    std::vector<double> a(n);
    for (Index j = 0; j < n; ++j) {
      a[j] = rng() % 3 == 0 ? 0.0 : u(rng);
      act += a[j] * x0[j];
      amax += a[j] > 0.0 ? a[j] * hi[j] : a[j] * lo[j];
    }
    double rl = act - std::abs(u(rng)), rh = act + std::abs(u(rng));
    if (kind == 1) rl = -kInf;
    if (kind == 2) rh = kInf;
    if (kind == 3) rl = -kInf, rh = kInf;                            // free row
    if (kind == 4 && is_finite(amax)) rl = -kInf, rh = amax + 0.5;  // implied by the bounds
    const Index r = b.add_row("r" + std::to_string(i), rl, rh);
    for (Index j = 0; j < n; ++j)
      if (a[j] != 0.0) b.add_coef(r, j, a[j]);
  }
  Model md = b.build();
  Dense F(n, std::vector<double>(n));
  for (auto& row : F)
    for (double& v : row) v = u(rng);
  for (Index i = 0; i < n; ++i) {
    if (!inq[i]) continue;
    for (Index j = 0; j <= i; ++j) {
      if (!inq[j]) continue;
      double s = i == j ? 0.1 : 0.0;
      for (Index k = 0; k < n; ++k) s += F[i][k] * F[j][k];
      md.add_q(i, j, s);
    }
  }
  md.add_q(empty, empty, 0.5 + std::abs(u(rng)));
  return md;
}

// Complementarity of a value v in [lo, hi] with its multiplier z (minimization form: z >= 0
// pushes against lo, z <= 0 against hi): z+ (v - lo) + z- (hi - v), and |z| on a side without bound.
double complementarity(double v, double lo, double hi, double z) {
  const double zp = std::max(z, 0.0), zm = std::max(-z, 0.0);
  return (is_finite(lo) ? zp * std::abs(v - lo) : zp) + (is_finite(hi) ? zm * std::abs(hi - v) : zm);
}

// KKT residual of (x, y, d) for a minimization (sign = 1) or maximization (sign = -1) model:
// max of the relative |d - (c + Q x - A^T y)| and the complementarity of the columns with d and
// of the row activities with y (an interior point's final iterate: products ~ mu).
double kkt_residual(const Model& m, const SolveResult& r, double sign) {
  const Index n = m.num_cols(), rows = m.num_rows();
  if (!r.has_duals || static_cast<Index>(r.row_dual.size()) != rows || static_cast<Index>(r.reduced_cost.size()) != n) return kInf;
  const Dense Q = dense_q(m);
  std::vector<double> act(rows, 0.0);
  double res = 0.0;
  for (Index j = 0; j < n; ++j) {
    double g = m.obj[j];
    for (Index k = 0; k < n; ++k) g += Q[j][k] * r.x[k];
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      g -= m.A.value[k] * r.row_dual[m.A.index[k]];
      act[m.A.index[k]] += m.A.value[k] * r.x[j];
    }
    res = std::max(res, std::abs(g - r.reduced_cost[j]) / (1.0 + std::abs(g)));
    const double xj = r.x[j];
    res = std::max(res, complementarity(xj, m.col_lb[j], m.col_ub[j], sign * r.reduced_cost[j]));
  }
  for (Index i = 0; i < rows; ++i)
    res = std::max(res, complementarity(act[i], m.row_lb[i], m.row_ub[i], sign * r.row_dual[i]));
  return res;
}

}  // namespace

TEST(qp_duals_kkt) {
  // Row duals and reduced costs of continuous QPs satisfy the KKT conditions, with and without
  // presolve, for minimization and maximization; MIQPs and LPs report none.
  std::mt19937 rng(23);
  int checked = 0;
  for (int trial = 0; trial < milp_test::sanitized_count(80, 4); ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 6), m = 1 + static_cast<Index>(rng() % 6);
    const Model md = trial % 2 ? random_structured_qp(rng, n, m) : random_qp(rng, n, m);
    const double ref = reference_qp(md);
    for (int presolve = 0; presolve < 2; ++presolve) {
      SolverParams sp = quiet();
      sp.presolve = presolve != 0;
      const SolveResult r = solve(md, sp);
      if (!std::isfinite(ref)) {
        CHECK(r.status == Status::Infeasible);
        CHECK(!r.has_duals && r.row_dual.empty());
        continue;
      }
      CHECK(r.status == Status::Optimal);
      if (r.status != Status::Optimal) continue;
      CHECK_NEAR(r.objective, ref, 1e-7 * (1.0 + std::abs(ref)));
      const double kkt = kkt_residual(md, r, 1.0);
      CHECK(kkt <= 1e-6);
      if (kkt > 1e-6) std::printf("  trial %d presolve %d: KKT residual %.3g\n", trial, presolve, kkt);
      Model mx = md;
      mx.sense = ObjSense::Maximize;
      for (double& c : mx.obj) c = -c;
      for (double& v : mx.q_val) v = -v;
      const SolveResult rx = solve(mx, sp);
      CHECK(rx.status == Status::Optimal);
      if (rx.status == Status::Optimal) CHECK(kkt_residual(mx, rx, -1.0) <= 1e-6);
      ++checked;
    }
  }
  CHECK(checked >= milp_test::sanitized_count(100, 4));
  // No duals for an MIQP.
  Model mi = random_qp(rng, 3, 2);
  mi.col_type[0] = VarType::Integer;
  const SolveResult ri = solve(mi, quiet());
  CHECK(!ri.has_duals && ri.row_dual.empty() && ri.reduced_cost.empty());
}

// The bound that row duals prove (qp_dual_gap, T-0780): never above the optimum, whatever the point and the duals are; tight at
// the solver's answers; the same in any unit of the columns.
TEST(qp_dual_gap_bounds) {
  std::mt19937 rng(780);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int proved = 0, tight = 0, squares = 0;
  for (int trial = 0; trial < milp_test::sanitized_count(40, 4); ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 6), m = 1 + static_cast<Index>(rng() % 6);
    const Model md = trial % 2 ? random_structured_qp(rng, n, m) : random_qp(rng, n, m);
    const double ref = reference_qp(md);
    if (!std::isfinite(ref)) continue;
    MipProblem p;
    REQUIRE(MipProblem::from_model(md, &p));
    const double tol = 1e-7 * (1.0 + std::abs(ref));
    const SolveResult r = solve(md, quiet());
    CHECK(r.status == Status::Optimal && r.has_duals);
    if (r.status != Status::Optimal || !r.has_duals) continue;
    const QpDualGap g = qp_dual_gap(p, r.x, r.row_dual);
    CHECK(g.gap <= 1e-5 * (1.0 + std::abs(ref)));
    CHECK(p.objective(r.x) - g.gap <= ref + tol);
    if (g.gap <= 1e-5 * (1.0 + std::abs(ref))) ++tight;
    else std::printf("  trial %d: gap %.3g (rows %.3g, columns %.3g, free %.3g)\n", trial, g.gap, g.rows, g.cols, g.free_dual);
    // Any point and any duals: the answer moved, then both at random.
    for (int k = 0; k < 20; ++k) {
      std::vector<double> x = r.x, y = r.row_dual;
      const double far = k < 10 ? 0.1 : 3.0;
      for (double& v : x) v += far * u(rng);
      for (double& v : y) v += far * u(rng);
      const QpDualGap any = qp_dual_gap(p, x, y);
      const QpDualGap solved = qp_dual_gap(p, x, y, {}, true);  // the duals corrected by equations (T-1013)
      CHECK(!(solved.gap < kInf) || p.objective(x) - solved.gap <= ref + tol);
      if (any.gap == kInf) continue;
      ++proved;
      CHECK(p.objective(x) - any.gap <= ref + tol);
      // Every column in another unit (a power of two: the same numbers to the last bit).
      MipProblem q = p;
      std::vector<double> z = x;
      std::vector<double> s(static_cast<size_t>(n));
      for (Index j = 0; j < n; ++j) {
        s[j] = std::ldexp(1.0, -static_cast<int>(rng() % 40));
        q.cost[j] *= s[j], q.col_lb[j] /= s[j], q.col_ub[j] /= s[j], z[j] /= s[j];
        for (Index e = q.A.begin(j); e < q.A.end(j); ++e) q.A.value[e] *= s[j];
      }
      for (Index j = 0; j < n; ++j)
        for (Index e = q.Q.begin(j); e < q.Q.end(j); ++e) q.Q.value[e] *= s[j] * s[q.Q.index[e]];
      CHECK(qp_dual_gap(q, z, y).gap == any.gap);
    }
  }
  std::printf("  random QPs: %d bounds proved, %d answers tight\n", proved, tight);
  CHECK(proved >= milp_test::sanitized_count(100, 5));
  CHECK(tight >= milp_test::sanitized_count(20, 4));  // half the trials: the sanitizer build has 10 (T-0889)

  // min (x - 3)^2 / 2, 0 <= x <= 10: at x = 1 and no duals d = -2. The square alone proves the optimum 0 (gap 2), with or
  // without the upper bound; beside another column's term the tangent is used: 2 * 9, and without the bound the tangent at
  // x = 3, where d = 0: 2 again.
  ModelBuilder b;
  b.add_col("x", -3.0, 0.0, 10.0), b.add_col("y", 0.0, 0.0, 10.0);
  Model md = b.build();
  md.obj_offset = 4.5;
  md.add_q(0, 0, 1.0), md.add_q(1, 1, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(md, &p));
  CHECK_NEAR(qp_dual_gap(p, {1.0, 0.0}, {}).gap, 2.0, 1e-12);
  p.col_ub[0] = kInf;
  CHECK_NEAR(qp_dual_gap(p, {1.0, 0.0}, {}).gap, 2.0, 1e-12);
  md.add_q(1, 0, 0.5);
  REQUIRE(MipProblem::from_model(md, &p));
  CHECK_NEAR(qp_dual_gap(p, {1.0, 0.0}, {}).gap, 18.0, 1e-12);
  CHECK(qp_dual_gap(p, {1.0, 0.0}, {}).worst_col == 0);
  p.col_ub[0] = kInf;
  CHECK_NEAR(qp_dual_gap(p, {1.0, 0.0}, {}).gap, 2.0, 1e-12);

  // Noise in the point (seed 780023 #34 of T-0780's generator): x free and y >= 0 are 0 in the answer, with a common square,
  // so a point with 1e-13 there leaves x open by 100% of its terms.
  ModelBuilder f;
  f.add_col("z", -2.0, -1.0, 1.0), f.add_col("x", 0.0, -kInf, kInf), f.add_col("y", 2.25, 0.0, kInf);
  md = f.build();
  md.add_q(1, 1, 3.5625), md.add_q(2, 1, 2.625), md.add_q(2, 2, 3.0);
  REQUIRE(MipProblem::from_model(md, &p));
  for (const double noise : {0.0, 1e-13, -1e-9, 1e-3}) {
    const double far = std::abs(noise);
    const QpDualGap g = qp_dual_gap(p, {1.0, noise, 0.5 * far}, {});
    CHECK(g.gap >= 0.0 && g.gap <= 4.0 * far);
  }
  SolverParams proved_only = quiet();
  proved_only.presolve = false;
  for (const char* level : {static_cast<const char*>(nullptr), "1", "2"}) {  // (unset: 3)
    const milp_test::ScopedEnv bound_env("MILP_QP_BOUND", level);
    const SolveResult r = solve(md, proved_only);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -2.0, 1e-7);
    CHECK_NEAR(r.bound, -2.0, 1e-6);
  }

  // Least squares with free columns, min |M x - b|^2 / 2, from a point far from the answer: the bound is the optimum where the
  // passes end with d = 0 (else it is only as good as the dual tolerance, or infinite).
  for (int trial = 0; trial < milp_test::sanitized_count(30, 6); ++trial) {
    const Index n = 2 + static_cast<Index>(rng() % 2), m = n + 4;
    std::vector<double> M(static_cast<size_t>(m * n)), rhs(static_cast<size_t>(m));
    for (double& v : M) v = u(rng);
    for (double& v : rhs) v = u(rng);
    ModelBuilder ls;
    for (Index j = 0; j < n; ++j) {
      double cost = 0.0;
      for (Index i = 0; i < m; ++i) cost -= M[i * n + j] * rhs[i];
      ls.add_col("x" + std::to_string(j), cost, -kInf, kInf);
    }
    Model lm = ls.build();
    for (Index j = 0; j < n; ++j) {
      for (Index k = 0; k <= j; ++k) {
        double v = 0.0;
        for (Index i = 0; i < m; ++i) v += M[i * n + j] * M[i * n + k];
        lm.add_q(j, k, v);
      }
    }
    MipProblem lp;
    REQUIRE(MipProblem::from_model(lm, &lp));
    const SolveResult r = solve(lm, quiet());
    CHECK(r.status == Status::Optimal);
    std::vector<double> x = r.x;
    for (double& v : x) v += u(rng);
    const QpDualGap g = qp_dual_gap(lp, x, {});
    if (g.gap == kInf || g.free_dual > 1e-11) continue;
    ++squares;
    CHECK(lp.objective(x) - g.gap <= r.objective + 1e-7);
    CHECK(lp.objective(x) - g.gap >= r.objective - 1e-6);
  }
  std::printf("  least squares: %d bounds at the optimum\n", squares);
  CHECK(squares >= milp_test::sanitized_count(10, 6));  // a third of the trials, as in the ordinary build (T-0889)

  // Noise in the duals of columns without a bound: min x + y, x + y + z - w = 2, w - v >= -5 with x, y >= 0 and z, w, v free
  // (no cost). The rows' duals can only be (0, 0), and the optimum is 0 (z = 2). With noise z, w and v are open by 100% of
  // their terms; the correction sets them to 0. A dual of 0.3 is no noise, but the correction still ends at the same bound.
  ModelBuilder c;
  c.add_col("x", 1.0, 0.0, kInf), c.add_col("y", 1.0, 0.0, kInf);
  for (const char* name : {"z", "w", "v"}) c.add_col(name, 0.0, -kInf, kInf);
  const Index r0 = c.add_row("r0", 2.0, 2.0), r1 = c.add_row("r1", -5.0, kInf);
  for (const Index j : {0, 1, 2}) c.add_coef(r0, j, 1.0);
  c.add_coef(r0, 3, -1.0), c.add_coef(r1, 3, 1.0), c.add_coef(r1, 4, -1.0);
  MipProblem w;
  REQUIRE(MipProblem::from_model(c.build(), &w));
  for (const double noise : {0.0, 1e-12, -3e-10, 0.3}) {
    const QpDualGap g = qp_dual_gap(w, {0.5, 0.0, 1.5, 0.0, 0.0}, {noise, 0.5 * noise});
    CHECK_NEAR(g.gap, 0.5, 1e-12);
  }
  // An unbounded model has no bound, and no correction finds one.
  w.cost[2] = 1.0;
  CHECK(qp_dual_gap(w, {0.5, 0.0, 1.5, 0.0, 0.0}, {1e-12, 0.0}).gap == kInf);
}

// A chain of free columns that hangs on the cost by an entry of 1e-6 (T-1013; QPLIB_2784 and 2468 have many): min z,
// z = 1e-6 w_0, w_0 = w_1 = .. = -u, -1 <= u <= 1, optimum -1e-6. The chain's row duals are all 1e-6, and with noise of 1e-10
// in them every w is open. One column at a time the correction hands the noise on, sets duals to 0 in the end, and z, whose
// cost is 1, has nothing against it: no bound. Solved together they are right.
TEST(qp_dual_gap_equations) {
  for (const int n : {3, 40}) {
    const double weak = 1e-6;
    ModelBuilder b;
    b.add_col("z", 1.0, -kInf, kInf);
    for (int k = 0; k < n; ++k) b.add_col("w" + std::to_string(k), 0.0, -kInf, kInf);
    b.add_col("u", 0.0, -1.0, 1.0);
    b.add_row("a", 0.0, 0.0);
    b.add_coef(0, 0, 1.0), b.add_coef(0, 1, -weak);
    std::vector<double> x(static_cast<size_t>(n) + 2, -1.0), y{1.0};
    x[0] = -weak, x[n + 1] = 1.0;
    for (int k = 0; k < n; ++k) {
      const Index i = b.add_row("r" + std::to_string(k), 0.0, 0.0);
      b.add_coef(i, 1 + k, 1.0), b.add_coef(i, 2 + k, k + 1 < n ? -1.0 : 1.0);
      y.push_back(weak + 1e-10 * ((7 * k) % 5 - 2));
    }
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    CHECK(!(qp_dual_gap(p, x, y).gap < kInf));  // documents the case
    const QpDualGap g = qp_dual_gap(p, x, y, {}, true);
    CHECK(g.unlimited == 0);
    CHECK(g.gap >= 0.0 && g.gap <= 1e-12);
    // At a point off by 0.5 in u alone (the rows missed): the bound is the same, -1e-6.
    x[n + 1] = 0.5;
    CHECK(p.objective(x) - qp_dual_gap(p, x, y, {}, true).gap <= -weak + 1e-15);
  }
}

// A Q that is convex only up to the perturbation (T-0798): 1/2 (x^2 + y^2) + (1 + 5e-7) x y has the eigenvalue -5e-7. In the
// box of +-1000 the methods end at 0 with the objective 0, and the duals "prove" 0, but (1000, -1000) has -0.5. What the
// perturbation can hide is taken off the bound, and such an answer is not OPTIMAL. MILP_QP_DEFECT, on by default (T-1016), goes
// on from there and finds the corner; the bound alone is tested without it.
TEST(qp_bound_perturbed) {
  milp_test::ScopedEnv defect("MILP_QP_DEFECT", "0");
  auto build = [](double lo, double hi, bool budget) {
    ModelBuilder b;
    b.add_col("x", 0.0, lo, hi), b.add_col("y", 0.0, lo, hi);
    if (budget) {
      const Index r = b.add_row("sum", 1.0, 1.0);
      b.add_coef(r, 0, 1.0), b.add_coef(r, 1, 1.0);
    }
    Model m = b.build();
    m.add_q(0, 0, 1.0), m.add_q(1, 1, 1.0), m.add_q(1, 0, 1.0 + 5e-7);
    return m;
  };
  auto gap = [](const Model& m, const std::vector<double>& x, const std::vector<double>& y) {
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    const ConvexityResult cv = check_convexity(p.Q);
    CHECK(cv.convex && cv.perturbed);
    return qp_dual_gap(p, x, y, cv.diag_shift);
  };
  // At 0 each column can hide 1/2 1e-6 1000^2. (Q's own part is a tangent's: 0 at x.)
  QpDualGap g = gap(build(-1000.0, 1000.0, false), {0.0, 0.0}, {});
  CHECK_NEAR(g.gap, 1.0, 1e-9);
  CHECK_NEAR(g.perturbed, 1.0, 1e-9);
  CHECK(g.unlimited == 0);
  // x, y >= 0 and x + y = 1 (a portfolio): the row implies x, y <= 1. d = (1 + 5e-7 / 2) - y_0 in both columns.
  g = gap(build(0.0, kInf, true), {0.5, 0.5}, {1.0});
  CHECK(g.unlimited == 0);
  CHECK(g.gap >= 0.0 && g.gap <= 1e-6);
  // No limits: the bound is that of the objective with twice the shift on the diagonal. At its optimum 0 nothing is lost.
  // A column pressed towards infinity (the duals push x by d = -1e-3) costs d^2 / (2 s).
  g = gap(build(-kInf, kInf, false), {0.0, 0.0}, {});
  CHECK(g.unlimited == 2);
  CHECK(g.gap == 0.0);
  g = gap(build(-kInf, kInf, true), {0.5, 0.5}, {1.0 + 2.5e-7 + 1e-3});
  CHECK(g.unlimited == 2);
  CHECK_NEAR(g.gap, 2.0 * 0.5e-6 / 1e-6, 1e-3);

  for (const bool presolve : {true, false}) {
    SolverParams params = quiet();
    params.presolve = presolve;
    for (const char* level : {static_cast<const char*>(nullptr), "", "1", "2", "3"}) {  // unset and empty: 3 (T-1016)
      const milp_test::ScopedEnv env("MILP_QP_BOUND", level);
      const SolveResult r = solve(build(-1000.0, 1000.0, false), params);
      CHECK(r.has_solution);
      CHECK(r.bound <= r.objective);
      CHECK(r.bound <= -0.5 + 1e-9);
      CHECK(r.status == (level && *level == '1' ? Status::Optimal : Status::NumericalError));
      const SolveResult s = solve(build(0.0, kInf, true), params);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, 0.5, 1e-6);
      CHECK(s.bound <= 0.5 + 1.3e-7 && s.bound >= 0.5 - 1e-6);
    }
    const milp_test::ScopedEnv env("MILP_QP_BOUND", "0");
    const SolveResult r = solve(build(-1000.0, 1000.0, false), params);
    CHECK(r.status == Status::Optimal);  // documents what 0, the default up to v0.18.0, does not see
    CHECK(r.bound > -0.5);
  }
  defect.set("MILP_QP_DEFECT", nullptr);
  const SolveResult r = solve(build(-1000.0, 1000.0, false), quiet());  // nothing set
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, -0.5, 1e-4);
  CHECK(r.bound <= -0.5 + 1e-9);
}

// The shift is the smallest power of 10 that covers what Q lacks (T-0798), up to 1e-6; from 1e-10 down nothing is said.
TEST(qp_convexity_fine_steps) {
  auto lacks = [](double e) {
    return SparseMatrix::from_triplets(2, 2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.0 + e, 1.0});
  };
  const struct {
    double lack, fine, coarse;  // the eigenvalue is -lack; the shifts
  } cases[] = {{0.5e-10, 0.0, 0.0}, {0.5e-9, 1e-9, 1e-6}, {0.5e-8, 1e-8, 1e-6}, {0.5e-7, 1e-7, 1e-6}, {0.5e-6, 1e-6, 1e-6}};
  for (const auto& c : cases) {
    for (const bool fine : {true, false}) {
      const ConvexityResult cv = check_convexity(lacks(c.lack), fine);
      const double shift = fine ? c.fine : c.coarse;
      CHECK(cv.convex);
      CHECK(cv.perturbed == (shift > 0.0));
      if (shift == 0.0) continue;
      REQUIRE(cv.diag_shift.size() == 2);
      for (const double s : cv.diag_shift) CHECK_NEAR(s, shift, 1e-3 * shift);
      char step[16];
      std::snprintf(step, sizeof step, "relative 1e%d;", static_cast<int>(std::lround(std::log10(shift))));
      CHECK(cv.message.find(step) != std::string::npos);
    }
  }
  for (const bool fine : {true, false}) CHECK(!check_convexity(lacks(2e-6), fine).convex);
}

// qp_polish (T-0798): the optimum of the active set that a pair shows.
TEST(qp_polish_pairs) {
  // min 1/2 (x - 1)^2 + 1e-12 z, x + y = 2 with y, z in 0..1e9: an interior-point method's noise (1e-9 in x, 1e-10 in the
  // dual) leaves 0.1 in the gap, as d_y times the width 1e9. The equations give 0.
  ModelBuilder b;
  b.add_col("x", -1.0, -10.0, 10.0), b.add_col("y", 0.0, 0.0, 1e9), b.add_col("z", 1e-12, 0.0, 1e9);
  const Index r = b.add_row("r", 2.0, 2.0);
  b.add_coef(r, 0, 1.0), b.add_coef(r, 1, 1.0);
  Model m = b.build();
  m.add_q(0, 0, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  std::vector<double> x = {1.0 + 1e-9, 1.0 - 1e-9, 1e-9}, y = {1e-10};
  CHECK(qp_dual_gap(p, x, y).gap > 0.09);
  QpDualGap g = qp_polish(p, x, y);
  CHECK(g.gap >= 0.0 && g.gap <= 1e-15);
  CHECK_NEAR(x[0], 1.0, 1e-15);
  CHECK(x[2] == 0.0);
  CHECK_NEAR(p.objective(x) - g.gap, -0.5, 1e-15);
  // Not finite: nothing is touched.
  std::vector<double> bad = {kInf, 0.0, 0.0}, no_dual;
  CHECK(qp_polish(p, bad, no_dual).gap == kInf);
  CHECK(bad[0] == kInf);

  // Random convex models written with 7 digits, and boxes up to 1e4: the bound never above the objective of a point of the
  // box (the vertices and points between them), and the gap closed for nearly all. The methods leave 1e-6 (the old shift)
  // times width^2 / 8 for each column.
  std::mt19937 rng(798);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  auto digits = [](double v) {
    char t[32];
    std::snprintf(t, sizeof t, "%.7g", v);
    return std::atof(t);
  };
  int perturbed = 0, closed = 0;
  const int trials = milp_test::sanitized_count(200, 20);
  for (int trial = 0; trial < trials; ++trial) {
    const Index n = 3 + static_cast<Index>(rng() % 8), f = 1 + static_cast<Index>(rng() % 3);
    const double width = std::pow(10.0, static_cast<double>(rng() % 5));
    std::vector<double> F(static_cast<size_t>(n * f));
    for (double& v : F) v = u(rng);
    ModelBuilder c;
    for (Index j = 0; j < n; ++j) c.add_col("x" + std::to_string(j), 0.1 * u(rng), 0.0, width);
    const Index sum = c.add_row("sum", 1.0, 1.0);
    for (Index j = 0; j < n; ++j) c.add_coef(sum, j, 1.0);
    Model cm = c.build();
    for (Index j = 0; j < n; ++j) {
      for (Index k = 0; k <= j; ++k) {
        double v = 0.0;
        for (Index h = 0; h < f; ++h) v += F[j * f + h] * F[k * f + h];
        cm.add_q(j, k, digits(v));
      }
    }
    MipProblem q;
    REQUIRE(MipProblem::from_model(cm, &q));
    const ConvexityResult cv = check_convexity(q.Q, true);
    if (!cv.convex || !cv.perturbed) continue;
    ++perturbed;
    const milp_test::ScopedEnv env("MILP_QP_BOUND", "0");
    const SolveResult start = solve(cm, quiet());
    REQUIRE(start.has_solution && start.has_duals);
    std::vector<double> at = start.x, dual = start.row_dual;
    const QpDualGap gap = qp_polish(q, at, dual, cv.diag_shift);
    CHECK(gap.gap >= 0.0 && gap.gap < kInf);
    CHECK(q.max_violation(at) <= 1e-6);
    const double bound = q.objective(at) - gap.gap;
    closed += gap.gap <= kQpGapTol;
    std::vector<double> t(static_cast<size_t>(n));
    for (int s = 0; s < 200; ++s) {  // points of the simplex, most with few columns
      double total = 0.0;
      for (double& v : t) v = rng() % 3 == 0 ? std::abs(u(rng)) : 0.0, total += v;
      if (total == 0.0) t[0] = total = 1.0;
      for (double& v : t) v /= total;
      CHECK(bound <= q.objective(t) + 1e-12);
    }
  }
  CHECK(perturbed >= trials / 4);
  CHECK(closed >= perturbed * 95 / 100);
}

// With the perturbation a direction that the model as read is unbounded along stays one by default (T-0798; MILP_QP_BOUND
// from 2 on): (x + y)^2 / 2 with a cost along (1, -1), beside a pair of columns whose Q lacks 5e-9 to be convex, which
// brings in the shift for every column. The shifted objective has an optimum, at 1 / shift. At 0, the default up to
// v0.18.0, that is the answer: OPTIMAL, for a model that is unbounded (T-1012; not asserted).
TEST(qp_perturbed_true_ray) {
  const milp_test::ScopedEnv env("MILP_QP_BOUND", nullptr);
  for (const double slope : {1.0, 1e-3, 1e-6}) {
    for (const double lack : {5e-10, 5e-9, 5e-7}) {
      for (const bool sign : {true, false}) {  // x, y free, or x, -y >= 0
        ModelBuilder b;
        b.add_col("x", -slope, sign ? 0.0 : -kInf, kInf), b.add_col("y", slope, -kInf, sign ? 0.0 : kInf);
        b.add_col("u", 0.0, -1.0, 1.0), b.add_col("v", 0.0, -1.0, 1.0);
        Model m = b.build();
        m.add_q(0, 0, 1.0), m.add_q(1, 0, 1.0), m.add_q(1, 1, 1.0);
        m.add_q(2, 2, 1.0), m.add_q(3, 2, 1.0 + lack), m.add_q(3, 3, 1.0);
        MipProblem p;
        REQUIRE(MipProblem::from_model(m, &p));
        const ConvexityResult cv = check_convexity(p.Q, true);
        CHECK(cv.convex && cv.perturbed);
        // Wherever the pair is on the ray, the shifted optimum (t = slope / shift) among them: a gap as large as the objective.
        const double best = slope / cv.diag_shift[0];
        for (const double t : {0.0, 1.0, 0.5 * best, best, 4.0 * best, 1e4 * best}) {
          std::vector<double> x = {t, -t, 0.0, 0.0}, y;
          const double f = std::abs(p.objective(x));
          CHECK(qp_dual_gap(p, x, y, cv.diag_shift).gap >= 0.99 * f);
          const QpDualGap g = qp_polish(p, x, y, cv.diag_shift);
          CHECK(g.gap >= 0.9 * std::abs(p.objective(x)));
        }
        for (const bool presolve : {true, false}) {
          SolverParams params = quiet();
          params.presolve = presolve;
          const SolveResult r = solve(m, params);
          CHECK(r.status == Status::Unbounded);  // proven on the data (quad_ray), whatever the gap allows for
          if (r.status != Status::Unbounded) {
            std::printf("  slope %g, lack %g%s%s: %s\n", slope, lack, sign ? ", signs" : "", presolve ? "" : ", no presolve",
                        to_string(r.status));
          }
        }
      }
    }
  }
}

// The status by the requested gap (T-0798; MILP_QP_BOUND from 2 on, 3 by default): min 1/2 (x^2 + y^2) + (1 + e) x y in a
// box of +-w has the proven gap e w^2 for the point 0, which is the methods' (the optimum is the corner). OPTIMAL if that is
// within the gap asked for. (Without MILP_QP_DEFECT, which closes the gap: the next test.)
TEST(qp_status_by_requested_gap) {
  ModelBuilder b;
  b.add_col("x", 0.0, -100.0, 100.0), b.add_col("y", 0.0, -100.0, 100.0);
  Model m = b.build();
  m.add_q(0, 0, 1.0), m.add_q(1, 1, 1.0), m.add_q(1, 0, 1.0 + 9e-10);
  milp_test::ScopedEnv env("MILP_QP_BOUND", nullptr);
  env.set("MILP_QP_DEFECT", "0");
  for (const bool presolve : {true, false}) {
    SolverParams params = quiet();
    params.presolve = presolve;
    for (const double gap : {1e-4, 1e-6, 0.0}) {
      params.mip_rel_gap = gap;
      const SolveResult r = solve(m, params);
      REQUIRE(r.has_solution);
      CHECK(r.bound <= -9e-6 + 1e-9);  // the corner's
      const double proven = r.objective - r.bound;
      CHECK(r.status == (proven <= std::max(gap, 1e-6) ? Status::Optimal : Status::NumericalError));
      CHECK(r.status == Status::Optimal || gap < 1e-4);
    }
    params.mip_rel_gap = 0.0, params.mip_abs_gap = 1e-3;
    CHECK(solve(m, params).status == Status::Optimal);
  }
}

// MILP_QP_DEFECT (T-0862, the default since T-1016; it acts with MILP_QP_BOUND from 2 on): the box above split where the proven
// gap is more than asked for: each part's bound loses e w^2 of its own width, so the parts near the corner close the gap. OPTIMAL within max(gap,
// 1e-6) of a bound that the corner's -9e-6 does not beat; at a node limit below what that takes NODE_LIMIT, the bound
// still one. Where the root proves enough (gap 1e-4) nothing is split.
TEST(qp_defect_splits_the_box) {
  ModelBuilder b;
  b.add_col("x", 0.0, -100.0, 100.0), b.add_col("y", 0.0, -100.0, 100.0);
  Model m = b.build();
  m.add_q(0, 0, 1.0), m.add_q(1, 1, 1.0), m.add_q(1, 0, 1.0 + 9e-10);
  const double corner = m.objective_value({100.0, -100.0});
  CHECK_NEAR(corner, -9e-6, 1e-11);  // terms of 1e4 that cancel
  milp_test::ScopedEnv env("MILP_QP_BOUND", nullptr);
  env.set("MILP_QP_DEFECT", nullptr);
  for (const bool presolve : {true, false}) {
    SolverParams params = quiet();
    params.presolve = presolve;
    for (const double gap : {1e-6, 0.0}) {
      params.mip_rel_gap = gap;
      const SolveResult r = solve(m, params);
      REQUIRE(r.has_solution);
      CHECK(r.status == Status::Optimal);
      CHECK(r.stats.nodes > 0);
      CHECK(r.bound <= corner + 1e-12);
      CHECK(r.objective - r.bound <= 1e-6);
      CHECK(r.objective <= corner + 1e-6);
      CHECK_NEAR(r.objective, m.objective_value(r.x), 1e-10);
      CHECK(!r.gap_open);
    }
    params.mip_rel_gap = 1e-6;
    params.node_limit = 2;
    const SolveResult cut = solve(m, params);
    REQUIRE(cut.has_solution);
    CHECK(cut.status == Status::NodeLimit);
    CHECK(cut.stats.nodes <= 2);
    CHECK(cut.bound <= corner + 1e-12);
    params.node_limit = -1;
    params.mip_rel_gap = 1e-4;
    const SolveResult root = solve(m, params);
    CHECK(root.status == Status::Optimal && root.stats.nodes == 0);
  }
  // T-0798's boxes, seed 71 #5: 7 columns of width 1000, Q convex up to 2^-20 of it; the proven gap 3.22 at the point
  // -0.0660809434, NUMERIC without the switch.
  const Model box = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0862_indef_71_5.mps");
  SolverParams params = quiet();
  const double best = -0.06608094343652628;  // the optimum (each face's stationary points, exactly judged)
  env.set("MILP_QP_DEFECT", "0");
  const SolveResult off = solve(box, params);
  CHECK(off.status == Status::NumericalError);
  CHECK(off.objective - off.bound > 1.0);
  env.set("MILP_QP_DEFECT", nullptr);
  const SolveResult on = solve(box, params);
  REQUIRE(on.has_solution);
  CHECK(on.status == Status::Optimal);
  CHECK(on.objective <= best + 1e-9);
  CHECK(on.bound <= best);
  CHECK(on.objective - on.bound <= 1e-4);
  CHECK(box.violation(on.x).max() <= 1e-6);
}

TEST(qp_shift_margin_keeps_the_bound) {
  // T-0798's boxes, seed 73 #88: 4 columns in [-1000, 1000], Q's least eigenvalue -2.0e-10 (-1.3e-10 scaled to its
  // diagonal); the optimum -2.4630019e-4 at (-454.5, -818.2, -1000, -727.3), the point 0 is not. qp_polish's shift of the
  // narrowed box passed check_convexity's test, which adds 1e-10 of the diagonal, and left Q + diag(shift) with the
  // eigenvalue -1.5e-10: the bound -1.53e-4, above the optimum. With MILP_QP_SHIFT_MARGIN it is below; MILP_QP_DEFECT
  // takes the margin too and closes the gap.
  const Model box = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0862_box_73_88.mps");
  const double opt = -2.4630019461464246e-4;
  CHECK_NEAR(box.objective_value({-1000.0 * 5.0 / 11.0, -1000.0 * 9.0 / 11.0, -1000.0, -1000.0 * 8.0 / 11.0}), opt, 1e-9);
  milp_test::ScopedEnv env("MILP_QP_BOUND", nullptr);
  for (const double gap : {1e-4, 1e-6}) {
    SolverParams params = quiet();
    params.mip_rel_gap = gap;
    env.set("MILP_QP_DEFECT", "0");
    env.set("MILP_QP_SHIFT_MARGIN", "0");
    const SolveResult off = solve(box, params);
    CHECK(off.status != Status::Optimal);
    CHECK(off.bound > opt);  // the case the margin is for
    env.set("MILP_QP_SHIFT_MARGIN", nullptr);  // the default (T-1016)
    const SolveResult margin = solve(box, params);
    CHECK(margin.bound <= opt);
    env.set("MILP_QP_SHIFT_MARGIN", "0");
    env.set("MILP_QP_DEFECT", nullptr);  // the default (T-1016): it takes the margin whatever its own switch says
    CHECK(qp_shift_margin());
    const SolveResult on = solve(box, params);
    REQUIRE(on.has_solution);
    CHECK(on.status == Status::Optimal);
    CHECK(on.bound <= opt);
    CHECK(on.objective <= opt + gap);
    CHECK(on.objective - on.bound <= gap);
    CHECK_NEAR(on.objective, box.objective_value(on.x), 1e-9);  // terms of 1e6 that cancel, in doubles
  }
}

TEST(qp_presolve_reductions) {
  // min (x - 1)^2 + (y - 2)^2 + x y + z + w^2 with z fixed at 3 (in Q with x), w only in Q,
  // a singleton row 2 y <= 1 (active: y = 0.5 with the dual on the row), a row x + y <= 10
  // implied by the bounds, an empty row and a free row.
  ModelBuilder b;
  b.add_col("x", -2.0, 0.0, 4.0);
  b.add_col("y", -4.0, -1.0, 4.0);
  b.add_col("z", 1.0, 3.0, 3.0);
  b.add_col("w", 0.0, -5.0, 5.0);
  const Index r0 = b.add_row("single", -kInf, 1.0);
  b.add_coef(r0, 1, 2.0);
  const Index r1 = b.add_row("implied", -kInf, 10.0);
  b.add_coef(r1, 0, 1.0);
  b.add_coef(r1, 1, 1.0);
  b.add_row("empty", -1.0, 1.0);
  const Index r3 = b.add_row("free", -kInf, kInf);
  b.add_coef(r3, 0, 1.0);
  const Index r4 = b.add_row("withfixed", 4.0, kInf);  // x + z >= 4: x >= 1
  b.add_coef(r4, 0, 1.0);
  b.add_coef(r4, 2, 1.0);
  Model m = b.build();
  m.add_q(0, 0, 2.0);
  m.add_q(1, 1, 2.0);
  m.add_q(1, 0, 1.0);
  m.add_q(2, 0, 0.5);
  m.add_q(3, 3, 2.0);
  m.add_q(2, 2, 1.0);
  m.obj_offset = 5.0;
  const double ref = reference_qp(m);
  for (int presolve = 0; presolve < 2; ++presolve) {
    SolverParams sp = quiet();
    sp.presolve = presolve != 0;
    const SolveResult r = solve(m, sp);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, ref, 1e-7);
    CHECK_NEAR(r.x[1], 0.5, 1e-7);
    CHECK_NEAR(r.x[2], 3.0, 0.0);
    CHECK_NEAR(r.x[3], 0.0, 1e-7);
    CHECK(kkt_residual(m, r, 1.0) <= 1e-7);
    CHECK(r.row_dual[r0] < -1e-3);  // the singleton row holds y at its upper bound
    CHECK_NEAR(r.row_dual[r1], 0.0, 1e-7);
  }
  // A cross term with a fixed column that has no square term is linear once presolve removes
  // the column; without presolve the convexity test rejects it.
  m.q_val.pop_back();
  m.q_row.pop_back();
  m.q_col.pop_back();
  CHECK(solve(m, quiet()).status == Status::Optimal);
  SolverParams np = quiet();
  np.presolve = false;
  // (v0.10: by spatial branch-and-bound where the factors are bounded, else NonConvex; never a wrong optimum.)
  const SolveResult rn = solve(m, np);
  CHECK(rn.status == Status::NonConvex || rn.status == Status::Optimal);
  if (rn.status == Status::Optimal) CHECK_NEAR(rn.objective, solve(m, quiet()).objective, 1e-5);
  // Infeasible singleton rows: 2 <= x <= 1 through two rows.
  ModelBuilder bi;
  bi.add_col("x", 0.0, 0.0, 5.0);
  bi.add_col("y", 0.0, 0.0, 5.0);
  const Index a0 = bi.add_row("a", 2.0, kInf);
  bi.add_coef(a0, 0, 1.0);
  const Index a1 = bi.add_row("b", -kInf, 1.0);
  bi.add_coef(a1, 0, 1.0);
  Model mi = bi.build();
  mi.add_q(1, 1, 1.0);
  CHECK(solve(mi, quiet()).status == Status::Infeasible);
  // Everything fixed by presolve: min (x - 1)^2 + y over 0 <= y <= 2 (y dual-fixed at 0).
  ModelBuilder bf;
  bf.add_col("x", -2.0, -kInf, kInf);
  bf.add_col("y", 1.0, 0.0, 2.0);
  Model mf = bf.build();
  mf.add_q(0, 0, 2.0);
  const SolveResult rf = solve(mf, quiet());
  CHECK(rf.status == Status::Optimal);
  CHECK_NEAR(rf.objective, -1.0, 1e-12);
  CHECK(kkt_residual(mf, rf, 1.0) <= 1e-12);
}

// MILP_QP_PRESOLVE_ROWS (T-0786; the default since T-0836): a row that the QP presolve drops holds at the returned point.
// Each model was wrong without it, with presolve (since v0.5.0); those answers are not asserted.
TEST(qp_presolve_rows_hold) {
  const milp_test::ScopedEnv env("MILP_QP_PRESOLVE_ROWS", nullptr);
  auto holds = [](const Model& m, const SolveResult& r) { return m.violation(r.x).max() <= 1.01e-6; };
  // z is column 0: it comes first in every objective, or second to a column that the test does not read.
  auto row_model = [](const std::string& rows, const std::string& bounds, const std::string& objective) {
    return read_lp_string("Minimize\n obj: " + objective + "\nSubject To\n" + rows + "Bounds\n" + bounds +
                          "Generals\n z\nEnd\n");
  };
  // T-0779's 77941-71: x = 20.75 makes the big-M row z >= 2.2e-8, which was rounded down to 0: 3.515625, and the row
  // missed by 20.75. And its mirror image, z <= 1 - 2.2e-8.
  const std::string obj71 = "6.625 z - 20.53125 x + [ 1.125 x ^2 ] / 2 + 187.34765625";
  for (const bool mirror : {false, true}) {
    const Model m = row_model(mirror ? " u: x + 933000000 z <= 933000000\n c: x = 20.75\n"
                                     : " u: x - 933000000 z <= 0\n c: x = 20.75\n",
                              " z <= 3\n", mirror ? "- " + obj71 : obj71);
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, mirror ? 3.515625 : 10.140625, 1e-9);
    CHECK_NEAR(r.x[0], mirror ? 0.0 : 1.0, 0.0);
    CHECK(holds(m, r));
  }
  // The same row with z <= 0 as a second row: no value of z is left.
  CHECK(solve(row_model(" u: x - 933000000 z <= 0\n c: x = 20.75\n d: z <= 0.5\n", " z <= 3\n", obj71), quiet()).status ==
        Status::Infeasible);
  // Two bounds that cross by 400 at 1e9 met in the middle, OPTIMAL.
  {
    const Model m = row_model(" a: x >= 1000000400\n b: x <= 1000000000\n", " y <= 5\n z <= 1\n", "x + z - 2 y + [ y ^2 ] / 2");
    CHECK(solve(m, quiet()).status == Status::Infeasible);
  }
  // x >= 1.0000009 from a row in units of 1e-6, x <= 1: the middle misses the row by 0.45. Within the tolerances there is
  // the row's own bound.
  {
    const Model m = row_model(" a: 1000000 x >= 1000000.9\n", " x <= 1\n y <= 5\n z <= 1\n", "x + z - 2 y + [ y ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal && holds(m, r));
  }
  // x + 1e9 z <= 1e9 is missed by 0.05 at the bounds, which is not redundant: without the switch -7.05, OPTIMAL. The search
  // gets the row and finds -7. Without MILP_MIQP_ROW_RULE its check (MILP_MIQP_CHECK) does not settle the node, whose
  // relaxation misses the row by the 0.05 with no column to branch on, and ends NUMERIC at that point, as it does without
  // presolve; with the rule (the default, T-0836) and without the check it is OPTIMAL.
  struct Search {
    const char *check, *rule;
  };
  for (const Search& s : {Search{nullptr, nullptr}, Search{nullptr, "0"}, Search{"0", nullptr}}) {
    const milp_test::ScopedEnv search("MILP_MIQP_CHECK", s.check), rule("MILP_MIQP_ROW_RULE", s.rule);
    const Model m = row_model(" a: x + 1000000000 z <= 1000000000\n", " x <= 0.05\n y <= 5\n z <= 1\n",
                              "- x - 5 z - 2 y + [ y ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal || (s.rule && r.status == Status::NumericalError));
    REQUIRE(r.has_solution);
    CHECK(holds(m, r));
    CHECK_NEAR(r.objective, -7.0, 1e-6);
  }
  // The other way round, INFEASIBLE without the switch: z = 1000 meets the row within 5e-7; and z = 3 misses a row with a
  // fixed term of 2.1e10 by no more than the rounding of that term.
  {
    const Model m = row_model(" a: 0.001 z = 1.0000005\n", " y <= 5\n z <= 2000\n", "z - 2 y + [ y ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal && holds(m, r));
    CHECK_NEAR(r.x[0], 1000.0, 0.0);
  }
  {
    const Model m = row_model(" a: 0.7 u + 1.1 z = 21000000004\n", " u = 30000000001\n y <= 5\n z <= 9\n",
                              "z - 2 y + [ y ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.x[0], 3.0, 0.0);
  }
  // With w fixed, a and b cross by 2.2e-6, within their tolerances, but a and e do not meet: proved here and not left to
  // the solver, which misses a row. (d allows more than the others, and its rounding, 1.7e-4, must not count.)
  {
    const Model m = row_model(" a: 0.75 w + 0.75 x >= -563821.8863596071\n b: 0.375 x <= 0.2368801680095563\n"
                              " d: - 360000 w + x <= 270634732864.6193\n e: w + 0.625 x <= -751762.7520299107\n"
                              " f: w = -751763.1468288064\n",
                              " -1000000 <= w <= 1000000\n x <= 1\n z <= 1\n",
                              "z + 93970.4 w - 0.63168 x + [ 0.125 w ^2 + x ^2 ] / 2");
    const QpPresolveRowCounts before = qp_presolve_row_counts();
    CHECK(solve(m, quiet()).status == Status::Infeasible);
    CHECK(qp_presolve_row_counts().given_up == before.given_up);
  }
  // With x2 = 943284 and x1 fixed, a and c cross in w by 4.2e-4, within c's tolerance in w but not a's: no value of w meets
  // both, and that is not beyond the rounding. No point meets the rows exactly: INFEASIBLE, as without the switch, and not
  // left to the solver, which misses both rows by 1.5e-6.
  {
    const Model m = row_model(" a: w + 0.625 x1 - x2 = -938545.572673231\n b: w - 56700 x2 <= -53484202798.4174\n"
                              " c: - 250 w + x1 <= 7183.299723498369\n d: x2 <= 943284\n e: 16700000 x2 = 15752842800000\n",
                              " w <= 3\n x1 = 7578.951553546798\n x2 <= 1000000\n z <= 1\n",
                              "z - 943284 x2 + [ x1 ^2 + x2 ^2 ] / 2");
    const QpPresolveRowCounts before = qp_presolve_row_counts();
    CHECK(solve(m, quiet()).status == Status::Infeasible);
    CHECK(qp_presolve_row_counts().given_up == before.given_up);
  }
  // b and e cross in x within their tolerances, and d, which the bounds make redundant, leaves x only its share of d's
  // tolerance: the value has to hold in b and e on exact sums, not at the rounded end of a range.
  {
    const Model m = row_model(" b: 0.75 x <= 327842039.4005358\n c: 0.25 u + 0.000222 v - w <= -4.930697273816867\n"
                              " f: w = 9.836622422022167\n d: u - v - w + 0.625 x <= 273201691.5114236\n"
                              " e: 0.875 u - v - 0.829 x = -362374741.1348453\n",
                              " u = -3.9034027522846726\n v = 3.5019744366982195\n w <= 10\n x <= 1000000000\n z <= 1\n",
                              "z - 655684078.8010738 x + 4.5 w + [ w ^2 + 1.5 x ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal && holds(m, r));
  }
  // The bounds c and d miss the equation a by 1.9e-7, about three of its ulps and within its tolerance: the side goes, and
  // presolve solves the model, as without the switch. Kept, the solver ended NUMERIC on it.
  {
    const Model m = read_lp_string("Minimize\n obj: - 9 x1 + [ x1 ^2 ] / 2\nSubject To\n a: x0 - x1 = 438625566.23205036\n"
                                   " b: - 1200000 x0 + 0.125 x1 <= -526350690278455.94\n"
                                   " c: - 1330000 x1 <= -11969999.749943884\n d: - 8830000 x0 >= -3873063829299004.5\n"
                                   "Bounds\n x0 <= 1000000000\n x1 <= 10\nEnd\n");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal && holds(m, r));
    CHECK_NEAR(r.objective, -40.5, 1e-6);
  }
}

// ... and on models in ordinary units it changes no decision: the same reduced problem, bit for bit, and a count of 0.
TEST(qp_presolve_rows_control) {
  std::mt19937 rng(786);
  const Logger log(0);
  int reduced = 0;
  for (int trial = 0; trial < 200; ++trial) {
    Model m = random_qp(rng, 3 + static_cast<Index>(rng() % 6), 2 + static_cast<Index>(rng() % 6));
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (rng() % 3 == 0) m.col_type[j] = VarType::Integer;
      // Fixed columns, for singleton and empty rows; at an integer, so that most of the models stay feasible.
      if (rng() % 2 == 0) m.col_lb[j] = m.col_ub[j] = is_finite(m.col_lb[j]) ? std::round(m.col_lb[j]) : 0.0;
    }
    for (Index i = 0; i < m.num_rows(); ++i) m.row_lb[i] -= 2.0, m.row_ub[i] += 2.0;
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    QpPresolver off, on;
    QpPresolveStatus s;
    {
      const milp_test::ScopedEnv env("MILP_QP_PRESOLVE_ROWS", "0");
      s = off.run(p, log);
    }
    const QpPresolveRowCounts before = qp_presolve_row_counts();
    {
      const milp_test::ScopedEnv env("MILP_QP_PRESOLVE_ROWS", nullptr);
      CHECK(on.run(p, log) == s);
    }
    CHECK(qp_presolve_row_counts().problems == before.problems);
    if (s != QpPresolveStatus::Reduced) continue;
    const MipProblem &a = off.reduced(), &b = on.reduced();
    CHECK(off.col_map() == on.col_map() && off.row_map() == on.row_map());
    CHECK(a.col_lb == b.col_lb && a.col_ub == b.col_ub && a.row_lb == b.row_lb && a.row_ub == b.row_ub);
    CHECK(a.cost == b.cost && a.offset == b.offset && a.A.value == b.A.value && a.Q.value == b.Q.value);
    reduced += a.num_rows() < p.num_rows() || a.num_cols() < p.num_cols();
  }
  CHECK(reduced >= 100);
}

TEST(qp_maros_meszaros_samples) {
  // A few small problems of the Maros-Meszaros convex QP test set, converted to MPS by
  // benchmarks/tools/maros_meszaros.py (from OSQP's .mat versions). Expected optima: HiGHS's QP
  // solver. VALUES is the set's nonconvex problem.
  struct Case {
    const char* name;
    double opt;
  };
  const Case cases[] = {{"TAME", 0.0},
                        {"HS21", -99.96},
                        {"ZECEVIC2", -4.125},
                        {"HS35", 1.0 / 9.0},
                        {"HS51", 0.0},
                        {"HS76", -4.68181818181818},
                        {"GENHS28", 0.9271736937663911},
                        {"LOTSCHD", 2398.4158914488944},
                        {"QAFIRO", -1.5907817938917632},
                        {"CVXQP1_S", 11590.718119426765},
                        {"CVXQP2_S", 8120.940477250689},
                        {"QPCBLEND", -0.007842543074500372},
                        {"QADLITTL", 480318.8585447984},
                        {"DUAL1", 0.035012965733469216}};
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/maros_meszaros/";
  for (const Case& c : cases) {
    const Model m = read_mps(dir + c.name + ".mps");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)));
    CHECK(m.violation(r.x).max() <= 1e-6);
  }
  // VALUES is not convex: spatial branch-and-bound (v0.10) under a short limit; whatever it reports is consistent.
  SolverParams vp = quiet();
  vp.time_limit = 2.0;
  const Model values = read_mps(dir + "VALUES.mps");
  const SolveResult rv = solve(values, vp);
  CHECK(rv.status == Status::Optimal || rv.status == Status::TimeLimit || rv.status == Status::NonConvex);
  if (rv.has_solution) {
    CHECK(values.violation(rv.x).max() <= 1e-6);
    CHECK(rv.bound <= rv.objective + 1e-6 * std::max(1.0, std::abs(rv.objective)));
  }
}

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

}  // namespace

// Separable convex objectives on integer columns (1/2 q_j x_j^2 + c x on general integers, free integers and
// binaries, both senses) are solved as a MILP with tangent rows (solver.cpp, solve_square_milp); the MIQP
// search (MILP_SQ_MILP=0) must agree, also with one-wide tangent windows around 0 (MILP_SQ_WINDOW=1,
// MILP_SQ_CENTER=0: several tangent rounds).
TEST(square_milp_matches_miqp) {
  std::mt19937 rng(11);
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  int checked = 0, infeasible = 0;
  for (int trial = 0; trial < 40; ++trial) {
    const bool maximize = trial % 4 == 3;
    ModelBuilder b;
    const Index n = static_cast<Index>(uni(4, 8));
    for (Index j = 0; j < n; ++j) {
      const int kind = uni(0, 5);
      const std::string name = "x" + std::to_string(j);
      if (kind == 0) b.add_col(name, uni(-20, 20), 0.0, 1.0, VarType::Binary);
      else if (kind == 1) b.add_col(name, uni(-20, 20), -kInf, kInf, VarType::Integer);
      else b.add_col(name, uni(-20, 20), -uni(0, 15), uni(0, 25), VarType::Integer);
    }
    const int m = uni(1, 3);
    for (int i = 0; i < m; ++i) {
      const Index r = b.add_row("r" + std::to_string(i), -uni(0, 30), uni(0, 30));
      for (Index j = 0; j < n; ++j) {
        if (uni(0, 2) > 0) b.add_coef(r, j, uni(-3, 3));
      }
    }
    Model md = b.build();
    md.sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
    for (Index j = 0; j < n; ++j) md.add_q(j, j, (maximize ? -1.0 : 1.0) * uni(1, 4));
    SolverParams p = quiet();
    p.mip_rel_gap = 0.0;
    p.mip_abs_gap = 1e-9;
    const SolveResult a = solve(md, p);
    set_env("MILP_SQ_MILP", "0");
    const SolveResult c = solve(md, p);
    set_env("MILP_SQ_MILP", nullptr);
    set_env("MILP_SQ_WINDOW", "1");
    set_env("MILP_SQ_CENTER", "0");
    const SolveResult w = solve(md, p);
    set_env("MILP_SQ_WINDOW", nullptr);
    set_env("MILP_SQ_CENTER", nullptr);
    // The MIQP search is the reference; a numerical failure of it is not a mismatch (MSVC, trial 10: NUMERIC there,
    // OPTIMAL for both tangent MILPs). The two tangent MILPs must still agree.
    if (c.status == Status::NumericalError) {
      CHECK(a.status == w.status);
      if (a.status == Status::Optimal && w.status == Status::Optimal) CHECK_NEAR(a.objective, w.objective, 1e-6 * (1.0 + std::abs(a.objective)));
      continue;
    }
    if (!CHECK(a.status == c.status) || !CHECK(w.status == c.status)) {
      std::printf("  trial %d: %s (tangent MILP) / %s (window 1) vs %s (MIQP)\n", trial, to_string(a.status),
                  to_string(w.status), to_string(c.status));
      continue;
    }
    if (c.status == Status::Infeasible) {
      ++infeasible;
      continue;
    }
    if (c.status != Status::Optimal) continue;
    ++checked;
    for (const SolveResult* s : {&a, &w}) {
      CHECK(md.violation(s->x).max() <= 1e-6);
      CHECK_NEAR(s->objective, c.objective, 1e-6 * (1.0 + std::abs(c.objective)));
      CHECK_NEAR(s->objective, md.objective_value(s->x), 1e-9 * (1.0 + std::abs(s->objective)));
      CHECK_NEAR(s->bound, s->objective, 1e-6 * (1.0 + std::abs(s->objective)));
    }
  }
  CHECK(checked >= 20);
  if (std::getenv("MILP_TEST_VERBOSE")) std::printf("  square MILP: %d optimal, %d infeasible\n", checked, infeasible);
}

// Squared errors declared continuous but implied integer (e_p = sum_f x[f,p] - T_p over integer x): the
// tangent MILP route still applies, with the same optimum as for integer errors and as the MIQP search.
TEST(square_milp_implied_integer_errors) {
  for (int trial = 0; trial < 10; ++trial) {
    double obj[3] = {0.0, 0.0, 0.0};
    for (int variant = 0; variant < 3; ++variant) {  // integer errors, continuous errors, continuous + MIQP search
      std::mt19937 r2(static_cast<unsigned>(100 + trial));
      auto u2 = [&](int lo, int hi) { return lo + static_cast<int>(r2() % static_cast<unsigned>(hi - lo + 1)); };
      ModelBuilder b;
      const int plants = u2(2, 4), products = u2(3, 6);
      std::vector<std::vector<Index>> x(plants, std::vector<Index>(products));
      for (int f = 0; f < plants; ++f) {
        const Index cap = b.add_row("cap" + std::to_string(f), -kInf, u2(10, 40));
        for (int p = 0; p < products; ++p) {
          x[f][p] = b.add_col("x" + std::to_string(f) + "_" + std::to_string(p), 0, 0, u2(5, 20), VarType::Integer);
          b.add_coef(cap, x[f][p], u2(1, 4));
        }
      }
      std::vector<Index> e(products);
      for (int p = 0; p < products; ++p) {
        e[p] = b.add_col("e" + std::to_string(p), 0, -kInf, kInf, variant == 0 ? VarType::Integer : VarType::Continuous);
        const double target = u2(5, 40);
        const Index r = b.add_row("t" + std::to_string(p), target, target);
        for (int f = 0; f < plants; ++f) b.add_coef(r, x[f][p], 1.0);
        b.add_coef(r, e[p], -1.0);
      }
      Model md = b.build();
      for (int p = 0; p < products; ++p) md.add_q(e[p], e[p], 2.0);
      SolverParams prm = quiet();
      prm.mip_rel_gap = 0.0;
      prm.mip_abs_gap = 1e-9;
      if (variant == 2) set_env("MILP_SQ_MILP", "0");
      const SolveResult s = solve(md, prm);
      if (variant == 2) set_env("MILP_SQ_MILP", nullptr);
      REQUIRE(s.status == Status::Optimal);
      CHECK(md.violation(s.x).max() <= 1e-6);
      obj[variant] = s.objective;
    }
    CHECK_NEAR(obj[1], obj[0], 1e-6 * (1.0 + std::abs(obj[0])));
    CHECK_NEAR(obj[2], obj[0], 1e-6 * (1.0 + std::abs(obj[0])));
  }
}

// T-0742: a squared column alone in an equality row with an integer side (x = 3) is implied integer also when it is
// continuous, so solve_square_milp's continuous relaxation qualified for the same route, and the two functions called
// each other until the stack ran out (v0.7.0 to v0.17.7). min x^2 + y, x = side, x + y >= 5: side^2 + 5 - side, with x
// integer (the route), x continuous beside an integer y (the route too) and no integer column (the QP, with duals).
TEST(square_milp_fixed_by_a_row) {
  for (const double side : {3.0, 1.0, -2.0}) {
    for (const bool maximize : {false, true}) {
      for (int variant = 0; variant < 3; ++variant) {
        for (const bool presolve : {true, false}) {
          ModelBuilder b;
          const double s = maximize ? -1.0 : 1.0;
          const Index x = b.add_col("x", 0.0, -4.0, 10.0, variant == 0 ? VarType::Integer : VarType::Continuous);
          const Index y = b.add_col("y", s, 0.0, 10.0, variant == 1 ? VarType::Integer : VarType::Continuous);
          b.add_coef(b.add_row("fix", side, side), x, 1.0);
          const Index r = b.add_row("sum", 5.0, kInf);
          b.add_coef(r, x, 1.0);
          b.add_coef(r, y, 1.0);
          Model md = b.build();
          md.sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
          md.add_q(x, x, 2.0 * s);
          SolverParams p = quiet();
          p.presolve = presolve;
          const SolveResult q = solve(md, p);
          REQUIRE(q.status == Status::Optimal);
          const double want = s * (side * side + 5.0 - side);
          CHECK_NEAR(q.objective, want, 1e-5 * (1.0 + std::abs(want)));
          CHECK(md.violation(q.x).max() <= 1e-6);
          CHECK(variant != 2 || q.has_duals);
        }
      }
    }
  }
}

namespace {

// (x0 - 3 x1 + x2)^2 - eta <= 0, eta the column 3.
QuadRow flat_square(bool exact) {
  QuadRow q;
  q.idx = {3}, q.val = {-1.0}, q.hi = 0.0;
  q.qi = {0, 1, 2, 1, 2, 2}, q.qj = {0, 0, 0, 1, 1, 2}, q.qc = {1.0, -6.0, 2.0, 9.0, -6.0, 1.0};
  q.epigraph = 3;
  q.exact = exact;
  return q;
}

// T-0779's oa-4402-362: (x0 - 3 x3 + x4 - 22.25)^2 + 2.125 x2 over integers in boxes up to `box`; the optimum is 0.0625.
Model flat_square_model(double box) {
  ModelBuilder b;
  const Index x0 = b.add_col("x0", -44.5, 0.0, std::min(box, 1e4), VarType::Integer);
  b.add_col("x1", 0.0, -100.0, 100.0, VarType::Integer);
  b.add_col("x2", 2.125, 0.0, 100.0, VarType::Integer);
  const Index x3 = b.add_col("x3", 133.5, 0.0, box, VarType::Integer);
  const Index x4 = b.add_col("x4", -44.5, -box, box, VarType::Integer);
  Model m = b.build();
  m.obj_offset = 495.0625;
  m.add_q(x0, x0, 2.0), m.add_q(x3, x0, -6.0), m.add_q(x3, x3, 18.0);
  m.add_q(x4, x0, 2.0), m.add_q(x4, x3, -6.0), m.add_q(x4, x4, 2.0);
  return m;
}

}  // namespace

// MILP_OA_EXACT (T-0788): the epigraph row of the outer approximation where its terms are 1e18 and their sum is 256.
TEST(oa_exact_epigraph_row) {
  const QuadRow q = flat_square(true);
  const std::vector<double> x = {9099.0, 333336361.0, 1e9, 200.0};
  CHECK(q.activity(x.data()) == 56.0);
  std::vector<double> grad(4, 0.0);
  std::vector<std::pair<Index, double>> g;
  double rhs = 0.0;
  REQUIRE(q.linearize(x.data(), grad, g, rhs));
  REQUIRE(g.size() == 4);
  CHECK(g[0] == std::make_pair(Index{0}, 32.0) && g[1] == std::make_pair(Index{1}, -96.0));
  CHECK(g[2] == std::make_pair(Index{2}, 32.0) && g[3] == std::make_pair(Index{3}, -1.0));
  CHECK(rhs == 256.0);

  MipProblem p;
  p.cost = {0.0, 0.0, 0.0, 1.0};
  p.col_lb.assign(4, -kInf), p.col_ub.assign(4, kInf);
  p.is_int.assign(4, 0);
  p.quad_rows = {flat_square(false)};
  std::vector<double> y = x;
  CHECK(p.exact_epigraph() == nullptr && !p.set_epigraph(y) && y == x);
  p.quad_rows = {q};
  REQUIRE(p.set_epigraph(y));
  CHECK(y[3] == 256.0 && p.objective(y) == 256.0);
  y[3] = 1e6;  // lowered as well as raised
  CHECK(p.set_epigraph(y) && y[3] == 256.0);
}

namespace {

// QuadRow::linearize of an exact epigraph row as it was before T-0819: the products sorted by column, stably, and one
// sum over each column's run.
bool sorted_tangent(const QuadRow& q, const double* x, std::vector<std::pair<Index, double>>& coef, double& rhs) {
  coef.clear();
  std::vector<std::pair<Index, std::pair<double, double>>> terms;
  for (size_t k = 0; k < q.qc.size(); ++k) {
    terms.push_back({q.qi[k], {q.qc[k], x[q.qj[k]]}});
    terms.push_back({q.qj[k], {q.qc[k], x[q.qi[k]]}});
  }
  std::stable_sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  ExactSum side(0.0);
  for (size_t t = 0; t < terms.size();) {
    const Index j = terms[t].first;
    ExactSum d(0.0);
    for (; t < terms.size() && terms[t].first == j; ++t) d.add_product(terms[t].second.first, terms[t].second.second);
    const double v = d.value();
    if (v == 0.0) continue;
    coef.emplace_back(j, v);
    side.add_product(v, x[j]);
  }
  for (size_t k = 0; k < q.qc.size(); ++k) side.add_product(-q.qc[k], x[q.qi[k]], x[q.qj[k]]);
  coef.emplace_back(q.epigraph, -1.0);
  rhs = side.value();
  if (side.value_error() > 0.0) rhs = std::nextafter(rhs, kInf);
  return std::isfinite(rhs) && std::all_of(coef.begin(), coef.end(), [](const auto& e) { return std::isfinite(e.second); });
}

bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

}  // namespace

// The tangent of an exact epigraph row without the sort (T-0819) has the bits of the sorted one, and the row's value
// those of the sum over all monomials, though both leave out the products with a zero: dense and sparse rows,
// the monomials in any order, some of them twice, some cancelled exactly by a later one, points with zeros (of either
// sign) and with values up to 1e9, and products that overflow.
TEST(oa_exact_tangent_is_the_sorted_one) {
  std::mt19937 rng(819);
  auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
  int tangents = 0, refused = 0, rounded = 0, dropped = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const Index n = 1 + pick(trial % 50 == 0 ? 60 : 12);
    const int dense = pick(3), scale = pick(4), zeros = pick(4);
    QuadRow q;
    auto add = [&](Index i, Index j, double c) {
      q.qi.push_back(std::max(i, j)), q.qj.push_back(std::min(i, j)), q.qc.push_back(c);
    };
    auto value = [&](int digits) {
      const double v = (pick(2) ? 1.0 : -1.0) * (1 + pick(1 << 20));
      if (digits == 0) return std::copysign(1.0 + pick(9), v);
      return v / (1 + pick(1000)) * std::pow(10.0, pick(2 * digits) - digits);
    };
    for (Index i = 0; i < n; ++i)
      for (Index j = 0; j <= i; ++j)
        if (dense == 2 || pick(dense == 1 ? 2 : 6) == 0) add(i, j, value(scale));
    if (pick(2))
      for (size_t k = q.qc.size(); k-- > 1;) {
        const size_t h = static_cast<size_t>(pick(static_cast<int>(k) + 1));
        std::swap(q.qi[k], q.qi[h]), std::swap(q.qj[k], q.qj[h]), std::swap(q.qc[k], q.qc[h]);
      }
    const size_t m = q.qc.size();
    for (size_t k = 0; k < m; ++k) {
      const int twice = pick(8);
      if (twice == 0) add(q.qi[k], q.qj[k], value(scale));  // the same monomial again
      if (twice == 1) add(q.qi[k], q.qj[k], -q.qc[k]);      // and one that cancels it
    }
    if (pick(40) == 0 && m > 0) q.qc[0] = 1e300;
    q.epigraph = n, q.idx = {n}, q.val = {-1.0}, q.hi = 0.0, q.exact = true;
    std::vector<double> x(static_cast<size_t>(n) + 1);
    for (double& v : x) {
      const int z = pick(4);
      v = z < zeros ? (pick(2) ? 0.0 : -0.0) : value(scale);
      if (scale == 0 && pick(2)) v *= 1e8 + pick(1000);  // integers whose squares do not fit a double
    }
    std::vector<double> grad(x.size(), 0.0);
    std::vector<std::pair<Index, double>> a, b;
    double ra = 0.0, rb = 0.0;
    const bool got = q.linearize(x.data(), grad, a, ra), want = sorted_tangent(q, x.data(), b, rb);
    REQUIRE(got == want);
    ++(want ? tangents : refused);
    if (!want) continue;  // not finite: there is no cut, and nobody reads the values
    REQUIRE(a.size() == b.size() && same_bits(ra, rb));
    for (size_t k = 0; k < a.size(); ++k) REQUIRE(a[k].first == b[k].first && same_bits(a[k].second, b[k].second));
    ExactSum f(0.0);
    double plain = 0.0;
    for (size_t k = 0; k < q.qc.size(); ++k) {
      f.add_product(q.qc[k], x[q.qi[k]], x[q.qj[k]]);
      plain += q.qc[k] * x[q.qi[k]] * x[q.qj[k]];
    }
    f.add_product(-1.0, x[static_cast<size_t>(n)]);
    REQUIRE(same_bits(q.activity(x.data()), f.value()));  // the row's value, where products with a zero are left out
    rounded += plain != rb;
    dropped += a.size() < x.size();
  }
  CHECK(tangents > 2500 && refused > 0 && rounded > 500 && dropped > 500);
}

// The outer approximation's rounds at a point to be taken end by the objective, not by |eta|: 2 x0^2 - 41 x0 + 210.125 is 0
// at 10.25 with eta = 210.125, and 1e-7 of that is 2.1e-5 (T-0788's second model: 0.5000134583 for 0.5 at the gap 1e-6).
TEST(oa_exact_settles_by_the_objective) {
  MipProblem p;
  p.cost = {-41.0, 1.0};
  p.offset = 210.125;
  p.col_lb.assign(2, -kInf), p.col_ub.assign(2, kInf);
  p.is_int.assign(2, 0);
  QuadRow q;
  q.idx = {1}, q.val = {-1.0}, q.hi = 0.0;
  q.qi = {0}, q.qj = {0}, q.qc = {2.0};
  q.epigraph = 1;
  for (const bool exact : {false, true}) {
    q.exact = exact;
    p.quad_rows = {q};
    const std::vector<double> x = {10.25, 210.125 - 1e-5};
    std::vector<Cut> cuts;
    CHECK(quad_oa_cuts(p, x.data(), 1e-7, cuts) == 0);
    CHECK(quad_oa_cuts(p, x.data(), 1e-7, cuts, 1e-7) == (exact ? 1 : 0));
    const std::vector<double> on = {10.25, 210.125};
    CHECK(quad_oa_cuts(p, on.data(), 1e-7, cuts, 1e-7) == 0);
  }
}

// MILP_MIQP_OA=1 claims no more than it has proven (T-0788): OPTIMAL with the gap closed and the optimum, or another
// status; a point's objective is its own and the bound is not above the optimum.
TEST(oa_exact_no_optimal_with_an_open_gap) {
  milp_test::ScopedEnv env("MILP_MIQP_OA", "1");
  for (const double box : {20.0, 1e4, 1e9}) {
    const Model m = flat_square_model(box);
    SolverParams p = quiet();
    p.node_limit = 10000;
    const SolveResult r = solve(m, p);
    CHECK(r.oa_exact && !r.gap_open);
    if (r.has_solution) {
      CHECK(m.violation(r.x).max() <= 1e-6);
      CHECK(r.objective >= 0.0625 && r.objective == m.exact_objective_value(0, r.x));
    }
    CHECK(r.bound <= 0.0625 + 1e-5);
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, 0.0625, 1e-4);
    CHECK(box > 20.0 || r.status == Status::Optimal);
  }
  // z0 = 1 (cost 0.5) lets x0 <= 392 z0 reach 10.25, where the square is 0.
  ModelBuilder b;
  const Index z = b.add_col("z0", 0.5, 0.0, 1.0, VarType::Integer);
  const Index x = b.add_col("x0", -41.0, 0.0, kInf, VarType::Continuous);
  const Index u = b.add_row("u0", -kInf, 0.0);
  b.add_coef(u, z, -392.0), b.add_coef(u, x, 1.0);
  Model m = b.build();
  m.obj_offset = 210.125;
  m.add_q(x, x, 4.0);
  SolverParams p = quiet();
  p.mip_rel_gap = 1e-6;
  const SolveResult r = solve(m, p);
  REQUIRE(r.status == Status::Optimal);
  CHECK(!r.gap_open);
  CHECK_NEAR(r.objective, 0.5, 1e-6);
  CHECK_NEAR(r.bound, 0.5, 1e-6);
}

// The same where the optimum is 0, so that OPTIMAL may claim 1e-9 only, finer than the node LPs' 1e-6 (T-0788: seed 4402's
// #638 repeated one tangent 200 times at each node, and #82 ended OPTIMAL at 4e-6). The model is #638:
// (2 x0 + x1 / 2 - 3 x2 + x3 - 2 x4 - 3 x5 - 0.75)^2, whose minimum is 0.
TEST(oa_exact_settles_at_an_optimum_of_zero) {
  milp_test::ScopedEnv env("MILP_MIQP_OA", "1");
  const double a[6] = {2.0, 0.5, -3.0, 1.0, -2.0, -3.0};
  const double lo[6] = {0.0, -1e4, 0.0, 0.0, 0.0, -100.0}, hi[6] = {1e9, 1e4, 1.0, 10.0, 1e4, 100.0};
  ModelBuilder b;
  for (int j = 0; j < 6; ++j)
    b.add_col("x" + std::to_string(j), -1.5 * a[j], lo[j], hi[j],
              j == 1 || j == 4 ? VarType::Continuous : VarType::Integer);
  Model m = b.build();
  m.obj_offset = 0.5625;
  for (Index i = 0; i < 6; ++i)
    for (Index j = 0; j <= i; ++j) m.add_q(i, j, 2.0 * a[i] * a[j]);
  SolverParams p = quiet();
  p.node_limit = 5000;
  const SolveResult r = solve(m, p);
  REQUIRE(r.has_solution);
  CHECK(r.oa_exact && !r.gap_open);
  CHECK(r.objective == m.exact_objective_value(0, r.x));
  CHECK(r.objective >= 0.0 && r.objective <= 1e-6);
  CHECK(r.bound <= 1e-9 + r.objective);
}

// An incumbent a hair below the proven bound is re-solved with its integers fixed (MILP_INC_BELOW_BOUND). The re-solved
// point counts with its own objective, not with the tangents' value: by that one -0.9999997675 replaced -0.9999999986
// (optimum -1), and the gap stayed open at the requested 1e-9. qp_fuzz seed 78801 #37 with MILP_MIQP_OA=1 (T-0788).
TEST(oa_exact_keeps_the_better_incumbent) {
  milp_test::ScopedEnv env("MILP_MIQP_OA", "1");
  const double cost[7] = {-5.0, -4.0, 5.0, 3.0, 0.0, -4.0, -1.0}, row[7] = {-2.0, -3.0, 2.0, 0.0, 0.0, -1.0, 0.0};
  const double lo[7] = {-4.0, -kInf, 0.0, 2.0, -3.0, -kInf, -4.0}, hi[7] = {-1.0, kInf, 1.0, 5.0, -1.0, 1.0, 0.0};
  // 1/2 (x0 + x2 - x3 - 2 x4 - x6)^2 + 1/2 x1^2
  const double a[7] = {1.0, 0.0, 1.0, -1.0, -2.0, 0.0, -1.0};
  ModelBuilder b;
  const Index r0 = b.add_row("r0", -kInf, 8.0);
  for (int j = 0; j < 7; ++j) {
    const Index c = b.add_col("x" + std::to_string(j), cost[j], lo[j], hi[j],
                              j == 3 || j == 6 ? VarType::Integer : VarType::Continuous);
    if (row[j] != 0.0) b.add_coef(r0, c, row[j]);
  }
  Model m = b.build();
  for (Index i = 0; i < 7; ++i)
    for (Index j = 0; j <= i; ++j)
      if (a[i] * a[j] != 0.0) m.add_q(i, j, a[i] * a[j]);
  m.add_q(1, 1, 1.0);
  SolverParams p = quiet();
  p.mip_rel_gap = 1e-9;
  const SolveResult r = solve(m, p);
  REQUIRE(r.status == Status::Optimal);
  CHECK(r.oa_exact && !r.gap_open);
  CHECK_NEAR(r.objective, -1.0, 1e-8);
}

// Models on which the outer approximation answered OPTIMAL with a bound beyond its own objective, by rounding in the
// squares of values near 1e9 (4410-241: 0 with the bound 2.546987377; T-0779), also at default settings, where it stands
// in for a barrier that fails at the root. The optima are exact: each objective is a square (t + c)^2, plus 1.5 x2 >= 0
// in 5522-380 and 0.5 x1 >= 0 in 4402-186; 4410-38: c = 15.25, and its rows give t >= 0.875, so 16.125^2. The qpfuzz
// models (qp_fuzz seeds 78801 and 78802, --gap 1e-9): 50 tangent rounds left the point of a leaf with every integer fixed
// above its tangents, the leaf was dropped and the result NUMERIC (T-0788).
TEST(oa_exact_bound_not_beyond_the_objective) {
  struct Case {
    const char* file;
    double gap, optimum;
  };
  const Case cases[] = {{"4402_186", 1e-4, 0.0},          {"4410_241", 1e-4, 0.0},   {"4410_38", 1e-4, 260.015625},
                        {"5521_151", 1e-4, 0.0},          {"5522_380", 1e-9, 0.0},   {"qpfuzz17", 1e-9, -19.1175079823},
                        {"qpfuzz45", 1e-9, 9.5},          {"qpfuzz138", 1e-9, -109.0 / 9.0},
                        {"qpfuzz256", 1e-9, -12.5625}};
  for (const char* oa : {"1", static_cast<const char*>(nullptr)}) {  // the second: default settings (T-0792)
    milp_test::ScopedEnv env("MILP_MIQP_OA", oa);
    env.set("MILP_OA_EXACT", nullptr);
    for (const Case& c : cases) {
      const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0788_" + c.file + ".mps");
      SolverParams p = quiet();
      p.mip_rel_gap = c.gap;
      const SolveResult r = solve(m, p);
      const double scale = std::max(1.0, std::abs(c.optimum)), sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK(!r.gap_open);
      CHECK_NEAR(r.objective, c.optimum, 1e-7 * scale);
      CHECK(sense * (r.bound - r.objective) <= 1e-8 * scale);
      CHECK(sense * (r.bound - c.optimum) <= 1e-7 * scale);
    }
  }
}

// MILP_OA_EXACT: on when unset (T-0792), with MILP_MIQP_OA=1 and without (quadratic rows beside a quadratic objective go
// the same way); 0 turns it off.
TEST(oa_exact_switch) {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, -5.0, 5.0, VarType::Integer);
  const Index y = b.add_col("y", 1.0, -5.0, 5.0, VarType::Continuous);
  const Index c = b.add_row("disc", -kInf, 4.0);
  Model m = b.build();
  m.add_q(x, x, 2.0), m.add_q(y, x, 1.0), m.add_q(y, y, 2.0);
  m.add_qrow(c, x, x, 1.0), m.add_qrow(c, y, y, 1.0);
  double obj[3] = {0.0, 0.0, 0.0};
  const char* value[3] = {nullptr, "0", "1"};
  for (int k = 0; k < 3; ++k) {
    milp_test::ScopedEnv env("MILP_OA_EXACT", value[k]);
    const SolveResult r = solve(m, quiet());
    REQUIRE(r.status == Status::Optimal);
    CHECK(r.oa_exact == (k != 1));
    obj[k] = r.objective;
  }
  CHECK(obj[0] == obj[2]);
  CHECK_NEAR(obj[1], obj[0], 1e-4);
  milp_test::ScopedEnv env("MILP_MIQP_OA", "1");
  CHECK(solve(m, quiet()).oa_exact);
  env.set("MILP_OA_EXACT", "0");
  CHECK(!solve(m, quiet()).oa_exact);
}

// MILP_OA_PROOF (T-0839; on by default since T-0993, nothing set here): big-M rows of 1e9 fail the root's barrier, and the
// outer approximation that takes over closed the leaf with the optimum on an unproven "primal infeasible" of the conic
// method. Shrunk from the models of T-0831's review (9101-397, 9101-834, 9103-828) and, the last, from the same generator
// with lower bounds. Without the switch they end INFEASIBLE, OPTIMAL 1.9525, OPTIMAL 2.75 and OPTIMAL -0.4375, which is the
// known issue and not asserted.
TEST(oa_proof_big_m_leaves) {
  const milp_test::ScopedEnv env("MILP_OA_PROOF", nullptr);
  struct Case {
    const char* text;
    double optimum;
  };
  const Case cases[] = {
      {"Minimize\n obj: - x1 + z1 + [ 0.25 x0 ^2 ] / 2\nSubject To\n r0: x0 + 1000000000 z0 <= 1000000000\n"
       " r1: x1 + 1000000000 z1 <= 1000000000\n r2: x1 - 1000000000 z1 <= 0\n cap: x0 + x1 <= 1\n need: x0 + x1 >= 0.4375\n"
       "Bounds\n x0 <= 0.5\n x1 <= 0.05\n z0 <= 1\n z1 <= 1\nGenerals\n z0 z1\nEnd\n",
       0.02392578125},
      {"Minimize\n obj: x1 + z2 + [ 2 x0 ^2 ] / 2\nSubject To\n r0: x1 + 1000000000 z0 <= 1000000000\n"
       " r1: x0 - 1000000000 z1 <= 0\n r2: x1 - 1000000000 z2 <= 0\n cap: x0 + x1 <= 1\n need: x0 + x1 >= 1\n"
       "Bounds\n x0 <= 1\n x1 <= 0.05\n z0 <= 1\n z1 <= 1\n z2 <= 1\nGenerals\n z0 z1 z2\nEnd\n",
       1.0},
      {"Minimize\n obj: - x1 + 3.75 z0 + 0.625 z1 + [ 2 x2 ^2 ] / 2\nSubject To\n r0: x0 + 1000000000 z0 <= 1000000000\n"
       " r1: x1 - 1000000000 z0 <= 0\n r2: x2 - 1000000000 z1 <= 0\n cap: x0 + x1 + x2 <= 5\n"
       " need: x0 + x1 + x2 >= 0.4375\nBounds\n x0 <= 0.05\n x1 <= 1\n x2 <= 0.5\n z0 <= 1\n z1 <= 1\n"
       "Generals\n z0 z1\nEnd\n",
       0.77515625},
      // A column with a lower bound, 0.25 <= x0: its tangents' rows have a positive side.
      {"Minimize\n obj: - x1 + 0.25 z0 - z1 + [ 2 x0 ^2 ] / 2\nSubject To\n r0: x0 - 1000000000 z0 <= 0\n"
       " r1: x1 + 1000000000 z1 <= 1000000000\n cap: x0 + x1 <= 1\n need: x0 + x1 >= 0\n"
       "Bounds\n 0.25 <= x0 <= 1\n x1 <= 1\n z0 <= 1\n z1 <= 1\nGenerals\n z0 z1\nEnd\n",
       -0.6875}};
  for (const Case& c : cases) {
    const Model m = read_lp_string(c.text);
    SolverParams p = quiet();
    p.mip_rel_gap = 1e-6;
    p.presolve = false;
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, c.optimum, 1e-6);
    CHECK(r.bound <= c.optimum + 1e-6);
    CHECK(m.violation(r.x).max() <= 1.01e-6);
  }
}

namespace {

// The direction's verdict for a model without quadratic rows, and the direction or the point v of the tangent.
QuadRay ray_of(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return quad_ray(p, p.num_rows(), &p.Q, p.col_lb, p.col_ub, {}, 10.0);
}

}  // namespace

// MILP_QUAD_RAY (T-0800): a direction counts only with Q d = 0 and c^T d < 0 on the data, and inside the recession cones.
TEST(quad_ray_verdicts) {
  // min q/2 x^2 - x + c y, y - x >= 0 (row r), y free.
  const auto model = [](double q, double c, double ub) {
    ModelBuilder b;
    b.add_col("x", -1.0, -kInf, ub);
    b.add_col("y", c, -kInf, kInf);
    const Index r = b.add_row("r", 0.0, kInf);
    b.add_coef(r, 0, -1.0);
    b.add_coef(r, 1, 1.0);
    Model m = b.build();
    if (q != 0.0) m.add_q(0, 0, q);
    return m;
  };
  const QuadRay up = ray_of(model(0.0, 0.5, kInf));  // (1, 1) costs -1/2
  CHECK(up.verdict == QuadRay::Proven);
  REQUIRE(up.d.size() == 2);
  CHECK(up.d[0] > 0.0 && up.d[1] >= up.d[0] && -up.d[0] + 0.5 * up.d[1] < 0.0);
  CHECK(ray_of(model(0.0, 0.5, 10.0)).verdict == QuadRay::None);   // x stops at its bound
  CHECK(ray_of(model(0.0, 1.0, kInf)).verdict == QuadRay::None);   // (1, 1) costs 0
  CHECK(ray_of(model(1e-9, 0.5, kInf)).verdict == QuadRay::None);  // the slightest curvature ends it
  CHECK(ray_of(model(1.0, -1.0, kInf)).verdict == QuadRay::Proven);  // y alone, x = 0
  // min (x - y)^2 + x - y, both free: flat along (1, 1), where the cost is 0.
  ModelBuilder b;
  b.add_col("x", 1.0, -kInf, kInf);
  b.add_col("y", -1.0, -kInf, kInf);
  Model m = b.build();
  m.add_q(0, 0, 2.0), m.add_q(1, 0, -2.0), m.add_q(1, 1, 2.0);
  CHECK(ray_of(m).verdict == QuadRay::None);
  m.obj[1] = -1.5;
  CHECK(ray_of(m).verdict == QuadRay::Proven);
  // min (x - y - 1e7)^2 - y / 8: the costs are 2e7, and (1, 1) falls by 1/8, below an LP's dual tolerance beside them.
  m.obj = {-2e7, 2e7 - 0.125};
  const QuadRay small = ray_of(m);
  CHECK(small.verdict == QuadRay::Proven);
  REQUIRE(small.d.size() == 2);
  CHECK(small.d[0] > 0.0 && small.d[0] == small.d[1]);
  m.obj[1] = 2e7;  // bounded, the tangent at x - y = 1e7
  const QuadRay none = ray_of(m);
  CHECK(none.verdict == QuadRay::None);
}

// The tangent at the point that the direction LP's duals give bounds the linear relaxation by itself, in any units.
TEST(quad_ray_tangent_bounds_the_relaxation) {
  for (const double unit : {1.0, 1e6, 1e-6}) {
    // min 1/2 (unit x)^2 - 3 unit x as eta - 3 unit x: the minimum is at x = 3 / unit.
    MipProblem p;
    ModelBuilder b;
    b.add_col("x", -3.0 * unit, -kInf, kInf);
    b.add_col("eta", 1.0, -kInf, kInf);
    REQUIRE(MipProblem::from_model(b.build(), &p));
    QuadRow q;
    q.qi = {0}, q.qj = {0}, q.qc = {0.5 * unit * unit};
    q.idx = {1}, q.val = {-1.0}, q.hi = 0.0, q.epigraph = 1;
    p.quad_rows.push_back(q);
    const QuadRay ray = quad_ray(p, p.num_rows(), nullptr, p.col_lb, p.col_ub, {}, 10.0);
    REQUIRE(ray.verdict == QuadRay::None);
    REQUIRE(ray.at.size() == 1 && ray.at[0].size() == 2);
    CHECK_NEAR(ray.at[0][0] * unit, 3.0, 1e-6);
    const int added = bounding_tangents(p, ray, {}, 0);
    CHECK(added == 3 && p.num_rows() == 3);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    REQUIRE(lp.solve(LpOptions()) == LpStatus::Optimal);
    CHECK_NEAR(lp.objective(), -4.5, 1e-5);
  }
}

// Sums of squares with free and one-sided columns, from T-0779's review (free415 and free370: optima 0 within the gap) and
// T-0799 (mixed124: -35.77663369). The MIQP root fails, and the outer approximation took its linear relaxation's ray for
// the model's: UNBOUNDED with MILP_QUAD_RAY=0. By default (T-0857) never, and an OPTIMAL must be one (free415 ends at its
// limit).
TEST(quad_ray_bounded_models_are_not_unbounded) {
  milp_test::ScopedEnv env("MILP_QUAD_RAY", nullptr);
  struct Case {
    const char* file;
    double optimum, tol;
  };
  for (const Case& c : {Case{"free415", 0.0, 1e-3}, Case{"free370", 0.0, 1e-3}, Case{"mixed124", -35.77663369, 1e-2}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0800_" + c.file + ".mps");
    SolverParams p = quiet();
    p.time_limit = 2.0;
    const SolveResult r = solve(m, p);
    CHECK(r.status != Status::Unbounded && r.status != Status::InfeasibleOrUnbounded && r.status != Status::Infeasible);
    REQUIRE(r.has_solution);
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, c.optimum, c.tol);
    CHECK(r.bound <= c.optimum + c.tol);
    milp_test::ScopedEnv off("MILP_QUAD_RAY", "0");
    // mixed124 is right with MILP_COL_UNIT_QUAD=1 alone (T-0798): the old answer needs both off, whatever the default.
    milp_test::ScopedEnv unit("MILP_COL_UNIT_QUAD", "0");
    CHECK(solve(m, p).status == Status::Unbounded);
  }
}

// A quadratic row with data of 1e4 and points of 1e9 (T-0857, the generator of T-0800's review; optima in rational
// arithmetic). With MILP_QUAD_RAY=0 all three are UNBOUNDED where products and sums are fused (arm64, x86 with FMA) and
// two of them on plain x86: which of the old answers is wrong is rounding, that one is at least is not. conic10: the conic
// method's claim refused, and the outer approximation's point missed the row by 8.6 (now brought back). start86: a first
// point that missed the row bounded the search from below, INFEASIBLE. round125: OPTIMAL -0.00123 at a point that missed
// the row by 33, within 4 ulp of its terms.
TEST(quad_ray_rows_with_points_far_out) {
  milp_test::ScopedEnv env("MILP_QUAD_RAY", nullptr);
  milp_test::ScopedEnv point("MILP_QC_POINT", nullptr);
  struct Case {
    const char* file;
    double optimum;
    bool optimal;
  };
  int unbounded_without = 0;
  for (const Case& c : {Case{"conic10", 67741130.25, true}, Case{"start86", 0.0, false}, Case{"round125", 0.0, false}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0857_" + c.file + ".mps");
    SolverParams p = quiet();
    p.mip_rel_gap = 1e-4;
    p.time_limit = 10.0;
    const SolveResult r = solve(m, p);
    const bool no_answer = r.status == Status::NumericalError || r.status == Status::TimeLimit;
    CHECK(r.status == Status::Optimal || (no_answer && !c.optimal));
    if (r.status == Status::Optimal) {
      const double tol = std::max(1e-6, 1e-4 * std::abs(c.optimum));
      CHECK(r.objective >= c.optimum - 1e-6 && r.objective <= c.optimum + tol);
      CHECK(r.bound <= c.optimum + 1e-6 * std::max(1.0, std::abs(c.optimum)));
      CHECK(quad_point_miss(m, r.x).miss <= 1e-6);
    }
    milp_test::ScopedEnv off("MILP_QUAD_RAY", "0");
    unbounded_without += solve(m, p).status == Status::Unbounded;
  }
  CHECK(unbounded_without >= 1);
}

// min (x - 2 y - 1)^2 + (z - 3)^2 - x + y, x and y integer, x >= 0, y free: along (2, 1, 0) the squares stand still and the
// cost falls by 1 a step. UNBOUNDED on both routes, with the switch on as without it.
TEST(quad_ray_keeps_an_unbounded_model) {
  ModelBuilder b;
  b.add_col("x", -1.0 - 2.0, 0.0, kInf, VarType::Integer);
  b.add_col("y", 1.0 + 4.0, -kInf, kInf, VarType::Integer);
  b.add_col("z", -6.0, -kInf, 10.0);
  const Index c = b.add_row("c", -1.0, kInf);  // x - y >= -1: the direction gains 1
  b.add_coef(c, 0, 1.0);
  b.add_coef(c, 1, -1.0);
  Model m = b.build();
  m.add_q(0, 0, 2.0), m.add_q(1, 0, -4.0), m.add_q(1, 1, 8.0), m.add_q(2, 2, 2.0);
  for (const char* ray : {"0", static_cast<const char*>(nullptr)}) {  // off, and the default
    milp_test::ScopedEnv env("MILP_QUAD_RAY", ray);
    CHECK(solve(m, quiet()).status == Status::Unbounded);
    milp_test::ScopedEnv oa("MILP_MIQP_OA", "1");
    CHECK(solve(m, quiet()).status == Status::Unbounded);
  }
}

// MILP_QUAD_DESCENT (T-0818): what signs alone close, and what they leave to quad_ray.
TEST(quad_descent_by_signs) {
  // min -x + c y + q/2 x^2 with a row lo <= a x + b y <= hi.
  struct Side {
    double a, b, lo, hi;
  };
  const auto none = [](double q, double c, const Side& s, double xl, double xu, double yl, double yu) {
    ModelBuilder b;
    b.add_col("x", -1.0, xl, xu);
    b.add_col("y", c, yl, yu);
    const Index r = b.add_row("r", s.lo, s.hi);
    b.add_coef(r, 0, s.a);
    b.add_coef(r, 1, s.b);
    Model m = b.build();
    if (q != 0.0) m.add_q(0, 0, q);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    std::vector<double> lo, hi;
    const bool closed = no_descent_by_signs(p, p.Q, lo, hi);
    // Closed by signs is closed for the LP as well, and the box it leaves changes no verdict of the LP.
    const QuadRay whole = quad_ray(p, p.num_rows(), &p.Q, p.col_lb, p.col_ub, {}, 10.0);
    const QuadRay boxed = quad_ray(p, p.num_rows(), &p.Q, lo, hi, {}, 10.0);
    CHECK(whole.verdict == boxed.verdict);
    if (closed) CHECK(whole.verdict == QuadRay::None);
    return closed;
  };
  const Side budget{1.0, 1.0, -kInf, 1.0}, over{1.0, 1.0, 1.0, kInf}, tied{1.0, -1.0, 0.0, 0.0}, flipped{-1.0, -1.0, -1.0, kInf};
  CHECK(none(0.0, 0.0, budget, 0.0, 5.0, -kInf, kInf));       // x is bounded
  CHECK(none(0.0, 0.0, budget, 0.0, kInf, 0.0, kInf));        // a budget over columns >= 0
  CHECK(none(0.0, 0.0, flipped, 0.0, kInf, 0.0, kInf));       // the same with the signs turned
  CHECK(!none(0.0, 0.0, over, 0.0, kInf, 0.0, kInf));         // the other side does not hold x
  CHECK(!none(0.0, 0.0, budget, 0.0, kInf, -kInf, kInf));     // y makes up for x
  CHECK(none(1e-9, 0.0, budget, -kInf, kInf, -kInf, kInf));   // the slightest curvature holds x
  CHECK(!none(1e-9, 1.0, budget, -kInf, kInf, -kInf, kInf));  // but not y
  CHECK(none(0.0, 0.0, tied, 0.0, kInf, 0.0, 7.0));           // x = y, y bounded
  CHECK(none(1.0, 1.0, tied, -kInf, kInf, -kInf, kInf));      // x held by its square, and y by x
  CHECK(!none(0.0, 2.0, tied, -kInf, kInf, -kInf, kInf));     // both can fall together
}

// Unbounded convex models answered OPTIMAL at the first point: the reduced costs of their free columns are 0 within the
// tolerance (terms of 1e7, a fall of 1/8 a step). plant137: integer columns, T-0800's generator; cont48: continuous.
TEST(quad_descent_unbounded_is_not_optimal) {
  for (const char* file : {"plant137", "cont48"}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0818_" + file + ".mps");
    milp_test::ScopedEnv env("MILP_QUAD_DESCENT", "1");
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet();
      p.presolve = presolve;
      const SolveResult r = solve(m, p);
      CHECK(r.status == Status::Unbounded);
      REQUIRE(r.has_solution);
      CHECK(m.violation(r.x).max() <= 1e-6);
      CHECK(r.bound == -kInf);
      CHECK_NEAR(r.objective, m.objective_value(r.x), 1e-9 * std::abs(r.objective));
    }
  }
}

// Convex models that are unbounded though no straight direction falls (T-0857): min x with x^2 <= y, y free, along (-t, t^2).
// UNBOUNDED by default as with MILP_QUAD_RAY=0. One bound, or the smallest price on the column that gives the room, ends it.
TEST(quad_ray_curves) {
  struct Square {
    Index x, y;  // x^2 <= y + 4
  };
  struct Case {
    std::vector<double> cost, lb, ub;
    std::vector<Square> squares;
    bool unbounded;
  };
  const double inf = kInf;
  const std::vector<Case> cases = {
      {{1, 0}, {-inf, -inf}, {inf, inf}, {{0, 1}}, true},
      {{1, 0}, {-inf, -inf}, {inf, 1e6}, {{0, 1}}, false},
      {{1, 1e-3}, {-inf, -inf}, {inf, inf}, {{0, 1}}, false},
      {{1, -1e-3}, {-inf, -inf}, {inf, inf}, {{0, 1}}, true},  // y itself: a direction
      {{1, 0, 0}, {-inf, 0, 0}, {inf, inf, inf}, {{0, 1}, {1, 2}}, true},  // t, t^2, t^4
      {{1, 0, 0}, {-inf, 0, 0}, {inf, inf, inf}, {{1, 2}, {0, 1}}, true},
      {{1, 0, 0}, {-inf, 0, 0}, {inf, inf, 50}, {{0, 1}, {1, 2}}, false},
      {{1, 0, 0}, {-inf, 0, 0}, {inf, inf, inf}, {{0, 1}, {0, 2}}, true},
      {{1, 0, 0}, {-inf, 0, 0}, {inf, inf, 50}, {{0, 1}, {0, 2}}, false},
  };
  milp_test::ScopedEnv env("MILP_QUAD_RAY", nullptr);
  for (const Case& c : cases) {
    for (const VarType type : {VarType::Continuous, VarType::Integer}) {
      ModelBuilder b;
      for (size_t j = 0; j < c.cost.size(); ++j) b.add_col("x" + std::to_string(j), c.cost[j], c.lb[j], c.ub[j], type);
      Model m = b.build();
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      for (size_t s = 0; s < c.squares.size(); ++s) {
        const auto [x, y] = c.squares[s];
        QuadRow q;
        q.qi = {x}, q.qj = {x}, q.qc = {1.0};
        q.idx = {y}, q.val = {-1.0}, q.hi = 4.0;
        p.quad_rows.push_back(q);
      }
      const QuadRay ray = quad_ray(p, p.num_rows(), nullptr, p.col_lb, p.col_ub, {}, 10.0);
      CHECK(ray.verdict == (c.unbounded ? QuadRay::Proven : QuadRay::None));
      CHECK(ray.curve == (c.unbounded && c.cost[1] == 0.0));
      if (c.unbounded) {
        REQUIRE(ray.d.size() == c.cost.size());
        double fall = 0.0;
        for (size_t j = 0; j < c.cost.size(); ++j) fall += c.cost[j] * ray.d[j];
        CHECK(fall < 0.0);
      }
    }
  }
}

// min (x - y)^2 - x with x and y integer falls along (1, 1). Where no point is feasible that is INFEASIBLE, and a
// maximization's bound is +inf. A bound on y ends it: the optimum is as without the switch.
TEST(quad_descent_needs_a_feasible_point) {
  const auto model = [](double rhs, double ub) {
    ModelBuilder b;
    b.add_col("x", -1.0, -kInf, kInf, VarType::Integer);
    b.add_col("y", 0.0, -kInf, ub, VarType::Integer);
    const Index r = b.add_row("r", rhs, rhs);  // 2 x - 2 y = rhs
    b.add_coef(r, 0, 2.0);
    b.add_coef(r, 1, -2.0);
    Model m = b.build();
    m.add_q(0, 0, 2.0), m.add_q(1, 0, -2.0), m.add_q(1, 1, 2.0);
    return m;
  };
  milp_test::ScopedEnv env("MILP_QUAD_DESCENT", "1");
  CHECK(solve(model(4.0, kInf), quiet()).status == Status::Unbounded);
  CHECK(solve(model(1.0, kInf), quiet()).status == Status::Infeasible);
  Model up = model(4.0, kInf);
  up.sense = ObjSense::Maximize;
  for (double& c : up.obj) c = -c;
  for (double& v : up.q_val) v = -v;
  const SolveResult r = solve(up, quiet());
  CHECK(r.status == Status::Unbounded);
  CHECK(r.bound == kInf);
  const SolveResult held = solve(model(4.0, 10.0), quiet());  // x = 12, y = 10
  CHECK(held.status == Status::Optimal);
  CHECK_NEAR(held.objective, 4.0 - 12.0, 1e-6);
}

// Quadratic rows: rows148 (T-0856's plant-a1-148) falls along a direction, and the conic method ended "optimal (reduced
// accuracy)" at 7.5e8 (6.2e8 without fused multiply-adds); the curve model (T-0857's 85714-153) falls along a curve only,
// and the search closed on tangents that bounded its relaxation (OPTIMAL -1000.77; NUMERIC since T-0723, below). Both
// UNBOUNDED with the switch; the priced and the bounded ones keep their optimum. (Not plant-a1-106: without fused
// multiply-adds, as on Linux, the conic method calls it primal infeasible, T-0856's fault, and no OPTIMAL is left to ask
// about.)
TEST(quad_descent_on_quadratic_rows) {
  milp_test::ScopedEnv env("MILP_QUAD_DESCENT", "1");
  const Model rows148 = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0818_rows148.mps");
  const std::string rows =
      " q0: - 1 x1 + 2 x2 - 2 x4 + [ 9 x0 ^2 - 18 x0 * x2 + 18 x0 * x3 + 9 x2 ^2 - 18 x2 * x3 + 10 x3 ^2 ] <= 40\n"
      " q1: - 6 x0 + 20 x2 + 19 x3 + 12 x4 + [ 2 x0 ^2 - 8 x0 * x2 - 6 x0 * x3 - 4 x0 * x4 + 10 x2 ^2 + 18 x2 * x3"
      " + 12 x2 * x4 + 9 x3 ^2 + 12 x3 * x4 + 4 x4 ^2 ] <= 15\n"
      " q2: 9 x0 + 2 x1 + 10 x2 - 23 x3 + 23 x4 + [ x0 ^2 + 2 x0 * x2 - 4 x0 * x3 + 4 x0 * x4 + x2 ^2 - 4 x2 * x3"
      " + 4 x2 * x4 + 4 x3 ^2 - 8 x3 * x4 + 4 x4 ^2 ] <= 178\n"
      " q3: - 10 x0 + 10 x2 + 2 x3 + [ 9 x0 ^2 - 18 x0 * x2 + 9 x2 ^2 ] <= 55\n"
      "Bounds\n -inf <= x0 <= 11\n x1 free\n -inf <= x2 <= 7\n -inf <= x3 <= 5\n x4 free\nEnd\n";
  const std::string head = "Minimize\n obj: - 2 x0 + 2 x2\nSubject To\n";
  const Model curve = read_lp_string(head + rows);
  const auto falls = [](const Model& m) {
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Unbounded);
    REQUIRE(r.has_solution);
    // Summed exactly, within 1e-6 and 4 ulp of the row's largest term, as the solver takes a point: rows148's has terms of
    // 6e10, whose ulp is 7.6e-6. Which point it is depends on the build's rounding (T-1014: vectorized sums do not fuse,
    // UBSan's build does not vectorize): misses of 7e-10 to 6e-6, where the plain sum of Model::violation is off by an ulp.
    CHECK(quad_point_miss(m, r.x).holds);
  };
  falls(rows148);
  // The curve model's LPs on tangents have a range repair refused. Since T-0723 (MILP_LP_REFUSED_BOUND=3) they give no
  // bound, so the search does not close on them: it ends NUMERIC with the bound -inf, and the switch asks an OPTIMAL only.
  if (DualSimplex::refused_bound_mode() >= 2) {
    const SolveResult r = solve(curve, quiet());
    CHECK(r.status == Status::NumericalError || r.status == Status::Unbounded);
    CHECK(r.bound == -kInf);
  }
  struct RefusedBoundOff {
    RefusedBoundOff() { DualSimplex::set_refused_bound(0); }
    ~RefusedBoundOff() { DualSimplex::set_refused_bound(-1); }
  };
  {
    const RefusedBoundOff old;
    const milp_test::ScopedEnv sides("MILP_OA_SIDE_EXACT", "0");  // (on by default since T-1317: NUMERIC, no point)
    falls(curve);
  }
  const SolveResult priced = solve(
      read_lp_string("Minimize\n obj: x + 0.001 y\nSubject To\n q: [ x ^2 ] - y <= 0\nBounds\n x free\n y free\nEnd\n"),
      quiet());
  CHECK(priced.status == Status::Optimal);
  CHECK_NEAR(priced.objective, -250.0, 1e-3);
  // curve.py's closed twin: x1 - 2 x2 + 2 x4 <= 998 ends q0's room, and no direction or curve is left (rational test).
  const SolveResult h = solve(read_lp_string(head + " r0: x1 - 2 x2 + 2 x4 <= 998\n" + rows), quiet());
  CHECK(h.status == Status::Optimal);
  CHECK_NEAR(h.objective, -7.241376199, 1e-6);
}

// The same through solve(), with linear rows, a turned square and an integer column; and bounded ones.
TEST(quad_ray_curves_solved) {
  const auto solved = [](const char* text) { return solve(read_lp_string(text), quiet()); };
  const char* unbounded[] = {
      "Minimize\n obj: x\nSubject To\n q: [ x ^2 ] - y <= 0\nBounds\n x free\n y free\nEnd\n",
      "Minimize\n obj: x + w\nSubject To\n q: [ x ^2 + 2 x * w + 2 w ^2 ] - y - z <= 10\n r: y - z <= 3\n"
      "Bounds\n x free\n w free\nEnd\n",
      "Minimize\n obj: x + [ w ^2 ] / 2\nSubject To\n q: [ x ^2 + w ^2 ] - y <= 4\nBounds\n x free\n w free\nEnd\n",
      "Maximize\n obj: x + n\nSubject To\n q: [ x ^2 + n ^2 ] - y <= 4\nBounds\n x free\n 0 <= n <= 7\nGeneral\n n\nEnd\n",
  };
  for (const char* text : unbounded) {
    for (const char* ray : {"0", static_cast<const char*>(nullptr)}) {
      milp_test::ScopedEnv env("MILP_QUAD_RAY", ray);
      CHECK(solved(text).status == Status::Unbounded);
    }
  }
  milp_test::ScopedEnv env("MILP_QUAD_RAY", nullptr);
  // The first tangents bound the relaxation of these, so the search itself never asks: OPTIMAL -4700, -3999 and NUMERIC.
  const char* far_out[] = {
      "Minimize\n obj: x1 + 2 x2\nSubject To\n q0: - 7 x0 - x1 + [ 9 x0 ^2 ] <= 143968017\n"
      " q1: - 2 x0 + 1000 x1 + 2000 x2 + [ 2 x1 ^2 + 8 x1 * x2 + 8 x2 ^2 ] <= 39472005\n"
      " q2: - x0 + 800 x1 + 1600 x2 + [ x1 ^2 + 4 x1 * x2 + 4 x2 ^2 ] <= 20996002\n"
      "Bounds\n 3990 <= x0\n x1 free\n -inf <= x2 <= 103\nEnd\n",
      "Minimize\n obj: - 2 x0 - x1 - x2\nSubject To\n q0: 6 x0 - 3 x1 + [ 18 x0 ^2 ] <= 648060012\n"
      " q1: - 403 x0 - 200 x1 - 200 x2 + [ 4 x0 ^2 + 4 x0 * x1 + 4 x0 * x2 + x1 ^2 + 2 x1 * x2 + x2 ^2 ] <= 15174212\n"
      "Bounds\n 5998 <= x0\n -8008 <= x1\n x2 free\nEnd\n",
      "Minimize\n obj: x0 + 2 x1\nSubject To\n r0: 2 x2 <= 202\n q0: x0 - x1 - 3 x2 + [ x2 ^2 ] <= 13698\n"
      " q1: - x1 - 4 x2 + [ 9 x2 ^2 ] <= 93617\n"
      " q2: 198 x0 + 396 x1 + 2 x2 + [ 2 x0 ^2 + 8 x0 * x1 + 8 x1 ^2 ] <= 126575273\n"
      " q3: 600 x0 + 1200 x1 + 3 x2 + [ x0 ^2 + 4 x0 * x1 + 4 x1 ^2 ] <= 59277339\n"
      "Bounds\n x0 free\n -4008 <= x1\n x2 free\nEnd\n",
  };
  for (const char* text : far_out) {
    const Status s = solved(text).status;  // the last one's points miss a row by more than 1e-6 at terms of 1e8
    CHECK(s == Status::Unbounded || (text == far_out[2] && s == Status::InfeasibleOrUnbounded));
  }
  // The search for any point has objective 0: no incumbent of the model.
  SolverParams traced = quiet();
  traced.trace_incumbents = true;
  for (const IncumbentEvent& e : solve(read_lp_string(far_out[2]), traced).incumbent_trace) CHECK(e.objective != 0.0);
  const SolveResult priced = solved(
      "Minimize\n obj: x + 0.001 y\nSubject To\n q: [ x ^2 ] - y <= 0\nBounds\n x free\n y free\nEnd\n");
  CHECK(priced.status == Status::Optimal);
  CHECK_NEAR(priced.objective, -250.0, 1e-3);
  const SolveResult empty = solved(
      "Minimize\n obj: x\nSubject To\n q: [ x ^2 ] - y <= 0\n e: [ z ^2 ] <= -1\nBounds\n x free\n y free\n z free\nEnd\n");
  CHECK(empty.status == Status::Infeasible || empty.status == Status::InfeasibleOrUnbounded);
}

TEST(quad_ray_point_of_a_proven_way_down) {
  // T-0868: quad_ray proves the way down of these, the search has no point that holds (INF_OR_UNBD). With
  // MILP_QUAD_RAY_POINT the search without the objective gives one: its point brought back onto the rows (v1large-40
  // misses the quadratic row by 1.4e8 there; far_out[2] of quad_ray_curves_solved by 1e-4), or, where that search has none
  // (v4large-294: its root's LP point is dropped, NUMERIC), the bounds' point nearest 0 brought back.
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const std::vector<Model> models = {
      read_mps(dir + "t0868_plant_v1large_40.mps"), read_mps(dir + "t0868_plant_v4large_294.mps"),
      read_lp_string("Minimize\n obj: x0 + 2 x1\nSubject To\n r0: 2 x2 <= 202\n q0: x0 - x1 - 3 x2 + [ x2 ^2 ] <= 13698\n"
                     " q1: - x1 - 4 x2 + [ 9 x2 ^2 ] <= 93617\n"
                     " q2: 198 x0 + 396 x1 + 2 x2 + [ 2 x0 ^2 + 8 x0 * x1 + 8 x1 ^2 ] <= 126575273\n"
                     " q3: 600 x0 + 1200 x1 + 3 x2 + [ x0 ^2 + 4 x0 * x1 + 4 x1 ^2 ] <= 59277339\n"
                     "Bounds\n x0 free\n -4008 <= x1\n x2 free\nEnd\n")};
  milp_test::ScopedEnv ray("MILP_QUAD_RAY", nullptr);
  for (const Model& m : models) {
    for (const char* on : {"0", "1", "2", static_cast<const char*>(nullptr)}) {  // unset: 3 since T-1325
      milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", on);
      // With exact sides (the default since T-1317) a model has a point that holds without the switch.
      if (on && on[0] == '0') env.set("MILP_OA_SIDE_EXACT", "0");
      const SolveResult r = solve(m, quiet());
      if (on && on[0] == '0') {
        CHECK(r.status == Status::InfeasibleOrUnbounded);  // as before
        continue;
      }
      CHECK(r.status == Status::Unbounded);
      REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
      CHECK(quad_point_miss(m, r.x).holds);
    }
  }
  // Infeasible models stay so. The first has no point to bring back; the second (T-0856's inf-a1-166, its quadratic row
  // missed by 1e-6 at least) a way down, along which the search's point (x of 4e11, terms of 1e23) misses the row by 110,
  // within 4 ulp of its terms: no point within 1e-6.
  milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", "1");
  const Model empty = read_lp_string(
      "Minimize\n obj: x\nSubject To\n q: [ x ^2 ] - y <= 0\n e: [ z ^2 ] <= -1\nBounds\n x free\n y free\n z free\nEnd\n");
  for (const char* on : {"1", "2"}) {
    env.set("MILP_QUAD_RAY_POINT", on);
    for (const Model& m : {empty, read_mps(dir + "t0868_inf_a1_166.mps")}) {
      const Status s = solve(m, quiet()).status;
      CHECK(s == Status::Infeasible || s == Status::InfeasibleOrUnbounded);
    }
  }
}

TEST(quad_ray_point_is_judged) {
  // T-1010, MILP_QUAD_RAY_POINT=2: infeasible models (exact certificates) with a proven way down that were UNBOUNDED at a
  // point of the search that misses the quadratic row by 6.1e3, 3.8e8 and 1.6e7, within a tolerance relative to its terms.
  // No point holds, and the multipliers of the conic method without the objective prove that there is none (the method
  // itself ends in a numerical error on the first two). At 0 and 1 the fault shows without exact sides only
  // (MILP_OA_SIDE_EXACT, on by default since T-1317).
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  int wrong_before = 0, proven = 0;
  for (const char* on : {"0", "1", "2"}) {
    milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", on);
    if (on[0] != '2') env.set("MILP_OA_SIDE_EXACT", "0");
    for (const Model& m : {read_mps(dir + "t1010_inf_r993_156.mps"), read_mps(dir + "t1010_inf_r993_270.mps"),
                           read_lp(dir + "t1010_inf_9561_76.lp")}) {
      const SolveResult r = solve(m, quiet());
      if (on[0] != '2') {
        wrong_before += r.status == Status::Unbounded;
        continue;
      }
      CHECK(r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded);
      CHECK(!r.has_solution);
      proven += r.status == Status::Infeasible;
    }
  }
  std::printf("  UNBOUNDED at 0 and 1, of 6: %d; proven infeasible at 2, of 3: %d\n", wrong_before, proven);
  CHECK(proven > 0);
  // Without the conic method nothing proves it: no answer, and not UNBOUNDED.
  milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", "2");
  env.set("MILP_CONIC", "0");
  const Status s = solve(read_mps(dir + "t1010_inf_r993_156.mps"), quiet()).status;
  CHECK(s != Status::Unbounded && s != Status::Optimal);
}

TEST(quad_ray_point_keeps_a_right_unbounded) {
  // T-1298: unbounded models that are feasible only just (planted: the least of the quadratic row's part over the linear row
  // is its side). The search's point misses the row, and neither the search without the objective nor the bounds' point
  // gives one that holds; at MILP_QUAD_RAY_POINT=2 the answer fell from UNBOUNDED to INF_OR_UNBD. Now the point that
  // refutes infeasibility (it misses the row by 46 and 0.003) is moved to where the row is least, and holds there. The twins
  // with a lower side stay infeasible. In the third the point where the row is least still misses by the rounding of its large
  // values, and is settled by a column with a finer spacing.
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  for (const char* set : {"0", "2"}) {
    const bool on = set[0] == '2';
    milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", set);
    for (const char* name : {"t1298_free_4.lp", "t1298_free_17.lp", "t1298_free_1298777_9.lp"}) {
      const Model m = read_lp(dir + name);
      const SolveResult r = solve(m, quiet());
      CHECK(r.status == Status::Unbounded);
      REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
      if (on) CHECK(quad_point_miss(m, r.x).miss <= 1e-6);
    }
    for (const char* name : {"t1298_inf_4.lp", "t1298_inf_17.lp"}) {
      const Status s = solve(read_lp(dir + name), quiet()).status;
      CHECK(s == Status::Infeasible || (!on && s == Status::InfeasibleOrUnbounded));
    }
  }
}

TEST(quad_ray_point_of_a_cone) {
  // T-1323: with a second-order cone the conic method's certificate of a way down was the answer: UNBOUNDED, also where the
  // disc and s have no point in common (w + v is 1.414214 at most). With MILP_QUAD_RAY_POINT=3, the default since T-1325,
  // UNBOUNDED needs a point.
  const auto model = [](const std::string& rows) {
    return read_lp_string("Minimize\n obj: - x\nSubject To\n" + rows + "Bounds\n x free\n w free\n v free\nEnd\n");
  };
  const std::string cone = " q: [ x ^2 - y * z ] <= 0\n", disc = " r: [ w ^2 + v ^2 ] <= 1\n";
  const std::string norm = " q: [ x ^2 + u ^2 - t ^2 ] <= 0\n";  // t >= 0
  const std::string flat = " q: [ x ^2 - 2 x * w + w ^2 ] <= 1\n";  // no cone, and no way down in the disc
  const std::vector<Model> infeasible = {model(cone + disc + " s: w + v >= 1.5\n"), model(cone + disc + " s: w + v >= 1.4143\n"),
                                         model(norm + disc + " s: w + v >= 1.5\n")};
  const std::vector<Model> unbounded = {model(cone + disc + " s: w + v >= 1.4\n"), model(cone + disc + " s: w + v >= 1.4142\n"),
                                        model(norm + disc + " s: w + v >= 1.4\n"), model(cone + " s: y - z >= -5\n w + v <= 1\n")};
  int wrong_before = 0, proven = 0;
  for (const char* on : {"0", "2", static_cast<const char*>(nullptr)}) {  // unset: 3
    milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", on);
    const bool judged = !on;
    for (const Model& m : infeasible) {
      const SolveResult r = solve(m, quiet());
      if (!judged) {
        wrong_before += r.status == Status::Unbounded;
        continue;
      }
      CHECK(r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded);
      CHECK(!r.has_solution);
      proven += r.status == Status::Infeasible;
    }
    for (const Model& m : unbounded) {
      const SolveResult r = solve(m, quiet());
      CHECK(r.status == Status::Unbounded);
      if (!judged) continue;
      REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
      const QuadPointMiss w = quad_point_miss(m, r.x);
      CHECK(w.holds && w.miss <= 1e-6);
    }
    CHECK(solve(model(flat + disc + " s: w + v >= 1.5\n"), quiet()).status == Status::Infeasible);
  }
  std::printf("  UNBOUNDED at 0 and 2, of 6: %d; proven infeasible at 3, of 3: %d\n", wrong_before, proven);
  CHECK(proven > 0);
  // A disc and a row with 1e-6 of the row's side in common: the tangents' LPs give no point, the conic method's holds.
  std::string wide = " q0: [ 3 x ^2 - y * z ] <= 0\n d: [", far = "Bounds\n x free\n", side = " s:";
  const int a[] = {-3, 2, -2, 3, -2, 2, 2, -3, 1, -2, 3, -1};  // the squares add up to 62
  for (int i = 0; i < 12; ++i) {
    const std::string w = "w" + std::to_string(i);
    wide += (i ? " + " : " ") + w + " ^2", far += " " + w + " free\n";
    side += (a[i] < 0 ? " - " : " + ") + std::to_string(std::abs(a[i])) + " " + w;
  }
  for (const char* least : {"78.74", "78.75"}) {  // 10 sqrt(62) = 78.7400787
    const Model m = read_lp_string("Minimize\n obj: - x\nSubject To\n" + wide + " ] <= 100\n" + side + " >= " + least + "\n" +
                                   far + "End\n");
    milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", "3");
    const SolveResult r = solve(m, quiet());
    CHECK(r.has_solution == (least[4] == '4'));
    if (r.has_solution) CHECK(r.status == Status::Unbounded && quad_point_miss(m, r.x).miss <= 1e-6);
    else CHECK(r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded);
  }
  // Without the conic method there is no such claim, and the outer approximation makes none either.
  milp_test::ScopedEnv env("MILP_QUAD_RAY_POINT", "3");
  env.set("MILP_CONIC", "0");
  for (const Model& m : infeasible) CHECK(solve(m, quiet()).status != Status::Unbounded);
}

TEST(quad_ray_beside_products) {
  // T-1330: with a cone switched by a binary (x^2 <= k t b) the search ends UNBOUNDED at any feasible point once its LP over
  // finitely many tangents is unbounded, and with a product in the model nothing checked it. MILP_QUAD_RAY_PRODUCT (on by
  // default since T-1389, at 2 since T-1422) asks for a way down of the whole model, and else bounds the LP and searches
  // again.
  const auto model = [](const std::string& obj, const std::string& rows, const std::string& bounds, const std::string& bins) {
    return read_lp_string("Minimize\n obj: " + obj + "\nSubject To\n" + rows + "Bounds\n x free\n t >= 0\n" + bounds +
                          "Binaries\n" + bins + "\nEnd\n");
  };
  const auto lots = [](const std::string& y, const std::string& z) {  // k = 1: 1000 - 2800
    return read_lp_string("Minimize\n obj: t - 2.8 x\nSubject To\n c: - t + [ 0.001 x ^2 ] <= 0\n p: [ y * z ] <= 20\n"
                          " l: x - 1000 k = 0\nBounds\n " + y + "\n " + z + "\nGenerals\n k\nEnd\n");
  };
  const std::string cone = " c: [ x ^2 - 100 t * b ] <= 0\n", prod = " p: [ u * v ] <= 0.5\n";
  const std::string box = " 0 <= u <= 1\n 0 <= v <= 1\n", trap = " 1 <= u <= 2\n y >= 0\n";
  const struct {
    Model m;
    double best;
  } bounded[] = {
      {model("t - x + 7 b", cone + prod, box, " b"), -18},  // b = 1, x = 50, t = 25
      {model("t - x + 30 b - u - v", cone + prod, box, " b"), -1.5},  // b = 0
      {model("t - x + 7 b - y", cone + " p: [ u * y ] <= 2\n", trap, " b"), -20},  // y falls without end but for the product
      // Tangents at 1e9 with their sides taken there asked t1 >= 199 at b1 = 0: the search closed at -2.
      {model("- 2 x + t + 4.5 b - x1 + t1 + 3 b1 - y",
             " c: [ x ^2 - 5 t * b ] <= 0\n d: [ x1 ^2 - 5 t1 * b1 ] <= 0\n p: [ u * y ] <= 2\n",
             " x1 free\n t1 >= 0\n" + trap, " b b1"), -2.5},
      // No binary (T-1333): bounds of a factor closer than 1e-9 are fixed for the split of a product and not for its rows.
      {lots("0.3333333333 <= y <= 0.3333333334", "0.6666666666 <= z <= 0.6666666667"), -1800},
      {lots("4.999999999 <= y <= 5.000000001", "1.9999999995 <= z <= 2.0000000005"), -1800},
      {lots("y = 0.5", "z = 0.75"), -1800},  // right without the switch too, as the next
      {lots("0.333333 <= y <= 0.333334", "0.666666 <= z <= 0.666667"), -1800}};
  const Model unbounded[] = {
      // Down x alone, where the cone's t is free of cost; along y = z + 5; y at u = 0; along z = u y at u > 0, where the
      // search's point has u = 0.
      model("- x + 7 b", cone + prod, box, " b"),
      model("t - x + 7 b - y + 0.5 z", cone + prod + " l: y - z <= 5\n", box + " y >= 0\n z >= 0\n", " b"),
      model("t - x + 7 b - y", cone + " p: [ u * y ] <= 2\n", " 0 <= u <= 2\n y >= 0\n", " b"),
      model("t - x + 7 b - z", cone + " p: z + [ - 1 u * y ] <= 0\n", " 0 <= u <= 1\n y >= 0\n z >= 0\n", " b")};
  int wrong_before = 0;
  for (const char* on : {"0", "1", "2", static_cast<const char*>(nullptr)}) {
    milp_test::ScopedEnv env("MILP_QUAD_RAY_PRODUCT", on);
    for (const auto& [m, best] : bounded) {
      const SolveResult r = solve(m, quiet());
      if (on && on[0] == '0') {
        wrong_before += r.status == Status::Unbounded;
        continue;
      }
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-5 * std::abs(best));
      REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
      CHECK(quad_point_miss(m, r.x).miss <= 1e-6);
    }
    for (const Model& m : unbounded) {
      const SolveResult r = solve(m, quiet());
      CHECK(r.status == Status::Unbounded);
      CHECK(r.has_solution);
    }
  }
  std::printf("  UNBOUNDED without the switch, of 6 with an optimum at fault: %d\n", wrong_before);
}

TEST(quad_ray_both_factors) {
  // T-1365: z <= u v, down only where u and v both rise. The search's point has u = v = 0, so one factor alone gains nothing,
  // and with u = v it cannot move. MILP_QUAD_RAY_PRODUCT=1 can end without an answer (NUMERIC), 2 finds the direction.
  const auto model = [](const std::string& obj, const std::string& rows, const std::string& products = "- 1 u * v",
                        const std::string& ends = "") {
    return read_lp_string("Minimize\n obj: t - x + 7 b" + obj + "\nSubject To\n c: [ x ^2 - 100 t * b ] <= 0\n p: z + [ " +
                          products + " ] <= 0\n" + rows + "Bounds\n x free\n t >= 0\n" + ends + "Binaries\n b\nEnd\n");
  };
  const std::string link = " l: u - v = 0\n";
  // Free of each other, linked, and with factors that cost more than 1024 of z; with an integer factor (the direction scaled
  // to integers is beyond 1e8), and beside a product w s with s at 1, where w moves only as u does.
  const Model unbounded[] = {model(" - z", ""), model(" - z", link), model(" + 1000 u + 1000 v - z", link),
                             model(" + 10 v - z", "", "- 1 u * v - 1 u * s", "Generals\n v\n"),
                             model(" + 10 r - z", " l: u - r = 5\n m: w - 2 r = 0\n", "- 1 u ^2 - 3 s * w", " s = 1\n")};
  // No such way where the factors move against each other, and where y >= u v costs what z gains and more.
  const struct {
    Model m;
    double best;
  } bounded[] = {{model(" - z", " l: u + v = 0\n"), -18}, {model(" + 2 y - z", link + " h: y + [ - 1 u * v ] >= 0\n"), -18}};
  // Its squares cancel and leave z <= -0.01 u: only u = z = 0, best -18. Judged from a start far along the direction the 0.01
  // was within the rounding of the squares, and the direction "proven" (T-1365's review). No answer is found; none is claimed.
  const Model cancels = read_lp_string(
      "Minimize\n obj: t - x + 7 b - z\nSubject To\n c: [ x ^2 - 100 t * b ] <= 0\n p: z + [ - 1 u * v + 1 p * q ] <= 0\n"
      " o: y + [ - 1 g * h ] <= 0\n l: u - v = 0\n m: u - p = 0\n n: q - u = 0.01\n i: g - u = 0\n j: h - u = 0\n"
      " s: z - 0.001 u <= 0\nBounds\n x free\n t >= 0\nBinaries\n b\nEnd\n");
  for (const char* on : {"1", "2"}) {
    milp_test::ScopedEnv env("MILP_QUAD_RAY_PRODUCT", on);
    const SolveResult c = solve(cancels, quiet());
    CHECK(c.status != Status::Unbounded && c.status != Status::InfeasibleOrUnbounded && c.status != Status::Infeasible);
    if (c.status == Status::Optimal) CHECK_NEAR(c.objective, -18.0, 1e-4);
    int proven = 0;
    for (const Model& m : unbounded) {
      const SolveResult r = solve(m, quiet());
      proven += r.status == Status::Unbounded;
      CHECK(r.status == Status::Unbounded || (on[0] == '1' && r.status == Status::NumericalError));
      CHECK(r.has_solution);
    }
    std::printf("  UNBOUNDED at %s, of 5 whose factors must both rise: %d\n", on, proven);
    for (const auto& [m, best] : bounded) {
      const SolveResult r = solve(m, quiet());
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-5 * std::abs(best));
    }
  }
}

TEST(quad_ray_switched_cones) {
  // T-1356: two cones switched by binaries and no product. quad_ray holds a cone by its straight directions, so the curve
  // x1 = -s, t1 = 2 s^2 at b1 = 1 was not proven, and the tangents added at 1e9 closed the search: OPTIMAL -4e7.
  // MILP_QUAD_RAY_SWITCHED is on by default since T-1389.
  const auto model = [](const std::string& obj, const std::string& rows, const std::string& bounds, const std::string& bins) {
    return read_lp_string("Minimize\n obj: " + obj + "\nSubject To\n" + rows + "Bounds\n" + bounds + "Binaries\n " + bins +
                          "\nEnd\n");
  };
  const std::string two = " r0: [ 4 x ^2 + y ^2 - t0 * b0 ] <= 0\n r1: [ 4 z ^2 - 2 t1 * b1 ] <= 0\n";
  const std::string free = " x free\n y free\n z free\n t0 >= 0\n t1 >= 0\n";
  const Model unbounded[] = {
      model("- 0.75 x - 0.75 y + t0 + b0 + 0.5 z", two, free, "b0 b1"),  // the wrong one of 80
      model("- x + 7 b", " c: [ x ^2 - 100 t * b ] <= 0\n", " x free\n t >= 0\n", "b")};
  const struct {
    Model m;
    double best;
  } bounded[] = {
      {model("t - x + 7 b", " c: [ x ^2 - 100 t * b ] <= 0\n", " x free\n t >= 0\n", "b"), -18},  // b = 1, x = 50, t = 25
      {model("t - x + 30 b", " c: [ x ^2 - 100 t * b ] <= 0\n", " x free\n t >= 0\n", "b"), 0},  // b = 0
      // The way down of the first model above needs b1 = 1, which the row takes away; b0 = 0 is best.
      {model("- 0.75 x - 0.75 y + t0 + b0 + 0.5 z", two + " l: b1 + k = 1\n", free + " 1 <= k <= 3\n", "b0 b1"), 0}};
  // The switch z is continuous and 0 in every feasible point (k = 0, m = 1), but 9.4e-8 in the search's, which holds within
  // 1e-6: that is not a cone switched on, and the model has the optimum 0.
  const Model held = read_lp_string(
      "Minimize\n obj: - x + 3 k\nSubject To\n c: [ x ^2 - 100 t * z ] <= 0\n a: z - k <= 0\n b: k + m = 1\nBounds\n x free\n"
      " t >= 0\n 0 <= z <= 1\n m >= 1\nGenerals\n k m\nEnd\n");
  for (const char* on : {"0", "1", static_cast<const char*>(nullptr)}) {
    milp_test::ScopedEnv env("MILP_QUAD_RAY_SWITCHED", on);
    CHECK(solve(held, quiet()).status != Status::Unbounded);
    for (const Model& m : unbounded) {
      const SolveResult r = solve(m, quiet());
      if (on && on[0] == '0') {
        std::printf("  without the switch: %s\n", to_string(r.status));
        continue;
      }
      CHECK(r.status == Status::Unbounded);
      REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
      CHECK(quad_point_miss(m, r.x).miss <= 1e-6);
    }
    for (const auto& [m, best] : bounded) {
      const SolveResult r = solve(m, quiet());
      if (on && on[0] == '0') continue;
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-5 * std::max(1.0, std::abs(best)));
    }
  }
}

TEST(cone_tangent_far_out) {
  // T-1330: x^2 <= 5 t b as |(2 x, 5 t - b)| <= 5 t + b, tangents at x of 1e3 to 1e10 on its boundary at b = 1. With the side
  // from the cone's constants (cone_own_side; here 0) each holds at the cone's points near 0; as its value at the far point
  // it does not.
  QuadRow q;
  q.cone = true;
  q.cone_a = {{{0, 2.0}}, {{1, 5.0}, {2, -1.0}}};
  q.cone_b = {0.0, 0.0};
  q.cone_h = {{1, 5.0}, {2, 1.0}};
  const std::vector<std::vector<double>> inside = {{0, 0, 0}, {0, 0, 1}, {0, 7, 0}, {5, 5, 1}, {-5, 5, 1}, {1, 0.2, 1}};
  std::vector<double> grad(3, 0.0);
  std::vector<std::pair<Index, double>> g;
  double cut_off = 0.0;
  for (const bool own : {false, true}) {
    q.cone_own_side = own;
    for (double far = 1e3; far <= 1.1e10; far *= 10) {
      for (const double x : {far, -3.7 * far}) {
        double rhs = 0.0;
        REQUIRE(q.linearize(std::vector<double>{x, x * x / 5.0, 1.0}.data(), grad, g, rhs));
        for (const std::vector<double>& z : inside) {
          double lhs = 0.0;
          for (const auto& [j, c] : g) lhs += c * z[static_cast<size_t>(j)];
          if (own) CHECK(lhs <= rhs + 1e-13);
          else cut_off = std::max(cut_off, lhs - rhs);
        }
      }
    }
  }
  std::printf("  the side taken at the far point cuts points of the cone off by up to %.2g\n", cut_off);
}

TEST(least_miss_point_is_integral) {
  // T-1313: an integer column with fractional bounds. Rounded and then clamped, k = 0 became 0.3, and the disc then has
  // points to spare: a point that is none. With k = 1 it is feasible at x = y = 1 only.
  const auto disc = [](const std::string& bounds) {
    return read_lp_string("Minimize\n obj: z\nSubject To\n q: k - 2 x - 2 y + [ x^2 + y^2 ] <= -1\nBounds\n x free\n y free\n"
                          " z free\n" + bounds + "\nGeneral\n k\nEnd\n");
  };
  const auto column = [](const Model& m, const std::string& name) {
    return static_cast<size_t>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
  };
  const struct {
    const char* bounds;
    double from;
    bool point;
  } cases[] = {{" 0.3 <= k <= 2.6", 0.0, true}, {" -1.5 <= k <= 1.4", 7.0, true}, {" 0.3 <= k <= 0.8", 0.0, false}};
  for (const auto& c : cases) {
    const Model m = disc(c.bounds);
    const size_t k = column(m, "k");
    REQUIRE(k < m.col_names.size());
    std::vector<double> x(static_cast<size_t>(m.num_cols()), 0.0);
    x[k] = c.from;
    const std::vector<double> given = x;
    CHECK(least_miss_quad_point(m, x, 10.0) == c.point);
    if (!c.point) {
      CHECK(x == given);
      continue;
    }
    CHECK(x[k] == 1.0);
    CHECK(quad_point_miss(m, x).miss <= 1e-6);
  }
}

TEST(qp_steps_stop_at_the_deadline) {
  // T-1313: the active-set method and qp_polish poll the thread's deadline (least_miss_quad_point sets one); no time is
  // measured here. Without a deadline the same calls have their answer.
  const Model m = read_lp_string("Minimize\n obj: - 4 x - 4 y + [ 2 x^2 + 2 y^2 ] / 2\nSubject To\n r: x + y <= 2\nBounds\n"
                                 " 0 <= x <= 9\n 0 <= y <= 9\nEnd\n");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  ActiveSetQp as(p, {});
  const std::vector<double> zero(2, 0.0);
  CHECK(as.solve(p.col_lb, p.col_ub, {}, zero, 1000000000LL).status == ActiveSetResult::Status::Optimal);
  std::vector<double> x = {0.9, 0.9}, y = {-2.0};
  CHECK(qp_polish(p, x, y).gap < 1e-9);
  const Model late = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1298_free_17.lp");
  std::vector<double> z(static_cast<size_t>(late.num_cols()), 0.0);
  {
    const DeadlineScope past(0.0);
    const ActiveSetResult r = as.solve(p.col_lb, p.col_ub, {}, zero, 1000000000LL);
    CHECK(r.status == ActiveSetResult::Status::Failed && std::string(r.reason) == "time limit");
    std::vector<double> u = {0.9, 0.9}, v = {-2.0};
    qp_polish(p, u, v);
    CHECK(u[0] == 0.9 && u[1] == 0.9);
    CHECK(!least_miss_quad_point(late, z, 10.0));
  }
  CHECK(deadline_left() == kInf);
  CHECK(!least_miss_quad_point(late, z, 0.0));
  CHECK(least_miss_quad_point(late, z, 10.0));
}

TEST(oa_start_that_holds_refutes_infeasible) {
  // T-1010, MILP_OA_START_HOLDS (on by default since T-1304): the optimum is 0. The conic point rounded and polished holds
  // with 2.3e-10; the search refused it as its start, kept its objective as the cutoff and closed the root (off by 3.6e-4
  // on free columns) on it: INFEASIBLE. Now any answer has a point, and OPTIMAL only one that is right. (So on arm64.
  // On x86-64 the search takes other points: NUMERIC with or without the switch, which has nothing to do there.) The fault
  // shows without exact sides only (MILP_OA_SIDE_EXACT, on by default since T-1317).
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const Model m = read_mps(dir + "t1010_freem_r993_231.mps");
  bool fault = false;  // without the switch
  for (const char* value : {"0", static_cast<const char*>(nullptr), "1"}) {
    milp_test::ScopedEnv env("MILP_OA_START_HOLDS", value);
    env.set("MILP_OA_SIDE_EXACT", "0");
    const SolveResult r = solve(m, quiet());
    std::printf("  MILP_OA_START_HOLDS=%s: %s %.10g (bound %.10g)\n", value ? value : "", to_string(r.status),
                r.has_solution ? r.objective : 0.0, r.bound);
    if (value && *value == '0') {
      fault = r.status == Status::Infeasible;
      continue;
    }
    CHECK(r.status == Status::NumericalError || r.status == Status::Optimal);
    REQUIRE(r.has_solution && r.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK(quad_point_miss(m, r.x).holds);
    if (fault || r.status == Status::Optimal) CHECK_NEAR(r.objective, 0.0, 1e-3);
    CHECK(r.bound >= r.objective - 1e-9);  // a maximum
  }
  // No start, no contradiction: an infeasible integer model stays so.
  milp_test::ScopedEnv env("MILP_OA_START_HOLDS", nullptr);
  const Model empty = read_lp_string("Minimize\n obj: x\nSubject To\n q: [ 4 x ^2 + 4 y ^2 ] - 4 x - 4 y <= -1.5\n"
                                     "Bounds\n -9 <= x <= 9\n -9 <= y <= 9\nGeneral\n x y\nEnd\n");
  CHECK(solve(empty, quiet()).status == Status::Infeasible);
}

TEST(oa_exact_refuses_an_open_gap) {
  const Model m = flat_square_model(100.0);
  const SolverParams p = quiet();
  for (const bool exact : {false, true}) {
    SolveResult r;
    r.status = Status::Optimal, r.has_solution = true;
    r.x = {16.0, 0.0, 0.0, 0.0, 0.0};
    r.objective = 39.0625, r.bound = -12.38;
    r.oa_exact = exact;
    gap_report(m, p, r);
    CHECK(r.status == (exact ? Status::NumericalError : Status::Optimal));
    CHECK(r.gap_open == !exact);
    CHECK(r.objective == 39.0625 && r.bound == -12.38);
    r.status = Status::Optimal, r.bound = 39.0625;
    gap_report(m, p, r);
    CHECK(r.status == Status::Optimal && !r.gap_open);
  }
}
