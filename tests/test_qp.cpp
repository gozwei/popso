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
#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/barrier.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_active.hpp"
#include "milp/qp/qp_presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/gap_check.hpp"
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
// 1e9 as redundant and -7.05 is returned as OPTIMAL (T-0786).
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
        milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", "1");
        milp_test::ScopedEnv rows("MILP_QP_PRESOLVE_ROWS", presolve ? "1" : nullptr);
        p.presolve = presolve;
        const SolveResult r = solve(m, p);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, -7.0, 1e-5);
        CHECK_NEAR(r.bound, -7.0, 2e-5);
        CHECK(r.has_solution && m.violation(r.x).max() <= 1e-6);
      }
      p.presolve = false;
      milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", nullptr);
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
    milp_test::ScopedEnv env("MILP_MIQP_ROW_RULE", "1");
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -10.1015625, 1e-5);
    CHECK_NEAR(r.bound, -10.1015625, 2e-5);
    CHECK(r.has_solution && m.violation(r.x).max() <= 1e-6);
  }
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
  for (const char* level : {"1", "2"}) {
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

// MILP_QP_PRESOLVE_ROWS (T-0786, off): a row that the QP presolve drops holds at the returned point. Each model is wrong
// without the switch, with presolve (since v0.5.0); those answers are the known issue and not asserted.
TEST(qp_presolve_rows_hold) {
  const milp_test::ScopedEnv env("MILP_QP_PRESOLVE_ROWS", "1");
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
  // gets the row and finds -7; its check (MILP_MIQP_CHECK, the default) does not settle the node, whose relaxation misses
  // the row by the 0.05 with no column to branch on, and ends NUMERIC at that point, as it does without presolve.
  for (const char* check : {"0", static_cast<const char*>(nullptr)}) {
    const milp_test::ScopedEnv search("MILP_MIQP_CHECK", check);
    const Model m = row_model(" a: x + 1000000000 z <= 1000000000\n", " x <= 0.05\n y <= 5\n z <= 1\n",
                              "- x - 5 z - 2 y + [ y ^2 ] / 2");
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal || (!check && r.status == Status::NumericalError));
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
    const QpPresolveStatus s = off.run(p, log);
    const QpPresolveRowCounts before = qp_presolve_row_counts();
    {
      const milp_test::ScopedEnv env("MILP_QP_PRESOLVE_ROWS", "1");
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
