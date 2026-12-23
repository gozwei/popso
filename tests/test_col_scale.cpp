// MILP_LP_COL_SCALE (T-0696; 2 by default since T-0771): a continuous column whose entries are tiny in every row is
// scaled inside DualSimplex; at 2 an integer one too (T-0766). The reference of most tests here is the LP's "twin": a
// small LP of ordinary integers; the LP itself is the twin with one column in another unit (x_k = 2^e times the twin's:
// entries and cost times 2^-e, bounds times 2^e), so its status, objective, duals and tableau are the twin's, exactly up
// to that unit. Most tests run twice: with the tiny column continuous at 1, and with it integer at 2.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "fuzz_limit.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using milp_test::ColScale;
struct RayVerify {
  explicit RayVerify(int mode) { DualSimplex::set_ray_verify(mode); }
  RayVerify(const RayVerify&) = delete;
  RayVerify& operator=(const RayVerify&) = delete;
  ~RayVerify() { DualSimplex::set_ray_verify(-1); }
};
// MILP_CUT_FRAC_SAFE (T-0758): without it a cut loses the coefficient of an integer column of 2^-54, scaled or not.
struct CutFracSafe {
  CutFracSafe() { set_cut_frac_safe(1); }
  CutFracSafe(const CutFracSafe&) = delete;
  CutFracSafe& operator=(const CutFracSafe&) = delete;
  ~CutFracSafe() { set_cut_frac_safe(-1); }
};

// set_integer_columns for the switch's value: at 2 the tiny columns `tiny` are integer ones, at 1 all are continuous.
std::vector<char> ints_at(int mode, Index n, const std::vector<Index>& tiny) {
  std::vector<char> is_int(n, 0);
  if (mode == 2)
    for (const Index j : tiny) is_int[j] = 1;
  return is_int;
}

struct Lp {
  std::vector<double> c, cl, cu, rl, ru;
  std::vector<std::vector<double>> a;  // dense rows
  Index n() const { return static_cast<Index>(c.size()); }
  Index m() const { return static_cast<Index>(a.size()); }
  SparseMatrix matrix() const {
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index i = 0; i < m(); ++i)
      for (Index j = 0; j < n(); ++j)
        if (a[i][j] != 0.0) J.push_back(j), I.push_back(i), V.push_back(a[i][j]);
    return SparseMatrix::from_triplets(n(), m(), J, I, V);
  }
  void load(DualSimplex& s) const { s.load(matrix(), c, cl, cu, rl, ru); }
};

// Small integers; free, half-bounded and boxed columns, one- and two-sided rows; every row holds at least two columns, so
// that a column brought to 2^-30 and below is tiny in each of its rows. k: a column with an entry.
// The random numbers are drawn one statement after another, here and in the tests: two draws in one expression or in the
// arguments of one call come in the compiler's order, and gcc then had other LPs than clang (T-0790), MSVC others again
// (T-0902: the test below failed on Windows on its 394th LP, col_scale_windows_lp_394_band_ray). The two sides of an
// assignment are drawn in two statements too, the value first: C++17 orders them so, and the order is then written out.
struct Range {
  Index lo, count;  // lo, ..., lo + count - 1
};
Lp twin_lp(std::mt19937& rng, Range rows, Range cols, Index* k) {
  const Index m = rows.lo + static_cast<Index>(rng() % rows.count);
  const Index n = cols.lo + static_cast<Index>(rng() % cols.count);
  Lp lp;
  lp.a.assign(m, std::vector<double>(n, 0.0));
  const auto entry = [&] {
    const double size = static_cast<double>(1 + rng() % 5);
    return rng() % 2 ? size : -size;
  };
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < m; ++i)
      if (rng() % 100 < 45) lp.a[i][j] = entry();
    lp.c.push_back(static_cast<int>(rng() % 11) - 5);
    const int kind = rng() % 5;
    lp.cl.push_back(kind == 0 ? -kInf : kind >= 3 ? -static_cast<double>(rng() % 3) : 0.0);
    lp.cu.push_back(kind >= 2 ? static_cast<double>(1 + rng() % 5) : kInf);
  }
  *k = rng() % n;
  const double v = entry();
  lp.a[rng() % m][*k] = v;
  for (Index i = 0; i < m; ++i) {
    const Index j = (*k + 1 + rng() % (n - 1)) % n;  // not k
    if (lp.a[i][j] == 0.0) lp.a[i][j] = entry();
    const int kind = rng() % 3;
    lp.rl.push_back(kind == 1 ? -kInf : -static_cast<double>(rng() % 10));
    lp.ru.push_back(kind == 2 ? kInf : static_cast<double>(rng() % 10));
  }
  return lp;
}

// Column k in the unit 2^e.
Lp in_unit(Lp lp, Index k, int e) {
  const double f = std::ldexp(1.0, e);
  for (auto& r : lp.a) r[k] /= f;
  lp.c[k] /= f, lp.cl[k] *= f, lp.cu[k] *= f;
  return lp;
}

// x (of the LP itself, the twin's units) meets the LP within tol.
bool feasible(const Lp& lp, const std::vector<double>& x, double tol) {
  for (Index j = 0; j < lp.n(); ++j)
    if (!(x[j] >= lp.cl[j] - tol && x[j] <= lp.cu[j] + tol)) return false;
  for (Index i = 0; i < lp.m(); ++i) {
    double r = 0.0;
    for (Index j = 0; j < lp.n(); ++j) r += lp.a[i][j] * x[j];
    if (!(r >= lp.rl[i] - tol && r <= lp.ru[i] + tol)) return false;
  }
  return true;
}

// d (in the twin's units) is a ray of the twin.
bool is_ray(const Lp& lp, const std::vector<double>& d) {
  double big = 0.0, obj = 0.0;
  for (const double v : d) big = std::max(big, std::abs(v));
  if (!(big > 0.0)) return false;
  const double tol = 1e-8 * big;
  const auto open = [&](double v, double lo, double hi) {
    return (v <= tol || !is_finite(hi)) && (v >= -tol || !is_finite(lo));
  };
  for (Index j = 0; j < lp.n(); ++j) {
    if (!open(d[j], lp.cl[j], lp.cu[j])) return false;
    obj += lp.c[j] * d[j];
  }
  for (Index i = 0; i < lp.m(); ++i) {
    double r = 0.0;
    for (Index j = 0; j < lp.n(); ++j) r += lp.a[i][j] * d[j];
    if (!open(r, lp.rl[i], lp.ru[i])) return false;
  }
  return obj < -1e-9 * big;
}

// The optimal LP s (the twin t with column j in the unit u[j]: lp) read through its accessors: the twin's numbers.
bool reads_as_twin(DualSimplex& s, const Lp& t, const Lp& lp, const std::vector<double>& u) {
  bool ok = true;
  const auto want = [&](bool b, const char* what) {
    if (!b) std::printf("  accessor: %s\n", what);
    ok = ok && b;
  };
  std::vector<double> x = s.col_values();
  const std::vector<double> y = s.row_duals(), d = s.reduced_costs();
  double obj = 0.0;
  for (Index j = 0; j < t.n(); ++j) {
    want(x[j] == s.var_value(j) && x[j] == s.x()[j], "x");
    want(s.col_lower(j) == lp.cl[j] && s.col_upper(j) == lp.cu[j], "column bounds");
    want(s.var_lower(j) == lp.cl[j] && s.var_upper(j) == lp.cu[j], "variable bounds");
    obj += lp.c[j] * x[j];
  }
  want(std::abs(obj - s.objective()) <= 1e-9 * (1.0 + std::abs(obj)), "objective");
  for (Index j = 0; j < t.n(); ++j) x[j] /= u[j];
  want(feasible(t, x, 1e-6), "feasible");
  for (Index j = 0; j < t.n(); ++j) {
    const double unit = u[j];
    double r = t.c[j];
    for (Index i = 0; i < t.m(); ++i) r -= t.a[i][j] * y[i];
    want(std::abs(d[j] * unit - r) <= 1e-9 * (1.0 + std::abs(r)), "reduced cost");
    want(std::abs(s.reduced_cost(j) * unit - r) <= 1e-6, "reduced cost (kept)");
    want(r <= 1e-6 || x[j] <= t.cl[j] + 1e-6, "dual sign, lower side");
    want(r >= -1e-6 || x[j] >= t.cu[j] - 1e-6, "dual sign, upper side");
  }
  bool below = true;
  want(std::abs(s.safe_objective(1e-7, &below) - s.objective()) <= 1e-6 * (1.0 + std::abs(obj)) && !below, "safe bound");
  const SparseMatrix R = s.unscaled_rows();
  for (Index i = 0; i < t.m(); ++i) {
    for (Index p = R.begin(i); p < R.end(i); ++p) want(R.value[p] == lp.a[i][R.index[p]], "row matrix");
  }
  const SparseMatrix& C = s.scaled_col_matrix();
  for (Index j = 0; j < t.n(); ++j) {
    for (Index p = C.begin(j); p < C.end(j); ++p)
      want(C.value[p] * s.row_unscale(C.index[p]) == lp.a[C.index[p]][j], "column matrix");
  }
  // The tableau rows, dense and sparse, against the twin's at the same basis.
  DualSimplex ref;
  {
    const ColScale off(0);
    t.load(ref);
  }
  ref.set_basis(s.get_basis());
  const Index N = t.n() + t.m();
  std::vector<double> a, b, w(N, 0.0);
  std::vector<Index> nz;
  for (Index v = 0; v < N; ++v) {
    if (s.status(v) != VarStatus::Basic) continue;
    if (!s.tableau_row(v, a) || !ref.tableau_row(v, b) || !s.tableau_row(v, w, nz)) {
      want(false, "tableau row");
      continue;
    }
    for (Index j = 0; j < N; ++j) {
      const double unit = (j < t.n() ? u[j] : 1.0) / (v < t.n() ? u[v] : 1.0);
      want(std::abs(a[j] * unit - b[j]) <= 1e-8 * (1.0 + std::abs(b[j])), "dense tableau row");
      want(std::abs(w[j] * unit - b[j]) <= 1e-8 * (1.0 + std::abs(b[j])), "sparse tableau row");
      w[j] = 0.0;
    }
  }
  return ok;
}

// The same with column k alone in another unit, 2^e.
bool reads_as_twin(DualSimplex& s, const Lp& t, const Lp& lp, Index k, int e) {
  std::vector<double> u(t.n(), 1.0);
  u[k] = std::ldexp(1.0, e);
  return reads_as_twin(s, t, lp, u);
}

Model model_of(const Lp& lp, const std::vector<char>& is_int = {}) {
  ModelBuilder b;
  for (Index j = 0; j < lp.n(); ++j) {
    b.add_col("x" + std::to_string(j), lp.c[j], lp.cl[j], lp.cu[j],
              !is_int.empty() && is_int[j] ? VarType::Integer : VarType::Continuous);
  }
  for (Index i = 0; i < lp.m(); ++i) {
    const Index r = b.add_row("r" + std::to_string(i), lp.rl[i], lp.ru[i]);
    for (Index j = 0; j < lp.n(); ++j)
      if (lp.a[i][j] != 0.0) b.add_coef(r, j, lp.a[i][j]);
  }
  return b.build();
}

SolverParams quiet(bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = presolve;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
  return p;
}

DualSimplex::CheckCounts since(const DualSimplex::CheckCounts& c0) {
  DualSimplex::CheckCounts c = DualSimplex::check_counts();
  c.col_scale_lps -= c0.col_scale_lps, c.col_scale_cols -= c0.col_scale_cols;
  c.col_scale_int_cols -= c0.col_scale_int_cols;
  c.col_scale_off -= c0.col_scale_off, c.col_scale_back -= c0.col_scale_back;
  c.col_scale_again -= c0.col_scale_again, c.col_scale_moved -= c0.col_scale_moved;
  c.col_scale_solves -= c0.col_scale_solves, c.ray_verify_retries -= c0.ray_verify_retries;
  return c;
}

}  // namespace

// The default since T-0771 (integer columns too), where the environment does not say otherwise.
TEST(col_scale_two_by_default) {
  if (std::getenv("MILP_LP_COL_SCALE") == nullptr) CHECK(DualSimplex::col_scale_mode() == 2);
  for (const int mode : {1, 2}) {
    const ColScale on(mode);
    CHECK(DualSimplex::col_scale_enabled() && DualSimplex::col_scale_mode() == mode);
  }
  const ColScale off(0);
  CHECK(!DualSimplex::col_scale_enabled() && DualSimplex::col_scale_mode() == 0);
}

// max y, y <= t x, y + t x <= 1, x, y >= 0, t = 2^-30 to 2^-60: the optimum 1/2 at x = 2^(e-1); without the second row
// unbounded along (y, x) = (1, 2^e). At 2 x is integer, as its optimal value is.
TEST(col_scale_one_tiny_column) {
  const CutFracSafe cuts;
  for (int run = 0; run < 2 * 31; ++run) {
    const int mode = 1 + run / 31, e = 30 + run % 31;
    const ColScale on(mode);
    const std::vector<char> is_int = ints_at(mode, 2, {1});
    for (int form = 0; form < 4; ++form) {
      Lp lp;
      const double t = std::ldexp(1.0, -e);
      const bool bounded = form % 2 == 0, neg = form >= 2;  // neg: x -> -x
      lp.c = {-1.0, 0.0}, lp.cl = {0.0, neg ? -kInf : 0.0}, lp.cu = {kInf, neg ? 0.0 : kInf};
      lp.a = {{1.0, neg ? t : -t}}, lp.rl = {-kInf}, lp.ru = {0.0};
      if (bounded) lp.a.push_back({1.0, neg ? -t : t}), lp.rl.push_back(-kInf), lp.ru.push_back(1.0);
      DualSimplex s;
      lp.load(s);
      s.set_integer_columns(is_int);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const LpStatus st = s.solve(LpOptions{});
      const DualSimplex::CheckCounts c = since(c0);
      CHECK(c.col_scale_lps == 1 && c.col_scale_cols == 1 && c.col_scale_solves == 1);
      CHECK(c.col_scale_int_cols == (mode == 2 ? 1 : 0));
      CHECK(s.col_scale(0) == 1.0 && s.col_scale(1) > 1.0);
      std::vector<double> d;
      bool ok = false;
      if (bounded) {
        ok = st == LpStatus::Optimal && std::abs(s.objective() + 0.5) <= 1e-9 &&
             std::abs(s.col_values()[1] * t - (neg ? -0.5 : 0.5)) <= 1e-9;
      } else {
        ok = st == LpStatus::Unbounded;
        if (ok && s.primal_ray(d)) ok = d[0] > 0.0 && std::abs(d[1] * t / d[0] - (neg ? -1.0 : 1.0)) <= 1e-9;
      }
      if (!CHECK(ok)) std::printf("  mode %d, e %d, form %d: %s %.17g\n", mode, e, form, to_string(st), s.objective());
      for (const bool presolve : {false, true}) {
        const SolveResult r = solve(model_of(lp, is_int), quiet(presolve));
        const bool right = bounded ? r.status == Status::Optimal && std::abs(r.objective + 0.5) <= 1e-6
                                   : r.status == Status::Unbounded;
        if (!CHECK(right)) {
          std::printf("  mode %d, e %d, form %d, presolve %d: %s %.17g\n", mode, e, form, presolve, to_string(r.status),
                      r.objective);
        }
      }
    }
  }
}

// Random twins, e = 30 to 60: the LP ends as its twin does, and everything read from it is in the model's units.
TEST(col_scale_random_lps_end_as_their_twins) {
  std::mt19937 rng(696);
  int count[3] = {0, 0, 0};
  for (int it = 0; it < milp_test::sanitized_count(1500, 5); ++it) {
    Index k = 0;
    Lp t = twin_lp(rng, {2, 5}, {2, 6}, &k);
    if (rng() % 3 == 0) {  // every row of twin_lp admits 0: one is moved away from it, for infeasible twins
      const Index i = rng() % t.m();
      const double sign = rng() % 2 ? 1.0 : -1.0;
      const double by = sign * static_cast<double>(10 + rng() % 30);
      t.rl[i] += by, t.ru[i] += by;
    }
    const int e = 30 + rng() % 31;
    const Lp lp = in_unit(t, k, e);
    DualSimplex ref;
    {
      const ColScale off(0);
      t.load(ref);
    }
    const LpStatus want = ref.solve(LpOptions{});
    ++count[want == LpStatus::Optimal ? 0 : want == LpStatus::Unbounded ? 1 : 2];
    for (const int mode : {1, 2}) {
      const ColScale on(mode);
      DualSimplex s;
      lp.load(s);
      s.set_integer_columns(ints_at(mode, t.n(), {k}));
      const LpStatus st = s.solve(LpOptions{});
      bool ok = st == want && s.col_scale(k) > 1.0;
      if (want == LpStatus::Optimal) {
        ok = ok && std::abs(s.objective() - ref.objective()) <= 1e-7 * (1.0 + std::abs(ref.objective())) &&
             reads_as_twin(s, t, lp, k, e);
      } else if (want == LpStatus::Unbounded) {
        std::vector<double> d;
        if (ok && s.primal_ray(d)) {
          d[k] = std::ldexp(d[k], -e);
          ok = is_ray(t, d);
        }
      }
      if (!CHECK(ok)) {
        std::printf("  it %d, mode %d, e %d: %s %.17g, twin %s %.17g\n", it, mode, e, to_string(st), s.objective(),
                    to_string(want), ref.objective());
      }
    }
  }
  CHECK(count[0] > 100 && count[1] > 50 && count[2] > 20);
  std::printf("  %d optimal, %d unbounded, %d infeasible\n", count[0], count[1], count[2]);
}

// An LP without a tiny column takes the same path, bit for bit, with the switch on.
TEST(col_scale_ordinary_lps_are_untouched) {
  std::mt19937 rng(7);
  for (int it = 0; it < 200; ++it) {
    Index k = 0;
    const Lp twin = twin_lp(rng, {2, 8}, {2, 10}, &k);
    const Lp lp = in_unit(twin, k, rng() % 13);
    for (const int mode : {1, 2}) {
      DualSimplex s[2];
      LpStatus st[2];
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      for (int on = 0; on < 2; ++on) {
        const ColScale scope(on * mode);
        lp.load(s[on]);
        s[on].set_integer_columns(ints_at(mode, lp.n(), {k, 0}));
        st[on] = s[on].solve(LpOptions{});
      }
      CHECK(since(c0).col_scale_lps == 0 && since(c0).col_scale_solves == 0);
      CHECK(st[0] == st[1] && s[0].iterations() == s[1].iterations() && s[0].objective() == s[1].objective());
      CHECK(s[0].col_values() == s[1].col_values() && s[0].get_basis().status == s[1].get_basis().status);
    }
  }
}

// At 1 an integer column keeps its unit, however small its entries are; at 2 it is scaled as a continuous one, to the
// same point. A column with an entry that is not tiny keeps its unit at both.
TEST(col_scale_leaves_integer_and_mixed_columns) {
  Lp lp;
  lp.c = {-1.0, 0.0, 0.0}, lp.cl = {0.0, 0.0, 0.0}, lp.cu = {kInf, kInf, kInf};
  const double t = 0x1p-30;
  lp.a = {{1.0, -t, -t}, {1.0, t, t}, {1.0, t, 1.0}}, lp.rl = {-kInf, -kInf, -kInf}, lp.ru = {0.0, 1.0, 8.0};
  for (const int mode : {1, 2}) {
    const ColScale on(mode);
    std::vector<double> x[2];
    for (const bool integer : {false, true}) {
      DualSimplex s;
      lp.load(s);
      s.set_integer_columns(std::vector<char>{0, integer, integer});
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
      CHECK_NEAR(s.objective(), -0.5, 1e-7);
      CHECK((s.col_scale(1) == 1.0) == (integer && mode == 1));
      CHECK(s.col_scale(0) == 1.0 && s.col_scale(2) == 1.0);
      CHECK(since(c0).col_scale_int_cols == (integer && mode == 2 ? 1 : 0));
      x[integer] = s.col_values();
    }
    if (mode == 2) CHECK(x[0] == x[1]);
  }
}

// ray_tolerance counts an integer column of the ray at the integrality tolerance of the model's x_j, not of x'_j
// (T-0766). sum_j x_j <= 1 and sum_j x_j - t z >= 1 + d, 40 columns x_j in [0, 1e8], z >= 0, t = 2^-40, d = 2.6e-6:
// infeasible by d on the ray (both rows). The plain check's rounding term (7.1e-6) refuses it and the error-free margin
// is asked for more than the tolerance is worth: 2e-6 for the rows, 1.8e-7 for their rounding and 1e-6 t for z. Counted
// as 1e-6 of z' = t z, z alone made it 3.2e-6, and the LP ended a numerical error.
TEST(col_scale_integer_column_in_the_ray_tolerance) {
  const Index k = 40;
  struct Exact {
    Exact() { DualSimplex::set_safe_exact(1); }
    ~Exact() { DualSimplex::set_safe_exact(-1); }
  } exact;
  const auto ends = [&](int mode, bool integer, double d) {
    Lp lp;
    lp.c.assign(k + 1, 1.0), lp.cl.assign(k + 1, 0.0), lp.cu.assign(k + 1, 1e8);
    lp.cu[k] = kInf;
    lp.a.assign(2, std::vector<double>(k + 1, 1.0));
    lp.a[0][k] = 0.0, lp.a[1][k] = -0x1p-40;
    lp.rl = {-kInf, 1.0 + d}, lp.ru = {1.0, kInf};
    const ColScale on(mode);
    DualSimplex s;
    lp.load(s);
    s.set_integer_columns(ints_at(integer ? 2 : 1, k + 1, {k}));
    LpOptions opt;
    opt.farkas_tol_resolve = false;
    const LpStatus st = s.solve(opt);
    CHECK((s.col_scale(k) > 1.0) == (mode == 2 || (mode == 1 && !integer)));
    std::printf("  mode %d, z %s, d %g: %s, margin %g\n", mode, integer ? "integer" : "continuous", d, to_string(st),
                s.farkas_margin());
    return st;
  };
  for (const int mode : {1, 2}) {
    CHECK(ends(mode, false, 2.6e-6) == LpStatus::Infeasible);
    CHECK(ends(mode, true, 2.6e-6) == LpStatus::Infeasible);
    CHECK(ends(mode, true, 1.9e-6) == LpStatus::NumericalError);  // within the rows' tolerance: refused at any scale
  }
}

// Bounds changed, rows added (where the scaled column is tiny, then where it is not), removed, states saved and restored,
// copies: after each step the LP ends as its twin under the same step. Every second LP at 2, its tiny column integer.
TEST(col_scale_changes_after_the_first_solve) {
  std::mt19937 rng(42);
  int optimal = 0, kept = 0, dropped = 0;
  for (int it = 0; it < milp_test::sanitized_count(400, 4); ++it) {
    Index k = 0;
    Lp t = twin_lp(rng, {2, 5}, {3, 5}, &k);
    const int e = 24 + rng() % 8;  // the steps without a scale are solved on the tiny entries themselves
    const double f = std::ldexp(1.0, e);
    const int mode = 1 + it % 2;
    const ColScale on(mode);
    DualSimplex s;
    in_unit(t, k, e).load(s);
    s.set_integer_columns(ints_at(mode, t.n(), {k}));
    s.solve(LpOptions{});
    if (!CHECK(s.col_scale(k) > 1.0)) continue;
    const auto same = [&](DualSimplex& lp, const char* step) {
      DualSimplex ref;
      {
        const ColScale off(0);
        t.load(ref);
      }
      const LpStatus want = ref.solve(LpOptions{}), st = lp.solve(LpOptions{});
      bool ok = st == want;
      if (want == LpStatus::Optimal) {
        ++optimal;
        ok = ok && std::abs(lp.objective() - ref.objective()) <= 1e-6 * (1.0 + std::abs(ref.objective())) &&
             reads_as_twin(lp, t, in_unit(t, k, e), k, e);
      }
      if (!CHECK(ok)) {
        std::printf("  it %d, e %d, %s: %s %.17g, twin %s %.17g\n", it, e, step, to_string(st), lp.objective(),
                    to_string(want), ref.objective());
      }
    };
    DualSimplex::State state;
    s.save_state(state);
    const Lp at_state = t;
    t.cl[k] = -1.0, t.cu[k] = 1.0;
    s.set_col_bounds(k, -f, f);
    same(s, "bounds");
    DualSimplex copy = s;
    t.cu[k] = 0.0;
    copy.set_col_bounds(k, -f, 0.0);
    same(copy, "a copy's bounds");
    t.cu[k] = 1.0;
    // A row that holds column k beside an ordinary one: tiny there too.
    const Index o = (k + 1) % t.n();
    t.a.push_back(std::vector<double>(t.n(), 0.0)), t.rl.push_back(-kInf), t.ru.push_back(2.0);
    t.a.back()[k] = 3.0, t.a.back()[o] = 1.0;
    s.add_rows(1, {0, 2}, {std::min(k, o), std::max(k, o)}, {k < o ? 3.0 / f : 1.0, k < o ? 1.0 : 3.0 / f}, {-kInf}, {2.0});
    same(s, "a row added");
    kept += s.col_scale(k) > 1.0;
    DualSimplex::State after;
    s.save_state(after);
    const Lp at_after = t;
    // Alone in its row: not tiny any more.
    t.a.push_back(std::vector<double>(t.n(), 0.0)), t.rl.push_back(-kInf), t.ru.push_back(0.5);
    t.a.back()[k] = 1.0;
    s.add_rows(1, {0, 1}, {k}, {1.0 / f}, {-kInf}, {0.5});
    same(s, "a row of its own added");
    dropped += s.col_scale(k) == 1.0;
    s.remove_rows({t.m() - 1});
    t = at_after;
    same(s, "that row removed");
    s.restore_state(after);  // saved with the scale on: its basis only
    same(s, "the state before that row");
    s.remove_rows({t.m() - 1});
    t = at_state;
    s.restore_state(state);
    s.set_col_bounds(k, t.cl[k] * f, t.cu[k] * f);
    same(s, "the first state");
  }
  CHECK(optimal > 100 && kept > 0 && kept == dropped);
  std::printf("  %d optimal, %d scales kept and then dropped\n", optimal, kept);
}

// Two tiny columns, a and b. A row that holds a alone takes both scales off and the next solve scales b only; when the row
// is gone a is scaled again, beside b's scale, which is still in force and has to stay. Until the review of 3c19414c it was
// overwritten by 1 while b's entries, cost and bounds kept it: b read 2^-30 of its value, and the last step of the first LP
// below was answered -5, OPTIMAL, for -3. Every second LP at 2 with a integer, b continuous.
//
// With one scale off that column is tiny again, and a claim may rest on it: one of the LPs here (it = 229) is unbounded,
// but its ray moves a bounded column by 6e-10. MILP_LP_RAY_VERIFY refuses it and solves again without any scale; that solve
// may end NUMERIC, as it has lost the column, and the next one has the scales back. Until T-0790 they stayed off, and the
// same LP, still unbounded, ended OPTIMAL at -44.53 after the change of b's bounds.
TEST(col_scale_two_tiny_columns_chosen_again) {
  const RayVerify verify(1);
  std::mt19937 rng(697);
  int optimal = 0, chosen = 0, refused = 0, after = 0;
  for (int it = 0; it < milp_test::sanitized_count(400, 4); ++it) {
    Lp t;
    Index a = 2, b = 3;
    int ea = 30, eb = 30;
    const int mode = 1 + it % 2;
    if (it < 2) {  // min -y0 - y1; y0 <= a, y1 <= b, y0 + a <= 4, y1 + b <= 6
      t.c = {-1.0, -1.0, 0.0, 0.0};
      t.cl.assign(4, 0.0), t.cu = {kInf, kInf, 10.0, 10.0};
      t.a = {{1.0, 0.0, -1.0, 0.0}, {0.0, 1.0, 0.0, -1.0}, {1.0, 0.0, 1.0, 0.0}, {0.0, 1.0, 0.0, 1.0}};
      t.rl.assign(4, -kInf), t.ru = {0.0, 0.0, 4.0, 6.0};
    } else {
      t = twin_lp(rng, {2, 5}, {4, 5}, &a);
      b = (a + 1 + rng() % (t.n() - 1)) % t.n();
      const double v = 1.0 + rng() % 4;
      t.a[rng() % t.m()][b] = v;
      for (Index i = 0; i < t.m(); ++i) {  // an ordinary column in every row: a and b are tiny in all of them
        Index o = rng() % t.n();
        while (o == a || o == b) o = (o + 1) % t.n();
        if (t.a[i][o] == 0.0) t.a[i][o] = 1.0 + rng() % 4;
      }
      ea = 24 + rng() % 8, eb = 24 + rng() % 8;
    }
    std::vector<double> u(t.n(), 1.0);
    u[a] = std::ldexp(1.0, ea), u[b] = std::ldexp(1.0, eb);
    const ColScale on(mode);
    DualSimplex s;
    in_unit(in_unit(t, a, ea), b, eb).load(s);
    s.set_integer_columns(ints_at(mode, t.n(), {a}));
    const auto same = [&](const char* step) {
      DualSimplex ref;
      {
        const ColScale off(0);
        t.load(ref);
      }
      const bool off = s.rows_unscaled();
      const LpStatus want = ref.solve(LpOptions{}), st = s.solve(LpOptions{});
      after += off;
      refused += s.rows_unscaled();
      if (s.rows_unscaled() && st == LpStatus::NumericalError) return;
      bool ok = st == want;
      if (want == LpStatus::Optimal) {
        ++optimal;
        ok = ok && std::abs(s.objective() - ref.objective()) <= 1e-6 * (1.0 + std::abs(ref.objective())) &&
             reads_as_twin(s, t, in_unit(in_unit(t, a, ea), b, eb), u);
      }
      if (!CHECK(ok)) {
        std::printf("  it %d, %s: %s %.17g, twin %s %.17g\n", it, step, to_string(st), s.objective(), to_string(want),
                    ref.objective());
      }
    };
    const auto add = [&](Index j, double side) {  // x_j <= side (the twin's units), a row of its own
      t.a.push_back(std::vector<double>(t.n(), 0.0)), t.rl.push_back(-kInf), t.ru.push_back(side);
      t.a.back()[j] = 1.0;
      s.add_rows(1, {0, 1}, {j}, {1.0 / u[j]}, {-kInf}, {side});
    };
    const auto remove = [&](Index i) {
      t.a.erase(t.a.begin() + i), t.rl.erase(t.rl.begin() + i), t.ru.erase(t.ru.begin() + i);
      s.remove_rows({i});
    };
    const auto bounds = [&](Index j, double lo, double hi) {
      t.cl[j] = lo, t.cu[j] = hi;
      s.set_col_bounds(j, lo * u[j], hi * u[j]);
    };
    // Which scales are in force after a solve: none where its own claim was refused.
    const auto scales = [&](double wa, double wb) {
      return s.rows_unscaled() ? s.col_scale(a) == 1.0 && s.col_scale(b) == 1.0 : s.col_scale(a) == wa && s.col_scale(b) == wb;
    };
    same("loaded");
    const double sa = s.col_scale(a), sb = s.col_scale(b);
    if (!CHECK(sa > 1.0 && sb > 1.0)) continue;
    if (it < 2) CHECK(std::abs(s.objective() + 5.0) <= 1e-6);
    add(a, 1.0);
    same("a row of a alone");
    CHECK(scales(1.0, sb));
    if (it < 2) CHECK(std::abs(s.objective() + 4.0) <= 1e-6);
    remove(t.m() - 1);
    same("that row removed");
    CHECK(scales(sa, sb));
    chosen += s.col_scale(a) == sa && s.col_scale(b) == sb;
    if (it < 2) CHECK(std::abs(s.objective() + 5.0) <= 1e-6);
    bounds(b, 0.0, 1.0);
    same("b's bounds");
    if (it < 2) CHECK(std::abs(s.objective() + 3.0) <= 1e-6);
    // The other way round, with a's scale in force; then a row that is in nobody's way: the scales stay as they are.
    add(b, 0.5);
    same("a row of b alone");
    CHECK(scales(sa, 1.0));
    bounds(a, -1.0, 2.0);
    same("a's bounds");
    Index o = 0;
    while (o == a || o == b) ++o;
    add(o, 3.0);
    same("a row of an ordinary column");
    remove(t.m() - 2);
    same("b's row removed");
    CHECK(scales(sa, sb));
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const bool off = s.rows_unscaled();
    remove(t.m() - 1);
    same("the ordinary column's row removed");
    CHECK(scales(sa, sb) && (off || since(c0).col_scale_cols == 0));
  }
  CHECK(optimal > 8 && chosen > 0);
  if (milp_test::sanitized_count(400, 4) == 400) CHECK(after > 0);  // it = 229
  std::printf("  %d optimal, %d LPs with both scales back, %d solves with a refused ray, %d after one\n", optimal, chosen,
              refused, after);
}

// T-0902: the LP that failed the test above on Windows in v0.17.9's dev CI ("it 394, a row of a alone: optimal
// -84.999999999999986, twin unbounded -66"). That version of the test drew the two numbers of an entry in one expression
// and two arguments of one call in the compiler's order, so MSVC drew other LPs than clang and gcc (main draws each number
// in a statement of its own since T-0790: the same LPs everywhere, and this one is not among them). Its 394th: a = x1 in
// the unit 2^26, b = x0 in 2^29, the switch at 1. Unbounded in rationals before and after the row x1 <= 1 (the ray below,
// cost -5), but in the LP's own units no ray gains more than 173 / 2^33 = 2.0e-8 per unit of its largest entry, under the
// dual tolerance 1e-7: the class band-ray (T-0841), where OPTIMAL is told apart from UNBOUNDED, not wrong. Loaded, every
// mode answers UNBOUNDED, and so does a fresh load of the LP with the row (the CLI too). After the row of a alone (a keeps
// scale 1: the case the switch does not cover, simplex.hpp) the next solve ends OPTIMAL at -85 at once, with the switch
// off as well: the default's answer, not the switch's. Today's answer is pinned; when a cure of band-ray (T-0901) answers
// it UNBOUNDED, this check changes with it.
TEST(col_scale_windows_lp_394_band_ray) {
  const RayVerify verify(1);
  enum { kB = 0, kA = 1 };
  Lp t;
  t.c = {-1.0, -1.0, 0.0, -2.0, -1.0, 3.0, -1.0};
  t.cl = {-kInf, -kInf, 0.0, -kInf, 0.0, -2.0, 0.0}, t.cu = {kInf, kInf, 2.0, kInf, 5.0, 5.0, kInf};
  t.a = {{-1.0, 4.0, 0.0, 0.0, 0.0, -3.0, 5.0},
         {1.0, 0.0, 2.0, -5.0, 4.0, 0.0, 1.0},
         {0.0, 0.0, 4.0, 0.0, 3.0, 0.0, 1.0},
         {0.0, 5.0, 3.0, 1.0, -5.0, -4.0, 3.0}};
  t.rl = {-4.0, 0.0, -6.0, -kInf}, t.ru = {kInf, kInf, kInf, 8.0};
  const std::vector<double> ray{61.0 / 21.0, -1.0, 0.0, 6.0 / 7.0, 0.0, 0.0, 29.0 / 21.0};
  Lp with_row = t;
  with_row.a.push_back({0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}), with_row.rl.push_back(-kInf), with_row.ru.push_back(1.0);
  CHECK(is_ray(t, ray) && is_ray(with_row, ray));
  const double ua = std::ldexp(1.0, 26), ub = std::ldexp(1.0, 29);
  for (const int mode : {0, 1, 2}) {
    const ColScale on(mode);
    const double wa = mode == 0 ? 1.0 : 8192.0, wb = mode == 0 ? 1.0 : 262144.0;
    DualSimplex s;
    in_unit(in_unit(t, kA, 26), kB, 29).load(s);
    s.set_integer_columns(ints_at(mode, t.n(), {kA}));
    CHECK(s.solve(LpOptions{}) == LpStatus::Unbounded);
    CHECK(s.col_scale(kA) == wa && s.col_scale(kB) == wb);
    s.add_rows(1, {0, 1}, {kA}, {1.0 / ua}, {-kInf}, {1.0});  // x1 <= 1
    const LpStatus st = s.solve(LpOptions{});
    CHECK(s.col_scale(kA) == 1.0 && s.col_scale(kB) == wb);
    std::vector<double> x = s.col_values();
    x[kA] /= ua, x[kB] /= ub;
    if (!CHECK(st == LpStatus::Optimal && std::abs(s.objective() + 85.0) <= 1e-6 && feasible(with_row, x, 1e-6)))
      std::printf("  mode %d, a row of a alone: %s %.17g (pinned: optimal -85)\n", mode, to_string(st), s.objective());
    DualSimplex fresh;
    in_unit(in_unit(with_row, kA, 26), kB, 29).load(fresh);
    fresh.set_integer_columns(ints_at(mode, t.n(), {kA}));
    CHECK(fresh.solve(LpOptions{}) == LpStatus::Unbounded);
  }
}

// T-0790: a column that is tiny in every row only since rows came or went is chosen at the next solve, as a fresh load() of
// the same rows would. Until then it kept scale 1 until the next load(), and its entries were lost.
// max y over y - t x <= 0, y + z <= 4, x, y, z >= 0, t = 2^-e: 4; without the second row unbounded.
TEST(col_scale_column_tiny_only_after_a_change_of_rows) {
  enum { kX, kY, kZ, kW };
  for (const int e : {30, 40, 50, 60}) {
    for (const int mode : {1, 2}) {
      const ColScale on(mode);
      const double t = std::ldexp(1.0, -e), unit = std::ldexp(1.0, e);
      const std::vector<double> cost{0.0, -1.0, 0.0, 0.0}, lo(4, 0.0), up(4, kInf);
      const auto loaded = [&](DualSimplex& s, Index rows, const std::vector<Index>& J, const std::vector<Index>& I,
                              const std::vector<double>& V, const std::vector<double>& ru) {
        s.load(SparseMatrix::from_triplets(4, rows, J, I, V), cost, lo, up, std::vector<double>(rows, -kInf), ru);
        s.set_integer_columns(ints_at(mode, 4, {kX}));
      };
      const auto ends = [&](DualSimplex& s, LpStatus want) {
        CHECK(s.solve(LpOptions{}) == want);
        CHECK(s.col_scale(kX) == unit && s.col_scale(kY) == 1.0 && s.col_scale(kZ) == 1.0);
        if (want == LpStatus::Optimal) CHECK(std::abs(s.objective() + 4.0) <= 1e-6);
      };
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      // x is empty at load(), and its row comes later.
      DualSimplex s;
      loaded(s, 1, {kY, kZ}, {0, 0}, {1.0, 1.0}, {4.0});
      CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && s.col_scale(kX) == 1.0);
      s.add_rows(1, {0, 2}, {kX, kY}, {-t, 1.0}, {-kInf}, {0.0});
      ends(s, LpStatus::Optimal);
      s.remove_rows({0});
      ends(s, LpStatus::Unbounded);
      // x - w <= 0 holds x as an ordinary column; without it x is tiny in its other row.
      DualSimplex r;
      loaded(r, 3, {kX, kW, kX, kY, kY, kZ}, {0, 0, 1, 1, 2, 2}, {1.0, -1.0, -t, 1.0, 1.0, 1.0}, {0.0, 0.0, 4.0});
      r.solve(LpOptions{});
      CHECK(r.col_scale(kX) == 1.0);
      r.remove_rows({0});
      ends(r, LpStatus::Optimal);
      r.remove_rows({1});
      ends(r, LpStatus::Unbounded);
      CHECK(since(c0).col_scale_cols == 2 && since(c0).col_scale_moved == 2 && since(c0).col_scale_again == 4);
    }
  }
  // No row with a tiny entry: rows come and go and nothing is looked at again.
  const ColScale on(2);
  DualSimplex s;
  s.load(SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0}), {-1.0, 0.0}, {0.0, 0.0}, {kInf, kInf}, {-kInf}, {4.0});
  CHECK(s.solve(LpOptions{}) == LpStatus::Optimal);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  s.add_rows(1, {0, 2}, {0, 1}, {1.0, 3.0}, {-kInf}, {3.0});
  CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && std::abs(s.objective() + 3.0) <= 1e-9);
  s.remove_rows({1});
  CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && std::abs(s.objective() + 4.0) <= 1e-9);
  CHECK(since(c0).col_scale_again == 0);
}

// One object through rows that come and go, bounds and sides, with one or two tiny columns that may be empty or ordinary
// in a row for a while: at every solve it has the scales of a fresh object of the same LP (T-0790), and where no tiny
// column is empty or alone in a row (it has scale 1 then) it ends as the twin.
TEST(col_scale_is_a_fresh_objects_after_every_change) {
  std::mt19937 rng(790);
  int optimal = 0, unbounded = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int it = 0; it < milp_test::sanitized_count(1500, 10); ++it) {
    Index a = 0;
    Lp t = twin_lp(rng, {2, 5}, {4, 5}, &a);
    const Index b = (a + 1 + rng() % (t.n() - 1)) % t.n();
    const auto ordinary = [&] {
      Index o = rng() % t.n();
      while (o == a || o == b) o = (o + 1) % t.n();
      return o;
    };
    if (it % 3 == 0)
      for (auto& row : t.a) row[a] = 0.0;  // empty at load()
    for (auto& row : t.a)
      if (const Index o = ordinary(); row[o] == 0.0) row[o] = 1.0 + rng() % 4;
    std::vector<double> u(t.n(), 1.0);
    const int ea = 24 + rng() % 30, eb = rng() % 2 ? 24 + rng() % 30 : 0;
    u[a] = std::ldexp(1.0, ea), u[b] = std::ldexp(1.0, eb);
    const int mode = 1 + it % 2;
    const ColScale on(mode);
    const auto load = [&](DualSimplex& s) {
      in_unit(in_unit(t, a, ea), b, eb).load(s);
      s.set_integer_columns(ints_at(mode, t.n(), {a}));
    };
    DualSimplex s;
    load(s);
    for (int step = 0; step < 10; ++step) {
      DualSimplex ref, fresh;
      load(fresh);
      {
        const ColScale off(0);
        t.load(ref);
      }
      const LpStatus st = s.solve(LpOptions{}), want = ref.solve(LpOptions{});
      fresh.solve(LpOptions{});
      bool ok = true, judged = true;
      if (!s.rows_unscaled() && !fresh.rows_unscaled()) {
        for (Index j = 0; j < t.n(); ++j) ok = ok && s.col_scale(j) == fresh.col_scale(j);
        for (Index i = 0; i < t.m(); ++i) ok = ok && s.row_scale(i) == fresh.row_scale(i);
      }
      for (const Index j : {a, b}) judged = judged && (u[j] == 1.0 || s.col_scale(j) > 1.0);
      if (judged) {
        ok = ok && st == want;
        if (want == LpStatus::Optimal) ok = ok && std::abs(s.objective() - ref.objective()) <= 1e-6 * (1.0 + std::abs(ref.objective()));
        optimal += want == LpStatus::Optimal, unbounded += want == LpStatus::Unbounded;
      }
      if (!CHECK(ok)) {
        std::printf("  it %d, step %d: %s %.17g, twin %s %.17g, scales %g %g, fresh %g %g\n", it, step, to_string(st),
                    s.objective(), to_string(want), ref.objective(), s.col_scale(a), s.col_scale(b), fresh.col_scale(a),
                    fresh.col_scale(b));
      }
      const int kind = rng() % 5;
      if (kind == 0) {
        const Index j = rng() % 2 ? a : b;
        t.cl[j] = rng() % 3 ? -static_cast<double>(rng() % 4) : -kInf, t.cu[j] = rng() % 3 ? static_cast<double>(rng() % 5) : kInf;
        s.set_col_bounds(j, t.cl[j] * u[j], t.cu[j] * u[j]);
      } else if (kind <= 2) {  // a row with an ordinary column and maybe a, or with a tiny column alone
        std::vector<double> row(t.n(), 0.0), v;
        if (rng() % 4) {
          const double w = 1.0 + rng() % 3;
          row[ordinary()] = w;
          row[a] = static_cast<double>(rng() % 3) - 1.0;
        } else {
          row[rng() % 2 ? a : b] = 1.0;
        }
        std::vector<Index> idx;
        for (Index j = 0; j < t.n(); ++j)
          if (row[j] != 0.0) idx.push_back(j), v.push_back(row[j] / u[j]);
        const double side = static_cast<double>(rng() % 12);
        t.a.push_back(row), t.rl.push_back(-kInf), t.ru.push_back(side);
        s.add_rows(1, {0, static_cast<Index>(idx.size())}, idx, v, {-kInf}, {side});
      } else if (t.m() > 1) {
        const Index i = rng() % t.m();
        t.a.erase(t.a.begin() + i), t.rl.erase(t.rl.begin() + i), t.ru.erase(t.ru.begin() + i);
        s.remove_rows({i});
      }
    }
  }
  const DualSimplex::CheckCounts c = since(c0);
  std::printf("  %d optimal, %d unbounded; chosen again in %lld solves, changed in %lld, after a refused ray %lld\n", optimal,
              unbounded, c.col_scale_again, c.col_scale_moved, c.col_scale_back);
  CHECK(optimal > 5 && c.col_scale_moved > 5 && c.col_scale_again > c.col_scale_moved);
}

// With MILP_LP_RAY_VERIFY too: the third refused claim solves again with the columns' scales off, as the rows', and the LP
// ends as its twin; the solve after it has both scales again (T-0790). Every second LP at 2, its tiny column integer.
TEST(col_scale_goes_with_the_rows_at_a_refused_ray) {
  const char* cold = std::getenv("MILP_LP_PRIMAL_COLD");
  if (!DualSimplex::unbounded_check_enabled() || (cold && std::atof(cold) != 0.0)) return;
  const RayVerify verify(1);
  std::mt19937 rng(12);
  int retried = 0, retried_int = 0;
  for (int it = 0; it < 2000 && (retried < 10 || retried_int < 5); ++it) {
    // A covering LP (bounded, the slack basis dual feasible); the first three ratio tests of its clean-up claim Unbounded.
    Lp t;
    const Index n = 6 + rng() % 20, m = 4 + rng() % 12, k = rng() % n;
    t.a.assign(m, std::vector<double>(n, 0.0)), t.rl.assign(m, 0.0), t.ru.assign(m, kInf);
    for (Index j = 0; j < n; ++j) {
      t.c.push_back(1.0 + std::pow(10.0, -7.0 + 2.0 * (rng() % 1000) / 1000.0)), t.cl.push_back(0.0), t.cu.push_back(kInf);
      for (Index i = 0; i < m; ++i)
        if (rng() % 100 < 35) t.a[i][j] = 1.0 + rng() % 3;
    }
    for (Index i = 0; i < m; ++i) t.a[i][(k + 1 + rng() % (n - 1)) % n] = 1.0, t.rl[i] = 1.0 + rng() % 4;
    t.a[rng() % m][k] = 1.0;
    DualSimplex ref, s;
    {
      const ColScale off(0);
      t.load(ref);
    }
    REQUIRE(ref.solve(LpOptions{}) == LpStatus::Optimal);
    const int mode = 1 + it % 2;
    const ColScale on(mode);
    in_unit(t, k, 30).load(s);
    s.set_integer_columns(ints_at(mode, n, {k}));
    s.set_test_unbounded(3);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(LpOptions{});
    CHECK(since(c0).col_scale_cols == 1);
    if (since(c0).ray_verify_retries == 0) continue;
    ++retried, retried_int += mode == 2;
    CHECK(s.rows_unscaled() && s.col_scale(k) == 1.0);
    // The costs differ by 1e-7 to 1e-5 only, so a basis inside the dual tolerance may be another one than the twin's.
    if (!CHECK(st == LpStatus::Optimal && std::abs(s.objective() - ref.objective()) <= 1e-5 * (1.0 + ref.objective())))
      std::printf("  it %d: %s %.17g, twin %.17g\n", it, to_string(st), s.objective(), ref.objective());
    CHECK(since(c0).col_scale_off == 1 && since(c0).col_scale_back == 0);
    // The next solve puts all scales back (T-0790), the rows' as load() chose them, whatever came in between: a basis
    // saved under the old scales, one saved without them, rows added and removed, new sides.
    DualSimplex fresh;
    in_unit(t, k, 30).load(fresh);
    fresh.set_integer_columns(ints_at(mode, n, {k}));
    REQUIRE(fresh.solve(LpOptions{}) == LpStatus::Optimal && fresh.col_scale(k) > 1.0);
    DualSimplex::State unscaled;
    s.save_state(unscaled);
    if (it % 3 == 0) {
      s.add_rows(1, {0, 1}, {(k + 1) % n}, {3.0}, {-kInf}, {1e6});
      CHECK(s.row_scale(m) == 1.0);
      if (it % 2) s.remove_rows({m});
    }
    s.set_row_bounds(0, t.rl[0] + 1.0, kInf);
    s.set_row_bounds(0, t.rl[0], kInf);
    s.set_col_bounds(k, 0.0, 0x1p50);  // 2^20 in the twin's unit: far from binding
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && !s.rows_unscaled() && s.col_scale(k) == fresh.col_scale(k));
    CHECK(since(c1).col_scale_back == 1 && since(c1).col_scale_cols == 1 && since(c1).col_scale_off == 0);
    for (Index i = 0; i < m; ++i) CHECK(s.row_scale(i) == fresh.row_scale(i));
    CHECK(std::abs(s.objective() - ref.objective()) <= 1e-5 * (1.0 + ref.objective()));
    if (s.num_rows() == m) {
      DualSimplex::State scaled;
      s.save_state(scaled);
      s.restore_state(unscaled);  // of the unscaled LP: its basis only
      CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && s.col_scale(k) == fresh.col_scale(k));
      CHECK(std::abs(s.objective() - ref.objective()) <= 1e-5 * (1.0 + ref.objective()));
      s.restore_state(scaled);
      CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && since(c1).col_scale_back == 1);
      CHECK(std::abs(s.objective() - ref.objective()) <= 1e-5 * (1.0 + ref.objective()));
    }
  }
  CHECK(retried > retried_int && retried_int > 0);
  std::printf("  %d solved again unscaled, %d with an integer column\n", retried, retried_int);
}

// Small MIPs with one tiny continuous column through the whole solver: the twin's optimum. With presolve only to e = 34:
// beyond, about 1 of 100 is still wrong, with the switch or without, by two other causes. Presolve calls the column an
// implied integer and a Gomory or MIR cut loses its coefficient (a - floor(a) is 1 for a = -2^-54), or presolve leaves the
// column alone in a row, where it is not tiny, with a cost under the dual tolerance. With MILP_COL_UNIT=0, else the search
// gets the column in the twin's unit and the LP has nothing to scale; and as shipped (on since T-0938).
TEST(col_scale_random_mips_end_as_their_twins) {
  std::mt19937 rng(5);
  int optimal = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int it = 0; it < milp_test::sanitized_count(300, 5); ++it) {
    Index k = 0;
    Lp t = twin_lp(rng, {3, 4}, {4, 5}, &k);
    std::vector<char> is_int(t.n(), 0);
    for (Index j = 0; j < t.n(); ++j) {
      is_int[j] = j != k && rng() % 3 > 0;
      t.cl[j] = std::max(t.cl[j], -6.0), t.cu[j] = std::min(t.cu[j], 6.0);
    }
    const int e = 30 + rng() % 31;
    SolveResult want;
    {
      const ColScale off(0);
      want = solve(model_of(t, is_int), quiet(true));
    }
    const ColScale on(1);
    const Model m = model_of(in_unit(t, k, e), is_int);
    for (const bool shipped : {false, true}) {
      const milp_test::ScopedEnv unit("MILP_COL_UNIT", shipped ? nullptr : "0");
      for (const bool presolve : {false, true}) {
        if (presolve && e > 34) continue;
        const SolveResult r = solve(m, quiet(presolve));
        const double tol = 1e-6 * (1.0 + std::abs(want.objective));
        const bool ok = r.status == want.status &&
                        (want.status != Status::Optimal || std::abs(r.objective - want.objective) <= tol);
        if (!CHECK(ok)) {
          std::printf("  it %d, e %d, presolve %d, shipped %d: %s %.17g, twin %s %.17g\n", it, e, presolve, shipped,
                      to_string(r.status), r.objective, to_string(want.status), want.objective);
        }
      }
    }
    optimal += want.status == Status::Optimal;
  }
  CHECK(optimal > 20 && since(c0).col_scale_lps > 100);
  std::printf("  %d optimal, %lld LPs scaled, %lld solves\n", optimal, since(c0).col_scale_lps, since(c0).col_scale_solves);
}

// The same at 2 with the tiny column integer too (T-0766), and MILP_CUT_FRAC_SAFE on: its lattice of 2^-e is finer than
// the tolerance in the twin's units, so the reference is the twin with column k continuous. With the column unbounded above
// too: main's wrong answers come from there (T-0764). Without the switch 1 of 100 of these solves ends wrong and 28 of 100 at
// the node limit. With it one model (it 261) still does, its incumbent short of the optimum: a child that a branching on
// the tiny column leaves infeasible by one step of the lattice, 2^-46, is not provably so, and the search goes down the
// steps one by one. So a few node limits are let through, and no other end. An optimum better than the twin's by more than
// the test's tolerance must be shown by its point: the integers exact, every row and bound of the model met to 1e-6. Under
// clang on x86, it 155 ends so: -2.2500044 for -2.25, where the rows and bounds relaxed by 1e-6 allow -2.2500049.
TEST(col_scale_random_mips_with_a_tiny_integer_column) {
  const CutFracSafe cuts;
  std::mt19937 rng(766);
  int optimal = 0, unbounded = 0, limit = 0, band = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int it = 0; it < milp_test::sanitized_count(300, 5); ++it) {
    Index k = 0;
    Lp t = twin_lp(rng, {3, 4}, {4, 5}, &k);
    std::vector<char> is_int(t.n(), 0);
    for (Index j = 0; j < t.n(); ++j) {
      is_int[j] = j != k && rng() % 3 > 0;
      t.cl[j] = std::max(t.cl[j], -6.0);
      if (j != k || it % 2 == 0) t.cu[j] = std::min(t.cu[j], 6.0);
    }
    if (it % 2 == 1) t.cu[k] = kInf;
    const int e = 30 + rng() % 31;
    SolveResult want;
    {
      const ColScale off(0);
      want = solve(model_of(t, is_int), quiet(true));
    }
    is_int[k] = 1;
    const ColScale on(2);
    const Lp tiny = in_unit(t, k, e);
    const Model m = model_of(tiny, is_int);
    for (const bool presolve : {false, true}) {
      SolverParams p = quiet(presolve);
      p.node_limit = 2000;
      const SolveResult r = solve(m, p);
      const double tol = 1e-6 * (1.0 + std::abs(want.objective));
      if (r.status == Status::NodeLimit && want.status == Status::Optimal && r.objective >= want.objective - tol) {
        ++limit;
        continue;
      }
      bool ok = r.status == want.status &&
                (want.status != Status::Optimal || std::abs(r.objective - want.objective) <= tol);
      if (!ok && r.status == Status::Optimal && want.status == Status::Optimal && r.objective < want.objective) {
        std::vector<double> x = r.x;
        double obj = 0.0;
        for (Index j = 0; j < tiny.n(); ++j) {
          if (is_int[j]) x[j] = std::round(x[j]);
          obj += tiny.c[j] * x[j];
        }
        ok = feasible(tiny, x, 1e-6) && std::abs(r.objective - obj) <= tol;
        band += ok;
      }
      if (!CHECK(ok)) {
        std::printf("  it %d, e %d, presolve %d: %s %.17g, twin %s %.17g, x", it, e, presolve, to_string(r.status),
                    r.objective, to_string(want.status), want.objective);
        for (const double v : r.x) std::printf(" %.17g", v);
        std::printf("\n");
      }
    }
    optimal += want.status == Status::Optimal, unbounded += want.status == Status::Unbounded;
  }
  CHECK(optimal > 20 && unbounded > 0 && since(c0).col_scale_int_cols > 100);
  CHECK(limit <= 6 && band <= 3);  // 1 and 0.5 of 100
  std::printf("  %d optimal, %d unbounded, %d solves at the node limit, %d better inside the tolerance, "
              "%lld integer columns scaled, %lld solves\n",
              optimal, unbounded, limit, band, since(c0).col_scale_int_cols, since(c0).col_scale_solves);
}

// T-0764's five models (T-0758's generator #197, #200, #215, #251, #284; optima in exact arithmetic), every column an
// integer, the last one tiny: INFEASIBLE four times and OPTIMAL -5 for the unbounded #284, with presolve and without.
TEST(col_scale_integer_column_cases) {
  const double I = kInf;
  struct Case {
    const char* name;
    Lp lp;
    Status status;
    double opt;
  };
  const std::vector<Case> cases = {
      {"197",
       {{3, 3, -3, -0x1p-46},
        {-3, 0, -3, 0},
        {2, 5, -1, I},
        {-6, -I, -I},
        {I, -1, -4},
        {{2, 3, -6, 0x1p-47}, {0, 6, -2, -0x1.8p-46}, {0, 0, -2, -0x1p-47}}},
       Status::Unbounded,
       0.0},
      {"200",
       {{-3, 5, 4, 0x1.8p-46},
        {-2, -1, 0, 0},
        {2, 5, 4, I},
        {1, -I, -I},
        {I, -3, 0},
        {{0, 0, 5, 0x1p-48}, {0, 6, 1, -0x1p-46}, {0, -3, 0, 0}}},
       Status::Optimal,
       0.0},
      {"215",
       {{5, -2, 5, 0x1p-44},
        {0, -2, -2, 0},
        {3, 0, 1, I},
        {-I, 4, -I},
        {3, I, 0},
        {{0, -4, -5, -0x1.8p-43}, {-4, 2, 0, 0x1p-44}, {-7, 0, -7, -0x1p-44}}},
       Status::Optimal,
       2.0},
      {"251",
       {{-5, -4, 0x1p-55}, {-1, -1, 0}, {2, 0, I}, {-I, 9}, {-5, I}, {{6, 3, -0x1.8p-54}, {-3, 0, 0x1p-54}}},
       Status::Optimal,
       -2.5},
      {"284",
       {{-2, 3, 3, 2, -0x1p-56},
        {0, -1, 0, -3, 0},
        {2, 4, 5, 0, I},
        {-2, -I},
        {I, 0},
        {{4, -4, 2, 6, 0x1p-56}, {6, 2, 7, 1, 0}}},
       Status::Unbounded,
       0.0},
  };
  const CutFracSafe cuts;
  const ColScale on(2);
  for (const Case& c : cases) {
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    for (const bool presolve : {false, true}) {
      const SolveResult r = solve(model_of(c.lp, std::vector<char>(c.lp.n(), 1)), quiet(presolve));
      const bool ok = r.status == c.status && (c.status != Status::Optimal || std::abs(r.objective - c.opt) <= 1e-5);
      if (!CHECK(ok))
        std::printf("  %s, presolve %d: %s %.17g, not %.17g\n", c.name, presolve, to_string(r.status), r.objective, c.opt);
    }
    CHECK(since(c0).col_scale_int_cols > 0);
  }
}

// T-0694's cases 1 (#116) and 4 (#275) and #16984 of T-0693's family "ratio" (optima by its exact solver), all answered
// wrong without the switch: -2.2e-08, 3.7e-09 (without presolve) and, with presolve, #16984. Its x1 has 2^-16 beside
// 2^30 and 2^17.6: after presolve the row-scaled entry is 2^-12, tiny only beside its row's largest.
TEST(col_scale_ratio_cases) {
  const double I = kInf;
  struct Case {
    const char* name;
    Lp lp;
    double opt;
  };
  const std::vector<Case> cases = {
      {"116",
       {{-0x1.cp-4, 0x1.8p-28, 0, -0x1p-27},
        {0, -4, -I, 0},
        {4096, 0, I, 0x1p36},
        {-1.125},
        {I},
        {{-0x1.4p21, 0, 0x1p-28, -0.125}}},
       -960.0000000223517},
      {"275", {{0x1p-33, 0, 0}, {-I, -64, -0.4375}, {32, I, I}, {512}, {512}, {{0x1p-34, 0, -786432}}}, -687104.0},
      {"16984",
       {{-1, 0, -0x1p-43, -7},
        {0, -8, -I, -I},
        {131072, I, 0, 3},
        {-73728, -1280, -I},
        {-73728, I, 36},
        {{0, 0x1p-16, 0, 0x1.4p30}, {-256, 0x1.4p-16, 196608, 0}, {0x1p-29, 0, 0, -3072}}},
       -76444.61420514352},
  };
  for (const int mode : {1, 2}) {
    const ColScale on(mode);
    for (const Case& c : cases) {
      for (const bool presolve : {false, true}) {
        const SolveResult r = solve(model_of(c.lp), quiet(presolve));
        if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - c.opt) <= 1e-6 * (1.0 + std::abs(c.opt)))) {
          std::printf("  %s, mode %d, presolve %d: %s %.17g, not %.17g\n", c.name, mode, presolve, to_string(r.status),
                      r.objective, c.opt);
        }
      }
    }
  }
}

// The scale is no larger than the column needs. #154 is right with T-0697's relative floor; x3, 2^-23 of r3's largest
// entry, has the reduced cost -2.1e-14 there (its cost is 0): brought to that entry's size it passed the dual tolerance,
// entered, and -0.000305 was printed again.
TEST(col_scale_keeps_what_the_dual_floor_cures) {
  struct DualFloor {
    DualFloor() { DualSimplex::set_dual_floor(1), DualSimplex::set_ratio_range(2), DualSimplex::set_safe_hidden(1); }
    ~DualFloor() { DualSimplex::set_dual_floor(-1), DualSimplex::set_ratio_range(-1), DualSimplex::set_safe_hidden(-1); }
  } floor;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0697_case154.mps");
  for (const int mode : {1, 2}) {
    const ColScale on(mode);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    for (const bool presolve : {false, true}) {
      const SolveResult r = solve(m, quiet(presolve));
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -0.0005111694267774941, 1e-6);
    }
    CHECK(since(c0).col_scale_cols > 0);
  }
}

// T-0771: a scaled column's cost is its scale times the model's: 2.5 * 2^33. The rounding of the duals then leaves a basic
// column a reduced cost above the absolute dual tolerance, and with an infinite bound on it the safe bound was -inf at an
// optimum that the unscaled LP's duals prove (the first LP of the next test without a fused multiply-add, so on x86; here
// full 53-bit data, so that every build rounds). The tiny column is free with a cost of about 1, the others are boxed.
TEST(col_scale_safe_bound_holds_at_a_basic_column) {
  std::mt19937 rng(771);
  const auto blur = [&rng](double& v) { v *= 1.0 + std::ldexp(static_cast<double>(rng()), -34); };
  int proven = 0;
  for (int it = 0; it < milp_test::sanitized_count(1500, 5); ++it) {
    Index k = 0;
    Lp t = twin_lp(rng, {2, 5}, {2, 6}, &k);
    for (double& v : t.c) blur(v);
    for (auto& row : t.a)
      for (double& v : row) blur(v);
    for (Index j = 0; j < t.n(); ++j) t.cl[j] = std::max(t.cl[j], -50.0), t.cu[j] = std::min(t.cu[j], 50.0);
    t.cl[k] = -kInf, t.cu[k] = kInf;
    const int e = 30 + static_cast<int>(rng() % 11);
    t.c[k] = std::ldexp(1.0, e);
    blur(t.c[k]);
    const Lp lp = in_unit(t, k, e);
    DualSimplex ref;
    bool below = false;
    {
      const ColScale off(0);
      lp.load(ref);
      if (ref.solve(LpOptions{}) != LpStatus::Optimal) continue;
      ref.safe_objective(1e-7, &below);
      if (below) continue;
    }
    for (const int mode : {1, 2}) {
      const ColScale on(mode);
      DualSimplex s;
      lp.load(s);
      s.set_integer_columns(ints_at(mode, t.n(), {k}));
      if (!CHECK(s.solve(LpOptions{}) == LpStatus::Optimal && s.col_scale(k) > 1.0)) continue;
      const double v = s.safe_objective(1e-7, &below);
      // The duals are of size 2^e, so the bound carries their rounding on the boxes of 50 as well.
      const double tol = 1e-6 * (1.0 + std::abs(ref.objective())) + 4.0 * std::ldexp(50.0, e - 52);
      if (!CHECK(std::abs(v - ref.objective()) <= tol))
        std::printf("  it %d, mode %d, e %d: safe bound %.17g, unscaled %.17g\n", it, mode, e, v, ref.objective());
    }
    ++proven;
  }
  CHECK(proven > 100);
  std::printf("  %d optima proven\n", proven);
}

// #2358 and #3542 of the same family, right without the switch. A scaled column's value is tiny (x3 = -896 is 2^-46 times
// that), and the part of a pivot that an entry below the ftran's drop tolerance makes was missing from the basic values:
// the point missed the model's row by 3e-5 and passed the residual test, which is relative (primal_residuals_small). The
// solves with MILP_COL_UNIT=0, which leaves the scaling to the LP; the last ones as shipped (on since T-0938).
TEST(col_scale_values_meet_the_models_rows) {
  const double I = kInf;
  const std::vector<Lp> lps = {
      {{2.5, 640, 0, 0x1p-6},
       {-I, -131072, 0, -896},
       {I, 4096, 512, I},
       {-0.03125, 36864, 1},
       {I, 36864, 1},
       {{0x1.4p-22, 0, -1536, 0}, {0, 0x1p27, -0x1p-28, 0x1.4p-25}, {0x1p-7, 0, 0x1.4p28, 0x1p-18}}},
      {{0x1.cp-33, -0x1.8p-27, 0x1.8p-21},
       {-64, -1, -131072},
       {0.5, 256, 0},
       {0.0625},
       {0.0625},
       {{0, 0x1.8p-14, -6291456}}},
  };
  for (const Lp& lp : lps) {
    double obj[3] = {0.0, 0.0, 0.0};
    for (int mode = 0; mode < 3; ++mode) {  // at 2 every column is an integer one
      const ColScale on(mode);
      DualSimplex s;
      lp.load(s);
      s.set_integer_columns(std::vector<char>(lp.n(), mode == 2));
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
      CHECK((since(c0).col_scale_cols > 0) == (mode != 0));
      CHECK(feasible(lp, s.col_values(), 1e-6));
      obj[mode] = s.objective();
      const milp_test::ScopedEnv unit("MILP_COL_UNIT", "0");
      {
        const milp_test::ScopedEnv unproven("MILP_FIXED_LP_SAFE", "0");
        CHECK(solve(model_of(lp), quiet(false)).status == Status::Optimal);
      }
      // With nothing set the LP must prove its optimum too (MILP_FIXED_LP_SAFE, on since T-0723). Scaled, the first LP's
      // safe bound is -inf where no product is fused (x86): NUMERIC with the right value. Unscaled it is proven everywhere.
      const SolveResult r = solve(model_of(lp), quiet(false));
      CHECK(r.status == Status::Optimal || (mode != 0 && r.status == Status::NumericalError));
      CHECK_NEAR(r.objective, obj[mode], 1e-9 * (1.0 + std::abs(obj[mode])));
    }
    CHECK_NEAR(obj[1], obj[0], 1e-9 * (1.0 + std::abs(obj[0])));
    CHECK_NEAR(obj[2], obj[1], 1e-12 * (1.0 + std::abs(obj[0])));
    const SolveResult r = solve(model_of(lp), quiet(false));
    CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);  // NUMERIC on x86, as above
#if defined(__aarch64__)
    CHECK(r.status == Status::Optimal);
#endif
    CHECK_NEAR(r.objective, obj[0], 1e-9 * (1.0 + std::abs(obj[0])));
  }
}
