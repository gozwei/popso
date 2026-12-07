// Search fuzz with scaled magnitudes and a planted optimum (T-0110): the search's own steps (cuts, pruning,
// fixings, conflicts) on models whose optimum is known by construction, solved without presolve, so that an invalid
// cut, a wrong pruning or a wrong fixing shows even when the final answer happens to be right.
//
// The models. Each generator builds a model whose integer columns are a small core (at most 16384 assignments) and
// whose other columns ("free") are each the only non-core column of their rows: for a fixed core, every free column
// is optimal at an end of the interval its bounds and rows leave it (a closed form). Enumerating the core gives the
// optimum and an optimal point (planted), exact to 1e-9 + 1e-13 of each row's magnitude. A guard (in 3 of 4 cases)
// then ties a core binary that the optimum sets to 1 to a market-split system (1 to 3 equations sum_k a_ik u_k =
// b_i g over 6 to 12 binaries u of cost 0, with b the values at a random u* set to 1): the optimal value does not
// change, but a heuristic rarely finds a point with g = 1, so the tree must prove the optimum against a worse
// incumbent, where wrong prunings and fixings lose it. Then the model is moved to large magnitudes, as T-0107's
// presolve fuzz does (tests/test_presolve.cpp, scale_model): continuous columns scaled (1 to 1e5), shifted (10 to
// 1e9, half of the shifts 1e8 to 1e9: the column shift that found T-0107's search faults) or both; general integers
// shifted by integers (scale -1 or 1); rows scaled by up to 1e5 (both capped at a magnitude of 2e9). The planted
// point is mapped with its columns. The families (the faults and sites each one aims at):
//   objint    links x - (K + delta) y = 0 (K 1e5..1e7, delta 1e-4..1e-1, x continuous) priced so that y = 1 costs a
//             whole number plus a fraction against a cover alternative z of a whole cost: the relative
//             implied-integer test took the objective as integral (S1 of the audit T-0109, objint4; fixed in
//             v0.15.1).
//   aggcover  sum b_i - eps z <= cap (eps 1e-11..1e-9) with z <= U w (U 1e7..1e9): eps U buys a unit of capacity;
//             MIR's knapsack dropped -eps z without moving the side (S2, aggcov2; fixed in v0.15.1).
//   zerohalf  sum g_s x_s + (K + phi) p - K q = r (or <=), phi 0, a few ulp of K, or near 1e-9 / the column's range:
//             rows that zero-half takes as integral after rounding a fraction (the audit's doubtful D1).
//   implied   a_x x + A y + sum a_k v_k <= b with a small a_x (1e-3..1e-2), y binary, v small integers that the shift
//             moves to 1e9: the cancellation in implied bounds and variable bounds (doubtful D3, cuts/implied.cpp,
//             cuts/cut.cpp).
//   conflict  a free continuous f = gamma + sum alpha_k y_k (alpha 1e6..1e9) in knapsacks with a coefficient e
//             1e-12..1e-10, half of them with a side a whole number less a fraction (2e-6..8e-2) that e f makes up
//             for some y and not for others: conflict.cpp's drop of a tiny coefficient on a free column (doubtful
//             D2) without moving the side.
//   intclose  A y - v >= -(V - Delta), Delta / A 1e-8..1e-4: a binary within the integrality tolerance buys the slack
//             (T-0107's W1, integral_point_closes; T-0112).
//   margin    choose one option of value base + delta_k (delta 1e-2..1e1) through v_k >= L_k y_k with costs 1e2..1e4:
//             the shift makes the objective without its offset 1e11 or more, and a relative prune margin of that
//             loses the better option (T-0107's W2, prune_threshold; T-0111).
//
// The oracle. Each case is solved once (default settings but presolve off, one thread, a node limit of 20000, in
// deterministic mode: one binary gives a case the same verdict in every run and alone; see search_params) with
// MILP_DEBUG_SOL naming a file with the planted point; the solver's DEBUG-SOL lines (level 0, on stdout) are captured
// and read. A case fails when
//   - the answer is worse than the planted optimum by more than the gap (rel 1e-4 of |objective|, abs 1e-10) plus
//     1e-13 of the objective's magnitude (|offset| + sum |c_j x_j| at the planted point) plus 1e-9, or infeasible or
//     unbounded although the planted point holds in the scaled model to 1e-6;
//   - a better answer than the planted one is exact (its integers rounded, rows to 1e-9 + 1e-13 of their magnitude),
//     and the unscaled model's answer is so too: the generator's enumeration is wrong (not counted as the solver's
//     failure, but a test failure all the same);
//   - a line says that the search lost the planted point. Lines that hold for any feasible point are faults wherever
//     the point was loaded (the main search, or a sub-MIP whose bounds and rows it fits): a child bound above its
//     objective by more than the slack, a conflict without a cutoff that it violates, a node containing it closed
//     without an incumbent or a cutoff (in the main search). Lines that hold only below the cutoff (a cut it
//     violates, node, cut loop or root: cuts are made on bounds the root's reduced-cost fixing may have tightened; a
//     conflict with a cutoff, a step, a reduced-cost fixing or a branching that excludes it, a node containing it
//     closed) are faults in the main search when the incumbent (the line's cutoff, if it prints one) is missing or
//     worse than the optimum by more than the gap and the slack: a pruning that the gap allows cannot change the
//     answer; nor can a node closed on its integral LP point (the next line makes that point the incumbent), a root
//     "closed" and then solved again, or a branching by orbital fixing (see read_lines). In a sub-MIP (some have a
//     proximity objective) they are counted, not judged; the main search is back at the sub-MIP's summary line or
//     at the main search's next incumbent line. A "no child" line whose branching column has the optimum outside
//     the node by more than 1e-6 is counted (its own test is relative: 100 at 1e8).
//     The slack: lines print 10 digits, so 1e-9 of the values plus 1e-6 plus 1e-13 of the objective's magnitude.
// A better answer whose point is not exact is tolerance-level (counted); so is an infeasible answer where the
// planted point violates the scaled model by more than 1e-6. A case at the node limit or with a numerical error is
// skipped (counted). The planted point is not loaded by the search when it violates the scaled model by more than
// 1e-6 (absolute; rounding at 1e9): then only the final answer is judged (counted as "not loaded").
//
// Registration and the long fuzz: tests search_random_scaled_<family>_models; MILP_FUZZ_ITERS=<n> cases per test
// (none by default, as the scaled presolve fuzz: every family still hits faults open on main, among them the dual
// simplex stopping above the LP optimum when a long column has a tiny reduced cost),
// MILP_FUZZ_SEED=<seed>; filter search_random_scaled. Run each seed twice, the second time with MILP_LMIP=0 in the
// environment (the local-MIP heuristic finds the guarded optimum more often; its knob is read once per process).
// A change is compared with main on the same seeds, case by case: tools/fuzz_compare.py <main's job> <the change's
// job>, "B only" (each seed and arm a row). MILP_FUZZ_DEFAULT_MODE=1 solves in the default mode, whose verdicts vary
// from run to run.
// Every random draw is its own statement, and only integer arithmetic, +, -, *, /, round, floor, ceil and nextafter
// turn the draws into data: a seed draws the same models on every compiler and platform. MILP_FUZZ_DUMP=<dir> (an
// existing directory): failing cases as search_<family>_case<it>.mps with the planted point (one value per line, the
// MILP_DEBUG_SOL format) in .sol, and the unscaled model and point as _ref.mps and _ref.sol; MILP_FUZZ_DUMP_CASE=<it>
// also dumps that case. MILP_FUZZ_ONLY=<it>: only that case is solved, and its DEBUG-SOL lines are printed.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Random draws, one per call (the callers draw in separate statements).

class Draw {
 public:
  explicit Draw(unsigned seed) : g_(seed) {}
  unsigned raw() { return static_cast<unsigned>(g_()); }
  // Uniform in [lo, hi].
  int uni(int lo, int hi) {
    const unsigned r = raw();
    return lo + static_cast<int>(r % static_cast<unsigned>(hi - lo + 1));
  }
  // Uniform in [0, 1) from 53 random bits.
  double unit() {
    const double hi = static_cast<double>(raw() >> 5);
    const double lo = static_cast<double>(raw() >> 6);
    return (hi * 67108864.0 + lo) / 9007199254740992.0;
  }
  // (1 + 9u) 10^k for k uniform in [lo, hi] (-12 <= lo <= hi <= 12): log-uniform over the decades.
  double mag(int lo, int hi) {
    const int k = uni(lo, hi);
    const double u = unit();
    return (1.0 + 9.0 * u) * pow10(k);
  }
  // -1 with probability 1/n, else 1.
  double sign(int n) { return uni(1, n) == 1 ? -1.0 : 1.0; }

  static double pow10(int k) {
    static const double p[] = {1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0,
                               1e1,   1e2,   1e3,   1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11, 1e12};
    return p[k + 12];
  }

 private:
  std::mt19937 g_;
};

// ---------------------------------------------------------------------------------------------------------------
// Models with a planted optimum.

enum Role { kCore, kFree, kGuard };

struct Spec {
  struct Col {
    std::string name;
    double obj, lb, ub;
    VarType type;
    Role role;
  };
  struct Row {
    std::string name;
    double lb, ub;
    std::vector<std::pair<int, double>> terms;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<int> guard_pref;  // core binaries a guard takes first (the first one the optimum sets to 1)

  int col(const std::string& name, double obj, double lb, double ub, VarType type, Role role) {
    cols.push_back({name, obj, lb, ub, type, role});
    return static_cast<int>(cols.size()) - 1;
  }
  int row(const std::string& name, double lb, double ub) {
    rows.push_back({name, lb, ub, {}});
    return static_cast<int>(rows.size()) - 1;
  }
  void coef(int i, int j, double v) { rows[static_cast<size_t>(i)].terms.emplace_back(j, v); }

  Model model() const {
    ModelBuilder b;
    for (const Col& c : cols) b.add_col(c.name, c.obj, c.lb, c.ub, c.type);
    for (const Row& r : rows) {
      const Index i = b.add_row(r.name, r.lb, r.ub);
      for (const auto& [j, v] : r.terms) b.add_coef(i, static_cast<Index>(j), v);
    }
    return b.build();
  }
};

constexpr long long kMaxAssignments = 16384;

// Exactness of a row at a point: 1e-9 plus 1e-13 of its magnitude sum |a_ij x_j| (rounding error).
double row_tol(double mag) { return 1e-9 + 1e-13 * mag; }

struct Planted {
  std::vector<double> x;
  double obj = kInf;
  const char* skip = nullptr;  // why there is none
};

// The optimum of s over its core (see the file's comment); guard columns are added after.
Planted plant(const Spec& s) {
  Planted pl;
  const size_t n = s.cols.size(), m = s.rows.size();
  std::vector<size_t> core;
  long long assignments = 1;
  for (size_t j = 0; j < n; ++j) {
    const Spec::Col& c = s.cols[j];
    if (c.role == kGuard) return pl.skip = "guard before planting", pl;
    if (c.role != kCore) continue;
    if (c.type == VarType::Continuous || !is_finite(c.lb) || !is_finite(c.ub)) return pl.skip = "core column", pl;
    core.push_back(j);
    assignments *= static_cast<long long>(c.ub - c.lb) + 1;
    if (assignments > kMaxAssignments) return pl.skip = "core too large", pl;
  }
  std::vector<int> row_free(m, -1);
  std::vector<double> row_free_a(m, 0.0);
  std::vector<std::vector<size_t>> free_rows(n);
  for (size_t i = 0; i < m; ++i) {
    for (const auto& [j, a] : s.rows[i].terms) {
      if (s.cols[static_cast<size_t>(j)].role != kFree) continue;
      if (row_free[i] >= 0) return pl.skip = "two free columns in a row", pl;
      row_free[i] = j;
      row_free_a[i] = a;
      free_rows[static_cast<size_t>(j)].push_back(i);
    }
  }
  std::vector<double> x(n, 0.0), act(m), mag(m);
  // A free column's interval from its rows: exact (each side as given) and tolerant (each side widened by the row's
  // tolerance at the core's magnitude: a coefficient of 1e-12 on a column of 1e2 is inside it). The value comes from
  // the exact interval if it is not empty, else from the tolerant one; the rows are checked at it below.
  auto interval = [&](size_t j, bool tolerant, double& lo, double& hi) {
    const Spec::Col& c = s.cols[j];
    lo = c.lb, hi = c.ub;
    for (size_t i : free_rows[j]) {
      const double a = row_free_a[i], tol = tolerant ? row_tol(mag[i]) : 0.0;
      const double rl = s.rows[i].lb - tol, ru = s.rows[i].ub + tol;
      if (a > 0.0) {
        if (is_finite(rl)) lo = std::max(lo, (rl - act[i]) / a);
        if (is_finite(ru)) hi = std::min(hi, (ru - act[i]) / a);
      } else {
        if (is_finite(ru)) lo = std::max(lo, (ru - act[i]) / a);
        if (is_finite(rl)) hi = std::min(hi, (rl - act[i]) / a);
      }
    }
    if (c.type != VarType::Continuous) {
      if (is_finite(lo)) lo = std::ceil(lo - 1e-9);
      if (is_finite(hi)) hi = std::floor(hi + 1e-9);
    }
    return lo <= hi + 1e-12 * std::max(1.0, std::abs(lo));
  };
  // The rows of free column j hold at its value v (each such row has no other free column).
  auto rows_hold = [&](size_t j, double v) {
    for (size_t i : free_rows[j]) {
      const double fx = row_free_a[i] * v;
      const double a = act[i] + fx, tol = row_tol(mag[i] + std::abs(fx));
      if (a < s.rows[i].lb - tol || a > s.rows[i].ub + tol) return false;
    }
    return true;
  };
  for (size_t k : core) x[k] = s.cols[k].lb;
  for (long long t = 0; t < assignments; ++t) {
    if (t > 0) {
      for (size_t k : core) {
        if (x[k] < s.cols[k].ub) {
          x[k] += 1.0;
          break;
        }
        x[k] = s.cols[k].lb;
      }
    }
    std::fill(act.begin(), act.end(), 0.0);
    std::fill(mag.begin(), mag.end(), 0.0);
    for (size_t i = 0; i < m; ++i) {
      for (const auto& [j, a] : s.rows[i].terms) {
        if (s.cols[static_cast<size_t>(j)].role != kCore) continue;
        act[i] += a * x[static_cast<size_t>(j)];
        mag[i] += std::abs(a * x[static_cast<size_t>(j)]);
      }
    }
    bool ok = true;
    for (size_t i = 0; i < m && ok; ++i) {
      if (row_free[i] >= 0) continue;
      const double tol = row_tol(mag[i]);
      ok = act[i] >= s.rows[i].lb - tol && act[i] <= s.rows[i].ub + tol;
    }
    for (size_t j = 0; j < n && ok; ++j) {
      const Spec::Col& c = s.cols[j];
      if (c.role != kFree) continue;
      double lo, hi;
      if (!interval(j, false, lo, hi) && !interval(j, true, lo, hi)) {
        ok = false;
        break;
      }
      const bool from_lo = c.obj > 0.0 || (c.obj == 0.0 && is_finite(lo));
      double v = c.obj > 0.0 ? lo : c.obj < 0.0 ? hi : is_finite(lo) ? lo : is_finite(hi) ? hi : 0.0;
      if (!is_finite(v)) return pl.skip = "unbounded", pl;
      // An integer's end, rounded with the interval's slack of 1e-9 (of the column), can miss a row by more than the
      // row's tolerance when |a| > 1: then the next integer inward is its value, if it holds them. (Without this,
      // zerohalf seed 1110003 #3880 dropped p1 = 1: its q1 = 2 missed zh1 by 1.1e-9 with a = -2, where q1 = 3
      // holds, and the planted optimum was not one.)
      if (c.type != VarType::Continuous && !rows_hold(j, v)) {
        const double w = from_lo ? v + 1.0 : v - 1.0;
        if (w >= c.lb && w <= c.ub && rows_hold(j, w)) v = w;
      }
      x[j] = v;
    }
    if (!ok) continue;
    for (size_t j = 0; j < n && ok; ++j) {  // the rows with a free column, at its value
      if (s.cols[j].role == kFree) ok = rows_hold(j, x[j]);
    }
    if (!ok) continue;
    double obj = 0.0;
    for (size_t j = 0; j < n; ++j) obj += s.cols[j].obj * x[j];
    if (obj < pl.obj) pl.obj = obj, pl.x = x;
  }
  if (pl.x.empty()) pl.skip = "infeasible";
  return pl;
}

bool binary_col(const Spec::Col& c) {
  return c.type == VarType::Binary || (c.type == VarType::Integer && c.lb == 0.0 && c.ub == 1.0);
}

// The guard (see the file's comment) on a core binary at 1 in x (s.guard_pref first); extends x. In 3 of 4 cases.
void add_guard(Spec& s, Draw& d, std::vector<double>& x) {
  const int use = d.uni(0, 3);
  if (use == 0) return;
  int g = -1;
  for (int j : s.guard_pref) {
    if (x[static_cast<size_t>(j)] == 1.0) {
      g = j;
      break;
    }
  }
  for (size_t j = 0; j < s.cols.size() && g < 0; ++j) {
    if (s.cols[j].role == kCore && binary_col(s.cols[j]) && x[j] == 1.0) g = static_cast<int>(j);
  }
  if (g < 0) return;
  const int nu = d.uni(6, 12);
  const int nrows = d.uni(1, 3);
  std::vector<int> ustar;
  int ones = 0;
  for (int k = 0; k < nu; ++k) {
    const int v = d.uni(0, 1);
    ustar.push_back(v);
    ones += v;
  }
  if (ones == 0) {
    const int k = d.uni(0, nu - 1);
    ustar[static_cast<size_t>(k)] = 1;
  }
  std::vector<int> u;
  for (int k = 0; k < nu; ++k) {
    u.push_back(s.col("u" + std::to_string(k), 0.0, 0.0, 1.0, VarType::Binary, kGuard));
    x.push_back(ustar[static_cast<size_t>(k)]);
  }
  for (int i = 0; i < nrows; ++i) {
    const int r = s.row("guard" + std::to_string(i), 0.0, 0.0);
    std::vector<int> used;
    double b = 0.0;
    for (int k = 0; k < nu; ++k) {
      int a = d.uni(1, 199);
      if (i == 0) {  // distinct coefficients in one row: no symmetric u
        while (std::find(used.begin(), used.end(), a) != used.end()) a = a % 199 + 1;
        used.push_back(a);
      }
      s.coef(r, u[static_cast<size_t>(k)], a);
      b += a * ustar[static_cast<size_t>(k)];
    }
    s.coef(r, g, -b);
  }
}

// 0 to 3 binaries with integer costs -1..-5 in a knapsack (weights 1..9, capacity half their sum).
void add_noise(Spec& s, Draw& d) {
  const int nn = d.uni(0, 3);
  if (nn == 0) return;
  const int r = s.row("noise", -kInf, 0.0);
  double cap = 0.0;
  for (int k = 0; k < nn; ++k) {
    const int w = d.uni(1, 9);
    const int c = d.uni(1, 5);
    const int j = s.col("n" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore);
    s.coef(r, j, w);
    cap += w;
  }
  s.rows[static_cast<size_t>(r)].ub = std::floor(cap / 2.0);
}

// ---------------------------------------------------------------------------------------------------------------
// The families (see the file's comment).

Spec objint_model(Draw& d) {
  Spec s;
  const int links = d.uni(1, 3);
  for (int k = 0; k < links; ++k) {
    const std::string t = std::to_string(k);
    const double K = std::round(d.mag(5, 6));
    const double dm = d.mag(-4, -2);
    const double ds = d.sign(2);
    const double c = d.uni(1, 3);
    const double whole = d.uni(1, 2);
    const int ub_kind = d.uni(0, 2);
    const double coef = K + dm * ds;
    const double xub = ub_kind == 0 ? kInf : ub_kind == 1 ? 1e9 : std::ceil(coef);
    const int x = s.col("x" + t, c, 0.0, xub, VarType::Continuous, kFree);
    const int y = s.col("y" + t, -c * (K - whole), 0.0, 1.0, VarType::Binary, kCore);
    const int z = s.col("z" + t, c * whole, 0.0, 1.0, VarType::Binary, kCore);
    const int e = s.row("e" + t, 0.0, 0.0);
    s.coef(e, x, 1.0);
    s.coef(e, y, -coef);
    const int cv = s.row("c" + t, 1.0, kInf);
    s.coef(cv, y, 1.0);
    s.coef(cv, z, 1.0);
    s.guard_pref.push_back(y);
  }
  add_noise(s, d);
  return s;
}

Spec aggcover_model(Draw& d) {
  Spec s;
  const int rows = d.uni(1, 2);
  for (int i = 0; i < rows; ++i) {
    const std::string t = std::to_string(i);
    const int nb = d.uni(2, 4);
    const double eps = d.mag(-11, -10);
    const double U = d.mag(7, 8);
    const int zint = d.uni(0, 1);
    const double frac = 0.1 + 0.8 * d.unit();
    const int wc = d.uni(1, 9);
    const double zu = zint ? std::floor(U) : U;
    const int r = s.row("r" + t, -kInf, 0.0);
    int total = 0;
    for (int k = 0; k < nb; ++k) {
      const int a = d.uni(1, 2);
      const int c = d.uni(1, 3);
      const int b = s.col("b" + t + "_" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore);
      s.coef(r, b, a);
      total += a;
    }
    const int base = d.uni(1, total - 1);
    s.rows[static_cast<size_t>(r)].ub = base + frac;
    const int w = s.col("w" + t, 0.1 * wc, 0.0, 1.0, VarType::Binary, kCore);
    const int z = s.col("z" + t, 0.0, 0.0, zu, zint ? VarType::Integer : VarType::Continuous, kFree);
    s.coef(r, z, -eps);
    const int v = s.row("v" + t, -kInf, 0.0);
    s.coef(v, z, 1.0);
    s.coef(v, w, -zu);
    s.guard_pref.push_back(w);
  }
  return s;
}

Spec zerohalf_model(Draw& d) {
  Spec s;
  const int nx = d.uni(2, 3);
  std::vector<int> xs;
  std::vector<double> xub;
  for (int k = 0; k < nx; ++k) {
    const bool bin = k == 0;
    xs.push_back(s.col("x" + std::to_string(k), -1.0, 0.0, bin ? 1.0 : 3.0, bin ? VarType::Binary : VarType::Integer, kCore));
    xub.push_back(bin ? 1.0 : 3.0);
  }
  s.guard_pref.push_back(xs[0]);
  const int nrows = d.uni(1, 2);
  for (int i = 0; i < nrows; ++i) {
    const std::string t = std::to_string(i);
    const int D = d.uni(1, 12);
    const int pc = d.uni(0, 2);
    const double pcost = pc == 0 ? 0.0 : d.mag(-6, -4) * (pc == 1 ? 1.0 : -1.0);
    const int p = s.col("p" + t, pcost, 0.0, D, VarType::Integer, kCore);
    const int km = d.uni(0, 2);
    const double K = km == 0 ? d.uni(1, 9) : km == 1 ? 2.0 * d.uni(1, 50) : std::round(d.mag(2, 4));
    const int fm = d.uni(0, 3);  // phi: 0, a few ulp of K, near 1e-9 / D, a few ulp on the side
    double phi = 0.0, side_ulps = 0.0;
    if (fm == 1) {
      const int k = d.uni(1, 4);
      const double sg = d.sign(2);
      phi = sg * k * (std::nextafter(K, kInf) - K);
    } else if (fm == 2) {
      static const double near[] = {0.5, 0.9, 1.1, 2.0};
      const int k = d.uni(0, 3);
      const double sg = d.sign(2);
      phi = sg * near[k] * 1e-9 / D;
    } else if (fm == 3) {
      const int k = d.uni(1, 4);
      const double sg = d.sign(2);
      side_ulps = sg * k;
    }
    const int le = d.uni(0, 2) == 0;
    const int q = s.col("q" + t, 0.0, -40.0, D + 40.0, VarType::Integer, kFree);
    double gmax = 0.0;
    std::vector<int> g;
    for (int k = 0; k < nx; ++k) {
      const int gk = d.uni(1, 3);
      g.push_back(gk);
      gmax += gk * xub[static_cast<size_t>(k)];
    }
    double r = d.uni(0, static_cast<int>(gmax));
    if (side_ulps != 0.0 && r != 0.0) r += side_ulps * (std::nextafter(r, kInf) - r);
    const int row = s.row("zh" + t, le ? -kInf : r, r);
    for (int k = 0; k < nx; ++k) s.coef(row, xs[static_cast<size_t>(k)], g[static_cast<size_t>(k)]);
    s.coef(row, p, K + phi);
    s.coef(row, q, -K);
  }
  return s;
}

Spec implied_model(Draw& d) {
  Spec s;
  const int ny = d.uni(1, 2);
  const int nv = d.uni(2, 3);
  const int nrows = d.uni(1, 3);
  std::vector<int> ys, vs, vd;
  for (int k = 0; k < ny; ++k) {
    const double cy = d.mag(-1, 1);
    ys.push_back(s.col("y" + std::to_string(k), cy, 0.0, 1.0, VarType::Binary, kCore));
    s.guard_pref.push_back(ys.back());
  }
  int dsum = 0;
  for (int k = 0; k < nv; ++k) {
    const int D = d.uni(1, 4);
    const int c = d.uni(1, 5);
    vs.push_back(s.col("v" + std::to_string(k), c, 0.0, D, VarType::Integer, kCore));
    vd.push_back(D);
    dsum += D;
  }
  const int need = d.uni(1, std::max(1, dsum / 2));
  const int cov = s.row("cov", need, kInf);
  for (int v : vs) s.coef(cov, v, 1.0);
  for (int i = 0; i < nrows; ++i) {
    const std::string t = std::to_string(i);
    const double X = d.mag(0, 2);
    const double cx = d.mag(0, 2);
    const double ax = d.mag(-3, -2);
    const double fy = 0.3 + 0.7 * d.unit();
    const double u = 0.2 + 0.6 * d.unit();
    const int yk = d.uni(0, ny - 1);
    const int x = s.col("x" + t, -cx, 0.0, X, VarType::Continuous, kFree);
    double b = ax * X * u;
    const int r = s.row("im" + t, -kInf, 0.0);
    s.coef(r, x, ax);
    s.coef(r, ys[static_cast<size_t>(yk)], -ax * X * fy);
    int in = 0;
    for (int k = 0; k < nv; ++k) {
      const int take = d.uni(0, 2);
      if (take == 0 && (in > 0 || k + 1 < nv)) continue;
      const int a = d.uni(1, 9);
      const double sg = d.sign(2);
      const int mk = d.uni(0, vd[static_cast<size_t>(k)]);
      s.coef(r, vs[static_cast<size_t>(k)], sg * a);
      b += sg * a * mk;
      ++in;
    }
    s.rows[static_cast<size_t>(r)].ub = b;
  }
  return s;
}

Spec conflict_model(Draw& d) {
  Spec s;
  const int ny = d.uni(3, 6);
  std::vector<int> ys;
  for (int k = 0; k < ny; ++k) {
    const int c = d.uni(1, 9);
    ys.push_back(s.col("y" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore));
  }
  const int fc = d.uni(0, 2);
  const double fcost = fc == 0 ? 0.0 : d.mag(-9, -7) * (fc == 1 ? 1.0 : -1.0);
  const int f = s.col("f", fcost, -kInf, kInf, VarType::Continuous, kFree);
  const double gm = d.mag(0, 3);
  const double gs = d.sign(2);
  const int def = s.row("def", gm * gs, gm * gs);
  s.coef(def, f, 1.0);
  int in = 0;
  for (int k = 0; k < ny; ++k) {
    const int take = d.uni(0, 1);
    if (take == 0 && (in > 0 || k + 1 < ny)) continue;
    const double al = d.mag(6, 8);
    const double sg = d.sign(2);
    s.coef(def, ys[static_cast<size_t>(k)], -al * sg);
    ++in;
  }
  const int nk = d.uni(1, 2);
  for (int i = 0; i < nk; ++i) {
    const double e = d.mag(-12, -11);
    const double es = d.sign(2);
    const double u = 0.3 + 0.4 * d.unit();
    const int tight = d.uni(0, 1);  // the side a whole number less a fraction that e f can make up (or not)
    const double F = d.mag(7, 8);
    const double part = 0.2 + 0.6 * d.unit();
    const int r = s.row("kn" + std::to_string(i), -kInf, 0.0);
    double wsum = 0.0;
    for (int k = 0; k < ny; ++k) {
      const int w = d.uni(1, 20);
      s.coef(r, ys[static_cast<size_t>(k)], w);
      wsum += w;
    }
    s.coef(r, f, e * es);
    s.rows[static_cast<size_t>(r)].ub = std::round(wsum * u) - (tight ? part * e * F : 0.0);
  }
  s.guard_pref = ys;
  return s;
}

Spec intclose_model(Draw& d) {
  Spec s;
  const int np = d.uni(1, 3);
  std::vector<int> ys;
  for (int k = 0; k < np; ++k) {
    const std::string t = std::to_string(k);
    const double V = d.mag(-3, -1);
    const double cv = d.mag(3, 4);
    const double frac = 0.2 + 0.6 * d.unit();
    const double ratio = d.mag(-8, -5);
    const double cy = d.mag(0, 2);
    const double delta = V * frac;
    const double A = delta / ratio;
    const int y = s.col("y" + t, cy, 0.0, 1.0, VarType::Binary, kCore);
    const int v = s.col("v" + t, -cv, 0.0, V, VarType::Continuous, kFree);
    const int r = s.row("ic" + t, -(V - delta), kInf);
    s.coef(r, y, A);
    s.coef(r, v, -1.0);
    ys.push_back(y);
    s.guard_pref.push_back(y);
  }
  const int link = d.uni(0, 1);
  if (np >= 2 && link) {
    const int r = s.row("link", -kInf, np - 1.0);
    for (int y : ys) s.coef(r, y, 1.0);
  }
  add_noise(s, d);
  return s;
}

Spec margin_model(Draw& d) {
  Spec s;
  const int k = d.uni(2, 4);
  const double base = d.mag(0, 2);
  const int one = s.row("one", 1.0, 1.0);
  for (int o = 0; o < k; ++o) {
    const std::string t = std::to_string(o);
    const double delta = d.mag(-2, 0);
    const double c = d.mag(2, 3);
    const double L = d.mag(-2, 0);
    const double span = 1.0 + d.unit();
    const int y = s.col("y" + t, base + delta - c * L, 0.0, 1.0, VarType::Binary, kCore);
    const int v = s.col("v" + t, c, 0.0, L * span, VarType::Continuous, kFree);
    s.coef(one, y, 1.0);
    const int r = s.row("vlb" + t, 0.0, kInf);
    s.coef(r, v, 1.0);
    s.coef(r, y, -L);
    s.guard_pref.push_back(y);
  }
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// The move to large magnitudes (a sequenced copy of T-0107's scale_model without its link rows; the planted point
// is mapped with the columns).

enum Kind { kScaleCol, kShiftCol, kAffineCol, kShiftInt, kBigShift, kScaleRow, kKinds };
const char* const kKindNames[kKinds] = {"column scaled", "column shifted", "column affine", "integer shifted",
                                        "shift >= 1e8", "row scaled"};

struct Scaled {
  Model ref, m;
  std::vector<double> xref, x;  // the planted optimum in each
  double obj = 0.0;             // its objective
  unsigned kinds = 0;
};

// 10 to 1e9, half of the draws 1e8 to 1e9.
double shift_magnitude(Draw& d) {
  const int big = d.uni(0, 1);
  return big ? d.mag(8, 8) : d.mag(1, 8);
}

void scale(Scaled& s, Draw& d) {
  const Model& r = s.ref;
  Model& m = s.m;
  m = r;
  s.x = s.xref;
  const Index n = r.num_cols(), nr = r.num_rows();
  const int pc = d.uni(1, 4);
  const int pr = d.uni(0, 2);
  std::vector<double> sc(static_cast<size_t>(n), 1.0), q(static_cast<size_t>(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    const int t = d.uni(1, 4);
    if (t > pc) continue;
    const size_t jj = static_cast<size_t>(j);
    double amax = 1.0, bmax = std::max(1.0, std::abs(s.xref[jj]));
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) amax = std::max(amax, std::abs(r.A.value[p]));
    const double l = r.col_lb[jj], u = r.col_ub[jj];
    if (is_finite(l)) bmax = std::max(bmax, std::abs(l));
    if (is_finite(u)) bmax = std::max(bmax, std::abs(u));
    const bool binary = r.col_type[jj] == VarType::Binary ||
                        (r.col_type[jj] == VarType::Integer && r.col_lb[jj] >= 0.0 && r.col_ub[jj] <= 1.0);
    double sf = 1.0, shift = 0.0;
    int kind;
    if (r.col_type[jj] == VarType::Continuous) {
      const int pick = d.uni(0, 2);
      kind = pick == 0 ? kScaleCol : pick == 1 ? kShiftCol : kAffineCol;
      if (kind != kShiftCol) {
        const double mg = d.mag(0, 5);
        const double sg = d.sign(4);
        sf = std::min(mg, 1e9 / bmax) * sg;
      }
      if (kind != kScaleCol) {
        const double mg = shift_magnitude(d);
        const double sg = d.sign(3);
        shift = std::min(mg, 2e9 * std::abs(sf) / amax) * sg;
      }
    } else if (r.col_type[jj] == VarType::Integer && !binary) {
      kind = kShiftInt;
      sf = d.sign(4);
      const double mg = shift_magnitude(d);
      const double sg = d.sign(3);
      shift = std::round(std::min(mg, 2e9 / amax)) * sg;
    } else {
      continue;
    }
    sc[jj] = sf;
    q[jj] = shift / sf;
    double nl = is_finite(l) ? l * sf + shift : (sf > 0 ? -kInf : kInf);
    double nu = is_finite(u) ? u * sf + shift : (sf > 0 ? kInf : -kInf);
    if (sf < 0) std::swap(nl, nu);
    m.col_lb[jj] = nl;
    m.col_ub[jj] = nu;
    m.obj[jj] = r.obj[jj] / sf;
    m.obj_offset -= r.obj[jj] * q[jj];
    s.x[jj] = s.xref[jj] * sf + shift;
    s.kinds |= 1u << kind;
    if (std::abs(shift) >= 1e8) s.kinds |= 1u << kBigShift;
  }
  std::vector<double> dside(static_cast<size_t>(nr), 0.0), mag(static_cast<size_t>(nr), 1.0);
  for (Index j = 0; j < n; ++j) {
    const size_t jj = static_cast<size_t>(j);
    double cm = 1.0;
    if (is_finite(m.col_lb[jj])) cm = std::max(cm, std::abs(m.col_lb[jj]));
    if (is_finite(m.col_ub[jj])) cm = std::max(cm, std::abs(m.col_ub[jj]));
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) {
      const size_t i = static_cast<size_t>(r.A.index[p]);
      m.A.value[p] = r.A.value[p] / sc[jj];
      dside[i] += r.A.value[p] * q[jj];
      mag[i] = std::max(mag[i], std::abs(m.A.value[p]) * cm);
    }
  }
  for (size_t i = 0; i < static_cast<size_t>(nr); ++i) {
    if (is_finite(r.row_lb[i])) m.row_lb[i] = r.row_lb[i] + dside[i], mag[i] = std::max(mag[i], std::abs(m.row_lb[i]));
    if (is_finite(r.row_ub[i])) m.row_ub[i] = r.row_ub[i] + dside[i], mag[i] = std::max(mag[i], std::abs(m.row_ub[i]));
  }
  std::vector<double> rs(static_cast<size_t>(nr), 1.0);
  for (size_t i = 0; i < static_cast<size_t>(nr); ++i) {
    const int t = d.uni(1, 3);
    if (t > pr) continue;
    const double mg = d.mag(0, 5);
    const double f = std::min(mg, 2e9 / mag[i]);
    if (f <= 1.0) continue;
    const double sg = d.sign(4);
    rs[i] = f * sg;
    s.kinds |= 1u << kScaleRow;
  }
  for (Index p = 0; p < m.A.nnz(); ++p) m.A.value[p] *= rs[static_cast<size_t>(m.A.index[p])];
  for (size_t i = 0; i < static_cast<size_t>(nr); ++i) {
    double lo = m.row_lb[i] * rs[i], hi = m.row_ub[i] * rs[i];
    if (rs[i] < 0) std::swap(lo, hi);
    m.row_lb[i] = lo, m.row_ub[i] = hi;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The oracle.

// The magnitude of m's objective at x: |offset| + sum |c_j x_j|.
double objective_magnitude(const Model& m, const std::vector<double>& x) {
  double s = std::abs(m.obj_offset);
  for (Index j = 0; j < m.num_cols(); ++j) s += std::abs(m.obj[static_cast<size_t>(j)] * x[static_cast<size_t>(j)]);
  return s;
}

// x with its integers rounded holds every bound and row to 1e-9 + 1e-13 of its magnitude.
bool exact_point(const Model& m, std::vector<double> x) {
  const double rel = 1e-13;
  for (Index j = 0; j < m.num_cols(); ++j) {
    const size_t jj = static_cast<size_t>(j);
    if (is_integral_type(m.col_type[jj])) x[jj] = std::round(x[jj]);
    if (x[jj] < m.col_lb[jj] - 1e-9 - rel * std::abs(m.col_lb[jj])) return false;
    if (x[jj] > m.col_ub[jj] + 1e-9 + rel * std::abs(m.col_ub[jj])) return false;
  }
  std::vector<double> mag(static_cast<size_t>(m.num_rows()), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      mag[static_cast<size_t>(m.A.index[p])] += std::abs(m.A.value[p] * x[static_cast<size_t>(j)]);
    }
  }
  const std::vector<double> act = m.row_activity(x);
  for (size_t i = 0; i < static_cast<size_t>(m.num_rows()); ++i) {
    if (std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) > 1e-9 + rel * mag[i]) return false;
  }
  return true;
}

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
int process_id() { return _getpid(); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
int process_id() { return static_cast<int>(getpid()); }
#endif

// Sends the process's stdout to a temporary file until text() (the solver logs its level-0 lines there).
class CaptureStdout {
 public:
  CaptureStdout() {
    std::fflush(stdout);
    file_ = std::tmpfile();
    if (!file_) return;
    saved_ = fd_dup(fd_of(stdout));
    if (saved_ >= 0 && fd_dup2(fd_of(file_), fd_of(stdout)) < 0) fd_close(saved_), saved_ = -1;
  }
  CaptureStdout(const CaptureStdout&) = delete;
  CaptureStdout& operator=(const CaptureStdout&) = delete;
  ~CaptureStdout() { text(); }
  // Restores stdout; returns what was written to it.
  std::string text() {
    std::fflush(stdout);
    if (saved_ >= 0) {
      fd_dup2(saved_, fd_of(stdout));
      fd_close(saved_);
      saved_ = -1;
    }
    std::string s;
    if (file_) {
      std::rewind(file_);
      char buf[4096];
      size_t k;
      while ((k = std::fread(buf, 1, sizeof buf, file_)) > 0) s.append(buf, k);
      std::fclose(file_);
      file_ = nullptr;
    }
    return s;
  }

 private:
  std::FILE* file_ = nullptr;
  int saved_ = -1;
};

bool write_point(const std::string& file, const std::vector<double>& x) {
  std::FILE* f = std::fopen(file.c_str(), "w");
  if (!f) return false;
  for (double v : x) std::fprintf(f, "%.17g\n", v);
  return std::fclose(f) == 0;
}

std::string temp_point_file() {
#ifdef _WIN32
  const char* dir = std::getenv("TEMP");
  if (!dir || !*dir) dir = ".";
#else
  const char* dir = std::getenv("TMPDIR");
  if (!dir || !*dir) dir = "/tmp";
#endif
  static int counter = 0;
  return std::string(dir) + "/popso_search_fuzz_" + std::to_string(process_id()) + "_" + std::to_string(++counter) +
         ".sol";
}

enum LineKind {
  kCutNode,
  kCutLoop,
  kRootCut,
  kConflict,
  kExcludeGlobal,
  kExcludeNode,
  kOrbitope,
  kRcFix,
  kChildBound,
  kBranches,
  kNoChild,
  kLpRow,
  kClosed,
  kInfo,
  kUnknown,
  kLineKinds
};
const char* const kLineNames[kLineKinds] = {"node cut",   "cut-loop cut", "root cut", "conflict", "excludes globally",
                                            "excludes at a node", "orbitope", "rcfix", "child bound", "branching",
                                            "no child",   "LP row",       "closed",   "info",     "unknown"};

// The DEBUG-SOL lines of one solve, read (see the file's comment).
struct Lines {
  long loaded = -1;      // values the main search loaded (-1: no line)
  bool violates = false;  // the main search found the point violating its rows
  int count[kLineKinds] = {};
  int faults[kLineKinds] = {};
  int sub_gated = 0;    // lines that hold only below a sub-MIP's cutoff (its objective may be another): not judged
  int within_gap = 0;   // lines that hold only below the cutoff, with an incumbent within the gap of the optimum
  int imprecise = 0;    // "no child" lines where the optimum is outside the node by more than 1e-6
  int lp_above = 0;     // closures whose LP value is above the optimum's (the LP's tolerance), judged as the others
  int integral_lp = 0;  // closures by the node's integral LP point, made the incumbent within the gap (next line)
  int root_redo = 0;    // root "closures" followed by more of the tree: the root was solved again, not closed
  int symmetric = 0;    // branchings whose children drop the point by orbital fixing (out of this fuzz's scope)
  int cut_within_gap = 0;  // cuts violated by the point with the incumbent within the gap (also in within_gap)
  std::vector<std::string> fault_lines;
  std::string all;  // every DEBUG-SOL line
};

double after(const char* line, const char* key) {
  const char* p = std::strstr(line, key);
  return p ? std::strtod(p + std::strlen(key), nullptr) : std::nan("");
}

bool finite_value(double v) { return std::isfinite(v) && std::abs(v) < 1e29; }

// The branching columns of a "no child" line: true if the optimum is inside the node's bounds (1e-6, absolute) on
// each of them, i.e. the branching itself dropped it (the line's own containment test is relative).
bool no_child_inside(const char* p) {
  bool any = false;
  for (const char* q = std::strstr(p, "(value "); q; q = std::strstr(q + 1, "(value ")) {
    char* e = nullptr;
    const double v = std::strtod(q + 7, &e);
    const char* b = std::strstr(e, "node [");
    if (!b) return false;
    const double l = std::strtod(b + 6, &e);
    const double u = std::strtod(e + 1, nullptr);
    if (v < l - 1e-6 || v > u + 1e-6) return false;
    any = true;
  }
  return any;
}

// zint: the planted point's objective without the offset; mag: the objective's magnitude there.
//
// Which lines are faults. A line that holds for every feasible point (a child bound or a closing LP value above
// the point's own objective, a conflict without a cutoff) is a fault wherever the point was loaded: in the main
// search or in a sub-MIP that loaded it (which checked it against its own bounds and rows). A line that holds
// only for points below the cutoff (reductions by the objective, conflicts with a cutoff, reduced-cost fixing,
// nodes closed at or below the optimum's value, branchings dropping a point the propagation left on the edge,
// and cuts: they are made on bounds that the root's reduced-cost fixing may have tightened, without a line) is a
// fault in the main search when there is no incumbent yet or the incumbent is worse than the optimum by more
// than the gap: a pruning the gap allows cannot change the answer (such cuts are counted apart, as a lead: a cut
// made after the optimum's value was found is judged by nothing else). In a sub-MIP (its objective may be a
// proximity one) such lines are counted only. The main search is back after the sub-MIP's summary line or at its
// next incumbent line (both printed by the main search only). A node without children is reported closed before
// its integral LP point (rounded, the rest re-solved) becomes the incumbent: a closure followed at once by an
// incumbent line from the LP within the gap of the optimum is no fault (the closure cannot change the answer).
// The root is reported closed too when it is solved again (strong branching fixed columns globally, or the root
// heuristics found an incumbent): a root closure followed by another main-search line about a node is no fault
// (closing the root ends the tree). A node closed without a cutoff (as infeasible) is a fault in the main search
// only: a sub-MIP closes nodes under its own objective's cutoff, on its integral points and on its limits without
// a line. A branching whose children drop the point by orbital fixing ("orbit 1") is not judged: a symmetric copy
// stays, and symmetry is not this fuzz's subject.
Lines read_lines(const std::string& out, double zint, double offset, double mag, const SolverParams& prm) {
  Lines L;
  int searches = 0;
  bool uncertain = false;
  double inc = std::nan("");  // the main search's incumbent, without the offset
  double pending_lp = std::nan("");  // set (the LP value) when the line before was a closure counted as a fault
  bool pending_listed = false;       // whether that closure is in fault_lines
  int root_fault = -2;  // the main search's last root closure counted as a fault: its fault_lines index, -1 if not
                        // listed, -2 for none
  const double slack0 = 1e-6 + 1e-13 * mag;
  auto slack = [&](double v) { return slack0 + 1e-9 * std::max(std::abs(v), std::abs(zint)); };
  auto gap = [&](double ref) { return std::max(prm.mip_rel_gap * std::max(std::abs(ref + offset), 1e-10), prm.mip_abs_gap); };
  // ref worse than the optimum by more than the gap (the gated lines' condition for a fault)
  auto beyond_gap = [&](double ref) { return !finite_value(ref) || ref - zint > gap(ref) + slack(ref); };
  size_t pos = 0;
  while (pos < out.size()) {
    size_t end = out.find('\n', pos);
    if (end == std::string::npos) end = out.size();
    const std::string line = out.substr(pos, end - pos);
    pos = end + 1;
    const size_t at = line.find("DEBUG-SOL: ");
    if (at == std::string::npos) continue;
    L.all += line + "\n";
    const char* p = line.c_str() + at + 11;
    if (std::strncmp(p, "loaded ", 7) == 0) {
      const long nv = std::strtol(p + 7, nullptr, 10);
      if (searches == 0) L.loaded = nv;
      else uncertain = nv > 0;
      ++searches;
      continue;
    }
    if (std::strstr(p, "the point violates the problem") || std::strncmp(p, "  row ", 6) == 0) {
      L.violates = true;
      continue;
    }
    const double closed_lp = pending_lp;
    pending_lp = std::nan("");
    if (root_fault != -2 && !uncertain && std::strncmp(p, "node ", 5) == 0) {
      char* e = nullptr;
      std::strtoll(p + 5, &e, 10);
      if (e != p + 5) {  // a line about a node (not a cut's origin "node ..."): the tree went on after the root
        --L.faults[kClosed], ++L.root_redo;
        if (root_fault >= 0) L.fault_lines.erase(L.fault_lines.begin() + root_fault);
        root_fault = -2;
      }
    }
    if (std::strncmp(p, "incumbent ", 10) == 0) {
      uncertain = false;  // printed by the main search only
      char* e = nullptr;
      inc = std::strtod(p + 10, &e) - offset;
      if (std::isfinite(closed_lp) && std::strncmp(e, " (LP)", 5) == 0 && !beyond_gap(inc)) {
        --L.faults[kClosed], ++L.integral_lp;
        if (pending_listed) L.fault_lines.pop_back();
        root_fault = -2;  // (the pending closure is the last line: if it was the root's, it is this one)
      }
    } else if (std::strstr(p, "integers fixed, the optimum (")) {
      uncertain = false;  // a sub-MIP's summary, printed by the main search after it
    }
    LineKind k = kUnknown;
    bool fault = true;
    // A line that holds only below the cutoff: judged by ref (the cutoff or the incumbent) in the main search.
    auto gated = [&](double ref) {
      if (uncertain) {
        ++L.sub_gated;
        return false;
      }
      if (beyond_gap(ref)) return true;
      ++L.within_gap;
      return false;
    };
    if (std::strstr(p, "cut violated by the debug solution") || std::strstr(p, "root cut row") ||
        std::strstr(p, "dropped root cut")) {
      k = std::strstr(p, "root cut") ? kRootCut : std::strncmp(p, "node ", 5) == 0 ? kCutNode : kCutLoop;
      fault = gated(inc);
      if (!fault && !uncertain) ++L.cut_within_gap;
    } else if (std::strncmp(p, "conflict (", 10) == 0) {
      k = kConflict;
      const double cutoff = after(p, "(cutoff ");
      if (finite_value(cutoff)) fault = gated(cutoff);
    } else if (std::strstr(p, "excludes the optimum globally")) {
      k = kExcludeGlobal;
      fault = gated(inc);
    } else if (std::strstr(p, "excludes the optimum (col")) {
      k = kExcludeNode;
      fault = gated(inc);
    } else if (std::strstr(p, "orbitope pass failed")) {
      k = kOrbitope;
      fault = gated(inc);
    } else if (std::strstr(p, " rcfix col ")) {
      k = kRcFix;
      const double cutoff = after(p, " cutoff ");
      fault = gated(finite_value(cutoff) ? cutoff - offset : inc);
    } else if (std::strstr(p, "child bound ")) {
      k = kChildBound;
      const double b = after(p, "child bound "), o = after(p, "> optimum ");
      fault = !(b - o <= slack0 + 1e-9 * std::max(std::abs(b), std::abs(o)));
    } else if (std::strstr(p, " branches on ")) {
      k = kBranches;
      if (std::strstr(p, ", orbit 1")) {
        fault = false, ++L.symmetric;  // the children's orbital fixings: a symmetric copy of the point stays
      } else {
        fault = gated(inc);
      }
    } else if (std::strstr(p, "the optimum is in no child")) {
      k = kNoChild;
      if (!no_child_inside(p)) {
        fault = false, ++L.imprecise;
      } else {
        fault = gated(inc);
      }
    } else if (std::strstr(p, "cuts off the optimum")) {
      k = kLpRow;
    } else if (std::strstr(p, "containing the optimum closed")) {
      k = kClosed;
      const double lp = after(p, "LP obj "), ci = after(p, " inc "), cutoff = after(p, " cutoff ");
      const double ref = finite_value(ci) ? ci : cutoff;
      if (finite_value(lp) && lp - zint > slack(lp)) ++L.lp_above;
      // Without an incumbent or a cutoff: closed as infeasible (in the main search; a sub-MIP closes nodes under
      // its own objective's cutoff, on its integral points and on its limits, and says none of it).
      fault = finite_value(ref) || uncertain ? gated(ref) : true;
      if (fault && !uncertain && finite_value(lp)) {
        pending_lp = lp;
        pending_listed = L.fault_lines.size() < 6;
      }
      if (fault && !uncertain && std::strncmp(p, "node 0 depth", 12) == 0) {
        root_fault = L.fault_lines.size() < 6 ? static_cast<int>(L.fault_lines.size()) : -1;
      }
    } else if (std::strstr(p, "gap closed") || std::strncmp(p, "incumbent ", 10) == 0 || std::strstr(p, "canonicalized") ||
               std::strstr(p, "the debug point is") || std::strstr(p, "integers fixed, the optimum (") ||
               std::strstr(p, "RINS ")) {
      k = kInfo;
      fault = false;
    } else {
      fault = false;  // a line this oracle does not know: counted
    }
    ++L.count[k];
    if (fault) {
      ++L.faults[k];
      if (L.fault_lines.size() < 6) L.fault_lines.push_back(std::string(p) + (uncertain ? " [after a sub-MIP load]" : ""));
    }
  }
  return L;
}

// MILP_FUZZ_DEFAULT_MODE=1: the solves run in the default (opportunistic) mode, as before the fix below.
bool search_default_mode() {
  static const bool on = [] { const char* v = std::getenv("MILP_FUZZ_DEFAULT_MODE"); return v && std::atoi(v) != 0; }();
  return on;
}

// Deterministic mode, as the scaled presolve fuzz (tests/test_presolve.cpp, scaled_params, T-0128). In the default
// mode, even on one thread and without a time limit, the helper thread's points (feasibility jump, local MIP, the
// conflict search) reach the search whenever the helper finds them, so a case's verdict depends on the machine's
// load. Example: conflict, seed 1110002, MILP_LMIP=0, the first 11343 cases. Two runs on one machine failed 2830
// and 2835 cases; a node and the Mac shared 2812 failures, with 23 and 15 their own. #11342 was wrong on the node
// and passed on the Mac. One binary's verdicts must not vary like that, or a change cannot be compared with main
// case by case (tools/fuzz_compare.py). The helper's budgets before the root's first sync are cut in
// run_search_fuzz.
SolverParams search_params() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = false;
  p.node_limit = 20000;
  p.deterministic = !search_default_mode();
  return p;
}

struct Outcome {
  SolveResult res;
  Lines lines;
};

// Solves m with x as the debug point (see the file's comment).
Outcome solve_with_point(const Model& m, const std::vector<double>& x, double zint, double mag) {
  Outcome o;
  const std::string file = temp_point_file();
  const bool written = write_point(file, x);
  const SolverParams prm = search_params();
  std::string out;
  {
    milp_test::ScopedEnv env("MILP_DEBUG_SOL", written ? file.c_str() : nullptr);
    CaptureStdout cap;
    o.res = solve(m, prm);
    out = cap.text();
  }
  std::remove(file.c_str());
  o.lines = read_lines(out, zint, m.obj_offset, mag, prm);
  return o;
}

double internal_objective(const Model& m, const std::vector<double>& x) {
  double z = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) z += m.obj[static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
  return z;
}

struct Tally {
  int cases = 0, optimal = 0, skipped = 0, not_planted = 0, not_loaded = 0, failed = 0, wrong = 0, line_failed = 0;
  int tolerance = 0, generator = 0, guarded = 0;
  long sub_gated = 0, within_gap = 0, imprecise = 0, lp_above = 0, integral_lp = 0, root_redo = 0, symmetric = 0, cut_within_gap = 0;
  int kind_cases[kKinds] = {}, kind_failed[kKinds] = {};
  int lines[kLineKinds] = {}, line_faults[kLineKinds] = {};
};

std::string kind_list(unsigned kinds) {
  std::string s;
  for (int k = 0; k < kKinds; ++k) {
    if (kinds & (1u << k)) s += std::string(s.empty() ? "" : ", ") + kKindNames[k];
  }
  return s.empty() ? "none" : s;
}

const char* answer(const SolveResult& r, char* buf, size_t n) {
  if (r.status == Status::Optimal) std::snprintf(buf, n, "optimal %.12g", r.objective);
  else std::snprintf(buf, n, "%s", to_string(r.status));
  return buf;
}

bool limit_status(Status s) { return s != Status::Optimal && s != Status::Infeasible && s != Status::Unbounded && s != Status::InfeasibleOrUnbounded; }

// The verdict on one answer (see the file's comment): 0 right, 1 wrong, 2 tolerance-level, 3 the generator's error,
// -1 skipped.
int judge_answer(const Model& m, const std::vector<double>& xp, double z, double mag, const SolveResult& r) {
  if (limit_status(r.status)) return -1;
  const SolverParams prm = search_params();
  if (r.status != Status::Optimal) {
    return m.violation(xp).max() <= 1e-6 ? 1 : 2;
  }
  const double worse = r.objective - z;
  const double allowed = std::max(prm.mip_rel_gap * std::max(std::abs(r.objective), 1e-10), prm.mip_abs_gap) +
                         1e-13 * mag + 1e-9 + 1e-9 * std::abs(z);
  if (worse > allowed) return 1;
  if (-worse > 2e-6 * std::max(1.0, std::abs(z)) + 1e-13 * mag) {
    return r.has_solution && exact_point(m, r.x) ? 3 : 2;
  }
  return 0;
}

void dump_case(const Scaled& s, const char* name, int it) {
  const char* dir = std::getenv("MILP_FUZZ_DUMP");
  if (!dir) return;
  const std::string base = std::string(dir) + "/search_" + name + "_case" + std::to_string(it);
  write_mps(s.m, base + ".mps");
  write_mps(s.ref, base + "_ref.mps");
  write_point(base + ".sol", s.x);
  write_point(base + "_ref.sol", s.xref);
}

// One case: solve, judge, tally.
void run_case(const Scaled& s, const char* name, int it, bool only, Tally& t) {
  // Flushed, so a unit stopped by its limit ends on the running case (T-0193).
  std::printf("  search %s case %d start\n", name, it);
  std::fflush(stdout);
  const double zint = internal_objective(s.m, s.x);
  const double mag = objective_magnitude(s.m, s.x);
  const Outcome o = solve_with_point(s.m, s.x, zint, mag);
  if (only) std::fprintf(stderr, "%s", o.lines.all.c_str());
  int verdict = judge_answer(s.m, s.x, s.obj, mag, o.res);
  // The unscaled model and its point, solved when needed. An exact better point of the scaled model is the
  // generator's error only if the unscaled model has one too: at a shift's magnitude, 1e-13 of a row's terms can be
  // more than the 1e-9 the planting allowed (a row off by 2e-9 is exact at 1e8).
  Outcome u;
  bool u_solved = false;
  auto unscaled = [&]() -> const Outcome& {
    if (!u_solved) {
      u = solve_with_point(s.ref, s.xref, internal_objective(s.ref, s.xref), objective_magnitude(s.ref, s.xref));
      u_solved = true;
    }
    return u;
  };
  if (verdict == 3 && judge_answer(s.ref, s.xref, s.obj, objective_magnitude(s.ref, s.xref), unscaled().res) != 3) {
    verdict = 2;
  }
  if (verdict < 0) {
    ++t.skipped;
    return;
  }
  ++t.cases;
  t.optimal += o.res.status == Status::Optimal;
  const bool loaded = o.lines.loaded > 0 && !o.lines.violates;
  t.not_loaded += !loaded;
  int line_faults = 0;
  if (loaded) {
    for (int k = 0; k < kLineKinds; ++k) {
      t.lines[k] += o.lines.count[k];
      t.line_faults[k] += o.lines.faults[k];
      line_faults += o.lines.faults[k];
    }
    t.sub_gated += o.lines.sub_gated, t.within_gap += o.lines.within_gap;
    t.imprecise += o.lines.imprecise, t.lp_above += o.lines.lp_above, t.integral_lp += o.lines.integral_lp;
    t.root_redo += o.lines.root_redo, t.symmetric += o.lines.symmetric, t.cut_within_gap += o.lines.cut_within_gap;
  }
  t.tolerance += verdict == 2;
  const bool failed = verdict == 1 || verdict == 3 || line_faults > 0;
  for (int k = 0; k < kKinds; ++k) {
    if (!(s.kinds & (1u << k))) continue;
    ++t.kind_cases[k];
    t.kind_failed[k] += failed;
  }
  const char* dump_only = std::getenv("MILP_FUZZ_DUMP_CASE");
  if (failed || (dump_only && std::atoi(dump_only) == it)) dump_case(s, name, it);
  if (!failed) return;
  ++t.failed;
  t.wrong += verdict == 1;
  t.generator += verdict == 3;
  t.line_failed += line_faults > 0;
  CHECK(!failed);
  char a[64];
  unscaled();
  char ua[64];
  int u_faults = 0;
  for (int k = 0; k < kLineKinds; ++k) u_faults += u.lines.faults[k];
  std::fprintf(stderr, "  search %s case %d [%s]: %s against the planted %.12g%s; %d fault lines%s; unscaled: %s, %d fault lines\n",
               name, it, kind_list(s.kinds).c_str(), answer(o.res, a, sizeof a), s.obj,
               verdict == 1 ? " (wrong)" : verdict == 3 ? " (an exact better point: the generator is wrong)" : "",
               line_faults, loaded ? "" : " (point not loaded)", answer(u.res, ua, sizeof ua), u_faults);
  for (const std::string& l : o.lines.fault_lines) std::fprintf(stderr, "    %s\n", l.c_str());
}

int fuzz_iterations(int def) {
  const char* env = std::getenv("MILP_FUZZ_ITERS");
  return env ? std::atoi(env) : def;
}

unsigned fuzz_seed_or(unsigned def) {
  const char* env = std::getenv("MILP_FUZZ_SEED");
  return env ? static_cast<unsigned>(std::atoi(env)) : def;
}

template <class Gen>
void run_search_fuzz(const char* name, unsigned seed, int def_iters, Gen gen) {
  const int iters = fuzz_iterations(def_iters);
  if (iters <= 0) {
    std::printf("  search %s: in the long fuzz only (MILP_FUZZ_ITERS=<n>)\n", name);
    return;
  }
  // Deterministic mode: the helper's work before the search's first sync at the root, which every solve waits for, is
  // cut as in the scaled presolve fuzz (ScaledHelperBudget): its first release MILP_FJ_FIRST_RELEASE 1e5 (1e6 by
  // default) and the conflict search's first pass MILP_CDS_FIRST 1e6 (1e9). A value set in the environment is kept.
  milp_test::ScopedEnv budget;
  std::string settings;
  if (!search_default_mode()) {
    if (!std::getenv("MILP_FJ_FIRST_RELEASE")) budget.set("MILP_FJ_FIRST_RELEASE", "1e5");
    if (!std::getenv("MILP_CDS_FIRST")) budget.set("MILP_CDS_FIRST", "1e6");
    settings = std::string(", helper first release ") + std::getenv("MILP_FJ_FIRST_RELEASE") +
               ", conflict search first pass " + std::getenv("MILP_CDS_FIRST");
  }
  // The arm (the identity line tells a log's two arms apart; tools/fuzz_compare.py).
  if (const char* l = std::getenv("MILP_LMIP")) settings += std::string(", MILP_LMIP=") + l;
  const unsigned s0 = fuzz_seed_or(seed);
  std::printf("  search %s: seed %u, %d cases, %s mode%s\n", name, s0, iters,
              search_default_mode() ? "default" : "deterministic", settings.c_str());
  Draw d(s0);
  const char* only_env = std::getenv("MILP_FUZZ_ONLY");
  const int only = only_env ? std::atoi(only_env) : -1;
  Tally t;
  for (int it = 0; it < iters; ++it) {
    Spec spec = gen(d);
    const Planted pl = plant(spec);
    if (pl.skip) {
      if (only < 0 || only == it) ++t.not_planted;
      continue;
    }
    Scaled s;
    s.xref = pl.x;
    s.obj = pl.obj;
    const size_t before = spec.cols.size();
    add_guard(spec, d, s.xref);
    s.ref = spec.model();
    scale(s, d);
    if (only >= 0 && it != only) continue;
    t.guarded += spec.cols.size() > before;
    run_case(s, name, it, only >= 0, t);
  }
  std::printf("  search %s: %d cases (%d optimal), %d failed (%d wrong answers, %d with fault lines, %d generator "
              "errors); %d tolerance-level; %d skipped (limits), %d not planted, %d guarded, %d with the point not "
              "loaded\n",
              name, t.cases, t.optimal, t.failed, t.wrong, t.line_failed, t.generator, t.tolerance, t.skipped,
              t.not_planted, t.guarded, t.not_loaded);
  std::printf("  search %s lines not judged: %ld below a sub-MIP's cutoff, %ld with the incumbent within the gap, %ld "
              "outside the node by more than 1e-6 (no child), %ld closures by the node's integral LP point, %ld "
              "root closures that were a second root pass, %ld branchings with orbital fixing; %ld cuts violated "
              "with the incumbent within the gap (counted in that above); %ld "
              "closures had an LP value above the optimum's\n",
              name, t.sub_gated, t.within_gap, t.imprecise, t.integral_lp, t.root_redo, t.symmetric, t.cut_within_gap,
              t.lp_above);
  std::printf("  search %s cases (failed):", name);
  for (int k = 0; k < kKinds; ++k) std::printf("%s %s %d (%d)", k ? "," : "", kKindNames[k], t.kind_cases[k], t.kind_failed[k]);
  std::printf("\n  search %s lines (faults):", name);
  bool first = true;
  for (int k = 0; k < kLineKinds; ++k) {
    if (t.lines[k] == 0) continue;
    std::printf("%s %s %d (%d)", first ? "" : ",", kLineNames[k], t.lines[k], t.line_faults[k]);
    first = false;
  }
  std::printf("%s\n", first ? " none" : "");
  if (only < 0) CHECK(t.cases > iters / 2);
}

}  // namespace

TEST(search_random_scaled_objint_models) { run_search_fuzz("objint", 1100001u, 0, objint_model); }
TEST(search_random_scaled_aggcover_models) { run_search_fuzz("aggcover", 1100002u, 0, aggcover_model); }
TEST(search_random_scaled_zerohalf_models) { run_search_fuzz("zerohalf", 1100003u, 0, zerohalf_model); }
TEST(search_random_scaled_implied_models) { run_search_fuzz("implied", 1100004u, 0, implied_model); }
TEST(search_random_scaled_conflict_models) { run_search_fuzz("conflict", 1100005u, 0, conflict_model); }
TEST(search_random_scaled_intclose_models) { run_search_fuzz("intclose", 1100006u, 0, intclose_model); }
TEST(search_random_scaled_margin_models) { run_search_fuzz("margin", 1100007u, 0, margin_model); }
