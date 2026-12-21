#include "milp/lp/recession.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "milp/core/timer.hpp"
#include "milp/lp/exact_dot.hpp"

namespace milp {

namespace {

using Verdict = RecessionResult::Verdict;

std::atomic<long long> g_calls{0}, g_rays{0}, g_none{0}, g_undecided{0}, g_lps{0}, g_iterations{0}, g_work{0};

// The exponents of the powers of two that bring the entries' sizes together: in turn each row and each column gets the
// exponent that centres its smallest and its largest entry around 1, until nothing moves (geometric scaling in whole
// exponents). ex: the entries' exponents.
struct Exponents {
  std::vector<int> row, col;
};

Exponents equilibrate(const SparseMatrix& A, const std::vector<int>& ex) {
  constexpr int kRounds = 30;
  constexpr int kNone = std::numeric_limits<int>::max();
  Exponents s;
  s.row.assign(static_cast<size_t>(A.num_minor), 0);
  s.col.assign(static_cast<size_t>(A.num_major), 0);
  std::vector<int> lo, hi;
  const auto centre = [](int a, int b) { return a == kNone ? 0 : -(a + b) / 2; };  // no entry: 0
  for (int round = 0; round < kRounds; ++round) {
    bool moved = false;
    lo.assign(s.row.size(), kNone);
    hi.assign(s.row.size(), -kNone);
    for (Index j = 0; j < A.num_major; ++j) {
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        const int e = ex[k] + s.col[j];
        lo[A.index[k]] = std::min(lo[A.index[k]], e), hi[A.index[k]] = std::max(hi[A.index[k]], e);
      }
    }
    for (size_t i = 0; i < s.row.size(); ++i) {
      const int r = centre(lo[i], hi[i]);
      moved = moved || r != s.row[i];
      s.row[i] = r;
    }
    for (Index j = 0; j < A.num_major; ++j) {
      int a = kNone, b = -kNone;
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        const int e = ex[k] + s.row[A.index[k]];
        a = std::min(a, e), b = std::max(b, e);
      }
      const int c = centre(a, b);
      moved = moved || c != s.col[j];
      s.col[j] = c;
    }
    if (!moved) break;
  }
  return s;
}

// The cone: the rows with a finite side and the columns with an infinite one (the others say nothing, or do not move),
// the cost as the last row, equilibrated. false: an entry is not a normal double, before or after.
struct Cone {
  SparseMatrix A;
  std::vector<double> cost, cl, cu, rl, ru;  // sides 0 or infinite; the cost row's -1
  std::vector<Index> cols;                   // the model's columns
  std::vector<int> col_exp;                  // d_j of the model = 2^col_exp d_j of the cone
};

bool build(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
           const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub, Cone& c) {
  std::vector<Index> row_of(static_cast<size_t>(A.num_minor), -1);
  for (Index i = 0; i < A.num_minor; ++i) {
    if (!is_finite(row_lb[i]) && !is_finite(row_ub[i])) continue;
    row_of[i] = static_cast<Index>(c.rl.size());
    c.rl.push_back(is_finite(row_lb[i]) ? 0.0 : -kInf);
    c.ru.push_back(is_finite(row_ub[i]) ? 0.0 : kInf);
  }
  const Index m = static_cast<Index>(c.rl.size());
  c.rl.push_back(-1.0), c.ru.push_back(-1.0);
  c.A.num_minor = m + 1;
  for (Index j = 0; j < A.num_major; ++j) {
    if (is_finite(col_lb[j]) && is_finite(col_ub[j])) continue;
    c.cols.push_back(j);
    c.cl.push_back(is_finite(col_lb[j]) ? 0.0 : -kInf);
    c.cu.push_back(is_finite(col_ub[j]) ? 0.0 : kInf);
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      if (row_of[A.index[k]] >= 0 && A.value[k] != 0.0) c.A.index.push_back(row_of[A.index[k]]), c.A.value.push_back(A.value[k]);
    }
    if (cost[j] != 0.0) c.A.index.push_back(m), c.A.value.push_back(cost[j]);
    c.A.start.push_back(c.A.nnz());
    ++c.A.num_major;
  }
  std::vector<int> ex;
  ex.reserve(c.A.value.size());
  for (const double v : c.A.value) {
    if (!std::isnormal(v)) return false;
    ex.push_back(std::ilogb(v));
  }
  const Exponents s = equilibrate(c.A, ex);
  c.col_exp = s.col;
  c.cost.assign(c.cols.size(), 0.0);
  for (Index j = 0; j < c.A.num_major; ++j) {
    for (Index k = c.A.begin(j); k < c.A.end(j); ++k) {
      double& v = c.A.value[k];
      v = std::ldexp(v, s.row[c.A.index[k]] + s.col[j]);
      if (!std::isnormal(v)) return false;
      if (c.A.index[k] == m) c.cost[j] = v;
    }
  }
  return true;
}

// A value kept as hi + lo.
struct Twofold {
  double hi = 0.0, lo = 0.0;
  void add(double v) {
    const double s = hi + v;
    const double t = exact::two_sum_err(hi, v, s) + lo;
    hi = s + t;
    lo = exact::two_sum_err(s, t, hi);
  }
};

// A row that holds on the cone: its sum over d is at least 0.
struct LiftedRow {
  std::vector<Index> index;
  std::vector<double> value;
};

// s times row i of the cone is at least 0 on it (s = 1 or -1), and its logical is basic with the tableau row t. Rows
// and bounds of known sign may be added to it, with any multipliers: t's leave next to nothing of a row that is a
// rounded copy of the others, and that rest, each entry to twice the working precision and scaled to size 1, says what
// the rounding does. False: more than a rounding is left (an entry above kCopy of the row's size), or nothing, or a
// multiplier has the wrong sign (then the simplex has a pivot of ordinary size).
bool lift_row(const std::vector<double>& t, const Cone& c, Index i, double s, LiftedRow& out) {
  constexpr double kCopy = 0x1p-30, kNoise = 1e-12;
  const Index nc = c.A.num_major, m = c.A.num_minor - 1;
  std::vector<double> mult(static_cast<size_t>(m) + 1, 0.0);
  for (Index k = 0; k < m; ++k) {
    const double y = s * t[nc + k];
    if (k == i || y == 0.0) continue;
    if (is_finite(y > 0.0 ? c.rl[k] : c.ru[k])) {
      mult[k] = y;
    } else if (std::abs(y) > kNoise) {
      return false;
    }
  }
  mult[i] = s;
  out = LiftedRow{};
  double size = 0.0, big = 0.0;
  for (Index j = 0; j < nc; ++j)
    for (Index k = c.A.begin(j); k < c.A.end(j); ++k)
      if (c.A.index[k] == i) size = std::max(size, std::abs(c.A.value[k]));
  for (Index j = 0; j < nc; ++j) {
    double hi = 0.0, lo = 0.0;
    for (Index k = c.A.begin(j); k < c.A.end(j); ++k) {
      const double y = mult[c.A.index[k]];
      if (y != 0.0) exact::dot2_add(hi, lo, c.A.value[k], y);
    }
    const double v = hi + lo;
    if (!(std::abs(v) <= kCopy * size)) {  // also a NaN
      if (std::isfinite(v) && is_finite(v < 0.0 ? c.cl[j] : c.cu[j])) continue;  // -v d_j >= 0 added
      return false;
    }
    if (v == 0.0) continue;
    out.index.push_back(j), out.value.push_back(v);
    big = std::max(big, std::abs(v));
  }
  if (!(big > 0.0)) return false;
  const int up = -std::ilogb(big);
  for (double& v : out.value) v = std::ldexp(v, up);
  return true;
}

RecessionResult solve_cone(const Cone& c, const LpOptions& opt, unsigned seed, size_t n) {
  // The refinement: kRounds LPs, the violations scaled up by at most 2^kLift more in each, down to kTiny (beyond what
  // twice the working precision holds). At most kTries tight rows are looked at for a lifted row.
  constexpr int kRounds = 12, kLift = 40, kTries = 100;
  constexpr double kTiny = 0x1p-100, kTight = 1e-12;
  RecessionResult r;
  const Index nc = c.A.num_major, m = c.A.num_minor - 1;
  r.rows = m, r.cols = nc;
  if (std::none_of(c.cost.begin(), c.cost.end(), [](double v) { return v != 0.0; })) {
    r.verdict = Verdict::None;  // no column that moves has a cost
    return r;
  }
  const Timer timer;
  DualSimplex lp;
  lp.load(c.A, std::vector<double>(static_cast<size_t>(nc), 0.0), c.cl, c.cu, c.rl, c.ru);
  lp.set_seed(seed);
  std::vector<Twofold> d(static_cast<size_t>(nc)), act(static_cast<size_t>(m) + 1);
  std::vector<LiftedRow> lifted;                           // rows m + 1, ... of the LP
  std::vector<char> tried(static_cast<size_t>(m) + 1, 0);  // rows given to lift_row
  int tries = 0;
  std::vector<double> tableau;
  int lift = 0;  // the LP of a round is in units of 2^-lift
  for (;;) {
    LpOptions o = opt;
    o.perturb = false;  // no cost: every basis is dual feasible
    o.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
    if (opt.iteration_limit >= 0) o.iteration_limit = std::max(0LL, opt.iteration_limit - lp.iterations());
    const LpStatus st = lp.solve(o);
    ++r.rounds;
    r.iterations = lp.iterations(), r.work = lp.work();
    if (st == LpStatus::Infeasible) r.verdict = Verdict::None;
    if (st == LpStatus::TimeLimit || st == LpStatus::IterationLimit) r.verdict = Verdict::Limit;
    if (st != LpStatus::Optimal) return r;
    std::vector<double> ray;
    if (lp.row_ray_proven(m, 1.0, c.cost, opt) && lp.primal_ray(ray)) {
      double gain = 0.0, big = 0.0;
      for (Index j = 0; j < nc; ++j) gain -= c.cost[j] * ray[j], big = std::max(big, std::abs(ray[j]));
      if (gain > opt.tol.dual_feas * big) {
        r.verdict = Verdict::Ray;
        r.ray.assign(n, 0.0);
        for (Index j = 0; j < nc; ++j) r.ray[c.cols[j]] = std::ldexp(ray[j], c.col_exp[j]);
      }
      r.work = lp.work();
      return r;
    }
    r.work = lp.work();
    if (r.rounds == kRounds) return r;
    const double* x = lp.x();
    for (Index j = 0; j < nc; ++j) {
      if (!std::isfinite(x[j])) return r;
      d[j].add(std::ldexp(x[j], -lift));
    }
    // The sides of the next LP: what d leaves of the cone's.
    std::fill(act.begin(), act.end(), Twofold{});
    for (Index j = 0; j < nc; ++j) {
      if (d[j].hi == 0.0) continue;
      for (Index k = c.A.begin(j); k < c.A.end(j); ++k) {
        Twofold& a = act[c.A.index[k]];
        exact::dot2_add(a.hi, a.lo, c.A.value[k], d[j].hi);
        a.lo += c.A.value[k] * d[j].lo;
      }
    }
    for (size_t k = 0; k < lifted.size(); ++k) {
      Twofold& a = act[static_cast<size_t>(m) + 1 + k];
      for (size_t e = 0; e < lifted[k].index.size(); ++e) {
        const Twofold& v = d[lifted[k].index[e]];
        exact::dot2_add(a.hi, a.lo, lifted[k].value[e], v.hi);
        a.lo += lifted[k].value[e] * v.lo;
      }
    }
    act[m].add(1.0);  // the cost row's distance from its side -1
    const Index rows = static_cast<Index>(act.size());
    const auto lower = [&](Index i) { return i < m ? c.rl[i] : 0.0; };
    const auto upper = [&](Index i) { return i < m ? c.ru[i] : i == m ? 0.0 : kInf; };
    // How far v, which is to be in [lo, hi], each 0 or infinite, is outside.
    const auto past = [](double v, double lo, double hi) {
      return std::max(is_finite(lo) ? -v : 0.0, is_finite(hi) ? v : 0.0);
    };
    double worst = 0.0, size = 0.0;
    for (Index j = 0; j < nc; ++j) {
      worst = std::max(worst, past(d[j].hi + d[j].lo, c.cl[j], c.cu[j]));
      size = std::max(size, std::abs(d[j].hi));
    }
    const size_t had = lifted.size();
    for (Index i = 0; i < rows; ++i) {
      const double v = act[i].hi + act[i].lo;
      worst = std::max(worst, past(v, lower(i), upper(i)));
      // A tight row with a basic logical may be a rounded copy of the nonbasic ones: then its side of 0 is the rounding's,
      // and no pivot of its tableau row can be seen, however the sides are scaled. Its lifted row joins the LP; the row
      // itself stays, for the proof.
      if (i < m && std::abs(v) <= kTight * size && !tried[i] && tries < kTries && lp.tableau_row(nc + i, tableau)) {
        tried[i] = 1, ++tries;
        LiftedRow row;
        if (is_finite(c.rl[i]) && lift_row(tableau, c, i, 1.0, row)) lifted.push_back(row);
        if (is_finite(c.ru[i]) && lift_row(tableau, c, i, -1.0, row)) lifted.push_back(row);
      }
    }
    if (!std::isfinite(worst) || worst <= kTiny) return r;  // nothing left to settle, and still no proof
    const bool again = lifted.size() > had;                 // new rows: from the cone's own sides
    if (again) std::fill(d.begin(), d.end(), Twofold{}), std::fill(act.begin(), act.end(), Twofold{});
    lift = again ? 0 : std::min(lift + kLift, -std::ilogb(worst));
    const auto side = [&](double s, double v) { return is_finite(s) ? 0.0 - std::ldexp(v, lift) : s; };
    for (Index j = 0; j < nc; ++j) {
      const double v = d[j].hi + d[j].lo;
      lp.set_col_bounds(j, side(c.cl[j], v), side(c.cu[j], v));
    }
    for (Index i = 0; i < rows; ++i) {
      const double v = act[i].hi + act[i].lo + (again && i == m ? 1.0 : 0.0);
      lp.set_row_bounds(i, side(lower(i), v), side(upper(i), v));
    }
    for (size_t k = had; k < lifted.size(); ++k) {
      const LiftedRow& row = lifted[k];
      lp.add_rows(1, {0, static_cast<Index>(row.index.size())}, row.index, row.value, {0.0}, {kInf});
      act.emplace_back();
    }
    lp.set_basis(lp.get_basis());  // the values from the new sides, not from their large moves
  }
}

}  // namespace

const char* to_string(Verdict v) {
  switch (v) {
    case Verdict::Ray: return "a ray of the model's data";
    case Verdict::None: return "no ray";
    case Verdict::Undecided: return "undecided";
    case Verdict::Limit: return "stopped at a limit";
  }
  return "?";
}

bool ray_cone_enabled() {
  const char* v = std::getenv("MILP_LP_RAY_CONE");
  return v && *v && std::atof(v) != 0.0;
}

RecessionResult recession_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                              const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                              const std::vector<double>& row_ub, const LpOptions& opt, unsigned seed) {
  RecessionResult r;
  Cone c;
  if (build(A, cost, col_lb, col_ub, row_lb, row_ub, c)) r = solve_cone(c, opt, seed, cost.size());
  g_calls.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::Ray) g_rays.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::None) g_none.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::Undecided) g_undecided.fetch_add(1, std::memory_order_relaxed);
  g_lps.fetch_add(r.rounds, std::memory_order_relaxed);
  g_iterations.fetch_add(r.iterations, std::memory_order_relaxed);
  g_work.fetch_add(r.work, std::memory_order_relaxed);
  return r;
}

RecessionCounts recession_counts() {
  RecessionCounts c;
  c.calls = g_calls.load(std::memory_order_relaxed), c.rays = g_rays.load(std::memory_order_relaxed);
  c.none = g_none.load(std::memory_order_relaxed), c.undecided = g_undecided.load(std::memory_order_relaxed);
  c.lps = g_lps.load(std::memory_order_relaxed), c.iterations = g_iterations.load(std::memory_order_relaxed);
  c.work = g_work.load(std::memory_order_relaxed);
  return c;
}

}  // namespace milp
