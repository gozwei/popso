#include "milp/lp/recession.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/exact_cone.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/lp_trace.hpp"
#include "milp/lp/ray_refine.hpp"

namespace milp {

namespace {

using Verdict = RecessionResult::Verdict;

std::atomic<long long> g_calls{0}, g_rays{0}, g_none{0}, g_undecided{0}, g_lps{0}, g_iterations{0}, g_work{0};
std::atomic<long long> g_swaps{0}, g_swap_rays{0};  // MILP_LP_CONE_SWAP
std::atomic<void (*)()> g_lift_hook{nullptr};  // set_recession_lift_hook

// The limits of a call beside its LPs' own, and the work of its passes over the matrix, which the LPs do not count.
class Budget {
 public:
  explicit Budget(const LpOptions& opt) : opt_(opt) {}
  double elapsed() const { return timer_.elapsed(); }
  bool spent() const {
    return (opt_.time_limit < kInf && elapsed() > opt_.time_limit) ||
           (opt_.stop && opt_.stop->load(std::memory_order_relaxed)) || interrupted() || work::stop_reached();
  }
  void add_work(long long w) {
    work_ += w;
    work::add(w);
  }
  void count_work(long long w) { work_ += w; }  // work that an LP of its own has added to the process's already
  long long work() const { return work_; }

 private:
  const LpOptions& opt_;
  const Timer timer_;
  long long work_ = 0;
};

// The exponents of the powers of two that bring the entries' sizes together: in turn each row and each column gets the
// exponent that centres its smallest and its largest entry around 1, until nothing moves (geometric scaling in whole
// exponents). ex: the entries' exponents. Any exponents are exact, so it may end early at a limit.
struct Exponents {
  std::vector<int> row, col;
};

Exponents equilibrate(const SparseMatrix& A, const std::vector<int>& ex, Budget& budget) {
  constexpr int kRounds = 30;
  constexpr int kNone = std::numeric_limits<int>::max();
  Exponents s;
  s.row.assign(static_cast<size_t>(A.num_minor), 0);
  s.col.assign(static_cast<size_t>(A.num_major), 0);
  std::vector<int> lo, hi;
  const auto centre = [](int a, int b) { return a == kNone ? 0 : -(a + b) / 2; };  // no entry: 0
  for (int round = 0; round < kRounds && !budget.spent(); ++round) {
    budget.add_work(2 * static_cast<long long>(A.nnz()) + A.num_minor + A.num_major);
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
           const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub, Cone& c,
           Budget& budget) {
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
  const Exponents s = equilibrate(c.A, ex, budget);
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

// The most that a rounded copy may differ from the rows it is a copy of, as a part of the row's largest entry: what the
// simplex does not take for a pivot (Tolerances::pivot, 1e-7).
constexpr double kCopy = 0x1p-23;

// A row that holds on the cone: its sum over d is at least 0. Lifted from s times the cone's row `row`.
struct LiftedRow {
  std::vector<Index> index;
  std::vector<double> value;
  Index row = -1;
  double s = 0.0;
};

// s times row i of the cone is at least 0 on it (s = 1 or -1), and its logical is basic with the tableau row t. Rows
// and bounds of known sign may be added to it, with any multipliers: t's leave next to nothing of a row that is a
// rounded copy of the others, and that rest, each entry to twice the working precision and scaled to size 1, says what
// the rounding does. A multiplier of the wrong sign that is itself of a rounding's size is left out: what it would take
// away stays in the rest. entry: each row's largest entry. False: more than a rounding is left (an entry above kCopy of
// the row's size), or nothing, or a larger multiplier has the wrong sign (then the simplex has a pivot of ordinary size).
bool lift_row(const std::vector<double>& t, const Cone& c, const std::vector<double>& entry, Index i, double s, LiftedRow& out,
              Budget& budget) {
  const Index nc = c.A.num_major, m = c.A.num_minor - 1;
  const double size = entry[i];
  budget.add_work(static_cast<long long>(c.A.nnz()) + nc + m);
  std::vector<double> mult(static_cast<size_t>(m) + 1, 0.0);
  for (Index k = 0; k < m; ++k) {
    const double y = s * t[nc + k];
    if (k == i || y == 0.0) continue;
    if (is_finite(y > 0.0 ? c.rl[k] : c.ru[k])) {
      mult[k] = y;
    } else if (!(std::abs(y) * entry[k] <= kCopy * size)) {
      return false;
    }
  }
  mult[i] = s;
  out = LiftedRow{};
  out.row = i, out.s = s;
  double big = 0.0;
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

// MILP_LP_CONE_SWAP (T-0877): a lifted row that is tight in the LP's basis stands there for the row it was lifted from,
// which is basic, and its rounding is in the basis direction: a rest of some 1e-13 of that row, rounded to 2^-53 of
// itself, leaves the direction off that row by 1e-29 to 1e-27 of its terms, on the wrong side. kRayZero takes that for a
// zero; MILP_LP_RAY_ZERO measures it and refuses (rightly: exact in rationals, copy 8:7659 of the adversary misses its
// row by 2.3e-31, 1.9e-29 of the terms, though the model is unbounded). The same basis with each such row's place given
// back to the row it was lifted from, over the cone's own rows alone, has a direction of the model's data only, and it
// goes through the same proofs. False: no lifted row is tight, the row of one is not basic (both of an equation's are
// tight), the basis is singular, or the proofs refuse its direction. The LP is left as it is.
// The row given back is a near copy of a row in the basis (1e-13 apart in 8:7659), below the factor's pivot tolerance
// of 1e-11: the proof LP takes pivots down to kSwapPivot. ray_refined refines the direction to twice the working
// precision and judges what it reaches, so a basis too ill-conditioned for that can only be refused. A proven direction
// of such a basis may also be long beside its gain (copy 8510004:255: entries of 2^35 for a gain of 1, below the gain
// test of solve_cone): solve_cone tries this basis only where the LP's own proves no ray of enough gain.
constexpr double kSwapPivot = 0x1p-80;

bool source_basis_proven(const DualSimplex& lp, const Cone& c, const std::vector<LiftedRow>& lifted,
                         const LpOptions& opt, std::vector<double>& ray, long long& work) {
  const Index nc = c.A.num_major, m = c.A.num_minor - 1, own = nc + m + 1;
  const Basis b = lp.get_basis();
  if (static_cast<size_t>(b.status.size()) != static_cast<size_t>(own) + lifted.size()) return false;
  Basis s;
  s.status.assign(b.status.begin(), b.status.begin() + own);
  bool any = false;
  for (size_t k = 0; k < lifted.size(); ++k) {
    if (b.status[static_cast<size_t>(own) + k] == VarStatus::Basic) continue;
    const Index v = nc + lifted[k].row;
    if (s.status[v] != VarStatus::Basic) return false;
    // The logical is minus the row (DualSimplex): at its upper side 0 where s times the row is at its lower side 0.
    s.status[v] = lifted[k].s > 0.0 ? VarStatus::AtUpper : VarStatus::AtLower;
    any = true;
  }
  if (!any) return false;
  g_swaps.fetch_add(1, std::memory_order_relaxed);
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark yb");
  const lptrace::Mute mute;  // the proof's LP is not the solve's (its own "mark ry" too)
  DualSimplex p;
  p.load(c.A, std::vector<double>(static_cast<size_t>(nc), 0.0), c.cl, c.cu, c.rl, c.ru);
  p.set_basis(s);
  p.set_pivot_tolerance(kSwapPivot);
  const bool proven = p.refresh_factor() && p.row_ray_proven(m, 1.0, c.cost, opt) && p.primal_ray(ray);
  work += p.work();
  return proven;
}

RecessionResult solve_cone(const Cone& c, const LpOptions& opt, unsigned seed, size_t n, bool any_gain, Budget& budget) {
  // The refinement: kRounds LPs, the violations scaled up by at most 2^kLift more in each, down to kTiny (beyond what
  // twice the working precision holds). At most kTries rows are looked at for a lifted row, in each round.
  constexpr int kRounds = 12, kLift = 40, kTries = 100;
  constexpr double kTiny = 0x1p-100;
  const bool swap = cone_swap_enabled();
  RecessionResult r;
  const Index nc = c.A.num_major, m = c.A.num_minor - 1;
  r.rows = m, r.cols = nc;
  if (std::none_of(c.cost.begin(), c.cost.end(), [](double v) { return v != 0.0; })) {
    r.verdict = Verdict::None;  // no column that moves has a cost
    return r;
  }
  DualSimplex lp;
  lp.load(c.A, std::vector<double>(static_cast<size_t>(nc), 0.0), c.cl, c.cu, c.rl, c.ru);
  lp.set_seed(seed);
  std::vector<Twofold> d(static_cast<size_t>(nc)), act(static_cast<size_t>(m) + 1);
  std::vector<LiftedRow> lifted;                          // rows m + 1, ... of the LP
  std::vector<char> done(static_cast<size_t>(m) + 1, 0);  // rows that gave a lifted row
  std::vector<double> entry(static_cast<size_t>(m) + 1, 0.0), terms(static_cast<size_t>(m) + 1);
  for (Index k = 0; k < c.A.nnz(); ++k) entry[c.A.index[k]] = std::max(entry[c.A.index[k]], std::abs(c.A.value[k]));
  budget.add_work(c.A.nnz());
  std::vector<double> tableau;
  int lift = 0;  // the LP of a round is in units of 2^-lift
  for (;;) {
    LpOptions o = opt;
    o.perturb = false;  // no cost: every basis is dual feasible
    o.time_limit = std::max(0.0, opt.time_limit - budget.elapsed());
    if (opt.iteration_limit >= 0) o.iteration_limit = std::max(0LL, opt.iteration_limit - lp.iterations());
    const LpStatus st = lp.solve(o);
    ++r.rounds;
    r.iterations = lp.iterations(), r.work = lp.work();
    if (st == LpStatus::Infeasible) r.verdict = Verdict::None;
    if (st == LpStatus::TimeLimit || st == LpStatus::IterationLimit) r.verdict = Verdict::Limit;
    if (st != LpStatus::Optimal) return r;
    // A proven ray is the verdict where its gain is enough for its size.
    const auto take = [&](const std::vector<double>& ray) {
      double gain = 0.0, big = 0.0;
      for (Index j = 0; j < nc; ++j) gain -= c.cost[j] * ray[j], big = std::max(big, std::abs(ray[j]));
      if (!(gain > (any_gain ? 0.0 : opt.tol.dual_feas * big))) return false;
      r.verdict = Verdict::Ray;
      r.ray.assign(n, 0.0);
      for (Index j = 0; j < nc; ++j) r.ray[c.cols[j]] = std::ldexp(ray[j], c.col_exp[j]);
      return true;
    };
    std::vector<double> ray;
    const bool own_ray = lp.row_ray_proven(m, 1.0, c.cost, opt) && lp.primal_ray(ray);
    if (own_ray && take(ray)) {
      r.work = lp.work();
      return r;
    }
    // MILP_LP_CONE_SWAP: where the LP's basis proves no ray of enough gain, the same basis over the cone's own rows.
    if (swap && !lifted.empty()) {
      std::vector<double> source;
      long long swap_work = 0;
      const bool proven = source_basis_proven(lp, c, lifted, opt, source, swap_work);
      budget.count_work(swap_work);
      if (proven && take(source)) {
        g_swap_rays.fetch_add(1, std::memory_order_relaxed);
        r.work = lp.work();
        return r;
      }
    }
    if (own_ray) {  // a ray of too little gain: undecided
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
    std::fill(terms.begin(), terms.end(), 0.0);
    budget.add_work(c.A.nnz());
    for (Index j = 0; j < nc; ++j) {
      if (d[j].hi == 0.0) continue;
      for (Index k = c.A.begin(j); k < c.A.end(j); ++k) {
        Twofold& a = act[c.A.index[k]];
        exact::dot2_add(a.hi, a.lo, c.A.value[k], d[j].hi);
        a.lo += c.A.value[k] * d[j].lo;
        terms[c.A.index[k]] += std::abs(c.A.value[k] * d[j].hi);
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
      size += std::abs(d[j].hi);
    }
    const size_t had = lifted.size();
    int tries = 0;
    for (Index i = 0; i < rows; ++i) {
      const double v = act[i].hi + act[i].lo;
      worst = std::max(worst, past(v, lower(i), upper(i)));
      // A row with a basic logical may be a rounded copy of the nonbasic ones: then no pivot of its tableau row can be
      // seen, however the sides are scaled, and what is left of its sum over d is at most the difference's: kCopy of the
      // row's largest entry times d's. (Copies 1e-12 apart leave 1e-13, not a zero; T-0850.) Its lifted row joins the
      // LP; the row itself stays, for the proof. A row that is no copy of this basis' nonbasic ones can be one in a later
      // basis. A row without a term in d is exactly 0: nothing to settle. Each such row is a few passes over the matrix:
      // the limits are looked at before each.
      if (i < m && !done[i] && terms[i] > 0.0 && std::abs(v) <= kCopy * entry[i] * size && tries < kTries) {
        if (void (*hook)() = g_lift_hook.load(std::memory_order_relaxed)) [[unlikely]] hook();
        if (budget.spent()) {
          r.verdict = Verdict::Limit;
          return r;
        }
        if (!lp.tableau_row(nc + i, tableau)) continue;
        budget.add_work(c.A.nnz());
        ++tries;
        const size_t before = lifted.size();
        LiftedRow row;
        if (is_finite(c.rl[i]) && lift_row(tableau, c, entry, i, 1.0, row, budget)) lifted.push_back(row);
        if (is_finite(c.ru[i]) && lift_row(tableau, c, entry, i, -1.0, row, budget)) lifted.push_back(row);
        done[i] = lifted.size() > before;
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
    case Verdict::None: return "no ray found";
    case Verdict::Undecided: return "undecided";
    case Verdict::Limit: return "stopped at a limit";
  }
  return "?";
}

bool ray_cone_enabled() {
  const char* v = std::getenv("MILP_LP_RAY_CONE");
  return !v || !*v || std::atof(v) != 0.0;
}

bool cone_swap_enabled() {
  const char* v = std::getenv("MILP_LP_CONE_SWAP");
  return v && *v && std::atof(v) != 0.0;
}

RecessionResult recession_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                              const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                              const std::vector<double>& row_ub, const LpOptions& opt, unsigned seed, bool any_gain) {
  RecessionResult r;
  Cone c;
  Budget budget(opt);
  if (build(A, cost, col_lb, col_ub, row_lb, row_ub, c, budget)) r = solve_cone(c, opt, seed, cost.size(), any_gain, budget);
  r.work += budget.work();
  g_calls.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::Ray) g_rays.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::None) g_none.fetch_add(1, std::memory_order_relaxed);
  if (r.verdict == Verdict::Undecided) g_undecided.fetch_add(1, std::memory_order_relaxed);
  g_lps.fetch_add(r.rounds, std::memory_order_relaxed);
  g_iterations.fetch_add(r.iterations, std::memory_order_relaxed);
  g_work.fetch_add(r.work, std::memory_order_relaxed);
  return r;
}

RecessionResult recession_ray_exact(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                    const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                    const std::vector<double>& row_ub, bool limits) {
  constexpr long long kWork = 400'000'000;
  RecessionResult r;
  Cone c;
  const LpOptions none;  // the exact cone has its own limit, kWork
  Budget budget(none);
  if (!build(A, cost, col_lb, col_ub, row_lb, row_ub, c, budget)) return r;
  const exact::ConeResult x = exact::cone_ray(c.A, c.cl, c.cu, c.rl, c.ru, kWork, limits);
  r.rows = c.A.num_minor - 1, r.cols = c.A.num_major;
  r.iterations = x.pivots, r.work = x.work + budget.work();
  if (x.answer == exact::ConeAnswer::None) r.verdict = Verdict::None;
  if (x.answer == exact::ConeAnswer::Ray) {
    r.verdict = Verdict::Ray;
    r.ray.assign(cost.size(), 0.0);
    for (size_t j = 0; j < c.cols.size(); ++j) r.ray[c.cols[j]] = std::ldexp(x.ray[j], c.col_exp[j]);
  }
  return r;
}

RecessionResult recession_ray_confirm(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                      const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                      const std::vector<double>& row_ub, const std::vector<double>& ray, bool limits) {
  // The other columns stay at 0, so they are left out as boxed ones, and the rows that they alone are in as free ones.
  std::vector<double> cl(cost.size(), 0.0), cu(cost.size(), 0.0), rl(row_lb.size(), -kInf), ru(row_ub.size(), kInf);
  long long entries = 0;
  for (Index j = 0; j < A.num_major; ++j) {
    if (ray[j] == 0.0) continue;
    cl[j] = col_lb[j], cu[j] = col_ub[j];
    for (Index k = A.begin(j); k < A.end(j); ++k) rl[A.index[k]] = row_lb[A.index[k]], ru[A.index[k]] = row_ub[A.index[k]];
    entries += A.end(j) - A.begin(j);
  }
  RecessionResult r = recession_ray_exact(A, cost, cl, cu, rl, ru, limits);
  r.work += A.num_major + A.num_minor + entries;
  return r;
}

RecessionResult recession_ray_settle(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                     const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                     const std::vector<double>& row_ub, const std::vector<double>& ray) {
  constexpr std::ptrdiff_t kFew = 32;           // columns that the exact cone settles at once
  constexpr long long kWork = 2'000'000'000;  // a few seconds
  long long work = 0;
  if (static_cast<std::ptrdiff_t>(ray.size()) - std::count(ray.begin(), ray.end(), 0.0) > kFew) {
    const RayRefinement f = refine_ray(A, cost, col_lb, col_ub, row_lb, row_ub, ray, kWork);
    work = f.work;
    if (f.proven) {
      RecessionResult r;
      r.verdict = Verdict::Ray;
      r.ray = ray;
      r.rounds = f.steps;
      r.work = work;
      return r;
    }
  }
  RecessionResult r = recession_ray_confirm(A, cost, col_lb, col_ub, row_lb, row_ub, ray, true);
  r.work += work;
  return r;
}

void set_recession_lift_hook(void (*hook)()) { g_lift_hook.store(hook, std::memory_order_relaxed); }

RecessionCounts recession_counts() {
  RecessionCounts c;
  c.calls = g_calls.load(std::memory_order_relaxed), c.rays = g_rays.load(std::memory_order_relaxed);
  c.none = g_none.load(std::memory_order_relaxed), c.undecided = g_undecided.load(std::memory_order_relaxed);
  c.lps = g_lps.load(std::memory_order_relaxed), c.iterations = g_iterations.load(std::memory_order_relaxed);
  c.work = g_work.load(std::memory_order_relaxed);
  c.swaps = g_swaps.load(std::memory_order_relaxed), c.swap_rays = g_swap_rays.load(std::memory_order_relaxed);
  return c;
}

}  // namespace milp
