// Gomory mixed-integer cuts from simplex tableau rows.
//
// The tableau row of a basic integer variable x_B reads
//   x_B + sum_{j nonbasic} alpha_j x_j = 0      (over structurals and logicals).
// Nonbasic variables are shifted to their active bound (complemented at upper),
// y_j = x_j - l_j or y_j = u_j - x_j >= 0, giving x_B + sum a_j y_j = beta, from
// which the GMI cut sum g_j y_j >= 1 follows. Logicals s_i = -a_i x are then
// substituted back to obtain a cut over structural variables only.
//
// MILP_GMI_REAGG (T-0548; 3 by default since T-0576, 0 the old cuts; cut.hpp): the row from its multipliers. The tableau row's logical
// entries are its multipliers lambda_i (the row is sum_i lambda_i (a_i x + s_i) = 0), and its structural entries
// should be alpha_k = sum_i lambda_i a_ik; the LP computes them in floating point, through the factor. Where they
// cancel, the computed entry can be off by far more than the cut's margin covers (T-0542, scaled_near_parallel
// 1430006 #1365: an entry 2.98605e-8 for 2.98023e-8, two terms of 3.5e5 cancelling; times the column's bound 1.04e8
// beta moved by 6e-3, and the GMI cut cut off the optimum). Any lambda gives a valid equation, so the entries are
// taken again as sum_i lambda_i a_ik over the nonbasic logicals (a basic one's lambda taken as 0), each product
// and sum error-free (TwoProduct by fma, TwoSum), and x_B's entry minus 1. What the equation then has on basic
// structurals (x_B's included) are residues, about the size of the factor's error: such a term is taken as a
// continuous y at the column's bound nearest to its LP value (a row with one on a column with no finite bound gives
// no cut). The row's beta is not checked against x_B's LP value (the LP's x has the error the row had).
// The errors left, and what they cost: let the cut be built from entries v_j while the exact row has alpha_j, |v_j -
// alpha_j| <= D_j (structurals only: the logical entries are the multipliers themselves), and let beta be taken with
// entries v'_j, |v'_j - alpha_j| <= D'_j <= D_j (v'_j = v_j, D'_j = D_j but for a recomputed row, below). The exact
// row reads x_B + sum v_j y_j = beta + P with P = sum_j (v'_j - alpha_j) b_j + (v_j - alpha_j) y_j (signs aside); the
// GMI derivation (second pass) carries P through, sum g_j y_j >= 1 + P / f0 on one side, 1 - P / (1 - f0) on the
// other, so sum g_j y_j >= 1 - L |P| with L = 1 / min(f0, 1 - f0). A column with both bounds finite adds at most
// min(D'_j |b_j| + D_j (u_j - l_j), D_j max(|l_j|, |u_j|) + (D_j - D'_j) |b_j|) to |P| (a column the cut has no entry
// for, D_j max(|l_j|, |u_j|)); one with a single finite bound b_j adds D'_j |b_j| + D_j y_j. Then sum (g_j + L D_j)
// y_j >= 1 - C over those y_j, and since every g_j and y_j is >= 0, sum g_j y_j >= (1 - r)(1 - C) >= 1 - C - r with
// r = max L D_j / (g_j + L D_j). A term with g_j = 0 there (the cut has no y_j to scale) has no bound: it is weighed
// at the LP value, L D_j max(1, |x_j - b_j|) (as MILP_TMIR_EXACT does; free columns L D_j max(1, |x_j|)), and counted
// in the debug line. So
//   E_row = L C + r + (the weighed terms),   C = the both-finite columns' terms above + the others' D'_j |b_j|.
//  - MILP_GMI_REAGG=1: every cut is built from the recomputed row, and E_row joins MILP_GMI_ROUND's E. Its entry
//    hi + lo is rounded to v_j with the low part r_j = hi + lo - v_j exact (TwoSum); beta takes v_j + r_j (and
//    MILP_GMI_ROUND's rho covers that sum's rounding), so D'_j is the rounding left in lo's own sum ((2 c + 4) u of
//    the errors' magnitudes, c terms) and D_j = |r_j| + D'_j. The bound's term, of the bound's size, is then left
//    with the second-order error only (T-0157's case 9392: bounds 4.8e7, |r_j| 1e-17, D'_j 1e-24).
//    The recomputing pass counts as work (the multipliers' rows' entries).
//  - MILP_GMI_REAGG=3: the cut is built from the LP's row as without the switch; when it is pushed (not dropped), the
//    row is recomputed and E_row taken with D_j = |a_j - v_j| + the recomputed entry's own D_j (a_j the LP's entry
//    the cut used: 0 for basic columns and for entries the cut left out). The cut stays if E_row + (MILP_GMI_ROUND's
//    E if the side was not relaxed by it, else 0) <= T, half of clean_cut's margin (as MILP_GMI_ROUND); else it is
//    dropped and the cut built from the recomputed row as with 1. The recomputing pass is not counted as work for a
//    cut that stays (the search is then the one without the switch, work counts included); for a replaced one it is.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/presolve/implied_int.hpp"

namespace milp {

namespace {

// MILP_GMI_REAGG: SepaCounts' fields over every Gomory separator of the process (gmi_reagg_process_counts).
std::atomic<long long> g_reagg_rows{0}, g_reagg_replaced{0}, g_reagg_skipped{0}, g_reagg_row_work{0},
    g_reagg_extra_work{0};

class GomorySeparator : public Separator {
 public:
  const char* name() const override { return "gomory"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_; }
  void add_counts(SepaCounts& c) const override {
    c.gmi_rows += counts_.gmi_rows, c.gmi_replaced += counts_.gmi_replaced, c.gmi_skipped += counts_.gmi_skipped;
    c.gmi_row_work += counts_.gmi_row_work, c.gmi_extra_work += counts_.gmi_extra_work;
  }
  bool uses_tableau() const override { return true; }
  bool begin_tableau(const SepaContext& ctx) override {
    begin(ctx);
    begun_ = true;
    return !cand_.empty();
  }

 private:
  void begin(const SepaContext& ctx);  // the rows' integrality and the candidates (before any tableau row)
  long long work_ = 0;
  bool begun_ = false;  // begin_tableau ran; the next separate() goes on from there
  std::vector<std::pair<double, Index>> cand_;
  bool all_dense_ = false;  // the last call's tableau rows gave no cut and some were too dense
  std::vector<double> alpha_, coef_;
  std::vector<double> coef_lo_, coef_abs_;  // MILP_GMI_ROUND: per column, the coefficient's exact error; sum of |terms|
  std::vector<Index> anz_;  // nonzero positions of alpha_ (ascending)
  std::vector<char> int_row_, mark_;
  // MILP_GMI_REAGG: the recomputed row over rcols_ (rv_: its structural entries, x_B's minus 1, each within |rlo_| +
  // racc_ of the exact one; rv_ + rlo_ within racc_), its error-free sums (hi_ + the exact sum of what lo_ adds up;
  // labs_: those errors' magnitudes, rcnt_: their terms), rmark_ (in rcols_), resid_ (a basic structural taken as a
  // continuous term at a bound), gy_ (the cut's coefficient of each structural y_j, the row being built), counts_.
  long long recompute(const DualSimplex& lp, Index jb, double kZero);
  bool differs(const DualSimplex& lp, double kZero) const;
  bool install(const DualSimplex& lp);
  // Adds to counts_ and to the process's counts (statistics only).
  void tally(long long rows, long long replaced, long long skipped, long long row_work, long long extra_work) {
    counts_.gmi_rows += rows, counts_.gmi_replaced += replaced, counts_.gmi_skipped += skipped;
    counts_.gmi_row_work += row_work, counts_.gmi_extra_work += extra_work;
    constexpr auto r = std::memory_order_relaxed;
    g_reagg_rows.fetch_add(rows, r), g_reagg_replaced.fetch_add(replaced, r), g_reagg_skipped.fetch_add(skipped, r);
    g_reagg_row_work.fetch_add(row_work, r), g_reagg_extra_work.fetch_add(extra_work, r);
  }
  std::vector<double> rv_, rlo_, racc_, hi_, lo_, labs_, gy_;
  std::vector<long long> rcnt_;
  std::vector<char> rmark_, resid_;
  std::vector<Index> rcols_;
  SepaCounts counts_;
};

bool near_int(double v, double tol) { return std::abs(v - std::round(v)) <= tol; }

// MILP_GMI_ROUND (T-0346; default 1: on since T-0355, 0 restores the old cuts; read on every call): the side of each
// GMI cut is relaxed by the cut's own rounding error when that error exceeds what clean_cut's safety margin covers.
// Derivation at the second pass below. MILP_DEBUG_GMI_ROUND=1 prints each cut's error terms (stderr).
bool gmi_round_on() {
  const char* v = std::getenv("MILP_GMI_ROUND");
  return !v || std::atoi(v) != 0;
}
bool gmi_round_debug() {
  const char* v = std::getenv("MILP_DEBUG_GMI_ROUND");
  return v && std::atoi(v) != 0;
}
bool gmi_reagg_debug() {
  const char* v = std::getenv("MILP_DEBUG_GMI_REAGG");
  return v && std::atoi(v) != 0;
}

// The rounding error of s = fl(a + b): a + b = s + two_sum_err(a, b, s) exactly (Knuth's TwoSum; round to nearest,
// no overflow).
double two_sum_err(double a, double b, double s) {
  const double z = s - a;
  return (a - (s - z)) + (b - z);
}

// Integer, or implied integer (MipProblem::implied_int: integral in some optimal solution) with integral
// global bounds.
bool int_col(const MipProblem& p, Index j) {
  if (p.is_int[j]) return true;
  auto ib = [](double b) { return !is_finite(b) || b == std::round(b); };
  return p.is_implied_int(j) && ib(p.col_lb[j]) && ib(p.col_ub[j]);
}

void GomorySeparator::begin(const SepaContext& ctx) {
  const MipProblem& p = ctx.p;
  const DualSimplex& lp = ctx.lp;
  const Index n = lp.num_cols(), m = lp.num_rows();
  const SparseMatrix& R = lp.scaled_row_matrix();
  const double* x = ctx.x;
  work_ = R.nnz();  // the pass below

  // Rows whose logical is integer for integer x: integer coefficients on integer columns.
  int_row_.assign(m, 1);
  for (Index i = 0; i < m; ++i) {
    const double us = lp.row_unscale(i);
    for (Index k = R.begin(i); k < R.end(i) && int_row_[i]; ++k) {
      const double a = R.value[k] * us;
      int_row_[i] = int_col(p, R.index[k]) && a == std::round(a);
    }
    // 2: integer through an implied integer (for the count only).
    if (int_row_[i] && !p.implied_int.empty()) {
      for (Index k = R.begin(i); k < R.end(i) && int_row_[i] == 1; ++k)
        if (!p.is_int[R.index[k]]) int_row_[i] = 2;
    }
  }

  // Candidate rows: fractional basic integer structurals, most fractional first.
  cand_.clear();
  for (Index j : lp.basic_vars()) {
    if (j >= n || !p.is_int[j]) continue;
    const double f = x[j] - std::floor(x[j]);
    if (f < 0.01 || f > 0.99) continue;
    cand_.emplace_back(std::abs(f - 0.5), j);
  }
  std::sort(cand_.begin(), cand_.end());
  const size_t max_rows = 500;
  if (cand_.size() > max_rows) cand_.resize(max_rows);
}

// MILP_GMI_REAGG: row jb's structural entries again from its multipliers in alpha_ (derivation at the top), into rv_,
// rlo_ and racc_ over rcols_ (empty before). Returns the entries read.
long long GomorySeparator::recompute(const DualSimplex& lp, Index jb, double kZero) {
  const Index n = lp.num_cols();
  const SparseMatrix& R = lp.scaled_row_matrix();
  long long work = 0;
  for (Index j : anz_) {
    if (j < n || lp.status(j) == VarStatus::Basic) continue;
    const double lam = alpha_[j];
    if (lam == 0.0 || std::abs(lam) < kZero) continue;  // a term the passes leave out (MILP_GOMORY_KEEP_TINY=0)
    const Index i = j - n;
    const double us = lp.row_unscale(i);
    work += R.end(i) - R.begin(i);
    for (Index k = R.begin(i); k < R.end(i); ++k) {
      const Index c = R.index[k];
      const double a = R.value[k] * us, t = lam * a, et = std::fma(lam, a, -t), s = hi_[c] + t;
      const double es = two_sum_err(hi_[c], t, s);
      hi_[c] = s, lo_[c] += et + es, labs_[c] += std::abs(et) + std::abs(es), ++rcnt_[c];
      if (!rmark_[c]) rmark_[c] = 1, rcols_.push_back(c);
    }
  }
  if (!rmark_[jb]) rmark_[jb] = 1, rcols_.push_back(jb);
  const double u53 = std::ldexp(1.0, -53);
  for (Index c : rcols_) {
    double h = hi_[c], l = lo_[c], la = labs_[c];
    long long cnt = rcnt_[c];
    if (c == jb) {
      const double h1 = h - 1.0, e1 = two_sum_err(h, -1.0, h1);
      h = h1, l += e1, la += std::abs(e1), ++cnt;
    }
    const double v = h + l;
    rv_[c] = v, rlo_[c] = two_sum_err(h, l, v);  // h + l = v + rlo_ exactly
    racc_[c] = static_cast<double>(2 * cnt + 4) * u53 * la;  // the rounding of l's own sum
  }
  work += static_cast<long long>(rcols_.size());
  return work;
}

// MILP_GMI_REAGG: whether the LP's row in alpha_ (as the passes read it) and the recomputed one differ.
bool GomorySeparator::differs(const DualSimplex& lp, double kZero) const {
  const Index n = lp.num_cols();
  auto lp_entry = [&](Index c) {
    const double a = alpha_[c];
    return lp.status(c) == VarStatus::Basic || std::abs(a) < kZero ? 0.0 : a;
  };
  for (Index c : rcols_)
    if (lp_entry(c) != rv_[c]) return true;
  for (Index j : anz_)
    if (j < n && !rmark_[j] && lp_entry(j) != 0.0) return true;
  return false;
}

// MILP_GMI_REAGG: puts the recomputed row into alpha_ and anz_ (the logical entries stay) and marks its residues in
// resid_. Returns true if a residue sits on a column with no finite bound (the passes then give no cut).
bool GomorySeparator::install(const DualSimplex& lp) {
  const Index n = lp.num_cols();
  size_t w = 0;
  for (Index j : anz_) {
    if (j < n) {
      alpha_[j] = 0.0;
      continue;
    }
    anz_[w++] = j;
  }
  anz_.resize(w);
  bool bad = false;
  for (Index c : rcols_) {
    const double v = rv_[c];
    alpha_[c] = v;
    if (v == 0.0) continue;
    if (lp.status(c) == VarStatus::Basic) {
      resid_[c] = 1;
      if (!is_finite(lp.var_lower(c)) && !is_finite(lp.var_upper(c))) bad = true;
    }
    anz_.push_back(c);
  }
  std::sort(anz_.begin(), anz_.end());
  return bad;
}

void GomorySeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  if (!begun_) begin(ctx);
  begun_ = false;
  const MipProblem& p = ctx.p;
  DualSimplex& lp = ctx.lp;
  const Index n = lp.num_cols(), m = lp.num_rows();
  const SparseMatrix& R = lp.scaled_row_matrix();  // entry * row_unscale(row): the model's coefficient, exactly
  const double* x = ctx.x;
  const size_t out_size0 = out.size();
  const std::vector<std::pair<double, Index>>& cand = cand_;

  coef_.assign(n, 0.0);
  mark_.assign(n, 0);
  alpha_.assign(n + m, 0.0);
  anz_.clear();
  // Rows with more than twice the pool's density limit in nonbasic structurals give cuts the pool
  // rejects (cancellation through the logicals is rare): skip them before the second pass
  // (neos-960392: ~40% of the rows have 50k+ of 58k columns).
  const Index max_struct = ctx.max_nnz > 0 ? 2 * ctx.max_nnz : n + 1;
  // Tableau entries below 1e-11 are left out of the row. That is not a relaxation: the GMI term
  // g_j y_j >= 0 of a left-out y_j is missing from the >= cut, and a nonbasic logical of a row with a
  // huge side (neos-4413714-turia: rhs 9e8) or a one-sided row has an (almost) unbounded y_j. The node
  // tableau c-MIR cuts had the same drop and cut off turia's optimum (cuts/mir.cpp). So they are kept
  // (their tiny g_j leave in clean_cut with their bounds); MILP_GOMORY_KEEP_TINY=0: the old drop. Server
  // core A/B (4 seeds): 0.987 [0.951, 1.021], solved 210 -> 215 of 252.
  static const double kZero = [] {
    const char* v = std::getenv("MILP_GOMORY_KEEP_TINY");
    return v && std::atoi(v) == 0 ? 1e-11 : 0.0;
  }();
  // Once rows come out too dense, the basis inverse usually is (dense cut rows in the basis). After a call
  // whose rows gave no cut and were partly too dense, the next call skips the rest of its candidates after
  // dense_stop rows in a row that were too dense. Each costs a pass over the rows its B^{-1} row touches and
  // a full pass over the tableau row (neos-4413714-turia from round 5: all 500 rows of 190k columns too
  // dense, 0.5 s per round for nothing; fast0507 likewise). Not in a call after one with cuts: the most
  // fractional rows can be dense while later ones give cuts (cmflsp50-24-8-8's first round: 80 cuts). Nor
  // before the call's work reaches 1e7 units (as the cut loop's separator backoff; ~10 ms): on small models
  // the rows are cheap and stopping only changes the cuts (rococoC10-001000 lost a late bound jump).
  // MILP_GOMORY_DENSE_STOP = k (default 20, 0: off).
  static const int dense_stop = [] {
    const char* v = std::getenv("MILP_GOMORY_DENSE_STOP");
    return v ? std::atoi(v) : 20;
  }();
  int dense_run = 0, dense_rows = 0;
  const bool may_stop = dense_stop > 0 && all_dense_;
  // MILP_CUT_ROWTOL (cut.hpp): the cut is derived for the model with the inexact model rows' sides widened by
  // t = kCutRowTol. GMI is a disjunctive cut: on the side x_B <= floor(beta) the row gives sum a_j y_j >= f0 and
  // the cut follows by dividing by f0, on the side x_B >= ceil(beta) sum -a_j y_j >= 1 - f0 and by 1 - f0. A
  // logical that may now deviate costs on each side:
  //  - an equation's (fixed, y in [-t, t], not in the cut): |a| t / f0, |a| t / (1 - f0);
  //  - an inequality's at its bound (continuous, y >= -t, g = max(a / f0, -a / (1 - f0))): with y < 0 the step
  //    g y >= a y / f0 (resp. -a y / (1 - f0)) fails by (g - a / f0) t = |a| t / (f0 (1 - f0)) on the first side
  //    when a < 0, on the second when a > 0 (g t / f0 resp. g t / (1 - f0), not g t: f0 = 0.1, a = (1, -1), the
  //    point y = (0.1 - t, -t) violates the cut by 11.1 t).
  // The cut is relaxed by the larger side's sum. Beta is a sum of products a_j b_j (b_j: the value y_j is
  // shifted by); its rounding error, up to 4 ulp of sum |a_j b_j| (T-0157's case 6858: data about 1e9, terms
  // about 5e7), moves it like a fixed logical. Logicals of cut rows need nothing: the cuts are valid themselves.
  // Integer logicals (an exact row at an integral bound) need nothing either.
  // MILP_CUT_ROWTOL=64 (counting only): the same relaxation with all parts, plus the cut rows' own carries (the
  // LP keeps them tight: a logical of a cut row may deviate by its row's carry, an inequality's term), into
  // Cut::tol instead of the side.
  const bool carry = cut_row_carry();
  const int rowtol = cut_row_tol();
  const bool track = rowtol != 0 || carry;
  const bool tol_terms = (rowtol & kRowTolGmi) != 0 || carry, round_term = (rowtol & kRowTolGmiRound) != 0 || carry;
  const Index m0 = ctx.num_problem_rows;
  // MILP_GMI_ROUND (derivation at the second pass).
  const bool gmi_round = gmi_round_on(), round_debug = gmi_round && gmi_round_debug();
  const bool frac_safe = cut_frac_safe_enabled();
  // MILP_GMI_REAGG (derivation at the top).
  const int reagg = gmi_reagg_mode();
  const bool reagg_debug = reagg != 0 && gmi_reagg_debug();
  if (gmi_round || reagg) coef_lo_.assign(n, 0.0), coef_abs_.assign(n, 0.0);
  if (reagg) {
    rv_.assign(n, 0.0), rlo_.assign(n, 0.0), racc_.assign(n, 0.0), hi_.assign(n, 0.0), lo_.assign(n, 0.0);
    labs_.assign(n, 0.0);
    gy_.assign(n, 0.0), rcnt_.assign(n, 0), rmark_.assign(n, 0), resid_.assign(n, 0);
    rcols_.clear();
  }
  // A column's status in the row being built: a residue's (MILP_GMI_REAGG) at its bound nearest to its LP value
  // (AtZero, a free nonbasic one, if it has none).
  auto status_of = [&](Index j) {
    if (reagg && j < n && resid_[j]) {
      const double l = lp.var_lower(j), u = lp.var_upper(j);
      if (!is_finite(l)) return is_finite(u) ? VarStatus::AtUpper : VarStatus::AtZero;
      if (!is_finite(u)) return VarStatus::AtLower;
      return x[j] - l <= u - x[j] ? VarStatus::AtLower : VarStatus::AtUpper;
    }
    return lp.status(j);
  };
  // MILP_GMI_REAGG: E_row of the cut just built (derivation at the top), with gy_ its coefficients and f0 its
  // fraction. own: the recomputed row's own errors (alpha_ holds it); else the LP's row in alpha_ against the
  // recomputed one. uncovered: the terms weighed at the LP value; dmax: the largest D_j.
  // The entry a_c the passes read for column c: 0 for one they leave out (basic, not a residue; tiny).
  auto row_entry = [&](Index c) {
    const double a = alpha_[c];
    return status_of(c) == VarStatus::Basic || std::abs(a) < kZero ? 0.0 : a;
  };
  auto row_error = [&](double f0, bool own, int& uncovered, double& dmax) {
    const double L = 1.0 / std::min(f0, 1.0 - f0);
    double fin = 0.0, rel = 0.0, heur = 0.0;
    long long cnt = 0;
    // Column c's term (a_c - alpha_c) x_c, a_c the entry the cut was built from: |a_c - alpha_c| <= dy, and beta
    // took the exact entry within dc (dc = dy but for a recomputed row's entries, whose low part rlo_ beta takes).
    auto term = [&](Index c, double dc, double dy) {
      if (dy == 0.0) return;
      ++cnt;
      dmax = std::max(dmax, dy);
      const double l = lp.var_lower(c), u = lp.var_upper(c);
      const bool in_row = row_entry(c) != 0.0;
      VarStatus st = in_row ? status_of(c) : lp.status(c);
      if (is_finite(l) && is_finite(u)) {
        // In the row: x_c = b + sign y, y in [0, u - l], and the term is e b + e' y (|e| <= dc, |e'| <= dy), or
        // e' x_c + (e - e') b with |e - e'| <= dy - dc (beta took the difference). Not in it: x_c anywhere in [l, u].
        const double mx = std::max(std::abs(l), std::abs(u));
        if (in_row) {
          const double b = std::abs(st == VarStatus::AtUpper ? u : l);
          fin += std::min(dc * b + dy * (u - l), dy * mx + (dy - dc) * b);
        } else {
          fin += dy * mx;
        }
        return;
      }
      if (st == VarStatus::Basic) st = !is_finite(l) ? (is_finite(u) ? VarStatus::AtUpper : VarStatus::AtZero) : VarStatus::AtLower;
      if (st == VarStatus::AtZero) {
        heur += L * dy * std::max(1.0, std::abs(x[c])), ++uncovered;
        return;
      }
      const double b = st == VarStatus::AtUpper ? u : l;
      fin += dc * std::abs(b);
      const double g = in_row ? gy_[c] : 0.0;
      if (g > 0.0) {
        rel = std::max(rel, L * dy / (g + L * dy));
      } else {
        heur += L * dy * std::max(1.0, std::abs(x[c] - b)), ++uncovered;
      }
    };
    for (Index c : rcols_) {
      const double d = std::abs(rlo_[c]) + racc_[c];  // |rv_ - alpha|
      if (own) {
        term(c, row_entry(c) != 0.0 ? racc_[c] : d, d);
      } else {
        const double dl = d + std::abs(row_entry(c) - rv_[c]);
        term(c, dl, dl);
      }
    }
    if (!own) {
      for (Index j : anz_)
        if (j < n && !rmark_[j] && row_entry(j) != 0.0) term(j, std::abs(row_entry(j)), std::abs(row_entry(j)));
    }
    const double u52 = std::ldexp(1.0, -52);
    return (L * fin + rel + heur) * (1.0 + static_cast<double>(cnt + 8) * u52);
  };
  std::vector<Index> nz;
  for (const auto& [score, jb] : cand) {
    if (may_stop && dense_run >= dense_stop && work_ >= 10000000) break;
    for (Index j : anz_) alpha_[j] = 0.0;
    anz_.clear();
    if (reagg) {
      for (Index c : rcols_) {
        hi_[c] = lo_[c] = labs_[c] = rv_[c] = rlo_[c] = racc_[c] = 0.0;
        rcnt_[c] = 0, rmark_[c] = 0, resid_[c] = 0;
      }
      rcols_.clear();
    }
    if (!lp.tableau_row(jb, alpha_, anz_)) continue;
    work_ += lp.tableau_row_work();
    long long extra = 0;     // MILP_GMI_REAGG: the recomputing pass's work
    bool recomputed = false;  // alpha_ and anz_ hold the recomputed row
    // MILP_GMI_REAGG=1: the row recomputed (its residues marked) before the passes, its work counted.
    if (reagg == 1) {
      extra = recompute(lp, jb, kZero);
      work_ += extra;
      const bool changed = differs(lp, kZero), given_up = install(lp);
      tally(1, changed, given_up, lp.tableau_row_work(), extra);
      recomputed = true;
    }
    bool frac_again = false;  // MILP_CUT_FRAC_SAFE: the cut is built again, its coefficients on the safe side
    // The cut of the row as read (MILP_GMI_REAGG=1: recomputed); MILP_GMI_REAGG=3 comes back here with the recomputed
    // row when the row as read was not accurate enough for its cut (below), MILP_CUT_FRAC_SAFE for the second build.
  build:
    const bool round = gmi_round || recomputed;  // MILP_GMI_ROUND's E (always for a recomputed row: E_row joins it)
    // First pass: beta and validity of the row (positions outside anz_ are zero).
    double beta = 0.0, amax = 0.0;
    double eq_tol = 0.0, beta_mag = 0.0;  // MILP_CUT_ROWTOL: sum |a| over inexact equations; sum |a_j b_j|
    // MILP_GMI_ROUND: beta's terms -a_j b_j summed again, error-free: their exact sum is bh + (the exact sum of the
    // errors that bl adds up); babs: the sum of those errors' magnitudes, bm their count.
    double bh = 0.0, bl = 0.0, babs = 0.0;
    long long bm = 0;
    auto beta_term = [&](double a, double b) {
      const double t = -a * b, s = bh + t, et = std::fma(-a, b, -t), es = two_sum_err(bh, t, s);
      bh = s, bl += et + es, babs += std::abs(et) + std::abs(es), ++bm;
    };
    // MILP_GMI_REAGG: a recomputed row's entry is rv_ + rlo_ (within racc_); beta takes the low part rlo_ too, so
    // what E_row covers of the bound's term is racc_'s.
    auto beta_lo = [&](Index j, double b) {
      if (!recomputed || j >= n || rlo_[j] == 0.0) return;
      beta -= rlo_[j] * b;
      beta_term(rlo_[j], b);  // round is on for a recomputed row
      if (track) beta_mag += std::abs(rlo_[j] * b);
    };
    bool ok = true;
    Index nstruct = 0;
    for (Index j : anz_) {
      const VarStatus st = status_of(j);
      if (st == VarStatus::Basic) continue;
      const double a = alpha_[j];
      if (std::abs(a) < kZero || a == 0.0) continue;  // numerically zero tableau entry
      amax = std::max(amax, std::abs(a));
      const double l = lp.var_lower(j), u = lp.var_upper(j);
      if (l == u) {
        beta -= a * l;
        if (round) beta_term(a, l);
        beta_lo(j, l);
        if (track) {
          beta_mag += std::abs(a * l);
          if (j >= n && j - n < m0 && !(int_row_[j - n] && l == std::round(l))) eq_tol += std::abs(a);
        }
        continue;
      }
      if (j < n && ++nstruct > max_struct) {
        ok = false;  // too dense
        break;
      }
      if (st == VarStatus::AtZero) {
        ok = false;  // free nonbasic variable
        break;
      }
      const double b = st == VarStatus::AtUpper ? u : l;
      if (!is_finite(b)) ok = false;
      beta -= a * b;
      if (round && ok) beta_term(a, b);
      if (track) beta_mag += std::abs(a * b);
      if (ok) beta_lo(j, b);
    }
    // The row as read, once (the second builds of MILP_GMI_REAGG=3 and MILP_CUT_FRAC_SAFE leave the count as it was).
    if ((reagg != 3 || !recomputed) && !frac_again) {
      dense_run = !ok && nstruct > max_struct ? dense_run + 1 : 0;
      dense_rows += !ok && nstruct > max_struct;
    }
    if (!ok || amax > 1e6) continue;
    // A recomputed row's beta is not checked: the LP's x has the error the LP's row had.
    if (!recomputed && std::abs(beta - x[jb]) > 1e-6 * (1.0 + std::abs(x[jb]))) continue;
    const double f0 = beta - std::floor(beta);
    if (f0 < 0.01 || f0 > 0.99) continue;

    // Second pass: GMI coefficients g_j for y_j, accumulated in x space.
    //   sum_j g_j y_j >= 1,  y_j = sign_j (x_j - bound_j).
    //
    // MILP_GMI_ROUND (T-0346): the side covers the cut's own rounding. The cut is computed in three steps:
    //  (1) beta = -sum_j alpha_j b_j over the nonbasic columns and logicals (b_j: the bound y_j is shifted by;
    //      fixed ones too), f0 = beta - floor(beta) (first pass);
    //  (2) g_j from alpha_j and f0 (the GMI function, below);
    //  (3) sum g_j y_j >= 1 taken to x space: rhs = 1 + sum_j (g_j sign_j) b_j in the row's order, and coef_k =
    //      the sum of g_j sign_j (structural j = k) and of -g_j sign_j a_ik (the logical j of row i, substituted;
    //      a_ik = R.value * row_unscale is the model's coefficient exactly, the row scale being a power of two).
    // Reference: the g_j as computed, taken as exact. Against it the three steps miss the valid cut by:
    //  - beta: with beta_e = -sum alpha_j b_j in exact arithmetic, f0_e its fraction and d = beta_e - beta, the
    //    derivation (on the side x_B <= floor(beta) the row gives sum a_j y_j >= f0_e, divided by f0; on the other
    //    sum -a_j y_j >= 1 - f0_e, divided by 1 - f0; the integer y_j split by f_j <= f0 as computed) gives
    //    sum g_j y_j >= min(f0_e / f0, (1 - f0_e) / (1 - f0)) = 1 - rho, rho = d / (1 - f0) if d > 0, else -d / f0.
    //    This is the error MILP_CUT_ROWTOL's bit 4 bounds a priori (4 ulp of sum |alpha_j b_j| / min(f0, 1 - f0)).
    //  - the side: rhs - RHS_e, with RHS_e = 1 + sum_j g_j sign_j b_j in exact arithmetic. With b_j about 1e9 its
    //    terms cancel (T-0344: two terms of 5.98e11, ulp 1.2e-4, summing to 0.64; the side came out 4.16e-5 too
    //    large and the cut passed 4e-8 inside the optimum after scaling, the bound rose by 2.4e-4).
    //  - the coefficients: with C_k the exact sum and d_k = C_k - coef_k, a point of the box [l_k, u_k] (the LP's
    //    bounds, those of the derivation) loses at most max(d_k l_k, d_k u_k) per column (T-0344: c5's terms g_5
    //    and -g_s cancel; a residue there times c5's 1.06e9 would cost as much as the side).
    // So sum coef_k x_k >= rhs - E holds wherever the exact cut holds in the box, with
    //    E = rho + (rhs - RHS_e) + sum_k max(d_k l_k, d_k u_k).
    // The terms are not bounded a priori: they are computed. Each product's error comes from an fma (TwoProduct),
    // each sum's from TwoSum. Beta and the side are summed again for this (a compiler may fuse the code's own
    // rhs += g * sign * bound), the coefficients' sums are the code's own (their products and sums are separate
    // statements, never fused). Left is the rounding of these error sums themselves, of second order (about
    // count u^2 sum |terms|): bounded from the errors' magnitudes and added, as is the rounding of E's own
    // assembly. So the cut is relaxed by about its actual error, not by an a priori bound (T-0344: bit 4's term
    // is 25 times the true error).
    // clean_cut (CutPool::add, the only way into the LP) adds 1e-10 to every cut's side after scaling max |a| into
    // [0.5, 1), at least 1e-10 max |a| in these units: its safety margin against the derivation's rounding. The
    // side is relaxed only when E exceeds half of that (max |a| over the columns clean_cut keeps, not globally
    // fixed). Cuts computed to about 1e-12 of their scale, the usual case on models without huge data, stay as
    // they were. The scaling to the final cut (a power of two) and the signs of the <= cut are exact.
    // Not covered: the rounding of the g_j themselves (a few ulp each, u |g_j| y_j with y_j the distance from
    // the bound, which does not grow with the bound's size); a coefficient's error on a column unbounded on the
    // side that matters (no side covers it; counted in the debug line); clean_cut's moves of globally fixed
    // columns to the side; the tableau row's own error (the LP's).
    double rhs = 1.0;  // of the >= cut in x space
    double ineq_neg = 0.0, ineq_pos = 0.0;  // MILP_CUT_ROWTOL: sum |a| over inexact inequalities' logicals by sign of a
    double carry_neg = 0.0, carry_pos = 0.0;  // MILP_CUT_ROWTOL=64: sum |a| carry over cut rows' logicals, by sign
    // MILP_GMI_ROUND: the side's terms again, error-free (rh, rl, rabs, rm as bh, bl, babs, bm above); cm: the
    // coefficients' terms.
    double rh = 1.0, rl = 0.0, rabs = 0.0;
    long long rm = 0, cm = 0;
    // v: the term; ev: its product's exact error (MILP_GMI_ROUND).
    auto add = [&](Index j, double v, double ev) {
      if (!mark_[j]) mark_[j] = 1, nz.push_back(j);
      const double c0 = coef_[j];
      coef_[j] += v;
      if (round) {
        const double es = two_sum_err(c0, v, coef_[j]);
        coef_lo_[j] += ev + es, coef_abs_[j] += std::abs(ev) + std::abs(es), ++cm;
      }
    };
    // MILP_CUT_FRAC_SAFE (cut_frac.hpp): what the cut can lose because g_j lie below the exact function's, by the LP's
    // ranges and with an integer logical's range also bounded by its row's activity over the LP's bounds. The smaller
    // total counts: a term that the second charges by its range and the first by its share is in a sum there, not in a
    // maximum, so many of them can make the second the larger one.
    GmiLoss frac_lp, frac_act;
    bool frac_lost = false;
    bool implied = false;  // a term's integrality is an implied integer's (implied_int_counts)
    // The range of y_j for the logical of row i. Read only where the LP's range leaves a charge that is not negligible
    // (below), and no more entries than the substitution of the same logical.
    auto logical_range = [&](Index i, double l, double u, bool at_upper) {
      LogicalReach reach(at_upper ? u : l, at_upper);
      const double us = lp.row_unscale(i);
      for (Index k = R.begin(i); k < R.end(i); ++k)
        reach.add(-R.value[k] * us, lp.var_lower(R.index[k]), lp.var_upper(R.index[k]));
      return std::min(u - l, reach.value());
    };
    for (Index j : anz_) {
      const VarStatus st = status_of(j);
      if (st == VarStatus::Basic) continue;
      const double a0 = alpha_[j];
      if (std::abs(a0) < kZero || a0 == 0.0) continue;
      const double l = lp.var_lower(j), u = lp.var_upper(j);
      if (l == u) continue;
      const bool at_upper = st == VarStatus::AtUpper;
      const double sign = at_upper ? -1.0 : 1.0;
      const double bound = at_upper ? u : l;
      const double a = sign * a0;  // coefficient of y_j
      bool integer;
      if (j < n) {
        // A residue (MILP_GMI_REAGG) is a continuous term: its column is basic, its value anywhere in its box.
        integer = !(reagg && resid_[j]) && (p.is_int[j] || (p.is_implied_int(j) && bound == std::round(bound)));
      } else {
        integer = int_row_[j - n] && near_int(bound, 1e-9);
      }
      implied |= integer && (j < n ? !p.is_int[j] : int_row_[j - n] == 2);
      double g;
      if (integer) {
        const double fj = a - std::floor(a);
        g = fj <= f0 ? fj / f0 : (1.0 - fj) / (1.0 - f0);
        if (frac_safe) {
          const double exact = gmi_coef(a, f0);
          if (frac_again) g = exact;
          if (exact > g * (1.0 + 0x1p-50)) {
            const double e = exact - g, share = e / exact, range = u - l;
            frac_lost |= share > kCutFracUlps;
            frac_lp.add(e, range, share);
            frac_act.add(e, j >= n && e * range > kCutFracUlps ? logical_range(j - n, l, u, at_upper) : range, share);
          }
          // The side of an integer logical, taken as the integer within 1e-9 of it.
          const double d = std::abs(bound - std::round(bound));
          if (d > 0.0) {
            const double moved = d * (std::abs(a) / std::min(f0, 1.0 - f0) + g);
            frac_lp.add(moved), frac_act.add(moved);
          }
        }
      } else {
        g = a > 0 ? a / f0 : -a / (1.0 - f0);
      }
      if (g == 0.0) continue;
      if (reagg && j < n) gy_[j] = g;
      if (track && !integer && j >= n && j - n < m0) (a < 0 ? ineq_neg : ineq_pos) += std::abs(a);
      if (carry && j >= n && j - n >= m0) {
        // An integral cut row at an integral side needs nothing while its carry is below 1.
        const double t = lp.row_carry(j - n);
        if (t > 0.0 && (!integer || t >= 1.0)) (a < 0 ? carry_neg : carry_pos) += std::abs(a) * t;
      }
      // g * y_j = g * sign * x_j - g * sign * bound.
      rhs += g * sign * bound;
      const double gx = g * sign;
      if (round) {
        const double t = gx * bound, s = rh + t, et = std::fma(gx, bound, -t), es = two_sum_err(rh, t, s);
        rh = s, rl += et + es, rabs += std::abs(et) + std::abs(es), ++rm;
      }
      if (j < n) {
        add(j, gx, 0.0);
      } else {
        // x_j = s_i = -a_i x.
        const Index i = j - n;
        const double us = lp.row_unscale(i);
        for (Index k = R.begin(i); k < R.end(i); ++k) {
          const double aik = R.value[k] * us, v = -gx * aik;
          add(R.index[k], v, round ? std::fma(-gx, aik, -v) : 0.0);
        }
      }
    }
    double frac_relax = 0.0;  // MILP_CUT_FRAC_SAFE: the side's move, taken last
    if (frac_safe) {
      double largest = 0.0;
      for (Index k : nz)
        if (p.col_lb[k] != p.col_ub[k]) largest = std::max(largest, std::abs(coef_[k]));
      const double loss = std::min(frac_lp.total(), frac_act.total());
      if (!(loss <= kCutFracShare * largest)) {
        if (!frac_again) {
          count_cut_frac(CutFracKind::Gomory, frac_lost);
          for (Index k : nz) {
            coef_[k] = 0.0, mark_[k] = 0;
            if (round) coef_lo_[k] = 0.0, coef_abs_[k] = 0.0;
            if (reagg) gy_[k] = 0.0;
          }
          nz.clear();
          frac_again = true;
          goto build;
        }
        frac_relax = loss;
      }
    }
    const double rhs_sum = rhs;  // MILP_GMI_ROUND: before MILP_CUT_ROWTOL's relaxation
    double carried = 0.0;
    if (rowtol) {
      const double f1 = 1.0 - f0;
      double relax = 0.0;
      if (tol_terms) {
        const double down = eq_tol / f0 + ineq_neg / (f0 * f1), up = eq_tol / f1 + ineq_pos / (f0 * f1);
        relax += kCutRowTol * std::max(down, up);
      }
      if (round_term) relax += 4.0 * std::ldexp(beta_mag, -52) / std::min(f0, f1);
      rhs -= relax;
    } else if (carry) {
      const double f1 = 1.0 - f0;
      const double down = kCutRowTol * (eq_tol / f0 + ineq_neg / (f0 * f1)) + carry_neg / (f0 * f1);
      const double up = kCutRowTol * (eq_tol / f1 + ineq_pos / (f0 * f1)) + carry_pos / (f0 * f1);
      carried = std::max(down, up) + 4.0 * std::ldexp(beta_mag, -52) / std::min(f0, f1);
    }
    bool drop = false;  // MILP_GMI_ROUND: E is not finite
    // For MILP_GMI_REAGG=3: MILP_GMI_ROUND's E (0 without it), T, and whether the side was relaxed by E.
    double E0 = 0.0, T0 = 0.0;
    bool relaxed = false;
    double Erow = 0.0, dmax = 0.0;  // MILP_GMI_REAGG: E_row; the largest D_j
    int uncovered_row = 0;
    if (recomputed) Erow = row_error(f0, true, uncovered_row, dmax);
    if (round) {
      // E = rho + (rhs - RHS_e) + sum_k max(d_k l_k, d_k u_k) (derivation above), each term with the bound on its
      // own computation's rounding.
      const double u52 = std::ldexp(1.0, -52), u53 = std::ldexp(1.0, -53);
      // rho from d = beta_e - beta: bh - beta (inexact only when the two sums differ much), plus bl (the errors'
      // sum, within (2 bm + 4) u of babs), plus f0's own rounding (beta - floor(beta) is exact but for beta in
      // (-1, 0): 2^-53 there).
      const double db = bh - beta, d = db + bl;
      const double ed =
          u52 * (std::abs(db) + std::abs(bl) + std::abs(d)) + static_cast<double>(2 * bm + 4) * u53 * babs + u53;
      const double f1 = 1.0 - f0;
      const double rho = std::max({0.0, (d + ed) / f1, (ed - d) / f0});
      // rhs - RHS_e, likewise.
      const double dr = rhs_sum - rh, side = dr - rl;
      const double eside =
          u52 * (std::abs(dr) + std::abs(rl) + std::abs(side)) + static_cast<double>(2 * rm + 4) * u53 * rabs;
      // The coefficients: d_k within coef_lo_ +- el (the rounding of coef_lo_'s own sum); max over the box and
      // over that interval at its corners.
      double cterm = 0.0, cabs = 0.0, maxabs = 0.0;
      int uncovered = 0;
      const double gc = static_cast<double>(2 * cm + 4) * u53;
      for (Index k : nz) {
        if (coef_[k] != 0.0 && p.col_lb[k] != p.col_ub[k]) maxabs = std::max(maxabs, std::abs(coef_[k]));
        const double lo = coef_lo_[k], el = gc * coef_abs_[k];
        if (lo == 0.0 && el == 0.0) continue;  // exact
        const double l = lp.var_lower(k), u = lp.var_upper(k);
        double worst = 0.0;
        bool open = false;
        for (const double dk : {lo - el, lo + el}) {
          const double b = dk > 0.0 ? u : l;
          if (dk == 0.0) continue;
          if (!is_finite(b)) {
            open = true;
            continue;
          }
          worst = std::max(worst, dk * b);
        }
        uncovered += open;
        cterm += worst, cabs += std::abs(worst);
      }
      double E = rho + (side + eside) + cterm +
                 static_cast<double>(nz.size() + 8) * u52 * (rho + std::abs(side) + eside + cabs);
      if (recomputed) E += Erow + u52 * (std::abs(E) + Erow);  // MILP_GMI_REAGG: E_row joins E
      const double T = 0.5e-10 * maxabs;
      const bool relax = std::isfinite(E) && E > T;
      drop = !std::isfinite(E);
      E0 = E, T0 = T, relaxed = relax;
      if (round_debug) {
        std::fprintf(stderr,
                     "GMI-ROUND: row of %d f0 %.17g: E %.6g = rho %.6g + side %.6g (+- %.3g) + coef %.6g; T %.6g; "
                     "%s; %d coefficients uncovered; rhs %a\n",
                     static_cast<int>(jb), f0, E, rho, side, eside, cterm, T,
                     drop ? "dropped" : relax ? "relaxed" : "kept", uncovered, rhs);
      }
      if (relax) rhs = std::nextafter(rhs - E, -kInf);  // rounded down: at least E below
    } else if (reagg == 3) {
      double maxabs = 0.0;
      for (Index k : nz)
        if (coef_[k] != 0.0 && p.col_lb[k] != p.col_ub[k]) maxabs = std::max(maxabs, std::abs(coef_[k]));
      T0 = 0.5e-10 * maxabs;
    }
    if (frac_relax > 0.0) rhs = std::nextafter(rhs - frac_relax, -kInf);
    // MILP_GMI_REAGG=3: does the cut of the row as read stay (derivation at the top)?
    bool keep = true;
    if (reagg == 3 && !recomputed && !drop) {
      extra = recompute(lp, jb, kZero);
      tally(1, 0, 0, lp.tableau_row_work(), extra);
      Erow = row_error(f0, false, uncovered_row, dmax);
      keep = Erow + (relaxed ? 0.0 : std::max(E0, 0.0)) <= T0;
    }
    if (reagg_debug) {
      std::fprintf(stderr, "GMI-REAGG: row of %d (%s) f0 %.17g: E_row %.6g (D_j up to %.3g, %d weighed at x), E %.6g%s, "
                   "T %.6g: %s\n",
                   static_cast<int>(jb), recomputed ? "recomputed" : "as read", f0, Erow, dmax, uncovered_row, E0,
                   relaxed ? " (relaxed)" : "", T0,
                   drop ? "dropped" : !keep ? "replaced" : recomputed ? "cut" : "stays");
    }
    Cut c;
    c.origin = "gomory";
    c.tol = carried;  // of the <= cut below (its side -rhs)
    for (Index k : nz) {
      c.idx.push_back(k);
      c.val.push_back(-coef_[k]);
      coef_[k] = 0.0, mark_[k] = 0;
      if (round) coef_lo_[k] = 0.0, coef_abs_[k] = 0.0;
      if (reagg) gy_[k] = 0.0;
    }
    nz.clear();
    c.rhs = -rhs;
    if (round_debug) {
      std::fprintf(stderr, "GMI-ROUND: cut <= %a\n", c.rhs);
      for (size_t q = 0; q < c.idx.size(); ++q)
        std::fprintf(stderr, "GMI-ROUND:   %d %a\n", static_cast<int>(c.idx[q]), c.val[q]);
    }
    if (drop) continue;
    if (!keep) {
      // MILP_GMI_REAGG=3: the cut of the recomputed row instead (its pass's work counted).
      work_ += extra;
      tally(0, 1, install(lp), 0, 0);
      recomputed = true;
      frac_again = false;
      goto build;
    }
    if (frac_again) {
      Cut cleaned = c;
      if (!clean_cut(cleaned, p.col_lb, p.col_ub, std::numeric_limits<Index>::max())) {
        count_cut_frac_refused(CutFracKind::Gomory);
        continue;
      }
    }
    if (implied) count_implied_int_gomory();
    out.push_back(std::move(c));
  }
  all_dense_ = out.size() == out_size0 && dense_rows > 0;
}

}  // namespace

std::unique_ptr<Separator> make_gomory_separator() { return std::make_unique<GomorySeparator>(); }

SepaCounts gmi_reagg_process_counts() {
  constexpr auto r = std::memory_order_relaxed;
  SepaCounts c;
  c.gmi_rows = g_reagg_rows.load(r), c.gmi_replaced = g_reagg_replaced.load(r), c.gmi_skipped = g_reagg_skipped.load(r);
  c.gmi_row_work = g_reagg_row_work.load(r), c.gmi_extra_work = g_reagg_extra_work.load(r);
  return c;
}

}  // namespace milp
