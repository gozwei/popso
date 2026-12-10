// Gomory mixed-integer cuts from simplex tableau rows.
//
// The tableau row of a basic integer variable x_B reads
//   x_B + sum_{j nonbasic} alpha_j x_j = 0      (over structurals and logicals).
// Nonbasic variables are shifted to their active bound (complemented at upper),
// y_j = x_j - l_j or y_j = u_j - x_j >= 0, giving x_B + sum a_j y_j = beta, from
// which the GMI cut sum g_j y_j >= 1 follows. Logicals s_i = -a_i x are then
// substituted back to obtain a cut over structural variables only.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "milp/cuts/cut.hpp"

namespace milp {

namespace {

class GomorySeparator : public Separator {
 public:
  const char* name() const override { return "gomory"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_; }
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
  if (gmi_round) coef_lo_.assign(n, 0.0), coef_abs_.assign(n, 0.0);
  std::vector<Index> nz;
  for (const auto& [score, jb] : cand) {
    if (may_stop && dense_run >= dense_stop && work_ >= 10000000) break;
    for (Index j : anz_) alpha_[j] = 0.0;
    anz_.clear();
    if (!lp.tableau_row(jb, alpha_, anz_)) continue;
    work_ += lp.tableau_row_work();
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
    bool ok = true;
    Index nstruct = 0;
    for (Index j : anz_) {
      if (lp.status(j) == VarStatus::Basic) continue;
      const double a = alpha_[j];
      if (std::abs(a) < kZero || a == 0.0) continue;  // numerically zero tableau entry
      amax = std::max(amax, std::abs(a));
      const VarStatus st = lp.status(j);
      const double l = lp.var_lower(j), u = lp.var_upper(j);
      if (l == u) {
        beta -= a * l;
        if (gmi_round) beta_term(a, l);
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
      if (gmi_round && ok) beta_term(a, b);
      if (track) beta_mag += std::abs(a * b);
    }
    dense_run = !ok && nstruct > max_struct ? dense_run + 1 : 0;
    dense_rows += !ok && nstruct > max_struct;
    if (!ok || amax > 1e6) continue;
    if (std::abs(beta - x[jb]) > 1e-6 * (1.0 + std::abs(x[jb]))) continue;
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
      if (gmi_round) {
        const double es = two_sum_err(c0, v, coef_[j]);
        coef_lo_[j] += ev + es, coef_abs_[j] += std::abs(ev) + std::abs(es), ++cm;
      }
    };
    for (Index j : anz_) {
      if (lp.status(j) == VarStatus::Basic) continue;
      const double a0 = alpha_[j];
      if (std::abs(a0) < kZero || a0 == 0.0) continue;
      const double l = lp.var_lower(j), u = lp.var_upper(j);
      if (l == u) continue;
      const bool at_upper = lp.status(j) == VarStatus::AtUpper;
      const double sign = at_upper ? -1.0 : 1.0;
      const double bound = at_upper ? u : l;
      const double a = sign * a0;  // coefficient of y_j
      bool integer;
      if (j < n) {
        integer = p.is_int[j] || (p.is_implied_int(j) && bound == std::round(bound));
      } else {
        integer = int_row_[j - n] && near_int(bound, 1e-9);
      }
      double g;
      if (integer) {
        const double fj = a - std::floor(a);
        g = fj <= f0 ? fj / f0 : (1.0 - fj) / (1.0 - f0);
      } else {
        g = a > 0 ? a / f0 : -a / (1.0 - f0);
      }
      if (g == 0.0) continue;
      if (track && !integer && j >= n && j - n < m0) (a < 0 ? ineq_neg : ineq_pos) += std::abs(a);
      if (carry && j >= n && j - n >= m0) {
        // An integral cut row at an integral side needs nothing while its carry is below 1.
        const double t = lp.row_carry(j - n);
        if (t > 0.0 && (!integer || t >= 1.0)) (a < 0 ? carry_neg : carry_pos) += std::abs(a) * t;
      }
      // g * y_j = g * sign * x_j - g * sign * bound.
      rhs += g * sign * bound;
      const double gx = g * sign;
      if (gmi_round) {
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
          add(R.index[k], v, gmi_round ? std::fma(-gx, aik, -v) : 0.0);
        }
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
    if (gmi_round) {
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
      const double E = rho + (side + eside) + cterm +
                       static_cast<double>(nz.size() + 8) * u52 * (rho + std::abs(side) + eside + cabs);
      const double T = 0.5e-10 * maxabs;
      const bool relax = std::isfinite(E) && E > T;
      drop = !std::isfinite(E);
      if (round_debug) {
        std::fprintf(stderr,
                     "GMI-ROUND: row of %d f0 %.17g: E %.6g = rho %.6g + side %.6g (+- %.3g) + coef %.6g; T %.6g; "
                     "%s; %d coefficients uncovered; rhs %a\n",
                     static_cast<int>(jb), f0, E, rho, side, eside, cterm, T,
                     drop ? "dropped" : relax ? "relaxed" : "kept", uncovered, rhs);
      }
      if (relax) rhs = std::nextafter(rhs - E, -kInf);  // rounded down: at least E below
    }
    Cut c;
    c.origin = "gomory";
    c.tol = carried;  // of the <= cut below (its side -rhs)
    for (Index k : nz) {
      c.idx.push_back(k);
      c.val.push_back(-coef_[k]);
      coef_[k] = 0.0, mark_[k] = 0;
      if (gmi_round) coef_lo_[k] = 0.0, coef_abs_[k] = 0.0;
    }
    nz.clear();
    c.rhs = -rhs;
    if (round_debug) {
      std::fprintf(stderr, "GMI-ROUND: cut <= %a\n", c.rhs);
      for (size_t q = 0; q < c.idx.size(); ++q)
        std::fprintf(stderr, "GMI-ROUND:   %d %a\n", static_cast<int>(c.idx[q]), c.val[q]);
    }
    if (!drop) out.push_back(std::move(c));
  }
  all_dense_ = out.size() == out_size0 && dense_rows > 0;
}

}  // namespace

std::unique_ptr<Separator> make_gomory_separator() { return std::make_unique<GomorySeparator>(); }

}  // namespace milp
