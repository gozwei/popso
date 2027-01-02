#include "milp/presolve/presolve.hpp"

#include "milp/core/interrupt.hpp"
#include "milp/core/step_stop.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/presolve/clique_merge.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/presolve/group_prop.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/presolve/lift_symmetry.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/near_rows.hpp"
#include "milp/presolve/parity_fix.hpp"
#include "milp/presolve/parity_infeas.hpp"
#include "milp/presolve/probing.hpp"
#include "milp/presolve/vi_agg.hpp"
#include "milp/presolve/vi_prop.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

constexpr double kBig = 1e12;        // bounds beyond this count as infinite in activities
constexpr double kMaxContBound = 1e9;  // never derive continuous bounds larger than this
constexpr double kRedundantTol = 1e-9;
constexpr double kCopyTol = 4e-9;  // copy_diff: four numbers (r_k, r_p, e_k, e_p), each up to 1e-9 off a common multiple
constexpr Index kMaxSubstRow = 1000;      // longest equation used for non-singleton substitution
constexpr Index kMaxSubstCol = 8;         // most rows of a substituted non-singleton column
constexpr long long kMaxSubstFill = 32;   // (row length - 1) * (column length - 1) limit
constexpr double kMaxImpliedRatio = 10.0;  // |a_ij| / |a_rj| limit for a bound of x_j implied by row r
constexpr Index kMaxSparsifyRow = 50;     // longest equation added to other rows by sparsify
constexpr double kMaxSparsifyScale = 1e3;  // largest |lambda| in r += lambda e
constexpr double kMaxSparsifyRange = 1e6;  // a row's coefficient range may not grow beyond this
constexpr double kDropTol = 1e-9;  // largest move of a row by a term left out (PresolveWork::dropped_term)
constexpr double kMaxFreePivotRange = 1e6;  // free_cols: a row's largest coefficient over the pivot's
constexpr double kLargeTerm = 0x1p34;  // half an ulp of such a term is above a row's 1e-6 (as in solver/answer_check.cpp)
// Work count of a presolve round (core/work.hpp) per nonzero, row and column of the input: its steps pass over
// the matrix several times.
constexpr long long kPresolveRoundWork = 10;
// PresolveOptions::vi_binary_early: what a row less is worth, and the most that its scan may cost. The two steps that
// follow have limits of 400 (clique_extension()) and 2000 (probing()) per nonzero, and a row that goes takes at least one
// nonzero with it; the cap is probing's.
constexpr long long kViEarlyRowWorth = 2400;
constexpr long long kViEarlyWorkCap = 500000000;

struct Entry {
  Index idx;
  double val;
};

inline bool small_bound(double v) { return std::abs(v) < kBig; }

// The rounding error of r = fl(s + t), exact (TwoSum). r has to be that sum: gcc builds do not contract (CMakeLists.txt),
// but clang on arm64 fuses a product and a sum written in one expression, and TwoSum is inexact for a fused s - a b
// where the sum cancels (PresolveOptions::side_record, step_residual).
inline double sum_err(double s, double t, double r) {
  const double bv = r - s;
  const double av = r - bv;
  return (s - av) + (t - bv);
}

// a b - fl(a b), exact (FMA).
inline double prod_res(double a, double b) { return std::fma(a, b, -(a * b)); }

std::atomic<long long> g_sparsify_parallel{0};  // Presolver::sparsify_parallel_total
std::atomic<long long> g_probe_carry_round{0};  // Presolver::probe_carry_round_total
std::atomic<long long> g_parcol_round{0};  // Presolver::parcol_round_total
std::atomic<long long> g_side_nearest_total{0};  // Presolver::side_nearest_total
std::atomic<long long> g_dual_bound_err{0};  // Presolver::dual_bound_err_total
std::atomic<long long> g_parallel_equation{0};  // Presolver::parallel_equation_total
std::atomic<long long> g_parallel_carry_out{0};  // Presolver::parallel_carry_out_total
std::atomic<long long> g_singleton_out{0};  // Presolver::singleton_out_total
std::atomic<long long> g_singleton_int{0};  // Presolver::singleton_int_total
std::atomic<long long> g_dominated_carry{0};  // Presolver::dominated_carry_total
std::atomic<long long> g_dominated_carry_round{0};  // Presolver::dominated_carry_round_total
std::atomic<long long> g_forcing_exact{0};  // Presolver::forcing_exact_total
std::atomic<long long> g_row_infeas_abs{0};  // Presolver::row_infeas_abs_total
std::atomic<long long> g_fixed_value_err{0};  // Presolver::fixed_value_err_total
std::atomic<long long> g_coef_err_range{0};  // Presolver::coef_err_range_total
std::atomic<long long> g_implied_margin{0};  // Presolver::implied_margin_total
std::atomic<long long> g_subst_exact{0};  // Presolver::subst_exact_total
std::atomic<long long> g_copy_diff{0};  // Presolver::copy_diff_total
std::atomic<long long> g_copy_diff_last{0};  // Presolver::copy_diff_last_total
std::mutex g_vi_mu;
ViCounts g_vi;  // Presolver::vi_total
void vi_add(ViCounts& to, const ViCounts& c) {
  to.merged += c.merged, to.rows += c.rows;
  to.merged_binary += c.merged_binary, to.rows_binary += c.rows_binary;
  to.fixed += c.fixed, to.bounds += c.bounds, to.by_objective += c.by_objective, to.conflicts += c.conflicts;
  to.early_runs += c.early_runs, to.early_scans += c.early_scans, to.early_empty += c.early_empty;
  to.early_merged += c.early_merged, to.early_rows += c.early_rows, to.early_entries += c.early_entries;
  to.early_rejected += c.early_rejected, to.early_work += c.early_work;
}
std::atomic<long long> g_subst_roundoff{0};  // Presolver::subst_roundoff_total
std::atomic<long long> g_cost_cancel_round{0};  // Presolver::cost_cancel_round_total
std::atomic<long long> g_free_pivots{0};  // Presolver::free_pivots_total
std::atomic<long long> g_free_pairs{0};  // Presolver::free_pairs_total
std::atomic<long long> g_coef_tight_round{0};  // Presolver::coef_tight_round_total
std::atomic<long long> g_exact_side_record{0};  // Presolver::exact_side_record_total
std::atomic<long long> g_clique_lost{0};  // Presolver::clique_lost_total

// How far the number that the input's author meant may lie from the double v (subst_exact; T-0750): half an ulp where v
// is taken as a rounded decimal, 0 where it is its own decimal, an integer up to 2^53 or a number of at most 40
// significant bits (0.25, 2^-30, 2^60). A decimal fraction passes as one of those once in 2^13.
double input_doubt(double v) {
  const double a = std::abs(v);
  if (a == 0.0 || !std::isfinite(a) || (a <= 0x1p53 && a == std::floor(a))) return 0.0;
  int e = 0;
  const double bits = std::ldexp(std::frexp(a, &e), 40);
  return bits == std::floor(bits) ? 0.0 : std::ldexp(1.0, e - 54);
}

// What a substitution leaves of a number s, s - a t / c, where that is data and not the round-off of an exact
// cancellation (subst_exact; T-0750); else 0. Computed from the numerator s c - a t, whose products are error-free: the
// factor a / c has a rounding that t magnifies to the level of what is left (c = 1 - 2^-53: 1 / c is 1 + 2^-52, and
// 1 / c - 1 twice the 2^-53 it should be). Four additions of numbers within 2 |s c| err by less than 2^-102 of it, which
// the first condition makes less than 2^-22 of the result. doubt: what the input's decimals may leave (input_doubt).
// *err: how far the result lies from s - a t / c (the additions' errors and the division's remainder, each exact; 0
// where nothing was rounded).
double cancelled_data(double s, double a, double c, double t, double doubt, double* err = nullptr) {
  const double p = s * c;
  const double q = a * t;
  const double mag = std::max(std::abs(p), std::abs(q));
  if (!(mag >= 0x1p-900 && mag <= 0x1p1000)) return 0.0;
  const double d = p - q;
  const double rp = prod_res(s, c), rq = prod_res(a, t), rd = sum_err(p, -q, d);
  const double lost = rp - rq;
  const double low = rd + lost;
  const double num = d + low;
  if (!(std::abs(num) > 0x1p-80 * mag)) return 0.0;
  const double v = num / c;
  if (!std::isfinite(v) || !(std::abs(v) > 4.0 * doubt)) return 0.0;
  if (err != nullptr) {
    *err = (std::abs(sum_err(rp, -rq, lost)) + std::abs(sum_err(rd, lost, low)) + std::abs(sum_err(d, low, num)) +
            std::abs(std::fma(-v, c, num))) /
           std::abs(c);
  }
  return v;
}

// s - a t / c of two rows that nearly agree (copy_diff; T-0851): the double nearest it and what that leaves out (exact -
// v). As cancelled_data, from the error-free numerator s c - a t, but a difference however small keeps its digits: the
// sum's three errors are exact themselves. Not known where the products leave the range in which they are error-free, or
// the numerator is below 2^-80 of them and not 0 (the errors' own sum would count).
struct CopyDifference {
  double v = 0.0, err = 0.0;
  bool known = true;
};
CopyDifference copy_difference(double s, double a, double c, double t) {
  const double p = s * c;
  const double q = a * t;
  if (p == 0.0 && q == 0.0 && s == 0.0 && t == 0.0) return {};
  const double mag = std::max(std::abs(p), std::abs(q));
  if (!(mag >= 0x1p-900 && mag <= 0x1p1000)) return {0.0, 0.0, false};
  const double d = p - q;
  const double rp = prod_res(s, c), rq = prod_res(a, t), rd = sum_err(p, -q, d);
  const double lost = rp - rq;
  const double low = rd + lost;
  const double num = d + low;
  const double rest = sum_err(d, low, num) + (sum_err(rd, lost, low) + sum_err(rp, -rq, lost));
  if (num == 0.0 && rest == 0.0) return {};
  if (!(std::abs(num) > 0x1p-80 * mag)) return {0.0, 0.0, false};
  const double v = num / c;
  if (!std::isfinite(v) || std::abs(v) < 0x1p-900) return {0.0, 0.0, false};
  return {v, (std::fma(-v, c, num) + rest) / c, true};
}

// |v| as the input wrote it: the shortest decimal that reads as v, digits times 10^exp, the lowest digit first (empty: 0).
struct Written {
  std::vector<int> digits;
  int exp = 0;
};
Written written(double v) {
  Written w;
  if (v == 0.0) return w;
  char buf[40];
  int places = 14;
  do {
    std::snprintf(buf, sizeof buf, "%.*e", places, std::abs(v));
  } while (std::strtod(buf, nullptr) != std::abs(v) && ++places <= 16);
  const char* p = buf;
  for (; *p != 'e'; ++p) {
    if (*p >= '0' && *p <= '9') w.digits.insert(w.digits.begin(), *p - '0');  // the point may be a comma
  }
  w.exp = std::atoi(p + 1) - static_cast<int>(w.digits.size()) + 1;
  return w;
}

// The sign of s - a t / c with the four numbers as written, where s c and a t have the same sign (near copies): by the
// digits of the two products, so exact.
int written_difference(double s, double a, double c, double t) {
  auto product = [](const Written& x, const Written& y) {
    Written z;
    z.exp = x.exp + y.exp;
    z.digits.assign(x.digits.size() + y.digits.size(), 0);
    for (size_t i = 0; i < x.digits.size(); ++i) {
      int over = 0;
      for (size_t j = 0; j < y.digits.size(); ++j) {
        const int d = z.digits[i + j] + x.digits[i] * y.digits[j] + over;
        z.digits[i + j] = d % 10, over = d / 10;
      }
      if (!y.digits.empty()) z.digits[i + y.digits.size()] += over;
    }
    while (!z.digits.empty() && z.digits.back() == 0) z.digits.pop_back();
    return z;
  };
  const Written p = product(written(s), written(c)), q = product(written(a), written(t));
  auto digit = [](const Written& w, int place) {
    const int k = place - w.exp;
    return k >= 0 && k < static_cast<int>(w.digits.size()) ? w.digits[static_cast<size_t>(k)] : 0;
  };
  const int low = std::min(p.exp, q.exp);
  const int high = std::max(p.exp + static_cast<int>(p.digits.size()), q.exp + static_cast<int>(q.digits.size()));
  for (int place = high; place-- > low;) {
    const int d = digit(p, place) - digit(q, place);
    if (d != 0) return (d > 0) == (s > 0.0) ? 1 : -1;
  }
  return 0;
}

}  // namespace

long long Presolver::sparsify_parallel_total() { return g_sparsify_parallel.load(std::memory_order_relaxed); }
long long Presolver::probe_carry_round_total() { return g_probe_carry_round.load(std::memory_order_relaxed); }
long long Presolver::parcol_round_total() { return g_parcol_round.load(std::memory_order_relaxed); }
long long Presolver::side_nearest_total() { return g_side_nearest_total.load(std::memory_order_relaxed); }
long long Presolver::dual_bound_err_total() { return g_dual_bound_err.load(std::memory_order_relaxed); }
long long Presolver::parallel_equation_total() { return g_parallel_equation.load(std::memory_order_relaxed); }
long long Presolver::parallel_carry_out_total() { return g_parallel_carry_out.load(std::memory_order_relaxed); }
long long Presolver::singleton_out_total() { return g_singleton_out.load(std::memory_order_relaxed); }
long long Presolver::singleton_int_total() { return g_singleton_int.load(std::memory_order_relaxed); }
long long Presolver::dominated_carry_total() { return g_dominated_carry.load(std::memory_order_relaxed); }
long long Presolver::dominated_carry_round_total() { return g_dominated_carry_round.load(std::memory_order_relaxed); }
long long Presolver::forcing_exact_total() { return g_forcing_exact.load(std::memory_order_relaxed); }
long long Presolver::row_infeas_abs_total() { return g_row_infeas_abs.load(std::memory_order_relaxed); }
long long Presolver::fixed_value_err_total() { return g_fixed_value_err.load(std::memory_order_relaxed); }
long long Presolver::coef_err_range_total() { return g_coef_err_range.load(std::memory_order_relaxed); }
long long Presolver::implied_margin_total() { return g_implied_margin.load(std::memory_order_relaxed); }
long long Presolver::subst_exact_total() { return g_subst_exact.load(std::memory_order_relaxed); }
long long Presolver::copy_diff_total() { return g_copy_diff.load(std::memory_order_relaxed); }
long long Presolver::copy_diff_last_total() { return g_copy_diff_last.load(std::memory_order_relaxed); }
ViCounts Presolver::vi_total() {
  const std::lock_guard<std::mutex> lk(g_vi_mu);
  return g_vi;
}
long long Presolver::subst_roundoff_total() { return g_subst_roundoff.load(std::memory_order_relaxed); }
long long Presolver::cost_cancel_round_total() { return g_cost_cancel_round.load(std::memory_order_relaxed); }
long long Presolver::free_pivots_total() { return g_free_pivots.load(std::memory_order_relaxed); }
long long Presolver::free_pairs_total() { return g_free_pairs.load(std::memory_order_relaxed); }
long long Presolver::coef_tight_round_total() { return g_coef_tight_round.load(std::memory_order_relaxed); }
long long Presolver::exact_side_record_total() { return g_exact_side_record.load(std::memory_order_relaxed); }
long long Presolver::clique_lost_total() { return g_clique_lost.load(std::memory_order_relaxed); }

// TwoSum of s, fl(a b) and a fused r is inexact where the sum cancels: r is then the product's rounding itself. So: the
// rounding of x = fl(s - fl(a b)) (the named p and x are not fused), and the distance x - r, which is exact (the two
// are neighbours, or x = 0). Not fused, r = x.
double step_residual(double s, double a, double b, double r) {
  const double p = a * b;
  const double x = s - p;
  return (x - r) + (sum_err(s, -p, x) - prod_res(a, b));
}

// v - w is exact where the two are within a factor 2 (Sterbenz), else rounded at the level of the record's own sums.
double nearest_side(double s, double a, double b, double& rec) {
  const double p = a * b;
  const double v = s - p;
  const double w = std::fma(-a, b, s);
  if (w != v) rec += v - w;
  return w;
}

// Presolver::agg_round_total: the bounds agg_round loosened, every presolve of the process (T-0549).
static std::atomic<long long> g_agg_round_total{0};
long long Presolver::agg_round_total() { return g_agg_round_total.load(std::memory_order_relaxed); }
// Presolver::agg_round_vs1_total: the sides MILP_AGG_ROUND=2 formed otherwise than =1, every presolve (T-0584).
static std::atomic<long long> g_agg_round_vs1_total{0};
long long Presolver::agg_round_vs1_total() { return g_agg_round_vs1_total.load(std::memory_order_relaxed); }
static std::atomic<long long> g_agg_round_exact_runs{0};
long long Presolver::agg_round_exact_runs() { return g_agg_round_exact_runs.load(std::memory_order_relaxed); }

// Presolver::agg_pivot_bound_total: the decisions agg_pivot_bound made otherwise than the limit, every presolve of the
// process (T-0556).
static std::atomic<long long> g_agg_pivot_bound_total{0};
long long Presolver::agg_pivot_bound_total() { return g_agg_pivot_bound_total.load(std::memory_order_relaxed); }

// Working copy of the problem with row- and column-wise storage. Removed
// rows/columns are only flagged; their entries are purged lazily (compact()).
class PresolveWork {
 public:
  PresolveWork(const MipProblem& in, const PresolveOptions& opt, const Logger& log, Presolver& out)
      : opt_(opt), log_(log), out_(out), stats_(out.stats_), in_(in) {
    m_ = in.num_rows();
    n_ = in.num_cols();
    rows_.resize(m_);
    cols_.resize(n_);
    {
      // Exact sizes first: grown by push_back the lists end up with up to twice the room they need (16 bytes per
      // nonzero on each side: square47, 27M nonzeros, 0.9 GB exact).
      std::vector<Index> len(m_, 0);
      for (Index j = 0; j < n_; ++j) {
        Index cnt = 0;
        for (Index p = in.A.begin(j); p < in.A.end(j); ++p) {
          if (in.A.value[p] == 0.0) continue;
          ++cnt, ++len[in.A.index[p]];
        }
        cols_[j].reserve(static_cast<size_t>(cnt));
      }
      for (Index i = 0; i < m_; ++i) rows_[i].reserve(static_cast<size_t>(len[i]));
    }
    for (Index j = 0; j < n_; ++j) {
      for (Index p = in.A.begin(j); p < in.A.end(j); ++p) {
        if (in.A.value[p] == 0.0) continue;
        cols_[j].push_back({in.A.index[p], in.A.value[p]});
        rows_[in.A.index[p]].push_back({j, in.A.value[p]});
      }
    }
    row_alive_.assign(m_, 1);
    col_alive_.assign(n_, 1);
    merged_.assign(n_, 0);
    if (!opt_.keep_cols.empty()) {
      keep_col_.assign(n_, 0);
      for (Index j : opt_.keep_cols) {
        if (j >= 0 && j < n_) keep_col_[j] = 1;
      }
    }
    row_size_.resize(m_);
    col_size_.resize(n_);
    for (Index i = 0; i < m_; ++i) row_size_[i] = static_cast<Index>(rows_[i].size());
    for (Index j = 0; j < n_; ++j) col_size_[j] = static_cast<Index>(cols_[j].size());
    lb_ = in.col_lb;
    ub_ = in.col_ub;
    cost_ = in.cost;
    rlb_ = in.row_lb;
    rub_ = in.row_ub;
    carry_.assign(m_, 0.0);
    ftol_.assign(m_, 0.0);
    elb_.assign(m_, 0.0);
    eub_.assign(m_, 0.0);
    cmargin_lo_.assign(n_, 0.0);
    cmargin_up_.assign(n_, 0.0);
    if (opt_.dominated_carry && opt_.dominated_carry_round) {
      mround_ = true;
      mtol_.assign(m_, 0.0);
      cround_lo_.assign(n_, 0.0);
      cround_up_.assign(n_, 0.0);
    }
    lwide_.assign(n_, std::numeric_limits<double>::quiet_NaN());
    uwide_.assign(n_, std::numeric_limits<double>::quiet_NaN());
    lraw_.assign(n_, 0.0);
    uraw_.assign(n_, 0.0);
    // subst_exact keeps the record too: it reads only whether a row is still exact, and aggregate() its own switch.
    if ((opt_.agg_round && opt_.agg_round_exact) || opt_.subst_exact) {
      track_ = true;
      if (opt_.agg_round && opt_.agg_round_exact) g_agg_round_exact_runs.fetch_add(1, std::memory_order_relaxed);
      src_lo_.resize(n_);
      src_up_.resize(n_);
      for (Index j = 0; j < n_; ++j) {
        src_lo_[j] = {lb_[j], kSrcInput};
        src_up_[j] = {ub_[j], kSrcInput};
      }
      rsl_ = rlb_;
      rsu_ = rub_;
      rst_.assign(m_, 0);
    }
    if (opt_.subst_exact) {
      row_doubt_.assign(m_, 0.0);
      for (Index i = 0; i < m_; ++i) {
        for (const Entry& e : rows_[i]) row_doubt_[i] = std::max(row_doubt_[i], input_doubt(e.val));
      }
      cost_doubt_.resize(n_);
      for (Index j = 0; j < n_; ++j) cost_doubt_[j] = input_doubt(cost_[j]);
    }
    free_pairs_ = (opt_.free_cols & 2) != 0 && opt_.parallel_cols && !opt_.cost_cancel_round;
    if ((opt_.cost_cancel_round && opt_.cost_cancel) || free_pairs_) {
      cost_err_.resize(n_);
      for (Index j = 0; j < n_; ++j) cost_err_[j] = input_doubt(cost_[j]);
      coef_rounded_.assign(m_, 0);
    }
    if (opt_.fixed_side_exact) fixed_.resize(static_cast<size_t>(m_));
    if (opt_.subst_roundoff) {
      cround_.resize(static_cast<size_t>(m_));
      sround_.assign(static_cast<size_t>(m_), SideRound{});
    }
    if (opt_.subst_roundoff && opt_.exact_side_record) {
      xside_.resize(static_cast<size_t>(m_));
      xdoubt_.assign(static_cast<size_t>(m_), opt_.exact_side_keep ? 0.0 : kInf);
      for (Index i = 0; opt_.exact_side_keep && i < m_; ++i) {
        for (const Entry& e : rows_[i]) xdoubt_[i] = std::max(xdoubt_[i], input_doubt(e.val));
      }
      for (Index i = 0; i < m_; ++i) xside_stamp(i);  // the input's rows: exact, their sides too
    }
    if (opt_.coef_err_range) {
      crange_ = true;
      chg_lo_.resize(static_cast<size_t>(m_));
      chg_up_.resize(static_cast<size_t>(m_));
      cgen_.assign(static_cast<size_t>(n_), 0);
      cpos_.assign(static_cast<size_t>(n_), -1);
    }
    if (opt_.fixed_value_err) {
      verr_ = true;
      verr_lo_.resize(static_cast<size_t>(n_));
      verr_up_.resize(static_cast<size_t>(n_));
      for (Index j = 0; j < n_; ++j) {
        verr_lo_[j] = ValErr{lb_[j], lb_[j], 0.0};
        verr_up_[j] = ValErr{ub_[j], ub_[j], 0.0};
      }
    }
    is_int_ = in.is_int;
    offset_ = in.offset;
    display_sense_ = in.display_sense;
  }

  PresolveStatus run() {
    for (Index j = 0; j < n_; ++j) {
      if (is_int_[j]) {
        lb_[j] = std::ceil(lb_[j] - 1e-6);
        ub_[j] = std::floor(ub_[j] + 1e-6);
      }
      if (lb_[j] > ub_[j]) return PresolveStatus::Infeasible;
    }
    for (Index i = 0; i < m_; ++i) {
      if (rlb_[i] > rub_[i]) return PresolveStatus::Infeasible;
    }
    if (opt_.magnitude_guard) mag_line_ = magnitude_line();
    if (opt_.magnitude_guard && opt_.dual_fixing && opt_.dual_eq > 0) cost_line_ = objective_line();
    debug_init();
    if (opt_.copy_diff || opt_.copy_diff_last) {
      Timer t;
      copy_differences();
      step_time_[6] += t.elapsed();
      debug_check("copy differences");
    }
    if (opt_.parity_fix) parity_fixings();
    if (opt_.near_rows && status_ == PresolveStatus::Reduced) near_row_bounds();
    // vi_agg: on the rows as given, before the other steps rewrite them, and again in the rounds.
    long long since_vi_agg = 0;
    if (opt_.vi_agg > 0 && status_ == PresolveStatus::Reduced) {
      Timer t;
      vi_aggregation();
      step_time_[15] += t.elapsed();
      debug_check("variable bounds over cliques");
    }
    long long since_vi_prop = 0;
    bool early_pending = opt_.vi_binary_early && opt_.vi_agg < 2;
    // MILP_PROBE_MORE = K (default 0: off): up to K probing passes while a pass is useful, each with at most twice
    // the work of the pass before, all within twice the first pass's limit (probing(): probe_more_). Bounds found
    // by probing feed the next pass (istanbul-no-cutoff: bounds of continuous columns travel one row per pass; 3
    // passes: root bound 110.9, 12 passes: 138.0, the solve 58 -> 31 s on one thread). The passes after the
    // default number go on only while a pass gains at least MILP_PROBE_MORE_FRAC (0.05) of the best pass so far
    // (neos-1122047: passes 8 to 16 changed about 100 of 57000 rows each, 0.1 s a pass plus the rounds between),
    // and the work limits halve up to the default number of passes as they do without the switch.
    static const int probe_more = [] { const char* v = std::getenv("MILP_PROBE_MORE"); return v ? std::atoi(v) : 0; }();
    probe_more_ = opt_.probing && probe_more > 1;
    const int max_passes = opt_.probing ? std::max({1, opt_.probing_passes, probe_more_ ? probe_more : 0}) : 0;
    bool probe_pending = max_passes > 0;  // another probing pass is due
    keep_binaries_ = probe_pending && opt_.probing_keep_binaries;
    defer_fill_ = probe_pending;
    int clique_runs = 0;
    long long since_clique = 0;
    long long since_group = 0;
    int clique_coef_runs = 0;
    long long since_clique_coef = 0;
    // Sparsify whenever the other reductions are exhausted and something changed since its last run, at most
    // kSparsifyRuns times; up to 10 more rounds after a run that changed something (also beyond max_rounds).
    constexpr int kSparsifyRuns = 3;
    long long since_sparsify = 0;
    int sparsify_until = 0;
    int nested_until = 0;  // MILP_PRESOLVE_NESTED_COEF bit 4: the rounds after the deferred row removal
    // Asked before each of the steps after a round's list.
    const auto late = [&] { return opt_.deadline >= 2 && halted(); };
    for (int round = 0;
         round < opt_.max_rounds + 10 * std::max(1, max_passes) + 10 * kSparsifyRuns + (nested_defer_ ? 11 : 0) &&
         status_ == PresolveStatus::Reduced;
         ++round) {
      if (round >= opt_.max_rounds && !probe_pending && round >= sparsify_until && round >= nested_until) break;
      if (halted()) break;  // the reductions so far are valid
      ++stats_.rounds;
      // Work count (core/work.hpp): a round's passes over the input's size (probing adds its own below).
      work::add(kPresolveRoundWork *
                (static_cast<long long>(stats_.nnz_before) + stats_.rows_before + stats_.cols_before));
      compact();
      long long ch = 0;
      // Each step is timed (verbosity 3 prints the totals).
      int step_no = 0;
      auto step = [&](int k, bool on, auto&& f) {
        ++step_no;
        if (!on || status_ != PresolveStatus::Reduced || halted()) return;
        Timer t;
        if (k > 0) ch += fix_rounding_columns();
        ch += f();
        step_time_[k] += t.elapsed();
        if (!dbg_x_.empty()) {
          debug_check(("round " + std::to_string(round + 1) + " step " + std::to_string(step_no)).c_str());
        }
      };
      step(0, true, [&] { return column_pass(); });
      step(1, true, [&] { return row_pass(true); });
      step(2, opt_.bound_tightening, [&] { return propagate(); });
      step(0, true, [&] { return column_pass(); });
      step(3, opt_.coef_tightening, [&] { return coef_tightening(); });
      step(3, opt_.coef_tightening && cont_round_, [&] { return cont_rounding(); });
      step(3, opt_.coef_tightening && nested_coef_, [&] { return nested_coef_tightening(); });
      step(3, opt_.coef_tightening && cover_round_, [&] { return cover_rounding(); });
      step(3, opt_.int_divisors, [&] { return int_divisors(); });
      step(3, opt_.unit_rows, [&] { return unit_rows(); });
      step(4, opt_.dual_fixing, [&] { return dual_fixing(); });
      step(13, opt_.dual_aggregation, [&] { return dual_aggregate(); });
      step(13, opt_.dual_fixing && opt_.dual_eq > 0, [&] { return dual_equations(); });
      step(5, opt_.dominated_cols, [&] { return dominated_cols(); });
      step(6, opt_.parallel_rows, [&] { return parallel_rows(); });
      step(7, opt_.parallel_cols, [&] { return parallel_cols(); });
      step(8, opt_.aggregation, [&] { return aggregate(); });
      step(9, opt_.substitution, [&] { return substitute_equations(); });
      log_.log(3, "Presolve round %d: %lld changes\n", round + 1, ch);
      if (halted()) break;
      since_clique += ch;
      since_sparsify += ch;
      since_group += ch;
      since_clique_coef += ch;
      since_vi_agg += ch;
      since_vi_prop += ch;
      const bool last = round + 1 >= opt_.max_rounds;
      if ((ch == 0 || last) && clique_coef_ && opt_.coef_tightening && status_ == PresolveStatus::Reduced && clique_coef_runs < 3 &&
          (clique_coef_runs == 0 || since_clique_coef > 0)) {
        // The set-packing step once the cheap reductions are exhausted: in every round it changed rows before
        // the column reductions had used them (co-100: rounds 2 and 3 made 6100 and 6200 changes instead of 13500
        // and 14200, the presolved model 2010 x 39827 instead of 1796 x 32473).
        ++clique_coef_runs;
        since_clique_coef = 0;
        compact();
        Timer tq;
        ch = clique_coef_tightening();
        step_time_[3] += tq.elapsed();
        debug_check("clique coefficients");
        since_sparsify += ch;
        since_clique += ch;
        since_group += ch;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && opt_.sparsify && stats_.sparsify_runs < kSparsifyRuns &&
          (stats_.sparsify_runs == 0 || since_sparsify > 0) && status_ == PresolveStatus::Reduced) {
        // Before the clique extension and probing: probing on the sparser rows finds more (app1-1: 1.2% -> 9.4% of
        // the root gap closed, 5.5% when sparsify runs after probing). The rounds after it remove the singleton and
        // doubleton rows it creates.
        since_sparsify = 0;
        compact();
        Timer ts;
        ch = sparsify();
        step_time_[12] += ts.elapsed();
        debug_check("sparsify");
        if (ch > 0) {
          sparsify_until = round + 11;
          continue;
        }
      }
      if (late()) break;
      if ((ch == 0 || last) && opt_.vi_agg > 0 && status_ == PresolveStatus::Reduced && since_vi_agg > 0 &&
          stats_.vi_agg_runs < 4) {
        // Before the clique extension and probing: both work on fewer rows, and a merged row shows probing the bounds of
        // all its binaries at once.
        since_vi_agg = 0;
        compact();
        Timer tv;
        ch = vi_aggregation();
        step_time_[15] += tv.elapsed();
        debug_check("variable bounds over cliques");
        since_sparsify += ch;
        since_clique += ch;
        since_group += ch;
        since_vi_prop += ch;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && opt_.group_prop && status_ == PresolveStatus::Reduced && stats_.group_runs < 3 &&
          (stats_.group_runs == 0 || since_group > 0)) {
        // One-of group propagation once the cheap reductions are exhausted, before the clique extension and
        // probing (its fixings shrink both), and again after rounds that changed something.
        ++stats_.group_runs;
        since_group = 0;
        compact();
        Timer tg;
        ch = group_prop();
        step_time_[14] += tg.elapsed();
        debug_check("one-of groups");
        since_sparsify += ch;
        since_clique += ch;
        since_vi_agg += ch;
        since_vi_prop += ch;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && opt_.vi_prop > 0 && status_ == PresolveStatus::Reduced && stats_.vi_prop_runs < 4 &&
          (stats_.vi_prop_runs == 0 || since_vi_prop > 0)) {
        // As the one-of groups: its fixings serve the clique extension and probing. Its conflicts go where probing's go:
        // they seed the probing, and lengthen the clique rows with probing_cliques alone (momentum1: 98255 of them left
        // the extension no work for its dominated rows, 12859 rows and 86413 nonzeros for 10531 and 49337).
        since_vi_prop = 0;
        compact();
        Timer tv;
        long long pairs = 0;
        ch = vi_propagation(&pairs);
        step_time_[16] += tv.elapsed();
        debug_check("propagation with variable implications");
        since_sparsify += ch;
        since_clique += opt_.probing_cliques ? ch + pairs : ch;
        since_group += ch;
        since_vi_agg += ch + pairs;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && early_pending && status_ == PresolveStatus::Reduced) {
        // Once, on what the cheap reductions left: the clique extension and probing work on fewer rows. since_vi_agg is
        // left alone: level 1 has no use for these rows.
        early_pending = false;
        compact();
        Timer tv;
        ch = vi_early_merge();
        step_time_[15] += tv.elapsed();
        debug_check("binary bounds over cliques");
        since_sparsify += ch;
        since_clique += ch;
        since_group += ch;
        since_vi_prop += ch;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && opt_.clique_extension && status_ == PresolveStatus::Reduced && clique_runs < 4 &&
          (clique_runs == 0 || since_clique > 0) && (stats_.probing_passes <= 1 || opt_.probing_cliques)) {
        // Clique extension whenever the other reductions are exhausted (and something changed since its last run):
        // its fixings and dominated rows feed further rounds. Before probing and after its first pass, not after the
        // later ones (the few changes they cause would rerun it each time: cod105 after the root restart 4 runs,
        // 1.2 s, for 0.5 s of probing).
        ++clique_runs;
        since_clique = 0;
        compact();
        Timer tc;
        ch = clique_extension();
        step_time_[11] += tc.elapsed();
        debug_check("clique extension");
        since_sparsify += ch;
        if (ch > 0 && !last) continue;
      }
      if (late()) break;
      if ((ch == 0 || last) && probe_pending && status_ == PresolveStatus::Reduced) {
        // Probing once the cheap reductions are (nearly) exhausted, then a few more rounds; again while a pass
        // fixes, substitutes or lifts something, with half the previous work limit and at most the work the
        // previous pass used (puriri: pass 2 would use 2.5x the work of pass 1).
        const int pass = ++stats_.probing_passes;
        keep_binaries_ = false;
        defer_fill_ = false;
        compact();
        Timer tp;
        long long useful = 0;
        ch = probing(opt_.probing_effort * std::ldexp(1.0, 1 - (probe_more_ ? std::min(pass, std::max(1, opt_.probing_passes)) : pass)),
                     &useful);
        // Substitutions deferred until now (binaries, fill-in): at least one more round.
        if (deferred_ > 0 && status_ == PresolveStatus::Reduced) ch += 1, deferred_ = 0;
        step_time_[10] += tp.elapsed();
        debug_check("probing");
        probe_pending = pass < max_passes && useful > 0;
        if (probe_more_) {
          static const double frac = [] { const char* v = std::getenv("MILP_PROBE_MORE_FRAC"); return v ? std::atof(v) : 0.05; }();
          probe_best_useful_ = std::max(probe_best_useful_, useful);
          if (probe_work_total_ >= 2 * first_probe_limit_) probe_pending = false;
          if (pass >= opt_.probing_passes && static_cast<double>(useful) < frac * static_cast<double>(probe_best_useful_)) probe_pending = false;
        }
        // With new conflicts in its graph (opt-in) the clique extension runs again.
        if (opt_.probing_cliques) since_clique += new_conflicts_;
        log_.log(3, "Presolve probing pass %d: %lld changes (%lld fixings / equivalences / liftings), work %lld / %lld, %.3fs\n",
                 pass, ch, useful, last_probe_work_, last_probe_limit_, tp.elapsed());
        since_sparsify += ch;
      }
      if (late()) break;
      if ((ch == 0 || last) && nested_defer_ && !probe_pending && status_ == PresolveStatus::Reduced) {
        // MILP_PRESOLVE_NESTED_COEF bit 4: the rows found to follow from another row go only now, after the last
        // probing pass and the clique extension, each checked again; then up to 10 more rounds (their columns may
        // go). Removed during the loop they were the raw material of probing's liftings and the dominated columns
        // (30n20b8: presolved 486 x 4198 -> 484 x 4203) and of the clique extension (nursesched-sprint02: 352 -> 45
        // rows extended, 3192 x 10180 -> 3217 x 10206). From here on the step removes such rows at once.
        nested_defer_ = false;
        compact();
        Timer tn;
        const long long removed0 = stats_.nested_rows;
        nested_flush_ = true;
        const long long nch = nested_coef_tightening();
        nested_flush_ = false;
        stats_.nested_late += stats_.nested_rows - removed0;
        step_time_[3] += tn.elapsed();
        debug_check("nested rows");
        log_.log(3, "Presolve nested rows: %lld marked, %lld removed after probing, work %lld / %lld, %.3fs\n",
                 nested_marked_, stats_.nested_rows - removed0, nested_work_, nested_limit_, tn.elapsed());
        if (nch > 0) {
          ch += nch;
          since_sparsify += nch;
          nested_until = round + 11;
          continue;
        }
      }
      // Resume mode of the dominated columns: a slice that stopped at its limit leaves columns for the next round
      // (a slice or, once the step has stopped, the default pass).
      if (ch == 0 && !(opt_.dominated_resume && opt_.dominated_cols && domcol_cursor_ > 0)) break;
    }
    if (log_.verbosity() >= 3) {
      static const char* names[] = {"columns", "rows", "propagate", "coef", "dual", "dominated", "parallel_rows",
                                    "parallel_cols", "aggregate", "substitute", "probing", "cliqueext", "sparsify",
                                    "dualagg", "groups", "vi_agg", "vi_prop"};
      std::string line = "Presolve step times:";
      const int steps = opt_.vi_agg > 0 || opt_.vi_prop > 0 || opt_.vi_binary_early ? 17 : 15;
      for (int k = 0; k < steps; ++k) line += " " + std::string(names[k]) + " " + std::to_string(step_time_[k]).substr(0, 5);
      log_.log(3, "%s\n", line.c_str());
      log_.log(3, "Presolve substitutions: %lld aggregations, %lld substitutions, %lld entries touched, %lld rounding "
               "records read; %lld rows indexed (MILP_SUBST_INDEX=%d)\n", stats_.aggregations, stats_.substitutions,
               stats_.subst_touched, stats_.subst_records, stats_.subst_indexed, opt_.subst_index);
    }
    if (opt_.deadline) {
      stats_.stopped = status_ == PresolveStatus::Reduced && halted();
      if (stats_.stopped) {
        log_.log(1, "Presolve stopped at the solve's limit in round %d, %s; %lld aggregations and %lld substitutions so far "
                 "are kept (MILP_PRESOLVE_DEADLINE)\n", stats_.rounds,
                 stats_.stopped_step == 1   ? "while aggregating doubleton equations"
                 : stats_.stopped_step == 2 ? "while substituting equations"
                 : stats_.stopped_step == 3 ? "in the clique extension"
                 : stats_.stopped_step == 4 ? "while probing"
                 : stats_.stopped_step >= 5 ? "while making rows equations (MILP_PRESOLVE_DUAL_EQ)"
                 : stats_.rounds == 0       ? "before the first one"
                                            : "between two steps",
                 stats_.aggregations, stats_.substitutions);
      }
      log_.log(3, "Presolve aggregations and substitutions: work %lld (MILP_PRESOLVE_DEADLINE)\n", stats_.loop_work);
    }
    if (status_ == PresolveStatus::Reduced) column_pass();
    if (status_ == PresolveStatus::Reduced) row_pass(false);
    if (status_ == PresolveStatus::Reduced) column_pass();
    debug_check("the final passes");
    if (status_ != PresolveStatus::Reduced) return status_;
    build();
    return status_;
  }

 private:
  // Sub-MIP presolves stop early (PresolveOptions::stop / time_limit), all of them on an interrupt and, with
  // PresolveOptions::deadline, at the thread's deadline and work stop.
  bool halted() const {
    return interrupted() || (opt_.stop && opt_.stop->load(std::memory_order_relaxed)) ||
           (opt_.time_limit < kInf && run_timer_.elapsed() > opt_.time_limit) ||
           (opt_.deadline && (work::stop_reached() || deadline_passed()));
  }

  // PresolveOptions::deadline, for the loops of aggregate() (step 1) and substitute_equations() (step 2): true if the loop
  // is to end here, before it has changed anything for its next equation. Each pass of these loops is one whole
  // reduction: the bounds moved onto the kept columns, the column substituted in the objective and in every live row, its
  // step on the postsolve stack, the equation removed or turned into an inequality. Between two passes the problem is a
  // presolved one with its postsolve, the same that the loop leaves where the equations after this one do not qualify, and
  // the next step or the final passes may follow. The clock is read once per equation that the loop looks at (about 30 ns,
  // against 0.3 ms for a reduction on canche).
  // The work of the loops comes to the thread's count only here, once it has reached the stop.
  bool loop_halted(int step) {
    if (!opt_.deadline) return false;
    const long long left = work::stop_left();
    if (left >= 0 && loop_work_ >= left) work::add(loop_work_), loop_work_ = 0;
    if (!halted()) return false;
    stats_.stopped_step = step;
    return true;
  }

  // ... and the work of substitute(j, .., terms, ..), from the entries that it walks: for each live row of column j its
  // list once for each term and for x_j in get_coef() and set_coef(), and once more in row_keeps_coef(), and the list of
  // each term's column (set_coef()). The lists hold the dead entries until the next compact(). These are plain scans of
  // arrays, 4 to 7 entries a ns on canche: a quarter of a unit each, so that the count comes before the clock.
  void count_substitute(Index j, const std::vector<Entry>& terms) {
    if (!opt_.deadline) return;
    long long cols = 0, w = 0;
    for (const Entry& t : terms) cols += static_cast<long long>(cols_[t.idx].size());
    const long long walks = 3 * static_cast<long long>(terms.size()) + 2;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx]) w += walks * static_cast<long long>(row_len(x.idx)) + cols;
    }
    loop_work_ += w / 4;
    stats_.loop_work += w / 4;
  }

  // ---- structural helpers -------------------------------------------------

  void compact() {
    fix_rounding_columns();
    for (Index i = 0; i < m_; ++i) {
      auto& r = rows_[i];
      if (!row_alive_[i]) {
        r.clear();
        r.shrink_to_fit();
        continue;
      }
      r.erase(std::remove_if(r.begin(), r.end(), [&](const Entry& e) { return !col_alive_[e.idx]; }), r.end());
    }
    for (Index j = 0; j < n_; ++j) {
      auto& c = cols_[j];
      if (!col_alive_[j]) {
        c.clear();
        c.shrink_to_fit();
        continue;
      }
      c.erase(std::remove_if(c.begin(), c.end(), [&](const Entry& e) { return !row_alive_[e.idx]; }), c.end());
    }
  }

  void remove_row(Index i) {
    row_alive_[i] = 0;
    ++stats_.removed_rows;
    for (const Entry& e : rows_[i]) {
      if (col_alive_[e.idx]) --col_size_[e.idx];
    }
  }

  // Carries into row i the rounding of a change of its sides by d: the product and the sum are each exact to half an
  // ulp of the larger of |d| and the side (T-0116).
  // Returns what it added.
  double carry_round(Index i, double d) {
    double s = std::abs(d);
    if (std::isfinite(rlb_[i])) s = std::max(s, std::abs(rlb_[i]));
    if (std::isfinite(rub_[i])) s = std::max(s, std::abs(rub_[i]));
    const double c = 2.0 * std::numeric_limits<double>::epsilon() * s;
    carry_[i] += c;
    return c;
  }

  // Row i's sides about to move by tl and tu (rlb_[i] + tl, rub_[i] + tu), whose exact values are tl + dtl and
  // tu + dtu: the sums' rounding and dtl / dtu into elb_ / eub_ (exact).
  void side_move(Index i, double tl, double dtl, double tu, double dtu) {
    if (std::isfinite(rlb_[i])) elb_[i] += sum_err(rlb_[i], tl, rlb_[i] + tl) + dtl;
    if (std::isfinite(rub_[i])) eub_[i] += sum_err(rub_[i], tu, rub_[i] + tu) + dtu;
  }
  void side_move(Index i, double t, double dt) { side_move(i, t, dt, t, dt); }
  // The range of the term d x_c over x_c's bounds; false for an unbounded column (or d = 0).
  bool term_range(double d, Index c, double& lo, double& hi) const {
    if (d == 0.0 || !std::isfinite(lb_[c]) || !std::isfinite(ub_[c])) return false;
    lo = std::min(d * lb_[c], d * ub_[c]);
    hi = std::max(d * lb_[c], d * ub_[c]);
    return true;
  }
  // Row i's stored coefficients leave out the term d x_c of the exact rows it stands for (a stored coefficient's
  // rounding, or a coefficient dropped): read in them, the exact sides move by -d x_c, by at most its range over
  // x_c's bounds into elb_ / eub_ (round-off at 6.8e7 moved #9077's row by 2e-7). An unbounded column is not
  // tracked.
  void side_drop(Index i, double d, Index c) {
    double lo = 0.0, hi = 0.0;
    if (!term_range(d, c, lo, hi)) return;
    if (std::isfinite(rlb_[i])) elb_[i] -= hi;
    if (std::isfinite(rub_[i])) eub_[i] -= lo;
    if (crange_) {
      if (std::isfinite(rlb_[i])) chg_lo_[i].terms.push_back({c, cgen_[c], d, hi});
      if (std::isfinite(rub_[i])) chg_up_[i].terms.push_back({c, cgen_[c], d, lo});
    }
  }

  // ---- left-out terms at the size they can still have (coef_err_range; T-0772) ----
  //
  // side_drop() takes the term d x_c over x_c's bounds of that moment, and the record keeps that when the bounds close:
  // 7.1e-16 x with x >= -2^28 stays 1.9e-7 after x is fixed at -698.6, where it is 5e-13. Each side therefore has the
  // list of the terms in its record, and a step that reads the record has them taken again first (charges_retake). The
  // record is linear in them, so a row multiplied into another one takes its list along by the same factor, and a
  // column that is substituted out hands its term on to the columns that stand for it (charges_substitute). Every bound
  // of x_c that presolve holds is one that the point it looks for meets, so the present range is as good a bound on
  // d x_c as the first one was; what is taken only ever gets smaller.

  // In a lower side's list w is at least d x_c, in an upper side's at most. gen is cgen_[c] at the time: x_c has been
  // another variable since where the two differ (shifted, rescaled, merged), and the term stays as it was taken.
  struct Charge {
    Index c;
    uint32_t gen;
    double d, w;
  };
  // A side's record holds -(the sum of the w) + spare (a lower side's; an upper side's - spare). spare >= 0: by how
  // much the terms that stand for a substituted column came to more than its own bounds had made of it. The list's sum
  // is a bound by itself, the record the better of the two: the list gains nothing until it has come down by the spare.
  // out >= 0: how far the stored side has moved out to the exact one with such terms in its record (side_back).
  struct Charges {
    std::vector<Charge> terms;
    double spare = 0.0, out = 0.0;
    void clear() { terms.clear(), spare = out = 0.0; }
  };
  // By how much a list's sum comes down (up, if negative): the w that go less the ones that come, the signs turned for
  // an upper side.
  struct Gain {
    double by = 0.0, size = 0.0;
    int n = 0;
    void add(double x) { by += x, size += std::abs(x), ++n; }
    // At least the rounding of that sum, of the products in it and of its sum with numbers of size s. A record that
    // gives back 1e4 for a term that is 1e-16 now is known to 1e-12, not to 1e-16.
    double rounding(double s) const { return (n + 4) * std::numeric_limits<double>::epsilon() * (size + s); }
  };
  Charges& charges(Index i, bool lower) { return lower ? chg_lo_[i] : chg_up_[i]; }
  // One record (or the reading of one for a bound) that the switch has made smaller.
  void count_coef_err() {
    ++stats_.coef_err_range;
    g_coef_err_range.fetch_add(1, std::memory_order_relaxed);
  }
  // The list of row i's lower (upper) side has come down by `gain`: the record does, by what is above the spare.
  void charges_gain(Index i, bool lower, const Gain& gain) {
    if (gain.by == 0.0) return;
    double& rec = lower ? elb_[i] : eub_[i];
    double& spare = charges(i, lower).spare;
    const double moves = gain.by - spare - gain.rounding(spare + std::abs(rec));
    spare = std::max(0.0, -moves);
    if (!(moves > 0.0)) return;
    const double before = rec;
    rec += lower ? moves : -moves;
    count_coef_err();
    if (log_.verbosity() >= 4) {
      log_.log(4, "  row %d %s: rounding %g -> %g, its left-out terms at the present bounds (MILP_COEF_ERR_RANGE)\n", i,
               lower ? "lower" : "upper", before, rec);
    }
  }
  // Takes the terms of row i's records at their columns' present bounds, one term per column (two of one column add up
  // first). A column that is gone has the bounds it left with: its term is taken for the last time.
  void charges_retake(Index i) {
    if (!crange_) return;
    for (const bool lower : {true, false}) {
      std::vector<Charge>& list = charges(i, lower).terms;
      if (!std::isfinite(lower ? rlb_[i] : rub_[i])) charges(i, lower).clear();  // the side went, its record with it
      if (list.empty()) continue;
      size_t n = 0;
      for (size_t t = 0; t < list.size(); ++t) {
        const Charge x = list[t];
        if (x.gen != cgen_[x.c]) continue;
        Index& at = cpos_[x.c];
        if (at >= 0) {
          list[at].d += x.d;
          list[at].w += x.w;
        } else {
          at = static_cast<Index>(n);
          list[n++] = x;
        }
      }
      list.resize(n);
      Gain gain;
      n = 0;
      for (Charge x : list) {
        cpos_[x.c] = -1;
        const double w = term_most(x.d, x.c, x.w, lower);
        if (w != x.w) gain.add(lower ? x.w : -x.w), gain.add(lower ? -w : w);
        x.w = w;
        if (col_alive_[x.c]) list[n++] = x;
      }
      list.resize(n);
      charges_gain(i, lower, gain);
      side_back(i, lower);
      if (n == 0) charges(i, lower).clear();
    }
  }
  // Row i's lower (upper) side has just moved out by `by` to the exact one (widen_fixed_side, parallel_rows).
  void side_went_out(Index i, bool lower, double by) {
    if (crange_ && !charges(i, lower).terms.empty()) charges(i, lower).out += by;
  }
  // A side that moved out by a record whose terms have come down since lies that much outside the exact one, where the
  // search's point may miss the row: 12582917 (1 - y) / 62914585 put in for x, times 2^24, left 0.18 out of y's row while
  // y had its range of 2^32, and the side stayed 0.18 out with y fixed. It goes back to the exact side, rounded outward,
  // by at most what it had moved out; an equation and a side that would reach the other one stay.
  void side_back(Index i, bool lower) {
    Charges& c = charges(i, lower);
    double& side = lower ? rlb_[i] : rub_[i];
    double& rec = lower ? elb_[i] : eub_[i];
    const double in = std::min(lower ? rec : -rec, c.out);
    if (!(in > 1e-12 * std::max(1.0, std::abs(side))) || rlb_[i] == rub_[i] || integral_row(i)) return;
    const double by = lower ? in : -in;
    double t = side + by;
    const double left = sum_err(side, by, t);
    if (lower ? left < 0.0 : left > 0.0) t = std::nextafter(t, lower ? -kInf : kInf);
    if (lower ? t >= rub_[i] : t <= rlb_[i]) return;
    if (log_.verbosity() >= 4) {
      log_.log(4, "  exact side: row %d %s %.17g -> %.17g, back in (rounding %g; MILP_COEF_ERR_RANGE)\n", i,
               lower ? "lower" : "upper", side, t, rec);
    }
    rec = rebase(side, rec, t);
    xside_moved(i, lower ? t : rlb_[i], lower ? rub_[i] : t);
    side = t;
    c.out -= in;
  }
  // Row i's lower (upper) side as far in as side_back() may still put it. A step that reads a side outward (a bound, an
  // infeasible row) takes the stored one; one that needs the row to hold there (a dual bound, a dominated column, a
  // redundant side) takes this one: x <= 0.99999992 from the side as it lay, and x >= 1 once it was back in.
  double inner_side(Index i, bool lower) {
    const double s = lower ? rlb_[i] : rub_[i], out = crange_ ? charges(i, lower).out : 0.0;
    if (out == 0.0) return s;
    return lower ? std::nextafter(s + out, kInf) : std::nextafter(s - out, -kInf);
  }
  // Row i's coefficients have been made to fit its sides as they are stored (a coefficient step, a lift): they stay.
  void sides_stay(Index i) {
    if (crange_) charges(i, true).out = charges(i, false).out = 0.0;
  }
  // The most (lower side; the upper side: the least) that d x_c can be over x_c's present bounds, at most (least) w.
  double term_most(double d, Index c, double w, bool lower) const {
    const double p = d != 0.0 ? d * lb_[c] : 0.0, q = d != 0.0 ? d * ub_[c] : 0.0;
    return lower ? std::min(w, std::max(p, q)) : std::max(w, std::min(p, q));
  }
  // A term d x_j held at w, with x_j at v.
  static void term_at(Gain& gain, bool lower, double d, double w, double v) {
    if (d != 0.0) gain.add(lower ? w : -w), gain.add(lower ? -(d * v) : d * v);
  }
  // By how much the list of row i's lower (upper) side comes down with x_j at v.
  void charge_gain_at(Gain& gain, Index i, bool lower, Index j, double v) {
    for (const Charge& x : charges(i, lower).terms) {
      if (x.c == j && x.gen == cgen_[j]) term_at(gain, lower, x.d, x.w, v);
    }
  }
  // Row i's exact lower (upper) side less the stored one as a bound reads it, where the list comes down by `gain` (or
  // up: a value outside the column's present bounds). The record stays.
  double side_err_less(Index i, bool lower, const Gain& gain) {
    const double e = side_err(i, lower);
    if (gain.by == 0.0) return e;
    const double spare = charges(i, lower).spare, round = gain.rounding(spare + std::abs(e));
    const double moves = gain.by > 0.0 ? std::max(0.0, gain.by - spare - round) : gain.by - round;
    if (moves > 0.0) count_coef_err();
    return e + (lower ? moves : -moves);
  }
  // The same where x_j is v: the bound v of x_j that the side gives has x_j's own term at v. Without the switch,
  // side_err().
  double side_err_at(Index i, bool lower, Index j, double v) {
    if (!crange_) return side_err(i, lower);
    Gain gain;
    charge_gain_at(gain, i, lower, j, v);
    return side_err_less(i, lower, gain);
  }
  // singleton_carry: by how much the bound v of x_j made of row i's lower (upper) side moves out for that side's
  // rounding, in the row's units. Less than 0 where the side had moved out for a term that is smaller with x_j at v.
  double side_gives(Index i, bool lower, Index j, double v) {
    if (!std::isfinite(lower ? rlb_[i] : rub_[i])) return 0.0;
    const double e = side_err_at(i, lower, j, v);
    return std::max(crange_ ? 0.0 - charges(i, lower).out : 0.0, lower ? -e : e);  // (a NaN decides nothing)
  }
  // Row r's records have just taken m times row e's (m < 0: the lower one e's upper one).
  void charges_add(Index r, double m, Index e) {
    if (!crange_) return;
    for (const bool lower : {true, false}) {
      if (std::isfinite(lower ? rlb_[r] : rub_[r])) charges_join(charges(r, lower), m, charges(e, lower == (m > 0.0)));
    }
  }
  static void charges_join(Charges& to, double m, const Charges& from) {
    for (const Charge& x : from.terms) to.terms.push_back({x.c, x.gen, m * x.d, m * x.w});
    to.spare += std::abs(m) * from.spare;
    to.out += std::abs(m) * from.out;
  }
  // x_j = (rhs + e - sum a_k x_k) / coef with e in [el, eu] is about to leave row r, whose stored coefficients take the
  // terms: what the records hold for x_j's left-out term d x_j goes over to d / coef (rhs + e) and -d a_k / coef x_k,
  // where those have a bound. x_j's own bounds are never better than they are now: d = 3.7e-9, what f = -3.2 left out
  // of a row, times x2 in [-1.2, 32] is 1.2e-7, where x2 = (1792 + 0.09375 x0) / 2.1e7 is 8.2e-5 once x0 is fixed.
  void charges_substitute(Index r, Index j, double rhs, double coef, double el, double eu,
                          const std::vector<Entry>& terms) {
    if (!crange_) return;
    for (const bool lower : {true, false}) {
      std::vector<Charge>& list = charges(r, lower).terms;
      double d = 0.0, w = 0.0;
      const auto own = [&](const Charge& x) { return x.c == j && x.gen == cgen_[j]; };
      for (const Charge& x : list) {
        if (own(x)) d += x.d, w += x.w;
      }
      if (d == 0.0) continue;
      const double p = d / coef, s = lower ? 1.0 : -1.0;
      const auto most = [&](const Entry& t) { return term_most(-p * t.val, t.idx, s * kInf, lower); };
      Gain gain;
      gain.add(s * w);
      gain.add(-s * (p * rhs));
      gain.add(-s * (lower ? std::max(p * el, p * eu) : std::min(p * el, p * eu)));
      for (const Entry& t : terms) gain.add(-s * most(t));
      if (!std::isfinite(gain.by)) continue;  // it stays at x_j's bounds
      list.erase(std::remove_if(list.begin(), list.end(), own), list.end());
      for (const Entry& t : terms) list.push_back({t.idx, cgen_[t.idx], -p * t.val, most(t)});
      charges_gain(r, lower, gain);
    }
  }
  // Row i and its records have been multiplied by f > 0.
  void charges_scale(Index i, double f) {
    if (!crange_) return;
    for (const bool lower : {true, false}) {
      Charges& c = charges(i, lower);
      for (Charge& x : c.terms) x.d *= f, x.w *= f;
      c.spare *= f, c.out *= f;
    }
  }
  // Row i's lower (upper) record has been set anew, or its terms stay as they were taken.
  void charges_clear(Index i, bool lower) {
    if (crange_) charges(i, lower).clear();
  }
  void charges_clear(Index i) { charges_clear(i, true), charges_clear(i, false); }
  // A step is about to make column k another variable: its terms are taken for the last time.
  void charges_leave(Index k) {
    if (!xside_.empty()) {  // (exact_side_record: the rows' exact sides were those of the old variable)
      for (const Entry& e : cols_[k]) xside_[e.idx].ok = false, xdoubt_[e.idx] = kInf;
    }
    if (!crange_) return;
    for (const Entry& e : cols_[k]) {
      if (row_alive_[e.idx]) charges_retake(e.idx);
    }
    ++cgen_[k];
  }
  // The same for sides moving by -fl(a v), exactly -a v.
  void side_sub(Index i, double a, double v) { side_move(i, -(a * v), -prod_res(a, v)); }
  // The rounding s - a b - r of the stored value r of s - a b, which may be fused (side_record, whose count goes into
  // `corrected`; off, the product's rounding counts twice where a fused r is all that is left of the difference).
  double step_err(double s, double a, double b, double r, long long& corrected) const {
    const double e = sum_err(s, -(a * b), r) - prod_res(a, b);
    if (!(opt_.side_record & 2)) return e;
    const double v = step_residual(s, a, b, r);
    corrected += v != e;
    return v;
  }
  // A coefficient step's side b (the row in <= form) about to move by -fl(d ub_j) (a > 0) or fl(d lb_j): the rounding.
  double coef_step_err(double b, double a, double d, Index j) const {
    if (a > 0) return step_err(b, d, ub_[j], b - d * ub_[j], stats_.record_coef);
    return step_err(b, -d, lb_[j], b + d * lb_[j], stats_.record_coef);
  }
  // The step d of a coefficient tightening that takes |a| = absa down to `gap` (0 < gap < absa): the largest one with
  // absa - d >= gap (coef_tight_round; off: absa - gap to the nearest, whose coefficient may be up to ulp(absa) / 2
  // below the gap). The test is exact: a gap of absa / 2 or more makes absa - gap exact, a smaller one gives d >= absa / 2
  // and with it an exact absa - d (Sterbenz). The nearest d is at most half an ulp too large, so one ulp less will do.
  double coef_step(double absa, double gap) {
    double d = absa - gap;
    if (!opt_.coef_tight_round || absa - d >= gap) return d;
    while (absa - d < gap) d = std::nextafter(d, 0.0);
    ++stats_.coef_tight_round;
    g_coef_tight_round.fetch_add(1, std::memory_order_relaxed);
    return d;
  }

  // The tolerance of an infeasibility verdict on row i, in its units: feas_tol plus what the steps carried into it.
  double row_tol(Index i) const { return opt_.feas_tol + carry_[i]; }

  // A side s with recorded rounding e read at t: s + e - t (TwoSum for s - t; the last sum, of two numbers that
  // nearly cancel, rounds at the level of the result).
  static double rebase(double s, double e, double t) {
    const double d = s - t;
    return (d + e) + sum_err(s, -t, d);
  }

  // side_exact (PresolveOptions; T-0385): equation i, about to be multiplied into other rows (a substitution or
  // aggregation from it, b its side; sparsify adding it), gets the side nearest its exact side: b + the middle of its
  // recorded rounding [elb_, eub_], rounded once. A substitution x_j = (b - terms) / coef puts -f b into each other row
  // r of x_j (f = a_rj / coef), the stored side and postsolve both read b: a point on the exact equation (b + e) is
  // f e off row r's stored side, a point of the reduced model maps back onto b. When b is the rounding of a large
  // difference (a magnitude shift at 2e9: e = 1.57e-7, the side about 1e3) f e is beyond the search's 1e-6 for f above
  // 6, and the reduced model cuts off points that meet the original rows; moving row r's side to its exact side
  // instead lets the reduced optimum map back f e beyond row r (the row read from b, the side from b + e). With b
  // nearest b + e both read the same exact equation, up to half an ulp of b and the width of [elb_, eub_]. The sum
  // of the side and its recorded rounding does not change (rebase), so singleton_carry and parallel_cross read the
  // same exact sides; carry_ (tolerances) stays. A row of integer columns with integral coefficients keeps its side
  // (its integer reading: gcd, integral pivots), and so does the equation of an integer pivot (the caller: b / coef
  // integral keeps x_j integral in postsolve). Returns whether the side moved.
  bool exact_equation(Index i, double& b) {
    charges_retake(i);
    if (!opt_.side_exact || rlb_[i] != b || rub_[i] != b || !std::isfinite(b)) return false;
    const double el = elb_[i], eu = eub_[i];
    if (!std::isfinite(el) || !std::isfinite(eu)) return false;
    const double t = b + (0.5 * el + 0.5 * eu);
    if (t == b) return false;
    if (integral_row(i)) return false;
    if (log_.verbosity() >= 4) {
      log_.log(4, "  exact side: row %d %.17g -> %.17g (rounding [%g, %g])\n", i, b, t, el, eu);
    }
    elb_[i] = rebase(b, el, t);
    eub_[i] = rebase(b, eu, t);
    xside_moved(i, t, t);
    rlb_[i] = rub_[i] = t;
    b = t;
    ++stats_.side_exact;
    return true;
  }

  // Whether row i is a row of integer columns with integral coefficients (its integer reading keeps its sides).
  bool integral_row(Index i) const {
    return std::all_of(rows_[i].begin(), rows_[i].end(), [&](const Entry& e) {
      return !col_alive_[e.idx] || (is_int_[e.idx] && e.val == std::round(e.val));
    });
  }

  // fix_side_exact (PresolveOptions; T-0412): a fixing has just moved row i's sides (fix_col). A side left tighter
  // than its exact side (elb_ < 0, eub_ > 0) by more than 1e-12 of its magnitude carries the rounding of a larger
  // magnitude that the fixing cancelled: the side moves out to the exact side, rounded outward (the stored side plus
  // its recorded rounding, which elb_ / eub_ bound from the safe side), and the recorded rounding is rebased (TwoSum),
  // so the sum of the two does not change. Inequality sides only (an equation would become a range; side_exact moves
  // equations), and rows of integer columns with integral coefficients keep their sides (their integer reading).
  // carry_ (tolerances) stays.
  void widen_fixed_side(Index i) {
    charges_retake(i);  // (after a fixing: the column's own term at its value)
    if (!opt_.fix_side_exact || rlb_[i] == rub_[i]) return;
    const bool lo = std::isfinite(rlb_[i]) && std::isfinite(elb_[i]) && elb_[i] < -1e-12 * std::max(1.0, std::abs(rlb_[i]));
    const bool up = std::isfinite(rub_[i]) && std::isfinite(eub_[i]) && eub_[i] > 1e-12 * std::max(1.0, std::abs(rub_[i]));
    if (!lo && !up) return;
    if (integral_row(i)) return;
    if (lo) {
      double t = rlb_[i] + elb_[i];
      if (sum_err(rlb_[i], elb_[i], t) < 0.0) t = std::nextafter(t, -kInf);  // at most the exact side
      if (log_.verbosity() >= 4) {
        log_.log(4, "  exact side: row %d lower %.17g -> %.17g (rounding %g)\n", i, rlb_[i], t, elb_[i]);
      }
      side_went_out(i, true, rlb_[i] - t);
      elb_[i] = rebase(rlb_[i], elb_[i], t);
      xside_moved(i, t, rub_[i]);
      rlb_[i] = t;
    }
    if (up) {
      double t = rub_[i] + eub_[i];
      if (sum_err(rub_[i], eub_[i], t) > 0.0) t = std::nextafter(t, kInf);  // at least the exact side
      if (log_.verbosity() >= 4) {
        log_.log(4, "  exact side: row %d upper %.17g -> %.17g (rounding %g)\n", i, rub_[i], t, eub_[i]);
      }
      side_went_out(i, false, t - rub_[i]);
      eub_[i] = rebase(rub_[i], eub_[i], t);
      xside_moved(i, rlb_[i], t);
      rub_[i] = t;
    }
    ++stats_.fix_side_exact;
  }

  // How far continuous column j's true value may lie beyond either of its bounds (the larger margin).
  double cmargin(Index j) const { return std::max(cmargin_lo_[j], cmargin_up_[j]); }

  // dominated_carry_round (T-0858): row i gives continuous column j, coefficient of size absa, a bound near v with the
  // margin `whole`, of which the row's carry is a part. What of that margin is rounding: rest (the margin's other parts),
  // the row's carry without its tolerances (mtol_), its sides' recorded rounding (elb_ / eub_, which the tolerance covers
  // otherwise) and the quotient's. Never more than the margin.
  double margin_round(Index i, double absa, double v, double rest, double whole) const {
    const double row = std::max(carry_[i] - mtol_[i], 0.0) + std::max(std::abs(elb_[i]), std::abs(eub_[i]));
    return std::min(whole, rest + row / absa + std::numeric_limits<double>::epsilon() * std::abs(v));
  }
  // Column j's lower (upper) margin has just taken in one of which `round` is rounding.
  void margin_took(Index j, bool lower, double round) {
    double& c = lower ? cround_lo_[j] : cround_up_[j];
    c = std::max(c, round);
  }

  // A step puts column j at its lower (upper) bound by choice, not by implication (dual fixing, a forcing row, a
  // dominated column): only that bound's margin stays with it. The other bound's margin says nothing of a value at
  // this one; charged to the rows at fix_col, propagation's widening of an upper bound at 6.2e8 (6.2e-3) let a
  // singleton row round b >= 1.1e-5 down to b >= 0 after the column went to its lower bound, and the point missed
  // the row by 3.55e-5 (structured 1937; T-0116).
  void settle_margin(Index j, bool at_lb) {
    if (at_lb) {
      cmargin_up_[j] = cmargin_lo_[j];
      if (mround_) cround_up_[j] = cround_lo_[j];
    } else {
      cmargin_lo_[j] = cmargin_up_[j];
      if (mround_) cround_lo_[j] = cround_up_[j];
    }
  }

  // Removes column j at value v, moving its contribution into row bounds and offset.
  void fix_col(Index j, double v) {
    col_alive_[j] = 0;
    ++stats_.fixed_cols;
    offset_ += cost_[j] * v;
    // agg_round_exact: the rows stay trusted if the column's exact value is v: an integer column at its value, or a
    // continuous one whose two sides are v and neither lies inward of its exact value (its exact domain is v).
    const bool exact_v = track_ && (is_int_[j] || (v == lb_[j] && v == ub_[j] && outward_src(side_src(j, true)) &&
                                                   outward_src(side_src(j, false))));
    double own_lo = 0.0, own_up = 0.0;  // fixed_value_err: what the exact value has over v, at least and at most
    if (verr_) fixed_err(j, v, own_lo, own_up);
    for (const Entry& e : cols_[j]) {
      const Index i = e.idx;
      if (!row_alive_[i]) continue;
      if (!xside_.empty()) xside_[i].ok = false;  // exact_side_record: not followed through a fixing
      const double d = e.val * v;
      const bool trusted = exact_v && row_trusted(i);
      const bool rounds =
          track_ && (side_step_rounds(rlb_[i], e.val, v, d) || side_step_rounds(rub_[i], e.val, v, d));
      FixedSides* fs = fixed_.empty() ? nullptr : &fixed_chain(i);
      const double c = carry_round(i, d);
      side_sub(i, e.val, v);
      if (own_lo != 0.0 || own_up != 0.0) {
        const double dl = -e.val * (e.val > 0.0 ? own_up : own_lo), du = -e.val * (e.val > 0.0 ? own_lo : own_up);
        side_value_err(i, dl, du);
        if (log_.verbosity() >= 4) {
          log_.log(4, "  fixed col %d = %.17g, exact within [%g, %g] of it: row %d's sides [%g, %g] (MILP_FIXED_VALUE_ERR)\n",
                   j, v, own_lo, own_up, i, dl, du);
        }
      }
      if (!is_int_[j]) carry_[i] += std::abs(e.val) * cmargin(j);
      if (mround_ && !is_int_[j]) mtol_[i] += std::abs(e.val) * (cmargin(j) - std::max(cround_lo_[j], cround_up_[j]));
      if (fs) {
        const double w = prod_res(e.val, v);  // a v = d + w
        if (std::isfinite(rlb_[i])) fs->step(fs->rlo, sum_err(rlb_[i], -d, rlb_[i] - d) - w);
        if (std::isfinite(rub_[i])) fs->step(fs->rup, sum_err(rub_[i], -d, rub_[i] - d) - w);
        fs->fixings += c;
        // A continuous column's value is itself a rounded one (a bound that a row gave, 66130782.409483545 for one with
        // room of 1.2e-10 around it), which no exact sum at v makes up for: that part of the carry stays, and no side
        // goes in by it (settle_fixed_sides).
        if (!is_int_[j]) {
          const double own = std::abs(e.val) * cmargin(j) + 2.0 * std::numeric_limits<double>::epsilon() * std::abs(d);
          fs->base += own;
          fs->own += own;
        }
      }
      if (std::isfinite(rlb_[i])) rlb_[i] -= d;
      if (std::isfinite(rub_[i])) rub_[i] -= d;
      const bool crossed = rlb_[i] > rub_[i] && rlb_[i] - rub_[i] < 1e-12 * std::max(1.0, std::abs(rub_[i]));
      if (crossed) {
        elb_[i] += rlb_[i] - rub_[i];  // the lower side's own error, read at rub_
        if (fs) fs->step(fs->rlo, rlb_[i] - rub_[i]);
        rlb_[i] = rub_[i];
      }
      row_moved(i, trusted, rounds || crossed);  // before widen_fixed_side: a side it moves leaves the stamp behind
      const double lo = rlb_[i], up = rub_[i];
      widen_fixed_side(i);
      if (fs) {
        if (rlb_[i] != lo) fs->rlo = rebase(lo, fs->rlo, rlb_[i]);
        if (rub_[i] != up) fs->rup = rebase(up, fs->rup, rub_[i]);
        fs->stamp(rlb_[i], rub_[i], carry_[i]);
      }
      --row_size_[i];
    }
    out_.stack_.push_back({j, v, 1.0, {}});
  }

  // fixed_side_exact (PresolveOptions; T-0683). Row i's sides since the first of a run of fixings, with no other
  // change of the row between them: what the exact sides (each side at the first fixing less the exact sum of a v)
  // have over the stored ones, and the parts of carry_.
  struct FixedSides {
    double lo = 0.0, up = 0.0, carry = 0.0;  // rlb_, rub_ and carry_ as the last fixing (or settle) left them
    double rlo = 0.0, rup = 0.0;             // the exact side less the stored one
    double slack = 0.0;                      // bounds the rounding of rlo and rup themselves
    double base = 0.0;                       // what stays of carry_: not the sums' rounding, but a continuous value's own
    double own = 0.0;                        // that part of base: what the run's continuous values may be off, in the row
    double fixings = 0.0;                    // what carry_round added for the fixings
    bool live = false;                       // the run goes on
    bool due = false;                        // in fixed_due_
    uint8_t counted = 0;  // this presolve's counts have the row: 1 moved, 2 relative, 4 carry, 8 early, 16 scaled

    void step(double& r, double d) {
      r += d;
      slack += 2.0 * std::numeric_limits<double>::epsilon() * (std::abs(r) + std::abs(d));
    }
    void stamp(double l, double u, double c) { lo = l, up = u, carry = c; }
  };

  // Row i's record as a fixing is about to move its sides. It starts anew, from the stored sides and all of carry_,
  // when anything but a fixing changed a coefficient (fixed_restart) or a side since; a side that another step
  // dropped (now infinite) leaves the other side's run, and what another step carried in goes to the base.
  FixedSides& fixed_chain(Index i) {
    FixedSides& f = fixed_[i];
    const bool lo_goes = rlb_[i] == f.lo || rlb_[i] == -kInf, up_goes = rub_[i] == f.up || rub_[i] == kInf;
    if (!f.live || !lo_goes || !up_goes || !(carry_[i] >= f.carry)) {
      f.rlo = f.rup = f.slack = f.own = f.fixings = 0.0;
      f.base = carry_[i];
      f.live = true;
    } else {
      if (rlb_[i] == -kInf) f.rlo = 0.0;
      if (rub_[i] == kInf) f.rup = 0.0;
      f.base += carry_[i] - f.carry;
    }
    if (!f.due) {
      f.due = true;
      fixed_due_.push_back(i);
    }
    return f;
  }
  void fixed_restart(Index i) {
    if (!fixed_.empty()) fixed_[i].live = false;
  }

  // How far row i's sides may stay from their exact values: kFixedSideError, or at fixed_side_exact = 2
  // fixed_side_error of its unfixed columns (T-0724).
  double row_side_error(Index i) const {
    if (opt_.fixed_side_exact < 2) return kFixedSideError;
    double least = kInf;
    for (const Entry& e : rows_[i]) {
      if (col_alive_[e.idx] && lb_[e.idx] != ub_[e.idx] && e.val != 0.0) least = std::min(least, std::abs(e.val));
    }
    return fixed_side_error(least);
  }
  // Row i's columns or sides are fixed or moved as fixed_side_exact = 1 would not: counted once per presolve.
  void count_fixed_scaled(Index i, FixedSideCounts& n) {
    if (!(fixed_[i].counted & 16)) fixed_[i].counted |= 16, n.scaled = 1, ++stats_.fixed_side_scaled;
  }

  // After a pass of fixings (column_pass): a side more than kFixedSideError from its exact value goes there, in either
  // direction (widen_fixed_side only moves out, and not the sides of integral rows; what is left of 2^34 - 2^34 can
  // be a side 1e-5 too loose, which is all that the row says). An equation keeps one side. And where the a priori
  // rounding of the fixings (2 eps of the largest number, each) is more than kFixedSideCarry, carry_ gets what is
  // really left instead: at 1e10 twenty-four of them let a row be missed by 1.1e-4. Between the fixings of a pass the
  // sides are today's, so a row that is not moved here has the same bits as with the switch off.
  // An inequality's side goes no further than the exact side on record (elb_ / eub_, every step's rounding): the run
  // knows its own fixings only. A tightened coefficient had left a side 1.6e-7 too tight, widen_fixed_side gave that
  // back, and measured from the run's start the side went in again: a point with no miss in the model was 5.4e-8 outside
  // (scaled_covering 6834001 #4239).
  // Nor does it go in by what the fixed continuous values may be off (own): the exact side at a rounded value is not the
  // row's. x <= 4626677542.875 / 1.53125 is stored 2.2e-7 low; with x there, -3.0625 x - c v <= -9253355085.75 read c v
  // >= 6.9e-7 for c v >= 0, and a binary y >= v became 1 for 0 (T-0706's chain 1742). An equation stays where it is
  // within `own` of the exact side, and goes all the way beyond it.
  // At fixed_side_exact = 2 a row with a small coefficient has less than kFixedSideError (row_side_error).
  void settle_fixed_sides() {
    const auto on_record = [](double r, double rec) {
      if (!std::isfinite(rec)) return r;
      return r > 0.0 ? std::min(r, std::max(rec, 0.0)) : std::max(r, std::min(rec, 0.0));
    };
    for (const Index i : fixed_due_) {
      FixedSides& f = fixed_[i];
      f.due = false;
      if (!row_alive_[i]) continue;
      const double lo0 = rlb_[i], up0 = rub_[i];
      charges_retake(i);
      if (rlb_[i] != lo0) f.rlo = rebase(lo0, f.rlo, rlb_[i]);
      if (rub_[i] != up0) f.rup = rebase(up0, f.rup, rub_[i]);
      const bool has_lo = std::isfinite(rlb_[i]), has_up = std::isfinite(rub_[i]);
      if (rlb_[i] != rub_[i]) f.rlo = on_record(f.rlo, elb_[i]), f.rup = on_record(f.rup, eub_[i]);
      const bool equation = rlb_[i] == rub_[i];
      // What is left to go of r: outward all of it, inward (a lower side up, an upper side down) what exceeds own.
      const auto to_go = [&](double r, bool lower) {
        if (equation) return std::abs(r) > f.own ? r : 0.0;
        if (lower ? r <= 0.0 : r >= 0.0) return r;
        return lower ? std::max(r - f.own, 0.0) : std::min(r + f.own, 0.0);
      };
      const double rlo = has_lo ? to_go(f.rlo, true) : 0.0, rup = has_up ? to_go(f.rup, false) : 0.0;
      if (!std::isfinite(rlo) || !std::isfinite(rup) || !std::isfinite(f.slack)) continue;
      FixedSideCounts n;
      // The sides to store, none further than `error` from its exact value without need.
      const auto settled = [&](double error) {
        double lo = rlb_[i], up = rub_[i];
        if (std::max(std::abs(rlo), std::abs(rup)) > error) {
          if (lo == up) {
            if (rlo == rup) lo = up = lo + rlo;  // (else a range that fix_col closed: left)
          } else {
            if (std::abs(rlo) > error) lo = stored_side(rlb_[i], rlo, f.slack, true, error);
            if (std::abs(rup) > error) up = stored_side(rub_[i], rup, f.slack, false, error);
            if (lo > up) {  // one of them moved over the other's rounding
              lo = stored_side(rlb_[i], rlo, f.slack, true, error);
              up = stored_side(rub_[i], rup, f.slack, false, error);
              if (lo > up) lo = rlb_[i], up = rub_[i];
            }
          }
        }
        return std::make_pair(lo, up);
      };
      const double error = rlo != 0.0 || rup != 0.0 ? row_side_error(i) : kFixedSideError;
      const std::pair<double, double> sides = settled(error);
      const double lo = sides.first, up = sides.second;
      if (error < kFixedSideError && sides != settled(kFixedSideError)) count_fixed_scaled(i, n);
      if (lo != rlb_[i] || up != rub_[i]) {
        if (log_.verbosity() >= 4) {
          log_.log(4, "  exact side: row %d [%.17g, %.17g] -> [%.17g, %.17g] (fixed columns)\n", i, rlb_[i], rub_[i], lo, up);
        }
        const bool trusted = track_ && row_trusted(i);
        if (!(f.counted & 1)) f.counted |= 1, n.moved = 1, ++stats_.fixed_side_moved;
        if (!(f.counted & 2) && ((has_lo && side_changed_rel(rlb_[i], lo)) || (has_up && side_changed_rel(rub_[i], up)))) {
          f.counted |= 2, n.moved_rel = 1, ++stats_.fixed_side_moved_rel;
        }
        if (has_lo) elb_[i] = rebase(rlb_[i], elb_[i], lo), f.rlo = rebase(rlb_[i], f.rlo, lo);
        if (has_up) eub_[i] = rebase(rub_[i], eub_[i], up), f.rup = rebase(rub_[i], f.rup, up);
        rlb_[i] = lo;
        rub_[i] = up;
        row_moved(i, trusted, true);
      }
      if (f.fixings > kFixedSideCarry) {
        const double left = std::max(has_lo ? std::abs(to_go(f.rlo, true)) : 0.0,
                                     has_up ? std::abs(to_go(f.rup, false)) : 0.0) + f.slack;  // (own is in the base)
        if (f.base + left < carry_[i]) {
          carry_[i] = f.base + left;
          if (!(f.counted & 4)) f.counted |= 4, n.carries = 1, ++stats_.fixed_side_carry;
        }
      }
      f.stamp(rlb_[i], rub_[i], carry_[i]);
      if (n.moved + n.moved_rel + n.carries + n.scaled > 0) add_fixed_side_counts(n);
    }
    fixed_due_.clear();
  }

  // fixed_side_exact: a step that judges a row reads the columns whose bounds have met since the last column_pass in its
  // activity, as plain terms: 12 pairs that singleton rows had just fixed made case C's row redundant. Where such terms
  // round (FixedPart::rounds), the row's columns are fixed first, and the row has its exact side. Returns the columns
  // fixed.
  long long fix_row_columns(Index i) {
    FixedPart part;
    for (const Entry& e : rows_[i]) {
      if (col_alive_[e.idx] && lb_[e.idx] == ub_[e.idx]) part.add(e.val, lb_[e.idx]);
    }
    if (part.count == 0) return 0;
    const bool plainly = part.rounds(part.rounding, kFixedSideError);
    if (!plainly && !part.rounds(part.rounding, row_side_error(i))) return 0;
    FixedSideCounts n;
    if (!(fixed_[i].counted & 8)) fixed_[i].counted |= 8, n.early = 1, ++stats_.fixed_side_early;
    if (!plainly) count_fixed_scaled(i, n);
    if (n.early + n.scaled > 0) add_fixed_side_counts(n);
    long long ch = 0;
    for (const Entry& e : rows_[i]) {
      if (col_alive_[e.idx] && lb_[e.idx] == ub_[e.idx]) fix_col(e.idx, lb_[e.idx]), ++ch;
    }
    settle_fixed_sides();
    return ch;
  }
  // The same for every row, before a step.
  long long fix_rounding_columns() {
    if (!opt_.fixed_side_exact) return 0;
    std::vector<Index> rows;
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j] || lb_[j] != ub_[j] || lb_[j] == 0.0) continue;
      for (const Entry& e : cols_[j]) {
        if (row_alive_[e.idx]) rows.push_back(e.idx);
      }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    long long ch = 0;
    for (const Index i : rows) ch += fix_row_columns(i);
    return ch;
  }

  // Sets A(i, j) = v in both storages (inserting or erasing as needed). Row i and column j must be alive.
  void set_coef(Index i, Index j, double v) {
    if (track_ && !coef_ok_) rst_[i] |= kRowUntrusted;  // a coefficient step's rounding is not in the record
    if (!coef_rounded_.empty() && !coef_exact_write_) coef_rounded_[i] = 1;  // cost_cancel_round: substitute() its own
    fixed_restart(i);
    if (!cround_.empty()) coef_round_set(i, j, {});  // substitute() records its own after the write
    if (!xside_.empty()) xside_[i].ok = false, xdoubt_[i] = kInf;  // ... and its own exact sides (xside_substituted)
    auto& r = rows_[i];
    auto& c = cols_[j];
    if (RowIndex* ix = row_index(i)) {
      // subst_index: the same writes, the entry found by the index and an erased one left in the list for now.
      const size_t s = index_find(*ix, j);
      if (s == PosMap::kNone) {
        if (v == 0.0) return;
        ix->at.put(j, static_cast<Index>(r.size()));
        r.push_back({j, v});
        c.push_back({i, v});
        stats_.subst_touched += 2;
        ++row_size_[i];
        ++col_size_[j];
        return;
      }
      const auto cit = std::find_if(c.begin(), c.end(), [&](const Entry& e) { return e.idx == i; });
      stats_.subst_touched += (cit - c.begin()) + 2;
      if (v == 0.0) {
        index_erase(*ix, s);
        stats_.subst_touched += c.end() - cit - 1;
        c.erase(cit);
        --row_size_[i];
        --col_size_[j];
      } else {
        r[static_cast<size_t>(ix->at.slot[s].second)].val = v;
        cit->val = v;
      }
      return;
    }
    auto rit = std::find_if(r.begin(), r.end(), [&](const Entry& e) { return e.idx == j; });
    auto cit = std::find_if(c.begin(), c.end(), [&](const Entry& e) { return e.idx == i; });
    const bool present = rit != r.end();
    count_row_walk(i, (rit - r.begin()) + (present ? 1 : 0));
    stats_.subst_touched += (cit - c.begin()) + (present ? 1 : 0);
    if (v == 0.0) {
      if (!present) return;
      count_row_walk(i, r.end() - rit - 1);  // the entries that move up
      stats_.subst_touched += c.end() - cit - 1;
      r.erase(rit);
      c.erase(cit);
      --row_size_[i];
      --col_size_[j];
    } else if (present) {
      rit->val = v;
      cit->val = v;
    } else {
      r.push_back({j, v});
      c.push_back({i, v});
      ++row_size_[i];
      ++col_size_[j];
    }
  }

  // ---- positions of long rows (subst_index; T-1371) --------------------------
  //
  // substitute() asks row r for the coefficients of its terms and of x_j and for their roundings (cround_), writes them
  // and erases x_j's, each a walk of the row's list. On neos-4984115-canche one row of 264,000 entries is in most of
  // 131,000 such steps. In the loops of aggregate() and substitute_equations() a row whose walks have come to kIndexWalks
  // times its length gets an index of its columns' positions. The list stays the row, its entries in the order that the
  // walks and erasures give, which the later steps' sums, searches and ties follow: an entry is written in place and a new
  // one goes to the end, as without the index. Only an erasure waits (the entries that move up would change every later
  // position): the entry stays in its place, on a column that is dead once the substitution ends (subst_col_), so that
  // whoever reads the row passes over it as over the entries of the other dead columns, and with the value NaN. At the
  // end of the loop, or once they are half of the list, the waiting entries are taken out in one pass (index_settle):
  // the list is then, entry for entry, the one without the switch. The records of the roundings are written as without
  // the index at every step (one that goes has the last one put in its place), only found by it.
  // Reads of a row's length take row_len(), which leaves the waiting entries out. No reader outside substitute() runs
  // between an erasure and the death of subst_col_.
  static constexpr size_t kIndexSlots = size_t{1} << 24;  // of all rows together, about (8 bytes each); then no more rows
  static constexpr size_t kIndexLen = 256;                // shortest list that gets an index (1; 2: any)
  static constexpr long long kIndexWalks = 32;            // ... and its walks before, about what the index costs
  // Column -> position, open addressing.
  struct PosMap {
    static constexpr Index kFree = -1, kTaken = -2;  // slots never used, and of a column since erased
    static constexpr size_t kNone = std::numeric_limits<size_t>::max();
    std::vector<std::pair<Index, Index>> slot;  // (column, position); a power of two of them, at most 3/4 not free
    unsigned shift = 0;                         // a column's first slot: the top bits of its product with 2^32 / phi
    size_t used = 0;                            // slots that are not free
    long long* seen = nullptr;                  // counts the slots looked at
    size_t home(Index j) const { return static_cast<size_t>((static_cast<uint32_t>(j) * 2654435769U) >> shift); }
    void reset(size_t columns, long long* count) {
      unsigned bits = 4;
      while ((size_t{1} << bits) < 2 * columns) ++bits;
      slot.assign(size_t{1} << bits, {kFree, 0});
      shift = 32 - bits;
      used = 0;
      seen = count;
    }
    // Column j's slot, kNone if it has none.
    size_t find(Index j) const {
      const size_t mask = slot.size() - 1;
      for (size_t s = home(j);; s = (s + 1) & mask) {
        ++*seen;
        if (slot[s].first == j) return s;
        if (slot[s].first == kFree) return kNone;
      }
    }
    // A column that is not in it.
    void put(Index j, Index at) {
      if (4 * (used + 1) > 3 * slot.size()) {
        std::vector<std::pair<Index, Index>> old;
        for (const auto& x : slot) {
          if (x.first >= 0) old.push_back(x);
        }
        *seen += static_cast<long long>(slot.size());
        reset(old.size() + 1, seen);
        for (const auto& x : old) put(x.first, x.second);
      }
      const size_t mask = slot.size() - 1;
      size_t s = home(j);
      while (slot[s].first != kFree) s = (s + 1) & mask, ++*seen;
      slot[s] = {j, at};
      ++used;
    }
  };
  struct RowIndex {
    Index row = -1;
    PosMap at;                // the columns' positions in rows_[row]
    PosMap rec;               // ... and in cround_[row]
    std::vector<Index> gone;  // positions of the erased entries that wait
  };
  struct RowWalk {
    long long walked = 0;  // entries of the row walked in this loop
    int at = -1;           // its index in row_index_
  };

  RowIndex* row_index(Index i) const {
    if (!index_open_) return nullptr;
    const int at = row_walk_[i].at;
    return at >= 0 ? &row_index_[static_cast<size_t>(at)] : nullptr;
  }
  // Entries in row i's list, without those that wait to be taken out.
  size_t row_len(Index i) const {
    const RowIndex* ix = row_index(i);
    return rows_[i].size() - (ix ? ix->gone.size() : 0);
  }
  void count_row_walk(Index i, long long entries) {
    stats_.subst_touched += entries;
    if (!index_open_ || entries <= 0) return;
    if (row_walk_[i].walked == 0) row_walked_.push_back(i);
    row_walk_[i].walked += entries;
  }

  // The slot of column j's position in the row's list, PosMap::kNone if the row has no entry in it.
  size_t index_find(const RowIndex& ix, Index j) const {
    const size_t s = ix.at.find(j);
    if (index_check_) index_verify(ix, j, s == PosMap::kNone ? -1 : ix.at.slot[s].second);
    return s;
  }
  // Column j's entry, at slot s, is erased.
  void index_erase(RowIndex& ix, size_t s) {
    const Index at = ix.at.slot[s].second;
    ix.at.slot[s].first = PosMap::kTaken;
    rows_[ix.row][static_cast<size_t>(at)] = {subst_col_, std::numeric_limits<double>::quiet_NaN()};
    ix.gone.push_back(at);
  }

  // The positions in row ix.row's list, in which no entry waits.
  void index_fill(RowIndex& ix) {
    const std::vector<Entry>& r = rows_[ix.row];
    ix.at.reset(r.size() + 1, &stats_.subst_touched);
    for (size_t t = 0; t < r.size(); ++t) ix.at.put(r[t].idx, static_cast<Index>(t));
    stats_.subst_touched += static_cast<long long>(r.size());
  }
  // Takes the entries that wait out of row ix.row's list, the others keep their order.
  void index_settle(RowIndex& ix) {
    if (ix.gone.empty()) return;
    std::sort(ix.gone.begin(), ix.gone.end());
    std::vector<Entry>& r = rows_[ix.row];
    const size_t first = static_cast<size_t>(ix.gone.front());
    size_t to = first, g = 0;
    for (size_t t = first; t < r.size(); ++t) {
      if (g < ix.gone.size() && static_cast<size_t>(ix.gone[g]) == t) {
        ++g;
      } else {
        r[to++] = r[t];
      }
    }
    stats_.subst_touched += static_cast<long long>(r.size() - first);
    r.resize(to);
    ix.gone.clear();
  }

  // Before a substitution changes row i: an index for a row walked often enough, and the waiting entries taken out where
  // they are half of the list.
  void index_row(Index i) {
    if (!index_open_) return;
    RowWalk& w = row_walk_[i];
    const size_t len = rows_[i].size();
    if (w.at >= 0) {
      RowIndex& ix = row_index_[static_cast<size_t>(w.at)];
      if (2 * ix.gone.size() <= len) return;
      index_settle(ix);
      index_fill(ix);
      return;
    }
    const bool all = opt_.subst_index == 2;
    if (!all && (len < kIndexLen || w.walked < kIndexWalks * static_cast<long long>(len))) return;
    const size_t records = cround_.empty() ? 0 : cround_[i].size();
    if (index_slots_ + 4 * (len + records + 1) > kIndexSlots) return;
    if (w.walked == 0) row_walked_.push_back(i);  // (count_row_walk() has not listed it)
    w.at = static_cast<int>(row_index_.size());
    row_index_.emplace_back();
    RowIndex& ix = row_index_.back();
    ix.row = i;
    index_fill(ix);
    ix.rec.reset(records + 1, &stats_.subst_records);
    for (size_t t = 0; t < records; ++t) ix.rec.put(cround_[i][t].idx, static_cast<Index>(t));
    stats_.subst_records += static_cast<long long>(records);
    index_slots_ += ix.at.slot.size() + ix.rec.slot.size();
    ++stats_.subst_indexed;
  }

  // Around the loops of aggregate() and substitute_equations().
  void index_open() {
    if (opt_.subst_index == 0) return;
    if (row_walk_.empty()) row_walk_.resize(static_cast<size_t>(m_));
    index_open_ = true;
  }
  void index_close() {
    if (!index_open_) return;
    index_open_ = false;
    for (RowIndex& ix : row_index_) index_settle(ix);
    row_index_.clear();
    index_slots_ = 0;
    for (const Index i : row_walked_) row_walk_[i] = RowWalk{};
    row_walked_.clear();
  }

  // MILP_DEBUG_SUBST_INDEX=1: every answer of an index against a walk of the row's list, and the list against row_size_;
  // the same for the records' (index_verify_record).
  void index_verify(const RowIndex& ix, Index j, Index at) const {
    Index found = -1, live = 0;
    size_t waiting = 0;
    const std::vector<Entry>& r = rows_[ix.row];
    for (size_t t = 0; t < r.size(); ++t) {
      if (std::isnan(r[t].val)) {
        ++waiting;
        continue;
      }
      if (r[t].idx == j && found < 0) found = static_cast<Index>(t);
      if (col_alive_[r[t].idx]) ++live;
    }
    if (found != at || live != row_size_[ix.row] || waiting != ix.gone.size()) index_fault("list", ix.row, j, found, at);
  }
  void index_verify_record(const RowIndex& ix, Index j, Index at) const {
    const std::vector<CoefRound>& c = cround_[ix.row];
    const auto it = std::find_if(c.begin(), c.end(), [&](const CoefRound& e) { return e.idx == j; });
    const Index found = it == c.end() ? -1 : static_cast<Index>(it - c.begin());
    if (found != at) index_fault("records", ix.row, j, found, at);
  }
  [[noreturn]] static void index_fault(const char* what, Index i, Index j, Index found, Index at) {
    std::fprintf(stderr, "MILP_DEBUG_SUBST_INDEX: row %d's %s, col %d: position %d, by the index %d\n", static_cast<int>(i),
                 what, static_cast<int>(j), static_cast<int>(found), static_cast<int>(at));
    std::abort();
  }

  // get_coef(i, j) for substitute(): by row i's index if it has one, its walk counted.
  double coef_at(Index i, Index j) {
    if (const RowIndex* ix = row_index(i)) {
      const size_t s = index_find(*ix, j);
      return s == PosMap::kNone ? 0.0 : rows_[i][static_cast<size_t>(ix->at.slot[s].second)].val;
    }
    const std::vector<Entry>& r = rows_[i];
    const auto it = std::find_if(r.begin(), r.end(), [&](const Entry& e) { return e.idx == j; });
    count_row_walk(i, (it - r.begin()) + (it != r.end() ? 1 : 0));
    return it != r.end() ? it->val : 0.0;
  }

  // ---- rounding of substituted coefficients (subst_roundoff; T-0861) --------
  //
  // A stored number's rounding: the exact one, which the substitutions leave in exact arithmetic, is the stored one +
  // off, to within err. off holds the digits that the double lost, so the two know a number to about twice a double's
  // digits, and a cancellation that leaves nothing but rounding in the stored numbers leaves the exact difference in
  // these (T-0867).
  struct Rounding {
    double off = 0.0, err = 0.0;
  };
  // cround_[i]: (column, rounding of row i's stored coefficient), for the coefficients where that is not 0. Only
  // substitute() writes it; every other write of a coefficient forgets its record (set_coef(), row_untrusted()). A
  // coefficient without a record is taken as it is stored, as without the switch.
  struct CoefRound {
    Index idx;
    Rounding r;
  };
  // Its place in cround_[i], the list's length if it has none (by row i's index if it has one: subst_index).
  size_t coef_round_at(Index i, Index j) const {
    const auto& c = cround_[i];
    if (const RowIndex* ix = row_index(i)) {
      const size_t s = ix->rec.find(j);
      if (index_check_) index_verify_record(*ix, j, s == PosMap::kNone ? -1 : ix->rec.slot[s].second);
      return s == PosMap::kNone ? c.size() : static_cast<size_t>(ix->rec.slot[s].second);
    }
    const auto it = std::find_if(c.begin(), c.end(), [&](const CoefRound& e) { return e.idx == j; });
    stats_.subst_records += (it - c.begin()) + (it != c.end() ? 1 : 0);
    return static_cast<size_t>(it - c.begin());
  }
  Rounding coef_round(Index i, Index j) const {
    const size_t at = coef_round_at(i, j);
    return at < cround_[i].size() ? cround_[i][at].r : Rounding{};
  }
  void coef_round_set(Index i, Index j, const Rounding& v) {
    auto& c = cround_[i];
    const bool none = v.off == 0.0 && v.err == 0.0;
    const size_t at = coef_round_at(i, j);
    RowIndex* ix = row_index(i);
    if (at == c.size()) {
      if (none) return;
      if (ix) ix->rec.put(j, static_cast<Index>(at));
      c.push_back({j, v});
    } else if (!none) {
      c[at].r = v;
    } else {
      if (ix) {
        ix->rec.slot[ix->rec.find(c.back().idx)].second = static_cast<Index>(at);
        ix->rec.slot[ix->rec.find(j)].first = PosMap::kTaken;
      }
      c[at] = c.back();
      c.pop_back();
    }
  }
  // The rounding of f = fl(a / c), a and c with the roundings ra and rc: (a + A) / (c + C) - f = (a - f c + A - f C)
  // / (c + C), the remainder a - f c exact by fma. err: the sums' and the product's roundings (u = 2^-53 each, 4 u of
  // their terms), the records' own, and c in place of c + C. Infinite where c + C may be 0.
  static Rounding quotient_round(double a, const Rounding& ra, double c, const Rounding& rc, double f) {
    constexpr double u = 0x1p-53;
    const double far = std::abs(rc.off) + rc.err, least = std::abs(c) - far;
    if (!(least > 0.0)) return {0.0, kInf};
    const double rem = std::fma(-f, c, a), back = f * rc.off;
    const double off = (rem + (ra.off - back)) / c;
    const double sums = 4.0 * u * (std::abs(rem) + std::abs(ra.off) + std::abs(back));
    const double err = (sums + ra.err + std::abs(f) * rc.err + std::abs(off) * far) / least + u * std::abs(off);
    return {off, (1.0 + 1e-6) * err};
  }
  // The rounding of v = fl(s - f t), fused or not, for the exact (s + S) - (f + F) (t + T): v's own (step_residual,
  // whose sums err by at most 2^-102 of the larger term) + S - f T - F (t + T).
  static Rounding left_round(double s, const Rounding& rs, double f, const Rounding& rf, double t, const Rounding& rt,
                             double v) {
    if (!(rs.err + rf.err + rt.err < kInf)) return {0.0, kInf};
    constexpr double u = 0x1p-53;
    const double res = step_residual(s, f, t, v), ft = f * rt.off, tf = rf.off * (t + rt.off);
    const double off = res + (rs.off - ft - tf);
    const double big = std::max(std::abs(s), std::abs(f * t));
    const double sums = 8.0 * u * (std::abs(res) + std::abs(rs.off) + std::abs(ft) + std::abs(tf)) + 0x1p-102 * big;
    const double err = sums + rs.err + (std::abs(f) + std::abs(rf.off)) * rt.err +
                       rf.err * (std::abs(t) + std::abs(rt.off) + rt.err);
    return {off, (1.0 + 1e-6) * err};
  }
  // Whether a coefficient of column k goes that a step leaves at v of terms of size `big`, its exact value to within
  // err: that is at most 2^-80 of the terms, an exact cancellation (any range, as for cancelled_data), or its term at
  // most kDropTol over x_k's range. Else it is data, or not known (err too large), and stays: dropped, a real difference
  // of 2^-44 z with z up to 2^27 moved w <= 2^-44 z by 7.6e-6 and cut off the optimum (41 models; T-0861's review).
  bool cancelled_exactly(double v, double err, double big, Index k) const {
    const double most = std::abs(v) + err;
    return most <= 0x1p-80 * big || (most < kInf && term_size(most, k) <= kDropTol);
  }

  // ---- the exact rows' sides (exact_side_record; T-0926) --------------------
  //
  // elb_ / eub_ are the records of the rows combined with the stored quotients f = fl(a_rj / coef): f's rounding leaves
  // the residual (a_rj - f coef) x_j in row r, which side_drop records over x_j's bounds and which a free x_j leaves out,
  // so the record holds together with the residuals on the free columns, which nothing records. A coefficient that
  // subst_roundoff stores at its exact value belongs to the other combination, with the exact quotients, and the
  // rounding that the record holds for it is then in the row twice. Unfused (x86-64), y out of a first equation rounded
  // z's coefficient in the second by 1.4e-15, which over z in [0, 2^27] put 1.0e-7 into its upper record; x out of that
  // one into a third row (f = -45) carried 4.7e-6 into the third one's record, widen_fixed_side moved its side 0 ->
  // 4.7e-6, and z's coefficient was then stored at its exact -2^-44: the optimum 2^-44 2^27 = 7.6e-6 read 1.2e-5, where
  // the exact rows leave the side at 0 (19 of T-0861's review's 41).
  //
  // xside_[i]: what the exact rows that row i stands for, combined with the exact quotients, have on their sides over
  // the stored ones. Those rows are sum (a_k + o_k) x_k within [rlb_ + lo, rub_ + up], o_k the coefficient's rounding
  // (coef_round, within its err), lo and up each within an interval; a coefficient that a substitution drops leaves its
  // exact term there, over its column's bounds of that time. Only substitute() writes it (xside_substituted): any other
  // write of the row's coefficients, and a column that becomes another variable, drop it (set_coef, row_untrusted,
  // fix_col, charges_leave), and so does any other move of its sides or of its count, which it keeps as witnesses
  // (xside_known); a side moved to its exact one, which stays, takes it along (xside_moved). Sums rounded outward.
  struct XSide {
    double lo1 = 0.0, lo2 = 0.0, up1 = 0.0, up2 = 0.0;  // lo within [lo1, lo2], up within [up1, up2]
    double wl = 0.0, wu = 0.0;                          // the stored sides they are of
    Index size = 0;                                     // and the row's count
    bool ok = false;
  };
  bool xside_known(Index i) const {
    const XSide& x = xside_[i];
    return x.ok && rlb_[i] == x.wl && rub_[i] == x.wu && row_size_[i] == x.size;
  }
  void xside_stamp(Index i) {
    XSide& x = xside_[i];
    x.wl = rlb_[i], x.wu = rub_[i], x.size = row_size_[i], x.ok = true;
  }
  // a + b and a b rounded down (up). inf - inf stays NaN (xadd).
  static double add_dn(double a, double b) {
    const double s = a + b;
    return sum_err(a, b, s) < 0.0 ? std::nextafter(s, -kInf) : s;
  }
  static double add_up(double a, double b) {
    const double s = a + b;
    return sum_err(a, b, s) > 0.0 ? std::nextafter(s, kInf) : s;
  }
  static double mul_dn(double a, double b) {
    if (a == 0.0 || b == 0.0) return 0.0;
    const double p = a * b;
    if (std::abs(p) < 0x1p-960) return p - 0x1p-960;  // (fma's remainder is not exact there)
    return prod_res(a, b) < 0.0 ? std::nextafter(p, -kInf) : p;
  }
  static double mul_up(double a, double b) {
    if (a == 0.0 || b == 0.0) return 0.0;
    const double p = a * b;
    if (std::abs(p) < 0x1p-960) return p + 0x1p-960;
    return prod_res(a, b) > 0.0 ? std::nextafter(p, kInf) : p;
  }
  // [c1, c2] += [b1, b2]; an undefined end is unbounded.
  static void xadd(double& c1, double& c2, double b1, double b2) {
    c1 = add_dn(c1, b1), c2 = add_up(c2, b2);
    if (std::isnan(c1)) c1 = -kInf;
    if (std::isnan(c2)) c2 = kInf;
  }
  // [c1, c2] = [a1, a2] [b1, b2], 0 times anything 0.
  static void xmul(double a1, double a2, double b1, double b2, double& c1, double& c2) {
    c1 = std::min(std::min(mul_dn(a1, b1), mul_dn(a1, b2)), std::min(mul_dn(a2, b1), mul_dn(a2, b2)));
    c2 = std::max(std::max(mul_up(a1, b1), mul_up(a1, b2)), std::max(mul_up(a2, b1), mul_up(a2, b2)));
  }
  // [c1, c2] holds s - t.
  static void xdiff(double s, double t, double& c1, double& c2) {
    const double d = s - t;
    const double e = sum_err(s, -t, d);
    c1 = add_dn(d, e), c2 = add_up(d, e);
  }
  // [c1, c2] holds s - f b - t: g + (h - t - g) + (s - p - h) - (f b - p), each exact.
  static void xstep(double s, double f, double b, double t, double& c1, double& c2) {
    const double p = f * b;  // (named: not fused into the difference)
    const double h = s - p;
    const double g = h - t;
    c1 = c2 = g;
    for (const double x : {sum_err(h, -t, g), sum_err(s, -p, h), -prod_res(f, b)}) xadd(c1, c2, x, x);
  }
  // Row i's stored sides are about to move to l and u, its exact sides staying (a side moved to its exact one).
  void xside_moved(Index i, double l, double u) {
    if (xside_.empty() || !xside_known(i)) return;
    XSide& x = xside_[i];
    double c1 = 0.0, c2 = 0.0;
    if (std::isfinite(l) && l != rlb_[i]) xdiff(rlb_[i], l, c1, c2), xadd(x.lo1, x.lo2, c1, c2);
    if (std::isfinite(u) && u != rub_[i]) xdiff(rub_[i], u, c1, c2), xadd(x.up1, x.up2, c1, c2);
    x.wl = l, x.wu = u;
  }
  // What row i's exact rows leave its lower side short of them at least (rec_lo) and its upper side at most (rec_up),
  // as elb_ / eub_ hold it: the sides' differences and the coefficients' roundings over their columns' bounds.
  void xside_records(Index i, double& rec_lo, double& rec_up) const {
    rec_lo = xside_[i].lo1, rec_up = xside_[i].up2;
    for (const CoefRound& c : cround_[i]) {
      if (!col_alive_[c.idx]) continue;
      double t1 = 0.0, t2 = 0.0;  // -o x
      xmul(add_dn(-c.r.off, -c.r.err), add_up(-c.r.off, c.r.err), lb_[c.idx], ub_[c.idx], t1, t2);
      xadd(rec_lo, rec_up, t1, t2);
    }
  }
  // Row r has taken -F times an equation whose exact side is rhs + [es1, es2] (rhs its stored side), F = f + ef
  // (quotient_round), and its stored sides have moved from l0 and u0 to rlb_ / rub_; the exact terms that the step
  // dropped lie within [d1, d2]. The exact sides move by -F (rhs + s) = -f rhs - f s - (F - f) (rhs + s).
  void xside_substituted(Index r, double l0, double u0, double f, const Rounding& ef, double rhs, double es1,
                         double es2, double d1, double d2) {
    XSide& x = xside_[r];
    double m1 = 0.0, m2 = 0.0, q1 = 0.0, q2 = 0.0, p1 = 0.0, p2 = 0.0;
    xmul(-f, -f, es1, es2, m1, m2);
    xmul(add_dn(-ef.off, -ef.err), add_up(-ef.off, ef.err), add_dn(rhs, es1), add_up(rhs, es2), q1, q2);
    for (const bool lower : {true, false}) {
      const double s0 = lower ? l0 : u0, s1 = lower ? rlb_[r] : rub_[r];
      double& c1 = lower ? x.lo1 : x.up1;
      double& c2 = lower ? x.lo2 : x.up2;
      if (!std::isfinite(s0) || !std::isfinite(s1)) {
        c1 = c2 = 0.0;  // (no side)
        continue;
      }
      xstep(s0, f, rhs, s1, p1, p2);
      xadd(c1, c2, p1, p2);
      xadd(c1, c2, m1, m2);
      xadd(c1, c2, q1, q2);
      xadd(c1, c2, d1, d2);
    }
    xside_stamp(r);
  }
  // After xside_substituted(r): a side that widen_fixed_side moved out in this step (by out_lo, out_up) goes back in by
  // what the exact rows leave it beyond theirs, at most that far (rounded outward, the records rebased: side_back), and
  // a side's record that holds more than the exact rows leave, by more than 1e-12 of the side, is cut to theirs, not
  // below 0 (the exact side inside the stored one stays unread, as without the switch). The lists of the cut records'
  // terms go with them (coef_err_range: their sum no longer makes the record). Whether a side has moved.
  bool xside_cut(Index r, double out_lo, double out_up) {
    bool moved = false;
    for (const bool lower : {true, false}) {
      double& side = lower ? rlb_[r] : rub_[r];
      if (!std::isfinite(side)) continue;
      double& rec = lower ? elb_[r] : eub_[r];
      const double tol = 1e-12 * std::max(1.0, std::abs(side));
      double rec_lo = 0.0, rec_up = 0.0;
      xside_records(r, rec_lo, rec_up);
      double theirs = lower ? -rec_lo : rec_up;  // how far the exact side lies out of the stored one, at most
      if (!(theirs < kInf)) continue;
      const double in = std::min(-theirs, lower ? out_lo : out_up);
      if (in > tol && rlb_[r] != rub_[r]) {
        const double by = lower ? in : -in;
        double t = side + by;
        const double left = sum_err(side, by, t);
        if (lower ? left < 0.0 : left > 0.0) t = std::nextafter(t, lower ? -kInf : kInf);
        if (lower ? t < rub_[r] : t > rlb_[r]) {
          if (log_.verbosity() >= 4) {
            log_.log(4, "  exact side: row %d %s %.17g -> %.17g, back in (the exact rows' %g; MILP_EXACT_SIDE_RECORD)\n",
                     r, lower ? "lower" : "upper", side, t, lower ? -theirs : theirs);
          }
          rec = rebase(side, rec, t);
          xside_moved(r, lower ? t : rlb_[r], lower ? rub_[r] : t);
          side = t;
          moved = true;
          if (crange_) charges(r, lower).out = std::max(0.0, charges(r, lower).out - in);
          ++stats_.exact_side_back;
          g_exact_side_record.fetch_add(1, std::memory_order_relaxed);
          xside_records(r, rec_lo, rec_up);
          theirs = lower ? -rec_lo : rec_up;
        }
      }
      const double ours = lower ? -rec : rec, cut = std::max(theirs, 0.0);
      if (ours - cut > tol) {
        if (log_.verbosity() >= 4) {
          log_.log(4, "  exact side: row %d %s record %g -> %g, the exact rows' (MILP_EXACT_SIDE_RECORD)\n", r,
                   lower ? "lower" : "upper", rec, lower ? -cut : cut);
        }
        rec = lower ? -cut : cut;
        charges_clear(r, lower);
        ++stats_.exact_side_cut;
        g_exact_side_record.fetch_add(1, std::memory_order_relaxed);
      }
    }
    return moved;
  }

  // The rounding of row i's sides, read as the coefficients' records read the row: what is left of the exact
  // s - (a_rj / coef) rhs of each substitution, the quotient's own rounding included, where the stored side is
  // fl(s - f rhs) with the rounded f (elb_ / eub_ hold the side of the row with f, and its dropped terms). Valid while
  // the side is the value substitute() stored with it (lo, up); a side that another step has written since has none and
  // is taken as it is stored, as a coefficient without a record is.
  struct SideRound {
    double lo = 0.0, up = 0.0;
    Rounding rlo, rup;
  };
  Rounding side_round(Index i, bool upper) const {
    const SideRound& s = sround_[i];
    return upper ? (rub_[i] == s.up ? s.rup : Rounding{}) : (rlb_[i] == s.lo ? s.rlo : Rounding{});
  }
  // After x_j = (t - terms) / coef with f = a_rj / coef (rounding rf) and t's record rt has been substituted into row r,
  // whose sides were s_lo and s_up (records rs_lo, rs_up): the sides' records. `lost`: the most that the row's stored
  // coefficients leave out of its exact reading (the terms that went, over their columns' ranges); `open`: and terms
  // on columns without a bound, dropped as round-off (dropped_term), which no record holds (in a row to which `copy`
  // applies only those whose exact value is not known). Where every coefficient of
  // the row cancelled in the step and one stays (`copy`: the row is nothing but what the substitution leaves, what stays
  // of it stored at its exact value above) and a side cancelled as well, to within 1e-9 of its terms, the side is stored
  // at its exact value too, outward by the record's error, `lost` included. Kept as fl(s - f t), f's rounding times t is
  // the whole of the side's error once the side has cancelled: a near copy of an equation, x1 and x2 substituted, left
  // -3.748e-14 x0 <= -5.5100e-9 with the coefficient exact and the side exactly -5.4997e-9, so x0 >= 147009 for 146734,
  // and the optimum 505260.4 answered 566047.7 (copyb:8510011:1781 of the regression screen; T-0867). `lost` is small
  // against the rule that let the terms go, not against what stays: of an equation's copy -2.61e-18 x2 = 1.9328e-12
  // stayed, and two terms of up to 2.5e-16 that went are 95 in x2. So an equation keeps one side, the nearest, only
  // where nothing is lost, and is a range else (copyb:86725:3790). What is `open` goes from the row at either setting:
  // the side moves without it, and has no record after. Returns whether a side moved.
  bool side_round_step(Index r, double s_lo, const Rounding& rs_lo, double s_up, const Rounding& rs_up, double f,
                       const Rounding& rf, double t, const Rounding& rt, bool copy, double lost, bool open) {
    SideRound& sr = sround_[r];
    const bool eq = rlb_[r] == rub_[r] && s_lo == s_up && lost == 0.0;
    bool moved = false;
    for (int k = 0; k < 2; ++k) {
      const bool up = k == 1;
      double& side = up ? rub_[r] : rlb_[r];
      const double s = up ? s_up : s_lo;
      Rounding rec{};
      if (std::isfinite(side) && std::isfinite(s)) {
        rec = left_round(s, up ? rs_up : rs_lo, f, rf, t, rt, side);
        rec.err += lost;
        const double big = std::max(std::abs(s), std::abs(f * t));
        if (copy && std::abs(side) <= 1e-9 * big && rec.err < kInf && (lost > 0.0 || rec.err < std::abs(rec.off))) {
          double w = side + rec.off;
          if (!eq) {
            const double d = up ? rec.off + rec.err : rec.off - rec.err;
            w = side + d;
            const double e = sum_err(side, d, w);
            if (up ? e > 0.0 : e < 0.0) w = std::nextafter(w, up ? kInf : -kInf);  // outward of the exact side
          }
          if (w != side) {
            if (log_.verbosity() >= 4) {
              log_.log(4, "  row %d %s side: %.17g is exactly %.17g (within %.3g): %.17g\n", r, up ? "upper" : "lower",
                       side, side + rec.off, rec.err, w);
            }
            double& e = up ? eub_[r] : elb_[r];
            e = rebase(side, e, w);
            rec = {rebase(side, rec.off, w), rec.err + 0x1p-52 * std::abs(w)};
            xside_moved(r, up ? rlb_[r] : w, up ? w : rub_[r]);
            side = w;
            moved = true;
          }
        }
      }
      if (open) rec = {0.0, kInf};
      (up ? sr.up : sr.lo) = side;
      (up ? sr.rup : sr.rlo) = rec;
    }
    if (moved) {
      ++stats_.subst_roundoff_side;
      g_subst_roundoff.fetch_add(1, std::memory_order_relaxed);
    }
    return moved;
  }

  // ---- bound sources and trusted rows (agg_round_exact; T-0584) -------------

  // The class of column j's lower (upper) bound: the one it was set with while it still has that value, else kSrcOther.
  uint8_t side_src(Index j, bool lower) const {
    const BoundSrc& s = lower ? src_lo_[j] : src_up_[j];
    return s.v == (lower ? lb_[j] : ub_[j]) ? s.cls : kSrcOther;
  }
  // Sources that cannot lie inward of the exact bound (aggregate() has the argument for each).
  static bool outward_src(uint8_t c) {
    return c == kSrcInput || c == kSrcImplied || c == kSrcSingleton || c == kSrcAgg;
  }
  // A step writes column j's bounds other than through tighten().
  void src_reset(Index j) {
    if (!track_) return;
    src_lo_[j].cls = kSrcOther;
    src_up_[j].cls = kSrcOther;
  }
  // A step puts column j at its lower (upper) bound by choice (dual fixing, a forcing row) and is about to write v to
  // both sides: where v is that side's input value the same step in exact arithmetic puts the column there too, so
  // both sides are kSrcInput at v (its exact domain is that point); else both are kSrcOther. Before the write.
  void src_fix(Index j, double v, bool at_lb) {
    if (!track_) return;
    if (v == (at_lb ? lb_[j] : ub_[j]) && side_src(j, at_lb) == kSrcInput) {
      src_lo_[j] = src_up_[j] = BoundSrc{v, kSrcInput};
    } else {
      src_reset(j);
    }
  }
  // tighten() with the classes of the sides it sets.
  int tighten_src(Index j, double l, double u, double xtol, uint8_t cl, uint8_t cu) {
    src_lctx_ = cl;
    src_uctx_ = cu;
    const int ch = tighten(j, l, u, xtol);
    src_lctx_ = src_uctx_ = kSrcOther;
    return ch;
  }
  // Row i has been changed only by steps that record their rounding (its sides where the last of them left them).
  bool row_trusted(Index i) const {
    return !(rst_[i] & kRowUntrusted) && rlb_[i] == rsl_[i] && rub_[i] == rsu_[i];
  }
  // ... and none of them rounded: the stored row is the exact one.
  bool row_exact(Index i) const {
    return row_trusted(i) && !(rst_[i] & kRowRounded) && elb_[i] == 0.0 && eub_[i] == 0.0;
  }
  void row_untrusted(Index i) {
    if (track_) rst_[i] |= kRowUntrusted;
    if (!coef_rounded_.empty()) coef_rounded_[i] = 1;
    if (!cround_.empty()) cround_[i].clear();
    if (RowIndex* ix = row_index(i)) ix->rec.reset(1, &stats_.subst_records);
    if (!sround_.empty()) sround_[i] = SideRound{};
    if (!xside_.empty()) xside_[i].ok = false, xdoubt_[i] = kInf;
    fixed_restart(i);  // every write of a coefficient outside set_coef() comes here
  }
  // A step that records its rounding has moved row i's sides: `trusted`, the row was trusted before and the step
  // kept it so; `rounded`, it recorded a rounding.
  void row_moved(Index i, bool trusted, bool rounded) {
    if (!track_) return;
    if (!trusted) {
      rst_[i] |= kRowUntrusted;
      return;
    }
    rsl_[i] = rlb_[i];
    rsu_[i] = rub_[i];
    if (rounded) rst_[i] |= kRowRounded;
  }
  // q = fl(s / a) is not inward of s / a as a lower (upper) bound: the remainder s - q a, exact by fma away from
  // underflow, lies on a's side (the other). Infinite or tiny values: not shown.
  static bool quotient_outward(double s, double a, double q, bool lower) {
    if (!std::isfinite(s) || !std::isfinite(q)) return false;
    if (s == 0.0) return true;  // q = 0 exactly
    constexpr double kTiny = 0x1p-900;
    if (std::abs(s) < kTiny || std::abs(q) < kTiny) return false;
    const double rem = std::fma(-q, a, s);
    if (rem == 0.0) return true;
    return lower ? (rem > 0.0) == (a > 0.0) : (rem > 0.0) != (a > 0.0);
  }
  // singleton_out: q = fl(s / a), or the next double outward where q is not shown outward of s / a as a lower (upper)
  // bound. q is within half an ulp of s / a, so the next double is outward of it.
  static double quotient_out(double s, double a, double q, bool lower) {
    if (!std::isfinite(q) || quotient_outward(s, a, q, lower)) return q;
    return std::nextafter(q, lower ? -kInf : kInf);
  }
  // singleton_out: the bound q widened by w / |a| (w the side's rounding, singleton_carry; below 0 only with
  // coef_err_range), not inward of that: the quotient rounded up, then the difference (sum) moved out by one double
  // where it rounded inward (its error, exact by TwoSum, says so).
  static double widened_out(double q, double w, double a, bool lower) {
    if (w == 0.0 || !std::isfinite(q)) return q;
    const double abs_a = std::abs(a);
    const double qw = w / abs_a;  // named: sum_err needs the plain sum of two doubles
    const double d = quotient_out(w, abs_a, qw, false);
    const double t = lower ? -d : d;
    const double r = q + t;
    const double err = sum_err(q, t, r);  // q + t - r
    if (lower ? err >= 0.0 : err <= 0.0) return r;
    return std::nextafter(r, lower ? -kInf : kInf);
  }
  // p = fl(a b) is the exact product (away from underflow).
  static bool exact_product(double a, double b, double p) {
    if (!std::isfinite(p)) return false;
    if (p == 0.0) return a == 0.0 || b == 0.0;
    return std::abs(p) >= 0x1p-900 && prod_res(a, b) == 0.0;
  }
  // propagate()'s activity, summed term by term: the terms that are not exact products over sides that are not
  // inward (`bad`, the last of them `bad_k`), and whether every partial sum was exact.
  struct ExactAct {
    int bad = 0;
    size_t bad_k = 0;
    bool sums = true;
    void add(size_t k, double act, double term, bool ok) {
      if (!ok) ++bad, bad_k = k;
      if (sum_err(act, term, act + term) != 0.0) sums = false;
    }
  };
  // v = fl((side - res) / a), propagate()'s implied bound for term k (res: the activity `act` less the term, or all
  // of it when the term is infinite), is not inward of the exact implied bound as a lower (upper) bound: the row is
  // exact, res is the exact sum of the other terms, each an exact product over a side that is not inward (term k's
  // own may be anything: it leaves res), so res is at most (least) the exact activity of the others; the difference
  // is exact and the quotient lies on the outward side (its exact remainder says which).
  bool implied_exact(Index i, size_t k, double a, double side, double act, double term, bool sub, const ExactAct& x,
                     double v, bool lower) const {
    if (!x.sums || x.bad > 1 || (x.bad == 1 && (!sub || x.bad_k != k)) || !row_exact(i)) return false;
    const double res = sub ? act - term : act;
    if (sub && sum_err(act, -term, res) != 0.0) return false;
    const double num = side - res;
    if (!std::isfinite(num) || sum_err(side, -res, num) != 0.0 || num / a != v) return false;
    return quotient_outward(num, a, v, lower);
  }
  // Row i's side s moves to s - d (d = fl(a v)): whether the step rounds (the product or the difference).
  static bool side_step_rounds(double s, double a, double v, double d) {
    return prod_res(a, v) != 0.0 || (std::isfinite(s) && sum_err(s, -d, s - d) != 0.0);
  }

  // ---- a continuous bound's own rounding (fixed_value_err; T-0756) -----------
  //
  // elb_ / eub_ have the rounding of the sums and products that move a fixed column into its rows; the value itself is
  // rounded too unless the model gave it: a quotient of a side that is itself rounded, an implied bound over other
  // columns' bounds. Each side of a continuous column therefore has what the bound that the same steps give in exact
  // arithmetic has over the stored one, as elb_ / eub_ have it for a row's side: signed, so that errors cancel as they
  // do in the values, and the loosest where the exact value is known to lie between two only. It comes from the
  // operations (remainders and compensated sums, exact to first order) and from the records of what they read.
  // Tolerances are no part of it (cmargin_ has those), and neither are steps whose bound holds as written: probing's
  // bounds and dual bounds are moved out by their own margins.

  // A side of a column: while its bound is still b, the exact bound is at + err (at: the value before propagation
  // widened it to b, else b). Another b: a step wrote the bound since, and it holds as written.
  struct ValErr {
    double b = 0.0, at = 0.0, err = 0.0;
  };
  ValErr val_err(Index j, bool lower) const {
    const ValErr& e = lower ? verr_lo_[j] : verr_up_[j];
    const double b = lower ? lb_[j] : ub_[j];
    return e.b == b ? e : ValErr{b, b, 0.0};
  }
  // Column j's exact lower (upper) bound less v (both finite; 0 for an integer column, at its bound).
  double bound_err(Index j, bool lower, double v) const {
    if (is_int_[j]) return 0.0;
    const ValErr e = val_err(j, lower);
    return (e.at - v) + e.err;
  }
  // The exact value of column j, whose bounds have met at v, less v: from `lo` (the exact lower bound) to `up`. Where
  // those two cross (a domain closed within the tolerance, whose gap cmargin_ has) the value between them nearest v
  // stands for both.
  void fixed_err(Index j, double v, double& lo, double& up) const {
    lo = up = 0.0;
    if (is_int_[j] || lb_[j] != v || ub_[j] != v) return;
    lo = bound_err(j, true, v);
    up = bound_err(j, false, v);
    if (lo > up) lo = up = std::clamp(0.0, up, lo);
  }
  // Row i's exact lower (upper) side less the stored one; an equation's too, whose fixed columns may leave it a range.
  double side_err(Index i, bool lower) const { return lower ? elb_[i] : eub_[i]; }
  // Row i's lower (upper) side has just taken in a term whose exact value has dl (du) over the one it took.
  void side_value_err(Index i, double dl, double du) {
    const bool lo = std::isfinite(rlb_[i]) && dl != 0.0, up = std::isfinite(rub_[i]) && du != 0.0;
    if (!lo && !up) return;
    if (lo) elb_[i] += dl;
    if (up) eub_[i] += du;
    ++stats_.fixed_value_err;
    g_fixed_value_err.fetch_add(1, std::memory_order_relaxed);
  }
  // The next tighten() gives its lower (upper) bound the exact value at + err (val_ctx_clear() after it).
  void val_ctx(bool lower, double at, double err) {
    if (!std::isfinite(err)) err = 0.0;  // an overflow: not tracked
    (lower ? vctx_lo_ : vctx_up_) = ValErr{at, at, err};
  }
  void val_ctx_clear() {
    vctx_lo_.reset();
    vctx_up_.reset();
  }
  // tighten() has written column j's lower (upper) bound.
  void val_set(Index j, bool lower) {
    const double b = lower ? lb_[j] : ub_[j];
    const std::optional<ValErr>& c = lower ? vctx_lo_ : vctx_up_;
    (lower ? verr_lo_ : verr_up_)[j] = c ? ValErr{b, c->at, c->err} : ValErr{b, b, 0.0};
  }
  // A step is about to put continuous column j at v by choice, at its lower (upper) bound or at the value propagation
  // widened to it (fix_lb_value): the same step in exact arithmetic puts it at that exact bound, so both sides are that
  // one.
  void val_fix(Index j, double v, bool at_lb) {
    if (!verr_ || is_int_[j]) return;
    ValErr e = val_err(j, at_lb);
    e.b = v;
    verr_lo_[j] = verr_up_[j] = e;
  }
  // The bound b of column j made of row i's lower (upper) side divided by a: the exact quotient less b.
  double quotient_err(Index i, bool lower_side, Index j, double a, double b) {
    return (std::fma(-a, b, lower_side ? rlb_[i] : rub_[i]) + side_err_at(i, lower_side, j, b)) / a;
  }
  // The lower (upper) bound b of column k carried over by a_j x_j + a_k x_k = s (equation i) from x_j's bound bj: the
  // exact one less b.
  double carried_err(Index i, double s, Index j, double aj, double bj, Index k, double ak, bool lower, double b) {
    double hi = s, lo = 0.0;
    exact::dot2_add(hi, lo, -aj, bj);
    exact::dot2_add(hi, lo, -ak, b);
    const bool low = lower == (ak > 0.0);  // made of the least side, and of a_j x_j at its most
    double side = side_err(i, low);
    if (crange_) {
      Gain gain;
      charge_gain_at(gain, i, low, k, b);
      charge_gain_at(gain, i, low, j, bj);
      side = side_err_less(i, low, gain);
    }
    return (hi + lo + side - aj * bound_err(j, low != (aj > 0.0), bj)) / ak;
  }
  // The lower (upper) bound b of y = x_k + s x_j, made of x_k's and of x_j's bound bj: the exact sum less b.
  double merged_err(Index k, Index j, bool lower, double s, double bj, double b) const {
    const double bk = lower ? lb_[k] : ub_[k];
    double hi = bk, lo = 0.0;
    exact::dot2_add(hi, lo, s, bj);
    exact::dot2_add(hi, lo, -1.0, b);
    return hi + lo + bound_err(k, lower, bk) + s * bound_err(j, lower == (s > 0.0), bj);
  }
  // propagate(): a row's least (greatest) activity over its columns' present bounds, as a double-double, and what the
  // exact one has over it.
  struct ActRecord {
    double hi = 0.0, lo = 0.0, sum = 0.0;
    std::vector<double> b;  // per entry: the bound read (0 for an infinite one, which the sums leave out)
    std::vector<double> e;  // a times the exact bound less that
    // coef_err_range: entry k's column's own left-out term in the side that this activity goes with (Charge).
    std::vector<double> d, w;
  };
  void act_record(Index i, bool least, ActRecord& x) {
    const auto& r = rows_[i];
    if (crange_) {  // (the least activity goes with the upper side)
      x.d.assign(r.size(), 0.0);
      x.w.assign(r.size(), 0.0);
      const std::vector<Charge>& list = charges(i, !least).terms;
      for (size_t t = 0; t < list.size(); ++t) cpos_[list[t].c] = static_cast<Index>(t);
      for (size_t k = 0; k < r.size() && !list.empty(); ++k) {
        const Index t = cpos_[r[k].idx];
        if (t >= 0) x.d[k] = list[t].d, x.w[k] = list[t].w;
      }
      for (const Charge& c : list) cpos_[c.c] = -1;
    }
    x.hi = x.lo = x.sum = 0.0;
    x.b.assign(r.size(), 0.0);
    x.e.assign(r.size(), 0.0);
    for (size_t k = 0; k < r.size(); ++k) {
      const Index j = r[k].idx;
      if (!col_alive_[j]) continue;
      const bool lower = (r[k].val > 0.0) == least;
      const double b = lower ? lb_[j] : ub_[j];
      if (!small_bound(b)) continue;
      exact::dot2_add(x.hi, x.lo, r[k].val, b);
      x.b[k] = b;
      x.e[k] = r[k].val * bound_err(j, lower, b);
      x.sum += x.e[k];
    }
  }
  // The bound v that row i's upper (lower) side and its least (greatest) activity x without entry k imply for that
  // entry's column: (side - sum of the others) / a in exact arithmetic, less v. Its own left-out term is at v.
  double implied_bound_err(Index i, bool lower_side, const ActRecord& x, size_t k, double a, double v) {
    double hi = lower_side ? rlb_[i] : rub_[i], lo = 0.0;
    exact::dot2_add(hi, lo, -1.0, x.hi);
    exact::dot2_add(hi, lo, a, x.b[k]);
    exact::dot2_add(hi, lo, -a, v);
    double side = side_err(i, lower_side);
    if (crange_) {
      Gain gain;
      term_at(gain, lower_side, x.d[k], x.w[k], v);
      side = side_err_less(i, lower_side, gain);
    }
    return (hi + (lo - x.lo) + side - (x.sum - x.e[k])) / a;
  }

  // ---- bound changes --------------------------------------------------------

  // Tightens bounds of column j to [l, u] (exact implications). xtol: tolerance in x space
  // below which an empty domain is treated as a touching one (beyond the margin the column's bounds already carry,
  // cmargin). Returns number of changes.
  int tighten(Index j, double l, double u, double xtol) {
    int ch = 0;
    if (log_.verbosity() >= 4) log_.log(4, "  col %d [%.12g, %.12g] tighten to [%.12g, %.12g]\n", j, lb_[j], ub_[j], l, u);
    if (l > lb_[j]) {
      lb_[j] = l;
      if (track_) src_lo_[j] = {l, src_lctx_};
      if (verr_) val_set(j, true);
      ++ch;
    }
    if (u < ub_[j]) {
      ub_[j] = u;
      if (track_) src_up_[j] = {u, src_uctx_};
      if (verr_) val_set(j, false);
      ++ch;
    }
    if (lb_[j] > ub_[j]) {
      if (is_int_[j] || lb_[j] - ub_[j] > xtol + cmargin(j)) {
        status_ = PresolveStatus::Infeasible;
        log_.log(3, "Presolve: column %d has empty domain [%g, %g]\n", j, lb_[j], ub_[j]);
        return ch;
      }
      // Within tolerance: keep whichever side is the original column bound. The point may lie on the other side.
      cmargin_lo_[j] += lb_[j] - ub_[j];
      cmargin_up_[j] += lb_[j] - ub_[j];
      if (mround_) {  // all of the gap may be rounding
        cround_lo_[j] += lb_[j] - ub_[j];
        cround_up_[j] += lb_[j] - ub_[j];
      }
      src_reset(j);  // a point within tolerance: neither side is the exact one
      if (verr_) verr_lo_[j] = val_err(j, true), verr_up_[j] = val_err(j, false);
      if (l > u) {
        lb_[j] = ub_[j] = (l + u) * 0.5;
      } else if (l == lb_[j]) {
        lb_[j] = ub_[j];
      } else {
        ub_[j] = lb_[j];
      }
      if (verr_) verr_lo_[j].b = lb_[j], verr_up_[j].b = ub_[j];  // the exact bounds are where they were
    }
    stats_.bound_changes += ch;
    return ch;
  }

  // v relaxed upwards by at most margin, preferring a nearby integer (keeps data clean).
  static double relax_up(double v, double margin) {
    const double r = std::round(v);
    return r >= v && r - v <= margin ? r : v + margin;
  }

  // implied_margin (PresolveOptions; T-0729): what a row's least (greatest) activity, summed in doubles, leaves out.
  struct ActErr {
    double err = 0.0, size = 0.0;  // the errors of its products and sums, and the sum of their magnitudes
    double half = 0.0;             // half an ulp of each continuous bound that presolve derived, times its coefficient
    std::vector<double> res, hf;   // term by term: the product's error, its part of half
    void start(size_t len) {
      err = size = half = 0.0;
      res.assign(len, 0.0);
      hf.assign(len, 0.0);
    }
    void add(size_t k, double act, double a, double b, double term, bool derived) {
      const double p = prod_res(a, b), sum = act + term, e = sum_err(act, term, sum);
      res[k] = p;
      err += p + e;
      size += std::abs(p) + std::abs(e);
      if (a != 0.0 && b != 0.0 && std::abs(term) < 0x1p-900) size = kInf;  // underflow: p is not exact
      if (derived && b != 0.0) {
        hf[k] = 0.5 * std::abs(a) * (std::nextafter(std::abs(b), kInf) - std::abs(b));
        half += hf[k];
      }
    }
  };
  // implied_margin: v is propagate()'s implied upper or lower bound of column j, from row i's side (use_ub: the upper
  // one), its least (greatest) activity act and the column's own term k of it. Where relax_up would take an integer for
  // v that lies inside the exact implied bound: refused_ is set, and raw_, that bound rounded outward. An integer inside
  // by less than 1e-9 in every row of the column and in the objective is let pass (as dual_bound_row_eps does): the row
  // 0.3 x <= 0.9, in doubles, ends 1.9e-16 beyond 3.
  void check_integer(Index i, Index j, size_t k, double a, double v, double eps, bool upper, bool use_ub, double act,
                     double term, const ActErr& e) {
    const double r = std::round(v), d = upper ? r - v : v - r;
    if (!(d >= 0.0 && d < eps)) return;  // not an integer past v, or one that leaves v its margin
    // side - (the others' activity) - a r, without rounding: s + c.
    double s = use_ub ? rub_[i] : rlb_[i], c = 0.0, size = e.size;
    const auto add = [&](double x) {
      const double t = s + x, y = sum_err(s, x, t);
      c += y;
      size += std::abs(y);
      s = t;
    };
    const double p = a * r, pr = prod_res(a, r);
    add(-act);
    add(term);
    add(-p);
    const double rec = side_rounding(j, use_ub ? eub_[i] : -elb_[i]);
    if (rec > 0.0) add(use_ub ? rec : -rec);
    c += (e.res[k] - e.err) - pr;
    size += std::abs(e.res[k]) + std::abs(pr);
    const double room = use_ub ? s + c : -(s + c);  // how far inside the integer is, in the row's units
    // ... at most: with the rounding of the error sums themselves, and of the others' derived bounds.
    const double over = room + 0x1p-52 * static_cast<double>(2 * rows_[i].size() + 16) * size +
                        std::max(0.0, e.half - e.hf[k]);
    double most = std::max(1.0, std::abs(cost_[j]));
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx]) most = std::max(most, std::abs(x.val));
    }
    if (over <= 1e-9 * std::abs(a) / most) return;
    refused_ = true;
    raw_ = upper ? r + over / std::abs(a) : r - over / std::abs(a);  // infinite or NaN: not known
  }
  // The bound stored in place of the refused integer: raw_ a little widened, or v with its margin where that is tighter.
  // v becomes the value without the widening (what uraw_ / lraw_ record). Counts the bounds that the switch changes.
  double refused_bound(Index j, double& v, double eps, double carried, bool upper) {
    const double f = upper ? 1.0 : -1.0, m = eps + 1e-11 * std::abs(v), w0 = f * relax_up(f * v, m);
    const double x = raw_ + f * 1e-11 * std::abs(raw_);
    double w = v + f * m;
    if (f * x < f * w) w = x, v = raw_;
    const double old = upper ? ub_[j] : lb_[j];
    const auto gains = [&](double b) {
      return std::abs(b) <= kMaxContBound &&
             !(std::isfinite(old) && (f * (old - b) <= 1e-3 * std::max(1.0, std::abs(old)) ||
                                      (opt_.carry_gain && f * (b - old) + carried >= 0.0)));
    };
    if (w != w0 && (gains(w) || gains(w0))) {
      ++stats_.implied_margin;
      g_implied_margin.fetch_add(1, std::memory_order_relaxed);
      if (log_.verbosity() >= 4) {
        log_.log(4, "  implied bound: col %d %s %.17g, not %.17g (MILP_IMPLIED_MARGIN, computed %.17g, margin %.3g%s)\n",
                 j, upper ? "ub" : "lb", w, w0, v, m, gains(w) ? "" : "; no gain");
      }
    }
    return w;
  }

  // Applies an implied upper bound v (from a kept row): rounded for integers, only
  // significant improvements for continuous columns. eps: safety margin (generous for
  // integers; for continuous columns just above rounding error, since an LP solution
  // sitting on a relaxed bound would violate the row that implied it). carried: the row's
  // carried allowance in the column's units (carry_[i] / |a|; T-0132): a continuous column's
  // true value may lie that far beyond the bound, which its margin records (the bound itself
  // stays as it was; an integer's eps includes it). i, absa: the row and the size of its coefficient.
  int implied_ub(Index j, double v, double eps, double xtol, double carried, Index i, double absa) {
    if (is_int_[j]) {
      if (!(v < kBig)) return 0;
      v = std::floor(v + eps);
      if (v > ub_[j] - 0.5) return 0;
      return tighten(j, -kInf, v, xtol);
    }
    const double w = refused_ ? refused_bound(j, v, eps, carried, true) : relax_up(v, eps + 1e-11 * std::abs(v));
    if (!(std::abs(w) <= kMaxContBound)) return 0;
    if (std::isfinite(ub_[j]) && ub_[j] - w <= 1e-3 * std::max(1.0, std::abs(ub_[j]))) return 0;
    // The true point may lie carried beyond w: no gain when that reaches the old bound (carry_gain; T-0362).
    if (opt_.carry_gain && std::isfinite(ub_[j]) && w + carried >= ub_[j]) {
      ++stats_.carry_skipped;
      return 0;
    }
    // The widening, v's own rounding (within eps) and the row's carried allowance.
    cmargin_up_[j] = std::max(cmargin_up_[j], w - v + eps + carried);
    if (mround_) margin_took(j, false, margin_round(i, absa, v, w - v + eps, w - v + eps + carried));
    // agg_round_exact: outward of the exact bound where w is v relaxed by at least eps (not an integer just past v).
    // Or where v itself is not inward of it (prop_exact_: computed exactly, or its quotient rounded outward; w >= v).
    const bool outward = prop_exact_ || (prop_ok_ && w - v >= eps + 1e-13 * std::abs(v));
    const int ch = tighten_src(j, -kInf, w, xtol, kSrcOther, outward ? kSrcImplied : kSrcOther);
    if (ub_[j] == w) uwide_[j] = w, uraw_[j] = v;
    return ch;
  }

  int implied_lb(Index j, double v, double eps, double xtol, double carried, Index i, double absa) {
    if (is_int_[j]) {
      if (!(v > -kBig)) return 0;
      v = std::ceil(v - eps);
      if (v < lb_[j] + 0.5) return 0;
      return tighten(j, v, kInf, xtol);
    }
    const double w = refused_ ? refused_bound(j, v, eps, carried, false) : -relax_up(-v, eps + 1e-11 * std::abs(v));
    if (!(std::abs(w) <= kMaxContBound)) return 0;
    if (std::isfinite(lb_[j]) && w - lb_[j] <= 1e-3 * std::max(1.0, std::abs(lb_[j]))) return 0;
    if (opt_.carry_gain && std::isfinite(lb_[j]) && w - carried <= lb_[j]) {
      ++stats_.carry_skipped;
      return 0;
    }
    cmargin_lo_[j] = std::max(cmargin_lo_[j], v - w + eps + carried);
    if (mround_) margin_took(j, true, margin_round(i, absa, v, v - w + eps, v - w + eps + carried));
    const bool outward = prop_exact_ || (prop_ok_ && v - w >= eps + 1e-13 * std::abs(v));
    const int ch = tighten_src(j, w, kInf, xtol, outward ? kSrcImplied : kSrcOther, kSrcOther);
    if (lb_[j] == w) lwide_[j] = w, lraw_[j] = v;
    return ch;
  }

  // The value at which to fix continuous column j at its lower (upper) bound: the implied value without
  // propagation's margin while the bound is the widened one. Fixed at the widened bound, the column moved the rows
  // in which it has a large coefficient by that coefficient times the margin: 6.2500000000781872 for 6.25 times 1.4e4
  // left an empty row at 1.08e-6, 2.2500000000299583 times 1.45e6 one at 4.35e-5, where the point is at the implied
  // value (C1; since v0.5.0, default settings; T-0116).
  double fix_lb_value(Index j) const {
    return !is_int_[j] && lb_[j] == lwide_[j] ? std::min(lraw_[j], ub_[j]) : lb_[j];
  }
  double fix_ub_value(Index j) const {
    return !is_int_[j] && ub_[j] == uwide_[j] ? std::max(uraw_[j], lb_[j]) : ub_[j];
  }
  // implied_margin: whether a continuous column's bound is presolve's own and may be rounded inward. Not the model's,
  // and not one that implied_ub / implied_lb left there (they round outward with the switch).
  bool derived_bound(Index j, bool lower) const {
    if (is_int_[j]) return false;
    return lower ? lb_[j] != in_.col_lb[j] && lb_[j] != lwide_[j] : ub_[j] != in_.col_ub[j] && ub_[j] != uwide_[j];
  }

  // ---- reductions -----------------------------------------------------------

  // Fixed columns and empty columns.
  long long column_pass() {
    long long ch = 0;
    for (Index j = 0; j < n_ && status_ == PresolveStatus::Reduced; ++j) {
      if (!col_alive_[j]) continue;
      if (lb_[j] == ub_[j]) {
        fix_col(j, lb_[j]);
        ++ch;
      } else if (col_size_[j] == 0) {
        double v;
        if (cost_[j] > 0.0) {
          v = lb_[j];
        } else if (cost_[j] < 0.0) {
          v = ub_[j];
        } else {
          v = std::min(std::max(0.0, lb_[j]), ub_[j]);
        }
        if (!std::isfinite(v)) {
          status_ = PresolveStatus::Unbounded;
          log_.log(3, "Presolve: empty column %d is unbounded\n", j);
          return ch;
        }
        fix_col(j, v);
        ++ch;
      }
    }
    settle_fixed_sides();
    return ch;
  }

  // Empty rows and (optionally) singleton rows.
  long long row_pass(bool singletons) {
    long long ch = 0;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i]) continue;
      if (row_size_[i] == 0) {
        // The sides are what the steps left: an absolute feas_tol read their rounding at 1e12 (4.5e-5) and the
        // margins of the columns fixed in the row (1e-4 through a coefficient of 1.5e6) as infeasibility (since
        // v0.5.0, default settings; T-0116).
        const double tol = row_tol(i);
        if (rlb_[i] > tol || rub_[i] < -tol) {
          status_ = PresolveStatus::Infeasible;
          log_.log(3, "Presolve: empty row %d infeasible [%g, %g]\n", i, rlb_[i], rub_[i]);
          return ch;
        }
        remove_row(i);
        ++ch;
      } else if (singletons && row_size_[i] == 1) {
        Index j = -1;
        double a = 0.0;
        for (const Entry& e : rows_[i]) {
          if (col_alive_[e.idx]) {
            j = e.idx;
            a = e.val;
            break;
          }
        }
        // A continuous column with a tiny coefficient: the bound would be numerical noise; keep the row.
        if (!is_int_[j] && std::abs(a) < 1e-7) continue;
        charges_retake(i);
        double l = a > 0 ? rlb_[i] / a : rub_[i] / a;
        double u = a > 0 ? rub_[i] / a : rlb_[i] / a;
        // agg_round_exact: the classes of the bounds the row gives a continuous column. From an exact row, a quotient
        // on the outward side of the exact one (the remainder, exact, says which) is kSrcSingleton, one that may lie
        // inward by its half ulp kSrcSingletonIn; the quotients of any other row, kSrcSingletonIn.
        uint8_t cl = kSrcOther, cu = kSrcOther;
        if (track_ && !is_int_[j]) {
          cl = cu = kSrcSingletonIn;
          if (row_exact(i)) {
            const double sl = a > 0 ? rlb_[i] : rub_[i], su = a > 0 ? rub_[i] : rlb_[i];
            if (quotient_outward(sl, a, l, true)) cl = kSrcSingleton;
            if (quotient_outward(su, a, u, false)) cu = kSrcSingleton;
          }
        }
        // The row tolerates violations up to feas_tol, i.e. feas_tol / |a| in x, plus what the steps carried into its
        // sides: without it two singleton rows crossing by the rounding of sides at 2e9, or an integer bound
        // 1.000000134 rounded up to 2, were infeasible (since v0.5.0, default settings; T-0116).
        const double xtol = row_tol(i) / std::abs(a);
        if (is_int_[j]) {
          // Rounded with the row's tolerance (the row goes, its bound must imply it). Where that alone empties the
          // domain while the bound is integral within 1e-6 (the integrality tolerance propagation's rounding
          // allows), x = l is a feasible point: no verdict, the column takes the integer and the postsolve check
          // sees the row (13.898 x = 13.898078692 with x <= 1: x = 1.000000134 was rounded up to 2; T-0116).
          const double lr = std::ceil(l - xtol - 1e-12 * std::abs(l)), ur = std::floor(u + xtol + 1e-12 * std::abs(u));
          if (std::max(lr, lb_[j]) > std::min(ur, ub_[j])) {
            const double itol = std::max(1e-6, xtol);
            l = std::ceil(l - itol - 1e-12 * std::abs(l));
            u = std::floor(u + itol + 1e-12 * std::abs(u));
            if (std::max(l, lb_[j]) > std::min(u, ub_[j])) l = lr, u = ur;
          } else {
            l = lr, u = ur;
          }
        } else {
          // A new bound is the row's within its tolerance.
          if (l > lb_[j]) cmargin_lo_[j] = std::max(cmargin_lo_[j], xtol);
          if (u < ub_[j]) cmargin_up_[j] = std::max(cmargin_up_[j], xtol);
          if (mround_) {
            if (l > lb_[j]) margin_took(j, true, margin_round(i, std::abs(a), l, 0.0, xtol));
            if (u < ub_[j]) margin_took(j, false, margin_round(i, std::abs(a), u, 0.0, xtol));
          }
          // A side that the rounding of the steps left tighter than the exact side of the rows it stands for (elb_ /
          // eub_) gives the bound that much back; an equation's fix is kept (singleton_carry; T-0365). The margins
          // above stay: a point within the row's tolerance may lie xtol beyond the bound.
          // singleton_out: the same two bounds, neither inward of the exact quotient (lo, uo).
          const bool out = opt_.singleton_out && rlb_[i] < rub_[i];
          double lo = l, uo = u;
          if (out) {
            lo = quotient_out(a > 0 ? rlb_[i] : rub_[i], a, l, true);
            uo = quotient_out(a > 0 ? rub_[i] : rlb_[i], a, u, false);
            if (track_ && row_exact(i)) cl = cu = kSrcSingleton;
          }
          if (opt_.singleton_carry && rlb_[i] < rub_[i]) {
            // The exact lower side below, the exact upper side above (coef_err_range: x_j's own term at the bound).
            const double wl = side_gives(i, true, j, a > 0 ? l : u), wu = side_gives(i, false, j, a > 0 ? u : l);
            if (wl != 0.0 || wu != 0.0) {
              l -= (a > 0 ? wl : wu) / std::abs(a);
              u += (a > 0 ? wu : wl) / std::abs(a);
              if (out) {
                lo = widened_out(lo, a > 0 ? wl : wu, a, true);
                uo = widened_out(uo, a > 0 ? wu : wl, a, false);
              }
              ++stats_.singleton_carry;
              if (track_) cl = cu = kSrcSingletonIn;  // a rounded row (not exact): computed, not shown outward
            }
          }
          if (out) {
            // Counted where the step is another one than without the switch: a side that would have moved the
            // column's bound moves it elsewhere, or not at all.
            const int moved = (lo != l && l > lb_[j] ? 1 : 0) + (uo != u && u < ub_[j] ? 1 : 0);
            if (moved > 0) {
              stats_.singleton_out += moved;
              g_singleton_out.fetch_add(moved, std::memory_order_relaxed);
              if (std::max(l, lb_[j]) == std::min(u, ub_[j]) && std::max(lo, lb_[j]) < std::min(uo, ub_[j])) {
                ++stats_.singleton_out_open;
              }
              if (log_.verbosity() >= 4) {
                log_.log(4, "  singleton row %d: col %d [%.17g, %.17g] rounded outward to [%.17g, %.17g]\n", i, j, l, u,
                         lo, uo);
              }
            }
            l = lo, u = uo;
          }
        }
        if (log_.verbosity() >= 4) {
          log_.log(4, "  singleton row %d: %.17g * col %d in [%.17g, %.17g] (carried %g, rounding %g %g)\n", i, a, j,
                   rlb_[i], rub_[i], carry_[i], elb_[i], eub_[i]);
        }
        if (verr_ && !is_int_[j]) {
          if (std::isfinite(l)) val_ctx(true, l, quotient_err(i, a > 0, j, a, l));
          if (std::isfinite(u)) val_ctx(false, u, quotient_err(i, a < 0, j, a, u));
        }
        // singleton_int: an end of the column's domain misses the row: the row stays beside the bound.
        if (opt_.singleton_int && is_int_[j]) {
          const double nl = std::max(l, lb_[j]), nu = std::min(u, ub_[j]);
          if (nl < nu && (end_misses(i, true, j, a, nl, nu) || end_misses(i, false, j, a, nl, nu))) {
            singleton_kept(i, j, nl, nu);
            ch += tighten_src(j, l, u, xtol, cl, cu);
            continue;
          }
        }
        tighten_src(j, l, u, xtol, cl, cu);
        val_ctx_clear();
        remove_row(i);
        ++ch;
      }
    }
    return ch;
  }

  // singleton_int (PresolveOptions; T-0809): whether an end of integer column j's domain [l, u] misses the lower (upper)
  // side of the singleton row i, a x_j, by more than feas_tol beyond the side's recorded rounding: the row without its
  // tolerances (carry_), which row_pass() rounds the column's bounds with. The activity is one rounding off (fma).
  bool end_misses(Index i, bool lower, Index j, double a, double l, double u) {
    const double side = lower ? rlb_[i] : rub_[i];
    const double v = lower == (a > 0.0) ? l : u;  // the end nearest to missing that side
    if (!std::isfinite(side) || !std::isfinite(v)) return false;
    const double miss = lower ? std::fma(-a, v, side) : std::fma(a, v, -side);
    return miss > opt_.feas_tol + side_gives(i, lower, j, v);
  }
  // Counts row i once, the first time that it stays.
  void singleton_kept(Index i, Index j, double l, double u) {
    if (single_kept_.empty()) single_kept_.assign(static_cast<size_t>(m_), 0);
    if (single_kept_[i]) return;
    single_kept_[i] = 1;
    ++stats_.singleton_int;
    g_singleton_int.fetch_add(1, std::memory_order_relaxed);
    if (log_.verbosity() >= 4) {
      log_.log(4, "  singleton row %d kept: col %d in [%.17g, %.17g] misses it (MILP_SINGLETON_INT)\n", i, j, l, u);
    }
  }

  // prop_side_carry (PresolveOptions; T-0520): by how much propagate() widens a row's side before it bounds column j,
  // given how far the exact side lies beyond the stored one (tight: eub_, or -elb_). Continuous columns only.
  double side_rounding(Index j, double tight) const {
    return opt_.prop_side_carry && !is_int_[j] && std::isfinite(tight) ? std::max(tight, 0.0) : 0.0;
  }

  // forcing_exact (PresolveOptions; T-0706): the slack that row i's least (force_min) or greatest activity leaves it,
  // without the rounding of the products, of the sums and of the side (the exact side where that lies further out). A
  // continuous column's bound that is not the model's own is itself rounded, by half an ulp, and the slack may be that
  // much larger: x <= 4626677542.875 / 1.53125 is stored 2.2e-7 low, and 3.0625 x + 1.3e-6 y = 9253355085.75 with y <=
  // 0.2 then has the slack -4.2e-7, 2.6e-7 at the exact bound (T-0693's chain 1742).
  double forcing_slack(Index i, bool force_min) const {
    double act = 0.0, err = 0.0, bound_err = 0.0;
    for (const Entry& e : rows_[i]) {
      if (!col_alive_[e.idx]) continue;
      const bool at_lb = (e.val > 0) == force_min;
      const double b = at_lb ? lb_[e.idx] : ub_[e.idx];
      const double term = e.val * b;
      const double sum = act + term;
      err += prod_res(e.val, b) + sum_err(act, term, sum);
      act = sum;
      if (!is_int_[e.idx] && b != (at_lb ? in_.col_lb : in_.col_ub)[e.idx]) {
        const double size = std::abs(b);
        bound_err += 0.5 * std::abs(e.val) * (std::nextafter(size, kInf) - size);
      }
    }
    const double side = force_min ? rub_[i] : rlb_[i];
    const double gap = side - act;
    const double exact = gap + (sum_err(side, -act, gap) - err);
    const double out = force_min ? eub_[i] : -elb_[i];
    return (force_min ? exact : -exact) + bound_err + (std::isfinite(out) ? std::max(out, 0.0) : 0.0);
  }

  // row_infeas_abs (PresolveOptions; T-0726): whether the problem this presolve was given has no point within the
  // tolerance, as far as its rows show by propagation. Every row and every continuous bound is relaxed by feas_tol and
  // 6 ulp of the row's largest term (the check of an answer takes 1e-6 + 4 ulp; the rest covers the arithmetic here),
  // the integers are exact, and each implied bound is rounded outward: the boxes keep every such point, so an empty one
  // is a proof. It starts from the given problem, not from the present one: how far a point within the tolerance may
  // lie beyond a bound that presolve derived is not recorded (0.001 x = y <= 1000 gives x <= 1e6, and x = 1e6 + 1e-3 is
  // within it: 3 x + w >= 3000001.002 with w <= 1 was called infeasible for an OPTIMAL answer).
  bool infeasible_beyond_tolerance() const {
    constexpr int kRounds = 20;
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    const auto tol = [&](double size) { return opt_.feas_tol + 6.0 * kEps * size; };
    const SparseMatrix by_row = in_.A.transpose();
    const std::vector<char>& integer = in_.is_int;
    const Index nrows = in_.num_rows(), ncols = in_.num_cols();
    std::vector<double> lo = in_.col_lb, hi = in_.col_ub;
    for (Index j = 0; j < ncols; ++j) {  // an infinite bound stays so
      lo[j] = integer[j] ? std::ceil(lo[j] - 1e-6) : lo[j] - tol(std::abs(lo[j]));
      hi[j] = integer[j] ? std::floor(hi[j] + 1e-6) : hi[j] + tol(std::abs(hi[j]));
    }
    for (int round = 0; round < kRounds && !halted(); ++round) {
      work::add(kPresolveRoundWork * (static_cast<long long>(by_row.nnz()) + nrows + ncols));
      bool moved = false;
      for (Index i = 0; i < nrows; ++i) {
        for (const double f : {1.0, -1.0}) {  // f (a x) <= side
          const double side = f > 0 ? in_.row_ub[i] : -in_.row_lb[i];
          if (!std::isfinite(side)) continue;
          double act = 0.0, err = 0.0, big = std::abs(side);  // the least activity is act + err
          Index open = -1;  // the entry without a finite least term
          int nopen = 0;
          for (Index p = by_row.begin(i); p < by_row.end(i) && nopen < 2; ++p) {
            const double a = f * by_row.value[p];
            if (a == 0.0) continue;
            const double b = a > 0 ? lo[by_row.index[p]] : hi[by_row.index[p]];
            if (!std::isfinite(b)) {
              open = p, ++nopen;
              continue;
            }
            const double term = a * b, sum = act + term;
            err += prod_res(a, b) + sum_err(act, term, sum);
            act = sum;
            big = std::max(big, std::abs(term));
          }
          if (nopen > 1) continue;
          const double gap = side - act;
          const double room = gap + (sum_err(side, -act, gap) - err) + tol(big);
          if (!std::isfinite(room)) continue;  // overflow
          if (nopen == 0 && room < 0.0) return true;
          const Index first = nopen > 0 ? open : by_row.begin(i), last = nopen > 0 ? open + 1 : by_row.end(i);
          for (Index p = first; p < last; ++p) {
            const Index j = by_row.index[p];
            const double a = f * by_row.value[p];
            if (a == 0.0) continue;
            double& cur = a > 0 ? hi[j] : lo[j];  // the row bounds it: a x_j <= room + x_j's least term
            const double least = nopen > 0 ? 0.0 : a * (a > 0 ? lo[j] : hi[j]);
            double v = (room + least + 4.0 * kEps * (std::abs(room) + std::abs(least))) / a;
            v += (a > 0 ? kEps : -kEps) * std::abs(v);
            if (integer[j]) v = a > 0 ? std::floor(v + 1e-6) : std::ceil(v - 1e-6);
            const double gain = a > 0 ? cur - v : v - cur;
            if (!(gain > (integer[j] ? 0.0 : 1e-6 * std::max(1.0, std::abs(v))))) continue;
            cur = v;
            moved = true;
            if (lo[j] > hi[j]) return true;
          }
        }
      }
      if (!moved) break;
    }
    return false;
  }

  // What a forcing row's slack s leaves its columns (propagate): whether the row may still fix them all, and the
  // column that takes the slack (price_col, fixed price_move off its bound), with the objective (loss) that the others
  // may still give up for it. count: into the stats.
  struct ForcingCheck {
    bool forced = true;
    Index price_col = -1;
    double price_move = 0.0;
    double loss = 0.0;
  };
  ForcingCheck forcing_check(Index i, bool force_min, double s, bool count) {
    const auto& r = rows_[i];
    ForcingCheck fc;
    // The move also stays within feas_tol in the column's other rows: s / |a_ij| times its largest coefficient
    // there. x + y >= 999.9999991 (x <= 1, y <= 999) forced x = 1 where the point has x = 0.9999991, 1e5 x + w <=
    // 100000.95 then held w = 1 only at the point, and the optimum -0.001 became 0.999 (R3; since v0.5.0, default
    // settings; T-0116). Integer columns cannot move by s / |a_ij| <= feas_tol. The allowance the row carries
    // (carry_) is room too: the true point may miss the row by that much, so an integer column whose |a_ij| the
    // room reaches may be a unit off its bound (no forcing then), and a continuous column carry_ / |a_ij| (its
    // margin, charged to its other rows when it is removed; T-0132).
    const double room = std::max(s, 0.0) + carry_[i];
    for (const Entry& e : r) {
      const Index j = e.idx;
      if (!col_alive_[j]) continue;
      if (is_int_[j]) {
        if (room >= (1.0 - 1e-6) * std::abs(e.val)) fc.forced = false;
      } else if (s > 0.0) {
        double cmax = 0.0;
        for (const Entry& c : cols_[j]) {
          if (row_alive_[c.idx]) cmax = std::max(cmax, std::abs(c.val));
        }
        if (s * cmax > opt_.feas_tol * std::abs(e.val)) fc.forced = false;
      }
      if (!fc.forced) return fc;
    }
    // The slack's price. A continuous column j that the point puts at a bound could be up to t_j = min(s / |a_j|,
    // its range) off it, and where its cost wants that move the objective loses |c_j| t_j: forcing
    // -7505.73 y + v <= 77825.52157902901 (y binary) with s = 7.95e-8 put v (cost -1762.8) at its lower bound, and
    // the optimum was 1.4e-4 worse (scaled_tight_row 1077003 #6988; T-0139). The column with the largest price
    // per unit of slack, |c_j| / |a_j|, takes the slack when the row is its only one: it is fixed at bound + t_j,
    // where the row is exact, which is the optimum given the others at their bounds. What is left of the slack
    // may cost the other columns at most the sum of their |c_j| t_j: beyond 1e-6 (the least an objective's
    // tolerance 1e-6 max(1, |z|) can be) the row is not forced. MILP_PRESOLVE_OFF=forcing_price: the old rule.
    if (opt_.forcing_price && s > 0.0) {
      double best = 0.0;
      for (const Entry& e : r) {
        const Index j = e.idx;
        if (!col_alive_[j] || is_int_[j] || e.val == 0.0 || !(ub_[j] > lb_[j])) continue;
        const bool at_lb = (e.val > 0) == force_min;
        if (at_lb ? !(cost_[j] < 0.0) : !(cost_[j] > 0.0)) continue;  // the move away from the bound costs
        const double ratio = std::abs(cost_[j]) / std::abs(e.val);
        if (ratio > best) best = ratio, fc.price_col = j;
      }
      double left = s;
      if (fc.price_col >= 0) {
        if (col_size_[fc.price_col] == 1) {
          double a = 0.0;
          for (const Entry& e : r) {
            if (e.idx == fc.price_col) a = std::abs(e.val);
          }
          fc.price_move = std::min(s / a, ub_[fc.price_col] - lb_[fc.price_col]);
          left = std::max(0.0, s - a * fc.price_move);
        } else {
          fc.price_col = -1;
        }
      }
      for (const Entry& e : r) {
        const Index j = e.idx;
        if (!col_alive_[j] || is_int_[j] || e.val == 0.0 || j == fc.price_col || !(ub_[j] > lb_[j])) continue;
        const bool at_lb = (e.val > 0) == force_min;
        if (at_lb ? !(cost_[j] < 0.0) : !(cost_[j] > 0.0)) continue;
        fc.loss += std::abs(cost_[j]) * std::min(left / std::abs(e.val), ub_[j] - lb_[j]);
      }
      if (fc.loss > 1e-6) {
        if (count) ++stats_.forcing_kept;
        fc.forced = false;
        return fc;
      }
    }
    // The slack's price in other rows (forcing_locks; T-0371). A continuous column held at its bound gives up t_j =
    // min(s / |a_j|, its range), and the price above sees only its own cost: where another row wants that move, the
    // row has to be met by its other columns at their cost. 1.33 b + x <= 424440.16 with b = 1 left x a range of
    // 4.1e-8, forcing put x at its lower bound, and the row x + 0.00024 w - ... >= 8926266.6 paid for it with w at
    // 159 / 0.00024 = 6.6e5 a unit: 0.027 of an objective of 930 (scaled_tight_row 3000003 #7698; one ulp of a
    // side of 9.5e8 in scaled_slack 3840002 #10173). Such a row is not forced (propagation bounds its columns):
    // the multiplier is not known here. A move of at most 1e-12 in the other row is rounding and may go.
    // With 2 the slack is the one at the values the columns would be fixed at (fix_lb_value / fix_ub_value): a
    // bound that propagation widened by its margin (1e-11 of it and more) leaves the row a slack of that margin,
    // which is none of the model's and which the fixing takes back. v <= 0.1 from one row, widened to
    // 0.100000000005, and v >= 0.1 from the next kept 27 rows of rocI-4-11 for 5e-12 to 1.5e-11 each, at 2.3
    // times the work (T-0431). The two cases above have their slack in the model's own numbers.
    // With 3 a move of at most 1e-9 in the other row may go too (T-0493): probing's bounds leave slacks of 2e-11 to
    // 3.6e-10 that are its margin, which 2 does not see, and kept 8 rows of irish-electricity for them (T-0492).
    // The wrong answers the rule cures need the limit at 3e-8 or less (1e-7 loses two of the three).
    if (opt_.forcing_locks > 0) {
      const double least_move = opt_.forcing_locks >= 3 ? 1e-9 : 1e-12;
      if (opt_.forcing_locks >= 2) {
        for (const Entry& e : r) {
          const Index j = e.idx;
          if (!col_alive_[j] || is_int_[j]) continue;
          const bool at_lb = (e.val > 0) == force_min;
          s -= std::abs(e.val) * (at_lb ? fix_lb_value(j) - lb_[j] : ub_[j] - fix_ub_value(j));
        }
      }
      for (size_t k = 0; s > 0.0 && k < r.size(); ++k) {
        const Index j = r[k].idx;
        if (!col_alive_[j] || is_int_[j] || j == fc.price_col || r[k].val == 0.0 || !(ub_[j] > lb_[j])) continue;
        const bool at_lb = (r[k].val > 0) == force_min;
        const double t = std::min(s / std::abs(r[k].val), ub_[j] - lb_[j]);
        for (const Entry& c : cols_[j]) {
          if (c.idx == i || !row_alive_[c.idx] || !(std::abs(c.val) * t > least_move)) continue;
          // At its lower bound x_j lowers the row's activity for c > 0 (its lower side pays), raises it for c < 0.
          if (std::isfinite((c.val > 0) == at_lb ? rlb_[c.idx] : rub_[c.idx])) {
            if (log_.verbosity() >= 4) {
              log_.log(4, "  forcing row %d (slack %g) kept: row %d locks col %d\n", i, s, c.idx, j);
            }
            if (count) ++stats_.forcing_locked;
            fc.forced = false;
            return fc;
          }
        }
      }
    }
    return fc;
  }

  // Activity-based bound tightening, redundant and forcing rows.
  long long propagate() {
    long long ch = 0;
    std::vector<double> lo, hi;  // per-entry min/max contribution (snapshot)
    std::vector<char> lo_inf, hi_inf;
    const bool margin_on = opt_.implied_margin;
    ActErr emin, emax;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i]) continue;
      if (opt_.fixed_side_exact) ch += fix_row_columns(i);
      if (row_size_[i] == 0) continue;
      charges_retake(i);
      const auto& r = rows_[i];
      const size_t len = r.size();
      lo.assign(len, 0.0);
      hi.assign(len, 0.0);
      lo_inf.assign(len, 0);
      hi_inf.assign(len, 0);
      double minact = 0.0, maxact = 0.0, mag = 0.0, amin = kInf;
      int nmin_inf = 0, nmax_inf = 0;
      // agg_round_exact: whether each activity is the exact sum of exact products over sides that are not inward
      // (ExactAct; an implied bound's exact case, implied_exact): the terms that are not, and whether the sums are.
      ExactAct xmin, xmax;
      if (margin_on) emin.start(len), emax.start(len);
      for (size_t k = 0; k < len; ++k) {
        const Index j = r[k].idx;
        if (!col_alive_[j]) continue;
        const double a = r[k].val;
        amin = std::min(amin, std::abs(a));
        const double bl = a > 0 ? lb_[j] : ub_[j];
        const double bh = a > 0 ? ub_[j] : lb_[j];
        if (small_bound(bl)) {
          lo[k] = a * bl;
          if (track_) xmin.add(k, minact, lo[k], exact_product(a, bl, lo[k]) && outward_src(side_src(j, a > 0)));
          if (margin_on) emin.add(k, minact, a, bl, lo[k], derived_bound(j, a > 0));
          minact += lo[k];
          mag += std::abs(lo[k]);
        } else {
          lo_inf[k] = 1;
          ++nmin_inf;
        }
        if (small_bound(bh)) {
          hi[k] = a * bh;
          if (track_) xmax.add(k, maxact, hi[k], exact_product(a, bh, hi[k]) && outward_src(side_src(j, a < 0)));
          if (margin_on) emax.add(k, maxact, a, bh, hi[k], derived_bound(j, a < 0));
          maxact += hi[k];
          mag += std::abs(hi[k]);
        } else {
          hi_inf[k] = 1;
          ++nmax_inf;
        }
      }
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      double scale = 1.0;
      if (has_lb) scale = std::max(scale, std::abs(rlb_[i]));
      if (has_ub) scale = std::max(scale, std::abs(rub_[i]));
      const double tol = opt_.feas_tol * scale + 1e-12 * mag + carry_[i];
      if ((has_ub && nmin_inf == 0 && minact > rub_[i] + tol) || (has_lb && nmax_inf == 0 && maxact < rlb_[i] - tol)) {
        status_ = PresolveStatus::Infeasible;
        log_.log(3, "Presolve: row %d infeasible (activity [%g, %g], bounds [%g, %g])\n", i, minact, maxact, rlb_[i],
                 rub_[i]);
        return ch;
      }
      const double rtol = kRedundantTol * scale;
      // row_infeas_abs: a miss between the row's tolerance and that of the test above, which grows with the side. -3 x -
      // b >= -6266416 with x = 2088807 fixed and b binary is missed by 5 (6.3 are allowed there), read as forcing below
      // (a violated side has no slack) and was removed (scaled_random 6833002 #3747 of T-0683's fuzz; T-0726). The
      // first such row of a presolve asks for a proof from the given problem; without one all goes on as without the
      // switch.
      if (opt_.row_infeas_abs && stats_.row_infeas_open == 0) {
        const double miss = std::max(has_ub && nmin_inf == 0 ? minact - rub_[i] : -kInf,
                                     has_lb && nmax_inf == 0 ? rlb_[i] - maxact : -kInf);
        if (miss > row_tol(i) + 4.0 * std::numeric_limits<double>::epsilon() * mag) {
          const bool proven = infeasible_beyond_tolerance();
          log_.log(3, "Presolve: row %d missed by %g, over %g (activity [%.17g, %.17g], bounds [%.17g, %.17g]); %s "
                   "(MILP_ROW_INFEAS_ABS)\n", i, miss, row_tol(i), minact, maxact, rlb_[i], rub_[i],
                   proven ? "infeasible" : "not proven from the given problem");
          if (proven) {
            status_ = PresolveStatus::Infeasible;
            ++stats_.row_infeas_abs;
            g_row_infeas_abs.fetch_add(1, std::memory_order_relaxed);
            return ch;
          }
          ++stats_.row_infeas_open;
        }
      }
      // A side is redundant when no point within the bounds misses it by more than red_tol. The relative 1e-9 is 2 at
      // a side of 2e9, and the postsolve check is absolute: 19715 aj - 19715 ay + 5.115 (az + av) <= 2e9 with aj = 0
      // has maxact 2e9 + 0.287, and with it gone av went to its upper bound, missing the row by 0.269 (presolved
      // optimum -18.94 against -0.3910; scaled_tight_row 1430001 #11391). MILP_REDUNDANT_ABS caps it at 1e-2 of
      // feas_tol (1e-8 by default; PresolveOptions::redundant_abs; T-0165, T-0240). A cap at feas_tol itself let
      // r0 go after a dual aggregation with its activity 1e-6 above the side; the answer missed it by 3.9e-8, worth
      // 0.003 of the objective at r0's multiplier 7.8e4 (scaled_tight_row 2165003 #4599).
      const double red_tol = opt_.redundant_abs ? std::min(rtol, 1e-2 * opt_.feas_tol) : rtol;
      const bool low_red = !has_lb || (nmin_inf == 0 && minact >= inner_side(i, true) - red_tol);
      const bool up_red = !has_ub || (nmax_inf == 0 && maxact <= inner_side(i, false) + red_tol);
      if (low_red && up_red) {
        if (log_.verbosity() >= 4) log_.log(4, "  row %d redundant\n", i);
        remove_row(i);
        ++ch;
        continue;
      }
      // Forcing rows: the only (near-)feasible point puts every column at one bound. Fixing them takes away the
      // slack s the row has left, and with it every point where a column j is up to s / |a_j| off its bound: s
      // must be within the feasibility tolerance both for the row and for each column. rtol alone (1e-9 of the
      // side) left s = 0.05 at a side of 1e8, and 0.01 b <= 0.05 let the binary b be 1: fixing b = 0 cut off the
      // optimum (wrong since v0.5.0, default settings; T-0106's forcing1, T-0101).
      const double ftol = std::min(rtol, opt_.feas_tol * std::min(1.0, amin));
      bool force_min = has_ub && nmin_inf == 0 && minact >= rub_[i] - ftol;
      bool force_max = has_lb && nmax_inf == 0 && maxact <= rlb_[i] + ftol;
      // What the slack leaves the columns decides too, and which of them takes it (forcing_check).
      ForcingCheck fc;
      if (force_min || force_max) {
        const double s = force_min ? rub_[i] - minact : maxact - rlb_[i];
        fc = forcing_check(i, force_min, s, true);
        // forcing_exact: both tests again with the slack free of rounding. 6.65625 x + 5.96e-8 y = 763592954.625 with
        // x <= 763592954.625 / 6.65625 and y <= 1 has s = 0 in doubles, 6.4e-8 exactly: forced, y went to 1 where y
        // = 0 is feasible and the optimum 0 became 1 (T-0693's chain 981; T-0706). Of a row still forced the column
        // that takes the slack moves further only where the objective would give up more than 1e-6 otherwise: an
        // ordinary row's slack is 1e-17, and its columns stay at their bounds.
        // forcing_count without it: such a row is counted and forced all the same.
        if (fc.forced && (opt_.forcing_exact || opt_.forcing_count)) {
          const double sx = forcing_slack(i, force_min);
          if (sx > s) {
            const ForcingCheck fx = forcing_check(i, force_min, sx, false);
            const bool kept = sx > ftol || !fx.forced;
            const bool moved = !kept && fx.price_col >= 0 &&
                               fx.loss + std::abs(cost_[fx.price_col]) * (fx.price_move - fc.price_move) > 1e-6;
            if ((kept || moved) && !opt_.forcing_exact) {
              ++stats_.forcing_short;
            } else if (kept || moved) {
              fc = fx;
              fc.forced = moved;
              ++(kept ? stats_.forcing_exact_kept : stats_.forcing_exact_moved);
              g_forcing_exact.fetch_add(1, std::memory_order_relaxed);
              if (log_.verbosity() >= 4) {
                log_.log(4, "  forcing row %d %s: slack %g, %g in doubles, limit %g (MILP_FORCING_EXACT)\n", i,
                         kept ? "kept" : "priced", sx, s, ftol);
              }
            }
          }
        }
      }
      const Index price_col = fc.price_col;
      const double price_move = fc.price_move;
      if ((force_min || force_max) && fc.forced) {
        // dominated_carry_round: the slack that the row leaves the columns is none of its tolerance.
        const double slack = mround_ ? std::max(force_min ? rub_[i] - minact : maxact - rlb_[i], 0.0) : 0.0;
        for (const Entry& e : r) {
          const Index j = e.idx;
          if (!col_alive_[j]) continue;
          if (ub_[j] != lb_[j]) ++stats_.bound_changes;
          const bool at_lb = (e.val > 0) == force_min;
          double v = at_lb ? fix_lb_value(j) : fix_ub_value(j);  // C1
          if (j == price_col) {
            // The row exact at the point: the move from the bound the activity used (lb_ or ub_, not the raw one).
            v = at_lb ? std::min(std::max(v, lb_[j] + price_move), ub_[j])
                      : std::max(std::min(v, ub_[j] - price_move), lb_[j]);
            ++stats_.forcing_moved;
            if (log_.verbosity() >= 4) log_.log(4, "  forcing row %d: col %d at %.17g (slack's price)\n", i, j, v);
          }
          settle_margin(j, at_lb);
          if (!is_int_[j] && e.val != 0.0) {
            const double carried = carry_[i] / std::abs(e.val);
            cmargin_lo_[j] = std::max(cmargin_lo_[j], carried);
            cmargin_up_[j] = std::max(cmargin_up_[j], carried);
            if (mround_) {
              // (v is a bound of the column's: no quotient)
              const double round = margin_round(i, std::abs(e.val), 0.0, slack / std::abs(e.val), carried);
              margin_took(j, true, round);
              margin_took(j, false, round);
            }
          }
          src_fix(j, v, at_lb);
          if (j != price_col) val_fix(j, v, at_lb);  // (that one is in no other row: its value goes into no side)
          lb_[j] = ub_[j] = v;
        }
        remove_row(i);
        ++ch;
        continue;
      }
      if (low_red && has_lb) {
        rlb_[i] = -kInf;
        ++ch;
      }
      if (up_red && has_ub) {
        rub_[i] = kInf;
        ++ch;
      }
      if (!opt_.bound_tightening) continue;
      const bool use_ub = std::isfinite(rub_[i]) && nmin_inf <= 1;
      const bool use_lb = std::isfinite(rlb_[i]) && nmax_inf <= 1;
      if (!use_ub && !use_lb) continue;
      if (log_.verbosity() >= 4) log_.log(4, "  propagate row %d [%.17g, %.17g] act [%.17g, %.17g] len %d\n", i, rlb_[i], rub_[i], minact, maxact, (int)len);
      // agg_round_exact: an implied bound is outward of the exact one when the row's stored form differs from the exact
      // by its record only and v's rounding stays well inside eps (aggregate() has the argument; at most 4096 terms).
      const bool prop_trusted = track_ && len <= 4096 && row_trusted(i);
      // fixed_value_err: both activities in full over the bounds that minact and maxact read, before the loop moves any.
      const bool errs = verr_ && std::any_of(r.begin(), r.end(),
                                             [&](const Entry& e) { return col_alive_[e.idx] && !is_int_[e.idx]; });
      if (errs && use_ub) act_record(i, true, act_min_);
      if (errs && use_lb) act_record(i, false, act_max_);
      for (size_t k = 0; k < len && status_ == PresolveStatus::Reduced; ++k) {
        const Index j = r[k].idx;
        if (!col_alive_[j]) continue;
        const double a = r[k].val;
        const double absa = std::abs(a);
        // The row's tolerance in x_j's units, with the allowance the row carries (carry_, T-0116): the true point
        // may miss the row by that much, and so lie that far beyond the implied bound. An integer's bound is
        // rounded across it, not into it: row 5 of the scaled fuzz case sparsify 1077002 #11164 carried 0.038
        // from aggregating x1 out of an equation at 7.2e8 (37732 times its 3.5e-8 at the optimum); with a = 0.0232
        // it implied x6 <= 137.9..., rounded to 137 with feas_tol alone, while row 0 said x6 = 138: INFEASIBLE
        // for the optimum -14 (T-0132).
        const double carried = carry_[i] / absa;
        const double xtol = opt_.feas_tol * scale / absa + carried;
        const double eps_fp = 1e-12 * (mag + scale) / absa;
        const double eps = is_int_[j] ? std::max(1e-6, xtol) + eps_fp : eps_fp;
        if (use_ub && (nmin_inf == 0 || lo_inf[k])) {
          // a x_j <= rub - (min activity of the others)
          const double res = nmin_inf == 0 ? minact - lo[k] : minact;
          const double rec = side_rounding(j, eub_[i]);
          const double v = ((rec > 0.0 ? rub_[i] + rec : rub_[i]) - res) / a;
          prop_ok_ = prop_trusted && eub_[i] - rec <= 0.25e-12 * (mag + scale);  // the side's inward rounding
          prop_exact_ = track_ && !is_int_[j] &&
                        implied_exact(i, k, a, rub_[i], minact, lo[k], nmin_inf == 0, xmin, v, a < 0);
          if (margin_on && !is_int_[j]) check_integer(i, j, k, a, v, eps, a > 0, true, minact, lo[k], emin);
          // (the exact bound by v and its error: also where a refused integer stores another value than v)
          if (verr_ && !is_int_[j]) val_ctx(a < 0, v, implied_bound_err(i, false, act_min_, k, a, v));
          const int c = a > 0 ? implied_ub(j, v, eps, xtol, carried, i, absa) : implied_lb(j, v, eps, xtol, carried, i, absa);
          prop_ok_ = prop_exact_ = refused_ = false;
          val_ctx_clear();
          if (c > 0 && rec > 0.0) ++stats_.prop_side_carry;
          ch += c;
        }
        if (status_ != PresolveStatus::Reduced) break;
        if (use_lb && (nmax_inf == 0 || hi_inf[k])) {
          // a x_j >= rlb - (max activity of the others)
          const double res = nmax_inf == 0 ? maxact - hi[k] : maxact;
          const double rec = side_rounding(j, -elb_[i]);
          const double v = ((rec > 0.0 ? rlb_[i] - rec : rlb_[i]) - res) / a;
          prop_ok_ = prop_trusted && -elb_[i] - rec <= 0.25e-12 * (mag + scale);
          prop_exact_ = track_ && !is_int_[j] &&
                        implied_exact(i, k, a, rlb_[i], maxact, hi[k], nmax_inf == 0, xmax, v, a > 0);
          if (margin_on && !is_int_[j]) check_integer(i, j, k, a, v, eps, a < 0, false, maxact, hi[k], emax);
          if (verr_ && !is_int_[j]) val_ctx(a > 0, v, implied_bound_err(i, true, act_max_, k, a, v));
          const int c = a > 0 ? implied_lb(j, v, eps, xtol, carried, i, absa) : implied_ub(j, v, eps, xtol, carried, i, absa);
          prop_ok_ = prop_exact_ = refused_ = false;
          val_ctx_clear();
          if (c > 0 && rec > 0.0) ++stats_.prop_side_carry;
          ch += c;
        }
      }
    }
    return ch;
  }

  // GCD tightening: in a row of integer columns with integral coefficients (|a| <= 1e9), the activity is a
  // multiple of g = gcd(a): the sides are rounded to multiples of g (an equation with b not divisible by g is
  // infeasible).
  long long gcd_tightening() {
    long long ch = 0;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || row_size_[i] < 1) continue;
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (!has_lb && !has_ub) continue;
      long long g = 0;
      for (const Entry& e : rows_[i]) {
        if (!col_alive_[e.idx]) continue;
        const double a = std::abs(e.val);
        if (!is_int_[e.idx] || a > 1e9 || a != std::round(a)) {
          g = -1;
          break;
        }
        long long x = static_cast<long long>(a), y = g;
        while (y != 0) {
          const long long t = x % y;
          x = y;
          y = t;
        }
        g = x;
      }
      if (g <= 1) continue;
      const double gd = static_cast<double>(g);
      bool changed = false;
      // Also a multiple within feas_tol beyond a side replaces it: a side just short of one by round-off of earlier
      // steps (14.9999999999972 for 15) would otherwise stay while the other is rounded past it (lb 15 > ub). Plus
      // what the steps carried into the sides (T-0116).
      const double tol = row_tol(i);
      if (has_ub && std::abs(rub_[i]) < 1e12) {
        const double v = gd * std::floor((rub_[i] + tol) / gd);
        if (v != rub_[i]) {
          rub_[i] = v, eub_[i] = 0.0, changed = true;  // a multiple of g: the rounding left it
          charges_clear(i, false);
        }
      }
      if (has_lb && std::abs(rlb_[i]) < 1e12) {
        const double v = gd * std::ceil((rlb_[i] - tol) / gd);
        if (v != rlb_[i]) {
          rlb_[i] = v, elb_[i] = 0.0, changed = true;
          charges_clear(i, true);
        }
      }
      if (rlb_[i] > rub_[i]) {
        status_ = PresolveStatus::Infeasible;
        log_.log(3, "Presolve: row %d has no integral solution (gcd %lld)\n", i, g);
        return ch;
      }
      if (changed) {
        ++stats_.coef_changes;
        ++ch;
      }
    }
    return ch;
  }

  // Integer columns whose values are all congruent modulo a divisor. In an equation over integer columns with
  // integral coefficients, let G be the gcd of the coefficients of the columns other than x_j: if |a_j| divides
  // G, then x_j is congruent to b / a_j modulo g = G / |a_j|. For g >= 2 the column is replaced by
  // x_j = g x' + r (x' integer, in the same place): its range shrinks by the factor g, and rows in which it
  // stands opposite other integers become divisible, which probing and the gcd rule use. Repeated: a rescaled
  // column changes the gcd of its other equations. traininstance6: the value columns of three 501-member one-of
  // groups are sums of terms 10 (a - b); as 10 x' the groups lose the 450 members that are no multiple of 10 to
  // probing (presolved 2804 x 1172 -> 1909 x 272).
  long long int_divisors() {
    constexpr double kMaxCoef = 1e9;
    constexpr long long kMaxDivisor = 1000000;
    auto gcd = [](long long x, long long y) {
      while (y != 0) {
        const long long t = x % y;
        x = y;
        y = t;
      }
      return x;
    };
    long long total = 0, work = 0;
    long long nnz = 0;
    for (Index i = 0; i < m_; ++i) nnz += row_alive_[i] ? row_size_[i] : 0;
    const long long limit = 20 * nnz + 100000;
    std::vector<long long> coef, pre;
    std::vector<Index> col;
    for (int sweep = 0; sweep < 20 && status_ == PresolveStatus::Reduced && work < limit; ++sweep) {
      long long ch = 0;
      for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced && work < limit; ++i) {
        if (!row_alive_[i] || row_size_[i] < 2 || rlb_[i] != rub_[i]) continue;
        const double b = rub_[i];
        if (std::abs(b) > 1e12 || b != std::round(b)) continue;
        coef.clear();
        col.clear();
        bool ok = true, wide = false;
        for (const Entry& e : rows_[i]) {
          if (!col_alive_[e.idx]) continue;
          const double a = std::abs(e.val);
          if (!is_int_[e.idx] || a > kMaxCoef || a != std::round(a) || a == 0.0) {
            ok = false;
            break;
          }
          coef.push_back(static_cast<long long>(e.val));
          col.push_back(e.idx);
          wide = wide || ub_[e.idx] - lb_[e.idx] > 1.5;
        }
        work += static_cast<long long>(coef.size()) + 1;
        if (!ok || !wide || coef.size() < 2) continue;
        const size_t len = coef.size();
        // pre[k]: gcd of the coefficients before k; suf: of those after k.
        pre.assign(len + 1, 0);
        for (size_t k = 0; k < len; ++k) pre[k + 1] = gcd(std::abs(coef[k]), pre[k]);
        long long suf = 0;
        for (size_t k = len; k-- > 0; suf = gcd(std::abs(coef[k]), suf)) {
          const Index j = col[k];
          if (ub_[j] - lb_[j] < 1.5) continue;  // binaries and fixed columns: nothing to gain
          const long long a = std::abs(coef[k]);
          const long long G = gcd(pre[k], suf);
          if (G == 0 || G % a != 0 || G / a < 2 || G / a > kMaxDivisor) continue;
          const long long g = G / a;
          const double q = b / static_cast<double>(coef[k]);
          if (q != std::round(q)) continue;  // no integral solution: left to the gcd rule
          long long r = static_cast<long long>(q) % g;
          if (r < 0) r += g;
          const double gd = static_cast<double>(g), rd = static_cast<double>(r);
          bool fits = std::abs(cost_[j]) * gd <= 1e12;
          for (const Entry& e : cols_[j]) {
            if (row_alive_[e.idx] && std::abs(e.val) * gd > kMaxCoef) fits = false;
          }
          if (!fits) continue;
          const double lo = std::isfinite(lb_[j]) ? std::ceil((lb_[j] - rd) / gd - 1e-9) : -kInf;
          const double hi = std::isfinite(ub_[j]) ? std::floor((ub_[j] - rd) / gd + 1e-9) : kInf;
          if (lo > hi) {
            status_ = PresolveStatus::Infeasible;
            log_.log(3, "Presolve: column %d has no value congruent to %lld modulo %lld\n", j, r, g);
            return total;
          }
          if (log_.verbosity() >= 4) {
            log_.log(4, "  col %d [%.12g, %.12g] = %lld x' + %lld (row %d), x' in [%.12g, %.12g]\n", j, lb_[j], ub_[j],
                     g, r, i, lo, hi);
          }
          charges_leave(j);
          for (Entry& e : cols_[j]) {
            const Index i2 = e.idx;
            if (!row_alive_[i2]) continue;
            const double d = e.val * rd;
            carry_round(i2, d);
            side_sub(i2, e.val, rd);
            if (std::isfinite(rlb_[i2])) rlb_[i2] -= d;
            if (std::isfinite(rub_[i2])) rub_[i2] -= d;
            e.val *= gd;
            row_untrusted(i2);  // the coefficient's rounding is not in the record
            for (Entry& f : rows_[i2]) {
              if (f.idx == j) {
                f.val = e.val;
                break;
              }
            }
            work += row_size_[i2];
          }
          offset_ += cost_[j] * rd;
          if (opt_.subst_exact) cost_doubt_[j] = gd * cost_doubt_[j] + kRoundDoubt * std::abs(prod_res(cost_[j], gd));
          if (!cost_err_.empty()) cost_err_[j] = gd * cost_err_[j] + std::abs(prod_res(cost_[j], gd));
          cost_[j] *= gd;
          lb_[j] = lo;
          ub_[j] = hi;
          src_reset(j);
          out_.stack_.push_back({j, rd, 1.0, {{j, -gd}}});  // x_j = r + g x'
          ++stats_.int_divisors;
          ++ch;
          break;  // the row's coefficients changed: next sweep
        }
      }
      total += ch;
      if (ch == 0) break;
    }
    return total;
  }

  // Rows whose coefficients all have one absolute value c other than 1 are divided by c: sum of +-x on one side.
  // The clique steps, the one-of groups and the clique cuts look for coefficients 1 and a side 1; coefficient
  // tightening and liftings leave rows like 0.25 (x1 + x2 + x3 + x4) <= 0.25 or 238 (x1 + ... + xk) >= 238
  // (roll3000: 83 packing rows with 0.25, 139 covering rows with 238). Rows of integer columns only, with
  // integral sides afterwards: a row with a continuous column divided by c > 1 would be held to c times the
  // feasibility tolerance in its original form (fuzz seed 58, case 205 of the sparsify models: a violation of
  // 4e-6 through a row divided by 4).
  long long unit_rows() {
    long long ch = 0;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || row_size_[i] < 2) continue;
      double c = 0.0;
      bool ok = true, all_int = true;
      for (const Entry& e : rows_[i]) {
        if (!col_alive_[e.idx]) continue;
        const double a = std::abs(e.val);
        if (c == 0.0) c = a;
        if (a != c) {
          ok = false;
          break;
        }
        all_int = all_int && is_int_[e.idx];
      }
      if (!ok || !all_int || c == 0.0 || c == 1.0 || c < 1e-6 || c > 1e6) continue;
      double lo = std::isfinite(rlb_[i]) ? rlb_[i] / c : rlb_[i], hi = std::isfinite(rub_[i]) ? rub_[i] / c : rub_[i];
      // The row's tolerance in the divided row's units is (feas_tol + carried) / c: c = 0.25 allows 4e-6 (T-0116).
      const double tol = std::max(opt_.feas_tol, row_tol(i) / c);
      if (std::isfinite(lo)) lo = std::ceil(lo - tol);
      if (std::isfinite(hi)) hi = std::floor(hi + tol);
      if (lo > hi) {
        status_ = PresolveStatus::Infeasible;
        log_.log(3, "Presolve: row %d has no integral solution (coefficients %g)\n", i, c);
        return ch;
      }
      for (Entry& e : rows_[i]) {
        if (!col_alive_[e.idx]) continue;
        const double v = e.val > 0 ? 1.0 : -1.0;
        e.val = v;
        for (Entry& f : cols_[e.idx]) {
          if (f.idx == i) {
            f.val = v;
            break;
          }
        }
      }
      rlb_[i] = lo;
      rub_[i] = hi;
      row_untrusted(i);
      carry_[i] /= c;
      ftol_[i] /= c;
      if (mround_) mtol_[i] /= c;
      elb_[i] = eub_[i] = 0.0;  // integral sides of integer columns: the rounding left them
      charges_clear(i);
      ++stats_.coef_changes;
      ++ch;
    }
    return ch;
  }

  // Coefficient strengthening for integer columns in one-sided rows
  // (normalized to sum a_k x_k <= b with finite max activity M):
  //   a_j > 0, M - a_j < b:  a_j -= d, b -= d u_j  with d = b - (M - a_j)
  //   a_j < 0, M + a_j < b:  a_j += d, b += d l_j  with d = b - (M + a_j)
  long long coef_tightening() {
    long long ch = gcd_tightening();
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || row_size_[i] < 2) continue;
      charges_retake(i);
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (has_lb == has_ub) continue;
      const double s = has_ub ? 1.0 : -1.0;
      double b = has_ub ? rub_[i] : -rlb_[i];
      double eb = has_ub ? eub_[i] : -elb_[i];  // b's rounding (elb_ / eub_)
      double maxact = 0.0, mag = std::abs(b);
      // Exact sums: integral data, or (lift_dyadic) multiples of 1/1024 with integral bounds.
      const double unit = opt_.lift_dyadic ? 1024.0 : 1.0;
      bool ok = true, any_int = false, exact = std::abs(b) < 1e9 && b * unit == std::round(b * unit);
      for (const Entry& e : rows_[i]) {
        const Index j = e.idx;
        if (!col_alive_[j]) continue;
        const double a = s * e.val;
        const double bh = a > 0 ? ub_[j] : lb_[j];
        if (!small_bound(bh) || !small_bound(lb_[j]) || !small_bound(ub_[j])) {
          ok = false;
          break;
        }
        maxact += a * bh;
        mag += std::abs(a * bh);
        any_int = any_int || is_int_[j];
        exact = exact && a * unit == std::round(a * unit) && bh == std::round(bh) && std::abs(a * bh) < 1e9;
      }
      if (!ok || !any_int) continue;
      // Margin against rounding errors in M (none when all data are moderate integers).
      const double safety = exact ? 0.0 : 1e-13 * std::max(1.0, mag) * static_cast<double>(row_size_[i]);
      if (maxact - b <= opt_.feas_tol) continue;  // (nearly) redundant
      // Collect candidates first: set_coef may reorder the row.
      std::vector<Entry> cand;
      for (const Entry& e : rows_[i]) {
        if (col_alive_[e.idx] && is_int_[e.idx]) cand.push_back(e);
      }
      bool changed = false;
      for (const Entry& e : cand) {
        const Index j = e.idx;
        const double a = s * e.val;
        const double gap = maxact - b + safety;  // > 0, preserved by each step
        const double absa = std::abs(a);
        if (absa <= gap + 1e-3 * absa + 1e-9) continue;
        const double d = coef_step(absa, gap);
        eb += coef_step_err(b, a, d, j);
        if (a > 0) {
          b -= d * ub_[j];
          maxact -= d * ub_[j];
          set_coef(i, j, s * (a - d));
        } else {
          b += d * lb_[j];
          maxact += d * lb_[j];
          set_coef(i, j, s * (a + d));
        }
        ++stats_.coef_changes;
        if (log_.verbosity() >= 4) log_.log(4, "  row %d col %d coef %.12g -> %.12g\n", i, j, s * a, s * (a > 0 ? a - d : a + d));
        changed = true;
        ++ch;
        if (!exact) carry_[i] += 2.0 * std::numeric_limits<double>::epsilon() * mag;  // b's update, within mag
      }
      if (changed) {
        if (has_ub) {
          rub_[i] = b;
          eub_[i] = eb;
        } else {
          rlb_[i] = -b;
          elb_[i] = -eb;
        }
        sides_stay(i);
      }
    }
    return ch;
  }

  // Rows g * (sum of integer columns) + (continuous part) >= b whose continuous part cannot make up one step of
  // the integer part (MILP_PRESOLVE_CONT_ROUND=1, off): with the integer columns at lower bounds l and
  // b' = b - g sum l, the continuous part in [Cmin, Cmax], the row needs sum (x - l) >= k = ceil((b' - Cmax) / g);
  // if g k + Cmin >= b' that row implies the old one and replaces it (the continuous columns leave the row).
  // roll3000: x125 + 147 (x244 + ...) >= 147 with x125 <= 44.1 is x244 + ... >= 1.
  long long cont_rounding() {
    long long ch = 0;
    std::vector<Entry> r;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || row_size_[i] < 2) continue;
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (has_lb == has_ub) continue;
      const double s = has_lb ? 1.0 : -1.0;
      const double b = has_lb ? rlb_[i] : -rub_[i];
      if (!(std::abs(b) < 1e9)) continue;
      live_row(i, r);
      double g = 0.0, cmin = 0.0, cmax = 0.0, lsum = 0.0;
      bool ok = true;
      int nint = 0, ncont = 0;
      for (const Entry& e : r) {
        const Index j = e.idx;
        const double a = s * e.val;
        if (is_int_[j]) {
          if (g == 0.0) g = a;
          if (a != g || a <= 0.0 || !small_bound(lb_[j])) ok = false;
          lsum += lb_[j];
          ++nint;
        } else {
          const double lo = a > 0 ? lb_[j] : ub_[j], hi = a > 0 ? ub_[j] : lb_[j];
          if (!small_bound(lo) || !small_bound(hi)) ok = false;
          cmin += a * lo, cmax += a * hi;
          ++ncont;
        }
        if (!ok) break;
      }
      if (!ok || nint == 0 || ncont == 0) continue;
      const double bp = b - g * lsum;
      const double v = (bp - cmax) / g;
      const double k = std::ceil(v - 1e-9);
      if (k < 1.0 || !(k < 1e9)) continue;
      if (g * k + cmin < bp - 1e-9 * std::max(1.0, std::abs(bp))) continue;
      for (const Entry& e : r) {
        if (is_int_[e.idx]) {
          set_coef(i, e.idx, 1.0);
        } else {
          set_coef(i, e.idx, 0.0);
        }
      }
      rlb_[i] = k + lsum, rub_[i] = kInf;
      elb_[i] = eub_[i] = 0.0;
      charges_clear(i);
      ++stats_.cont_round;
      ++stats_.coef_changes;
      ++ch;
    }
    return ch;
  }

  // Whether the columns of row r outside row i are column singletons without cost, at least one (MILP_PRESOLVE_NESTED_COEF
  // bit 4): the column steps take them out as slacks and r becomes a row parallel to i, merged with it there; i
  // removed at once loses nothing to the later steps. highschool1-aigio: sum x <= 1 follows from sum x - y = 0 with
  // such a y; deferred, the rows merge, nothing follows at the end, and the model is the one without the step
  // (107377 columns instead of 64731: removed in round 1 they leave probing, which stops at its work limit, 223000
  // equivalences instead of 181000).
  bool nested_slack_only(Index i, Index r) {
    for (const Entry& e : rows_[i]) nest_mark_[e.idx] = 1;
    int slacks = 0;
    bool ok = true;
    for (const Entry& e : rows_[r]) {
      if (!col_alive_[e.idx] || nest_mark_[e.idx]) continue;
      if (col_size_[e.idx] != 1 || cost_[e.idx] != 0.0) {
        ok = false;
        break;
      }
      ++slacks;
    }
    for (const Entry& e : rows_[i]) nest_mark_[e.idx] = 0;
    return ok && slacks > 0;
  }

  // Coefficient strengthening with a second row (MILP_PRESOLVE_NESTED_COEF=1, off). Row T in the form
  // sum a_k x_k <= b, a covering row R: sum_S w_j x_j >= d (w > 0, d > 0) over columns S of T that have a_j < 0
  // and lower bound 0: on the points of R, sum_S a_j x_j <= -beta with beta = d min_S (-a_j / w_j), so the maximal
  // activity of T is M - beta and the steps of coef_tightening apply to the integer columns of T outside S (the
  // row is as redundant at their other value as before, on the points that satisfy R). M - beta <= b: T follows
  // from R and the bounds and is removed. roll3000: x142 + 238 x312 + 322 x313 + ... >= 627 over 28 integer
  // columns, with x314 + ... >= 2 over 22 of them: those contribute 476 at least, and the six columns outside
  // get the coefficient 151 (the LP optimum without the step violates the row
  // with that coefficient by 49.9).
  // With bit 4 (nested_defer_) a row T that follows from R is only marked (nest_implied_) and skipped by the later
  // calls; the call with nested_flush_ after the loop visits the marked rows alone, checks them again against every
  // row R and removes those that still follow (no coefficient changes there). Except when R is T plus slacks
  // (nested_slack_only) or when the step has changed T's coefficients before (nest_tightened_): T goes at once. The
  // tightening kept such a T from being found redundant by the bounds (without the step propagation removes it):
  // co-100, 49 rows tightened in round 1 and found to follow in round 2; kept until the end, they cost 1340
  // dominated columns (presolved 1825 x 33813 instead of 1796 x 32472, 1796 x 32473 without the step).
  long long nested_coef_tightening() {
    long long ch = 0;
    if (nest_a_.size() != static_cast<size_t>(n_)) nest_a_.assign(n_, 0.0);
    if (nest_mark_.size() != static_cast<size_t>(n_)) nest_mark_.assign(n_, 0);
    if (share_cnt_.size() != static_cast<size_t>(m_)) share_cnt_.assign(m_, 0);
    const bool defer = nested_defer_, flush = nested_flush_;
    if ((defer || flush) && nest_implied_.size() != static_cast<size_t>(m_)) nest_implied_.assign(m_, 0), nest_tightened_.assign(m_, 0);
    std::vector<int> seen(m_, -1);
    long long work = 0, live = 0;
    for (Index i = 0; i < m_; ++i) live += row_alive_[i] ? row_size_[i] : 0;
    // The flush makes one pass for the rows that the calls of the loop marked, each within its own limit.
    const long long work_limit = flush ? 100 * live + 1000000 : 20 * live + 100000;
    std::vector<Entry> t, cand;
    std::vector<Index> nested;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced && work < work_limit; ++i) {
      if (!row_alive_[i] || row_size_[i] < 3 || row_size_[i] > 2000) continue;
      if (defer && nest_implied_[i]) continue;
      if (flush) {
        if (!nest_implied_[i]) continue;
        nest_implied_[i] = 0;
      }
      charges_retake(i);
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (has_lb == has_ub) continue;
      const double s = has_ub ? 1.0 : -1.0;
      double b = has_ub ? rub_[i] : -rlb_[i];
      double eb = has_ub ? eub_[i] : -elb_[i];  // b's rounding (elb_ / eub_)
      double maxact = 0.0, mag = std::abs(b);
      bool ok = true, any_int = false, exact = std::abs(b) < 1e9 && b == std::round(b);
      int nneg = 0, npos = 0;
      live_row(i, t);
      for (const Entry& e : t) {
        const Index j = e.idx;
        const double a = s * e.val;
        const double bh = a > 0 ? ub_[j] : lb_[j];
        if (!small_bound(bh) || !small_bound(lb_[j]) || !small_bound(ub_[j])) {
          ok = false;
          break;
        }
        maxact += a * bh;
        mag += std::abs(a * bh);
        any_int = any_int || is_int_[j];
        exact = exact && a == std::round(a) && bh == std::round(bh) && std::abs(a * bh) < 1e9;
        nneg += a < 0 && lb_[j] == 0.0;
        npos += a > 0;
      }
      work += row_size_[i];
      const bool do_lower = nested_lower_ && nneg >= 2, do_upper = nested_upper_ && npos >= 2;
      if (!ok || !any_int || (!do_lower && !do_upper)) continue;
      for (const Entry& e : t) nest_a_[e.idx] = s * e.val;
      // Rows inside T: through the columns with a < 0 and lower bound 0.
      nested.clear();
      for (const Entry& e : t) {
        const Index j = e.idx;
        if (!do_lower || !(nest_a_[j] < 0 && lb_[j] == 0.0) || col_size_[j] > 64) continue;
        for (const Entry& c : cols_[j]) {
          const Index r = c.idx;
          if (r == i || !row_alive_[r] || seen[r] == i || row_size_[r] < 2 || row_size_[r] >= row_size_[i]) continue;
          seen[r] = i;
          nested.push_back(r);
        }
        work += col_size_[j];
      }
      bool changed = false, implied = false;  // implied: T follows from a row R (marked, with defer)
      for (Index r : nested) {
        if (!row_alive_[i] || implied || !nested_lower_) break;
        // R as sum w x >= d with w > 0.
        double sr = 0.0, beta = kInf;
        bool in = true;
        work += row_size_[r];
        for (const Entry& e : rows_[r]) {
          const Index j = e.idx;
          if (!col_alive_[j]) continue;
          if (sr == 0.0) sr = e.val > 0 ? 1.0 : -1.0;
          const double w = sr * e.val, a = nest_a_[j];
          if (!(w > 0) || !(a < 0) || lb_[j] != 0.0) {
            in = false;
            break;
          }
          beta = std::min(beta, -a / w);
        }
        if (!in || sr == 0.0) continue;
        const double d = sr > 0 ? rlb_[r] : -rub_[r];
        if (!(d > 0) || !(d < 1e9) || !(beta < 1e9)) continue;
        beta *= d;
        const double safety = (exact && beta == std::round(beta) ? 0.0 : 1e-13 * std::max(1.0, mag) * static_cast<double>(row_size_[i]) + 1e-12 * beta);
        const double m2 = maxact - beta;
        const double bscale = std::max(1.0, std::abs(b));
        if (m2 - b <= opt_.feas_tol * bscale) {  // (nearly) redundant given R: see the other mode below
          if (m2 - b <= 1e-9 * bscale) {  // T follows from R
            if (defer && !nest_tightened_[i] && !nested_slack_only(i, r)) {
              nest_implied_[i] = 1, implied = true;
              ++nested_marked_;
              continue;
            }
            for (const Entry& e : t) nest_a_[e.idx] = 0.0;
            remove_row(i);
            ++stats_.nested_rows;
            ++ch;
          }
          continue;
        }
        if (flush) continue;  // removal only
        // Candidates: the integer columns of T outside R (collected first: set_coef may reorder the row).
        for (const Entry& e : rows_[r]) {
          if (col_alive_[e.idx]) nest_a_[e.idx] = -nest_a_[e.idx];  // mark S: positive for the moment
        }
        cand.clear();
        for (const Entry& e : rows_[i]) {
          const Index j = e.idx;
          if (!col_alive_[j] || !is_int_[j]) continue;
          const double a = s * e.val;
          if (a < 0 && nest_a_[j] > 0) continue;  // in S
          cand.push_back(e);
        }
        for (const Entry& e : rows_[r]) {
          if (col_alive_[e.idx]) nest_a_[e.idx] = -nest_a_[e.idx];
        }
        for (const Entry& e : cand) {
          const Index j = e.idx;
          const double a = s * e.val;
          const double gap = maxact - beta - b + safety;  // > 0, preserved by each step
          const double absa = std::abs(a);
          if (absa <= gap + 1e-3 * absa + 1e-9) continue;
          const double dd = coef_step(absa, gap);
          eb += coef_step_err(b, a, dd, j);
          if (a > 0) {
            b -= dd * ub_[j];
            maxact -= dd * ub_[j];
            set_coef(i, j, s * (a - dd));
            nest_a_[j] = a - dd;
          } else {
            b += dd * lb_[j];
            maxact += dd * lb_[j];
            set_coef(i, j, s * (a + dd));
            nest_a_[j] = a + dd;
          }
          exact = exact && nest_a_[j] == std::round(nest_a_[j]) && b == std::round(b);
          ++stats_.coef_changes;
          ++stats_.nested_coef;
          if (log_.verbosity() >= 4) log_.log(4, "  row %d col %d coef %.12g -> %.12g (row %d inside)\n", i, j, s * a, s * (a > 0 ? a - dd : a + dd), r);
          changed = true;
          if (defer) nest_tightened_[i] = 1;
          ++ch;
        }
      }
      // The mirror for the columns with a > 0 (MILP_PRESOLVE_NESTED_COEF bit 2: values 2 and 3): a row
      // R: sum w x <= C with w >= 0 that shares at least two of them bounds their part of the activity,
      // max { sum_S a x : sum_S w x <= C - (the other columns of R at their lower bounds), l <= x <= u }, a
      // fractional knapsack; rounded down to a multiple of a when S is integer with one coefficient a (a
      // cardinality bound). neos-4413714-turia: sum of 950 binaries <= 950 y beside the bin's capacity row, into
      // which 744 of them fit at most: <= 744 y (the LP optimum without the step violates 985 such
      // rows). neos-4954672-berkel: 100 x1 + 30 x2 + 50 x3 <= 17000 y with continuous x: <= 10980 y there.
      if (row_alive_[i] && !implied && do_upper) {
        share_rows_.clear();
        for (const Entry& e : rows_[i]) {
          const Index j = e.idx;
          if (!col_alive_[j] || !(nest_a_[j] > 0) || col_size_[j] > 64) continue;
          for (const Entry& c : cols_[j]) {
            const Index r = c.idx;
            if (r == i || !row_alive_[r]) continue;
            if (share_cnt_[r]++ == 0) share_rows_.push_back(r);
          }
          work += col_size_[j];
        }
        for (Index r : share_rows_) {
          const int shared = share_cnt_[r];
          share_cnt_[r] = 0;
          if (shared < 2 || !row_alive_[i] || implied || row_size_[r] > 5000 || work >= work_limit) continue;
          work += row_size_[r];
          // R as sr * row <= C: sr = +1 with the upper side, -1 with the lower one (an equation: both, in turn).
          // Its columns outside S are taken where they leave S the most room: w > 0 at the lower bound, w < 0 at
          // the upper one (the y of sum w x <= C y at 1).
          for (int orient = 0; orient < 2 && row_alive_[i] && !implied; ++orient) {
          const double sr = orient == 0 ? 1.0 : -1.0;
          double cap = sr > 0 ? rub_[r] : -rlb_[r];
          if (!std::isfinite(cap) || std::abs(cap) > 1e12) continue;
          knap_.clear();
          double base = 0.0, plain = 0.0, a0 = 0.0, capmag = std::abs(cap);
          bool all_int = true, one_coef = true, integral_data = true, okr = true;
          for (const Entry& e : rows_[r]) {
            const Index j = e.idx;
            if (!col_alive_[j] || e.val == 0.0) continue;
            const double w = sr * e.val;
            const double a = nest_a_[j];
            if (w > 0 && a > 0) {
              if (!small_bound(lb_[j]) || !small_bound(ub_[j])) {
                okr = false;
                break;
              }
              cap -= w * lb_[j];
              capmag += std::abs(w * lb_[j]);
              const double range = ub_[j] - lb_[j];
              base += a * lb_[j];
              plain += a * ub_[j];
              knap_.push_back({a / w, a, w, range});
              all_int = all_int && is_int_[j];
              if (a0 == 0.0) a0 = a;
              one_coef = one_coef && a == a0;
              integral_data = integral_data && lb_[j] == std::round(lb_[j]) && ub_[j] == std::round(ub_[j]);
            } else {
              const double bd = w > 0 ? lb_[j] : ub_[j];
              if (!small_bound(bd)) {
                okr = false;
                break;
              }
              cap -= w * bd;
              capmag += std::abs(w * bd);
            }
          }
          if (!okr) continue;
          if (knap_.size() < 2 || cap < -1e-9 * (1.0 + capmag)) continue;
          cap = std::max(cap, 0.0);
          std::sort(knap_.begin(), knap_.end(), [](const KnapItem& x, const KnapItem& y) { return x.ratio > y.ratio; });
          auto knapsack = [&](double room) {
            double left = room, v = base;
            for (const KnapItem& it : knap_) {
              const double take = std::min(it.range, left / it.w);
              if (!(take > 0.0)) break;
              v += it.a * take;
              left -= it.w * take;
              if (take < it.range) break;
            }
            return v;
          };
          double U = knapsack(cap);
          bool rounded = false;
          if (all_int && one_coef && integral_data) {
            // The count is rounded down only against R relaxed by the feasibility tolerance: a point may violate
            // R by that much, and a value like 2 - 5e-9 (a coefficient 1.0000000177 from an earlier step's
            // margin) is 2, not 1: rounded to 1, a row b8 + b4 + o1 <= 1 was removed as following from R, which
            // forbade the pairs by 1.8e-8 only (fuzz seed 9386, lifting models, case 2320: a violation of 7).
            const double relaxed = knapsack(cap + 1e-6 * std::max(1.0, capmag));
            U = base + a0 * std::floor((relaxed - base) / a0 + 1e-9);
            rounded = true;
          }
          const double gain = plain - U;
          const double magu = std::max(1.0, std::max(std::abs(plain), mag));
          if (!(gain > 1e-7 * magu)) continue;
          // The margin of coef_tightening (none on exact data): a larger one leaves digits in the coefficients
          // that later steps read as differences.
          const double safety = exact && rounded && U == std::round(U) ? 0.0 : 1e-13 * magu * static_cast<double>(row_size_[i]);
          // (Nearly) redundant given R: removed if it follows to rounding error, left alone otherwise, as in
          // coef_tightening. Tightened, it gets a coefficient of the size of the margin (1e-11 seen), and the
          // propagation then divides a zero slack by it and fixes the column (fuzz seed 9386, lifting models,
          // case 9380).
          const double slack = maxact - gain - b;
          const double bscale = std::max(1.0, std::abs(b));
          if (slack <= opt_.feas_tol * bscale) {
            if (slack <= 1e-9 * bscale) {  // T follows from R and the bounds
              if (log_.verbosity() >= 4) log_.log(4, "  row %d follows from row %d (its positive part is at most %.12g)\n", i, r, U);
              if (defer && !nest_tightened_[i] && !nested_slack_only(i, r)) {
                nest_implied_[i] = 1, implied = true;
                ++nested_marked_;
                continue;
              }
              for (const Entry& e : rows_[i]) nest_a_[e.idx] = 0.0;
              remove_row(i);
              ++stats_.nested_rows;
              ++ch;
            }
            continue;
          }
          if (flush) continue;  // removal only
          // Candidates: the integer columns of T that are not among the bounded ones (those of R with a > 0).
          for (const Entry& e : rows_[r]) {
            if (col_alive_[e.idx] && nest_a_[e.idx] > 0 && sr * e.val > 0) nest_mark_[e.idx] = 1;
          }
          cand.clear();
          for (const Entry& e : rows_[i]) {
            if (col_alive_[e.idx] && is_int_[e.idx] && !nest_mark_[e.idx]) cand.push_back(e);
          }
          for (const Entry& e : rows_[r]) nest_mark_[e.idx] = 0;
          for (const Entry& e : cand) {
            const Index j = e.idx;
            const double a = s * e.val;
            const double gap = maxact - gain + safety - b;  // > 0, preserved by each step
            const double absa = std::abs(a);
            if (absa <= gap + 1e-3 * absa + 1e-9) continue;
            const double dd = coef_step(absa, gap);
            eb += coef_step_err(b, a, dd, j);
            if (a > 0) {
              b -= dd * ub_[j];
              maxact -= dd * ub_[j];
              set_coef(i, j, s * (a - dd));
              nest_a_[j] = a - dd;
            } else {
              b += dd * lb_[j];
              maxact += dd * lb_[j];
              set_coef(i, j, s * (a + dd));
              nest_a_[j] = a + dd;
            }
            exact = exact && nest_a_[j] == std::round(nest_a_[j]) && b == std::round(b);
            ++stats_.coef_changes;
            ++stats_.nested_coef;
            if (log_.verbosity() >= 4) log_.log(4, "  row %d col %d coef %.12g -> %.12g (row %d bounds the positive part)\n", i, j, s * a, s * (a > 0 ? a - dd : a + dd), r);
            changed = true;
            if (defer) nest_tightened_[i] = 1;
            ++ch;
          }
          }  // orient
        }
        for (Index r : share_rows_) share_cnt_[r] = 0;
      }
      if (row_alive_[i]) {
        for (const Entry& e : rows_[i]) nest_a_[e.idx] = 0.0;
        if (changed) {
          if (has_ub) {
            rub_[i] = b;
            eub_[i] = eb;
          } else {
            rlb_[i] = -b;
            elb_[i] = -eb;
          }
          sides_stay(i);
        }
      }
    }
    nested_work_ = work, nested_limit_ = work_limit;
    return ch;
  }

  // Covering rows over binaries with integer coefficients, sum a_j x_j >= b (a > 0), with smaller coefficients
  // (MILP_PRESOLVE_COVER_ROUND=1, off). A knapsack row sum a x <= c is the covering row sum a (1 - x) >= sum a - c.
  // Two steps, each accepted only after an exact knapsack check that no binary point changes sides:
  // 1. One coefficient value v at a time (largest first; values above b count as b): if S is the smallest sum of
  //    columns with other values that is >= b - v, every column with v gets b - S (a selection with one such
  //    column needs the others to reach b - v, and then they reach S). The check, for all columns of that value
  //    at once: the largest old sum over selections whose new sum is <= b - 1 must stay below b.
  // 2. A divisor g: sum floor(a_j / g) x_j >= ceil(b / g) implies the row (g floor(a / g) <= a) and is implied by
  //    it if no selection with sum floor(a_j / g) x_j <= ceil(b / g) - 1 reaches b (the columns with a_j < g all
  //    count there, and leave the row). The largest g that passes is taken.
  // leo1: 3, 4, 6, 7, 8, 9, 10 >= 10 becomes 3, 4, 6, 7, 7, 7, 10 >= 10 (8 and 9 need a 3 at least beside them), and
  // 3, 4, 6, 7, 8, 9 >= 9 becomes 3, 3, 6, 6, 6, 9 >= 9 and then 1, 1, 2, 2, 2, 3 >= 3 (the LP optimum without
  // the step violates 12 of the rows with the smaller coefficients).
  long long cover_rounding() {
    long long ch = 0;
    std::vector<Entry> r;
    std::vector<double> eff, vals, dp;
    std::vector<std::pair<int, double>> items;  // (class, value), classes >= 1
    std::vector<char> reach;
    std::vector<int> used;
    std::vector<int> best;  // step 1: largest sum <= w of the other values
    long long work = 0, live = 0;
    for (Index i = 0; i < m_; ++i) live += row_alive_[i] ? row_size_[i] : 0;
    const long long work_limit = 50 * live + 1000000;
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced && work < work_limit; ++i) {
      if (!row_alive_[i] || row_size_[i] < 2 || row_size_[i] > 5000) continue;
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (has_lb == has_ub) continue;
      const double s = has_lb ? 1.0 : -1.0;
      double b = has_lb ? rlb_[i] : -rub_[i];  // s * row >= b
      live_row(i, r);
      work += static_cast<long long>(r.size());
      bool ok = true;
      int npos = 0;
      double tot = 0.0;
      for (const Entry& e : r) {
        const double a = s * e.val;
        if (!binary(e.idx) || a == 0.0 || a != std::round(a) || std::abs(a) > 1e6) {
          ok = false;
          break;
        }
        npos += a > 0;
        tot += std::abs(a);
      }
      if (!ok || (npos != 0 && npos != static_cast<int>(r.size()))) continue;
      const bool comp = npos == 0;  // all a < 0: the covering row is over the complements
      if (comp) b += tot;           // sum |a| (1 - x) >= b + sum |a|
      if (b != std::round(b) || !(b >= 2.0) || !(b <= 1e6) || !(tot >= b)) continue;
      eff.assign(r.size(), 0.0);
      auto distinct = [&] {
        vals.assign(eff.begin(), eff.end());
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
      };
      for (size_t t = 0; t < r.size(); ++t) eff[t] = std::min(std::abs(r[t].val), b);
      distinct();
      if (vals.size() < 2) continue;  // one coefficient: the rounding of the side is gcd_tightening's
      bool changed = false;
      // Step 1.
      if (b <= 4096.0 && vals.size() <= 32) {
        const int B = static_cast<int>(b);
        std::vector<double> order(vals.rbegin(), vals.rend());
        for (double v : order) {
          if (v >= b || v < 1.0) continue;
          const int iv = static_cast<int>(v);
          int cv = 0;
          for (double e : eff) cv += e == v;
          if (cv == 0) continue;  // merged into another value meanwhile
          // Sums of the columns with other values, capped at b.
          distinct();
          reach.assign(B + 1, 0);
          reach[0] = 1;
          for (double u : vals) {
            if (u == v) continue;
            const int iu = static_cast<int>(u);
            int cu = 0;
            for (double e : eff) cu += e == u;
            used.assign(B + 1, 0);
            for (int w = 0; w <= B; ++w) {
              if (!reach[w] || used[w] >= cu) continue;
              const int t = std::min(B, w + iu);
              if (!reach[t]) reach[t] = 1, used[t] = used[w] + 1;
            }
            work += B;
          }
          int sstar = -1;
          for (int w = B - iv; w <= B; ++w) {
            if (reach[w]) {
              sstar = w;
              break;
            }
          }
          if (sstar < 0) continue;
          const int nv = B - sstar;
          if (nv >= iv) continue;
          // The check: old sums of selections with new sum <= B - 1. best[w]: the largest sum <= w of the others
          // (their old and new values agree; a capped sum B is not <= B - 1).
          best.assign(B, 0);
          for (int w = 0; w < B; ++w) best[w] = reach[w] ? w : (w > 0 ? best[w - 1] : 0);
          long long most = best[B - 1];
          if (nv == 0) {
            most += static_cast<long long>(cv) * iv;
          } else {
            const int tmax = std::min(cv, (B - 1) / nv);
            if (static_cast<long long>(tmax) > 4096) continue;
            for (int t = 1; t <= tmax; ++t) most = std::max<long long>(most, static_cast<long long>(t) * iv + best[B - 1 - t * nv]);
            work += tmax;
          }
          if (most >= B) continue;
          for (double& e : eff) {
            if (e == v) e = nv;
          }
          changed = true;
        }
        distinct();
      }
      for (size_t t = 0; t < r.size() && !changed; ++t) changed = eff[t] != std::abs(r[t].val);  // capped at b
      // Step 2.
      double gbest = 0.0;
      int tries = 0;
      for (size_t c = vals.size(); vals.size() >= 2 && c-- > 0 && tries < 16;) {
        const double g = vals[c];
        if (g < 2.0) break;
        const double k1 = std::ceil(b / g);  // the new side
        const int K = static_cast<int>(k1) - 1;
        if (K > 64) break;  // smaller divisors only make it larger
        ++tries;
        // A change at all: some coefficient or the side is not a multiple of g.
        bool change = b != g * k1;
        double small = 0.0;  // the columns with a < g all count
        items.clear();
        for (size_t t = 0; t < r.size(); ++t) {
          const double w = std::floor(eff[t] / g);
          change = change || eff[t] != g * w;
          if (w < 1.0) small += eff[t]; else items.push_back({static_cast<int>(w), eff[t]});
        }
        if (!change) continue;
        if (small >= b) continue;
        // 0/1 knapsack: the largest sum of a over selections of class weight <= K. Per class only the
        // floor(K / w) largest values matter.
        std::sort(items.begin(), items.end(), [](const auto& x, const auto& y) { return x.first != y.first ? x.first < y.first : x.second > y.second; });
        dp.assign(K + 1, 0.0);
        int cls = 0, taken = 0;
        for (const auto& [w, v] : items) {
          if (w != cls) cls = w, taken = 0;
          if (w > K || taken >= K / w) continue;
          ++taken;
          for (int k = K; k >= w; --k) dp[k] = std::max(dp[k], dp[k - w] + v);
          work += K;
        }
        double top = 0.0;
        for (int k = 0; k <= K; ++k) top = std::max(top, dp[k]);
        if (small + top < b) {
          gbest = g;
          break;
        }
      }
      if (gbest == 0.0 && !changed) continue;
      const double g = gbest > 0.0 ? gbest : 1.0, k1 = std::ceil(b / g);
      double wsum = 0.0;
      for (size_t t = 0; t < r.size(); ++t) {
        const double w = std::floor(eff[t] / g);
        wsum += w;
        set_coef(i, r[t].idx, s * (comp ? -w : w));  // w = 0: the column leaves the row
      }
      const double side = comp ? k1 - wsum : k1;  // s * row >= side
      if (has_lb) rlb_[i] = side; else rub_[i] = -side;
      elb_[i] = eub_[i] = 0.0;
      charges_clear(i);
      if (log_.verbosity() >= 4) log_.log(4, "  row %d: covering row, divisor %g, side %g -> %g\n", i, g, b, k1);
      ++stats_.cover_round;
      ++stats_.coef_changes;
      ++ch;
    }
    return ch;
  }

  // Whether row r is a set-packing row: binaries with one coefficient a and the side a on a's side (sum x <= 1
  // after scaling; an equation counts).
  bool packing_row(Index r) const {
    if (!row_alive_[r] || row_size_[r] < 2) return false;
    double a = 0.0;
    for (const Entry& e : rows_[r]) {
      if (!col_alive_[e.idx]) continue;
      if (a == 0.0) a = e.val;
      if (e.val != a || !binary(e.idx)) return false;
    }
    return a > 0.0 ? rub_[r] == a : a < 0.0 && rlb_[r] == a;
  }

  // Coefficient strengthening with the maximal activity taken over set-packing rows (MILP_PRESOLVE_CLIQUE_COEF=1,
  // off): in a row sum a_k x_k <= b the binaries with a_k > 0 are grouped greedily by the set-packing rows they
  // share, and a group counts with its largest coefficient. With the smaller maximal activity M' the steps of
  // coef_tightening apply to the columns outside the groups (a_j < 0, general integers, ungrouped binaries):
  // the row is as redundant at the other value of x_j as before, on the points that satisfy the set-packing
  // rows. roll3000: x248 + x249 <= 3 z with x248 + x249 + ... <= 1 becomes x248 + x249 <= z, and with
  // z <= x248 + x249 an equation (without the step 1530 rows are left and the cut loop
  // reaches 12438; a smaller model with a stronger root bound is known to be reachable).
  long long clique_coef_tightening() {
    long long ch = 0;
    if (clique_pos_.size() != static_cast<size_t>(n_)) clique_pos_.assign(n_, -1);
    std::vector<signed char> pack(m_, -1);
    auto is_pack = [&](Index r) {
      if (pack[r] < 0) pack[r] = packing_row(r) ? 1 : 0;
      return pack[r] == 1;
    };
    long long work = 0;
    long long live = 0;
    for (Index i = 0; i < m_; ++i) live += row_alive_[i] ? row_size_[i] : 0;
    const long long work_limit = 20 * live + 100000;
    std::vector<Entry> pos;       // binaries with a > 0, by decreasing a
    std::vector<int> group;       // per pos entry: its group, -1 none
    std::vector<double> gmax;     // per group: largest coefficient
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced && work < work_limit; ++i) {
      if (!row_alive_[i] || row_size_[i] < 3 || row_size_[i] > 2000) continue;
      charges_retake(i);
      const bool has_lb = std::isfinite(rlb_[i]), has_ub = std::isfinite(rub_[i]);
      if (has_lb == has_ub) continue;
      const double s = has_ub ? 1.0 : -1.0;
      double b = has_ub ? rub_[i] : -rlb_[i];
      double eb = has_ub ? eub_[i] : -elb_[i];  // b's rounding (elb_ / eub_)
      double maxact = 0.0, mag = std::abs(b);
      bool ok = true, exact = std::abs(b) < 1e9 && b == std::round(b), other_int = false;
      pos.clear();
      for (const Entry& e : rows_[i]) {
        const Index j = e.idx;
        if (!col_alive_[j]) continue;
        const double a = s * e.val;
        const double bh = a > 0 ? ub_[j] : lb_[j];
        if (!small_bound(bh) || !small_bound(lb_[j]) || !small_bound(ub_[j])) {
          ok = false;
          break;
        }
        mag += std::abs(a * bh);
        exact = exact && a == std::round(a) && bh == std::round(bh) && std::abs(a * bh) < 1e9;
        if (a > 0 && binary(j) && col_size_[j] <= 64) {
          pos.push_back({j, a});
        } else {
          maxact += a * bh;
          other_int = other_int || is_int_[j];
        }
      }
      work += row_size_[i];
      if (!ok || !other_int || pos.size() < 2) continue;
      std::sort(pos.begin(), pos.end(), [](const Entry& x, const Entry& y) { return x.val > y.val || (x.val == y.val && x.idx < y.idx); });
      for (size_t t = 0; t < pos.size(); ++t) clique_pos_[pos[t].idx] = static_cast<int>(t);
      group.assign(pos.size(), -1);
      gmax.clear();
      bool grouped = false;
      for (size_t t = 0; t < pos.size(); ++t) {
        if (group[t] >= 0) continue;
        // The set-packing row of this column with the most ungrouped members of the row.
        Index rbest = -1;
        int best = 1;
        for (const Entry& c : cols_[pos[t].idx]) {
          const Index r = c.idx;
          if (r == i || !is_pack(r)) continue;
          int cnt = 0;
          for (const Entry& e : rows_[r]) {
            const int q = col_alive_[e.idx] ? clique_pos_[e.idx] : -1;
            cnt += q >= 0 && group[q] < 0;
          }
          work += row_size_[r];
          if (cnt > best) best = cnt, rbest = r;
        }
        const int g = static_cast<int>(gmax.size());
        gmax.push_back(pos[t].val);  // the largest of its group: pos is sorted
        group[t] = g;
        if (rbest >= 0) {
          grouped = true;
          for (const Entry& e : rows_[rbest]) {
            const int q = col_alive_[e.idx] ? clique_pos_[e.idx] : -1;
            if (q >= 0 && group[q] < 0) group[q] = g;
          }
        }
      }
      std::vector<char> single(gmax.size(), 0);
      {
        std::vector<int> cnt(gmax.size(), 0);
        for (int g : group) ++cnt[g];
        for (size_t g = 0; g < gmax.size(); ++g) single[g] = cnt[g] == 1;
      }
      for (const Entry& e : pos) clique_pos_[e.idx] = -1;
      if (!grouped) continue;  // the plain step has seen this row
      for (double v : gmax) maxact += v;
      const double safety = exact ? 0.0 : 1e-13 * std::max(1.0, mag) * static_cast<double>(row_size_[i]);
      if (maxact - b <= opt_.feas_tol) continue;  // (nearly) redundant given the set-packing rows
      // Candidates: the integer columns outside the groups.
      std::vector<Entry> cand;
      for (const Entry& e : rows_[i]) {
        const Index j = e.idx;
        if (!col_alive_[j] || !is_int_[j]) continue;
        const double a = s * e.val;
        bool in_group = false;
        if (a > 0 && binary(j) && col_size_[j] <= 64) {
          for (size_t t = 0; t < pos.size() && !in_group; ++t) in_group = pos[t].idx == j && !single[group[t]];
        }
        if (!in_group) cand.push_back(e);
      }
      bool changed = false;
      for (const Entry& e : cand) {
        const Index j = e.idx;
        const double a = s * e.val;
        const double gap = maxact - b + safety;  // > 0, preserved by each step
        const double absa = std::abs(a);
        if (absa <= gap + 1e-3 * absa + 1e-9) continue;
        const double d = coef_step(absa, gap);
        eb += coef_step_err(b, a, d, j);
        if (a > 0) {
          b -= d * ub_[j];
          maxact -= d * ub_[j];
          set_coef(i, j, s * (a - d));
        } else {
          b += d * lb_[j];
          maxact += d * lb_[j];
          set_coef(i, j, s * (a + d));
        }
        ++stats_.coef_changes;
        ++stats_.clique_coef;
        if (log_.verbosity() >= 4) log_.log(4, "  row %d col %d coef %.12g -> %.12g (set-packing rows)\n", i, j, s * a, s * (a > 0 ? a - d : a + d));
        changed = true;
        ++ch;
      }
      if (changed) {
        if (has_ub) {
          rub_[i] = b;
          eub_[i] = eb;
        } else {
          rlb_[i] = -b;
          elb_[i] = -eb;
        }
        sides_stay(i);
      }
    }
    return ch;
  }

  // Dual fixing: a column whose objective never prefers moving against its
  // free direction (no row locks it) is fixed at the corresponding bound.
  long long dual_fixing() {
    long long ch = 0;
    for (Index j = 0; j < n_ && status_ == PresolveStatus::Reduced; ++j) {
      if (!col_alive_[j] || lb_[j] == ub_[j]) continue;
      int down = 0, up = 0;
      for (const Entry& e : cols_[j]) {
        const Index i = e.idx;
        if (!row_alive_[i]) continue;
        const bool lo = std::isfinite(rlb_[i]), hi = std::isfinite(rub_[i]);
        if (e.val > 0) {
          down += lo;
          up += hi;
        } else {
          down += hi;
          up += lo;
        }
      }
      const double c = cost_[j];
      if (c >= 0.0 && down == 0) {
        if (std::isfinite(lb_[j])) {
          settle_margin(j, true);
          src_fix(j, lb_[j], true);
          val_fix(j, lb_[j], true);
          ub_[j] = lb_[j];
          ++stats_.bound_changes;
          ++ch;
        } else if (c > 0.0) {
          status_ = PresolveStatus::Unbounded;
          log_.log(3, "Presolve: column %d unbounded below by dual argument\n", j);
        }
      } else if (c <= 0.0 && up == 0) {
        if (std::isfinite(ub_[j])) {
          settle_margin(j, false);
          src_fix(j, ub_[j], false);
          val_fix(j, ub_[j], false);
          lb_[j] = ub_[j];
          ++stats_.bound_changes;
          ++ch;
        } else if (c < 0.0) {
          status_ = PresolveStatus::Unbounded;
          log_.log(3, "Presolve: column %d unbounded above by dual argument\n", j);
        }
      } else {
        // Dual bound strengthening: with c_j >= 0, x_j never needs to exceed the value at which every row
        // locking it downwards holds for all values of the other columns (lowering x_j to it keeps those rows,
        // only relaxes the others and does not increase the objective); symmetrically for c_j <= 0.
        if (minact_.empty()) row_activities();
        if (c >= 0.0 && std::isfinite(lb_[j])) ch += dual_bound(j, true);
        else if (c < 0.0 && std::isfinite(ub_[j])) ch += dual_bound(j, false);  // one side per pass (snapshot)
      }
    }
    minact_.clear();
    return ch;
  }

  // Row activity snapshot (minact_ / maxact_ with counts of infinite contributions).
  void row_activities() {
    minact_.assign(m_, 0.0);
    maxact_.assign(m_, 0.0);
    nmin_inf_.assign(m_, 0);
    nmax_inf_.assign(m_, 0);
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      for (const Entry& e : cols_[j]) {
        if (!row_alive_[e.idx]) continue;
        const double bl = e.val > 0 ? lb_[j] : ub_[j], bh = e.val > 0 ? ub_[j] : lb_[j];
        if (small_bound(bl)) minact_[e.idx] += e.val * bl; else ++nmin_inf_[e.idx];
        if (small_bound(bh)) maxact_[e.idx] += e.val * bh; else ++nmax_inf_[e.idx];
      }
    }
    if (!opt_.dual_bound_err) return;
    // dual_bound_err (T-0607): the sum of each snapshot's |terms|, for its rounding error. A loop of its own: the sums
    // above keep their expressions (and a fused multiply-add where the compiler makes one).
    absmin_.assign(m_, 0.0);
    absmax_.assign(m_, 0.0);
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      for (const Entry& e : cols_[j]) {
        if (!row_alive_[e.idx]) continue;
        const double bl = e.val > 0 ? lb_[j] : ub_[j], bh = e.val > 0 ? ub_[j] : lb_[j];
        if (small_bound(bl)) absmin_[e.idx] += std::abs(e.val * bl);
        if (small_bound(bh)) absmax_[e.idx] += std::abs(e.val * bh);
      }
    }
  }

  // down: new upper bound of x_j from its down-locking rows (c_j >= 0); otherwise a lower bound from its
  // up-locking rows (c_j <= 0). The snapshot activities are conservative: bounds only tighten during the pass.
  int dual_bound(Index j, bool down) {
    const double own = down ? lb_[j] : ub_[j];  // x_j's contribution at that bound is part of the snapshot
    if (!small_bound(own)) return 0;
    double v = down ? -kInf : kInf;
    // An integer column's need less the rounding allowance of each row, in that row's units (PresolveOptions::
    // dual_bound_row_eps): the rounded bound leaves no row short by more than 1e-9.
    const bool row_eps = is_int_[j] && opt_.dual_bound_row_eps;
    double vi = v;
    // dual_bound_err (T-0607): the largest error bound of a row's w, in x_j's units.
    const bool err_on = opt_.dual_bound_err;
    double werr = 0.0;
    for (const Entry& e : cols_[j]) {
      const Index i = e.idx;
      if (!row_alive_[i]) continue;
      const double a = e.val;
      // Lowering x_j hurts a lower side for a > 0, an upper side for a < 0 (raising: the other way round).
      const bool use_lb = down == (a > 0);
      const double side = inner_side(i, use_lb);
      if (!std::isfinite(side)) continue;
      double w;
      if (use_lb) {  // a x_j + minact(others) >= rlb
        if (nmin_inf_[i] != 0) return 0;
        w = (side - (minact_[i] - a * own)) / a;
      } else {  // a x_j + maxact(others) <= rub
        if (nmax_inf_[i] != 0) return 0;
        w = (side - (maxact_[i] - a * own)) / a;
      }
      v = down ? std::max(v, w) : std::min(v, w);
      if (row_eps) {
        const double eps = 1e-9 / std::max(1.0, std::abs(a));
        vi = down ? std::max(vi, w - eps) : std::min(vi, w + eps);
      }
      if (err_on) {
        // w's rounding against the exact (side - others' activity) / a: the snapshot's n products and n - 1 sums
        // (fused or not), the own term's product and its difference, the side's difference and the quotient: at most
        // (n + 4) ulp of (sum of |terms| + |side|) / |a| to first order; 4 n of them cover it for n >= 2 (a row of
        // x_j alone leaves no others' terms: the quotient's rounding only). Where the terms cancel this is all of w.
        const double mag = (use_lb ? absmin_[i] : absmax_[i]) + std::abs(side);
        const double n = static_cast<double>(std::max<Index>(1, row_size_[i]));
        werr = std::max(werr, 4.0 * 0x1p-53 * mag * n / std::abs(a));
      }
    }
    const double tol = 1e-9 * (1.0 + std::abs(v));
    // The rounded bound, today's (err false) or dual_bound_err's (err true). An integer column's bound is its need
    // rounded outward; only rounding error may be taken off first, absolutely. A relative 1e-9 rounded v = 1e8 + 0.05
    // down to ub = 1e8, which no longer reaches the rows' need, and a costlier column filled the gap (wrong since
    // v0.5.0, default settings; T-0106's dualbound1, T-0101). Absolute in the column's units it is still |a| 1e-9 in
    // a row's: w = 9.3e-10 through a = -1.77e6 rounded to 0, short by 1.6e-3 in the row (row_eps takes it in the
    // row's units; T-0205). A continuous column's v is relaxed by tol, an integral value kept (csched008's makespan:
    // 190, not 190 + 1.9e-7). dual_bound_err: an integer column's need is moved out by werr before the rounding; a
    // continuous column's v by werr where that exceeds tol, an integral value within tol beyond it taken instead (as
    // relax_up takes one within tol of v).
    auto rounded = [&](bool err) {
      if (is_int_[j]) {
        if (down) {
          const double base = row_eps ? vi : v - 1e-9;
          return std::ceil(err ? base + werr : base);
        }
        const double base = row_eps ? vi : v + 1e-9;
        return std::floor(err ? base - werr : base);
      }
      if (err && werr > tol) {
        if (down) {
          const double ve = v + werr, r = std::ceil(ve);
          return r - ve <= tol ? r : ve;
        }
        const double ve = v - werr, r = std::floor(ve);
        return ve - r <= tol ? r : ve;
      }
      return down ? relax_up(v, tol) : -relax_up(-v, tol);
    };
    // The bound a rounded value makes, NaN for none: a continuous one that tightens by less than 1e-3 (relative) or
    // lies beyond kMaxContBound, or one that does not tighten.
    auto made = [&](double c) {
      constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
      if (down) {
        if (!is_int_[j]) {
          if (std::isfinite(ub_[j]) && c > ub_[j] - 1e-3 * std::max(1.0, std::abs(ub_[j]))) return kNone;
          if (std::abs(c) > kMaxContBound && c > lb_[j]) return kNone;
        }
        c = std::max(c, lb_[j]);
        return c < ub_[j] ? c : kNone;
      }
      if (!is_int_[j]) {
        if (std::isfinite(lb_[j]) && c < lb_[j] + 1e-3 * std::max(1.0, std::abs(lb_[j]))) return kNone;
        if (std::abs(c) > kMaxContBound && c < ub_[j]) return kNone;
      }
      c = std::min(c, ub_[j]);
      return c > lb_[j] ? c : kNone;
    };
    const double b = made(rounded(err_on));
    if (err_on) {
      // dual_bound_err acts here where the bound made (or none) is not today's, to the bit: counted (a presolve that
      // counts none is the one without the switch).
      const double b0 = made(rounded(false));
      const bool same = std::isnan(b) ? std::isnan(b0) : b == b0 && std::signbit(b) == std::signbit(b0);
      if (!same) {
        ++(is_int_[j] ? stats_.dual_bound_err_int : stats_.dual_bound_err);
        g_dual_bound_err.fetch_add(1, std::memory_order_relaxed);
        if (log_.verbosity() >= 4) {
          log_.log(4, "  dual bound: %s col %d %s %.17g, not %.17g (MILP_DUALBD_ERR, margin %.3g; nan: none)\n",
                   is_int_[j] ? "integer" : "continuous", j, down ? "ub" : "lb", b, b0, werr);
        }
      }
    }
    if (std::isnan(b)) return 0;
    if (down) {
      if (log_.verbosity() >= 4) log_.log(4, "  dual bound: col %d ub %g -> %g\n", j, ub_[j], b);
      if (b == lb_[j]) settle_margin(j, true), val_fix(j, b, true);
      ub_[j] = b;
      src_reset(j);
    } else {
      if (log_.verbosity() >= 4) log_.log(4, "  dual bound: col %d lb %g -> %g\n", j, lb_[j], b);
      if (b == ub_[j]) settle_margin(j, false), val_fix(j, b, false);
      lb_[j] = b;
      src_reset(j);
    }
    ++stats_.bound_changes;
    ++stats_.dual_bounds;
    return 1;
  }

  // Dominated columns: x_j dominates x_k if c_j <= c_k and moving a unit from x_k to x_j never hurts a row
  // (a_ij <= a_ik in rows with only an upper side, >= with only a lower side, = in ranged rows) or integrality.
  // Some optimal solution then has x_k = lb_k or x_j = ub_j: with ub_j = inf, x_k is fixed to lb_k; otherwise
  // x_k is bounded by what the rows allow with x_j = ub_j (fixed if that excludes every value above lb_k).
  long long dominated_cols() {
    long long ch = 0;
    // Row activities; a snapshot stays conservative since bounds only tighten during the pass.
    std::vector<double> minact(m_, 0.0), maxact(m_, 0.0);
    std::vector<int> nmin_inf(m_, 0), nmax_inf(m_, 0);
    long long nnz = 0;
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      for (const Entry& e : cols_[j]) {
        if (!row_alive_[e.idx]) continue;
        ++nnz;
        const double bl = e.val > 0 ? lb_[j] : ub_[j], bh = e.val > 0 ? ub_[j] : lb_[j];
        if (small_bound(bl)) minact[e.idx] += e.val * bl; else ++nmin_inf[e.idx];
        if (small_bound(bh)) maxact[e.idx] += e.val * bh; else ++nmax_inf[e.idx];
      }
    }
    // dominated_carry (T-0703): the sums of the snapshot's |terms|, for its rounding error. A loop of its own: the
    // sums above keep their expressions (and a fused multiply-add where the compiler makes one).
    const bool err_on = opt_.dominated_carry;
    std::vector<double> absmin, absmax;
    if (err_on) {
      for (Index i = 0; i < m_ && crange_; ++i) {
        if (row_alive_[i]) charges_retake(i);  // the records that row_err reads
      }
      absmin.assign(m_, 0.0);
      absmax.assign(m_, 0.0);
      for (Index j = 0; j < n_; ++j) {
        if (!col_alive_[j]) continue;
        for (const Entry& e : cols_[j]) {
          if (!row_alive_[e.idx]) continue;
          const double bl = e.val > 0 ? lb_[j] : ub_[j], bh = e.val > 0 ? ub_[j] : lb_[j];
          if (small_bound(bl)) absmin[e.idx] += std::abs(e.val * bl);
          if (small_bound(bh)) absmax[e.idx] += std::abs(e.val * bh);
        }
      }
    }
    // By how much row i's exact side less the others' activity may lie off the computed difference, in the row's
    // units: rec, the side's recorded rounding (elb_ / eub_); the rounding and margins the row's carry holds, without
    // its feasibility tolerances (carry_ less ftol_, as probe_carry_round: a point that meets the original rows meets
    // the equations put into this one, so it needs no share of their tolerance); and the rounding of the activity (n
    // products and n - 1 sums, two terms taken out and x_j's at ub_j, jt, put in, the difference and the quotient: at
    // most (n + 6) ulp of the |terms| + |side|; 4 n of them cover it for n >= 2). A NaN decides nothing (the callers'
    // comparisons fail with it, and std::max keeps its first argument then).
    // dominated_carry_round (T-0858): nor of the tolerance in the margins of the continuous columns fixed in it (mtol_
    // has both): that point meets the rows that gave the columns their bounds too.
    const std::vector<double>* tolerance = &ftol_;
    auto row_err = [&](Index i, double rec, double side, double absact, double jt) {
      const double n = static_cast<double>(std::max<Index>(2, row_size_[i]));
      return rec + std::max(carry_[i] - (*tolerance)[i], 0.0) +
             4.0 * 0x1p-53 * n * (absact + std::abs(side) + std::abs(jt));
    };
    std::vector<double> coefk(m_, 0.0);
    std::vector<Index> stamp_k(m_, -1), stamp_j(m_, -1);
    std::vector<char> touched(n_, 0);  // changed in this pass: neither dominated again nor dominating
    long long limit = 20 * nnz + 1000000;
    long long work = 0;
    // Resume mode (PresolveOptions::dominated_resume), all in counted work: the first call fixes the base slice
    // (the default pass's limit, or dominated_resume_work) and the budget (kBudget slices). A slice starts at the
    // cursor and ends at its limit or at the last column (the next slice starts at column 0 again); its limit
    // doubles after each slice that ends at its limit and removes at least kMinRate columns per 1e6 work, up to
    // kMaxSlice bases, and is one base otherwise. Slices below that rate add their work to a waste account; the
    // step goes back to the default pass once the budget is spent or the waste reaches kWaste bases.
    constexpr long long kMaxSlice = 8, kBudget = 100, kWaste = 3;
    constexpr double kMinRate = 1.0;
    const bool resume = opt_.dominated_resume && !domcol_stop_;
    if (resume) {
      if (domcol_base_ == 0) {
        domcol_base_ = opt_.dominated_resume_work > 0 ? opt_.dominated_resume_work : limit;
        domcol_budget_ = kBudget * domcol_base_;
      }
      limit = std::min(domcol_slice_ * domcol_base_, std::max(1LL, domcol_budget_ - domcol_spent_));
    }
    const Index row_cap = resume ? n_ : 1000;
    const Index k0 = resume && domcol_cursor_ < n_ ? domcol_cursor_ : 0;
    long long tried = 0;
    // Moving delta from x_k to x_j changes row i by (aj - ak) delta.
    auto row_ok = [&](Index i, double aj, double ak) {
      const bool lo = std::isfinite(rlb_[i]), hi = std::isfinite(rub_[i]);
      if (lo && hi) return aj == ak;
      if (hi) return aj <= ak;
      if (lo) return aj >= ak;
      return true;
    };
    // Resume mode: a pair is checked only if x_j has as many live entries as x_k has rows that need an entry of
    // x_j (row_ok(i, 0, a_ik) false) and vice versa (row_ok(i, a_ij, 0) false); the check fails otherwise.
    // The same with the rows as bits (row i: bit i mod 64): x_k's needing rows must be among x_j's rows, x_j's
    // forbidding rows among x_k's. Its work (nnz) counts in the budget and the rate, not in the slice's limit:
    // every slice examines at least one column.
    struct ColSig {
      uint64_t rows = 0, need = 0, forb = 0;
      Index live = 0, nneed = 0, nforb = 0;
    };
    std::vector<ColSig> sig;
    const long long prep = resume ? nnz : 0;
    if (resume) {
      sig.assign(n_, ColSig{});
      for (Index j = 0; j < n_; ++j) {
        if (!col_alive_[j]) continue;
        ColSig& s = sig[j];
        for (const Entry& e : cols_[j]) {
          if (!row_alive_[e.idx]) continue;
          const uint64_t bit = uint64_t{1} << (static_cast<unsigned>(e.idx) & 63u);
          ++s.live, s.rows |= bit;
          if (!row_ok(e.idx, 0.0, e.val)) ++s.nneed, s.need |= bit;
          if (!row_ok(e.idx, e.val, 0.0)) ++s.nforb, s.forb |= bit;
        }
      }
    }
    Index k = k0;
    for (; k < n_ && work < limit && status_ == PresolveStatus::Reduced; ++k) {
      if (!col_alive_[k] || lb_[k] == ub_[k] || !small_bound(lb_[k]) || touched[k]) continue;
      Index cand = -1;
      for (const Entry& e : cols_[k]) {
        if (row_alive_[e.idx] && (cand < 0 || row_size_[e.idx] < row_size_[cand])) cand = e.idx;
        if (row_alive_[e.idx]) stamp_k[e.idx] = k, coefk[e.idx] = e.val;
      }
      if (resume) work += static_cast<long long>(cols_[k].size());
      if (cand < 0 || row_size_[cand] > row_cap) continue;
      if (resume) work += static_cast<long long>(rows_[cand].size());
      ++tried;
      const ColSig sk = resume ? sig[k] : ColSig{};
      for (const Entry& c : rows_[cand]) {
        const Index j = c.idx;
        if (resume) {
          const ColSig& sj = sig[j];
          if (sj.live < sk.nneed || sk.live < sj.nforb || (sk.need & ~sj.rows) != 0 || (sj.forb & ~sk.rows) != 0) continue;
        }
        if (j == k || !col_alive_[j] || touched[j] || lb_[j] == ub_[j]) continue;
        if (cost_[j] > cost_[k]) continue;
        const bool j_unbounded = ub_[j] == kInf;
        // The shift must keep both integral: same type, or any x_k into an unbounded continuous x_j.
        if (is_int_[j] != is_int_[k] && !(is_int_[k] && j_unbounded)) continue;
        work += col_size_[j] + col_size_[k];
        bool dom = true;
        for (const Entry& e : cols_[j]) {
          if (!row_alive_[e.idx]) continue;
          stamp_j[e.idx] = j;
          dom = dom && row_ok(e.idx, e.val, stamp_k[e.idx] == k ? coefk[e.idx] : 0.0);
        }
        for (const Entry& e : cols_[k]) {
          if (dom && row_alive_[e.idx] && stamp_j[e.idx] != j) dom = row_ok(e.idx, 0.0, e.val);
        }
        if (!dom) continue;
        // The upper bound that x_j's dominance gives x_k, NaN for none. err (dominated_carry): each row decides only
        // what its error (row_err) leaves decided. Off, the rows' sides and activities are read as exact.
        //
        // With x_j = ub_j, lowering x_k to lb_k never hurts if c_k >= 0 and every row that locks x_k downwards
        // still holds at x_k = lb_k for all values of the other columns: x_k = lb_k in some optimal solution
        // either way (set covering: x_j covers every row of x_k at no more cost).
        // The row may be short of its side only by what the feasibility tolerance allows, absolutely, in the row and
        // in x_k's units (x_k = lb_k cuts the points where x_k makes up the shortfall). A relative 1e-9 let x_k go
        // although the row was 0.05 short at a side of 1e8 (domcol1: a cheap x_k fixed to 0, a dear column made up
        // the 0.05, and a second step on the same row then found the model infeasible: wrong since v0.5.0, default
        // settings; T-0106, T-0101).
        auto dominated_ub = [&](bool err) -> double {
          constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
          if (j_unbounded) return lb_[k];
          bool down_free = cost_[k] >= 0.0 && small_bound(ub_[j]);
          for (const Entry& e : cols_[k]) {
            if (!down_free) break;
            const Index i = e.idx;
            if (!row_alive_[i]) continue;
            const double a = e.val;
            const double aj = stamp_j[i] == j ? get_coef(i, j) : 0.0;
            auto short_tol = [&](double side) {
              return std::min(1e-9 * (1.0 + std::abs(side)), opt_.feas_tol * std::min(1.0, std::abs(a)));
            };
            // err: the exact row may be short by its error more than the stored one (elb_ / eub_ bound a side's
            // rounding outward only: here its size stands for the inward one, beside the carry's).
            if (a > 0 && std::isfinite(rlb_[i])) {
              const double jmin = aj > 0 ? lb_[j] : ub_[j];
              const int inf = nmin_inf[i] - (aj != 0.0 && !small_bound(jmin) ? 1 : 0);
              const double jc = aj != 0.0 && small_bound(jmin) ? aj * jmin : 0.0;
              const double act = minact[i] - jc + aj * ub_[j], side = inner_side(i, true);
              double tol = short_tol(side);
              if (err) tol -= row_err(i, std::abs(elb_[i]), side, absmin[i], aj * ub_[j]);
              down_free = inf == 0 && act >= side - tol;
            } else if (a < 0 && std::isfinite(rub_[i])) {
              const double jmax = aj > 0 ? ub_[j] : lb_[j];
              const int inf = nmax_inf[i] - (aj != 0.0 && !small_bound(jmax) ? 1 : 0);
              const double jc = aj != 0.0 && small_bound(jmax) ? aj * jmax : 0.0;
              const double act = maxact[i] - jc + aj * ub_[j], side = inner_side(i, false);
              double tol = short_tol(side);
              if (err) tol -= row_err(i, std::abs(eub_[i]), side, absmax[i], aj * ub_[j]);
              down_free = inf == 0 && act <= side + tol;
            }
          }
          if (down_free) return lb_[k];
          // Bounds on x_k from its rows with x_j = ub_j (and the others at their activity bounds). nube (err): each
          // row's moved out by its error. A continuous column is fixed where nube too is at its lower bound, at nub.
          double nub = ub_[k], nube = ub_[k];
          for (const Entry& e : cols_[k]) {
            const Index i = e.idx;
            if (!row_alive_[i]) continue;
            const double a = e.val;
            const double aj = stamp_j[i] == j ? get_coef(i, j) : 0.0;
            if (a > 0 && std::isfinite(rub_[i])) {
              const double jmin = aj > 0 ? lb_[j] : ub_[j];
              const int inf = nmin_inf[i] - (aj != 0.0 && !small_bound(jmin) ? 1 : 0);
              if (inf != 0) continue;
              const double jc = aj != 0.0 && small_bound(jmin) ? aj * jmin : 0.0;
              const double rest = minact[i] - a * lb_[k] - jc + aj * ub_[j];
              const double q = (rub_[i] - rest) / a;
              nub = std::min(nub, q);
              if (err) nube = std::min(nube, q + row_err(i, std::max(eub_[i], 0.0), rub_[i], absmin[i], aj * ub_[j]) / a);
            } else if (a < 0 && std::isfinite(rlb_[i])) {
              const double jmax = aj > 0 ? ub_[j] : lb_[j];
              const int inf = nmax_inf[i] - (aj != 0.0 && !small_bound(jmax) ? 1 : 0);
              if (inf != 0) continue;
              const double jc = aj != 0.0 && small_bound(jmax) ? aj * jmax : 0.0;
              const double rest = maxact[i] - a * lb_[k] - jc + aj * ub_[j];
              const double q = (rlb_[i] - rest) / a;
              nub = std::min(nub, q);
              if (err) nube = std::min(nube, q + row_err(i, std::max(-elb_[i], 0.0), rlb_[i], absmax[i], aj * ub_[j]) / -a);
            }
          }
          if (!err) nube = nub;
          const double tol = 1e-9 * (1.0 + std::abs(nub));
          if (is_int_[k]) {
            nub = std::floor(nube + 1e-6);
          } else if (nube > lb_[k] + tol) {
            return kNone;  // continuous columns are only fixed
          }
          nub = std::max(nub, lb_[k]);
          return nub < ub_[k] ? nub : kNone;
        };
        const auto same_ub = [](double a, double b) {
          return std::isnan(a) ? std::isnan(b) : a == b && std::signbit(a) == std::signbit(b);
        };
        double nub = dominated_ub(err_on);
        if (mround_) {
          // dominated_carry_round acts here where the bound made (or none) is not dominated_carry's, to the bit: counted.
          const double nub1 = nub;
          tolerance = &mtol_;
          nub = dominated_ub(true);
          tolerance = &ftol_;
          if (!same_ub(nub, nub1)) {
            ++(is_int_[k] ? stats_.dominated_carry_round_int : stats_.dominated_carry_round);
            g_dominated_carry_round.fetch_add(1, std::memory_order_relaxed);
            if (log_.verbosity() >= 4) {
              log_.log(4, "  col %d dominates %s col %d: ub %.17g, not %.17g (MILP_DOM_CARRY_ROUND; nan: none)\n", j,
                       is_int_[k] ? "integer" : "continuous", k, nub, nub1);
            }
          }
        }
        if (err_on) {
          // dominated_carry acts here where the bound made (or none) is not today's, to the bit: counted (a presolve
          // that counts none is the one without the switch).
          const double nub0 = dominated_ub(false);
          if (!same_ub(nub, nub0)) {
            ++(is_int_[k] ? stats_.dominated_carry_int : stats_.dominated_carry);
            g_dominated_carry.fetch_add(1, std::memory_order_relaxed);
            if (log_.verbosity() >= 4) {
              log_.log(4, "  col %d dominates %s col %d: ub %.17g, not %.17g (MILP_DOM_CARRY; nan: none)\n", j,
                       is_int_[k] ? "integer" : "continuous", k, nub, nub0);
            }
          }
        }
        if (std::isnan(nub)) continue;
        if (log_.verbosity() >= 4) log_.log(4, "  col %d dominates col %d: ub %g -> %g\n", j, k, ub_[k], nub);
        if (nub == lb_[k]) settle_margin(k, true), val_fix(k, nub, true);
        ub_[k] = nub;
        src_reset(k);
        touched[k] = 1;
        ++stats_.bound_changes;
        ++stats_.dominated;
        ++ch;
        break;
      }
    }
    const bool at_limit = work >= limit && k < n_;
    if (resume) {
      domcol_cursor_ = at_limit ? k : 0;
      work += prep;
      domcol_spent_ += work;
      const bool useful = ch > 0 && static_cast<double>(ch) * 1e6 >= kMinRate * static_cast<double>(work);
      if (!useful) domcol_waste_ += work;
      if (domcol_spent_ >= domcol_budget_ || domcol_waste_ >= kWaste * domcol_base_) domcol_stop_ = true;
      domcol_slice_ = at_limit && useful ? std::min(2 * domcol_slice_, kMaxSlice) : 1;
    } else {
      domcol_cursor_ = 0;  // after the stop: the default pass has looked at every column
    }
    log_.log(3, "Presolve dominated columns%s: %lld fixed or bounded, columns %d..%d of %d (%lld tried), work %lld / %lld%s%s\n",
             resume ? " (resume)" : "", ch, static_cast<int>(k0), static_cast<int>(k), static_cast<int>(n_), tried, work,
             limit, at_limit ? " (limit)" : "", resume && domcol_stop_ ? ", resume stops" : "");
    return ch;
  }

  // A continuous column with one lock on the side its cost prefers (PresolveOptions::dual_eq, MILP_PRESOLVE_DUAL_EQ, off).
  // Say c_j >= 0, exactly one live row r keeps x_j from falling, r has one side, and x_j's lower bound is infinite or
  // implied by r: whatever values r's other columns take within their bounds, the x_j at which r is tight is not below it.
  // Then some optimal point has r tight. Take any feasible point and lower x_j until r is tight: r does become tight, at a
  // finite x_j; every other row still holds (none of them keeps x_j from falling), so does x_j's bound (r implies it), no
  // other column moves, an integer one least of all, and the objective does not get worse. So r may become an equation. Its
  // points are feasible points of the problem before, and the problem that has the equation is a problem like the one
  // before, so the argument holds again for the next row: they are taken one after the other, each judged with the
  // equations already made. Mirrored for c_j <= 0 and one row that keeps x_j from rising; without a cost either will do.
  //
  // x_j's implied bound is dropped with it. The aggregation and substitution steps then take x_j out where they can.
  // b1c1s1: the continuous y between a flow and its setup binary (x <= 480 y, y <= u, cost 0) goes away as y = x / 480, the
  // rows x <= 480 u remain, and the coefficient step makes them x <= 120 u (the presolved model's LP 4085.4 -> 4588.1).
  //
  // The argument is for exact numbers. Once r is an equation, nothing may move its side inwards any more: the row cannot
  // give way as the inequality did, and a dear column may have to make up for it. Two guards below are for that; a row that
  // they keep stays an inequality, which is always right.
  //
  // At 2 a first pass changes nothing and counts the rows that the second would make equations, each once. The step acts
  // from the first round on in which they are at least dual_eq_share of the rows left, and then in every round. That only
  // says whether the step runs: no count can make an answer wrong.
  long long dual_equations() {
    if (opt_.dual_eq >= 2 && !dual_eq_acts_) {
      long long alive = 0;
      for (Index i = 0; i < m_; ++i) alive += row_alive_[i] ? 1 : 0;
      const long long would = dual_equations_pass(false);
      if (halted()) return 0;
      dual_eq_acts_ = would > 0 && static_cast<double>(would) >= opt_.dual_eq_share * static_cast<double>(alive);
      if (would > 0) {
        log_.log(dual_eq_acts_ ? 1 : 3, "Presolve dual equations: round %d, %lld of %lld rows (%.4f) alone keep a continuous "
                 "column from moving where its cost allows it: %s (MILP_PRESOLVE_DUAL_EQ)\n", stats_.rounds, would, alive,
                 static_cast<double>(would) / static_cast<double>(alive),
                 dual_eq_acts_ ? "they become equations from now on" : "left");
      }
      if (!dual_eq_acts_) return 0;
    }
    const long long cost0 = stats_.dual_eq_kept_cost, side0 = stats_.dual_eq_kept_side;
    const long long ch = dual_equations_pass(true);
    if (ch > 0 && stats_.dual_eq_round == 0) stats_.dual_eq_round = stats_.rounds;
    if (ch > 0 || stats_.dual_eq_kept_cost > cost0 || stats_.dual_eq_kept_side > side0) {
      log_.log(3, "Presolve dual equations: round %d, %lld rows made equations, %lld kept by the objective's line %.3g, %lld for "
               "their side's rounding\n", stats_.rounds, ch, stats_.dual_eq_kept_cost - cost0, cost_line_,
               stats_.dual_eq_kept_side - side0);
    }
    return ch;
  }

  // The line of magnitude_line() for the objective: the input's largest |c_j| x |bound|, at least feas_tol x 2^49.
  double objective_line() const {
    double m0 = std::ldexp(opt_.feas_tol, 49);
    for (Index j = 0; j < n_; ++j) m0 = std::max(m0, std::abs(cost_[j]) * col_mag(j, 0.0));
    return m0;
  }

  // The equation made of row r may go out through any column k of it, not only through x_j (an elastic row through its
  // slack). That puts |c_k / a_rk| times the row's magnitudes into the objective, where keep_magnitude() does not look.
  // Beyond the line the objective's constant is rounded by more than what is left of the costs is worth: a slack of cost
  // 3711 in a row at 6.17e8 put 2.3e12 there and left true costs of 8e-8, which no LP tolerance sees (54.05015842 for
  // 54.04989162; scaled_tight_row 14160102 #11224, T-1416). False: the row stays an inequality.
  bool cost_keeps_magnitude(Index r) const {
    if (!(cost_line_ < kInf)) return true;
    double big = 0.0;
    if (small_bound(rlb_[r])) big = std::max(big, std::abs(rlb_[r]));
    if (small_bound(rub_[r])) big = std::max(big, std::abs(rub_[r]));
    for (const Entry& e : rows_[r]) {
      if (col_alive_[e.idx]) big = std::max(big, std::abs(e.val) * col_mag(e.idx, 0.0));
    }
    for (const Entry& e : rows_[r]) {
      if (col_alive_[e.idx] && std::abs(cost_[e.idx] / e.val) * big > cost_line_) return false;
    }
    return true;
  }

  // One pass of the step over the columns. act: makes the equations, and returns how many. Else it changes nothing and
  // returns how many rows it would take, each once. The solve's limits end it between two columns, and so does the cap of
  // dual_aggregate() on the entries that it looks at, which are a unit of work each: the equations made so far are whole,
  // and a count that is cut short is at most too low.
  long long dual_equations_pass(bool act) {
    long long ch = 0, nnz = 0;
    for (Index i = 0; i < m_; ++i) nnz += row_alive_[i] ? row_size_[i] : 0;
    const long long limit = 20 * nnz + 1000000;
    long long looked = 0, counted = 0, next = 0;  // entries; those in the work count; where the limits are asked again
    std::vector<char> seen(act ? 0 : static_cast<size_t>(m_), 0);
    for (Index j = 0; j < n_ && looked < limit && status_ == PresolveStatus::Reduced; ++j) {
      if (!col_alive_[j] || is_int_[j] || col_size_[j] < 2 || col_size_[j] > 1000) continue;
      if (looked >= next) {
        work::add(looked - counted);
        counted = looked;
        next = looked + 1000;
        if (halted()) {
          if (opt_.deadline) stats_.stopped_step = act ? 6 : 5;
          break;
        }
      }
      for (int dir = 0; dir < 2; ++dir) {  // 0: prefers down, 1: prefers up
        if (dir == 0 ? cost_[j] < 0.0 : cost_[j] > 0.0) continue;
        Index r = -1;
        double ar = 0.0;
        bool one = true;
        for (const Entry& e : cols_[j]) {
          ++looked;
          const Index i = e.idx;
          if (!row_alive_[i]) continue;
          // The side of row i that keeps x_j from moving in the preferred direction.
          const bool lock = dir == 0 ? (e.val > 0 ? std::isfinite(rlb_[i]) : std::isfinite(rub_[i]))
                                     : (e.val > 0 ? std::isfinite(rub_[i]) : std::isfinite(rlb_[i]));
          if (!lock) continue;
          if (r >= 0) {
            one = false;
            break;
          }
          r = i;
          ar = e.val;
        }
        if (!one || r < 0) continue;
        if (std::isfinite(rlb_[r]) && std::isfinite(rub_[r])) continue;  // an equation or a ranged row
        if (row_size_[r] < 2 || row_size_[r] > 1000) continue;
        if (!act && seen[r]) continue;
        // r tight: a_r x_j = side - (activity of the others). The bound of x_j on the preferred side must hold then.
        if (act) charges_retake(r);  // (the side may go back in; as an equation it stays)
        const double side = std::isfinite(rlb_[r]) ? rlb_[r] : rub_[r];
        const double bound = dir == 0 ? lb_[j] : ub_[j];
        if (std::isfinite(bound)) {
          // dir 0: need (side - act) / a_r >= lb_j for all activities; dir 1: <= ub_j.
          double lo = 0.0, hi = 0.0;
          bool flo = true, fhi = true;
          looked += static_cast<long long>(rows_[r].size());
          for (const Entry& e : rows_[r]) {
            const Index k = e.idx;
            if (!col_alive_[k] || k == j) continue;
            const double bl = e.val > 0 ? lb_[k] : ub_[k], bh = e.val > 0 ? ub_[k] : lb_[k];
            if (small_bound(bl)) lo += e.val * bl; else flo = false;
            if (small_bound(bh)) hi += e.val * bh; else fhi = false;
          }
          // The value of x_j ranges over (side - [lo, hi]) / a_r.
          double vmin = -kInf, vmax = kInf;
          if (ar > 0) {
            if (fhi) vmin = (side - hi) / ar;
            if (flo) vmax = (side - lo) / ar;
          } else {
            if (flo) vmin = (side - lo) / ar;
            if (fhi) vmax = (side - hi) / ar;
          }
          // Implied to rounding error only: with the tight row a hair beyond the bound (drayage-100-23: the row
          // gives 12946.9999969, the bound is 12947) the equation and the bound disagree at one value of the
          // other columns, and the doubleton aggregation, which moves the bound onto the partner with the
          // feasibility tolerance in row units, rounded that binary up to 1: the model came out infeasible.
          // At most a tenth of that tolerance's default: the relative part alone is 1e-4 at a bound of 1e7.
          const double tol = std::min(1e-11 * (1.0 + std::abs(bound)), 1e-7);
          if (dir == 0 ? !(vmin >= bound - tol) : !(vmax <= bound + tol)) continue;
        }
        // The side carries the rounding of magnitudes that are gone from the row (a column fixed at 7e7), which
        // cost_keeps_magnitude() cannot see. A step that takes the equation at its exact side (side_exact,
        // parallel_equation) moves it by that much, maybe inwards, after its columns' dual bounds were read from the stored
        // side, and a dear slack makes up for it: 1.7e-7 of the row was 1.5e-4 of the objective (-12.14957894 for
        // -12.14972756; scaled_one_lock 14160102 #10982, T-1416).
        if (std::abs(std::isfinite(rlb_[r]) ? elb_[r] : eub_[r]) > kDropTol) {
          if (act) ++stats_.dual_eq_kept_side;
          continue;
        }
        looked += 2 * static_cast<long long>(rows_[r].size());
        if (!cost_keeps_magnitude(r)) {
          if (act) ++stats_.dual_eq_kept_cost;
          continue;
        }
        if (!act) {
          seen[r] = 1;
          ++ch;
          break;
        }
        if (std::isfinite(bound)) {
          // The bound follows from the equation now: dropped, so that no later step reads the two together.
          if (dir == 0) lb_[j] = -kInf; else ub_[j] = kInf;
          src_reset(j);
        }
        charges_clear(r);  // (one record for both sides: its terms stay as they are)
        if (std::isfinite(rlb_[r])) eub_[r] = elb_[r]; else elb_[r] = eub_[r];
        if (std::isfinite(rlb_[r])) rub_[r] = rlb_[r]; else rlb_[r] = rub_[r];
        if (log_.verbosity() >= 4) log_.log(4, "  dual equation: row %d (col %d prefers %s)\n", r, j, dir == 0 ? "down" : "up");
        ++stats_.dual_eq;
        ++ch;
        break;
      }
    }
    work::add(looked - counted);
    stats_.dual_eq_work += looked;
    return ch;
  }

  // Dual aggregation onto a variable upper bound: a binary x_j with c_j <= 0 whose only up-lock is a one-sided row
  // r with a binary y such that r holds at y = 1 for all values of its other columns, and admits no x_j = 1 at
  // y = 0 (sum_{k in S} a_k x_k <= (sum_{k in S} a_k) y, or x_j <= y). Some optimal solution has x_j = y: y = 0
  // forces x_j = 0, and with y = 1 raising x_j to 1 keeps row r (redundant then) and x_j's other rows (none locks
  // it upwards) and does not increase the objective. x_j is substituted by y (neos-787933: 1764 rows "sum of 133
  // x_k <= 133 y" after dual fixing).
  long long dual_aggregate() {
    long long ch = 0, nnz = 0;
    for (Index i = 0; i < m_; ++i) nnz += row_alive_[i] ? row_size_[i] : 0;
    const long long limit = 20 * nnz + 1000000;
    long long work = 0;
    auto binary = [&](Index k) { return is_int_[k] && lb_[k] == 0.0 && ub_[k] == 1.0; };
    for (Index j = 0; j < n_ && work < limit && status_ == PresolveStatus::Reduced; ++j) {
      if (!col_alive_[j] || !binary(j) || cost_[j] > 0.0) continue;
      Index r = -1;
      double s = 0.0;  // row r as s * (row) <= b
      bool one = true;
      for (const Entry& e : cols_[j]) {
        const Index i = e.idx;
        if (!row_alive_[i] || !(e.val > 0 ? std::isfinite(rub_[i]) : std::isfinite(rlb_[i]))) continue;
        if (r >= 0 || (std::isfinite(rlb_[i]) && std::isfinite(rub_[i]))) {
          one = false;
          break;
        }
        r = i;
        s = e.val > 0 ? 1.0 : -1.0;
      }
      if (!one || r < 0 || row_size_[r] < 2 || row_size_[r] > 1000) continue;
      work += row_size_[r];
      const double b = s > 0 ? rub_[r] : -rlb_[r], bi = s > 0 ? inner_side(r, false) : -inner_side(r, true);
      double minact = 0.0, maxact = 0.0, aj = 0.0, amin = kInf;
      bool finite = true;
      for (const Entry& e : rows_[r]) {
        const Index k = e.idx;
        if (!col_alive_[k]) continue;
        if (!small_bound(lb_[k]) || !small_bound(ub_[k])) {
          finite = false;
          break;
        }
        const double a = s * e.val;
        amin = std::min(amin, std::abs(a));
        minact += a * (a > 0 ? lb_[k] : ub_[k]);
        maxact += a * (a > 0 ? ub_[k] : lb_[k]);
        if (k == j) aj = a;
      }
      if (!finite || !(aj > 0.0)) continue;
      // y: at y = 1 the maximum activity is maxact + a_y (y adds a_y lb_y = 0 to maxact); at y = 0 with x_j = 1 the
      // minimum one is minact - a_y + a_j (y adds a_y ub_y = a_y to minact, x_j a_j lb_j = 0).
      // "Redundant at y = 1" may be short only by what the feasibility tolerance allows, absolutely, in the row and in
      // the units of each of its columns: x_j = y = 1 takes the shortfall from the others. A relative 1e-9 took a
      // row 0.05 short at b = 1e8 as redundant, and x_j = y cut off the points with y = 1, x_j = 0 whose v used the
      // 0.05 (dualagg2: -10.1 instead of -49.1; wrong since v0.7.0, default settings; T-0106, T-0101).
      const double tol = std::min(1e-9 * (1.0 + std::abs(b)), opt_.feas_tol * std::min(1.0, amin));
      Index y = -1;
      for (const Entry& e : rows_[r]) {
        const Index k = e.idx;
        const double a = s * e.val;
        if (!col_alive_[k] || k == j || !(a < 0.0) || !binary(k)) continue;
        if (maxact + a <= bi + tol && minact - a + aj > b + opt_.feas_tol * (1.0 + std::abs(b))) {
          y = k;
          break;
        }
      }
      if (y < 0) continue;
      for (const Entry& e : cols_[j]) work += row_alive_[e.idx] ? row_size_[e.idx] : 0;
      if (log_.verbosity() >= 4) log_.log(4, "  dual aggregation: col %d = col %d (row %d)\n", j, y, r);
      substitute(j, 0.0, 1.0, {{y, -1.0}}, -1);
      ++stats_.dual_aggregations;
      ++ch;
    }
    return ch;
  }

  // Parallel rows: rows that are scalar multiples of each other are merged.
  long long parallel_rows() {
    long long ch = 0;
    // The normalized rows (sorted by column, scaled so the first value is 1) lie in one array and the rows with
    // equal hashes are found by sorting (hash, row) pairs: a hash map of row lists and one vector per row cost
    // more than the comparisons (neos-3402294-bobin: 2.1 s of a 3.2 s presolve in this step, most of it in the
    // map). The groups are independent of each other, so the order in which they are visited does not matter.
    std::vector<Entry>& norm = par_norm_;
    std::vector<double>& raw = par_raw_;
    std::vector<Index>& off = par_off_;
    std::vector<double>& first = par_first_;
    std::vector<std::pair<uint64_t, Index>>& keys = par_keys_;
    norm.clear();
    keys.clear();
    off.assign(m_ + 1, 0);
    first.assign(m_, 0.0);
    for (Index i = 0; i < m_; ++i) {
      off[i] = static_cast<Index>(norm.size());
      if (!row_alive_[i] || row_size_[i] < 2) continue;
      for (const Entry& e : rows_[i]) {
        if (col_alive_[e.idx]) norm.push_back(e);
      }
      const auto vb = norm.begin() + off[i], ve = norm.end();
      std::sort(vb, ve, [](const Entry& x, const Entry& y) { return x.idx < y.idx; });
      first[i] = vb->val;
      raw.resize(norm.size());
      uint64_t h = 1469598103934665603ULL ^ static_cast<size_t>(ve - vb);
      for (auto it = vb; it != ve; ++it) {
        Entry& e = *it;
        raw[static_cast<size_t>(it - norm.begin())] = e.val;
        e.val /= first[i];
        const auto q = static_cast<int64_t>(std::llround(e.val * 1e6));
        h = (h ^ static_cast<uint64_t>(e.idx)) * 1099511628211ULL;
        h = (h ^ static_cast<uint64_t>(q)) * 1099511628211ULL;
      }
      keys.push_back({h, i});
    }
    off[m_] = static_cast<Index>(norm.size());
    std::sort(keys.begin(), keys.end());  // equal hashes together, rows in increasing order within
    for (size_t g0 = 0, g1; g0 < keys.size(); g0 = g1) {
      for (g1 = g0 + 1; g1 < keys.size() && keys[g1].first == keys[g0].first; ++g1) {}
      if (g1 - g0 < 2) continue;
      for (size_t x = g0; x < g1 && status_ == PresolveStatus::Reduced; ++x) {
        const Index r1 = keys[x].second;
        if (!row_alive_[r1]) continue;
        const Index len1 = off[r1 + 1] - off[r1];
        for (size_t y = x + 1; y < g1; ++y) {
          const Index r2 = keys[y].second;
          if (!row_alive_[r2] || off[r2 + 1] - off[r2] != len1) continue;
          bool same = true;
          for (Index k = 0; k < len1 && same; ++k) {
            const Entry &e1 = norm[off[r1] + k], &e2 = norm[off[r2] + k];
            same = e1.idx == e2.idx && std::abs(e1.val - e2.val) <= 1e-12 * std::max(1.0, std::abs(e1.val));
          }
          if (!same) continue;
          // Keep the row with larger coefficients: its absolute tolerance is the strictest.
          const bool keep_first = std::abs(first[r1]) >= std::abs(first[r2]);
          const Index keep = keep_first ? r1 : r2, drop = keep_first ? r2 : r1;
          // drop = lambda * keep
          const double lambda = first[drop] / first[keep];
          // The merged problem has lambda a_keep x for drop's a_drop x: it leaves out sum_k (a_drop,k - lambda a_keep,k)
          // x_k, which moves drop by up to err |lambda| in its own units and keep by err in its own (|lambda| <= 1).
          // Merged only if err is at most a tenth of the feasibility tolerance (err enters keep's carry_ below). The
          // normalized coefficients agreed within 1e-12 max(1, |v|), an absolute 1e-12 below 1: rows 3.7e-12 apart
          // (relative, at 0.17) were merged after coefficient tightening, the side carried over moved by 3.6e-6, and an
          // integer column was rounded up to 1 by the row left (7 against 13; T-0107's fuzz, T-0121's root A; default
          // settings, since v0.5.0; T-0123). The rows those faults merged left out 3.6e-6 to 2.2e-3. At kDropTol
          // (1e-9) the step also kept pairs that leave out 2.7e-9: two equations that hold together only within
          // tolerance, which sparsify then combined into 2.3e-14 x = 3.7e-10 with x >= 31333, and the row forced x to
          // its bound (-12 against -16; the long fuzz, scaled_structured 1230101 case 1542).
          const double err_max = std::max(kDropTol, 0.1 * opt_.feas_tol);
          double err = 0.0;
          for (Index k = 0; k < len1 && err <= err_max; ++k) {
            const double ad = raw[static_cast<size_t>(off[drop] + k)], ak = raw[static_cast<size_t>(off[keep] + k)];
            err += dropped_term(ad - lambda * ak, ad, norm[off[drop] + k].idx) / std::abs(lambda);
          }
          if (err > err_max) {
            if (log_.verbosity() >= 4) log_.log(4, "  parallel rows %d, %d: not merged, left out %g\n", keep, drop, err);
            continue;
          }
          charges_retake(keep);
          charges_retake(drop);
          double l2 = lambda > 0 ? rlb_[drop] / lambda : rub_[drop] / lambda;
          double u2 = lambda > 0 ? rub_[drop] / lambda : rlb_[drop] / lambda;
          // drop's tolerance in keep's units: (feas_tol + carried) / |lambda|, plus the rounding of the division, plus
          // err, what the merge leaves out of drop (a point within drop's tolerance may miss l2/u2 by that much).
          double dmag = 0.0;
          if (std::isfinite(l2)) dmag = std::abs(l2);
          if (std::isfinite(u2)) dmag = std::max(dmag, std::abs(u2));
          const double dtol =
              row_tol(drop) / std::abs(lambda) + 4.0 * std::numeric_limits<double>::epsilon() * dmag + err;
          par_terms_.clear();  // coef_err_range: the terms below, as drop's sides get them
          // drop's sides' rounding in keep's units (elb_ / eub_): theirs and the division's (its exact residual).
          auto dres = [&](double sd, double q, double esd) {
            return std::isfinite(q) ? (std::fma(-q, lambda, sd) + esd) / lambda : 0.0;
          };
          double el2 = lambda > 0 ? dres(rlb_[drop], l2, elb_[drop]) : dres(rub_[drop], l2, eub_[drop]);
          double eu2 = lambda > 0 ? dres(rub_[drop], u2, eub_[drop]) : dres(rlb_[drop], u2, elb_[drop]);
          // And what keep's coefficients leave out of drop / lambda: (a_drop,k / lambda - a_keep,k) x_k, round-off
          // that dropped_term takes as 0 (exact residuals).
          for (Index k = 0; k < len1; ++k) {
            const double ad = raw[static_cast<size_t>(off[drop] + k)], ak = raw[static_cast<size_t>(off[keep] + k)];
            double lo = 0.0, hi = 0.0;
            const Index c = norm[off[drop] + k].idx;
            const double left_out = std::fma(-lambda, ak, ad) / lambda;
            if (!term_range(left_out, c, lo, hi)) continue;
            el2 -= hi;
            eu2 -= lo;
            if (crange_) {
              par_terms_.push_back({c, cgen_[c], left_out, hi});
              par_terms_.push_back({c, cgen_[c], left_out, lo});
            }
          }
          // agg_round_exact: drop = lambda keep exactly, coefficient by coefficient (away from underflow).
          bool par_trusted = track_;
          for (Index k = 0; k < len1 && par_trusted; ++k) {
            const double ad = raw[static_cast<size_t>(off[drop] + k)], ak = raw[static_cast<size_t>(off[keep] + k)];
            par_trusted = std::abs(ad) >= 0x1p-900 && std::abs(ak) >= 0x1p-900 && std::fma(-lambda, ak, ad) == 0.0;
          }
          // parallel_equation (T-0708): drop is an equation whose side's rounding is, in keep's units, more than a tenth
          // of the feasibility tolerance (err_max). The merged row would enforce that error: 5.07e-8 left by a column
          // fixed at 5.7e8 became 1.04e-5 over lambda = 0.0049, and 3 x0 + x1 = 8.99998962 for 9 has no integer point;
          // or keep's side and the equation's cross by it and the midpoint is in neither row. The merge takes the
          // equation at its exact side instead (the stored one plus the middle of its recorded rounding, rounded once
          // and the record rebased, as exact_equation does): still an equation, so the steps after it lose nothing.
          // Exact sides that are equal then cross by an ulp or two at most, and the midpoint below is right. Where the
          // terms the merged row leaves out make the exact side uncertain by more than err_max, both rows stay.
          if (opt_.parallel_equation && l2 == u2 && std::max(std::abs(el2), std::abs(eu2)) > err_max) {
            if (!(eu2 - el2 <= err_max)) {
              if (log_.verbosity() >= 4) {
                log_.log(4, "  parallel rows %d, %d: not merged, the equation's side %.17g (lambda %g) is known within [%g, %g] only\n",
                         keep, drop, l2, lambda, el2, eu2);
              }
              ++stats_.parallel_equation_kept;
              g_parallel_equation.fetch_add(1, std::memory_order_relaxed);
              continue;
            }
            const double b = l2, t = b + (0.5 * el2 + 0.5 * eu2);
            if (t != b) {
              l2 = u2 = t;
              el2 = rebase(b, el2, t);
              eu2 = rebase(b, eu2, t);
              if (log_.verbosity() >= 4) {
                log_.log(4, "  parallel rows %d, %d: the equation's side %.17g (lambda %g) taken as %.17g, its exact side (rounding [%g, %g])\n",
                         keep, drop, b, lambda, t, el2, eu2);
              }
              ++stats_.parallel_equation;
              g_parallel_equation.fetch_add(1, std::memory_order_relaxed);
            }
          }
          double l = std::max(rlb_[keep], l2), u = std::min(rub_[keep], u2);
          double el = l == rlb_[keep] ? elb_[keep] : el2, eu = u == rub_[keep] ? eub_[keep] : eu2;
          // A side taken from drop carries its rounding times 1 / |lambda| >= 1 into keep's units: drop's side
          // 8.4241263866 (c4 = 2.37e8 fixed into a row at 2e9, 7e-8 short of the exact 8.4241264565) became 1.35e-4
          // short at 16332.6, the point b3 + b5 = 1 on both exact rows missed the merged row by 8e-9 relative and the
          // optimum went (scaled_structured 3860001 #2759: 9 for 10). With parallel_carry the side is given back the
          // rounding by which its exact side lies beyond it (eu2 > 0, el2 < 0; as singleton_carry does, T-0365), up to
          // keep's own side; the rest stays in eub_ / elb_. An equation of drop keeps its side (T-0396; moved to its
          // exact side above with parallel_equation).
          // parallel_carry_out (T-0873): the sum v rounded to the nearest double lies up to half an ulp inside the exact
          // side where its exact error (TwoSum) says it went inward; the side is then the next double out (w), and its
          // recorded rounding is rebased to w (below 0 for an upper side: the exact side is inside it). Counted where the
          // stored side is another one than without the switch.
          if (opt_.parallel_carry && l2 < u2) {
            int out = 0;
            if (u == u2 && u2 < rub_[keep] && eu2 > 0.0) {
              const double v = u2 + eu2;
              const double w = opt_.parallel_carry_out && sum_err(u2, eu2, v) > 0.0 ? std::nextafter(v, kInf) : v;
              if (w >= rub_[keep]) {
                u = rub_[keep], eu = eub_[keep];
              } else {
                u = w, eu = w == v ? sum_err(u2, eu2, v) : rebase(u2, eu2, w);
              }
              if (w != v && v < rub_[keep]) ++out;
              ++stats_.parallel_carry;
            }
            if (l == l2 && l2 > rlb_[keep] && el2 < 0.0) {
              const double v = l2 + el2;
              const double w = opt_.parallel_carry_out && sum_err(l2, el2, v) < 0.0 ? std::nextafter(v, -kInf) : v;
              if (w <= rlb_[keep]) {
                l = rlb_[keep], el = elb_[keep];
              } else {
                l = w, el = w == v ? sum_err(l2, el2, v) : rebase(l2, el2, w);
              }
              if (w != v && v > rlb_[keep]) ++out;
              ++stats_.parallel_carry;
            }
            if (out > 0) {
              stats_.parallel_carry_out += out;
              g_parallel_carry_out.fetch_add(out, std::memory_order_relaxed);
            }
            if (log_.verbosity() >= 4 && (u != u2 || l != l2)) {
              log_.log(4, "  parallel rows %d, %d: drop's sides [%.17g, %.17g] (lambda %g, rounding %g %g) taken as [%.17g, %.17g]%s\n",
                       keep, drop, l2, u2, lambda, el2, eu2, l, u, out > 0 ? ", rounded outward (MILP_PARALLEL_CARRY_OUT)" : "");
            }
          }
          if (l > u) {
            // A point within both rows' tolerances exists unless the sides are apart by more than their sum: the old
            // test, feas_tol x scale / |first coefficient of keep|, divided a tolerance in keep's units by keep's
            // coefficient (INFEASIBLE over -5.8e-17 against 1.65e-12), and the rounding of the fixings that entered
            // the sides (1e-8 at 787) was no tolerance at all (since v0.5.0, default settings; T-0116).
            const double scale = std::max({1.0, std::abs(l), std::abs(u)});
            const double tol = std::max(opt_.feas_tol * scale / std::max(1.0, std::abs(first[keep])), row_tol(keep) + dtol);
            if (log_.verbosity() >= 4) {
              log_.log(4, "  parallel rows %d, %d: sides cross by %g (lambda %g, tolerance %g, left out %g, exact sides %g %g)\n",
                       keep, drop, l - u, lambda, tol, err, el, eu);
            }
            // Crossed stored sides whose exact sides (el / eu: the sides' rounding, the division by lambda and the
            // terms the merged row leaves out, over the columns' bounds) do not cross: a point may satisfy both rows
            // exactly, and the midpoint can miss every such point (at x5 = 1 it needed y1 beyond its bound, where the
            // rows left y1 a band; scaled_covering 2240002 #1777). Both rows stay (parallel_cross; T-0372).
            if (opt_.parallel_cross && l + el <= u + eu) {
              if (log_.verbosity() >= 4) log_.log(4, "  parallel rows %d, %d: not merged, the exact sides do not cross\n", keep, drop);
              ++stats_.parallel_kept;
              continue;
            }
            if (l - u > tol) {
              status_ = PresolveStatus::Infeasible;
              log_.log(3, "Presolve: parallel rows %d, %d contradict\n", r1, r2);
              return ch;
            }
            l = u = 0.5 * (l + u);
            el = eu = 0.0;
            charges_clear(keep);
            par_trusted = false;  // a point within tolerance: neither row's exact side
          } else if (crange_) {
            // A side taken from drop has drop's terms over lambda (a negative one: those of its other side) and the
            // ones that keep's coefficients leave out of it.
            for (const bool lower : {true, false}) {
              if (lower ? l == rlb_[keep] : u == rub_[keep]) continue;
              charges_clear(keep, lower);
              charges_join(charges(keep, lower), 1.0 / lambda, charges(drop, lower == (lambda > 0.0)));
              for (size_t t = lower ? 0 : 1; t < par_terms_.size(); t += 2) {
                charges(keep, lower).terms.push_back(par_terms_[t]);
              }
              side_went_out(keep, lower, lower ? l2 - l : u - u2);  // (parallel_carry)
            }
          }
          // agg_round_exact: the merged row is keep's coefficients with the sides of both: trusted when both rows were
          // and drop = lambda keep exactly (each a_drop,k - lambda a_keep,k is 0: drop's exact sides over lambda bound
          // keep's terms exactly), the divisions' residuals and the records going into el / eu; rounded when either
          // row was, or any of those is nonzero.
          if (track_) {
            const bool rounded =
                ((rst_[keep] | rst_[drop]) & kRowRounded) || el != 0.0 || eu != 0.0 || el2 != 0.0 || eu2 != 0.0;
            par_trusted = par_trusted && row_trusted(keep) && row_trusted(drop);
            rlb_[keep] = l;
            rub_[keep] = u;
            row_moved(keep, par_trusted, rounded);
          }
          rlb_[keep] = l;
          rub_[keep] = u;
          elb_[keep] = el;
          eub_[keep] = eu;
          // probe_carry_round: the merged row's rounding is the larger of the two rows' (each side is keep's or
          // drop's), and the rest of its carry is tolerance. drop's rounding in keep's units is its carry there
          // (dtol - feas_tol) less its tolerance there beyond keep's feas_tol, (feas_tol + ftol_[drop]) / |lambda| -
          // feas_tol: (carry_[drop] - ftol_[drop]) / |lambda| plus the division's round-off. The larger tolerance
          // share instead would leave keep's own side less than its rounding (keep's carry 2e-6 all rounding, drop =
          // 0.5 keep without carry: 1e-6).
          const double dcarry = dtol - opt_.feas_tol;
          const double kround = carry_[keep] - ftol_[keep];
          const double dround = dcarry - ((opt_.feas_tol + ftol_[drop]) / std::abs(lambda) - opt_.feas_tol);
          double round = 0.0;  // dominated_carry_round: the same with the margins' tolerance share
          if (mround_) {
            round = std::max(carry_[keep] - mtol_[keep],
                             dcarry - ((opt_.feas_tol + mtol_[drop]) / std::abs(lambda) - opt_.feas_tol));
          }
          carry_[keep] = std::max(carry_[keep], dcarry);  // the sides may be drop's
          ftol_[keep] = std::max(0.0, carry_[keep] - std::max(kround, dround));
          if (mround_) mtol_[keep] = std::max(0.0, carry_[keep] - round);
          remove_row(drop);
          ++stats_.parallel_rows;
          ++ch;
          if (!keep_first) break;
        }
      }
    }
    return ch;
  }

  // copy_diff (MILP_COPY_DIFF; T-0851): row r of the input that is a near copy of an equation e, r_k = f e_k (1 + d_k)
  // with |d_k| <= kCopyTol, becomes r - f e: the coefficients and the sides are the doubles nearest the exact differences
  // (f = r_p / e_p at e's largest coefficient, where the difference is 0; copy_difference). The feasible set is the same
  // one, e stays, so postsolve has nothing to undo.
  //
  // Why first of all: the difference can be all that bounds the model, and it is known to the last bit only here. Later
  // the substitution of a column of e leaves r's coefficients as round-off off by percents, drops one on a bounded column
  // beside one it keeps (copy:9:9517 of the adversary: UNBOUNDED for -1.0e16), or subtracts rows that earlier steps have
  // rounded (9:3611); sparsify does the same (2:1200); and the LP, given the two rows as they are, has a basis that is
  // singular to within 1e-9 .. 1e-16 (32 answers of 20,000 models lost by declining the substitution, T-0840's
  // MILP_SUBST_COPY, taken out again by T-0878; and those that end NUMERIC without presolve).
  //
  // Left alone, as without the switch:
  // - a difference that is what rounding leaves of the input's decimals (input_doubt, four times): 0.3 x is three times
  //   0.1 x to its author, and 5.6e-17 x <= 0 is no row of the model. copy_diff_last (MILP_COPY_DIFF_LAST; T-0860) takes
  //   the ones that say the same in both readings: one term with side 0, of one sign (written_difference).
  //   2.4800000000000004 x + y = 0 beside 2.48 x + y = 0 is x = 0 either way. With two terms their ratio is the
  //   rounding's, with another side the bound is: such a row can hold in the doubles only (taking all of them cured 28
  //   NUMERIC answers of 10,000 models, and 14 of those are not the file's: 12 of the files are unbounded as written);
  // - one that moves r, in the larger row's units, by at most a tenth of the tolerance over the columns' bounds
  //   (parallel_rows' rule, which merges such a pair);
  // - near copies of a row that is no equation: r - f e is no row of the model then. The same step through a new column
  //   t = e x lost more answers than it gained (T-0860).
  //
  // A point within the tolerance of r and e misses the new row by |f| times the tolerance more: carry_.
  long long copy_differences() {
    struct Key {
      uint64_t columns;
      double value, size;  // sum over k of w_k r_k / r_0 and of its terms' magnitudes
      Index row;
    };
    std::vector<Key> keys;
    std::vector<std::pair<double, Index>> equations;  // their largest coefficient
    long long nnz = 0;
    for (Index i = 0; i < m_; ++i) {
      if (row_size_[i] < 2) continue;
      nnz += row_size_[i];
      if (rlb_[i] != rub_[i]) continue;
      double big = 0.0;
      for (const Entry& e : rows_[i]) big = std::max(big, std::abs(e.val));
      equations.push_back({-big, i});
    }
    if (equations.empty()) return 0;
    keys.reserve(static_cast<size_t>(m_));
    for (Index i = 0; i < m_; ++i) {
      if (row_size_[i] < 2) continue;
      Key key{1469598103934665603ULL ^ static_cast<uint64_t>(row_size_[i]), 0.0, 0.0, i};
      for (const Entry& e : rows_[i]) {
        key.columns = (key.columns ^ static_cast<uint64_t>(e.idx)) * 1099511628211ULL;
        const uint64_t mix = (static_cast<uint64_t>(e.idx) + 1) * 0x9E3779B97F4A7C15ULL;
        const double t = (1.0 + static_cast<double>(mix >> 12) * 0x1p-52) * (e.val / rows_[i].front().val);
        key.value += t;
        key.size += std::abs(t);
      }
      keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end(), [](const Key& x, const Key& y) {
      return std::tie(x.columns, x.value, x.row) < std::tie(y.columns, y.value, y.row);
    });
    std::vector<Index> place(m_, -1);
    for (size_t k = 0; k < keys.size(); ++k) place[keys[k].row] = static_cast<Index>(k);
    // The equation with the larger coefficients first: of two that are copies it stays, and the factor is at most 1.
    std::sort(equations.begin(), equations.end());
    std::vector<char> replaced(m_, 0), serves(m_, 0);
    std::vector<CopyDifference> diff;
    const long long limit = 20 * nnz + 1000000;
    long long work = 0, done = 0, last = 0;
    // r, a row of e's columns, replaced by r - f e where the rules above let it.
    auto replace = [&](Index e, Index r) {
      const std::vector<Entry>& er = rows_[e];
      std::vector<Entry>& row = rows_[r];
      work += static_cast<long long>(row.size());
      if (row.size() != er.size()) return false;
      size_t p = 0;
      for (size_t k = 0; k < er.size(); ++k) {
        if (row[k].idx != er[k].idx) return false;
        if (std::abs(er[k].val) > std::abs(er[p].val)) p = k;
      }
      const double a = row[p].val, c = er[p].val, f = a / c;
      const double least = std::min(1.0, std::abs(f));
      const double factor_doubt = (input_doubt(a) + std::abs(f) * input_doubt(c)) / std::abs(c);
      diff.assign(er.size(), {});
      bool data = false;
      double moved = 0.0;
      for (size_t k = 0; k < er.size(); ++k) {
        const double big = std::max(std::abs(row[k].val), std::abs(f * er[k].val));
        if (!(std::abs(row[k].val - f * er[k].val) <= 2.0 * kCopyTol * big)) return false;
        diff[k] = copy_difference(row[k].val, a, c, er[k].val);
        const double v = std::abs(diff[k].v);
        if (!diff[k].known || v > kCopyTol * big) return false;
        const double doubt =
            input_doubt(row[k].val) + std::abs(f) * input_doubt(er[k].val) + std::abs(er[k].val) * factor_doubt;
        data = data || v > 4.0 * doubt;
        if (v != 0.0) moved += term_size(v, er[k].idx) / least;
      }
      if (!(data ? opt_.copy_diff : opt_.copy_diff_last) || moved <= std::max(kDropTol, 0.1 * opt_.feas_tol)) return false;
      const bool lower = std::isfinite(rlb_[r]), upper = std::isfinite(rub_[r]);
      const CopyDifference lo = lower ? copy_difference(rlb_[r], a, c, rlb_[e]) : CopyDifference{};
      const CopyDifference up = upper ? copy_difference(rub_[r], a, c, rlb_[e]) : CopyDifference{};
      if (!lo.known || !up.known) return false;
      if (!data) {  // one term, the same in both readings, and sides that are 0 in both
        if (lo.v != 0.0 || up.v != 0.0) return false;
        if (std::count_if(diff.begin(), diff.end(), [](const CopyDifference& x) { return x.v != 0.0; }) != 1) return false;
        for (size_t k = 0; k < er.size(); ++k) {
          const double v = diff[k].v;
          work += 100;  // two products of 17 digits
          if (written_difference(row[k].val, a, c, er[k].val) != (v > 0.0 ? 1 : v < 0.0 ? -1 : 0)) return false;
        }
        if (lower && written_difference(rlb_[r], a, c, rlb_[e]) != 0) return false;
        if (upper && written_difference(rub_[r], a, c, rlb_[e]) != 0) return false;
        ++last;
      }
      double least_kept = kInf, most_kept = 0.0;
      for (size_t k = 0; k < er.size(); ++k) {
        row[k].val = diff[k].v;
        if (diff[k].v == 0.0) continue;
        least_kept = std::min(least_kept, std::abs(diff[k].v));
        most_kept = std::max(most_kept, std::abs(diff[k].v));
      }
      if (lower) rlb_[r] = lo.v, elb_[r] += lo.err;
      if (upper) rub_[r] = up.v, eub_[r] += up.err;
      row_untrusted(r);
      for (size_t k = 0; k < er.size(); ++k) side_drop(r, diff[k].err, er[k].idx);
      row.erase(std::remove_if(row.begin(), row.end(), [](const Entry& x) { return x.val == 0.0; }), row.end());
      row_size_[r] = static_cast<Index>(row.size());
      carry_round(r, 0.0);
      carry_[r] += std::abs(f) * opt_.feas_tol;
      ftol_[r] += std::abs(f) * opt_.feas_tol;
      if (log_.verbosity() >= 4) {
        log_.log(4, "  row %d, a near copy of %.12g row %d, is their difference (%d of %zu coefficients, %.3g to %.3g, sides "
                 "[%g, %g])\n", r, f, e, row_size_[r], er.size(), least_kept, most_kept, rlb_[r], rub_[r]);
      }
      return true;
    };
    for (const auto& [big, e] : equations) {
      if (work >= limit || interrupted()) break;
      if (replaced[e]) continue;
      const Key& ke = keys[place[e]];
      // Coefficients within kCopyTol of a multiple of e's have ratios within twice that; the rest is the sums' rounding.
      const double reach = 4.0 * kCopyTol * ke.size;
      auto visit = [&](size_t k) {
        ++work;
        if (keys[k].columns != ke.columns || !(std::abs(keys[k].value - ke.value) <= reach)) return false;
        const Index r = keys[k].row;
        if (!replaced[r] && !serves[r] && replace(e, r)) replaced[r] = 1, serves[e] = 1, ++done;
        return work < limit;
      };
      for (size_t k = static_cast<size_t>(place[e]); k-- > 0 && visit(k);) {}
      for (size_t k = static_cast<size_t>(place[e]) + 1; k < keys.size() && visit(k); ++k) {}
    }
    if (done > 0) {
      for (Index j = 0; j < n_; ++j) cols_[j].clear();
      for (Index i = 0; i < m_; ++i) {
        for (const Entry& x : rows_[i]) cols_[x.idx].push_back({i, x.val});
      }
      for (Index j = 0; j < n_; ++j) col_size_[j] = static_cast<Index>(cols_[j].size());
      stats_.copy_diff += done - last;
      stats_.copy_diff_last += last;
      g_copy_diff.fetch_add(done - last, std::memory_order_relaxed);
      g_copy_diff_last.fetch_add(last, std::memory_order_relaxed);
    }
    return done;
  }

  // Live entries of row i.
  void live_row(Index i, std::vector<Entry>& out) const {
    out.clear();
    for (const Entry& e : rows_[i]) {
      if (col_alive_[e.idx]) out.push_back(e);
    }
  }

  double get_coef(Index i, Index j) const {
    for (const Entry& e : rows_[i]) {
      if (e.idx == j) return e.val;
    }
    return 0.0;
  }

  // Within rounding error of an integer, for a value that multiplies a column whose values reach `range` in magnitude
  // (1 for a side). Sparsify rounds the coefficients and the side it accepts here, and a coefficient's fraction counts
  // times its column's value, so the fraction times the range must stay at 1e-9: a relative 1e-9 rounded 999999.9995
  // to 1e6, which times x = 2000 moved the combined row by a whole unit and cut off the optimum (wrong since v0.6.0,
  // default settings; T-0106's sparsify1 and, at x = 6000, sparsify2; T-0101). A fraction of a few ulp of v is the
  // arithmetic's own round-off, at the level of evaluating the term at all, and passes at any range. The other
  // callers (an integer pivot of an aggregation or a substitution) only take the pivot's integrality as implied;
  // there an error relaxes and the postsolve check would catch it.
  static bool integral(double v, double range = 1.0) {
    const double f = std::abs(v - std::round(v));
    return f <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(v) || f * std::max(1.0, range) <= 1e-9;
  }

  // What a row can move by when a step leaves out the term d x_c: two coefficients taken as equal (d their
  // difference) or a combined coefficient taken as zero (d itself), next to a coefficient of magnitude `scale`.
  // 0 when d is the arithmetic's own round-off (a few ulp of scale, at the level of evaluating the term at all: exact
  // parallels and exact cancellations, the common case); else |d| times the largest magnitude x_c takes, infinite for
  // an unbounded column. Steps that compare or cancel coefficients by a tolerance relative to their size keep this
  // at kDropTol (1e-9, as integral() above): 5e-14 relative at 1e9 is 5e-5, which times x up to 3e4 moves the row
  // by 1.5 (T-0123).
  double dropped_term(double d, double scale, Index c) const {
    if (std::abs(d) <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(scale)) return 0.0;
    return term_size(d, c);
  }
  // |d| times the largest magnitude x_c takes (at least 1): infinite for an unbounded column.
  double term_size(double d, Index c) const {
    const double range = std::max(std::abs(lb_[c]), std::abs(ub_[c]));
    return small_bound(range) ? std::abs(d) * std::max(1.0, range) : kInf;
  }

  // x_j = (rhs - a x_k - ...) / coef puts cost_[k] - cost_[j] a / coef into column k's cost: how far that may lie from
  // the cost that the input's author meant (cost_doubt_), from the doubts of the two costs and of the equation
  // (eq_doubt, infinite where it is not exact any more). The step's own rounding comes on top (cost_step_round).
  double cost_step_doubt(Index j, Index k, double a, double coef, double eq_doubt) const {
    const double t = std::abs(a / coef);
    double doubt = cost_doubt_[k];
    if (cost_doubt_[j] > 0.0) doubt += t * cost_doubt_[j];
    if (cost_[j] != 0.0 && eq_doubt > 0.0) doubt += std::abs(cost_[j] / coef) * eq_doubt * (1.0 + t);
    return doubt;
  }
  // The rounding of c = fl(old_cost - d), d = fl(fl(cost_[j] a) / coef).
  double cost_step_round(Index j, double old_cost, double a, double coef, double d, double c) const {
    const double p = cost_[j] * a;
    return (std::abs(prod_res(cost_[j], a)) + std::abs(std::fma(-d, coef, p))) / std::abs(coef) +
           std::abs(sum_err(old_cost, -d, c));
  }
  // cost_cancel_round (T-0946): how far that c may lie from the cost that the input's author meant for column k: the two
  // costs' records (cost_err_), the decimals of the equation's two coefficients (input_doubt, relative, times |d|; the
  // caller takes the 1e-14 band where a step has rounded them) and this step's rounding (cost_step_round), each exact.
  double cost_step_err(Index j, Index k, double a, double coef, double old_cost, double d, double c) const {
    const auto rel = [](double v) { return v != 0.0 ? input_doubt(v) / std::abs(v) : 0.0; };
    return cost_err_[k] + std::abs(a / coef) * cost_err_[j] + std::abs(d) * (rel(a) + rel(coef)) +
           cost_step_round(j, old_cost, a, coef, d, c);
  }

  // Whether row r, after x_j = (rhs - sum terms) / coef is substituted into it with f = a_rj / coef, keeps a
  // coefficient that is not cancelled to within 1e-9 of its terms: one the substitution leaves alone (a live entry
  // other than j and the terms), or a term's a_rk - f a_k beyond 1e-9 of the larger of the two (subst_drop_cap).
  bool row_keeps_coef(Index r, Index j, double f, const std::vector<Entry>& terms) {
    Index present = 0;  // terms already in the row
    for (const Entry& t : terms) {
      const double cur = coef_at(r, t.idx);
      if (cur != 0.0) ++present;
      const double nv = cur - f * t.val;
      if (std::abs(nv) > 1e-9 * std::max(std::abs(cur), std::abs(f * t.val))) return true;
    }
    Index live = 0;  // the row's live entries other than j
    if (const RowIndex* ix = row_index(r)) {
      live = row_size_[r] - (index_find(*ix, j) != PosMap::kNone ? 1 : 0);
      return live > present;
    }
    count_row_walk(r, static_cast<long long>(rows_[r].size()));
    for (const Entry& e : rows_[r]) {
      if (col_alive_[e.idx] && e.idx != j) ++live;
    }
    return live > present;
  }

  // Substitutes x_j = (rhs - sum terms) / coef into the objective and every live row except `skip`, removes
  // column j and records the substitution for postsolve. The terms must be live columns other than j.
  void substitute(Index j, double rhs, double coef, const std::vector<Entry>& terms, Index skip) {
    subst_col_ = j;
    if (skip >= 0) charges_retake(skip);
    offset_ += cost_[j] * rhs / coef;
    // agg_round_exact, subst_exact: a row stays trusted from a trusted equation (each rounding below goes into its
    // record, else it is not trusted); a rounded or recorded equation, or any rounding here, leaves it rounded.
    const bool eq_trusted = track_ && skip >= 0 && row_trusted(skip);
    const bool eq_exact = eq_trusted && row_exact(skip);
    const double eq_doubt = !opt_.subst_exact ? 0.0 : eq_exact ? row_doubt_[skip] : kInf;
    double tmax = 0.0;  // the largest |a_k / coef|
    if (opt_.subst_exact) {
      for (const Entry& t : terms) tmax = std::max(tmax, std::abs(t.val / coef));
    }
    // The costs' record: a step has rounded the equation's coefficients, and nothing records by how much; without a row
    // (probing's y = c0 + c1 x, c1 the difference of two probed values), any but integral coefficients.
    bool eq_rounded = false;
    if (!coef_rounded_.empty()) {
      const auto whole = [](double v) { return std::abs(v) <= 0x1p53 && v == std::floor(v); };
      eq_rounded = skip >= 0 ? coef_rounded_[skip] != 0 : !whole(coef);
      for (const Entry& t : terms) eq_rounded = eq_rounded || (skip < 0 && !whole(t.val));
    }
    for (const Entry& t : terms) {
      // The round-off of an exact cancellation is no cost: aggregating y out of -0.4 x - 0.2 y = -0.25 gave x the
      // cost 6 - 3 * -0.4 / -0.2 = -8.9e-16 (3 * -0.4 rounds up before the division), and x, with no upper bound,
      // was then unbounded (column_pass as an empty column, dual_fixing by the dual argument) in a model with an
      // optimum (since the first presolve; T-0134). Within 1e-14 of the larger term, as for the coefficients below
      // (MILP_PRESOLVE_OFF=cost_cancel keeps the round-off).
      const double d = cost_[j] * t.val / coef;
      const double c = cost_[t.idx] - d;
      const double cmax = std::max(std::abs(cost_[t.idx]), std::abs(d));
      const bool band = std::abs(c) <= 1e-14 * cmax;
      bool cancels = band;
      // cost_cancel_round (MILP_COST_CANCEL_ROUND; T-0946): within what the steps' rounding and the input's decimals
      // can leave of an exact cancellation (cost_step_err), not 1e-14. That bound is the sum of the roundings' exact
      // sizes, so an exact cancellation's round-off never exceeds it, and what does exceed it is data, its sign proved
      // (the factor covers the rounding of that sum). Two aggregations of costs about 2^45 left -0.203125 of the exact
      // -2^45 + (2^45 + 0.4) - 0.6 = -0.2, some 25 ulps of the terms where the band takes 45, and the steps' rounding is
      // 0.0031: it stays (prod2:1:23). T-0134's -8.9e-16 is that step's rounding to the bit (the product's 1.1e-16 and
      // the quotient's 6.7e-17, divided by 0.2), with 8.3e-16 of the decimals of -0.4 and -0.2 on top: it goes. The
      // band stays the floor where the equation's coefficients have been rounded (eq_rounded). The record after the
      // step: the bound, and what a cancellation drops on top.
      double cerr = 0.0;
      if (free_pairs_) {
        // free_cols: the record is kept for parallel_cols() alone, and the band decides what cancels. An equation whose
        // coefficients have been rounded by nobody knows how much leaves the cost's rounding unknown (infinite, and so in
        // every step after it), but where x_j brings no cost and no error of one.
        const bool unknown = eq_rounded && (cost_[j] != 0.0 || cost_err_[j] != 0.0);
        cerr = unknown ? kInf : cost_step_err(j, t.idx, t.val, coef, cost_[t.idx], d, c);
        if (std::isnan(cerr)) cerr = kInf;
      } else if (!cost_err_.empty()) {
        cerr = cost_step_err(j, t.idx, t.val, coef, cost_[t.idx], d, c);
        cancels = std::abs(c) <= std::max(cerr * (1.0 + 0x1p-40), eq_rounded ? 1e-14 * cmax : 0.0);
        if (c != 0.0 && cancels != band) {
          ++(cancels ? stats_.cost_round_cancelled : stats_.cost_round_kept);
          g_cost_cancel_round.fetch_add(1, std::memory_order_relaxed);
        }
        if (c != 0.0 && (cancels || band) && log_.verbosity() >= 4) {
          log_.log(4, "  cost of col %d: %.17g %s (its steps' rounding %.3g, the band %.3g%s)\n", t.idx, c,
                   cancels ? "cancelled" : "kept", cerr, 1e-14 * cmax, eq_rounded ? ", the floor" : "");
        }
      }
      if (opt_.subst_exact) {
        // ... but one that the exact equation and costs leave is (cancelled_data; T-0750).
        const Index k = t.idx;
        const double old_cost = cost_[k];
        cost_doubt_[k] = cost_step_doubt(j, k, t.val, coef, eq_doubt);
        double err = 0.0;
        // cost_cancel_round: asked where either rule cancels; where it refuses, a remainder that the switch keeps stays
        // c (below), not 0 as the band would have it.
        const double v = (band || cancels) && opt_.cost_cancel
                             ? cancelled_data(old_cost, cost_[j], coef, t.val, cost_doubt_[k], &err)
                             : 0.0;
        if (v == 0.0 || !(term_size(v, k) > kDropTol)) {
          // c's rounding, and c itself where it goes (below).
          const double gone = cancels && opt_.cost_cancel ? std::abs(c) : 0.0;
          cost_doubt_[k] += kRoundDoubt * (cost_step_round(j, old_cost, t.val, coef, d, c) + gone);
        } else {
          // The kept value's own rounding: a second step that cancels it leaves that, -1/11 + 1/11 = 8e-18.
          cost_doubt_[k] += kRoundDoubt * err;
          // cost_cancel_round: v is s - a t / c of the stored numbers to within err, not c to within this step's rounding.
          if (!cost_err_.empty()) cerr += err - cost_step_round(j, old_cost, t.val, coef, d, c);
          cost_[k] = v;
          ++stats_.subst_exact_cost;
          g_subst_exact.fetch_add(1, std::memory_order_relaxed);
          if (log_.verbosity() >= 4) log_.log(4, "  cost of col %d: %.17g of %.17g is data\n", k, v, old_cost);
          if (!cost_err_.empty()) cost_err_[k] = std::max(0.0, cerr);
          continue;
        }
      }
      if (opt_.cost_cancel && c != 0.0 && cancels) {
        cost_[t.idx] = 0.0;
        ++stats_.cost_cancels;
        if (!cost_err_.empty()) cost_err_[t.idx] = cerr + std::abs(c);
      } else {
        cost_[t.idx] = c;
        if (!cost_err_.empty()) cost_err_[t.idx] = cerr;
      }
    }
    std::vector<Entry> colj;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx] && x.idx != skip) colj.push_back(x);
    }
    // A point within the tolerance of equation `skip` moves row r by |f| times it (T-0116).
    const double eqtol = skip >= 0 ? row_tol(skip) : 0.0;
    // rhs's rounding: the exact rhs lies in [rhs + eql, rhs + equ] (elb_ / eub_ of the equation).
    const double eql = skip >= 0 ? elb_[skip] : 0.0, equ = skip >= 0 ? eub_[skip] : 0.0;
    coef_ok_ = track_;
    // subst_roundoff: the records of the equation's coefficients (none without a row: exact numbers), x_j's and the terms'.
    const bool rounds = !cround_.empty();
    const Rounding ecoef = rounds && skip >= 0 ? coef_round(skip, j) : Rounding{};
    // ... and of the equation's side, where rhs is that side (side_round_step).
    const Rounding erhs =
        rounds && skip >= 0 && rhs == rlb_[skip] && rhs == rub_[skip] ? side_round(skip, false) : Rounding{};
    std::vector<Rounding> eterm(rounds ? terms.size() : 0);
    if (skip >= 0) {
      for (size_t t = 0; t < eterm.size(); ++t) eterm[t] = coef_round(skip, terms[t].idx);
    }
    // The costs' record: row r's new coefficients are the input's exact numbers only if neither row has been rounded,
    // none of the coefficients of the step is a rounded decimal (input_doubt) and the step rounds none of them; else the
    // row is marked (coef_rounded_), and a later step that eliminates by it keeps the 1e-14 band as the floor.
    const bool cround = !coef_rounded_.empty();
    bool eq_inexact = eq_rounded || (cround && input_doubt(coef) != 0.0);
    for (const Entry& t : terms) eq_inexact = eq_inexact || (cround && input_doubt(t.val) != 0.0);
    coef_exact_write_ = cround;
    // exact_side_record: the equation is row skip as stored, and its exact side rhs + [es1, es2] (xside_cut); else the
    // rows that take it lose theirs.
    // xeq_stored: its coefficients alone.
    bool xeq_stored = !xside_.empty() && skip >= 0 && row_size_[skip] == static_cast<Index>(terms.size()) + 1 &&
                      coef_at(skip, j) == coef;
    for (size_t t = 0; xeq_stored && t < terms.size(); ++t) xeq_stored = coef_at(skip, terms[t].idx) == terms[t].val;
    const bool xeq = xeq_stored && rlb_[skip] == rhs && rub_[skip] == rhs && xside_known(skip);
    const double es1 = xeq ? std::min(xside_[skip].lo1, xside_[skip].up1) : 0.0;
    const double es2 = xeq ? std::max(xside_[skip].lo2, xside_[skip].up2) : 0.0;
    // How far the input's decimals leave the equation's coefficients in doubt (xdoubt_), and the largest |a_k / coef|.
    const double xeq_doubt = xeq_stored ? xdoubt_[skip] : kInf;
    double xtmax = 0.0;
    if (xeq_doubt < kInf) {
      for (const Entry& t : terms) xtmax = std::max(xtmax, std::abs(t.val / coef));
    }
    for (const Entry& x : colj) {
      const Index r = x.idx;
      const double f = x.val / coef;
      index_row(r);
      bool r_crnd = cround && (eq_inexact || std::fma(-f, coef, x.val) != 0.0 || input_doubt(x.val) != 0.0);
      const Rounding ef = rounds ? quotient_round(x.val, coef_round(r, j), coef, ecoef, f) : Rounding{};
      // subst_roundoff: the sides before the step and their records, whether every coefficient of the row cancels
      // (side_copy) and one stays all the same (side_kept), and what the coefficients stored leave out of the row's
      // exact reading (side_round_step). left_open: the terms on columns without a bound that go as round-off, though
      // their exact values are known.
      const double s_lo = rlb_[r], s_up = rub_[r];
      const Rounding rs_lo = rounds ? side_round(r, false) : Rounding{};
      const Rounding rs_up = rounds ? side_round(r, true) : Rounding{};
      const bool side_copy = rounds && !row_keeps_coef(r, j, f, terms);
      double side_lost = 0.0;
      bool side_open = false, side_kept = false;
      struct Known { Index k; double value; Rounding left; };
      std::vector<Known> left_open;
      // exact_side_record: row r's exact sides before the step (its copy: the writes below drop the stored one), how
      // far widen_fixed_side moves the stored ones out, and the exact terms that the step drops.
      bool xv = xeq && xside_known(r) && ef.err < kInf;
      // ... and how far the decimals leave the row's coefficients in doubt after the step (as row_doubt_); infinite
      // once the step leaves a remainder out.
      const double xdoubt = !xside_.empty() && xeq_doubt < kInf && xdoubt_[r] < kInf && ef.err < kInf
                                ? (xdoubt_[r] + std::abs(f) * xeq_doubt) * (1.0 + xtmax)
                                : kInf;
      double xdoubt_after = xdoubt;
      XSide xr;
      if (!xside_.empty()) xr = xside_[r], xside_[r].ok = false;
      double out_lo = 0.0, out_up = 0.0, xd1 = 0.0, xd2 = 0.0;
      // subst_exact: whether both rows are the input's to the bit before the step (the sides move below), and how far
      // the input's decimals may leave row r's coefficients from those its author meant.
      const bool data = opt_.subst_exact && eq_exact && row_exact(r);
      if (data) row_doubt_[r] = (row_doubt_[r] + std::abs(f) * eq_doubt) * (1.0 + tmax);
      bool r_trusted = eq_trusted && row_trusted(r), r_rounded = !eq_exact;
      if (track_) {
        const double fres = std::fma(-f, coef, x.val), fr = f * rhs;
        double tl = 0.0, th = 0.0;
        if (fres != 0.0) r_rounded = true;
        if (fres != 0.0 && !term_range(fres, j, tl, th)) r_trusted = false;  // side_drop cannot record it
        if (prod_res(f, rhs) != 0.0) r_rounded = true;
        for (const double s : {rlb_[r], rub_[r]}) {
          if (std::isfinite(s) && sum_err(s, -fr, s - fr) != 0.0) r_rounded = true;
        }
      }
      // subst_drop_cap keeps a cancelled coefficient only in a row that keeps another, one not cancelled (below).
      const bool cap_row = opt_.subst_drop_cap && row_keeps_coef(r, j, f, terms);
      carry_round(r, f * rhs);
      // Exactly -f times the exact rhs (the lower side its least, the upper its most), and f's rounding: a_rj x_j
      // is f (rhs - terms) + (a_rj - f coef) x_j (exact residual).
      side_move(r, -(f * rhs), -prod_res(f, rhs) - f * (f > 0 ? equ : eql), -(f * rhs),
                -prod_res(f, rhs) - f * (f > 0 ? eql : equ));
      if (skip >= 0) charges_add(r, -f, skip);
      side_drop(r, std::fma(-f, coef, x.val), j);
      charges_substitute(r, j, rhs, coef, eql, equ, terms);
      carry_[r] += std::abs(f) * eqtol;
      if (skip >= 0) ftol_[r] += std::abs(f) * (opt_.feas_tol + ftol_[skip]);
      if (mround_ && skip >= 0) mtol_[r] += std::abs(f) * (opt_.feas_tol + mtol_[skip]);
      if (opt_.side_nearest) {
        // side_nearest (PresolveOptions; T-0603): the side nearest the exact s - f rhs, and the record moved by its
        // step from fl(s - fl(f rhs)), whose rounding side_move recorded (nearest_side). An inequality's side that the
        // record (f's own rounding times x_j's range among it: side_drop) leaves tighter than the exact side moves
        // out to it, as after a fixing (widen_fixed_side; T-0611). Counted: the sides stored otherwise than off.
        const double frhs = f * rhs;
        double v[2] = {0.0, 0.0};
        for (int k = 0; k < 2; ++k) {
          double& side = k == 0 ? rlb_[r] : rub_[r];
          if (!std::isfinite(side)) continue;
          v[k] = side - frhs;
          side = nearest_side(side, f, rhs, k == 0 ? elb_[r] : eub_[r]);
        }
        const double wl = rlb_[r], wu = rub_[r];
        widen_fixed_side(r);
        if (xv) out_lo = std::max(0.0, wl - rlb_[r]), out_up = std::max(0.0, rub_[r] - wu);
        for (int k = 0; k < 2; ++k) {
          const double side = k == 0 ? rlb_[r] : rub_[r];
          if (std::isfinite(side) && side != v[k]) {
            ++stats_.record_nearest;
            g_side_nearest_total.fetch_add(1, std::memory_order_relaxed);
          }
        }
      } else if (opt_.side_record & 1) {
        // The sides whose rounding side_move has recorded: the named product is not fused into the difference.
        const double frhs = f * rhs;
        for (double* side : {&rlb_[r], &rub_[r]}) {
          if (!std::isfinite(*side)) continue;
          const double v = *side - frhs;
          stats_.record_sides += v != *side - f * rhs;
          *side = v;
        }
      } else {
        if (std::isfinite(rlb_[r])) rlb_[r] -= f * rhs;
        if (std::isfinite(rub_[r])) rub_[r] -= f * rhs;
      }
      for (const Entry& t : terms) {
        const Index k = t.idx;
        const double cur = coef_at(r, k);
        const double nv0 = cur - f * t.val;
        const double nres = step_err(cur, f, t.val, nv0, stats_.record_subst);  // cur - f a_k - nv0 (exact)
        double nv = nv0;
        // Near-cancellation leaves numerical noise: drop it, relaxing the row by its largest effect. The round-off of
        // an exact cancellation (a few ulps) goes without relaxing, also for unbounded columns: kept, it could become
        // a pivot (0.1 - 0.1 = 1.4e-17 for a free integer column, whose "integral" ratios then substituted it).
        const double kmax = std::max(std::abs(lb_[k]), std::abs(ub_[k]));
        const double big = std::max(std::abs(cur), std::abs(f * t.val));
        // Within 1e-14 of the two terms, the coefficient goes only if the term it leaves out is round-off or at most
        // kDropTol (dropped_term), carried as the row's allowance; else it stays. Dropped at any range, -5.1e-11
        // next to 1e4 with x_k up to 1e9 moved the row by 0.05 without relaxing it and cut off the optimum (0
        // against -0.05), and for an unbounded x_k without any record (since the first presolve; T-0138).
        // MILP_PRESOLVE_OFF=subst_keep drops it at any range.
        // Within 1e-9, the sides are relaxed by the term's largest effect; with subst_drop_cap (MILP_SUBST_DROP_CAP)
        // only up to kDropTol, else the coefficient stays: -0.0014 on a binary relaxed a row by 0.0014 and the
        // presolved optimum missed it by 0.00134 (scaled_near_parallel 2130001 #6538; T-0300). It stays only in a
        // row that keeps a coefficient not cancelled (cap_row): where every coefficient cancels, the row is the
        // round-off of its terms, and the next step that scales it scales the round-off. Probing lifted x3 into
        // 920.46 x4 + 920.46 x5 <= 920.46 at 920.464548324 (a margin of 2.8e-7), substituting x3 = 1 - x4 - x5 left
        // 2.76e-7 (x4 + x5) <= 2.76e-7 with its side 1.1e-13 short (an earlier merge's rounding), and parallel_rows
        // merged it into x4 + x5 <= 1 as x4 + x5 <= 0.99999959: the LP bound 3.9999988 rounded to the objective's
        // integer 3 against 4 (scaled_clique 3000003 #11105, the switch's first version; T-0300).
        // subst_exact (MILP_SUBST_EXACT; T-0750): of two rows that are the input's to the bit, what is left is data where
        // cancelled_data says so, whatever its size; it stays, at the value of the error-free numerator.
        const double exact = data && std::abs(nv) <= 1e-9 * big ? cancelled_data(cur, x.val, coef, t.val, row_doubt_[r]) : 0.0;
        const bool stays = std::abs(nv) <= 1e-14 * big
                               ? opt_.subst_keep && nv != 0.0 && dropped_term(nv, big, k) > kDropTol
                               : kmax >= kBig || (cap_row && std::abs(nv) * kmax > kDropTol);  // the rules below
        // subst_roundoff (MILP_SUBST_ROUNDOFF; T-0861, T-0867): nv's distance from the exact a_rk - a_rj a_k / coef,
        // from the records of the four and this step's roundings. Of a cancelled coefficient that stays, nv may have no
        // correct digit and not its sign either; the exact value says whether it goes (cancelled_exactly), and else is
        // what is stored.
        const Rounding eround =
            rounds ? left_round(cur, coef_round(r, k), f, ef, t.val, eterm[&t - terms.data()], nv0) : Rounding{};
        const double known = nv0 + eround.off;
        if (exact != 0.0 && term_size(exact, k) > kDropTol && !(stays && exact == nv)) {
          if (log_.verbosity() >= 4) {
            log_.log(4, "  row %d col %d: %.17g left of %.17g is data (the step's %.17g)\n", r, k, exact, cur, nv);
          }
          nv = exact;
          ++stats_.subst_exact;
          g_subst_exact.fetch_add(1, std::memory_order_relaxed);
        } else if (rounds && stays && nv != 0.0 && std::abs(nv) <= 1e-9 * big &&
                   cancelled_exactly(known, eround.err, big, k)) {
          if (log_.verbosity() >= 4) {
            log_.log(4, "  row %d col %d: %.3g left of %.17g is round-off (exactly %.3g, within %.3g)\n", r, k, nv, cur,
                     known, eround.err);
          }
          if (kmax < kInf) carry_[r] += std::abs(nv) * kmax;  // the term dropped, as within a few ulps below
          nv = 0.0;
          ++stats_.subst_roundoff;
          g_subst_roundoff.fetch_add(1, std::memory_order_relaxed);
        } else if (rounds && stays && std::abs(nv) <= 1e-9 * big && eround.err < std::abs(known) && known != nv &&
                   term_size(known - nv, k) > kDropTol) {
          if (log_.verbosity() >= 4) {
            log_.log(4, "  row %d col %d: %.17g left of %.17g is exactly %.17g (within %.3g)\n", r, k, nv, cur, known,
                     eround.err);
          }
          nv = known;
          ++stats_.subst_kept;
          ++stats_.subst_roundoff_value;
          g_subst_roundoff.fetch_add(1, std::memory_order_relaxed);
        } else if (std::abs(nv) <= 1e-14 * big && opt_.subst_keep && nv != 0.0 && dropped_term(nv, big, k) > kDropTol) {
          ++stats_.subst_kept;
        } else if (xdoubt < kInf && std::abs(nv) <= 1e-14 * big && std::abs(known) - eround.err > 4.0 * xdoubt &&
                   known != nv && term_size(known - nv, k) > kDropTol) {
          // exact_side_record (MILP_EXACT_SIDE_RECORD; T-0926): the same of one that goes as round-off of the stored
          // numbers, a few ulps of the terms, where its exact value is data. Unfused, z's left 1.8e-15 for the exact
          // -5.7e-14 (p41 b11 q11 of the review's 41, z up to 2^27) and was dropped, the optimum -5.7e-14 2^27 with it.
          // Only beyond what the input's decimals leave (xdoubt_, four times, as cancelled_data): 1.1 x + 0.2 y + 3.4 z
          // - 6 u = 46.2 out of 0.33 x + 0.06 y + 1.02 z + ... left -3.5e-18 y, 0 in the numbers written, and y without
          // an upper bound was then substituted by it as the pivot: 781 for the optimum 10 (T-0926's review).
          // And only between rows whose every rounding is recorded: sparsify had rounded a row without a record,
          // the exact difference with that row left 1.1e-16 of a free column whose true coefficient is 0, and the ray
          // along it was lost: 0 answered for an unbounded model (unbounded_random_near_rays 8610114 #4487).
          if (log_.verbosity() >= 4) {
            log_.log(4, "  row %d col %d: %.3g left of %.17g is exactly %.17g (within %.3g), kept (MILP_EXACT_SIDE_RECORD)\n",
                     r, k, nv, cur, known, eround.err);
          }
          nv = known;
          ++stats_.exact_side_kept;
          g_exact_side_record.fetch_add(1, std::memory_order_relaxed);
        } else if (std::abs(nv) <= 1e-14 * big) {
          if (kmax < kInf) carry_[r] += std::abs(nv) * kmax;  // the term dropped
          nv = 0.0;
        } else if (std::abs(nv) <= 1e-9 * big && kmax < kBig && cap_row && std::abs(nv) * kmax > kDropTol) {
          ++stats_.subst_capped;
        } else if (std::abs(nv) <= 1e-9 * big && kmax < kBig) {
          const double w = std::abs(nv) * kmax;
          side_move(r, -w, w, w, -w);  // the exact sides stay
          if (std::isfinite(rlb_[r])) rlb_[r] -= w;
          if (std::isfinite(rub_[r])) rub_[r] += w;
          nv = 0.0;
        }
        if (rounds) {
          // subst_roundoff, the sides' records: a term that goes, by whichever rule above, leaves the row's exact
          // reading by at most its exact value over x_k's range (side_open without a bound, in a copy only if the value
          // is not known; an exact cancellation leaves nothing, cancelled_exactly). One that stays is read with its own
          // record (below), but in a copy, whose side is moved to the exact one, it counts by its distance from the
          // exact value where it is not stored at that.
          side_kept = side_kept || nv != 0.0;
          const bool read = nv != 0.0 && (!side_copy || (eround.err < std::abs(known) && (nv == known || nv == exact)));
          const double miss = read ? 0.0 : std::abs(known - nv) + eround.err;
          if (miss > 0x1p-80 * big) {
            if (kmax < kInf) {
              side_lost += miss * kmax;
            } else if (side_copy && nv == 0.0 && eround.err < std::abs(known)) {
              const double err = eround.err + 0x1p-52 * (std::abs(nv0) + std::abs(eround.off));
              left_open.push_back({k, known, {sum_err(nv0, eround.off, known), err}});
            } else {
              side_open = true;
            }
          }
        }
        if (xv && nv == 0.0 && (nv0 != 0.0 || eround.off != 0.0 || eround.err != 0.0)) {
          // exact_side_record: the exact term that goes, -a x_k for a within known -+ err, into the exact sides.
          const double a1 = add_dn(add_dn(nv0, eround.off), -eround.err);
          const double a2 = add_up(add_up(nv0, eround.off), eround.err);
          double t1 = 0.0, t2 = 0.0;
          xmul(-a2, -a1, lb_[k], ub_[k], t1, t2);
          xadd(xd1, xd2, t1, t2);
          if (!std::isfinite(xd1) || !std::isfinite(xd2)) xv = false;
        }
        if (nv == 0.0 && (nv0 != 0.0 || eround.off != 0.0 || eround.err != 0.0)) xdoubt_after = kInf;  // left out
        if (track_) {
          const double dk = (nv0 - nv) + nres;
          double tl = 0.0, th = 0.0;
          if (nres != 0.0 || nv != nv0 || prod_res(f, t.val) != 0.0) r_rounded = true;
          if (dk != 0.0 && !term_range(dk, k, tl, th)) r_trusted = false;  // side_drop cannot record it
        }
        side_drop(r, (nv0 - nv) + nres, k);  // the stored coefficient's rounding, or the term dropped (nv = nv0 or 0)
        if (cround && (nres != 0.0 || nv != nv0 || prod_res(f, t.val) != 0.0 || input_doubt(cur) != 0.0)) r_crnd = true;
        set_coef(r, k, nv);
        if (rounds && nv != 0.0) {
          // Stored as known = fl(nv0 + off), the sum's rounding is what is left; another value is off by the
          // difference.
          Rounding left = eround;
          if (nv != nv0) {
            left.off = nv == known ? sum_err(nv0, eround.off, known) : (nv0 - nv) + eround.off;
            left.err += 0x1p-52 * (std::abs(nv0 - nv) + std::abs(eround.off));
          }
          coef_round_set(r, k, left);
        }
      }
      // A term of a few ulps on a column without a bound goes as round-off, which it may be beside the terms it is left
      // of, but not beside a coefficient of a copy that stays: 3.17e-17 x3 went and -6.06e-14 x0 - 5.60e-14 x2 stayed,
      // with x3 = 178945, and 2640410.8 was answered 2639649.8 (copyb:86732:2044; with the values not stored exactly,
      // 2641075 or 2639158 by how the machine rounds). There it stays too, at its exact value. Where nothing else
      // stays, it goes: the row is the round-off of its terms.
      for (const Known& c : left_open) {
        if (!side_kept) {
          side_open = true;
          break;
        }
        if (log_.verbosity() >= 4) log_.log(4, "  row %d col %d: %.17g stays, no bound\n", r, c.k, c.value);
        set_coef(r, c.k, c.value);
        coef_round_set(r, c.k, c.left);
        r_crnd = r_crnd || cround;
        r_rounded = true;
        r_trusted = false;  // no side_drop holds the difference
        ++stats_.subst_kept;
        ++stats_.subst_roundoff_value;
        g_subst_roundoff.fetch_add(1, std::memory_order_relaxed);
      }
      set_coef(r, j, 0.0);
      if (!xside_.empty()) xdoubt_[r] = xdoubt_after;
      if (r_crnd) coef_rounded_[r] = 1;
      if (xv) {  // before side_round_step, whose record is of the side as it is stored then
        xside_[r] = xr;
        xside_substituted(r, s_lo, s_up, f, ef, rhs, es1, es2, xd1, xd2);
        if (xside_cut(r, out_lo, out_up)) r_rounded = true;
      }
      if (rounds && side_round_step(r, s_lo, rs_lo, s_up, rs_up, f, ef, rhs, erhs, side_copy && side_kept, side_lost,
                                    side_open)) {
        r_rounded = true;
      }
      row_moved(r, r_trusted, r_rounded);
    }
    coef_ok_ = false;
    coef_exact_write_ = false;
    if (!xside_.empty() && skip >= 0) xside_[skip].ok = false;  // (its x_j term stays, x_j's column goes)
    out_.stack_.push_back({j, rhs, coef, {}, lb_[j], ub_[j]});
    out_.stack_.back().row = skip;
    for (const Entry& t : terms) out_.stack_.back().terms.push_back({t.idx, t.val});
    if (rounds) {
      const auto low = [](const Rounding& e) { return e.err < std::abs(e.off) ? e.off : 0.0; };  // 0: not known
      Presolver::Step& st = out_.stack_.back();
      st.coef_low = low(ecoef);
      bool any = false;
      for (const Rounding& e : eterm) any = any || low(e) != 0.0;
      if (any) {
        for (const Rounding& e : eterm) st.low.push_back(low(e));
      }
      out_.exact_steps_ = out_.exact_steps_ || any || st.coef_low != 0.0;
    }
    col_alive_[j] = 0;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx]) --row_size_[x.idx];
    }
  }

  // Magnitudes (T-0115). Presolve may not hand the search a model that is numerically worse than the input. An
  // aggregation or substitution x_j = (rhs - sum_k a_k x_k) / coef adds f rhs to the sides of column j's other rows
  // r and -f a_k to their coefficients (f = a_rj / coef). The rounding of those values stays in the row when a
  // later cancellation brings the side back down, and a row with terms beyond about 4.5e9 = feas_tol x 2^52
  // cannot hold the absolute tolerance at all (one ulp is above it). The scaled fuzz (T-0107; T-0113's root R1)
  // shifts integer columns by 8e7 to 2e8: a kept column x_k at that value, its coefficient grown by f = 136 to
  // 734, put 2.7e11 into a side (presolve_subst1: the optimum -63 cut, -61), 1.5e12 (presolve_probing1) and
  // 1.4e10 (presolve_subst2) whose rounding then left an empty row at 4.5e-5 and 2.4e-6 (both INFEASIBLE).
  //
  // The line: the input's largest magnitude M0 (finite sides, |a| x |bound| for bounds below kBig), but at least
  // feas_tol x 2^49 (5.6e8 for 1e-6), where one ulp is at most feas_tol / 8: a side assembled from a few
  // roundings at that magnitude stays within the tolerance. A reduction whose f rhs or f a_k x_k (x_k at a bound
  // below kBig) crosses the line first shifts the kept columns whose terms cross it to their bound nearer to 0,
  // x_k = s + x_k' (s integral: integer columns and implied integers stay integral); the rows then carry
  // f (rhs - sum a_k s) and f a_k x_k' with x_k' within the column's range, the magnitudes of the input. If that
  // does not bring it under the line (a column with a wide range, or no finite bound), the reduction is skipped.
  // Under the line nothing changes. The shift is the rescaled-column step of postsolve with g = 1.
  double magnitude_line() const {
    double m0 = 0.0;
    for (Index i = 0; i < m_; ++i) {
      if (small_bound(rlb_[i])) m0 = std::max(m0, std::abs(rlb_[i]));
      if (small_bound(rub_[i])) m0 = std::max(m0, std::abs(rub_[i]));
    }
    for (Index j = 0; j < n_; ++j) {
      const double v = col_mag(j, 0.0);
      for (const Entry& e : cols_[j]) m0 = std::max(m0, std::abs(e.val) * v);
    }
    stats_.mag_input = m0;
    stats_.mag_line = std::max(m0, std::ldexp(opt_.feas_tol, 49));
    return stats_.mag_line;
  }

  // Largest |x_j - s| over the bounds of column j below kBig (0 if it has none).
  double col_mag(Index j, double s) const {
    double v = 0.0;
    if (small_bound(lb_[j])) v = std::abs(lb_[j] - s);
    if (small_bound(ub_[j])) v = std::max(v, std::abs(ub_[j] - s));
    return v;
  }

  // Threshold pivoting (agg_pivot; T-0238): the largest factor |a_rj / coef| with which substituting column j out of
  // the equation `skip` adds that equation into column j's other live rows r. A point within d of the equation
  // misses row r by up to that factor times d, and the presolved model holds row r only to feas_tol: the
  // substitution keeps the points of the problem that hold the equation to feas_tol / factor (1e-9 at the default
  // limit of 1000).
  double pivot_factor(Index j, double coef, Index skip) const {
    double f = 0.0;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx] && x.idx != skip) f = std::max(f, std::abs(x.val / coef));
    }
    return f;
  }

  bool pivot_ok(Index j, double coef, Index skip) const {
    pivot_debug(j, coef, skip);
    if (!opt_.agg_pivot) return true;
    if (opt_.agg_pivot_bound) return pivot_bound_ok(j, coef, skip);
    return pivot_factor(j, coef, skip) <= opt_.agg_pivot_max;
  }

  // The error bound (agg_pivot_bound, MILP_AGG_PIVOT=2; T-0276). Substituting x_j = (b_i - sum a_ik x_k) / a_ij out
  // of equation i adds f_r = a_rj / a_ij times the equation into row r, so a point's miss d of equation i becomes a
  // miss f_r d of row r on top of its own. A point the answer is judged exact at holds equation i to d = kAggJudgeTol
  // (1e-9) beyond the round-off of its terms; the presolved search holds row r to feas_tol. Such a point stays a point
  // of the presolved model while |f_r| kAggJudgeTol <= feas_tol for every r (factor 1000 at the defaults, derived:
  // T-0238's limit): then accepted, else declined. The round-off of the terms is not charged: it is relative, and row
  // r's tolerances grow with the f_r-scaled terms it takes on (charging it declined sound aggregations at factors
  // 0.27..349 in equations of magnitude 4e9, and those declines opened faults elsewhere: T-0276's report). An exact
  // integer relation (x_j = h - sum g_k x_k, g_k and h integers, every x_k integer with finite bounds, the sums below
  // 2^53) is accepted at any factor: it carries no miss, a point holding the other columns integral holds it exactly
  // with x_j integral, as for an implied integer (traininstance6's 23868 x_j - y = 0 at factor 570000).
  static constexpr double kAggJudgeTol = 1e-9;
  bool pivot_bound_ok(Index j, double coef, Index skip) const {
    bool exact = false;
    const bool ok = pivot_bound_excess(j, coef, skip, exact) <= 1.0;
    const double f = pivot_factor(j, coef, skip);
    if (ok && f > opt_.agg_pivot_max) ++stats_.pivot_bound_above, stats_.pivot_bound_exact += exact ? 1 : 0;
    if (!ok && f <= opt_.agg_pivot_max) ++stats_.pivot_bound_below;
    if (ok != (f <= opt_.agg_pivot_max)) g_agg_pivot_bound_total.fetch_add(1, std::memory_order_relaxed);
    return ok;
  }

  // max over r of |f_r| kAggJudgeTol / feas_tol (0 for an exact integer relation, `exact` then set): accepted when at
  // most 1.
  double pivot_bound_excess(Index j, double coef, Index skip, bool& exact) const {
    const double h = rlb_[skip] / coef;
    exact = h == std::round(h);
    double gsum = std::abs(h);  // |h| + sum |g_k| max |x_k|: below 2^53, integer sums are exact
    for (const Entry& e : rows_[skip]) {
      if (!col_alive_[e.idx] || e.idx == j) continue;
      const double g = e.val / coef;
      exact = exact && is_int_[e.idx] && g == std::round(g) && small_bound(lb_[e.idx]) && small_bound(ub_[e.idx]);
      gsum += std::abs(g) * col_mag(e.idx, 0.0);
    }
    exact = exact && gsum <= 4503599627370496.0;
    if (exact) return 0.0;
    return pivot_factor(j, coef, skip) * kAggJudgeTol / opt_.feas_tol;
  }

  // MILP_DEBUG_AGG_BOUND=<f> (T-0276): each candidate whose factor is above f, on stderr: the equation, the column,
  // and the rows it would be added into with their factors and what their other columns are.
  void pivot_debug(Index j, double coef, Index skip) const {
    static const double on = [] {
      const char* e = std::getenv("MILP_DEBUG_AGG_BOUND");
      return e ? std::atof(e) : -1.0;
    }();
    if (on < 0.0) return;
    const double f = pivot_factor(j, coef, skip);
    if (f <= on) return;
    int ni = 0, nc = 0, icoef = 1;
    double amax = 0.0;
    for (const Entry& e : rows_[skip]) {
      if (!col_alive_[e.idx]) continue;
      amax = std::max(amax, std::abs(e.val));
      if (e.idx == j) continue;
      if (is_int_[e.idx]) ++ni; else ++nc;
      if (!integral(e.val / coef)) icoef = 0;
    }
    if (!integral(rlb_[skip] / coef)) icoef = 0;
    bool exact = false;
    const double excess = pivot_bound_excess(j, coef, skip, exact);
    std::fprintf(stderr, "AGGB eq %d n %d b %.10g amax %.4g | col %d a %.10g int %d [%.6g, %.6g] | others int %d cont %d "
                 "xj_integral %d | f %.6g | exact %d excess %.4g\n", static_cast<int>(skip),
                 static_cast<int>(row_size_[skip]), rlb_[skip], amax, static_cast<int>(j), coef, is_int_[j] ? 1 : 0,
                 lb_[j], ub_[j], ni, nc, icoef && ni > 0 && nc == 0, f, exact ? 1 : 0, excess);
    for (const Entry& x : cols_[j]) {
      const Index r = x.idx;
      if (!row_alive_[r] || r == skip) continue;
      int ri = 0, rc = 0, rint = 1;
      double rmax = 0.0, crange = 0.0;
      for (const Entry& e : rows_[r]) {
        if (!col_alive_[e.idx] || e.idx == j) continue;
        rmax = std::max(rmax, std::abs(e.val));
        if (is_int_[e.idx]) {
          ++ri;
          if (!integral(e.val)) rint = 0;
        } else {
          ++rc;
          crange = std::max(crange, std::abs(e.val) * (ub_[e.idx] - lb_[e.idx]));
        }
      }
      std::fprintf(stderr, "AGGB   row %d f %.6g a_rj %.6g [%.6g, %.6g] n %d int %d (coef int %d) cont %d "
                   "(range %.4g) rmax %.4g tol %.3g\n", static_cast<int>(r), std::abs(x.val / coef), x.val, rlb_[r],
                   rub_[r], static_cast<int>(row_size_[r]), ri, rint, rc, crange, rmax, row_tol(r));
    }
  }

  // Whether substituting x_j = (rhs - sum terms) / coef out of the equation `skip` keeps the magnitudes under
  // the line (above), after shifting kept columns if needed; rhs is then the equation's new side. False: skip it.
  bool keep_magnitude(Index j, double& rhs, double coef, const std::vector<Entry>& terms, Index skip) {
    if (!(mag_line_ < kInf)) return true;
    double f = 0.0;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx] && x.idx != skip) f = std::max(f, std::abs(x.val / coef));
    }
    double g = f * std::abs(rhs);
    for (const Entry& t : terms) g = std::max(g, f * std::abs(t.val) * col_mag(t.idx, 0.0));
    stats_.mag_max = std::max(stats_.mag_max, g);
    if (g <= mag_line_) return true;
    ++stats_.mag_cross;
    // The kept columns whose terms cross the line, shifted to their bound nearer to 0.
    mag_shift_.clear();
    double rhs2 = rhs, g2 = 0.0;
    for (const Entry& t : terms) {
      const Index k = t.idx;
      double v = col_mag(k, 0.0);
      if (opt_.magnitude_shift && f * std::abs(t.val) * v > mag_line_) {
        const bool lo = small_bound(lb_[k]), hi = small_bound(ub_[k]);
        const double s = std::round(lo && (!hi || std::abs(lb_[k]) <= std::abs(ub_[k])) ? lb_[k] : (hi ? ub_[k] : 0.0));
        if (s != 0.0 && col_mag(k, s) < v) {
          mag_shift_.push_back({k, s});
          rhs2 -= t.val * s;
          v = col_mag(k, s);
        }
      }
      g2 = std::max(g2, f * std::abs(t.val) * v);
    }
    g2 = std::max(g2, f * std::abs(rhs2));
    // An integer x_j: the caller found rhs / coef and a_k / coef integral by integral()'s relative test, i.e. up to
    // the rounding of the input's own data at its magnitude, so rhs / coef - sum (a_k / coef) s (s integral) is
    // integral up to that rounding, and the shifted side shows it at a smaller magnitude: presolve_probing1's row 0
    // gives b / a = 812531894 in double, exactly 812531894.000000033 (half an ulp), and the shifted side is a times
    // 446.000000033. Kept, that fraction is x_j's in postsolve and goes into column j's other rows times a_rj (734 x
    // 3.3e-8 = 2.4e-5 in row 2, the postsolved point beyond the tolerance: T-0121's C2 for an integer pivot). So the
    // shifted side is rounded to the multiple coef N: the equation moves by |coef| times the fraction (8e-8), and if
    // that is more than feas_tol the reduction is skipped. integral() is not asked again: at the small side its
    // absolute 1e-9 tests the input's rounding, and the answer would depend on how the products were rounded (FMA or
    // not; presolve_subst1: 6.9e-9 exactly, 8e-10 in two roundings). Rows of the shifted columns that would have
    // become integer pivots later can miss their test the same way (presolve_subst1 keeps two integer columns the
    // unshifted run substituted from rows 0 and 1: 5 x 14 instead of 5 x 12, still solved at the root).
    const bool snap = is_int_[j] && !mag_shift_.empty();
    const bool snap_ok = !snap || std::abs(coef * std::round(rhs2 / coef) - rhs2) <= opt_.feas_tol;
    if (g2 > mag_line_ || mag_shift_.empty() || !snap_ok) {
      if (log_.verbosity() >= 4) {
        log_.log(4, "  magnitude: col %d not substituted from row %d (%.3g, shifted %.3g, line %.3g)\n", j, skip, g, g2,
                 mag_line_);
      }
      ++stats_.mag_skips;
      return false;
    }
    for (const Entry& s : mag_shift_) shift_col(s.idx, s.val);
    rhs = rlb_[skip];
    if (snap) {
      const double snapped = coef * std::round(rhs / coef);
      carry_[skip] += std::abs(snapped - rhs);  // the equation moved by that much (T-0116's record of a row)
      rhs = snapped;
      rlb_[skip] = rub_[skip] = rhs;
    }
    return true;
  }

  // x_k = s + x_k': the sides of column k's rows move by a_rk s, the cost into the offset (as int_divisors with g = 1).
  void shift_col(Index k, double s) {
    if (log_.verbosity() >= 4) {
      log_.log(4, "  magnitude: col %d [%.17g, %.17g] shifted by %.17g\n", k, lb_[k], ub_[k], s);
    }
    charges_leave(k);
    for (const Entry& e : cols_[k]) {
      const Index r = e.idx;
      if (!row_alive_[r]) continue;
      const double d = e.val * s;
      // agg_round_exact: the step is recorded (side_sub); it keeps a trusted row trusted.
      const bool r_trusted = track_ && row_trusted(r);
      const bool r_rounded = track_ && (side_step_rounds(rlb_[r], e.val, s, d) || side_step_rounds(rub_[r], e.val, s, d));
      carry_round(r, d);  // as every change of a side (T-0116)
      side_sub(r, e.val, s);
      // The term a s leaves the row's magnitude, and with it the slack of 1e-12 of that magnitude that propagation's
      // rounding allowed the row (eps_fp): the input's data at that magnitude hold its points only to their own
      // rounding, which the shifted row at a small side would show as a miss beyond feas_tol. The row keeps the slack
      // as an allowance. scaled_near_parallel 1230101 case 10788: the optimum misses an equation with a side of 2e9 by
      // 7.9e-6 (33 ulps); shifted to -45, substituted (x 20543) and aggregated, the miss reached a singleton row on the
      // shifted integer beyond feas_tol plus the carried 4.6e-6, which rounded it up to 1 where the optimum has 0
      // (wrong INFEASIBLE since T-0115, before any release).
      carry_[r] += 1e-12 * std::abs(d);
      if (std::isfinite(rlb_[r])) rlb_[r] -= d;
      if (std::isfinite(rub_[r])) rub_[r] -= d;
      row_moved(r, r_trusted, r_rounded);
      if (static_cast<size_t>(r) < row_act_.size()) row_act_[r].stamp = -1;
    }
    offset_ += cost_[k] * s;
    // A bound propagation widened (lwide_ / uwide_) and its raw value move with the column: fixed at that bound
    // later, the column takes the raw value in the new coordinates (fix_lb_value). A widened bound equals the bound
    // after the shift exactly when it did before (a widened bound the bound has left is dropped, so that the
    // shift's rounding cannot make the two equal; T-0133).
    const bool lw = lwide_[k] == lb_[k], uw = uwide_[k] == ub_[k];
    // agg_round_exact: a side keeps its class where the shift is exact (the exact bound shifts by s too).
    uint8_t cl = kSrcOther, cu = kSrcOther;
    if (track_) {
      if (std::isfinite(lb_[k]) && sum_err(lb_[k], -s, lb_[k] - s) == 0.0) cl = side_src(k, true);
      if (std::isfinite(ub_[k]) && sum_err(ub_[k], -s, ub_[k] - s) == 0.0) cu = side_src(k, false);
    }
    if (verr_ && !is_int_[k]) {  // the exact bounds move by s itself
      for (const bool lower : {true, false}) {
        ValErr e = val_err(k, lower);
        if (!std::isfinite(e.b)) continue;
        const double at = e.at - s;
        e.err += sum_err(e.at, -s, at);
        e.at = at;
        e.b -= s;
        (lower ? verr_lo_ : verr_up_)[k] = e;
      }
    }
    lb_[k] -= s;
    ub_[k] -= s;
    if (track_) {
      src_lo_[k] = {lb_[k], cl};
      src_up_[k] = {ub_[k], cu};
    }
    lwide_[k] = lw ? lb_[k] : std::numeric_limits<double>::quiet_NaN();
    uwide_[k] = uw ? ub_[k] : std::numeric_limits<double>::quiet_NaN();
    lraw_[k] -= s;
    uraw_[k] -= s;
    out_.stack_.push_back({k, s, 1.0, {{k, -1.0}}});  // x_k = s + x_k'
    ++stats_.mag_shifts;
  }

  // Entries that substituting column j out of row i (live entries r) would create in its other rows.
  long long new_entries(Index j, Index i, const std::vector<Entry>& r) {
    if (mark_.size() != static_cast<size_t>(n_)) mark_.assign(n_, -1);
    long long cnt = 0;
    // A row much longer than the columns of r is not walked: whether it holds a column of r is read from that
    // column instead (triptim1: the rows of a candidate are over a thousand entries long, its columns about 20).
    long long col_len = 0;
    for (const Entry& e : r) col_len += e.idx != j ? static_cast<long long>(cols_[e.idx].size()) : 0;
    for (const Entry& x : cols_[j]) {
      if (!row_alive_[x.idx] || x.idx == i) continue;
      if (static_cast<long long>(row_len(x.idx)) > col_len) {
        for (const Entry& e : r) {
          if (e.idx == j) continue;
          bool found = false;
          for (const Entry& y : cols_[e.idx]) {
            if (y.idx == x.idx) {
              found = true;
              break;
            }
          }
          cnt += !found;
        }
        continue;
      }
      for (const Entry& e : rows_[x.idx]) mark_[e.idx] = x.idx;
      for (const Entry& e : r) cnt += e.idx != j && mark_[e.idx] != x.idx;
    }
    return cnt;
  }

  // Parallel columns A_j = s A_k with c_j = s c_k (same type; s = +-1 for integers): x_k and x_j only appear as
  // y = x_k + s x_j, so x_j is removed and x_k becomes y with the bounds of that sum.
  long long parallel_cols() {
    long long ch = 0;
    // As parallel_rows: the normalized columns (sorted by row, scaled so the first value is 1) in one array,
    // equal hashes found by sorting. A merge touches only its two columns, so the group order does not matter.
    std::vector<Entry>& norm = par_norm_;
    std::vector<double>& raw = par_raw_;
    std::vector<Index>& off = par_off_;
    std::vector<double>& first = par_first_;
    std::vector<std::pair<uint64_t, Index>>& keys = par_keys_;
    norm.clear();
    keys.clear();
    off.assign(n_ + 1, 0);
    first.assign(n_, 0.0);
    for (Index j = 0; j < n_; ++j) {
      off[j] = static_cast<Index>(norm.size());
      if (!col_alive_[j] || col_size_[j] < 1 || lb_[j] == ub_[j]) continue;
      for (const Entry& e : cols_[j]) {
        if (row_alive_[e.idx]) norm.push_back(e);
      }
      const auto vb = norm.begin() + off[j], ve = norm.end();
      std::sort(vb, ve, [](const Entry& x, const Entry& y) { return x.idx < y.idx; });
      first[j] = vb->val;
      raw.resize(norm.size());
      uint64_t h = 1469598103934665603ULL ^ (static_cast<size_t>(ve - vb) * 2 + is_int_[j]);
      for (auto it = vb; it != ve; ++it) {
        Entry& e = *it;
        raw[static_cast<size_t>(it - norm.begin())] = e.val;
        e.val /= first[j];
        const auto q = static_cast<int64_t>(std::llround(e.val * 1e6));
        h = (h ^ static_cast<uint64_t>(e.idx)) * 1099511628211ULL;
        h = (h ^ static_cast<uint64_t>(q)) * 1099511628211ULL;
      }
      keys.push_back({h, j});
    }
    off[n_] = static_cast<Index>(norm.size());
    std::sort(keys.begin(), keys.end());
    for (size_t g0 = 0, g1; g0 < keys.size(); g0 = g1) {
      for (g1 = g0 + 1; g1 < keys.size() && keys[g1].first == keys[g0].first; ++g1) {}
      for (size_t x = g0; x < g1 && g1 - g0 > 1; ++x) {
        const Index k = keys[x].second;
        if (!col_alive_[k]) continue;
        const Index lenk = off[k + 1] - off[k];
        for (size_t y = x + 1; y < g1; ++y) {
          const Index j = keys[y].second;
          if (!col_alive_[j] || is_int_[j] != is_int_[k] || off[j + 1] - off[j] != lenk) continue;
          bool same = true;
          for (Index t = 0; t < lenk && same; ++t) {
            const Entry &e1 = norm[off[k] + t], &e2 = norm[off[j] + t];
            same = e1.idx == e2.idx && std::abs(e1.val - e2.val) <= 1e-12 * std::max(1.0, std::abs(e1.val));
          }
          if (!same) continue;
          double s = first[j] / first[k];  // A_j = s A_k
          if (is_int_[k]) {
            if (std::abs(std::abs(s) - 1.0) > 1e-12) continue;
            s = s > 0 ? 1.0 : -1.0;
          } else if (std::abs(s) > 1e3 || std::abs(s) < 1e-3) {
            continue;
          }
          if (std::abs(cost_[j] - s * cost_[k]) > 1e-12 * std::max(1.0, std::abs(cost_[j]))) continue;
          // The merged problem has a_ik y = a_ik x_k + s a_ik x_j in row i, where the problem has a_ik x_k + a_ij x_j:
          // it leaves out (a_ij - s a_ik) x_j in each row and (c_j - s c_k) x_j in the objective. Merged only if each
          // is round-off or at most kDropTol times x_j's range. A relative 1e-12 (with s = -1.00000000000005 taken as
          // -1 for integers) took 999999999.99995 beside -1e9 as parallel, leaving out 5e-5 x_j with x_j up to 3e4,
          // and the gcd test then found the model infeasible (optimum -1; sparsify5, T-0101's pre-review; default
          // settings, since v0.5.0; T-0123).
          bool exact = dropped_term(cost_[j] - s * cost_[k], cost_[j], j) <= kDropTol;
          for (Index t = 0; t < lenk && exact; ++t) {
            const double aj = raw[static_cast<size_t>(off[j] + t)], ak = raw[static_cast<size_t>(off[k] + t)];
            exact = dropped_term(aj - s * ak, aj, j) <= kDropTol;
          }
          double cost_diff = 0.0;
          const bool by_free = !exact && free_pairs_ && free_pair_equal(j, k, s, lenk, &cost_diff);
          if (!exact && !by_free) continue;
          // Bounds of y = x_k + s x_j.
          const double jl = s > 0 ? lb_[j] : ub_[j], ju = s > 0 ? ub_[j] : lb_[j];
          double yl = std::isfinite(lb_[k]) && std::isfinite(jl) ? lb_[k] + s * jl : -kInf;
          double yu = std::isfinite(ub_[k]) && std::isfinite(ju) ? ub_[k] + s * ju : kInf;
          const bool widen = opt_.parcol_round && !is_int_[k];
          int widened = 0;
          if (widen) {
            // parcol_round (T-0545): each finite bound widened by 4 ulp of its terms' magnitude, |bound_k| + |s
            // bound_j|: the product's rounding, the sum's, and half an ulp that each bound may already lie inside
            // the exact one (a singleton row's quotient). Where the terms cancel, that error is all of the bound.
            if (std::isfinite(yl)) {
              const double w = yl - 4.0 * 0x1p-53 * (std::abs(lb_[k]) + std::abs(s * jl));
              widened += w != yl ? 1 : 0;
              yl = w;
            }
            if (std::isfinite(yu)) {
              const double w = yu + 4.0 * 0x1p-53 * (std::abs(ub_[k]) + std::abs(s * ju));
              widened += w != yu ? 1 : 0;
              yu = w;
            }
          }
          if (std::abs(yl) > kBig && std::isfinite(yl)) continue;
          if (std::abs(yu) > kBig && std::isfinite(yu)) continue;
          stats_.parcol_round += widened;
          Presolver::Step st;
          st.col = j;
          st.other = k;
          st.coef = s;
          st.lb = lb_[j];
          st.ub = ub_[j];
          st.olb = lb_[k];
          st.oub = ub_[k];
          st.integer = is_int_[k];
          st.widened = widen;
          // Every merge the switch reaches (T-0602): its bounds and its postsolve split (Step::widened) are the only
          // places parcol_round acts, so none in a solve means the switch changed nothing in it.
          if (widen) g_parcol_round.fetch_add(1, std::memory_order_relaxed);
          out_.stack_.push_back(st);
          if (log_.verbosity() >= 4) log_.log(4, "  parallel cols: col %d += %g col %d\n", k, s, j);
          // Each row's left-out term, at most kDropTol, moves it from a point of the problem (T-0116's carry_).
          for (Index t = 0; t < lenk; ++t) {
            const double aj = raw[static_cast<size_t>(off[j] + t)], ak = raw[static_cast<size_t>(off[k] + t)];
            carry_[norm[off[j] + t].idx] += dropped_term(aj - s * ak, aj, j);
            if (std::fma(-s, ak, aj) != 0.0) row_untrusted(norm[off[j] + t].idx);  // left out, not recorded
          }
          if (verr_ && !is_int_[k]) {  // the sum of the exact bounds
            const ValErr lo{yl, yl, std::isfinite(yl) ? merged_err(k, j, true, s, jl, yl) : 0.0};
            const ValErr up{yu, yu, std::isfinite(yu) ? merged_err(k, j, false, s, ju, yu) : 0.0};
            verr_lo_[k] = lo;
            verr_up_[k] = up;
          }
          charges_leave(k);  // x_k becomes y
          lb_[k] = yl;
          ub_[k] = yu;
          src_reset(k);
          merged_[k] = 1;
          col_alive_[j] = 0;
          for (const Entry& e : cols_[j]) {
            if (row_alive_[e.idx]) --row_size_[e.idx];
          }
          ++stats_.parallel_cols;
          ++ch;
          if (by_free) {  // y keeps the cost c_k, which now may lie that much further from the one that was meant
            cost_err_[k] += std::abs(cost_diff / s);
            ++stats_.free_pairs;
            g_free_pairs.fetch_add(1, std::memory_order_relaxed);
          }
        }
      }
    }
    return ch;
  }

  // free_cols, the second rule (T-1369): columns j and k, A_j = s A_k within the tolerances of parallel_cols() with len
  // entries each, are one free column although c_j - s c_k (*diff, to within its last digit) is more than those allow.
  // Why the merge is exact: A_j = s A_k to the last bit, so with y = x_k + s x_j no row and no bound sees x_j on its own.
  // It is left in the objective alone, with c_j - s c_k, and there are two cases only: that is 0, and the merged problem
  // is the problem, or it is not, and every feasible model is unbounded along x_j = -t, x_k = s t. What decides between
  // them are the costs that the input's author meant, which the stored ones only approximate: presolve's own steps and the
  // decimals' last digit may have put cost_err_[j] + |s| cost_err_[k] between them (T-0946's record, every rounding at
  // its exact size; the factor covers the rounding of its sums). A difference within that is no evidence of a ray, and
  // the two are taken as equal; one beyond it is data and stays, as it does with an unknown rounding (infinite). It also
  // stays while both costs are the input's own, however close they are: their author wrote two different numbers. (This
  // rule is asked only where the test of parallel_cols() refuses, which takes any two costs within 4 ulp as equal, and
  // behind its first test, which refuses a difference beyond 1e-12 of the cost whatever is recorded.)
  // Where the stored doubles do have that ray, with a gain below their own rounding, the answer is OPTIMAL and not
  // UNBOUNDED: by design. A row entry off by one bit is a row that blocks the ray (T-1303's wrong answers), so no
  // tolerance there. The walk over the two columns' entries is the third over them, after the two of parallel_cols().
  bool free_pair_equal(Index j, Index k, double s, Index len, double* diff) const {
    const auto free = [&](Index c) { return !is_int_[c] && lb_[c] == -kInf && ub_[c] == kInf; };
    if (!free(j) || !free(k)) return false;
    *diff = std::fma(-s, cost_[k], cost_[j]);
    const auto input = [&](Index c) { return cost_err_[c] == input_doubt(cost_[c]); };
    const double known = cost_err_[j] + std::abs(s) * cost_err_[k];
    const char* why = nullptr;
    if (input(j) && input(k)) {
      why = "the input's costs";
    } else if (!(known < kInf)) {
      why = "unknown rounding";
    } else if (!(std::abs(*diff) <= known * (1.0 + 0x1p-40))) {
      why = "more than rounding";
    }
    for (Index t = 0; t < len && why == nullptr; ++t) {
      const double aj = par_raw_[static_cast<size_t>(par_off_[j] + t)], ak = par_raw_[static_cast<size_t>(par_off_[k] + t)];
      if (std::fma(-s, ak, aj) != 0.0) why = "a row";
    }
    if (log_.verbosity() >= 4) {
      log_.log(4, "  free pair: col %d = %g col %d, costs %.17g %.17g, difference %.3g, rounding %.3g: %s%s\n", j, s, k,
               cost_[j], cost_[k], *diff, known, why ? "left, " : "merged", why ? why : "");
    }
    return why == nullptr;
  }

  bool binary(Index j) const { return is_int_[j] && lb_[j] == 0.0 && ub_[j] == 1.0; }

  // Whether column j is in a row (other than skip) of three or more binaries with one coefficient a and the side
  // a on the bounded side of a: sum x <= 1 or sum x = 1 after scaling. Rows of up to 64 columns of j are looked
  // at, each scanned in full.
  bool packing_member(Index j, Index skip) const {
    if (col_size_[j] > 64) return false;
    for (const Entry& c : cols_[j]) {
      const Index r = c.idx;
      if (r == skip || !row_alive_[r] || row_size_[r] < 3) continue;
      const double a = c.val;
      if (a > 0 ? rub_[r] != a : rlb_[r] != a) continue;
      bool ok = true;
      for (const Entry& e : rows_[r]) {
        if (!col_alive_[e.idx]) continue;
        if (e.val != a || !binary(e.idx)) {
          ok = false;
          break;
        }
      }
      if (ok) return true;
    }
    return false;
  }

  // agg_round_exact (MILP_AGG_ROUND=2; T-0584): the widening of an aggregation's translated bound by its true rounding
  // only. agg_round widens every translated side t(B) = (b - a_j B) / a_k (x_j and x_k continuous) by r, 4 ulp of
  // (|b| + |a_j| |B|) / |a_k|: a side computed inward of the exact one (what the same steps give in exact arithmetic)
  // cut off the optimum of scaled_structured 5220001 #2220 and #9734 (T-0536, T-0549). r covers the translation's
  // rounding, and b's, a_j's, a_k's and B's inward rounding of an ulp or so. A side gets less than r only where each
  // of those is shown away; the steps that decide within a tolerance (cmargin_, carry_: forcing at lraw, the collapse
  // of a domain, kDropTol drops) are covered by neither form, as before.
  // (E) The equation is exact (row_exact): every step that changed it put its rounding into the row's record (exact
  //     residuals: fix_col, substitute from a trusted equation, shift_col, parallel columns with a_j = s a_k
  //     exactly, parallel rows with drop = lambda keep exactly: keep's coefficients, and the sides of both over
  //     lambda with the divisions' residuals) and none rounded (a nonzero residual sets kRowRounded); any other
  //     coefficient or side write leaves
  //     the row untrusted (set_coef from other steps, sparsify, probing lifts, the divisor, integer rows, a drop over
  //     an unbounded column, the stamps rsl_ / rsu_ left behind). A continuous column is fixed into a trusted row
  //     only at lb_ = ub_ with both sides outward (its exact domain is that point). An equation not shown exact
  //     takes r.
  // (S) x_j's side B is not inward of its exact one (side_src, outward_src; the class holds while the bound keeps
  //     the value it was set to, and every other bound write resets it):
  //     - kSrcInput: the column's own bound, a constraint (kept through shift_col where lb - s is exact). Also both
  //       sides of a column that dual fixing or a forcing row puts at its lower (upper) bound by choice where that
  //       side is kSrcInput (src_fix): the same step in exact arithmetic puts the column at that same value, so its
  //       exact domain is that point. Whether the step is taken is decided as before (forcing within feas_tol).
  //     - kSrcImplied (propagate, continuous columns): v = (rub - res) / a widened to w by eps = 1e-12 (mag + scale)
  //       / |a| (+ 1e-11 |v|). v errs by at most (n + 3) u (mag + scale) / |a| + u |v| (the products, the sum of n - 1
  //       terms, the two differences, the quotient), the other columns' bounds by 2 u mag / |a| (an ulp each, the
  //       premise of r), the side by its recorded inward rounding R. With a trusted row, n <= 4096 ((n + 5) u <=
  //       0.46e-12) and R <= 0.25e-12 (mag + scale) the sum is at most 0.71e-12 (mag + scale) / |a| + u |v|: w - v
  //       >= eps + 1e-13 |v| (checked; relax_up may snap to an integer just past v) covers it. Or v itself where it
  //       is shown not inward (implied_exact): the row is exact (E), every product a_l B_l of the activity is exact
  //       over a side B_l that is outward (so the activity is not inward of the exact one: at most the exact minimum,
  //       at least the exact maximum), every partial sum and the two differences are exact (TwoSum), and v = fl(num
  //       / a) lies on the outward side of num / a (its exact remainder). The term k itself may be inexact: it is
  //       subtracted from the sum and only that difference is checked.
  //     - kSrcSingleton: fl(s / a) from an exact row, on the outward side of s / a (its exact remainder says which).
  //       A quotient that may lie inward (half an ulp), or one from a row not shown exact or moved by
  //       singleton_carry, is kSrcSingletonIn: not outward.
  //     - kSrcAgg: a side of this step's exact path (below); one widened by r is kSrcAggWide, not outward.
  //     - Everything else (probing, group propagation, cliques, dual bounds, dominated columns, forcing and dual
  //       fixing elsewhere than at an input side, parallel columns' y, the divisor, a collapsed domain, integer
  //       rounding): kSrcOther, not outward.
  // With (E) and (S) the side is the exact translation of a bound not inward of x_j's exact one, rounded outward:
  // p = a_j B and s = b - p with their exact errors (pe = fma(a_j, B, -p), se by TwoSum), q = s / a_k with its exact
  // remainder rem; the exact value is q + (rem + se - pe) / a_k (translate_directed). Where se = pe the numerator is
  // exact and q is the plain value: kept where rem = 0 or q lies outward already, else one ulp out. Otherwise q is
  // moved out by E = 2 (|rem| + |se| + |pe|) / |a_k| and one more ulp ("two ulp" is not enough under cancellation:
  // b = 1, a_j = 3, B = fl(1/3), a_k = 1 give s = 0 and the exact 2^-54). A side never comes out tighter than the
  // plain value; where they are equal the step is agg_round = 0's. Values near underflow take r.
  //
  // (b - a_j B) / a_k rounded down (up): `how` 0 the plain quotient, 1 one ulp out, 2 by the error bound. False
  // where it cannot be shown (infinite values, underflow).
  static bool translate_directed(double b, double aj, double B, double ak, bool down, double& out, int& how) {
    if (!std::isfinite(b) || !std::isfinite(aj) || !std::isfinite(B) || !std::isfinite(ak) || ak == 0.0) return false;
    constexpr double kTiny = 0x1p-900;  // above it a product's and a quotient's residuals are exact
    const double p = aj * B;           // named: not fused into the difference
    if (!std::isfinite(p) || (p == 0.0 && aj != 0.0 && B != 0.0) || (p != 0.0 && std::abs(p) < kTiny)) return false;
    const double pe = std::fma(aj, B, -p);  // a_j B = p + pe
    const double s = b - p;
    if (!std::isfinite(s) || (s != 0.0 && std::abs(s) < kTiny)) return false;
    const double se = sum_err(b, -p, s);  // b - p = s + se
    const double q = s / ak;
    if (!std::isfinite(q) || (q == 0.0 && s != 0.0) || (q != 0.0 && std::abs(q) < kTiny)) return false;
    const double rem = std::fma(-q, ak, s);  // s = q a_k + rem
    const double dir = down ? -kInf : kInf;
    if (se == pe) {
      // The numerator is s: the exact value is q + rem / a_k.
      const bool above = rem != 0.0 && (rem > 0.0) == (ak > 0.0);  // the exact value above q
      const bool below = rem != 0.0 && !above;
      if (down ? !below : !above) {
        out = q;
        how = 0;
      } else {
        out = std::nextafter(q, dir);
        how = 1;
      }
      return true;
    }
    const double E = 2.0 * ((std::abs(rem) + std::abs(se)) + std::abs(pe)) / std::abs(ak);
    out = std::nextafter(down ? q - E : q + E, dir);
    how = 2;
    return std::isfinite(out);
  }

  // aggregate() with agg_round_exact: x_k's translated sides [kl, ku] (plain, x_j and x_k continuous) take the exact
  // path where (E) and (S) hold, else the widening r; the classes of the sides (cl, cu); the counts.
  void agg_exact(Index i, Index j, Index k, double b, double aj, double ak, double r, double& kl, double& ku,
                 uint8_t& cl, uint8_t& cu) {
    const double kl0 = kl, ku0 = ku, kl1 = kl - r, ku1 = ku + r;
    const bool eq = row_exact(i) && rlb_[i] == b && rub_[i] == b;
    // a_j / a_k > 0: x_k falls with x_j, its lower side from ub_j, its upper from lb_j.
    const bool falls = (aj > 0.0) == (ak > 0.0);
    const double bl = falls ? ub_[j] : lb_[j], bu = falls ? lb_[j] : ub_[j];
    const bool sl = outward_src(side_src(j, !falls)), su = outward_src(side_src(j, falls));
    double kl2 = kl1, ku2 = ku1;
    int hl = 3, hu = 3;  // 3: r
    double v = 0.0;
    if (eq && sl && std::isfinite(bl) && translate_directed(b, aj, bl, ak, true, v, hl)) kl2 = std::min(v, kl0);
    else hl = 3;
    if (eq && su && std::isfinite(bu) && translate_directed(b, aj, bu, ak, false, v, hu)) ku2 = std::max(v, ku0);
    else hu = 3;
    cl = hl < 3 ? kSrcAgg : kSrcAggWide;
    cu = hu < 3 ? kSrcAgg : kSrcAggWide;
    long long* how_count[4] = {&stats_.agg_exact_plain, &stats_.agg_exact_ulp, &stats_.agg_exact_bound,
                               &stats_.agg_exact_full};
    if (std::isfinite(kl0)) ++*how_count[hl];
    if (std::isfinite(ku0)) ++*how_count[hu];
    // The sides on which two forms give different steps: the values differ and one of them moves the bound or
    // crosses the other side (tighten() reads l and u no further). None in a whole solve: the same program.
    auto differs = [&](double la, double ua, double lb2, double ub2) {
      const int lo = la != lb2 && (std::max(la, lb2) > lb_[k] || std::max(la, lb2) > std::min(ua, ub2));
      const int hi = ua != ub2 && (std::min(ua, ub2) < ub_[k] || std::min(ua, ub2) < std::max(la, lb2));
      return lo + hi;
    };
    const int vs0 = differs(kl2, ku2, kl0, ku0), vs1 = differs(kl2, ku2, kl1, ku1);
    stats_.agg_round += vs0;
    if (vs0 > 0) g_agg_round_total.fetch_add(vs0, std::memory_order_relaxed);
    stats_.agg_round_vs1 += vs1;
    if (vs1 > 0) g_agg_round_vs1_total.fetch_add(vs1, std::memory_order_relaxed);
    if (log_.verbosity() >= 4 && (vs0 > 0 || vs1 > 0)) {
      // Why a side took r: the equation (row i's state bits, its sides against the stamps, its record) and x_j's
      // sides' classes (side_src; 9 other, also a class whose value the bound has left).
      log_.log(4, "  agg round exact: col %d -> col %d [%.17g, %.17g] -> [%.17g, %.17g] (%d %d; r %g; row %d state %d "
               "stamped %d%d record %g %g; x_j classes %d %d)\n", j, k, kl0, ku0, kl2, ku2, hl, hu, r, i, rst_[i],
               rlb_[i] == rsl_[i] ? 1 : 0, rub_[i] == rsu_[i] ? 1 : 0, elb_[i], eub_[i], side_src(j, true),
               side_src(j, false));
    }
    kl = kl2;
    ku = ku2;
  }

  // Doubleton equations a_j x_j + a_k x_k = b: substitute x_j = (b - a_k x_k) / a_j everywhere, move the bounds
  // of x_j onto x_k and drop the row. x_j is continuous, or both are integer with a_k / a_j and b / a_j integral.
  long long aggregate() {
    long long ch = 0;
    index_open();
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || row_size_[i] != 2 || rlb_[i] != rub_[i]) continue;
      if (loop_halted(1)) break;
      Entry e[2];
      int cnt = 0;
      for (const Entry& x : rows_[i]) {
        if (col_alive_[x.idx] && cnt < 2) e[cnt++] = x;
      }
      if (cnt != 2) continue;
      double b = rlb_[i];
      if (!std::isfinite(b) || std::abs(b) > kBig) continue;
      // Eliminate a continuous column; prefer the larger coefficient (stable).
      int el;
      bool either = false;  // the other column may be eliminated as well (agg_pivot)
      if (!is_int_[e[0].idx] && !is_int_[e[1].idx]) {
        el = std::abs(e[0].val) >= std::abs(e[1].val) ? 0 : 1;
        either = true;
      } else if (!is_int_[e[0].idx]) {
        el = 0;
      } else if (!is_int_[e[1].idx]) {
        el = 1;
      } else {
        // Both integer: x_j stays integral iff a_k / a_j and b / a_j are integers.
        auto ok = [&](int t) { return integral(e[1 - t].val / e[t].val) && integral(b / e[t].val); };
        const bool ok0 = ok(0), ok1 = ok(1);
        if (!ok0 && !ok1) continue;
        either = ok0 && ok1;
        el = ok0 && ok1 ? (col_size_[e[0].idx] <= col_size_[e[1].idx] ? 0 : 1) : (ok0 ? 0 : 1);
        // Complements x + y = 1 of two binaries: the one that is a member of a packing or partitioning row stays,
        // so that the row keeps its form for the clique steps and the one-of groups (traininstance6: the 501
        // members of a group were replaced by their complements, sum y = 500, and no step recognized the group).
        if (opt_.keep_members && ok0 && ok1 && e[0].val == e[1].val && b == e[0].val && binary(e[0].idx) &&
            binary(e[1].idx)) {
          const bool m0 = packing_member(e[0].idx, i), m1 = packing_member(e[1].idx, i);
          if (m0 != m1) el = m0 ? 1 : 0;
        }
      }
      // Threshold pivoting (agg_pivot): the other column if this one's factor is above the limit and it may be
      // eliminated with a factor within it, else no aggregation.
      if (!pivot_ok(e[el].idx, e[el].val, i)) {
        if (!either || !pivot_ok(e[1 - el].idx, e[1 - el].val, i)) {
          ++stats_.pivot_skips;
          if (log_.verbosity() >= 4) log_.log(4, "  pivot: col %d not aggregated from row %d\n", e[el].idx, i);
          continue;
        }
        el = 1 - el;
        ++stats_.pivot_swaps;
      }
      const Index j = e[el].idx, k = e[1 - el].idx;
      const double aj = e[el].val, ak = e[1 - el].val;
      const double ratio = std::abs(ak / aj);
      if (ratio > 1e4 || ratio < 1e-4 || col_size_[j] > 64) continue;
      // Magnitudes: x_k may be shifted to a bound (b is then the row's new side), or the aggregation skipped.
      if (!keep_magnitude(j, b, aj, {{k, ak}}, i)) continue;
      if (!is_int_[j]) exact_equation(i, b);  // as in substitute_equations (side_exact; T-0385)
      // Bounds of x_j translated to x_k: x_k = (b - aj x_j) / ak.
      const double v1 = std::isfinite(lb_[j]) ? (b - aj * lb_[j]) / ak : (aj / ak > 0 ? kInf : -kInf);
      const double v2 = std::isfinite(ub_[j]) ? (b - aj * ub_[j]) / ak : (aj / ak > 0 ? -kInf : kInf);
      double kl = std::min(v1, v2), ku = std::max(v1, v2);
      // With x_j continuous, a point within the row's tolerance has x_k up to (feas_tol + carried) / |a_k| beyond
      // these bounds, plus x_j's own margin times |a_j / a_k|. feas_tol / max(1, |a_k / a_j|) alone rounded x_k's
      // range [0, 0.999999892] down to [0, 0] (5.4e-10 against the row's 1.1e-6), and the point had x_k = 1 (C3;
      // since v0.5.0, default settings; T-0116). Two integer columns keep the old rounding: their bounds are integral
      // and the ratios exact.
      double xtol = opt_.feas_tol / std::max(1.0, ratio);
      if (!is_int_[j]) xtol = std::max(xtol, row_tol(i) / std::abs(ak) + cmargin(j) / ratio);
      uint8_t cl = kSrcOther, cu = kSrcOther;  // the classes of x_k's new sides (agg_round_exact)
      if (is_int_[k]) {
        kl = std::ceil(kl - xtol);
        ku = std::floor(ku + xtol);
      } else if (opt_.agg_round) {
        // agg_round (T-0537): the translated bounds widened by their rounding, x_j's bound's ulps and the quotient's
        // (4 ulp of (|b| + |a_j| max |bound_j|) / |a_k|). A point at the widened bound puts x_j about 4 ulp of its
        // magnitude beyond its bound, far inside the tolerance.
        const double bmax = std::max(std::isfinite(lb_[j]) ? std::abs(lb_[j]) : 0.0,
                                     std::isfinite(ub_[j]) ? std::abs(ub_[j]) : 0.0);
        const double r = 4.0 * 0x1p-53 * (std::abs(b) + std::abs(aj) * bmax) / std::abs(ak);
        if (opt_.agg_round_exact) {
          agg_exact(i, j, k, b, aj, ak, r, kl, ku, cl, cu);
        } else {
          // Bounds the widening loosened: those the unwidened one would have tightened.
          const int loosened = (kl > lb_[k] ? 1 : 0) + (ku < ub_[k] ? 1 : 0);
          stats_.agg_round += loosened;
          if (loosened > 0) g_agg_round_total.fetch_add(loosened, std::memory_order_relaxed);
          if (log_.verbosity() >= 4 && (kl > lb_[k] || ku < ub_[k])) {
            log_.log(4, "  agg round: col %d -> col %d [%.17g, %.17g] widened by %g\n", j, k, kl, ku, r);
          }
          kl -= r;
          ku += r;
        }
      }
      if (verr_ && !is_int_[k]) {
        const bool falls = (aj > 0.0) == (ak > 0.0);  // x_k's lower side from x_j's upper one
        if (std::isfinite(kl)) val_ctx(true, kl, carried_err(i, b, j, aj, falls ? ub_[j] : lb_[j], k, ak, true, kl));
        if (std::isfinite(ku)) val_ctx(false, ku, carried_err(i, b, j, aj, falls ? lb_[j] : ub_[j], k, ak, false, ku));
      }
      tighten_src(k, kl, ku, xtol, cl, cu);
      val_ctx_clear();
      if (status_ != PresolveStatus::Reduced) break;
      if (log_.verbosity() >= 4) log_.log(4, "  aggregate col %d = (%.12g - %.12g col %d) / %.12g\n", j, b, ak, k, aj);
      if (opt_.deadline) count_substitute(j, {{k, ak}});
      substitute(j, b, aj, {{k, ak}}, i);
      remove_row(i);
      ++stats_.aggregations;
      ++ch;
    }
    index_close();
    return ch;
  }

  // Whether the rows of column j other than `skip` imply its bounds, given the current bounds of their other
  // columns: lo (hi) is set when one of them implies x_j >= lb_j (x_j <= ub_j). Row r: rlb_r - (max activity of
  // the others) <= a_rj x_j <= rub_r - (min activity of the others). When x_j is then substituted out of row
  // skip, these rows stay (with x_j replaced by its expression) and so do the bounds of their other columns, so
  // the bounds of x_j are redundant. The bound is evaluated in the current problem each time (a snapshot could
  // let two columns imply each other's bounds, e.g. x_j = x_k with both bounds derived from that row, and both
  // be dropped). Tolerances as for the substitution row (1e-9 relative, integers rounded by 1e-6), plus the
  // round-off of the activity (1e-12 of the magnitudes summed, as propagate's margin: a continuous bound
  // propagate tightened from row r is recognized, a bound the row misses by more is not). Only rows with
  // |a_rj| >= |a_j| / kMaxImpliedRatio (a_j: x_j's coefficient in row skip): a reduced point violating row r by v
  // puts x_j up to v / |a_rj| beyond its bound, and postsolve's clamp moves that into row skip as |a_j| v / |a_rj|
  // (milo-v12-6-r2-40-1 has ratios up to 100; 10 keeps 232 of the 270 rows removed without a limit).
  struct RowAct {
    double minact = 0.0, maxact = 0.0, mag = 0.0;  // over all live columns of the row
    int nmin = 0, nmax = 0;                        // terms with a bound beyond kBig
    int stamp = -1;                                // valid if equal to row_act_stamp_
    bool exact = false;                            // integer terms, totals below 2^52: the sums carry no rounding
  };
  // Sums of row r under the current bounds, kept until the row or its columns change (substitute_equations
  // starts a new stamp at every call and drops the rows of a column it substitutes; nothing else changes them
  // while implied_by_rows is in use).
  const RowAct& row_act(Index r) const {
    RowAct& c = row_act_[r];
    if (c.stamp == row_act_stamp_) return c;
    c = RowAct{};
    c.stamp = row_act_stamp_;
    c.exact = true;
    for (const Entry& e : rows_[r]) {
      const Index k = e.idx;
      if (!col_alive_[k]) continue;
      const double bl = e.val > 0 ? lb_[k] : ub_[k], bh = e.val > 0 ? ub_[k] : lb_[k];
      if (small_bound(bl)) {
        const double t = e.val * bl;
        c.minact += t, c.mag += std::abs(t), c.exact = c.exact && t == std::round(t);
      } else {
        ++c.nmin;
      }
      if (small_bound(bh)) {
        const double t = e.val * bh;
        c.maxact += t, c.mag += std::abs(t), c.exact = c.exact && t == std::round(t);
      } else {
        ++c.nmax;
      }
      c.exact = c.exact && c.mag <= 4503599627370496.0;
    }
    return c;
  }

  // How far short of column j's bound v the rows may fall and still imply it (substitute_equations,
  // implied_by_rows): 1e-9 of it, 7e-3 at 7.1e6; with implied_abs at most 1e-2 of feas_tol in the column and in
  // every row of it.
  double implied_tol(Index j, double v) const {
    const double rel = 1e-9 * (1.0 + std::abs(v));
    if (!opt_.implied_abs) return rel;
    double amax = 1.0;
    for (const Entry& x : cols_[j]) {
      if (row_alive_[x.idx]) amax = std::max(amax, std::abs(x.val));
    }
    return std::min(rel, 1e-2 * opt_.feas_tol / amax);
  }

  // The rounding error, at most, of a bound that row r implies on a column with coefficient a there, (side - the sum
  // of the other terms) / a: the sum's (none if every term is an integer, RowAct::exact), the difference's and the
  // division's. (implied_abs. The 1e-12 of the row's magnitude that implied_by_rows takes otherwise is 1e-8 at 1e4:
  // with it no row beyond that implied a bound to within implied_tol, not even exactly; cost266-UUE's 1.1e7.)
  double implied_err(Index r, double a) const {
    const RowAct& c = row_act(r);
    double scale = 1.0;
    if (std::isfinite(rlb_[r])) scale = std::max(scale, std::abs(rlb_[r]));
    if (std::isfinite(rub_[r])) scale = std::max(scale, std::abs(rub_[r]));
    return (c.exact ? 2.0 : row_size_[r] + 2.0) * 0x1p-53 * (c.mag + scale) / std::abs(a);
  }

  void implied_by_rows(Index j, Index skip, double aj, bool& lo, bool& hi) const {
    for (const Entry& x : cols_[j]) {
      const Index r = x.idx;
      if (lo && hi) return;
      if (r == skip || !row_alive_[r]) continue;
      const double a = x.val;
      if (std::abs(aj) > kMaxImpliedRatio * std::abs(a)) continue;
      const bool has_lb = std::isfinite(rlb_[r]), has_ub = std::isfinite(rub_[r]);
      // Sides that would give the missing bound: a > 0: rub gives an upper bound, rlb a lower one.
      const bool want_ub = !hi && (a > 0 ? has_ub : has_lb), want_lb = !lo && (a > 0 ? has_lb : has_ub);
      if (!want_ub && !want_lb) continue;
      double minact = 0.0, maxact = 0.0, mag = 0.0;
      int nmin_inf = 0, nmax_inf = 0;
      // The sums over the row without x_j. One long row is asked about by many of its columns (triptim1: rows of
      // over a thousand entries, 43 million entries walked per call of substitute_equations, twelve calls with no
      // substitution at all), so the sums over the whole row are kept while the row is unchanged (row_act). The
      // counts of unbounded terms without x_j follow from them; the sums only when every term is an integer and
      // the totals stay below 2^52: then total minus x_j's term is the same number as the sum that skips x_j.
      const RowAct& c = row_act(r);
      const double jl = a > 0 ? lb_[j] : ub_[j], jh = a > 0 ? ub_[j] : lb_[j];
      const int jmin_inf = small_bound(jl) ? 0 : 1, jmax_inf = small_bound(jh) ? 0 : 1;
      if (c.nmin - jmin_inf > 0 && c.nmax - jmax_inf > 0) {
        nmin_inf = nmax_inf = 1;  // neither side gives a bound (the walk below would stop at once)
      } else if (c.exact) {
        nmin_inf = c.nmin - jmin_inf, nmax_inf = c.nmax - jmax_inf;
        minact = c.minact - (jmin_inf ? 0.0 : a * jl);
        maxact = c.maxact - (jmax_inf ? 0.0 : a * jh);
        mag = c.mag - (jmin_inf ? 0.0 : std::abs(a * jl)) - (jmax_inf ? 0.0 : std::abs(a * jh));
      } else {
        for (const Entry& e : rows_[r]) {
          const Index k = e.idx;
          if (k == j || !col_alive_[k]) continue;
          const double bl = e.val > 0 ? lb_[k] : ub_[k], bh = e.val > 0 ? ub_[k] : lb_[k];
          if (small_bound(bl)) minact += e.val * bl, mag += std::abs(e.val * bl); else ++nmin_inf;
          if (small_bound(bh)) maxact += e.val * bh, mag += std::abs(e.val * bh); else ++nmax_inf;
          if (nmin_inf > 0 && nmax_inf > 0) break;
        }
      }
      double scale = 1.0;
      if (has_lb) scale = std::max(scale, std::abs(rlb_[r]));
      if (has_ub) scale = std::max(scale, std::abs(rub_[r]));
      const double err = opt_.implied_abs ? implied_err(r, a) : 1e-12 * (mag + scale) / std::abs(a);
      // From rub: a x_j <= rub - minact; from rlb: a x_j >= rlb - maxact.
      double ilo = -kInf, ihi = kInf;
      if (has_ub && nmin_inf == 0) (a > 0 ? ihi : ilo) = (rub_[r] - minact) / a;
      if (has_lb && nmax_inf == 0) (a > 0 ? ilo : ihi) = (rlb_[r] - maxact) / a;
      ilo -= err;
      ihi += err;
      if (is_int_[j]) {
        ilo = std::ceil(ilo - 1e-6);
        ihi = std::floor(ihi + 1e-6);
      }
      lo = lo || ilo >= lb_[j] - implied_tol(j, lb_[j]);
      hi = hi || ihi <= ub_[j] + implied_tol(j, ub_[j]);
    }
  }

  // Whether continuous column j has a variable bound: an inequality with integer columns whose continuous
  // coefficients all have one sign and the integer ones the other (x <= u y; as sparsify_protect).
  bool has_variable_bound(Index j) const {
    for (const Entry& x : cols_[j]) {
      const Index i = x.idx;
      if (!row_alive_[i] || rlb_[i] == rub_[i]) continue;
      int cs = 0, is = 0;
      bool ok = true;
      for (const Entry& e : rows_[i]) {
        if (!col_alive_[e.idx]) continue;
        int& sg = is_int_[e.idx] ? is : cs;
        const int v = e.val > 0 ? 1 : -1;
        if (sg == 0) sg = v;
        ok = ok && sg == v;
      }
      if (ok && cs != 0 && is != 0 && cs != is) return true;
    }
    return false;
  }

  // Equations sum_k a_k x_k = b: a column j is substituted out, x_j = (b - sum_{k != j} a_k x_k) / a_j. The row
  // stays as lb_j <= (b - sum_{k != j} a_k x_k) / a_j <= ub_j, without the sides that the row or the column's
  // other rows already imply (implied_by_rows; the row is removed if j is implied free). Column singletons cause
  // no fill-in and are preferred (implied free ones first); they are taken from equations of any length: the
  // work is O(row length) for the objective update (objective-defining rows z = c^T x with a free z). Other
  // columns are tried only when no singleton qualifies, in rows of at most kMaxSubstRow entries, if the fill-in
  // is small: a substitution that keeps the row, or removes it by implied_by_rows, may add at most
  // substitution_fill nonzeros net for a continuous column (csched007/008, neos-4954672-berkel, milo-v12-6-r2-40-1;
  // without the limit for the latter milo kept 236 more rows than before: the longer rows no longer became
  // doubletons), none for an integer column (binaries out of set partitioning rows: chromaticindex512-7 9215
  // columns fewer for 27.6k more nonzeros, the cliques gone). One that keeps the row waits for the first probing
  // pass (defer_fill_), and is not done for a column with a variable bound (has_variable_bound: the flows of
  // fixed-charge networks, which the c-MIR and flow cover separators aggregate through; beasleyC3 and mc11 went
  // from 15-17 s to the 120 s limit, p200x1188c 0.6 -> 5 s). Integer columns qualify only if the row keeps them
  // integral (integer columns, a_k / a_j and b / a_j integral).
  // free_cols, the first rule (T-1369): a continuous column x_j without any bound may have a coefficient below 1e-2 of
  // the row's largest, where an integer column has that one: x - y - k z = 0 with x free and k = 200,000. Why that is
  // exact: x_j has no bound that could be lost, so the row goes and x_j is what the row says, for every value of the
  // others; as with any substitution, all that can go wrong is rounding. The 1e-2 keeps the factors 1 / a_j from
  // magnifying the error that the LP leaves in the other columns. An integer column has none, it is rounded to its
  // integer, so the limit holds for the row's continuous columns alone. What the integer column's coefficient can still do
  // is bring a term a_z z / a_j into x_j's other rows whose last digit is above what these rows may be missed by: hence
  // the term stays below 2^34 (kLargeTerm), at the bounds that z has now, and none is infinite. (Without that, 108 of
  // 36,000 constructed models lost their answer to the node limit; none was wrong.) The limit 1e6 on the coefficients
  // themselves is a choice, the range that sparsify allows a row too (kMaxSparsifyRange). A column with a bound, its own or a
  // derived one, is left as it is without the switch: such columns went into many rows of pg, 22433 and gasprod2-2, and
  // the summed work was 1.26 times that without the rule.
  long long substitute_equations() {
    const bool free_pivots = (opt_.free_cols & 1) != 0;
    long long ch = 0;
    std::vector<Entry> r, terms;
    if (row_act_.size() != static_cast<size_t>(m_)) row_act_.assign(m_, RowAct{});
    if (++row_act_stamp_ == std::numeric_limits<int>::max()) {
      row_act_.assign(m_, RowAct{});
      row_act_stamp_ = 0;
    }
    index_open();
    for (Index i = 0; i < m_ && status_ == PresolveStatus::Reduced; ++i) {
      if (!row_alive_[i] || rlb_[i] != rub_[i] || row_size_[i] < 2) continue;
      if (loop_halted(2)) break;
      double b = rlb_[i];
      if (!(std::abs(b) < kBig)) continue;
      live_row(i, r);
      if (!keep_col_.empty() && std::any_of(r.begin(), r.end(), [&](const Entry& e) { return keep_col_[e.idx] != 0; })) {
        continue;  // PresolveOptions::keep_cols
      }
      double amax = 0.0, amin = kInf, minact = 0.0, maxact = 0.0;
      int nmin_inf = 0, nmax_inf = 0;
      bool all_int = true, any_single = false;
      double amax_cont = 0.0, int_term = 0.0;  // free_cols: the largest continuous coefficient, the largest integer term
      for (const Entry& e : r) {
        const Index j = e.idx;
        amax = std::max(amax, std::abs(e.val));
        amin = std::min(amin, std::abs(e.val));
        if (free_pivots && !is_int_[j]) amax_cont = std::max(amax_cont, std::abs(e.val));
        if (free_pivots && is_int_[j]) {
          int_term = std::max(int_term, std::abs(e.val) * std::max(std::abs(lb_[j]), std::abs(ub_[j])));
        }
        all_int = all_int && is_int_[j];
        any_single = any_single || col_size_[j] == 1;
        const double bl = e.val > 0 ? lb_[j] : ub_[j], bh = e.val > 0 ? ub_[j] : lb_[j];
        if (small_bound(bl)) minact += e.val * bl; else ++nmin_inf;
        if (small_bound(bh)) maxact += e.val * bh; else ++nmax_inf;
      }
      // Integer pivots must divide every coefficient and b, hence have the smallest magnitude.
      bool int_ok = all_int && integral(b / amin);
      for (size_t t = 0; t < r.size() && int_ok; ++t) int_ok = integral(r[t].val / amin);
      int best = -1;
      long long best_score = 0;
      bool best_lo = false, best_hi = false;  // whether the rows imply lb_j / ub_j
      bool best_by_rows = false;              // ... both, with the column's other rows
      const bool long_row = row_size_[i] > kMaxSubstRow;
      if (long_row && !any_single) continue;
      // Pass 0: column singletons; pass 1 (none qualified; short rows only): the other columns.
      for (int pass = long_row ? 0 : (any_single ? 0 : 1); pass < (long_row ? 1 : 2) && best < 0; ++pass) {
        for (size_t t = 0; t < r.size(); ++t) {
          const Index j = r[t].idx;
          const double a = r[t].val;
          const bool single = col_size_[j] == 1;
          if (single != (pass == 0)) continue;
          if (keep_binaries_ && is_int_[j] && lb_[j] == 0.0 && ub_[j] == 1.0) {
            ++deferred_;
            continue;
          }
          // Continuous pivots need a coefficient within 1e-2 of the largest (stability of the rows they are
          // substituted into), except implied free singletons (checked below): their substitution only moves
          // their cost to the others and drops the row (blp-ic98's objective row: z with 1 vs 1973).
          const bool small = !is_int_[j] && std::abs(a) < 1e-2 * amax;
          // ... and except a column without bounds beside an integer column's large coefficient (free_cols, above).
          const bool by_free = free_pivots && small && !single && lb_[j] == -kInf && ub_[j] == kInf &&
                               std::abs(a) >= 1e-2 * amax_cont && std::abs(a) * kMaxFreePivotRange >= amax &&
                               int_term < kLargeTerm * std::abs(a);
          if (is_int_[j] ? !(int_ok && std::abs(a) == amin) : (small && !single && !by_free)) continue;
          if (!single && col_size_[j] > kMaxSubstCol) continue;
          if (static_cast<long long>(r.size() - 1) * (col_size_[j] - 1) > kMaxSubstFill) continue;
          if (!single && !pivot_ok(j, a, i)) {  // threshold pivoting (agg_pivot); a singleton has no other row
            ++stats_.pivot_skips;
            continue;
          }
          // Implied bounds of x_j from the row: a x_j = b - (activity of the others).
          const double bl = a > 0 ? lb_[j] : ub_[j], bh = a > 0 ? ub_[j] : lb_[j];
          const bool rmin_ok = nmin_inf - (small_bound(bl) ? 0 : 1) == 0;
          const bool rmax_ok = nmax_inf - (small_bound(bh) ? 0 : 1) == 0;
          const double rmin = minact - (small_bound(bl) ? a * bl : 0.0);
          const double rmax = maxact - (small_bound(bh) ? a * bh : 0.0);
          // a > 0: x_j >= (b - rmax) / a, x_j <= (b - rmin) / a; a < 0: the other way round.
          double ilo = -kInf, ihi = kInf;
          if (a > 0 ? rmax_ok : rmin_ok) ilo = (b - (a > 0 ? rmax : rmin)) / a;
          if (a > 0 ? rmin_ok : rmax_ok) ihi = (b - (a > 0 ? rmin : rmax)) / a;
          if (is_int_[j]) {
            ilo = std::ceil(ilo - 1e-6);
            ihi = std::floor(ihi + 1e-6);
          }
          bool lo = !std::isfinite(lb_[j]) || ilo >= lb_[j] - implied_tol(j, lb_[j]);
          bool hi = !std::isfinite(ub_[j]) || ihi <= ub_[j] + implied_tol(j, ub_[j]);
          if (small && !(lo && hi)) continue;
          // The bounds the row does not imply may be implied by the column's other rows.
          bool by_rows = false;
          if (!single && !(lo && hi) && opt_.substitution_implied) {
            implied_by_rows(j, i, a, lo, hi);
            by_rows = lo && hi;
          }
          // Net change of nonzeros (limits above).
          const long long score =
              single ? (lo && hi ? -static_cast<long long>(row_size_[i]) : -1)
                     : new_entries(j, i, r) - col_size_[j] - (lo && hi ? row_size_[i] - 1 : 0);
          const bool limited = !(lo && hi) || by_rows;
          // MILP_SUBST_INT_FILL = k (default 0; trial): net nonzeros an integer column's substitution may add.
          static const long long int_fill = [] { const char* v = std::getenv("MILP_SUBST_INT_FILL"); return v ? std::atoll(v) : 0LL; }();
          if (limited && score > (is_int_[j] ? int_fill : opt_.substitution_fill)) continue;
          if (!(lo && hi) && !single && !is_int_[j] && cost_[j] != 0.0 && !opt_.substitution_bounded) continue;
          if (!(lo && hi) && score > 0 && (defer_fill_ || has_variable_bound(j))) {
            deferred_ += defer_fill_;
            continue;
          }
          if (best < 0 || score < best_score) {
            best = static_cast<int>(t), best_score = score, best_lo = lo, best_hi = hi, best_by_rows = by_rows;
          }
        }
      }
      if (best < 0) continue;
      const Index j = r[best].idx;
      const double a = r[best].val;
      terms.clear();
      for (const Entry& e : r) {
        if (e.idx != j) terms.push_back(e);
      }
      // Magnitudes: the other columns may be shifted to a bound (b is then the row's new side; the implied bounds
      // found above hold in either form), or the substitution skipped.
      if (!keep_magnitude(j, b, a, terms, i)) continue;
      if (!is_int_[j] && std::abs(a) < 1e-2 * amax && col_size_[j] > 1) {  // only free_cols takes one of these
        ++stats_.free_pivots;
        g_free_pivots.fetch_add(1, std::memory_order_relaxed);
      }
      // The side nearest the equation's exact side, which f times goes into x_j's other rows and postsolve reads
      // (side_exact; T-0385). An integer x_j keeps b / a integral.
      if (!is_int_[j]) exact_equation(i, b);
      stats_.subst_implied += best_by_rows;
      stats_.subst_fill += !(best_lo && best_hi) && best_score > 0;
      if (log_.verbosity() >= 4) {
        log_.log(4, "  substitute col %d from row %d (size %d, implied %d%d)\n", j, i, col_size_[j], best_lo, best_hi);
      }
      // The other columns keep the row: their activity is b - a x_j for x_j in [lb_j, ub_j].
      const double side_ub = std::isfinite(ub_[j]) && !best_hi ? b - a * ub_[j] : (a > 0 ? -kInf : kInf);
      const double side_lb = std::isfinite(lb_[j]) && !best_lo ? b - a * lb_[j] : (a > 0 ? kInf : -kInf);
      for (const Entry& x : cols_[j]) row_act_[x.idx].stamp = -1;  // the rows that change (row i among them)
      count_substitute(j, terms);
      substitute(j, b, a, terms, i);
      carry_round(i, std::max(std::isfinite(side_lb) ? std::abs(side_lb) : 0.0, std::isfinite(side_ub) ? std::abs(side_ub) : 0.0));
      // The new sides' rounding (elb_ / eub_): that of b - a x_j (exact), and the equation's, its lower side's
      // (elb_) for the new lower side, its upper side's (eub_) for the new upper one.
      const double e_ub = std::isfinite(side_ub) ? step_err(b, a, ub_[j], side_ub, stats_.record_equation) : 0.0;
      const double e_lb = std::isfinite(side_lb) ? step_err(b, a, lb_[j], side_lb, stats_.record_equation) : 0.0;
      const double eql = elb_[i], equ = eub_[i];
      elb_[i] = eql + (a > 0 ? e_ub : e_lb);
      eub_[i] = equ + (a > 0 ? e_lb : e_ub);
      rlb_[i] = a > 0 ? side_ub : side_lb;
      rub_[i] = a > 0 ? side_lb : side_ub;
      if (verr_) {  // x_j's bounds in the sides are rounded as a fixed column's value is
        const double d_ub = std::isfinite(side_ub) ? -a * bound_err(j, false, ub_[j]) : 0.0;
        const double d_lb = std::isfinite(side_lb) ? -a * bound_err(j, true, lb_[j]) : 0.0;
        side_value_err(i, a > 0 ? d_ub : d_lb, a > 0 ? d_lb : d_ub);
      }
      if (!std::isfinite(rlb_[i]) && !std::isfinite(rub_[i])) remove_row(i);
      ++stats_.substitutions;
      ++ch;
      if (!dbg_x_.empty()) {
        debug_check(("the substitution of col " + std::to_string(j) + " from row " + std::to_string(i)).c_str());
      }
    }
    index_close();
    return ch;
  }

  // Sparsification (Achterberg et al. 2020, two-row nonzero cancellation; HiGHS HPresolve::sparsify): an equation e
  // of at most kMaxSparsifyRow entries is added to a row r that shares columns with it, r += lambda e, when lambda
  // cancels more entries of r than the columns of e missing in r add. The candidates are the rows of e's shortest
  // column (of at least two rows), as in HiGHS: the rows of e's ceil(len / 2) shortest columns (every row that can
  // gain) found more combinations, but they coupled rows probing relies on (neos-3216931-puriri: 12.3% -> 1.0% of
  // the root gap closed by the presolved LP; mzzv11 35.8% -> 33.1%). lambda is the ratio -a_rk / a_ek shared by the
  // most entries (ties: the smallest |lambda|), at most kMaxSparsifyScale in magnitude; r's coefficient range may not
  // grow beyond kMaxSparsifyRange, and a row of integer columns with integral coefficients stays one (GCD
  // tightening, knapsack cuts). Clique structure is kept: all-binary set partitioning equations are not used, and set
  // packing / covering / partitioning rows (binaries, equal |a|) are not changed (puriri: x1 + .. + x5 - y + z = 1
  // would turn x1 + .. + x5 <= 1 into y - z <= 0, and probing then closes 1.7% of the root gap instead of 12.3%).
  // Shortest equations first. Rows only: the feasible set is the same, no postsolve (duals come from the original
  // problem, solver/duals.cpp). Cancelled entries are those within 1e-13 relative of zero (round-off) and are dropped.
  // Only the row storage changes during the pass: the candidates come from the column storage as it was at the start
  // (an entry may stand for a row that has lost the column; rows that gained it are missed), rebuilt at the end.
  long long sparsify() {
    Timer timer;
    std::vector<Index> src;
    long long nnz = 0;
    for (Index i = 0; i < m_; ++i) {
      if (!row_alive_[i]) continue;
      nnz += row_size_[i];
      if (rlb_[i] == rub_[i] && row_size_[i] >= 2 && row_size_[i] <= kMaxSparsifyRow) src.push_back(i);
    }
    std::stable_sort(src.begin(), src.end(), [&](Index a, Index b) { return row_size_[a] < row_size_[b]; });
    const long long limit = 20 * nnz + 1000000;
    long long work = 0, combos = 0, removed = 0, protected_eqs = 0;
    long long scaled = 0;  // combined rows divided (sparsify_tol)
    long long parallel_refused = 0, parallel_other = 0;  // sparsify_parallel (PresolveStats)
    // Continuous columns with a variable bound: in an inequality with integer columns whose continuous coefficients
    // all have one sign and the integer ones the other (x <= u y; sum of flows <= 7 y1 + 31 y2 + 255 y3). Equations
    // with such a column are not used (sparsify_protect): the cut separators aggregate through these columns
    // (c-MIR paths over flow balances, flow covers), and combined rows hide them (sp150x300d: root bound 69 -> 65,
    // aggregated covers 50 -> 34, MIR 76 -> 40; n5-3: the arc capacity rows lost their flows to z = sum of flows).
    std::vector<char> vb;
    if (opt_.sparsify_protect) {
      vb.assign(n_, 0);
      for (Index i = 0; i < m_; ++i) {
        if (!row_alive_[i] || rlb_[i] == rub_[i] || row_size_[i] < 2) continue;
        int cs = 0, is = 0;
        bool ok = true;
        for (const Entry& x : rows_[i]) {
          int& sg = is_int_[x.idx] ? is : cs;
          const int v = x.val > 0 ? 1 : -1;
          if (sg == 0) sg = v;
          ok = ok && sg == v;
        }
        if (!ok || cs == 0 || is == 0 || cs == is) continue;
        for (const Entry& x : rows_[i]) {
          if (!is_int_[x.idx]) vb[x.idx] = 1;
        }
      }
    }
    std::vector<Index> emark(n_, -1), epos(n_, 0), seen(m_, -1);
    std::vector<Entry> er;
    std::vector<double> rv, nv, nres;
    std::vector<char> shared;
    std::vector<std::pair<double, Index>> ratios;
    // r += lambda e if that pays (e: er, right-hand side b; emark / epos: its columns).
    auto combine = [&](Index e, double& b, Index r) {
      const Index len = static_cast<Index>(er.size());
      std::vector<Entry>& row = rows_[r];
      work += static_cast<long long>(row.size()) + len;
      // r's entries in the columns of e (rv), its integrality, clique form and coefficient range (all entries; the
      // others).
      rv.assign(len, 0.0);
      shared.assign(len, 0);
      Index nshared = 0;
      bool r_int = true, r_clique = true;
      double omin = kInf, omax = 0.0, kmin = kInf, kmax = 0.0;
      for (const Entry& x : row) {
        const double a = std::abs(x.val);
        omin = std::min(omin, a);
        omax = std::max(omax, a);
        r_int = r_int && is_int_[x.idx] && x.val == std::round(x.val);
        r_clique = r_clique && is_int_[x.idx] && lb_[x.idx] == 0.0 && ub_[x.idx] == 1.0 && a == std::abs(row[0].val);
        if (emark[x.idx] == e) {
          rv[epos[x.idx]] = x.val;
          shared[epos[x.idx]] = 1;
          ++nshared;
        } else {
          kmin = std::min(kmin, a);
          kmax = std::max(kmax, a);
        }
      }
      const Index misses = len - nshared;
      if (nshared < 2 || nshared <= misses || r_clique) return;
      ratios.clear();
      for (Index t = 0; t < len; ++t) {
        if (shared[t]) ratios.push_back({-rv[t] / er[t].val, t});
      }
      std::sort(ratios.begin(), ratios.end());
      double lambda = 0.0;
      Index best = 0;
      for (size_t s = 0; s < ratios.size();) {
        size_t u = s + 1;
        while (u < ratios.size() && ratios[u].first - ratios[s].first <= 1e-13 * std::abs(ratios[s].first)) ++u;
        double lam = ratios[s].first;
        if (std::abs(lam - std::round(lam)) <= 1e-13 * std::abs(lam)) lam = std::round(lam);
        const Index cnt = static_cast<Index>(u - s);
        if (std::abs(lam) <= kMaxSparsifyScale && (!r_int || lam == std::round(lam)) &&
            (cnt > best || (cnt == best && std::abs(lam) < std::abs(lambda)))) {
          lambda = lam;
          best = cnt;
        }
        s = u;
      }
      if (best <= misses) return;
      // The combined row: cancellations, integrality, coefficient range.
      nv.assign(len, 0.0);
      nres.assign(len, 0.0);
      Index cancel = 0;
      bool ok = true;
      double nmin = kmin, nmax = kmax;
      double left = 0.0;  // the dropped terms' move of the row (carry_)
      for (Index t = 0; t < len && ok; ++t) {
        const double ae = lambda * er[t].val;
        const double v0 = rv[t] + ae;
        double v = v0;
        // A combined coefficient within 1e-13 of the two it came from (lambda shared by ratios within 1e-13, or
        // rounded to an integer) is dropped only if it is round-off or at most kDropTol times its column's range;
        // else the combination is not made. Dropped at any range, -5e-5 next to 1e9 (sparsify5 without parallel
        // columns: x up to 3e4) moved the row by 1.5 and cut off the optimum (0 against -1; default settings, since
        // v0.6.0; T-0123).
        if (std::abs(v) <= 1e-13 * std::max(std::abs(rv[t]), std::abs(ae))) {
          const double d = dropped_term(v, std::max(std::abs(rv[t]), std::abs(ae)), er[t].idx);
          if (d > kDropTol) {
            ok = false;
            break;
          }
          left += d;
          v = 0.0;
        }
        if (r_int && v != 0.0) {
          const Index c = er[t].idx;
          ok = is_int_[c] && integral(v, std::max(std::abs(lb_[c]), std::abs(ub_[c]))) && std::abs(v) <= 1e9;
          v = std::round(v);
        }
        if (v == 0.0) {
          cancel += shared[t];
        } else {
          nmin = std::min(nmin, std::abs(v));
          nmax = std::max(nmax, std::abs(v));
        }
        nv[t] = v;
        // What the stored coefficient leaves out of rv + lambda a_e (exact residuals; v0 - v is 0, v0 or v0's
        // distance from an integer).
        nres[t] = (v0 - v) + (sum_err(rv[t], ae, v0) + prod_res(lambda, er[t].val));
      }
      if (!ok || cancel <= misses) return;
      if (nmax > kMaxSparsifyRange * nmin && nmax * omin > omax * nmin) return;
      if (opt_.sparsify_parallel) {
        // r and e near-parallel (sparsify_parallel; T-0540): with no column of r outside e and none of e outside r,
        // a new row whose every coefficient is cancelled to within 1e-9 of its terms is the round-off of the two
        // rows, and its side the round-off of theirs; the LP's row scaling makes that the whole row (#9856:
        // 7.38e-11 x >= 2.98e-8 read as x >= 403.6). Not made. With columns of r outside e it is counted only.
        bool near = true, kept = false;
        for (Index t = 0; t < len && near; ++t) {
          if (nv[t] == 0.0) continue;
          kept = true;
          near = std::abs(nv[t]) <= 1e-9 * std::max(std::abs(rv[t]), std::abs(lambda * er[t].val));
        }
        if (near && misses == 0 && kmax == 0.0) {
          ++parallel_refused;
          if (log_.verbosity() >= 4) {
            log_.log(4, "  sparsify: row %d += %.12g row %d not made: the new row only round-off (%d kept)\n", r,
                     lambda, e, static_cast<int>(kept));
          }
          return;
        }
        parallel_other += near && kept;
      }
      // e's side times lambda goes into r (side_exact; T-0385): the side nearest e's exact side first. An integral
      // r reads lambda b at an integer.
      if (!r_int) exact_equation(e, b);
      double db = lambda * b;
      if (r_int) {
        if (!integral(db)) return;
        db = std::round(db);
      }
      if (log_.verbosity() >= 4) {
        log_.log(4, "  sparsify: row %d += %.12g row %d (%d cancelled, %d new)\n", r, lambda, e, cancel, misses);
      }
      Index added = 0;
      for (Entry& x : row) {
        if (emark[x.idx] == e) x.val = nv[epos[x.idx]];
        if (x.val == 0.0) --col_size_[x.idx];
      }
      row.erase(std::remove_if(row.begin(), row.end(), [](const Entry& x) { return x.val == 0.0; }), row.end());
      for (Index t = 0; t < len; ++t) {
        if (shared[t] || nv[t] == 0.0) continue;
        row.push_back({er[t].idx, nv[t]});
        ++col_size_[er[t].idx];
        ++added;
      }
      row_size_[r] = static_cast<Index>(row.size());
      row_untrusted(r);  // agg_round_exact: the new coefficients' rounding is not shown exact
      carry_round(r, db);
      // Exactly lambda times e's exact side (in [b + elb_[e], b + eub_[e]]; the lower side its least, the upper its
      // most): db, its distance from fl(lambda b), the product's and e's rounding; and the coefficients' residuals.
      // side_record: lambda b named, since fused into the difference it leaves the product's rounding there already.
      double dbe = ((lambda * b) - db) + prod_res(lambda, b);
      if (opt_.side_record & 1) {
        const double lb = lambda * b;
        const double v = (lb - db) + prod_res(lambda, b);
        stats_.record_sparsify += v != dbe;
        dbe = v;
      }
      charges_retake(e);
      side_move(r, db, dbe + lambda * (lambda > 0 ? elb_[e] : eub_[e]), db,
                dbe + lambda * (lambda > 0 ? eub_[e] : elb_[e]));
      charges_add(r, lambda, e);
      for (Index t = 0; t < len; ++t) side_drop(r, nres[t], er[t].idx);
      carry_[r] += std::abs(lambda) * row_tol(e) + left;  // a point within e's tolerance (T-0116), dropped terms
      ftol_[r] += std::abs(lambda) * (opt_.feas_tol + ftol_[e]);
      if (mround_) mtol_[r] += std::abs(lambda) * (opt_.feas_tol + mtol_[e]);
      if (std::isfinite(rlb_[r])) rlb_[r] += db;
      if (std::isfinite(rub_[r])) rub_[r] += db;
      if (opt_.sparsify_tol && !r_int && std::abs(lambda) > 1.0) {
        // The new row divided by 2^k >= 1 + |lambda| (exact; PresolveOptions::sparsify_tol): a point within feas_tol
        // of r and e misses it by at most (1 + |lambda|) feas_tol / 2^k, and the new coefficients' rounding at the
        // point shrinks with it; what the rows carried too (row_tol(r) / 2^k).
        int k = 0;
        const double f = std::frexp(1.0 + std::abs(lambda), &k);
        if (f == 0.5) --k;  // 1 + |lambda| a power of two itself
        const double tol = row_tol(r);
        const double rnd = std::ldexp(std::max(0.0, carry_[r] - ftol_[r]), -k);  // the rounding scales with the row
        const double mrnd = mround_ ? std::ldexp(std::max(0.0, carry_[r] - mtol_[r]), -k) : 0.0;
        for (Entry& x : row) x.val = std::ldexp(x.val, -k);
        if (std::isfinite(rlb_[r])) rlb_[r] = std::ldexp(rlb_[r], -k);
        if (std::isfinite(rub_[r])) rub_[r] = std::ldexp(rub_[r], -k);
        carry_[r] = std::max(0.0, std::ldexp(tol, -k) - opt_.feas_tol);
        ftol_[r] = std::max(0.0, carry_[r] - rnd);
        if (mround_) mtol_[r] = std::max(0.0, carry_[r] - mrnd);
        elb_[r] = std::ldexp(elb_[r], -k);
        eub_[r] = std::ldexp(eub_[r], -k);
        charges_scale(r, std::ldexp(1.0, -k));
        ++scaled;
      }
      ++combos;
      removed += cancel - added;
    };
    for (const Index e : src) {
      if (work >= limit || interrupted()) break;
      if (!row_alive_[e] || rlb_[e] != rub_[e]) continue;
      double b = rlb_[e];  // exact_equation may move it at the first combination
      if (!small_bound(b)) continue;
      live_row(e, er);
      const Index len = static_cast<Index>(er.size());
      if (len < 2 || len > kMaxSparsifyRow) continue;
      bool part = b == er[0].val;
      for (const Entry& x : er) {
        part = part && x.val == er[0].val && is_int_[x.idx] && lb_[x.idx] == 0.0 && ub_[x.idx] == 1.0;
      }
      if (part) continue;
      if (!vb.empty() && std::any_of(er.begin(), er.end(), [&](const Entry& x) { return vb[x.idx] != 0; })) {
        ++protected_eqs;
        continue;
      }
      Index c = -1;
      for (Index t = 0; t < len; ++t) {
        const Index j = er[t].idx;
        emark[j] = e;
        epos[j] = t;
        if (col_size_[j] >= 2 && (c < 0 || col_size_[j] < col_size_[c])) c = j;
      }
      work += len;
      if (c < 0) continue;
      for (const Entry& ce : cols_[c]) {
        if (work >= limit) break;
        const Index r = ce.idx;
        if (r == e || !row_alive_[r] || seen[r] == e) continue;
        seen[r] = e;
        combine(e, b, r);
      }
    }
    if (combos > 0) {
      for (Index j = 0; j < n_; ++j) cols_[j].clear();
      for (Index i = 0; i < m_; ++i) {
        if (!row_alive_[i]) continue;
        for (const Entry& x : rows_[i]) cols_[x.idx].push_back({i, x.val});
      }
      for (Index j = 0; j < n_; ++j) {
        if (col_alive_[j]) col_size_[j] = static_cast<Index>(cols_[j].size());
      }
    }
    ++stats_.sparsify_runs;
    stats_.sparsify_rows += combos;
    stats_.sparsify_removed += removed;
    stats_.sparsify_protected += protected_eqs;
    stats_.sparsify_scaled += scaled;
    stats_.sparsify_parallel += parallel_refused;
    if (parallel_refused > 0) g_sparsify_parallel.fetch_add(parallel_refused, std::memory_order_relaxed);
    stats_.sparsify_parallel_other += parallel_other;
    log_.log(3, "Presolve sparsify: %lld rows combined, %lld nonzeros removed, %zu equations (%lld skipped for "
             "variable-bound columns), work %lld / %lld, %.3fs\n", combos, removed, src.size(), protected_eqs, work, limit,
             timer.elapsed());
    if (opt_.sparsify_tol) log_.log(3, "Presolve sparsify: %lld combined rows divided (MILP_SPARSIFY_TOL)\n", scaled);
    if (opt_.sparsify_parallel) {
      log_.log(3, "Presolve sparsify: %lld combinations not made, the new row only round-off; %lld made with every "
               "coefficient kept in e's columns cancelled to within 1e-9 (MILP_SPARSIFY_PARALLEL)\n", parallel_refused,
               parallel_other);
    }
    return combos;
  }

  // PresolveOptions::parity_fix (parity_fix.hpp; T-0737): once, on the input's own rows and bounds (in_). The fixed
  // columns leave in the first round's column_pass, with their postsolve steps.
  void parity_fixings() {
    ParityFixOptions po;
    po.stop = [this] { return halted(); };
    po.broken = parity_fix_broken();
    const ParityFixResult r = parity_fix(in_, po);
    parity_fix_count(r);
    work::add(r.work);
    for (const auto& [j, v] : r.fixed) tighten(j, v, v, 0.0);
    stats_.parity_fixed = static_cast<long long>(r.fixed.size());
    debug_check("parity fixings");
    log_.log(r.fixed.empty() ? 3 : 2, "Presolve parity: %d equations over %d binaries, %zu components, %zu binaries fixed "
             "(MILP_PARITY_FIX; %s; work %lld, %.1f us)\n", r.rows, r.binaries, r.components.size(), r.fixed.size(),
             parity_reject_name(r.reject), r.work, 1e6 * (r.scan_time + r.action_time));
    for (size_t c = 0; c < r.components.size(); ++c) {
      const ParityComponent& k = r.components[c];
      log_.log(k.outcome == ParityOutcome::Fixed ? 2 : 3, "Presolve parity: component %zu: %d equations, %d binaries, "
               "rank %d: %s\n", c + 1, k.rows, k.binaries, k.rank, parity_outcome_name(k.outcome));
    }
  }

  // PresolveOptions::near_rows (near_rows.hpp; T-1417): once, on the input's own rows and bounds (in_).
  void near_row_bounds() {
    Timer timer;
    NearRowsOptions no;
    no.feas_tol = opt_.feas_tol;
    no.stop = [this] { return halted(); };
    // The model and this presolve's copies of it hold about two and a half times what the step takes.
    no.max_bytes = opt_.mem_limit_mb * (1LL << 20) / 4;
    const NearRowsResult r = near_rows(in_, no);
    for (const NearRowBound& b : r.found) {
      if (status_ == PresolveStatus::Reduced) tighten(b.col, b.lb, b.ub, 0.0);
    }
    stats_.near_groups = r.groups;
    stats_.near_bounds = static_cast<long long>(r.found.size());
    stats_.near_fixed = r.fixed;
    debug_check("rows that differ in one column");
    if (r.found.empty()) {
      log_.log(3, "Presolve near rows: %lld groups of rows that differ in one column, no new bound (MILP_NEAR_ROWS; %s; "
               "work %lld, %.3fs)\n", r.groups, near_rows_name(r.outcome), r.work, timer.elapsed());
      return;
    }
    log_.log(1, "Presolve near rows: %lld groups of rows that differ in one column, %lld integer columns with a new bound, "
             "%lld fixed%s (MILP_NEAR_ROWS; %s; least excess %.3g, %.3g of a unit of the column; work %lld, %.3fs)\n",
             r.groups, stats_.near_bounds, r.fixed, r.infeasible ? ", one empty" : "", near_rows_name(r.outcome), r.excess,
             r.excess_col, r.work, timer.elapsed());
  }

  // Propagation over one-of groups with shaving of integer cost columns (group_prop.hpp); applies the bounds.
  long long group_prop() {
    MipProblem q;
    std::vector<Index> cols;
    assemble(q, cols);
    GroupPropOptions go;
    std::vector<double> carry;  // group_tol: the rows' carried allowances, in q's row order (assemble's)
    if (opt_.group_tol) {
      go.row_tol = true;
      for (Index i = 0; i < m_; ++i) {
        if (row_alive_[i]) carry.push_back(carry_[i]);
      }
      go.carry = &carry;
    }
    const GroupPropResult gr = group_propagate(q, go);
    if (gr.groups == 0) {
      stats_.group_runs = 99;  // no groups: no further run
      return 0;
    }
    if (gr.infeasible) {
      status_ = PresolveStatus::Infeasible;
      log_.log(3, "Presolve: one-of group propagation proved infeasibility\n");
      return 0;
    }
    long long ch = 0;
    for (size_t t = 0; t < cols.size() && status_ == PresolveStatus::Reduced; ++t) {
      const Index j = cols[t];
      if (gr.lb[t] <= lb_[j] && gr.ub[t] >= ub_[j]) continue;
      ch += tighten(j, gr.lb[t], gr.ub[t], 0.0);
    }
    stats_.group_fixed += gr.fixed;
    stats_.group_bounds += gr.tightened;
    stats_.group_shaved += gr.shaved;
    stats_.group_tol_kept += gr.row_tol_kept;
    log_.log(3, "Presolve one-of groups: %d groups, %d members fixed, %d bounds, %d shaving steps (%d probes), work "
             "%lld\n", gr.groups, gr.fixed, gr.tightened, gr.shaved, gr.shave_probes, gr.work);
    return ch;
  }

  // The literal pairs known to be in conflict, those of probing and of vi_propagation(), in the columns of an assembled
  // problem (cols: assemble()'s). A merged parallel column stands for a sum and is left out.
  std::vector<std::pair<Index, Index>> live_conflicts(const std::vector<Index>& cols) const {
    std::vector<std::pair<Index, Index>> out;
    if (vi_lits_.empty() && probe_lits_.empty()) return out;
    std::vector<Index> inv(n_, -1);
    for (size_t t = 0; t < cols.size(); ++t) inv[cols[t]] = static_cast<Index>(t);
    for (const auto* lits : {&probe_lits_, &vi_lits_}) {
      for (const auto& [a, b] : *lits) {
        const Index u = inv[a >> 1], v = inv[b >> 1];
        if (u >= 0 && v >= 0 && !merged_[a >> 1] && !merged_[b >> 1]) out.push_back({2 * u + (a & 1), 2 * v + (b & 1)});
      }
    }
    return out;
  }
  // carry_ of the live rows, in the row order of an assembled problem.
  std::vector<double> live_carry() const {
    std::vector<double> out;
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) out.push_back(carry_[i]);
    }
    return out;
  }

  // PresolveOptions::vi_agg (vi_agg.hpp; T-0967): the variable bounds of a column over a clique become one row. Every
  // replaced side follows from the merged row and the column's bound alone, so the merges do not lean on one another.
  long long vi_aggregation() {
    ++stats_.vi_agg_runs;
    MipProblem q;
    std::vector<Index> cols, rows;
    assemble(q, cols);
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) rows.push_back(i);
    }
    const std::vector<double> carry = live_carry();
    const std::vector<std::pair<Index, Index>> conflicts = live_conflicts(cols);
    ViCounts c;
    for (int level = 1; level <= std::min(opt_.vi_agg, 2); ++level) {
      ViAggOptions vo;
      vo.conflicts = &conflicts;
      vo.carry = &carry;
      vo.binary_targets = level == 2;  // rows of two binaries: none of the first level's
      const ViAggResult r = find_vi_merges(q, vo);
      work::add(r.work);
      for (const ViMerge& g : r.merges) apply_vi_merge(g, cols, rows);
      const long long merged = static_cast<long long>(r.merges.size());
      (level == 2 ? c.merged_binary : c.merged) += merged;
      (level == 2 ? c.rows_binary : c.rows) += r.gone - merged;
      log_.log(3, "Presolve variable bounds%s: %d rows, %d column sides with two or more, %lld cliques: %lld sides of rows "
               "merged into %lld rows, %lld rows fewer, the largest of %d, work %lld%s\n",
               level == 2 ? " of binaries" : "", r.bound_rows, r.sides, r.cliques, r.replaced, merged, r.gone - merged,
               r.largest, r.work, r.stopped ? " (the limit)" : "");
    }
    vi_count(c);
    return c.merged + c.merged_binary;
  }

  // PresolveOptions::vi_binary_early (T-1046): the binary targets of vi_aggregation() alone, with the scan priced
  // (ViAggOptions::row_worth). The rows are merged only once their net saving is known to be worth it.
  long long vi_early_merge() {
    MipProblem q;
    std::vector<Index> cols, rows;
    assemble(q, cols);
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) rows.push_back(i);
    }
    const std::vector<double> carry = live_carry();
    const std::vector<std::pair<Index, Index>> conflicts = live_conflicts(cols);
    ViAggOptions vo;
    vo.conflicts = &conflicts;
    vo.carry = &carry;
    vo.binary_targets = true;
    vo.grow = true;  // a model whose conflicts are all rows of two has no longer clique in the table
    vo.row_worth = kViEarlyRowWorth;
    vo.work_limit = kViEarlyWorkCap;
    const ViAggResult r = find_vi_merges(q, vo);
    ViCounts c;
    c.early_runs = 1;
    c.early_scans = r.best_rows > 0 && !r.too_dear;
    c.early_merged = static_cast<long long>(r.merges.size());
    c.early_empty = c.early_scans > 0 && r.merges.empty();
    c.early_rows = r.gone - c.early_merged;
    c.early_entries = r.entries;
    c.early_rejected = r.adding + r.unpaid;
    c.early_work = r.work;
    for (const ViMerge& g : r.merges) {
      apply_vi_merge(g, cols, rows);
      c.early_work += static_cast<long long>(g.rows.size() + g.terms.size());
    }
    work::add(c.early_work);
    vi_count(c);
    log_.log(2, "Presolve early binary bounds: %d rows and %d entries, %d rows of two binaries, %d column sides with two or "
             "more, at best %d rows fewer; %s, %lld cliques: %lld rows merged into %lld, %lld rows and %lld entries fewer, "
             "the largest of %d; %d merges would add entries, %d not worth the scan; work %lld%s\n", q.num_rows(),
             q.A.nnz(), r.bound_rows, r.sides, r.best_rows, c.early_scans ? "scanned" : "no scan", r.cliques, r.replaced,
             c.early_merged, c.early_rows, c.early_entries, r.largest, r.adding, r.unpaid, c.early_work,
             r.stopped ? " (the limit)" : "");
    return c.early_merged;
  }

  void apply_vi_merge(const ViMerge& g, const std::vector<Index>& cols, const std::vector<Index>& rows) {
    const Index y = cols[g.col];
    Index t = -1;  // the row that takes the merged one: the first without another side
    double allow = 0.0, tol = 0.0, mtol = 0.0, off = 0.0;
    for (const Index k : g.rows) {
      const Index i = rows[k];
      const double a = std::abs(get_coef(i, y)), f = g.scale / a;
      const bool low = (get_coef(i, y) > 0.0) == g.lower;  // the replaced side
      // A point may miss row i by feas_tol and its allowance, f times that in the merged row's units.
      const double more = (f - 1.0) * opt_.feas_tol;
      allow = std::max(allow, f * carry_[i] + more);
      tol = std::max(tol, f * ftol_[i] + more);
      if (mround_) mtol = std::max(mtol, f * mtol_[i] + more);
      off = std::max(off, f * std::abs(low ? elb_[i] : eub_[i]));
      if (t < 0 && !std::isfinite(low ? rub_[i] : rlb_[i])) t = i;
    }
    for (const Index k : g.rows) {
      const Index i = rows[k];
      if (i == t) continue;
      const bool low = (get_coef(i, y) > 0.0) == g.lower;
      if (!std::isfinite(low ? rub_[i] : rlb_[i])) {
        remove_row(i);
        continue;
      }
      (low ? rlb_[i] : rub_[i]) = low ? -kInf : kInf;
      (low ? elb_[i] : eub_[i]) = 0.0;
      charges_clear(i, low);
      row_untrusted(i);
    }
    set_coef(t, y, g.scale);
    for (const auto& [k, v] : g.terms) {
      const Index x = cols[k];
      if (get_coef(t, x) != 0.0) {
        set_coef(t, x, v);
      } else {  // appended without set_coef()'s search of the column
        rows_[t].push_back({x, v});
        cols_[x].push_back({t, v});
        ++row_size_[t];
        ++col_size_[x];
      }
    }
    rlb_[t] = g.lower ? g.side : -kInf;
    rub_[t] = g.lower ? kInf : g.side;
    elb_[t] = g.lower ? -(off + g.round) : 0.0;
    eub_[t] = g.lower ? 0.0 : off + g.round;
    carry_[t] = allow + g.round;
    ftol_[t] = tol;
    if (mround_) mtol_[t] = mtol;
    row_untrusted(t);
    charges_clear(t);
    if (log_.verbosity() >= 4) {
      log_.log(4, "  row %d: col %d over a clique of %zu, for %zu rows (coefficient %g, side %.12g)\n", t, y, g.terms.size(),
               g.rows.size(), g.scale, g.side);
    }
  }

  // PresolveOptions::vi_prop (vi_prop.hpp; T-0967). *pairs: the new conflicts between literals.
  long long vi_propagation(long long* pairs) {
    ++stats_.vi_prop_runs;
    MipProblem q;
    std::vector<Index> cols;
    assemble(q, cols);
    const std::vector<double> carry = live_carry();
    ViPropOptions vo;
    vo.level = opt_.vi_prop;
    vo.carry = &carry;
    vo.obj_lower = opt_.obj_lower;
    vo.obj_upper = opt_.obj_upper;
    std::vector<std::pair<Index, Index>> known;
    if (vo.level >= 3) {
      known = live_conflicts(cols);
      std::sort(known.begin(), known.end());
      vo.known = &known;
    }
    const ViPropResult r = vi_propagate(q, vo);
    work::add(r.work);
    ViCounts c;
    c.fixed = r.fixed, c.bounds = r.tightened, c.by_objective = r.by_objective;
    c.conflicts = static_cast<long long>(r.conflicts.size());
    vi_count(c);
    log_.log(3, "Presolve variable implications: %lld read, %lld row sides raised by them, %lld binaries fixed and %lld "
             "bounds beyond the rows' own (%lld by the objective), %lld conflicts, work %lld%s%s\n", r.vis, r.joint_rows,
             r.fixed, r.tightened, r.by_objective, c.conflicts, r.work, r.stopped ? " (the limit)" : "",
             r.infeasible ? ": infeasible" : "");
    if (r.infeasible) {
      status_ = PresolveStatus::Infeasible;
      return 0;
    }
    if (!r.conflicts.empty()) {
      for (const auto& [a, b] : r.conflicts) {
        const Index u = 2 * cols[a >> 1] + (a & 1), v = 2 * cols[b >> 1] + (b & 1);
        vi_lits_.push_back({std::min(u, v), std::max(u, v)});
      }
      std::sort(vi_lits_.begin(), vi_lits_.end());
      vi_lits_.erase(std::unique(vi_lits_.begin(), vi_lits_.end()), vi_lits_.end());
      *pairs = c.conflicts;
    }
    long long ch = 0;
    for (size_t t = 0; t < cols.size() && status_ == PresolveStatus::Reduced; ++t) {
      const Index j = cols[t];
      if (r.lb[t] <= lb_[j] && r.ub[t] >= ub_[j]) continue;
      ch += tighten(j, r.lb[t], r.ub[t], 0.0);
    }
    return ch;
  }

  void vi_count(const ViCounts& c) {
    vi_add(stats_.vi, c);
    const std::lock_guard<std::mutex> lk(g_vi_mu);
    vi_add(g_vi, c);
  }

  // Probing on the binaries of the current problem; applies fixings, bounds, liftings and equivalences.
  // *useful: fixings + equivalences + liftings.
  long long probing(double effort, long long* useful) {
    MipProblem q;
    std::vector<Index> cols;
    assemble(q, cols);
    long long limit = static_cast<long long>(effort * std::min(5e8, 5e7 + 2000.0 * q.A.nnz()));
    if (stats_.probing_passes <= 1) first_probe_limit_ = limit;
    if (probe_more_) {
      // Twice the work of the pass before (tighter bounds make a pass cost a little more than the last), within
      // what is left of twice the first limit.
      if (stats_.probing_passes > 1) limit = std::min(limit, 2 * last_probe_work_);
      limit = std::max<long long>(1, std::min(limit, 2 * first_probe_limit_ - probe_work_total_));
    } else if (stats_.probing_passes > 1) {
      limit = std::min(limit, last_probe_work_);
    }
    ProbingOptions po;
    po.lift = opt_.probing_lift;
    po.lift_dyadic = opt_.lift_dyadic;
    po.exact_slack = opt_.probe_exact_slack != 0;
    po.exact_slack_lift = opt_.probe_exact_slack != 2;
    po.exact_bounds = opt_.probe_exact_bounds;
    po.carry_bounds = opt_.probe_carry;
    // Default: as many candidates side by side as there are threads, at most 4 (measured at 4 on 4 threads);
    // one thread probes one candidate at a time (a batch on one thread costs more than it finds).
    po.batch = opt_.probing_batch >= 0 ? opt_.probing_batch : opt_.threads >= 2 ? std::min(4, opt_.threads) : 0;
    po.threads = opt_.threads;
    // MILP_PROBE_STOP=1 (trial, off by default): a pass gives up after a shorter stretch without a useful probe,
    // 5% of its work limit in the first pass and 2.5% in the later ones instead of 10% (each counted twice: the
    // order is reversed once). nw04's first pass used 0.66 s for one fixing, and a later pass that finds nothing
    // costs 20% of the pass before it (neos-957323 0.17 s, k1mushroom 0.14 s).
    static const bool probe_stop = [] { const char* v = std::getenv("MILP_PROBE_STOP"); return v && v[0] == '1'; }();
    if (probe_stop) po.idle_frac = stats_.probing_passes > 1 ? 0.025 : 0.05;
    // MILP_PROBE_LIFT_USEFUL=1 (off): in the passes after the first, a probe that gives a row its first lifting
    // of the pass counts as useful for the idle stop, like a fixing or an equivalence. On a model whose probes
    // only lift (roll3000: no fixing, 386 liftings in the first pass) every probe is idle work: the first pass
    // gets through on its large limit, the later ones (limit = the work of the pass before) stop after a fifth
    // and a twentieth of the candidates, and a second presolve of the result lifts 345 rows more. Not in the
    // first pass: there the idle stretch is what sends the probing to the short columns, and ex9 and ex10,
    // which presolve solves outright, came out with 22318 and 41036 rows when liftings reset it.
    static const bool lift_useful = [] { const char* v = std::getenv("MILP_PROBE_LIFT_USEFUL"); return v && v[0] == '1'; }();
    po.lift_useful = lift_useful && stats_.probing_passes > 1;
    // Implications between binaries (conflicting literal pairs), kept over the passes: at most 8 per nonzero
    // (3e6 pairs, ~50 MB with the prober's adjacency lists; mzzv42z: 1.2e6). The previous passes' ones seed the
    // propagation (live, unmerged columns still binary).
    std::vector<std::pair<Index, Index>> seeds;
    if (opt_.probing_implications) {
      po.max_conflicts = std::min<size_t>(3000000, 8 * static_cast<size_t>(q.A.nnz()) + 100000);
      seeds = live_conflicts(cols);
      po.seeds = &seeds;
    }
    // Probing's verdicts allow what the steps carried into each row, like presolve's own (row_tol; q's rows are
    // the live rows in order, assemble()).
    std::vector<double> qtol;
    qtol.reserve(q.num_rows());
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) qtol.push_back(carry_[i]);
    }
    po.row_tol = &qtol;
    // probe_carry_round (T-0522; on since T-0570): a continuous bound allows only the carry's rounding, without its
    // tolerances (ftol_).
    std::vector<double> qround;
    if (opt_.probe_carry && opt_.probe_carry_round) {
      qround.reserve(q.num_rows());
      for (Index i = 0; i < m_; ++i) {
        if (row_alive_[i]) qround.push_back(std::max(0.0, carry_[i] - ftol_[i]));
      }
      po.round_tol = &qround;
    }
    if (opt_.deadline >= 2) po.stop = StepStop::here();
    const ProbingResult pr = probe_binaries(q, limit, po);
    work::add(pr.work);  // matrix entries touched (by the probing threads too: their sum)
    if (opt_.deadline >= 2) work::add(pr.setup);
    if (pr.stopped) stats_.stopped_step = 4;
    // Past the limit the pass gives its fixings and bounds, which cost nothing to take, and of the rest what fits: each
    // equivalence is one whole substitution, the liftings are taken all together or not at all (apply_lifts chooses
    // among them by the model's symmetry).
    const auto late = [&] { return opt_.deadline >= 2 && halted(); };
    stats_.probes += pr.probes;
    stats_.probing_round_acts += pr.round_acts;
    stats_.probing_exact_bounds += pr.exact_bounds;
    if (pr.round_acts > 0) g_probe_carry_round.fetch_add(pr.round_acts, std::memory_order_relaxed);
    last_probe_work_ = pr.work;
    last_probe_limit_ = limit;
    probe_work_total_ += pr.work;
    new_conflicts_ = 0;
    if (!pr.conflicts.empty()) {
      for (const auto& [a, b] : pr.conflicts) {
        const Index u = 2 * cols[a >> 1] + (a & 1), v = 2 * cols[b >> 1] + (b & 1);
        probe_lits_.push_back({std::min(u, v), std::max(u, v)});
        new_conflicts_ += (a & 1) && (b & 1);
      }
      std::sort(probe_lits_.begin(), probe_lits_.end());
      probe_lits_.erase(std::unique(probe_lits_.begin(), probe_lits_.end()), probe_lits_.end());
      stats_.probing_conflicts = static_cast<long long>(probe_lits_.size());
    }
    if (pr.infeasible) {
      status_ = PresolveStatus::Infeasible;
      log_.log(3, "Presolve: probing proved infeasibility\n");
      return 0;
    }
    long long ch = 0;
    for (size_t t = 0; t < cols.size() && status_ == PresolveStatus::Reduced; ++t) {
      const Index j = cols[t];
      if (pr.lb[t] <= lb_[j] && pr.ub[t] >= ub_[j]) continue;
      const int c = tighten(j, pr.lb[t], pr.ub[t], 0.0);
      ch += c;
      if (lb_[j] == ub_[j]) ++stats_.probing_fixed, ++*useful; else stats_.probing_bounds += c;
    }
    if (status_ != PresolveStatus::Reduced) return ch;
    // Liftings before the equivalences (they refer to the rows as probed; a substitution afterwards rewrites the
    // lifted rows like any other).
    const long long lifted = late() ? 0 : apply_lifts(pr, q, cols);
    ch += lifted;
    *useful += lifted;
    // y = v0 + (v1 - v0) x; x may have been replaced by an equivalent binary: rep_of[c] = (column, negated).
    std::unordered_map<Index, std::pair<Index, bool>> rep_of;
    auto find = [&](Index c) {
      bool neg = false;
      for (auto it = rep_of.find(c); it != rep_of.end(); it = rep_of.find(c)) {
        neg = neg != it->second.second;
        c = it->second.first;
      }
      return std::make_pair(c, neg);
    };
    for (const ProbingResult::Equiv& e : pr.equiv) {
      if (late()) break;
      const Index y = cols[e.y];
      const auto [x, neg] = find(cols[e.x]);
      if (y == x || !col_alive_[y] || !col_alive_[x] || lb_[x] != 0.0 || ub_[x] != 1.0) continue;
      // Both values must still be allowed for y (its bounds disappear with it).
      const double tol = is_int_[y] ? 0.0 : 1e-9;
      if (std::min(e.v0, e.v1) < lb_[y] - tol * (1.0 + std::abs(lb_[y])) ||
          std::max(e.v0, e.v1) > ub_[y] + tol * (1.0 + std::abs(ub_[y])))
        continue;
      // A column that takes (nearly) the same value in both probes is not equivalent to x: the difference is
      // round-off (a continuous column within [0.4999999999, 0.5000000002]: "y = 0.5 + 3.4e-11 x" left the
      // coefficient 3.4e-11 in a row, then x in [-29091, 29090] and sides of 2e11; fuzz seed 22, case 1184 of
      // the sparsify models, wrong since v0.10.0 behind the solver's check of the postsolved point).
      if (std::abs(e.v1 - e.v0) <= 1e-7 * std::max({1.0, std::abs(e.v0), std::abs(e.v1)})) continue;
      const double d = e.v1 - e.v0, c0 = neg ? e.v0 + d : e.v0, c1 = neg ? -d : d;  // y = c0 + c1 x
      if (log_.verbosity() >= 4) log_.log(4, "  probing: col %d = %.12g + %.12g col %d\n", y, c0, c1, x);
      substitute(y, c0, 1.0, {{x, -c1}}, -1);
      if (is_int_[y] && std::min(e.v0, e.v1) == 0.0 && std::max(e.v0, e.v1) == 1.0) rep_of[y] = {x, c1 < 0};
      ++stats_.probing_equivs;
      ++ch;
      ++*useful;
    }
    if (new_conflicts_ > 0 && opt_.probing_cliques && opt_.clique_extension && status_ == PresolveStatus::Reduced && !late()) {
      // Clique extension with the new conflicts before the fixed columns leave the rows: a packing row whose
      // members probing fixed at 0 but one is extended into a clique of that one (instead of being dropped as a
      // singleton row). Its time counts as probing time.
      ch += clique_extension();
    }
    return ch;
  }

  // Applies the liftings of a probing pass (probing.hpp; at most one per row; rows of the probed problem are the
  // live rows in order). New entries are capped at 10% of the nonzeros per pass, best (largest delta / max |a|)
  // first; with lift_sym fewer of them, the first `count` of the same order, where the cap would break the symmetry of
  // the probed problem q (lift_symmetry.hpp). Rows only: no postsolve.
  long long apply_lifts(const ProbingResult& pr, const MipProblem& q, const std::vector<Index>& cols) {
    if (pr.lifts.empty()) return 0;
    std::vector<Index> rows;
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) rows.push_back(i);
    }
    const std::vector<size_t> order = lift_order(pr);
    long long fill_left = q.A.nnz() / 10;
    size_t count = order.size();
    LiftChoice choice;
    if (opt_.lift_sym != 0 && !lift_sym_done_) {
      choice = choose_lifts(q, pr, order, fill_left,
                            opt_.lift_sym_share * (opt_.lift_sym_time - run_timer_.elapsed()), opt_.lift_sym,
                            opt_.lift_sym_positions);
      work::add(choice.work);
      lift_sym_done_ = choice.no_group || choice.no_use || choice.clock_stop;
      stats_.lift_sym_no_use = choice.no_use;
      ++stats_.lift_sym_looks, stats_.lift_sym_work += choice.work;
      if (choice.acts) count = choice.take, ++stats_.lift_sym_passes;
    }
    long long ch = 0;
    for (size_t k = 0; k < count; ++k) {
      const ProbingResult::Lift& l = pr.lifts[order[k]];
      if (l.fill && fill_left <= 0) break;  // the new entries come last
      const Index i = rows[l.row], j = cols[l.col];
      if (!row_alive_[i] || !col_alive_[j]) continue;
      // The row is still as probed (one-sided; tighten() changes no row).
      if (!std::isfinite(l.upper ? rub_[i] : rlb_[i]) || std::isfinite(l.upper ? rlb_[i] : rub_[i])) continue;
      const double s = l.upper ? 1.0 : -1.0;
      double a = 0.0, amax = 0.0;
      bool present = false;
      for (const Entry& e : rows_[i]) {
        if (e.idx == j) present = true;
        if (!col_alive_[e.idx]) continue;
        if (e.idx == j) a = e.val;
        amax = std::max(amax, std::abs(e.val));
      }
      if (opt_.lift_live || opt_.lift_carry) {
        // lift_live: a row that the fixings of this pass made redundant is not lifted: the lift would keep it alive
        // with entries of other binaries (traininstance6: 1300 big-M rows of one-of members fixed at 0 by the same
        // pass stayed as four-entry rows). The next round removes it.
        // lift_carry: nor is a row whose max activity is within row_tol (feas_tol and the carried rounding) of
        // its side, also with lift_live off. It is redundant within its rounding, and the lift would make that
        // rounding a constraint (scaled_lifting 3620003 #2226: an excess of 5.45e-8 under a carry of 1.78e-6
        // became "not both" of two binaries). Probing's own redundancy test (find_lifts: 1e-9 (1 + |b|), no carry)
        // is left as it is: the same allowance there would refuse no row that this test lets through (its bounds,
        // the pass's root bounds, are no tighter than these, the bounds after the pass).
        double maxact = 0.0;
        bool finite = true;
        for (const Entry& e : rows_[i]) {
          if (!col_alive_[e.idx]) continue;
          const double v = s * e.val > 0 ? ub_[e.idx] : lb_[e.idx];
          if (!std::isfinite(v)) {
            finite = false;
            break;
          }
          maxact += s * e.val * v;
        }
        const double side = s * (l.upper ? rub_[i] : rlb_[i]);
        if (opt_.lift_live && finite && maxact <= side + 1e-9 * std::max(1.0, std::abs(side))) continue;
        if (opt_.lift_carry && finite && maxact <= side + row_tol(i)) {
          if (log_.verbosity() >= 4) {
            log_.log(4, "  probing: row %d not lifted (col %d): max activity %.12g exceeds side %.12g by %.3g <= row_tol %.3g\n",
                     i, j, s * maxact, s * side, maxact - side, row_tol(i));
          }
          ++stats_.probing_lift_carry;
          continue;
        }
      }
      // In <= form: c x + ... <= b.
      double c = s * a + (l.one ? l.delta : -l.delta);
      const double b0 = s * (l.upper ? rub_[i] : rlb_[i]), bd = l.one ? 0.0 : l.delta;
      double b = b0 - bd;
      // b's rounding (elb_ / eub_): the side's and the sums' (exact).
      double eb = s * (l.upper ? eub_[i] : elb_[i]) + sum_err(b0, -bd, b);
      if (std::abs(c) <= 1e-9 * amax) {
        if (c < 0.0) {
          eb += sum_err(b, -c, b - c);
          b -= c;  // dropping c x (x <= 1) relaxes the row by at most |c|
        }
        c = 0.0;
      }
      if (log_.verbosity() >= 4) {
        log_.log(4, "  probing: lift row %d col %d (x = %d): coef %.12g -> %.12g, side %.12g -> %.12g\n", i, j,
                 l.one ? 1 : 0, a, s * c, l.upper ? rub_[i] : rlb_[i], s * b);
      }
      if (present || c == 0.0) {
        set_coef(i, j, s * c);
      } else {
        // A new entry (known absent from the row scan): appended without set_coef's search of column j,
        // which the lifts of one probed column fill quadratically (ns1760995: ~200k new entries per pass,
        // 15 s per pass).
        rows_[i].push_back({j, s * c});
        cols_[j].push_back({i, s * c});
        ++row_size_[i];
        ++col_size_[j];
      }
      carry_round(i, b);
      row_untrusted(i);  // agg_round_exact: a lift (and an appended entry) is not shown exact
      if (l.upper) rub_[i] = b, eub_[i] = eb; else rlb_[i] = -b, elb_[i] = -eb;
      sides_stay(i);
      if (l.fill && c != 0.0) --fill_left, ++stats_.probing_lift_fill;
      ++stats_.probing_lifts;
      ++ch;
    }
    if (choice.acts) {
      log_.log(1, "Presolve probing pass %d: %zu liftings found, %zu under the cap would break the symmetry (group order "
               "~1e%.1f -> ~1e%.1f); %lld applied (~1e%.1f; MILP_LIFT_SYM)\n", stats_.probing_passes, order.size(),
               choice.under_cap, choice.order_before, choice.order_capped, ch, choice.order_taken);
    }
    return ch;
  }

  // Clique extension of set-packing rows (clique_merge.hpp): fixings, added entries, dominated rows dropped.
  long long clique_extension() {
    MipProblem q;
    std::vector<Index> cols, rows;
    assemble(q, cols);
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) rows.push_back(i);
    }
    static const double scale = [] {
      const char* v = std::getenv("MILP_CLIQUE_EXT_WORK");
      return v ? std::atof(v) : 1.0;
    }();
    const long long limit = static_cast<long long>(scale * (1.2e8 + 400.0 * q.A.nnz()));
    Timer timer;
    // Probing conflicts x_u + x_v <= 1 between live, unmerged columns (a merged parallel column stands for a sum).
    std::vector<std::pair<Index, Index>> edges;
    if (opt_.probing_cliques) {
      for (const auto& [a, b] : live_conflicts(cols)) {
        if ((a & 1) && (b & 1)) edges.push_back({a >> 1, b >> 1});
      }
    }
    const auto stop = [&] { return opt_.deadline >= 2 ? StepStop::here() : StepStop(); };
    const auto count = [&](const CliqueExtendStats& c) {
      if (opt_.deadline >= 2) work::add(c.walked);
      if (c.stopped) stats_.stopped_step = 3;
    };
    CliqueExtension ce = find_clique_extensions(q, limit, &edges, stop());
    count(ce.stats);
    // MILP_CLIQUE_EXT_RETRY=1 (off): a run that left rows untried for work and extended at least 100 rows is
    // done again with 16 times the limit, at most 4e9 (the first result is dropped). nursesched-medium-hint03:
    // 1050 rows extended by 122k entries at the limit, 4230 by 996k with the larger one; root bound 41 -> 77, the
    // bound after 400 s on one thread 63 -> 106 (optimum 115). Not for every run that ends at the limit: four
    // of the nine such instances of the 240 set extend nothing (eilA101-2 2.4 -> 12.3 s with 16 times the
    // limit), and ns1760995 needs 131 s for all of it (the cap).
    static const bool retry = [] { const char* v = std::getenv("MILP_CLIQUE_EXT_RETRY"); return v && v[0] == '1'; }();
    if (retry && !ce.stats.stopped && ce.stats.skipped > 0 && ce.stats.extended >= 100) {
      const long long limit2 = std::min<long long>(16 * limit, std::max<long long>(limit, 4000000000LL));
      if (limit2 > limit) {
        log_.log(3, "Clique extension: %d rows untried at the limit (%d extended): again with limit %lld\n", ce.stats.skipped,
                 ce.stats.extended, limit2);
        ce = find_clique_extensions(q, limit2, &edges, stop());
        count(ce.stats);
      }
    }
    const CliqueExtendStats& cs = ce.stats;
    stats_.clique_extended += cs.extended;
    stats_.clique_dominated += cs.dominated;
    stats_.clique_fixed += cs.fixed;
    log_.log(3, "Clique extension: %d cliques, %d rows extended by %lld entries, %d dominated, %d fixed, work %lld, %.3fs\n",
             cs.cliques, cs.extended, cs.added, cs.dominated, cs.fixed, cs.work, timer.elapsed());
    long long ch = 0;
    for (Index t : ce.fixed) ch += tighten(cols[t], lb_[cols[t]], 0.0, 0.0);
    for (Index r : ce.removed) remove_row(rows[r]), ++ch;
    for (const auto& [r, add] : ce.ext) {
      const Index i = rows[r];
      if (!row_alive_[i]) continue;
      for (Index t : add) {
        const Index j = cols[t];
        if (col_alive_[j]) set_coef(i, j, 1.0);
      }
      rlb_[i] = -kInf;
      ++ch;
    }
    return ch;
  }

  void build() {
    for (Index i = 0; i < m_ && crange_; ++i) {
      if (row_alive_[i]) charges_retake(i);  // the sides that go back in (side_back)
    }
    assemble(out_.reduced_, out_.col_map_);
    out_.row_map_.clear();
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) out_.row_map_.push_back(i);
    }
    out_.rows_mapped_ = true;
  }

  // ---- diagnostics: MILP_PRESOLVE_DEBUG_SOL -----------------------------------
  // MILP_PRESOLVE_DEBUG_SOL=<file>: a known optimal point of the presolve's input (one value per column). After
  // every step the point, carried through the steps so far as crush() does, is checked against the working
  // model (column bounds, integrality, row sides, the objective); the first step that loses it is printed
  // ("DEBUG-PRESOLVE" lines at verbosity 0). Read only when set; a presolve of another size ignores it.
  // A row can drop the point by less than the feasibility tolerance and still decide an integer column: cuts and
  // probing read it exactly (a probing lift's remnant 2.6e-9 c0 - 2.5e-9 c1 <= 1.3e-10 at (1, 0), T-0409; a row
  // 9.17 c0 + 1.1e-7 c3 <= 9.17 whose side is 1.07e-7 too small for (1, 1), T-0410). So the point is lost, "within
  // the tolerance", as well when a row misses it by more than 1e-6 of the row's largest coefficient or 1e-3 of its
  // smallest integer coefficient, beyond 1e-10 of its largest term (a point at 1e12 is not more exact than that:
  // it missed rows presolve got right by 1e-12 to 3e-11 of it) and twice what the input's row missed it by (relative
  // to its largest coefficient). That line comes once, and the checks to the tolerance go on after it.
  void debug_init() {
    const char* f = std::getenv("MILP_PRESOLVE_DEBUG_SOL");
    if (!f) return;
    if (std::FILE* fp = std::fopen(f, "r")) {
      double v;
      while (std::fscanf(fp, "%lf", &v) == 1) dbg_x_.push_back(v);
      std::fclose(fp);
    }
    if (static_cast<Index>(dbg_x_.size()) != n_) {
      dbg_x_.clear();
      return;
    }
    dbg_obj_ = offset_;
    for (Index j = 0; j < n_; ++j) dbg_obj_ += cost_[j] * dbg_x_[j];
    debug_check("input");
  }

  void debug_check(const char* where) {
    if (dbg_x_.empty() || dbg_lost_) return;
    std::vector<double>& x = dbg_x_;
    auto lose = [&](const std::string& why) {
      log_.log(0, "DEBUG-PRESOLVE: the point is lost at %s: %s\n", where, why.c_str());
      dbg_lost_ = true;
    };
    char buf[512];
    for (; dbg_stack_ < out_.stack_.size(); ++dbg_stack_) {
      const Presolver::Step& st = out_.stack_[dbg_stack_];
      if (st.other >= 0) {
        x[st.other] += st.coef * x[st.col];
      } else if (st.terms.size() == 1 && st.terms[0].first == st.col) {
        x[st.col] = (x[st.col] - st.rhs) / -st.terms[0].second;
      } else if (st.terms.empty()) {
        if (std::abs(x[st.col] - st.rhs / st.coef) > 1e-6 * std::max(1.0, std::abs(x[st.col]))) {
          std::snprintf(buf, sizeof buf, "column %d fixed at %.17g, the point has %.17g", st.col, st.rhs / st.coef,
                        x[st.col]);
          lose(buf);
        }
      } else {
        double v = st.rhs;
        for (const auto& t : st.terms) v -= t.second * x[t.first];
        v /= st.coef;
        if (std::abs(v - x[st.col]) > 1e-6 * std::max(1.0, std::abs(x[st.col]))) {
          std::snprintf(buf, sizeof buf, "column %d substituted as %.17g, the point has %.17g", st.col, v, x[st.col]);
          lose(buf);
        }
      }
    }
    if (dbg_lost_) return;
    for (Index j = 0; j < n_ && !dbg_lost_; ++j) {
      if (!col_alive_[j]) continue;
      const double t = 1e-6 * std::max(1.0, std::abs(x[j]));
      if (x[j] < lb_[j] - t || x[j] > ub_[j] + t) {
        std::snprintf(buf, sizeof buf, "column %d bounds [%.17g, %.17g], the point has %.17g", j, lb_[j], ub_[j], x[j]);
        lose(buf);
      } else if (is_int_[j] && std::abs(x[j] - std::round(x[j])) > 1e-6) {
        std::snprintf(buf, sizeof buf, "column %d integer, the point has %.17g", j, x[j]);
        lose(buf);
      }
    }
    if (dbg_lost_) return;
    const bool input = dbg_input_.empty();
    if (input) dbg_input_.assign(m_, 0.0);
    std::vector<double> act(m_, 0.0), mag(m_, 0.0), amax(m_, 0.0), imin(m_, kInf);
    double obj = offset_;
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      obj += cost_[j] * x[j];
      for (const Entry& e : cols_[j]) {
        if (!row_alive_[e.idx] || e.val == 0.0) continue;
        act[e.idx] += e.val * x[j];
        mag[e.idx] = std::max(mag[e.idx], std::abs(e.val * x[j]));
        amax[e.idx] = std::max(amax[e.idx], std::abs(e.val));
        if (is_int_[j]) imin[e.idx] = std::min(imin[e.idx], std::abs(e.val));
      }
    }
    for (Index i = 0; i < m_ && !dbg_lost_; ++i) {
      if (!row_alive_[i]) continue;
      const double t = 1e-6 * std::max(1.0, 1e-3 * mag[i]);
      if (act[i] < rlb_[i] - t || act[i] > rub_[i] + t) {
        std::snprintf(buf, sizeof buf,
                      "row %d [%.17g, %.17g], the point's activity %.17g (largest term %.3g, carried %.3g)", i,
                      rlb_[i], rub_[i], act[i], mag[i], carry_[i]);
        lose(buf);
        continue;
      }
      const double miss = std::max(rlb_[i] - act[i], act[i] - rub_[i]);
      if (amax[i] == 0.0 || !(miss > 0.0)) continue;
      if (input) dbg_input_[i] = miss / amax[i];
      if (dbg_lost_rel_ || miss <= 1e-10 * mag[i] || miss <= 2.0 * dbg_input_[i] * amax[i]) continue;
      if (miss > 1e-6 * amax[i] || miss > 1e-3 * imin[i]) {
        log_.log(0, "DEBUG-PRESOLVE: the point is lost at %s, within the tolerance: row %d [%.17g, %.17g], the point's "
                 "activity %.17g, missed by %.3g (largest coefficient %.3g, smallest integer one %.3g, largest term "
                 "%.3g, carried %.3g)\n", where, i, rlb_[i], rub_[i], act[i], miss, amax[i],
                 imin[i] < kInf ? imin[i] : 0.0, mag[i], carry_[i]);
        dbg_lost_rel_ = true;
      }
    }
    if (!dbg_lost_ && std::abs(obj - dbg_obj_) > 1e-6 * std::max(1.0, std::abs(dbg_obj_))) {
      log_.log(0, "DEBUG-PRESOLVE: the point's objective moved at %s: %.17g -> %.17g\n", where, dbg_obj_, obj);
      dbg_obj_ = obj;
    }
  }

  std::vector<double> dbg_x_;
  std::vector<double> dbg_input_;  // how far each row of the input misses the point, over its largest coefficient
  size_t dbg_stack_ = 0;
  bool dbg_lost_ = false;
  bool dbg_lost_rel_ = false;  // lost within the tolerance
  double dbg_obj_ = 0.0;

 public:
  bool debug_point() const { return !dbg_x_.empty() && !dbg_lost_; }

  // After mark_implied_integers rounded bounds of the reduced problem r (lb0 and ub0: before; cols: its columns in
  // the input). A rounding may put the point outside by its column's distance from an integer, far below the
  // tolerance, and the rows multiply that (x = 0.99999999933 at 6.2e5: 4.1e-4; T-0409). So the point is put on the
  // rounded bounds, and it is lost if a row misses it there by more than 1e-6 and did not before.
  void debug_implied(const MipProblem& r, const std::vector<Index>& cols, const std::vector<double>& lb0,
                     const std::vector<double>& ub0) {
    if (!debug_point()) return;
    const Index rows = r.num_rows();
    std::vector<double> act(rows, 0.0), moved(rows, 0.0), mag(rows, 0.0), most(rows, 0.0);
    std::vector<Index> by(rows, -1);  // the column that moved the row most
    for (Index j = 0; j < r.num_cols(); ++j) {
      const double v = dbg_x_[cols[j]];
      double w = v;
      if (r.col_lb[j] != lb0[j]) w = std::max(w, r.col_lb[j]);
      if (r.col_ub[j] != ub0[j]) w = std::min(w, r.col_ub[j]);
      if (std::abs(w - v) > 1e-6 * std::max(1.0, std::abs(v))) {
        log_.log(0, "DEBUG-PRESOLVE: the point is lost at the implied integers: column %d bounds [%.17g, %.17g] -> "
                 "[%.17g, %.17g], the point has %.17g\n", cols[j], lb0[j], ub0[j], r.col_lb[j], r.col_ub[j], v);
        dbg_lost_ = true;
        return;
      }
      for (Index k = r.A.begin(j); k < r.A.end(j); ++k) {
        const Index i = r.A.index[k];
        const double a = r.A.value[k];
        act[i] += a * v;
        moved[i] += a * (w - v);
        mag[i] = std::max(mag[i], std::abs(a * v));
        if (std::abs(a * (w - v)) > most[i]) most[i] = std::abs(a * (w - v)), by[i] = j;
      }
    }
    for (Index i = 0; i < rows; ++i) {
      if (by[i] < 0) continue;
      auto miss = [&](double at) { return std::max({0.0, r.row_lb[i] - at, at - r.row_ub[i]}); };
      const double before = miss(act[i]), after = miss(act[i] + moved[i]);
      const double tol = std::max(1e-6, 8.0 * std::numeric_limits<double>::epsilon() * mag[i]);
      if (after <= tol || after <= 2.0 * before) continue;
      const Index j = by[i];
      log_.log(0, "DEBUG-PRESOLVE: the point is lost at the implied integers: column %d bounds [%.17g, %.17g] -> "
               "[%.17g, %.17g], the point has %.17g; on the new bounds the point misses reduced row %d by %.3g (%.3g "
               "before)\n", cols[j], lb0[j], ub0[j], r.col_lb[j], r.col_ub[j], dbg_x_[cols[j]], i, after, before);
      dbg_lost_ = true;
      return;
    }
  }

 private:

  // The live problem as a MipProblem; cols receives the original index of each column.
  void assemble(MipProblem& q, std::vector<Index>& cols) const {
    q = MipProblem{};
    std::vector<Index> rmap(m_, -1), cmap(n_, -1);
    Index nr = 0, nc = 0;
    for (Index i = 0; i < m_; ++i) {
      if (row_alive_[i]) rmap[i] = nr++;
    }
    cols.clear();
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      cmap[j] = nc++;
      cols.push_back(j);
    }
    std::vector<Index> tc, tr;
    std::vector<double> tv;
    for (Index j = 0; j < n_; ++j) {
      if (!col_alive_[j]) continue;
      q.cost.push_back(cost_[j]);
      q.col_lb.push_back(lb_[j]);
      q.col_ub.push_back(ub_[j]);
      q.is_int.push_back(is_int_[j]);
      for (const Entry& e : cols_[j]) {
        if (!row_alive_[e.idx] || e.val == 0.0) continue;
        tc.push_back(cmap[j]);
        tr.push_back(rmap[e.idx]);
        tv.push_back(e.val);
      }
    }
    for (Index i = 0; i < m_; ++i) {
      if (!row_alive_[i]) continue;
      q.row_lb.push_back(rlb_[i]);
      q.row_ub.push_back(rub_[i]);
    }
    q.A = SparseMatrix::from_triplets(nc, nr, tc, tr, tv);
    q.offset = offset_;
    q.display_sense = display_sense_;
  }

  const PresolveOptions& opt_;
  const Logger& log_;
  Timer run_timer_;  // from construction (run() follows at once): PresolveOptions::time_limit
  long long loop_work_ = 0;  // count_substitute(): not in the thread's work count (PresolveOptions::deadline)
  // subst_index (RowIndex): whether one of the two loops runs with it, each row's walks and index in this loop and the
  // rows that have either; the indexes and their slots; the column that substitute() takes out.
  bool index_open_ = false;
  std::vector<RowWalk> row_walk_;
  std::vector<Index> row_walked_;
  mutable std::vector<RowIndex> row_index_;
  size_t index_slots_ = 0;
  Index subst_col_ = -1;
  const bool index_check_ = [] { const char* e = std::getenv("MILP_DEBUG_SUBST_INDEX"); return e && std::atoi(e) != 0; }();
  Presolver& out_;
  PresolveStats& stats_;
  const MipProblem& in_;  // the model as given (forcing_slack: which bounds are its own)
  PresolveStatus status_ = PresolveStatus::Reduced;
  Index m_ = 0, n_ = 0;
  std::vector<std::vector<Entry>> rows_, cols_;  // rows: (col, val); cols: (row, val)
  std::vector<char> row_alive_, col_alive_;
  std::vector<Index> row_size_, col_size_;  // live entries
  std::vector<double> lb_, ub_, cost_, rlb_, rub_;
  // What the steps carried into row i's sides, in the row's units: the rounding of every magnitude moved into them,
  // the tolerances of the equations substituted or added into the row and of the rows merged with it, the margins
  // of the continuous columns fixed in it (cmargin), and the terms that parallel rows and columns and sparsify leave
  // out of it (dropped_term, at most kDropTol each; T-0123). A point within the feasibility tolerance of the
  // original rows may miss the row's present sides by that much, so each infeasibility verdict on the row allows
  // feas_tol + carry_[i] (in doubt, no verdict; T-0116).
  std::vector<double> carry_;
  std::vector<char> single_kept_;  // singleton_int: the rows counted (empty until the first)
  // The part of carry_[i] that is feasibility tolerance, not rounding: feas_tol + ftol_ of each equation substituted
  // or added into the row, times its factor (at most carry_[i]; scaled with the row); a parallel row merged into it
  // leaves it the carry less the larger of the two rows' roundings. The margins of the columns fixed in the row count
  // as rounding. Read by probe_carry_round (T-0522).
  std::vector<double> ftol_;
  // dominated_carry_round (T-0858; empty without it): ftol_ with the tolerance in those margins (cmargin less its
  // rounding, cround_) counted as the tolerance it is, through the same steps. ftol_ stays as it is for probing.
  bool mround_ = false;
  std::vector<double> mtol_;
  // The rounding of row i's sides, signed: the exact sides of the original rows it stands for (combined with the
  // steps' factors, in the row's units, read in its stored coefficients) minus rlb_[i] / rub_[i]; elb_ at most and
  // eub_ at least that. Each arithmetic step on a side adds its error, computed exactly (sum_err, prod_res): the
  // fixings and shifts moved into the row, the equations substituted or added into it (with their own), the
  // coefficient steps and lifts, the parallel row merged into it. The terms that the stored coefficients leave out
  // (their rounding in sparsify, substitution and parallel rows, round-off dropped) enter over their columns'
  // bounds (side_drop; with coef_err_range over the bounds at the time the record is read: Charge, T-0772), and the
  // rounding of a continuous column's own value with fixed_value_err (side_value_err; T-0756). A step that sets an
  // integer row's sides anew (gcd, divisor, covering) clears it; the tolerances and margins of carry_ are not in it.
  // Read by singleton_carry (T-0365), parallel_carry, parallel_cross and parallel_equation (T-0708), side_exact,
  // fix_side_exact and prop_side_carry (T-0520).
  std::vector<double> elb_, eub_;
  // How far a continuous column's true value may lie beyond its lower (upper) bound, in its units: the margin
  // propagation adds to an implied bound, the tolerance of a singleton row in the column's units, the gap a touching
  // domain closes (both). Fixing the column moves each of its rows by |a| times the larger (carry_); a step that puts
  // the column at one bound keeps only that bound's (settle_margin).
  std::vector<double> cmargin_lo_, cmargin_up_;
  // The part of each margin that is rounding (dominated_carry_round; empty without it): all of it but the feasibility
  // tolerance of the rows that gave the bound, feas_tol and their mtol_ (margin_round). At most the margin. A step that
  // raises a margin raises this with it (margin_took): what it leaves out is read as tolerance.
  std::vector<double> cround_lo_, cround_up_;
  // A continuous column's bound as propagation widened it, and the implied value it was widened from (fix_lb_value).
  std::vector<double> lwide_, lraw_, uwide_, uraw_;
  // subst_exact (T-0750; empty without it): how far a row's coefficients, and a column's cost, may lie from those that
  // the input's author meant (input_doubt, carried through the substitutions; a row's holds while it is exact). A cost
  // has no record of its roundings: they go in here, a kept value's and a dropped one among them, kRoundDoubt-fold, so
  // that a cost above four times its doubt has an error below 2^-22 of it.
  std::vector<double> row_doubt_, cost_doubt_;
  static constexpr double kRoundDoubt = 0x1p20;
  // cost_cancel_round (T-0946) and free_cols' second rule (T-1369, free_pairs_, where an unknown rounding is infinite);
  // empty without either: how far each cost may lie from the one that the input's author meant,
  // half an ulp where the input's cost is a rounded decimal (input_doubt) and every rounding of the steps that made it,
  // each exact and not inflated as in cost_doubt_ (cost_err_); and whether a step may have rounded a coefficient of a row
  // without recording by how much (coef_rounded_: every write of a coefficient but substitute()'s exact ones, which
  // set coef_exact_write_ around their set_coef() and mark the row themselves).
  std::vector<double> cost_err_;
  std::vector<char> coef_rounded_;
  bool coef_exact_write_ = false;
  bool free_pairs_ = false;  // free_cols' second rule is on: the costs' record is kept for it alone
  std::vector<std::vector<CoefRound>> cround_;  // coef_round(), per row; empty unless subst_roundoff
  std::vector<SideRound> sround_;  // side_round(), per row; empty unless subst_roundoff
  std::vector<XSide> xside_;  // the exact rows' sides, per row; empty unless subst_roundoff and exact_side_record
  // ... and how far row i's coefficients may lie from those that the input's author meant (input_doubt, carried through
  // the substitutions as row_doubt_ is), while they are the input's or changed by substitute() alone, each rounding in
  // cround_ and nothing left out; else infinite: the exact value that the records give is not the model's (allocated
  // with it; infinite throughout without exact_side_keep).
  std::vector<double> xdoubt_;
  // agg_round_exact (MILP_AGG_ROUND=2; T-0584; allocated only then and for subst_exact, which reads rst_ and the sides;
  // aggregate() has the argument). Each side of a
  // column: the class of the step that set it and the value it set; the class holds only while the bound still has
  // that value (side_src), and every step that writes a bound other than through tighten() resets it.
  static constexpr uint8_t kSrcInput = 0, kSrcImplied = 1, kSrcSingleton = 2, kSrcSingletonIn = 3, kSrcAgg = 4,
                           kSrcAggWide = 5, kSrcOther = 9;
  struct BoundSrc {
    double v;
    uint8_t cls;
  };
  bool track_ = false;
  std::vector<BoundSrc> src_lo_, src_up_;
  uint8_t src_lctx_ = kSrcOther, src_uctx_ = kSrcOther;  // the classes tighten() gives the sides it sets
  bool prop_ok_ = false;  // propagate(): the row and side qualify for kSrcImplied (implied_ub / implied_lb: the margin)
  bool prop_exact_ = false;  // propagate(): v itself is not inward of the exact implied bound (implied_exact)
  bool refused_ = false;     // implied_margin: the integer next to the implied bound lies inside it (check_integer)
  double raw_ = 0.0;         // ... and that bound
  // Each row: its sides when last known trusted (rsl_ / rsu_: a side that any other step moves leaves them behind),
  // kRowUntrusted (a step changed the row without recording its rounding) and kRowRounded (a step recorded one).
  static constexpr uint8_t kRowUntrusted = 1, kRowRounded = 2;
  std::vector<double> rsl_, rsu_;
  std::vector<uint8_t> rst_;
  bool coef_ok_ = false;  // set_coef(): the caller accounts for the write (substitute)
  std::vector<FixedSides> fixed_;  // per row; empty unless fixed_side_exact
  std::vector<Index> fixed_due_;   // the rows of this pass's fixings (settle_fixed_sides)
  // fixed_value_err (T-0756; allocated only then): each side of a column (val_err), and what tighten() gives the sides
  // it sets (val_ctx; unset: the bound as written).
  bool verr_ = false;
  std::vector<ValErr> verr_lo_, verr_up_;
  std::optional<ValErr> vctx_lo_, vctx_up_;
  ActRecord act_min_, act_max_;  // propagate()'s row
  // coef_err_range (T-0772; allocated only then): per row and side the left-out terms in its record (Charge), per
  // column how often a step has made it another variable, and charges_retake()'s scratch (-1 between calls).
  bool crange_ = false;
  std::vector<Charges> chg_lo_, chg_up_;
  std::vector<uint32_t> cgen_;
  std::vector<Index> cpos_;
  std::vector<Charge> par_terms_;  // parallel_rows' pair: each term for the lower side, then for the upper one
  std::vector<char> is_int_;
  std::vector<Index> mark_;  // scratch (new_entries)
  mutable std::vector<RowAct> row_act_;  // implied_by_rows
  mutable int row_act_stamp_ = 0;
  // Scratch of parallel_rows / parallel_cols: normalized vectors in one array (off: start of each), the values
  // before scaling (raw, beside norm), first values before scaling, (hash, index) pairs.
  std::vector<Entry> par_norm_;
  std::vector<double> par_raw_;
  std::vector<Index> par_off_;
  std::vector<double> par_first_;
  std::vector<std::pair<uint64_t, Index>> par_keys_;
  double offset_ = 0.0, display_sense_ = 1.0;
  double mag_line_ = kInf;          // keep_magnitude (inf: PresolveOptions::magnitude_guard off)
  std::vector<Entry> mag_shift_;    // keep_magnitude: (column, shift) scratch
  double step_time_[17] = {};
  // Implications between binaries found by probing, as conflicting literal pairs a < b (2 j + v: x_j = v; columns of
  // this problem): seeds of later passes; the pairs of two literals x_j = 1 extend the cliques. Columns that
  // absorbed a parallel column (merged_) no longer stand for themselves.
  std::vector<std::pair<Index, Index>> probe_lits_;
  std::vector<std::pair<Index, Index>> vi_lits_;  // the same from vi_propagation()
  long long new_conflicts_ = 0;  // x_u + x_v <= 1 pairs added by the last probing pass
  long long last_probe_work_ = 0, last_probe_limit_ = 0;
  long long first_probe_limit_ = 0, probe_work_total_ = 0, probe_best_useful_ = 0;  // MILP_PROBE_MORE
  bool clique_coef_ = [] { const char* v = std::getenv("MILP_PRESOLVE_CLIQUE_COEF"); return v && v[0] == '1'; }();
  std::vector<int> clique_pos_;  // clique_coef_tightening: position of a column in the row at hand
  bool cont_round_ = [] { const char* v = std::getenv("MILP_PRESOLVE_CONT_ROUND"); return v && v[0] == '1'; }();
  // MILP_PRESOLVE_NESTED_COEF: 1 the covering rows inside a row, 2 the rows that bound a row's positive part, 3 both;
  // + 4: the rows that follow from another row are removed after probing and the clique extension (7: all).
  int nested_mode_ = [] { const char* v = std::getenv("MILP_PRESOLVE_NESTED_COEF"); return v ? std::atoi(v) : 0; }();
  bool nested_coef_ = nested_mode_ > 0;
  bool nested_lower_ = (nested_mode_ & 1) != 0, nested_upper_ = (nested_mode_ & 2) != 0;
  // Bit 4: the rows that follow from another row are only marked during the loop (nest_implied_) and removed once
  // after it (nested_flush_: the marked rows alone, removal only).
  bool nested_defer_ = (nested_mode_ & 4) != 0 && (nested_mode_ & 3) != 0;
  bool nested_flush_ = false;
  std::vector<char> nest_implied_;
  std::vector<char> nest_tightened_;  // rows whose coefficients the step changed (with bit 4: their removal is not deferred)
  long long nested_marked_ = 0;
  long long nested_work_ = 0, nested_limit_ = 0;  // of the last call
  struct KnapItem {
    double ratio, a, w, range;
  };
  std::vector<KnapItem> knap_;
  std::vector<char> nest_mark_;
  std::vector<int> share_cnt_;
  std::vector<Index> share_rows_;
  bool cover_round_ = [] { const char* v = std::getenv("MILP_PRESOLVE_COVER_ROUND"); return v && v[0] == '1'; }();
  bool dual_eq_acts_ = false;  // dual_eq = 2: a round had the share of rows, and the step acts in this one and all after it
  double cost_line_ = kInf;    // cost_keeps_magnitude (inf: PresolveOptions::magnitude_guard off)
  // PresolveOptions::dominated_resume: the column the next slice starts at, the work of the slices so far, their
  // budget and base slice (set by the first), the next slice's limit in bases, the work of slices that removed too
  // little, and whether the step has gone back to the default pass.
  Index domcol_cursor_ = 0;
  long long domcol_spent_ = 0, domcol_budget_ = 0, domcol_slice_ = 1, domcol_waste_ = 0, domcol_base_ = 0;
  bool domcol_stop_ = false;
  std::vector<double> nest_a_;  // nested_coef_tightening: the coefficients of the row at hand, by column
  bool probe_more_ = false;
  bool lift_sym_done_ = false;  // lift_sym: no group (2, 3: none of use) to lose, or no time: later passes do not look again
  // Binaries stay until the first probing pass (no substitution): probing may fix them, e.g. y = sum x_k with
  // y = 0 infeasible gives sum x_k = 1, while y substituted out leaves only 0 <= sum x_k <= 1 (puriri).
  bool keep_binaries_ = false;
  std::vector<char> keep_col_;  // PresolveOptions::keep_cols, one per column; empty: none
  // Substitutions that add nonzeros also wait for the first probing pass: they changed the rows probing works on
  // (neos-1445765: 18423 -> 16283 equivalences, presolved 955 x 1134 -> 1077 x 3465).
  bool defer_fill_ = false;
  long long deferred_ = 0;  // substitutions skipped for these two
  std::vector<char> merged_;
  std::vector<double> minact_, maxact_;  // row activity snapshot (dual_fixing)
  std::vector<double> absmin_, absmax_;  // the sums of its |terms| (dual_bound_err only)
  std::vector<int> nmin_inf_, nmax_inf_;
};

PresolveOptions PresolveOptions::from_env() {
  PresolveOptions o;
  if (const char* e = std::getenv("MILP_PROBING_EFFORT")) o.probing_effort = std::atof(e);
  if (const char* e = std::getenv("MILP_PROBING_PASSES")) o.probing_passes = std::atoi(e);
  if (const char* e = std::getenv("MILP_PROBE_PAR")) o.probing_batch = std::atoi(e);
  if (const char* e = std::getenv("MILP_GROUP_PROP")) o.group_prop = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_INT_DIV")) o.int_divisors = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_KEEP_MEMBERS")) o.keep_members = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_LIFT_LIVE")) o.lift_live = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_LIFT_SYM")) {
    const int v = std::atoi(e);
    o.lift_sym = v == 2 || v == 3 ? v : v != 0;
  }
  if (std::getenv("MILP_NO_SYMMETRY") != nullptr) o.lift_sym = 0;  // nothing uses the group that it keeps
  if (const char* e = std::getenv("MILP_LIFT_CARRY")) o.lift_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PROBE_CARRY")) o.probe_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PROBE_CARRY_ROUND")) o.probe_carry_round = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_LIFT_DYADIC")) o.lift_dyadic = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PROBE_EXACT_SLACK")) {
    const int v = std::atoi(e);
    o.probe_exact_slack = v == 2 ? 2 : v != 0 ? 1 : 0;
  }
  if (const char* e = std::getenv("MILP_PROBE_EXACT_BOUNDS")) o.probe_exact_bounds = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_UNIT_ROWS")) o.unit_rows = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_DUALBD_ROWEPS")) o.dual_bound_row_eps = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_DUALBD_ERR")) o.dual_bound_err = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_DOM_CARRY")) o.dominated_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_DOM_CARRY_ROUND")) o.dominated_carry_round = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_REDUNDANT_ABS")) o.redundant_abs = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_IMPLIED_ABS")) o.implied_abs = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PRESOLVE_CARRY_GAIN")) o.carry_gain = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARALLEL_CROSS")) o.parallel_cross = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARALLEL_CARRY")) o.parallel_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARALLEL_CARRY_OUT")) o.parallel_carry_out = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARALLEL_EQ")) o.parallel_equation = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SUBST_DROP_CAP")) o.subst_drop_cap = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SUBST_EXACT")) o.subst_exact = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_COPY_DIFF")) o.copy_diff = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_COPY_DIFF_LAST")) o.copy_diff_last = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_VI_AGG")) o.vi_agg = std::clamp(std::atoi(e), 0, 2);
  if (const char* e = std::getenv("MILP_VI_BINARY_EARLY")) o.vi_binary_early = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_VI_PROP")) o.vi_prop = std::clamp(std::atoi(e), 0, 3);
  if (const char* e = std::getenv("MILP_SUBST_ROUNDOFF")) o.subst_roundoff = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_COST_CANCEL_ROUND")) o.cost_cancel_round = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_FREE_COLS"); e && *e) o.free_cols = std::clamp(std::atoi(e), 0, 3);
  if (const char* e = std::getenv("MILP_COEF_TIGHT_ROUND")) o.coef_tight_round = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_EXACT_SIDE_RECORD")) o.exact_side_record = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_DOMCOL_RESUME")) o.dominated_resume = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_AGG_PIVOT")) {
    o.agg_pivot = std::atoi(e) != 0;
    o.agg_pivot_bound = std::atoi(e) == 2;  // the error bound instead of the limit (T-0276)
  }
  if (const char* e = std::getenv("MILP_AGG_PIVOT_MAX")) o.agg_pivot_max = std::atof(e);
  if (const char* e = std::getenv("MILP_AGG_ROUND")) {
    o.agg_round = std::atoi(e) != 0;
    o.agg_round_exact = std::atoi(e) == 2;  // the widening by its true rounding only (T-0584)
  }
  if (const char* e = std::getenv("MILP_PARCOL_ROUND")) o.parcol_round = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SPARSIFY_TOL")) o.sparsify_tol = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SPARSIFY_PARALLEL")) o.sparsify_parallel = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SINGLETON_CARRY")) o.singleton_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SINGLETON_OUT")) o.singleton_out = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SINGLETON_INT")) o.singleton_int = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_GROUP_TOL")) o.group_tol = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SIDE_EXACT")) o.side_exact = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_FIX_SIDE_EXACT")) o.fix_side_exact = std::atoi(e) != 0;
  o.fixed_side_exact = fixed_side_exact_level();
  if (const char* e = std::getenv("MILP_PROP_SIDE_CARRY")) o.prop_side_carry = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SIDE_RECORD")) o.side_record = std::atoi(e) & 3;
  if (const char* e = std::getenv("MILP_SIDE_NEAREST")) o.side_nearest = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_FORCING_LOCKS")) o.forcing_locks = std::atoi(e);
  if (const char* e = std::getenv("MILP_FORCING_EXACT")) o.forcing_exact = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_ANSWER_REPAIR")) o.forcing_count = std::atoi(e) == 1;  // its value 1 reads it
  if (const char* e = std::getenv("MILP_ROW_INFEAS_ABS")) o.row_infeas_abs = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_FIXED_VALUE_ERR")) o.fixed_value_err = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_COEF_ERR_RANGE")) o.coef_err_range = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_IMPLIED_MARGIN")) o.implied_margin = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARITY_FIX"); e && *e) o.parity_fix = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PARITY_INFEAS"); e && *e) o.parity_infeas = std::clamp(std::atoi(e), 0, 2);
  if (const char* e = std::getenv("MILP_NEAR_ROWS"); e && *e) o.near_rows = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PRESOLVE_DUAL_EQ"); e && *e) o.dual_eq = std::clamp(std::atoi(e), 0, 2);
  if (const char* e = std::getenv("MILP_MERGE_ITEMS")) o.merge_items = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PRODUCT_PARTITION"); e && *e) o.product_partition = std::clamp(std::atoi(e), 0, 3);
  if (const char* e = std::getenv("MILP_IMPLINT_ROWDIST")) o.implied_int_row_dist = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_PRESOLVE_DEADLINE")) o.deadline = std::clamp(std::atoi(e), 0, 2);
  if (const char* e = std::getenv("MILP_CLIQUE_MERGE_KEEP"); e && *e) o.clique_merge_keep = std::atoi(e) != 0;
  if (const char* e = std::getenv("MILP_SUBST_INDEX"); e && *e) o.subst_index = std::clamp(std::atoi(e), 0, 2);
  if (const char* on = std::getenv("MILP_PRESOLVE_ON")) {
    if ((std::string(",") + on + ",").find(",subst_bounded,") != std::string::npos) o.substitution_bounded = true;
    if ((std::string(",") + on + ",").find(",probing_cliques,") != std::string::npos) o.probing_cliques = true;
    if ((std::string(",") + on + ",").find(",sparsify,") != std::string::npos) o.sparsify = true;
    if ((std::string(",") + on + ",").find(",sparsify_protect,") != std::string::npos) o.sparsify_protect = true;
  }
  const char* env = std::getenv("MILP_PRESOLVE_OFF");
  if (!env) return o;
  const std::string s = std::string(",") + env + ",";
  auto off = [&](const char* name) {
    return s.find(std::string(",") + name + ",") != std::string::npos || s.find(",all,") != std::string::npos;
  };
  if (off("bounds")) o.bound_tightening = false;
  if (off("coef")) o.coef_tightening = false;
  if (off("parallel")) o.parallel_rows = false;
  if (off("parallel_cols")) o.parallel_cols = false;
  if (off("dominated")) o.dominated_cols = false;
  if (off("dual")) o.dual_fixing = false;
  if (off("dual_agg")) o.dual_aggregation = false;
  if (off("dual_eq")) o.dual_eq = 0;
  if (off("aggregation")) o.aggregation = false;
  if (off("magnitude")) o.magnitude_guard = false;
  if (off("magnitude_shift")) o.magnitude_shift = false;
  if (off("cliques")) o.clique_merging = false;
  if (off("cliqueext")) o.clique_extension = false;
  if (off("substitution")) o.substitution = false;
  if (off("subst_implied")) o.substitution_implied = false;
  if (off("subst_fill")) o.substitution_fill = 0;
  if (off("probing")) o.probing = false;
  if (off("probing_lift")) o.probing_lift = false;
  if (off("probing_passes")) o.probing_passes = 1;
  if (off("probing_implications")) o.probing_implications = false;
  if (off("probing_keep")) o.probing_keep_binaries = false;
  if (off("sparsify")) o.sparsify = false;
  if (off("sparsify_protect")) o.sparsify_protect = false;
  if (off("implint")) o.implied_int = false;
  if (off("implint_dual")) o.implied_int_dual = false;
  if (off("group_prop")) o.group_prop = false;
  if (off("int_div")) o.int_divisors = false;
  if (off("parity_fix")) o.parity_fix = false;
  if (off("parity_infeas")) o.parity_infeas = 0;
  if (off("near_rows")) o.near_rows = false;
  if (off("merge_items")) o.merge_items = false;
  if (off("product_partition")) o.product_partition = 0;
  if (off("free_cols")) o.free_cols = 0;
  if (off("vi_agg")) o.vi_agg = 0;
  if (off("vi_binary_early")) o.vi_binary_early = false;
  if (s.find(",cost_cancel,") != std::string::npos) o.cost_cancel = false;  // a fix, not a reduction: not by "all"
  if (s.find(",forcing_price,") != std::string::npos) o.forcing_price = false;  // likewise
  if (s.find(",subst_keep,") != std::string::npos) o.subst_keep = false;    // a fix as well
  if (s.find(",implint_frac,") != std::string::npos) o.implied_int_frac = false;  // a fix as well
  return o;
}

// PresolveOptions::merge_items (merge_items.hpp; T-0962): one pass. True: `merged` is p with its items merged, and the
// place's ItemMerge maps the points.
bool Presolver::merge(const MipProblem& p, MergePlace where, const PresolveOptions& opt, const Logger& log,
                      MipProblem* merged) {
  if (opt.stop && opt.stop->load(std::memory_order_relaxed)) return false;
  MergeItemsOptions mo;
  mo.broken = merge_items_broken();
  MergeItemsResult r = merge_items(p, mo);
  merge_items_count(r, where);
  // Only where it merges: a model left alone keeps its deterministic run (the scan is linear; its work is in the counts).
  if (r.merged) work::add(r.work);
  log.log(r.merged ? 1 : 3, "Presolve items, %s: %d classes of %d interchangeable items, %d of %d integer columns %s "
          "(MILP_MERGE_ITEMS; %d rows read%s, %.4fs)\n", where == MergePlace::Read ? "as read" : "presolved", r.classes,
          r.items, r.saved, r.integers, r.merged ? "merged away" : "would go: left", r.candidates,
          r.budget ? ", up to the limit" : "", r.scan_time + r.action_time);
  if (!r.merged) return false;
  (where == MergePlace::Read ? merged_in_ : merged_out_) = std::move(r.map);
  *merged = std::move(r.problem);
  return true;
}

// PresolveOptions::product_partition (product_partition.hpp; T-1050). True: `out` is p with *rows rows after its own.
bool Presolver::add_products(const MipProblem& p, const PresolveOptions& opt, const Logger& log, MipProblem* out,
                             long long* rows) {
  if (opt.stop && opt.stop->load(std::memory_order_relaxed)) return false;
  ProductPartitionOptions po;
  po.pairs = opt.product_partition == 2;
  po.exact_only = opt.product_partition == 3;
  po.broken = product_partition_broken();
  ProductPartitionResult r = product_partition(p, po);
  product_partition_count(r);
  if (r.added) work::add(r.work);  // as merge(): a model left alone keeps its deterministic run
  *rows = r.equations + r.lower + r.pairs;
  log.log(r.added ? 1 : 3, "Presolve products: %lld rows added (%lld group equations, %lld group inequalities, %lld pair "
          "rows; %lld entries) for %lld complete groups over %d exactly-one rows (MILP_PRODUCT_PARTITION; %.4fs)%s\n",
          *rows, r.equations, r.lower, r.pairs, r.entries, r.groups, r.partitions, r.scan_time + r.action_time,
          r.budget ? "; over the limit" : "");
  if (r.added) *out = std::move(r.problem);
  return r.added;
}

// PresolveOptions::parity_infeas (parity_infeas.hpp; T-1337, T-1411). True: p has no integer point.
bool Presolver::parity_refuted(const MipProblem& p, const PresolveOptions& opt, const Logger& log) {
  Timer timer;
  ParityInfeasOptions po;
  po.counted = opt.parity_infeas == 2;
  po.stop = [&] {  // PresolveWork::halted()
    return interrupted() || (opt.stop && opt.stop->load(std::memory_order_relaxed)) ||
           (opt.time_limit < kInf && timer.elapsed() > opt.time_limit) ||
           (opt.deadline && (work::stop_reached() || deadline_passed()));
  };
  const ParityInfeasResult r = parity_infeas(p, po);
  work::add(r.work);
  const bool found = r.outcome == ParityInfeasResult::Outcome::Found;
  if (r.counted.rows > 0) {
    log.log(1, "Presolve parity, counted rows: %d inequalities tight by counting; %d supply rows, %d demand rows, "
            "%d connected parts\n", r.counted.rows, r.counted.supply, r.counted.demand, r.counted.parts);
  }
  if (found) {
    reset(p);
    stats_.parity_infeas_rows = static_cast<long long>(r.rows.size());
    const auto tight = std::count_if(r.rows.begin(), r.rows.end(), [&p](Index i) { return p.row_lb[i] != p.row_ub[i]; });
    const std::string counted = tight > 0 ? " (" + std::to_string(tight) + " of them inequalities tight by counting)" : "";
    log.log(1, "Presolve parity: infeasible, %lld equations over integers%s add up to an even number equal to an odd one\n",
            stats_.parity_infeas_rows, counted.c_str());
  }
  log.log(1, "Presolve parity: %s (MILP_PARITY_INFEAS; %d equations with whole sides, %d classes of them eliminated, "
          "work %lld)\n", parity_infeas_name(r.outcome), r.equations, r.classes, r.work);
  return found;
}

PresolveStatus Presolver::run(const MipProblem& in, const PresolveOptions& opt, const Logger& log) {
  if (opt.parity_infeas) {
    // On the rows as given: the sum of two rows that merge_items makes of them can hide a contradiction, never add one.
    Timer timer;
    PresolveStatus st = PresolveStatus::Infeasible;
    if (!parity_refuted(in, opt, log)) {
      PresolveOptions next = opt;
      next.parity_infeas = 0;
      st = run(in, next, log);
    }
    stats_.time = timer.elapsed();
    return st;
  }
  if (opt.product_partition > 0) {
    Timer timer;
    MipProblem with;
    long long rows = 0;
    const bool added = add_products(in, opt, log, &with, &rows);
    PresolveOptions next = opt;
    next.product_partition = 0;
    const PresolveStatus st = run(added ? with : in, next, log);
    stats_.product_rows = rows;
    stats_.rows_before = in.num_rows(), stats_.nnz_before = in.A.nnz();
    stats_.time = timer.elapsed();
    return st;
  }
  reset(in);
  if (!opt.merge_items) return run_steps(in, opt, log);
  Timer timer;
  long long items = 0, cols = 0;
  auto count = [&](const ItemMerge& m) {
    for (const ItemClass& c : m.classes) items += c.items, cols += static_cast<long long>(c.items - 1) * c.cols;
  };
  PresolveStatus st;
  {
    MipProblem merged;
    const bool changed = merge(in, MergePlace::Read, opt, log, &merged);
    count(merged_in_);
    st = run_steps(changed ? merged : in, opt, log);
  }
  MipProblem merged;
  if (st == PresolveStatus::Reduced && merge(reduced_, MergePlace::Presolved, opt, log, &merged)) {
    count(merged_out_);
    reduced_.A = SparseMatrix{};  // postsolve() reads its bounds only
    PresolveOptions next = opt;
    next.merge_items = false;
    next.keep_cols.clear();  // the input's columns; a restart, which has some, merges nothing
    next.copy_diff_last = next.exact_side_keep = false;  // they read the input's own numbers; these are a presolve's
    next.parity_fix = false;                             // output, and so does this
    next.near_rows = false;                              // and this
    next.vi_binary_early = false;                        // one scan a solve
    if (stats_.lift_sym_no_use) next.lift_sym = 0;       // merging items takes symmetry away, it adds none
    again_.emplace_back();
    st = again_[0].run(merged, next, log);
    const PresolveStats& s = again_[0].stats();
    stats_.rows_after = s.rows_after, stats_.cols_after = s.cols_after, stats_.nnz_after = s.nnz_after;
    // What the solver reads of a presolve's steps.
    stats_.singleton_int += s.singleton_int, stats_.singleton_out += s.singleton_out;
    stats_.forcing_short += s.forcing_short;
    stats_.subst_roundoff += s.subst_roundoff, stats_.subst_roundoff_value += s.subst_roundoff_value;
    stats_.subst_roundoff_side += s.subst_roundoff_side;
  }
  if (!merged_in_.empty() || !again_.empty()) {
    full_map_ = again_.empty() ? std::vector<Index>(col_map_.size()) : again_[0].col_map();
    for (size_t k = 0; k < full_map_.size(); ++k) {
      Index j = again_.empty() ? col_map_[k] : col_map_[merged_out_.kept[full_map_[k]]];
      if (!merged_in_.empty()) j = merged_in_.kept[j];
      full_map_[k] = j;
    }
  }
  stats_.merged_items = items, stats_.merged_cols = cols;
  stats_.rows_before = in.num_rows(), stats_.cols_before = in.num_cols(), stats_.nnz_before = in.A.nnz();
  stats_.time = timer.elapsed();
  return st;
}

// The members as a presolve of `in` finds them.
void Presolver::reset(const MipProblem& in) {
  merged_in_ = merged_out_ = ItemMerge{};
  again_.clear();
  full_map_.clear();
  reset_steps(in);
}

void Presolver::reset_steps(const MipProblem& in) {
  reduced_ = MipProblem{};
  stats_ = PresolveStats{};
  stack_.clear();
  exact_steps_ = false;
  col_map_.clear();
  row_map_.clear();
  rows_mapped_ = false;
  orig_cols_ = in.num_cols();
  orig_rows_ = in.num_rows();
  orig_is_int_ = in.is_int;
  stats_.rows_before = in.num_rows();
  stats_.cols_before = in.num_cols();
  stats_.nnz_before = in.A.nnz();
}

PresolveStatus Presolver::run_steps(const MipProblem& in, const PresolveOptions& opt, const Logger& log) {
  Timer timer;
  reset_steps(in);
  PresolveWork work(in, opt, log, *this);
  const PresolveStatus st = work.run();
  if (st == PresolveStatus::Infeasible && stats_.singleton_int > 0) {
    // singleton_int: the rows it kept are missed by less than the tolerance that the steps carried into them; that is no
    // proof (T-0116). The verdict is the one without it.
    log.log(2, "Presolve: infeasible with %lld singleton rows kept; presolved again without MILP_SINGLETON_INT\n",
            stats_.singleton_int);
    PresolveOptions again = opt;
    again.singleton_int = false;
    const PresolveStatus st2 = run_steps(in, again, log);
    stats_.singleton_int_again = 1;
    stats_.time = timer.elapsed();
    return st2;
  }
  if (st == PresolveStatus::Reduced && opt.clique_merging) {
    const Index rows = reduced_.num_rows();
    CliqueMergeStats cs;
    const Index removed = merge_cliques(reduced_, 10000, opt.clique_merge_keep, &cs);
    if (removed > 0) {
      row_map_.clear();
      rows_mapped_ = false;  // a clique row stands for several rows
      log.log(2, "Clique merging: %d set-packing rows replaced by %d clique rows\n", removed,
              reduced_.num_rows() - rows + removed);
    }
    stats_.clique_lost += cs.lost;
    stats_.clique_lost_open += cs.open;
    stats_.clique_kept += cs.kept;
    if (cs.lost > 0) {
      g_clique_lost.fetch_add(cs.lost, std::memory_order_relaxed);
      log.log(2, "Clique merging: %d pair rows removed without a clique row that covers them, %d of them implied by no "
              "other set-packing row\n", cs.lost, cs.open);
    }
    if (cs.kept > 0) {
      log.log(2, "Clique merging: %d cliques not added, their one pair row kept (MILP_CLIQUE_MERGE_KEEP)\n", cs.kept);
    }
  }
  if (st == PresolveStatus::Reduced && opt.implied_int) {
    // Flags of the input carry over to the kept columns (their values are those of the input's columns),
    // except for columns that absorbed a merged parallel column.
    if (!in.implied_int.empty()) {
      std::vector<char> merged(static_cast<size_t>(orig_cols_), 0);
      for (const Step& s : stack_) {
        if (s.other >= 0) merged[s.other] = 1;
      }
      reduced_.implied_int.assign(col_map_.size(), 0);
      reduced_.implied_frac.assign(col_map_.size(), std::numeric_limits<double>::infinity());
      for (size_t k = 0; k < col_map_.size(); ++k) {
        reduced_.implied_int[k] = in.is_implied_int(col_map_[k]) && !merged[col_map_[k]] && !reduced_.is_int[k];
        if (reduced_.implied_int[k]) reduced_.implied_frac[k] = in.implied_frac_of(col_map_[k]);
      }
    }
    ImpliedIntStats is;
    std::vector<double> lb0, ub0;  // MILP_PRESOLVE_DEBUG_SOL: the bounds before the rounding
    if (work.debug_point()) lb0 = reduced_.col_lb, ub0 = reduced_.col_ub;
    stats_.implied_int = mark_implied_integers(reduced_, opt.implied_int_dual, &is, opt.implied_int_frac ? 1e-9 : kInf,
                                               opt.implied_int_row_dist ? 1e-9 : kInf);
    if (work.debug_point()) work.debug_implied(reduced_, col_map_, lb0, ub0);
    stats_.implied_primal = is.primal;
    stats_.implied_dual = is.dual;
    stats_.implied_far = is.far;
    stats_.implied_row_far = is.row_far;
    if (is.far > 0) log.log(2, "Presolve implied integers: %lld columns not flagged, beyond 1e-9 of an integer\n", stats_.implied_far);
    if (is.row_far > 0) {
      log.log(2, "Presolve implied integers: %lld columns not flagged, on their integers they move a row by more than "
              "1e-9 (MILP_IMPLINT_ROWDIST)\n", stats_.implied_row_far);
    }
    bool obj_int = true;
    double obj_dist = 0.0;  // as the search's objective integrality (branch_and_bound.cpp)
    for (Index j = 0; j < reduced_.num_cols() && obj_int; ++j) {
      const double c = reduced_.cost[j];
      obj_int = c == 0.0 || ((reduced_.is_int[j] || reduced_.is_implied_int(j)) && c == std::round(c));
      if (obj_int && c != 0.0 && !reduced_.is_int[j]) obj_dist += std::abs(c) * reduced_.implied_frac_of(j);
    }
    const bool near = obj_int && !(obj_dist <= 1e-6);
    log.log(2, "Presolve implied integers: %lld columns (new: %lld primal, %lld dual rule); objective %s%s\n",
            stats_.implied_int, stats_.implied_primal, stats_.implied_dual, obj_int && !near ? "integral" : "not integral",
            near ? " (implied integers only near integers)" : "");
  }
  stats_.rows_after = reduced_.num_rows();
  stats_.cols_after = reduced_.num_cols();
  stats_.nnz_after = reduced_.A.nnz();
  stats_.time = timer.elapsed();
  log.log(2,
          "Presolve details: %d rounds, %lld fixed cols, %lld removed rows, %lld bound changes, %lld coef changes, "
          "%lld parallel rows, %lld parallel cols, %lld dominated cols, %lld dual bounds, %lld aggregations, "
          "%lld substitutions, %lld dual aggregations\n",
          stats_.rounds, stats_.fixed_cols, stats_.removed_rows, stats_.bound_changes, stats_.coef_changes,
          stats_.parallel_rows, stats_.parallel_cols, stats_.dominated, stats_.dual_bounds, stats_.aggregations,
          stats_.substitutions, stats_.dual_aggregations);
  if (opt.substitution && (opt.substitution_implied || opt.substitution_fill > 0)) {
    log.log(2, "Presolve substitutions: %lld implied free by other rows, %lld kept rows grew\n", stats_.subst_implied,
            stats_.subst_fill);
  }
  if (stats_.cost_cancels > 0) {
    log.log(2, "Presolve costs: %lld cancelled to 0 by aggregations and substitutions\n", stats_.cost_cancels);
  }
  if (stats_.subst_kept > 0) {
    log.log(2, "Presolve coefficients: %lld cancelled to within 1e-14 by aggregations and substitutions and kept\n",
            stats_.subst_kept);
  }
  if (stats_.subst_capped > 0) {
    log.log(2, "Presolve coefficients: %lld cancelled to within 1e-9 by aggregations and substitutions and kept "
            "(dropping them relaxed the row beyond 1e-9)\n", stats_.subst_capped);
  }
  if (stats_.subst_exact + stats_.subst_exact_cost > 0) {
    log.log(2, "Presolve coefficients: %lld coefficients and %lld costs cancelled by aggregations and substitutions and "
            "kept as data (MILP_SUBST_EXACT)\n", stats_.subst_exact, stats_.subst_exact_cost);
  }
  if (stats_.copy_diff > 0) {
    log.log(2, "Presolve coefficients: %lld rows, near copies of an equation, replaced by their exact difference from it "
            "(MILP_COPY_DIFF)\n", stats_.copy_diff);
  }
  if (stats_.copy_diff_last > 0) {
    log.log(2, "Presolve coefficients: %lld rows, last-bit copies of an equation, replaced by the one term that they "
            "differ in (MILP_COPY_DIFF_LAST)\n", stats_.copy_diff_last);
  }
  if (stats_.subst_roundoff + stats_.subst_roundoff_value + stats_.subst_roundoff_side > 0) {
    log.log(2, "Presolve coefficients: %lld cancelled by substitutions but for the rounding of the steps before and "
            "dropped, %lld kept at their exact value, %lld sides of rows left with nothing else stored at theirs "
            "(MILP_SUBST_ROUNDOFF)\n", stats_.subst_roundoff, stats_.subst_roundoff_value, stats_.subst_roundoff_side);
  }
  if (stats_.cost_round_cancelled + stats_.cost_round_kept > 0) {
    log.log(2, "Presolve costs: %lld cancelled by the rounding of their steps beyond the 1e-14 band, %lld kept within it "
            "(MILP_COST_CANCEL_ROUND)\n", stats_.cost_round_cancelled, stats_.cost_round_kept);
  }
  if (stats_.free_pivots + stats_.free_pairs > 0) {
    log.log(2, "Presolve free columns: %lld substituted beside an integer column's large coefficient, %lld pairs merged with "
            "costs equal but for rounding (MILP_FREE_COLS)\n", stats_.free_pivots, stats_.free_pairs);
  }
  if (stats_.coef_tight_round > 0) {
    log.log(2, "Presolve coefficients: %lld tightenings a last digit less, not below their gap (MILP_COEF_TIGHT_ROUND)\n",
            stats_.coef_tight_round);
  }
  if (stats_.exact_side_cut + stats_.exact_side_back + stats_.exact_side_kept > 0) {
    log.log(2, "Presolve sides: %lld records cut to the exact rows' after a substitution, %lld sides moved back in, %lld "
            "cancelled coefficients kept at their exact value (MILP_EXACT_SIDE_RECORD)\n", stats_.exact_side_cut,
            stats_.exact_side_back, stats_.exact_side_kept);
  }
  if (stats_.carry_skipped > 0) {
    log.log(2, "Presolve bounds: %lld continuous implied bounds not applied (the row's carry reaches the old bound; "
            "MILP_PRESOLVE_CARRY_GAIN)\n", stats_.carry_skipped);
  }
  if (stats_.probing_lift_carry > 0) {
    log.log(2, "Presolve probing: %lld liftings not applied (the row redundant within its tolerance and carry; "
            "MILP_LIFT_CARRY)\n", stats_.probing_lift_carry);
  }
  if (stats_.parallel_kept > 0) {
    log.log(2, "Presolve parallel rows: %lld pairs with crossed sides kept apart (their exact sides do not cross; "
            "MILP_PARALLEL_CROSS)\n", stats_.parallel_kept);
  }
  if (stats_.parallel_carry > 0) {
    log.log(2, "Presolve parallel rows: %lld sides taken from the dropped row given back their rounding "
            "(MILP_PARALLEL_CARRY)\n", stats_.parallel_carry);
  }
  if (opt.parallel_carry_out) {  // zeros included: the dump survey reads it
    log.log(3, "Presolve parallel rows: %lld given-back sides rounded outward (MILP_PARALLEL_CARRY_OUT)\n",
            stats_.parallel_carry_out);
  }
  if (opt.parallel_equation) {
    log.log(3, "Presolve parallel rows: %lld dropped equations taken at their exact side, %lld pairs kept apart (the "
            "exact side not known; MILP_PARALLEL_EQ)\n", stats_.parallel_equation, stats_.parallel_equation_kept);
  }
  if (stats_.forcing_moved > 0 || stats_.forcing_kept > 0) {
    log.log(2, "Presolve forcing rows: %lld columns fixed off their bound by the slack's price, %lld rows not forced\n",
            stats_.forcing_moved, stats_.forcing_kept);
  }
  if (stats_.forcing_locked > 0) {
    log.log(2, "Presolve forcing rows: %lld not forced, another row pays for the slack (MILP_FORCING_LOCKS)\n",
            stats_.forcing_locked);
  }
  if (opt.forcing_exact) {  // zeros too: a log without the line did not get here
    log.log(stats_.forcing_exact_kept + stats_.forcing_exact_moved > 0 ? 2 : 3,
            "Presolve forcing rows: %lld not forced, %lld priced otherwise for a slack under the rounding of their "
            "activity (MILP_FORCING_EXACT)\n", stats_.forcing_exact_kept, stats_.forcing_exact_moved);
  }
  if (opt.row_infeas_abs) {  // zeros too, as above
    log.log(stats_.row_infeas_abs + stats_.row_infeas_open > 0 ? 2 : 3,
            "Presolve rows missed by less than 1e-6 of their side: %lld infeasible, %lld not proven "
            "(MILP_ROW_INFEAS_ABS)\n", stats_.row_infeas_abs, stats_.row_infeas_open);
  }
  if (opt.implied_margin) {  // zeros too, as above
    log.log(stats_.implied_margin > 0 ? 2 : 3,
            "Presolve propagation: %lld implied bounds not taken at the integer next to them (MILP_IMPLIED_MARGIN)\n",
            stats_.implied_margin);
  }
  if (opt.sparsify) {
    log.log(2, "Presolve sparsify: %lld rows combined, %lld nonzeros removed, %d runs, %lld equations skipped for "
            "variable-bound columns (summed over the runs)\n", stats_.sparsify_rows, stats_.sparsify_removed,
            stats_.sparsify_runs, stats_.sparsify_protected);
    if (opt.sparsify_tol) {
      log.log(2, "Presolve sparsify: %lld combined rows divided (MILP_SPARSIFY_TOL; summed over the runs)\n",
              stats_.sparsify_scaled);
    }
    if (opt.sparsify_parallel) {
      log.log(2, "Presolve sparsify: %lld combinations not made, the new row only round-off; %lld made with every "
              "coefficient kept in e's columns cancelled to within 1e-9 (MILP_SPARSIFY_PARALLEL; summed over the "
              "runs)\n", stats_.sparsify_parallel, stats_.sparsify_parallel_other);
    }
  }
  if (stats_.singleton_carry > 0) {
    log.log(2, "Presolve singleton rows: %lld continuous bounds widened by their sides' rounding (MILP_SINGLETON_CARRY)\n",
            stats_.singleton_carry);
  }
  if (opt.singleton_out) {  // zeros included: the dump survey reads it
    log.log(3, "Presolve singleton rows: %lld continuous bounds rounded outward, %lld columns left open by it "
            "(MILP_SINGLETON_OUT)\n", stats_.singleton_out, stats_.singleton_out_open);
  }
  if (opt.singleton_int) {  // zeros included, as above
    log.log(3, "Presolve singleton rows: %lld on integer columns kept, an end of the domain misses them "
            "(MILP_SINGLETON_INT)\n", stats_.singleton_int);
  }
  if (opt.clique_extension) {
    log.log(2, "Presolve cliques: %lld rows extended, %lld dominated rows, %lld fixed\n", stats_.clique_extended,
            stats_.clique_dominated, stats_.clique_fixed);
  }
  // One presolve's counts (the first such line of a solve is the first presolve's); solve() prints the whole solve's.
  if (stats_.vi.any_merge()) {
    log.log(1, "Presolve variable bounds: %lld rows for %lld more, %lld of binaries for %lld more (MILP_VI_AGG)\n",
            stats_.vi.merged, stats_.vi.rows, stats_.vi.merged_binary, stats_.vi.rows_binary);
  }
  if (stats_.vi.early_merged > 0) {
    log.log(1, "Presolve binary bounds: %lld rows for %lld more, %lld entries fewer (MILP_VI_BINARY_EARLY)\n",
            stats_.vi.early_merged, stats_.vi.early_rows, stats_.vi.early_entries);
  }
  if (stats_.vi.any_prop()) {
    log.log(1, "Presolve variable implications: %lld binaries fixed, %lld integer bounds, %lld of these by the objective; "
            "%lld conflicts (MILP_VI_PROP)\n", stats_.vi.fixed, stats_.vi.bounds, stats_.vi.by_objective,
            stats_.vi.conflicts);
  }
  if (opt.group_prop && stats_.group_runs > 0) {
    log.log(2, "Presolve one-of groups: %lld members fixed, %lld bounds, %lld shaving steps, %d runs\n", stats_.group_fixed,
            stats_.group_bounds, stats_.group_shaved, stats_.group_runs == 99 ? 0 : stats_.group_runs);
  }
  if (stats_.group_tol_kept > 0) {
    log.log(2, "Presolve one-of groups: %lld integer bounds kept within their rows' tolerance (MILP_GROUP_TOL; probes "
            "included)\n", stats_.group_tol_kept);
  }
  if (stats_.side_exact > 0) {
    log.log(2, "Presolve equations: %lld moved to the side nearest their exact side before a substitution or sparsify "
            "(MILP_SIDE_EXACT)\n", stats_.side_exact);
  }
  if (stats_.fix_side_exact > 0) {
    log.log(2, "Presolve sides: %lld rows moved out to their exact sides after a fixing (MILP_FIX_SIDE_EXACT)\n",
            stats_.fix_side_exact);
  }
  if (opt.fixed_side_exact) {
    log.log(2, "Presolve fixed columns: %lld rows moved to their exact sides, %lld by more than 1e-9 of them; %lld "
            "with the carried rounding replaced, %lld with their columns fixed early (MILP_FIXED_SIDE_EXACT)\n",
            stats_.fixed_side_moved, stats_.fixed_side_moved_rel, stats_.fixed_side_carry, stats_.fixed_side_early);
    if (opt.fixed_side_exact >= 2) {
      log.log(2, "Presolve fixed columns: %lld rows changed for the least coefficient of their unfixed columns "
              "(MILP_FIXED_SIDE_EXACT=2)\n", stats_.fixed_side_scaled);
    }
  }
  if (opt.fixed_value_err) {  // zeros included, as singleton_out's
    log.log(3, "Presolve fixed columns: %lld rows' records took the error of a continuous value (MILP_FIXED_VALUE_ERR)\n",
            stats_.fixed_value_err);
  }
  if (opt.coef_err_range) {  // zeros included, as singleton_out's
    log.log(3, "Presolve left-out terms: a row's recorded rounding %lld times less for them (MILP_COEF_ERR_RANGE)\n",
            stats_.coef_err_range);
  }
  if (stats_.prop_side_carry > 0) {
    log.log(2, "Presolve propagation: %lld continuous bounds widened by their sides' rounding (MILP_PROP_SIDE_CARRY)\n",
            stats_.prop_side_carry);
  }
  if (opt.agg_round) {
    log.log(3, "Presolve aggregation: %lld continuous bounds carried over loosened by their rounding (MILP_AGG_ROUND)\n",
            stats_.agg_round);
  }
  if (opt.agg_round && opt.agg_round_exact) {
    log.log(3, "Presolve aggregation: %lld bounds widened otherwise than =1; sides: %lld plain, %lld one ulp out, %lld "
            "by their error bound, %lld by the full widening (MILP_AGG_ROUND=2)\n", stats_.agg_round_vs1,
            stats_.agg_exact_plain, stats_.agg_exact_ulp, stats_.agg_exact_bound, stats_.agg_exact_full);
  }
  if (opt.parcol_round) {
    log.log(3, "Presolve parallel columns: %lld merged continuous bounds widened by their rounding (MILP_PARCOL_ROUND)\n",
            stats_.parcol_round);
  }
  if (opt.dual_bound_err) {
    log.log(3, "Presolve dual bounds changed by the activity's rounding (MILP_DUALBD_ERR): %lld continuous, %lld "
            "integer\n", stats_.dual_bound_err, stats_.dual_bound_err_int);
  }
  if (opt.dominated_carry) {
    log.log(3, "Presolve dominated columns decided otherwise by their rows' rounding (MILP_DOM_CARRY): %lld continuous, "
            "%lld integer\n", stats_.dominated_carry, stats_.dominated_carry_int);
  }
  if (opt.dominated_carry && opt.dominated_carry_round) {
    log.log(3, "Presolve dominated columns decided without their fixed columns' tolerance (MILP_DOM_CARRY_ROUND): %lld "
            "continuous, %lld integer\n", stats_.dominated_carry_round, stats_.dominated_carry_round_int);
  }
  if (stats_.record_sides + stats_.record_sparsify + stats_.record_subst + stats_.record_equation + stats_.record_coef > 0) {
    log.log(2, "Presolve side records: %lld sides stored as recorded; corrected %lld sparsify, %lld substituted, %lld "
            "equation, %lld coefficient (MILP_SIDE_RECORD)\n", stats_.record_sides, stats_.record_sparsify,
            stats_.record_subst, stats_.record_equation, stats_.record_coef);
  }
  if (opt.side_nearest) {
    log.log(2, "Presolve side records: %lld substituted sides stored nearest the exact side (MILP_SIDE_NEAREST)\n",
            stats_.record_nearest);
  }
  if (opt.int_divisors && stats_.int_divisors > 0) {
    log.log(2, "Presolve integer divisors: %lld columns rescaled\n", stats_.int_divisors);
  }
  if (opt.magnitude_guard && (stats_.mag_cross > 0 || log.verbosity() >= 3)) {
    log.log(stats_.mag_cross > 0 ? 2 : 3,
            "Presolve magnitudes: input %.3g, line %.3g, largest reduction %.3g; %lld crossed the line: %lld columns "
            "shifted to a bound, %lld aggregations or substitutions skipped\n",
            stats_.mag_input, stats_.mag_line, stats_.mag_max, stats_.mag_cross, stats_.mag_shifts, stats_.mag_skips);
  }
  const bool pivot_acted = stats_.pivot_skips + stats_.pivot_swaps > 0;
  if (opt.agg_pivot && opt.agg_pivot_bound && (pivot_acted || stats_.pivot_bound_above > 0 || log.verbosity() >= 3)) {
    log.log(pivot_acted || stats_.pivot_bound_above > 0 ? 2 : 3,
            "Presolve threshold pivoting (MILP_AGG_PIVOT=2, error bound): %lld candidates declined (%lld with a factor "
            "within %g), %lld doubleton equations eliminated their other column; %lld accepted above %g (%lld exact "
            "integer relations)\n",
            stats_.pivot_skips, stats_.pivot_bound_below, opt.agg_pivot_max, stats_.pivot_swaps,
            stats_.pivot_bound_above, opt.agg_pivot_max, stats_.pivot_bound_exact);
  } else if (opt.agg_pivot && (pivot_acted || log.verbosity() >= 3)) {
    log.log(pivot_acted ? 2 : 3, "Presolve threshold pivoting (MILP_AGG_PIVOT, factor above %g): %lld candidates declined, %lld doubleton "
            "equations eliminated their other column\n", opt.agg_pivot_max, stats_.pivot_skips, stats_.pivot_swaps);
  }
  if (opt.probing) {
    log.log(2, "Presolve probing: %lld probes, %lld fixed, %lld bounds, %lld equivalences, %lld lifted rows (%lld new "
            "entries), %lld conflicts, %d passes\n", stats_.probes, stats_.probing_fixed, stats_.probing_bounds,
            stats_.probing_equivs, stats_.probing_lifts, stats_.probing_lift_fill, stats_.probing_conflicts,
            stats_.probing_passes);
    if (stats_.lift_sym_looks > 0) {
      log.log(2, "Presolve probing: the liftings of %d passes held against the symmetry, %d cut shorter, work %lld%s "
              "(MILP_LIFT_SYM=%d)\n", stats_.lift_sym_looks, stats_.lift_sym_passes, stats_.lift_sym_work,
              stats_.lift_sym_no_use ? "; no use for it" : "", opt.lift_sym);
    }
    if (opt.probe_exact_bounds && opt.probe_exact_slack != 0) {
      log.log(2, "Presolve probing exact bounds (MILP_PROBE_EXACT_BOUNDS): %lld continuous bounds returned without the "
              "propagation's slack\n", stats_.probing_exact_bounds);
    }
  }
  return st;
}

std::vector<double> Presolver::postsolve(const std::vector<double>& x_reduced, bool exact) const {
  std::vector<double> x(orig_cols_, 0.0), split;
  if (!again_.empty()) {
    split = merged_out_.split(again_[0].postsolve(x_reduced, exact));
  } else if (exact) {
    g_subst_roundoff.fetch_add(1, std::memory_order_relaxed);  // once a point: the innermost presolve counts it
  }
  const std::vector<double>& x_kept = again_.empty() ? x_reduced : split;
  // Near-integral values are not rounded: that could break rows the reduced solution
  // satisfies only thanks to the tiny deviation.
  // Small bound violations are clamped: a derived bound may stand for a row with a large coefficient.
  for (size_t k = 0; k < col_map_.size(); ++k) {
    x[col_map_[k]] = std::min(std::max(x_kept[k], reduced_.col_lb[k]), reduced_.col_ub[k]);
  }
  for (auto it = stack_.rbegin(); it != stack_.rend(); ++it) {
    if (it->other >= 0) {
      // y = x_k + s x_j: x_j in [lb, ub] with x_k = y - s x_j in [olb, oub].
      const double y = x[it->other], s = it->coef;
      double lo = s > 0 ? (y - it->oub) / s : (y - it->olb) / s, hi = s > 0 ? (y - it->olb) / s : (y - it->oub) / s;
      if (it->integer) {
        lo = std::ceil(lo - 1e-9);
        hi = std::floor(hi + 1e-9);
      }
      lo = std::max(lo, it->lb);
      hi = std::min(hi, it->ub);
      double xj = std::isfinite(lo) ? lo : (std::isfinite(hi) ? std::min(hi, 0.0) : 0.0);
      if (lo > hi) xj = std::abs(lo - it->lb) < std::abs(hi - it->ub) ? hi : lo;  // y slightly out of range
      if (it->widened) {
        // parcol_round (T-0545): y may lie up to the widening d outside the exact range [olb, oub] + s [lb, ub].
        // A small miss keeps y (the rows see only y) and goes to the column it moves least: x_j by miss / |s| or
        // x_k by the miss. A larger one (d is 4 ulp of the bounds: 1e-4 at 1e11, beyond any tolerance) puts both
        // columns at their bounds and leaves it in the rows, which hold there when the exact bound does.
        const double xjc = std::min(std::max(xj, it->lb), it->ub);
        const double xk = y - s * xjc;
        const double miss = std::max({it->olb - xk, xk - it->oub, 0.0});
        constexpr double kSplitTol = 5e-7;  // half of postsolve's check (1e-6)
        if (miss / std::max(1.0, std::abs(s)) > kSplitTol) {
          x[it->col] = xjc;
          x[it->other] = std::min(std::max(xk, it->olb), it->oub);
          continue;
        }
        if (std::abs(s) < 1.0) xj = xjc;  // else the split above: x_j off by miss / |s|
      }
      x[it->col] = xj;
      x[it->other] = y - s * xj;
      continue;
    }
    double v = it->rhs;
    if (exact) {
      // v + e = rhs - sum (a_k + low_k) x_k, each product's and sum's rounding in e; then the quotient q by coef, and
      // the remainder of (v + e) - q (coef + coef_low) divided in its turn.
      double e = 0.0;
      for (size_t t = 0; t < it->terms.size(); ++t) {
        const double a = it->terms[t].second, xk = x[it->terms[t].first];
        const double p = a * xk;
        const double s = v - p;
        e += sum_err(v, -p, s) - prod_res(a, xk);
        if (!it->low.empty()) e -= it->low[t] * xk;
        v = s;
      }
      const double q = v / it->coef;
      const double left = std::fma(-q, it->coef, v) + (e - q * it->coef_low);
      x[it->col] = std::min(std::max(q + left / it->coef, it->lb), it->ub);
      continue;
    }
    for (const auto& t : it->terms) v -= t.second * x[t.first];
    x[it->col] = std::min(std::max(v / it->coef, it->lb), it->ub);
  }
  return merged_in_.empty() ? x : merged_in_.split(x);
}

std::vector<double> Presolver::crush(const std::vector<double>& x_orig) const {
  std::vector<double> x = merged_in_.empty() ? x_orig : merged_in_.sum(x_orig);
  for (const Step& st : stack_) {
    if (st.other >= 0) {
      x[st.other] += st.coef * x[st.col];  // merged parallel columns: y = x_k + s x_j
    } else if (st.terms.size() == 1 && st.terms[0].first == st.col) {
      x[st.col] = (x[st.col] - st.rhs) / -st.terms[0].second;  // rescaled integer column: x = r + g x'
    }
  }
  std::vector<double> out(col_map_.size());
  for (size_t k = 0; k < col_map_.size(); ++k) out[k] = x[col_map_[k]];
  return again_.empty() ? out : again_[0].crush(merged_out_.sum(out));
}

bool Presolver::fold_row(std::vector<double>& g, std::vector<double>* reduced_row) const {
  if (!merged_in_.empty() || !merged_out_.empty()) return false;
  long long touched = static_cast<long long>(stack_.size() + col_map_.size());
  // A step's terms are columns that stayed or that later steps took out: from the first step on, each coefficient is
  // complete when its column's step comes.
  for (const Step& s : stack_) {
    const double c = g[static_cast<size_t>(s.col)];
    if (c == 0.0) continue;
    g[static_cast<size_t>(s.col)] = 0.0;  // before the terms: a rescaled or shifted column is its own term
    if (s.other >= 0) continue;           // merged columns: see the header
    for (const auto& [j, a] : s.terms) g[static_cast<size_t>(j)] -= c * (a / s.coef);
    touched += static_cast<long long>(s.terms.size());
  }
  reduced_row->resize(col_map_.size());
  for (size_t k = 0; k < col_map_.size(); ++k) (*reduced_row)[k] = g[static_cast<size_t>(col_map_[k])];
  work::add(touched);
  return true;
}

Presolver::DefinedIntegers Presolver::defined_integers(long long work_limit, double seconds) const {
  // Items merged as read: the steps are the merged input's, whose columns the sums are over. Merged once more behind the
  // presolve: the second pass has steps and reduced columns of its own.
  if (!again_.empty()) return again_[0].defined_integers(work_limit, seconds);
  DefinedIntegers res;
  const Timer timer;
  const long long begin = static_cast<long long>(orig_cols_) + static_cast<long long>(stack_.size());
  if (begin > work_limit || !(seconds > 0.0) || interrupted_or_expired()) {
    res.stopped = true;
    return res;
  }
  res.work = begin;

  // Each column as a sum of reduced columns. A step's terms are columns that stayed or that later steps took out, so the
  // walk from the last step to the first has them ready. kept: the reduced column; expr: an entry of sums; bad: neither.
  struct Sum {
    double constant = 0.0;
    std::vector<std::pair<Index, double>> terms;
  };
  constexpr size_t kMaxTerms = 20000;             // of one sum
  constexpr long long kMaxStored = 5000000;       // of all sums together: 80 MB
  constexpr long long kPoll = 100000;             // entries between two looks at the clock
  const size_t n = static_cast<size_t>(orig_cols_), reduced_cols = col_map_.size();
  std::vector<Index> kept(n, -1), expr(n, -1);
  std::vector<char> bad(n, 0);
  for (size_t k = 0; k < reduced_cols; ++k) kept[static_cast<size_t>(col_map_[k])] = static_cast<Index>(k);
  std::vector<Sum> sums;
  std::vector<std::pair<const Step*, size_t>> found;  // the step, its entry of sums
  std::vector<double> acc(reduced_cols, 0.0);
  std::vector<char> in(reduced_cols, 0);
  std::vector<Index> touched;
  long long stored = 0, poll = res.work + kPoll;
  const auto put = [&](Index k, double a) {
    if (!in[static_cast<size_t>(k)]) {
      in[static_cast<size_t>(k)] = 1;
      acc[static_cast<size_t>(k)] = 0.0;
      touched.push_back(k);
    }
    acc[static_cast<size_t>(k)] += a;
  };
  const auto over = [&] { return res.work > work_limit || stored > kMaxStored; };
  for (auto it = stack_.rbegin(); it != stack_.rend() && !over(); ++it) {
    const size_t col = static_cast<size_t>(it->col);
    if (it->other >= 0) {  // merged columns: only x[other] + coef x[col] is a column of the problem behind the step
      bad[col] = bad[static_cast<size_t>(it->other)] = 1;
      continue;
    }
    if (it->coef == 0.0) {
      bad[col] = 1;
      continue;
    }
    Sum s;
    s.constant = it->rhs / it->coef;
    bool ok = true;
    for (const auto& [j, a] : it->terms) {
      ++res.work;
      const size_t from = static_cast<size_t>(j);
      const double f = -a / it->coef;
      if (bad[from]) {
        ok = false;
      } else if (expr[from] >= 0) {
        const Sum& e = sums[static_cast<size_t>(expr[from])];
        s.constant += f * e.constant;
        for (const auto& [k, c] : e.terms) put(k, f * c);
        res.work += static_cast<long long>(e.terms.size());
      } else if (kept[from] >= 0) {
        put(kept[from], f);
      } else {
        ok = false;
      }
      if (touched.size() > kMaxTerms || over()) ok = false;
      if (res.work >= poll) {
        poll = res.work + kPoll;
        if (timer.elapsed() >= seconds || interrupted_or_expired()) {
          res.stopped = true;
          return res;
        }
      }
      if (!ok) break;
    }
    std::sort(touched.begin(), touched.end());
    bool whole = true;
    for (Index k : touched) {
      double& v = acc[static_cast<size_t>(k)];
      const double r = std::round(v);
      if (std::abs(v - r) <= 1e-9 * std::max(1.0, std::abs(r))) v = r;  // the quotients' rounding
      if (v != 0.0) {
        s.terms.push_back({k, v});
        whole = whole && v == r && std::abs(r) < 1e6 && reduced_.is_int[static_cast<size_t>(k)];
      }
      in[static_cast<size_t>(k)] = 0;
    }
    res.work += 2 * static_cast<long long>(touched.size());
    touched.clear();
    bad[col] = !ok;
    if (!ok) continue;
    stored += static_cast<long long>(s.terms.size());
    // Not a fixed column, nor one rescaled in place ({{col, -g}}).
    const bool substituted = !it->terms.empty() && !(it->terms.size() == 1 && it->terms[0].first == it->col);
    if (substituted && whole && orig_is_int_[col] && s.terms.size() >= 2) found.push_back({&*it, sums.size()});
    expr[col] = static_cast<Index>(sums.size());
    sums.push_back(std::move(s));
  }
  res.stopped = over();
  res.found.reserve(found.size());
  for (auto it = found.rbegin(); it != found.rend(); ++it) {
    Sum& s = sums[it->second];
    res.found.push_back({it->first->col, s.constant, it->first->lb, it->first->ub, std::move(s.terms)});
  }
  return res;
}

}  // namespace milp
