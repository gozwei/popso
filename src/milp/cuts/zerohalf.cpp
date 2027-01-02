// Zero-half cuts ({0, 1/2}-Chvatal-Gomory cuts).
//
// Every problem row side whose integer coefficients (and right-hand side, after
// replacing the continuous columns by the bound that relaxes the row) are
// integral, possibly after scaling by a small integer, is written as
// a x <= b over integer x. Each integer column is complemented to its bound
// nearest to the LP value, x = l + x' or x = u - x' with x' >= 0, so the
// complemented LP value d_j = |x_j - bound| is >= 0. For a set S of row sides
// with sum_S b odd, (1/2) sum_S (a x <= b) rounded down is valid, and its
// violation at the LP point is
//     (1 - sum_S slack_i - sum_{j : (sum_S a_ij) odd} d_j) / 2.
// So a cut exists if a combination over GF(2) has odd right-hand side and
// total weight (slacks plus d_j of its odd columns) below 1.
//
// The mod-2 system keeps only row sides with slack < 1 and columns with d_j > 0
// (a column at its bound adds nothing to the weight); identical mod-2 rows keep
// the one with the smallest slack. Then a Gaussian elimination as in Koster,
// Zymolka and Kutschka (2009) and SCIP: columns by decreasing d_j, pivot row
// with the smallest slack among the rows containing the column, which is added
// to the other rows; after every update a row with odd right-hand side and
// weight < 1 - 2 min_violation gives a cut. Rows whose slack reaches the limit
// are dropped. Everything runs under a work budget, in a fixed order
// (deterministic).
//
// MILP_ZH_OVERLAP (off; SepaContext::zh_overlap says where it acts). The elimination adds the pivot row's slack to
// the row's, but a row side that both rows hold leaves their sum: its slack counts twice where it should not count at
// all, and the row is dropped for a slack that the combination does not have. Example: the sides A = -x1 + x2 - x4 <= 0,
// B = -x1 - x3 + 2 x4 <= 0, C = -x1 + 2 x2 + x3 <= 1 over binaries at (.45, .44, .19, .14) have the slacks .15, .36,
// .38. The pivot A turns B and C into A + B and A + C; their sum is charged 1.04 and dropped, but it is B + C with the
// slack .74, and halved and rounded down -x1 + x2 + x4 <= 0, violated by .13.
// With the switch a dropped row that shares a side with its pivot row is looked at once more: the sides of the sum,
// each with its own slack, once. If the sum is odd and light enough it is kept in a list of its own. The list is the
// end of it: no row, pivot, limit or combination of the elimination sees it, so the ordinary cuts are those without
// the switch. After the ordinary cuts its sums are made into cuts, the lightest first, up to the call's usual number of
// cuts, but not from the scaled and rounded sides above: rebuild() adds the model's own rows in integer arithmetic and
// refuses a sum with any coefficient, side or bound that is not exactly an integer, any column that is not an integer
// column, and any value beyond kMaxInt. What it returns is valid for every integer point of the model's rows, whatever
// the slacks were. All visits this takes (list entries, coefficients) are counted, at most a twentieth of the
// elimination's work limit, and returned by work().

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#include "milp/core/interrupt.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

namespace {

std::atomic<int> g_zho_override{-1};
std::atomic<long long> g_zho_stop{-1}, g_zho_polls{0};  // set_zh_overlap_stop
// ZhOverlapCounts, field by field.
constexpr long long ZhOverlapCounts::* kZhoFields[] = {
    &ZhOverlapCounts::loops,    &ZhOverlapCounts::calls,   &ZhOverlapCounts::discarded, &ZhOverlapCounts::shared,
    &ZhOverlapCounts::light,    &ZhOverlapCounts::rebuilt, &ZhOverlapCounts::inexact,   &ZhOverlapCounts::range,
    &ZhOverlapCounts::parity,   &ZhOverlapCounts::left,    &ZhOverlapCounts::stopped,   &ZhOverlapCounts::work,
    &ZhOverlapCounts::kept,     &ZhOverlapCounts::fresh,   &ZhOverlapCounts::selected,  &ZhOverlapCounts::binding,
    &ZhOverlapCounts::end_rows, &ZhOverlapCounts::end_binding};
constexpr size_t kZhoCount = sizeof(kZhoFields) / sizeof(kZhoFields[0]);
static_assert(kZhoCount * sizeof(long long) == sizeof(ZhOverlapCounts));
std::atomic<long long> g_zho[kZhoCount];

constexpr double kMinViolation = 0.05;  // of the zero-half cut in complemented space, before scaling
constexpr double kMaxWeight = 1.0 - 2.0 * kMinViolation;
constexpr double kMaxInt = 1e12;        // larger values are not handled (exactness of doubles)
constexpr int kMaxScale = 16;
constexpr size_t kMaxCombination = 100;  // row sides per cut
constexpr size_t kMaxCutsPerCall = 1000;   // the lightest combinations are kept
constexpr size_t kMaxCombinations = 20000;

// Within rounding error of an integer, for a value that multiplies a column whose values reach `range` in magnitude
// (1 for a side): a row side accepted here keeps round(v) for its coefficients and its side, and a coefficient's
// fraction counts times its column's value, so the fraction times the range must stay at 1e-9. A fraction of a few
// ulp of v is the arithmetic's own round-off (scaling, s x a), at the level of evaluating the term at all, and passes
// at any range. A relative 1e-9 took 99999.99995 as 1e5 and 1.9999999985 as 2: 2 x1 + 2 x2 + 2 x6 + 1.9999999985 x3
// - 2 x4 = 3 halved to x1 + x2 + x6 + x3 - x4 <= 1, which cuts off x3 = x4 = 2e9, x1 + x2 + x6 = 3 (T-0106's
// zerohalf2 at coefficient 2; since v0.5.0, not seen to change an answer; T-0101).
bool integral(double v, double range = 1.0) {
  const double f = std::abs(v - std::round(v));
  return f <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(v) || f * std::max(1.0, range) <= 1e-9;
}

// The largest magnitude column j takes (infinite when a bound is).
double col_range(const MipProblem& p, Index j) { return std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j])); }

// A row side as  sum scale * sign * a_ij x_j <= rhs  (continuous columns replaced by bounds).
struct RowSide {
  Index row;
  double sign;   // +1: row <= ub, -1: -row <= -lb
  double scale;
  double rhs;    // scaled, continuous columns substituted
};

// Integer arithmetic for rebuild(): every value stays within kMaxInt (1e12) in magnitude, so a sum of two is exact in
// 64 bits and every result is exact as a double. False: not an integer, or beyond that.
constexpr long long kMaxExact = static_cast<long long>(kMaxInt);
bool exact_int(double v, long long& r) {
  if (!(std::abs(v) <= kMaxInt) || v != std::floor(v)) return false;
  r = static_cast<long long>(v);
  return true;
}
bool exact_add(long long& a, long long b) {
  a += b;
  return a <= kMaxExact && a >= -kMaxExact;
}
bool exact_mul(long long a, long long b, long long& r) {
  if (a != 0 && std::abs(b) > kMaxExact / std::abs(a)) return false;
  r = a * b;
  return true;
}
// v / 2 rounded down (v & 1 is 1 for every odd v, negative ones too).
long long floor_half(long long v) { return (v - (v & 1)) / 2; }

class ZeroHalfSeparator : public Separator {
 public:
  const char* name() const override { return "zerohalf"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  // MILP_ZH_OVERLAP's visits, or in the cut loop of MILP_ORBIT_PROOF (SepaContext::orbits) the elimination's (0 without
  // both: the ordinary separation is not counted).
  long long work() const override { return extra_work_; }

 private:
  void build(const MipProblem& p);
  // The zero-half cut of the sum of the row sides `sides` (MILP_ZH_OVERLAP), each taken once, in exact integer
  // arithmetic: Made, or why there is none. comp: the bound each column is shifted to (0 lower, 1 upper, -1 none).
  enum class Rebuilt { Made, Inexact, Range, Parity };
  Rebuilt rebuild(const MipProblem& p, const std::vector<Index>& sides, const std::vector<signed char>& comp, Cut& cut);
  long long extra_work_ = 0;
  std::vector<long long> icoef_;  // rebuild(): the sum's coefficients, zero between calls
  std::vector<char> imark_;
  std::vector<Index> icols_;
  // Integer columns, and with MILP_ZH_IMPLINT=1 (off) implied integers with integral bounds (integral in some
  // optimal solution, as the c-MIR and Gomory separators treat them).
  static bool intcol(const MipProblem& p, Index j) {
    if (p.is_int[j]) return true;
    static const bool implied = [] { const char* v = std::getenv("MILP_ZH_IMPLINT"); return v && *v && *v != '0'; }();
    if (!implied || !p.is_implied_int(j)) return false;
    auto ib = [](double b) { return !is_finite(b) || b == std::round(b); };
    return ib(p.col_lb[j]) && ib(p.col_ub[j]);
  }
  bool built_ = false;
  SparseMatrix R_;  // row-wise problem matrix
  std::vector<RowSide> sides_;
};

void ZeroHalfSeparator::build(const MipProblem& p) {
  built_ = true;
  R_ = p.A.transpose();
  const Index m = p.num_rows();
  for (Index i = 0; i < m; ++i) {
    const Index rb = R_.begin(i), re = R_.end(i);
    if (re == rb) continue;
    bool has_int = false;
    for (Index k = rb; k < re; ++k) has_int |= intcol(p, R_.index[k]);
    if (!has_int) continue;
    const bool eq = p.row_lb[i] == p.row_ub[i];
    for (double sign : {1.0, -1.0}) {
      if (eq && sign < 0) break;  // both sides of an equation are the same mod 2
      const double side = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(side)) continue;
      // Right-hand side with continuous columns at the bound that relaxes the row.
      double rhs = side;
      bool ok = true;
      for (Index k = rb; k < re && ok; ++k) {
        const Index j = R_.index[k];
        if (intcol(p, j)) continue;
        const double a = sign * R_.value[k];
        const double bnd = a > 0 ? p.col_lb[j] : p.col_ub[j];
        ok = is_finite(bnd);
        rhs -= a * bnd;
      }
      if (!ok || std::abs(rhs) > kMaxInt) continue;
      for (int s = 1; s <= kMaxScale; ++s) {
        bool good = integral(s * rhs);
        for (Index k = rb; k < re && good; ++k) {
          const Index j = R_.index[k];
          if (!intcol(p, j)) continue;
          const double v = s * R_.value[k];
          good = integral(v, col_range(p, j)) && std::abs(v) <= kMaxInt;
        }
        if (good) {
          sides_.push_back({i, sign, static_cast<double>(s), std::round(s * rhs)});
          break;
        }
      }
    }
  }
}

// The sum of the sides is a x <= b with integers a, b. With x_j = l_j + x'_j or x_j = u_j - x'_j, x' >= 0, it is
// a' x' <= b', and as x' is integral and nonnegative, floor(a' / 2) x' <= floor(b' / 2) holds; b' must be odd, or
// nothing is gained by the rounding. A column without a bound to shift to stays as it is: its value may be negative,
// so its coefficient must be even.
ZeroHalfSeparator::Rebuilt ZeroHalfSeparator::rebuild(const MipProblem& p, const std::vector<Index>& sides,
                                                      const std::vector<signed char>& comp, Cut& cut) {
  icoef_.resize(static_cast<size_t>(p.num_cols()), 0);
  imark_.resize(static_cast<size_t>(p.num_cols()), 0);
  icols_.clear();
  auto run = [&]() -> Rebuilt {
    long long rhs = 0;
    for (Index s : sides) {
      // A cut row (MILP_ZH_CUTROWS), or a row that is integral only after scaling.
      if (s >= static_cast<Index>(sides_.size()) || sides_[s].scale != 1.0) return Rebuilt::Inexact;
      const RowSide& rs = sides_[s];
      long long b = 0;
      if (!exact_int(rs.sign > 0 ? p.row_ub[rs.row] : -p.row_lb[rs.row], b)) return Rebuilt::Inexact;
      if (!exact_add(rhs, b)) return Rebuilt::Range;
      for (Index k = R_.begin(rs.row); k < R_.end(rs.row); ++k) {
        const Index j = R_.index[k];
        long long a = 0;
        if (!p.is_int[j] || !exact_int(rs.sign * R_.value[k], a)) return Rebuilt::Inexact;
        if (!imark_[j]) imark_[j] = 1, icols_.push_back(j);
        if (!exact_add(icoef_[j], a)) return Rebuilt::Range;
      }
    }
    for (Index j : icols_) {
      const long long a = icoef_[j];
      if (a == 0) continue;
      if (comp[j] < 0) {
        if (a & 1) return Rebuilt::Parity;
        continue;
      }
      long long bound = 0, t = 0;
      if (!exact_int(comp[j] == 0 ? p.col_lb[j] : p.col_ub[j], bound)) return Rebuilt::Inexact;
      if (!exact_mul(a, bound, t) || !exact_add(rhs, -t)) return Rebuilt::Range;
    }
    if (!(rhs & 1)) return Rebuilt::Parity;
    rhs = floor_half(rhs);
    long long least = kMaxExact, most = 0;
    for (Index j : icols_) {
      const long long a = icoef_[j];
      if (a == 0) continue;
      long long q = a / 2;  // even where there is no shift
      if (comp[j] >= 0) {
        // q x' <= ... with x' = x - l, or x' = u - x (coefficient -a), back in x.
        q = comp[j] == 0 ? floor_half(a) : -floor_half(-a);
        const long long bound = static_cast<long long>(comp[j] == 0 ? p.col_lb[j] : p.col_ub[j]);  // integral (above)
        long long t = 0;
        if (!exact_mul(q, bound, t) || !exact_add(rhs, t)) return Rebuilt::Range;
      }
      if (q == 0) continue;
      least = std::min(least, std::abs(q)), most = std::max(most, std::abs(q));
      cut.idx.push_back(j), cut.val.push_back(static_cast<double>(q));
    }
    if (cut.idx.empty()) return Rebuilt::Parity;  // no cut: nothing is concluded from it
    // The pool moves coefficients below a millionth of the largest into the side, in doubles and at a bound that is
    // not checked here.
    if (least * 1000000 < most) return Rebuilt::Range;
    cut.rhs = static_cast<double>(rhs);
    cut.origin = kZhOverlapOrigin;
    return Rebuilt::Made;
  };
  const Rebuilt r = run();
  for (Index j : icols_) icoef_[j] = 0, imark_[j] = 0;
  return r;
}

// A row of the mod-2 system.
struct Mod2Row {
  std::vector<Index> cols;  // sorted column ids of the system with odd coefficient
  std::vector<Index> comb;  // sorted side ids
  double slack;
  bool odd;
  bool active;
};

// Symmetric difference of two sorted vectors into `out`.
void sym_diff(const std::vector<Index>& a, const std::vector<Index>& b, std::vector<Index>& out) {
  out.clear();
  size_t i = 0, k = 0;
  while (i < a.size() && k < b.size()) {
    if (a[i] < b[k]) {
      out.push_back(a[i++]);
    } else if (b[k] < a[i]) {
      out.push_back(b[k++]);
    } else {
      ++i, ++k;
    }
  }
  out.insert(out.end(), a.begin() + static_cast<std::ptrdiff_t>(i), a.end());
  out.insert(out.end(), b.begin() + static_cast<std::ptrdiff_t>(k), b.end());
}

void ZeroHalfSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  extra_work_ = 0;
  if (!built_) build(p);
  const Index n = p.num_cols();
  const double* x = ctx.x;

  // MILP_ZH_CUTROWS=1 (off): the cut rows of the LP are row sides too, so that a cut can build on the cuts of
  // earlier rounds (with the problem's rows alone every cut has rank 1 and the loop stalls after a round:
  // net12, 70.27 -> 70.61; zero-half cuts of higher rank are known to reach a far stronger bound).
  // Each as the problem rows: continuous columns at the bound that relaxes the row, integral after a small
  // scale. Their integer coefficients are kept here (xidx / xval, already scaled and rounded).
  static const bool cut_rows = [] { const char* v = std::getenv("MILP_ZH_CUTROWS"); return v && *v && *v != '0'; }();
  std::vector<Index> xstart{0}, xidx;
  std::vector<double> xval, xrhs;
  if (cut_rows) {
    const DualSimplex& lp = ctx.lp;
    const SparseMatrix& At = lp.scaled_row_matrix();
    for (Index i = ctx.num_problem_rows; i < lp.num_rows(); ++i) {
      const double us = lp.row_unscale(i);
      const Index rb = At.begin(i), re = At.end(i);
      for (double sign : {1.0, -1.0}) {
        // The row's sides from its logical's bounds: s = -a x in [-ub, -lb] (scaled by the row's scale).
        const double side = sign > 0 ? -lp.col_lower(n + i) * us : lp.col_upper(n + i) * us;
        if (!is_finite(side)) continue;
        double rhs = side;
        bool ok = true, has_int = false;
        for (Index k = rb; k < re && ok; ++k) {
          const Index j = At.index[k];
          if (intcol(p, j)) {
            has_int = true;
            continue;
          }
          const double a = sign * At.value[k] * us;
          const double bnd = a > 0 ? p.col_lb[j] : p.col_ub[j];
          ok = is_finite(bnd);
          rhs -= a * bnd;
        }
        if (!ok || !has_int || std::abs(rhs) > kMaxInt) continue;
        for (int sc = 1; sc <= kMaxScale; ++sc) {
          bool good = integral(sc * rhs);
          for (Index k = rb; k < re && good; ++k) {
            if (!intcol(p, At.index[k])) continue;
            const double v = sc * At.value[k] * us;
            good = integral(v, col_range(p, At.index[k])) && std::abs(v) <= kMaxInt;
          }
          if (!good) continue;
          for (Index k = rb; k < re; ++k) {
            if (!intcol(p, At.index[k])) continue;
            xidx.push_back(At.index[k]);
            xval.push_back(std::round(sc * sign * At.value[k] * us));
          }
          xstart.push_back(static_cast<Index>(xidx.size()));
          xrhs.push_back(std::round(sc * rhs));
          break;
        }
      }
    }
  }
  const Index ns0 = static_cast<Index>(sides_.size()), ns = ns0 + static_cast<Index>(xrhs.size());
  if (ns == 0) return;
  auto side_rhs = [&](Index s) { return s < ns0 ? sides_[s].rhs : xrhs[s - ns0]; };
  // fn(j, a) for the integer columns of side s with their integral coefficients.
  auto for_side = [&](Index s, auto&& fn) {
    if (s < ns0) {
      const RowSide& rs = sides_[s];
      for (Index k = R_.begin(rs.row); k < R_.end(rs.row); ++k) {
        const Index j = R_.index[k];
        if (intcol(p, j)) fn(j, std::round(rs.scale * rs.sign * R_.value[k]));
      }
    } else {
      for (Index k = xstart[s - ns0]; k < xstart[s - ns0 + 1]; ++k) fn(xidx[k], xval[k]);
    }
  };

  // Complementation: bound used per integer column (0: lower, 1: upper, -1: none) and d_j.
  std::vector<signed char> comp(n, -1);
  std::vector<double> d(n, 0.0);
  for (Index j = 0; j < n; ++j) {
    if (!intcol(p, j)) continue;
    const bool fl = is_finite(p.col_lb[j]) && std::abs(p.col_lb[j]) <= kMaxInt;
    const bool fu = is_finite(p.col_ub[j]) && std::abs(p.col_ub[j]) <= kMaxInt;
    if (fl && (!fu || x[j] - p.col_lb[j] <= p.col_ub[j] - x[j])) {
      comp[j] = 0, d[j] = std::max(0.0, x[j] - p.col_lb[j]);
    } else if (fu) {
      comp[j] = 1, d[j] = std::max(0.0, p.col_ub[j] - x[j]);
    }
  }
  constexpr double kZero = 1e-6;
  std::vector<Index> sys_col(n, -1);  // column of the mod-2 system, by decreasing d
  std::vector<Index> col_of;          // system column -> problem column
  {
    std::vector<Index> order;
    for (Index j = 0; j < n; ++j) {
      if (comp[j] >= 0 ? d[j] > kZero : intcol(p, j)) order.push_back(j);
    }
    // Columns without a bound are kept with "infinite" weight (their odd sums cannot be rounded).
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
      const double da = comp[a] >= 0 ? d[a] : kInf, db = comp[b] >= 0 ? d[b] : kInf;
      return da > db;
    });
    for (Index j : order) sys_col[j] = static_cast<Index>(col_of.size()), col_of.push_back(j);
  }
  auto col_weight = [&](Index c) {
    const Index j = col_of[c];
    return comp[j] >= 0 ? d[j] : kInf;
  };

  // Mod-2 rows of the row sides with slack below the limit.
  std::vector<Mod2Row> rows;
  std::vector<double> side_slack;  // MILP_ZH_OVERLAP: each side's own slack
  if (ctx.zh_overlap) side_slack.assign(static_cast<size_t>(ns), kInf);
  for (Index s = 0; s < ns; ++s) {
    const double srhs = side_rhs(s);
    double act = 0.0, parity_rhs = srhs;
    Mod2Row r;
    bool ok = true;
    for_side(s, [&](Index j, double a) {
      act += a * x[j];
      if (comp[j] >= 0) {
        const double bnd = comp[j] == 0 ? p.col_lb[j] : p.col_ub[j];
        const double t = a * bnd;
        ok = ok && std::abs(t) <= kMaxInt;
        parity_rhs -= t;
      }
      if (std::fmod(std::abs(a), 2.0) == 1.0 && sys_col[j] >= 0) r.cols.push_back(sys_col[j]);
    });
    if (!ok) continue;
    r.slack = std::max(0.0, srhs - act);
    if (ctx.zh_overlap) side_slack[s] = r.slack;
    if (r.slack >= kMaxWeight) continue;
    r.odd = std::fmod(std::abs(parity_rhs), 2.0) == 1.0;
    if (r.cols.empty() && !r.odd) continue;
    std::sort(r.cols.begin(), r.cols.end());
    r.comb = {s};
    r.active = true;
    rows.push_back(std::move(r));
  }
  if (rows.empty()) return;
  // Identical mod-2 rows: keep the smallest slack.
  {
    std::vector<size_t> ord(rows.size());
    std::iota(ord.begin(), ord.end(), size_t{0});
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
      if (rows[a].odd != rows[b].odd) return rows[a].odd < rows[b].odd;
      if (rows[a].cols != rows[b].cols) return rows[a].cols < rows[b].cols;
      if (rows[a].slack != rows[b].slack) return rows[a].slack < rows[b].slack;
      return a < b;
    });
    std::vector<char> keep(rows.size(), 0);
    for (size_t t = 0; t < ord.size(); ++t) {
      keep[ord[t]] = t == 0 || rows[ord[t]].odd != rows[ord[t - 1]].odd || rows[ord[t]].cols != rows[ord[t - 1]].cols;
    }
    size_t w = 0;
    for (size_t k = 0; k < rows.size(); ++k) {
      if (!keep[k]) continue;
      if (w != k) rows[w] = std::move(rows[k]);
      ++w;
    }
    rows.resize(w);
  }

  std::vector<std::pair<double, std::vector<Index>>> combos;  // (weight, sides)
  auto weight = [&](const Mod2Row& r) {
    double w = r.slack;
    for (Index c : r.cols) w += col_weight(c);
    return w;
  };
  auto check = [&](const Mod2Row& r) {
    if (!r.odd) return;
    const double w = weight(r);
    if (w < kMaxWeight) combos.emplace_back(w, r.comb);
  };
  for (const Mod2Row& r : rows) check(r);

  // Gaussian elimination over the columns by decreasing d_j.
  const Index ncols = static_cast<Index>(col_of.size());
  std::vector<std::vector<Index>> col_rows(ncols);
  for (Index r = 0; r < static_cast<Index>(rows.size()); ++r) {
    for (Index c : rows[r].cols) col_rows[c].push_back(r);
  }
  const long long nnz = static_cast<long long>(p.A.index.size());
  long long work = 0;
  const long long work_limit = std::clamp<long long>(20 * nnz, 1000000LL, 50000000LL);
  std::vector<Index> tmp, cand;
  // MILP_ZH_OVERLAP: called for a row and its pivot row where the elimination drops the row, before they are combined
  // (only the row's slack is the sum's already, and is not read).
  // The sums it keeps are all different, and none is among combos: the rows' sets of sides stay linearly independent
  // over GF(2), and a dropped row changes no more and is never a pivot.
  std::vector<std::pair<double, std::vector<Index>>> lost;  // (weight, sides)
  std::vector<Index> lost_sides;
  const long long extra_limit = work_limit / 20;
  long long extra = 0;
  ZhOverlapCounts zho;
  auto look_again = [&](const Mod2Row& a, const Mod2Row& b) {
    ++zho.discarded;
    const size_t both = a.comb.size() + b.comb.size();
    if (extra + 2 * static_cast<long long>(both) > extra_limit) {
      ++zho.left;
      return;
    }
    extra += static_cast<long long>(both);
    sym_diff(a.comb, b.comb, lost_sides);
    if (lost_sides.size() == both) return;  // no side in both rows: the slack is the sum's
    ++zho.shared;
    if (a.odd == b.odd || lost_sides.size() > kMaxCombination) return;
    extra += static_cast<long long>(lost_sides.size());
    double w = 0.0;
    for (Index s : lost_sides) w += side_slack[s];
    // The columns odd in the sum, the largest weights first.
    size_t i = 0, k = 0;
    while (w < kMaxWeight && (i < a.cols.size() || k < b.cols.size())) {
      if (++extra > extra_limit) {
        --extra, ++zho.left;
        return;
      }
      if (k == b.cols.size() || (i < a.cols.size() && a.cols[i] < b.cols[k])) {
        w += col_weight(a.cols[i++]);
      } else if (i == a.cols.size() || b.cols[k] < a.cols[i]) {
        w += col_weight(b.cols[k++]);
      } else {
        ++i, ++k;
      }
    }
    if (w >= kMaxWeight) return;
    ++zho.light;
    lost.emplace_back(w, lost_sides);
  };
  for (Index c = 0; c < ncols && work < work_limit && combos.size() < kMaxCombinations; ++c) {
    cand.clear();
    for (Index r : col_rows[c]) {
      const Mod2Row& row = rows[r];
      if (row.active && std::binary_search(row.cols.begin(), row.cols.end(), c)) cand.push_back(r);
    }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    col_rows[c].clear();
    work += static_cast<long long>(cand.size());
    if (cand.empty()) continue;
    Index piv = cand[0];
    for (Index r : cand) {
      const Mod2Row &a = rows[r], &b = rows[piv];
      if (a.slack < b.slack || (a.slack == b.slack && a.cols.size() < b.cols.size())) piv = r;
    }
    const Mod2Row& pr = rows[piv];
    for (Index r : cand) {
      if (r == piv) continue;
      Mod2Row& row = rows[r];
      row.slack += pr.slack;
      if (row.slack >= kMaxWeight) {
        row.active = false;
        if (ctx.zh_overlap) look_again(row, pr);
        continue;
      }
      sym_diff(row.cols, pr.cols, tmp);
      work += static_cast<long long>(row.cols.size() + pr.cols.size());
      // New columns of the row are registered in their occurrence lists.
      for (Index k : tmp) {
        if (!std::binary_search(row.cols.begin(), row.cols.end(), k)) col_rows[k].push_back(r);
      }
      row.cols.swap(tmp);
      sym_diff(row.comb, pr.comb, tmp);
      row.comb.swap(tmp);
      row.odd = row.odd != pr.odd;
      if (row.comb.size() > kMaxCombination) {
        row.active = false;
        continue;
      }
      check(row);
    }
    rows[piv].active = false;
  }
  if (ctx.orbits) extra_work_ = work;
  // MILP_ZH_OVERLAP, after the ordinary cuts: the sums kept by look_again as cuts, the lightest first, in the room
  // that `used` combinations leave.
  auto add_lost = [&](size_t used) {
    const size_t first = out.size(), room = kMaxCutsPerCall - std::min(used, kMaxCutsPerCall);
    long long sort_cost = 0;
    for (size_t k = lost.size(); k > 1; k /= 2) sort_cost += static_cast<long long>(lost.size());
    if (extra + sort_cost > extra_limit) {
      zho.left += static_cast<long long>(lost.size());
      lost.clear();
    }
    extra += lost.empty() ? 0 : sort_cost;
    std::stable_sort(lost.begin(), lost.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t k = 0; k < lost.size(); ++k) {
      if (zh_overlap_stopped()) {  // none of them
        out.erase(out.begin() + static_cast<std::ptrdiff_t>(first), out.end());
        zho.stopped = 1, zho.rebuilt = 0;
        break;
      }
      const std::vector<Index>& sides = lost[k].second;
      long long cost = static_cast<long long>(sides.size());
      for (Index s : sides) {
        // Each coefficient added up, then the sum's columns shifted and halved.
        if (s < ns0) cost += 3 * static_cast<long long>(R_.end(sides_[s].row) - R_.begin(sides_[s].row));
      }
      if (out.size() - first >= room || extra + cost > extra_limit) {
        zho.left += static_cast<long long>(lost.size() - k);
        break;
      }
      extra += cost;
      Cut cut;
      switch (rebuild(p, sides, comp, cut)) {
        case Rebuilt::Made: ++zho.rebuilt, out.push_back(std::move(cut)); break;
        case Rebuilt::Inexact: ++zho.inexact; break;
        case Rebuilt::Range: ++zho.range; break;
        case Rebuilt::Parity: ++zho.parity; break;
      }
    }
    zho.calls = 1, zho.work = extra;
    add_zh_overlap_counts(zho);
    extra_work_ = extra;
  };
  if (combos.empty()) {
    if (ctx.zh_overlap) add_lost(0);
    return;
  }
  std::sort(combos.begin(), combos.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  combos.erase(std::unique(combos.begin(), combos.end(),
                           [](const auto& a, const auto& b) { return a.second == b.second; }),
               combos.end());
  std::stable_sort(combos.begin(), combos.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  if (combos.size() > kMaxCutsPerCall) combos.resize(kMaxCutsPerCall);

  // Cuts in the original space.
  std::vector<double> coef(n, 0.0);
  std::vector<char> mark(n, 0);
  std::vector<Index> touched;
  for (const auto& [w, comb] : combos) {
    touched.clear();
    double rhs = 0.0;
    for (Index s : comb) {
      rhs += side_rhs(s);
      for_side(s, [&](Index j, double a) {
        if (!mark[j]) mark[j] = 1, touched.push_back(j);
        coef[j] += a;
      });
    }
    // Complement, check the parity, halve and round down, complement back.
    bool ok = true;
    for (Index j : touched) {
      const double a = coef[j];
      if (a == 0.0) continue;
      if (comp[j] == 0) {
        rhs -= a * p.col_lb[j];
      } else if (comp[j] == 1) {
        rhs -= a * p.col_ub[j];
      } else if (std::fmod(std::abs(a), 2.0) != 0.0) {
        ok = false;
      }
    }
    ok = ok && std::abs(rhs) <= kMaxInt && std::fmod(std::abs(rhs), 2.0) == 1.0;
    Cut cut;
    if (ok) {
      cut.origin = "zerohalf";
      double crhs = (rhs - 1.0) / 2.0;
      for (Index j : touched) {
        const double a = coef[j];
        if (a == 0.0) continue;
        if (comp[j] == 0) {
          const double q = std::floor(a / 2.0);  // q x' with x' = x - l
          if (q != 0.0) cut.idx.push_back(j), cut.val.push_back(q);
          crhs += q * p.col_lb[j];
        } else if (comp[j] == 1) {
          const double q = std::floor(-a / 2.0);  // q x' with x' = u - x
          if (q != 0.0) cut.idx.push_back(j), cut.val.push_back(-q);
          crhs -= q * p.col_ub[j];
        } else {
          cut.idx.push_back(j), cut.val.push_back(a / 2.0);
        }
      }
      cut.rhs = crhs;
    }
    for (Index j : touched) coef[j] = 0.0, mark[j] = 0;
    if (ok && !cut.idx.empty()) out.push_back(std::move(cut));
  }
  if (ctx.zh_overlap) add_lost(combos.size());
}

}  // namespace

std::unique_ptr<Separator> make_zerohalf_separator() { return std::make_unique<ZeroHalfSeparator>(); }

bool zh_overlap_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_ZH_OVERLAP");
    return v && *v && *v != '0';
  }();
  const int o = g_zho_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_zh_overlap(int mode) { g_zho_override.store(mode, std::memory_order_relaxed); }

bool zh_overlap_cut(const Cut& c) { return std::strcmp(c.origin, kZhOverlapOrigin) == 0; }

bool zh_overlap_stopped() {
  if (interrupted_or_expired()) return true;
  const long long at = g_zho_stop.load(std::memory_order_relaxed);
  return at >= 0 && g_zho_polls.fetch_add(1, std::memory_order_relaxed) >= at;
}

void set_zh_overlap_stop(long long k) {
  g_zho_polls.store(0, std::memory_order_relaxed);
  g_zho_stop.store(k, std::memory_order_relaxed);
}

ZhOverlapCounts zh_overlap_counts() {
  ZhOverlapCounts c;
  for (size_t k = 0; k < kZhoCount; ++k) c.*kZhoFields[k] = g_zho[k].load(std::memory_order_relaxed);
  return c;
}

void add_zh_overlap_counts(const ZhOverlapCounts& c) {
  for (size_t k = 0; k < kZhoCount; ++k) {
    if (c.*kZhoFields[k] != 0) g_zho[k].fetch_add(c.*kZhoFields[k], std::memory_order_relaxed);
  }
}

}  // namespace milp
