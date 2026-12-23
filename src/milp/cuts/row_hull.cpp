#include "milp/cuts/row_hull.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <utility>

namespace milp {

namespace {

constexpr double kUnit = 0x1p-53;    // rounding unit of double
constexpr double kExact = 0x1p52;    // integers up to here add and multiply exactly
constexpr int kMaxDim = HullRow::kMaxClasses + 1;

std::atomic<int> g_mode{-1};
std::atomic<long long> g_sides[HullRow::kMaxClasses + 1];
std::atomic<long long> g_patterns{0}, g_points{0}, g_lps{0}, g_cuts{0}, g_final{0}, g_work{0};

bool integral(double v) { return v == std::round(v); }

// The row's activity at integer points, with a bound on its rounding error (0 for integral data).
struct Activity {
  const HullRow& r;
  int k;
  bool exact = true;
  explicit Activity(const HullRow& row) : r(row), k(static_cast<int>(row.c.size())) {
    for (double c : r.c) exact = exact && integral(c);
  }
  double at(const double* y) const {
    double v = 0.0;
    for (int i = 0; i < k; ++i) v += r.c[static_cast<size_t>(i)] * y[i];
    return v;
  }
  // Bounds the error of at(y) and of its difference to b.
  double error(double v) const { return exact && v <= kExact ? 0.0 : 2.0 * (k + 2) * kUnit * (v + std::abs(r.b)); }
  bool covers(double v) const { return v + error(v) >= r.b - (r.slack ? 0.0 : r.tol); }
  bool fits(double v) const { return v - error(v) <= r.b + r.tol; }
};

}  // namespace

int row_hull_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_ROW_HULL");
    return v && *v ? std::atoi(v) : 1;  // 1 by default since T-0993
  }();
  const int o = g_mode.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void set_row_hull(int mode) { g_mode.store(mode, std::memory_order_relaxed); }

bool hull_points(const HullRow& row, double max_box, HullPoints& out) {
  out = HullPoints{};
  const int k = static_cast<int>(row.c.size());
  if (k < 1 || k > HullRow::kMaxClasses || !std::isfinite(row.b) || !(row.b > 0.0)) return false;
  const Activity act(row);
  // The box: beyond n_i the class alone covers the row (cover), or no longer fits it (pack).
  std::array<double, kMaxDim> n{}, y{};
  double box = 1.0;
  for (int i = 0; i < k; ++i) {
    const double c = row.c[static_cast<size_t>(i)];
    if (!(c > 0.0) || !std::isfinite(c)) return false;
    double t = std::floor(row.b / c);
    if (!(t < max_box)) t = max_box;  // refused below, unless the class' own bound is smaller
    if (row.cover) {
      while (t > 0.0 && act.covers(c * (t - 1.0))) t -= 1.0;
      while (!act.covers(c * t) && t <= max_box) t += 1.0;
    } else {
      while (act.fits(c * (t + 1.0)) && t <= max_box) t += 1.0;
      while (t > 0.0 && !act.fits(c * t)) t -= 1.0;
    }
    t = std::min(t, row.ub[static_cast<size_t>(i)]);
    if (!(t >= 1.0)) return false;
    n[static_cast<size_t>(i)] = t;
    box *= t + 1.0;
  }
  if (!(box <= max_box)) return false;
  if (!row.cover && act.fits(act.at(n.data()))) return false;  // redundant
  // The points of one line along the class with the most values are found at once.
  int last = 0;
  for (int i = 1; i < k; ++i) {
    if (n[static_cast<size_t>(i)] > n[static_cast<size_t>(last)]) last = i;
  }
  const double cl = row.c[static_cast<size_t>(last)], nl = n[static_cast<size_t>(last)];
  out.dim = k + (row.slack ? 1 : 0);
  auto push = [&](double slack) {
    out.pt.insert(out.pt.end(), y.begin(), y.begin() + k);
    if (row.slack) out.pt.push_back(slack);
  };
  auto need = [&](double v) { return std::max(0.0, (row.b - v) - act.error(v)); };  // the slack at activity v, rounded down
  y.fill(0.0);
  for (;;) {
    y[static_cast<size_t>(last)] = 0.0;
    const double v0 = act.at(y.data());
    if (row.cover) {
      double t = std::clamp(std::ceil((row.b - v0) / cl), 0.0, nl);
      while (t > 0.0 && act.covers(v0 + cl * (t - 1.0))) t -= 1.0;
      while (t < nl && !act.covers(v0 + cl * t)) t += 1.0;
      const bool cov = act.covers(v0 + cl * t);
      y[static_cast<size_t>(last)] = t;
      if (cov) {
        bool minimal = true;
        for (int i = 0; i < k && minimal; ++i) {
          if (i == last || y[static_cast<size_t>(i)] == 0.0) continue;
          minimal = !act.covers(v0 + cl * t - row.c[static_cast<size_t>(i)]);
        }
        if (minimal) push(0.0);
      }
      if (row.slack) {
        const double hi = cov ? t - 1.0 : t;  // the points 0 .. hi of the line need the slack part
        if (hi >= 0.0) {
          y[static_cast<size_t>(last)] = 0.0;
          push(need(v0));
        }
        if (hi >= 1.0) {
          y[static_cast<size_t>(last)] = hi;
          push(need(v0 + cl * hi));
        }
      }
    } else if (act.fits(v0)) {
      double t = std::clamp(std::floor((row.b - v0) / cl), 0.0, nl);
      while (t < nl && act.fits(v0 + cl * (t + 1.0))) t += 1.0;
      while (t > 0.0 && !act.fits(v0 + cl * t)) t -= 1.0;
      y[static_cast<size_t>(last)] = t;
      bool maximal = true;
      for (int i = 0; i < k && maximal; ++i) {
        if (i == last || y[static_cast<size_t>(i)] >= n[static_cast<size_t>(i)]) continue;
        maximal = !act.fits(v0 + cl * t + row.c[static_cast<size_t>(i)]);
      }
      if (maximal) push(0.0);
    }
    int i = 0;
    for (; i < k; ++i) {
      if (i == last) continue;
      if ((y[static_cast<size_t>(i)] += 1.0) <= n[static_cast<size_t>(i)]) break;
      y[static_cast<size_t>(i)] = 0.0;
    }
    if (i == k) break;
  }
  if (out.pt.empty()) return false;
  out.scale.assign(static_cast<size_t>(out.dim), 0.0);
  for (int i = 0; i < k; ++i) out.scale[static_cast<size_t>(i)] = n[static_cast<size_t>(i)];
  if (row.slack) out.scale[static_cast<size_t>(k)] = row.b;
  return true;
}

bool hull_separate(const HullRow& row, const HullPoints& P, const double* y, double min_violation, HullCut& out,
                   long long* work, bool safe) {
  const int d = P.dim, k = static_cast<int>(row.c.size());
  const size_t np = P.count();
  if (np == 0 || d > kMaxDim) return false;
  // The LP over pi in coordinates scaled to [0, 1]:
  //   cover: min pi y : pi p >= 1 for all p, pi >= 0;   pack: max pi y : pi p <= 1, pi >= 0.
  // Its dual, max (min) sum_p l_p : sum_p l_p p <= (>=) y, l >= 0, has d rows: primal simplex with an explicit
  // inverse, the points priced from the list. The start is feasible: the slacks (cover), or the points n_i e_i on the
  // axes, which fit the row (pack). y is moved up a little: a class at 0 in the LP point then gets the smallest
  // (largest) coefficient that the others leave it, and the right-hand sides are not 0.
  std::array<double, kMaxDim> rhs{}, pi{}, xb{}, cb{}, dir{};
  std::array<std::array<double, kMaxDim>, kMaxDim> inv{};
  for (int i = 0; i < d; ++i) {
    const size_t u = static_cast<size_t>(i);
    rhs[u] = std::max(0.0, y[i]) / P.scale[u] + 1e-7 * (1.0 + 0.13 * i);
    inv[u][u] = 1.0, xb[u] = rhs[u];
    cb[u] = row.cover ? 0.0 : 1.0;
  }
  const double sg = row.cover ? 1.0 : -1.0;
  const int max_iter = 60 * d;
  long long touched = 0;
  bool optimal = false;
  for (int it = 0; it < max_iter; ++it) {
    for (int i = 0; i < d; ++i) {
      double v = 0.0;
      for (int r = 0; r < d; ++r) v += cb[static_cast<size_t>(r)] * inv[static_cast<size_t>(r)][static_cast<size_t>(i)];
      pi[static_cast<size_t>(i)] = v;
    }
    std::array<double, kMaxDim> w{};
    for (int i = 0; i < d; ++i) w[static_cast<size_t>(i)] = pi[static_cast<size_t>(i)] / P.scale[static_cast<size_t>(i)];
    // Entering column: the most violated point, or the slack of a negative pi.
    double best = 1e-9;
    long long enter = -1;
    const double* q = P.pt.data();
    for (size_t t = 0; t < np; ++t, q += d) {
      double v = 0.0;
      for (int i = 0; i < d; ++i) v += w[static_cast<size_t>(i)] * q[i];
      const double gain = sg * (1.0 - v);
      if (gain > best) best = gain, enter = static_cast<long long>(t);
    }
    touched += static_cast<long long>(np) * d;
    int neg = -1;
    for (int i = 0; i < d; ++i) {
      if (-pi[static_cast<size_t>(i)] > best) best = -pi[static_cast<size_t>(i)], neg = i;
    }
    if (enter < 0 && neg < 0) {
      optimal = true;
      break;
    }
    std::array<double, kMaxDim> col{};
    if (neg >= 0) {
      col[static_cast<size_t>(neg)] = sg;
    } else {
      const double* pt = P.pt.data() + static_cast<size_t>(enter) * static_cast<size_t>(d);
      for (int i = 0; i < d; ++i) col[static_cast<size_t>(i)] = pt[i] / P.scale[static_cast<size_t>(i)];
    }
    int leave = -1;
    double theta = kInf;
    for (int r = 0; r < d; ++r) {
      const size_t u = static_cast<size_t>(r);
      double v = 0.0;
      for (int i = 0; i < d; ++i) v += inv[u][static_cast<size_t>(i)] * col[static_cast<size_t>(i)];
      dir[u] = v;
      if (v <= 1e-9) continue;
      const double ratio = std::max(0.0, xb[u]) / v;
      if (ratio < theta || (ratio == theta && v > dir[static_cast<size_t>(leave)])) theta = ratio, leave = r;
    }
    if (leave < 0) break;  // unbounded: only by rounding (or a list without a needed point)
    const size_t l = static_cast<size_t>(leave);
    const double piv = dir[l];
    for (int i = 0; i < d; ++i) inv[l][static_cast<size_t>(i)] /= piv;
    for (int r = 0; r < d; ++r) {
      const size_t u = static_cast<size_t>(r);
      if (r == leave || dir[u] == 0.0) continue;
      for (int i = 0; i < d; ++i) inv[u][static_cast<size_t>(i)] -= dir[u] * inv[l][static_cast<size_t>(i)];
    }
    for (int r = 0; r < d; ++r) {
      double v = 0.0;
      for (int i = 0; i < d; ++i) v += inv[static_cast<size_t>(r)][static_cast<size_t>(i)] * rhs[static_cast<size_t>(i)];
      xb[static_cast<size_t>(r)] = v;
    }
    cb[l] = neg >= 0 ? 0.0 : 1.0;
  }
  if (work) *work += touched;
  if (!optimal) return false;
  std::vector<double> best_pi(static_cast<size_t>(d));
  for (int i = 0; i < d; ++i) {
    const size_t u = static_cast<size_t>(i);
    best_pi[u] = pi[u] > 1e-11 ? pi[u] / P.scale[u] : 0.0;
  }
  // The side of any pi >= 0: the extreme of its computed sums over P. All terms are >= 0, so a sum of d of them is off
  // by at most d + 1 rounding units of itself (none where every term is a small integer).
  auto side_of = [&](const std::vector<double>& v) {
    if (!safe) return 1.0;
    double s = row.cover ? kInf : 0.0;
    const double* q = P.pt.data();
    for (size_t t = 0; t < np; ++t, q += d) {
      double a = 0.0;
      for (int i = 0; i < d; ++i) a += v[static_cast<size_t>(i)] * q[i];
      s = row.cover ? std::min(s, a) : std::max(s, a);
    }
    if (work) *work += static_cast<long long>(np) * d;
    bool exact = s <= kExact;
    for (int i = 0; i < d && exact; ++i) exact = integral(v[static_cast<size_t>(i)]) && (i < k || v[static_cast<size_t>(i)] == 0.0);
    return exact ? s : s * (1.0 - sg * 2.0 * (d + 2) * kUnit);
  };
  auto violation = [&](const std::vector<double>& v, double side) {
    double a = 0.0;
    for (int i = 0; i < d; ++i) a += v[static_cast<size_t>(i)] * std::max(0.0, y[i]);
    return side > 0.0 ? sg * (side - a) / side : -kInf;
  };
  double side = side_of(best_pi), viol = violation(best_pi, side);
  if (!(viol > min_violation)) return false;
  // Facets have rational coefficients, most of them with a small common denominator: as integers their side is exact.
  double least = kInf;
  for (int i = 0; i < k; ++i) {
    if (best_pi[static_cast<size_t>(i)] > 0.0) least = std::min(least, best_pi[static_cast<size_t>(i)]);
  }
  if (safe && is_finite(least)) {
    for (int m = 1; m <= 200; ++m) {
      const double f = m / least;
      bool near = true;
      for (int i = 0; i < k && near; ++i) {
        const double v = best_pi[static_cast<size_t>(i)] * f;
        near = std::abs(v - std::round(v)) <= 1e-7 * std::max(1.0, v) && v <= 1e6;
      }
      if (!near) continue;
      std::vector<double> snapped(best_pi);
      for (int i = 0; i < k; ++i) snapped[static_cast<size_t>(i)] = std::round(best_pi[static_cast<size_t>(i)] * f);
      if (d > k) snapped[static_cast<size_t>(k)] = best_pi[static_cast<size_t>(k)] * f;
      const double s2 = side_of(snapped), v2 = violation(snapped, s2);
      if (v2 >= viol - 1e-9) best_pi = std::move(snapped), side = s2, viol = v2;
      break;
    }
  }
  out.pi = std::move(best_pi);
  out.side = side;
  out.violation = viol;
  return true;
}

HullRows find_hull_rows(const MipProblem& p, double max_box, bool negative_lb) {
  HullRows out;
  const SparseMatrix R = p.A.transpose();
  // The small problems by their data (as numbers: no NaN, and -0 does not occur).
  std::map<std::vector<double>, long long> known;  // -> pattern, or -1: refused
  std::vector<double> classes;
  for (Index i = 0; i < p.num_rows(); ++i) {
    const Index rb = R.begin(i), re = R.end(i);
    if (re - rb < 3) continue;  // two classes, one of them with two columns
    // Integer columns: one sign, at most six values.
    classes.clear();
    int sign = 0;
    Index nint = 0;
    bool ok = true;
    for (Index q = rb; q < re && ok; ++q) {
      const Index j = R.index[q];
      const double a = R.value[q];
      if (!p.is_int[j] || a == 0.0) continue;
      const int s = a > 0.0 ? 1 : -1;
      ok = (sign == 0 || s == sign) && ((p.col_lb[j] >= 0.0 && integral(p.col_lb[j])) || negative_lb);
      sign = s;
      ++nint;
      const double c = std::abs(a);
      if (std::find(classes.begin(), classes.end(), c) == classes.end()) {
        ok = ok && classes.size() < static_cast<size_t>(HullRow::kMaxClasses);
        classes.push_back(c);
      }
    }
    if (!ok || classes.size() < 2 || nint <= static_cast<Index>(classes.size())) continue;
    std::sort(classes.begin(), classes.end(), std::greater<double>());
    for (const bool cover : {true, false}) {
      // The side as  sum c Y + (continuous) >= b  or  <= b.
      const double raw = (cover == (sign > 0)) ? p.row_lb[i] : p.row_ub[i];
      if (!is_finite(raw)) continue;
      HullSide side;
      side.row = i;
      HullRow h;
      h.cover = cover;
      h.c = classes;
      h.ub.assign(classes.size(), 0.0);
      h.tol = kCutRowTol;
      // Shifted to lower bounds 0; the error of the shifted side goes to its loose direction.
      double b = sign * raw, mag = std::abs(b);
      bool exact = integral(b), usable = true;
      auto shift = [&](double a, double lo) {
        if (lo == 0.0) return;
        const double t = a * lo;
        b -= t, mag += std::abs(t);
        exact = exact && integral(a) && integral(lo) && mag <= kExact;
      };
      for (Index q = rb; q < re && usable; ++q) {
        const Index j = R.index[q];
        const double a = sign * R.value[q];
        if (a == 0.0) continue;
        if (p.is_int[j]) {
          const size_t c = static_cast<size_t>(std::find(classes.begin(), classes.end(), a) - classes.begin());
          const double lo = std::max(0.0, p.col_lb[j]);
          shift(a, lo);
          h.ub[c] += std::max(0.0, std::floor(p.col_ub[j] + kCutRowTol) - lo);
          side.col.push_back(j), side.cls.push_back(static_cast<unsigned char>(c)), side.lo.push_back(lo);
          continue;
        }
        // Continuous: a term that can only lower a cover side's activity (raise a pack side's) stays at its bound.
        const bool helps = cover ? a > 0.0 : a < 0.0;
        usable = is_finite(p.col_lb[j]) && (cover || !helps);
        if (!usable) break;
        shift(a, p.col_lb[j]);
        if (helps) side.scol.push_back(j), side.sval.push_back(a), side.slo.push_back(p.col_lb[j]);
      }
      if (!usable) continue;
      if (!exact) b += (cover ? -2.0 : 2.0) * static_cast<double>(re - rb + 2) * kUnit * mag;
      h.b = b;
      h.slack = !side.scol.empty();
      std::vector<double> key{cover ? 1.0 : 0.0, h.slack ? 1.0 : 0.0, b};
      key.insert(key.end(), h.c.begin(), h.c.end());
      // The class' own bound matters only where it is below the box that the side gives.
      for (size_t c = 0; c < h.c.size(); ++c) key.push_back(std::min(h.ub[c], std::ceil(std::abs(b) / h.c[c]) + 2.0));
      const auto [at, fresh] = known.try_emplace(std::move(key), -1);
      if (fresh) {
        HullPattern pat;
        if (hull_points(h, max_box, pat.points)) {
          pat.row = std::move(h);
          at->second = static_cast<long long>(out.patterns.size());
          out.patterns.push_back(std::move(pat));
        }
      }
      if (at->second < 0) continue;
      side.pattern = static_cast<size_t>(at->second);
      out.sides.push_back(std::move(side));
    }
  }
  return out;
}

Cut hull_model_cut(const HullRows& rows, const HullSide& s, const HullCut& h) {
  const HullRow& r = rows.patterns[s.pattern].row;
  const size_t k = r.c.size();
  const double sg = r.cover ? -1.0 : 1.0;  // the cut as <=
  Cut c;
  c.origin = "rowhull";
  c.rhs = sg * h.side;
  double mag = std::abs(h.side);
  bool shifted = false;
  auto add = [&](Index j, double v, double lo) {
    if (v == 0.0) return;
    c.idx.push_back(j), c.val.push_back(sg * v);
    if (lo == 0.0) return;
    c.rhs += sg * v * lo, mag += std::abs(v * lo), shifted = true;
  };
  for (size_t q = 0; q < s.col.size(); ++q) add(s.col[q], h.pi[s.cls[q]], s.lo[q]);
  if (r.slack && h.pi[k] > 0.0) {
    // Rounded up: the slack's columns are at or above their bounds.
    for (size_t q = 0; q < s.scol.size(); ++q) add(s.scol[q], std::nextafter(h.pi[k] * s.sval[q], kInf), s.slo[q]);
    // A point that the solver accepts may miss the row by kCutRowTol: it needs that much less slack.
    const double d = h.pi[k] * kCutRowTol;
    if (cut_row_tol() & kRowTolMir) c.rhs += d;
    else if (cut_row_carry()) c.tol = d;
  }
  if (shifted) c.rhs += 2.0 * static_cast<double>(c.idx.size() + 2) * kUnit * mag;
  return c;
}

RowHullCounts row_hull_counts() {
  RowHullCounts c;
  for (size_t k = 0; k <= HullRow::kMaxClasses; ++k) c.sides[k] = g_sides[k].load(std::memory_order_relaxed);
  c.patterns = g_patterns.load(std::memory_order_relaxed), c.points = g_points.load(std::memory_order_relaxed);
  c.lps = g_lps.load(std::memory_order_relaxed), c.cuts = g_cuts.load(std::memory_order_relaxed);
  c.final_cuts = g_final.load(std::memory_order_relaxed), c.work = g_work.load(std::memory_order_relaxed);
  return c;
}

void count_row_hull_final(long long rows) { g_final.fetch_add(rows, std::memory_order_relaxed); }

namespace {

class RowHullSeparator : public Separator {
 public:
  const char* name() const override { return "rowhull"; }
  long long work() const override { return work_; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override {
    work_ = 0;
    if (!built_) build(ctx.p);
    long long lps = 0, cuts = 0;
    std::array<double, kMaxDim> y;
    HullCut h;
    for (const HullSide& s : rows_.sides) {
      const HullPattern& pat = rows_.patterns[s.pattern];
      const HullRow& r = pat.row;
      const int k = static_cast<int>(r.c.size());
      y.fill(0.0);
      for (size_t q = 0; q < s.col.size(); ++q) y[s.cls[q]] += ctx.x[s.col[q]] - s.lo[q];
      for (size_t q = 0; q < s.scol.size(); ++q) y[static_cast<size_t>(k)] += s.sval[q] * (ctx.x[s.scol[q]] - s.slo[q]);
      work_ += static_cast<long long>(s.col.size() + s.scol.size());
      // Inside: the rounded-down point covers the row with the slack at hand, the rounded-up one fits it.
      double v = 0.0;
      for (int i = 0; i < k; ++i) {
        const double t = y[static_cast<size_t>(i)];
        const double cap = r.ub[static_cast<size_t>(i)];
        v += r.c[static_cast<size_t>(i)] * (r.cover ? std::floor(t + 1e-7) : std::min(cap, std::ceil(t - 1e-7)));
      }
      if (r.cover ? v + (r.slack ? y[static_cast<size_t>(k)] : 0.0) >= r.b * (1.0 - 1e-9) : v <= r.b) continue;
      ++lps;
      if (!hull_separate(r, pat.points, y.data(), 1e-6, h, &work_)) continue;
      ++cuts;
      out.push_back(hull_model_cut(rows_, s, h));
    }
    g_lps.fetch_add(lps, std::memory_order_relaxed);
    g_cuts.fetch_add(cuts, std::memory_order_relaxed);
    g_work.fetch_add(work_, std::memory_order_relaxed);
  }

 private:
  void build(const MipProblem& p) {
    built_ = true;
    rows_ = find_hull_rows(p);
    // No side: nothing is counted, not even the pass over the matrix, so that the search (whose budgets read the work
    // count) is the one without the switch.
    if (rows_.sides.empty()) return;
    work_ += static_cast<long long>(p.A.index.size());
    for (const HullSide& s : rows_.sides) {
      g_sides[rows_.patterns[s.pattern].row.c.size()].fetch_add(1, std::memory_order_relaxed);
    }
    long long points = 0;
    for (const HullPattern& q : rows_.patterns) points += static_cast<long long>(q.points.count());
    work_ += points;
    g_patterns.fetch_add(static_cast<long long>(rows_.patterns.size()), std::memory_order_relaxed);
    g_points.fetch_add(points, std::memory_order_relaxed);
  }
  bool built_ = false;
  HullRows rows_;
  long long work_ = 0;
};

}  // namespace

std::unique_ptr<Separator> make_row_hull_separator() { return std::make_unique<RowHullSeparator>(); }

}  // namespace milp
