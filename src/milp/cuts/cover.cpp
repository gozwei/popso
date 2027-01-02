// Lifted knapsack cover cuts.
//
// A row side a x <= b is relaxed to a binary knapsack sum a_j z_j <= b', a_j > 0:
// non-binary variables are bounded out (a_j x_j >= a_j l_j for a_j > 0, a_j u_j
// for a_j < 0) and binaries with negative coefficients are complemented. For a
// cover C (sum_C a_j > b') with cover weights sorted a_1 >= a_2 >= ... and prefix
// sums A_h, the inequality
//   sum_{C} z_j + sum_{j not in C} h_j z_j <= |C| - 1,   h_j = max{h : A_h <= a_j}
// is valid: a point with S in C and T outside C chosen and |S| + sum_T h_j >= |C|
// weighs at least (A_|C| - A_K) + A_K > b' with K = sum_T h_j (A is superadditive).
//
// MILP_COVER_SEQ (cover_seq.hpp, off): the same covers lifted a second time, one item after the other, as further cuts.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <utility>

#include "milp/core/heap_count.hpp"
#include "milp/cuts/cover_seq.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

namespace {

class CoverSeparator : public Separator {
 public:
  const char* name() const override { return "cover"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  // 0 (a cheap separator, not counted) but for MILP_COVER_SEQ's part, all of it extra.
  long long work() const override { return seq_ ? lifter_.work() : 0; }
  long long extra_work() const override { return work(); }

 private:
  struct Item {
    Index j;
    double a;    // > 0
    bool comp;   // z = 1 - x
    double z;    // LP value of z
  };
  void separate_side(const SepaContext& ctx, Index row, double sign, std::vector<Cut>& out);
  std::vector<Item> items_;
  bool rowtol_ = false;  // MILP_CUT_ROWTOL's cover part, read once per call
  bool carry_ = false;   // MILP_CUT_ROWTOL=64 (counting only), read once per call
  bool seq_ = false;     // SepaContext::cover_seq of this call
  CoverSeqLifter lifter_;
  std::vector<CoverSeqLifter::Item> offer_;
};

bool is_binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

void CoverSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  const SparseMatrix& R = ctx.lp.scaled_row_matrix();  // the pattern only
  rowtol_ = (cut_row_tol() & kRowTolCover) != 0;
  carry_ = cut_row_carry();
  seq_ = ctx.cover_seq;
  if (seq_) lifter_.begin();
  for (Index i = 0; i < ctx.num_problem_rows; ++i) {
    // Need at least two binaries, one of them fractional.
    Index nbin = 0;
    bool frac = false;
    for (Index k = R.begin(i); k < R.end(i); ++k) {
      const Index j = R.index[k];
      if (!is_binary(p, j)) continue;
      ++nbin;
      frac = frac || (ctx.x[j] > 1e-6 && ctx.x[j] < 1 - 1e-6);
    }
    if (nbin < 2 || !frac) continue;
    if (is_finite(p.row_ub[i])) separate_side(ctx, i, 1.0, out);
    if (is_finite(p.row_lb[i])) separate_side(ctx, i, -1.0, out);
  }
  if (seq_) lifter_.finish(out);  // after all the others: their order is the one without it
}

void CoverSeparator::separate_side(const SepaContext& ctx, Index row, double sign, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  const SparseMatrix& R = ctx.lp.scaled_row_matrix();  // entry * us: the model's coefficient, exactly
  const double us = ctx.lp.row_unscale(row);
  double b = sign > 0 ? p.row_ub[row] : -p.row_lb[row];
  // MILP_CUT_ROWTOL (cut.hpp): integer points meet an inexact row only within kCutRowTol, so the knapsack's
  // capacity is b + kCutRowTol there. The cover then needs an excess above eps + kCutRowTol, and the lifting's
  // slack eps / (|C| + 1) per item keeps the cut valid at that capacity.
  if (rowtol_ && !cut_row_exact(p, ctx.lp, row)) b += kCutRowTol;
  // MILP_CUT_ROWTOL=64 (counting only): the cut is built at b as without the switch; it holds at b + T as well
  // when its cover's excess is above eps + T there (the lifting's slack is no larger than at b + T), and only up
  // to the trivial sum of its coefficients otherwise.
  const double carry_t = carry_ && !cut_row_exact(p, ctx.lp, row) ? kCutRowTol : 0.0;
  items_.clear();
  bool binaries_only = true;
  for (Index k = R.begin(row); k < R.end(row); ++k) {
    const Index j = R.index[k];
    const double a = sign * (R.value[k] * us);
    if (is_binary(p, j)) {
      if (a > 0) {
        items_.push_back({j, a, false, ctx.x[j]});
      } else {
        items_.push_back({j, -a, true, 1.0 - ctx.x[j]});
        b -= a;
      }
    } else {
      const double bound = a > 0 ? p.col_lb[j] : p.col_ub[j];
      if (!is_finite(bound)) return;
      binaries_only = false;
      b -= a * bound;
    }
  }
  if (b < 0 || items_.size() < 2) return;
  double total = 0.0;
  for (const Item& it : items_) total += it.a;
  const double eps = 1e-9 * std::max(1.0, std::abs(b));
  if (total <= b + eps) return;

  // Greedy cover: largest z first (ties: larger weight), then make it minimal.
  std::sort(items_.begin(), items_.end(), [](const Item& u, const Item& v) {
    if (u.z != v.z) return u.z > v.z;
    return u.a > v.a;
  });
  size_t nc = 0;
  double w = 0.0;
  while (nc < items_.size() && w <= b + eps) w += items_[nc++].a;
  if (w <= b + eps) return;
  // Drop cover items with the smallest z while the rest is still a cover.
  std::vector<char> in(items_.size(), 0);
  for (size_t k = 0; k < nc; ++k) in[k] = 1;
  for (size_t k = nc; k-- > 0;) {
    if (w - items_[k].a > b + eps) {
      w -= items_[k].a;
      in[k] = 0;
    }
  }
  std::vector<double> cw;
  double zsum = 0.0;
  for (size_t k = 0; k < items_.size(); ++k) {
    if (in[k]) cw.push_back(items_[k].a), zsum += items_[k].z;
  }
  const double csize = static_cast<double>(cw.size());
  std::sort(cw.rbegin(), cw.rend());
  std::vector<double> A(cw.size() + 1, 0.0);
  for (size_t h = 0; h < cw.size(); ++h) A[h + 1] = A[h] + cw[h];

  // Lifted coefficients; quick violation estimate before building the cut.
  std::vector<double> coef(items_.size(), 1.0);
  double lhs = zsum;
  for (size_t k = 0; k < items_.size(); ++k) {
    if (in[k]) continue;
    // A_h <= a_j up to a tolerance covered by the cover's excess margin eps.
    const double a = items_[k].a + eps / (csize + 1.0);
    size_t h = std::upper_bound(A.begin(), A.end(), a) - A.begin() - 1;
    coef[k] = static_cast<double>(h);
    lhs += coef[k] * items_[k].z;
  }
  if (seq_ && binaries_only && items_.size() <= kCoverSeqItems) {
    offer_.clear();
    for (size_t k = 0; k < items_.size(); ++k) {
      const Item& it = items_[k];
      offer_.push_back({it.j, it.comp ? -it.a : it.a, it.z, in[k] != 0, coef[k]});
    }
    lifter_.offer(offer_, sign > 0 ? p.row_ub[row] : -p.row_lb[row], cut_row_exact(p, ctx.lp, row));
  }
  if (lhs <= csize - 1.0 + 1e-6) return;

  Cut c;
  c.origin = "cover";
  c.rhs = csize - 1.0;
  if (carry_t > 0.0 && !(w - (b + carry_t) > 1e-9 * std::max(1.0, std::abs(b + carry_t)))) {
    double sum_coef = 0.0;
    for (double v : coef) sum_coef += v;
    c.tol = std::max(0.0, sum_coef - c.rhs);  // in z space (the complements shift both sides alike)
  }
  for (size_t k = 0; k < items_.size(); ++k) {
    if (coef[k] == 0.0) continue;
    if (items_[k].comp) {  // coef * (1 - x)
      c.idx.push_back(items_[k].j);
      c.val.push_back(-coef[k]);
      c.rhs -= coef[k];
    } else {
      c.idx.push_back(items_[k].j);
      c.val.push_back(coef[k]);
    }
  }
  out.push_back(std::move(c));
}

}  // namespace

// GNS superadditive lifting (Gu, Nemhauser & Savelsbergh 2000): for a minimal cover with weights
// a_1 >= ... >= a_r, excess lambda = mu_r - b, mu_h = a_1 + ... + a_h and
// rho_h = max(0, a_{h+1} - (a_1 - lambda)),
//   g(z) = 0                                   for 0 <= z <= mu_1 - lambda,
//   g(z) = h                                   for mu_h - lambda + rho_h <= z <= mu_{h+1} - lambda,
//   g(z) = h - (mu_h - lambda + rho_h - z) / rho_1   in between (h = 1..r-1),
// is superadditive and sum_C z_k + sum_{k not in C} g(w_k) z_k <= r - 1 is valid. Items heavier than
// b cannot be 1 at all; they get r - 1.
static bool knapsack_cover_cut_ref(const std::vector<double>& w, const std::vector<double>& zs, double b,
                                   std::vector<double>& coef, double& rhs) {
  const size_t n = w.size();
  if (n < 2 || !(b >= 0.0)) return false;
  const double eps = 1e-9 * std::max(1.0, std::abs(b));
  double total = 0.0;
  for (double v : w) total += v;
  if (total <= b + 1e-6 * std::max(1.0, std::abs(b))) return false;
  // Greedy cover: items at 1 first, then by (1 - z) / w (cheapest violation per weight).
  std::vector<size_t> order(n);
  for (size_t k = 0; k < n; ++k) order[k] = k;
  auto key = [&](size_t k) { return std::max(0.0, 1.0 - zs[k]) / w[k]; };
  std::sort(order.begin(), order.end(), [&](size_t u, size_t v) {
    const double ku = key(u), kv = key(v);
    if (ku != kv) return ku < kv;
    return u < v;
  });
  std::vector<char> in(n, 0);
  double cw = 0.0;
  size_t nc = 0;
  while (nc < n && cw <= b + eps) cw += w[order[nc]], in[order[nc]] = 1, ++nc;
  if (cw <= b + eps) return false;
  // Minimal: drop items with the smallest z (last in the greedy order) while still a cover.
  for (size_t t = nc; t-- > 0;) {
    const size_t k = order[t];
    if (cw - w[k] > b + eps) cw -= w[k], in[k] = 0;
  }
  std::vector<double> a;
  double zsum = 0.0;
  for (size_t k = 0; k < n; ++k) {
    if (in[k]) a.push_back(w[k]), zsum += zs[k];
  }
  const size_t r = a.size();
  if (r < 2) return false;  // a single item heavier than b: a bound, not a cut
  std::sort(a.rbegin(), a.rend());
  std::vector<double> mu(r + 1, 0.0);
  for (size_t h = 0; h < r; ++h) mu[h + 1] = mu[h] + a[h];
  const double lambda = mu[r] - b;
  if (lambda <= 1e-6 * std::max(1.0, std::abs(b))) return false;
  auto rho = [&](size_t h) { return std::max(0.0, a[h] - (a[0] - lambda)); };  // rho_h, h = 0..r-1
  const double rho1 = rho(1);
  auto g = [&](double z) -> double {
    if (z <= mu[1] - lambda) return 0.0;
    for (size_t h = 1; h < r; ++h) {
      if (z <= mu[h + 1] - lambda) {
        const double lo = mu[h] - lambda + rho(h);
        if (z >= lo || rho1 <= 0.0) return static_cast<double>(h);
        return std::max(static_cast<double>(h - 1), static_cast<double>(h) - (lo - z) / rho1);
      }
    }
    return static_cast<double>(r - 1);
  };
  coef.assign(n, 0.0);
  double lhs = zsum;
  for (size_t k = 0; k < n; ++k) {
    if (in[k]) {
      coef[k] = 1.0;
      continue;
    }
    // Slightly smaller weight: g is nondecreasing, so rounding errors only weaken the cut.
    coef[k] = g(w[k] - 1e-9 * std::max(1.0, w[k]) - eps);
    lhs += coef[k] * zs[k];
  }
  rhs = static_cast<double>(r - 1);
  return lhs > rhs + 1e-6;
}

int g_cut_judge = [] {
  const char* v = std::getenv("MILP_CUT_JUDGE");
  const int k = v ? std::atoi(v) : 0;
  return k == 1 || k == 2 ? k : 0;
}();

namespace {

struct Keyed {
  double key;
  size_t k;
};

// knapsack_cover_cut_ref, bit for bit, with the trial judged before its items are sorted (MILP_CUT_JUDGE, T-1419). Of
// 7.4 million trials on ic97_potential 9 % end in a cut, and two thirds end at the two exits after the first pass.
//  - All items fit: no cover (the old code's first exit too).
//  - The support S = {z_k > 0} fits: no violated cut. The lifted cut has coefficients >= 0 and holds for every 0/1
//    point of the knapsack, S itself among them, so its coefficients over S sum up to at most |C| - 1. What z has
//    beside S and above 1 (rest) adds at most n * rest, a coefficient being at most |C| - 1 < n. A cut is asked to be
//    violated by more than 1e-6; the 1e-7 here leaves a factor of ten for rounding.
//  - The greedy order is made only as far as the cover reaches: the items with key 0 by index, the others by a
//    quicksort that sorts its left part first. The order is total (key, then index), so this prefix is the old one's.
//  - An item at z = 0 adds nothing to the left-hand side: it is lifted for a cut (or for `all`) only.
// Sums are taken over the same terms in the same order as there; a change of one function is a change of both.
// Clock and Work: each loop is one pass over the trial's items, or a part of the sort, inside what the old code does
// here, so it polls no clock. The caller charges the trial as before (a unit a nonzero of the aggregated row, whatever
// follows): a charge for the work left out would move every deterministic path.
bool knapsack_cover_cut_judged(const std::vector<double>& w, const std::vector<double>& zs, double b,
                               std::vector<double>& coef, double& rhs, bool all) {
  const size_t n = w.size();
  if (n < 2 || !(b >= 0.0)) return false;
  const double scale = std::max(1.0, std::abs(b)), eps = 1e-9 * scale;
  double total = 0.0, support = 0.0, rest = 0.0;
  for (size_t k = 0; k < n; ++k) {
    const double v = w[k], z = zs[k];
    total += v;
    const bool in_support = z > 1e-9;
    support += in_support ? v : 0.0;
    rest += in_support ? std::max(0.0, z - 1.0) : std::max(0.0, z);
  }
  if (total <= b + 1e-6 * scale) return false;  // the old code's own first test, on the same sum
  if (!all && support <= b && static_cast<double>(n) * rest <= 1e-7) return false;
  thread_local heap::scratch_vector<Keyed> todo;
  thread_local heap::scratch_vector<size_t> order, ends;
  thread_local heap::scratch_vector<char> in;
  thread_local heap::scratch_vector<double> a, top;  // the cover's weights, descending; top[h] = mu_h - lambda
  todo.clear(), order.clear(), ends.clear(), a.clear(), top.clear();
  in.assign(n, 0);
  double cw = 0.0;
  auto take = [&](size_t k) { cw += w[k], in[k] = 1, order.push_back(k); };
  for (size_t k = 0; k < n; ++k) {
    const double key = std::max(0.0, 1.0 - zs[k]) / w[k];
    if (key != 0.0) {
      todo.push_back({key, k});
    } else if (cw <= b + eps) {
      take(k);
    }
  }
  auto before = [](const Keyed& u, const Keyed& v) { return u.key != v.key ? u.key < v.key : u.k < v.k; };
  auto at = [&](size_t t) { return todo.begin() + static_cast<std::ptrdiff_t>(t); };
  // ends: the ends of the parts still to come, the nearest last; every key of a part is before those of the next.
  // splits: how many more parts are split before they go to std::sort whole (bounds the time for keys in a bad order).
  size_t lo = 0;
  ends.push_back(todo.size());
  int splits = 2 * static_cast<int>(std::bit_width(todo.size() + 1));
  while (cw <= b + eps && !ends.empty()) {
    const size_t hi = ends.back();
    if (hi - lo <= 16 || splits <= 0) {
      if (hi - lo <= 16) {
        for (size_t t = lo + 1; t < hi; ++t) {
          const Keyed x = todo[t];
          size_t u = t;
          while (u > lo && before(x, todo[u - 1])) todo[u] = todo[u - 1], --u;
          todo[u] = x;
        }
      } else {
        std::sort(at(lo), at(hi), before);
      }
      while (lo < hi && cw <= b + eps) take(todo[lo++].k);
      ends.pop_back();
      continue;
    }
    --splits;
    // The median of three: one key is before it and one after it, so both parts hold an item.
    Keyed x = todo[lo], y = todo[lo + (hi - lo) / 2], z = todo[hi - 1];
    if (before(y, x)) std::swap(x, y);
    if (before(z, y)) std::swap(y, z);
    if (before(y, x)) std::swap(x, y);
    size_t p = lo, q = hi;
    for (;;) {
      while (before(todo[p], y)) ++p;
      do {
        --q;
      } while (before(y, todo[q]));
      if (p >= q) break;
      std::swap(todo[p], todo[q]), ++p;
    }
    ends.push_back(p);
  }
  if (cw <= b + eps) return false;
  for (size_t t = order.size(); t-- > 0;) {
    const size_t k = order[t];
    if (cw - w[k] > b + eps) cw -= w[k], in[k] = 0;
  }
  double zsum = 0.0;
  for (size_t k = 0; k < n; ++k) {
    if (in[k]) a.push_back(w[k]), zsum += zs[k];
  }
  const size_t r = a.size();
  if (r < 2) return false;  // a single item heavier than b: a bound, not a cut
  std::sort(a.begin(), a.end(), std::greater<double>());
  top.resize(r + 1);
  double mu = 0.0;
  top[0] = 0.0;
  for (size_t h = 0; h < r; ++h) mu += a[h], top[h + 1] = mu;
  const double lambda = mu - b;
  if (lambda <= 1e-6 * scale) return false;
  // g as in the old code, whose mu_h - lambda + rho_h is (mu_h - lambda) + rho_h: top ascends, so a long cover is
  // searched by halves.
  for (size_t h = 0; h <= r; ++h) top[h] -= lambda;
  auto rho = [&](size_t h) { return std::max(0.0, a[h] - (a[0] - lambda)); };
  const double rho1 = rho(1);
  auto g = [&](double z) -> double {
    if (z <= top[1]) return 0.0;
    size_t h = 1;
    if (r > 12) {
      h = static_cast<size_t>(std::lower_bound(top.begin() + 2, top.end(), z) - top.begin()) - 1;
    } else {
      while (h < r && !(z <= top[h + 1])) ++h;
    }
    if (h >= r) return static_cast<double>(r - 1);
    const double low = top[h] + rho(h);
    if (z >= low || rho1 <= 0.0) return static_cast<double>(h);
    return std::max(static_cast<double>(h - 1), static_cast<double>(h) - (low - z) / rho1);
  };
  auto lifted = [&](size_t k) { return g(w[k] - 1e-9 * std::max(1.0, w[k]) - eps); };
  double lhs = zsum;
  for (size_t k = 0; k < n; ++k) {
    if (zs[k] != 0.0 && !in[k]) lhs += lifted(k) * zs[k];
  }
  rhs = static_cast<double>(r - 1);
  const bool cut = lhs > rhs + 1e-6;
  if (!cut && !all) return false;
  coef.resize(n);
  for (size_t k = 0; k < n; ++k) coef[k] = in[k] ? 1.0 : lifted(k);
  return cut;
}

}  // namespace

bool knapsack_cover_cut(const std::vector<double>& w, const std::vector<double>& zs, double b,
                        std::vector<double>& coef, double& rhs, bool all) {
  if (g_cut_judge == 0) return knapsack_cover_cut_ref(w, zs, b, coef, rhs);
  if (g_cut_judge == 1) return knapsack_cover_cut_judged(w, zs, b, coef, rhs, all);
  std::vector<double> c = coef;
  double r = rhs;
  const bool judged = knapsack_cover_cut_judged(w, zs, b, c, r, all);
  const bool cut = knapsack_cover_cut_ref(w, zs, b, coef, rhs);
  bool same = cut == judged;
  if (same && (cut || all)) {  // else neither rhs nor coef is read
    auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
    same = coef.size() == c.size() && bits(rhs) == bits(r);
    for (size_t k = 0; same && k < c.size(); ++k) same = bits(coef[k]) == bits(c[k]);
  }
  if (!same) {
    std::fprintf(stderr, "MILP_CUT_JUDGE: a cover trial of %zu items differs (cut: %d, judged: %d; all %d), b %.17g\n",
                 w.size(), cut, judged, all, b);
    for (size_t k = 0; k < w.size(); ++k) std::fprintf(stderr, "  w %.17g z %.17g\n", w[k], zs[k]);
    std::abort();
  }
  return cut;
}

std::unique_ptr<Separator> make_cover_separator() { return std::make_unique<CoverSeparator>(); }

}  // namespace milp
