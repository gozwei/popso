#include "milp/solver/pattern_bound.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <utility>

namespace milp {

namespace {

std::atomic<int> g_mode{-1};
void count_outcome(CandidateOutcome) {}

constexpr long long kUnit = 1LL << 24;           // the prices' unit
constexpr size_t kMaxSizes = 400;
constexpr long long kMaxCapacity = 1LL << 20;
constexpr long long kMaxDemand = 1LL << 30;
constexpr long long kMaxPoint = 1LL << 24;       // bins times sizes of a collection of fillings
constexpr long long kBoundSteps = 1500000000;    // of the bound
constexpr long long kPointSteps = 1500000000;    // of the point
constexpr int kMaxRounds = 100000;               // of one LP
constexpr int kMaxTries = 24;

// Items of one size, packed as one.
struct SizeClass {
  long long size = 0, need = 0, most = 0;  // most: per bin
  std::vector<int> items;
};

struct Item {
  std::vector<Index> cols;  // one per bin at most
  long long size = 0, need = 0, most = 0;
};

struct Form {
  std::vector<Index> y;
  std::vector<int> owner;  // per column: its bin, or -1
  double cost = 0.0;
  long long capacity = 0;
  bool same = true;
  std::vector<Item> items;
  std::vector<SizeClass> sizes;
};

// Every number times a power of ten up to 10^4 an integer, but for the rounding of a decimal and of the product: that power,
// or 0. The proof needs it so close: a filling that fits by the numbers themselves must fit by the integers, and with sizes
// up to 10^12 the errors of a whole filling then stay below 0.002 of a unit. (1e-9 was wrong: ten pieces of 99999999.94 fit
// in 999999999.45, ten of 100000000 do not fit in 999999999.)
long long common_scale(const std::vector<double>& v) {
  for (long long scale = 1; scale <= 10000; scale *= 10) {
    bool all = true;
    for (const double x : v) {
      const double s = x * static_cast<double>(scale);
      if (!(std::abs(s) < 1e12) || std::abs(s - std::round(s)) > 1e-15 * std::abs(s)) {
        all = false;
        break;
      }
    }
    if (all) return scale;
  }
  return 0;
}

// Null, or why p is not of the form. About 3 passes over the nonzeros.
const char* read_form(const MipProblem& p, Form* f, long long* steps) {
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return "not a linear model";
  const Index n = p.num_cols(), m = p.num_rows();
  for (Index j = 0; j < n; ++j) {
    if (p.cost[j] == 0.0) continue;
    if (!(p.cost[j] > 0.0) || !p.is_int[j] || p.col_lb[j] < 0.0 || p.col_ub[j] != 1.0) {
      return "a cost on a column that is no bin";
    }
    if (f->cost != 0.0 && p.cost[j] != f->cost) return "bins of different costs";
    f->cost = p.cost[j];
    f->y.push_back(j);
  }
  *steps += n;
  if (f->y.size() < 2) return "fewer than two bins";
  const SparseMatrix rows = p.A.transpose();
  *steps += 2 * static_cast<long long>(p.A.nnz());
  f->owner.assign(static_cast<size_t>(n), -1);
  std::vector<int> bins_in(static_cast<size_t>(m), 0);
  for (const Index y : f->y) {
    for (Index q = p.A.begin(y); q < p.A.end(y); ++q) ++bins_in[p.A.index[q]];
  }
  // The capacity row of each bin: the longest row with y against nonnegative integer columns and the side 0.
  std::vector<char> is_bin_row(static_cast<size_t>(m), 0);
  std::vector<double> numbers;               // capacities, then sizes
  std::vector<double> size(static_cast<size_t>(n), 0.0);
  std::vector<double> cap;
  for (size_t k = 0; k < f->y.size(); ++k) {
    const Index y = f->y[k];
    Index best = -1;
    double best_v = 0.0;
    for (Index q = p.A.begin(y); q < p.A.end(y); ++q) {
      const Index i = p.A.index[q], len = rows.end(i) - rows.begin(i);
      const double v = p.A.value[q];
      if (bins_in[i] != 1 || len < 2 || (best >= 0 && len <= rows.end(best) - rows.begin(best))) continue;
      if (v < 0.0 ? p.row_ub[i] != 0.0 : p.row_lb[i] != 0.0) continue;
      bool ok = true;
      for (Index r = rows.begin(i); ok && r < rows.end(i); ++r) {
        const Index j = rows.index[r];
        ok = j == y || (rows.value[r] * v < 0.0 && p.is_int[j] && p.cost[j] == 0.0 && p.col_lb[j] >= 0.0);
      }
      *steps += len;
      if (ok) best = i, best_v = v;
    }
    if (best < 0) return "a bin without a capacity row";
    is_bin_row[best] = 1;
    cap.push_back(std::abs(best_v));
    numbers.push_back(cap.back());
    for (Index r = rows.begin(best); r < rows.end(best); ++r) {
      const Index j = rows.index[r];
      if (j == y) continue;
      if (f->owner[j] >= 0) return "a column in two bins";
      f->owner[j] = static_cast<int>(k);
      size[j] = std::abs(rows.value[r]);
      numbers.push_back(size[j]);
    }
  }
  const long long scale = common_scale(numbers);
  if (scale == 0) return "sizes that are no integers";
  // The items: disjoint rows of equal coefficients over columns of different bins, the longest rows first.
  std::vector<Index> order;
  for (Index i = 0; i < m; ++i) {
    if (!is_bin_row[i] && rows.end(i) > rows.begin(i)) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](Index a, Index b) { return rows.end(a) - rows.begin(a) > rows.end(b) - rows.begin(b); });
  std::vector<char> taken(static_cast<size_t>(n), 0);
  std::vector<int> seen(f->y.size(), -1);
  long long total = 0;
  for (const Index i : order) {
    const double c = rows.value[rows.begin(i)];
    const double side = c > 0.0 ? p.row_lb[i] / c : c < 0.0 ? p.row_ub[i] / c : 0.0;
    // The demand rounded up, less what the row's tolerance of 1e-6 is in units of the item.
    const double least_need = std::ceil(side - 1e-6 * std::max(1.0, 1.0 / std::abs(c)));
    if (!(least_need >= 1.0 && least_need <= static_cast<double>(kMaxDemand))) continue;  // also no side, or no number
    bool ok = true;
    Index looked = rows.begin(i);
    for (; ok && looked < rows.end(i); ++looked) {
      const Index j = rows.index[looked];
      ok = rows.value[looked] == c && f->owner[j] >= 0 && !taken[j] && seen[f->owner[j]] != static_cast<int>(i);
      if (ok) seen[f->owner[j]] = static_cast<int>(i);
    }
    *steps += looked - rows.begin(i);
    if (!ok) continue;
    Item it;
    it.need = static_cast<long long>(least_need);
    double least = kInf, largest = 0.0, most = 0.0, fewest = kInf;
    for (Index r = rows.begin(i); r < rows.end(i); ++r) {
      const Index j = rows.index[r];
      taken[j] = 1;
      it.cols.push_back(j);
      least = std::min(least, size[j]), largest = std::max(largest, size[j]);
      most = std::max(most, p.col_ub[j]), fewest = std::min(fewest, p.col_ub[j]);
    }
    it.size = std::llround(least * static_cast<double>(scale));
    it.most = static_cast<long long>(std::min(static_cast<double>(it.need), std::floor(most + 1e-6)));
    if (it.size <= 0) return "a size of 0";
    f->same = f->same && least == largest && fewest == most && it.cols.size() == f->y.size();
    total += it.need;
    if (total > kMaxDemand) return "too large a demand";
    f->items.push_back(std::move(it));
  }
  if (f->items.empty()) return "no demand rows";
  const auto [lo, hi] = std::minmax_element(cap.begin(), cap.end());
  f->same = f->same && *lo == *hi;
  f->capacity = std::llround(*hi * static_cast<double>(scale));
  // One class per size: the same prices for its items, which can only weaken the bound.
  std::map<long long, SizeClass> by_size;
  long long g = 0;
  for (size_t i = 0; i < f->items.size(); ++i) {
    const Item& it = f->items[i];
    if (it.size > f->capacity || it.most <= 0) return "an item that fits no bin";
    SizeClass& c = by_size[it.size];
    c.size = it.size, c.need += it.need, c.most += it.most;
    c.items.push_back(static_cast<int>(i));
    g = std::gcd(g, it.size);
  }
  f->capacity /= g;
  for (auto& [s, c] : by_size) {
    c.size /= g;
    c.most = std::min(c.most, f->capacity / c.size);
    f->sizes.push_back(std::move(c));
  }
  if (f->sizes.size() > kMaxSizes) return "too many sizes";
  if (f->capacity > kMaxCapacity) return "too large a capacity";
  return nullptr;
}

// Fillings of one bin and the LP over them.
class Fillings {
 public:
  Fillings(const Form& f, long long table, const std::function<bool(long long)>& stop, long long* steps)
      : f_(f), table_(table), stop_(stop), steps_(steps) {}

  struct Lp {
    const char* ended = nullptr;  // what ended it early; then there are no fillings
    double value = 0.0;
    long long least = 0;  // proved, also where it ended early
    std::vector<std::vector<int>> filling;  // the basis: counts by class; empty: a surplus
    std::vector<double> times;
    int rounds = 0;
  };

  // The LP: min sum t, sum_p a_p t_p >= need. Ends when it is optimal or when its bound, rounded up, is its value's.
  Lp solve(const std::vector<long long>& need, long long limit) {
    Lp lp;
    std::vector<int> cls;  // the classes with a need
    for (size_t c = 0; c < need.size(); ++c) {
      if (need[c] > 0) cls.push_back(static_cast<int>(c));
    }
    const int m = static_cast<int>(cls.size());
    const long long end = *steps_ + limit;
    std::vector<long long> most(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) most[i] = std::min(f_.sizes[cls[i]].most, need[cls[i]]);
    // The basis: columns by position, its inverse (row = position), the values.
    std::vector<std::vector<int>> col(static_cast<size_t>(m), std::vector<int>(static_cast<size_t>(m), 0));
    std::vector<char> surplus(static_cast<size_t>(m), 0);
    std::vector<double> inv(static_cast<size_t>(m) * m, 0.0), t(static_cast<size_t>(m)), pi(static_cast<size_t>(m)), d(t);
    for (int i = 0; i < m; ++i) {
      col[i][i] = static_cast<int>(most[i]);
      inv[static_cast<size_t>(i) * m + i] = 1.0 / static_cast<double>(most[i]);
      t[i] = static_cast<double>(need[cls[i]]) / static_cast<double>(most[i]);
    }
    std::vector<long long> price(static_cast<size_t>(m));
    std::vector<int> enter(static_cast<size_t>(m));
    auto early = [&](const char* why) {
      lp.ended = why;
      return lp;
    };
    for (;; ++lp.rounds) {
      if (*steps_ > end || lp.rounds >= kMaxRounds || stop_(*steps_)) return early("a limit");
      double z = 0.0;
      std::fill(pi.begin(), pi.end(), 0.0);
      for (int k = 0; k < m; ++k) {
        if (surplus[k]) continue;
        z += t[k];
        for (int i = 0; i < m; ++i) pi[i] += inv[static_cast<size_t>(k) * m + i];
      }
      lp.value = z;
      *steps_ += 3LL * m * m;
      const int neg = static_cast<int>(std::min_element(pi.begin(), pi.end()) - pi.begin());
      bool slack = false;
      if (pi[neg] < -1e-9) {
        slack = true;
        std::fill(enter.begin(), enter.end(), 0);
        enter[neg] = -1;
      } else {
        // Integers from 0 to kUnit whatever pi is, so the sums stay below 2^54.
        long long paid = 0;
        for (int i = 0; i < m; ++i) {
          price[i] = pi[i] > 0.0 ? std::llround(std::min(pi[i], 1.0) * static_cast<double>(kUnit)) : 0;
          paid += price[i] * need[cls[i]];
        }
        const long long v = best_filling(cls, most, price, &enter);
        if (v < 0) return early("too large a table");
        if (v > 0) lp.least = std::max(lp.least, (paid + v - 1) / v);
        if (static_cast<double>(v) <= static_cast<double>(kUnit) * (1.0 + 1e-7) ||
            static_cast<double>(lp.least) >= std::ceil(z - 1e-6)) {
          break;
        }
      }
      // The pivot.
      for (int k = 0; k < m; ++k) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += inv[static_cast<size_t>(k) * m + i] * enter[i];
        d[k] = s;
      }
      int leave = -1;
      double ratio = kInf;
      for (int k = 0; k < m; ++k) {
        if (d[k] <= 1e-9) continue;
        const double r = std::max(t[k], 0.0) / d[k];
        if (r < ratio - 1e-12 || (r <= ratio + 1e-12 && leave >= 0 && d[k] > d[leave])) ratio = std::min(ratio, r), leave = k;
      }
      if (leave < 0) return early("rounding");
      for (int i = 0; i < m; ++i) inv[static_cast<size_t>(leave) * m + i] /= d[leave];
      t[leave] = ratio;
      for (int k = 0; k < m; ++k) {
        if (k == leave || d[k] == 0.0) continue;
        for (int i = 0; i < m; ++i) inv[static_cast<size_t>(k) * m + i] -= d[k] * inv[static_cast<size_t>(leave) * m + i];
        t[k] -= d[k] * ratio;
      }
      col[leave] = enter;
      surplus[leave] = slack;
    }
    for (int k = 0; k < m; ++k) {
      std::vector<int> a;
      if (!surplus[k]) {
        a.assign(need.size(), 0);
        for (int i = 0; i < m; ++i) a[cls[i]] = col[k][i];
      }
      lp.filling.push_back(std::move(a));
      lp.times.push_back(t[k] > 0.0 ? std::min(t[k], static_cast<double>(kMaxDemand)) : 0.0);
    }
    return lp;
  }

 private:
  // The largest sum of price * a over the fillings, and one that has it. Exact: a bounded knapsack over the capacity,
  // the copies of a class in lots of 1, 2, 4, ... Returns -1 where the table would be too large.
  long long best_filling(const std::vector<int>& cls, const std::vector<long long>& most, const std::vector<long long>& price,
                         std::vector<int>* a) {
    const long long cap = f_.capacity;
    lots_.clear();
    for (size_t i = 0; i < cls.size(); ++i) {
      if (price[i] <= 0) continue;
      for (long long left = most[i], k = 1; left > 0; k *= 2) {
        const long long take = std::min(k, left);
        lots_.push_back({static_cast<int>(i), take});
        left -= take;
      }
    }
    if (static_cast<long long>(lots_.size()) * (cap + 1) > table_) return -1;
    value_.assign(static_cast<size_t>(cap) + 1, 0);
    mark_.assign(lots_.size() * (static_cast<size_t>(cap) + 1), 0);
    for (size_t l = 0; l < lots_.size(); ++l) {
      const long long w = lots_[l].second * f_.sizes[cls[lots_[l].first]].size, v = lots_[l].second * price[lots_[l].first];
      char* mark = mark_.data() + l * (static_cast<size_t>(cap) + 1);
      for (long long c = cap; c >= w; --c) {
        const long long x = value_[c - w] + v;
        if (x > value_[c]) value_[c] = x, mark[c] = 1;
      }
      *steps_ += cap + 1 - w;  // most * size <= cap
    }
    std::fill(a->begin(), a->end(), 0);
    long long c = cap;
    for (size_t l = lots_.size(); l-- > 0;) {
      if (!mark_[l * (static_cast<size_t>(cap) + 1) + static_cast<size_t>(c)]) continue;
      (*a)[lots_[l].first] += static_cast<int>(lots_[l].second);
      c -= lots_[l].second * f_.sizes[cls[lots_[l].first]].size;
    }
    return value_[cap];
  }

  const Form& f_;
  long long table_;
  const std::function<bool(long long)>& stop_;
  long long* steps_;
  std::vector<std::pair<int, long long>> lots_;
  std::vector<long long> value_;
  std::vector<char> mark_;
};

// A collection of at most `bins` fillings that covers every need, from the LP of what is left: each filling as often as its
// value rounded down, or one of the most used once. Empty: none, or a limit.
std::vector<std::vector<int>> dive(Fillings& fill, Fillings::Lp lp, std::vector<long long> need, int variant,
                                   std::mt19937_64& rng, long long bins, const std::function<bool()>& over) {
  std::vector<std::vector<int>> out;
  auto put = [&](const std::vector<int>& a) {
    std::vector<int> b = a;
    bool any = false;
    for (size_t c = 0; c < b.size(); ++c) {
      b[c] = static_cast<int>(std::min<long long>(b[c], need[c]));
      need[c] -= b[c];
      any = any || b[c] > 0;
    }
    if (any) out.push_back(std::move(b));
    return any;
  };
  while (std::any_of(need.begin(), need.end(), [](long long d) { return d > 0; })) {
    if (static_cast<long long>(out.size()) >= bins || over()) return {};
    bool some = false;
    for (size_t k = 0; k < lp.filling.size(); ++k) {
      if (lp.filling[k].empty()) continue;
      for (long long r = static_cast<long long>(lp.times[k] + 1e-6); r > 0 && static_cast<long long>(out.size()) < bins; --r) {
        if (!put(lp.filling[k])) break;
        some = true;
      }
    }
    if (!some) {  // the largest fraction, or by the variant another one by chance
      size_t best = lp.filling.size();
      double most = -1.0;
      for (size_t k = 0; k < lp.filling.size(); ++k) {
        if (lp.filling[k].empty()) continue;
        const double w = variant == 0 ? lp.times[k] : lp.times[k] * std::uniform_real_distribution<double>(0.3, 1.0)(rng);
        if (w > most) most = w, best = k;
      }
      if (best == lp.filling.size() || !put(lp.filling[best])) return {};
    }
    if (std::none_of(need.begin(), need.end(), [](long long d) { return d > 0; })) break;
    lp = fill.solve(need, kPointSteps);
    if (lp.filling.empty()) return {};
  }
  return out;
}

// The point of the model with these fillings in the first bins. Null, or why it is none.
const char* place(const MipProblem& p, const Form& f, const std::vector<std::vector<int>>& bins, long long* steps,
                  const std::function<bool()>& over, std::vector<double>* x) {
  if (bins.size() > f.y.size()) return "more bins than the model has";
  x->assign(static_cast<size_t>(p.num_cols()), 0.0);
  std::vector<std::vector<std::pair<int, Index>>> in_bin(bins.size());  // the bin's items and their columns
  std::vector<long long> left(f.items.size());
  for (size_t i = 0; i < f.items.size(); ++i) {
    left[i] = f.items[i].need;
    for (const Index j : f.items[i].cols) {
      if (static_cast<size_t>(f.owner[j]) < bins.size()) in_bin[f.owner[j]].push_back({static_cast<int>(i), j});
    }
    *steps += static_cast<long long>(f.items[i].cols.size());
  }
  std::vector<Index> col_of(f.items.size(), -1);  // in the bin at hand
  for (size_t k = 0; k < bins.size(); ++k) {
    if (over()) return "a limit";
    (*x)[f.y[k]] = 1.0;
    for (const auto& [i, j] : in_bin[k]) col_of[i] = j;
    for (size_t c = 0; c < f.sizes.size(); ++c) {
      const std::vector<int>& items = f.sizes[c].items;
      if (bins[k][c] == 0) continue;
      if (items.size() == 1) {
        const Index j = col_of[items[0]];
        if (j < 0 || bins[k][c] > left[items[0]] || bins[k][c] > p.col_ub[j] + 1e-9) return "an item too many in a bin";
        (*x)[j] = bins[k][c];
        left[items[0]] -= bins[k][c];
        continue;
      }
      for (int r = bins[k][c]; r > 0; --r) {  // one more of the class: the item with the most left that still fits
        int best = -1;
        for (const int i : items) {
          const Index j = col_of[i];
          if (j >= 0 && left[i] > 0 && (*x)[j] + 1.0 <= p.col_ub[j] + 1e-9 && (best < 0 || left[i] > left[best])) best = i;
        }
        if (best < 0) return "an item too many in a bin";
        (*x)[col_of[best]] += 1.0;
        --left[best];
        *steps += static_cast<long long>(items.size());
        if (r % 4096 == 0 && over()) return "a limit";
      }
    }
    for (const auto& [i, j] : in_bin[k]) col_of[i] = -1;
    *steps += static_cast<long long>(f.sizes.size());
  }
  for (Index j = 0; j < p.num_cols(); ++j) {
    if ((*x)[j] < p.col_lb[j] - 1e-9 || (*x)[j] > p.col_ub[j] + 1e-9) return "a column's bound";
  }
  std::vector<double> act(static_cast<size_t>(p.num_rows()), 0.0);
  for (Index j = 0; j < p.num_cols(); ++j) {
    if ((*x)[j] == 0.0) continue;
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) act[p.A.index[q]] += p.A.value[q] * (*x)[j];
    *steps += p.A.end(j) - p.A.begin(j);
  }
  *steps += p.num_cols() + p.num_rows();
  for (Index i = 0; i < p.num_rows(); ++i) {
    const double tol = 1e-9 * std::max(1.0, std::abs(act[i]));
    if (act[i] < p.row_lb[i] - tol || act[i] > p.row_ub[i] + tol) return "another row of the model";
  }
  return nullptr;
}

}  // namespace

const CandidateOrigin kPatternOrigin{"Pattern bound", "patterns", count_outcome};

int pattern_bound_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_PATTERN_BOUND");
    return v && *v ? std::atoi(v) : 1;  // on by default since T-1325
  }();
  const int o = g_mode.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_pattern_bound_mode(int mode) { g_mode.store(mode, std::memory_order_relaxed); }

PatternReport pattern_bound(const MipProblem& p, std::uint64_t seed, const PatternLimits& limits) {
  const auto t0 = std::chrono::steady_clock::now();
  PatternReport r;
  Form f;
  const std::function<bool(long long)> stop = [&](long long steps) { return limits.stop && limits.stop(steps); };
  auto done = [&]() -> PatternReport& {
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
  };
  if (const char* why = read_form(p, &f, &r.steps)) {
    r.reason = why;
    r.bins = f.owner.empty() ? 0 : static_cast<int>(f.y.size());  // how far it came
    return done();
  }
  r.recognised = true;
  r.bins = static_cast<int>(f.y.size()), r.items = static_cast<int>(f.items.size()), r.sizes = static_cast<int>(f.sizes.size());
  r.same = f.same, r.capacity = f.capacity, r.cost = f.cost, r.y = f.y;
  std::vector<long long> need;
  for (const SizeClass& c : f.sizes) need.push_back(c.need), r.demand += c.need;
  Fillings fill(f, limits.table, stop, &r.steps);
  const Fillings::Lp lp = fill.solve(need, kBoundSteps);
  r.rounds = lp.rounds, r.lp = lp.value, r.least = lp.least;
  if (lp.ended) {
    r.reason = r.no_point = lp.ended;
    return done();
  }
  if (!limits.point) {
    r.no_point = "none wanted";
    return done();
  }
  if (static_cast<long long>(f.y.size()) * static_cast<long long>(f.sizes.size()) > kMaxPoint) {
    r.no_point = "too many bins and sizes";
    return done();
  }
  const long long end = r.steps + kPointSteps;
  const std::function<bool()> over = [&] { return r.steps > end || stop(r.steps); };
  std::mt19937_64 rng(seed);
  long long best = static_cast<long long>(f.y.size());
  r.no_point = "none of the model's number of bins";
  std::vector<double> x;
  for (; r.tries < kMaxTries && best >= r.least; ++r.tries) {
    if (over()) break;
    const std::vector<std::vector<int>> bins = dive(fill, lp, need, r.tries, rng, best, over);
    if (bins.empty()) continue;
    if (const char* why = place(p, f, bins, &r.steps, over, &x)) {
      if (r.x.empty()) r.no_point = why;
      continue;
    }
    r.x = x, r.used = static_cast<long long>(bins.size()), r.no_point = "";
    best = r.used - 1;
  }
  if (!r.x.empty() && r.used < r.least) {
    r.contradiction = true;
    r.no_point = "it lies below the bound";
    r.x.clear(), r.least = 0;
  }
  return done();
}

}  // namespace milp
