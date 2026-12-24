#include "milp/cuts/cover_seq.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#include "milp/core/interrupt.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};
std::atomic<int> g_break{0};
std::atomic<long long> g_interrupt_at{0}, g_looks{0};
std::mutex g_counts_mu;
CoverSeqCounts g_counts;

constexpr double kIntegerLimit = 9007199254740992.0;  // 2^53

bool checked_add(std::int64_t& a, std::int64_t b) {
  if (b > 0 ? a > INT64_MAX - b : a < INT64_MIN - b) return false;
  a += b;
  return true;
}

bool as_integer(double v, std::int64_t& out) {
  if (!(std::abs(v) < kIntegerLimit) || v != std::round(v)) return false;
  out = static_cast<std::int64_t>(v);
  return true;
}

}  // namespace

bool cover_seq_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_COVER_SEQ");
    return v && *v && std::atoi(v) != 0;
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_cover_seq(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }
void set_cover_seq_break(CoverSeqBreak b) { g_break.store(static_cast<int>(b), std::memory_order_relaxed); }
void set_cover_seq_interrupt(long long k) {
  g_looks.store(0, std::memory_order_relaxed);
  g_interrupt_at.store(k, std::memory_order_relaxed);
}

bool cover_seq_knapsack(const std::vector<double>& a, double b, std::vector<std::int64_t>& w, std::int64_t& cap) {
  w.clear();
  if (!as_integer(b, cap)) return false;
  for (double v : a) {
    std::int64_t k = 0;
    if (!as_integer(v, k) || k == 0) return false;
    if (k < 0) {  // k x = k - k z with z = 1 - x
      k = -k;
      if (!checked_add(cap, k)) return false;
    }
    w.push_back(k);
  }
  return true;
}

CoverLift cover_seq_lift(const std::vector<std::int64_t>& w, std::int64_t cap, const std::vector<char>& in,
                         std::vector<std::int64_t>& coef, std::int64_t& rhs, long long& left, int max_lifted,
                         const std::function<bool()>& stop, CoverSeqBreak brk) {
  const size_t n = w.size();
  coef.assign(n, 0);
  rhs = 0;
  if (in.size() != n || cap < 0 || cap == INT64_MAX) return CoverLift::NoCover;
  std::int64_t weight = 0, lightest = INT64_MAX, members = 0;
  for (size_t k = 0; k < n; ++k) {
    if (w[k] <= 0) return CoverLift::NoCover;
    if (!in[k]) continue;
    if (!checked_add(weight, w[k])) return CoverLift::NoCover;
    lightest = std::min(lightest, w[k]);
    ++members;
  }
  // A cover, and none without its lightest member.
  if (members < 2 || weight <= cap || weight - lightest > cap) return CoverLift::NoCover;
  const std::int64_t r = members - 1;

  // least[v]: the least weight of a choice of the items so far with the left-hand side v, cap + 1 if there is none
  // within the capacity. A choice within the capacity has v <= r: the inequality so far is valid.
  const std::int64_t over = cap + 1;
  if (left < r + 1) return CoverLift::Budget;
  left -= r + 1;
  std::vector<std::int64_t> least(static_cast<size_t>(r) + 1, over);
  least[0] = 0;
  auto enter = [&](std::int64_t weight_k, std::int64_t c) {
    if (left < r + 1 - c) return false;
    left -= r + 1 - c;
    for (std::int64_t v = r; v >= c; --v) {
      const std::int64_t from = least[static_cast<size_t>(v - c)];
      // from + weight_k <= cap, without the sum
      if (from <= cap && weight_k <= cap - from) {
        std::int64_t& to = least[static_cast<size_t>(v)];
        to = std::min(to, from + weight_k);
      }
    }
    return true;
  };
  for (size_t k = 0; k < n; ++k) {
    if (!in[k]) continue;
    if (stop && stop()) return CoverLift::Stopped;
    coef[k] = 1;
    if (!enter(w[k], 1)) return CoverLift::Budget;
  }
  int lifted = 0;
  for (size_t k = 0; k < n && lifted < max_lifted; ++k) {
    if (in[k] || w[k] > cap) continue;
    if (stop && stop()) return CoverLift::Stopped;
    ++lifted;
    const std::int64_t beside = cap - w[k] - (brk == CoverSeqBreak::Capacity ? 1 : 0);
    std::int64_t q = r;
    while (q > 0 && least[static_cast<size_t>(q)] > beside) {
      if (left <= 0) return CoverLift::Budget;
      --left, --q;
    }
    coef[k] = r - q;
    // Without a coefficient it only takes capacity: the table stays.
    if (coef[k] > 0 && brk != CoverSeqBreak::StaleTable && !enter(w[k], coef[k])) return CoverLift::Budget;
  }
  rhs = r;
  return CoverLift::Done;
}

CoverSeqCounts cover_seq_counts() {
  std::lock_guard<std::mutex> lk(g_counts_mu);
  return g_counts;
}

void add_cover_seq_counts(const CoverSeqCounts& c) {
  std::lock_guard<std::mutex> lk(g_counts_mu);
  CoverSeqCounts& g = g_counts;
  g.loops += c.loops, g.rounds += c.rounds, g.sides += c.sides, g.exact += c.exact, g.covers += c.covers;
  g.hopeless += c.hopeless, g.lifted += c.lifted, g.positive += c.positive, g.raised += c.raised, g.weaker += c.weaker;
  g.weaker_violated += c.weaker_violated;
  g.violated += c.violated, g.budget += c.budget, g.stopped += c.stopped, g.transitions += c.transitions;
  g.work += c.work, g.admitted += c.admitted, g.unique += c.unique, g.same_cover += c.same_cover;
  g.same_clique += c.same_clique, g.same_hull += c.same_hull, g.same_aggregated += c.same_aggregated;
  g.same_other += c.same_other, g.same_self += c.same_self, g.selected += c.selected, g.displaced += c.displaced;
  g.binding += c.binding, g.in_final_lp += c.in_final_lp;
}

bool is_cover_seq(const Cut& c) { return std::strcmp(c.origin, kCoverSeqOrigin) == 0; }

void count_cover_seq_pool(const std::vector<Cut>& pool, CoverSeqCounts& c) {
  // Equal up to a positive factor, the side within the pool's safety margins (clean_cut).
  auto same = [](const Cut& a, const Cut& b) {
    if (a.idx != b.idx) return false;
    double sa = 0.0, sb = 0.0;
    for (double v : a.val) sa = std::max(sa, std::abs(v));
    for (double v : b.val) sb = std::max(sb, std::abs(v));
    if (!(sa > 0.0) || !(sb > 0.0)) return false;
    for (size_t k = 0; k < a.val.size(); ++k) {
      if (std::abs(a.val[k] / sa - b.val[k] / sb) > 1e-9) return false;
    }
    return std::abs(a.rhs / sa - b.rhs / sb) <= 1e-7 * std::max(1.0, std::abs(a.rhs / sa));
  };
  std::map<std::vector<Index>, std::vector<size_t>> by_columns;
  for (size_t k = 0; k < pool.size(); ++k) {
    if (is_cover_seq(pool[k]) && pool[k].pool_id < 0) by_columns[pool[k].idx];
  }
  if (by_columns.empty()) return;
  for (size_t k = 0; k < pool.size(); ++k) {
    if (const auto it = by_columns.find(pool[k].idx); it != by_columns.end()) it->second.push_back(k);
  }
  for (const auto& [columns, at] : by_columns) {
    for (size_t k : at) {
      if (!is_cover_seq(pool[k]) || pool[k].pool_id >= 0) continue;
      ++c.admitted;
      bool cover = false, clique = false, hull = false, aggregated = false, other = false, self = false;
      for (size_t i : at) {
        if (i == k || !same(pool[i], pool[k])) continue;
        const char* o = pool[i].origin;
        if (is_cover_seq(pool[i])) self = self || i < k;
        else if (std::strcmp(o, "cover") == 0) cover = true;
        else if (std::strcmp(o, "clique") == 0) clique = true;
        else if (std::strcmp(o, "rowhull") == 0) hull = true;
        else if (std::strcmp(o, "aggcover") == 0 || std::strcmp(o, "cagg") == 0) aggregated = true;
        else other = true;
      }
      ++(cover ? c.same_cover : clique ? c.same_clique : hull ? c.same_hull : aggregated ? c.same_aggregated
         : other ? c.same_other : self ? c.same_self : c.unique);
    }
  }
}

bool CoverSeqLifter::look() {
  if (const long long at = g_interrupt_at.load(std::memory_order_relaxed); at > 0) {
    if (g_looks.fetch_add(1, std::memory_order_relaxed) + 1 == at) stopped_ = true;
  }
  if (interrupted()) stopped_ = true;
  return stopped_;
}

void CoverSeqLifter::begin() {
  items_.clear(), w_.clear(), covers_.clear();
  n_ = CoverSeqCounts{};
  work_ = 0;
  stopped_ = false;
}

void CoverSeqLifter::offer(const std::vector<Item>& items, double b, bool exact) {
  if (items.size() > kCoverSeqItems || items.size() < 2) return;
  ++n_.sides;
  work_ += static_cast<long long>(items.size());
  if (!exact) return;
  std::vector<double> a;
  std::vector<Index> cols;
  for (const Item& it : items) a.push_back(it.a), cols.push_back(it.j);
  std::sort(cols.begin(), cols.end());
  if (std::adjacent_find(cols.begin(), cols.end()) != cols.end()) return;
  std::vector<std::int64_t> w;
  std::int64_t cap = 0;
  if (!cover_seq_knapsack(a, b, w, cap) || cap < 0) return;
  ++n_.exact;
  std::int64_t weight = 0, lightest = INT64_MAX, members = 0;
  double zsum = 0.0;
  for (size_t k = 0; k < items.size(); ++k) {
    if (!items[k].in) continue;
    if (!checked_add(weight, w[k])) return;
    lightest = std::min(lightest, w[k]);
    ++members;
    zsum += items[k].z;
  }
  if (members < 2 || weight <= cap || weight - lightest > cap) return;
  ++n_.covers;
  // Every coefficient is at most |C| - 1.
  const double r = static_cast<double>(members - 1);
  double most = zsum;
  int lifted = 0;
  for (size_t k = 0; k < items.size() && lifted < kCoverSeqLifted; ++k) {
    if (items[k].in || w[k] > cap) continue;
    ++lifted;
    most += r * std::max(0.0, items[k].z);
  }
  if (most <= r + 1e-6) {
    ++n_.hopeless;
    return;
  }
  covers_.push_back({items_.size(), items.size(), cap, r - zsum});
  items_.insert(items_.end(), items.begin(), items.end());
  w_.insert(w_.end(), w.begin(), w.end());
}

void CoverSeqLifter::finish(std::vector<Cut>& out) {
  // The transitions go to the covers with the least slack first, wherever their rows stand in the model.
  std::stable_sort(covers_.begin(), covers_.end(), [](const Cover& a, const Cover& b) { return a.slack < b.slack; });
  const CoverSeqBreak brk = static_cast<CoverSeqBreak>(g_break.load(std::memory_order_relaxed));
  long long left = kCoverSeqTransitions;
  std::vector<Cut> cuts;
  std::vector<std::int64_t> w, coef;
  std::vector<char> in;
  for (const Cover& c : covers_) {
    if (look()) break;
    const Item* it = items_.data() + c.first;
    w.assign(w_.begin() + static_cast<std::ptrdiff_t>(c.first), w_.begin() + static_cast<std::ptrdiff_t>(c.first + c.count));
    in.assign(c.count, 0);
    for (size_t k = 0; k < c.count; ++k) in[k] = it[k].in;
    std::int64_t side = 0;
    const CoverLift how = cover_seq_lift(w, c.cap, in, coef, side, left, kCoverSeqLifted, [&] { return look(); }, brk);
    work_ += static_cast<long long>(c.count);
    if (how == CoverLift::NoCover) continue;
    if (how != CoverLift::Done) {
      n_.budget += how == CoverLift::Budget;
      break;
    }
    ++n_.lifted;
    double lhs = 0.0;
    bool above = false, below = false;  // the prefix lifting's coefficient somewhere
    for (size_t k = 0; k < c.count; ++k) {
      const double v = static_cast<double>(coef[k]);
      lhs += v * it[k].z;
      if (in[k]) continue;
      n_.positive += coef[k] > 0;
      n_.raised += v > it[k].prefix;
      above = above || v > it[k].prefix;
      below = below || v < it[k].prefix;
    }
    const bool violated = lhs > static_cast<double>(side) + 1e-6;
    if (!above) {
      ++n_.weaker;
      n_.weaker_violated += below && violated;
      continue;
    }
    if (!violated) continue;
    Cut cut;
    cut.origin = kCoverSeqOrigin;
    bool fits = true;
    for (size_t k = 0; k < c.count && fits; ++k) {
      if (coef[k] == 0) continue;
      const bool complemented = it[k].a < 0.0;  // coef (1 - x)
      cut.idx.push_back(it[k].j);
      const bool turn = complemented && brk != CoverSeqBreak::Complement;
      cut.val.push_back(static_cast<double>(turn ? -coef[k] : coef[k]));
      if (complemented) fits = checked_add(side, -coef[k]);
    }
    if (!fits) continue;
    cut.rhs = static_cast<double>(side);
    cuts.push_back(std::move(cut));
  }
  n_.transitions = kCoverSeqTransitions - left;
  work_ += n_.transitions;
  if (!stopped_) look();
  if (stopped_) {
    ++n_.stopped;
  } else {
    n_.violated = static_cast<long long>(cuts.size());
    for (Cut& c : cuts) out.push_back(std::move(c));
  }
  n_.work = work_;
  add_cover_seq_counts(n_);
}

}  // namespace milp
