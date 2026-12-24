#include "milp/cuts/imp_clique.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "milp/core/interrupt.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};
std::atomic<int> g_break{0};
std::atomic<long long> g_interrupt_at{0}, g_looks{0};
std::mutex g_counts_mu;
ImpCliqueCounts g_counts;

constexpr double kMaxBound = 1e8;       // |U|
constexpr double kMinReduction = 1e-6;  // d_i below it: none (implied.cpp keeps no implied bound closer to the column's)
// From this reduction on, the pool's cleaning (clean_cut) drops the column's own coefficient of 1 beside it.
constexpr double kMaxReduction = 1e6;
constexpr double kMinViolation = 1e-6;  // as implied.cpp's test
constexpr double kMaxRounding = 1e-6, kMaxCarry = 1e-3;  // implied_end, in the column's units

ImpCliqueBreak broken() { return static_cast<ImpCliqueBreak>(g_break.load(std::memory_order_relaxed)); }

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

// The column's bound on the side `target` (ImpCliqueCombiner::Evidence), as an upper bound of x or -x.
double bound_of(const MipProblem& p, Index target) {
  const Index x = target / 2;
  return target % 2 ? -p.col_lb[x] : p.col_ub[x];
}

double literal_value(const double* x, Index lit) { return lit % 2 ? 1.0 - x[lit / 2] : x[lit / 2]; }

}  // namespace

bool imp_clique_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_IMP_CLIQUE");
    return v && *v && std::atoi(v) != 0;
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_imp_clique(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }
void set_imp_clique_break(ImpCliqueBreak b) { g_break.store(static_cast<int>(b), std::memory_order_relaxed); }
void set_imp_clique_interrupt(long long k) {
  g_looks.store(0, std::memory_order_relaxed);
  g_interrupt_at.store(k, std::memory_order_relaxed);
}

ImpCliqueCounts imp_clique_counts() {
  std::lock_guard<std::mutex> lk(g_counts_mu);
  return g_counts;
}

void add_imp_clique_counts(const ImpCliqueCounts& c) {
  std::lock_guard<std::mutex> lk(g_counts_mu);
  ImpCliqueCounts& g = g_counts;
  g.loops += c.loops, g.calls += c.calls, g.packings += c.packings, g.implied += c.implied, g.visits += c.visits;
  g.groups += c.groups, g.violated += c.violated, g.beyond += c.beyond, g.refused += c.refused, g.weak += c.weak;
  g.made += c.made, g.budget += c.budget, g.stopped += c.stopped, g.work += c.work, g.admitted += c.admitted;
  g.repeats += c.repeats, g.selected += c.selected, g.displaced += c.displaced, g.binding += c.binding;
  g.in_final_lp += c.in_final_lp, g.final_binding += c.final_binding;
}

bool is_imp_clique(const Cut& c) { return std::strcmp(c.origin, kImpCliqueOrigin) == 0; }

std::vector<char> imp_clique_repeats(const std::vector<Cut>& pool, long long* work) {
  std::vector<char> out(pool.size(), 0);
  auto mine = [](const Cut& c) { return c.pool_id < 0 && is_imp_clique(c); };
  auto support = [&](const Cut& c) {  // the entries are sorted by column (clean_cut)
    std::uint64_t h = 1469598103934665603ULL;
    for (Index j : c.idx) h = (h ^ static_cast<std::uint64_t>(j)) * 1099511628211ULL;
    *work += static_cast<long long>(c.idx.size());
    return h;
  };
  std::unordered_map<std::uint64_t, std::vector<size_t>> by_support;
  for (size_t k = 0; k < pool.size(); ++k) {
    if (mine(pool[k])) by_support[support(pool[k])].push_back(k);
  }
  if (by_support.empty()) return out;
  // Whether a says all that b says: both in units of b's largest coefficient.
  auto covers = [&](const Cut& a, const Cut& b) {
    if (a.idx != b.idx) return false;
    *work += static_cast<long long>(b.idx.size());
    size_t t = 0;
    for (size_t k = 1; k < b.val.size(); ++k) {
      if (std::abs(b.val[k]) > std::abs(b.val[t])) t = k;
    }
    const double f = b.val[t] / a.val[t], big = std::abs(b.val[t]);
    if (!(f > 0.0) || !std::isfinite(f)) return false;
    for (size_t k = 0; k < b.val.size(); ++k) {
      if (std::abs(f * a.val[k] - b.val[k]) > 1e-9 * big) return false;
    }
    return f * a.rhs <= b.rhs + 1e-9 * std::max(big, std::abs(b.rhs));
  };
  for (size_t k = 0; k < pool.size(); ++k) {
    const auto it = by_support.find(support(pool[k]));
    if (it == by_support.end()) continue;
    // One of its own that is marked itself has another one before it that covers both.
    for (size_t b : it->second) {
      if (b == k || out[b] || (mine(pool[k]) && (b < k || out[k]))) continue;
      if (covers(pool[k], pool[b])) out[b] = 1;
    }
  }
  return out;
}

bool ImpCliqueCombiner::look() {
  if (stopped_) return true;
  if (const long long at = g_interrupt_at.load(std::memory_order_relaxed); at > 0) {
    if (g_looks.fetch_add(1, std::memory_order_relaxed) + 1 == at) stopped_ = true;
  }
  if (interrupted_or_expired()) stopped_ = true;
  return stopped_;
}

void ImpCliqueCombiner::begin(const SepaContext& ctx) {
  ready_ = true;
  stopped_ = full_ = false;
  evidence_.clear(), groups_.clear(), lit_packing_.clear();
  offered_ = 0;
  n_ = {};
  const MipProblem& p = ctx.p;
  const SparseMatrix& R = ctx.lp.scaled_row_matrix();  // entry * row_unscale(row): the model's coefficient, exactly
  const bool any_side = broken() == ImpCliqueBreak::Exclusive;
  std::vector<std::pair<Index, Index>> member;  // (literal, packing row)
  std::vector<Index> lits;
  const size_t literals = 2 * static_cast<size_t>(p.num_cols());
  // The index (its start array twice while it is filled) and the list that it is made from.
  auto bytes = [&] { return (2 * (literals + 1) + member.size()) * sizeof(Index) + member.size() * sizeof(member[0]); };
  for (Index i = 0; i < ctx.num_problem_rows; ++i) {
    if (i % 1024 == 0 && look()) return;
    ++work_;
    const Index len = R.end(i) - R.begin(i);
    if (len < 2 || len > kImpCliqueRowLen) continue;
    const double us = ctx.lp.row_unscale(i);
    bool ok = true;
    for (Index k = R.begin(i); k < R.end(i) && ok; ++k, ++work_) ok = std::abs(R.value[k] * us) == 1.0 && binary(p, R.index[k]);
    if (!ok) continue;
    for (double sign : {1.0, -1.0}) {
      double side = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(side)) continue;
      lits.clear();
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        const bool negative = sign * R.value[k] < 0.0;  // -y = (1 - y) - 1
        lits.push_back(2 * R.index[k] + static_cast<Index>(negative));
        side += negative;
      }
      work_ += len;
      if (side != 1.0 && !any_side) continue;
      std::sort(lits.begin(), lits.end());
      const auto same_column = [](Index a, Index b) { return a / 2 == b / 2; };
      const bool twice = std::adjacent_find(lits.begin(), lits.end(), same_column) != lits.end();
      if (twice || !cut_row_exact(p, ctx.lp, i)) continue;
      work_ += len;
      for (Index l : lits) member.emplace_back(l, static_cast<Index>(n_.packings));
      ++n_.packings;
      if (bytes() > kImpCliqueScratch) {  // no index, no combinations
        n_.packings = 0, full_ = true;
        return;
      }
    }
  }
  lit_start_.assign(literals + 1, 0);
  for (const auto& m : member) ++lit_start_[static_cast<size_t>(m.first) + 1];
  for (size_t l = 0; l < literals; ++l) lit_start_[l + 1] += lit_start_[l];
  lit_packing_.resize(member.size());
  std::vector<Index> next(lit_start_.begin(), lit_start_.end() - 1);
  for (const auto& m : member) lit_packing_[static_cast<size_t>(next[static_cast<size_t>(m.first)]++)] = m.second;
  work_ += static_cast<long long>(2 * member.size());
  index_bytes_ = (lit_start_.size() + lit_packing_.size()) * sizeof(Index);
}

void ImpCliqueCombiner::offer(const MipProblem& p, Index x, Index y, double v0, double v1, bool upper, Index side) {
  if (stopped_ || full_ || lit_packing_.empty()) return;
  if (++offered_ % 1024 == 0 && look()) return;
  ++work_, ++n_.implied;
  const Index target = 2 * x + static_cast<Index>(!upper);
  const double bound = bound_of(p, target);
  if (!is_finite(bound) || std::abs(bound) > kMaxBound) return;
  // Per pair: its entry, and shares of the group and of the violated group that it can become a part of.
  constexpr size_t kPairBytes = sizeof(Evidence) + (sizeof(Group) + sizeof(std::pair<double, size_t>)) / 2;
  for (int v = 0; v < 2; ++v) {
    const double value = v ? v1 : v0, end = upper ? value : -value;
    if (!(bound - end > kMinReduction)) continue;
    const Index lit = 2 * y + static_cast<Index>(v == 0);
    for (Index k = lit_start_[static_cast<size_t>(lit)]; k < lit_start_[static_cast<size_t>(lit) + 1]; ++k) {
      if (n_.visits >= kImpCliqueVisits || index_bytes_ + (evidence_.size() + 1) * kPairBytes > kImpCliqueScratch) {
        full_ = true;
        return;
      }
      ++n_.visits, ++work_;
      if (evidence_.empty()) {
        evidence_.reserve(std::min(static_cast<size_t>(kImpCliqueVisits), (kImpCliqueScratch - index_bytes_) / kPairBytes));
      }
      evidence_.push_back({target, lit_packing_[static_cast<size_t>(k)], lit, side, end});
    }
  }
}

void ImpCliqueCombiner::close() {
  n_.budget = full_;
  if (stopped_) return;
  std::sort(evidence_.begin(), evidence_.end(), [](const Evidence& a, const Evidence& b) {
    return std::tie(a.target, a.packing, a.lit, a.end, a.side) < std::tie(b.target, b.packing, b.lit, b.end, b.side);
  });
  if (!evidence_.empty()) {
    const double size = static_cast<double>(evidence_.size());
    work_ += static_cast<long long>(size * std::log2(size + 1.0));
  }
  size_t kept = 0;
  for (size_t k = 0; k < evidence_.size();) {
    size_t e = k;
    bool several = false;
    for (; e < evidence_.size() && evidence_[e].target == evidence_[k].target &&
           evidence_[e].packing == evidence_[k].packing; ++e) {
      several = several || evidence_[e].lit != evidence_[k].lit;
    }
    if (several) {
      groups_.push_back({kept, e - k});
      for (size_t t = k; t < e; ++t) evidence_[kept++] = evidence_[t];
    }
    k = e;
  }
  evidence_.resize(kept);
  n_.groups = static_cast<long long>(groups_.size());
}

bool ImpCliqueCombiner::implied_end(const MipProblem& p, const DualSimplex& lp, Index side, Index x, int sense, Index lit,
                                    double* end, double* carry, long long* work) {
  const SparseMatrix& R = lp.scaled_row_matrix();
  const Index i = side / 2, y = lit / 2;
  const double sign = side % 2 ? -1.0 : 1.0, us = lp.row_unscale(i);
  const double b = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
  if (!is_finite(b)) return false;
  // a_x x <= b - a_y y - (the least the other columns can add).
  double s = b, mag = std::abs(b), ax = 0.0;
  bool has_y = false;
  const Index len = R.end(i) - R.begin(i);
  *work += len;
  for (Index k = R.begin(i); k < R.end(i); ++k) {
    const Index j = R.index[k];
    const double a = sign * (R.value[k] * us);
    if (j == x) {
      ax += a;
      continue;
    }
    double t = 0.0;
    if (j == y) {
      has_y = true;
      if (lit % 2 == 0) t = a;
    } else if (a != 0.0) {
      const double bnd = a > 0.0 ? p.col_lb[j] : p.col_ub[j];
      if (!is_finite(bnd)) return false;
      t = a * bnd;
    }
    s -= t;
    mag += std::abs(t);
  }
  const double a = sense * ax;
  if (!has_y || !(a > 0.0) || !std::isfinite(mag)) return false;
  const double err = implied_bound_margin(len, mag);
  if (!(err <= kMaxRounding * a)) return false;
  *work += len;
  const double miss = cut_row_exact(p, lp, i) ? 0.0 : std::nextafter(kCutRowTol / a, kInf);
  if (!(miss <= kMaxCarry)) return false;
  const double u = std::nextafter((s + err) / a, kInf);  // the margin covers the sum's rounding, and that of adding it
  if (!(std::abs(u) <= CutData::kMaxDerived)) return false;
  *end = u, *carry = miss;
  return true;
}

bool ImpCliqueCombiner::make(const SepaContext& ctx, const Group& g, Cut& c) {
  const Index target = evidence_[g.first].target, x = target / 2;
  const int sense = target % 2 ? -1 : 1;
  const double bound = bound_of(ctx.p, target);
  const ImpCliqueBreak brk = broken();
  c = Cut{};
  c.origin = kImpCliqueOrigin;
  c.idx = {x}, c.val = {static_cast<double>(sense)};
  double rhs = bound, carry = 0.0;
  for (size_t k = g.first; k < g.first + g.count;) {
    const Index lit = evidence_[k].lit;
    // The strongest of the literal's implied bounds whose row confirms it.
    bool found = false;
    double end = 0.0, miss = 0.0;
    for (; k < g.first + g.count && evidence_[k].lit == lit; ++k) {
      if (!found) found = implied_end(ctx.p, ctx.lp, evidence_[k].side, x, sense, lit, &end, &miss, &work_);
    }
    if (!found) continue;
    double d = std::nextafter(bound - end, -kInf);  // rounded down
    if (!(d > kMinReduction) || !(d < kMaxReduction)) continue;
    if (brk == ImpCliqueBreak::Endpoint) d *= 2.0;
    carry = std::max(carry, miss);
    const bool complemented = lit % 2 && brk != ImpCliqueBreak::Complement;
    c.idx.push_back(lit / 2);
    c.val.push_back(complemented ? -d : d);
    // d (1 - y): the constant goes to the side, rounded up.
    if (complemented) rhs = std::nextafter(rhs - d, kInf);
  }
  if (c.idx.size() < 3) return false;
  // At a point that misses its rows by kCutRowTol the one literal at 1 lets x go beyond its implied bound by that row's
  // carry; with none the column's bound holds.
  if (cut_row_tol() & kRowTolMir) rhs = std::nextafter(rhs + carry, kInf);
  if (cut_row_carry()) c.tol = carry;
  c.rhs = rhs;
  return true;
}

void ImpCliqueCombiner::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  ++n_.calls;
  std::vector<Cut> made;
  std::vector<std::pair<double, size_t>> order;  // (violation, group)
  if (!stopped_) {
    for (size_t k = 0; k < groups_.size(); ++k) {
      const Group& g = groups_[k];
      const Index target = evidence_[g.first].target;
      const double bound = bound_of(ctx.p, target), at = target % 2 ? -ctx.x[target / 2] : ctx.x[target / 2];
      double sum = 0.0, largest = 0.0;
      Index last = -1;
      for (size_t t = g.first; t < g.first + g.count; ++t) {
        const Evidence& e = evidence_[t];
        if (e.lit == last) continue;  // the literal's strongest bound is its first
        last = e.lit;
        const double part = (bound - e.end) * literal_value(ctx.x, e.lit);
        sum += part, largest = std::max(largest, part);
      }
      const double slack = bound - at;
      if (!(sum > slack + kMinViolation)) continue;
      ++n_.violated;
      n_.beyond += largest <= slack + kMinViolation;
      order.emplace_back(sum - slack, k);
    }
    work_ += static_cast<long long>(evidence_.size() + order.size());
  }
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  int tries = 0;
  for (const auto& [violation, k] : order) {
    if (tries++ == kImpCliqueTries || static_cast<int>(made.size()) == kImpCliqueCuts) {
      ++n_.budget;
      break;
    }
    if (look()) break;
    Cut c;
    if (!make(ctx, groups_[k], c)) {
      ++n_.refused;
      continue;
    }
    if (!(c.activity(ctx.x) - c.rhs > kMinViolation)) {
      ++n_.weak;
      continue;
    }
    // Two packing rows with the same literals here give the same cut.
    if (std::none_of(made.begin(), made.end(), [&](const Cut& o) { return c.repeats(o); })) made.push_back(std::move(c));
  }
  if (!stopped_) look();
  if (stopped_) {
    ++n_.stopped;
  } else {
    n_.made += static_cast<long long>(made.size());
    out.insert(out.end(), std::make_move_iterator(made.begin()), std::make_move_iterator(made.end()));
  }
  n_.work += work_;
  add_imp_clique_counts(n_);
  n_ = {};
}

}  // namespace milp
