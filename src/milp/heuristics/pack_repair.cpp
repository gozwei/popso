#include "milp/heuristics/pack_repair.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};

// Integers of the model are taken up to 2^40: with at most max_nnz of them in a sum, no sum leaves 64 bits, and the
// check of the whole point (integer_point_holds), whose size is not limited, tests each addition.
constexpr double kMaxInt = 1099511627776.0;             // 2^40
constexpr long long kMaxSum = 4611686018427387904LL;    // 2^62
constexpr long long kPollSteps = 4096;                  // steps between two looks at the solve's limits

bool is_integer(double v) { return std::abs(v) <= kMaxInt && v == std::floor(v); }

// s += a, false past +-2^62.
bool add_checked(long long& s, long long a) {
  if (a > 0 ? s > kMaxSum - a : s < -kMaxSum - a) return false;
  s += a;
  return true;
}

enum class RowKind : char { Item, Capacity, Chain };

// The recognised model. Items in row order, bins in the order of their open columns.
struct Packing {
  Index items = 0, bins = 0;
  long long capacity = 0;
  std::vector<Index> open;         // per bin: its unit-cost column
  std::vector<long long> weight;   // per item (0: no usable column seen)
  std::vector<Index> choice;       // items x bins: the last usable column of the pair, -1 without one
  std::vector<Index> chain;        // the bins in the order of y_k >= y_next (empty: no such rows)
  Index at(Index item, Index bin) const { return choice[static_cast<size_t>(item) * bins + bin]; }
};

// The first pass: sizes, then the sides of the rows, then the columns, up to the first that does not fit. No memory.
const char* first_pass(const MipProblem& p, const PackRepairLimits& lim, Index& items, Index& bins, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  if (p.display_sense < 0.0) return "a maximization";
  if (p.offset != 0.0) return "an objective offset";
  const Index n = p.num_cols(), m = p.num_rows();
  if (m < lim.min_items + lim.min_bins || m > lim.max_rows || n > lim.max_cols || p.A.nnz() > lim.max_nnz) {
    return "the size";
  }
  items = bins = 0;
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == 1.0 && ub == 1.0) ++items;
    else if (!((lb == -kInf && ub == 0.0) || (lb == 0.0 && ub == kInf))) return "a row's sides";
  }
  if (items < lim.min_items || items > lim.max_items) return "the number of items";
  for (Index j = 0; j < n; ++j) {
    ++work;
    if (!p.is_int[j] || p.col_lb[j] != 0.0 || p.col_ub[j] != 1.0) return "a column that is not binary";
    const bool open = p.cost[j] == 1.0;
    if (!open && p.cost[j] != 0.0) return "a cost";
    bins += open;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      ++work;
      const double a = p.A.value[k], lb = p.row_lb[p.A.index[k]];
      if (lb == 1.0) {
        if (open) return "an open column in an item row";
        if (a != 1.0) return "an item row's coefficient";
      } else if (open) {
        if (!is_integer(a) || a == 0.0 || (a > 0.0 && a != 1.0) || (lb == 0.0 && a != 1.0 && a != -1.0)) {
          return "an open column's coefficient";
        }
      } else {
        if (lb == 0.0) return "an assignment column in a row >= 0";
        if (!is_integer(a) || a < 1.0) return "a weight";
      }
    }
  }
  if (bins < lim.min_bins || bins > lim.max_bins) return "the number of bins";
  // One capacity row per bin, and no other row than a whole chain's.
  if (m != items + bins && m != items + bins + (bins - 1)) return "the number of rows";
  return nullptr;
}

const char* recognise(const MipProblem& p, const PackRepairLimits& lim, Packing& M, PackRepairReport& r) {
  if (const char* why = first_pass(p, lim, M.items, M.bins, r.scan_work)) {
    r.early = true;
    return why;
  }
  const Index n = p.num_cols(), m = p.num_rows(), B = M.bins;
  r.scan_work += 2 * static_cast<long long>(m) + 2 * static_cast<long long>(n) + 2 * static_cast<long long>(p.A.nnz());
  // The rows by their open columns: one with coefficient -C and any weights: a capacity row; two, +1 and -1, and
  // nothing else: a step of the chain.
  struct Open {
    Index bin = -1;
    long long a = 0;
  };
  // Per row: its open columns, their number, the others', its kind, its item and its bin. Per bin: its open column, its
  // capacity row seen, its neighbours in the chain, the chain. Per item: its weight and a choice per bin.
  r.scratch_bytes = static_cast<long long>(m) * static_cast<long long>(sizeof(std::array<Open, 2>) + sizeof(RowKind) +
                                                                       4 * sizeof(Index)) +
                    static_cast<long long>(B) * static_cast<long long>(1 + 4 * sizeof(Index)) +
                    M.items * (static_cast<long long>(sizeof(long long)) + B * static_cast<long long>(sizeof(Index)));
  std::vector<std::array<Open, 2>> opens(static_cast<size_t>(m));
  std::vector<Index> n_open(static_cast<size_t>(m), 0), n_other(static_cast<size_t>(m), 0);
  M.open.reserve(static_cast<size_t>(B));
  for (Index j = 0; j < n; ++j) {
    const bool open = p.cost[j] == 1.0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (!open) {
        ++n_other[i];
        continue;
      }
      if (n_open[i] >= 2) return "a row with three open columns";
      opens[i][n_open[i]++] = {static_cast<Index>(M.open.size()), static_cast<long long>(p.A.value[k])};
    }
    if (open) M.open.push_back(j);
  }
  std::vector<RowKind> kind(static_cast<size_t>(m), RowKind::Item);
  std::vector<Index> item_of(static_cast<size_t>(m), -1), bin_of(static_cast<size_t>(m), -1);
  std::vector<char> has_row(static_cast<size_t>(B), 0);
  std::vector<Index> next(static_cast<size_t>(B), -1), prev(static_cast<size_t>(B), -1);
  Index items = 0, steps = 0;
  for (Index i = 0; i < m; ++i) {
    if (p.row_lb[i] == 1.0) {
      item_of[i] = items++;
      continue;
    }
    const bool le = p.row_ub[i] == 0.0;
    const Open &a = opens[i][0], &b = opens[i][1];
    if (le && n_open[i] == 1 && a.a <= -1) {
      if (M.capacity != 0 && -a.a != M.capacity) return "bins of different capacity";
      if (has_row[a.bin]) return "a bin with two capacity rows";
      M.capacity = -a.a;
      has_row[a.bin] = 1;
      kind[i] = RowKind::Capacity;
      bin_of[i] = a.bin;
    } else if (n_open[i] == 2 && n_other[i] == 0 && a.a * b.a == -1) {
      // y_k - y_next >= 0, or y_next - y_k <= 0.
      const bool first_is_next = (a.a == 1) == le;
      const Index to = first_is_next ? a.bin : b.bin, from = first_is_next ? b.bin : a.bin;
      if (next[from] >= 0 || prev[to] >= 0) return "a chain that branches";
      next[from] = to, prev[to] = from;
      kind[i] = RowKind::Chain;
      ++steps;
    } else {
      return "an unrelated row";
    }
  }
  if (std::find(has_row.begin(), has_row.end(), 0) != has_row.end()) return "a bin without a capacity row";
  if (steps > 0) {
    // Every bin has at most one successor and one predecessor: one path through all of them, or no chain.
    const Index first = static_cast<Index>(std::find(prev.begin(), prev.end(), -1) - prev.begin());
    if (first < B) {
      for (Index b = first; b >= 0; b = next[b]) M.chain.push_back(b);
    }
    if (static_cast<Index>(M.chain.size()) != B) return "a broken chain";
  }
  // The columns with one item row and one capacity row are the choices.
  M.weight.assign(static_cast<size_t>(M.items), 0);
  M.choice.assign(static_cast<size_t>(M.items) * B, -1);
  r.scan_work += static_cast<long long>(M.items) * B;
  for (Index j = 0; j < n; ++j) {
    if (p.cost[j] == 1.0) continue;
    Index item = -1, bin = -1, in_items = 0, in_bins = 0;
    long long w = 0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (kind[i] == RowKind::Item) item = item_of[i], ++in_items;
      else bin = bin_of[i], w = static_cast<long long>(p.A.value[k]), ++in_bins;  // no such column in a chain row
    }
    if (in_items == 0 || in_bins == 0) return "a column without an item or a bin";
    if (in_items > 1 || in_bins > 1) {
      ++r.shared;
      continue;
    }
    if (M.weight[item] != 0 && M.weight[item] != w) return "an item with two weights";
    M.weight[item] = w;
    // Of equal columns the last: presolve's dominated columns fix the others at 0, and a point with one of those open
    // would be lost there.
    Index& c = M.choice[static_cast<size_t>(item) * B + bin];
    ++(c < 0 ? r.usable : r.duplicates);
    c = j;
  }
  return nullptr;
}

using Packs = std::vector<std::vector<Index>>;  // per pack: its items

// Runs the steps of one call: counts them, and asks the solve's limits now and then.
struct Steps {
  const PackRepairLimits& lim;
  long long base;  // the recognition's
  long long done = 0, next_poll = 0;
  bool stopped = false;
  bool step(long long k = 1) {
    done += k;
    if (!stopped && done >= next_poll) {
      next_poll = done + kPollSteps;
      stopped = lim.stop && lim.stop(base + done);
    }
    return !stopped;
  }
};

// Items in `order` into the fullest pack they fit (the first of equals), else into a new one.
bool best_fit(const Packing& M, const std::vector<Index>& order, Packs& packs, std::vector<long long>& load, Steps& steps) {
  for (const Index i : order) {
    if (!steps.step(1 + static_cast<long long>(packs.size()))) return false;
    Index best = -1;
    for (Index b = 0; b < static_cast<Index>(packs.size()); ++b) {
      if (load[b] + M.weight[i] <= M.capacity && (best < 0 || load[b] > load[best])) best = b;
    }
    if (best < 0) {
      best = static_cast<Index>(packs.size());
      packs.emplace_back();
      load.push_back(0);
    }
    packs[best].push_back(i);
    load[best] += M.weight[i];
  }
  return true;
}

// Depth-first search for the items (weights descending) in left.size() packs: at each item the pack with the least room
// it fits in first, one of equals only (packs with the same room left are interchangeable).
struct Repack {
  const Packing& M;
  const std::vector<Index>& items;
  std::vector<long long> left;
  std::vector<int> place;
  long long& expansions;
  long long max_expansions;
  Steps& steps;
  bool exhausted = false;

  bool search(size_t d) {
    if (d == items.size()) return true;
    if (expansions >= max_expansions) {
      exhausted = true;
      return false;
    }
    ++expansions;
    const int k = static_cast<int>(left.size());
    if (!steps.step(k * k)) return false;
    const long long w = M.weight[items[d]];
    long long last = -1;  // the room of the pack tried last
    for (;;) {
      // The least room above `last` that takes the item (so each room once, ascending).
      int b = -1;
      for (int c = 0; c < k; ++c) {
        if (left[c] >= w && left[c] > last && (b < 0 || left[c] < left[b])) b = c;
      }
      if (b < 0) return false;
      last = left[b];
      left[b] -= w;
      place[d] = b;
      if (search(d + 1)) return true;
      left[b] += w;
      if (exhausted || steps.stopped) return false;
    }
  }
};

// One pack fewer, by the lightest k packs repacked into k - 1 (k = 2, 3, ..): the first k that works.
bool repack(const Packing& M, const PackRepairLimits& lim, const Packs& packs, const std::vector<long long>& load,
            Packs& out, std::vector<long long>& out_load, PackRepairReport& r, Steps& steps) {
  const int B = static_cast<int>(packs.size());
  std::vector<int> by_load(static_cast<size_t>(B));
  std::iota(by_load.begin(), by_load.end(), 0);
  std::stable_sort(by_load.begin(), by_load.end(), [&](int a, int b) { return load[a] < load[b]; });
  if (!steps.step(B)) return false;
  long long total = B > 0 ? load[by_load[0]] : 0;
  for (int k = 2; k <= std::min(lim.max_group, B); ++k) {
    total += load[by_load[k - 1]];
    if (total > (k - 1) * M.capacity) continue;
    ++r.groups;
    std::vector<Index> items;
    for (int a = 0; a < k; ++a) items.insert(items.end(), packs[by_load[a]].begin(), packs[by_load[a]].end());
    std::sort(items.begin(), items.end(),
              [&](Index a, Index b) { return M.weight[a] != M.weight[b] ? M.weight[a] > M.weight[b] : a < b; });
    if (!steps.step(static_cast<long long>(items.size()))) return false;
    Repack s{M, items, std::vector<long long>(static_cast<size_t>(k - 1), M.capacity),
             std::vector<int>(items.size(), -1), r.expansions, lim.max_expansions, steps};
    if (s.search(0)) {
      out.clear(), out_load.clear();
      for (int a = k; a < B; ++a) out.push_back(packs[by_load[a]]), out_load.push_back(load[by_load[a]]);
      for (int b = 0; b < k - 1; ++b) {
        out.emplace_back();
        out_load.push_back(M.capacity - s.left[b]);
        for (size_t d = 0; d < items.size(); ++d)
          if (s.place[d] == b) out.back().push_back(items[d]);
      }
      return true;
    }
    if (s.exhausted) r.exhausted = true;
    if (s.exhausted || steps.stopped) return false;
  }
  return false;
}

// A distinct bin for each pack that has a usable column for every item of it: augmenting paths (Kuhn), packs and bins in
// order. With a chain only its first packs.size() bins. `bin`: per pack.
struct Matcher {
  std::vector<std::vector<Index>> adj;  // per pack: positions in `allowed`
  std::vector<Index> owner;             // per position: its pack
  std::vector<int> seen;
  int round = 0;
  long long left;  // steps to max_match_steps
  Steps& steps;

  bool augment(Index pack) {
    for (const Index b : adj[pack]) {
      --left;
      if (left < 0 || !steps.step()) return false;
      if (seen[b] == round) continue;
      seen[b] = round;
      if (owner[b] < 0 || augment(owner[b])) {
        owner[b] = pack;
        return true;
      }
      if (left < 0 || steps.stopped) return false;
    }
    return false;
  }
};

const char* match(const Packing& M, const PackRepairLimits& lim, const Packs& packs, std::vector<Index>& bin,
                  PackRepairReport& r, Steps& steps) {
  ++r.mappings;
  r.edges = 0;
  const Index K = static_cast<Index>(packs.size());
  if (K > M.bins) return "more packs than bins";
  std::vector<Index> allowed = M.chain;
  if (allowed.empty()) {
    allowed.resize(static_cast<size_t>(M.bins));
    std::iota(allowed.begin(), allowed.end(), Index{0});
  } else {
    allowed.resize(static_cast<size_t>(K));  // y_k >= y_next: the open bins are the first ones
  }
  const Index P = static_cast<Index>(allowed.size());
  Matcher mt{std::vector<std::vector<Index>>(static_cast<size_t>(K)), std::vector<Index>(static_cast<size_t>(P), -1),
             std::vector<int>(static_cast<size_t>(P), 0), 0, lim.max_match_steps, steps};
  for (Index a = 0; a < K; ++a) {
    if (!steps.step(P * static_cast<long long>(packs[a].size()))) return "a limit of the solve";
    for (Index b = 0; b < P; ++b) {
      const bool ok = std::all_of(packs[a].begin(), packs[a].end(), [&](Index i) { return M.at(i, allowed[b]) >= 0; });
      if (ok) mt.adj[a].push_back(b);
    }
    r.edges += static_cast<long long>(mt.adj[a].size());
  }
  const char* why = nullptr;
  for (Index a = 0; a < K && !why; ++a) {
    ++mt.round;
    if (mt.augment(a)) continue;
    why = steps.stopped ? "a limit of the solve" : mt.left < 0 ? "the matching's limit" : "packs without a bin of their own";
  }
  r.match_steps += lim.max_match_steps - std::max(0LL, mt.left);
  r.match_limited = r.match_limited || mt.left < 0;
  if (why) return why;
  bin.assign(static_cast<size_t>(K), -1);
  for (Index b = 0; b < P; ++b)
    if (mt.owner[b] >= 0) bin[mt.owner[b]] = allowed[b];
  return nullptr;
}

// Everything after the recognition: null with a point in r.x, else why there is none.
const char* construct(const MipProblem& p, int mode, const PackRepairLimits& lim, const Packing& M, PackRepairReport& r,
                      Steps& steps) {
  for (Index i = 0; i < M.items; ++i) {
    if (M.weight[i] == 0) return "an item with shared columns only";
    if (M.weight[i] > M.capacity) return "an item heavier than a bin";
    r.total_weight += M.weight[i];
  }
  std::vector<Index> order(static_cast<size_t>(M.items));
  std::iota(order.begin(), order.end(), Index{0});
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return M.weight[a] > M.weight[b]; });
  Packs greedy, fewer;
  std::vector<long long> load, fewer_load;
  if (!steps.step(M.items) || !best_fit(M, order, greedy, load, steps)) return "a limit of the solve";
  r.greedy = static_cast<Index>(greedy.size());
  r.loads = load;
  if (mode >= 2 && repack(M, lim, greedy, load, fewer, fewer_load, r, steps)) {
    r.repaired = static_cast<Index>(fewer.size());
  }
  if (steps.stopped) return "a limit of the solve";
  std::vector<Index> bin;
  const Packs* packs = nullptr;
  const char* why = nullptr;
  if (r.repaired > 0) {
    r.loads = fewer_load;
    why = match(M, lim, fewer, bin, r, steps);
    if (!why) packs = &fewer;
    else ++r.mapping_failures;
  }
  if (!packs && !steps.stopped) {
    r.loads = load;
    why = match(M, lim, greedy, bin, r, steps);
    if (!why) packs = &greedy;
    else ++r.mapping_failures;
  }
  if (!packs) return why;
  // The pairs of the last matching, the point and the rows' activities in its check.
  r.scratch_bytes += r.edges * static_cast<long long>(sizeof(Index)) +
                     8 * (static_cast<long long>(p.num_cols()) + p.num_rows());
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  for (size_t a = 0; a < packs->size(); ++a) {
    x[M.open[bin[a]]] = 1.0;
    for (const Index i : (*packs)[a]) x[M.at(i, bin[a])] = 1.0;
  }
  if (pack_repair_hooks().constructed) pack_repair_hooks().constructed(x);
  steps.step(static_cast<long long>(p.num_cols()) + p.num_rows() + p.A.nnz());
  long long obj = 0;
  if (!integer_point_holds(p, x, &obj) || obj != static_cast<long long>(packs->size())) {
    r.invalid = true;
    return "the point does not hold the model";
  }
  if (steps.stopped) return "a limit of the solve";
  r.x = std::move(x);
  r.objective = static_cast<double>(obj);
  return nullptr;
}

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, early{0}, recognised{0}, improved{0}, exhausted{0}, limited{0}, map_failures{0},
      invalid{0}, points{0}, lost{0}, refused{0}, accepted{0}, scan_work{0}, work{0}, scan_ns{0}, ns{0}, scratch{0};
};
AtomicCounts g_counts;

}  // namespace

int pack_repair_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_PACK_REPAIR");
    return !v || !*v ? 2 : std::atoi(v);
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_pack_repair_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

PackRepairHooks& pack_repair_hooks() {
  static PackRepairHooks hooks;
  return hooks;
}

PackRepairReport pack_repair(const MipProblem& p, int mode, const PackRepairLimits& limits) {
  Timer timer;
  PackRepairReport r;
  Packing M;
  r.reason = recognise(p, limits, M, r);
  r.scan_seconds = timer.elapsed();
  if (r.reason) return r;
  r.recognised = true;
  r.items = M.items, r.bins = M.bins, r.capacity = M.capacity, r.chain = !M.chain.empty();
  Steps steps{limits, r.scan_work};
  r.reason = construct(p, mode, limits, M, r, steps);
  r.work = steps.done;
  r.seconds = timer.elapsed() - r.scan_seconds;
  return r;
}

bool integer_point_holds(const MipProblem& p, const std::vector<double>& x, long long* objective) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return false;
  const Index n = p.num_cols(), m = p.num_rows();
  if (static_cast<Index>(x.size()) != n) return false;
  std::vector<long long> act(static_cast<size_t>(m), 0);
  long long obj = 0;
  for (Index j = 0; j < n; ++j) {
    if (!is_integer(x[j]) || !(x[j] >= p.col_lb[j]) || !(x[j] <= p.col_ub[j])) return false;
    if (x[j] == 0.0) continue;
    const long long v = static_cast<long long>(x[j]);
    // |v a| <= 2^62 for |v| <= 2^22: enough here (binaries), and no product overflows.
    if (v > 4194304 || v < -4194304 || !is_integer(p.cost[j])) return false;
    if (!add_checked(obj, v * static_cast<long long>(p.cost[j]))) return false;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (!is_integer(p.A.value[k]) || !add_checked(act[p.A.index[k]], v * static_cast<long long>(p.A.value[k]))) {
        return false;
      }
    }
  }
  for (Index i = 0; i < m; ++i) {
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb != -kInf && (!is_integer(lb) || act[i] < static_cast<long long>(lb))) return false;
    if (ub != kInf && (!is_integer(ub) || act[i] > static_cast<long long>(ub))) return false;
  }
  if (objective) *objective = obj;
  return true;
}

const char* candidate_fault(const MipProblem& p, const std::vector<double>& x, double objective) {
  const Index n = p.num_cols();
  if (static_cast<Index>(x.size()) != n) return "its size";
  for (Index j = 0; j < n; ++j) {
    if (!std::isfinite(x[j])) return "a value that is not finite";
    if (x[j] < p.col_lb[j] || x[j] > p.col_ub[j]) return "a column's bounds";
    if (p.is_int[j] && x[j] != std::floor(x[j])) return "a fractional integer column";
  }
  if (!(p.max_violation_exact(x, 0.0) <= 1e-9)) return "a row";
  if (!(std::abs(p.objective(x) - objective) <= 1e-9 * std::max(1.0, std::abs(objective)))) return "its objective";
  return nullptr;
}

PackRepairCounts pack_repair_counts() {
  const AtomicCounts& g = g_counts;
  PackRepairCounts c;
  c.scans = g.scans, c.early = g.early, c.recognised = g.recognised, c.improved = g.improved;
  c.exhausted = g.exhausted, c.limited = g.limited, c.scratch_bytes = g.scratch;
  c.map_failures = g.map_failures, c.invalid = g.invalid, c.points = g.points;
  c.lost = g.lost, c.refused = g.refused, c.accepted = g.accepted;
  c.scan_work = g.scan_work, c.work = g.work, c.scan_ns = g.scan_ns, c.ns = g.ns;
  return c;
}

void count_pack_repair(const PackRepairReport& r) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.early += r.early;
  g.recognised += r.recognised;
  g.improved += r.repaired > 0;
  g.exhausted += r.exhausted;
  g.limited += r.exhausted || r.match_limited;
  g.scratch += r.scratch_bytes;
  g.map_failures += r.mapping_failures;
  g.invalid += r.invalid;
  g.points += !r.x.empty();
  g.scan_work += r.scan_work;
  g.work += r.work;
  g.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g.ns += static_cast<long long>(1e9 * r.seconds);
}

void count_candidate(CandidateOutcome o) {
  ++(o == CandidateOutcome::Lost ? g_counts.lost : o == CandidateOutcome::Refused ? g_counts.refused : g_counts.accepted);
}

const CandidateOrigin kPackRepairOrigin{"Pack repair", "pack repair", count_candidate};

}  // namespace milp
