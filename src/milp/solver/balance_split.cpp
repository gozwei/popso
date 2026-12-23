#include "milp/solver/balance_split.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <utility>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

using Limits = BalanceSplitLimits;
using Instance = BalanceSplitInstance;

// No product below leaves 64 bits: bins <= 64 times a side <= 2^40, the items <= 2^20.
static_assert(static_cast<double>(Limits::kMaxBins) * Limits::kMaxSide <= 4611686018427387904.0);  // 2^62

constexpr long long kPollSteps = 4096;  // work between two looks at the solve's limits

std::atomic<int> g_mode_override{-1}, g_break_override{-1};

int env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : def;
}

std::uint64_t splitmix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// The construction's random numbers, the same on every machine.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed ^ 0x6a09e667f3bcc909ULL) {}
  std::uint64_t next() { return splitmix(s); }
  Index below(Index n) {  // in [0, n), n > 0
    return static_cast<Index>(((next() >> 32) * static_cast<std::uint64_t>(n)) >> 32);
  }
  double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

// v an integer within +-kMaxSide, as one.
bool as_int(double v, long long* out) {
  constexpr double kSide = static_cast<double>(Limits::kMaxSide);
  if (!(v >= -kSide && v <= kSide) || v != std::floor(v)) return false;
  *out = static_cast<long long>(v);
  return true;
}

enum : std::uint8_t { kOther = 0, kChoice = 1, kCount = 2, kDeviation = 3 };  // rows
enum : std::uint8_t { kNone = 0, kX = 1, kF = 2, kA = 3 };                     // columns

// What can be told without allocating: the objective, every column integer, the costs 0 or 1 on binaries, the sides of
// the rows (equations at 0 or +-1, the other rows one-sided), the costed columns in inequalities only with coefficients
// +-1, and as many of their entries as inequalities.
const char* first_pass(const MipProblem& p, const Limits& lim, int broken, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  if (p.display_sense < 0.0) return "a maximization";
  if (p.offset != 0.0) return "an objective offset";
  const Index n = p.num_cols(), m = p.num_rows();
  if (n < 6 || m < 6 || n > lim.max_cols || m > lim.max_rows || p.A.nnz() > lim.max_nnz) return "the size";
  long long ones = 0, zeros = 0, sided = 0, paid = 0;
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == ub) {
      if (lb == 1.0 || lb == -1.0) ++ones;
      else if (lb == 0.0) ++zeros;
      else return "an equation with a side other than 0 and +-1";
    } else if ((lb == -kInf) != (ub == kInf)) {
      ++sided;
    } else {
      return "a ranged or free row";
    }
  }
  for (Index j = 0; j < n; ++j) {
    ++work;
    if (!p.is_int[j]) return "a continuous column";
    if (p.cost[j] == 0.0) continue;
    if (p.cost[j] != 1.0) return "a cost other than 0 and 1";
    if (p.col_ub[j] != 1.0 || (p.col_lb[j] != 0.0 && p.col_lb[j] != 1.0)) return "a costed column that is not binary";
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      ++work;
      const Index i = p.A.index[k];
      if (p.row_lb[i] == p.row_ub[i]) return "a costed column in an equation";
      if (p.A.value[k] != 1.0 && p.A.value[k] != -1.0) return "a costed column's coefficient";
    }
    paid += p.A.end(j) - p.A.begin(j);
  }
  if (paid == 0) return "no costed column";
  if (zeros < 2 || ones + (broken == 5 ? sided - paid : 0) < 2) return "too few choices or counts";
  if (broken == 5 ? paid > sided : paid != sided) return "inequalities other than deviations";
  if (balance_split_scratch_bound(p) > lim.max_scratch_bytes) return "the scratch";
  return nullptr;
}

Index find(std::vector<Index>& up, Index v) {
  while (up[v] != v) {
    up[v] = up[up[v]];
    v = up[v];
  }
  return v;
}

// The model's form after first_pass, into in. bytes: the tables.
const char* read_model(const MipProblem& p, const Limits& lim, int broken, Instance& in, long long& work,
                       long long& bytes) {
  const Index n = p.num_cols(), m = p.num_rows();
  const long long nnz = p.A.nnz();
  // Rows: their kind, length and the number of the item, count or deviation they are.
  // A choice row's coefficients: its side, 1 or -1 (-1 for the row as written times -1).
  std::vector<std::uint8_t> kind(m, kOther), paid_row(m, 0);
  std::vector<std::int8_t> side(m, 0);
  std::vector<Index> len(m, 0), id(m, -1);
  bytes += 3LL * m + 2LL * m * static_cast<long long>(sizeof(Index));
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      ++len[p.A.index[k]];
      if (p.cost[j] != 0.0) paid_row[p.A.index[k]] = 1;
    }
  }
  work += nnz + m;
  Index items = 0, counts = 0, devs = 0, bins = -1;
  for (Index i = 0; i < m; ++i) {
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == ub) {
      kind[i] = lb == 0.0 ? kCount : kChoice;
      side[i] = lb > 0.0 ? 1 : -1;
    } else if (paid_row[i]) {
      kind[i] = kDeviation;
    } else if (broken == 5 && ((lb == -kInf && ub == 1.0) || (lb == -1.0 && ub == kInf))) {
      kind[i] = kChoice;  // the control: at most one choice taken for exactly one
      side[i] = ub == 1.0 ? 1 : -1;
    } else {
      return "an inequality without a costed column";
    }
    if (kind[i] == kChoice) {
      if (bins < 0) bins = len[i];
      if (len[i] != bins) return "choices of different lengths";
      id[i] = items++;
    } else if (kind[i] == kCount) {
      id[i] = counts++;
    } else {
      if (len[i] != 2) return "a deviation of other than two entries";
      id[i] = devs++;
    }
  }
  if (bins < 2 || bins > Limits::kMaxBins) return "the number of bins";
  if (items > lim.max_items || items < 2) return "the number of items";
  if (counts < 2 * bins) return "too few counts";
  const Index K = bins, slots = items * K;
  // Columns: the choices (their place in `choice`), the counts (their count row), the indicators (in column order).
  std::vector<std::uint8_t> role(n, kNone);
  std::vector<Index> ref(n, -1), choice(slots, -1), taken(items, 0);
  // Count rows: their count column, its sign, the sign of the choices, and the choices (as places in `choice`).
  std::vector<Index> count_col(counts, -1), count_start(counts + 1, 0), fill;
  std::vector<std::int8_t> count_sign(counts, 0), choice_sign(counts, 0);
  // Deviation rows: the indicator and the count, the signs of their coefficients.
  std::vector<Index> dev_a(devs, -1), dev_f(devs, -1), dev_row(devs, -1);
  std::vector<std::int8_t> dev_a_sign(devs, 0), dev_f_sign(devs, 0);
  bytes += static_cast<long long>(n) * (1 + sizeof(Index)) + static_cast<long long>(slots + items) * sizeof(Index) +
           static_cast<long long>(counts) * (2 * sizeof(Index) + 2) + static_cast<long long>(devs) * (3 * sizeof(Index) + 2);
  for (Index i = 0; i < m; ++i) {
    if (kind[i] == kCount) count_start[id[i] + 1] = len[i] - 1;
    if (kind[i] == kDeviation) dev_row[id[i]] = i;
  }
  for (Index c = 0; c < counts; ++c) {
    if (count_start[c + 1] < 1) return "a count row of fewer than two entries";
    count_start[c + 1] += count_start[c];
  }
  fill.assign(count_start.begin(), count_start.end() - 1);
  std::vector<Index> members(static_cast<size_t>(count_start[counts]));
  bytes += static_cast<long long>(counts + members.size()) * sizeof(Index);
  std::vector<long long> f_lb(counts, 0), f_ub(counts, 0);
  bytes += 16LL * counts;
  Index paid = 0;
  for (Index j = 0; j < n; ++j) {
    const Index b = p.A.begin(j), e = p.A.end(j);
    if (b == e) return "a column in no row";
    work += e - b;
    if (p.cost[j] != 0.0) {
      role[j] = kA;
      ref[j] = paid++;
      for (Index k = b; k < e; ++k) {
        const Index i = p.A.index[k];
        if (kind[i] != kDeviation) return "a costed column outside the deviations";
        const Index d = id[i];
        if (dev_a[d] >= 0) return "a deviation with two costed columns";
        dev_a[d] = j;
        dev_a_sign[d] = p.A.value[k] > 0.0 ? 1 : -1;
      }
      continue;
    }
    Index choices = 0, item = -1;
    for (Index k = b; k < e; ++k) {
      const Index i = p.A.index[k];
      if (kind[i] != kChoice) continue;
      if (p.A.value[k] != side[i]) return "a choice's coefficient";
      ++choices, item = id[i];
    }
    if (choices > 1) return "a column in two choice rows";
    if (choices == 1) {
      if (p.col_lb[j] != 0.0 || p.col_ub[j] != 1.0) return "a choice that is not binary";
      role[j] = kX;
      ref[j] = item * K + taken[item];
      choice[ref[j]] = j;
      ++taken[item];
      for (Index k = b; k < e; ++k) {
        const Index i = p.A.index[k];
        if (kind[i] == kChoice) continue;
        if (kind[i] != kCount) return "a choice in a deviation";
        const double a = p.A.value[k];
        if (a != 1.0 && a != -1.0) return "a choice's coefficient in a count";
        const Index c = id[i];
        const std::int8_t s = a > 0.0 ? 1 : -1;
        if (choice_sign[c] == 0) choice_sign[c] = s;
        if (choice_sign[c] != s) return "a count row with choices of both signs";
        if (fill[c] == count_start[c + 1]) return "a count row with two counts";
        members[fill[c]++] = ref[j];
      }
      continue;
    }
    role[j] = kF;
    Index rows = 0;
    for (Index k = b; k < e; ++k) {
      const Index i = p.A.index[k];
      const double a = p.A.value[k];
      if (a != 1.0 && a != -1.0) return "a count's coefficient";
      if (kind[i] == kCount) {
        if (++rows > 1) return "a column in two count rows";
        const Index c = id[i];
        if (count_col[c] >= 0) return "a count row with two counts";
        count_col[c] = j;
        count_sign[c] = a > 0.0 ? 1 : -1;
        ref[j] = c;
      } else {
        dev_f[id[i]] = j;
        dev_f_sign[id[i]] = a > 0.0 ? 1 : -1;
      }
    }
    if (rows == 0) return "a column in neither a choice nor a count row";
    const Index c = ref[j];
    const double lb = p.col_lb[j], ub = p.col_ub[j];
    // A count is at least 0 and at most the items: a lower bound up to 0 or an upper one from 2^40 on says nothing.
    constexpr double kSide = static_cast<double>(Limits::kMaxSide);
    long long l = 0, u = Limits::kMaxSide;
    if (lb >= kSide || ub < 0.0) return "a count without a value";
    if (lb > 0.0 && !as_int(lb, &l)) return "a count's bound";
    if (ub < kSide && !as_int(ub, &u)) return "a count's bound";
    if (l > u) return "a count without a value";
    f_lb[c] = l, f_ub[c] = u;
  }
  for (Index c = 0; c < counts; ++c) {
    if (count_col[c] < 0) return "a count row without a count";
    if (choice_sign[c] != -count_sign[c]) return "a count row's signs";
    if (fill[c] != count_start[c + 1]) return "a count row with other columns";  // cannot be: its length
  }
  // The deviations: per count its indicator and target, from F - A <= t and F + A >= t (each as written or negated).
  std::vector<Index> f_a(counts, -1), f_up(counts, -1), f_down(counts, -1);
  std::vector<long long> f_t(counts, 0);
  bytes += static_cast<long long>(counts) * (3 * sizeof(Index) + 8);
  for (Index d = 0; d < devs; ++d) {
    ++work;
    if (dev_a[d] < 0 || dev_f[d] < 0 || role[dev_f[d]] != kF) return "a deviation without an indicator and a count";
    const Index i = dev_row[d], c = ref[dev_f[d]];
    const double s = dev_f_sign[d];
    const double lo = s > 0 ? p.row_lb[i] : -p.row_ub[i], hi = s > 0 ? p.row_ub[i] : -p.row_lb[i];
    const bool up = dev_a_sign[d] * dev_f_sign[d] < 0;  // F - A <= t
    if (up ? hi == kInf : lo == -kInf) return "a deviation's side";
    long long t = 0;
    if (!as_int(up ? hi : lo, &t) || t < 1) return "a target that is not a positive integer";
    Index& slot = up ? f_up[c] : f_down[c];
    if (slot >= 0) return "a count with two deviations on one side";
    slot = d;
    if (f_a[c] >= 0 && (f_a[c] != dev_a[d] || f_t[c] != t)) return "a count's two deviations with two indicators or targets";
    f_a[c] = dev_a[d], f_t[c] = t;
  }
  // The categories: an indicator's counts; the counts without one, by their sets of items.
  std::vector<std::vector<Index>> cats(static_cast<size_t>(paid));
  std::vector<Index> free_counts;
  for (Index c = 0; c < counts; ++c) {
    ++work;
    if (f_a[c] < 0) {
      free_counts.push_back(c);
      continue;
    }
    if ((f_up[c] < 0 || f_down[c] < 0) && broken != 4) return "a count with one side of its deviation";
    std::vector<Index>& own = cats[static_cast<size_t>(ref[f_a[c]])];
    if (static_cast<Index>(own.size()) == K) return "an indicator over more counts than bins";
    own.push_back(c);
  }
  std::vector<long long> target(static_cast<size_t>(paid));
  for (Index g = 0; g < paid; ++g) {
    const std::vector<Index>& own = cats[static_cast<size_t>(g)];
    if (static_cast<Index>(own.size()) != K) return "an indicator over fewer counts than bins";
    target[static_cast<size_t>(g)] = f_t[own[0]];
    for (const Index c : own) {
      if (f_t[c] != target[static_cast<size_t>(g)]) return "two targets of one indicator";
    }
  }
  if (paid + static_cast<Index>(free_counts.size()) / K > Limits::kMaxCategories) return "the number of categories";
  {
    std::vector<std::uint64_t> key(free_counts.size(), 0);
    for (size_t q = 0; q < free_counts.size(); ++q) {
      const Index c = free_counts[q];
      for (Index k = count_start[c]; k < count_start[c + 1]; ++k) {
        std::uint64_t h = static_cast<std::uint64_t>(members[k] / K) + 1;
        key[q] += splitmix(h);
      }
      work += count_start[c + 1] - count_start[c];
    }
    std::vector<size_t> perm(free_counts.size());
    std::iota(perm.begin(), perm.end(), size_t{0});
    const auto size_of = [&](Index c) { return count_start[c + 1] - count_start[c]; };
    std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
      const Index ca = free_counts[a], cb = free_counts[b];
      if (size_of(ca) != size_of(cb)) return size_of(ca) < size_of(cb);
      if (key[a] != key[b]) return key[a] < key[b];
      return ca < cb;
    });
    work += static_cast<long long>(perm.size()) * 8;
    for (size_t q = 0; q < perm.size();) {
      size_t e = q;
      while (e < perm.size() && key[perm[e]] == key[perm[q]] && size_of(free_counts[perm[e]]) == size_of(free_counts[perm[q]])) ++e;
      if (static_cast<Index>(e - q) != K) return "counts without an indicator that do not come K to one set of items";
      std::vector<Index> own;
      for (size_t r = q; r < e; ++r) own.push_back(free_counts[perm[r]]);
      cats.push_back(std::move(own));
      q = e;
    }
  }
  const Index C = static_cast<Index>(cats.size());
  if (C > Limits::kMaxCategories) return "the number of categories";
  // Each category: its K counts over one set of items, each item's K choices once.
  std::vector<Index> in_cat(items, -1), seen(items, -1), used(slots, -1), size(C, 0);
  bytes += static_cast<long long>(2 * items + slots) * sizeof(Index);
  Index serial = 0;
  for (Index g = 0; g < C; ++g) {
    const std::vector<Index>& own = cats[static_cast<size_t>(g)];
    for (Index r = 0; r < K; ++r) {
      const Index c = own[static_cast<size_t>(r)];
      const Index b = count_start[c], e = count_start[c + 1];
      work += e - b;
      if (r == 0) size[g] = e - b;
      else if (e - b != size[g] && broken != 2) return "counts of one category over different items";
      ++serial;
      for (Index k = b; k < e; ++k) {
        const Index s = members[k], i = s / K;
        if (r == 0) {
          if (in_cat[i] == g) return "an item twice in a count row";
          in_cat[i] = g;
        } else if (broken != 2) {
          if (in_cat[i] != g) return "counts of one category over different items";
          if (seen[i] == serial) return "an item twice in a count row";
          seen[i] = serial;
        }
        if (used[s] == g) return "a choice in two counts of one category";
        used[s] = g;
      }
    }
  }
  // The bins: the choices that one count row adds up are in one bin.
  std::vector<Index> up(slots);
  std::iota(up.begin(), up.end(), 0);
  bytes += static_cast<long long>(slots) * sizeof(Index);
  for (Index c = 0; c < counts; ++c) {
    for (Index k = count_start[c] + 1; k < count_start[c + 1]; ++k) {
      const Index a = find(up, members[k - 1]), b = find(up, members[k]);
      if (a != b) up[std::max(a, b)] = std::min(a, b);
    }
    work += 2 * (count_start[c + 1] - count_start[c]);
  }
  std::vector<Index> bin_of(slots, -1);  // by root
  bytes += static_cast<long long>(slots) * sizeof(Index);
  for (Index k = 0; k < K; ++k) {
    const Index r = find(up, k);
    if (bin_of[r] >= 0) return "an item with two choices in one bin";
    bin_of[r] = k;
  }
  in.items = items, in.bins = K, in.paid = paid;
  in.choice.assign(static_cast<size_t>(slots), -1);
  for (Index i = 0; i < items; ++i) {
    std::uint64_t bins_seen = 0;
    for (Index k = 0; k < K; ++k) {
      const Index b = bin_of[find(up, i * K + k)];
      if (b < 0) return "more choices of an item than bins it can be told apart in";
      if (bins_seen >> b & 1) return "an item with two choices in one bin";
      bins_seen |= std::uint64_t{1} << b;
      in.choice[static_cast<size_t>(i * K + b)] = choice[static_cast<size_t>(i * K + k)];
    }
    work += K;
  }
  in.indicator.assign(static_cast<size_t>(paid), -1);
  for (Index j = 0; j < n; ++j) {
    if (role[j] == kA) in.indicator[static_cast<size_t>(ref[j])] = j;
  }
  in.target = std::move(target);
  in.size = size;
  in.count.assign(static_cast<size_t>(C * K), -1);
  in.count_lb.assign(static_cast<size_t>(C * K), 0);
  in.count_ub.assign(static_cast<size_t>(C * K), 0);
  in.member.assign(static_cast<size_t>(items), 0);
  for (Index g = 0; g < C; ++g) {
    for (const Index c : cats[static_cast<size_t>(g)]) {
      const Index b = bin_of[find(up, members[count_start[c]])];
      const size_t at = static_cast<size_t>(g * K + b);
      if (in.count[at] >= 0) return "two counts of one category in one bin";
      in.count[at] = count_col[c];
      in.count_lb[at] = f_lb[c], in.count_ub[at] = f_ub[c];
    }
    const Index c = cats[static_cast<size_t>(g)][0];
    for (Index k = count_start[c]; k < count_start[c + 1]; ++k) {
      in.member[static_cast<size_t>(members[k] / K)] |= std::uint64_t{1} << g;
    }
    work += K + size[g];
  }
  bytes += static_cast<long long>(slots + 2 * paid + C + C * K) * sizeof(Index) + 16LL * C * K + 8LL * (items + paid);
  return nullptr;
}

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, early{0}, recognised{0}, proofs{0}, fixed{0}, already{0}, tried{0}, points{0},
      misses{0}, capped{0}, invalid{0}, used{0}, lost{0}, refused{0}, accepted{0}, scan_work{0}, work{0}, scan_ns{0},
      ns{0}, scratch{0};
};
AtomicCounts g_counts;

void count_outcome(CandidateOutcome o) {
  ++(o == CandidateOutcome::Lost ? g_counts.lost : o == CandidateOutcome::Refused ? g_counts.refused : g_counts.accepted);
}

BalanceSplitHooks g_hooks;

}  // namespace

const CandidateOrigin kBalanceSplitOrigin{"Balance split", "balance split", count_outcome};

int balance_split_mode() {
  static const int mode = env_int("MILP_BALANCE_SPLIT", 3);  // on by default since T-0993
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_balance_split_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

int balance_split_break() {
  static const int step = env_int("MILP_DEBUG_BALANCE_SPLIT", 0);
  const int o = g_break_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : step;
}

void set_balance_split_break(int step) { g_break_override.store(step, std::memory_order_relaxed); }

BalanceSplitHooks& balance_split_hooks() { return g_hooks; }

// The `bytes +=` of read_model and balance_split, each term at its largest: every row is one choice, count or deviation
// (items + counts + devs = m), the slots (items x bins) and the members of the count rows are entries (<= nnz each, as
// is the categories' sizes summed), the indicators columns (<= n), and categories and bins at most 64.
long long balance_split_scratch_bound(const MipProblem& p) {
  constexpr long long s = sizeof(Index), cb = Limits::kMaxCategories * Limits::kMaxBins;
  return static_cast<long long>(p.num_rows()) * (14 * s + 46) + static_cast<long long>(p.num_cols()) * (3 * s + 17) +
         static_cast<long long>(p.A.nnz()) * (7 * s) + (Limits::kMaxCategories + cb) * s + 24 * cb +
         Limits::kMaxCategories * (2 * s + 32);
}

const char* balance_split_read(const MipProblem& p, const BalanceSplitLimits& limits, BalanceSplitInstance* out,
                               long long* work, bool* early, long long* scratch_bytes) {
  long long w = 0, bytes = 0;
  const int broken = balance_split_break();
  const char* why = first_pass(p, limits, broken, w);
  if (early) *early = why != nullptr;
  if (!why) {
    Instance in;
    why = read_model(p, limits, broken, in, w, bytes);
    if (!why && out) *out = std::move(in);
  }
  if (work) *work += w;
  if (scratch_bytes) *scratch_bytes += bytes;
  return why;
}

std::vector<int> balance_split_prove(const BalanceSplitInstance& in, int broken) {
  std::vector<int> out(static_cast<size_t>(in.paid), 0);
  const long long K = in.bins;
  for (Index g = 0; g < in.paid; ++g) {
    const long long t = in.target[static_cast<size_t>(g)];
    // A_g = 0 asks F_gk = t in every bin; the counts of g sum to |g| at every point of the model.
    if (in.size[static_cast<size_t>(g)] != K * t) {
      out[static_cast<size_t>(g)] = 1;
      continue;
    }
    for (Index k = 0; k < in.bins; ++k) {
      const long long lb = in.count_lb[static_cast<size_t>(g * K + k)], ub = in.count_ub[static_cast<size_t>(g * K + k)];
      if (t < lb || t > ub || (broken == 3 && (t == lb || t == ub))) {
        out[static_cast<size_t>(g)] = 2;
        break;
      }
    }
    if (out[static_cast<size_t>(g)] == 0 && broken == 1) out[static_cast<size_t>(g)] = -1;  // the control: wrong
  }
  return out;
}

BalanceSplitPlacement balance_split_place(const BalanceSplitInstance& in, const std::vector<long long>& lo,
                                          const std::vector<long long>& hi, std::uint64_t seed,
                                          const BalanceSplitLimits& lim) {
  BalanceSplitPlacement out;
  const Index n = in.items, K = in.bins, C = in.categories();
  for (Index g = 0; g < C; ++g) {
    const long long l = lo[static_cast<size_t>(g)], u = hi[static_cast<size_t>(g)], s = in.size[static_cast<size_t>(g)];
    if (l < 0 || l > u || K * l > s || K * u < s) {
      out.reason = "a category whose items cannot meet its interval in every bin";
      return out;
    }
  }
  Rng rng(seed);
  std::vector<Index> order(static_cast<size_t>(n)), pos(static_cast<size_t>(n)), bin(static_cast<size_t>(n), -1);
  std::iota(order.begin(), order.end(), 0);
  std::vector<char> left(static_cast<size_t>(n), 0);
  std::vector<Index> mstart(static_cast<size_t>(C) + 1), mfill(static_cast<size_t>(C)), mlist;
  std::vector<long long> ng(static_cast<size_t>(C)), want_lo(static_cast<size_t>(C)), want_hi(static_cast<size_t>(C)),
      cl(static_cast<size_t>(C));
  struct Node {
    Index begin, end, first, h;
  };
  std::vector<Node> stack{{0, n, 0, K}};
  long long next_poll = kPollSteps;
  const auto over = [&] {
    if (out.work >= lim.budget) {
      out.capped = true, out.reason = "the construction's budget";
      return true;
    }
    if (lim.stop && out.work >= next_poll) {
      next_poll = out.work + kPollSteps;
      if (lim.stop(out.work)) {
        out.capped = true, out.reason = "a limit of the solve";
        return true;
      }
    }
    return false;
  };
  while (!stack.empty()) {
    const Node v = stack.back();
    stack.pop_back();
    const Index cnt = v.end - v.begin;
    if (v.h == 1) {
      for (Index k = v.begin; k < v.end; ++k) bin[static_cast<size_t>(order[static_cast<size_t>(k)])] = v.first;
      out.work += cnt;
      continue;
    }
    if (over()) return out;
    ++out.splits;
    const long long L = v.h / 2, R = v.h - L;
    // The members of each category here, and how many of them the left side takes.
    std::fill(ng.begin(), ng.end(), 0);
    for (Index k = v.begin; k < v.end; ++k) {
      for (std::uint64_t b = in.member[static_cast<size_t>(order[static_cast<size_t>(k)])]; b; b &= b - 1) {
        ++ng[static_cast<size_t>(std::countr_zero(b))];
      }
    }
    mstart[0] = 0;
    for (Index g = 0; g < C; ++g) mstart[static_cast<size_t>(g) + 1] = mstart[static_cast<size_t>(g)] + static_cast<Index>(ng[static_cast<size_t>(g)]);
    mlist.resize(static_cast<size_t>(mstart[static_cast<size_t>(C)]));
    std::copy(mstart.begin(), mstart.end() - 1, mfill.begin());
    for (Index k = v.begin; k < v.end; ++k) {
      const Index i = order[static_cast<size_t>(k)];
      for (std::uint64_t b = in.member[static_cast<size_t>(i)]; b; b &= b - 1) {
        mlist[static_cast<size_t>(mfill[static_cast<size_t>(std::countr_zero(b))]++)] = i;
      }
    }
    out.work += 2LL * (cnt + static_cast<long long>(mlist.size()));
    long long s_lo = 0, s_hi = cnt;
    for (Index g = 0; g < C; ++g) {
      const size_t q = static_cast<size_t>(g);
      want_lo[q] = std::max(L * lo[q], ng[q] - R * hi[q]);
      want_hi[q] = std::min(L * hi[q], ng[q] - R * lo[q]);
      if (want_lo[q] > want_hi[q]) {
        out.reason = "a split without room for a category";  // cannot be: the intervals were met above
        return out;
      }
      s_lo = std::max(s_lo, want_lo[q]);
      s_hi = std::min(s_hi, cnt - ng[q] + want_hi[q]);
    }
    if (s_lo > s_hi) {
      out.reason = "no size of the left half fits every category";
      return out;
    }
    const Index s = static_cast<Index>(std::clamp((2 * cnt * L + v.h) / (2 * v.h), s_lo, s_hi));
    const Index mid = v.begin + s;
    bool done = false;
    long long iterations = 0;
    for (int attempt = 0; attempt < std::max(1, lim.attempts) && !done && iterations < lim.split_iterations; ++attempt) {
      ++out.shuffles;
      for (Index k = cnt - 1; k > 0; --k) {
        const Index r = rng.below(k + 1);
        std::swap(order[static_cast<size_t>(v.begin + k)], order[static_cast<size_t>(v.begin + r)]);
      }
      std::fill(cl.begin(), cl.end(), 0);
      for (Index k = v.begin; k < v.end; ++k) {
        const Index i = order[static_cast<size_t>(k)];
        pos[static_cast<size_t>(i)] = k;
        left[static_cast<size_t>(i)] = k < mid;
        if (k < mid) {
          for (std::uint64_t b = in.member[static_cast<size_t>(i)]; b; b &= b - 1) ++cl[static_cast<size_t>(std::countr_zero(b))];
        }
      }
      out.work += 2LL * cnt;
      // Per category, whether the left count is below its range, at or below its low end, at or above its high end,
      // above it.
      std::uint64_t below = 0, low = 0, high = 0, above = 0;
      long long dist = 0;
      const auto mark = [&](Index g) {
        const size_t q = static_cast<size_t>(g);
        const std::uint64_t bit = std::uint64_t{1} << g;
        const long long c = cl[q];
        below = (below & ~bit) | (c < want_lo[q] ? bit : 0);
        low = (low & ~bit) | (c <= want_lo[q] ? bit : 0);
        high = (high & ~bit) | (c >= want_hi[q] ? bit : 0);
        above = (above & ~bit) | (c > want_hi[q] ? bit : 0);
      };
      for (Index g = 0; g < C; ++g) {
        mark(g);
        const size_t q = static_cast<size_t>(g);
        dist += std::max({0LL, want_lo[q] - cl[q], cl[q] - want_hi[q]});
      }
      long long best = dist, since = 0;
      while (dist > 0 && iterations < lim.split_iterations && since < lim.stagnation) {
        ++iterations, ++out.iterations;
        if (over()) return out;
        // A category off its range, uniformly; a pair across the split that moves it toward its range.
        const std::uint64_t off = below | above;
        Index pick = rng.below(std::popcount(off));
        std::uint64_t b = off;
        while (pick-- > 0) b &= b - 1;
        const Index g = std::countr_zero(b);
        const std::uint64_t bit = std::uint64_t{1} << g;
        const bool many = (above & bit) != 0;  // a member of g goes right; else one comes left
        const Index mb = mstart[static_cast<size_t>(g)], mn = mstart[static_cast<size_t>(g) + 1] - mb;
        const Index ob = many ? mid : v.begin, on = many ? v.end - mid : s;  // the other end's side
        int best_delta = INT_MAX;
        Index ba = -1, bb = -1;
        for (int t = 0; t < lim.pairs && on > 0 && mn > 0; ++t) {
          Index own = -1, other = -1;
          for (int r = 0; r < lim.retries && own < 0; ++r) {
            ++out.work;
            const Index i = mlist[static_cast<size_t>(mb + rng.below(mn))];
            if ((left[static_cast<size_t>(i)] != 0) == many) own = i;
          }
          if (own < 0) continue;
          for (int r = 0; r < lim.retries; ++r) {
            ++out.work;
            other = order[static_cast<size_t>(ob + rng.below(on))];
            if (!(in.member[static_cast<size_t>(other)] & bit)) break;
          }
          const Index a = many ? own : other, c = many ? other : own;  // a goes right, c comes left
          const std::uint64_t ma = in.member[static_cast<size_t>(a)], mc = in.member[static_cast<size_t>(c)];
          const std::uint64_t dec = ma & ~mc, inc = mc & ~ma;
          const int delta = std::popcount(dec & low) - std::popcount(dec & above) + std::popcount(inc & high) -
                            std::popcount(inc & below);
          ++out.work;
          if (delta < best_delta) {
            best_delta = delta, ba = a, bb = c;
            if (delta <= -2) break;
          }
        }
        if (ba < 0 || !(best_delta <= 0 || (best_delta <= 2 && rng.unit() < lim.uphill))) {
          ++since;
          continue;
        }
        const Index pa = pos[static_cast<size_t>(ba)], pb = pos[static_cast<size_t>(bb)];
        std::swap(order[static_cast<size_t>(pa)], order[static_cast<size_t>(pb)]);
        pos[static_cast<size_t>(ba)] = pb, pos[static_cast<size_t>(bb)] = pa;
        left[static_cast<size_t>(ba)] = 0, left[static_cast<size_t>(bb)] = 1;
        const std::uint64_t ma = in.member[static_cast<size_t>(ba)], mc = in.member[static_cast<size_t>(bb)];
        for (std::uint64_t d = ma & ~mc; d; d &= d - 1) --cl[static_cast<size_t>(std::countr_zero(d))];
        for (std::uint64_t d = mc & ~ma; d; d &= d - 1) ++cl[static_cast<size_t>(std::countr_zero(d))];
        for (std::uint64_t d = ma ^ mc; d; d &= d - 1) mark(std::countr_zero(d));
        out.work += std::popcount(ma ^ mc);
        dist += best_delta;
        ++out.moves;
        if (dist < best) best = dist, since = 0;
        else ++since;
      }
      done = dist == 0;
    }
    if (!done) {
      out.reason = "a split that found no balance";
      return out;
    }
    stack.push_back({mid, v.end, v.first + static_cast<Index>(L), static_cast<Index>(R)});
    stack.push_back({v.begin, mid, v.first, static_cast<Index>(L)});
  }
  out.bin = std::move(bin);
  return out;
}

BalanceSplitReport balance_split(MipProblem& p, int mode, bool point, std::uint64_t seed,
                                 const BalanceSplitLimits& limits) {
  BalanceSplitReport r;
  const Timer scan;
  Instance in;
  r.reason = balance_split_read(p, limits, &in, &r.scan_work, &r.early, &r.scratch_bytes);
  r.scan_seconds = scan.elapsed();
  if (r.reason) return r;
  r.recognised = true;
  const Index K = in.bins, C = in.categories();
  r.items = in.items, r.bins = K, r.paid = in.paid, r.others = C - in.paid;
  const Timer timer;
  const std::vector<int> proof = balance_split_prove(in, balance_split_break());
  r.work += static_cast<long long>(in.paid) * (K + 1);
  const bool fix = mode == 1 || mode == 3;
  std::vector<char> forced(static_cast<size_t>(in.paid), 0);
  for (Index g = 0; g < in.paid; ++g) {
    const Index a = in.indicator[static_cast<size_t>(g)];
    const int why = proof[static_cast<size_t>(g)];
    const bool already = p.col_lb[a] >= 1.0;
    forced[static_cast<size_t>(g)] = already || why > 0;
    if (why > 0) {
      ++(why == 1 ? r.by_size : r.by_bounds);
      if (already) {
        ++r.already;
      } else if (fix) {
        p.col_lb[a] = 1.0;
        r.fixed_cols.push_back(a);
      }
    } else if (why < 0 && fix && !already) {
      p.col_ub[a] = 0.0;
      r.zeroed_cols.push_back(a);
    }
  }
  r.fixed = static_cast<Index>(r.fixed_cols.size());
  r.tried_point = point && (mode == 2 || mode == 3);
  if (r.tried_point) {
    // The interval of counts per bin: the counts' bounds within the target, by one where the indicator is 1.
    std::vector<long long> lo(static_cast<size_t>(C)), hi(static_cast<size_t>(C));
    for (Index g = 0; g < C && !r.placed.reason; ++g) {
      const size_t q = static_cast<size_t>(g);
      long long l = in.count_lb[q * K], u = in.count_ub[q * K];
      for (Index k = 1; k < K; ++k) {
        if (in.count_lb[q * K + k] != l || in.count_ub[q * K + k] != u) {
          r.placed.reason = "counts of one category with other bounds in other bins";
          break;
        }
      }
      if (g < in.paid) {
        const long long a = forced[q] ? 1 : 0;
        l = std::max(l, in.target[q] - a), u = std::min(u, in.target[q] + a);
      }
      lo[q] = std::max(l, 0LL), hi[q] = std::min(u, static_cast<long long>(in.size[q]));
    }
    r.work += static_cast<long long>(C) * K;
    if (!r.placed.reason) {
      BalanceSplitLimits lim = limits;
      if (limits.stop) lim.stop = [&](long long work) { return limits.stop(r.scan_work + r.work + work); };
      r.placed = balance_split_place(in, lo, hi, seed, lim);
      r.work += r.placed.work;
      r.scratch_bytes += static_cast<long long>(in.items) * (3 * sizeof(Index) + 1) +
                         static_cast<long long>(C) * (2 * sizeof(Index) + 32) +
                         static_cast<long long>(std::accumulate(in.size.begin(), in.size.end(), 0LL)) * sizeof(Index);
    }
    if (!r.placed.bin.empty()) {
      std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
      std::vector<long long> got(static_cast<size_t>(C * K), 0);
      for (Index i = 0; i < in.items; ++i) {
        const Index b = r.placed.bin[static_cast<size_t>(i)];
        x[static_cast<size_t>(in.choice[static_cast<size_t>(i * K + b)])] = 1.0;
        for (std::uint64_t m = in.member[static_cast<size_t>(i)]; m; m &= m - 1) {
          ++got[static_cast<size_t>(std::countr_zero(m) * K + b)];
        }
      }
      for (size_t q = 0; q < got.size(); ++q) x[static_cast<size_t>(in.count[q])] = static_cast<double>(got[q]);
      for (Index g = 0; g < in.paid; ++g) {
        const Index a = in.indicator[static_cast<size_t>(g)];
        bool off = p.col_lb[a] >= 1.0;
        for (Index k = 0; k < K; ++k) off = off || got[static_cast<size_t>(g * K + k)] != in.target[static_cast<size_t>(g)];
        x[static_cast<size_t>(a)] = off ? 1.0 : 0.0;
      }
      if (g_hooks.constructed) g_hooks.constructed(x);
      r.work += static_cast<long long>(p.num_cols()) + p.num_rows() + p.A.nnz();
      r.scratch_bytes += 8LL * (static_cast<long long>(p.num_cols()) + p.num_rows() + C * K);
      long long objective = 0;
      if (!integer_point_holds(p, x, &objective)) {
        r.invalid = true;
        r.placed.reason = "the point does not hold the model";
      } else {
        r.x = std::move(x);
        r.objective = static_cast<double>(objective);
      }
      r.placed.bin.clear();
    }
    if (r.x.empty() && !r.placed.reason) r.placed.reason = "no point";
  }
  r.seconds = timer.elapsed();
  return r;
}

BalanceSplitCounts balance_split_counts() {
  const AtomicCounts& g = g_counts;
  BalanceSplitCounts c;
  c.scans = g.scans, c.early = g.early, c.recognised = g.recognised, c.proofs = g.proofs, c.fixed = g.fixed;
  c.already = g.already, c.tried = g.tried, c.points = g.points, c.misses = g.misses, c.capped = g.capped;
  c.invalid = g.invalid, c.used = g.used, c.lost = g.lost, c.refused = g.refused, c.accepted = g.accepted;
  c.scan_work = g.scan_work, c.work = g.work, c.scan_ns = g.scan_ns, c.ns = g.ns, c.scratch_bytes = g.scratch;
  return c;
}

void count_balance_split(const BalanceSplitReport& r) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.early += r.early;
  g.recognised += r.recognised;
  g.proofs += r.fixed > 0;
  g.fixed += r.fixed;
  g.already += r.already;
  g.tried += r.tried_point;
  g.points += !r.x.empty();
  g.misses += r.tried_point && r.x.empty() && !r.invalid;
  g.capped += r.placed.capped;
  g.invalid += r.invalid;
  g.used += r.fixed > 0 || !r.x.empty();
  g.scan_work += r.scan_work;
  g.work += r.work;
  g.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g.ns += static_cast<long long>(1e9 * r.seconds);
  g.scratch += r.scratch_bytes;
}

}  // namespace milp
