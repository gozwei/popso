#include "milp/solver/partition_max.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_tried{0}, g_proven{0}, g_capped{0}, g_stopped{0}, g_refused{0};

constexpr double kLargestOffset = 32767.0;

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

bool whole(double v) { return v == std::floor(v); }

}  // namespace

int partition_max_mode() {
  const char* v = std::getenv("MILP_PARTITION_MAX");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);
}

int partition_max_break() {
  const char* v = std::getenv("MILP_DEBUG_PARTITION_MAX");
  return !v || !*v ? 0 : std::atoi(v);
}

long long partition_max_debug_trials() {
  const char* v = std::getenv("MILP_DEBUG_PARTITION_MAX_TRIALS");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

PartitionCounts partition_max_counts() {
  return {g_looked.load(), g_tried.load(), g_proven.load(), g_capped.load(), g_stopped.load(), g_refused.load()};
}

bool partition_max_read(const Model& model, PartitionInstance* out, const char** reason, long long* looked, int broken) {
  long long seen = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  // n + n q columns and n + q + n q rows. Every x has an entry in an item's and one in a bin's equation, every load row one
  // of its z and 1 to n of the x.
  const Index cols = model.num_cols(), rows = model.num_rows(), q = rows - cols;
  const Index n = q >= 2 && q <= PartitionInstance::kMaxItems / 2 && cols % (q + 1) == 0 ? cols / (q + 1) : 0;
  if (n < PartitionInstance::kMinItems || n > PartitionInstance::kMaxItems || n < 2 * q || model.A.nnz() < 4 * n * q ||
      model.A.nnz() > (n + 3) * n * q) {
    return no("not the numbers of columns, rows and entries of 4 to 32 items in bins with their loads");
  }
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }

  // The rows. An equation with side 1 is an item's: no bin holds less than 2.
  enum class Kind { Item, Bin, Load };
  struct Row {
    Kind kind = Kind::Load;
    Index number = 0;   // among the rows of its kind
    double sign = 0.0;  // of a load row: the entry of its z, the entries of the x are -sign W
  };
  std::vector<Row> row(static_cast<size_t>(rows));
  std::vector<Index> sizes;
  Index items = 0, loads = 0;
  double offset = -1.0;
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    const double lb = model.row_lb[i], ub = model.row_ub[i];
    if (lb == ub) {
      if (lb == 1.0) {
        row[i] = {Kind::Item, items++, 0.0};
      } else {
        if (!(lb >= 2.0 && lb <= static_cast<double>(n) && whole(lb))) return no("an equation whose side is no bin size");
        row[i] = {Kind::Bin, static_cast<Index>(sizes.size()), 0.0};
        sizes.push_back(static_cast<Index>(lb));
      }
      continue;
    }
    if (is_finite(lb) == is_finite(ub)) return no("a row with no side or with two");
    const double side = is_finite(lb) ? -lb : ub;
    if (!(side >= 0.0 && side <= kLargestOffset && whole(side))) return no("a load row's constant that is not an integer in range");
    if (loads == 0) offset = side;
    if (side != offset) return no("load rows with different constants");
    row[i] = {Kind::Load, loads++, is_finite(lb) ? 1.0 : -1.0};
  }
  if (items != n || static_cast<Index>(sizes.size()) != q) return no("other numbers of items or bins");
  const Index size = *std::min_element(sizes.begin(), sizes.end());
  Index larger = 0;  // the bin that becomes the first one
  for (Index b = 1; b < q; ++b) larger = sizes[b] > sizes[larger] ? b : larger;
  if (std::count(sizes.begin(), sizes.end(), size) < q - 1) return no("more than one bin of another size");
  if (sizes[larger] + (q - 1) * size != n) return no("bin sizes that do not add up to the items");
  auto place = [&](Index b) { return b == larger ? 0 : b < larger ? b + 1 : b; };

  // The columns. table: per load row the W of its items, 0 where there is no entry.
  PartitionInstance in;
  in.items = n, in.bins = q, in.first = sizes[larger], in.size = size;
  in.offset = static_cast<uint32_t>(offset);
  const size_t sn = in.n(), sq = in.q();
  in.cell.assign(sn * sq, -1);
  std::vector<uint16_t> table(sn * sq * sn, 0);
  std::vector<Index> owner(sn * sq, -1), bin(sn * sq, -1);  // per load row its z, and its bin
  std::vector<Index> z;
  double most = -1.0;
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    const Index begin = model.A.begin(j), end = model.A.end(j);
    if (!is_integral_type(model.col_type[j])) {
      if (model.obj[j] != 1.0) return no("a continuous column whose cost is not 1");
      const double u = model.col_ub[j];
      if (!(model.col_lb[j] == 0.0 && u >= 0.0 && is_finite(u) && whole(u))) {
        return no("a continuous column whose bounds are not 0 and an integer");
      }
      if (z.empty()) most = u;
      if (u != most) return no("continuous columns with different bounds");
      if (static_cast<Index>(z.size()) == n || end - begin != q) return no("a continuous column without one row per bin");
      for (Index k = begin; k < end; ++k) {
        ++seen;
        const Index i = model.A.index[k];
        if (i < 0 || i >= rows || row[i].kind != Kind::Load) return no("a continuous column outside the load rows");
        if (model.A.value[k] != row[i].sign) return no("a continuous column's entry that is not 1 on the larger side");
        if (owner[row[i].number] >= 0) return no("two continuous columns in a load row");
        owner[row[i].number] = static_cast<Index>(z.size());
      }
      z.push_back(j);
      continue;
    }
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("an integer column whose bounds are not 0 and 1");
    if (model.obj[j] != 0.0) return no("an integer column with a cost");
    Index item = -1, b = -1;
    for (Index k = begin; k < end; ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (row[i].kind == Kind::Load) continue;
      Index& mine = row[i].kind == Kind::Item ? item : b;
      if (mine >= 0) return no("a binary of two items or two bins");
      if (model.A.value[k] != 1.0) return no("an entry of an equation that is not 1");
      mine = row[i].number;
    }
    if (item < 0 || b < 0) return no("a binary without an item or a bin");
    b = place(b);
    Index& cell = in.cell[item * q + b];
    if (cell >= 0) return no("two binaries of one item and bin");
    cell = j;
    for (Index k = begin; k < end; ++k) {
      const Row& r = row[model.A.index[k]];
      if (r.kind != Kind::Load) continue;
      const double w = -r.sign * model.A.value[k];
      if (!(w >= 1.0 && w <= 65535.0 && whole(w))) return no("a load that is not a positive integer in range");
      if (bin[r.number] >= 0 && bin[r.number] != b) return no("two bins in a load row");
      bin[r.number] = b;
      uint16_t& entry = table[static_cast<size_t>(r.number) * sn + static_cast<size_t>(item)];
      if (entry != 0) return no("two entries of a column in one row");
      entry = static_cast<uint16_t>(w);
    }
  }
  // Of the n q + n columns at most n are z and at most n q are x, so there are n, and one x for each item and bin.

  // The load rows: n q entries of the z in n q rows, at most one in each, so one in each. A row for each z and bin.
  std::vector<Index> at(sn * sq, -1);
  for (size_t r = 0; r < sn * sq; ++r) {
    ++seen;
    if (bin[r] < 0) return no("a load row without an item");
    Index& mine = at[static_cast<size_t>(owner[r] * q + bin[r])];
    if (mine >= 0) return no("two load rows of one continuous column and bin");
    mine = static_cast<Index>(r);
  }
  // Every bin has the loads of the first one.
  auto loads_of = [&](size_t i, size_t t) { return table.begin() + static_cast<std::ptrdiff_t>(at[i * sq + t]) * n; };
  if (broken != 2) {
    for (size_t i = 0; i < sn; ++i) {
      for (size_t t = 1; t < sq; ++t) {
        if (!std::equal(loads_of(i, 0), loads_of(i, 0) + n, loads_of(i, t))) return no("bins with different loads");
      }
    }
  }
  seen += static_cast<long long>(table.size());

  // The item that each z belongs to.
  in.weight.assign(sn * sn, 0);
  in.excess.assign(sn, -1);
  uint32_t largest_sum = 0;
  for (size_t i = 0; i < sn; ++i) {
    const auto w = loads_of(i, 0);
    const auto top = std::max_element(w, w + n);
    if (std::count(w, w + n, *top) != 1) return no("a load row without a single largest entry");
    const size_t item = static_cast<size_t>(top - w);
    if (in.excess[item] >= 0) return no("two continuous columns with their largest entry at one item");
    in.excess[item] = z[i];
    std::copy(w, w + n, in.weight.begin() + static_cast<std::ptrdiff_t>(item * sn));
    largest_sum = std::max(largest_sum, std::accumulate(w, w + n, uint32_t{0}));
  }
  // The search adds and divides in 16 bits (ceiling_of).
  if ((largest_sum + static_cast<uint32_t>(q) - 1) * static_cast<uint32_t>(q) >= uint32_t{1} << 16) return no("loads too large");
  const uint32_t any = std::max(largest_sum, in.offset);
  in.highest = broken == 5 ? any : static_cast<uint32_t>(std::min(static_cast<double>(any), offset + most));
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

namespace {

// The largest of d and the loads of each item's row, over the bins.
std::vector<uint32_t> peaks(const PartitionInstance& in, const std::vector<Index>& bin) {
  const size_t n = in.n();
  std::vector<uint32_t> load(in.q()), peak(n);
  for (size_t i = 0; i < n; ++i) {
    std::fill(load.begin(), load.end(), 0);
    for (size_t j = 0; j < n; ++j) load[static_cast<size_t>(bin[j])] += in.weight[i * n + j];
    peak[i] = std::max(in.offset, *std::max_element(load.begin(), load.end()));
  }
  return peak;
}

}  // namespace

std::optional<uint64_t> partition_max_cost(const PartitionInstance& in, const std::vector<Index>& bin) {
  uint64_t sum = 0;
  for (const uint32_t p : peaks(in, bin)) {
    if (p > in.highest) return std::nullopt;
    sum += p - in.offset;
  }
  return sum;
}

std::vector<double> partition_max_point(const PartitionInstance& in, const std::vector<Index>& bin) {
  const size_t n = in.n(), q = in.q();
  std::vector<double> x(n * (q + 1), 0.0);
  const std::vector<uint32_t> peak = peaks(in, bin);
  for (size_t j = 0; j < n; ++j) {
    x[static_cast<size_t>(in.cell[j * q + static_cast<size_t>(bin[j])])] = 1.0;
    x[static_cast<size_t>(in.excess[j])] = static_cast<double>(peak[j] - in.offset);
  }
  return x;
}

std::vector<Index> partition_max_bins(const PartitionInstance& in, const std::vector<double>& x) {
  constexpr double kTol = 1e-6;
  const size_t n = in.n(), q = in.q();
  if (x.size() != n * (q + 1)) return {};
  std::vector<Index> bin(n, -1), count(q, 0);
  for (size_t j = 0; j < n; ++j) {
    for (size_t t = 0; t < q; ++t) {
      const double v = x[static_cast<size_t>(in.cell[j * q + t])];
      if (std::abs(v) <= kTol) continue;
      if (!(std::abs(v - 1.0) <= kTol) || bin[j] >= 0) return {};  // a NaN as well
      bin[j] = static_cast<Index>(t);
      ++count[t];
    }
    if (bin[j] < 0) return {};
  }
  for (size_t t = 0; t < q; ++t) {
    if (count[t] != in.bin_size(t)) return {};
  }
  return bin;
}

namespace {

constexpr size_t kLanes = 32;
static_assert(kLanes == PartitionInstance::kMaxItems);

// One number per row of W, the rows in the search's order and the unused ones 0. Every one is at most the largest row sum or
// d, so below 2^15 (partition_max_read), and the sum of 32 of them below 2^20.
struct alignas(64) Lanes {
  std::array<uint16_t, kLanes> v;
};

constexpr uint32_t kTooHigh = uint32_t{1} << 30;  // in place of a bound: a load above the highest allowed

// ceil(x / r) for r >= 2 is ((x + r - 1) m) >> 16 with m = floor(2^16 / r) + 1: with y = x + r - 1 and m r = 2^16 + e,
// 1 <= e <= r, the product over 2^16 is y / r + y e / (2^16 r), less than 1 / r above y / r as y r < 2^16.
struct Ceiling {
  uint16_t more = 0, times = 0;
  static Ceiling of(size_t r) {
    return {static_cast<uint16_t>(r - 1), static_cast<uint16_t>((size_t{1} << 16) / r + 1)};
  }
  uint16_t operator()(uint16_t x) const {
    return static_cast<uint16_t>(static_cast<uint32_t>(static_cast<uint16_t>(x + more)) * times >> 16);
  }
};

inline uint16_t add(uint16_t a, uint16_t b) { return static_cast<uint16_t>(a + b); }
inline uint16_t sub(uint16_t a, uint16_t b) { return static_cast<uint16_t>(a - b); }

// The sum over the rows of peak(i), or kTooHigh where one is above `highest` (looked at only where one can be).
template <bool kLimited, class Peak>
inline uint32_t sum_of(uint16_t highest, Peak peak) {
  uint32_t sum = 0;
  uint16_t above = 0;
  for (size_t i = 0; i < kLanes; ++i) {
    const uint16_t m = peak(i);
    sum += m;
    if constexpr (kLimited) above = static_cast<uint16_t>(above | (m > highest ? 1 : 0));
  }
  return kLimited && above ? kTooHigh : sum;
}

class Enumeration {
 public:
  Enumeration(const PartitionInstance& in, const PartitionOptions& options)
      : in_(in), opt_(options), n_(in.n()), q_(in.q()), all_(n_ == kLanes ? ~uint32_t{0} : (uint32_t{1} << n_) - 1),
        larger_first_(in.first != in.size), base_(static_cast<uint32_t>(n_) * in.offset),
        highest_(static_cast<uint16_t>(in.highest)), frames_(q_ + 1), set_(q_, 0) {
    order_items();
    for (size_t r = 2; r <= q_; ++r) ceiling_[r] = Ceiling::of(r);
    if (opt_.witness.size() == n_) find_witness();
  }

  PartitionResult run() {
    uint32_t largest = in_.offset;
    for (size_t i = 0; i < n_; ++i) largest = std::max<uint32_t>(largest, frames_[0].left.v[i]);
    const bool limited = highest_ < largest, watch = has_witness_ || opt_.look;
    if (!opt_.bound) limit_ = std::numeric_limits<uint32_t>::max();
    if (asked()) {
      r_.end = PartitionEnd::Stopped;
    } else {
      r_.end = limited ? watch ? search<true, true>() : search<true, false>()
                       : watch ? search<false, true>() : search<false, false>();
    }
    if (opt_.broken == 4 && (r_.end == PartitionEnd::Trials || r_.end == PartitionEnd::Estimate)) r_.end = PartitionEnd::Complete;
    if (r_.end == PartitionEnd::Complete) lose("end");
    charge();
    return std::move(r_);
  }

 private:
  // The items as the search numbers them: by rising row sum (what is heavy goes into bins that its lighter companions
  // have fixed already: fewer sets priced than the other way round), then as given. twins_: per item, its class.
  void order_items() {
    std::vector<uint32_t> sum(n_, 0);
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = 0; j < n_; ++j) sum[i] += in_.weight[i * n_ + j];
    }
    order_.resize(n_);
    std::iota(order_.begin(), order_.end(), size_t{0});
    std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) { return sum[a] < sum[b]; });
    for (Lanes& c : column_) c.v.fill(0);
    Frame& f = frames_[0];
    f.done.v.fill(0), f.left.v.fill(0);
    for (size_t i = 0; i < n_; ++i) {
      for (size_t j = 0; j < n_; ++j) column_[j].v[i] = in_.weight[order_[i] * n_ + order_[j]];
      f.done.v[i] = static_cast<uint16_t>(in_.offset);
      f.left.v[i] = static_cast<uint16_t>(sum[order_[i]]);
    }
    for (size_t j = 0; j < n_; ++j) {
      twins_[j] = uint32_t{1} << j;
      for (size_t k = 0; opt_.equal_items && k < n_; ++k) {
        if (k != j && are_twins(j, k)) twins_[j] |= uint32_t{1} << k;
      }
      r_.classes += std::popcount(twins_[j]) > 1 && static_cast<size_t>(std::countr_zero(twins_[j])) == j;
    }
    work::add(static_cast<long long>(n_ * n_ * n_));
  }
  bool are_twins(size_t j, size_t k) const {
    const auto w = [&](size_t row, size_t col) { return column_[col].v[row]; };
    if (w(j, j) != w(k, k) || w(j, k) != w(k, j)) return false;
    for (size_t l = 0; l < n_; ++l) {
      if (l == j || l == k) continue;
      if (w(l, j) != w(l, k) || (opt_.broken != 3 && w(j, l) != w(k, l))) return false;
    }
    return true;
  }

  // The partition that the two rules keep of those that are the witness up to them, bin by bin as the search fills them:
  // the header's argument, done.
  void find_witness() {
    std::vector<uint32_t> sets(q_, 0);
    for (size_t j = 0; j < n_; ++j) sets[static_cast<size_t>(opt_.witness[order_[j]])] |= uint32_t{1} << j;
    const std::optional<uint64_t> cost = partition_max_cost(in_, opt_.witness);
    if (!cost) return;
    uint32_t left = all_;
    for (size_t t = 0; t < q_; ++t) {
      size_t u = t;
      if (opt_.equal_bins && !(t == 0 && larger_first_)) {
        while (!(sets[u] & (left & (~left + 1)))) ++u;
      }
      std::swap(sets[t], sets[u]);
      for (uint32_t s = left; s && opt_.equal_items; s &= s - 1) {
        const uint32_t twins = twins_[static_cast<size_t>(std::countr_zero(s))] & left;
        while (const uint32_t out = first_missing(sets[t], twins)) {  // the last one it holds for the first one it does not
          const uint32_t give = std::bit_floor(sets[t] & twins);
          for (size_t v = t + 1; v < q_; ++v) {
            if (sets[v] & out) sets[v] ^= out | give;
          }
          sets[t] ^= out | give;
        }
      }
      left &= ~sets[t];
    }
    witness_ = std::move(sets);
    witness_cost_ = *cost;
    has_witness_ = true;
  }
  // The first of `twins` that `set` does not hold although it holds a later one, as a set; 0: none.
  static uint32_t first_missing(uint32_t set, uint32_t twins) {
    const uint32_t missing = twins & ~set, first = missing & (~missing + 1);
    return first && (set & twins) > first ? first : 0;
  }

  bool asked() const { return opt_.stop && opt_.stop(); }

  void charge() {
    const long long w = kPartitionTrialWork * r_.trials + 20 * r_.first;
    work::add(w - charged_);
    charged_ = w;
  }

  // Every set priced passes here. False: the enumeration is over, for the reason in stop_.
  bool tick() { return ++r_.trials < next_ || look_up(); }
  bool look_up() {
    charge();
    if (r_.trials >= opt_.trials) return stop(PartitionEnd::Trials);
    if (asked()) return stop(PartitionEnd::Stopped);
    // The choice of the first bin that is being gone through counts as done: the estimate is rather too low.
    if (opt_.estimate && coming_ > 0 && r_.trials >= opt_.trials / PartitionOptions::kProbe &&
        static_cast<double>(r_.trials) / static_cast<double>(r_.first_done + 1) * static_cast<double>(coming_) >
            static_cast<double>(PartitionOptions::kOver) * static_cast<double>(opt_.trials)) {
      return stop(PartitionEnd::Estimate);
    }
    next_ = std::min(r_.trials + PartitionOptions::kPoll, opt_.trials);
    return true;
  }
  bool stop(PartitionEnd end) {
    stop_ = end;
    return false;
  }

  void lose(const char* step) {
    if (has_witness_ && !r_.lost && (!r_.has_point || witness_cost_ < r_.cost)) r_.lost = step;
  }
  // set: the items of bin `depth` so far. follows: the bins before are the witness's. Returns whether these are as well.
  bool watched(size_t depth, uint32_t set, size_t last, bool open, uint32_t bound, bool follows) {
    if (opt_.look) {
      set_[depth] = set;
      std::vector<uint32_t> bins;
      for (size_t t = 0; t <= depth; ++t) bins.push_back(items_of(set_[t]));
      std::optional<uint64_t> told;
      if (bound != kTooHigh) told = bound - base_;
      opt_.look(bins, open, told);
    }
    return follows && has_witness_ && set == (witness_[depth] & ((uint32_t{2} << last) - 1));
  }
  uint32_t items_of(uint32_t set) const {
    uint32_t items = 0;
    for (; set; set &= set - 1) items |= uint32_t{1} << order_[static_cast<size_t>(std::countr_zero(set))];
    return items;
  }

  // The twins' rule for item j, taken after those before it in this bin.
  bool skips_twin(size_t j, uint32_t left, uint32_t chosen) const {
    return (twins_[j] & left & ((uint32_t{1} << j) - 1) & ~chosen) != 0;
  }

  struct Frame {
    Lanes done, left;                // before this bin: the largest of d and the loads; the loads of all items left
    Lanes floor;                     // at most the peak of every completion
    std::array<Lanes, kLanes / 2 + 1> least;  // of the k least entries of each row over the items left
  };

  // The bound with a bin filled by `item`, and r bins for the rest. load: those of the bin.
  template <bool kLimited>
  uint32_t price(const Frame& f, const Lanes& open, const Lanes& item, size_t r, Lanes& load) const {
    const Lanes &done = f.done, &left = f.left;
    if (r == 1) {  // the rest is the last bin: the cost
      return sum_of<kLimited>(highest_, [&](size_t i) {
        const uint16_t l = load.v[i] = add(open.v[i], item.v[i]);
        return std::max(done.v[i], std::max(l, sub(left.v[i], l)));
      });
    }
    const Ceiling up = ceiling_[r];
    return sum_of<kLimited>(highest_, [&](size_t i) {
      const uint16_t l = load.v[i] = add(open.v[i], item.v[i]);
      return std::max(done.v[i], std::max(l, up(sub(left.v[i], l))));
    });
  }

  template <bool kLimited, bool kWatch>
  PartitionEnd search() {
    // The choices of the first bin: counted, then listed with their bounds, then gone through by rising bound.
    const bool with_least = opt_.equal_bins && !larger_first_;
    r_.first = count_first(with_least);
    if (r_.first > opt_.first) return PartitionEnd::First;
    r_.bytes = r_.first * static_cast<long long>(sizeof(uint64_t));
    std::vector<uint64_t> list;
    list.reserve(static_cast<size_t>(r_.first));
    Lanes none;
    none.v.fill(0);
    next_ = std::min(PartitionOptions::kPoll, opt_.trials);
    const size_t size = static_cast<size_t>(in_.first);
    if (!(with_least ? list_first<kLimited, kWatch>(list, all_ & (all_ - 1), 1, size - 1, column_[0])
                     : list_first<kLimited, kWatch>(list, all_, 0, size, none))) {
      return stop_;
    }
    std::sort(list.begin(), list.end());
    size_t live = list.size();  // the choices whose bound is below the best cost: for the estimate
    for (size_t k = 0; k < list.size(); ++k) {
      const uint32_t set = static_cast<uint32_t>(list[k]), bound = static_cast<uint32_t>(list[k] >> 32);
      const bool follows = kWatch && has_witness_ && set == witness_[0];
      if (bound >= limit_) {  // and all that come after it
        if (kWatch && has_witness_ && std::any_of(list.begin() + static_cast<std::ptrdiff_t>(k), list.end(), [&](uint64_t e) {
              return static_cast<uint32_t>(e) == witness_[0];
            })) {
          lose("bound of the first bin");
        }
        break;
      }
      set_[0] = set;
      if (q_ == 2) {
        if (!better(bound, all_ & ~set)) return stop_;
      } else {
        while (static_cast<uint32_t>(list[live - 1] >> 32) >= limit_) --live;  // ends at k at the latest
        coming_ = static_cast<long long>(live - k) - 1;
        Lanes load = none;
        for (uint32_t s = set; s; s &= s - 1) {
          const Lanes& c = column_[static_cast<size_t>(std::countr_zero(s))];
          for (size_t i = 0; i < kLanes; ++i) load.v[i] = add(load.v[i], c.v[i]);
        }
        if (!fill_next<kLimited, kWatch>(0, load, all_ & ~set, follows)) return stop_;
      }
      ++r_.first_done;
    }
    return PartitionEnd::Complete;
  }

  // The number of sets of the first bin's size that take the first ones of each class, item 0 in it if with_least. At most
  // the binomial coefficient of 32 and 16, below 2^30.
  long long count_first(bool with_least) const {
    const size_t size = static_cast<size_t>(in_.first);
    std::vector<long long> ways(size + 1, 0);
    ways[0] = 1;
    for (size_t j = 0; j < n_; ++j) {
      if (static_cast<size_t>(std::countr_zero(twins_[j])) != j) continue;
      const size_t most = static_cast<size_t>(std::popcount(twins_[j]));
      std::vector<long long> next(size + 1, 0);
      for (size_t k = with_least && j == 0 ? 1 : 0; k <= most; ++k) {
        for (size_t s = k; s <= size; ++s) next[s] += ways[s - k];
      }
      ways = std::move(next);
    }
    return ways[size];
  }

  // The sets with `chosen` and k more of `from`, all of them after the chosen ones.
  template <bool kLimited, bool kWatch>
  bool list_first(std::vector<uint64_t>& list, uint32_t from, uint32_t chosen, size_t k, const Lanes& open) {
    while (static_cast<size_t>(std::popcount(from)) >= k) {
      const size_t j = static_cast<size_t>(std::countr_zero(from));
      from &= from - 1;
      if (skips_twin(j, all_, chosen)) continue;
      const uint32_t set = chosen | uint32_t{1} << j;
      Lanes load;
      if (k > 1) {
        for (size_t i = 0; i < kLanes; ++i) load.v[i] = add(open.v[i], column_[j].v[i]);
        if (!list_first<kLimited, kWatch>(list, from, set, k - 1, load)) return false;
        continue;
      }
      const uint32_t bound = price<kLimited>(frames_[0], open, column_[j], q_ - 1, load);
      if constexpr (kWatch) watched(0, set, j, false, bound, false);
      if (bound != kTooHigh || !opt_.bound) list.push_back(static_cast<uint64_t>(bound) << 32 | set);
      if (!tick()) return false;
    }
    return true;
  }

  // Bin `depth` is filled, with these loads; two bins or more are left for `left`.
  template <bool kLimited, bool kWatch>
  bool fill_next(size_t depth, const Lanes& load, uint32_t left, bool follows) {
    ++r_.partials;
    const Frame& g = frames_[depth];
    Frame& f = frames_[depth + 1];
    const Ceiling up = ceiling_[q_ - depth - 1];
    for (size_t i = 0; i < kLanes; ++i) {
      f.done.v[i] = std::max(g.done.v[i], load.v[i]);
      f.left.v[i] = sub(g.left.v[i], load.v[i]);
      f.floor.v[i] = std::max(f.done.v[i], up(f.left.v[i]));
    }
    const size_t size = static_cast<size_t>(in_.size), k = opt_.equal_bins ? size - 1 : size;
    uint32_t from = left, chosen = 0;
    Lanes open;
    open.v.fill(0);
    if (opt_.equal_bins) {
      chosen = left & (~left + 1);
      from ^= chosen;
      open = column_[static_cast<size_t>(std::countr_zero(chosen))];
    }
    // The k - 1 least entries of each row, sorted, then their sums.
    for (size_t e = 1; e < k; ++e) f.least[e].v.fill(std::numeric_limits<uint16_t>::max());
    for (uint32_t s = from; s; s &= s - 1) {
      Lanes c = column_[static_cast<size_t>(std::countr_zero(s))];
      for (size_t e = 1; e < k; ++e) {
        Lanes& least = f.least[e];
        for (size_t i = 0; i < kLanes; ++i) {
          const uint16_t a = least.v[i], b = c.v[i];
          least.v[i] = std::min(a, b);
          c.v[i] = std::max(a, b);
        }
      }
    }
    f.least[0].v.fill(0);
    for (size_t e = 1; e < k; ++e) {
      for (size_t i = 0; i < kLanes; ++i) f.least[e].v[i] = add(f.least[e].v[i], f.least[e - 1].v[i]);
    }
    return fill<kLimited, kWatch>(depth + 1, open, left, from, chosen, k, follows);
  }

  // Bin `depth` holds `chosen`, with the loads `open`, and takes k more items of `from`, all of them after the chosen ones;
  // left: the items that the bins before have left.
  template <bool kLimited, bool kWatch>
  bool fill(size_t depth, const Lanes& open, uint32_t left, uint32_t from, uint32_t chosen, size_t k, bool follows) {
    const Frame& f = frames_[depth];
    const size_t rest = q_ - depth - 1;
    Lanes load;
    while (static_cast<size_t>(std::popcount(from)) >= k) {
      const size_t j = static_cast<size_t>(std::countr_zero(from));
      from &= from - 1;
      if (skips_twin(j, left, chosen)) continue;
      const uint32_t set = chosen | uint32_t{1} << j;
      const Lanes& item = column_[j];
      uint32_t bound;
      if (k == 1) {
        bound = price<kLimited>(f, open, item, rest, load);
      } else {
        const Lanes &floor = f.floor, &least = f.least[k - 1];
        bound = sum_of<kLimited>(highest_, [&](size_t i) {
          const uint16_t l = load.v[i] = add(open.v[i], item.v[i]);
          return std::max(floor.v[i], add(l, least.v[i]));
        });
      }
      bool on = false;
      if constexpr (kWatch) on = watched(depth, set, j, k > 1, bound, follows);
      if (!tick()) return false;
      if (bound >= limit_) {
        if (kWatch && on) lose(k == 1 ? "bound" : "bound of an open bin");
        continue;
      }
      if (k == 1 && rest == 1) {
        set_[depth] = set;
        if (!better(bound, left & ~set)) return false;
        continue;
      }
      if (k > 1) {
        if (!fill<kLimited, kWatch>(depth, load, left, from, set, k - 1, on)) return false;
      } else {
        set_[depth] = set;
        if (!fill_next<kLimited, kWatch>(depth, load, left & ~set, on)) return false;
      }
    }
    return true;
  }

  // All bins are filled: set_ and, in the last one, `last`.
  bool better(uint32_t sum, uint32_t last) {
    if (sum >= best_) return true;  // without the bound only
    set_[q_ - 1] = last;
    std::vector<Index> bin(n_, 0);
    for (size_t t = 0; t < q_; ++t) {
      for (uint32_t s = set_[t]; s; s &= s - 1) bin[order_[static_cast<size_t>(std::countr_zero(s))]] = static_cast<Index>(t);
    }
    const uint64_t cost = sum - base_;
    if (opt_.accept && !opt_.accept(bin, cost)) return stop(PartitionEnd::Refused);
    r_.has_point = true;
    r_.cost = cost;
    r_.bin = std::move(bin);
    best_ = sum;
    if (opt_.bound) limit_ = sum - (opt_.broken == 1 && sum > 0 ? 1 : 0);
    charge();
    return !asked() || stop(PartitionEnd::Stopped);
  }

  const PartitionInstance& in_;
  const PartitionOptions& opt_;
  const size_t n_, q_;
  const uint32_t all_;
  const bool larger_first_;
  const uint32_t base_;     // n d: a cost is a sum of peaks less this
  const uint16_t highest_;
  std::vector<size_t> order_;                // the items as given, in the search's order
  std::array<Lanes, kLanes> column_{};       // of W, the rows in the same order
  std::array<uint32_t, kLanes> twins_{};
  std::array<Ceiling, kLanes / 2 + 1> ceiling_{};  // by the number of bins, 2 or more
  std::vector<Frame> frames_;                // per bin
  std::vector<uint32_t> set_;                // per bin filled, its items
  uint32_t best_ = kTooHigh, limit_ = kTooHigh;  // sums of peaks: of the best partition, and where the bound prunes
  PartitionResult r_;
  PartitionEnd stop_ = PartitionEnd::Complete;
  long long next_ = 0, charged_ = 0;
  long long coming_ = 0;  // choices of the first bin still to come
  bool has_witness_ = false;
  std::vector<uint32_t> witness_;
  uint64_t witness_cost_ = 0;
};

}  // namespace

PartitionResult partition_max_search(const PartitionInstance& in, const PartitionOptions& options) {
  return Enumeration(in, options).run();
}

PartitionAttempt partition_max_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                     const Timer& timer, const Logger& log,
                                     const std::function<void(const std::vector<double>&, double)>& found,
                                     PartitionRecord* record) {
  const int mode = partition_max_mode(), broken = partition_max_break();
  const long long work_start = work::now();
  PartitionAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which partial partitions have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_PARTITION_MAX", false),
            "Partition enumeration (MILP_PARTITION_MAX=%d): not tried: %s\n", mode, reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  PartitionInstance in;
  PartitionOptions options;
  long long looked = 0;
  bool eligible = partition_max_read(model, &in, &reason, &looked, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  // The search's frames and a point with its rows' sums, beside the list of the first bin's choices.
  const long long fixed = 64 * 1024 + static_cast<long long>(sizeof(double)) * (model.num_cols() + model.num_rows());
  if (eligible) {
    record->early_rejects = 0, record->recognized = 1;
    // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
    const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
    const long long room = limit - (params.deterministic ? 0 : resident_bytes()) - fixed;
    options.first = std::min(options.first, room / static_cast<long long>(sizeof(uint64_t)));
    if (options.first <= 0) {
      eligible = false;
      reason = "not enough memory";
      record->budget_exhausted = record->fallbacks = 1;
    }
  }
  char shape[96] = "";
  if (eligible) {
    std::snprintf(shape, sizeof shape, "%d items in %d bins of %d, the first of %d", in.items, in.bins, in.size, in.first);
  }
  log.log(recogniser_level("MILP_PARTITION_MAX", record->recognized > 0),
          "Partition enumeration (MILP_PARTITION_MAX=%d): %s%s; %lld rows, columns and entries looked at in %.1f us\n",
          mode, eligible ? "" : "not tried: ", eligible ? shape : reason, looked, 1e6 * record->scan_s);
  if (!eligible) return out;

  const Timer searching;
  ++g_tried;
  options.broken = broken;
  if (const long long t = partition_max_debug_trials(); t > 0) options.trials = t;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    options.witness = partition_max_bins(in, x);
    const bool holds = x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6;
    if (holds && (options.witness.empty() || !partition_max_cost(in, options.witness))) {
      log.log(0, "DEBUG-SOL: the debug point is cut off by the partition enumeration's reading of the model\n");
    }
  }
  // The limits of the solve, in the search's order.
  Status stopped = Status::Unknown;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  options.stop = [&] {
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const char* refused = "";
  std::vector<double> best;  // the best partition's point and its cost
  double objective = kInf;
  options.accept = [&](const std::vector<Index>& bin, uint64_t cost) {
    std::vector<double> x = partition_max_point(in, bin);
    work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
    const double value = model.objective_value(x);
    if (broken != 2 && broken != 5 && model.violation(x).max() != 0.0) refused = ": a partition that misses the model's rows";
    if (value != static_cast<double>(cost)) refused = ": a partition of another cost";
    if (*refused) return false;
    best = std::move(x);
    objective = value;
    found(best, objective);
    return true;
  };
  const PartitionResult s = partition_max_search(in, options);
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the partition enumeration's %s\n", s.lost);
  const char* end = "";
  bool capped = false;
  switch (s.end) {
    case PartitionEnd::Complete:
      end = s.has_point ? "every partition accounted for, the best is optimal" : "every partition accounted for, there is none";
      break;
    case PartitionEnd::First: capped = true, end = "too many choices of the first bin, the ordinary solve goes on"; break;
    case PartitionEnd::Trials: capped = true, end = "the cap on sets priced, the ordinary solve goes on"; break;
    case PartitionEnd::Estimate: capped = true, end = "the cap is out of reach, the ordinary solve goes on"; break;
    case PartitionEnd::Stopped: end = to_string(stopped); break;
    case PartitionEnd::Refused: end = "nothing is concluded, the ordinary solve goes on"; break;
  }
  const bool complete = s.end == PartitionEnd::Complete;
  ++(complete ? g_proven : capped ? g_capped : s.end == PartitionEnd::Stopped ? g_stopped : g_refused);
  char value[40] = "none";
  if (s.has_point) std::snprintf(value, sizeof value, "%.17g", objective);
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  record->peak_scratch_bytes = fixed + (s.end == PartitionEnd::First ? 0 : s.bytes);
  record->accepted = complete;
  record->constructed = s.has_point;
  record->budget_exhausted = capped;
  record->fallbacks = capped || s.end == PartitionEnd::Refused;
  log.log(1, "Partition enumeration: %s%s; best %s, %lld sets priced, %lld partial partitions, %lld of %lld choices of the "
             "first bin, %d classes of equal items, %.3g s\n", end, refused, value, s.trials, s.partials, s.first_done, s.first,
          s.classes, record->action_s);
  if (record->fallbacks) {
    // Nothing is proven. The best point holds the model, as a start of the caller's would have to.
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    out.point = std::move(best);
    return out;
  }
  SolveResult r;
  r.status = !complete ? stopped : s.has_point ? Status::Optimal : Status::Infeasible;
  if (s.has_point) {
    r.has_solution = true;
    r.objective = objective;
    if (complete) r.bound = r.stats.root_bound = objective;
    r.x = std::move(best);
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
