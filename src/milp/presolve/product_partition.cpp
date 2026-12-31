#include "milp/presolve/product_partition.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <tuple>
#include <utility>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

using Hash = std::uint64_t;

Hash mix(Hash h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  return h ^ (h >> 33);
}
Hash column_hash(Index j) { return mix(static_cast<Hash>(j) + 0x9e3779b97f4a7c15ULL); }

template <class T>
long long bytes(const std::vector<T>& v) {
  return static_cast<long long>(v.capacity() * sizeof(T));
}

// z = 1 -> y >= x, proved by a row.
struct Link {
  Index x, z, y;
  bool operator<(const Link& o) const { return std::tie(x, z, y) < std::tie(o.x, o.z, o.y); }
  bool same(const Link& o) const { return x == o.x && z == o.z && y == o.y; }
};

// A link as a member of a partition (its row).
struct Member {
  Index x, part;
  size_t link;
  bool operator<(const Member& o) const { return std::tie(x, part, link) < std::tie(o.x, o.part, o.link); }
};

enum class Kind : char { Equation, Lower, Upper };  // sum y - x = 0, >= 0, <= 0

struct NewRow {
  Index x;
  std::vector<Index> y;  // ascending
  Kind kind;
};

// An accepted group of exact products, for the pair rows: its links are exact_[first, first + count), by member.
struct ExactGroup {
  Index x, part;
  size_t first, count;
};

class Finder {
 public:
  Finder(const MipProblem& p, const ProductPartitionOptions& opt, ProductPartitionResult& r) : p_(p), opt_(opt), r_(r) {}

  std::vector<NewRow> run();

 private:
  bool find_rows();
  void find_links();
  bool find_members();
  void find_groups();
  void find_pairs();
  void drop_present();
  void read_zero_sides();
  bool exact(size_t link);
  bool list_sides();
  // Whether column j has v in one of the two lists (zero_, up_).
  static bool listed(const std::vector<Index>& start, const std::vector<Index>& list, Index j, Index v) {
    return std::binary_search(list.begin() + start[j], list.begin() + start[j + 1], v);
  }
  // Row i as  sum_j sign a_ij x_j <= side.  sign: 1 or -1.
  double side(Index i, int sign) const { return sign > 0 ? p_.row_ub[i] : -p_.row_lb[i]; }
  static Hash row_key(Hash sum, Index x, Kind kind) { return mix(sum ^ mix(column_hash(x) + static_cast<Hash>(kind))); }
  void note_scratch(long long more) { r_.scratch = std::max(r_.scratch, held_ + more); }
  long long row_bytes() const {  // of rows_
    long long sum = bytes(rows_);
    for (const NewRow& w : rows_) sum += bytes(w.y);
    return sum;
  }

  const MipProblem& p_;
  const ProductPartitionOptions& opt_;
  ProductPartitionResult& r_;
  long long held_ = 0;            // bytes of the arrays that stay
  std::vector<Index> count_;      // by row: its entries
  std::vector<char> partition_;   // by row
  std::vector<Index> part_start_, part_row_;  // by column: the partitions it is a member of
  std::vector<Link> links_;                   // sorted, each once
  std::vector<char> exact_state_;             // by link: 0 not known, 1 exact, 2 not
  std::vector<Member> members_;               // sorted
  // By row and side (2 i: <= the upper one, 2 i + 1: >= the lower one), where that side is 0: the one column x_k in
  // sum_j a_j v_j <= M x_k with a_j > 0 and v_j >= 0, and M; -1 where the row has no such form.
  std::vector<Index> bound_col_;
  std::vector<double> bound_coef_;
  // exact_only. By column y, sorted: the z of its (zero) rows and the x of its (up) rows of the first form, both within
  // min_coef and max_ratio as the links are.
  std::vector<Index> zero_start_, zero_, up_start_, up_;
  std::vector<Link> exact_links_;
  std::vector<ExactGroup> exact_groups_;
  std::vector<NewRow> rows_;
};

// The partitions, and whether any row could be a link. False: an early reject.
bool Finder::find_rows() {
  const Index n = p_.num_cols(), m = p_.num_rows();
  count_.assign(static_cast<size_t>(m), 0);
  partition_.assign(static_cast<size_t>(m), 0);
  bool any = false;
  for (Index i = 0; i < m; ++i) {
    const double lo = p_.row_lb[i], up = p_.row_ub[i];
    const bool sides = lo == up || (opt_.broken == 1 && std::isinf(lo));
    partition_[i] = sides && std::isfinite(up) && std::abs(up) >= opt_.min_coef;
    any = any || partition_[i];
  }
  r_.work += m;
  if (!any) return false;
  for (Index j = 0; j < n; ++j) {
    const bool binary = p_.is_int[j] && p_.col_lb[j] >= 0.0 && p_.col_ub[j] <= 1.0;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      ++count_[i];
      if (partition_[i] && !(binary && p_.A.value[e] == p_.row_ub[i])) partition_[i] = 0;
    }
  }
  r_.work += n + p_.A.nnz();
  bool link = false;
  for (Index i = 0; i < m; ++i) {
    partition_[i] = partition_[i] && count_[i] >= 2;
    r_.partitions += partition_[i];
    link = link || count_[i] == 3;
  }
  held_ += bytes(count_) + bytes(partition_);
  note_scratch(0);
  return r_.partitions > 0 && link;
}

// Every row  c x - c y + M z <= M  with y >= 0, x >= 0 and z a member of a partition, in each of its readings.
void Finder::find_links() {
  const Index n = p_.num_cols(), m = p_.num_rows();
  part_start_.assign(static_cast<size_t>(n) + 1, 0);
  for (Index j = 0; j < n; ++j) {
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      if (partition_[p_.A.index[e]]) part_row_.push_back(p_.A.index[e]);
    }
    part_start_[j + 1] = static_cast<Index>(part_row_.size());
  }
  // The rows of three entries, by columns: slot[i] is the place of row i's next entry.
  std::vector<Index> slot(static_cast<size_t>(m), -1), row_of;
  for (Index i = 0; i < m; ++i) {
    if (count_[i] != 3) continue;
    const double lo = p_.row_lb[i], up = p_.row_ub[i];
    if (!((std::isfinite(up) && up > 0.0) || (std::isfinite(lo) && lo < 0.0))) continue;
    slot[i] = 3 * static_cast<Index>(row_of.size());
    row_of.push_back(i);
  }
  std::vector<Index> col(3 * row_of.size());
  std::vector<double> val(3 * row_of.size());
  for (Index j = 0; j < n; ++j) {
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      Index& s = slot[p_.A.index[e]];
      if (s >= 0) col[s] = j, val[s] = p_.A.value[e], ++s;
    }
  }
  r_.work += 2 * static_cast<long long>(p_.A.nnz()) + n + m;
  for (size_t t = 0; t < row_of.size(); ++t) {
    for (const int sign : {1, -1}) {
      const double big = side(row_of[t], sign);
      if (!std::isfinite(big) || big <= 0.0) continue;
      for (size_t k = 0; k < 3; ++k) {  // z
        const Index z = col[3 * t + k];
        if (sign * val[3 * t + k] != big || part_start_[z] == part_start_[z + 1]) continue;
        size_t a = 3 * t + (k + 1) % 3, b = 3 * t + (k + 2) % 3;  // x and y
        if (sign * val[a] < 0.0) std::swap(a, b);
        const double c = sign * val[a];
        if (!(c > 0.0) || sign * val[b] != -c) continue;
        const Index x = col[a], y = col[b];
        if (p_.col_lb[x] < 0.0 || p_.col_lb[y] < 0.0) continue;
        if (c < opt_.min_coef || big > opt_.max_ratio * c) {
          ++r_.scaled;
          continue;
        }
        // y = x z needs a (zero) row of y; with one of x the row is the (up) side of x = y z.
        if (opt_.exact_only && !listed(zero_start_, zero_, y, z) && !listed(zero_start_, zero_, x, z)) continue;
        links_.push_back({x, z, y});
      }
    }
  }
  held_ += bytes(links_) + bytes(part_start_) + bytes(part_row_);
  note_scratch(bytes(slot) + bytes(row_of) + bytes(col) + bytes(val));
  std::sort(links_.begin(), links_.end());
  const auto end = std::unique(links_.begin(), links_.end(), [](const Link& a, const Link& b) { return a.same(b); });
  links_.erase(end, links_.end());
  r_.links = static_cast<long long>(links_.size());
  r_.work += static_cast<long long>(row_of.size()) + r_.links;
}

// The links by base and partition. False: over the limit.
bool Finder::find_members() {
  long long total = 0;
  for (const Link& l : links_) total += part_start_[l.z + 1] - part_start_[l.z];
  if (total > std::max(opt_.min_pairs, opt_.pairs_factor * p_.A.nnz())) {
    r_.budget = true;
    return false;
  }
  members_.reserve(static_cast<size_t>(total));
  for (size_t t = 0; t < links_.size(); ++t) {
    const Link& l = links_[t];
    for (Index k = part_start_[l.z]; k < part_start_[l.z + 1]; ++k) members_.push_back({l.x, part_row_[k], t});
  }
  std::sort(members_.begin(), members_.end());
  held_ += bytes(members_);
  note_scratch(0);
  r_.work += total;
  return true;
}

// bound_col_ and bound_coef_.
void Finder::read_zero_sides() {
  const Index n = p_.num_cols();
  const size_t sides = 2 * static_cast<size_t>(p_.num_rows());
  constexpr Index kNone = -1, kNoForm = -2;
  bound_col_.assign(sides, kNoForm);
  bound_coef_.assign(sides, 0.0);
  for (Index i = 0; i < p_.num_rows(); ++i) {
    if (p_.row_ub[i] == 0.0) bound_col_[2 * static_cast<size_t>(i)] = kNone;
    if (p_.row_lb[i] == 0.0) bound_col_[2 * static_cast<size_t>(i) + 1] = kNone;
  }
  for (Index j = 0; j < n; ++j) {
    const bool below = p_.col_lb[j] < 0.0;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      for (const int sign : {1, -1}) {
        const size_t s = 2 * static_cast<size_t>(p_.A.index[e]) + (sign < 0);
        if (bound_col_[s] == kNoForm) continue;
        const double a = sign * p_.A.value[e];
        if (a < 0.0) {
          bound_col_[s] = bound_col_[s] == kNone ? j : kNoForm;
          bound_coef_[s] = -a;
        } else if (below) {
          bound_col_[s] = kNoForm;
        }
      }
    }
  }
  for (Index& j : bound_col_) j = std::max(j, kNone);
  held_ += bytes(bound_col_) + bytes(bound_coef_);
  note_scratch(0);
  r_.work += n + p_.num_rows() + p_.A.nnz();
}

// zero_ and up_. False: no column has a (zero) row, so no product is exact.
bool Finder::list_sides() {
  read_zero_sides();
  const Index n = p_.num_cols();
  zero_start_.assign(static_cast<size_t>(n) + 1, 0);
  up_start_.assign(static_cast<size_t>(n) + 1, 0);
  auto close = [](std::vector<Index>& list, Index from) {  // a column's part: sorted, each once
    std::sort(list.begin() + from, list.end());
    list.erase(std::unique(list.begin() + from, list.end()), list.end());
    return static_cast<Index>(list.size());
  };
  for (Index j = 0; j < n; ++j) {
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      for (const int sign : {1, -1}) {
        const size_t s = 2 * static_cast<size_t>(p_.A.index[e]) + (sign < 0);
        const double a = sign * p_.A.value[e];
        if (bound_col_[s] < 0 || a < opt_.min_coef) continue;
        if (bound_coef_[s] <= opt_.max_ratio * a) zero_.push_back(bound_col_[s]);
        if (bound_coef_[s] <= a) up_.push_back(bound_col_[s]);
      }
    }
    zero_start_[j + 1] = close(zero_, zero_start_[j]);
    up_start_[j + 1] = close(up_, up_start_[j]);
  }
  held_ += bytes(zero_start_) + bytes(zero_) + bytes(up_start_) + bytes(up_);
  note_scratch(0);
  r_.work += n + p_.A.nnz();
  return !zero_.empty();
}

// Whether the link's y is x z: (zero) and (up) beside its (low).
bool Finder::exact(size_t link) {
  if (opt_.exact_only) {
    const Link& l = links_[link];
    return listed(zero_start_, zero_, l.y, l.z) &&
           (listed(up_start_, up_, l.y, l.x) || std::binary_search(links_.begin(), links_.end(), Link{l.y, l.z, l.x}));
  }
  if (exact_state_.empty()) {
    exact_state_.assign(links_.size(), 0);
    held_ += bytes(exact_state_);
    read_zero_sides();
  }
  char& state = exact_state_[link];
  if (state == 0) {
    const Link& l = links_[link];
    const Link reversed{l.y, l.z, l.x};  // z = 1 -> x >= y
    bool up = std::binary_search(links_.begin(), links_.end(), reversed), zero = false;
    for (Index e = p_.A.begin(l.y); e < p_.A.end(l.y); ++e) {
      for (const int sign : {1, -1}) {
        const size_t s = 2 * static_cast<size_t>(p_.A.index[e]) + (sign < 0);
        const double a = sign * p_.A.value[e];
        if (bound_col_[s] < 0 || a <= 0.0) continue;
        zero = zero || bound_col_[s] == l.z;
        up = up || (bound_col_[s] == l.x && bound_coef_[s] <= a);
      }
    }
    r_.work += p_.A.end(l.y) - p_.A.begin(l.y) + 1;
    state = up && zero ? 1 : 2;
  }
  return state == 1;
}

void Finder::find_groups() {
  std::vector<size_t> chosen;
  for (size_t b = 0, e = 0; b < members_.size(); b = e) {
    const Index x = members_[b].x, part = members_[b].part;
    Index size = 0;  // members with a link; the links are sorted by member
    for (e = b; e < members_.size() && members_[e].x == x && members_[e].part == part; ++e) {
      size += e == b || links_[members_[e].link].z != links_[members_[e - 1].link].z;
    }
    if (size + (opt_.broken == 2) < count_[part]) {
      ++r_.partial;
      continue;
    }
    ++r_.groups;
    // For each member an exact product where there is one, else its first link.
    chosen.clear();
    bool all = true;
    for (size_t t = b; t < e;) {
      const Index z = links_[members_[t].link].z;
      size_t take = members_[t].link;
      bool found = false;
      for (; t < e && links_[members_[t].link].z == z; ++t) {
        if (!found && exact(members_[t].link)) take = members_[t].link, found = true;
      }
      chosen.push_back(take);
      all = all && found;
    }
    r_.exact += all;
    if (opt_.exact_only && !all && opt_.broken != 3) continue;
    if (all && opt_.pairs) {
      exact_groups_.push_back({x, part, exact_links_.size(), chosen.size()});
      for (const size_t t : chosen) exact_links_.push_back(links_[t]);
    }
    NewRow row{x, {}, all || opt_.broken == 3 ? Kind::Equation : Kind::Lower};
    for (const size_t t : chosen) row.y.push_back(links_[t].y);
    std::sort(row.y.begin(), row.y.end());
    row.y.erase(std::unique(row.y.begin(), row.y.end()), row.y.end());
    r_.work += static_cast<long long>(chosen.size());
    rows_.push_back(std::move(row));
  }
  held_ += bytes(exact_links_) + bytes(exact_groups_);
  note_scratch(row_bytes());
}

// y + y' <= z for the bases x and x' of a row  c x + c x' <= c.
void Finder::find_pairs() {
  if (exact_groups_.size() < 2) return;
  const Index n = p_.num_cols(), m = p_.num_rows();
  // The first two columns of each row of two entries.
  std::vector<Index> first(static_cast<size_t>(m), -1), second(static_cast<size_t>(m), -1);
  std::vector<double> coef(static_cast<size_t>(m), 0.0);
  for (Index j = 0; j < n; ++j) {
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      if (count_[i] != 2) continue;
      if (first[i] < 0) {
        first[i] = j, coef[i] = p_.A.value[e];
      } else if (p_.A.value[e] == coef[i]) {
        second[i] = j;
      }
    }
  }
  r_.work += n + m + p_.A.nnz();
  std::vector<std::pair<Index, Index>> exclusive;
  for (Index i = 0; i < m; ++i) {
    if (second[i] < 0) continue;
    const int sign = coef[i] > 0.0 ? 1 : -1;
    const double c = sign * coef[i], up = side(i, sign);
    const bool one = up == c || (opt_.broken == 4 && std::isfinite(up));
    if (c >= opt_.min_coef && one) exclusive.push_back({first[i], second[i]});
  }
  std::sort(exclusive.begin(), exclusive.end());
  exclusive.erase(std::unique(exclusive.begin(), exclusive.end()), exclusive.end());
  auto groups_of = [&](Index x) {
    return std::lower_bound(exact_groups_.begin(), exact_groups_.end(), x,
                            [](const ExactGroup& g, Index v) { return g.x < v; });
  };
  for (const auto& [x, x2] : exclusive) {
    auto g = groups_of(x), h = groups_of(x2);
    while (g != exact_groups_.end() && g->x == x && h != exact_groups_.end() && h->x == x2) {
      ++r_.work;
      if (g->part != h->part) {
        ++(g->part < h->part ? g : h);
        continue;
      }
      for (size_t t = 0; t < std::min(g->count, h->count); ++t) {
        const Link &a = exact_links_[g->first + t], &b = exact_links_[h->first + t];
        if (a.z != b.z || a.y == b.y) continue;  // (a.z != b.z: with a member short, broken 2, only)
        rows_.push_back({a.z, {std::min(a.y, b.y), std::max(a.y, b.y)}, Kind::Upper});
      }
      r_.work += static_cast<long long>(g->count);
      ++g, ++h;
    }
  }
  note_scratch(bytes(first) + bytes(second) + bytes(coef) + bytes(exclusive) + row_bytes());
}

// Takes out the rows that the model has already, and those given twice. Rows are known by a hash: two that share one by
// chance cost a row, never a wrong one.
void Finder::drop_present() {
  const Index n = p_.num_cols(), m = p_.num_rows();
  struct Shape {
    double size = 0.0;  // the entries' common magnitude
    Index columns[2] = {-1, -1};  // the last one of each sign (positive, negative)
    Index number[2] = {0, 0};
    Hash sum = 0;
    bool alike = true;
  };
  std::vector<Shape> shape(static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      if (p_.row_lb[i] != 0.0 && p_.row_ub[i] != 0.0) continue;
      Shape& s = shape[i];
      const double a = p_.A.value[e];
      if (s.size == 0.0) s.size = std::abs(a);
      s.alike = s.alike && std::abs(a) == s.size;
      s.columns[a < 0.0] = j;
      ++s.number[a < 0.0];
      s.sum += column_hash(j);
    }
  }
  std::vector<Hash> have;
  for (Index i = 0; i < m; ++i) {
    const Shape& s = shape[i];
    if (!s.alike || s.number[0] == 0 || s.number[1] == 0) continue;
    for (const int k : {0, 1}) {  // x is the only column of this sign
      if (s.number[k] != 1) continue;
      const Index x = s.columns[k];
      const Hash sum = s.sum - column_hash(x);
      // As  sum y - x : the row's own sides where x is negative, else mirrored.
      const bool lower = (k == 1 ? p_.row_lb[i] : p_.row_ub[i]) == 0.0;
      const bool upper = (k == 1 ? p_.row_ub[i] : p_.row_lb[i]) == 0.0;
      if (lower && upper) have.push_back(row_key(sum, x, Kind::Equation));
      if (lower) have.push_back(row_key(sum, x, Kind::Lower));
      if (upper) have.push_back(row_key(sum, x, Kind::Upper));
    }
  }
  r_.work += n + m + p_.A.nnz();
  std::sort(have.begin(), have.end());
  // Equations first: they make the same sum's inequality needless.
  std::stable_sort(rows_.begin(), rows_.end(), [](const NewRow& a, const NewRow& b) { return a.kind < b.kind; });
  std::vector<std::pair<Hash, size_t>> seen;  // of rows_
  auto sum_of = [](const NewRow& w) {
    Hash sum = 0;
    for (const Index j : w.y) sum += column_hash(j);
    return sum;
  };
  std::vector<char> drop(rows_.size(), 0);
  for (size_t t = 0; t < rows_.size(); ++t) {
    const Hash sum = sum_of(rows_[t]);
    drop[t] = std::binary_search(have.begin(), have.end(), row_key(sum, rows_[t].x, rows_[t].kind));
    seen.push_back({row_key(sum, rows_[t].x, Kind::Equation), t});  // one key for every kind
  }
  std::sort(seen.begin(), seen.end());
  for (size_t b = 0, e = 0; b < seen.size(); b = e) {
    bool have_equation = false, have_lower = false, have_upper = false;
    for (e = b; e < seen.size() && seen[e].first == seen[b].first; ++e) {
      const size_t t = seen[e].second;
      const Kind kind = rows_[t].kind;
      bool& had = kind == Kind::Equation ? have_equation : kind == Kind::Lower ? have_lower : have_upper;
      if (had || have_equation) drop[t] = 1;
      had = true;
    }
  }
  note_scratch(bytes(shape) + bytes(have) + bytes(seen) + bytes(drop) + row_bytes());
  size_t kept = 0;
  for (size_t t = 0; t < rows_.size(); ++t) {
    if (drop[t]) {
      ++r_.present;
    } else {
      if (kept != t) rows_[kept] = std::move(rows_[t]);
      ++kept;
    }
  }
  rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(kept), rows_.end());
}

std::vector<NewRow> Finder::run() {
  if (!find_rows()) {
    r_.reject = ProductPartitionResult::Reject::Rows;
    return {};
  }
  if (opt_.exact_only && !list_sides()) return {};
  find_links();
  if (links_.empty() || !find_members()) return {};
  find_groups();
  if (rows_.empty()) return {};
  if (opt_.pairs) find_pairs();
  drop_present();
  long long entries = 0;
  for (const NewRow& w : rows_) entries += static_cast<long long>(w.y.size()) + 1;
  const long long limit = std::max(opt_.min_fill, static_cast<long long>(opt_.max_fill * static_cast<double>(p_.A.nnz())));
  const long long room = std::numeric_limits<Index>::max();
  if (entries > limit || entries + p_.A.nnz() > room || static_cast<long long>(rows_.size()) + p_.num_rows() > room) {
    r_.budget = true;
    return {};
  }
  r_.entries = entries;
  return std::move(rows_);
}

// p with the rows after its own.
void build(const MipProblem& p, const std::vector<NewRow>& rows, ProductPartitionResult& r) {
  MipProblem& q = r.problem;
  q = p;
  const Index n = p.num_cols();
  std::vector<Index> next(static_cast<size_t>(n), 0);  // by column: its new entries, then the place of the next one
  for (const NewRow& w : rows) {
    ++next[w.x];
    for (const Index j : w.y) ++next[j];
  }
  Index shift = static_cast<Index>(r.entries);
  q.A.index.resize(q.A.index.size() + static_cast<size_t>(r.entries));
  q.A.value.resize(q.A.value.size() + static_cast<size_t>(r.entries));
  for (Index j = n - 1; j >= 0; --j) {
    const Index b = p.A.begin(j), e = p.A.end(j);
    q.A.start[j + 1] = e + shift;
    shift -= next[j];
    next[j] = e + shift;
    std::copy(p.A.index.begin() + b, p.A.index.begin() + e, q.A.index.begin() + b + shift);
    std::copy(p.A.value.begin() + b, p.A.value.begin() + e, q.A.value.begin() + b + shift);
  }
  auto put = [&](Index j, Index i, double v) {
    const Index at = next[j]++;
    q.A.index[at] = i, q.A.value[at] = v;
  };
  for (const NewRow& w : rows) {
    const Index i = q.num_rows();
    put(w.x, i, -1.0);
    for (const Index j : w.y) put(j, i, 1.0);
    q.row_lb.push_back(w.kind == Kind::Upper ? -kInf : 0.0);
    q.row_ub.push_back(w.kind == Kind::Lower ? kInf : 0.0);
    ++(w.kind == Kind::Equation ? r.equations : w.kind == Kind::Lower ? r.lower : r.pairs);
  }
  q.A.num_minor = q.num_rows();
}

std::mutex g_mutex;
ProductPartitionCounts g_counts;

}  // namespace

ProductPartitionResult product_partition(const MipProblem& p, const ProductPartitionOptions& opt) {
  Timer timer;
  ProductPartitionResult r;
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) {
    r.reject = ProductPartitionResult::Reject::Shape;  // not tested with these; their models are not linear
    r.scan_time = timer.elapsed();
    return r;
  }
  Finder finder(p, opt, r);
  const std::vector<NewRow> rows = finder.run();
  r.scan_time = timer.elapsed();
  if (rows.empty()) return r;
  build(p, rows, r);
  r.added = true;
  r.action_time = timer.elapsed() - r.scan_time;
  return r;
}

int product_partition_broken() {
  const char* v = std::getenv("MILP_DEBUG_PRODUCT_PARTITION");
  return v ? std::atoi(v) : 0;
}

ProductPartitionCounts product_partition_counts() {
  const std::lock_guard<std::mutex> lock(g_mutex);
  return g_counts;
}

void product_partition_count(const ProductPartitionResult& r) {
  const std::lock_guard<std::mutex> lock(g_mutex);
  ProductPartitionCounts& g = g_counts;
  const bool rejected = r.reject != ProductPartitionResult::Reject::None;
  ++g.attempts;
  g.early_rejects += rejected;
  g.recognized += r.groups > 0;
  g.constructed += r.added;
  g.accepted += r.added;
  g.budget_exhausted += r.budget;
  g.fallbacks += !rejected && !r.added;
  g.groups += r.groups, g.exact += r.exact, g.partial += r.partial, g.scaled += r.scaled, g.present += r.present;
  g.equations += r.equations, g.lower += r.lower, g.pairs += r.pairs, g.entries += r.entries;
  g.scan_time += r.scan_time;
  g.action_time += r.action_time;
  g.work += r.work;
  g.scratch = std::max(g.scratch, r.scratch);
}

}  // namespace milp
