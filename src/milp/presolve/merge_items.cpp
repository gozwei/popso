#include "milp/presolve/merge_items.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

using Hash = std::uint64_t;

Hash mix(Hash h, Hash v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h *= 0xff51afd7ed558ccdULL;
  return h ^ (h >> 32);
}

Hash bits(double v) {
  if (v == 0.0) v = 0.0;  // -0.0 as 0.0
  Hash u = 0;
  std::memcpy(&u, &v, sizeof u);
  return u;
}

Hash entry_hash(Index row, double value) { return mix(mix(0xcbf29ce484222325ULL, static_cast<Hash>(row) + 1), bits(value)); }

bool integral_or_infinite(double v) { return std::isinf(v) || v == std::floor(v); }

template <class T>
long long bytes(const std::vector<T>& v) {
  return static_cast<long long>(v.capacity() * sizeof(T));
}

// Finds the classes of one problem.
class Finder {
 public:
  Finder(const MipProblem& p, const MergeItemsOptions& opt, MergeItemsResult& r) : p_(p), opt_(opt), r_(r) {}

  // The classes taken, as lists of rows; columns() has each row's columns in matching order.
  std::vector<std::vector<Index>> run();
  const Index* columns(Index row) const { return member_.data() + first_[slot_[row]]; }
  Index length(Index row) const { return count_[row]; }

 private:
  struct Candidate {
    Hash hash;
    Index count, row;
    bool operator<(const Candidate& o) const {
      return hash != o.hash ? hash < o.hash : (count != o.count ? count < o.count : row < o.row);
    }
    bool alike(const Candidate& o) const { return hash == o.hash && count == o.count; }
  };

  void find_candidates();
  void hash_rows();
  void gather();
  bool same_column(Index a, Index row_a, Index b, Index row_b);
  bool same_item(Index row_a, Index row_b);
  bool fits(Index row, size_t items) const;

  // The hash of column j as a member of the row in which its entry e is: the entries elsewhere by their sum, so that one
  // is taken out in O(1).
  Hash member_hash(Index j, Index e) const {
    const double v = p_.A.value[e];
    const Hash elsewhere = opt_.broken == 1 ? 0 : outside_[j] - entry_hash(p_.A.index[e], v);
    return mix(mix(mix(mix(elsewhere, bits(v)), bits(p_.cost[j])), bits(p_.col_lb[j])), bits(p_.col_ub[j]));
  }

  const MipProblem& p_;
  const MergeItemsOptions& opt_;
  MergeItemsResult& r_;
  std::vector<char> eligible_;   // by column: integer, integral bounds
  std::vector<char> item_;       // by row: could be an item
  std::vector<Index> count_;     // by row: its entries
  std::vector<Hash> outside_;    // by column: the sum of its entries' hashes
  std::vector<Candidate> alike_;  // rows with a partner of the same hash, partners together
  std::vector<Index> slot_;      // by row: its place in alike_, -1: none
  std::vector<size_t> first_;    // by place in alike_: the row's columns in member_
  std::vector<Index> member_;
  long long compared_ = 0, compare_limit_ = 0;
};

void Finder::find_candidates() {
  const Index n = p_.num_cols(), m = p_.num_rows();
  item_.assign(static_cast<size_t>(m), 0);
  count_.assign(static_cast<size_t>(m), 0);
  eligible_.assign(static_cast<size_t>(n), 0);
  for (Index i = 0; i < m; ++i) {
    const double lo = p_.row_lb[i], up = p_.row_ub[i];
    item_[i] = lo <= up && integral_or_infinite(lo) && integral_or_infinite(up) && !(std::isinf(lo) && std::isinf(up));
  }
  for (Index j = 0; j < n; ++j) {
    const double lo = p_.col_lb[j], up = p_.col_ub[j];
    r_.integers += p_.is_int[j] != 0;
    eligible_[j] = p_.is_int[j] && lo <= up && integral_or_infinite(lo) && integral_or_infinite(up);
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      ++count_[i];
      // Entries in ascending order, each row once: what same_column() walks along.
      const bool ordered = e == p_.A.begin(j) || p_.A.index[e - 1] < i;
      if (!eligible_[j] || std::abs(p_.A.value[e]) != 1.0 || !ordered) item_[i] = 0;
    }
  }
  for (Index i = 0; i < m; ++i) {
    item_[i] = item_[i] && count_[i] >= 2;
    r_.candidates += item_[i];
  }
  r_.work += 2LL * m + n + p_.A.nnz();
}

void Finder::hash_rows() {
  const Index n = p_.num_cols(), m = p_.num_rows();
  outside_.assign(static_cast<size_t>(n), 0);
  std::vector<Hash> row(static_cast<size_t>(m), 0);
  for (Index j = 0; j < n; ++j) {
    if (!eligible_[j]) continue;
    Hash sum = 0;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) sum += entry_hash(p_.A.index[e], p_.A.value[e]);
    outside_[j] = sum;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      // A sum over the row's columns, whatever their order; mixed once more, for the sum of plain hashes of columns that
      // share their terms would let terms change places.
      if (item_[p_.A.index[e]]) row[p_.A.index[e]] += mix(0x84222325cbf29ce4ULL, member_hash(j, e));
    }
  }
  std::vector<Candidate> all;
  all.reserve(static_cast<size_t>(r_.candidates));
  for (Index i = 0; i < m; ++i) {
    if (item_[i]) all.push_back({mix(mix(row[i], bits(p_.row_lb[i])), bits(p_.row_ub[i])), count_[i], i});
  }
  std::sort(all.begin(), all.end());
  slot_.assign(static_cast<size_t>(m), -1);
  for (size_t a = 0; a < all.size(); ++a) {
    if ((a > 0 && all[a].alike(all[a - 1])) || (a + 1 < all.size() && all[a].alike(all[a + 1]))) {
      slot_[all[a].row] = static_cast<Index>(alike_.size());
      alike_.push_back(all[a]);
    }
  }
  r_.work += n + 2LL * m + 2LL * p_.A.nnz() + 16LL * r_.candidates;
  r_.scratch = std::max(r_.scratch, bytes(eligible_) + bytes(item_) + bytes(count_) + bytes(outside_) + bytes(row) +
                                        bytes(all) + bytes(slot_) + bytes(alike_));
}

// The columns of the rows in alike_, each row's in the order of their hashes.
void Finder::gather() {
  const Index n = p_.num_cols();
  first_.assign(alike_.size() + 1, 0);
  for (size_t a = 0; a < alike_.size(); ++a) first_[a + 1] = first_[a] + static_cast<size_t>(alike_[a].count);
  std::vector<size_t> next(first_.begin(), first_.end() - 1);
  std::vector<std::pair<Hash, Index>> keyed(first_.back());
  for (Index j = 0; j < n; ++j) {
    if (!eligible_[j]) continue;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index a = slot_[p_.A.index[e]];
      if (a >= 0) keyed[next[a]++] = {member_hash(j, e), j};
    }
  }
  member_.resize(keyed.size());
  for (size_t a = 0; a < alike_.size(); ++a) {
    std::sort(keyed.begin() + static_cast<std::ptrdiff_t>(first_[a]), keyed.begin() + static_cast<std::ptrdiff_t>(first_[a + 1]));
    for (size_t t = first_[a]; t < first_[a + 1]; ++t) member_[t] = keyed[t].second;
  }
  r_.work += n + p_.A.nnz() + 16LL * static_cast<long long>(keyed.size());
  r_.scratch = std::max(r_.scratch, bytes(eligible_) + bytes(item_) + bytes(count_) + bytes(outside_) + bytes(slot_) +
                                        bytes(alike_) + bytes(first_) + bytes(next) + bytes(keyed) + bytes(member_));
}

// Is column a in its row_a what column b is in its row_b?
bool Finder::same_column(Index a, Index row_a, Index b, Index row_b) {
  const SparseMatrix& A = p_.A;
  if (p_.cost[a] != p_.cost[b] || p_.col_lb[a] != p_.col_lb[b] || p_.col_ub[a] != p_.col_ub[b]) return false;
  Index e = A.begin(a), f = A.begin(b);
  const Index ea = A.end(a), eb = A.end(b);
  compared_ += (ea - e) + (eb - f);
  if (ea - e != eb - f && opt_.broken != 1) return false;
  double own_a = 0.0, own_b = 0.0;
  while (e < ea || f < eb) {
    if (e < ea && A.index[e] == row_a) {
      own_a = A.value[e++];
    } else if (f < eb && A.index[f] == row_b) {
      own_b = A.value[f++];
    } else if (opt_.broken == 1) {
      e < ea ? ++e : ++f;
    } else if (e >= ea || f >= eb || A.index[e] != A.index[f] || A.value[e] != A.value[f]) {
      return false;
    } else {
      ++e, ++f;
    }
  }
  return own_a == own_b;
}

bool Finder::same_item(Index row_a, Index row_b) {
  if (p_.row_lb[row_a] != p_.row_lb[row_b] || p_.row_ub[row_a] != p_.row_ub[row_b]) return false;
  const Index* a = columns(row_a);
  const Index* b = columns(row_b);
  for (Index t = 0; t < count_[row_a]; ++t) {
    if (!same_column(a[t], row_a, b[t], row_b)) return false;
  }
  return true;
}

// Do the merged sides and bounds stay within max_magnitude?
bool Finder::fits(Index row, size_t items) const {
  const double k = static_cast<double>(items);
  auto ok = [&](double v) { return std::isinf(v) || std::abs(k * v) <= opt_.max_magnitude; };
  if (!ok(p_.row_lb[row]) || !ok(p_.row_ub[row])) return false;
  const Index* c = columns(row);
  for (Index t = 0; t < count_[row]; ++t) {
    if (!ok(p_.col_lb[c[t]]) || !ok(p_.col_ub[c[t]])) return false;
  }
  return true;
}

std::vector<std::vector<Index>> Finder::run() {
  using Reject = MergeItemsResult::Reject;
  std::vector<std::vector<Index>> found;
  find_candidates();
  if (r_.integers == 0) {
    r_.reject = Reject::Shape;
    return found;
  }
  if (r_.candidates < 2) {
    r_.reject = Reject::Rows;
    return found;
  }
  hash_rows();
  if (alike_.empty()) return found;
  gather();
  compare_limit_ = std::max(opt_.min_compare, opt_.compare_factor * p_.A.nnz());
  for (size_t a = 0; a < alike_.size() && !r_.budget;) {
    size_t end = a + 1;
    while (end < alike_.size() && alike_[end].alike(alike_[a])) ++end;
    const size_t base = found.size();  // the classes of this hash (one, unless hashes collide)
    for (; a < end; ++a) {
      const Index row = alike_[a].row;
      size_t c = base;
      while (c < found.size() && !same_item(found[c][0], row)) ++c;
      if (c == found.size()) found.emplace_back();
      found[c].push_back(row);
      if (compared_ > compare_limit_) {
        r_.budget = true;
        break;
      }
    }
  }
  r_.work += compared_;
  found.erase(std::remove_if(found.begin(), found.end(),
                             [&](const std::vector<Index>& c) { return c.size() < 2 || !fits(c[0], c.size()); }),
              found.end());
  auto saves = [&](const std::vector<Index>& c) { return static_cast<long long>(c.size() - 1) * count_[c[0]]; };
  std::sort(found.begin(), found.end(), [&](const std::vector<Index>& a, const std::vector<Index>& b) {
    return saves(a) != saves(b) ? saves(a) > saves(b) : a[0] < b[0];
  });
  // A column belongs to one item only.
  std::vector<char> taken(static_cast<size_t>(p_.num_cols()), 0);
  size_t out = 0;
  for (std::vector<Index>& c : found) {
    size_t rows = 0;
    for (const Index row : c) {
      const Index* col = columns(row);
      if (std::any_of(col, col + count_[row], [&](Index j) { return taken[j] != 0; })) continue;
      for (Index t = 0; t < count_[row]; ++t) taken[col[t]] = 1;
      c[rows++] = row;
      r_.work += 2LL * count_[row];
    }
    c.resize(rows);
    if (rows < 2) {
      for (const Index row : c) {
        for (Index t = 0; t < count_[row]; ++t) taken[columns(row)[t]] = 0;
      }
      continue;
    }
    r_.items += static_cast<Index>(rows);
    r_.saved += static_cast<Index>(saves(c));
    r_.saved_rows += static_cast<Index>(rows - 1);
    if (&found[out] != &c) found[out] = std::move(c);
    ++out;
  }
  found.resize(out);
  r_.classes = static_cast<Index>(out);
  r_.scratch = std::max(r_.scratch, bytes(eligible_) + bytes(item_) + bytes(count_) + bytes(outside_) + bytes(slot_) +
                                        bytes(alike_) + bytes(first_) + bytes(member_) + bytes(taken) + bytes(found) +
                                        static_cast<long long>(alike_.size() * sizeof(Index)));
  return found;
}

// Fills r.map and r.problem from the classes.
void build(const MipProblem& p, const Finder& finder, const std::vector<std::vector<Index>>& found, int broken,
           MergeItemsResult& r) {
  const Index n = p.num_cols(), m = p.num_rows();
  ItemMerge& map = r.map;
  MipProblem& q = r.problem;
  map.model_cols = n;
  std::vector<char> drop_col(static_cast<size_t>(n), 0), drop_row(static_cast<size_t>(m), 0);
  std::vector<double> lb = p.col_lb, ub = p.col_ub, lo = p.row_lb, up = p.row_ub;
  for (const std::vector<Index>& rows : found) {
    ItemClass c;
    c.items = static_cast<Index>(rows.size());
    c.cols = finder.length(rows[0]);
    c.first = map.columns.size();
    c.at = map.target.size();
    c.row = rows[0];
    c.lo = p.row_lb[c.row], c.up = p.row_ub[c.row];
    const double k = c.items;
    lo[c.row] = k * c.lo;
    up[c.row] = (broken == 2 ? k - 1.0 : k) * c.up;
    for (size_t i = 0; i < rows.size(); ++i) {
      const Index* col = finder.columns(rows[i]);
      map.columns.insert(map.columns.end(), col, col + c.cols);
      if (i == 0) continue;
      drop_row[rows[i]] = 1;
      for (Index t = 0; t < c.cols; ++t) drop_col[col[t]] = 1;
    }
    for (Index t = 0; t < c.cols; ++t) {
      const Index j = map.columns[c.first + static_cast<size_t>(t)];
      map.target.push_back(j);  // the model's index, renumbered below
      map.lb.push_back(p.col_lb[j]);
      map.ub.push_back(p.col_ub[j]);
      double own = 0.0;
      for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
        if (p.A.index[e] == c.row) own = p.A.value[e];
      }
      map.sign.push_back(own < 0.0 ? -1 : 1);
      lb[j] = k * p.col_lb[j];
      ub[j] = k * p.col_ub[j];
    }
    map.classes.push_back(c);
  }
  std::vector<Index> new_row(static_cast<size_t>(m), -1), new_col(static_cast<size_t>(n), -1);
  for (Index i = 0; i < m; ++i) {
    if (drop_row[i]) continue;
    new_row[i] = static_cast<Index>(q.row_lb.size());
    q.row_lb.push_back(lo[i]);
    q.row_ub.push_back(up[i]);
  }
  q.A.num_minor = static_cast<Index>(q.row_lb.size());
  for (Index j = 0; j < n; ++j) {
    if (drop_col[j]) continue;
    new_col[j] = static_cast<Index>(map.kept.size());
    map.kept.push_back(j);
    q.cost.push_back(p.cost[j]);
    q.col_lb.push_back(lb[j]);
    q.col_ub.push_back(ub[j]);
    q.is_int.push_back(p.is_int[j]);
    if (!p.implied_int.empty()) q.implied_int.push_back(p.is_implied_int(j));
    if (!p.implied_frac.empty()) q.implied_frac.push_back(p.implied_frac_of(j));
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const Index i = new_row[p.A.index[e]];
      if (i < 0) continue;  // (no kept column is in a dropped row; with `broken` one may be)
      q.A.index.push_back(i);
      q.A.value.push_back(p.A.value[e]);
    }
    q.A.start.push_back(static_cast<Index>(q.A.index.size()));
  }
  q.A.num_major = static_cast<Index>(map.kept.size());
  for (Index& t : map.target) t = new_col[t];
  q.offset = p.offset;
  q.display_sense = p.display_sense;
  r.work += 2LL * (n + m) + p.A.nnz() + static_cast<long long>(map.columns.size());
}

std::mutex g_mutex;
MergeItemsCounts g_counts;

}  // namespace

std::vector<double> ItemMerge::sum(const std::vector<double>& x) const {
  std::vector<double> out(kept.size());
  for (size_t j = 0; j < kept.size(); ++j) out[j] = x[kept[j]];
  for (const ItemClass& c : classes) {
    const size_t cols = static_cast<size_t>(c.cols);
    for (size_t j = 0; j < cols; ++j) {
      double s = 0.0;
      for (size_t i = 0; i < static_cast<size_t>(c.items); ++i) s += x[columns[c.first + i * cols + j]];
      out[target[c.at + j]] = s;
    }
  }
  return out;
}

std::vector<double> ItemMerge::split(const std::vector<double>& x) const {
  std::vector<double> out(static_cast<size_t>(model_cols), 0.0);
  for (size_t j = 0; j < kept.size(); ++j) out[kept[j]] = x[j];
  std::vector<double> value, activity;
  for (const ItemClass& c : classes) {
    const size_t cols = static_cast<size_t>(c.cols), items = static_cast<size_t>(c.items);
    const double k = c.items;
    value.assign(cols, 0.0);
    double total = 0.0, off = 0.0;
    for (size_t j = 0; j < cols; ++j) {
      const size_t t = c.at + j;
      value[j] = std::min(std::max(x[target[t]], k * lb[t]), k * ub[t]);
      total += sign[t] * std::round(value[j]);
      off = std::max(off, std::abs(value[j] - std::round(value[j])));
    }
    if (!(off <= 0.1 && total >= k * c.lo && total <= k * c.up)) {
      for (size_t j = 0; j < cols; ++j) {
        for (size_t i = 0; i < items; ++i) out[columns[c.first + i * cols + j]] = value[j] / k;
      }
      continue;
    }
    activity.assign(items, 0.0);
    size_t turn = 0;  // the item that gets the next extra one
    for (size_t j = 0; j < cols; ++j) {
      const double s = sign[c.at + j], y = s * std::round(value[j]);
      double extra = std::fmod(y, k);  // exact, as is the quotient of what remains
      if (extra < 0.0) extra += k;
      const double each = (y - extra) / k;
      const size_t more = static_cast<size_t>(extra);
      for (size_t i = 0; i < items; ++i) {
        const double v = each + ((i + items - turn) % items < more ? 1.0 : 0.0);
        out[columns[c.first + i * cols + j]] = s * v + 0.0;  // (no -0.0)
        activity[i] += v;
      }
      turn = (turn + more) % items;
    }
    // The distances from the integers: each on the item that has room for it and whose row it moves out least.
    for (size_t j = 0; j < cols; ++j) {
      const size_t t = c.at + j;
      const double rest = value[j] - std::round(value[j]);
      if (rest == 0.0) continue;
      size_t best = items;
      double best_miss = kInf;
      for (size_t i = 0; i < items; ++i) {
        const double v = out[columns[c.first + i * cols + j]] + rest;
        if (v < lb[t] || v > ub[t]) continue;
        const double a = activity[i] + sign[t] * rest;
        const double miss = std::max({c.lo - a, a - c.up, 0.0});
        if (miss < best_miss) best = i, best_miss = miss;
      }
      if (best == items) continue;  // no item has room (the value was clamped to the merged bounds: not reached)
      out[columns[c.first + best * cols + j]] += rest;
      activity[best] += sign[t] * rest;
    }
  }
  return out;
}

MergeItemsResult merge_items(const MipProblem& p, const MergeItemsOptions& opt) {
  Timer timer;
  MergeItemsResult r;
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) {
    r.reject = MergeItemsResult::Reject::Shape;  // these parts name columns outside the rows
    r.scan_time = timer.elapsed();
    return r;
  }
  Finder finder(p, opt, r);
  const std::vector<std::vector<Index>> found = finder.run();
  r.scan_time = timer.elapsed();
  if (r.classes == 0 || r.saved < opt.min_share * r.integers) return r;
  build(p, finder, found, opt.broken, r);
  r.merged = true;
  r.action_time = timer.elapsed() - r.scan_time;
  return r;
}

int merge_items_broken() {
  const char* v = std::getenv("MILP_DEBUG_MERGE_ITEMS");
  return v ? std::atoi(v) : 0;
}

MergeItemsCounts merge_items_counts() {
  const std::lock_guard<std::mutex> lock(g_mutex);
  return g_counts;
}

void merge_items_count(const MergeItemsResult& r, MergePlace where) {
  const std::lock_guard<std::mutex> lock(g_mutex);
  MergeItemsCounts& g = g_counts;
  const bool rejected = r.reject != MergeItemsResult::Reject::None;
  ++g.attempts;
  g.early_rejects += rejected;
  g.recognized += r.classes > 0;
  g.constructed += r.merged;
  g.accepted += r.merged;
  g.budget_exhausted += r.budget;
  g.fallbacks += !rejected && !r.merged;
  if (r.merged) {
    MergeItemsCounts::At& at = g.at[static_cast<int>(where)];
    at.classes += r.classes;
    at.items += r.items;
    at.before += r.integers;
    at.after += r.integers - r.saved;
  }
  g.scan_time += r.scan_time;
  g.action_time += r.action_time;
  g.work += r.work;
  g.scratch = std::max(g.scratch, r.scratch);
}

}  // namespace milp
