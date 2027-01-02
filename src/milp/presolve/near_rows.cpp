#include "milp/presolve/near_rows.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "milp/core/work.hpp"

namespace milp {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

std::atomic<long long> g_runs{0};

std::uint64_t mix(std::uint64_t v) {  // splitmix64's last step
  v += 0x9e3779b97f4a7c15ULL;
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
  return v ^ (v >> 31);
}

// An entry's part of its row's sum: the column and the value, taken at the precision of a float (a factor between two rows
// rounds the last bits of a double).
std::uint64_t part(Index j, double ratio) {
  return mix(mix(static_cast<std::uint64_t>(j) + 1) ^ std::bit_cast<std::uint32_t>(static_cast<float>(ratio)));
}

// a b == c d, without rounding: a product is its double and the error that fma gives. Not where a product leaves the range
// in which that error is a double too.
bool same_product(double a, double b, double c, double d) {
  const double p = a * b, q = c * d;
  return p == q && std::abs(p) > 1e-280 && std::abs(p) < 1e300 && std::fma(a, b, -p) == std::fma(c, d, -q);
}

// A bit for each of some keys.
class Bits {
 public:
  explicit Bits(std::uint64_t bits) : words_(static_cast<size_t>(bits / 64), 0), mask_(bits - 1) {}
  bool has(std::uint64_t key) const { return ((words_[word(key)] >> (key & 63)) & 1U) != 0; }
  void set(std::uint64_t key) { words_[word(key)] |= 1ULL << (key & 63); }

 private:
  size_t word(std::uint64_t key) const { return static_cast<size_t>((key & mask_) >> 6); }
  std::vector<std::uint64_t> words_;
  std::uint64_t mask_;
};

class NearRows {
 public:
  NearRows(const MipProblem& p, const NearRowsOptions& opt) : p_(p), opt_(opt), m_(p.num_rows()), n_(p.num_cols()) {}

  NearRowsResult run() {
    if (std::any_of(p_.is_int.begin(), p_.is_int.end(), [](char c) { return c != 0; }) && m_ > 1 && fits() && read_rows() &&
        hash_rows() && merge_copies() && find_candidates() && !items_.empty()) {
      bounds_of_columns();
      if (sort_candidates()) read_groups();
      collect();
    }
    return std::move(r_);
  }

 private:
  using Outcome = NearRowsResult::Outcome;

  // A row without one of its columns.
  struct Item {
    std::uint64_t key = 0;     // of what is left
    Index col = -1, row = -1;  // the column
    double coef = 0.0;         // its value over scale
    double scale = 1.0;        // the first entry of what is left
    bool operator<(const Item& o) const { return key != o.key ? key < o.key : col != o.col ? col < o.col : row < o.row; }
  };

  // A row of a group, over its scale:  lo - tl <= f(x) + c z <= up + tu  at every point within the tolerance.
  struct Member {
    double lo, up, tl, tu, c, scale;
    Index row;
  };

  static size_t at(Index i) { return static_cast<size_t>(i); }

  // Before a pass: does the caller go on? Then its work counts, before it is done.
  bool begin(long long work) {
    if (opt_.stop && opt_.stop()) {
      r_.outcome = Outcome::Stopped;
      return false;
    }
    r_.work += work;
    work::add(work);
    return true;
  }
  bool begin_comparison(long long work) {
    if (compared_ + work > opt_.max_work) {
      r_.outcome = Outcome::Budget;
      return false;
    }
    compared_ += work;
    return begin(work);
  }

  bool take(long long bytes) {
    if (opt_.max_bytes > 0 && bytes > opt_.max_bytes) {
      r_.outcome = Outcome::Memory;
      return false;
    }
    r_.bytes = std::max(r_.bytes, bytes);
    return true;
  }
  // The arrays whose sizes are known: of a row, of a column, the three bit fields and the matrix by rows.
  bool fits() {
    bits_ = std::bit_ceil(16 * static_cast<std::uint64_t>(p_.A.nnz()) + 64);
    constexpr long long kRow = 3 * sizeof(Index) + 8 * sizeof(double) + 1 + sizeof(std::pair<std::uint64_t, Index>) +
                               2 * sizeof(Index);
    constexpr long long kCol = 2 * sizeof(double) + 2 * sizeof(Index);
    fixed_bytes_ = kRow * m_ + kCol * n_ + 3 * static_cast<long long>(bits_ / 8) +
                   static_cast<long long>(sizeof(Index) + sizeof(double)) * p_.A.nnz();
    return take(fixed_bytes_);
  }

  // f(row, column, value) for every entry of the rows read.
  template <class F>
  void for_entries(F f) const {
    for (Index j = 0; j < n_; ++j) {
      for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
        const Index i = p_.A.index[e];
        if (!skip_[i] && p_.A.value[e] != 0.0) f(i, j, p_.A.value[e]);
      }
    }
  }

  // The first two entries of every row: what is left of a row without one column is taken over the row's first entry, or
  // over its second where the column taken out is the first.
  bool read_rows() {
    if (!begin(static_cast<long long>(m_) + n_ + p_.A.nnz())) return false;
    first_.assign(at(m_), -1), second_.assign(at(m_), -1), len_.assign(at(m_), 0);
    a1_.assign(at(m_), 0.0), a2_.assign(at(m_), 0.0);
    skip_.assign(at(m_), 0);
    for (Index i = 0; i < m_; ++i) skip_[i] = !is_finite(p_.row_lb[i]) && !is_finite(p_.row_ub[i]);
    for (const MipProblem::LiftedRow& lr : p_.lifted_rows) skip_[lr.row] = 1;
    for_entries([&](Index i, Index j, double a) {
      if (len_[i]++ == 0) {
        first_[i] = j, a1_[i] = a;
      } else if (len_[i] == 2) {
        second_[i] = j, a2_[i] = a;
      }
    });
    for (Index i = 0; i < m_; ++i) skip_[i] = skip_[i] || len_[i] == 0;
    return true;
  }

  // Every row's sum over its first entry, and that of the entries behind the first over its second.
  bool hash_rows() {
    if (!begin(p_.A.nnz())) return false;
    h1_.assign(at(m_), 0), h2_.assign(at(m_), 0);
    for_entries([&](Index i, Index j, double a) {
      h1_[i] += part(j, a / a1_[i]);
      if (j != first_[i]) h2_[i] += part(j, a / a2_[i]);
    });
    return true;
  }
  std::uint64_t rest_key(Index i, Index j, double a) const { return j == first_[i] ? h2_[i] : h1_[i] - part(j, a / a1_[i]); }

  bool make_rows() {
    if (rows_.num_major > 0) return true;
    if (!begin(2LL * p_.A.nnz())) return false;
    rows_ = p_.A.transpose();
    return true;
  }

  // Is row i without column ci the row k without column ck, up to the factor si / sk? (-1: the whole row.)
  bool same_rest(Index i, Index ci, double si, Index k, Index ck, double sk) const {
    Index e = rows_.begin(i), f = rows_.begin(k);
    const Index ee = rows_.end(i), fe = rows_.end(k);
    for (;; ++e, ++f) {
      while (e < ee && (rows_.index[e] == ci || rows_.value[e] == 0.0)) ++e;
      while (f < fe && (rows_.index[f] == ck || rows_.value[f] == 0.0)) ++f;
      if (e == ee || f == fe) return e == ee && f == fe;
      if (rows_.index[e] != rows_.index[f] || !same_product(rows_.value[e], sk, rows_.value[f], si)) return false;
    }
  }

  // Rows equal up to a factor would be together in a group of every one of their columns: one of them stands for all, with
  // the tightest sides. `whole_` has each such row once, by its sum.
  bool merge_copies() {
    for (Index i = 0; i < m_; ++i) {
      if (!skip_[i]) whole_.push_back({h1_[i], i});
    }
    if (!begin(8LL * static_cast<long long>(whole_.size()))) return false;
    std::sort(whole_.begin(), whole_.end());
    lo_.assign(at(m_), 0.0), up_.assign(at(m_), 0.0), tl_.assign(at(m_), 0.0), tu_.assign(at(m_), 0.0);
    for (Index i = 0; i < m_; ++i) {
      if (skip_[i]) continue;
      lo_[i] = (a1_[i] > 0 ? p_.row_lb[i] : p_.row_ub[i]) / a1_[i];
      up_[i] = (a1_[i] > 0 ? p_.row_ub[i] : p_.row_lb[i]) / a1_[i];
      tl_[i] = tu_[i] = opt_.feas_tol / std::abs(a1_[i]);
    }
    size_t kept = 0;
    for (size_t g0 = 0, g1; g0 < whole_.size(); g0 = g1) {
      const auto [h, rep] = whole_[g0];
      long long work = 0;
      for (g1 = g0 + 1; g1 < whole_.size() && whole_[g1].first == h; ++g1) work += len_[rep] + len_[whole_[g1].second];
      if (work > 0 && !(make_rows() && begin_comparison(work))) return false;
      for (size_t k = g0 + 1; k < g1; ++k) {
        const Index i = whole_[k].second;
        if (!same_rest(i, -1, a1_[i], rep, -1, a1_[rep])) {  // it stays a row of its own, only not in whole_
          ++r_.refused;
          continue;
        }
        if (lo_[i] > lo_[rep]) lo_[rep] = lo_[i], tl_[rep] = tl_[i];
        if (up_[i] < up_[rep]) up_[rep] = up_[i], tu_[rep] = tu_[i];
        skip_[i] = 1;
      }
      whole_[kept++] = {h, rep};
    }
    whole_.resize(kept);
    return true;
  }

  // The rows without one integer column that another row without the same column equals, or a whole row, by their sums. Two
  // bit fields tell the sums seen once from those seen again.
  bool find_candidates() {
    Bits once(bits_), twice(bits_), whole(bits_);
    for (const auto& [h, i] : whole_) whole.set(mix(h));
    const auto place = [](std::uint64_t key, Index j) {
      return mix(key ^ ((static_cast<std::uint64_t>(j) + 1) * 0xd6e8feb86659fd93ULL));
    };
    if (!begin(p_.A.nnz())) return false;
    for_entries([&](Index i, Index j, double a) {
      if (!p_.is_int[j] || len_[i] < 2) return;
      const std::uint64_t b = place(rest_key(i, j, a), j);
      if (once.has(b)) twice.set(b);
      once.set(b);
    });
    if (!begin(p_.A.nnz())) return false;
    bool room = true;
    for_entries([&](Index i, Index j, double a) {
      if (!room || !p_.is_int[j] || len_[i] < 2) return;
      const std::uint64_t key = rest_key(i, j, a);
      if (!twice.has(place(key, j)) && !whole.has(mix(key))) return;
      const double scale = j == first_[i] ? a2_[i] : a1_[i];
      room = add_item({key, j, i, a / scale, scale});
    });
    return room;
  }
  bool add_item(const Item& it) {
    if (items_.size() == item_room_) {  // the old array and the new one
      const size_t next = std::max<size_t>(1024, 2 * item_room_);
      if (!take(fixed_bytes_ + static_cast<long long>((item_room_ + next) * sizeof(Item)))) return false;
      items_.reserve(next);
      item_room_ = next;
    }
    items_.push_back(it);
    return true;
  }
  bool sort_candidates() {
    if (!begin(8LL * static_cast<long long>(items_.size()))) return false;
    std::sort(items_.begin(), items_.end());
    return make_rows();
  }

  void bounds_of_columns() {
    clb_ = p_.col_lb, cub_ = p_.col_ub;
    for (Index j = 0; j < n_; ++j) {
      if (p_.is_int[j]) clb_[j] = std::ceil(clb_[j] - 1e-6), cub_[j] = std::floor(cub_[j] + 1e-6);  // as presolve starts
    }
    upper_.assign(at(n_), -1), lower_.assign(at(n_), -1);
  }

  Member member(Index row, double coef, double scale) const {
    const double q = a1_[row] / scale;  // the sides kept are those over the row's first entry
    const bool same = q > 0;
    return Member{(same ? lo_[row] : up_[row]) * q, (same ? up_[row] : lo_[row]) * q, (same ? tl_[row] : tu_[row]) * std::abs(q),
                  (same ? tu_[row] : tl_[row]) * std::abs(q), coef, scale, row};
  }

  void read_groups() {
    for (size_t g0 = 0, g1; g0 < items_.size(); g0 = g1) {
      const Item& head = items_[g0];
      const auto it = std::lower_bound(whole_.begin(), whole_.end(), std::pair<std::uint64_t, Index>{head.key, -1});
      const Index whole = it != whole_.end() && it->first == head.key ? it->second : -1;
      long long work = whole >= 0 ? len_[whole] + len_[head.row] : 0;
      for (g1 = g0 + 1; g1 < items_.size() && items_[g1].key == head.key && items_[g1].col == head.col; ++g1) {
        work += len_[items_[g1].row] + len_[head.row];
      }
      if (work == 0) continue;  // alone: another row's place in the bit field
      if (!begin_comparison(work)) return;
      group_.clear();
      if (whole >= 0) {
        if (same_rest(whole, -1, a1_[whole], head.row, head.col, head.scale)) {
          group_.push_back(member(whole, 0.0, a1_[whole]));
        } else {
          ++r_.refused;
        }
      }
      group_.push_back(member(head.row, head.coef, head.scale));
      for (size_t k = g0 + 1; k < g1; ++k) {
        const Item& o = items_[k];
        if (same_rest(o.row, o.col, o.scale, head.row, head.col, head.scale)) {
          group_.push_back(member(o.row, o.coef, o.scale));
        } else {
          ++r_.refused;
        }
      }
      if (group_.size() < 2) continue;
      ++r_.groups;
      r_.members += static_cast<long long>(group_.size());
      if (!bound(head.col)) return;
    }
  }

  // The bounds on column z from the pairs of group_.
  bool bound(Index z) {
    if (group_.size() > static_cast<size_t>(std::max(opt_.max_members, 0))) group_.resize(static_cast<size_t>(opt_.max_members));
    const auto ups = std::count_if(group_.begin(), group_.end(), [](const Member& g) { return is_finite(g.up); });
    const auto los = std::count_if(group_.begin(), group_.end(), [](const Member& g) { return is_finite(g.lo); });
    if (!begin(static_cast<long long>(ups) * static_cast<long long>(los))) return false;
    for (const Member& u : group_) {
      if (!is_finite(u.up)) continue;
      for (const Member& l : group_) {
        if (&u != &l && is_finite(l.lo)) pair(z, u, l);
      }
    }
    return true;
  }

  void pair(Index z, const Member& u, const Member& l) {
    const double d = u.c - l.c, e = 4.0 * kEps * (std::abs(u.c) + std::abs(l.c));  // the difference, and its rounding
    if (!(std::abs(d) > e)) return;
    // (d -+ e) z <= room at every point within the tolerance.
    const double room = u.up - l.lo + u.tu + l.tl + 8.0 * kEps * (std::abs(u.up) + std::abs(l.lo));
    const double end = room / d;
    if (!(std::abs(end) <= 1e9)) return;
    // By how much the pair is violated at the value v, whatever the other columns are: it grows with v on d's side.
    const auto over = [&](double v) { return d * v - e * std::abs(v) - room; };
    const double step = d > 0 ? 1.0 : -1.0;
    double b = d > 0 ? std::floor(end) : std::ceil(end);
    if (!(over(b + step) > 0)) b += step;  // the quotient was rounded, or the excess is within e
    if (!(over(b + step) > 0) || std::abs(b) > 1e9) return;
    if (opt_.broken) b -= step;
    if (d > 0 ? b >= cub_[z] : b <= clb_[z]) return;
    (d > 0 ? cub_ : clb_)[z] = b;
    upper_[z] = u.row, lower_[z] = l.row;
    r_.excess = std::min(r_.excess, over(b + step) * std::min(std::abs(u.scale), std::abs(l.scale)));
    r_.excess_col = std::min(r_.excess_col, over(b + step) / std::abs(d));
  }

  void collect() {
    for (Index j = 0; j < n_; ++j) {
      if (upper_[j] < 0) continue;
      r_.fixed += clb_[j] == cub_[j];
      r_.infeasible = r_.infeasible || clb_[j] > cub_[j];
      r_.found.push_back({j, clb_[j], cub_[j], upper_[j], lower_[j]});
    }
  }

  const MipProblem& p_;
  const NearRowsOptions& opt_;
  const Index m_, n_;
  NearRowsResult r_;
  std::uint64_t bits_ = 64;  // of each bit field
  long long fixed_bytes_ = 0;
  long long compared_ = 0;
  // By row. skip_: not read; or a copy, up to a factor, of another row.
  std::vector<Index> first_, second_, len_;
  std::vector<double> a1_, a2_;
  std::vector<char> skip_;
  std::vector<std::uint64_t> h1_, h2_;
  std::vector<double> lo_, up_, tl_, tu_;  // sides over a1_, and what each may be missed by
  std::vector<std::pair<std::uint64_t, Index>> whole_;
  SparseMatrix rows_;  // made for the first comparison
  std::vector<Item> items_;
  size_t item_room_ = 0;
  // By column: the bounds, and the pair that moved one last.
  std::vector<double> clb_, cub_;
  std::vector<Index> upper_, lower_;
  std::vector<Member> group_;
};

}  // namespace

NearRowsResult near_rows(const MipProblem& p, const NearRowsOptions& opt) {
  g_runs.fetch_add(1, std::memory_order_relaxed);
  return NearRows(p, opt).run();
}

const char* near_rows_name(NearRowsResult::Outcome o) {
  switch (o) {
    case NearRowsResult::Outcome::Done: return "all read";
    case NearRowsResult::Outcome::Memory: return "left out, no room in the memory limit";
    case NearRowsResult::Outcome::Budget: return "up to the work limit";
    case NearRowsResult::Outcome::Stopped: return "stopped";
  }
  return "?";
}

long long near_rows_runs() { return g_runs.load(std::memory_order_relaxed); }

}  // namespace milp
