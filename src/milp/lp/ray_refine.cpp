#include "milp/lp/ray_refine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/types.hpp"
#include "milp/lp/lu.hpp"

namespace milp {

namespace {

// An integer modulo 2^128, read as a signed one. Sums and products wrap; who reads a value has shown that it is in range.
struct Wide {
  uint64_t lo = 0, hi = 0;
};

Wide negated(Wide a) {
  a.lo = ~a.lo + 1;
  a.hi = ~a.hi + (a.lo == 0 ? 1 : 0);
  return a;
}

Wide shifted(Wide a, int s) {  // a 2^s, 0 <= s < 128
  if (s >= 64) return {0, a.lo << (s - 64)};
  if (s == 0) return a;
  return {a.lo << s, (a.hi << s) | (a.lo >> (64 - s))};
}

void add(Wide& a, const Wide& b) {
  a.lo += b.lo;
  a.hi += b.hi + (a.lo < b.lo ? 1 : 0);
}

Wide times(const Wide& a, uint64_t x) {
  const uint64_t a0 = a.lo & 0xffffffffu, a1 = a.lo >> 32, x0 = x & 0xffffffffu, x1 = x >> 32;
  const uint64_t low = a0 * x0, m1 = a1 * x0 + (low >> 32), m2 = a0 * x1 + (m1 & 0xffffffffu);
  return {(m2 << 32) | (low & 0xffffffffu), a1 * x1 + (m1 >> 32) + (m2 >> 32) + a.hi * x};
}

double value(const Wide& a) {  // rounded
  const bool neg = (a.hi >> 63) != 0;
  const Wide m = neg ? negated(a) : a;
  const double v = static_cast<double>(m.hi) * 0x1p64 + static_cast<double>(m.lo);
  return neg ? -v : v;
}

constexpr int kDigits = 44;        // bits of the ray's first digits, and at most of each step's
constexpr int kEntryBits = 110;    // of an integer entry in a row that is to be 0
constexpr int kApart = 400;        // powers of two between the units of a row's entries: their squares are doubles
constexpr double kNear = 0x1p-26;  // a row's sum under this part of its terms is taken for a 0 to be reached

struct Entry {
  Index row, col;
  Wide m;
  double v;  // m, exactly (53 bits)
};

// Rows that hold with room: `room` of each is left to lose, in units of 2^-q, and `moved` bounds what the columns have
// moved since, in the same units.
struct Settled {
  int q = 0;
  double moved = 0.0;
  std::vector<std::pair<Index, double>> rows;  // (row, room)
};

class Refiner {
 public:
  Refiner(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& row_lb,
          const std::vector<double>& row_ub, const std::vector<double>& ray, long long max_work)
      : A_(A), cost_(cost), row_lb_(row_lb), row_ub_(row_ub), ray_(ray), max_work_(max_work) {}

  // The columns to use; those to leave out in another attempt are added to `drop`.
  bool run(const std::vector<Index>& cols, std::vector<Index>& drop, RayRefinement& r) {
    n_ = static_cast<Index>(cols.size());
    if (!integers(cols, r)) return false;
    if (!start(cols, r)) return false;
    return refine(cols, drop, r);
  }

 private:
  static bool fail(RayRefinement& r, const char* why) {
    r.why = why;
    return false;
  }

  // The rows of the columns in integers: column j in units of 2^ilogb(ray[j]), so that the ray's entries are in [1, 2),
  // and each row times a power of two. The last row is the cost.
  bool integers(const std::vector<Index>& cols, RayRefinement& r) {
    std::vector<Index> row_of(static_cast<size_t>(A_.num_minor), -1);
    struct Part {
      Index row, col;
      int e;
      uint64_t u;
      bool neg;
    };
    std::vector<Part> parts;
    std::vector<int> low;
    bool normal = true;
    const auto part = [&](Index row, Index col, double v, int scale) {
      normal = normal && std::isnormal(v);
      if (!normal) return;
      int e = 0;
      uint64_t u = static_cast<uint64_t>(std::ldexp(std::frexp(std::abs(v), &e), 53));
      e += scale - 53;
      while (!(u & 1u)) u >>= 1, ++e;
      parts.push_back({row, col, e, u, v < 0.0});
      low[row] = std::min(low[row], e);
    };
    constexpr int kNone = std::numeric_limits<int>::max();
    for (Index c = 0; c < n_; ++c) {
      const Index j = cols[c];
      for (Index k = A_.begin(j); k < A_.end(j); ++k) {
        const Index i = A_.index[k];
        if (A_.value[k] == 0.0 || (!is_finite(row_lb_[i]) && !is_finite(row_ub_[i]))) continue;
        if (row_of[i] < 0) {
          row_of[i] = static_cast<Index>(low.size());
          low.push_back(kNone);
          lower_.push_back(is_finite(row_lb_[i])), upper_.push_back(is_finite(row_ub_[i]));
        }
        part(row_of[i], c, A_.value[k], std::ilogb(ray_[j]));
      }
    }
    m_ = static_cast<Index>(low.size());
    low.push_back(kNone);
    lower_.push_back(false), upper_.push_back(true);
    for (Index c = 0; c < n_; ++c)
      if (cost_[cols[c]] != 0.0) part(m_, c, cost_[cols[c]], std::ilogb(ray_[cols[c]]));
    r.work += A_.num_minor + static_cast<long long>(parts.size());
    if (!normal) return fail(r, "an entry is not a normal double");
    sum_.assign(static_cast<size_t>(m_) + 1, 0.0);
    count_.assign(static_cast<size_t>(m_) + 1, 0);
    fits_.assign(static_cast<size_t>(m_) + 1, 1);
    std::vector<double> row2(static_cast<size_t>(m_) + 1, 0.0), col2(static_cast<size_t>(n_), 0.0);
    for (const Part& p : parts) {
      const int s = p.e - low[p.row];
      if (s > kApart) return fail(r, "a row's terms are too far apart in size");
      const bool fits = std::bit_width(p.u) + s <= kEntryBits;
      if (!fits) fits_[p.row] = 0;
      Wide m = fits ? shifted({p.u, 0}, s) : Wide{};
      if (p.neg) m = negated(m);
      const double v = std::ldexp(static_cast<double>(p.u), s);
      entries_.push_back({p.row, p.col, m, p.neg ? -v : v});
      sum_[p.row] += v, ++count_[p.row];
      row2[p.row] += v * v, col2[p.col] += v * v;
    }
    // Hadamard's bound of any minor, by its rows (at most n) or by its columns; a row or column may also be left out.
    const auto bits = [](std::vector<double>& norm2, size_t most) {
      if (norm2.size() > most) {
        std::nth_element(norm2.begin(), norm2.begin() + static_cast<std::ptrdiff_t>(most), norm2.end(), std::greater<>());
        norm2.resize(most);
      }
      double b = 0.0;
      for (const double v : norm2) b += 0.5 * std::log2(std::max(1.0, v)) + 1e-9;  // 1e-9: the rounding of norm and log
      return b;
    };
    bits_ = std::min(bits(row2, static_cast<size_t>(n_)), bits(col2, static_cast<size_t>(n_)));
    bits_ += std::log2(static_cast<double>(n_) + 1.0) + 2.0;
    return true;
  }

  // left_ = 2^shift left_ + (matrix) x for the rows not settled, exactly. est_ is the same in doubles, off by less than err_.
  void advance(const std::vector<int64_t>& x, int shift) {
    for (Index i = 0; i <= m_; ++i) {
      est_[i] = std::ldexp(value(left_[i]), shift);
      size_[i] = std::abs(est_[i]);
      left_[i] = shifted(left_[i], shift);
    }
    for (const Entry& e : entries_) {
      const int64_t d = x[e.col];
      if (d == 0) continue;
      Wide p = times(e.m, d < 0 ? ~static_cast<uint64_t>(d) + 1 : static_cast<uint64_t>(d));
      if (d < 0) p = negated(p);
      add(left_[e.row], p);
      const double t = e.v * static_cast<double>(d);
      est_[e.row] += t, size_[e.row] += std::abs(t);
    }
  }
  double err(Index i) const { return size_[i] * (count_[i] + 8.0) * 0x1p-51; }
  bool in_range(Index i) const { return std::abs(est_[i]) + err(i) < 0x1p126; }

  // Row i holds with room (the sum v, in units of 2^-q_) and leaves the refinement; false: it is missed.
  bool settle(Index i, double v, Settled& s) {
    if (v > 0.0 ? upper_[i] : lower_[i]) return false;
    s.rows.push_back({i, 0.5 * std::abs(v)});
    if (i == m_) gain_ = std::log2(0.5 * std::abs(v)) - q_;
    active_[i] = 0;
    return true;
  }

  bool start(const std::vector<Index>& cols, RayRefinement& r) {
    const size_t rows = static_cast<size_t>(m_) + 1;
    left_.assign(rows, Wide{}), est_.assign(rows, 0.0), size_.assign(rows, 0.0), active_.assign(rows, 1);
    x_.resize(static_cast<size_t>(n_));
    for (Index c = 0; c < n_; ++c) {
      const double d = ray_[cols[c]];
      x_[c] = std::llround(std::ldexp(d, kDigits - std::ilogb(d)));
    }
    q_ = kDigits;
    advance(x_, 0);
    r.work += static_cast<long long>(entries_.size());
    Settled s;
    s.q = q_;
    for (Index i = 0; i <= m_; ++i) {
      if (std::abs(est_[i]) >= kNear * size_[i] && std::abs(est_[i]) > 4.0 * err(i)) {
        if (!settle(i, est_[i], s)) return fail(r, i == m_ ? "it does not gain" : "it misses a row");
      } else if (!fits_[i]) {
        return fail(r, "a row's terms are too far apart in size");
      } else if (!in_range(i)) {
        return fail(r, "the numbers grow too large");
      }
    }
    settled_.push_back(std::move(s));
    compress();
    return true;
  }

  void compress() {
    std::erase_if(entries_, [&](const Entry& e) { return !active_[e.row]; });
    for (Index i = 0; i <= m_; ++i)
      if (!active_[i]) left_[i] = Wide{};
  }

  // Every settled row has kept its room.
  bool room_left() const {
    for (const Settled& s : settled_)
      for (const auto& [i, room] : s.rows)
        if (!(sum_[i] * s.moved * (1.0 + 1e-6) < room)) return false;
    return true;
  }

  // The bound of the header, for the ray as it is now.
  bool proves() const {
    if (active_[m_]) return false;
    double worst = 0.0;
    for (Index i = 0; i < m_; ++i) {
      if (!active_[i]) continue;
      const double v = value(left_[i]);
      if (v > 0.0 ? upper_[i] : lower_[i]) worst = std::max(worst, std::abs(v));
    }
    return worst == 0.0 || std::log2(worst) - q_ + bits_ < gain_;
  }

  bool refine(const std::vector<Index>& cols, std::vector<Index>& drop, RayRefinement& r) {
    if (proves()) return room_left() || fail(r, "it misses a row");
    // The square matrix: the rows to be 0, empty ones or empty columns for the rest. The factorization puts unit columns for
    // what is dependent: those columns of the ray stay as they are, those rows are followed only.
    std::vector<Index> place(static_cast<size_t>(m_) + 1, -1), row_at;
    for (Index i = 0; i < m_; ++i)
      if (active_[i]) place[i] = static_cast<Index>(row_at.size()), row_at.push_back(i);
    const Index t = static_cast<Index>(row_at.size()), dim = std::max(n_, t);
    std::vector<double> top(static_cast<size_t>(m_) + 1, 0.0);
    for (const Entry& e : entries_) top[e.row] = std::max(top[e.row], std::abs(e.v));
    std::vector<int> exp(static_cast<size_t>(m_) + 1, 0);
    for (Index i = 0; i <= m_; ++i) exp[i] = top[i] > 0.0 ? std::ilogb(top[i]) : 0;
    std::vector<Index> begin(static_cast<size_t>(dim) + 1, 0);
    for (const Entry& e : entries_)
      if (e.row != m_) ++begin[static_cast<size_t>(e.col) + 1];
    for (Index c = 0; c < dim; ++c) begin[static_cast<size_t>(c) + 1] += begin[c];
    std::vector<Index> index(static_cast<size_t>(begin[dim])), next(begin.begin(), begin.end() - 1);
    std::vector<double> val(index.size());
    for (const Entry& e : entries_) {
      if (e.row == m_) continue;
      const Index k = next[e.col]++;
      index[k] = place[e.row], val[k] = std::ldexp(e.v, -exp[e.row]);
    }
    LuFactor lu;
    lu.interruptible = true;
    lu.storage_limit = 400'000'000;
    std::vector<std::pair<Index, Index>> replaced;
    lu.factorize(dim, begin, index, val, &replaced);
    if (lu.aborted()) return fail(r, lu.over_storage() ? "its factorization is too large" : "stopped at a limit");
    std::vector<char> fixed(static_cast<size_t>(dim), 0), follow(static_cast<size_t>(m_) + 1, 0);
    for (Index c = n_; c < dim; ++c) fixed[c] = 1;
    for (const auto& [c, i] : replaced) {
      fixed[c] = 1;
      if (i < t) follow[row_at[i]] = 1;
    }
    follow[m_] = 1;
    const long long step_work =
        4 * static_cast<long long>(entries_.size()) + 2 * static_cast<long long>(lu.factor_nnz()) + 4LL * dim + 2LL * m_;
    r.work += static_cast<long long>(index.size()) + lu.factor_nnz();
    const double steps = bits_ / kDigits;
    if (steps * static_cast<double>(step_work) > static_cast<double>(max_work_ - r.work)) return fail(r, "it is too large");
    std::vector<double> y(static_cast<size_t>(dim));
    for (;;) {
      if ((r.steps++ & 15) == 0 && interrupted_or_expired()) return fail(r, "stopped at a limit");
      if ((r.work += step_work) > max_work_) return fail(r, "it is too large");
      std::fill(y.begin(), y.end(), 0.0);
      for (Index k = 0; k < t; ++k)
        if (active_[row_at[k]] && !follow[row_at[k]]) y[k] = -std::ldexp(value(left_[row_at[k]]), -exp[row_at[k]]);
      lu.ftran(y);
      double big = 0.0;
      for (Index c = 0; c < n_; ++c) {
        if (fixed[c]) y[c] = 0.0;
        if (!std::isfinite(y[c])) return fail(r, "its digits do not converge");
        big = std::max(big, std::abs(y[c]));
      }
      if (std::ldexp(big, -q_) >= 0.25) {  // entries that are nothing but an error, perhaps
        for (Index c = 0; c < n_; ++c)
          if (std::ldexp(std::abs(y[c]), -q_) >= 0.25) drop.push_back(cols[c]);
        return fail(r, "its digits do not converge");
      }
      // Of the rows that are only followed, those which the digits to come cannot bring to 0.
      Settled s;
      s.q = q_;
      for (Index i = 0; i <= m_; ++i) {
        if (!active_[i] || !follow[i]) continue;
        const double v = value(left_[i]);
        if (std::abs(v) <= 0x1p12 * sum_[i] * std::max(big, 1.0)) continue;
        if (!settle(i, v, s)) return fail(r, i == m_ ? "it does not gain" : "it misses a row");
      }
      if (!s.rows.empty()) {
        if (settled_.size() >= 64) return fail(r, "its digits do not converge");
        settled_.push_back(std::move(s));
        compress();
      }
      const int shift = big > 0.0 ? std::min(60, kDigits - 1 - std::ilogb(big)) : kDigits;
      if (shift < 8) return fail(r, "its digits do not converge");
      double moved = 0.0;
      for (Index c = 0; c < n_; ++c) {
        x_[c] = std::llround(std::ldexp(y[c], shift));
        moved = std::max(moved, std::abs(static_cast<double>(x_[c])));
      }
      for (Settled& e : settled_) e.moved += std::ldexp(moved, std::max(-1000, e.q - q_ - shift));
      // The ray's entries are at least 1 in size: their signs stay.
      if (!(settled_.front().moved < 0x1p43)) return fail(r, "its digits do not converge");
      advance(x_, shift);
      q_ += shift;
      for (Index i = 0; i <= m_; ++i)
        if (active_[i] && !in_range(i)) return fail(r, "the numbers grow too large");
      if (proves()) return room_left() || fail(r, "it misses a row");
    }
  }

  const SparseMatrix& A_;
  const std::vector<double>&cost_, &row_lb_, &row_ub_, &ray_;
  const long long max_work_;
  Index n_ = 0, m_ = 0;                  // columns; rows without the cost row, which is row m_
  std::vector<Entry> entries_;           // of the rows not settled
  std::vector<char> lower_, upper_;      // the row has that side
  std::vector<double> sum_;              // of a row's entries in size
  std::vector<Index> count_;             // of a row's entries
  std::vector<char> fits_;               // the row's integers fit; else only est_ is right (a row settled at the start)
  double bits_ = 0.0;                    // log2 of (n + 1) H, with something to spare
  double gain_ = 0.0;                    // log2 of the gain, once the cost row is settled
  int q_ = 0;                            // the ray so far is an integer vector times 2^-q_
  std::vector<int64_t> x_;               // its last digits
  std::vector<Wide> left_;               // the rows' sums, in units of 2^-q_
  std::vector<double> est_, size_;       // as doubles, and the sum of the terms' sizes
  std::vector<char> active_;             // not settled
  std::vector<Settled> settled_;
};

}  // namespace

RayRefinement refine_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                         const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                         const std::vector<double>& row_ub, const std::vector<double>& ray, long long max_work) {
  RayRefinement r;
  std::vector<Index> cols;
  for (Index j = 0; j < A.num_major; ++j)
    if (std::isnormal(ray[j]) && !is_finite(ray[j] > 0.0 ? col_ub[j] : col_lb[j])) cols.push_back(j);
  // An entry of the ray that is an error of the LP's has no digits to be found: again without it, a few times.
  for (int attempt = 0; attempt < 4 && !cols.empty(); ++attempt) {
    std::vector<Index> drop;
    Refiner f(A, cost, row_lb, row_ub, ray, max_work);
    if (f.run(cols, drop, r)) {
      r.proven = true, r.why = "";
      return r;
    }
    if (drop.empty()) return r;
    std::erase_if(cols, [&](Index j) { return std::binary_search(drop.begin(), drop.end(), j); });
  }
  if (cols.empty()) r.why = "it has no entry";
  return r;
}

}  // namespace milp
