#include "milp/presolve/parity_infeas.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>

namespace milp {

namespace {

// A whole number that no rounding made: from 2^53 on a double may stand for its odd neighbour.
bool whole(double v) { return std::abs(v) < 0x1p53 && v == static_cast<double>(static_cast<std::int64_t>(v)); }

bool odd(double v) { return (static_cast<std::int64_t>(v) & 1) != 0; }  // of a whole number, negative ones too

// The rows as classes that are in a contradiction together or not at all, and one class of the rows that are in none.
class Classes {
 public:
  explicit Classes(Index rows) : out_(rows), up_(static_cast<size_t>(rows) + 1), side_(static_cast<size_t>(rows) + 1, 0) {
    for (Index i = 0; i <= rows; ++i) up_[i] = i;
  }
  Index out() const { return out_; }  // the class of the rows in none
  // The classes, that one apart, whose sides add up to an odd number. With none left there is no contradiction.
  Index odd_left() const { return odd_left_; }
  bool odd_side(Index c) const { return side_[c] != 0; }
  bool is_class(Index i) const { return up_[i] == i; }  // it has not been joined to another
  void set_odd(Index row) { side_[row] = 1, ++odd_left_; }

  Index of(Index i) {
    while (up_[i] != i) i = up_[i] = up_[up_[i]];
    return i;
  }
  void join(Index a, Index b) {  // two classes; the one that stays is out(), or the lower number
    if (b == out_ || (a != out_ && b < a)) std::swap(a, b);
    odd_left_ -= side_[a] + side_[b];
    side_[a] = a == out_ ? 0 : side_[a] ^ side_[b];
    odd_left_ += side_[a];
    up_[b] = a;
  }

 private:
  Index out_, odd_left_ = 0;
  std::vector<Index> up_;
  std::vector<char> side_;
};

// Columns that no class or pair of classes settles, by the classes that they are odd in.
struct Held {
  std::vector<Index> start{0}, cls;
  Index size() const { return static_cast<Index>(start.size()) - 1; }
};

// The classes in which a column is odd: entries of the same class cancel in pairs.
class OddClasses {
 public:
  explicit OddClasses(Index rows) : flag_(static_cast<size_t>(rows) + 1, 0) {}
  void flip(Index c) {
    if (flag_[c] == 0) flag_[c] = 1, touched_.push_back(c);
    flag_[c] ^= 2;
  }
  // Those classes, then none for the next column. A class that went out since its flip is not one of them.
  const std::vector<Index>& take(const Classes& rows) {
    size_t n = 0;
    for (Index c : touched_) {
      if ((flag_[c] & 2) && rows.is_class(c)) touched_[n++] = c;
      flag_[c] = 0;
    }
    touched_.resize(n);
    classes_.swap(touched_);
    touched_.clear();
    return classes_;
  }

 private:
  std::vector<char> flag_;  // 1: touched; 2: odd
  std::vector<Index> touched_, classes_;
};

std::atomic<long long> g_runs{0};

// The numbers that counting reads: whole, and at most 2^31 in size.
bool whole31(double v) { return std::abs(v) <= 0x1p31 && v == std::floor(v); }

// Sums within +-kMost that refuse what would leave it: a signed overflow is undefined.
constexpr long long kMost = std::numeric_limits<long long>::max();

bool add_to(long long& s, long long v) {
  if (v > 0 ? s > kMost - v : s < -kMost - v) return false;
  s += v;
  return true;
}
bool add_product(long long& s, long long a, long long b) {
  if (a == 0 || b == 0) return true;
  if (a < -kMost || b < -kMost || std::abs(a) > kMost / std::abs(b)) return false;
  return add_to(s, a * b);
}

// One reading of counted_rows(): an equation is a supply row, or else a demand row.
CountedRows count_once(const MipProblem& p, bool equations_supply, const std::function<bool()>& stop) {
  const Index m = p.num_rows(), n = p.num_cols();
  CountedRows r;
  auto stopped = [&] { return r.stopped = stop && stop(); };
  auto fixed = [&p](Index j) { return p.col_lb[j] == p.col_ub[j]; };
  if (stopped()) return r;
  r.work = 2LL * m + n + p.A.nnz();

  // The sign of a row's coefficients, 1 or -1; 0: it has none, 2: it is not read. `shift`: its value at the lower bounds.
  std::vector<signed char> sign(static_cast<size_t>(m), 0);
  std::vector<long long> shift(static_cast<size_t>(m), 0);
  for (Index j = 0; j < n; ++j) {
    const bool read = p.is_int[j] && whole31(p.col_lb[j]);
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const Index i = p.A.index[e];
      const double a = p.A.value[e];
      if (a == 0.0 || sign[i] == 2) continue;
      const signed char s = a > 0 ? 1 : -1;
      const bool ok = read && whole31(a) && (sign[i] == 0 || sign[i] == s) &&
                      add_product(shift[i], static_cast<long long>(std::abs(a)), static_cast<long long>(p.col_lb[j]));
      sign[i] = ok ? s : 2;
    }
  }
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) sign[lr.row] = 2;

  // Supply and demand rows, and their sides: of the row times its sign, less the shift.
  enum Kind : char { Neither, Supply, Demand };
  std::vector<Kind> kind(static_cast<size_t>(m), Neither);
  std::vector<long long> side(static_cast<size_t>(m), 0);
  bool any_supply = false, any_demand = false;
  for (Index i = 0; i < m; ++i) {
    if (sign[i] == 0 || sign[i] == 2) continue;
    const double lo = sign[i] > 0 ? p.row_lb[i] : -p.row_ub[i], hi = sign[i] > 0 ? p.row_ub[i] : -p.row_lb[i];
    long long least = 0, most = 0;
    auto shifted = [&](double v, long long& to) {
      if (!whole31(v)) return false;
      to = static_cast<long long>(v);
      return add_to(to, -shift[i]);
    };
    if ((is_finite(lo) && !shifted(lo, least)) || (is_finite(hi) && !shifted(hi, most))) continue;
    const bool equation = is_finite(lo) && lo == hi, below = is_finite(lo) && least > 0;  // else its lower side says nothing
    if (equation ? equations_supply : is_finite(hi) && !below) {
      kind[i] = Supply, side[i] = most, any_supply = true;
    } else if (equation || (below && !is_finite(hi))) {
      kind[i] = Demand, side[i] = least, any_demand = true;
    }
  }
  if (!any_supply || !any_demand) return r;

  // What the supply rows give to every column. A demand row with a column that gets nothing takes nothing.
  if (stopped()) return r;
  r.work += 2LL * p.A.nnz();
  std::vector<long long> left(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {  // below 2^31 rows with at most 2^31 each: no overflow
      if (kind[p.A.index[e]] == Supply) left[j] += static_cast<long long>(std::abs(p.A.value[e]));
    }
    if (left[j] != 0 || fixed(j)) continue;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      if (kind[p.A.index[e]] == Demand) kind[p.A.index[e]] = Neither;
    }
  }
  // The connected parts: the demand rows of a column, and its supply rows with them.
  std::vector<Index> up(static_cast<size_t>(m));
  for (Index i = 0; i < m; ++i) up[i] = i;
  auto part = [&up](Index i) {
    while (up[i] != i) i = up[i] = up[up[i]];
    return i;
  };
  for (Index j = 0; j < n; ++j) {
    if (fixed(j)) continue;
    Index one = -1;
    for (Index e = p.A.begin(j); e < p.A.end(j) && one < 0; ++e) {
      if (kind[p.A.index[e]] == Demand) one = p.A.index[e];
    }
    if (one < 0) continue;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      if (kind[p.A.index[e]] != Neither) up[part(p.A.index[e])] = part(one);
    }
  }

  // The demand rows one after the other, each as often as its columns have enough left. `open`: of a part, the sides of
  // its supply less those of its demand as often as taken, or kMost where the sum is refused.
  if (stopped()) return r;
  r.work += 2LL * p.A.nnz();
  const SparseMatrix rows = p.A.transpose();
  std::vector<long long> times(static_cast<size_t>(m), 0), open(static_cast<size_t>(m), 0);
  std::vector<char> taken(static_cast<size_t>(m), 0);  // of a part: one of its demand rows took something
  for (Index i = 0; i < m; ++i) {
    if (kind[i] != Demand) continue;
    long long t = kMost;
    for (Index e = rows.begin(i); e < rows.end(i); ++e) {
      if (rows.value[e] == 0.0 || fixed(rows.index[e])) continue;
      t = std::min(t, left[rows.index[e]] / static_cast<long long>(std::abs(rows.value[e])));
    }
    if (t == 0 || t == kMost) continue;  // the latter: all of its columns are fixed
    for (Index e = rows.begin(i); e < rows.end(i); ++e) {
      if (!fixed(rows.index[e])) left[rows.index[e]] -= t * static_cast<long long>(std::abs(rows.value[e]));
    }
    const Index c = part(i);
    times[i] = t, taken[c] = 1;
    if (open[c] != kMost && !add_product(open[c], -t, side[i])) open[c] = kMost;
  }
  for (Index i = 0; i < m; ++i) {
    if (kind[i] != Supply) continue;
    const Index c = part(i);
    if (open[c] != kMost && !add_to(open[c], side[i])) open[c] = kMost;
  }

  // The parts with nothing open.
  r.y.assign(static_cast<size_t>(m), 0);
  for (Index i = 0; i < m; ++i) {
    const Index c = part(i);
    if (!taken[c] || open[c] != 0) continue;
    r.parts += c == i;
    if (kind[i] == Supply) r.y[i] = sign[i], ++r.supply;
    if (kind[i] == Demand && times[i] > 0) r.y[i] = -sign[i] * times[i], ++r.demand;
    r.rows += r.y[i] != 0 && p.row_lb[i] != p.row_ub[i];
  }
  if (r.rows == 0) r.y.clear();
  return r;
}

// The side at which row i is an equation: its own, or for an inequality the one that its multiplier names. False: it is none.
bool equation_side(const MipProblem& p, const std::vector<long long>* y, Index i, double& side) {
  const bool tight = y && (*y)[i] != 0;
  if (p.row_lb[i] != p.row_ub[i] && !tight) return false;
  side = tight && (*y)[i] > 0 ? p.row_ub[i] : p.row_lb[i];
  return true;
}

}  // namespace

CountedRows counted_rows(const MipProblem& p, const std::function<bool()>& stop) {
  const Index m = p.num_rows();
  CountedRows r = count_once(p, false, stop);
  if (r.stopped) return r;
  CountedRows s = count_once(p, true, stop);
  s.work += r.work + m;
  if (s.stopped || r.rows == 0) return s;
  r.work = s.work;
  if (s.rows == 0) return r;
  // An inequality has the same sign in both, so none of them gets lost in the sum. An equation's multipliers may cancel.
  bool fit = true;
  for (Index i = 0; i < m && fit; ++i) fit = add_to(s.y[i], r.y[i]);
  if (!fit) return r;  // the first reading's are a proof by themselves
  if (r.rows >= s.rows) s.parts = r.parts, s.supply = r.supply, s.demand = r.demand;
  s.rows = 0;
  for (Index i = 0; i < m; ++i) s.rows += s.y[i] != 0 && p.row_lb[i] != p.row_ub[i];
  return s;
}

// The proof is in the header, "Why counting proves equality".
bool counted_rows_hold(const MipProblem& p, const std::vector<long long>& y) {
  const Index m = p.num_rows(), n = p.num_cols();
  if (static_cast<Index>(y.size()) != m) return false;
  // At every point least <= g x <= most: the sum of y times the sides that y names, and the least value of the form
  // g x = sum of y (a x) over the columns' bounds.
  long long most = 0, least = 0;
  for (Index i = 0; i < m; ++i) {
    if (y[i] == 0) continue;
    const double side = y[i] > 0 ? p.row_ub[i] : p.row_lb[i];
    if (!whole31(side) || !add_product(most, y[i], static_cast<long long>(side))) return false;
  }
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) {
    if (y[lr.row] != 0) return false;  // it has products besides the matrix
  }
  for (Index j = 0; j < n; ++j) {
    long long g = 0;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const long long yi = y[p.A.index[e]];
      if (yi == 0) continue;
      if (!whole31(p.A.value[e]) || !add_product(g, yi, static_cast<long long>(p.A.value[e]))) return false;
    }
    if (g == 0) continue;
    const double bound = g > 0 ? p.col_lb[j] : p.col_ub[j];
    if (!whole31(bound) || !add_product(least, g, static_cast<long long>(bound))) return false;
  }
  return least == most;  // least > most: p has no point at all, which an LP sees too; not claimed here
}

long long parity_infeas_runs() { return g_runs.load(std::memory_order_relaxed); }

bool parity_contradiction(const MipProblem& p, const std::vector<Index>& rows, const std::vector<long long>* y) {
  if (y && !counted_rows_hold(p, *y)) return false;
  std::vector<char> in(static_cast<size_t>(p.num_rows()), 0);
  bool side = false;
  for (Index i : rows) {
    double b = 0.0;
    if (i < 0 || i >= p.num_rows() || in[i] || !equation_side(p, y, i, b) || !whole(b)) return false;
    in[i] = 1;
    side = side != odd(b);
  }
  if (!side) return false;
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) {
    if (in[lr.row]) return false;  // it has products besides the matrix
  }
  for (Index j = 0; j < p.num_cols(); ++j) {
    bool sum = false;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      if (!in[p.A.index[e]]) continue;
      if (!p.is_int[j] || !whole(p.A.value[e])) return false;
      sum = sum != odd(p.A.value[e]);
    }
    if (sum) return false;
  }
  return true;
}

ParityInfeasResult parity_infeas(const MipProblem& p, const ParityInfeasOptions& opt) {
  using Outcome = ParityInfeasResult::Outcome;
  ParityInfeasResult r;
  const Index m = p.num_rows(), n = p.num_cols();
  auto end = [&](Outcome o) {
    r.outcome = o;
    return r;
  };
  auto stopped = [&] { return opt.stop && opt.stop(); };
  g_runs.fetch_add(1, std::memory_order_relaxed);
  if (stopped()) return end(Outcome::Stopped);

  r.work = m;
  const std::vector<long long>* y = nullptr;  // the multipliers that make equations of inequalities
  if (opt.counted) {
    r.counted = counted_rows(p, opt.stop);
    r.work += r.counted.work;
    if (r.counted.stopped || stopped()) return end(Outcome::Stopped);
    if (r.counted.rows > 0) y = &r.counted.y;
  }

  // The equations with whole sides.
  Classes rows(m);
  for (Index i = 0; i < m; ++i) {
    double b = 0.0;
    if (!equation_side(p, y, i, b) || !whole(b)) {
      rows.join(rows.out(), i);
      continue;
    }
    ++r.equations;
    if (odd(b)) rows.set_odd(i);
  }
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) {
    if (rows.of(lr.row) != rows.out()) rows.join(rows.out(), lr.row);
  }
  if (rows.odd_left() == 0) return end(Outcome::NoOdd);

  // Every column once. A continuous column or a coefficient that is not a whole number takes the row out. Of an integer
  // column's odd rows an even number is in a contradiction: a single one is not, two are in it together or not at all.
  OddClasses at(m);
  Held held;
  auto settle = [&](Held* to) {
    const std::vector<Index>& c = at.take(rows);
    if (c.size() == 1) rows.join(rows.out(), c[0]);
    if (c.size() == 2) rows.join(c[0], c[1]);
    if (c.size() <= 2) return !c.empty();
    to->cls.insert(to->cls.end(), c.begin(), c.end());
    to->start.push_back(static_cast<Index>(to->cls.size()));
    return false;
  };
  for (Index j = 0; j < n; ++j) {
    if (rows.odd_left() == 0) return end(Outcome::None);
    r.work += 1 + p.A.end(j) - p.A.begin(j);
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const Index c = rows.of(p.A.index[e]);
      if (c == rows.out()) continue;
      if (!p.is_int[j] || !whole(p.A.value[e])) {
        rows.join(rows.out(), c);
      } else if (odd(p.A.value[e])) {
        at.flip(c);
        r.work += 2;
      }
    }
    settle(&held);
  }
  const long long limit = r.work + opt.max_work;

  // The columns left, against the classes as they are by now, from the last to the first and back, while that helps.
  for (bool more = true; more && held.size() > 0;) {
    if (stopped()) return end(Outcome::Stopped);
    if (r.work > limit) return end(Outcome::Budget);
    more = false;
    Held next;
    for (Index k = held.size(); k-- > 0;) {
      if (rows.odd_left() == 0) return end(Outcome::None);
      r.work += 2 + 3LL * (held.start[k + 1] - held.start[k]);
      for (Index e = held.start[k]; e < held.start[k + 1]; ++e) {
        const Index c = rows.of(held.cls[e]);
        if (c != rows.out()) at.flip(c);
      }
      if (settle(&next)) more = true;
    }
    held = std::move(next);
    ++r.passes;
  }
  if (rows.odd_left() == 0) return end(Outcome::None);

  // The rest is a system over GF(2): an unknown for each class, "in the contradiction", an equation for each column left,
  // and the sides of the classes in it are to add up to an odd number. A class without a column is a contradiction.
  std::vector<Index> place(static_cast<size_t>(m), -1), cls;
  for (Index c : held.cls) place[c] = 0;
  Index single = -1;
  for (Index i = 0; i < m; ++i) {
    if (place[i] == 0) {
      place[i] = static_cast<Index>(cls.size());
      cls.push_back(i);
    } else if (single < 0 && rows.is_class(i) && rows.odd_side(i)) {
      single = i;
    }
  }
  r.work += 2LL * m + 2LL * static_cast<long long>(held.cls.size());
  std::vector<char> in(static_cast<size_t>(m) + 1, 0);
  if (single >= 0) {
    in[single] = 1;
  } else {
    const size_t k = cls.size(), words = (k + 63) / 64;
    r.classes = static_cast<Index>(k);
    // Not begun where a full elimination does not fit.
    const long long full = static_cast<long long>(std::min(k, static_cast<size_t>(held.size())));
    if (r.work + full * full / 4 * static_cast<long long>(words + 2) > limit) return end(Outcome::Budget);
    // The equations so far, reduced: at most one for each column and for each class, `words` words each.
    std::vector<std::uint64_t> echelon, v(words);
    std::vector<Index> at_row(k, -1);  // of an unknown: the equation that begins with it, if any
    size_t rank = 0;
    auto first = [&](size_t w) {
      while (w < words && v[w] == 0) ++w;
      return w;
    };
    auto reduce = [&](size_t q) {
      const std::uint64_t* row = echelon.data() + static_cast<size_t>(at_row[q]) * words;
      for (size_t w = q / 64; w < words; ++w) v[w] ^= row[w];
      r.work += 2 + static_cast<long long>(words - q / 64);
    };
    for (Index h = 0; h < held.size() && rank < k; ++h) {
      if (r.work > limit) return end(Outcome::Budget);
      if (stopped()) return end(Outcome::Stopped);
      std::fill(v.begin(), v.end(), 0);
      for (Index e = held.start[h]; e < held.start[h + 1]; ++e) {
        const size_t q = static_cast<size_t>(place[held.cls[e]]);
        v[q / 64] |= std::uint64_t{1} << (q % 64);
      }
      r.work += static_cast<long long>(words) + held.start[h + 1] - held.start[h];
      for (size_t w = first(0); w < words; w = first(w)) {
        const size_t q = 64 * w + static_cast<size_t>(std::countr_zero(v[w]));
        if (at_row[q] < 0) {
          at_row[q] = static_cast<Index>(rank++);
          echelon.insert(echelon.end(), v.begin(), v.end());
          break;
        }
        reduce(q);
      }
    }
    // The sides less the equations: what is left has an unknown that no equation begins with, or the sides are a sum of
    // equations and even wherever these hold.
    std::fill(v.begin(), v.end(), 0);
    for (size_t q = 0; q < k; ++q) {
      if (rows.odd_side(cls[q])) v[q / 64] |= std::uint64_t{1} << (q % 64);
    }
    size_t free = k;
    for (size_t w = first(0); w < words && free == k; w = first(w)) {
      const size_t q = 64 * w + static_cast<size_t>(std::countr_zero(v[w]));
      if (at_row[q] >= 0) reduce(q); else free = q;
    }
    if (free == k) return end(Outcome::None);
    // That unknown is 1, the others that no equation begins with are 0, the rest follow from the last to the first.
    std::fill(v.begin(), v.end(), 0);
    v[free / 64] |= std::uint64_t{1} << (free % 64);
    for (size_t q = free; q-- > 0;) {
      if (at_row[q] < 0) continue;
      const std::uint64_t* row = echelon.data() + static_cast<size_t>(at_row[q]) * words;
      int ones = 0;
      for (size_t w = q / 64; w < words; ++w) ones += std::popcount(v[w] & row[w]);
      if (ones & 1) v[q / 64] |= std::uint64_t{1} << (q % 64);
      r.work += 2 + static_cast<long long>(words - q / 64);
    }
    for (size_t q = 0; q < k; ++q) in[cls[q]] = (v[q / 64] >> (q % 64)) & 1;
  }
  for (Index i = 0; i < m; ++i) {
    if (in[rows.of(i)]) r.rows.push_back(i);
  }
  r.work += 2LL * m + n + p.A.nnz();
  if (parity_contradiction(p, r.rows, y)) return end(Outcome::Found);
  r.rows.clear();
  return end(Outcome::Refused);
}

const char* parity_infeas_name(ParityInfeasResult::Outcome o) {
  using Outcome = ParityInfeasResult::Outcome;
  switch (o) {
    case Outcome::NoOdd: return "no equation with an odd side";
    case Outcome::None: return "no contradiction";
    case Outcome::Found: return "infeasible";
    case Outcome::Budget: return "over the work limit";
    case Outcome::Stopped: return "stopped";
    case Outcome::Refused: return "refused by its check";
  }
  return "?";
}

}  // namespace milp
