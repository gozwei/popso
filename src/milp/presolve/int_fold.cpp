#include "milp/presolve/int_fold.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

int fold_int_mode() {
  const char* v = std::getenv("MILP_FOLD_INT");
  return v && *v ? std::clamp(std::atoi(v), 0, 2) : 1;  // on by default since T-0993
}

int fold_discard_debug() {
  const char* v = std::getenv("MILP_DEBUG_FOLD_DISCARD");
  return v ? std::clamp(std::atoi(v), 0, 2) : 0;
}

namespace {
std::atomic<long long> g_folds{0}, g_splits{0}, g_failures{0}, g_again{0}, g_open_restarts{0};
}  // namespace

IntFoldCounts int_fold_counts() {
  return {g_folds.load(), g_splits.load(), g_failures.load(), g_again.load(), g_open_restarts.load()};
}
void count_fold_again() { g_again.fetch_add(1); }
void count_fold_open_restart() { g_open_restarts.fetch_add(1); }

namespace {

// Integers of rows and bounds up to this size; larger ones count as not integral.
constexpr double kMaxInteger = 1e9;
// The rounding that a folded row of inexact means may carry (IntFold::make); an open bound counts as kOpenBound.
constexpr double kMaxRounding = 1e-9;
constexpr double kOpenBound = 1e6;

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

uint64_t bits(double v) {
  if (v == 0.0) v = 0.0;  // -0.0
  uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  return b;
}

// Residues modulo the prime 2^61 - 1. A double is m 2^e with an integer m < 2^53, and 2^61 = 1 there: 2^e is a rotation by
// e mod 61 places. So the residue of a sum of doubles is the sum of their residues, without any rounding.
constexpr uint64_t kPrime = (1ULL << 61) - 1;

uint64_t residue(double v) {
  const uint64_t b = bits(v);
  uint64_t m = b & ((1ULL << 52) - 1);
  const int e = static_cast<int>((b >> 52) & 0x7ff);
  if (e != 0) m |= 1ULL << 52;
  if (m == 0) return 0;
  const int s = (std::max(e, 1) - 1075 + 61 * 20) % 61;
  uint64_t r = ((m << s) & kPrime) | (m >> (61 - s));
  if (r == kPrime) r = 0;
  return (b >> 63) != 0 && r != 0 ? kPrime - r : r;
}

void add_residue(uint64_t& sum, uint64_t r) {
  sum += r;
  if (sum >= kPrime) sum -= kPrime;
}

bool integral(double v) { return std::abs(v) <= kMaxInteger && v == std::floor(v); }

// q's rows at their integral scale (int_fold.hpp).
struct Rows {
  SparseMatrix R, A;            // CSR and CSC, scaled
  std::vector<double> lb, ub;   // of the scaled rows
  std::vector<double> unit;     // what each row was divided by
  std::vector<char> whole;      // coefficients and sides are integers
  std::vector<char> pure;       // whole, integer columns only
  std::vector<char> frac;       // not to be split by: not whole, or its continuous columns are no network

  // The largest k with k unit <= side + tol.
  static double floor_side(double side, double unit, double tol) {
    double k = std::floor(side / unit) + 2.0;
    while (std::fma(k, unit, -side) > tol) k -= 1.0;
    return k;
  }
  // The integer side of a row of integers: false if the rows' tolerance could let one more integer pass.
  static bool round_side(double side, double unit, bool lower, double& out) {
    const double s = lower ? -side : side;
    const double tight = 1e-9 + 4.0 * std::numeric_limits<double>::epsilon() * std::abs(side);
    const double k = floor_side(s, unit, tight);
    if (k != floor_side(s, unit, 2e-6 + tight)) return false;
    out = lower ? -k : k;
    return std::abs(k) <= kMaxInteger;
  }

  // stop: asked with `work` and what is walked here, which is not added to it; the rows are not to be used if it stops.
  Rows(const MipProblem& q, StepStop& stop, long long work)
      : R(q.A.transpose()), lb(q.row_lb), ub(q.row_ub), unit(q.row_lb.size(), 1.0), whole(q.row_lb.size(), 0),
        pure(q.row_lb.size(), 0) {
    const Index m = q.num_rows();
    work += 5LL * q.A.nnz();
    for (Index i = 0; i < m; ++i) {
      work += 10LL * (R.end(i) - R.begin(i));
      if (stop(work)) return;
      double least = kInf;
      bool ints = true, scaled = true, plain = true;
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        if (R.value[k] != 0.0) least = std::min(least, std::abs(R.value[k]));
        ints = ints && q.is_int[R.index[k]];
      }
      if (!is_finite(least)) least = 1.0;  // an empty row
      for (Index k = R.begin(i); k < R.end(i) && (scaled || plain); ++k) {
        const double c = std::round(R.value[k] / least);
        scaled = scaled && std::abs(c) <= kMaxInteger && std::fma(c, least, -R.value[k]) == 0.0;
        plain = plain && integral(R.value[k]);
      }
      if (!scaled && !plain) continue;
      const double d = scaled ? least : 1.0;
      double lo = q.row_lb[i], hi = q.row_ub[i];
      bool ok = true;
      for (const bool lower : {true, false}) {
        double& side = lower ? lo : hi;
        if (!is_finite(side)) continue;
        if (ints) {
          ok = ok && round_side(side, d, lower, side);
        } else {
          const double k = std::round(side / d);
          ok = ok && std::abs(k) <= kMaxInteger && std::abs(std::fma(k, d, -side)) <= 1e-9;
          side = k;
        }
      }
      if (!ok) continue;
      whole[i] = 1, pure[i] = ints, unit[i] = d, lb[i] = lo, ub[i] = hi;
      if (d != 1.0) {
        for (Index k = R.begin(i); k < R.end(i); ++k) R.value[k] = std::round(R.value[k] / d);
      }
    }
    A = R.transpose();
    frac.resize(whole.size());
    for (size_t i = 0; i < whole.size(); ++i) frac[i] = !whole[i];
  }
};

// Colour refinement by coefficient sums: columns 0..n-1, rows n..n+m-1.
class Refiner {
 public:
  std::vector<Index> color;  // of each node
  Index num_colors = 0;

  // stop_cols: gives up with this many classes of columns or more; work_stop: with `work` at this; stop: when it says so.
  Refiner(const SparseMatrix& A, const SparseMatrix& R, Index stop_cols, long long work_stop, StepStop& stop, long long& work)
      : A_(A), R_(R), n_(A.num_major), N_(A.num_major + A.num_minor), stop_cols_(stop_cols), work_stop_(work_stop),
        stop_(stop), work_(work) {}

  // The coarsest equitable partition within the one given by the nodes' keys (no key on both sides). False: given up.
  bool run(const std::vector<uint64_t>& start) {
    std::unordered_map<uint64_t, Index> ids;
    color.assign(static_cast<size_t>(N_), 0);
    num_colors = 0;
    Index col_classes = 0;
    for (Index v = 0; v < N_; ++v) {
      const auto [it, fresh] = ids.try_emplace(start[v], num_colors);
      if (fresh) ++num_colors, col_classes += v < n_;
      color[v] = it->second;
    }
    work_ += 10LL * N_;
    if (col_classes >= stop_cols_) return false;
    // Each class is a range of `elems`; a queue of classes to split by, without the largest part of a class that was
    // split when the class itself is not in it (Hopcroft): what a node has in it follows from the others.
    std::vector<Index> elems(static_cast<size_t>(N_)), pos(static_cast<size_t>(N_));
    std::vector<Index> beg(static_cast<size_t>(num_colors) + 1, 0), size(static_cast<size_t>(num_colors));
    for (Index v = 0; v < N_; ++v) ++beg[static_cast<size_t>(color[v]) + 1];
    for (Index c = 0; c < num_colors; ++c) beg[static_cast<size_t>(c) + 1] += beg[c];
    {
      std::vector<Index> at(beg.begin(), beg.end() - 1);
      for (Index v = 0; v < N_; ++v) pos[v] = at[color[v]]++, elems[pos[v]] = v;
    }
    for (Index c = 0; c < num_colors; ++c) size[c] = beg[static_cast<size_t>(c) + 1] - beg[c];
    beg.pop_back();
    std::vector<Index> queue;
    std::vector<char> queued(static_cast<size_t>(num_colors), 1);
    for (Index c = num_colors; c-- > 0;) queue.push_back(c);
    std::vector<uint64_t> sum(static_cast<size_t>(N_), 0);
    std::vector<char> mark(static_cast<size_t>(N_), 0);
    std::vector<Index> hit, members;
    struct Item {
      Index c;
      uint64_t sum;
      Index v;
      bool operator<(const Item& o) const { return c != o.c ? c < o.c : sum != o.sum ? sum < o.sum : v < o.v; }
    };
    std::vector<Item> order;
    struct Part {
      Index beg, size;
    };
    std::vector<Part> parts;
    while (!queue.empty()) {
      const Index by = queue.back();
      queue.pop_back();
      queued[by] = 0;
      members.assign(elems.begin() + beg[by], elems.begin() + beg[by] + size[by]);
      hit.clear();
      long long entries = 0;
      for (const Index u : members) {
        const SparseMatrix& M = u < n_ ? A_ : R_;
        const Index uu = u < n_ ? u : u - n_, off = u < n_ ? n_ : 0;
        for (Index k = M.begin(uu); k < M.end(uu); ++k) {
          const Index v = off + M.index[k];
          if (!mark[v]) mark[v] = 1, hit.push_back(v);
          add_residue(sum[v], residue(M.value[k]));
        }
        entries += M.end(uu) - M.begin(uu);
      }
      order.clear();
      for (const Index v : hit) {
        if (sum[v] != 0) order.push_back({color[v], sum[v], v});  // a sum of zero: with the nodes not touched
        sum[v] = 0, mark[v] = 0;
      }
      work_ += 10 + 4 * entries + 2 * static_cast<long long>(members.size() + hit.size());
      if (work_ >= work_stop_ || stop_(work_)) return false;
      std::sort(order.begin(), order.end());
      work_ += 10 * static_cast<long long>(order.size());
      for (size_t a = 0; a < order.size();) {
        const Index c = order[a].c;
        size_t e = a;
        while (e < order.size() && order[e].c == c) ++e;
        const Index touched = static_cast<Index>(e - a), rest = size[c] - touched;
        if (rest != 0 || order[a].sum != order[e - 1].sum) {
          const Index base = beg[c];
          parts.clear();
          for (size_t t = a; t < e; ++t) {
            const Index v = order[t].v, to = base + static_cast<Index>(t - a), w = elems[to];
            elems[pos[v]] = w, pos[w] = pos[v];
            elems[to] = v, pos[v] = to;
            if (t == a || order[t].sum != order[t - 1].sum) parts.push_back({to, 0});
            ++parts.back().size;
          }
          if (rest > 0) parts.push_back({base + touched, rest});
          size_t big = 0;
          for (size_t p = 1; p < parts.size(); ++p) {
            if (parts[p].size > parts[big].size) big = p;
          }
          if (elems[base] < n_) col_classes += static_cast<Index>(parts.size()) - 1;
          const bool was_queued = queued[c] != 0;
          for (size_t p = 0; p < parts.size(); ++p) {
            Index id = c;
            if (p != big) {
              id = num_colors++;
              beg.push_back(parts[p].beg), size.push_back(parts[p].size), queued.push_back(0);
              for (Index t = parts[p].beg; t < parts[p].beg + parts[p].size; ++t) color[elems[t]] = id;
              work_ += parts[p].size;
            } else {
              beg[c] = parts[p].beg, size[c] = parts[p].size;
            }
            if ((p != big || was_queued) && !queued[id]) queued[id] = 1, queue.push_back(id);
          }
          if (col_classes >= stop_cols_) return false;
        }
        a = e;
      }
    }
    return true;
  }

 private:
  const SparseMatrix &A_, &R_;
  Index n_, N_, stop_cols_;
  long long work_stop_;
  StepStop& stop_;
  long long& work_;
};

// The classes of one side, numbered by their first members.
struct Classes {
  std::vector<Index> of;           // per node of this side
  std::vector<Index> beg{0}, mem;  // members, ascending
  Index count() const { return static_cast<Index>(beg.size()) - 1; }
  Index size(Index c) const { return beg[static_cast<size_t>(c) + 1] - beg[c]; }
  Index first(Index c) const { return mem[beg[c]]; }

  Classes() = default;
  Classes(const Refiner& f, Index from, Index to) : of(static_cast<size_t>(to - from)) {
    std::vector<Index> id(static_cast<size_t>(f.num_colors), -1);
    Index nc = 0;
    for (Index v = from; v < to; ++v) {
      Index& k = id[f.color[v]];
      if (k < 0) k = nc++;
      of[v - from] = k;
    }
    beg.assign(static_cast<size_t>(nc) + 1, 0);
    for (const Index c : of) ++beg[static_cast<size_t>(c) + 1];
    for (Index c = 0; c < nc; ++c) beg[static_cast<size_t>(c) + 1] += beg[c];
    mem.resize(of.size());
    std::vector<Index> at(beg.begin(), beg.end() - 1);
    for (Index v = 0; v < to - from; ++v) mem[at[of[v]]++] = v;
  }
};

// Whether the partition is equitable: the sums of every member of a class of M's major vectors over the classes of the
// other side are its first member's, by their residues and, against residues that agree by chance, in doubles. Not shown
// (false) where `stop` ends it.
bool sums_agree(const SparseMatrix& M, const Classes& mine, const Classes& other, StepStop& stop, long long& work) {
  struct Sum {
    uint64_t r = 0;
    double s = 0.0, mag = 0.0;
  };
  std::vector<Sum> ref(static_cast<size_t>(other.count())), acc(ref);
  std::vector<Index> ref_hit, hit;
  auto gather = [&](Index v, std::vector<Sum>& to, std::vector<Index>& list) {
    list.clear();
    for (Index k = M.begin(v); k < M.end(v); ++k) {
      const Index c = other.of[M.index[k]];
      if (to[c].mag == 0.0) list.push_back(c);
      add_residue(to[c].r, residue(M.value[k]));
      to[c].s += M.value[k], to[c].mag += std::abs(M.value[k]);
    }
    work += 4LL * (M.end(v) - M.begin(v));
  };
  auto same = [](const Sum& a, const Sum& b) {
    return a.r == b.r && std::abs(a.s - b.s) <= 1e-12 * std::max({1.0, a.mag, b.mag});
  };
  bool ok = true;
  for (Index c = 0; c < mine.count() && ok; ++c) {
    if (mine.size(c) < 2) continue;
    gather(mine.first(c), ref, ref_hit);
    for (Index t = mine.beg[c] + 1; t < mine.beg[static_cast<size_t>(c) + 1] && ok; ++t) {
      if (stop(work)) return false;
      gather(mine.mem[t], acc, hit);
      for (const Index o : hit) ok = ok && same(acc[o], ref[o]);
      for (const Index o : ref_hit) ok = ok && same(acc[o], ref[o]);
      for (const Index o : hit) acc[o] = Sum();
    }
    for (const Index o : ref_hit) ref[o] = Sum();
  }
  return ok;
}

// The entries under the accepted columns, whose components must each pass by columns or by rows (int_fold.hpp). A union-find
// over rows (class sums among them) and columns, which an entry links. Two tests, so two bits everywhere: bit 1 (kColumns)
// for the test by columns, bit 2 (kRows) for that by rows. A sign is given to each row and column: an entry's is the
// product of its row's and its column's, but for the second entry of a column (of a row in the test by rows), where it is
// the opposite. If such signs exist, then with the rows (the columns) negated by theirs, the two entries of a column (a
// row) are +1 and -1; a link's bits say whether its two ends have different signs. A component's bits say which tests it
// has failed: by a third entry, or by a cycle whose signs do not close. A group of columns goes in whole or not at all.
class Network {
 public:
  using Entry = std::pair<Index, double>;  // row, +-1
  static constexpr unsigned char kColumns = 1, kRows = 2;
  Network(Index rows, Index cols)
      : rows_(rows), up_(static_cast<size_t>(rows) + static_cast<size_t>(cols)), size_(up_.size(), 1), turn_(up_.size(), 0),
        failed_(up_.size(), 0), entries_(static_cast<size_t>(rows), 0) {
    std::iota(up_.begin(), up_.end(), 0);
  }
  // Column j of a group, with all of its entries: false if it does not fit.
  bool add(Index j, const std::vector<Entry>& e) {
    for (size_t t = 0; t < e.size(); ++t) {
      const auto& [r, v] = e[t];
      if (std::abs(v) != 1.0) return false;
      const Index before = entries_[r]++;
      counted_.push_back(r);
      unsigned char turn = v < 0.0 ? kColumns | kRows : 0, fails = 0;
      if (t == 1) turn ^= kColumns;
      if (before == 1) turn ^= kRows;
      if (t >= 2) fails |= kColumns;
      if (before >= 2) fails |= kRows;
      auto [a, p] = find(r);
      auto [b, s] = find(rows_ + j);
      turn = static_cast<unsigned char>(turn ^ p ^ s);
      if (a == b) {
        fails |= turn;
        trail_.push_back({-1, a, failed_[a]});
      } else {
        if (size_[a] < size_[b]) std::swap(a, b);
        trail_.push_back({b, a, failed_[a]});
        up_[b] = a, turn_[b] = turn, size_[a] += size_[b];
        fails |= failed_[b];
      }
      failed_[a] |= fails;
      if (failed_[a] == (kColumns | kRows)) return false;
    }
    return true;
  }
  void accept() { trail_.clear(), counted_.clear(); }
  void undo() {
    for (; !trail_.empty(); trail_.pop_back()) {
      const Change& c = trail_.back();
      failed_[c.root] = c.failed;
      if (c.child < 0) continue;
      size_[c.root] -= size_[c.child];
      up_[c.child] = c.child, turn_[c.child] = 0;
    }
    for (const Index r : counted_) --entries_[r];
    counted_.clear();
  }
  // The tests that column j's component has failed.
  unsigned char failed(Index j) const { return failed_[find(rows_ + j).first]; }

 private:
  struct Change {
    Index child, root;  // child: linked to the root, -1 if none was
    unsigned char failed;  // the root's before
  };
  std::pair<Index, unsigned char> find(Index r) const {  // the root, and where its sign differs from r's
    unsigned char p = 0;
    while (up_[r] != r) p ^= turn_[r], r = up_[r];
    return {r, p};
  }
  Index rows_;
  std::vector<Index> up_, size_;
  std::vector<unsigned char> turn_, failed_;
  std::vector<Index> entries_;  // of each row
  std::vector<Change> trail_;   // since accept()
  std::vector<Index> counted_;  // the rows whose entries were counted since
};

bool integral_bounds(const MipProblem& q, Index j) {
  return (!is_finite(q.col_lb[j]) || integral(q.col_lb[j])) && (!is_finite(q.col_ub[j]) || integral(q.col_ub[j]));
}

// The continuous columns, a component of them (joined by rows) at a time: where they are no part of the network, the rows
// they touch are not integral. passed: the columns that are. Not to be used if `stop` ends it.
void add_continuous(const MipProblem& q, Rows& rows, Network& net, std::vector<Index>& passed, StepStop& stop, long long& work) {
  std::vector<char> row_seen(static_cast<size_t>(q.num_rows()), 0), col_seen(static_cast<size_t>(q.num_cols()), 0);
  std::vector<Index> cols, touched;
  std::vector<Network::Entry> e;
  for (Index j0 = 0; j0 < q.num_cols(); ++j0) {
    if (q.is_int[j0] || col_seen[j0]) continue;
    cols.assign(1, j0), touched.clear();
    col_seen[j0] = 1;
    bool ok = true;
    for (size_t h = 0; h < cols.size(); ++h) {
      if (stop(work)) return;
      const Index j = cols[h];
      ok = ok && integral_bounds(q, j);
      for (Index k = rows.A.begin(j); k < rows.A.end(j); ++k) {
        const Index i = rows.A.index[k];
        if (row_seen[i]) continue;
        row_seen[i] = 1, touched.push_back(i);
        ok = ok && !rows.frac[i];
        for (Index t = rows.R.begin(i); t < rows.R.end(i); ++t) {
          const Index c = rows.R.index[t];
          if (!q.is_int[c] && !col_seen[c]) col_seen[c] = 1, cols.push_back(c);
        }
        work += 2LL * (rows.R.end(i) - rows.R.begin(i));
      }
      work += 2LL * (rows.A.end(j) - rows.A.begin(j));
    }
    for (size_t h = 0; h < cols.size() && ok; ++h) {
      if (stop(work)) return;
      e.clear();
      for (Index k = rows.A.begin(cols[h]); k < rows.A.end(cols[h]); ++k) e.push_back({rows.A.index[k], rows.A.value[k]});
      ok = net.add(cols[h], e);
      work += 10LL * static_cast<long long>(e.size());
    }
    if (ok) {
      net.accept();
      passed.insert(passed.end(), cols.begin(), cols.end());
    } else {
      net.undo();
      for (const Index i : touched) rows.frac[i] = 1;
    }
  }
}

// The matrix that must be totally unimodular (int_fold.hpp): the columns of the classes to test without the entries that
// their sums take, with the rows of those sums, and the continuous columns that passed. reduce() leaves out rows and columns
// that make no difference to that.
class Remainder {
 public:
  // rows: with those of the class sums. stop: ends reduce(), as its work limit does.
  Remainder(const Rows& r, Index rows, Index cols, StepStop& stop, long long& work)
      : r_(r), stop_(stop), work_(work), rows_(rows), begin_(static_cast<size_t>(cols), 0), end_(static_cast<size_t>(cols), 0),
        gone_(static_cast<size_t>(rows) + static_cast<size_t>(cols), 0), seen_(r.frac.size(), 0), value_(r.frac.size(), 0.0) {}

  // The class js, with sum_row for its sum; *held: whether some row takes it by its sum. False, and nothing is added, if an
  // entry that is left is no +-1 in an integral row.
  bool add_class(const Index* js, Index size, Index sum_row, bool* held) {
    const SparseMatrix& A = r_.A;
    // seen_[i] = t + 1: the first t + 1 columns have the same coefficient in row i. Only rows of the first column count.
    Index done = 1, same = A.end(js[0]) - A.begin(js[0]);
    work_ += 2LL * same + 10;
    for (Index k = A.begin(js[0]); k < A.end(js[0]); ++k) seen_[A.index[k]] = 1, value_[A.index[k]] = A.value[k];
    for (; done < size && same > 0; ++done) {
      same = 0;
      for (Index k = A.begin(js[done]); k < A.end(js[done]); ++k) {
        const Index i = A.index[k];
        if (seen_[i] == done && value_[i] == A.value[k]) ++seen_[i], ++same;
      }
      work_ += 2LL * (A.end(js[done]) - A.begin(js[done]));
    }
    *held = same > 0;
    const size_t before = index_.size();
    bool ok = true;
    for (Index t = 0; t < size && ok; ++t) {
      begin_[js[t]] = index_.size();
      for (Index k = A.begin(js[t]); k < A.end(js[t]) && ok; ++k) {
        const Index i = A.index[k];
        if (seen_[i] == size && value_[i] == A.value[k]) continue;
        ok = !r_.frac[i] && std::abs(A.value[k]) == 1.0;
        put(i, A.value[k] < 0.0);
      }
      if (*held) put(sum_row, false);
      end_[js[t]] = index_.size();
      work_ += 4LL * (A.end(js[t]) - A.begin(js[t])) + 10;
    }
    if (!ok) {
      index_.resize(before), minus_.resize(before);
      for (Index t = 0; t < size; ++t) begin_[js[t]] = end_[js[t]] = 0;
    }
    for (Index k = A.begin(js[0]); k < A.end(js[0]); ++k) seen_[A.index[k]] = 0;
    return ok;
  }
  // A column as it is, with entries +-1.
  void add_column(Index j) {
    begin_[j] = index_.size();
    for (Index k = r_.A.begin(j); k < r_.A.end(j); ++k) put(r_.A.index[k], r_.A.value[k] < 0.0);
    end_[j] = index_.size();
    work_ += 4LL * (r_.A.end(j) - r_.A.begin(j));
  }

  // Leaves out rows and columns with at most one entry, and rows equal to another one but for the sign, until there are no
  // more, or the work stops it.
  void reduce(long long work_stop) {
    const size_t rows = static_cast<size_t>(rows_), nnz = index_.size();
    std::vector<size_t> start(rows + 1, 0);  // the rows' entries, by column
    for (const Index i : index_) ++start[static_cast<size_t>(i) + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<Index> col(nnz), left(gone_.size(), 0);
    std::vector<char> minus(nnz);
    {
      std::vector<size_t> at(start.begin(), start.end() - 1);
      for (size_t j = 0; j < begin_.size(); ++j) {
        for (size_t k = begin_[j]; k < end_[j]; ++k) {
          size_t& to = at[static_cast<size_t>(index_[k])];
          col[to] = static_cast<Index>(j), minus[to] = minus_[k], ++to;
        }
        left[rows + j] = static_cast<Index>(end_[j] - begin_[j]);
      }
    }
    std::vector<Index> few;  // rows, and columns behind them, with at most one entry
    for (size_t i = 0; i < rows; ++i) left[i] = static_cast<Index>(start[i + 1] - start[i]);
    for (size_t a = 0; a < left.size(); ++a) {
      if (left[a] == 1) few.push_back(static_cast<Index>(a));
    }
    work_ += 12LL * static_cast<long long>(nnz) + 4LL * static_cast<long long>(left.size());
    const auto drop = [&](Index a) {
      gone_[a] = 1;
      const bool row = a < rows_;
      const size_t b = row ? start[a] : begin_[a - rows_], e = row ? start[static_cast<size_t>(a) + 1] : end_[a - rows_];
      for (size_t k = b; k < e; ++k) {
        const Index other = row ? rows_ + col[k] : index_[k];
        if (!gone_[other] && --left[other] == 1) few.push_back(other);
      }
      work_ += 4LL * static_cast<long long>(e - b);
    };
    // The next entry of a row from k on that is left.
    const auto next = [&](Index i, size_t k) {
      const size_t e = start[static_cast<size_t>(i) + 1];
      while (k < e && gone_[rows_ + col[k]]) ++k;
      return k;
    };
    const auto parallel = [&](Index a, Index b) {
      size_t k = next(a, start[a]), l = next(b, start[b]);
      const size_t ka = k, lb = l, ea = start[static_cast<size_t>(a) + 1], eb = start[static_cast<size_t>(b) + 1];
      for (; k < ea && l < eb; k = next(a, k + 1), l = next(b, l + 1)) {
        if (col[k] != col[l] || (minus[k] ^ minus[ka]) != (minus[l] ^ minus[lb])) return false;
      }
      return k >= ea && l >= eb;
    };
    std::vector<std::pair<uint64_t, Index>> alike;
    for (bool more = true; more;) {
      while (!few.empty()) {
        const Index a = few.back();
        few.pop_back();
        if (stop_(work_)) return;
        if (!gone_[a]) drop(a);
      }
      if (work_ >= work_stop) return;
      alike.clear();
      for (Index i = 0; i < rows_; ++i) {
        if (gone_[i] || left[i] == 0) continue;
        if (stop_(work_)) return;
        const size_t first = next(i, start[i]), e = start[static_cast<size_t>(i) + 1];
        uint64_t h = 0;
        for (size_t k = first; k < e; k = next(i, k + 1)) {
          h = mix(h ^ (2 * static_cast<uint64_t>(col[k]) + (minus[k] != minus[first] ? 1 : 0)));
        }
        alike.push_back({h, i});
        work_ += 6LL * static_cast<long long>(e - start[i]) + 40;
      }
      std::sort(alike.begin(), alike.end());
      more = false;
      for (size_t t = 1, one = 0; t < alike.size(); ++t) {
        if (alike[t].first == alike[one].first && parallel(alike[one].second, alike[t].second)) {
          drop(alike[t].second), more = true;
        } else {
          one = t;
        }
      }
    }
  }

  // The entries of column j that are left.
  const std::vector<Network::Entry>& column(Index j) {
    entries_.clear();
    if (!gone_[rows_ + j]) {
      for (size_t k = begin_[j]; k < end_[j]; ++k) {
        if (!gone_[index_[k]]) entries_.push_back({index_[k], minus_[k] ? -1.0 : 1.0});
      }
    }
    work_ += static_cast<long long>(end_[j] - begin_[j]) + 10LL * static_cast<long long>(entries_.size()) + 10;
    return entries_;
  }

 private:
  void put(Index i, bool minus) { index_.push_back(i), minus_.push_back(minus); }
  const Rows& r_;
  StepStop& stop_;
  long long& work_;
  Index rows_;
  std::vector<size_t> begin_, end_;  // of each column, in index_ and minus_
  std::vector<Index> index_;
  std::vector<char> minus_;  // the entry is -1
  std::vector<char> gone_;   // rows, then columns
  std::vector<Index> seen_;
  std::vector<double> value_;
  std::vector<Network::Entry> entries_;
};

// The power of two in [v, 2 v).
double power_at_least(double v) {
  int e;
  const double f = std::frexp(v, &e);  // v = f 2^e, f in [0.5, 1)
  return std::ldexp(1.0, f == 0.5 ? e - 1 : e);
}

}  // namespace

std::optional<IntFold> IntFold::make(const MipProblem& q, const IntFoldOptions& options, IntFoldStats* stats) {
  IntFoldStats st;
  const Index n = q.num_cols(), m = q.num_rows();
  st.cols = n, st.rows = m, st.nnz = q.A.nnz();
  long long& work = st.work;
  const auto none = [&](const char* why) -> std::optional<IntFold> {
    st.why = why;
    if (stats) *stats = st;
    work::add(st.work);
    return std::nullopt;
  };
  StepStop stop = options.stop;
  const char* const kStopped = "the solve's limit";
  if (stop(0)) return none(kStopped);
  if (q.nonlinear() || q.quadratic() || !q.implications.empty()) return none("not a linear model");
  if (n == 0 || m == 0 || std::find(q.is_int.begin(), q.is_int.end(), 1) == q.is_int.end()) return none("no integer columns");
  // This many classes of columns are too many.
  const Index stop_cols = static_cast<Index>(std::floor((1.0 - options.min_share) * static_cast<double>(n))) + 1;
  const long long work_stop = options.work_limit >= 0 ? options.work_limit : 100LL * (st.nnz + n + m) + 20000000LL;
  std::vector<uint64_t> key(static_cast<size_t>(n) + static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    uint64_t h = mix(1 + static_cast<uint64_t>(q.is_int[j] != 0));
    h = mix(h ^ bits(q.cost[j])), h = mix(h ^ bits(q.col_lb[j])), h = mix(h ^ bits(q.col_ub[j]));
    key[j] = h;
  }
  {
    std::vector<uint64_t> k(key.begin(), key.begin() + n);
    std::sort(k.begin(), k.end());
    work += 20LL * n;
    if (std::unique(k.begin(), k.end()) - k.begin() >= stop_cols) return none("too few columns alike");
  }
  Rows rows(q, stop, work);
  work += 20LL * st.nnz;
  if (stop(work)) return none(kStopped);
  Network net(m + n, n);  // its rows: the rows, then the class sums (by a column of the class)
  std::vector<Index> continuous;
  add_continuous(q, rows, net, continuous, stop, work);
  if (stop(work)) return none(kStopped);
  for (Index j = 0; j < n; ++j) {
    if (!q.is_int[j]) continue;
    uint64_t s = 0;
    for (Index k = rows.A.begin(j); k < rows.A.end(j); ++k) {
      const Index i = rows.A.index[k];
      if (rows.frac[i] || std::abs(rows.A.value[k]) != 1.0) s += mix(mix(static_cast<uint64_t>(i) + 12345) ^ bits(rows.A.value[k]));
    }
    key[j] = mix(key[j] ^ mix(s));
  }
  for (Index i = 0; i < m; ++i) {
    const uint64_t kind = 77 + (rows.whole[i] ? 1U : 0U) + (rows.pure[i] ? 2U : 0U) + (rows.frac[i] ? 4U : 0U);
    key[n + i] = mix(mix(mix(kind) ^ bits(rows.lb[i])) ^ bits(rows.ub[i]));
  }
  work += 2LL * st.nnz;
  const auto given_up = [&] {
    return stop.stopped() ? kStopped : work >= work_stop ? "the work limit" : "too few columns alike";
  };
  Refiner refiner(rows.A, rows.R, stop_cols, work_stop, stop, work);
  if (!refiner.run(key)) return none(given_up());
  Classes cc(refiner, 0, n), rc(refiner, n, n + m);

  // The classes of integer columns, the largest first.
  std::vector<Index> order;
  for (Index c = 0; c < cc.count(); ++c) {
    if (cc.size(c) > 1 && q.is_int[cc.first(c)]) order.push_back(c);
  }
  st.classes = static_cast<Index>(order.size());
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return cc.size(a) > cc.size(b); });
  std::vector<Index> group(static_cast<size_t>(n), -1);  // of an integer column: the class that passed (its number)
  std::vector<char> held;                                // per class that passed: its sum is a row
  std::vector<Index> failed;
  Index classes = cc.count();  // that there will be, at least
  // What is left of their columns, all of them at once.
  Remainder remainder(rows, m + n, n, stop, work);
  std::vector<char> fits(order.size(), 0), by_sum(order.size(), 0);
  for (size_t o = 0; o < order.size() && !stop(work); ++o) {
    const Index* js = cc.mem.data() + cc.beg[order[o]];
    bool taken = false;
    fits[o] = integral_bounds(q, js[0]) && remainder.add_class(js, cc.size(order[o]), m + js[0], &taken);
    by_sum[o] = taken;
  }
  for (const Index j : continuous) remainder.add_column(j);
  if (work >= work_stop || stop(work)) return none(given_up());
  remainder.reduce(work_stop);
  for (size_t o = 0; o < order.size(); ++o) {
    const Index c = order[o], size = cc.size(c);
    const Index* js = cc.mem.data() + cc.beg[c];
    ++st.tested;
    bool ok = fits[o];
    for (Index t = 0; t < size && ok && !stop(work); ++t) ok = net.add(js[t], remainder.column(js[t]));
    if (stop(work)) return none(kStopped);
    if (ok) {
      net.accept();
      ++st.passed, st.passed_cols += size;
      for (Index t = 0; t < size; ++t) group[js[t]] = static_cast<Index>(held.size());
      held.push_back(by_sum[o]);
    } else {
      net.undo();
      failed.push_back(c);
      classes += size - 1;
      if (classes >= stop_cols) return none("too few columns in classes that can be split");
    }
    if (work >= work_stop) return none(given_up());
  }
  for (const Index c : order) st.by_rows += group[cc.first(c)] >= 0 && (net.failed(cc.first(c)) & Network::kColumns) != 0;
  if (!failed.empty()) {
    for (Index j = 0; j < n; ++j) key[j] = mix(mix(5) ^ static_cast<uint64_t>(cc.of[j]));
    for (Index i = 0; i < m; ++i) key[n + i] = mix(mix(6) ^ static_cast<uint64_t>(rc.of[i]));
    for (const Index c : failed) {
      for (Index t = cc.beg[c]; t < cc.beg[static_cast<size_t>(c) + 1]; ++t) {
        key[cc.mem[t]] = mix(mix(7) ^ static_cast<uint64_t>(cc.mem[t]));
      }
    }
    if (!refiner.run(key)) return none(given_up());
    cc = Classes(refiner, 0, n), rc = Classes(refiner, n, n + m);
  }

  const Index ncc = cc.count(), nrc = rc.count();
  if (static_cast<double>(ncc) > options.max_remain * static_cast<double>(n)) {
    st.would_remain = ncc;
    return none("too many columns remain");
  }

  // Everything that a valid fold rests on, once more: the keys and residues are hashes.
  for (Index c = 0; c < ncc; ++c) {
    const Index a = cc.first(c);
    for (Index t = cc.beg[c]; t < cc.beg[static_cast<size_t>(c) + 1]; ++t) {
      const Index j = cc.mem[t];
      if (q.is_int[j] != q.is_int[a] || q.cost[j] != q.cost[a] || q.col_lb[j] != q.col_lb[a] ||
          q.col_ub[j] != q.col_ub[a] || group[j] != group[a] || (q.is_int[j] && group[j] < 0 && cc.size(c) > 1)) {
        return none("the partition is not exact");
      }
    }
  }
  for (Index r = 0; r < nrc; ++r) {
    const Index a = rc.first(r);
    for (Index t = rc.beg[r]; t < rc.beg[static_cast<size_t>(r) + 1]; ++t) {
      const Index i = rc.mem[t];
      if (rows.lb[i] != rows.lb[a] || rows.ub[i] != rows.ub[a] || rows.pure[i] != rows.pure[a] ||
          rows.whole[i] != rows.whole[a]) {
        return none("the partition is not exact");
      }
    }
  }
  if (!sums_agree(rows.R, rc, cc, stop, work) || !sums_agree(rows.A, cc, rc, stop, work)) {
    return none(stop.stopped() ? kStopped : "the partition is not exact");
  }

  // The folded problem.
  IntFold f;
  f.q_ = &q;
  MipProblem& p = f.folded_;
  p.offset = q.offset, p.display_sense = q.display_sense;
  p.cost.resize(ncc), p.col_lb.resize(ncc), p.col_ub.resize(ncc), p.is_int.resize(ncc);
  std::vector<double> reach(static_cast<size_t>(ncc));  // the largest |y_C|
  for (Index c = 0; c < ncc; ++c) {
    const Index a = cc.first(c);
    const double k = cc.size(c);
    p.cost[c] = q.cost[a], p.is_int[c] = q.is_int[a];
    p.col_lb[c] = q.col_lb[a] * k, p.col_ub[c] = q.col_ub[a] * k;
    const double big = std::max(std::abs(q.col_lb[a]), std::abs(q.col_ub[a]));
    reach[c] = k * (is_finite(big) ? big : kOpenBound);
  }
  p.row_lb.resize(nrc), p.row_ub.resize(nrc);
  struct Coef {
    Index c;
    ExactSum sum;
    double first;  // all of its entries, if `equal`
    Index count;
    bool equal;
  };
  std::vector<Coef> coefs;
  std::vector<Index> at(static_cast<size_t>(ncc), -1);
  std::vector<Index> major, minor;
  std::vector<double> value;
  constexpr double kExact = 9007199254740992.0;  // 2^53
  long long built = 0;  // the making's work, for `stop`; `work` gets it at the end, by the size of q
  for (Index r = 0; r < nrc; ++r) {
    const Index a = rc.first(r);
    const double k = rc.size(r);
    built += 10LL * (rows.R.end(a) - rows.R.begin(a));
    if (stop(work + built)) return none(kStopped);
    coefs.clear();
    for (Index t = rows.R.begin(a); t < rows.R.end(a); ++t) {
      const Index c = cc.of[rows.R.index[t]];
      const double v = rows.R.value[t];
      if (at[c] < 0) {
        at[c] = static_cast<Index>(coefs.size());
        coefs.push_back({c, ExactSum(v), v, 1, true});
      } else {
        Coef& e = coefs[at[c]];
        e.sum.add(v), ++e.count, e.equal = e.equal && v == e.first;
      }
    }
    for (const Coef& e : coefs) at[e.c] = -1;
    const auto put = [&](Index c, double v) {
      if (v != 0.0) major.push_back(c), minor.push_back(r), value.push_back(v);
    };
    double lo = rows.lb[a], hi = rows.ub[a];
    if (rows.pure[a]) {
      // The sum of the rows, by the gcd of its coefficients.
      long long g = 0;
      const long long kk = rc.size(r);
      for (const Coef& e : coefs) {
        const double s = e.sum.value();
        if (!(std::abs(s) * k <= kExact)) return none("coefficients too large");
        const long long w = static_cast<long long>(s) * kk;
        if (w % cc.size(e.c) != 0) return none("the partition is not exact");
        g = std::gcd(g, std::abs(w / cc.size(e.c)));
      }
      if (g == 0) g = 1;
      for (const double side : {lo, hi}) {
        if (is_finite(side) && std::abs(side) * k > kExact) return none("sides too large");
      }
      for (const Coef& e : coefs) put(e.c, static_cast<double>(static_cast<long long>(e.sum.value()) * kk / cc.size(e.c) / g));
      const auto down = [&](long long v) { return v >= 0 ? v / g : -((-v + g - 1) / g); };
      if (is_finite(hi)) hi = static_cast<double>(down(static_cast<long long>(hi) * kk));
      if (is_finite(lo)) lo = -static_cast<double>(down(-(static_cast<long long>(lo) * kk)));
      p.row_lb[r] = lo, p.row_ub[r] = hi;
      continue;
    }
    // The mean of the rows or their sum, whichever is exact.
    double unit = 0.0;  // the largest that a row was divided by
    for (Index t = rc.beg[r]; t < rc.beg[static_cast<size_t>(r) + 1]; ++t) unit = std::max(unit, rows.unit[rc.mem[t]]);
    const auto quotient = [](double num, double den, double& out) {
      out = num / den;
      return std::fma(out, den, -num) == 0.0;
    };
    bool mean_exact = true, sum_exact = true;
    double rounding = 0.0;
    std::vector<double> mean(coefs.size()), sum(coefs.size());
    for (size_t t = 0; t < coefs.size(); ++t) {
      const Coef& e = coefs[t];
      const double s = e.sum.value(), size = cc.size(e.c);
      const bool sharp = e.sum.value_error() == 0.0;
      bool exact = e.equal && e.count == cc.size(e.c);
      if (exact) mean[t] = e.first;
      else exact = quotient(s, size, mean[t]) && sharp;
      if (!exact) {
        mean_exact = false;
        rounding += std::numeric_limits<double>::epsilon() * std::abs(mean[t]) * reach[e.c];
      }
      const double w = s * k;
      sum_exact = quotient(w, size, sum[t]) && sharp && std::fma(s, k, -w) == 0.0 && sum_exact;
    }
    for (const double side : {lo, hi}) {
      if (is_finite(side)) sum_exact = sum_exact && std::fma(side, k, -(side * k)) == 0.0;
    }
    const bool use_sum = !mean_exact && sum_exact;
    if (!mean_exact && !sum_exact && !(rounding * unit <= kMaxRounding)) return none("a row's mean rounds");
    const double scale = power_at_least(use_sum ? unit / k : unit);
    for (size_t t = 0; t < coefs.size(); ++t) put(coefs[t].c, (use_sum ? sum[t] : mean[t]) * scale);
    const double by = use_sum ? k * scale : scale;
    p.row_lb[r] = is_finite(lo) ? lo * by : lo, p.row_ub[r] = is_finite(hi) ? hi * by : hi;
  }
  p.A = SparseMatrix::from_triplets(ncc, nrc, major, minor, value);

  // The rows of split().
  f.col_class_ = cc.of;
  f.class_size_.resize(static_cast<size_t>(ncc));
  for (Index c = 0; c < ncc; ++c) f.class_size_[c] = cc.size(c);
  f.single_.assign(static_cast<size_t>(n), 0);
  std::vector<Index> sum_row(held.size(), -1);
  Index sums = 0;
  for (size_t g = 0; g < held.size(); ++g) {
    if (held[g]) sum_row[g] = sums++;
  }
  f.sum_parts_.resize(static_cast<size_t>(sums));
  for (Index c = 0; c < ncc; ++c) {
    const Index g = group[cc.first(c)];
    if (g >= 0 && sum_row[g] >= 0) f.sum_parts_[sum_row[g]].push_back(c);
  }
  for (Index j = 0; j < n; ++j) f.single_[j] = q.is_int[j] && group[j] < 0;
  f.lp_A_.num_major = n, f.lp_A_.num_minor = m + sums;
  f.lp_A_.start.assign(1, 0), f.lp_A_.start.reserve(static_cast<size_t>(n) + 1);
  f.lp_A_.index.reserve(static_cast<size_t>(st.nnz) + static_cast<size_t>(st.passed_cols));
  f.lp_A_.value.reserve(f.lp_A_.index.capacity());
  for (Index j = 0; j < n; ++j) {
    for (Index k = rows.A.begin(j); k < rows.A.end(j); ++k) f.lp_A_.index.push_back(rows.A.index[k]), f.lp_A_.value.push_back(rows.A.value[k]);
    if (group[j] >= 0 && sum_row[group[j]] >= 0) f.lp_A_.index.push_back(m + sum_row[group[j]]), f.lp_A_.value.push_back(1.0);
    f.lp_A_.start.push_back(static_cast<Index>(f.lp_A_.index.size()));
  }
  f.lp_lb_ = std::move(rows.lb), f.lp_ub_ = std::move(rows.ub);
  f.lp_lb_.resize(static_cast<size_t>(m) + static_cast<size_t>(sums), 0.0);
  f.lp_ub_.resize(f.lp_lb_.size(), 0.0);

  work += 10LL * st.nnz;
  st.fold_cols = ncc, st.fold_rows = nrc, st.fold_nnz = p.A.nnz();
  if (stats) *stats = st;
  work::add(st.work);
  g_folds.fetch_add(1);
  return f;
}

std::vector<double> IntFold::sums(const std::vector<double>& x) const {
  std::vector<double> y(static_cast<size_t>(folded_.num_cols()), 0.0);
  for (Index j = 0; j < q_->num_cols(); ++j) y[col_class_[j]] += q_->is_int[j] ? std::round(x[j]) : x[j];
  return y;
}

bool IntFold::split(const std::vector<double>& y, double time_limit, std::vector<double>& x) const {
  const bool ok = split_point(y, time_limit, x);
  (ok ? g_splits : g_failures).fetch_add(1);
  return ok;
}

bool IntFold::split_point(const std::vector<double>& y_in, double time_limit, std::vector<double>& x) const {
  const MipProblem& q = *q_;
  const Index n = q.num_cols();
  if (static_cast<Index>(y_in.size()) != folded_.num_cols()) return false;
  std::vector<double> y = y_in;
  for (Index c = 0; c < folded_.num_cols(); ++c) {
    if (folded_.is_int[c]) y[c] = std::round(y[c]);
  }
  std::vector<double> lb = q.col_lb, ub = q.col_ub, row_lb = lp_lb_, row_ub = lp_ub_;
  bool continuous = false;
  for (Index j = 0; j < n; ++j) {
    continuous = continuous || !q.is_int[j];
    if (single_[j]) lb[j] = ub[j] = y[col_class_[j]];
  }
  const size_t m = static_cast<size_t>(q.num_rows());
  for (size_t s = 0; s < sum_parts_.size(); ++s) {
    double sum = 0.0;
    for (const Index c : sum_parts_[s]) sum += y[c];
    row_lb[m + s] = row_ub[m + s] = sum;
  }
  // The point of the LP over M; tight first: y may hold its rows within the search's tolerance only, and then no
  // tight point need exist where there are continuous columns.
  const auto solve = [&](const SparseMatrix& M, const std::vector<double>& lo, const std::vector<double>& hi, bool fixed,
                         std::vector<double>& z) {
    for (const double tol : {1e-9, 1e-7, 1e-6}) {
      LpOptions opt;
      opt.perturb = true;
      opt.tol.primal_feas = tol;
      opt.time_limit = time_limit;
      DualSimplex lp;
      lp.load(M, q.cost, lb, ub, lo, hi);
      if (fixed) lp.set_integer_columns(q.is_int);
      const LpStatus s = lp.solve(opt);
      if (s == LpStatus::Optimal) {
        z.assign(lp.x(), lp.x() + n);
        return true;
      }
      if (s == LpStatus::TimeLimit || !continuous) return false;
    }
    return false;
  };
  std::vector<double> z;
  if (!solve(lp_A_, row_lb, row_ub, false, z)) return false;
  for (Index j = 0; j < n; ++j) {
    if (!q.is_int[j]) continue;
    const double v = std::round(z[j]);
    if (!(std::abs(v - z[j]) <= 1e-5)) return false;  // no vertex
    lb[j] = ub[j] = z[j] = v;
  }
  if (continuous && !(q.max_violation_exact(z, 0.0) <= 1e-9) && !solve(q.A, q.row_lb, q.row_ub, true, z)) return false;
  for (Index j = 0; j < n; ++j) {
    if (q.is_int[j]) z[j] = lb[j];
  }
  if (!(q.max_violation_exact(z, 0.0) <= 1e-6)) return false;
  const double before = folded_.objective(y), after = q.objective(z);
  if (!(after <= before + 1e-6 * std::max(1.0, std::abs(before)))) return false;
  x = std::move(z);
  return true;
}

}  // namespace milp
