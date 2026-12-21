// RLT cuts for products of a binary with another variable that the model linearizes (after K. Bestuzheva,
// A. Gleixner, T. Achterberg, "Efficient Separation of RLT Cuts for Implicit and Explicit Bilinear Products",
// IPCO 2023, arXiv:2211.13545).
//
// Product relations. Two relations on (w, y), one that holds when the binary x is 1 and one that holds when it
// is 0,
//     x = 1:  a1 w + b1 y <= c1        x = 0:  a2 w + b2 y <= c2        a1 a2 > 0,
// give x (a1 w + b1 y - c1) <= 0 and (1 - x)(a2 w + b2 y - c2) <= 0; with the multipliers |a2| and |a1| the
// products x w cancel and what is left bounds the product x y by a linear function of (w, x, y):
//     D x y + l2 a2 w + l2 b2 y + (l2 c2 - l1 c1) x - l2 c2 <= 0,   l1 = |a2|, l2 = |a1|, D = l1 b1 - l2 b2,
// an upper estimator of x y for D > 0, a lower one for D < 0. The relations come from rows with three
// columns one of which is the binary (x fixed either way), rows with two columns (w, y) (hold either way),
// rows with two columns (x, w) (a bound on w for each value of x) and the bounds of w. The McCormick rows
// w <= u x, w <= y, w >= y - u (1 - x), w >= 0 of w = x y give x y <= w and x y >= w.
//
// Cuts. A row side  sum a_j y_j <= b  times x and times 1 - x:
//     sum a_j (x y_j) - b x <= 0          sum a_j y_j - sum a_j (x y_j) - b + b x <= 0,
// each product replaced by an estimator from the side that keeps the inequality valid: a stored relation or a
// McCormick estimator from the bounds of y_j, whichever is tightest at the LP point. Only rows that hold a
// column whose stored relation the LP point violates in the useful direction are tried (the LP point satisfies
// the row, so the cut can be violated only where an estimator is off the product x* y*).
//
// A bound on w implied by a value of the binary x is a relation on the product x w itself (no third column):
//     x = 1 => w <= U1:  x w <= U1 x            x = 0 => w <= U0:  x w >= w - U0 + U0 x
//     x = 1 => w >= L1:  x w >= L1 x            x = 0 => w >= L0:  x w <= w - L0 + L0 x
// (w <= u x gives x w = w). Sources: rows with two columns one of which is binary, and the variable bounds and
// probing implications of the cut data. Off unless MILP_RLT_IMPLIED=1: on 18 roots they moved little (rahue 2.037
// -> 2.061, net12 89.95 -> 91.01, map10 -584.26 -> -583.72) and on neos-5049753-cuanza their cuts made the
// first re-solve of a slow root reach its cap, which discards the round (bound 552.9 -> 470).
//
// Products of two binaries that cannot both take certain values are known exactly: from a row that makes two
// literals exclusive (set packing rows and their complemented forms) and from the conflicts found by probing,
//     x = 1, y = 1 excluded: x y = 0        x = 1, y = 0 excluded: x y = x        x = 0, y = 0 excluded: x y = x + y - 1
// (the side McCormick does not give is stored). Off unless MILP_RLT_CLIQUES=1: on 16 instances they added up to
// 2400 cut rows at the root and moved one bound (net12 89.95 -> 93.03).
//
// Rounding. The relation's constants l2 c2 and l1 c1 cancel and are divided by D, which can be small: a row
// -8 v + 0.002 x - 0.07 y <= 1131703304.03 with v in [-141462914, -141462912] (a shifted integer) has the ulp 2.4e-7
// in its side, 1e-4 in x. In plain doubles such cuts cut off planted optima by 1e-6 to 2e-4 and moved a root bound
// past the optimum (T-0635: search_random_scaled_implied 6350003 #832, #5012, #6095, _fullorb 6350002 #10777). So each
// relation carries err, what rounding can have moved its estimator by at a point of the box, and each cut adds up its
// own: the relations' err times the row's coefficients, the side's rounding, and each coefficient's times the column's
// largest absolute value. All of it is computed, not bounded a priori: a product's error is an fma's, a sum's TwoSum's,
// a quotient's comes from its exact remainder. As with MILP_GMI_ROUND (gomory.cpp) the side is relaxed by that only
// when it exceeds half of what the pool's clean_cut adds to every cut (1e-10 max |a|), so the cuts of models without
// huge data stay as they were. Not covered: a coefficient's error on a column without a bound beyond kFreeSize, and
// clean_cut's moves of fixed columns to the side. MILP_DEBUG_RLT=1 prints each violated cut on stderr: "RLTRAW", the
// side before it is relaxed, the error, then column:coefficient (hexadecimal floats, for an exact check).
//
// Opt-in: MILP_RLT=1; MILP_RLT=2 also takes the RLT rows with a basic logical out of the LP at the end of a cut loop
// (cut_loop.cpp: the tree's LPs keep only those the root vertex rests on); MILP_RLT=3 tries them in a second stage
// after the main search's root loop, kept only when it closes a share of the gap (CutLoopOptions::rlt_stage);
// MILP_RLT=4 runs that stage only when a probe within a small share of the root's work shows the gain (rlt_budget).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

#include "milp/core/timer.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/lp/exact_dot.hpp"

namespace milp {

namespace {

struct ProdRel {
  Index x, y, w;
  double cw, cx, cy, c0;  // x y <= (upper) / >= (lower)  cw w + cx x + cy y + c0
  bool upper;
  double err = 0.0;  // valid with the right side moved outward by err (rounding; see the top)
};

struct Implied {  // aw w + ay y <= c + ec (ec >= 0: the rounding of c)
  double aw, ay, c, ec = 0.0;
};

// aw w + ay y <= rhs - ax xi: a row with the binary fixed at xi.
Implied fixed_binary(double aw, double ay, double rhs, double ax, int xi) {
  const double t = xi ? ax : 0.0;
  const double c = rhs - t;
  return {aw, ay, c, std::abs(exact::two_sum_err(rhs, -t, c))};
}

// |a b - p| exactly, for p = fl(a b).
double product_error(double a, double b, double p) { return std::abs(std::fma(a, b, -p)); }

// The largest absolute value of column j: a missing bound counts as kFreeSize.
constexpr double kFreeSize = 1e6;
double column_size(const MipProblem& p, Index j) {
  const double l = std::abs(p.col_lb[j]), u = std::abs(p.col_ub[j]);
  return std::max(is_finite(l) ? l : kFreeSize, is_finite(u) ? u : kFreeSize);
}

class RltSeparator : public Separator {
 public:
  const char* name() const override { return "rlt"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_; }

 private:
  void build(const MipProblem& p, const CutData& data);
  // Under a limit (SepaContext::max_work) there is no build(): start() once, then the relations of one multiplier at a
  // time, as separate() comes to it. rels_ then holds those of column x alone, the same as build() has for it but for
  // its cap on their number and MILP_RLT_IMPLIED's and MILP_RLT_CLIQUES's. Both return their work; no further row of
  // column x once it passes max_work.
  long long start(const MipProblem& p);
  long long relations_of(const MipProblem& p, Index x, long long max_work);
  // The rows with two columns and those with three, one of them binary (short_); their number.
  Index find_short_rows(const MipProblem& p);
  // Relations with the partners of one (aw w + ay y <= c when x = xi): those on (w, y) that hold when x = 1 - xi.
  void partners(const MipProblem& p, Index x, Index w, Index y, int xi, const Implied& rel, Index own_row);
  // Row i's bound on w for each value of x with row i2 on (w, y).
  void bound_pairs(const MipProblem& p, Index i, Index x, Index w, Index i2, Index y);
  void sort_relations();
  // Coefficient of column j in row i (rows of two or three entries).
  double coef(Index i, Index j) const {
    for (Index k = R_.begin(i); k < R_.end(i); ++k) {
      if (R_.index[k] == j) return R_.value[k];
    }
    return 0.0;
  }
  // The column beside w in row i of two columns.
  Index other_column(Index i, Index w) const { return R_.index[R_.begin(i) + (R_.index[R_.begin(i)] == w ? 1 : 0)]; }
  // The sides of row i as  sign * row <= b.
  static int sides(const MipProblem& p, Index i, double sign[2], double rhs[2]) {
    int ns = 0;
    if (is_finite(p.row_ub[i])) sign[ns] = 1.0, rhs[ns++] = p.row_ub[i];
    if (is_finite(p.row_lb[i])) sign[ns] = -1.0, rhs[ns++] = -p.row_lb[i];
    return ns;
  }
  void add(const MipProblem& p, Index x, Index w, Index y, const Implied& one, const Implied& zero);
  // The literals (x = vx) and (y = vy) exclude each other.
  void add_conflict(Index x, bool vx, Index y, bool vy);
  // x = 0 implies w <= v0 (upper) / w >= v0, x = 1 implies w <= v1 / w >= v1 (infinite: no implication).
  void add_implied(const MipProblem& p, Index x, Index w, bool upper, double v0, double v1);
  bool estimator(const MipProblem& p, const double* xv, Index x, Index y, bool upper, ProdRel* best) const;

  struct Tri {
    Index a, b, c;
    bool operator==(const Tri& o) const { return a == o.a && b == o.b && c == o.c; }
  };
  struct TriHash {
    size_t operator()(const Tri& t) const {
      uint64_t h = static_cast<uint64_t>(t.a) * 0x9e3779b97f4a7c15ULL;
      h ^= static_cast<uint64_t>(t.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= static_cast<uint64_t>(t.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return static_cast<size_t>(h);
    }
  };
  static Tri tri(Index a, Index b, Index c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return Tri{a, b, c};
  }
  // Rows with two columns by their pair, and by each column; rows with three by the triple.
  struct ShortRows {
    std::unordered_map<uint64_t, std::vector<Index>> two;
    std::vector<std::vector<Index>> two_of;
    std::unordered_map<Tri, std::vector<Index>, TriHash> three;
  };
  ShortRows short_;

  bool built_ = false;
  long long work_ = 0, build_work_ = 0;
  size_t calls_ = 0;
  SparseMatrix R_;
  std::vector<ProdRel> rels_;      // sorted by (x, y)
  std::vector<Index> xs_;          // binaries with relations
  std::vector<Index> xbeg_;        // per entry of xs_: first relation (size xs_.size() + 1)
  std::vector<Index> xpos_;        // per column: position in xs_ or -1
  std::vector<unsigned char> mark_;  // per row: sides and multipliers to try (bits)
  std::vector<double> acc_, acc_err_;  // per column: the cut's coefficient, its rounding errors' absolute sum
  std::vector<Index> touched_;
  std::vector<char> in_acc_;
};

bool is_binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

uint64_t pair_key(Index a, Index b) {
  if (a > b) std::swap(a, b);
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

// The relation pair (x = 1: one, x = 0: zero) as an estimator of x y.
void RltSeparator::add(const MipProblem& p, Index x, Index w, Index y, const Implied& one, const Implied& zero) {
  if (!(one.aw * zero.aw > 0.0) || x == y || x == w || w == y) return;
  const double l1 = std::abs(zero.aw), l2 = std::abs(one.aw);
  // Every product is its own statement: the errors below are those of exactly these roundings.
  const double y1 = l1 * one.ay, y2 = l2 * zero.ay;
  const double d = y1 - y2;  // its sign is the exact one's: the test below is far above its rounding
  const double scale = std::max({1.0, std::abs(y1), std::abs(y2)});
  if (std::abs(d) <= 1e-9 * scale) return;
  const double w2 = l2 * zero.aw, k1 = l1 * one.c, k2 = l2 * zero.c;
  const double kx = k2 - k1;
  ProdRel r;
  r.x = x, r.y = y, r.w = w;
  r.cw = -w2 / d;
  r.cy = -y2 / d;
  r.cx = -kx / d;
  r.c0 = k2 / d;
  r.upper = d > 0.0;
  if (!is_finite(r.cw) || !is_finite(r.cy) || !is_finite(r.cx) || !is_finite(r.c0)) return;
  if (std::max({std::abs(r.cw), std::abs(r.cy), std::abs(r.cx), std::abs(r.c0)}) > 1e6) return;
  // What the exact relation D x y <= -l2 a2 w - l2 b2 y - (l2 c2 - l1 c1) x + l2 c2 differs by from d times the
  // estimator, at a point of the box (x in [0, 1]): the error of each coefficient's numerator and the remainder of its
  // division (exact: fma), times the column's size; that of d, times |x y|.
  const double ed = product_error(l1, one.ay, y1) + product_error(l2, zero.ay, y2) + std::abs(exact::two_sum_err(y1, -y2, d));
  const double ew = product_error(l2, zero.aw, w2) + std::abs(std::fma(r.cw, d, w2));
  const double ey = product_error(l2, zero.ay, y2) + std::abs(std::fma(r.cy, d, y2)) + ed;
  const double e2 = product_error(l2, zero.c, k2);
  const double ex = product_error(l1, one.c, k1) + e2 + std::abs(exact::two_sum_err(k2, -k1, kx)) + std::abs(std::fma(r.cx, d, kx));
  const double e0 = e2 + std::abs(std::fma(r.c0, d, -k2)) + l2 * zero.ec + l1 * one.ec;
  r.err = (ew * column_size(p, w) + ey * column_size(p, y) + ex + e0) / std::abs(d);
  rels_.push_back(r);
}

void RltSeparator::add_conflict(Index x, bool vx, Index y, bool vy) {
  if (x == y) return;
  ProdRel r;
  r.x = x, r.y = y, r.w = -1, r.cw = 0.0, r.cx = 0.0, r.cy = 0.0, r.c0 = 0.0;
  if (vx && vy) r.upper = true;                          // x y <= 0
  else if (vx && !vy) r.upper = false, r.cx = 1.0;       // x (1 - y) = 0: x y >= x
  else if (!vx && vy) r.upper = false, r.cy = 1.0;       // (1 - x) y = 0: x y >= y
  else r.upper = true, r.cx = 1.0, r.cy = 1.0, r.c0 = -1.0;  // (1 - x)(1 - y) = 0: x y <= x + y - 1
  rels_.push_back(r);
}

void RltSeparator::add_implied(const MipProblem& p, Index x, Index w, bool upper, double v0, double v1) {
  if (x == w) return;
  const double gb = upper ? p.col_ub[w] : p.col_lb[w];  // the bound the implication has to beat
  auto tighter = [&](double v) {
    if (!is_finite(v) || std::abs(v) > 1e6) return false;
    if (!is_finite(gb)) return true;
    return upper ? v < gb - 1e-9 * std::max(1.0, std::abs(gb)) : v > gb + 1e-9 * std::max(1.0, std::abs(gb));
  };
  constexpr double kRound = 4.5e-16;  // the callers' two operations (a sum or difference, a quotient)
  ProdRel r;
  r.x = x, r.y = w, r.w = -1, r.cw = 0.0;
  if (tighter(v1)) {  // x (w - v1) <= 0 (upper) / >= 0: x w <= / >= v1 x
    r.upper = upper, r.cx = v1, r.cy = 0.0, r.c0 = 0.0, r.err = kRound * std::abs(v1);
    rels_.push_back(r);
  }
  if (tighter(v0)) {  // (1 - x)(w - v0) <= 0 (upper) / >= 0: x w >= / <= w - v0 + v0 x
    r.upper = !upper, r.cx = v0, r.cy = 1.0, r.c0 = -v0, r.err = kRound * std::abs(v0);
    rels_.push_back(r);
  }
}

// The relation with x and y exchanged.
ProdRel mirrored(ProdRel r) {
  std::swap(r.x, r.y);
  std::swap(r.cx, r.cy);
  return r;
}

void RltSeparator::sort_relations() {
  std::sort(rels_.begin(), rels_.end(), [](const ProdRel& a, const ProdRel& b) {
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    if (a.upper != b.upper) return a.upper < b.upper;
    if (a.w != b.w) return a.w < b.w;
    if (a.cw != b.cw) return a.cw < b.cw;
    if (a.cx != b.cx) return a.cx < b.cx;
    if (a.cy != b.cy) return a.cy < b.cy;
    if (a.c0 != b.c0) return a.c0 < b.c0;
    return a.err < b.err;  // of equal relations the first stays
  });
  rels_.erase(std::unique(rels_.begin(), rels_.end(),
                          [](const ProdRel& a, const ProdRel& b) {
                            return a.x == b.x && a.y == b.y && a.upper == b.upper && a.w == b.w && a.cw == b.cw &&
                                   a.cx == b.cx && a.cy == b.cy && a.c0 == b.c0;
                          }),
              rels_.end());
}

long long RltSeparator::start(const MipProblem& p) {
  constexpr long long kShortRow = 60;  // put into the maps
  built_ = true;
  const Index n = p.num_cols();
  R_ = p.A.transpose();
  const long long found = find_short_rows(p);
  xpos_.assign(n, -1);
  mark_.assign(p.num_rows(), 0);
  acc_.assign(n, 0.0);
  acc_err_.assign(n, 0.0);
  in_acc_.assign(n, 0);
  return static_cast<long long>(p.A.nnz()) + p.num_rows() + kShortRow * found;
}

long long RltSeparator::relations_of(const MipProblem& p, Index x, long long max_work) {
  constexpr long long kPartners = 40, kMade = 30, kSorted = 70;  // a call of partners(), a relation made, one kept
  rels_.clear();
  long long work = 0;
  const bool xbin = is_binary(p, x);
  const std::vector<std::vector<Index>>& two_of = short_.two_of;
  for (Index q = p.A.begin(x); q < p.A.end(x); ++q) {
    if (work + kMade * static_cast<long long>(rels_.size()) > max_work) break;
    const Index i = p.A.index[q], b = R_.begin(i), len = R_.end(i) - b;
    ++work;
    if (len == 3) {
      double sg[2], rh[2];
      const int ns = sides(p, i, sg, rh);
      for (Index kx = b; kx < b + 3; ++kx) {
        const Index bin = R_.index[kx];
        if (!is_binary(p, bin)) continue;
        const Index k0 = kx == b ? b + 1 : b, k1 = kx == b + 2 ? b + 1 : b + 2;
        const Index o[2] = {R_.index[k0], R_.index[k1]};
        const double a[2] = {R_.value[k0], R_.value[k1]};
        for (int role = 0; role < 2; ++role) {
          const Index w = o[role], y = o[1 - role];
          if (bin != x && y != x) continue;
          for (int s = 0; s < ns; ++s) {
            for (int xi = 0; xi < 2; ++xi) {
              partners(p, bin, w, y, xi, fixed_binary(sg[s] * a[role], sg[s] * a[1 - role], rh[s], sg[s] * R_.value[kx], xi), i);
              work += kPartners;
            }
          }
        }
      }
    } else if (len == 2) {
      const Index w = other_column(i, x);
      if (two_of[w].size() > 200) continue;
      for (Index i2 : two_of[w]) {
        if (i2 == i) continue;
        const Index y = other_column(i2, w);
        if (y == x) continue;
        if (xbin) bound_pairs(p, i, x, w, i2, y);
        if (is_binary(p, y)) bound_pairs(p, i2, y, w, i, x);
        work += 8;
      }
    }
  }
  work += kMade * static_cast<long long>(rels_.size());
  // Column x first: the relations that have it as their y are mirrored.
  for (ProdRel& r : rels_) {
    if (r.x != x) r = mirrored(r);
  }
  sort_relations();
  return work + kSorted * static_cast<long long>(rels_.size());
}

Index RltSeparator::find_short_rows(const MipProblem& p) {
  const Index n = p.num_cols(), m = p.num_rows();
  Index found = 0;
  short_.two_of.resize(n);
  for (Index i = 0; i < m; ++i) {
    const Index b = R_.begin(i), len = R_.end(i) - b;
    if (len == 2) {
      short_.two[pair_key(R_.index[b], R_.index[b + 1])].push_back(i);
      short_.two_of[R_.index[b]].push_back(i);
      short_.two_of[R_.index[b + 1]].push_back(i);
      ++found;
    } else if (len == 3) {
      const Index c0 = R_.index[b], c1 = R_.index[b + 1], c2 = R_.index[b + 2];
      if (is_binary(p, c0) || is_binary(p, c1) || is_binary(p, c2)) short_.three[tri(c0, c1, c2)].push_back(i), ++found;
    }
  }
  return found;
}

void RltSeparator::partners(const MipProblem& p, Index x, Index w, Index y, int xi, const Implied& rel, Index own_row) {
  auto emit = [&](const Implied& other) {
    if (xi == 1) add(p, x, w, y, rel, other);
    else add(p, x, w, y, other, rel);
  };
  double sg[2], rh[2];
  if (auto it = short_.three.find(tri(x, w, y)); it != short_.three.end()) {
    for (Index i : it->second) {
      if (i == own_row) continue;
      const int ns = sides(p, i, sg, rh);
      for (int s = 0; s < ns; ++s) {
        emit(fixed_binary(sg[s] * coef(i, w), sg[s] * coef(i, y), rh[s], sg[s] * coef(i, x), 1 - xi));
      }
    }
  }
  if (auto it = short_.two.find(pair_key(w, y)); it != short_.two.end()) {
    for (Index i : it->second) {
      const int ns = sides(p, i, sg, rh);
      for (int s = 0; s < ns; ++s) emit({sg[s] * coef(i, w), sg[s] * coef(i, y), rh[s]});
    }
  }
  if (auto it = short_.two.find(pair_key(x, w)); it != short_.two.end()) {
    for (Index i : it->second) {
      const int ns = sides(p, i, sg, rh);
      for (int s = 0; s < ns; ++s) emit(fixed_binary(sg[s] * coef(i, w), 0.0, rh[s], sg[s] * coef(i, x), 1 - xi));
    }
  }
  if (rel.aw > 0.0 && is_finite(p.col_ub[w])) emit({1.0, 0.0, p.col_ub[w]});
  if (rel.aw < 0.0 && is_finite(p.col_lb[w])) emit({-1.0, 0.0, -p.col_lb[w]});
}

void RltSeparator::bound_pairs(const MipProblem& p, Index i, Index x, Index w, Index i2, Index y) {
  double sg[2], rh[2], sg2[2], rh2[2];
  const int ns = sides(p, i, sg, rh), ns2 = sides(p, i2, sg2, rh2);
  for (int s = 0; s < ns; ++s) {
    for (int xi = 0; xi < 2; ++xi) {
      const Implied rel = fixed_binary(sg[s] * coef(i, w), 0.0, rh[s], sg[s] * coef(i, x), xi);
      for (int s2 = 0; s2 < ns2; ++s2) {
        const Implied other{sg2[s2] * coef(i2, w), sg2[s2] * coef(i2, y), rh2[s2]};
        if (xi == 1) add(p, x, w, y, rel, other);
        else add(p, x, w, y, other, rel);
      }
    }
  }
}

void RltSeparator::build(const MipProblem& p, const CutData& data) {
  built_ = true;
  const auto t0 = clock_now();
  const Index n = p.num_cols(), m = p.num_rows();
  R_ = p.A.transpose();
  // At most this many relations (before the mirrored copies): the rows with three columns first (the
  // linearizations written into the model), then the pairs of rows with two (they can be many: every bound
  // w <= u x with every row of w and a third column).
  const size_t kMaxRels = std::min<size_t>(2000000, 100000 + 2 * static_cast<size_t>(p.A.nnz()));
  find_short_rows(p);
  const std::vector<std::vector<Index>>& two_of = short_.two_of;
  long long work = 0;
  for (int pass = 0; pass < 2; ++pass)
  for (Index i = 0; i < m && rels_.size() < kMaxRels; ++i) {
    const Index b = R_.begin(i), len = R_.end(i) - b;
    if (len != (pass == 0 ? 3 : 2)) continue;
    double sg[2], rh[2];
    const int ns = sides(p, i, sg, rh);
    for (Index kx = b; kx < b + len; ++kx) {
      const Index x = R_.index[kx];
      if (!is_binary(p, x)) continue;
      const double ax = R_.value[kx];
      if (len == 3) {
        Index o[2];
        double a[2];
        int k = 0;
        for (Index t = b; t < b + 3; ++t) {
          if (t != kx) o[k] = R_.index[t], a[k++] = R_.value[t];
        }
        for (int s = 0; s < ns; ++s) {
          for (int role = 0; role < 2; ++role) {
            const Index w = o[role], y = o[1 - role];
            for (int xi = 0; xi < 2; ++xi) {
              partners(p, x, w, y, xi, fixed_binary(sg[s] * a[role], sg[s] * a[1 - role], rh[s], sg[s] * ax, xi), i);
              work += 8;
            }
          }
        }
      } else {
        // A bound on w for each value of x, with the two-column rows of w and a third column.
        const Index w = R_.index[kx == b ? b + 1 : b];
        if (two_of[w].size() > 200) continue;
        for (Index i2 : two_of[w]) {
          if (i2 == i) continue;
          const Index y = other_column(i2, w);
          if (y == x) continue;
          bound_pairs(p, i, x, w, i2, y);
          work += 8 * ns;
        }
      }
    }
  }
  // Bounds implied by a binary: rows of two columns, the variable bounds of the cut data (two-column rows, longer
  // rows, probing) and the probing implications on general integers.
  static const bool implied = [] { const char* v = std::getenv("MILP_RLT_IMPLIED"); return v && *v && *v != '0'; }();
  if (implied) {
    // (Not under the cap: at most a few per row of two columns and per stored bound.)
    for (Index i = 0; i < m; ++i) {
      const Index b = R_.begin(i);
      if (R_.end(i) - b != 2) continue;
      double sg[2], rh[2];
      const int ns = sides(p, i, sg, rh);
      for (int kx = 0; kx < 2; ++kx) {
        const Index x = R_.index[b + kx], w = R_.index[b + 1 - kx];
        if (!is_binary(p, x)) continue;
        for (int sd = 0; sd < ns; ++sd) {
          const double ax = sg[sd] * R_.value[b + kx], aw = sg[sd] * R_.value[b + 1 - kx];
          add_implied(p, x, w, aw > 0.0, rh[sd] / aw, (rh[sd] - ax) / aw);  // aw w <= rhs - ax x
        }
      }
    }
    for (Index j = 0; j < n && j < static_cast<Index>(data.vub.size()); ++j) {
      for (const VarBound& vb : data.vub[j]) {
        if (is_binary(p, vb.y)) add_implied(p, vb.y, j, true, vb.constant, vb.constant + vb.coef);
      }
      for (const VarBound& vb : data.vlb[j]) {
        if (is_binary(p, vb.y)) add_implied(p, vb.y, j, false, vb.constant, vb.constant + vb.coef);
      }
    }
    for (const ProbeImplication& im : data.probe_imps) {
      if (is_binary(p, im.y)) add_implied(p, im.y, im.x, im.upper, im.v0, im.v1);
    }
  }
  // Exclusive literals of binaries: rows in which two literals cannot both be 1, and the conflicts of probing.
  static const bool cliques = [] { const char* v = std::getenv("MILP_RLT_CLIQUES"); return v && *v && *v != '0'; }();
  if (cliques) {
    constexpr Index kMaxCliqueRow = 24;
    const size_t cap = rels_.size() + kMaxRels / 2;
    for (Index i = 0; i < m && rels_.size() < cap; ++i) {
      const Index b = R_.begin(i), e = R_.end(i);
      if (e - b < 2 || e - b > kMaxCliqueRow) continue;
      bool all_bin = true;
      for (Index k = b; k < e && all_bin; ++k) all_bin = is_binary(p, R_.index[k]);
      if (!all_bin) continue;
      double sg[2], rh[2];
      const int ns = sides(p, i, sg, rh);
      for (int sd = 0; sd < ns; ++sd) {
        // sum |a_j| l_j <= rhs' over the literals l_j = x_j (a_j > 0) or 1 - x_j (a_j < 0).
        double rhs = rh[sd];
        for (Index k = b; k < e; ++k) rhs += std::max(0.0, -sg[sd] * R_.value[k]);
        for (Index k1 = b; k1 < e; ++k1) {
          const double a1 = sg[sd] * R_.value[k1];
          for (Index k2 = k1 + 1; k2 < e; ++k2) {
            const double a2 = sg[sd] * R_.value[k2];
            if (std::abs(a1) + std::abs(a2) > rhs + 1e-9 * std::max(1.0, std::abs(rhs))) {
              add_conflict(R_.index[k1], a1 > 0.0, R_.index[k2], a2 > 0.0);
            }
          }
        }
        work += (e - b) * (e - b);
      }
    }
    const std::vector<Index>& cs = data.conflict_start;
    const std::vector<Index>& cl = data.conflict_lit;
    if (cs.size() == 2 * static_cast<size_t>(n) + 1) {
      for (Index a = 0; a < 2 * n && rels_.size() < cap; ++a) {
        for (Index q = cs[a]; q < cs[a + 1]; ++q) {
          const Index c = cl[q];
          if (c <= a) continue;
          if (!is_binary(p, a / 2) || !is_binary(p, c / 2)) continue;
          add_conflict(a / 2, a % 2 == 0, c / 2, c % 2 == 0);
        }
        work += cs[a + 1] - cs[a];
      }
    }
  }
  short_ = ShortRows();
  // Either factor of a product can be the multiplier of a row: every relation in both orientations.
  const size_t n0 = rels_.size();
  rels_.reserve(2 * n0);
  for (size_t k = 0; k < n0; ++k) rels_.push_back(mirrored(rels_[k]));
  sort_relations();
  xpos_.assign(n, -1);
  for (size_t k = 0; k < rels_.size(); ++k) {
    if (k == 0 || rels_[k].x != rels_[k - 1].x) {
      xpos_[rels_[k].x] = static_cast<Index>(xs_.size());
      xs_.push_back(rels_[k].x);
      xbeg_.push_back(static_cast<Index>(k));
    }
  }
  xbeg_.push_back(static_cast<Index>(rels_.size()));
  mark_.assign(m, 0);
  acc_.assign(n, 0.0);
  acc_err_.assign(n, 0.0);
  in_acc_.assign(n, 0);
  build_work_ = work + static_cast<long long>(R_.nnz());
  if (const char* d = std::getenv("MILP_RLT_DUMP")) {  // "x,y": the relations of one pair
    int dx = -1, dy = -1;
    if (std::sscanf(d, "%d,%d", &dx, &dy) == 2) {
      for (const ProdRel& r : rels_) {
        if (r.x == dx && r.y == dy) {
          std::fprintf(stderr, "RLT: x%d x%d %s %g x%d + %g x%d + %g x%d + %g\n", dx, dy, r.upper ? "<=" : ">=", r.cw, r.w, r.cx, dx,
                       r.cy, dy, r.c0);
        }
      }
    }
  }
  if (std::getenv("MILP_RLT_STATS")) {
    // Pairs (each counted in both orientations) and those with an exact product: an upper and a lower relation
    // that are the same function.
    size_t pairs = 0, up = 0, exact = 0;
    for (size_t k = 0; k < rels_.size();) {
      size_t e = k;
      while (e < rels_.size() && rels_[e].x == rels_[k].x && rels_[e].y == rels_[k].y) ++e;
      ++pairs;
      bool ex = false;
      for (size_t a = k; a < e; ++a) {
        up += rels_[a].upper;
        for (size_t b2 = k; b2 < e && !ex; ++b2) {
          ex = rels_[a].upper && !rels_[b2].upper && rels_[a].w == rels_[b2].w && rels_[a].cw == rels_[b2].cw &&
               rels_[a].cx == rels_[b2].cx && rels_[a].cy == rels_[b2].cy && rels_[a].c0 == rels_[b2].c0;
        }
      }
      exact += ex;
      k = e;
    }
    std::fprintf(stderr, "RLT: %zu product relations (%zu upper, %zu lower) on %zu pairs (%zu exact), %zu multipliers; %d rows, "
                 "%d columns; %.3fs\n", rels_.size(), up, rels_.size() - up, pairs / 2, exact / 2, xs_.size(), static_cast<int>(m),
                 static_cast<int>(n), std::chrono::duration<double>(clock_now() - t0).count());
  }
}

// The estimator of x y from the given side that is tightest at the LP point: a stored relation or McCormick.
// Returned as a relation whose w is -1 when it has no third column.
bool RltSeparator::estimator(const MipProblem& p, const double* xv, Index x, Index y, bool upper, ProdRel* best) const {
  bool have = false;
  double bv = 0.0;
  auto take = [&](const ProdRel& r) {
    const double v = (r.w >= 0 ? r.cw * xv[r.w] : 0.0) + r.cx * xv[x] + r.cy * xv[y] + r.c0;
    if (!have || (upper ? v < bv : v > bv)) have = true, bv = v, *best = r;
  };
  // McCormick from the bounds [lx, ux] of x and [l, u] of y.
  const double lx = p.col_lb[x], ux = p.col_ub[x], l = p.col_lb[y], u = p.col_ub[y];
  ProdRel r;
  r.x = x, r.y = y, r.w = -1, r.cw = 0.0, r.upper = upper;
  auto take_bounds = [&](double bx, double by) {  // x y against by x + bx y - bx by
    r.cx = by, r.cy = bx, r.c0 = -bx * by, r.err = product_error(-bx, by, r.c0);
    take(r);
  };
  if (upper) {
    if (is_finite(ux) && is_finite(l)) take_bounds(ux, l);  // (ux - x)(y - l) >= 0
    if (is_finite(lx) && is_finite(u)) take_bounds(lx, u);  // (x - lx)(u - y) >= 0
  } else {
    if (is_finite(lx) && is_finite(l)) take_bounds(lx, l);  // (x - lx)(y - l) >= 0
    if (is_finite(ux) && is_finite(u)) take_bounds(ux, u);  // (ux - x)(u - y) >= 0
  }
  const Index xp = xpos_[x];
  if (xp >= 0) {
    // Relations of x are sorted by y.
    const auto first = rels_.begin() + xbeg_[xp], last = rels_.begin() + xbeg_[xp + 1];
    auto it = std::lower_bound(first, last, y, [](const ProdRel& a, Index yy) { return a.y < yy; });
    for (; it != last && it->y == y; ++it) {
      if (it->upper == upper) take(*it);
    }
  }
  return have;
}

void RltSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  const auto t0 = clock_now();
  work_ = 0;
  long long built = 0;
  // Under a limit the multipliers are the columns that can be one here, with the relations made one by one.
  const bool limited = ctx.max_work >= 0;
  if (!built_) {
    if (limited) built = start(p);
    else build(p, ctx.data), built = build_work_;
  }
  if (!limited && rels_.empty()) return;
  const double* xv = ctx.x;
  static const double kMaxCuts = [] { const char* v = std::getenv("MILP_RLT_MAX"); return v ? std::atof(v) : 2000.0; }();
  constexpr Index kMaxRowLen = 100;
  constexpr double kEps = 1e-6;
  static const bool debug = [] { const char* v = std::getenv("MILP_DEBUG_RLT"); return v && *v && *v != '0'; }();
  std::vector<Index> rows;
  size_t made = 0;
  long long budget = static_cast<long long>(2e7 * ctx.work_scale);
  if (limited) {
    xs_.clear();
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.A.begin(j) == p.A.end(j) || (is_binary(p, j) && (xv[j] <= kEps || xv[j] >= 1.0 - kEps))) continue;
      xs_.push_back(j);
    }
    built += p.num_cols();
    // A small part: the first cuts show a gain as well as all of them, and the re-solve with fewer is much cheaper
    // (rahue, whose loop leaves the bound at 0: with 800 cuts it moves after 1.7% of the root's work, with 1300 after 6%).
    budget = std::min(budget, (ctx.max_work - built) / 20 * 3);
  }
  // Bits of mark_: side (0: <= ub, 1: >= lb) x multiplier (0: x - l, 1: u - x). The multipliers are taken from a
  // start that moves with every call, so that the cap on the cuts of one call does not always serve the same.
  const size_t nx = xs_.size(), first = nx > 0 ? (calls_++ * 7919u) % nx : 0;
  for (size_t it = 0; it < nx && made < static_cast<size_t>(kMaxCuts) && work_ < budget; ++it) {
    const size_t ix = (first + it) % nx;
    const Index x = xs_[ix];
    const double xs = xv[x];
    const bool xbin = is_binary(p, x);
    if (xbin && (xs <= kEps || xs >= 1.0 - kEps)) continue;
    const double lx = p.col_lb[x], ux = p.col_ub[x];
    rows.clear();
    if (limited) {
      work_ += relations_of(p, x, budget - work_);
      if (rels_.empty()) continue;
      xpos_[x] = 0, xbeg_ = {0, static_cast<Index>(rels_.size())};
    }
    const size_t group = limited ? 0 : ix;
    for (Index k = xbeg_[group]; k < xbeg_[group + 1]; ++k) {
      const ProdRel& r = rels_[k];
      const double est = (r.w >= 0 ? r.cw * xv[r.w] : 0.0) + r.cx * xs + r.cy * xv[r.y] + r.c0;
      const double prod = xs * xv[r.y];
      ++work_;
      // A lower estimator above the product helps where the product's coefficient is positive, an upper one
      // below it where the coefficient is negative.
      const bool lower_off = !r.upper && est > prod + kEps, upper_off = r.upper && est < prod - kEps;
      if (!lower_off && !upper_off) continue;
      for (Index q = p.A.begin(r.y); q < p.A.end(r.y); ++q) {
        const Index i = p.A.index[q];
        const double a = p.A.value[q];
        unsigned char bits = 0;
        for (int side = 0; side < 2; ++side) {
          if (!is_finite(side == 0 ? p.row_ub[i] : p.row_lb[i])) continue;
          const double sa = side == 0 ? a : -a;
          // times x: the product's coefficient is sa; times 1 - x: -sa.
          if (lower_off ? sa > 0.0 : sa < 0.0) bits |= static_cast<unsigned char>(1 << (2 * side));
          else bits |= static_cast<unsigned char>(1 << (2 * side + 1));
        }
        if (bits && !mark_[i]) rows.push_back(i);
        mark_[i] |= bits;
      }
      work_ += p.A.end(r.y) - p.A.begin(r.y);
    }
    for (Index i : rows) {
      const unsigned char bits = mark_[i];
      mark_[i] = 0;
      const Index rb = R_.begin(i), re = R_.end(i);
      if (re - rb > kMaxRowLen) continue;
      for (int side = 0; side < 2; ++side) {
        for (int mult = 0; mult < 2; ++mult) {
          if (!(bits & (1 << (2 * side + mult)))) continue;
          if (!is_finite(mult == 0 ? lx : ux)) continue;
          const double sg = side == 0 ? 1.0 : -1.0;
          const double b = side == 0 ? p.row_ub[i] : -p.row_lb[i];
          // Coefficients of the cut  sum acc_j col_j <= rhs:
          //   (x - l)(sum a_j y_j - b) <= 0:   sum a_j (x y_j) - l sum a_j y_j - b x + b l <= 0
          //   (u - x)(sum a_j y_j - b) <= 0:   u sum a_j y_j - sum a_j (x y_j) - u b + b x <= 0
          double rhs = 0.0, err = 0.0;  // err: the rounding of the side, the estimators and the coefficients (see the top)
          bool ok = true;
          // Adds the product f g to the coefficient of column j / to the side.
          auto put = [&](Index j, double f, double g) {
            if (!in_acc_[j]) in_acc_[j] = 1, touched_.push_back(j);
            const double v = f * g, c0 = acc_[j];
            const double c1 = c0 + v;
            acc_err_[j] += product_error(f, g, v) + std::abs(exact::two_sum_err(c0, v, c1));
            acc_[j] = c1;
          };
          auto side_add = [&](double f, double g) {
            const double v = f * g;
            const double r1 = rhs + v;
            err += product_error(f, g, v) + std::abs(exact::two_sum_err(rhs, v, r1));
            rhs = r1;
          };
          for (Index k = rb; k < re && ok; ++k) {
            const Index y = R_.index[k];
            const double a = sg * R_.value[k];
            if (y == x) {
              // x x = x for a binary: times x the term is a x, times 1 - x it vanishes. Other squares: no cut.
              if (!xbin) ok = false;
              else if (mult == 0) put(x, a, 1.0);
              continue;
            }
            // Coefficient of the product x y in the cut: a or -a; a positive one needs a lower estimator.
            const double pc = mult == 0 ? a : -a;
            ProdRel e;
            ok = estimator(p, xv, x, y, pc < 0.0, &e);
            if (!ok) break;
            if (e.w >= 0) put(e.w, pc, e.cw);
            put(x, pc, e.cx);
            put(y, pc, e.cy);
            side_add(-pc, e.c0);
            err += std::abs(pc) * e.err;
            const double lin = mult == 0 ? -lx : ux;
            if (lin != 0.0) put(y, lin, a);
          }
          if (ok) {
            if (mult == 0) put(x, -b, 1.0), side_add(-b, lx);
            else put(x, b, 1.0), side_add(b, ux);
            double act = 0.0, norm = 0.0, big = 0.0;
            for (Index j : touched_) {
              act += acc_[j] * xv[j], norm += acc_[j] * acc_[j];
              if (acc_err_[j] > 0.0) err += acc_err_[j] * column_size(p, j);
              if (p.col_lb[j] < p.col_ub[j]) big = std::max(big, std::abs(acc_[j]));
            }
            err *= 1.0 + 1e-9;  // its own rounding
            const double rhs0 = rhs;
            if (err > 0.5e-10 * big) rhs = std::nextafter(rhs + err, kInf);
            if (norm > 0.0 && act - rhs > 1e-5 * std::max(1.0, std::sqrt(norm))) {
              Cut c;
              c.origin = "rlt";
              c.rhs = rhs;
              for (Index j : touched_) {
                if (acc_[j] != 0.0) c.idx.push_back(j), c.val.push_back(acc_[j]);
              }
              if (debug && !c.idx.empty()) {
                std::fprintf(stderr, "RLTRAW %a %a", rhs0, err);
                for (size_t k = 0; k < c.idx.size(); ++k) std::fprintf(stderr, " %d:%a", static_cast<int>(c.idx[k]), c.val[k]);
                std::fprintf(stderr, "\n");
              }
              if (!c.idx.empty()) out.push_back(std::move(c)), ++made;
            }
          }
          for (Index j : touched_) acc_[j] = 0.0, acc_err_[j] = 0.0, in_acc_[j] = 0;
          touched_.clear();
          work_ += 4 * (re - rb);
        }
      }
    }
    if (limited) xpos_[x] = -1;
  }
  static const bool show = std::getenv("MILP_RLT_STATS") != nullptr;
  if (show) {
    std::fprintf(stderr, "RLT: separate%s: start %lld, work %lld of %lld, %zu cuts, %.4fs\n", limited ? " within a limit" : "", built,
                 work_, budget, made, std::chrono::duration<double>(clock_now() - t0).count());
  }
  work_ += built;
}

}  // namespace

std::unique_ptr<Separator> make_rlt_separator() { return std::make_unique<RltSeparator>(); }

}  // namespace milp
