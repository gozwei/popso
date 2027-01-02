#include "milp/conic/infeasible.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/qp/qp_work.hpp"

namespace milp {

bool conic_infeas_enabled() {
  const char* e = std::getenv("MILP_CONIC_INFEAS");
  return !e || !*e || *e != '0';
}

const char* to_string(InfeasProof::Verdict v) {
  switch (v) {
    case InfeasProof::Proven: return "proven";
    case InfeasProof::Refuted: return "refuted by a point";
    case InfeasProof::Open: return "open";
  }
  return "?";
}

double ProofWork::on(const MipProblem& p) const {
  double entries = static_cast<double>(p.num_cols()) + static_cast<double>(p.A.nnz());
  for (const QuadRow& q : p.quad_rows) entries += static_cast<double>(q.idx.size() + q.qc.size());
  return std::max(least, per_entry * entries);
}

namespace {

// LPs at most: each after the first has the tangents at the last one's point. One nearly always settles it; planted models
// infeasible by 1e-4 to 1e-6 of their data took up to 101.
constexpr int kRounds = 200;
// A point that breaks no row by more than this (MipProblem::max_violation) refutes the claim.
constexpr double kPointTol = 1e-9;
// Tangents beside the certificate's own point, in each column: the slopes between them are combinations of theirs, so the
// LP can make the aggregated row's entry on a free column exactly 0. At distances that cost these shares of the claim.
constexpr double kShares[] = {1e-3, 1e-7};
// Above this many columns in a row with cross terms only the tangent at the point itself (each is dense in them).
constexpr size_t kAroundCols = 100;

// The least of these shares of the claim that, as squares added to a row's bounded columns, make it convex beyond doubt.
constexpr double kLiftShares[] = {1e-8, 1e-6, 1e-4, 1e-2};
// What the tests of convexity may take in one proof, in multiply-adds (an exact step of the elimination counts 8): about a
// second. Each test also stops at the proof's time limit. (Without either a row of 2,000 columns took 2.3 s a test, T-0856's
// review: a dense factorization whose last pivot is 0.)
constexpr double kConvexOps = 1e9;
// A bounded proof (ProofWork; MILP_OA_SIDE_EXACT=2, T-1326) takes its work once for the convexity tests (never above
// kConvexOps) and once for its LPs and the tangents they are given. Without a bound a chain of 4,097 columns that has a point
// took 200 LPs, the last with 600 tangents as long as the row: 3 s and 800 MB. A tangent counts this much per entry of its row
// (its sums without rounding error).
constexpr double kTangentWork = 50.0;
// ... and a row's matrix is written out up to this many values (18 MB): the lower triangle of 2,080 columns, the longest row
// with cross terms that the conic form takes without MILP_CONIC_SPARSE, so that none is too long there.
constexpr size_t kBoundedCells = 2'200'000;
// A tangent's slope on a free column at most this share of its largest slope is the rounding of the certificate's point.
// The LP's ratio test passes such an entry by (1e-9), and a ray that holds it proves nothing: its reduced cost there has a
// certain sign and no bound to meet (DualSimplex::lagrangian_safe). Such columns are taken out of the row (eliminate), and
// with them the free columns whose slope is at most kNear of the largest: the point is a few digits short of the row's least
// in them (a certificate within 1e-10; a chain of 500 columns had slopes of 1.5e-9 next to those of 1e-14).
constexpr double kNoise = 1e-9;
constexpr double kNear = 1e-6;
// The sets of such columns per row whose least eigenvalue is sought, and the smallest share of their least diagonal entry
// that is tried as that (by halves: six factorizations a set).
constexpr size_t kFloorSets = 8;
constexpr int kFloorBits = 48;
constexpr double kEps = std::numeric_limits<double>::epsilon();

double up(double v) { return std::nextafter(v, kInf); }

// What the tests of convexity may still take: multiply-adds (kConvexOps), and the clock.
struct Budget {
  const Timer* timer = nullptr;
  double limit = kInf;
  double ops = kConvexOps;
  // False once either is spent (with n more): the caller does nothing then, and no work is counted.
  bool take(double n) {
    ops -= n;
    if (!(ops >= 0.0) || (timer != nullptr && timer->elapsed() > limit)) return false;
    add_qp_work(static_cast<long long>(n));
    return true;
  }
};

// A symmetric k x k matrix S by rows. Whole: every entry. Else (bounded, prove_infeasible) its entries in a list, and of row i
// what lies between its first entry and the diagonal: an elimination in this order fills nothing outside that, so both tests
// below do the same arithmetic on it as on the whole matrix. A row whose list is short and whose rows are long all the same (a
// column that comes first and meets all others) may have only the list (too_long): `dominant` needs no more.
struct Quad {
  struct Entry {
    size_t i, j;  // j <= i
    double v;
  };
  size_t k = 0;
  bool whole = true;
  std::vector<double> v;
  std::vector<Entry> entries;       // not whole: sorted by i, then j; each pair once
  std::vector<size_t> first, base;  // not whole: row i's first column, and its place in v (one place a row at least: base >= first)

  double* row(size_t i) { return v.data() + (whole ? i * k : base[i] - first[i]); }  // row(i)[j]: entry (i, j), start(i) <= j <= i
  const double* row(size_t i) const { return v.data() + (whole ? i * k : base[i] - first[i]); }
  size_t start(size_t i) const { return whole ? 0 : first[i]; }
  bool too_long() const { return !whole && v.empty() && k > 0; }
};

// x'(S + diag(lift))x >= 0 for every x, proven. Scaled by powers of two to a diagonal near 1 and less a shift that outweighs
// the rounding of its own factorization, the matrix has a Cholesky factor (Rump 2006: a
// shift of about (k + 1) eps / 2 times the trace is enough; this one is eight times that). A matrix that is only just
// semidefinite, as a sum of fewer squares than columns is, does not pass without a lift. Left of a row's first entry its
// factor is 0 as well (no fill outside the profile), so those terms are skipped: they are exact zeros, and a chain's row of
// any length takes a few operations a column.
bool proven_convex(Quad S, const std::vector<double>& lift, Budget& budget) {
  const size_t k = lift.size();
  if (S.too_long()) return false;
  std::vector<double> scale(k);
  std::vector<size_t> first(k);
  double trace = 0.0;
  for (size_t i = 0; i < k; ++i) {
    double* row = S.row(i);
    const double d = row[i] + lift[i];
    if (!(d > 0.0) || !std::isfinite(d)) return false;
    scale[i] = std::ldexp(1.0, -std::ilogb(d) / 2);
    row[i] = d * scale[i] * scale[i];
    trace += row[i];
    first[i] = i;
    for (size_t j = S.start(i); j < i; ++j) {
      if (row[j] != 0.0) {
        first[i] = j;
        break;
      }
    }
  }
  if (!budget.take(S.whole ? 0.5 * static_cast<double>(k) * static_cast<double>(k) : static_cast<double>(S.v.size()))) return false;
  const double shift = 4.0 * static_cast<double>(k + 3) * kEps * trace;
  for (size_t i = 0; i < k; ++i) {
    double* row = S.row(i);
    double ops = static_cast<double>(i - first[i]);
    for (size_t j = first[i]; j < i; ++j) {
      const double* other = S.row(j);
      double s = row[j] * scale[i] * scale[j];
      const size_t t0 = std::max(first[i], first[j]);
      for (size_t t = t0; t < j; ++t) s -= row[t] * other[t];
      row[j] = s / other[j];
      ops += static_cast<double>(j - std::min(j, t0));
    }
    double d = row[i] - shift;
    for (size_t t = first[i]; t < i; ++t) d -= row[t] * row[t];
    if (!(d > 0.0) || !std::isfinite(d)) return false;
    row[i] = std::sqrt(d);
    if (!budget.take(ops)) return false;
  }
  return true;
}

// The sign of the sum of v without rounding (Shewchuk 1997: Grow-Expansion with zero elimination; the parts do not overlap,
// so the largest has the sum's sign). False where a part is no finite double.
bool exact_sign(const std::vector<double>& v, std::vector<double>& parts, int& sign) {
  parts.clear();
  for (const double a : v) {
    double q = a;
    size_t n = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      const double p = parts[i], s = q + p, z = s - q, e = (q - (s - z)) + (p - z);
      if (e != 0.0) parts[n++] = e;
      q = s;
    }
    if (!std::isfinite(q)) return false;
    parts.resize(n);
    if (q != 0.0) parts.push_back(q);
  }
  sign = parts.empty() ? 0 : parts.back() > 0.0 ? 1 : -1;
  return true;
}

// x'Sx >= 0 for every x because each diagonal entry is at least the sum of its row's other entries' sizes (Gershgorin),
// compared without rounding. A weighted chain sum w_i (x_i - x_i+1)^2 is such a matrix, of any length and weights, where
// the minors of the exact elimination outgrow the doubles (T-0856's review: k = 20, weights 1 to 9).
bool dominant(const Quad& S, Budget& budget) {
  const size_t k = S.k;
  std::vector<double> terms, parts;
  int sign = 0;
  if (!S.whole) {  // from the entries: each off the diagonal is in two rows
    if (!budget.take(static_cast<double>(k + 2 * S.entries.size()))) return false;
    std::vector<std::vector<double>> row(k, std::vector<double>(1, 0.0));
    for (const Quad::Entry& e : S.entries) {
      if (e.i == e.j) {
        row[e.i][0] = e.v;
      } else if (e.v != 0.0) {
        row[e.i].push_back(-std::abs(e.v)), row[e.j].push_back(-std::abs(e.v));
      }
    }
    for (const std::vector<double>& t : row) {
      if (!exact_sign(t, parts, sign) || sign < 0) return false;
    }
    return true;
  }
  if (!budget.take(static_cast<double>(k) * static_cast<double>(k))) return false;
  for (size_t i = 0; i < k; ++i) {
    const double* row = S.row(i);
    terms.assign(1, row[i]);
    for (size_t j = 0; j < k; ++j) {
      if (j != i && row[j] != 0.0) terms.push_back(-std::abs(row[j]));
    }
    if (!exact_sign(terms, parts, sign) || sign < 0) return false;
  }
  return true;
}

// a b - c d in out, if the doubles show that it is one.
bool exact_minor(double a, double b, double c, double d, double& out) {
  // (far from the ends of the range, where a product's rounding error is a double as well)
  const auto sound = [](double v, double x, double y) {
    return x == 0.0 || y == 0.0 || (std::abs(v) > 0x1p-800 && std::abs(v) < 0x1p800);
  };
  const double p = a * b, q = c * d;
  if (!sound(p, a, b) || !sound(q, c, d) || std::fma(a, b, -p) != std::fma(c, d, -q)) return false;
  out = p - q;
  const double z = p - out;
  return (p - (out + z)) + (z - q) == 0.0;
}

// x'Sx >= 0 for every x, decided without rounding: fraction-free elimination (Bareiss), whose entries are minors of S. What
// proven_convex cannot see: a sum of fewer squares than columns, such as (x + 2 y)^2, with coefficients of few digits.
// False: not convex, an entry that is no double, or the budget spent. A sum of r squares takes about r k^2 / 2 steps (the
// minors of a larger order are 0, and a zero pivot's column is only looked at), so a rank-1 row of thousands of columns passes.
bool exactly_convex(Quad S, Budget& budget) {
  const size_t k = S.k;
  if (S.too_long()) return false;
  const auto in_column = [&](size_t i, size_t t) { return t < S.start(i) ? 0.0 : S.row(i)[t]; };
  double last = 1.0;
  for (size_t t = 0; t < k; ++t) {
    const double pivot = S.row(t)[t];
    if (!(pivot >= 0.0)) return false;
    const double rest = static_cast<double>(k - t - 1);
    if (pivot == 0.0) {  // semidefinite only if the column has nothing left in it
      if (!budget.take(rest)) return false;
      for (size_t i = t + 1; i < k; ++i) {
        if (in_column(i, t) != 0.0) return false;
      }
      continue;
    }
    double ops = 4.0 * rest * (rest + 1.0);
    if (!S.whole) {
      ops = rest;
      for (size_t i = t + 1; i < k; ++i) ops += 8.0 * static_cast<double>(i + 1 - std::max(t + 1, S.start(i)));
    }
    if (!budget.take(ops)) return false;
    for (size_t i = t + 1; i < k; ++i) {
      double* row = S.row(i);
      const double under = in_column(i, t);
      for (size_t j = std::max(t + 1, S.start(i)); j <= i; ++j) {
        double v = 0.0;
        if (!exact_minor(pivot, row[j], under, in_column(j, t), v)) return false;
        const double w = v / last;
        if (v != 0.0 && (!(std::abs(v) > 0x1p-800) || std::fma(w, last, -v) != 0.0)) return false;
        row[j] = w;
      }
    }
    last = pivot;
  }
  return true;
}

class Prover {
 public:
  Prover(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const std::vector<double>& z, const ProofWork& most)
      : p_(p), cp_(cp), map_(map), z_(z), bounded_(most.bounded()) {
    if (!bounded_) return;
    most_ = most.on(p);
    budget_.ops = std::min(kConvexOps, most_);
  }

  InfeasProof run(double time_limit, double feas_tol) {
    InfeasProof out;
    const Timer& timer = timer_;
    budget_.timer = &timer_;
    budget_.limit = time_limit;
    // Products (spatial branching) are left out, as conic_relaxation leaves them: rows and bounds without them have every
    // point of the model, so their proof is the model's. A point that refutes holds them too (max_violation).
    if (static_cast<Index>(z_.size()) != cp_.G.num_minor) return out;
    build();
    DualSimplex lp;
    {
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < p_.num_cols(); ++j) {
        for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) J.push_back(j), I.push_back(p_.A.index[k]), V.push_back(p_.A.value[k]);
      }
      const Index m = p_.num_rows();
      for (size_t r = 0; r < rhs_.size(); ++r) {
        for (Index k = start_[r]; k < start_[r + 1]; ++k) {
          J.push_back(index_[k]), I.push_back(m + static_cast<Index>(r)), V.push_back(value_[k]);
        }
      }
      std::vector<double> rl(p_.row_lb), ru(p_.row_ub);
      rl.insert(rl.end(), lhs_.begin(), lhs_.end());
      ru.insert(ru.end(), rhs_.begin(), rhs_.end());
      const Index cols = static_cast<Index>(lb_.size()), rows = static_cast<Index>(ru.size());
      lp.load(SparseMatrix::from_triplets(cols, rows, J, I, V), std::vector<double>(lb_.size(), 0.0), lb_, ub_, rl, ru);
    }
    while (out.rounds < kRounds && !spent(static_cast<double>(lp.work()))) {
      if (bounded_) lp.set_node_cap(static_cast<long long>(most_ - tangents_), false);
      LpOptions o;
      o.tol.primal_feas = feas_tol;
      o.time_limit = time_limit - timer.elapsed();
      if (!(o.time_limit > 0.0)) return out;
      ++out.rounds;
      LpStatus st = lp.solve(o);
      if (st == LpStatus::NumericalError) {
        lp.reset_basis();
        o.perturb = false;
        o.time_limit = time_limit - timer.elapsed();
        if (!(o.time_limit > 0.0)) return out;
        st = lp.solve(o);
      }
      if (st == LpStatus::Infeasible) {
        out.verdict = InfeasProof::Proven;
        return out;
      }
      if (st != LpStatus::Optimal) {
        out.spent = lp.capped();
        return out;
      }
      const std::vector<double> x = lp.col_values();
      std::vector<double> point(x.begin(), x.begin() + p_.num_cols());
      if (satisfied(point)) {
        out.verdict = InfeasProof::Refuted;
        out.x = std::move(point);
        return out;
      }
      clear_rows();
      for (const Row& r : rows_) cut_at(r, x);
      if (rhs_.empty()) {
        out.spent = budget_.ops < 0.0 || spent(0.0);
        return out;
      }
      lp.add_rows(static_cast<Index>(rhs_.size()), start_, index_, value_, lhs_, rhs_);
    }
    out.spent = out.rounds < kRounds;
    return out;
  }

 private:
  // A column's square d x^2 <= w (w a column of the LP) of a row without cross terms.
  struct Square {
    Index x, w;
    double d;
    double at;  // the certificate's point
  };
  // A cone's member v (a column, v = a_m x + b_m) over the head s (a column): v^2 / s <= w.
  struct Member {
    Index v, w;
  };
  struct Row {
    const QuadRow* q = nullptr;
    double sign = 1.0;
    std::vector<Square> squares;
    std::vector<Member> members;
    Index head = -1;
    std::vector<Index> cols;   // a row with cross terms: its quadratic part's columns
    std::vector<double> at;    // ... the certificate's point in them (a fixed column's value there)
    std::vector<double> lift;  // ... and the squares that make the row convex beyond doubt (0 on unbounded columns)
    bool pin = false;          // ... and its fixed columns at their values in every tangent (lift)
    mutable std::map<std::vector<Index>, double> floors;  // ... the least eigenvalues of S over sets of free columns (floor_of)
  };

  bool fixed(Index j) const { return p_.col_lb[j] == p_.col_ub[j]; }

  // A bounded proof has nothing left, with `more` units beside its tangents'.
  bool spent(double more) const { return bounded_ && (tangents_ + more >= most_ || timer_.elapsed() > budget_.limit); }

  void clear_rows() {
    start_.assign(1, 0);
    index_.clear(), value_.clear(), lhs_.clear(), rhs_.clear();
  }
  void entry(Index j, double v) {
    if (v != 0.0) index_.push_back(j), value_.push_back(v);
  }
  void end_row(double lo, double hi) {
    start_.push_back(static_cast<Index>(index_.size()));
    lhs_.push_back(lo), rhs_.push_back(hi);
  }
  Index new_col(double lo, double hi) {
    lb_.push_back(lo), ub_.push_back(hi);
    return static_cast<Index>(lb_.size()) - 1;
  }

  bool satisfied(const std::vector<double>& x) const {
    // The objective's epigraph row says nothing about feasibility; its column may be anywhere.
    double lin = 0.0;
    p_.max_violation(x, nullptr, &lin);
    for (const QuadRow& q : p_.quad_rows) {
      if (q.epigraph < 0) lin = std::max(lin, q.violation(x.data()));
    }
    return lin <= kPointTol;
  }

  // slope x - w <= slope^2 / (4 d): the tangent of d x^2 with this slope, exact for any double. Of 24 bits, so that the LP's
  // combinations cancel on a free column (with full ones 133 of 5,262 small models over free columns ended without a ray, else 5).
  void square_cut(const Square& s, double at) {
    const double full = 2.0 * s.d * at;
    if (!(std::abs(full) <= std::numeric_limits<float>::max())) return;  // (a float's range: the cast is undefined outside it)
    const double slope = static_cast<double>(static_cast<float>(full)), side = slope * slope / (4.0 * s.d);
    if (!std::isfinite(side)) return;
    entry(s.x, slope), entry(s.w, -1.0);
    end_row(-kInf, side * (1.0 + 8.0 * kEps));
  }

  // 2 t v - t^2 s - w <= 0, from (v - t s)^2 >= 0 and s >= 0: exact for a t of 24 bits.
  void member_cut(const Member& m, Index head, double t) {
    if (!(std::abs(t) <= std::numeric_limits<float>::max())) return;
    t = static_cast<double>(static_cast<float>(t));
    if (!std::isfinite(t)) return;
    entry(m.v, 2.0 * t), entry(head, -t * t), entry(m.w, -1.0);
    end_row(-kInf, 0.0);
  }

  // The farthest that column j can be from v; infinite without both bounds.
  double reach(Index j, double v) const {
    if (!is_finite(p_.col_lb[j]) || !is_finite(p_.col_ub[j])) return kInf;
    return up(std::max(std::abs(p_.col_lb[j] - v), std::abs(p_.col_ub[j] - v)));
  }

  // S (sign times the row's quadratic part, symmetric) over the sorted columns cols; false where a term in several parts sums
  // to no double.
  bool matrix(const Row& r, const std::vector<Index>& cols, Quad& S) const {
    const QuadRow& q = *r.q;
    const size_t k = S.k = cols.size();
    S.whole = !bounded_;
    if (bounded_) return listed(r, cols, S);
    S.v.assign(k * k, 0.0);
    for (size_t t = 0; t < q.qc.size(); ++t) {
      const auto a = std::lower_bound(cols.begin(), cols.end(), q.qi[t]), b = std::lower_bound(cols.begin(), cols.end(), q.qj[t]);
      if (a == cols.end() || *a != q.qi[t] || b == cols.end() || *b != q.qj[t]) continue;
      const size_t i = static_cast<size_t>(a - cols.begin()), j = static_cast<size_t>(b - cols.begin());
      const double c = r.sign * q.qc[t] * (i == j ? 1.0 : 0.5);
      ExactSum s(S.v[i * k + j]);
      s.add(c);
      if (s.value_error() != 0.0) return false;
      S.v[i * k + j] = S.v[j * k + i] = s.value();
    }
    return true;
  }

  // ... as the list of its entries (their parts added in the same order), and its rows written out where they are short enough.
  bool listed(const Row& r, const std::vector<Index>& cols, Quad& S) const {
    const QuadRow& q = *r.q;
    std::vector<Quad::Entry>& list = S.entries;
    S.v.clear(), list.clear();
    for (size_t t = 0; t < q.qc.size(); ++t) {
      const auto a = std::lower_bound(cols.begin(), cols.end(), q.qi[t]), b = std::lower_bound(cols.begin(), cols.end(), q.qj[t]);
      if (a == cols.end() || *a != q.qi[t] || b == cols.end() || *b != q.qj[t]) continue;
      const size_t i = static_cast<size_t>(a - cols.begin()), j = static_cast<size_t>(b - cols.begin());
      list.push_back({std::max(i, j), std::min(i, j), r.sign * q.qc[t] * (i == j ? 1.0 : 0.5)});
    }
    std::stable_sort(list.begin(), list.end(),
                     [](const Quad::Entry& a, const Quad::Entry& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; });
    size_t n = 0;
    for (size_t t = 0; t < list.size(); ++t) {
      const Quad::Entry e = list[t];
      if (n == 0 || list[n - 1].i != e.i || list[n - 1].j != e.j) {
        list[n++] = e;
        continue;
      }
      ExactSum s(list[n - 1].v);
      s.add(e.v);
      if (s.value_error() != 0.0) return false;
      list[n - 1].v = s.value();
    }
    list.resize(n);
    S.first.resize(S.k), S.base.resize(S.k);
    for (size_t i = 0; i < S.k; ++i) S.first[i] = i;
    for (const Quad::Entry& e : list) S.first[e.i] = std::min(S.first[e.i], e.j);
    size_t cells = 0;
    for (size_t i = 0; i < S.k; ++i) S.base[i] = cells, cells += i + 1 - S.first[i];
    if (cells > kBoundedCells) return true;  // (too_long)
    S.v.assign(cells, 0.0);
    for (const Quad::Entry& e : list) S.row(e.i)[e.j] = e.v;
    return true;
  }

  // Rows count as convex within a tolerance (relaxation.cpp, check_convexity), and a tangent of one that is not cuts off points
  // of it: of x^2 - 2 x y + 0.9999999 y^2 <= -5 the point (1e4, 1e4). r.lift is what has to be added to S for a proof that it
  // is convex, on columns with two bounds only; tangent() pays for it. False: more than the claim could pay for. Where S is
  // not convex beyond doubt and the row has fixed columns, they are at their values in every tangent (r.pin): x - pt is 0
  // there, and only the other columns' block of S has to be convex (with them in, their lift was infinite: their reach is 0;
  // T-0856's review, chain-20-b-2). Not before: the certificate's point of a chain is known up to a shift of all its columns,
  // and one of them moved alone leaves a tangent far from the row's least point.
  bool lift(Row& r, double lambda) {
    const size_t k = r.cols.size();
    r.lift.assign(k, 0.0);
    std::vector<size_t> live;  // positions in r.cols of the columns that are not fixed
    std::vector<Index> cols;
    for (size_t i = 0; i < k; ++i) {
      if (!fixed(r.cols[i])) live.push_back(i), cols.push_back(r.cols[i]);
    }
    Quad S;
    if (!matrix(r, r.cols, S)) return false;
    std::vector<double> lift(k, 0.0);
    if (dominant(S, budget_) || proven_convex(S, lift, budget_) || exactly_convex(S, budget_)) return true;
    const size_t m = live.size();
    if (m < k) {
      r.pin = true;
      for (size_t i = 0; i < k; ++i) {
        if (fixed(r.cols[i])) r.at[i] = p_.col_lb[r.cols[i]];
      }
      if (m == 0) return true;
      if (!matrix(r, cols, S)) return false;
      lift.assign(m, 0.0);
      if (dominant(S, budget_) || proven_convex(S, lift, budget_) || exactly_convex(S, budget_)) return true;
    }
    std::vector<double> far(m);
    size_t bounded = 0;
    for (size_t i = 0; i < m; ++i) far[i] = reach(cols[i], r.at[live[i]]), bounded += std::isfinite(far[i]);
    if (bounded == 0 || !(lambda > 0.0)) return false;
    for (const double share : kLiftShares) {
      for (size_t i = 0; i < m; ++i) {
        if (std::isfinite(far[i])) lift[i] = share / (static_cast<double>(bounded) * lambda * far[i] * far[i]);
      }
      if (proven_convex(S, lift, budget_)) {
        for (size_t i = 0; i < m; ++i) r.lift[live[i]] = lift[i];
        return true;
      }
    }
    return false;
  }

  // A number at most the least eigenvalue of S over the free columns N (sorted), proven: S less it on the diagonal factors
  // (proven_convex); 0 where none is found. At most kFloorSets sets per row.
  double floor_of(const Row& r, const std::vector<Index>& N) {
    if (const auto it = r.floors.find(N); it != r.floors.end()) return it->second;
    if (r.floors.size() >= kFloorSets) return 0.0;
    double& mu = r.floors[N];
    mu = 0.0;
    Quad S;
    if (!matrix(r, N, S) || S.too_long()) return mu;
    const size_t k = N.size();
    double least = kInf;
    for (size_t i = 0; i < k; ++i) least = std::min(least, S.row(i)[i]);
    if (!(least > 0.0) || !std::isfinite(least)) return mu;
    // least 2^-t for the least t that passes, by halves (t = 0 does not: S less its least diagonal entry has a zero there).
    const auto passes = [&](int t) { return proven_convex(S, std::vector<double>(k, -std::ldexp(least, -t)), budget_); };
    int pass = kFloorBits, fail = 0;
    if (!passes(pass)) return mu;
    while (pass - fail > 1) {
      const int mid = (pass + fail) / 2;
      (passes(mid) ? pass : fail) = mid;
    }
    return mu = std::ldexp(least, -pass);
  }

  // At the certificate's point a tangent's slopes on the free columns where the row is least are the rounding of its point (a
  // chain's inner columns: slope 0, a sum of exact products a few units in its 16th digit). The LP passes such entries
  // (kNoise), and its ray then has a reduced cost of certain sign and no bound on such a column: no proof (a chain of 15
  // columns, T-0856's review). They are taken out. With G the row's slopes at y, N those columns and R the others, F the row's
  // function (a'x + x'Sx), and mu at most the least eigenvalue of S over N, the least of F over x_N gives, for every x,
  //   F(x) >= F(y) - lost - G_N' S_NN^-1 G_N / 4 + (G_R - D)'(x_R - y_R),   D = S_RN S_NN^-1 G_N
  // (S + lift is semidefinite and the lift is 0 on free columns, so the Schur complement left over x_R is too), where
  // G_N' S_NN^-1 G_N <= |G_N|^2 / mu and |D_j| <= |S_jN| |G_N| / mu. A slope known within u_j (D_j and its rounding) is paid
  // for over the column's bounds: u_j times its reach with two; with one, the slope moved by u_j to the side that bound makes
  // safe, and the move paid for from y_j to the bound. Not kCleared: no such slope (kClean), or no floor over N or a free
  // column in R whose slope is uncertain (kNoisy: as the tangents around a point move a free column next to N); the row is
  // then the plain tangent.
  enum class Noise { kClean, kCleared, kNoisy };
  Noise eliminate(const Row& r, const std::map<Index, double>& x, const std::map<Index, ExactSum>& coef,
                  const std::map<Index, double>& sizes, double lost) {
    const QuadRow& q = *r.q;
    const double terms = static_cast<double>(q.qc.size() + q.idx.size() + 4);
    const double second = 16.0 * terms * kEps * kEps;  // (a sum's own second-order error, per unit of its terms' sizes)
    double top = 0.0;
    for (const auto& [j, e] : coef) top = std::max(top, std::abs(e.value()));
    std::vector<Index> N;
    bool noise = false;
    for (const auto& [j, e] : coef) {
      if (x.count(j) == 0 || is_finite(p_.col_lb[j]) || is_finite(p_.col_ub[j]) || !(std::abs(e.value()) <= kNear * top)) continue;
      N.push_back(j);
      noise = noise || ((e.value() != 0.0 || e.value_error() != 0.0) && std::abs(e.value()) <= kNoise * top);
    }
    if (!noise) return Noise::kClean;
    const double mu = floor_of(r, N);
    if (!(mu > 0.0)) return Noise::kNoisy;
    double g2 = 0.0;  // |G_N|^2, rounded up
    for (const Index j : N) {
      const ExactSum& e = coef.at(j);
      const double g = up(up(std::abs(e.value()) + std::abs(e.value_error())) + up(second * sizes.at(j)));
      g2 = up(g2 + up(g * g));
    }
    const double g = up(std::sqrt(g2));
    const auto in_n = [&](Index j) { return std::binary_search(N.begin(), N.end(), j); };
    std::map<Index, double> tie;  // |S_jN| for j in R, as a 1-norm (no less than the 2-norm)
    for (size_t t = 0; t < q.qc.size(); ++t) {
      const bool a = in_n(q.qi[t]), b = in_n(q.qj[t]);
      if (a != b) tie[a ? q.qj[t] : q.qi[t]] += std::abs(0.5 * q.qc[t]);
    }
    ExactSum side(r.sign > 0.0 ? q.hi : -q.lo);  // hi - F(y) + sum_R c_j y_j (y_j = 0 off the quadratic part)
    double size = std::abs(side.value());
    for (size_t k = 0; k < q.idx.size(); ++k) {
      if (const auto it = x.find(q.idx[k]); it != x.end()) {
        side.add_product(-r.sign * q.val[k], it->second);
        size += std::abs(q.val[k] * it->second);
      }
    }
    for (size_t k = 0; k < q.qc.size(); ++k) {
      const double c = r.sign * q.qc[k], xi = x.at(q.qi[k]), xj = x.at(q.qj[k]);
      side.add_product(-c, xi, xj);
      size += std::abs(c * xi * xj);
    }
    double paid = up(up(g2 / (4.0 * mu)) + lost);
    const size_t first = index_.size();
    for (const auto& [j, e] : coef) {
      if (in_n(j)) continue;
      const auto it = x.find(j);
      const auto t = tie.find(j);
      const double y = it == x.end() ? 0.0 : it->second, lo = p_.col_lb[j], hi = p_.col_ub[j];
      const double d = t == tie.end() ? 0.0 : up(up(up(t->second * (1.0 + terms * kEps)) * g) / mu);
      const double u = d + std::abs(e.value_error()) == 0.0 ? 0.0 : up(d + std::abs(e.value_error()));
      double c = e.value();
      if (u > 0.0) {
        if (is_finite(lo) && is_finite(hi)) {
          paid = up(paid + up(u * reach(j, y)));
        } else if (is_finite(lo) || is_finite(hi)) {
          const double moved = is_finite(lo) ? std::nextafter(c - u, -kInf) : std::nextafter(c + u, kInf);
          const double off = up(up(std::abs(c - moved)) + u);
          paid = up(paid + up(off * std::max(0.0, is_finite(lo) ? y - lo : hi - y)));
          c = moved;
        } else {
          index_.resize(first), value_.resize(first);
          return Noise::kNoisy;
        }
      }
      entry(j, c);
      side.add_product(c, y);
      size += std::abs(c * y) + std::abs(c);
    }
    const double hi = up(up(side.value()) + up(paid + second * size));
    if (!std::isfinite(hi) || !std::isfinite(size)) {
      index_.resize(first), value_.resize(first);
      return Noise::kNoisy;
    }
    end_row(-kInf, hi);
    return Noise::kCleared;
  }

  // The tangent of a row with cross terms at the point pt of its quadratic columns: (a + 2 S pt) x <= hi + pt'S pt, its sums
  // without rounding error; what the coefficients lose when they are rounded, over the columns' bounds, is added to the
  // side (on an infinite side over the distance to the point: a ray is no less tolerant of a free column's rounding), and
  // so is the most that the row's lift can be there: -(x - pt)'S(x - pt) <= sum lift_i (x_i - pt_i)^2. A fixed column is at
  // its value (lift). A tangent that only helps (extra: those around the certificate's point) is left out where the rounding's
  // slopes on free columns stay in it (eliminate): the LP's ray may take it instead of the one at the point, and prove nothing.
  void tangent(const Row& r, std::vector<double> pt, bool extra = false) {
    const QuadRow& q = *r.q;
    if (bounded_) {
      if (spent(extra ? 0.5 * most_ : 0.0)) return;  // (those around the certificate's point leave the LPs half)
      const double work = kTangentWork * static_cast<double>(q.idx.size() + q.qc.size());
      tangents_ += work;
      add_qp_work(static_cast<long long>(work));
    }
    for (size_t i = 0; r.pin && i < r.cols.size(); ++i) {
      if (fixed(r.cols[i])) pt[i] = p_.col_lb[r.cols[i]];
    }
    std::map<Index, ExactSum> coef;
    std::map<Index, double> sizes;  // the sizes of each coefficient's terms
    const auto at = [&](Index j) -> ExactSum& { return coef.try_emplace(j, 0.0).first->second; };
    std::map<Index, double> x;
    for (size_t i = 0; i < r.cols.size(); ++i) x[r.cols[i]] = pt[i];
    for (size_t k = 0; k < q.idx.size(); ++k) at(q.idx[k]).add(r.sign * q.val[k]), sizes[q.idx[k]] += std::abs(q.val[k]);
    ExactSum side(r.sign > 0.0 ? q.hi : -q.lo);
    double size = 0.0;
    for (size_t k = 0; k < q.qc.size(); ++k) {
      const double c = r.sign * q.qc[k], xi = x[q.qi[k]], xj = x[q.qj[k]];
      at(q.qi[k]).add_product(c, xj);
      at(q.qj[k]).add_product(c, xi);
      sizes[q.qi[k]] += std::abs(c * xj), sizes[q.qj[k]] += std::abs(c * xi);
      side.add_product(c, xi, xj);
      size += std::abs(c * xi * xj);
    }
    double lost = 0.0;
    for (size_t i = 0; i < r.cols.size(); ++i) {
      if (r.lift[i] == 0.0) continue;
      const double far = reach(r.cols[i], pt[i]);
      lost += r.lift[i] * far * far;
    }
    lost *= 1.0 + static_cast<double>(r.cols.size() + 8) * kEps;
    const Noise noise = eliminate(r, x, coef, sizes, lost);
    if (noise == Noise::kCleared || (noise == Noise::kNoisy && extra)) return;
    const size_t first = index_.size();
    for (const auto& [j, e] : coef) {
      const double v = e.value(), miss = std::abs(e.value_error());
      if (miss > 0.0) {
        const auto it = x.find(j);
        const double far = 4.0 * (it == x.end() ? 1.0 : std::abs(it->second));
        lost += miss * std::max(is_finite(p_.col_lb[j]) ? std::abs(p_.col_lb[j]) : far,
                                is_finite(p_.col_ub[j]) ? std::abs(p_.col_ub[j]) : far);
      }
      entry(j, v);
      size += std::abs(v);
    }
    // (The sums' own second-order error: below eps^2 times their terms and count.)
    const double hi = up(up(side.value()) + up(lost + 16.0 * static_cast<double>(q.qc.size() + 4) * kEps * kEps * size));
    if (!std::isfinite(hi) || !std::isfinite(size)) {
      index_.resize(first), value_.resize(first);
      return;
    }
    end_row(-kInf, hi);
  }

  // The rows that every LP has, and the tangents at the certificate's point.
  void build() {
    clear_rows();
    lb_ = p_.col_lb, ub_ = p_.col_ub;
    const SparseMatrix Gt = cp_.G.transpose();
    Index off = cp_.l;
    for (size_t c = 0; c < cp_.cones.size(); ++c) {
      const Index size = cp_.cones[c];
      Row r;
      r.q = &p_.quad_rows[map_.cone_quad[c]];
      r.sign = map_.cone_dir[c];
      if (map_.cone_norm[c]) build_cone(r, off, size);
      else build_row(r, Gt, off, size);
      rows_.push_back(std::move(r));
      off += size;
    }
  }

  // ||(sqrt(gamma), a_m x + b_m)|| <= h x + h0 as s = h x + h0 >= sum_m w_m, w_m >= v_m^2 / s. The certificate's
  // z0 s + sum z_m v_m >= 0 is a multiple of the sum of the members' cuts at the t with t_m / (1 + |t|^2) = -z_m / (2 z0).
  void build_cone(Row& r, Index off, Index size) {
    const QuadRow& q = *r.q;
    // (The form is computed from the row. Every point of the row is in the cone with this much more on the head: the slack of
    // the constant, sqrt(s^2 + e) <= s + sqrt(e), and the rounding of the shifts and of the coefficients near the apex. Far
    // from it the coefficients' rounding is a share of s: the 16 eps below.)
    double more = std::abs(q.cone_h0);
    for (const double b : q.cone_b) more += std::abs(b);
    more = up(std::sqrt(q.cone_slack)) + 16.0 * kEps * more;
    r.head = new_col(0.0, kInf);
    entry(r.head, 1.0);
    for (const auto& [j, h] : q.cone_h) entry(j, -h);
    end_row(q.cone_h0, up(q.cone_h0 + more));
    if (q.cone_gamma > 0.0) {
      const double g = std::nextafter(std::sqrt(q.cone_gamma), 0.0);
      r.members.push_back({new_col(g, g), new_col(0.0, kInf)});
    }
    for (size_t m = 0; m < q.cone_a.size(); ++m) {
      const Index v = new_col(-kInf, kInf);
      entry(v, 1.0);
      for (const auto& [j, a] : q.cone_a[m]) entry(j, -a);
      end_row(q.cone_b[m], q.cone_b[m]);
      r.members.push_back({v, new_col(0.0, kInf)});
    }
    for (const Member& m : r.members) entry(m.w, 1.0);
    entry(r.head, -(1.0 + 16.0 * kEps));
    end_row(-kInf, 0.0);
    double tail = 0.0;
    for (Index i = 1; i < size; ++i) tail += z_[off + i] * z_[off + i];
    tail = std::sqrt(tail);
    const double rho = z_[off] > 0.0 ? std::min(1.0, tail / z_[off]) : 1.0;
    const double norm = rho / (1.0 + std::sqrt(1.0 - rho * rho));
    for (size_t m = 0; m < r.members.size() && static_cast<Index>(m) + 1 < size; ++m) {
      const double t = tail > 0.0 ? -z_[off + 1 + static_cast<Index>(m)] / tail * norm : 0.0;
      member_cut(r.members[m], r.head, t);
      for (const double d : {1e-2, 1e-5}) {
        member_cut(r.members[m], r.head, t + d);
        member_cut(r.members[m], r.head, t - d);
      }
    }
  }

  // a'x + x'Sx <= hi: the certificate's multiplier is l = (z0 + z1) / 2, its point F p = -z_r / (2 l) (S = F'F).
  void build_row(Row& r, const SparseMatrix& Gt, Index off, Index size) {
    const QuadRow& q = *r.q;
    const double lambda = 0.5 * (z_[off] + z_[off + 1]);
    std::map<Index, double> p;
    bool cross = false;
    for (size_t k = 0; k < q.qc.size(); ++k) cross = cross || q.qi[k] != q.qj[k];
    for (size_t k = 0; k < q.qc.size(); ++k) p.try_emplace(q.qi[k], 0.0), p.try_emplace(q.qj[k], 0.0);
    // From the last row of F to the first: each has its pivot column and zeros at the earlier rows' pivots; the columns
    // that are no pivots stay at 0.
    std::map<Index, char> seen;
    for (Index i = off + size - 1; lambda > 0.0 && i >= off + 2; --i) {
      double s = -z_[i] / (2.0 * lambda), big = 0.0;
      Index pivot = -1;
      for (Index k = Gt.begin(i); k < Gt.end(i); ++k) {
        const Index j = Gt.index[k];
        const double f = -Gt.value[k];
        if (!seen.count(j) && std::abs(f) > std::abs(big)) pivot = j, big = f;
        s -= f * p[j];
      }
      for (Index k = Gt.begin(i); k < Gt.end(i); ++k) seen[Gt.index[k]] = 1;
      if (pivot >= 0 && std::isfinite(s / big)) p[pivot] = s / big;
    }
    // The distance at which a column's tangents cost a share of the claim (which is 1 in the certificate's units).
    const auto distance = [&](double share, double d) {
      const double v = std::sqrt(share / (static_cast<double>(p.size()) * lambda * d));
      return lambda > 0.0 && std::isfinite(v) ? v : share;
    };
    if (!cross) {
      std::map<Index, ExactSum> diag;
      for (size_t k = 0; k < q.qc.size(); ++k) diag.try_emplace(q.qi[k], 0.0).first->second.add(r.sign * q.qc[k]);
      // (Each rounded down: a smaller square is a weaker row.)
      const auto below = [](const ExactSum& e) { return e.value_error() < 0.0 ? std::nextafter(e.value(), -kInf) : e.value(); };
      // A negative term within the convexity tolerance: the most it gives over the column's bounds goes to the side; without
      // them the row says nothing here.
      double given = 0.0;
      for (const auto& [j, e] : diag) {
        const double d = below(e), far = d < 0.0 ? reach(j, 0.0) : 0.0;
        if (d < 0.0) given += -d * far * far;
      }
      if (!std::isfinite(given)) return;
      for (const auto& [j, e] : diag) {
        if (const double d = below(e); d > 0.0) r.squares.push_back({j, new_col(0.0, kInf), d, p[j]});
      }
      for (size_t k = 0; k < q.idx.size(); ++k) entry(q.idx[k], r.sign * q.val[k]);
      for (const Square& s : r.squares) entry(s.w, 1.0);
      const double side = r.sign > 0.0 ? q.hi : -q.lo;
      end_row(-kInf, given > 0.0 ? up(side + given * (1.0 + static_cast<double>(diag.size() + 8) * kEps)) : side);
      for (const Square& s : r.squares) {
        square_cut(s, s.at);
        for (const double share : kShares) {
          const double d = distance(share, s.d);
          square_cut(s, s.at + d);
          square_cut(s, s.at - d);
        }
      }
      return;
    }
    for (const auto& [j, v] : p) r.cols.push_back(j), r.at.push_back(v);
    if (!lift(r, lambda)) {
      r.cols.clear();  // (no tangents, here or in cut_at)
      return;
    }
    tangent(r, r.at);
    if (r.cols.size() > kAroundCols) return;
    std::map<Index, double> diag;
    for (size_t k = 0; k < q.qc.size(); ++k) {
      if (q.qi[k] == q.qj[k]) diag[q.qi[k]] += r.sign * q.qc[k];
    }
    std::vector<double> pt = r.at;
    for (size_t i = 0; i < r.cols.size(); ++i) {
      const auto it = diag.find(r.cols[i]);
      if (it == diag.end() || !(it->second > 0.0) || (r.pin && fixed(r.cols[i]))) continue;
      for (const double share : kShares) {
        const double d = distance(share, it->second);
        pt[i] = r.at[i] + d;
        tangent(r, pt, true);
        pt[i] = r.at[i] - d;
        tangent(r, pt, true);
      }
      pt[i] = r.at[i];
    }
  }

  // The tangents at the LP's point x for a row it breaks; also nearer the certificate's point: from far out the tangent of a
  // square only halves the distance.
  void cut_at(const Row& r, const std::vector<double>& x) {
    if (!(r.q->violation(x.data()) > kPointTol)) return;
    for (const Square& s : r.squares) {
      const double far = x[s.x] - s.at;
      if (!(s.d * x[s.x] * x[s.x] > x[s.w])) continue;
      for (const double share : {1.0, 1e-2, 1e-4}) square_cut(s, s.at + share * far);
    }
    if (r.head >= 0) {
      double tail = 0.0;
      for (const Member& m : r.members) tail += x[m.v] * x[m.v];
      tail = std::sqrt(tail);
      if (!(tail > 0.0)) return;
      for (const Member& m : r.members) member_cut(m, r.head, x[m.v] / std::max(x[r.head], tail));
    }
    if (!r.cols.empty()) {
      std::vector<double> pt(r.cols.size());
      for (const double share : {1.0, 1e-2, 1e-4}) {
        for (size_t i = 0; i < pt.size(); ++i) pt[i] = r.at[i] + share * (x[r.cols[i]] - r.at[i]);
        tangent(r, pt);
      }
    }
  }

  const MipProblem& p_;
  const ConicProblem& cp_;
  const ConicMap& map_;
  const std::vector<double>& z_;
  bool bounded_ = false;
  double most_ = kInf, tangents_ = 0.0;  // bounded: the work of the LPs and the tangents at most, and the tangents' so far
  Timer timer_;
  Budget budget_;
  std::vector<Row> rows_;
  std::vector<double> lb_, ub_;  // p's columns, then the w, v and s above
  // Rows to load or add.
  std::vector<Index> start_, index_;
  std::vector<double> value_, lhs_, rhs_;
};

}  // namespace

InfeasProof prove_infeasible(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const std::vector<double>& z,
                             double time_limit, double feas_tol, const ProofWork& most) {
  return Prover(p, cp, map, z, most).run(time_limit, feas_tol);
}

bool conic_claim_proven(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const ConicResult& r, double tol,
                        double time_limit, double feas_tol, const ProofWork& most) {
  if (conic_infeasible_proven(p, cp, map, r, tol)) return true;
  return conic_infeas_enabled() && time_limit > 0.0 &&
         prove_infeasible(p, cp, map, r.z, time_limit, feas_tol, most).verdict == InfeasProof::Proven;
}

}  // namespace milp
