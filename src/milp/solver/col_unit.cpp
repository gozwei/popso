#include "milp/solver/col_unit.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <tuple>
#include <utility>

namespace milp {

namespace {

constexpr double kTiny = 0x1p-20;    // an entry below this part of its row's largest
constexpr double kMember = 0x1p-10;  // 3: the same for a column's membership; the evidence stays at kTiny
constexpr double kMinWidth = 1.0;    // the box's width in the new units
constexpr double kPointTol = 1e-6;   // a point's distance beyond a bound, in the new units
constexpr double kNormal = std::numeric_limits<double>::min();
constexpr double kTinyQuadratic = 0x1p-12;  // kTiny in a quadratic model (MILP_COL_UNIT_QUAD)

// Of MILP_COL_UNIT, and of MILP_COL_UNIT_QUAD.
struct Counters {
  std::atomic<long long> problems{0}, columns{0}, again{0};
} g_linear, g_quadratic;

// v / s is exact: s is a power of two, so only the range can spoil it.
bool divides(double v, double s) { return !is_finite(v) || v == 0.0 || std::abs(v / s) >= kNormal; }

// v, a scaled value, on the bound it is beyond by no more than the tolerance; otherwise as it is.
double on_bound(double v, double lb, double ub) {
  if (v < lb && v >= lb - kPointTol) return lb;
  if (v > ub && v <= ub + kPointTol) return ub;
  return v;
}

// The products of two columns in a quadratic model. Its squares are entries of the rows in Columns: v x^2 reaches 1 at
// |x| = 1 / sqrt|v|, as a linear term does with the entry sqrt|v|.
struct Products {
  struct Term {
    Index i, j;
    double v;
    double most;  // the largest |coefficient| of the quadratic terms beside it, in the objective or in its row
    Index row;    // of Columns::A
  };
  std::vector<Term> terms;  // i != j
  Index objective;          // the row of Columns::A with the objective's squares
  bool by_partner = false;  // MILP_COL_UNIT_QUAD=2: the terms' sizes are not in Columns::size yet, choose() adds them
};

// What the rule reads of a problem or a model.
struct Columns {
  const SparseMatrix& A;  // by column; a model's indicator constraints and its objective's squares are further rows
  const std::vector<double>&cost, &lb, &ub;
  const std::vector<double>&row_lb, &row_ub;  // without those of the further rows
  std::vector<char> left;    // 1: is not scaled, and is an ordinary column to the others of its rows
  std::vector<char> semi;    // 1: semi-continuous; empty: none is
  std::vector<double> size;  // by row: the largest entry it has besides those of A
  const Products* products = nullptr;  // a quadratic model's (MILP_COL_UNIT_QUAD)
};

// The largest power of two that is at most v (v > 0, finite).
double power_below(double v) { return std::ldexp(1.0, std::ilogb(v)); }

// The columns to scale by the rule of `mode` (1 to 3; with c.products 2, and that of MILP_COL_UNIT_QUAD), in their order.
// smallest: the least of their largest entries, for the log.
std::vector<ColumnUnits::Col> choose(const Columns& c, int mode, double& smallest) {
  const SparseMatrix& A = c.A;
  const Index n = A.num_major, m = A.num_minor;
  const bool tiny_rows = mode >= 2;
  // Which columns and rows are tiny, and which entries and rows are evidence of a foreign unit.
  const double limit = c.products ? kTinyQuadratic : mode >= 3 ? kMember : kTiny;
  const double evidence = c.products ? kTinyQuadratic : kTiny;
  std::vector<double> size = c.size;  // a row's largest entry
  for (size_t q = 0; q < A.value.size(); ++q) size[A.index[q]] = std::max(size[A.index[q]], std::abs(A.value[q]));
  const auto tiny_row = [&](Index i) { return tiny_rows && size[i] < limit; };
  const auto tiny_in = [&](Index q) { return std::abs(A.value[q]) < limit * size[A.index[q]]; };

  // j's largest entry if j is a candidate, 0 if not.
  const auto candidate = [&](Index j) {
    if (c.left[j]) return 0.0;
    double most = 0.0;
    bool tiny = true;
    for (Index q = A.begin(j); tiny && q < A.end(j); ++q) {
      const double a = std::abs(A.value[q]);
      if (a == 0.0) continue;
      tiny = a >= kNormal && (tiny_in(q) || tiny_row(A.index[q]));
      most = std::max(most, a);
    }
    return tiny && most > 0.0 && most < 1.0 ? most : 0.0;
  };
  if (c.products && c.products->by_partner) {
    // MILP_COL_UNIT_QUAD=2: which columns are ordinary by their entries alone, then the products' sizes.
    std::vector<char> ordinary(c.left);
    for (Index j = 0; j < n; ++j) {
      bool any = false;  // a column with a cost or products only is not known to be one
      for (Index q = A.begin(j); q < A.end(j); ++q) any = any || A.value[q] != 0.0;
      if (any && candidate(j) == 0.0) ordinary[j] = 1;
    }
    for (const Products::Term& t : c.products->terms) {
      const double v = std::abs(t.v), root = std::sqrt(v);
      size[t.row] = std::max(size[t.row], (ordinary[t.i] != 0) != (ordinary[t.j] != 0) ? std::min(v, root) : root);
    }
  }
  std::vector<double> largest(static_cast<size_t>(n), 0.0);  // a candidate's largest entry; 0: not a candidate
  for (Index j = 0; j < n; ++j) largest[j] = candidate(j);

  // The candidates' units. One that has none (a narrow box, a number that would not stay exact) is not scaled, but it
  // is no ordinary column either: it does not keep the others of a tiny row from it.
  std::vector<double> unit(static_cast<size_t>(n), 0.0);
  double most_cost = 1.0;  // the largest cost, or 1
  for (Index j = 0; j < n; ++j) most_cost = std::max(most_cost, std::abs(c.cost[j]));
  const auto unit_of = [&](Index j) {  // 0: none
    double s = std::ldexp(1.0, -std::ilogb(largest[j]));
    const double lb = c.lb[j], ub = c.ub[j];
    const bool semi = !c.semi.empty() && c.semi[j] && lb <= ub;
    const double lo = semi ? std::min(lb, 0.0) : lb, hi = semi ? std::max(ub, 0.0) : ub;
    if (c.products) {
      // As far as the box and the cost allow. A smaller step helps too, and the conic method measures every reduced
      // cost by the largest cost of the model.
      if (!(hi - lo >= 2.0)) return 0.0;
      if (is_finite(hi - lo)) s = std::min(s, power_below(hi - lo));
      if (c.cost[j] != 0.0) s = std::min(s, power_below(std::min(most_cost / std::abs(c.cost[j]), 1.0 / kNormal)));
      if (s < 2.0) return 0.0;
    }
    if (!(hi / s - lo / s >= kMinWidth)) return 0.0;
    if (!divides(lb, s) || !divides(ub, s) || !std::isfinite(c.cost[j] * s)) return 0.0;
    return s;
  };
  for (Index j = 0; j < n; ++j) {
    if (largest[j] > 0.0) unit[j] = unit_of(j);
  }
  const auto large = [](double side) { return is_finite(side) && std::abs(side) >= 1.0; };
  std::vector<char> loose(static_cast<size_t>(n), 0);  // 1: a candidate without an entry
  if (c.products) {
    const auto scale = [&](Index j) { return largest[j] > 0.0 && unit[j] > 0.0 ? unit[j] : 1.0; };
    // A column that has only a cost or products (the quality in a pooling model): its size is the largest of them, with
    // the other column of a product in its new unit. No row can call it tiny; a bound does, at which it is worth 1.
    std::vector<double> most(static_cast<size_t>(n), 0.0);
    for (Index j = 0; j < n; ++j) {
      loose[j] = !c.left[j];
      for (Index q = A.begin(j); q < A.end(j); ++q) loose[j] = loose[j] && A.value[q] == 0.0;
      if (loose[j]) most[j] = std::abs(c.cost[j]);
    }
    for (const Products::Term& t : c.products->terms) {
      const double v = std::abs(t.v);
      if (loose[t.i]) most[t.i] = std::max(most[t.i], loose[t.j] ? std::sqrt(v) : v * scale(t.j));
      if (loose[t.j]) most[t.j] = std::max(most[t.j], loose[t.i] ? std::sqrt(v) : v * scale(t.i));
    }
    for (Index j = 0; j < n; ++j) {
      if (!loose[j]) continue;
      loose[j] = most[j] >= kNormal && most[j] < limit && (large(c.lb[j] * most[j]) || large(c.ub[j] * most[j]));
      if (loose[j]) largest[j] = most[j], unit[j] = unit_of(j);
    }
    // A product can say that a unit is the model's own where no square does (x y, with x and y in no square). Both
    // columns stay if the terms beside it would be tiny next to it in the new units. A convex one passes:
    // |Q_ij| <= sqrt(Q_ii Q_jj).
    for (const Products::Term& t : c.products->terms) {
      const double f = scale(t.i) * scale(t.j);
      if (f == 1.0 || std::abs(t.v) * f * limit <= std::max(1.0, t.most)) continue;
      for (const Index j : {t.i, t.j}) {
        if (scale(j) > 1.0) largest[j] = 0.0;
      }
    }
  }

  if (tiny_rows) {
    // The columns of each tiny row with an entry of the row's size.
    std::vector<std::vector<Index>> members(static_cast<size_t>(m));
    std::vector<Index> rows;
    for (Index j = 0; j < n; ++j) {
      for (Index q = A.begin(j); q < A.end(j); ++q) {
        const Index i = A.index[q];
        if (!tiny_row(i) || A.value[q] == 0.0 || tiny_in(q)) continue;
        if (members[i].empty()) rows.push_back(i);
        members[i].push_back(j);
      }
    }
    // One that is not a candidate makes the row an ordinary one: the others are not tiny in it.
    std::vector<char> ordinary(static_cast<size_t>(m), 0);
    std::vector<Index> todo;
    const auto open = [&](Index i) {
      if (ordinary[i]) return;
      ordinary[i] = 1;
      for (const Index j : members[i]) {
        if (largest[j] > 0.0) largest[j] = 0.0, todo.push_back(j);
      }
    };
    for (const Index i : rows) {
      if (std::any_of(members[i].begin(), members[i].end(), [&](Index j) { return !(largest[j] > 0.0); })) open(i);
    }
    while (!todo.empty()) {
      const Index j = todo.back();
      todo.pop_back();
      for (Index q = A.begin(j); q < A.end(j); ++q) {
        if (tiny_row(A.index[q]) && A.value[q] != 0.0 && !tiny_in(q)) open(A.index[q]);
      }
    }
    // Columns that meet in a tiny row share their unit's evidence: an entry below kTiny in its row, or a row below
    // kTiny with a side of 1 or more, which only values beyond 2^20 add up to (a side is the entry of a column fixed
    // at 1).
    std::vector<Index> root(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) root[j] = j;
    const auto find = [&](Index j) {
      while (root[j] != j) j = root[j] = root[root[j]];
      return j;
    };
    const auto scalable = [&](Index j) { return largest[j] > 0.0 && unit[j] > 0.0; };
    for (const Index i : rows) {
      Index first = -1;
      for (const Index j : members[i]) {
        if (!scalable(j)) continue;
        if (first < 0) first = j;
        root[find(j)] = find(first);
      }
    }
    std::vector<char> seen(static_cast<size_t>(n), 0);
    for (Index j = 0; j < n; ++j) {
      if (!scalable(j)) continue;
      // In a quadratic model also a column that is worth 1 or more at one of its bounds.
      if (c.products && (large(c.lb[j] * largest[j]) || large(c.ub[j] * largest[j]))) seen[find(j)] = 1;
      for (Index q = A.begin(j); q < A.end(j); ++q) {
        if (A.value[q] != 0.0 && std::abs(A.value[q]) < evidence * size[A.index[q]]) seen[find(j)] = 1;
      }
    }
    for (const Index i : rows) {
      if (c.products && i == c.products->objective) {
        // The objective has no side. Its evidence: a square so small beside the cost that c x + v x^2 goes on to fall
        // beyond |x| = 1 / (2 sqrt|v|).
        for (const Index j : members[i]) {
          if (!scalable(j)) continue;
          double root_v = 0.0;
          for (Index q = A.begin(j); q < A.end(j); ++q) {
            if (A.index[q] == i) root_v = std::abs(A.value[q]);
          }
          if (std::abs(c.cost[j]) >= root_v) seen[find(j)] = 1;
        }
        continue;
      }
      if (!(size[i] < evidence) || (!large(c.row_lb[i]) && !large(c.row_ub[i]))) continue;
      for (const Index j : members[i]) {
        if (scalable(j)) seen[find(j)] = 1;
      }
    }
    for (Index j = 0; j < n; ++j) {
      if (scalable(j) && !seen[find(j)] && !loose[j]) unit[j] = 0.0;
    }
  }

  std::vector<ColumnUnits::Col> out;
  smallest = kInf;
  for (Index j = 0; j < n; ++j) {
    if (!(largest[j] > 0.0 && unit[j] > 0.0)) continue;
    out.push_back({j, unit[j], c.lb[j], c.ub[j], c.cost[j], !c.semi.empty() && c.semi[j] != 0});
    smallest = std::min(smallest, largest[j]);
  }
  return out;
}

// The quadratic terms of m for choose(): the products into `out`, and each square v x_j^2 as the entry sqrt|v| of its row
// (`objective` for the objective's), appended to the triplets. Triplets of one place are summed, so where x_j has a
// linear term in that row too, the larger of the two sizes results. size: at least sqrt|v| for a row's products (not with
// out.by_partner).
void read_products(const Model& m, Index objective, Products& out, std::vector<Index>& J, std::vector<Index>& I,
                   std::vector<double>& V, std::vector<double>& size) {
  struct Entry {
    Index row, i, j;
    double v;
  };
  std::vector<Entry> all;
  for (size_t k = 0; k < m.q_val.size(); ++k) all.push_back({objective, m.q_row[k], m.q_col[k], m.q_val[k]});
  for (size_t k = 0; k < m.qr_val.size(); ++k) all.push_back({m.qr_row[k], m.qr_i[k], m.qr_j[k], m.qr_val[k]});
  const auto key = [](const Entry& e) { return std::make_tuple(e.row, e.i, e.j); };
  std::stable_sort(all.begin(), all.end(), [&](const Entry& a, const Entry& b) { return key(a) < key(b); });
  size_t n = 0;
  for (const Entry& e : all) {  // duplicates summed
    if (n > 0 && key(all[n - 1]) == key(e)) {
      all[n - 1].v += e.v;
    } else {
      all[n++] = e;
    }
  }
  const auto linear = [&](const Entry& e) {  // the coefficient of x_i in the row of the square e
    double a = 0.0;
    for (Index q = m.A.begin(e.i); e.row < m.num_rows() && q < m.A.end(e.i); ++q) {
      if (m.A.index[q] == e.row) a += m.A.value[q];
    }
    return a;
  };
  out.objective = objective;
  for (size_t k = 0, end = 0; k < n; k = end) {
    double most = 0.0;
    for (end = k; end < n && all[end].row == all[k].row; ++end) most = std::max(most, std::abs(all[end].v));
    for (size_t t = k; t < end; ++t) {
      const Entry& e = all[t];
      const double entry = std::sqrt(std::abs(e.v));
      if (e.i != e.j) {
        if (e.v != 0.0) out.terms.push_back({e.i, e.j, e.v, most, e.row});
        if (!out.by_partner) size[e.row] = std::max(size[e.row], entry);
      } else if (const double a = linear(e); entry > std::abs(a)) {
        J.push_back(e.i), I.push_back(e.row), V.push_back(std::copysign(entry - std::abs(a), a));
      }
    }
  }
}

void count_and_log(const ColumnUnits& units, double smallest, const Logger& log, bool quadratic = false) {
  Counters& g = quadratic ? g_quadratic : g_linear;
  g.problems.fetch_add(1);
  g.columns.fetch_add(static_cast<long long>(units.cols.size()));
  log.log(1, "Column units: %zu continuous columns with tiny entries only (the largest of one down to %.3g) scaled by "
             "powers of two (%s)\n", units.cols.size(), smallest, quadratic ? "MILP_COL_UNIT_QUAD" : "MILP_COL_UNIT");
}

}  // namespace

int column_units_mode() {
  const char* v = std::getenv("MILP_COL_UNIT");
  const int mode = v ? std::atoi(v) : 3;
  return mode == 0 ? 0 : mode >= 3 ? 3 : mode == 2 ? 2 : 1;
}

bool column_units_enabled() { return column_units_mode() != 0; }

int quadratic_units_level() {
  const char* v = std::getenv("MILP_COL_UNIT_QUAD");
  if (!v || !*v) return 2;  // the default since T-1304
  const int level = std::atoi(v);
  return level == 0 ? 0 : level == 2 ? 2 : 1;
}

bool quadratic_units_enabled() { return quadratic_units_level() != 0; }

ColumnUnitCounts column_unit_counts(bool quadratic) {
  const Counters& g = quadratic ? g_quadratic : g_linear;
  return {g.problems.load(), g.columns.load(), g.again.load()};
}
void count_column_unit_again(bool quadratic) { (quadratic ? g_quadratic : g_linear).again.fetch_add(1); }

void ColumnUnits::to_scaled(std::vector<double>& x, const MipProblem& p) const {
  for (const Col& c : cols) {
    double& v = x[static_cast<size_t>(c.j)];
    v = on_bound(v / c.s, p.col_lb[c.j], p.col_ub[c.j]);
  }
}

void ColumnUnits::to_scaled(std::vector<double>& x) const {
  for (const Col& c : cols) {
    double& v = x[static_cast<size_t>(c.j)];
    if (!(c.semi && v == 0.0)) v = on_bound(v / c.s, c.lb / c.s, c.ub / c.s);
  }
}

void ColumnUnits::to_model(std::vector<double>& x) const {
  for (const Col& c : cols) {
    double& v = x[static_cast<size_t>(c.j)];
    if (c.semi && v == 0.0) continue;
    const double lb = c.lb / c.s, ub = c.ub / c.s;
    if (v < lb && v >= lb - kPointTol) {
      v = c.lb;
    } else if (v > ub && v <= ub + kPointTol) {
      v = c.ub;
    } else {
      v *= c.s;
    }
  }
}

void ColumnUnits::costs_to_model(std::vector<double>& d) const {
  for (const Col& c : cols) d[static_cast<size_t>(c.j)] /= c.s;
}

void ColumnUnits::apply(MipProblem& p) const {
  for (const Col& c : cols) {
    for (Index q = p.A.begin(c.j); q < p.A.end(c.j); ++q) p.A.value[q] *= c.s;
    p.cost[c.j] *= c.s;
    p.col_lb[c.j] /= c.s;
    p.col_ub[c.j] /= c.s;
  }
}

void ColumnUnits::undo(MipProblem& p) const {
  for (const Col& c : cols) {
    for (Index q = p.A.begin(c.j); q < p.A.end(c.j); ++q) p.A.value[q] /= c.s;
    p.cost[c.j] = c.cost;
    p.col_lb[c.j] = c.lb;
    p.col_ub[c.j] = c.ub;
  }
}

ColumnUnits scale_tiny_columns(MipProblem& p, const std::vector<char>& keep, const Logger& log, int mode) {
  ColumnUnits out;
  if (p.quadratic() || p.nonlinear()) return out;
  const Index n = p.num_cols();
  std::vector<char> left(static_cast<size_t>(n), 0);
  if (!keep.empty()) {
    for (Index j = 0; j < n; ++j) left[j] = static_cast<size_t>(j) >= keep.size() || keep[static_cast<size_t>(j)];
  }
  for (const Implication& im : p.implications) left[im.z] = left[im.col] = 1;
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) left[j] = 1;
  }
  double smallest = kInf;
  std::vector<double> size(static_cast<size_t>(p.num_rows()), 0.0);
  out.cols = choose({p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, std::move(left), {}, std::move(size)}, mode,
                    smallest);
  if (!out.active()) return out;
  out.apply(p);
  count_and_log(out, smallest, log);
  return out;
}

namespace {

bool has_squares(const Model& m) { return m.has_quadratic() || m.has_quadratic_rows(); }

// Both versions for a model: by the rule of MILP_COL_UNIT=mode, or, if it has quadratic terms, of MILP_COL_UNIT_QUAD.
ColumnUnits scale_model(const Model& m, Model* scaled, const Logger& log, int mode) {
  ColumnUnits out;
  const bool squares = has_squares(m);
  const Index n = m.num_cols();
  std::vector<char> left(static_cast<size_t>(n), 0), semi(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    left[j] = is_integral_type(m.col_type[j]);
    semi[j] = is_semi_type(m.col_type[j]);
  }
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) J.push_back(j), I.push_back(m.A.index[q]), V.push_back(m.A.value[q]);
  }
  std::vector<double> size(static_cast<size_t>(m.num_rows()), 0.0);
  for (const IndicatorConstraint& c : m.indicators) {
    const Index row = static_cast<Index>(size.size());
    for (size_t t = 0; t < c.cols.size(); ++t) J.push_back(c.cols[t]), I.push_back(row), V.push_back(c.coefs[t]);
    size.push_back(1.0);  // it is written with a slack of entry 1, or with the binary at its big-M value
  }
  Products products;
  if (squares) {
    const Index row = static_cast<Index>(size.size());
    size.push_back(0.0);
    products.by_partner = quadratic_units_level() > 1;
    read_products(m, row, products, J, I, V, size);
  }
  const SparseMatrix A = SparseMatrix::from_triplets(n, static_cast<Index>(size.size()), J, I, V);
  double smallest = kInf;
  out.cols = choose({A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub, std::move(left), std::move(semi), std::move(size),
                     squares ? &products : nullptr}, mode, smallest);
  if (!out.active()) return out;
  *scaled = m;
  std::vector<double> s(static_cast<size_t>(n), 1.0);
  for (const ColumnUnits::Col& c : out.cols) {
    s[c.j] = c.s;
    for (Index q = m.A.begin(c.j); q < m.A.end(c.j); ++q) scaled->A.value[q] *= c.s;
    scaled->obj[c.j] *= c.s;
    scaled->col_lb[c.j] /= c.s;
    scaled->col_ub[c.j] /= c.s;
  }
  for (IndicatorConstraint& c : scaled->indicators) {
    for (size_t t = 0; t < c.cols.size(); ++t) c.coefs[t] *= s[c.cols[t]];
  }
  // Exact as well: every scale is a power of two of at least 2 here, and choose() keeps the products in range.
  for (size_t k = 0; k < m.q_val.size(); ++k) scaled->q_val[k] *= s[m.q_row[k]] * s[m.q_col[k]];
  for (size_t k = 0; k < m.qr_val.size(); ++k) scaled->qr_val[k] *= s[m.qr_i[k]] * s[m.qr_j[k]];
  count_and_log(out, smallest, log, squares);
  return out;
}

}  // namespace

ColumnUnits scale_tiny_columns(const Model& m, Model* scaled, const Logger& log, int mode) {
  return has_squares(m) ? ColumnUnits{} : scale_model(m, scaled, log, mode);
}

ColumnUnits scale_quadratic_columns(const Model& m, Model* scaled, const Logger& log) {
  return has_squares(m) ? scale_model(m, scaled, log, 2) : ColumnUnits{};
}

}  // namespace milp
