#include "milp/solver/near_convex.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/qp/qp.hpp"

namespace milp {

namespace {

// The largest objective value, not known when the model is rewritten, whose gap is spent on chords.
constexpr double kObjectiveSize = 1e4;
// What a defect below 1e-10 of the diagonal may be worth, relative to max(1, |side|), and the form stays as it is.
constexpr double kWorthless = 1e-7;

// The values of column j lie in [lo, hi]: a semi-continuous column is also 0.
std::pair<double, double> domain(const Model& m, Index j, double lo, double hi) {
  if (is_semi_type(m.col_type[j])) lo = std::min(lo, 0.0), hi = std::max(hi, 0.0);
  if (is_integral_type(m.col_type[j])) lo = std::ceil(lo - 1e-9), hi = std::floor(hi + 1e-9);
  return {lo, hi};
}

// x^2 is linear on the values of the column: they are at most two.
bool linear_square(const Model& m, Index j, double lo, double hi) {
  return hi <= lo || (is_integral_type(m.col_type[j]) && hi - lo <= 1.0);
}

}  // namespace

int near_convex_level() {
  const char* e = std::getenv("MILP_NEAR_CONVEX");
  return e && *e ? std::atoi(e) : 2;  // 2 by default since T-1422, 1 since T-1389
}
bool near_convex_enabled() { return near_convex_level() > 0; }

NearConvex::NearConvex(const Model& model) : n_(model.num_cols()) {
  std::vector<Index> I, J;
  std::vector<double> V;
  // A continuous model without quadratic rows has its own proof of the bound (T-0862).
  if (model.has_quadratic() && (model.is_mip() || model.has_quadratic_rows())) {
    const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
    const SparseMatrix Q = model.q_lower();
    for (Index j = 0; j < Q.num_major; ++j) {
      for (Index k = Q.begin(j); k < Q.end(j); ++k) I.push_back(Q.index[k]), J.push_back(j), V.push_back(sense * Q.value[k]);
    }
    examine(model, -1, sense, I, J, V);
  }
  std::vector<std::vector<size_t>> terms(static_cast<size_t>(model.num_rows()));
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    if (model.qr_val[k] != 0.0) terms[model.qr_row[k]].push_back(k);
  }
  for (Index r = 0; r < model.num_rows(); ++r) {
    const bool below = is_finite(model.row_ub[r]), above = is_finite(model.row_lb[r]);
    if (terms[r].empty() || below == above) continue;  // two finite sides: nonconvex to every route; none: no row
    const double dir = below ? 1.0 : -1.0;
    I.clear(), J.clear(), V.clear();
    for (const size_t k : terms[r]) {
      const Index i = model.qr_i[k], j = model.qr_j[k];
      I.push_back(std::max(i, j)), J.push_back(std::min(i, j)), V.push_back(dir * (i == j ? 2.0 : 1.0) * model.qr_val[k]);
    }
    examine(model, r, dir, I, J, V);
  }
}

// The Hessian of dir times the form as lower triangle entries. Tested on its own columns alone, in their order: what
// check_convexity says of the whole matrix, without a column of the model for each test.
void NearConvex::examine(const Model& model, Index row, double dir, const std::vector<Index>& I, const std::vector<Index>& J,
                         std::vector<double> V) {
  std::vector<Index> cols(I);
  cols.insert(cols.end(), J.begin(), J.end());
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  const Index nc = static_cast<Index>(cols.size());
  const auto local = [&](Index j) { return static_cast<Index>(std::lower_bound(cols.begin(), cols.end(), j) - cols.begin()); };
  std::vector<Index> li(I.size()), lj(J.size());
  for (size_t k = 0; k < I.size(); ++k) li[k] = local(I[k]), lj[k] = local(J[k]);
  const SparseMatrix H = SparseMatrix::from_triplets(nc, nc, lj, li, V);
  ConvexityResult cv = check_convexity(H, true);
  if (!cv.convex) return;
  const bool below = !cv.perturbed;  // no raise, or one of less than 1e-10 of the diagonal
  if (below) {
    if (near_convex_level() < 2) return;
    cv = check_convexity(H, true, true);
    if (!cv.perturbed) return;
    // The tangent at w is above the form at x by at most sum_j s_j (x_j - w_j)^2 / 2.
    double worth = 0.0;
    for (Index j = 0; j < nc; ++j) {
      if (!(cv.diag_shift[j] > 0.0)) continue;
      const auto [lo, hi] = domain(model, cols[j], model.col_lb[cols[j]], model.col_ub[cols[j]]);
      if (hi > lo) worth += 0.5 * cv.diag_shift[j] * (hi - lo) * (hi - lo);
    }
    const double side = row < 0 ? 0.0 : dir > 0.0 ? model.row_ub[row] : model.row_lb[row];
    if (worth <= kWorthless * std::max(1.0, std::abs(side))) return;
  }
  // The diagonal apart from the rest: its raised entries are the new model's to the last bit.
  std::vector<double> diag(static_cast<size_t>(nc), 0.0), raised;
  li.clear(), lj.clear(), V.clear();
  for (Index j = 0; j < nc; ++j) {
    for (Index k = H.begin(j); k < H.end(j); ++k) {
      if (H.index[k] == j) diag[j] += H.value[k];
      else li.push_back(H.index[k]), lj.push_back(j), V.push_back(H.value[k]);
    }
  }
  // What passes the test is semidefinite up to 1e-10 of the diagonal; with 2e-10 of it taken off first, it is with as much
  // to spare (as MILP_QP_SHIFT_MARGIN): the routes' own tests pass, and the relaxations are not singular to rounding (with
  // 1e-11 a node of QPLIB_3554 was not settled, and the answer NUMERIC).
  const auto enough = [&](const std::vector<double>& shape, double part) {
    raised = diag;
    std::vector<Index> ti = li, tj = lj;
    std::vector<double> tv = V;
    for (Index j = 0; j < nc; ++j) {
      raised[j] += part * shape[j];
      if (raised[j] != 0.0) ti.push_back(j), tj.push_back(j), tv.push_back(raised[j] * (1.0 - 2e-10));
    }
    const ConvexityResult t = check_convexity(SparseMatrix::from_triplets(nc, nc, tj, ti, tv), true);
    return t.convex && !t.perturbed;
  };
  // What a raise takes off the bound at most, a column without bounds counted as 1e4 wide.
  std::vector<double> width(static_cast<size_t>(nc));
  for (Index j = 0; j < nc; ++j) {
    const auto [lo, hi] = domain(model, cols[j], model.col_lb[cols[j]], model.col_ub[cols[j]]);
    width[j] = std::clamp(hi - lo, 0.0, 1e4);
  }
  // Two shapes, each made as small as it goes, and the cheaper one: the test's own, relative to each entry of the diagonal,
  // and the same for every column. A form written with ten digits misses convexity by 1e-10 in all of its entries alike;
  // beside an entry of 1e-7 the test then raises one of 10 by 1e-5 (QPLIB_10062: 0 proven at the root, or not in 20 s).
  std::vector<double> best;
  double least = kInf;
  const auto take = [&](const std::vector<double>& shape, double low, double high, int halvings) {
    while (high < 16.0 && !enough(shape, high)) low = high, high *= 2.0;
    if (!(high < 16.0)) return;
    for (int halving = 0; halving < halvings; ++halving) {
      const double middle = std::sqrt(low * high);
      (enough(shape, middle) ? high : low) = middle;
    }
    enough(shape, high);  // `raised` is of the last one tested
    double cost = 0.0;
    for (Index j = 0; j < nc; ++j) cost += 0.125 * (raised[j] - diag[j]) * width[j] * width[j];
    if (cost < least) least = cost, best = raised;
  };
  if (below) {
    // Semidefinite with the shift as it is, and with as much again to spare.
    best = diag;
    for (Index j = 0; j < nc; ++j) best[j] += 2.0 * cv.diag_shift[j];
  } else {
    take(cv.diag_shift, 0.1, 1.0, 3);
    take(std::vector<double>(static_cast<size_t>(nc), *std::max_element(cv.diag_shift.begin(), cv.diag_shift.end())), 1e-6, 1.0, 6);
  }
  if (best.empty()) return;  // no raise found: the form stays, and to the routes it is not convex
  Form f;
  f.row = row;
  f.dir = dir;
  for (Index j = 0; j < nc; ++j) {
    const double p = 0.5 * (best[j] - diag[j]);
    if (p > 0.0) f.raise.push_back({cols[j], p});
  }
  if (!f.raise.empty()) forms_.push_back(std::move(f));
}

std::vector<Index> NearConvex::wide(const Model& model) const {
  std::vector<Index> cols;
  for (const Form& f : forms_) {
    for (const auto& [j, p] : f.raise) {
      const auto [lo, hi] = domain(model, j, model.col_lb[j], model.col_ub[j]);
      if (!linear_square(model, j, lo, hi)) cols.push_back(j);
    }
  }
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  return cols;
}

Model NearConvex::rewrite(const Model& model, const std::vector<double>& lo, const std::vector<double>& hi, double row_tol,
                          double obj_gap) {
  split_ = exact_ = chords_ = 0;
  row_charge_ = obj_charge_ = 0.0;
  Model out = model;
  std::vector<Index> aj, ai;  // new entries of A
  std::vector<double> av;
  std::map<std::pair<Index, Index>, double> square;  // (row, column) -> what is added to the row's square
  for (Form& f : forms_) {
    f.t = -1;
    f.kept.clear();
    const bool objective = f.row < 0;
    const double side = objective ? 0.0 : f.dir > 0.0 ? model.row_ub[f.row] : model.row_lb[f.row];
    const double tol = objective ? obj_gap : row_tol * std::max(1.0, std::abs(side));
    // The columns by what their chord costs, the cheapest first: chords as long as the sum is within the tolerance.
    struct Column {
      Index j;
      double p, lo, hi, cost;
    };
    std::vector<Column> cols;
    for (const auto& [j, p] : f.raise) {
      const auto [l, u] = domain(model, j, lo[j], hi[j]);
      const double w = u - l;
      const double cost = linear_square(model, j, l, u) ? 0.0 : is_finite(l) && is_finite(u) ? 0.25 * p * w * w : kInf;
      cols.push_back({j, p, l, u, cost});
      if (objective) out.add_q(j, j, f.dir * 2.0 * p);
      else square[{f.row, j}] = f.dir * p;
    }
    std::stable_sort(cols.begin(), cols.end(), [](const Column& a, const Column& b) { return a.cost < b.cost; });
    double charge = 0.0, constant = 0.0, all = 0.0;
    for (const Column& c : cols) all += c.cost;
    const bool every = objective && all <= kObjectiveSize * tol;
    for (const Column& c : cols) {
      if (c.cost > 0.0 && !every && !(charge + c.cost <= tol)) {
        f.kept.push_back({c.j, c.p});
        continue;
      }
      charge += c.cost;
      ++(c.cost > 0.0 ? chords_ : exact_);
      // -p x^2 >= -p ((lo + hi) x - lo hi)
      const double slope = -f.dir * c.p * (c.lo + c.hi);
      constant += f.dir * c.p * c.lo * c.hi;
      if (objective) out.obj[c.j] += slope;
      else if (slope != 0.0) aj.push_back(c.j), ai.push_back(f.row), av.push_back(slope);
    }
    (objective ? obj_charge_ : row_charge_) = std::max(objective ? obj_charge_ : row_charge_, charge);
    if (objective) out.obj_offset += constant;
    else (f.dir > 0.0 ? out.row_ub : out.row_lb)[f.row] -= constant;
    if (f.kept.empty()) continue;
    // sum p_j x_j^2 - t >= 0, both times a power of 2 that brings the coefficients to 1e-7 or more.
    ++split_;
    double largest = 0.0, most = 0.0;
    for (const auto& [j, p] : f.kept) largest = std::max(largest, p);
    f.scale = largest < 1e-7 ? std::exp2(std::ceil(std::log2(1e-7 / largest))) : 1.0;
    f.t = out.num_cols();
    const Index row = out.num_rows();
    for (const auto& [j, p] : f.kept) {
      const auto [l, u] = domain(model, j, lo[j], hi[j]);
      const double at = std::max(std::abs(l), std::abs(u));
      most += f.scale * p * at * at;
      out.col_lb[j] = std::max(out.col_lb[j], lo[j]), out.col_ub[j] = std::min(out.col_ub[j], hi[j]);
      out.add_qrow(row, j, j, f.scale * p);
    }
    const std::string name = "_near" + (objective ? std::string("_obj") : std::to_string(f.row));
    out.col_names.push_back(name);
    out.obj.push_back(objective ? -f.dir / f.scale : 0.0);
    out.col_lb.push_back(0.0);
    out.col_ub.push_back(is_finite(most) ? most * (1.0 + 1e-9) : kInf);
    out.col_type.push_back(VarType::Continuous);
    out.row_names.push_back(name);
    out.row_lb.push_back(0.0);
    out.row_ub.push_back(kInf);
    aj.push_back(f.t), ai.push_back(row), av.push_back(-1.0);
    if (!objective) aj.push_back(f.t), ai.push_back(f.row), av.push_back(-f.dir / f.scale);
  }
  // The raised squares of the rows: one entry for each, the sum that was tested.
  if (!square.empty()) {
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      if (model.qr_i[k] != model.qr_j[k]) continue;
      const auto it = square.find({model.qr_row[k], model.qr_i[k]});
      if (it != square.end()) it->second += model.qr_val[k], out.qr_val[k] = 0.0;
    }
    for (const auto& [at, v] : square) out.add_qrow(at.first, at.second, at.second, v);
    out.compact_qrows();
  }
  if (!aj.empty()) {
    for (Index j = 0; j < model.num_cols(); ++j) {
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        aj.push_back(j), ai.push_back(model.A.index[k]), av.push_back(model.A.value[k]);
      }
    }
    out.A = SparseMatrix::from_triplets(out.num_cols(), out.num_rows(), aj, ai, av);
  }
  return out;
}

std::vector<double> NearConvex::extend(const std::vector<double>& x) const {
  if (static_cast<Index>(x.size()) != n_) return x;
  std::vector<double> y = x;
  for (const Form& f : forms_) {
    if (f.t < 0) continue;
    double v = 0.0;
    for (const auto& [j, p] : f.kept) v += p * x[j] * x[j];
    y.push_back(f.scale * v);
  }
  return y;
}

void NearConvex::log_summary(const Logger& log) const {
  const bool raised = objective();
  const size_t rows = forms_.size() - (raised ? 1 : 0);
  log.log(1, "Convex only with a raised diagonal (MILP_NEAR_CONVEX): %s%s%zu rows; the raise is linear on %d columns, "
             "paid by chords on %d (at most %.2g in a row, %.2g in the objective), and %d forms are split\n",
          raised ? "the objective" : "", raised ? " and " : "", rows, static_cast<int>(exact_),
          static_cast<int>(chords_), row_charge_, obj_charge_, static_cast<int>(split_));
}

}  // namespace milp
