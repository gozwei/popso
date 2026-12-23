#include "milp/solver/quad_subst.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "milp/qp/qp.hpp"

namespace milp {

namespace {

constexpr double kFill = 10.0;    // entries of the new Q, relative to those of Q and A
constexpr double kGrowth = 1e6;   // its largest entry, relative to the largest of Q: beyond, small entries are not judged

}  // namespace

bool quad_subst_enabled() {
  const char* v = std::getenv("MILP_QP_SUBST");
  return !v || !*v || std::atoi(v) != 0;
}

void QuadSubstitution::row_duals(const std::vector<double>& x, std::vector<double>& y) const {
  for (const Col& c : cols) {
    if (c.row >= static_cast<Index>(y.size())) continue;
    double g = 0.0;
    for (const auto& [j, v] : c.with) g += v * x[j];
    y[c.row] += g / c.coef;
  }
}

QuadSubstitution substitute_cross_terms(const Model& model, Model* out, const Logger& log) {
  QuadSubstitution none;
  if (!model.has_quadratic() || model.has_logical() || !model.objectives.empty()) return none;
  const Index n = model.num_cols(), m = model.num_rows();
  const SparseMatrix Q = model.q_lower();
  std::vector<double> square(static_cast<size_t>(n), 0.0);
  std::vector<char> crossed(static_cast<size_t>(n), 0);
  double largest = 0.0;
  for (Index j = 0; j < n; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      largest = std::max(largest, std::abs(Q.value[k]));
      if (Q.index[k] == j) square[j] += Q.value[k];
      else if (Q.value[k] != 0.0) crossed[j] = crossed[Q.index[k]] = 1;
    }
  }
  std::vector<Index> slot(static_cast<size_t>(n), -1);
  QuadSubstitution s;
  for (Index j = 0; j < n; ++j) {
    if (!crossed[j] || square[j] != 0.0) continue;
    slot[j] = static_cast<Index>(s.cols.size());
    s.cols.push_back({j, -1, 0.0, {}});
  }
  if (!s.active()) return none;
  const auto refused = [&](const char* why) {
    log.log(1, "Columns with cross terms and no square: %zu (MILP_QP_SUBST): the objective stays as it is: %s\n",
            s.cols.size(), why);
    return none;
  };

  // Rows: linear equations with one column of this kind.
  std::vector<char> quadratic(static_cast<size_t>(m), 0);
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    if (model.qr_val[k] != 0.0) quadratic[model.qr_row[k]] = 1;
  }
  const SparseMatrix rows = model.A.transpose();
  for (Index i = 0; i < m; ++i) {
    if (quadratic[i] || model.row_lb[i] != model.row_ub[i] || !std::isfinite(model.row_lb[i])) continue;
    Index u = -1;
    double a = 0.0;
    int kind = 0;
    for (Index k = rows.begin(i); k < rows.end(i); ++k) {
      if (rows.value[k] == 0.0 || slot[rows.index[k]] < 0) continue;
      ++kind;
      u = rows.index[k];
      a = rows.value[k];
    }
    if (kind != 1) continue;
    QuadSubstitution::Col& c = s.cols[slot[u]];
    const auto length = [&](Index r) { return rows.end(r) - rows.begin(r); };
    if (c.row < 0 || length(i) < length(c.row) || (length(i) == length(c.row) && std::abs(a) > std::abs(c.coef))) {
      c.row = i;
      c.coef = a;
    }
  }
  for (const QuadSubstitution::Col& c : s.cols) {
    if (c.row < 0) return refused("one of them has no equation of its own");
  }

  // The new objective: Q's other terms, then each cross term by its row.
  const double limit = kFill * static_cast<double>(Q.nnz() + model.A.nnz());
  double entries = 0.0;
  Model t = model;
  t.q_row.clear(), t.q_col.clear(), t.q_val.clear();
  for (Index j = 0; j < n; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      const Index i = Q.index[k];
      const double v = Q.value[k];
      if (v == 0.0) continue;
      if (slot[i] < 0 && slot[j] < 0) {
        t.add_q(i, j, v);
        continue;
      }
      if (slot[i] >= 0 && slot[j] >= 0) return refused("two of them are in one term");
      const Index u = slot[i] >= 0 ? i : j, x = slot[i] >= 0 ? j : i;
      QuadSubstitution::Col& c = s.cols[slot[u]];
      c.with.push_back({x, v});
      entries += static_cast<double>(rows.end(c.row) - rows.begin(c.row));
      if (entries > limit) return refused("too many new terms");
      t.obj[x] += v * model.row_lb[c.row] / c.coef;
      for (Index e = rows.begin(c.row); e < rows.end(c.row); ++e) {
        const Index w = rows.index[e];
        if (w == u || rows.value[e] == 0.0) continue;
        // Q's entry of x w: 1/2 x'Qx counts it once off the diagonal, half on it.
        t.add_q(x, w, -v * rows.value[e] / c.coef * (w == x ? 2.0 : 1.0));
      }
    }
  }
  const SparseMatrix changed = t.q_lower();
  double most = 0.0;
  for (const double v : changed.value) {
    if (!std::isfinite(v)) return refused("a new term is not finite");
    most = std::max(most, std::abs(v));
  }
  for (const double v : t.obj) {
    if (!std::isfinite(v)) return refused("a new cost is not finite");
  }
  if (most > kGrowth * largest) return refused("a new term is too large beside the others");
  // sense: a maximization's Q is judged with its sign changed, as the routes do.
  SparseMatrix judged = changed;
  if (model.sense == ObjSense::Maximize) {
    for (double& v : judged.value) v = -v;
  }
  if (judged.nnz() > 0) {
    const ConvexityResult cv = check_convexity(judged, true);
    if (!cv.convex) return refused("not convex with their equations either");
    if (cv.perturbed) return refused("convex only up to rounding with their equations");
  }
  log.log(1, "Columns with cross terms and no square: %zu, their equations put into the terms (MILP_QP_SUBST): a convex "
             "objective, %d entries of Q for %d\n",
          s.cols.size(), static_cast<int>(changed.nnz()), static_cast<int>(Q.nnz()));
  *out = std::move(t);
  return s;
}

}  // namespace milp
