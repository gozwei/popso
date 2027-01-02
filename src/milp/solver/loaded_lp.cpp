#include "milp/solver/loaded_lp.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/recession.hpp"

namespace milp {

namespace {

// What an entry of a ray may be off by, relative to the largest of its terms, and still count as zero.
constexpr double kRayZero = 1e-9;

bool leaves_nothing(double lb, double ub) { return !(lb <= ub) || lb == kInf || ub == -kInf; }

// A sum of products in twice the precision with a bound on its error (lp/exact_dot.hpp).
struct WideDot {
  double hi = 0.0, lo = 0.0, abs = 0.0, largest = 0.0, count = 0.0;
  void add(double a, double b) {
    exact::dot2_add(hi, lo, a, b);
    const double t = std::abs(a * b);
    abs += t;
    largest = std::max(largest, t);
    count += 1.0;
  }
  // -(the sum) = v_hi + v_lo, within the value returned.
  double negated(double& v_hi, double& v_lo) const { return exact::dot2_finish(0.0, hi, lo, abs, count, v_hi, v_lo); }
};

// v times the power of two that brings its largest entry into [1, 2). False: v is zero or not finite.
bool normalize(std::vector<double>& v) {
  double big = 0.0;
  for (const double e : v) {
    if (!std::isfinite(e)) return false;
    big = std::max(big, std::abs(e));
  }
  if (big == 0.0) return false;
  const int k = -std::ilogb(big);
  for (double& e : v) e = std::ldexp(e, k);
  return true;
}

// A row's logical is minus its activity: at its lower bound the row is at its upper one.
VarStatus flipped(VarStatus s) {
  if (s == VarStatus::AtLower) return VarStatus::AtUpper;
  if (s == VarStatus::AtUpper) return VarStatus::AtLower;
  return s;
}

}  // namespace

std::string LoadedLp::refusal(const Model& m) {
  if (m.has_quadratic()) return "the objective has quadratic terms";
  if (m.has_quadratic_rows()) return "a row has quadratic terms";
  if (!m.sos.empty()) return "the model has SOS constraints";
  if (!m.indicators.empty()) return "the model has indicator constraints";
  if (m.num_semi() > 0) return "the model has semi-continuous variables";
  if (m.num_objectives() > 1) return "the model has several objectives";
  return "";
}

LoadedLp::LoadedLp(const Model& m)
    : n_(m.num_cols()),
      sense_(m.sense == ObjSense::Maximize ? -1.0 : 1.0),
      offset_(m.obj_offset),
      cost_(m.obj),
      col_lb_(m.col_lb),
      col_ub_(m.col_ub),
      row_lb_(m.row_lb),
      row_ub_(m.row_ub),
      col_moved_(m.obj.size(), 0),
      row_moved_(m.row_lb.size(), 0) {
  for (double& c : cost_) c *= sense_;
  // The simplex gets no bounds that leave nothing: those wait here (push_bounds).
  std::vector<double> lb = col_lb_, ub = col_ub_, rl = row_lb_, ru = row_ub_;
  const auto hold = [this](std::vector<double>& lo, std::vector<double>& up, std::vector<char>& moved) {
    for (size_t k = 0; k < lo.size(); ++k) {
      if (!leaves_nothing(lo[k], up[k])) continue;
      lo[k] = -kInf, up[k] = kInf;
      moved[k] = 1;
      any_moved_ = true;
    }
  };
  hold(lb, ub, col_moved_);
  hold(rl, ru, row_moved_);
  lp_.load(m.A, cost_, lb, ub, rl, ru);
}

void LoadedLp::changed() {
  status_ = Status::Unknown;
  objective_ = 0.0;
  iterations_ = 0;
  for (std::vector<double>* v : {&x_, &y_, &d_, &ray_y_, &ray_d_, &ray_x_}) v->clear();
}

void LoadedLp::set_col_bounds(Index j, double lb, double ub) {
  changed();
  if (col_lb_[j] == lb && col_ub_[j] == ub) return;
  col_lb_[j] = lb;
  col_ub_[j] = ub;
  col_moved_[j] = 1;
  any_moved_ = true;
}

void LoadedLp::set_row_bounds(Index i, double lb, double ub) {
  changed();
  if (row_lb_[i] == lb && row_ub_[i] == ub) return;
  row_lb_[i] = lb;
  row_ub_[i] = ub;
  row_moved_[i] = 1;
  any_moved_ = true;
}

void LoadedLp::push_bounds() {
  if (!any_moved_) return;
  any_moved_ = false;
  for (Index j = 0; j < n_; ++j) {
    if (!col_moved_[j]) continue;
    if (leaves_nothing(col_lb_[j], col_ub_[j])) {
      any_moved_ = true;
      continue;
    }
    lp_.set_col_bounds(j, col_lb_[j], col_ub_[j]);
    col_moved_[j] = 0;
  }
  for (Index i = 0; i < num_rows(); ++i) {
    if (!row_moved_[i]) continue;
    if (leaves_nothing(row_lb_[i], row_ub_[i])) {
      any_moved_ = true;
      continue;
    }
    lp_.set_row_bounds(i, row_lb_[i], row_ub_[i]);
    row_moved_[i] = 0;
  }
}

void LoadedLp::add_rows(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                        const std::vector<double>& value, const std::vector<double>& lb, const std::vector<double>& ub) {
  if (count == 0) return;
  changed();
  std::vector<double> rl = lb, ru = ub;
  row_lb_.insert(row_lb_.end(), lb.begin(), lb.end());
  row_ub_.insert(row_ub_.end(), ub.begin(), ub.end());
  for (size_t k = 0; k < rl.size(); ++k) {
    const bool nothing = leaves_nothing(rl[k], ru[k]);
    if (nothing) rl[k] = -kInf, ru[k] = kInf;
    row_moved_.push_back(nothing);
    any_moved_ |= nothing;
  }
  lp_.add_rows(count, start, index, value, rl, ru);
}

void LoadedLp::delete_rows(const std::vector<Index>& rows) {
  if (rows.empty()) return;
  changed();
  // The logical of one row can put out that of another, so those that are in the basis go first, and then the rest. The
  // basis is lost only if none of the rest has a pivot (remove_rows starts from the slack basis then).
  std::vector<Index> left = rows, now, later;
  while (!left.empty()) {
    lp_.pivot_out_rows(left);
    now.clear(), later.clear();
    for (const Index i : left) (lp_.row_is_basic(i) ? now : later).push_back(i);
    if (now.empty()) now.swap(later);
    lp_.remove_rows(now);
    std::sort(now.begin(), now.end());
    for (Index& i : later) i -= static_cast<Index>(std::lower_bound(now.begin(), now.end(), i) - now.begin());
    left.swap(later);
  }
  std::vector<char> gone(row_lb_.size(), 0);
  for (const Index i : rows) gone[i] = 1;
  size_t w = 0;
  for (size_t i = 0; i < gone.size(); ++i) {
    if (gone[i]) continue;
    row_lb_[w] = row_lb_[i];
    row_ub_[w] = row_ub_[i];
    row_moved_[w] = row_moved_[i];
    ++w;
  }
  row_lb_.resize(w);
  row_ub_.resize(w);
  row_moved_.resize(w);
}

void LoadedLp::set_cost(Index j, double c) {
  changed();
  if (cost_[j] == sense_ * c) return;
  cost_[j] = sense_ * c;
  costs_moved_ = true;
}

void LoadedLp::add_cols(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                        const std::vector<double>& value, const std::vector<double>& cost, const std::vector<double>& lb,
                        const std::vector<double>& ub) {
  if (count == 0) return;
  changed();
  std::vector<double> c = cost, lo = lb, up = ub;
  for (double& e : c) e *= sense_;
  cost_.insert(cost_.end(), c.begin(), c.end());
  col_lb_.insert(col_lb_.end(), lb.begin(), lb.end());
  col_ub_.insert(col_ub_.end(), ub.begin(), ub.end());
  for (size_t k = 0; k < lo.size(); ++k) {
    const bool nothing = leaves_nothing(lo[k], up[k]);
    if (nothing) lo[k] = -kInf, up[k] = kInf;
    col_moved_.push_back(nothing);
    any_moved_ |= nothing;
  }
  lp_.add_cols(count, start, index, value, c, lo, up);
  n_ += count;
}

void LoadedLp::delete_cols(const std::vector<Index>& cols) {
  if (cols.empty()) return;
  changed();
  lp_.pivot_out_cols(cols);
  lp_.remove_cols(cols);  // starts from the slack basis if one is basic all the same
  std::vector<char> gone(static_cast<size_t>(n_), 0);
  for (const Index j : cols) gone[j] = 1;
  size_t w = 0;
  for (size_t j = 0; j < gone.size(); ++j) {
    if (gone[j]) continue;
    cost_[w] = cost_[j];
    col_lb_[w] = col_lb_[j];
    col_ub_[w] = col_ub_[j];
    col_moved_[w] = col_moved_[j];
    ++w;
  }
  cost_.resize(w);
  col_lb_.resize(w);
  col_ub_.resize(w);
  col_moved_.resize(w);
  n_ = static_cast<Index>(w);
}

void LoadedLp::get_basis(std::vector<VarStatus>& col, std::vector<VarStatus>& row) const {
  const Index m = num_rows();
  col.resize(static_cast<size_t>(n_));
  row.resize(static_cast<size_t>(m));
  for (Index j = 0; j < n_; ++j) col[j] = lp_.status(j);
  for (Index i = 0; i < m; ++i) {
    row[i] = flipped(lp_.status(n_ + i));
    if (row[i] == VarStatus::AtUpper && row_lb_[i] == row_ub_[i]) row[i] = VarStatus::AtLower;  // an equation
  }
}

void LoadedLp::set_basis(const std::vector<VarStatus>& col, const std::vector<VarStatus>& row) {
  changed();
  push_bounds();  // the simplex puts a nonbasic variable on a bound that it has
  Basis b;
  b.status = col;
  for (const VarStatus s : row) b.status.push_back(flipped(s));
  lp_.set_basis(b);
}

void LoadedLp::reset_basis() {
  changed();
  push_bounds();
  lp_.reset_basis();
}

SparseMatrix LoadedLp::model_matrix() const {
  SparseMatrix A = lp_.scaled_col_matrix();
  for (size_t p = 0; p < A.value.size(); ++p) A.value[p] *= lp_.row_unscale(A.index[p]);  // exact: powers of two
  return A;
}

void LoadedLp::load() {
  lp_.load(model_matrix(), cost_, col_lb_, col_ub_, row_lb_, row_ub_);
  std::fill(col_moved_.begin(), col_moved_.end(), 0);
  std::fill(row_moved_.begin(), row_moved_.end(), 0);
  any_moved_ = costs_moved_ = false;
  steps_.reload = true;
}

bool LoadedLp::no_room() const {
  if (!any_moved_) return false;  // the simplex has all bounds
  for (Index j = 0; j < n_; ++j)
    if (col_moved_[j] && leaves_nothing(col_lb_[j], col_ub_[j])) return true;
  for (Index i = 0; i < num_rows(); ++i)
    if (row_moved_[i] && leaves_nothing(row_lb_[i], row_ub_[i])) return true;
  return false;
}

Status LoadedLp::solve(double time_limit, std::atomic<bool>* interrupt) {
  changed();
  steps_ = Steps{};
  if (no_room()) return status_ = Status::Infeasible;
  const Timer timer;
  const InterruptScope stop(interrupt);
  const DeadlineScope deadline(time_limit);
  const auto left = [&] { return std::isfinite(time_limit) ? time_limit - timer.elapsed() : kInf; };
  const long long before = lp_.iterations();
  if (reload_ || lp_.rows_unscaled()) {
    // The row scaling is off since a refused ray, or the last solve failed.
    const Basis b = lp_.get_basis();
    load();
    lp_.set_basis(b);
    reload_ = false;
  }
  push_bounds();
  if (costs_moved_) lp_.set_costs(cost_);
  costs_moved_ = false;
  if (num_rows() == 0) return status_ = solve_without_rows();

  long long elsewhere = 0;  // iterations of other simplex objects
  ray_claimed_ = false;
  Status st = run(left());
  for (int step = 0; st == Status::NumericalError && step < 4; ++step) {
    if (step == 0) lp_.reset_basis();
    if (step == 1) load();
    if (step == 2) {
      if (ray_claimed_ && unbounded_by_cone(left(), elsewhere)) st = Status::Unbounded;
      continue;
    }
    if (step == 3) {
      elsewhere += route_basis(left(), interrupt);
      if (!steps_.route) break;
    }
    st = run(left());
  }
  if (st == Status::NumericalError) {
    // The cone's LPs or the route were cut short?
    if (!(left() > 0.0)) st = Status::TimeLimit;
    if (interrupted()) st = Status::Interrupted;
    lp_.reset_basis();
    reload_ = true;
  }
  iterations_ = lp_.iterations() - before + elsewhere;
  return status_ = st;
}

// One run of the simplex from the basis there is. NumericalError: also for an answer whose ray is refused.
Status LoadedLp::run(double left) {
  if (interrupted()) return Status::Interrupted;
  if (!(left > 0.0)) return Status::TimeLimit;
  LpOptions opt;
  opt.time_limit = left;
  opt.farkas_tol_resolve = false;
  ++steps_.attempts;
  const long long before = lp_.iterations();
  LpStatus st = lp_.solve(opt);
  steps_.last = lp_.iterations() - before;
  if (st == LpStatus::Unbounded || (st == LpStatus::NumericalError && lp_.ray_refused())) ray_claimed_ = true;
  if (test_trouble_ > 0) --test_trouble_, st = LpStatus::NumericalError;
  if (st == LpStatus::Optimal && take_optimal()) return Status::Optimal;
  if (st == LpStatus::Infeasible && take_dual_ray()) return Status::Infeasible;
  if (st == LpStatus::Unbounded && take_primal_ray()) return Status::Unbounded;
  if (interrupted()) return Status::Interrupted;
  if (st == LpStatus::TimeLimit || deadline_passed()) return Status::TimeLimit;
  return Status::NumericalError;
}

// x_ is within the feasibility tolerance of every bound and row, computed in twice the precision. Allowed on top is only
// the rounding of x_'s own entries: a row of very large terms can miss by more, and such a point is refused.
bool LoadedLp::point_holds() const {
  const double tol = 1.001 * Tolerances{}.primal_feas;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const SparseMatrix& A = lp_.scaled_col_matrix();
  std::vector<WideDot> row(row_lb_.size());
  for (Index j = 0; j < n_; ++j) {
    if (!std::isfinite(x_[j]) || x_[j] < col_lb_[j] - tol || x_[j] > col_ub_[j] + tol) return false;
    if (x_[j] == 0.0) continue;
    for (Index p = A.begin(j); p < A.end(j); ++p) row[A.index[p]].add(A.value[p] * lp_.row_unscale(A.index[p]), x_[j]);
  }
  for (Index i = 0; i < num_rows(); ++i) {
    const double room = tol + eps * row[i].abs;
    if (!(row_lb_[i] - row[i].hi - row[i].lo <= room) || !(row[i].hi - row_ub_[i] + row[i].lo <= room)) return false;
  }
  return true;
}

bool LoadedLp::take_optimal() {
  if (!lp_.row_duals(y_)) return false;
  x_ = lp_.col_values();
  if (!point_holds()) {
    changed();
    return false;
  }
  const SparseMatrix& A = lp_.scaled_col_matrix();
  d_.resize(static_cast<size_t>(n_));
  // The dual of a row whose logical is basic is 0. d = c - A^T y; returns its largest entry on a basic column, where it
  // should be 0 too. settled: no such entry is beyond the tolerance and the rounding of its terms.
  bool settled = true;
  const auto reduced_costs = [&] {
    for (Index i = 0; i < num_rows(); ++i) {
      if (lp_.status(n_ + i) == VarStatus::Basic) y_[i] = 0.0;
    }
    double miss = 0.0;
    settled = true;
    for (Index j = 0; j < n_; ++j) {
      double d = cost_[j], terms = 0.0;
      for (Index p = A.begin(j); p < A.end(j); ++p) {
        const double t = A.value[p] * lp_.row_unscale(A.index[p]) * y_[A.index[p]];
        d -= t;
        terms += std::abs(t);
      }
      d_[j] = sense_ * d;
      if (lp_.status(j) != VarStatus::Basic) continue;
      miss = std::max(miss, std::abs(d));
      settled = settled && std::abs(d) <= 1e-6 + 1e-16 * (A.end(j) - A.begin(j) + 8) * terms;
    }
    return miss;
  };
  // In a basis of nearly parallel rows the duals are large, and the factor's errors in them show in d. A basis in which
  // they do not settle is singular up to rounding, and its duals prove nothing.
  double miss = reduced_costs();
  for (int step = 0; step < 5 && miss > Tolerances{}.dual_feas && std::isfinite(miss); ++step) {
    std::vector<double> y = y_;
    lp_.refine_row_duals(y_);
    const double now = reduced_costs();
    if (!(now < miss)) {
      y_.swap(y);
      reduced_costs();
      break;
    }
    miss = now;
  }
  ExactSum value(offset_);
  bool finite = true;
  for (Index j = 0; j < n_; ++j) {
    finite = finite && std::isfinite(d_[j]);
    value.add_product(sense_ * cost_[j], x_[j]);
  }
  for (double& y : y_) {
    finite = finite && std::isfinite(y);
    y *= sense_;
  }
  objective_ = value.value();
  if (settled && finite && std::isfinite(objective_)) return true;
  changed();
  return false;
}

bool LoadedLp::take_dual_ray() {
  std::vector<double> y;
  if (!lp_.farkas_proof(y) || !normalize(y)) return false;
  // farkas_proof leaves the sign open.
  for (int side = 0; side < 2; ++side) {
    ray_y_ = y;
    if (dual_ray_holds(ray_y_, ray_d_)) return true;
    for (double& e : y) e = -e;
  }
  ray_y_.clear();
  ray_d_.clear();
  return false;
}

// y proves that the LP has no point. Sets d = -A^T y; an entry of y or d at rounding level that would rest on an infinite
// bound becomes 0, a larger one refuses y. The rest is computed in twice the precision with a bound on its error, so what
// passes is a proof on the LP as given, but for d's entries at rounding level.
bool LoadedLp::dual_ray_holds(std::vector<double>& y, std::vector<double>& d) const {
  const Index m = num_rows();
  WideDot sum;
  double error = 0.0;
  for (Index i = 0; i < m; ++i) {
    if (y[i] == 0.0) continue;
    const double side = y[i] > 0.0 ? row_lb_[i] : row_ub_[i];
    if (is_finite(side)) {
      sum.add(y[i], side);
    } else if (std::abs(y[i]) <= kRayZero) {  // y's largest entry is in [1, 2)
      y[i] = 0.0;
    } else {
      return false;
    }
  }
  const SparseMatrix& A = lp_.scaled_col_matrix();
  d.assign(static_cast<size_t>(n_), 0.0);
  for (Index j = 0; j < n_; ++j) {
    WideDot dot;
    for (Index p = A.begin(j); p < A.end(j); ++p) {
      const Index i = A.index[p];
      if (y[i] != 0.0) dot.add(A.value[p] * lp_.row_unscale(i), y[i]);
    }
    double hi = 0.0, lo = 0.0;
    const double e = dot.negated(hi, lo);
    const double bound = hi > 0.0 ? col_lb_[j] : col_ub_[j];
    if (!is_finite(bound)) {
      if (!(std::abs(hi) <= kRayZero * dot.largest)) return false;
      continue;
    }
    d[j] = hi;
    sum.add(hi, bound);
    sum.add(lo, bound);
    error += e * std::abs(bound);
  }
  double hi = 0.0, lo = 0.0;
  const double e = sum.negated(hi, lo);
  return -hi - std::abs(lo) - e - 2.0 * error > 0.0;
}

// ray_x_ = d, scaled, checked and confirmed: as it is, else without the entries that are nothing but rounding (one alone in
// a row is all of the row's terms). proven: see confirm_primal_ray.
bool LoadedLp::keep_primal_ray(std::vector<double> d, bool proven) {
  if (!normalize(d)) return false;
  for (int pass = 0; pass < 2; ++pass) {
    ray_x_ = d;
    if (primal_ray_holds(ray_x_)) {
      if (confirm_primal_ray(proven)) return true;
      break;
    }
    for (double& e : d) {
      if (std::abs(e) < 1e-14) e = 0.0;
    }
  }
  ray_x_.clear();
  return false;
}

// Do the columns that ray_x_ moves have a ray in exact arithmetic? What primal_ray_holds takes for rounding can be all that
// bounds the LP where rows are nearly parallel. A ray that is too large to be judged counts only if the simplex has proven it
// (proven; to 1e-22 of a row's terms, MILP_LP_RAY_VERIFY), as in milp::solve (MILP_UNBD_CONFIRM); one that is not judged for
// want of time does not, and the solve ends at its limit.
bool LoadedLp::confirm_primal_ray(bool proven) {
  RecessionResult r = recession_ray_settle(model_matrix(), cost_, col_lb_, col_ub_, row_lb_, row_ub_, ray_x_);
  if (r.verdict != RecessionResult::Verdict::Ray)
    return proven && r.verdict != RecessionResult::Verdict::None && !interrupted_or_expired();
  // The exact ray, rounded, misses its rows by the last bits only.
  if (normalize(r.ray) && primal_ray_holds(r.ray)) ray_x_ = std::move(r.ray);
  return true;
}

bool LoadedLp::take_primal_ray() {
  std::vector<double> d;
  if (!lp_.primal_ray(d) || !keep_primal_ray(std::move(d), true)) return false;
  x_ = lp_.col_values();
  if (point_holds()) return true;
  changed();
  return false;
}

// The LP goes on along d without end, and its objective improves. An entry at rounding level that would run against a
// finite bound becomes 0; a row may move against a finite side by the rounding of its terms.
bool LoadedLp::primal_ray_holds(std::vector<double>& d) const {
  WideDot gain;
  for (Index j = 0; j < n_; ++j) {
    if (d[j] == 0.0) continue;
    if (is_finite(d[j] > 0.0 ? col_ub_[j] : col_lb_[j])) {
      if (std::abs(d[j]) > kRayZero) return false;
      d[j] = 0.0;
      continue;
    }
    gain.add(cost_[j], d[j]);
  }
  const SparseMatrix& At = lp_.scaled_row_matrix();
  for (Index i = 0; i < num_rows(); ++i) {
    if (!is_finite(row_lb_[i]) && !is_finite(row_ub_[i])) continue;
    WideDot dot;
    for (Index p = At.begin(i); p < At.end(i); ++p) {
      if (d[At.index[p]] != 0.0) dot.add(At.value[p] * lp_.row_unscale(i), d[At.index[p]]);
    }
    double hi = 0.0, lo = 0.0;
    dot.negated(hi, lo);
    if (hi != 0.0 && is_finite(hi < 0.0 ? row_ub_[i] : row_lb_[i]) && std::abs(hi) > kRayZero * dot.largest) return false;
  }
  double hi = 0.0, lo = 0.0;
  const double e = gain.negated(hi, lo);  // hi + lo = -cost d
  return hi - std::abs(lo) - e > 0.0;
}

// Where rows are parallel up to rounding the simplex can meet the ray only in a nearly singular basis, and refuses it. So
// the direction as an LP of its own: the best d with entries in [-1, 1] that runs against no finite bound. It has an
// optimum (d = 0 is one of its points). A second LP without costs gives the point the ray starts from.
bool LoadedLp::unbounded_by_cone(double left, long long& iterations) {
  if (!(left > 0.0) || interrupted()) return false;
  const Timer timer;
  const auto side = [](double bound, double open) { return is_finite(bound) ? 0.0 : open; };
  std::vector<double> lb, ub, rl, ru;
  for (Index j = 0; j < n_; ++j) lb.push_back(side(col_lb_[j], -1.0)), ub.push_back(side(col_ub_[j], 1.0));
  for (Index i = 0; i < num_rows(); ++i) rl.push_back(side(row_lb_[i], -kInf)), ru.push_back(side(row_ub_[i], kInf));
  const SparseMatrix A = model_matrix();
  LpOptions opt;
  opt.time_limit = left;
  DualSimplex cone;
  cone.load(A, cost_, lb, ub, rl, ru);
  const bool found = cone.solve(opt) == LpStatus::Optimal;
  iterations += cone.iterations();
  if (found && keep_primal_ray(cone.col_values(), false)) {
    opt.time_limit = left - timer.elapsed();
    DualSimplex point;
    point.load(A, std::vector<double>(cost_.size(), 0.0), col_lb_, col_ub_, row_lb_, row_ub_);
    const bool feasible = point.solve(opt) == LpStatus::Optimal;
    iterations += point.iterations();
    if (feasible) {
      x_ = point.col_values();
      if (point_holds()) {
        lp_.set_basis(point.get_basis());
        steps_.cone = true;
        return true;
      }
    }
  }
  changed();
  return false;
}

// Without rows each column stands alone: at the bound its cost points to.
Status LoadedLp::solve_without_rows() {
  Basis b;
  b.status.assign(static_cast<size_t>(n_), VarStatus::AtLower);
  x_.assign(static_cast<size_t>(n_), 0.0);
  Index open = -1;
  ExactSum value(offset_);
  for (Index j = 0; j < n_; ++j) {
    const double c = cost_[j], lb = col_lb_[j], ub = col_ub_[j];
    const bool up = c < 0.0 ? is_finite(ub) : !is_finite(lb) && is_finite(ub);
    if (open < 0 && c != 0.0 && !is_finite(c > 0.0 ? lb : ub)) open = j;
    b.status[j] = up ? VarStatus::AtUpper : is_finite(lb) ? VarStatus::AtLower : VarStatus::AtZero;
    x_[j] = up ? ub : is_finite(lb) ? lb : 0.0;
    value.add_product(sense_ * c, x_[j]);
  }
  lp_.set_basis(b);
  if (open >= 0) {
    ray_x_.assign(static_cast<size_t>(n_), 0.0);
    ray_x_[open] = cost_[open] > 0.0 ? -1.0 : 1.0;
    return Status::Unbounded;
  }
  d_ = cost_;
  for (double& d : d_) d *= sense_;
  objective_ = value.value();
  return Status::Optimal;
}

// Solves the LP by the normal route (presolve, one thread) and takes over the basis of its solution, if it has one.
// Returns the route's simplex iterations.
long long LoadedLp::route_basis(double left, std::atomic<bool>* interrupt) {
  if (!(left > 0.0) || interrupted()) return 0;
  std::vector<int8_t> col, row;
  long long iterations = 0;
  {
    Model m;
    const size_t n = static_cast<size_t>(n_), rows = row_lb_.size();
    m.obj = cost_;
    m.col_lb = col_lb_;
    m.col_ub = col_ub_;
    m.col_type.assign(n, VarType::Continuous);
    m.col_names.resize(n);
    m.row_names.resize(rows);
    m.row_lb = row_lb_;
    m.row_ub = row_ub_;
    m.A = model_matrix();
    SolverParams p;
    p.verbosity = 0;
    p.threads = 1;
    p.duals = 1;
    p.time_limit = left;
    p.interrupt = interrupt;
    SolveResult r = milp::solve(m, p);
    iterations = r.stats.lp_iterations;
    col = std::move(r.col_basis);
    row = std::move(r.row_basis);
  }
  if (static_cast<Index>(col.size()) != n_ || static_cast<Index>(row.size()) != num_rows()) return iterations;
  Basis b;
  Index basic = 0;
  for (const int8_t s : col) b.status.push_back(static_cast<VarStatus>(s));
  for (const int8_t s : row) b.status.push_back(flipped(static_cast<VarStatus>(s)));
  for (const VarStatus s : b.status) basic += s == VarStatus::Basic;
  if (basic != num_rows()) return iterations;
  lp_.set_basis(b);
  steps_.route = true;
  return iterations;
}

}  // namespace milp
