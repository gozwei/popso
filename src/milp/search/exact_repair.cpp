#include "milp/search/exact_repair.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "milp/core/timer.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/answer_check.hpp"

namespace milp {

namespace {

constexpr double kTol = 1e-6;    // the final check's tolerance, the unit of the MIP's rows
constexpr double kWide = 1e-8;   // a column whose rounding moves a row by more is chosen in whole ulps
constexpr double kMaxSteps = 1000.0;  // ... at most this many of them away
constexpr double kMaxMove = 1e9;      // the others move a row by at most this many times 1e-6
constexpr Index kMaxWide = 2000;      // no MIP with more such columns, ...
constexpr Index kMaxNnz = 200000;     // ... or a larger matrix

struct Counters {
  std::atomic<long long> refused{0}, repaired{0}, resolves{0}, taken{0}, limit{0}, points{0}, points_repaired{0},
      leaves{0}, unproven{0}, refuted{0};
};
Counters g_counts;

// The rows' sides less their exact sums at y, rounded once.
void distances(const MipProblem& p, const std::vector<double>& y, std::vector<double>& lo, std::vector<double>& hi) {
  const size_t m = static_cast<size_t>(p.num_rows());
  std::vector<double> sum(m, 0.0), err(m, 0.0), mag(m, 0.0), count(m, 0.0);
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double v = y[static_cast<size_t>(j)];
    if (v == 0.0) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const size_t i = static_cast<size_t>(p.A.index[k]);
      exact::dot2_add(sum[i], err[i], p.A.value[k], v);
      mag[i] += std::abs(p.A.value[k] * v);
      count[i] += 1.0;
    }
  }
  lo.assign(m, -kInf), hi.assign(m, kInf);
  for (size_t i = 0; i < m; ++i) {
    for (const bool upper : {false, true}) {
      const double side = upper ? p.row_ub[i] : p.row_lb[i];
      if (!std::isfinite(side)) continue;
      double r = 0.0, r_lo = 0.0;
      exact::dot2_finish(side, sum[i], err[i], mag[i], count[i], r, r_lo);
      (upper ? hi : lo)[i] = r;
    }
  }
}

double clamped(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

// y's wide columns moved by whole ulps and the others by what is left, so that each row misses by at most `slack`
// (in 1e-6); the cheapest such move that a small MIP finds. All of it in units of 1e-6 of a row. False: none found.
bool choose_doubles(const MipProblem& p, const std::vector<Index>& cols, const std::vector<double>& lb,
                    const std::vector<double>& ub, const std::vector<double>& size, double slack,
                    const ExactRepairLimits& limits, double time_left, std::vector<double>& y) {
  std::vector<double> lo, hi;
  distances(p, y, lo, hi);
  const size_t m = lo.size();
  MipProblem q;
  q.A.num_minor = p.num_rows();
  std::vector<double> unit;  // what one unit of q's column adds to p's
  std::vector<double> reach(m, 0.0);
  std::vector<Index> index;
  std::vector<double> value;
  for (const Index j : cols) {
    const size_t s = static_cast<size_t>(j);
    const double at = std::abs(y[s]), ulp = std::nextafter(at, kInf) - at;
    const bool wide = 0.5 * ulp * size[s] > kWide;
    const double u = wide ? ulp : kTol / std::max(size[s], 1e-300);
    double a = (lb[s] - y[s]) / u, b = (ub[s] - y[s]) / u;
    if (wide) a = std::ceil(a), b = std::floor(b);
    const double most = wide ? kMaxSteps : kMaxMove;
    a = std::min(0.0, std::max(a, -most)), b = std::max(0.0, std::min(b, most));
    index.clear(), value.clear();
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const double v = p.A.value[k] * u / kTol;
      if (v == 0.0) continue;
      index.push_back(p.A.index[k]), value.push_back(v);
      reach[static_cast<size_t>(p.A.index[k])] += std::abs(v) * std::max(-a, b);
    }
    q.A.append(index.data(), value.data(), static_cast<Index>(index.size()));
    q.cost.push_back(p.cost[s] * u / kTol);
    q.col_lb.push_back(a), q.col_ub.push_back(b);
    q.is_int.push_back(wide ? 1 : 0);
    unit.push_back(u);
  }
  q.row_lb.assign(m, -kInf), q.row_ub.assign(m, kInf);
  for (size_t i = 0; i < m; ++i) {
    // A side that no move reaches is left out.
    const double l = lo[i] / kTol - slack, h = hi[i] / kTol + slack;
    if (l > -reach[i]) q.row_lb[i] = l;
    if (h < reach[i]) q.row_ub[i] = h;
    if (l > reach[i] || h < -reach[i]) return false;
  }
  SubMipLimits sub;
  sub.node_limit = 200;
  sub.iteration_limit = 20000;
  sub.time_limit = time_left;
  sub.deterministic = true;
  sub.stop = limits.stop;
  std::vector<double> step;
  if (!solve_sub_mip(q, q.col_lb, q.col_ub, kInf, sub, step)) return false;
  for (size_t c = 0; c < cols.size(); ++c) {
    const size_t s = static_cast<size_t>(cols[c]);
    const double k = q.is_int[c] ? std::round(step[c]) : step[c];
    y[s] = clamped(y[s] + k * unit[c], lb[s], ub[s]);
  }
  return true;
}

}  // namespace

bool holds_exactly(const MipProblem& p, const std::vector<double>& x) {
  if (static_cast<Index>(x.size()) != p.num_cols()) return false;
  for (size_t j = 0; j < x.size(); ++j) {
    if (!std::isfinite(x[j]) || (p.is_int[j] && std::round(x[j]) != x[j])) return false;
  }
  const AnswerCheck c = check_answer_exact(p, x);
  return c.rows_missed == 0 && c.bounds_missed == 0;
}

ExactRepair exact_repair(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& lb,
                         const std::vector<double>& ub, const ExactRepairLimits& limits) {
  ExactRepair r;
  const Index n = p.num_cols(), m = p.num_rows();
  if (static_cast<Index>(x.size()) != n || p.nonlinear() || p.quadratic() || !p.implications.empty()) return r;
  const Timer timer;
  std::vector<double> y = x;
  std::vector<Index> cols;  // the continuous columns that can move
  std::vector<double> size(static_cast<size_t>(n), 0.0);  // their largest coefficients
  std::vector<char> touched(static_cast<size_t>(m), 0);   // rows with such a column
  SparseMatrix a;
  a.num_minor = m;
  std::vector<double> cost;
  for (Index j = 0; j < n; ++j) {
    const size_t s = static_cast<size_t>(j);
    if (!std::isfinite(y[s])) return r;
    if (p.is_int[s]) {
      y[s] = std::round(y[s]);
      if (y[s] < lb[s] || y[s] > ub[s]) return r;
      continue;
    }
    y[s] = clamped(y[s], lb[s], ub[s]);
    if (!(lb[s] < ub[s])) continue;
    const Index b = p.A.begin(j), e = p.A.end(j);
    cols.push_back(j);
    cost.push_back(p.cost[s]);
    a.append(p.A.index.data() + b, p.A.value.data() + b, e - b);
    for (Index k = b; k < e; ++k) {
      touched[static_cast<size_t>(p.A.index[k])] = 1;
      size[s] = std::max(size[s], std::abs(p.A.value[k]));
    }
  }
  std::vector<double> lo, hi, clb(cols.size()), cub(cols.size());
  // With `slack` 0 the rows as they are; infeasible so, once more with them relaxed by just under the tolerance.
  double slack = 0.0;
  for (int round = 0; round < 3; ++round) {
    distances(p, y, lo, hi);
    for (size_t i = 0; i < static_cast<size_t>(m); ++i) {
      if (touched[i]) {
        lo[i] -= slack, hi[i] += slack;  // infinities stay
        continue;
      }
      if (lo[i] > kTol || hi[i] < -kTol) {  // the integers and the fixed columns alone miss it
        r.infeasible = true;
        return r;
      }
      lo[i] = -kInf, hi[i] = kInf;
    }
    if (cols.empty()) {
      r.bound = p.objective(y);
      break;
    }
    for (size_t c = 0; c < cols.size(); ++c) {
      const size_t s = static_cast<size_t>(cols[c]);
      clb[c] = lb[s] - y[s], cub[c] = ub[s] - y[s];
    }
    const double at = p.objective(y);
    DualSimplex lp;
    lp.load(a, cost, clb, cub, lo, hi);
    lp.set_objective_offset(at);
    LpOptions o;
    o.tol.primal_feas = 1e-9;
    o.perturb = false;
    o.iteration_limit = 20000 + 2 * static_cast<long long>(m + n);
    o.time_limit = std::max(0.0, limits.time_limit - timer.elapsed());
    o.stop = limits.stop;
    const LpStatus st = lp.solve(o);
    if (st == LpStatus::Infeasible) {
      if (slack > 0.0) {
        r.infeasible = true;
        r.bound = -kInf;
        return r;
      }
      slack = 0.9 * kTol;
      --round;  // at most once
      continue;
    }
    if (st != LpStatus::Optimal) return r;
    // Tolerance 0: a column without a bound proves nothing with a reduced cost of the wrong sign, however small. At the
    // LP's own 1e-7 the bound was above points 1e15 away (see ExactRepair::bound).
    r.bound = at + lp.safe_objective(0.0);
    const std::vector<double> d = lp.col_values();
    for (size_t c = 0; c < cols.size(); ++c) {
      const size_t s = static_cast<size_t>(cols[c]);
      y[s] = clamped(y[s] + d[c], lb[s], ub[s]);
    }
    if (holds_exactly(p, y)) break;
  }
  if (!holds_exactly(p, y)) {
    Index wide = 0;
    for (const Index j : cols) {
      const size_t s = static_cast<size_t>(j);
      const double at = std::abs(y[s]);
      wide += 0.5 * (std::nextafter(at, kInf) - at) * size[s] > kWide;
    }
    if (wide == 0 || wide > kMaxWide || a.nnz() > kMaxNnz) return r;
    bool found = false;
    // The last: some models have doubles only with two rows missed by nearly the whole tolerance (in chain #2372 of
    // tests/test_answer_retry.cpp by 0.983 of it, at the best doubles there are).
    for (const double s : {0.2, 0.9, 0.999}) {
      std::vector<double> z = y;
      const double left = limits.time_limit - timer.elapsed();
      if (!(left > 0.0)) return r;
      if (choose_doubles(p, cols, lb, ub, size, s, limits, left, z) && holds_exactly(p, z)) {
        y = std::move(z);
        found = true;
        break;
      }
    }
    if (!found) return r;
  }
  r.holds = true;
  r.objective = p.objective(y);
  r.x = std::move(y);
  return r;
}

FixedColumnsOut fixed_columns_out(const Model& model) {
  FixedColumnsOut r;
  r.model = model;
  const size_t m = static_cast<size_t>(model.num_rows());
  const auto fixed = [&](size_t j) {
    const double v = model.col_lb[j];
    return v == model.col_ub[j] && std::isfinite(v) && !is_semi_type(model.col_type[j]) &&
           (model.col_type[j] == VarType::Continuous || std::round(v) == v);
  };
  std::vector<double> sum(m, 0.0), err(m, 0.0), mag(m, 0.0), count(m, 0.0);
  for (Index j = 0; j < model.num_cols(); ++j) {
    const size_t s = static_cast<size_t>(j);
    if (!fixed(s)) continue;
    const double v = model.col_lb[s];
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      const size_t i = static_cast<size_t>(model.A.index[k]);
      exact::dot2_add(sum[i], err[i], model.A.value[k], v);
      mag[i] += std::abs(model.A.value[k] * v);
      count[i] += 1.0;
    }
  }
  std::vector<char> take(m, 0);
  for (size_t i = 0; i < m; ++i) {
    if (count[i] == 0.0) continue;
    double side[2] = {model.row_lb[i], model.row_ub[i]};
    bool near = true;
    for (double& v : side) {
      if (!std::isfinite(v)) continue;
      double d = 0.0, rest = 0.0;
      const double e = exact::dot2_finish(v, sum[i], err[i], mag[i], count[i], d, rest);
      near = near && std::isfinite(d) && std::abs(rest) + e <= 1e-3 * kTol;
      v = d;
    }
    if (!near) continue;
    take[i] = 1;
    r.model.row_lb[i] = side[0], r.model.row_ub[i] = side[1];
  }
  SparseMatrix a;
  a.num_minor = model.A.num_minor;
  std::vector<Index> index;
  std::vector<double> value, left(m, 0.0);
  for (Index j = 0; j < model.num_cols(); ++j) {
    const size_t s = static_cast<size_t>(j);
    const double most = std::max(std::abs(model.col_lb[s]), std::abs(model.col_ub[s]));
    index.clear(), value.clear();
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      const Index i = model.A.index[k];
      const double v = model.A.value[k];
      if (take[static_cast<size_t>(i)] && fixed(s)) {
        r.out.push_back({i, j, v});
        continue;
      }
      index.push_back(i), value.push_back(v);
      if (v != 0.0) left[static_cast<size_t>(i)] += std::abs(v) * most;
    }
    a.append(index.data(), value.data(), static_cast<Index>(index.size()));
  }
  for (const double v : left) r.largest = std::max(r.largest, v);
  r.model.A = std::move(a);
  return r;
}

bool answer_retry() {
  const char* v = std::getenv("MILP_ANSWER_RETRY");
  return v && *v && std::strtol(v, nullptr, 10) > 0;
}

AnswerRetryCounts answer_retry_counts() {
  AnswerRetryCounts c;
  c.refused = g_counts.refused, c.repaired = g_counts.repaired, c.resolves = g_counts.resolves;
  c.taken = g_counts.taken, c.limit = g_counts.limit, c.points = g_counts.points;
  c.unproven = g_counts.unproven, c.refuted = g_counts.refuted;
  c.points_repaired = g_counts.points_repaired, c.leaves = g_counts.leaves;
  return c;
}

void count_answer_retry(const AnswerRetryCounts& d) {
  g_counts.refused += d.refused, g_counts.repaired += d.repaired, g_counts.resolves += d.resolves;
  g_counts.taken += d.taken, g_counts.limit += d.limit, g_counts.points += d.points;
  g_counts.unproven += d.unproven, g_counts.refuted += d.refuted;
  g_counts.points_repaired += d.points_repaired, g_counts.leaves += d.leaves;
}

}  // namespace milp
