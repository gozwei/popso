#include "milp/search/centre_fix.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>

#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/barrier.hpp"
#include "milp/lp/work_race.hpp"

namespace milp {

int centre_fix_mode() {
  const char* v = std::getenv("MILP_CENTRE_FIX");
  return v && *v ? std::atoi(v) : 0;
}

const char* to_string(CentreFixOutcome o) {
  switch (o) {
    case CentreFixOutcome::Proven: return "proven";
    case CentreFixOutcome::Few: return "too few at a bound";
    case CentreFixOutcome::Sampled: return "none of a sample held";
    case CentreFixOutcome::Moved: return "the LP moves them";
    case CentreFixOutcome::WorkLimit: return "its work limit";
    case CentreFixOutcome::SolveLimit: return "a limit of the solve";
    case CentreFixOutcome::Memory: return "the memory limit";
    case CentreFixOutcome::Failed: return "no result";
  }
  return "?";
}

namespace {

bool free_integer(const MipProblem& p, Index j) { return p.is_int[j] && p.col_ub[j] > p.col_lb[j]; }

// The factor's nonzeros that the memory limit leaves the centre (0: no limit; < 0: no room beside the two LPs), by the
// rule for a barrier beside the root LP (race_factor_budget: the sizes; and in opportunistic mode what the process holds).
long long factor_budget(const MipProblem& p, const CentreFixOptions& opt) {
  if (opt.mem_limit_mb <= 0) return 0;
  const long long nnz = static_cast<long long>(p.A.nnz());
  long long budget = race_factor_budget(nnz, p.num_rows(), p.num_cols(), static_cast<double>(opt.mem_limit_mb));
  if (budget < 0 || opt.resident <= 0) return budget;
  const double limit = static_cast<double>(opt.mem_limit_mb) * 1048576.0, held = static_cast<double>(opt.resident);
  if (held > 0.4 * limit) return -1;
  return std::min(budget, std::max(1LL, static_cast<long long>((0.5 * limit - held) / 32.0)));
}

// p's LP with the given costs by the interior point method, without a crossover, within the limits; work_limit: what is
// left of the step's own (0: none). True with an optimal r, else *why not.
bool interior_point(const MipProblem& p, const std::vector<double>& cost, const CentreFixOptions& opt, double time_limit,
                    long long work_limit, IpmResult* r, CentreFixOutcome* why) {
  // The iterations to reckon with before the first one: 6 to 20 on the development models, 10 on neos-1605061.
  constexpr int kIterations = 10;
  const long long begun = work::now(), budget = factor_budget(p, opt);
  if (budget < 0) {
    *why = CentreFixOutcome::Memory;
    return false;
  }
  IpmOptions o;
  o.threads = opt.threads;
  o.time_limit = time_limit;
  o.max_factor_nnz = budget;
  o.count_work = true;
  bool over = false;
  int calls = 0;
  long long first = 0;
  if (work_limit > 0) {
    // A factor of f nonzeros in k columns takes at least f^2 / k multiply-adds, and 12 of them count as 1
    // (SparseCholesky::factorize_work): one so large that kIterations of them cannot fit is not begun.
    const double k = static_cast<double>(p.num_rows()) + static_cast<double>(p.num_cols());
    const long long most = std::max(1LL, static_cast<long long>(std::sqrt(12.0 * k * static_cast<double>(work_limit) / kIterations)));
    if (budget == 0 || most < budget) o.max_factor_nnz = most;
    if (opt.factor_fits) o.max_factor_work = std::max(1LL, work_limit / kIterations);  // and by what it does take
    o.go_on = [&] {  // after the analysis and before each iteration; the starting point costs about one iteration
      const long long spent = work::now() - begun;
      if (calls == 0) first = spent;
      over = spent > work_limit || (calls == 1 && first + kIterations * (spent - first) > work_limit);
      ++calls;
      return !over;
    };
  }
  *r = ipm_solve(p.A, cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, o);
  if (r->status == IpmStatus::Optimal && r->x.size() == cost.size()) return true;
  const bool slow = o.max_factor_work > 0 && r->factor_work > o.max_factor_work;
  const bool large = o.max_factor_nnz > 0 && r->factor_nnz > o.max_factor_nnz;
  *why = over || (large && o.max_factor_nnz != budget) ? CentreFixOutcome::WorkLimit
         : large                                       ? CentreFixOutcome::Memory
         : slow                                        ? CentreFixOutcome::WorkLimit
         : r->status == IpmStatus::TimeLimit           ? CentreFixOutcome::SolveLimit
                                                       : CentreFixOutcome::Failed;
  return false;
}

// The row duals y (reduced costs c - A'y of a minimisation) without the signs that would ask a side that a row does not
// have: the interior point method leaves such duals near 0, and a dual bound is -inf with them.
void drop_wrong_signs(const MipProblem& p, std::vector<double>* y) {
  for (Index i = 0; i < p.num_rows(); ++i) {
    double& v = (*y)[i];
    if ((v > 0.0 && !is_finite(p.row_lb[i])) || (v < 0.0 && !is_finite(p.row_ub[i]))) v = 0.0;
  }
}

// CentreFixOptions::within_tolerance. The duals y bound the sum of the distances (minimise `cost`, minus the sum) over the
// points within p's rows and bounds. A point that the solver accepts may miss each row and each continuous column's bound by
// the tolerance, and may have an integer column off its whole number by the integrality tolerance, so beyond its bound too:
// with the same duals its sum is larger by at most the tolerance times |y_i| and |r_j|, r = cost - A'y. In a row of large
// terms it may also miss by the rounding of its activity, 4 ulp of the largest term (as DualSimplex::ray_tolerance, which
// charges the same for a ray). Last, a column that has moved is at a distance of 1 less the integrality tolerance, and every
// other one may be at minus that: once more for each of the `count` columns of the sum.
void charge_tolerance(const MipProblem& p, const std::vector<double>& cost, const std::vector<double>& x,
                      const std::vector<double>& y, size_t count, const Tolerances& tol, CentreFix* res) {
  const double row = std::max(tol.primal_feas, Tolerances{}.primal_feas);
  const double whole = std::max(row, std::max(tol.integrality, Tolerances{}.integrality));
  std::vector<double> big(static_cast<size_t>(p.num_rows()), 0.0);  // each row's largest term
  double cols = 0.0;
  res->charge_rows = res->charge_ints = 0.0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double lb = p.col_lb[j], ub = p.col_ub[j];
    double size = is_finite(lb) && is_finite(ub) ? 0.0 : std::abs(x[j]), r = cost[j];
    if (is_finite(lb)) size = std::max(size, std::abs(lb));
    if (is_finite(ub)) size = std::max(size, std::abs(ub));
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) {
      const Index i = p.A.index[q];
      r -= p.A.value[q] * y[i];
      big[i] = std::max(big[i], std::abs(p.A.value[q]) * size);
    }
    if (p.is_int[j]) res->charge_ints += whole * std::abs(r);
    else cols += row * std::abs(r);
  }
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (y[i] != 0.0) res->charge_rows += std::abs(y[i]) * (row + 4.0 * std::numeric_limits<double>::epsilon() * big[i]);
  }
  res->charge_ints += whole * static_cast<double>(count);
  res->charge = res->charge_rows + cols + res->charge_ints;
}

}  // namespace

std::vector<CentreColumn> columns_at_bound(const MipProblem& p, const std::vector<double>& x, const CentreFixOptions& opt) {
  std::vector<CentreColumn> at;
  const auto whole = [](double v) { return is_finite(v) && v == std::round(v); };
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (!free_integer(p, j)) continue;
    const double lb = p.col_lb[j], ub = p.col_ub[j], within = opt.at_bound * std::min(1.0, ub - lb);
    if (whole(lb) && x[j] <= lb + within) at.push_back({j, false});
    else if (whole(ub) && x[j] >= ub - within) at.push_back({j, true});
  }
  return at;
}

void certify_at_bound(const MipProblem& p, const Basis& basis, std::vector<CentreColumn> columns,
                      const CentreFixOptions& opt, CentreFix* res) {
  // The sum's bound has to be below this: 1 less what is left over for the few operations between the LP's bound and it.
  constexpr double kBelowOne = 1.0 - 1e-6;
  const long long begun = work::now();
  const Timer clock;
  // What is left of the step's own Work limit (0: none), at least 1.
  const auto work_left = [&] {
    return opt.work_limit > 0 ? std::max(1LL, opt.work_limit - res->work_centre - (work::now() - begun)) : 0LL;
  };
  const Index n = p.num_cols();
  std::vector<double> cost(static_cast<size_t>(n)), x, y;
  Basis from = basis;
  bool simplex = true;  // until a round takes it too long
  res->outcome = CentreFixOutcome::Moved;
  res->kept = static_cast<Index>(columns.size());
  while (res->rounds < opt.max_rounds && res->kept >= std::max<Index>(1, opt.min_columns)) {
    // Minimise minus the sum: the distance of a column is x - lb or ub - x.
    std::fill(cost.begin(), cost.end(), 0.0);
    double constant = 0.0, size = 0.0;  // of the sum; whole numbers
    for (const CentreColumn& c : columns) {
      const double bound = c.upper ? p.col_ub[c.col] : p.col_lb[c.col];
      cost[c.col] = c.upper ? 1.0 : -1.0;
      constant += c.upper ? bound : -bound;
      size += std::abs(bound);
    }
    if (size > 1e15) {  // no longer summed exactly
      res->outcome = CentreFixOutcome::Failed;
      return;
    }
    DualSimplex lp;
    lp.load(p.A, cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    work::add(4 * static_cast<long long>(p.A.nnz()) + 8LL * (n + p.num_rows()));
    if (simplex) {
      if (!from.empty()) lp.set_basis(from);
      const long long left = work_left();
      const long long most = opt.simplex_work > 0 && (left == 0 || opt.simplex_work < left) ? opt.simplex_work : left;
      if (most > 0) lp.set_work_limit(most);
      LpOptions o;
      o.tol = opt.tol;
      o.primal_first = !from.empty();  // the basis stays feasible when only the costs change
      o.time_limit = opt.time_limit - clock.elapsed();
      const LpStatus st = lp.solve(o);
      res->certificate_iterations += lp.iterations();
      const bool own = st == LpStatus::TimeLimit && most > 0 && lp.work() >= most;
      if (own && most == opt.simplex_work) {
        simplex = false;
      } else if (st != LpStatus::Optimal) {
        res->outcome = own                         ? CentreFixOutcome::WorkLimit
                       : st == LpStatus::TimeLimit ? CentreFixOutcome::SolveLimit
                                                   : CentreFixOutcome::Failed;
        return;
      } else {
        x = lp.col_values(), y = lp.row_duals();
      }
    }
    if (!simplex) {
      IpmResult r;
      const bool solved = interior_point(p, cost, opt, opt.time_limit - clock.elapsed(), work_left(), &r, &res->outcome);
      res->certificate_ipm_iterations += r.iterations;
      if (!solved) return;
      res->outcome = CentreFixOutcome::Moved;
      x = std::move(r.x), y = std::move(r.y);
      drop_wrong_signs(p, &y);
    }
    ++res->rounds;
    std::vector<double> distance(columns.size());
    res->sum = 0.0;
    for (size_t k = 0; k < columns.size(); ++k) {
      const CentreColumn& c = columns[k];
      distance[k] = c.upper ? p.col_ub[c.col] - x[c.col] : x[c.col] - p.col_lb[c.col];
      res->sum += distance[k];
    }
    res->safe_sum = constant - lp.safe_bound(y, 0.0);
    work::add(3 * static_cast<long long>(p.A.nnz()) + 6LL * (n + p.num_rows()));
    if (simplex && res->sum < opt.max_sum && !(res->safe_sum < kBelowOne)) {
      // A column without a bound on one side, whose reduced cost is 0 but for its rounding.
      res->safe_sum = std::min(res->safe_sum, constant - lp.refined_bound());
      work::add(40 * static_cast<long long>(p.A.nnz()) + 40LL * (n + p.num_rows()));
    }
    if (opt.within_tolerance) {
      charge_tolerance(p, cost, x, y, columns.size(), opt.tol, res);
      work::add(2 * static_cast<long long>(p.A.nnz()) + 4LL * (n + p.num_rows()));
    }
    if (res->sum < opt.max_sum && res->safe_sum + res->charge < kBelowOne) {
      res->outcome = CentreFixOutcome::Proven;
      for (const CentreColumn& c : columns) res->fixed.push_back({c.col, c.upper ? p.col_ub[c.col] : p.col_lb[c.col]});
      return;
    }
    size_t kept = 0;
    for (size_t k = 0; k < columns.size(); ++k) {
      if (distance[k] <= opt.moved) columns[kept++] = columns[k];
    }
    if (kept == columns.size()) return;  // nothing to drop, and no proof
    columns.resize(kept);
    res->kept = static_cast<Index>(kept);
    if (simplex) from = lp.get_basis();
  }
}

// CentreFixOptions::vertex: true if p's LP holds a column of the sample. Within `most` Work; false where that does not show.
// The sample's columns are pushed off their bounds from the vertex, all at once. A column that is off its bound at a point
// of the LP is held by nothing, and leaves the sum; the LP holds those that are left where the sum is at its largest.
bool sample_held(const MipProblem& p, const Basis& basis, Index need, const CentreFixOptions& opt, long long most,
                 CentreFix* res) {
  constexpr double kMiss = 0.01;         // the odds that a set of `need` columns has none in the sample
  constexpr long long kIterations = 50;  // of a round, behind which the columns that have moved leave the sum
  // How far a column is pushed: the LP's points are convex, so a short way says as much as a long one, and only the rows and
  // bounds that are tight at the vertex can be in the way of it.
  constexpr double kStep = 1e-3;
  const long long begun = work::now();
  const Timer clock;
  std::vector<CentreColumn> at = columns_at_bound(p, opt.vertex, opt);
  work::add(p.num_cols());
  const size_t all = at.size();
  if (all < static_cast<size_t>(need)) {  // the vertex itself says it
    res->outcome = CentreFixOutcome::Few;
    return false;
  }
  res->outcome = CentreFixOutcome::Sampled;
  const double share = static_cast<double>(need) / static_cast<double>(all);
  const size_t size =
      share >= 1.0 ? 1 : std::clamp(static_cast<size_t>(std::ceil(std::log(kMiss) / std::log1p(-share))), size_t{1}, all);
  std::mt19937 rng(1409);
  for (size_t k = 0; k < size; ++k) std::swap(at[k], at[k + rng() % (all - k)]);
  at.resize(size);
  res->sample = static_cast<Index>(size);
  std::vector<double> lb = p.col_lb, ub = p.col_ub, cost(static_cast<size_t>(p.num_cols()), 0.0);
  for (const CentreColumn& c : at) {
    if (c.upper) lb[c.col] = ub[c.col] - kStep;
    else ub[c.col] = lb[c.col] + kStep;
  }
  Basis from = basis;
  while (!at.empty()) {
    std::fill(cost.begin(), cost.end(), 0.0);
    for (const CentreColumn& c : at) cost[c.col] = c.upper ? 1.0 : -1.0;
    DualSimplex lp;
    lp.load(p.A, cost, lb, ub, p.row_lb, p.row_ub);
    lp.set_basis(from);
    work::add(5 * static_cast<long long>(p.A.nnz()) + 10LL * (p.num_cols() + p.num_rows()));  // with the check below
    const long long left = most - (work::now() - begun);
    if (left <= 0) return false;
    lp.set_work_limit(left);
    LpOptions o;
    o.tol = opt.tol;
    o.primal_first = true;
    o.iteration_limit = kIterations;
    o.time_limit = opt.time_limit - clock.elapsed();
    const LpStatus st = lp.solve(o);
    res->sample_iterations += lp.iterations();
    if (st != LpStatus::Optimal && st != LpStatus::IterationLimit) return false;
    // Only a point of the LP says anything: from a basis that is not feasible the dual simplex goes on, through others.
    const std::vector<double> x = lp.col_values(), a = lp.row_activities();
    const auto within = [](double v, double lo, double hi) {
      const double tol = 1e-6 * std::max(1.0, std::abs(v));
      return v >= lo - tol && v <= hi + tol;
    };
    for (Index i = 0; i < p.num_rows(); ++i) {
      if (!within(a[i], p.row_lb[i], p.row_ub[i])) return false;
    }
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (!within(x[j], p.col_lb[j], p.col_ub[j])) return false;
    }
    size_t kept = 0;
    for (const CentreColumn& c : at) {
      if ((c.upper ? p.col_ub[c.col] - x[c.col] : x[c.col] - p.col_lb[c.col]) <= opt.moved) at[kept++] = c;
    }
    res->sample_moved += static_cast<Index>(at.size() - kept);
    if (st == LpStatus::Optimal && kept == at.size()) return true;
    at.resize(kept);
    from = lp.get_basis();
  }
  return false;
}

CentreFix centre_fix(const MipProblem& p, const Basis& basis, const CentreFixOptions& opt) {
  CentreFix res;
  const long long begun = work::now();
  const Timer clock;
  for (Index j = 0; j < p.num_cols(); ++j) res.integers += free_integer(p, j);
  CentreFixOptions rest = opt;
  rest.min_columns = std::max({static_cast<Index>(1), opt.min_columns,
                               static_cast<Index>(std::ceil(opt.min_share * static_cast<double>(res.integers) - 1e-9))});
  if (res.integers < rest.min_columns) {
    res.outcome = CentreFixOutcome::Few;
    return res;
  }
  long long centre_work = opt.work_limit;
  if (!opt.vertex.empty() && !basis.empty()) {
    if (factor_budget(p, opt) < 0) {
      res.outcome = CentreFixOutcome::Memory;
      return res;
    }
    const long long most = opt.sample_work > 0 ? opt.sample_work : std::numeric_limits<long long>::max() / 2;
    const bool held = sample_held(p, basis, rest.min_columns, opt, most, &res);
    res.work_sample = res.work = work::now() - begun;
    if (!held) return res;
    if (centre_work > 0) centre_work = std::max(1LL, centre_work - res.work_sample);
  }
  IpmResult centre;
  const std::vector<double> none(static_cast<size_t>(p.num_cols()), 0.0);
  const bool found = interior_point(p, none, opt, opt.time_limit - clock.elapsed(), centre_work, &centre, &res.outcome);
  res.centre_iterations = centre.iterations;
  res.work_centre = res.work = work::now() - begun;
  if (!found) return res;
  if (rest.simplex_work == 0) rest.simplex_work = std::max(1LL, res.work_centre / 10);
  std::vector<CentreColumn> at = columns_at_bound(p, centre.x, opt);
  work::add(p.num_cols());
  res.candidates = static_cast<Index>(at.size());
  if (res.candidates < rest.min_columns) {
    res.outcome = CentreFixOutcome::Few;
  } else {
    rest.time_limit = opt.time_limit - clock.elapsed();
    certify_at_bound(p, basis, std::move(at), rest, &res);
  }
  res.work = work::now() - begun;
  return res;
}

namespace {
std::atomic<long long> g_counts[4];
}  // namespace

CentreFixCounts centre_fix_counts() {
  return {g_counts[0].load(), g_counts[1].load(), g_counts[2].load(), g_counts[3].load()};
}

void add_centre_fix_counts(const CentreFixCounts& c) {
  const long long v[4] = {c.steps, c.proven, c.columns, c.restarts};
  for (size_t k = 0; k < 4; ++k) g_counts[k].fetch_add(v[k]);
}

}  // namespace milp
