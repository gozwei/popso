#include "milp/solver/answer_repair.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/log.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

constexpr double kRepairTol = 1e-6;   // the check's tolerance (answer_check.cpp)
constexpr double kRepairAim = 9e-7;   // what a column that is set again may use of it: the rest is its own rounding's
constexpr int kRepairRounds = 3;      // passes over the other columns per trial
constexpr Index kRepairRows = 100;    // more rows missed than this: not tried
constexpr size_t kRepairCols = 100;   // columns tried, the largest values first
constexpr long long kRepairWork = 50'000'000;  // nonzeros read, at most (and at most 1e6 + 10 times the model's)

std::atomic<long long> g_missed{0}, g_tried{0}, g_taken{0};

bool any_miss(const AnswerCheck& c) { return c.rows_missed + c.bounds_missed > 0; }

// The continuous columns of one point, moved one at a time, with the rows and the bounds that it misses.
class Trial {
 public:
  Trial(const Model& model, std::vector<double> x, long long limit)
      : m_(model), rows_(model.A.transpose()), x_(std::move(x)), limit_(limit) {
    work_ += model.num_nonzeros();
    for (Index i = 0; i < m_.num_rows(); ++i) {
      if (row_missed(i)) bad_rows_.insert(i);
    }
    for (Index j = 0; j < m_.num_cols(); ++j) {
      if (bound_missed(j)) bad_cols_.insert(j);
    }
    first_rows_ = bad_rows_, first_cols_ = bad_cols_;
  }

  const std::vector<double>& x() const { return x_; }
  long long work() const { return work_; }
  void add_work(long long n) { work_ += n; }
  bool spent() const { return work_ > limit_; }

  // The continuous columns of the missed rows and with a missed bound, without `not_this`, in the model's order.
  std::vector<Index> columns(Index not_this) {
    std::set<Index> cols;
    const auto add = [&](Index j) {
      if (j != not_this && !is_integral_type(m_.col_type[static_cast<size_t>(j)])) cols.insert(j);
    };
    for (const Index i : bad_rows_) {
      for (Index p = rows_.begin(i); p < rows_.end(i); ++p) {
        if (rows_.value[static_cast<size_t>(p)] != 0.0) add(rows_.index[static_cast<size_t>(p)]);
      }
      work_ += rows_.end(i) - rows_.begin(i);
    }
    for (const Index j : bad_cols_) add(j);
    return {cols.begin(), cols.end()};
  }

  // Column j at v, the others set again: whether no row and no bound is missed then (by this class's sums).
  bool run(Index j, double v) {
    reset();
    set(j, v);
    for (int round = 0; round < kRepairRounds && !clean() && !spent(); ++round) {
      bool moved = false;
      for (const Index k : columns(j)) {
        if (spent()) break;
        const double to = nearest_allowed(k);
        if (to == x_[static_cast<size_t>(k)]) continue;
        set(k, to);
        moved = true;
      }
      if (!moved) break;
    }
    return clean() && !spent();
  }

 private:
  bool clean() const { return bad_rows_.empty() && bad_cols_.empty(); }

  void reset() {
    for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) x_[static_cast<size_t>(it->first)] = it->second;
    undo_.clear();
    bad_rows_ = first_rows_, bad_cols_ = first_cols_;
  }

  void set(Index j, double v) {
    undo_.emplace_back(j, x_[static_cast<size_t>(j)]);
    x_[static_cast<size_t>(j)] = v;
    if (bound_missed(j)) {
      bad_cols_.insert(j);
    } else {
      bad_cols_.erase(j);
    }
    for (Index p = m_.A.begin(j); p < m_.A.end(j); ++p) {
      const Index i = m_.A.index[static_cast<size_t>(p)];
      if (row_missed(i)) {
        bad_rows_.insert(i);
      } else {
        bad_rows_.erase(i);
      }
    }
  }

  // Row i's activity without column `skip`, error-free (exact_dot.hpp).
  struct Sum {
    double hi = 0.0, lo = 0.0, abs = 0.0, count = 0.0;
    // side - the sum, as hi + lo.
    std::pair<double, double> from(double side) const {
      double r_hi = 0.0, r_lo = 0.0;
      exact::dot2_finish(side, hi, lo, abs, count, r_hi, r_lo);
      return {r_hi, r_lo};
    }
  };
  Sum row_sum(Index i, Index skip) {
    Sum s;
    for (Index p = rows_.begin(i); p < rows_.end(i); ++p) {
      const Index j = rows_.index[static_cast<size_t>(p)];
      const double a = rows_.value[static_cast<size_t>(p)], v = x_[static_cast<size_t>(j)];
      if (j == skip || v == 0.0) continue;
      exact::dot2_add(s.hi, s.lo, a, v);
      const double t = a * v;
      s.abs += std::abs(t);
      s.count += 1.0;
    }
    work_ += rows_.end(i) - rows_.begin(i);
    return s;
  }

  bool row_missed(Index i) {
    const double lb = m_.row_lb[static_cast<size_t>(i)], ub = m_.row_ub[static_cast<size_t>(i)];
    if (!std::isfinite(lb) && !std::isfinite(ub)) return false;
    const Sum s = row_sum(i, -1);
    return (std::isfinite(lb) && !(s.from(lb).first <= kRepairTol)) ||
           (std::isfinite(ub) && !(-s.from(ub).first <= kRepairTol));
  }

  bool bound_missed(Index j) const {
    const size_t k = static_cast<size_t>(j);
    return m_.col_lb[k] - x_[k] > kRepairTol || x_[k] - m_.col_ub[k] > kRepairTol;
  }

  // The value nearest to column k's that its bounds allow and its rows within kRepairAim, the other columns as they are;
  // its own value when there is none.
  double nearest_allowed(Index k) {
    double lo = m_.col_lb[static_cast<size_t>(k)], hi = m_.col_ub[static_cast<size_t>(k)];
    for (Index p = m_.A.begin(k); p < m_.A.end(k); ++p) {
      const Index i = m_.A.index[static_cast<size_t>(p)];
      const double a = m_.A.value[static_cast<size_t>(p)];
      if (a == 0.0) continue;
      const Sum rest = row_sum(i, k);
      for (const bool upper : {false, true}) {
        const double side = upper ? m_.row_ub[static_cast<size_t>(i)] : m_.row_lb[static_cast<size_t>(i)];
        if (!std::isfinite(side)) continue;
        // a x_k <= side - rest + kRepairAim (>= side - rest - kRepairAim), the quotient rounded into the interval.
        const auto [r_hi, r_lo] = rest.from(side);
        const double aim = upper ? kRepairAim : -kRepairAim;
        const double n_hi = r_hi + aim;
        const double n_lo = exact::two_sum_err(r_hi, aim, n_hi) + r_lo;
        const double q = (n_hi + n_lo) / a;
        if (!std::isfinite(q)) continue;
        const double left = (std::fma(-q, a, n_hi) + n_lo) / a;  // the quotient less q
        if (upper == (a > 0.0)) {
          hi = std::min(hi, left < 0.0 ? std::nextafter(q, -kInf) : q);
        } else {
          lo = std::max(lo, left > 0.0 ? std::nextafter(q, kInf) : q);
        }
      }
    }
    const double v = x_[static_cast<size_t>(k)];
    // Two neighbouring doubles with the whole interval between them: the nearer one, its rounding within the tolerance.
    if (lo > hi && std::nextafter(hi, kInf) < lo) return v;
    if (lo > hi) return v <= hi ? hi : lo;
    return v < lo ? lo : v > hi ? hi : v;
  }

  const Model& m_;
  const SparseMatrix rows_;
  std::vector<double> x_;
  long long limit_, work_ = 0;
  std::set<Index> bad_rows_, bad_cols_, first_rows_, first_cols_;
  std::vector<std::pair<Index, double>> undo_;
};

// The objective at y less the one at x, exactly, above 0 when y is worse; one ulp of the largest term at either.
std::pair<double, double> objective_worse(const Model& m, const std::vector<double>& x, const std::vector<double>& y) {
  ExactSum d(0.0);
  double term = 0.0;
  for (size_t j = 0; j < x.size(); ++j) {
    term = std::max({term, std::abs(m.obj[j] * x[j]), std::abs(m.obj[j] * y[j])});
    if (x[j] == y[j]) continue;
    d.add_product(m.obj[j], y[j]);
    d.add_product(-m.obj[j], x[j]);
  }
  return {m.sense == ObjSense::Maximize ? -d.value() : d.value(), std::nextafter(term, kInf) - term};
}

}  // namespace

int answer_repair_mode() {
  const char* v = std::getenv("MILP_ANSWER_REPAIR");
  return v ? static_cast<int>(std::clamp(std::strtol(v, nullptr, 10), 0L, 2L)) : 1;  // 1 by default since T-0938
}

AnswerRepairCounts answer_repair_counts() { return {g_missed.load(), g_tried.load(), g_taken.load()}; }

AnswerRepair repair_answer(const Model& model, const SolverParams& params, SolveResult& r) {
  AnswerRepair a;
  if (!r.has_solution || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical() ||
      !model.objectives.empty() || static_cast<Index>(r.x.size()) != model.num_cols()) {
    return a;
  }
  switch (r.status) {  // a point that is an answer, or the best one at a stop
    case Status::Optimal:
    case Status::TimeLimit:
    case Status::NodeLimit:
    case Status::MemoryLimit:
    case Status::IterationLimit:
    case Status::Interrupted:
    case Status::NumericalError:
      break;
    default:
      return a;
  }
  // The point as returned, and with its integer columns rounded; the search starts from the second when that misses.
  const AnswerCheck c = check_answer_exact(model, r.x);
  RoundedPoint rounded = round_integers(model, r.x);
  const AnswerCheck w = rounded.moved ? check_answer_exact(model, rounded.x) : c;
  a.missed = any_miss(c) || any_miss(w);
  if (!a.missed) return a;
  if (!std::all_of(r.x.begin(), r.x.end(), [](double v) { return std::isfinite(v); })) return a;
  if (std::max(c.rows_missed, w.rows_missed) > kRepairRows) {
    a.out_of_work = true;
    return a;
  }
  const long long nnz = model.num_nonzeros();
  Trial trial(model, any_miss(w) ? std::move(rounded.x) : r.x, std::min(kRepairWork, 1'000'000 + 10 * nnz));
  std::vector<Index> cols = trial.columns(-1);
  const auto size = [&r](Index j) { return std::abs(r.x[static_cast<size_t>(j)]); };
  std::stable_sort(cols.begin(), cols.end(), [&](Index p, Index q) { return size(p) > size(q); });
  if (cols.size() > kRepairCols) cols.resize(kRepairCols), a.out_of_work = true;
  for (const Index j : cols) {
    const double v = r.x[static_cast<size_t>(j)];
    for (const double to : {std::nextafter(v, -kInf), std::nextafter(v, kInf)}) {
      if (trial.spent()) break;
      ++a.trials;
      if (!trial.run(j, to)) continue;
      // The point returned: the continuous columns of the trial, the integer ones as they came.
      std::vector<double> y = r.x;
      Index moved = 0;
      for (size_t k = 0; k < y.size(); ++k) {
        if (is_integral_type(model.col_type[k]) || y[k] == trial.x()[k]) continue;
        y[k] = trial.x()[k];
        ++moved;
      }
      trial.add_work(2 * nnz);
      if (any_miss(check_answer_exact(model, y))) continue;
      const RoundedPoint yr = round_integers(model, y);
      if (yr.moved && any_miss(check_answer_exact(model, yr.x))) continue;
      const auto [worse, ulp] = objective_worse(model, r.x, y);
      if (!(worse <= ulp)) {
        SolveResult after;  // the gap test reads these four only
        after.status = Status::Optimal;
        after.has_solution = true;
        after.objective = model.exact_objective_value(0, y);
        after.bound = r.bound;
        if (!std::isfinite(after.objective) || !std::isfinite(after.bound) || gap_left_open(model, params, after)) continue;
      }
      a.taken = true;
      a.out_of_work = false;
      a.col = j, a.from = v, a.to = to;
      a.others = moved - 1;
      a.worse = worse;
      a.work = trial.work();
      r.x = std::move(y);
      r.objective = model.objective_value(r.x);
      return a;
    }
  }
  a.out_of_work = a.out_of_work || trial.spent();
  a.work = trial.work();
  return a;
}

void answer_repair_step(const Model& model, const SolverParams& params, SolveResult& r) {
  const int mode = answer_repair_mode();
  if (mode == 0) return;
  if (mode == 1 && r.stats.presolve.singleton_out == 0 && r.stats.presolve.subst_roundoff == 0) {
    Logger(params.verbosity).log(2, "Repair of the returned point (MILP_ANSWER_REPAIR): 0 tried, 0 taken; "
                                    "MILP_SINGLETON_OUT moved no bound of this solve and MILP_SUBST_ROUNDOFF changed "
                                    "nothing in it, 0s\n");
    return;
  }
  if (mode == 1 && r.stats.presolve.forcing_short > 0) {
    Logger(params.verbosity).log(2, "Repair of the returned point (MILP_ANSWER_REPAIR): 0 tried, 0 taken; presolve forced "
                                    "%lld row%s only by the slack in doubles (MILP_FORCING_EXACT), 0s\n",
                                 r.stats.presolve.forcing_short, r.stats.presolve.forcing_short == 1 ? "" : "s");
    return;
  }
  const Timer timer;
  const AnswerRepair a = repair_answer(model, params, r);
  const double secs = timer.elapsed();
  const Logger log(params.verbosity);
  if (!a.missed) {
    log.log(2, "Repair of the returned point (MILP_ANSWER_REPAIR): 0 tried, 0 taken; %.3gs\n", secs);
    return;
  }
  g_missed.fetch_add(1);
  if (a.trials > 0) g_tried.fetch_add(1);
  if (!a.taken) {
    log.log(1, "Repair of the returned point (MILP_ANSWER_REPAIR): %d tried, 0 taken; it misses a row or a bound by more "
               "than 1e-6 and stays (%d points tried%s); %lld nonzeros read, %.3gs\n",
            a.trials > 0 ? 1 : 0, a.trials, a.out_of_work ? ", stopped by the limit on the work" : "", a.work, secs);
    return;
  }
  g_taken.fetch_add(1);
  const std::string& name = model.col_names[static_cast<size_t>(a.col)];
  log.log(1, "Repair of the returned point (MILP_ANSWER_REPAIR): 1 tried, 1 taken; the point was moved onto its rows: "
             "column %s from %.17g to the next double %.17g, %d other column%s set again, objective %s by %.3g (%d points "
             "tried); %lld nonzeros read, %.3gs\n",
          name.empty() ? ("#" + std::to_string(a.col)).c_str() : name.c_str(), a.from, a.to, a.others,
          a.others == 1 ? "" : "s", a.worse > 0.0 ? "worse" : "better", std::abs(a.worse), a.trials, a.work, secs);
}

}  // namespace milp
