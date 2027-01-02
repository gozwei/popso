// Tests of the loaded LP of the C API (popso_lp, include/popso.h), through the shared library: random chains of changes
// against fresh solves, every result judged on the LP itself in exact arithmetic, and the contract of each function.
// The steps after a failure of the simplex and the normal route's basis need the internal class: tests/test_loaded_lp.cpp.
//
//   popso_tests_lp_object [chains [seed]]     (default 1000 chains, seed 1)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../exact_optimum.hpp"  // ExactSum
#include "../test_framework.hpp"
#include "popso.h"

// (The gate takes each line that starts with TEST( in a .cpp file under tests/ for a test of popso_tests, and each "[ OK ]"
// in a suite's output for a result of one: tools/gate_verdict.py. This program is a suite of its own, as test_c_api.c.)
#define LP_TEST(name) TEST(name)

namespace {

using milp_test::ExactSum;

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kFeas = 1.01e-6;  // the header's 1e-6, and the rounding of the judge's own comparison

int g_chains = milp_test::sanitized_count(1000, 5);
unsigned g_seed = 1;

struct Row {
  std::vector<int> cols;
  std::vector<double> vals;
  double lb = -kInfinity, ub = kInfinity;
};

// The LP as the test knows it.
struct Lp {
  bool maximize = false;
  double constant = 0.0;
  std::vector<double> cost, lb, ub;
  std::vector<Row> rows;
  int n() const { return static_cast<int>(cost.size()); }
  int m() const { return static_cast<int>(rows.size()); }
};

struct ModelFree {
  void operator()(popso_model* m) const { popso_free(m); }
  void operator()(popso_lp* lp) const { popso_lp_free(lp); }
};
using ModelPtr = std::unique_ptr<popso_model, ModelFree>;
using LpPtr = std::unique_ptr<popso_lp, ModelFree>;

ModelPtr model_of(const Lp& p) {
  ModelPtr m(popso_create());
  REQUIRE(m != nullptr);
  CHECK(popso_add_vars(m.get(), p.n(), p.lb.data(), p.ub.data(), p.cost.data(), nullptr, nullptr) == POPSO_OK);
  for (const Row& r : p.rows)
    CHECK(popso_add_row(m.get(), static_cast<int>(r.cols.size()), r.cols.data(), r.vals.data(), r.lb, r.ub, nullptr,
                        nullptr) == POPSO_OK);
  CHECK(popso_set_objective_sense(m.get(), p.maximize ? POPSO_MAXIMIZE : POPSO_MINIMIZE) == POPSO_OK);
  CHECK(popso_set_objective_constant(m.get(), p.constant) == POPSO_OK);
  CHECK(popso_set_param(m.get(), "threads", 1) == POPSO_OK);
  CHECK(popso_set_param(m.get(), "time_limit", 60) == POPSO_OK);
  CHECK(popso_set_param(m.get(), "mem_limit", static_cast<double>(milp_test::kTestMemLimitMb)) == POPSO_OK);
  return m;
}

LpPtr load(const Lp& p) {
  const ModelPtr m = model_of(p);
  popso_lp* lp = nullptr;
  CHECK(popso_lp_create(m.get(), &lp) == POPSO_OK);
  REQUIRE(lp != nullptr);
  return LpPtr(lp);
}

// The exact activity of each row at x (or of a direction), and the largest of its terms.
void activities(const Lp& p, const std::vector<double>& x, std::vector<ExactSum>& sum, std::vector<double>& largest) {
  sum.assign(p.rows.size(), ExactSum());
  largest.assign(p.rows.size(), 0.0);
  for (size_t i = 0; i < p.rows.size(); ++i) {
    for (size_t k = 0; k < p.rows[i].cols.size(); ++k) {
      const double a = p.rows[i].vals[k], v = x[static_cast<size_t>(p.rows[i].cols[k])];
      sum[i].add(a, v);
      largest[i] = std::max(largest[i], std::abs(a * v));
    }
  }
}

void check_point(const Lp& p, const std::vector<double>& x) {
  std::vector<ExactSum> sum;
  std::vector<double> largest;
  activities(p, x, sum, largest);
  for (size_t j = 0; j < x.size(); ++j) CHECK(x[j] >= p.lb[j] - kFeas && x[j] <= p.ub[j] + kFeas);
  for (size_t i = 0; i < sum.size(); ++i) {
    const double room = kFeas + 1e-15 * largest[i];
    CHECK(sum[i].value() >= p.rows[i].lb - room && sum[i].value() <= p.rows[i].ub + room);
  }
}

// -A^T y without any rounding, and the largest term of each entry.
void minus_aty(const Lp& p, const std::vector<double>& y, std::vector<ExactSum>& sum, std::vector<double>& largest) {
  sum.assign(p.cost.size(), ExactSum());
  largest.assign(p.cost.size(), 0.0);
  for (size_t i = 0; i < p.rows.size(); ++i) {
    for (size_t k = 0; k < p.rows[i].cols.size(); ++k) {
      const size_t j = static_cast<size_t>(p.rows[i].cols[k]);
      sum[j].add(-p.rows[i].vals[k], y[i]);
      largest[j] = std::max(largest[j], std::abs(p.rows[i].vals[k] * y[i]));
    }
  }
}

// How often a chain of changes did what.
struct Changes {
  int bounds = 0, rows_added = 0, rows_deleted = 0, costs = 0, vars_added = 0, vars_deleted = 0;
  int basic_deleted = 0;  // deletions of variables with a basic one among them
  int no_vars = 0;        // LPs that had no variable left
  void add(const Changes& c) {
    bounds += c.bounds, rows_added += c.rows_added, rows_deleted += c.rows_deleted, costs += c.costs;
    vars_added += c.vars_added, vars_deleted += c.vars_deleted, basic_deleted += c.basic_deleted, no_vars += c.no_vars;
  }
  // Every kind comes up often in so many chains.
  void check(int chains) const {
    std::printf(
        "    changes: %d of bounds, %d of costs, rows added %d and deleted %d times, variables added %d and deleted %d "
        "times (%d with a basic one, %d all there were)\n",
        bounds, costs, rows_added, rows_deleted, vars_added, vars_deleted, basic_deleted, no_vars);
    CHECK(std::min({bounds, costs, rows_added, rows_deleted, vars_added, vars_deleted}) > chains / 2);
    CHECK(4 * basic_deleted > chains && 50 * no_vars > chains);
  }
};

struct Tally {
  int optimal = 0, infeasible = 0, crossed = 0, unbounded = 0;
  int inexact = 0;  // dual rays that dropped an entry at rounding level on an infinite bound
  long long iterations = 0;
  int edge = 0;          // Optimal but for rounding, where popso_solve says Unbounded
  int fresh_failed = 0;  // popso_solve ended with a numerical error
  int failed = 0;        // the loaded LP did (allowed with near copies, or where popso_solve does too)
  int refused = 0;       // it did, popso_solve says unbounded: the ray is not confirmed, by an LP loaded afresh neither
  Changes done;
};

// The dual ray proves that p has no point: exactly, but for entries at rounding level on infinite bounds.
void check_dual_ray(const Lp& p, const popso_lp* lp, Tally& tally) {
  std::vector<double> y(p.rows.size()), d(p.cost.size());
  CHECK(popso_lp_get_dual_ray(lp, y.data(), p.m(), d.data(), p.n()) == POPSO_OK);
  double big = 0.0;
  ExactSum total;
  for (size_t i = 0; i < y.size(); ++i) {
    big = std::max(big, std::abs(y[i]));
    if (y[i] == 0.0) continue;
    const double side = y[i] > 0.0 ? p.rows[i].lb : p.rows[i].ub;
    REQUIRE(std::isfinite(side));
    total.add(y[i], side);
  }
  CHECK(big >= 1.0 && big < 2.0);
  std::vector<ExactSum> exact;
  std::vector<double> largest;
  minus_aty(p, y, exact, largest);
  bool dropped = false;
  for (size_t j = 0; j < d.size(); ++j) {
    const double bound = exact[j].sign() > 0 ? p.lb[j] : p.ub[j];
    if (exact[j].sign() != 0 && !std::isfinite(bound)) {
      CHECK(d[j] == 0.0 && std::abs(exact[j].value()) <= 1e-9 * largest[j]);
      dropped = true;
      continue;
    }
    CHECK(std::abs(d[j] - exact[j].value()) <= 1e-15 * largest[j]);
    if (exact[j].sign() != 0) total.add(exact[j], bound);
  }
  CHECK(total.sign() > 0);
  tally.inexact += dropped;
}

// The ray is one of p but for the rounding of its own entries: of the terms of a row, which has at most twelve here, that
// is less than 2e-15. A ray that is wrong by more is no ray: nearly parallel rows bound an LP by a last part in 1e13.
void check_primal_ray(const Lp& p, const popso_lp* lp) {
  std::vector<double> x(p.cost.size()), d(p.cost.size());
  CHECK(popso_lp_get_solution(lp, x.data(), p.n()) == POPSO_OK);
  CHECK(popso_lp_get_primal_ray(lp, d.data(), p.n()) == POPSO_OK);
  check_point(p, x);
  ExactSum gain;
  for (size_t j = 0; j < d.size(); ++j) {
    if (d[j] != 0.0) CHECK(!std::isfinite(d[j] > 0.0 ? p.ub[j] : p.lb[j]));
    gain.add(p.maximize ? p.cost[j] : -p.cost[j], d[j]);
  }
  CHECK(gain.sign() > 0);
  std::vector<ExactSum> sum;
  std::vector<double> largest;
  activities(p, d, sum, largest);
  for (size_t i = 0; i < sum.size(); ++i) {
    if (sum[i].sign() == 0 || !std::isfinite(sum[i].sign() > 0 ? p.rows[i].ub : p.rows[i].lb)) continue;
    CHECK(std::abs(sum[i].value()) <= 2e-15 * largest[i]);
  }
}

// The point is feasible, and the duals prove that no other is better by more than 1e-7 (relative). copies: p has nearly
// parallel rows or columns. Their duals and points reach 1e10 and more, so the point's tolerance and the last bits of the
// activities and reduced costs, times those numbers, count too; and a copy's reduced cost can be within the simplex's dual
// tolerance, on either side of 0.
void check_optimum(const Lp& p, const popso_lp* lp, bool copies) {
  std::vector<double> x(p.cost.size()), y(p.rows.size()), d(p.cost.size());
  double objective = 0.0;
  CHECK(popso_lp_get_objective(lp, &objective) == POPSO_OK);
  if (p.m() > 0) CHECK(popso_lp_get_duals(lp, y.data(), p.m()) == POPSO_OK);
  if (p.n() > 0) {
    CHECK(popso_lp_get_solution(lp, x.data(), p.n()) == POPSO_OK);
    CHECK(popso_lp_get_reduced_costs(lp, d.data(), p.n()) == POPSO_OK);
  }
  check_point(p, x);
  ExactSum value;
  value.add(p.constant);
  for (size_t j = 0; j < x.size(); ++j) value.add(p.cost[j], x[j]);
  CHECK_NEAR(objective, value.value(), 1e-12 * std::max(1.0, std::abs(objective)));
  const double sense = p.maximize ? -1.0 : 1.0;
  ExactSum bound;
  double loss = 0.0;  // of entries at the dual tolerance on infinite bounds: |d_j| |x_j|; copies: of the rounding as well
  bound.add(p.constant);
  // `at` may miss its bound by off; the dual itself is known to noise.
  const auto side = [&](double dual, double lb, double ub, double at, double off, double noise) {
    const double b = sense * dual > 0.0 ? lb : ub;
    if (dual == 0.0) return;
    if (std::isfinite(b)) {
      bound.add(dual, b);
      if (copies) loss += off * std::abs(dual);
      if (std::abs(dual) <= noise) loss += std::abs(dual * (at - b));
    } else {
      CHECK(std::abs(dual) <= 1e-6 + noise);
      loss += std::abs(dual * at);
    }
  };
  std::vector<ExactSum> sum, reduced;
  std::vector<double> largest;
  activities(p, x, sum, largest);
  for (size_t i = 0; i < y.size(); ++i)
    side(y[i], p.rows[i].lb, p.rows[i].ub, sum[i].value(), kFeas + 1e-15 * largest[i], 0.0);
  minus_aty(p, y, reduced, largest);
  for (size_t j = 0; j < d.size(); ++j) {
    reduced[j].add(p.cost[j]);
    CHECK(std::abs(d[j] - reduced[j].value()) <= 1e-13 * std::max(std::abs(p.cost[j]), largest[j]));
    side(d[j], p.lb[j], p.ub[j], x[j], kFeas, copies ? std::max(1e-7, 5e-15 * largest[j]) : 0.0);
  }
  CHECK_NEAR(objective, bound.value(), 1e-7 * std::max(1.0, std::abs(objective)) + loss);
}

bool crossed(const Lp& p) {
  bool none = false;
  for (int j = 0; j < p.n(); ++j) none = none || p.lb[j] > p.ub[j];
  for (const Row& r : p.rows) none = none || r.lb > r.ub;
  return none;
}

// Judges the solved lp's result on p. copies: p has nearly parallel rows, and a numerical error is an answer too.
void check_result(const Lp& p, const popso_lp* lp, Tally& tally, bool copies = false) {
  const int status = popso_lp_get_status(lp);
  CHECK(popso_lp_num_vars(lp) == p.n() && popso_lp_num_rows(lp) == p.m());
  long long iterations = -1;
  CHECK(popso_lp_get_iterations(lp, &iterations) == POPSO_OK && iterations >= 0);
  tally.iterations += iterations;
  double value = 0.0;
  std::vector<double> v(static_cast<size_t>(p.n() + p.m()) + 1);
  if (status != POPSO_STATUS_OPTIMAL) CHECK(popso_lp_get_objective(lp, &value) == POPSO_ERROR_NO_SOLUTION);
  if (status != POPSO_STATUS_UNBOUNDED) CHECK(popso_lp_get_primal_ray(lp, v.data(), p.n()) == POPSO_ERROR_NO_SOLUTION);
  if (status != POPSO_STATUS_INFEASIBLE)
    CHECK(popso_lp_get_dual_ray(lp, v.data(), p.m(), nullptr, 0) == POPSO_ERROR_NO_SOLUTION);
  if (status == POPSO_STATUS_OPTIMAL) {
    ++tally.optimal;
    check_optimum(p, lp, copies);
  } else if (status == POPSO_STATUS_NUMERICAL_ERROR && copies) {
    ++tally.failed;
  } else if (status == POPSO_STATUS_UNBOUNDED) {
    ++tally.unbounded;
    check_primal_ray(p, lp);
  } else if (status == POPSO_STATUS_INFEASIBLE && crossed(p)) {
    ++tally.crossed;
    CHECK(popso_lp_get_dual_ray(lp, v.data(), p.m(), nullptr, 0) == POPSO_ERROR_NO_SOLUTION);
  } else if (CHECK_EQ(status, POPSO_STATUS_INFEASIBLE)) {
    ++tally.infeasible;
    check_dual_ray(p, lp, tally);
  }
  // The basis: as many basic entries as rows, and no bound that is not there.
  std::vector<int> col(static_cast<size_t>(p.n())), row(static_cast<size_t>(p.m()));
  CHECK(popso_lp_get_basis(lp, col.data(), row.data()) == POPSO_OK);
  CHECK(std::count(col.begin(), col.end(), POPSO_BASIS_BASIC) + std::count(row.begin(), row.end(), POPSO_BASIS_BASIC) ==
        p.m());
}

// In the optimal basis some nonbasic variable or row with an infinite bound costs nothing, but for rounding.
bool free_direction(const Lp& p, const popso_lp* lp) {
  std::vector<double> y(p.rows.size() + 1), d(p.cost.size() + 1);
  std::vector<int> col(d.size()), row(y.size());
  CHECK(popso_lp_get_duals(lp, y.data(), p.m()) == POPSO_OK);
  CHECK(popso_lp_get_reduced_costs(lp, d.data(), p.n()) == POPSO_OK);
  CHECK(popso_lp_get_basis(lp, col.data(), row.data()) == POPSO_OK);
  const auto open = [](double dual, int status, double lb, double ub) {
    return status != POPSO_BASIS_BASIC && std::abs(dual) < 1e-12 && !(std::isfinite(lb) && std::isfinite(ub));
  };
  bool found = false;
  for (size_t j = 0; j < p.cost.size(); ++j) found = found || open(d[j], col[j], p.lb[j], p.ub[j]);
  for (size_t i = 0; i < p.rows.size(); ++i) found = found || open(y[i], row[i], p.rows[i].lb, p.rows[i].ub);
  return found;
}

// lp's result, judged by check_result before, is the one of popso_solve on the same LP: status, and objective to 1e-7
// (relative).
void check_against_fresh(const Lp& p, const popso_lp* lp, Tally& tally) {
  const ModelPtr m = model_of(p);
  CHECK(popso_solve(m.get()) == POPSO_OK);
  const int fresh = popso_get_status(m.get()), status = popso_lp_get_status(lp);
  if (fresh == POPSO_STATUS_INF_OR_UNBD) {
    CHECK(status == POPSO_STATUS_INFEASIBLE || status == POPSO_STATUS_UNBOUNDED);
    return;
  }
  if (fresh == POPSO_STATUS_NUMERICAL_ERROR) {
    ++tally.fresh_failed;
    return;
  }
  // The costs along a direction without end add up to 0 but for their rounding: both answers are right.
  if (status == POPSO_STATUS_OPTIMAL && fresh == POPSO_STATUS_UNBOUNDED && free_direction(p, lp)) {
    ++tally.edge;
    return;
  }
  if (!CHECK_EQ(status, fresh))
    std::fprintf(stderr, "    loaded: %s, fresh: %s\n", popso_status_string(status), popso_status_string(fresh));
  if (status != POPSO_STATUS_OPTIMAL || fresh != POPSO_STATUS_OPTIMAL) return;
  double a = 0.0, b = 0.0;
  CHECK(popso_lp_get_objective(lp, &a) == POPSO_OK && popso_get_objective(m.get(), &b) == POPSO_OK);
  CHECK_NEAR(a, b, 1e-7 * std::max(1.0, std::abs(b)));
}

int fresh_status(const Lp& p) {
  const ModelPtr m = model_of(p);
  CHECK(popso_solve(m.get()) == POPSO_OK);
  return popso_get_status(m.get());
}

int loaded_afresh_status(const Lp& p) {
  const LpPtr lp = load(p);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
  return popso_lp_get_status(lp.get());
}

// Random LPs around a planted point, and changes to them. copies: half of the rows, and of the variables added later, are
// nearly parallel to one before them.
class Chain {
 public:
  explicit Chain(unsigned seed, bool copies = false) : rng_(seed), copies_(copies) {
    // One in four with rows and columns of very different sizes.
    wide_ = below(4) == 0;
    const int n = 1 + below(9), m = below(9);
    p.maximize = below(2) == 0;
    p.constant = below(3) == 0 ? below(100) - 50 : 0.0;
    for (int j = 0; j < n; ++j) {
      unit_.push_back(wide_ ? std::pow(10.0, below(5) - 2) : 1.0);
      at_.push_back((below(17) - 8) * 0.5 * unit_.back());
      p.cost.push_back(below(5) == 0 ? 0.0 : (below(19) - 9) / unit_.back());
      p.lb.push_back(0.0);
      p.ub.push_back(0.0);
      box(p.lb.back(), p.ub.back(), at_.back(), unit_.back());
    }
    for (int i = 0; i < m; ++i) p.rows.push_back(row());
  }

  int below(int k) { return static_cast<int>(rng_() % static_cast<unsigned>(k)); }

  // Bounds around `at`, 1 in 12 anywhere; each side is missing now and then.
  void box(double& lb, double& ub, double at, double unit) {
    const double mid = below(12) == 0 ? (below(41) - 20) * unit : at;
    const int kind = below(10);
    lb = kind == 0 || kind == 1 ? -kInfinity : mid - below(12) * 0.5 * unit;
    ub = kind == 0 || kind == 2 || kind == 3 ? kInfinity : mid + below(12) * 0.5 * unit;
    if (kind == 4) lb = ub = mid;
    if (kind == 5 && below(12) == 0) std::swap(lb, ub);  // mostly crossed
  }

  Row row() {
    Row r;
    const double unit = wide_ ? std::pow(10.0, below(7) - 3) : 1.0;
    double activity = 0.0;
    if (copies_ && p.m() > 0 && below(2) == 0) {
      // Each entry off by up to three parts in 1e7 to 1e13, on the row's own side or the other.
      r = p.rows[static_cast<size_t>(below(p.m()))];
      const double factors[] = {1.0, -1.0, 2.0, -3.0}, factor = factors[below(4)], part = std::pow(10.0, -7 - below(7));
      for (size_t k = 0; k < r.cols.size(); ++k) {
        r.vals[k] *= factor * (1.0 + (below(7) - 3) * part);
        activity += r.vals[k] * at_[static_cast<size_t>(r.cols[k])];
      }
      box(r.lb, r.ub, activity, unit);
      return r;
    }
    for (int j = 0; j < p.n(); ++j) {
      const int a = below(2) == 0 ? 0 : below(19) - 9;
      if (a == 0) continue;
      r.cols.push_back(j);
      r.vals.push_back(a * unit / unit_[static_cast<size_t>(j)]);
      activity += r.vals.back() * at_[static_cast<size_t>(j)];
    }
    box(r.lb, r.ub, activity, unit);
    return r;
  }

  double random_cost(double unit) { return below(5) == 0 ? 0.0 : (below(19) - 9) / unit; }

  // Costs of one to three variables, now and then of all, in any order.
  void change_costs(popso_lp* lp) {
    std::vector<int> which;
    if (below(4) == 0) {
      for (int j = p.n(); j-- > 0;) which.push_back(j);
    } else {
      for (int k = 1 + below(3); k > 0; --k) which.push_back(below(p.n()));  // one may come twice: the last holds
    }
    std::vector<double> cost;
    for (const int j : which) {
      cost.push_back(random_cost(unit_[static_cast<size_t>(j)]));
      p.cost[static_cast<size_t>(j)] = cost.back();
    }
    CHECK(popso_lp_set_costs(lp, static_cast<int>(which.size()), which.data(), cost.data()) == POPSO_OK);
    ++done.costs;
  }

  // One to three variables behind the others. Most are 0 at the planted point, which then stays one of the rows.
  void add_vars(popso_lp* lp) {
    std::vector<int> starts{0}, rows;
    std::vector<double> vals, lb, ub, obj;
    for (int k = 1 + below(3); k > 0; --k) {
      const int n = p.n();
      std::vector<std::pair<int, double>> column;
      if (copies_ && n > 0 && below(2) == 0) {
        // Nearly parallel to one before it, as row() does it, and the cost too or not.
        const int like = below(n);
        const double factors[] = {1.0, -1.0, 2.0, -3.0}, factor = factors[below(4)], part = std::pow(10.0, -7 - below(7));
        for (int i = 0; i < p.m(); ++i) {
          const Row& r = p.rows[static_cast<size_t>(i)];
          for (size_t t = 0; t < r.cols.size(); ++t) {
            if (r.cols[t] == like) column.emplace_back(i, r.vals[t] * factor * (1.0 + (below(7) - 3) * part));
          }
        }
        unit_.push_back(unit_[static_cast<size_t>(like)]);
        obj.push_back(below(2) == 0 ? p.cost[static_cast<size_t>(like)] * factor * (1.0 + (below(7) - 3) * part)
                                    : random_cost(unit_.back()));
      } else {
        unit_.push_back(wide_ ? std::pow(10.0, below(5) - 2) : 1.0);
        for (int i = 0; i < p.m(); ++i) {
          const int a = below(2) == 0 ? 0 : below(19) - 9;
          if (a == 0) continue;
          double row_unit = 0.0;
          const Row& r = p.rows[static_cast<size_t>(i)];
          for (size_t t = 0; t < r.cols.size(); ++t)
            row_unit = std::max(row_unit, std::abs(r.vals[t]) * unit_[static_cast<size_t>(r.cols[t])]);
          column.emplace_back(i, a * (row_unit > 0.0 ? row_unit / 9.0 : 1.0) / unit_.back());
        }
        obj.push_back(random_cost(unit_.back()));
      }
      at_.push_back(below(4) == 0 ? (below(17) - 8) * 0.5 * unit_.back() : 0.0);
      lb.push_back(0.0);
      ub.push_back(0.0);
      box(lb.back(), ub.back(), at_.back(), unit_.back());
      p.cost.push_back(obj.back());
      p.lb.push_back(lb.back());
      p.ub.push_back(ub.back());
      // As a caller may give it: unsorted, a row in two parts, a zero.
      for (size_t t = column.size(); t-- > 0;) {
        const auto [i, a] = column[t];
        p.rows[static_cast<size_t>(i)].cols.push_back(n);
        p.rows[static_cast<size_t>(i)].vals.push_back(a);
        const bool parts = below(4) == 0;
        rows.push_back(i);
        vals.push_back(parts ? 0.5 * a : a);
        if (parts) rows.push_back(i), vals.push_back(0.5 * a);
      }
      if (p.m() > 0 && below(4) == 0) rows.push_back(below(p.m())), vals.push_back(0.0);
      starts.push_back(static_cast<int>(rows.size()));
    }
    CHECK(popso_lp_add_vars(lp, static_cast<int>(lb.size()), starts.data(), rows.data(), vals.data(), lb.data(), ub.data(),
                            obj.data()) == POPSO_OK);
    ++done.vars_added;
  }

  // About a third of the variables, at least one and now and then all of them, the last one first.
  void delete_vars(popso_lp* lp) {
    const bool all = below(20) == 0;
    std::vector<int> gone, to, status(static_cast<size_t>(p.n()));
    for (int j = 0; j < p.n(); ++j) {
      if (all || below(3) == 0) gone.push_back(j);
    }
    if (gone.empty()) gone.push_back(below(p.n()));
    CHECK(popso_lp_get_basis(lp, status.data(), nullptr) == POPSO_OK);
    bool basic = false;
    int left = 0;
    for (int j = 0; j < p.n(); ++j) {
      const size_t s = static_cast<size_t>(j), w = static_cast<size_t>(left);
      if (std::find(gone.begin(), gone.end(), j) != gone.end()) {
        to.push_back(-1);
        basic = basic || status[s] == POPSO_BASIS_BASIC;
        continue;
      }
      to.push_back(left++);
      p.cost[w] = p.cost[s], p.lb[w] = p.lb[s], p.ub[w] = p.ub[s];
      unit_[w] = unit_[s], at_[w] = at_[s];
    }
    for (std::vector<double>* v : {&p.cost, &p.lb, &p.ub, &unit_, &at_}) v->resize(static_cast<size_t>(left));
    for (Row& r : p.rows) {
      Row kept;
      kept.lb = r.lb, kept.ub = r.ub;
      for (size_t t = 0; t < r.cols.size(); ++t) {
        if (to[static_cast<size_t>(r.cols[t])] < 0) continue;
        kept.cols.push_back(to[static_cast<size_t>(r.cols[t])]);
        kept.vals.push_back(r.vals[t]);
      }
      r = kept;
    }
    std::reverse(gone.begin(), gone.end());
    CHECK(popso_lp_delete_vars(lp, static_cast<int>(gone.size()), gone.data()) == POPSO_OK);
    ++done.vars_deleted;
    done.basic_deleted += basic;
    done.no_vars += left == 0;
  }

  // One change to p and to lp.
  void change(popso_lp* lp) {
    const int kind = below(16);
    if (p.n() == 0 || (kind >= 14 && p.n() < 10)) {
      add_vars(lp);
    } else if (kind < 10) {
      change_bounds_or_rows(lp, p.m() > 0 ? kind : kind % 8);  // without rows none to delete
    } else if (kind < 12) {
      change_costs(lp);
    } else {
      delete_vars(lp);
    }
    if (below(8) == 0) set_some_basis(lp);
  }

  void change_bounds_or_rows(popso_lp* lp, int kind) {
    if (kind < 3) {
      ++done.bounds;
      std::vector<int> which;
      std::vector<double> lb, ub;
      for (int k = 1 + below(3); k > 0; --k) {
        const int j = below(p.n());
        const size_t s = static_cast<size_t>(j);
        box(p.lb[s], p.ub[s], at_[s], unit_[s]);
        which.push_back(j);
        lb.push_back(p.lb[s]);
        ub.push_back(p.ub[s]);
      }
      CHECK(popso_lp_set_var_bounds(lp, static_cast<int>(which.size()), which.data(), lb.data(), ub.data()) == POPSO_OK);
    } else if (kind < 6 && p.m() > 0) {
      ++done.bounds;
      const int i = below(p.m());
      Row& r = p.rows[static_cast<size_t>(i)];
      double activity = 0.0, unit = 0.0;
      for (size_t k = 0; k < r.cols.size(); ++k) {
        const size_t j = static_cast<size_t>(r.cols[k]);
        activity += r.vals[k] * at_[j];
        unit = std::max(unit, std::abs(r.vals[k]) * unit_[j]);
      }
      double lb = 0.0, ub = 0.0;
      box(lb, ub, activity, unit > 0.0 ? unit : 1.0);
      const int sides = below(3);
      if (sides != 1) r.lb = lb;
      if (sides != 2) r.ub = ub;
      CHECK(popso_lp_set_row_bounds(lp, 1, &i, sides != 1 ? &lb : nullptr, sides != 2 ? &ub : nullptr) == POPSO_OK);
    } else if (kind < 8 && p.m() < 14) {
      std::vector<int> starts{0}, cols;
      std::vector<double> vals, lb, ub;
      for (int k = 1 + below(3); k > 0; --k) {
        const Row r = row();
        p.rows.push_back(r);
        // As a caller may give it: unsorted, a column in two parts, a zero.
        for (size_t t = r.cols.size(); t-- > 0;) {
          const bool parts = below(4) == 0;
          cols.push_back(r.cols[t]);
          vals.push_back(parts ? 0.5 * r.vals[t] : r.vals[t]);
          if (parts) cols.push_back(r.cols[t]), vals.push_back(0.5 * r.vals[t]);
        }
        if (below(4) == 0) cols.push_back(below(p.n())), vals.push_back(0.0);
        starts.push_back(static_cast<int>(cols.size()));
        lb.push_back(r.lb);
        ub.push_back(r.ub);
      }
      CHECK(popso_lp_add_rows(lp, static_cast<int>(lb.size()), starts.data(), cols.data(), vals.data(), lb.data(),
                              ub.data()) == POPSO_OK);
      ++done.rows_added;
    } else if (p.m() > 0) {
      std::vector<int> gone;
      for (int i = 0; i < p.m(); ++i) {
        if (below(3) == 0) gone.push_back(i);
      }
      if (gone.empty()) gone.push_back(below(p.m()));
      std::vector<Row> left;
      for (int i = 0; i < p.m(); ++i) {
        if (std::find(gone.begin(), gone.end(), i) == gone.end()) left.push_back(p.rows[static_cast<size_t>(i)]);
      }
      p.rows = left;
      std::reverse(gone.begin(), gone.end());
      CHECK(popso_lp_delete_rows(lp, static_cast<int>(gone.size()), gone.data()) == POPSO_OK);
      ++done.rows_deleted;
    }
  }

  void set_some_basis(popso_lp* lp) {
    if (below(3) == 0) {
      CHECK(popso_lp_set_basis(lp, nullptr, nullptr) == POPSO_OK);
      return;
    }
    // Any choice of basic entries, singular ones too, and any side for the others.
    std::vector<int> status(static_cast<size_t>(p.n() + p.m()));
    for (int& s : status) s = 1 + below(3);
    for (int left = p.m(); left > 0;) {
      int& s = status[static_cast<size_t>(below(p.n() + p.m()))];
      if (s != POPSO_BASIS_BASIC) s = POPSO_BASIS_BASIC, --left;
    }
    CHECK(popso_lp_set_basis(lp, status.data(), status.data() + p.n()) == POPSO_OK);
  }

  Lp p;
  Changes done;

 private:
  std::mt19937 rng_;
  bool wide_ = false, copies_ = false;
  std::vector<double> unit_, at_;
};

void print(const Lp& p) {
  std::fprintf(stderr, "    %s, constant %.17g\n", p.maximize ? "max" : "min", p.constant);
  for (size_t j = 0; j < p.cost.size(); ++j)
    std::fprintf(stderr, "    x%zu: cost %.17g, in [%.17g, %.17g]\n", j, p.cost[j], p.lb[j], p.ub[j]);
  for (const Row& r : p.rows) {
    std::fprintf(stderr, "    %.17g <=", r.lb);
    for (size_t k = 0; k < r.cols.size(); ++k) std::fprintf(stderr, " %+.17g x%d", r.vals[k], r.cols[k]);
    std::fprintf(stderr, " <= %.17g\n", r.ub);
  }
}

// copies: chains with nearly parallel rows. Their results are judged alone: with such rows two right answers can differ by
// the tolerances.
Tally run_chains(int chains, unsigned seed, bool copies) {
  Tally tally;
  for (int c = 0; c < chains; ++c) {
    const unsigned s = seed * 1000003u + static_cast<unsigned>(c);
    const int before = milp_test::context().failures;
    Chain chain(s, copies);
    const LpPtr lp = load(chain.p);
    CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_NOT_SOLVED);
    const int length = 6 + chain.below(14);
    for (int step = 0; step <= length; ++step) {
      if (step > 0) {
        chain.change(lp.get());
        CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_NOT_SOLVED);
      }
      CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
      // Rows can be parallel up to rounding without near copies too.
      if (!copies && popso_lp_get_status(lp.get()) == POPSO_STATUS_NUMERICAL_ERROR) {
        const int fresh = fresh_status(chain.p);
        if (fresh == POPSO_STATUS_NUMERICAL_ERROR) {
          ++tally.failed;
          continue;
        }
        if (fresh == POPSO_STATUS_UNBOUNDED && loaded_afresh_status(chain.p) == POPSO_STATUS_NUMERICAL_ERROR) {
          ++tally.refused;
          continue;
        }
      }
      check_result(chain.p, lp.get(), tally, copies);
      if (!copies) check_against_fresh(chain.p, lp.get(), tally);
      if (milp_test::context().failures != before) {
        std::fprintf(stderr, "    chain %d (seed %u), after change %d:\n", c, seed, step);
        print(chain.p);
        break;
      }
    }
    tally.done.add(chain.done);
  }
  return tally;
}

LP_TEST(random_chains_of_changes_match_fresh_solves) {
  const Tally t = run_chains(g_chains, g_seed, false);
  std::printf(
      "  %d chains, seed %u: %d optimal, %d infeasible with a ray (%d with an entry at rounding level dropped), %d with "
      "lb > ub, %d unbounded; %lld simplex iterations; popso_solve: %d numerical errors, %d unbounded by rounding; "
      "both: %d numerical errors; rays not confirmed: %d\n",
      g_chains, g_seed, t.optimal, t.infeasible, t.inexact, t.crossed, t.unbounded, t.iterations, t.fresh_failed, t.edge,
      t.failed, t.refused);
  t.done.check(g_chains);
  CHECK(t.fresh_failed + t.edge + t.refused <= 1 + g_chains / 2000);
  CHECK(t.failed <= 2 + g_chains / 200);  // an LP that stays so for some changes counts each time
  // Every kind of answer comes up often.
  CHECK(t.optimal > g_chains && 2 * t.infeasible > g_chains && 10 * t.unbounded > g_chains && 20 * t.crossed > g_chains);
}

LP_TEST(random_chains_with_nearly_parallel_rows) {
  const Tally t = run_chains(g_chains, g_seed, true);
  const int all = t.optimal + t.infeasible + t.crossed + t.unbounded + t.failed;
  std::printf(
      "  %d chains, seed %u: %d optimal, %d infeasible with a ray, %d with lb > ub, %d unbounded, %d numerical errors\n",
      g_chains, g_seed, t.optimal, t.infeasible, t.crossed, t.unbounded, t.failed);
  t.done.check(g_chains);
  CHECK(20 * t.failed <= all + 20);
  CHECK(t.optimal > g_chains && 2 * t.infeasible > g_chains && 10 * t.unbounded > g_chains);
}

// min -4x + 5y, x >= 0, y <= 4. The last two rows leave the point (0, 0) alone, and differ from being parallel by a part in
// 1e10: along (1, -0.75...) the last one is missed by no more than that.
LP_TEST(nearly_parallel_rows_bound_an_lp) {
  Lp p;
  p.cost = {-4.0, 5.0};
  p.lb = {0.0, -kInfinity};
  p.ub = {kInfinity, 4.0};
  p.rows = {{{1}, {5.0}, -kInfinity, 4.0},
            {{0, 1}, {3.0, 4.0}, -kInfinity, 8.0},
            {{0, 1}, {-3.0000000003, -4.0}, -kInfinity, 0.0},
            {{0, 1}, {3.0000000009, 3.9999999995}, -kInfinity, 0.0}};
  const Row last = p.rows.back();
  const LpPtr lp = load(p);
  Tally t;
  const int start[2] = {0, 2}, index = 3;
  for (int round = 0; round < 3; ++round) {
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
    CHECK(popso_lp_get_status(lp.get()) != POPSO_STATUS_UNBOUNDED);
    check_result(p, lp.get(), t, true);
    // Without the last row there is a ray.
    p.rows.pop_back();
    CHECK(popso_lp_delete_rows(lp.get(), 1, &index) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_UNBOUNDED);
    check_result(p, lp.get(), t);
    p.rows.push_back(last);
    CHECK(popso_lp_add_rows(lp.get(), 1, start, last.cols.data(), last.vals.data(), &last.lb, &last.ub) == POPSO_OK);
  }
}

// min -x - 2y, x + y <= 4, x - y >= -2, 0 <= x <= 3, 0 <= y: optimum -7 at (1, 3).
Lp small_lp() {
  Lp p;
  p.cost = {-1.0, -2.0};
  p.lb = {0.0, 0.0};
  p.ub = {3.0, kInfinity};
  p.rows = {{{0, 1}, {1.0, 1.0}, -kInfinity, 4.0}, {{0, 1}, {1.0, -1.0}, -2.0, kInfinity}};
  return p;
}

bool error_says(const popso_lp* lp, const char* text) { return std::strstr(popso_lp_last_error(lp), text) != nullptr; }

// 1. What is taken from the model, what is refused.
LP_TEST(create_takes_the_relaxation_and_refuses_what_is_no_lp) {
  ModelPtr m(popso_create());
  int x = -1, b = -1, s = -1;
  CHECK(popso_add_var(m.get(), 0.5, 3.7, -1.0, POPSO_INTEGER, "x", &x) == POPSO_OK);
  CHECK(popso_add_var(m.get(), 0.0, 1.0, -1.0, POPSO_BINARY, "b", &b) == POPSO_OK);
  CHECK(popso_set_objective_constant(m.get(), 10.0) == POPSO_OK);
  const int both[2] = {x, b};
  const double ones[2] = {1.0, 1.0};
  CHECK(popso_add_row(m.get(), 2, both, ones, -kInfinity, 100.0, "r", nullptr) == POPSO_OK);
  popso_lp* raw = nullptr;
  CHECK(popso_lp_create(m.get(), &raw) == POPSO_OK);
  LpPtr lp(raw);
  double value = 0.0;
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &value) == POPSO_OK);
  CHECK_NEAR(value, 10.0 - 3.7 - 1.0, 1e-9);  // the bounds of an integer variable are not rounded
  // A binary's later bounds are not cut to 0..1.
  const double two = 2.0, half = -0.5;
  CHECK(popso_lp_set_var_bounds(lp.get(), 1, &b, &half, &two) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &value) == POPSO_OK);
  CHECK_NEAR(value, 10.0 - 3.7 - 2.0, 1e-9);

  // The model's time limit is taken; the model goes its own way afterwards.
  CHECK(popso_set_param(m.get(), "time_limit", 0.0) == POPSO_OK);
  CHECK(popso_lp_create(m.get(), &raw) == POPSO_OK);
  LpPtr limited(raw);
  CHECK(popso_lp_solve(limited.get()) == POPSO_OK && popso_lp_get_status(limited.get()) == POPSO_STATUS_TIME_LIMIT);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);

  const auto refused = [&](const char* why) {
    raw = lp.get();
    CHECK(popso_lp_create(m.get(), &raw) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(raw == nullptr);
    if (!CHECK(std::strstr(popso_last_error(m.get()), why) != nullptr))
      std::fprintf(stderr, "    %s\n", popso_last_error(m.get()));
  };
  const double one = 1.0;
  CHECK(popso_set_q(m.get(), 1, &x, &x, &one) == POPSO_OK);
  refused("quadratic");
  CHECK(popso_set_q(m.get(), 0, nullptr, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_add_objective(m.get(), 1, &x, &one, 0.0, 0, 1.0, 0.0, 0.0, nullptr, nullptr) == POPSO_OK);
  refused("objectives");
  CHECK(popso_clear_objectives(m.get()) == POPSO_OK);
  CHECK(popso_lp_create(m.get(), &raw) == POPSO_OK);  // an LP again
  popso_lp_free(raw);
  CHECK(popso_add_var(m.get(), 1.0, 2.0, 0.0, POPSO_SEMICONTINUOUS, "s", &s) == POPSO_OK);
  refused("semi-continuous");
  CHECK(popso_set_var_type(m.get(), s, POPSO_CONTINUOUS) == POPSO_OK);
  int row = 0;
  CHECK(popso_add_qrow_terms(m.get(), row, 1, &x, &x, &one) == POPSO_OK);
  refused("quadratic");
  ModelPtr logic(popso_create());
  CHECK(popso_add_var(logic.get(), 0.0, 1.0, 1.0, POPSO_BINARY, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_add_var(logic.get(), 0.0, 1.0, 1.0, POPSO_CONTINUOUS, nullptr, nullptr) == POPSO_OK);
  const int pair[2] = {0, 1};
  CHECK(popso_add_indicator(logic.get(), 0, 1, 1, &pair[1], &one, 0.5, 1.0, nullptr, nullptr) == POPSO_OK);
  std::swap(m, logic);
  refused("indicator");
  ModelPtr sos(popso_create());
  CHECK(popso_add_vars(sos.get(), 2, nullptr, nullptr, nullptr, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_add_sos(sos.get(), POPSO_SOS1, 2, pair, nullptr, nullptr, nullptr) == POPSO_OK);
  std::swap(m, sos);
  refused("SOS");
  CHECK(popso_lp_create(m.get(), nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_create(nullptr, &raw) == POPSO_ERROR_INVALID_ARGUMENT);
}

// 1. The rows behind deleted ones move up; an argument that is refused changes nothing.
LP_TEST(changes_keep_the_order_of_the_rows_and_refuse_without_a_trace) {
  Lp p;
  p.cost = {1.0};
  p.lb = {0.0};
  p.ub = {100.0};
  for (int i = 0; i < 6; ++i) p.rows.push_back({{0}, {1.0}, static_cast<double>(i), kInfinity});  // x >= i
  const LpPtr lp = load(p);
  const auto optimum = [&] {
    double v = -1.0;
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &v) == POPSO_OK);
    return v;
  };
  CHECK_NEAR(optimum(), 5.0, 1e-9);
  const int gone[2] = {5, 1};
  CHECK(popso_lp_delete_rows(lp.get(), 2, gone) == POPSO_OK);  // x >= 0, 2, 3, 4
  CHECK(popso_lp_num_rows(lp.get()) == 4);
  CHECK_NEAR(optimum(), 4.0, 1e-9);
  double y[4] = {0.0, 0.0, 0.0, 0.0};
  CHECK(popso_lp_get_duals(lp.get(), y, 4) == POPSO_OK && y[3] == 1.0);
  const int last = 3;
  const double low = -7.0;
  CHECK(popso_lp_set_row_bounds(lp.get(), 1, &last, &low, nullptr) == POPSO_OK);
  CHECK_NEAR(optimum(), 3.0, 1e-9);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const int rows[2] = {1, 4}, good[2] = {1, 2}, twice[2] = {2, 2}, zero = 0, five = 5;
  const double lb[2] = {50.0, 50.0}, lb_nan[2] = {50.0, nan};
  const int starts[3] = {0, 1, 2}, back[3] = {0, 1, 0}, cols[2] = {0, 1};
  const double vals[2] = {1.0, 1.0}, bad_vals[2] = {1.0, kInfinity};
  const int none_basic[4] = {1, 1, 1, 1}, wrong[4] = {0, 0, 0, 7};
  CHECK(popso_lp_set_row_bounds(lp.get(), 2, rows, lb, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(error_says(lp.get(), "row index 4"));
  CHECK(popso_lp_set_row_bounds(lp.get(), 2, good, lb_nan, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(error_says(lp.get(), "NaN bound"));
  CHECK(popso_lp_set_var_bounds(lp.get(), 2, cols, lb, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_var_bounds(lp.get(), 1, &zero, nullptr, &nan) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_var_bounds(lp.get(), -1, &zero, nullptr, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_delete_rows(lp.get(), 2, twice) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_delete_rows(lp.get(), 1, &five) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_add_rows(lp.get(), 2, starts, cols, vals, lb, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_add_rows(lp.get(), 2, back, cols, vals, lb, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_add_rows(lp.get(), 1, starts, cols, bad_vals + 1, lb, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_add_rows(lp.get(), 1, starts, cols, vals, &nan, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_basis(lp.get(), none_basic, none_basic) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_basis(lp.get(), none_basic, wrong) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_basis(lp.get(), none_basic, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_param(lp.get(), "time_limit", nan) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_param(lp.get(), "time_limit", -1.0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_set_param(lp.get(), "mip_gap", 0.1) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(error_says(lp.get(), "mip_gap"));  // the unknown name is in the text
  CHECK(popso_lp_set_param(lp.get(), nullptr, 0.1) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);  // the result is still there
  double v = 0.0;
  CHECK(popso_lp_get_solution(lp.get(), &v, 0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_get_duals(lp.get(), y, 3) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_get_objective(lp.get(), nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_get_objective(lp.get(), &v) == POPSO_OK && v == 3.0 && popso_lp_num_rows(lp.get()) == 4);
  CHECK(popso_lp_last_error(lp.get())[0] == '\0');
  CHECK_NEAR(optimum(), 3.0, 1e-9);

  // Changes of nothing leave the result, and need no arrays.
  CHECK(popso_lp_set_var_bounds(lp.get(), 0, nullptr, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_lp_set_row_bounds(lp.get(), 0, nullptr, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_lp_add_rows(lp.get(), 0, nullptr, nullptr, nullptr, nullptr, nullptr) == POPSO_OK);
  CHECK(popso_lp_delete_rows(lp.get(), 0, nullptr) == POPSO_OK);
  CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  CHECK_NEAR(optimum(), 3.0, 1e-9);

  // NULL handles.
  popso_lp_free(nullptr);
  CHECK(popso_lp_solve(nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(std::strstr(popso_lp_last_error(nullptr), "null LP handle") != nullptr);
  CHECK(popso_lp_interrupt(nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_lp_num_vars(nullptr) == -1 && popso_lp_num_rows(nullptr) == -1);
  CHECK(popso_lp_get_status(nullptr) == POPSO_STATUS_NOT_SOLVED);
}

// 1. The same for costs and variables, for both senses. The LP takes the best of the variables: sum x = 1, 0 <= x_j <= 5.
LP_TEST(changes_keep_the_order_of_the_variables_and_refuse_without_a_trace) {
  for (const double sense : {1.0, -1.0}) {
    Lp p;
    p.maximize = sense < 0.0;
    p.constant = 100.0;
    p.rows = {{{}, {}, 1.0, 1.0}, {{}, {}, -50.0, 50.0}};
    for (int j = 0; j < 6; ++j) {
      p.cost.push_back(sense * (3.0 + j));
      p.lb.push_back(0.0);
      p.ub.push_back(5.0);
      p.rows[0].cols.push_back(j);
      p.rows[0].vals.push_back(1.0);
    }
    const LpPtr lp = load(p);
    Tally t;
    const auto optimum = [&] {
      double v = -1.0;
      CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &v) == POPSO_OK);
      check_result(p, lp.get(), t);
      return sense * (v - 100.0);
    };
    const auto iterations = [&] {
      long long it = -1;
      CHECK(popso_lp_get_iterations(lp.get(), &it) == POPSO_OK);
      return it;
    };
    CHECK_NEAR(optimum(), 3.0, 1e-9);

    // Deleting: the best one (x0, which the row holds at 1) and another one.
    const int gone[2] = {4, 0};
    CHECK(popso_lp_delete_vars(lp.get(), 2, gone) == POPSO_OK);
    CHECK(popso_lp_num_vars(lp.get()) == 4 && popso_lp_get_status(lp.get()) == POPSO_STATUS_NOT_SOLVED);
    p.cost = {sense * 4.0, sense * 5.0, sense * 6.0, sense * 8.0};
    p.lb.resize(4), p.ub.resize(4), p.rows[0].cols.resize(4), p.rows[0].vals.resize(4);
    CHECK_NEAR(optimum(), 4.0, 1e-9);

    // Costs: the last one counts where a variable comes twice; the constant stays.
    const int which[3] = {3, 1, 3};
    const double costs[3] = {sense * -50.0, sense * 5.5, sense * 1.0};
    CHECK(popso_lp_set_costs(lp.get(), 3, which, costs) == POPSO_OK);
    CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_NOT_SOLVED);
    p.cost[1] = costs[1], p.cost[3] = costs[2];
    CHECK_NEAR(optimum(), 1.0, 1e-9);
    double x[7] = {9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0};
    CHECK(popso_lp_get_solution(lp.get(), x, 4) == POPSO_OK);
    CHECK(x[0] == 0.0 && x[1] == 0.0 && x[2] == 0.0 && std::abs(x[3] - 1.0) <= 1e-9);

    // Variables that are no better change nothing: nonbasic at a bound, and the next solve has nothing to do.
    std::vector<int> col(4), row(2), col2(7), row2(2);
    CHECK(popso_lp_get_basis(lp.get(), col.data(), row.data()) == POPSO_OK);
    const int starts[4] = {0, 4, 5, 5}, rows[5] = {1, 0, 1, 0, 0};
    const double vals[5] = {2.0, 0.25, 0.0, 0.75, 1.0};  // (0: 1, 1: 2), (0: 1), ()
    const double lb[3] = {0.0, -kInfinity, -kInfinity}, ub[3] = {5.0, 0.0, kInfinity};
    const double obj[3] = {sense * 9.0, sense * -7.0, 0.0};
    CHECK(popso_lp_add_vars(lp.get(), 3, starts, rows, vals, lb, ub, obj) == POPSO_OK);
    CHECK(popso_lp_num_vars(lp.get()) == 7 && popso_lp_get_status(lp.get()) == POPSO_STATUS_NOT_SOLVED);
    CHECK(popso_lp_get_basis(lp.get(), col2.data(), row2.data()) == POPSO_OK);
    CHECK(std::equal(col.begin(), col.end(), col2.begin()) && row == row2);
    CHECK(col2[4] == POPSO_BASIS_LOWER && col2[5] == POPSO_BASIS_UPPER && col2[6] == POPSO_BASIS_ZERO);
    p.cost.insert(p.cost.end(), obj, obj + 3);
    p.lb.insert(p.lb.end(), lb, lb + 3);
    p.ub.insert(p.ub.end(), ub, ub + 3);
    p.rows[0].cols.insert(p.rows[0].cols.end(), {4, 5}), p.rows[0].vals.insert(p.rows[0].vals.end(), {1.0, 1.0});
    p.rows[1].cols = {4}, p.rows[1].vals = {2.0};
    CHECK_NEAR(optimum(), 1.0, 1e-9);
    CHECK(iterations() == 0);

    // Deleting nonbasic ones keeps the basis, and there is nothing to do either.
    const int idle[3] = {6, 0, 5};
    CHECK(popso_lp_get_basis(lp.get(), col2.data(), row2.data()) == POPSO_OK);
    for (const int j : idle) CHECK(col2[static_cast<size_t>(j)] != POPSO_BASIS_BASIC);
    CHECK(popso_lp_delete_vars(lp.get(), 3, idle) == POPSO_OK);
    p.cost = {sense * 5.5, sense * 6.0, sense * 1.0, sense * 9.0};
    p.lb = {0.0, 0.0, 0.0, 0.0}, p.ub = {5.0, 5.0, 5.0, 5.0};
    p.rows[0].cols = {0, 1, 2, 3}, p.rows[0].vals = {1.0, 1.0, 1.0, 1.0};
    p.rows[1].cols = {3};
    CHECK(popso_lp_get_basis(lp.get(), col.data(), row.data()) == POPSO_OK);
    CHECK(col[0] == col2[1] && col[1] == col2[2] && col[2] == col2[3] && col[3] == col2[4] && row == row2);
    CHECK_NEAR(optimum(), 1.0, 1e-9);
    CHECK(iterations() == 0);

    // What is refused changes nothing.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int bad[2] = {1, 4}, twice[2] = {2, 2}, good[2] = {1, 2}, back[3] = {0, 1, 0}, bad_row[2] = {0, 2};
    const double inf_cost[2] = {1.0, kInfinity}, nan_cost[2] = {1.0, nan}, two[2] = {-90.0, -90.0};
    const int one_each[3] = {0, 1, 2};
    const auto refused = [&](int result, const char* text) {
      CHECK(result == POPSO_ERROR_INVALID_ARGUMENT);
      if (!CHECK(error_says(lp.get(), text))) std::fprintf(stderr, "    %s\n", popso_lp_last_error(lp.get()));
    };
    refused(popso_lp_set_costs(lp.get(), 2, bad, two), "lp_set_costs: variable index 4 out of range");
    refused(popso_lp_set_costs(lp.get(), 2, good, inf_cost), "cost must be finite");
    refused(popso_lp_set_costs(lp.get(), 2, good, nan_cost), "cost must be finite");
    refused(popso_lp_set_costs(lp.get(), 2, good, nullptr), "invalid arguments");
    refused(popso_lp_set_costs(lp.get(), 2, nullptr, two), "invalid arguments");
    refused(popso_lp_set_costs(lp.get(), -1, good, two), "invalid arguments");
    refused(popso_lp_add_vars(lp.get(), 2, one_each, bad_row, vals, nullptr, nullptr, two),
            "lp_add_vars: row index 2 out of range");
    refused(popso_lp_add_vars(lp.get(), 2, back, rows, vals, nullptr, nullptr, two), "invalid starts");
    refused(popso_lp_add_vars(lp.get(), 2, one_each, rows, inf_cost, nullptr, nullptr, two), "coefficient must be finite");
    refused(popso_lp_add_vars(lp.get(), 2, one_each, rows, nullptr, nullptr, nullptr, two), "null entries");
    refused(popso_lp_add_vars(lp.get(), 2, one_each, rows, vals, nullptr, nullptr, inf_cost), "cost must be finite");
    refused(popso_lp_add_vars(lp.get(), 2, one_each, rows, vals, nan_cost, nullptr, two), "lp_add_vars");
    refused(popso_lp_add_vars(lp.get(), 2, nullptr, rows, vals, nullptr, nullptr, two), "invalid arguments");
    refused(popso_lp_add_vars(lp.get(), -1, one_each, rows, vals, nullptr, nullptr, two), "invalid arguments");
    refused(popso_lp_delete_vars(lp.get(), 2, bad), "lp_delete_vars: variable index 4 out of range");
    refused(popso_lp_delete_vars(lp.get(), 2, twice), "lp_delete_vars: variable 2 repeated");
    refused(popso_lp_delete_vars(lp.get(), 1, nullptr), "invalid arguments");
    CHECK(popso_lp_set_costs(nullptr, 0, nullptr, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_lp_add_vars(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) ==
          POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_lp_delete_vars(nullptr, 0, nullptr) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);  // the result is still there
    check_result(p, lp.get(), t);
    CHECK_NEAR(optimum(), 1.0, 1e-9);

    // Changes of nothing leave the result, and need no arrays.
    CHECK(popso_lp_set_costs(lp.get(), 0, nullptr, nullptr) == POPSO_OK);
    CHECK(popso_lp_add_vars(lp.get(), 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == POPSO_OK);
    CHECK(popso_lp_delete_vars(lp.get(), 0, nullptr) == POPSO_OK);
    CHECK(popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
    check_result(p, lp.get(), t);

    // NULL arrays: bounds 0 and +inf, cost 0. And one with lb > ub, which goes again.
    const int in_first[2] = {0, 1}, zero = 0;
    const double half = 0.5;
    CHECK(popso_lp_add_vars(lp.get(), 1, in_first, &zero, &half, nullptr, nullptr, nullptr) == POPSO_OK);
    p.cost.push_back(0.0), p.lb.push_back(0.0), p.ub.push_back(kInfinity);
    p.rows[0].cols.push_back(4), p.rows[0].vals.push_back(0.5);
    CHECK_NEAR(optimum(), 0.0, 1e-9);
    const double three = 3.0, two_up = 2.0;
    CHECK(popso_lp_add_vars(lp.get(), 1, in_first, &zero, &half, &three, &two_up, nullptr) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_INFEASIBLE);
    CHECK(popso_lp_get_dual_ray(lp.get(), nullptr, 0, nullptr, 0) == POPSO_ERROR_NO_SOLUTION);
    const int fifth = 5;
    CHECK(popso_lp_delete_vars(lp.get(), 1, &fifth) == POPSO_OK);
    CHECK_NEAR(optimum(), 0.0, 1e-9);
  }
}

// All variables go and others come: the rows alone are an LP as well.
LP_TEST(all_variables_go_and_others_come) {
  Lp p = small_lp();
  p.rows[0].lb = 1.0;  // not without variables
  const LpPtr lp = load(p);
  Tally t;
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  const int both[2] = {0, 1};
  CHECK(popso_lp_delete_vars(lp.get(), 2, both) == POPSO_OK);
  const Lp full = p;
  p.cost.clear(), p.lb.clear(), p.ub.clear();
  for (Row& r : p.rows) r.cols.clear(), r.vals.clear();
  CHECK(popso_lp_num_vars(lp.get()) == 0 && popso_lp_num_rows(lp.get()) == 2);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_INFEASIBLE);
  check_result(p, lp.get(), t);
  // The same two again: the optimum of small_lp.
  const int starts[3] = {0, 2, 4}, rows[4] = {0, 1, 0, 1};
  const double vals[4] = {1.0, 1.0, 1.0, -1.0};
  CHECK(popso_lp_add_vars(lp.get(), 2, starts, rows, vals, full.lb.data(), full.ub.data(), full.cost.data()) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  check_result(full, lp.get(), t);
  double value = 0.0;
  CHECK(popso_lp_get_objective(lp.get(), &value) == POPSO_OK);
  CHECK_NEAR(value, -7.0, 1e-9);

  // Without rows a cost alone decides, and a variable may come as well.
  Lp bare;
  bare.cost = {1.0};
  bare.lb = {0.0};
  bare.ub = {kInfinity};
  const LpPtr plain = load(bare);
  CHECK(popso_lp_solve(plain.get()) == POPSO_OK);
  check_result(bare, plain.get(), t);
  const int zero = 0, none[2] = {0, 0};
  bare.cost = {-1.0};
  CHECK(popso_lp_set_costs(plain.get(), 1, &zero, bare.cost.data()) == POPSO_OK);
  CHECK(popso_lp_solve(plain.get()) == POPSO_OK && popso_lp_get_status(plain.get()) == POPSO_STATUS_UNBOUNDED);
  check_result(bare, plain.get(), t);
  CHECK(popso_lp_delete_vars(plain.get(), 1, &zero) == POPSO_OK);
  const double lb = -2.0, cost = 3.0;
  CHECK(popso_lp_add_vars(plain.get(), 1, none, nullptr, nullptr, &lb, nullptr, &cost) == POPSO_OK);
  bare.cost = {cost}, bare.lb = {lb};
  CHECK(popso_lp_solve(plain.get()) == POPSO_OK && popso_lp_get_status(plain.get()) == POPSO_STATUS_OPTIMAL);
  check_result(bare, plain.get(), t);
}

// Cutting stock by column generation: rolls of one width are cut into pieces, and the LP has a variable for each pattern
// (how many pieces of each width a roll gives): min sum x, sum_p a_p x_p >= demand.
struct CuttingStock {
  int roll = 0;
  std::vector<int> width;
  std::vector<double> demand;
};

// The pattern with the largest sum of y over its pieces (an unbounded knapsack), and that sum.
double best_pattern(const CuttingStock& c, const std::vector<double>& y, std::vector<int>& pieces) {
  std::vector<double> value(static_cast<size_t>(c.roll) + 1, 0.0);
  std::vector<int> last(value.size(), -1);
  for (size_t w = 1; w < value.size(); ++w) {
    value[w] = value[w - 1];
    for (size_t i = 0; i < c.width.size(); ++i) {
      const size_t piece = static_cast<size_t>(c.width[i]);
      if (piece > w || !(y[i] > 0.0)) continue;
      const double v = value[w - piece] + y[i];
      if (v > value[w]) value[w] = v, last[w] = static_cast<int>(i);
    }
  }
  pieces.assign(c.width.size(), 0);
  for (int w = c.roll; w > 0;) {
    const int i = last[static_cast<size_t>(w)];
    if (i < 0) {
      --w;
      continue;
    }
    ++pieces[static_cast<size_t>(i)];
    w -= c.width[static_cast<size_t>(i)];
  }
  return value[static_cast<size_t>(c.roll)];
}

struct Generated {
  double objective = 0.0, bound = 0.0;
  int rays = 0, added = 0, deleted = 0;
  long long iterations = 0, fresh = 0;  // of all solves; of the same LPs from the basis of all rows
};

// Starts without any pattern: as long as the LP is infeasible the dual ray names the missing one. Every fifth round the
// patterns go that are far from useful.
Generated generate_columns(const CuttingStock& c) {
  Generated g;
  const int m = static_cast<int>(c.width.size());
  Lp p;
  for (const double d : c.demand) p.rows.push_back({{}, {}, d, kInfinity});
  const LpPtr lp = load(p);
  std::vector<double> y(static_cast<size_t>(m));
  std::vector<int> pieces;
  Tally t;
  for (int round = 0;; ++round) {
    if (!CHECK(round < 1000)) break;
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
    check_result(p, lp.get(), t);
    long long it = 0;
    CHECK(popso_lp_get_iterations(lp.get(), &it) == POPSO_OK);
    g.iterations += it;
    const LpPtr cold = load(p);
    CHECK(popso_lp_solve(cold.get()) == POPSO_OK && popso_lp_get_status(cold.get()) == popso_lp_get_status(lp.get()));
    CHECK(popso_lp_get_iterations(cold.get(), &it) == POPSO_OK);
    g.fresh += it;
    const bool feasible = popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL;
    if (feasible) {
      REQUIRE(popso_lp_get_duals(lp.get(), y.data(), m) == POPSO_OK);
    } else {
      REQUIRE(popso_lp_get_dual_ray(lp.get(), y.data(), m, nullptr, 0) == POPSO_OK);
      ++g.rays;
    }
    const double best = best_pattern(c, y, pieces);
    if (feasible) {
      // y / best is feasible in the dual of the LP with all patterns: its value is a bound.
      CHECK(popso_lp_get_objective(lp.get(), &g.objective) == POPSO_OK);
      double sum = 0.0;
      for (size_t i = 0; i < y.size(); ++i) sum += y[i] * c.demand[i];
      g.bound = std::max(g.bound, sum / std::max(1.0, best));
      if (best <= 1.0 + 1e-9) break;
      if (round % 5 == 4) {
        std::vector<double> d(static_cast<size_t>(p.n()));
        std::vector<int> col(d.size()), gone, to;
        CHECK(popso_lp_get_reduced_costs(lp.get(), d.data(), p.n()) == POPSO_OK);
        CHECK(popso_lp_get_basis(lp.get(), col.data(), nullptr) == POPSO_OK);
        for (size_t j = 0; j < d.size(); ++j) {
          const bool out = d[j] > 0.3 && col[j] != POPSO_BASIS_BASIC;
          to.push_back(out ? -1 : static_cast<int>(j - gone.size()));
          if (out) gone.push_back(static_cast<int>(j));
        }
        CHECK(popso_lp_delete_vars(lp.get(), static_cast<int>(gone.size()), gone.data()) == POPSO_OK);
        const size_t left = d.size() - gone.size();
        p.cost.resize(left), p.lb.resize(left), p.ub.resize(left);
        for (Row& r : p.rows) {
          size_t w = 0;
          for (size_t k = 0; k < r.cols.size(); ++k) {
            const int j = to[static_cast<size_t>(r.cols[k])];
            if (j >= 0) r.cols[w] = j, r.vals[w++] = r.vals[k];
          }
          r.cols.resize(w), r.vals.resize(w);
        }
        g.deleted += static_cast<int>(gone.size());
      }
    }
    REQUIRE(best > 0.0);
    std::vector<int> rows;
    std::vector<double> vals;
    for (int i = 0; i < m; ++i) {
      const int a = pieces[static_cast<size_t>(i)];
      if (a == 0) continue;
      rows.push_back(i), vals.push_back(a);
      p.rows[static_cast<size_t>(i)].cols.push_back(p.n());
      p.rows[static_cast<size_t>(i)].vals.push_back(a);
    }
    const int starts[2] = {0, static_cast<int>(rows.size())};
    const double one = 1.0;
    CHECK(popso_lp_add_vars(lp.get(), 1, starts, rows.data(), vals.data(), nullptr, nullptr, &one) == POPSO_OK);
    p.cost.push_back(1.0), p.lb.push_back(0.0), p.ub.push_back(kInfinity);
    ++g.added;
  }
  return g;
}

LP_TEST(cutting_stock_by_column_generation) {
  // 97 of 45, 610 of 36, 395 of 31 and 211 of 14 out of rolls of 100: 452.25. Duals 1/2, 1/2, 1/4, 0 (no pattern is
  // worth more than 1, 48.5 + 305 + 98.75), and 48.5 x (45, 45), 105.5 x (36, 36, 14, 14), 100.75 x (36, 36),
  // 197.5 x (36, 31, 31).
  const Generated small = generate_columns({100, {45, 36, 31, 14}, {97.0, 610.0, 395.0, 211.0}});
  CHECK_NEAR(small.objective, 452.25, 1e-7);
  CHECK_NEAR(small.bound, 452.25, 1e-7);
  CHECK(small.rays > 0);
  Generated all;
  std::mt19937 rng(3);
  for (int k = 0; k < 10; ++k) {
    CuttingStock c;
    c.roll = 1000;
    for (int w = 100 + static_cast<int>(rng() % 15); w < 600; w += 5 + static_cast<int>(rng() % 25)) {
      c.width.push_back(w);
      c.demand.push_back(1.0 + rng() % 100);
    }
    const Generated g = generate_columns(c);
    CHECK_NEAR(g.objective, g.bound, 1e-7 * g.objective);
    double area = 0.0;
    for (size_t i = 0; i < c.width.size(); ++i) area += c.width[i] * c.demand[i] / c.roll;
    CHECK(g.objective >= area * (1.0 - 1e-9));
    all.rays += g.rays, all.added += g.added, all.deleted += g.deleted;
    all.iterations += g.iterations, all.fresh += g.fresh;
  }
  std::printf(
      "  ten cutting stocks: %d patterns added (%d by a dual ray), %d deleted, %lld iterations; from all rows %lld\n",
      all.added, all.rays, all.deleted, all.iterations, all.fresh);
  CHECK(all.deleted > 0 && 4 * all.iterations < all.fresh);
}

// No rows, no variables, rows without variables.
LP_TEST(empty_lps_are_solved) {
  Tally t;
  Lp p;
  p.maximize = true;
  p.constant = 2.0;
  p.cost = {1.0, -1.0, 0.0};
  p.lb = {0.0, -1.0, -kInfinity};
  p.ub = {5.0, kInfinity, kInfinity};
  const LpPtr lp = load(p);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  check_result(p, lp.get(), t);
  check_against_fresh(p, lp.get(), t);
  const int first = 0;
  p.ub[0] = kInfinity;
  CHECK(popso_lp_set_var_bounds(lp.get(), 1, &first, nullptr, &p.ub[0]) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_UNBOUNDED);
  check_result(p, lp.get(), t);
  // A row comes, and goes again.
  p.rows.push_back({{0, 2}, {1.0, 1.0}, -3.0, 4.0});
  p.lb[2] = 0.0;
  const int third = 2, starts[2] = {0, 2};
  CHECK(popso_lp_set_var_bounds(lp.get(), 1, &third, &p.lb[2], nullptr) == POPSO_OK);
  CHECK(popso_lp_add_rows(lp.get(), 1, starts, p.rows[0].cols.data(), p.rows[0].vals.data(), &p.rows[0].lb,
                          &p.rows[0].ub) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  check_result(p, lp.get(), t);
  p.rows.clear();
  CHECK(popso_lp_delete_rows(lp.get(), 1, &first) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_UNBOUNDED);
  check_result(p, lp.get(), t);

  Lp none;
  none.constant = -4.0;
  const LpPtr empty = load(none);
  double value = 0.0;
  CHECK(popso_lp_solve(empty.get()) == POPSO_OK && popso_lp_get_objective(empty.get(), &value) == POPSO_OK);
  CHECK(value == -4.0);
  const int no_entries[3] = {0, 0, 0};
  const double at_least[2] = {-1.0, -2.0};
  CHECK(popso_lp_add_rows(empty.get(), 2, no_entries, nullptr, nullptr, at_least, nullptr) == POPSO_OK);
  CHECK(popso_lp_solve(empty.get()) == POPSO_OK && popso_lp_get_status(empty.get()) == POPSO_STATUS_OPTIMAL);
  none.rows = {{{}, {}, -1.0, kInfinity}, {{}, {}, 1.0, kInfinity}};
  CHECK(popso_lp_set_row_bounds(empty.get(), 1, &starts[0] + 0, &none.rows[0].lb, nullptr) == POPSO_OK);
  const int second = 1;
  CHECK(popso_lp_set_row_bounds(empty.get(), 1, &second, &none.rows[1].lb, nullptr) == POPSO_OK);  // 0 >= 1
  CHECK(popso_lp_solve(empty.get()) == POPSO_OK && popso_lp_get_status(empty.get()) == POPSO_STATUS_INFEASIBLE);
  check_dual_ray(none, empty.get(), t);
}

// 2. A basis from popso_solve goes into the loaded LP, which then has nothing left to do.
LP_TEST(basis_of_popso_solve_starts_the_loaded_lp) {
  for (unsigned seed = 1; seed <= 20; ++seed) {
    Chain chain(7000 + seed);
    const ModelPtr m = model_of(chain.p);
    CHECK(popso_solve(m.get()) == POPSO_OK);
    if (!popso_has_basis(m.get())) continue;
    std::vector<int> col(static_cast<size_t>(chain.p.n())), row(static_cast<size_t>(chain.p.m()));
    CHECK(popso_get_basis(m.get(), col.data(), row.data()) == POPSO_OK);
    const LpPtr lp = load(chain.p);
    CHECK(popso_lp_set_basis(lp.get(), col.data(), row.data()) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
    long long iterations = -1;
    CHECK(popso_lp_get_iterations(lp.get(), &iterations) == POPSO_OK && iterations == 0);
    std::vector<int> col2(col.size()), row2(row.size());
    CHECK(popso_lp_get_basis(lp.get(), col2.data(), row2.data()) == POPSO_OK);
    CHECK(col == col2 && row == row2);
  }
}

// 3. An LP that misses being feasible by less than 1e-6 gets one of two answers, each with what it promises.
LP_TEST(barely_infeasible_lps_get_a_ray_or_a_point_within_the_tolerance) {
  int with_ray = 0, with_point = 0;
  for (int k = -80; k <= -40; ++k) {
    Lp p;  // x + y <= 1, x >= 0.5 + gap, y >= 0.5 as rows
    const double gap = std::pow(10.0, 0.1 * k);
    p.cost = {1.0, 2.0};
    p.lb = {-10.0, -10.0};
    p.ub = {10.0, 10.0};
    p.rows = {{{0, 1}, {1.0, 1.0}, -kInfinity, 1.0}, {{0}, {1.0}, 0.5 + gap, kInfinity}, {{1}, {1.0}, 0.5, kInfinity}};
    const LpPtr lp = load(p);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
    const int status = popso_lp_get_status(lp.get());
    Tally t;
    if (status == POPSO_STATUS_INFEASIBLE) {
      check_dual_ray(p, lp.get(), t);
      ++with_ray;
    } else {
      REQUIRE(status == POPSO_STATUS_OPTIMAL);
      std::vector<double> x(2);
      CHECK(popso_lp_get_solution(lp.get(), x.data(), 2) == POPSO_OK);
      check_point(p, x);
      CHECK(gap <= 3e-6);
      ++with_point;
    }
  }
  CHECK(with_ray > 0 && with_ray + with_point == 41);
}

// A dense LP that keeps the simplex busy for a while.
Lp long_lp(int n, int m) {
  std::mt19937 rng(5);
  Lp p;
  for (int j = 0; j < n; ++j) {
    p.cost.push_back(-1.0 - static_cast<double>(rng() % 1000) / 100.0);
    p.lb.push_back(0.0);
    p.ub.push_back(kInfinity);
  }
  for (int i = 0; i < m; ++i) {
    Row r;
    for (int j = 0; j < n; ++j) {
      r.cols.push_back(j);
      r.vals.push_back(1.0 + static_cast<double>(rng() % 1000) / 10.0);
    }
    r.ub = 1000.0 + rng() % 1000;
    p.rows.push_back(r);
  }
  return p;
}

// 4. Limits and interrupts: the status says so, and the next solve goes on.
LP_TEST(time_limit_and_interrupt_stop_a_solve_and_the_next_one_goes_on) {
  const Lp p = long_lp(150, 100);
  const LpPtr lp = load(p);
  Tally t;
  CHECK(popso_lp_set_param(lp.get(), "time_limit", 0.0) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_TIME_LIMIT);
  double value = 0.0;
  CHECK(popso_lp_get_objective(lp.get(), &value) == POPSO_ERROR_NO_SOLUTION);
  CHECK(popso_lp_set_param(lp.get(), "time_limit", kInfinity) == POPSO_OK);
  bool stopped = false;
  for (int attempt = 0; attempt < 200 && !stopped; ++attempt) {
    CHECK(popso_lp_set_basis(lp.get(), nullptr, nullptr) == POPSO_OK);
    std::atomic<bool> done{false}, running{false};
    std::thread other([&] {
      while (!done.load()) {
        popso_lp_interrupt(lp.get());
        running.store(true);
        std::this_thread::yield();
      }
    });
    while (!running.load()) std::this_thread::yield();
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK);
    done.store(true);
    other.join();
    const int status = popso_lp_get_status(lp.get());
    CHECK(status == POPSO_STATUS_INTERRUPTED || status == POPSO_STATUS_OPTIMAL);
    stopped = status == POPSO_STATUS_INTERRUPTED;
  }
  CHECK(stopped);
  // A request while nothing runs is forgotten.
  CHECK(popso_lp_interrupt(lp.get()) == POPSO_OK);
  CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
  check_result(p, lp.get(), t);
}

// 5. The signs of duals and rays, for both senses.
LP_TEST(signs_of_duals_and_rays) {
  for (const bool maximize : {false, true}) {
    Lp p = small_lp();
    p.maximize = maximize;
    if (maximize) p.cost = {1.0, 2.0};
    const double sense = maximize ? -1.0 : 1.0;
    const LpPtr lp = load(p);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_OPTIMAL);
    std::vector<double> x(2), y(2), d(2);
    CHECK(popso_lp_get_solution(lp.get(), x.data(), 2) == POPSO_OK);
    CHECK(popso_lp_get_duals(lp.get(), y.data(), 2) == POPSO_OK);
    CHECK(popso_lp_get_reduced_costs(lp.get(), d.data(), 2) == POPSO_OK);
    CHECK_NEAR(x[0], 1.0, 1e-9);
    CHECK_NEAR(x[1], 3.0, 1e-9);
    CHECK_NEAR(y[0], sense * -1.5, 1e-9);  // at its upper bound
    CHECK_NEAR(y[1], sense * 0.5, 1e-9);   // at its lower bound
    CHECK_NEAR(d[0], 0.0, 1e-9);
    CHECK_NEAR(d[1], 0.0, 1e-9);
    int row[2] = {-1, -1};
    CHECK(popso_lp_get_basis(lp.get(), nullptr, row) == POPSO_OK);
    CHECK(row[0] == POPSO_BASIS_UPPER && row[1] == POPSO_BASIS_LOWER);
    // y >= 5 with x + y <= 4 and x >= 0: y1 = -1 (the row's upper side), d = (1, 1) (both lower bounds).
    const int second = 1;
    // (The second row, x - y >= -2, would give another proof with the first: it goes out of the way.)
    const double five = 5.0, no_limit = kInfinity, far = -100.0;
    p.rows[1].lb = far;
    CHECK(popso_lp_set_row_bounds(lp.get(), 1, &second, &far, nullptr) == POPSO_OK);
    CHECK(popso_lp_set_var_bounds(lp.get(), 1, &second, &five, nullptr) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_INFEASIBLE);
    CHECK(popso_lp_get_dual_ray(lp.get(), y.data(), 2, d.data(), 2) == POPSO_OK);
    CHECK(y[0] == -1.0 && y[1] == 0.0 && d[0] == 1.0 && d[1] == 1.0);
    // Either half alone, or none: is there a ray?
    std::vector<double> only(2, 9.0);
    CHECK(popso_lp_get_dual_ray(lp.get(), nullptr, 0, only.data(), 2) == POPSO_OK && only == d);
    CHECK(popso_lp_get_dual_ray(lp.get(), only.data(), 2, nullptr, 0) == POPSO_OK && only == y);
    CHECK(popso_lp_get_dual_ray(lp.get(), nullptr, 0, nullptr, 0) == POPSO_OK);
    CHECK(popso_lp_get_dual_ray(lp.get(), only.data(), 1, nullptr, 0) == POPSO_ERROR_INVALID_ARGUMENT);
    // Without the first row and with x free upwards: y grows with x.
    const int first = 0;
    p.lb[1] = 0.0;
    p.ub[0] = kInfinity;
    p.rows.erase(p.rows.begin());
    CHECK(popso_lp_set_var_bounds(lp.get(), 1, &second, &p.lb[1], nullptr) == POPSO_OK);
    CHECK(popso_lp_set_var_bounds(lp.get(), 1, &first, nullptr, &no_limit) == POPSO_OK);
    CHECK(popso_lp_delete_rows(lp.get(), 1, &first) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_status(lp.get()) == POPSO_STATUS_UNBOUNDED);
    check_primal_ray(p, lp.get());
  }
}

// 6. An object a thread, at the same time.
LP_TEST(two_threads_with_an_object_each) {
  // The checks count in a shared context: each thread judges its results into its own flag.
  static constexpr int chains = milp_test::sanitized_count(60, 3);
  std::atomic<int> wrong{0};
  const auto work = [&wrong](unsigned seed) {
    std::vector<int> status;
    std::vector<double> value;
    for (int round = 0; round < 2; ++round) {  // the second round finds what the first did
      size_t at = 0;
      for (int c = 0; c < chains; ++c) {
        std::mt19937 rng(seed + static_cast<unsigned>(c));
        popso_model* m = popso_create();
        const int n = 12, rows = 10;
        for (int j = 0; j < n; ++j)
          popso_add_var(m, 0.0, 1.0 + rng() % 9, -1.0 - static_cast<double>(rng() % 50), POPSO_CONTINUOUS, nullptr, nullptr);
        for (int i = 0; i < rows; ++i) {
          int cols[n];
          double vals[n];
          for (int j = 0; j < n; ++j) cols[j] = j, vals[j] = static_cast<double>(rng() % 7);
          popso_add_row(m, n, cols, vals, -POPSO_INFINITY, 20.0 + rng() % 60, nullptr, nullptr);
        }
        popso_lp* lp = nullptr;
        if (popso_lp_create(m, &lp) != POPSO_OK) ++wrong;
        popso_free(m);
        for (int change = 0; change < 8; ++change) {
          const int i = static_cast<int>(rng() % rows);
          const double ub = static_cast<double>(rng() % 80) - 5.0;
          if (popso_lp_set_row_bounds(lp, 1, &i, nullptr, &ub) != POPSO_OK || popso_lp_solve(lp) != POPSO_OK) ++wrong;
          const int st = popso_lp_get_status(lp);
          double v = 0.0;
          if (st == POPSO_STATUS_OPTIMAL) popso_lp_get_objective(lp, &v);
          if (round == 0) {
            status.push_back(st);
            value.push_back(v);
          } else if (status[at] != st || value[at] != v) {
            ++wrong;
          }
          ++at;
        }
        popso_lp_free(lp);
      }
    }
  };
  std::thread a(work, 100u), b(work, 200u);
  a.join();
  b.join();
  CHECK(wrong.load() == 0);
}

// 7. One object and a stored basis for each of many LPs of one shape.
LP_TEST(stored_bases_switch_between_lps_of_one_shape) {
  Lp p = long_lp(30, 20);
  const LpPtr lp = load(p);
  struct Week {
    std::vector<double> ub;
    std::vector<int> col, row;
    double objective = 0.0;
  };
  std::vector<Week> weeks(5);
  std::vector<int> all(20);
  for (int i = 0; i < 20; ++i) all[static_cast<size_t>(i)] = i;
  std::mt19937 rng(9);
  for (Week& w : weeks) {
    for (int i = 0; i < 20; ++i) w.ub.push_back(500.0 + rng() % 2000);
    w.col.resize(30);
    w.row.resize(20);
    CHECK(popso_lp_set_row_bounds(lp.get(), 20, all.data(), nullptr, w.ub.data()) == POPSO_OK);
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &w.objective) == POPSO_OK);
    CHECK(popso_lp_get_basis(lp.get(), w.col.data(), w.row.data()) == POPSO_OK);
  }
  for (const Week& w : weeks) {
    CHECK(popso_lp_set_row_bounds(lp.get(), 20, all.data(), nullptr, w.ub.data()) == POPSO_OK);
    CHECK(popso_lp_set_basis(lp.get(), w.col.data(), w.row.data()) == POPSO_OK);
    double value = 0.0;
    long long iterations = -1;
    CHECK(popso_lp_solve(lp.get()) == POPSO_OK && popso_lp_get_objective(lp.get(), &value) == POPSO_OK);
    CHECK(popso_lp_get_iterations(lp.get(), &iterations) == POPSO_OK && iterations == 0);
    CHECK_NEAR(value, w.objective, 1e-9 * std::abs(w.objective));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) g_chains = std::max(1, std::atoi(argv[1]));
  if (argc > 2) g_seed = static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10));
  for (const auto& t : milp_test::registry()) {
    const int before = milp_test::context().failures;
    try {
      t.fn();
    } catch (const milp_test::RequireFailed&) {
      // already reported
    } catch (const std::exception& e) {
      milp_test::report_failure(t.file, 0, std::string("unexpected exception: ") + e.what());
    }
    std::printf("c_api_lp: %s %s\n", milp_test::context().failures == before ? "ok" : "FAILED", t.name);
    std::fflush(stdout);
  }
  const milp_test::Context& c = milp_test::context();
  if (c.failures == 0) std::printf("c_api_lp: all %d checks passed\n", c.checks);
  else std::printf("c_api_lp: %d of %d checks FAILED\n", c.failures, c.checks);
  return c.failures == 0 ? 0 : 1;
}
