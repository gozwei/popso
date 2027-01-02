// LoadedLp (solver/loaded_lp.hpp) from the inside: the steps after a failure of the simplex, down to the normal route's
// basis, and the basis over changes of rows, columns and costs. What a caller sees is tested through the C API
// (tests/c_api/test_lp_object.cpp).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/solver/loaded_lp.hpp"
#include "test_framework.hpp"

namespace {

using milp::Index;
using milp::kInf;
using milp::LoadedLp;
using milp::Model;
using milp::ModelBuilder;
using milp::Status;
using milp::VarStatus;

// After so many failed runs of the simplex a solve comes to the normal route.
constexpr int kToRoute = 3;

// min -x - 2y, x + y <= 4, x - y >= -2, 0 <= x <= 3, y >= 0: -7 at (1, 3).
Model small_lp() {
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, 0.0, 3.0), y = b.add_col("y", -2.0, 0.0, kInf);
  const Index r = b.add_row("r", -kInf, 4.0), s = b.add_row("s", -2.0, kInf);
  b.add_coef(r, x, 1.0);
  b.add_coef(r, y, 1.0);
  b.add_coef(s, x, 1.0);
  b.add_coef(s, y, -1.0);
  return b.build();
}

// Plants with capacities, customers with demands, and stocks that link the two: optimal, degenerate.
Model plan(unsigned seed, int plants, int customers) {
  std::mt19937 rng(seed);
  const auto below = [&](int k) { return static_cast<double>(rng() % static_cast<unsigned>(k)); };
  ModelBuilder b;
  std::vector<Index> capacity, stock;
  for (int p = 0; p < plants; ++p) {
    capacity.push_back(b.add_row("", -kInf, 60.0 * customers / plants + below(20)));
    stock.push_back(b.add_row("", 0.0, 0.0));
    const Index left = b.add_col("", 0.1 * (1.0 + below(9)), 0.0, 40.0), extra = b.add_col("", 50.0 + below(50), 0.0, kInf);
    b.add_coef(stock.back(), left, -1.0);
    b.add_coef(stock.back(), extra, 1.0);
    const Index made = b.add_col("", 1.0 + below(5), 0.0, kInf);
    b.add_coef(capacity.back(), made, 1.0);
    b.add_coef(stock.back(), made, 1.0);
  }
  for (int c = 0; c < customers; ++c) {
    const Index demand = b.add_row("", 10.0 + below(60), kInf);
    for (int p = 0; p < plants; ++p) {
      if (p != c % plants && below(3) == 0.0) continue;
      const Index sent = b.add_col("", 1.0 + below(40), 0.0, kInf);
      b.add_coef(demand, sent, 1.0);
      b.add_coef(stock[p], sent, -1.0);
    }
  }
  return b.build();
}

double optimum(LoadedLp& lp) {
  CHECK(lp.solve(60.0) == Status::Optimal);
  return lp.objective();
}

double fresh_optimum(const Model& m) {
  LoadedLp lp(m);
  return optimum(lp);
}

TEST(loaded_lp_goes_on_after_a_failure_of_the_simplex) {
  for (int trouble = 0; trouble <= 4; ++trouble) {
    LoadedLp lp(small_lp());
    lp.set_test_trouble(trouble);
    const Status st = lp.solve(60.0);
    // The basis there is, the slack basis, a fresh load, the normal route's basis, and then an error.
    CHECK_EQ(lp.steps().attempts, std::min(trouble + 1, 4));
    CHECK_EQ(lp.steps().reload, trouble >= 2);
    CHECK_EQ(lp.steps().route, trouble >= 3);
    CHECK(!lp.steps().cone);
    if (trouble == 4) {
      CHECK(st == Status::NumericalError && lp.status() == st);
      CHECK(lp.x().empty() && lp.row_duals().empty() && lp.dual_ray_rows().empty() && lp.primal_ray().empty());
    } else {
      CHECK(st == Status::Optimal);
      CHECK_NEAR(lp.objective(), -7.0, 1e-9);
    }
    // The next solve is a normal one, on a fresh load after the error, and has the changes made in between.
    lp.set_row_bounds(0, -kInf, 3.0);
    CHECK_NEAR(optimum(lp), -0.5 - 2.0 * 2.5, 1e-9);
    CHECK_EQ(lp.steps().attempts, 1);
    CHECK_EQ(lp.steps().reload, trouble == 4);
  }
}

// An answer whose ray the simplex or the check here refuses: the direction comes from an LP of its own.
TEST(loaded_lp_finds_the_ray_that_the_simplex_does_not) {
  // Chain 5591 of the C API's random chains (seed 4): the first two rows are parallel in x4 and x5 up to rounding.
  ModelBuilder b;
  const double cost[] = {-2.0, -5.0, -0.8, 0.0, -3.0, -0.4};
  const double lb[] = {-1.0, -kInf, -35.0, -7.5, -kInf, -25.0}, ub[] = {kInf, kInf, -35.0, 0.5, kInf, kInf};
  for (int j = 0; j < 6; ++j) b.add_col("", cost[j], lb[j], ub[j]);
  const auto row = [&](double lo, double up, const std::vector<double>& a) {
    const Index i = b.add_row("", lo, up);
    for (Index j = 0; j < 6; ++j)
      if (a[j] != 0.0) b.add_coef(i, j, a[j]);
  };
  row(-4.0, kInf, {-6.0, -8.0, 0.0, 0.0, -2.0, 0.2});
  row(0.08, 0.13, {0.0, 0.0, 0.0, 0.08, -0.09, 0.009});
  row(-14.0, kInf, {8.0, 1.0, 0.6, 0.0, 0.0, 0.5});
  row(-18.5, -3.5, {0.0, 1.0, 0.6, 0.0, 0.0, 0.0});
  const Model m = b.build();
  LoadedLp lp(m);
  CHECK(lp.solve(60.0) == Status::Unbounded);
  // And where every run of the simplex fails after it has seen a ray.
  LoadedLp again(m);
  again.set_test_trouble(3);
  CHECK(again.solve(60.0) == Status::Unbounded);
  CHECK(again.steps().cone && !again.steps().route && again.steps().attempts == 3);
  for (const LoadedLp* p : {&lp, &again}) {
    REQUIRE(p->x().size() == 6 && p->primal_ray().size() == 6);
    CHECK(m.violation(p->x()).max() <= 1e-6);
    const std::vector<double>& d = p->primal_ray();
    CHECK_NEAR(d[4], 0.1, 1e-9);  // the only direction there is
    CHECK_NEAR(d[5], 1.0, 1e-9);
    CHECK(std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) + std::abs(d[3]) <= 1e-9);
  }
  // The point's basis starts the next solve. With x5 bounded the LP has an optimum.
  again.set_col_bounds(5, -25.0, 1000.0);
  LoadedLp bounded(m);
  bounded.set_col_bounds(5, -25.0, 1000.0);
  CHECK_NEAR(optimum(again), optimum(bounded), 1e-6 * std::abs(bounded.objective()));

  // A claim that is false (the simplex's test switch): never Unbounded, and nothing of it is left afterwards.
  for (int claims : {1, 3, 50}) {
    LoadedLp small(small_lp());
    small.simplex().set_test_unbounded(claims);
    const Status st = small.solve(60.0);
    CHECK(st == Status::Optimal || st == Status::NumericalError);
    CHECK(!small.steps().cone && small.primal_ray().empty());
    small.simplex().set_test_unbounded(0);
    small.set_row_bounds(0, -kInf, 4.0);
    CHECK_NEAR(optimum(small), -7.0, 1e-9);
  }
}

// min -x_n over x_0 >= x_1 >= ... >= x_n >= 0 and x_0 <= g x_n: every ray moves all columns. With g = 1 there is one; with g
// a last part in 1e12 less there is none, and the point 0 is the only one, though the ray of ones misses one row by no more
// than that part. 1,000 columns without a ray are too many for exact arithmetic: the ray of ones is refused all the same.
TEST(loaded_lp_confirms_a_long_ray) {
  const auto cycle = [](Index n, double g) {
    ModelBuilder b;
    for (Index j = 0; j <= n; ++j) b.add_col("", j == n ? -1.0 : 0.0, 0.0, kInf);
    for (Index j = 0; j <= n; ++j) {
      const Index i = b.add_row("", -kInf, 0.0);
      b.add_coef(i, (j + 1) % (n + 1), 1.0);
      b.add_coef(i, j, j == n ? -g : -1.0);
    }
    return b.build();
  };
  for (const Index n : {200, 1000}) {
    LoadedLp open(cycle(n, 1.0));
    CHECK(open.solve(60.0) == Status::Unbounded);
    REQUIRE(open.primal_ray().size() == static_cast<size_t>(n) + 1);
    for (const double e : open.primal_ray()) CHECK(e == open.primal_ray()[0]);
    LoadedLp closed(cycle(n, 1.0 - 1e-12));
    CHECK(closed.solve(60.0) != Status::Unbounded && closed.primal_ray().empty());
  }
}

TEST(loaded_lp_takes_the_basis_of_the_normal_route) {
  long long by_simplex = 0, after_route = 0;
  for (unsigned seed = 1; seed <= 20; ++seed) {
    const Model m = plan(seed, 6, 25);
    LoadedLp routed(m), plain(m);
    const double value = optimum(plain);
    CHECK(!plain.steps().route);
    by_simplex += plain.iterations();
    routed.set_test_trouble(kToRoute);
    CHECK_NEAR(optimum(routed), value, 1e-9 * std::abs(value));
    CHECK(routed.steps().route && routed.steps().attempts == kToRoute + 1);
    CHECK(routed.iterations() > kToRoute * routed.steps().last);  // the failed runs and the route count too
    after_route += routed.steps().last;
    // The next solve goes on from there.
    routed.set_row_bounds(0, -kInf, 100.0);
    plain.set_row_bounds(0, -kInf, 100.0);
    CHECK_NEAR(optimum(routed), optimum(plain), 1e-9 * std::abs(plain.objective()));
    CHECK(!routed.steps().route);
  }
  CHECK(by_simplex > 400 && after_route <= by_simplex / 20);

  // No optimum, no basis: the route is no proof for an infeasible LP. The next solve has the ray.
  Model none = small_lp();
  none.row_lb[0] = 6.5, none.row_ub[0] = kInf;  // x + y >= 6.5 and y <= x + 2 and x <= 3: fine
  CHECK_NEAR(fresh_optimum(none), -3.0 - 10.0, 1e-9);
  none.row_lb[0] = 8.5;
  LoadedLp empty(none);
  empty.set_test_trouble(kToRoute);
  CHECK(empty.solve(60.0) == Status::NumericalError && !empty.steps().route && empty.dual_ray_rows().empty());
  CHECK(empty.solve(60.0) == Status::Infeasible && empty.dual_ray_rows().size() == 2);
  CHECK(empty.steps().attempts == 1 && empty.steps().reload);
}

TEST(loaded_lp_keeps_the_basis_when_rows_come_and_go) {
  long long warm = 0, cold = 0;
  int kept = 0, changes = 0;
  for (unsigned seed = 1; seed <= 20; ++seed) {
    std::mt19937 rng(seed);
    Model m = plan(seed, 6, 25);
    LoadedLp lp(m);
    optimum(lp);
    std::vector<VarStatus> col, row;
    for (int step = 0; step < 6; ++step) {
      if (step % 2 == 0) {
        // Rows that cut the point off: two columns with a positive value get less together.
        std::vector<Index> start{0}, index;
        std::vector<double> value, lo, up;
        for (Index j = 0, last = -1; j < lp.num_cols() && lo.size() < 3; ++j) {
          if (lp.x()[j] < 1.0 || rng() % 3 != 0) continue;
          if (last < 0) {
            last = j;
            continue;
          }
          index.insert(index.end(), {last, j});
          value.insert(value.end(), {1.0, 1.0});
          start.push_back(static_cast<Index>(index.size()));
          lo.push_back(-kInf);
          up.push_back(0.9 * (lp.x()[last] + lp.x()[j]));
          last = -1;
        }
        lp.add_rows(static_cast<Index>(lo.size()), start, index, value, lo, up);
      } else {
        // The rows added last go again, the tight ones too.
        std::vector<Index> gone;
        for (Index i = m.num_rows(); i < lp.num_rows(); ++i) gone.push_back(i);
        lp.delete_rows(gone);
      }
      ++changes;
      lp.get_basis(col, row);
      const auto rows_basic = std::count(row.begin(), row.end(), VarStatus::Basic);
      const auto cols_basic = std::count(col.begin(), col.end(), VarStatus::Basic);
      CHECK_EQ(rows_basic + cols_basic, static_cast<std::ptrdiff_t>(lp.num_rows()));
      kept += cols_basic > 0;
      if (lp.solve(60.0) == Status::Infeasible) break;  // cut too much
      CHECK(lp.status() == Status::Optimal);
      warm += lp.iterations();
      const double value = lp.objective();
      if (step % 2 == 1) {
        LoadedLp fresh(m);
        CHECK_NEAR(value, optimum(fresh), 1e-9 * std::abs(value));
        cold += 2 * fresh.iterations();  // for the solve with the added rows as well
      }
    }
  }
  CHECK(changes >= 100 && kept == changes);
  CHECK(cold > 1000 && warm < cold / 4);
}

// The LP of these columns of m, in this order.
Model with_columns(const Model& m, const std::vector<Index>& cols) {
  ModelBuilder b;
  for (Index i = 0; i < m.num_rows(); ++i) b.add_row("", m.row_lb[i], m.row_ub[i]);
  for (const Index j : cols) {
    const Index k = b.add_col("", m.obj[j], m.col_lb[j], m.col_ub[j]);
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) b.add_coef(m.A.index[p], k, m.A.value[p]);
  }
  return b.build();
}

// Costs change, columns go (basic ones too) and come back: each solve goes on from the basis, with the optimum of a fresh
// one.
TEST(loaded_lp_keeps_the_basis_when_costs_and_columns_change) {
  long long costs_warm = 0, costs_cold = 0, gone_warm = 0, gone_cold = 0, back_warm = 0, back_cold = 0;
  int basic_gone = 0, kept = 0, changes = 0;
  const auto fresh = [](const Model& m, double value, long long& cold) {
    LoadedLp lp(m);
    CHECK_NEAR(value, optimum(lp), 1e-9 * std::abs(value));
    cold += lp.iterations();
  };
  for (unsigned seed = 1; seed <= 20; ++seed) {
    std::mt19937 rng(seed);
    Model m = plan(seed, 6, 25);
    LoadedLp lp(m);
    optimum(lp);
    std::vector<VarStatus> col, row;
    const auto keeps = [&] {
      lp.get_basis(col, row);
      const auto cols_basic = std::count(col.begin(), col.end(), VarStatus::Basic);
      const auto rows_basic = std::count(row.begin(), row.end(), VarStatus::Basic);
      CHECK_EQ(cols_basic + rows_basic, static_cast<std::ptrdiff_t>(lp.num_rows()));
      ++changes;
      kept += cols_basic > lp.num_rows() / 2;
    };
    for (int step = 0; step < 3; ++step) {
      for (int k = 0; k < 5; ++k) {
        const Index j = static_cast<Index>(rng() % static_cast<unsigned>(m.num_cols()));
        m.obj[j] = 1.0 + static_cast<double>(rng() % 40);
        lp.set_cost(j, m.obj[j]);
      }
      keeps();
      double value = optimum(lp);
      costs_warm += lp.iterations();
      fresh(m, value, costs_cold);

      // One in eight of the ways from a plant to a customer, but never a customer's last one: the LP stays feasible. They
      // come after the three columns of each plant, and the customers' rows after the plants' two.
      const auto customer = [&m](Index j) {
        const Index* rows = &m.A.index[m.A.begin(j)];
        return std::max(rows[0], rows[1]);
      };
      std::vector<int> ways(static_cast<size_t>(m.num_rows()), 0);
      for (Index j = 18; j < m.num_cols(); ++j) ++ways[customer(j)];
      std::vector<Index> gone, left;
      lp.get_basis(col, row);
      for (Index j = 0; j < m.num_cols(); ++j) {
        if (j < 18 || ways[customer(j)] == 1 || rng() % 8 != 0) {
          left.push_back(j);
          continue;
        }
        --ways[customer(j)];
        gone.push_back(j);
        basic_gone += col[j] == VarStatus::Basic;
      }
      const Model less = with_columns(m, left);
      lp.delete_cols(gone);
      keeps();
      value = optimum(lp);
      gone_warm += lp.iterations();
      fresh(less, value, gone_cold);

      // The same columns come back, behind the others.
      std::vector<Index> start{0}, index;
      std::vector<double> entry, cost, lo, up;
      for (const Index j : gone) {
        for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
          index.push_back(m.A.index[p]);
          entry.push_back(m.A.value[p]);
        }
        start.push_back(static_cast<Index>(index.size()));
        cost.push_back(m.obj[j]), lo.push_back(m.col_lb[j]), up.push_back(m.col_ub[j]);
      }
      lp.add_cols(static_cast<Index>(gone.size()), start, index, entry, cost, lo, up);
      keeps();
      value = optimum(lp);
      back_warm += lp.iterations();
      left.insert(left.end(), gone.begin(), gone.end());
      m = with_columns(m, left);
      fresh(m, value, back_cold);
    }
  }
  std::printf("  costs %lld of %lld iterations, columns gone %lld of %lld (%d basic), back %lld of %lld\n", costs_warm,
              costs_cold, gone_warm, gone_cold, basic_gone, back_warm, back_cold);
  CHECK(kept == changes && basic_gone > 50);
  CHECK(costs_cold > 1000 && costs_warm < costs_cold / 4 && gone_warm < gone_cold / 4 && back_warm < back_cold / 4);
}

// Duals that are a little off, as an ill-conditioned basis gives them, come back to the basis's own in a step or two.
TEST(loaded_lp_refines_duals) {
  for (unsigned seed = 1; seed <= 5; ++seed) {
    const Model m = plan(seed, 6, 25);
    LoadedLp lp(m);
    optimum(lp);
    std::vector<double> y;
    CHECK(lp.simplex().row_duals(y));
    std::mt19937 rng(seed);
    for (double& e : y) e += 1e-3 * (static_cast<double>(rng() % 2001) - 1000.0);
    lp.simplex().refine_row_duals(y);
    lp.simplex().refine_row_duals(y);
    for (size_t i = 0; i < y.size(); ++i) CHECK_NEAR(y[i], lp.row_duals()[i], 1e-11);
    std::vector<VarStatus> col, row;
    lp.get_basis(col, row);
    for (Index j = 0; j < m.num_cols(); ++j) {
      double d = m.obj[j];
      for (Index p = m.A.begin(j); p < m.A.end(j); ++p) d -= m.A.value[p] * y[m.A.index[p]];
      if (col[j] == VarStatus::Basic) CHECK_NEAR(d, 0.0, 1e-11);
    }
  }
}

// The steps after a failure of the simplex have the new costs and columns too.
TEST(loaded_lp_goes_on_after_a_failure_with_new_costs_and_columns) {
  for (int trouble = 0; trouble <= 4; ++trouble) {
    LoadedLp lp(small_lp());
    CHECK_NEAR(optimum(lp), -7.0, 1e-9);
    // min -3x - 2y - 8z, and z <= 1 takes 2 of the first row's 4: -14 at (2, 0, 1).
    lp.set_cost(0, -3.0);
    lp.add_cols(1, {0, 1}, {0}, {2.0}, {-8.0}, {0.0}, {1.0});
    lp.set_test_trouble(trouble);
    const Status st = lp.solve(60.0);
    CHECK_EQ(st, trouble == 4 ? Status::NumericalError : Status::Optimal);
    if (trouble < 4) CHECK_NEAR(lp.objective(), -14.0, 1e-9);
    lp.delete_cols({0});  // y = 2 and z = 1: -12
    CHECK_NEAR(optimum(lp), -12.0, 1e-9);
    CHECK_EQ(lp.steps().reload, trouble == 4);
    CHECK_EQ(lp.num_cols(), 2);
  }
}

// One object a thread, many at once (run by the thread sanitizer too): the route's solver and the simplex share nothing
// but counters and settings.
TEST(loaded_lps_in_threads) {
  std::vector<double> value(2, 0.0);
  std::atomic<int> wrong{0};
  const auto work = [&](int t) {
    for (unsigned seed = 1; seed <= 5; ++seed) {
      LoadedLp lp(plan(seed, 5, 15));
      wrong += lp.solve(60.0) != Status::Optimal || lp.steps().route;
      value[static_cast<size_t>(t)] += lp.objective();
      lp.set_test_trouble(kToRoute);
      lp.set_row_bounds(0, -kInf, 120.0);
      wrong += lp.solve(60.0) != Status::Optimal || !lp.steps().reload || !lp.steps().route;
      value[static_cast<size_t>(t)] += lp.objective();
    }
  };
  std::thread other(work, 1);
  work(0);
  other.join();
  CHECK_EQ(wrong.load(), 0);
  CHECK(value[0] > 0.0 && value[0] == value[1]);
}

}  // namespace
