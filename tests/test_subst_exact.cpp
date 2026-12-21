// MILP_SUBST_EXACT (T-0750; off): a coefficient or a cost that presolve's substitutions cancel to a few ulps of its terms
// stays where it is data (exact rows, and more than the input's decimals can leave), and goes where it is round-off.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

double two(int e) { return std::ldexp(1.0, e); }

// min -q with p_1 = a_1 q, p_2 = a_2 p_1, ..., v = p_L - q and p_L - v <= 1, all >= 0: the last row is q <= 1, the
// optimum -1. The substitutions leave q (or v) in it with 1 - (1 - 1/Q), Q the product of the a_i, powers of two: from
// Q = 2^50 that is within 4 ulps of its terms, though every number is exact (T-0749).
Model chain(int links, int product) {
  ModelBuilder b;
  Index last = b.add_col("q", -1.0, 0.0, kInf);
  int left = product;
  for (int k = 0; k < links; ++k) {
    const int e = left / (links - k);
    left -= e;
    const std::string n = std::to_string(k);
    const Index p = b.add_col("p" + n, 0.0, 0.0, kInf);
    const Index r = b.add_row("e" + n, 0.0, 0.0);
    b.add_coef(r, p, 1.0);
    b.add_coef(r, last, -two(e));
    last = p;
  }
  const Index v = b.add_col("v", 0.0, 0.0, kInf);
  const Index e = b.add_row("ev", 0.0, 0.0);
  b.add_coef(e, v, 1.0);
  b.add_coef(e, last, -1.0);
  b.add_coef(e, 0, 1.0);
  const Index r = b.add_row("r", -kInf, 1.0);
  b.add_coef(r, last, 1.0);
  b.add_coef(r, v, -1.0);
  return b.build();
}

// min 64 x - (192 + 3 x 2^-k) v with x = 3 v and 0 <= x <= 3 x 2^(k-1): x's cost is -2^-k once v is gone, and the optimum
// -1.5 at v = 2^(k-1). Every number is a double. Below 1e-14 of 64 (k = 41) the cost's cancellation made it 0 (T-0697).
Model cost_model(int k) {
  ModelBuilder b;
  const Index x = b.add_col("x", 64.0, 0.0, kInf);
  const Index v = b.add_col("v", -192.0 - 3.0 * two(-k), 0.0, kInf);
  const Index e = b.add_row("e", 0.0, 0.0);
  b.add_coef(e, x, 1.0);
  b.add_coef(e, v, -3.0);
  b.add_coef(b.add_row("u", -kInf, 3.0 * two(k - 1)), x, 1.0);
  return b.build();
}

// min s (M v - (a M + 1) x1 + x2) - z with a x1 = v and a x2 = v, z <= 5 and z + v >= 1: v's cost is s (1/a - 1/a) = 0 once
// both are gone, and the optimum -5. The first step leaves -s/a of s M, which no double is; without `second` (x2's cost)
// that is v's cost, v <= 1, and the optimum -5 - 1/a with s = 1, -5 with s = -1.
Model two_costs(int a, int k, double s, bool second) {
  const double M = two(k);
  ModelBuilder b;
  const Index x1 = b.add_col("x1", -s * (a * M + 1.0), 0.0, kInf);
  const Index v = b.add_col("v", s * M, 0.0, second ? kInf : 1.0);
  const Index x2 = b.add_col("x2", second ? s : 0.0, 0.0, kInf);
  const Index z = b.add_col("z", -1.0, 0.0, 9.0);
  for (const Index x : {x1, x2}) {
    const Index e = b.add_row(x == x1 ? "e1" : "e2", 0.0, 0.0);
    b.add_coef(e, x, a);
    b.add_coef(e, v, -1.0);
  }
  b.add_coef(b.add_row("u", -kInf, 5.0), z, 1.0);
  const Index g = b.add_row("g", 1.0, kInf);
  b.add_coef(g, z, 1.0);
  b.add_coef(g, v, 1.0);
  return b.build();
}

// The same in a row: M x1 - M v - x2 + z <= 5 with a M x1 = (a M + 1) v and a x2 = v is z <= 5.
Model two_coefs(int a, int k) {
  const double M = two(k);
  ModelBuilder b;
  const Index x1 = b.add_col("x1", 0.0, -kInf, kInf);
  const Index x2 = b.add_col("x2", 0.0, -kInf, kInf);
  const Index v = b.add_col("v", 0.0, -kInf, kInf);
  const Index z = b.add_col("z", -1.0, 0.0, 9.0);
  for (const Index x : {x1, x2}) {
    const Index e = b.add_row(x == x1 ? "e1" : "e2", 0.0, 0.0);
    b.add_coef(e, x, x == x1 ? a * M : a);
    b.add_coef(e, v, x == x1 ? -(a * M + 1.0) : -1.0);
  }
  const Index r = b.add_row("r", -kInf, 5.0);
  b.add_coef(r, v, -M);
  b.add_coef(r, x1, M);
  b.add_coef(r, x2, -1.0);
  b.add_coef(r, z, 1.0);
  return b.build();
}

// x free, a x - b y = 0 and c x - d y + z <= 5, y free, min cost_x x + cost_y y - z: without x, y has c b / a - d in the
// row and cost_y + cost_x b / a.
Model pair(double a, double b_, double c, double d, double cost_x, double cost_y) {
  ModelBuilder b;
  const Index x = b.add_col("x", cost_x, -kInf, kInf);
  const Index y = b.add_col("y", cost_y, -kInf, kInf);
  const Index z = b.add_col("z", -1.0, 0.0, 9.0);
  const Index e = b.add_row("e", 0.0, 0.0);
  b.add_coef(e, x, a);
  b.add_coef(e, y, -b_);
  const Index r = b.add_row("r", -kInf, 5.0);
  b.add_coef(r, x, c);
  b.add_coef(r, y, -d);
  b.add_coef(r, z, 1.0);
  return b.build();
}

// Only the aggregation of doubleton equations.
PresolveOptions aggregation_only() {
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.dual_fixing = false;
  o.substitution = o.probing = o.parallel_cols = o.dominated_cols = o.dual_aggregation = false;
  o.sparsify = o.group_prop = o.int_divisors = o.clique_merging = false;
  return o;
}

SolverParams quiet(int threads, bool deterministic, bool presolve = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.presolve = presolve;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

MipProblem problem_of(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

bool same_problem(const MipProblem& a, const MipProblem& b) {
  return same(a.row_lb, b.row_lb) && same(a.row_ub, b.row_ub) && same(a.col_lb, b.col_lb) &&
         same(a.col_ub, b.col_ub) && same(a.cost, b.cost) && a.offset == b.offset && a.is_int == b.is_int &&
         a.A.start == b.A.start && a.A.index == b.A.index && same(a.A.value, b.A.value);
}

// The whole solve with the switch on, on 1 and 4 threads in both modes: `opt`, and the switch acted in it.
void check_cured(const Model& m, double opt, const char* name, bool acts) {
  const milp_test::ScopedEnv on("MILP_SUBST_EXACT", "1");
  for (int s = 0; s < 4; ++s) {
    const long long before = Presolver::subst_exact_total();
    const SolveResult r = solve(m, quiet(s & 1 ? 4 : 1, s & 2));
    const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-6;
    const bool acted = Presolver::subst_exact_total() > before;
    if (!CHECK(right && acted == acts)) {
      std::printf("  %s, setting %d: %s %.10g for %g, acted %d\n", name, s, to_string(r.status), r.objective, opt, acted);
    }
  }
}

}  // namespace

TEST(subst_exact_product_chain) {
  // Products 2^49 to 2^53 over 1, 2, 3 and 6 equations: t0749's cases/chain2_k25.mps is 2 links at 2^50, P = 2^26 2
  // links at 2^52. At 2^53 the rounded factor 1 / (1 - 2^-53) = 1 + 2^-52 would leave twice the value. Whether the
  // elimination order meets the cancellation differs by the links (not with 6), so only the 2 links' count is asked for.
  for (const int links : {1, 2, 3, 6}) {
    for (int product = 49; product <= 53; ++product) {
      const Model m = chain(links, product);
      const milp_test::ScopedEnv on("MILP_SUBST_EXACT", "1");
      for (int s = 0; s < 4; ++s) {
        const long long before = Presolver::subst_exact_total();
        const SolveResult r = solve(m, quiet(s & 1 ? 4 : 1, s & 2));
        if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective + 1.0) <= 1e-6)) {
          std::printf("  %d links, product 2^%d, setting %d: %s %.10g\n", links, product, s, to_string(r.status), r.objective);
        }
        if (links == 2) CHECK(Presolver::subst_exact_total() > before);
      }
    }
  }
}

TEST(subst_exact_chain_presolve_alone) {
  // Off, presolve drops the coefficient and calls the model unbounded; on, v <= Q - 1 stays as a row of v's alone, its
  // coefficient 1 / (1 - 1/Q) - 1 = (1/Q) / (1 - 1/Q) to the ulp. From the rounded factor, 1 + 2^-52 at Q = 2^53, it
  // was twice that.
  for (int product = 50; product <= 53; ++product) {
    const Model m = chain(2, product);
    for (const bool on : {false, true}) {
      PresolveOptions o;
      o.subst_exact = on;
      Presolver pre;
      const PresolveStatus st = pre.run(problem_of(m), o, Logger(0));
      CHECK_EQ(pre.stats().subst_exact > 0, on);
      CHECK_EQ(pre.stats().subst_exact_cost, 0);
      CHECK(st == (on ? PresolveStatus::Reduced : PresolveStatus::Unbounded));
      if (!on || st != PresolveStatus::Reduced) continue;
      const MipProblem& q = pre.reduced();
      REQUIRE(q.num_rows() == 1 && q.num_cols() == 1 && q.A.value.size() == 1 && q.row_ub[0] == 1.0);
      const double exact = two(-product) / (1.0 - two(-product));
      if (!CHECK(std::abs(q.A.value[0] - exact) <= 2.3e-16 * exact)) {
        std::printf("  2^%d: %.17g for %.17g\n", product, q.A.value[0], exact);
      }
    }
  }
}

TEST(subst_exact_within_the_input_s_digits) {
  // (1 - 2^-k) x = y in x - y + z <= 5. The number 1 - 2^-k has k bits: above 40 it may be a decimal, rounded by up to
  // 2^-54, which leaves up to 2^-53 in the row. Four times that is refused: 2^-50 and 2^-51 stay, 2^-52 and 2^-53 (a
  // number like 0.9999999999999998 for 1) go, as without the switch. (In the chain the numbers are powers of two.)
  for (int k = 50; k <= 53; ++k) {
    PresolveOptions o = aggregation_only();
    o.subst_exact = true;
    Presolver pre;
    REQUIRE(pre.run(problem_of(pair(1.0 - two(-k), 1.0, 1.0, 1.0, 0.0, 0.0)), o, Logger(0)) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().aggregations, 1);
    CHECK_EQ(pre.stats().subst_exact, k <= 51 ? 1 : 0);
  }
  // Integers: every one up to 2^53 is its own decimal; 2^54 + 4 is what 2^54 + 3 to 2^54 + 5 are read as.
  for (const int k : {52, 54}) {
    const double step = k == 52 ? 1.0 : 4.0;
    PresolveOptions o = aggregation_only();
    o.subst_exact = true;
    Presolver pre;
    const Model m = pair(two(k), two(k) + step, two(k), two(k), 0.0, 0.0);
    REQUIRE(pre.run(problem_of(m), o, Logger(0)) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().aggregations, 1);
    CHECK_EQ(pre.stats().subst_exact, k == 52 ? 1 : 0);
  }
}

TEST(subst_exact_cost) {
  for (int k = 38; k <= 45; ++k) {
    const Model m = cost_model(k);
    check_cured(m, -1.5, ("cost 2^-" + std::to_string(k)).c_str(), k >= 41);
    for (const bool on : {false, true}) {
      PresolveOptions o;
      o.subst_exact = on;
      Presolver pre;
      CHECK(pre.run(problem_of(m), o, Logger(0)) == PresolveStatus::Reduced);
      CHECK_EQ(pre.stats().subst_exact_cost, on && k >= 41 ? 1 : 0);
      CHECK_EQ(pre.stats().cost_cancels, !on && k >= 41 ? 1 : 0);
    }
  }
}

TEST(subst_exact_kept_value_s_own_rounding) {
  // A kept value is rounded by its division, and a second step that cancels it leaves that rounding: no data. Not in the
  // doubt of the cost, it was kept as a cost of 2e-17 on v, without an upper bound, and presolve called the model
  // unbounded (T-0750's review: a = 11, M = 2^46).
  for (const int a : {3, 5, 7, 11, 13}) {
    for (int k = 46; k <= 48; ++k) {
      for (const double s : {1.0, -1.0}) {
        const milp_test::ScopedEnv on("MILP_SUBST_EXACT", "1");
        const std::string name = "a " + std::to_string(a) + ", M 2^" + std::to_string(k) + ", sign " + std::to_string(s);
        for (const bool deterministic : {false, true}) {
          const SolveResult r = solve(two_costs(a, k, s, true), quiet(1, deterministic));
          if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective + 5.0) <= 1e-6)) {
            std::printf("  %s: %s %.10g\n", name.c_str(), to_string(r.status), r.objective);
          }
        }
        for (const bool second : {false, true}) {
          PresolveOptions o = aggregation_only();
          o.subst_exact = true;
          Presolver pre;
          REQUIRE(pre.run(problem_of(two_costs(a, k, s, second)), o, Logger(0)) == PresolveStatus::Reduced);
          // The first step's value is data still, the only cost that v has; after the second it has none.
          const std::vector<double>& cost = pre.reduced().cost;
          REQUIRE(cost.size() == 2 && cost[1] == -1.0);
          CHECK_EQ(pre.stats().subst_exact_cost, 1);
          if (!CHECK(cost[0] == (second ? 0.0 : -s / a))) {
            std::printf("  %s, second %d: %.17g\n", name.c_str(), second, cost[0]);
          }
        }
      }
      // In a row the rounding ends its record (row_exact): nothing is kept after it.
      PresolveOptions o = aggregation_only();
      o.subst_exact = true;
      Presolver pre;
      REQUIRE(pre.run(problem_of(two_coefs(a, k)), o, Logger(0)) == PresolveStatus::Reduced);
      CHECK_EQ(pre.stats().aggregations, 2);
      CHECK_EQ(pre.stats().subst_exact, 1);
      const MipProblem& q = pre.reduced();  // z <= 5 as a bound, or z = 5 in the offset
      double best = q.offset;
      for (size_t j = 0; j < q.cost.size(); ++j) best += q.cost[j] < 0.0 ? q.cost[j] * q.col_ub[j] : 0.0;
      CHECK(q.A.value.empty() && std::abs(best + 5.0) <= 1e-6);
    }
  }
}

TEST(subst_exact_decimals_stay_round_off) {
  // b, c and d = b c in decimals: in doubles c b - d is 0 or the decimals' rounding (3 x 0.1 - 0.3 = 2.8e-17), which a
  // fused step computes without any rounding of its own. It is no coefficient and no cost, on or off: as a pivot it made
  // 27.25 of 160.25 (c22 of presolve_roundoff_regressions), as a cost an unbounded column (T-0134). The same model, its
  // numbers in units in which they are integers, has an exact 0.
  long long cases = 0, rounded = 0;
  for (const int unit : {10, 100, 1000}) {
    for (int b = 1; b < 40; ++b) {
      for (int c = 1; c < 40; ++c) {
        const double fb = static_cast<double>(b) / unit, fd = static_cast<double>(b * c) / unit;
        for (const bool as_cost : {false, true}) {
          const Model m = as_cost ? pair(1.0, fb, 1.0, 0.0, c, -fd) : pair(1.0, fb, c, fd, 0.0, 0.0);
          rounded += std::fma(static_cast<double>(c), fb, -fd) != 0.0;
          Presolver pre[2];
          for (int on = 0; on < 2; ++on) {
            PresolveOptions o = aggregation_only();
            o.subst_exact = on != 0;
            REQUIRE(pre[on].run(problem_of(m), o, Logger(0)) == PresolveStatus::Reduced);
          }
          ++cases;
          if (!CHECK(pre[1].stats().subst_exact + pre[1].stats().subst_exact_cost == 0 &&
                     same_problem(pre[0].reduced(), pre[1].reduced()))) {
            std::printf("  %d x %d / %d, cost %d\n", c, b, unit, as_cost);
          }
        }
      }
    }
  }
  std::printf("  %lld cases, %lld with a rounding left\n", cases, rounded);
  CHECK(rounded > cases / 10);
  // The whole solve: z <= 5 is what the author of x = 0.1 y and 3 x - 0.3 y + z <= 5 meant, not z = 9 at y = -1.4e17.
  for (const char* value : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_SUBST_EXACT", value);
    const SolveResult r = solve(pair(1.0, 0.1, 3.0, 0.3, 0.0, 0.0), quiet(1, true));
    CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective + 5.0) <= 1e-6);
  }
}

TEST(subst_exact_changes_nothing_else) {
  // The switch keeps the rows' record of MILP_AGG_ROUND=2 and nothing more: where it counts nothing, presolve's result
  // is the same to the bit, with either setting of MILP_AGG_ROUND, over the regression models.
  int models = 0, acted = 0;
  for (const auto& f : std::filesystem::directory_iterator(std::string(MILP_SOURCE_DIR) + "/tests/data/regression")) {
    if (f.path().extension() != ".mps" || f.file_size() > 20000) continue;
    const Model m = read_mps(f.path().string());
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    ++models;
    for (int level = 0; level < 3; ++level) {
      PresolveOptions o;
      o.agg_round = level > 0;
      o.agg_round_exact = level == 2;
      const long long runs0 = Presolver::agg_round_exact_runs();
      Presolver off, on;
      const PresolveStatus a = off.run(p, o, Logger(0));
      const long long runs1 = Presolver::agg_round_exact_runs();
      CHECK_EQ(off.stats().subst_exact + off.stats().subst_exact_cost, 0);
      o.subst_exact = true;
      const PresolveStatus b = on.run(p, o, Logger(0));
      CHECK_EQ(Presolver::agg_round_exact_runs() - runs1, runs1 - runs0);
      if (on.stats().subst_exact + on.stats().subst_exact_cost > 0) {
        ++acted;
        continue;
      }
      if (!CHECK(a == b && same_problem(off.reduced(), on.reduced()))) {
        std::printf("  %s, MILP_AGG_ROUND=%d\n", f.path().filename().c_str(), level);
      }
    }
  }
  std::printf("  %d models, %d presolves with a kept value\n", models, acted);
  CHECK(models > 100);
}

TEST(subst_exact_is_off_by_default) {
  CHECK(!PresolveOptions{}.subst_exact);
  milp_test::ScopedEnv env("MILP_SUBST_EXACT", nullptr);
  CHECK(!PresolveOptions::from_env().subst_exact);
  env.set("MILP_SUBST_EXACT", "1");
  CHECK(PresolveOptions::from_env().subst_exact);
  env.set("MILP_SUBST_EXACT", "0");
  CHECK(!PresolveOptions::from_env().subst_exact);
}
