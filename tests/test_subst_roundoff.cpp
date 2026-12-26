// MILP_SUBST_ROUNDOFF (T-0861; on since T-0867): a coefficient that a substitution cancels is judged by its exact value,
// which the records of the substitutions before give: 0 (round-off) goes, a real difference stays at that value, and
// postsolve computes the substituted columns from the exact coefficients where the rounded ones leave the point off the
// model.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/answer_repair.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

const Logger kQuiet(0);

SolverParams quiet(int threads, bool deterministic) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  // The tests compare to 1e-6 of optima up to 2^46: within the default gap the threads' order would choose the point.
  if (threads > 1 && !deterministic) p.mip_rel_gap = 0.0, p.mip_abs_gap = 0.0;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Substitutions alone, so that the two steps are the ones the test means.
PresolveOptions substitution_only(bool on) {
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.dual_fixing = false;
  o.probing = o.parallel_cols = o.dominated_cols = o.dual_aggregation = false;
  o.sparsify = o.group_prop = o.int_divisors = o.clique_merging = false;
  o.subst_roundoff = on;
  return o;
}

// min -z with p x + 8 b y + (2p + 3b) z = 0, q x + 8 s y + (2q + 3s) z = 0 and u x + (2u + delta) z <= 0,
// 0 <= z <= top, x and y free. The two equations leave the line (x, y, z) = t (-16, -3, 8), on which the third row is
// 8 delta t <= 0: nothing with delta = 0 (the optimum -top), z <= 0 with delta > 0. x out of the first equation rounds a
// quotient by p, and y's coefficient in the second is then 8 (s p - q b) / p, small where q / p is near s / b: the
// rounding grows by about s p / (s p - q b) on its way into the third row.
// top = 2^24: at 2^30 the optimum's own rounding in the third row passes 1e-6 (NUMERIC, without presolve too).
constexpr double kTop = 0x1p24;
Model line(int p, int b, int q, int s, double u, double delta, double top) {
  ModelBuilder m;
  const Index x = m.add_col("x", 0.0, -kInf, kInf);
  const Index y = m.add_col("y", 0.0, -kInf, kInf);
  const Index z = m.add_col("z", -1.0, 0.0, top);
  const Index e1 = m.add_row("e1", 0.0, 0.0);
  m.add_coef(e1, x, p), m.add_coef(e1, y, 8.0 * b), m.add_coef(e1, z, 2.0 * p + 3.0 * b);
  const Index e2 = m.add_row("e2", 0.0, 0.0);
  m.add_coef(e2, x, q), m.add_coef(e2, y, 8.0 * s), m.add_coef(e2, z, 2.0 * q + 3.0 * s);
  const Index r = m.add_row("r", -kInf, 0.0);
  m.add_coef(r, x, u), m.add_coef(r, z, 2.0 * u + delta);
  return m.build();
}

// T-0861's review (T-0867): the same equations and u x + (2u - d) z + w <= 0, max w, 0 <= w <= 1e6. The third row is
// alpha e1 + beta e2 + w - d z with alpha = u s / det, beta = -u b / det: the exact optimum is d top, at
// x = -2 top, y = -3 top / 8, z = top. The two substitutions leave -d z next to w: a real difference, which T-0861 took
// for round-off where the bound on the steps' rounding was larger. `items`: so many interchangeable items beside them,
// each two binaries of which one may be 1, all in one knapsack; an equation with a free column of its own tells each
// item from the others until presolve substitutes that column.
Model line_w(int p, int b, int q, int s, double u, double d, double top, int items = 0) {
  ModelBuilder m;
  const Index x = m.add_col("x", 0.0, -kInf, kInf);
  const Index y = m.add_col("y", 0.0, -kInf, kInf);
  const Index z = m.add_col("z", 0.0, 0.0, top);
  const Index w = m.add_col("w", -1.0, 0.0, 1e6);
  const Index e1 = m.add_row("e1", 0.0, 0.0);
  m.add_coef(e1, x, p), m.add_coef(e1, y, 8.0 * b), m.add_coef(e1, z, 2.0 * p + 3.0 * b);
  const Index e2 = m.add_row("e2", 0.0, 0.0);
  m.add_coef(e2, x, q), m.add_coef(e2, y, 8.0 * s), m.add_coef(e2, z, 2.0 * q + 3.0 * s);
  const Index r = m.add_row("r", -kInf, 0.0);
  m.add_coef(r, x, u), m.add_coef(r, z, 2.0 * u - d), m.add_coef(r, w, 1.0);
  if (items > 0) {
    const Index knapsack = m.add_row("knapsack", -kInf, 2.5 * items);
    for (int i = 0; i < items; ++i) {
      const std::string n = std::to_string(i);
      const Index one = m.add_row("one" + n, -kInf, 1.0), own = m.add_row("own" + n, 0.0, 0.0);
      for (int j = 0; j < 2; ++j) {
        const Index v = m.add_col("i" + n + "_" + std::to_string(j), -3.0 - j, 0.0, 1.0, VarType::Integer);
        m.add_coef(one, v, 1.0), m.add_coef(knapsack, v, 3.0 + 2.0 * j);
        if (j == 0) m.add_coef(own, v, i + 1.0);
      }
      m.add_coef(own, m.add_col("f" + n, 0.0, -kInf, kInf), 1.0);
    }
  }
  return m.build();
}

// The review's 41 (private/analysis/t0867/lost2-base.txt; arm64): right with the switch off, lost with it as T-0861
// built it, and lost without presolve too. {p, b, q, s, u, log2 top, log2 d}.
struct Lost41 {
  int p, b, q, s, u, top, d;
};
constexpr Lost41 kLost41[] = {
    {7, 5, 4, 3, 9, 27, -44},     {17, 5, 14, 4, 9, 27, -44},   {23, 5, 18, 4, 7, 27, -44},
    {27, 5, 22, 4, 5, 27, -44},   {31, 5, 19, 3, 9, 27, -44},   {33, 5, 13, 2, 7, 27, -44},
    {37, 5, 22, 3, 5, 27, -44},   {37, 11, 17, 5, 5, 27, -44},  {37, 17, 11, 5, 3, 27, -44},
    {39, 5, 8, 1, 7, 27, -44},    {39, 5, 23, 3, 7, 27, -44},   {39, 5, 31, 4, 3, 27, -44},
    {41, 5, 8, 1, 7, 27, -44},    {41, 11, 11, 3, 3, 27, -44},  {41, 11, 26, 7, 3, 27, -44},
    {43, 5, 17, 2, 5, 27, -44},   {43, 5, 26, 3, 3, 27, -44},   {43, 11, 4, 1, 9, 27, -44},
    {47, 5, 28, 3, 7, 27, -44},   {47, 5, 38, 4, 7, 27, -44},   {49, 5, 29, 3, 9, 27, -44},
    {49, 11, 18, 4, 7, 27, -44},  {51, 5, 41, 4, 3, 27, -44},   {51, 23, 11, 5, 3, 27, -44},
    {53, 5, 21, 2, 3, 27, -44},   {53, 5, 32, 3, 5, 27, -44},   {57, 5, 23, 2, 7, 27, -44},
    {57, 5, 46, 4, 3, 27, -44},   {59, 5, 12, 1, 5, 27, -44},   {59, 5, 24, 2, 9, 27, -44},
    {59, 11, 27, 5, 5, 27, -44},  {59, 17, 14, 4, 9, 27, -44},  {61, 5, 12, 1, 5, 27, -44},
    {61, 5, 24, 2, 9, 27, -44},   {61, 5, 37, 3, 5, 27, -44},   {61, 11, 22, 4, 5, 27, -44},
    {61, 17, 25, 7, 1, 27, -44},  {33, 5, 20, 3, 1, 30, -46},   {13, 5, 5, 2, 1, 30, -48},
    {13, 5, 10, 4, 1, 30, -48},   {33, 5, 20, 3, 1, 30, -48},
};

PresolveStats presolve_stats(const Model& m, const PresolveOptions& o) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, o, kQuiet);
  return pre.stats();
}

}  // namespace

TEST(subst_roundoff_near_ray_2156) {
  // unbounded_random_near_rays 8510101 #2156: 1.1e-13 c3 left of 29.5 - 29.5, some 17 ulps, where the first step's
  // rounding makes up to 1.2e-13 of it. Kept, the row reads c3 = 0 and the answer is 0.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0861_near_ray2156.mps");
  const double opt = -0x1p46, tol = 0x1p46 * 1e-6;
  const std::vector<double> planted = {-0x1p43, 3.0, -1649267441664.0, 0x1p42};
  REQUIRE(m.violation(planted).max() == 0.0);
  milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", "0");
  for (const char* sibling : {"", "MILP_SUBST_EXACT"}) {
    milp_test::ScopedEnv other;
    if (*sibling != '\0') other.set(sibling, "1");
    for (int s = 0; s < 4; ++s) {
      const SolverParams params = quiet(s & 1 ? 4 : 1, s & 2);
      long long before = Presolver::subst_roundoff_total();
      env.set("MILP_SUBST_ROUNDOFF", "0");
      solve(m, params);
      CHECK(Presolver::subst_roundoff_total() == before);
      env.set("MILP_SUBST_ROUNDOFF", "1");
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= tol)) {
        std::printf("  setting %d %s: %s %.17g\n", s, sibling, to_string(r.status), r.objective);
      }
      CHECK(Presolver::subst_roundoff_total() > before);
    }
  }
}

TEST(subst_roundoff_copy_side) {
  // copyb:8510011:1781 of the regression screen (T-0867): R3 is R2 times -10 to the input's digits. x2 out of R0 and
  // x1 out of R2 leave R3 with -3.748e-14 x0 (stored at that exact value) <= a side that cancelled as well: kept as
  // fl(s - f t), it was -5.5100e-9 where the exact side is -5.4997e-9 (f's rounding times t), x0 >= 147009 for 146734,
  // and the answer 566047.7 for 505260.4. The side is stored at its exact value too (outward by its record's error).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0867_copyb1781.mps");
  const double opt = 505260.4066329737, tol = 1e-6 * opt;
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  for (const bool on : {false, true}) {
    PresolveOptions o;
    o.subst_roundoff = on;
    Presolver pre;
    pre.run(p, o, kQuiet);
    CHECK(pre.stats().subst_roundoff_side == (on ? 1 : 0));
  }
  milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", "1");
  for (int s = 0; s < 4; ++s) {
    const SolveResult r = solve(m, quiet(s & 1 ? 4 : 1, s & 2));
    if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= tol)) {
      std::printf("  setting %d: %s %.17g, exact %.17g\n", s, to_string(r.status), r.objective, opt);
    }
  }
}

TEST(subst_roundoff_copy_side_lost_terms) {
  // Copies of an equation of which the substitution also lets a term go that is negligible by the rules (under 1e-9 over
  // its column's range) but not beside the coefficient that stays: the side goes to its exact value, outward by what is
  // gone. Each was answered worse than the optimum by a narrower rule, and right without the switch (4033 only where a
  // multiply and the add after it are rounded once: 394110 on x86-64):
  // - 987: an inequality's side left at fl(s - f t) where a term had gone (T-0867's review);
  // - 3790: an equation's side stored at the nearest to the exact one, whatever had gone: 2.48e-16 beside -2.61e-18 x2
  //   is 95 in x2. It becomes a range;
  // - 4033: a side left where it was off its exact value by less than what had gone;
  // - 2483: a side left because terms of a few ulps had gone on columns without a bound. They stay in such a row;
  // - 2044: the side moved without such a term, 3.17e-17 x3 beside -6.06e-14 x0 (right at 0 on x86-64 only, by luck).
  const struct { const char* name; double opt; } cases[] = {{"copyb987", -4733271.405425121},
                                                            {"copyb2044", -2640410.7883260758},
                                                            {"copyb2483", -1654628.328866269},
                                                            {"copyb3790", -121569356.46537478},
                                                            {"copybw4033", 394098.3356791766}};
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0867_" + c.name + ".mps");
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (const bool on : {false, true}) {
      PresolveOptions o;
      o.subst_roundoff = on;
      Presolver pre;
      pre.run(p, o, kQuiet);
      CHECK(pre.stats().subst_roundoff_side == (on ? 1 : 0));
    }
    milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", "1");
    for (int s = 0; s < 4; ++s) {
      // Within the rows' tolerance a better answer than the exact optimum is right, and all of these have one.
      const SolveResult r = solve(m, quiet(s & 1 ? 4 : 1, s & 2));
      if (!CHECK(r.status == Status::Optimal && r.has_solution && r.objective <= c.opt + 1e-6 * std::abs(c.opt) &&
                 m.violation(r.x).max() <= 1e-6)) {
        std::printf("  %s, setting %d: %s %.17g, exact %.17g\n", c.name, s, to_string(r.status), r.objective, c.opt);
      }
    }
  }
}

TEST(subst_roundoff_two_steps) {
  // Every pair of equations with small numbers whose second loses most of y's coefficient: the third row is empty in
  // exact arithmetic. Presolve alone: with the switch no coefficient stays in it.
  int kept_off = 0, kept_on = 0, dropped = 0, wrong = 0, cases = 0;
  for (int p = 3; p <= 61; p += 2) {
    for (int b = 5; b <= 47; b += 6) {
      for (int q = 1; q < p; ++q) {
        const int s = static_cast<int>(std::lround(static_cast<double>(q) * b / p));
        const int det = s * p - q * b;
        if (s == 0 || det == 0 || std::abs(det) > 2) continue;
        ++cases;
        const Model m = line(p, b, q, s, 1.0 + 2.0 * (q % 5), 0.0, kTop);
        const PresolveStats off = presolve_stats(m, substitution_only(false));
        const PresolveStats on = presolve_stats(m, substitution_only(true));
        CHECK(off.subst_roundoff == 0);
        kept_off += off.subst_kept > 0;
        kept_on += on.subst_kept > 0;
        dropped += on.subst_roundoff > 0;
        if (off.subst_kept == 0) continue;
        // The whole solve where a coefficient stayed: the optimum with the switch (without it 0 in 94 of 394 on arm64).
        const milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", "1");
        const SolveResult r = solve(m, quiet(1, true));
        if (!CHECK(r.status == Status::Optimal && std::abs(r.objective + kTop) <= kTop * 1e-6)) {
          ++wrong;
          std::printf("  p %d b %d q %d s %d: %s %.10g\n", p, b, q, s, to_string(r.status), r.objective);
        }
      }
    }
  }
  std::printf("  subst_roundoff: %d models, a coefficient kept in %d without the switch, in %d with it, dropped in %d, "
              "%d wrong\n", cases, kept_off, kept_on, dropped, wrong);
  CHECK(kept_off > 0);
  CHECK(kept_on == 0);
  CHECK(dropped >= kept_off);
}

TEST(subst_roundoff_keeps_data) {
  // What is left is larger than the steps' rounding: data, z <= 0 in the third row, and it stays as without the switch.
  // delta = 2^-43 = 1.1e-13, within 1e-14 of the terms that cancel (11 to 31); s p - q b = 1.
  const Model m = line(3, 5, 1, 2, 3.0, 0x1p-43, kTop);
  for (const bool on : {false, true}) {
    const PresolveStats st = presolve_stats(m, substitution_only(on));
    CHECK(st.subst_kept == 1 && st.subst_roundoff == 0);
  }
  // One step from the input's rows has its own rounding only, within 4 ulps: the switch changes nothing (T-0138's
  // model).
  ModelBuilder b;
  const Index xj = b.add_col("xj", 0.0, -kInf, kInf), xk = b.add_col("xk", 0.0, 0.0, 1e5, VarType::Integer);
  const Index y = b.add_col("y", -1000.0, 0.0, 5.0);
  const Index e = b.add_row("e", 0.0, 0.0), r = b.add_row("r", -kInf, 0.0);
  b.add_coef(e, xj, 1.0), b.add_coef(e, xk, -9999.99999999991);
  b.add_coef(r, xj, 1.0), b.add_coef(r, xk, -1e4), b.add_coef(r, y, 1.0);
  const Model one = b.build();
  for (const bool on : {false, true}) {
    PresolveOptions o;
    o.subst_roundoff = on;
    const PresolveStats st = presolve_stats(one, o);
    CHECK(st.subst_kept == 1 && st.subst_roundoff == 0);
  }
}

TEST(subst_roundoff_real_difference) {
  // T-0867: the review's 41. With the switch the -d z that is left is not dropped but stored at its exact value, and
  // the switch loses none of them: each that is right without it (the optimum d top within 2e-6, as the review judged
  // it) is right with it. Where the steps' arithmetic is fused (clang on arm64, a*b+c contracted) both values are
  // right on all 41; unfused (gcc, x86-64) the first step's rounding of z's coefficient is larger (1.8e-15 against
  // 2.8e-17 on the first of them), the third row's side takes it twice (from the equation's side record and in the
  // stored exact coefficient), and 19 of the 41 are lost with either value (and without presolve): 22 right with the
  // switch on gcc (x86-64) and on clang with -ffp-contract=off, 20 without it there.
  int stored = 0, right_on = 0, right_off = 0;
  for (const Lost41& c : kLost41) {
    const double top = std::ldexp(1.0, c.top), d = std::ldexp(1.0, c.d);
    const Model m = line_w(c.p, c.b, c.q, c.s, c.u, d, top);
    const PresolveStats st = presolve_stats(m, substitution_only(true));
    CHECK(st.subst_roundoff == 0);
    stored += st.subst_roundoff_value > 0;
    bool right[2] = {false, false};
    SolveResult r[2];
    for (const int on : {0, 1}) {
      const milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", on ? "1" : "0");
      r[on] = solve(m, quiet(1, true));
      right[on] = r[on].status == Status::Optimal && std::abs(-r[on].objective - d * top) <= 2e-6;
    }
    right_off += right[0];
    right_on += right[1];
    if (!CHECK(right[1] || !right[0])) {
      std::printf("  p %d b %d q %d s %d u %d top 2^%d d 2^%d: right without the switch, with it %s %.10g, exact "
                  "%.10g\n", c.p, c.b, c.q, c.s, c.u, c.top, c.d, to_string(r[1].status), -r[1].objective, d * top);
    }
  }
  std::printf("  subst_roundoff: of the review's 41, %d stored at the exact value, %d right with the switch, %d "
              "without\n", stored, right_on, right_off);
  CHECK(stored > 0);
  CHECK(right_on >= right_off);
  CHECK(right_on >= 22);
}

TEST(subst_roundoff_exact_side_record) {
  // T-0926: MILP_EXACT_SIDE_RECORD keeps the exact rows' sides next to the coefficients' roundings, and a side whose
  // record holds the rounding of a coefficient that is now stored at its exact value comes back in. Unfused (gcc on
  // x86-64, clang with -ffp-contract=off), the first of the 41 moved the third row's upper side 0 -> 4.7e-6 (its record
  // carried 45 times from the second row's) and stored z's coefficient at its exact -2^-44: the side goes back to
  // 6.5e-20 and the optimum is d top. On p41 b11 q11 z's coefficient went as 1.8e-15 of round-off for the exact
  // -5.7e-14: kept at that. Two at top 2^30 are then right in the presolved problem, and the point postsolved with the
  // rounded coefficients misses e1 by 2.4e-6 only in exact arithmetic (by 0 in double sums): NUMERIC at the right value,
  // OPTIMAL with MILP_HOLDS_EXACT=1, which postsolves them with the exact ones. Fused (arm64), all 41 are right with
  // either value. The switch loses none that is right without it.
  int right[3] = {0, 0, 0}, moved = 0;
  for (const Lost41& c : kLost41) {
    const double top = std::ldexp(1.0, c.top), d = std::ldexp(1.0, c.d);
    const Model m = line_w(c.p, c.b, c.q, c.s, c.u, d, top);
    bool ok[3] = {false, false, false};
    SolveResult r[3];
    for (const int arm : {0, 1, 2}) {  // off, on, on with MILP_HOLDS_EXACT=1
      milp_test::ScopedEnv env("MILP_EXACT_SIDE_RECORD", arm > 0 ? "1" : "0");
      env.set("MILP_HOLDS_EXACT", arm == 2 ? "1" : "0");
      r[arm] = solve(m, quiet(1, true));
      ok[arm] = r[arm].status == Status::Optimal && std::abs(-r[arm].objective - d * top) <= 2e-6;
      right[arm] += ok[arm];
    }
    PresolveOptions o = substitution_only(true);
    o.exact_side_record = true;
    const PresolveStats st = presolve_stats(m, o);
    moved += st.exact_side_back > 0;
    if (!CHECK(ok[1] || !ok[0]) || !CHECK(ok[2])) {
      std::printf("  p %d b %d q %d s %d u %d top 2^%d d 2^%d: with the switch %s %.10g (and MILP_HOLDS_EXACT=1 %s), "
                  "exact %.10g (without: %s)\n", c.p, c.b, c.q, c.s, c.u, c.top, c.d, to_string(r[1].status),
                  -r[1].objective, to_string(r[2].status), d * top, ok[0] ? "right" : "lost");
    }
  }
  std::printf("  exact_side_record: of the review's 41, %d right with the switch (%d with MILP_HOLDS_EXACT=1 too), %d "
              "without; %d sides back in (the substitutions alone)\n", right[1], right[2], right[0], moved);
  CHECK(right[1] >= 39);
  CHECK(right[2] == 41);
  // Off: the record is not kept.
  const Lost41& c = kLost41[0];
  const PresolveStats st =
      presolve_stats(line_w(c.p, c.b, c.q, c.s, c.u, std::ldexp(1.0, c.d), std::ldexp(1.0, c.top)), substitution_only(true));
  CHECK(st.exact_side_cut == 0 && st.exact_side_back == 0 && st.exact_side_kept == 0);
}

TEST(subst_roundoff_exact_side_record_rounded_row) {
  // T-0926: a coefficient is kept at its exact value only between rows whose every rounding is recorded. Here
  // (unbounded_random_near_rays 8610114 #4487, without its empty column) x0 = -6 t, x1 = -t / 2 is a ray of cost -3 t.
  // sparsify takes x3 out of r0 by r2 (a factor of -585.14, rounded, without a record of the coefficients), and the
  // substitution of x0 from r2 leaves r0's x1, 0 in the exact rows, at 1.1e-16 beside the rounded one: kept as data, it
  // bounded x1 and the model was answered 0.
  ModelBuilder b;
  const Index x0 = b.add_col("x0", 4.5, -kInf, kInf), x1 = b.add_col("x1", -48.0, -kInf, 0.0),
              x2 = b.add_col("x2", 2.0, 0.0, 3.0), x3 = b.add_col("x3", 1.0, 0.0, 3.0), x4 = b.add_col("x4", 4.0, 0.0, 3.0);
  const Index r0 = b.add_row("r0", 0.0, 128.0), r1 = b.add_row("r1", -32.0, kInf), r2 = b.add_row("r2", 0.0, 0.0);
  b.add_coef(r0, x0, 224.0), b.add_coef(r0, x1, -2688.0), b.add_coef(r0, x2, -576.0), b.add_coef(r0, x3, -128.0);
  b.add_coef(r0, x4, -320.0);
  b.add_coef(r1, x0, 16.0), b.add_coef(r1, x1, -224.0), b.add_coef(r1, x3, -48.0);
  b.add_coef(r2, x0, -0.046875), b.add_coef(r2, x1, 0.5625), b.add_coef(r2, x2, 0.03125), b.add_coef(r2, x3, -0.21875);
  const Model m = b.build();
  for (const char* arm : {"0", "1"}) {
    milp_test::ScopedEnv env("MILP_EXACT_SIDE_RECORD", arm);
    const SolveResult r = solve(m, quiet(1, true));
    if (!CHECK(r.status == Status::Unbounded)) {
      std::printf("  MILP_EXACT_SIDE_RECORD=%s: %s %.10g for an unbounded model\n", arm, to_string(r.status), r.objective);
    }
  }
}

TEST(subst_roundoff_exact_side_record_decimals) {
  // T-0926's review: what an exact cancellation leaves of the input's decimals is not data. r1 is 0.3 times r0 in x, y
  // and z of the first model as written; the doubles leave -3.5e-18 y and 7.9e-17 z of it, exactly, and y without an
  // upper bound: kept, -3.5e-18 became the pivot that took y out, and the optimum 10 read 781.26 (OPTIMAL). E0101 was wrong
  // with fused steps only (arm64), x86-E0207 with unfused ones only, the other two with both.
  const struct { const char* name; double opt; const char* text; } cases[] = {
      {"E1583", 10.0, R"(minimize
 obj: 3 y + 4 z + 4 u + 1 v + 2 w
subject to
 r0: 1.1 x + 0.2 y + 3.4 z - 6 u = 46.2
 r1: 0.33 x + 1.02 z + 9 u + 6 v + 0.06 y = 13.86
 r2: 0.33 x + 0.06 y + 1.02 z + 3 v + 3 w = 28.86
bounds
 x free
 u <= 5
 v <= 5
 w <= 50
end
)"},
      {"E0101", 21.0, R"(minimize
 obj: 2 y + 5 z + 3 u + 3 v + 3 w
subject to
 r0: 1.1 x + 2 y + 3.8 z + 8 u = 85.8
 r1: 1.43 x + 4.94 z - 4 u + 2 v + 2.6 y = 121.54
 r2: 1.21 x + 2.2 y + 4.18 z + 6 v + 9 w = 142.38
bounds
 x free
 u <= 5
 v <= 5
 w <= 50
 y <= 9
end
)"},
      {"E1448", 10.0, R"(minimize
 obj: 1 y + 4 z + 4 u + 1 v + 5 w
subject to
 r0: 0.7 x + 2.9 y + 8.8 z - 3 u = 209.5
 r1: 2.31 x + 29.04 z - 1 u + 4 v + 9.57 y = 691.35
 r2: 0.63 x + 2.61 y + 7.92 z + 6 v + 7 w = 202.55
bounds
 x free
 u <= 5
 v <= 5
 w <= 50
 y <= 9
end
)"},
      {"x86-E0207", 30.0, R"(minimize
 obj: 4 y + 2 z + 1 u + 5 v + 1 w
subject to
 r0: 2.6 x + 2.3 y + 7.5 z - 7 u = 25.3
 r1: 8.58 x + 24.75 z + 2 u + 8 v + 7.59 y = 248.99
 r2: 1.82 x + 1.61 y + 5.25 z + 6 v + 8 w <= 80.21
bounds
 x free
 u <= 5
 v <= 5
 w <= 50
end
)"}};
  for (const auto& c : cases) {
    const Model m = read_lp_string(c.text);
    for (const char* arm : {"0", "1"}) {
      milp_test::ScopedEnv env("MILP_EXACT_SIDE_RECORD", arm);
      const SolveResult r = solve(m, quiet(1, true));
      if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - c.opt) <= 1e-6 * c.opt)) {
        std::printf("  %s, MILP_EXACT_SIDE_RECORD=%s: %s %.10g, exact %.10g\n", c.name, arm, to_string(r.status),
                    r.objective, c.opt);
      }
    }
  }
}

TEST(subst_roundoff_exact_side_record_decimal_rows) {
  // The same at random (the review's gen4.py): three rows of decimals, the second and third multiples of the first in x, y
  // and z, x free, y and z mostly without an upper bound, feasible by a planted point. The rule that kept the decimals'
  // rounding answered about 1 in 1,000 of them wrong. The switch changes no answer here.
  std::mt19937 rng(31926);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  constexpr int kModels = 4000;
  const int k1[] = {3, 7, 11, 13, 17, 33}, k2[] = {3, 7, 9, 11, 19};
  int differ = 0, optimal = 0;
  for (int it = 0; it < kModels; ++it) {
    // Every number is an integer over 100, so the quotient is the double nearest the decimal.
    enum { kX, kY, kZ, kU, kV, kW, kCols };
    long long a[3][kCols] = {};
    const int x = draw(1, 30), y = draw(1, 30), z = draw(1, 99);
    const int f1 = k1[draw(0, 5)], f2 = k2[draw(0, 4)];
    a[0][kX] = 10 * x, a[0][kY] = 10 * y, a[0][kZ] = 10 * z, a[0][kU] = 100 * draw(-9, 9);
    a[1][kX] = x * f1, a[1][kZ] = z * f1, a[1][kU] = 100 * draw(-9, 9), a[1][kV] = 100 * draw(1, 9);
    a[1][kY] = draw(0, 1) != 0 ? y * f1 : 10 * draw(1, 9);
    a[2][kX] = x * f2, a[2][kY] = y * f2, a[2][kZ] = z * f2, a[2][kV] = 100 * draw(-9, 9), a[2][kW] = 100 * draw(1, 9);
    const long long point[kCols] = {draw(-20, 20), draw(0, 9), draw(0, 50), draw(0, 5), draw(0, 5), draw(0, 5)};
    const bool y_bound = draw(0, 1) != 0, last_equation = draw(0, 1) != 0;
    ModelBuilder b;
    Index col[kCols] = {};
    for (const int c : {kY, kZ, kU, kV, kW, kX}) {  // in the order of the objective, as the LP file has them
      const double up = c == kU || c == kV ? 5.0 : c == kW ? 50.0 : c == kY && y_bound ? 9.0 : kInf;
      col[c] = b.add_col(std::string(1, "xyzuvw"[c]), c == kX ? 0.0 : draw(1, 5), c == kX ? -kInf : 0.0, up);
    }
    for (int i = 0; i < 3; ++i) {
      long long side = 0;
      for (int c = 0; c < kCols; ++c) side += a[i][c] * point[c];
      const double rhs = static_cast<double>(side) / 100.0;
      const Index r = b.add_row("r" + std::to_string(i), i == 2 && !last_equation ? -kInf : rhs, rhs);
      for (int c = 0; c < kCols; ++c) {
        if (a[i][c] != 0) b.add_coef(r, col[c], static_cast<double>(a[i][c]) / 100.0);
      }
    }
    const Model m = b.build();
    SolveResult r[2];
    for (const int arm : {0, 1}) {
      milp_test::ScopedEnv env("MILP_EXACT_SIDE_RECORD", arm != 0 ? "1" : "0");
      r[arm] = solve(m, quiet(1, true));
    }
    optimal += r[0].status == Status::Optimal;
    const bool same = r[0].status == r[1].status &&
                      (r[0].status != Status::Optimal ||
                       std::abs(r[0].objective - r[1].objective) <= 2e-6 * std::max(1.0, std::abs(r[0].objective)));
    differ += !same;
    if (!same && differ <= 5) {
      std::printf("  decimal rows #%d: %s %.10g without the switch, %s %.10g with it\n", it, to_string(r[0].status),
                  r[0].objective, to_string(r[1].status), r[1].objective);
    }
  }
  std::printf("  exact_side_record: %d models of decimal rows, %d optimal, %d answered otherwise with the switch\n", kModels,
              optimal, differ);
  CHECK(differ == 0);
  CHECK(optimal >= kModels * 9 / 10);
}

TEST(subst_roundoff_exact_postsolve) {
  // T-0867: the substituted columns computed from their equations' stored coefficients, rounded, can miss the
  // original rows at the optimum by more than 1e-6 (x = -2^28 off by 2.4e-7, times u); from the exact ones they do
  // not. Presolve alone on the review's 41, the original optimum crushed and postsolved both ways.
  int exact_better = 0, steps = 0;
  double worst_rounded = 0.0, worst_exact = 0.0;
  for (const Lost41& c : kLost41) {
    const double top = std::ldexp(1.0, c.top), d = std::ldexp(1.0, c.d);
    const Model m = line_w(c.p, c.b, c.q, c.s, c.u, d, top);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    const std::vector<double> opt = {-2.0 * top, -0.375 * top, top, d * top};
    REQUIRE(m.violation(opt).max() <= 1e-9);
    Presolver pre;
    pre.run(p, substitution_only(true), kQuiet);
    if (!pre.has_exact_steps()) continue;
    ++steps;
    const std::vector<double> xr = pre.crush(opt);
    const double rounded = m.violation(pre.postsolve(xr)).max();
    const double exact = m.violation(pre.postsolve(xr, true)).max();
    worst_rounded = std::max(worst_rounded, rounded);
    worst_exact = std::max(worst_exact, exact);
    exact_better += rounded > 1e-6 && exact <= 1e-6;
    CHECK(exact <= 1e-6);
  }
  std::printf("  subst_roundoff: %d of the 41 with exact steps, the optimum postsolved misses by %.3g rounded, %.3g "
              "exact; %d cured\n", steps, worst_rounded, worst_exact, exact_better);
  CHECK(steps > 0);
  // Off: no records, postsolve(x, true) is postsolve(x).
  const Lost41& c = kLost41[0];
  const Model m = line_w(c.p, c.b, c.q, c.s, c.u, std::ldexp(1.0, c.d), std::ldexp(1.0, c.top));
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, substitution_only(false), kQuiet);
  CHECK(!pre.has_exact_steps());
}

TEST(subst_roundoff_exact_postsolve_merged_items) {
  // MILP_MERGE_ITEMS (T-0962) merges interchangeable items on the presolved problem and presolves that once more: the
  // exact postsolve of the test above goes through both presolves and is counted once. One of the 41 beside four items
  // of two binaries each, which the pass on the model as read does not take for interchangeable.
  const Lost41& c = kLost41[1];
  const double top = std::ldexp(1.0, c.top), d = std::ldexp(1.0, c.d);
  const Model m = line_w(c.p, c.b, c.q, c.s, c.u, d, top, 4);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  std::vector<double> opt = {-2.0 * top, -0.375 * top, top, d * top};
  const std::vector<double> items = {1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  opt.insert(opt.end(), items.begin(), items.end());
  REQUIRE(m.violation(opt).max() <= 1e-9);
  PresolveOptions o = substitution_only(true);
  o.merge_items = false;
  Presolver plain;
  plain.run(p, o, kQuiet);
  o.merge_items = true;
  Presolver pre;
  pre.run(p, o, kQuiet);
  CHECK_EQ(pre.stats().merged_items, 4);
  CHECK_EQ(pre.reduced().num_cols(), plain.reduced().num_cols() - 6);
  REQUIRE(plain.has_exact_steps() && pre.has_exact_steps());
  const std::vector<double> xr = pre.crush(opt);
  const long long count = Presolver::subst_roundoff_total();
  const std::vector<double> x = pre.postsolve(xr, true);
  CHECK_EQ(Presolver::subst_roundoff_total() - count, 1);
  CHECK(m.violation(x).max() <= 1e-6);
  const std::vector<double> y = plain.postsolve(plain.crush(opt), true);
  for (size_t j = 0; j < 4; ++j) CHECK_EQ(x[j], y[j]);
  for (size_t j = 0; j < 2; ++j) {  // which item takes which column is split()'s choice; the sums are the point's
    CHECK_EQ(x[4 + j] + x[7 + j] + x[10 + j] + x[13 + j], 1.0);
  }
}

TEST(subst_roundoff_answer_repair) {
  // subst2:1 #1106 and #1503 (tools/adversary; T-0867): the wide columns of the answer meet their rows at one double and
  // miss them by more than 1e-6 at the next. MILP_ANSWER_REPAIR=1 moves the point where MILP_SINGLETON_OUT moved a
  // bound. The switch leaves another coefficient, so no such bound here, and both ended NUMERIC until the repair read
  // this switch's counts too (on x86-64, where the steps round otherwise, #1503 only).
  ModelBuilder b1106, b1503;
  {
    ModelBuilder& b = b1106;
    b.add_col("w", -1.0, 0.0, 1e6), b.add_col("z", -1.0, 0.0, 0x1p29);
    b.add_col("x", 0.0, -kInf, kInf), b.add_col("y", 0.0, -kInf, kInf);
    b.add_row("e1", -12.0, -12.0), b.add_row("e2", 1.0, 1.0), b.add_row("r", -kInf, -69.0);
    b.add_coef(0, 2, 78.0), b.add_coef(0, 3, 72.0), b.add_coef(0, 1, 183.0);
    b.add_coef(1, 2, 43.0), b.add_coef(1, 3, 40.0), b.add_coef(1, 1, 101.0);
    b.add_coef(2, 2, 3.0), b.add_coef(2, 1, 6.0), b.add_coef(2, 0, 1.0);
  }
  {
    ModelBuilder& b = b1503;
    b.add_col("x", 0.0, -kInf, kInf), b.add_col("i", -1.0, 0.0, 1.0, VarType::Integer);
    b.add_col("z", -1.0, 0.0, 0x1p27), b.add_col("y", 0.0, -kInf, kInf);
    b.add_col("j", -5.0, 0.0, 1.0, VarType::Integer);
    b.add_row("r", -kInf, 1305.0), b.add_row("e1", 12.0, 12.0), b.add_row("e2", -0.875, -0.875);
    b.add_coef(0, 3, 9.0), b.add_coef(0, 2, 18.00000000000091), b.add_coef(0, 4, 2.0), b.add_coef(0, 1, 2.0);
    b.add_coef(1, 3, 12.0), b.add_coef(1, 0, 432.0), b.add_coef(1, 2, 186.0);
    b.add_coef(2, 3, 1.125), b.add_coef(2, 0, 41.0), b.add_coef(2, 2, 17.625);
  }
  // #1503: 0 with the rows met exactly, near -2^27 within their tolerance; an answer that meets them within it is right.
  const struct { const char* name; Model m; double opt; } cases[] = {{"1106", b1106.build(), -0x1p29},
                                                                     {"1503", b1503.build(), 0.0}};
  long long taken = 0;
  for (const auto& c : cases) {
    milp_test::ScopedEnv env("MILP_SUBST_ROUNDOFF", "0");
    CHECK_EQ(solve(c.m, quiet(1, true)).stats.presolve.subst_roundoff, 0);
    env.set("MILP_SUBST_ROUNDOFF", "1");
    const long long before = answer_repair_counts().taken;
    const SolveResult r = solve(c.m, quiet(1, true));
    const long long moved = answer_repair_counts().taken - before;
    CHECK(moved == 0 || (r.stats.presolve.subst_roundoff > 0 && r.stats.presolve.singleton_out == 0));
    taken += moved;
    if (!CHECK(r.status == Status::Optimal && r.has_solution && r.objective <= c.opt + 1e-6 * std::abs(c.opt) &&
               check_answer_exact(c.m, r.x).rows_missed == 0)) {
      std::printf("  %s: %s %.17g, exact %.17g\n", c.name, to_string(r.status), r.objective, c.opt);
    }
  }
  std::printf("  subst_roundoff: %lld of the 2 points moved onto their rows\n", taken);
  CHECK(taken > 0);
}
