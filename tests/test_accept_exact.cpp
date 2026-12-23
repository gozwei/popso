// MILP_ACCEPT_EXACT (T-0547, after T-0544; off by default): the incumbent acceptance measures a row's miss error-free
// (MipProblem::max_violation_exact) instead of allowing max(1e-6, 2 (nnz + 1) eps sum |a x|) for the computed
// activity's rounding (MILP_INT_SLACK's allowance, MipProblem::max_violation_resolved). =1 allows the exact miss
// 1e-6 + 4 ulp of the row's largest term, =3 1e-6 alone, =4 (T-0892) judges the point on its rounded integers and
// allows its continuous terms' rounding only (MipProblem::max_row_miss).
// t0547_near_parallel2101.mps (scaled near_parallel 5300003 #2101, the model as the solve without presolve sees it):
// main takes a point whose integers, rounded, miss r2 by 2.82e-5 (its allowance 1.16e-4): OPTIMAL 244.6993965, 5.0
// below the optimum 249.700225087 (in rational arithmetic on the doubles read), WRONG by the band (planner,
// 2026-12-12). =1 takes it too (4 ulp of r2's largest term is 3.15e-5); =3 refuses it and ends NUMERIC with the
// optimum as its incumbent. Since T-0675 the answer check ends main's answer NUMERIC too (MILP_ANSWER_EXACT_ROUND: the
// returned point with its integers rounded); MILP_ANSWER_EXACT_ROUND=0 shows the search's own OPTIMAL.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

#include "col_scale.hpp"
#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// MILP_ACCEPT_EXACT for one scope (read when a search starts), then unset.
struct AcceptExact {
  explicit AcceptExact(const char* v) { set_env("MILP_ACCEPT_EXACT", v); }
  ~AcceptExact() { set_env("MILP_ACCEPT_EXACT", nullptr); }
};

// The model of an LP text, and its columns' indices by name.
MipProblem build(const char* lp, std::initializer_list<const char*> names, std::vector<Index>& cols) {
  const Model m = read_lp_string(lp);
  MipProblem p;
  const bool ok = MipProblem::from_model(m, &p);
  REQUIRE(ok);
  cols.clear();
  for (const char* n : names) {
    Index j = 0;
    while (j < m.num_cols() && m.col_names[static_cast<size_t>(j)] != n) ++j;
    REQUIRE(j < m.num_cols());
    cols.push_back(j);
  }
  return p;
}

long long refused(const AcceptExactCounts& c) { return c.refused[0] + c.refused[1] + c.refused[2]; }
long long taken(const AcceptExactCounts& c) { return c.taken[0] + c.taken[1] + c.taken[2]; }

constexpr double kOptimum2101 = 249.700225087;  // the exact optimum
constexpr double kMain2101 = 244.6993965;        // main's answer (WRONG by the band)

}  // namespace

// The measure itself. r1: 2^33 x + y <= 2^33 (x integer at 1): the point y = 3e-6 misses by y, exactly; the computed
// activity rounds to 2 ulp of 2^33 (3.81e-6 past the side), within the allowance 6 eps 2^33 = 1.14e-5, and within
// 1e-6 + 4 ulp (7.63e-6), not within 1e-6. r2: the same on the >= side, missed by 2e-6. r3: y3 + 1e16 a - 1e16 b <= 0
// summed in that order (y3 is the first column): the computed activity is 0 (y3 lost in 1e16), the exact miss y3.
TEST(accept_exact_row_miss) {
  std::vector<Index> c;
  const MipProblem p = build(
      "Minimize\n obj: y + w\nSubject To\n r1: 8589934592 x + y <= 8589934592\n"
      " r2: 8589934592 z - w >= 8589934592\nBounds\n 0 <= x <= 1\n 0 <= z <= 1\nGeneral\n x z\nEnd\n",
      {"x", "y", "z", "w"}, c);
  REQUIRE(p.num_cols() == 4);
  const size_t jx = static_cast<size_t>(c[0]), jy = static_cast<size_t>(c[1]), jz = static_cast<size_t>(c[2]),
               jw = static_cast<size_t>(c[3]);
  std::vector<double> x(4, 0.0);
  x[jx] = 1.0, x[jz] = 1.0, x[jy] = 3e-6;
  // The computed miss is past 1e-6; the rounding allowance takes it.
  CHECK(p.max_violation(x) > 1e-6);
  CHECK(p.max_violation_resolved(x, 2.0, 1e-6) <= 1e-6);
  CHECK(p.max_violation_exact(x, 4.0) <= 1e-6);
  CHECK_NEAR(p.max_violation_exact(x, 0.0), 3e-6, 1e-18);
  x[jy] = 0.0, x[jw] = 2e-6;
  CHECK(p.max_violation_resolved(x, 2.0, 1e-6) <= 1e-6);
  CHECK_NEAR(p.max_violation_exact(x, 0.0), 2e-6, 1e-18);
  x[jw] = 0.0;
  CHECK(p.max_violation_exact(x, 0.0) == 0.0);
  // A bound's miss counts as in max_violation (w below 0; r2 holds).
  x[jw] = -1e-3;
  CHECK_NEAR(p.max_violation_exact(x, 0.0), 1e-3, 1e-15);

  const MipProblem q = build(
      "Minimize\n obj: y3\nSubject To\n r3: y3 + 10000000000000000 a - 10000000000000000 b <= 0\n"
      "Bounds\n 0 <= a <= 1\n 0 <= b <= 1\nGeneral\n a b\nEnd\n",
      {"y3", "a", "b"}, c);
  REQUIRE(q.num_cols() == 3 && c[0] == 0 && c[1] == 1 && c[2] == 2);
  const std::vector<double> y = {2e-6, 1.0, 1.0};  // y3, a, b
  CHECK(q.max_violation(y) == 0.0);                // y3 + 1e16 rounds to 1e16
  CHECK_NEAR(q.max_violation_exact(y, 0.0), 2e-6, 1e-18);
  CHECK(q.max_violation_exact(y, 4.0) <= 1e-6);  // 4 ulp of 1e16 is 8
}

// MILP_ACCEPT_EXACT=4's measure (T-0892): the miss of the rounded integers, error-free, and the rounding allowance of the
// continuous terms alone. r: 2^33 x + y + 2^33 z <= 2^34, x integer, z continuous.
TEST(accept_exact_rounded_row_miss) {
  std::vector<Index> c;
  const MipProblem p = build(
      "Minimize\n obj: y + w\nSubject To\n r: 8589934592 x + y + 8589934592 z <= 17179869184\n"
      " s: 805306368 v - w <= 1610612735.9999988\nBounds\n 0 <= x <= 1\n 0 <= y <= 1\n 0 <= z <= 1\n 0 <= v <= 2\n"
      " 0 <= w <= 1\nGeneral\n x v\nEnd\n",
      {"x", "y", "z", "v", "w"}, c);
  REQUIRE(p.num_cols() == 5);
  const auto at = [&](size_t k) { return static_cast<size_t>(c[k]); };
  std::vector<double> x(5, 0.0), rows;
  // s, x0 = 2 up to an offset: the row takes the point as it is, and misses by 1.19e-6 at v = 2, where the rounding
  // allowance is 6 eps 1.6e9 = 2.1e-6 and 4 ulp are 9.5e-7.
  x[at(3)] = 1.9999999999999984;
  CHECK(p.max_violation(x) <= 1e-6);
  CHECK_NEAR(p.max_row_miss(x, 2.0, 1e-6, &rows), 1610612736.0 - 1610612735.9999988, 1e-18);
  REQUIRE(rows.size() == 2);
  CHECK(rows[0] == 0.0 && rows[1] > 1e-6);
  x[at(3)] = 2.0;
  CHECK(p.max_violation_resolved(x, 2.0, 1e-6) <= 1e-6);
  CHECK(p.max_violation_exact(x, 4.0) <= 1e-6);
  CHECK(p.max_row_miss(x, 2.0, 1e-6) > 1e-6);
  x[at(4)] = 5e-7;  // w pays for a part of it
  CHECK(p.max_row_miss(x, 2.0, 1e-6) <= 1e-6);
  // r with z = 0 misses by y - 2^33 (not at all); with x = z = 1 by y, of which z's term allows 2 (2 + 1) eps 2^33 =
  // 1.144e-5 in place of 1e-6; x's term, as large, allows nothing.
  x[at(3)] = 0.0, x[at(4)] = 0.0;
  x[at(0)] = 1.0, x[at(1)] = 5e-6;
  CHECK(p.max_row_miss(x, 2.0, 1e-6) == 0.0);
  x[at(2)] = 1.0;
  CHECK(p.max_row_miss(x, 2.0, 1e-6) <= 1e-6);
  x[at(1)] = 1.3e-5;
  CHECK_NEAR(p.max_row_miss(x, 2.0, 1e-6), 1.3e-5 - (6.0 * 2.220446049250313e-16 * 8589934592.0 - 1e-6), 1e-15);
  CHECK(p.max_violation_resolved(x, 2.0, 1e-6) <= 1e-6);  // 8 eps 2^34 = 3.05e-5
}

// T-0892: tools/adversary's intabs 8761 #27, exact optimum -7. Row R1 is 805306368 X0 <= 1610612735.9999988: X0 = 2 misses
// it by 1.19e-6, and the LP's X0 = 1.9999999999999984 does not. The search took that point (OPTIMAL -12). With
// MILP_ACCEPT_EXACT=4 it is judged at X0 = 2, refused and branched on, and the leaf X0 = 2 is infeasible.
TEST(accept_exact_rounded_intabs27) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0892_intabs27.mps");
  for (const bool on : {false, true}) {
    const milp_test::ScopedEnv env("MILP_ACCEPT_EXACT", on ? "4" : "0");
    for (const bool presolve : {true, false}) {
      for (const bool deterministic : {true, false}) {
        SolverParams p;
        p.presolve = presolve;
        p.verbosity = 0;
        p.threads = 1;
        p.deterministic = deterministic;
        p.time_limit = 20.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        const AcceptExactCounts c0 = accept_exact_counts();
        const SolveResult r = solve(m, p);
        const AcceptExactCounts c1 = accept_exact_counts();
        if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - (on ? -7.0 : -12.0)) <= 1e-9) ||
            !CHECK(on == (refused(c1) > refused(c0)))) {
          std::printf("  MILP_ACCEPT_EXACT=%d, presolve %d, deterministic %d: %s %.10g, %lld refused\n", on ? 4 : 0, presolve,
                      deterministic, to_string(r.status), r.objective, refused(c1) - refused(c0));
        }
      }
    }
  }
}

// T-0892: intabs 1 #1203, exact optimum -2 (T-0771's flip). R2 is 4294967296 X0 - 0.5 X1 <= 4294967295.187498: X0 = 1
// misses it by 1.9e-6 at X1 = 1.625. With MILP_LP_COL_SCALE=2 the LP's X0 is 1 - 4e-16 (OPTIMAL -15 without the switch).
TEST(accept_exact_rounded_intabs1203) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0892_intabs1203.mps");
  const milp_test::ScopedEnv env("MILP_ACCEPT_EXACT", "4");
  for (const int scale : {0, 2}) {
    const milp_test::ColScale col_scale(scale);
    for (const bool presolve : {true, false}) {
      SolverParams p;
      p.presolve = presolve;
      p.verbosity = 0;
      p.threads = 1;
      p.deterministic = true;
      p.time_limit = 20.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, p);
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective + 2.0) <= 1e-9)) {
        std::printf("  MILP_LP_COL_SCALE=%d, presolve %d: %s %.10g\n", scale, presolve, to_string(r.status), r.objective);
      }
    }
  }
}

// T-0892: iint 8921 #499, solved by presolve alone. The postsolved point has the continuous X1 at 768 + 6.6e-12 and misses
// R2 (9328447.25 X1 + .. <= 7164247488.000016) by 5.7e-6. postsolve_result repairs it without the switch; =4 first kept
// it, by the allowance the search gives a row's continuous terms. The returned point holds the model within 1e-6 and 4 ulp
// of a row's largest term (3.8e-6 in R2).
TEST(accept_exact_rounded_postsolved_point) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0892_iint499.mps");
  MipProblem orig;
  REQUIRE(MipProblem::from_model(m, &orig));
  for (const char* accept : {"0", "4"}) {
    const milp_test::ScopedEnv env("MILP_ACCEPT_EXACT", accept);
    SolverParams p;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 20.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, p);
    REQUIRE(r.status == Status::Optimal && r.has_solution);
    const double miss = orig.max_violation_exact(r.x, 4.0);
    if (!CHECK(miss <= 1e-6)) std::printf("  MILP_ACCEPT_EXACT=%s: %.10g, missed by %.3g\n", accept, r.objective, miss);
  }
}

// #2101 without presolve, deterministic at 1 and 2 threads, the search's own ending (MILP_ANSWER_EXACT_ROUND=0; at 1
// thread also with it, =0 and =1 then NUMERIC): =0 and =1 take the point (main's answer); =3 refuses it
// and gives no answer below the optimum (NUMERIC, its incumbent the optimum; or OPTIMAL at the optimum). The counts
// move only with the switch on.
TEST(accept_exact_near_parallel2101) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0547_near_parallel2101.mps");
  for (const int threads : {1, 2}) {
    for (const char* v : {"0", "1", "3"}) {
      const AcceptExact env(v);
      SolverParams p;
      p.presolve = false;
      p.verbosity = 0;
      p.threads = threads;
      p.deterministic = true;
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const AcceptExactCounts c0 = accept_exact_counts();
      SolveResult r;
      {
        const milp_test::ScopedEnv once("MILP_ANSWER_EXACT_ROUND", "0");
        r = solve(m, p);
      }
      const AcceptExactCounts c1 = accept_exact_counts();
      std::printf("  MILP_ACCEPT_EXACT=%s, %d threads (det): %s, objective %.10g, %lld nodes; refused %lld (x_in %lld, "
                  "rounded %lld, repair %lld), taken %lld\n",
                  v, threads, to_string(r.status), r.objective, static_cast<long long>(r.stats.nodes),
                  refused(c1) - refused(c0), c1.refused[0] - c0.refused[0], c1.refused[1] - c0.refused[1],
                  c1.refused[2] - c0.refused[2], taken(c1) - taken(c0));
      if (v[0] == '3') {
        CHECK(refused(c1) > refused(c0));
        CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
        CHECK(r.has_solution);
        CHECK(!(r.objective < kOptimum2101 - 1e-6 * kOptimum2101));
        if (r.status == Status::Optimal) CHECK_NEAR(r.objective, kOptimum2101, 1e-6 * kOptimum2101);
      } else {
        if (v[0] == '0') CHECK(refused(c1) == refused(c0) && taken(c1) == taken(c0));
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, kMain2101, 1e-6);
        if (threads == 1) {
          const milp_test::ScopedEnv twice("MILP_ANSWER_EXACT_ROUND", nullptr);
          const SolveResult s = solve(m, p);
          CHECK(s.status == Status::NumericalError);
          CHECK(s.objective == r.objective && s.x == r.x);
        }
      }
    }
  }
}

// MILP_ACCEPT_EXACT_FIXED (T-0855, off): solve_fixed_reduced judges a leaf by the measure that accepts points. x = 1 misses
// r by y's lower bound, exactly; the rounding allowance is 6 eps 2^33 = 1.14e-5, 1e-6 + 4 ulp are 8.63e-6. Where the
// measure refuses x = 1 (3e-6 at =3, 1e-5 at =1 and =3) the leaf is infeasible and x = 0 proven; without the switch it
// had neither a point nor a verdict: NUMERIC, its incumbent x = 0. Where the measure takes x = 1 (3e-6 at =1) the switch
// does not cut it off. The switch alone does nothing.
TEST(accept_exact_fixed_leaf_verdict) {
  struct Case {
    const char *y, *accept, *fixed;
    Status status;
    double objective;
  };
  const Case cases[] = {
      {"0.000003", "0", "1", Status::Optimal, -1.0}, {"0.000003", "1", "0", Status::Optimal, -1.0},
      {"0.000003", "1", "1", Status::Optimal, -1.0}, {"0.000003", "3", "0", Status::NumericalError, 0.0},
      {"0.000003", "3", "1", Status::Optimal, 0.0},  {"0.00001", "0", "1", Status::Optimal, -1.0},
      {"0.00001", "1", "0", Status::NumericalError, 0.0}, {"0.00001", "1", "1", Status::Optimal, 0.0},
      {"0.00001", "3", "1", Status::Optimal, 0.0},  {"0.000003", "4", "1", Status::Optimal, 0.0}};
  for (const Case& c : cases) {
    const Model m = read_lp_string(std::string("Minimize\n obj: - x\nSubject To\n r: 8589934592 x + y <= 8589934592\n"
                                               "Bounds\n 0 <= x <= 1\n ") +
                                   c.y + " <= y <= 1\nGeneral\n x\nEnd\n");
    for (const bool presolve : {false, true}) {
      const milp_test::ScopedEnv accept("MILP_ACCEPT_EXACT", c.accept), fixed("MILP_ACCEPT_EXACT_FIXED", c.fixed);
      SolverParams p;
      p.presolve = presolve;
      p.verbosity = 0;
      p.threads = 1;
      p.deterministic = true;
      p.time_limit = 20.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const long long v0 = accept_exact_counts().verdicts;
      const SolveResult r = solve(m, p);
      const long long verdicts = accept_exact_counts().verdicts - v0;
      const bool cured = c.fixed[0] == '1' && c.accept[0] != '0' && c.objective == 0.0;
      if (!CHECK(r.status == c.status && r.has_solution && std::abs(r.objective - c.objective) <= 1e-9) ||
          !CHECK(cured ? verdicts > 0 : verdicts == 0)) {
        std::printf("  y >= %s, MILP_ACCEPT_EXACT=%s, _FIXED=%s, presolve %d: %s %.10g, %lld verdicts\n", c.y, c.accept,
                    c.fixed, presolve, to_string(r.status), r.objective, verdicts);
      }
    }
  }
}

// T-0855: scaled divisor 8220002 #591, OPTIMAL -72.9999928 with and without presolve. The optimum is -69.9999952 (exact
// rows, and with 1e-6 alone allowed). Its leaf at u3 = 666666668 misses r5 by 2.40e-6 in exact arithmetic (terms 2e9:
// 1e-6 + 4 ulp are 1.95e-6, the rounding allowance 3.65e-6). MILP_ACCEPT_EXACT refuses the point, but alone it drops the
// leaf: NUMERIC, its incumbent the optimum. With MILP_ACCEPT_EXACT_FIXED the leaf is infeasible and the answer OPTIMAL,
// but for =1 without presolve: there the row link6 (y = a b's side) is still in the model, and a point that misses it by
// 9.8e-7 and r5 by 1.42e-6 is one that =1 allows, so the leaf is not infeasible by =1's measure and the end is NUMERIC.
TEST(accept_exact_fixed_divisor591) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0855_divisor591.mps");
  constexpr double kOptimum = -69.9999952, kTol = 1e-5;
  for (const char* accept : {"0", "1", "3"}) {
    for (const char* on : {"0", "1"}) {
      const milp_test::ScopedEnv env("MILP_ACCEPT_EXACT", accept), fixed("MILP_ACCEPT_EXACT_FIXED", on);
      for (const bool presolve : {true, false}) {
        for (const int threads : {1, 2}) {
          SolverParams p;
          p.presolve = presolve;
          p.verbosity = 0;
          p.threads = threads;
          p.deterministic = true;
          p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
          p.time_limit = 60.0;
          p.mem_limit_mb = milp_test::kTestMemLimitMb;
          const long long v0 = accept_exact_counts().verdicts;
          const SolveResult r = solve(m, p);
          const long long verdicts = accept_exact_counts().verdicts - v0;
          std::printf("  MILP_ACCEPT_EXACT=%s, _FIXED=%s, presolve %d, %d threads: %s %.10g, %lld nodes, %lld verdicts\n",
                      accept, on, presolve, threads, to_string(r.status), r.objective, static_cast<long long>(r.stats.nodes),
                      verdicts);
          if (accept[0] == '0') {  // the fault, the switch alone: no effect
            CHECK(verdicts == 0 && r.status == Status::Optimal && std::abs(r.objective + 72.9999928) <= kTol);
            continue;
          }
          CHECK(r.has_solution);
          CHECK_NEAR(r.objective, kOptimum, kTol);
          CHECK(on[0] == '1' ? verdicts > 0 : verdicts == 0);
          if (on[0] == '1' && (presolve || accept[0] == '3')) CHECK(r.status == Status::Optimal);
          else CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
        }
      }
    }
  }
}

// T-0855: scaled substitution 8550003 #6903 (no presolve), optimum 7.4999997. Node 2's fixed-integer LP fails and is
// re-solved over the continuous columns alone (solve_fixed_reduced). With MILP_ACCEPT_EXACT_FIXED that LP took row 1's
// side without the activity's rounding error, 1.7e-11 from the plain one, and failed too: the leaf was dropped and the
// answer NUMERIC where it is OPTIMAL without the switch. The switch now changes the verdicts only, not the LP.
// Scaled sparsify 8220003 #4504 (no presolve), optimum 18.1428571: the same at node 18, where the LP's sides still
// moved by 2.4e-10 with the switch, the plain activity having been taken as Dot2's high part; but clang contracts the
// plain act += a * v into fused multiply-adds on arm64, so the two differ there (on gcc, -ffp-contract=off, they agree
// and this model passed before as well).
TEST(accept_exact_fixed_reduced_lp_sides) {
  struct Case {
    const char* file;
    double optimum;
  };
  for (const Case& c : {Case{"t0855_substitution6903.mps", 7.4999997}, Case{"t0855_sparsify4504.mps", 18.1428571}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    milp_test::ScopedEnv budget;
    budget.set("MILP_FJ_FIRST_RELEASE", "1e5");
    budget.set("MILP_CDS_FIRST", "1e6");
    for (const char* accept : {"1", "3"}) {
      for (const char* on : {"0", "1"}) {
        const milp_test::ScopedEnv env("MILP_ACCEPT_EXACT", accept), fixed("MILP_ACCEPT_EXACT_FIXED", on);
        SolverParams p;
        p.presolve = false;
        p.verbosity = 0;
        p.threads = 1;
        p.deterministic = true;
        p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
        p.time_limit = 60.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, p);
        if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.optimum) <= 1e-6)) {
          std::printf("  %s, MILP_ACCEPT_EXACT=%s, _FIXED=%s: %s %.10g\n", c.file, accept, on, to_string(r.status),
                      r.objective);
        }
      }
    }
  }
}
