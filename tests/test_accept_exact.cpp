// MILP_ACCEPT_EXACT (T-0547, after T-0544; off by default): the incumbent acceptance measures a row's miss error-free
// (MipProblem::max_violation_exact) instead of allowing max(1e-6, 2 (nnz + 1) eps sum |a x|) for the computed
// activity's rounding (MILP_INT_SLACK's allowance, MipProblem::max_violation_resolved). =1 allows the exact miss
// 1e-6 + 4 ulp of the row's largest term, =3 1e-6 alone.
// t0547_near_parallel2101.mps (scaled near_parallel 5300003 #2101, the model as the solve without presolve sees it):
// main takes a point whose integers, rounded, miss r2 by 2.82e-5 (its allowance 1.16e-4): OPTIMAL 244.6993965, 5.0
// below the optimum 249.700225087 (in rational arithmetic on the doubles read), WRONG by the band (planner,
// 2026-12-12). =1 takes it too (4 ulp of r2's largest term is 3.15e-5); =3 refuses it and ends NUMERIC with the
// optimum as its incumbent. Since T-0675 the answer check ends main's answer NUMERIC too (MILP_ANSWER_EXACT_ROUND: the
// returned point with its integers rounded); MILP_ANSWER_EXACT_ROUND=0 shows the search's own OPTIMAL.

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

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
