// MILP_UNBD_ORIG (T-0840): UNBOUNDED after presolve needs a ray of the model itself. Rows that are copies of each other but
// for the last bits are merged by presolve, and their difference may be all that bounds the model.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// min -x - y with x - y <= 1 and k x - k (1 + e) y >= -k, x, y >= 0: the rows add up to e y <= 2, so y <= 2 / e and the
// model is bounded for every e > 0. With e = 0 the ray is x = y. The integer z in [0, 3] makes it a MIP.
std::string copies(double e, double k, bool mip, bool infeasible = false) {
  char row[160];
  std::snprintf(row, sizeof row, " r2: %.17g x - %.17g y >= %.17g\n", k, k * (1.0 + e), -k);
  return std::string("Minimize\n obj: - x - y") + (mip ? " - z" : "") + "\nSubject To\n r1: x - y <= 1\n" + row +
         (mip ? " r3: 2 z + w <= 5\n r4: z - w >= 0\n" : "") + (infeasible ? " r5: u + v >= 3\n r6: u + v <= 2\n" : "") +
         "Bounds\n" + (mip ? " z <= 3\n w <= 3\nGenerals\n z\n" : "") + "End\n";
}

SolverParams quiet(int mode = 0) {  // 1 thread; 4 threads; 4 threads, deterministic
  SolverParams p;
  p.verbosity = 0;
  p.threads = mode == 0 ? 1 : 4;
  p.deterministic = mode == 2;
  p.time_limit = 20.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// With the defaults of the switches that the answer depends on, whatever the environment says.
struct Judge {
  explicit Judge(const char* value) : env("MILP_UNBD_ORIG", value) {
    env.set("MILP_NUMERIC_RESOLVE", nullptr);
    env.set("MILP_LP_RAY_CONE", nullptr);
    env.set("MILP_PRESOLVE_OFF", nullptr);
    DualSimplex::set_ray_verify(1);
  }
  Judge(const Judge&) = delete;
  Judge& operator=(const Judge&) = delete;
  ~Judge() { DualSimplex::set_ray_verify(-1); }
  milp_test::ScopedEnv env;
};

UnboundedOriginalCounts since(const UnboundedOriginalCounts& a) {
  const UnboundedOriginalCounts b = unbounded_original_counts();
  return {b.claims - a.claims, b.rays - a.rays, b.again - a.again, b.numeric - a.numeric, b.exact - a.exact};
}

}  // namespace

// Off the fault is there, which keeps the test of the cure honest; on (the default), a bounded model is never UNBOUNDED.
TEST(unbounded_original_near_copies) {
  for (const double e : {0x1p-52, 0x1p-50, 1e-13}) {
    for (const double k : {1.0, 3.0}) {
      for (const bool mip : {false, true}) {
        const Model m = read_lp_string(copies(e, k, mip));
        for (int mode = 0; mode < 3; ++mode) {
          {
            const Judge off("0");
            const UnboundedOriginalCounts c0 = unbounded_original_counts();
            const SolveResult s = solve(m, quiet(mode));
            if (e == 0x1p-52 && !CHECK(s.status == Status::Unbounded))
              std::printf("  off, k %g, mip %d, mode %d: %s\n", k, mip, mode, to_string(s.status));
            CHECK(since(c0).claims == 0);
          }
          const Judge on(nullptr);
          const UnboundedOriginalCounts c0 = unbounded_original_counts();
          const SolveResult s = solve(m, quiet(mode));
          const UnboundedOriginalCounts c = since(c0);
          if (!CHECK(s.status != Status::Unbounded && s.status != Status::InfeasibleOrUnbounded && s.status != Status::Infeasible))
            std::printf("  on, e %g, k %g, mip %d, mode %d: %s\n", e, k, mip, mode, to_string(s.status));
          CHECK(c.rays == 0 && c.again == 0);
          if (e == 0x1p-52) CHECK(c.claims == 1);
          if (s.has_solution) CHECK(m.violation(s.x).max() <= 1e-6 && std::isfinite(s.objective));
        }
      }
    }
  }
}

// The rows exact copies: the model has the ray x = y, and the answer stands.
TEST(unbounded_original_keeps_a_ray) {
  const Judge on("1");
  for (const double k : {1.0, 3.0}) {
    for (const bool mip : {false, true}) {
      const Model m = read_lp_string(copies(0.0, k, mip));
      for (int mode = 0; mode < 3; ++mode) {
        const UnboundedOriginalCounts c0 = unbounded_original_counts();
        const SolveResult s = solve(m, quiet(mode));
        const UnboundedOriginalCounts c = since(c0);
        if (!CHECK(s.status == Status::Unbounded)) std::printf("  k %g, mip %d, mode %d: %s\n", k, mip, mode, to_string(s.status));
        CHECK(s.has_solution && m.violation(s.x).max() <= 1e-6);
        CHECK(c.claims == c.rays && c.again == 0 && c.numeric == 0);
      }
    }
  }
}

// Near copies and a true ray all the same (the adversary's copy family, the truth in rationals): the LP over the cone did not
// find it, and the solve without presolve ends NUMERIC. Exact arithmetic does (T-0850).
TEST(unbounded_original_keeps_rays_of_near_copies) {
  for (const char* f : {"t0850_ray1026.mps", "t0850_ray1843.mps", "t0850_ray2426.mps", "t0850_ray1818.mps", "t0850_ray2033.mps",
                        "t0850_ray7107.mps"}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + f);
    const Judge on("1");
    for (int mode = 0; mode < 3; ++mode) {
      const UnboundedOriginalCounts c0 = unbounded_original_counts();
      const SolveResult s = solve(m, quiet(mode));
      const UnboundedOriginalCounts c = since(c0);
      if (!CHECK(s.status == Status::Unbounded)) std::printf("  %s, mode %d: %s\n", f, mode, to_string(s.status));
      CHECK(c.claims == c.rays && c.exact == c.claims);
    }
  }
}

// Two rows 2e-31 apart (test_exact_cone.cpp): the search's own proof of a ray takes them for copies, without presolve too.
// The cone has none, exactly, so the second UNBOUNDED is not taken either.
TEST(unbounded_original_refuses_the_second_claim) {
  const Model m = read_lp_string(
      "Minimize\n obj: - x - y\nSubject To\n r1: 4503599639716173 x - 4503600615024817 y <= 4503599639716173\n"
      " r2: 1260343464430139 x - 1260343737372668 y >= -1260343464430139\nEnd\n");
  for (int mode = 0; mode < 3; ++mode) {
    const Judge on("1");
    const UnboundedOriginalCounts c0 = unbounded_original_counts();
    const SolveResult s = solve(m, quiet(mode));
    const UnboundedOriginalCounts c = since(c0);
    if (!CHECK(s.status == Status::NumericalError)) std::printf("  mode %d: %s\n", mode, to_string(s.status));
    CHECK(c.claims == 1 && c.rays == 0 && c.again == 1 && c.numeric == 1 && c.exact == 1);
  }
}

// No point at all: the judge has nothing to say about it, and the answer is never UNBOUNDED.
TEST(unbounded_original_infeasible_model) {
  for (const char* value : {"0", "1"}) {
    const Judge judge(value);
    for (const double e : {0.0, 0x1p-52}) {
      const SolveResult s = solve(read_lp_string(copies(e, 3.0, true, true)), quiet());
      if (!CHECK(s.status == Status::Infeasible)) std::printf("  %s, e %g: %s\n", value, e, to_string(s.status));
    }
  }
}

// MILP_SUBST_COPY (T-0840): copy:3:526 of the adversary. e2 is half of e1 with every number rounded: the two together say
// x3 = 6.7 x1 (x2 = 0), the optimum is -0.0697. Substituting x0 out of e1 into e2 left -5.0e-16 x3 = 0
// (the x1 term dropped as round-off), and the answer was 0. With MILP_SUBST_ROUNDOFF (the default since T-0867) the x1
// term stays, at its exact value, and the answer is right without MILP_SUBST_COPY too.
TEST(subst_copy_half_copy_of_an_equation) {
  const Model m = read_lp_string(
      "Minimize\n obj: 0 x0 + 0 x1 + 2 x2 - 3 x3\nSubject To\n"  // the columns in this order: x0 is the pivot
      " r0: 0.36999999999999966 x3 - 0.05 x1 - 0.6809999999999999 x2 - 0.6999999999999993 x0 <= 1000\n"
      " e1: - 7.2 x1 + 0.5088 x3 + 0.08499 x0 - 0.068 x2 = 0\n"
      " e2: - 3.6 x1 + 0.25439999999999974 x3 + 0.04249500000000004 x0 - 0.034 x2 = 0\n"
      " r3: 3.7 x3 - 0.5 x1 - 6.81 x2 - 7 x0 >= -1\nEnd\n");
  for (int mode = 0; mode < 3; ++mode) {
    Judge env(nullptr);
    env.env.set("MILP_SUBST_COPY", nullptr);
    env.env.set("MILP_SUBST_EXACT", nullptr);
    env.env.set("MILP_SUBST_ROUNDOFF", "0");
    const long long before = Presolver::subst_copy_total();
    const SolveResult off = solve(m, quiet(mode));
    CHECK(off.status == Status::Optimal && off.objective > -0.06);  // the fault
    CHECK(Presolver::subst_copy_total() == before);
    env.env.set("MILP_SUBST_ROUNDOFF", nullptr);
    const SolveResult kept = solve(m, quiet(mode));
    if (!CHECK(kept.status == Status::Optimal && kept.objective < -0.069 && m.violation(kept.x).max() <= 1e-6))
      std::printf("  mode %d, exact terms: %s %.17g\n", mode, to_string(kept.status), kept.objective);
    CHECK(Presolver::subst_copy_total() == before);
    env.env.set("MILP_SUBST_COPY", "1");
    const SolveResult on = solve(m, quiet(mode));
    if (!CHECK(on.status != Status::Optimal || on.objective < -0.069))
      std::printf("  mode %d: %s %.17g\n", mode, to_string(on.status), on.objective);
    CHECK(on.status != Status::Infeasible);
    CHECK(Presolver::subst_copy_total() > before);
  }
}

// copy:5:2142: r0 is -3 times e1 with one coefficient 8 ulps off. Substituting x2 left every coefficient of r0 at 7 or 8 ulps
// of its terms, that of x0, which has no lower bound, 5% off the exact one: 0 against the optimum -3.77. With
// MILP_SUBST_ROUNDOFF (the default since T-0867) x0's is stored exactly, x1's and x3's (exactly -1.41e-14 and 1.95e-16)
// go as terms below kDropTol, and the side moves out by them (side_round_step): an answer no worse than the optimum, a
// better one within the rows' tolerance. MILP_SUBST_COPY judges those terms beside x0's (leaves_copy) at either setting.
TEST(subst_copy_leftovers_off_by_percents) {
  const Model m = read_lp_string(
      "Minimize\n obj: 4 x0 + 2 x1 - 3 x2 + 3 x3\nSubject To\n"
      " r0: 0.17400000000000002 x0 - 14.687999999999999 x1 - 2.3999999999999977 x2 + 0.192 x3 >= 0\n"
      " e1: - 0.058 x0 + 4.896 x1 + 0.8 x2 - 0.064 x3 = 0\n"
      "Bounds\n -inf <= x0 <= 0\n x1 <= 2\n x2 free\n x3 <= 3\nGenerals\n x1 x3\nEnd\n");
  for (const char* roundoff : {"0", "1"}) {
    for (int mode = 0; mode < 3; ++mode) {
      Judge env(nullptr);
      env.env.set("MILP_SUBST_ROUNDOFF", roundoff);
      env.env.set("MILP_SUBST_COPY", nullptr);
      const SolveResult off = solve(m, quiet(mode));
      if (*roundoff == '0') {
        CHECK(off.status == Status::Optimal && off.objective > -1.0);  // the fault
      } else if (!CHECK(off.status == Status::Optimal && off.objective < -3.7 && m.violation(off.x).max() <= 1e-6)) {
        std::printf("  without the switch, mode %d: %s %.17g\n", mode, to_string(off.status), off.objective);
      }
      env.env.set("MILP_SUBST_COPY", "1");
      const long long before = Presolver::subst_copy_total();
      const SolveResult on = solve(m, quiet(mode));
      if (!CHECK(on.status != Status::Optimal || on.objective < -3.7))
        std::printf("  MILP_SUBST_ROUNDOFF=%s, mode %d: %s %.17g\n", roundoff, mode, to_string(on.status), on.objective);
      CHECK(Presolver::subst_copy_total() > before);
    }
  }
}

// Copies whose difference is the arithmetic's own (a factor of 3, of 1/10 in decimals) are substituted as before, and so
// is an equation beside rows that are no copies of it: the switch does nothing and the answers are the same.
TEST(subst_copy_declines_only_near_copies) {
  const char* const rows[] = {" e2: 0.9 x0 + 1.8 x1 - 2.1 x2 = 3\n", " e2: 0.03 x0 + 0.06 x1 - 0.07 x2 = 0.1\n",
                              " e2: 0.3 x0 + 0.5 x1 - 0.7 x2 >= 0.5\n"};
  for (const char* row : rows) {
    const Model m = read_lp_string(std::string("Minimize\n obj: x0 + 2 x1 + x2\nSubject To\n"
                                               " e1: 0.3 x0 + 0.6 x1 - 0.7 x2 = 1\n") + row + " r3: x0 + x1 + x2 <= 50\nEnd\n");
    Judge env(nullptr);
    env.env.set("MILP_SUBST_COPY", nullptr);
    const SolveResult off = solve(m, quiet());
    env.env.set("MILP_SUBST_COPY", "1");
    const long long before = Presolver::subst_copy_total();
    const SolveResult on = solve(m, quiet());
    CHECK(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK(off.objective == on.objective);
    if (!CHECK(Presolver::subst_copy_total() == before)) std::printf("  declined beside%s", row);
  }
}

// copy:6:2283: r1 is ten times e0 but for 1e-12 of two coefficients. What the substitution leaves is known to 1e-4 only
// unless it is taken from the exact difference: -1.4403781 against the optimum -1.4403854 (MILP_SUBST_ROUNDOFF=0).
// MILP_SUBST_ROUNDOFF (the default since T-0867) stores the exact difference itself, with the switch or without.
TEST(subst_copy_stores_the_exact_difference) {
  const Model m = read_lp_string(
      "Minimize\n obj: - 2 x0 + 4 x1 - 3 x2 + 4 x3 + 4 x4\nSubject To\n"
      " e0: - 0.6 x0 - 0.63 x1 + 0.5880000000005879 x2 + 0.8947999999991052 x3 = 0\n"
      " r1: - 6 x0 - 6.3 x1 + 5.88 x2 + 8.948 x3 >= 0\n"
      " r2: - 8.5 x0 - 3.798 x1 - 8.94 x3 - 7.4 x4 <= 1\n"
      " r3: - 7.34 x0 - 8.791 x1 - 8.708 x2 + 1.29 x4 >= -1000\n"
      " e4: - 2.104 x0 + 1.3 x1 - 8.279 x3 + 4 x4 = 0\n"
      "Bounds\n -inf <= x1 <= 0\n x2 free\n x3 free\n -inf <= x4 <= 0\nEnd\n");
  const double best = -1.4403854293036238;
  Judge env(nullptr);
  env.env.set("MILP_SUBST_ROUNDOFF", "0");
  env.env.set("MILP_COPY_DIFF", "0");  // it replaces r1 first, and the fault is gone without MILP_SUBST_COPY
  env.env.set("MILP_SUBST_COPY", nullptr);
  const SolveResult off = solve(m, quiet());
  CHECK(off.status == Status::Optimal && off.objective > best + 5e-6);  // the fault
  env.env.set("MILP_SUBST_COPY", "1");
  const long long before = Presolver::subst_copy_total();
  const SolveResult on = solve(m, quiet());
  if (!CHECK(on.status != Status::Optimal || on.objective < best + 2e-6))
    std::printf("  %s %.17g\n", to_string(on.status), on.objective);
  CHECK(Presolver::subst_copy_total() > before);
  env.env.set("MILP_SUBST_ROUNDOFF", "1");
  for (const char* copy : {static_cast<const char*>(nullptr), "1"}) {
    env.env.set("MILP_SUBST_COPY", copy);
    const SolveResult r = solve(m, quiet());
    if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - best) <= 2e-6))
      std::printf("  MILP_SUBST_ROUNDOFF=1, MILP_SUBST_COPY %s: %s %.17g\n", copy ? copy : "unset", to_string(r.status),
                  r.objective);
  }
}

// MILP_COPY_DIFF (T-0851): a row that is a near copy of an equation becomes its exact difference from it before any other
// step. Models of the adversary's copy family that its switches of T-0840 leave wrong, and two that they do not touch.
struct CopyCase {
  const char* name;
  const char* text;
  double best;   // the exact optimum
  bool off_bad;  // with the switch off the answer is worse than best by more than any tolerance
  bool roundoff = false;  // ... but not with MILP_SUBST_ROUNDOFF (the default since T-0867), which stores both terms
};

const CopyCase kCopyCases[] = {
    // Substituting x0 left 4.9e-16 x1 + 8.9e-16 x2 = 0 of the two equations, and the bounded x2's term was dropped.
    {"copy:9:9517",
     "Minimize\n obj: - 4 x0 + 4 x1 - 2 x2\nSubject To\n"
     " e0: - 53 x0 - 0.088 x1 - 100 x2 = 0\n"
     " e1: - 5.3 x0 - 0.008800000000000087 x1 - 10 x2 = 0\n"
     "Bounds\n x0 free\n x1 free\n x2 <= 1\nGenerals\n x2\nEnd\n",
     -9.70028012370396, true, true},
    // e0 is 1/3 of e1 with 1e-14 of every coefficient added.
    {"copy:8:2429",
     "Minimize\n obj: 2 x0 + 0 x1 + 4 x2 - 4 x3\nSubject To\n"
     " e0: 0.087 x0 + 0.4437 x1 - 6.52 x2 - 4.684 x3 = 0\n"
     " r1: 0.0435 x0 + 0.22185 x1 - 3.2599999999999674 x2 - 2.3420000000000236 x3 >= 0\n"
     " r2: - 1.81 x0 - 0.75 x2 >= -1000000\n r3: - 1.81 x0 - 0.75 x2 <= 1\n"
     "Bounds\n x0 <= 2\n x1 free\n x2 <= 1\n x3 free\nGenerals\n x0 x2\nEnd\n",
     -1.509433962264151, true, true},
    // The copies are 2e-9 apart: sparsify subtracted them, and the LP's answer was 0.3 above the optimum.
    {"copy:2:1200",
     "Minimize\n obj: - x0 + 2 x1 - x2 + 2 x3\nSubject To\n"
     " r0: 800 x0 - 66.97 x2 <= 1\n r00: 800 x0 - 66.97 x2 >= 0\n"
     " r1: 2400 x0 - 200.91000020091 x2 <= 1\n"
     " e2: - 3.5000000035e-05 x0 + 0.3000000003 x1 + 6.3999999936e-05 x2 - 3.4519999965480004 x3 = 0\n"
     " e3: 0.00035 x0 - 3 x1 - 0.00064 x2 + 34.52 x3 = 0\n"
     "Bounds\n x1 <= 2\nGenerals\n x1\nEnd\n",
     -221913.67952302095, true},
    // Two of the 32 right answers that MILP_SUBST_COPY turned into NUMERIC.
    {"copy:8:4",
     "Minimize\n obj: - 3 x0 - 5 x1 - 5 x2 - 3 x3 + 0 x4\nSubject To\n"
     " r0: - 0.03 x1 - 0.03 x3 <= 1000\n r1: - 0.00012 x0 + 0.82 x3 >= 0\n"
     " e2: - 29.999999999997 x1 + 0.0010000000000001 x2 - 0.3949999999999605 x3 - 0.0002675 x4 = 0\n"
     " r3: - 1.1999999999998801e-05 x0 + 0.08200000000000819 x3 >= -1000\n"
     " r33: - 1.1999999999998801e-05 x0 + 0.08200000000000819 x3 <= 1\n"
     " r4: - 24 x1 - 0.61 x3 - 0.7682 x4 >= -1000000\n r44: - 24 x1 - 0.61 x3 - 0.7682 x4 <= 1\n"
     " e5: - 60 x1 + 0.002 x2 - 0.79 x3 - 0.000535 x4 = 0\n"
     "Bounds\n x0 free\n x1 free\n x2 <= 10\n x3 free\n -inf <= x4 <= 0\nEnd\n",
     kInf, false},
};

TEST(copy_diff_cures_near_copies_of_equations) {
  for (const CopyCase& c : kCopyCases) {
    const Model m = read_lp_string(c.text);
    for (int mode = 0; mode < 3; ++mode) {
      Judge env("1");
      env.env.set("MILP_SUBST_COPY", nullptr);
      env.env.set("MILP_SUBST_EXACT", nullptr);
      env.env.set("MILP_COPY_DIFF", nullptr);
      env.env.set("MILP_SUBST_ROUNDOFF", "0");
      const long long before = Presolver::copy_diff_total();
      const SolveResult off = solve(m, quiet(mode));
      const double room = 1e-6 * std::max(1.0, std::abs(c.best));
      env.env.set("MILP_SUBST_ROUNDOFF", nullptr);
      if (c.roundoff) {
        const SolveResult kept = solve(m, quiet(mode));
        if (!CHECK(kept.status == Status::Optimal && kept.objective <= c.best + room && m.violation(kept.x).max() <= 1e-6))
          std::printf("  %s, exact terms, mode %d: %s %.17g\n", c.name, mode, to_string(kept.status), kept.objective);
      }
      CHECK(Presolver::copy_diff_total() == before);
      if (c.off_bad && !CHECK(off.status == Status::Optimal && off.objective > c.best + room))  // the fault
        std::printf("  %s off, mode %d: %s %.17g\n", c.name, mode, to_string(off.status), off.objective);
      env.env.set("MILP_COPY_DIFF", "1");
      const SolveResult on = solve(m, quiet(mode));
      const bool ok = on.status == Status::Optimal && m.violation(on.x).max() <= 1e-6 &&
                      (!std::isfinite(c.best) || on.objective <= c.best + room);
      if (!CHECK(ok)) std::printf("  %s, mode %d: %s %.17g\n", c.name, mode, to_string(on.status), on.objective);
      CHECK(Presolver::copy_diff_total() > before);
    }
  }
}

// The new row holds the exact difference, its sides too: r - 2 e of e: x + 3 y + z = 5 and r: 2 x + (6 + 2^-30) y + (2 -
// 2^-31) z <= 10 + 2^-20 is 2^-30 y - 2^-31 z <= 2^-20, or 2 y - z <= 2048.
TEST(copy_diff_row_is_the_exact_difference) {
  char row[160];
  std::snprintf(row, sizeof row, " r: 2 x + %.17g y + %.17g z <= %.17g\n", 6.0 + 0x1p-30, 2.0 - 0x1p-31, 10.0 + 0x1p-20);
  const Model m = read_lp_string(std::string("Maximize\n obj: 2 y - z + w\nSubject To\n e: x + 3 y + z = 5\n") + row +
                                 " c: w + v <= 3\n d: w - v <= 1\nBounds\n x free\n y free\n z free\nEnd\n");
  Judge env("1");
  for (const char* value : {"0", "1"}) {
    env.env.set("MILP_COPY_DIFF", value);
    const long long before = Presolver::copy_diff_total();
    const SolveResult s = solve(m, quiet());
    const bool on = value[0] == '1';
    CHECK((Presolver::copy_diff_total() > before) == on);
    if (on && !CHECK(s.status == Status::Optimal && std::abs(s.objective - 2050.0) <= 3e-3))
      std::printf("  %s %.17g\n", to_string(s.status), s.objective);
  }
}

// Left alone, with the answers of the switch off: a multiple in decimals, whose difference is what rounding left of them; a
// copy on bounded columns, which the tolerance covers; copies further apart than 4e-9; and a near copy of a row that is no
// equation.
TEST(copy_diff_leaves_other_rows_alone) {
  const char* const pairs[][2] = {
      {" e1: 0.3 x0 + 0.6 x1 - 0.7 x2 = 1\n", " r2: 0.9 x0 + 1.8 x1 - 2.1 x2 <= 3\n"},
      {" e1: 0.3 x0 + 0.6 x1 - 0.7 x2 = 1\n", " r2: 0.03 x0 + 0.06 x1 - 0.07 x2 = 0.1\n"},
      {" e1: 3 x3 + 6 x4 - 7 x5 = 1\n", " r2: 3.000000000003 x3 + 6 x4 - 7 x5 <= 3\n"},
      {" e1: 3 x0 + 6 x1 - 7 x2 = 1\n", " r2: 3.0000003 x0 + 6 x1 - 7 x2 <= 3\n"},
      {" e1: 3 x0 + 6 x1 - 7 x2 <= 1\n", " r2: 3.000000000003 x0 + 6 x1 - 7 x2 <= 3\n"}};
  for (const auto& p : pairs) {
    const Model m = read_lp_string(std::string("Minimize\n obj: x0 + 2 x1 + x2 + x3 + x4 + x5\nSubject To\n") + p[0] + p[1] +
                                   " r3: x0 + x1 + x2 + x3 + x4 + x5 >= 4\nBounds\n x3 <= 9\n x4 <= 9\n x5 <= 9\nEnd\n");
    Judge env(nullptr);
    env.env.set("MILP_COPY_DIFF", nullptr);
    const SolveResult off = solve(m, quiet());
    env.env.set("MILP_COPY_DIFF", "1");
    const long long before = Presolver::copy_diff_total();
    const SolveResult on = solve(m, quiet());
    CHECK(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK(off.objective == on.objective);
    if (!CHECK(Presolver::copy_diff_total() == before)) std::printf("  replaced: %s", p[1]);
  }
}

// MILP_COPY_DIFF_LAST (T-0860): a last-bit copy of an equation that differs from it in one term with side 0, of one sign
// in the doubles and in the decimals as written. Models of the adversary's copy family, NUMERIC without the switch.
const CopyCase kLastBitCases[] = {
    // r0 less r1 is -4.4e-16 x1 = 0.
    {"copy:8600002:1687",
     "Minimize\n obj: 0 x0 + 5 x1 + 0 x2 + 5 x3 + 3 x4\nSubject To\n"
     " r0: - 2.4800000000000004 x1 + 3 x2 - 5.193 x0 = 0\n r1: - 2.48 x1 + 3 x2 - 5.193 x0 = 0\n"
     "Bounds\n -inf <= x1 <= 0\n x2 <= 2\n x3 <= 10\n x4 <= 3\nGenerals\n x2 x4\nEnd\n",
     0.0, false},
    {"copy:8600003:1245",
     "Minimize\n obj: 2 x0 - 3 x1 + 4 x2\nSubject To\n"
     " r0: - 1853.9999999999814 x0 + 19.664999999999804 x1 = 0\n r1: - 618 x0 + 6.555 x1 >= 0\nEnd\n",
     0.0, false},
    {"copy:8600002:1868",
     "Minimize\n obj: 4 x0 + 0 x1 - 3 x2\nSubject To\n"
     " r0: 600 x2 - 49.8 x1 - 2.34e-05 x0 >= -1\n r1: 1809.3000000000002 x0 + 120 x1 >= 0\n"
     " r2: - 6.71e-06 x2 - 0.007612 x0 + 5.8e-06 x1 >= -1000000\n r3: - 3.1 x1 + 8.06 x2 >= 0\n"
     " r33: - 3.1 x1 + 8.06 x2 <= 1000000\n r4: 603.1 x0 + 40 x1 = 0\nBounds\n x0 free\nEnd\n",
     -372208.43672456575, false},
};

TEST(copy_diff_last_takes_one_term_copies) {
  for (const CopyCase& c : kLastBitCases) {
    const Model m = read_lp_string(c.text);
    for (int mode = 0; mode < 3; ++mode) {
      Judge env("1");
      env.env.set("MILP_COPY_DIFF", "1");  // it leaves them alone
      env.env.set("MILP_COPY_DIFF_LAST", nullptr);
      const long long real = Presolver::copy_diff_total(), before = Presolver::copy_diff_last_total();
      const SolveResult off = solve(m, quiet(mode));
      CHECK(Presolver::copy_diff_last_total() == before);
      if (!CHECK(off.status == Status::NumericalError)) std::printf("  %s off, mode %d: %s\n", c.name, mode, to_string(off.status));
      env.env.set("MILP_COPY_DIFF_LAST", "1");
      const SolveResult on = solve(m, quiet(mode));
      if (!CHECK(on.status == Status::Optimal && m.violation(on.x).max() <= 1e-6 &&
                 std::abs(on.objective - c.best) <= 1e-6 * std::max(1.0, std::abs(c.best))))
        std::printf("  %s, mode %d: %s %.17g\n", c.name, mode, to_string(on.status), on.objective);
      CHECK(Presolver::copy_diff_last_total() > before);
      CHECK(Presolver::copy_diff_total() == real);
    }
  }
}

// Left alone: what the copy says is the rounding's, or the rule does not know it. Each is bounded by it in the doubles.
TEST(copy_diff_last_leaves_what_rounding_decides) {
  const char* const models[][2] = {
      {"-3 times the equation as written, so the file is unbounded",
       " obj: - 2 x0 - 3 x1\nSubject To\n r0: - 0.61 x1 - 0.0006 x0 = 0\n r1: 1.83 x1 + 0.0018 x0 = 0\n"
       "Bounds\n x0 free\n x1 free\nEnd\n"},
      {"-2.0e-24 x1 in the doubles, 3.6e-23 x1 as written",
       " obj: 2 x0 - x1 + 5 x3\nSubject To\n r0: - 4.999999999999994e-07 x1 + 2.9249999999999967 x0 = 0\n"
       " r1: 1e-06 x1 - 5.85 x0 = 0\nBounds\n x0 free\nEnd\n"},
      {"two terms, their ratio 0.42 in the doubles and 0.33 as written",
       " obj: 4 x0 - 3 x1 + x2 + 5 x3\nSubject To\n r0: 0.0087 x0 + 0.01144 x1 - 24.78 x3 = 0\n"
       " r1: 0.0008699999999999999 x0 + 0.0011440000000000003 x1 - 2.478 x3 = 0\n"
       "Bounds\n x1 free\n x2 <= 10\n x3 free\nEnd\n"},
      {"one side that is not 0",
       " obj: 5 x0 - 3 x1\nSubject To\n r0: 193.5 x1 + 14.999999999999998 x0 = 0\n"
       " -1000 <= - 64.5 x1 - 5 x0 <= 0\nBounds\n x0 free\n x1 free\nEnd\n"}};
  for (const auto& c : models) {
    const Model m = read_lp_string(std::string("Minimize\n") + c[1]);
    Judge env("1");
    env.env.set("MILP_COPY_DIFF", nullptr);
    env.env.set("MILP_COPY_DIFF_LAST", nullptr);
    const SolveResult off = solve(m, quiet());
    env.env.set("MILP_COPY_DIFF_LAST", "1");
    const long long before = Presolver::copy_diff_last_total();
    const SolveResult on = solve(m, quiet());
    CHECK(off.status == on.status);
    if (!CHECK(Presolver::copy_diff_last_total() == before)) std::printf("  replaced: %s\n", c[0]);
  }
}

// Only in the user's own numbers: with x0 in another unit (MILP_COL_UNIT) the problem's decimals are no longer the file's.
TEST(copy_diff_last_needs_the_models_own_numbers) {
  const Model m = read_lp_string(
      "Minimize\n obj: 5 x1 + x3\nSubject To\n r0: - 2.4800000000000004 x1 + 3 x2 - 5.193e-08 x0 = 0\n"
      " r1: - 2.48 x1 + 3 x2 - 5.193e-08 x0 = 0\n r2: x3 + x2 >= 1\nBounds\n x1 free\nEnd\n");
  Judge env("1");
  env.env.set("MILP_COPY_DIFF_LAST", "1");
  for (const char* unit : {"0", "1"}) {
    env.env.set("MILP_COL_UNIT", unit);
    const long long before = Presolver::copy_diff_last_total(), scaled = column_unit_counts().columns;
    solve(m, quiet());
    CHECK((column_unit_counts().columns > scaled) == (unit[0] == '1'));
    CHECK((Presolver::copy_diff_last_total() > before) == (unit[0] == '0'));
  }
}

// MILP_LP_RAY_ZERO (T-0851; lp/simplex.hpp) with the judge of MILP_UNBD_ORIG: copy:9:9689 of the adversary, an integer
// model bounded by a side that the refined ray misses by 1.2e-27 of the row's terms. Without the switch the solve without
// presolve ends UNBOUNDED too; since T-0850 the judge's exact cone has no ray and refuses that answer as well, so neither
// setting answers UNBOUNDED, and the switch shows in the judge's count of second solves that ended unbounded.
TEST(unbounded_original_small_blocker) {
  const Model m = read_lp_string(
      "Minimize\n obj: 5 x0 + 4 x1 - 4 x2\nSubject To\n r0: 1.249 x0 + 3.7 x1 - 3.6 x2 >= -1000\n"
      " r1: - 8 x1 - 8.4 x2 <= 1000000\n r2: - 0.62449999993755 x0 - 1.849999999815 x1 + 1.79999999982 x2 >= -1\n"
      "Bounds\n x0 <= 2\nGenerals\n x0\nEnd\n");
  const Judge env("1");
  for (int mode = 0; mode < 3; ++mode) {
    for (const int on : {0, 1}) {
      DualSimplex::set_ray_zero(on);
      const UnboundedOriginalCounts c0 = unbounded_original_counts();
      const SolveResult s = solve(m, quiet(mode));
      const UnboundedOriginalCounts c1 = unbounded_original_counts();
      if (!CHECK(s.status != Status::Unbounded && c1.exact > c0.exact && (c1.again > c0.again) == (on == 0)))
        std::printf("  mode %d, MILP_LP_RAY_ZERO=%d: %s, %lld unbounded again\n", mode, on, to_string(s.status),
                    c1.again - c0.again);
    }
  }
  DualSimplex::set_ray_zero(-1);
}
