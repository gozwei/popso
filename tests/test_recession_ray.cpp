// MILP_LP_RAY_CONE (T-0795, lp/recession.hpp): after a refused claim at the root, the LP over the recession cone says
// whether the LP has an improving ray, and only a proven one makes the answer UNBOUNDED.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Verdict = RecessionResult::Verdict;

Model read_regression(const std::string& name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

RecessionResult cone_of(const Model& m, const LpOptions& opt = {}) {
  std::vector<double> c = m.obj;
  if (m.sense == ObjSense::Maximize)
    for (double& v : c) v = -v;
  return recession_ray(m.A, c, m.col_lb, m.col_ub, m.row_lb, m.row_ub, opt);
}

// The ray improves, and moves every column and row only towards an infinite side, but for a rounding of 2^-50 of a
// row's terms. (The proof is recession_ray's; this is the check of what it hands out.)
bool holds(const Model& m, const std::vector<double>& d) {
  if (static_cast<Index>(d.size()) != m.num_cols()) return false;
  std::vector<double> act(m.row_lb.size(), 0.0), size(m.row_lb.size(), 0.0);
  double obj = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (!std::isfinite(d[j]) || (d[j] > 0.0 && is_finite(m.col_ub[j])) || (d[j] < 0.0 && is_finite(m.col_lb[j]))) return false;
    obj += (m.sense == ObjSense::Maximize ? -m.obj[j] : m.obj[j]) * d[j];
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      act[m.A.index[k]] += m.A.value[k] * d[j];
      size[m.A.index[k]] += std::abs(m.A.value[k] * d[j]);
    }
  }
  for (size_t i = 0; i < act.size(); ++i) {
    const double tol = 0x1p-50 * size[i];
    if ((act[i] > tol && is_finite(m.row_ub[i])) || (act[i] < -tol && is_finite(m.row_lb[i]))) return false;
  }
  return obj < 0.0;
}

// min 5 x0 + 5 x2 + 5 x3 with x3 free and x2 + e x3 >= -1e6: the ray x3 = -1, x2 = e, which a ratio test that takes e
// for zero does not see (T-0736's review, F1). stopped: x2 <= 10, and the LP is bounded.
std::string tiny_step(const char* e, bool stopped) {
  return std::string("Minimize\n obj: 5 x0 + 5 x2 + 5 x3\nSubject To\n r0: 2 x0 <= 0\n r1: - 6 x0 + x2 + ") + e +
         " x3 >= -1e6\n r2: - 4 x1 + 4 x2 + 4.5 x3 <= 10\n r3: 0.2 x0 <= 1\nBounds\n x3 free\n" +
         (stopped ? " x2 <= 10\n" : "") + "End\n";
}

// min -x1 with x_k <= 2^p x_k+1, k = 1 .. steps, x >= 0: the ray x_k = 2^-(k-1)p. stopped: the last x is at most 1.
std::string chain(int p, int steps, bool stopped) {
  std::string s = "Minimize\n obj: - x1\nSubject To\n";
  for (int k = 1; k <= steps; ++k) {
    s += " r" + std::to_string(k) + ": x" + std::to_string(k) + " - " + std::to_string(1LL << p) + " x" +
         std::to_string(k + 1) + " <= 0\n";
  }
  return s + "Bounds\n" + (stopped ? " x" + std::to_string(steps + 1) + " <= 1\n" : "") + "End\n";
}

SolverParams quiet(bool presolve, int mode = 0) {  // 1 thread; 4 threads; 4 threads, deterministic
  SolverParams p;
  p.verbosity = 0;
  p.threads = mode == 0 ? 1 : 4;
  p.deterministic = mode == 2;
  p.presolve = presolve;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// With the defaults of the two switches that the cone builds on, whatever the environment says.
struct Cone {
  explicit Cone(const char* value) : env("MILP_LP_RAY_CONE", value) {
    env.set("MILP_NUMERIC_RESOLVE", nullptr);
    DualSimplex::set_ray_verify(1);
  }
  Cone(const Cone&) = delete;
  Cone& operator=(const Cone&) = delete;
  ~Cone() { DualSimplex::set_ray_verify(-1); }
  milp_test::ScopedEnv env;
};

const char* const kSteps[] = {"1e-6", "1e-7", "1e-8", "1e-9", "1e-10", "1e-11", "1e-12"};
const char* const kRays[] = {"t0795_ray10143.mps", "t0795_ray4070.mps", "t0795_ray10329.mps"};
const char* const kNoRays[] = {"t0795_noray6770.mps", "t0795_noray8393.mps"};

}  // namespace

TEST(recession_ray_off_by_default) {
  milp_test::ScopedEnv env("MILP_LP_RAY_CONE", nullptr);
  CHECK(!ray_cone_enabled());
  env.set("MILP_LP_RAY_CONE", "0");
  CHECK(!ray_cone_enabled());
  env.set("MILP_LP_RAY_CONE", "1");
  CHECK(ray_cone_enabled());
}

// A coefficient of any size: the cone has no units.
TEST(recession_ray_finds_tiny_steps) {
  for (const char* e : kSteps) {
    const Model m = read_lp_string(tiny_step(e, false));
    const RecessionResult r = cone_of(m);
    if (!CHECK(r.verdict == Verdict::Ray && holds(m, r.ray))) std::printf("  %s: %s\n", e, to_string(r.verdict));
    const RecessionResult b = cone_of(read_lp_string(tiny_step(e, true)));
    if (!CHECK(b.verdict == Verdict::None && b.ray.empty())) std::printf("  %s, bounded: %s\n", e, to_string(b.verdict));
  }
}

// Products of large factors: the ray's entries go down to 2^-160. Bounded, the cone has no ray, also where
// MILP_LP_RAY_VERIFY's proof takes the last entry for a zero (simplex.hpp: from 2^37 on).
TEST(recession_ray_chains) {
  for (int p = 10; p <= 40; p += 5) {
    for (int steps = 1; steps <= 4; ++steps) {
      const Model m = read_lp_string(chain(p, steps, false));
      const RecessionResult r = cone_of(m);
      if (!CHECK(r.verdict == Verdict::Ray && holds(m, r.ray))) std::printf("  2^%d, %d: %s\n", p, steps, to_string(r.verdict));
      const RecessionResult b = cone_of(read_lp_string(chain(p, steps, true)));
      if (!CHECK(b.verdict == Verdict::None)) std::printf("  2^%d, %d, bounded: %s\n", p, steps, to_string(b.verdict));
    }
  }
}

// Rows that are rounded copies of each other. Whether there is a ray is a matter of the last bits, and the truth was
// computed in rationals (T-0736's unbounded models whose claims are refused).
TEST(recession_ray_rounded_copies) {
  for (const char* f : kRays) {
    const Model m = read_regression(f);
    const RecessionResult r = cone_of(m);
    if (!CHECK(r.verdict == Verdict::Ray && holds(m, r.ray))) std::printf("  %s: %s\n", f, to_string(r.verdict));
  }
  for (const char* f : kNoRays) {
    const RecessionResult r = cone_of(read_regression(f));
    if (!CHECK(r.verdict != Verdict::Ray && r.ray.empty())) std::printf("  %s: %s\n", f, to_string(r.verdict));
  }
}

TEST(recession_ray_trivial_cones) {
  // No cost on a column that can move; no row; an entry outside the normal range in the scaling; a limit.
  CHECK(cone_of(read_lp_string("Minimize\n obj: x\nSubject To\n r: x + y >= 1\nBounds\n x <= 3\nEnd\n")).verdict == Verdict::None);
  const Model free_fall = read_lp_string("Minimize\n obj: - x\nSubject To\n r: y <= 1\nEnd\n");
  const RecessionResult r = cone_of(free_fall);
  CHECK(r.verdict == Verdict::Ray && r.ray.size() == 2 && r.ray[0] > 0.0 && r.ray[1] == 0.0);
  Model tiny = free_fall;
  tiny.obj[0] = -5e-324;
  CHECK(cone_of(tiny).verdict == Verdict::Undecided);
  LpOptions stop;
  stop.iteration_limit = 0;
  const RecessionResult l = cone_of(read_lp_string(chain(10, 3, false)), stop);
  CHECK(l.verdict == Verdict::Limit && l.ray.empty());
}

// The counts of recession_counts() follow the calls.
TEST(recession_ray_counts) {
  const RecessionCounts c0 = recession_counts();
  const RecessionResult a = cone_of(read_lp_string(tiny_step("1e-9", false)));
  const RecessionResult b = cone_of(read_lp_string(tiny_step("1e-9", true)));
  const RecessionCounts c = recession_counts();
  CHECK(c.calls - c0.calls == 2 && c.rays - c0.rays == 1 && c.none - c0.none == 1 && c.undecided == c0.undecided);
  CHECK(c.lps - c0.lps == a.rounds + b.rounds && c.iterations - c0.iterations == a.iterations + b.iterations);
  CHECK(c.work - c0.work == a.work + b.work && a.work > 0);
}

// The whole solve: with the switch the models with a ray are UNBOUNDED, with a feasible point, in every thread mode.
TEST(recession_ray_solver_answers_unbounded) {
  const Cone on("1");
  std::vector<std::pair<std::string, Model>> models;
  for (const char* e : kSteps) models.emplace_back(e, read_lp_string(tiny_step(e, false)));
  for (const char* f : kRays) models.emplace_back(f, read_regression(f));
  const RecessionCounts c0 = recession_counts();
  for (const auto& [name, m] : models) {
    for (int mode = 0; mode < 3; ++mode) {
      for (const bool presolve : {true, false}) {
        const SolveResult s = solve(m, quiet(presolve, mode));
        if (!CHECK(s.status == Status::Unbounded && s.has_solution && m.violation(s.x).max() <= 1e-6))
          std::printf("  %s, mode %d, presolve %d: %s\n", name.c_str(), mode, presolve, to_string(s.status));
      }
    }
  }
  const RecessionCounts c = recession_counts();
  CHECK(c.rays - c0.rays > 0);  // some of them needed the cone, on any machine
  std::printf("  %lld cones, %lld rays, %lld LPs\n", c.calls - c0.calls, c.rays - c0.rays, c.lps - c0.lps);
}

// Off: no cone is looked at, and nothing is claimed that the check refuses.
TEST(recession_ray_solver_off) {
  const Cone off(nullptr);
  const RecessionCounts c0 = recession_counts();
  for (const char* e : {"1e-9", "1e-11"}) {
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet(presolve);
      p.time_limit = 5.0;
      const SolveResult s = solve(read_lp_string(tiny_step(e, false)), p);
      CHECK(s.status == Status::Unbounded || s.status == Status::NumericalError || s.status == Status::TimeLimit);
    }
  }
  CHECK(recession_counts().calls == c0.calls);
}

// With the switch a bounded model is not UNBOUNDED: its twins with a stopped ray, and the rounded copies without one. A
// cone without a ray proves nothing and claims nothing: the search goes on to the answer that it has without the switch
// (for some of the twins NUMERIC, where the refused ray leaves the root without a bound). Status and nodes are compared
// in deterministic mode only: at the node limit t0795_noray8393 is NUMERIC or NODE_LIMIT from run to run in the default
// mode, with and without the switch.
TEST(recession_ray_solver_bounded_models) {
  std::vector<std::pair<std::string, Model>> models;
  for (const char* e : kSteps) models.emplace_back(e, read_lp_string(tiny_step(e, true)));
  for (const char* f : kNoRays) models.emplace_back(f, read_regression(f));
  const auto unbounded = [](Status s) { return s == Status::Unbounded || s == Status::InfeasibleOrUnbounded; };
  const RecessionCounts c0 = recession_counts();
  for (const auto& [name, m] : models) {
    for (const int mode : {0, 2}) {
      for (const bool presolve : {true, false}) {
        SolverParams p = quiet(presolve, mode);
        p.node_limit = 20;
        SolveResult off, on;
        {
          const Cone env(nullptr);
          off = solve(m, p);
        }
        {
          const Cone env("1");
          on = solve(m, p);
        }
        const bool same = on.status == off.status && on.stats.nodes == off.stats.nodes;
        if (!CHECK(!unbounded(on.status) && (same || !p.deterministic)))
          std::printf("  %s, mode %d, presolve %d: %s, %lld nodes; off %s, %lld nodes\n", name.c_str(), mode, presolve,
                      to_string(on.status), static_cast<long long>(on.stats.nodes), to_string(off.status),
                      static_cast<long long>(off.stats.nodes));
      }
    }
  }
  const RecessionCounts c = recession_counts();
  CHECK(c.calls > c0.calls && c.rays == c0.rays);  // some roots came to the cone, and none had a ray
}
