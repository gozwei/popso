// MILP_LP_RAY_CONE (T-0795, on since T-0837, lp/recession.hpp): after a refused claim at the root, the LP over the recession cone says
// whether the LP has an improving ray, and only a proven one makes the answer UNBOUNDED.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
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

TEST(recession_ray_on_by_default) {
  milp_test::ScopedEnv env("MILP_LP_RAY_CONE", nullptr);
  CHECK(ray_cone_enabled());
  env.set("MILP_LP_RAY_CONE", "");
  CHECK(ray_cone_enabled());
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

// The lifting looks at the limits before each tight row (T-0837): a limit that comes while it runs stops it there. The
// hook makes one come at the first such row of #4070's cone, which has more of them: a stop flag, an interrupt, the
// time limit.
struct LiftLimit {
  static inline int rows = 0;
  static inline std::atomic<bool> stop{false};
  static inline bool sleep = false;
  explicit LiftLimit(bool sleeps = false) {
    rows = 0, stop = false, sleep = sleeps;
    set_recession_lift_hook([] {
      ++rows, stop = true;
      if (sleep) std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    });
  }
  ~LiftLimit() { set_recession_lift_hook(nullptr); }
};

TEST(recession_ray_lifting_keeps_the_limits) {
  const Model m = read_regression("t0795_ray4070.mps");
  long long work = 0;
  {
    const LiftLimit none;
    const long long w0 = work::now();
    const RecessionResult r = cone_of(m);
    CHECK(r.verdict == Verdict::Ray && LiftLimit::rows >= 2 && r.work == work::now() - w0);
    work = r.work;
    std::printf("  %d tight rows, work %lld\n", LiftLimit::rows, work);
  }
  const auto stopped = [&](const RecessionResult& r) {
    return r.verdict == Verdict::Limit && r.ray.empty() && LiftLimit::rows == 1 && r.work < work;
  };
  {
    const LiftLimit limit;
    LpOptions o;
    o.stop = &LiftLimit::stop;
    CHECK(stopped(cone_of(m, o)));
  }
  {
    const LiftLimit limit;
    const InterruptScope scope(&LiftLimit::stop);
    CHECK(stopped(cone_of(m)));
  }
  {
    const LiftLimit limit(true);
    LpOptions o;
    o.time_limit = 1.0;
    CHECK(stopped(cone_of(m, o)));
  }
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

// The whole solve at the defaults: the models with a ray are UNBOUNDED, with a feasible point, in every thread mode.
TEST(recession_ray_solver_answers_unbounded) {
  const Cone defaults(nullptr);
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
  const Cone off("0");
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

// A bounded model is not UNBOUNDED: its twins with a stopped ray, and the rounded copies without one. A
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
          const Cone env("0");
          off = solve(m, p);
        }
        {
          const Cone env(nullptr);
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

// MILP_LP_CONE_SWAP (T-0877, off). Ten unbounded models of the adversary's copy family (seeds 8, 9, 8510003 and 8510004)
// whose cone direction misses a row by 1e-29 to 1e-27 of its terms, exactly, because a tight lifted row stands for it
// in the basis: MILP_LP_RAY_ZERO refuses the direction, the cone ends undecided, and with MILP_UNBD_ORIG the answer is
// NUMERIC. With the switch the same basis over the cone's own rows proves a ray. Five bounded models of the family
// (T-0851's false UNBOUNDED) have none with it either.
namespace {

const char* const kSwapRays[] = {"t0877_ray_8_4579.mps",       "t0877_ray_8_7659.mps",       "t0877_ray_8_8697.mps",
                                 "t0877_ray_8_8953.mps",       "t0877_ray_8510003_2818.mps", "t0877_ray_8510003_4697.mps",
                                 "t0877_ray_8510004_1515.mps", "t0877_ray_9_6651.mps",       "t0877_ray_9_7915.mps",
                                 "t0877_ray_9_8907.mps"};
const char* const kSwapNoRays[] = {"t0877_noray_8_6905.mps", "t0877_noray_9_3879.mps", "t0877_noray_9_9689.mps",
                                   "t0877_noray_8510003_1920.mps", "t0877_noray_8510004_249.mps"};
// Unbounded models of the family (copy 8510004:255 and 9:4359, copyb 8510011:1543, 8510012:246 and 8510012:3086) whose
// basis given back proves a ray of entries up to 2^30..2^37 for a gain of 1 or 2, below the cone's gain test, while the
// LP's own basis proves a short one: with the basis given back tried first (63db29ba) the cone ended undecided and the
// answer was NUMERIC. The LP's own basis comes first.
const char* const kSwapOwnRays[] = {"t0877_gain_8510004_255.mps", "t0877_gain_9_4359.mps", "t0877_gain_b_8510011_1543.mps",
                                    "t0877_gain_b_8510012_246.mps", "t0877_gain_b_8510012_3086.mps"};

struct RayZeroOn {
  RayZeroOn() { DualSimplex::set_ray_zero(1); }
  RayZeroOn(const RayZeroOn&) = delete;
  RayZeroOn& operator=(const RayZeroOn&) = delete;
  ~RayZeroOn() { DualSimplex::set_ray_zero(-1); }
};

}  // namespace

TEST(recession_ray_swap_off_by_default) {
  milp_test::ScopedEnv env("MILP_LP_CONE_SWAP", nullptr);
  CHECK(!cone_swap_enabled());
  env.set("MILP_LP_CONE_SWAP", "0");
  CHECK(!cone_swap_enabled());
  env.set("MILP_LP_CONE_SWAP", "1");
  CHECK(cone_swap_enabled());
}

TEST(recession_ray_swap_proves_lifted_rays) {
  Cone defaults(nullptr);
  const RayZeroOn zero;
  int refused = 0;
  for (const char* f : kSwapRays) {
    const Model m = read_regression(f);
    defaults.env.set("MILP_LP_CONE_SWAP", nullptr);
    const RecessionCounts c0 = recession_counts();
    const RecessionResult off = cone_of(m);
    const RecessionCounts c1 = recession_counts();
    defaults.env.set("MILP_LP_CONE_SWAP", "1");
    const RecessionResult on = cone_of(m);
    const RecessionCounts c2 = recession_counts();
    // Off: no basis given back. On: a ray, and where off has none (the refusal that the switch is for) a basis given back
    // proves it. Off has none in all ten on macOS; on Linux (gcc, gcc with FMA, clang: the check of 63db29ba) the LP's own
    // basis proves 8_7659's ray, which is right, the model being unbounded.
    refused += off.verdict != Verdict::Ray;
    if (!CHECK(c1.swaps == c0.swaps)) std::printf("  %s, off: %s\n", f, to_string(off.verdict));
    if (!CHECK(on.verdict == Verdict::Ray && holds(m, on.ray) &&
               (off.verdict == Verdict::Ray || c2.swap_rays == c1.swap_rays + 1)))
      std::printf("  %s, on: %s; off: %s\n", f, to_string(on.verdict), to_string(off.verdict));
  }
  if (!CHECK(refused >= 5)) std::printf("  off refuses %d of 10\n", refused);  // the switch's path is reached
  for (const char* f : kSwapNoRays) {
    defaults.env.set("MILP_LP_CONE_SWAP", "1");
    const RecessionResult on = cone_of(read_regression(f));
    if (!CHECK(on.verdict != Verdict::Ray && on.ray.empty())) std::printf("  %s, on: %s\n", f, to_string(on.verdict));
  }
  for (const char* f : kSwapOwnRays) {  // the switch takes no ray from these: the same one, from the LP's own basis
    const Model m = read_regression(f);
    defaults.env.set("MILP_LP_CONE_SWAP", nullptr);
    const RecessionResult off = cone_of(m);
    defaults.env.set("MILP_LP_CONE_SWAP", "1");
    const RecessionCounts c0 = recession_counts();
    const RecessionResult on = cone_of(m);
    const RecessionCounts c1 = recession_counts();
    if (!CHECK(off.verdict == Verdict::Ray && on.verdict == Verdict::Ray && on.ray == off.ray && holds(m, on.ray) &&
               c1.swap_rays == c0.swap_rays))
      std::printf("  %s, on: %s; off: %s\n", f, to_string(on.verdict), to_string(off.verdict));
  }
}

// The answers, as the adversary judges them: with MILP_UNBD_ORIG and MILP_COPY_DIFF (the copy family's arms) and
// MILP_LP_RAY_ZERO, UNBOUNDED for the ten with the switch, no UNBOUNDED for the five, and UNBOUNDED for the five
// proven on the LP's own basis.
TEST(recession_ray_swap_answers) {
  Cone defaults(nullptr);
  defaults.env.set("MILP_UNBD_ORIG", "1").set("MILP_COPY_DIFF", "1").set("MILP_LP_CONE_SWAP", "1");
  const RayZeroOn zero;
  const auto unbounded = [](Status s) { return s == Status::Unbounded || s == Status::InfeasibleOrUnbounded; };
  for (const char* f : kSwapRays) {
    const Model m = read_regression(f);
    for (int mode = 0; mode < 3; ++mode) {
      const SolveResult s = solve(m, quiet(true, mode));
      if (!CHECK(s.status == Status::Unbounded)) std::printf("  %s, mode %d: %s\n", f, mode, to_string(s.status));
    }
  }
  for (const char* f : kSwapNoRays) {
    const Model m = read_regression(f);
    for (int mode = 0; mode < 3; ++mode) {
      const SolveResult s = solve(m, quiet(true, mode));
      if (!CHECK(!unbounded(s.status))) std::printf("  %s, mode %d: %s\n", f, mode, to_string(s.status));
    }
  }
  for (const char* f : kSwapOwnRays) {
    const Model m = read_regression(f);
    for (int mode = 0; mode < 3; ++mode) {
      const SolveResult s = solve(m, quiet(true, mode));
      if (!CHECK(s.status == Status::Unbounded)) std::printf("  %s, mode %d: %s\n", f, mode, to_string(s.status));
    }
  }
}
