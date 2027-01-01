// MILP_LP_BAND_RAY (T-0957; on by default): a model whose every improving ray gains less than the dual tolerance per unit
// of its largest entry is unbounded, and no ray test of the LP says so. With T-0723's group of LP switches such a solve
// ends NUMERIC with a point; the switch asks the model itself for a ray there. The models are the adversary's (family ratio, by
// seed and index), each unbounded or bounded in exact arithmetic.
// MILP_NODE_BAND_RAY (T-0984; on by default): with an integer column on the ray that solve does not end NUMERIC; at 0 it
// branches to its limit. The switch asks the search's problem for a ray (the tests from node_band_ray_small on).
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Verdict = RecessionResult::Verdict;

// Unbounded, no ray gaining 1e-7 per unit of its largest entry. 8: an empty column (a ray by itself). 8858: the fixed
// leaf gives up at a finite bound. 15713: its LP failed and is dropped. 1238: the LP over the leaf's cone fails on a cost
// row that mixes 16 and 5.6e-9. 956: two columns, no single one.
// scaled_enough: with its tiny column scaled (MILP_COL_UNIT=3, the default since T-0938, before the LP; or
// MILP_LP_COL_SCALE=2, the default since T-0771, in it) the LP proves the ray itself, and the switch has nothing to do.
struct RayModel {
  const char* file;
  bool scaled_enough;
};
const RayModel k8{"t0957_ray_1_8.mps", false}, k956{"t0957_ray_1_956.mps", true};
const RayModel kRays[] = {k8, {"t0957_ray_11_8858.mps", false}, {"t0957_ray_1_15713.mps", true}, {"t0957_ray_1_1238.mps", false},
                          k956};
// Bounded, and NUMERIC with a point and no bound with the group: an LP (OPTIMAL with its column scaled) and a MIP.
const char* const kBounded[] = {"t0957_bounded_7170_15396.mps", "t0957_bounded_prod2_7301_3.mps"};

// The values of MILP_LP_COL_SCALE that the tests run at: 0, with MILP_COL_UNIT=0 too, where no tiny column is scaled and
// every model here ends NUMERIC; and the default, with MILP_COL_UNIT not set, as shipped.
const int kScales[] = {0, 2};

Model regression(const std::string& name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// T-0723's six switches at the values of its flip, MILP_LP_BAND_RAY (nullptr: not set, on) and MILP_LP_COL_SCALE, for the
// scope.
// At scale 0 MILP_COL_UNIT is 0 as well: on, it scales the same column before the LP.
struct Group {
  Group(const char* band_ray, int scale) : env("MILP_LP_BAND_RAY", band_ray), col_scale(scale) {
    env.set("MILP_FIXED_LP_SAFE", "2").set("MILP_FIXED_LP_POINT", "1").set("MILP_NUMERIC_RESOLVE", nullptr);
    env.set("MILP_LP_RAY_CONE", nullptr).set("MILP_UNBD_ORIG", nullptr).set("MILP_COL_UNIT", scale == 0 ? "0" : nullptr);
    DualSimplex::set_dual_floor(1);
    DualSimplex::set_ratio_degen(2);
    DualSimplex::set_step_ftran_scale(1);
    DualSimplex::set_refused_bound(3);
    DualSimplex::set_ray_verify(1);
  }
  Group(const Group&) = delete;
  Group& operator=(const Group&) = delete;
  ~Group() {
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_degen(-1);
    DualSimplex::set_step_ftran_scale(-1);
    DualSimplex::set_refused_bound(-1);
    DualSimplex::set_ray_verify(-1);
  }
  milp_test::ScopedEnv env;
  milp_test::ColScale col_scale;
};

SolveResult run(const Model& m, bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.presolve = presolve;
  p.time_limit = 20.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

BandRayCounts since(const BandRayCounts& a) {
  const BandRayCounts b = band_ray_counts();
  return {b.checked - a.checked, b.columns - a.columns,         b.exact - a.exact, b.lps - a.lps,
          b.rays - a.rays,       b.unconfirmed - a.unconfirmed, b.work - a.work};
}

RecessionResult cone_of(const Model& m, bool any_gain) {
  return recession_ray(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub, LpOptions{}, 0, any_gain);
}

Verdict exact_cone_of(const Model& m) {
  return recession_ray_exact(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub).verdict;
}

// The direction that moves the first columns by d, judged exactly over these columns.
Verdict confirm(const Model& m, std::vector<double> d) {
  d.resize(m.obj.size(), 0.0);
  return recession_ray_confirm(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub, d).verdict;
}

// n columns z >= 0 from `first` on, without a cost, in n rows z_k + z_k+1 <= 1.
void add_padding(ModelBuilder& b, Index first, Index n) {
  for (Index k = 0; k < n; ++k) b.add_col("z" + std::to_string(k), 0.0, 0.0, kInf);
  for (Index k = 0; k < n; ++k) {
    const Index s = b.add_row("s" + std::to_string(k), -kInf, 1.0);
    b.add_coef(s, first + k, 1.0);
    b.add_coef(s, first + (k + 1) % n, 1.0);
  }
}

// min -x + (1 - 2^-30) y, x <= y, x, y >= 0: the ray (1, 1) gains 2^-30, by cancellation, so no scaling makes more of it.
Model cancelling(Index n) {
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, 0.0, kInf);
  const Index y = b.add_col("y", 1.0 - std::ldexp(1.0, -30), 0.0, kInf);
  const Index r = b.add_row("r", -kInf, 0.0);
  b.add_coef(r, x, 1.0);
  b.add_coef(r, y, -1.0);
  add_padding(b, y + 1, n);
  return b.build();
}

}  // namespace

// Off, none of them is answered UNBOUNDED and nothing is asked (the fault, which keeps the test of the cure honest); on,
// each is, by the part that it is here for. Where the scaled column is enough, UNBOUNDED at either value and nothing asked.
TEST(band_ray_named_models) {
  for (const RayModel& r : kRays) {
    const Model m = regression(r.file);
    for (const int scale : kScales) {
      const bool needed = scale == 0 || !r.scaled_enough;
      for (const bool presolve : {true, false}) {
        {
          const Group g("0", scale);
          const BandRayCounts c0 = band_ray_counts();
          const SolveResult s = run(m, presolve);
          if (!CHECK(s.status == (needed ? Status::NumericalError : Status::Unbounded) && s.has_solution &&
                     since(c0).checked == 0))
            std::printf("  off, %s, scale %d, presolve %d: %s\n", r.file, scale, presolve, to_string(s.status));
        }
        const Group g(nullptr, scale);
        const BandRayCounts c0 = band_ray_counts();
        const SolveResult s = run(m, presolve);
        const BandRayCounts c = since(c0);
        if (!CHECK(s.status == Status::Unbounded && s.has_solution && s.bound == -kInf && c.checked == needed &&
                   c.columns + c.rays == needed))
          std::printf("  on, %s, scale %d, presolve %d: %s, bound %g\n", r.file, scale, presolve, to_string(s.status), s.bound);
        if (r.file == k8.file) CHECK(c.columns == 1 && c.exact == 0 && c.lps == 0 && c.work == 0);
        if (r.file == k956.file && needed) CHECK(c.exact == 1 && c.rays == 1 && c.work > 0);
      }
    }
  }
}

// The same models maximized: the column and the cone go by the costs of the minimization.
TEST(band_ray_maximize) {
  for (const char* f : {k8.file, k956.file}) {
    Model m = regression(f);
    m.sense = ObjSense::Maximize;
    for (double& c : m.obj) c = 0.0 - c;
    for (const int scale : kScales) {
      const Group g(nullptr, scale);
      const SolveResult s = run(m, true);
      if (!CHECK(s.status == Status::Unbounded && s.bound == kInf))
        std::printf("  %s, scale %d: %s\n", f, scale, to_string(s.status));
    }
  }
}

// A bounded model that ends NUMERIC with a point has been asked for a ray, has none, and stays as it is. With its column
// scaled the LP ends OPTIMAL, at its exact optimum, and is not asked.
TEST(band_ray_bounded_stays_numeric) {
  for (const char* f : kBounded) {
    const Model m = regression(f);
    for (const int scale : kScales) {
      const bool asked = scale == 0 || f == kBounded[1];
      SolveResult off;
      {
        const Group g("0", scale);
        off = run(m, true);
      }
      const Group g(nullptr, scale);
      const BandRayCounts c0 = band_ray_counts();
      const SolveResult s = run(m, true);
      const BandRayCounts c = since(c0);
      if (!CHECK(s.status == (asked ? Status::NumericalError : Status::Optimal) && s.status == off.status && s.x == off.x &&
                 s.bound == off.bound && s.stats.nodes == off.stats.nodes && s.stats.lp_iterations == off.stats.lp_iterations))
        std::printf("  %s, scale %d: %s, off %s\n", f, scale, to_string(s.status), to_string(off.status));
      if (!asked) CHECK_NEAR(s.objective, -17323.251498748363, 1e-6);
      CHECK(c.checked == asked && c.exact == asked && c.columns + c.lps + c.rays == 0);
    }
  }
}

// recession_ray's threshold on the gain is a filter that only this check takes off. A cone too large for exact arithmetic
// goes to that LP, and its ray is confirmed over its own columns. In 1783's cone the LP finds no ray, exact arithmetic does.
TEST(band_ray_large_cone) {
  CHECK(exact_cone_of(regression("t0957_ray_1_1783.mps")) == Verdict::Ray);
  const Model small = cancelling(0), large = cancelling(700);
  CHECK(exact_cone_of(small) == Verdict::Ray && exact_cone_of(large) == Verdict::Undecided);
  CHECK(confirm(large, {1.0, 1.0}) == Verdict::Ray && confirm(large, {1.0}) == Verdict::None);
  for (const Model* m : {&small, &large}) {
    CHECK(cone_of(*m, false).verdict != Verdict::Ray);
    const RecessionResult r = cone_of(*m, true);
    if (CHECK(r.verdict == Verdict::Ray && r.ray.size() == m->obj.size())) CHECK(r.ray[0] > 0.0 && r.ray[0] == r.ray[1]);
  }
  for (const char* f : kBounded) CHECK(cone_of(regression(f), true).verdict != Verdict::Ray);
  for (const int scale : kScales) {
    for (const Model* m : {&small, &large}) {
      const Group g(nullptr, scale);
      const BandRayCounts c0 = band_ray_counts();
      const SolveResult s = run(*m, true);
      const BandRayCounts c = since(c0);
      const long long lps = m == &large;
      if (!CHECK(s.status == Status::Unbounded && c.checked == 1 && c.lps == lps && c.exact == 1 - lps && c.rays == 1 &&
                 c.unconfirmed == 0))
        std::printf("  scale %d: %s; %lld asked, %lld exact, %lld LPs, %lld rays\n", scale, to_string(s.status), c.checked,
                    c.exact, c.lps, c.rays);
    }
  }
}

// Two rows, the second the first times 1 + 1e-9 and rounded: 1.2 x - 2 y >= -1 and = 0. Along the second the first falls by
// 4e-26 of its terms, which bounds the model (at -6.3e16), and the LP over the cone takes that for 0 (its proof holds to 22
// digits). In a cone too large for exact arithmetic (the n rows) the LP's ray is all there is: UNBOUNDED was the wrong
// answer until the ray had to be confirmed exactly over its own two columns.
TEST(band_ray_rounded_copy) {
  const auto copy = [](Index n) {
    ModelBuilder b;
    const Index x = b.add_col("x", 3.0 * (1.0 - std::ldexp(1.0, -30)), 0.0, kInf);
    const Index y = b.add_col("y", -5.0, -kInf, kInf);
    const Index r = b.add_row("r", -1.0, kInf), q = b.add_row("q", 0.0, 0.0);
    b.add_coef(r, x, 1.2);
    b.add_coef(r, y, -2.0);
    b.add_coef(q, x, 1.2000000012);
    b.add_coef(q, y, -2.000000002);
    add_padding(b, y + 1, n);
    return b.build();
  };
  const Model small = copy(0), large = copy(700);
  CHECK(exact_cone_of(small) == Verdict::None && exact_cone_of(large) == Verdict::Undecided);
  CHECK(confirm(large, {1.0, 0.6}) == Verdict::None);
  for (const int scale : kScales) {
    for (const char* band_ray : {static_cast<const char*>(nullptr), "0"}) {
      const Group g(band_ray, scale);
      for (const Model* m : {&small, &large}) {
        const SolveResult s = run(*m, true);
        if (!CHECK(s.status != Status::Unbounded))
          std::printf("  %d rows, scale %d, switch %s\n", m->num_rows(), scale, band_ray ? band_ray : "not set");
      }
    }
  }
}

// A MIP: 8 with its two open columns integer (the ray is a third one), 956 with two boxed columns integer.
TEST(band_ray_mip) {
  for (const auto& [r, a, b] : {std::tuple(k8, 0, 2), std::tuple(k956, 0, 3)}) {
    Model m = regression(r.file);
    m.col_type[a] = m.col_type[b] = VarType::Integer;
    for (const int scale : kScales) {
      const bool needed = scale == 0 || !r.scaled_enough;
      Group g(nullptr, scale);
      g.env.set("MILP_NODE_BAND_RAY", "0");  // else the search may have the ray first
      const BandRayCounts c0 = band_ray_counts();
      SolveResult s = run(m, true);
      const BandRayCounts c = since(c0);
      if (!CHECK(s.status == Status::Unbounded && c.checked == needed && c.columns + c.rays == needed))
        std::printf("  %s, scale %d: %s; %lld asked\n", r.file, scale, to_string(s.status), c.checked);
      g.env.set("MILP_NODE_BAND_RAY", nullptr);
      s = run(m, true);
      CHECK(s.status == Status::Unbounded);
    }
  }
}

namespace {

SolveResult run_nodes(const Model& m, bool presolve, long long node_limit, int threads = 1, bool deterministic = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.presolve = presolve;
  p.time_limit = 20.0;
  p.node_limit = node_limit;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

NodeBandRayCounts since(const NodeBandRayCounts& a) {
  const NodeBandRayCounts b = node_band_ray_counts();
  return {b.nodes - a.nodes, b.failed - a.failed, b.sub_nodes - a.sub_nodes, b.asked - a.asked,
          b.rays - a.rays,   b.stops - a.stops,   b.work - a.work};
}

// cancelling(n) with x (bit 1) and y (bit 2) integer.
Model cancelling_mip(Index n, int which) {
  Model m = cancelling(n);
  for (int k = 0; k < 2; ++k)
    if (which >> k & 1) m.col_type[k] = VarType::Integer;
  return m;
}

// The rounded copy: bounded, and every LP of its search ends in the band, with x integer beyond every split of x too.
ModelBuilder rounded_copy() {
  ModelBuilder b;
  const Index x = b.add_col("x", 3.0 * (1.0 - std::ldexp(1.0, -30)), 0.0, kInf), y = b.add_col("y", -5.0, -kInf, kInf);
  const Index r = b.add_row("r", -1.0, kInf), q = b.add_row("q", 0.0, 0.0);
  b.add_coef(r, x, 1.2);
  b.add_coef(r, y, -2.0);
  b.add_coef(q, x, 1.2000000012);
  b.add_coef(q, y, -2.000000002);
  return b;
}

void print(const char* what, const SolveResult& s, const NodeBandRayCounts& c) {
  std::printf("  %s: %s, bound %g, %lld nodes; %lld without a bound (%lld failed), %lld asked, %lld rays, %lld stops\n", what,
              to_string(s.status), s.bound, s.stats.nodes, c.nodes, c.failed, c.asked, c.rays, c.stops);
}

}  // namespace

// The fault: off, the search branches on the ray until its limit (here of nodes), and nothing is asked. On, it asks once
// at its first such node: UNBOUNDED at a point, whichever of the ray's columns is integer.
TEST(node_band_ray_small) {
  for (const int which : {1, 2, 3}) {
    const Model m = cancelling_mip(0, which);
    for (const int scale : kScales) {
      for (const bool presolve : {true, false}) {
        {  // off
          Group g(nullptr, scale);
          g.env.set("MILP_NODE_BAND_RAY", "0");
          const NodeBandRayCounts c0 = node_band_ray_counts();
          const SolveResult s = run_nodes(m, presolve, 300);
          const NodeBandRayCounts c = since(c0);
          if (!CHECK(s.status == Status::NodeLimit && s.bound == -kInf && c.nodes > 100 && c.asked + c.rays + c.stops == 0))
            print("off", s, c);
        }
        Group g(nullptr, scale);
        g.env.set("MILP_NODE_BAND_RAY", nullptr);
        const NodeBandRayCounts c0 = node_band_ray_counts();
        const SolveResult s = run_nodes(m, presolve, 300);
        const NodeBandRayCounts c = since(c0);
        if (!CHECK(s.status == Status::Unbounded && s.has_solution && s.bound == -kInf && s.stats.nodes <= 2 && c.nodes == 1 &&
                   c.asked == 1 && c.rays == 1 && c.stops == 0))
          print("on", s, c);
      }
    }
  }
}

// More threads, in both modes: the question is asked at the root, so the answer is the same.
TEST(node_band_ray_threads) {
  const Model m = cancelling_mip(0, 3);
  Group g(nullptr, 2);
  g.env.set("MILP_NODE_BAND_RAY", nullptr);
  for (const bool deterministic : {true, false}) {
    const NodeBandRayCounts c0 = node_band_ray_counts();
    const SolveResult s = run_nodes(m, true, -1, 3, deterministic);
    const NodeBandRayCounts c = since(c0);
    if (!CHECK(s.status == Status::Unbounded && s.has_solution && s.bound == -kInf && c.asked >= 1 && c.rays >= 1 && c.stops == 0))
      print(deterministic ? "deterministic" : "opportunistic", s, c);
  }
}

// On this ray the node's LP fails ("unverified infeasibility proof") at the root and at every child beyond the split
// (ratio 7231 #18659 of tools/adversary, x2 integer): the node is branched without it, and the same question ends it.
TEST(node_band_ray_failed_lp) {
  ModelBuilder b;
  const Index x0 = b.add_col("x0", 0.0, 0.0, kInf);
  const Index x1 = b.add_col("x1", -std::ldexp(1.0, -21), -12.0, 0.0);
  const Index x2 = b.add_col("x2", 3.0 * std::ldexp(1.0, -20), -kInf, 0.0);
  const Index r0 = b.add_row("r0", -16384.0, kInf), r1 = b.add_row("r1", -32.0, kInf), r2 = b.add_row("r2", -kInf, 1024.0);
  b.add_coef(r0, x0, 3.0 * std::ldexp(1.0, -18));
  b.add_coef(r1, x0, 3.0 * std::ldexp(1.0, -15));
  b.add_coef(r2, x0, -48.0);
  b.add_coef(r0, x1, -80.0);
  b.add_coef(r1, x1, -4096.0);
  b.add_coef(r2, x1, 40960.0);
  b.add_coef(r0, x2, -std::ldexp(1.0, -13));
  b.add_coef(r1, x2, 327680.0);
  b.add_coef(r2, x2, -512.0);
  Model m = b.build();
  m.col_type[x2] = VarType::Integer;
  CHECK(exact_cone_of(m) == Verdict::Ray);
  for (const bool presolve : {true, false}) {
    for (const bool on : {false, true}) {
      Group g(nullptr, 2);
      g.env.set("MILP_NODE_BAND_RAY", on ? nullptr : "0");
      const NodeBandRayCounts c0 = node_band_ray_counts();
      const SolveResult s = run_nodes(m, presolve, 1000);
      const NodeBandRayCounts c = since(c0);
      if (!CHECK(on ? s.status == Status::Unbounded && s.has_solution && c.asked == 1 && c.rays == 1
                    : s.status == Status::NodeLimit && c.failed > 100 && c.asked == 0))
        print(on ? "failed LP, on" : "failed LP, off", s, c);
    }
  }
}

// A bounded model whose root LP ends in the band and whose LPs then fail at more than 100 nodes, no ray: the search ends by
// itself (367 nodes), and the switch must not end it before. Only nodes with an LP in the band count for the stop.
TEST(node_band_ray_failed_lps_do_not_stop) {
  const Model m = regression("t0984_flip_7230_17837.mps");
  CHECK(exact_cone_of(m) == Verdict::None);
  for (const bool presolve : {true, false}) {
    for (const bool on : {false, true}) {
      Group g(nullptr, 2);
      g.env.set("MILP_NODE_BAND_RAY", on ? nullptr : "0");
      const NodeBandRayCounts c0 = node_band_ray_counts();
      const SolveResult s = run_nodes(m, presolve, 5000);
      const NodeBandRayCounts c = since(c0);
      if (!CHECK(s.status == Status::Optimal && c.failed > 100 && c.nodes > c.failed && c.asked == (on ? 1 : 0) &&
                 c.rays + c.stops == 0))
        print(on ? "failed LPs, on" : "failed LPs, off", s, c);
    }
  }
}

// A cone too large for exact arithmetic: the ray is that of its LP, confirmed over its own two columns, in the search's
// problem and again in the model before presolve (MILP_UNBD_ORIG), whose LP looks for a ray of any gain then.
TEST(node_band_ray_large_cone) {
  const Model m = cancelling_mip(700, 1);
  for (const int scale : kScales) {
    for (const bool presolve : {true, false}) {
      Group g(nullptr, scale);
      g.env.set("MILP_NODE_BAND_RAY", nullptr);
      const NodeBandRayCounts c0 = node_band_ray_counts();
      const UnboundedOriginalCounts u0 = unbounded_original_counts();
      const SolveResult s = run_nodes(m, presolve, 300);
      const NodeBandRayCounts c = since(c0);
      if (!CHECK(s.status == Status::Unbounded && s.has_solution && c.asked == 1 && c.rays == 1 &&
                 unbounded_original_counts().again == u0.again))
        print("large cone", s, c);
    }
  }
}

// Bounded models. The rounded copy of band_ray_rounded_copy with x integer: every LP lies in the band, the exact cone has
// no ray, and the search ends NUMERIC once it has split x 100 times upward on one path; no bound is claimed. The ray closed
// by a bound at 1e15: the LP's bound is proven, nothing is asked and the answer is the same.
TEST(node_band_ray_bounded) {
  Model copy = rounded_copy().build();
  copy.col_type[0] = VarType::Integer;
  CHECK(exact_cone_of(copy) == Verdict::None);
  Model closed = cancelling_mip(0, 3);
  closed.col_ub[0] = 1e15;
  for (const int scale : kScales) {
    for (const bool presolve : {true, false}) {
      Group g(nullptr, scale);
      g.env.set("MILP_NODE_BAND_RAY", nullptr);
      NodeBandRayCounts c0 = node_band_ray_counts();
      SolveResult s = run_nodes(copy, presolve, 1000);
      NodeBandRayCounts c = since(c0);
      if (!CHECK(s.status == Status::NumericalError && s.bound == -kInf && s.stats.nodes < 1000 && c.nodes >= 100 &&
                 c.asked == 1 && c.rays == 0 && c.stops == 1))
        print("rounded copy", s, c);
      c0 = node_band_ray_counts();
      s = run_nodes(closed, presolve, 1000);
      c = since(c0);
      if (!CHECK(s.status == Status::Optimal && c.nodes + c.asked == 0)) print("closed", s, c);
    }
  }
}

// The same end at deterministic mode's round barrier (2 threads and more), where no node decides.
TEST(node_band_ray_barrier) {
  Model copy = rounded_copy().build();
  copy.col_type[0] = VarType::Integer;
  for (const int threads : {2, 4}) {
    Group g(nullptr, 2);
    g.env.set("MILP_NODE_BAND_RAY", nullptr);
    const NodeBandRayCounts c0 = node_band_ray_counts();
    const SolveResult s = run_nodes(copy, true, 5000, threads);
    const NodeBandRayCounts c = since(c0);
    if (!CHECK(s.status == Status::NumericalError && s.bound == -kInf && s.stats.nodes < 5000 && c.asked == 1 && c.stops == 1))
      print("barrier", s, c);
  }
}

// Beside the rounded copy, x continuous, binaries in one equation without a solution: over 100 nodes in the band, and the
// tree ends by itself. The switch leaves the answer and the nodes as they are, also at the barrier of the round that ends it.
// 14 binaries: about 1,000 nodes in the band at each number of threads. 12: 193 at 2 threads and at 4, the 100th of them in
// the round that ends the search; at 1 thread 106 on arm64 and 92 on x86-64, too close to 100 to be tested there.
TEST(node_band_ray_finite_tree) {
  struct Tree {
    double sum;
    std::vector<double> a;
    std::vector<int> threads;
  };
  const Tree trees[] = {
      {423528.0,
       {26970, 46940, 67206, 56217, 58037, 33884, 91152, 98267, 68162, 74015, 55668, 50857, 29668, 90031},
       {1, 2, 4}},
      {380724.0, {88567, 46052, 93036, 36612, 23524, 83706, 34476, 70855, 49335, 84294, 52638, 98338}, {2, 4}}};
  for (const Tree& tree : trees) {
    ModelBuilder b = rounded_copy();
    const Index k = b.add_row("k", tree.sum, tree.sum);
    for (const double a : tree.a) b.add_coef(k, b.add_col("b" + std::to_string(int(a)), 0.0, 0.0, 1.0, VarType::Integer), a);
    const Model m = b.build();
    for (const int threads : tree.threads) {
      for (const bool presolve : {true, false}) {
        Group g(nullptr, 2);
        g.env.set("MILP_NODE_BAND_RAY", "0");
        const SolveResult off = run_nodes(m, presolve, 5000, threads);
        g.env.set("MILP_NODE_BAND_RAY", nullptr);
        const NodeBandRayCounts c0 = node_band_ray_counts();
        const SolveResult on = run_nodes(m, presolve, 5000, threads);
        const NodeBandRayCounts c = since(c0);
        if (!CHECK(off.status == Status::Infeasible && on.status == Status::Infeasible && on.stats.nodes == off.stats.nodes &&
                   c.nodes - c.failed > 100 && c.asked == 1 && c.stops == 0))
          print("finite tree", on, c);
      }
    }
  }
}

// Beside the rounded copy, x continuous, a climb with an end: a - z must lie strictly between 0 and 1, a and z integer and at
// most U, which only two rows together say (no bound propagation sees it). The search splits them step by step to U, every
// LP in the band. Past 100 splits of one column the LP has no point far beyond, so the search goes on to INFEASIBLE.
// With MILP_CUT_OFF_KEEP (on since T-1389) the root's cuts that prove it infeasible stay and there is no climb: off here.
TEST(node_band_ray_climb) {
  const milp_test::ScopedSwitch keep_off(OnceSwitch::CutOffKeep, 0.0);
  for (const double u : {50.0, 150.0, 400.0, 2000.0}) {
    ModelBuilder b = rounded_copy();
    const Index a = b.add_col("a", 0.0, 0.0, kInf, VarType::Integer), z = b.add_col("z", 0.0, -kInf, kInf, VarType::Integer);
    const Index s = b.add_col("s", 0.0, 0.0, kInf), t = b.add_col("t", 0.0, -kInf, kInf);
    const Index w1 = b.add_col("w1", 0.0, -kInf, kInf), w2 = b.add_col("w2", 0.0, -kInf, kInf);
    int rows = 0;
    const auto row = [&](double lo, double hi, std::initializer_list<std::pair<Index, double>> terms) {
      const Index r = b.add_row("c" + std::to_string(rows++), lo, hi);
      for (const auto& [j, v] : terms) b.add_coef(r, j, v);
    };
    row(0.0, kInf, {{a, 1.0}, {z, -1.0}, {s, -1.0}});
    row(-kInf, 1.0, {{a, 1.0}, {z, -1.0}, {s, 1.0}});
    row(0.3, kInf, {{s, 1.0}, {t, 1.0}});
    row(0.3, kInf, {{s, 1.0}, {t, -1.0}});
    for (const Index v : {a, z})
      for (const double p : {1.0, -1.0})
        for (const double q : {1.0, -1.0}) row(-kInf, u, {{v, 1.0}, {w1, p}, {w2, q}});
    const Model m = b.build();
    for (const int threads : {1, 2, 4}) {
      if (u > 1000.0 && threads > 1) continue;  // 7981 nodes: seconds
      for (const bool presolve : {true, false}) {
        Group g(nullptr, 2);
        g.env.set("MILP_NODE_BAND_RAY", "0");
        const SolveResult off = run_nodes(m, presolve, 20000, threads);
        g.env.set("MILP_NODE_BAND_RAY", nullptr);
        const NodeBandRayCounts c0 = node_band_ray_counts();
        const SolveResult on = run_nodes(m, presolve, 20000, threads);
        const NodeBandRayCounts c = since(c0);
        if (!CHECK(off.status == Status::Infeasible && on.status == Status::Infeasible && on.stats.nodes == off.stats.nodes &&
                   c.nodes - c.failed > u && c.stops == 0))
          print("climb", on, c);
      }
    }
  }
}

// A ray, but no point: 6 a + 10 b + 15 c = 29 has none in whole numbers >= 0, and its LP has. No UNBOUNDED without a point.
TEST(node_band_ray_no_point) {
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, 0.0, kInf), y = b.add_col("y", 1.0 - std::ldexp(1.0, -30), 0.0, kInf);
  const Index r = b.add_row("r", -kInf, 0.0), k = b.add_row("k", 29.0, 29.0);
  b.add_coef(r, x, 1.0);
  b.add_coef(r, y, -1.0);
  for (const double a : {6.0, 10.0, 15.0}) b.add_coef(k, b.add_col("a" + std::to_string(int(a)), 0.0, 0.0, 10.0), a);
  Model m = b.build();
  for (const Index j : {0, 2, 3, 4}) m.col_type[j] = VarType::Integer;
  for (const bool presolve : {true, false}) {
    Group g(nullptr, 2);
    g.env.set("MILP_NODE_BAND_RAY", nullptr);
    const NodeBandRayCounts c0 = node_band_ray_counts();
    const SolveResult s = run_nodes(m, presolve, 1000);
    if (!CHECK((s.status == Status::InfeasibleOrUnbounded || s.status == Status::Infeasible) && !s.has_solution))
      print("no point", s, since(c0));
  }
}

// The named models with a column of the ray integer: off, 956 (its column not scaled) is one that branches to the limit.
// Not covered: 8858. Its LPs claim a finite bound (-20739.4, the open column's reduced cost of 1.7e-10 charged as zero),
// with MILP_LP_REFUSED_BOUND and without, so no node is without a bound, and the search branches at that one.
TEST(node_band_ray_named_models) {
  for (const RayModel& r : kRays) {
    for (int column = 0; column < 2; ++column) {
      Model m = regression(r.file);
      std::vector<Index> on_ray;
      const RecessionResult e = recession_ray_exact(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      if (!CHECK(e.verdict == Verdict::Ray)) continue;
      for (Index j = 0; j < static_cast<Index>(e.ray.size()); ++j)
        if (e.ray[j] != 0.0) on_ray.push_back(j);
      if (column >= static_cast<int>(on_ray.size())) continue;
      m.col_type[on_ray[column]] = VarType::Integer;
      for (const int scale : kScales) {
        Group g("1", scale);
        g.env.set("MILP_NODE_BAND_RAY", nullptr);
        const NodeBandRayCounts c0 = node_band_ray_counts();
        const SolveResult s = run_nodes(m, true, 2000);
        const bool finite = std::string(r.file) == "t0957_ray_11_8858.mps";
        if (!CHECK(finite ? s.status != Status::Optimal && since(c0).nodes == 0 : s.status == Status::Unbounded)) {
          std::printf("  %s, column %d, scale %d", r.file, on_ray[column], scale);
          print("", s, since(c0));
        }
      }
    }
  }
}
