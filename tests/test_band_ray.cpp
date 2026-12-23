// MILP_LP_BAND_RAY (T-0957; off by default): a model whose every improving ray gains less than the dual tolerance per unit
// of its largest entry is unbounded, and no ray test of the LP says so. With T-0723's group of LP switches such a solve
// ends NUMERIC with a point; the switch asks the model itself for a ray there. The models are the adversary's (family ratio, by
// seed and index), each unbounded or bounded in exact arithmetic.
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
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

// T-0723's six switches at the values of its flip, MILP_LP_BAND_RAY (nullptr: not set) and MILP_LP_COL_SCALE, for the scope.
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
        for (const char* off : {static_cast<const char*>(nullptr), "0"}) {
          const Group g(off, scale);
          const BandRayCounts c0 = band_ray_counts();
          const SolveResult s = run(m, presolve);
          if (!CHECK(s.status == (needed ? Status::NumericalError : Status::Unbounded) && s.has_solution &&
                     since(c0).checked == 0))
            std::printf("  off, %s, scale %d, presolve %d: %s\n", r.file, scale, presolve, to_string(s.status));
        }
        const Group g("1", scale);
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
      const Group g("1", scale);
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
        const Group g(nullptr, scale);
        off = run(m, true);
      }
      const Group g("1", scale);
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
      const Group g("1", scale);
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
    for (const char* band_ray : {static_cast<const char*>(nullptr), "1"}) {
      const Group g(band_ray, scale);
      for (const Model* m : {&small, &large}) {
        const SolveResult s = run(*m, true);
        if (!CHECK(s.status != Status::Unbounded))
          std::printf("  %d rows, scale %d, switch %s\n", m->num_rows(), scale, band_ray ? band_ray : "off");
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
      const Group g("1", scale);
      const BandRayCounts c0 = band_ray_counts();
      const SolveResult s = run(m, true);
      const BandRayCounts c = since(c0);
      if (!CHECK(s.status == Status::Unbounded && c.checked == needed && c.columns + c.rays == needed))
        std::printf("  %s, scale %d: %s; %lld asked\n", r.file, scale, to_string(s.status), c.checked);
    }
  }
}
