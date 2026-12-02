// Regression tests for wrong answers found by fuzzing: one small model each under tests/data/regression/,
// solved in every mode against its known optimum, plus a check of the step that went wrong.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

}  // namespace

// Fuzz case 2419 (T-0024): cut probing on x7 = 0 (infeasible, not proved by the propagator) drives the lower bounds
// of x3 and x6 up to 6e307. The variable bound x3 >= 6e307 - 6e307 x7 stored from it made the aggregated knapsack
// cover lose the row's other terms (capacity 2.04 instead of 6.055) and cut off the optimum 21.1 (23.0333 without
// presolve up to v0.13.0). With and without presolve, 1 and 2 threads, opportunistic and deterministic.
TEST(regression_case2419_optimum) {
  const Model m = read_regression("case2419.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = 1024;
        const SolveResult r = solve(m, params);
        CHECK(r.status == Status::Optimal);
        if (!CHECK_NEAR(r.objective, 21.1, 1e-6)) {
          std::printf("  presolve %d, %d threads, deterministic %d: %.10g\n", presolve, threads, det, r.objective);
        }
      }
    }
  }
}

// The derived bounds of the cut data store (implied variable bounds, probing's implications) on case 2419: within
// +-1e9 (the cuts' double arithmetic cannot carry 6e307) and satisfied by the optimum.
TEST(regression_case2419_probe_derived_bounds) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(read_regression("case2419.mps"), &p));
  CutData d;
  d.build(p);
  d.probe(p, nullptr, 1000000);
  // The optimum in the model's column order x7 x6 x5 x4 x3 x2 x1.
  const std::vector<double> opt = {1.0, 1.35, 10.0, 0.0, 0.35, 0.0, 1.0};
  REQUIRE(p.num_cols() == static_cast<Index>(opt.size()));
  int stored = 0, bad = 0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (int side = 0; side < 2; ++side) {
      for (const VarBound& vb : side ? d.vlb[j] : d.vub[j]) {
        ++stored;
        const double v0 = vb.constant, v1 = vb.constant + vb.coef, at = vb.constant + vb.coef * opt[vb.y];
        bad += !(std::abs(v0) <= 1e9 && std::abs(v1) <= 1e9);
        bad += side ? opt[j] < at - 1e-6 : opt[j] > at + 1e-6;
      }
    }
  }
  for (const ProbeImplication& im : d.probe_imps) {
    ++stored;
    const double at = im.v0 + (im.v1 - im.v0) * opt[im.y];
    bad += !(std::abs(im.v0) <= 1e9 && std::abs(im.v1) <= 1e9);
    bad += im.upper ? opt[im.x] > at + 1e-6 : opt[im.x] < at - 1e-6;
  }
  std::printf("  case 2419: %d derived bounds stored\n", stored);
  CHECK_EQ(bad, 0);
}
