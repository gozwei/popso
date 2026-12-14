// T-0352: MILP_MIR_CANCEL (mir.cpp, cancel_env; on by default since T-0469). c-MIR relaxes away an integer coefficient that is
// cancellation residue (|a_j| <= rel times the largest term summed into it) instead of rounding it into a cut.
// The model is the RENS sub-MIP of search fuzz symmetric 1880003 #8000 (T-0351): the case's model with the five RENS
// fixings as fixed bounds, solved alone without presolve, so the fixed columns stay in the rows and row load1 keeps 3
// entries. A variable bound derived from load1 (the implied-VB store with MILP_IMPLBD_MARGIN on; probing's with the
// store off) is substituted back into load1: x0_1's coefficient is 4.6e-6 out of terms of 1.287e5, beta 4.5e-6, and
// MIR made 0.6079 x0_1 <= 1e-10 of them, cutting the optimum (x0_1 = 1, objective -23.5) by 0.61. The root LP bound
// after cuts became -21.5. The answer stayed -23.5 only because a heuristic found it before the root closed.
// Off: the bound is printed (-21.5). On: the root bound after cuts stays at or below the optimum and the residue is
// relaxed (counted).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

// Restores the switches' test overrides to the environment.
struct CancelOverrides {
  ~CancelOverrides() {
    set_mir_cancel(-1.0);
    set_implbd_margin(-1);
  }
};

}  // namespace

TEST(cuts_mir_cancel_sub8000) {
  const Model m = read_mps(regression_file("t0352_sub8000.mps"));
  // The planted optimum (the fuzz's point, in the model's columns) and its objective.
  std::vector<double> xs;
  {
    std::ifstream in(regression_file("t0352_sub8000.sol"));
    double v;
    while (in >> v) xs.push_back(v);
  }
  if (!CHECK_EQ(xs.size(), m.obj.size())) return;
  double opt = m.obj_offset;
  for (size_t j = 0; j < xs.size(); ++j) opt += m.obj[j] * xs[j];
  CHECK(std::abs(opt - (-23.5)) <= 1e-9);
  CancelOverrides restore;
  // Both variable-bound sources: the implied-VB store with MILP_IMPLBD_MARGIN on (the fuzz's case: x0_1's residue
  // 3.6e-11 of its terms), and probing's with the store off and the margin off (8.3e-12; the cut cuts the optimum by
  // 0.56).
  for (int source = 0; source < 2; ++source) {
    milp_test::ScopedEnv env;
    if (source == 1) env.set("MILP_NO_IMPLIED_VB", "1");
    set_implbd_margin(source == 0 ? 1 : 0);
    for (int mode = 0; mode < 2; ++mode) {
      set_mir_cancel(mode ? 1e-9 : 0.0);
      long long relaxed0 = 0, given_up0 = 0, relaxed1 = 0, given_up1 = 0;
      mir_cancel_counts(&relaxed0, &given_up0);
      SolverParams prm;
      prm.verbosity = 0;
      prm.threads = 1;
      prm.presolve = false;
      prm.deterministic = true;
      prm.time_limit = 60.0;
      prm.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, prm);
      mir_cancel_counts(&relaxed1, &given_up1);
      std::printf("  %s, MILP_MIR_CANCEL %s: %s, objective %.10g, root bound after cuts %.10g (optimum %.10g); %lld "
                  "integer coefficients relaxed, %lld transformations given up\n",
                  source == 0 ? "implied-VB store, margin on" : "probing VBs, margin off", mode ? "1e-9" : "off",
                  to_string(r.status), r.objective, r.stats.root_bound, opt, relaxed1 - relaxed0, given_up1 - given_up0);
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective - opt) <= 1e-6);
      if (mode == 0) {
        CHECK_EQ(relaxed1, relaxed0);  // off: nothing relaxed
        continue;
      }
      CHECK(r.stats.root_bound <= opt + 1e-6);
      CHECK(relaxed1 > relaxed0);
    }
  }
}

// T-0469: the default is on. Two models of the presolve fuzz's probing_equivalence family whose default solve answered
// wrong: a variable bound that cut probing had read from the row `link` was substituted back into it, v's coefficient
// came out as residue (1.08e-6 from terms of 55796.56) and the cut said 0.566 v <= 1e-10 where the optimum has v = 1.
// - t0469_probing437 (4230001 #437, T-0466): 92.8508 for 54.8914 (v = b = 1, w = 0).
// - t0469_probing1411 (T-0423's default seed #1411): 253.7008 for 149.4845 (v = b = 1, w = 0), with MILP_PROBE_CARRY=1,
//   whose presolve makes the row that the cut needs.
// The answers without the rule are printed only: they hang on the last bits.
TEST(cuts_mir_cancel_probing_models) {
  struct Case {
    const char* file;
    const char* probe_carry;
    double opt;
  };
  const Case cases[] = {{"t0469_probing437.mps", nullptr, 54.891435471}, {"t0469_probing1411.mps", "1", 149.4845221}};
  CancelOverrides restore;
  const char* v = std::getenv("MILP_MIR_CANCEL");
  if (!v || !*v) CHECK_EQ(mir_cancel_rel(), 1e-9);  // the default
  for (const Case& c : cases) {
    const Model m = read_mps(regression_file(c.file));
    milp_test::ScopedEnv env;
    if (c.probe_carry) env.set("MILP_PROBE_CARRY", c.probe_carry);
    for (int mode = 0; mode < 2; ++mode) {
      set_mir_cancel(mode ? 1.0 : 0.0);
      for (int threads : {1, 4}) {
        for (bool det : {false, true}) {
          SolverParams prm;
          prm.verbosity = 0;
          prm.threads = threads;
          prm.deterministic = det;
          prm.time_limit = 60.0;
          prm.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, prm);
          std::printf("  %s, MILP_MIR_CANCEL %s, %d threads%s: %s, objective %.10g (optimum %.10g)\n", c.file,
                      mode ? "on" : "off", threads, det ? ", deterministic" : "", to_string(r.status), r.objective, c.opt);
          if (mode == 0) continue;
          CHECK(r.status == Status::Optimal);
          CHECK(std::abs(r.objective - c.opt) <= 1e-5 * c.opt);
        }
      }
    }
  }
}
