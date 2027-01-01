// MILP_BINARY_BOUNDS (on by default since T-1389): the square of a column is the column itself only where its bounds are
// within 0..1; its type Binary alone does not say so. The bound setter's half of the switch is tested in
// c_api/test_c_api.c.

#include <string>

#include "milp/core/model.hpp"
#include "milp/solver/solver.hpp"
#include "milp/solver/square_terms.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// min x^2 + c x - z, x + z <= 9, z in 0..1; x a Binary column with other bounds, as no reader or setter should leave it.
Model square_model(double c, double lb, double ub) {
  ModelBuilder b;
  const Index x = b.add_col("x", c, 0.0, 1.0, VarType::Binary);
  const Index z = b.add_col("z", -1.0, 0.0, 1.0, VarType::Binary);
  const Index r = b.add_row("r", -kInf, 9.0);
  b.add_coef(r, x, 1.0);
  b.add_coef(r, z, 1.0);
  Model m = b.build();
  m.add_q(x, x, 2.0);
  m.col_lb[static_cast<size_t>(x)] = lb;
  m.col_ub[static_cast<size_t>(x)] = ub;
  return m;
}

SolveResult run(const Model& m, bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.presolve = presolve;
  return solve(m, p);
}

}  // namespace

TEST(binary_bounds_square_reads_the_bounds) {
  struct Case {
    double c, lb, ub, objective;
  };
  // x = 3 or 4 (as a square: x = 5, -11; cut to 0..1: -7); x = -2 (as a square: x = -3); x = 2, fixed; x = 1.
  const Case cases[] = {{-7.0, 0.0, 5.0, -13.0}, {4.0, -3.0, 1.0, -5.0}, {-7.0, 2.0, 2.0, -11.0}, {-7.0, 0.0, 1.0, -7.0}};
  const milp_test::ScopedEnv env("MILP_BINARY_BOUNDS", "1");
  for (const Case& c : cases) {
    for (const bool presolve : {true, false}) {
      const SolveResult s = run(square_model(c.c, c.lb, c.ub), presolve);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, c.objective, 1e-6);
    }
  }
}

TEST(binary_bounds_square_terms) {
  const Model wide = square_model(-7.0, 0.0, 5.0), unit = square_model(-7.0, 0.0, 1.0);
  for (const char* v : {static_cast<const char*>(nullptr), "0", "1"}) {
    const milp_test::ScopedEnv env("MILP_BINARY_BOUNDS", v);
    const bool on = !v || std::string(v) == "1";
    SquareTerms sq;
    CHECK(sq.init(wide, 25));
    CHECK_EQ(sq.num_general(), on ? 1u : 0u);  // off: x^2 taken as x, the fault
    CHECK(sq.init(unit, 25));
    CHECK_EQ(sq.num_general(), 0u);  // a true binary has no tangent rows either way
  }
}
