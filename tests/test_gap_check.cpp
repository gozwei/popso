// T-0707 (solver/gap_check.hpp): OPTIMAL with the requested gap left open is flagged; status and answer stay.
#include <cmath>
#include <limits>
#include <string>

#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolveResult optimal(const Model& m, double objective, double bound) {
  SolveResult r;
  r.status = Status::Optimal;
  r.has_solution = true;
  r.objective = objective;
  r.bound = bound;
  r.x.assign(static_cast<size_t>(m.num_cols()), 0.0);
  return r;
}

SolverParams gaps(double rel, double abs = 1e-10) {
  SolverParams p;
  p.verbosity = 0;
  p.mip_rel_gap = rel;
  p.mip_abs_gap = abs;
  return p;
}

}  // namespace

TEST(gap_open_against_the_requested_gap) {
  const Model m = read_lp_string("Minimize\n obj: x\nSubject To\n c: x >= 0\nEnd\n");
  // binkar10_1's numbers: 9.6e-6.
  const SolveResult r = optimal(m, 6742.200024, 6742.134998);
  CHECK(gap_left_open(m, gaps(1e-6), r));
  CHECK(!gap_left_open(m, gaps(1e-5), r));
  CHECK(!gap_left_open(m, gaps(1e-4), r));
  CHECK(!gap_left_open(m, gaps(1e-6, 0.1), r));  // the absolute gap allows it
  CHECK(std::abs(relative_gap(r) - 9.6446e-6) < 1e-9);
  // The solver's own closing margin, also at a requested gap of 0.
  CHECK(!gap_left_open(m, gaps(0.0), optimal(m, 1000.0, 1000.0 - 5e-7)));
  CHECK(gap_left_open(m, gaps(0.0), optimal(m, 1000.0, 1000.0 - 5e-6)));
  CHECK(!gap_left_open(m, gaps(0.0), optimal(m, 0.0, -5e-10)));
  // A bound beyond the objective is no open gap; a missing one is.
  CHECK(!gap_left_open(m, gaps(1e-6), optimal(m, 10.0, 11.0)));
  CHECK(gap_left_open(m, gaps(1e-6), optimal(m, 10.0, -kInf)));
  CHECK(gap_left_open(m, gaps(1e-6), optimal(m, 10.0, std::numeric_limits<double>::quiet_NaN())));
}

// MILP_MIQP_GAP_BOUND=1 (T-1402): a difference within the absolute gap is a gap of 0, for a quadratic objective with integer
// columns. QPLIB_10069's numbers: 56% for an objective of 0 and a bound of -5.6e-11.
TEST(gap_within_the_absolute_gap_reads_zero) {
  const Model q = read_lp_string("Minimize\n obj: [ 2 x ^2 ] / 2\nSubject To\n c: x >= 0\nGeneral\n x\nEnd\n");
  const Model lin = read_lp_string("Minimize\n obj: x\nSubject To\n c: x >= 0\nGeneral\n x\nEnd\n");
  auto shown = [](const Model& m, const char* on, double objective, double bound) {
    milp_test::ScopedEnv env("MILP_MIQP_GAP_BOUND", on);
    SolveResult r = optimal(m, objective, bound);
    gap_report(m, gaps(1e-4), r);
    CHECK(!r.gap_open);
    return relative_gap(r);
  };
  CHECK(std::abs(shown(q, nullptr, 0.0, -5.6e-11) - 0.56) < 1e-9);
  CHECK(shown(q, "1", 0.0, -5.6e-11) == 0.0);
  CHECK(shown(q, "1", 0.0, -5e-10) > 1.0);         // above the absolute gap
  CHECK(shown(q, "1", 1000.0, 999.95) > 4e-5);     // a real gap is shown
  CHECK(shown(lin, "1", 0.0, -5.6e-11) > 0.5);     // other models: as without the switch
}

TEST(gap_open_sense_and_status) {
  const Model mx = read_lp_string("Maximize\n obj: x\nSubject To\n c: x <= 9\nEnd\n");
  CHECK(gap_left_open(mx, gaps(1e-6), optimal(mx, 10.0, 10.1)));
  CHECK(!gap_left_open(mx, gaps(1e-6), optimal(mx, 10.0, 9.9)));
  const Model m = read_lp_string("Minimize\n obj: x\nSubject To\n c: x >= 0\nEnd\n");
  SolveResult r = optimal(m, 10.0, 9.0);
  for (const Status s : {Status::TimeLimit, Status::NodeLimit, Status::NumericalError, Status::Interrupted}) {
    r.status = s;
    CHECK(!gap_left_open(m, gaps(1e-6), r));
  }
  r.status = Status::Optimal;
  r.has_solution = false;
  CHECK(!gap_left_open(m, gaps(1e-6), r));
}

// The report sets and clears the flag and nothing else.
TEST(gap_report_keeps_the_answer) {
  const Model m = read_lp_string("Minimize\n obj: x\nSubject To\n c: x >= 0\nEnd\n");
  SolveResult r = optimal(m, 10.0, 9.0);
  gap_report(m, gaps(1e-6), r);
  CHECK(r.gap_open);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, 10.0);
  CHECK_EQ(r.bound, 9.0);
  gap_report(m, gaps(0.2), r);
  CHECK(!r.gap_open);
}

// The whole solve: the final polish moves this model's objective by 0.0167 (-235.0709 to -235.0541).
TEST(gap_open_after_a_solve) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0162_tight_row683.mps");
  for (const double g : {1e-6, 1e-2}) {
    SolverParams p = gaps(g);
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60;
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal);
    CHECK_EQ(r.gap_open, relative_gap(r) > g);
    if (g == 1e-2) CHECK(!r.gap_open);
  }
}
