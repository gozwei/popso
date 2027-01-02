#pragma once
// The nonconvex route's fix-and-solve heuristic (solver.cpp, solve_spatial) under MILP_QUAD_FIX_WORK, counted over the
// process: for tests.

namespace milp {

struct FixSolveCounts {
  long long runs = 0;    // heuristics run with the switch at 1 or more
  long long work = 0;    // their Work, the conic and QP kernels' included
  long long solves = 0;  // the models they solved: the relaxation, and those with the cover fixed
  long long points = 0;  // the heuristics that ended with a feasible point
  long long first = 0;   // the last one's Work in its first solve, the relaxation
  long long budget = 0;  // the last one's budget in Work (0: its budget was time)
};
FixSolveCounts fix_solve_counts();

}  // namespace milp
