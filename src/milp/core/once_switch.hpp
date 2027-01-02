#pragma once

#include <optional>

namespace milp {

// Settings read from the environment once a process that tests also switch (T-1005). A test that sets such a variable
// by setenv is ignored when an earlier test of the process has read it, so these have an override (set_once_switch).
// Only the table in once_switch.cpp reads their variables.
enum class OnceSwitch {
  Lmip,              // MILP_LMIP: local MIP's effort budget, 0: off
  NoDive,            // MILP_NO_DIVE, and so on: 1 when the variable is set, whatever its value
  NoFj,
  NoLocalSearch,
  NoNodeCuts,
  NoRootLns,
  NoSubMip,
  RltCliques,        // MILP_RLT_CLIQUES, MILP_RLT_IMPLIED: 1 when set to anything that does not begin with 0
  RltImplied,
  TreeRestart,       // MILP_TREE_RESTART: the share of fixed integers, <= 0: off
  TreeRestartNodes,  // MILP_TREE_RESTART_NODES
  QpWork,            // MILP_QP_WORK: the QP and conic kernels count work (core/work.hpp), 1 when set to anything not 0
  OaWorkLimit,       // MILP_OA_WORK_LIMIT: SolverParams::work_limit stops outer approximation also without MILP_QP_WORK
                     // (qp/qp_work.hpp), 1 when unset or set to anything not 0
  DetRootRace,       // MILP_DET_ROOT_RACE: the root race in deterministic mode (lp/work_race.hpp), 0: off, 1 (default): at
                     // the default mode's sizes, more: at that many nonzeros or more (tests)
  DetRootRaceDelay,  // MILP_DET_ROOT_RACE_DELAY: its barrier's delay in Work, < 0: MILP_CONCURRENT_DELAY x 1e9
  RaceLuBound,       // MILP_RACE_LU_BOUND: the storage bound of the crossover's LU factorizations in the root race, as a
                     // multiple of the bytes that the barrier's factor may take there (1: the same share), 0: off
  PivotOutStop,      // MILP_PIVOT_OUT_STOP: pivoting a node's own rows out of the basis ends at the solve's limits
                     // (Search::pivot_out), 1 when unset or set to anything not 0
  RangeRepairStop,   // MILP_RANGE_REPAIR_STOP: the range repair's clean-up ends when its pivots on tiny entries keep
                     // giving singular bases (DualSimplex::kTinySingular); the LU's pivot search finds the entries of
                     // a long kernel row by an index, and such a factorization is charged what it did where that is far
                     // above the usual (DualSimplex::factor_charge), 1 when unset or set to anything not 0
  CutProbePar,       // MILP_CUT_PROBE_PAR: the root's cut probing on the free threads (cuts/cut_loop.cpp), 0: off, 1
                     // (default): on, 2: and none of it once the incumbent closes the gap
  CutOffKeep,        // MILP_CUT_OFF_KEEP: a cut loop that ends on an infeasible or cut-off LP keeps its rows also when
                     // the bound did not move (cuts/cut_loop.hpp), 1 when unset or set to anything not 0
  QuadFixWork,       // MILP_QUAD_FIX_WORK: the nonconvex route's fix-and-solve heuristic (solve_spatial), 0: off, 1: the
                     // QP and conic kernels count their work in it, 2: and in deterministic mode its budget is Work
                     // instead of time, 3 (default): and each of its solves may use all that is left of it
  Count
};

// The override where there is one, else the environment's value (or the default), read at the first call.
double once_switch(OnceSwitch s);
inline bool once_switch_on(OnceSwitch s) { return once_switch(s) != 0.0; }

// For tests, between solves: the value from now on (nullopt: the environment's again). Returns the override before.
std::optional<double> set_once_switch(OnceSwitch s, std::optional<double> value);

}  // namespace milp
