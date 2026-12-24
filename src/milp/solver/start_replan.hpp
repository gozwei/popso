#pragma once
// MILP_START_REPLAN (T-1045; 0, the default: off; =1 on): one repair of a complete start that a small change of the
// data (a capacity, an availability, a demand) made infeasible, after its normal completion failed (solver/start.hpp).
//
// The completion fixes every integer value of a complete start, so a plan with one overloaded site is lost although two
// decisions of it are wrong. The start does not say which rows changed, only which it violates. The neighbourhood is
// grown from those, a level at a time: a violated row needs relief in one direction; the integers that can move that way
// are freed (the assignments selected in an overloaded row); each row that such a move would break needs relief in turn
// (the job's assignment equation: its alternatives are freed; a full site that an alternative enters: the jobs there).
// After each level the other integers are fixed at the plan and bounds are propagated: the first level that is not proven
// infeasible is the neighbourhood. A level is taken whole or not at all, so the order of rows and columns does not matter;
// at a cap there is no neighbourhood, and no sub-MIP is solved. The sub-MIP on it (solver/start.cpp) stops at its first
// point: the start is there to have a plan soon, and the search improves it.

#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// The switch (off too where MILP_NO_SUBMIP turns the sub-MIP heuristics off); read per call, so tests can set it.
bool start_replan_enabled();

// The caps of the neighbourhood, all counts (no clock).
struct ReplanCaps {
  Index violated = 50;         // violated rows and values outside their bounds: beyond it the change is not small
  Index rows = 1000;           // rows relieved
  Index free_ints = 5000;      // integers freed; also at most half of those the caller has not fixed
  int levels = 8;              // four exchanges, each a choice and the row it enters
  long long work_factor = 10;  // entries read: this many times the matrix's, plus 100000
  long long work = -1;         // entries read (-1: no cap beside work_factor's)
};

struct ReplanHood {
  const char* refused = nullptr;  // why there is no neighbourhood (null: there is one)
  std::vector<double> lb, ub;     // the problem's bounds with the integers outside it fixed at the plan
  Index violated_rows = 0;        // by the plan, its values clamped to the bounds
  Index moved = 0;                // values outside their bounds
  Index free_ints = 0, ints = 0;  // integers freed / not fixed by the caller
  Index rows = 0;                 // rows relieved
  int levels = 0;
  long long work = 0;  // entries read, propagation included
};

// The neighbourhood of the plan `start` (one value per column of p, a linear MILP). p's bounds are never widened, and a
// column that they fix is not freed. Adds its work to the thread's count (core/work.hpp).
ReplanHood replan_hood(const MipProblem& p, const std::vector<double>& start, const ReplanCaps& caps = {});

}  // namespace milp
