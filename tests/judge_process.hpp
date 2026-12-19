#pragma once
// The solves of a fuzz test's judge, in a process of their own (T-0464).
//
// The judge of the scaled presolve fuzz (tests/test_presolve.cpp, T-0152's) solves LPs to decide whether an answer is
// wrong. In the test's own process they read the MILP_* switches the run is made to test, so a switch changed
// verdicts and not only answers (T-0399: clique 3990002 #1109 and others). Taking the switches out of the environment
// around a judge's solve does not do: many are read once per process, so a switch first read there would stay at its
// default for the rest of the run, and one read before would stay set.
//
// So the test program starts itself once more (`popso_tests --judge-process`, at the judge's first solve) with every
// MILP_* variable taken out of the environment but the two helper budgets the scaled tests set (at their values: see
// ScaledHelperBudget) and the checks of the program's answer, held off (MILP_ANSWER_EXACT=0, MILP_HOLDS_EXACT=0:
// T-0670), and sends it the models over a pipe. Any other default changed in the program itself reaches the judge all
// the same. On Windows, and with MILP_FUZZ_JUDGE_INPROC=1 (the judge as it was before), the solves run in the test's
// process, with the status the search ended with whatever the answer check says.

#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/solver/solver.hpp"

namespace milp_test {

// Whether judge_solve runs in a process of its own here.
bool judge_apart();

// solve(m, p) without the environment's MILP_* switches. m: linear, one objective, no logical constraints (its names
// are not sent). Of p: threads, presolve, deterministic, duals, the gaps, the node limit and the time limit (no
// output). Of the result: status, objective, bound, point and duals. Throws std::runtime_error if the process ends.
milp::SolveResult judge_solve(const milp::Model& m, const milp::SolverParams& p);

// The MILP_* variables the judge's process has, "NAME=value", sorted.
std::vector<std::string> judge_environment();

// Ends the judge's process; the next judge_solve starts another (tests).
void judge_stop();

// `popso_tests --judge-process` (tests/test_main.cpp): serves the requests on stdin until it ends.
int judge_main();

}  // namespace milp_test
