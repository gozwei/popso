#pragma once
// The requested gap against the answer a solve returns (T-0707). The search closes its gap at the incumbent as it
// knows it; postsolve (continuous columns re-optimized in the model as read), the final polish and the exact sum of the
// reported objective can still move the objective while the bound stays, so a solve can end OPTIMAL with more than the
// requested gap between the two (binkar10_1 at --gap 1e-6: 9.6e-6; tests/data/regression/t0162_tight_row683.mps: 7.1e-5
// by the polish). The report says so: SolveResult::gap_open and a warning. The status, the answer and the search are the
// same with and without it.

#include "milp/core/model.hpp"

namespace milp {

struct SolveResult;
struct SolverParams;

// r is OPTIMAL with a solution and one objective, and its bound is farther on the better side of its objective than
// the requested gaps allow: the larger of params.mip_abs_gap and mip_rel_gap times |objective|, at least the solver's own
// closing margin (1e-9, relative above 1).
bool gap_left_open(const Model& model, const SolverParams& params, const SolveResult& r);

// Sets r.gap_open and prints a warning (verbosity 1) when it is set. Changes nothing else in r.
void gap_report(const Model& model, const SolverParams& params, SolveResult& r);

// |objective - bound| / max(|objective|, 1e-10); infinite without a solution or a finite bound.
double relative_gap(const SolveResult& r);

}  // namespace milp
