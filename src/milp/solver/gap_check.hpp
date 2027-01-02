#pragma once
// The requested gap against the answer a solve returns (T-0707). The search closes its gap at the incumbent as it
// knows it; postsolve (continuous columns re-optimized in the model as read), the final polish and the exact sum of the
// reported objective can still move the objective while the bound stays, so a solve can end OPTIMAL with more than the
// requested gap between the two (binkar10_1 at --gap 1e-6: 9.6e-6; tests/data/regression/t0162_tight_row683.mps: 7.1e-5
// by the polish). The report says so: SolveResult::gap_open and a warning. The status, the answer and the search are the
// same with and without it.

#include "milp/core/model.hpp"

namespace milp {

class Logger;
struct SolveResult;
struct SolverParams;

// r is OPTIMAL with a solution and one objective, and its bound is farther on the better side of its objective than
// the requested gaps allow: the larger of params.mip_abs_gap and mip_rel_gap times |objective|, at least the solver's own
// closing margin (1e-9, relative above 1).
bool gap_left_open(const Model& model, const SolverParams& params, const SolveResult& r);

// An answer of the outer approximation under MILP_OA_EXACT (SolveResult::oa_exact; T-0788) that is OPTIMAL with its gap
// open: the status becomes NumericalError, with a warning; the point and the bound stay. Returns whether it did. The
// search there has no postsolve behind it that moves the objective: an open gap is one it never closed.
bool refuse_open_gap(const Model& model, const SolverParams& params, SolveResult& r, const Logger& log);

// Sets r.gap_open and prints a warning (verbosity 1) when it is set. Changes nothing else in r, except that an answer
// with SolveResult::oa_exact goes through refuse_open_gap first.
void gap_report(const Model& model, const SolverParams& params, SolveResult& r);

// |objective - bound| / max(|objective|, 1e-10); infinite without a solution or a finite bound. 0 with
// SolveResult::gap_within_abs (MILP_MIQP_GAP_BOUND, set by gap_report): an objective of 0 and a bound of -5.6e-11, which the
// absolute gap allows, would read as 56% (T-1402).
double relative_gap(const SolveResult& r);

}  // namespace milp
