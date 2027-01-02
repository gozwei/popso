#pragma once
// MILP_CENTRE_FIX (T-1373; 0: off, the default; 1: on; 2: on, for points within the tolerance too and at a bounded cost,
// T-1409): integer columns that no point of the root LP can move off a bound are fixed there, before anything else is done
// with the root.
//
// Such columns are rare and come in large sets (T-1120: a fifth to nearly all of the integer columns on 5 of 709 models).
// Bound propagation does not see them, because the rows hold them only together, and the root LP's vertex does not tell
// them from the many columns that are at a bound there and may leave it. Two steps:
//  - The analytic centre of the LP's feasible set names candidates. The interior point method with all costs 0 ends in the
//    middle of the set, away from every bound that some point is away from, so a column at a bound there is probably at
//    that bound everywhere. This proves nothing (on a set packing row over 20000 columns all of them are near 0).
//  - A certificate LP proves it. Over the LP's feasible set it maximises the sum of the candidates' distances from their
//    bounds. Integer columns with whole-number bounds are at a distance of 0 or of at least 1 in every integer point, so
//    if that sum stays below 1 no integer point moves even one of them, and all may be fixed at once. The upper bound on
//    the sum comes from the LP's row duals with every rounding error charged (DualSimplex::safe_bound without a tolerance
//    for dual infeasibilities, or refined_bound), not from the method's objective: it holds for any duals, whether the
//    simplex found them or the interior point method did (CentreFixOptions::simplex_work).
//    A round whose optimum does move candidates drops those and the next one asks for the rest.
// Nothing is fixed on less: a round that ends at a limit or fails leaves the search as it is without the switch.
//
// With value 1 that holds for the integer points within the rows and bounds. The solver also accepts points that miss them by
// 1e-6, and where a large coefficient makes 1e-6 in one row worth a whole unit in a column, such a point does move a column
// that value 1 fixes (z <= 1e7 t with t held at 0 by other rows). With value 2 no feasible point within the tolerance moves
// them: what such points can add to the sum, by the same duals, counts against the proof (CentreFix::charge).
// Value 2 also bounds what the step costs where it finds nothing: it gets a share of what is left of the solve's Work or time
// limit (Search::centre_fix_root), and it begins a centre only where its factorizations fit that and where the root LP holds a
// column of a small random sample at its bound (CentreFixOptions::vertex).
//
// HiGHS fixes the columns at a bound in the centre without the second step (v1.10.0, HighsMipSolverData.cpp).
//
// In the search (Search::centre_fix_root): once per solve, right behind the main search's first root LP, for linear models
// without implications, over the presolved model's own rows and bounds (no cuts, no cutoff). The search then ends there,
// and solver.cpp presolves the model again with the columns fixed (MipResult::centre_restart); so they have to be enough
// for a root restart too (CentreFixOptions::min_columns). Not in sub-MIPs, without presolve, in raced searches, where root
// restarts are off (MILP_NO_RESTART=1, MILP_MAX_RESTARTS=0), or without the root's cut loop, which calls it.

#include <utility>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_CENTRE_FIX. Read on every call (tests set it).
int centre_fix_mode();

struct CentreFixOptions {
  double at_bound = 1e-4;    // a column is at a bound in the centre within this times min(1, its range)
  double min_share = 0.20;   // of the integer columns that the candidates, and what the rounds leave of them, have to be
  Index min_columns = 1;     // and at least so many: what a root restart asks for (RestartDecision::need)
  int max_rounds = 8;        // certificate LPs
  double moved = 1e-6;       // a round drops the candidates that its optimum moves further than this
  double max_sum = 0.5;      // the sum of the distances at the optimum of the round that proves the rest
  // MILP_CENTRE_FIX=2: the proof holds for every point that the solver accepts, not for the exactly feasible ones alone:
  // CentreFix::charge counts against it.
  bool within_tolerance = false;
  Tolerances tol;
  int threads = 1;           // of the centre's factorization; its work count does not depend on them
  // The solve's limits: seconds from here, and the memory limit in MB (0: none) with the bytes the process holds now where
  // that may be asked (0: not, deterministic mode). The thread's work stop (work::StopScope) and interrupts count as well.
  double time_limit = kInf;
  long long mem_limit_mb = 0;
  long long resident = 0;
  // The step's own limit, in Work (0: none). The interior point method gives up as soon as its factor's size or its first
  // iteration shows that it will not fit.
  long long work_limit = 0;
  // A certificate round's simplex gives way to the interior point method after this much Work (0: never in
  // certify_at_bound, after a tenth of the centre's in centre_fix). From the root LP's basis it is often done in no time
  // (neos-1605061: 43 iterations, 1/250 of the centre's Work), and where the LP is very degenerate it takes far longer than
  // the centre did (amaze22012-03-15i: over 43000).
  long long simplex_work = 0;
  // MILP_CENTRE_FIX=2: an interior point method of which one factorization takes more than a tenth of work_limit is not begun.
  bool factor_fits = false;
  // The solution of the root LP that the basis belongs to, for a test before the centre (MILP_CENTRE_FIX=2; empty: none): a
  // random sample of the integer columns at a bound in it, so large that it has a column of a set of the size asked for at
  // odds of 99 to 1, and the primal simplex from the basis, which tries to move the sample off its bounds. A centre is
  // computed only where the LP holds a column of the sample, else the step ends (CentreFixOutcome::Sampled): where all of
  // them move, and where sample_work (0: no limit) is spent before the LP says so.
  std::vector<double> vertex;
  long long sample_work = 0;
};

enum class CentreFixOutcome {
  Proven,             // CentreFix::fixed
  Few,                // too few candidates, or no integer columns
  Sampled,            // the LP holds no column of a sample, or has not shown it (CentreFixOptions::vertex)
  Moved,              // the LP moves candidates: the rounds left too few, or did not end
  WorkLimit,          // CentreFixOptions::work_limit
  SolveLimit,         // the solve's time limit, its work stop or an interrupt
  Memory,             // the memory limit leaves no room for the two LPs or for the centre's factorization
  Failed,             // the centre did not converge, or a certificate LP failed
};
const char* to_string(CentreFixOutcome o);

// An integer column and the bound that it is at.
struct CentreColumn {
  Index col = -1;
  bool upper = false;
};

struct CentreFix {
  CentreFixOutcome outcome = CentreFixOutcome::Failed;
  std::vector<std::pair<Index, double>> fixed;  // Proven only: the columns in increasing order, with their values
  Index integers = 0;                           // integer columns, the fixed ones left out
  Index candidates = 0;                         // named by the centre
  Index kept = 0;                               // left by the rounds so far
  int rounds = 0;                               // certificate LPs solved to optimality
  double sum = 0.0;                             // the last one's optimum
  double safe_sum = kInf;                       // and what its duals prove it to be at most
  // CentreFixOptions::within_tolerance: how much further the sum may get, by the same duals, at points that miss rows and
  // bounds by the tolerance; the part of the rows, and that of the integer columns.
  double charge = 0.0, charge_rows = 0.0, charge_ints = 0.0;
  Index sample = 0, sample_moved = 0;           // CentreFixOptions::vertex: the columns of the sample; those that moved
  long long sample_iterations = 0;              // the simplex's
  long long work_sample = 0;
  int centre_iterations = 0;
  long long certificate_iterations = 0;         // the simplex's
  int certificate_ipm_iterations = 0;           // the interior point method's
  long long work_centre = 0, work = 0;          // on this thread's count: the centre's with the sample's, all of the step's
};

// The integer columns of p (not fixed, a whole-number bound) that x is at a bound of (CentreFixOptions::at_bound).
std::vector<CentreColumn> columns_at_bound(const MipProblem& p, const std::vector<double>& x, const CentreFixOptions& opt);

// The certificate for the given columns of p, starting from a basis that is feasible for p's LP (or an empty one). Sets
// everything but integers, candidates and the centre's counts; CentreFixOutcome::Moved below opt.min_columns columns.
void certify_at_bound(const MipProblem& p, const Basis& basis, std::vector<CentreColumn> columns,
                      const CentreFixOptions& opt, CentreFix* res);

// The step: p linear, without implications; basis: of p's LP at its optimum. Its work goes on this thread's count.
CentreFix centre_fix(const MipProblem& p, const Basis& basis, const CentreFixOptions& opt);

// Process-wide, for tests: steps made, those that proved columns and how many; restarts of a search for them.
struct CentreFixCounts {
  long long steps = 0, proven = 0, columns = 0, restarts = 0;
};
CentreFixCounts centre_fix_counts();
void add_centre_fix_counts(const CentreFixCounts& c);

}  // namespace milp
