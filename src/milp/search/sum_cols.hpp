#pragma once
// MILP_SUM_COLS (T-1227; 0: off; 1: statistics only; 2: in the model; 3: in the model, but only the sums (a) below, probed
// for at most kSumProbeWorkMin whatever the root LP took, T-1300; 4, the default since T-1389: as 3, and where no sum (a)
// wins the integer columns that presolve substituted out, T-1352): sums of integer columns, probed at the root LP as
// strong branching probes columns.
//
// Integer columns can stand in for each other without being interchangeable. A branch on one of them then moves the LP on
// to the next one, while a branch on their sum ("at most 3 of these", "at least 4") cannot be dodged. A sum of integer
// columns with whole-number coefficients is a whole number at every feasible point, so it may be branched on, and rounded
// in cuts, like any integer column.
//
// Two steps, both functions of the model and the root LP only:
//  - collect_sums reads candidate sums off the model, from rows with at least min_cols integer columns and from the costs:
//      (a) a row that also has continuous columns: its integer columns with a positive coefficient, and those with a
//          negative one;
//      (b) a row of integer columns only: the same by sign, and by equal coefficient where the row has 2 to max_classes
//          different ones. A row with one coefficient for all its columns gives none: that sum is the row's activity,
//          which the row bounds already;
//      (c) the costs, if they differ: all integer columns with a cost, once plain and once weighted by how far each cost
//          lies above the smallest one (in units of the greatest common divisor of these distances), and the columns of
//          equal cost where there are 2 to max_classes different ones.
//    A sum that a column of the model already is up to a constant (an equation  sum x - y = b, as merging items may leave)
//    is not collected, nor one that an equation fixes, nor the second of two sums that an equation ties to each other.
//  - probe_sums solves both children of the most promising columns and of the most fractional sums on a copy of the root
//    LP, a limited number of dual simplex iterations each. A sum wins if both its children raise the bound and the product
//    of the two gains is above that of the best column.
//
// The probe has a work limit (with MILP_LOT_BOUNDS=2 a later one while every sum wins, SumProbeOptions::while_winning),
// counts in Work (core/work.hpp) and reads no clock of its own: the same probe on every run.
// Only the caller's own limits (the solve's time limit, an interrupt, a work stop) can cut it short, and then it has no
// winners (SumProbe::cut_short).
//
// The counts (MILP_SUM_COLS=4; T-1352, from T-1316's finds). A model may have integer columns that only count others,
// n = sum x, which presolve substitutes out: the LP is smaller without them, and a branch on n is gone with them. They are
// read back from presolve's record (Presolver::defined_integers): each integer column that is, over the columns left, a sum
// of integer ones with whole coefficients, of at least min_cols terms and more than two values (what a branch on a binary's
// sum says, branches on its terms say too). They are for models where single columns move nothing, so:
//  - level 3 comes first; if a sum (a) wins, the record is not read;
//  - at the first root LP they are probed as the sums (a) are, and none wins if a branch on one of the probed columns
//    raises the bound on both sides (SumProbeOptions::alone). The root goes on with its cuts either way;
//  - behind the cut loop the winners are probed once more, alone, on a copy of the LP that the cuts left. If a branch on
//    at least one of them still raises the bound on both sides they all go into the model, else the cuts have done their
//    work and the search stays as it is.
// The presolved model is never changed by them, and their bounds are the terms', not the record's: a whole-number sum of
// integer columns is an integer whatever the record says.
//
// In the model (MILP_SUM_COLS=2 to 4; T-1227). The search that has solved the root LP and probed ends there and hands the
// winners back (MipResult::sum_root); solver.cpp makes the model with them (SumRoot::problem: an integer column s and
// an equation sum - s = 0 each) and searches that one, from the same LP basis (SearchOptions::sum_root). The rest is
// the search as it is: it may branch on s, and its cuts and its propagation see s as any integer column. Without a
// winner the first search goes on. The sums are the last columns; solver.cpp gives a point their values
// (SumRoot::extend) and takes them off again before postsolve. A restart presolves the model with them, keeps them
// (PresolveOptions::keep_cols) and probes no more. With the counts the first search ends behind its cut loop; the second
// one starts from the basis of its first root LP, as with the other sums, and makes its own cuts.
// The probe is asked for by the root's cut loop, once the root LP is solved: no sums with MILP_NO_CUTS=1, nor in a solve
// without presolve or raced by several searches, nor in a sub-MIP.

#include <array>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_SUM_COLS, 0 to 4 (above). Read on every call (tests set it).
int sum_cols_mode();
// MILP_SUM_COLS_SRC: the sources the sums are read off, a bit each (SumCollectOptions::sources; default 1, the rows with
// continuous columns, and at the levels 1 and 2 7, all three). Level 4's counts have no bit: they are the level.
int sum_cols_sources();

enum class SumSource : signed char { MixedRow = 0, IntegerRow = 1, Cost = 2, Defined = 3 };

// sum_k terms[k].second x[terms[k].first]: columns in increasing order, whole-number coefficients.
struct ColumnSum {
  std::vector<std::pair<Index, double>> terms;
  double lb = 0.0, ub = 0.0;  // whole numbers, valid for every feasible point: from the columns' bounds and the row's sides
  SumSource source = SumSource::Cost;
  Index row = -1;             // the row it was read off (-1: the costs, or presolve's record)
  double value(const double* x) const {
    double v = 0.0;
    for (const auto& [j, a] : terms) v += a * x[j];
    return v;
  }
};

struct SumCollectOptions {
  int sources = 7;          // 1: rows with continuous columns (a), 2: rows of integer columns only (b), 4: the costs (c)
  Index min_cols = 8;       // integer columns of a row, or columns with a cost, to read sums off it; terms of a count
  int max_classes = 8;      // different coefficients or costs up to which each class gives a sum
  size_t max_sums = 600;    // the costs' sums first, then the rows' by decreasing length
  double max_bound = 1e8;   // a sum whose bounds reach this is left out
  long long max_terms = 0;  // a sum with more terms is left out (0: no limit)
  long long work_limit = 0; // entries touched (0: 2e7 + 20 nnz); the sums collected by then stand
  // The counts, taken before all others, with the bounds their columns had. One with fewer than min_cols terms or, by those
  // bounds, no more than two values is left out, and so is one over a column that is not integer in the model.
  const std::vector<ColumnSum>* defined = nullptr;
};

struct SumCandidates {
  std::vector<ColumnSum> sums;
  std::array<Index, 4> by_source{};  // SumSource
  Index repeated = 0;                // found twice, or tied to one that is there by an equation
  Index known = 0;                   // a column of the model, or a constant, by an equation
  Index wide = 0;                    // left out by max_bound or max_terms
  bool stopped = false;              // max_sums or work_limit ended it
  long long work = 0;                // not yet on the thread's count: the caller adds it
};

// The caller sees to it that p is linear (MipProblem::nonlinear, quadratic) and has no implications.
SumCandidates collect_sums(const MipProblem& p, const SumCollectOptions& opt = {});

struct SumProbeOptions {
  int max_sums = 60;               // the most fractional ones
  int max_cols = 20;               // the most promising columns
  long long iterations = 200;      // per child
  double ratio = 1.0;              // the product of the gains must be above ratio^2 times the best column's
  double min_col_frac = 1e-5, min_sum_frac = 1e-3;  // distance from an integer below which one is not probed
  long long work_limit = 0;        // of all children together, in Work (0: sum_probe_work_limit of the root LP's work)
  Tolerances tol;
  double time_limit = kInf;        // the solve's, in seconds from here: no limit of the probe's own
  bool alone = false;              // no sum wins where a branch on a probed column raises the bound on both sides
  // MILP_LOT_BOUNDS=2 (cuts/cut.hpp; T-1386), for the sums (a) of the levels 3 and 4 only: work_limit does not end the
  // sums' part while at least one sum has been tried and all of them have won. Each further sum may take work_limit again.
  // Past the limit the probe ends at the first sum that does not win, at kMaxSumColumns winners (more do not go into the
  // model), or, as ever, at the caller's limits: at most kMaxSumColumns sums, each with work_limit and the end of its last
  // iteration. Where a sum has lost within the limit, or none was tried, it ends as without this.
  // Exact: a sum of integer columns with whole coefficients is a whole number at every feasible point, so a branch on it
  // loses none, whichever sums the probe chose and however long it took.
  // Why go on: where every sum wins, the limit cuts off sums as good as those before it (neos-5051588-culgoa: 4 of 36).
  bool while_winning = false;
  // Called after each probed sum (tests, the log at verbosity 3): the sum, its gains, the probe's work so far.
  std::function<void(Index, double, double, long long)> trace;
};

struct SumWinner {
  Index sum = -1;                // in the list given
  double down = 0.0, up = 0.0;   // the children's gains (kInf: the child is infeasible)
  double score = 0.0;            // sum_probe_score
};

struct SumProbe {
  Index candidates = 0, fractional = 0;  // sums given; those of them the LP leaves fractional
  Index probed_cols = 0, probed = 0;     // both children solved, up to the iteration limit
  Index fixed_cols = 0;                  // columns with an infeasible child: no measure for the sums (strong branching fixes them)
  Index both_cols = 0;                   // of the others, those whose children both raise the bound (alone: the first ends the probe)
  Index best_col = -1;
  double best_down = 0.0, best_up = 0.0, best_col_score = 0.0;
  double best_sum_score = 0.0;
  std::vector<SumWinner> winners;        // by decreasing score
  long long iterations = 0;
  long long work = 0;                    // what it put on the thread's count
  long long work_cols = 0;               // of it, up to the end of the columns' children
  Index went_on = 0;                     // while_winning: of the sums probed, those that ended past the work limit
  bool work_out = false;                 // the work limit ended it: the winners among the sums probed by then, if all columns were
  bool cut_short = false;                // the solve's limits ended it: no winners
};

// max(g, 1e-6) of both gains multiplied, as strong branching scores a column; an infeasible child counts as a gain of
// 1e6 (1 + |z|), z being the LP's objective.
double sum_probe_score(double down, double up, double z);

// The probe's work limit for a root LP that took root_work: as much again, at least kSumProbeWorkMin; at the levels 3 and
// 4 kSumProbeWorkMin.
inline constexpr double kSumProbeWorkMin = 1e8;
long long sum_probe_work_limit(long long root_work);

// root: the LP of p at its optimum, with no rows but p's, or with rows added behind them. It is copied, not changed. The
// probe's work goes on this thread's count.
SumProbe probe_sums(const DualSimplex& root, const MipProblem& p, const std::vector<ColumnSum>& sums,
                    const SumProbeOptions& opt = {});

// The winners that go into the model: by decreasing score, at most kMaxSumColumns, their equations with at most
// sum_fill_limit(nonzeros of the model) entries together; one that does not fit is passed over.
inline constexpr size_t kMaxSumColumns = 40;
inline constexpr long long kSumFillMin = 2000;
long long sum_fill_limit(long long nnz);  // MILP_SUM_COLS_FILL (default 0.25) of them, at least kSumFillMin
std::vector<ColumnSum> select_sums(const MipProblem& p, const std::vector<ColumnSum>& sums, const SumProbe& probe,
                                   long long fill_limit);

// What the search that chose the sums hands on to the search of the model with them.
struct SumRoot {
  const MipProblem* base = nullptr;  // the model without the sums, the caller's
  std::vector<ColumnSum> sums;
  Basis basis;  // of the root LP of base at its optimum
  // That LP's counts, for the budgets relative to the root LP's effort (Search::root_lp0_iters_ and those beside it).
  long long lp_iterations = 0, lp_work = 0, race_iterations = 0, equiv_iterations = 0;
  long long helper_syncs = 0;           // syncs of the helper thread during that LP (deterministic mode)
  double t_start = 0.0, lp_time = 0.0;  // the timer when the search began; the seconds the LP took
  double start_objective = kInf;        // the search's cutoff from a start that was not its incumbent

  // base with an integer column and an equation for each sum, behind its own.
  MipProblem problem() const;
  // The basis of its LP at the same point: the sums basic, their equations' logicals not.
  Basis extended_basis() const;
  // A point of base (or nothing) as one of problem(): the sums at the values of its integers, rounded.
  void extend(std::vector<double>& x) const;
  // A point of problem() (or nothing) as one of base.
  void restrict(std::vector<double>& x) const;
};

// Process-wide, by solver.cpp and the search, for tests: models searched with sums and how many sums; restarts of those
// searches, the sums that were in the restarted model and those that its presolve left there, with the ones of them that
// brought pseudocosts (MILP_RESTART_PC); restarts with a best solution, and those whose search ended with one no worse.
// Level 4: searches that read presolve's record, and the integer columns found there; those where some of them won at the
// first root LP; those where they went into the model, of the models above, and how many of the columns above they are.
// MILP_LOT_BOUNDS=2: the root probes with while_winning, those that went on past their limit, and the sums tried there.
struct SumColCounts {
  long long models = 0, columns = 0;
  long long restarts = 0, before = 0, kept = 0, with_pc = 0;
  long long incumbents = 0, incumbents_held = 0;
  long long record_reads = 0, record_found = 0;
  long long defined_won = 0, defined_models = 0, defined_columns = 0;
  long long winning_probes = 0, went_on = 0, went_on_sums = 0;
};
SumColCounts sum_col_counts();
void add_sum_col_counts(const SumColCounts& c);

}  // namespace milp
