#pragma once
// Probing on binary variables: each binary x is tentatively fixed to 0 and to
// 1 and the rows are propagated (activity-based).
//   - a setting that is infeasible fixes x to the other value;
//   - bounds implied by both settings hold globally;
//   - a column y fixed to v0 by x = 0 and to v1 by x = 1 is y = v0 + (v1 - v0) x
//     (for binaries: y = x or y = 1 - x);
//   - lifting: a one-sided row whose maximal activity (<= form, side b) under the
//     bounds implied by x = v is b - delta < b gets x into it: v = 1: a_x += delta
//     (x = 1 then leaves the row the slack it never used), v = 0: a_x -= delta and
//     b -= delta. The lifted row cuts off no integer-feasible point and implies the
//     original one for x in [0, 1];
//   - implications between binaries, x = v implies y = w, kept as conflicting literals
//     (x = v, y = 1 - w) and propagated together with the rows by later probes (so
//     also backwards: y = 1 - w implies x = 1 - v, which the rows alone may not
//     show); returned for later passes and, x + y <= 1, for the clique extension of
//     set-packing rows (presolve/clique_merge.hpp).
// Every derivation is sound with conservative tolerances, so a work limit only
// makes the result weaker.

#include <utility>
#include <vector>

#include "milp/core/step_stop.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct ProbingResult {
  bool infeasible = false;
  std::vector<double> lb, ub;  // tightened global bounds
  struct Equiv {
    Index y, x;
    double v0, v1;  // y = v0 + (v1 - v0) x
  };
  std::vector<Equiv> equiv;
  // Liftings, at most one per row (two liftings of the same row are not jointly valid: each assumes the
  // original row). upper: the row_ub side (<= form); else the row_lb side, in <= form -row <= -row_lb.
  // In <= form: one (v = 1): a_col += delta; else a_col -= delta and the side -= delta.
  struct Lift {
    Index row, col;
    double delta;
    bool upper, one;
    bool fill;     // col is not in the row (a new entry)
    double score;  // delta / max |a| of the row
  };
  std::vector<Lift> lifts;
  // New conflicting literal pairs a < b (literal 2 j + v: x_j = v; a and b are not both true).
  std::vector<std::pair<Index, Index>> conflicts;
  long long probes = 0, work = 0;
  // ProbingOptions::round_tol given: the propagation's evaluations of a continuous column's bound from a row whose
  // round_tol differs from its row_tol that set a bound, crossed the domain or dropped a bound past 1e12 (by every
  // prober, the discarded probes' included; T-0570). Counts only. Where none did, the result is the same as without
  // round_tol: a smaller allowance only tightens the candidates, so a row that changes nothing with it changes
  // nothing with row_tol either.
  long long round_acts = 0;
  // ProbingOptions::exact_bounds: bounds in lb / ub that are exact_slack's value without the slack (each side counts).
  long long exact_bounds = 0;
  // The making of the probers and, with ProbingOptions::batch, what they do between the probes (the results' propagation),
  // in units of core/work.hpp (not in `work`, which the work limit counts), and whether ProbingOptions::stop ended the pass.
  long long setup = 0;
  bool stopped = false;
};

struct ProbingOptions {
  bool lift = false;         // find liftings (the rows of p are not changed; the caller applies them)
  // Rows whose coefficients and side are multiples of 1/1024 (0.25, 0.5, ...) with integral bounds count as
  // exact like integral ones: no rounding margin in their liftings (0.25 + 0.75 gives 1, not 0.9999999996).
  bool lift_dyadic = false;
  // The propagation relaxes each bound it derives for a continuous column outward (1e-11 of the magnitudes), so a
  // probe's activity sits that much short of an integer on integral data. With exact_slack each such bound also
  // keeps the value without that slack, recomputed over the other columns' values without theirs, and a bound on
  // its rounding error (0 where the arithmetic is exact: data on the grid of 1/1024, as integral data): a lifting
  // may round up to an integer the activity over those values (less the errors) allows, and an equivalence takes a
  // continuous column as pinned when its domain without the slack is a point within a few ulp
  // (PresolveOptions::probe_exact_slack, level 2 by default: exact_slack on, exact_slack_lift off).
  bool exact_slack = false;
  // With exact_slack: the liftings use the bounds without the slack too (off: only the equivalences do, and the
  // liftings keep the rule without exact_slack; MILP_PROBE_EXACT_SLACK=2).
  bool exact_slack_lift = true;
  // With exact_slack: a continuous column's bound comes back without the propagation's slack where exact_slack's
  // value is exact (error 0: integral data) and leans on no row's carry, the row's own or one of the bounds it read
  // (the value as the propagation stores it allows the carry with carry_bounds, and the sides hold only within it).
  // Both probes of a binary keeping such values join to one: their union is exact too. Off, the union of the two
  // stored bounds keeps their slack: two probes giving x >= 6820 and x >= 6018 left 6017.9999995789 (1e-11 of the
  // row's 4e4), the implied-integer rule refused the column as 4.2e-7 short of an integer, the objective stayed
  // "not integral" and a search at gap 0 ran 20,000 nodes up a chain at 6446 - 9e-6 (T-0872; with the bound, the
  // root closes). PresolveOptions::probe_exact_bounds (off; MILP_PROBE_EXACT_BOUNDS=1).
  bool exact_bounds = false;
  size_t max_conflicts = 0;  // keep and propagate up to this many conflicting literal pairs (incl. seeds)
  const std::vector<std::pair<Index, Index>>* seeds = nullptr;  // known conflicts (binaries of p)
  // Batched probing (0 or 1: off, one candidate at a time): `batch` candidates are probed side by side from the
  // same global bounds, on up to `threads` threads; the result depends on `batch` only, not on `threads`.
  int batch = 0;
  int threads = 1;
  // Batches whose probes took less work than this each (in the previous batch) run on the calling thread
  // (-1: MILP_PROBE_PAR_MIN, default 3000; tests set 0 so that every batch goes to the helper threads).
  long long par_min = -1;
  // Share of the work limit that may pass without a useful probe before the order is reversed, and again before
  // the pass stops (negative: MILP_PROBE_IDLE, default 0.1). Smaller under MILP_PROBE_STOP=1 (presolve.cpp).
  double idle_frac = -1.0;
  // A probe that gives a row its first lifting of the pass counts as useful for the idle stop (presolve.cpp:
  // MILP_PROBE_LIFT_USEFUL, in the passes after the first).
  bool lift_useful = false;
  // Per row of p (or null: none), an absolute amount the row's sides may be off by already: the rounding that the
  // presolve's steps carried into them (Presolver::carry_). It widens the row's infeasibility test and the
  // rounding of the bounds it implies, never the sides themselves (the liftings read those; T-0116).
  const std::vector<double>* row_tol = nullptr;
  // The bound a row implies for a continuous column also allows the row's carry, row_tol / |a| in the column's
  // units, as the rounding of an integer's bound does (off: the bound is exact up to the propagation's slack of
  // 1e-11 of the magnitudes, and only the crossing test allows the carry). It keeps every point that misses the row
  // by no more than its carry. exact_slack's value without slack, which the equivalences read, does not take it
  // (most presolved rows carry a few ulp: it refused most equivalences of some models). The presolve sets it from
  // PresolveOptions::probe_carry (on since T-0423; MILP_PROBE_CARRY=0 switches it off; T-0370).
  bool carry_bounds = false;
  // With carry_bounds, per row of p (null: row_tol): the allowance of a continuous bound instead of row_tol, in the
  // row's units, >= 0: the row's carry without the feasibility tolerances it holds (the feas_tol shares of the
  // equations substituted or added into the row), its rounding. A bound past the row by those shares let the reduced
  // optimum miss an original row by more than 1e-6. The integers' rounding and the infeasibility and crossing tests
  // keep row_tol. The presolve sets it from PresolveOptions::probe_carry_round (T-0522; on since T-0570,
  // MILP_PROBE_CARRY_ROUND=0 switches it off).
  const std::vector<double>* round_tol = nullptr;
  // Ends the pass early (step_stop.hpp; by default it never does): asked with the pass's work, the probers' making
  // included (ProbingResult::setup), between two probes and inside a propagation. A probe that it cuts short is undone and
  // dropped: it fixes nothing and implies nothing. The result holds what the probes before it gave, each fixing, bound,
  // equivalence, lifting and conflict by itself valid as at the work limit; where a fixing's own propagation is cut short,
  // the bounds it reached hold and the others are not taken. With `batch`, each candidate of a batch gets what is left
  // at the batch's start, so that a stop by the work count depends on `batch` only, not on the threads.
  StepStop stop;
};

// work_limit: roughly the number of matrix entries visited.
ProbingResult probe_binaries(const MipProblem& p, long long work_limit, const ProbingOptions& opt = {});

}  // namespace milp
