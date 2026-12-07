#pragma once
// MIP presolve: transforms a MipProblem into a smaller equivalent one and
// maps solutions of the reduced problem back (primal postsolve only).
//
// Reductions (all valid for MILP, applied in rounds until little progress):
//   - empty rows / empty columns, fixed columns
//   - singleton rows -> column bounds
//   - activity-based bound tightening, redundant and forcing rows
//   - coefficient strengthening on one-sided rows (integer columns)
//   - parallel rows; parallel columns with proportional costs (merged)
//   - dual fixing (lock-based); dominated columns; dual aggregation of a binary onto its variable upper bound
//   - doubleton equations (aggregation; integer pairs when integrality is preserved)
//   - substitution of (implied) free columns and column singletons out of equations
//   - probing on binaries: fixings, bound tightening, equivalences x = y / x = 1 - y, lifted rows
//     (repeated passes)
//   - sparsification: equations added to other rows to cancel entries
// Afterwards implied integers are detected and flagged in reduced().implied_int (their bounds rounded).

#include <atomic>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct PresolveOptions {
  int max_rounds = 25;
  double feas_tol = 1e-6;
  bool bound_tightening = true;
  bool coef_tightening = true;
  bool parallel_rows = true;
  bool parallel_cols = true;
  bool dual_fixing = true;
  // Binaries whose only up-lock is a variable-upper-bound row x <= y (or an aggregated one) substituted by y
  // (PresolveWork::dual_aggregate; MILP_PRESOLVE_OFF=dual_agg).
  bool dual_aggregation = true;
  bool dominated_cols = true;
  // Dominated columns in slices (PresolveWork::dominated_cols; MILP_DOMCOL_RESUME=1 switches it on): each call
  // resumes at the column where the last one stopped at its work limit, candidate rows longer than 1000 are
  // examined too (their scan counted), and the step returns to the default pass once a total budget (100 base
  // slices) is spent or the slices that removed too little (under 1 column per 1e6 work) have used 3 base slices.
  // All limits are counted work. Off: one pass per round from column 0 with rows up to 1000 entries.
  bool dominated_resume = false;
  // The base slice's work in resume mode; 0: the default pass's limit at the first call (20 nnz + 1e6). Tests
  // set it small so that small models take several slices.
  long long dominated_resume_work = 0;
  bool aggregation = true;
  bool substitution = true;  // free column / column singleton substitution
  // Aggregations and substitutions keep the presolved model's magnitudes at the input's (PresolveWork::
  // keep_magnitude; MILP_PRESOLVE_OFF=magnitude): one that would put a side or an activity term beyond the
  // input's largest (or a floor) first shifts the kept columns to a bound, and is skipped if that is not enough.
  bool magnitude_guard = true;
  // ... without the shift: such a reduction is skipped (MILP_PRESOLVE_OFF=magnitude_shift).
  bool magnitude_shift = true;
  // A cost that an aggregation or substitution cancels to within 1e-14 of its terms becomes 0 (PresolveWork::
  // substitute; T-0134). MILP_PRESOLVE_OFF=cost_cancel keeps the round-off (as before; "all" leaves it on).
  bool cost_cancel = true;
  // A coefficient that an aggregation or substitution cancels to within 1e-14 of its terms becomes 0 only if the
  // term it leaves out is round-off or at most 1e-9 (its column's range times it); else it stays (PresolveWork::
  // substitute; T-0138). MILP_PRESOLVE_OFF=subst_keep zeroes it at any range, as before ("all" leaves it on).
  bool subst_keep = true;
  // A forcing row's slack has a price: the continuous column that it pays most is fixed off its bound where the row
  // is exact (the row its only one), and the row is not forced when the rest could cost the objective more than
  // 1e-6 (T-0139). MILP_PRESOLVE_OFF=forcing_price: every column at its bound, as before ("all" leaves it on).
  bool forcing_price = true;
  // Also substitute non-singleton continuous columns with a nonzero objective coefficient whose bounds the
  // equation does not imply (the bounds stay as the row's sides; MILP_PRESOLVE_ON=subst_bounded). Off: such a
  // column keeps its bounds and variable bounds for the cut separators (tr12-30: the stock columns of the
  // inventory balances, with holding costs, became row slacks and the c-MIR path aggregation lost the
  // (l,S)-like cuts; root 127730 -> 130056 without the substitution). Zero-cost columns are still substituted
  // (empirical: neos-3627168-kasai's stocks, cost 0, solve 2-3x faster substituted).
  bool substitution_bounded = false;
  // A non-singleton column is implied free also when its other rows imply its bounds (given the other columns'
  // bounds), not only the equation it is substituted from: that equation is then removed
  // (MILP_PRESOLVE_OFF=subst_implied).
  bool substitution_implied = true;
  // Net nonzeros a substitution of a continuous non-singleton column may add when the equation stays as the
  // column's bounds (only after the first probing pass), or is removed because the column's other rows imply
  // them; integer columns may add none (MILP_PRESOLVE_OFF=subst_fill: 0, i.e. the matrix may not grow).
  int substitution_fill = 8;
  bool probing = true;
  // Lifting of one-sided rows by probing implications (probing.hpp; MILP_PRESOLVE_OFF=probing_lift).
  bool probing_lift = true;
  // Probing passes: another one (half the work limit of the previous) while a pass fixes, substitutes or
  // lifts something (MILP_PRESOLVE_OFF=probing_passes: a single pass; MILP_PROBING_PASSES=<n>).
  int probing_passes = 3;
  // Implications between binaries found by probing are kept and propagated by later probes and passes
  // (MILP_PRESOLVE_OFF=probing_implications). Opt-in (MILP_PRESOLVE_ON=probing_cliques): those of the form
  // x = 1 => y = 0 join the conflict graph of the clique extension (puriri: LP 60353 without, 60337 with, and
  // 72k vs 81k nonzeros; mzzv11 35.8% vs 35.5% of the root gap closed, 112k vs 130k nonzeros: the liftings
  // already add the members that matter).
  bool probing_implications = true;
  bool probing_cliques = false;
  // No substitution of binaries out of equations before the first probing pass (MILP_PRESOLVE_OFF=probing_keep).
  bool probing_keep_binaries = true;
  // Sparsification: equations added to rows that share columns with them when that cancels more entries than it
  // adds (PresolveWork::sparsify; MILP_PRESOLVE_OFF=sparsify).
  bool sparsify = true;
  // ... without equations that contain a continuous column with a variable bound (an inequality with continuous
  // columns of one sign and integer columns of the other): the cut separators aggregate through them
  // (MILP_PRESOLVE_OFF=sparsify_protect).
  bool sparsify_protect = true;
  bool clique_merging = true;
  bool clique_extension = true;  // extend set-packing rows by the conflict graph of all rows
  // Propagation over one-of groups and shaving of integer cost columns (presolve/group_prop.hpp;
  // MILP_GROUP_PROP=0 switches it off).
  bool group_prop = true;
  // Integer columns whose values are all congruent modulo a divisor g are replaced by x = g x' + r
  // (PresolveWork::int_divisors; MILP_INT_DIV=0 switches it off).
  bool int_divisors = true;
  // Of two complementary binaries x + y = 1 the member of a packing or partitioning row is the one kept by
  // the doubleton aggregation (MILP_KEEP_MEMBERS=0 switches it off).
  bool keep_members = true;
  // Probing does not lift a row that the fixings of the same pass made redundant (MILP_LIFT_LIVE=0 switches it off).
  bool lift_live = true;
  // Liftings and coefficient tightenings of rows whose coefficients are multiples of 1/1024 (with integral
  // bounds) are computed without a rounding margin, like those of integral rows: 0.25 + 0.75 gives 1, not
  // 0.9999999996, and the row stays a clique (ProbingOptions::lift_dyadic; MILP_LIFT_DYADIC=1 switches it on).
  bool lift_dyadic = false;
  // Probing gives back the outward slack of the continuous bounds its propagation derived, where that is provably
  // valid: liftings round to an integer again on integral data, and continuous columns pinned up to that slack
  // give equivalences (ProbingOptions::exact_slack; MILP_PROBE_EXACT_SLACK=1 switches it on).
  bool probe_exact_slack = false;
  // Rows whose coefficients share one absolute value other than 1 are divided by it (PresolveWork::unit_rows;
  // MILP_UNIT_ROWS=1 switches it on).
  bool unit_rows = false;
  // The integer rounding of dual bound strengthening takes off at most 1e-9 in the binding row's units
  // (1e-9 / max(1, |a|) in the column's), not 1e-9 in the column's: through a coefficient of 1.77e6 the absolute
  // 1e-9 rounded a need of 9.3e-10 down to 0 and cut every feasible point (scaled_lifting 1430003 #4516, wrong
  // INFEASIBLE; T-0205). MILP_DUALBD_ROWEPS=0 restores the old rounding. (Not the opt-in continuous rounding's:
  // its k is a lower bound of the new row, where a smaller allowance tightens instead of loosening.)
  bool dual_bound_row_eps = true;
  bool implied_int = true;       // implied-integer detection on the reduced problem (presolve/implied_int.hpp)
  bool implied_int_dual = true;  // ... including the dual rule
  // ... only columns whose distance from an integer (the sum of the terms' fractions) is at most 1e-9 (T-0138).
  // MILP_PRESOLVE_OFF=implint_frac flags them at any distance, as before ("all" leaves it on).
  bool implied_int_frac = true;
  double probing_effort = 1.0;  // scales the probing work limit
  // Batched probing (probing.hpp): candidates per batch (MILP_PROBE_PAR; 0: off; -1: min(4, threads), off on one
  // thread) and the threads it may use (set by the top-level solve; sub-MIP presolves stay on their one thread).
  int probing_batch = -1;
  int threads = 1;
  // Optional (sub-MIPs): no further round or step once *stop is set or time_limit seconds have passed since the
  // start; the reductions so far are kept. The top-level presolve sets neither (work limits only).
  const std::atomic<bool>* stop = nullptr;
  double time_limit = kInf;

  // Defaults with switches from MILP_PRESOLVE_OFF, a comma-separated list of option names to disable
  // (e.g. "probing,dominated"); "all" disables every reduction except the basic ones.
  static PresolveOptions from_env();
};

enum class PresolveStatus {
  Reduced,     // reduced() holds an equivalent (possibly empty) problem
  Infeasible,  // the problem was proven infeasible
  Unbounded,   // unbounded if feasible (i.e. infeasible or unbounded)
};

struct PresolveStats {
  Index rows_before = 0, cols_before = 0, nnz_before = 0;
  Index rows_after = 0, cols_after = 0, nnz_after = 0;
  long long bound_changes = 0;
  long long coef_changes = 0;
  long long clique_coef = 0, nested_coef = 0, nested_rows = 0, cont_round = 0, cover_round = 0;  // the opt-in coefficient steps
  long long nested_late = 0;  // of nested_rows: removed after the loop (MILP_PRESOLVE_NESTED_COEF bit 4)
  long long dual_eq = 0;  // rows made equations by MILP_PRESOLVE_DUAL_EQ
  long long fixed_cols = 0;
  long long removed_rows = 0;
  long long parallel_rows = 0;
  long long parallel_cols = 0;
  long long dominated = 0;
  long long dual_bounds = 0;  // dual bound strengthening
  long long aggregations = 0;
  long long dual_aggregations = 0;  // binaries substituted by their variable upper bound
  long long substitutions = 0;
  long long subst_implied = 0, subst_fill = 0;  // of those: implied free by other rows; kept rows that grew
  long long cost_cancels = 0;  // costs that aggregations and substitutions cancelled, set to 0 (cost_cancel)
  long long subst_kept = 0;    // coefficients they cancelled to within 1e-14 and kept (subst_keep)
  long long forcing_moved = 0, forcing_kept = 0;  // forcing_price: columns fixed off their bound; rows not forced
  long long probes = 0, probing_fixed = 0, probing_bounds = 0, probing_equivs = 0;
  long long probing_lifts = 0, probing_lift_fill = 0;  // lifted rows; of those, new entries
  long long probing_conflicts = 0;                     // implications between binaries kept (literal pairs)
  int probing_passes = 0;
  long long sparsify_rows = 0, sparsify_removed = 0;  // row combinations; nonzeros removed by them (net)
  long long sparsify_protected = 0;                    // equations not used for their variable-bound columns
  int sparsify_runs = 0;
  long long clique_extended = 0, clique_dominated = 0, clique_fixed = 0;
  long long group_fixed = 0, group_bounds = 0, group_shaved = 0;  // one-of group propagation (group_prop.hpp)
  int group_runs = 0;
  long long int_divisors = 0;  // integer columns rescaled by a divisor
  // keep_magnitude: reductions that crossed the line; columns shifted to a bound; reductions skipped. The input's
  // largest magnitude, the line, and the largest magnitude a reduction would have produced (before any shift).
  long long mag_cross = 0, mag_shifts = 0, mag_skips = 0;
  double mag_input = 0.0, mag_line = 0.0, mag_max = 0.0;
  long long implied_primal = 0, implied_dual = 0, implied_int = 0;  // new by rule; flagged in total
  long long implied_far = 0;  // detected but not flagged: distance beyond 1e-9 (implied_int_frac)
  int rounds = 0;
  double time = 0.0;
};

class Presolver {
 public:
  PresolveStatus run(const MipProblem& in, const PresolveOptions& opt, const Logger& log);

  const MipProblem& reduced() const { return reduced_; }
  // Maps a solution of reduced() to the original column space.
  std::vector<double> postsolve(const std::vector<double>& x_reduced) const;
  // Maps a point of the original column space to reduced() (inverse of postsolve on the kept
  // columns). The result need not be feasible: dual reductions may have cut the point off.
  std::vector<double> crush(const std::vector<double>& x) const;

  const PresolveStats& stats() const { return stats_; }
  // Original column index of each reduced column.
  const std::vector<Index>& col_map() const { return col_map_; }

  // One postsolve step. Fixed: x[col] = rhs. Substitution: x[col] = (rhs - sum terms) / coef, clamped to
  // [lb, ub] (the column's bounds when it was substituted; a clamp only moves rounding errors into the row).
  // A single term on the column itself is a rescaled integer column: x[col] = rhs + g x[col] with terms
  // {{col, -g}} (crush inverts it).
  //
  // Split (merged parallel columns, other >= 0): x[other] holds y = x[other] + coef * x[col]; it is split into
  // x[col] in [lb, ub] and x[other] in [olb, oub] (integral values if integer).
  struct Step {
    Index col = -1;
    double rhs = 0.0, coef = 1.0;
    std::vector<std::pair<Index, double>> terms;  // empty for fixed columns
    double lb = -kInf, ub = kInf;
    Index other = -1;
    double olb = -kInf, oub = kInf;
    bool integer = false;
  };

 private:
  friend class PresolveWork;
  MipProblem reduced_;
  PresolveStats stats_;
  Index orig_cols_ = 0;
  std::vector<Index> col_map_;
  std::vector<char> orig_is_int_;
  std::vector<Step> stack_;  // applied in reverse order by postsolve
};

}  // namespace milp
