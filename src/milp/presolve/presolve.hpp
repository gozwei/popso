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
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/product_partition.hpp"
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
  // A one-sided row that alone keeps a continuous column from moving where its cost allows it becomes an equation; the
  // column then goes out by the steps that take equations (PresolveWork::dual_equations; T-1423). Part of
  // dual_fixing. 1: every such row. 2: from the first round on in which such rows are at least dual_eq_share of the rows
  // left; where they are fewer the step makes little smaller and only changes the search (net12: 0.1 % of the rows, lost
  // on three seeds with 1; T-1222). The sub-MIPs' presolves have it too, each with the share of its own rows. Off;
  // MILP_PRESOLVE_DUAL_EQ=1 or 2 switches it on (MILP_PRESOLVE_OFF=dual_eq).
  int dual_eq = 0;
  double dual_eq_share = 0.05;  // one row in twenty, fixed before any search was run with it (T-1416); no switch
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
  // Columns of the input that a restart keeps (MILP_SUM_COLS=2: the sums of integer columns in the model; T-1227): an
  // equation with one of them substitutes no column out. A sum is a column singleton without a cost, which that step
  // would take out again at every restart. Every other step treats them as any column. Empty: none.
  std::vector<Index> keep_cols;
  // Aggregations and substitutions keep the presolved model's magnitudes at the input's (PresolveWork::
  // keep_magnitude; MILP_PRESOLVE_OFF=magnitude): one that would put a side or an activity term beyond the
  // input's largest (or a floor) first shifts the kept columns to a bound, and is skipped if that is not enough.
  bool magnitude_guard = true;
  // ... without the shift: such a reduction is skipped (MILP_PRESOLVE_OFF=magnitude_shift).
  bool magnitude_shift = true;
  // Threshold pivoting (PresolveWork::pivot_factor; T-0238; on by default since T-0252, MILP_AGG_PIVOT=0 switches
  // it off): an aggregation or a substitution of x_j out of equation i is declined when it adds equation i into
  // one of column j's other rows
  // r with a factor |a_rj / a_ij| above agg_pivot_max (MILP_AGG_PIVOT_MAX, default 1000); a doubleton equation then
  // eliminates its other column if it may. A point holds equation i only to some precision, and row r takes that
  // miss times the factor: the scaled fuzz's near_parallel chain (x1 = (1 - f) y + w, x2 = M x1 + v, v integer)
  // has its optimum within 1e-10 of the first equation only, which the aggregation of x1 multiplied by M (1029
  // to 17438) into a miss of 2e-6 of the second; v was then 2e-6 off an integer, and the presolved model lost
  // the optimum (1410002 #5931, #6528; 2161002 #3814). The limit: 100 changed 29 of the 240 set's presolved models
  // (traininstance2 859 rows -> 3102) and, by the path it opened, lost the optimum of scaled substitution 2381001
  // #2620 (factor 298.5) in another step; 1000 maps a point that holds the equation to 1e-9 to 1e-6 in row r.
  // The faulty pivots' factors (T-0252): 1029.7 (#3814), 8110 (#6528), 17439 (#5931), 172766 (scaled sparsify
  // 1410003 #10252), so 1e4 and above cure only some of them; 1000 cures all four, with #3814 just above it.
  bool agg_pivot = true;
  double agg_pivot_max = 1000.0;
  // The error bound instead of the limit (MILP_AGG_PIVOT=2; T-0276; on by default since T-0621, with agg_pivot on;
  // MILP_AGG_PIVOT=1 restores the limit): substituting x_j out
  // of equation i is declined when a point the answer is judged exact at, which holds equation i only to
  // kAggJudgeTol = 1e-9 beyond the round-off of its terms, would miss one of x_j's other rows r by more than the
  // presolved search holds it to: |a_rj / a_ij| 1e-9 > feas_tol (the limit 1000 above, derived instead of fitted).
  // An exact integer relation (every other column integer with finite bounds, a_ik / a_ij and b_i / a_ij integers in
  // the doubles, magnitudes below 2^53) is accepted at any factor: it carries no miss, x_j is then an implied integer
  // substituted by integer arithmetic. private/analysis/t0276-agg-bound.md has the derivation and the cases.
  // Nested presolves (sub-MIPs) switch agg_pivot off (sub_mip_presolve_options), so this acts in the top presolve and
  // a restart's only. T-0556's first flip failed its timed bar on drayage-25-23 (the bound acts there in a restart's
  // presolve only: 1.20 over 12 seeds, 120 s, 4 threads); T-0617 read it at 0.90 over 48 new seeds (the 1.20 was
  // two seeds of the tail, its A/A had single seeds at 5x).
  bool agg_pivot_bound = true;
  // An aggregation that keeps a continuous column x_k widens the bounds it carries over from x_j, (b - a_j bound_j) /
  // a_k, by their rounding: 4 ulp of (|b| + |a_j| max |bound_j|) / |a_k| (finite bounds only; PresolveWork::aggregate;
  // MILP_AGG_ROUND; T-0537, on by default since T-0549). x_j's bound is known only to an ulp or so (a singleton row's
  // quotient is rounded to the nearest double, inward half the time), and the quotient has its own error; the factor
  // |a_j / a_k| magnifies both. Off (MILP_AGG_ROUND=0, the old behaviour): no widening (the empty-domain test alone takes a tolerance). A singleton row left c0's upper bound
  // 1.586e-8 inside the exact one, the ratio 3826 made that c2 >= 6.07e-5 where c2 = 0 is feasible, and probing then
  // fixed two binaries the optimum has at 0 (scaled_structured 5220001 #2220: -3.17e-8 for -7, arm64 builds, since
  // v0.7.1 or earlier; with a product and a difference fused, b - a_j ub_j is the exact residual; T-0536). Not x_j's
  // whole margin: a point at the widened bound would then put x_j beyond its own bound after postsolve.
  bool agg_round = true;
  // With agg_round, MILP_AGG_ROUND=2 (off; T-0584, T-0581's mode 3): a side is widened by its true rounding only where
  // that can be shown. The equation must be exact (only steps that record their rounding have touched it, and none
  // rounded) and x_j's bound must come from a source that cannot lie inward of its exact value (the input, a relaxed
  // propagation bound, a singleton row's quotient on the outward side, such an aggregation). The translation is then
  // evaluated error-free: the plain value where that is exact or already outward, else rounded outward by its own
  // error. Every other side keeps the full widening above. PresolveWork::aggregate has the argument.
  bool agg_round_exact = false;
  // Two parallel continuous columns merged into y = x_k + s x_j get y's bounds lb_k + s lb_j / ub_k + s ub_j (the
  // pairs by the sign of s) widened by their rounding: 4 ulp of (|bound_k| + |s bound_j|) (finite bounds only;
  // PresolveWork::parallel_cols; MILP_PARCOL_ROUND; T-0545, on by default since T-0602). Where the two terms nearly
  // cancel, the sum keeps the absolute error of the terms: the product s bound_j rounded (two roundings without a fused
  // multiply-add) and a bound that a singleton row's quotient left half an ulp inside the exact one. Off
  // (MILP_PARCOL_ROUND=0, the old behaviour, since v0.5.0): the sum rounded to nearest,
  // up to an ulp of |s bound_j| tighter than the exact one, which a row y - b <= t with t between the two bounds turns
  // into b = 1 (the directed search of T-0545 lost the optimum 0 for 9.99 on such models, both with and without the
  // fused multiply-add). The cost: a point at a widened bound lies up to the widening outside what the original
  // columns can hold. Postsolve's split (Step::widened) keeps y when the miss is within kSplitTol of a bound and
  // otherwise puts both columns at their bounds (the miss then in the rows): at 1e11 the widening is 1e-4, and a
  // search that ends at that bound is re-solved without presolve where the exact bound does not hold the rows. On
  // 900 models with y pushed to that bound (T-0545's review), re-solves 101 off, 54 on (178 with the plain split).
  bool parcol_round = true;
  // A cost that an aggregation or substitution cancels to within 1e-14 of its terms becomes 0 (PresolveWork::
  // substitute; T-0134). MILP_PRESOLVE_OFF=cost_cancel keeps the round-off (as before; "all" leaves it on).
  bool cost_cancel = true;
  // ... only where the rounding can account for it: within how far the step's result may lie from the cost that the
  // input's author meant, from the costs' own records (every rounding of the steps that made them, and half an ulp
  // where an input cost is a rounded decimal: input_doubt), this step's rounding and the equation's decimals, each
  // exact; the 1e-14 stays the floor where a step has rounded the equation's coefficients and nothing records by how
  // much, and for probing's equivalences with other than integral coefficients (PresolveWork::cost_step_err;
  // MILP_COST_CANCEL_ROUND=1 switches it on; T-0946). Off: two aggregations of costs about 2^45 left -0.2 =
  // -2^45 + (2^45 + 0.4) - 0.6 as -0.203125, some 25 ulps of the terms against the band's 45, and it went: -20 against
  // the optimum -25 (prod2:1:23 of the adversary; 222 of its 501 lost of 20,000).
  bool cost_cancel_round = false;
  // Free continuous columns that two limits keep in the model (MILP_FREE_COLS=k: bit 1 is the first rule, bit 2 the
  // second; 3, both, is the default since T-1389, 0: off; T-1369). 1: the substitution of equations takes a continuous
  // column without any bound although an integer column of the row has a coefficient more than 100 times as large
  // (substitute_equations; not without `substitution`). 2: two free continuous columns that are the same in every row to
  // the last bit are merged although their costs differ, where that is within the rounding recorded for the two costs,
  // the record of cost_cancel_round, which it then keeps (parallel_cols; not without `parallel_cols`). Not with
  // cost_cancel_round, which decides by that record what cancels: there an unknown rounding has to stay finite, here it
  // has to stop the merge. Off: neos-4984115-canche keeps thousands of free columns behind x - y - 200000 z = 0, and pairs
  // of them whose costs differ in the 15th digit: a ray of the LP that no row sees, so that every bound is minus infinity.
  int free_cols = 3;
  // A coefficient that an aggregation or substitution cancels to within 1e-14 of its terms becomes 0 only if the
  // term it leaves out is round-off or at most 1e-9 (its column's range times it); else it stays (PresolveWork::
  // substitute; T-0138). MILP_PRESOLVE_OFF=subst_keep zeroes it at any range, as before ("all" leaves it on).
  bool subst_keep = true;
  // A coefficient or a cost that an aggregation or substitution cancels stays where it is data, not round-off
  // (PresolveWork::substitute, cancelled_data; MILP_SUBST_EXACT=1 switches it on; T-0750). Data: both rows are the
  // input's to the bit so far (the record of agg_round_exact, which the switch keeps by itself; a cost has its own), the
  // value, computed from the error-free numerator a_rk coef - a_rj a_k and not from the rounded factor a_rj / coef, is
  // not zero, and it is more than four times what the input's numbers, read as decimals rounded to doubles, could leave
  // of an exact cancellation (0 for integers to 2^53 and short binary numbers: input_doubt; four, as an input may
  // itself be computed and an ulp off, 0.30000000000000004). So 3 x 0.1 - 0.3 = 2.8e-17 stays round-off (such a pivot:
  // T-0138), and 1 / (1 - 2^-50) - 1 does not. Rows that a division has rounded (by 3, or by a P that is no power of
  // two) are not exact, and the old rule holds for them. Only values whose term exceeds 1e-9 over the
  // column's range are kept. Off: anything within 4 ulps of its terms is round-off whatever its origin, and nothing is
  // recorded for a column without a bound: p = P q, w = P p, v = w - q, w - v <= 1 with P = 2^25 left q without a row,
  // "unbounded", and the search without presolve answered 0 for -1 (default settings, since v0.7.1 or earlier); a cost
  // of 64 - (192 + 3 x 2^-41) / 3 likewise became 0 (0 for -0.375).
  bool subst_exact = false;
  // A row that is a near copy of an equation (the same columns, every coefficient the same multiple of the equation's to
  // within 4e-9, not all of them exactly) becomes its exact difference from that multiple, before any other step, while
  // both rows are the input's (PresolveWork::copy_differences; MILP_COPY_DIFF=1 switches it on; T-0851). Not where the
  // difference is what rounding the input's decimals leaves, nor where it moves the row by at most a tenth of the
  // tolerance over the columns' bounds. Off: the two rows reach the substitutions, sparsify and the LP as they are, and
  // what tells them apart is the round-off of whatever subtracts them first.
  bool copy_diff = false;
  // The same step for a copy whose difference is no more than rounding the input's decimals leaves, where the rounding
  // decides nothing: the difference is one term with side 0, of the same sign in the doubles and in the decimals as
  // written, so the row says x <= 0, x >= 0 or x = 0 in both readings (PresolveWork::copy_differences;
  // MILP_COPY_DIFF_LAST=1 switches it on, with or without copy_diff; T-0860). Any other last-bit copy stays as it is:
  // what it says can be the rounding's, the file as written unbounded. Only for a problem in the user's own numbers: the
  // caller switches it off for a restart, a sub-MIP and shifted or scaled columns (SearchOptions::as_given), where an ulp
  // between two rows is what an earlier step rounded.
  bool copy_diff_last = false;
  // A coefficient that a substitution cancels, and that would stay, is judged by its exact value: the digits that this
  // step and the substitutions before have rounded away are recorded per coefficient (PresolveWork::coef_round). It goes
  // where that is 0, or its term at most 1e-9 over the column's range; else it stays, at that value where the two differ
  // by more than that; one that the record does not know stays as it is. Postsolve computes the substituted columns from
  // the exact coefficients where the point misses the model otherwise (T-0861, T-0867: dropped as T-0861 built it, a
  // real difference of 2^-44 z with z up to 2^27 lost the optimum). The default since T-0867; MILP_SUBST_ROUNDOFF=0
  // switches it off: the round-off of the last step alone is known (4 ulps of the terms, subst_keep), and an earlier one
  // that a cancellation has magnified is data, or data the sum of the two. Two equations with
  // c0 = (-4096 c3 + 131072 c2) / 26624 left 630 c2 of 57974 - 57344 with the rounding of the 57974, the second step
  // 1.1e-13 c3 of 29.5 - 29.5 in a third row, and that row read c3 = 0: 0 against the optimum -2^46 (default settings
  // from v0.16.0 until T-0867, "unbounded" before; unbounded_random_near_rays 8510101 #2156).
  bool subst_roundoff = true;
  // With subst_roundoff: each row also knows its sides as the exact rows give them, combined with the exact quotients
  // whose coefficients subst_roundoff records (PresolveWork::xside_). After a substitution a side's rounding record is
  // cut to what those sides and the coefficients' records leave, where that is less, and a side that the step moved out
  // to its exact side (fix_side_exact) goes back in by as much, at most as far as it went (MILP_EXACT_SIDE_RECORD=1
  // switches it on; T-0926). Off: the record is that of the rows combined with the rounded quotients, in which the
  // quotient's rounding is the free columns' residual, which nothing records; a coefficient stored at its exact value
  // takes that rounding in a second time. Unfused (x86-64), x out of a row with f = -45 carried the rounding of z's
  // coefficient into a third row's record as 4.7e-6 and its side 0 moved out to that, where the exact rows leave 0: the
  // optimum 7.6e-6 read 1.2e-5 (19 of T-0861's review's 41 on x86-64, with subst_roundoff on or off). The exact value
  // also decides for a cancelled coefficient that goes as a few ulps of the terms: where it is data (its term beyond
  // kDropTol) it is stored at that value, as subst_roundoff stores one that stays (unfused, z's 1.8e-15 for the exact
  // -5.7e-14 went, and the optimum -5.7e-14 2^27 with it); only between rows that substitutions alone have changed, whose
  // coefficients' roundings are all recorded, and only beyond what the input's decimals leave of an exact cancellation
  // (0.33 - 1.1 (0.33 / 1.1) is 0 as written; PresolveWork::xdoubt_).
  bool exact_side_record = false;
  // ... that last rule, about cancelled coefficients. No switch of its own: the caller takes it away for a restart, a
  // sub-MIP, a second pass and shifted or scaled columns (as copy_diff_last; SearchOptions::as_given), since it reads the
  // decimals of the user's numbers, and a presolved row's coefficients carry roundings that no record tells.
  bool exact_side_keep = true;
  // A forcing row's slack has a price: the continuous column that it pays most is fixed off its bound where the row
  // is exact (the row its only one), and the row is not forced when the rest could cost the objective more than
  // 1e-6 (T-0139). MILP_PRESOLVE_OFF=forcing_price: every column at its bound, as before ("all" leaves it on).
  bool forcing_price = true;
  // ... and a forcing row whose slack a continuous column could pass on to another row (one that its bound there
  // makes tighter) is not forced: what that row pays for it is not known (PresolveWork::propagate; T-0371). 3, the
  // default since T-0501: the slack without what propagation's margin on the columns' bounds adds to it, which is
  // none of the model's (T-0431), and only one that moves the other row by more than 1e-9 (T-0493). The other values
  // of MILP_FORCING_LOCKS: 2, as 3 but by more than 1e-12; 1, as 2 but with that margin; 0, every such row is
  // forced, as before.
  int forcing_locks = 3;
  // ... and the slack that decides all of it (whether the row is forcing, and the three tests of what its columns
  // give up) is the one without the rounding of its activity and side, where that is the larger: at a side of 7.6e8
  // half an ulp is 6e-8, all of a column's term, and the row read as forcing at slack 0 (PresolveWork::forcing_slack;
  // T-0706). The half ulp of a continuous bound that presolve derived counts too. It only keeps rows or prices their
  // slack, and forces none that the slack in doubles does not. On by default since T-0830; MILP_FORCING_EXACT=0 gives
  // the slack in doubles alone, as before.
  bool forcing_exact = true;
  // Without forcing_exact: the rows that it would decide otherwise are counted (PresolveStats::forcing_short) and forced
  // as before; the presolve is the same. On with MILP_ANSWER_REPAIR=1 (the default since T-0938), which leaves the
  // answers of such a solve alone.
  bool forcing_count = true;
  // A row that its columns' bounds miss by more than its own tolerance (1e-6 absolute, what it carries and 4 ulp), not
  // only by more than 1e-6 of its side, ends the presolve as infeasible when propagation proves the same from the
  // given problem with every tolerance allowed (PresolveWork::infeasible_beyond_tolerance, once a presolve). 1e-6 of
  // the side is 6.3 at 6.3e6, and a row missed by 5 went through, then read as forcing and was removed: the presolved
  // problem was UNBOUNDED for an INFEASIBLE one (the postsolve check sees the point and solves again without
  // presolve). It only adds verdicts (T-0726). On by default since T-0938; MILP_ROW_INFEAS_ABS=0 switches it off.
  bool row_infeas_abs = true;
  // Propagation's implied bound of a continuous column is moved out by a margin for the rounding of the row's activity,
  // but where an integer lies within that margin it was taken there, and the margin given up: where the activity
  // cancels, up to the whole margin inside the exact bound (a 4 x 4 LP with a term of 1.5e20: OPTIMAL -168 for -24576; a
  // small MIP: -12962 for -12991). On: the integer is tested against the row without rounding error; where it lies
  // inside the exact bound by 1e-9 or more (in the units of a row of the column, or of the objective), that bound is
  // stored instead, rounded outward (T-0729). Off until measured; MILP_IMPLIED_MARGIN=1 switches it on.
  bool implied_margin = false;
  // Before anything else, binaries that the input's equations over them and integers with the coefficient +-2 decide
  // modulo two are fixed, where a whole component of them is decided (parity_fix.hpp; T-0737). It reads the input's
  // sides and bounds as exact: solver.cpp asks for it in the first presolve of an unchanged model only, and the sub-MIPs'
  // presolves never do it. On since T-0898; MILP_PARITY_FIX=0 switches it off.
  bool parity_fix = true;
  // Before anything else, the input's equations over integers with whole coefficients are searched for some that add up to
  // an even number equal to an odd one: then the model is infeasible (parity_infeas.hpp; T-1337). It reads the input's
  // numbers as exact: solver.cpp asks for it in the first presolve of the user's own model only (SearchOptions::as_given),
  // and the sub-MIPs' presolves never do it. MILP_PARITY_INFEAS: 0 switches it off; 1, those equations; 2, the default since
  // T-1422, also with the inequalities that hold with equality at every point because supply and demand add up to the same
  // number (T-1411).
  int parity_infeas = 2;
  // Before the first round, rows that hold the same entries in all columns but one integer column bound that column: the
  // upper side of one and the lower side of the other leave only its two coefficients (near_rows.hpp; T-1417). It compares
  // the input's numbers without rounding: solver.cpp asks for it in the first presolve of the user's own model only
  // (SearchOptions::as_given), and the sub-MIPs' presolves never do it. Off; MILP_NEAR_ROWS=1 switches it on.
  bool near_rows = false;
  // The solve's memory limit in MB, read by near_rows only: it takes at most a quarter of it, or is left out. 0: no limit.
  long long mem_limit_mb = 0;
  // Interchangeable items (rows with the entries +-1 over integers whose columns match one to one) are merged into one
  // row over their sums, on the input and once more on the presolved problem, which is then presolved again;
  // postsolve() splits the sums (merge_items.hpp; T-0962). Exact on any input; solver.cpp asks for it in the first
  // presolve of a solve only (a restart's problem is that presolve's output), and the sub-MIPs' presolves never do it.
  // On by default since T-0993; MILP_MERGE_ITEMS=0 switches it off.
  bool merge_items = true;
  // Before anything else, rows that hold at every integral point are added where the input has the products of a column
  // with every member of an exactly-one row: sum_i y_i = x (or >= x); at 2 also y + y' <= z for two exclusive columns;
  // at 3 only the equation, where every product is exact (product_partition.hpp; T-1050, T-1299). Nothing is taken
  // away. solver.cpp asks for it in the first presolve of a solve only, and the sub-MIPs' presolves never do it. 3 by
  // default since T-1317; MILP_PRODUCT_PARTITION=0 switches it off.
  int product_partition = 3;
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
  // ... with a row combined by |lambda| > 1 divided by the power of two 2^k >= 1 + |lambda| (exact), so that a point
  // within the tolerance of r and e is within it of the new row (MILP_SPARSIFY_TOL=0 switches it off; T-0159).
  // On by default since T-0427. Off: the new row as it is.
  // r += lambda e moves a point's violation of r by lambda times its violation of e, and the reduced problem checks
  // the new row at the same absolute tolerance: lambda 6.77 made e's 1.4e-7 9.5e-7 on r, and with the rounding of
  // the new coefficients (5.9e6 times 2502) the planted optimum missed r by 1.66e-6 (scaled near_integral 2160001
  // #8318: one unit above it; 797.95 times 2.7e-7 in #3883: INFEASIBLE). Rows of integer columns with integral
  // coefficients are not divided: their combinations are integral rows too, which a point with integral integers
  // meets exactly or misses by at least 1. Capping |lambda| at 1 instead cured the same cases but, the combinations
  // not made, other steps reduced the models differently: 9 new tolerance-level cases in the scaled sparsify fuzz.
  bool sparsify_tol = true;
  // ... not when the new row would be only the round-off of two near-parallel rows (PresolveWork::sparsify;
  // T-0540; the default since T-0552, MILP_SPARSIFY_PARALLEL=0 switches it off): r has no column outside e, e none
  // outside r, and every coefficient the new row keeps is cancelled to within 1e-9 of its terms. The combination is
  // not made. Off: probing
  // lifted a row to e / 6.743 up to 7.4e-11, sparsify's r += -0.1483 e dropped the binary's 2.98e-8 as round-off and
  // left 7.38e-11 x >= 2.98e-8, which the LP's row scaling read as x >= 403.6: the up child at the root, which holds
  // the optimum, closed (scaled_lift_round 4270009 #9856: 0.7431 for -8.0717 when the helper thread's local MIP is
  // not first; since v0.15.1; T-0539). The sparsify analogue of subst_drop_cap's cap_row.
  bool sparsify_parallel = true;
  // A singleton inequality's bound on a continuous column is widened by the rounding of its sides where the exact
  // side is the looser one, in the column's units, before it is applied (PresolveWork::row_pass; elb_ / eub_ / |a|;
  // MILP_SINGLETON_CARRY=0 switches it off; T-0365). elb_ / eub_ are the exact sides of the original rows the row
  // stands for minus its sides, read in its stored coefficients: each step's rounding computed exactly (TwoSum,
  // FMA), signed, and the terms its stored coefficients leave out (their rounding, round-off dropped) over their
  // columns' bounds. The row's margin (xtol, recorded in cmargin_) is presolve's own bookkeeping, and the presolved
  // model took the bound as written. Parallel rows merged r0 (an equation at 1.2e9) into r6, leaving out the
  // round-off of their coefficients (2e-7 at x4 = -6.8e7), sparsify combined r1 with r6 (r1 += -0.2252 r6), probing
  // fixed x4, and r1 became the singleton 0.0008 x5 in [0.125, 2.125], its exact upper side 8.5e-8 above:
  // x5 <= 2655.75127813, the optimum's x5 is 7.6e-5 above it, and with x5 held there the kept r6 needed x1 = 1
  // (scaled sparsify 3570001 #9077: -35.25 for -47.25 since MILP_AGG_PIVOT's flip, T-0252; T-0363). Not the whole
  // carry (carry_, T-0116), nor xtol: the rest of the carry is tolerances (a point within a row added into this one,
  // a fixed column's margin), and the LP's point sits on the widened bound and spends them (the standard presolve
  // fuzz, the point within 1e-6 of the original rows: 150 cases missed it by up to 2.9e-5). Not a bound on the
  // rounding either (2 eps per side magnitude): 1e-7 of x through an objective coefficient of -7985 put the presolved
  // optimum beyond the judge's band (the long scaled fuzz: 8 cases, tight_row 3620002 #9842 among them); signed,
  // the errors cancel. Not equations: a fix widened by ulps left its column in play, propagation then dropped
  // another row as redundant and the point missed it by 1 (a re-solve); a fix charges its margin into the column's
  // rows (fix_col). Off: the bound is the row's sides divided by a. On by default since T-0381.
  bool singleton_carry = true;
  // A singleton row's bound on a continuous column, the row's side divided by a, is rounded outward: the nearest double
  // where that is not inside the exact quotient (the division's remainder, exact, says which), else the next one out
  // (PresolveWork::row_pass; MILP_SINGLETON_OUT=0 switches it off; T-0705). The nearest double lies inside the exact
  // quotient half the time, and every step that takes the bound as it stands takes that error, magnified by the
  // column's coefficients: 25 x <= 3599984 gave x <= 143999.36 - 1.4e-11, dual fixing put x there, and the equation
  // 100 x + 2.98e-7 y = 14399936.000007749 read y = 26.0047 where the optimum has y = 26, the largest y that leaves a
  // binary at 0 (OPTIMAL 1 for 0, 3 rows x 3 columns, default settings from v0.7.1 on; T-0693's chain family). agg_round
  // widens such a bound only where an aggregation carries it over. Here and not in the steps that read the bound: this
  // is the one place that knows the quotient's error. With singleton_carry the two errors add, both outward. Not
  // equations (a x = b, one row): the column goes to the nearest double as before. Off: the nearest double. On by
  // default since T-0938, together with MILP_ANSWER_REPAIR=1: a point on the outer double can miss the row by more than
  // 1e-6 (solver/answer_repair.hpp).
  bool singleton_out = true;
  // A singleton row a x in [lo, hi] on an integer column stays in the model, beside the bound it gives, while an end of
  // the column's domain misses the row by more than feas_tol and the rounding recorded for that side
  // (PresolveWork::row_pass, end_misses; MILP_SINGLETON_INT=1 switches it on; T-0809). row_pass() rounds the bound with
  // all the tolerance that the steps carried into the row (carry_; T-0116: no infeasible verdict within rounding); the
  // row then went, and nothing was left to say that the integer misses it: 1.239e8 x >= 6.91e-6 with a carry of 0.002
  // gave x >= 0, and the presolved optimum was 2.54 where the model's is 8.37 (scaled_lift_round 8040002 #691; the
  // postsolve check caught it and solved again without presolve). Kept and not cut off: the point that the carry stands
  // for may be there, so the search decides, and an infeasible verdict is not taken from a presolve that kept such a row:
  // Presolver::run presolves again without the switch, solve() solves again without presolve. Meant for use with
  // redundant_abs: without it propagate() mostly drops the same row first, as redundant within 1e-9 of its side (of the
  // ten models this was made for, one is cured by this switch alone). Off: the row goes with its bound.
  bool singleton_int = false;
  // The variable bounds of one column over binaries of which at most one can be 1 become one row: y >= 3 x1, y >= 2 x2,
  // x1 + x2 <= 1 give y >= 3 x1 + 2 x2 (presolve/vi_agg.hpp; T-0967, after Chen et al., arXiv:2607.04313). 1 (since
  // T-1210): for a column y that is no binary; 2: for a binary y too (x1 <= y, x1 + y <= 1). At the start and before the
  // clique extension and probing. 0 (MILP_VI_AGG=0): the rows stay as they are.
  int vi_agg = 1;
  // The rows x1 <= y, x2 <= y (or x1 + y <= 1) of binaries of which at most one can be 1 become one row, once: after the
  // cheap reductions, before the first clique extension and probing, and only where the rows that go are worth more than
  // the scan that finds them (T-1046; on since T-1210, MILP_VI_BINARY_EARLY=0 switches it off). Not in a sub-MIP or a
  // restart, and not beside vi_agg = 2, which merges such rows in every pass. Off: only vi_agg merges.
  bool vi_binary_early = true;
  // Row propagation that takes a binary together with the columns it bounds (presolve/vi_prop.hpp; MILP_VI_PROP switches
  // it on; T-0967). 1: the rows; 2: also the objective, between obj_lower and obj_upper; 3: also pairs of literals, whose
  // conflicts go to probing, the clique extension and vi_agg. Only integer columns get bounds. Off: a row's least
  // activity is the sum of its terms' least values, and probing alone sees the implications.
  int vi_prop = 0;
  // vi_prop = 2: only points with an objective (internal, with the offset) in [obj_lower, obj_upper] have to stay. The
  // caller sets them where it has a point at obj_upper or needs a better one (a restart, a sub-MIP).
  double obj_lower = -kInf, obj_upper = kInf;
  bool clique_merging = true;
  // The clique merging removes a pair row x + y <= 1 only together with the addition of a clique row that contains both
  // columns (merge_cliques' keep_uncovered; T-1380; on since T-1422, MILP_CLIQUE_MERGE_KEEP=0 switches it off). Off: a pair
  // row that is the only one left in its clique goes without one, and the presolved problem may be a relaxation, whose
  // points the check on the original rows refuses.
  bool clique_merge_keep = true;
  bool clique_extension = true;  // extend set-packing rows by the conflict graph of all rows
  // Propagation over one-of groups and shaving of integer cost columns (presolve/group_prop.hpp;
  // MILP_GROUP_PROP=0 switches it off).
  bool group_prop = true;
  // The one-of group propagation reads a row with the tolerance propagate() reads it with: an integer column's
  // bound from row i keeps the points that miss the row by up to 1e-6 max(1, |side|) plus the allowance presolve
  // carried into it (carry_), that tolerance divided by |a| in the column's units (GroupPropOptions::row_tol;
  // MILP_GROUP_TOL=0 switches it off; T-0373). Off: 1e-6 of the bound's magnitude whatever |a|, while the
  // infeasibility test of the same rows reads the side's tolerance: substitutions at 9.2e8 left the side 754 as
  // 754.00000001106, coefficient tightening carried that into the coefficients, and the row became
  // -1.0000000110618554 x3 - 1.1061855431648837e-08 x4 >= -1.0000000000024 (carried 6e-6). The optimum x3 = 1
  // misses it by 1.1e-8; shaving tried x3 = 1, the row gave x4 <= floor(-0.9998) = -1, and x3 was fixed at 0
  // (scaled_divisor 2161003 #825: -15 for -20, since v0.16.1 or earlier). Magnitudes of 1e3 suffice: a lift's margin
  // left x1_0 with the coefficient 2.1e-7 (kept since subst_drop_cap), the optimum meets that row exactly, its
  // activity rounds one ulp (4.5e-13) short, and the row gave x1_0 >= 4.5e-13 / 2.1e-7 = 2.2e-6, rounded up to 1
  // (scaled_vub 4500001 #10289: 2.5 for 0, new in v0.17.0; T-0452). On by default since T-0456.
  bool group_tol = true;
  // An equation multiplied into other rows has the side nearest its exact side (PresolveWork::exact_equation;
  // MILP_SIDE_EXACT=1 switches it on; T-0385). The exact side is the stored one plus its recorded rounding (elb_ /
  // eub_, see singleton_carry). A substitution or aggregation of a continuous column from the equation, and sparsify
  // adding it to a row that is not integral, first move its side to the stored side plus the middle of that rounding,
  // rounded once (a row of integer columns with integral coefficients keeps its side). Off: the stored side goes into
  // the other rows times the factor, and into postsolve: a magnitude shift at 2e9 left two equations' sides (2359.07,
  // -13.66) 1.57e-7 and 2.85e-7 short, substitutions from them (factors 40.75 and 15.3) left a third row 6.4e-6 and
  // 4.3e-6 tighter than its exact side, against the search's 1e-6, and the optimum, which meets the original rows
  // within 5e-9, was cut off (scaled_sparsify 3000003 #9964: 7.75 for 5.25; scaled_implint 3670002 #5683: 8.56e-8
  // times 978, 6 for 2; since v0.16.1 or earlier). On by default from T-0413 to T-0519 (in no
  // release): a side moved by one ulp (2.4e-7 at 1.3e9), as intended, sent another row's rounding the other way,
  // propagation divided that by a coefficient of 1e-4 into a bound, and the root LP called a model whose feasible
  // set is 9.4e-9 wide infeasible (scaled_substitution 4730013 #11686: INFEASIBLE for 0; T-0518). The two cases
  // above stay right without it, through other defaults since v0.17.0.
  bool side_exact = false;
  // A fixing that leaves a row's inequality side tighter than its exact side by more than 1e-12 of the side moves it
  // out to the exact side (PresolveWork::widen_fixed_side; MILP_FIX_SIDE_EXACT=0 switches it off; T-0412). The exact
  // side is the stored one plus its recorded rounding (elb_ / eub_, see singleton_carry), rounded outward; a row of
  // integer columns with integral coefficients keeps its sides, and equations are side_exact's. Off: the rounding of
  // a magnitude that a fixing cancels stays in the side, which nothing reads for a row of several columns: coefficient
  // tightening ran on a row while it held a column at 1.6e8 (12.84 x7, 2e9), its side's update rounded at ulp(2e9)
  // (1.15e-7), the column's removal by 3.2e-8 more, and the row of magnitude 22 left the optimum 4.7e-8 inside its
  // exact side but 1.07e-7 outside the stored one; a lift then made the stored side's miss a constraint (a coefficient
  // of 1.1e-7) and the search lost the optimum (scaled_covering 3960003 #1888: 28 for 24, since v0.16.1 or earlier).
  // On by default since T-0413.
  bool fix_side_exact = true;
  // The columns that presolve fixes move their rows' sides by the exact sum of a v: after a pass of fixings a side more
  // than 1e-9 from its exact value goes there, inward too and in integral rows too (fix_side_exact does neither), and
  // the rounding that the row carries for them (2 eps of the largest number, each) is replaced by what is left
  // (PresolveWork::settle_fixed_sides; MILP_FIXED_SIDE_EXACT, T-0683; fixed_sides.hpp has the rule and the solve's
  // other half, for the columns the model fixes). 0 (off; the default until T-0830): 24 fixed integer columns whose
  // terms near 2^34 sum to 1.07e-5, and to 0 in doubles, left -Z <= 0 for -Z <= -1.07e-5, with 1.1e-4 carried, and the
  // binary Z = 0 was the answer, for 1 (since v0.7.1 or earlier). 2 (the default since T-0830, as fixed_side_exact_level()
  // when MILP_FIXED_SIDE_EXACT is not set): the 1e-9 times the least |a| of the row's unfixed columns where that is less
  // (T-0724): a side 9.4e-10 off moved a column of coefficient 5.7e-6 by 1.6e-4. 1: the 1e-9 alone.
  int fixed_side_exact = 2;
  // A continuous column that presolve fixes brings the rounding of its own value into its rows' recorded rounding (elb_
  // / eub_, see singleton_carry; PresolveWork::ValErr; on by default since T-0830, MILP_FIXED_VALUE_ERR=0 switches it
  // off; T-0756). Each continuous
  // bound carries what the same step in exact arithmetic would have made of it: the model's own bound is exact, the
  // quotient of a singleton row, an implied bound of propagation, a bound carried over by an aggregation, a shifted and
  // a merged one have the error of their own operations (computed, not bounded by a tolerance) and those of the sides
  // and bounds they read. Fixed at v, the column adds -a times the exact value less v to each side's record. Off: the
  // record counts the sums' and products' rounding at v only, as if v were exact: x0 <= 2560 / 380.5625 is stored 1.5e-16
  // low, 192 x0 went into a row without it, that row gave x2 >= 1.94866943359375 (1.5e-14 high), and 1038213016 x2 left
  // a singleton row x1 <= 628.97 where the exact side says 629.00006 and the optimum has x1 = 629 (T-0683's iint
  // 6839 #2447: -15703 for -15727, #6724; since v0.7.1 or earlier). Not to be switched on without coef_err_range
  // (T-0718: ratio 7562 #6025 is wrong with it alone).
  bool fixed_value_err = true;
  // A term that a row's stored coefficients leave out (the rounding of a substituted coefficient, one of sparsify or of
  // a parallel row, a coefficient dropped) counts in the row's recorded rounding (elb_ / eub_, see singleton_carry) at
  // the size its column can still have when the record is read, not at the size of the bounds the column had when the
  // term was left out (PresolveWork::Charge; on by default since T-0830, MILP_COEF_ERR_RANGE=0 switches it off;
  // T-0772). The step that makes a bound
  // of x_j out of the row takes x_j's own term at that bound, and the term of a column substituted out of the row goes
  // over to the columns of its equation. The record only gets tighter and still holds the exact sides, up to the
  // rounding of its own sums, which is charged. A side that was moved out to its exact side with such terms in the
  // record comes back in as they get smaller; until then the steps that a looser side would mislead (dual arguments, a
  // redundant row) read the side the present bounds give (inner_side). A column without two finite bounds is not in the
  // record, on or off.
  // Off: 7.1e-16 x0 with x0 >= -2^28 entered a record as 1.9e-7, the row then fixed x0 at -698.6 (where it is
  // 5e-13), with fixed_value_err 2^24 x0 took 0.255 of it into another row's side (the exact one is 7.8e-7 away), and
  // the point returned missed that row by 0.255 (T-0756's ratio 7562 #6025).
  bool coef_err_range = true;
  // Where propagation makes a row's side a continuous column's bound, the side is first widened by its recorded
  // rounding if its exact side is the looser one (elb_ / eub_, see singleton_carry; PresolveWork::propagate;
  // MILP_PROP_SIDE_CARRY, off; T-0520). The row keeps its side. Off: propagation's own margin, 1e-12 of the row's
  // magnitudes, does not see the rounding of a larger magnitude that a substitution cancelled: one from an equation at
  // 2e9 left a row's upper side 2.476e-7 (an ulp there) tighter than exact, with side_exact on, which the coefficient
  // 1.0e-4 made 5e-4 on x3's upper bound: every feasible point cut off, INFEASIBLE for the optimum 0
  // (scaled_substitution 4730013 #11686; T-0518).
  bool prop_side_carry = false;
  // The recorded rounding of a side (elb_ / eub_, see singleton_carry) is that of the side stored, in builds that
  // fuse a product and a sum too (clang on arm64; gcc builds do not, and there the switch changes nothing;
  // MILP_SIDE_RECORD; T-0485). A mask: 1 the two places below, 2 three more, 3 all (the default since T-0487); 0 off.
  // 1: off, a substitution records the rounding of side - fl(f rhs) and stores the fused side - f rhs, which can be
  // the neighbouring number, and side_exact, which trusts the record, then moves an equation's side one ulp the wrong
  // way: 7.5e-9 at 5.27e7, which a coefficient of 4.9e-4 made 1.5e-5 on the next column's bound, against its 1e-6:
  // INFEASIBLE for -11.75 (scaled_substitution 4780003 #9734, with side_exact on). Sparsify counts the rounding of
  // its product twice. On, the product is named in both, and not fused.
  // 2: off, where a fused difference cancels, the record of a substituted coefficient, of a substituted equation's
  // new sides and of a tightened coefficient's side counts the product's rounding twice. On, the record is exact, the
  // values stored stay (step_residual). No wrong answer is known from these.
  int side_record = 3;
  // A substitution stores a row's new side as the double nearest the exact s - f rhs (one rounding, std::fma: the
  // same on every platform), and moves the side's recorded rounding (elb_ / eub_) by the step from fl(s - fl(f rhs)),
  // the value whose rounding side_move records (PresolveWork::substitute; MILP_SIDE_NEAREST; T-0603, on since T-0611,
  // =0 switches it off). The nearest double can be tighter than the exact side by up to half an ulp; the record then
  // holds that step, and whatever reads the side with its record (singleton_carry, side_exact, fix_side_exact, ...)
  // reads the exact side. An inequality's side that its record leaves tighter than the exact side by more than 1e-12
  // of it (f's own rounding times x_j, side_drop) moves out to the exact side, rounded outward, as after a fixing
  // (widen_fixed_side, with fix_side_exact): substituting az1 out of an equation at 2e9 (f = 1 / -2.2767, not a
  // double) cancelled 8.8e8 to a side of 259, exact to 5.7e-14 but 2.2e-8 tighter than the row, which av1 (2.0e-5 in
  // the row, cost -0.061) made 6.6e-5 of the objective: -6.000826348 for -6.00089229212 (scaled_tight_row 2165003
  // #5191 with MILP_REDUNDANT_ABS=1; T-0611). The count is of the sides stored otherwise than off.
  // Off (side_record's bit 1, the default until T-0611), the side is fl(s - fl(f rhs)): probing's equivalence put p4 =
  // -134217772 + 2160 b0 into a row at 6.9e10 with f = -512.86, its side became -871.8657531738281, 5.28e-6 tighter
  // than the exact -871.8657584580233 (a double), the optimum's only integer point missed it by 1.59e-6, and strong
  // branching closed the root's last child on a Farkas verdict within tolerance: INFEASIBLE for -117.931211754 at 1
  // thread on arm64 (scaled_near_parallel 5560003 #11610, from v0.17.1 until T-0611; T-0600). Builds that do not
  // fuse a product into a sum (gcc, x86_64) store that side off in every version. Off, with side_record's bit 1 off,
  // arm64 builds store the fused (nearest) side and record the rounding of the other one.
  bool side_nearest = true;
  // Integer columns whose values are all congruent modulo a divisor g are replaced by x = g x' + r
  // (PresolveWork::int_divisors; MILP_INT_DIV=0 switches it off).
  bool int_divisors = true;
  // Of two complementary binaries x + y = 1 the member of a packing or partitioning row is the one kept by
  // the doubleton aggregation (MILP_KEEP_MEMBERS=0 switches it off).
  bool keep_members = true;
  // Probing does not lift a row that the fixings of the same pass made redundant (MILP_LIFT_LIVE=0 switches it off).
  bool lift_live = true;
  // The cap on a probing pass's liftings (new entries up to 10 % of the nonzeros) does not cut between equals where that
  // breaks the problem's symmetry (MILP_LIFT_SYM; 3 by default since T-1389, 0: off; lift_symmetry.hpp, T-1311). 1: where
  // the liftings under the cap would take the order of a symmetry group of 100 or more down by a factor of 10 or more,
  // the cut moves back to where the liftings' score changes, and if the group is lost then too, the pass applies none. The
  // top presolve and the restarts' only (sub_mip_presolve_options), and not where the solve handles no symmetry
  // (--symmetry off, MILP_NO_SYMMETRY=1). lift_sym_time is the end of the solve's time limit, in seconds after the
  // presolve's start; a pass's detections get the share lift_sym_share of what is left until then (the top-level solve:
  // all of it in deterministic mode, else 3 %). Once they ran out of it, the cap stands for the rest of this presolve.
  // 2: only where the group kept gives the search more packing orbitopes, or (no objective) more symmetry-breaking rows,
  // than the one under the cap, and no detection where a problem cannot have either (T-1321). 3: as 2, with a cheaper test
  // first and no detection that would stop at its work limit (T-1322). lift_sym_positions: the search has breaking rows for
  // the positions of interchangeable items in a problem with an objective too (the top-level solve's, with
  // MILP_SST_CONT=2; sst.hpp).
  int lift_sym = 3;
  double lift_sym_time = kInf;
  double lift_sym_share = 1.0;
  bool lift_sym_positions = false;
  // Probing does not lift a row whose max activity exceeds its side by no more than the row's tolerance and carried
  // rounding (row_tol: feas_tol plus the rounding the steps carried into the row), with lift_live on or off. Such a
  // row is redundant within its rounding, and a lift turns that rounding into a constraint: o1's fixing left
  // 6.7957 b7 + 5.0968 b4 <= 11.8925321102, 1.19e-7 tighter than the exact side (carry 1.78e-6), the max activity
  // 5.45e-8 above it; two lifts made it 5.69e-8 b7 + 5.55e-8 b4 <= 5.79e-8 ("not both"), and dominated columns
  // fixed b7 = 0: -3 for the optimum -1 (scaled_lifting 3620003 #2226; T-0378). On by default since T-0476;
  // MILP_LIFT_CARRY=0 switches it off.
  bool lift_carry = true;
  // Probing's propagation reads a row's bound on a continuous column with the row's carried rounding (carry_), that
  // allowance divided by |a| in the column's units, as it already does for an integer's bound and for its
  // infeasibility test (ProbingOptions::carry_bounds; T-0370; on since T-0423, MILP_PROBE_CARRY=0 switches it off).
  // Off: the bound is exact apart from a slack of 1e-11 of the magnitudes. After a lift at 1.2e8, sparsify left
  // 3.64e-10 y <= 0.0592053830, 8.5e-9 short of the activity at y's upper bound 1.6e8 (inside the row's carry 1.2e-6,
  // 3300 in y's units); the probe x = 0 read it as a bound 23.2 below y's upper bound, fixed y off the optimum's
  // value with another row's bound, a third row emptied the probe, and x was fixed at 1 (scaled_lift_round 2240003
  // #9445: 3.94 for -2.74; 3660001 #7555, 3800001 #9490 and 3860002 #480 alike).
  bool probe_carry = true;
  // With probe_carry: a row's bound on a continuous column allows only the rounding the row carries, not the
  // feasibility tolerances its carry holds too (ProbingOptions::round_tol; T-0522; on since T-0570,
  // MILP_PROBE_CARRY_ROUND=0 switches it off). A
  // substitution or a sparsify step adds |f| row_tol(e) of the equation it used, feas_tol among it, and the probed
  // bound lay up to that share past the row: the reduced model's optimum sat on it, and the postsolved point missed
  // an original row by more than 1e-6 (sparsify 4235003 #4603: x6 <= 7.2500010001 where the row says 7.25, 4.0e-6 in
  // a dropped row 16 times the reduced one; at default settings milps 4235002 #7844 and sparsify 4235001 #11809
  // threw their presolve away; T-0423). The sides' recorded rounding (elb_ / eub_) is not enough: it does not hold a
  // lift's, and scaled_lift_round 4270009 #9856 turned wrong again. The integers' rounding and the infeasibility
  // and crossing tests keep the whole carry.
  bool probe_carry_round = true;
  // Liftings and coefficient tightenings of rows whose coefficients are multiples of 1/1024 (with integral
  // bounds) are computed without a rounding margin, like those of integral rows: 0.25 + 0.75 gives 1, not
  // 0.9999999996, and the row stays a clique (ProbingOptions::lift_dyadic; MILP_LIFT_DYADIC=1 switches it on).
  bool lift_dyadic = false;
  // A coefficient tightening never leaves a coefficient below the gap it computed: its step |a| - gap is taken an ulp
  // smaller where rounding made it larger (PresolveWork::coef_step; T-1089; on by default since T-1092,
  // MILP_COEF_TIGHT_ROUND=0 switches it off).
  // Off: the new coefficient is the gap rounded to a multiple of ulp(|a|), up to half of one short, and the row's
  // margin does not hold |a| where the column's bound is 0: 2^37 y + 4.04 x >= 4.05323929 over binaries became
  // 4.0532379150390625 y + ..., 1.37e-6 short, and y = 1 alone no longer met it (min 5 y + 9 x: 14 for 5).
  bool coef_tight_round = true;
  // Probing gives back the outward slack of the continuous bounds its propagation derived, where that is provably
  // valid: liftings round to an integer again on integral data, and continuous columns pinned up to that slack
  // give equivalences (ProbingOptions::exact_slack). Levels: 0 off, 1 both, 2 the equivalences only (the liftings
  // keep the rule without it: ProbingOptions::exact_slack_lift off). Default 2 since T-0223 (it gives back
  // neos-1445765's equivalences lost in v0.15.1); MILP_PROBE_EXACT_SLACK=0 / 1 / 2 sets the level.
  int probe_exact_slack = 2;
  // With probe_exact_slack: probing's continuous bounds come back without the propagation's slack where its value
  // without slack is exact (integral data) and leans on no row's carry, and the union of both probes of a binary
  // keeps such values (ProbingOptions::exact_bounds; T-0872, opt-in: MILP_PROBE_EXACT_BOUNDS=1). A schedule's end
  // at 6018 came back as 6017.9999995789, the implied-integer rule refused it, and a search at gap 0 did not close.
  bool probe_exact_bounds = false;
  // Rows whose coefficients share one absolute value other than 1 are divided by it (PresolveWork::unit_rows;
  // MILP_UNIT_ROWS=1 switches it on).
  bool unit_rows = false;
  // The integer rounding of dual bound strengthening takes off at most 1e-9 in the binding row's units
  // (1e-9 / max(1, |a|) in the column's), not 1e-9 in the column's: through a coefficient of 1.77e6 the absolute
  // 1e-9 rounded a need of 9.3e-10 down to 0 and cut every feasible point (scaled_lifting 1430003 #4516, wrong
  // INFEASIBLE; T-0205). MILP_DUALBD_ROWEPS=0 restores the old rounding. (Not the opt-in continuous rounding's:
  // its k is a lower bound of the new row, where a smaller allowance tightens instead of loosening.)
  bool dual_bound_row_eps = true;
  // A dual bound keeps a margin of the activity snapshot's rounding (PresolveWork::dual_bound; MILP_DUALBD_ERR; T-0607,
  // on by default since T-0602 together with parcol_round; MILP_DUALBD_ERR=0 restores today's margins alone). A row's
  // error bound is 4 ulp of (the sum of its snapshot's |terms| + |side|) times the row's length,
  // divided by |a|. A continuous column's bound is moved out by the largest such error of its rows where that exceeds
  // today's margin 1e-9 (1 + |v|) (an integral value within 1e-9 (1 + |v|) beyond it is taken instead, as today); an
  // integer column's need is moved out by it before the rounding (ceil(v - 1e-9 + err), or ceil(vi + err) with
  // dual_bound_row_eps). Where the terms cancel, the double sum keeps their absolute error: genlow c00821 (T-0604) has
  // others' terms -1.37e11 and +1.37e11 summing to 3.2e-5; arm64 fuses one product into the sum and the snapshot holds
  // 2.9e-5, 3.5e-6 short in the row and 1.28e-5 in z's units, where the margin is 1e-6. The bound z <= 999.99995537 cut
  // every point of the optimum 0.99999862864 (z >= 999.9999936), and once parallel_cols had merged the cancelling
  // columns, probing fixed b = 1: 10.99999886 at default settings in every release since v0.7.1 (arm64; 82 of 2700
  // directed models without the fused multiply-add, 41 with it). With z integer and the need 1000 + 1.6e-5 the
  // snapshot gave z <= 1000 for 1001 (T-0607's int1 c00144, arm64: 11.00000034 for 1.00100003473). Off (the old
  // behaviour, every release since v0.7.1): today's margins alone.
  bool dual_bound_err = true;
  // The dominated-column step decides only what its rows' rounding leaves decided (PresolveWork::dominated_cols;
  // on by default since T-0830, MILP_DOM_CARRY=0 switches it off; T-0703). With x_j at its upper bound, x_k is bounded
  // by (side - others' activity)
  // / a, rounded down for an integer after a fixed 1e-6, and a continuous x_k is fixed where that is its lower bound
  // within 1e-9. Each row's quotient is moved out by the row's error over |a|: the side's recorded rounding (elb_ /
  // eub_), the rounding and margins in its carry (carry_ less ftol_) and the activity's own; the rows that let x_k go
  // to its lower bound outright must hold with that error. Coefficient tightening leaves the side's rounding where
  // it was while the coefficients shrink to the size of the row's continuous part: 2 and 1048576 became 1.73e-6, the
  // side was 3.84e-11 off, 2.2e-5 in x_k's units, and 0.99998 was rounded down to 0 (T-0693's presolve-1-3126, 3 rows
  // and 4 columns: OPTIMAL -1 for -2 at default settings in every release since v0.7.1; 7 of its 20000 models).
  bool dominated_carry = true;
  // With dominated_carry: the rows' error leaves out the feasibility tolerance that the continuous columns fixed in them
  // brought, too (on by default since T-0830, MILP_DOM_CARRY_ROUND=0 switches it off; T-0858). Off, dominated_carry
  // refuses such steps for the tolerance alone (neos-1171448: 480 nodes and 6 times the work, T-0718). A column that a
  // singleton row x <= 0 bounds has the
  // margin feas_tol / |a|, and fixing it there adds that to the carry of each of its rows as if it were rounding: 22 such
  // columns made 2.2e-5 in neos-1171448's x_k + x_j <= 3, whose sides are exact, and x_k was not fixed at 0. A point that
  // meets the model's rows exactly meets the ones that gave those bounds too, so only their rounding can hide it. What
  // of a margin is rounding is recorded beside it (PresolveWork::cround_lo_: the carry's rounding, the side's recorded
  // one, the quotient's, propagation's widening, a closed gap) and the rest goes to a tolerance record of its own
  // (PresolveWork::mtol_), not to probing's (probe_carry_round).
  bool dominated_carry_round = true;
  // A row (or one of its sides) is redundant only when the column bounds keep its activity within
  // min(1e-9 max(1, |side|), 1e-2 feas_tol) of the side (1e-8 by default): the presolved model may relax it by
  // well under the absolute feasibility tolerance of the original problem's check (a cap at feas_tol itself let a
  // row 1e-6 off go, worth 0.003 of the objective at a multiplier of 7.8e4: scaled_tight_row 2165003 #4599;
  // T-0240). Off: 1e-9 of the side, which at sides of 2.2e8 to 2e9 is
  // 0.2 to 2, so rows the bounds let miss by 0.0185 to 0.269 went, and the presolved optimum was far below the
  // model's (scaled_tight_row 1430001 #10141 -8.18 against -0.4615, #11391 -18.94 against -0.3910, 2062001 #4440
  // 64.35 against 145.216; the postsolve check caught each and re-solved without presolve; T-0165)
  // (PresolveWork::propagate; MILP_REDUNDANT_ABS=1 switches it on).
  bool redundant_abs = false;
  // A column's bound counts as implied by the rows (an implied-free substitution then drops it) only when the rows
  // imply it to within min(1e-9 (1 + |bound|), 1e-2 feas_tol / max(1, the column's largest |coefficient|)), 1e-8 at
  // most by default: a point of the presolved model may put the column that far beyond the bound, and the rows move
  // by the coefficient times that when postsolve puts it back. Off: 1e-9 of the bound, 7e-3 at a bound of 7.1e6
  // that a row implied only to 1.8e-4: the presolved optimum used the gap and missed a row by 3.5e-6
  // (scaled_substitution 4410001 #1933: -0.81251 for -0.8125; the postsolve check catches it in the full pipeline,
  // which solves again without presolve; T-0445)
  // (PresolveWork::implied_tol, implied_err; MILP_IMPLIED_ABS=1 switches it on; T-0446).
  bool implied_abs = false;
  // A continuous column's implied bound is not applied when the implying row's carried allowance in the column's
  // units (carry_ / |a|; T-0132) reaches the existing bound: w + carried >= ub (w - carried <= lb). The true point
  // may lie that far beyond the new bound, so the bound gains nothing, and later propagation through the column
  // used it without the margin (PresolveWork::implied_ub / implied_lb; MILP_PRESOLVE_CARRY_GAIN=0 switches it off;
  // T-0362). Sparsify twice combined a row with a big-M equation (M 3.5e8, side 4.78e8) that probing had lifted it
  // parallel to in between, and left 1.6556e-17 ly2 <= 2.12e-9 with a carry of 1.58e-6, 270 times the row's whole
  // activity span: it implied ly2 <= 1.28e8 (the optimum's 4.78e8, inside the margin of 9.5e10 it recorded), and
  // through the equation fixed two binaries that cut the optimum (scaled_lift_round 3580003 #6683: 58.745 for
  // 33.918 since v0.15.2 or earlier; T-0361). Off: the bound is applied whenever it gains 1e-3 of the old one.
  // Rows without a carry are untouched (their w + 0 >= ub is within the 1e-3 test). On by default since T-0381.
  bool carry_gain = true;
  // Parallel rows whose stored sides cross (in keep's units, l > u) are merged into the equation at the midpoint
  // only when their exact sides cross too: l + el > u + eu, where el / eu are the sides' recorded rounding (elb_ /
  // eub_: the steps' rounding and the terms their stored coefficients leave out) and, for the side taken from the
  // dropped row, its division by lambda and the terms a_drop,k / lambda - a_keep,k that the merged row leaves out,
  // over their columns' bounds. Then no point satisfies both rows exactly, and the midpoint is as good as any; else
  // a point may, and both rows are kept (PresolveWork::parallel_rows; MILP_PARALLEL_CROSS=1 switches it on; T-0372).
  // Two big-M rows whose x5 entries differed by 9.35e-9 (lambda 1 - 4.1e-9, which leaves 7.4e-13 y1 out, up to
  // 8.3e-9 over y1 <= 11279.85) crossed by 6.3e-9 and were merged into an equation that at x5 = 1 needs y1 1.7e-5
  // above its bound (3.1e-9 in row units), where the two rows leave y1 a band of 1.1e-5: tolerance-feasible only,
  // and a root MIR cut, exact in the presolved model, then cut x5 = 1 and the optimum (scaled_covering 2240002
  // #1777: 26.602 for 22.602; T-0369). Off: crossed sides within the tolerance always give the midpoint.
  bool parallel_cross = false;
  // A side that the merge of two parallel rows takes from the dropped row (in keep's units, divided by lambda,
  // |lambda| <= 1) is given back the rounding by which the dropped row's exact side lies beyond it (its recorded
  // rounding elb_ / eub_, the division's residual and the terms the merged row leaves out, over their columns'
  // bounds), up to keep's own side: as singleton_carry does for a singleton row's bound (T-0365). An equation of the
  // dropped row keeps its side (PresolveWork::parallel_rows; MILP_PARALLEL_CARRY=0 switches it off; T-0396). The
  // division magnifies the rounding 1 / |lambda| times: c4 = 2.37e8 fixed into a row at 2e9 left its side
  // 8.4241263866 (b3 + b5), 7e-8 below the exact 8.4241264565; merged into the parallel row 16332.6 (b3 + b5) <=
  // 16332.6 (lambda 5.2e-4) the side became 1.35e-4 short, b3 + b5 = 1 (both exact rows tight) missed it by 8e-9
  // relative and the optimum went (scaled_structured 3860001 #2759: 9 for 10; T-0394). Off: the stored side as it is.
  // On by default since T-0413.
  bool parallel_carry = true;
  // parallel_carry's given-back side, the stored side plus its rounding, is rounded outward: where the sum rounds to
  // the nearest double inward of the dropped row's exact side (its exact error, TwoSum, says so), the side is the next
  // double out, and the recorded rounding is rebased to it (PresolveWork::parallel_rows; MILP_PARALLEL_CARRY_OUT=0
  // switches it off; T-0873, on by default since T-0938). The nearest double is up to half an ulp of the side inside the
  // exact side, and the merged row then cuts off points that meet the dropped row exactly: -419867983.0265291527 was
  // stored as -419867983.02652913, 2.4e-8 inside, which is 3e-4 of y1 at a coefficient of 7.9e-5, and the presolved
  // optimum was 8.49e-6 for the model's 4.12e-6 (scaled_slack 8670201 #4620, T-0871; OPTIMAL at default settings from
  // v0.15.0 on). Off: the nearest double.
  bool parallel_carry_out = true;
  // The merge of two parallel rows takes a dropped equation at its exact side (the stored side plus its recorded
  // rounding elb_ / eub_, the division's residual and the terms the merged row leaves out) when that rounding is more
  // than a tenth of feas_tol in keep's units, and leaves both rows when the exact side is not known that well
  // (PresolveWork::parallel_rows; on by default since T-0830, MILP_PARALLEL_EQ=0 switches it off; T-0708).
  // parallel_carry widens a range only, and
  // parallel_cross compares the exact sides to the last bit; the equation's side was enforced with its error divided
  // by lambda, or the midpoint of two sides taken that cross by that error. 3 x0 + x1 >= 1 and 0.0146484375 x0 +
  // 0.0048828125 x1 - 239238659.09768474 y + 5.07e-8 z = -570555814.1886784, y and z fixed by their bounds: the side is
  // 5.07e-8 off, 1.04e-5 over lambda = 0.0049, and 3 x0 + x1 = 8.99998962 for 9 was INFEASIBLE (T-0704's parallel-1-105;
  // 156 of its 2250 aimed models with ordinary values, default settings, every release since v0.7.1).
  bool parallel_equation = true;
  // A coefficient that an aggregation or substitution cancels to within 1e-9 of its terms is dropped, and the
  // row's sides relaxed by its largest effect (|a| times the column's range), only when that relaxation is at most
  // kDropTol (1e-9), as for the round-off within 1e-14 (subst_keep, T-0138); else it stays. Off: dropped at any
  // relaxation. Probing's equivalence p = 201327466 - 18064 b put 1509764.167566204 - 83.57861874292966 x 18064 =
  // -0.0014 (9.3e-10 of the terms) on the binary b in a row at 1.7e10: dropped, the row was relaxed by 0.0014, 1400
  // times the feasibility tolerance, and the presolved optimum 76.45 missed the row by 0.00134 against the model's
  // 77.45 (scaled_near_parallel 2130001 #6538; the postsolve check catches it in the full pipeline; T-0300).
  // Kept only in a row that keeps a coefficient not cancelled: a row whose every coefficient cancels is the
  // round-off of its terms, and kept, parallel_rows scaled it up 3.6e6 times into a side 4.1e-7 short of the
  // integer 1, which cut the optimum (scaled_clique 3000003 #11105)
  // (PresolveWork::substitute; on by default since T-0323, MILP_SUBST_DROP_CAP=0 switches it off).
  bool subst_drop_cap = true;
  bool implied_int = true;       // implied-integer detection on the reduced problem (presolve/implied_int.hpp)
  bool implied_int_dual = true;  // ... including the dual rule
  // ... only columns whose distance from an integer (the sum of the terms' fractions) is at most 1e-9 (T-0138).
  // MILP_PRESOLVE_OFF=implint_frac flags them at any distance, as before ("all" leaves it on).
  bool implied_int_frac = true;
  // ... only columns that, put on their integers, move none of their rows by more than 1e-9: the sum over a row's
  // flagged columns of |a_ij| times their distance (mark_implied_integers' row_tol; MILP_IMPLINT_ROWDIST=0 switches
  // it off; T-0375). Off: the distance is read in x alone, and x18 at 6.65e-10 from 1 in an equation times 6.2e5 had
  // its bounds rounded from [0.9999999993, 1.9999999994] to [1, 2], which cut off the optimum by 4.1e-4 in that row
  // (scaled_near_parallel 3990001 #8140: -13.95 for -16.94; 1590006 #190, 3800003 #10841; since v0.16.1 or earlier).
  // On by default since T-0413.
  bool implied_int_row_dist = true;
  double probing_effort = 1.0;  // scales the probing work limit
  // Batched probing (probing.hpp): candidates per batch (MILP_PROBE_PAR; 0: off; -1: min(4, threads), off on one
  // thread) and the threads it may use (set by the top-level solve; sub-MIP presolves stay on their one thread).
  int probing_batch = -1;
  int threads = 1;
  // Optional (sub-MIPs): no further round or step once *stop is set or time_limit seconds have passed since the
  // start; the reductions so far are kept. The top-level presolve sets neither (work limits only; deadline, below).
  const std::atomic<bool>* stop = nullptr;
  double time_limit = kInf;
  // Presolve obeys the solve's limits (MILP_PRESOLVE_DEADLINE; 0: off). 1 (T-1327; the default since T-1389): it stops, as
  // for the two above, once the calling thread's deadline has passed (DeadlineScope) or its work stop is reached
  // (work::StopScope); the top-level solve sets one of them around its presolves: the time limit, or in deterministic mode
  // a work count (the work limit, and the time limit at 1e9 units a second; solve_presolved). And the aggregation of
  // doubleton equations and the substitution of equations look before each reduction, not only the rounds between their
  // steps: on neos-4984115-canche 131,000 of these reductions walk rows and columns that have grown long, and a solve with
  // a time limit of 5 s ended after 38 s. A solve whose presolves end before the limit is the one without the switch, its
  // work count too: what these two steps walk is counted (PresolveWork::loop_work_) but goes into the solve's count only
  // where it stopped them.
  // 2 (T-1358, off): the steps after the rounds' own ask too. The clique extension and probing look inside their loops
  // (step_stop.hpp; clique_merge.hpp and probing.hpp say what a stop leaves: whole reductions, those found before it), and
  // none of the steps that wait for the others to be exhausted starts past the limit. neos-3402454-bohle built its four
  // probers and probed for 1.5 s past a limit of 5 s, s100 extended one clique row for 2.5 s. With 2 the work of the clique
  // extension and of the probers' making goes into the count. And in the solver, after the presolve (solver.cpp), the
  // integer fold, the search for symmetry and the split of a folded answer get the time that is left instead of a second
  // or more of their own.
  int deadline = 1;
  // How substitute() finds a row's entries (MILP_SUBST_INDEX; T-1371). 0: by walking its list for each. 1, the default
  // since T-1389: in the two loops above, a row of 256 entries or more that has been walked 32 times over gets an index of
  // its columns' positions, and the entries that a substitution takes out of it leave its list in one pass, at the loop's
  // end or once they are half of it (PresolveWork::RowIndex). 2: every row, at once (for the tests). The same
  // substitutions in the same order with the same arithmetic, and each row's entries stay in the order that 0 gives: the
  // same presolved model.
  int subst_index = 1;

  // Defaults with switches from MILP_PRESOLVE_OFF, a comma-separated list of option names to disable
  // (e.g. "probing,dominated"); "all" disables every reduction except the basic ones, also one whose own switch
  // asks for it (a reduction that becomes a default goes on that list: T-1213). With no MILP_* variable set it equals the default-constructed struct (test_heuristics.cpp, presolve_options_from_env_defaults). Every
  // presolve takes its options from here: the top level's (solver.cpp) and the nested ones through
  // sub_mip_presolve_options (heuristics/submip.hpp; T-0289).
  static PresolveOptions from_env();

  // Field by field (the tests compare from_env() with the defaults and the nested options with the parent's).
  friend bool operator==(const PresolveOptions&, const PresolveOptions&) = default;
};

enum class PresolveStatus {
  Reduced,     // reduced() holds an equivalent (possibly empty) problem
  Infeasible,  // the problem was proven infeasible
  Unbounded,   // unbounded if feasible (i.e. infeasible or unbounded)
};

// What the steps with variable implications did (PresolveOptions::vi_agg, vi_prop; T-0967).
struct ViCounts {
  long long merged = 0, rows = 0;                // vi_agg: merged rows, and how many rows fewer that makes
  long long merged_binary = 0, rows_binary = 0;  // ... of columns that are binaries (level 2)
  // vi_prop: binaries fixed and bounds of other integer columns that the row's own activity does not give, how many of
  // the two the objective row gave (level 2), and new pairs of literals in conflict (level 3).
  long long fixed = 0, bounds = 0, by_objective = 0, conflicts = 0;
  // vi_binary_early (T-1046): runs, how many of them scanned for cliques and how many of the scans gave nothing; merged
  // rows, how many rows and entries fewer that makes; merges not made (more entries) or dropped (the scan cost more).
  long long early_runs = 0, early_scans = 0, early_empty = 0, early_merged = 0, early_rows = 0, early_entries = 0;
  long long early_rejected = 0, early_work = 0;
  bool any_merge() const { return merged + merged_binary > 0; }
  bool any_prop() const { return fixed + bounds + conflicts > 0; }
};

struct PresolveStats {
  Index rows_before = 0, cols_before = 0, nnz_before = 0;
  Index rows_after = 0, cols_after = 0, nnz_after = 0;
  long long bound_changes = 0;
  long long singleton_carry = 0;  // singleton rows whose continuous bound their rounding widened (singleton_carry)
  // singleton_out: bounds moved outward that would have tightened their column (none: the presolve without the switch);
  // of their columns, those that the unmoved bound would have fixed and that keep a domain of an ulp or two
  long long singleton_out = 0, singleton_out_open = 0;
  // singleton_int: singleton rows on integer columns that stayed, each counted once; whether this presolve is the one
  // without the switch, after one with it that ended infeasible (singleton_int is then 0). Both 0: the presolve is the
  // one without the switch.
  long long singleton_int = 0, singleton_int_again = 0;
  long long coef_changes = 0;
  long long clique_coef = 0, nested_coef = 0, nested_rows = 0, cont_round = 0, cover_round = 0;  // the opt-in coefficient steps
  long long nested_late = 0;  // of nested_rows: removed after the loop (MILP_PRESOLVE_NESTED_COEF bit 4)
  long long dual_eq = 0;  // rows made equations by MILP_PRESOLVE_DUAL_EQ
  // ... the first round in which the step acted (0: none); rows that it kept as they are, for the objective's magnitude and
  // for the rounding of their side (counted again in each round, and for each column that they keep); the entries that
  // its passes looked at, which are in the work count.
  int dual_eq_round = 0;
  long long dual_eq_kept_cost = 0, dual_eq_kept_side = 0;
  long long dual_eq_work = 0;
  long long fixed_cols = 0;
  long long removed_rows = 0;
  long long parallel_rows = 0;
  long long parallel_kept = 0;  // parallel row pairs with crossed sides kept apart: their exact sides do not cross (parallel_cross)
  long long parallel_carry = 0;  // sides taken from a dropped parallel row given back their rounding (parallel_carry)
  // parallel_carry_out: given-back sides stored otherwise than without the switch (the next double out). None: the
  // presolve without the switch.
  long long parallel_carry_out = 0;
  // parallel_equation: dropped equations merged at their exact side, not the stored one; pairs kept apart because that
  // side is not known well enough (counted again in each round). None of either: the presolve without the switch.
  long long parallel_equation = 0, parallel_equation_kept = 0;
  long long parallel_cols = 0;
  long long dominated = 0;
  long long dual_bounds = 0;  // dual bound strengthening
  // dual_bound_err: dual bounds of continuous columns that the snapshot's rounding changed (the bound made, or none
  // made, is not today's to the bit); dual_bound_err_int: the same for integer columns. Counted only with the switch
  // on. None counted: the presolve is the one without the switch (a margin widened or a need moved that leaves the
  // bound made as it is counts nothing: the binaries' candidates of a set partitioning, T-0607's survey).
  long long dual_bound_err = 0;
  long long dual_bound_err_int = 0;
  // dominated_carry: pairs of a dominating and a dominated continuous column where the rows' rounding changed the
  // bound made, or none made (to the bit); dominated_carry_int: the same for integer columns. Counted only with the
  // switch on. None counted: the presolve is the one without the switch.
  long long dominated_carry = 0;
  long long dominated_carry_int = 0;
  // dominated_carry_round: of those pairs, where leaving the fixed columns' tolerance out changed dominated_carry's
  // decision (to the bit); dominated_carry_round_int: the same for integer columns. Counted only with both switches on
  // (dominated_carry's counts are then of what is still decided otherwise than without either). None counted: the
  // presolve is the one with dominated_carry alone.
  long long dominated_carry_round = 0;
  long long dominated_carry_round_int = 0;
  // deadline: the step that a limit stopped before one of its reductions (1: the aggregation of doubleton equations, 2: the
  // substitution of equations; at level 2 also 3: the clique extension, 4: probing; with dual_eq 5: the pass that counts its
  // rows, 6: the one that makes them equations; 0: none, the limit was seen between two steps or not at all); what the first
  // two walked, in units of the work count (core/work.hpp), and whether the presolve ended at the limit.
  int stopped_step = 0;
  bool stopped = false;
  long long loop_work = 0;
  // The entries of rows and columns that substitute() and set_coef() compared, counted or moved (with subst_index, also
  // the slots of the indexes that they looked at, and what making the indexes and taking the waiting entries out touched),
  // and the rounding records (subst_roundoff) that they walked. Statistics: nothing reads them. Rows given an index.
  long long subst_touched = 0, subst_records = 0;
  long long subst_indexed = 0;
  long long aggregations = 0;
  long long dual_aggregations = 0;  // binaries substituted by their variable upper bound
  long long substitutions = 0;
  long long subst_implied = 0, subst_fill = 0;  // of those: implied free by other rows; kept rows that grew
  long long cost_cancels = 0;  // costs that aggregations and substitutions cancelled, set to 0 (cost_cancel)
  // cost_cancel_round: costs that the switch cancelled where the 1e-14 band keeps them, and kept where it cancels them.
  // Counted only with the switch on.
  long long cost_round_cancelled = 0, cost_round_kept = 0;
  // free_cols: columns substituted (among substitutions) and pairs merged (among parallel_cols) that the limits without
  // the switch refuse.
  long long free_pivots = 0, free_pairs = 0;
  long long coef_tight_round = 0;  // coefficient tightenings whose step coef_tight_round made an ulp smaller
  long long subst_kept = 0;    // coefficients they cancelled to within 1e-14 and kept (subst_keep)
  long long subst_capped = 0;  // ... to within 1e-9 and kept: dropping them relaxed the row too much (subst_drop_cap)
  // subst_exact: coefficients and costs stored otherwise than without the switch (kept where it drops them or relaxes
  // the row for them, or kept at another value). Counted only with the switch on.
  long long subst_exact = 0, subst_exact_cost = 0;
  long long copy_diff = 0;  // copy_diff: rows replaced by their difference from an equation
  long long copy_diff_last = 0;  // copy_diff_last: last-bit copies replaced so (not counted in copy_diff)
  // subst_roundoff: coefficients dropped that would have stayed without the switch; coefficients that stayed at their
  // exact value (among subst_kept); sides of rows with nothing but such coefficients stored at their exact value
  long long subst_roundoff = 0, subst_roundoff_value = 0, subst_roundoff_side = 0;
  // exact_side_record: sides' records cut to the exact rows' (by more than 1e-12 of the side), sides moved back in, and
  // cancelled coefficients stored at their exact value where the stored one went as a few ulps.
  long long exact_side_cut = 0, exact_side_back = 0, exact_side_kept = 0;
  long long forcing_locked = 0;  // forcing_locks: rows not forced
  long long forcing_moved = 0, forcing_kept = 0;  // forcing_price: columns fixed off their bound; rows not forced
  // forcing_exact: rows that only the exact slack keeps from being forced; rows forced with another column, or another
  // move of it, taking the slack. Counted only with the switch on.
  long long forcing_exact_kept = 0, forcing_exact_moved = 0;
  long long forcing_short = 0;  // forcing_count: rows forced that forcing_exact would have decided otherwise
  // row_infeas_abs: whether a row that the test relative to the side lets through ended the presolve as infeasible, and
  // whether there was one without the proof (then no other is tried). Counted only with the switch on.
  long long row_infeas_abs = 0, row_infeas_open = 0;
  // implied_margin: implied bounds that the switch changed (an integer refused, the bound a gain with or without it).
  long long implied_margin = 0;
  long long parity_fixed = 0;  // parity_fix: binaries fixed
  long long parity_infeas_rows = 0;  // parity_infeas: equations of the contradiction that ended the presolve
  long long near_groups = 0, near_bounds = 0, near_fixed = 0;  // near_rows: groups; columns with a new bound, fixed ones
  long long merged_items = 0, merged_cols = 0;  // merge_items: items in the merged classes; columns saved (both places)
  long long product_rows = 0;                   // product_partition: rows added
  long long carry_skipped = 0;  // continuous implied bounds not applied: the row's carry reaches the old bound (carry_gain)
  long long probes = 0, probing_fixed = 0, probing_bounds = 0, probing_equivs = 0;
  // probe_carry_round: continuous bounds probing derived (or dropped, or found crossing) from a row whose rounding
  // differs from its carry (ProbingResult::round_acts; counted only with the switch on)
  long long probing_round_acts = 0;
  long long probing_exact_bounds = 0;  // probe_exact_bounds: bounds returned without slack (ProbingResult::exact_bounds)
  long long probing_lifts = 0, probing_lift_fill = 0;  // lifted rows; of those, new entries
  long long probing_lift_carry = 0;  // lifts refused by lift_carry (the row redundant within its row_tol)
  int lift_sym_passes = 0;           // lift_sym: passes that applied fewer liftings than the cap allows
  int lift_sym_looks = 0;            // lift_sym: passes whose liftings it looked at; their LiftChoice::work
  long long lift_sym_work = 0;
  bool lift_sym_no_use = false;      // lift_sym = 2 or 3: the search has no use for the group (LiftChoice::no_use)
  long long probing_conflicts = 0;                     // implications between binaries kept (literal pairs)
  int probing_passes = 0;
  long long sparsify_rows = 0, sparsify_removed = 0;  // row combinations; nonzeros removed by them (net)
  long long sparsify_protected = 0;                    // equations not used for their variable-bound columns
  long long sparsify_scaled = 0;                       // combined rows divided (sparsify_tol)
  // sparsify_parallel: combinations not made (the new row only round-off); made with r's columns outside e kept and
  // every coefficient kept in e's columns cancelled to within 1e-9 (counted only with the switch on; the rule leaves
  // them)
  long long sparsify_parallel = 0, sparsify_parallel_other = 0;
  int sparsify_runs = 0;
  ViCounts vi;  // vi_agg, vi_prop
  int vi_agg_runs = 0, vi_prop_runs = 0;
  long long clique_extended = 0, clique_dominated = 0, clique_fixed = 0;
  // The clique merging's pair rows (CliqueMergeStats): removed without a clique row that contains the pair; of these,
  // with no other set-packing row that does; cliques clique_merge_keep did not add, whose one pair row stayed.
  long long clique_lost = 0, clique_lost_open = 0, clique_kept = 0;
  long long group_fixed = 0, group_bounds = 0, group_shaved = 0;  // one-of group propagation (group_prop.hpp)
  long long group_tol_kept = 0;  // integer bounds group_tol left looser than 1e-6 of the bound (probes included)
  long long side_exact = 0;      // equations moved to the side nearest their exact side (side_exact)
  long long fix_side_exact = 0;  // rows whose sides a fixing left tighter than exact, moved out (fix_side_exact)
  // fixed_side_exact: rows moved to their exact sides after fixings, those moved by more than 1e-9 of the side, and
  // rows whose carried rounding was replaced, and rows whose columns were fixed before a step read them, which changes
  // the order of the fixings (fixed_side_counts() has them over the process; T-0683). At its value 2, the rows among
  // them that value 1 leaves or gives other sides (T-0724).
  long long fixed_side_moved = 0, fixed_side_moved_rel = 0, fixed_side_carry = 0, fixed_side_early = 0;
  long long fixed_side_scaled = 0;
  // fixed_value_err: times a continuous column's value or bound went into a row's sides with an error of its own, one
  // per column and row. Counted only with the switch on. None counted: the presolve is the one without the switch.
  long long fixed_value_err = 0;
  // coef_err_range: how often a side's record, or the reading of one for a bound, was made smaller by the columns'
  // present bounds. Counted only with the switch on. None counted: the presolve is the one without the switch.
  long long coef_err_range = 0;
  long long prop_side_carry = 0;  // continuous bounds from propagation widened by the side's rounding (prop_side_carry)
  // side_record: sides stored elsewhere than fused, and records corrected: sparsify's, a substituted coefficient's, a
  // substituted equation's, a tightened coefficient's (all 0 in builds that do not fuse).
  long long record_sides = 0, record_sparsify = 0, record_subst = 0, record_equation = 0, record_coef = 0;
  // side_nearest: substituted sides stored nearest the exact s - f rhs where that is not fl(s - fl(f rhs)), the side
  // side_record's bit 1 stores (the same count on every platform).
  long long record_nearest = 0;
  int group_runs = 0;
  long long int_divisors = 0;  // integer columns rescaled by a divisor
  // keep_magnitude: reductions that crossed the line; columns shifted to a bound; reductions skipped. The input's
  // largest magnitude, the line, and the largest magnitude a reduction would have produced (before any shift).
  long long mag_cross = 0, mag_shifts = 0, mag_skips = 0;
  double mag_input = 0.0, mag_line = 0.0, mag_max = 0.0;
  // agg_pivot: candidates declined (an aggregation, or a column of an equation that substitute_equations tried);
  // doubleton equations that eliminated their other column instead.
  long long pivot_skips = 0, pivot_swaps = 0;
  // agg_pivot_bound: candidates with a factor above agg_pivot_max that the bound accepted (exact integer relations
  // among them), and those with a factor within it that the bound declined.
  long long pivot_bound_above = 0, pivot_bound_exact = 0, pivot_bound_below = 0;
  // agg_round: bounds of a kept continuous column that the widening loosened (the translated bound, unwidened, would
  // have tightened the column's bound). With agg_round_exact: the sides it formed otherwise than the plain translation
  // (the values differ and one of them moves the bound or crosses the other side; none: agg_round = 0's step).
  long long agg_round = 0;
  // agg_round_exact: the sides formed otherwise than by agg_round's full widening (as above; none: =1's step), and
  // how each finite side carried over was formed: the plain value (exact, or rounded outward already), one ulp out,
  // by the error bound, by the full widening (the equation or the source not shown exact).
  long long agg_round_vs1 = 0;
  long long agg_exact_plain = 0, agg_exact_ulp = 0, agg_exact_bound = 0, agg_exact_full = 0;
  // parcol_round: finite bounds of merged continuous parallel columns that the widening moved (merges made only).
  long long parcol_round = 0;
  long long implied_primal = 0, implied_dual = 0, implied_int = 0;  // new by rule; flagged in total
  long long implied_far = 0;  // detected but not flagged: distance beyond 1e-9 (implied_int_frac)
  long long implied_row_far = 0;  // flags dropped: their rounding moves a row by more than 1e-9 (implied_int_row_dist)
  int rounds = 0;
  double time = 0.0;
};

class Presolver {
 public:
  PresolveStatus run(const MipProblem& in, const PresolveOptions& opt, const Logger& log);

  const MipProblem& reduced() const { return again_.empty() ? reduced_ : again_[0].reduced(); }
  // Maps a solution of reduced() to the original column space. exact: the substituted columns from their equations'
  // exact coefficients (Step::low) and error-free sums, for a point that misses the original rows by the rounding of the
  // stored ones (T-0867: 1.19e-6, from a coefficient 1.4e-16 off at 2^27).
  std::vector<double> postsolve(const std::vector<double>& x_reduced, bool exact = false) const;
  // Maps a point of the original column space to reduced() (inverse of postsolve on the kept
  // columns). The result need not be feasible: dual reductions may have cut the point off.
  std::vector<double> crush(const std::vector<double>& x) const;
  // The row sum_j g[j] x[j] over the original columns, written over those of reduced(): how it moves with a point of
  // reduced() around which no substituted column meets its bounds (MILP_REPAIR_ROWS, solver/postsolve.hpp; T-1370). A
  // column that a step took out hands its coefficient to the step's other terms; the constants are left out. Of a merged
  // pair y = x_k + s x_j the row's coefficient of x_k is y's, and that of x_j is left out: postsolve() keeps x_j where it
  // can, and x_k takes the change. g is used up. False where merged items stand between (merge_items). Counts its Work.
  bool fold_row(std::vector<double>& g, std::vector<double>* reduced_row) const;

  // The integer columns that presolve substituted out and that are, over the columns of reduced(), a constant and a sum
  // of at least two integer columns with whole coefficients (MILP_SUM_COLS=4, search/sum_cols.hpp).
  struct DefinedInteger {
    Index col = -1;                                // in the column space before the steps (merge_items: of the last pass)
    double constant = 0.0;
    double lb = -kInf, ub = kInf;                  // the column's own bounds when it was substituted
    std::vector<std::pair<Index, double>> terms;  // by column of reduced(), increasing
  };
  struct DefinedIntegers {
    std::vector<DefinedInteger> found;  // in the order of the substitutions
    long long work = 0;                 // entries touched, not yet on the thread's count: the caller adds it
    bool stopped = false;               // a limit ended the walk
  };
  // A walk over the steps, the last one first: at most work_limit entries and seconds of time. The columns found by the
  // work limit stand; the time limit or an interrupt leaves none.
  DefinedIntegers defined_integers(long long work_limit, double seconds = kInf) const;

  const PresolveStats& stats() const { return stats_; }
  // Bounds loosened by agg_round (PresolveStats::agg_round) in every presolve of the process so far: the top one, a
  // restart's and the sub-MIPs' (solve() prints its own share; T-0549). Counts only.
  static long long agg_round_total();
  // The same for PresolveStats::agg_round_vs1 (MILP_AGG_ROUND=2; T-0584): 0 in a solve means it ran =1's program.
  static long long agg_round_vs1_total();
  // The presolves of the process so far that ran with MILP_AGG_ROUND=2 (solve() prints its counts whenever its share is
  // nonzero, so that a zero count is told from a run that never reached the line; T-0584).
  static long long agg_round_exact_runs();
  // Sparsify combinations not made under sparsify_parallel (PresolveStats::sparsify_parallel) by every presolve of the
  // process so far: the top one, a restart's and the sub-MIPs' (the search prints its own share; T-0552). Counts only.
  static long long sparsify_parallel_total();
  // Aggregations and substitutions that agg_pivot_bound decided otherwise than the limit agg_pivot_max would have
  // (PresolveStats::pivot_bound_above + pivot_bound_below) in every presolve of the process so far that runs it: the
  // top one and a restart's (sub-MIP presolves switch agg_pivot off, sub_mip_presolve_options, so they never reach
  // the bound; solve() prints its own share; T-0556). Zero over a solve: the run is the limit's. Counts only.
  static long long agg_pivot_bound_total();
  // Probing's evaluations where probe_carry_round acted (PresolveStats::probing_round_acts) in every presolve of the
  // process so far, the sub-MIPs' included (T-0570). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long probe_carry_round_total();
  // Merges of continuous parallel columns made under parcol_round (Step::widened) in every presolve of the process so
  // far, the sub-MIPs' included (T-0602): a merge whose bounds did not move counts too, its postsolve split being the
  // widened one. Counts only. Zero over a solve: the switch changed nothing in it.
  static long long parcol_round_total();
  // Substituted sides side_nearest stored otherwise than fl(s - fl(f rhs)) (PresolveStats::record_nearest) in every
  // presolve of the process so far, the sub-MIPs' included (T-0603). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long side_nearest_total();
  // Dual bounds that dual_bound_err changed (PresolveStats::dual_bound_err + dual_bound_err_int) in every presolve of
  // the process so far, the sub-MIPs' included (T-0607). Counts only. Zero over a solve: the switch changed nothing
  // in it.
  static long long dual_bound_err_total();
  // Parallel row pairs where parallel_equation acted (PresolveStats::parallel_equation + parallel_equation_kept) in
  // every presolve of the process so far, the sub-MIPs' included (T-0708). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long parallel_equation_total();
  // Given-back sides of parallel rows that parallel_carry_out stored otherwise (PresolveStats::parallel_carry_out) in
  // every presolve of the process so far, the sub-MIPs' included (T-0873). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long parallel_carry_out_total();
  // Singleton rows' bounds that singleton_out moved (PresolveStats::singleton_out) in every presolve of the process so
  // far, the sub-MIPs' included (T-0705). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long singleton_out_total();
  // Singleton rows that singleton_int kept (PresolveStats::singleton_int) in every presolve of the process so far, the
  // sub-MIPs' included, and those that were done again without it (T-0809). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long singleton_int_total();
  // Dominated columns that dominated_carry decided otherwise (PresolveStats::dominated_carry + dominated_carry_int) in
  // every presolve of the process so far, the sub-MIPs' included (T-0703). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long dominated_carry_total();
  // Dominated columns that dominated_carry_round decided otherwise than dominated_carry alone (PresolveStats::
  // dominated_carry_round + dominated_carry_round_int) in every presolve of the process so far, the sub-MIPs' included
  // (T-0858). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long dominated_carry_round_total();
  // Forcing rows that forcing_exact decided otherwise (PresolveStats::forcing_exact_kept + forcing_exact_moved) in
  // every presolve of the process so far, the sub-MIPs' included (T-0706). Counts only. Zero over a solve: the switch
  // changed nothing in it.
  static long long forcing_exact_total();
  // Rows that row_infeas_abs alone found infeasible (PresolveStats::row_infeas_abs) in every presolve of the process so
  // far, the sub-MIPs' included (T-0726). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long row_infeas_abs_total();
  // Coefficients and costs that subst_exact stored otherwise (PresolveStats::subst_exact + subst_exact_cost) in every
  // presolve of the process so far, the sub-MIPs' included (T-0750). Counts only. Zero over a solve: the switch changed
  // nothing in it.
  static long long subst_exact_total();
  // Rows that copy_diff replaced (PresolveStats::copy_diff) in every presolve of the process so far, the sub-MIPs'
  // included (T-0851). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long copy_diff_total();
  // The same for copy_diff_last (PresolveStats::copy_diff_last; T-0860).
  static long long copy_diff_last_total();
  // What vi_agg and vi_prop did (PresolveStats::vi) in every presolve of the process so far, the sub-MIPs' included
  // (T-0967). Counts only. All zero over a solve: the switches changed nothing in it.
  static ViCounts vi_total();
  // Coefficients that subst_roundoff alone dropped or stored otherwise (PresolveStats::subst_roundoff +
  // subst_roundoff_value) in every presolve of the process so far, the sub-MIPs' included (T-0861), and points
  // postsolved with the exact coefficients and sides stored at their exact values (subst_roundoff_side; T-0867).
  // Counts only. Zero over a solve: the switch changed nothing in it.
  static long long subst_roundoff_total();
  // Records that exact_side_record cut, sides it moved back in and coefficients it kept (PresolveStats::exact_side_cut +
  // exact_side_back + exact_side_kept) in every presolve of the process so far, the sub-MIPs' included (T-0926). Counts
  // only. Zero over a solve: the switch changed nothing in it.
  static long long exact_side_record_total();
  // Costs that cost_cancel_round decided otherwise than the 1e-14 band (PresolveStats::cost_round_cancelled +
  // cost_round_kept) in every presolve of the process so far, the sub-MIPs' included (T-0946). Counts only. Zero over a
  // solve: the switch changed nothing in it.
  static long long cost_cancel_round_total();
  // Columns substituted and pairs merged by free_cols alone (PresolveStats::free_pivots, free_pairs) in every presolve of
  // the process so far, the sub-MIPs' included (T-1369). Counts only. Both zero over a solve: the switch changed nothing
  // in it.
  static long long free_pivots_total();
  static long long free_pairs_total();
  // Steps that coef_tight_round made smaller (PresolveStats::coef_tight_round) in every presolve of the process so far,
  // the sub-MIPs' included (T-1089). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long coef_tight_round_total();
  // Pair rows that the clique merging removed without a clique row that contains the pair (PresolveStats::clique_lost)
  // in every presolve of the process so far, the sub-MIPs' included (T-1380). Counts only. Zero with clique_merge_keep.
  static long long clique_lost_total();
  // Rows' records that took the error of a continuous column's value (PresolveStats::fixed_value_err) in every presolve
  // of the process so far, the sub-MIPs' included (T-0756). Counts only. Zero over a solve: the switch changed nothing
  // in it.
  static long long fixed_value_err_total();
  // Records that coef_err_range made smaller (PresolveStats::coef_err_range) in every presolve of the process so far,
  // the sub-MIPs' included (T-0772). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long coef_err_range_total();
  // Bounds that implied_margin changed (PresolveStats::implied_margin) in every presolve of the process so far, the
  // sub-MIPs' included (T-0729). Counts only. Zero over a solve: the switch changed nothing in it.
  static long long implied_margin_total();
  // Original column index of each reduced column.
  const std::vector<Index>& col_map() const { return merged_in_.empty() && again_.empty() ? col_map_ : full_map_; }
  // Original row index of each reduced row; empty where a reduced row may stand for none of them (clique merging,
  // merged items), or before a run. For the basis of an LP (solver/postsolve.hpp, postsolve_basis; T-1387).
  const std::vector<Index>& row_map() const { return row_map_; }
  bool has_row_map() const { return rows_mapped_ && merged_in_.empty() && again_.empty(); }
  Index orig_rows() const { return orig_rows_; }  // of the presolve's input, rows it added itself included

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
    // A split whose y bounds parcol_round widened (T-0545): with |coef| < 1, x[col] is kept in [lb, ub] and a y
    // beyond the exact range moves x[other] past its bound by the miss, not x[col] by the miss / |coef|.
    bool widened = false;
    // subst_roundoff (T-0867): the digits that the stored equation lost to the substitutions before: its exact
    // coefficients are coef + coef_low and terms[t].second + low[t]. low is empty where all are 0 or not known.
    double coef_low = 0.0;
    std::vector<double> low = {};
    Index row = -1;  // a substitution: the row whose equation gave it (-1: none did)
    friend bool operator==(const Step&, const Step&) = default;
  };
  // The steps, in the order in which presolve made them (of the last presolve, where merge_items ran one on its result).
  const std::vector<Step>& steps() const { return again_.empty() ? stack_ : again_[0].steps(); }
  // Whether a substitution step has such digits (postsolve(x, true) differs from postsolve(x) only then).
  bool has_exact_steps() const { return exact_steps_ || (!again_.empty() && again_[0].has_exact_steps()); }

 private:
  friend class PresolveWork;
  // The presolve proper. run() is this one, unless merge_items merges: on the input (merged_in_: the members below are
  // then those of the merged input's presolve), or on its reduced problem (again_: the presolve of that one, merged).
  PresolveStatus run_steps(const MipProblem& in, const PresolveOptions& opt, const Logger& log);
  void reset(const MipProblem& in);
  void reset_steps(const MipProblem& in);
  bool parity_refuted(const MipProblem& p, const PresolveOptions& opt, const Logger& log);
  bool merge(const MipProblem& p, MergePlace where, const PresolveOptions& opt, const Logger& log, MipProblem* merged);
  bool add_products(const MipProblem& p, const PresolveOptions& opt, const Logger& log, MipProblem* out, long long* rows);
  ItemMerge merged_in_;
  std::vector<Presolver> again_;  // at most one
  ItemMerge merged_out_;          // reduced_ -> again_'s input
  std::vector<Index> full_map_;   // col_map() through the merges, where there is one
  MipProblem reduced_;
  PresolveStats stats_;
  Index orig_cols_ = 0, orig_rows_ = 0;
  std::vector<Index> col_map_;
  std::vector<Index> row_map_;
  bool rows_mapped_ = false;  // row_map_ holds
  std::vector<char> orig_is_int_;
  std::vector<Step> stack_;  // applied in reverse order by postsolve
  bool exact_steps_ = false;
};

// s - a b - r, exact, for r the stored value of s - a b: fl(s - fl(a b)), or fused into one rounding, fl(s - a b), as
// clang on arm64 does within one expression (PresolveOptions::side_record).
double step_residual(double s, double a, double b, double r);

// The double nearest s - a b, one rounding (std::fma, the same on every platform), for a side whose recorded rounding
// rec (the exact side less the side) was taken against v = fl(s - fl(a b)): rec moves by v - w to be w's
// (PresolveOptions::side_nearest; T-0603). w may lie on either side of s - a b, by up to half an ulp.
double nearest_side(double s, double a, double b, double& rec);

}  // namespace milp
