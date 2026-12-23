#pragma once
// MILP_ARGMIN_WEIGHTS (T-0964; 2 by default since T-0993, 0: off; read once per solve): models in which a few continuous weights decide which
// value of each group is the smallest, solved by a search over the weights in place of the tree search. A binary per value
// says "this one is the smallest", through a gap of 1e-5 against a constant of 1, so the linear relaxation says next to
// nothing and a branch on one binary settles one value out of thousands.
//
// The model, as read (before presolve, shifts or any other transformation), every row, column and entry one of these and
// nothing else, in any order and under any names:
//   k weights w_i (2 to 8), continuous, no cost, bounds 0 and at least 1, and one equation "the sum of the w_i is 1".
//   G groups g, each with a continuous M_g and two or more days t. A day has a binary z_t, a continuous P_t and four rows:
//     P_t = sum_i R_ti w_i  (an equation with side 0; no w at all: P_t = 0)
//     M_g <= P_t
//     u z_t + P_t - M_g <= u   (z_t = 1: P_t is not above M_g)
//     e z_t + P_t - M_g >= e   (z_t = 0: P_t is at least the gap e above M_g), e > 0
//   and the group one row "the sum of its z_t is at least 1".
//   Costs on the z only, at most one in a group (its marked day) and every one of them a gain: negative when minimizing.
//   Or all of it with the largest value in place of the smallest: every P - M above is M - P. (The reader changes the sign
//   of R and has the first form.)
// The bounds of the P_t and M_g, and the constant u where z_t = 0, may cut off nothing: they are held against the values that
// the R allow over all weights. Nothing is compared within a tolerance, and nothing is concluded from a name or an order.
//
// Why the weights decide everything: some z_t of the group is 1, so M_g is the smallest P_t. A day at the smallest value has
// z_t = 1 (z_t = 0 would ask for the gap), any other one z_t = 0 and is at least e above. So weights are a solution exactly
// when in every group every day is either at the smallest value or at least its e above it, and the value of a solution is
// the gains of the groups whose marked day is at the smallest value.
//
// The search: regions of the weights, each a simplex given by its k corners, the first one the whole simplex. The region with
// the highest bound is next, and it is cut at the middle of its longest edge. Every corner is held exactly in doubles. A
// function that is linear in w is negative on the region exactly when it is negative at the corners. With d_t = P_t - P_m, m
// the marked day of g:
//   g is impossible on the region if some d_t is negative at all corners, or if some d_t is above 0 and below e_t at all.
//   The bound of a region: the gains of its groups that are not impossible, and at most the bound of the region it is from.
//   The region is dead if in some group a day t is above another day at all corners, and less than e_t above the smallest
//   value at each corner (the smallest value is concave in w: then it is less than e_t above it everywhere).
//   One small LP: is there a point where all groups that are still possible have their marked day smallest? Each of their
//   days gives a row that is linear in w: d_t >= e_t where d_t is above 0 at all corners, d_t = 0 where it is below e_t at
//   all, d_t >= 0 otherwise; likewise groups that made an earlier point fail, where the region settles which day is the
//   smallest. No point: the least gain among the groups whose rows prove that comes off the bound, or all of it where they
//   are not needed for it. A point: it is a solution of the region's bound, if the gaps hold there.
// Without this LP the search would not end: at the optimum marked days tie, so the best weights have no interior. With it, a
// region that is small enough around a solution has every row settled the right way, and around any other point it is dead or
// loses a group. How small that is depends on the data, so there are caps.
//
// Rounding. A computed difference proves something only beyond a margin above its rounding error (argmin_weights_margin). The
// LP is solved in doubles and is not believed: "no point" is said only with multipliers y >= 0 for which the sum of y times
// the rows is negative at every corner, summed here with all errors against it. A point is checked in the model as read: no
// row, bound or integer missed by more than 1e-9, days that tie included, as doubles have the ties of most data to rounding
// only. The gains are compared as integers, in a unit of at most 2^-60 of their sum, rounded up.
//
// What may be said: OPTIMAL only when no region is left whose bound is above the best point's value. If no region is left and
// there is no point, nothing is said: the solver's tolerance admits points that miss a gap e by 1e-6.
//   0: nothing, not even the look at the model.
//   1: a point only: the best one is the ordinary solve's start. Nothing is said about the bound, not even at the end.
//   2: the bound as well: OPTIMAL at the end of the search. At a cap the ordinary solve goes on from the best point, and its
//      answer's bound is tightened to the one proven here.
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch: 0, 1 or 2 (unset or empty: 0; larger values as 2).
int argmin_weights_mode();
// MILP_DEBUG_ARGMIN_WEIGHTS, for the control of the exact tests only (tests/test_argmin_weights.cpp, tools/adversary.sh
// argmin): breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: no margin, a computed difference
// below 0 counts as negative; 2: a point of the LP that fails a gap closes its region; 3: the LP's word that there is no
// point is taken without the proof, and anything not above 1e-9 for "no point"; 4: a cap is taken for the end of the search;
// 5: a day less than its gap above the smallest at one corner counts as such at all corners.
int argmin_weights_break();
// MILP_DEBUG_ARGMIN_WEIGHTS_REGIONS=n, for the same tests: the cap on the regions looked at (0: the default).
long long argmin_weights_debug_regions();

// The model in the form that the search reads: the smallest value counts, the largest form with its signs changed.
struct ArgminInstance {
  static constexpr Index kMinWeights = 2, kMaxWeights = 8;
  Index weights = 0;                 // k
  double sign = 1.0;                 // -1: the largest value counts, value holds -R
  std::vector<Index> first;          // the days of group g: first[g] to first[g + 1]
  std::vector<double> value;         // R_ti at t k + i, times sign
  std::vector<double> size;          // per day, the largest |R_ti|
  std::vector<double> gap;           // per day, e
  std::vector<Index> marked;         // per group the marked day, -1: none
  std::vector<int64_t> gain;         // per group, in units of 2^exponent, rounded up; 0: no marked day
  int exponent = 0;
  double tolerance = 0.0;            // a point's: kArgminTol, or a thousandth of the least gap where that is less
  // The columns, empty for an instance of the tests alone.
  std::vector<Index> w, z, p, m;     // z and p per day, m per group
  Index groups() const { return static_cast<Index>(first.size()) - 1; }
  Index days() const { return first.empty() ? 0 : first.back(); }
  size_t k() const { return static_cast<size_t>(weights); }
  int64_t total() const;             // of the gains: below 2^62
  long long bytes() const;
  // Fills size and tolerance from value and gap. False: a gap is too small for the rounding of values of this size.
  bool measure();
};

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at. The
// numbers of rows, columns and entries come first; a model with others costs no more than that.
bool argmin_weights_read(const Model& model, ArgminInstance* out, const char** reason, long long* looked);

// Gains as integers in units of 2^*exponent, rounded up, their sum below 2^62.
std::vector<int64_t> argmin_weights_units(const std::vector<double>& gain, int* exponent);

// Above the rounding error of the computed P_t - P_s at weights that sum up to 1, for values of these sizes and a gap e that it
// is then held against. Each P is k products and k - 1 sums of terms whose sizes add up to at most the size (relative error
// below (k + 1) u, k <= 8), the difference adds one more: below 11 u (size_t + size_s) in all. e enters by one sum: u e.
inline double argmin_weights_margin(double size_t_, double size_s, double e) {
  return 0x1p-53 * (16.0 * (size_t_ + size_s) + 4.0 * e);
}

// What the weights w (k of them, not negative, sum 1 up to rounding) give, days within the instance's tolerance of the
// smallest value counted as tied, and those within it of the gap as far enough: the gains of the groups whose marked day
// ties, and the groups with a day in between (up to `most` of them; empty: a solution).
inline constexpr double kArgminTol = 1e-9;
int64_t argmin_weights_value(const ArgminInstance& in, const std::vector<double>& w, std::vector<Index>* failed, size_t most = 8);
// The full point of the model at such weights.
std::vector<double> argmin_weights_point(const ArgminInstance& in, const std::vector<double>& w, Index cols);

// The caps. A region of app1-2 takes some 50 us, so all of the work some seconds.
inline constexpr long long kArgminWork = 4'000'000'000;
inline constexpr long long kArgminRegions = 4'000'000;
inline constexpr long long kArgminBytes = 64LL << 20;  // of the regions still open

struct ArgminOptions {
  long long work = kArgminWork, regions = kArgminRegions, bytes = kArgminBytes;
  // Asked at the start and before every region; true ends the search.
  std::function<bool()> stop;
  // Each point better than the best so far; it becomes the best one if this returns true. False: it is left out, and the
  // search goes on without a word about its region.
  std::function<bool(const std::vector<double>& w, int64_t value)> accept;
  // Known weights for debugging (empty: none): ArgminResult::lost names the step after which no open region holds them with a
  // bound of their value, while they are better than the best point.
  std::vector<double> witness;
  int broken = 0;
  // For tests: each region, once when it is made (dead or with its bound) and again when an LP lowered its bound: its corners
  // one after the other, and the bound, -1 for none (no solution in it).
  std::function<void(const std::vector<double>& corners, int64_t bound)> look;
  bool lp = true, dead = true;  // for tests: the LP, and the test for dead regions, can be left out
};

enum class ArgminEnd {
  Complete,  // no open region is above the best point
  Cap,       // regions, work or memory, or regions too small to cut any further
  Stopped,   // ArgminOptions::stop
};

struct ArgminResult {
  ArgminEnd end = ArgminEnd::Complete;
  bool has_point = false;
  int64_t value = 0;          // of the best point, where there is one
  std::vector<double> w;
  int64_t bound = 0;          // no solution has more, at any end (Complete: value, or -1 without a point)
  long long regions = 0;      // looked at
  long long lps = 0;          // regions with an LP
  long long lp_solves = 0;    // linear programs solved in them
  long long closed = 0;       // of these LPs, those that proved that there is no point of all
  long long unproven = 0;     // those that said so without a proof
  long long failed = 0;       // points of the LPs that failed a gap
  long long dead = 0;         // dead regions
  long long tiny = 0;         // regions too small to cut
  long long refused = 0;      // points that ArgminOptions::accept refused
  long long hard = 0;         // groups that made a point of an LP fail
  long long peak_bytes = 0;   // of the open regions
  const char* lost = nullptr;  // ArgminOptions::witness
};

// The search. Its work is added to this thread's count (core/work.hpp) as it goes.
ArgminResult argmin_weights_search(const ArgminInstance& in, const ArgminOptions& options);

// What one solve of the caller did, for its line "Detector MILP_ARGMIN_WEIGHTS=2 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the search's proof, so not a point at a cap or a limit.
struct ArgminRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves that
// read the model; tried: those that started a search; and how it ended, one each: complete, a cap, a limit or an interrupt of
// the solve.
struct ArgminCounts {
  long long looked = 0, tried = 0, complete = 0, capped = 0, stopped = 0;
};
ArgminCounts argmin_weights_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on the rest of the work
// limit (as given where nothing was searched) and with `point` as its start (empty: none). bound: no solution of the model is
// better than this, in the model's own sense; for argmin_weights_tighten on the ordinary solve's answer.
struct ArgminAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
  std::optional<double> bound;
};
// found: each better point, as it is found, with its objective.
ArgminAttempt argmin_weights_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                   const Timer& timer, const Logger& log,
                                   const std::function<void(const std::vector<double>&, double)>& found,
                                   ArgminRecord* record);

// The answer of the ordinary solve with the bound proven before it: r's bound where that is weaker, but never beyond r's
// own objective (a point within the solver's tolerance may be better than every exact one). A solve that a limit ended is
// OPTIMAL if that closes the requested gap. Returns whether anything changed.
bool argmin_weights_tighten(const Model& model, const SolverParams& params, double bound, SolveResult& r);

}  // namespace milp
