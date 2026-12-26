#pragma once
// MILP_OBJ_STEP (T-0510; 0, the default: nothing is read; read once per process): the objective's step. Where every
// costed column is integer and every cost is a multiple of one number s, c^T x takes only multiples of s at the model's
// integer points, so a solution better than the incumbent is better by s. The search has used that for integer costs
// only, with s = 1 (Search::obj_integral_).
//
// The argument, for a linear problem:
//  - Let k_j = round(c_j / s) and r_j = |c_j - s k_j|. At an integer point x, c^T x = s K + e with the integer
//    K = sum k_j x_j and |e| <= sum r_j |x_j| <= err, the sum of r_j max(|lb_j|, |ub_j|) over the costed columns. Two
//    points of different K differ in value by at least s - 2 err.
//  - The step is of c^T x alone. The constant (MipProblem::offset, which presolve moves by any amount) is no multiple of
//    s and is left out: the search's incumbent and bounds are values of c^T x.
//  - r_j need not be 0 (0.1 and 0.3 are no multiples of one double), but err has to be at most kObjStepErr of the margin
//    that the pruning rule leaves around a multiple of s (obj_step_margin). So the test does not ask how the costs came
//    about: whatever s it is given, one that passes is valid within a tenth of that margin; the rest is the LP bound's.
//    A cost that misses its multiple by more, or by anything on a column without a finite bound, refuses the step.
//  - So with an incumbent of value s K, a node whose bound is above s (K - 1) + m, m the margin, holds no point of a
//    better K: such a point is at most s (K - 1) + err, and m - err >= 0.9 m is left for the LP bound's own error, as
//    the integral rule leaves it (the LP is told m: Search::set_closing_margin).
//  - s is never below kObjStepFloor of the largest |c_j|, nor so small that m is a visible part of it (kObjStepMargin),
//    nor where the constant is so large that taking it off an objective costs a visible part of s.
// A refused step proves nothing and changes nothing: the search goes by the rule it had.

#include <atomic>

#include "milp/core/log.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// The switch: 0 or 1 (larger values as 1). set_obj_step: a test's override, -1 back to the environment.
int obj_step_mode();
void set_obj_step(int mode);
// The searches (sub-MIPs and restarts too) that went by a step the integral rule does not have.
std::atomic<long long>& obj_step_searches();

inline constexpr double kObjStepFloor = 1e-3;     // s / max |c_j| at least
inline constexpr double kObjStepErr = 0.1;        // err / obj_step_margin(s) at most
inline constexpr double kObjStepMargin = 0.1;     // obj_step_margin(s) / s at most: s is 1e-5 or more
inline constexpr double kObjStepOffset = 1e10;    // |offset| / s at most: its rounding is then below 1e-5 s

// The absolute part of the pruning rule's margin for the step s: 1e-6 s as the integral rule's at s = 1, and not below
// the 1e-6 that rule trusts an LP bound to, whatever the step (an LP's tolerances do not shrink with s).
inline double obj_step_margin(double s) { return s > 1.0 ? 1e-6 * s : 1e-6; }

struct ObjStep {
  double step = 0.0;  // s; 0: none (why)
  double err = 0.0;   // the bound on |c^T x - s K| at integer points
  const char* why = "";
  // The costed columns: all, the continuous ones, the largest |cost|, and the candidate that was tested.
  Index costed = 0, continuous = 0;
  double max_cost = 0.0, tried = 0.0;
  bool integral = false;  // every cost is an integer (the integral rule's test of the costs)
};

// floor: kObjStepFloor but in the surveys.
ObjStep find_obj_step(const MipProblem& p, double floor = kObjStepFloor);
// One line at verbosity 1 (the count jobs read it; MILP_PRESOLVE_ONLY prints it too).
void log_obj_step(const Logger& log, const ObjStep& s);

}  // namespace milp
