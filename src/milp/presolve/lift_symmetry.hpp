#pragma once
// MILP_LIFT_SYM (T-1311; 1: on; 0: off, the default): probing's liftings against the problem's symmetry.
//
// A probing pass applies its liftings (probing.hpp) best first until the new entries reach a tenth of the nonzeros. That
// cap cuts the list anywhere, also between liftings that the problem's symmetry maps onto each other: some rows of an orbit
// are lifted and their images are not, the blocks can no longer be exchanged, and the symmetry-breaking rows and orbital
// branching have nothing to work with. no-ip-64999 is nine interchangeable blocks: the first pass finds 2295 liftings and
// stops after 1358, in the middle of a run of equal scores, and the group's order falls from about 1e5.9 to 1e4.6 (after
// the second pass to 1e2.9).
//
// The rule: where the liftings under the cap take the order of a group of 100 or more down by a factor of 10 or more, the
// cut moves back to where the liftings' score changes; if the group is lost then too (by the liftings themselves: a row
// takes one lifting of several equal ones), the pass applies none. Everywhere else main's cap stands.
//
// It loosens no guard. A pass's liftings hold together, at most one a row, each derived from the rows as probed; so any
// subset of them holds too, and what is applied here is a shorter prefix of the list that the cap cuts.

#include <cstddef>
#include <vector>

#include "milp/presolve/probing.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// The liftings of a pass in the order they are applied: those of present entries first, then the new entries, best score
// first, equal ones as found.
std::vector<size_t> lift_order(const ProbingResult& pr);

// The probed problem q with the first `count` liftings of `order`, to the bit as presolve applies them. (Presolve refuses
// some of them for rows that are redundant by then, PresolveOptions::lift_live and lift_carry; here they are lifted.)
MipProblem with_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, size_t count);

struct LiftChoice {
  bool acts = false;      // the first `take` liftings are applied, not those under the cap
  bool no_group = false;  // the group of the probed problem is below 100: nothing to lose
  bool clock_stop = false;  // a detection ran out of time_left (or was interrupted)
  size_t under_cap = 0, take = 0;  // take <= under_cap
  // log10 of the group's order (a lower bound where the detection stopped early): the probed problem's,
  double order_before = 0.0;
  double order_capped = 0.0;       // with the liftings under the cap,
  double order_taken = 0.0;        // and with the first `take`
  long long work = 0;              // of the detections (at most three)
};

// How many liftings of `order` a pass on q applies, when it may add max_fill new entries. The detections stop at their
// work limit, or once time_left seconds have passed; after that nothing more is detected. Deterministic runs pass all that is
// left of the solve's time limit: until the solve is over anyway the choice is a function of the problem and the work limit.
// Other runs pass a share of it (PresolveOptions::lift_sym_share), because the presolve goes on past the limit and ends
// later by what is spent here. A detection that stopped early (Symmetry::aborted) knows a part of the group only: the order it gives
// for the problem with liftings is no evidence of a loss, and the rule does not act on it.
LiftChoice choose_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, long long max_fill,
                        double time_left = kInf);

}  // namespace milp
