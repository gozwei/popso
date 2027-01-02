#pragma once
// MILP_LIFT_SYM (T-1311; 1: on; 2: on where the search has a use for the symmetry, T-1321; 3, the default since T-1389: 2 at
// a smaller cost, T-1322; 0: off): probing's liftings against the problem's symmetry.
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
// Value 2 is for what the search makes of a group besides orbital branching: packing orbitopes (search/orbitope.hpp) and,
// where the problem has no objective, symmetry-breaking rows on the columns that are not binary (search/sst.hpp). Those
// took no-ip-64999, no-ip-65059 and neos-3581454-haast to their end; where the kept group served orbital branching only,
// the tree was another one, as often worse as better (neos-933638: 1.16, 2.03 and 0.66 times the work on three seeds). So
// the rule acts only where the kept group gives more orbitope entries, or more such rows, than the group under the cap.
//
// A detection is some 700 work an entry, more than 1 % of a short solve, so value 2 asks first, by a few rounds of colour
// refinement at 30 an entry, whether it could lead there: no row or class of columns that could give an orbitope or a
// breaking row (neos-956971, neos-954925: packing rows of 5, 9, 13 alike, which one group moves together), and nothing is
// detected in the rest of this presolve, its second run on merged items included; the same after a detection that finds
// none. And where the liftings under the cap leave the columns of those classes alike, nothing is detected in this pass.
// What that still costs where the rule does not act: at most 0.1 % of the work on the models it was built on, but up to
// 2.2 % on neos-826224 and 0.8 % on neos-824661 (detections that lead to nothing), and 0.8 % on neos-953928 (the colours
// alone, on a problem of which presolve leaves a tenth). T-1321's bar was 0.2 %; value 3 keeps it.
//
// Value 3 (T-1322) is value 2 with two tests before its own, and else the same.
//   - Half a round of the colours first, 2 to 3 an entry. Where its classes are of no use, nothing more is asked in this
//     presolve (neos-953928: 0.14 %).
//   - No detection in a pass where one would stop at its work limit before it had all generators of an orbitope: d - 1 of
//     them for d columns, each at 3 an entry or more. neos-826224 has orbitopes of 170 columns, so 507 an entry, and the
//     limit is 265; both detections of the pass stopped, and a loss is not shown by one that stops (0.13 % without them).
//     Not where breaking rows are possible: a part of a group gives those too (ns1116954, where value 2 acts although the
//     detection of its group stops).
// On every model where value 2 was seen to act, value 3 applies the same liftings in the same passes. It could differ: the
// half round's classes can join what the full colours keep apart, and a detection could be cheaper than reckoned.
// T-1322's confirm run (23 models, three seeds each, six for the three it ends): value 2's result and node count in all
// 24 runs where the rule acts, and at most 0.15 % of the work in the 54 where it does not.
//
// With MILP_SST_CONT=2 (T-1385) the solve has breaking rows for the positions of interchangeable items in problems with an
// objective too (sst.hpp, SstOptions::positions). There values 2 and 3 count those as the solve does, and the classes that
// could give some are those with entries of both signs in a row that holds a binary column.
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
  bool no_use = false;    // values 2 and 3: it gives neither an orbitope nor symmetry-breaking rows
  bool too_large = false;   // value 3: a detection would stop at its work limit before it had an orbitope's generators
  bool clock_stop = false;  // time_left ran out (or the solve was interrupted)
  size_t under_cap = 0, take = 0;  // take <= under_cap
  // log10 of the group's order (a lower bound where the detection stopped early; 0: not detected): the probed problem's,
  double order_before = 0.0;
  double order_capped = 0.0;       // with the liftings under the cap,
  double order_taken = 0.0;        // and with the first `take`
  long long work = 0;              // of the detections (at most three), what they are used for, and the tests of values 2 and 3
};

// How many liftings of `order` a pass on q applies, when it may add max_fill new entries; value: MILP_LIFT_SYM's, not 0;
// positions: PresolveOptions::lift_sym_positions.
//
// The detections stop at their work limit, or once time_left seconds have passed (values 2 and 3: with what is made of the
// groups; their tests look at the clock in between); after that nothing more is detected. Deterministic runs pass all that
// is left of the solve's time limit: until the solve is over anyway the choice is a function of the problem and the work
// limit. Other runs pass a share of it (PresolveOptions::lift_sym_share), because the presolve goes on past the limit and
// ends later by what is spent here.
//
// A detection that stopped early (Symmetry::aborted) knows a part of the group only. With the liftings under the cap its
// order is no evidence of a loss, and the rule does not act on it. Once the loss is shown and the cut has moved back, the
// question is another one, what to apply instead: value 1 takes that cut unless a loss is shown there too; values 2 and 3
// take it only if its group shows more use than the one under the cap, and else apply none, which keeps the group known.
LiftChoice choose_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, long long max_fill,
                        double time_left = kInf, int value = 1, bool positions = false);

}  // namespace milp
