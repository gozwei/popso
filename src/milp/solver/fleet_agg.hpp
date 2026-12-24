#pragma once
// MILP_FLEET_AGG (T-1052; 1 by default since T-1092, 0: nothing is read or scanned): models that give every vehicle of a
// fleet its own copy of the same arcs. Vehicles that are equal can be exchanged in any solution, so the tree proves everything once per
// exchange. Here the copies are added up into one flow over the arcs, that smaller relaxation is solved, and its solution
// is split into routes of single vehicles again. The model is OPTIMAL only where that split holds all of its rows.
//
// What is read (before presolve, shifts or any other transformation), under any names and in any order:
//   A vehicle is a set of integer columns joined by equations with side 0 and entries of one size, both signs in each (what
//   enters a node leaves it), together with the columns that share rows with this one set alone (times, positions, loads,
//   a fixed charge). Two vehicles are equal when their columns and rows correspond one to one: same costs, bounds,
//   types, entries and sides, rows over several vehicles holding both with the same entries. Then the exchange of the two maps
//   the model onto itself. The correspondence is found by refining labels and then compared entry by entry, exactly.
//   Vehicles without an equal one stay as they are. Groups of equal ones are what is added up.
//   A place is a node (or several that one arc ties together: visited or not, a column of its own). It is passed at most
//   once when a row over all vehicles says so (a customer's visit). At least half of the nodes have to be such places.
// Not a fleet for this: an equation with side 0 that spans the vehicles joins them into one set.
//
// The relaxation. K equal vehicles k with columns x_k; X = sum_k x_k, one column per arc. All rows below hold at the image of
// every solution of the model, and the image has the same objective (fleet_agg_map builds it):
//   1. A row of each vehicle, a x_k <= b, gives a X <= K b. A row over all vehicles keeps its entries.
//   2. A row of each vehicle whose arcs all touch one place passed at most once: a X <= b, since X is there the one passing
//      vehicle's x_k, or 0 as every vehicle's is.
//   3. A time (any column of a vehicle that is not summed) gets one shared column S if its arcs have such a place in common: S is
//      the value in the vehicle that passes the place, or in the first one if none does (for a time that a row holds at 0
//      where its arcs are not used, that is the sum over the vehicles). A row with S's of one place and arcs that
//      touch it holds as in 2. A row with S's of several places is known to hold only where an arc between them is used: it
//      becomes one row per such arc, relaxed by the bounds of its columns where the arc is not used.
//   4. A time at a place that is passed often (a depot, a dock) has a value in each vehicle. Let some arcs on one side of the node
//      each need a value above d, and only some arcs of the other side allow one. In a vehicle that uses one of the first, all
//      arcs on the other side are of the second kind, and as many are used on both sides; so sum X over the first <= sum X
//      over the second. No large constant, and any number of vehicles and passes.
//   5. A load, w x_k <= Q with w >= 0 (columns of the other sign count at their largest: Q z, with z = 1 for a vehicle in use),
//      gets a column D per place passed at most once, the load of the passing vehicle on its way so far, D_j >= D_i + w along
//      the arcs i -> j on which some time grows by a positive step. Those arcs cannot close a cycle, so that way is a path and
//      its load at most Q. Along arcs without such a guard nothing is said, and without any guarded arc there is no D: a
//      cycle that does not pass a depot, legal or not, would be cut off.
//      Each vehicle in use has an arc into the places that is not guarded: at least (all loads) / Q of those.
// Whatever fits none of these is left out, and so is what the read has no looks left for. That is weaker, never wrong.
// The read's cap (T-1066): 60 looks at rows, columns and entries for each entry of the model, for all of it. Vehicles that are
// not compared by then are no fleet; for one found by then the optional rows (rules 3 to 5) end there. The two MIPLIB models
// that this solves take 14 and 17 (neos-1456979, neos-2746589-doon), large fleets made for the tests 15, and of 240 models one
// is cut off: highschool1-aigio, which gave up its groups one by one until 265.
// Tolerances. A point holds the model where it misses no row and no bound by more than 1e-6 with its integer columns rounded.
// Where vehicles are added up that is K times as much, and rule 5 divides by Q and rounds up: 18 customers of 0.3333334 go into
// 6 vehicles of 1, and 18 * 0.3333334 / 1 says 7. So the rows of rule 1 get K times that room, with 1e-6 |a| more for each
// continuous column (its value is moved into its bounds, which stay as they are), and Q gets it once, wherever it is used: D's
// bound, D's rows, the fewest routes. A row that takes values far apart only (integer columns, entries and sides of at most
// four decimals) is not missed at all, and keeps its sides. A row of the rules 2 and 3 that is the vehicle's own row, entry by
// entry, is missed by no more than that one. One that is put together from it (bounds in place of columns, an arc that lifts the
// row) gets the row's tolerance once, as in rule 1 but not K times, and so do the times of rule 4: no row of these is missed at all by the
// image of a point that holds the model. Where S is the sum of a time that a row a t <= (arcs) holds at 0 in the other vehicles, that row
// allows each of them 1e-6 / a, which goes to S's bound and to the rows with S. An equation or a bound on uses with entries
// under 1e-5 is not read as one. With a cost on a continuous column the bound may be weaker by that room, so that with a gap of 0
// the ordinary solve has to finish what is left.
// Rounding (T-1067). Every number of the relaxation that is not copied from the model is put together as an exact sum
// (core/directed_sum.hpp) and rounded once, to the side that allows more: K times a bound, a side or an entry, the sides with their
// room, the most and the least of a time, the loads. For a row that holds where an arc is used, a S + M X <= R, with U the most of
// a S by the bounds and A the most where the arc is used, the doubles M and R are then checked without an error: R >= U + room
// and R - M >= A + room. A row that does not pass is left out, and the arc is no guard for rule 5.
//
// Back to the vehicles: the model with every arc at 0 whose X is 0, and with the other integer columns at the relaxation's
// values; a small model, solved as any other. Its point is checked on all of the model (answer_holds). If it has none, that
// says nothing about the model: the ordinary solve goes on, as it does after a cap, with the relaxation's bound, and with
// the point as its start if there is one that the bound does not prove optimal. A relaxation without a solution is left to the
// ordinary solve too.
// The attempt's cap (T-1066): the relaxation and the split together take at most a quarter of what the time limit leaves after
// the read, and at most 60 s. A deterministic solve counts work instead: a quarter of what the work limit leaves, and at most
// 5e10; with a time limit only it is 1.5e10 (about 30 s of one thread), whatever that limit is. Nine tenths are the relaxation's,
// the split has the rest. So a fleet whose routes do not split leaves three quarters of the limits to the ordinary solve (less
// where a deterministic solve has a time limit only, and that is short).

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch, read per solve: 0 (default) or 1.
int fleet_agg_mode();
// MILP_DEBUG_FLEET_AGG, for the tests: a step broken on purpose, so that a test shows that it would see it. 0: none.
//   1: equal vehicles are not compared (their labels leave the costs out)   2: loads along arcs without a guard
//   3: rows over several places without the relaxation where the arc is not used   4: a time above d counts arcs that allow d
//   5 (not wrong, weaker): the relaxation's times left out, so that its solutions often have no routes   6: a lifted point spoiled
//   7: a bound that no solution reaches   8 (not wrong, weaker): no looks left for the optional rows
//   9: the rows of rule 3 for the arcs between two places computed in doubles, as before T-1067; and no size is declined
//   10: no size is declined (fleet_agg_beyond)
int fleet_agg_break();

// K equal vehicles. Position p stands for the same column in each of them.
struct FleetGroup {
  std::vector<std::vector<Index>> col;  // [k][p]: the model's column
  std::vector<char> summed;             // [p]: has a column X in the relaxation
  std::vector<char> timed;              // [p]: a time (it may be summed as well)
  std::vector<char> arc;                // [p]: one of the columns that the equations with side 0 join
  std::vector<Index> sum;               // [p]: X, or -1
  std::vector<Index> shared;            // [p]: S, or -1
  std::vector<int> place;               // [p]: the place of a time, or -1

  struct Node {
    std::vector<Index> side[2];  // positions with positive and with negative entries in the equation
    int place = -1;
  };
  std::vector<Node> node;
  struct Place {
    std::vector<int> nodes;
    bool once = false;  // passed at most once by all vehicles together
  };
  std::vector<Place> place_of;

  // A load's columns D (rule 5).
  struct Load {
    int side = 0;                     // 0: counted on the arcs into a place, along the way; 1: on those out of it, backwards
    std::vector<Index> col;           // [place]: D, or -1
    std::vector<double> low, self;    // [place]: D's lower bound; the load that every visit has beside its arcs
    std::vector<std::vector<Index>> near;  // [place]: the arcs counted there
    std::vector<int> next;            // [p]: the place the way comes from on a guarded arc, or -1
    std::vector<double> weight;       // [p]
  };
  std::vector<Load> load;

  int vehicles() const { return static_cast<int>(col.size()); }
  int positions() const { return static_cast<int>(summed.size()); }
};

struct FleetAggregate {
  Model model;                      // the relaxation
  std::vector<Index> kept;          // [column of the model]: the same column in the relaxation, or -1 (a vehicle's)
  std::vector<FleetGroup> group;
  // What it is made of, for the log: columns S and D, and the rows of the rules 3 to 5.
  long long shared = 0, shared_rows = 0, threshold_rows = 0, load_cols = 0, load_rows = 0, route_rows = 0;
  long long left_out = 0;           // rows of a vehicle's times that none of the rules covers
  // Rows of the rules 3 and 5 that hold where an arc is used: those whose doubles pass the exact check, and those that do not
  // (left out, with the guard that the arc would be).
  long long certified = 0, uncertified = 0;
  int vehicles() const;
};

// Reads a fleet from the model and builds the relaxation. false: there is none, *reason says why. *looked: rows, columns and
// entries looked at; the comparison and the optional rows end at 60 for each entry of the model. stop: asked now and then, true
// ends the read without a fleet.
bool fleet_agg_read(const Model& model, FleetAggregate* out, const char** reason, long long* looked, int broken = 0,
                    const std::function<bool()>& stop = {});

// The number of a model that an ordinary solve of it is not trusted with here, in words; empty: there is none (T-1091). An entry,
// a side or a finite bound of 1e9 or more, or a row whose largest entry is more than 1e9 times its smallest. The relaxation may
// be right and its solve wrong: presolve loses the small terms of a row beside a large one (T-1086: 1 of 20,000 random models
// at 2^30 = 1.07e9, more from 2^34 on; plain covers from 1e11 on). fleet_agg_solve asks it of the model and of the relaxation, and declines the fleet.
std::string fleet_agg_beyond(const Model& model);

// The image of a point of the model in the relaxation: what the rules above say it is. Empty: the point goes around a cycle of
// guarded arcs, which no solution does.
std::vector<double> fleet_agg_map(const FleetAggregate& fleet, const std::vector<double>& x);

// The model restricted to what a point y of the relaxation uses: the other columns are fixed and taken out. false: a row of the
// fixed columns alone does not hold.
struct FleetLift {
  Model model;
  std::vector<Index> free;   // the model's column of each one left
  std::vector<double> base;  // the value of every column of the model, 0 for the free ones
};
bool fleet_agg_lift(const Model& model, const FleetAggregate& fleet, const std::vector<double>& y, FleetLift* out);

// What one solve of the caller did, for its line "Detector MILP_FLEET_AGG=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the relaxation's proof with a point that holds the model.
struct FleetRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves that
// read the model; recognized: those with a fleet; and how these ended, one each: a proof; a point that the bound does not prove
// optimal; no point (nothing lifted); a limit or an interrupt of the solve.
struct FleetCounts {
  long long looked = 0, recognized = 0, proven = 0, open = 0, no_point = 0, stopped = 0;
};
FleetCounts fleet_agg_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on the rest of the work
// limit (as given where nothing was solved) and with `point` as its start (empty: none). bound: no solution of the model is
// better than this, in the model's own sense; for argmin_weights_tighten on the ordinary solve's answer.
struct FleetAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
  std::optional<double> bound;
  long long nodes = 0, lp_iterations = 0;  // of the solves made here
};
// solve: an ordinary solve of a model that this solve makes itself. found: a better point, with its objective.
FleetAttempt fleet_agg_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                             const Timer& timer, const Logger& log,
                             const std::function<SolveResult(const Model&, const SolverParams&)>& solve,
                             const std::function<void(const std::vector<double>&, double)>& found, FleetRecord* record);

}  // namespace milp
