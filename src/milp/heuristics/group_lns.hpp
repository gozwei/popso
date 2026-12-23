#pragma once
// A cost-guided restriction for staged assignment models with group penalties (T-0748): an item given to a place early
// stays there in every later stage, and a place that takes items of several groups pays for every pair of them. The
// restriction keeps one group per place in the first stage and closes the other first-stage choices; the root's RENS
// step then spends a part of its allowance on that sub-MIP. Primal only: a restriction says nothing about the problem,
// so nothing but a point ever leaves it, and the point passes the search's ordinary checks.

#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

class Presolver;

// MILP_GROUP_LNS (T-0748; default 0: off, nothing is read or scanned; read once per process).
//   1: groups ranked by what an early choice adds over its whole chain (below).
//   2: a control for measurements: groups ranked by the early choices' own costs.
//   3: a control for measurements: as 1, but no sub-MIP is solved; RENS only loses the part of its allowance.
// solve_plain scans the model once, as read, when there is no user start; the first search gets the plan
// (SearchOptions::group_lns) and uses it once. Restarts, solves again and sub-MIPs get none.
int group_lns_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_group_lns_mode(int mode);

// First-stage choices, as columns of the problem the plan is for.
struct GroupLnsPlan {
  std::vector<Index> keep;   // of the groups kept
  std::vector<Index> close;  // the other ones: 0 in the restriction
  bool empty() const { return close.empty(); }
  void clear() { keep.clear(), close.clear(); }
};

struct GroupLnsLimits {
  Index max_rows = 1 << 19, max_cols = 1 << 18, max_nnz = 1 << 22;
  Index max_stages = 64;
  bool immediate = false;  // rank by the early choices' own costs (MILP_GROUP_LNS=2)
};

// What one scan did. The model, with columns fixed at 0 or 1 read as constants and every coefficient 1 or -1:
//   choices     x in [0,1] with a positive cost, integer in the first stage: "item i is at place f in stage t";
//   items       sum x <= 1 or = 1, each choice in one of them (or in one of each over the same choices);
//   demands     sum x >= D, each choice in one of them: the choices of a stage;
//   chains      x <= x', from each choice to one choice of the next stage (none in the last one), one to one, and all
//               choices of an item lead to choices of one item;
//   closed      x <= 0, also through its chain;
//   groups      x <= y, y with cost 0, one for each open first-stage choice; y is in no other stage's rows;
//   penalties   y + y' - z <= 1 with a positive cost of z, which is in no other row.
// The first stage is the one no chain leads to. Its groups with open choices must form cliques under the penalties, each
// of two groups or more: the groups of one place. Anything else is not this form, and the scan ends there.
struct GroupLnsReport {
  bool recognised = false;       // the model has this form (else `reason` says what does not fit)
  const char* reason = nullptr;  // why there is no plan (null with one)
  bool early = false;            // refused by the first pass, before any table was built
  Index stages = 0, items = 0;   // items: with an open first-stage choice
  Index live = 0;                // open first-stage choices
  Index groups = 0, cliques = 0;
  Index demand = 0;              // D of the first stage
  Index quota = 0;               // floor(D / cliques): the choices of a group that its score adds up
  Index covered = 0;             // items that the kept groups can take
  std::vector<Index> kept;       // the kept groups' columns, ascending
  std::vector<double> scores;    // their scores
  GroupLnsPlan plan;
  long long scan_work = 0;  // elementary steps
  double scan_seconds = 0.0;
  long long scratch_bytes = 0;  // the tables, at their largest
};

// The scan. The score of an open first-stage choice is the cost of its whole chain less that of the cheapest open chain
// of its item from the second stage on; a group's score is the sum of its `quota` least scores of different items. Of
// each clique the group of the least score is kept (a tie: the first column). No plan without a quota, where a clique
// has no group of that many items, or where the kept groups cannot take D items together. Nothing is allocated before a
// first pass over the columns, the rows and the entries has found only the bounds, costs, sides and coefficients of this
// form.
GroupLnsReport group_lns_scan(const MipProblem& p, const GroupLnsLimits& limits = {});

// The plan in the columns of pre.reduced(), for a plan in the columns of the problem that `pre` presolved. Returns null,
// or why there is none (the plan is then empty): every open first-stage choice must still be a column of its own there,
// binary, 0 and 1 where the original is.
const char* map_group_lns_plan(const Presolver& pre, GroupLnsPlan& plan);

// Column bounds of the restriction in p's columns: p's own, the plan's closed choices at 0 but the ones whose lower
// bound is positive by now. Returns the number closed.
Index group_lns_bounds(const MipProblem& p, const GroupLnsPlan& plan, std::vector<double>& lb, std::vector<double>& ub);

// Counts over the process (solve() prints the difference over a solve).
struct GroupLnsCounts {
  long long scans = 0;       // models looked at
  long long early = 0;       // of them, refused before any table was built
  long long recognised = 0;  // of them, of this form
  long long plans = 0;       // of them, with a restriction
  long long lost = 0;        // plans that did not survive presolve
  long long shorts = 0;      // plans not used: the budget was too short
  long long attempts = 0;    // sub-MIPs solved
  long long capped = 0;      // of them, ended at a limit
  long long empty = 0;       // of them, finished without a point below the cutoff
  long long found = 0;       // of them, with a point
  long long beaten = 0;      // points RENS improved on in the same step
  long long refused = 0;     // points the search did not take
  long long accepted = 0;
  long long scan_work = 0, scan_ns = 0;
  long long nodes = 0, lp_work = 0, ns = 0;  // of the sub-MIPs
  long long scratch_bytes = 0;               // summed over the scans (a solve makes one at most)
};
GroupLnsCounts group_lns_counts();
void count_group_lns_scan(const GroupLnsReport& r);
void count_group_lns_lost();
void count_group_lns_short();
// One sub-MIP: whether it ended at a limit, whether it has a point.
void count_group_lns_attempt(bool capped, bool found, long long nodes, long long lp_work, double seconds);
enum class GroupLnsPoint { Beaten, Refused, Accepted };
void count_group_lns_point(GroupLnsPoint what);

}  // namespace milp
