#pragma once
// MILP_ORDER_CYCLE (T-0975; =1, the default since T-0993: on, in the cut loops where a trial shows a gain; =2 in every
// loop with a cycle, for tests and diagnostics; =0 off): cycle and subtour inequalities on the switches of big-M order
// rows (Miller-Tucker-Zemlin rows of routing models, sequencing with optional arcs), separated in the root cut loops.
//
// An order row c t_p - c t_q + M b + (other terms) <= side says with b = 1 that t_q >= t_p + d, d > 0: the binary b is
// an arc p -> q of a graph with the time columns as nodes. In the LP the row says nothing (a fractional b leaves nearly
// all of M), so nothing there keeps the chosen arcs from closing a cycle, which no integer point can: along a cycle C
// of chosen arcs t_p >= t_p + a positive number.
//   kind 1, a cycle C:     sum_{b in C} b <= |C| - 1.
//   kind 2, a node set S:  sum_{arcs inside S} b <= |S| - 1, where each node v of S has a set packing row (at most one of
//                          its binaries is 1) that holds the arcs into v that are counted. The sum is then the number of
//                          nodes of S that a counted arc enters; at |S| every node has a predecessor inside S, and
//                          following them back closes a cycle. The same with the arcs out of each node.
// What the proof needs, and the detection checks:
//   - d > 0 whatever the row's other terms are: by the row's least activity over the bounds of all other columns, not by
//     the pattern of its coefficients (presolve tightens M, lifts other binaries into the row, shifts a start). The
//     margin covers what the solver accepts of a point: the row missed by 1e-6, each other column's bound and each
//     binary's integrality by 1e-6 (d in the row's units above 1e-6 (1 + sum |a_j|), and the rounding of the sums).
//   - the packing: any two of the row's binaries counted together exceed the row at the least activity of the rest
//     (an assignment row, a knapsack's large items). An arc that no packing row of v holds is left out of the sum; that
//     only weakens the inequality. All nodes of S count the same direction: with the leaving arcs at a and the entering
//     ones at b the arc a -> b alone counts 2 on the 2 nodes.
//   - parallel arcs p -> q (one per vehicle, say) count together where one packing row holds them, else only one of them.
//     A binary that is the arc into several nodes of S counts once for each of these nodes.
//   - where a node's packing row is an equation on integer columns (exactly one arc enters), its counted arcs may be
//     written as 1 less the row's other columns. Each node takes the shorter form: a set of 19 of 35 nodes has 342 arcs
//     inside and at most 304 from outside, and the cut loop refuses cuts longer than a quarter of the columns
//     (tsp_large_1: its last violated sets, all refused, the bound stood still at 449.5 of 471).
//   - a switch is a binary, or an implied integer between 0 and 1 (MipProblem::implied_int), as the other separators
//     take it. Only b = 1 makes an arc; a row that its binary switches on at 0 is not read (scheduling models with one
//     binary per pair, MILP_SCHED_PRED's).
//
// Separation. Kind 2: in a strongly connected component of the arcs with a positive value (where the LP has at most 1
// into each node, a violated set that is not strongly connected has a violated part that is), for each node r the set
// with r of the largest value of x(S) - |S| by a minimum cut on the component's nodes: 2 x(S) is the sum of the nodes'
// arc values less those of the arcs that leave or enter S, so 2 (|S| - x(S)) is a cut's capacity with 2 - deg(v) at each
// node. A component too large for that: sets grown from each node by the strongest connection. Kind 1: shortest cycles
// with the lengths 1 - x, below 1; not looked for where the packing rows hold every arc, as kind 2 on the cycle's nodes
// is at least as strong there.
//
// A model whose graph has no directed cycle through three nodes gets no separator at all: its cut loops, nodes and
// pivots are those with the switch off.
//
// The trial (=1; cut_loop.cpp). Where the order rows are the model, the first of these cuts move the bound at once
// (these cuts alone at the root: swath1 and swath3 334.5 -> 373.0 and 377.4 in the first round, tsp_large_1 369.1 ->
// 397.5); on the other models with a cycle they move it in no round (neos-1456979, graphdraw-domain, rocII-5-11,
// supportcase33, neos-4338804-snowy: 110 cuts in 8 rounds) and only take places in the pool from the cuts that do
// (neos-5107597-kakapo: 1145.6 at the root's end, 997.5 with 314 of them among its rows). So before its rounds a cut
// loop tries these cuts alone on a copy of its LP, and calls the separator only if the bound rises there. A loop that
// does without them is the one with the switch off, pivot by pivot.

#include <memory>
#include <vector>

#include "milp/cuts/cut.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

bool order_cycle_enabled();
bool order_cycle_trial();        // =1: a cut loop keeps the separator only after a trial that moves the bound
void set_order_cycle(int mode);  // a test's override: 0, 1 or 2, -1 the environment

// One step of the proof left out on purpose (MILP_DEBUG_ORDER_CYCLE_BREAK=1 to 4; tests: a check that finds nothing with
// the cuts as they are must find these). Never set otherwise.
enum class OrderCycleBreak {
  None = 0,
  ZeroDuration = 1,  // an arc with d = 0 is accepted: a cycle of them is feasible
  MissingArc = 2,    // a packing row that holds all of a node's arcs but one counts as holding them all
  SideLess = 3,      // the side |S| - 2 (|C| - 2)
  MixedDegrees = 4,  // each node of S counts its entering or its leaving arcs, whichever gives more
};
OrderCycleBreak order_cycle_break();
void set_order_cycle_break(int mode);  // a test's override: 0 to 4, -1 the environment

struct OrderArc {
  Index tail = -1, head = -1;  // nodes: t_head >= t_tail + d with d > 0 where
  Index col = -1;              // this binary is 1
};

// A row of the model that holds with equality, its entries' values 1 or -1 after division and all its columns integers:
// sum coef x = side at every integer point.
struct OrderEquation {
  std::vector<Index> cols;  // (without the fixed ones)
  std::vector<double> coef;
  double side = 0.0;
};

// Arcs of one node of which at most one can be 1, from one row of the model (sorted). equation >= 0: that row is
// OrderGraph::equations[equation], with 1 at each arc's column.
struct OrderPack {
  std::vector<Index> arcs;
  Index equation = -1;
};

struct OrderGraph {
  std::vector<Index> node_col;  // the time column of each node
  std::vector<OrderArc> arcs;   // sorted by tail, head and column, each once
  // The pairs (tail, head) with an arc: pair e has the arcs pair_start[e] .. pair_start[e + 1] - 1.
  std::vector<Index> pair_start;
  // Per node: its entering (leaving) arcs, and packing sets of them (the largest few, none inside another).
  std::vector<std::vector<Index>> in_arcs, out_arcs;
  std::vector<std::vector<OrderPack>> in_packs, out_packs;
  std::vector<OrderEquation> equations;
  bool in_full = false, out_full = false;  // every node has a set with all its entering (leaving) arcs
  Index components = 0;                    // strongly connected components with a cycle through three nodes or more
  Index pack_rows = 0;                     // rows of the model that gave a set
  long long work = 0;                      // matrix entries read
  bool empty() const { return arcs.empty(); }
  Index num_nodes() const { return static_cast<Index>(node_col.size()); }
  Index num_pairs() const { return pair_start.empty() ? 0 : static_cast<Index>(pair_start.size()) - 1; }
};

// The order arcs of p inside the strongly connected components with a directed cycle through at least three nodes; empty
// where there is none.
OrderGraph detect_order_graph(const MipProblem& p);

// The separator "ordcyc" on p, or null where detect_order_graph(p) is empty. *detect_work: what the detection took, for
// the caller to count once. No call's work() has it: a separator that a trial has called before and a new one report
// the same work for the same point (MILP_DEBUG_SEPA_PAR compares them).
std::unique_ptr<Separator> make_order_cycle_separator(const MipProblem& p, long long* detect_work = nullptr);

// What it did (statistics of the whole process, every cut loop and thread, sub-MIPs included): the cut loops whose
// problem has a cycle, their graphs' sizes added up, the cuts found (before the pool's choice), the rows of them left in
// the LP at the ends of the loops, and the separator's work (the detection's too). Of the trials: how many, how many kept
// the separator, and the work of the others (LP included), which the solve's deterministic work leaves out. solve()
// prints what one solve added.
struct OrderCycleCounts {
  long long loops = 0, arcs = 0, nodes = 0, components = 0, pack_rows = 0;
  long long cycle_cuts = 0, subtour_cuts = 0, rows_left = 0, work = 0;
  long long trials = 0, kept = 0, undone_work = 0;
};
OrderCycleCounts order_cycle_counts();
void count_order_cycle_rows(long long rows);  // the cut loop's rows left
void count_order_cycle_trial(bool kept, long long work);

}  // namespace milp
