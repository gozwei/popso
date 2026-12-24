#pragma once
// MILP_DICUT (T-0974; 1 by default since T-0993, 0: off): dicut inequalities of single-commodity networks whose arcs are
// opened by binaries (fixed-charge network design, facility location by flows, lot sizing: a time line is a network too).
//
// The network, all of it read from the model's own rows and bounds, every number compared exactly:
//   - a node v is a row on continuous columns only, all with the same |coefficient|, that gives
//     (flow in) - (flow out) >= d_v, from an equation or from the one side of an inequality that says so;
//     d_v > 0: a demand (a sink), d_v < 0: a supply of at most |d_v|;
//   - an arc a is a column x_a >= 0 in one or two node rows, with opposite signs in two (in one: its other end is
//     outside, from where any amount may come);
//   - a switch of a is a row x_a <= u_a y_a with a binary y_a and nothing else.
//
// The inequality. For a set S of nodes and a part K of its sinks, with P = the demand of K, Q = the supply in S,
// D = P - Q > 0 and D_a = the demand of K that can be reached from the head of a by arcs inside S:
//   sum {x_a : a in A1} + sum {min(u_a, D_a) y_a : a in A2} >= D
// for every split A1, A2 of the arcs into S (those without a switch are in A1).
// Proof: x >= 0 meets the rows of S. Split it into paths and cycles inside S. The demand of K is met by paths that start
// at an arc into S or at a supply in S; the supplies give at most Q. What arc a brings to K is at most x_a, at most D_a,
// and 0 when y_a = 0 (x_a is 0 then), at most u_a when y_a = 1. The rows outside S, other rows of the model, upper bounds
// and what leaves S again do not matter. What does: x_a >= 0, every arc into S counted, the supplies in S taken off,
// and D_a being the demand reached by any arc of the model inside S, not by those with flow at the point.
//
// Two readings more (MILP_DICUT=2, T-1040):
//   - Copies. Equations on the same flows with the same signs, up to a factor, are one node: the first of them. A cut
//     needs none of the others, so leaving them out is always valid; with them a flow is in more than two node rows, and
//     no network is seen.
//   - Lower bounds. A column x >= l > 0 that leaves node v and enters no other node (it ends outside) takes at least l
//     from v. With x = l + x', x' >= 0, the row of v reads (flow in) - (flow out, x' in the place of x) >= d_v + l, and
//     the proof above holds for it word by word: x' leaves v, so it is an arc into no set, and the inequality has no
//     term of it. Only the network's d_v changes (rounded down), not the model. A column that comes from outside keeps
//     its x >= 0: there the same step would lower d_v. Nor is a column between two nodes read so.
//
// Separation (one maximum flow per sink t): with K = {t} the best split takes min(x*_a, min(u_a, d_t) y*_a) for an arc,
// so the most violated set is a minimum cut between the supplies (and the outside) and t. Both ends of the minimum cuts
// are taken, that nearest to t and that farthest, each also with K = all sinks of S; and the sets that grow from {t} by
// the node that sends the most into the set.

#include <cstdint>
#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_DICUT: 0 off, 1 (the default) before presolve (presolve/dicut_rows.hpp), 2 the same with copies and lower bounds
// read as above (DicutDetectOptions::copies, lower_bounds).
int dicut_mode();

// One step of the proof left out on purpose (MILP_DEBUG_DICUT_BREAK; tests and tools/adversary: a check that finds
// nothing with the cuts as they are must find these). Never set otherwise.
enum class DicutBreak {
  None = 0,
  Coefficient = 1,  // min(u_a, D_a) less one
  Supply = 2,       // the supplies in S are not taken off
  Arc = 3,          // one arc into S is left out
  Bound = 4,        // the lower bound of a column that comes from outside is a demand too (detection, with lower_bounds)
};
DicutBreak dicut_break();

struct DicutNetwork {
  struct Arc {
    Index tail, head;  // nodes; -1: outside
    Index col;         // the flow column
    Index y;           // its switch (-1: none)
    double u;          // x_col <= u y (rounded up)
  };
  // A connected set of nodes, nodes [first_node, end_node). A set of rows whose flows can be read in both directions
  // (equations) may be here twice, once in each: what was a supply is a demand in the other.
  struct Component {
    Index first_node, end_node;
    bool integral;  // every d_v and u_a an integer, their sums exact
    Index sinks, sources, stubs, switched;
  };
  std::vector<double> demand;       // d_v, rounded down
  std::vector<Index> node_row;      // the model's row
  std::vector<Arc> arcs;            // by component
  std::vector<Index> in_start, in_arc, out_start, out_arc;  // arcs by head and by tail
  std::vector<Component> components;
  std::vector<Index> sinks;         // nodes with d_v > 0, by component
  Index switched = 0;               // columns with a switch in some component
  Index copies = 0;                 // equations left out as copies of another (also where no network was found)
  Index bounds = 0;                 // columns whose lower bound is in some d_v
  long long work = 0;               // elementary steps of the detection
  Index num_nodes() const { return static_cast<Index>(demand.size()); }
  bool empty() const { return components.empty(); }
};

struct DicutDetectOptions {
  Index min_nodes = 4;     // per component
  Index min_switches = 5;  // in the model
  bool both_ways = true;
  bool copies = false;        // repeated equations are one node
  bool lower_bounds = false;  // a lower bound of a column that ends outside is a demand
  DicutBreak broken = DicutBreak::None;  // only Bound is read here
};

DicutNetwork detect_dicut_network(const MipProblem& p, const DicutDetectOptions& opt = {});

// sum coef >= rhs (columns ascending, each once).
struct DicutRow {
  std::vector<std::pair<Index, double>> coef;
  double rhs = 0.0;
  double violation = 0.0;  // at the point it was found, relative to rhs
  Index sink = -1;         // the node its set was found from
  uint64_t hash = 0;       // of coef and rhs
  double activity(const double* x) const {
    double s = 0.0;
    for (const auto& [j, a] : coef) s += a * x[j];
    return s;
  }
};

struct DicutOptions {
  double min_violation = 1e-4;        // relative to the right side
  int grow = 10;                      // greedy growth: the largest set (0: none)
  long long round_work = 200'000'000;  // elementary steps of one call; then the next call goes on with the next sink
  DicutBreak broken = DicutBreak::None;
};

struct DicutStats {
  long long calls = 0, flows = 0, below = 0, augmentations = 0, sets = 0, found = 0, work = 0;
};

class DicutSeparator {
 public:
  DicutSeparator(DicutNetwork net, const DicutOptions& opt);
  // Appends the violated inequalities found at x (the model's columns), each once per call.
  void separate(const double* x, std::vector<DicutRow>& out);
  const DicutNetwork& network() const { return net_; }
  const DicutStats& stats() const { return stats_; }
  long long scratch_bytes() const;  // of the flow graph and the sets

 private:
  struct Edge {
    Index to, rev;    // the other node of the component's flow graph, the reverse edge's index
    double cap, base;
    Index arc;        // the network's arc (-1: a supply)
  };
  void build_flow_graph(const DicutNetwork::Component& c);
  double max_flow(Index t, double demand);  // in units of the demand, stopped at 1
  // The inequality of the set `set_` (marked in in_set_): K = {only}, or every sink of the set with only < 0.
  void test_set(Index t, Index only, std::vector<DicutRow>& out);
  void reach_all(bool integral);
  void set_from(std::vector<Index> nodes);

  DicutNetwork net_;
  DicutOptions opt_;
  DicutStats stats_;
  size_t next_sink_ = 0;
  const double* x_ = nullptr;
  std::vector<Index> node_comp_;
  // The flow graph of the current component: its nodes from 0, the last one the origin of all flow.
  Index comp_ = -1, first_ = 0, origin_ = 0;
  std::vector<Index> edge_start_;
  std::vector<Edge> edges_;
  std::vector<Index> level_, cursor_, queue_;
  std::vector<Index> set_;
  std::vector<char> in_set_;
  std::vector<double> reach_;  // D_a by the arc's head
  std::vector<Index> stack_, order_, low_, scc_;
  std::vector<uint64_t> bits_;
  std::vector<uint64_t> seen_;  // the hashes of this call's rows
};

}  // namespace milp
