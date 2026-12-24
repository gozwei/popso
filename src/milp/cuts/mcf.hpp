#pragma once
// Multi-commodity flow (network) structure of a MIP, for the cut-set separator (cuts/mir.cpp, "mcf"):
// flow conservation rows (purely continuous rows with unit coefficients, one per commodity and node),
// arc flow columns (in at most two flow rows of one commodity, with opposite orientation) and arc
// capacity rows (flow columns of the arc's commodities against integer design columns,
// sum_k f_ak <= sum_m c_m y_am; undirected edges have both directions of each commodity in the row).
// Nodes: flow rows of different commodities with the same incident capacity rows, and the rows at the
// tail (head) of a directed capacitated arc. As SCIP's mcf separator (Achterberg & Raack 2010),
// simplified (no inconsistency-tolerant node identification, no commodity-wise arc capacities).
// Detection errors never make cuts invalid: any aggregation of rows is a valid base for the c-MIR.

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct McfNetwork {
  struct FlowRow {
    Index row, node, comm;
    double mult;  // mult * (a_row x) = outflow - inflow of the commodity at the node (unit coefficients)
  };
  struct Arc {
    Index tail = -1, head = -1;  // nodes; -1: outside the network (a source or sink column)
    Index cap_row = -1;          // capacity row (-1: uncapacitated)
    bool undirected = false;     // the capacity row holds both directions of a commodity
  };
  Index num_nodes = 0, num_comms = 0;
  int rule = 0;                    // the detection rule that found it (1; 2: MILP_MCF_LONG's; 0: no network)
  std::vector<FlowRow> flow_rows;  // sorted by node
  std::vector<Index> node_start;   // flow rows of node v: [node_start[v], node_start[v + 1])
  std::vector<Arc> arcs;
  std::vector<Index> col_arc;      // per column: its arc (-1: not a flow column)
  std::vector<Index> col_comm;     // per column: its commodity (-1: not a flow column)
  std::vector<double> col_cap;     // per column: its coefficient in the arc capacity row (0: none)
  std::vector<Index> col_tail, col_head;  // per column: the nodes it leaves and enters (-1: none)
  bool empty() const { return arcs.empty() || num_nodes < 2; }
};

// Detects the network; returns an empty network if there is none (fewer than 2 nodes or no
// capacitated arc with an integer design column).
McfNetwork detect_mcf_network(const MipProblem& p);

// Test hook for MILP_MCF_LONG (-1: the environment decides; 0 / 1: off / on). With it on, a column in more
// than two candidate equality flow rows drops only the longest of them instead of all (see mcf.cpp).
extern int g_mcf_drop_long;

// MILP_MCF_MODULES (T-0977; on by default since T-0993, 0: off): the network separator also looks for cut-set cuts with
// integer capacity modules (McfModuleSearch below), and detects as with MILP_MCF_LONG=1 unless that is set to 0. Without
// a network the search is the one without the switch. set_mcf_modules: a test's override, 0 or 1, -1 the environment
// (read once per process).
bool mcf_modules_enabled();
void set_mcf_modules(int mode);

// MILP_MCF_YIELD_STOP (T-1017; off by default, 1: on): the module search stops for the rest of its cut loop when its
// first rounds show no yield (McfYield). The network separator's other cut-sets go on. The yield is the share of the
// selected cuts that bind after their round's re-solve, not the selection alone: in the first root loop of h80x6320d
// the pool takes nearly every module cut (up to 200 of a round's 500 rows) and hardly one ever binds.
// set_mcf_yield_stop: a test's override, 0 or 1, -1 the environment (read once per process).
bool mcf_yield_stop_enabled();
void set_mcf_yield_stop(int mode);

// The yield of the module search in one cut loop. It is judged once, after kRounds completed rounds in which the search
// ran: stopped if fewer than kMinBinding of the cuts selected in them were binding, or none was selected. (Measured
// over all the separator's cuts, nearly all of them module cuts, seeds 1 to 3: at most 0.08 in the root loops of
// h80x6320d that got so far, at least 0.27 in n5-3's.)
class McfYield {
 public:
  static constexpr int kRounds = 3;
  static constexpr double kMinBinding = 0.15;
  // A completed round: its module cuts selected, and those of them that bind. True if this round stops the search.
  bool add(long long selected, long long binding) {
    if (rounds_ >= kRounds) return false;
    selected_ += selected, binding_ += binding;
    if (++rounds_ < kRounds) return false;
    stopped_ = selected_ == 0 || static_cast<double>(binding_) < kMinBinding * static_cast<double>(selected_);
    return stopped_;
  }
  bool judged() const { return rounds_ >= kRounds; }
  bool stopped() const { return stopped_; }

 private:
  int rounds_ = 0;
  long long selected_ = 0, binding_ = 0;
  bool stopped_ = false;
};

// What the network separator met and did (statistics of the whole process, sub-MIPs included): the networks found, by
// rule (one per cut loop that looks for one), and of MILP_MCF_MODULES the node sets tried, the cuts found by divisor
// (a module's size, a capacity in place), those of them with a flow term, those in the LP at the end of their cut loop,
// the work, and the cut loops in which MILP_MCF_YIELD_STOP judged the search and stopped it. solve() prints what one
// solve added (verbosity 2, when a network was found).
struct McfCounts {
  long long nets1 = 0, nets2 = 0;
  long long sets = 0, cuts_module = 0, cuts_place = 0, cuts_flow = 0, lp_cuts = 0, work = 0;
  long long judged = 0, stops = 0;
};
McfCounts mcf_counts();
void count_mcf(const McfCounts& add);

// Cut-set cuts with integer capacity modules (MILP_MCF_MODULES). For a node set S and commodities K' that must cross
// into S (their demands' sum is D), the flows x_a of K' on the arcs a into S sum to at least D, and x_a <= C_a(y), the
// arc's capacity. For any split A1, A2 of these arcs
//   sum_{A1} x_a + sum_{A2} C_a(y) >= D,
// an aggregation of the flow rows of S and the capacity rows of A2, whose mixed-integer rounding with divisor delta
// is (C_a(y) = sum_m c_m y_am, f = frac(D / delta))
//   sum_{A1} x_a / (delta f) + sum_{A2} sum_m (floor(c_m / delta) + min(1, frac(c_m / delta) / f)) y_am >= ceil(D / delta).
// At an LP point the best split takes per arc the smaller term, so the violation of the best cut of (S, K', delta) costs
// one pass over the arcs that cross. The search grades node sets by it: those of the caller (the contraction's), the
// two ends of every arc, and what grows from them node by node, always by the neighbour with the best grade. K' is one
// of: the commodities with a net demand in S, those with a net supply (the same with the complement of S), and, where
// one capacity serves both directions of an edge, both together. Divisors: every module size of the arcs that cross,
// and a constant capacity in place.
// It returns aggregations of rows, not cuts: the caller's c-MIR rounds them, with its own guards, so an error here
// costs a cut and never makes one invalid.
class McfModuleSearch {
 public:
  struct Base {
    std::vector<std::pair<Index, double>> rows;  // problem rows and their multipliers: sum mult (a_i x + s_i) <= 0
    double delta = 0.0;                          // the divisor
    double violation = 0.0;                      // of the rounded inequality above, relative to max(1, its side)
    bool flow_term = false;                      // A1 is not empty
    bool in_place = false;                       // the divisor is a capacity in place, not a module's size
  };
  McfModuleSearch(const MipProblem& p, const McfNetwork& net);
  // The best violated bases (at most max_bases, best first) at the LP point x (columns, then the rows' logicals:
  // minus the row activities). sets: the caller's node sets, [start[s], start[s + 1]) of nodes.
  void run(const MipProblem& p, const double* x, const std::vector<Index>& start, const std::vector<Index>& nodes,
           long long budget, size_t max_bases, std::vector<Base>* out);
  long long work() const { return work_; }  // of the last run
  long long sets() const { return sets_; }  // node sets graded in the last run
  double weight(Index comm) const { return weight_[comm]; }  // |coefficient| of its flows in a base's flow rows

 private:
  static constexpr int kModes = 3;  // K': net demand in S, net supply in S, both
  struct Flow {
    Index comm, tail, head;
    double x;  // weighted LP value
  };
  struct Module {
    double a, z;  // the capacity's term is -a z with z >= 0 the distance from the closest bound
  };
  struct Divisor {
    double d;
    bool in_place;
  };
  struct Grade {
    double score[kModes];
    Divisor div[kModes];
  };
  struct Crossing {
    Index arc;
    double in, out;       // flow of the net demand commodities into S, of the net supply ones out of S
    bool enters, leaves;  // where such flow can be
  };
  struct Candidate {
    double score;
    std::uint64_t key;
    int mode;
    Divisor div;
    std::vector<Index> nodes;
  };
  void load_point(const MipProblem& p, const double* x);
  // The current set: its nodes, supplies and crossing arcs. enter / leave: a node on trial (in_ and supply_ only).
  void clear_set();
  void add_node(Index v);
  void enter(Index v);
  void leave(Index v);
  bool crosses(Index a) const;
  // The arcs that cross the set, with node v (>= 0) on trial, and the flows of its commodities on them.
  void collect_crossing(Index v);
  double list_arcs(int mode);  // the mode's arcs and flows (list_, list_x_); returns its demand
  void collect_divisors();     // for list_
  // The relative violation of the best split for divisor d; flow_ has the choice per arc of list_ (1: flow).
  double split(double demand, double d);
  // One try of it; constants: arcs with a constant capacity may count by it (it moves the cut's side, so the choice is
  // a fixed point of a few passes), else they count by their flow and one pass gives the best choice.
  double split_from(double demand, double d, bool constants);
  // The grades of the set, with node v (>= 0) on trial, from the table of the sets seen (key: the set's); a new set's
  // violated bases become candidates.
  const Grade& graded(Index v, std::uint64_t key);
  void keep_best(size_t count);  // of the candidates
  void grow(const Index* from, size_t len, int mode, long long budget);

  const McfNetwork& net_;
  Index n_ = 0;
  // The structure.
  std::vector<double> weight_;                          // per commodity: its flow's use of capacity
  std::vector<double> cap_mult_;                        // per arc: multiplier of the capacity row in a base (0: none)
  std::vector<Index> arc_start_, arc_cols_;             // flow columns by arc
  std::vector<Index> ent_start_;                        // the capacity rows' other entries by arc
  std::vector<std::pair<Index, double>> ents_;          // column, capacity per unit
  std::vector<Index> inc_start_, inc_;                  // arcs by node
  std::vector<std::uint64_t> node_key_;
  bool any_undirected_ = false;
  // The LP point.
  std::vector<Index> flow_start_;
  std::vector<Flow> flows_;
  std::vector<Index> mod_start_;
  std::vector<Module> mods_;
  std::vector<double> cap_const_;  // per arc: K, the capacity is K - sum a z
  std::vector<char> cap_ok_;       // the capacity row can be used
  std::vector<std::pair<Index, double>> places_;  // arcs with a capacity in place (every module at its lower bound)
  std::vector<double> sizes_;       // the network's module sizes, if they are few
  std::vector<double> row_supply_;  // per flow row (as net_.flow_rows): outflow - inflow
  // The current set.
  std::vector<char> in_, arc_in_cross_;
  std::vector<Index> members_, cross_;
  std::vector<double> supply_, undo_;
  std::vector<char> supply_rows_;  // per commodity: listed in comms_
  std::vector<Index> comms_;       // commodities with a flow row in a set of this path
  std::vector<Crossing> crossing_;
  std::vector<Divisor> divs_;
  std::vector<Index> list_;
  std::vector<double> list_x_;
  std::vector<char> flow_, flow2_;
  std::unordered_map<std::uint64_t, Grade> seen_;
  std::unordered_set<std::uint64_t> grown_;  // set and mode from which a path went on
  std::vector<Candidate> cands_;
  long long work_ = 0, sets_ = 0;
};

}  // namespace milp
