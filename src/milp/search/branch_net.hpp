#pragma once
// MILP_BRANCH_NET (T-1310, found by T-1293; 1 by default since T-1317, 0: off; read at each search): integer columns that
// are a network once the other integer columns have values are branched on last.
//
// The integer columns are split into N and F. With N at integers, a row that holds one column of F is a bound on it, a
// whole number if the row's other entries and its sides are multiples of that column's entry. The rows that hold two or
// more columns of F are the network's: where every column of F has at most two entries in them, all of one size in each
// row, and rows can be reflected so that the two entries of a column have opposite signs, the matrix of F is a network
// matrix, so totally unimodular, and the LP over F alone has an integral optimum. Fixed-charge network design (flows
// x <= d y on arcs opened by y) and location (assignments x <= y to sites opened by y, also with a capacity) are of
// this kind: N the arcs and the sites.
//
// A branch on a flow moves the bound a little on both sides, so its pseudocosts look good, and decides nothing.
// neos-1324574 (36 columns open the arcs of 5,184 flows) stayed at the bound 7 for 200e9 Work, with 8 to 9 of 10 choices
// a flow where there were both; with the arcs first it ends at 8 in under 100 nodes.
//
// The split gives an ORDER of branching and nothing else: while a column of N is fractional, those of F are no
// candidates (Search::net_first). No bound, no pruning and no integrality is concluded from it, so a split that is wrong
// (cuts and a node's own rows are not looked at) costs nodes and never an answer.

#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// The order is used where N is not empty and at most this share of the integer columns. Set before any model was run.
inline constexpr double kBranchNetShare = 0.1;

struct NetColumns {
  std::vector<char> net;            // per column: 1 = in F
  Index ints = 0;                   // integer columns that are not fixed: in_net + rest
  Index in_net = 0, net_costed = 0;  // F, and those of F with a cost
  Index rest = 0, rest_costed = 0;   // N, and those of N with a cost
  Index net_rows = 0;               // rows with two or more columns of F
  Index sign = 0;                   // columns of N that are there for their signs only
  bool use() const { return in_net > 0 && rest > 0 && rest <= kBranchNetShare * ints; }
};

// Linear in the nonzeros but for a heap of the columns that leave F. The caller sees to it that p is linear
// (MipProblem::nonlinear, quadratic) and has no implications, and counts the work.
NetColumns find_net_columns(const MipProblem& p);

// One line: whether the order is used, with the sizes of N and F. At verbosity 1 where it is, or with MILP_BRANCH_NET set;
// else at 2 (recogniser_level). restart: how many went before.
void log_net_columns(const Logger& log, const NetColumns& nc, int restart);

// MILP_BRANCH_NET: 0 or 1 (the default; larger values as 1).
int branch_net_mode();

}  // namespace milp
