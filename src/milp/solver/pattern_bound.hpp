#pragma once
// MILP_PATTERN_BOUND (T-1314; on by default since T-1325; 0: nothing is read or scanned): cutting stock and bin packing
// written with one integer column per item and bin,
//
//   min f sum_k y_k,  sum_i s_ik x_ik <= C_k y_k for every bin k,  sum_k x_ik >= d_i (or = d_i) for every item i,
//   x integer, 0 <= x_ik <= u_ik, y binary, and any other rows.
//
// The bound. s_i, C, u_i: the least size of item i, the largest capacity and the largest upper bound over the bins, all
// integers after one common power of ten. p_i >= 0 integers, and V the largest sum_i p_i a_i over the fillings of a bin
// (integers 0 <= a_i <= min(u_i, d_i) with sum_i s_i a_i <= C). Take any point of the model and lower its x until each
// item has exactly d_i: every bin with y_k = 0 is empty, every other holds a filling, so sum_i p_i d_i <= V sum_k y_k and at
// least ceil(sum_i p_i d_i / V) bins are paid for. All in 64-bit integers; the prices p come from the LP over the
// fillings (Gilmore and Gomory's column generation, in doubles) and can only make the bound weaker, never wrong. The other
// rows only take points away; a row that is not read as an item's only weakens the bound too.
//
// The point. The LP's fillings rounded down, the rest by the same LP again (a dive), a few times with other choices. It is
// a guess for the search (SearchOptions::candidate), and that none was found says nothing.

#include <cstdint>
#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// 0: off. 1 (the default): the bound and the point. Read once per process.
int pattern_bound_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_pattern_bound_mode(int mode);

struct PatternLimits {
  bool point = true;             // whether a point is wanted
  long long table = 1LL << 26;   // cells (bytes) of one knapsack's table
  std::function<bool(long long steps)> stop;  // asked with the steps so far, true to give up
};

struct PatternReport {
  bool recognised = false;
  const char* reason = "";  // why it is not a model of this form, or what ended the LP over the fillings early
  int bins = 0, items = 0, sizes = 0;
  bool same = false;        // every bin has the same capacity, items, sizes and upper bounds
  long long capacity = 0, demand = 0;
  double lp = 0.0;          // the value of the LP over the fillings (where it ended early: so far)
  long long least = 0;      // the bins needed at least (0: nothing proved)
  std::vector<Index> y;     // the bins' columns: sum y >= least
  double cost = 0.0;        // of each
  std::vector<double> x;    // a point of the model with `used` bins, or empty
  long long used = 0;
  const char* no_point = "";
  bool contradiction = false;  // a point below the bound, which cannot be: neither is given
  int rounds = 0, tries = 0;
  long long steps = 0;      // table cells and entries visited
  double seconds = 0.0;
};

PatternReport pattern_bound(const MipProblem& p, std::uint64_t seed, const PatternLimits& limits = {});

extern const CandidateOrigin kPatternOrigin;  // its point in the search's log

}  // namespace milp
