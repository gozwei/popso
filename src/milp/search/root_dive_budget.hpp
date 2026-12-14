#pragma once
// The iteration budget of a root dive under MILP_ROOT_DIVE_REL (search/branch_and_bound.cpp, root_heuristics).
//
// budget: the default budget (5000 or more, about twice the root LP effort); rel: MILP_ROOT_DIVE_REL (default 2
// since T-0583; 0: off, the default budget is kept); floor: MILP_ROOT_DIVE_MIN (default 15000), or
// MILP_ROOT_DIVE_VL_MIN (default 30000) for the vector-length dive
// (T-0175: the vector-length dive finds the root solutions of net12 and rahue with 30000, the others need no
// more than 15000); lp0: the initial root LP's iterations (a barrier root's dual simplex equivalent added).
// With rel > 0 the budget is at most max(5000, floor, rel x lp0).

#include <algorithm>

namespace milp {

inline long long root_dive_budget(long long budget, double rel, double floor, long long lp0) {
  if (!(rel > 0.0)) return budget;
  return std::min(budget, static_cast<long long>(std::max({5000.0, floor, rel * static_cast<double>(lp0)})));
}

}  // namespace milp
