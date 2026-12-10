#pragma once
// Lexicographic reduction for involutions that make up a component of the symmetry group on their own (T-0274,
// MILP_LEXRED, off by default).
//
// A generator gamma found by detect_symmetry that is an involution (it swaps pairs of columns) and moves no column
// that another generator moves is a component of its own: the group is <gamma> times the group of the other
// generators, which act on other columns. Of a point x and gamma(x) (both feasible, the same objective) one is
// lexicographically at least the other in any fixed order of the columns, so the search may keep only the points
// with x >=lex gamma(x), and the other generators' reductions (orbital branching, orbitopal fixing) combine with it
// (they leave gamma's columns alone).
//
// The order: the pairs (a, b), a < b, of integer columns that gamma swaps, by a (column index). Continuous pairs are
// left out of the order: gamma reverses the sign of every difference x_a - x_b at once, so the order on any set of its
// pairs is still a valid restriction, and integer values compare without a tolerance. x >=lex gamma(x) then says: at
// the first pair with x_a != x_b, x_a > x_b.
//
// Propagation on local bounds (generalized arc consistency for the lexicographic order of two vectors with
// independent entries): walk the pairs while both columns are fixed to the same value; at the first other pair,
// x_a >= x_b (lb_a >= lb_b, ub_b <= ub_a), by one more when no values of the later pairs complete it with this pair
// equal; go on to the next pair only if this one is then fixed equal. A pair that must have x_a < x_b there makes
// the node infeasible.

#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"
#include "milp/search/symmetry.hpp"

namespace milp {

struct LexInvolution {
  int gen = -1;  // the generator (index into Symmetry::gens)
  // The integer pairs (a, b), a < b, by a: the order of x >=lex gamma(x).
  std::vector<std::pair<Index, Index>> pairs;
  // Every 2-cycle (a, b), a < b, continuous ones too (gamma itself, for lexred_canonicalize).
  std::vector<std::pair<Index, Index>> swaps;
};

// MILP_LEXRED (default 0): 1 = lexicographic reduction on the involutions alone in their component (read per call).
int lexred_mode();

// The generators of sym that are involutions moving integer columns and no column another generator moves. Skips the
// generators already set in used_gen (packing orbitopes) and sets used_gen for the ones taken (orbital branching
// uses the others only). used_gen: null, or one entry per generator.
std::vector<LexInvolution> detect_lex_involutions(const MipProblem& p, const Symmetry& sym,
                                                  std::vector<char>* used_gen);

struct LexFix {
  Index col;
  bool upper;  // true: x_col <= val, false: x_col >= val
  double val;
};

// x >=lex gamma(x) on the local bounds [lb, ub]: tightens them in place and appends each change to `fixes` (a column
// changes one bound at most per call: x_a its lower, x_b its upper bound). Returns false if no point within the
// bounds satisfies it. Integer bounds are read rounded inward to 1e-6; crossed integer bounds end the walk with no
// conclusion (left to the other steps).
bool lexred_propagate(const LexInvolution& g, std::vector<double>& lb, std::vector<double>& ub,
                      std::vector<LexFix>& fixes);

// Maps x onto gamma(x) if gamma(x) is lexicographically greater (integer values rounded): the representative the
// propagation keeps (debugging: MILP_DEBUG_SOL).
void lexred_canonicalize(const LexInvolution& g, std::vector<double>& x);

}  // namespace milp
