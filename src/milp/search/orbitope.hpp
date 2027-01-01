#pragma once
// Packing/partitioning orbitopes (Kaibel & Pfetsch) and orbitopal fixing.
//
// A full orbitope is an r x p matrix of binary columns on which the symmetry
// group acts as the symmetric group S_p permuting its columns (e.g. identical
// trucks, machines or bins: x[task][truck]). Detection follows HiGHS: a
// component of the generators found by detect_symmetry whose generators are
// all involutions with r 2-cycles each, and each either swaps two existing
// matrix columns or maps one existing column onto a new one.
//
// If every matrix row is a set packing row (at most one 1, e.g. a set
// packing/partitioning constraint of the model), the representatives with
// lexicographically decreasing columns are exactly the matrices whose
// columns' leading ones alpha_0 < alpha_1 < ... (rows of their first 1) are
// strictly increasing, all-zero columns last. Restricting the search to these
// representatives keeps an optimal solution. Orbitopal fixing derives from the
// local 0/1 fixings:
//   lower bounds on alpha_c (first row not fixed to 0, after alpha_{c-1}):
//     x_ic = 0 above it, the whole column if there is none;
//   upper bounds on alpha_c (first row fixed to 1, or alpha_{c+1} - 1):
//     infeasible if below the lower bound, x_ic = 1 if both coincide.
// The search must then not use other symmetry reductions on these columns
// (orbital branching uses the remaining generators only).
//
// MILP_ORBITOPE_FULL=1 (off): the matrix also keeps the binary rows that are
// not packing rows (Orbitope::extra), and a component with such rows only is
// an orbitope too. Those rows are used in the order in which a node's path
// first bounds one of their entries (after the packing rows, which stay first
// in their static order): the columns must be lexicographically non-increasing
// over the rows used, and orbitope_propagate_lex fixes what that forces (the
// full-orbitope fixing of Bendotti, Fouilhoux and Rottner, Math. Program. 186,
// 2021, with the rows in the branching order of van Doornmalen and Hojny's
// orbitopal reduction, arXiv 2211.01295, section 3, Example 4). See
// Search::orb_rows for the order and why it keeps a representative of every
// solution.

#include <vector>

#include "milp/search/mip_problem.hpp"
#include "milp/search/symmetry.hpp"

namespace milp {

struct Orbitope {
  Index rows = 0, cols = 0;  // rows: the packing rows (the first rows of var)
  Index extra = 0;           // the other binary rows, after them (MILP_ORBITOPE_FULL only)
  std::vector<Index> var;    // var[i * cols + c]: column of the model at matrix entry (i, c), i < rows + extra
  Index at(Index i, Index c) const { return var[static_cast<size_t>(i) * static_cast<size_t>(cols) + c]; }
  // swaps[c]: the verified symmetry exchanging matrix columns c and c + 1 (moved columns and images).
  std::vector<std::vector<std::pair<Index, Index>>> swaps;
};

// Whether MILP_ORBITOPE_FULL is set (read at each call: once per search and per symmetry-breaking pass).
bool orbitope_full();

// Maps a point onto its representative (lexicographically decreasing matrix columns over the
// packing rows, or over the rows of `order` in that order: indices below rows + extra) by
// exchanging adjacent matrix columns with the verified swaps (a stable sort; debugging:
// MILP_DEBUG_SOL).
void orbitope_canonicalize(const Orbitope& o, std::vector<double>& x, const std::vector<Index>* order = nullptr);

// Packing orbitopes among the generators of sym. used_gen[g] is set for every
// generator of a component that became an orbitope. full: the binary rows that are
// not packing rows too (Orbitope::extra), and components with such rows only. work_done: the row
// entries hashed are added to it. After time_limit seconds, or once the solve is interrupted, the
// components not decided yet are left out and *clock_stop is set (infinite: no look at the clock).
std::vector<Orbitope> detect_packing_orbitopes(const MipProblem& p, const Symmetry& sym,
                                               std::vector<char>* used_gen, bool full = false,
                                               long long* work_done = nullptr, double time_limit = kInf,
                                               bool* clock_stop = nullptr);

// Orbitopal fixing on local bounds [lb, ub]: appends each tightened column to
// `tightened` (and its new bound to `fixed_one` as 1 if fixed to one, 0 if to
// zero). Returns false if no representative lies within the bounds.
bool orbitope_propagate(const Orbitope& o, std::vector<double>& lb, std::vector<double>& ub,
                        std::vector<Index>& tightened, std::vector<char>& fixed_one);

// Orbitopal fixing for binary rows of any kind: the matrix columns must be lexicographically
// non-increasing over the rows order[0], order[1], ... (indices below rows + extra). From the
// lexicographically largest column 0 within its bounds and each next column's largest value
// not above its predecessor's (max_c), and likewise the smallest values from the last column
// back (min_c), the values column c can take with some completion of the others are exactly
// those within its bounds between min_c and max_c: the entries before the first row where the
// two differ are fixed to their common value. Returns false if no such matrix lies within the
// bounds. Appends as orbitope_propagate does; scratch: reused memory.
bool orbitope_propagate_lex(const Orbitope& o, const std::vector<Index>& order, std::vector<double>& lb,
                            std::vector<double>& ub, std::vector<Index>& tightened, std::vector<char>& fixed_one,
                            std::vector<char>& scratch);

}  // namespace milp
