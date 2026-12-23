#pragma once
// Cliques of literals: sets of values "x_j = v" of binaries of which at most one can be taken (T-0967; for vi_agg.hpp and
// vi_prop.hpp). They are those that single rows show, the binaries of a row side by weight as in find_clique_extensions,
// here for both values of a binary, and pairs that the caller knows of.

#include <cstddef>
#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

// A literal is 2 j + v: column j at the value v.
struct LiteralCliques {
  std::vector<size_t> start{0};  // clique q: lits[start[q] .. start[q + 1])
  std::vector<Index> lits;
  std::vector<size_t> of_start, of;  // literal l: the cliques of[of_start[l] .. of_start[l + 1]), ascending

  size_t size() const { return start.size() - 1; }
  // Whether a clique holds both (work: the entries looked at).
  bool together(Index u, Index v, long long& work) const;
};

// rows: p.A by rows. need (2 per column; null: all): the literals that matter. carry (per row, null: 0): the allowance that
// presolve's steps carried into the sides. Stops where work passes limit; false then, with the cliques so far.
bool collect_literal_cliques(const MipProblem& p, const SparseMatrix& rows, const std::vector<char>* need,
                             const std::vector<double>* carry, const std::vector<std::pair<Index, Index>>* conflicts,
                             long long limit, long long& work, LiteralCliques& out);

}  // namespace milp
