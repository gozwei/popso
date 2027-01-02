// postsolve_basis (solver/postsolve.hpp; MILP_DUALS_BASIS, T-1387).

#include <cstddef>
#include <vector>

#include "milp/solver/postsolve.hpp"

namespace milp {

Basis postsolve_basis(const MipProblem& p, const Presolver& pre, const Basis& reduced) {
  const MipProblem& q = pre.reduced();
  const auto n = static_cast<size_t>(p.num_cols()), m = static_cast<size_t>(p.num_rows());
  const auto nq = static_cast<size_t>(q.num_cols()), mq = static_cast<size_t>(q.num_rows());
  if (!pre.has_row_map() || pre.row_map().size() != mq || pre.col_map().size() != nq) return {};
  if (static_cast<size_t>(pre.orig_rows()) != m || reduced.status.size() != nq + mq) return {};
  Basis b;
  b.status.assign(n + m, VarStatus::AtLower);
  // A row that presolve removed is met without a say in the reduced LP: its logical is basic, or the column that the row
  // gave (below).
  for (size_t i = 0; i < m; ++i) b.status[n + i] = VarStatus::Basic;
  for (size_t i = 0; i < mq; ++i) b.status[n + static_cast<size_t>(pre.row_map()[i])] = reduced.status[nq + i];
  for (size_t j = 0; j < nq; ++j) b.status[static_cast<size_t>(pre.col_map()[j])] = reduced.status[j];
  // A fixed column, one of two merged ones (the other carries the sum's status) and one that took another's value without
  // a row stay nonbasic; where their value is between their bounds, the crossover moves them. A substituted column x_j
  // takes the place of its row's logical: where the row stayed (a_j x_j = b - the others' activity, x_j's bounds as its
  // sides) the reduced LP's logical of that row is x_j. Where the row, an equation again later, gave a second column too,
  // the first one had come to a bound and the last has the place.
  std::vector<VarStatus> logical(b.status.begin() + static_cast<std::ptrdiff_t>(n), b.status.end());
  std::vector<Index> held(m, -1);  // the column in the place of row i's logical
  for (const Presolver::Step& s : pre.steps()) {
    if (s.row < 0) continue;
    const auto i = static_cast<size_t>(s.row);
    if (held[i] >= 0) b.status[static_cast<size_t>(held[i])] = VarStatus::AtLower;
    held[i] = s.col;
    b.status[static_cast<size_t>(s.col)] = logical[i] == VarStatus::Basic ? VarStatus::Basic : VarStatus::AtLower;
    b.status[n + i] = VarStatus::AtLower;
  }
  return b;
}

}  // namespace milp
