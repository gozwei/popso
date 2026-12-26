#pragma once
// MILP_OA_LP_BACKUP (T-1128; default 0: off): the root's LP-guided sub-MIP (lp_rens) held back while the other root
// heuristics of a cone model look for a point (search/branch_and_bound.cpp, root_heuristics).
//
// Without an incumbent the root queues it beside the pump, RENS and the dives, and it often finds what one of them
// finds too (robust_50_0: RENS 1934 iterations, the LP sub-MIP 1635 more). With the switch it waits until the others
// have been joined and their points offered: a point that was accepted makes it needless, else it runs then, as the
// same task by the same runner, before the root goes on.
//
// The order of optional search effort only: no fixing, bound, pruning or acceptance of a point follows from a task
// that waited or did not run, and only an accepted incumbent, never a returned point, makes it needless.

#include <algorithm>
#include <cstddef>

#include "milp/search/mip_problem.hpp"

namespace milp {

// The models it is for: quadratic rows, each a recognized second-order cone (so no epigraph row of a quadratic
// objective and no convex quadratic row), and no products left to spatial branching.
inline bool all_quad_rows_are_cones(const MipProblem& p) {
  return p.bilinear.empty() && !p.quad_rows.empty() &&
         std::all_of(p.quad_rows.begin(), p.quad_rows.end(), [](const QuadRow& q) { return q.cone; });
}

// Whether the LP sub-MIP, queued as the root would without the switch, waits: beside it another task that is no dive
// and at least one dive.
inline bool lp_backup_defer(bool on, bool cones, bool has_point, size_t other_tasks, size_t dives) {
  return on && cones && !has_point && other_tasks > 0 && dives > 0;
}

// What becomes of it once the others' points have been offered. has_point: the root has an accepted incumbent;
// over: the search has ended or its time or work is spent.
enum class LpBackupNext { NotNeeded, Run, NoBudget };
inline LpBackupNext lp_backup_next(bool has_point, bool over) {
  if (has_point) return LpBackupNext::NotNeeded;
  return over ? LpBackupNext::NoBudget : LpBackupNext::Run;
}

}  // namespace milp
