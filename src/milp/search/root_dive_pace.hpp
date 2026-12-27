#pragma once
// MILP_INC_DIVE_PACE (T-1121; default 3): the root dives when the root already has a point as they are set up, and the
// spacing of the tree's sub-MIPs after them (search/branch_and_bound.cpp, root_heuristics and run_sub_mips).
//
// 0: off, as before T-1210; 1: the vector-length dive alone instead of four, with the credit below; 2: the guided dive alone (the one dive that
// uses the point), with the credit; 3: as 2 without the credit.
//
// The credit: the tree's first sub-MIP waits for MILP_LNS_ITER_GAP LP iterations of the search, the root dives' among
// them, so three dives fewer let it come later (neos-1171448, one thread, seed 2: RINS at node 73 for node 28). A kept
// dive that ends at its limit stands for the three that did not run: three times its iterations count in the interval
// test until the first sub-MIP starts, and nowhere else (not in the search's LP iterations, the sub-MIPs' share of
// them, Work or the node counts).
//
// Optional search effort only: no fixing, bound, pruning or acceptance of a point follows from a dive that did not run.

#include <algorithm>
#include <limits>

namespace milp {

enum class RootDiveKeep { All, VectorLength, Guided };

// The root dives to run. pace: MILP_INC_DIVE_PACE; main_search: not a sub-MIP's search; has_point: the root had an
// incumbent as the dives were set up; guided_done: the cut loop has run the guided dive from it (MILP_CUTLOOP_HEUR=2).
inline RootDiveKeep root_dive_keep(int pace, bool main_search, bool has_point, bool guided_done) {
  if (pace < 1 || pace > 3 || !main_search || !has_point) return RootDiveKeep::All;
  return pace >= 2 && !guided_done ? RootDiveKeep::Guided : RootDiveKeep::VectorLength;
}

// The credit of the kept dive: found: it ended with a point; limit_hit: at its iteration or time limit.
inline long long root_dive_credit(int pace, bool found, bool limit_hit, long long iters) {
  if ((pace != 1 && pace != 2) || found || !limit_hit || iters <= 0) return 0;
  return 3 * std::min(iters, std::numeric_limits<long long>::max() / 16);
}

// Whether the spacing lets the tree start a sub-MIP: gap nodes since the last one, or min_gap nodes and iter_gap LP
// iterations of the search (iter_gap < 0: nodes only). credit: added to the iterations. ByCredit: only with it.
enum class LnsSpacing { Wait, Over, ByCredit };
inline LnsSpacing lns_spacing(long long nodes, long long iters, long long gap, long long min_gap, long long iter_gap,
                              long long credit) {
  if (nodes >= gap) return LnsSpacing::Over;
  if (iter_gap < 0 || nodes < min_gap) return LnsSpacing::Wait;
  if (iters >= iter_gap) return LnsSpacing::Over;
  return iters + credit >= iter_gap ? LnsSpacing::ByCredit : LnsSpacing::Wait;
}

}  // namespace milp
