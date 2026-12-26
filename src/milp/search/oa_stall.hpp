#pragma once
// MILP_OA_STALL (T-1124; default 1; 0: off): the tangent rounds at a node's integral point end once the LP gives the same
// point again and again (search/branch_and_bound.cpp, process_impl).
//
// An integral point that violates a cone row by more than the separation's 1e-7 gets a tangent and a re-solve, up to
// MILP_OA_INT_ROUNDS (200) times. Where the point misses the tangent by less than the LP's own feasibility tolerance,
// the LP is optimal as it stands: no iteration, the same point, the same tangent in the next round (estein5_B: 5110 of
// 5300 such re-solves). After three in a row, and with no conic solve of the fixed integers left to change the rows
// (MILP_OA_INT_NLP_MAX), the rounds end as at their limit.
//
// The same point: every column to the last bit. The LP computes its point anew with the new rows, and a point that it
// gives with other last bits, without an iteration, counts as moved, so many such loops still run on (flay04m, seed 1:
// 35454 re-solves whose largest change of a column is 7e-15 in the median and 2e-12 or less in 99 of 100, but 2e-4 once:
// a re-solve without an iteration can move the point for real).
//
// Optional separation only. A repeat says nothing about the node: its point goes through the checks that it meets after
// the last round (closed on a point that holds, else branched), with the LP's bound as it is.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// Where the rule may act: quadratic rows, every one of them a recognised cone, and no products.
inline bool oa_stall_applies(const MipProblem& p) {
  return !p.quad_rows.empty() && p.bilinear.empty() &&
         std::all_of(p.quad_rows.begin(), p.quad_rows.end(), [](const QuadRow& q) { return q.cone; });
}

// The re-solves of one node. Lp: DualSimplex (x(), iterations()).
class OaStall {
 public:
  static constexpr int kRepeats = 3;

  // point: the caller's buffer, kept over the nodes (nothing is copied at a fractional point).
  explicit OaStall(std::vector<double>& point) : point_(point) {}

  // Right before a re-solve, with its new rows in the LP. integral: the LP's point is.
  template <class Lp>
  void before(bool integral, const Lp& lp, std::size_t cols) {
    integral_ = integral;
    iterations_ = lp.iterations();
    if (!integral) return;
    const double* x = lp.x();
    point_.assign(x, x + cols);
  }

  // Right after it. True where it counts: from an integral point, optimal, no iteration, every column as it was.
  template <class Lp>
  bool after(LpStatus st, const Lp& lp) {
    const bool same = integral_ && st == LpStatus::Optimal && lp.iterations() == iterations_ &&
                      std::equal(point_.begin(), point_.end(), lp.x());
    repeats_ = same ? repeats_ + 1 : 0;
    return same;
  }

  // Whether the rounds end at the integral point that the last re-solve left. conic_left: a conic solve of the fixed
  // integers may still run at this node.
  bool ends(bool conic_left) const { return repeats_ >= kRepeats && !conic_left; }

 private:
  std::vector<double>& point_;
  bool integral_ = false;
  long long iterations_ = 0;
  int repeats_ = 0;
};

}  // namespace milp
