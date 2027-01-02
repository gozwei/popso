#pragma once
// Pairs of binary literals that cannot both hold, found by propagating the two together. The clique separator uses them in
// the cut loop on the folded LP only (MILP_ORBIT_PROOF, orbit_proof.hpp; T-1408, T-1418).
//
// The cut probing (CutData::probe) fixes one binary at a time, so it finds that x = 1 forces y = 0 only where the rows say
// so from x = 1 alone. A shift that starts in the first period and has at most 10 periods does not reach the 11th: x_1 = 1
// alone tightens nothing in period 11, x_1 = 1 and x_11 = 1 together force the ten periods between them and break the row on
// the length. Which pairs to try is read off a point: only a pair whose values there add up to more than 1 gives a violated
// cut l_a + l_b <= 1.

#include <cstdint>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"

namespace milp {

struct PairProbeStats {
  long long firsts = 0;  // literals fixed alone
  long long pairs = 0;   // pairs propagated together
  long long work = 0;    // matrix entries touched
  bool capped = false;   // the work limit (or an interrupt) ended the search
};

// Literals: 2 j is x_j = 1, 2 j + 1 is x_j = 0, as in CutData::conflict_lit.
class PairProber {
 public:
  explicit PairProber(const MipProblem& p);

  // Appends the pairs (a < b) that cannot both hold at any point of the problem and whose values at x add up to more than
  // 1 + 1e-5. The first literal of a pair is one of the columns `firsts`, fractional at x; the second one is any literal that
  // is fractional or at 1 there. A pair once propagated is not tried again by this object: its caller keeps those found.
  void find(const double* x, const std::vector<Index>& firsts, long long work_limit, std::vector<std::pair<Index, Index>>& out,
            PairProbeStats& st);

 private:
  void firing(Index i, bool upper, std::vector<Index>& out, PairProbeStats& st);

  const MipProblem& p_;
  std::shared_ptr<const SparseMatrix> rows_;
  DomainPropagator prop_;
  std::vector<double> l1_, u1_, l2_, u2_;        // bounds with the first literal, and with both
  std::vector<double> min_act_, max_act_, top_;  // per row: activities within the problem's bounds, the largest |a| (u - l)
  std::vector<double> dmin_, dmax_;              // what the first literal adds to them (rows stamped gen_)
  std::vector<Index> t1_, t2_, seed_, near_, changed_;
  std::vector<int> row_stamp_, col_stamp_;
  int gen_ = 0;
  std::unordered_set<uint64_t> tried_;  // over all calls: the problem's bounds stay
};

}  // namespace milp
