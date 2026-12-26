#pragma once
// Statistics of the LP's optimal face (MILP_FACE_STATS, off; T-1159): what moving the LP point inside the optimal face
// would take from the branching, counted before anything of the kind is built.
//
// At the root after its first LP and at sampled nodes of depth 5, 10 and 20: the share of nonbasic variables with a zero
// reduced cost, the fractional integer columns, the same after DualSimplex::degenerate_moves with the node LP's own work
// as its budget, which moves those were, and how many of the columns strong branching probed at the node are integral at
// the moved point. All of it on a copy of the LP, its work taken off the thread's count (core/work.hpp): the search is
// the same with the switch on.

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

// Which nodes are sampled: of the nodes of each depth of kDepths that a worker branches on, every kStride-th from the
// first one on, up to the worker's share of the model's kSamples. Counted per worker: a deterministic tree has the same
// samples whatever its threads do.
class FaceSampler {
 public:
  static constexpr int kKinds = 3;
  static constexpr std::array<int, kKinds> kDepths{5, 10, 20};
  static constexpr std::array<int, kKinds> kStride{1, 2, 4};
  static constexpr std::array<int, kKinds> kSamples{40, 80, 80};  // of a model, its restarts included
  using Counts = std::array<int, kKinds>;

  // Worker `index` of `workers`; `taken`: the samples of the searches before a restart. Not started: no samples.
  void start(const Counts& taken, int workers, int index) {
    for (int k = 0; k < kKinds; ++k) {
      const int left = kSamples[k] > taken[k] ? kSamples[k] - taken[k] : 0;
      left_[k] = left / workers + (index < left % workers ? 1 : 0);
    }
  }
  // Whether the next node of this depth that is branched on is a sample.
  bool due(int depth) const {
    const int k = kind(depth);
    return k >= 0 && left_[k] > 0 && seen_[k] % kStride[k] == 0;
  }
  // A node of this depth is branched on.
  void branched(int depth) {
    const int k = kind(depth);
    if (k < 0) return;
    if (due(depth)) --left_[k];
    ++seen_[k];
  }
  // The place of a depth in kDepths; -1: not sampled.
  static int kind(int depth) {
    for (int k = 0; k < kKinds; ++k) {
      if (kDepths[k] == depth) return k;
    }
    return -1;
  }

 private:
  Counts left_{}, seen_{};
};

// One LP point and what the moves make of it.
struct FaceSample {
  Index nonbasic = 0;  // nonbasic columns and logicals, fixed ones left out
  Index zero = 0;      // of these, with a zero reduced cost
  int ints = 0;        // integer columns that are not fixed
  int frac = 0;        // integer columns fractional at the LP's point
  long long lp_work = 0;  // the work of the LP: the moves' budget
  DualSimplex::MoveTrace moves;
  int frac_within = 0, frac_end = 0;  // fractional at moves.within and at moves.end
  // The LP solved again from the moved basis, as a search that used the point would.
  LpStatus again = LpStatus::Optimal;
  long long again_work = 0, again_iters = 0;
  int frac_again = 0;
  double again_shift = 0.0;  // its objective less the LP's
  std::vector<double> again_x;

  // The parts of the log line that do not depend on where the sample was taken.
  std::string line(const std::vector<Index>& cands, double itol) const;
};

// lp: solved to optimality; copied, not touched. The work is not counted on this thread.
FaceSample face_sample(const DualSimplex& lp, const std::vector<char>& is_int, const Tolerances& tol, long long lp_work);

// How many of these columns are integral in x.
int face_integral(const std::vector<Index>& cols, const std::vector<double>& x, double itol);

// Every search of this process with the switch on so far (tests).
struct FaceStatsTotals {
  std::atomic<long long> root{0}, nodes{0}, moved{0};  // samples; those at which a move was made
};
inline FaceStatsTotals& face_stats_totals() {
  static FaceStatsTotals t;
  return t;
}

}  // namespace milp
