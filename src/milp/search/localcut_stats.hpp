#pragma once
// Statistics of cuts from a node's own bounds (MILP_LOCALCUT_STATS, off; T-1165): what the existing separators would find
// in the tree if they saw the bounds of the node instead of the global ones, counted before local cuts are built.
//
// At sampled nodes of depth 5, 10, 20 and 40, after the node's LP: one round of lifted covers, c-MIR on the row
// aggregations, cliques, implied bounds and Gomory cuts from the node's basis, once with the global bounds (G) and once
// with the node's (L), and the node's LP solved again with the best 20 cuts of each. A third arm (T) is G with the
// tableau c-MIR cuts, the globally valid tableau class of the tree. All of it on copies, the work taken off the thread's
// count (core/work.hpp): the cuts are thrown away and the search is the same with the switch on.

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// Which nodes are sampled: of the nodes of each depth of kDepths whose LP leaves a worker something to branch on, every
// kStride-th from the first one on, up to the worker's share of the model's kSamples. Counted per worker: a
// deterministic tree has the same samples whatever its threads do.
class LocalCutSampler {
 public:
  static constexpr int kKinds = 4;
  static constexpr std::array<int, kKinds> kDepths{5, 10, 20, 40};
  static constexpr std::array<int, kKinds> kStride{1, 2, 4, 4};
  static constexpr std::array<int, kKinds> kSamples{32, 56, 56, 56};  // of a model, its restarts included
  using Counts = std::array<int, kKinds>;

  // Worker `index` of `workers`; `taken`: the samples of the searches before a restart. Not started: no samples.
  void start(const Counts& taken, int workers, int index) {
    for (int k = 0; k < kKinds; ++k) {
      const int left = kSamples[k] > taken[k] ? kSamples[k] - taken[k] : 0;
      left_[k] = left / workers + (index < left % workers ? 1 : 0);
      seen_[k] = 0;
    }
  }
  // The next node of this depth: whether it is a sample.
  bool take(int depth) {
    const int k = kind(depth);
    if (k < 0 || left_[k] == 0 || seen_[k]++ % kStride[k] != 0) return false;
    --left_[k];
    return true;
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

// One round of cuts at a node and the node's LP with the best of them.
struct LocalCutArm {
  enum Class { kCover, kMir, kClique, kImplied, kGomory, kTableau, kClasses };
  struct Found {
    int cuts = 0;           // violated cuts, as the pool takes them
    double efficacy = 0.0;  // the best one's
    int chosen = 0;         // among the best 20 of the round
    int binding = 0;        // of these, tight in the LP solved again
    long long work = 0;     // Separator::work()
  };
  std::array<Found, kClasses> found{};
  std::vector<Cut> rows;  // the chosen cuts (Cut::sepa: the class)
  LpStatus status = LpStatus::Optimal;
  bool closed = false;     // the LP with them is infeasible or reaches the cutoff
  double objective = 0.0;  // the LP's with them; the node's where it was not solved to the end or there was no cut
  long long lp_work = 0, lp_iters = 0;

  long long sep_work() const;
};

struct LocalCutSample {
  double objective = 0.0, cutoff = kInf;  // the node LP's; as the LP has them (no offset)
  long long lp_work = 0;                  // the work of the node's LPs
  int tight = 0;                          // columns with a bound tighter than the global one
  bool stopped = false;                   // an interrupt or the time limit came: not to be read
  LocalCutArm global, tableau, local;     // G, T and L

  // The part of the log line that does not depend on where the sample was taken; objectives as sense (v + offset).
  std::string line(double sense, double offset) const;
};

// p: the model; data: its cut data under its own bounds; glb, gub: the global bounds now (within p's). lp: the node's
// LP, optimal, its first rows the model's and its column bounds the node's; copied, not touched. opt: the options (the
// cutoff) of the solves with cuts. The work is not counted on this thread.
LocalCutSample localcut_sample(const MipProblem& p, const CutData& data, const std::vector<double>& glb,
                               const std::vector<double>& gub, const DualSimplex& lp, const LpOptions& opt,
                               long long lp_work);

// Every search of this process with the switch on so far (tests).
struct LocalCutTotals {
  std::atomic<long long> samples{0}, global_cuts{0}, local_cuts{0};
};
inline LocalCutTotals& localcut_totals() {
  static LocalCutTotals t;
  return t;
}

}  // namespace milp
