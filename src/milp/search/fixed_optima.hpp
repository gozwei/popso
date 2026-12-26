#pragma once
// MILP_OA_HONEST (T-1142; default 1; 0: off): a point of a cone model is judged at the optimum of its fixed integers
// (search/branch_and_bound.cpp, judge_at_optimum and the tangent rounds of process_impl).
//
// The model check lets a point miss a cone by 1e-6 and a linear row as much, and an LP over tangents goes to that edge
// where it pays: flay04m, one thread, seed 2, took an incumbent at 54.4055349 whose integers cost 54.4058815 (6e-6 more,
// relative, against a gap of 1e-6). The search closed on it, and the final polish, which solves the same integers at
// 1e-9, could not confirm OPTIMAL: NUMERIC. With the switch, a point that misses the model by more than kHonestTol and
// would become the incumbent, or close its node, is replaced by the optimum of its integers at 1e-9 first. Where that
// solve gives no such point, the old one is judged as without the switch.
//
// An optimum needs a proof of its value (T-1174). Where the tangent rounds stop short, the conic method gives the point,
// and its "optimal" says that the point holds: a column of cost 2e-7 with 4000 to go was left at 3150, inside the
// method's dual residual. That point took the place of the right one, and the answer was OPTIMAL 1.7e-4 above the
// optimum. The LP over the tangents relaxes the problem with these integers, so its safe dual bound (Neumaier and
// Shcherbina) holds for every point with them: a point is their optimum only if its objective is within honest_value_tol
// of that bound. In one that is not, the columns outside the squares go to the LP's optimum beside the others, and its
// tangents join the LP, which goes on (Search::solve_fixed_proven); without a proof in the end nothing is stored but the
// failure.
//
// The same few assignments come back node after node (pp-n100-d10: one of them in 131 of 172 solves), so each is solved
// once per search and remembered here, a failure too. That alone does not pay for the switch: a node that no longer
// closes on its integral LP point keeps it for all its tangent rounds (pp-n100-d10: 64636 such re-solves for 10034, and
// 3.5 times the work). There the tangents at the known optimum join the node's LP, solved again at 1e-9: its value is then
// the optimum's, which closes the node, or it leaves the assignment (412 re-solves, 0.75 times the work).
//
// MILP_OA_LEAF_PROOF (T-1175; default 1; 0: off; apart from the switch above): the conic method's point closes no leaf
// without such a proof. A node with every integer fixed whose LP's point misses the cones was closed on the point of
// solve_fixed_ints, taken for the subtree's optimum; where the tangent rounds stopped short that is the conic method's,
// which says that it holds and not what the integers are worth: costs of 1e-9 on columns that reach 1e7 gave OPTIMAL
// at -4.743784 for -4.765354, the root's bound having been right. With the switch the leaf closes on the proven optimum of
// its integers, or where what is proven for them reaches the cutoff; else it stays open at that bound (NUMERIC in the end
// if no solution comes up to it). The optima are the store below, shared by both switches.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#include "milp/search/oa_stall.hpp"

namespace milp {

// A point within this of every row and bound (MipProblem::max_violation) is taken at its own objective.
inline constexpr double kHonestTol = 1e-8;

// Where the switch may act: as MILP_OA_STALL, on models whose quadratic rows are all cones, without products.
inline bool oa_honest_applies(const MipProblem& p) { return oa_stall_applies(p); }

// How far above the proven bound the objective of an optimum may be. z: with the objective's constant; claimed: what
// OPTIMAL claims there (Search::claimed_tol), as finer gaps than 1e-6 ask for more.
inline double honest_value_tol(double z, double claimed) {
  return std::min(1e-6 * std::max(1.0, std::abs(z)), claimed);
}

// Optima by integer assignment, in the order they were found (deterministic mode merges the workers' in worker order).
class FixedOptima {
 public:
  enum class Known { No, Failed, Optimum };

  // values: the most doubles held; a new entry beyond them starts over.
  explicit FixedOptima(std::size_t values = 4'000'000) : limit_(values) {}

  // ints: the integer columns' values in column order. x: the optimum, where there is one; bound: what is proven for every
  // point with these integers (no objective constant; kInf: there is none), of a failure too, where anything is.
  Known find(const std::vector<double>& ints, std::vector<double>& x, double* bound = nullptr) const {
    const auto it = at_.find(hash(ints));
    if (it == at_.end() || entries_[it->second].ints != ints) return Known::No;
    const Entry& e = entries_[it->second];
    if (bound && e.bound > -kInf) *bound = e.bound;
    if (e.x.empty()) return Known::Failed;
    x = e.x;
    return Known::Optimum;
  }

  // x empty: the assignment has no optimum that could be used.
  void add(std::vector<double> ints, std::vector<double> x, double bound = -kInf) {
    const std::size_t n = ints.size() + x.size();
    if (held_ + n > limit_) clear();
    const std::uint64_t h = hash(ints);
    if (const auto it = at_.find(h); it != at_.end() && entries_[it->second].ints == ints) return;  // the first stays
    held_ += n;
    at_[h] = entries_.size();
    entries_.push_back({std::move(ints), std::move(x), bound});
  }

  // Takes over the other's entries, which is empty after it.
  void merge(FixedOptima& other) {
    for (Entry& e : other.entries_) add(std::move(e.ints), std::move(e.x), e.bound);
    other.clear();
  }

  void clear() {
    entries_.clear();
    at_.clear();
    held_ = 0;
  }

  std::size_t size() const { return entries_.size(); }

 private:
  struct Entry {
    std::vector<double> ints, x;
    double bound = -kInf;
  };

  static std::uint64_t hash(const std::vector<double>& ints) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const double v : ints) {
      const double u = v + 0.0;  // -0.0, equal to 0.0, to the same bits
      std::uint64_t bits;
      std::memcpy(&bits, &u, sizeof bits);
      bits ^= bits >> 32;
      h = (h ^ bits) * 0x100000001b3ULL;
      h ^= h >> 29;
    }
    return h;
  }

  std::size_t limit_, held_ = 0;
  std::vector<Entry> entries_;
  std::unordered_map<std::uint64_t, std::size_t> at_;
};

}  // namespace milp
