#pragma once
// Strong branching's closed children (MILP_SB_PROOF, T-1044; 2 by default since T-1092, 0 turns it off). A probe that
// ends infeasible or at the cutoff proves that its child holds no point better than the cutoff. At 0 that proof only
// selects the column: the child is made like any other, and its node proves the same again (path, propagation or its LP).
// MILP_SB_PROOF=1 counts what that costs and what it teaches, and changes nothing: the closure of the selected column
// is kept beside the tree under the child's node id, and the child is followed through its normal processing.
//
// MILP_SB_PROOF=2 hands the proof on: the closed child is still made (two children, both descriptors whole), with the
// probe's cutoff as its lower bound (sb_closure_bound). That is an absolute bound in the coordinates of the node
// bounds, and true whatever happens later: no point of the child lies below it. It is not infinite for an infeasible LP
// either, whose bounds rest on that cutoff. Both queue drivers compare a node's bound with the cutoff they have when
// they take the node, which is the proof's check at its use: at the same or a lower cutoff the child is dropped without
// its LP, and at a higher one (a cutoff taken back) it is processed as any other. A closure that does not fit the child
// exactly, or is no proof, gives no bound. 3 is both; the count then sees only the children processed all the same.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include "milp/core/types.hpp"

namespace milp {

// What a probe proved about its child.
enum class SbClose : std::uint8_t {
  None,        // nothing: open, stopped at the iteration limit, skipped, failed
  Infeasible,  // the probe's LP is infeasible, by a ray that holds without the tolerances
  Stopped,     // stopped at the cutoff by a confirmed dual bound
  Bound,       // solved to optimality, its safe bound at or above the cutoff
  Unsure,      // infeasible within the tolerances only, or no safe bound taken: no proof
};

// The closed side of the selected column.
struct SbClosure {
  Index var = -1;
  int dir = 0;  // -1 down, +1 up
  SbClose kind = SbClose::None;
  // The cutoff the probe ran against. Every kind rests on it, an infeasible LP too: the node's bounds come from
  // propagation with the objective row, conflicts and reduced costs, which hold below the cutoff only.
  double cutoff = kInf;
  long long iters = 0;    // the probe's LP iterations
  long long node = -1;    // the node probed
  double side = 0.0;      // the child's new bound on var: its upper one (dir -1), its lower one (dir +1)
  bool orbital = false;   // the probe bounded the column's orbit too, or symmetry reductions act in the search
  bool own_rows = false;  // the LP had rows of the node's own (valid in its subtree only)
  bool dropped = false;   // the node's reduced-cost fixings are not in the child's path (memory pressure)
  // Usable as a proof about the child: certain, and about its region (the path; what the node deduced from the path
  // holds for every better point in it, so a dropped fixing loses no validity, but such a child is not counted here:
  // it is not the region the LP had).
  bool certain() const { return kind != SbClose::None && kind != SbClose::Unsure && !orbital && !dropped; }
};

// The switch: 0 off, 1 count, 2 hand the proof on as the child's bound, 3 both.
enum : int { kSbProofCount = 1, kSbProofUse = 2 };

// The lower bound the closure c proves for the child of node that bounds column var by side in direction dir, on every
// point of the child: the cutoff of the probe. -inf where c is no proof or not one about this child: another node's,
// column's or side's, one with rows of the node's own in its LP, or without a cutoff.
inline double sb_closure_bound(const SbClosure& c, long long node, Index var, int dir, double side) {
  if (!c.certain() || c.own_rows || !(c.cutoff < kInf)) return -kInf;
  return node >= 0 && c.node == node && c.var == var && c.dir == dir && c.side == side ? c.cutoff : -kInf;
}

// What one closed child did when its node was processed.
struct SbChildRun {
  int outcome = -1;  // the search's outcome code (count_outcome), -1: none (stopped)
  bool lp = false;   // it reached its LP
  long long iters = 0, work = 0, ns = 0;
  long long conflicts = 0, pc_updates = 0;
  double cutoff = kInf;  // the cutoff at its end
};

// Every search of this process with the switch on so far, the sub-MIPs' included (tests).
struct SbProofTotals {
  std::atomic<long long> made{0}, seen{0}, lp{0}, relaxed{0}, against{0};
  std::atomic<long long> given{0}, refused{0};  // MILP_SB_PROOF=2: closures that gave their child a bound, or did not
  std::atomic<long long> given_sub{0}, refused_sub{0};  // those of them in sub-MIPs
};
inline SbProofTotals& sb_proof_totals() {
  static SbProofTotals t;
  return t;
}

// given and refused at one moment. solver.cpp prints their growth over a solve (process-wide: concurrent solves too).
struct SbProofCounts {
  long long given = 0, refused = 0, given_sub = 0, refused_sub = 0;
};
inline SbProofCounts sb_proof_counts() {
  const SbProofTotals& t = sb_proof_totals();
  return {t.given.load(), t.refused.load(), t.given_sub.load(), t.refused_sub.load()};
}

int sb_proof_mode();  // MILP_SB_PROOF now (branch_and_bound.cpp)

// The counter of one search. Every call takes the lock: a measurement.
class SbProofObs {
 public:
  static constexpr int kOutcomes = 11;  // Search::kOutcomes
  enum Class : int { kInfeasible, kStopped, kBound, kExcluded, kClasses };
  struct Sum {
    long long made = 0, first = 0, own_rows = 0;  // children made; plunged into before their sibling
    long long probe_iters = 0;
    long long seen = 0, lp = 0, iters = 0, work = 0, ns = 0, conflicts = 0, pc_updates = 0;
    long long outcome[kOutcomes + 1] = {};  // the last: none
  };

  static Class class_of(const SbClosure& c) {
    if (!c.certain()) return kExcluded;
    return c.kind == SbClose::Infeasible ? kInfeasible : c.kind == SbClose::Stopped ? kStopped : kBound;
  }

  void made(long long id, const SbClosure& c, bool first) {
    std::lock_guard<std::mutex> lk(mu_);
    Sum& s = sum_[class_of(c)];
    ++s.made, s.first += first, s.own_rows += c.own_rows, s.probe_iters += c.iters;
    open_.emplace(id, c);
    ++sb_proof_totals().made;
  }
  // A selected column with both sides open, or one that was not probed.
  void plain() {
    std::lock_guard<std::mutex> lk(mu_);
    ++plain_;
  }
  bool find(long long id, SbClosure& c) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = open_.find(id);
    if (it == open_.end()) return false;
    c = it->second;
    return true;
  }
  // The child's node ended. False: its processing contradicts the closure, that is, it branched or ended in an
  // integral point although the cutoff is no higher than the probe's (only for a certain closure).
  bool ended(long long id, const SbClosure& c, const SbChildRun& r) {
    std::lock_guard<std::mutex> lk(mu_);
    open_.erase(id);
    Sum& s = sum_[class_of(c)];
    ++s.seen, s.lp += r.lp, s.iters += r.iters, s.work += r.work, s.ns += r.ns;
    s.conflicts += r.conflicts, s.pc_updates += r.pc_updates;
    ++s.outcome[r.outcome >= 0 && r.outcome < kOutcomes ? r.outcome : kOutcomes];
    const bool relaxed = r.cutoff > c.cutoff;
    relaxed_ += relaxed;
    SbProofTotals& all = sb_proof_totals();
    ++all.seen, all.lp += r.lp, all.relaxed += relaxed;
    if (!c.certain() || relaxed || (r.outcome != 7 && r.outcome != 8)) return true;
    ++against_, ++all.against;
    return false;
  }
  // One call of the conflict pool: conflicts that tightened or failed, those learned at a closed child among them,
  // and whether the node was closed by one (of a closed child).
  void pool_call(long long hits, long long hits_closed, bool pruned, bool pruned_closed) {
    if (hits == 0 && !pruned) return;
    std::lock_guard<std::mutex> lk(mu_);
    hits_ += hits, hits_closed_ += hits_closed, prunes_ += pruned, prunes_closed_ += pruned_closed;
  }
  // All nodes, for the shares.
  void node(long long iters, long long ns, long long conflicts, long long pc_updates) {
    std::lock_guard<std::mutex> lk(mu_);
    ++nodes_, all_iters_ += iters, all_ns_ += ns, all_conflicts_ += conflicts, all_pc_ += pc_updates;
  }

  Sum sum(Class k) const {
    std::lock_guard<std::mutex> lk(mu_);
    return sum_[k];
  }
  long long against() const {
    std::lock_guard<std::mutex> lk(mu_);
    return against_;
  }

  // The report's lines; node_work: the work of all nodes, lp_iters: the LP iterations of the search.
  std::string report(long long node_work, long long lp_iters) const {
    std::lock_guard<std::mutex> lk(mu_);
    static const char* const kName[kClasses] = {"infeasible", "stopped at cutoff", "bound above cutoff", "excluded"};
    std::string out;
    char b[640];
    Sum t;
    for (int k = 0; k < kClasses; ++k) {
      const Sum& s = sum_[k];
      const long long* o = s.outcome;
      std::snprintf(b, sizeof b,
                    "SBPROOF %s: made %lld (first %lld, own rows %lld, probe iters %lld), seen %lld: path %lld prop %lld "
                    "orbitope %lld lpinf %lld lpcut %lld cuts %lld late %lld integral %lld branched %lld dives %lld sb "
                    "%lld none %lld; lp %lld iters %lld work %lld conflicts %lld pc %lld\n",
                    kName[k], s.made, s.first, s.own_rows, s.probe_iters, s.seen, o[0], o[1], o[2], o[3], o[4], o[5], o[6],
                    o[7], o[8], o[9], o[10], o[11], s.lp, s.iters, s.work, s.conflicts, s.pc_updates);
      out += b;
      if (k == kExcluded) continue;
      t.made += s.made, t.seen += s.seen, t.lp += s.lp, t.iters += s.iters, t.work += s.work, t.ns += s.ns;
      t.conflicts += s.conflicts, t.pc_updates += s.pc_updates, t.probe_iters += s.probe_iters, t.first += s.first;
    }
    const auto pct = [](long long a, long long all) {
      return 100.0 * static_cast<double>(a) / static_cast<double>(std::max(1LL, all));
    };
    std::snprintf(b, sizeof b,
                  "SBPROOF certain: %lld of %lld nodes (%.2f%%), %lld with an LP; node iters %.2f%% of %lld, %.2f%% of the "
                  "search's %lld; node work %.2f%% of %lld; node time %.2f%%; conflicts learned %.2f%% of %lld, pc updates "
                  "%.2f%% of %lld\n",
                  t.seen, nodes_, pct(t.seen, nodes_), t.lp, pct(t.iters, all_iters_), all_iters_, pct(t.iters, lp_iters),
                  lp_iters, pct(t.work, node_work), node_work, pct(t.ns, all_ns_), pct(t.conflicts, all_conflicts_),
                  all_conflicts_, pct(t.pc_updates, all_pc_), all_pc_);
    out += b;
    std::snprintf(b, sizeof b,
                  "SBPROOF conflict pool: %lld hits, %lld (%.2f%%) by conflicts of closed children; %lld nodes closed, %lld "
                  "(%.2f%%) by them; branchings without a closed side %lld; left %zu; cutoff relaxed %lld; against %lld\n",
                  hits_, hits_closed_, pct(hits_closed_, hits_), prunes_, prunes_closed_, pct(prunes_closed_, prunes_),
                  plain_, open_.size(), relaxed_, against_);
    out += b;
    return out;
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<long long, SbClosure> open_;  // by the child's node id
  Sum sum_[kClasses];
  long long plain_ = 0, relaxed_ = 0, against_ = 0, nodes_ = 0, all_iters_ = 0, all_ns_ = 0, all_conflicts_ = 0, all_pc_ = 0;
  long long hits_ = 0, hits_closed_ = 0, prunes_ = 0, prunes_closed_ = 0;
};

}  // namespace milp
