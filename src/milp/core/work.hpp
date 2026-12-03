#pragma once
// Work count of a solve (SolveStats::work, SolverParams::work_limit): elementary operations estimated from
// quantities the code already counts, about 1 ns each (the simplex's DualSimplex::work() units, the
// separators' Separator::work(), entries touched by propagation and conflict analysis, cut pool scans,
// presolve passes, the feasibility-jump helper's effort (its local searches and conflict search) and sub-MIPs, as
// far as the deterministic search has synchronized with it).
//
// Each thread keeps a running count (now()); counted code adds to it (add()). The work of a region is the
// difference of the counts at its ends on one thread. Work a thread hands to other threads is collected:
// each helper (or task) moves what it did into a counter of its own (Collect), and the thread that waits
// for it adds that counter to its count (add) at a point where the search's result does not depend on the
// scheduling: the deterministic search's round barriers and job entries, the join of a pool. In
// deterministic mode the count of a solve is then a function of the computation only. Work on threads whose
// count nobody collects is not counted (the feasibility-jump thread's steps after the last point where the search
// synchronized with it: BranchAndBound's fj_sync).

namespace milp::work {

namespace detail {
inline thread_local long long count = 0;
}

inline void add(long long w) { detail::count += w; }
inline long long now() { return detail::count; }

// Moves the work done on this thread during the object's lifetime into *dst (added there, taken off this
// thread's count): a task that may run on any thread, its work added by whoever collects dst.
class Collect {
 public:
  explicit Collect(long long* dst) : dst_(dst), start_(now()) {}
  ~Collect() {
    const long long d = now() - start_;
    detail::count -= d;
    *dst_ += d;
  }
  Collect(const Collect&) = delete;
  Collect& operator=(const Collect&) = delete;

 private:
  long long* dst_;
  long long start_;
};

}  // namespace milp::work
