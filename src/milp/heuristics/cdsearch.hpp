#pragma once
// Conflict search: a depth-first search over the integer variables without the LP that learns from its dead
// ends, for models where no other heuristic finds a point (pure feasibility structure: peg-solitaire-a3).
//
// Each decision fixes one bound of an integer variable and is propagated over the rows (DomainPropagator) and the
// learned clauses (ConflictPool, watched literals). When propagation fails, the failure is analysed on the bound
// trail (analyze_propagation_conflict: the first unique implication point of the last decision level), the clause
// is stored, and the search jumps back to the level where the clause implies a bound. Variables are picked by
// activity (bumped when they occur in a learned clause, decayed otherwise) and take the value they had last
// (phase saving); the search restarts on a Luby sequence, keeping clauses, activities and phases.
//
// Scope: linear models whose columns are all integer with finite bounds. Learned clauses are used only inside the
// search; a point is returned only after MipProblem::max_violation accepts it. Deterministic for a given seed and
// work budget.

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct CdsLimits {
  long long effort = 1000000000;  // work units (nonzeros and literals touched)
  double time_limit = kInf;       // seconds (safety cap; makes the result timing dependent if it binds)
  unsigned seed = 0;
  const std::atomic<bool>* stop = nullptr;
  const std::atomic<bool>* also_stop = nullptr;  // a second such flag
  std::atomic<long long>* progress = nullptr;  // the effort so far, while it runs (never above the final count)
  const std::vector<double>* hint = nullptr;  // initial values (e.g. the closest point of a local search)
  size_t max_clauses = 50000;                 // learned clauses kept (the least recently used go first)
  Index max_lits = 2000;                      // longer analysed clauses are replaced by the decision clause
  int restart_unit = 100;                     // conflicts per Luby unit
  Index long_lits = 50000;                    // longer clauses up to this length still direct the jump back
  bool minimize = false;                      // clause minimization (also MILP_CDS_MIN=1)
  bool check = false;                         // tests: verify the bounds after every backtrack to the root
};

struct CdsStats {
  long long effort = 0, decisions = 0, conflicts = 0, restarts = 0, learned = 0, lits = 0, units = 0;
  long long decision_clauses = 0;  // conflicts without an analysed clause (the decisions are the clause)
  long long not_asserting = 0;     // clauses with several literals at their highest level
  long long long_clauses = 0;      // clauses too long to keep, used for the jump back only
  long long dropped = 0;           // literals removed by clause minimization
  int max_level = 0;
  bool applicable = false;  // the model is in scope
  bool infeasible = false;  // the search found that no point exists (a proof only from CdsProver: exact arithmetic)
  bool check_failed = false;
};

// Returns true with a feasible point in `sol` (max violation <= 1e-6), false if none was found within the limits
// or the model is out of scope.
bool conflict_search(const MipProblem& p, const CdsLimits& limits, std::vector<double>& sol, CdsStats* stats = nullptr);

// The conflict search as a prover (MILP_CDS_PROVE): run in pieces on the model and the row "objective better than the
// best solution", it says that no such point exists (State::Empty). That is a proof because it runs only where its
// arithmetic is exact: every column an integer with integral bounds within 1e9, every row and the objective integral,
// and no row's sum of |a_j| (max |x_j| + 1) and its side above 2^52. All activities, their differences and the products
// in them are then integers that doubles hold, so rows fail and imply bounds without a tolerance; the clauses' analysis
// relaxes bounds only by less than the margin (at least 1) it has.
//
// Rows that presolve divided hold rounding (1/3 and 1.0000000000000002 in one row), others decimals. The prover works
// on an integral RELAXATION of them: each row multiplied, its coefficients rounded to integers, its sides moved outward
// by all that this can change over the columns' bounds and by the tolerance the search takes points with (Multiple in
// cdsearch.cpp has the argument and its rounding). Every integral point that the search could take keeps that row, so
// what has no point there has none. What the relaxation adds is no harm: a point of it that the model refuses is no
// proof. A row without a multiple that keeps the move within 0.01 of a unit refuses the model.
//
// The objective: where every cost is an integral multiple of one step (the costs' greatest common divisor, exact), a
// better point is better by a step, and the row says "at least one step less than the best solution". Else (0.1 and 0.3
// as doubles) it is relaxed as a row, and says "at most what the search itself would not prune" (cut()): the proof
// then claims what an exhausted tree claims, no more.
class CdsProver {
 public:
  // Open: neither yet (advance() goes on). Point: a point better than below() was found (point()); tighten() comes
  // next. Empty: no point better than below() exists. GaveUp: it cannot say, and will not.
  enum class State { Open, Point, Empty, GaveUp };

  // Null where the arithmetic would not be exact (*why says what). limits: seed and clause limits.
  static std::unique_ptr<CdsProver> make(const MipProblem& p, const CdsLimits& limits, std::string* why = nullptr);
  ~CdsProver();
  CdsProver(const CdsProver&) = delete;
  CdsProver& operator=(const CdsProver&) = delete;

  // What was relaxed: rows, the largest multiple; the largest move of a side, in the new row's units and in the row's
  // own; the same of the objective (0: its step is exact).
  struct Relaxed {
    Index rows = 0;
    double multiple = 1.0, move = 0.0, own_move = 0.0, cost_move = 0.0;
  };
  const Relaxed& relaxed() const;
  double step() const { return step_; }
  double units(const std::vector<double>& x) const;  // the objective of x, its integers rounded, in steps
  double below() const;  // the points looked for have less than this many units (kInf: any point)
  // Only points better than the solution `best` from here on. threshold: the value of c^T x (without the constant) from
  // which on the search prunes; what the row leaves out has at least that value (or, with an exact step, best's).
  void cut(const std::vector<double>& best, double threshold);
  // Only points of less than k units (nothing if below() is that low already). Keeps what was learned.
  void tighten(double k);
  // Goes on for about `effort` work units more, or until *stop or *also_stop. *progress: stats().effort so far, for
  // other threads.
  State advance(long long effort, const std::atomic<bool>* stop = nullptr, std::atomic<long long>* progress = nullptr,
                const std::atomic<bool>* also_stop = nullptr);
  State state() const { return state_; }
  const std::vector<double>& point() const;
  const CdsStats& stats() const;

 private:
  struct Impl;
  explicit CdsProver(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  double step_ = 1.0;
  State state_ = State::Open;
};

}  // namespace milp
