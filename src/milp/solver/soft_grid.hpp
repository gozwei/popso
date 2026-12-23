#pragma once
// MILP_SOFT_GRID (T-0734; 2 by default since T-0802, 0: off; read once per solve): the optimal values that a model of
// binary decisions with independent continuous penalties can have, against the last open part of the gap.
//
// The model, as read (before presolve): minimize sum_i y_i, no constant, over binary columns x without cost and 1 to 64
// continuous columns y_i >= 0 without an upper bound, cost 1, whose only entry is -1 in a row a_i x - y_i <= b_i of its
// own. The other rows hold binaries only. For a fixed x the least cost is f(x) = sum_i max(0, a_i x - b_i), whatever the
// other rows say. With a_ij and b_i replaced by the nearest multiples of 1/100 (for the proof only) the same expression is
// k/100 for an integer k, and as max(0, .) is 1-Lipschitz and 0 <= x <= 1, the two differ by at most D, the sum of all
// the replacements' distances. So the optimal value z of the model lies in the union over the integers k of
// [k/100 - E, k/100 + E]. It is only the optimal value: an LP, or a feasible point with a slack above its least value,
// can lie anywhere.
//
// E (SoftGridCertificate::allowance), an upper bound on D + m d: m penalties, and d = 1e-6 (or the feasibility tolerance
// where that is larger). A point that the solver takes may miss each row and bound by d, so its y_i can be d below the
// least value: max(0, t) - d at the least, d once per penalty and not twice, as y_i >= max(-d, t - d). With m d in E the
// interval also holds the least value over such points, and the bound below stays at or under every answer the solver
// may return. The binaries' tolerance is not in E (|a| summed over the penalty rows times 1e-6 can be more than the
// grid itself): the binaries of the point used are rounded and the rounded point has to hold (soft_grid_point).
//
// The bound: for a lower bound L on the whole problem, k0 = ceil(100 (L - T - E)) and L2 = k0/100 - E. The optimal value
// z >= L - T lies in an interval k with k/100 + E >= L - T, hence k >= k0 and z >= L2. T (the trust) is what L itself may
// be wrong by: a node closes on an LP objective that its duals prove within 1e-6 relative (DualSimplex::safe_objective),
// and so do the fixings and proofs made against the incumbent. It decides only which interval L has passed; it is no
// part of L2. The errors do not add up over the search: every reduction keeps each point better than the least cutoff by
// more than T, so the next one starts from a problem that still has it. kTrust is ten times the LP's.
//
// Where it acts: at the checks that end a whole search (Search::soft_grid_closes) and nowhere else: no node, cut, row,
// probe, pruning threshold or tolerance changes.
//   0: nothing, not even the look at the model.
//   1: the certificate, the bound and the first check that it would have ended the search are logged; the search and the
//      answer are those of 0 (Work: the scan's entries on top).
//   2: the search ends there, OPTIMAL with the bound L2. The point is checked again after postsolve and polish
//      (solver.cpp); an answer that does not hold to it is NUMERIC with the bound L.
//
// Scope: the caller's own linear solve with one objective, its restarts, its symmetry-breaking rows and its re-solves
// without presolve (the same problem each). Sub-MIPs start from fresh search options and have none.

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

// The switch: 0, 1 or 2 (unset or empty: 2, the default since T-0802; larger values as 2).
int soft_grid_mode();
// MILP_DEBUG_SOFT_GRID, for the control of the exact tests only (tests/test_soft_grid.cpp, tools/adversary.sh soft):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the bound on a grid of 1/10 in
// place of 1/100; 2: further rows on a penalty column are not looked at; 3: the data's distances from the grid are left
// out of E; 4: T = 0 and L raised by 1/100.
int soft_grid_break();
// MILP_DEBUG_SOFT_GRID_OFTEN=1, for the same tests: a search on one thread looks after every node, not every 16, as the
// trees of models small enough for an exact enumeration need it.
bool soft_grid_often();

class SoftGridCertificate {
 public:
  static constexpr int kGrid = 100;
  static constexpr Index kMaxPenalties = 64;
  static constexpr Index kMaxEntries = 10000;  // binaries' entries in the penalty rows
  static constexpr double kMaxMagnitude = 1e6;  // of a_ij and b_i
  static constexpr double kMinMagnitude = 1e-30;  // of those that are not 0
  static constexpr double kMaxAllowance = 0.005;  // E at or above it: the intervals meet
  static constexpr double kTrust = 1e-5;

  // The certificate of the model, or null with the reason. Columns first, without memory of its own; then the entries
  // once. *scanned: the columns, rows and entries looked at.
  static std::shared_ptr<const SoftGridCertificate> recognize(const Model& model, double feas_tol, const char** reason,
                                                              long long* scanned, int broken = 0);

  Index penalties() const { return penalties_; }
  Index entries() const { return entries_; }
  double allowance() const { return allowance_; }  // E
  double deviation() const { return deviation_; }  // D, rounded up

  // L2 for the lower bound L and the trust T. value: kInf only where ok is false.
  struct Raise {
    bool ok = false;
    double k0 = 0.0;
    double value = -kInf;
  };
  Raise raise(double lower, double trust) const;
  // T at the search's values: scale is the largest of the magnitudes the bound and the cutoff have in the search.
  static double trust(double scale);

 private:
  Index penalties_ = 0, entries_ = 0;
  double allowance_ = kInf, deviation_ = kInf;
  int grid_ = kGrid;
  bool no_trust_ = false;
};

// The point behind a closure, in the columns of the model as read: the binaries at the nearest integers (each within
// 1e-6 of it), every row and bound of the rounded point held within 1e-6 (error-free sums), and its objective.
struct SoftGridPoint {
  bool ok = false;
  const char* reason = "";
  double objective = kInf;
};
SoftGridPoint soft_grid_point(const Model& model, const std::vector<double>& x);

// The requested gap between an objective and a lower bound not above it, the difference rounded up.
bool soft_grid_gap_closed(double objective, double lower, double abs_gap, double rel_gap);

// One solve's certificate with its counts, shared by the searches of the solve (several threads, racing searches) and by
// nothing else. The certificate and the model do not change; the counts do.
struct SoftGridUse {
  std::shared_ptr<const SoftGridCertificate> cert;
  int mode = 0;
  bool often = false;
  // Calls at a whole search's checks with an incumbent and a gap still open, and how they ended (one each).
  std::atomic<long long> calls{0};
  std::atomic<long long> no_bound{0};      // no bound on the whole problem, or one that depends on something undecided
  std::atomic<long long> below{0};         // L2 not above L, or the gap to the incumbent open with it
  std::atomic<long long> contradicts{0};   // L2 above the incumbent
  std::atomic<long long> point_refused{0};  // soft_grid_point refused the incumbent
  std::atomic<long long> closes{0};        // the gap is closed with it (mode 1: the search goes on)
  std::atomic<long long> points{0};        // incumbents handed to soft_grid_point
  std::atomic<long long> ns{0};            // time in the calls
  std::mutex mu;                           // the first closure
  bool first = false;
  long long first_nodes = 0;
  double first_lower = 0.0, first_value = 0.0, first_k0 = 0.0, first_objective = 0.0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off). models: the solves that looked;
// certified: those with a certificate; calls and closes as in SoftGridUse, added when a solve ends; answers: OPTIMAL
// answers returned on the certificate; refused: those that the last check made NUMERIC.
struct SoftGridCounts {
  long long models = 0, certified = 0, calls = 0, closes = 0, answers = 0, refused = 0;
};
SoftGridCounts soft_grid_counts();
void soft_grid_count(const SoftGridCounts& more);

// What a search gets (SearchOptions::soft_grid): the solve's use and the map from the search's columns to the verdict on
// the model's point (solver.cpp puts each presolve's postsolve in front of it).
struct SoftGridHook {
  std::shared_ptr<SoftGridUse> use;
  std::function<SoftGridPoint(const std::vector<double>& x)> check;
  explicit operator bool() const { return use != nullptr; }
};

}  // namespace milp
