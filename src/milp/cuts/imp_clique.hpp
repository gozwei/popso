#pragma once
// Implied bounds of mutually exclusive binary choices, combined (MILP_IMP_CLIQUE, T-1075; off by default).
//
// The implied bound separator (implied.cpp) looks at one binary at a time. Let l_1, ..., l_k be literals (y or 1 - y of
// binaries y) of one packing row sum_i l_i <= 1, U a bound of the column x, and let each l_i = 1 imply x <= u_i, with
// the reduction d_i = U - u_i > 0. Then
//   x + sum_i d_i l_i <= U
// is valid: with no literal at 1 it is x's bound, with exactly one it is that literal's implied bound, and two cannot be
// 1. At a fractional point the reductions add up where each single one leaves x's value alone: y + z <= 1,
// 0 <= x <= 10, x + 6 y <= 10 and x + 4 z <= 10 hold at (7, .5, .5), and x + 6 y + 4 z <= 10 does not. Lower bounds
// likewise, as upper bounds of -x.
//
// Packing rows are model rows read as they are: 2 to 64 distinct binaries with coefficients of exactly 1 or -1, whose
// side is exactly 1 once every -y is written as (1 - y) - 1. No packing is put together from pairs. The implied bounds
// are those of single model rows on columns that are no binaries; a cut's ones are computed again from their rows,
// rounded outward, before the cut is made.

#include <cstddef>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

// MILP_IMP_CLIQUE (read once per process; 0 by default): 1 makes these cuts, in the root cut loop of the main search's
// first root (no restart, no sub-MIP, no later stage), in rounds 2 to 4 when the implied bound separator's cuts of the
// first completed round were violated and the round calls it anyway. set_imp_clique(mode): a test's override, 0 or 1,
// -1 the environment.
bool imp_clique_enabled();
void set_imp_clique(int mode);

constexpr Index kImpCliqueRowLen = 64;                       // the longest packing row taken
constexpr long long kImpCliqueVisits = 300000;               // (implied bound, packing row) pairs looked at per call
constexpr std::size_t kImpCliqueScratch = std::size_t{16} << 20;  // bytes of the index and of those pairs together
constexpr int kImpCliqueCuts = 32;                           // cuts per call
constexpr int kImpCliqueTries = 128;                         // combinations computed again per call
constexpr int kImpCliqueFirstRound = 2, kImpCliqueLastRound = 4;
constexpr const char* kImpCliqueOrigin = "impclique";        // Cut::origin (compare as strings)

// The tests' controls, each leaving out one step of the proof: Exclusive takes any row over binaries with coefficients of
// 1 or -1 for a packing row, whatever its side; Complement writes y for a literal 1 - y; Endpoint takes twice the
// reduction. set_imp_clique_break(None) is the separator.
enum class ImpCliqueBreak : int { None = 0, Exclusive = 1, Complement = 2, Endpoint = 3 };
void set_imp_clique_break(ImpCliqueBreak b);
// For the tests: the k-th look at the interrupt flags sees an interrupt (0: off). It looks every 1024 implied bounds
// and packing rows while it builds its index, before every combination it computes again, and before it hands its cuts
// over.
void set_imp_clique_interrupt(long long k);

// Statistics of the whole process. solve() prints what one solve added, while the switch is on.
struct ImpCliqueCounts {
  long long loops = 0;       // cut loops where the first completed round switched it on
  long long calls = 0;       // calls of the separator with it
  long long packings = 0;    // packing row sides (per loop, as the next three)
  long long implied = 0;     // implied bounds on columns that are no binaries, from a model row
  long long visits = 0;      // pairs of such a bound's literal and a packing row with it
  long long groups = 0;      // (column's side, packing row) with implied bounds of two literals or more
  long long violated = 0;    // groups whose combination the LP point violates (per call, as the next ones)
  long long beyond = 0;      // of them, those where every single literal's reduction fits the LP point
  long long refused = 0;     // violated ones without a cut: fewer than two bounds that hold computed again, or a bad scale
  long long weak = 0;        // violated ones without a cut: not violated computed again
  long long made = 0;        // cuts given to the pool
  long long budget = 0;      // times the visits, the memory or the tries ran out
  long long stopped = 0;     // calls dropped for an interrupt
  long long work = 0;
  // At the pool, after its cleaning.
  long long admitted = 0;    // cuts the pool took
  long long repeats = 0;     // of them, those that say no more than another cut there (they leave the pool)
  long long selected = 0;    // cuts added to the LP
  long long displaced = 0;   // other cuts that the selection takes without them, and does not with them
  long long binding = 0;     // after the round's re-solve
  long long in_final_lp = 0, final_binding = 0;  // in the LP the loop returns, and binding there
};
ImpCliqueCounts imp_clique_counts();
void add_imp_clique_counts(const ImpCliqueCounts& c);

bool is_imp_clique(const Cut& c);
// The cuts of `pool` that this round's separation made (Cut::pool_id < 0) with this origin and that say no more than
// another cut there: the same columns, coefficients equal up to a factor (1e-9 relative) and a side no weaker. Of two
// equal ones of this origin the first is not marked. One flag per cut; the entries looked at are added to *work.
std::vector<char> imp_clique_repeats(const std::vector<Cut>& pool, long long* work);

// The combinations of one cut loop: begin() reads the packing rows, offer() takes the implied bounds one by one, close()
// groups them. The groups depend on the model alone; separate() looks which of them the LP point violates, those
// violated most first (ties: by column, then packing row), and appends their cuts.
class ImpCliqueCombiner {
 public:
  bool ready() const { return ready_; }
  void begin(const SepaContext& ctx);
  // Model row side `side` (2 i: row i's upper side, 2 i + 1: its lower side) gives x <= v0 + (v1 - v0) y (upper) or
  // x >= v0 + (v1 - v0) y for the binary y.
  void offer(const MipProblem& p, Index x, Index y, double v0, double v1, bool upper, Index side);
  void close();
  void separate(const SepaContext& ctx, std::vector<Cut>& out);
  long long work() const { return work_; }  // since the last begin_call()
  void begin_call() { work_ = 0; }

  // The bound that row side `side` implies for sense * x (sense 1: x <= *end, -1: -x <= *end) when the literal `lit`
  // (2 j: x_j = 1, 2 j + 1: x_j = 0) is 1, computed from the row and rounded up. *carry: what the bound may be missed by
  // at a point that misses the row by kCutRowTol (0 for an exact row). False where the row gives none, or none that
  // is certain enough: a rounding error above 1e-6 or a carry above 1e-3 in x's units.
  static bool implied_end(const MipProblem& p, const DualSimplex& lp, Index side, Index x, int sense, Index lit, double* end,
                          double* carry, long long* work);

 private:
  struct Evidence {
    Index target;   // 2 x: x's upper bound, 2 x + 1: its lower bound (as the upper bound of -x)
    Index packing;
    Index lit;
    Index side;     // the row side that implies it
    double end;     // the bound for x or -x
  };
  struct Group {
    std::size_t first, count;  // in evidence_
  };
  bool look();  // at the interrupt flags
  bool make(const SepaContext& ctx, const Group& g, Cut& c);

  bool ready_ = false, stopped_ = false, full_ = false;
  std::vector<Index> lit_start_, lit_packing_;  // the packing rows of each literal
  std::vector<Evidence> evidence_;
  std::vector<Group> groups_;
  std::size_t index_bytes_ = 0;
  long long offered_ = 0, work_ = 0;
  ImpCliqueCounts n_;
};

}  // namespace milp
