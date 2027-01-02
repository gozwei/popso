#pragma once
// Debug trace of the LP engine's arithmetic (MILP_DEBUG_LP_TRACE=<file>[:level]; unset: off, the default).
//
// One line per event with 64-bit hashes of the bits involved, so that two builds can be compared event by event
// (tools/lp_identity.py names the first event that differs). Development only: the solver computes the same
// values with the trace on or off; off, it costs one predictable branch per event site, outside the inner loops.
//
// Levels (`file:level`, default 2):
//   1  solves (input and result; a time limit by the work limit or a checkpoint, both deterministic, is named
//      "lim=work" or "lim=chk" on the end line, the clock's is not), simplex iterations (entering, leaving,
//      steps, bound flips), refactorizations (why) and factorizations (pivot order, L, U and the dense
//      block), LU updates (Forrest-Tomlin or product form, and why), the full state (x, d, DSE weights, basis,
//      statuses, working costs) every 100th iteration;
//   2  also every pivot row (path, listed indices and values), ftran and btran (path, result), and the state
//      every 20th iteration;
//   3  also the state every iteration.
// A line "mark <what> ..." names a way of computing that leaves the events as they were (tools/lp_identity.py
// counts it as a path and leaves it out of the comparison): "mark bu k=<k>" (level 2), k unit vectors' btrans
// solved together (the new rows' DSE weights, LuFactor::btran_unit_weights), their k "bt" lines following as the
// single btrans write them; "mark rc" (level 1), DualSimplex::range_repair's check of an optimal solve against its
// safe bound (a btran of the row duals and the Lagrangian, read only: its lines are muted, see Mute); "mark tb"
// (level 1), the next pivot of the optimal range repair's clean-up is on an entry at or below the ratio test's floor
// that MILP_REPAIR_TINY_BLOCK let block (the pivot itself is an event as any other); "mark rs" (level 1), that clean-up
// ends here because such pivots kept giving singular bases (MILP_RANGE_REPAIR_STOP); "mark tp" (level 1), the next
// dual pivot is on an entry under the dual ratio test's floor that MILP_FARKAS_STRICT let in (likewise); "mark fr"
// (level 1), a Farkas ray that the check refused is evaluated once more error-free (MILP_FARKAS_RECHECK; read only);
// "mark so" (level 1), safe_objective evaluates its safe bound error-free for MILP_SAFE_OFFSET_TOL (read only);
// "mark rg" (level 1), columns' ratio steps measured for the range repair (MILP_LP_RATIO_RANGE, on by default since T-0550; the
// logicals' too at =2, the default since T-0586; their ftrans are muted); "mark rd" (level 1), the optimal range repair's clean-up goes on after its steps were measured
// again on its optimal basis (MILP_LP_RATIO_RANGE, T-0503; the pivots that follow are events as any other); "mark or"
// (level 1), an optimal solve's open columns are tested as rays (MILP_LP_OPEN_RAY, T-0588, on since T-0599; their
// ftrans are muted and leave the solver's state as it was); "mark nf" (level 1), the noise of the basis's reduced costs
// is measured for the range repair (MILP_LP_DUAL_FLOOR_REL, T-0697, on since T-0723; read only, its btrans are muted);
// "mark rv" (level 1), an Unbounded claim is judged on the model's data (MILP_LP_RAY_VERIFY, T-0681; its ftrans are muted);
// "mark ru" (level 1), the claim was refused and the LP is solved again without its row scaling (the solve that
// follows is events as any other); "mark cs" (level 1), the solve that begins is of an LP with scaled columns
// (MILP_LP_COL_SCALE, on since T-0771; the solve's line hashes the scales too); "mark cb" (level 1), that solve began
// by putting back the scales that a refused ray took off, and "mark ca" (level 1) by changing the columns' scales since rows
// came or went, or after such a ray (T-0790); "mark nd" (level 1), an optimal range repair
// begins with a column at its nominal ratio step (MILP_LP_RATIO_DEGEN, T-0699, =2 since T-0723; the pivots that
// follow are events as any other); "mark nu" (level 1), with that switch an optimal range repair ended at a basis with an
// open column that nothing blocks: accepted only with its ray proven (T-0781; its ftrans are muted as "mark or"'s);
// "mark ss" (level 1), a ratio step measured on a scaled column differs from the one on the column as it is
// (MILP_LP_STEP_FTRAN_SCALE, T-0752, on since T-0723; its ftrans are muted as "mark rg"'s); "mark ry" (level 1), the
// basis direction of a row is tested as a ray (MILP_LP_RAY_CONE, T-0795, on since T-0837: the LP over the recession
// cone; its ftrans are muted as "mark rv"'s); "mark ol" (level 1), the basis directions of an optimal solve's rows are
// measured, and tested as rays where they improve enough (MILP_LP_OPEN_RAY=2, T-0844, on since T-0879; their ftrans
// are muted as "mark or"'s); "mark rn" (level 1), the basic values of an optimal solve get a refinement step after
// the first (MILP_LP_REFINE_STEPS, T-0846, on since T-0938; the step, "rf", is an event as any other); "mark ro"
// (level 1), those steps did not settle, and the solve fails; "mark yb" (level 1), the recession cone tries a basis of
// its own rows with tight lifted rows given back to them, in an LP of its own (MILP_LP_CONE_SWAP, T-0877, off; that
// LP's lines, its "mark ry" too, are muted); "mark li" (level 1), the factorization that ends here searched a long
// kernel row by an index (MILP_RANGE_REPAIR_STOP, T-1200, on since T-1210; its pivots are those without it);
// "mark dr" (level 1), the reduced costs were recomputed over the rows with a nonzero dual (MILP_LP_DUALS_BY_ROW,
// T-1382, on since T-1422; the same values).
// Lines of a thread other than the first one that writes are tagged "T<k> " (runs meant for comparison use one
// thread). The trace is buffered per thread and written at the end of every LP solve, when a buffer passes 1 MB
// and when a thread ends.

#include <bit>
#include <cstdint>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"

namespace milp::lptrace {

extern const int g_level;  // 0: off
inline bool on(int level = 1) { return g_level >= level; }

// Every n-th iteration's full state (by the trace level).
int state_every();

// splitmix64's finalizer (a bijection of 64-bit words).
inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Ordered hash of a sequence of words (each step a bijection: a sequence that differs in one word hashes
// differently).
struct Seq {
  uint64_t h = 0xcbf29ce484222325ULL;
  void add(uint64_t w) { h = mix64(h ^ w) + 0x9e3779b97f4a7c15ULL; }
  void add(double v) { add(std::bit_cast<uint64_t>(v)); }
  void add_index(int64_t i) { add(static_cast<uint64_t>(i)); }
  template <class T>
  void add_ints(const T* p, size_t n) {
    for (size_t k = 0; k < n; ++k) add(static_cast<uint64_t>(static_cast<int64_t>(p[k])));
  }
  void add_doubles(const double* p, size_t n) {
    for (size_t k = 0; k < n; ++k) add(p[k]);
  }
};

// Order-free hash of a set of (index, value bits): a sum over the entries, each term a bijection of the value
// for a given index (one entry that differs changes the sum).
inline uint64_t entry(int64_t i, double v) {
  return mix64(mix64(static_cast<uint64_t>(i) + 0x632be59bd9b4e019ULL) ^ std::bit_cast<uint64_t>(v));
}

// Entries of an LU solve's result as its readers see them: |v_i| > 1e-14 (smaller values are read as +0, as the
// solves leave them), whatever the state of the index list. count receives their number.
uint64_t hvec(const HVector& v, Index* count);
// All nonzero entries of a dense vector (exact: no drop).
uint64_t dvec(const double* v, Index n, Index* count);

// Appends one line (printf format, without the newline) to the trace.
void line(const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
// Writes this thread's buffered lines.
void flush();

// While a Mute lives, line() writes nothing on this thread: for a computation that leaves the solver's state as it
// was and names itself with a "mark" line instead (written outside the Mute).
extern thread_local int t_mute;
struct Mute {
  Mute() { ++t_mute; }
  ~Mute() { --t_mute; }
  Mute(const Mute&) = delete;
  Mute& operator=(const Mute&) = delete;
};

// The path an LU solve took (bits below), set by lu.cpp while on(2) and reported with the solve's event.
extern thread_local unsigned t_path;
enum : unsigned {
  kHyper = 1,       // hyper-sparse solve attempted (else the dense loops)
  kFail1 = 2,       // ftran: the L search, btran: the U^T search passed the limit (dense loops from there)
  kFail2 = 4,       // ftran: the U search, btran: the L^T search passed the limit
  kUCol = 8,        // dense U loop of the ftran: the plain column loop
  kUCount = 16,     // ... the column loop counting sink entries (the last solve of its kind fell short)
  kUSweep = 32,     // ... the sink rows, swept
  kUCopy = 64       // ... the column copy of the sink entries (fell short of the sweep)
};
// "h" or "d", then ".f1" / ".f2" / ".uc" / ".un" / ".us" / ".up" for the bits set (a buffer of the thread's).
const char* path_name(unsigned bits);

}  // namespace milp::lptrace
