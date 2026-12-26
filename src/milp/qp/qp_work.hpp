#pragma once
// MILP_QP_WORK (off): the QP and conic kernels count work and stop at the thread's work stop (core/work.hpp).

#include "milp/core/once_switch.hpp"
#include "milp/core/work.hpp"

namespace milp {

inline bool qp_work_on() { return once_switch_on(OnceSwitch::QpWork); }
inline void add_qp_work(long long units) {
  if (qp_work_on()) work::add(units);
}
// The thread's work stop is reached, and the switch lets the quadratic code see it.
inline bool qp_work_stopped() { return qp_work_on() && work::stop_reached(); }

// The work count at which a search inside a quadratic route stops: `at` (a stop of its own; -1: none), or the thread's
// work stop where that comes earlier, so that the search and its LPs agree on it.
inline long long qp_search_stop(long long at) {
  const long long left = qp_work_on() ? work::stop_left() : -1;
  if (left < 0) return at;
  const long long stop = work::now() + left;
  return at >= 0 && at < stop ? at : stop;
}

// The repair of a found point (onto the quadratic rows, in the user's units, in the problem before presolve) may do this
// much past the work stop, which may be what ended the search: about the second that it gets past the time limit.
inline constexpr long long kQpRepairWork = 1'000'000'000;
struct QpRepairGrace : work::StopGrace {
  QpRepairGrace() : work::StopGrace(qp_work_on() ? kQpRepairWork : 0) {}
};

// Units (about 1 ns) of one product added in double-double arithmetic with the size of its term.
inline constexpr long long kDdWork = 8;
// Units of the active-set method (measured, n = 10 to 250): its dense operations run 6 to a unit, and a solve has its
// lists and its answer's checks to pay for (most of a child's solve that takes no step).
inline constexpr long long kActiveSetFlopsPerWork = 6, kActiveSetStartWork = 1500;
// Units per row and column of the active-set method's passes over them at its start and at each of its steps (the most
// violated constraint, the step's two ratio tests, the new point's activities).
inline constexpr long long kActiveSetPassWork = 10;

}  // namespace milp
