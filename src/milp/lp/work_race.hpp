#pragma once
// The dual simplex and the barrier (interior point, crossover, simplex clean-up) race on one LP, and the winner is
// decided by Work (core/work.hpp), not by the clock: the deterministic counterpart of the root race of the default mode
// (Search::concurrent_root). Everything the caller sees is a function of the LP, the options and the work stop: the
// winner, its basis and status, the Work, the iterations. It does not depend on the clock, on how the two threads are
// scheduled or on the memory in use, unless the time limit or an interrupt ends the race.
//
// The rules:
//  - Each method runs on a thread of its own and counts its own Work. The barrier starts when the dual simplex has done
//    `delay` units (at its first iteration at or past them), and the simplex's Work at that point is part of the
//    barrier's elapsed Work.
//  - The method whose elapsed Work at its end is smaller wins, ties go to the dual simplex. The barrier takes part only
//    with an optimal basis (it proves neither infeasibility nor unboundedness); a method that ends without a result
//    drops out, and the other goes on to its end.
//  - A method is stopped only at a poll where its own elapsed Work has passed the other's at its end. By then it has
//    lost, however fast its thread was, so the outcome is that of both methods run in turn in slices of Work, and
//    neither has to wait for the other in between, but at the caller's syncs.
//  - The caller's syncs (points of other threads' work, at fixed iterations of the dual simplex) take place exactly
//    where the simplex's elapsed Work has not passed the barrier's end. To know that, the simplex waits there until the
//    barrier has ended or has come to the same elapsed Work. A sync that stops the simplex ends the race at that Work.
//  - The calling thread's work stop (work::StopScope) counts the syncs' Work too, so it comes at less elapsed Work with
//    every sync. The simplex polls it on that thread. Once the simplex has ended without a result there are no more syncs,
//    and the Work left then ends the race for the barrier: from there on it has lost, as to a simplex that ended there
//    (where the stop ended the simplex: at the simplex's own Work). A barrier that ended at less wins as ever.
//  - Where the loser really stops depends on the clock. What is said of it (simplex_work, simplex_iterations,
//    barrier_work) is therefore read from its record: its state at the first poll of a slice (`slice` units) where it
//    had passed the winner's end. It never stops before that poll.
//  - The calling thread's Work count advances by the winner's elapsed Work, whatever the loser did.
//
// Counts that the simplex keeps for the whole process (DualSimplex::check_counts and other statistics of the log) also
// see what the loser did until it stopped; nothing the solver decides depends on them.

#include <functional>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/lp/crossover.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

struct WorkRaceOptions {
  LpOptions simplex;       // the dual simplex's solve; `checkpoint` is the race's own (see sync)
  BarrierOptions barrier;  // threads, factor budget, time limit; `stop`, `go_on` and `count_work` are the race's own
  bool run_barrier = true;  // false: the dual simplex alone (the caller's memory rule)
  long long delay = 0;
  long long slice = 100000000;
  // The dual simplex's checkpoint every sync_every iterations, up to the end of the race. False stops the simplex and
  // with it the race. The work it adds to this thread's count (the feasibility-jump helper's) stays there but is not
  // part of the race.
  std::function<bool(long long)> sync;
  long long sync_every = 0;
  // Before the dual simplex starts, on its thread, its Work counts as the simplex's (a starting basis). Its second
  // argument is `sync` as the race calls it, to be passed on to long solves in it (null without sync).
  std::function<void(DualSimplex&, const std::function<bool(long long)>&)> prepare;
  // Tests: called at every poll of a method (true: the barrier's), to delay its thread.
  std::function<void(bool)> debug_poll;
};

enum class RaceWinner { None, Simplex, Barrier };

struct WorkRaceResult {
  RaceWinner winner = RaceWinner::None;  // None: neither ended with a result (a limit, an interrupt, a sync's stop)
  bool sync_stopped = false;             // None: `sync` stopped the simplex, and nothing had ended before that
  LpStatus status = LpStatus::NumericalError;  // of the LP returned (None: the dual simplex's)
  // Elapsed: the winner's; None: the simplex's at the sync that stopped it, else the larger one, up to the work stop.
  long long work = 0;
  // The winner's at its end. The loser's at its first recorded poll past the winner's end (None: the barrier's past the
  // work stop), or at its own end where that came first (barrier_ended: the barrier gave up before the simplex's end).
  // From the start of the race.
  long long simplex_work = 0, simplex_iterations = 0;
  long long barrier_work = 0;
  bool barrier_ended = false;
  long long barrier_start = -1;  // the simplex's Work when the barrier started; -1: it never did
  LpStatus barrier_status = LpStatus::NumericalError;  // where it won or barrier_ended
  bool barrier_over_storage = false;  // barrier_ended at BarrierOptions::lu_storage_limit
  BarrierStats barrier;                                // where it won (else empty)
};

// lp holds the LP given by the other arguments and is returned solved by the winner (None: as the dual simplex left it).
WorkRaceResult race_by_work(DualSimplex& lp, const SparseMatrix& A, const std::vector<double>& cost,
                            const std::vector<double>& col_lb, const std::vector<double>& col_ub,
                            const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                            const WorkRaceOptions& opt);

// The memory rule of the race, by sizes only: an estimate of the bytes that a root with two copies of this LP holds,
// and the factor's budget (nonzeros) under a limit of limit_mb megabytes: 0: no limit (limit_mb <= 0), -1: no barrier.
// The default mode reads the resident size there; the shares are the same (nothing above 40% of the limit, else half of
// it less what is held, at 32 bytes per nonzero of the factor).
long long race_held_bytes(long long nnz, long long rows, long long cols);
long long race_factor_budget(long long nnz, long long rows, long long cols, double limit_mb);

// MILP_RACE_LU_BOUND = f (default 0: off; T-1157), both modes: BarrierOptions::lu_storage_limit in the root race, f times
// the bytes of the factor's budget (nonzeros, 32 bytes each; <= 0: no limit, so no bound). The factor is gone when the
// crossover starts, so at f = 1 the LU's storage has the same share. highschool1-aigio (T-1152): the crossover's first
// factorization took the process from 2.0 to 3.9 GB and had not ended after 270 s.
long long race_lu_storage_limit(long long factor_budget);

}  // namespace milp
