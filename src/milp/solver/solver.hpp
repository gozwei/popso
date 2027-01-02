#pragma once
// Public entry point of the solver.

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "milp/core/memory.hpp"
#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

enum class Status {
  Unknown,
  Optimal,
  Infeasible,
  Unbounded,
  InfeasibleOrUnbounded,
  TimeLimit,
  NodeLimit,
  MemoryLimit,
  IterationLimit,
  Interrupted,
  NumericalError,
  NonConvex,  // the quadratic objective is not convex (minimization) / concave (maximization)
};

const char* to_string(Status s);

// Method for the LP of a pure LP model and for the root LP of a MIP. Auto picks the barrier for
// large LPs where it was measured to win (see branch_and_bound.cpp, use_barrier_root).
enum class LpMethod { Auto = 0, Simplex = 1, Barrier = 2 };
const char* to_string(LpMethod m);

// The best solution offered from outside a solve (popso_offer_solution), in the model's columns.
struct OfferedSolution {
  std::mutex mu;
  std::atomic<double> key{kInf};  // its objective, for minimization; polled without mu
  std::vector<double> x;
  bool read = false;  // by a solve, since it was offered
};

// Whether x, offered as a solution, is one of the model's within 1e-6. Its integer columns are rounded where the model
// holds that point too: its objective is then none that is better by the tolerance alone.
bool settle_offered(const Model& model, std::vector<double>* x);

struct SolverParams {
  double time_limit = kInf;   // seconds
  int threads = 0;            // 0 = hardware concurrency
  int verbosity = 1;          // 0 silent, 1 the short log (core/log.hpp), 2 also the counters, 3 debug
  double mip_rel_gap = 1e-4;  // relative gap termination
  double mip_abs_gap = 1e-10;
  long long node_limit = -1;  // -1 = unlimited
  // Deterministic mode only: stop (status IterationLimit) once the solve's work count (SolveStats::work) has
  // reached this, tested at the end of the root and at the search's round barriers; the time limit still applies.
  // < 0: no limit. For MILPs (several objectives: to each stage). A model with a quadratic objective, quadratic
  // constraints or cones sees it where it is solved as a linear MILP and in outer approximation, but the work of the QP
  // and conic kernels is not counted (qp/qp_work.hpp): outer approximation stops late by their share, and the tree of a
  // quadratic objective (qp/miqp.cpp) and a continuous QP or cone model do nearly all their work in them and may never
  // reach the limit. MILP_QP_WORK=1 (off by default) counts them: only then does the limit hold for the whole solve.
  // MILP_OA_WORK_LIMIT=0 (1 by default; T-1151): outer approximation does not see the limit, unless MILP_QP_WORK=1.
  double work_limit = -1.0;
  // Approximate cap on search-tree memory. Default: half of the machine's memory, at least 4096 MB (core/memory.hpp).
  long long mem_limit_mb = default_mem_limit_mb();
  unsigned seed = 0;
  int racing = 1;             // concurrent differently-seeded searches sharing incumbents (opportunistic mode)
  bool deterministic = false;  // reproducible parallel search (same seed + threads -> same result); slower
  bool presolve = true;
  // Symmetry handling: detection, symmetry-breaking rows, orbitopal fixing, orbital branching.
  bool symmetry = true;
  LpMethod lp_method = LpMethod::Auto;
  // Logical constraints (semi-continuous, SOS, indicators): largest big-M coefficient of their
  // reformulation; beyond it (or without finite bounds) they are enforced by branching. 0: always branching.
  double logic_big_m = 1e6;
  // Dual values (SolveResult::row_dual etc.): 0 none, 1 for LPs, 2 also the fixed-MIP duals of a
  // MILP (duals of an optimal basis of the LP with the integer columns fixed at the incumbent; after
  // an early stop they need not be complementary to the incumbent's continuous part, which is left
  // as it is). Duals failing the objective consistency check are dropped. Continuous QPs get
  // their duals in any case (they come with the barrier's solution). See solver/duals.hpp.
  int duals = 0;
  // Interrupt flag (core/interrupt.hpp): once set (from any thread or a signal handler), the solve
  // stops soon with Status::Interrupted and the best solution found so far (Status::NumericalError, as after a
  // limit, if the final check refuses that solution: answer_check.hpp). Neither reset nor set by
  // solve() (a stop requested by on_incumbent uses an internal flag), so params can be reused.
  std::atomic<bool>* interrupt = nullptr;
  // Called for each new incumbent, in the model's columns: its objective and the current dual
  // bound (both in the model's sense). Every point handed out during the search is feasible for the
  // model within the tolerances. Calls are serialized; each but the last has a strictly better objective
  // than the one before. The last is the solution solve() returns, as it is (not checked again): usually
  // the best so far, but the final check and cleanup can leave it slightly worse than the call before, or
  // another point of the same objective. With several objectives all this holds for each stage.
  // In deterministic mode the calls come at deterministic points of the search. Returning true asks the
  // solve to stop; no call is made after that, so the solution then returned need not be the one of the
  // last call. The status is Status::Interrupted, as for an interrupt, unless the solve was finished by
  // then, as on the final call of a solved model (then its own, such as Status::Optimal). With several
  // objectives no later stage is solved either. Not for quadratic objectives.
  std::function<bool(const std::vector<double>& x, double objective, double bound)> on_incumbent;
  // Read while the solve runs. Not in deterministic mode, and only for a linear model with one objective: a solve of a
  // model with other columns or another objective than the caller's does not get it.
  OfferedSolution* offered = nullptr;
  // Record SolveResult::incumbent_trace (popso --profile). It only notes what the search reports
  // (no postsolve, no callback), so a deterministic search is the same with and without it.
  bool trace_incumbents = false;
  Tolerances tol;
};

// The presolve of the problem solved (the model after the logical reformulation, if any): its size
// before and after the first presolve (later ones run at restarts) and that presolve's time. For
// MILPs and LPs the MILP presolve, for quadratic objectives the QP presolve.
struct PresolveSummary {
  bool ran = false;
  Index rows_before = 0, cols_before = 0, nnz_before = 0;
  Index rows = 0, cols = 0, nnz = 0;
  double time = 0.0;
  bool unbounded_or_infeasible = false;  // its verdict; the solve then went on without presolve
  // The presolve changed nothing: the problem solved is the one without presolve, bit for bit (QP presolve only:
  // QpPresolver::identity; false elsewhere). MILP_ANSWER_RETRY_SAME reads it.
  bool identity = false;
  // Singleton rows' bounds that MILP_SINGLETON_OUT moved (PresolveStats::singleton_out), coefficients and sides that
  // MILP_SUBST_ROUNDOFF dropped or stored otherwise (the sum of its three counts there), and rows forced only by their
  // slack in doubles (forcing_short; counted with MILP_ANSWER_REPAIR=1), the later presolves (restarts,
  // symmetry-breaking rows) included, the sub-MIPs' not. MILP_ANSWER_REPAIR=1 reads the three.
  long long singleton_out = 0, subst_roundoff = 0, forcing_short = 0;
};

// New incumbents of a solve (SolverParams::trace_incumbents). Local search can improve thousands of
// times within milliseconds, so a run of improvements from the same source, each within 1% of the
// elapsed time (at least 10 ms) of the one before, is one event: the first incumbent's time and
// objective, how many there were and the last (best) one's.
struct IncumbentEvent {
  double time = 0.0;       // seconds since the solve began
  double objective = 0.0;  // in the model's sense, as the search computed it (before postsolve)
  // What found it: the search's names, e.g. "feasibility jump", "local mip", "RENS", "RINS", a dive
  // ("... diving"), "LP" (an integral relaxation, root or node), "rounding", "start" (the user's),
  // "restart"; "final": the solution returned, better than the last one traced (e.g. presolve
  // solved the problem, or a continuous model).
  std::string source;
  int count = 1;
  double last_time = 0.0, last_objective = 0.0;
};

struct SolveStats {
  double time = 0.0;
  long long nodes = 0;
  long long lp_iterations = 0;
  double root_bound = -kInf;
  long long barrier_iterations = 0;  // interior-point iterations (QP and MIQP relaxations)
  int restarts = 0, tree_restarts = 0;  // root and in-tree restarts of the MILP search
  PresolveSummary presolve;
  // Work count of the solve (core/work.hpp: elementary operations, ~1 ns each): the same in every run of a
  // deterministic solve with the same model, parameters and threads; an estimate in opportunistic mode.
  long long work = 0;
  // Of the recovery of an LP's duals (SolverParams::duals; solver/duals.hpp), which lp_iterations leaves out: its simplex
  // iterations, the push steps of the crossover before them, and the work of both (the crossover's is not in `work`).
  long long dual_iterations = 0, dual_pushes = 0, dual_work = 0;
  bool dual_from_basis = false;  // it started from the presolved LP's optimal basis (MILP_DUALS_BASIS)
};

struct SolveResult {
  Status status = Status::Unknown;
  bool has_solution = false;
  double objective = kInf;   // in the model's original sense
  double bound = -kInf;      // best dual bound, original sense
  // Optimal, but objective and bound are farther apart than the requested gap (mip_rel_gap, mip_abs_gap): the search
  // closed it, and postsolve or the final polish then moved the objective (solver/gap_check.hpp).
  bool gap_open = false;
  // MILP_MIQP_GAP_BOUND=1, a quadratic objective with integer columns: objective and bound are within the absolute gap
  // (mip_abs_gap), so the relative gap is given as 0.
  bool gap_within_abs = false;
  // The nonconvex route under MILP_SPATIAL_GAP (T-0863), and the convex route's branch on the increased diagonal under
  // MILP_QP_DEFECT (T-0862): the status follows the gap proven for the point, and that gap is measured as the quadratic
  // route's (at most max(requested gap, 1e-6) of max(1, |objective|), or the absolute gap), by gap_left_open too.
  bool gap_ruled = false;
  // The outer approximation's answer under MILP_OA_EXACT (T-0788): OPTIMAL with its gap open is not kept as such, the
  // status becomes NumericalError (refuse_open_gap).
  bool oa_exact = false;
  // The outer approximation's answer after MILP_QUAD_RAY refused an UNBOUNDED claim on the way, the conic method's or
  // the linear relaxation's (T-0857): its points lie far out, so the point is judged by the absolute tolerance, and
  // OPTIMAL stays only with one that holds (settle_quad_point).
  bool unbounded_refused = false;
  // The outer approximation's answer after MILP_CONIC_INFEAS left an infeasibility claim of the conic method open
  // (T-0991): OPTIMAL stays only with a point that breaks no row by more than 1e-6 (1 + |side|) (settle_quad_point).
  bool infeasible_refused = false;
  std::vector<double> x;     // primal solution (if has_solution)
  // Duals (continuous QPs and, with SolverParams::duals, LPs solved to optimality and fixed-MIP
  // duals of MILPs with a solution; empty otherwise): row duals y and reduced costs
  // d = grad f(x) - A^T y with f the model's objective (c + Q x). Minimization: y_i >= 0 at an
  // active row lower bound, <= 0 at an upper one, d_j >= 0 at a column lower bound, <= 0 at an
  // upper one, 0 in between; maximization: the opposite signs.
  std::vector<double> row_dual;
  std::vector<double> reduced_cost;
  bool has_duals = false;  // row_dual and reduced_cost are set (the model may have no rows)
  // LPs and fixed-MIP duals (SolverParams::duals) also give the optimal basis they come from:
  // 0 basic, 1 at lower bound, 2 at upper bound, 3 nonbasic free (zero); a row is at its lower
  // bound when its activity is at row_lb. Empty otherwise (continuous QPs have no basis).
  std::vector<int8_t> col_basis, row_basis;
  bool fixed_mip_duals = false;  // the duals are those of the MILP with its integers fixed
  SolveStats stats;
  // Models with several objectives (Model::objectives; see solver/multiobj.hpp): the value of every objective
  // at x (index 0: the model's own; `objective` repeats it) and the stages in the order solved, each with the
  // status, value and bound of its blended objective. `bound` is the bound of the model's own objective when
  // that objective alone is the first stage, infinite otherwise. No duals. Empty for ordinary models.
  struct Stage {
    int priority = 0;
    Status status = Status::Unknown;
    double objective = kInf, bound = -kInf;
    double time = 0.0;
    long long nodes = 0;
  };
  std::vector<double> objective_values;
  std::vector<Stage> stages;
  // With SolverParams::trace_incumbents: the incumbents in the order found (runs merged, see
  // IncumbentEvent), each better than the one before by more than a relative 1e-9 (a restarted
  // search accepts its start again, and racing searches report their own improvements).
  std::vector<IncumbentEvent> incumbent_trace;
};

// Models with a quadratic objective (Model::q_*) are presolved by qp/qp_presolve.hpp and solved as
// convex QPs by the barrier method (no basis: x, the objective and the duals; see qp/qp.hpp) or,
// with integer columns, by the MIQP branch-and-bound of qp/miqp.hpp. A nonconvex objective gives
// Status::NonConvex.
SolveResult solve(const Model& model, const SolverParams& params);

// Solves with a starting solution: one value per model column, NaN = not given
// (see start.hpp). An empty vector means no start.
SolveResult solve(const Model& model, const SolverParams& params, const std::vector<double>& start);

// MILP_RESTART_KEEP_INC (T-0614; on since T-0620, =0 restores): the restarts so far in this process (every solve) whose restarted search ended
// with an incumbent worse than the one before the restart (counted in either setting), and of them those where the
// switch kept the earlier incumbent. For the tests.
struct RestartKeepIncCounts {
  long long worse = 0, kept = 0;
};
RestartKeepIncCounts restart_keep_inc_counts();

// MILP_DEBUG_DISCARD_RESTART=1 (T-0994, a test knob): the presolved answers of restarted problems that it has discarded
// so far in this process.
long long debug_restart_discards();

// MILP_HOLDS_EXACT=2 (T-0673): the re-solves without presolve beside a refused point so far in this process (every
// solve and level), by how they ended: optimal with a point that holds the rows exactly, optimal with one that does
// not, infeasible or unbounded, at the re-solve's own bound, at a limit of the caller's, numerical trouble; and of all
// of them those that returned the refused point. For the log and the tests.
struct RefusedResolveCounts {
  long long resolves = 0, optimal = 0, optimal_misses = 0, verdict = 0, bound = 0, limit = 0, numeric = 0, returned = 0;
};
RefusedResolveCounts refused_resolve_counts();

// MILP_UNBD_ORIG (T-0840): the presolved searches of this process that ended UNBOUNDED or INF_OR_UNBD and were judged on
// the model before presolve; of them those where that model has a ray (the answer stands). The others were solved again
// without presolve: those that ended unbounded all the same, and those whose answer is NUMERIC. Of all of them those that
// exact arithmetic settled (T-0850). For the log and the tests.
struct UnboundedOriginalCounts {
  long long claims = 0, rays = 0, again = 0, numeric = 0, exact = 0;
};
UnboundedOriginalCounts unbounded_original_counts();

// MILP_LP_BAND_RAY (T-0957): the solves of this process that ended NUMERIC with a point of a linear model and were asked
// for a ray of it; of them those where a single column is one, those whose recession cone was settled in exact arithmetic
// and those that took the LP over it instead, the rays of these two, the LP's rays that exact arithmetic did not confirm
// (not among them), and the work. columns + rays of the solves ended UNBOUNDED. For the log and the tests.
struct BandRayCounts {
  long long checked = 0, columns = 0, exact = 0, lps = 0, rays = 0, unconfirmed = 0, work = 0;
};
BandRayCounts band_ray_counts();

// MILP_UNBD_CONFIRM (T-0983): the solves of this process whose answer UNBOUNDED or INF_OR_UNBD on a linear model was asked
// for a ray in exact arithmetic (not those whose ray MILP_UNBD_ORIG or MILP_LP_BAND_RAY had proven so); of them those where
// a single column is one, those whose own ray was confirmed (claimed), those whose recession cone was settled in exact
// arithmetic and those that took the LP over it instead, the rays of these two, and the work; kept: those whose ray could
// not be judged, for its size or for want of time, and which stayed as they were (T-1296). The other answers, asked - columns -
// claimed - rays - kept, ended NUMERIC: refuted counts those where the exact cone has no ray, the rest had one refused.
// For the log and the tests.
struct UnboundedConfirmCounts {
  long long asked = 0, columns = 0, claimed = 0, exact = 0, lps = 0, rays = 0, refuted = 0, work = 0, kept = 0;
};
UnboundedConfirmCounts unbounded_confirm_counts();

}  // namespace milp
