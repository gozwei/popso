#include "milp/lp/simplex.hpp"
#include "milp/core/heap_count.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/lazy_ratio.hpp"
#include "milp/lp/lp_trace.hpp"
#include "milp/lp/reduced_costs.hpp"

namespace milp {

const char* to_string(LpStatus s) {
  switch (s) {
    case LpStatus::Optimal: return "optimal";
    case LpStatus::Infeasible: return "infeasible";
    case LpStatus::Unbounded: return "unbounded";
    case LpStatus::CutoffReached: return "cutoff";
    case LpStatus::IterationLimit: return "iteration limit";
    case LpStatus::TimeLimit: return "time limit";
    case LpStatus::NumericalError: return "numerical error";
  }
  return "?";
}

namespace {
thread_local Timer t_timer;

// c ? a : b by a bit mask (as redcost::zero_if): a select the compiler keeps without a branch (a plain select whose one
// side is the value already stored was compiled into a branch on c, which is unpredictable where this is used: whether
// a variable is basic). The result is one of the operands, bit for bit.
inline double pick(bool c, double a, double b) {
  const uint64_t m = uint64_t{0} - static_cast<uint64_t>(c);
  return std::bit_cast<double>((std::bit_cast<uint64_t>(a) & m) | (std::bit_cast<uint64_t>(b) & ~m));
}

// LP parameter override from the environment (tuning experiments; defaults unchanged).
double lp_knob(const char* name, double def) {
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

// Dual degeneracy knobs (PLAN.md, 2026-11-04 v0.6 node-LP 3). On by default (=0 restores the old
// behaviour; core A/B over 4 seeds 0.977x, 241 -> 245 of 252 solved): MILP_LP_PERTURB_COLSCALE=1|2|3 sizes
// the structurals' perturbation by their column scale (see compute_pert_scale); MILP_LP_PRIMAL_DSE=1 keeps
// the DSE weights through primal simplex pivots instead of resetting them to 1. Off (measured, no gain):
// MILP_LP_PERTURB_ROWS=k perturbs the nonbasic logicals of inequality rows too, k times the structurals'
// magnitude for a zero cost (MILP_LP_BOOST_ROWS=k: in the cold boost only); MILP_LP_COLD_STALL=f brings a
// cold solve's boost forward once the objective has moved less than MILP_LP_STALL_TOL (relative) over
// max(500, f m) iterations; MILP_LP_WARM_STALL=f does the same on warm solves with a MILP_LP_WARM_PERTURB
// times larger perturbation; the stall test measures c^T x with the true costs (MILP_LP_STALL_DUAL=1:
// c_w^T x with the working costs, the dual objective of the perturbed LP); MILP_LP_HARRIS_SIGNED=1 bounds
// the first Harris group by (d_j + tol) / |alpha_j| with a wrong-sign d_j instead of tol / |alpha_j|.
const double kPerturbRows = lp_knob("MILP_LP_PERTURB_ROWS", 0.0);
const double kBoostRows = lp_knob("MILP_LP_BOOST_ROWS", -1.0);  // -1: as MILP_LP_PERTURB_ROWS
// Weights of work(): calibrated against wall time (MILP_LP_WORK_TRACE=1 prints, per solve of at least 20 ms,
// iterations, work and seconds).
const long long kWorkRows = static_cast<long long>(lp_knob("MILP_LP_WORK_ROWS", 2.0));
const long long kWorkPivotRow = static_cast<long long>(lp_knob("MILP_LP_WORK_PIVOT", 2.0));
const long long kWorkSolve = static_cast<long long>(lp_knob("MILP_LP_WORK_SOLVE", 4.0));
const long long kWorkRefactorBasis = static_cast<long long>(lp_knob("MILP_LP_WORK_REFB", 4.0));
const long long kWorkRefactorFactor = static_cast<long long>(lp_knob("MILP_LP_WORK_REFF", 8.0));
const double kColdStall = lp_knob("MILP_LP_COLD_STALL", 0.0);
const double kStallTol = lp_knob("MILP_LP_STALL_TOL", 1e-9);
const bool kStallDual = lp_knob("MILP_LP_STALL_DUAL", 0.0) != 0.0;
const double kWarmStall = lp_knob("MILP_LP_WARM_STALL", 0.0);
const double kWarmMul = lp_knob("MILP_LP_WARM_PERTURB", 10.0);
const bool kPrimalDse = lp_knob("MILP_LP_PRIMAL_DSE", 1.0) != 0.0;
const bool kHarrisSigned = lp_knob("MILP_LP_HARRIS_SIGNED", 0.0) != 0.0;
// The clean-up's primal simplex is primal2_loop (see there) instead of primal_loop. 0: off. 1: always. 2: only
// when primal_loop stalls: after kPrimal2Stall pivots in a row with a zero step it hands over, and a clean-up
// that never has such a run goes exactly as with 0. The hand-over must not come late: from the basis after 50
// / 200 / 500 / 2735 zero steps primal2_loop needs 12280 / 16230 / 21547 / 82303 pivots on rail01 and 31508 /
// 29804 / 64525 on triptim1 (500: 131 s for the LP). Nor early: qap10 has clean-ups with runs between 50 and
// 200 that primal_loop ends by itself (a hand-over at 50 changed its path, 93 -> 100 s at one thread).
const int kPrimal2 = (int)lp_knob("MILP_LP_PRIMAL2", 0.0);
const double kPrimal2Stall = lp_knob("MILP_LP_PRIMAL2_STALL", 200.0);
// MILP_LP_PRIMAL2_ROOT=1 (DualSimplex::primal2_root_enabled, T-1133, off): as 1, but in the main search's first root
// LP only (LpOptions::first_root). There primal_loop's clean-up stalled on 4 of 114 models, on rail01 and
// neos-3656078-kumeu to its cap with more dual infeasibilities than it began with, after which the dual simplex
// solves the LP almost anew (satellites3-25: 1e12 work at one seed, 1e9 to 3e9 at the others; T-1131). Not by a
// hand-over as with 2: on neos-3656078-kumeu primal_loop has lost primal feasibility by then.
// MILP_LP_PRIMAL2_RESTART=1 (DualSimplex::primal2_restart_enabled, T-1251; the default since T-1256, 0: off): the same in
// the first LP of a restarted root only (LpOptions::restart_root). sing44, seed 2 at 8 threads on x86: the restarted
// root's dual simplex ends after 9 s with 315 dual infeasibilities left, and primal_loop's clean-up ran from there to the
// 120 s limit (13786 pivots, 13135 of them zero steps, 6313 basic variables outside their bounds at the end; T-1250).
// Rules of primal_loop in the clean-up only (DualSimplex::CleanupRules, T-0512), each off by default and
// independent of MILP_LP_PRIMAL2 (with MILP_LP_PRIMAL2=1 primal_loop does not run there):
// MILP_LP_PRIMAL2_TOTAL=k: hand over to primal2_loop after k zero steps of the clean-up in all. The run of
// MILP_LP_PRIMAL2=2 misses a stall that odd non-zero steps break up: irish-electricity's node clean-ups ran to
// their cap of 109302 pivots, 107792 of them zero steps, for 5.8e11 work (T-0494).
// MILP_LP_CLEANUP_PIVOT=f: entries up to f times the entering column's largest do not block (primal2_loop: 1e-9).
// With the plain 1e-9 that clean-up pivoted on 1.3e-8 in a column with entries of 121, and the next
// refactorization had 1001 basic variables outside their bounds, by up to 4350.
// MILP_LP_CLEANUP_RATIO=1: a basic variable past its bound counts as on it in the first pass of the ratio test.
// One past its tolerance made the pass's limit negative, under which only tiny pivots qualify.
DualSimplex::CleanupRules g_cleanup_rules{static_cast<long long>(lp_knob("MILP_LP_PRIMAL2_TOTAL", 0.0)),
                                          lp_knob("MILP_LP_CLEANUP_PIVOT", 0.0),
                                          lp_knob("MILP_LP_CLEANUP_RATIO", 0.0) != 0.0};
// MILP_UNPERTURB_DUAL=k (default 0: off): when removing the perturbation leaves at least MILP_UNPERTURB_MIN dual
// infeasibilities (unscaled test, default 100), the solve goes back to the dual simplex instead of the primal
// clean-up, at most k times per solve: the boxed ones are flipped to the bound their true reduced cost asks for,
// the costs get a new perturbation MILP_UNPERTURB_SHRINK (default 0.01) times the one just removed (0: none), and
// the others are shifted to a zero reduced cost. Unless the flips leave more than MILP_UNPERTURB_FLIPMAX (default
// 0.25) of the rows primal infeasible: then they are undone. A clean-up of that many dual infeasibilities that is
// not replaced so (declined, or the k returns used) runs primal2_loop instead of primal_loop (MILP_UNPERTURB_P2,
// default 1; 0: primal_loop as without the switch).
// The primal clean-up (primal_loop: Dantzig pricing, nothing against degeneracy) stalled on many of them:
// uccase9's root LP keeps 513 (max 5.0, the cold boost's x100 perturbation on costs up to ~1e4) and its clean-up
// makes 71.7k pivots, 58.9k of them zero steps, to its cap (19 of 22.4 s); a return with x1 takes 1036 dual
// iterations from the flips (3924 of 33350 rows infeasible) and leaves 64 for a 104-pivot clean-up: 3.8 s, x0
// 3.9 s, x10 27.7 s (leaves 257 dual infeasibilities, whose clean-up stalls to its cap). triptim1's keeps 2960
// (max 0.05) and its clean-up pivots into a near-singular basis (values up to 1e19 when recomputed), from which
// the next dual loop does not finish. There the flips leave 10267 of 14310 rows infeasible: the dual loop that
// follows does not finish in 78k iterations at x1 (the LP is dual degenerate; its first dual loop crawls from 20.2
// to 20.5 over 60k iterations even at x100) and takes 17k at x100, after which 2818 dual infeasibilities are left
// again; primal_loop's clean-up from there makes 33.6k pivots, 32.9k zero steps, to its cap. With the flips
// declined, primal2_loop's clean-up ends after 42467 pivots: the LP in 128 s (T-0045).
const int kUnpertDual = (int)lp_knob("MILP_UNPERTURB_DUAL", 0.0);
const double kUnpertMin = lp_knob("MILP_UNPERTURB_MIN", 100.0);
const double kUnpertShrink = lp_knob("MILP_UNPERTURB_SHRINK", 0.01);
const double kUnpertFlipMax = lp_knob("MILP_UNPERTURB_FLIPMAX", 0.25);
const bool kUnpertP2 = lp_knob("MILP_UNPERTURB_P2", 1.0) != 0.0;
// Measurement switch (off): a solve that starts from the slack basis runs the primal simplex first (primal_cold:
// a phase 1 on the sum of infeasibilities, then primal2_loop on the true costs); the dual simplex takes over
// from the basis reached, with nothing to do if that is optimal. For pure LP runs: it applies to every solve
// from a slack basis, also inside a search, whose path it changes (the unit test memory_limit_drains_tree,
// whose memory cap is sized for the default path, ends at the cap with it).
const bool kPrimalCold = lp_knob("MILP_LP_PRIMAL_COLD", 0.0) != 0.0;
// primal2_loop: Harris tolerance of the virtual problem's ratio test (its distances are of order 1).
const double kVirtualTol = 1e-7;
// primal2_loop: a pivot of the virtual problem below kSmallPivot times the column's largest entry gives way to
// the true ratio test's pivot if that is kPivotGain times larger.
const double kSmallPivot = 1e-5, kPivotGain = 100.0;
const double kPerturbColscale = lp_knob("MILP_LP_PERTURB_COLSCALE", 1.0);
// Dual feasibility in unscaled terms. A logical's reduced cost in the row-scaled LP is the unscaled one divided by
// the row scale, so the plain tolerance on an upscaled row (scale 2^k) let unscaled dual infeasibilities up to 2^k
// times the tolerance through, and the LP stopped with its objective above the optimum (the safe dual bound fired
// on app1-1, beasleyC3, neos17, neos859080, jobshop: duals of the wrong sign by up to 1e-5). The optimality tests
// at the end of a solve (count_dual_infeasibilities) and the primal cleanup's pricing take the tolerance times
// min(1, 1 / scale) on logicals (dftol_); the dual loop and the tests that choose the dual phase 1 at the start
// of a solve stay in scaled terms. MILP_LP_UNSCALED_DUAL=0: scaled terms throughout.
const bool kUnscaledDual = lp_knob("MILP_LP_UNSCALED_DUAL", 1.0) != 0.0;

// Compensated summation (Ogita, Rump and Oishi's Sum2, i.e. Neumaier's variant of Kahan's): the result's
// error is at most u |sum| + gamma_{n-1}^2 sum |terms| (u = 2^-53, gamma_k = k u / (1 - k u)).
struct Sum2 {
  double s = 0.0, c = 0.0;
  long long n = 0;
  void add(double t) {
    const double a = s + t;
    const double bb = a - s;
    c += (s - (a - bb)) + (t - bb);
    s = a;
    ++n;
  }
  double value() const { return s + c; }
};

// Uniform [0, 1) factor of logical i for the perturbation (splitmix64 of the row and the seed; rows are
// added and removed, so no stored table).
double row_rand(Index i, uint64_t seed) {
  uint64_t z = static_cast<uint64_t>(i) + seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return static_cast<double>(z >> 11) * 0x1.0p-53;
}

// Dual tolerance factor of a logical whose row is scaled by rs (see kUnscaledDual).
double dual_tol_factor(double rs) { return kUnscaledDual ? std::min(1.0, 1.0 / rs) : 1.0; }

// DualSimplex::check_counts (statistics only).
std::atomic<long long> g_farkas_checked{0}, g_farkas_failed{0}, g_farkas_retried_ok{0};
std::atomic<long long> g_farkas_retry_capped{0};
std::atomic<long long> g_dinf_primal_capped{0};  // MILP_FARKAS_RETRY_CAP: run()'s primal loop after dual phase 1
std::atomic<int> g_retry_cap_override{-1};  // DualSimplex::set_farkas_retry_cap
std::atomic<long long> g_farkas_tol_checked{0}, g_farkas_tol_within{0}, g_farkas_tol_nodes{0}, g_farkas_tol_children{0};
std::atomic<long long> g_farkas_tol_resolves{0}, g_farkas_tol_optimal{0}, g_farkas_tol_iterations{0};
std::atomic<long long> g_farkas_tol_unverified{0};  // MILP_FARKAS_TOL_VERIFY (T-0554): widened rays that did not verify
std::atomic<int> g_farkas_tol_verify_override{-1};  // DualSimplex::set_farkas_tol_verify
// MILP_FARKAS_TOL_VERIFY_EXACT (T-0575): widened rays refused by farkas_verified that closed on their error-free margin.
std::atomic<long long> g_farkas_tol_exact{0};
std::atomic<int> g_farkas_tol_verify_exact_override{-1};  // DualSimplex::set_farkas_tol_verify_exact
// MILP_FARKAS_TOL_MODEL (T-0561): the re-solves widened by the model's tolerance, and those returned as Optimal.
std::atomic<long long> g_farkas_tol_model{0}, g_farkas_tol_model_optimal{0};
// MILP_FARKAS_TOL_MODEL=2 (T-0564): the verdicts within the model's tolerance and not within the solve's.
std::atomic<long long> g_farkas_tol_model_within{0};
std::atomic<int> g_farkas_tol_model_override{-1};  // DualSimplex::set_farkas_tol_model
// MILP_FARKAS_FREE_TOL (T-0555): rays refused that the old rules prove, the solves with one, those closed all the same
std::atomic<long long> g_free_tol_rays{0}, g_free_tol_within{0}, g_free_tol_solves{0}, g_free_tol_closed{0};
// ... and every use of its rules: LP spans that took a widened implied side, ray columns certain by the rule alone
std::atomic<long long> g_free_tol_sides{0}, g_free_tol_certain{0};
std::atomic<int> g_free_tol_override{-1};  // DualSimplex::set_farkas_free_tol
// MILP_FARKAS_INF_FLOOR (T-0894): a ray's columns certain by their own rounding bound alone (the noise floor said not).
std::atomic<long long> g_inf_floor_certain{0};
std::atomic<int> g_inf_floor_override{-1};  // DualSimplex::set_farkas_inf_floor
std::atomic<long long> g_unbounded_checked{0}, g_unbounded_failed{0}, g_unbounded_held{0}, g_unbounded_held_pivots{0};
// MILP_LP_OPEN_RAY (T-0588): CheckCounts::open_ray_*.
std::atomic<long long> g_open_ray_solves{0}, g_open_ray_candidates{0}, g_open_ray_tested{0}, g_open_ray_accepted{0},
    g_open_ray_margin{0}, g_open_ray_refused{0}, g_open_ray_nodes{0};
// ... =2 (T-0844): CheckCounts::open_row_*.
std::atomic<long long> g_open_row_solves{0}, g_open_row_rows{0}, g_open_row_ftrans{0}, g_open_row_tested{0},
    g_open_row_accepted{0}, g_open_row_margin{0}, g_open_row_refused{0}, g_open_row_nodes{0}, g_open_row_scanned{0},
    g_open_row_work{0};
std::atomic<int> g_open_ray_override{-1};  // DualSimplex::set_open_ray
// MILP_LP_RAY_VERIFY (T-0681): CheckCounts::ray_verify_*.
std::atomic<long long> g_ray_verify_claims{0}, g_ray_verify_proven{0}, g_ray_verify_refined{0}, g_ray_verify_column{0},
    g_ray_verify_refused{0}, g_ray_verify_point{0}, g_ray_verify_retries{0}, g_ray_verify_optimal{0}, g_ray_verify_infeasible{0},
    g_ray_verify_unbounded{0}, g_ray_verify_numeric{0}, g_ray_verify_final{0};
std::atomic<int> g_ray_verify_override{-1};  // DualSimplex::set_ray_verify
// MILP_LP_RAY_ZERO (T-0851): CheckCounts::ray_zero_*.
std::atomic<long long> g_ray_zero_tested{0}, g_ray_zero_refused{0}, g_ray_zero_untested{0};
std::atomic<int> g_ray_zero_override{-1};  // DualSimplex::set_ray_zero
// MILP_LP_COL_SCALE (T-0696): CheckCounts::col_scale_*.
std::atomic<long long> g_col_scale_lps{0}, g_col_scale_cols{0}, g_col_scale_int_cols{0}, g_col_scale_solves{0};
std::atomic<long long> g_col_scale_off{0}, g_col_scale_back{0}, g_col_scale_again{0}, g_col_scale_moved{0};
std::atomic<int> g_col_scale_override{-1};  // DualSimplex::set_col_scale
constexpr char kUnverifiedRay[] = "unverified unbounded ray";
std::atomic<long long> g_unscaled_solves{0}, g_unscaled_iterations{0};
// The primal clean-ups after the perturbation's removal: their number, their pivots, those whose longest run of
// zero steps reached 20 / 50 / 200 pivots, and those handed over to primal2_loop (MILP_LP_PRIMAL2=2,
// MILP_LP_PRIMAL2_TOTAL).
std::atomic<long long> g_cleanups{0}, g_cleanup_iterations{0}, g_cleanup_run20{0}, g_cleanup_run50{0}, g_cleanup_run200{0}, g_cleanup_handed{0};
// The clean-ups that began with at least MILP_UNPERTURB_MIN dual infeasibilities (those MILP_UNPERTURB_DUAL would
// take) and their pivots, those that reached their cap; the returns to the dual simplex and the dual iterations of
// the rounds after them (MILP_UNPERTURB_DUAL).
std::atomic<long long> g_cleanup_all{0}, g_cleanup_all_iterations{0}, g_cleanup_big{0}, g_cleanup_big_iterations{0}, g_cleanup_capped{0};
std::atomic<long long> g_unpert_returns{0}, g_unpert_iterations{0}, g_unpert_declined{0};
std::atomic<long long> g_cleanup_root{0}, g_cleanup_root_iterations{0};  // MILP_LP_PRIMAL2_ROOT
std::atomic<long long> g_cleanup_restart{0}, g_cleanup_restart_iterations{0};  // MILP_LP_PRIMAL2_RESTART
std::atomic<long long> g_restart_roots{0};                                     // LpOptions::restart_root
std::atomic<long long> g_root_pert{0};                                   // MILP_LP_PERT_NNZ_ROOT
DualSimplex::RootPertRule g_root_pert_rule;                               // DualSimplex::set_root_pert_rule
std::atomic<int> g_primal2_root_override{-1};                            // DualSimplex::set_primal2_root
std::atomic<int> g_primal2_restart_override{-1};                         // DualSimplex::set_primal2_restart
std::atomic<long long> g_solves{0}, g_cold_solves{0}, g_refactors{0}, g_row_adds{0}, g_row_removes{0};
std::atomic<long long> g_weight_calls{0}, g_weight_ns{0}, g_weight_given{0};  // exact steepest-edge weights for all rows
std::atomic<long long> g_border_rows{0}, g_border_fallbacks{0}, g_reduce_rows{0}, g_reduce_fallbacks{0};
std::atomic<long long> g_edited_refactors{0}, g_edited_refactors_unupdated{0};
std::atomic<int> g_lu_border_override{-1};
std::atomic<int> g_farkas_tol_override{-1};  // DualSimplex::set_farkas_tol
std::atomic<long long> g_row_weight_solves{0};  // exact weights of single basic logicals (dse_new_)
// Objective cutoff tests (CheckCounts::cutoff_*).
std::atomic<long long> g_cut_stops{0}, g_cut_stop_iterations{0}, g_cut_bounds{0}, g_cut_bounds_failed{0};
// Time (ns, statistics only, T-0261): the Lagrangian confirmations of the cutoff stop, all and the failed ones;
// the Farkas proofs' verification (the ray's bound and the tolerance budget), the solves again after a
// refactorization; the re-solves within tolerance (farkas_tol_resolve), all and their copy and restore.
std::atomic<long long> g_cut_bound_ns{0}, g_cut_failed_ns{0};
std::atomic<long long> g_farkas_ns{0}, g_farkas_retry_ns{0}, g_farkas_tol_ns{0}, g_farkas_tol_copy_ns{0};
long long ns_since(SolverClock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_now() - t0).count();
}
// MILP_LP_RANGE_REPAIR (CheckCounts::range_*, proof_*).
std::atomic<long long> g_range_checked{0}, g_range_fired{0}, g_range_repaired{0}, g_range_iterations{0};
std::atomic<long long> g_proof_resolves{0}, g_proof_optimal{0}, g_proof_iterations{0};
std::atomic<long long> g_range_gaveup{0}, g_range_repeats{0}, g_proof_repeats{0}, g_range_rejected{0}, g_proof_rejected{0};
// MILP_LP_IMPLIED_RANGE (CheckCounts::implied_*) and its test override (-1: the environment).
std::atomic<long long> g_implied_bounds{0}, g_implied_terms{0}, g_implied_pivots{0};
std::atomic<int> g_implied_override{-1};
// MILP_LP_LOGICAL_RANGE (CheckCounts::logical_*) and its test override (-1: the environment).
std::atomic<long long> g_logical_bounds{0}, g_logical_terms{0};
std::atomic<int> g_logical_override{-1};
// MILP_LP_RATIO_RANGE (CheckCounts::ratio_*) and its test override (-1: the environment).
std::atomic<long long> g_ratio_solves{0}, g_ratio_skipped{0}, g_ratio_cols{0}, g_ratio_capped{0}, g_ratio_fired{0};
std::atomic<long long> g_ratio_repaired{0}, g_ratio_rounds{0};
std::atomic<long long> g_ratio_logical_checks{0}, g_ratio_logical_cands{0}, g_ratio_logical_skipped{0};
std::atomic<long long> g_ratio_logical_cols{0}, g_ratio_logical_steps{0};
std::atomic<long long> g_ratio_logical_repairs{0}, g_ratio_logical_repaired{0}, g_ratio_logical_fired{0};
std::atomic<long long> g_ratio_logical_below{0};
std::atomic<int> g_ratio_override{-1};
// MILP_REPAIR_TINY_BLOCK (CheckCounts::tiny_*) and its test override (-1: the environment).
std::atomic<long long> g_tiny_blocks{0}, g_tiny_repairs{0}, g_tiny_repaired{0};
// MILP_RANGE_REPAIR_STOP (CheckCounts::tiny_singular, tiny_ended, row_index_*).
std::atomic<long long> g_tiny_singular{0}, g_tiny_ended{0}, g_row_index_refactors{0}, g_row_index_charged{0};
std::atomic<long long> g_row_index_extra{0};
std::atomic<int> g_tiny_override{-1};
// MILP_LP_DUAL_FLOOR_REL (CheckCounts::floor_*) and its test override (-1: the environment).
std::atomic<long long> g_floor_measures{0}, g_floor_cols{0}, g_floor_steps{0}, g_floor_charges{0}, g_floor_repairs{0};
std::atomic<long long> g_floor_repaired{0}, g_floor_skipped{0};
std::atomic<int> g_floor_override{-1};
// MILP_LP_RATIO_DEGEN (CheckCounts::degen_*) and its test override (-1: the environment).
std::atomic<long long> g_degen_cols{0}, g_degen_fired{0}, g_degen_repaired{0}, g_degen_iterations{0};
std::atomic<long long> g_degen_refused{0}, g_degen_rays{0};
std::atomic<int> g_degen_override{-1};
// MILP_LP_STEP_FTRAN_SCALE (CheckCounts::step_*) and its test override (-1: the environment).
std::atomic<long long> g_step_cols{0}, g_step_found{0}, g_step_changed{0};
std::atomic<int> g_step_override{-1};
// MILP_LP_LAZY_HARRIS (CheckCounts::lazy_*) and its test overrides (-1: the environment).
std::atomic<long long> g_lazy_tests{0}, g_lazy_row{0}, g_lazy_cands{0}, g_lazy_sized{0}, g_lazy_sized_cands{0};
std::atomic<long long> g_lazy_used{0}, g_lazy_used_cands{0}, g_lazy_put_off{0};
std::atomic<long long> g_lazy_flips{0}, g_lazy_tail{0}, g_lazy_settled{0};
std::atomic<int> g_lazy_override{-1}, g_lazy_debug_override{-1};
// One dual loop's counts, added to them at its end (nothing is shared between threads per iteration).
struct LazyCounts {
  bool on;     // MILP_DEBUG_LP_LAZY
  bool sized;  // the LP passes the size rule
  long long tests = 0, row = 0, cands = 0, used = 0, used_cands = 0, put_off = 0, flips = 0, tail = 0, divided = 0;
  LazyCounts(bool count, bool size_rule) : on(count), sized(size_rule) {}
  LazyCounts(const LazyCounts&) = delete;
  LazyCounts& operator=(const LazyCounts&) = delete;
  void test(Index row_entries, size_t candidates, bool taken, size_t left) {
    const auto n = static_cast<long long>(candidates);
    ++tests, row += row_entries, cands += n;
    if (taken) ++used, used_cands += n, put_off += static_cast<long long>(left);
  }
  void settled(size_t scanned, size_t divisions) {
    ++flips, tail += static_cast<long long>(scanned), divided += static_cast<long long>(divisions);
  }
  ~LazyCounts() {
    if (!on || tests == 0) return;
    const auto add = [](std::atomic<long long>& to, long long v) { to.fetch_add(v, std::memory_order_relaxed); };
    add(g_lazy_tests, tests), add(g_lazy_row, row), add(g_lazy_cands, cands);
    if (sized) add(g_lazy_sized, tests), add(g_lazy_sized_cands, cands);
    add(g_lazy_used, used), add(g_lazy_used_cands, used_cands), add(g_lazy_put_off, put_off);
    add(g_lazy_flips, flips), add(g_lazy_tail, tail), add(g_lazy_settled, divided);
  }
};
// MILP_LP_PIVOT_MASK (CheckCounts::mask) and its test overrides (-1: the environment). Counted with the debug switch only.
std::atomic<int> g_mask_override{-1}, g_mask_debug_override{-1};
std::mutex g_mask_mutex;
pivotmask::Counts g_mask_counts;  // under the mutex
// MILP_LP_OPEN_LIST's test override (-1: the environment).
std::atomic<int> g_open_list_override{-1};
// MILP_LP_DUALS_BY_ROW (CheckCounts::duals_by_*, counted at =2 only) and its test override (-1: the environment).
std::atomic<long long> g_duals_by_row{0}, g_duals_by_col{0};
std::atomic<int> g_duals_by_row_override{-1};
// MILP_LP_REFUSED_BOUND (CheckCounts::open_*) and its test override (-1: the environment).
std::atomic<long long> g_open_refused{0}, g_open_unrepaired{0}, g_open_bounds{0}, g_open_unseen{0};
std::atomic<int> g_open_override{-1};
// MILP_FARKAS_STRICT (CheckCounts::strict_*) and its test override (-1: the environment).
std::atomic<long long> g_strict_rays{0}, g_strict_pivots{0}, g_strict_solves{0}, g_strict_proofs{0}, g_strict_points{0};
std::atomic<long long> g_strict_unproven{0}, g_strict_nodes{0}, g_strict_roots{0};
std::atomic<int> g_strict_override{-1};
// MILP_FARKAS_RECHECK (CheckCounts::recheck_*) and its test override (-1: the environment).
std::atomic<long long> g_recheck_rays{0}, g_recheck_proofs{0}, g_recheck_within{0};
std::atomic<long long> g_recheck_unlearned{0};
std::atomic<int> g_recheck_override{-1};
// MILP_LP_IMPLIED_PROP (CheckCounts::prop_*) and its test override (-1: the environment).
std::atomic<long long> g_prop_builds{0}, g_prop_rounds{0}, g_prop_bounds{0};
std::atomic<int> g_prop_override{-1};
// MILP_SAFE_HIDDEN (CheckCounts::hidden_*) and its test override (-1: the environment).
std::atomic<long long> g_hidden_fired{0}, g_hidden_below{0};
std::atomic<int> g_hidden_override{-1};
// MILP_LP_LAGR_RANGE (CheckCounts::lagr_*) and its test override (-1: the environment).
std::atomic<long long> g_lagr_terms{0}, g_lagr_none{0};
std::atomic<long long> g_lagr_cut_terms{0}, g_lagr_cut_builds{0}, g_lagr_cut_rounds{0};  // =2
std::atomic<int> g_lagr_override{-1};
// MILP_LP_CYCLE_EXIT (CheckCounts::cycle_exits) and its test override (-1: the environment).
std::atomic<long long> g_cycle_exits{0};
std::atomic<int> g_cycle_override{-1};
std::atomic<long long> g_primal_cycle_exits{0};  // MILP_PRIMAL_CYCLE_EXIT (CheckCounts::primal_cycle_exits)
// MILP_SAFE_OBJINT (CheckCounts::objint_*) and its test override (-1: the environment).
std::atomic<long long> g_objint_fired{0}, g_objint_below{0}, g_objint_round{0};
std::atomic<int> g_objint_override{-1};
// MILP_SAFE_CONTOBJ (CheckCounts::contobj_*) and its test override (-1: the environment).
std::atomic<long long> g_contobj_fired{0}, g_contobj_below{0}, g_contobj_round{0}, g_contobj_tight{0};
std::atomic<long long> g_contobj_coarse{0}, g_contobj_coarse_ok{0}, g_contobj_ray{0};
std::atomic<int> g_contobj_override{-1};
// MILP_LP_REFINE (CheckCounts::refine_*) and its test override (-1: the environment).
std::atomic<long long> g_refine_checked{0}, g_refine_applied{0}, g_refine_infeasible{0};
std::atomic<int> g_refine_override{-1};
// MILP_LP_REFINE_SKIP (CheckCounts::refine_small) and its test override (-1: the environment).
std::atomic<long long> g_refine_small{0};
std::atomic<int> g_refine_skip_override{-1};
// MILP_LP_DUALCOUNT_BLOCK and its test override (-1: the environment).
std::atomic<int> g_dualcount_block_override{-1};
// MILP_LP_REFINE_STEPS (CheckCounts::refine_again, ...) and its test override (-1: the environment).
std::atomic<long long> g_refine_again{0}, g_refine_third{0}, g_refine_steps{0}, g_refine_open{0}, g_refine_other{0};
std::atomic<int> g_refine_steps_override{-1};
// MILP_LP_SAFE_EXACT (CheckCounts::exact_*) and its test override (-1: the environment).
std::atomic<long long> g_exact_bounds{0}, g_exact_confirmed{0}, g_exact_unlearned{0}, g_exact_unfixed{0};
std::atomic<long long> g_exact_rays{0};
std::atomic<int> g_safe_exact_override{-1};
// MILP_RAY_INT_TOL (CheckCounts::ray_int_refused) and its test override (-1: the environment).
std::atomic<long long> g_ray_int_refused{0};
std::atomic<long long> g_stale_duals{0};  // CheckCounts::stale_duals
std::atomic<int> g_ray_int_override{-1};
// A ray that the integer columns' share of ray_tolerance refused (reached only with MILP_RAY_INT_TOL).
void count_ray_int_refused() {
  g_ray_int_refused.fetch_add(1, std::memory_order_relaxed);
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark ri");
}
// MILP_SAFE_OFFSET_TOL (CheckCounts::offset_*) and its test override (-1: the environment).
std::atomic<long long> g_offset_tests{0}, g_offset_exact{0}, g_offset_below{0};
std::atomic<int> g_safe_offset_override{-1};
// MILP_CUT_ROWTOL=128 (CheckCounts::carry_*).
std::atomic<long long> g_carry_stops{0}, g_carry_rays{0}, g_carry_rows{0}, g_carry_iterations{0};
// MILP_CARRY_WAIVE (CheckCounts::waive_*); the largest D waived.
std::atomic<long long> g_waive_bounds{0}, g_waive_lagr{0}, g_waive_charged{0};
std::atomic<double> g_waive_max{0.0};
constexpr char kUnverifiedProof[] = "unverified infeasibility proof";

// MILP_CUT_ROWTOL=128 (the default) with no relaxing part (1, 2..32): the lazy form (cut.hpp's cut_row_lazy, read
// here as the LP gets its first carry; a test sets the variable between solves).
bool carry_lazy_env() {
  const int k = cut_rowtol_env();
  return (k & 128) != 0 && (k & 63) == 0;
}
}  // namespace

int cut_rowtol_env() {
  const char* v = std::getenv("MILP_CUT_ROWTOL");
  return v && *v ? std::atoi(v) : 128;
}

bool DualSimplex::lu_border() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_LU_BORDER");
    return v && *v && *v != '0';
  }();
  const int o = g_lu_border_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_lu_border(int mode) { g_lu_border_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::cycle_exit_enabled() {
  static const bool env = lp_knob("MILP_LP_CYCLE_EXIT", 1.0) != 0.0;
  const int o = g_cycle_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_cycle_exit(int mode) { g_cycle_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::primal_cycle_exit_enabled() {
  static const bool env = lp_knob("MILP_PRIMAL_CYCLE_EXIT", 1.0) != 0.0;  // on by default since T-0672 (T-0666)
  return env;
}

bool DualSimplex::safe_objint_enabled() {
  // On by default since T-0490 (unset or empty: on; 0: off, T-0458's behaviour before).
  static const bool env = [] {
    const char* v = std::getenv("MILP_SAFE_OBJINT");
    return !(v && *v) || std::atof(v) != 0.0;
  }();
  const int o = g_objint_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_safe_objint(int mode) { g_objint_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::safe_contobj_enabled() {
  static const bool env = lp_knob("MILP_SAFE_CONTOBJ", 1.0) != 0.0;  // on by default since T-0896 (T-0776; 0: off)
  const int o = g_contobj_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_safe_contobj(int mode) { g_contobj_override.store(mode, std::memory_order_relaxed); }

double DualSimplex::closing_tol(double z) const {
  if (!(close_abs_ > 0.0)) return kInf;
  if (close_gap_) {  // MILP_SAFE_CONTOBJ
    const double a = std::abs(z), shown = std::abs(z + obj_offset_);
    const double m = std::max({close_abs_, close_rel_ * shown, close_prune_ * std::min(a, shown)});
    // A tenth of the claim, but never less than the absolute gap itself (T-0896) nor than z's own rounding.
    const double t = std::max({0.1 * m, close_abs_, 4.0 * std::numeric_limits<double>::epsilon() * a});
    if (!(t < kRangeTol * std::max(1.0, a))) return kInf;  // none where the old trust is no wider: |z| <= 1 among them
    g_contobj_tight.fetch_add(1, std::memory_order_relaxed);
    return t;
  }
  const double m = std::max(close_abs_, close_rel_ * std::abs(z));
  return m <= close_max_ ? 0.1 * m : kInf;
}

bool DualSimplex::refine_enabled() {
  static const bool env = lp_knob("MILP_LP_REFINE", 1.0) != 0.0;
  const int o = g_refine_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_refine(int mode) { g_refine_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::refine_steps() {
  static const int env = std::max(0, static_cast<int>(lp_knob("MILP_LP_REFINE_STEPS", 4.0)));  // T-0846, T-0938
  const int o = g_refine_steps_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_refine_steps(int steps) { g_refine_steps_override.store(steps, std::memory_order_relaxed); }

int DualSimplex::refine_skip() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_REFINE_SKIP", 0.0));
  const int o = g_refine_skip_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_refine_skip(int mode) { g_refine_skip_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::dualcount_block() {
  static const bool env = lp_knob("MILP_LP_DUALCOUNT_BLOCK", 1.0) != 0.0;  // T-1392, T-1422
  const int o = g_dualcount_block_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_dualcount_block(int mode) { g_dualcount_block_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::safe_exact_mode() {
  // 1 by default since T-0530, with MILP_RAY_INT_TOL (2 from T-0526 to then, 1 from T-0507 to T-0526); any value
  // other than 0 and 2 is 1.
  static const int env = [] {
    const double v = lp_knob("MILP_LP_SAFE_EXACT", 1.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_safe_exact_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o == 0 ? 0 : o == 2 ? 2 : 1;
}

bool DualSimplex::safe_exact_enabled() { return safe_exact_mode() != 0; }

bool DualSimplex::safe_exact_rays() { return safe_exact_mode() == 1; }

void DualSimplex::set_safe_exact(int mode) { g_safe_exact_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::ray_int_tol_enabled() {
  static const bool env = lp_knob("MILP_RAY_INT_TOL", 1.0) != 0.0;  // on by default since T-0530 (T-0524)
  const int o = g_ray_int_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_ray_int_tol(int mode) { g_ray_int_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::safe_offset_tol_enabled() {
  static const bool env = lp_knob("MILP_SAFE_OFFSET_TOL", 0.0) != 0.0;  // off by default (T-0145)
  const int o = g_safe_offset_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_safe_offset_tol(int mode) { g_safe_offset_override.store(mode, std::memory_order_relaxed); }

namespace {

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

}  // namespace

bool DualSimplex::cycle_sample(CycleWatch& w, long long flags) {
  CycleState& s = w.saved;
  const double dens[4] = {dens_rho_, dens_col_, dens_tau_, dens_flip_};
  const double cut = cut_obj_ok_ ? cut_obj_ : 0.0;  // not read until recomputed otherwise
  if (w.have) {
    ++w.lam;
    // Bits, not values: -0.0 and 0.0 are different states here (a sign can choose a branch later).
    if (s.flags == flags && std::memcmp(s.dens, dens, sizeof dens) == 0 &&
        std::memcmp(&s.cut_obj, &cut, sizeof cut) == 0 && same_bits(s.basic, basic_) && same_bits(s.x, x_) &&
        same_bits(s.d, d_) && same_bits(s.status, status_) && same_bits(s.move, move_) &&
        same_bits(s.wcost, wcost_) && same_bits(s.wlb, wlb_) && same_bits(s.wub, wub_)) {
      // Back to the saved state: the next match of a cycle comes the same number of samples later.
      if (w.hits > 0 && w.lam != w.period) w.hits = 0;
      w.period = w.lam;
      w.lam = 0;
      return ++w.hits >= kCycleConfirm;
    }
    if (w.lam < w.power) return false;
    w.power *= 2;
    w.lam = 0;
    w.hits = 0;
  }
  // Brent's tortoise moves to this sample: the samples at 1, 2, 4, 8, ... past the first (a copy each, so the
  // copies cost as much as the comparisons in all).
  w.have = true;
  s.basic = basic_;
  s.status = status_;
  s.x = x_;
  s.d = d_;
  s.wcost = wcost_;
  s.wlb = wlb_;
  s.wub = wub_;
  s.move = move_;
  std::memcpy(s.dens, dens, sizeof dens);
  s.cut_obj = cut;
  s.flags = flags;
  return false;
}

bool DualSimplex::cutoff_inc_default() {
  static const bool on = [] {
    const char* v = std::getenv("MILP_CUTOFF_INC");
    return v && *v && v[0] != '0';
  }();
  return on;
}

LpStatus DualSimplex::cutoff_stop(double lagrangian) {
  cutoff_lagr_ = lagrangian;
  g_cut_stops.fetch_add(1, std::memory_order_relaxed);
  g_cut_stop_iterations.fetch_add(total_iterations_ - iter_start_, std::memory_order_relaxed);
  return LpStatus::CutoffReached;
}

void DualSimplex::load(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                       const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                       const std::vector<double>& row_ub) {
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  floor_rejected_.clear();
  n_ = A.num_major;
  m_ = A.num_minor;
  carry_.clear();
  wide_.clear();
  carry_lazy_ = carry_wide_ = carry_stop_ = false;
  unscaled_ = false;
  cscale_.clear();
  at_view_ = a_view_ = SparseMatrix();
  cscale_mode_ = col_scale_mode();
  cscale_due_ = cscale_mode_ != 0;  // at the first solve: the integer columns are told after load()
  cscale_tiny_ = cscale_chosen_ = false;
  // Geometric row scaling by powers of two (exact; makes badly scaled rows tractable). The rows are kept scaled
  // only: an unscaled entry is the scaled one times 1 / rscale_ (row_unscale), exactly.
  At_ = A.transpose();
  masks_.clear();
  rscale_.assign(m_, 1.0);
  static const bool no_scale = std::getenv("MILP_NO_LP_SCALING") != nullptr;
  if (!no_scale) {
    for (Index i = 0; i < m_; ++i) {
      compute_row_scale(i, At_.index.data() + At_.begin(i), At_.value.data() + At_.begin(i), At_.end(i) - At_.begin(i));
      const double rs = rscale_[i];
      for (Index p = At_.begin(i); p < At_.end(i); ++p) At_.value[p] *= rs;
    }
  }
  A_ = A;
  a_sorted_ = true;
  for (Index j = 0; j < n_; ++j) {
    for (Index p = A_.begin(j); p < A_.end(j); ++p) {
      A_.value[p] *= rscale_[A_.index[p]];
      a_sorted_ = a_sorted_ && (p == A_.begin(j) || A_.index[p - 1] < A_.index[p]);
    }
  }
  const Index N = n_ + m_;
  cost_.assign(N, 0.0);
  lb_.resize(N);
  ub_.resize(N);
  for (Index j = 0; j < n_; ++j) {
    cost_[j] = cost[j];
    lb_[j] = col_lb[j];
    ub_[j] = col_ub[j];
  }
  ftol_.assign(N, 1.0);
  dftol_.assign(N, 1.0);
  for (Index i = 0; i < m_; ++i) {
    lb_[n_ + i] = -row_ub[i] * rscale_[i];
    ub_[n_ + i] = -row_lb[i] * rscale_[i];
    ftol_[n_ + i] = std::min(1.0, rscale_[i]);
    dftol_[n_ + i] = dual_tol_factor(rscale_[i]);
  }
  wcost_ = cost_;
  wlb_ = lb_;
  wub_ = ub_;
  x_.assign(N, 0.0);
  d_.assign(N, 0.0);
  arow_.assign(N, 0.0);
  arow_mark_.assign(N, 0);
  arow_count_ = 0;
  rho_.resize(m_);
  alpha_.resize(m_);
  tau_.resize(m_);
  flipcol_.resize(m_);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  perturb_rand_.resize(n_);
  for (double& r : perturb_rand_) r = unif(rng_);
  compute_pert_scale();
  reset_basis();
}

void DualSimplex::compute_row_scale(Index i, const Index* idx, const double* val, Index len) {
  (void)idx;
  double mx = 0.0;
  for (Index k = 0; k < len; ++k) mx = std::max(mx, std::abs(val[k]));
  // Entries below 1e-9 of the row's largest do not count as its smallest (HiGHS drops entries below 1e-9 when
  // it loads a model): var-smallemery-m6j6's row id5828 has 8.9e-16 next to 106.75, which scaled the row by 2^22,
  // so the 1e-7 dual tolerance on its logical let a reduced cost of 0.138 (unscaled) pass, and the root LP
  // stopped at -139.80 instead of -156.06 (a wrong OPTIMAL claim at -141.53, optimum -149.38).
  double mn = kInf;
  for (Index k = 0; k < len; ++k) {
    const double a = std::abs(val[k]);
    if (a > 1e-9 * mx) mn = std::min(mn, a);
  }
  rscale_[i] = mx > 0.0 ? std::ldexp(1.0, -static_cast<int>(std::lround(std::log2(std::sqrt(mx * mn))))) : 1.0;
}

bool DualSimplex::scale_columns() {
  cscale_due_ = false;
  const bool again = cscale_chosen_;
  cscale_chosen_ = true;
  g_col_scale_again.fetch_add(again, std::memory_order_relaxed);
  constexpr int kMaxExp = 200;  // what a scaled cost (c_j s_j) may gain without coming near the overflow
  constexpr double kNormal = std::numeric_limits<double>::min();
  // The size of an entry is judged against its row's largest one, not by itself: the row's scale is a geometric mean and
  // splits a wide row's range between its large and its small entries (T-0694's #16984: [2^8, 2^-15.7] is [2^12, 2^-12]
  // scaled). The scale brings the column's largest row-scaled entry to about 1 and not further, to its row's largest one:
  // the dual tolerance holds for d_j s_j, so each factor of two in s_j lets smaller reduced costs of the model in, down to
  // rounding (#154 with the relative floor: d = -2.1e-14 entered with s_j = 2^23, not with 2^12, and the optimum was lost).
  //
  // Judged on the model's own columns, not on x'_j: after add_rows and remove_rows some columns may be scaled already, and
  // a scaled column does not look tiny. Only what differs from the scales in force is moved, so that remove_rows keeps the
  // factor and the weights where the choice is the old one.
  const SparseMatrix &R = scaled_row_matrix(), &C = scaled_col_matrix();
  std::vector<double> row_max(m_, 0.0);
  cscale_tiny_ = false;
  for (Index i = 0; i < m_; ++i) cscale_tiny_ |= tiny_entry(R.value.data() + R.begin(i), R.end(i) - R.begin(i), &row_max[i]);
  std::vector<double> s;
  for (Index j = 0; j < n_; ++j) {
    if (cscale_mode_ != 2 && int_col(j)) continue;
    double mx = 0.0;
    bool tiny = true;
    for (Index p = C.begin(j); p < C.end(j) && tiny; ++p) {
      const double a = std::abs(C.value[p]);
      if (a == 0.0) continue;
      tiny = a < kColTiny * row_max[C.index[p]] && a >= kNormal;
      mx = std::max(mx, a);
    }
    if (!tiny || mx == 0.0) continue;
    const double sj = std::ldexp(1.0, std::min(kMaxExp, -static_cast<int>(std::lround(std::log2(mx)))));
    if (sj <= 1.0) continue;
    // Exact, or the column stays: a bound over s_j below the normal range loses bits.
    const auto lost = [&](double v) { return v != 0.0 && std::abs(v / sj) < kNormal; };
    if (lost(col_lower(j)) || lost(col_upper(j)) || !is_finite(std::abs(cost_[j] / col_scale(j)) * sj)) continue;
    if (s.empty()) s.assign(n_, 1.0);
    s[j] = sj;
  }
  if (s.empty()) {
    const bool off = again && !cscale_.empty();
    g_col_scale_moved.fetch_add(off, std::memory_order_relaxed);
    unscale_columns();
    return off;
  }
  std::vector<double> f(n_);  // from the scales in force (none after load()) to s
  long long count = 0, ints = 0;
  bool moved = false;
  for (Index j = 0; j < n_; ++j) {
    f[j] = s[j] / col_scale(j);
    moved = moved || f[j] != 1.0;
    if (s[j] != 1.0 && col_scale(j) == 1.0) ++count, ints += int_col(j);
  }
  if (!moved) return false;
  g_col_scale_moved.fetch_add(again, std::memory_order_relaxed);
  move_columns(f);
  cscale_ = std::move(s);
  make_col_views();
  if (count == 0) return again;
  g_col_scale_lps.fetch_add(1, std::memory_order_relaxed);
  g_col_scale_cols.fetch_add(count, std::memory_order_relaxed);
  g_col_scale_int_cols.fetch_add(ints, std::memory_order_relaxed);
  return again;
}

bool DualSimplex::tiny_entry(const double* val, Index len, double* row_max) {
  double mx = 0.0, mn = kInf;
  for (Index k = 0; k < len; ++k) {
    const double a = std::abs(val[k]);
    mx = std::max(mx, a);
    if (a != 0.0) mn = std::min(mn, a);
  }
  *row_max = mx;
  return mn < kColTiny * mx;
}

void DualSimplex::unscale_columns() {
  if (cscale_.empty()) return;
  std::vector<double> f(n_);
  for (Index j = 0; j < n_; ++j) f[j] = 1.0 / cscale_[j];
  move_columns(f);
  cscale_.clear();
  at_view_ = a_view_ = SparseMatrix();
}

void DualSimplex::move_columns(const std::vector<double>& f) {
  for (Index j = 0; j < n_; ++j) {
    const double s = f[j];
    if (s == 1.0) continue;
    for (Index p = A_.begin(j); p < A_.end(j); ++p) A_.value[p] *= s;
    cost_[j] *= s, wcost_[j] *= s, d_[j] *= s;
    lb_[j] /= s, ub_[j] /= s, wlb_[j] /= s, wub_[j] /= s, x_[j] /= s;
    ftol_[j] /= s;  // the model's tolerance on x_j
    // The cost scale of the perturbation (pert_scale_) stays the model's: with a scaled cost of 2^60 in it every other
    // column's perturbation would be large.
    if (!pert_col_.empty()) pert_col_[j] = pert_col(j);
  }
  for (Index p = 0; p < At_.nnz(); ++p) At_.value[p] *= f[At_.index[p]];
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  floor_rejected_.clear();
  range_reject_sig_ = 0;
  implied_q_ = -1;
  unb_held_.clear();
  set_basis(get_basis());  // the factor, the values and the steepest-edge weights go with the scales
  add_work(2 * static_cast<long long>(A_.nnz()) + n_ + m_);
}

void DualSimplex::make_col_views() {
  at_view_ = At_;
  a_view_ = A_;
  for (Index p = 0; p < at_view_.nnz(); ++p) at_view_.value[p] /= cscale_[at_view_.index[p]];
  for (Index j = 0; j < n_; ++j) {
    for (Index p = a_view_.begin(j); p < a_view_.end(j); ++p) a_view_.value[p] /= cscale_[j];
  }
}

const double* DualSimplex::x() const {
  xout_.assign(x_.begin(), x_.end());
  if (!cscale_.empty()) [[unlikely]] {
    for (Index j = 0; j < n_; ++j) xout_[j] *= cscale_[j];
  }
  for (Index i = 0; i < m_; ++i) xout_[n_ + i] /= rscale_[i];
  return xout_.data();
}

void DualSimplex::reset_basis() {
  const Index N = n_ + m_;
  rr_col_.clear();
  masks_.basis_changed();
  status_.assign(N, VarStatus::AtLower);
  basic_.resize(m_);
  for (Index i = 0; i < m_; ++i) {
    basic_[i] = n_ + i;
    status_[n_ + i] = VarStatus::Basic;
  }
  for (Index j = 0; j < n_; ++j) place_nonbasic(j);
  dse_.assign(m_, 1.0);
  dse_ok_ = true;  // exact for the slack basis
  dse_new_.clear();
  has_factor_ = false;
  values_ok_ = false;
  moves_.clear();
}

void DualSimplex::set_basis(const Basis& b) {
  const Index N = n_ + m_;
  if (static_cast<Index>(b.status.size()) != N) {
    reset_basis();
    return;
  }
  Index nb = 0;
  for (VarStatus s : b.status) nb += s == VarStatus::Basic;
  if (nb != m_) {
    reset_basis();
    return;
  }
  // DSE weights belong to the basis (||e_p B^-1||^2 for position p): a new basis gets exact weights,
  // computed at the next solve (one unit btran per row, as HiGHS). Unit weights made the warm starts
  // of nodes taken from the queue (a parent's basis, other rows) 3-10x longer than plunge steps
  // (roll3000: ~2300 iterations per such node LP with tableau cuts, 210 with exact weights).
  // MILP_LP_DSE_KEEP: 0 unit weights; 1 keep the weights of variables basic before and after;
  // 2 exact (default); 3 / 4 exact for the rows primal infeasible at the start only, kept / unit
  // weights for the others (cheaper, but 2-3x the iterations of 2 on roll3000).
  static const int keep = [] {
    const char* v = std::getenv("MILP_LP_DSE_KEEP");
    return v ? std::atoi(v) : 2;
  }();
  std::vector<double>& old_w = renum_dse_;
  if ((keep == 1 || keep == 3) && static_cast<Index>(dse_.size()) == m_ && static_cast<Index>(basic_.size()) == m_ &&
      static_cast<Index>(status_.size()) == N) {
    old_w.assign(N, 0.0);
    for (Index q = 0; q < m_; ++q) {
      if (basic_[q] >= 0 && basic_[q] < N) old_w[basic_[q]] = dse_[q];
    }
  } else {
    old_w.clear();
  }
  rr_col_.clear();
  masks_.basis_changed();
  status_ = b.status;
  Index p = 0;
  for (Index j = 0; j < N; ++j) {
    if (status_[j] == VarStatus::Basic) basic_[p++] = j;
  }
  for (Index j = 0; j < N; ++j) place_nonbasic(j);
  dse_.assign(m_, 1.0);
  dse_new_.clear();
  if (!old_w.empty()) {
    for (Index q = 0; q < m_; ++q) {
      if (old_w[basic_[q]] > 0.0) dse_[q] = old_w[basic_[q]];
    }
  }
  dse_exact_ = keep >= 2 ? keep : 0;
  dse_ok_ = false;
  has_factor_ = false;
  values_ok_ = false;
  moves_.clear();
}

void DualSimplex::save_state(State& s) const {
  s.status = status_;
  s.basic = basic_;
  s.dse = dse_;
  s.dse_ok = dse_ok_ && dse_exact_ == 0 && dse_new_.empty();
  s.unscaled = unscaled_;
  s.col_scale = cscale_;
  s.has_factor = has_factor_ && lu_.dim() == m_;  // rows added since (MILP_LU_BORDER) are not in the factor yet
  if (s.has_factor) s.lu = lu_;
  s.has_values = values_ok_ && moves_.empty();
  if (s.has_values) {
    s.x = x_;
    s.d = d_;
  }
}

void DualSimplex::restore_state(const State& s) {
  if (s.unscaled != unscaled_ || s.col_scale != cscale_) [[unlikely]] {
    // Saved under other row scales (MILP_LP_RAY_VERIFY's retry came in between) or other column scales
    // (MILP_LP_COL_SCALE): the factor, the values and the weights are not this matrix's. The basis is.
    set_basis(Basis{s.status});
    return;
  }
  rr_col_.clear();
  masks_.basis_changed();
  status_ = s.status;
  basic_ = s.basic;
  dse_ = s.dse;
  dse_ok_ = s.dse_ok;
  dse_new_.clear();
  has_factor_ = s.has_factor;
  if (has_factor_) lu_ = s.lu;
  moves_.clear();
  values_ok_ = s.has_values && has_factor_ && s.x.size() == x_.size();
  if (values_ok_) {
    x_ = s.x;
    d_ = s.d;
  }
  // Bounds may have changed since the state was saved (and a phase 1 may
  // have left working bounds behind).
  wlb_ = lb_;
  wub_ = ub_;
  for (Index j = 0; j < n_ + m_; ++j) {
    if (status_[j] == VarStatus::Basic) continue;
    const double old = x_[j];
    place_nonbasic(j);
    note_move(j, old);
  }
}

void DualSimplex::note_move(Index j, double old_x) {
  if (!values_ok_ || x_[j] == old_x) return;
  if (static_cast<Index>(moves_.size()) > 16 + m_ / 8) {
    values_ok_ = false;  // many moves: recompute from scratch instead
    moves_.clear();
    return;
  }
  moves_.emplace_back(j, x_[j] - old_x);
}

void DualSimplex::apply_moves() {
  // x_B -= B^{-1} sum_j a_j delta_j
  if (moves_.empty()) return;
  std::vector<double>& v = alpha_.dense;
  alpha_.clear();
  for (auto [j, delta] : moves_) {
    if (j < n_) {
      for (Index p = A_.begin(j); p < A_.end(j); ++p) v[A_.index[p]] += A_.value[p] * delta;
    } else {
      v[j - n_] += delta;
    }
  }
  moves_.clear();
  lu_.ftran(v);
  for (Index p = 0; p < m_; ++p) x_[basic_[p]] -= v[p];
  std::fill(v.begin(), v.end(), 0.0);
}

Basis DualSimplex::get_basis() const { return Basis{status_}; }

void DualSimplex::set_col_bounds(Index j, double lb, double ub) {
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  if (!cscale_.empty()) [[unlikely]]
    lb /= cscale_[j], ub /= cscale_[j];
  lb_[j] = wlb_[j] = lb;
  ub_[j] = wub_[j] = ub;
  const double old = x_[j];
  place_nonbasic(j);
  if (status_[j] != VarStatus::Basic) note_move(j, old);
}

void DualSimplex::set_row_bounds(Index i, double lb, double ub) {
  const Index j = n_ + i;
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  if (!carry_.empty() && carry_[i] < 0.0) carry_[i] = -carry_[i];  // a widened row: tight at its new sides
  lb_[j] = wlb_[j] = -ub * rscale_[i];
  ub_[j] = wub_[j] = -lb * rscale_[i];
  const double old = x_[j];
  place_nonbasic(j);
  if (status_[j] != VarStatus::Basic) note_move(j, old);
}

void DualSimplex::place_nonbasic(Index j) {
  VarStatus& s = status_[j];
  if (s == VarStatus::Basic) return;
  const double l = wlb_[j], u = wub_[j];
  if (l == u) {
    s = VarStatus::AtLower;
    x_[j] = l;
  } else if (s == VarStatus::AtUpper && is_finite(u)) {
    x_[j] = u;
  } else if (is_finite(l)) {
    s = VarStatus::AtLower;
    x_[j] = l;
  } else if (is_finite(u)) {
    s = VarStatus::AtUpper;
    x_[j] = u;
  } else {
    s = VarStatus::AtZero;
    x_[j] = 0.0;
  }
}

void DualSimplex::place_all_nonbasic() {
  // place_nonbasic for every variable, with selects instead of branches (whether a variable is basic is
  // unpredictable; T-0066). A basic one keeps its status and value; the others get place_nonbasic's.
  VarStatus* sv = status_.data();
  double* xv = x_.data();
  const double* lv = wlb_.data();
  const double* uv = wub_.data();
  for (Index j = 0; j < n_ + m_; ++j) {
    const VarStatus s = sv[j];
    const double l = lv[j], u = uv[j];
    const bool fixed = l == u, fl = is_finite(l), fu = is_finite(u);
    const bool at_u = (!fixed) & (((s == VarStatus::AtUpper) & fu) | ((!fl) & fu));
    const bool at_l = (!at_u) & (fixed | fl);
    const VarStatus ns = at_u ? VarStatus::AtUpper : at_l ? VarStatus::AtLower : VarStatus::AtZero;
    const double nx = at_u ? u : at_l ? l : 0.0;
    const bool basic = s == VarStatus::Basic;
    sv[j] = basic ? s : ns;
    xv[j] = pick(basic, xv[j], nx);
  }
}

void DualSimplex::place_by_dual(Index j) {
  if (status_[j] == VarStatus::Basic) return;
  const double l = wlb_[j], u = wub_[j];
  if (is_finite(l) && is_finite(u)) {
    if (d_[j] >= 0.0 || l == u) {
      status_[j] = VarStatus::AtLower;
      x_[j] = l;
    } else {
      status_[j] = VarStatus::AtUpper;
      x_[j] = u;
    }
  } else {
    place_nonbasic(j);
  }
}

void DualSimplex::column(Index j, HVector& v) const {
  v.clear();
  if (j < n_) {
    for (Index p = A_.begin(j); p < A_.end(j); ++p) {
      v.dense[A_.index[p]] = A_.value[p];
      v.nz[v.count++] = A_.index[p];
    }
  } else {
    v.dense[j - n_] = 1.0;
    v.nz[v.count++] = j - n_;
  }
}

void DualSimplex::unit_btran(Index r, bool keep_row_eta) {
  rho_.clear();
  rho_.dense[r] = 1.0;
  rho_.nz[rho_.count++] = r;
  lu_.btran(rho_, dens_rho_, keep_row_eta);
}

bool DualSimplex::dse_new_check() {
  static const bool on = [] {
    const char* e = std::getenv("MILP_DEBUG_DSE_NEW");
    return e && *e && *e != '0';
  }();
  return on;
}

void DualSimplex::dse_new_compare(const Index* ps, Index k, double* w) {
  struct Count {
    std::atomic<long long> rows{0}, solves{0};
    ~Count() {
      std::fprintf(stderr, "MILP_DEBUG_DSE_NEW: %lld weights in %lld solves, joint and single btrans identical\n",
                   rows.load(), solves.load());
    }
  };
  static Count count;
  if (k == 0) return;
  std::vector<uint64_t> h(k);
  std::vector<Index> c(k);
  lu_.btran_unit_weights(ps, k, w, &rho_, h.data(), c.data());
  const HVector last = rho_;
  for (Index i = 0; i < k; ++i) {
    unit_btran(ps[i]);
    double s = 0.0;
    for (Index e = 0; e < rho_.count; ++e) s += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
    Index cs = 0;
    const uint64_t hs = lptrace::hvec(rho_, &cs);
    if (std::bit_cast<uint64_t>(s) != std::bit_cast<uint64_t>(w[i]) || hs != h[i] || cs != c[i]) {
      std::fprintf(stderr,
                   "MILP_DEBUG_DSE_NEW: row %d of %d (position %d, m %d): weight %.17g (single) vs %.17g (joint), "
                   "entries %d vs %d, hash %016llx vs %016llx\n",
                   static_cast<int>(i), static_cast<int>(k), static_cast<int>(ps[i]), static_cast<int>(m_), s, w[i],
                   static_cast<int>(cs), static_cast<int>(c[i]), static_cast<unsigned long long>(hs),
                   static_cast<unsigned long long>(h[i]));
      std::abort();
    }
  }
  bool same = last.count == rho_.count && last.dense.size() == rho_.dense.size() &&
              std::equal(last.nz.begin(), last.nz.begin() + last.count, rho_.nz.begin());
  for (size_t i = 0; same && i < last.dense.size(); ++i)
    same = std::bit_cast<uint64_t>(last.dense[i]) == std::bit_cast<uint64_t>(rho_.dense[i]);
  if (!same) {
    std::fprintf(stderr, "MILP_DEBUG_DSE_NEW: the last row's result (rho_) differs (count %d vs %d, m %d)\n",
                 static_cast<int>(rho_.count), static_cast<int>(last.count), static_cast<int>(m_));
    std::abort();
  }
  count.rows.fetch_add(k, std::memory_order_relaxed);
  count.solves.fetch_add(1, std::memory_order_relaxed);
}

bool DualSimplex::refactor(bool renumber, bool keep_singular) {
  g_refactors.fetch_add(1, std::memory_order_relaxed);
  ++refactors_;
  if (has_factor_ && lu_.edits() > 0) {
    g_edited_refactors.fetch_add(1, std::memory_order_relaxed);
    if (lu_.num_updates() == 0) g_edited_refactors_unupdated.fetch_add(1, std::memory_order_relaxed);
  }
  std::vector<Index>&start = fac_start_, &index = fac_index_;
  std::vector<double>& value = fac_value_;
  start.resize(m_ + 1);
  start[0] = 0;
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    start[p + 1] = start[p] + (j < n_ ? A_.end(j) - A_.begin(j) : 1);
  }
  index.resize(start[m_]);
  value.resize(start[m_]);
  {
    Index* ix = index.data();
    double* vx = value.data();
    const Index* ai = A_.index.data();
    const double* av = A_.value.data();
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p], q = start[p];
      if (j < n_) {
        // Columns are short (a few entries): copied in place, not by two library calls each (T-0066).
        const Index b = A_.begin(j), len = A_.end(j) - b;
        if (len > 16) {
          std::copy_n(ai + b, len, ix + q);
          std::copy_n(av + b, len, vx + q);
        } else {
          for (Index k = 0; k < len; ++k) ix[q + k] = ai[b + k], vx[q + k] = av[b + k];
        }
      } else {
        ix[q] = j - n_;
        vx[q] = 1.0;
      }
    }
  }
  std::vector<std::pair<Index, Index>>& replaced = fac_replaced_;
  lu_.factorize(m_, start, index, value, &replaced);
  if (keep_singular && !replaced.empty()) {  // the factor is of another basis than this one
    has_factor_ = false;
    add_work(refactor_work());
    return false;
  }
  if (!replaced.empty()) values_ok_ = false, moves_.clear(), masks_.basis_changed();
  for (auto [p, row] : replaced) {
    const Index jold = basic_[p];
    status_[jold] = VarStatus::AtLower;
    place_nonbasic(jold);
    basic_[p] = n_ + row;
    status_[n_ + row] = VarStatus::Basic;
    dse_[p] = 1.0;
    dse_ok_ = false;
  }
  if (renumber) {
    // Position p becomes the column pivoted in row p: ftran/btran results need no permutation.
    lu_.renumber_positions(renum_old_);
    bool identity = true;
    for (Index p = 0; p < m_ && identity; ++p) identity = renum_old_[p] == p;
    if (!identity) {
      std::vector<Index>& nb = renum_new_;
      nb.resize(m_);
      renum_dse_.resize(m_);
      for (Index p = 0; p < m_; ++p) {
        nb[p] = basic_[renum_old_[p]];
        renum_dse_[p] = dse_[renum_old_[p]];
      }
      basic_.swap(nb);
      dse_.swap(renum_dse_);
      if (!dse_new_.empty()) {
        for (Index p = 0; p < m_; ++p) nb[renum_old_[p]] = p;  // old position -> new
        for (Index& p : dse_new_)
          if (p < m_) p = nb[p];
      }
      infeas_dirty_ = true;
    }
  }
  has_factor_ = true;
  add_work(refactor_work());
  return replaced.empty();
}

long long DualSimplex::refactor_work() const {
  return factor_charge(kWorkRefactorBasis * static_cast<long long>(fac_index_.size()) +
                           kWorkRefactorFactor * lu_.factor_nnz() + m_,
                       lu_);
}

long long DualSimplex::factor_charge(long long usual, const LuFactor& lu) {
  const long long done = lu.row_index_work();
  if (done == 0) [[likely]] return usual;
  g_row_index_refactors.fetch_add(1, std::memory_order_relaxed);
  if (done <= kFactorOver * usual) return usual;
  g_row_index_charged.fetch_add(1, std::memory_order_relaxed);
  g_row_index_extra.fetch_add(done - usual, std::memory_order_relaxed);
  return done;
}

void DualSimplex::count_iteration_work(Index rho_count, Index col_count) {
  // A solve that ends with c nonzeros reaches about c average factor columns, at most the whole factor.
  const long long F = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
  const long long per = F / std::max<Index>(1, m_) + 1;
  auto solve = [&](Index c) { return std::min(F, kWorkSolve * per * c) + c; };
  const long long row = static_cast<long long>(rho_count) * (A_.nnz() / std::max<Index>(1, m_) + 1);
  add_work(kWorkRows * m_ + kWorkPivotRow * (std::min<long long>(row, A_.nnz()) + arow_all_) + solve(rho_count) +
           2 * solve(col_count));
}

void DualSimplex::rebuild_infeasible(double ptol) {
  infeas_pos_.assign(m_, -1);
  infeas_list_.clear();
  // The basic variables' working bounds and tolerances by basis position (valid with the list): the loops over
  // positions read them in order instead of four arrays indexed by the variable.
  bbd_.resize(m_);
  infeas_flat_ = infeas_stale_ = false;
  // One pass (T-0066): a position's membership depends on its own bounds only, and the list starts empty, so the
  // infeasible positions are appended in order, as update_infeasible_at would; then the blocks it would have
  // appended (one per kScoreBlock entries, each 0.0 and dirty).
  const double* xv = x_.data();
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    set_bbd(p, wlb_[j], wub_[j], ptol * ftol_[j]);
    const double v = xv[j];
    if (v < bbd_[p].lo_t || v > bbd_[p].up_t) {
      infeas_pos_[p] = static_cast<Index>(infeas_list_.size());
      infeas_list_.push_back(p);
    }
  }
  const size_t nb = (infeas_list_.size() + kScoreBlock - 1) >> kScoreShift;
  infeas_bmax_.assign(nb, 0.0);
  infeas_bdirty_.assign(nb, 1);
  infeas_dirty_ = false;
}

// Position p's membership in the list; the block of an entry that enters, leaves, moves or stays is marked for
// the pricing pass. To be called after every change of the basic variable's value, its bounds or dse_[p] while
// the list is valid.
void DualSimplex::update_infeasible(Index p, double) { update_infeasible_at(p, x_[basic_[p]]); }

// The ratio test's candidates from the pivot row (in its order): nonbasic, not fixed, |alpha| >= 1e-9, and moving
// away from their bound helps (at lower: s alpha < 0, at upper: s alpha > 0, free: either); their ratios, and the
// Harris bound of the first group (the smallest ratio relaxed by dtol) in theta0. Returns their number.
//
// The dual loop's own work per iteration, results bit-identical to the loop inline in dual_loop with a branch per
// test (T-0058): one branch-free pass stores every entry and advances the count by whether it is a candidate (which
// is unpredictable: 17% of dano3_5's node LP was this loop), then the divisions run on the candidates only. The
// relaxed ratio is >= the ratio (dtol >= 0 and rounding is monotone), so a ratio at or above theta0 cannot lower it
// and its second division is skipped. A function of its own: inside dual_loop the loop's pointers lived on the
// stack.
//
// left (MILP_LP_LAZY_HARRIS, else nullptr): divisions may be put off (lazy_ratio.hpp); their number is added to *left,
// and theta0 is the same. The records past the first group are then to be settled before anything reads their ratios.
size_t DualSimplex::ratio_candidates(double s, double dtol, double& theta0, size_t* left) {
  const Index* anz = arow_nz_.data();
  const double* ar = arow_.data();
  const int8_t* mvv = move_.data();
  const double* dv = d_.data();
  Candidate* cd = cands_.data();
  const Index cnt = arow_count_;
  const double ms = -s;
  size_t nc = 0;
  for (Index t = 0; t < cnt; ++t) {
    const Index j = anz[t];
    const int mv = mvv[j];
    const double a = ar[j];
    const double dj = dv[j];
    const bool fr = mv == 2;
    const double aa = fr ? std::abs(a) : ms * mv * a;
    const double dj_eff = fr ? 0.0 : mv * dj;
    const bool keep = (mv != 0) & !(aa < 1e-9);
    cd[nc] = {j, dj_eff, aa};  // the ratio field holds dj_eff until the second pass
    nc += keep;
  }
  double th = theta0;
  const bool all = dtol < 0.0;  // no skipping then (the relaxed ratio could be below the ratio)
  if (kHarrisSigned) {
    // MILP_LP_HARRIS_SIGNED: a wrong-sign d_j tightens the Harris bound (as HiGHS), so it cannot drift further
    // than the tolerance below zero. max(dj_eff + dtol, 0) / aa >= max(dj_eff, 0) / aa as well.
    for (size_t t = 0; t < nc; ++t) {
      const double dj_eff = cd[t].ratio, aa = cd[t].abs_alpha;
      const double ratio = std::max(dj_eff, 0.0) / aa;
      cd[t].ratio = ratio;
      if (ratio < th || all) th = std::min(th, std::max(dj_eff + dtol, 0.0) / aa);
    }
  } else if (left && lazyratio::applies(dtol, nc)) {
    th = lazyratio::first_pass(cd, nc, dtol, th, left);
  } else {
    for (size_t t = 0; t < nc; ++t) {
      const double aa = cd[t].abs_alpha;
      const double ratio = std::max(cd[t].ratio, 0.0) / aa;
      cd[t].ratio = ratio;
      if (ratio < th || all) th = std::min(th, ratio + dtol / aa);
    }
  }
  theta0 = th;
  return nc;
}

// MILP_DEBUG_LP_LAZY=2: the ratio test with its divisions put off against the ordinary one, record by record, at the
// three places where the two can part. Everything after them is a function of the records compared, so a run that ends
// had the same groups, flips and entering columns in the same order.
//   Start: the ordinary candidates and their bound, kept; called before ratio_candidates, which then runs again.
//   Group: cands_ is partitioned, [0, g_end) is the first group. The ordinary records are partitioned the same way: the
//          same columns in the same places, the group's records equal bit for bit, no record of it still marked.
//   Tail:  the first group flipped and the rest is settled: every record equal bit for bit.
void DualSimplex::check_lazy_ratio(LazyCheck stage, double s, double dtol, double theta0, size_t nc, size_t g_end) {
  static thread_local std::vector<Candidate> ref;
  static thread_local double ref_theta = 0.0;
  static thread_local size_t ref_nc = 0;
  if (stage == LazyCheck::Start) {
    ref_theta = kInf;
    ref_nc = ratio_candidates(s, dtol, ref_theta, nullptr);
    ref.assign(cands_.begin(), cands_.begin() + static_cast<std::ptrdiff_t>(ref_nc));
    return;
  }
  const auto differ = [&](const char* what, size_t t) {
    std::fprintf(stderr, "MILP_DEBUG_LP_LAZY: %s differs at record %zu of %zu (first group %zu), iteration %lld, %d rows,"
                 " %d columns\n", what, t, nc, g_end, total_iterations_, m_, n_);
    std::fflush(stderr);
    std::abort();
  };
  const auto same = [](double a, double b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); };
  size_t exact = nc;  // records [0, exact) are compared with their ratios
  if (stage == LazyCheck::Group) {
    if (nc != ref_nc) differ("the number of candidates", ref_nc);
    if (!same(theta0, ref_theta)) differ("the bound of the first group", 0);
    const auto mid = std::partition(ref.begin(), ref.end(), [&](const Candidate& c) { return c.ratio <= ref_theta; });
    if (static_cast<size_t>(mid - ref.begin()) != g_end) differ("the size of the first group", g_end);
    exact = g_end;
  }
  for (size_t t = 0; t < nc; ++t) {
    if (cands_[t].j != ref[t].j) differ("a column", t);
    if (!same(cands_[t].abs_alpha, ref[t].abs_alpha)) differ("a pivot row entry", t);
    if (t < exact && !same(cands_[t].ratio, ref[t].ratio)) differ("a ratio", t);
  }
}

// Dual steepest edge pricing over the primal infeasible positions: the first position with the largest score
// (infeasibility squared over the weight), -1 if none.
//
// The largest score of every block of 64 list entries is kept; only the blocks with a changed entry are recomputed
// (from x_, the bounds and dse_ by position), for the others one value is read. Then the best block's entries are
// scored once more for the first one with the largest score: the choice of a pass over the whole list.
// Recomputing every entry in every iteration was 38% of the solve on snp-02-004-104's root LP (56725 rows, about
// 28000 entries in the list) and 29% on uccase12's. The score is branch-free (whether an entry is below or above
// is unpredictable) and reads the bounds of a position from one cache line (T-0058).
Index DualSimplex::price_dse() {
  Index r = -1;
  double best = 0.0;
  const Index* list = infeas_list_.data();
  const Index* bas = basic_.data();
  const double* xv = x_.data();
  const double* wv = dse_.data();
  const BasicBounds* bnd = bbd_.data();
  const Index nk = static_cast<Index>(infeas_list_.size()), nb = static_cast<Index>(infeas_bmax_.size());
  const auto score_of = [&](Index k) {
    const Index p = list[k];
    const double v = xv[bas[p]];
    const BasicBounds& bd = bnd[p];
    const double below = bd.lo - v, above = v - bd.up;
    const bool b = v < bd.lo_t, a = v > bd.up_t;
    const double infeas = b ? below : (a ? above : 0.0);
    const double q = infeas * infeas / wv[p];
    return infeas == 0.0 ? 0.0 : q;
  };
  if (infeas_flat_) {
    // After a dense column: the plain pass, and the blocks are stale.
    infeas_flat_ = false;
    infeas_stale_ = true;
    for (Index k = 0; k < nk; ++k) {
      const double score = score_of(k);
      if (score > best) best = score, r = list[k];
    }
    return r;
  }
  const bool all = infeas_stale_;
  infeas_stale_ = false;
  double* bmax = infeas_bmax_.data();
  char* dirty = infeas_bdirty_.data();
  Index bb = -1;
  for (Index b = 0; b < nb; ++b) {
    if (all || dirty[b]) {
      double mx = 0.0;
      for (Index k = b << kScoreShift, ke = std::min(nk, k + kScoreBlock); k < ke; ++k) {
        const double score = score_of(k);
        if (score > mx) mx = score;
      }
      bmax[b] = mx;
      dirty[b] = 0;
    }
    if (bmax[b] > best) best = bmax[b], bb = b;
  }
  if (bb >= 0) {
    for (Index k = bb << kScoreShift, ke = std::min(nk, k + kScoreBlock); k < ke; ++k) {
      if (score_of(k) == best) return list[k];
    }
  }
  return r;
}

// dual_loop's fused update of the primal values, the DSE weights and the infeasibility list over alpha's nonzeros
// (see there). A function of its own (T-0058): inside dual_loop the loop's pointers and flags lived on the stack
// (the call in the loop and dual_loop's size), here they stay in registers.
void DualSimplex::fused_update(Index r, double xq, double theta_p, double alpha_rq, double wr, bool flat) {
  const Index* nz = alpha_.nz.data();
  const double* av = alpha_.dense.data();
  const double* tv = tau_.dense.data();
  const Index* bas = basic_.data();
  double* xv = x_.data();
  double* wv = dse_.data();
  const BasicBounds* bnd = bbd_.data();
  const Index* pos = infeas_pos_.data();
  const Index ne = alpha_.count;
  // The dirty mark goes to a dummy byte when the entry is feasible (or the blocks are not kept): an address
  // select instead of a branch on the entry's state.
  const uintptr_t keep_mask = flat ? 0 : ~uintptr_t{0};
  const uintptr_t sink = reinterpret_cast<uintptr_t>(&infeas_sink_);
  for (Index e = 0; e < ne; ++e) {
    const Index p = nz[e];
    const double ap = av[p];
    double& xp = xv[bas[p]];
    xp -= theta_p * ap;
    double v = xp;
    if (p == r) {
      v = xq;
    } else {
      const double ratio = ap / alpha_rq;
      const double tq = std::abs(tv[p]) > 1e-14 ? tv[p] : 0.0;  // as rebuild_index leaves it
      wv[p] = std::max(wv[p] - 2.0 * ratio * tq + ratio * ratio * wr, 1e-6);
    }
    const bool below = v < bnd[p].lo_t, above = v > bnd[p].up_t;
    const bool inf = below | above;
    const Index kp = pos[p];
    if (inf != (kp >= 0)) {
      update_infeasible_at(p, v);
    } else {
      const uintptr_t m = (uintptr_t{0} - static_cast<uintptr_t>(inf)) & keep_mask;
      const uintptr_t mark = reinterpret_cast<uintptr_t>(infeas_bdirty_.data()) + static_cast<uintptr_t>(kp >> kScoreShift);
      *reinterpret_cast<char*>((mark & m) | (sink & ~m)) = 1;
    }
  }
}

void DualSimplex::update_infeasible_at(Index p, double v) {
  const BasicBounds& bnd = bbd_[p];
  const bool below = v < bnd.lo_t, above = v > bnd.up_t;
  const bool inf = below | above;
  Index& k = infeas_pos_[p];
  if (inf) {
    if (k < 0) {
      k = static_cast<Index>(infeas_list_.size());
      infeas_list_.push_back(p);
      if ((k >> kScoreShift) == static_cast<Index>(infeas_bmax_.size())) infeas_bmax_.push_back(0.0), infeas_bdirty_.push_back(1);
    }
    infeas_bdirty_[k >> kScoreShift] = 1;
  } else if (k >= 0) {
    const Index last = infeas_list_.back(), kl = static_cast<Index>(infeas_list_.size()) - 1;
    if (last != p) {
      infeas_list_[k] = last;
      infeas_pos_[last] = k;
    }
    infeas_bdirty_[k >> kScoreShift] = 1;
    infeas_list_.pop_back();
    if ((kl & (kScoreBlock - 1)) == 0) infeas_bmax_.pop_back(), infeas_bdirty_.pop_back();  // the last block is empty
    else infeas_bdirty_[kl >> kScoreShift] = 1;
    k = -1;
  }
}

void DualSimplex::compute_primal() {
  // MILP_LP_REFINE_SKIP: the row residuals kept by primal_residuals_small are no longer those of the values. Whatever else
  // writes the value of a basic column between that test and refine_primal has to raise this too; today nothing does: the
  // refactorization, the bound flips and the drift check there all come through here.
  ++primal_seq_;
  infeas_dirty_ = true;
  cut_obj_ok_ = false;
  alpha_.clear();
  std::vector<double>& rhs = alpha_.dense;
  for (Index j = 0; j < n_; ++j) {
    if (status_[j] == VarStatus::Basic || x_[j] == 0.0) continue;
    const double v = x_[j];
    for (Index p = A_.begin(j); p < A_.end(j); ++p) rhs[A_.index[p]] -= A_.value[p] * v;
  }
  // The logicals with a select instead of a branch on the status (T-0066): subtracting +0.0 leaves every value
  // as it is.
  const VarStatus* sl = status_.data() + n_;
  const double* xl = x_.data() + n_;
  double* r = rhs.data();
  for (Index i = 0; i < m_; ++i) r[i] -= sl[i] != VarStatus::Basic ? xl[i] : 0.0;
  lu_.ftran(rhs);
  for (Index p = 0; p < m_; ++p) x_[basic_[p]] = rhs[p];
  std::fill(rhs.begin(), rhs.end(), 0.0);
}

namespace {
// MILP_LP_DUALS_BY_ROW=2. Column -1: the verdicts of `check` differ.
[[noreturn]] void duals_by_row_differ(Index j, double by_rows, double by_columns) {
  std::fprintf(stderr, "MILP_LP_DUALS_BY_ROW=2: a difference at column %lld: %a by rows, %a by columns\n",
               static_cast<long long>(j), by_rows, by_columns);
  std::fflush(stderr);
  std::abort();
}
}  // namespace

bool DualSimplex::compute_duals(bool check) {
  rho_.clear();
  std::vector<double>& y = rho_.dense;
  for (Index p = 0; p < m_; ++p) y[p] = wcost_[basic_[p]];
  lu_.btran(y);
  // With `check`, basic reduced costs must vanish to a fresh-factor level.
  //
  // The structurals over the columns, or with MILP_LP_DUALS_BY_ROW over the rows with y_i != 0 where these hold less
  // than half of the matrix: the same values (reduced_costs.hpp).
  const double* yv = y.data();
  const VarStatus* sv = status_.data();
  const double* wv = wcost_.data();
  double* dv = d_.data();
  const redcost::Input in{A_, At_, yv, wv, sv};
  const int mode = duals_by_row_mode();
  bool ok = true;
  if (mode != 0 && redcost::by_rows_applies(in, a_sorted_)) {
    if (check) row_sc_.resize(n_);
    ok = redcost::by_rows(in, check, dv, row_sc_.data());
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark dr");
    if (mode >= 2) [[unlikely]] {
      row_d_.resize(n_);
      if (redcost::by_columns(in, check, row_d_.data()) != ok) duals_by_row_differ(-1, 0.0, 0.0);
      for (Index j = 0; j < n_; ++j)
        if (!redcost::same_value(dv[j], row_d_[j])) duals_by_row_differ(j, dv[j], row_d_[j]);
      g_duals_by_row.fetch_add(1, std::memory_order_relaxed);
    }
  } else {
    ok = redcost::by_columns(in, check, dv);
    if (mode >= 2) [[unlikely]]
      g_duals_by_col.fetch_add(1, std::memory_order_relaxed);
  }
  // The logicals.
  if (!check) {
    for (Index i = 0; i < m_; ++i) {
      const Index j = n_ + i;
      dv[j] = redcost::zero_if(sv[j] == VarStatus::Basic, wv[j] - yv[i]);
    }
  } else {
    bool bad = false;
    for (Index i = 0; i < m_; ++i) {
      const Index j = n_ + i;
      const bool basic = sv[j] == VarStatus::Basic;
      const double dj = wv[j] - yv[i];
      bad |= basic & !(std::abs(dj) <= 1e-9 * (1.0 + std::abs(wv[j]) + std::abs(yv[i])));
      dv[j] = redcost::zero_if(basic, dj);
    }
    ok = ok && !bad;
  }
  std::fill(y.begin(), y.end(), 0.0);
  return ok;
}

void DualSimplex::primal_infeasibility(double ptol, Index& count, double& worst, double& sum) const {
  count = 0, worst = 0.0, sum = 0.0;
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    const double v = std::max(lb_[j] - x_[j], x_[j] - ub_[j]);
    if (!(v > ptol * ftol_[j])) continue;
    ++count, sum += v, worst = std::max(worst, v);
  }
}

bool DualSimplex::primal_residuals_small(double ptol, bool keep) {
  // [A I] x = 0 row by row, relative to the magnitude of the terms.
  //
  // MILP_LP_COL_SCALE, on an LP with a scaled column: also at most a tenth of the row's tolerance (or the rounding of its
  // terms). The value of such a column is small (x_j / s_j: 1e-11 for a bound of -896) and so is its term in every row:
  // an entering column is cut off at 1e-14, and a term lost that way passes the relative test though it is 3e-5 in the
  // model's row (the ratio family's #2358 and #3542, without presolve).
  const bool scaled = !cscale_.empty();
  std::vector<double>& r = tau_.dense;
  std::vector<double>& scale = flipcol_.dense;
  tau_.clear();
  flipcol_.clear();
  for (Index j = 0; j < n_; ++j) {
    const double v = x_[j];
    if (v == 0.0) continue;
    for (Index p = A_.begin(j); p < A_.end(j); ++p) {
      const double t = A_.value[p] * v;
      r[A_.index[p]] += t;
      scale[A_.index[p]] += std::abs(t);
    }
  }
  bool ok = true;
  for (Index i = 0; i < m_ && ok; ++i) {
    const double sv = x_[n_ + i];
    ok = std::abs(r[i] + sv) <= 1e-9 * (1.0 + scale[i] + std::abs(sv));
    if (scaled) [[unlikely]]
      ok = ok && std::abs(r[i] + sv) <= std::max(0.1 * ptol * ftol_[n_ + i], 0x1p-50 * (scale[i] + std::abs(sv)));
  }
  // MILP_LP_REFINE_SKIP: the residuals and term sums are kept for refine_cannot_act, by a loop of its own: inside the loop
  // above they cost 0.22 % more instructions with the switch off (CMS750_4, 1 thread; T-1368). No Work is charged for
  // this pass, nor for the step it saves (none ever was), so the deterministic paths stay.
  if (keep) {
    res_seq_ = ok ? primal_seq_ : -1;
    if (ok) {
      res_r_.resize(m_), res_s_.resize(m_);
      const double* xl = x_.data() + n_;
      const double* rv = r.data();
      const double* tv = scale.data();
      double* kr = res_r_.data();
      double* ks = res_s_.data();
      for (Index i = 0; i < m_; ++i) {
        kr[i] = rv[i] + xl[i];
        ks[i] = tv[i] + std::abs(xl[i]);
      }
    }
  }
  std::fill(r.begin(), r.end(), 0.0);
  std::fill(scale.begin(), scale.end(), 0.0);
  return ok;
}

bool DualSimplex::refine_step(double& dz) {
  // The residual r = -[A I] x per row: each product exact (its rounding error from an fma), every addition
  // error-free (Sum2's two-sum) with the errors summed aside, so r_i is the exact residual up to the compensated
  // sum's second-order term, however much its terms cancel.
  ref_s_.assign(m_, 0.0);
  ref_c_.assign(m_, 0.0);
  double* s = ref_s_.data();
  double* c = ref_c_.data();
  auto add = [s, c](Index i, double t) {
    const double a = s[i] + t;
    const double bb = a - s[i];
    c[i] += (s[i] - (a - bb)) + (t - bb);
    s[i] = a;
  };
  for (Index j = 0; j < n_; ++j) {
    const double v = x_[j];
    if (v == 0.0) continue;
    for (Index p = A_.begin(j); p < A_.end(j); ++p) {
      const double a = A_.value[p];
      const double pr = a * v;
      const Index i = A_.index[p];
      add(i, pr);
      c[i] += std::fma(a, v, -pr);
    }
  }
  bool any = false;
  for (Index i = 0; i < m_; ++i) {
    add(i, x_[n_ + i]);
    s[i] = -(s[i] + c[i]);
    any = any || s[i] != 0.0;
  }
  dz = 0.0;
  if (!any) return false;
  // dx_B = B^-1 r on the current factorization; its objective move c_B^T dx_B is -y^T r, the objective error the
  // values carry. Summed in a local: through the reference clang rounds the products of this loop otherwise.
  lu_.ftran(ref_s_);
  double move = 0.0;
  for (Index p = 0; p < m_; ++p) move += cost_[basic_[p]] * s[p];
  dz = move;
  return true;
}

void DualSimplex::refine_take(double dz) {
  for (Index p = 0; p < m_; ++p) x_[basic_[p]] += ref_s_[p];
  infeas_dirty_ = true;
  cut_obj_ok_ = false;
  if (lptrace::on()) [[unlikely]] {
    lptrace::Seq h;
    h.add_doubles(x_.data(), x_.size());
    lptrace::line("rf n=%lld dz=%016llx x=%016llx", total_iterations_,
                  static_cast<unsigned long long>(std::bit_cast<uint64_t>(dz)), static_cast<unsigned long long>(h.h));
  }
}

// MILP_LP_REFINE_SKIP: can the refinement step not act, by a bound on its objective move? In exact arithmetic the move is
// dz = -y^T r with y = B^-T c_B, and y_i = c_i - d_i for row i's logical (a basic one has d_i = 0). The residual test's plain
// sums give r_i to within (terms + 2) * 1.11e-16 of the row's term sum to first order, which 1.2e-16 (terms + 4) covers, so
// |dz| <= beta. Not in beta is the rounding of the BTRAN that made y and of the FTRAN that makes the step: the factor 10
// is a safety factor for it, not a proof (MILP_LP_REFINE_SKIP=2 checks it). The comparison stands in this direction so that a
// beta that is not finite fails it: the step is then computed as without the switch.
bool DualSimplex::refine_cannot_act() const {
  if (res_seq_ != primal_seq_ || static_cast<Index>(res_r_.size()) != m_) return false;
  const Index* rs = At_.start.data();
  const double* rv = res_r_.data();
  const double* tv = res_s_.data();
  const double* dl = d_.data() + n_;
  const double* cl = cost_.data() + n_;
  double beta = 0.0;
  for (Index i = 0; i < m_; ++i)
    beta += std::abs(cl[i] - dl[i]) * (std::abs(rv[i]) + 1.2e-16 * static_cast<double>(rs[i + 1] - rs[i] + 4) * tv[i]);
  return 10.0 * beta <= kRefineTol * std::max(1.0, std::abs(objective() + obj_offset_));
}

DualSimplex::Refined DualSimplex::refine_primal() {
  g_refine_checked.fetch_add(1, std::memory_order_relaxed);
  const int more = refine_steps();
  // The residuals are of these values: compute_primal has not run since the residual test (primal_seq_), and nothing else
  // writes the value of a basic column in between (what comes to do so has to raise primal_seq_).
  const int skip = refine_skip();
  const bool small = skip != 0 && refine_cannot_act();
  if (small) {
    g_refine_small.fetch_add(1, std::memory_order_relaxed);
    if (skip != 2) return Refined::No;
  }
  double dz = 0.0;
  if (!refine_step(dz)) return Refined::No;
  if (small && !(std::abs(dz) <= kRefineTol * std::max(1.0, std::abs(objective() + obj_offset_)))) {
    std::fprintf(stderr, "MILP_LP_REFINE_SKIP=2: a refinement step of %a at objective %a that the bound had ruled out\n", dz,
                 objective() + obj_offset_);
    std::abort();
  }
  // Taken only when it lowers the objective beyond kRefineTol: then the objective was above that of the basis (an
  // invalid bound where the basis is dual feasible); elsewhere the values stay as they were.
  double z = objective() + obj_offset_;
  if (!(dz < -kRefineTol * std::max(1.0, std::abs(z)))) {
    if (more > 0 && !(dz <= kRefineTol * std::max(1.0, std::abs(z)))) g_refine_other.fetch_add(1, std::memory_order_relaxed);
    return Refined::No;
  }
  refine_take(dz);
  g_refine_applied.fetch_add(1, std::memory_order_relaxed);
  // MILP_LP_REFINE_STEPS: the step has an error of its own, the factorization's times the step. It is measured as the
  // values' was, by the next step, and has either sign.
  for (int k = 1; more > 0; ++k) {
    const double last = std::abs(dz);
    if (!refine_step(dz)) break;
    // Small: within kRefineTol, or within what the rounding of the basic values to doubles alone leaves of c_B^T x_B
    // (the exact values of the basis rounded give such a step too, and no further one removes it).
    double terms = 0.0;
    for (Index p = 0; p < m_; ++p) terms += std::abs(cost_[basic_[p]] * x_[basic_[p]]);
    z = objective() + obj_offset_;
    if (std::abs(dz) <= std::max(kRefineTol * std::max(1.0, std::abs(z)), std::numeric_limits<double>::epsilon() * terms))
      break;
    if (k > more || !(std::abs(dz) <= 0.5 * last)) {  // the cap, no progress, or not a number
      g_refine_open.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) [[unlikely]]
        lptrace::line("mark ro");
      return Refined::Open;
    }
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark rn");
    refine_take(dz);
    g_refine_steps.fetch_add(1, std::memory_order_relaxed);
    if (k == 1) g_refine_again.fetch_add(1, std::memory_order_relaxed);
    if (k == 2) g_refine_third.fetch_add(1, std::memory_order_relaxed);
  }
  return Refined::Yes;
}

namespace {
// Does [b, e) hold a variable that count_dual_infeasibilities would call infeasible? No exit inside the block, so that the
// loop is compiled to vector code. The test is that function's, term by term: a change of one is a change of all three.
template <bool Unscaled>
bool dual_block_hit_t(const VarStatus* sv, const double* dv, const double* lv, const double* uv, const double* fv, Index b,
                      Index e) {
  long long hit = 0;
  for (Index j = b; j < e; ++j) {
    const VarStatus s = sv[j];
    const double dj = dv[j];
    const double tol = Unscaled ? 1e-7 * fv[j] : 1e-7;
    const bool lo = s == VarStatus::AtLower, up = s == VarStatus::AtUpper, fr = s == VarStatus::AtZero;
    hit |= ((lo & (dj < -tol)) | (up & (dj > tol)) | (fr & (std::abs(dj) > tol))) & !(lv[j] == uv[j]);
  }
  return hit != 0;
}
bool dual_block_hit(const VarStatus* sv, const double* dv, const double* lv, const double* uv, const double* fv,
                    bool unscaled, Index b, Index e) {
  return unscaled ? dual_block_hit_t<true>(sv, dv, lv, uv, fv, b, e) : dual_block_hit_t<false>(sv, dv, lv, uv, fv, b, e);
}
}  // namespace

// MILP_LP_DUALCOUNT_BLOCK=1: count_dual_infeasibilities with its test made over a block of 128 at a time (dual_block_hit);
// the loop over single variables, the one below, runs only over the blocks that hold an infeasible one. place_by_dual(j)
// changes the status and the value of j alone, so a flip in one block changes no later block's test. The same count, flips
// and statistics; no Work is charged for either pass. A function of its own: written into the loop below, the pass cost
// 0.28 % more instructions with the switch off (113 models, T-1368).
Index DualSimplex::count_dual_infeasibilities_by_blocks(bool flip_boxed, bool unscaled) {
  Index count = 0, any = 0, scaled = 0;
  bool flipped = false;
  const VarStatus* sv = status_.data();
  const double* dv = d_.data();
  const double* lv = wlb_.data();
  const double* uv = wub_.data();
  const double* fv = dftol_.data();
  const Index total = n_ + m_;
  for (Index b = 0; b < total; b += 128) {
    const Index e = std::min<Index>(total, b + 128);
    if (!dual_block_hit(sv, dv, lv, uv, fv, unscaled, b, e)) continue;
    for (Index j = b; j < e; ++j) {
      const VarStatus s = sv[j];
      const double dj = dv[j];
      const double tol = unscaled ? 1e-7 * fv[j] : 1e-7;
      const bool lo = s == VarStatus::AtLower, up = s == VarStatus::AtUpper, fr = s == VarStatus::AtZero;
      const bool infeasible = ((lo & (dj < -tol)) | (up & (dj > tol)) | (fr & (std::abs(dj) > tol))) & !(lv[j] == uv[j]);
      if (!infeasible) continue;
      ++any;
      scaled += (s == VarStatus::AtLower && dj < -1e-7) || (s == VarStatus::AtUpper && dj > 1e-7) ||
                (s == VarStatus::AtZero && std::abs(dj) > 1e-7);
      if (flip_boxed && is_finite(wlb_[j]) && is_finite(wub_[j])) {
        place_by_dual(j);
        flipped = true;
      } else {
        ++count;
      }
    }
  }
  if (unscaled && any > 0 && scaled == 0 && unscaled_from_ < 0) unscaled_from_ = total_iterations_;
  if (flipped) compute_primal();
  return count;
}

Index DualSimplex::count_dual_infeasibilities(bool flip_boxed, bool unscaled) {
  if (dualcount_block()) return count_dual_infeasibilities_by_blocks(flip_boxed, unscaled);
  Index count = 0, any = 0, scaled = 0;
  bool flipped = false;
  // Every variable is tested without a branch on its status: whether it is basic is unpredictable, and that branch
  // was most of this pass, which runs two or three times per solve (T-0066). A basic variable fails all three
  // status tests; the rare infeasible ones take the branch. The same tests as one by one.
  const VarStatus* sv = status_.data();
  const double* dv = d_.data();
  const double* lv = wlb_.data();
  const double* uv = wub_.data();
  const double* fv = dftol_.data();
  for (Index j = 0; j < n_ + m_; ++j) {
    const VarStatus s = sv[j];
    const double dj = dv[j];
    const double tol = unscaled ? 1e-7 * fv[j] : 1e-7;
    const bool lo = s == VarStatus::AtLower, up = s == VarStatus::AtUpper, fr = s == VarStatus::AtZero;
    const bool infeasible = ((lo & (dj < -tol)) | (up & (dj > tol)) | (fr & (std::abs(dj) > tol))) & !(lv[j] == uv[j]);
    if (!infeasible) continue;
    ++any;
    scaled += (s == VarStatus::AtLower && dj < -1e-7) || (s == VarStatus::AtUpper && dj > 1e-7) ||
              (s == VarStatus::AtZero && std::abs(dj) > 1e-7);
    if (flip_boxed && is_finite(wlb_[j]) && is_finite(wub_[j])) {
      place_by_dual(j);
      flipped = true;
    } else {
      ++count;
    }
  }
  // Statistics: the scaled test would have found nothing here.
  if (unscaled && any > 0 && scaled == 0 && unscaled_from_ < 0) unscaled_from_ = total_iterations_;
  if (flipped) compute_primal();
  return count;
}

Index DualSimplex::test_dual_count(DualCountState& s, bool flip_boxed, bool unscaled) {
  for (Index j = 0; j < n_ + m_; ++j) {
    if (status_[j] != VarStatus::Basic && s.status[j] != VarStatus::Basic) status_[j] = s.status[j], x_[j] = s.x[j];
  }
  d_ = s.d, wlb_ = s.lb, wub_ = s.ub, dftol_ = s.dftol;
  unscaled_from_ = -1;
  const Index count = count_dual_infeasibilities(flip_boxed, unscaled);
  s.status = status_, s.x = x_, s.unscaled_from = unscaled_from_;
  return count;
}

namespace {
const double kPertNnz = [] { const char* v = std::getenv("MILP_LP_PERT_NNZ"); return v ? std::atof(v) : 0.0; }();
}  // namespace

void DualSimplex::perturb_costs(double mul) {
  // Nonbasic structurals only, pushing d_j further into its feasible side, so
  // the duals stay valid without a recomputation (d_j moves with c_j).
  // Magnitude as in HiGHS: 5e-7 (1 + |c_j|) (1 + rand) times a cost scale (max |c|, its fourth
  // root above 100, at most 1 when hardly any variable is boxed). Smaller perturbations made
  // degenerate LPs much slower (mzzv11 root: 30.6k iterations with 5e-7 alone, 12.9k with this).
  // HiGHS perturbs its column-scaled LP, so by default the 1 is the column's largest entry
  // (compute_pert_scale): with a plain 1 the perturbation of columns with large entries sat at the dual
  // tolerance's level (csched008's cold root crawled at 171 for ~4900 iterations, 5415 vs HiGHS's 1458).
  const double base = 5e-7 * pert_scale_ * mul;
  const double weight_div = kPertNnz > 0.0 ? kPertNnz : pert_weighted_ ? 1.0 : 0.0;
  pert_mul_ = mul;
  for (Index j = 0; j < n_; ++j) {
    const VarStatus st = status_[j];
    if (st == VarStatus::Basic || st == VarStatus::AtZero || lb_[j] == ub_[j]) continue;
    const double one = pert_col_.empty() ? 1.0 : pert_col_[j];
    double xi = (one + std::abs(cost_[j])) * base * (1.0 + perturb_rand_[j]);
    if (weight_div > 0.0) {
      // Koberstein (2005, sec. 6.3.1): the perturbation grows with the column's nonzero count, so that dense
      // columns lose ties in the ratio test and the basis stays sparse. MILP_LP_PERT_NNZ = d (opt-in): his weights
      // divided by d, on every LP. MILP_LP_PERT_NNZ_ROOT: d = 1, where pert_weighted_ says so.
      static const double kW[11] = {0.01, 0.01, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 100.0};
      const Index len = A_.end(j) - A_.begin(j);
      xi *= kW[std::min<Index>(len, 10)] / weight_div;
    }
    const double delta = st == VarStatus::AtLower ? xi : -xi;
    wcost_[j] = cost_[j] + delta;
    d_[j] += delta;
  }
  perturb_rows(base * kPerturbRows, false);
}

void DualSimplex::boost_perturbation(double extra) {
  // Adds `extra` times the perturbation to the nonbasic structurals, again into their feasible side.
  const double base = 5e-7 * pert_scale_ * extra;
  pert_mul_ += extra;
  for (Index j = 0; j < n_; ++j) {
    const VarStatus st = status_[j];
    if (st == VarStatus::Basic || st == VarStatus::AtZero || lb_[j] == ub_[j]) continue;
    const double one = pert_col_.empty() ? 1.0 : pert_col_[j];
    const double xi = (one + std::abs(cost_[j])) * base * (1.0 + perturb_rand_[j]);
    const double delta = st == VarStatus::AtLower ? xi : -xi;
    wcost_[j] += delta;
    d_[j] += delta;
  }
  perturb_rows(base * (kBoostRows >= 0.0 ? kBoostRows : kPerturbRows), true);
}

bool DualSimplex::unperturb_return(double mul, double ptol) {
  // Called right after the perturbation's removal (wcost_ == cost_, d_ the true reduced costs). The boxed variables
  // dual infeasible beyond the unscaled tolerance go to the bound their reduced cost asks for (the basis becomes
  // primal infeasible); then the new perturbation pushes every nonbasic structural into its feasible side; what is
  // still on the wrong side (unboxed, or free) gets its cost shifted to a zero reduced cost, removed again at the
  // next round's unperturbation. The basis stays dual feasible in the working costs, so the dual loop goes on from
  // here; its steepest-edge weights stay valid (the basis did not change).
  std::vector<std::pair<Index, VarStatus>> flips;
  std::vector<double> x_keep;
  for (Index j = 0; j < n_ + m_; ++j) {
    const VarStatus s = status_[j];
    if (s == VarStatus::Basic || wlb_[j] == wub_[j] || !is_finite(wlb_[j]) || !is_finite(wub_[j])) continue;
    const double dj = d_[j], tol = 1e-7 * dftol_[j];
    if ((s == VarStatus::AtLower && dj < -tol) || (s == VarStatus::AtUpper && dj > tol)) {
      if (flips.empty()) x_keep = x_;
      flips.emplace_back(j, s);
      place_by_dual(j);
    }
  }
  if (!flips.empty()) {
    // Flips that push most rows outside their bounds put the dual simplex back near its start (triptim1: 10267 of
    // 14310 rows, uccase9: 3924 of 33350): undone, the values as they were.
    compute_primal();
    Index bad = 0;
    double worst = 0.0, sum = 0.0;
    primal_infeasibility(ptol, bad, worst, sum);
    if (bad > kUnpertFlipMax * m_) {
      for (const auto& f : flips) status_[f.first] = f.second;
      x_ = std::move(x_keep);
      infeas_dirty_ = true;
      return false;
    }
  }
  if (mul > 0.0) {
    perturb_costs(mul);
  } else {
    pert_mul_ = 0.0;
  }
  for (Index j = 0; j < n_ + m_; ++j) {
    const VarStatus s = status_[j];
    if (s == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
    const double dj = d_[j];
    if ((s == VarStatus::AtLower && dj < 0.0) || (s == VarStatus::AtUpper && dj > 0.0) || (s == VarStatus::AtZero && dj != 0.0)) {
      wcost_[j] -= dj;
      d_[j] = 0.0;
    }
  }
  boost_at_ = -1;  // a pending cold boost would undo the smaller perturbation
  stall_window_ = -1;
  return true;
}

void DualSimplex::perturb_rows(double b, bool add) {
  // MILP_LP_PERTURB_ROWS: the nonbasic logicals of inequality rows as well (cost 0, scaled rows), so that
  // tight rows with d = 0 no longer tie in the ratio test.
  if (b <= 0.0) return;
  for (Index i = 0; i < m_; ++i) {
    const Index j = n_ + i;
    const VarStatus st = status_[j];
    if (st == VarStatus::Basic || st == VarStatus::AtZero || lb_[j] == ub_[j]) continue;
    const double xi = b * (1.0 + row_rand(i, pert_seed_));
    const double delta = st == VarStatus::AtLower ? xi : -xi;
    wcost_[j] = (add ? wcost_[j] : cost_[j]) + delta;
    d_[j] += delta;
  }
}

double DualSimplex::pert_col(Index j) const {
  double mx = 0.0, mn = kInf;
  for (Index p = A_.begin(j); p < A_.end(j); ++p) {
    const double a = std::abs(A_.value[p]);
    if (a == 0.0) continue;
    mx = std::max(mx, a);
    mn = std::min(mn, a);
  }
  return mx > 0.0 ? std::clamp(kPerturbColscale == 3.0 ? std::sqrt(mn * mx) : mx, 1.0 / 16.0, 64.0) : 1.0;
}

void DualSimplex::compute_pert_scale() {
  // MILP_LP_PERTURB_COLSCALE: the "1 +" of the magnitude becomes the column's largest entry (row-scaled
  // matrix, clamped to [1/16, 64]), i.e. HiGHS's perturbation of its column-scaled LP mapped back
  // (xi = (1 / s_j + |c_j|) ... for a column scale s_j = 1 / max entry); = 2 also takes the cost scale
  // from the scaled costs |c_j| / max entry; = 3 uses the geometric mean sqrt(min max) of the column's
  // entries instead of the largest.
  pert_col_.clear();
  if (kPerturbColscale > 0.0) {
    pert_col_.resize(n_);
    for (Index j = 0; j < n_; ++j) pert_col_[j] = pert_col(j);
  }
  double bigc = 0.0;
  for (Index j = 0; j < n_; ++j)
    bigc = std::max(bigc, std::abs(cost_[j]) / (kPerturbColscale == 2.0 ? pert_col_[j] : 1.0));
  if (bigc > 100.0) bigc = std::sqrt(std::sqrt(bigc));
  Index boxed = 0;
  for (Index j = 0; j < n_ + m_; ++j) boxed += is_finite(lb_[j]) && is_finite(ub_[j]);
  if (boxed < 0.01 * static_cast<double>(n_ + m_)) bigc = std::min(bigc, 1.0);
  static const double mult = [] {
    const char* v = std::getenv("MILP_LP_PERTURB");
    return v ? std::atof(v) : 1.0;
  }();
  pert_scale_ = std::max(bigc, 1e-3) * mult;
}

void DualSimplex::set_seed(unsigned seed) {
  pert_seed_ = seed;
  rng_.seed(12345u + seed * 7919u);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  perturb_rand_.resize(n_);
  for (double& r : perturb_rand_) r = unif(rng_);
}

// A dot product `s += a * b` over a column must compute the same bits wherever it is written: one multiply-add per
// term, in the column's order. clang contracts the term into a fused multiply-add (fmadd; -ffp-contract=on, its
// default), but its loop vectorizer may split the same loop into a vector multiply and an in-order add, unfused:
// col_dots' loop that finishes the last columns was compiled so (T-0052 review), and its values differed from the
// one-column loop's in the last bit. POPSO_SCALAR_LOOP before such a loop keeps it scalar. (gcc builds take
// -ffp-contract=off (CMakeLists.txt, T-0078) and MSVC does not contract: a split there computes the same bits.)
#if defined(__clang__)
#define POPSO_SCALAR_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define POPSO_SCALAR_LOOP
#endif

namespace {
// Columns at least this long go into col_dots' lanes, and pivot_row uses col_dots when the matrix's columns are
// this long on average (a column of 4 to 32 entries alone or in a lane: the same time on square41).
constexpr Index kLaneLen = 32;

// DualSimplex::col_dots with L lanes (see there).
template <int L>
void col_dots_lanes(Index n, Index min_len, const VarStatus* stat, const Index* cs, const Index* ci, const double* cv,
                    const double* r, double* ar) {
  Index next = 0;
  // The next nonbasic column of at least min_len entries; the shorter ones on the way are summed here, alone.
  const auto take = [&]() -> Index {
    for (; next < n; ++next) {
      if (stat[next] == VarStatus::Basic) continue;
      const Index b = cs[next], e = cs[next + 1];
      if (e - b >= min_len) return next++;
      double s = 0.0;
      POPSO_SCALAR_LOOP
      for (Index q = b; q < e; ++q) s += cv[q] * r[ci[q]];
      ar[next] = s;
    }
    return -1;
  };
  Index j[L], p[L], e[L];
  double v[L];
  for (int l = 0; l < L; ++l) {
    j[l] = take();
    if (j[l] < 0) {
      // Fewer than L nonbasic columns: one at a time.
      for (int k = 0; k < l; ++k) {
        double s = 0.0;
        POPSO_SCALAR_LOOP
        for (Index q = cs[j[k]]; q < cs[j[k] + 1]; ++q) s += cv[q] * r[ci[q]];
        ar[j[k]] = s;
      }
      return;
    }
    p[l] = cs[j[l]], e[l] = cs[j[l] + 1], v[l] = 0.0;
  }
  bool more = true;
  while (more) {
    Index len = e[0] - p[0];
    for (int l = 1; l < L; ++l) len = std::min(len, e[l] - p[l]);
    POPSO_SCALAR_LOOP
    for (Index t = 0; t < len; ++t)
      for (int l = 0; l < L; ++l) v[l] += cv[p[l] + t] * r[ci[p[l] + t]];
    for (int l = 0; l < L; ++l) p[l] += len;
    // Lanes whose column ended: store, take the next column (none left: the others finish alone below).
    for (int l = 0; l < L; ++l) {
      if (p[l] != e[l]) continue;
      ar[j[l]] = v[l];
      j[l] = take();
      if (j[l] < 0) {
        more = false;
        break;
      }
      p[l] = cs[j[l]], e[l] = cs[j[l] + 1], v[l] = 0.0;
    }
  }
  // The lane that ran out has stored its value (j < 0); the others finish their column (or only store it, when it
  // ended in the last round).
  for (int l = 0; l < L; ++l) {
    if (j[l] < 0) continue;
    double s = v[l];
    POPSO_SCALAR_LOOP
    for (Index q = p[l]; q < e[l]; ++q) s += cv[q] * r[ci[q]];
    ar[j[l]] = s;
  }
}
}  // namespace

void DualSimplex::col_dots(const double* r) {
  // arow_[j] = sum over column j of a_ij r_i, for every nonbasic structural j, each sum from 0.0 in the column's
  // order (one dependent chain of multiply-adds per column). Four columns run side by side, so that their chains
  // overlap instead of each waiting for the latency of the one before (square41 and square47: this loop was two
  // thirds of the dual simplex); every sum is the one a column at a time computes, to the last bit. A lane that
  // ends its column stores the value and takes the next nonbasic column; columns shorter than kLaneLen are summed
  // alone on the way. (Eight lanes, or two entries a step within a lane, gained nothing more.)
  col_dots_lanes<4>(n_, kLaneLen, status_.data(), A_.start.data(), A_.index.data(), A_.value.data(), r, arow_.data());
}

void DualSimplex::pivot_row(const HVector& rho, bool nonbasic_only) {
  // Clear the previous row via its index list, then accumulate row-wise.
  arow_count_ = 0;
  if (arow_mark_.size() != arow_.size() || ++arow_gen_ == 0) {
    arow_mark_.assign(arow_.size(), 0);
    arow_gen_ = 1;
    masks_.new_stamps();
  }
  const uint32_t gen = arow_gen_;
  uint32_t* mark = arow_mark_.data();
  if (arow_nz_.size() < arow_.size()) arow_nz_.resize(arow_.size());
  Index* nz = arow_nz_.data();
  Index cnt = 0;
  if (nonbasic_only) {
    // For a dense rho, column-wise dot products over the nonbasic structurals
    // beat row-wise scattering (no marks, no basic columns).
    Index row_work = 0;
    for (Index k = 0; k < rho.count; ++k) row_work += At_.end(rho.nz[k]) - At_.begin(rho.nz[k]);
    if (2 * row_work > A_.nnz() + n_) {
      if (mask_counts_ != nullptr) [[unlikely]]
        ++mask_counts_->dense, mask_counts_->dense_entries += row_work;
      if (A_.nnz() >= int64_t{kLaneLen} * n_) {
        // Long columns (square41: 182 entries on average): col_dots, then the same list as the loop below.
        col_dots(rho.dense.data());
        const VarStatus* stat = status_.data();
        const double* ar = arow_.data();
        for (Index j = 0; j < n_; ++j) {
          if (stat[j] == VarStatus::Basic || ar[j] == 0.0) continue;
          mark[j] = gen;
          nz[cnt++] = j;
        }
      } else {
        // Short columns (dano3_5: 6 entries): one at a time, listed as they come (col_dots and a second pass for
        // the list: 4% slower on dano3_5's LP).
        const double* r = rho.dense.data();
        for (Index j = 0; j < n_; ++j) {
          if (status_[j] == VarStatus::Basic) continue;
          double v = 0.0;
          POPSO_SCALAR_LOOP
          for (Index p = A_.begin(j); p < A_.end(j); ++p) v += A_.value[p] * r[A_.index[p]];
          if (v == 0.0) continue;
          arow_[j] = v;
          mark[j] = gen;
          nz[cnt++] = j;
        }
      }
      Index all = cnt;
      double sq = 0.0;
      for (Index k = 0; k < rho.count; ++k) {
        const Index i = rho.nz[k];
        if (rho.dense[i] == 0.0) continue;
        sq += rho.dense[i] * rho.dense[i];
        arow_[n_ + i] = rho.dense[i];
        mark[n_ + i] = gen;
        nz[cnt] = n_ + i;
        cnt += status_[n_ + i] != VarStatus::Basic;
        ++all;
      }
      arow_count_ = cnt;
      arow_all_ = all;
      rho_sq_ = sq;
      if (lptrace::on(2)) [[unlikely]]
        trace_pivot_row(A_.nnz() >= int64_t{kLaneLen} * n_ ? 0 : 1);  // the condition of the col_dots dispatch
      return;
    }
    if (mask_use_ || mask_counts_ != nullptr) [[unlikely]] {
      if (mask_counts_ != nullptr) count_pivot_row(rho);
      if (mask_use_ && masked_pivot_row(rho)) return;
    }
  }
  // nonbasic_only: basic columns are computed (the scatter does not know them apart cheaply enough to skip the
  // arithmetic) but not listed: a third to almost half of a row's entries in the tree's node LPs, which the
  // ratio test and the dual update then skipped one by one. The listed ones keep their order.
  const VarStatus* stat = status_.data();
  const bool all_cols = !nonbasic_only;
  Index all = 0;
  double sq = 0.0;
  for (Index k = 0; k < rho.count; ++k) {
    const Index i = rho.nz[k];
    const double r = rho.dense[i];
    if (r == 0.0) continue;
    sq += r * r;
    // Branch-free: whether j was touched before is unpredictable. The stale value of an entry not yet touched is
    // masked to +0.0 (all bits zero: exactly the 0.0 the sum starts from); written as `seen ? ar[j] : 0.0`, the
    // compiler made it a branch around the load, mispredicted at irregular first touches (s100: 3.5% of the dual
    // simplex's time).
    double* ar = arow_.data();
    const Index* idx = At_.index.data();
    const double* val = At_.value.data();
    for (Index p = At_.begin(i), e = At_.end(i); p < e; ++p) {
      const Index j = idx[p];
      const bool seen = mark[j] == gen;
      nz[cnt] = j;
      cnt += (!seen) & (all_cols | (stat[j] != VarStatus::Basic));
      all += !seen;
      mark[j] = gen;
      const uint64_t keep = uint64_t{0} - static_cast<uint64_t>(seen);
      ar[j] = std::bit_cast<double>(std::bit_cast<uint64_t>(ar[j]) & keep) + r * val[p];
    }
    arow_[n_ + i] = r;
    mark[n_ + i] = gen;
    nz[cnt] = n_ + i;
    cnt += all_cols | (stat[n_ + i] != VarStatus::Basic);
    ++all;
  }
  arow_count_ = cnt;
  arow_all_ = all;
  rho_sq_ = sq;
  if (lptrace::on(2)) [[unlikely]]
    trace_pivot_row(2);
}

// MILP_LP_PIVOT_MASK: the scatter above for a row read for the nonbasic columns only, without the basic ones where a word
// of 64 columns holds them (pivot_mask.hpp). Afterwards arow_ and arow_mark_ are undefined for basic columns: the ratio
// tests and the updates read the listed columns and the entering one, all nonbasic. False: nothing done.
bool DualSimplex::masked_pivot_row(const HVector& rho) {
  const VarStatus* stat = status_.data();
  if (!masks_.ready(m_, n_, At_.start.data(), At_.index.data(), [stat](Index j) { return stat[j] == VarStatus::Basic; })) {
    if (mask_counts_ != nullptr) mask_counts_->over += masks_.over();
    return false;
  }
  if (mask_counts_ != nullptr) [[unlikely]] {
    masked_scatter<true>(rho);
    ++mask_counts_->used;
    if (pivot_mask_debug() >= 2) check_pivot_row(rho);
  } else {
    masked_scatter<false>(rho);
  }
  if (lptrace::on(2)) [[unlikely]]
    trace_pivot_row(2);
  return true;
}

template <bool Count>
void DualSimplex::masked_scatter(const HVector& rho) {
  const uint32_t gen = arow_gen_;
  uint32_t* mark = arow_mark_.data();
  Index* nz = arow_nz_.data();
  double* ar = arow_.data();
  const VarStatus* stat = status_.data();
  const Index* idx = At_.index.data();
  const double* val = At_.value.data();
  Index cnt = 0, all = 0;
  double sq = 0.0;
  for (Index k = 0; k < rho.count; ++k) {
    const Index i = rho.nz[k];
    const double r = rho.dense[i];
    if (r == 0.0) continue;
    sq += r * r;
    masks_.scatter<Count>(i, r, gen, idx, val, ar, mark, nz, cnt, all, Count ? &mask_counts_->done : nullptr);
    ar[n_ + i] = r;
    mark[n_ + i] = gen;
    nz[cnt] = n_ + i;
    cnt += stat[n_ + i] != VarStatus::Basic;
    ++all;
  }
  arow_count_ = cnt;
  arow_all_ = all;
  rho_sq_ = sq;
}

// MILP_DEBUG_LP_PIVOT_MASK: the entries that the ordinary scatter of this row adds up, whichever scatter makes it.
void DualSimplex::count_pivot_row(const HVector& rho) {
  pivotmask::Counts::Rows row{1, 0, 0};
  for (Index k = 0; k < rho.count; ++k) {
    const Index i = rho.nz[k];
    if (rho.dense[i] == 0.0) continue;
    pivotmask::for_each_strip(At_.index.data(), At_.begin(i), At_.end(i), [&](Index b, Index e) {
      long long basics = 0;
      for (Index p = b; p < e; ++p) basics += status_[At_.index[p]] == VarStatus::Basic;
      row.entries += e - b, row.basics += basics;
      if (!pivot_mask_) return;
      pivotmask::Counts::Length& of = mask_counts_->length[pivotmask::Counts::length_class(e - b)];
      ++of.strips, of.entries += e - b, of.basics += basics, of.cleared += basics == e - b;
    });
  }
  for (pivotmask::Counts::Rows* to : {&mask_counts_->scattered, &mask_counts_->sized}) {
    if (to == &mask_counts_->sized && !pivot_mask_) break;
    to->rows += row.rows, to->entries += row.entries, to->basics += row.basics;
  }
}

// MILP_DEBUG_LP_PIVOT_MASK=2: the row by the ordinary scatter, against the one just made with masks. The entries of basic
// columns become NaN, so a reader of one would show.
void DualSimplex::check_pivot_row(const HVector& rho) {
  thread_local std::vector<double> row;
  thread_local std::vector<uint32_t> mark;
  thread_local std::vector<Index> touched;
  thread_local uint32_t gen = 0;
  const size_t N = arow_.size();
  if (mark.size() < N) mark.resize(N, 0), row.resize(N);
  if (++gen == 0) std::fill(mark.begin(), mark.end(), 0u), gen = 1;
  touched.clear();
  double sq = 0.0;
  for (Index k = 0; k < rho.count; ++k) {
    const Index i = rho.nz[k];
    const double r = rho.dense[i];
    if (r == 0.0) continue;
    sq += r * r;
    for (Index p = At_.begin(i), e = At_.end(i); p < e; ++p) {
      const Index j = At_.index[p];
      const bool seen = mark[j] == gen;
      if (!seen) touched.push_back(j);
      mark[j] = gen;
      const uint64_t keep = uint64_t{0} - static_cast<uint64_t>(seen);
      row[j] = std::bit_cast<double>(std::bit_cast<uint64_t>(row[j]) & keep) + r * At_.value[p];
    }
    row[n_ + i] = r;
    mark[n_ + i] = gen;
    touched.push_back(n_ + i);
  }
  const auto bits = [](double v) { return std::bit_cast<uint64_t>(v); };
  const auto fail = [&](const char* what, Index at, Index want, Index got) {
    std::fprintf(stderr,
                 "MILP_DEBUG_LP_PIVOT_MASK: %s differs at %d: %d by the ordinary scatter, %d with masks (m %d, n %d, rho %d, "
                 "%d of %zu touched listed, generation %u)\n",
                 what, static_cast<int>(at), static_cast<int>(want), static_cast<int>(got), static_cast<int>(m_),
                 static_cast<int>(n_), static_cast<int>(rho.count), static_cast<int>(arow_count_), touched.size(),
                 static_cast<unsigned>(arow_gen_));
    std::abort();
  };
  Index cnt = 0;
  for (const Index j : touched) {
    const bool basic = status_[j] == VarStatus::Basic;
    if (j < n_ && masks_.basic(j) != basic) fail("the basic bit", j, basic, !basic);
    if (basic) {
      if (j < n_) arow_[j] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    if (cnt >= arow_count_) fail("the length of the list", cnt, j, -1);
    if (arow_nz_[cnt] != j) fail("the list", cnt, j, arow_nz_[cnt]);
    if (bits(arow_[j]) != bits(row[j])) fail("the value of a column", j, 0, 0);
    if (arow_mark_[j] != arow_gen_) fail("the mark of a column", j, 1, 0);
    ++cnt;
  }
  if (cnt != arow_count_) fail("the length of the list", cnt, cnt, arow_count_);
  if (static_cast<Index>(touched.size()) != arow_all_)
    fail("the number of columns touched", 0, static_cast<Index>(touched.size()), arow_all_);
  if (bits(sq) != bits(rho_sq_)) fail("the norm of rho", 0, 0, 0);
  if (mask_counts_->used % 64 == 1) {  // the columns not touched too, now and then
    for (Index j = 0; j < n_; ++j) {
      const bool basic = status_[j] == VarStatus::Basic;
      if (masks_.basic(j) != basic) fail("the basic bit", j, basic, !basic);
      if (!basic && mark[j] != gen && arow_mark_[j] == arow_gen_) fail("the mark of a column", j, 0, 1);
    }
  }
}

DualSimplex::MaskScope::MaskScope(DualSimplex& s) : lp(s), outer_use(s.mask_use_), outer_counts(s.mask_counts_) {
  const int mode = pivot_mask_mode();
  lp.mask_use_ = mode >= 2 || (mode == 1 && lp.pivot_mask_);
  lp.masks_.basis_changed();  // whatever set the basis since the last loop
  if (pivot_mask_debug() > 0) {
    counts = std::make_unique<pivotmask::Counts>();
    counts->builds = -lp.masks_.builds();
    counts->built_entries = -lp.masks_.entries_read();
    counts->basis_reads = -lp.masks_.basis_reads();
  }
  lp.mask_counts_ = counts.get();
}

DualSimplex::MaskScope::~MaskScope() {
  lp.mask_use_ = outer_use;
  lp.mask_counts_ = outer_counts;
  lp.masks_.basis_changed();
  if (!counts) return;
  counts->builds += lp.masks_.builds();
  counts->built_entries += lp.masks_.entries_read();
  counts->basis_reads += lp.masks_.basis_reads();
  counts->bytes = lp.masks_.bytes();
  const std::lock_guard<std::mutex> lock(g_mask_mutex);
  g_mask_counts.add(*counts);
}

bool DualSimplex::limits_hit(const LpOptions& opt, LpStatus* st) const {
  if (opt.iteration_limit >= 0 && total_iterations_ - iter_start_ >= opt.iteration_limit) {
    *st = LpStatus::IterationLimit;
    return true;
  }
  bool poll = (total_iterations_ & 15) == 0;
  if (cap_poll_ && refactors_ != refactors_polled_) [[unlikely]] {  // set_node_cap's poll: after a refactorization too
    refactors_polled_ = refactors_;
    poll = true;
  }
  if (opt.time_limit < kInf && poll && t_timer.elapsed() - solve_start_ > opt.time_limit) {
    *st = LpStatus::TimeLimit;
    lim_kind_ = 0;
    return true;
  }
  if ((opt.stop && opt.stop->load(std::memory_order_relaxed)) || interrupted()) {
    *st = LpStatus::TimeLimit;
    lim_kind_ = 0;
    return true;
  }
  if (work_limit_ >= 0 && work_ >= work_limit_) {
    *st = LpStatus::TimeLimit;
    lim_kind_ = 1;
    return true;
  }
  // The thread's work stop (work::StopScope: the deterministic root's and its tasks', T-0315); never set without
  // a work limit.
  if (work::stop_reached()) {
    *st = LpStatus::TimeLimit;
    lim_kind_ = 1;
    return true;
  }
  if (cap_at_ >= 0 && work_ >= cap_at_) [[unlikely]] {  // MILP_NODE_LP_CAP (set_node_cap)
    *st = LpStatus::TimeLimit;
    lim_kind_ = 3;
    capped_ = true;
    return true;
  }
  if (opt.checkpoint && opt.checkpoint_every > 0 && total_iterations_ - iter_start_ >= next_checkpoint_) {
    next_checkpoint_ = total_iterations_ - iter_start_ + opt.checkpoint_every;
    if (!opt.checkpoint(total_iterations_ - iter_start_)) {
      *st = LpStatus::TimeLimit;
      lim_kind_ = 2;
      return true;
    }
  }
  return false;
}

double DualSimplex::lagrangian_bound(double cutoff) {
  // Valid lower bound for any multipliers y: min over the box of (c - A^T y)^T x. The cutoff stop
  // (CutoffReached) rests on it, so it carries the rounding error terms of safe_bound (scaling by powers of
  // two changes no rounding: the same bound as on the unscaled data); |d_j| < 1e-11 counts as zero, charged
  // (|d_j| + e_j) max(1, |x_j|, its finite bounds), which bounds d_j x_j only where the side d_j's sign points to
  // is finite. MILP_LP_LAGR_RANGE (on by default; 0: that charge on every such column, as before T-0180): where that
  // side is infinite and the sign certain (|d_j| > e_j), the term d_j b at the bound b one of the rows implies there
  // (lagr_side), and -inf if none does. =2 (T-0186): where none does, the bound that propagation over the rows and
  // the objective row c^T x <= cutoff implies (cut_side); and the same on a column with |d_j| >= 1e-11 and its sign
  // certain whose side is infinite (else -inf, as before). Such a bound holds only for the points with
  // c^T x <= cutoff, so the result may exceed the LP's optimum, but it is above the cutoff only if no point of the
  // LP's feasible set is at or below it: what the stop needs.
  // MILP_CUT_ROWTOL=128: a tight carried row's logical bound moves out by its carry (scaled: d_c rscale_i), so its
  // term drops by |d_j| d_c rscale_i (also covers the charge's magnitude below); lagr_unc_ keeps the value without.
  // The implied sides (lagr_side, cut_side) take the carried rows at b + d_c already (side_lo, side_hi).
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const int mode = lagr_range_mode();
  const bool lagr = mode != 0;
  const bool lazy = carry_lazy_ && !carry_.empty();
  lagr_unc_ = -kInf;
  double carry_sum = 0.0;
  long long carry_terms = 0;
  lr_built_ = false;
  long long lagr_terms = 0, cut_terms = 0;
  // The bound on column j's side (up: the upper) that one of its rows implies, under =2 else cut_side's.
  auto implied = [&](Index j, bool up) {
    double b = lagr_side(j, up);
    if (!is_finite(b) && mode == 2) {
      b = cut_side(j, up, cutoff);
      if (is_finite(b)) ++cut_terms;
    }
    return b;
  };
  tau_.clear();
  std::vector<double>& y = tau_.dense;
  for (Index p = 0; p < m_; ++p) y[p] = cost_[basic_[p]];
  lu_.btran(y);
  Sum2 sum;
  double S = 0.0, E = 0.0;
  bool finite = true;
  for (Index j = 0; j < n_ + m_; ++j) {
    double dj, ej = 0.0;
    if (j < n_) {
      dj = cost_[j];
      double a = std::abs(dj);
      for (Index p = A_.begin(j); p < A_.end(j); ++p) {
        const double v = A_.value[p] * y[A_.index[p]];
        dj -= v;
        a += std::abs(v);
      }
      ej = (A_.end(j) - A_.begin(j) + 2.0) * eps * a;
    } else {
      dj = -y[j - n_];
      if (lazy && carry_[j - n_] > 0.0 && dj != 0.0) {
        carry_sum += std::abs(dj) * (carry_[j - n_] * rscale_[j - n_]);
        ++carry_terms;
      }
    }
    const double l = lb_[j], u = ub_[j];
    if (std::abs(dj) < 1e-11) {
      if (lagr && std::abs(dj) > ej && !is_finite(dj > 0.0 ? l : u)) {
        // min of r_j x_j over the LP's feasible set, r_j within e_j of d_j (so of its sign): r_j b >= d_j b - e_j |b|
        // at the bound b implied on that side.
        const double b = implied(j, dj < 0.0);
        if (!is_finite(b)) {
          g_lagr_none.fetch_add(1, std::memory_order_relaxed);
          finite = false;
          break;
        }
        ++lagr_terms;
        E += ej * std::abs(b);
        const double t = dj * b;
        sum.add(t);
        S += std::abs(t);
        continue;
      }
      double mag = std::max(1.0, std::abs(x_[j]));
      if (is_finite(l)) mag = std::max(mag, std::abs(l));
      if (is_finite(u)) mag = std::max(mag, std::abs(u));
      E += (std::abs(dj) + ej) * mag;
      continue;
    }
    double b = dj > 0 ? l : u;
    if (!is_finite(b) && mode == 2) {
      // =2: the side's implied bound where the sign is certain (as above; e_j |b| below).
      if (std::abs(dj) > ej) b = implied(j, dj < 0.0);
      if (!is_finite(b)) {
        g_lagr_none.fetch_add(1, std::memory_order_relaxed);
        finite = false;
        break;
      }
      ++lagr_terms;
    }
    if (!is_finite(b)) {
      finite = false;
      break;
    }
    E += ej * (is_finite(l) && is_finite(u) ? std::max(std::abs(l), std::abs(u)) : std::abs(b));
    const double t = dj * b;
    sum.add(t);
    S += std::abs(t);
  }
  std::fill(y.begin(), y.end(), 0.0);
  if (lagr_terms > 0) g_lagr_terms.fetch_add(lagr_terms, std::memory_order_relaxed);
  if (cut_terms > 0) g_lagr_cut_terms.fetch_add(cut_terms, std::memory_order_relaxed);
  if (!finite) return -kInf;
  const double s = sum.value(), ne = static_cast<double>(sum.n) * eps;
  E += 2.0 * eps * S + 2.0 * eps * std::abs(s) + ne * ne * S;
  const double bound = s - E * (1.0 + eps);
  if (carry_terms == 0) return bound;
  double d_up = 0.0;
  const double carried = carried_down(bound, carry_sum, carry_terms, &d_up);
  if (carry_waived(d_up, bound)) {  // MILP_CARRY_WAIVE: no charge (lagr_unc_ stays -inf, as without a carry)
    g_waive_lagr.fetch_add(1, std::memory_order_relaxed);
    return bound;
  }
  lagr_unc_ = bound;
  return carried;
}

double DualSimplex::carried_down(double bound, double sum, long long terms, double* d_up) {
  // sum: k products |y| d rounded to nearest and added in order: within (k + 1) u of the exact sum (u = eps / 2),
  // each product's underflow within denorm_min; the factor's own rounding within the (k + 2) eps. Then the
  // subtraction rounded downward by one more step.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  const double k = static_cast<double>(terms);
  const double d = sum * (1.0 + (k + 2.0) * eps) + k * tiny;
  if (d_up) *d_up = d;
  return down_by(bound, d);
}

bool DualSimplex::carry_waived(double d, double bound) const {
  if (!(carry_waive_ > 0.0) || !(d > 0.0)) return false;
  if (d > carry_waive_ * (carry_waive_rel_ ? std::max(1.0, std::abs(bound + obj_offset_)) : 1.0) ||
      d > closing_tol(bound)) {  // MILP_SAFE_CONTOBJ (kInf without it)
    g_waive_charged.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  for (double m = g_waive_max.load(); d > m && !g_waive_max.compare_exchange_weak(m, d);) {}
  return true;
}

double DualSimplex::down_by(double a, double d) {
  // a - d rounded to nearest, then one step down: at or below the exact difference.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  const double r = a - d;
  return r - (eps * std::abs(r) + tiny);
}

LpStatus DualSimplex::fail(const char* why) {
  fail_reason_ = why;
  return LpStatus::NumericalError;
}

LpStatus DualSimplex::solve(const LpOptions& opt) {
  static const bool work_trace = std::getenv("MILP_LP_WORK_TRACE") != nullptr;
  const long long work0 = work_;
  fail_reason_ = "";
  solve_start_ = t_timer.elapsed();
  iter_start_ = total_iterations_;
  next_checkpoint_ = opt.checkpoint_every;
  has_farkas_ = false;
  farkas_tol_within_ = false;
  has_ray_ = false;
  unscaled_from_ = -1;
  range_rejected_ = false;
  no_bound_ = false;
  rr_open_ = 0;
  rr_col_.clear();
  carry_stop_ = false;
  ray_charged_ = false;
  ray_rechecked_ = false;
  strict_hit_ = false;
  open_ray_hit_ = false;
  ray_sigma_ = 0.0;
  tiny_left_ = farkas_check_enabled() && farkas_strict_enabled() ? kTinyTries : 0;
  free_ptol_ = opt.tol.primal_feas;  // MILP_FARKAS_FREE_TOL: the rows' sides widened by it (side_widen)
  free_refused_ = false;
  free_side_taken_ = false;  // MILP_FARKAS_FREE_TOL (statistics): the solve's span counts anew
  capped_ = false;
  const bool rescaled = cscale_due_ && unscaled_;
  if (rescaled) [[unlikely]]
    rescale_rows();
  const bool rechosen = cscale_due_ && scale_columns();
  if (lptrace::on()) [[unlikely]] {
    trace_solve_begin(opt);
    if (rescaled) lptrace::line("mark cb");
    if (rechosen) lptrace::line("mark ca");
  }
  if (!cscale_.empty()) [[unlikely]] {
    g_col_scale_solves.fetch_add(1, std::memory_order_relaxed);
    if (lptrace::on()) lptrace::line("mark cs");
  }
  LpStatus st = run_checked(opt);
  if (ray_verify_enabled() && unbounded_claim(st)) [[unlikely]]
    st = ray_verify(opt, st);
  if (strict_hit_) [[unlikely]]
    count_strict(st);
  if (free_refused_) [[unlikely]] {  // MILP_FARKAS_FREE_TOL refused a ray that the old rules prove
    g_free_tol_solves.fetch_add(1, std::memory_order_relaxed);
    if (st == LpStatus::Infeasible) g_free_tol_closed.fetch_add(1, std::memory_order_relaxed);
  }
  if (lptrace::on()) [[unlikely]]
    trace_solve_end(st);
  if (unscaled_from_ >= 0) {
    g_unscaled_solves.fetch_add(1, std::memory_order_relaxed);
    g_unscaled_iterations.fetch_add(total_iterations_ - unscaled_from_, std::memory_order_relaxed);
  }
  if (work_trace && t_timer.elapsed() - solve_start_ >= 0.02) {
    std::printf("LPWORK m %d n %d nnz %lld factor %lld iters %lld work %lld secs %.4f\n", m_, n_,
                static_cast<long long>(A_.nnz()), static_cast<long long>(lu_.factor_nnz()), total_iterations_ - iter_start_,
                work_ - work0, t_timer.elapsed() - solve_start_);
  }
  if (opt.restart_root) [[unlikely]] {
    g_restart_roots.fetch_add(1, std::memory_order_relaxed);
    static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
    if (trace)
      std::fprintf(stderr, "LPTRACE restarted root's first LP: %s, %lld it, work %lld, %.2fs\n", to_string(st),
                   total_iterations_ - iter_start_, work_ - work0, t_timer.elapsed() - solve_start_);
  }
  return st;
}

LpStatus DualSimplex::run_checked(const LpOptions& opt) {
  open_list_.ok = false;  // MILP_LP_OPEN_LIST: of the solve before
  LpStatus st = run(opt);
  if (st == LpStatus::Infeasible && farkas_check_enabled()) st = verify_infeasible(opt);
  // MILP_CUT_ROWTOL=128: a cutoff stop that held only without the carry: the carried rows' sides go to b + d_c and
  // the dual simplex goes on from its basis (once: no carried row is left tight after a widening).
  if (st == LpStatus::CutoffReached && carry_stop_) {
    carry_stop_ = false;
    g_carry_stops.fetch_add(1, std::memory_order_relaxed);
    widen_carried_rows();
    const long long it0 = total_iterations_;
    st = run(opt);
    g_carry_iterations.fetch_add(total_iterations_ - it0, std::memory_order_relaxed);
    if (st == LpStatus::Infeasible && farkas_check_enabled()) st = verify_infeasible(opt);
  }
  if (carry_stop_) {  // not reached: a widened LP charges no carry
    carry_stop_ = false;
    st = fail("cutoff stop with the carry after widening");
  }
  if (st != LpStatus::Infeasible) has_farkas_ = false;
  if ((st == LpStatus::Optimal || (st == LpStatus::NumericalError && std::string_view(fail_reason_) == kUnverifiedProof)) &&
      range_repair_enabled())
    st = range_repair(opt, st, ratio_degen_mode());
  // MILP_LP_REFUSED_BOUND: no bound from this solve (safe_objective).
  if (const int mode = refused_bound_mode(); mode > 0 && st == LpStatus::Optimal) [[unlikely]] {
    no_bound_ = range_rejected_ ? rr_open_ > 0 || (mode >= 2 && !rr_col_.empty()) : mode >= 2 && rr_open_ > 0;
    if (no_bound_) {
      (range_rejected_ ? g_open_refused : g_open_unrepaired).fetch_add(1, std::memory_order_relaxed);
      if (rr_unseen_ > 0) g_open_unseen.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) lptrace::line("mark nb");
    }
  }
  if (st == LpStatus::Optimal && open_ray_enabled()) [[unlikely]]
    st = open_ray_check(opt, st);
  return st;
}

bool DualSimplex::farkas_check_enabled() {
  static const bool on = lp_knob("MILP_FARKAS_CHECK", 1.0) != 0.0;
  return on;
}

int DualSimplex::farkas_tol_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_FARKAS_TOL", 2.0));  // 2 by default (T-0171); 0: off
  const int o = g_farkas_tol_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_farkas_tol(int mode) { g_farkas_tol_override.store(mode, std::memory_order_relaxed); }

DualSimplex::CleanupRules DualSimplex::set_cleanup_rules(const CleanupRules& rules) {
  return std::exchange(g_cleanup_rules, rules);
}

bool DualSimplex::primal2_root_enabled() {
  static const bool env = lp_knob("MILP_LP_PRIMAL2_ROOT", 0.0) != 0.0;  // off by default (T-1133); 1: on
  const int o = g_primal2_root_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

bool DualSimplex::primal2_restart_enabled() {
  static const bool env = lp_knob("MILP_LP_PRIMAL2_RESTART", 1.0) != 0.0;  // on by default (T-1256); 0: off
  const int o = g_primal2_restart_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

bool DualSimplex::root_pert_enabled() {
  static const bool env = lp_knob("MILP_LP_PERT_NNZ_ROOT", 0.0) != 0.0;  // off by default (T-1140); 1: on
  return g_root_pert_rule.mode < 0 ? env : g_root_pert_rule.mode != 0;
}

DualSimplex::RootPertRule DualSimplex::set_root_pert_rule(const RootPertRule& rule) {
  return std::exchange(g_root_pert_rule, rule);
}

bool DualSimplex::root_pert_shape(long long nnz, Index longest_row) {
  return nnz >= g_root_pert_rule.min_nnz && longest_row <= g_root_pert_rule.max_row;
}

bool DualSimplex::root_pert_acts(const LpOptions& opt) const {
  if (!opt.first_root || !root_pert_enabled()) return false;
  Index longest = 0;
  for (Index i = 0; i < m_; ++i) longest = std::max<Index>(longest, At_.end(i) - At_.begin(i));
  return root_pert_shape(A_.nnz(), longest);
}

void DualSimplex::set_primal2_root(int mode) { g_primal2_root_override.store(mode, std::memory_order_relaxed); }

void DualSimplex::set_primal2_restart(int mode) { g_primal2_restart_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::farkas_tol_verify_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_TOL_VERIFY", 0.0) != 0.0;  // off by default (T-0554); 1: on
  const int o = g_farkas_tol_verify_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_tol_verify(int mode) {
  g_farkas_tol_verify_override.store(mode, std::memory_order_relaxed);
}

int DualSimplex::open_ray_mode() {
  // 2 by default since T-0879: the rows too (T-0844); 1: the columns only (T-0588, the default from T-0599 to T-0879);
  // 0: off. Any other value is 1, as before.
  static const int env = [] {
    const double v = lp_knob("MILP_LP_OPEN_RAY", 2.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_open_ray_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

bool DualSimplex::open_ray_enabled() { return open_ray_mode() != 0; }

void DualSimplex::set_open_ray(int mode) { g_open_ray_override.store(mode, std::memory_order_relaxed); }

void DualSimplex::count_open_ray_node(bool row) {
  (row ? g_open_row_nodes : g_open_ray_nodes).fetch_add(1, std::memory_order_relaxed);
}

bool DualSimplex::ray_verify_enabled() {
  static const bool env = lp_knob("MILP_LP_RAY_VERIFY", 1.0) != 0.0;  // on by default since T-0736 (T-0681); 0: off
  const int o = g_ray_verify_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_ray_verify(int mode) { g_ray_verify_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::ray_zero_enabled() {
  static const bool env = lp_knob("MILP_LP_RAY_ZERO", 0.0) != 0.0;  // off by default (T-0851)
  const int o = g_ray_zero_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_ray_zero(int mode) { g_ray_zero_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::col_scale_mode() {
  // 2 by default since T-0771: integer columns too (T-0766). 0: off. Any other value is 1: continuous ones only (T-0696).
  static const int env = [] {
    const double v = lp_knob("MILP_LP_COL_SCALE", 2.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_col_scale_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o == 0 ? 0 : o == 2 ? 2 : 1;
}

void DualSimplex::set_col_scale(int mode) { g_col_scale_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::farkas_tol_verify_exact_mode() {
  // 0 by default (off, T-0575); 2: also the leaves' band LP; any other value but 0 is 1.
  static const int env = [] {
    const double v = lp_knob("MILP_FARKAS_TOL_VERIFY_EXACT", 0.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_farkas_tol_verify_exact_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o == 0 ? 0 : o == 2 ? 2 : 1;
}

void DualSimplex::set_farkas_tol_verify_exact(int mode) {
  g_farkas_tol_verify_exact_override.store(mode, std::memory_order_relaxed);
}

int DualSimplex::farkas_tol_model_mode() {
  // 2 by default (T-0566): T-0561's widening (1) and the verdict's 'within' test (T-0564); 0 turns both off; any other
  // value but 0 and 2 is 1, as before.
  static const int env = [] {
    const double v = lp_knob("MILP_FARKAS_TOL_MODEL", 2.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_farkas_tol_model_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o == 0 ? 0 : o == 2 ? 2 : 1;
}

bool DualSimplex::farkas_tol_model_enabled() { return farkas_tol_model_mode() != 0; }

void DualSimplex::set_farkas_tol_model(int mode) { g_farkas_tol_model_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::farkas_free_tol_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_FREE_TOL", 1.0) != 0.0;  // on by default since T-0938 (T-0778); 0: off
  const int o = g_free_tol_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_free_tol(int mode) { g_free_tol_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::farkas_inf_floor_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_INF_FLOOR", 0.0) != 0.0;  // off by default (T-0894); 1: on
  const int o = g_inf_floor_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_inf_floor(int mode) { g_inf_floor_override.store(mode, std::memory_order_relaxed); }

void DualSimplex::count_farkas_tol_node() { g_farkas_tol_nodes.fetch_add(1, std::memory_order_relaxed); }

void DualSimplex::count_farkas_tol_child() { g_farkas_tol_children.fetch_add(1, std::memory_order_relaxed); }

bool DualSimplex::basic_weights(Index nvars, std::vector<float>& out) const {
  out.clear();
  if (!dse_ok_ || dse_exact_ != 0 || !dse_new_.empty() || static_cast<Index>(dse_.size()) != m_ ||
      static_cast<Index>(basic_.size()) != m_) {
    return false;
  }
  thread_local heap::scratch_vector<float> by_var;  // past the counted heap (core/heap_count.hpp)
  by_var.assign(static_cast<size_t>(nvars), 0.0f);
  Index cnt = 0;
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    if (j < 0 || j >= nvars) continue;
    by_var[j] = static_cast<float>(std::max(dse_[p], 1e-6));
    ++cnt;
  }
  out.reserve(static_cast<size_t>(cnt));
  for (Index j = 0; j < nvars; ++j) {
    if (by_var[j] > 0.0f) out.push_back(by_var[j]);
  }
  return static_cast<Index>(out.size()) == cnt;
}

bool DualSimplex::set_basic_weights(Index nvars, const float* w, Index count) {
  if (dse_exact_ != 2 || static_cast<Index>(basic_.size()) != m_) return false;  // only right after set_basis
  Index cnt = 0;
  for (Index p = 0; p < m_; ++p) cnt += basic_[p] < nvars;
  if (cnt != count) return false;
  for (Index p = 1; p < m_; ++p) {
    if (basic_[p] < basic_[p - 1]) return false;  // set_basis lists the basic variables in ascending order
  }
  // The others are basic logicals of rows the weights do not cover: computed at the next solve like added
  // rows' (dse_new_ holds positions; the refactorization renumbers them with the basis).
  dse_new_.clear();
  Index k = 0;
  for (Index p = 0; p < m_; ++p) {
    if (basic_[p] < nvars) dse_[p] = std::max(static_cast<double>(w[k++]), 1e-6);
    else dse_new_.push_back(p);
  }
  dse_exact_ = 0;
  dse_ok_ = true;
  g_weight_given.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool DualSimplex::row_weights(Index first, std::vector<float>& out) const {
  out.clear();
  if (!dse_ok_ || dse_exact_ != 0 || first < 0 || first > m_ || static_cast<Index>(dse_.size()) != m_ ||
      static_cast<Index>(basic_.size()) != m_) {
    return false;
  }
  out.assign(static_cast<size_t>(m_ - first), 0.0f);
  for (Index p = 0; p < m_; ++p) {
    const Index i = basic_[p] - n_;
    if (i >= first && i < m_) out[i - first] = static_cast<float>(std::max(dse_[p], 1.0));
  }
  for (Index p : dse_new_) {
    if (p < 0 || p >= m_) continue;
    const Index i = basic_[p] - n_;
    if (i >= first && i < m_) out[i - first] = 0.0f;
  }
  return true;
}

Index DualSimplex::set_row_weights(Index first, const float* w, Index count) {
  if (dse_exact_ != 0 || static_cast<Index>(dse_.size()) != m_ || static_cast<Index>(basic_.size()) != m_) return 0;
  Index set = 0;
  size_t keep = 0;
  for (size_t k = 0; k < dse_new_.size(); ++k) {
    const Index p = dse_new_[k];
    const Index i = p >= 0 && p < m_ ? basic_[p] - n_ : -1;
    if (i >= first && i - first < count && w[i - first] > 0.0f) {
      dse_[p] = std::max(static_cast<double>(w[i - first]), 1.0);
      ++set;
      continue;
    }
    dse_new_[keep++] = p;
  }
  dse_new_.resize(keep);
  return set;
}

DualSimplex::CheckCounts DualSimplex::check_counts() {
  CheckCounts c;
  c.farkas_checked = g_farkas_checked.load(std::memory_order_relaxed);
  c.farkas_failed = g_farkas_failed.load(std::memory_order_relaxed);
  c.farkas_retried_ok = g_farkas_retried_ok.load(std::memory_order_relaxed);
  c.farkas_retry_capped = g_farkas_retry_capped.load(std::memory_order_relaxed);
  c.dinf_primal_capped = g_dinf_primal_capped.load(std::memory_order_relaxed);
  c.farkas_tol_checked = g_farkas_tol_checked.load(std::memory_order_relaxed);
  c.farkas_tol_within = g_farkas_tol_within.load(std::memory_order_relaxed);
  c.farkas_tol_nodes = g_farkas_tol_nodes.load(std::memory_order_relaxed);
  c.farkas_tol_children = g_farkas_tol_children.load(std::memory_order_relaxed);
  c.farkas_tol_resolves = g_farkas_tol_resolves.load(std::memory_order_relaxed);
  c.farkas_tol_optimal = g_farkas_tol_optimal.load(std::memory_order_relaxed);
  c.farkas_tol_iterations = g_farkas_tol_iterations.load(std::memory_order_relaxed);
  c.farkas_tol_unverified = g_farkas_tol_unverified.load(std::memory_order_relaxed);
  c.farkas_tol_exact = g_farkas_tol_exact.load(std::memory_order_relaxed);
  c.farkas_tol_model = g_farkas_tol_model.load(std::memory_order_relaxed);
  c.farkas_tol_model_optimal = g_farkas_tol_model_optimal.load(std::memory_order_relaxed);
  c.farkas_tol_model_within = g_farkas_tol_model_within.load(std::memory_order_relaxed);
  c.free_tol_rays = g_free_tol_rays.load(std::memory_order_relaxed);
  c.free_tol_within = g_free_tol_within.load(std::memory_order_relaxed);
  c.free_tol_solves = g_free_tol_solves.load(std::memory_order_relaxed);
  c.free_tol_closed = g_free_tol_closed.load(std::memory_order_relaxed);
  c.free_tol_sides = g_free_tol_sides.load(std::memory_order_relaxed);
  c.free_tol_certain = g_free_tol_certain.load(std::memory_order_relaxed);
  c.inf_floor_certain = g_inf_floor_certain.load(std::memory_order_relaxed);
  c.unbounded_checked = g_unbounded_checked.load(std::memory_order_relaxed);
  c.unbounded_failed = g_unbounded_failed.load(std::memory_order_relaxed);
  c.unbounded_held = g_unbounded_held.load(std::memory_order_relaxed);
  c.unbounded_held_pivots = g_unbounded_held_pivots.load(std::memory_order_relaxed);
  c.open_ray_solves = g_open_ray_solves.load(std::memory_order_relaxed);
  c.open_ray_candidates = g_open_ray_candidates.load(std::memory_order_relaxed);
  c.open_ray_tested = g_open_ray_tested.load(std::memory_order_relaxed);
  c.open_ray_accepted = g_open_ray_accepted.load(std::memory_order_relaxed);
  c.open_ray_margin = g_open_ray_margin.load(std::memory_order_relaxed);
  c.open_ray_refused = g_open_ray_refused.load(std::memory_order_relaxed);
  c.open_ray_nodes = g_open_ray_nodes.load(std::memory_order_relaxed);
  c.open_row_solves = g_open_row_solves.load(std::memory_order_relaxed);
  c.open_row_rows = g_open_row_rows.load(std::memory_order_relaxed);
  c.open_row_ftrans = g_open_row_ftrans.load(std::memory_order_relaxed);
  c.open_row_tested = g_open_row_tested.load(std::memory_order_relaxed);
  c.open_row_accepted = g_open_row_accepted.load(std::memory_order_relaxed);
  c.open_row_margin = g_open_row_margin.load(std::memory_order_relaxed);
  c.open_row_refused = g_open_row_refused.load(std::memory_order_relaxed);
  c.open_row_nodes = g_open_row_nodes.load(std::memory_order_relaxed);
  c.open_row_scanned = g_open_row_scanned.load(std::memory_order_relaxed);
  c.open_row_work = g_open_row_work.load(std::memory_order_relaxed);
  c.ray_verify_claims = g_ray_verify_claims.load(std::memory_order_relaxed);
  c.ray_verify_proven = g_ray_verify_proven.load(std::memory_order_relaxed);
  c.ray_verify_refined = g_ray_verify_refined.load(std::memory_order_relaxed);
  c.ray_verify_column = g_ray_verify_column.load(std::memory_order_relaxed);
  c.ray_verify_refused = g_ray_verify_refused.load(std::memory_order_relaxed);
  c.ray_verify_point = g_ray_verify_point.load(std::memory_order_relaxed);
  c.ray_verify_retries = g_ray_verify_retries.load(std::memory_order_relaxed);
  c.ray_verify_optimal = g_ray_verify_optimal.load(std::memory_order_relaxed);
  c.ray_verify_infeasible = g_ray_verify_infeasible.load(std::memory_order_relaxed);
  c.ray_verify_unbounded = g_ray_verify_unbounded.load(std::memory_order_relaxed);
  c.ray_verify_numeric = g_ray_verify_numeric.load(std::memory_order_relaxed);
  c.ray_verify_final = g_ray_verify_final.load(std::memory_order_relaxed);
  c.ray_zero_tested = g_ray_zero_tested.load(std::memory_order_relaxed);
  c.ray_zero_refused = g_ray_zero_refused.load(std::memory_order_relaxed);
  c.ray_zero_untested = g_ray_zero_untested.load(std::memory_order_relaxed);
  c.col_scale_lps = g_col_scale_lps.load(std::memory_order_relaxed);
  c.col_scale_cols = g_col_scale_cols.load(std::memory_order_relaxed);
  c.col_scale_int_cols = g_col_scale_int_cols.load(std::memory_order_relaxed);
  c.col_scale_solves = g_col_scale_solves.load(std::memory_order_relaxed);
  c.col_scale_off = g_col_scale_off.load(std::memory_order_relaxed);
  c.col_scale_back = g_col_scale_back.load(std::memory_order_relaxed);
  c.col_scale_again = g_col_scale_again.load(std::memory_order_relaxed);
  c.col_scale_moved = g_col_scale_moved.load(std::memory_order_relaxed);
  c.unscaled_solves = g_unscaled_solves.load(std::memory_order_relaxed);
  c.unscaled_iterations = g_unscaled_iterations.load(std::memory_order_relaxed);
  c.cleanups = g_cleanups.load(std::memory_order_relaxed);
  c.cleanup_iterations = g_cleanup_iterations.load(std::memory_order_relaxed);
  c.cleanup_run20 = g_cleanup_run20.load(std::memory_order_relaxed);
  c.cleanup_run50 = g_cleanup_run50.load(std::memory_order_relaxed);
  c.cleanup_run200 = g_cleanup_run200.load(std::memory_order_relaxed);
  c.cleanup_handed = g_cleanup_handed.load(std::memory_order_relaxed);
  c.cleanup_all = g_cleanup_all.load(std::memory_order_relaxed);
  c.cleanup_all_iterations = g_cleanup_all_iterations.load(std::memory_order_relaxed);
  c.cleanup_big = g_cleanup_big.load(std::memory_order_relaxed);
  c.cleanup_big_iterations = g_cleanup_big_iterations.load(std::memory_order_relaxed);
  c.cleanup_capped = g_cleanup_capped.load(std::memory_order_relaxed);
  c.unpert_returns = g_unpert_returns.load(std::memory_order_relaxed);
  c.unpert_iterations = g_unpert_iterations.load(std::memory_order_relaxed);
  c.unpert_declined = g_unpert_declined.load(std::memory_order_relaxed);
  c.root_pert = g_root_pert.load(std::memory_order_relaxed);
  c.cleanup_root = g_cleanup_root.load(std::memory_order_relaxed);
  c.cleanup_root_iterations = g_cleanup_root_iterations.load(std::memory_order_relaxed);
  c.cleanup_restart = g_cleanup_restart.load(std::memory_order_relaxed);
  c.cleanup_restart_iterations = g_cleanup_restart_iterations.load(std::memory_order_relaxed);
  c.restart_roots = g_restart_roots.load(std::memory_order_relaxed);
  c.solves = g_solves.load(std::memory_order_relaxed);
  c.cold_solves = g_cold_solves.load(std::memory_order_relaxed);
  c.refactors = g_refactors.load(std::memory_order_relaxed);
  c.row_adds = g_row_adds.load(std::memory_order_relaxed);
  c.row_removes = g_row_removes.load(std::memory_order_relaxed);
  c.weight_calls = g_weight_calls.load(std::memory_order_relaxed);
  c.weight_ns = g_weight_ns.load(std::memory_order_relaxed);
  c.weight_given = g_weight_given.load(std::memory_order_relaxed);
  c.border_rows = g_border_rows.load(std::memory_order_relaxed);
  c.border_fallbacks = g_border_fallbacks.load(std::memory_order_relaxed);
  c.reduce_rows = g_reduce_rows.load(std::memory_order_relaxed);
  c.reduce_fallbacks = g_reduce_fallbacks.load(std::memory_order_relaxed);
  c.edited_refactors = g_edited_refactors.load(std::memory_order_relaxed);
  c.edited_refactors_unupdated = g_edited_refactors_unupdated.load(std::memory_order_relaxed);
  c.row_weight_solves = g_row_weight_solves.load(std::memory_order_relaxed);
  c.cutoff_stops = g_cut_stops.load(std::memory_order_relaxed);
  c.cutoff_stop_iterations = g_cut_stop_iterations.load(std::memory_order_relaxed);
  c.cutoff_bounds = g_cut_bounds.load(std::memory_order_relaxed);
  c.cutoff_bounds_failed = g_cut_bounds_failed.load(std::memory_order_relaxed);
  c.cutoff_bound_ns = g_cut_bound_ns.load(std::memory_order_relaxed);
  c.cutoff_failed_ns = g_cut_failed_ns.load(std::memory_order_relaxed);
  c.farkas_ns = g_farkas_ns.load(std::memory_order_relaxed);
  c.farkas_retry_ns = g_farkas_retry_ns.load(std::memory_order_relaxed);
  c.farkas_tol_ns = g_farkas_tol_ns.load(std::memory_order_relaxed);
  c.farkas_tol_copy_ns = g_farkas_tol_copy_ns.load(std::memory_order_relaxed);
  c.range_checked = g_range_checked.load(std::memory_order_relaxed);
  c.range_fired = g_range_fired.load(std::memory_order_relaxed);
  c.range_repaired = g_range_repaired.load(std::memory_order_relaxed);
  c.range_iterations = g_range_iterations.load(std::memory_order_relaxed);
  c.proof_resolves = g_proof_resolves.load(std::memory_order_relaxed);
  c.proof_optimal = g_proof_optimal.load(std::memory_order_relaxed);
  c.proof_iterations = g_proof_iterations.load(std::memory_order_relaxed);
  c.range_gaveup = g_range_gaveup.load(std::memory_order_relaxed);
  c.range_repeats = g_range_repeats.load(std::memory_order_relaxed);
  c.proof_repeats = g_proof_repeats.load(std::memory_order_relaxed);
  c.range_rejected = g_range_rejected.load(std::memory_order_relaxed);
  c.proof_rejected = g_proof_rejected.load(std::memory_order_relaxed);
  c.implied_bounds = g_implied_bounds.load(std::memory_order_relaxed);
  c.implied_terms = g_implied_terms.load(std::memory_order_relaxed);
  c.implied_pivots = g_implied_pivots.load(std::memory_order_relaxed);
  c.logical_bounds = g_logical_bounds.load(std::memory_order_relaxed);
  c.logical_terms = g_logical_terms.load(std::memory_order_relaxed);
  c.ratio_solves = g_ratio_solves.load(std::memory_order_relaxed);
  c.ratio_skipped = g_ratio_skipped.load(std::memory_order_relaxed);
  c.ratio_cols = g_ratio_cols.load(std::memory_order_relaxed);
  c.ratio_capped = g_ratio_capped.load(std::memory_order_relaxed);
  c.ratio_fired = g_ratio_fired.load(std::memory_order_relaxed);
  c.ratio_repaired = g_ratio_repaired.load(std::memory_order_relaxed);
  c.ratio_rounds = g_ratio_rounds.load(std::memory_order_relaxed);
  c.ratio_logical_checks = g_ratio_logical_checks.load(std::memory_order_relaxed);
  c.ratio_logical_cands = g_ratio_logical_cands.load(std::memory_order_relaxed);
  c.ratio_logical_skipped = g_ratio_logical_skipped.load(std::memory_order_relaxed);
  c.ratio_logical_cols = g_ratio_logical_cols.load(std::memory_order_relaxed);
  c.ratio_logical_steps = g_ratio_logical_steps.load(std::memory_order_relaxed);
  c.ratio_logical_repairs = g_ratio_logical_repairs.load(std::memory_order_relaxed);
  c.ratio_logical_repaired = g_ratio_logical_repaired.load(std::memory_order_relaxed);
  c.ratio_logical_fired = g_ratio_logical_fired.load(std::memory_order_relaxed);
  c.ratio_logical_below = g_ratio_logical_below.load(std::memory_order_relaxed);
  c.tiny_blocks = g_tiny_blocks.load(std::memory_order_relaxed);
  c.tiny_singular = g_tiny_singular.load(std::memory_order_relaxed);
  c.tiny_ended = g_tiny_ended.load(std::memory_order_relaxed);
  c.row_index_refactors = g_row_index_refactors.load(std::memory_order_relaxed);
  c.row_index_charged = g_row_index_charged.load(std::memory_order_relaxed);
  c.row_index_extra = g_row_index_extra.load(std::memory_order_relaxed);
  c.tiny_repairs = g_tiny_repairs.load(std::memory_order_relaxed);
  c.tiny_repaired = g_tiny_repaired.load(std::memory_order_relaxed);
  c.floor_measures = g_floor_measures.load(std::memory_order_relaxed);
  c.floor_cols = g_floor_cols.load(std::memory_order_relaxed);
  c.floor_steps = g_floor_steps.load(std::memory_order_relaxed);
  c.floor_charges = g_floor_charges.load(std::memory_order_relaxed);
  c.floor_repairs = g_floor_repairs.load(std::memory_order_relaxed);
  c.floor_repaired = g_floor_repaired.load(std::memory_order_relaxed);
  c.floor_skipped = g_floor_skipped.load(std::memory_order_relaxed);
  c.degen_cols = g_degen_cols.load(std::memory_order_relaxed);
  c.degen_fired = g_degen_fired.load(std::memory_order_relaxed);
  c.degen_repaired = g_degen_repaired.load(std::memory_order_relaxed);
  c.degen_iterations = g_degen_iterations.load(std::memory_order_relaxed);
  c.degen_refused = g_degen_refused.load(std::memory_order_relaxed);
  c.degen_rays = g_degen_rays.load(std::memory_order_relaxed);
  c.open_refused = g_open_refused.load(std::memory_order_relaxed);
  c.open_unrepaired = g_open_unrepaired.load(std::memory_order_relaxed);
  c.open_bounds = g_open_bounds.load(std::memory_order_relaxed);
  c.open_unseen = g_open_unseen.load(std::memory_order_relaxed);
  c.lazy_tests = g_lazy_tests.load(std::memory_order_relaxed);
  c.lazy_row = g_lazy_row.load(std::memory_order_relaxed);
  c.lazy_cands = g_lazy_cands.load(std::memory_order_relaxed);
  c.lazy_sized = g_lazy_sized.load(std::memory_order_relaxed);
  c.lazy_sized_cands = g_lazy_sized_cands.load(std::memory_order_relaxed);
  c.lazy_used = g_lazy_used.load(std::memory_order_relaxed);
  c.lazy_used_cands = g_lazy_used_cands.load(std::memory_order_relaxed);
  c.lazy_put_off = g_lazy_put_off.load(std::memory_order_relaxed);
  c.lazy_flips = g_lazy_flips.load(std::memory_order_relaxed);
  c.lazy_tail = g_lazy_tail.load(std::memory_order_relaxed);
  c.lazy_settled = g_lazy_settled.load(std::memory_order_relaxed);
  {
    const std::lock_guard<std::mutex> lock(g_mask_mutex);
    c.mask = g_mask_counts;
  }
  c.step_cols = g_step_cols.load(std::memory_order_relaxed);
  c.step_found = g_step_found.load(std::memory_order_relaxed);
  c.step_changed = g_step_changed.load(std::memory_order_relaxed);
  c.duals_by_row = g_duals_by_row.load(std::memory_order_relaxed);
  c.duals_by_col = g_duals_by_col.load(std::memory_order_relaxed);
  c.prop_builds = g_prop_builds.load(std::memory_order_relaxed);
  c.prop_rounds = g_prop_rounds.load(std::memory_order_relaxed);
  c.prop_bounds = g_prop_bounds.load(std::memory_order_relaxed);
  c.hidden_fired = g_hidden_fired.load(std::memory_order_relaxed);
  c.hidden_below = g_hidden_below.load(std::memory_order_relaxed);
  c.objint_fired = g_objint_fired.load(std::memory_order_relaxed);
  c.objint_below = g_objint_below.load(std::memory_order_relaxed);
  c.objint_round = g_objint_round.load(std::memory_order_relaxed);
  c.contobj_fired = g_contobj_fired.load(std::memory_order_relaxed);
  c.contobj_below = g_contobj_below.load(std::memory_order_relaxed);
  c.contobj_round = g_contobj_round.load(std::memory_order_relaxed);
  c.contobj_tight = g_contobj_tight.load(std::memory_order_relaxed);
  c.contobj_coarse = g_contobj_coarse.load(std::memory_order_relaxed);
  c.contobj_coarse_ok = g_contobj_coarse_ok.load(std::memory_order_relaxed);
  c.contobj_ray = g_contobj_ray.load(std::memory_order_relaxed);
  c.offset_tests = g_offset_tests.load(std::memory_order_relaxed);
  c.offset_exact = g_offset_exact.load(std::memory_order_relaxed);
  c.offset_below = g_offset_below.load(std::memory_order_relaxed);
  c.lagr_terms = g_lagr_terms.load(std::memory_order_relaxed);
  c.lagr_none = g_lagr_none.load(std::memory_order_relaxed);
  c.lagr_cut_terms = g_lagr_cut_terms.load(std::memory_order_relaxed);
  c.lagr_cut_builds = g_lagr_cut_builds.load(std::memory_order_relaxed);
  c.lagr_cut_rounds = g_lagr_cut_rounds.load(std::memory_order_relaxed);
  c.cycle_exits = g_cycle_exits.load(std::memory_order_relaxed);
  c.primal_cycle_exits = g_primal_cycle_exits.load(std::memory_order_relaxed);
  c.refine_small = g_refine_small.load(std::memory_order_relaxed);
  c.refine_checked = g_refine_checked.load(std::memory_order_relaxed);
  c.refine_applied = g_refine_applied.load(std::memory_order_relaxed);
  c.refine_infeasible = g_refine_infeasible.load(std::memory_order_relaxed);
  c.refine_again = g_refine_again.load(std::memory_order_relaxed);
  c.refine_third = g_refine_third.load(std::memory_order_relaxed);
  c.refine_steps = g_refine_steps.load(std::memory_order_relaxed);
  c.refine_open = g_refine_open.load(std::memory_order_relaxed);
  c.refine_other = g_refine_other.load(std::memory_order_relaxed);
  c.carry_stops = g_carry_stops.load(std::memory_order_relaxed);
  c.carry_rays = g_carry_rays.load(std::memory_order_relaxed);
  c.carry_rows = g_carry_rows.load(std::memory_order_relaxed);
  c.carry_iterations = g_carry_iterations.load(std::memory_order_relaxed);
  c.waive_bounds = g_waive_bounds.load(std::memory_order_relaxed);
  c.waive_lagr = g_waive_lagr.load(std::memory_order_relaxed);
  c.waive_charged = g_waive_charged.load(std::memory_order_relaxed);
  c.waive_max = g_waive_max.load(std::memory_order_relaxed);
  c.strict_rays = g_strict_rays.load(std::memory_order_relaxed);
  c.strict_pivots = g_strict_pivots.load(std::memory_order_relaxed);
  c.strict_solves = g_strict_solves.load(std::memory_order_relaxed);
  c.strict_proofs = g_strict_proofs.load(std::memory_order_relaxed);
  c.strict_points = g_strict_points.load(std::memory_order_relaxed);
  c.strict_unproven = g_strict_unproven.load(std::memory_order_relaxed);
  c.strict_nodes = g_strict_nodes.load(std::memory_order_relaxed);
  c.strict_roots = g_strict_roots.load(std::memory_order_relaxed);
  c.recheck_rays = g_recheck_rays.load(std::memory_order_relaxed);
  c.recheck_proofs = g_recheck_proofs.load(std::memory_order_relaxed);
  c.recheck_within = g_recheck_within.load(std::memory_order_relaxed);
  c.recheck_unlearned = g_recheck_unlearned.load(std::memory_order_relaxed);
  c.exact_bounds = g_exact_bounds.load(std::memory_order_relaxed);
  c.exact_confirmed = g_exact_confirmed.load(std::memory_order_relaxed);
  c.exact_unlearned = g_exact_unlearned.load(std::memory_order_relaxed);
  c.exact_unfixed = g_exact_unfixed.load(std::memory_order_relaxed);
  c.exact_rays = g_exact_rays.load(std::memory_order_relaxed);
  c.ray_int_refused = g_ray_int_refused.load(std::memory_order_relaxed);
  c.stale_duals = g_stale_duals.load(std::memory_order_relaxed);
  return c;
}

bool DualSimplex::farkas_verified(double ptol) const {
  // The dual loop's ray: rho = row r of B^{-1} (scaled rows), the leaving variable below its lower bound (sign
  // 1) or above its upper bound (-1). Then min over the box of sign rho^T [A_s I] (x, s') > 0, which is the
  // zero-cost Lagrangian of y = -sign R rho on the unscaled rows (R: the row scales).
  farkas_unc_ = -kInf;
  if (!has_farkas_) return false;
  sb_y_.resize(m_);
  double big = 0.0;
  for (Index i = 0; i < m_; ++i) {
    sb_y_[i] = -farkas_sign_ * farkas_[i] * rscale_[i];
    big = std::max(big, std::abs(sb_y_[i]));
  }
  // tau: entries the dual ratio test ignores are below 1e-9 (|alpha|); relative, as the ray has no scale.
  if (!(big > 0.0)) return false;
  farkas_tau_ = 1e-9 * big;
  free_acted_ = false;
  free_recheck_ = false;
  farkas_margin_ = ray_margin(farkas_strict_enabled(), ptol, &farkas_unc_, &ray_rechecked_);
  if (!(farkas_margin_ > 0.0) && free_acted_) [[unlikely]]
    free_tol_refused(ptol);  // MILP_FARKAS_FREE_TOL (statistics only)
  return farkas_margin_ > 0.0;
}

double DualSimplex::free_old_margin(double ptol) const {
  // As farkas_verified's and farkas_recheck's own evaluations.
  const auto eval = [&]() {
    if (free_recheck_) return lagrangian_safe(sb_y_, farkas_tau_, false, true, carry_lazy_, true, true);
    double unc = -kInf;
    bool exact = false;
    return ray_margin(farkas_strict_enabled(), ptol, &unc, &exact);
  };
  const bool acted = free_acted_;
  free_quiet_ = true;
  free_old_ = true;
  const double old = eval();
  free_old_ = false;
  eval();
  free_quiet_ = false;
  free_acted_ = acted;
  return old;
}

void DualSimplex::free_tol_refused(double ptol) const {
  const double m = free_old_margin(ptol);
  if (!(m > 0.0) || (free_recheck_ && !(m > ray_tolerance(ptol, false)))) return;
  g_free_tol_rays.fetch_add(1, std::memory_order_relaxed);
  free_refused_ = true;
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark ff refused");
}

// The margin of the ray sb_y_ by MILP_FARKAS_STRICT's rule or the charged one: above 0 if it proves the LP infeasible.
// *unc (MILP_CUT_ROWTOL=128: the margin is less D): the margin without D, -inf if nothing was charged.
//
// MILP_LP_SAFE_EXACT=1 (T-0212): a ray the plain evaluation refuses is evaluated error-free, and is a proof where its
// margin is above what the points the solver takes may miss the LP by (ray_tolerance). Most rays that the plain
// rounding term (about eps times the ray's terms) refuses are proofs within that only: without the condition the
// search fuzz's involution models (columns shifted by 1e9) lost their optimum, 12 of 36000, to margins of 1e-8 to
// 0.04 where the tolerance is worth 5e-7 to 3. MILP_FARKAS_TOL does not catch them: it is the scaled tolerance.
// *exact: the margin returned is such a ray's (ray_rechecked(): nothing is learned from it).
// Not at MILP_LP_SAFE_EXACT=2 (the plain margin, as at 0; the default from T-0526 to T-0530). Without
// MILP_RAY_INT_TOL such rays, 1.1 to 2.4 times ray_tolerance, closed every node that held the point the solver would
// take on near_parallel fuzz models whose equations integer columns meet only fractionally at 1e-8 (ray_tolerance gave
// integer columns no slack; T-0523). MILP_RAY_INT_TOL (T-0524, on by default since T-0530 with =1) gives them their
// slack, and those rays are refused: the plain margin is returned.
double DualSimplex::ray_margin(bool strict, double ptol, double* unc, bool* exact) const {
  *exact = false;
  const auto eval = [&](bool ex) {
    const double v = strict ? lagrangian_safe(sb_y_, farkas_tau_, false, true, carry_lazy_, true, ex)
                            : lagrangian_safe(sb_y_, farkas_tau_, false, safe_strict_, carry_lazy_, false, ex);
    *unc = sb_carry_ > 0.0 ? sb_unc_ : -kInf;
    return v;
  };
  const double plain = eval(false);
  if (plain > 0.0 || !safe_exact_rays()) return plain;
  const double plain_unc = *unc;
  const double v = eval(true);
  if (!free_quiet_) g_exact_rays.fetch_add(1, std::memory_order_relaxed);
  double ints = 0.0;
  const double tol = v > 0.0 || *unc > 0.0 ? ray_tolerance(ptol, true, &ints) : kInf;
  if (v > tol) {
    *exact = true;
    return v;
  }
  // MILP_RAY_INT_TOL refused it (statistics, trace; not in free_old_margin's evaluations)
  if (ints > 0.0 && v > tol - ints && !free_quiet_) count_ray_int_refused();
  // The plain margin, and with it the plain margin without D, unless only the error-free one shows that the rows
  // widened by their carries may have another ray.
  if (!(*unc > tol)) *unc = plain_unc;
  return plain;
}

// What the points the solver takes may miss the LP by, on the ray just evaluated (sb_y_, sb_r_ = A^T y): the model's
// 1e-6, unscaled, on every row and continuous column, or the solve's tolerance if that is larger. rounding: and 4 ulp
// of each row's largest term (over its column's box, or the column's value where that is infinite), by which a point
// may miss a row whose activity is rounded (t0164_near_integral4956: a row of 1e10, a margin of 1.3e-6 against 1.7e-7
// without this).
//
// MILP_RAY_INT_TOL (T-0524, on by default since T-0530): a MIP's integer columns (set_integer_columns) count too, by
// the integrality tolerance the search accepts points with (Tolerances::integrality; at least the tolerance above):
// the points the solver takes
// have them fractional within that, and stand that far beyond a branched bound. Without it they count for nothing
// ("integers stay"), and near_parallel 1430005 #2768's optimum, c1 = 68183050.00000006, meets its equation (terms of
// 3.3e13) only through that 6e-8: with c1 integer the row misses by 0.0314, beyond 4 ulp (0.0156). Rays that only the
// error-free evaluation proves, at 1.1 times the tolerance without the integers, closed every node holding it (T-0523).
// *ints: the integer columns' share of the result (0 without the switch).
double DualSimplex::ray_tolerance(double ptol, bool rounding, double* ints) const {
  const double tol = std::max(ptol, Tolerances{}.primal_feas);
  const bool with_ints = ray_int_tol_enabled();
  const double itol = std::max(tol, Tolerances{}.integrality);
  double budget = 0.0, ib = 0.0;
  for (Index i = 0; i < m_; ++i) budget += std::abs(sb_y_[i]) * tol;
  for (Index j = 0; j < n_; ++j) {
    if (!int_col(j)) {
      budget += std::abs(sb_r_[j]) * (tol / col_scale(j));  // the model's tolerance, on a scaled column too
    } else if (with_ints) {  // without MILP_RAY_INT_TOL integers stay (set_integer_columns)
      const double t = std::abs(sb_r_[j]) * (itol / col_scale(j));
      budget += t;
      ib += t;
    }
  }
  if (ints != nullptr) *ints = ib;
  if (!rounding) return budget;
  for (Index i = 0; i < m_; ++i) {
    if (sb_y_[i] == 0.0) continue;
    double big = 0.0;
    for (Index p = At_.begin(i); p < At_.end(i); ++p) {
      const Index j = At_.index[p];
      double x = is_finite(lb_[j]) && is_finite(ub_[j]) ? 0.0 : std::abs(x_[j]);
      if (is_finite(lb_[j])) x = std::max(x, std::abs(lb_[j]));
      if (is_finite(ub_[j])) x = std::max(x, std::abs(ub_[j]));
      big = std::max(big, std::abs(At_.value[p]) * x);
    }
    budget += std::abs(sb_y_[i]) / rscale_[i] * big * (4.0 * std::numeric_limits<double>::epsilon());
  }
  return budget;
}

// MILP_FARKAS_RECHECK (T-0477). The check's error term is a bound on its own rounding, k eps sum_i |a_ij y_i| times a
// column's bound: with columns of 1e8 it can be larger than the margin of a ray that proves the LP infeasible by far
// (T-0475: near_parallel 4730003 #4189, margin 0.884, term 2.0e4). So the ray is evaluated once more without that term,
// by the same strict rule: an entry on an infinite side gives -inf there too.
// What the check refuses for rounding is often a proof only within the tolerance a point of the model may be off by,
// and there the refusal protects the search: so the margin must exceed what that is worth, whatever MILP_FARKAS_TOL
// says and wherever its re-solve is off (LpOptions::farkas_tol_resolve). The tolerance is the model's 1e-6 on every
// row and continuous column, unscaled, or the solve's if that is larger (a fixed-integer re-solve runs at 1e-9, and
// its caller wants a point).
// It is asked only where the charged check closes the LP (verify_infeasible). Asked of every refused ray, it took away
// right answers: t0164_near_integral4956 presolved lost its optimum to a margin of 1.3e-6 against 1.7e-7 (a row of
// 1e10 holds its points no better than its own rounding), and of scaled near_parallel 4730003's 12000 cases 22 that
// were right went down a staircase to the node limit, as their searches changed.
bool DualSimplex::farkas_recheck(double ptol) const {
  g_recheck_rays.fetch_add(1, std::memory_order_relaxed);
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark fr");
  free_acted_ = false;
  free_recheck_ = true;
  const double margin = lagrangian_safe(sb_y_, farkas_tau_, false, true, carry_lazy_, true, true);
  if (!(margin > 0.0)) {
    if (free_acted_) [[unlikely]]
      free_tol_refused(ptol);  // MILP_FARKAS_FREE_TOL (statistics only)
    return false;
  }
  double ints = 0.0;
  const double tol = ray_tolerance(ptol, false, &ints);
  if (!(margin > tol)) {
    g_recheck_within.fetch_add(1, std::memory_order_relaxed);
    if (ints > 0.0 && margin > tol - ints) count_ray_int_refused();  // MILP_RAY_INT_TOL refused it
    if (free_acted_) [[unlikely]]
      free_tol_refused(ptol);  // MILP_FARKAS_FREE_TOL (statistics only)
    return false;
  }
  g_recheck_proofs.fetch_add(1, std::memory_order_relaxed);
  farkas_margin_ = margin;
  return true;
}

bool DualSimplex::farkas_strict_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_STRICT", 1.0) != 0.0;  // on by default (T-0473); 0: off
  const int o = g_strict_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_strict(int mode) { g_strict_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::farkas_recheck_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_RECHECK", 1.0) != 0.0;  // on by default (T-0473); 0: off
  const int o = g_recheck_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_recheck(int mode) { g_recheck_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::farkas_retry_cap_enabled() {
  static const bool env = lp_knob("MILP_FARKAS_RETRY_CAP", 1.0) != 0.0;  // on by default since T-0591; 0: off
  const int o = g_retry_cap_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_farkas_retry_cap(int mode) { g_retry_cap_override.store(mode, std::memory_order_relaxed); }

void DualSimplex::count_strict_node(bool root) {
  g_strict_nodes.fetch_add(1, std::memory_order_relaxed);
  if (root) g_strict_roots.fetch_add(1, std::memory_order_relaxed);
}

void DualSimplex::count_recheck_unlearned() { g_recheck_unlearned.fetch_add(1, std::memory_order_relaxed); }

bool DualSimplex::charged_proof(double ptol) const {
  double unc = -kInf;
  bool exact = false;
  return has_farkas_ && ray_margin(false, ptol, &unc, &exact) > 0.0;
}

Index DualSimplex::tiny_entry(double s, double dtol) const {
  // An entry the ratio test left out that may enter: its magnitude towards feasibility and its ratio's numerator.
  const auto admit = [&](Index j, double& aa, double& dj) {
    const int mv = move_[j];
    if (mv == 0) return false;
    const double a = arow_[j];
    aa = mv == 2 ? std::abs(a) : -s * mv * a;
    if (!(aa >= kTinyFloor && aa < 1e-9)) return false;
    const bool up = -s * a > 0.0;  // the way the entering variable moves (theta_p = (x - target) / alpha)
    if (is_finite(up ? wub_[j] : wlb_[j])) return false;
    if (j < n_ && implied_range_enabled() && is_finite(implied_side(j, up))) return false;
    dj = mv == 2 ? 0.0 : std::max(mv * d_[j], 0.0);
    return true;
  };
  double th = kInf, aa = 0.0, dj = 0.0, best = 0.0;
  for (Index t = 0; t < arow_count_; ++t)
    if (admit(arow_nz_[t], aa, dj)) th = std::min(th, (dj + dtol) / aa);
  Index q = -1;
  if (!is_finite(th)) return q;
  for (Index t = 0; t < arow_count_; ++t)
    if (admit(arow_nz_[t], aa, dj) && dj <= th * aa && aa > best) best = aa, q = arow_nz_[t];
  return q;
}

void DualSimplex::count_strict(LpStatus st) {
  g_strict_solves.fetch_add(1, std::memory_order_relaxed);
  if (st == LpStatus::Infeasible) g_strict_proofs.fetch_add(1, std::memory_order_relaxed);
  if (st == LpStatus::Optimal || st == LpStatus::CutoffReached) g_strict_points.fetch_add(1, std::memory_order_relaxed);
  if (st == LpStatus::NumericalError) g_strict_unproven.fetch_add(1, std::memory_order_relaxed);
}

LpStatus DualSimplex::farkas_tol_verdict(const LpOptions& opt) {
  // Right after farkas_verified passed: sb_y_ holds y, sb_r_ holds A^T y (unscaled). Widening a row's side by t_i
  // lowers the ray's bound by |y_i| t_i, a column's bound by |(A^T y)_j| t_j (the box's minimum moves with it).
  if (farkas_tol_mode() == 0) return LpStatus::Infeasible;
  g_farkas_tol_checked.fetch_add(1, std::memory_order_relaxed);
  const auto t0 = clock_now();
  const double ptol = opt.tol.primal_feas;
  double budget = 0.0;
  for (Index i = 0; i < m_; ++i) budget += std::abs(sb_y_[i]) * (ptol * ftol_[n_ + i] / rscale_[i]);
  for (Index j = 0; j < n_; ++j) {
    if (!int_col(j)) budget += std::abs(sb_r_[j]) * (ptol * ftol_[j]);  // integers stay (set_integer_columns)
  }
  // MILP_FARKAS_TOL_MODEL=2 (T-0564, the default since T-0566): a ray beyond that budget but within the one of the
  // model's tolerance (ptol on every row in its own units, farkas_tol_resolve's bm) is within as well; the re-solve then
  // widens by the model's tolerance at once (farkas_tol_resolve, model_only).
  const auto model_budget = [&] {
    double bm = 0.0;
    for (Index i = 0; i < m_; ++i) bm += std::abs(sb_y_[i]) * ptol;
    for (Index j = 0; j < n_; ++j) {
      if (!int_col(j)) bm += std::abs(sb_r_[j]) * (ptol / col_scale(j));
    }
    return bm;
  };
  bool model_only = false;
  if (!(farkas_margin_ <= budget) && farkas_tol_model_mode() >= 2) model_only = farkas_margin_ <= model_budget();
  g_farkas_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
  if (farkas_margin_ <= budget || model_only) {
    farkas_tol_within_ = true;
    g_farkas_tol_within.fetch_add(1, std::memory_order_relaxed);
    if (model_only) {
      g_farkas_tol_model_within.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) [[unlikely]] lptrace::line("mark fw");  // within the model's tolerance only
    }
    // MILP_FARKAS_FREE_TOL (statistics only): beyond the budgets by the old rules (the budgets are theirs too;
    // free_old_margin leaves sb_y_ and sb_r_ as the switch's own evaluation had them).
    if (free_acted_) [[unlikely]] {
      const double old = free_old_margin(ptol);
      if (old > budget && !(farkas_tol_model_mode() >= 2 && old <= model_budget())) {
        g_free_tol_within.fetch_add(1, std::memory_order_relaxed);
        free_refused_ = true;
        if (lptrace::on()) [[unlikely]]
          lptrace::line("mark ff within");
      }
    }
    if (farkas_tol_mode() >= 2 && opt.farkas_tol_resolve) {
      return farkas_tol_resolve(opt, budget > 0.0 ? farkas_margin_ / budget : 1.0, model_only);
    }
  }
  return LpStatus::Infeasible;
}

// MILP_FARKAS_TOL=2 (T-0135). The dual simplex closes an LP on a ray that is exact (the LP has no point) while
// the LP has points within the tolerance its own optimality test accepts: fuzz substitution 1150005 #6210's
// reduced root (the leaving row 1.085e-6 beyond its bound against 1e-6, where a nonbasic row of the ray may
// itself stand 2.5e-7 beyond its side), sparsify 1230102 #1525's root, #10379's strong-branching child. Such
// an LP has no exact point, so whatever is returned stands beyond some bound; its points within the tolerance
// are those of the LP with every bound widened by its tolerance t_j (ptol ftol_j).
//
// The dual simplex goes on from the basis it stopped at (dual feasible) on the LP widened by s t_j (every bound
// but a MIP's integer columns', set_integer_columns: they count in neither the ray's budget nor this), solved with
// the primal tolerance (1 - s) ptol, so its optimum has every variable within t_j of its true bounds: nonbasics
// s t_j beyond, basics at most s t_j + (1 - s) t_j. The widening's share s: twice what the ray needs (need =
// farkas_bound / its budget, the share at which this ray proves nothing; at least 1e-3), at most kWiden; if
// another ray proves that LP empty, once more with kWiden, or halfway from need to 1 where that is more (at most
// 0.99): sparsify #1525's point needs about 0.7 t, #10379's strong-branching child's ray 0.938 of its budget. The
// result is that optimum as it stands: x_ and the objective of the widened LP (a relaxation of the true LP,
// so its objective is a valid bound; s small keeps it close: #6210 -9.5000006 against -9.5), with the true
// bounds back and values_ok_ false (the next solve places the nonbasics anew). It is returned as Optimal only
// if every variable is within t_j of its true bounds and the basis is dual feasible; anything else (the
// widened LP infeasible, a limit, a failure) restores the solver as it was and closes the LP as before, never
// a NumericalError (but with MILP_FARKAS_TOL_VERIFY, below). Pivots: up to 1000 + 2m beyond the solve's, not bounded by the caller's iteration limit
// (a strong-branching probe's), as an unfinished re-solve closes the LP as before.
//
// MILP_FARKAS_TOL_VERIFY (T-0554, off): the widened LP closes the true one only if its own ray proves it empty
// (farkas_verified on the widened bounds, at the re-solve's primal tolerance), the last re-solve's ray where there were
// two. A ray that does not is no proof that the LP has no point within its tolerance: the solver is restored and the
// solve ends NumericalError (kUnverifiedProof), as an unverified ray does in verify_infeasible. The search fuzz's
// conflict models 4900005 #8193 and 4900006 #6411 (T-0553): a strong-branching child whose ray has a margin of
// 6.04e-9 against a budget of 1.43e-7; both widenings end Infeasible after 0 pivots on rays with margins of -1.21e-8
// and -1.29e-7 (a free column's entry of 1.1e-15 is under the dual ratio test's floor, so the simplex cannot pivot
// it in), and the child, which holds the optimum within the tolerance, was closed. MILP_FARKAS_TOL_VERIFY_EXACT
// (T-0575, off): such a ray is evaluated once more error-free, and closes the LP where that margin is above 0 (below).
//
// MILP_FARKAS_TOL_MODEL (T-0561; on since T-0566, at 2; 0 turns it off): t_j is the solve's tolerance, ptol min(1, s_i)
// on row i scaled by s_i, which is ptol min(1, s_i) / s_i in the row's own units: tighter than the model's ptol on a row
// scaled up. Where the re-solves above end Infeasible, once more (twice, as above) with each row widened by the model's
// tolerance (s_i ptol, scaled: max(ftol, rscale)) if that widens the LP more against the ray (sm bm > s bs: the new share
// times the ray's budget within the model's tolerance, the last share times its budget within the solve's); the check
// of the optimum then allows each row its model tolerance. Scaled sparsify
// 1430006 #3706's presolved root (T-0560): the ray's rows are scaled by 8 and 128; its margin 8.17e-7 against a budget
// of 1.05e-6 (need 0.777), but exactly (rational arithmetic on the ray) it is short by 1.17e-6, more than the whole
// budget, so no share of the solve's tolerance holds a point (the 0.9 widening leaves 2.2e-7); within the model's,
// budget 1.47e-5, the ray needs 0.056 and the 0.11 widening is optimal after 2 pivots, its point within 0.11 of the
// model's tolerance; the search then finds -8.99 (the band's optimum -8.99000033; INFEASIBLE without the switch).
//
// MILP_FARKAS_TOL_MODEL=2 (T-0564, the default since T-0566; 1 is the above unchanged): farkas_tol_verdict also counts a
// ray as within when its margin is beyond the solve's budget but within the model's (model_only). The solve's widenings above are then
// skipped (the ray itself proves each of them empty: its margin exceeds the whole budget, need > 1), and the LP is
// widened by the model's tolerance at once, as above. Scaled substitution 5610001 #4735's presolved model (T-0563):
// with the integer at its optimum's value the LP's ray, on rows scaled by 256 to 2048, has a margin of 3.49e-6
// against a scaled budget of 1.38e-6, so it never counted as within; the model's budget is 5.6e-4 (need 0.0062).
LpStatus DualSimplex::farkas_tol_resolve(const LpOptions& opt, double need, bool model_only) {
  const double ptol = opt.tol.primal_feas;
  constexpr double kWiden = 0.9;  // the largest share of the tolerance
  double s = std::min(kWiden, std::max(1e-3, 2.0 * need));
  g_farkas_tol_resolves.fetch_add(1, std::memory_order_relaxed);
  const auto t0 = clock_now();
  const DualSimplex keep(*this);
  long long copy_ns = ns_since(t0);
  const long long it0 = total_iterations_;
  add_work(static_cast<long long>(A_.nnz()) + n_ + m_);  // the copy
  LpOptions copt = opt;
  copt.iteration_limit = (total_iterations_ - iter_start_) + 1000 + 2LL * m_;
  LpStatus rs = LpStatus::Infeasible;
  const bool verify = farkas_tol_verify_enabled();
  bool unverified = false;  // MILP_FARKAS_TOL_VERIFY: the last re-solve ended Infeasible on a ray that proves nothing
  // MILP_FARKAS_TOL_MODEL (T-0561): the ray's budget within the model's tolerance (ptol on every row in its own
  // units) and within the solve's (farkas_tol_verdict's), and the share of the first the ray needs; sb_y_ and sb_r_
  // are still the ray's.
  const bool model = farkas_tol_model_enabled();
  double need_m = need, bm = 0.0, bs = 0.0;
  if (model) {
    for (Index i = 0; i < m_; ++i) {
      bm += std::abs(sb_y_[i]) * ptol;
      bs += std::abs(sb_y_[i]) * (ptol * ftol_[n_ + i] / rscale_[i]);
    }
    for (Index j = 0; j < n_; ++j) {
      if (int_col(j)) continue;
      bm += std::abs(sb_r_[j]) * (ptol / col_scale(j));
      bs += std::abs(sb_r_[j]) * (ptol * ftol_[j]);
    }
    if (bm > 0.0) need_m = farkas_margin_ / bm;
  }
  bool wide = false;  // MILP_FARKAS_TOL_MODEL: the LP is widened by the model's tolerance (on a row s_i ptol, scaled)
  const auto resolve = [&]() {
    copt.tol.primal_feas = ptol * (1.0 - s);  // the widened LP's basics stay within ptol of the true bounds
    for (Index j = 0; j < n_ + m_; ++j) {
      const double f = wide && j >= n_ ? std::max(ftol_[j], rscale_[j - n_]) : ftol_[j];
      const double h = int_col(j) ? 0.0 : s * ptol * f;
      lb_[j] = is_finite(keep.lb_[j]) ? keep.lb_[j] - h : keep.lb_[j];
      ub_[j] = is_finite(keep.ub_[j]) ? keep.ub_[j] + h : keep.ub_[j];
    }
    prop_ok_ = cp_ok_ = false;
    values_ok_ = false;
    has_farkas_ = false;
    rs = run(copt);
    if (verify) unverified = rs == LpStatus::Infeasible && !farkas_verified(copt.tol.primal_feas);
  };
  for (int attempt = 0; attempt < 2 && !model_only; ++attempt) {
    if (attempt == 1) {
      const double s1 = std::max(kWiden, std::min(0.99, 0.5 * (1.0 + need)));
      if (rs != LpStatus::Infeasible || s >= s1) break;
      s = s1;  // another ray proves the narrow widening empty, or this one needs nearly all of it
    }
    resolve();
  }
  if (model && rs == LpStatus::Infeasible) {
    // MILP_FARKAS_TOL_MODEL: no point within the solve's tolerance; within the model's, if that widens the LP more
    // against the ray (its rows scaled up). As above: twice the share the ray needs, then kWiden or halfway to 1.
    const double sm = std::min(kWiden, std::max(1e-3, 2.0 * need_m));
    if (model_only || sm * bm > s * bs) {  // model_only (MILP_FARKAS_TOL_MODEL=2): no widening above
      wide = true;
      g_farkas_tol_model.fetch_add(1, std::memory_order_relaxed);
      s = sm;
      resolve();
      const double s1 = std::max(kWiden, std::min(0.99, 0.5 * (1.0 + need_m)));
      if (rs == LpStatus::Infeasible && s < s1) {
        s = s1;
        resolve();
      }
    }
  }
  // MILP_FARKAS_TOL_VERIFY_EXACT (T-0575, off): the last widened LP's ray, refused by farkas_verified (its plain margin,
  // or its error-free one held against ray_tolerance), evaluated error-free on the widened bounds by the same rule
  // (ray_margin's eval with exact), and the LP closed Infeasible where that margin is above 0.
  // Why 0 and no ulps on top: lagrangian_safe returns s - E on unscaled data that is exact (power-of-two scales), E
  // bounding every rounding error of the evaluation (here each product split exactly by an fma and the sum
  // compensated, so E is about eps |s| plus the charges). Any x within the widened bounds that meets the widened rows
  // has 0 >= y^T side + r^T x >= s - E (r = -A^T y; y_i > 0 takes a row's lower side, y_i < 0 its upper; r_j x_j at
  // least r_j times the bound its sign takes); so a margin above 0 leaves the widened LP no point, and its rounding is
  // already in E. The one exception is farkas_verified's as well: a reduced cost on a column's infinite side within
  // the noise floor (lagrangian_safe's 'certain' test) is charged at the column's magnitude, max(1, |x_j|, |l_j|,
  // |u_j|), instead of refusing; under MILP_FARKAS_STRICT (the default) one above that floor refuses the ray. The
  // widened LP holds a MIP's integer columns at their bounds (set_integer_columns), as when MILP_FARKAS_TOL_VERIFY is
  // off; ray_tolerance's budget (the model's tolerance again, on every row and column) is not asked: the LP is the
  // widened one already, and its emptiness is all the re-solve asks (off, the simplex's word is taken for it).
  // T-0571: lift_round #10332's leaf, three widenings refused at plain margins of -9.1e-12 .. -8.2e-8, error-free
  // +2.1e-11 .. +1.2e-7 (here, MODEL=2: plain -1.4e-11, this margin +1.6e-11, closed). The search fuzz's conflict
  // #8193 and #6411 (T-0553), whose answers the refusal cures, have rays negative error-free as well (this form, t1
  // det, MODEL=2: -1.40e-7 .. -1.29e-7 and -2.8e-8 .. -1.8e-8) and stay refused.
  bool exact_closed = false;
  double exact_margin = std::numeric_limits<double>::quiet_NaN();  // for the trace
  if (unverified && has_farkas_ && farkas_tol_verify_exact_mode() != 0) {
    exact_margin = farkas_strict_enabled()
                       ? lagrangian_safe(sb_y_, farkas_tau_, false, true, carry_lazy_, true, true)
                       : lagrangian_safe(sb_y_, farkas_tau_, false, safe_strict_, carry_lazy_, false, true);
    if (exact_margin > 0.0) unverified = false, exact_closed = true;
  }
  const auto r0 = clock_now();
  lb_ = keep.lb_;
  ub_ = keep.ub_;
  prop_ok_ = cp_ok_ = false;
  wlb_ = lb_;
  wub_ = ub_;
  copy_ns += ns_since(r0);
  bool ok = rs == LpStatus::Optimal;
  double worst = 0.0;  // the largest distance beyond a true bound, in tolerances
  for (Index j = 0; ok && j < n_ + m_; ++j) {
    const double t = ptol * (wide && j >= n_ ? std::max(ftol_[j], rscale_[j - n_]) : ftol_[j]);
    const double beyond = std::max(lb_[j] - x_[j], x_[j] - ub_[j]);
    if (!(beyond <= t)) ok = false;  // NaN too
    worst = std::max(worst, beyond / t);
  }
  if (ok) ok = count_dual_infeasibilities(false, true) == 0;
  const long long its = total_iterations_ - it0;
  g_farkas_tol_iterations.fetch_add(its, std::memory_order_relaxed);
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  if (trace)
    std::fprintf(stderr,
                 "LPTRACE Farkas within tolerance: need %.3g, widened by %.3g t%s: %s after %lld it, objective %.12g, "
                 "worst %.3g t, %s\n",
                 wide ? need_m : need, s, wide ? " of the model's tolerance" : "", to_string(rs), its,
                 objective() + obj_offset_, worst,
                 ok                ? "optimal"
                 : capped_         ? "not closed: stopped at the node LP cap"
                 : unverified      ? "not closed: its ray does not verify"
                                   : "closed as infeasible");
  if (trace && !std::isnan(exact_margin)) {  // MILP_FARKAS_TOL_VERIFY_EXACT
    std::fprintf(stderr, "LPTRACE Farkas within tolerance: the refused widened ray error-free: margin %.6g (%.6g), %s\n",
                 exact_margin, farkas_margin_, exact_closed ? "closed" : "refused");
  }
  if (lptrace::on()) [[unlikely]] {
    lptrace::line("ftol s=%.17g st=%s it=%lld ok=%d", s, to_string(rs), its, static_cast<int>(ok));
    if (wide) lptrace::line("mark fm");     // MILP_FARKAS_TOL_MODEL widened the LP by the model's tolerance
    if (unverified) lptrace::line("mark fv");  // MILP_FARKAS_TOL_VERIFY refused the widened LP's ray
    if (exact_closed) lptrace::line("mark fe");  // MILP_FARKAS_TOL_VERIFY_EXACT closed it on its error-free margin
  }
  if (!ok) {
    const long long iters = total_iterations_, work = work_;
    const bool free_refused = free_refused_;  // MILP_FARKAS_FREE_TOL (statistics): set only, never cleared in a solve
    // MILP_NODE_LP_CAP (T-0591): a re-solve stopped at the node LP's cap gave no verdict on the widened LP, so the
    // solve stops at the cap as any other (TimeLimit, capped()): the search puts the node back or branches it without
    // its LP (node_capped). Taken as Infeasible, the node was closed with the optimum inside: search fuzz conflict
    // 5910005 #239 (MILP_LMIP=0, the cap forced to its minimum 2000): node 2's re-solve stopped after 0 iterations,
    // and the answer was -4.934 against -8.
    const bool cap_stop = rs == LpStatus::TimeLimit && capped_;
    const auto k0 = clock_now();
    *this = keep;
    total_iterations_ = iters;
    work_ = work;
    free_refused_ = free_refused;
    g_farkas_tol_copy_ns.fetch_add(copy_ns + ns_since(k0), std::memory_order_relaxed);
    g_farkas_tol_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
    if (cap_stop) {
      has_farkas_ = false;
      farkas_tol_within_ = false;
      capped_ = true;
      lim_kind_ = 3;
      return LpStatus::TimeLimit;
    }
    if (unverified) {  // MILP_FARKAS_TOL_VERIFY: the widened LP's ray proves nothing, so neither does the solve
      g_farkas_tol_unverified.fetch_add(1, std::memory_order_relaxed);
      has_farkas_ = false;
      farkas_tol_within_ = false;
      return fail(kUnverifiedProof);
    }
    // A widened LP that ends Unbounded closes as Infeasible too. T-0894 tried leaving it open (MILP_FARKAS_TOL_UNBD,
    // removed): it cured copyb 8510011 #1924 and #9796, which MILP_FARKAS_INF_FLOOR cures as well, but on the adversary
    // family forced (a row that misses its side by less than the widening, beside a problem with a ray) the widening
    // makes that row feasible, the widened LP is truly unbounded, and 620 of 14,620 right INFEASIBLE answers ended
    // NUMERIC; 12 presolve fuzz cases (seeds 8940101-3) ran to the node limit or ended NUMERIC.
    if (exact_closed) g_farkas_tol_exact.fetch_add(1, std::memory_order_relaxed);
    return LpStatus::Infeasible;
  }
  g_farkas_tol_copy_ns.fetch_add(copy_ns, std::memory_order_relaxed);
  // x_ is the widened LP's point (nonbasics on the widened bounds): the next solve places them anew.
  values_ok_ = false;
  moves_.clear();
  has_farkas_ = false;
  has_ray_ = false;
  farkas_tol_within_ = false;
  fail_reason_ = "";
  g_farkas_tol_optimal.fetch_add(1, std::memory_order_relaxed);
  if (wide) g_farkas_tol_model_optimal.fetch_add(1, std::memory_order_relaxed);
  g_farkas_tol_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
  return LpStatus::Optimal;
}

LpStatus DualSimplex::verify_infeasible(const LpOptions& opt) {
  g_farkas_checked.fetch_add(1, std::memory_order_relaxed);
  auto t0 = clock_now();
  const bool verified = farkas_verified(opt.tol.primal_feas);
  g_farkas_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
  if (verified) return farkas_tol_verdict(opt);
  if (carry_ray_widens()) return carry_widen_ray(opt);
  // MILP_FARKAS_STRICT: a ray refused that is a proof with its charges.
  const bool strict = farkas_strict_enabled();
  const bool charged = strict && charged_proof(opt.tol.primal_feas);
  // MILP_FARKAS_RECHECK: once more error-free where the charges close the LP, so that no LP is called infeasible that
  // is not without MILP_FARKAS_STRICT. The first ray is kept: the retry's can pass with charges alone (#4189's).
  const bool recheck = strict && farkas_recheck_enabled();
  std::vector<double> first;
  const double first_sign = farkas_sign_;
  if (charged) {
    strict_hit_ = true;
    g_strict_rays.fetch_add(1, std::memory_order_relaxed);
    if (recheck && farkas_recheck(opt.tol.primal_feas)) {
      ray_rechecked_ = true;
      return farkas_tol_verdict(opt);
    }
  } else if (recheck && has_farkas_) {
    first = farkas_;
  }
  const bool retry = factor_updated();
  if (retry) {
    // Once more from a fresh factorization (an updated one may have drifted).
    has_factor_ = false;
    has_farkas_ = false;
    t0 = clock_now();
    LpOptions ropt = opt;
    // MILP_FARKAS_RETRY_CAP: the retry of a ray that was not charged has the same limit (T-0559: momentum1's ran
    // 554 s; a tree worker's LP has no work limit).
    const bool capped = charged || farkas_retry_cap_enabled();
    if (capped) {
      // This ray closed the LP before, so the search for another has a limit (T-0347: one took a million pivots).
      const long long cap = (total_iterations_ - iter_start_) + 1000 + 2LL * m_;
      ropt.iteration_limit = opt.iteration_limit >= 0 ? std::min(opt.iteration_limit, cap) : cap;
    }
    // Below its cap the uncharged retry runs as without the switch: dual_loop keeps its cycle watch, which an
    // iteration limit turns off.
    if (capped && !charged && opt.iteration_limit < 0) retry_cap_ = ropt.iteration_limit;
    LpStatus st = run(ropt);
    retry_cap_ = -1;
    if (st == LpStatus::IterationLimit && capped &&
        !(opt.iteration_limit >= 0 && total_iterations_ - iter_start_ >= opt.iteration_limit)) {
      if (!charged) g_farkas_retry_capped.fetch_add(1, std::memory_order_relaxed);
      st = fail(kUnverifiedProof);
    }
    ray_charged_ = charged && st == LpStatus::NumericalError;
    g_farkas_retry_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
    t0 = clock_now();
    const bool ok = st == LpStatus::Infeasible ? farkas_verified(opt.tol.primal_feas)
                                               : st == LpStatus::Optimal || st == LpStatus::CutoffReached;
    g_farkas_ns.fetch_add(ns_since(t0), std::memory_order_relaxed);
    if (ok) {
      g_farkas_retried_ok.fetch_add(1, std::memory_order_relaxed);
      return st == LpStatus::Infeasible ? farkas_tol_verdict(opt) : st;
    }
    if (st == LpStatus::Infeasible && carry_ray_widens()) return carry_widen_ray(opt);
    if (st != LpStatus::Infeasible) {  // a limit or a failure of its own
      g_farkas_failed.fetch_add(1, std::memory_order_relaxed);
      return st;
    }
  }
  ray_charged_ = strict && charged_proof(opt.tol.primal_feas);
  if (retry && ray_charged_) {  // the retry's ray (the first was counted above)
    strict_hit_ = true;
    g_strict_rays.fetch_add(1, std::memory_order_relaxed);
    bool proof = recheck && farkas_recheck(opt.tol.primal_feas);
    ray_rechecked_ = proof;
    if (!proof && !first.empty()) {
      farkas_ = first;
      farkas_sign_ = first_sign;
      proof = farkas_verified(opt.tol.primal_feas);
      if (!proof) ray_rechecked_ = proof = farkas_recheck(opt.tol.primal_feas);
    }
    if (proof) {
      ray_charged_ = false;
      g_farkas_retried_ok.fetch_add(1, std::memory_order_relaxed);
      return farkas_tol_verdict(opt);
    }
  }
  g_farkas_failed.fetch_add(1, std::memory_order_relaxed);
  has_farkas_ = false;
  return fail(kUnverifiedProof);
}

LpStatus DualSimplex::carry_widen_ray(const LpOptions& opt) {
  // The ray holds at the carried rows' tight sides only: widen them and go on from the basis (the dual simplex
  // finds a new ray, or a point, of the widened LP). The widened LP charges no carry, so this recurses at most once.
  g_carry_rays.fetch_add(1, std::memory_order_relaxed);
  widen_carried_rows();
  has_farkas_ = false;
  const long long it0 = total_iterations_;
  const LpStatus st = run(opt);
  g_carry_iterations.fetch_add(total_iterations_ - it0, std::memory_order_relaxed);
  if (st == LpStatus::Infeasible) return verify_infeasible(opt);
  return st;
}

bool DualSimplex::unbounded_check_enabled() {
  static const bool on = lp_knob("MILP_UNBOUNDED_CHECK", 1.0) != 0.0;
  return on;
}

bool DualSimplex::unb_ray_old() {
  static const bool old = lp_knob("MILP_UNB_RAY_OLD", 0.0) != 0.0;
  return old;
}

bool DualSimplex::primal_ray(std::vector<double>& d) const {
  if (!has_ray_) return false;
  d = ray_;
  if (!cscale_.empty()) [[unlikely]] {  // the model's units, the entering variable's entry as it was
    const double sq = ray_q_ >= 0 && ray_q_ < n_ ? cscale_[ray_q_] : 1.0;
    for (Index j = 0; j < n_; ++j) d[j] *= cscale_[j] / sq;
  }
  return true;
}

bool DualSimplex::unbounded_verified(const LpOptions& opt) {
  g_unbounded_checked.fetch_add(1, std::memory_order_relaxed);
  has_ray_ = false;
  const Index q = unb_q_;
  const double dir = unb_dir_;
  unb_q_ = -1;
  ray_q_ = q, ray_dir_ = dir, ray_sigma_ = 0.0;  // what ray_verify looks at again
  unb_drop_.clear();
  unb_held_.clear();
  // Fresh factorization (an updated one may have drifted, or the loop pivoted into a near-singular basis),
  // values and reduced costs: also what the solve goes on from if the ray fails.
  bool ok = !factor_updated() || refactor();  // false: singular, columns were replaced (another basis)
  compute_primal();
  compute_duals();
  ok = ok && q >= 0 && q < n_ + m_ && status_[q] != VarStatus::Basic && (dir == 1.0 || dir == -1.0);
  // A primal feasible point, by the test of the final Optimal verdict.
  for (Index p = 0; p < m_ && ok; ++p) {
    const Index j = basic_[p];
    const double t = opt.tol.primal_feas * ftol_[j];
    ok = x_[j] >= lb_[j] - t && x_[j] <= ub_[j] + t;  // also false on a NaN
  }
  // The ray d: d_q = dir, d_B = -dir B^{-1} a_q, zero elsewhere. It may not move q towards a finite bound.
  ok = ok && !(dir > 0.0 ? is_finite(ub_[q]) : is_finite(lb_[q]));
  if (!ok) {
    g_unbounded_failed.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  column(q, alpha_);
  lu_.ftran(alpha_, dens_col_);
  const std::vector<double>& alpha = alpha_.dense;
  double big = 1.0;
  for (Index k = 0; k < alpha_.count; ++k) big = std::max(big, std::abs(alpha[alpha_.nz[k]]));
  // Recession cone of the true bounds: entries up to 1e-9 of the largest count as zero (the primal ratio tests
  // ignore entries up to 1e-9, primal2_loop 1e-9 of the column's largest).
  const double tau = 1e-9 * big;
  // The objective along the ray, and the magnitude of its terms.
  double obj = cost_[q] * dir, obj_abs = std::abs(cost_[q]);
  // [A I] d = 0 row by row (r: the residual, s: the magnitude of its terms), as primal_residuals_small.
  std::vector<double>& r = tau_.dense;
  std::vector<double>& s = flipcol_.dense;
  tau_.clear();
  flipcol_.clear();
  long long touched = alpha_.count;
  const auto add_column = [&](Index j, double dj) {
    if (j < n_) {
      for (Index e = A_.begin(j); e < A_.end(j); ++e) {
        const double t = A_.value[e] * dj;
        r[A_.index[e]] += t;
        s[A_.index[e]] += std::abs(t);
      }
      touched += A_.end(j) - A_.begin(j);
    } else {
      r[j - n_] += dj;
      s[j - n_] += std::abs(dj);
    }
  };
  add_column(q, dir);
  // dropped: the entries counted as zero (towards a finite bound by at most tau), whose positions are kept unless
  // the old rule is asked for (MILP_UNB_RAY_OLD=1: their size alone decides).
  const bool judge = !unb_ray_old();
  for (Index k = 0; k < alpha_.count && ok; ++k) {
    const Index p = alpha_.nz[k];
    const double dj = -dir * alpha[p];
    if (dj == 0.0) continue;
    const Index j = basic_[p];
    if ((dj > tau && is_finite(ub_[j])) || (dj < -tau && is_finite(lb_[j])) || !std::isfinite(dj)) ok = false;
    else if (judge && (dj > 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j]))) unb_drop_.push_back(p);
    obj += cost_[j] * dj;
    obj_abs += std::abs(cost_[j] * dj);
    add_column(j, dj);
  }
  for (Index i = 0; i < m_ && ok; ++i) ok = std::abs(r[i]) <= 1e-9 * (big + s[i]);
  if (ok && !unb_drop_.empty()) {
    // The ray certified is d with the dropped entries set to zero, so none of them may be what holds a row: each of
    // its terms in the rows at most 1e-9 of the row's terms plus 1e-9 of the largest row's (the ray's own scale in
    // the rows, not big, its largest entry). A free column whose coefficients are 1e-9 of the others' in its rows
    // makes every term of its ray small there, and tau took the entry that holds the row for zero (T-0147: the
    // equation 0.534 f = 2e9 y0 + ..., where binary y0 moves by 2.7e-10 per unit of f, 0.54 in the row).
    double row_big = 0.0;
    for (Index i = 0; i < m_; ++i) row_big = std::max(row_big, s[i]);
    double obj_drop = 0.0;
    for (const Index p : unb_drop_) {
      const Index j = basic_[p];
      const double dj = -dir * alpha[p];
      bool holds = false;
      if (j < n_) {
        for (Index e = A_.begin(j); e < A_.end(j) && !holds; ++e)
          holds = std::abs(A_.value[e] * dj) > 1e-9 * (s[A_.index[e]] + row_big);
      } else {
        holds = std::abs(dj) > 1e-9 * (s[j - n_] + row_big);
      }
      if (holds) unb_held_.push_back(j);
      obj_drop += cost_[j] * dj;
    }
    // Descent along the certified ray too.
    const double obj_kept = obj - obj_drop;
    ok = unb_held_.empty() && obj_kept < -opt.tol.dual_feas * dftol_[q] && obj_kept < -1e-9 * obj_abs;
  }
  std::fill(r.begin(), r.end(), 0.0);
  std::fill(s.begin(), s.end(), 0.0);
  // Descent beyond the pricing's tolerance and beyond the cancellation in the sum.
  ok = ok && obj < -opt.tol.dual_feas * dftol_[q] && obj < -1e-9 * obj_abs;
  add_work(2 * touched + 2 * m_);
  if (!ok) {
    g_unbounded_failed.fetch_add(1, std::memory_order_relaxed);
    if (!unb_held_.empty()) {
      // The primal loop goes on from this basis: its next ratio test of q lets the held entries block.
      g_unbounded_held.fetch_add(1, std::memory_order_relaxed);
      unb_held_q_ = q, unb_held_dir_ = dir, unb_held_it_ = total_iterations_;
    }
    return false;
  }
  ray_.assign(n_, 0.0);
  if (q < n_) ray_[q] = dir;
  for (Index k = 0; k < alpha_.count; ++k) {
    const Index j = basic_[alpha_.nz[k]];
    if (j < n_) ray_[j] = -dir * alpha[alpha_.nz[k]];
  }
  for (const Index p : unb_drop_) {
    if (basic_[p] < n_) ray_[basic_[p]] = 0.0;
  }
  has_ray_ = true;
  return true;
}

namespace {
// MILP_LP_OPEN_LIST=2.
[[noreturn]] void open_list_differs(const char* loop, const char* what, long long at) {
  std::fprintf(stderr, "MILP_LP_OPEN_LIST=2: %s: a difference in %s (%lld)\n", loop, what, at);
  std::fflush(stderr);
  std::abort();
}
bool same_bits(double a, double b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }
// A test as 0 or 1, for sums and products of tests that shall not branch.
Index one_if(bool b) { return static_cast<Index>(b); }
}  // namespace

void DualSimplex::list_open() {
  constexpr double most = std::numeric_limits<double>::max();
  const Index vars = n_ + m_;
  OpenList& open = open_list_;
  if (static_cast<Index>(open.vars.size()) < vars + 1) open.vars.resize(vars + 1);
  Index* const out = open.vars.data();
  const VarStatus* const st = status_.data();
  const double *const lb = lb_.data(), *const ub = ub_.data();
  Index k = 0;
  for (Index j = 0; j < vars; ++j) {
    const Index boxed = one_if(std::abs(lb[j]) <= most) & one_if(std::abs(ub[j]) <= most);  // is_finite: no NaN either
    out[k] = j;
    k += (1 - boxed) & one_if(st[j] != VarStatus::Basic);
  }
  open.size = k;
  open.ok = true;
}

DualSimplex::Visit DualSimplex::visit_open(Index first, Index last) {
  const int mode = open_list_mode();
  if (mode == 0) return {nullptr, first, last - first};
  if (mode >= 2 && open_list_.ok) [[unlikely]] {
    const std::vector<Index> held(open_list_.vars.begin(), open_list_.vars.begin() + open_list_.size);
    list_open();
    if (static_cast<Index>(held.size()) != open_list_.size || !std::equal(held.begin(), held.end(), open_list_.vars.begin()))
      open_list_differs("a held list", "its variables", static_cast<long long>(held.size()));
  }
  if (!open_list_.ok) list_open();
  const Index* a = open_list_.vars.data();
  const Index* z = a + open_list_.size;
  if (first > 0) a = std::lower_bound(a, z, first);
  if (last < n_ + m_) z = std::lower_bound(a, z, last);
  return {a, first, static_cast<Index>(z - a)};
}

LpStatus DualSimplex::open_ray_check(const LpOptions& opt, LpStatus st) {
  const LpStatus cs = open_column_check(opt, st);
  return cs == LpStatus::Unbounded || open_ray_mode() < 2 ? cs : open_row_check(opt, st);
}

bool DualSimplex::open_ray_point(const LpOptions& opt) {
  bool point = true;
  for (Index p = 0; p < m_ && point; ++p) {
    const Index j = basic_[p];
    const double t = opt.tol.primal_feas * ftol_[j];
    point = x_[j] >= lb_[j] - t && x_[j] <= ub_[j] + t;  // also false on a NaN
  }
  add_work(m_);
  return point;
}

LpStatus DualSimplex::open_column_check(const LpOptions& opt, LpStatus st) {
  // The candidates (open_ray_enabled), the best kOpenRayCands by sigma |d_q|. A column is read only while its entries
  // leave it one: an entry of at least 2 |d_q| / tol puts sigma |d_q| within the tolerance (sigma < 2 / colmax).
  struct Cand {
    Index q;
    double dir, sigma, score;
  };
  struct Best {
    Cand best[kOpenRayCands];
    int nb = 0;
    long long cands = 0;
  };
  const auto scan = [&](const Visit& vars) {
    Best r;
    auto& [best, nb, cands] = r;
    for (Index v = 0; v < vars.count; ++v) {
      const Index q = vars[v];
      if (status_[q] == VarStatus::Basic) continue;
      const double dq = d_[q];
      if (dq == 0.0 || !std::isfinite(dq)) continue;
      const double dir = dq < 0.0 ? 1.0 : -1.0;  // the improving direction (minimization)
      if (dir > 0.0 ? is_finite(ub_[q]) : is_finite(lb_[q])) continue;
      const double tol = opt.tol.dual_feas * dftol_[q];
      const double limit = 2.0 * std::abs(dq) / tol;
      double colmax = 0.0;
      bool small = true;
      for (Index e = A_.begin(q); e < A_.end(q) && small; ++e) {
        const double a = std::abs(A_.value[e]);
        small = a < limit;
        colmax = std::max(colmax, a);
      }
      // An empty column is the pricing's own case; below 2^-1000 sigma would overflow.
      if (!small || !(colmax >= 0x1p-1000)) continue;
      int ex = 0;
      std::frexp(colmax, &ex);  // colmax in [2^(ex - 1), 2^ex)
      const double sigma = colmax < 1.0 ? std::ldexp(1.0, 1 - ex) : 1.0;
      const double score = sigma * std::abs(dq);
      if (!(score > tol)) continue;
      ++cands;
      if (nb < kOpenRayCands) {
        best[nb++] = {q, dir, sigma, score};
      } else if (score > best[nb - 1].score) {
        best[nb - 1] = {q, dir, sigma, score};
      } else {
        continue;
      }
      for (int k = nb - 1; k > 0 && best[k].score > best[k - 1].score; --k) std::swap(best[k], best[k - 1]);
    }
    return r;
  };
  const Best found = scan(visit_open(0, n_));
  const auto& [best, nb, cands] = found;
  if (open_list_mode() >= 2) [[unlikely]] {
    const Best all = scan({nullptr, 0, n_});
    if (all.cands != cands || all.nb != nb) open_list_differs("open_column_check", "the number of candidates", all.cands);
    for (int k = 0; k < nb; ++k) {
      const Cand &a = all.best[k], &b = best[k];
      if (a.q != b.q || a.dir != b.dir || !same_bits(a.sigma, b.sigma) || !same_bits(a.score, b.score))
        open_list_differs("open_column_check", "a candidate", a.q);
    }
  }
  if (cands == 0) return st;
  g_open_ray_solves.fetch_add(1, std::memory_order_relaxed);
  g_open_ray_candidates.fetch_add(cands, std::memory_order_relaxed);
  g_open_ray_tested.fetch_add(nb, std::memory_order_relaxed);
  // The point the ray starts from: the verdict's, every basic variable within the primal tolerance of its bounds (the
  // verdict's own test; the nonbasic ones are at a bound, or at zero when free).
  const bool point = open_ray_point(opt);
  if (point && lptrace::on()) [[unlikely]]
    lptrace::line("mark or");
  const lptrace::Mute mute;  // the ftrans are not the solve's
  for (int k = 0; k < nb && point; ++k) {
    bool margin = false;
    if (open_ray_proven(opt, best[k].q, best[k].dir, best[k].sigma, &margin)) {
      g_open_ray_accepted.fetch_add(1, std::memory_order_relaxed);
      if (margin) g_open_ray_margin.fetch_add(1, std::memory_order_relaxed);
      g_open_ray_refused.fetch_add(k, std::memory_order_relaxed);
      open_ray_hit_ = true;
      ray_q_ = best[k].q, ray_dir_ = best[k].dir, ray_sigma_ = 0.0;
      return LpStatus::Unbounded;
    }
  }
  g_open_ray_refused.fetch_add(nb, std::memory_order_relaxed);
  return st;
}

LpStatus DualSimplex::open_row_check(const LpOptions& opt, LpStatus st) {
  if (!has_factor_ || lu_.dim() != m_) return st;
  // The rows (open_ray_mode). Along the basis direction of row i's logical (it moves by dir, the basic variables follow)
  // the row reads sum_j a_ij d_j = -dir over the basic structurals. The terms of the sign of -dir add up to at least 1,
  // and one whose variable has a bound that way is no term of a ray, so the largest |d_j| is at least 1 / S, S the sum
  // of |a_ij| over the others. sigma is below 2 / max |d_j|, so 2 S |d_q| bounds sigma |d_q| from above.
  struct Cand {
    Index q;
    double dir, s, score;  // s: S, later sigma; score: 2 S |d_q|, later sigma |d_q|
  };
  const auto insert = [](Cand* best, int& nb, int cap, const Cand& c) {  // by score, the first found among equals
    if (nb < cap) {
      best[nb++] = c;
    } else if (c.score > best[nb - 1].score) {
      best[nb - 1] = c;
    } else {
      return;
    }
    for (int k = nb - 1; k > 0 && best[k].score > best[k - 1].score; --k) std::swap(best[k], best[k - 1]);
  };
  struct Rows {
    Cand rows[kOpenRowFtrans];
    int nr = 0;
    long long left = 0, scanned = 0;
  };
  const auto scan = [&](const Visit& vars) {
    Rows r;
    auto& [rows, nr, left, scanned] = r;
    for (Index v = 0; v < vars.count; ++v) {
      const Index q = vars[v], i = q - n_;
      if (status_[q] == VarStatus::Basic) continue;
      const double dq = d_[q];
      if (dq == 0.0 || !std::isfinite(dq)) continue;
      const double dir = dq < 0.0 ? 1.0 : -1.0;  // the improving direction (minimization)
      if (dir > 0.0 ? is_finite(ub_[q]) : is_finite(lb_[q])) continue;
      double s = 0.0;
      for (Index p = At_.begin(i); p < At_.end(i); ++p) {
        const Index j = At_.index[p];
        const double a = At_.value[p];
        if (status_[j] != VarStatus::Basic || (a * dir < 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j]))) continue;
        s += std::abs(a);
      }
      scanned += At_.end(i) - At_.begin(i);
      const double score = 2.0 * s * std::abs(dq);
      // Beyond 2^500 (no scaled row) the powers of two below might leave the range of a double.
      if (!(score > opt.tol.dual_feas * dftol_[q]) || !(s < 0x1p500)) continue;
      ++left;
      insert(rows, nr, kOpenRowFtrans, {q, dir, s, score});
    }
    return r;
  };
  const Rows found = scan(visit_open(n_, n_ + m_));
  const auto& [rows, nr, left, scanned] = found;
  if (open_list_mode() >= 2) [[unlikely]] {
    const Rows all = scan({nullptr, n_, m_});
    if (all.left != left || all.nr != nr || all.scanned != scanned)
      open_list_differs("open_row_check", "the number of candidates", all.left);
    for (int k = 0; k < nr; ++k) {
      const Cand &a = all.rows[k], &b = rows[k];
      if (a.q != b.q || a.dir != b.dir || !same_bits(a.s, b.s) || !same_bits(a.score, b.score))
        open_list_differs("open_row_check", "a candidate", a.q);
    }
  }
  if (scanned > 0) g_open_row_scanned.fetch_add(scanned, std::memory_order_relaxed);
  if (left == 0) return st;
  const long long work0 = work_;
  g_open_row_solves.fetch_add(1, std::memory_order_relaxed);
  g_open_row_rows.fetch_add(left, std::memory_order_relaxed);
  g_open_row_ftrans.fetch_add(nr, std::memory_order_relaxed);
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark ol");
  const lptrace::Mute mute;  // the ftrans are not the solve's
  // The largest structural entry of each direction, from the unit column times a power of two of about S: the entry is
  // then at least about 1/2, far above what the ftran drops (1e-14).
  ory_resize();
  const long long F = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
  const long long per = F / std::max<Index>(1, m_) + 1;
  long long work = scanned;
  Cand best[kOpenRayCands];
  int nb = 0;
  for (int k = 0; k < nr; ++k) {
    const Cand& c = rows[k];
    const double unit = c.s > 1.0 ? std::ldexp(1.0, std::ilogb(c.s)) : 1.0;
    ory_col_.clear();
    ory_col_.dense[c.q - n_] = unit;
    ory_col_.nz[ory_col_.count++] = c.q - n_;
    lu_.ftran(ory_col_, dens_col_, false);  // no spike kept, the running density left as it is
    work += std::min(F, kWorkSolve * per * ory_col_.count) + ory_col_.count;
    // big: the largest structural entry; all: the logicals' too; held: the largest structural one towards a finite bound.
    double big = 0.0, all = 0.0, held = 0.0;
    for (Index e = 0; e < ory_col_.count; ++e) {
      const Index p = ory_col_.nz[e];
      const Index j = basic_[p];
      const double dj = -c.dir * ory_col_.dense[p];
      all = std::max(all, std::abs(dj));
      if (j >= n_) continue;
      big = std::max(big, std::abs(dj));
      if (dj > 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j])) held = std::max(held, std::abs(dj));
    }
    // held: open_ray_proven refuses it, by the same measure (1e-9 of its largest entry, the logicals' included).
    if (!(big > 0x1p-100) || !std::isfinite(all) || held > 1e-9 * all) continue;
    const double sigma = std::ldexp(unit, -std::ilogb(big));
    const double score = sigma * std::abs(d_[c.q]);
    if (score > opt.tol.dual_feas * dftol_[c.q]) insert(best, nb, kOpenRayCands, {c.q, c.dir, sigma, score});
  }
  add_work(work);
  if (nb > 0 && !open_ray_point(opt)) nb = 0;  // as open_column_check's: the point the ray starts from
  g_open_row_tested.fetch_add(nb, std::memory_order_relaxed);
  for (int k = 0; k < nb && st != LpStatus::Unbounded; ++k) {
    bool margin = false;
    if (!open_ray_proven(opt, best[k].q, best[k].dir, best[k].s, &margin)) {
      g_open_row_refused.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    g_open_row_accepted.fetch_add(1, std::memory_order_relaxed);
    if (margin) g_open_row_margin.fetch_add(1, std::memory_order_relaxed);
    open_ray_hit_ = true;
    ray_q_ = best[k].q, ray_dir_ = best[k].dir, ray_sigma_ = best[k].s;
    st = LpStatus::Unbounded;
  }
  g_open_row_work.fetch_add(work_ - work0, std::memory_order_relaxed);
  return st;
}

void DualSimplex::ory_resize() {
  if (static_cast<Index>(ory_col_.dense.size()) != m_) ory_col_.resize(m_);
  if (static_cast<Index>(ory_d_.size()) != n_) ory_d_.assign(n_, 0.0);
  if (static_cast<Index>(ory_hi_.size()) != m_) {
    ory_hi_.assign(m_, 0.0);
    ory_lo_.assign(m_, 0.0);
    ory_abs_.assign(m_, 0.0);
    ory_t_.assign(m_, 0.0);
    ory_cnt_.assign(m_, 0);
    ory_inexact_.assign(m_, 0);
  }
}

bool DualSimplex::open_ray_proven(const LpOptions& opt, Index q, double dir, double sigma, bool* margin) {
  // (q may also be a logical, ray_verify's: then a_q is its unit column and no nonbasic structural moves.)
  // The ray d over [A I] (scaled rows; the row scales are powers of two): d_q = dir sigma, the basic structurals
  // d_B = -B^-1 (dir sigma a_q + sum_i t_i e_i) by the current factor, every other structural 0; the logicals are
  // taken as s = -(A d) exactly, not from the solve. Proven, error-free, for that d:
  //   (1) every structural moves only towards an infinite bound (exact sign tests; an entry of the solve towards a
  //       finite bound is set to exactly 0 when at most 1e-9 of the largest, else the candidate is refused);
  //   (2) every row's (A d)_i is exactly 0, or its sign is certain (all products and additions exact, or Dot2 with
  //       dot2_finish's error bound) and the row's side that way is infinite (the logical moves towards an infinite
  //       bound);
  //   (3) c^T d (the logicals have no cost) is certainly below -dual_feas dftol_q: the objective falls by at least the
  //       dual tolerance per unit of the sigma-scaled column.
  // Round 0 has no margins (t = 0). A row whose sign is not proven (|(A d)_i| at most 1e-9 of its terms) and whose
  // logical is nonbasic with one side infinite gets a margin t_i towards that side, so that the computed d moves the
  // row clearly into its open side: 1e-12 of its terms in round 1, 1e-9 in round 2. Any other failure refuses.
  constexpr int kRounds = 3;
  ory_resize();
  const long long F = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
  const long long per = F / std::max<Index>(1, m_) + 1;
  const double thr = opt.tol.dual_feas * dftol_[q];
  long long work = 0;
  bool proven = false;
  ory_trows_.clear();
  for (int round = 0; round < kRounds; ++round) {
    // The right-hand side sigma a_q + dir sum_i t_i e_i (d_B = -dir B^-1 of it).
    ory_col_.clear();
    for (const Index i : ory_trows_) {
      ory_col_.dense[i] = dir * ory_t_[i];
      ory_col_.nz[ory_col_.count++] = i;
    }
    const auto add_entry = [&](Index i, double v) {
      if (ory_col_.dense[i] == 0.0) ory_col_.nz[ory_col_.count++] = i;
      ory_col_.dense[i] += v;
    };
    if (q < n_) {
      for (Index e = A_.begin(q); e < A_.end(q); ++e) add_entry(A_.index[e], sigma * A_.value[e]);
    } else {
      add_entry(q - n_, sigma);
    }
    lu_.ftran(ory_col_, dens_col_, false);  // no spike kept, the running density left as it is
    work += std::min(F, kWorkSolve * per * ory_col_.count) + ory_col_.count;
    // (1) The structurals.
    const std::vector<double>& alpha = ory_col_.dense;
    double big = 1.0;
    for (Index k = 0; k < ory_col_.count; ++k) big = std::max(big, std::abs(alpha[ory_col_.nz[k]]));
    const double tau = 1e-9 * big;
    bool ok = true;
    ory_dnz_.clear();
    if (q < n_) {
      ory_d_[q] = dir * sigma;
      ory_dnz_.push_back(q);
    }
    for (Index k = 0; k < ory_col_.count && ok; ++k) {
      const Index p = ory_col_.nz[k];
      const Index j = basic_[p];
      if (j >= n_) continue;  // a logical: -(A d)_i, judged on its row
      const double dj = -dir * alpha[p];
      if (dj == 0.0) continue;
      if (!std::isfinite(dj)) {
        ok = false;
      } else if (dj > 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j])) {
        ok = std::abs(dj) <= tau;  // within tau: exactly 0 in d (the rows judge what that leaves)
      } else {
        ory_d_[j] = dj;
        ory_dnz_.push_back(j);
      }
    }
    // (2) and (3): Dot2 sums of the rows and the objective over the structurals of d.
    double chi = 0.0, clo = 0.0, cabs = 0.0;
    ory_rows_.clear();
    for (size_t k = 0; k < ory_dnz_.size() && ok; ++k) {
      const Index j = ory_dnz_[k];
      const double dj = ory_d_[j];
      exact::dot2_add(chi, clo, cost_[j], dj);
      const double cp = cost_[j] * dj;
      cabs += std::abs(cp);
      for (Index e = A_.begin(j); e < A_.end(j); ++e) {
        const Index i = A_.index[e];
        const double a = A_.value[e];
        if (ory_cnt_[i] == 0) ory_rows_.push_back(i);
        const double prod = a * dj;
        const double s = ory_hi_[i] + prod;
        const double e1 = exact::two_sum_err(ory_hi_[i], prod, s);
        const double e2 = std::fma(a, dj, -prod);
        ory_lo_[i] += e1 + e2;
        ory_hi_[i] = s;
        ory_abs_[i] += std::abs(prod);
        ++ory_cnt_[i];
        // Rounded: an addition or the product (from 2^-960 on, the product's error is a double, so fma gives it).
        if (e1 != 0.0 || e2 != 0.0 || !(std::abs(prod) >= 0x1p-960)) ory_inexact_[i] = 1;
        // A scaled entry below the normal range may have lost bits in the row's scaling: not the model's row.
        if (!(std::abs(a) >= std::numeric_limits<double>::min())) ok = false;
      }
      work += A_.end(j) - A_.begin(j);
    }
    double rh = 0.0, rl = 0.0;  // -c^T d = rh + rl within ce / 2
    const double ce = exact::dot2_finish(0.0, chi, clo, cabs, static_cast<double>(ory_dnz_.size()), rh, rl);
    ok = ok && rh - ce > thr;
    bool again = false;
    for (const Index i : ory_rows_) {
      if (ok) {
        const bool down = !is_finite(lb_[n_ + i]);  // (A d)_i > 0 allowed (the logical decreases)
        const bool up = !is_finite(ub_[n_ + i]);    // (A d)_i < 0 allowed
        int sign = 2;  // of (A d)_i; 2: not certain
        if (!ory_inexact_[i]) {
          sign = ory_hi_[i] > 0.0 ? 1 : ory_hi_[i] < 0.0 ? -1 : 0;  // exact: hi is the sum, lo is 0
        } else {
          double r_hi = 0.0, r_lo = 0.0;  // -(A d)_i
          const double e = exact::dot2_finish(0.0, ory_hi_[i], ory_lo_[i], ory_abs_[i], ory_cnt_[i], r_hi, r_lo);
          sign = r_hi + e < 0.0 ? 1 : r_hi - e > 0.0 ? -1 : 2;
        }
        if (!(sign == 0 || (down && up) || (sign > 0 && down) || (sign < 0 && up))) {
          // A margin: the logical nonbasic, one side infinite, the row's sum within 1e-9 of its terms.
          if (round + 1 < kRounds && status_[n_ + i] != VarStatus::Basic && (down || up) &&
              std::abs(ory_hi_[i]) <= 1e-9 * ory_abs_[i]) {
            const double old = std::abs(ory_t_[i]);
            const double mag = std::max({(round == 0 ? 1e-12 : 1e-9) * ory_abs_[i], 1e3 * old, 4.0 * std::abs(ory_hi_[i])});
            if (old == 0.0) ory_trows_.push_back(i);
            ory_t_[i] = up ? mag : -mag;  // d of the logical: towards its infinite side
            again = true;
          } else {
            ok = false;
          }
        }
      }
      ory_hi_[i] = ory_lo_[i] = ory_abs_[i] = 0.0;
      ory_cnt_[i] = 0;
      ory_inexact_[i] = 0;
    }
    work += 2 * static_cast<long long>(ory_rows_.size());
    proven = ok && !again;
    if (proven) {
      *margin = round > 0;
      ray_.assign(n_, 0.0);
      for (const Index j : ory_dnz_) ray_[j] = ory_d_[j];
      has_ray_ = true;
    }
    for (const Index j : ory_dnz_) ory_d_[j] = 0.0;
    if (!ok || proven) break;
  }
  for (const Index i : ory_trows_) ory_t_[i] = 0.0;
  ory_trows_.clear();
  add_work(work);
  return proven;
}

// MILP_LP_RAY_VERIFY's bounds, each relative to the sum of a row's terms |a_ij x_j| or |a_ij d_j|.
constexpr double kRayPointTol = 1e-12;  // ray_point_feasible: allowed beside the primal tolerance (rounding of x)
constexpr double kRayTight = 1e-28;     // ray_refined: a row whose sum is at most this has converged to 0
constexpr double kRayZero = 1e-22;      // ray_refined: what counts as a zero of the exact direction
constexpr int kRayZeroTests = 200;      // MILP_LP_RAY_ZERO: entries tested per proof (a btran each)
constexpr double kRayZeroDrop = 1e-13;  // ... and what an entry that the btran dropped (up to 1e-14) counts as

bool DualSimplex::ray_refused() const { return std::string_view(fail_reason_) == kUnverifiedRay; }

bool DualSimplex::unbounded_claim(LpStatus st) const {
  return st == LpStatus::Unbounded || (st == LpStatus::NumericalError && ray_refused());
}

LpStatus DualSimplex::ray_verify(const LpOptions& opt, LpStatus st) {
  bool retried = false;
  while (unbounded_claim(st)) {
    if (!unbounded_check_enabled() && !open_ray_hit_)
      ray_q_ = unb_q_, ray_dir_ = unb_dir_, ray_sigma_ = 0.0;  // not looked at so far
    g_ray_verify_claims.fetch_add(1, std::memory_order_relaxed);
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark rv");
    if (ray_confirmed(opt)) {
      fail_reason_ = "";
      st = LpStatus::Unbounded;
      break;
    }
    g_ray_verify_refused.fetch_add(1, std::memory_order_relaxed);
    has_ray_ = false;
    open_ray_hit_ = false;
    ray_sigma_ = 0.0;
    st = fail(kUnverifiedRay);
    if (retried || !unscale_rows()) {
      g_ray_verify_final.fetch_add(1, std::memory_order_relaxed);
      break;
    }
    retried = true;
    g_ray_verify_retries.fetch_add(1, std::memory_order_relaxed);
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark ru");
    fail_reason_ = "";
    st = run_checked(opt);  // the limits count from solve()'s start: the retry has what is left of them
  }
  if (retried) {
    if (st == LpStatus::Optimal) g_ray_verify_optimal.fetch_add(1, std::memory_order_relaxed);
    if (st == LpStatus::Infeasible) g_ray_verify_infeasible.fetch_add(1, std::memory_order_relaxed);
    if (st == LpStatus::Unbounded) g_ray_verify_unbounded.fetch_add(1, std::memory_order_relaxed);
    if (st == LpStatus::NumericalError) g_ray_verify_numeric.fetch_add(1, std::memory_order_relaxed);
  }
  return st;
}

bool DualSimplex::ray_confirmed(const LpOptions& opt) {
  const Index q = ray_q_;
  const double dir = ray_dir_;
  if (!has_factor_ || lu_.dim() != m_ || q < 0 || q >= n_ + m_ || status_[q] == VarStatus::Basic ||
      !(dir == 1.0 || dir == -1.0) || (dir > 0.0 ? is_finite(ub_[q]) : is_finite(lb_[q])))
    return false;
  if (!ray_point_feasible(opt)) {
    g_ray_verify_point.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  const lptrace::Mute mute;  // the ftrans are not the solve's
  // The entering column scaled so that its largest entry is in [1, 2), as open_ray_check's: what the ftran drops
  // (entries up to 1e-14) is then small beside the column, not beside 1.
  double colmax = q < n_ ? 0.0 : 1.0;
  if (q < n_) {
    for (Index e = A_.begin(q); e < A_.end(q); ++e) colmax = std::max(colmax, std::abs(A_.value[e]));
  }
  int ex = 1;
  if (colmax > 0.0 && colmax < 1.0) std::frexp(colmax, &ex);
  // A row's ray that open_row_check proved (MILP_LP_OPEN_RAY=2): the scale it was proven with, since the gain per unit of
  // the row itself is within the tolerance.
  const double sigma = ray_sigma_ > 0.0 ? ray_sigma_ : std::ldexp(1.0, std::min(1 - ex, 1000));
  bool margin = false;
  if (open_ray_proven(opt, q, dir, sigma, &margin)) {
    g_ray_verify_proven.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  if (ray_refined(opt, q, dir, sigma)) {
    g_ray_verify_refined.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  if (ray_single_column(opt)) {
    g_ray_verify_column.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  return false;
}

bool DualSimplex::row_ray_proven(Index row, double dir, const std::vector<double>& cost, const LpOptions& opt) {
  const Index q = n_ + row;
  has_ray_ = false;
  if (!has_factor_ || lu_.dim() != m_ || status_[q] == VarStatus::Basic) return false;
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark ry");
  const lptrace::Mute mute;  // the ftrans are not the solve's
  std::vector<double> c(cost);
  c.resize(static_cast<size_t>(n_) + m_, 0.0);
  if (!cscale_.empty()) [[unlikely]]
    for (Index j = 0; j < n_; ++j) c[j] *= cscale_[j];
  std::swap(cost_, c);
  const double lb = std::exchange(lb_[q], -kInf), ub = std::exchange(ub_[q], kInf);
  bool margin = false;
  const bool proven = open_ray_proven(opt, q, dir, 1.0, &margin) || ray_refined(opt, q, dir, 1.0);
  ray_q_ = q, ray_dir_ = dir, ray_sigma_ = 0.0;  // primal_ray's units
  lb_[q] = lb, ub_[q] = ub;
  std::swap(cost_, c);
  return proven;
}

bool DualSimplex::ray_single_column(const LpOptions& opt) {
  add_work(n_);
  for (Index j = 0; j < n_; ++j) {
    const double dir = cost_[j] > 0.0 ? -1.0 : 1.0;
    if (cost_[j] == 0.0 || (dir > 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j]))) continue;
    double colmax = 0.0;
    bool open = true;
    Index e = A_.begin(j);
    for (; e < A_.end(j) && open; ++e) {
      const double a = A_.value[e];
      if (a == 0.0) continue;
      const Index i = n_ + A_.index[e];
      open = !is_finite((a > 0.0) == (dir > 0.0) ? lb_[i] : ub_[i]);  // the logical is -(A x)_i
      colmax = std::max(colmax, std::abs(a));
    }
    add_work(e - A_.begin(j));
    // A scaled entry below the normal range may have become 0: not the model's column (as in unscale_rows).
    if (!open || (colmax > 0.0 && !(colmax >= std::numeric_limits<double>::min()))) continue;
    int ex = 1;
    if (colmax > 0.0 && colmax < 1.0) std::frexp(colmax, &ex);
    if (!(std::ldexp(std::abs(cost_[j]), std::min(1 - ex, 1000)) > opt.tol.dual_feas * dftol_[j])) continue;
    ray_.assign(n_, 0.0);
    ray_[j] = dir;
    has_ray_ = true;
    return true;
  }
  return false;
}

bool DualSimplex::ray_point_feasible(const LpOptions& opt) {
  for (Index j = 0; j < n_; ++j) {
    const double t = opt.tol.primal_feas * ftol_[j];
    if (!(x_[j] >= lb_[j] - t && x_[j] <= ub_[j] + t)) return false;  // also on a NaN
  }
  add_work(n_ + 2 * static_cast<long long>(At_.nnz()));
  for (Index i = 0; i < m_; ++i) {
    double hi = 0.0, lo = 0.0, mag = 0.0;
    for (Index p = At_.begin(i); p < At_.end(i); ++p) {
      const double v = x_[At_.index[p]];
      if (v == 0.0) continue;
      exact::dot2_add(hi, lo, At_.value[p], v);
      mag += std::abs(At_.value[p] * v);
    }
    double s_hi = 0.0, s_lo = 0.0;  // the logical's value at x: -(A x)_i
    const double e = exact::dot2_finish(0.0, hi, lo, mag, static_cast<double>(At_.end(i) - At_.begin(i)), s_hi, s_lo);
    const double t = opt.tol.primal_feas * ftol_[n_ + i] + kRayPointTol * mag + e;
    if (!(s_hi >= lb_[n_ + i] - t && s_hi <= ub_[n_ + i] + t)) return false;
  }
  return true;
}

bool DualSimplex::ray_refined(const LpOptions& opt, Index q, double dir, double sigma) {
  // The exact basic direction d' of q (d'_q = dir sigma, every other nonbasic variable 0, the logicals' too) to twice the
  // working precision: the structurals as sums ory_d_ + ory_dl_, each step the residual of the rows with a nonbasic
  // logical by Dot2, brought to size 1 by a power of two (the ftran drops entries up to 1e-14), solved and added. A step
  // that does not halve the residual has lost the entry that takes it up (64 / 2^52 on unscaled rows): from there on the
  // right-hand side is 2^40 times as large, and again at the next such step. Where that converges the basis is not
  // singular, and d' has exact zeros in those rows; the rest of d' is judged here:
  //   (1) a structural towards a finite bound only if its term is at most kRayZero of every row's terms it is in (a zero
  //       that the arithmetic leaves: the data would need 22 digits to say otherwise);
  //   (2) a row with a basic logical: the same for its sum, else the side it moves to is infinite;
  //   (3) c^T d' certainly below -dual_feas dftol_q.
  // That is the case that open_ray_proven refuses on purpose: a row with two finite sides (an equation), whose sum over
  // the rounded ray is not exactly 0 where the ray's entries are not doubles (1/3).
  //
  // MILP_LP_RAY_ZERO (T-0851): 22 digits are not enough where rows are copies of each other up to 1e-13: their exact
  // difference of a difference is 1e-27 of the terms and is all that stops the direction (copy 8:6905 and 9:3879 of the
  // adversary, bounded). So what passes as a zero of (1) or (2) is measured against what the arithmetic can leave. The
  // entry v of basic position p differs from the exact one by rho^T r, with rho = B^-T e_p and r the residuals of the
  // rows with a nonbasic logical, each known within its Dot2 error: |v| above the sum of |rho_i| |r_i| is no zero, and
  // its sign is certain. Two steps beyond kRayTight bring r down to that error first. Four times the sum: rho is a plain
  // btran's, from a factor that contracts the residuals at every step.
  // Those two steps can also bring in a column, and with it a row, that was 0 until then: round-off, 1e-33 of the
  // direction, but all that its row has, so neither kRayTight nor kRayZero can be asked of it (a true ray was refused:
  // near_rays 8510102, case 9105). Without the switch it is the 0 that it was; with it, 0 unless the error test says no.
  constexpr int kSolves = 12;
  const bool zero_test = ray_zero_enabled();
  int more = zero_test ? 2 : 0, tested = 0;  // steps to go once tight; entries tested
  bool held = false;                         // zero_test: tight was reached, ory_held_ is set
  // What the steps beyond kRayTight brought in: column j, or row i as n_ + i.
  const auto late = [&](Index v) { return held && !ory_held_[v]; };
  ory_resize();
  if (static_cast<Index>(ory_dl_.size()) != n_) ory_dl_.assign(n_, 0.0), ory_in_.assign(n_, 0);
  const long long F = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
  const long long per = F / std::max<Index>(1, m_) + 1;
  long long work = 0;
  ory_dnz_.clear();
  const auto add_to = [&](Index j, double v) {
    if (!ory_in_[j]) ory_in_[j] = 1, ory_dnz_.push_back(j);
    const double s = ory_d_[j] + v;
    const double t = exact::two_sum_err(ory_d_[j], v, s) + ory_dl_[j];
    const double h = s + t;
    ory_dl_[j] = exact::two_sum_err(s, t, h);
    ory_d_[j] = h;
  };
  if (q < n_) add_to(q, dir * sigma);
  bool ok = true, tight = false;
  double before = kInf;  // the last step's largest residual
  int lift = 0;
  for (int solves = 0; ok; ++solves) {
    // (A d)_i, and for a logical q its own movement in its row.
    ory_rows_.clear();
    const auto add_term = [&](Index i, double a, double hi, double lo) {
      if (ory_cnt_[i] == 0) ory_rows_.push_back(i);
      exact::dot2_add(ory_hi_[i], ory_lo_[i], a, hi);
      exact::dot2_add(ory_hi_[i], ory_lo_[i], a, lo);
      ory_abs_[i] += std::abs(a * hi);
      ory_cnt_[i] += 2;
    };
    if (q >= n_) add_term(q - n_, 1.0, dir * sigma, 0.0);
    for (const Index j : ory_dnz_) {
      for (Index e = A_.begin(j); e < A_.end(j); ++e) {
        const double a = A_.value[e];
        // As in open_ray_proven: below the normal range an entry may have lost bits in the row's scaling.
        if (!(std::abs(a) >= std::numeric_limits<double>::min())) ok = false;
        add_term(A_.index[e], a, ory_d_[j], ory_dl_[j]);
      }
      work += 2 * (A_.end(j) - A_.begin(j));
    }
    tight = true;
    double worst = 0.0;
    for (const Index i : ory_rows_) {
      if (status_[n_ + i] == VarStatus::Basic) continue;
      const double r = std::abs(ory_hi_[i] + ory_lo_[i]);
      worst = std::max(worst, r);
      tight = tight && (r <= kRayTight * ory_abs_[i] || late(n_ + i));  // false on a NaN
    }
    if (zero_test && tight && !held) {
      held = true;
      ory_held_.assign(n_ + m_, 0);
      work += (n_ + m_) / 8;
      for (const Index j : ory_dnz_) ory_held_[j] = ory_d_[j] != 0.0;
      for (const Index i : ory_rows_) ory_held_[n_ + i] = ory_abs_[i] != 0.0;
    }
    if ((tight && more-- <= 0) || !ok || solves == kSolves || !(worst > 0.0) || !std::isfinite(worst))
      break;  // the rows' sums are kept
    if (worst > 0.5 * before) lift += 40;
    before = worst;
    const int ex = lift - std::ilogb(worst);
    ory_col_.clear();
    for (const Index i : ory_rows_) {
      const double r = ory_hi_[i] + ory_lo_[i];
      if (status_[n_ + i] != VarStatus::Basic && r != 0.0) {
        ory_col_.dense[i] = std::ldexp(r, ex);
        ory_col_.nz[ory_col_.count++] = i;
      }
      ory_hi_[i] = ory_lo_[i] = ory_abs_[i] = 0.0;
      ory_cnt_[i] = 0;
    }
    lu_.ftran(ory_col_, dens_col_, false);  // no spike kept, the running density left as it is
    work += std::min(F, kWorkSolve * per * ory_col_.count) + ory_col_.count;
    for (Index k = 0; k < ory_col_.count; ++k) {
      const Index p = ory_col_.nz[k];
      const double v = std::ldexp(ory_col_.dense[p], -ex);
      if (basic_[p] >= n_ || v == 0.0) continue;  // a basic logical takes up its row's sum
      add_to(basic_[p], -v);
      ok = ok && std::isfinite(ory_d_[basic_[p]]);
    }
  }
  ok = ok && tight;
  // MILP_LP_RAY_ZERO: whether the exact value at basic position p is certainly not 0, when v is what the arithmetic has
  // for it, within own / 2. The rows' sums are still there.
  const auto not_zero = [&](Index p, double v, double own) {
    if (tested == kRayZeroTests) {
      g_ray_zero_untested.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    ++tested;
    ory_col_.clear();
    ory_col_.dense[p] = 1.0;
    ory_col_.nz[ory_col_.count++] = p;
    lu_.btran(ory_col_, dens_rho_);
    double reach = 0.0;
    for (const Index i : ory_rows_) {
      if (status_[n_ + i] == VarStatus::Basic) continue;
      double r_hi = 0.0, r_lo = 0.0;
      const double e = exact::dot2_finish(0.0, ory_hi_[i], ory_lo_[i], ory_abs_[i], ory_cnt_[i], r_hi, r_lo);
      reach += (std::abs(ory_col_.dense[i]) + kRayZeroDrop) * (std::abs(r_hi) + e);
    }
    work += F + 2 * static_cast<long long>(ory_rows_.size());
    const bool certain = std::abs(v) > 4.0 * reach + own;  // false on a NaN
    g_ray_zero_tested.fetch_add(1, std::memory_order_relaxed);
    if (certain) g_ray_zero_refused.fetch_add(1, std::memory_order_relaxed);
    return certain;
  };
  // (1), and (3)'s sum.
  double chi = 0.0, clo = 0.0, cabs = 0.0;
  for (const Index j : ory_dnz_) {
    const double dj = ory_d_[j];
    if (j != q && dj != 0.0 && (dj > 0.0 ? is_finite(ub_[j]) : is_finite(lb_[j]))) {
      for (Index e = A_.begin(j); e < A_.end(j) && ok && !late(j); ++e)
        ok = std::abs(A_.value[e] * dj) <= kRayZero * ory_abs_[A_.index[e]];
      if (zero_test && ok) {
        const auto at = std::find(basic_.begin(), basic_.end(), j);
        work += m_;
        ok = at != basic_.end() && !not_zero(static_cast<Index>(at - basic_.begin()), dj, 0.0);
      }
      ory_d_[j] = 0.0;  // a zero: no part of the ray, nor of its objective
      continue;
    }
    exact::dot2_add(chi, clo, cost_[j], dj);
    exact::dot2_add(chi, clo, cost_[j], ory_dl_[j]);
    cabs += std::abs(cost_[j] * dj);
  }
  double rh = 0.0, rl = 0.0;  // -c^T d = rh + rl within ce / 2
  const double ce = exact::dot2_finish(0.0, chi, clo, cabs, 2.0 * static_cast<double>(ory_dnz_.size()), rh, rl);
  ok = ok && rh - ce > opt.tol.dual_feas * dftol_[q];
  // (2)
  for (const Index i : ory_rows_) {
    if (!ok || status_[n_ + i] != VarStatus::Basic) continue;
    double s_hi = 0.0, s_lo = 0.0;  // the logical's movement, -(A d)_i
    const double e = exact::dot2_finish(0.0, ory_hi_[i], ory_lo_[i], ory_abs_[i], ory_cnt_[i], s_hi, s_lo);
    const bool stopped = is_finite(s_hi > 0.0 ? ub_[n_ + i] : lb_[n_ + i]);
    if (!(std::abs(s_hi) <= kRayZero * ory_abs_[i] + e) && !late(n_ + i)) {
      ok = !stopped;
    } else if (zero_test && stopped && std::abs(s_hi) > e) {
      const auto at = std::find(basic_.begin(), basic_.end(), n_ + i);
      work += m_;
      ok = at != basic_.end() && !not_zero(static_cast<Index>(at - basic_.begin()), s_hi, e);
    }
  }
  for (const Index i : ory_rows_) {
    ory_hi_[i] = ory_lo_[i] = ory_abs_[i] = 0.0;
    ory_cnt_[i] = 0;
  }
  if (ok) {
    ray_.assign(n_, 0.0);
    for (const Index j : ory_dnz_) ray_[j] = ory_d_[j];
    has_ray_ = true;
  }
  for (const Index j : ory_dnz_) ory_d_[j] = ory_dl_[j] = 0.0, ory_in_[j] = 0;
  add_work(work);
  return ok;
}

bool DualSimplex::unscale_rows() {
  bool scaled = !cscale_.empty();
  for (Index i = 0; i < m_ && !scaled; ++i) scaled = rscale_[i] != 1.0;
  if (!scaled) return false;
  // Exactly the model's data again, unless a scaled number fell below the normal range and lost bits.
  const auto lost = [](double v) { return v != 0.0 && std::abs(v) < std::numeric_limits<double>::min(); };
  for (const double v : scaled_col_matrix().value) {
    if (lost(v)) return false;
  }
  for (Index i = 0; i < m_; ++i) {
    if (lost(lb_[n_ + i]) || lost(ub_[n_ + i])) return false;
  }
  if (!cscale_.empty()) [[unlikely]] {  // MILP_LP_COL_SCALE: the columns first; their dual tolerance stays as strict too
    cscale_due_ = true;  // the next solve puts all scales back (rescale_rows)
    g_col_scale_off.fetch_add(1, std::memory_order_relaxed);
    for (Index j = 0; j < n_; ++j) dftol_[j] = 1.0 / cscale_[j];
    unscale_columns();
  }
  for (Index j = 0; j < n_; ++j) {
    for (Index p = A_.begin(j); p < A_.end(j); ++p) A_.value[p] /= rscale_[A_.index[p]];
  }
  for (Index i = 0; i < m_; ++i) {
    const double rs = rscale_[i];
    for (Index p = At_.begin(i); p < At_.end(i); ++p) At_.value[p] /= rs;
    const Index j = n_ + i;
    lb_[j] /= rs, ub_[j] /= rs;
    if (i < static_cast<Index>(wide_.size())) wide_[i].first /= rs, wide_[i].second /= rs;
    // The dual tolerance stays at least as strict as on the scaled row: there it let a reduced cost up to tol pass, which
    // is tol rs here. With tol alone y - M x <= 0 with a cost of 48 on y, M = 2^43, has the dual 5.5e-12 and the LP
    // stopped Optimal where it can still fall by 7e20 (T-0693's ratio model 19313).
    ftol_[j] = 1.0;
    dftol_[j] = std::min(1.0, rs);
    rscale_[i] = 1.0;
  }
  wlb_ = lb_;
  wub_ = ub_;
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();  // MILP_LP_DUAL_FLOOR_REL: measured on the scaled rows
  floor_rejected_.clear();
  range_reject_sig_ = 0;
  implied_q_ = -1;
  unb_held_.clear();
  unscaled_ = true;  // until load() or rescale_rows: rows added from here on are not scaled either (add_rows)
  compute_pert_scale();
  set_basis(get_basis());  // the factor, the values and the steepest-edge weights go with the scales
  add_work(2 * static_cast<long long>(A_.nnz()) + m_);
  return true;
}

void DualSimplex::rescale_rows() {
  g_col_scale_back.fetch_add(1, std::memory_order_relaxed);
  // The rows hold the model's numbers (unscale_rows was exact, add_rows left later rows as they came), so each gets the
  // scale that load() or add_rows gave it, bit for bit (after add_cols or remove_cols: the one load() would give it now).
  static const bool no_scale = std::getenv("MILP_NO_LP_SCALING") != nullptr;
  for (Index i = 0; i < m_; ++i) {
    if (!no_scale)
      compute_row_scale(i, At_.index.data() + At_.begin(i), At_.value.data() + At_.begin(i), At_.end(i) - At_.begin(i));
    const double rs = rscale_[i];
    for (Index p = At_.begin(i); p < At_.end(i); ++p) At_.value[p] *= rs;
    const Index j = n_ + i;
    lb_[j] *= rs, ub_[j] *= rs;
    if (i < static_cast<Index>(wide_.size())) wide_[i].first *= rs, wide_[i].second *= rs;
    ftol_[j] = std::min(1.0, rs);
    dftol_[j] = dual_tol_factor(rs);
  }
  for (Index j = 0; j < n_; ++j) {
    for (Index p = A_.begin(j); p < A_.end(j); ++p) A_.value[p] *= rscale_[A_.index[p]];
    dftol_[j] = 1.0;
  }
  wlb_ = lb_;
  wub_ = ub_;
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  floor_rejected_.clear();
  range_reject_sig_ = 0;
  implied_q_ = -1;
  unb_held_.clear();
  unscaled_ = false;
  compute_pert_scale();
  set_basis(get_basis());  // the factor, the values and the steepest-edge weights are the unscaled LP's
  add_work(2 * static_cast<long long>(A_.nnz()) + m_);
}

bool DualSimplex::unb_held_now(Index q, double dir) {
  if (unb_held_.empty()) return false;
  unb_held_pos_.clear();
  if (q == unb_held_q_ && dir == unb_held_dir_ && total_iterations_ == unb_held_it_) {
    // Positions: a refactorization since the refusal may have renumbered them.
    for (Index p = 0; p < m_; ++p) {
      if (std::find(unb_held_.begin(), unb_held_.end(), basic_[p]) != unb_held_.end()) unb_held_pos_.push_back(p);
    }
  }
  if (unb_held_pos_.size() == unb_held_.size()) return true;
  unb_held_.clear();  // stale
  return false;
}

LpStatus DualSimplex::run(const LpOptions& opt) {
  wcost_ = cost_;
  unb_held_.clear();  // a refused ray's held entries belong to the solve that refused it
  g_solves.fetch_add(1, std::memory_order_relaxed);
  // Rows added since the factorization: bordered on, unless the factor is refactorized below anyway (the
  // values are never current then).
  if (has_factor_ && lu_.dim() != m_ && lu_.num_updates() > opt.refactor_interval / 2) has_factor_ = false;
  settle_factor();
  if (!has_factor_) g_cold_solves.fetch_add(1, std::memory_order_relaxed);
  if (values_ok_ && has_factor_ && lu_.num_updates() <= opt.refactor_interval / 2) {
    // Warm: same basis and costs as the last optimal solve, only bounds moved
    // (the working bounds equal the true ones outside of run()).
    apply_moves();
  } else {
    wlb_ = lb_;
    wub_ = ub_;
    place_all_nonbasic();
    if (!has_factor_ || lu_.num_updates() > opt.refactor_interval / 2) refactor();
    compute_duals();
    compute_primal();
  }
  values_ok_ = false;
  moves_.clear();
  if (dse_exact_) {
    // 2: all rows; 3, 4: only the rows that are primal infeasible now (the dual simplex prices
    // those; rows becoming infeasible later keep their kept (3) or unit (4) weights).
    const int exact_mode = dse_exact_;
    const bool all = dse_exact_ == 2;
    dse_exact_ = 0;
    // One solve per row: on a large basis this takes seconds (opm2-z10-s4: 160000 rows, a node LP ended
    // 0.9-1.5 s past the time limit), so the limits are checked every 256 rows. Stopped early, the request
    // stays for the next solve.
    auto out_of_time = [&] {
      return (opt.time_limit < kInf && t_timer.elapsed() - solve_start_ > opt.time_limit) ||
             (opt.stop && opt.stop->load(std::memory_order_relaxed)) || interrupted();
    };
    bool stopped = false;
    const auto w_t0 = clock_now();
    // MILP_WEIGHT_THREADS=0: off (one thread).
    static const bool wt_on = [] {
      const char* v = std::getenv("MILP_WEIGHT_THREADS");
      return !v || std::atoi(v) != 0;
    }();
    const int wt = wt_on ? std::max(opt.weight_threads, weight_threads_) : 1;
    if (all && wt > 1 && m_ >= 20000) {
      const int nt = std::min(wt, 16);
      std::atomic<Index> next{0};
      std::atomic<bool> halt{false};
      const double dens = dens_rho_;
      // Only the calling thread checks the limits (the LP's timer is per thread).
      auto work = [&](bool check) {
        HVector v;
        v.resize(m_);
        for (;;) {
          const Index p0 = next.fetch_add(256, std::memory_order_relaxed);
          if (p0 >= m_) break;
          if (check && out_of_time()) {
            halt.store(true, std::memory_order_relaxed);
            next.store(m_, std::memory_order_relaxed);
            break;
          }
          for (Index p = p0; p < std::min<Index>(p0 + 256, m_); ++p) {
            v.clear();
            v.dense[p] = 1.0;
            v.nz[v.count++] = p;
            lu_.btran(v, dens);
            double w = 0.0;
            for (Index e = 0; e < v.count; ++e) w += v.dense[v.nz[e]] * v.dense[v.nz[e]];
            dse_[p] = std::max(w, 1e-6);
          }
        }
      };
      std::vector<std::thread> pool;
      for (int t = 1; t < nt; ++t) {
        pool.emplace_back([&work, heap_to = heap::thread_redirect()] {
          heap::redirect_thread(heap_to);
          work(false);
        });
      }
      work(true);
      for (std::thread& t : pool) t.join();
      if (schedule_free_) lu_.forget_reach_forests();
      stopped = halt.load();
    } else {
      for (Index p = 0; p < m_; ++p) {
        if ((p & 255) == 0 && p > 0 && out_of_time()) {
          stopped = true;
          break;
        }
        if (!all) {
          const Index j = basic_[p];
          const double t = opt.tol.primal_feas * ftol_[j];
          if (x_[j] >= lb_[j] - t && x_[j] <= ub_[j] + t) continue;
        }
        unit_btran(p);
        double w = 0.0;
        for (Index e = 0; e < rho_.count; ++e) w += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
        dse_[p] = std::max(w, 1e-6);
      }
    }
    if (all) {
      g_weight_calls.fetch_add(1, std::memory_order_relaxed);
      g_weight_ns.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(clock_now() - w_t0).count(),
          std::memory_order_relaxed);
    }
    if (stopped) {
      dse_exact_ = exact_mode;
      return LpStatus::TimeLimit;
    }
    dse_ok_ = all;
    dse_new_.clear();
  }
  if (!dse_new_.empty()) {
    // A new row's basic logical has DSE weight ||e_r B^{-1}||^2 = 1 + ||a_B B^{-1}||^2, often far
    // above 1 (dense cuts); a weight of 1 would make the dual simplex favour the new rows.
    long long solves = 0;
    if (lu_.unit_dense(dens_rho_)) {
      // The rows' btrans take the dense loops: solved together, 8 at a time, each weight the same bits (T-0074).
      // rho_ ends as the last row's btran leaves it.
      thread_local heap::scratch_vector<Index> ps;  // past the counted heap (core/heap_count.hpp)
      thread_local heap::scratch_vector<double> ws;
      ps.clear();
      for (Index p : dse_new_)
        if (p < m_ && basic_[p] == n_ + p) ps.push_back(p);
      const Index k = static_cast<Index>(ps.size());
      ws.resize(ps.size());
      if (dse_new_check()) [[unlikely]] {
        dse_new_compare(ps.data(), k, ws.data());
      } else if (k > 0) {
        lu_.btran_unit_weights(ps.data(), k, ws.data(), &rho_);
      }
      for (Index i = 0; i < k; ++i) dse_[ps[i]] = std::max(ws[i], 1.0);
      solves = k;
    } else {
      for (Index p : dse_new_) {
        if (p >= m_ || basic_[p] != n_ + p) continue;
        unit_btran(p);
        double w = 0.0;
        for (Index e = 0; e < rho_.count; ++e) w += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
        dse_[p] = std::max(w, 1.0);
        ++solves;
      }
    }
    dse_new_.clear();
    g_row_weight_solves.fetch_add(solves, std::memory_order_relaxed);
  }
  if (kPrimalCold) {
    bool slack = true;
    for (Index p = 0; p < m_ && slack; ++p) slack = basic_[p] >= n_;
    if (slack) {
      const LpStatus st = primal_cold(opt);
      if (st == LpStatus::TimeLimit || st == LpStatus::IterationLimit) return st;
    }
  }
  boost_at_ = -1;  // also for unperturbed solves: a cold solve that ended early leaves its boost pending
  stall_window_ = -1;
  pert_mul_ = 0.0;
  pert_weighted_ = opt.perturb && root_pert_acts(opt);  // MILP_LP_PERT_NNZ_ROOT
  if (pert_weighted_) g_root_pert.fetch_add(1, std::memory_order_relaxed);
  if (opt.perturb) {
    // A long cold solve (started from a slack basis, still running after max(m/2, 5000) iterations) gets a 100x
    // larger perturbation from then on. Long cold solves of dual degenerate LPs stall with the HiGHS
    // magnitude (mzzv11's root LP: 11k-100k iterations depending on the random factors, mean 48k over
    // 12 seeds; 7.6k-14k, mean 11k with this). Applied from the start it changed the optimal vertex
    // (and the cuts) of short root LPs too (netdesign_large 0.9 -> 1.6 s; with m/2 alone neos-3381206-awhea,
    // 1.1k iterations, got a root bound 451.65 instead of 452.0 after cuts: 3 s -> time limit); warm solves keep the
    // HiGHS magnitude (larger made node LP sequences slower: more cleanup after removal).
    static const double kColdMul = [] { const char* v = std::getenv("MILP_LP_COLD_PERTURB"); return v ? std::atof(v) : 100.0; }();
    static const double kColdIters = [] { const char* v = std::getenv("MILP_LP_COLD_ITERS"); return v ? std::atof(v) : 0.5; }();
    bool cold = true;
    for (Index p = 0; p < m_ && cold; ++p) cold = basic_[p] >= n_;
    if (cold && kColdIters > 0.0) {
      perturb_costs(1.0);
      boost_at_ = iter_start_ + std::max(5000LL, static_cast<long long>(kColdIters * m_));
      boost_mul_ = kColdMul - 1.0;
      // MILP_LP_COLD_STALL: the boost comes earlier once the objective stagnates (csched008's cold root
      // sits at 171 from iteration ~100 to the boost at 5000, then finishes in 400). Unlike a share of zero
      // dual steps (productive on neos-827175), a flat objective is no progress on the true LP.
      if (kColdStall > 0.0) {
        stall_window_ = std::max(500LL, static_cast<long long>(kColdStall * m_));
        stall_ref_it_ = iter_start_;
        stall_ref_obj_ = kInf;
      }
    } else {
      perturb_costs(cold ? kColdMul : 1.0);
      if (!cold && kWarmStall > 0.0) {
        // MILP_LP_WARM_STALL: the same stagnation test on warm solves, boosting by MILP_LP_WARM_PERTURB.
        boost_at_ = std::numeric_limits<long long>::max();
        boost_mul_ = kWarmMul - 1.0;
        stall_window_ = std::max(500LL, static_cast<long long>(kWarmStall * m_));
        stall_ref_it_ = iter_start_;
        stall_ref_obj_ = kInf;
      }
    }
  }
  // A primal loop's Unbounded leaves run() only with a ray that passes unbounded_verified. One that fails: true,
  // the caller goes on from the fresh values as after an unfinished primal loop; the third failure in a solve
  // turns st into NumericalError (false: st is returned).
  int unb_failed = 0;
  const auto unbounded_rejected = [&](LpStatus& s) {
    if (s != LpStatus::Unbounded || !unbounded_check_enabled() || unbounded_verified(opt)) return false;
    static const bool unb_trace = std::getenv("MILP_LP_TRACE") != nullptr;
    if (unb_trace) std::fprintf(stderr, "LPTRACE unbounded ray rejected (%d)\n", unb_failed + 1);
    if (++unb_failed < 3) return true;
    s = fail(kUnverifiedRay);
    return false;
  };
  const Index dual_infeasible = opt.primal_first ? count_dual_infeasibilities(false, true) : 0;
  static const bool trace_first = std::getenv("MILP_LP_TRACE") != nullptr;
  if (trace_first && opt.primal_first) {
    Index pinf = 0;
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p];
      pinf += x_[j] < lb_[j] - opt.tol.primal_feas * ftol_[j] || x_[j] > ub_[j] + opt.tol.primal_feas * ftol_[j];
    }
    std::fprintf(stderr, "LPTRACE primal first: %d dual infeasible, %d primal infeasible basics, %.2fs\n", dual_infeasible,
                 pinf, t_timer.elapsed() - solve_start_);
  }
  if (dual_infeasible > 0) {
    bool primal_feasible = true;
    for (Index p = 0; p < m_ && primal_feasible; ++p) {
      const Index j = basic_[p];
      primal_feasible = x_[j] >= lb_[j] - opt.tol.primal_feas * ftol_[j] && x_[j] <= ub_[j] + opt.tol.primal_feas * ftol_[j];
    }
    if (primal_feasible) {
      // Capped (Dantzig pricing without anti-degeneracy measures can stall): a few pivots per dual
      // infeasibility, then the dual simplex takes over from the basis reached (rmatr200-p5's
      // relaxation: 20k stalling primal pivots with the cap of the primal cleanup below).
      const long long cap = std::min<long long>(1000 + m_ / 2, 1000 + 3LL * dual_infeasible);
      LpOptions popt = opt;
      popt.iteration_limit = opt.iteration_limit >= 0 ? std::min(opt.iteration_limit, cap) : cap;
      const long long it_pf = total_iterations_;
      LpStatus st = primal_loop(popt);
      if (trace_first)
        std::fprintf(stderr, "LPTRACE primal first: primal loop %s, %lld it (cap %lld), %d dual infeasible left, %.2fs\n",
                     to_string(st), total_iterations_ - it_pf, cap, count_dual_infeasibilities(false, true),
                     t_timer.elapsed() - solve_start_);
      if (unbounded_rejected(st)) st = LpStatus::NumericalError;  // the dual simplex goes on, as after a failure
      if (st == LpStatus::IterationLimit && !(opt.iteration_limit >= 0 && opt.iteration_limit <= cap)) {
        dse_.assign(m_, 1.0);  // the primal pivots do not maintain the weights
        dse_ok_ = false;
      } else if (st != LpStatus::Optimal && st != LpStatus::NumericalError) {
        return st;
      }
      if (st == LpStatus::NumericalError) {
        refactor();
        compute_duals();
        compute_primal();
      }
      if (st != LpStatus::Optimal) {
        // The dual simplex continues: exact DSE weights (unit weights made it far slower).
        for (Index p = 0; p < m_; ++p) {
          unit_btran(p);
          double w = 0.0;
          for (Index e = 0; e < rho_.count; ++e) w += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
          dse_[p] = std::max(w, 1e-6);
        }
        if (trace_first) std::fprintf(stderr, "LPTRACE primal first: DSE weights done at %.2fs\n", t_timer.elapsed() - solve_start_);
      }
    }
  }
  if (count_dual_infeasibilities(true, false) > 0) {
    if (trace_first && opt.primal_first) std::fprintf(stderr, "LPTRACE primal first: dual phase 1, %.2fs\n", t_timer.elapsed() - solve_start_);
    // Dual phase 1 on the auxiliary problem where every variable is boxed.
    for (Index j = 0; j < n_ + m_; ++j) {
      const double l = lb_[j], u = ub_[j];
      if (is_finite(l) && is_finite(u)) {
        wlb_[j] = wub_[j] = 0.0;
      } else if (is_finite(l)) {
        wlb_[j] = 0.0, wub_[j] = 1.0;
      } else if (is_finite(u)) {
        wlb_[j] = -1.0, wub_[j] = 0.0;
      } else {
        wlb_[j] = -1000.0, wub_[j] = 1000.0;
      }
      if (status_[j] == VarStatus::AtZero) status_[j] = VarStatus::AtLower;
      place_by_dual(j);
    }
    compute_primal();
    LpStatus st = dual_loop(opt, true);
    if (st != LpStatus::Optimal && st != LpStatus::Infeasible) return st;
    wlb_ = lb_;
    wub_ = ub_;
    for (Index j = 0; j < n_ + m_; ++j) {
      if (status_[j] == VarStatus::Basic) continue;
      if (!is_finite(lb_[j]) && !is_finite(ub_[j])) status_[j] = VarStatus::AtZero;
      place_by_dual(j);
    }
    compute_duals();
    compute_primal();
    if (count_dual_infeasibilities(true, false) > 0) {
      // Dual infeasible (possibly only numerically): find a primal feasible
      // point with zero costs, then let the primal simplex either reach the
      // optimum or prove unboundedness with a ray.
      std::fill(wcost_.begin(), wcost_.end(), 0.0);
      compute_duals();
      st = dual_loop(opt, false);
      if (st != LpStatus::Optimal) {
        wcost_ = cost_;
        return st;
      }
      wcost_ = cost_;
      compute_duals();
      // MILP_FARKAS_RETRY_CAP: this loop has a cap too (T-0559: momentum1's node LP, re-solved by recover_lp after
      // a capped retry, and rocI-4-11's ran here into the clock, refactorizing every few pivots). At the cap the
      // solve fails: handing over to the dual simplex would come back to an uncapped primal loop of the round loop
      // below on the same basis.
      LpOptions popt = opt;
      long long pcap = -1;
      if (farkas_retry_cap_enabled()) {
        pcap = (total_iterations_ - iter_start_) + 1000 + 2LL * m_;
        if (opt.iteration_limit >= 0 && opt.iteration_limit <= pcap) pcap = -1;  // the caller's limit comes first
        else popt.iteration_limit = pcap;
      }
      st = primal_loop(popt);
      if (pcap >= 0 && st == LpStatus::IterationLimit) {
        g_dinf_primal_capped.fetch_add(1, std::memory_order_relaxed);
        return fail("primal loop after dual phase 1 at its cap (MILP_FARKAS_RETRY_CAP)");
      }
      if (!unbounded_rejected(st) && st != LpStatus::Optimal) return st;  // rejected: the round loop goes on
    }
  }
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  int unpert_returns = 0;     // MILP_UNPERTURB_DUAL: returns to the dual simplex in this solve
  bool after_return = false;  // this round's dual loop follows such a return
  if (trace && opt.primal_first) {
    Index pinf = 0;
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p];
      pinf += x_[j] < lb_[j] - opt.tol.primal_feas * ftol_[j] || x_[j] > ub_[j] + opt.tol.primal_feas * ftol_[j];
    }
    std::fprintf(stderr, "LPTRACE primal first: the dual loop starts with %d primal infeasible basics, %lld it, %.2fs\n",
                 pinf, total_iterations_ - iter_start_, t_timer.elapsed() - solve_start_);
  }
  for (int round = 0; round < 20; ++round) {
    const long long it_r = total_iterations_;
    if (trace && round > 0) {
      Index c0 = 0;
      double w0 = 0.0, s0 = 0.0;
      primal_infeasibility(opt.tol.primal_feas, c0, w0, s0);
      std::fprintf(stderr, "LPTRACE round %d dual loop starts: %d primal infeasible basics (max %.3g, sum %.3g), %.2fs\n",
                   round, (int)c0, w0, s0, t_timer.elapsed() - solve_start_);
    }
    LpStatus st = dual_loop(opt, false);
    if (trace && (round > 0 || opt.primal_first))
      std::fprintf(stderr, "LPTRACE round %d dual loop %s %lld it, %.2fs\n", round, to_string(st), total_iterations_ - it_r,
                   t_timer.elapsed() - solve_start_);
    if (after_return) {
      g_unpert_iterations.fetch_add(total_iterations_ - it_r, std::memory_order_relaxed);
      after_return = false;
    }
    if (st != LpStatus::Optimal) return st;
    // Remove perturbation / cost shifts and check optimality w.r.t. true costs.
    // Shifts of nonbasic costs move only their own d_j; shifted basic costs
    // change the duals.
    bool basic_shifted = false;
    for (Index p = 0; p < m_ && !basic_shifted; ++p) basic_shifted = wcost_[basic_[p]] != cost_[basic_[p]];
    // duals_fresh: the duals were just recomputed from the true costs with this factorization (with the check
    // of the final verdict below, which then takes them as they are instead of computing the same values again:
    // a perturbed column entered the basis in most node solves, so every such solve did the recomputation, a
    // pass over the matrix, twice).
    bool duals_fresh = false, duals_ok = true;
    if (basic_shifted) {
      wcost_ = cost_;
      duals_ok = compute_duals(factor_updated());
      duals_fresh = true;
    } else {
      for (Index j = 0; j < n_ + m_; ++j) {
        if (wcost_[j] == cost_[j]) continue;
        d_[j] -= wcost_[j] - cost_[j];
        wcost_[j] = cost_[j];
      }
    }
    if (trace) {
      double worst = 0.0;
      Index cnt = 0, boxed = 0;
      for (Index j = 0; j < n_ + m_; ++j) {
        const VarStatus vs = status_[j];
        if (vs == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
        const double dj = d_[j];
        const double inf = vs == VarStatus::AtLower ? -dj : vs == VarStatus::AtUpper ? dj : std::abs(dj);
        if (inf > 1e-7) ++cnt, boxed += is_finite(wlb_[j]) && is_finite(wub_[j]), worst = std::max(worst, inf);
      }
      std::fprintf(stderr, "LPTRACE round %d: after unperturb %d dual infeasible (%d boxed), max %.3g, basic_shifted %d\n", round, cnt, boxed, worst, (int)basic_shifted);
    }
    // Primal cleanup (as HiGHS): the dual loop ended primal feasible, so small dual infeasibilities
    // left by removing the perturbation / cost shifts are repaired by the primal simplex from this
    // basis. Flipping the boxed ones instead makes the basis primal infeasible, and on degenerate LPs
    // the following dual loop (with new Harris shifts) leaves new dual infeasibilities: ns1830653's node
    // LPs alternated like that for 20 rounds and failed.
    static const int kFlipRounds = [] {
      const char* v = std::getenv("MILP_LP_FLIP_ROUNDS");
      return v ? std::atoi(v) : 0;
    }();
    // clean: the count just below found nothing, and nothing changed since: the same test with flips (which
    // would find and flip nothing) is not repeated (one pass over all columns per solve).
    bool clean = false;
    Index dinf = 0;  // dual infeasibilities after the unperturbation (unscaled test)
    if (round >= kFlipRounds && !(clean = (dinf = count_dual_infeasibilities(false, true)) == 0)) {
      if (kUnpertDual > 0 && unpert_returns < kUnpertDual && round + 1 < 20 && dinf >= kUnpertMin) {
        // MILP_UNPERTURB_DUAL: back to the dual simplex with a smaller perturbation instead of the primal clean-up.
        ++unpert_returns;  // a declined one counts too
        const double mul = pert_mul_ * kUnpertShrink, was = pert_mul_;
        const bool back = unperturb_return(mul, opt.tol.primal_feas);
        (back ? g_unpert_returns : g_unpert_declined).fetch_add(1, std::memory_order_relaxed);
        if (trace)
          std::fprintf(stderr, "LPTRACE round %d: %d dual infeasible: %s, perturbation x%g -> x%g, %.2fs\n", round, (int)dinf,
                       back ? "back to the dual simplex" : "flips declined", was, back ? mul : 0.0,
                       t_timer.elapsed() - solve_start_);
        if (back) {
          after_return = true;
          continue;
        }
      }
      bool primal_feasible = true;
      for (Index p = 0; p < m_ && primal_feasible; ++p) {
        const Index j = basic_[p];
        primal_feasible = x_[j] >= lb_[j] - opt.tol.primal_feas * ftol_[j] && x_[j] <= ub_[j] + opt.tol.primal_feas * ftol_[j];
      }
      if (primal_feasible) {
        // Capped (Dantzig pricing, no anti-cycling): past the cap the boxed variables are flipped instead.
        // primal2_loop does not cycle and its long clean-ups are work that has to be done (triptim1: 23k to
        // 57k pivots on 14232 rows, by the random virtual distances), so its cap is five times as far.
        // MILP_UNPERTURB_DUAL (with MILP_UNPERTURB_P2): a clean-up of many dual infeasibilities that no return
        // replaced runs primal2_loop.
        // MILP_LP_PRIMAL2_ROOT: every clean-up of the main search's first root LP does; MILP_LP_PRIMAL2_RESTART: every
        // one of a restarted root's first LP.
        const bool p2_root = opt.first_root && primal2_root_enabled();
        const bool p2_restart = opt.restart_root && primal2_restart_enabled();
        const bool p2 = kPrimal2 == 1 || p2_root || p2_restart || (kUnpertDual > 0 && kUnpertP2 && dinf >= kUnpertMin);
        const long long done = total_iterations_ - iter_start_;
        long long cap = done + 5000 + (p2 ? 10LL : 2LL) * m_;
        LpOptions copt = opt;
        copt.iteration_limit = opt.iteration_limit >= 0 ? std::min(opt.iteration_limit, cap) : cap;
        const long long it_p = total_iterations_, work_p = work_;
        if (trace) {
          double tobj = 0.0;
          for (Index j = 0; j < n_ + m_; ++j) tobj += cost_[j] * x_[j];
          std::fprintf(stderr, "LPTRACE round %d: primal cleanup starts at objective %.10g, %.2fs\n", round, tobj, t_timer.elapsed() - solve_start_);
          dbg_pzero_ = 0, dbg_snaps_ = 0, dbg_refac_worse_ = 0, dbg_snap_max_ = dbg_snap_sum_ = dbg_refac_max_ = 0.0;
        }
        if (p2) {
          st = primal2_loop(copt);
        } else {
          primal_stall_ = kPrimal2 == 2 ? (long long)kPrimal2Stall : 0;
          primal_stalled_ = false;
          primal_zero_run_ = 0;
          st = primal_loop(copt, &g_cleanup_rules);
          primal_stall_ = 0;
          g_cleanups.fetch_add(1, std::memory_order_relaxed);
          g_cleanup_iterations.fetch_add(total_iterations_ - it_p, std::memory_order_relaxed);
          if (primal_zero_run_ >= 20) g_cleanup_run20.fetch_add(1, std::memory_order_relaxed);
          if (primal_zero_run_ >= 50) g_cleanup_run50.fetch_add(1, std::memory_order_relaxed);
          if (primal_zero_run_ >= 200) g_cleanup_run200.fetch_add(1, std::memory_order_relaxed);
          if (primal_stalled_) {
            g_cleanup_handed.fetch_add(1, std::memory_order_relaxed);
            if (lptrace::on()) [[unlikely]]
              lptrace::line("mark ho");
            // primal_loop sets a leaving variable on its bound whatever its value was, so over a run of zero
            // steps its values drift: primal2_loop starts from recomputed ones.
            if (trace)
              std::fprintf(stderr, "LPTRACE round %d: primal cleanup stalled after %lld it, primal2_loop takes over\n", round,
                           total_iterations_ - it_p);
            compute_primal();
            compute_duals();
            cap = (total_iterations_ - iter_start_) + 5000 + 10LL * m_;
            copt.iteration_limit = opt.iteration_limit >= 0 ? std::min(opt.iteration_limit, cap) : cap;
            st = primal2_loop(copt);
          }
        }
        g_cleanup_all.fetch_add(1, std::memory_order_relaxed);
        g_cleanup_all_iterations.fetch_add(total_iterations_ - it_p, std::memory_order_relaxed);
        if (p2_root) {
          g_cleanup_root.fetch_add(1, std::memory_order_relaxed);
          g_cleanup_root_iterations.fetch_add(total_iterations_ - it_p, std::memory_order_relaxed);
        }
        if (p2_restart) {
          g_cleanup_restart.fetch_add(1, std::memory_order_relaxed);
          g_cleanup_restart_iterations.fetch_add(total_iterations_ - it_p, std::memory_order_relaxed);
        }
        if (dinf >= kUnpertMin) {
          g_cleanup_big.fetch_add(1, std::memory_order_relaxed);
          g_cleanup_big_iterations.fetch_add(total_iterations_ - it_p, std::memory_order_relaxed);
        }
        if (st == LpStatus::IterationLimit && !(opt.iteration_limit >= 0 && opt.iteration_limit <= cap))
          g_cleanup_capped.fetch_add(1, std::memory_order_relaxed);
        if (trace) {
          double tobj = 0.0;
          for (Index j = 0; j < n_ + m_; ++j) tobj += cost_[j] * x_[j];
          std::fprintf(stderr, "LPTRACE round %d: primal cleanup %s %lld it (%lld zero steps), objective %.10g, work %lld%s\n",
                       round, to_string(st), total_iterations_ - it_p, dbg_pzero_, tobj, work_ - work_p,
                       opt.restart_root ? ", restarted root's first LP" : "");
          // Where the clean-up left the primal values: as updated, and recomputed from the nonbasic ones with a
          // fresh solve (the updated values are put back, so the path does not change).
          Index c0 = 0, c1 = 0;
          double w0 = 0.0, s0 = 0.0, w1 = 0.0, s1 = 0.0, robj = 0.0;
          primal_infeasibility(opt.tol.primal_feas, c0, w0, s0);
          const std::vector<double> x_keep = x_;
          compute_primal();
          primal_infeasibility(opt.tol.primal_feas, c1, w1, s1);
          for (Index j = 0; j < n_ + m_; ++j) robj += cost_[j] * x_[j];
          x_ = x_keep;
          std::fprintf(stderr,
                       "LPTRACE round %d: cleanup end: %lld snaps onto a bound (max %.3g, sum %.3g); %lld refactorizations"
                       " left the values further outside (worst %.3g); primal infeasible basics %d (max %.3g, sum %.3g),"
                       " recomputed %d (max %.3g, sum %.3g, objective %.10g)\n",
                       round, dbg_snaps_, dbg_snap_max_, dbg_snap_sum_, dbg_refac_worse_, dbg_refac_max_, (int)c0, w0, s0,
                       (int)c1, w1, s1, robj);
          dbg_pzero_ = 0, dbg_snaps_ = 0, dbg_refac_worse_ = 0, dbg_snap_max_ = dbg_snap_sum_ = dbg_refac_max_ = 0.0;
        }
        if (st == LpStatus::Optimal) continue;
        // A rejected Unbounded goes on as a clean-up at its cap.
        if (!unbounded_rejected(st) &&
            (st != LpStatus::IterationLimit || (opt.iteration_limit >= 0 && opt.iteration_limit <= cap)))
          return st;
        if (!kPrimalDse) dse_.assign(m_, 1.0), dse_ok_ = false;  // the primal pivots do not maintain the weights
      }
    }
    if (clean || count_dual_infeasibilities(true, true) == 0) {
      // Never trust incrementally updated values for the final verdict: the
      // primal values must pass a residual check (else they are recomputed),
      // the duals are recomputed, and if the updated factorization leaves
      // residuals a fresh one would not, it is refactorized.
      std::vector<double> x_old;
      static const bool debug_drift = std::getenv("MILP_LP_DRIFT") != nullptr;
      if (debug_drift) x_old = x_;
      const bool fresh = !factor_updated();
      const bool refine = opt.refine || refine_enabled();
      const bool keep = refine && refine_skip() != 0;  // the residuals, for refine_primal below
      bool ok = !debug_drift && primal_residuals_small(opt.tol.primal_feas, keep);
      if (!ok) {
        compute_primal();
        ok = fresh || primal_residuals_small(opt.tol.primal_feas, keep);
      }
      // Reused: nothing they depend on (costs, basis, factorization) changed since, and the count above found
      // no dual infeasibility in them, so the count below would find none either.
      bool reused = clean && duals_fresh;
      ok = (reused ? duals_ok : compute_duals(!fresh)) && ok;
      if (!ok && !fresh) {
        refactor();
        compute_primal();
        compute_duals();
        reused = false;
      }
      if (debug_drift) {
        double drift = 0.0;
        for (Index p = 0; p < m_; ++p) drift = std::max(drift, std::abs(x_[basic_[p]] - x_old[basic_[p]]));
        if (drift > 1e-6) std::fprintf(stderr, "LP drift %.3g at optimality (round %d)\n", drift, round);
      }
      if (!reused && count_dual_infeasibilities(true, true) > 0) {
        if (trace) std::fprintf(stderr, "LPTRACE round %d: dual infeasible after recompute (fresh %d ok %d)\n", round, (int)fresh, (int)ok);
        continue;
      }
      // MILP_LP_REFINE (T-0206): the residual test above is relative to each row's terms, so it passes values whose
      // objective is still off (refine_primal); one step of refinement measures that and removes it.
      const Refined refined = refine ? refine_primal() : Refined::No;
      if (refined == Refined::Open) return fail("basic values not settled by refinement (MILP_LP_REFINE_STEPS)");
      bool primal_ok = true;
      for (Index p = 0; p < m_ && primal_ok; ++p) {
        const Index j = basic_[p];
        primal_ok = x_[j] >= lb_[j] - opt.tol.primal_feas * ftol_[j] && x_[j] <= ub_[j] + opt.tol.primal_feas * ftol_[j];
      }
      if (refined == Refined::Yes && !primal_ok) g_refine_infeasible.fetch_add(1, std::memory_order_relaxed);
      if (primal_ok) {
        values_ok_ = true;
        return LpStatus::Optimal;
      }
      if (trace) std::fprintf(stderr, "LPTRACE round %d: primal infeasible after recompute/flips\n", round);
      continue;
    }
    // The primal simplex needs a primal feasible start, which bound flips of
    // boxed variables may have destroyed. If so, shift the costs of the
    // dual infeasible variables (making the basis dual feasible) and let the
    // dual simplex restore primal feasibility first; the shifts are removed
    // at the top of the next round.
    bool primal_feasible = true;
    for (Index p = 0; p < m_ && primal_feasible; ++p) {
      const Index j = basic_[p];
      primal_feasible = x_[j] >= lb_[j] - opt.tol.primal_feas * ftol_[j] && x_[j] <= ub_[j] + opt.tol.primal_feas * ftol_[j];
    }
    if (trace) std::fprintf(stderr, "LPTRACE round %d: primal feasible %d -> %s\n", round, (int)primal_feasible, primal_feasible ? "primal loop" : "cost shifts");
    if (!primal_feasible) {
      for (Index j = 0; j < n_ + m_; ++j) {
        const VarStatus vs = status_[j];
        if (vs == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
        const double dj = d_[j];
        if ((vs == VarStatus::AtLower && dj < 0) || (vs == VarStatus::AtUpper && dj > 0) || vs == VarStatus::AtZero) {
          wcost_[j] -= dj;
          d_[j] = 0.0;
        }
      }
      continue;
    }
    const long long it_p = total_iterations_;
    st = primal_loop(opt);
    if (trace) std::fprintf(stderr, "LPTRACE round %d: primal loop %s %lld it\n", round, to_string(st), total_iterations_ - it_p);
    if (unbounded_rejected(st)) continue;  // the next round's dual loop goes on from the fresh values
    if (st != LpStatus::Optimal) return st;
  }
  return fail("no convergence after 20 rounds");
}

LpStatus DualSimplex::infeasible(bool phase1, double sign) {
  // rho_ is the row of B^{-1} of the leaving variable whose bound cannot be reached.
  if (!phase1) {
    farkas_.assign(rho_.dense.begin(), rho_.dense.begin() + m_);
    farkas_sign_ = sign;
    has_farkas_ = true;
  }
  return LpStatus::Infeasible;
}

bool DualSimplex::farkas_proof(std::vector<double>& y) const {
  if (!has_farkas_) return false;
  y = farkas_;
  for (Index i = 0; i < static_cast<Index>(y.size()) && i < m_; ++i) y[i] *= rscale_[i];
  return true;
}

void DualSimplex::build_move() {
  const Index N = n_ + m_;
  move_.resize(N);
  // move_of(j) for every j, with selects instead of branches and through local pointers (a byte store may alias
  // anything, so the vectors' data pointers were loaded again for every variable; T-0066).
  int8_t* mv = move_.data();
  const VarStatus* sv = status_.data();
  const double* lv = wlb_.data();
  const double* uv = wub_.data();
  for (Index j = 0; j < N; ++j) {
    const VarStatus st = sv[j];
    const int8_t free_or_bound = st == VarStatus::AtLower ? 1 : st == VarStatus::AtUpper ? -1 : 2;
    mv[j] = ((st == VarStatus::Basic) | (lv[j] == uv[j])) ? int8_t{0} : free_or_bound;
  }
}

LpStatus DualSimplex::dual_loop(const LpOptions& opt, bool phase1) {
  const double ptol = opt.tol.primal_feas;
  const double dtol = opt.tol.dual_feas;
  int mismatch_retries = 0;
  infeas_dirty_ = true;
  bool move_ok = false;  // move_ is current; a refactor() that replaces columns changes statuses
  bool tiny_pivoted = false;  // MILP_FARKAS_STRICT: the last pivot was tiny_entry's, so the factor is made anew
  // MILP_CUTOFF_INC: c^T x is kept by this loop's pivots and flips (from the first test on).
  const bool cut_inc = cutoff_inc_ && !phase1 && opt.objective_cutoff < kInf;
  cut_obj_ok_ = false;
  cut_failed_ = false;
  // MILP_LP_CYCLE_EXIT (cycle_exit_enabled): not where an iteration or work limit ends the loop (deterministically,
  // as before).
  const bool cycle_watch =
      cycle_exit_enabled() && (opt.iteration_limit < 0 || opt.iteration_limit == retry_cap_) && work_limit_ < 0;
  const long long cycle_from = total_iterations_ + kCycleWatchFrom;
  CycleWatch watch;
  // MILP_LP_LAZY_HARRIS: divisions of the ratio test put off until bound flips need them, in this LP.
  const bool lazy = lazy_ratio_ && !kHarrisSigned && lazy_harris_enabled();
  const int lazy_debug = lazy_harris_debug();
  const bool lazy_check = lazy && lazy_debug >= 2;
  LazyCounts lazy_counts{lazy_debug > 0, lazy_ratio_};
  const MaskScope mask_scope(*this);  // MILP_LP_PIVOT_MASK
  // LuFactor::eta_from_btran: the unit btran of the leaving row keeps its U stage for this loop's update only.
  struct DropKept {
    LuFactor& lu;
    ~DropKept() { lu.drop_kept_row_eta(); }
  } drop_kept{lu_};
  for (;;) {
    LpStatus lim;
    if (limits_hit(opt, &lim)) return lim;
    bool refactored = false;
    if (lu_.num_updates() >= refactor_interval(opt) || lu_.wants_refactor() || tiny_pivoted) {
      if (lptrace::on()) [[unlikely]]
        trace_refactor(opt);
      if (!refactor()) {
        move_ok = false;  // columns were replaced: statuses changed
        if (tiny_pivoted) tiny_left_ = 0;  // the factor does not hold tiny_entry's column: no more of them
      }
      tiny_pivoted = false;
      compute_primal();
      compute_duals();
      refactored = true;
    }
    if (infeas_dirty_) rebuild_infeasible(ptol);
    if (refactored && cycle_watch && total_iterations_ >= cycle_from) {
      if (phase1 || boost_at_ < 0) {
        // Everything the loop reads from here on is in the state (with the factor, a function of the basis) but
        // the steepest-edge weights (see cycle_exit_enabled).
        const long long flags = (total_iterations_ % 10) | (static_cast<long long>(mismatch_retries) << 4) |
                                (static_cast<long long>(move_ok) << 8) | (static_cast<long long>(cut_obj_ok_) << 9) |
                                (static_cast<long long>(cut_failed_) << 10) | (static_cast<long long>(dse_ok_) << 11);
        if (cycle_sample(watch, flags)) {
          g_cycle_exits.fetch_add(1, std::memory_order_relaxed);
          if (opt.verbosity >= 3)
            std::printf("  dual%s cycles: a state seen before at it %lld\n", phase1 ? "1" : "2", total_iterations_);
          return fail("dual simplex cycles");
        }
      } else {
        watch = CycleWatch();  // the boost changes the costs: start again after it
      }
    }
    static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
    if (trace && (total_iterations_ - iter_start_) % 5000 == 0) {
      double tobj = 0.0, wobj = 0.0;
      for (Index j = 0; j < n_ + m_; ++j) tobj += cost_[j] * x_[j], wobj += wcost_[j] * x_[j];
      std::fprintf(stderr, "LPTRACE dual it %lld: %zu primal infeasible, c^T x %.10g, perturbed %.10g, %.2fs\n",
                   total_iterations_ - iter_start_, infeas_list_.size(), tobj, wobj, t_timer.elapsed() - solve_start_);
    }
    if (boost_at_ >= 0 && !phase1 && stall_window_ > 0 && (total_iterations_ - iter_start_) % 100 == 0) {
      // Stagnation check every 100 iterations. c_w^T x is the dual objective of the perturbed LP; it keeps
      // creeping up by perturbation-sized steps (csched008: 1e-6 relative per 500 iterations at 171.00), so
      // the default is c^T x with the true costs, which is flat once only the perturbation makes progress.
      const std::vector<double>& c = kStallDual ? wcost_ : cost_;
      double obj = 0.0;
      for (Index j = 0; j < n_ + m_; ++j) obj += c[j] * x_[j];
      if (!(std::abs(obj - stall_ref_obj_) <= kStallTol * std::max(1.0, std::abs(obj)))) {
        stall_ref_obj_ = obj;
        stall_ref_it_ = total_iterations_;
      } else if (total_iterations_ - stall_ref_it_ >= stall_window_) {
        boost_at_ = total_iterations_;
      }
    }
    if (boost_at_ >= 0 && !phase1 && total_iterations_ >= boost_at_) {
      if (opt.verbosity >= 3) std::printf("  boost x%g at it %lld\n", boost_mul_ + 1.0, total_iterations_);
      boost_at_ = -1;
      boost_perturbation(boost_mul_);
    }
    // Objective cutoff check (phase 2 only): every 10 iterations, or with MILP_CUTOFF_INC every iteration on the
    // running c^T x (the exact sum once it is not current). A crossing is confirmed by the exact sum and the
    // Lagrangian bound; after a failed confirmation (a perturbed basis that is not dual feasible for the true
    // costs) the next ones come every 10 iterations, as without the switch, until c^T x falls back.
    if (cut_inc) {
      if (!cut_obj_ok_) cut_obj_ = objective(), cut_obj_ok_ = true;
      if (!(cut_obj_ > opt.objective_cutoff)) {
        cut_failed_ = false;
      } else if (!cut_failed_ || (total_iterations_ % 10) == 0) {
        cut_obj_ = objective();
        if (cut_obj_ > opt.objective_cutoff) {
          g_cut_bounds.fetch_add(1, std::memory_order_relaxed);
          const auto lb_t0 = clock_now();
          const double lb = lagrangian_bound(opt.objective_cutoff);
          const long long lb_ns = ns_since(lb_t0);
          g_cut_bound_ns.fetch_add(lb_ns, std::memory_order_relaxed);
          if (lb > opt.objective_cutoff) return cutoff_stop(lb);
          if (lagr_unc_ > opt.objective_cutoff) {  // MILP_CUT_ROWTOL=128: holds only without the carry
            carry_stop_ = true;
            return LpStatus::CutoffReached;
          }
          g_cut_bounds_failed.fetch_add(1, std::memory_order_relaxed);
          g_cut_failed_ns.fetch_add(lb_ns, std::memory_order_relaxed);
          cut_failed_ = true;
        }
      }
    } else if (!phase1 && opt.objective_cutoff < kInf && (total_iterations_ % 10) == 0) {
      double obj = 0.0;
      for (Index j = 0; j < n_; ++j) obj += cost_[j] * x_[j];
      if (obj > opt.objective_cutoff) {
        g_cut_bounds.fetch_add(1, std::memory_order_relaxed);
        const auto lb_t0 = clock_now();
        const double lb = lagrangian_bound(opt.objective_cutoff);
        const long long lb_ns = ns_since(lb_t0);
        g_cut_bound_ns.fetch_add(lb_ns, std::memory_order_relaxed);
        if (lb > opt.objective_cutoff) return cutoff_stop(lb);
        if (lagr_unc_ > opt.objective_cutoff) {  // MILP_CUT_ROWTOL=128: holds only without the carry
          carry_stop_ = true;
          return LpStatus::CutoffReached;
        }
        g_cut_bounds_failed.fetch_add(1, std::memory_order_relaxed);
        g_cut_failed_ns.fetch_add(lb_ns, std::memory_order_relaxed);
      }
    }

    // ---- Pricing: dual steepest edge over the primal infeasible positions (see price_dse) ----
    const Index r = price_dse();
    if (r < 0) {
      // NaN primal values compare false above; never report them as optimal.
      bool finite = true;
      for (Index p = 0; p < m_ && finite; ++p) finite = std::isfinite(x_[basic_[p]]);
      if (finite) return LpStatus::Optimal;
      if (factor_updated() && mismatch_retries < 3) {
        ++mismatch_retries;
        refactor();
        compute_primal();
        compute_duals();
        move_ok = false;
        continue;
      }
      return fail("non-finite primal values");
    }

    const Index jl = basic_[r];
    const bool to_lower = x_[jl] < wlb_[jl];
    const double target = to_lower ? wlb_[jl] : wub_[jl];
    const double s = to_lower ? 1.0 : -1.0;

    // ---- BTRAN and pivot row ----
    unit_btran(r, true);
    note_density(dens_rho_, rho_);
    pivot_row(rho_, true);

    // ---- Bound flipping ratio test with Harris tolerance ----
    // cands_ only grows (resizing it down and up again would re-zero it).
    if (cands_.size() < static_cast<size_t>(arow_count_)) cands_.resize(arow_count_);
    // Candidates and the Harris bound of the first group (see ratio_candidates).
    if (!move_ok) build_move(), move_ok = true;
    double theta0 = kInf;
    size_t put_off = 0;  // records whose ratio is not known yet (MILP_LP_LAZY_HARRIS)
    if (lazy_check) [[unlikely]]
      check_lazy_ratio(LazyCheck::Start, s, dtol, kInf, 0, 0);
    size_t nc = ratio_candidates(s, dtol, theta0, lazy ? &put_off : nullptr);
    if (lazy_counts.on) [[unlikely]]
      lazy_counts.test(arow_count_, nc, lazy && lazyratio::applies(dtol, nc), put_off);
    if (nc == 0 && (phase1 || tiny_left_ <= 0)) return infeasible(phase1, s);

    // Process breakpoints group by group (Harris groups). The first group is
    // found by partitioning; if bound flips continue past it, the remaining
    // candidates go into a min-heap by ratio and each group is popped from it:
    // a group is everything with ratio <= min(ratio + dtol/|alpha|) over the
    // remaining candidates, and popping stops once the next ratio exceeds that
    // bound (O(C + popped log C) instead of O(C * groups) or a full sort).
    double slope = std::abs(x_[jl] - target);
    bool numerical_trouble = !std::isfinite(slope);
    Index q = -1;
    size_t k = 0, flip_end = 0;
    bool heap_mode = false;
    const auto heap_cmp = [](const Candidate& x, const Candidate& y) { return x.ratio > y.ratio; };
    const auto pop_candidate = [&]() {
      std::pop_heap(cand_heap_.begin(), cand_heap_.end(), heap_cmp);
      const Candidate& c = cands_[nc++] = cand_heap_.back();
      cand_heap_.pop_back();
      return c.ratio + dtol / c.abs_alpha;
    };
    while (!numerical_trouble) {
      size_t g_end;
      if (!heap_mode) {
        if (k >= nc) break;
        double theta_max = kInf;
        if (k == 0) {
          theta_max = theta0;
        } else {
          for (size_t t = k; t < nc; ++t) theta_max = std::min(theta_max, cands_[t].ratio + dtol / cands_[t].abs_alpha);
        }
        g_end = static_cast<size_t>(std::partition(cands_.begin() + k, cands_.begin() + nc,
                                                   [&](const Candidate& c) { return c.ratio <= theta_max; }) -
                                    cands_.begin());
        if (lazy_check && k == 0) [[unlikely]]
          check_lazy_ratio(LazyCheck::Group, s, dtol, theta0, nc, g_end);
        if (g_end == k) {
          numerical_trouble = true;  // NaN ratios: no candidate qualifies
          break;
        }
      } else {
        if (cand_heap_.empty()) break;
        double theta = pop_candidate();
        while (!cand_heap_.empty() && cand_heap_.front().ratio <= theta) theta = std::min(theta, pop_candidate());
        g_end = nc;
      }
      double best_alpha = -1.0, total = 0.0;
      Index gq = -1;
      for (size_t t = k; t < g_end; ++t) {
        const Candidate& c = cands_[t];
        if (c.abs_alpha > best_alpha) best_alpha = c.abs_alpha, gq = c.j;
        total += c.abs_alpha * (wub_[c.j] - wlb_[c.j]);
      }
      if (slope - total > ptol * ftol_[jl] && std::isfinite(total)) {
        slope -= total;
        k = g_end;
        flip_end = g_end;
        if (!heap_mode && k < nc) {
          if (put_off > 0) {
            const size_t settled = lazyratio::settle(cands_.data() + k, nc - k, move_.data(), d_.data());
            if (lazy_counts.on) [[unlikely]]
              lazy_counts.settled(nc - k, settled);
          }
          if (lazy_check) [[unlikely]]
            check_lazy_ratio(LazyCheck::Tail, s, dtol, theta0, nc, k);
          for (size_t t = k; t < nc; ++t) numerical_trouble |= std::isnan(cands_[t].ratio);
          if (numerical_trouble) break;
          cand_heap_.assign(cands_.begin() + k, cands_.begin() + nc);
          nc = k;
          std::make_heap(cand_heap_.begin(), cand_heap_.end(), heap_cmp);
          heap_mode = true;
        }
        continue;
      }
      q = gq;
      break;
    }
    if (numerical_trouble || !std::isfinite(slope)) {
      // NaN/inf from an ill-conditioned eta file: retry from a fresh factorization.
      if (factor_updated() && mismatch_retries < 3) {
        ++mismatch_retries;
        refactor();
        compute_primal();
        compute_duals();
        move_ok = false;
        continue;
      }
      return fail("non-finite ratio test");
    }
    bool tiny = false;
    if (q < 0) {
      const LpStatus st = infeasible(phase1, s);
      // MILP_FARKAS_STRICT (tiny_left_ is 0 without): a column the ratio test left out that can move without a bound
      // and that keeps the ray from being a proof enters (from a fresh factorization, so that its entry is no drift).
      if (phase1 || tiny_left_ <= 0 || (q = tiny_entry(s, dtol)) < 0 || farkas_verified(ptol)) return st;
      // MILP_FARKAS_RECHECK: only where the ray is a proof with its charges, and with them alone. One that is none
      // fails for another reason (mostly the check's rounding): the pivot cures nothing there and leaves the range
      // repair of the unverified proof another basis (T-0475: lift_round 4730003 #2691's incumbent, found from the
      // old one, lost).
      const bool charged = charged_proof(ptol);
      if (farkas_recheck_enabled() && (!charged || farkas_recheck(ptol))) return st;
      has_farkas_ = false;
      --tiny_left_;
      strict_hit_ = true;
      if (charged) g_strict_rays.fetch_add(1, std::memory_order_relaxed);  // else it is refused without the switch too
      if (factor_updated()) {
        refactor();
        compute_primal();
        compute_duals();
        move_ok = false;
        infeas_dirty_ = true;
        continue;
      }
      tiny = true;
    }

    // ---- FTRAN: entering column, DSE tau = B^{-1} rho and bound flips, in one pass ----
    column(q, alpha_);
    // tau starts as rho; wr = |rho|^2 was summed by pivot_row in the order of rho's list (zero entries add +0:
    // the same sum as here, T-0058).
    const double wr = rho_sq_;
    tau_.clear();
    {
      const Index rc = rho_.count;
      const Index* rz = rho_.nz.data();
      const double* rv = rho_.dense.data();
      Index* tz = tau_.nz.data();
      double* tv = tau_.dense.data();
      for (Index e = 0; e < rc; ++e) {
        const Index i = rz[e];
        tv[i] = rv[i];
        tz[e] = i;
      }
      tau_.count = rc;
    }
    if (flip_end > 0) {
      flipcol_.clear();
      std::vector<double>& fc = flipcol_.dense;
      Index* fnz = flipcol_.nz.data();
      Index fcnt = 0;
      // An entry that cancels to zero may be listed twice (the solve drops duplicates); if the list
      // would overflow, it is rebuilt from the values.
      for (size_t t = 0; t < flip_end; ++t) {
        const Index j = cands_[t].j;
        const double delta = status_[j] == VarStatus::AtLower ? wub_[j] - wlb_[j] : wlb_[j] - wub_[j];
        if (j < n_) {
          for (Index p = A_.begin(j); p < A_.end(j); ++p) {
            const Index i = A_.index[p];
            if (fc[i] == 0.0 && fcnt < m_) fnz[fcnt++] = i;
            fc[i] += A_.value[p] * delta;
          }
        } else {
          if (fc[j - n_] == 0.0 && fcnt < m_) fnz[fcnt++] = j - n_;
          fc[j - n_] += delta;
        }
      }
      flipcol_.count = fcnt;
      if (fcnt >= m_) flipcol_.rebuild_index(0.0);
      // tau_ is read by its values at alpha's nonzeros and by its count (note_density), never by its list.
      lu_.ftran(alpha_, tau_, flipcol_, dens_col_, dens_tau_, dens_flip_, true);
      note_density(dens_flip_, flipcol_);
    } else {
      lu_.ftran(alpha_, tau_, dens_col_, dens_tau_, true);
    }
    note_density(dens_col_, alpha_);
    note_density(dens_tau_, tau_);
    const double alpha_rq = alpha_.dense[r];
    if (std::abs(alpha_rq - arow_[q]) > 1e-6 * std::max(1.0, std::abs(alpha_rq)) ||
        std::abs(alpha_rq) < 1e-11) {
      if (factor_updated() && mismatch_retries < 3) {
        ++mismatch_retries;
        refactor();
        compute_primal();
        compute_duals();
        move_ok = false;
        continue;
      }
      if (!tiny && std::abs(alpha_rq) < 1e-11) return fail("tiny pivot");
    }
    if (tiny) [[unlikely]] {
      // An entry the two solves do not agree on is noise: the ray stands (and verify_infeasible refuses it).
      if (!(std::abs(alpha_rq - arow_[q]) <= 1e-3 * std::abs(alpha_rq)) || std::abs(alpha_rq) < kTinyFloor)
        return infeasible(phase1, s);
      tiny_pivoted = true;
      g_strict_pivots.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) [[unlikely]]
        lptrace::line("mark tp");
    }
    mismatch_retries = 0;

    // MILP_CUTOFF_INC: the change of c^T x by this iteration's flips and pivot.
    const bool cut_track = cut_inc && cut_obj_ok_;
    double cut_delta = 0.0;

    // ---- Bound flips ----
    if (flip_end > 0) {
      if (cut_track) {
        for (size_t t = 0; t < flip_end; ++t) {
          const Index j = cands_[t].j;
          cut_delta += cost_[j] * (status_[j] == VarStatus::AtLower ? wub_[j] - x_[j] : wlb_[j] - x_[j]);
        }
        for (Index e = 0; e < flipcol_.count; ++e) {
          const Index p = flipcol_.nz[e];
          cut_delta -= cost_[basic_[p]] * flipcol_.dense[p];
        }
      }
      for (size_t t = 0; t < flip_end; ++t) {
        const Index j = cands_[t].j;
        if (status_[j] == VarStatus::AtLower) {
          status_[j] = VarStatus::AtUpper;
          x_[j] = wub_[j];
        } else {
          status_[j] = VarStatus::AtLower;
          x_[j] = wlb_[j];
        }
        move_[j] = move_of(j);
      }
      for (Index e = 0; e < flipcol_.count; ++e) {
        const Index p = flipcol_.nz[e];
        x_[basic_[p]] -= flipcol_.dense[p];
      }
    }

    // ---- Primal update ----
    const double theta_p = (x_[jl] - target) / alpha_rq;
    const std::vector<double>& alpha = alpha_.dense;
    // With the pricing weights in the same pass (the entering column has hundreds to thousands of entries).
    // tau_ comes from a count-only ftran: a value of magnitude <= 1e-14 is read as +0.
    const bool fused_touch = !infeas_dirty_;
    if (fused_touch) {
      // And the infeasibility list's update for the column's entries (formerly a second pass after the basis
      // update: the same tests on the same values in the same order, update_infeasible reads no weight). The
      // values of the other rows are final once updated here; row r's bounds and value are its new ones, set
      // first.
      set_bbd(r, wlb_[q], wub_[q], ptol * ftol_[q]);
      const bool flat = 2 * alpha_.count >= m_;
      if (flat) infeas_flat_ = true;
      fused_update(r, x_[q] + theta_p, theta_p, alpha_rq, wr, flat);
    } else {
      const Index* nz = alpha_.nz.data();
      const double* av = alpha.data();
      const double* tv = tau_.dense.data();
      const Index* bas = basic_.data();
      double* xv = x_.data();
      double* wv = dse_.data();
      for (Index e = 0, ne = alpha_.count; e < ne; ++e) {
        const Index p = nz[e];
        const double ap = av[p];
        xv[bas[p]] -= theta_p * ap;
        if (p == r) continue;
        const double ratio = ap / alpha_rq;
        const double tq = std::abs(tv[p]) > 1e-14 ? tv[p] : 0.0;  // as rebuild_index leaves it
        wv[p] = std::max(wv[p] - 2.0 * ratio * tq + ratio * ratio * wr, 1e-6);
      }
    }
    if (cut_track) {
      // The column loop above moved x_B by -theta_p alpha (x_[jl] included); x_[jl] is then set to its target.
      double c_alpha = 0.0;
      for (Index e = 0, ne = alpha_.count; e < ne; ++e) {
        const Index p = alpha_.nz[e];
        c_alpha += cost_[basic_[p]] * alpha[p];
      }
      cut_delta += cost_[q] * theta_p - theta_p * c_alpha + cost_[jl] * (target - x_[jl]);
      cut_obj_ += cut_delta;
    }
    x_[q] += theta_p;
    x_[jl] = target;

    // ---- Dual update ----
    double dq = d_[q];
    // Shift cost if d_q has the wrong sign (Harris may admit that).
    if ((status_[q] == VarStatus::AtLower && dq < 0) || (status_[q] == VarStatus::AtUpper && dq > 0) ||
        status_[q] == VarStatus::AtZero) {
      wcost_[q] -= dq;
      dq = 0.0;
      dbg_shifts_ += opt.verbosity >= 3;
    }
    const double theta_d = dq / alpha_rq;
    if (opt.verbosity >= 3) {
      dbg_degen_ += theta_d == 0.0;
      dbg_flips_ += static_cast<long long>(flip_end);
    }
    if (theta_d != 0.0) {
      // The row lists nonbasic variables only (pivot_row above; bound flips keep them nonbasic, q enters below).
      const Index* anz = arow_nz_.data();
      const double* ar = arow_.data();
      double* dv = d_.data();
      for (Index t = 0; t < arow_count_; ++t) {
        const Index j = anz[t];
        dv[j] -= theta_d * ar[j];
      }
    }
    d_[q] = 0.0;
    d_[jl] = -theta_d;

    // ---- DSE weight update ----
    dse_[r] = std::max(wr / (alpha_rq * alpha_rq), 1e-6);  // the other rows: with the primal update above

    // ---- Basis update ----
    lu_.update(r, alpha_);
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    status_[jl] = (to_lower || wlb_[jl] == wub_[jl]) ? VarStatus::AtLower : VarStatus::AtUpper;
    masks_.swap(q, jl);
    move_[q] = 0;
    move_[jl] = move_of(jl);
    if (!infeas_dirty_) {
      set_bbd(r, wlb_[q], wub_[q], ptol * ftol_[q]);
      {
        // The list changes for few of these entries: test in line, call only for a change (the calls were a
        // tenth of the tree's time on rocI-4-11, whose entering columns have 1800 entries).
        const Index* bas = basic_.data();
        const double* xv = x_.data();
        const BasicBounds* bnd = bbd_.data();
        const Index* pos = infeas_pos_.data();
        // A member that stays one: its score changed with its value and its weight, its block is marked. A
        // column that reaches half of the rows asks for the plain pass instead (supportcase22's root LP,
        // 259962 rows, dense entering and flip columns: marks and block passes were 5-7% of the solve).
        const auto touch = [&](const Index* nz, Index ne) {
          if (2 * ne >= m_) {
            infeas_flat_ = true;
            for (Index e = 0; e < ne; ++e) {
              const Index p = nz[e];
              const double v = xv[bas[p]];
              const bool inf = v < bnd[p].lo_t || v > bnd[p].up_t;
              if (inf != (pos[p] >= 0)) update_infeasible(p, ptol);
            }
            return;
          }
          for (Index e = 0; e < ne; ++e) {
            const Index p = nz[e];
            const double v = xv[bas[p]];
            const bool inf = v < bnd[p].lo_t || v > bnd[p].up_t;
            if (inf != (pos[p] >= 0)) update_infeasible(p, ptol);
            else if (inf) infeas_bdirty_[pos[p] >> kScoreShift] = 1;
          }
        };
        if (!fused_touch) touch(alpha_.nz.data(), alpha_.count);
        if (flip_end > 0) touch(flipcol_.nz.data(), flipcol_.count);
      }
      update_infeasible(r, ptol);
    }
    if (lptrace::on()) [[unlikely]]
      trace_iteration(phase1 ? "d1" : "d2", r, q, jl, theta_p, theta_d, alpha_rq, static_cast<long long>(flip_end));
    ++total_iterations_;
    {
      // Debug (MILP_LP_DENS=1): cumulative average nonzero counts of the iteration's vectors, every 2000 iterations.
      static const bool dens = std::getenv("MILP_LP_DENS") != nullptr;
      if (dens) {
        static thread_local long long n = 0, sa = 0, sr = 0, st = 0, sf = 0, srow = 0, sinf = 0;
        ++n, sa += alpha_.count, sr += rho_.count, st += tau_.count, sf += flip_end > 0 ? flipcol_.count : 0, srow += arow_count_;
        sinf += static_cast<long long>(infeas_list_.size());
        if (n % 2000 == 0) {
          std::fprintf(stderr, "LPDENS m=%d n=%d it=%lld: column %.0f, pivot row (B^-1) %.0f, tau %.0f, flip column %.0f, row over"
                       " nonbasics %.0f, infeasible rows %.0f, factor nnz %d, eta nnz %d\n", m_, n_, n, double(sa) / n, double(sr) / n,
                       double(st) / n, double(sf) / n, double(srow) / n, double(sinf) / n, lu_.factor_nnz(), lu_.eta_nnz());
        }
      }
    }
    count_iteration_work(rho_.count, alpha_.count);
    if (opt.verbosity >= 3 && total_iterations_ % 100 == 0) {
      double obj = 0.0, tobj = 0.0;
      for (Index j = 0; j < n_ + m_; ++j) obj += wcost_[j] * x_[j], tobj += cost_[j] * x_[j];
      std::printf("  dual%s it %lld obj %.10g true %.10g (last 100: shifts %lld, zero steps %lld, flips %lld), infeasible %zu\n", phase1 ? "1" : "2", total_iterations_, obj, tobj, dbg_shifts_, dbg_degen_, dbg_flips_, infeas_list_.size());
      dbg_shifts_ = dbg_degen_ = dbg_flips_ = 0;
    }
  }
}

LpStatus DualSimplex::primal_loop(const LpOptions& opt, const CleanupRules* rules) {
  const long long stall_total = rules ? rules->total : 0;
  const double rel_pivot = rules ? rules->pivot : 0.0;
  const bool from_bound = rules && rules->ratio;
  const double ptol = opt.tol.primal_feas;
  const double dtol = opt.tol.dual_feas;
  // Dantzig pricing with the largest-pivot ratio test can cycle on a degenerate vertex (clay0305h with implied
  // bounds: one node LP, dual infeasible after phase 1, ran 4 million pivots into the time limit). Past a generous
  // count of pivots in one call the rule is Bland's: the first eligible entering variable, and among the smallest
  // ratios the leaving variable of the lowest index. MILP_PRIMAL_BLAND=0: off.
  static const bool kBland = [] { const char* v = std::getenv("MILP_PRIMAL_BLAND"); return !(v && v[0] == '0'); }();
  const long long bland_at = total_iterations_ + 5000 + 5LL * (n_ + m_);
  long long zero_run = 0;    // pivots in a row with a zero step
  long long zero_total = 0;  // pivots of this call with a zero step
  // MILP_PRIMAL_CYCLE_EXIT (primal_cycle_exit_enabled): only where no iteration limit ends this call.
  const bool cycle_watch = opt.iteration_limit < 0 && primal_cycle_exit_enabled();
  CycleWatch watch;
  const MaskScope mask_scope(*this);  // MILP_LP_PIVOT_MASK
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  for (;;) {
    LpStatus lim;
    if (limits_hit(opt, &lim)) return lim;
    if ((primal_stall_ > 0 && zero_run >= primal_stall_) || (stall_total > 0 && zero_total >= stall_total)) {
      primal_stalled_ = true;
      return LpStatus::IterationLimit;
    }
    const bool bland = kBland && total_iterations_ > bland_at;
    if (lu_.num_updates() >= refactor_interval(opt) || lu_.wants_refactor()) {
      if (lptrace::on()) [[unlikely]]
        trace_refactor(opt);
      Index c0 = 0;
      double w0 = 0.0, s0 = 0.0;
      if (trace) primal_infeasibility(ptol, c0, w0, s0);
      const bool whole = refactor();
      if (tiny_open_) [[unlikely]] {
        tiny_open_ = false;
        if (!whole) ++tiny_singular_, g_tiny_singular.fetch_add(1, std::memory_order_relaxed);
        if (tiny_singular_ >= kTinySingular && once_switch_on(OnceSwitch::RangeRepairStop)) {
          g_tiny_ended.fetch_add(1, std::memory_order_relaxed);
          if (lptrace::on()) [[unlikely]]
            lptrace::line("mark rs");
          return fail("the range repair's tiny pivots end in singular bases");
        }
      }
      compute_primal();
      compute_duals();
      // From Bland's start on the rule is the same at every pivot, so what the loop does next is in the state.
      if (cycle_watch && total_iterations_ > bland_at && cycle_sample(watch, 0)) {
        g_primal_cycle_exits.fetch_add(1, std::memory_order_relaxed);
        return fail("primal simplex cycles");
      }
      if (trace) {
        Index c1 = 0;
        double w1 = 0.0, s1 = 0.0;
        primal_infeasibility(ptol, c1, w1, s1);
        if (w1 > w0 + ptol) ++dbg_refac_worse_, dbg_refac_max_ = std::max(dbg_refac_max_, w1);
      }
    }
    // Dantzig pricing over the variables dual infeasible in unscaled terms (dftol_).
    Index q = -1;
    double best = 0.0;
    if (primal_window_ > 0) {
      // Partial pricing (degenerate_moves): the best candidate of the next primal_window_ variables in cyclic
      // order, or the first one found after them. A full scan per pivot was most of a pivot's time there.
      const Index total = n_ + m_;
      Index scanned = 0;
      for (; scanned < total; ++scanned) {
        if (q >= 0 && scanned >= primal_window_) break;
        Index j = primal_pos_ + scanned;
        if (j >= total) j -= total;
        const VarStatus st = status_[j];
        if (st == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
        const double dj = d_[j];
        const double infeas = st == VarStatus::AtLower ? -dj : st == VarStatus::AtUpper ? dj : std::abs(dj);
        if (infeas > best && infeas > dtol * dftol_[j]) best = infeas, q = j;
      }
      primal_pos_ = (primal_pos_ + scanned) % total;
    } else
    for (Index j = 0; j < n_ + m_; ++j) {
      const VarStatus st = status_[j];
      if (st == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
      const double dj = d_[j];
      double infeas = 0.0;
      if (st == VarStatus::AtLower) infeas = -dj;
      else if (st == VarStatus::AtUpper) infeas = dj;
      else infeas = std::abs(dj);
      if (infeas > best && infeas > dtol * dftol_[j]) {
        best = infeas, q = j;
        if (bland) break;
      }
    }
    if (q < 0) {
      if (!kPrimalDse) dse_.assign(m_, 1.0), dse_ok_ = false;
      return LpStatus::Optimal;
    }
    if (!floor_old_.empty() && std::abs(d_[q]) <= dtol * floor_old_[q]) [[unlikely]]
      ++floor_entered_;  // MILP_LP_DUAL_FLOOR_REL: the old floor would not price it
    const double dir = d_[q] < 0 ? 1.0 : -1.0;
    column(q, alpha_);
    lu_.ftran(alpha_, dens_col_);
    note_density(dens_col_, alpha_);
    const std::vector<double>& alpha = alpha_.dense;
    // Harris two-pass ratio test. Entries up to 1e-9 do not block, except in the ratio test that implied_q_ asks
    // for (one-shot; the second pass still takes the largest pivot within theta_max).
    double small = 1e-9;
    if (rel_pivot > 0.0) {
      // MILP_LP_CLEANUP_PIVOT (the clean-up only): up to that share of the column's largest entry.
      double amax = 0.0;
      for (Index k = 0; k < alpha_.count; ++k) amax = std::max(amax, std::abs(alpha[alpha_.nz[k]]));
      small = std::max(small, rel_pivot * amax);
    }
    double piv = small;
    if (q == implied_q_ && dir == implied_dir_) piv = 0.0, implied_q_ = -1;
    // The distance to a bound as the first pass takes it (MILP_LP_CLEANUP_RATIO: none when past it).
    const auto dist = [from_bound](double v) { return from_bound ? std::max(v, 0.0) : v; };
    double theta_max = kInf;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      const double a = dir * alpha[p];
      const Index j = basic_[p];
      if (a > piv && is_finite(wlb_[j])) theta_max = std::min(theta_max, (dist(x_[j] - wlb_[j]) + ptol * ftol_[j]) / a);
      else if (a < -piv && is_finite(wub_[j])) theta_max = std::min(theta_max, (dist(wub_[j] - x_[j]) + ptol * ftol_[j]) / -a);
    }
    // The ray of q in this direction from this basis was refused because entries up to the floor (small) hold a
    // row: they block (both passes) whatever their size.
    const bool held = unb_held_now(q, dir);
    if (held) {
      for (const Index p : unb_held_pos_) {
        const double a = dir * alpha[p];
        const Index j = basic_[p];
        if (a > 0.0 && a <= small && is_finite(wlb_[j])) theta_max = std::min(theta_max, (dist(x_[j] - wlb_[j]) + ptol * ftol_[j]) / a);
        else if (a < 0.0 && a >= -small && is_finite(wub_[j])) theta_max = std::min(theta_max, (dist(wub_[j] - x_[j]) + ptol * ftol_[j]) / -a);
      }
    }
    const double range = wub_[q] - wlb_[q];
    // MILP_REPAIR_TINY_BLOCK (tiny_block_: the optimal range repair's clean-up only): an entry at or below the floor
    // blocks where the step, the range or theta_max, would push its variable past its bound by more than its
    // tolerance. The first such entry by its ratio with the tolerance leaves, at its exact ratio, in place of the
    // bound flip, the Unbounded verdict or the second pass's row. T-0376's #4507: r4's entry -9.155e-10 did not block
    // t3's step to c1's bound, r4 ended 0.042 past its bound in row units, and the repair was rejected.
    Index tiny_r = -1;
    double tiny_theta = 0.0;
    bool tiny_lower = true;
    if (tiny_block_ && piv > 0.0) {
      const double step = std::min(range, theta_max);
      double first = kInf;
      for (Index k = 0; k < alpha_.count; ++k) {
        const Index p = alpha_.nz[k];
        const double a = dir * alpha[p];
        const Index j = basic_[p];
        if (a == 0.0 || std::abs(a) > piv) continue;
        double relaxed, exact;
        bool lower;
        if (a > 0.0 && is_finite(wlb_[j])) {
          relaxed = (x_[j] - wlb_[j] + ptol * ftol_[j]) / a, exact = (x_[j] - wlb_[j]) / a, lower = true;
        } else if (a < 0.0 && is_finite(wub_[j])) {
          relaxed = (wub_[j] - x_[j] + ptol * ftol_[j]) / -a, exact = (wub_[j] - x_[j]) / -a, lower = false;
        } else {
          continue;
        }
        if (relaxed < step && relaxed < first) first = relaxed, tiny_r = p, tiny_theta = exact, tiny_lower = lower;
      }
    }
    if (tiny_r < 0 && !is_finite(range) && (!is_finite(theta_max) || test_unbounded())) {
      unb_q_ = q, unb_dir_ = dir;
      return LpStatus::Unbounded;
    }
    if (tiny_r < 0 && range <= theta_max) {
      // Entering variable just moves to its other bound.
      for (Index k = 0; k < alpha_.count; ++k) x_[basic_[alpha_.nz[k]]] -= dir * range * alpha[alpha_.nz[k]];
      if (status_[q] == VarStatus::AtLower) status_[q] = VarStatus::AtUpper, x_[q] = wub_[q];
      else status_[q] = VarStatus::AtLower, x_[q] = wlb_[q];
      if (lptrace::on()) [[unlikely]]
        trace_iteration("p", -1, q, -1, range, 0.0, 0.0, 1);
      ++total_iterations_;
      count_iteration_work(0, alpha_.count);
      add_work(n_);
      if (move_trace_) [[unlikely]]
        trace_move(q, -1);
      zero_run = 0;
      continue;
    }
    Index r = -1;
    double best_a = 0.0, theta = 0.0;
    bool leave_lower = true;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      const double a = dir * alpha[p];
      const Index j = basic_[p];
      double ratio;
      bool lower;
      if (a > piv && is_finite(wlb_[j])) ratio = (x_[j] - wlb_[j]) / a, lower = true;
      else if (a < -piv && is_finite(wub_[j])) ratio = (wub_[j] - x_[j]) / -a, lower = false;
      else continue;
      if (ratio > theta_max) continue;
      if (bland) {
        const double rt = std::max(ratio, 0.0);
        if (r < 0 || rt < theta || (rt == theta && j < basic_[r])) r = p, theta = rt, leave_lower = lower;
      } else if (std::abs(a) > best_a) {
        best_a = std::abs(a), r = p, theta = ratio, leave_lower = lower;
      }
    }
    if (held) {
      // The held entries as candidates (after the others: a larger pivot within theta_max is preferred).
      for (const Index p : unb_held_pos_) {
        const double a = dir * alpha[p];
        const Index j = basic_[p];
        double ratio;
        bool lower;
        if (a > 0.0 && a <= small && is_finite(wlb_[j])) ratio = (x_[j] - wlb_[j]) / a, lower = true;
        else if (a < 0.0 && a >= -small && is_finite(wub_[j])) ratio = (wub_[j] - x_[j]) / -a, lower = false;
        else continue;
        if (ratio > theta_max) continue;
        if (bland) {
          const double rt = std::max(ratio, 0.0);
          if (r < 0 || rt < theta || (rt == theta && j < basic_[r])) r = p, theta = rt, leave_lower = lower;
        } else if (std::abs(a) > best_a) {
          best_a = std::abs(a), r = p, theta = ratio, leave_lower = lower;
        }
      }
      unb_held_.clear();
      if (r >= 0 && std::abs(alpha[r]) <= small) g_unbounded_held_pivots.fetch_add(1, std::memory_order_relaxed);
    }
    if (tiny_r >= 0) {
      r = tiny_r, theta = tiny_theta, leave_lower = tiny_lower;
      ++tiny_blocked_;
      tiny_open_ = true;
      g_tiny_blocks.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) [[unlikely]]
        lptrace::line("mark tb");
    }
    if (r < 0) return fail("primal ratio test");
    if (piv == 0.0 && std::abs(alpha[r]) <= 1e-9) g_implied_pivots.fetch_add(1, std::memory_order_relaxed);
    theta = std::max(theta, 0.0);
    if (theta <= 1e-12) ++zero_total, ++dbg_pzero_, primal_zero_run_ = std::max(primal_zero_run_, ++zero_run);
    else zero_run = 0;
    const Index jl = basic_[r];
    for (Index k = 0; k < alpha_.count; ++k) x_[basic_[alpha_.nz[k]]] -= dir * theta * alpha[alpha_.nz[k]];
    x_[q] += dir * theta;
    if (trace) {
      const double snap = std::abs(x_[jl] - (leave_lower ? wlb_[jl] : wub_[jl]));
      if (snap > 1e-12 * (1.0 + std::abs(x_[jl])))
        ++dbg_snaps_, dbg_snap_sum_ += snap, dbg_snap_max_ = std::max(dbg_snap_max_, snap);
    }
    x_[jl] = leave_lower ? wlb_[jl] : wub_[jl];

    unit_btran(r);
    note_density(dens_rho_, rho_);
    pivot_row(rho_, true);
    const double alpha_rq = alpha[r];
    const double theta_d = d_[q] / alpha_rq;
    for (Index t = 0; t < arow_count_; ++t) {
      const Index j = arow_nz_[t];
      if (status_[j] != VarStatus::Basic) d_[j] -= theta_d * arow_[j];
    }
    d_[q] = 0.0;
    d_[jl] = -theta_d;
    if (kPrimalDse) {
      // MILP_LP_PRIMAL_DSE: the dual steepest-edge weights follow the primal pivots (the dual loop's
      // update; one more ftran, of rho), so the next dual loop or warm solve keeps them.
      double wr = 0.0;
      tau_.clear();
      for (Index e = 0; e < rho_.count; ++e) {
        const Index i = rho_.nz[e];
        const double v = rho_.dense[i];
        wr += v * v;
        tau_.dense[i] = v;
        tau_.nz[tau_.count++] = i;
      }
      lu_.ftran(tau_, dens_tau_, false);
      for (Index e = 0; e < alpha_.count; ++e) {
        const Index p = alpha_.nz[e];
        if (p == r) continue;
        const double ratio = alpha[p] / alpha_rq;
        dse_[p] = std::max(dse_[p] - 2.0 * ratio * tau_.dense[p] + ratio * ratio * wr, 1e-6);
      }
      dse_[r] = std::max(wr / (alpha_rq * alpha_rq), 1e-6);
    }
    lu_.update(r, alpha_);
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    status_[jl] = (leave_lower || wlb_[jl] == wub_[jl]) ? VarStatus::AtLower : VarStatus::AtUpper;
    masks_.swap(q, jl);
    if (lptrace::on()) [[unlikely]]
      trace_iteration("p", r, q, jl, theta, theta_d, alpha_rq, 0);
    ++total_iterations_;
    count_iteration_work(alpha_.count, alpha_.count);
    add_work(n_);
    if (move_trace_) [[unlikely]]
      trace_move(q, jl);
  }
}

// MILP_LP_PRIMAL2=1 (default off): the primal simplex of the clean-up after the perturbation's removal, in place
// of primal_loop. That loop (Dantzig pricing, the largest pivot of the Harris ratio test, nothing against
// degeneracy) stalls on large degenerate LPs: rail01's root LP (22352 rows) keeps 4116 dual infeasibilities up to
// 0.26 from the cold boost, and the loop makes 49704 pivots to its cap, every one with a zero step, while the
// count of dual infeasible columns grows to 25k; triptim1's (14232 rows) keeps 2826 up to 0.025 and gets 33464
// zero steps. The dual loop that follows on the true costs does not end either. This loop:
// - Devex pricing: the reference framework is the nonbasic set of the start, the weights follow the pivot row
//   that the reduced costs need anyway, and the entering column's weight is taken exactly from the column; a
//   new framework after the fourth stored weight found more than three times too large (as HiGHS).
// - Degenerate vertices by Wolfe's ad hoc rule (Wolfe, "A technique for resolving degeneracy in linear
//   programming", J. SIAM 11 (1963); Ryan and Osborne, "On the solution of highly degenerate linear
//   programmes", Math. Program. 41 (1988)). When the ratio test's leaving variable stands on its bound already,
//   the basic variables on a bound (within the tolerance) get a random virtual distance in [0.1, 1.1) to that
//   bound and the simplex goes on in these virtual values: only the rows of those variables block, every step
//   is positive in the virtual problem (so its objective falls strictly and nothing cycles), and no true value
//   moves. The episode ends with an entering column that none of these rows blocks (a true step away from the
//   vertex) or with no candidate left (optimal). rail01's clean-up: 12151 pivots in 47 episodes, 48 of them
//   true steps, and the LP is solved in 52 s (95630 iterations); triptim1's: 28298 in 827 episodes, 95 s
//   (103129). The pivot counts vary with the random distances (three seeds from the same basis: triptim1 23k -
//   40k, rail01 7k - 15k; with distances in [1, 2) 45k - 57k and 19k - 31k, log-uniform in [1, 1000) 36k - 70k
//   and 4k - 11k). Dantzig pricing inside the episodes: 121k pivots on triptim1 and no end.
//   Perturbing the true working bounds instead (random, in units of the primal tolerance, values recomputed at
//   the end and the dual loop repairing what that leaves infeasible) was measured first and dropped. With 5
//   tolerances and a Harris tolerance of 1, three pivots in four on rail01 were still zero steps: the entering
//   columns have 12k-14k entries and thousands of them are ties, so the tolerance's window always holds rows
//   that the step then pushes past their bound. With 50 tolerances and a window of 1e-3 the zero steps go, and
//   triptim1's clean-up ends after 28801 pivots, but rail01's has 21k dual infeasible columns left after 43k.
// - Ratio test: Harris's two passes, and never a negative step: a leaving variable outside its bound (by less
//   than the tolerance) gets the working bound moved onto its value, so that no value jumps (primal_loop sets
//   the variable on its bound; over 33k zero steps triptim1's objective drifted from 22.94 to 73562). Fresh
//   primal values and reduced costs at every refactorization; the entering column's reduced cost is taken
//   again from the column. Working bounds that were moved are restored at the end and the values recomputed;
//   the next round's dual loop repairs what that leaves primal infeasible.
// - Dual steepest-edge weights: updated per pivot as in primal_loop (one more solve each) for the first m / 4
//   pivots; a longer clean-up drops them and recomputes them at its end (one solve per row: 1.9 s on rail01,
//   3.6 s on triptim1, against 5 s and 11 s for the updates).
LpStatus DualSimplex::primal2_loop(const LpOptions& opt, int mode) {
  const double ptol = opt.tol.primal_feas;
  const double dtol = opt.tol.dual_feas;
  const Index N = n_ + m_;
  const MaskScope mask_scope(*this);  // MILP_LP_PIVOT_MASK
  p2_w_.assign(N, 1.0);
  p2_ref_.resize(N);
  for (Index j = 0; j < N; ++j) p2_ref_[j] = status_[j] != VarStatus::Basic;
  p2_moved_.clear();
  p2_is_moved_.assign(N, 0);
  int bad_weights = 0, retries = 0;
  bool force_refactor = false;
  bool degen = false;  // inside an episode of the virtual problem
  long long pivots = 0, virtual_pivots = 0, episodes = 0, size_pivots = 0;
  bool dse_live = kPrimalDse && mode == 0;
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  // Moves a working bound of j onto its value.
  const auto move_bound = [&](Index j, bool lower) {
    (lower ? wlb_[j] : wub_[j]) = x_[j];
    if (!p2_is_moved_[j]) p2_is_moved_[j] = 1, p2_moved_.push_back(j);
  };
  const auto finish = [&](LpStatus st) {
    if (trace)
      std::fprintf(stderr, "LPTRACE primal2 %s: %lld pivots, %lld virtual in %lld episodes, %lld taken from the true test for size, %zu bounds moved\n",
                   to_string(st), pivots, virtual_pivots, episodes, size_pivots, p2_moved_.size());
    if (!dse_live) {
      dse_.assign(m_, 1.0);
      dse_ok_ = false;
      if (mode == 0 && kPrimalDse && (st == LpStatus::Optimal || st == LpStatus::IterationLimit)) {
        for (Index p = 0; p < m_; ++p) {
          unit_btran(p);
          double w = 0.0;
          for (Index e = 0; e < rho_.count; ++e) w += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
          dse_[p] = std::max(w, 1e-6);
        }
        dse_ok_ = true;
      }
    }
    if (!p2_moved_.empty()) {
      for (const Index j : p2_moved_) {
        wlb_[j] = lb_[j];
        wub_[j] = ub_[j];
        place_nonbasic(j);
      }
      p2_moved_.clear();
      compute_primal();
    }
    return st;
  };
  // Harris's two passes over the entering column (alpha_, direction dir) for the values val within [lo, hi],
  // the true ones or the virtual ones: the largest pivot among the rows whose ratio is at most the smallest
  // ratio with the bounds relaxed by the tolerance. Returns the position (-1: no row blocks), its ratio (may
  // be negative) in ratio_r and its side in leave_lower.
  double dir = 1.0, ratio_r = 0.0;
  // Entries of the entering column up to this size do not block: 1e-9 of its largest entry (at least 1e-9).
  // With the plain 1e-9 of primal_loop, kumeu's clean-up pivoted on entries of 1.7e-9 and 5e-9 in columns
  // with entries of 5e5 (the only "blocking" rows of the virtual problem), and after 28 pivots 1677 basic
  // variables stood outside their bounds, by up to 7.6e5; the dual loop then needed 45522 iterations.
  double piv = 1e-9;
  bool leave_lower = true;
  // The ray of the entering variable in this direction from this basis was refused because entries up to piv hold
  // a row (unbounded_verified): in the true values they block (both passes) whatever their size.
  bool held = false;
  const auto ratio_test = [&](const double* val, const double* lo, const double* hi, bool virt) {
    const double* av = alpha_.dense.data();
    const bool with_held = held && !virt;
    double theta_max = kInf;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      const double a = dir * av[p];
      const Index j = basic_[p];
      if (a > piv) {
        if (is_finite(lo[j])) theta_max = std::min(theta_max, (val[j] - lo[j] + (virt ? kVirtualTol : ptol * ftol_[j])) / a);
      } else if (a < -piv) {
        if (is_finite(hi[j])) theta_max = std::min(theta_max, (hi[j] - val[j] + (virt ? kVirtualTol : ptol * ftol_[j])) / -a);
      }
    }
    if (with_held) {
      for (const Index p : unb_held_pos_) {
        const double a = dir * av[p];
        const Index j = basic_[p];
        if (a > 0.0 && a <= piv && is_finite(lo[j])) theta_max = std::min(theta_max, (val[j] - lo[j] + ptol * ftol_[j]) / a);
        else if (a < 0.0 && a >= -piv && is_finite(hi[j])) theta_max = std::min(theta_max, (hi[j] - val[j] + ptol * ftol_[j]) / -a);
      }
    }
    Index r = -1;
    if (!is_finite(theta_max)) return r;
    double best_a = 0.0;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      const double a = dir * av[p];
      const Index j = basic_[p];
      double ratio;
      bool lower;
      if (a > piv && is_finite(lo[j])) ratio = (val[j] - lo[j]) / a, lower = true;
      else if (a < -piv && is_finite(hi[j])) ratio = (hi[j] - val[j]) / -a, lower = false;
      else continue;
      if (ratio > theta_max) continue;
      if (std::abs(a) > best_a) best_a = std::abs(a), r = p, ratio_r = ratio, leave_lower = lower;
    }
    if (with_held) {
      for (const Index p : unb_held_pos_) {
        const double a = dir * av[p];
        const Index j = basic_[p];
        double ratio;
        bool lower;
        if (a > 0.0 && a <= piv && is_finite(lo[j])) ratio = (val[j] - lo[j]) / a, lower = true;
        else if (a < 0.0 && a >= -piv && is_finite(hi[j])) ratio = (hi[j] - val[j]) / -a, lower = false;
        else continue;
        if (ratio > theta_max) continue;
        if (std::abs(a) > best_a) best_a = std::abs(a), r = p, ratio_r = ratio, leave_lower = lower;
      }
    }
    return r;
  };
  // The virtual problem of the current vertex: displacements y (0 at the start) within [ylo, yhi]. A basic
  // variable on a bound may move a random distance beyond it, a nonbasic one not at all; every other side is
  // free (a bound that is a true distance away does not block a step that is zero in true terms).
  const auto enter_degenerate = [&] {
    p2_y_.assign(N, 0.0);
    p2_ylo_.resize(N);
    p2_yhi_.resize(N);
    const uint64_t seed = pert_seed_ + 77 + static_cast<uint64_t>(episodes);
    for (Index j = 0; j < N; ++j) {
      const VarStatus st = status_[j];
      double lo = -kInf, hi = kInf;
      if (st == VarStatus::Basic) {
        const double t = ptol * ftol_[j];
        if (is_finite(wlb_[j]) && x_[j] - wlb_[j] <= t) lo = -(0.1 + row_rand(2 * j, seed));
        if (is_finite(wub_[j]) && wub_[j] - x_[j] <= t) hi = 0.1 + row_rand(2 * j + 1, seed);
      } else if (st == VarStatus::AtLower) {
        lo = 0.0;
        if (wlb_[j] == wub_[j]) hi = 0.0;
      } else if (st == VarStatus::AtUpper) {
        hi = 0.0;
      }
      p2_ylo_[j] = lo;
      p2_yhi_[j] = hi;
    }
    degen = true;
    ++episodes;
  };
  for (;;) {
    LpStatus lim;
    if (limits_hit(opt, &lim)) return finish(lim);
    if (force_refactor || lu_.num_updates() >= refactor_interval(opt) || lu_.wants_refactor()) {
      if (lptrace::on()) [[unlikely]]
        trace_refactor(opt);
      force_refactor = false;
      if (!refactor()) degen = false;  // columns were replaced: not the virtual problem's basis any more
      if (degen) {
        // The virtual values from those of the nonbasic variables, exactly as the true ones below.
        x_.swap(p2_y_);
        compute_primal();
        x_.swap(p2_y_);
        for (Index p = 0; p < m_; ++p) {
          const Index j = basic_[p];
          if (p2_y_[j] < p2_ylo_[j]) p2_ylo_[j] = p2_y_[j];
          else if (p2_y_[j] > p2_yhi_[j]) p2_yhi_[j] = p2_y_[j];
        }
      }
      compute_primal();
      if (mode == 1) {
        // Phase 1: a marked variable that the fresh values put inside its bounds (the ratio test lets a step
        // overshoot by the tolerance) is feasible from here on; the reduced costs below see its cost gone.
        for (Index p = 0; p < m_; ++p) {
          const Index j = basic_[p];
          if (!p2_p1_[j] || x_[j] < lb_[j] - ptol * ftol_[j] || x_[j] > ub_[j] + ptol * ftol_[j]) continue;
          p2_p1_[j] = 0;
          wcost_[j] = 0.0;
          wlb_[j] = lb_[j];
          wub_[j] = ub_[j];
          degen = false;  // its sides in the virtual problem were those of the working bounds
        }
      }
      compute_duals();
      // What the fresh values put outside the working bounds by more than the tolerance (the ratio test keeps
      // them inside up to it, so this is drift of the updates) gets the bound moved onto it. Far outside
      // (1000 tolerances, relative to the value) is no drift but a basis gone bad: the loop gives up as at
      // its cap, and the caller's fallback goes on from the true bounds.
      bool broken = false;
      for (Index p = 0; p < m_; ++p) {
        const Index j = basic_[p];
        const double t = ptol * ftol_[j];
        const double v = std::max(wlb_[j] - x_[j], x_[j] - wub_[j]);
        if (v <= t) continue;
        broken = broken || !(v <= 1e3 * t * std::max(1.0, std::abs(x_[j])));  // also a NaN
        move_bound(j, x_[j] < wlb_[j]);
      }
      if (broken) return finish(LpStatus::IterationLimit);
    }
    if (bad_weights > 3) {
      for (Index j = 0; j < N; ++j) p2_ref_[j] = status_[j] != VarStatus::Basic, p2_w_[j] = 1.0;
      bad_weights = 0;
    }
    // ---- Pricing: devex over the variables dual infeasible in unscaled terms (dftol_) ----
    Index q = -1;
    {
      double best = 0.0;
      const VarStatus* stat = status_.data();
      const double* dv = d_.data();
      const double* wv = p2_w_.data();
      for (Index j = 0; j < N; ++j) {
        const VarStatus st = stat[j];
        if (st == VarStatus::Basic) continue;
        const double dj = dv[j];
        const double infeas = st == VarStatus::AtLower ? -dj : st == VarStatus::AtUpper ? dj : std::abs(dj);
        if (infeas <= dtol * dftol_[j] || wlb_[j] == wub_[j]) continue;
        const double score = infeas * infeas / wv[j];
        if (score > best) best = score, q = j;
      }
    }
    if (q < 0) return finish(LpStatus::Optimal);
    column(q, alpha_);
    lu_.ftran(alpha_, dens_col_);
    note_density(dens_col_, alpha_);
    const std::vector<double>& alpha = alpha_.dense;
    // The reduced cost again, from the column, and the column's weight in the reference framework.
    double dq = wcost_[q], gamma = p2_ref_[q] ? 1.0 : 0.0, amax = 0.0;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      const Index jb = basic_[p];
      dq -= wcost_[jb] * alpha[p];
      if (p2_ref_[jb]) gamma += alpha[p] * alpha[p];
      amax = std::max(amax, std::abs(alpha[p]));
    }
    if (!std::isfinite(dq)) {
      // NaN / inf from an ill-conditioned eta file (as in the dual loop): once more from a fresh factorization.
      if (factor_updated() && retries < 3) {
        ++retries;
        force_refactor = true;
        continue;
      }
      return finish(fail("non-finite primal column"));
    }
    d_[q] = dq;
    {
      const VarStatus st = status_[q];
      const double infeas = st == VarStatus::AtLower ? -dq : st == VarStatus::AtUpper ? dq : std::abs(dq);
      if (infeas <= dtol * dftol_[q]) {
        // No candidate after all; the third in a row has all reduced costs recomputed.
        if (factor_updated() && ++retries >= 3) force_refactor = true, retries = 0;
        continue;
      }
    }
    if (p2_w_[q] > 3.0 * gamma) ++bad_weights;
    dir = dq < 0 ? 1.0 : -1.0;
    piv = 1e-9 * std::max(1.0, amax);
    if (implied_block_ && implied_entering(q, dir)) piv = 0.0;
    held = unb_held_now(q, dir);
    // ---- Ratio test ----
    Index r = -1;
    bool virt = false, left = false, flip = false;
    // In the true values; false: nothing blocks and the entering variable has no other bound.
    const auto true_test = [&] {
      r = ratio_test(x_.data(), wlb_.data(), wub_.data(), false);
      const double range = wub_[q] - wlb_[q];
      if (!is_finite(range) && (r < 0 || test_unbounded())) {
        unb_q_ = q, unb_dir_ = dir;
        return false;
      }
      flip = r < 0 || range <= std::max(ratio_r, 0.0);
      return true;
    };
    if (degen) {
      r = ratio_test(p2_y_.data(), p2_ylo_.data(), p2_yhi_.data(), true);
      if (r >= 0) virt = true;
      else degen = false, left = true;
    }
    if (!virt) {
      if (!true_test()) return finish(LpStatus::Unbounded);
      if (!flip && !left && (leave_lower ? x_[basic_[r]] - wlb_[basic_[r]] : wub_[basic_[r]] - x_[basic_[r]]) <= ptol * ftol_[basic_[r]]) {
        // The leaving variable stands on its bound: a degenerate vertex. (Not right after an episode: its
        // rows do not block this column, so the row found here is on its bound by the tolerance's margin
        // only, and the pivot is made as it is.)
        enter_degenerate();
        const Index rv = ratio_test(p2_y_.data(), p2_ylo_.data(), p2_yhi_.data(), true);
        if (rv >= 0) {
          r = rv, virt = true;
        } else {
          degen = false;
          if (!true_test()) return finish(LpStatus::Unbounded);
        }
      }
    }
    if (virt && std::abs(alpha[r]) < kSmallPivot * amax) {
      // The virtual problem's row has a pivot far below the column's largest entry, which may sit in a row
      // that is not degenerate and so has no say there. The ratio test in the true values (the largest pivot
      // among the rows within the tolerance of the smallest ratio: a tiny step instead of none) takes over
      // if its pivot is much larger (neos-3656078-kumeu, whose columns have entries of 1e6 and more beside
      // degenerate rows with entries near 1: 4 of 86 pivots).
      const Index rv = r;
      const double ratio_v = ratio_r;
      const bool lower_v = leave_lower;
      if (true_test() && !flip && std::abs(alpha[r]) >= kPivotGain * std::abs(alpha[rv])) virt = false, degen = false, ++size_pivots;
      else r = rv, ratio_r = ratio_v, leave_lower = lower_v, flip = false;
    }
    if (piv == 0.0 && !flip && r >= 0 && std::abs(alpha[r]) <= 1e-9 * std::max(1.0, amax))
      g_implied_pivots.fetch_add(1, std::memory_order_relaxed);
    if (held) {
      if (!virt && !flip && r >= 0 && std::abs(alpha[r]) <= piv) g_unbounded_held_pivots.fetch_add(1, std::memory_order_relaxed);
      unb_held_.clear();
      held = false;
    }
    if (flip) {
      // The entering variable moves to its other bound.
      const double range = wub_[q] - wlb_[q];
      for (Index k = 0; k < alpha_.count; ++k) x_[basic_[alpha_.nz[k]]] -= dir * range * alpha[alpha_.nz[k]];
      if (status_[q] == VarStatus::AtLower) status_[q] = VarStatus::AtUpper, x_[q] = wub_[q];
      else status_[q] = VarStatus::AtLower, x_[q] = wlb_[q];
      if (lptrace::on()) [[unlikely]]
        trace_iteration("p2", -1, q, -1, range, 0.0, 0.0, 1);
      ++total_iterations_;
      ++pivots;
      count_iteration_work(0, alpha_.count);
      add_work(n_);
      continue;
    }
    unit_btran(r);
    note_density(dens_rho_, rho_);
    pivot_row(rho_, true);
    const double alpha_rq = alpha[r];
    {
      // The pivot element from the row and from the column must agree (as in the dual loop).
      const double row_a = arow_mark_[q] == arow_gen_ ? arow_[q] : 0.0;
      if (std::abs(alpha_rq - row_a) > 1e-6 * std::max(1.0, std::abs(alpha_rq)) || std::abs(alpha_rq) < 1e-11) {
        if (factor_updated() && retries < 3) {
          ++retries;
          force_refactor = true;
          continue;
        }
        if (std::abs(alpha_rq) < 1e-11) return finish(fail("tiny pivot"));
      }
    }
    retries = 0;
    const Index jl = basic_[r];
    double theta = ratio_r;
    ++pivots;
    if (virt) {
      // A pivot of the virtual problem: the basis changes, no true value moves.
      double* y = p2_y_.data();
      if (theta < 0.0) {
        theta = 0.0;
        (leave_lower ? p2_ylo_[jl] : p2_yhi_[jl]) = y[jl];
      }
      if (theta != 0.0) {
        for (Index k = 0; k < alpha_.count; ++k) y[basic_[alpha_.nz[k]]] -= dir * theta * alpha[alpha_.nz[k]];
        y[q] += dir * theta;
      }
      y[jl] = leave_lower ? p2_ylo_[jl] : p2_yhi_[jl];
      // The leaving variable's true value is within the tolerance of its bound; beyond rounding level the
      // bound moves onto it.
      const double bound = leave_lower ? wlb_[jl] : wub_[jl];
      if (std::abs(x_[jl] - bound) > 1e-9 * std::max(1.0, std::abs(bound))) move_bound(jl, leave_lower);
      else x_[jl] = bound;
      ++virtual_pivots;
      ++dbg_pzero_;
    } else {
      if (theta < 0.0) {
        theta = 0.0;
        move_bound(jl, leave_lower);
      }
      if (theta <= 1e-12) ++dbg_pzero_;
      if (theta != 0.0) {
        for (Index k = 0; k < alpha_.count; ++k) x_[basic_[alpha_.nz[k]]] -= dir * theta * alpha[alpha_.nz[k]];
        x_[q] += dir * theta;
      }
      x_[jl] = leave_lower ? wlb_[jl] : wub_[jl];
    }
    // ---- Reduced costs and devex weights from the pivot row ----
    const double theta_d = dq / alpha_rq;
    const double gq = gamma / (alpha_rq * alpha_rq);
    for (Index t = 0; t < arow_count_; ++t) {
      const Index j = arow_nz_[t];
      const double ar = arow_[j];
      d_[j] -= theta_d * ar;
      const double w = gq * ar * ar + (p2_ref_[j] ? 1.0 : 0.0);
      if (w > p2_w_[j]) p2_w_[j] = w;
    }
    d_[q] = 0.0;
    d_[jl] = -theta_d;
    p2_w_[jl] = std::max(gq, 1.0);
    if (dse_live) {
      double wr = 0.0;
      tau_.clear();
      for (Index e = 0; e < rho_.count; ++e) {
        const Index i = rho_.nz[e];
        const double v = rho_.dense[i];
        wr += v * v;
        tau_.dense[i] = v;
        tau_.nz[tau_.count++] = i;
      }
      lu_.ftran(tau_, dens_tau_, false);
      for (Index e = 0; e < alpha_.count; ++e) {
        const Index p = alpha_.nz[e];
        if (p == r) continue;
        const double ratio = alpha[p] / alpha_rq;
        dse_[p] = std::max(dse_[p] - 2.0 * ratio * tau_.dense[p] + ratio * ratio * wr, 1e-6);
      }
      dse_[r] = std::max(wr / (alpha_rq * alpha_rq), 1e-6);
      if (4 * pivots > m_) dse_live = false;
    }
    lu_.update(r, alpha_);
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    status_[jl] = (leave_lower || wlb_[jl] == wub_[jl]) ? VarStatus::AtLower : VarStatus::AtUpper;
    masks_.swap(q, jl);
    if (mode == 1 && p2_p1_[jl]) {
      // Phase 1: an infeasible variable has reached the bound it violated (the only one it has here) and is
      // an ordinary nonbasic variable from now on. Its cost goes, which changes its own reduced cost only.
      const bool below = p2_p1_[jl] == 1;
      p2_p1_[jl] = 0;
      d_[jl] -= wcost_[jl];
      wcost_[jl] = 0.0;
      wlb_[jl] = lb_[jl];
      wub_[jl] = ub_[jl];
      status_[jl] = (below || lb_[jl] == ub_[jl]) ? VarStatus::AtLower : VarStatus::AtUpper;
      x_[jl] = below ? lb_[jl] : ub_[jl];
      if (degen) {
        // It left in a pivot of the virtual problem (it stood within the tolerance of that bound): there it
        // is a nonbasic variable on the bound's other side from now on.
        p2_ylo_[jl] = below ? p2_y_[jl] : -kInf;
        p2_yhi_[jl] = below ? kInf : p2_y_[jl];
        if (lb_[jl] == ub_[jl]) p2_ylo_[jl] = p2_yhi_[jl] = p2_y_[jl];
      }
    }
    if (lptrace::on()) [[unlikely]]
      trace_iteration(virt ? "p2v" : "p2", r, q, jl, theta, 0.0, alpha_rq, 0);
    ++total_iterations_;
    count_iteration_work(alpha_.count, alpha_.count);
    add_work(n_);
  }
}

// MILP_LP_PRIMAL_COLD: the primal simplex from the basis at hand (the slack basis of a cold solve), with the
// true costs and bounds. Phase 1 minimizes the sum of the primal infeasibilities with primal2_loop: a basic
// variable below its lower bound has cost -1 and that bound as its only (upper) working bound, one above its
// upper bound cost 1 and that bound as its lower one. The ratio test stops at the first bound reached, so a
// feasible variable stays feasible and an infeasible one leaves the basis on the bound it violated; the costs
// of the basic variables therefore never change under way and the reduced costs need no recomputation (the
// textbook phase 1: no long steps through the breakpoints of the infeasibility sum). Phase 2 is primal2_loop
// on the true costs. Returns Optimal with an optimal basis; Infeasible if phase 1 ends with infeasibilities
// (no proof is recorded: the caller lets the dual simplex decide from the basis reached).
// Measured on the 22 presolved root LPs of the LP benchmark (one thread, 120 s): 14 solved against the dual
// simplex's 19 (21 with MILP_LP_PRIMAL2). Faster on neos-3988577-wolgan (33659 iterations, 7.7 s, against
// 120026, 58.4 s) and in iterations on neos-3216931-puriri (18281 against 27160; 3.0 s against 2.4 s);
// level on chromaticindex512-7 and dano3_5; 3 to 10 times the iterations on irish-electricity, neos-2746589-
// doon, neos-631710, uccase9, snp-02-004-104; no result on gfd-schedulen180f7d50m30k18, kumeu, kasavu,
// supportcase22, uccase12, rail01 and triptim1. Two thirds to nearly all of its pivots are pivots of the
// virtual problem, in both phases (triptim1's phase 1: 119130 of 119200 in 103 episodes, 625 of 1940
// infeasibilities left at the limit; uccase12's: 123500 of 165263, then a phase 2 that does not end; irish-
// electricity: 184467 of 202942 over both). Not a racer as it stands.
LpStatus DualSimplex::primal_cold(const LpOptions& opt) {
  const double ptol = opt.tol.primal_feas;
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  p2_p1_.assign(n_ + m_, 0);
  Index infeasible = 0;
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    const double t = ptol * ftol_[j];
    if (x_[j] < lb_[j] - t) p2_p1_[j] = 1, ++infeasible;
    else if (x_[j] > ub_[j] + t) p2_p1_[j] = 2, ++infeasible;
  }
  LpStatus st = LpStatus::Optimal;
  const long long it0 = total_iterations_;
  if (infeasible > 0) {
    std::fill(wcost_.begin(), wcost_.end(), 0.0);
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p];
      if (p2_p1_[j] == 1) wcost_[j] = -1.0, wlb_[j] = -kInf, wub_[j] = lb_[j];
      else if (p2_p1_[j] == 2) wcost_[j] = 1.0, wlb_[j] = ub_[j], wub_[j] = kInf;
    }
    compute_duals();
    st = primal2_loop(opt, 1);
    // Back to the true problem; what is still marked and outside its bounds is the infeasibility left.
    Index left = 0;
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p];
      if (!p2_p1_[j]) continue;
      wlb_[j] = lb_[j];
      wub_[j] = ub_[j];
      const double t = ptol * ftol_[j];
      left += x_[j] < lb_[j] - t || x_[j] > ub_[j] + t;
    }
    wcost_ = cost_;
    compute_duals();
    if (trace)
      std::fprintf(stderr, "LPTRACE primal phase 1 %s: %d infeasible at the start, %d left, %lld it, %.2fs\n", to_string(st), infeasible,
                   left, total_iterations_ - it0, t_timer.elapsed() - solve_start_);
    if (st == LpStatus::Optimal && left > 0) st = LpStatus::Infeasible;
  }
  if (st == LpStatus::Optimal) {
    const long long it1 = total_iterations_;
    st = primal2_loop(opt, 2);
    if (trace)
      std::fprintf(stderr, "LPTRACE primal phase 2 %s: %lld it, %.2fs\n", to_string(st), total_iterations_ - it1,
                   t_timer.elapsed() - solve_start_);
  }
  // The dual steepest-edge weights of the basis reached (one solve per row), for the dual simplex that goes on
  // from it, in this solve or in the next. Not after a failure when the caller restores its state then
  // (cold_weights_ false: the wider range repair's proof re-solves, most of which fail).
  dse_.assign(m_, 1.0);
  dse_ok_ = false;
  if (st != LpStatus::TimeLimit && st != LpStatus::IterationLimit && (cold_weights_ || st == LpStatus::Optimal)) {
    for (Index p = 0; p < m_; ++p) {
      unit_btran(p);
      double w = 0.0;
      for (Index e = 0; e < rho_.count; ++e) w += rho_.dense[rho_.nz[e]] * rho_.dense[rho_.nz[e]];
      dse_[p] = std::max(w, 1e-6);
    }
    dse_ok_ = true;
  }
  return st;
}

void DualSimplex::trace_move(Index entering, Index leaving) {
  MoveTrace& t = *move_trace_;
  const auto kind = [&](Index j) {
    return j >= n_ ? MoveTrace::kLogical : move_is_int_[j] ? MoveTrace::kInteger : MoveTrace::kContinuous;
  };
  MoveTrace::Point& e = t.end;
  if (leaving < 0) ++e.flips;
  else ++e.pivots, ++e.swaps[kind(entering)][kind(leaving)];
  e.work = work_ - move_work0_;
  if (e.work > t.budget) return;
  // The work only grows: the last move that comes here is the last one within the budget.
  t.within = e;  // (without the point, which is taken at the end of the call)
  t.within.x.assign(x_.begin(), x_.begin() + n_);
}

long long DualSimplex::degenerate_moves(const std::vector<char>& is_int, const LpOptions& opt, long long max_pivots,
                                        long long max_work, const double* target, MoveTrace* trace) {
  if (trace) {
    const long long budget = trace->budget;
    *trace = MoveTrace{};
    trace->budget = budget;
  }
  if (m_ == 0) return 0;
  const long long work0 = work_;
  const double dtol = opt.tol.dual_feas;
  // True costs and bounds, fresh values and duals (rows may have been removed since the solve).
  wcost_ = cost_;
  wlb_ = lb_;
  wub_ = ub_;
  for (Index j = 0; j < n_ + m_; ++j) place_nonbasic(j);
  if (has_factor_ && lu_.num_updates() == 0) settle_factor();
  if (!has_factor_ || lu_.num_updates() > 0) {
    if (!refactor()) return 0;
  }
  compute_primal();
  compute_duals();
  // Nonbasic variables with a nonzero reduced cost stay at their bound: every point reachable is optimal.
  for (Index j = 0; j < n_ + m_; ++j) {
    if (status_[j] == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
    if (std::abs(d_[j]) > dtol * dftol_[j]) wlb_[j] = wub_[j] = x_[j];
  }
  // Distance to the rounding of the current point over the binary-like integer columns.
  std::fill(wcost_.begin(), wcost_.end(), 0.0);
  for (Index j = 0; j < n_; ++j) {
    if (!is_int[j] || !(ub_[j] - lb_[j] == 1.0)) continue;
    wcost_[j] = (target ? target[j] : x_[j]) - lb_[j] < 0.5 ? 1.0 : -1.0;
  }
  compute_duals();
  LpOptions o = opt;
  o.iteration_limit = max_pivots;
  o.checkpoint = nullptr;
  solve_start_ = t_timer.elapsed();
  iter_start_ = total_iterations_;
  primal_window_ = std::max<Index>(200, (n_ + m_) / 20);
  primal_pos_ = 0;
  const long long saved_limit = work_limit_;
  if (max_work >= 0) work_limit_ = work_limit_ >= 0 ? std::min(work_limit_, work_ + max_work) : work_ + max_work;
  if (trace) {
    trace->setup = trace->within.work = trace->end.work = work_ - work0;
    trace->within.x.assign(x_.begin(), x_.begin() + n_);
    move_trace_ = trace, move_is_int_ = is_int.data(), move_work0_ = work0;
  }
  primal_loop(o);
  if (trace) {
    move_trace_ = nullptr, move_is_int_ = nullptr;
    trace->end.work = work_ - work0;
    trace->end.x.assign(x_.begin(), x_.begin() + n_);
    if (!cscale_.empty()) {
      for (Index j = 0; j < n_; ++j) trace->within.x[j] *= cscale_[j], trace->end.x[j] *= cscale_[j];
    }
  }
  work_limit_ = saved_limit;
  primal_window_ = 0;
  const long long pivots = total_iterations_ - iter_start_;
  // Back to the true problem; the next solve recomputes everything from the basis.
  wcost_ = cost_;
  wlb_ = lb_;
  wub_ = ub_;
  dse_.assign(m_, 1.0);
  dse_ok_ = false;
  values_ok_ = false;
  moves_.clear();
  return pivots;
}

Index DualSimplex::pivot_out_rows(const std::vector<Index>& rows, const std::function<bool()>& stop) {
  if (stop && stop()) return 0;
  settle_factor();
  if (!has_factor_ && !refactor(false)) return 0;
  Index entered = 0, seen = 0;
  for (Index i : rows) {
    const Index q = n_ + i;
    if (i < 0 || i >= m_ || status_[q] == VarStatus::Basic) continue;
    const bool renew = lu_.num_updates() >= 50 || lu_.wants_refactor();
    if (stop && (renew || (++seen & 15) == 0) && stop()) break;
    if (renew && !refactor(false)) break;
    column(q, alpha_);
    lu_.ftran(alpha_, dens_col_);
    Index r = -1;
    double best = 1e-7;
    for (Index k = 0; k < alpha_.count; ++k) {
      const Index p = alpha_.nz[k];
      if (std::abs(alpha_.dense[p]) > best) best = std::abs(alpha_.dense[p]), r = p;
    }
    if (r < 0) continue;
    const Index jl = basic_[r];
    lu_.update(r, alpha_);
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    const double l = wlb_[jl], u = wub_[jl];
    if (!is_finite(l) && !is_finite(u)) status_[jl] = VarStatus::AtZero;
    else if (is_finite(u) && (!is_finite(l) || std::abs(x_[jl] - u) < std::abs(x_[jl] - l))) status_[jl] = VarStatus::AtUpper;
    else status_[jl] = VarStatus::AtLower;
    dse_[r] = 1.0;
    dse_ok_ = false;
    ++entered;
  }
  if (entered > 0) {
    masks_.basis_changed();
    values_ok_ = false;
    moves_.clear();
  }
  return entered;
}

void DualSimplex::add_rows(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                           const std::vector<double>& value, const std::vector<double>& lb,
                           const std::vector<double>& ub) {
  if (count == 0) return;
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  g_row_adds.fetch_add(1, std::memory_order_relaxed);
  // Rebuild CSR then CSC with the new rows appended (scaled internally).
  static const bool no_scale = std::getenv("MILP_NO_LP_SCALING") != nullptr;
  const Index m_base = m_;
  if (!carry_.empty()) carry_.resize(m_base + count, 0.0);  // MILP_CUT_ROWTOL=64: set_row_carry sets them
  if (!wide_.empty()) wide_.resize(m_base + count, {0.0, 0.0});
  if (cscale_mode_ != 0) [[unlikely]] {
    // MILP_LP_COL_SCALE: the next solve chooses the scales again where the new rows can change the choice. A scaled column
    // that is not tiny in one of them is not tiny in every row any more: all scales go now. An entry that is tiny in its
    // row may be in a column that had none, or be larger than the column's others (T-0790).
    bool tiny = false, ordinary = false;
    for (Index r = 0; r < count; ++r) {
      double mx = 0.0;
      tiny |= tiny_entry(value.data() + start[r], start[r + 1] - start[r], &mx);
      for (Index k = start[r]; k < start[r + 1] && !cscale_.empty() && !ordinary; ++k)
        ordinary = cscale_[index[k]] != 1.0 && value[k] != 0.0 && std::abs(value[k]) >= kColTiny * mx;
    }
    if (ordinary) unscale_columns();
    cscale_tiny_ |= tiny;
    cscale_due_ |= tiny || ordinary;
  }
  std::vector<double> scaled, unscaled_tol;
  for (Index r = 0; r < count; ++r) {
    const Index len = start[r + 1] - start[r];
    rscale_.push_back(1.0);
    if (!no_scale) compute_row_scale(m_base + r, index.data() + start[r], value.data() + start[r], len);
    if (unscaled_) [[unlikely]] {  // as unscale_rows: the scale gives the dual tolerance only
      unscaled_tol.push_back(std::min(1.0, rscale_[m_base + r]));
      rscale_[m_base + r] = 1.0;
    }
    scaled.assign(value.data() + start[r], value.data() + start[r] + len);
    for (double& v : scaled) v *= rscale_[m_base + r];
    if (!cscale_.empty()) [[unlikely]] {
      for (Index k = 0; k < len; ++k) scaled[k] *= cscale_[index[start[r] + k]];
    }
    At_.append(index.data() + start[r], scaled.data(), len);
  }
  At_.num_minor = n_;
  if (!a_sorted_) {
    A_ = At_.transpose();
    a_sorted_ = true;
  } else {
    // The new rows' entries go to the ends of their columns, where a transpose of At_ puts them: one pass that
    // moves the columns up, last first, instead of the count-and-scatter of all entries (in a tree, rows come
    // at most nodes: the transposes here and in remove_rows were 4% of swath3's tree time).
    const Index old_nnz = A_.nnz(), add = At_.end(m_base + count - 1) - At_.begin(m_base);
    a_count_.assign(n_, 0);
    for (Index p = At_.begin(m_base); p < At_.end(m_base + count - 1); ++p) ++a_count_[At_.index[p]];
    A_.index.resize(old_nnz + add);
    A_.value.resize(old_nnz + add);
    Index off = add;  // entries of the new rows in the columns before j + 1
    for (Index j = n_ - 1; j >= 0; --j) {
      const Index b = A_.start[j], e = A_.start[j + 1], cj = a_count_[j];
      A_.start[j + 1] = e + off;
      off -= cj;
      a_count_[j] = e + off;  // where the column's new entries start
      if (off == 0) break;    // the columns before keep their place
      std::move_backward(A_.index.begin() + b, A_.index.begin() + e, A_.index.begin() + e + off);
      std::move_backward(A_.value.begin() + b, A_.value.begin() + e, A_.value.begin() + e + off);
    }
    for (Index r = 0; r < count; ++r) {
      for (Index p = At_.begin(m_base + r); p < At_.end(m_base + r); ++p) {
        const Index q = a_count_[At_.index[p]]++;
        A_.index[q] = m_base + r;
        A_.value[q] = At_.value[p];
      }
    }
    A_.num_minor = m_base + count;
  }
  const Index m_old = m_;
  m_ += count;
  for (Index r = 0; r < count; ++r) {
    const Index j = n_ + m_old + r;
    const double rs = rscale_[m_old + r];
    cost_.push_back(0.0);
    lb_.push_back(-ub[r] * rs);
    ub_.push_back(-lb[r] * rs);
    wcost_.push_back(0.0);
    wlb_.push_back(-ub[r] * rs);
    wub_.push_back(-lb[r] * rs);
    ftol_.push_back(std::min(1.0, rs));
    dftol_.push_back(unscaled_ ? unscaled_tol[r] : dual_tol_factor(rs));
    status_.push_back(VarStatus::Basic);
    basic_.push_back(j);
    // Logical value: s = -a x.
    double act = 0.0;
    for (Index k = start[r]; k < start[r + 1]; ++k) act += value[k] * (x_[index[k]] * col_scale(index[k]));
    x_.push_back(-act * rs);
    d_.push_back(0.0);
    arow_.push_back(0.0);
    arow_mark_.push_back(0);
    dse_.push_back(1.0);
    dse_new_.push_back(m_old + r);
  }
  rho_.resize(m_);
  alpha_.resize(m_);
  tau_.resize(m_);
  flipcol_.resize(m_);
  // MILP_LU_BORDER: the factor stays; the new rows are bordered on at its next use (settle_factor; a
  // basis set before that makes the work unnecessary).
  if (!cscale_.empty()) make_col_views();
  if (!lu_border()) has_factor_ = false;
  values_ok_ = false;
  moves_.clear();
}

void DualSimplex::settle_factor() {
  if (!has_factor_) return;
  const Index m0 = lu_.dim(), k = m_ - m0;
  if (k == 0) return;
  // C: the new rows' (scaled) entries at the basic structurals, by basis position. The logicals of the
  // other rows have none there.
  brd_pos_.assign(n_, -1);
  for (Index p = 0; p < m0; ++p)
    if (basic_[p] < n_) brd_pos_[basic_[p]] = p;
  brd_start_.assign(1, 0);
  brd_index_.clear();
  brd_value_.clear();
  for (Index r = m0; r < m_; ++r) {
    for (Index q = At_.begin(r); q < At_.end(r); ++q) {
      const Index p = brd_pos_[At_.index[q]];
      if (p < 0) continue;
      brd_index_.push_back(p);
      brd_value_.push_back(At_.value[q]);
    }
    brd_start_.push_back(static_cast<Index>(brd_index_.size()));
  }
  bool want = false;
  for (Index p : dse_new_) want = want || p >= m0;
  brd_weight_.assign(k, 1.0);
  const Index eta0 = lu_.eta_nnz();
  if (!lu_.add_rows(k, brd_start_.data(), brd_index_.data(), brd_value_.data(), want ? brd_weight_.data() : nullptr)) {
    g_border_fallbacks.fetch_add(1, std::memory_order_relaxed);
    has_factor_ = false;
    return;
  }
  g_border_rows.fetch_add(k, std::memory_order_relaxed);
  add_work(kWorkSolve * (static_cast<long long>(lu_.eta_nnz() - eta0) + static_cast<long long>(brd_index_.size()) + k));
  if (want) {
    // A new row's basic logical has DSE weight ||e_r B^{-1}||^2 = 1 + ||a_B B^{-1}||^2 (as computed in run()).
    Index w = 0;
    for (Index p : dse_new_) {
      if (p >= m0 && p < m_ && basic_[p] == n_ + p) {
        dse_[p] = std::max(brd_weight_[p - m0], 1.0);
        continue;
      }
      dse_new_[w++] = p;
    }
    dse_new_.resize(w);
  }
}

void DualSimplex::remove_rows(const std::vector<Index>& rows) {
  if (rows.empty()) return;
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  g_row_removes.fetch_add(1, std::memory_order_relaxed);
  dse_new_.clear();
  std::vector<char> del(m_, 0);
  for (Index i : rows) del[i] = 1;
  bool basis_ok = true;
  for (Index i : rows) basis_ok = basis_ok && status_[n_ + i] == VarStatus::Basic;
  // MILP_LU_BORDER: the removed rows' basic logicals leave the factor with their rows (the rows added since
  // the factorization, not bordered on yet, just leave).
  bool keep_factor = false;
  if (lu_border() && has_factor_ && basis_ok) {
    const Index m0 = lu_.dim();
    std::vector<Index> frows, fpos;
    bool ok = true;
    for (Index p = 0; p < m_; ++p) {
      const Index j = basic_[p];
      if (j < n_ || !del[j - n_]) continue;
      if ((p < m0) != (j - n_ < m0)) ok = false;  // cannot happen: added rows' logicals stay at their own positions
      if (p < m0) frows.push_back(j - n_), fpos.push_back(p);
    }
    keep_factor = ok && lu_.remove_rows(frows, fpos);
    if (keep_factor) g_reduce_rows.fetch_add(static_cast<long long>(frows.size()), std::memory_order_relaxed);
    else g_reduce_fallbacks.fetch_add(1, std::memory_order_relaxed);
  }
  // Row-wise rebuild.
  SparseMatrix At;
  At.num_minor = n_;
  std::vector<Index> newpos(m_, -1);
  std::vector<double> rs;
  Index m_new = 0;
  for (Index i = 0; i < m_; ++i) {
    if (del[i]) continue;
    newpos[i] = m_new++;
    At.append(At_.index.data() + At_.begin(i), At_.value.data() + At_.begin(i), At_.end(i) - At_.begin(i));
    rs.push_back(rscale_[i]);
  }
  At_ = std::move(At);
  masks_.clear();
  if (!a_sorted_) {
    A_ = At_.transpose();
    a_sorted_ = true;
  } else {
    // The columns lose the removed rows' entries in place (the same as a transpose of the new At_).
    Index w = 0;
    for (Index j = 0; j < n_; ++j) {
      const Index b = A_.start[j], e = A_.start[j + 1];
      A_.start[j] = w;
      for (Index p = b; p < e; ++p) {
        const Index i = newpos[A_.index[p]];
        if (i < 0) continue;
        A_.index[w] = i;
        A_.value[w] = A_.value[p];
        ++w;
      }
    }
    A_.start[n_] = w;
    A_.index.resize(w);
    A_.value.resize(w);
    A_.num_minor = m_new;
  }
  if (!cscale_.empty()) make_col_views();
  // MILP_LP_COL_SCALE: a column may have lost the only row where it was not tiny, if any row holds a tiny entry.
  cscale_due_ |= cscale_tiny_;
  rscale_ = std::move(rs);
  if (!carry_.empty()) {
    Index w = 0;
    for (Index i = 0; i < m_; ++i) {
      if (!del[i]) carry_[w++] = carry_[i];
    }
    carry_.resize(m_new);
  }
  if (!wide_.empty()) {
    Index w = 0;
    for (Index i = 0; i < m_ && i < static_cast<Index>(wide_.size()); ++i) {
      if (!del[i]) wide_[w++] = wide_[i];
    }
    wide_.resize(m_new);
  }
  auto compact = [&](auto& v) {
    Index w = n_;
    for (Index i = 0; i < m_; ++i) {
      if (!del[i]) v[w++] = v[n_ + i];
    }
    v.resize(n_ + m_new);
  };
  compact(cost_);
  compact(lb_);
  compact(ub_);
  compact(wcost_);
  compact(wlb_);
  compact(wub_);
  compact(status_);
  compact(x_);
  compact(d_);
  compact(ftol_);
  compact(dftol_);
  arow_.assign(n_ + m_new, 0.0);
  arow_mark_.assign(n_ + m_new, 0);
  arow_count_ = 0;
  std::vector<Index> basic;
  std::vector<double> dse;
  for (Index p = 0; p < m_; ++p) {
    Index j = basic_[p];
    if (j >= n_) {
      if (del[j - n_]) continue;
      j = n_ + newpos[j - n_];
    }
    basic.push_back(j);
    dse.push_back(dse_[p]);
  }
  m_ = m_new;
  basic_ = std::move(basic);
  dse_ = std::move(dse);
  rho_.resize(m_);
  alpha_.resize(m_);
  tau_.resize(m_);
  flipcol_.resize(m_);
  if (!basis_ok || static_cast<Index>(basic_.size()) != m_) reset_basis();
  if (!keep_factor) has_factor_ = false;
  values_ok_ = false;
  moves_.clear();
}

void DualSimplex::forget_solves() {
  prop_ok_ = cp_ok_ = false;
  rr_col_.clear();
  noise_.clear();
  floor_rejected_.clear();
  range_reject_sig_ = 0;
  implied_q_ = -1;
  unb_held_.clear();
  has_farkas_ = has_ray_ = false;
  values_ok_ = false;
  moves_.clear();
}

void DualSimplex::set_costs(const std::vector<double>& cost) {
  forget_solves();
  if (!cscale_.empty()) [[unlikely]] {
    bool fits = true;
    for (Index j = 0; j < n_ && fits; ++j) fits = is_finite(cost[j] * cscale_[j]);
    if (!fits) {
      unscale_columns();
      cscale_due_ = true;
    }
  }
  for (Index j = 0; j < n_; ++j) cost_[j] = wcost_[j] = cost[j] * col_scale(j);
  compute_pert_scale();
}

void DualSimplex::add_cols(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                           const std::vector<double>& value, const std::vector<double>& cost,
                           const std::vector<double>& lb, const std::vector<double>& ub) {
  if (count == 0) return;
  forget_solves();
  masks_.clear();
  const Index n_old = n_, add = start[count], old_nnz = At_.nnz();
  // The rows first, with the model's numbers: the new columns are the last ones, so their entries go to the ends of the
  // rows, which move up, the last one first (as the columns in add_rows).
  std::vector<Index> added(static_cast<size_t>(m_), 0), first;  // first: the rows that had no entry
  for (Index p = 0; p < add; ++p) ++added[index[p]];
  At_.index.resize(old_nnz + add);
  At_.value.resize(old_nnz + add);
  a_count_.assign(m_, 0);
  Index off = add;  // new entries in the rows before i + 1
  for (Index i = m_ - 1; i >= 0 && off > 0; --i) {
    const Index b = At_.start[i], e = At_.start[i + 1];
    At_.start[i + 1] = e + off;
    off -= added[i];
    a_count_[i] = e + off;  // where the row's new entries start
    if (b == e && added[i] > 0) first.push_back(i);
    std::move_backward(At_.index.begin() + b, At_.index.begin() + e, At_.index.begin() + e + off);
    std::move_backward(At_.value.begin() + b, At_.value.begin() + e, At_.value.begin() + e + off);
  }
  for (Index k = 0; k < count; ++k) {
    for (Index p = start[k]; p < start[k + 1]; ++p) {
      const Index q = a_count_[index[p]]++;
      At_.index[q] = n_old + k;
      At_.value[q] = value[p];
    }
  }
  At_.num_minor = n_old + count;
  // A row that had no entry had nothing to take its scale from. Its logical is basic (no other variable could be) and alone
  // in its row of the basis matrix: the factor and the weights do not see the scale.
  static const bool no_scale = std::getenv("MILP_NO_LP_SCALING") != nullptr;
  if (no_scale || unscaled_) first.clear();
  for (const Index i : first) {
    const double old = rscale_[i];
    compute_row_scale(i, At_.index.data() + At_.begin(i), At_.value.data() + At_.begin(i), At_.end(i) - At_.begin(i));
    const double rs = rscale_[i], f = rs / old;
    const Index j = n_old + i;
    lb_[j] *= f, ub_[j] *= f, x_[j] *= f;
    if (i < static_cast<Index>(wide_.size())) wide_[i].first *= f, wide_[i].second *= f;
    ftol_[j] = std::min(1.0, rs);
    dftol_[j] = dual_tol_factor(rs);
  }
  for (Index i = 0; i < m_; ++i) {
    for (Index q = At_.end(i) - added[i]; q < At_.end(i); ++q) At_.value[q] *= rscale_[i];
  }
  for (Index k = 0; k < count; ++k) {
    for (Index p = start[k]; p < start[k + 1]; ++p) {
      a_sorted_ = a_sorted_ && (p == start[k] || index[p - 1] < index[p]);
      A_.index.push_back(index[p]);
      A_.value.push_back(value[p] * rscale_[index[p]]);
    }
    A_.start.push_back(old_nnz + start[k + 1]);
  }
  A_.num_major = n_ = n_old + count;
  // The logicals' entries move up behind the new columns'.
  const auto insert = [&](auto& v, const auto& from) { v.insert(v.begin() + n_old, from.begin(), from.end()); };
  const std::vector<double> zero(static_cast<size_t>(count), 0.0), one(static_cast<size_t>(count), 1.0);
  insert(cost_, cost);
  insert(lb_, lb);
  insert(ub_, ub);
  insert(x_, zero);
  insert(d_, zero);
  insert(ftol_, one);
  insert(dftol_, one);
  insert(status_, std::vector<VarStatus>(static_cast<size_t>(count), VarStatus::AtLower));
  wcost_ = cost_;
  wlb_ = lb_;
  wub_ = ub_;
  for (Index& j : basic_) {
    if (j >= n_old) j += count;
  }
  for (Index j = n_old; j < n_; ++j) place_nonbasic(j);
  arow_.assign(n_ + m_, 0.0);
  arow_mark_.assign(n_ + m_, 0);
  arow_count_ = 0;
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  for (Index k = 0; k < count; ++k) perturb_rand_.push_back(unif(rng_));
  if (!cscale_.empty()) [[unlikely]] {
    cscale_.resize(n_, 1.0);
    make_col_views();
  }
  // A new entry can be tiny in its row, or so large that others are.
  cscale_due_ |= cscale_mode_ != 0;
  compute_pert_scale();
  add_work(static_cast<long long>(At_.nnz()) + n_ + m_);
}

Index DualSimplex::pivot_out_cols(const std::vector<Index>& cols) {
  const auto basic = [&](Index j) { return status_[j] == VarStatus::Basic; };
  if (std::none_of(cols.begin(), cols.end(), basic)) return 0;
  settle_factor();
  if (!has_factor_) refactor(false);  // may put columns of a singular basis out itself
  std::vector<Index> at(static_cast<size_t>(n_), -1);
  for (Index p = 0; p < m_; ++p) {
    if (basic_[p] < n_) at[basic_[p]] = p;
  }
  Index left = 0;
  for (const Index j : cols) {
    if (!basic(j)) continue;
    if (!has_factor_ || lu_.num_updates() >= 50 || lu_.wants_refactor()) {
      refactor(false);
      if (!basic(j)) continue;
    }
    const Index r = at[j];
    unit_btran(r);
    Index row = -1;
    double best = 0.0;
    for (Index k = 0; k < rho_.count; ++k) {
      const Index i = rho_.nz[k];
      if (basic(n_ + i) || !(std::abs(rho_.dense[i]) > best)) continue;
      best = std::abs(rho_.dense[i]), row = i;
    }
    if (row < 0) continue;
    const Index q = n_ + row;
    if (best > 1e-7) {
      column(q, alpha_);
      lu_.ftran(alpha_, dens_col_);
    }
    if (best > 1e-7 && std::abs(alpha_.dense[r]) > 1e-7) lu_.update(r, alpha_);
    else has_factor_ = false;  // too small for an update, though not for the factor of the new basis, maybe
    basic_[r] = q;
    status_[q] = VarStatus::Basic;
    status_[j] = VarStatus::AtLower;
    place_nonbasic(j);
    dse_[r] = 1.0;
    dse_ok_ = false;
    ++left;
  }
  masks_.basis_changed();
  values_ok_ = false;
  moves_.clear();
  return left;
}

void DualSimplex::remove_cols(const std::vector<Index>& cols) {
  if (cols.empty()) return;
  forget_solves();
  masks_.clear();
  bool basis_ok = true;
  std::vector<Index> to(static_cast<size_t>(n_), 0);  // a column's new index; -1: it goes
  for (const Index j : cols) {
    to[j] = -1;
    basis_ok = basis_ok && status_[j] != VarStatus::Basic;
  }
  const Index n_old = n_;
  Index n_new = 0;
  for (Index& t : to) {
    if (t == 0) t = n_new++;
  }
  Index w = 0;
  for (Index j = 0; j < n_old; ++j) {
    if (to[j] < 0) continue;
    const Index b = A_.start[j], e = A_.start[j + 1];  // not overwritten yet: to[j] <= j
    A_.start[to[j]] = w;
    for (Index p = b; p < e; ++p, ++w) A_.index[w] = A_.index[p], A_.value[w] = A_.value[p];
  }
  A_.start.resize(static_cast<size_t>(n_new) + 1);
  A_.start[n_new] = w;
  A_.index.resize(w);
  A_.value.resize(w);
  A_.num_major = n_new;
  w = 0;
  for (Index i = 0; i < m_; ++i) {
    const Index b = At_.start[i], e = At_.start[i + 1];
    At_.start[i] = w;
    for (Index p = b; p < e; ++p) {
      const Index j = to[At_.index[p]];
      if (j < 0) continue;
      At_.index[w] = j;
      At_.value[w] = At_.value[p];
      ++w;
    }
  }
  At_.start[m_] = w;
  At_.index.resize(w);
  At_.value.resize(w);
  At_.num_minor = n_new;
  // Entries by column, then whatever follows them (the logicals').
  const auto compact = [&](auto& v) {
    size_t k = 0;
    for (size_t j = 0; j < v.size(); ++j) {
      if (j >= to.size() || to[j] >= 0) v[k++] = v[j];
    }
    v.resize(k);
  };
  compact(cost_);
  compact(lb_);
  compact(ub_);
  compact(x_);
  compact(d_);
  compact(ftol_);
  compact(dftol_);
  compact(status_);
  compact(perturb_rand_);
  compact(int_cols_);
  wcost_ = cost_;
  wlb_ = lb_;
  wub_ = ub_;
  n_ = n_new;
  for (Index& j : basic_) j = j < n_old ? to[j] : j - (n_old - n_new);
  arow_.assign(n_ + m_, 0.0);
  arow_mark_.assign(n_ + m_, 0);
  arow_count_ = 0;
  if (!cscale_.empty()) [[unlikely]] {
    compact(cscale_);
    make_col_views();
  }
  cscale_due_ |= cscale_tiny_;  // as in remove_rows: the row's largest entry may be gone
  if (!basis_ok) reset_basis();
  compute_pert_scale();
  add_work(static_cast<long long>(A_.nnz()) + n_ + m_);
}

bool DualSimplex::tableau_row(Index basic_var, std::vector<double>& out) {
  if (status_[basic_var] != VarStatus::Basic) return false;
  settle_factor();
  if (!has_factor_) refactor(false);
  Index r = -1;
  for (Index p = 0; p < m_; ++p) {
    if (basic_[p] == basic_var) r = p;
  }
  if (r < 0) return false;
  unit_btran(r);
  pivot_row(rho_);
  out.assign(arow_.size(), 0.0);
  for (Index t = 0; t < arow_count_; ++t) out[arow_nz_[t]] = arow_[arow_nz_[t]];
  // Unscale: logical columns refer to scaled logicals s' = r s; a logical basic row is scaled by r_k.
  for (Index i = 0; i < m_; ++i) out[n_ + i] *= rscale_[i];
  if (basic_var >= n_) {
    const double inv = 1.0 / rscale_[basic_var - n_];
    for (double& v : out) v *= inv;
  }
  if (!cscale_.empty()) [[unlikely]] {  // x_j = s_j x'_j: the row of x_B is s_B times that of x'_B, in x'_j = x_j / s_j
    const double sb = basic_var < n_ ? cscale_[basic_var] : 1.0;
    for (Index j = 0; j < n_; ++j) out[j] *= sb / cscale_[j];
    for (Index i = 0; i < m_; ++i) out[n_ + i] *= sb;
  }
  return true;
}

bool DualSimplex::tableau_row(Index basic_var, std::vector<double>& out, std::vector<Index>& nz) {
  if (status_[basic_var] != VarStatus::Basic) return false;
  settle_factor();
  if (!has_factor_) refactor(false);
  Index r = -1;
  for (Index p = 0; p < m_; ++p) {
    if (basic_[p] == basic_var) r = p;
  }
  if (r < 0) return false;
  unit_btran(r);
  tableau_work_ = rho_.count;
  for (Index k = 0; k < rho_.count; ++k) tableau_work_ += At_.end(rho_.nz[k]) - At_.begin(rho_.nz[k]);
  pivot_row(rho_);
  out.resize(arow_.size(), 0.0);
  const Index total = static_cast<Index>(arow_.size());
  tableau_work_ += 16 * arow_count_ > total ? total : arow_count_;
  if (16 * arow_count_ > total) {
    nz.clear();  // dense row: a scan is cheaper than sorting the index list
    for (Index j = 0; j < total; ++j) {
      if (arow_mark_[j] == arow_gen_) nz.push_back(j);
    }
  } else {
    nz.assign(arow_nz_.begin(), arow_nz_.begin() + arow_count_);
    std::sort(nz.begin(), nz.end());
  }
  const double inv = basic_var >= n_ ? 1.0 / rscale_[basic_var - n_] : 1.0;
  for (Index j : nz) {
    double v = arow_[j];
    if (j >= n_) v *= rscale_[j - n_];
    if (basic_var >= n_) v *= inv;
    out[j] = v;
  }
  if (!cscale_.empty()) [[unlikely]] {  // as above
    const double sb = basic_var < n_ ? cscale_[basic_var] : 1.0;
    for (Index j : nz) out[j] *= j < n_ ? sb / cscale_[j] : sb;
  }
  return true;
}

double DualSimplex::objective() const {
  double v = 0.0;
  for (Index j = 0; j < n_; ++j) v += cost_[j] * x_[j];
  return v;
}

std::vector<double> DualSimplex::col_values() const {
  std::vector<double> x(x_.begin(), x_.begin() + n_);
  if (!cscale_.empty()) [[unlikely]] {
    for (Index j = 0; j < n_; ++j) x[j] *= cscale_[j];
  }
  return x;
}

std::vector<double> DualSimplex::row_activities() const {
  std::vector<double> a(m_);
  for (Index i = 0; i < m_; ++i) a[i] = -x_[n_ + i] / rscale_[i];
  return a;
}

std::vector<double> DualSimplex::row_duals() const {
  std::vector<double> y;
  row_duals(y);
  return y;
}

bool DualSimplex::row_duals(std::vector<double>& y) const {
  if (!factor_ready()) {
    // After remove_rows lu_ is the larger basis's: its btran ran past the end of y (the cut loop's gap test, T-0640).
    y.assign(m_, 0.0);
    if (m_ > 0) g_stale_duals.fetch_add(1, std::memory_order_relaxed);
    return m_ == 0;
  }
  y.resize(m_);
  for (Index p = 0; p < m_; ++p) y[p] = cost_[basic_[p]];
  lu_.btran(y);
  for (Index i = 0; i < m_; ++i) y[i] *= rscale_[i];  // duals of the unscaled rows
  return true;
}

void DualSimplex::refine_row_duals(std::vector<double>& y) const {
  if (!factor_ready()) return;
  std::vector<double> r(static_cast<size_t>(m_));
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    double hi = -cost_[j], lo = 0.0;
    if (j < n_) {
      for (Index q = A_.begin(j); q < A_.end(j); ++q)
        exact::dot2_add(hi, lo, A_.value[q], y[A_.index[q]] / rscale_[A_.index[q]]);
    } else {
      hi += y[j - n_] / rscale_[j - n_];
    }
    r[p] = -(hi + lo);
  }
  lu_.btran(r);
  for (Index i = 0; i < m_; ++i) y[i] += r[i] * rscale_[i];
}

void DualSimplex::set_row_carry(Index i, double d) {
  if (carry_.empty()) {
    if (d == 0.0) return;
    carry_.assign(m_, 0.0);
    carry_lazy_ = carry_lazy_env();
  }
  if (carry_[i] < 0.0 && i < static_cast<Index>(wide_.size())) {
    // A widened row gets a new carry: back to its tight sides first (the new carry is charged on them).
    const Index j = n_ + i;
    rr_col_.clear();
    lb_[j] = wlb_[j] = wide_[i].first;
    ub_[j] = wub_[j] = wide_[i].second;
    const double old = x_[j];
    place_nonbasic(j);
    if (status_[j] != VarStatus::Basic) note_move(j, old);
  }
  // The lazy form's implied sides (side_lo, side_hi) read the carry: the propagations' caches go.
  if (carry_lazy_ && carry_[i] != d) prop_ok_ = cp_ok_ = false;
  carry_[i] = d;
}

Index DualSimplex::widen_carried_rows() {
  if (!carry_lazy_ || carry_.empty()) return 0;
  if (wide_.size() < carry_.size()) wide_.resize(carry_.size(), {0.0, 0.0});
  Index k = 0;
  for (Index i = 0; i < static_cast<Index>(carry_.size()) && i < m_; ++i) {
    const double d = carry_[i];
    if (!(d > 0.0)) continue;
    const Index j = n_ + i;
    wide_[i] = {lb_[j], ub_[j]};
    const double h = d * rscale_[i];  // exact (a power of two), unless it overflows to inf: then the side is gone
    if (is_finite(lb_[j])) lb_[j] = std::nextafter(lb_[j] - h, -kInf);
    if (is_finite(ub_[j])) ub_[j] = std::nextafter(ub_[j] + h, kInf);
    wlb_[j] = lb_[j];
    wub_[j] = ub_[j];
    const double old = x_[j];
    place_nonbasic(j);
    if (status_[j] != VarStatus::Basic) note_move(j, old);
    carry_[i] = -d;
    ++k;
  }
  if (k > 0) {
    prop_ok_ = cp_ok_ = false;
    rr_col_.clear();
    carry_wide_ = true;
    g_carry_rows.fetch_add(k, std::memory_order_relaxed);
  }
  return k;
}

void DualSimplex::tighten_carried_rows() {
  if (!carry_wide_) return;
  carry_wide_ = false;
  bool any = false;
  for (Index i = 0; i < static_cast<Index>(carry_.size()) && i < m_; ++i) {
    if (!(carry_[i] < 0.0)) continue;
    const Index j = n_ + i;
    lb_[j] = wlb_[j] = wide_[i].first;
    ub_[j] = wub_[j] = wide_[i].second;
    const double old = x_[j];
    place_nonbasic(j);
    if (status_[j] != VarStatus::Basic) note_move(j, old);
    carry_[i] = -carry_[i];
    any = true;
  }
  if (any) {
    prop_ok_ = cp_ok_ = false;
    rr_col_.clear();
  }
}

Index DualSimplex::carried_rows() const {
  Index k = 0;
  for (double d : carry_) k += d > 0.0;
  return k;
}

double DualSimplex::carried_charge(const std::vector<double>& y) const {
  // Rounded to nearest: a count, not a bound.
  double s = 0.0;
  const Index m = std::min(static_cast<Index>(carry_.size()), static_cast<Index>(y.size()));
  for (Index i = 0; i < m; ++i) {
    if (carry_[i] > 0.0 && y[i] != 0.0) s += std::abs(y[i]) * carry_[i];
  }
  return s;
}

void DualSimplex::wrong_side(const std::vector<double>& x, const std::vector<double>& y, Index first_cut,
                             double out[9]) const {
  for (int k = 0; k < 9; ++k) out[k] = 0.0;
  if (static_cast<Index>(x.size()) < n_) return;
  const SparseMatrix& R = scaled_row_matrix();
  for (Index i = 0; i < m_ && i < static_cast<Index>(y.size()); ++i) {
    const double yi = y[i];
    if (yi == 0.0) continue;
    const double side = yi > 0.0 ? -var_upper(n_ + i) : -var_lower(n_ + i);  // row lower / upper side
    const double us = 1.0 / rscale_[i];
    double a = 0.0;
    for (Index p = R.begin(i); p < R.end(i); ++p) a += R.value[p] * us * x[R.index[p]];
    if (!std::isfinite(side)) {
      out[5] += yi * a;
      continue;
    }
    out[7] += yi * side;
    const double viol = yi > 0.0 ? side - a : a - side;  // > 0: x on the wrong side of the side y uses
    if (!(viol > 0.0)) continue;
    const double t = std::abs(yi) * viol;
    const double cr = row_carry(i);
    if (i < first_cut) {
      out[0] += t;
    } else if (cr <= 0.0) {
      out[1] += t;
    } else {
      const double w = std::abs(yi) * std::min(viol, cr);
      out[3] += w;
      out[2] += t - w;
    }
  }
  const std::vector<double> d = reduced_costs();
  for (Index j = 0; j < n_; ++j) {
    out[8] += cost_[j] / col_scale(j) * x[j];
    if (d[j] == 0.0) continue;
    const double lo = col_lower(j), hi = col_upper(j);
    const double b = d[j] > 0.0 ? lo : hi;
    if (!std::isfinite(b)) {
      out[6] += d[j] * x[j];
      continue;
    }
    out[7] += d[j] * b;
    if (d[j] > 0.0 && x[j] < lo) out[4] += d[j] * (lo - x[j]);
    if (d[j] < 0.0 && x[j] > hi) out[4] += -d[j] * (x[j] - hi);
  }
}

std::vector<double> DualSimplex::reduced_costs() const {
  std::vector<double> y = row_duals();
  std::vector<double> d(n_);
  const SparseMatrix& C = scaled_col_matrix();
  for (Index j = 0; j < n_; ++j) {
    double dj = cost_[j] / col_scale(j);
    // The model's coefficient: the scaled entry over its row's scale (a power of two: exact).
    for (Index p = C.begin(j); p < C.end(j); ++p) dj -= C.value[p] / rscale_[C.index[p]] * y[C.index[p]];
    d[j] = dj;
  }
  return d;
}

bool DualSimplex::safe_bound_enabled() {
  static const bool on = lp_knob("MILP_SAFE_BOUND", 1.0) != 0.0;
  return on;
}

double DualSimplex::safe_bound(const std::vector<double>& y, double tau) const {
  return lagrangian_safe(y, tau, true, safe_strict_, carry_lazy_, false, safe_exact_enabled());
}

double DualSimplex::farkas_bound(const std::vector<double>& y, double tau) const {
  // A ray's margin: error-free only at MILP_LP_SAFE_EXACT=1 (the Farkas check's half of the switch).
  return lagrangian_safe(y, tau, false, safe_strict_, carry_lazy_, false, safe_exact_rays());
}

void DualSimplex::set_safe_strict(bool on) {
  static const bool kOff = [] { const char* e = std::getenv("MILP_SAFE_STRICT"); return e && e[0] == '0'; }();
  safe_strict_ = on && !kOff;
}

double DualSimplex::lagrangian_safe(const std::vector<double>& y, double tau, bool with_cost, bool strict,
                                    bool carry, bool drop, bool exact) const {
  // Rounding: every product and sum is in round-to-nearest; the error terms use eps = 2u (DBL_EPSILON),
  // twice the unit roundoff, which also covers the rounding of the error terms themselves. Scaling is by
  // powers of two, so the unscaled data (At_ times 1 / rscale_, bounds / rscale_) is exact.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();  // absolute error of an underflowing product
  // exact (MILP_LP_SAFE_EXACT, T-0212; MILP_FARKAS_RECHECK): every product split exactly by an fma and the reduced costs summed
  // error-free (Dot2, kept as r_j + rlo: exact_dot.hpp), so the rounding term is the compensated sum's own (about
  // eps |s|) instead of eps times the terms. sb_r_ and sb_a_ hold the same values either way.
  sb_r_.assign(n_, 0.0);
  sb_a_.assign(n_, 0.0);
  sb_cnt_.assign(n_, 0);
  if (exact) sb_lo_.assign(n_, 0.0);
  Sum2 sum;
  double S = 0.0, E = 0.0;  // sum of |terms|; error terms
  double P = 0.0;           // exact: sum of |terms| that carry a rounding error (2 eps each)
  double C = 0.0;           // the part of E charged for dual infeasibilities within tau (sb_charge_)
  double H = 0.0;           // the part of C on nonbasic variables whose sign is certain (sb_hidden_)
  double R = 0.0;           // MILP_LP_RATIO_RANGE: what their ratio steps add to H (sb_ratio_); never part of E
  double Rl = 0.0;          // =2: the part of R from the logicals' steps (sb_ratio_rows_)
  double Rn = 0.0;          // MILP_LP_RATIO_DEGEN: what the nominal steps add to R over the measured ones (sb_nominal_)
  const bool rr_rows = rr_logicals();
  sb_value_ = -kInf;
  sb_charge_ = 0.0;
  sb_hidden_ = sb_ratio_ = sb_ratio_rows_ = sb_nominal_ = 0.0;
  sb_round_ = kInf;
  sb_unc_ = -kInf;
  sb_carry_ = 0.0;
  sb_bound_ = -kInf;
  sb_off_bound_ = -kInf;
  sb_off_round_ = kInf;
  // MILP_CUT_ROWTOL=128: a tight carried row's finite side taken at b + d_c (its term drops by |y_i| d_c).
  const Index carried = carry ? std::min(m_, static_cast<Index>(carry_.size())) : 0;
  double carry_sum = 0.0;
  long long carry_terms = 0;
  const bool implied = implied_range_enabled();  // the safe bound and the Farkas check alike
  const bool logical = logical_range_enabled();  // likewise
  // MILP_FARKAS_FREE_TOL: a ray's Lagrangian (no costs) calls a free column's r_j certain without the absolute floor
  // (the implied sides are widened in row_side); 1 (off, or with the costs): the floor as before.
  const bool free_ray = !with_cost && free_rules();
  const double certain_floor = free_ray ? 0.0 : 1.0;
  bool inf_marked = false;  // MILP_FARKAS_INF_FLOOR: its trace mark written (once an evaluation)
  long long implied_terms = 0, logical_terms = 0;
  // MILP_LP_DUAL_FLOOR_REL: a sign that the old floor calls noise is certain beyond the basis's measured noise too, for
  // the LP's own duals (sb_y_) with the costs. Measured at the first nonbasic variable whose charge v is more than its
  // share of a tenth of the repair's tolerance (all the ones left out stay below that tenth). rel: -1 not measured
  // yet, 0 off or not to be had, 1 measured. With strict too such a sign adds to the hidden part and does not make the
  // bound -inf: a reduced cost of 1e-14 is worth its step, and -inf at every node of a bilinear model closes none.
  sb_floor_ = 0.0;
  double F = 0.0;  // the part of H and R that only the new floor calls certain (sb_floor_)
  long long floor_terms = 0;
  int rel = with_cost && &y == &sb_y_ && dual_floor_enabled() ? -1 : 0;
  double rel_min = -1.0;
  const auto floor_certain = [&](Index j, double dj, double v, double old_floor) {
    if (status_[j] == VarStatus::Basic) return false;  // its own reduced cost is 0
    if (rel_min < 0.0) rel_min = 0.1 * kRangeTol * std::max(1.0, std::abs(objective() + obj_offset_)) / (n_ + m_);
    if (!(v > rel_min)) return false;
    if (rel < 0) rel = measure_noise() ? 1 : 0;
    if (rel == 0 || !(std::abs(dj) > dual_floor(j, dj, old_floor))) return false;
    ++floor_terms;
    return true;
  };
  for (Index i = 0; i < m_ && i < static_cast<Index>(y.size()); ++i) {
    const double yi = y[i];
    if (yi == 0.0) continue;
    const double side = yi > 0.0 ? -var_upper(n_ + i) : -var_lower(n_ + i);  // row lower / upper side
    double act;
    if (!std::isfinite(side)) {
      if (!(std::abs(yi) <= tau)) continue;  // y_i = 0 (also a NaN)
      if (logical && status_[n_ + i] != VarStatus::Basic &&
          std::isfinite(act = -logical_side(i, yi > 0.0) / rscale_[i])) {
        // MILP_LP_LOGICAL_RANGE: y_i a x >= y_i act, act the least (y_i > 0) or largest activity over the column
        // bounds, already widened outward (unscaled by a power of two: exact); a proof where the charge below is a
        // tolerance. Its product and sum as the finite sides'.
        const double t = yi * act;
        sum.add(t);
        S += std::abs(t);
        if (exact) sum.add(std::fma(yi, act, -t));  // y_i act - t, exact up to underflow
        ++logical_terms;
      } else if (drop) {
        continue;  // y_i = 0 here too: the row is left out of the proof, not charged
      } else {
        bool certain = std::abs(yi) > 1e-13;
        if (strict && certain) return -kInf;
        const double mag = std::max(1.0, std::abs(var_value(n_ + i)));
        const double c = std::abs(yi) * mag;
        if (rel != 0 && !certain) [[unlikely]] {  // the logical's reduced cost, scaled: -y_i / rscale_i
          const double s = rr_rows ? ratio_step(n_ + i, yi > 0.0) / rscale_[i] : 0.0;
          certain = floor_certain(n_ + i, -yi / rscale_[i], std::abs(yi) * std::max(mag, s), 1e-13 / rscale_[i]);
          if (certain) F += std::abs(yi) * std::max(mag, s);  // hidden, strict or not
        }
        E += c;
        C += c;
        if (certain && status_[n_ + i] != VarStatus::Basic) {
          H += c;
          // MILP_LP_RATIO_RANGE=2: the logical moved by its ratio step, where that is measured and longer, as a
          // structural's below. The step is scaled (as x_[n_ + i]); 1 / rscale_i (a power of two) unscales it. The
          // logical's reduced cost is -y_i, so it moves up for y_i > 0.
          if (const double s = rr_rows && with_cost ? ratio_step(n_ + i, yi > 0.0) / rscale_[i] : 0.0; s > mag) {
            const double v = std::abs(yi) * (s - mag);
            R += v;
            Rl += v;
            if (rr_nominal_ > 0) [[unlikely]]
              Rn += std::abs(yi) * (s - std::max(mag, measured_step(n_ + i) / rscale_[i]));
          }
        }
      }
    } else {
      const double t = yi * side;
      sum.add(t);
      S += std::abs(t);
      if (exact) sum.add(std::fma(yi, side, -t));  // y_i side - t, exact up to underflow
      if (i < carried && carry_[i] > 0.0) {
        carry_sum += std::abs(yi) * carry_[i];
        ++carry_terms;
      }
    }
    const double us = 1.0 / rscale_[i];
    if (exact) {
      for (Index p = At_.begin(i); p < At_.end(i); ++p) {
        const Index j = At_.index[p];
        const double a = At_.value[p] * us;
        exact::dot2_add(sb_r_[j], sb_lo_[j], a, yi);
        sb_a_[j] += std::abs(a * yi);
        ++sb_cnt_[j];
      }
      continue;
    }
    for (Index p = At_.begin(i); p < At_.end(i); ++p) {
      const Index j = At_.index[p];
      const double v = (At_.value[p] * us) * yi;
      sb_r_[j] += v;
      sb_a_[j] += std::abs(v);
      ++sb_cnt_[j];
    }
  }
  for (Index j = 0; j < n_; ++j) {
    const double cj = with_cost ? cost_[j] : 0.0;
    double rj, ej, rlo = 0.0;  // r_j = rj + rlo within ej
    // |r_j - computed r_j| <= gamma_{k+1} (|c_j| + sum_i |a_ij y_i|) for k products (dot product bound).
    const double k = sb_cnt_[j] + 2.0;
    const double ek = k * eps * (std::abs(cj) + sb_a_[j]) + k * tiny;
    if (exact) {
      // Twice the bound on |r_j - (rj + rlo)| (dot2_finish), so a sign test against ej holds although rlo is
      // dropped from it (|rlo| <= u |rj|).
      ej = exact::dot2_finish(cj, sb_r_[j], sb_lo_[j], sb_a_[j], sb_cnt_[j], rj, rlo);
    } else {
      rj = cj - sb_r_[j];
      ej = ek;
    }
    if (rj == 0.0 && sb_cnt_[j] == 0) continue;  // c_j = 0 exactly, no rows
    const double l = lb_[j], u = ub_[j];
    const bool lf = std::isfinite(l), uf = std::isfinite(u);
    double b;
    if (lf && uf) {
      // min over the box of r x >= r~ b - e_j max(|l|, |u|) for any r within e_j of r~ (b = l or u by sign).
      b = rj > 0.0 ? l : u;
      E += ej * std::max(std::abs(l), std::abs(u));
    } else if (lf && rj - ej >= 0.0) {
      b = l;
      E += ej * std::abs(l);
    } else if (uf && rj + ej <= 0.0) {
      b = u;
      E += ej * std::abs(u);
    } else if (implied && std::abs(rj) <= tau && std::abs(rj) > ej && status_[j] != VarStatus::Basic &&
               std::isfinite(b = implied_side(j, rj < 0.0))) {
      // MILP_LP_IMPLIED_RANGE: the sign of r_j is certain and its side infinite (else a branch above), so min r x
      // over the implied side is r~ b - e_j |b|, a proof where the charge below is a tolerance (T-0148).
      E += ej * std::abs(b);
      ++implied_terms;
    } else if (std::abs(rj) <= tau) {
      // The noise of the LP's own (plain) reduced costs, whichever way r_j was summed here; a ray's (free_ray) has
      // no absolute part.
      const double old_floor = 1e-13 * (certain_floor + std::abs(cj) + sb_a_[j]) + 10.0 * ek;
      bool certain = std::abs(rj) > old_floor;
      // MILP_FARKAS_FREE_TOL: certain by its rule only (the floor would have charged the column).
      if (free_ray && certain && !(std::abs(rj) > 1e-13 * (1.0 + std::abs(cj) + sb_a_[j]) + 10.0 * ek)) [[unlikely]] {
        if (strict) free_acted_ = true;
        if (!free_quiet_) g_free_tol_certain.fetch_add(1, std::memory_order_relaxed);
      }
      // MILP_FARKAS_INF_FLOOR (T-0894): a ray's r_j beyond its own rounding bound has a certain sign, and here that
      // sign points to an infinite side (the branches above took the others), so the ray proves nothing: no floor.
      if (!certain && !with_cost && std::abs(rj) > ej && farkas_inf_floor_enabled()) [[unlikely]] {
        certain = true;
        if (!free_quiet_) g_inf_floor_certain.fetch_add(1, std::memory_order_relaxed);
        if (!inf_marked && !free_quiet_ && lptrace::on()) lptrace::line("mark fi j=%d", static_cast<int>(j));
        inf_marked = true;
      }
      if (strict && certain) return -kInf;
      double mag = std::max(1.0, std::abs(x_[j]));
      if (lf) mag = std::max(mag, std::abs(l));
      if (uf) mag = std::max(mag, std::abs(u));
      if (rel != 0 && !certain && (rj < 0.0 ? !uf : !lf)) [[unlikely]] {  // the side r_j points to is infinite
        const double v = std::abs(rj) * std::max(mag, rr_col_.empty() ? 0.0 : ratio_step(j, rj < 0.0));
        certain = floor_certain(j, rj, v, old_floor);
        if (certain) F += v;  // hidden, strict or not
      }
      // drop (MILP_FARKAS_STRICT, MILP_FARKAS_RECHECK): an infinite side is charged as in plain arithmetic, the
      // error-free sum or not.
      E += (std::abs(rj) + (exact && !drop ? std::abs(rlo) + ej : ek)) * mag;
      C += std::abs(rj) * mag;
      if (certain && status_[j] != VarStatus::Basic) {
        H += std::abs(rj) * mag;
        // MILP_LP_RATIO_RANGE: the column moved by its ratio step, where that is measured and longer. An estimate of
        // one basis, so only in the hidden part, which lowers what the charge claims; the bound's E keeps mag.
        if (const double s = rr_col_.empty() || !with_cost ? 0.0 : ratio_step(j, rj < 0.0); s > mag) {
          R += std::abs(rj) * (s - mag);
          if (rr_nominal_ > 0) [[unlikely]]
            Rn += std::abs(rj) * (s - std::max(mag, measured_step(j)));
        }
      }
      continue;
    } else if (with_cost && col_scale(j) > 1.0 && status_[j] == VarStatus::Basic &&
               std::abs(rj) <= 1e-13 * (1.0 + std::abs(cj) + sb_a_[j]) + 10.0 * ek) [[unlikely]] {
      // MILP_LP_COL_SCALE: tau is the model's, the cost is the scale times the model's. A basic column's own reduced
      // cost is 0, and what the rounding of the duals leaves of it, one unit of a cost of 2.5 * 2^33, is 4e-6: more than
      // tau, where the model's column has 4e-16 (T-0771; without fma, so on x86). Noise by the test above is charged
      // as it is there, |r_j| max(1, |x_j|) in the model's units; a nonbasic column's sign still refuses the bound.
      double mag = std::max(1.0 / col_scale(j), std::abs(x_[j]));
      if (lf) mag = std::max(mag, std::abs(l));
      if (uf) mag = std::max(mag, std::abs(u));
      E += (std::abs(rj) + (exact && !drop ? std::abs(rlo) + ej : ek)) * mag;
      C += std::abs(rj) * mag;
      continue;
    } else {
      return -kInf;
    }
    const double t = rj * b;
    sum.add(t);
    S += std::abs(t);
    if (exact) {
      // rj b - t exactly (up to underflow) plus rlo b, rounded once: (rj + rlo) b = t + tl within u |tl|.
      const double tl = std::fma(rlo, b, std::fma(rj, b, -t));
      sum.add(tl);
      P += std::abs(tl);
    }
  }
  const double s = sum.value();
  const double ne = static_cast<double>(sum.n) * eps;
  // Products (u |t| each), the compensated sum, the final subtraction and underflow.
  if (exact) {
    // The same Lagrangian plus the objective's constant, one more (exact) term of the sum: where the constant cancels
    // most of it, the rounding of the sum (2 eps |value|) falls with it (MILP_SAFE_OFFSET_TOL's test; not otherwise
    // read).
    Sum2 os = sum;
    os.add(obj_offset_);
    const double v = os.value();
    const double nv = static_cast<double>(os.n) * eps;
    double eo = E + 2.0 * eps * P + 2.0 * eps * std::abs(v) + nv * nv * (S + P + std::abs(obj_offset_)) +
                static_cast<double>(os.n) * tiny;
    eo *= 1.0 + 4.0 * eps;
    if (std::isfinite(v - eo)) sb_off_bound_ = v - eo, sb_off_round_ = eo - C;
    // Only the low parts tl carry a product's rounding; every other term is split exactly, its underflow (tiny / 2
    // per fma, two per column at most) within sum.n tiny. The compensated sum's second-order term is over all terms
    // added (S + P and the split parts, which are below u S).
    E += 2.0 * eps * P + 2.0 * eps * std::abs(s) + ne * ne * (S + P) + static_cast<double>(sum.n) * tiny;
  } else {
    E += 2.0 * eps * S + 2.0 * eps * std::abs(s) + ne * ne * S + static_cast<double>(sum.n) * tiny;
  }
  E *= 1.0 + eps;
  const double bound = s - E;
  // MILP_FARKAS_FREE_TOL: a ray's term at an implied side, widened by the rows' tolerance (side_widen).
  if (free_ray && implied_terms > 0 && side_widen() > 0.0) free_acted_ = true;
  if (free_quiet_) [[unlikely]]
    implied_terms = logical_terms = 0;  // free_old_margin's evaluations move no counter
  if (implied_terms > 0) {
    g_implied_bounds.fetch_add(1, std::memory_order_relaxed);
    g_implied_terms.fetch_add(implied_terms, std::memory_order_relaxed);
  }
  if (logical_terms > 0) {
    g_logical_bounds.fetch_add(1, std::memory_order_relaxed);
    g_logical_terms.fetch_add(logical_terms, std::memory_order_relaxed);
  }
  if (std::isfinite(bound)) sb_value_ = s, sb_charge_ = C, sb_hidden_ = H + R, sb_ratio_ = R, sb_round_ = E - C;
  if (std::isfinite(bound)) sb_ratio_rows_ = Rl, sb_nominal_ = Rn;
  if (std::isfinite(bound)) sb_floor_ = F;
  if (floor_terms > 0) [[unlikely]]
    g_floor_charges.fetch_add(floor_terms, std::memory_order_relaxed);
  if (!std::isfinite(bound)) return -kInf;
  sb_bound_ = bound;
  if (carry_terms == 0) return bound;
  sb_unc_ = bound;
  return carried_down(bound, carry_sum, carry_terms, &sb_carry_);
}

double DualSimplex::refined_bound() const {
  if (!factor_ready() || !carry_.empty()) return -kInf;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  constexpr int kParts = 6;
  // [A I] x = 0 on the scaled data (powers of two, so the same LP): for any y, c^T x = sum_j d_j x_j over the columns
  // and the logicals, d = c - [A I]^T y. y is the sum of `y`'s vectors, never rounded to fewer.
  std::vector<std::vector<double>> y;
  // sum: an exact sum as doubles that do not overlap, the largest last (Shewchuk's expansions; Python's math.fsum).
  std::vector<double> sum;
  const auto grow = [&sum](double v) {
    size_t out = 0;
    for (const double part : sum) {
      const double s = v + part, err = exact::two_sum_err(v, part, s);
      if (err != 0.0) sum[out++] = err;
      v = s;
    }
    sum.resize(out);
    if (v != 0.0) sum.push_back(v);
  };
  // d_j = r + rl within the returned error, r of d_j's sign; size: |c_j| + sum_i |a_ij y_i|.
  const auto reduced = [&](Index j, double& r, double& rl, double& size) {
    sum.clear();
    grow(cost_[j]);
    size = std::abs(cost_[j]);
    long long k = 0;
    const auto add = [&](double a, Index i) {
      for (const std::vector<double>& part : y) {
        const double v = part[i];
        if (v == 0.0) continue;
        const double p = -a * v;
        grow(p);
        grow(std::fma(-a, v, -p));
        size += std::abs(p);
        ++k;
      }
    };
    if (j < n_) {
      for (Index q = A_.begin(j); q < A_.end(j); ++q) add(A_.value[q], A_.index[q]);
    } else {
      add(1.0, j - n_);
    }
    const size_t t = sum.size();
    r = t > 0 ? sum[t - 1] : 0.0;
    rl = t > 1 ? sum[t - 2] : 0.0;
    return (t > 2 ? 2.0 * std::abs(sum[t - 3]) : 0.0) + static_cast<double>(k) * tiny;
  };
  // The exact duals of the basis make every basic reduced cost 0. Each part: what the parts so far leave of them,
  // solved for with the LP's factor (the first from the costs: row_duals).
  for (int k = 0; k < kParts; ++k) {
    std::vector<double> part(static_cast<size_t>(m_));
    bool any = false;
    for (Index p = 0; p < m_; ++p) {
      double rl, size;
      reduced(basic_[p], part[p], rl, size);
      any = any || part[p] != 0.0;
    }
    if (!any) break;
    lu_.btran(part);
    for (const double v : part) {
      if (!std::isfinite(v)) return -kInf;
    }
    y.push_back(std::move(part));
  }
  Sum2 total;
  double S = 0.0, P = 0.0, E = 0.0;
  for (Index j = 0; j < n_ + m_; ++j) {
    double r, rl, size;
    const double e = reduced(j, r, rl, size);
    if (!std::isfinite(size)) return -kInf;
    if (size == 0.0) continue;
    const double l = lb_[j], u = ub_[j];
    const bool lf = std::isfinite(l), uf = std::isfinite(u);
    double b;
    if (lf && uf) {
      b = r > 0.0 ? l : u;
      E += e * std::max(std::abs(l), std::abs(u));
    } else if (lf && r - e >= 0.0) {
      b = l;
      E += e * std::abs(l);
    } else if (uf && r + e <= 0.0) {
      b = u;
      E += e * std::abs(u);
    } else if (std::abs(r) + e <= eps * eps * eps * size) {
      // 0 but for what the parts leave: the variable at its value.
      double mag = std::max(1.0, std::abs(x_[j]));
      if (lf) mag = std::max(mag, std::abs(l));
      if (uf) mag = std::max(mag, std::abs(u));
      E += (std::abs(r) + e) * mag;
      continue;
    } else {
      return -kInf;  // the LP falls along j, or the duals did not settle
    }
    const double t = r * b;
    const double tl = std::fma(rl, b, std::fma(r, b, -t));
    total.add(t);
    total.add(tl);
    S += std::abs(t);
    P += std::abs(tl);
  }
  // As lagrangian_safe's error-free form.
  const double s = total.value(), ne = static_cast<double>(total.n) * eps;
  E += 2.0 * eps * P + 2.0 * eps * std::abs(s) + ne * ne * (S + P) + static_cast<double>(total.n) * tiny;
  E *= 1.0 + static_cast<double>(n_ + m_ + 4) * eps;
  const double bound = s - E;
  return std::isfinite(bound) ? bound : -kInf;
}

double DualSimplex::safe_excess(double tau) const {
  // Plain with MILP_LP_SAFE_EXACT too: its rounding term is part of the repair's threshold (simplex.hpp).
  row_duals(sb_y_);
  lagrangian_safe(sb_y_, tau, true, false);
  if (!(sb_value_ > -kInf)) return kInf;
  const double ex = objective() - (sb_value_ - sb_charge_);
  return safe_hidden_enabled() ? ex + sb_hidden_ : ex;  // MILP_SAFE_HIDDEN
}

bool DualSimplex::safe_hidden_enabled() {
  static const bool env = lp_knob("MILP_SAFE_HIDDEN", 1.0) != 0.0;  // on by default since T-0381 (T-0367)
  const int o = g_hidden_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_safe_hidden(int mode) { g_hidden_override.store(mode, std::memory_order_relaxed); }

double DualSimplex::safe_objective(double tau, bool* below) const {
  // MILP_SAFE_BOUND=0 (a debug switch): no safe bound, so no D either; under MILP_CUT_ROWTOL=128 the pruning then
  // rests on the tight cut rows (as on the LP's rounding): the lazy form's guarantee needs the safe bound.
  SafeVerdict v;
  bool cancel = false;  // MILP_SAFE_OFFSET_TOL
  if (safe_bound_enabled()) {
    row_duals(sb_y_);
    cancel = offset_cancels(objective());
    if (cancel) g_offset_tests.fetch_add(1, std::memory_order_relaxed);
    v = safe_verdict(lagrangian_safe(sb_y_, tau, true, safe_strict_, carry_lazy_), false);
  } else {
    v.value = v.uncarried = objective();
  }
  // MILP_LP_SAFE_EXACT: the plain evaluation first, the error-free one (two to three times its cost on the server:
  // T-0212) only where the plain one leaves the LP below. Both are valid bounds; the second decides.
  // MILP_SAFE_OFFSET_TOL likewise, where the constant cancels part of the objective.
  plain_ = v;
  if (v.below && (cancel || safe_exact_enabled())) {
    if (cancel && lptrace::on()) [[unlikely]]
      lptrace::line("mark so");
    v = safe_verdict(lagrangian_safe(sb_y_, tau, true, safe_strict_, carry_lazy_, false, true), true);
    g_exact_bounds.fetch_add(1, std::memory_order_relaxed);
    if (!v.below) g_exact_confirmed.fetch_add(1, std::memory_order_relaxed);
    if (cancel) {
      g_offset_exact.fetch_add(1, std::memory_order_relaxed);
      const double obj = objective();
      if (v.below && !v.hidden && !v.closing && v.uncarried >= obj - 1e-6 * std::max(1.0, std::abs(obj)))
        g_offset_below.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (no_bound_ && safe_bound_enabled()) [[unlikely]] {  // MILP_LP_REFUSED_BOUND
    g_open_bounds.fetch_add(1, std::memory_order_relaxed);
    v = SafeVerdict{};
    v.value = v.uncarried = -kInf;
    v.below = true;
    plain_ = v;
  }
  safe_ = v;
  if (v.hidden) g_hidden_below.fetch_add(1, std::memory_order_relaxed);
  // MILP_LP_RATIO_RANGE=2: below only by the logicals' steps (safe_verdict's hidden test without them).
  if (v.hidden && sb_ratio_rows_ > 0.0 &&
      !(sb_hidden_ - sb_ratio_rows_ > kRangeTol * std::max(1.0, std::abs(objective() + obj_offset_)) + sb_round_))
    g_ratio_logical_below.fetch_add(1, std::memory_order_relaxed);
  if (v.closing) (close_gap_ ? g_contobj_below : g_objint_below).fetch_add(1, std::memory_order_relaxed);
  if (v.rounding_only) (close_gap_ ? g_contobj_round : g_objint_round).fetch_add(1, std::memory_order_relaxed);
  if (below) *below = v.below;
  return v.value;
}

bool DualSimplex::offset_cancels(double obj) const {
  return safe_offset_tol_enabled() && std::abs(obj + obj_offset_) < std::abs(obj) && std::abs(obj) > 1.0;
}

double DualSimplex::minus_down(double a, double c) {
  const double r = a - c;
  if (!std::isfinite(r)) return -kInf;
  return exact::two_sum_err(a, -c, r) < 0.0 ? std::nextafter(r, -kInf) : r;  // two_sum_err: the exact value less r
}

DualSimplex::SafeVerdict DualSimplex::safe_verdict(double sb, bool exact) const {
  const double obj = objective();
  SafeVerdict v;
  // MILP_SAFE_OFFSET_TOL (T-0145): where the objective's constant cancels part of c^T x, the LP objective is trusted
  // within 1e-6 of the displayed magnitude, as the range repair measures it, not of |c^T x| (simplex.hpp).
  const bool cancel = offset_cancels(obj);
  const double otol = 1e-6 * std::max(1.0, std::abs(cancel ? obj + obj_offset_ : obj));
  double over = 0.0;  // cancel, error-free: how far obj is above what its duals prove (inf: no bound)
  if (cancel && exact) {
    // All of it with the constant in the sums: c^T x alone has no more than ulp(|c^T x|), 1.2e-4 at 1e12, which can
    // be more than the tolerance. The value returned is the LP objective as computed, so the test is on that.
    const double z = obj + obj_offset_;
    over = (z - sb_off_bound_) + exact::two_sum_err(obj, obj_offset_, z);
    // The bound without the constant: the largest double at or below it.
    const double b = minus_down(sb_off_bound_, obj_offset_);
    sb_bound_ = b;
    sb_round_ = sb_off_round_;
    if (sb_carry_ > 0.0) sb_unc_ = b;
    sb = sb_carry_ > 0.0 ? down_by(b, sb_carry_) : b;
  }
  // MILP_CUT_ROWTOL=128: the choice on the bound without the carry (the LP's own), the value less D.
  double d = sb_carry_;
  if (carry_waived(d, sb_unc_)) {  // MILP_CARRY_WAIVE: as without a carry
    g_waive_bounds.fetch_add(1, std::memory_order_relaxed);
    sb = sb_unc_;
    d = 0.0;
  }
  const double su = d > 0.0 ? sb_unc_ : sb;
  v.uncarried = obj;
  if (safe_hidden_enabled() && sb_hidden_ > kRangeTol * std::max(1.0, std::abs(obj + obj_offset_)) + sb_round_) {
    // MILP_SAFE_HIDDEN: certain wrong signs on infinite sides that the charges hide beyond the range repair's
    // tolerance (the repair did not run, was rejected, or left them): those variables moved by their magnitude.
    // MILP_CUT_ROWTOL=128: sb is the carried bound, so the minimum bounds the model with the cuts at b + d_c.
    v.below = v.hidden = true;
    if (d > 0.0) v.uncarried = std::min(obj, su - sb_hidden_), v.carry = d;
    v.value = std::min(obj, sb - sb_hidden_);
    return v;
  }
  const bool trusted = cancel && exact ? over <= otol && !(range_rejected_ && over > 0.0)
                                       : su >= obj - otol && !(range_rejected_ && su < obj);
  if (!trusted) {
    v.below = true;
    v.uncarried = su;
    v.carry = d;
    v.value = sb;
    return v;
  }
  v.value = obj;
  if (d > 0.0) v.carry = d, v.value = down_by(obj, d);
  if (!(close_abs_ > 0.0)) return v;
  // MILP_SAFE_OBJINT: the objective is above the safe bound by at most 1e-6 relative; the integral closing rule needs
  // it within closing_tol. The same two tests with that tolerance. MILP_SAFE_CONTOBJ: the same for the gap asked.
  const double tol = closing_tol(obj);
  const bool hidden = safe_hidden_enabled() && sb_hidden_ > tol + sb_round_;
  if (!hidden && sb_bound_ >= obj - tol) return v;
  v.below = v.closing = true;
  v.rounding_only = !hidden && sb_value_ - sb_charge_ >= obj - tol;
  // MILP_CUT_ROWTOL=128: less D, as above.
  const double b = hidden ? std::min(obj, sb_bound_ - sb_hidden_) : sb_bound_;
  v.uncarried = b;
  v.carry = sb_carry_;
  v.value = sb_carry_ > 0.0 ? down_by(b, sb_carry_) : b;
  return v;
}

void DualSimplex::count_exact_unlearned() { g_exact_unlearned.fetch_add(1, std::memory_order_relaxed); }

void DualSimplex::count_exact_unfixed() { g_exact_unfixed.fetch_add(1, std::memory_order_relaxed); }

int DualSimplex::range_repair_mode() {
  static const int mode = static_cast<int>(lp_knob("MILP_LP_RANGE_REPAIR", 2.0));
  return mode;
}

bool DualSimplex::range_repair_enabled() { return range_repair_mode() != 0; }

bool DualSimplex::implied_range_enabled() { return implied_range_mode() != 0; }

int DualSimplex::implied_range_mode() {
  // 2 by default (T-0167's clean-up rule); 1 restores T-0151's form (v0.15.2); 0 the old measure. Any other value: 2.
  static const int env = [] {
    const double v = lp_knob("MILP_LP_IMPLIED_RANGE", 2.0);
    return v == 0.0 ? 0 : v == 1.0 ? 1 : 2;
  }();
  const int o = g_implied_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_implied_range(int mode) { g_implied_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::logical_range_enabled() {
  static const bool env = lp_knob("MILP_LP_LOGICAL_RANGE", 1.0) != 0.0;  // on by default since T-0384 (T-0357)
  const int o = g_logical_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_logical_range(int mode) { g_logical_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::ratio_range_enabled() {
  static const bool env = lp_knob("MILP_LP_RATIO_RANGE", 2.0) != 0.0;  // on by default since T-0550 (T-0435)
  const int o = g_ratio_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

bool DualSimplex::ratio_range_logicals() {
  static const bool env = lp_knob("MILP_LP_RATIO_RANGE", 2.0) >= 2.0;  // T-0568: =2, the default since T-0586
  const int o = g_ratio_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o >= 2;
}

void DualSimplex::set_ratio_range(int mode) { g_ratio_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::dual_floor_enabled() {
  static const bool env = lp_knob("MILP_LP_DUAL_FLOOR_REL", 1.0) != 0.0;  // T-0697; on by default since T-0723
  const int o = g_floor_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_dual_floor(int mode) { g_floor_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::ratio_degen_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_RATIO_DEGEN", 2.0));  // T-0699; =2 by default since T-0723
  const int o = g_degen_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_ratio_degen(int mode) { g_degen_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::step_ftran_scale_enabled() {
  static const bool env = lp_knob("MILP_LP_STEP_FTRAN_SCALE", 1.0) != 0.0;  // T-0752; on by default since T-0723
  const int o = g_step_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_step_ftran_scale(int mode) { g_step_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::lazy_harris_enabled() {
  static const bool env = lp_knob("MILP_LP_LAZY_HARRIS", 0.0) != 0.0;  // T-1071
  const int o = g_lazy_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

int DualSimplex::lazy_harris_debug() {
  static const int env = static_cast<int>(lp_knob("MILP_DEBUG_LP_LAZY", 0.0));
  const int o = g_lazy_debug_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_lazy_harris(int mode, int debug) {
  g_lazy_override.store(mode, std::memory_order_relaxed);
  g_lazy_debug_override.store(debug, std::memory_order_relaxed);
}

int DualSimplex::pivot_mask_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_PIVOT_MASK", 0.0));  // T-1074
  const int o = g_mask_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

int DualSimplex::pivot_mask_debug() {
  static const int env = static_cast<int>(lp_knob("MILP_DEBUG_LP_PIVOT_MASK", 0.0));
  const int o = g_mask_debug_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_pivot_mask_mode(int mode, int debug) {
  g_mask_override.store(mode, std::memory_order_relaxed);
  g_mask_debug_override.store(debug, std::memory_order_relaxed);
}

int DualSimplex::open_list_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_OPEN_LIST", 1.0));  // T-1173
  const int o = g_open_list_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_open_list(int mode) { g_open_list_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::duals_by_row_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_DUALS_BY_ROW", 1.0));  // T-1382, T-1422
  const int o = g_duals_by_row_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_duals_by_row(int mode) { g_duals_by_row_override.store(mode, std::memory_order_relaxed); }

int DualSimplex::refused_bound_mode() {
  static const int env = static_cast<int>(lp_knob("MILP_LP_REFUSED_BOUND", 3.0));  // T-0806; =3 (T-0852) since T-0723
  const int o = g_open_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void DualSimplex::set_refused_bound(int mode) { g_open_override.store(mode, std::memory_order_relaxed); }

bool DualSimplex::measure_noise() const {
  if (!factor_ready()) return noise_ok_ = false;
  // All in the scaled rows, as d_: y = B^-T c_B, the duals that compute_duals and row_duals compute.
  thread_local std::vector<double> y, hi, lo, sum, dy;
  thread_local std::vector<int> count;
  y.resize(m_);
  for (Index p = 0; p < m_; ++p) y[p] = cost_[basic_[p]];
  {
    const lptrace::Mute mute;  // the btrans are not the solve's
    lu_.btran(y);
  }
  // The costs change in load only, the matrix there, with the rows and in unscale_rows; each clears noise_.
  if (static_cast<Index>(noise_.size()) == n_ + m_ && noise_y_ == y && noise_basic_ == basic_) return noise_ok_;
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark nf");
  const lptrace::Mute mute;
  g_floor_measures.fetch_add(1, std::memory_order_relaxed);
  noise_y_ = y;
  noise_basic_ = basic_;
  noise_.assign(n_ + m_, 0.0);
  noise_d_.resize(n_ + m_);
  // The reduced costs at y, error-free (Dot2): noise_d_, and their own error in noise_.
  hi.assign(n_, 0.0);
  lo.assign(n_, 0.0);
  sum.assign(n_, 0.0);
  count.assign(n_, 0);
  for (Index i = 0; i < m_; ++i) {
    noise_d_[n_ + i] = -y[i];
    if (y[i] == 0.0) continue;
    for (Index p = At_.begin(i); p < At_.end(i); ++p) {
      const Index j = At_.index[p];
      exact::dot2_add(hi[j], lo[j], At_.value[p], y[i]);
      sum[j] += std::abs(At_.value[p] * y[i]);
      ++count[j];
    }
  }
  for (Index j = 0; j < n_; ++j) {
    double rlo;
    noise_[j] = exact::dot2_finish(cost_[j], hi[j], lo[j], sum[j], count[j], noise_d_[j], rlo);
  }
  // MILP_LP_REFUSED_BOUND=3: the same at y + dy, below (no residual: at y), and the size from which their sign counts: a few
  // roundings of their terms, so that costs which cancel but for the rounding of the data say nothing.
  constexpr double kTerms = 4.0 * std::numeric_limits<double>::epsilon();
  noise_r_ = noise_d_;
  noise_e_.resize(n_ + m_);
  for (Index j = 0; j < n_; ++j) noise_e_[j] = kTerms * (std::abs(cost_[j]) + sum[j]);
  for (Index i = 0; i < m_; ++i) noise_e_[n_ + i] = kTerms * std::abs(y[i]);
  // The residual of B^T y = c_B is the basic variables' reduced costs; dy solves B^T dy = r.
  double r1 = 0.0, r2 = 0.0;
  dy.resize(m_);
  for (Index p = 0; p < m_; ++p) {
    dy[p] = noise_d_[basic_[p]];
    if (!(std::abs(dy[p]) <= r1)) r1 = std::abs(dy[p]);  // also a NaN
  }
  if (r1 == 0.0) return noise_ok_ = true;
  lu_.btran(dy);
  hi.assign(n_, 0.0);  // B^T dy, for the residual that dy leaves
  for (Index i = 0; i < m_; ++i) {
    const double a = std::abs(dy[i]);
    if (a == 0.0) continue;
    noise_[n_ + i] += 2.0 * a;
    for (Index p = At_.begin(i); p < At_.end(i); ++p) {
      const Index j = At_.index[p];
      hi[j] += At_.value[p] * dy[i];
      noise_[j] += 2.0 * std::abs(At_.value[p]) * a;
    }
  }
  for (Index p = 0; p < m_; ++p) {
    const Index j = basic_[p];
    const double r = std::abs(noise_d_[j] - (j < n_ ? hi[j] : dy[j - n_]));
    if (!(r <= r2)) r2 = r;
  }
  if (!(r2 <= 0.1 * r1)) return noise_ok_ = false;
  // y + dy leaves r2 of the residual r1, so its reduced costs are off by that part of dy's share, and by the rounding of the
  // sums above (1e-12 of that share: rows of thousands of entries).
  const double left = r2 / r1 + 1e-12;
  for (Index j = 0; j < n_ + m_; ++j) {
    noise_r_[j] -= j < n_ ? hi[j] : dy[j - n_];
    noise_e_[j] += left * noise_[j];
  }
  return noise_ok_ = true;
}

void DualSimplex::measure_ratio_ranges(const LpOptions& opt, int degen) {
  rr_col_.clear();
  rr_step_.clear();
  rr_real_.clear();
  rr_nominal_ = 0;
  rr_unblocked_ = 0;
  rr_open_ = 0;
  rr_unseen_ = 0;
  open_list_.ok = false;  // the basis at hand gets its own
  const int refused = refused_bound_mode();
  if (!ratio_range_enabled() || !has_factor_ || lu_.dim() != m_) return;
  const double dtol = opt.tol.dual_feas, ptol = opt.tol.primal_feas;
  // The structurals: nonbasic, a reduced cost whose wrong sign is certain (beyond the strict test's 1e-13 relative,
  // and what the repair's clean-up would price: a millionth of the dual tolerance), the side it points to infinite.
  // MILP_LP_RATIO_RANGE=2 (T-0568): the logicals after them, by the same tests (their cost is 0).
  cands_.clear();
  const Index nn = ratio_range_logicals() ? n_ + m_ : n_;
  // MILP_LP_OPEN_LIST: what the loops below visit; =2: all variables as well, compared.
  const Visit vars = visit_open(0, nn);
  const bool compare = open_list_mode() >= 2;
  const auto same_candidates = [](const std::vector<Candidate>& a, const std::vector<Candidate>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Candidate& p, const Candidate& q) {
      return p.j == q.j && same_bits(p.ratio, q.ratio) && same_bits(p.abs_alpha, q.abs_alpha);
    });
  };
  long long lcands = 0;  // =2: the logicals among the candidates
  const double g = 0.1 * kRangeTol * std::max(1.0, std::abs(objective() + obj_offset_));
  // MILP_LP_DUAL_FLOOR_REL: the columns under the old floor whose step no row proves too short for the pricing (the rows
  // read: one pass over the matrix), or all of them with degen; the noise is measured only if there is one.
  const bool floor_rel = dual_floor_enabled();
  long long low_scanned = 0;
  std::vector<Candidate> low;  // its abs_alpha: the old floor
  const auto collect = [&](const Visit& to_visit, std::vector<Candidate>& certain, std::vector<Candidate>& under,
                           long long& logicals, long long& rows_read) {
    for (Index v = 0; v < to_visit.count; ++v) {
      const Index j = to_visit[v];
      const VarStatus vs = status_[j];
      const double dj = d_[j];
      if (vs == VarStatus::Basic || dj == 0.0) continue;
      const bool up = dj < 0.0;
      if ((vs == VarStatus::AtLower && !up) || (vs == VarStatus::AtUpper && up)) continue;
      if (up ? is_finite(ub_[j]) : is_finite(lb_[j])) continue;
      const double w = std::abs(dj);
      if (w > 1e-6 * dtol * dftol_[j] && w > 1e-13 * (1.0 + std::abs(cost_[j]))) {
        certain.push_back({j, 0.0, w});
        if (j >= n_) ++logicals;
      } else if (floor_rel) [[unlikely]] {
        // With MILP_LP_RATIO_DEGEN a step too short gets the nominal one below, so none is left out here and no row is read
        // (T-0751); the loop over cands_ reads them, with its own cap of one pass.
        if (degen == 0 && refused == 0 && rows_read <= static_cast<long long>(A_.nnz()) &&
            ratio_step_below(j, up, g / w, ptol, &rows_read))
          continue;
        if (j < n_ ? implied_range_enabled() && is_finite(implied_side(j, up))
                   : logical_range_enabled() && is_finite(logical_side(j - n_, up)))
          continue;
        under.push_back({j, 0.0, std::max(1e-6 * dtol * dftol_[j], 1e-13 * (1.0 + std::abs(cost_[j])))});
      }
    }
  };
  collect(vars, cands_, low, lcands, low_scanned);
  if (compare) [[unlikely]] {
    std::vector<Candidate> all, all_low;
    long long all_lcands = 0, all_scanned = 0;
    const bool quiet = std::exchange(free_quiet_, true);  // implied_side counts once
    collect({nullptr, 0, nn}, all, all_low, all_lcands, all_scanned);
    free_quiet_ = quiet;
    if (!same_candidates(all, cands_) || all_lcands != lcands)
      open_list_differs("measure_ratio_ranges", "the candidates", static_cast<long long>(all.size()));
    if (!same_candidates(all_low, low) || all_scanned != low_scanned)
      open_list_differs("measure_ratio_ranges", "the columns under the old floor", static_cast<long long>(all_low.size()));
  }
  int measured = -1;  // measure_noise's answer, once asked
  const auto noise_known = [&] {
    if (measured < 0) measured = measure_noise();
    return measured == 1;
  };
  if (!low.empty() && noise_known()) {
    long long steps = 0;
    for (const Candidate& c : low) {
      const double w = std::abs(d_[c.j]);
      if (!(w > dual_floor(c.j, d_[c.j], c.abs_alpha))) continue;
      cands_.push_back({c.j, 0.0, w});
      ++steps;
      if (c.j >= n_) ++lcands;
    }
    g_floor_steps.fetch_add(steps, std::memory_order_relaxed);
    if (steps > 0) add_work(low_scanned + 2LL * A_.nnz() + n_ + m_);
  }
  const auto by_size = [](const Candidate& a, const Candidate& b) {
    return a.abs_alpha > b.abs_alpha || (a.abs_alpha == b.abs_alpha && a.j < b.j);
  };
  // MILP_LP_REFUSED_BOUND=3 (T-0852): the columns that only the duals y + dy move to an infinite side, after the others, with
  // that reduced cost as their ratio (0 in the others). A column whose range is finite by a row counts here already: its
  // charge is the computed reduced cost times the range, so nothing where that reads 0.
  std::vector<Candidate> unseen;
  if (refused >= 3) [[unlikely]] {
    // Whether the refined duals could move j that way, by more than g if its range is finite: dy changes no reduced cost by
    // more than the dual tolerance. side: where j's range ends by its rows.
    const auto movable = [&](Index j, bool up, double w, double* side) {
      const VarStatus vs = status_[j];
      if ((vs == VarStatus::AtLower && !up) || (vs == VarStatus::AtUpper && up)) return false;
      const double tol = dtol * dftol_[j];
      if ((up ? d_[j] > tol : d_[j] < -tol) || (up ? is_finite(ub_[j]) : is_finite(lb_[j]))) return false;
      *side = kInf;
      if (j < n_ ? implied_range_enabled() : logical_range_enabled())
        *side = j < n_ ? implied_side(j, up) : logical_side(j - n_, up);
      return !is_finite(*side) || std::min(w, tol) * std::abs(*side - x_[j]) > g;
    };
    const auto find_unseen = [&](const Visit& to_visit, std::vector<Candidate>& into) {
      std::vector<char> seen(to_visit.count, 0);  // by place in to_visit
      for (const Candidate& c : cands_) seen[to_visit.place(c.j)] = 1;
      // The noise is measured only if there is such a column (two btrans and two passes over the rows).
      double side = kInf;
      bool found_one = false;
      for (Index v = 0; v < to_visit.count && !found_one; ++v) {
        const Index j = to_visit[v];
        found_one =
            status_[j] != VarStatus::Basic && !seen[v] && (movable(j, true, kInf, &side) || movable(j, false, kInf, &side));
      }
      for (Index v = 0; found_one && noise_known() && v < to_visit.count; ++v) {
        const Index j = to_visit[v];
        const double r = noise_r_[j], w = std::abs(r);
        if (status_[j] == VarStatus::Basic || seen[v] || !(w > noise_e_[j])) continue;
        if (w * kFarStep * (j < n_ ? 1.0 : std::max(1.0, rscale_[j - n_])) <= g) continue;
        const bool up = r < 0.0;
        if (!movable(j, up, w, &side)) continue;
        if (is_finite(side) && (up ? d_[j] <= 0.5 * r : d_[j] >= 0.5 * r)) continue;
        into.push_back({j, r, w});
      }
      return found_one;
    };
    const bool any = find_unseen(vars, unseen);
    if (compare) [[unlikely]] {
      std::vector<Candidate> all;
      const int asked = measured;
      const bool quiet = std::exchange(free_quiet_, true);
      const bool same = find_unseen({nullptr, 0, nn}, all) == any && same_candidates(all, unseen) && measured == asked;
      free_quiet_ = quiet;
      if (!same) open_list_differs("measure_ratio_ranges", "the unseen columns", static_cast<long long>(all.size()));
    }
    if (!unseen.empty()) add_work(2LL * A_.nnz() + n_ + m_);
  }
  if (cands_.empty() && unseen.empty()) return;
  std::sort(cands_.begin(), cands_.end(), by_size);
  if (!unseen.empty()) [[unlikely]] {
    std::sort(unseen.begin(), unseen.end(), by_size);
    cands_.insert(cands_.end(), unseen.begin(), unseen.end());
  }
  if (lptrace::on()) [[unlikely]]
    lptrace::line("mark rg");
  std::optional<lptrace::Mute> mute(std::in_place);  // the ftrans are not the solve's
  const long long F = static_cast<long long>(lu_.factor_nnz()) + lu_.eta_nnz();
  const long long per = F / std::max<Index>(1, m_) + 1;
  struct Found {
    Index j;
    double step, real;  // signed; the measured length
  };
  std::vector<Found> found;
  Index solves = 0;
  long long skipped = 0, scanned = 0;
  long long lskipped = 0, lsolves = 0, lsteps = 0;  // =2: the logicals skipped, measured, and those with a step
  bool capped = false;
  const bool step_scale = step_ftran_scale_enabled();
  long long step_cols = 0, step_found = 0, step_changed = 0;
  // MILP_LP_RATIO_DEGEN (degen, its level): column j, w = |d_j|, has the step `step` here (0 also where a row proves it
  // short): its step, or the nominal one.
  const auto add_step = [&](Index j, bool up, double step, double w, bool may_nominal) {
    double s = step;
    if (may_nominal && kDegenStep * g / w > step) [[unlikely]]
      s = kDegenStep * g / w, ++rr_nominal_, ++rr_open_;
    if (!(s > 0.0)) {
      ++rr_open_;
      return;
    }
    found.push_back({j, up ? s : -s, step});
    if (j >= n_) ++lsteps;
  };
  // MILP_LP_REFUSED_BOUND=3, a column that only y + dy shows, w its reduced cost there: nothing prices or charges it, since
  // d_j does not say so, and no step is recorded. It is open where add_step would call it so, and where its step is worth
  // more than g.
  const auto add_unseen = [&](double step, double w) {
    if (degen < 2 && step > 0.0 && w * step <= g) return;
    ++rr_open_, ++rr_unseen_;
  };
  for (const Candidate& c : cands_) {
    const Index j = c.j;
    const bool only_refined = c.ratio != 0.0;
    const bool up = (only_refined ? c.ratio : d_[j]) < 0.0;
    if (scanned > static_cast<long long>(A_.nnz())) {  // the rows read for the skips: one pass over the matrix
      capped = true;
      break;
    }
    // Skipped without an ftran: a step that a row proves too short for the clean-up's pricing (g, range_repair).
    const bool below = ratio_step_below(j, up, g / c.abs_alpha, ptol, &scanned);
    if (below) {
      ++skipped;
      if (j >= n_) ++lskipped;
      if (degen == 0 && refused == 0) continue;  // MILP_LP_RATIO_DEGEN: the nominal step, below
    }
    // move_range's own measure: a structural's implied side, a logical's row's (MILP_LP_LOGICAL_RANGE).
    const bool ranged = j < n_ ? implied_range_enabled() && is_finite(implied_side(j, up))
                               : logical_range_enabled() && is_finite(logical_side(j - n_, up));
    if (ranged && !only_refined) continue;
    if (below && !only_refined) [[unlikely]] {
      add_step(j, up, 0.0, c.abs_alpha, degen > 0);
      continue;
    }
    if (solves == kRatioCols) {
      capped = true;
      break;
    }
    ++solves;
    if (j >= n_) ++lsolves;
    column(j, alpha_);
    lu_.ftran(alpha_, dens_col_, false);  // not an entering column's: no spike kept, the running density left as it is
    add_work(std::min(F, kWorkSolve * per * alpha_.count) + alpha_.count);
    if (only_refined) [[unlikely]] {
      // Its reduced cost is c_j - c_B B^-1 a_j: an error of e_b in the reduced cost of a basic column b (the rounding of the
      // data in its terms, noise_e_) is one of |(B^-1 a_j)_b| e_b here. Under their sum the sign says nothing: costs or rows
      // that cancel in decimals and not in doubles (0.3 against 3 times 0.1).
      double e = noise_e_[j];
      for (Index k = 0; k < alpha_.count; ++k) e += std::abs(alpha_.dense[alpha_.nz[k]]) * noise_e_[basic_[alpha_.nz[k]]];
      if (!(c.abs_alpha > e)) continue;
      if (below || ranged) {
        add_unseen(0.0, c.abs_alpha);
        continue;
      }
    }
    // The textbook ratio test on the true bounds: the first basic variable to reach one. An entry at or below the
    // primal loop's floor blocks with the primal tolerance as slack (as MILP_REPAIR_TINY_BLOCK's test), so that the
    // noise of a computed zero on a variable at its bound does not hide the step. grow: alpha_ is the column's times
    // that; the floor is for the entry without it. (A floor relative to the column would give a tiny entry of a variable
    // at its bound a step of 0, which is not recorded, and the loss would go unseen; this one errs to a longer step, so
    // to a lower safe bound.)
    const auto first_block = [&](double grow) {
      double step = kInf;
      for (Index k = 0; k < alpha_.count; ++k) {
        const Index p = alpha_.nz[k], b = basic_[p];
        const double a = (up ? alpha_.dense[p] : -alpha_.dense[p]) / grow;
        double room;
        if (a > 0.0 && is_finite(lb_[b])) room = x_[b] - lb_[b];
        else if (a < 0.0 && is_finite(ub_[b])) room = ub_[b] - x_[b];
        else continue;
        if (std::abs(a) <= 1e-9) room += ptol * ftol_[b];
        step = std::min(step, std::max(room, 0.0) / std::abs(a));
      }
      return step;
    };
    double step = first_block(1.0);
    if (step_scale) [[unlikely]] {
      // MILP_LP_STEP_FTRAN_SCALE: once more with the column at a largest entry of 1 to 2 (a power of two, so without
      // rounding), where the ftran's absolute 1e-14 drops nothing that counts. The same step, and nothing is changed.
      column(j, alpha_);
      double largest = 0.0;
      for (Index k = 0; k < alpha_.count; ++k) largest = std::max(largest, std::abs(alpha_.dense[alpha_.nz[k]]));
      if (largest > 0.0 && largest < 1.0) {
        const double grow = std::ldexp(1.0, std::min(1000, -std::ilogb(largest)));
        for (Index k = 0; k < alpha_.count; ++k) alpha_.dense[alpha_.nz[k]] *= grow;
        lu_.ftran(alpha_, dens_col_, false);
        ++step_cols;
        if (const double s = first_block(grow); s != step) {
          add_work(std::min(F, kWorkSolve * per * alpha_.count) + alpha_.count);
          ++(std::isfinite(step) ? step_changed : step_found);
          step = s;
        }
      }
    }
    if (only_refined) [[unlikely]] {
      add_unseen(step, c.abs_alpha);
    } else if (std::isfinite(step)) {
      add_step(j, up, step, c.abs_alpha, degen >= 2 || (degen == 1 && step == 0.0));
    } else {
      ++rr_open_;
      if (degen > 0) ++rr_unblocked_;  // no step and no measure: range_repair's test
    }
  }
  add_work(scanned);
  g_ratio_solves.fetch_add(1, std::memory_order_relaxed);
  g_ratio_skipped.fetch_add(skipped, std::memory_order_relaxed);
  g_ratio_cols.fetch_add(solves, std::memory_order_relaxed);
  g_ratio_capped.fetch_add(capped, std::memory_order_relaxed);
  if (step_cols > 0) [[unlikely]] {
    g_step_cols.fetch_add(step_cols, std::memory_order_relaxed);
    g_step_found.fetch_add(step_found, std::memory_order_relaxed);
    g_step_changed.fetch_add(step_changed, std::memory_order_relaxed);
    mute.reset();
    if (step_found + step_changed > 0 && lptrace::on()) lptrace::line("mark ss");
  }
  if (lcands > 0) {
    g_ratio_logical_checks.fetch_add(1, std::memory_order_relaxed);
    g_ratio_logical_cands.fetch_add(lcands, std::memory_order_relaxed);
    g_ratio_logical_skipped.fetch_add(lskipped, std::memory_order_relaxed);
    g_ratio_logical_cols.fetch_add(lsolves, std::memory_order_relaxed);
    g_ratio_logical_steps.fetch_add(lsteps, std::memory_order_relaxed);
    rr_logical_steps_ += lsteps;
  }
  std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.j < b.j; });  // each j once
  for (const Found& f : found) rr_col_.push_back(f.j), rr_step_.push_back(f.step);
  if (rr_nominal_ > 0) [[unlikely]] {
    for (const Found& f : found) rr_real_.push_back(f.real);
    g_degen_cols.fetch_add(rr_nominal_, std::memory_order_relaxed);
  }
}

bool DualSimplex::ratio_step_below(Index j, bool up, double need, double ptol, long long* scanned) const {
  // Moving x_j by s with the other nonbasic variables where they are, the basic variables of a row (and its logical,
  // of entry 1 in a x + x_{n+i} = 0) must make up for its |a_ij| s of activity: their rooms to their bounds in that
  // direction, with the primal tolerance as slack, limit s.
  auto short_row = [&](Index i, double a) {
    const double most = std::abs(a) * need;
    double room = 0.0;  // more than most: the row proves nothing
    auto add = [&](Index b, double v) {
      const bool rises = (v > 0.0) != (a > 0.0);
      const double bnd = rises ? ub_[b] : lb_[b];
      room += is_finite(bnd) ? std::abs(v) * (std::max(rises ? bnd - x_[b] : x_[b] - bnd, 0.0) + ptol * ftol_[b]) : kInf;
    };
    if (status_[n_ + i] == VarStatus::Basic) add(n_ + i, 1.0);
    for (Index e = At_.begin(i); e < At_.end(i) && room <= most; ++e) {
      ++*scanned;
      const Index b = At_.index[e];
      if (status_[b] == VarStatus::Basic && At_.value[e] != 0.0) add(b, At_.value[e]);
    }
    return room <= most;
  };
  // MILP_LP_RATIO_RANGE=2: a logical's column is its row's entry 1 (the logical itself nonbasic, so not added).
  if (j >= n_) return short_row(j - n_, up ? 1.0 : -1.0);
  for (Index p = A_.begin(j); p < A_.end(j); ++p) {
    const double a = up ? A_.value[p] : -A_.value[p];
    if (a == 0.0) continue;
    if (short_row(A_.index[p], a)) return true;
  }
  return false;
}

double DualSimplex::ratio_step(Index j, bool up) const {
  const auto it = std::lower_bound(rr_col_.begin(), rr_col_.end(), j);
  if (it == rr_col_.end() || *it != j) return 0.0;
  const double s = rr_step_[static_cast<size_t>(it - rr_col_.begin())];
  return (s > 0.0) == up ? std::abs(s) : 0.0;
}

double DualSimplex::measured_step(Index j) const {
  const auto it = std::lower_bound(rr_col_.begin(), rr_col_.end(), j);
  if (it == rr_col_.end() || *it != j) return 0.0;
  const size_t k = static_cast<size_t>(it - rr_col_.begin());
  return rr_real_.empty() ? std::abs(rr_step_[k]) : rr_real_[k];
}

bool DualSimplex::repair_tiny_block_enabled() {
  static const bool env = lp_knob("MILP_REPAIR_TINY_BLOCK", 1.0) != 0.0;  // on by default since T-0381 (T-0380)
  const int o = g_tiny_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_repair_tiny_block(int mode) { g_tiny_override.store(mode, std::memory_order_relaxed); }

double DualSimplex::logical_side(Index i, bool up) const {
  // As lagr_side's logical branch: s_i = -(row i's activity), so s_i <= -(least activity) (up) or >= -(largest
  // activity), over the true column bounds (scaled rows). The sum of k products within (k + 2) eps of its magnitudes
  // plus their underflow; the negation is exact; the result widened by its own rounding.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  double s = 0.0, a = 0.0;
  Index k = 0;
  for (Index e = At_.begin(i); e < At_.end(i); ++e) {
    const Index c = At_.index[e];
    const double v = At_.value[e];
    if (v == 0.0) continue;
    // up: the least activity takes the lower bound for v > 0, the upper for v < 0; else the largest.
    const double bnd = (v > 0.0) == up ? lb_[c] : ub_[c];
    if (!is_finite(bnd)) return up ? kInf : -kInf;
    const double t = v * bnd;
    s += t;
    a += std::abs(t);
    ++k;
  }
  const double kk = static_cast<double>(k);
  const double err = ((kk + 2.0) * eps * a + kk * tiny) * (1.0 + eps);
  double bound = up ? -s + err : -s - err;
  bound += (up ? 1.0 : -1.0) * (eps * std::abs(bound) + tiny);
  return std::isfinite(bound) ? bound : (up ? kInf : -kInf);
}

bool DualSimplex::implied_prop_enabled() {
  static const bool env = lp_knob("MILP_LP_IMPLIED_PROP", 0.0) != 0.0;  // off by default (T-0166)
  const int o = g_prop_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void DualSimplex::set_implied_prop(int mode) { g_prop_override.store(mode, std::memory_order_relaxed); }

double DualSimplex::implied_side(Index j, bool up) const {
  const double b = row_side(j, up);
  if (is_finite(b) || !implied_prop_enabled()) {
    if (is_finite(b)) count_free_side();
    return b;
  }
  const double p = prop_side(j, up);
  if (is_finite(p) && !free_quiet_) g_prop_bounds.fetch_add(1, std::memory_order_relaxed);
  if (is_finite(p)) count_free_side();
  return p;
}

void DualSimplex::count_free_side() const {
  if (free_side_taken_ || free_quiet_ || !(side_widen() > 0.0)) return;
  free_side_taken_ = true;
  g_free_tol_sides.fetch_add(1, std::memory_order_relaxed);
}

double DualSimplex::prop_side(Index j, bool up) const {
  // MILP_FARKAS_FREE_TOL: built again where the widening of the rows' sides differs from the one it was built with.
  if (!prop_ok_ || prop_widen_ != side_widen()) build_prop();
  return up ? prop_ub_[j] : prop_lb_[j];
}

void DualSimplex::build_prop() const {
  prop_ok_ = true;
  prop_widen_ = side_widen();  // MILP_FARKAS_FREE_TOL (0 without it)
  prop_lb_.assign(lb_.begin(), lb_.begin() + n_);
  prop_ub_.assign(ub_.begin(), ub_.begin() + n_);
  const int rounds = prop_rounds(prop_lb_, prop_ub_, nullptr, nullptr, 0, kInf, prop_widen_);
  if (free_quiet_) [[unlikely]]
    return;  // free_old_margin's evaluations move no counter
  g_prop_builds.fetch_add(1, std::memory_order_relaxed);
  g_prop_rounds.fetch_add(rounds, std::memory_order_relaxed);
}

int DualSimplex::prop_rounds(std::vector<double>& L, std::vector<double>& U, const Index* oi, const double* ov,
                             Index on, double ohi, double widen) const {
  // Scaled rows and their logicals' scaled bounds, as in implied_side and lagr_side. Rounding: eps = 2u.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  int rounds = 0;
  bool changed = false;
  // A tighter bound t on a side whose bound is b: kept if tighter; a change (another round) if b was infinite or
  // t passes b by more than kPropGain of max(1, |b|).
  auto tighten = [&](double& b, double t, bool upper) {
    if (!std::isfinite(t)) return;
    if (upper ? !(t < b) : !(t > b)) return;
    if (!is_finite(b) || std::abs(t - b) > kPropGain * std::max(1.0, std::abs(b))) changed = true;
    b = t;
  };
  // A row with the entries val[e] in the columns idx[e], e < len, whose activity lies in [rlo, rhi].
  auto row = [&](const Index* idx, const double* val, Index len, double rlo, double rhi) {
    const bool flo = is_finite(rlo), fhi = is_finite(rhi);
    if (!flo && !fhi) return;
    // The least (lo) and largest (hi) activity over the current bounds: the finite terms' sum, their magnitudes,
    // the count of infinite terms and the column of the last one; k nonzero entries.
    double lo = 0.0, hi = 0.0, alo = 0.0, ahi = 0.0;
    int nlo = 0, nhi = 0, k = 0;
    Index jlo = -1, jhi = -1;
    for (Index e = 0; e < len; ++e) {
      const Index c = idx[e];
      const double v = val[e];
      if (v == 0.0) continue;
      ++k;
      const double bl = v > 0.0 ? L[c] : U[c], bh = v > 0.0 ? U[c] : L[c];
      if (is_finite(bl)) {
        const double t = v * bl;
        lo += t;
        alo += std::abs(t);
      } else {
        ++nlo, jlo = c;
      }
      if (is_finite(bh)) {
        const double t = v * bh;
        hi += t;
        ahi += std::abs(t);
      } else {
        ++nhi, jhi = c;
      }
    }
    // From the upper side: v x_c <= rhi - (the others' least activity); from the lower: v x_c >= rlo - (their
    // largest). Usable when every other term is finite.
    const bool use_hi = fhi && nlo <= 1, use_lo = flo && nhi <= 1;
    if (!use_hi && !use_lo) return;
    // k products and their sum, c's term and its subtraction, the subtraction from the side: within (k + 3) eps of
    // the side's and the terms' magnitudes (c's included), plus the products' underflow (as lagr_side).
    const double kk = static_cast<double>(k);
    const double err_hi = ((kk + 3.0) * eps * (std::abs(rhi) + alo) + (kk + 1.0) * tiny) * (1.0 + eps);
    const double err_lo = ((kk + 3.0) * eps * (std::abs(rlo) + ahi) + (kk + 1.0) * tiny) * (1.0 + eps);
    for (Index e = 0; e < len; ++e) {
      const Index c = idx[e];
      const double v = val[e];
      if (v == 0.0) continue;
      // c's own terms in the activities, read before c's bounds change below (the sums hold these).
      const double bl = v > 0.0 ? L[c] : U[c], bh = v > 0.0 ? U[c] : L[c];
      if (use_hi && (nlo == 0 || jlo == c)) {
        // c's own term in the least activity: finite when nlo == 0 (then taken out), else the one infinite term.
        const double others = nlo == 0 ? lo - v * bl : lo;
        if (nlo == 0 || !is_finite(bl)) {
          double t = ((rhi - others) + err_hi) / v;  // v x_c <= num: x_c <= num / v (v > 0) or >= (v < 0)
          if (v > 0.0) {
            t += 2.0 * eps * std::abs(t) + tiny;
            tighten(U[c], t, true);
          } else {
            t -= 2.0 * eps * std::abs(t) + tiny;
            tighten(L[c], t, false);
          }
        }
      }
      if (use_lo && (nhi == 0 || jhi == c)) {
        const double others = nhi == 0 ? hi - v * bh : hi;
        if (nhi == 0 || !is_finite(bh)) {
          double t = ((rlo - others) - err_lo) / v;  // v x_c >= num: x_c >= num / v (v > 0) or <= (v < 0)
          if (v > 0.0) {
            t -= 2.0 * eps * std::abs(t) + tiny;
            tighten(L[c], t, false);
          } else {
            t += 2.0 * eps * std::abs(t) + tiny;
            tighten(U[c], t, true);
          }
        }
      }
    }
  };
  for (int round = 0; round < kPropRounds; ++round) {
    ++rounds;
    changed = false;
    for (Index i = 0; i < m_; ++i) {
      // The row's activity lies in [rlo, rhi] = [-ub_[n+i], -lb_[n+i]] (MILP_CUT_ROWTOL=128: side_lo, side_hi);
      // MILP_FARKAS_FREE_TOL: widened by the row's tolerance (an infinite side stays infinite).
      const Index b = At_.begin(i);
      double rlo = side_lo(i), rhi = side_hi(i);
      if (widen > 0.0) rlo -= widen * ftol_[n_ + i], rhi += widen * ftol_[n_ + i];
      row(At_.index.data() + b, At_.value.data() + b, At_.end(i) - b, rlo, rhi);
    }
    if (on > 0) row(oi, ov, on, -kInf, ohi);
    if (!changed) break;
  }
  return rounds;
}

double DualSimplex::side_hi(Index i) const {
  // As widen_carried_rows would move it: d_c rscale_i exact (a power of two) unless it overflows (the side goes).
  const double s = -lb_[n_ + i];
  const double d = lazy_carry(i);
  return d > 0.0 && is_finite(s) ? std::nextafter(s + d * rscale_[i], kInf) : s;
}

double DualSimplex::side_lo(Index i) const {
  const double s = -ub_[n_ + i];
  const double d = lazy_carry(i);
  return d > 0.0 && is_finite(s) ? std::nextafter(s - d * rscale_[i], -kInf) : s;
}

double DualSimplex::row_side(Index j, bool up) const {
  // Scaled rows (powers of two: the bound on x_j is the unscaled one). Rounding as in lagrangian_safe: eps = 2u.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  // MILP_FARKAS_FREE_TOL: the sides widened by the rows' primal tolerance (scaled: the logical's ptol ftol_), so the
  // bound holds for every point within the tolerance; 0: the exact sides, as before.
  const double widen = side_widen();
  double best = up ? kInf : -kInf;
  for (Index p = A_.begin(j); p < A_.end(j); ++p) {
    const Index i = A_.index[p];
    const double a = A_.value[p];
    if (a == 0.0) continue;
    // a x_j + sum_k v_k x_k lies in [-ub_[n+i], -lb_[n+i]]. hi: a x_j <= upper side - min_k (the others' least
    // activity), the bound up for a > 0 and down for a < 0; else a x_j >= lower side - (their largest).
    const bool hi = (a > 0.0) == up;
    double side = hi ? side_hi(i) : side_lo(i);
    if (!is_finite(side)) continue;
    // Rounded to nearest, the widened side is never inside the exact one (its own rounding, half an ulp of the side,
    // is far below the tolerance).
    if (widen > 0.0) side = hi ? side + widen * ftol_[n_ + i] : side - widen * ftol_[n_ + i];
    double s = 0.0, S = std::abs(side);
    Index k = 0;
    bool finite = true;
    for (Index e = At_.begin(i); e < At_.end(i); ++e) {
      const Index c = At_.index[e];
      if (c == j) continue;
      const double v = At_.value[e];
      if (v == 0.0) continue;
      const double bnd = (v > 0.0) == hi ? lb_[c] : ub_[c];  // the least (hi) or largest activity's bound
      if (!is_finite(bnd)) {
        finite = false;
        break;
      }
      const double t = v * bnd;
      s += t;
      S += std::abs(t);
      ++k;
    }
    if (!finite) continue;
    // side - s within (k + 2) eps S of its true value (k products and sums, the subtraction; S >= |side - s|), plus
    // the products' underflow; then a x_j <= num (hi) or >= num, and the quotient widened by its two roundings.
    const double err = ((static_cast<double>(k) + 2.0) * eps * S + static_cast<double>(k) * tiny) * (1.0 + eps);
    const double num = hi ? (side - s) + err : (side - s) - err;
    double bound = num / a;
    bound += (up ? 1.0 : -1.0) * (2.0 * eps * std::abs(bound) + tiny);
    if (!std::isfinite(bound)) continue;
    best = up ? std::min(best, bound) : std::max(best, bound);
  }
  return best;
}

bool DualSimplex::implied_entering(Index q, double dir) const {
  if (q < 0 || q >= n_) return false;
  const bool up = dir > 0.0;
  if (up ? is_finite(ub_[q]) : is_finite(lb_[q])) return false;
  return is_finite(implied_side(q, up));
}

bool DualSimplex::lagr_range_enabled() { return lagr_range_mode() != 0; }

int DualSimplex::lagr_range_mode() {
  // 1 by default (T-0180); 0: the old shortcut; 2 (T-0186): also cut_side's bounds. Any other nonzero value: 1.
  static const int env = [] {
    const double v = lp_knob("MILP_LP_LAGR_RANGE", 1.0);
    return v == 0.0 ? 0 : v == 2.0 ? 2 : 1;
  }();
  const int o = g_lagr_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

double DualSimplex::cut_side(Index j, bool up, double cutoff) {
  if (!cp_ok_ || cp_cutoff_ != cutoff) build_cut_prop(cutoff);
  return up ? cp_ub_[j] : cp_lb_[j];
}

void DualSimplex::build_cut_prop(double cutoff) {
  // Scaled rows, columns and costs (c^T x is the unscaled objective without its offset, as the cutoff test's).
  // Rounding: eps = 2u.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  cp_ok_ = true;
  cp_cutoff_ = cutoff;
  cp_lb_.assign(lb_.begin(), lb_.end());
  cp_ub_.assign(ub_.begin(), ub_.end());
  cp_oi_.clear();
  cp_ov_.clear();
  if (is_finite(cutoff))
    for (Index j = 0; j < n_; ++j)
      if (cost_[j] != 0.0) cp_oi_.push_back(j), cp_ov_.push_back(cost_[j]);
  const int rounds =
      prop_rounds(cp_lb_, cp_ub_, cp_oi_.data(), cp_ov_.data(), static_cast<Index>(cp_oi_.size()), cutoff);
  // The logicals: s_i = -(row i's activity) lies within [-(its largest), -(its least activity)] over the box, each
  // sum of k products within (k + 2) eps of its magnitudes plus their underflow (as lagr_side's); kept if tighter.
  for (Index i = 0; i < m_; ++i) {
    double lo = 0.0, hi = 0.0, alo = 0.0, ahi = 0.0;
    int nlo = 0, nhi = 0, k = 0;
    for (Index e = At_.begin(i); e < At_.end(i); ++e) {
      const Index c = At_.index[e];
      const double v = At_.value[e];
      if (v == 0.0) continue;
      ++k;
      const double bl = v > 0.0 ? cp_lb_[c] : cp_ub_[c], bh = v > 0.0 ? cp_ub_[c] : cp_lb_[c];
      if (is_finite(bl)) {
        const double t = v * bl;
        lo += t;
        alo += std::abs(t);
      } else {
        ++nlo;
      }
      if (is_finite(bh)) {
        const double t = v * bh;
        hi += t;
        ahi += std::abs(t);
      } else {
        ++nhi;
      }
    }
    const double kk = static_cast<double>(k);
    if (nlo == 0) {
      double b = -lo + ((kk + 2.0) * eps * alo + kk * tiny) * (1.0 + eps);
      b += eps * std::abs(b) + tiny;
      if (std::isfinite(b) && b < cp_ub_[n_ + i]) cp_ub_[n_ + i] = b;
    }
    if (nhi == 0) {
      double b = -hi - ((kk + 2.0) * eps * ahi + kk * tiny) * (1.0 + eps);
      b -= eps * std::abs(b) + tiny;
      if (std::isfinite(b) && b > cp_lb_[n_ + i]) cp_lb_[n_ + i] = b;
    }
  }
  g_lagr_cut_builds.fetch_add(1, std::memory_order_relaxed);
  g_lagr_cut_rounds.fetch_add(rounds, std::memory_order_relaxed);
}

void DualSimplex::set_lagr_range(int mode) { g_lagr_override.store(mode, std::memory_order_relaxed); }

double DualSimplex::lagr_side(Index j, bool up) {
  // Scaled rows and their logicals' scaled bounds, as in implied_side. Rounding: eps = 2u.
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  if (!lr_built_) {
    // Per row: the least (lo) and largest (hi) activity over the column bounds, the sum of the finite terms, their
    // count of infinite ones and the sum of the finite terms' magnitudes; the number of nonzero entries.
    lr_built_ = true;
    lr_lo_.assign(m_, 0.0);
    lr_hi_.assign(m_, 0.0);
    lr_alo_.assign(m_, 0.0);
    lr_ahi_.assign(m_, 0.0);
    lr_nlo_.assign(m_, 0);
    lr_nhi_.assign(m_, 0);
    lr_k_.assign(m_, 0);
    for (Index i = 0; i < m_; ++i) {
      double lo = 0.0, hi = 0.0, alo = 0.0, ahi = 0.0;
      int nlo = 0, nhi = 0, k = 0;
      for (Index e = At_.begin(i); e < At_.end(i); ++e) {
        const Index c = At_.index[e];
        const double v = At_.value[e];
        if (v == 0.0) continue;
        ++k;
        const double bl = v > 0.0 ? lb_[c] : ub_[c], bh = v > 0.0 ? ub_[c] : lb_[c];
        if (is_finite(bl)) {
          const double t = v * bl;
          lo += t;
          alo += std::abs(t);
        } else {
          ++nlo;
        }
        if (is_finite(bh)) {
          const double t = v * bh;
          hi += t;
          ahi += std::abs(t);
        } else {
          ++nhi;
        }
      }
      lr_lo_[i] = lo, lr_hi_[i] = hi, lr_alo_[i] = alo, lr_ahi_[i] = ahi;
      lr_nlo_[i] = nlo, lr_nhi_[i] = nhi, lr_k_[i] = k;
    }
  }
  if (j >= n_) {
    // A logical: s_i = -(row i's activity), so s_i <= -(least activity) (up) or >= -(largest activity). The sum of
    // k products within (k + 2) eps of its magnitudes plus their underflow; the negation is exact.
    const Index i = j - n_;
    if ((up ? lr_nlo_[i] : lr_nhi_[i]) != 0) return up ? kInf : -kInf;
    const double k = static_cast<double>(lr_k_[i]);
    const double err = ((k + 2.0) * eps * (up ? lr_alo_[i] : lr_ahi_[i]) + k * tiny) * (1.0 + eps);
    double bound = up ? -lr_lo_[i] + err : -lr_hi_[i] - err;
    bound += (up ? 1.0 : -1.0) * (eps * std::abs(bound) + tiny);
    return std::isfinite(bound) ? bound : (up ? kInf : -kInf);
  }
  double best = up ? kInf : -kInf;
  for (Index p = A_.begin(j); p < A_.end(j); ++p) {
    const Index i = A_.index[p];
    const double a = A_.value[p];
    if (a == 0.0) continue;
    // As implied_side: a x_j <= upper side - the others' least activity (hi: the bound up for a > 0, down for
    // a < 0), else a x_j >= lower side - their largest. The others' activity: the row's finite sum without j's own
    // term, or the finite sum itself when j's term is the one infinite term.
    const bool hi = (a > 0.0) == up;
    const double side = hi ? side_hi(i) : side_lo(i);
    if (!is_finite(side)) continue;
    const double bj = (a > 0.0) == hi ? lb_[j] : ub_[j];  // j's own bound in that activity
    const int ninf = hi ? lr_nlo_[i] : lr_nhi_[i];
    double others;
    if (is_finite(bj)) {
      if (ninf != 0) continue;
      others = (hi ? lr_lo_[i] : lr_hi_[i]) - a * bj;
    } else {
      if (ninf != 1) continue;
      others = hi ? lr_lo_[i] : lr_hi_[i];
    }
    // k products and their sum, j's term and its subtraction, the subtraction from the side: within (k + 3) eps of
    // the side's and the terms' magnitudes (j's included), plus the products' underflow; the quotient widened by its
    // two roundings.
    const double k = static_cast<double>(lr_k_[i]);
    const double err =
        ((k + 3.0) * eps * (std::abs(side) + (hi ? lr_alo_[i] : lr_ahi_[i])) + (k + 1.0) * tiny) * (1.0 + eps);
    const double num = hi ? (side - others) + err : (side - others) - err;
    double bound = num / a;
    bound += (up ? 1.0 : -1.0) * (2.0 * eps * std::abs(bound) + tiny);
    if (!std::isfinite(bound)) continue;
    best = up ? std::min(best, bound) : std::max(best, bound);
  }
  return best;
}

double DualSimplex::move_range(Index j) const {
  const double l = lb_[j], u = ub_[j];
  if (is_finite(l) && is_finite(u)) return u - l;
  if (j < n_ && status_[j] != VarStatus::Basic && implied_range_enabled()) {
    // The side it would move to (AtLower: up, AtUpper: down, free: against d_j) is infinite here.
    const bool up = status_[j] == VarStatus::AtLower || (status_[j] != VarStatus::AtUpper && d_[j] < 0.0);
    if (!(up ? is_finite(u) : is_finite(l))) {
      const double b = implied_side(j, up);
      if (is_finite(b)) return std::max(up ? b - x_[j] : x_[j] - b, 0.0);
    }
  }
  // MILP_LP_RATIO_RANGE: its ratio step, where measured (never of a column with a finite implied side), as far as it
  // is longer than the measure below. A logical's only at =2 (never of one whose row has a finite implied side).
  const double ratio = rr_col_.empty() || (j >= n_ && !rr_logicals()) ? 0.0 : ratio_step(j, d_[j] < 0.0);
  if (j >= n_ && status_[j] != VarStatus::Basic && logical_range_enabled()) {
    // MILP_LP_LOGICAL_RANGE: the same for a logical, up to its row's implied side (scaled, as x_[j]).
    const bool up = status_[j] == VarStatus::AtLower || (status_[j] != VarStatus::AtUpper && d_[j] < 0.0);
    if (!(up ? is_finite(u) : is_finite(l))) {
      const double b = logical_side(j - n_, up);
      if (is_finite(b)) return std::max(up ? b - x_[j] : x_[j] - b, 0.0);
    }
  }
  double r = std::max(1.0, std::abs(x_[j]));
  if (is_finite(l)) r = std::max(r, std::abs(l));
  if (is_finite(u)) r = std::max(r, std::abs(u));
  return std::max(r, ratio);
}

bool DualSimplex::long_range(Index j, double dtol, double tol, double range) const {
  if (range_repair_mode() == 2) return true;  // the wider form: every variable counts
  return dtol * dftol_[j] * range >= kRangeLong * tol;
}

double DualSimplex::range_gain(double dtol, double tol) const {
  const Index vars = n_ + m_;
  const int mode = open_list_mode();
  if (mode == 0) return range_gain_over({nullptr, 0, vars}, dtol, tol);
  // MILP_LP_OPEN_LIST: first the nonbasic variables with a reduced cost of the wrong sign (w > 0 below), without branches.
  thread_local heap::scratch_vector<Index> wrong;  // past the counted heap (core/heap_count.hpp)
  if (static_cast<Index>(wrong.size()) < vars + 1) wrong.resize(vars + 1);
  Index* const out = wrong.data();
  const VarStatus* const st = status_.data();
  const double* const d = d_.data();
  Index k = 0;
  for (Index j = 0; j < vars; ++j) {
    const VarStatus s = st[j];
    out[k] = j;
    const Index down = one_if(s != VarStatus::AtLower) & one_if(d[j] > 0.0);
    const Index up = one_if(s != VarStatus::AtUpper) & one_if(d[j] < 0.0);
    k += (down | up) & one_if(s != VarStatus::Basic);
  }
  const double g = range_gain_over({out, 0, k}, dtol, tol);
  if (mode >= 2) [[unlikely]] {
    const bool quiet = std::exchange(free_quiet_, true);  // implied_side counts once
    const double all = range_gain_over({nullptr, 0, vars}, dtol, tol);
    free_quiet_ = quiet;
    if (!same_bits(all, g)) open_list_differs("range_gain", "the sum", k);
  }
  return g;
}

double DualSimplex::range_gain_over(const Visit& vars, double dtol, double tol) const {
  double g = 0.0;
  for (Index v = 0; v < vars.count; ++v) {
    const Index j = vars[v];
    const VarStatus vs = status_[j];
    if (vs == VarStatus::Basic || lb_[j] == ub_[j]) continue;
    const double dj = d_[j];
    const double w = vs == VarStatus::AtLower ? -dj : vs == VarStatus::AtUpper ? dj : std::abs(dj);
    if (!(w > 0.0)) continue;
    const double range = move_range(j);
    if (long_range(j, dtol, tol, range)) g += w * range;
  }
  return g;
}

bool DualSimplex::has_long_box(double dtol, double tol) const {
  for (Index j = 0; j < n_ + m_; ++j)
    if (lb_[j] != ub_[j] && is_finite(lb_[j]) && is_finite(ub_[j]) && long_range(j, dtol, tol, ub_[j] - lb_[j])) return true;
  return false;
}

bool DualSimplex::open_side(Index j) const {
  if (is_finite(lb_[j]) && is_finite(ub_[j])) return false;
  if (status_[j] == VarStatus::Basic) return true;
  const bool up = status_[j] == VarStatus::AtLower || (status_[j] != VarStatus::AtUpper && d_[j] < 0.0);
  if (up ? is_finite(ub_[j]) : is_finite(lb_[j])) return false;
  return !(j < n_ ? implied_range_enabled() && is_finite(implied_side(j, up))
                  : logical_range_enabled() && is_finite(logical_side(j - n_, up)));
}

double DualSimplex::range_price(Index j, double g, double dtol, bool rel) const {
  const double floor = 1e-6 * dtol * dftol_[j];
  const bool open = degen_fine_ && open_side(j);
  if (open && !rel) return std::max(floor, 1e-13 * (1.0 + std::abs(cost_[j])));
  const double t = open ? 0.0 : g / move_range(j);
  if (!rel || t >= floor) return std::max(t, floor);
  // Not 0, which would price a reduced cost of 0 divided by it; a normal number, far below any reduced cost that counts.
  return std::max({t, dual_floor(j, d_[j], floor), 1e-300});
}

bool DualSimplex::range_candidate(double dtol, double g, bool rel) const {
  // primal_loop's pricing test, infeas > dtol * dftol_[j], with dftol_ as range_repair sets it.
  for (Index j = 0; j < n_ + m_; ++j) {
    const VarStatus vs = status_[j];
    if (vs == VarStatus::Basic || wlb_[j] == wub_[j]) continue;
    double f = dftol_[j];
    if (lb_[j] != ub_[j]) {
      const double t = range_price(j, g, dtol, rel);
      if (t < dtol * dftol_[j]) f = t / dtol;
    }
    const double dj = d_[j];
    const double infeas = vs == VarStatus::AtLower ? -dj : vs == VarStatus::AtUpper ? dj : std::abs(dj);
    if (infeas > 0.0 && infeas > dtol * f) return true;
  }
  return false;
}

uint64_t DualSimplex::range_signature(bool proof) const {
  lptrace::Seq s;
  s.add_index(proof);
  s.add_index(m_);
  s.add_index(n_);
  s.add_index(static_cast<int64_t>(A_.nnz()));
  s.add(objective());
  s.add_ints(status_.data(), status_.size());
  s.add_doubles(lb_.data(), lb_.size());
  s.add_doubles(ub_.data(), ub_.size());
  s.add_doubles(cost_.data(), cost_.size());
  return s.h == 0 ? 1 : s.h;
}

// T-0124. The dual simplex's tolerances are absolute: a reduced cost of -2.9e-8 inside the dual tolerance on a
// column whose range is 3.1e8 is 8.9 of objective (W3's presolved root LP reported -0.70 with -9.606 the
// optimum), and its ratio test drops pivots below 1e-9 that move a row by their range (lz1 of residue model
// 8827's node LP with every integer fixed: 1.9e-10 times 2.9e6, so the row's last 1.3e-7 of infeasibility was
// "proved" by a ray that farkas_bound rejects). Both repairs below price with the reduced cost times the range
// and act only on those two results, and only where a long variable makes the absolute tolerances coarse
// (long_range: its dual tolerance times its range at least kRangeLong times the objective's tolerance, so that
// one variable inside the dual tolerance can move the LP value by more than the gap the search promises). The
// objective above its safe bound by more than the tolerance is not rare by itself: on the 240 set's roots it
// came in 1667 solves of 11 models (s250r10, supportcase42, s100, uccase9, ...; T-0124's count), mostly
// carried by many variables with ratios below 16, where the search already takes the safe bound; there the
// value stays inside the gap, and the wider form that repairs it too (MILP_LP_RANGE_REPAIR=2) changes the
// search and rejects most of its attempts (s250r10's root: 1351 of 1356). One LP of neos-4413714-turia's root
// cut loop has a variable at 389: repaired, to the optimum that an independent solve at 1e-10 gives. The
// margin and residue cases have ratios of 1e2 to 3e7. An ordinary solve runs as before (the cheap range_gain
// test, no work counted). A repair
// that does not pass the tests restores the solver as it was (a copy taken when it starts; only the iteration
// and work counts keep what it did).
LpStatus DualSimplex::range_repair(const LpOptions& opt, LpStatus st, int degen, bool* repaired) {
  const double dtol = opt.tol.dual_feas, ptol = opt.tol.primal_feas;
  const bool proof = st != LpStatus::Optimal;
  const bool wide = range_repair_mode() == 2;
  const double obj0 = objective();
  // MILP_SAFE_OBJINT, MILP_SAFE_CONTOBJ, optimal solves only (closing_tol: kInf without them): a proof's re-solve
  // keeps its tolerance, since there a rejection leaves no LP, and safe_objective tests the one it accepts.
  const double tolr = kRangeTol * std::max(1.0, std::abs(obj0 + obj_offset_));
  // rr_coarse_: the second try below prices by the old trust; the margin still tests its result (tol1).
  const double tol0 = proof || rr_coarse_ ? tolr : std::min(tolr, closing_tol(obj0));
  static const bool trace = std::getenv("MILP_LP_TRACE") != nullptr;
  double ex0 = 0.0;
  uint64_t sig = 0;
  bool ratio_fired = false;
  // MILP_LP_RATIO_DEGEN: degen_only: the repair is there only for nominal steps. degen_fine_ holds during a repair only,
  // whichever way it is left (also after *this = keep, whose copy is taken with it set).
  // ray: it ends at a basis with a proven ray.
  bool degen_only = false, ray = false;
  struct FineEnd {
    bool& fine;
    ~FineEnd() { fine = false; }
  } const fine_end{degen_fine_};
  const long long lsteps0 = rr_logical_steps_;  // MILP_LP_RATIO_RANGE=2: the repairs with a logical's step
  // MILP_LP_DUAL_FLOOR_REL, optimal repairs (a proof's clean-up has phase 1's costs). floor_rel: the pricing by the noise
  // measured at the basis at hand; floor_only: the repair is there only for what the new floor lets in.
  bool floor_use = !proof && dual_floor_enabled(), floor_rel = false, floor_only = false;
  if (!proof) {
    if (!values_ok_ || !moves_.empty()) return st;
    if (ratio_range_enabled()) measure_ratio_ranges(opt, degen);
    // range_gain is what the safe bound's Lagrangian loses by the long nonbasic variables (up to rounding and
    // the rows' charges): the excess's cheap stand-in where the tolerances are coarse against the magnitudes.
    // Not counted as work: ordinary solves stay bit for bit.
    if (!(range_gain(dtol, tol0) > 0.5 * tol0)) return st;
    // The wider form does not attempt again an LP it rejected: the search solves the same LP again and again,
    // and the outcome would be the same (s250r10's root on 55ce72c: 781 attempts, 88 distinct by objective and
    // excess, 681 the same as the one before; T-0142).
    if (wide) {
      sig = range_signature(false);
      if (sig == range_reject_sig_) {
        g_range_repeats.fetch_add(1, std::memory_order_relaxed);
        range_rejected_ = true;  // safe_objective gives the safe bound
        return st;
      }
    }
    // Beyond the tolerance and beyond the bound on the Lagrangian's rounding errors (on a large objective
    // constant that is the arithmetic's resolution: 3e-5 at 2e11). Read only (its btran's trace line is muted).
    g_range_checked.fetch_add(1, std::memory_order_relaxed);
    {
      const lptrace::Mute mute;
      ex0 = safe_excess(dtol);
    }
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark rc");
    if (!(ex0 > tol0 + sb_round_)) return st;
    // MILP_SAFE_CONTOBJ (T-0896): a repair fired only by the margin starts where the old trust stopped, and there the
    // solve's MILP_LP_OPEN_RAY test came next: it comes first. Adversary ratio 766 #5222 at --gap 1e-6, an unbounded LP
    // (a free column at cost 6e-8 per unit, entry 96): the margin, 1e-6 for the objective -4 against the old 4e-6, fired
    // on an excess of 3.9e-6; the clean-up moved to -4.0333, where no column is a candidate, and the answer was OPTIMAL.
    // At the basis it started from the test proves the ray, as without the switch. Nothing found: the repair goes on.
    if (close_gap_ && !(ex0 > tolr + sb_round_) && open_ray_enabled()) [[unlikely]] {
      const LpStatus rs = open_ray_check(opt, st);
      if (rs == LpStatus::Unbounded) {
        g_contobj_ray.fetch_add(1, std::memory_order_relaxed);
        return rs;
      }
    }
    g_range_fired.fetch_add(1, std::memory_order_relaxed);
    if (sb_hidden_ > 0.0 && !(ex0 - sb_hidden_ > tol0 + sb_round_) && safe_hidden_enabled())
      g_hidden_fired.fetch_add(1, std::memory_order_relaxed);  // MILP_SAFE_HIDDEN: fired by the hidden part
    ratio_fired = sb_ratio_ > 0.0 && !(ex0 - sb_ratio_ > tol0 + sb_round_) && safe_hidden_enabled();
    if (ratio_fired) g_ratio_fired.fetch_add(1, std::memory_order_relaxed);  // MILP_LP_RATIO_RANGE: by its steps
    if (sb_ratio_rows_ > 0.0 && !(ex0 - sb_ratio_rows_ > tol0 + sb_round_) && safe_hidden_enabled())
      g_ratio_logical_fired.fetch_add(1, std::memory_order_relaxed);  // =2: by the logicals' steps
    if (!(ex0 > tolr + sb_round_))  // MILP_SAFE_OBJINT, MILP_SAFE_CONTOBJ
      (close_gap_ ? g_contobj_fired : g_objint_fired).fetch_add(1, std::memory_order_relaxed);
    if (rr_nominal_ > 0) [[unlikely]] {  // MILP_LP_RATIO_DEGEN
      degen_only = sb_nominal_ > 0.0 && !(ex0 - sb_nominal_ > tol0 + sb_round_) && safe_hidden_enabled();
      degen_fine_ = degen >= 2;
      if (degen_only && repaired == nullptr)  // not counted again in =2's second try
        g_degen_fired.fetch_add(1, std::memory_order_relaxed);
      if (lptrace::on()) [[unlikely]]
        lptrace::line("mark nd");
    }
    if (floor_use && measure_noise()) {
      floor_rel = true;
      floor_only = (safe_hidden_enabled() && sb_floor_ > 0.0 && !(ex0 - sb_floor_ > tol0 + sb_round_)) ||
                   (!range_candidate(dtol, 0.1 * tol0, false) && range_candidate(dtol, 0.1 * tol0, true));
      const auto same = [&](double e) { return ex0 == e || std::abs(ex0 - e) <= kFloorSame * e; };  // also inf, no bound
      if (std::any_of(floor_rejected_.begin(), floor_rejected_.end(), same)) {
        g_floor_skipped.fetch_add(1, std::memory_order_relaxed);
        if (floor_only) {
          if (trace)
            std::fprintf(stderr, "LPTRACE range repair (optimal): not tried (the same excess was rejected), objective %.12g, excess %.3g\n",
                         obj0 + obj_offset_, ex0);
          range_rejected_ = true;
          return st;
        }
        floor_use = floor_rel = false;  // as without the switch
      }
    }
    // The wider form gives up when the clean-up would stop at its first pricing (no refactorization due first):
    // the excess is spread over many variables, each below the clean-up's threshold (a tenth of the tolerance
    // over its range), and the attempt would end rejected after 0 pivots (s250r10's root on 55ce72c: 772 of
    // its 773 rejected attempts; T-0142). No copy, no work counted.
    if (wide && !(lu_.num_updates() >= refactor_interval(opt) || lu_.wants_refactor()) &&
        !range_candidate(dtol, 0.1 * tol0, floor_rel)) {
      g_range_gaveup.fetch_add(1, std::memory_order_relaxed);
      if (trace)
        std::fprintf(stderr, "LPTRACE range repair (optimal): given up (no variable to enter), objective %.12g, excess %.3g (tol %.3g)\n",
                     obj0 + obj_offset_, ex0, tol0 + sb_round_);
      range_reject_sig_ = sig;
      range_rejected_ = true;
      return st;
    }
  } else {
    // Only an LP with a long boxed variable (the objective here is the dual's when it stopped; the values of
    // a variable with an infinite bound after an infeasible stop are no measure of the data). The wider form
    // re-solves every unverified proof, but not one it re-solved in vain before.
    if (!wide && !has_long_box(dtol, tol0)) return st;
    if (wide) {
      sig = range_signature(true);
      if (sig == range_reject_sig_) {
        g_proof_repeats.fetch_add(1, std::memory_order_relaxed);
        return st;
      }
    }
    g_proof_resolves.fetch_add(1, std::memory_order_relaxed);
  }
  const DualSimplex keep(*this);
  open_list_.ok = false;  // MILP_LP_OPEN_LIST: from here on the basis moves
  const long long it0 = total_iterations_;
  add_work(static_cast<long long>(A_.nnz()) + n_ + m_);  // the copy and the excess
  if (proof) {
    // From the basis the dual simplex stopped at, with the true costs and bounds.
    wcost_ = cost_;
    wlb_ = lb_;
    wub_ = ub_;
    for (Index j = 0; j < n_ + m_; ++j) place_nonbasic(j);
    moves_.clear();
    if (!has_factor_ || factor_updated()) refactor();
    compute_primal();
    compute_duals();
  }
  // The pricing: a nonbasic variable is dual infeasible when its reduced cost times its range passes g (a tenth
  // of the tolerance on the objective; for phase 1, of the primal tolerance on its infeasibilities too), not
  // below a millionth of the dual tolerance (the noise of a computed reduced cost).
  const double g = 0.1 * (proof ? std::min(tol0, ptol) : tol0);
  floor_entered_ = 0;
  const auto set_prices = [&] {
    floor_old_.clear();
    for (Index j = 0; j < n_ + m_; ++j) {
      if (lb_[j] == ub_[j]) continue;
      const double t = range_price(j, g, dtol, floor_rel);
      if (floor_rel) [[unlikely]] {  // primal_loop counts the columns that enter only under the new floor
        const double old = range_price(j, g, dtol, false);
        if (t < old && t < dtol * dftol_[j]) {
          if (floor_old_.empty()) floor_old_.assign(n_ + m_, 0.0);
          floor_old_[j] = std::min(old / dtol, dftol_[j]);
        }
      }
      if (t < dtol * dftol_[j]) dftol_[j] = t / dtol;
    }
  };
  set_prices();
  if (floor_only) g_floor_repairs.fetch_add(1, std::memory_order_relaxed);
  LpOptions copt = opt;
  const long long cap = (total_iterations_ - iter_start_) + (degen_only ? kDegenPivots : 1000 + 2LL * m_);
  copt.iteration_limit = opt.iteration_limit >= 0 ? std::min(opt.iteration_limit, cap) : cap;
  cold_weights_ = !wide;
  // MILP_LP_IMPLIED_RANGE=2, proof repairs: a column that enters toward a finite implied side has every entry block,
  // from its first ratio test (implied_block_). Scaled timewindow 1430001 #1's unverified proof: t2 up by 1.3e8 past
  // an entry of 1.4e-10 in b0_1's row (-0.0185, primal infeasible); the root LP, exact 469.46, was dropped. Not in
  // optimal repairs: there the rule ran failing clean-ups to the iteration cap (search fuzz conflict 1510003 #10969:
  // 58 repairs, all rejected, about 1000 pivots each where =1 ends them Unbounded), whose work moved the search onto
  // an invalid node cut and a wrong optimum.
  const int implied_mode = implied_range_mode();
  implied_block_ = implied_mode == 2 && proof;
  // MILP_REPAIR_TINY_BLOCK: optimal repairs only, their clean-up and its implied retries (tiny_block_).
  tiny_block_ = !proof && repair_tiny_block_enabled();
  tiny_blocked_ = 0;
  tiny_open_ = false;
  tiny_singular_ = 0;
  LpStatus rs = proof ? primal_cold(copt) : primal_loop(copt);
  implied_block_ = false;
  cold_weights_ = true;
  // MILP_LP_IMPLIED_RANGE=1 and 2, optimal repairs: an Unbounded along a structural with a finite implied side that
  // way is no ray (T-0148's objint #8757: x3 down from -4.4e8, implied -1.44e9 by a row whose entry in the column is
  // 1e-9 of the other's); the clean-up goes on with a ratio test that lets every entry block (implied_q_). A few
  // times at most.
  int implied_retries = 0;
  while (!proof && rs == LpStatus::Unbounded && implied_retries < 8 && implied_mode != 0) {
    const Index q = unb_q_;
    if (q < 0 || q >= n_ || !is_finite(implied_side(q, unb_dir_ > 0.0))) break;
    implied_q_ = q, implied_dir_ = unb_dir_;
    unb_q_ = -1;
    ++implied_retries;
    rs = primal_loop(copt);
  }
  // MILP_LP_RATIO_RANGE, optimal repairs (T-0503): the steps were measured on the basis the clean-up started from,
  // so a column that its own pivots made nonbasic (or turned the sign of) was priced with the measure 1. Measured
  // again on the clean-up's optimal basis, priced again from the solve's tolerances, and the clean-up goes on while
  // a column passes that pricing, at most kRatioRounds times. Scaled slack 4930003 #3616 (t0503_red3616.mps):
  // y2 - y1 <= -0.4955, y2 in [0, 921.8] at cost -6.3e-9, y1 >= 0.4955 free of cost; y2 enters and the row's slack
  // leaves, then y1 (d = -6.3e-9, a step of 921.8 to y2's bound) was left out, and the final measure rejected.
  int ratio_rounds = 0;
  while (!proof && rs == LpStatus::Optimal && ratio_range_enabled() && ratio_rounds < kRatioRounds) {
    measure_ratio_ranges(opt, degen);
    if (rr_col_.empty()) break;
    dftol_ = keep.dftol_;
    floor_rel = floor_use && measure_noise();  // MILP_LP_DUAL_FLOOR_REL: this basis's noise
    if (!range_candidate(dtol, g, floor_rel)) break;
    if (floor_rel && !range_candidate(dtol, g, false)) [[unlikely]]
      g_floor_repairs.fetch_add(1, std::memory_order_relaxed);  // the round is there only for the new floor
    set_prices();
    ++ratio_rounds;
    g_ratio_rounds.fetch_add(1, std::memory_order_relaxed);
    if (lptrace::on()) [[unlikely]]
      lptrace::line("mark rd");
    open_list_.ok = false;
    rs = primal_loop(copt);
  }
  const bool tiny_on = tiny_block_;
  const long long tiny = tiny_blocked_;
  const int tiny_singular = tiny_singular_;
  tiny_block_ = tiny_open_ = false;
  implied_q_ = -1;
  dftol_ = keep.dftol_;
  floor_old_.clear();
  const long long floor_entered = floor_entered_;
  if (floor_entered > 0) g_floor_cols.fetch_add(floor_entered, std::memory_order_relaxed);
  // The tests of the final verdict on fresh values, and the objective within the tolerance of what its duals
  // prove.
  bool ok = rs == LpStatus::Optimal;
  double ex1 = kInf, tol1 = tol0;
  const char* why = ok ? "" : " (the clean-up's status)";
  if (ok) {
    wcost_ = cost_;
    wlb_ = lb_;
    wub_ = ub_;
    for (Index j = 0; j < n_ + m_; ++j) place_nonbasic(j);
    moves_.clear();
    if (!has_factor_ || factor_updated()) refactor();
    compute_primal();
    compute_duals();
    for (Index p = 0; p < m_ && ok; ++p) {
      const Index j = basic_[p];
      ok = x_[j] >= lb_[j] - ptol * ftol_[j] && x_[j] <= ub_[j] + ptol * ftol_[j];  // also false on a NaN
    }
    if (!ok) why = " (primal infeasible)";
    ok = ok && count_dual_infeasibilities(false, true) == 0;
    if (!ok && !*why) why = " (dual infeasible)";
    if (ok) {
      if (ratio_range_enabled()) measure_ratio_ranges(opt, degen);  // the final basis's, for the test and safe_objective
      ex1 = safe_excess(dtol);
      const double obj1 = objective();
      tol1 = kRangeTol * std::max(1.0, std::abs(obj1 + obj_offset_));
      if (!proof) tol1 = std::min(tol1, closing_tol(obj1));  // MILP_SAFE_OBJINT, as tol0
      tol1 += sb_round_;
      ok = ex1 <= tol1;
      // MILP_LP_RATIO_DEGEN (T-0781): a column of certain wrong sign that nothing blocks is in no part of that excess. It is
      // a ray, or the ftran dropped the entry that blocks it (1e-14, absolute): proven as a ray, or the value is not.
      // Not for a proof's re-solve, as tol1: a rejection there leaves no LP.
      if (ok && !proof && rr_unblocked_ > 0) [[unlikely]] {
        ray = open_ray_enabled() && open_ray_check(opt, rs) == LpStatus::Unbounded;
        (ray ? g_degen_rays : g_degen_refused).fetch_add(1, std::memory_order_relaxed);
        if (lptrace::on()) [[unlikely]]
          lptrace::line("mark nu");
        ok = ray;
        if (!ray) why = " (a column that nothing blocks, no proven ray)";
      }
    }
  }
  const long long its = total_iterations_ - it0;
  (proof ? g_proof_iterations : g_range_iterations).fetch_add(its, std::memory_order_relaxed);
  if (degen_only) [[unlikely]] {
    g_degen_iterations.fetch_add(its, std::memory_order_relaxed);
    if (ok) g_degen_repaired.fetch_add(1, std::memory_order_relaxed);
  }
  if (tiny > 0) {
    g_tiny_repairs.fetch_add(1, std::memory_order_relaxed);
    if (ok) g_tiny_repaired.fetch_add(1, std::memory_order_relaxed);
  }
  if (!proof && rr_logical_steps_ > lsteps0) {  // MILP_LP_RATIO_RANGE=2: a logical had a step (any measure here)
    g_ratio_logical_repairs.fetch_add(1, std::memory_order_relaxed);
    if (ok) g_ratio_logical_repaired.fetch_add(1, std::memory_order_relaxed);
  }
  if (trace) {
    char tiny_note[96] = "";
    if (tiny_on)
      std::snprintf(tiny_note, sizeof tiny_note, " (%lld tiny entries blocked, %d singular bases after one)", tiny,
                    tiny_singular);
    std::fprintf(stderr, "LPTRACE range repair (%s%s): %s after %lld it (%d implied retries)%s, objective %.12g -> %.12g, excess %.3g -> %.3g (tol %.3g), %s%s\n",
                 proof ? "unverified proof" : "optimal", degen_only ? ", nominal steps only" : "", to_string(rs), its,
                 implied_retries, tiny_note,
                 obj0 + obj_offset_, objective() + obj_offset_, ex0, ex1, tol1, ok ? "accepted" : "rejected", why);
  }
  if (lptrace::on()) [[unlikely]]
    lptrace::line("rr %s st=%s it=%lld ok=%d", proof ? "proof" : "opt", to_string(rs), its, static_cast<int>(ok));
  if (!ok) {
    const auto restore = [&] {
      const long long iters = total_iterations_, work = work_;
      const bool free_refused = free_refused_;  // MILP_FARKAS_FREE_TOL (statistics): set only, never cleared in a solve
      *this = keep;
      total_iterations_ = iters;
      work_ = work;
      free_refused_ = free_refused;
    };
    restore();
    // MILP_LP_RATIO_DEGEN=2: what its pricing lost may be the old pricing's to repair: once more as at =1, so that =2
    // keeps every repair of =1. Ratio 11 #18450, an unbounded LP: the finer clean-up takes the ray itself and ends
    // Unbounded, which is no repair; the coarser one ends at the basis where MILP_LP_OPEN_RAY proves that ray. Rejected
    // again, the solve is left as this repair found it, with the steps and the hidden charge measured at =2.
    if (degen_fine_) [[unlikely]] {
      degen_fine_ = false;
      bool again = false;
      const LpStatus s1 = range_repair(opt, st, 1, &again);
      if (again) {
        // Nested only in MILP_SAFE_CONTOBJ's second try below (repaired: its flag), which must not restore over it.
        if (repaired != nullptr) *repaired = true;
        return s1;
      }
      std::vector<double> rejected = std::move(floor_rejected_);  // MILP_LP_DUAL_FLOOR_REL: its excess too
      restore();
      floor_rejected_ = std::move(rejected);
    }
    // MILP_SAFE_CONTOBJ (T-0896): the same where the margin narrowed the pricing. Ratio 11 #18450 again, at the default
    // gap under a margin of a tenth of the absolute gap (1e-7 near its objective of 0; the search's margin is now never
    // below the absolute gap, so it leaves this LP alone): the clean-up priced by the margin takes the ray itself and
    // ends Unbounded; rejected, the leaf closed on the LP's value and the answer was OPTIMAL. Priced by the old trust it
    // ends at -0.0764 with an excess of 2.5e-8, within the margin, where MILP_LP_OPEN_RAY proves the ray. Once
    // (rr_coarse_ prices by the old trust, so the second try has nothing to narrow), and tested by the margin.
    // Only the continuous objective's margin (close_gap_): MILP_SAFE_OBJINT's is left as it was.
    if (!proof && close_gap_ && rs == LpStatus::Unbounded && !rr_coarse_ && tol0 < tolr) [[unlikely]] {
      struct CoarseEnd {
        bool& coarse;
        ~CoarseEnd() { coarse = false; }
      } const coarse_end{rr_coarse_};
      rr_coarse_ = true;
      g_contobj_coarse.fetch_add(1, std::memory_order_relaxed);
      bool again = false;
      const LpStatus s1 = range_repair(opt, st, degen, &again);
      if (again) {
        g_contobj_coarse_ok.fetch_add(1, std::memory_order_relaxed);
        if (repaired != nullptr) *repaired = true;  // MILP_LP_RATIO_DEGEN=2's try at =1 is the caller
        return s1;
      }
      std::vector<double> rejected = std::move(floor_rejected_);
      restore();
      floor_rejected_ = std::move(rejected);
    }
    range_rejected_ = !proof;  // safe_objective gives the safe bound
    (proof ? g_proof_rejected : g_range_rejected).fetch_add(1, std::memory_order_relaxed);
    if (wide) range_reject_sig_ = sig;
    if (floor_only || floor_entered > 0) {
      if (floor_rejected_.size() == kFloorKept) floor_rejected_.erase(floor_rejected_.begin());
      floor_rejected_.push_back(ex0);
    }
    return st;
  }
  if (floor_only) g_floor_repaired.fetch_add(1, std::memory_order_relaxed);
  values_ok_ = true;
  has_farkas_ = false;
  if (!ray) has_ray_ = false;
  fail_reason_ = "";
  if (ratio_fired) g_ratio_repaired.fetch_add(1, std::memory_order_relaxed);
  (proof ? g_proof_optimal : g_range_repaired).fetch_add(1, std::memory_order_relaxed);
  if (repaired != nullptr) *repaired = true;
  return ray ? LpStatus::Unbounded : LpStatus::Optimal;
}

// ---- MILP_DEBUG_LP_TRACE (lp_trace.hpp) ----

namespace {
unsigned long long ull(uint64_t v) { return static_cast<unsigned long long>(v); }
unsigned long long bits(double v) { return static_cast<unsigned long long>(std::bit_cast<uint64_t>(v)); }
}  // namespace

void DualSimplex::trace_solve_begin(const LpOptions& opt) const {
  lim_kind_ = 0;
  // The input: data, working data, basis and the options that steer the solve; with level 2 also the matrix.
  lptrace::Seq in;
  in.add_doubles(cost_.data(), cost_.size());
  in.add_doubles(lb_.data(), lb_.size());
  in.add_doubles(ub_.data(), ub_.size());
  in.add_doubles(rscale_.data(), rscale_.size());
  if (!cscale_.empty()) in.add_doubles(cscale_.data(), cscale_.size());
  in.add_ints(status_.data(), status_.size());
  in.add_ints(basic_.data(), basic_.size());
  in.add_index(opt.iteration_limit);
  in.add(opt.objective_cutoff);
  in.add_index(opt.perturb);
  in.add_index(opt.refactor_interval);
  in.add_index(opt.primal_first);
  uint64_t a = 0;
  if (lptrace::on(2)) {
    lptrace::Seq h;
    h.add_ints(A_.start.data(), A_.start.size());
    h.add_ints(A_.index.data(), A_.index.size());
    h.add_doubles(A_.value.data(), A_.value.size());
    a = h.h;
  }
  lptrace::line("solve m=%d n=%d nnz=%lld it=%lld fac=%d val=%d dse=%d in=%016llx a=%016llx", m_, n_,
                static_cast<long long>(A_.nnz()), total_iterations_, has_factor_ ? 1 : 0, values_ok_ ? 1 : 0,
                dse_ok_ ? 1 : 0, ull(in.h), ull(a));
}

void DualSimplex::trace_solve_end(LpStatus st) const {
  lptrace::Seq x, d;
  x.add_doubles(x_.data(), x_.size());
  d.add_doubles(d_.data(), d_.size());
  // A time limit by the work limit or a checkpoint is deterministic: named (" lim=..."), so that the comparison
  // (tools/lp_identity.py) does not take it for the clock's.
  static const char* const kLim[] = {"", " lim=work", " lim=chk", " lim=cap"};
  lptrace::line("end st=%s it=%lld obj=%016llx x=%016llx d=%016llx%s", to_string(st), total_iterations_ - iter_start_,
                bits(objective()), ull(x.h), ull(d.h), st == LpStatus::TimeLimit ? kLim[lim_kind_] : "");
  lptrace::flush();
}

void DualSimplex::trace_iteration(const char* loop, Index r, Index q, Index jl, double theta_p, double theta_d,
                                  double alpha, long long flips) const {
  lptrace::line("it %s n=%lld r=%d q=%d l=%d tp=%016llx td=%016llx a=%016llx fl=%lld", loop, total_iterations_, r, q,
                jl, bits(theta_p), bits(theta_d), bits(alpha), flips);
  if (total_iterations_ % lptrace::state_every() != 0) return;
  lptrace::Seq h;
  h.add_doubles(x_.data(), x_.size());
  h.add_doubles(d_.data(), d_.size());
  h.add_doubles(dse_.data(), dse_.size());
  h.add_ints(basic_.data(), basic_.size());
  h.add_ints(status_.data(), status_.size());
  h.add_doubles(wcost_.data(), wcost_.size());
  h.add_doubles(wlb_.data(), wlb_.size());
  h.add_doubles(wub_.data(), wub_.size());
  lptrace::line("st n=%lld h=%016llx", total_iterations_, ull(h.h));
}

void DualSimplex::trace_refactor(const LpOptions& opt) const {
  const char* why = lu_.num_updates() >= refactor_interval(opt) ? "cap"
                    : lu_.update_unstable()                     ? "unst"
                    : lu_.wants_refactor()                      ? "work"
                                                                : "forced";
  lptrace::line("refac why=%s upd=%d", why, lu_.num_updates());
}

void DualSimplex::trace_pivot_row(int path) const {
  static const char* const kPath[] = {"lanes", "col", "row"};
  uint64_t h = 0;
  lptrace::Seq order;
  for (Index t = 0; t < arow_count_; ++t) {
    const Index j = arow_nz_[t];
    h += lptrace::entry(j, arow_[j]);
    order.add_index(j);
  }
  lptrace::line("prow p=%s c=%d all=%d h=%016llx o=%016llx", kPath[path], arow_count_, arow_all_, ull(h), ull(order.h));
}

}  // namespace milp
