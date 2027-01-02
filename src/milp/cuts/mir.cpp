// Complemented mixed-integer rounding (c-MIR) cuts, Marchand & Wolsey (2001).
//
// Base inequalities are aggregations sum_i w_i (a_i x + s_i) = 0 of LP rows
// with their logicals s_i = -a_i x (bounds [-ub_i, -lb_i]), so any multipliers
// give a valid equation and the row sides enter through the logicals' bounds.
// Aggregations start from a problem row and are extended by path aggregation:
// the continuous variable farthest from its simple bounds (e.g. an arc flow,
// even at its VUB x_a = u y_a) is eliminated with another tight row containing
// it, so flow balance rows chain into cut-set like bases. (Tableau-row bases
// were tried as well: they gave similar bounds at a much higher cost.) Paths
// also start from purely continuous rows (single-commodity balances reach the
// integer capacity modules of multi-commodity models through the capacity
// rows) and yield up to kCutsPerPath cuts from successive aggregations. Once no continuous column
// is left to eliminate, the path continues through the integer column farthest from its bounds
// (general integers first): on pure integer models (mzzv11) single rows give almost no c-MIR cut,
// while aggregations linking a general integer's defining row to its capacity rows do.
//
// The base sum a_j x_j <= b is transformed so that every variable is nonnegative:
//   continuous x_j = l_j + x'_j | u_j - x'_j | d + c y + x'_j (VLB) | d + c y - x'_j (VUB)
//   integer    x_j = l_j + z_j  | u_j - z_j  (complemented)
// (logicals are continuous with simple bounds), giving sum a'_j z_j + sum c_j x'_j <= beta.
// For a divisor delta with f0 = frac(beta / delta) the MIR inequality
//   sum delta F(a'_j / delta) z_j + sum_{c_j < 0} c_j / (1 - f0) x'_j <= delta floor(beta / delta),
//   F(t) = floor(t) + max(0, frac(t) - f0) / (1 - f0),
// is valid; it is mapped back to x space. Positive continuous terms are dropped
// (a relaxation since x' >= 0). Variable bound substitution makes this cover
// flow-cover structures (fixed charge networks, lot sizing): e.g. a node
// inflow x_a <= u y_a with demand d yields x_a <= d y_a + outflow.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "milp/core/interrupt.hpp"
#include "milp/core/worker_pool.hpp"
#include "milp/cuts/cancel_agg.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/cuts/mcf.hpp"
#include "milp/presolve/implied_int.hpp"

namespace milp {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

constexpr int kMaxAggr = 12;          // rows added to a path after its start row
constexpr int kCutsPerPath = 4;       // cuts taken from successive aggregations of one path
constexpr double kWorkPerNnz = 4000;  // separation work budget per call, in units of nnz(A)
// Rows longer than this are neither start rows nor aggregation rows (MILP_MIR_ROWLEN, default 500).
Index mir_row_len() {
  static const Index len = [] { const char* v = std::getenv("MILP_MIR_ROWLEN"); return v ? static_cast<Index>(std::atoi(v)) : Index{500}; }();
  return len;
}
constexpr double kTightDist = 1e-4;   // rows farther from their bounds are never eliminated through
constexpr size_t kParChunk = 64;      // start rows per chunk of separate_chunked (MILP_MIR_PAR_CHUNK)
// MILP_MIR_MAXAGGR: rows added to a path after its start row (default kMaxAggr; a diagnostic).
int mir_max_aggr() {
  static const int v = [] { const char* e = std::getenv("MILP_MIR_MAXAGGR"); return e ? std::atoi(e) : kMaxAggr; }();
  return v;
}

// Counts of the paths' aggregations by depth, the rows added to the start row (0: the start row alone; depths above
// kDepthSlots - 1, with MILP_MIR_MAXAGGR > 24, in the last slot): for MILP_MIR_DEPTH_YIELD and MILP_MIR_DEPTH_STATS
// (T-0291). work: the work count of the step that reached the depth and of its tries, without the columns' tight
// lists (paid by the first start in order that uses one, so the same with and without separate_ordered); cuts: the
// path's cuts (c-MIR, knapsack cover, flow cover), mir: its c-MIR cuts; rwork / rcuts: as work / cuts, with a probe's
// counts beyond the call's cap taken dy_probe_ times (see MirSeparator::dy_on_).
constexpr int kDepthSlots = 25;
struct DepthCounts {
  long long tries[kDepthSlots] = {}, work[kDepthSlots] = {}, cuts[kDepthSlots] = {}, mir[kDepthSlots] = {};
  long long rwork[kDepthSlots] = {}, rcuts[kDepthSlots] = {}, ns[kDepthSlots] = {};
  void add(const DepthCounts& o) {
    for (int k = 0; k < kDepthSlots; ++k) {
      tries[k] += o.tries[k], work[k] += o.work[k], cuts[k] += o.cuts[k], mir[k] += o.mir[k];
      rwork[k] += o.rwork[k], rcuts[k] += o.rcuts[k], ns[k] += o.ns[k];
    }
  }
};
// MILP_MIR_DEPTH_STATS (a diagnostic, off; 1: totals, 2: also a line per call): the path separator's calls by phase
// (root cut loops, nodes) over the process, printed on stderr at exit: calls, calls with a cap (MILP_MIR_DEPTH_YIELD),
// calls that ended at the work budget, the time of the calls, and per depth the aggregations tried, their work, cuts
// and time.
int depth_stats_level() {
  static const int v = [] { const char* e = std::getenv("MILP_MIR_DEPTH_STATS"); return e ? std::atoi(e) : 0; }();
  return v;
}
struct DepthStats {
  std::mutex mu;
  struct Phase {
    long long calls = 0, capped = 0, budget = 0, ns = 0, work = 0;
    long long caps[kDepthSlots + 1] = {};
    DepthCounts d;
  } ph[2];
  ~DepthStats() {
    for (int q = 0; q < 2; ++q) {
      const Phase& s = ph[q];
      if (s.calls == 0) continue;
      const char* nm = q ? "node" : "root";
      long long tries = 0, work = 0, cuts = 0, mir = 0, ns = 0;
      for (int k = 0; k < kDepthSlots; ++k) tries += s.d.tries[k], work += s.d.work[k], cuts += s.d.cuts[k], mir += s.d.mir[k], ns += s.d.ns[k];
      std::fprintf(stderr,
                   "MIRDEPTH %s: calls %lld capped %lld budget %lld ms %.1f work %lld | paths: tries %lld work %lld cuts %lld mir %lld "
                   "ms %.1f aggr/mir %.2f\n",
                   nm, s.calls, s.capped, s.budget, 1e-6 * static_cast<double>(s.ns), s.work, tries, work, cuts, mir,
                   1e-6 * static_cast<double>(ns), static_cast<double>(tries) / static_cast<double>(std::max(1LL, mir)));
      for (int k = 0; k < kDepthSlots; ++k) {
        if (s.d.tries[k] == 0 && s.d.work[k] == 0) continue;
        std::fprintf(stderr, "MIRDEPTH %s depth %d: tries %lld work %lld cuts %lld mir %lld ms %.1f\n", nm, k, s.d.tries[k],
                     s.d.work[k], s.d.cuts[k], s.d.mir[k], 1e-6 * static_cast<double>(s.d.ns[k]));
      }
      std::fprintf(stderr, "MIRDEPTH %s caps:", nm);
      for (int k = 0; k <= kDepthSlots; ++k) {
        if (s.caps[k] > 0) std::fprintf(stderr, " %d:%lld", k, s.caps[k]);
      }
      std::fprintf(stderr, "\n");
    }
  }
};
DepthStats& depth_stats() {
  static DepthStats s;
  return s;
}
long long now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// MILP_MIR_SKIP_CHECK's counts over the process (every separator and thread), printed on stderr at exit: best_cut
// calls and the cuts built; evaluate calls without a cut by the reference and with the skip; candidates skipped
// (each verified in full) and outside evaluate's range; calls that ran prepare_norm by the reference and that needed
// it with the skip; divisor passes repeated in full.
struct SkipCheckCounts {
  std::atomic<long long> calls{0}, cuts{0}, ref_evals{0}, evals{0}, skipped{0}, out{0}, ref_norms{0}, norms{0}, redos{0};
  ~SkipCheckCounts() {
    if (calls.load() == 0) return;
    std::fprintf(stderr,
                 "MILP_MIR_SKIP_CHECK: best_cut calls %lld, cuts %lld; evaluations %lld (reference %lld), skipped %lld, "
                 "out of range %lld; prepare_norm %lld (reference %lld); divisor passes repeated %lld\n",
                 calls.load(), cuts.load(), evals.load(), ref_evals.load(), skipped.load(), out.load(), norms.load(),
                 ref_norms.load(), redos.load());
  }
};
SkipCheckCounts& skip_check_counts() {
  static SkipCheckCounts c;
  return c;
}

// MILP_MIR_KNAP_EXIT_CHECK's counts over the process: try_knapsack calls, those the scan would end, and of the others
// the walks that reached two knapsack items.
struct KnapCheckCounts {
  std::atomic<long long> calls{0}, exits{0}, kept{0}, kept_two{0};
  ~KnapCheckCounts() {
    if (calls.load() == 0) return;
    std::fprintf(stderr,
                 "MILP_MIR_KNAP_EXIT_CHECK: try_knapsack calls %lld, ended by the scan %lld (verified); walked %lld, "
                 "two or more items %lld\n",
                 calls.load(), exits.load(), kept.load(), kept_two.load());
  }
};
KnapCheckCounts& knap_check_counts() {
  static KnapCheckCounts c;
  return c;
}

// MILP_MIR_MODE1_ADAPT (T-0299; default 0, off): try_cut's second transform (mode 1) in the path separator only
// while it wins. 1: in node separation (the path separators of the tree's workers), 2: in the root cut loops too.
// T-0292 (six models, one thread): mode 1 takes 5-36% of the path separator's time and gives the better cut in
// 0.03% (dano3_5) to 4.6% (mc11) of its runs; a win cannot be known before the transform, so no bit-identical exit
// exists. Each path separator keeps, over its calls, mode 1's runs and wins (its cut replaced mode 0's, efficacy
// >= 1e-4). Once MILP_MIR_MODE1_WARMUP runs (2000) were counted, and after every such number of runs since, a rate
// over all the counted runs under MILP_MIR_MODE1_RATE wins per run (0.005) pauses mode 1 until
// MILP_MIR_MODE1_RETEST runs (20000) were skipped; then it runs (and counts) again. Decided per call, so the threaded
// paths (separate_ordered, separate_chunked) give the sequential loop's cuts: their counts are merged in start
// order. 2 fails T-0299's deterministic table (app1-1's root bound closes 72.5% of the gap instead of 94.4%: 3
// nodes became more than 500); 1 leaves the root cut loops as they are. Rate over all runs, not per window: windows
// of 2000 runs paused p200x1188c (7.7% of its runs win; wins come in clusters). MILP_MIR_MODE1_STATS=1 (a
// diagnostic): the counts over the process on stderr at exit.
struct Mode1Params {
  int adapt = 0;
  bool stats = false;
  double rate = 0.005;
  long long warmup = 2000, retest = 20000;
  Mode1Params() {
    auto get = [](const char* name) {
      const char* v = std::getenv(name);
      return v && *v ? v : nullptr;
    };
    if (const char* v = get("MILP_MIR_MODE1_ADAPT")) adapt = std::clamp(std::atoi(v), 0, 2);
    if (const char* v = get("MILP_MIR_MODE1_STATS")) stats = *v != '0';
    if (const char* v = get("MILP_MIR_MODE1_RATE")) rate = std::atof(v);
    if (const char* v = get("MILP_MIR_MODE1_WARMUP")) warmup = std::max(1LL, std::atoll(v));
    if (const char* v = get("MILP_MIR_MODE1_RETEST")) retest = std::max(1LL, std::atoll(v));
  }
};
const Mode1Params& mode1_params() {
  static const Mode1Params p;
  return p;
}
// MILP_MIR_MODE1_STATS: per phase (0: node separation, 1: root cut loops) the path separators' calls, calls with
// mode 1 paused, work, time, mode 1's runs, wins and runs skipped, and the pauses begun.
struct Mode1Stats {
  std::atomic<long long> calls[2]{}, paused[2]{}, work[2]{}, ns[2]{}, runs[2]{}, wins[2]{}, skipped[2]{}, pauses[2]{};
  ~Mode1Stats() {
    for (int ph = 1; ph >= 0; --ph) {
      if (calls[ph].load() == 0) continue;
      std::fprintf(stderr,
                   "MILP_MIR_MODE1_STATS %s: calls %lld paused %lld work %lld ms %.1f mode1 runs %lld wins %lld skipped "
                   "%lld pauses %lld\n",
                   ph ? "root" : "node", calls[ph].load(), paused[ph].load(), work[ph].load(),
                   static_cast<double>(ns[ph].load()) * 1e-6, runs[ph].load(), wins[ph].load(), skipped[ph].load(),
                   pauses[ph].load());
    }
  }
};
Mode1Stats& mode1_stats() {
  static Mode1Stats s;
  return s;
}
// MILP_MIR_SKIP_REPEAT: the repeated aggregations met over the process (mir_repeats_met).
std::atomic<long long> g_repeats{0};

// MILP_MIR_CANCEL (T-0352; on by default since T-0469; the value is rel, 1 or unset means 1e-9, 0 is off): after transform has summed an integer
// column's coefficient a_j, a coefficient with |a_j| <= rel * s_j, s_j the largest |term| summed into it, is
// cancellation residue and is relaxed away: the term leaves the base at its bound, b -= a_j (a_j > 0 ? l_j : u_j),
// and the transformation is given up when that bound is infinite. The terms of a_j are the aggregated rows'
// entries times their weights (add_row; a tableau row's entry as one term) and, for each variable bound
// x = d + c y (+-) x' substituted for a continuous x with base coefficient a_x, a_x c (its terms: those of a_x times
// |c|).
// Valid whatever rel: a_j x_j >= a_j l_j (a_j > 0) or a_j u_j (a_j < 0) on the column's domain, so the base without
// the term, sum_rest <= b - a_j x_j <= b - a_j bnd_j, holds wherever the base did (a weakening by bounds, as for a
// fixed column).
// Why: T-0351 (search fuzz, symmetric 1880003 #8000; tests/data/regression/t0352_sub8000.mps, test_mir_cancel.cpp):
// a variable bound derived from row load1 (implied-VB store or probing) was substituted back into load1 itself, whose
// fixed columns had left 3 entries. Terms of 1.287e5 in x0_1's coefficient cancelled to 4.6e-6 and beta (terms of up
// to 2e9) to 4.5e-6, both rounding residue; f0 = beta / a = 0.977 passed the window and MIR rounded the noise to a
// unit: 0.6079 x0_1 <= 1e-10 cut the optimum (x0_1 = 1) by 0.61, root bound -21.5 against the optimum -23.5.
// Why 1e-9: the residue is the rounding of the variable bound's d and c, which are quotients and differences of
// numbers of the row's size (|b| 2e9, the margin's 2.3e-16 (len + 2) |b|), not of the coefficient's terms, so it
// sits far above 2^-53 of them. In #8000 (the sub-MIP alone and in the fuzz) every coefficient below 1e-6 of its
// terms was such residue: 9.1e-13 and 3.6e-11 (implied-VB store, margin on; 3.6e-11 is the cut's), 7.2e-11 (in the
// fuzz), 8.3e-12 (probing's VB, the cut cutting the optimum by 0.56); the one real coefficient met was 2.0e-6 of its
// terms (0.257 at 1.29e5). 1e-9 is 14x above the largest residue and 2000x below that coefficient; 1e-10 also cures
// #8000, 1e-11 and 1e-12 keep the cut (1e-11 cures the probing case only). An integer term of at most 1e-9 s moves
// the row by at most 1e-9 s (u - l), so the weakening costs the cuts about the rows' own rounding.
double cancel_value(double r) {
  if (!(r > 0.0)) return 0.0;  // 0, negative or not a number: off
  return r >= 1.0 ? 1e-9 : r;
}
double cancel_env() {
  static const double rel = [] {
    const char* v = std::getenv("MILP_MIR_CANCEL");
    return cancel_value(v && *v ? std::atof(v) : 1.0);
  }();
  return rel;
}
std::atomic<double> g_cancel_override{-1.0};
struct CancelCounts {
  std::atomic<long long> relaxed{0}, given_up{0};
  ~CancelCounts() {
    const char* v = std::getenv("MILP_MIR_CANCEL");  // the default prints nothing
    const double rel = cancel_env();
    if (!v || !*v || rel <= 0.0) return;
    std::fprintf(stderr, "MILP_MIR_CANCEL: %lld integer coefficients relaxed, %lld transformations given up (rel %g)\n",
                 relaxed.load(), given_up.load(), rel);
  }
};
CancelCounts g_cancel_counts;  // at namespace scope: printed at exit also when no c-MIR ran

enum class BoundKind : int8_t { Lower, Upper, VarLower, VarUpper };

struct ContTerm {
  Index j;
  BoundKind kind;
  double bound;  // simple bound value, or VB constant
  Index y;       // VB variable
  double vcoef;  // VB coefficient
  double c;      // coefficient of x' in the transformed row
  double xs;     // LP value of x'
};

struct IntTerm {
  Index j;
  double a;   // coefficient of x_j (after VB substitution)
  bool comp;  // z = u - x instead of x - l
  double l, u, x;
  double v = 0.0;  // x-space coefficient of x_j in the continuous part (see prepare_norm)
};

// MILP_TMIR_EXACT: a sum kept error-free to second order. Its exact value is h + (the exact sum of the errors that l
// adds up); abs is the sum of those errors' magnitudes and m their count, so l is within (2 m + 4) 2^-53 abs of that
// sum (as gomory.cpp's MILP_GMI_ROUND). Each term is a value t with its own exact error et (an fma's, for a product).
// The statements are separate: the compiler fuses nothing (no fma contraction across statements).
struct ExactSum {
  double h = 0.0, l = 0.0, abs = 0.0;
  long long m = 0;
  void add(double t, double et) {
    const double s = h + t, z = s - h, es = (h - (s - z)) + (t - z);
    h = s, l += et + es, abs += std::abs(et) + std::abs(es), ++m;
  }
  void prod(double a, double b) {
    const double t = a * b;
    add(t, std::fma(a, b, -t));
  }
  // The bound on the rounding of v = (a value within an ulp of h's exact difference to something) + l, and of l's own
  // sum.
  double err(double v) const {
    return std::ldexp(std::abs(l) + std::abs(v), -52) + static_cast<double>(2 * m + 4) * std::ldexp(abs, -53);
  }
};

// MILP_DEBUG_TMIR_EXACT=1: MILP_TMIR_EXACT's choices on stderr, per cut (round_cut).
bool tmir_exact_debug() {
  static const bool on = [] {
    const char* v = std::getenv("MILP_DEBUG_TMIR_EXACT");
    return v && std::atoi(v) != 0;
  }();
  return on;
}

// MILP_MIR_BETA_EXACT (T-0900): the test override (-1: the environment), the counts, MILP_DEBUG_MIR_BETA_EXACT.
std::atomic<int> g_beta_exact_override{-1};
std::atomic<long long> g_beta_cuts{0}, g_beta_relaxed{0}, g_beta_made{0}, g_beta_dropped{0};
std::atomic<long long> g_beta_tcuts{0}, g_beta_tdecided{0}, g_beta_tmade{0}, g_beta_tuncovered{0};
bool mir_beta_exact_debug() {
  static const bool on = [] {
    const char* v = std::getenv("MILP_DEBUG_MIR_BETA_EXACT");
    return v && std::atoi(v) != 0;
  }();
  return on;
}

// MILP_MIR_RETRY (T-1068): the test override (-1: the environment), the counts.
std::atomic<int> g_retry_override{-1};
std::atomic<long long> g_retry_stop{-1};  // set_mir_retry_stop
constexpr int kRetryPercent = 5;          // its work per call: this part of the paths'
std::atomic<int> g_retry_percent{kRetryPercent};  // set_mir_retry_percent
std::mutex g_retry_mu;
MirRetryCounts g_retry_counts;
constexpr int kRetryRows = 2;           // rows that a path taken up again may add
constexpr int kRetryColumns = 3;        // columns looked at per row: at most two that have no row are passed over

class MirSeparator : public Separator {
 public:
  explicit MirSeparator(bool tableau = false, bool flowcover = true, bool mcf = false, bool cagg = false)
      : tableau_(tableau), use_flowcover_(flowcover), mcf_(mcf), cagg_(cagg) {}
  const char* name() const override { return cagg_ ? "cagg" : mcf_ ? "mcf" : tableau_ ? "tmir" : "mir"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_count_; }
  long long extra_work() const override { return retry_work_; }
  void note_module_yield(long long selected, long long binding) override;
  bool uses_tableau() const override { return tableau_; }
  bool uses_threads() const override { return !tableau_ && !mcf_ && !cagg_; }

 private:
  // Variables 0..n-1 are structurals, n + i is the logical of LP row i.
  // (Read from the call's copies lo_ / up_ / cls_, set up in separate(): the transformation of every
  // aggregation asks for each of its columns, and the logicals' bounds were calls into the LP.)
  double lower(Index j) const { return own_->lo_[j]; }
  double upper(Index j) const { return own_->up_[j]; }
  // Integer columns, and implied integers (MipProblem::implied_int) with integral bounds: some optimal
  // solution has them integral, so the c-MIR rounding may treat them as integers.
  bool is_int(Index j) const { return own_->cls_[j] == kClsInt; }
  // MILP_CUT_ROWTOL (cut.hpp): the logical of a problem row that integer points meet only within kCutRowTol may lie
  // that far beyond its bounds. The base then holds only up to T = kCutRowTol * sum |agg_j| over those logicals
  // (fixed or not); as a continuous term -s, s in [0, T], it moves the c-MIR cut by T / (1 - f0) (the divisor
  // cancels; the sign of each logical's own term does not matter, T bounds it either way) and the aggregated
  // knapsack's capacity by T. row_tol_: T of the current transformation.
  bool inexact(Index j) const {
    const Index i = j - n_;
    return j >= n_ && i < static_cast<Index>(own_->row_inexact_.size()) && own_->row_inexact_[i];
  }
  const bool rowtol_ = (cut_row_tol() & kRowTolMir) != 0;
  std::vector<char> row_inexact_;  // per problem row (rowtol_), in the call's owner
  double row_tol_ = 0.0;
  // MILP_CUT_ROWTOL=64 (counting only): T with the same rule, plus each cut row's logical times its row's carry (the
  // LP keeps the cuts tight), into Cut::tol (T / (1 - f0); the aggregated covers: re-checked at capacity b + T)
  // and nowhere else: row_tol_ stays 0, so efficacies, choices and sides are those without the switch.
  const bool carry_ = cut_row_carry();
  std::vector<double> row_carry_;  // per LP row (carry_), in the call's owner: kCutRowTol, a cut row's carry, or 0
  double carry_tol_ = 0.0;         // T of the current transformation (carry_)
  std::vector<double> kcoef2_;     // try_knapsack's cover at b + T (carry_)
  double carry_of(Index j) const {
    const Index i = j - n_;
    return j >= n_ && i < static_cast<Index>(own_->row_carry_.size()) ? own_->row_carry_[i] : 0.0;
  }
  bool is_int_column(Index j) const {
    const MipProblem& p = ctx_->p;
    if (p.is_int[j]) return true;
    return p.is_implied_int(j) && integral_bound(p.col_lb[j]) && integral_bound(p.col_ub[j]);
  }
  static bool integral_bound(double b) { return !is_finite(b) || b == std::round(b); }

  // Tries a c-MIR cut from the base inequality sum agg_j x_j <= b.
  bool try_cut(double b, Cut* cut);
  // Mode 1's runs, wins and runs skipped (mode1_params): this object's in the current call (a helper's: in its
  // current start, merged by the owner in start order).
  struct Mode1Count {
    long long runs = 0, wins = 0, skipped = 0;
    Mode1Count& operator+=(const Mode1Count& o) {
      runs += o.runs, wins += o.wins, skipped += o.skipped;
      return *this;
    }
  };
  Mode1Count m1_;
  // The owner's state over its calls (MILP_MIR_MODE1_ADAPT): mode 1 skipped in this call (helpers read the
  // owner's); paused, with the runs skipped since; the runs and wins counted, and the runs since the last decision.
  bool m1_skip_ = false, m1_paused_ = false;
  long long m1_pause_skipped_ = 0, m1_runs_ = 0, m1_wins_ = 0, m1_since_ = 0;
  // MILP_MIR_MODE1_ADAPT acts in this call (1: node separation, round 0; 2: the root cut loops too).
  bool mode1_adapts() const {
    const int a = mode1_params().adapt;
    return a == 2 || (a == 1 && ctx_->round <= 0);
  }
  // After a path separator's call: its counts into the totals (and the stats).
  void mode1_update(long long work, std::chrono::steady_clock::time_point t0);
  // Lifted knapsack cover from the aggregation sum agg_j x_j <= 0 (SCIP's knapsackcover on
  // aggregated rows): continuous terms are replaced by the (variable) bound that lets them be
  // dropped, non-binary integers bounded out, binaries complemented to positive weights.
  bool try_knapsack(Cut* cut, double b0 = 0.0);
  // Lifted simple generalized flow cover (Gu, Nemhauser & Savelsbergh 1999; as SCIP's cuts.c) from
  // the aggregation sum agg_j x_j <= 0: single-node flow relaxation over binary arc variables
  // (variable bounds of continuous columns, binaries of the row; other columns with simple bounds
  // and an arc fixed to 1), a flow cover by a greedy knapsack, sequence independent lifting.
  bool try_flowcover(Cut* cut);
  // Distance of continuous x_j from its closest bound (incl. variable bounds) and that bound.
  // sign > 0 (< 0): only simple bounds and VUBs (VLBs), sign 0: all.
  // Columns with several variable bounds keep the result per call (bd_slot_ / bd_cache_): it depends on
  // the LP point and the bounds only, and every aggregation of a path transforms the column again (swath3:
  // the variable bound lists were 6% of the tree time).
  double bound_distance(Index j, ContTerm* t, int sign = 0);
  double bound_distance_raw(Index j, ContTerm* t, int sign) const;
  // Builds cont_/ints_ for the base sum agg_j x_j <= b; returns beta's b part (nan on failure).
  // Mode 0: closest bound; mode 1: variable bounds only where the x' term is kept (c < 0).
  // A continuous column's term (bound, variable bound, x') depends on the LP point, the bounds and, in mode 1, the
  // sign of its coefficient only, all fixed in a call: it is built once per call and sign (build_term) and every
  // aggregation step of a path, and mode 1, only replays the ordered sums (b -= a * bound, icoef_) with the same
  // expressions in the same order, so the transformation is the same to the bit (pg: the whole aggregated row was
  // transformed again at every step, a quarter of the tree time). MILP_DEBUG_MIR_TERMS=1 (a diagnostic, off): every
  // transformation also runs transform_ref, the column-by-column version from before, and aborts on the first
  // difference (b, cont_, ints_, inz_ and icoef_, vb_skipped, the work count).
  double transform(double b, int mode, bool* vb_skipped);
  double transform_ref(double b, int mode, bool* vb_skipped);
  double transform_checked(double b, int mode, bool* vb_skipped);
  struct TermEntry;
  // term_slot_[j] on first use in a call: kTermInt, kTermFixed or a new entry of terms_.
  Index term_class(Index j);
  // Term t[s] of continuous column (or logical) j for bound sign s - 1 (s = 0: lower side only, 1: all, 2: upper
  // side only, as bound_distance's sign), c unset.
  void build_term(TermEntry& e, Index j, int s);
  static constexpr Index kTermNew = -1, kTermInt = -2, kTermFixed = -3;
  // Best c-MIR cut over divisors and complementations of the current transformation: best_cut_skip, with
  // MILP_MIR_SKIP=0 best_cut_ref, with MILP_MIR_SKIP_CHECK=1 both (best_cut_checked).
  double best_cut(double b, Cut* cut);
  // What a best_cut chose and did (the check mode's comparison and counts): the divisor and the efficacy after the
  // complementation trials (set there), whether the cut was built; evaluate calls without a cut, candidates
  // skipped by the bound, candidates outside evaluate's range not passed to it, whether a candidate was evaluated
  // (prepare_norm needed), whether the divisor pass was repeated.
  struct CutChoice {
    double eff = -1.0, delta = 0.0;
    bool built = false, norm = false, redo = false;
    long long evals = 0, skipped = 0, out = 0;
  };
  // Every candidate evaluated, in order (best_cut before T-0285).
  double best_cut_ref(double b, Cut* cut, CutChoice* ch = nullptr);
  // The same cut, divisor, complementation and work count without evaluating the candidates whose violation a bound
  // shows negative, and without prepare_norm when no candidate is left (T-0285; the argument is at the function).
  double best_cut_skip(double b, Cut* cut, CutChoice* ch = nullptr);
  double best_cut_checked(double b, Cut* cut);
  // The divisor candidates into deltas_; false if there is none.
  bool collect_deltas();
  // beta of the transformed base sum a'_j z_j + sum c_j x'_j <= beta for the current complementation.
  double beta_of(double b) const;
  // The complementation trials at best_delta and the cut (both versions of best_cut end here).
  double finish_cut(double b, double beta, double best_eff, double best_delta, Cut* cut, CutChoice* ch);
  // Efficacy of the cut for divisor delta; builds it into `cut` unless null (then only the efficacy,
  // in O(#terms) using the data from prepare_norm). below: MILP_CUT_FRAC_SAFE's second build (cut_frac.hpp).
  double evaluate(double delta, double beta, Cut* cut, bool below = false);
  const bool frac_safe_ = cut_frac_safe_enabled();
  double cleaned_efficacy(Cut c) const;
  // evaluate(delta, beta, nullptr) with the integer terms' quotients a / delta (floor and fraction, for both
  // complementations) cached by cache_quotients(delta): the complementation trials of best_cut keep delta
  // and change only beta, and the quotients were most of their cost (h80x6320d: ~700 terms per trial).
  // The same arithmetic, so the same efficacies.
  void cache_quotients(double delta);
  double evaluate_cached(double delta, double beta);
  // The x-space continuous part of every cut of the current transformation is V / (1 - f0) with
  // V = sum_{c_j < 0} c_j x'_j(x) (fixed); stores ||V||^2 and V on the integer columns.
  void prepare_norm();
  // Adds mult * (a_i x + s_i) to the aggregation.
  void add_row(Index i, double mult);
  void clear_agg();
  // agg_[j] = 0 for an exact elimination (the sum is discarded, so its largest term too: MILP_MIR_CANCEL).
  void zero_agg(Index j) {
    agg_[j] = 0.0;
    if (cancel_ > 0.0) ascale_[j] = 0.0;
  }
  // MILP_MIR_CANCEL (T-0352; see cancel_env): rel in this call (0: off); with it on, per variable the largest |term|
  // add_row summed into agg_ (ascale_, n + m entries, 0 where agg_ was set directly) and per integer column the
  // largest |term| transform summed into icoef_ (iscale_, valid where imark_ is set).
  double cancel_ = 0.0;
  std::vector<double> ascale_, iscale_;
  // Appends v * x_j to the cut, expanding logicals into structurals (rhs unchanged).
  void emit(Index j, double v, Cut* cut) const;
  // Path aggregation from row i0 (one side); appends at most one cut.
  void aggregate_path(Index i0, double sign, std::vector<Cut>& out, bool with_cuts = false, Index cut_len = 1 << 30);
  bool path_saw_long_ = false;  // the last path with cut rows passed over a tight cut row longer than its cap
  // MILP_MIR_DEPTH_YIELD=1 (T-0291, default off): a path is extended beyond depth d (rows added to its start row)
  // only while deeper aggregations yield cuts for their work. dano3_5 spent 72% of the paths' time beyond depth 6
  // for 2-10% of their cuts, mc11's and tr12-30's nodes 52-61% for 71-73% (T-0250): a fixed depth loses on one side.
  // Each separator keeps the work and the cuts of its paths by depth over its calls (dy_w_ / dy_c_: at the end of a
  // call, the old counts times dy_decay_ plus the call's rwork / rcuts). At the start of a call the cap is the
  // smallest d of dy_depths_ for which the cuts per work beyond d fall below dy_ratio_ times those up to d (with cuts
  // up to d and work beyond it in the counts); otherwise the full depth (the first call always). Every dy_probe_-th
  // start of a capped call (by its position in the call's start order) still runs to the full depth, its counts
  // beyond the cap taken dy_probe_ times, so the counts estimate a call at full depth and a cap is lifted when the
  // deep aggregations yield again. The cap and the counts change between calls only: the paths of a call do not
  // read each other's results, and separate_ordered keeps the sequential loop's cuts on any number of threads.
  // Knobs (diagnostics): MILP_MIR_DY_DEPTHS (comma list, default "6"), MILP_MIR_DY_RATIO (1/32),
  // MILP_MIR_DY_DECAY (0.5), MILP_MIR_DY_PROBE (8), MILP_MIR_DY_PHASE (where a cap may be set: 1 the root's
  // rounds, 2 the nodes, 3 both), MILP_MIR_DY_MINCALLS (the earlier calls a cap needs, 1). The paths of the cut
  // rows' second sweep (MILP_MIR_CUTROWS) are neither capped nor counted. T-0291's sweep (six models of T-0250,
  // one thread, seed 1): depths 3,6 or a ratio of 1/8 lost root bound on n5-3, tr12-30 and neos-4954672-berkel
  // (0.08-1.2% of the gap closed); depth 6 at 1/32 lost at most 0.003% on the six (berkel 0.27%, mean of 4 seeds)
  // for path work 0.905 and Work 0.840 on the six.
  bool dy_on_ = [] { const char* v = std::getenv("MILP_MIR_DEPTH_YIELD"); return v && *v && *v != '0'; }();
  int dy_phase_ = [] { const char* v = std::getenv("MILP_MIR_DY_PHASE"); return v ? std::atoi(v) : 3; }();
  int dy_min_calls_ = [] { const char* v = std::getenv("MILP_MIR_DY_MINCALLS"); return v ? std::max(1, std::atoi(v)) : 1; }();
  int dy_calls_ = 0;  // the calls counted into dy_w_ / dy_c_
  double dy_ratio_ = [] { const char* v = std::getenv("MILP_MIR_DY_RATIO"); return v ? std::atof(v) : 0.03125; }();
  double dy_decay_ = [] { const char* v = std::getenv("MILP_MIR_DY_DECAY"); return v ? std::atof(v) : 0.5; }();
  int dy_probe_ = [] { const char* v = std::getenv("MILP_MIR_DY_PROBE"); return v ? std::max(1, std::atoi(v)) : 8; }();
  std::vector<int> dy_depths_ = [] {
    const char* v = std::getenv("MILP_MIR_DY_DEPTHS");
    std::vector<int> d;
    for (const char* s = v ? v : "6"; *s;) {
      char* e = nullptr;
      const long k = std::strtol(s, &e, 10);
      if (e == s) break;
      if (k >= 0 && k < kDepthSlots - 1) d.push_back(static_cast<int>(k));
      s = *e == ',' ? e + 1 : e;
    }
    std::sort(d.begin(), d.end());
    return d;
  }();
  double dy_w_[kDepthSlots] = {}, dy_c_[kDepthSlots] = {};
  int depth_cap_ = mir_max_aggr();      // this call's cap (mir_max_aggr() without one)
  int path_cap_ = mir_max_aggr();       // the current path's (set_path_cap)
  int path_probe_cap_ = 1 << 30;        // the current path is a probe beyond this depth
  long long dy_probe_weight_ = 1;       // own_->dy_probe_ (helpers)
  DepthCounts call_depth_;              // this call's counts (the sequential loop's paths, and the merged starts)
  DepthCounts* depth_acc_ = nullptr;    // where the paths count (null: not counted)
  bool depth_time_ = false;             // MILP_MIR_DEPTH_STATS: the time per depth too
  long long tight_work_ = 0;            // work of tight lists in work_count_ (left out of the depth counts)
  int depth_id_ = -1;                   // MILP_MIR_DEPTH_STATS=2: this separator's number in the lines per call
  // The cap of start position s's paths in this call.
  void set_path_cap(size_t s) {
    const MirSeparator& o = *own_;
    const bool probe = o.depth_cap_ < mir_max_aggr() && s % static_cast<size_t>(o.dy_probe_) == 0;
    path_cap_ = probe ? mir_max_aggr() : o.depth_cap_;
    path_probe_cap_ = probe ? o.depth_cap_ : 1 << 30;
    dy_probe_weight_ = o.dy_probe_;
  }
  // The cap for a call from dy_w_ / dy_c_.
  int depth_choose() const;
  // The end of a call of the paths: the counts into dy_w_ / dy_c_ and the statistics.
  void depth_end_call(int round, long long t0, bool budget_hit);
  // Two-row aggregations through an integer column of the start row (MILP_MIR_PAIRS = 1: general integers,
  // 2: binaries too; default off). MILP_MIR_PAIRS_WORK: a cap on their work per call in units of nnz(A);
  // MILP_MIR_PAIRS_ROWS: partner rows tried per column.
  void aggregate_pairs(Index i0, double sign, std::vector<Cut>& out);
  int pair_mode_ = [] { const char* v = std::getenv("MILP_MIR_PAIRS"); return v ? std::atoi(v) : 0; }();
  double pair_work_ = [] { const char* v = std::getenv("MILP_MIR_PAIRS_WORK"); return v ? std::atof(v) : 4000.0; }();
  int pair_rows_ = [] { const char* v = std::getenv("MILP_MIR_PAIRS_ROWS"); return v ? std::atoi(v) : 1 << 30; }();
  double pair_budget_ = 0.0;
  long long pair_tried_ = 0, pair_found_ = 0;
  std::vector<std::pair<Index, double>> pair_cols_;
  std::vector<char> pair_done_;
  // A start row whose pairs gave no cut is passed over for 1, 3, 7, ... calls (roll3000: separation 3.85 ->
  // 1.35 s at the same bound); pair_good_: it gave one at its last try; pair_cursor_: where the last call's
  // turn through the other rows stopped.
  std::vector<int> pair_next_, pair_fail_;
  std::vector<char> pair_good_;
  int pair_call_ = 0;
  size_t pair_cursor_ = 0;
  // Work per call relative to the paths' (MILP_MIR_PAIRS_REL, in flat loops MILP_MIR_PAIRS_FLATREL). roll3000,
  // deterministic, three seeds, root bound / separation time: off 12430 / 0.47 s, 2: 12586 / 0.85 s, 5: 12598 /
  // 1.10 s, no limit 12601 / 1.44 s. supportcase33 (a flat loop): off -455.7 / 0.36 s, 1: -441.7 / 0.43 s,
  // 3: -443.5 / 0.52 s, 10: -439.8 / 0.54 s.
  double pair_rel_ = [] { const char* v = std::getenv("MILP_MIR_PAIRS_REL"); return v ? std::atof(v) : 5.0; }();
  double pair_flat_rel_ = [] { const char* v = std::getenv("MILP_MIR_PAIRS_FLATREL"); return v ? std::atof(v) : 1.0; }();
  // MILP_MIR_LONG = k (default 50; 0: off): pairs of tight covering rows, chosen on the LP point's support, at most k
  // of them aggregated in full per call (separate_long). Only on a model with a row that the paths leave out for its
  // length (MILP_MIR_LONG_ROW entries, default mir_row_len()); there each row of more than MILP_MIR_LONG_LEN entries
  // starts pairs. MILP_MIR_LONG_WORK: a cap on the work per call in units of nnz(A).
  void separate_long(std::vector<Cut>& out);
  void long_setup();
  int long_k_ = [] { const char* v = std::getenv("MILP_MIR_LONG"); return v ? std::atoi(v) : 50; }();
  double long_work_ = [] { const char* v = std::getenv("MILP_MIR_LONG_WORK"); return v ? std::atof(v) : 100.0; }();
  Index long_len_ = [] { const char* v = std::getenv("MILP_MIR_LONG_LEN"); return v ? static_cast<Index>(std::atoi(v)) : Index{20}; }();
  Index long_row_ = [] { const char* v = std::getenv("MILP_MIR_LONG_ROW"); return v ? static_cast<Index>(std::atoi(v)) : mir_row_len(); }();
  bool long_built_ = false, long_on_ = false;  // long_on_: the model has such a row
  std::vector<char> long_pack_;                // per problem row: a set-packing row (no part of a pair)
  std::vector<double> long_a_, long_z_;        // the pair in hand on the support: coefficients, distances to the bounds
  double long_rate(double len);                // its best efficacy there (0: none), for a row of len entries
  // MILP_MIR_RETRY (T-1068; SepaContext::mir_retry): the problem rows' paths that ended without a cut at a continuous
  // column without a row to eliminate it, with depth left, are kept (keep_path) and taken up again after the call's
  // other work (separate_retry). A path is its rows with their multipliers in path order and the column that each one
  // eliminated (-1: the start row's), so the replay builds the same aggregation to the bit.
  struct RetryStep {
    Index row;
    double mult;
    Index col;
  };
  struct RetryPath {
    size_t first, count;  // its steps
    Index blocked;        // the column it ended at
    int cap;              // the rows that may be added to the start row (path_cap_)
  };
  struct RetryLog {
    std::vector<RetryStep> steps;
    std::vector<RetryPath> paths;  // those with another column to try
    long long blocked = 0;         // all such paths
    long long work = 0;            // the scans for that column
    void clear() { steps.clear(), paths.clear(), blocked = work = 0; }
    // Puts o's paths behind these (o: empty afterwards).
    void take(RetryLog& o) {
      const size_t base = steps.size();
      steps.insert(steps.end(), o.steps.begin(), o.steps.end());
      for (RetryPath p : o.paths) p.first += base, paths.push_back(p);
      blocked += o.blocked, work += o.work;
      o.clear();
    }
  };
  RetryLog retry_;                 // this call's (the sequential loop's paths, and the merged starts)
  RetryLog* retry_log_ = nullptr;  // where the paths are kept (null: not kept)
  std::vector<RetryStep> steps_;   // the current path (retry_log_ set)
  long long retry_work_ = 0;       // the replay's work in work_count_ (extra_work)
  void keep_path(Index blocked, int cap);
  // Takes up this call's kept paths, in their order, on a helper's scratch state; path_work: the paths' work.
  void separate_retry(long long path_work, std::vector<Cut>& out);
  // The row that eliminates column j from the aggregation (the paths' choice; rbest -1: none) and its multiplier.
  void retry_row(Index j, Index* rbest, double* mbest);
  // The side b >= 0 with which sum agg_j x_j <= b holds for every point of the LP's rows and bounds: the rows in used_
  // times their multipliers are summed again error-free, and what agg_ differs from that sum (the rounding of its
  // terms, and what is left of the eliminated columns) is taken at the bound where it is largest. A column of the
  // aggregation without that bound has its coefficient moved by ulps to the side that needs the other one (*moved);
  // NaN when there is none (an eliminated column, a free one) or a product leaves the range of doubles.
  double cover_residuals(bool* moved);
  std::vector<ExactSum> rsum_;  // its sums, per column (zero between calls)
  // The elimination candidates of column j (tight_beg_ / tight_end_ / tight_k_); charge: its work now (else
  // tight_due_[j] is set: the first path that eliminates j pays it, see use_tight).
  void build_tight(Index j, bool charge = true);
  // Before a path eliminates column j: its list built and paid on first use. A helper of separate_ordered logs
  // j instead (tight_log_); the lists it reads were built ahead, and their work is paid in start order.
  void use_tight(Index j);
  void pay_tight(Index j) {
    const SparseMatrix& C = ctx_->lp.scaled_col_matrix();
    tight_due_[j] = 0;
    work_count_ += C.end(j) - C.begin(j);
    tight_work_ += C.end(j) - C.begin(j);
  }
  std::vector<char> tight_due_;          // per column: list built, work not paid yet (separate_ordered)
  std::vector<Index>* tight_log_ = nullptr;
  // The start rows in fixed chunks of kParChunk (MILP_MIR_PAR=1, root cut loops): the starts of a chunk
  // run independently, on SepaContext::threads threads (this separator and helpers with their own scratch
  // state), each with the work at the chunk's start plus its own for the integer elimination budget; their
  // cuts are merged in start order and the work budget is checked between chunks. The cuts depend on the
  // chunk size (MILP_MIR_PAR_CHUNK), not on the thread count.
  void separate_chunked(long long budget, Index max_starts, std::vector<Cut>& out);
  // The start rows s0 .. end - 1 with the same cuts and work count as the sequential loop, on
  // SepaContext::threads threads (root cut loops). Only after the integer elimination window (a path then
  // reads no work count; aggregate_path): each helper runs whole starts (both sides) with its own scratch
  // state, its work and the columns it eliminated kept per start. The results are then taken in start order
  // while the work before the start is below the budget, as the loop checks it; a tight list built ahead is
  // paid by the first start in that order that eliminates its column, where build_tight on first use would
  // have paid it (the budget is checked between starts only, so its place inside the start does not matter).
  // No start is begun once the finished starts' work alone reaches the budget: every later start lies behind
  // all of them.
  void separate_ordered(size_t s0, size_t end, long long budget, std::vector<Cut>& out);
  // The first `count` helpers (created as needed) ready for this call's paths.
  void prepare_helpers(int count);
  struct OrderedStart {
    std::vector<Cut> cuts;
    std::vector<Index> tight;  // columns eliminated (use_tight), in path order
    long long work = 0;        // the paths' work without the tight lists
    Mode1Count m1;             // the paths' mode-1 counts
    DepthCounts depth;         // the paths' depth counts (when counted)
    RetryLog retry;            // the paths kept for separate_retry (when kept)
  };
  std::vector<OrderedStart> ordered_;
  // Tableau rows of fractional basic integers as base equations (HiGHS' tableau separator): the row
  // of B^-1 [A I] is an exact identity over structurals and logicals, so with global bounds
  // the c-MIR / lifted cover cuts from it are globally valid even at a node.
  void separate_tableau(std::vector<Cut>& out);
  // MILP_TMIR_EXACT (T-0415; the reason at separate_tableau): the structural entries of the tableau row in tab_ /
  // tnz_ again as accurate dot products, taken when the LP's differ from them by more than the row can afford (amax:
  // max |t_j| over the row). Returns whether they were taken.
  bool exact_structurals(double amax);
  std::vector<double> thi_, tlo_;  // exact_structurals: the sums, high and low parts (zero between calls)
  // MILP_MIR_BETA_EXACT with MILP_TMIR_EXACT (T-0900; the reason at tableau_residuals): exact_structurals also keeps,
  // for each structural of the row, the exact sum minus the entry used (tres_, with the bound tres_err_ on its own
  // rounding; tabs_ / tcnt_: the magnitudes and count of the errors that tlo_ sums) over tres_nz_ (zero between rows);
  // tsign_ the base's sign (separate_tableau's). tres_on_: beta_error takes them (round_cut's, while tround_);
  // tres_open_: the last beta_error found one on a column without the bound that matters; tres_decided_: the last cut
  // built was relaxed for them (round_cut would have kept it without them, or their part exceeds its margin).
  std::vector<double> tres_, tres_err_, tabs_;
  std::vector<int> tcnt_;
  std::vector<Index> tres_nz_;
  double tsign_ = 1.0;
  bool tres_on_ = false, tres_open_ = false, tres_decided_ = false;
  bool tableau_residuals(ExactSum& bs, double* dres);
  // MILP_TMIR_DROPVAL=2 (T-0763), in separate_tableau only. open_exact_: exact_structurals replaces the LP's entry of a
  // column with an infinite bound where it is off by more than kOpenEntryErr of the exact one (open_entry), and
  // open_changed_ says that it did in this row. keep_int_: the base row holds an integer column's tiny entry that the
  // other rule leaves out, so evaluate takes the fractions from their safe side whatever MILP_CUT_FRAC_SAFE is.
  static constexpr double kOpenEntryErr = 0x1p-20;
  bool open_exact_ = false, open_changed_ = false, keep_int_ = false;
  double open_entry(Index j) const;
  // MILP_TMIR_EXACT: the cut's own rounding (evaluate with a cut, in separate_tableau only). round_side_: the side's
  // terms; base_sum_: the terms separate_tableau moved to the base's side; chi_ / clo_ / cabs_ / csum_ / ccnt_ over
  // cnz_: per column of the cut, its terms' sum in the order of the cut's entries (high part), the sum's error (the
  // products' and the sums'), those errors' magnitudes, the terms' magnitudes and count (zero between calls).
  bool tround_ = false;
  ExactSum round_side_, base_sum_;
  std::vector<double> chi_, clo_, cabs_, csum_;
  std::vector<int> ccnt_;
  std::vector<Index> cnz_;
  void round_coef(Index k, double v, double ev);
  void round_emit(Index j, double v);
  // The side's relaxation that covers the cut's rounding (0: the cut stays as computed, NaN: it is not covered and
  // dropped); rewrites the cut when it relaxes. rhs0: the cut's side as computed.
  double round_cut(double delta, double f0, double fl, double rhs0, Cut* cut);
  // round_cut's steps (1)-(2): adds to bs (holding the base's side) the terms that transform moved to the side and
  // -delta (fl + f0), so that bs sums d = beta_e - delta (fl + f0); dint: the bound on what the integers' summed
  // coefficients lose over their boxes (variable bounds only). False: not covered (not transform's terms, or a bound
  // dint needs is infinite). pos_: its scratch, -1 between calls.
  bool beta_error(ExactSum& bs, double delta, double f0, double fl, double* dint);
  std::vector<Index> pos_;
  // MILP_MIR_BETA_EXACT (T-0900; the reason at beta_cover): bexact_ for this call (not in separate_tableau's cuts while
  // tround_), b0_ the side that try_cut was given, beta_relaxed_ whether the last cut built had its side relaxed.
  // beta_cover: the side's relaxation for beta's rounding (0: the cut stays as computed, NaN: dropped); cmax: max |coef|
  // over the cut's columns that are not fixed.
  bool bexact_ = false, beta_relaxed_ = false;
  double b0_ = 0.0;
  double beta_cover(double delta, double f0, double fl, double cmax, Cut* cut);
  // Network cut-sets (as SCIP's mcf separator): for node sets S of the detected multi-commodity flow
  // network, the flow conservation rows of S (commodities with net demand into / supply out of S at the
  // LP point) plus the capacity rows of the arcs whose flow they leave with a negative coefficient; c-MIR
  // and the aggregated knapsack cover on that base. Sets: single nodes and the components formed while
  // contracting arcs in the order of decreasing capacity slack, then increasing capacity dual (so that
  // the cut arcs are the tight, expensive ones).
  void separate_mcf(std::vector<Cut>& out);
  // MILP_MCF_MODULES (T-0977): after the sets above, the bases that McfModuleSearch finds from them, each rounded with
  // its own divisor (forced_delta_; origin "mcfmod").
  void separate_mcf_modules(const std::vector<Index>& set_start, const std::vector<Index>& set_nodes, long long budget,
                            std::vector<Cut>& out);
  // MILP_CANCEL_AGG ("cagg"; cuts/cancel_agg.hpp): c-MIR and the aggregated knapsack covers on the row sums in which the
  // continuous columns cancel, detected once per object, the tightest at the LP point first.
  void separate_cancel_agg(std::vector<Cut>& out);
  bool tableau_ = false, use_flowcover_ = true, mcf_ = false, cagg_ = false;
  std::vector<CancelAggRow> cagg_rows_;
  bool cagg_built_ = false;
  long long cagg_detect_work_ = 0;  // charged to the first call that separates
  int cagg_idle_ = 0;               // calls in a row without a cut, and their work
  long long cagg_idle_work_ = 0;
  bool cagg_stopped_ = false;
  McfNetwork net_;
  bool net_built_ = false;
  std::unique_ptr<McfModuleSearch> mcf_search_;  // of net_
  std::vector<McfModuleSearch::Base> mcf_bases_;
  McfYield mcf_yield_;       // MILP_MCF_YIELD_STOP: fed by note_module_yield alone
  bool mcf_ran_ = false;     // the last call ran the module search
  double forced_delta_ = 0.0;  // > 0: collect_deltas gives this divisor alone
  std::vector<double> tab_;
  std::vector<Index> tnz_;

  const SepaContext* ctx_ = nullptr;
  long long work_count_ = 0;
  long long int_budget_ = 0;  // integer path steps only while work_count_ is below this (per call)
  double int_work_per_nnz_ = [] { const char* v = std::getenv("MILP_MIR_INTAGG_WORK"); return v ? std::atof(v) : 20.0; }();
  Index n_ = 0;
  std::vector<double> agg_, icoef_, dense_;
  std::vector<Index> nz_, inz_, used_;
  std::vector<char> mark_, imark_, row_int_;  // row_int_: problem row has an integer column
  std::vector<char> row_used_;                // problem row is in the current path
  // MILP_MIR_CUTROWS (default 0: off): the LP's cut rows take part in the aggregations. Bit 1: as rows added to
  // a path; bit 2: as start rows too; bit 4: in node separation as well (root cut loops only otherwise). The
  // paths over the problem rows run first and unchanged; a second sweep (with at most the first one's work)
  // repeats the paths that met a tight cut row with those rows allowed, and tries for cuts from the first cut
  // row on (replacing the problem rows' path by it lost as much as it gained: exp-1-500-5-5's root bound 65887,
  // the optimum, -> 54658, app1-1 -4.0 -> -6.3, against istanbul-no-cutoff 110.9 -> 135.3, timtab1 539581 ->
  // 551388). The
  // (l, S) inequalities of lot sizing are c-MIR cuts of a flow balance row plus the cut of the periods after
  // it (s_t + d y_t+1 >= d, eliminating the stock s_t), one period per round; from model rows alone the path
  // over the balance rows gives s_t-1 + D y_t + D y_t+1 >= D only (b1c1s1: c-MIR alone 15313, with
  // the cut rows too 19955; optimum 24544.25).
  int cut_rows_ = [] { const char* v = std::getenv("MILP_MIR_CUTROWS"); return v ? std::atoi(v) : 0; }();
  Index mrows_ = 0;  // rows that may be aggregated: the problem's, or all LP rows (cut_rows_)
  std::vector<char> cut_cand_;  // per start row: bit 1 / 2: the path of the upper / lower side met a tight cut row
  std::vector<std::pair<double, Index>> starts_;  // start rows of the paths, best first
  std::vector<double> row_dist_;              // distance of a problem row's logical from its bounds
  std::vector<double> row_dual_;              // |LP dual| of a problem row, relative to ||c|| (path row choice)
  bool dual_choice_ = [] { const char* v = std::getenv("MILP_MIR_DUALROW"); return !(v && *v == '0'); }();
  // Per column (built on first use in a call): positions k in its column of the problem rows whose
  // logical is within kTightDist of a bound, the only candidates for path elimination (app1-1 has
  // continuous columns in 1225 rows, scanned at every aggregation step otherwise).
  // A candidate carries what the row choice reads (its row, the model's coefficient, the row's distance, dual
  // score and integer flag), so the choice walks one array; rows it would always skip (longer than the limit,
  // variable bound rows) are left out when the list is built.
  struct TightRow {
    Index r;
    double val, dist, ds;
    char has_int;
    Index len;  // entries of the row
  };
  std::vector<Index> tight_beg_, tight_end_;
  std::vector<TightRow> tight_;
  // The path step's row choice without the walk over the whole list (tight_choice; T-0619: CMS750_4 under
  // MILP_AGG_ROUND=2 has columns with about 200 tight rows, nearly all at their bound, each walked at every step
  // that eliminates the column). Per column, positions in tight_ (built with the list): its rows with dist > 0 in
  // list order (their slack depends on the multiplier), then of its rows with dist == 0 (slack 0 whatever the
  // multiplier) the first kTightTop of each group by has_int (0: no integer column, 1: one) in the walk's order of
  // preference, ds descending and then list order.
  struct TightFast {
    Index beg = 0;           // in tight_pos_: npos rows with dist > 0, then top[0] and top[1] rows with dist == 0
    Index npos = 0;
    Index top[2] = {0, 0};
    Index size[2] = {0, 0};  // the column's rows with dist == 0 in each group
    double vmin = 0.0;       // the least |val| of those rows
    bool ok = false;         // usable: no cut rows, no NaN dist or ds, every dist == 0 row's val finite and nonzero
  };
  static constexpr Index kTightTop = 16;  // > the rows of a path (kMaxAggr + 1): a whole top used is rare
  std::vector<TightFast> tight_fast_;
  std::vector<Index> tight_pos_;
  void build_tight_fast(Index j, bool by_dual);
  // The row the walk over jbest's list in aggregate_path chooses, and its multiplier (rbest -1: none), from
  // tight_fast_; false when it cannot tell (the walk decides).
  bool tight_choice(Index j, double aj, bool prefer_int, Index* rbest, double* mbest) const;
  struct BdEntry {
    ContTerm t[3];
    double d[3];
    const VarBound* kvb[2];
    double kbest[2];
    unsigned char have = 0;  // bits 0-2: t / d by sign + 1; bits 3-4: the knapsack's choice by side
  };
  // Per variable of the call: integer (see is_int_column), continuous with at least kBdCacheMin variable
  // bounds (bound distances kept in bd_cache_), other continuous (logicals too).
  enum : char { kClsCont = 0, kClsInt = 1, kClsVb = 2 };
  std::vector<char> cls_;
  std::vector<double> lo_, up_;
  std::vector<Index> bd_slot_;  // per column: its entry of bd_cache_ in this call, or -1
  std::vector<BdEntry> bd_cache_;
  static constexpr size_t kBdCacheMin = 1;  // variable bounds of a column from which the result is kept
  // Per call: the terms of build_term by sign (x' after the max with 0); have bits 0-2: t[s] built, bits 3-5: no
  // finite bound for sign s.
  struct TermEntry {
    unsigned char have = 0;
    ContTerm t[3];
  };
  // Per variable (structurals and logicals) in this call: kTermNew (not seen), kTermInt (an integer column),
  // kTermFixed (lower == upper) or its entry of terms_.
  std::vector<Index> term_slot_;
  std::vector<TermEntry> terms_;
  bool term_check_ = [] { const char* v = std::getenv("MILP_DEBUG_MIR_TERMS"); return v && *v && *v != '0'; }();
  // MILP_MIR_SKIP (T-0285; default on, 0: off, every candidate evaluated as before, for paired timings): best_cut
  // skips the candidates a bound on the violation excludes (best_cut_skip). MILP_MIR_SKIP_CHECK=1 (a diagnostic,
  // off): every best_cut runs best_cut_ref too, every skipped candidate is also evaluated, and the run aborts on a
  // skipped candidate with efficacy > 0 or on any difference (efficacy, divisor, complementation, cut, work count);
  // the counts are printed on stderr at exit.
  bool skip_ = [] { const char* v = std::getenv("MILP_MIR_SKIP"); return !(v && *v == '0'); }();
  bool skip_check_ = [] { const char* v = std::getenv("MILP_MIR_SKIP_CHECK"); return v && *v && *v != '0'; }();
  // MILP_MIR_KNAP_EXIT (T-0297; default on, 0: off, for paired timings): try_knapsack returns, after its work charge,
  // when knap_few_binaries finds fewer than two binaries that could enter the knapsack (n5-3: about a tenth of the
  // c-MIR path separator's time went into walks that ended with fewer than two). MILP_MIR_KNAP_EXIT_CHECK=1 (a
  // diagnostic, off): the walk runs anyway and the run aborts when it reaches two knapsack items after the scan said
  // it could not; the counts are printed on stderr at exit.
  bool knap_exit_ = [] { const char* v = std::getenv("MILP_MIR_KNAP_EXIT"); return !(v && *v == '0'); }();
  bool knap_exit_check_ = [] { const char* v = std::getenv("MILP_MIR_KNAP_EXIT_CHECK"); return v && *v && *v != '0'; }();
  // True when the aggregation has fewer than two binaries that try_knapsack's walk could put into the knapsack.
  bool knap_few_binaries() const;
  // MILP_MIR_SKIP_REPEAT (T-0296; default 0: off): a path aggregation built before in the same call (the same rows
  // with the same signs of their multipliers, the same eliminated columns, the same with_cuts) is not tried for
  // cuts again. T-0292: the tries on such repeats took 4.5-31% of the separator's time (tr12-30 26-31%), and
  // their cuts had almost all been found before in the call. Not the same cuts: a repeat is built in another
  // order, so its sums (and cuts) differ in the last bits. Bits: 1 skips the tries and goes on with the path;
  // 2 ends the path there instead; 4: in the root cut loops too (node separation only otherwise), where the
  // start rows then run on one thread (separate_ordered's helpers cannot know the starts before theirs);
  // 8: the key without the eliminated columns (rows and signs only: pg's nodes then skip aggregations that are
  // new, with other multipliers, and lose 3% of their cuts).
  int repeat_mode_ = [] { const char* v = std::getenv("MILP_MIR_SKIP_REPEAT"); return v ? std::atoi(v) : 0; }();
  bool repeat_on_ = false;               // in this call
  long long repeats_ = 0;                // repeats met in this call (added to g_repeats at its end)
  std::vector<std::uint64_t> seen_;      // keys of this call's aggregations (open addressing, 0: empty)
  std::vector<std::uint32_t> seen_used_; // slots taken (clear_seen)
  // True if `key` (nonzero) was there already; otherwise it is added.
  bool seen_insert(std::uint64_t key);
  void clear_seen() {
    for (std::uint32_t i : seen_used_) seen_[i] = 0;
    seen_used_.clear();
  }
  std::vector<ContTerm> cont_;
  std::vector<IntTerm> ints_;
  // MILP_MIR_CANCEL: the integer columns transform relaxed away (in inz_, not in ints_): b has - a bnd for each, which
  // round_cut takes again (T-0415's exact beta).
  struct RelaxedTerm {
    Index j;
    double a, bnd;
  };
  std::vector<RelaxedTerm> relaxed_;
  std::vector<double> deltas_;
  struct Quot {
    double fl[2], fq[2];  // floor and fraction of a / delta, [1]: complemented (-a / delta)
  };
  std::vector<Quot> quot_;
  std::vector<double> kw_, kz_, kcoef_;
  std::vector<Index> kj_;
  std::vector<char> kcomp_;
  bool knapsack_ = true, flowcover_ = true;
  double last_eff_ = -1.0;  // efficacy of the last c-MIR / flow cover attempt
  // A flow cover replaces the c-MIR cut of an aggregation only if its efficacy is fc_win_ times higher
  // (MILP_FC_WIN; default never: flow covers only where c-MIR finds nothing, see aggregate_path).
  double fc_win_ = 1e30;
  // Path aggregation eliminates integer columns when no continuous one is left (MILP_MIR_INTAGG=0: off).
  bool int_elim_ = [] { const char* v = std::getenv("MILP_MIR_INTAGG"); return !(v && *v == '0'); }();
  double int_elim_min_ = [] { const char* v = std::getenv("MILP_MIR_INTAGG_MIN"); return v ? std::atof(v) : 1e-6; }();
  int int_elim_max_ = [] { const char* v = std::getenv("MILP_MIR_INTAGG_MAX"); return v ? std::atoi(v) : 1000; }();
  // Only general integers are eliminated (MILP_MIR_INTAGG_GENERAL=0: binaries too; rococoC10 / ns1830653 roots
  // gain from binaries, but mas76 / piperout-08 trees were 1.2-1.7x slower with the extra cuts).
  bool int_elim_general_ = [] { const char* v = std::getenv("MILP_MIR_INTAGG_GENERAL"); return !(v && *v == '0'); }();
  struct SnfVar {
    int sign;          // +1: N1 (inflow), -1: N2 (outflow)
    double u;          // capacity: 0 <= y' <= u x
    double xb;         // LP value of the arc binary (1 without one)
    Index bin;         // arc binary (-1: fixed to 1)
    Index cont;        // non-binary column (or logical) of y' (-1: none)
    double cb, cc, k;  // y' = cc x_cont + cb x_bin + k
    int status;        // +1 in the cover, -1 not
  };
  std::vector<SnfVar> snf_;
  std::vector<Index> fc_items_, fc_nonbin_, fc_used_list_;
  std::vector<char> fc_used_;
  std::vector<double> fc_m_, fc_M_;
  std::vector<double> row_minact_, row_maxact_;  // activity range of the problem rows (global bounds)
  Cut cand_, vbuf_;
  double vnorm2_ = 0.0;
  // separate_chunked (opt-in until an A/B: the cuts change with the chunk granularity).
  bool par_ = [] { const char* v = std::getenv("MILP_MIR_PAR"); return v && *v && *v != '0'; }();
  // The separator whose setup (row_dist_, row_dual_, row_int_, tight_*, row_minact_ / row_maxact_) the paths
  // read: this one, or for a helper of separate_chunked / separate_ordered the one it works for.
  const MirSeparator* own_ = this;
  std::vector<std::unique_ptr<MirSeparator>> helpers_;
  std::unique_ptr<WorkerPool> pool_;
  std::vector<std::vector<Cut>> chunk_cuts_;  // per start of the chunk
  std::vector<long long> chunk_work_;
  std::vector<Mode1Count> chunk_m1_;
  std::vector<DepthCounts> chunk_depth_;
  std::vector<RetryLog> chunk_retry_;
};

int MirSeparator::depth_choose() const {
  const int top = std::min(mir_max_aggr(), kDepthSlots - 1);
  double wsum = 0.0, csum = 0.0;
  for (int k = 0; k <= top; ++k) wsum += dy_w_[k], csum += dy_c_[k];
  double wu = 0.0, cu = 0.0;  // up to d
  int k = 0;
  for (int d : dy_depths_) {
    if (d >= top) break;
    for (; k <= d; ++k) wu += dy_w_[k], cu += dy_c_[k];
    const double wb = wsum - wu, cb = csum - cu;  // beyond d
    if (cu > 0.0 && wb > 0.0 && cb * wu < dy_ratio_ * cu * wb) return d;
  }
  return mir_max_aggr();
}

void MirSeparator::depth_end_call(int round, long long t0, bool budget_hit) {
  if (depth_acc_ == nullptr) return;
  depth_acc_ = nullptr;
  if (dy_on_) {
    for (int k = 0; k < kDepthSlots; ++k) {
      dy_w_[k] = dy_decay_ * dy_w_[k] + static_cast<double>(call_depth_.rwork[k]);
      dy_c_[k] = dy_decay_ * dy_c_[k] + static_cast<double>(call_depth_.rcuts[k]);
    }
    ++dy_calls_;
  }
  const int level = depth_stats_level();
  if (level <= 0) return;
  const long long ns = now_ns() - t0;
  const int q = round > 0 ? 0 : 1;
  if (level >= 2) {
    std::string line;
    char buf[64];
    // A line per call: the separator (a number per separator object in the process), phase and round, the cap,
    // whether the work budget ended the call; per depth: tries/work/cuts/microseconds.
    static std::atomic<int> next_id{0};
    if (depth_id_ < 0) depth_id_ = next_id.fetch_add(1);
    std::snprintf(buf, sizeof buf, "MIRDEPTH call s%d %s r%d cap %d budget %d:", depth_id_, q ? "node" : "root", round, depth_cap_,
                  budget_hit ? 1 : 0);
    line += buf;
    for (int k = 0; k < kDepthSlots; ++k) {
      if (call_depth_.tries[k] == 0 && call_depth_.work[k] == 0) continue;
      std::snprintf(buf, sizeof buf, " %d:%lld/%lld/%lld/%lld", k, call_depth_.tries[k], call_depth_.work[k], call_depth_.cuts[k],
                    call_depth_.ns[k] / 1000);
      line += buf;
    }
    std::fprintf(stderr, "%s\n", line.c_str());
  }
  DepthStats& s = depth_stats();
  std::lock_guard<std::mutex> lk(s.mu);
  DepthStats::Phase& ph = s.ph[q];
  ++ph.calls;
  ph.capped += depth_cap_ < mir_max_aggr();
  ph.budget += budget_hit;
  ph.ns += ns;
  ph.work += work_count_;
  ++ph.caps[std::clamp(depth_cap_, 0, kDepthSlots)];
  ph.d.add(call_depth_);
}

double MirSeparator::bound_distance(Index j, ContTerm* t, int sign) {
  if (own_->cls_[j] != kClsVb) return bound_distance_raw(j, t, sign);
  if (bd_slot_[j] < 0) bd_slot_[j] = static_cast<Index>(bd_cache_.size()), bd_cache_.emplace_back();
  BdEntry& e = bd_cache_[bd_slot_[j]];
  const int s = sign < 0 ? 0 : sign > 0 ? 2 : 1;
  if (!(e.have >> s & 1)) {
    e.d[s] = bound_distance_raw(j, &e.t[s], sign);
    if (!is_finite(e.d[s])) e.t[s] = ContTerm{j, BoundKind::Lower, 0.0, -1, 0.0, 0.0, 0.0};  // never read
    e.have = static_cast<unsigned char>(e.have | 1 << s);
  }
  *t = e.t[s];
  return e.d[s];
}

double MirSeparator::bound_distance_raw(Index j, ContTerm* t, int sign) const {
  const double* xv = ctx_->x;
  const double x = xv[j];
  double best = kInf, best_key = kInf;
  auto consider = [&](double dist, BoundKind kind, double bound, Index y, double vc) {
    // Prefer variable bounds on near ties: they carry the integer structure.
    const bool vb = kind == BoundKind::VarLower || kind == BoundKind::VarUpper;
    const double key = vb ? dist - 1e-6 : dist;
    if (key < best_key) {
      best_key = key;
      best = std::max(dist, 0.0);
      *t = ContTerm{j, kind, bound, y, vc, 0.0, 0.0};
    }
  };
  if (j < n_ && sign <= 0) {
    for (const VarBound& vb : ctx_->data.vlb[j]) {
      consider(x - (vb.constant + vb.coef * xv[vb.y]), BoundKind::VarLower, vb.constant, vb.y, vb.coef);
    }
  }
  if (j < n_ && sign >= 0) {
    for (const VarBound& vb : ctx_->data.vub[j]) {
      consider(vb.constant + vb.coef * xv[vb.y] - x, BoundKind::VarUpper, vb.constant, vb.y, vb.coef);
    }
  }
  const double l = lower(j), u = upper(j);
  if (is_finite(l)) consider(x - l, BoundKind::Lower, l, -1, 0.0);
  if (is_finite(u)) consider(u - x, BoundKind::Upper, u, -1, 0.0);
  return best;
}

void MirSeparator::add_row(Index i, double mult) {
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();  // entry * us: the model's coefficient, exactly
  const double us = ctx_->lp.row_unscale(i);
  auto add = [&](Index j, double v) {
    if (!mark_[j]) mark_[j] = 1, nz_.push_back(j);
    agg_[j] += v;
  };
  if (cancel_ > 0.0) {  // MILP_MIR_CANCEL: the largest term per variable too
    double* as = ascale_.data();
    auto add_s = [&](Index j, double v) {
      add(j, v);
      as[j] = std::max(as[j], std::abs(v));
    };
    for (Index k = R.begin(i); k < R.end(i); ++k) add_s(R.index[k], mult * (R.value[k] * us));
    add_s(n_ + i, mult);
  } else {
    for (Index k = R.begin(i); k < R.end(i); ++k) add(R.index[k], mult * (R.value[k] * us));
    add(n_ + i, mult);
  }
  work_count_ += R.end(i) - R.begin(i);
}

void MirSeparator::clear_agg() {
  for (Index j : nz_) agg_[j] = 0.0, mark_[j] = 0;
  if (cancel_ > 0.0) {
    for (Index j : nz_) ascale_[j] = 0.0;
  }
  nz_.clear();
}

void MirSeparator::emit(Index j, double v, Cut* cut) const {
  if (j < n_) {
    cut->idx.push_back(j), cut->val.push_back(v);
    return;
  }
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();
  const Index i = j - n_;
  const double us = ctx_->lp.row_unscale(i);
  for (Index k = R.begin(i); k < R.end(i); ++k) cut->idx.push_back(R.index[k]), cut->val.push_back(-v * (R.value[k] * us));
}

// MIR cut for divisor delta over the current cont_/ints_ transformation, written
// to `cut` (mapped back to x space). Returns its efficacy in x space (-1 if not
// applicable): after variable bound substitution the transformed-space norm is
// meaningless (with x <= 3950 y the cut x <= 2 y + ... has terms 3950 y - 3950 y').
void MirSeparator::cache_quotients(double delta) {
  quot_.resize(ints_.size());
  for (size_t k = 0; k < ints_.size(); ++k) {
    for (int c = 0; c < 2; ++c) {
      const double q = (c ? -ints_[k].a : ints_[k].a) / delta;
      quot_[k].fl[c] = std::floor(q);
      quot_[k].fq[c] = q - quot_[k].fl[c];
    }
  }
}

double MirSeparator::evaluate_cached(double delta, double beta) {
  const double bd = beta / delta;
  if (std::abs(bd) > 1e8) return -1.0;
  const double f0 = bd - std::floor(bd);
  if (f0 < 1e-4 || f0 > 0.999) return -1.0;
  const double rhs = delta * std::floor(bd);
  double act = 0.0;
  const double s = 1.0 / (1.0 - f0);
  double norm = s * s * vnorm2_;
  for (size_t k = 0; k < ints_.size(); ++k) {
    const IntTerm& t = ints_[k];
    const int c = t.comp ? 1 : 0;
    const double g = delta * (quot_[k].fl[c] + std::max(0.0, quot_[k].fq[c] - f0) / (1.0 - f0));
    if (g == 0.0) continue;
    act += g * (t.comp ? t.u - t.x : t.x - t.l);
    const double gx = t.comp ? -g : g, sv = s * t.v;
    norm += (gx + sv) * (gx + sv) - sv * sv;
  }
  for (const ContTerm& t : cont_) {
    if (t.c < 0) act += t.c * s * t.xs;
  }
  work_count_ += static_cast<long long>(ints_.size() + cont_.size());
  if (norm <= 1e-12) return -1.0;
  if (row_tol_ > 0.0) return (act - rhs - row_tol_ * s) / std::sqrt(norm);
  return (act - rhs) / std::sqrt(norm);
}

// MILP_CUT_FRAC_SAFE (cut_frac.hpp): while the cut is built, floss adds up what the integer terms' coefficients as
// computed can lie above the exact function's, times each term's range (z in [0, u - l]), and what the side lacks
// (for a tableau row's cut round_cut has that in rho). Over its share of clean_cut's margin the cut is built again
// (below) from mir_coef_below's coefficients and with the side's loss added.
double MirSeparator::evaluate(double delta, double beta, Cut* cut, bool below) {
  const double bd = beta / delta;
  if (std::abs(bd) > 1e8) return -1.0;
  const double f0 = bd - std::floor(bd);
  if (f0 < 1e-4 || f0 > 0.999) return -1.0;
  const double rhs = delta * std::floor(bd);
  double act = 0.0;
  if (!cut) {
    const double s = 1.0 / (1.0 - f0);
    double norm = s * s * vnorm2_;
    for (const IntTerm& t : ints_) {
      const double a = t.comp ? -t.a : t.a;
      const double q = a / delta;
      const double fq = q - std::floor(q);
      const double g = delta * (std::floor(q) + std::max(0.0, fq - f0) / (1.0 - f0));
      if (g == 0.0) continue;
      act += g * (t.comp ? t.u - t.x : t.x - t.l);
      const double gx = t.comp ? -g : g, sv = s * t.v;
      norm += (gx + sv) * (gx + sv) - sv * sv;
    }
    for (const ContTerm& t : cont_) {
      if (t.c < 0) act += t.c * s * t.xs;
    }
    work_count_ += static_cast<long long>(ints_.size() + cont_.size());
    if (norm <= 1e-12) return -1.0;
    if (row_tol_ > 0.0) return (act - rhs - row_tol_ * s) / std::sqrt(norm);
    return (act - rhs) / std::sqrt(norm);
  }
  cut->idx.clear();
  cut->val.clear();
  cut->rhs = rhs;
  // MILP_TMIR_EXACT: the side's terms and the coefficients' again, with their errors (round_cut).
  const bool tr = tround_;
  if (tr) {
    round_side_ = ExactSum{};
    round_side_.prod(delta, std::floor(bd));
  }
  const bool safe = frac_safe_ || keep_int_;
  const bool check = safe && !below;
  const double sloss = safe && !tr ? mir_side_loss(beta, delta, std::floor(bd), f0) : 0.0;
  double floss = sloss;
  bool lost = false;  // a coefficient is off by more than its last bits
  for (const IntTerm& t : ints_) {
    const double a = t.comp ? -t.a : t.a;
    const double q = a / delta;
    const double fq = q - std::floor(q);
    double g = delta * (std::floor(q) + std::max(0.0, fq - f0) / (1.0 - f0));
    if (below) {
      g = mir_coef_below(a, delta, f0);
    } else if (check) {
      const double e = g - mir_coef_below(a, delta, f0);
      if (e > 0.0) {
        const bool more = e > kCutFracUlps * std::abs(g);
        lost |= more;
        if (is_finite(t.l) && is_finite(t.u)) {
          floss += e * (t.u - t.l);
        } else if (more) {
          floss = kInf;
        }
      }
    }
    if (g == 0.0) continue;
    act += g * (t.comp ? t.u - t.x : t.x - t.l);
    if (t.comp) {  // z = u - x
      cut->idx.push_back(t.j), cut->val.push_back(-g);
      cut->rhs -= g * t.u;
      if (tr) round_coef(t.j, -g, 0.0), round_side_.prod(-g, t.u);
    } else {  // z = x - l
      cut->idx.push_back(t.j), cut->val.push_back(g);
      cut->rhs += g * t.l;
      if (tr) round_coef(t.j, g, 0.0), round_side_.prod(g, t.l);
    }
  }
  for (const ContTerm& t : cont_) {
    if (t.c >= 0) continue;
    const double h = t.c / (1.0 - f0);
    act += h * t.xs;
    switch (t.kind) {
      case BoundKind::Lower:  // x' = x - l
        emit(t.j, h, cut);
        cut->rhs += h * t.bound;
        if (tr) round_emit(t.j, h), round_side_.prod(h, t.bound);
        break;
      case BoundKind::Upper:  // x' = u - x
        emit(t.j, -h, cut);
        cut->rhs -= h * t.bound;
        if (tr) round_emit(t.j, -h), round_side_.prod(-h, t.bound);
        break;
      case BoundKind::VarLower:  // x' = x - d - c y
        emit(t.j, h, cut);
        cut->idx.push_back(t.y), cut->val.push_back(-h * t.vcoef);
        cut->rhs += h * t.bound;
        if (tr) {
          round_emit(t.j, h), round_side_.prod(h, t.bound);
          const double v = -h * t.vcoef;
          round_coef(t.y, v, std::fma(-h, t.vcoef, -v));
        }
        break;
      case BoundKind::VarUpper:  // x' = d + c y - x
        emit(t.j, -h, cut);
        cut->idx.push_back(t.y), cut->val.push_back(h * t.vcoef);
        cut->rhs -= h * t.bound;
        if (tr) {
          round_emit(t.j, -h), round_side_.prod(-h, t.bound);
          const double v = h * t.vcoef;
          round_coef(t.y, v, std::fma(h, t.vcoef, -v));
        }
        break;
    }
  }
  work_count_ += static_cast<long long>(cut->idx.size()) + static_cast<long long>(ints_.size() + cont_.size());
  // Norm of the merged x-space coefficients.
  for (size_t k = 0; k < cut->idx.size(); ++k) dense_[cut->idx[k]] += cut->val[k];
  double largest = 0.0;  // MILP_CUT_FRAC_SAFE: of the columns clean_cut keeps
  if (check && floss > 0.0) {
    for (Index j : cut->idx) {
      if (lower(j) != upper(j)) largest = std::max(largest, std::abs(dense_[j]));
    }
  }
  const bool bx = bexact_ && !tr;  // MILP_MIR_BETA_EXACT
  double cmax = 0.0;  // its threshold's size: max |coef| over the columns clean_cut keeps
  if (bx) {
    for (Index j : cut->idx) {
      if (lower(j) != upper(j)) cmax = std::max(cmax, std::abs(dense_[j]));
    }
  }
  double norm = 0.0;
  for (Index j : cut->idx) norm += dense_[j] * dense_[j], dense_[j] = 0.0;
  const bool again = check && norm > 1e-12 && floss > kCutFracShare * largest;
  double relax = 0.0;  // MILP_TMIR_EXACT: the side's move covering the cut's rounding
  if (tr) {
    relax = norm <= 1e-12 || again ? 0.0 : round_cut(delta, f0, std::floor(bd), cut->rhs, cut);
    for (Index k : cnz_) chi_[k] = 0.0, clo_[k] = 0.0, cabs_[k] = 0.0, csum_[k] = 0.0, ccnt_[k] = 0;
    cnz_.clear();
    if (std::isnan(relax)) return -1.0;
  } else if (bx && norm > 1e-12 && !again) {  // again: the build below does it
    relax = beta_cover(delta, f0, std::floor(bd), cmax, cut);
    if (std::isnan(relax)) return -1.0;
  }
  if (norm <= 1e-12) return -1.0;
  if (again) {
    if (frac_safe_) count_cut_frac(CutFracKind::Mir, lost);
    const double eff = evaluate(delta, beta, cut, true);
    return eff < 1e-4 ? eff : std::min(eff, cleaned_efficacy(*cut));  // best_cut's limit
  }
  if (below && sloss > 0.0) {
    cut->rhs = std::nextafter(cut->rhs + sloss, kInf);
    relax += sloss;
  }
  if (row_tol_ > 0.0) {
    const double move = row_tol_ / (1.0 - f0);
    cut->rhs += move;
    return (act - rhs - relax - move) / std::sqrt(norm);
  }
  cut->tol = carry_ ? carry_tol_ / (1.0 - f0) : 0.0;
  return (act - rhs - relax) / std::sqrt(norm);
}

// The efficacy that a cut built again keeps once clean_cut has moved its tiny coefficients to their bounds (-1: refused,
// the column has none), so that the aggregation goes on where such a cut is worth nothing.
double MirSeparator::cleaned_efficacy(Cut c) const {
  const MipProblem& p = ctx_->p;
  if (!clean_cut(c, p.col_lb, p.col_ub, std::numeric_limits<Index>::max())) {
    if (frac_safe_) count_cut_frac_refused(CutFracKind::Mir);
    return -1.0;
  }
  double norm = 0.0;
  for (double v : c.val) norm += v * v;
  return norm > 0.0 ? (c.activity(ctx_->x) - c.rhs) / std::sqrt(norm) : -1.0;
}

void MirSeparator::round_coef(Index k, double v, double ev) {
  if (ccnt_[k] == 0) cnz_.push_back(k);
  const double c0 = chi_[k], s = c0 + v, z = s - c0, es = (c0 - (s - z)) + (v - z);
  chi_[k] = s, clo_[k] += ev + es, cabs_[k] += std::abs(ev) + std::abs(es), csum_[k] += std::abs(v), ++ccnt_[k];
}

void MirSeparator::round_emit(Index j, double v) {
  if (j < n_) {
    round_coef(j, v, 0.0);
    return;
  }
  // As emit: -v a_ik, a_ik = R.value * row_unscale exactly (a power of two).
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();
  const Index i = j - n_;
  const double us = ctx_->lp.row_unscale(i);
  for (Index k = R.begin(i); k < R.end(i); ++k) {
    const double a = R.value[k] * us, t = -v * a;
    round_coef(R.index[k], t, std::fma(-v, a, -t));
  }
}

// MILP_TMIR_EXACT (T-0415): the side of the cut covers the cut's own rounding, as MILP_GMI_ROUND (gomory.cpp, T-0346)
// does for GMI. The cut is derived in four steps, each rounded:
//  (1) the base sum_j t_j x_j <= b0 (separate_tableau: b0 from the tiny entries moved to the side with their bounds),
//      transformed (transform): the continuous columns, fixed columns and logicals substituted by their (variable)
//      bounds, b -= a bound, the integer columns' coefficients a_k summed (icoef_: the base's entry and the variable
//      bounds' a c), those MILP_MIR_CANCEL relaxes taken out at their bounds (relaxed_); then beta = b - sum_k a_k
//      bnd_k (z_k = x_k - l_k or u_k - x_k);
//  (2) f0 = bd - floor(bd), bd = beta / delta;
//  (3) g_k and h_j = c_j / (1 - f0) (the c-MIR function);
//  (4) sum g_k z_k + sum h_j x'_j <= delta floor(bd) taken to x space: the side's terms g l, -g u, +-h bound, and the
//      coefficients' terms g, h and, for a logical s_i = -a_i x, -h a_ik (the logical substituted), summed per column
//      by whoever merges the cut's entries (clean_cut, in its own order).
// Reference: the t_j, the bounds, f0, delta, the g_k and the h_j as computed, taken as exact. Against it:
//  - beta: with beta_e the exact value of step (1) (the a_k too: an a_k off by e costs max over [l_k, u_k] of e x_k)
//    and d = beta_e - delta (floor(bd) + f0), the base holds with delta (floor(bd) + f0) + d on its side; d > 0 is a
//    continuous column at 1 with coefficient -d, which the c-MIR takes into the cut as -d / (1 - f0): rho =
//    max(0, d) / (1 - f0). The base was off by 0.06 in T-0415's case (#11540): terms of 5.2e14 (rows at 1.2e10 and
//    7.6e10 with multipliers 4.3e4 and 6.8e3), ulp 0.06, cancelling to the cut's side.
//  - the side: RHS_e - rhs, RHS_e = delta floor(bd) + its terms in exact arithmetic;
//  - the coefficients: with C_k the exact sum and d_k = C_k - coef_k (coef_k: the merged entry, in any order: with
//    m_k >= 3 entries the order moves it by up to (m_k - 1) 2^-52 sum |terms|), the box [l_k, u_k] loses at most
//    max(-d_k l_k, -d_k u_k) (#11540: p5's terms from the two rows' logicals, 3.8e6 each, left a residue of 1.9e-9
//    = 2^-29 times p5's range of 3.5e8).
// So sum coef_k x_k <= rhs + E holds wherever the exact cut holds in the box, with
//    E = rho + (RHS_e - rhs) + sum_k max(-d_k l_k, -d_k u_k),
// each term with the bound on its own computation's rounding. As MILP_GMI_ROUND: the cut is relaxed only when E
// exceeds half of clean_cut's safety margin (0.5e-10 max |coef_k| over the columns not fixed), and dropped when E is
// not finite. When relaxed, the cut is also written merged, each coefficient the rounded exact sum (hi + lo): its
// d_k is then that rounding (at most half an ulp of the coefficient) and E is computed again with those.
// Not covered (as MILP_GMI_ROUND): the rounding of the g_k and h_j themselves (a few ulp each, times the distance
// from the bound); a coefficient's error on a column unbounded on the side that matters; clean_cut's moves to the
// side; the base row's own error beyond exact_structurals' (MILP_MIR_BETA_EXACT takes the entries' rounding:
// tableau_residuals).
bool MirSeparator::beta_error(ExactSum& bs, double delta, double f0, double fl, double* dint) {
  const MipProblem& p = ctx_->p;
  const double u52 = std::ldexp(1.0, -52);
  // d = beta_e - delta (fl + f0), its terms in one error-free sum. The base's columns in transform's
  // classification; cont_ holds the substituted ones in the order of nz_.
  bool vb = false;
  size_t ci = 0;
  for (Index j : nz_) {
    const double a = agg_[j];
    if (a == 0.0 || is_int(j)) continue;
    if (lower(j) == upper(j)) {
      bs.prod(-a, lower(j));
      continue;
    }
    if (ci >= cont_.size() || cont_[ci].j != j) return false;  // not transform's terms: no cover
    const ContTerm& t = cont_[ci++];
    bs.prod(-a, t.bound);
    vb |= t.kind == BoundKind::VarLower || t.kind == BoundKind::VarUpper;
  }
  // The integer columns' coefficients: exact unless a variable bound added to them (a c rounded, then summed).
  *dint = 0.0;  // sum over them of max over [l_k, u_k] of (a_k - a_e) x_k, rounded up
  if (vb) {
    ci = 0;
    std::vector<ExactSum> acc(inz_.size());
    if (pos_.size() < static_cast<size_t>(n_)) pos_.assign(n_, -1);
    for (size_t q = 0; q < inz_.size(); ++q) pos_[inz_[q]] = static_cast<Index>(q);
    for (Index j : nz_) {
      const double a = agg_[j];
      if (a == 0.0) continue;
      if (is_int(j)) {
        if (pos_[j] >= 0) acc[pos_[j]].add(a, 0.0);
        continue;
      }
      if (lower(j) == upper(j)) continue;
      const ContTerm& t = cont_[ci++];
      const bool vbt = t.kind == BoundKind::VarLower || t.kind == BoundKind::VarUpper;
      if (vbt && pos_[t.y] >= 0) acc[pos_[t.y]].prod(a, t.vcoef);
    }
    for (Index k : inz_) pos_[k] = -1;
    for (size_t q = 0; q < inz_.size(); ++q) {
      const Index k = inz_[q];
      const ExactSum& s = acc[q];
      const double dh = s.h - icoef_[k], d = dh + s.l, ed = s.err(d) + std::ldexp(std::abs(dh), -52);
      if (d == 0.0 && ed == 0.0) continue;
      double worst = 0.0;
      for (const double dk : {d - ed, d + ed}) {  // a_k - a_e = -dk: worst at l_k for dk > 0, at u_k for dk < 0
        if (dk == 0.0) continue;
        const double b = dk > 0.0 ? p.col_lb[k] : p.col_ub[k];
        if (!is_finite(b)) return false;
        worst = std::max(worst, -dk * b);
      }
      *dint += worst;
    }
    *dint *= 1.0 + 8.0 * u52;
  }
  if (tres_on_) {  // MILP_MIR_BETA_EXACT: the tableau entries' differences to their exact sums
    double dres = 0.0;
    if (!tableau_residuals(bs, &dres)) return false;
    if (dres != 0.0) *dint = (*dint + dres) * (1.0 + 2.0 * u52);
  }
  for (Index k : inz_) {
    const double a = icoef_[k];
    if (a != 0.0 && p.col_lb[k] == p.col_ub[k]) bs.prod(-a, p.col_lb[k]);
  }
  // MILP_MIR_CANCEL's columns, relaxed at a bound as transform did: sum_rest <= beta_e - a_k bnd_k (a_k as computed;
  // its error a_k - a_e is in dint, whose worst case is over [l_k, u_k]).
  for (const RelaxedTerm& t : relaxed_) bs.prod(-t.a, t.bnd);
  for (const IntTerm& t : ints_) bs.prod(-t.a, t.comp ? t.u : t.l);
  bs.prod(-delta, fl);
  bs.prod(-delta, f0);
  return true;
}

// MILP_MIR_BETA_EXACT with MILP_TMIR_EXACT (T-0900): round_cut takes the base's entries t_j as exact, but the identity
// is exact only with the exact sums t_j + r_j (exact_structurals' thi + tlo, the logicals' entries exact by
// definition): sum_j t_j x_j = -sum_j r_j x_j over the structurals, and |r_j| is up to half an ulp of t_j (the entry
// rounded from its exact sum) or the LP's own error where exact_structurals kept the LP's entry. Times a large value
// that is not small against the cut: the adversary's par 9001 #10358 (bare mode; the switch's aggregation cover made
// the root cuts valid and the search went on): a tableau row with the fixed column X4 (196.33) at the entry
// -1091698688, whose exact sum is 6.06e-8 below, so the base lost 1.19e-5 and round_cut's relaxation (1.22e-5, the
// side's terms of 2e11) left a node tmir cut violated at the optimum by 1.19e-5; the infeasible LP's conflict removed
// the optimum and the search said INFEASIBLE (the optimum is -4; with this, E is 3.6e-5 for 1.22e-5, and OPTIMAL -4).
// Here r_j goes into beta as the other terms that transform moved: exactly at a fixed column's value (-r_j x_j,
// error-free), and the worst over [l_j, u_j] for the others (with the bound on r_j's own rounding; a column without
// the bound that matters is not covered there, tres_open_, as round_cut's coefficients). dres: the bound on the
// latter, rounded up. False: a difference that is not finite (not covered).
bool MirSeparator::tableau_residuals(ExactSum& bs, double* dres) {
  const MipProblem& p = ctx_->p;
  double w = 0.0;
  size_t cnt = 0;
  tres_open_ = false;
  for (Index j : tres_nz_) {
    const double r = tsign_ * tres_[j], er = tres_err_[j];  // the base's x_j has -r too few on its side
    if (!std::isfinite(r) || !std::isfinite(er)) return false;
    if (lower(j) == upper(j)) {
      if (r != 0.0) bs.prod(-r, lower(j));
      if (er != 0.0) w += er * std::abs(lower(j)), ++cnt;
      continue;
    }
    double worst = 0.0;
    for (const double dk : {r - er, r + er}) {  // the base loses -dk x_j: at l_j for dk > 0, at u_j for dk < 0
      if (dk == 0.0) continue;
      const double b = dk > 0.0 ? p.col_lb[j] : p.col_ub[j];
      if (!is_finite(b)) {
        tres_open_ = true;
        continue;
      }
      worst = std::max(worst, -dk * b);
    }
    w += worst, ++cnt;
  }
  *dres = w * (1.0 + static_cast<double>(2 * cnt + 8) * std::ldexp(1.0, -52));
  return true;
}

double MirSeparator::round_cut(double delta, double f0, double fl, double rhs0, Cut* cut) {
  const MipProblem& p = ctx_->p;
  const double u52 = std::ldexp(1.0, -52), u53 = std::ldexp(1.0, -53);
  // (1)-(2): d = beta_e - delta (fl + f0), its terms in one error-free sum (beta_error). MILP_MIR_BETA_EXACT (tres):
  // with the entries' differences to their exact sums (tableau_residuals).
  ExactSum bs = base_sum_;
  double dint = 0.0;
  const bool tres = bexact_ && !tres_nz_.empty();
  tres_on_ = tres;
  const bool covered = beta_error(bs, delta, f0, fl, &dint);
  tres_on_ = false;
  if (tres) {
    g_beta_tcuts.fetch_add(1, std::memory_order_relaxed);
    if (tres_open_) g_beta_tuncovered.fetch_add(1, std::memory_order_relaxed);
  }
  if (!covered) return kNaN;
  const double d = bs.h + bs.l, ed = bs.err(d);
  const double f1 = 1.0 - f0;
  const double rho = std::max(0.0, d + ed + dint) / f1;
  // (4) the side: RHS_e - rhs0.
  const double dr = round_side_.h - rhs0, side = dr + round_side_.l, eside = round_side_.err(side) + u52 * std::abs(dr);
  // The coefficients, as merged in any order (cterm), and as their rounded exact sums (cterm1).
  double cterm = 0.0, cabs = 0.0, cterm1 = 0.0, cabs1 = 0.0, maxabs = 0.0;
  int uncovered = 0;
  auto worst_of = [&](Index k, double lo, double el, bool* open) {
    double worst = 0.0;
    for (const double dk : {lo - el, lo + el}) {  // the cut loses -dk x_k: at l_k for dk > 0, at u_k for dk < 0
      if (dk == 0.0) continue;
      const double b = dk > 0.0 ? p.col_lb[k] : p.col_ub[k];
      if (!is_finite(b)) {
        *open = true;
        continue;
      }
      worst = std::max(worst, -dk * b);
    }
    return worst;
  };
  for (Index k : cnz_) {
    if (p.col_lb[k] != p.col_ub[k]) maxabs = std::max(maxabs, std::abs(chi_[k]));
    const int m = ccnt_[k];
    const double lo = clo_[k], el = static_cast<double>(2 * m + 4) * u53 * cabs_[k];
    const double order = m >= 3 ? static_cast<double>(m) * u52 * csum_[k] : 0.0;
    bool open = false;
    if (lo != 0.0 || el + order != 0.0) {
      const double w = worst_of(k, lo, el + order, &open);
      cterm += w, cabs += std::abs(w);
    }
    uncovered += open;
    // c1 = hi + lo rounded; hi + lo = c1 + e1 exactly (TwoSum), so d_k is within e1 +- el.
    const double c1 = chi_[k] + lo, z1 = c1 - chi_[k], e1 = (chi_[k] - (c1 - z1)) + (lo - z1);
    bool open1 = false;
    if (e1 != 0.0 || el != 0.0) {
      const double w1 = worst_of(k, e1, el, &open1);
      cterm1 += w1, cabs1 += std::abs(w1);
    }
  }
  const double cnt = static_cast<double>(cnz_.size() + 8);
  const double E = rho + (side + eside) + cterm + cnt * u52 * (rho + std::abs(side) + eside + cabs);
  const double T = 0.5e-10 * maxabs;
  const bool drop = !std::isfinite(E), relax = !drop && E > T;
  if (tres && relax) {  // MILP_MIR_BETA_EXACT: would round_cut relax it without the entries' differences?
    ExactSum bs0 = base_sum_;
    double dint0 = 0.0;
    if (beta_error(bs0, delta, f0, fl, &dint0)) {
      const double d0 = bs0.h + bs0.l, rho0 = std::max(0.0, d0 + bs0.err(d0) + dint0) / f1;
      const double E0 = rho0 + (side + eside) + cterm + cnt * u52 * (rho0 + std::abs(side) + eside + cabs);
      if (!std::isfinite(E0) || E0 <= T || E - E0 > T) {  // kept without them, or their part beyond the margin
        tres_decided_ = true;
        g_beta_tdecided.fetch_add(1, std::memory_order_relaxed);
        if (mir_beta_exact_debug()) {
          std::fprintf(stderr,
                       "MIR-BETA-EXACT: tmir f0 %.17g delta %.17g: E %.6g with the entries' differences (%zu "
                       "columns), %.6g without; T %.6g: relaxed\n",
                       f0, delta, E, tres_nz_.size(), E0, T);
        }
      }
    }
  }
  double E1 = 0.0;
  if (relax) {
    E1 = rho + (side + eside) + cterm1 + cnt * u52 * (rho + std::abs(side) + eside + cabs1);
    E1 = std::max(E1, 0.0);
    cut->idx.clear(), cut->val.clear();
    for (Index k : cnz_) {
      const double c1 = chi_[k] + clo_[k];
      if (c1 != 0.0) cut->idx.push_back(k), cut->val.push_back(c1);
    }
    cut->rhs = std::nextafter(rhs0 + E1, kInf);  // rounded up: at least E1 above
  }
  if (tmir_exact_debug()) {
    std::fprintf(stderr,
                 "TMIR-EXACT: f0 %.17g delta %.17g: E %.6g = rho %.6g (d %.6g) + side %.6g (+- %.3g) + coef %.6g; "
                 "T %.6g; %s (E %.6g); %d coefficients uncovered; rhs %a\n",
                 f0, delta, E, rho, d, side, eside, cterm, T, drop ? "dropped" : relax ? "relaxed" : "kept", E1,
                 uncovered, cut->rhs);
  }
  if (drop) return kNaN;
  return relax ? cut->rhs - rhs0 : 0.0;
}

// MILP_MIR_BETA_EXACT (T-0900, off): round_cut's cover of beta, for the cuts it does not see. transform moves to the
// side, in plain doubles, b -= a bound for each fixed column, each column at a bound and each integer's complementation;
// where those terms are large and cancel, beta keeps their rounding, and where delta is small that rounding is a
// fixed part of delta and moves f0. The search fuzz's par 7650013 #4571 (T-0897; with MILP_FIXED_SIDE_EXACT=0): the
// equation 80216064 X0 + 2^-15 X1 + 10 2^-16 x2 + 15 2^-16 x3 = 421936496640 + 32 2^-16 with X0 = 5260 and X1 = 1
// fixed, so 10 x2 + 15 x3 = 30 exactly: transform's b was -32 2^-16 for -30 2^-16 exactly (X1's term lost half an ulp
// of 4.2e11), beta / delta -1/5 for 0, f0 0.8 where the base has no cut at all; the node cut x2 + x3 >= 3 cut off the
// only feasible point (0, 2), and the search said INFEASIBLE.
// The argument is round_cut's (1)-(2) (beta_error): d = beta_e - delta (fl + f0) error-free, with the base's side b0_
// (try_cut's, 0 on an aggregation) taken as exact; d > 0 is a continuous column at 1 with coefficient -d, which the
// c-MIR takes into the cut as -d / (1 - f0), so the cut holds with its side relaxed by rho = max(0, d + ed + dint) /
// (1 - f0). On #4571 rho is delta (in the cut's units: x2 + x3 >= 2, which (0, 2) meets). As round_cut, only when rho
// exceeds half of clean_cut's margin (0.5e-10 max |coef| over the cut's columns that are not fixed), so elsewhere the
// cut is the one without the switch, bit for bit; dropped when rho is not finite or not covered. The efficacy that
// evaluate returns is the relaxed cut's, so a cut whose relaxation takes its violation is not made.
// Not covered: the base's own rounding (agg_'s sums of several rows' entries times multipliers, and the eliminated
// columns' residue that zero_agg drops); the cut's side and coefficients as computed (round_cut's (4)); the
// knapsack cover's and the flow cover's own sides.
double MirSeparator::beta_cover(double delta, double f0, double fl, double cmax, Cut* cut) {
  g_beta_cuts.fetch_add(1, std::memory_order_relaxed);
  ExactSum bs;
  bs.add(b0_, 0.0);
  double dint = 0.0;
  const bool covered = beta_error(bs, delta, f0, fl, &dint);
  double d = kNaN, ed = kNaN, rho = kNaN;
  if (covered) {
    d = bs.h + bs.l, ed = bs.err(d);
    rho = std::max(0.0, d + ed + dint) / (1.0 - f0);
    rho *= 1.0 + 8.0 * std::ldexp(1.0, -52);  // the three operations' rounding
  }
  const double T = 0.5e-10 * cmax;
  const bool drop = !std::isfinite(rho), relax = !drop && rho > T;
  const double rhs0 = cut->rhs;
  if (relax) cut->rhs = std::nextafter(rhs0 + rho, kInf);  // rounded up: at least rho above
  if (mir_beta_exact_debug() && (drop || relax)) {
    std::fprintf(stderr,
                 "MIR-BETA-EXACT: delta %.17g f0 %.17g fl %.17g b0 %.17g: d %.6g (+- %.3g, dint %.3g), rho %.6g "
                 "(%.6g delta), T %.6g: %s; rhs %a -> %a\n",
                 delta, f0, fl, b0_, d, ed, dint, rho, rho / delta, T, drop ? "dropped" : "relaxed", rhs0, cut->rhs);
  }
  if (drop) {
    g_beta_dropped.fetch_add(1, std::memory_order_relaxed);
    return kNaN;
  }
  if (!relax) return 0.0;
  g_beta_relaxed.fetch_add(1, std::memory_order_relaxed);
  beta_relaxed_ = true;
  return cut->rhs - rhs0;
}

void MirSeparator::prepare_norm() {
  Cut& v = vbuf_;
  v.idx.clear();
  v.val.clear();
  for (const ContTerm& t : cont_) {
    if (t.c >= 0) continue;
    switch (t.kind) {
      case BoundKind::Lower:
        emit(t.j, t.c, &v);
        break;
      case BoundKind::Upper:
        emit(t.j, -t.c, &v);
        break;
      case BoundKind::VarLower:
        emit(t.j, t.c, &v);
        v.idx.push_back(t.y), v.val.push_back(-t.c * t.vcoef);
        break;
      case BoundKind::VarUpper:
        emit(t.j, -t.c, &v);
        v.idx.push_back(t.y), v.val.push_back(t.c * t.vcoef);
        break;
    }
  }
  work_count_ += static_cast<long long>(v.idx.size());
  for (size_t k = 0; k < v.idx.size(); ++k) dense_[v.idx[k]] += v.val[k];
  for (IntTerm& t : ints_) t.v = dense_[t.j];
  vnorm2_ = 0.0;
  for (Index j : v.idx) vnorm2_ += dense_[j] * dense_[j], dense_[j] = 0.0;
}

Index MirSeparator::term_class(Index j) {
  Index& slot = term_slot_[j];
  if (is_int(j)) {
    slot = kTermInt;
  } else if (lower(j) == upper(j)) {
    slot = kTermFixed;
  } else {
    slot = static_cast<Index>(terms_.size());
    terms_.emplace_back();
  }
  return slot;
}

void MirSeparator::build_term(TermEntry& e, Index j, int s) {
  ContTerm& t = e.t[s];
  e.have = static_cast<unsigned char>(e.have | 1 << s);
  if (!is_finite(bound_distance(j, &t, s - 1))) {
    e.have = static_cast<unsigned char>(e.have | 8 << s);
    return;
  }
  // x' as transform_ref computes it (the same expressions, so the same contractions).
  const double* xv = ctx_->x;
  const double x = xv[j];
  switch (t.kind) {
    case BoundKind::Lower:
      t.xs = x - t.bound;
      break;
    case BoundKind::Upper:
      t.xs = t.bound - x;
      break;
    case BoundKind::VarLower:  // x = d + c y + x'
      t.xs = x - t.bound - t.vcoef * xv[t.y];
      break;
    case BoundKind::VarUpper:  // x = d + c y - x'
      t.xs = t.bound + t.vcoef * xv[t.y] - x;
      break;
  }
  t.xs = std::max(t.xs, 0.0);
}

double MirSeparator::transform(double b, int mode, bool* vb_skipped) {
  const double* xv = ctx_->x;
  cont_.clear();
  ints_.clear();
  relaxed_.clear();
  row_tol_ = 0.0;
  for (Index j : inz_) icoef_[j] = 0.0, imark_[j] = 0;
  inz_.clear();
  // Locals: the char stores below (imark_) may alias any member, which the loop would reload otherwise.
  const double* agg = agg_.data();
  const Index* slots = term_slot_.data();
  double* icoef = icoef_.data();
  char* imark = imark_.data();
  const Index n = n_;
  bool vbs = *vb_skipped;
  // MILP_MIR_CANCEL: s, the term's size for the largest |term| of the column (iscale_).
  const double rel = cancel_;
  double* isc = rel > 0.0 ? iscale_.data() : nullptr;
  const double* asc = rel > 0.0 ? ascale_.data() : nullptr;
  auto add_int = [&](Index j, double v, double s) {
    if (!imark[j]) {
      imark[j] = 1, inz_.push_back(j);
      if (isc) isc[j] = 0.0;
    }
    icoef[j] += v;
    if (isc) isc[j] = std::max(isc[j], s);
  };
  if (cont_.capacity() < nz_.size()) cont_.reserve(nz_.size());
  // Continuous variables: substitute the closest (variable) bound, kept per call (term_slot_ / terms_), in the
  // order and with the expressions of transform_ref.
  work_count_ += static_cast<long long>(nz_.size());
  double tol = 0.0;  // rowtol_: sum |a| over the inexact rows' logicals
  double ctol = 0.0;  // carry_: sum |a| carry over the logicals
  for (Index j : nz_) {
    const double a = agg[j];
    if (a == 0.0) continue;
    Index slot = slots[j];
    if (slot < 0) {
      if (slot == kTermNew) slot = term_class(j);
      if (slot == kTermInt) {
        add_int(j, a, isc ? std::max(std::abs(a), asc[j]) : 0.0);
        continue;
      }
      if (slot == kTermFixed) {
        b -= a * lower(j);
        if (rowtol_ && inexact(j)) tol += std::abs(a);
        if (carry_) ctol += std::abs(a) * carry_of(j);
        continue;
      }
    }
    const int s = mode == 0 ? 1 : (a > 0 ? 2 : 0);
    TermEntry& e = terms_[slot];
    if (!(e.have >> s & 1)) build_term(e, j, s);
    if (e.have >> (3 + s) & 1) {
      *vb_skipped = vbs;
      return kNaN;
    }
    if (rowtol_ && inexact(j)) tol += std::abs(a);
    if (carry_) ctol += std::abs(a) * carry_of(j);
    const ContTerm& src = e.t[s];
    ContTerm& t = cont_.emplace_back(src);
    // c = a (x' = x - l, x - d - c y) or -a (x' = u - x, d + c y - x).
    t.c = src.kind == BoundKind::Upper || src.kind == BoundKind::VarUpper ? -a : a;
    b -= a * src.bound;
    if (src.kind == BoundKind::VarLower || src.kind == BoundKind::VarUpper) {
      // Mode 1 would choose differently.
      if (mode == 0 && j < n && (src.kind == BoundKind::VarLower ? a > 0 : a < 0)) vbs = true;
      add_int(src.y, a * src.vcoef, isc ? std::max(std::abs(a), asc[j]) * std::abs(src.vcoef) : 0.0);
    }
  }
  *vb_skipped = vbs;
  row_tol_ = kCutRowTol * tol;
  carry_tol_ = ctol;
  // Integer variables: complement towards the closest bound.
  const MipProblem& p = ctx_->p;
  for (Index j : inz_) {
    const double a = icoef_[j];
    if (a == 0.0) continue;
    const double l = p.col_lb[j], u = p.col_ub[j], x = xv[j];
    if (l == u) {
      b -= a * l;
      continue;
    }
    if (isc && std::abs(a) <= rel * isc[j]) {  // MILP_MIR_CANCEL: cancellation residue, relaxed away at its bound
      const double bnd = a > 0 ? l : u;
      if (!is_finite(bnd)) {
        g_cancel_counts.given_up.fetch_add(1, std::memory_order_relaxed);
        return kNaN;
      }
      b -= a * bnd;
      relaxed_.push_back({j, a, bnd});
      g_cancel_counts.relaxed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (!is_finite(l) && !is_finite(u)) return kNaN;
    const bool comp = !is_finite(l) || (is_finite(u) && u - x < x - l);
    ints_.push_back({j, a, comp, l, u, x});
  }
  if (ints_.empty() || !std::isfinite(b)) return kNaN;
  return b;
}

double MirSeparator::transform_checked(double b, int mode, bool* vb_skipped) {
  auto bits = [](double v) { return std::bit_cast<uint64_t>(v); };
  const long long w0 = work_count_;
  bool vb_new = *vb_skipped;
  const double b_new = transform(b, mode, &vb_new);
  const long long w_new = work_count_;
  const double tol_new = row_tol_;
  const std::vector<ContTerm> cont = cont_;
  const std::vector<IntTerm> ints = ints_;
  const std::vector<Index> inz = inz_;
  const std::vector<RelaxedTerm> relaxed = relaxed_;
  std::vector<double> icoef;
  for (Index j : inz_) icoef.push_back(icoef_[j]);
  work_count_ = w0;
  const double b_ref = transform_ref(b, mode, vb_skipped);
  const char* what = nullptr;
  if (bits(b_new) != bits(b_ref)) what = "b";
  if (!what && (w_new != work_count_ || vb_new != *vb_skipped)) what = "work count or vb_skipped";
  if (!what && !std::isnan(b_ref) && bits(tol_new) != bits(row_tol_)) what = "row_tol_ (MILP_CUT_ROWTOL)";
  if (!what && cont.size() != cont_.size()) what = "cont_ size";
  for (size_t k = 0; !what && k < cont.size(); ++k) {
    const ContTerm &s = cont[k], &r = cont_[k];
    if (s.j != r.j || s.kind != r.kind || bits(s.bound) != bits(r.bound) || s.y != r.y || bits(s.vcoef) != bits(r.vcoef) ||
        bits(s.c) != bits(r.c) || bits(s.xs) != bits(r.xs)) {
      what = "cont_ term";
    }
  }
  if (!what && relaxed.size() != relaxed_.size()) what = "relaxed_ size";
  for (size_t k = 0; !what && k < relaxed.size(); ++k) {
    const RelaxedTerm &s = relaxed[k], &r = relaxed_[k];
    if (s.j != r.j || bits(s.a) != bits(r.a) || bits(s.bnd) != bits(r.bnd)) what = "relaxed_ term";
  }
  if (!what && (ints.size() != ints_.size() || inz != inz_)) what = "ints_ size or inz_";
  for (size_t k = 0; !what && k < ints.size(); ++k) {
    const IntTerm &s = ints[k], &r = ints_[k];
    if (s.j != r.j || bits(s.a) != bits(r.a) || s.comp != r.comp || bits(s.l) != bits(r.l) || bits(s.u) != bits(r.u) ||
        bits(s.x) != bits(r.x) || bits(s.v) != bits(r.v)) {
      what = "ints_ term";
    }
  }
  for (size_t k = 0; !what && k < inz.size(); ++k) {
    if (bits(icoef[k]) != bits(icoef_[inz[k]])) what = "icoef_";
  }
  if (what) {
    std::fprintf(stderr, "MILP_DEBUG_MIR_TERMS: transform (mode %d, %zu columns) differs from transform_ref in %s\n", mode,
                 nz_.size(), what);
    std::abort();
  }
  return b_ref;
}

double MirSeparator::transform_ref(double b, int mode, bool* vb_skipped) {
  const double* xv = ctx_->x;
  cont_.clear();
  ints_.clear();
  relaxed_.clear();
  for (Index j : inz_) icoef_[j] = 0.0, imark_[j] = 0;
  inz_.clear();
  const double rel = cancel_;  // MILP_MIR_CANCEL, as transform (not counted: transform_checked runs both)
  auto add_int = [&](Index j, double v, double s) {
    if (!imark_[j]) {
      imark_[j] = 1, inz_.push_back(j);
      if (rel > 0.0) iscale_[j] = 0.0;
    }
    icoef_[j] += v;
    if (rel > 0.0) iscale_[j] = std::max(iscale_[j], s);
  };
  auto scale = [&](Index j, double a) { return rel > 0.0 ? std::max(std::abs(a), ascale_[j]) : 0.0; };
  // Continuous variables: substitute the closest (variable) bound.
  work_count_ += static_cast<long long>(nz_.size());
  row_tol_ = 0.0;
  double tol = 0.0;  // rowtol_: sum |a| over the inexact rows' logicals
  double ctol = 0.0;  // carry_: sum |a| carry over the logicals
  for (Index j : nz_) {
    const double a = agg_[j];
    if (a == 0.0) continue;
    if (is_int(j)) {
      add_int(j, a, scale(j, a));
      continue;
    }
    if (lower(j) == upper(j)) {
      b -= a * lower(j);
      if (rowtol_ && inexact(j)) tol += std::abs(a);
      if (carry_) ctol += std::abs(a) * carry_of(j);
      continue;
    }
    ContTerm t;
    if (!is_finite(bound_distance(j, &t, mode == 0 ? 0 : (a > 0 ? 1 : -1)))) return kNaN;
    if (rowtol_ && inexact(j)) tol += std::abs(a);
    if (carry_) ctol += std::abs(a) * carry_of(j);
    if (mode == 0 && j < n_ && (t.kind == BoundKind::VarLower ? a > 0 : t.kind == BoundKind::VarUpper && a < 0)) {
      *vb_skipped = true;  // mode 1 would choose differently
    }
    const double x = xv[j];
    switch (t.kind) {
      case BoundKind::Lower:
        t.c = a, t.xs = x - t.bound, b -= a * t.bound;
        break;
      case BoundKind::Upper:
        t.c = -a, t.xs = t.bound - x, b -= a * t.bound;
        break;
      case BoundKind::VarLower:  // x = d + c y + x'
        t.c = a, t.xs = x - t.bound - t.vcoef * xv[t.y], b -= a * t.bound;
        add_int(t.y, a * t.vcoef, scale(j, a) * std::abs(t.vcoef));
        break;
      case BoundKind::VarUpper:  // x = d + c y - x'
        t.c = -a, t.xs = t.bound + t.vcoef * xv[t.y] - x, b -= a * t.bound;
        add_int(t.y, a * t.vcoef, scale(j, a) * std::abs(t.vcoef));
        break;
    }
    t.xs = std::max(t.xs, 0.0);
    cont_.push_back(t);
  }
  row_tol_ = kCutRowTol * tol;
  carry_tol_ = ctol;
  // Integer variables: complement towards the closest bound.
  const MipProblem& p = ctx_->p;
  for (Index j : inz_) {
    const double a = icoef_[j];
    if (a == 0.0) continue;
    const double l = p.col_lb[j], u = p.col_ub[j], x = xv[j];
    if (l == u) {
      b -= a * l;
      continue;
    }
    if (rel > 0.0 && std::abs(a) <= rel * iscale_[j]) {  // MILP_MIR_CANCEL (as transform)
      const double bnd = a > 0 ? l : u;
      if (!is_finite(bnd)) return kNaN;
      b -= a * bnd;
      relaxed_.push_back({j, a, bnd});
      continue;
    }
    if (!is_finite(l) && !is_finite(u)) return kNaN;
    const bool comp = !is_finite(l) || (is_finite(u) && u - x < x - l);
    ints_.push_back({j, a, comp, l, u, x});
  }
  if (ints_.empty() || !std::isfinite(b)) return kNaN;
  return b;
}

double MirSeparator::beta_of(double b) const {
  double beta = b;
  for (const IntTerm& t : ints_) beta -= t.a * (t.comp ? t.u : t.l);
  return beta;
}

bool MirSeparator::collect_deltas() {
  // Divisor candidates: coefficients of integer variables strictly inside their bounds, up to 8
  // (MILP_MIR_MAXDELTA; 64 gave binkar10_1 +5 and rococoC10-001000 +4 points of root gap, but miplib_dev
  // at 60 s / 2 threads 1.06-1.11x slower vs 1.02x with 8, gap_large_1 4 -> 8 s).
  static const size_t max_deltas = [] {
    const char* v = std::getenv("MILP_MIR_MAXDELTA");
    return v ? static_cast<size_t>(std::max(1, std::atoi(v))) : size_t{8};
  }();
  std::vector<double>& deltas = deltas_;
  deltas.clear();
  if (forced_delta_ > 0.0) {
    deltas.push_back(forced_delta_);
    return true;
  }
  double amax = 0.0;
  for (const IntTerm& t : ints_) amax = std::max(amax, std::abs(t.a));
  for (const IntTerm& t : ints_) {
    if (t.x <= t.l + 1e-6 || t.x >= t.u - 1e-6) continue;
    const double d = std::abs(t.a);
    if (d < 1e-6 * amax || d < 1e-9) continue;
    bool dup = false;
    for (double e : deltas) dup = dup || std::abs(e - d) <= 1e-9 * d;
    work_count_ += static_cast<long long>(deltas.size());
    if (!dup) deltas.push_back(d);
    if (deltas.size() >= max_deltas) break;
  }
  return !deltas.empty();
}

double MirSeparator::best_cut(double b, Cut* cut) {
  if (skip_check_) return best_cut_checked(b, cut);
  return skip_ ? best_cut_skip(b, cut) : best_cut_ref(b, cut);
}

double MirSeparator::best_cut_ref(double b, Cut* cut, CutChoice* ch) {
  if (!collect_deltas()) return -1.0;
  prepare_norm();
  if (ch) ch->norm = true;
  const double beta = beta_of(b);
  double best_eff = -1.0, best_delta = 0.0;
  for (double d : deltas_) {
    const double e = evaluate(d, beta, nullptr);
    if (ch) ++ch->evals;
    if (e > best_eff + 1e-9) best_eff = e, best_delta = d;
  }
  if (best_eff <= 0.0) return -1.0;
  for (double div : {2.0, 4.0, 8.0}) {
    const double d = best_delta / div;
    const double e = evaluate(d, beta, nullptr);
    if (ch) ++ch->evals;
    if (e > best_eff + 1e-9) best_eff = e, best_delta = d;
  }
  return finish_cut(b, beta, best_eff, best_delta, cut, ch);
}

// T-0285. For a divisor delta, f0 = frac(beta / delta) and s = 1 / (1 - f0), evaluate's numerator (delta times the
// violation of the cut at the LP point) is
//   act - rhs = sum_j delta F(a'_j / delta) z_j - s C - delta floor(beta / delta),  C = sum_{c_j < 0} |c_j| x'_j,
// minus s row_tol_ under MILP_CUT_ROWTOL, which only lowers it. q - F(q) lies in [0, f0] for every q, so
// delta F(a' / delta) z <= a' z when z >= 0 and <= a' z + delta f0 |z| when z < 0 (an integer outside its bounds by
// the LP tolerance), and beta - delta floor(beta / delta) = delta f0. Hence
//   act - rhs <= delta f0 (1 + N) - T - s C,  T = beta - sum_j a'_j z_j,  N = sum_j max(0, l_j - x_j, x_j - u_j),
// where T is b - sum a_j x_j whatever the complementation; T, N and C take one pass over the terms per call. A
// candidate whose bound lies below -1e-9 M, M = 1 + |beta| + sum |a' z| + delta (1 + sum |z|) + s C, has efficacy
// <= 0 also as evaluate rounds it: |delta F(a' / delta)| <= |a'| + delta, so M bounds the magnitudes of every sum
// and product there and in the pass, and their rounding (with 1 - f0 >= 1e-3 and at most ~1e4 terms) stays below
// 1e-11 M; f0 is computed as evaluate computes it (beta - delta floor(beta / delta) is delta f0 up to eps |beta|).
// Such a candidate is charged what evaluate charges (one per term) and not evaluated; one outside evaluate's range
// costs nothing in either. prepare_norm runs before the first candidate evaluated in full and is charged in any case
// (the entries it emits, counted in the pass).
// The passes keep their outcome. A candidate is taken when it beats the best by 1e-9, from -1. In the /2 /4 /8 pass
// the best is positive, so a candidate with efficacy <= 0 is never taken. In the divisor pass a skipped candidate
// can be taken only while the best is below -1e-9: from then on the full pass may hold another best, both at most
// top = max(0, the efficacies evaluated so far), until a candidate above top + 1e-9, which both take. If they may
// still differ after the pass and top > 0 (a best within about 1e-8 of 0, rare), the pass is repeated in full and not
// charged again; with top = 0 both return -1. MILP_MIR_SKIP_CHECK=1 verifies all of it.
double MirSeparator::best_cut_skip(double b, Cut* cut, CutChoice* ch) {
  if (!collect_deltas()) return -1.0;
  const double beta = beta_of(b);
  double T = beta, A = 0.0, Z = 0.0, N = 0.0, C = 0.0;
  for (const IntTerm& t : ints_) {
    const double z = t.comp ? t.u - t.x : t.x - t.l;
    const double az = (t.comp ? -t.a : t.a) * z;
    T -= az;
    A += std::abs(az);
    Z += std::abs(z);
    N += std::max(0.0, std::max(t.l - t.x, t.x - t.u));
  }
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();
  long long norm_work = 0;  // the entries prepare_norm emits (its charge)
  for (const ContTerm& t : cont_) {
    if (t.c >= 0) continue;
    C -= t.c * t.xs;
    norm_work += t.j < n_ ? 1 : static_cast<long long>(R.end(t.j - n_) - R.begin(t.j - n_));
    norm_work += t.kind == BoundKind::VarLower || t.kind == BoundKind::VarUpper;
  }
  work_count_ += norm_work;
  const long long terms = static_cast<long long>(ints_.size() + cont_.size());
  // 0: outside evaluate's range (it returns -1 at once), 1: excluded by the bound, 2: to be evaluated.
  auto classify = [&](double d) {
    const double bd = beta / d;
    if (std::abs(bd) > 1e8) return 0;
    const double f0 = bd - std::floor(bd);
    if (f0 < 1e-4 || f0 > 0.999) return 0;
    const double sc = C / (1.0 - f0);
    return d * f0 * (1.0 + N) - T - sc < -1e-9 * (1.0 + std::abs(beta) + A + d * (1.0 + Z) + sc) ? 1 : 2;
  };
  bool norm_ready = false;
  auto ready = [&] {
    if (norm_ready) return;
    const long long w = work_count_;  // charged above
    prepare_norm();
    work_count_ = w;
    norm_ready = true;
    if (skip_check_ && static_cast<long long>(vbuf_.idx.size()) != norm_work) {
      std::fprintf(stderr, "MILP_MIR_SKIP_CHECK: prepare_norm emitted %zu entries, the pass counted %lld\n", vbuf_.idx.size(),
                   norm_work);
      std::abort();
    }
  };
  auto full = [&](double d) {
    ready();
    if (ch) ch->norm = true, ++ch->evals;
    return evaluate(d, beta, nullptr);
  };
  auto skip = [&](double d) {
    work_count_ += terms;
    if (!ch) return;
    ++ch->skipped;
    if (!skip_check_) return;
    ready();
    const long long w = work_count_;
    const double e = evaluate(d, beta, nullptr);
    work_count_ = w;
    if (e > 0.0) {
      std::fprintf(stderr,
                   "MILP_MIR_SKIP_CHECK: a candidate the bound excludes has efficacy %.17g (delta %.17g, beta %.17g, "
                   "T %.17g, N %.17g, C %.17g; %zu integer, %zu continuous terms)\n",
                   e, d, beta, T, N, C, ints_.size(), cont_.size());
      std::abort();
    }
  };
  double best_eff = -1.0, best_delta = 0.0;
  bool same = true;  // best_eff and best_delta are the full pass's
  double top = 0.0;
  for (double d : deltas_) {
    const int k = classify(d);
    if (k == 0) {
      if (ch) ++ch->out;
      continue;
    }
    if (k == 1) {
      if (best_eff + 1e-9 < 0.0) same = false;
      skip(d);
      continue;
    }
    const double e = full(d);
    if (!same && e > top + 1e-9) same = true;
    if (e > best_eff + 1e-9) best_eff = e, best_delta = d;
    top = std::max(top, e);
  }
  if (!same && top > 0.0) {
    const long long w = work_count_;
    best_eff = -1.0, best_delta = 0.0;
    for (double d : deltas_) {
      const double e = full(d);
      if (e > best_eff + 1e-9) best_eff = e, best_delta = d;
    }
    work_count_ = w;
    if (ch) ch->redo = true;
  }
  if (best_eff <= 0.0) return -1.0;
  for (double div : {2.0, 4.0, 8.0}) {
    const double d = best_delta / div;
    const int k = classify(d);
    if (k == 0) {
      if (ch) ++ch->out;
      continue;
    }
    if (k == 1) {
      skip(d);
      continue;
    }
    const double e = full(d);
    if (e > best_eff + 1e-9) best_eff = e, best_delta = d;
  }
  return finish_cut(b, beta, best_eff, best_delta, cut, ch);
}

double MirSeparator::finish_cut(double b, double beta, double best_eff, double best_delta, Cut* cut, CutChoice* ch) {
  // Try complementing integers with LP values inside their bounds (beta updated incrementally:
  // recomputing it per candidate made this loop quadratic outside the work budget).
  static const bool qcache = [] { const char* v = std::getenv("MILP_MIR_QCACHE"); return !(v && *v == '0'); }();
  int trials = 0;  // the cache costs about two plain evaluations
  for (const IntTerm& t : ints_) {
    trials += !(t.x <= t.l + 1e-6 || t.x >= t.u - 1e-6 || !is_finite(t.l) || !is_finite(t.u));
  }
  const bool cached = qcache && trials >= 3;
  if (cached) cache_quotients(best_delta);
  for (IntTerm& t : ints_) {
    if (t.x <= t.l + 1e-6 || t.x >= t.u - 1e-6 || !is_finite(t.l) || !is_finite(t.u)) continue;
    t.comp = !t.comp;
    const double beta2 = beta - t.a * (t.comp ? t.u - t.l : t.l - t.u);
    const double e = cached ? evaluate_cached(best_delta, beta2) : evaluate(best_delta, beta2, nullptr);
    if (ch) ++ch->evals;
    if (e > best_eff + 1e-9) {
      best_eff = e;
      beta = beta2;
    } else {
      t.comp = !t.comp;
    }
  }
  if (ch) ch->eff = best_eff, ch->delta = best_delta, ch->built = best_eff >= 1e-4;
  if (best_eff < 1e-4) return -1.0;
  return evaluate(best_delta, beta_of(b), cut);
}

double MirSeparator::best_cut_checked(double b, Cut* cut) {
  auto bits = [](double v) { return std::bit_cast<uint64_t>(v); };
  const long long w0 = work_count_;
  std::vector<char> comp0, comp_ref;
  for (const IntTerm& t : ints_) comp0.push_back(t.comp);
  Cut ref;
  CutChoice cr, cs;
  const double e_ref = best_cut_ref(b, &ref, &cr);
  const long long w_ref = work_count_;
  for (const IntTerm& t : ints_) comp_ref.push_back(t.comp);
  for (size_t k = 0; k < ints_.size(); ++k) ints_[k].comp = comp0[k] != 0;
  work_count_ = w0;
  const double e = best_cut_skip(b, cut, &cs);
  const char* what = nullptr;
  if (bits(e) != bits(e_ref)) what = "the efficacy returned";
  if (!what && work_count_ != w_ref) what = "the work count";
  if (!what && (bits(cs.eff) != bits(cr.eff) || bits(cs.delta) != bits(cr.delta) || cs.built != cr.built)) {
    what = "the divisor or the best efficacy";
  }
  for (size_t k = 0; !what && k < ints_.size(); ++k) {
    if (ints_[k].comp != (comp_ref[k] != 0)) what = "the complementation";
  }
  if (!what && cr.built) {
    bool same = cut->idx == ref.idx && cut->val.size() == ref.val.size() && bits(cut->rhs) == bits(ref.rhs);
    for (size_t k = 0; same && k < ref.val.size(); ++k) same = bits(cut->val[k]) == bits(ref.val[k]);
    if (!same) what = "the cut";
  }
  if (what) {
    std::fprintf(stderr,
                 "MILP_MIR_SKIP_CHECK: best_cut with the skip differs from the reference in %s (efficacy %.17g / "
                 "%.17g, work %lld / %lld, %zu divisors, %zu integer, %zu continuous terms)\n",
                 what, e, e_ref, work_count_ - w0, w_ref - w0, deltas_.size(), ints_.size(), cont_.size());
    std::abort();
  }
  SkipCheckCounts& c = skip_check_counts();
  c.calls += 1, c.cuts += cs.built, c.ref_evals += cr.evals, c.evals += cs.evals, c.skipped += cs.skipped;
  c.out += cs.out, c.ref_norms += cr.norm, c.norms += cs.norm, c.redos += cs.redo;
  return e;
}

bool MirSeparator::try_cut(double b, Cut* cut) {
  double best = -1.0;
  bool vb_skipped = false;
  bool relaxed = false, tdecided = false;  // MILP_MIR_BETA_EXACT: best's side was relaxed (tableau: for tres_)
  b0_ = b;
  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 1) {
      if (!vb_skipped) break;
      if (own_->m1_skip_) {  // MILP_MIR_MODE1_ADAPT: paused in this call
        ++m1_.skipped;
        break;
      }
      ++m1_.runs;
    }
    const double bt = term_check_ ? transform_checked(b, mode, &vb_skipped) : transform(b, mode, &vb_skipped);
    if (std::isnan(bt)) continue;
    beta_relaxed_ = tres_decided_ = false;
    const double e = best_cut(bt, &cand_);
    if (e > best) {
      if (mode == 1 && e >= 1e-4) ++m1_.wins;
      best = e, std::swap(*cut, cand_);
      relaxed = beta_relaxed_, tdecided = tres_decided_;
    }
  }
  last_eff_ = best;
  if (best < 1e-4) return false;
  if (relaxed) g_beta_made.fetch_add(1, std::memory_order_relaxed);
  if (tdecided) g_beta_tmade.fetch_add(1, std::memory_order_relaxed);
  if (!ctx_->p.implied_int.empty() &&
      std::any_of(ints_.begin(), ints_.end(), [&](const IntTerm& t) { return !ctx_->p.is_int[t.j]; })) {
    count_implied_int_mir();
  }
  cut->origin = "mir";
  return true;
}

// The walk's knapsack items (kw_) are columns of inz_ with the original bounds [0, 1], and inz_ holds only the integer
// columns (is_int) of the aggregation that are not fixed and the y of the variable bounds the walk may choose for a
// continuous column: those of vlb[j] for a > 0, of vub[j] for a < 0, and only for kClsVb columns (a continuous column
// with no variable bound is kClsCont, logicals are kClsCont). Every candidate counted here is such a column, so fewer
// than two candidates means fewer than two items whatever the walk chooses, and the walk returns false. What the walk
// leaves behind is not read: inz_ / icoef_ / imark_ and kw_ ... are cleared by each of their users before use, and the
// knapsack's choice kept in bd_cache_ (bits 3-4) is a function of the call's LP point and bounds, computed when first
// needed, so a later walk computes the same.
bool MirSeparator::knap_few_binaries() const {
  const MipProblem& p = ctx_->p;
  auto binary = [&](Index y) { return p.col_lb[y] == 0.0 && p.col_ub[y] == 1.0; };
  Index first = -1;
  for (Index j : nz_) {
    const double a = agg_[j];
    if (a == 0.0) continue;
    const char cls = own_->cls_[j];
    if (cls == kClsCont || lower(j) == upper(j)) continue;
    if (cls == kClsInt) {
      if (!binary(j) || j == first) continue;
      if (first >= 0) return false;
      first = j;
      continue;
    }
    for (const VarBound& vb : a > 0 ? ctx_->data.vlb[j] : ctx_->data.vub[j]) {
      if (!binary(vb.y) || vb.y == first) continue;
      if (first >= 0) return false;
      first = vb.y;
    }
  }
  return true;
}

bool MirSeparator::try_knapsack(Cut* cut, double b0) {
  const double* xv = ctx_->x;
  const MipProblem& p = ctx_->p;
  work_count_ += static_cast<long long>(nz_.size());
  bool few = false;
  if (knap_exit_ || knap_exit_check_) {
    few = knap_few_binaries();
    if (knap_exit_check_) {
      KnapCheckCounts& c = knap_check_counts();
      c.calls += 1, c.exits += few, c.kept += !few;
    } else if (few) {
      return false;
    }
  }
  for (Index j : inz_) icoef_[j] = 0.0, imark_[j] = 0;
  inz_.clear();
  auto add_int = [&](Index j, double v) {
    if (!imark_[j]) imark_[j] = 1, inz_.push_back(j);
    icoef_[j] += v;
  };
  double b = b0;
  double tol = 0.0;  // rowtol_: sum |a| over the inexact rows' logicals (the capacity grows by kCutRowTol times it)
  double ctol = 0.0;  // carry_: sum |a| carry over the logicals
  for (Index j : nz_) {
    const double a = agg_[j];
    if (a == 0.0) continue;
    const double l = lower(j), u = upper(j);
    if (rowtol_ && inexact(j)) tol += std::abs(a);
    if (carry_) ctol += std::abs(a) * carry_of(j);
    if (l == u) {
      b -= a * l;
      continue;
    }
    if (is_int(j)) {
      add_int(j, a);
      continue;
    }
    // a > 0: x >= l or x >= d + c y (VLB); a < 0: x <= u or x <= d + c y (VUB). The remaining
    // a x' term is nonnegative and dropped. Closest bound at the LP point (variable bounds on ties).
    const double x = xv[j];
    double best = kInf;
    const VarBound* vb_best = nullptr;
    // Kept per call for columns with several variable bounds, as bound_distance does.
    BdEntry* e = nullptr;
    const int side = a > 0 ? 0 : 1;
    if (own_->cls_[j] == kClsVb) {
      if (bd_slot_[j] < 0) bd_slot_[j] = static_cast<Index>(bd_cache_.size()), bd_cache_.emplace_back();
      e = &bd_cache_[bd_slot_[j]];
    }
    if (e && (e->have >> (3 + side) & 1)) {
      best = e->kbest[side], vb_best = e->kvb[side];
    } else {
      if (a > 0) {
        if (is_finite(l)) best = x - l;
        if (j < n_) {
          for (const VarBound& vb : ctx_->data.vlb[j]) {
            const double d = x - (vb.constant + vb.coef * xv[vb.y]) - 1e-6;
            if (d < best) best = d, vb_best = &vb;
          }
        }
      } else {
        if (is_finite(u)) best = u - x;
        if (j < n_) {
          for (const VarBound& vb : ctx_->data.vub[j]) {
            const double d = vb.constant + vb.coef * xv[vb.y] - x - 1e-6;
            if (d < best) best = d, vb_best = &vb;
          }
        }
      }
      if (e) e->kbest[side] = best, e->kvb[side] = vb_best, e->have = static_cast<unsigned char>(e->have | 1 << (3 + side));
    }
    if (!is_finite(best)) return false;
    if (vb_best) {
      b -= a * vb_best->constant;
      add_int(vb_best->y, a * vb_best->coef);
    } else {
      b -= a * (a > 0 ? l : u);
    }
  }
  kw_.clear(), kz_.clear(), kj_.clear(), kcomp_.clear();
  for (Index j : inz_) {
    const double a = icoef_[j];
    if (a == 0.0) continue;
    const double l = p.col_lb[j], u = p.col_ub[j];
    if (std::abs(a) <= 1e-9) {
      // Left out of the knapsack at the bound that relaxes the row, like the general integers below. Dropped without
      // it, -1e-9 z with z up to 1e9 took a whole unit off the capacity: the cover cut cut off the optimum (T-0109's
      // aggcov2: -1 against -1.9 without presolve, default settings; since v0.5.0; T-0101).
      const double bound = a > 0 ? l : u;
      if (!is_finite(bound)) return false;
      b -= a * bound;
      continue;
    }
    if (l == u) {
      b -= a * l;
      continue;
    }
    if (l == 0.0 && u == 1.0) {
      if (a > 0) {
        kw_.push_back(a), kz_.push_back(xv[j]), kj_.push_back(j), kcomp_.push_back(0);
      } else {  // a x = a - a (1 - x)
        b -= a;
        kw_.push_back(-a), kz_.push_back(1.0 - xv[j]), kj_.push_back(j), kcomp_.push_back(1);
      }
      continue;
    }
    const double bound = a > 0 ? l : u;  // a x >= a * bound
    if (!is_finite(bound)) return false;
    b -= a * bound;
  }
  if (tol > 0.0) b += kCutRowTol * tol;
  if (knap_exit_check_ && kw_.size() >= 2) {
    if (few) {
      std::fprintf(stderr, "MILP_MIR_KNAP_EXIT_CHECK: the scan found fewer than two binaries, the walk %zu knapsack items\n",
                   kw_.size());
      std::abort();
    }
    knap_check_counts().kept_two += 1;
  }
  if (kw_.size() < 2 || !std::isfinite(b) || b < 0.0) return false;
  double rhs = 0.0;
  if (!knapsack_cover_cut(kw_, kz_, b, kcoef_, rhs)) return false;
  cut->idx.clear(), cut->val.clear();
  cut->rhs = rhs;
  double act = 0.0, norm = 0.0;
  for (size_t k = 0; k < kw_.size(); ++k) {
    const double c = kcoef_[k];
    if (c == 0.0) continue;
    act += c * kz_[k], norm += c * c;
    if (kcomp_[k]) {  // c (1 - x)
      cut->idx.push_back(kj_[k]), cut->val.push_back(-c);
      cut->rhs -= c;
    } else {
      cut->idx.push_back(kj_[k]), cut->val.push_back(c);
    }
  }
  work_count_ += static_cast<long long>(kw_.size());
  if (norm <= 0.0 || (act - rhs) / std::sqrt(norm) < 1e-4) return false;
  cut->origin = "aggcover";
  cut->tol = 0.0;
  if (carry_ && ctol > 0.0) {
    // The knapsack holds with capacity b + T. If it has a cover cut there (coefficients c2, side r2; valid, violated
    // or not), sum c z <= sum c2 z + sum (c - c2)+ <= r2 + sum (c - c2)+ over z in [0, 1]; else only the trivial
    // sum c+ holds. The excess over rhs is the cut's d_c (in z space; the complements shift both sides alike).
    kcoef2_.clear();
    double rhs2 = 0.0, over = 0.0, total = 0.0;
    knapsack_cover_cut(kw_, kz_, b + ctol, kcoef2_, rhs2, true);
    const bool valid2 = kcoef2_.size() == kw_.size();
    for (size_t k = 0; k < kw_.size(); ++k) {
      total += std::max(0.0, kcoef_[k]);
      if (valid2) over += std::max(0.0, kcoef_[k] - kcoef2_[k]);
    }
    cut->tol = std::max(0.0, valid2 ? std::min(rhs2 + over, total) - rhs : total - rhs);
  }
  return true;
}

bool MirSeparator::try_flowcover(Cut* cut) {
  const double* xv = ctx_->x;
  const MipProblem& p = ctx_->p;
  constexpr double kMaxBound = 1e10, kMaxVbCoef = 1e5, kFeas = 1e-6, kEps = 1e-9;
  auto binary = [&](Index j) { return j < n_ && p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; };
  // Binaries of the aggregation (coefficients in icoef_) and the other columns / logicals.
  for (Index j : inz_) icoef_[j] = 0.0, imark_[j] = 0;
  inz_.clear();
  fc_nonbin_.clear();
  double b = 0.0;
  work_count_ += static_cast<long long>(nz_.size());
  for (Index j : nz_) {
    const double a = agg_[j];
    if (a == 0.0) continue;
    const double l = lower(j), u = upper(j);
    if (l == u) {
      b -= a * l;
      continue;
    }
    if (binary(j)) {
      if (!imark_[j]) imark_[j] = 1, inz_.push_back(j);
      icoef_[j] += a;
      continue;
    }
    fc_nonbin_.push_back(j);
  }
  if (fc_used_.size() < static_cast<size_t>(n_)) fc_used_.assign(n_, 0);
  fc_used_list_.clear();
  auto fail = [&]() {
    for (Index y : fc_used_list_) fc_used_[y] = 0;
    fc_used_list_.clear();
    return false;
  };
  snf_.clear();
  // Non-binary columns: y' from the closest (variable) bound; a variable bound's binary is the arc.
  for (Index j : fc_nonbin_) {
    const double a = agg_[j], x = xv[j];
    double slb = lower(j), sub = upper(j);
    if (j >= n_ && j - n_ < ctx_->num_problem_rows) {
      // Logical s = -a_i x of a one-sided row: bounded by the row's activity range (SCIP bounds
      // the slack of the aggregated rows the same way).
      const Index i = j - n_;
      slb = std::max(slb, -own_->row_maxact_[i]);
      sub = std::min(sub, -own_->row_minact_[i]);
    }
    if (slb <= -kMaxBound) slb = -kInf;
    if (sub >= kMaxBound) sub = kInf;
    if (!is_finite(slb) && !is_finite(sub)) return fail();
    const bool cont = j < n_ && (!p.is_int[j] || !is_int(j));  // an integer column only as a quantity (MILP_LOT_BOUNDS=1)
    const double sgn = a >= 0 ? 1.0 : -1.0;
    double blb = -kInf, bub = kInf;
    const VarBound* vlb = nullptr;
    const VarBound* vub = nullptr;
    if (is_finite(sub)) {
      blb = slb;
      if (cont) {
        double best = -kInf;
        for (const VarBound& vb : ctx_->data.vlb[j]) {
          // x >= d + c y: needs u <= d and the capacity terms below nonnegative.
          if (!binary(vb.y) || fc_used_[vb.y] || std::abs(vb.coef) > kMaxVbCoef || sub > vb.constant) continue;
          const double ay = imark_[vb.y] ? icoef_[vb.y] : 0.0;
          if (sgn * (a * vb.coef + ay) > 0.0 || sgn * (a * (sub - vb.constant) + ay) > 0.0) continue;
          const double v = vb.coef * xv[vb.y] + vb.constant;
          if (v > best) best = v, vlb = &vb;
        }
        if (vlb && best > blb + kEps * std::max(1.0, std::abs(best))) {
          blb = best;
        } else {
          vlb = nullptr;
        }
      }
    }
    if (is_finite(slb)) {
      bub = sub;
      if (cont) {
        double best = kInf;
        for (const VarBound& vb : ctx_->data.vub[j]) {
          // x <= d + c y: needs l >= d.
          if (!binary(vb.y) || fc_used_[vb.y] || std::abs(vb.coef) > kMaxVbCoef || slb < vb.constant) continue;
          const double ay = imark_[vb.y] ? icoef_[vb.y] : 0.0;
          if (sgn * (a * vb.coef + ay) < 0.0 || sgn * (a * (slb - vb.constant) + ay) < 0.0) continue;
          const double v = vb.coef * xv[vb.y] + vb.constant;
          if (v < best) best = v, vub = &vb;
        }
        if (vub && best < bub - kEps * std::max(1.0, std::abs(best))) {
          bub = best;
        } else {
          vub = nullptr;
        }
      }
    }
    if (!is_finite(blb) && !is_finite(bub)) {
      // One-sided column without a variable bound: a (x - l) >= 0 (a > 0) or a (x - u) >= 0 (a < 0)
      // is dropped from the left-hand side (a relaxation); the other direction has no flow model.
      if (a > 0 && is_finite(slb)) {
        b -= a * slb;
        continue;
      }
      if (a < 0 && is_finite(sub)) {
        b -= a * sub;
        continue;
      }
      return fail();
    }
    bool use_lower;
    if (!is_finite(bub)) {
      use_lower = true;
    } else if (!is_finite(blb)) {
      use_lower = false;
    } else {
      const double mid = 0.5 * (blb + bub);
      if (std::abs(x - mid) <= kEps * std::max(1.0, std::abs(mid)) && (vlb || vub)) {
        use_lower = vlb != nullptr;
      } else {
        use_lower = x <= mid;
      }
    }
    SnfVar s{};
    s.bin = -1, s.cont = j, s.xb = 1.0, s.cb = 0.0, s.status = 0;
    const bool pos = a >= 0;
    if (use_lower && !vlb) {  // y' = a (u - x) (a > 0: N2) or a (x - u) (a < 0: N1); capacity |a| (u - l)
      const double val = a * (sub - slb);
      s.sign = pos ? -1 : 1;
      s.u = pos ? val : -val;
      s.cc = pos ? -a : a;
      s.k = pos ? a * sub : -a * sub;
      b -= a * sub;
    } else if (use_lower) {  // x >= d + c y: y' = -(a (x - d) + a_y y) (a > 0: N2) or a (x - d) + a_y y (N1)
      const Index y = vlb->y;
      const double ay = imark_[y] ? icoef_[y] : 0.0, d = vlb->constant;
      const double val = a * vlb->coef + ay;
      s.bin = y, s.xb = xv[y];
      s.sign = pos ? -1 : 1;
      s.u = pos ? -val : val;
      s.cb = pos ? -ay : ay;
      s.cc = pos ? -a : a;
      s.k = pos ? a * d : -a * d;
      b -= a * d;
      fc_used_[y] = 1, fc_used_list_.push_back(y);
    } else if (!vub) {  // y' = a (x - l) (a > 0: N1) or -a (x - l) (N2); capacity |a| (u - l)
      const double val = a * (sub - slb);
      s.sign = pos ? 1 : -1;
      s.u = pos ? val : -val;
      s.cc = pos ? a : -a;
      s.k = pos ? -a * slb : a * slb;
      b -= a * slb;
    } else {  // x <= d + c y: y' = a (x - d) + a_y y (a > 0: N1) or its negation (N2)
      const Index y = vub->y;
      const double ay = imark_[y] ? icoef_[y] : 0.0, d = vub->constant;
      const double val = a * vub->coef + ay;
      s.bin = y, s.xb = xv[y];
      s.sign = pos ? 1 : -1;
      s.u = pos ? val : -val;
      s.cb = pos ? ay : -ay;
      s.cc = pos ? a : -a;
      s.k = pos ? -a * d : a * d;
      b -= a * d;
      fc_used_[y] = 1, fc_used_list_.push_back(y);
    }
    s.u = std::max(s.u, 0.0);
    if (!std::isfinite(s.u) || !std::isfinite(s.k)) return fail();
    snf_.push_back(s);
  }
  // Binaries of the aggregation not taken by a variable bound: y' = |a| y with capacity |a|.
  for (Index y : inz_) {
    const double a = icoef_[y];
    if (fc_used_[y] || a == 0.0) continue;
    SnfVar s{};
    s.sign = a >= 0 ? 1 : -1;
    s.u = std::abs(a);
    s.xb = xv[y];
    s.bin = y, s.cont = -1;
    s.cb = std::abs(a), s.cc = 0.0, s.k = 0.0, s.status = 0;
    snf_.push_back(s);
  }
  fail();  // releases fc_used_
  if (snf_.empty() || !std::isfinite(b)) return false;
  work_count_ += 4 * static_cast<long long>(snf_.size());

  // Flow cover C1 in N1, C2 in N2 with sum_C1 u - sum_C2 u = b + lambda, lambda > 0: arcs at 0 / 1
  // are fixed (x = 1: in the cover), the fractional ones chosen by a greedy knapsack.
  double fcw = 0.0, n1w = 0.0;
  fc_items_.clear();
  for (Index k = 0; k < static_cast<Index>(snf_.size()); ++k) {
    SnfVar& s = snf_[k];
    if (s.u <= kFeas) {
      s.status = -1;
      continue;
    }
    if (s.xb > kFeas && s.xb < 1.0 - kFeas) {
      fc_items_.push_back(k);
      if (s.sign > 0) n1w += s.u;
      continue;
    }
    s.status = s.xb > 0.5 ? 1 : -1;
    if (s.status > 0) fcw += s.sign * s.u;
  }
  const double cap = -b + fcw + n1w;
  if (cap / 10.0 <= kFeas) return false;
  if (!fc_items_.empty()) {
    // max sum profit z s.t. sum u z < cap; profit 1 - x (N1, z = 1: not in C1) or x (N2, z = 1: in C2).
    auto profit = [&](Index k) { return snf_[k].sign > 0 ? 1.0 - snf_[k].xb : snf_[k].xb; };
    std::stable_sort(fc_items_.begin(), fc_items_.end(),
                     [&](Index i, Index j) { return profit(i) * snf_[j].u > profit(j) * snf_[i].u; });
    double w = 0.0;
    const double lim = cap - kFeas * std::max(1.0, std::abs(cap));
    for (Index k : fc_items_) {
      SnfVar& s = snf_[k];
      const bool in = w + s.u < lim;
      if (in) w += s.u;
      s.status = s.sign > 0 ? (in ? -1 : 1) : (in ? 1 : -1);
      if (s.status > 0) fcw += s.sign * s.u;
    }
  }
  const double lambda = fcw - b;
  if (!(lambda > kFeas * std::max(1.0, std::abs(b)))) return false;

  // Lifting data: m = capacities > lambda of C1 and N2 \ C2 (decreasing), M their prefix sums.
  auto gt = [&](double a, double c) { return a - c > kEps * std::max({1.0, std::abs(a), std::abs(c)}); };
  std::vector<double>& m = fc_m_;
  std::vector<double>& M = fc_M_;
  m.clear();
  double n2le = 0.0, c1le = 0.0, c2 = 0.0, mp = kInf;
  for (const SnfVar& s : snf_) {
    if (s.sign < 0 && s.status < 0) {
      if (gt(s.u, lambda)) m.push_back(s.u);
      else n2le += s.u;
    } else if (s.sign < 0) {
      c2 += s.u;
    } else if (s.status > 0) {
      if (gt(s.u, lambda)) m.push_back(s.u), mp = std::min(mp, s.u);
      else c1le += s.u;
    }
  }
  if (!is_finite(mp)) return false;
  const double ml = std::min(lambda, c1le + n2le);
  std::sort(m.begin(), m.end(), std::greater<double>());
  const int r = static_cast<int>(m.size());
  M.assign(static_cast<size_t>(r) + 1, 0.0);
  for (int i = 0; i < r; ++i) M[i + 1] = M[i] + m[i];
  int t = 0;
  while (t < r && m[t] >= mp) ++t;
  auto segment = [&](double u) {
    int i = 0;
    while (i < r && gt(u + lambda, M[i + 1])) ++i;
    return i;
  };
  auto lift = [&](double x) {  // superadditive lifting function g(x) for C2 arcs
    const int i = segment(x);
    if (i < t) return gt(M[i], x) ? x - M[i] + i * lambda : i * lambda;
    if (i < r) {
      const double pp = std::max(0.0, m[i] - (mp - lambda) - ml);
      return gt(x + lambda, M[i] + ml + pp) ? i * lambda : x - M[i] + i * lambda;
    }
    return r * lambda + x - M[r];
  };

  // sum_C1 [y' + (u - lambda)^+ (1 - x)] + sum_{N1\C1} [y' - beta x] (lifted ones)
  //   - sum_{N2\C2, u <= lambda} y' - lambda sum_{N2\C2, u > lambda} x + sum_C2 g(u) (1 - x) <= b + sum_C2 u.
  cut->idx.clear(), cut->val.clear();
  double rhs = b + c2;
  auto add_y = [&](const SnfVar& s, double f) {
    if (s.cont >= 0 && s.cc != 0.0) emit(s.cont, f * s.cc, cut);
    if (s.bin >= 0 && s.cb != 0.0) cut->idx.push_back(s.bin), cut->val.push_back(f * s.cb);
    rhs -= f * s.k;
  };
  for (const SnfVar& s : snf_) {
    if (s.sign < 0 && s.status < 0) {
      if (gt(s.u, lambda)) {
        if (s.bin >= 0) cut->idx.push_back(s.bin), cut->val.push_back(-lambda);
        else rhs += lambda;
      } else {
        add_y(s, -1.0);
      }
    } else if (s.sign < 0) {
      if (s.bin >= 0) {
        const double g = lift(s.u);
        if (g != 0.0) cut->idx.push_back(s.bin), cut->val.push_back(-g), rhs -= g;
      }
    } else if (s.status < 0) {
      const int i = segment(s.u);
      if (gt(M[i], s.u)) {
        const double beta = M[i] - i * lambda;
        add_y(s, 1.0);
        if (s.bin >= 0) cut->idx.push_back(s.bin), cut->val.push_back(-beta);
        else rhs += beta;
      }
    } else {
      add_y(s, 1.0);
      if (s.bin >= 0 && gt(s.u, lambda)) {
        cut->idx.push_back(s.bin), cut->val.push_back(-(s.u - lambda));
        rhs -= s.u - lambda;
      }
    }
  }
  cut->rhs = rhs;
  cut->tol = 0.0;  // flow covers are not one of MILP_CUT_ROWTOL's parts
  if (cut->idx.empty() || !std::isfinite(rhs)) return false;
  for (size_t k = 0; k < cut->idx.size(); ++k) dense_[cut->idx[k]] += cut->val[k];
  double act = 0.0, norm = 0.0;
  for (Index j : cut->idx) {
    const double v = dense_[j];
    act += v * xv[j], norm += v * v, dense_[j] = 0.0;
  }
  work_count_ += static_cast<long long>(cut->idx.size());
  last_eff_ = norm > 1e-12 ? (act - rhs) / std::sqrt(norm) : -1.0;
  if (norm <= 1e-12 || last_eff_ < 1e-4) return false;
  cut->origin = "flowcover";
  return true;
}

void MirSeparator::use_tight(Index j) {
  if (tight_log_) {
    if (own_->tight_beg_[j] < 0) {
      // separate_ordered builds every column a path can eliminate after the integer window: never here.
      std::fprintf(stderr, "c-MIR: column %d has no tight list in an ordered path\n", static_cast<int>(j));
      std::abort();
    }
    tight_log_->push_back(j);
  } else if (own_->tight_beg_[j] < 0) {
    build_tight(j);  // own_ == this here (separate_chunked builds them first)
  } else if (own_ == this && tight_due_[j]) {
    pay_tight(j);
  }
}

void MirSeparator::build_tight(Index j, bool charge) {
  const SparseMatrix& C = ctx_->lp.scaled_col_matrix();  // pattern as the model's; values scaled by row
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();  // the pattern only
  const MipProblem& p = ctx_->p;
  const Index max_len = mir_row_len();
  // The dual score is used for continuous columns without a variable bound from a two-variable row only
  // (see aggregate_path).
  const bool by_dual = dual_choice_ && !is_int(j) && !ctx_->data.row_vb[j];
  tight_beg_[j] = static_cast<Index>(tight_.size());
  for (Index k = C.begin(j); k < C.end(j); ++k) {
    const Index r = C.index[k];
    // MILP_MIR_TIGHT: the distance up to which a row counts as tight here (default kTightDist; a diagnostic: the
    // paths still require a tight row, the pairs take every row of the list).
    static const double tight_dist = [] { const char* v = std::getenv("MILP_MIR_TIGHT"); return v ? std::atof(v) : kTightDist; }();
    if (r >= own_->mrows_ || row_dist_[r] > tight_dist) continue;
    const Index rlen = R.end(r) - R.begin(r);
    if (rlen > max_len) continue;
    if (r >= ctx_->num_problem_rows) {
      // Which cut rows (MILP_MIR_CUTROWS): MILP_MIR_CUTROWS_LEN, a cap on their length (default none), and
      // MILP_MIR_CUTROWS_FAM, bits for the families: 1 c-MIR, 2 flow cover, 4 covers and implied bounds, 8 all
      // the others and the rows of unknown family (default 15: all). b1c1s1: with the tableau cuts in the LP
      // they are the tight row with the largest dual and the lot sizing cuts are not built on (root bound 17852
      // with all, 20044 with the rows of at most 10 entries; optimum 24544.25).
      static const Index cut_len = [] { const char* v = std::getenv("MILP_MIR_CUTROWS_LEN"); return v ? static_cast<Index>(std::atoi(v)) : Index{1 << 30}; }();
      static const int fam = [] { const char* v = std::getenv("MILP_MIR_CUTROWS_FAM"); return v ? std::atoi(v) : 15; }();
      if (rlen > cut_len) continue;
      int f = 8;
      const Index kc = r - ctx_->row_cuts_first;
      if (ctx_->row_cuts && kc >= 0 && kc < static_cast<Index>(ctx_->row_cuts->size())) {
        const char* og = (*ctx_->row_cuts)[kc].origin;
        f = !og ? 8 : !std::strcmp(og, "mir") ? 1 : !std::strcmp(og, "flowcover") ? 2
            : (!std::strcmp(og, "aggcover") || !std::strcmp(og, "cover") || !std::strcmp(og, "implbd")) ? 4 : 8;
      }
      if ((fam & f) == 0) continue;
    }
    if (rlen == 2 && (p.is_int[R.index[R.begin(r)]] || p.is_int[R.index[R.begin(r) + 1]])) continue;  // VB row
    tight_.push_back({r, C.value[k] / ctx_->lp.row_scale(r), row_dist_[r],
                      by_dual ? row_dual_[r] + 1e-3 / (1.0 + static_cast<double>(rlen)) : 0.0, row_int_[r], rlen});
  }
  tight_end_[j] = static_cast<Index>(tight_.size());
  build_tight_fast(j, by_dual);
  if (charge) {
    work_count_ += C.end(j) - C.begin(j);
    tight_work_ += C.end(j) - C.begin(j);
  } else {
    tight_due_[j] = 1;
  }
}

void MirSeparator::build_tight_fast(Index j, bool by_dual) {
  TightFast& f = tight_fast_[j];
  const Index beg = tight_beg_[j], end = tight_end_[j];
  f = TightFast{};
  f.beg = static_cast<Index>(tight_pos_.size());
  f.ok = true;
  f.vmin = kInf;
  for (Index k = beg; k < end; ++k) {
    const TightRow& t = tight_[k];
    if (t.r >= ctx_->num_problem_rows || std::isnan(t.dist) || std::isnan(t.ds)) f.ok = false;
    if (t.dist == 0.0) {
      if (!std::isfinite(t.val) || t.val == 0.0) f.ok = false;
      f.vmin = std::min(f.vmin, std::abs(t.val));
      ++f.size[t.has_int ? 1 : 0];
    } else {
      tight_pos_.push_back(k);
    }
  }
  f.npos = static_cast<Index>(tight_pos_.size()) - f.beg;
  for (int g = 0; g < 2; ++g) {
    const size_t s0 = tight_pos_.size();
    for (Index k = beg; k < end; ++k) {
      if (tight_[k].dist == 0.0 && (tight_[k].has_int != 0) == (g == 1)) tight_pos_.push_back(k);
    }
    const size_t keep = std::min<size_t>(kTightTop, tight_pos_.size() - s0);
    if (by_dual) {  // else every ds is 0: list order
      std::partial_sort(tight_pos_.begin() + static_cast<std::ptrdiff_t>(s0), tight_pos_.begin() + static_cast<std::ptrdiff_t>(s0 + keep),
                        tight_pos_.end(), [&](Index a, Index b) {
                          return tight_[a].ds > tight_[b].ds || (tight_[a].ds == tight_[b].ds && a < b);
                        });
    }
    tight_pos_.resize(s0 + keep);
    f.top[g] = static_cast<Index>(keep);
  }
}

// The walk in aggregate_path takes, in list order, each unused row whose slack s = dist |aj / val| is at most 1e-6
// (s + 1 when prefer_int and the row has no integer column: band 1, else band 0) when s < sbest - 1e-12, or
// s <= sbest + 1e-12 and ds > dbest. A band 0 row always replaces a band 1 choice (s <= 1e-6 < 1 - 1e-12) and a
// band 1 row never replaces a band 0 one, so the choice is the walk over the rows of band 0 if it has any, else
// over those of band 1. Within band b the rows with dist == 0 have s == b exactly. If no row with dist > 0 of the
// band has s <= b + 1e-9: the first row with dist == 0 replaces whatever the walk holds (b < s - 1e-12), and from
// then on the walk holds s == b and takes only such rows with a larger ds: the choice is the first of them with
// the largest ds. Without rows with dist == 0 in the band, it is the walk over the rows with dist > 0 alone.
bool MirSeparator::tight_choice(Index j, double aj, bool prefer_int, Index* rbest, double* mbest) const {
  const MirSeparator& o = *own_;
  const TightFast& f = o.tight_fast_[j];
  // |aj / val| finite for every row with dist == 0 (division rounds monotonically): s = 0, never NaN.
  if (!f.ok || !std::isfinite(aj) || !std::isfinite(std::abs(aj) / f.vmin)) return false;
  const Index* pos = o.tight_pos_.data() + f.beg;
  double sp = kInf, dp = -1.0, mp = 0.0;
  Index rp = -1;
  bool near[2] = {false, false}, pass0 = false;
  for (Index q = 0; q < f.npos; ++q) {  // the rows with dist > 0: as the walk, and the walk over them alone
    const TightRow& t = o.tight_[pos[q]];
    if (row_used_[t.r]) continue;
    const double mult = -aj / t.val;
    double slack = t.dist * std::abs(mult);
    if (slack > 1e-6) continue;
    const int b = prefer_int && !t.has_int ? 1 : 0;
    if (b) slack += 1.0;
    pass0 = pass0 || b == 0;
    near[b] = near[b] || slack <= b + 1e-9;
    if (slack < sp - 1e-12 || (slack <= sp + 1e-12 && t.ds > dp)) sp = slack, rp = t.r, mp = mult, dp = t.ds;
  }
  pos += f.npos;
  Index z[2] = {-1, -1};  // per group: the first unused row of its top
  for (int g = 0; g < 2; ++g) {
    for (Index q = 0; q < f.top[g]; ++q) {
      if (!row_used_[o.tight_[pos[q]].r]) {
        z[g] = pos[q];
        break;
      }
    }
    if (z[g] < 0 && f.size[g] > f.top[g]) return false;  // the whole top is in the path
    pos += f.top[g];
  }
  Index zb[2] = {-1, -1};  // per band: its first row with dist == 0 and the largest ds
  if (prefer_int) {
    zb[0] = z[1], zb[1] = z[0];
  } else if (z[0] < 0 || z[1] < 0) {
    zb[0] = z[0] < 0 ? z[1] : z[0];
  } else {
    const double d0 = o.tight_[z[0]].ds, d1 = o.tight_[z[1]].ds;
    zb[0] = d0 > d1 || (d0 == d1 && z[0] < z[1]) ? z[0] : z[1];
  }
  const int b = zb[0] >= 0 || pass0 ? 0 : 1;
  if (zb[b] < 0) {
    *rbest = rp, *mbest = mp;
  } else {
    if (near[b]) return false;
    *rbest = o.tight_[zb[b]].r, *mbest = -aj / o.tight_[zb[b]].val;
  }
  return true;
}

bool MirSeparator::seen_insert(std::uint64_t key) {
  if (2 * (seen_used_.size() + 1) > seen_.size()) {  // load at most 1/2
    std::vector<std::uint64_t> old(std::max<size_t>(1024, 2 * seen_.size()), 0);
    old.swap(seen_);
    seen_used_.clear();
    for (std::uint64_t k : old) {
      if (k != 0) seen_insert(k);
    }
  }
  const size_t mask = seen_.size() - 1;
  for (size_t i = key & mask;; i = (i + 1) & mask) {
    if (seen_[i] == key) return true;
    if (seen_[i] == 0) {
      seen_[i] = key;
      seen_used_.push_back(static_cast<std::uint32_t>(i));
      return false;
    }
  }
}

// A term of an aggregation's key (MILP_MIR_SKIP_REPEAT): splitmix64's finalizer.
std::uint64_t repeat_term(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
std::uint64_t repeat_row(Index r, double mult) { return repeat_term(4 * static_cast<std::uint64_t>(r) + (mult > 0.0 ? 1 : 0)); }
std::uint64_t repeat_col(Index j) { return repeat_term(4 * static_cast<std::uint64_t>(j) + 2); }

void MirSeparator::aggregate_path(Index i0, double sign, std::vector<Cut>& out, bool with_cuts, Index cut_len) {
  path_saw_long_ = false;
  const Index m0 = ctx_->num_problem_rows;
  bool has_cut_row = i0 >= m0;  // with_cuts: cuts are tried once the aggregation holds a cut row
  const MirSeparator& o = *own_;
  clear_agg();
  for (Index r : used_) row_used_[r] = 0;
  used_.assign(1, i0);
  row_used_[i0] = 1;
  // The depth counts (depth_acc_, problem rows' paths only): each aggregation's work and cuts since the last mark.
  DepthCounts* dc = with_cuts ? nullptr : depth_acc_;
  const int cap = with_cuts ? mir_max_aggr() : path_cap_;
  long long wmark = work_count_ - tight_work_, tmark = dc && depth_time_ ? now_ns() : 0;
  const size_t out0 = out.size();
  size_t omark = out0;
  int nmir = 0, mmark = 0;
  auto count = [&](int k, bool tried) {
    if (!dc) return;
    const int s = std::min(k, kDepthSlots - 1);
    const long long w = work_count_ - tight_work_ - wmark, c = static_cast<long long>(out.size() - omark);
    dc->tries[s] += tried ? 1 : 0, dc->work[s] += w, dc->cuts[s] += c, dc->mir[s] += nmir - mmark;
    const long long wt = k > path_probe_cap_ ? dy_probe_weight_ : 1;
    dc->rwork[s] += wt * w, dc->rcuts[s] += wt * c;
    if (depth_time_) {
      const long long t = now_ns();
      dc->ns[s] += t - tmark, tmark = t;
    }
    wmark += w, omark = out.size(), mmark = nmir;
  };
  const bool keep = retry_log_ && !with_cuts;  // MILP_MIR_RETRY
  if (keep) steps_.assign(1, {i0, sign, -1});
  add_row(i0, sign);
  int found = 0;
  int int_steps = 0;  // integer columns eliminated on this path
  // MILP_MIR_SKIP_REPEAT: the aggregation's key, a sum of terms (its rows with the sign of their multiplier, the
  // eliminated columns), the same in whatever order a path met them.
  std::uint64_t key = repeat_on_ ? repeat_row(i0, sign) + (with_cuts ? repeat_term(3) : 0) : 0;
  for (int naggr = 0;; ++naggr) {
    Cut cut;
    bool try_cuts = !with_cuts || has_cut_row;  // else: the same aggregation as on the problem rows' path
    if (try_cuts && repeat_on_) {
      ++work_count_;
      if (seen_insert(key != 0 ? key : 1)) {
        ++repeats_;
        if ((repeat_mode_ & 2) != 0) return;
        try_cuts = false;
      }
    }
    // A cut does not end the path: larger aggregations give cut-set like cuts over several
    // nodes (h80x6320d, p200x1188c), often stronger than the first one found.
    if (try_cuts && knapsack_ && try_knapsack(&cut)) out.push_back(std::move(cut));
    // Flow cover and c-MIR of the same aggregation: one cut. Both together (2-3x the nodes) and the
    // more efficacious one (SCIP's SCIPcalcBestCut, 1.8x) made cflp_medium_1 slower over 6 seeds; the
    // flow cover only where c-MIR fails is neutral there and gave the best unitcal_7 root bound.
    Cut fc;
    last_eff_ = -1.0;
    const bool have_mir = try_cuts && try_cut(0.0, &cut);
    const double mir_eff = last_eff_;
    // The flow cover only where it can be taken: no c-MIR cut (or MILP_FC_WIN set); it doubled the c-MIR
    // separation time on app1-1 when tried on every aggregation.
    const double fc_eff = try_cuts && flowcover_ && (!have_mir || fc_win_ < 1e29) && try_flowcover(&fc) ? last_eff_ : -1.0;
    last_eff_ = mir_eff;
    bool full = false;
    if (fc_eff > 0.0 && (!have_mir || fc_eff > fc_win_ * last_eff_)) {
      out.push_back(std::move(fc));
      full = ++found >= kCutsPerPath;
    } else if (have_mir) {
      out.push_back(std::move(cut));
      ++nmir;
      full = ++found >= kCutsPerPath;
    }
    count(naggr, true);
    if (full) return;
    // cap: MILP_MIR_MAXAGGR, or the call's by MILP_MIR_DEPTH_YIELD (set_path_cap).
    if (naggr >= cap) return;
    // Eliminate the continuous structural farthest from its simple bounds (a flow at its
    // variable upper bound x_a = u y_a still links two flow balance rows).
    Index jbest = -1;
    double dbest = 1e-6;
    for (Index j : nz_) {
      if (j >= n_ || is_int(j) || agg_[j] == 0.0) continue;
      const double d = std::min(ctx_->x[j] - lower(j), upper(j) - ctx_->x[j]);
      if (d > dbest) dbest = d, jbest = j;
    }
    if (jbest < 0 && int_elim_ && ctx_->expensive && ctx_->round > 0 && work_count_ < int_budget_ && int_steps < int_elim_max_) {
      ++int_steps;
      // Root cut loop only (round > 0; node separation passes round 0: mas76 / neos5 trees slower with it).
      // No continuous column left (pure integer models, mzzv11): eliminate the integer column
      // farthest from its bounds instead (general integers only by default: their LP values act as
      // quantities linking rows, e.g. x = sum_k c_k z_k with x in a capacity row).
      double ibest = int_elim_min_;
      for (Index j : nz_) {
        if (j >= n_ || !is_int(j) || agg_[j] == 0.0 || (int_elim_general_ && upper(j) - lower(j) <= 1.0)) continue;
        const double d = std::min(ctx_->x[j] - lower(j), upper(j) - ctx_->x[j]);
        const double score = d + (upper(j) - lower(j) > 1.0 ? 1.0 : 0.0);
        if (d > int_elim_min_ && score > ibest) ibest = score, jbest = j;
      }
    }
    if (jbest < 0) {
      count(naggr + 1, false);
      return;
    }
    // Pick a tight problem row containing it. A column without variable bounds is bounded through
    // rows with integer columns if at all (n5-3: commodity flows x_ak in the arc capacity rows
    // sum_k x_ak <= 7 y1 + 31 y2 + 255 y3): prefer those then (a column with a VUB/VLB is
    // substituted by it in the transformation, and its path should follow the flow balances, as
    // in lot sizing: x_t <= M y_t, s_t-1 + x_t = d_t + s_t).
    Index rbest = -1;
    double sbest = kInf, mbest = 0.0, dbest_row = -1.0;
    const bool prefer_int = ctx_->data.vub[jbest].empty() && ctx_->data.vlb[jbest].empty();
    use_tight(jbest);
    // Among equally tight rows: the one with the largest LP dual (as SCIP's aggregation row score: the
    // rows that prove the LP bound; neos17 pairs an observation row with a contradicting one), then
    // the sparser one; otherwise the first tight row in column order. Not for integer eliminations
    // (mzzv42z root 100 -> 98%) nor columns with a variable bound from a two-variable row (x <= u y:
    // the balance rows of lot sizing / fixed charge paths are taken in order; by dual, mc11 went from
    // 15-23 s to 24-120 s over 3 seeds, exp-1-500-5-5 1 -> 3 s). (TightRow::ds, set in build_tight.)
    const double aj = agg_[jbest];
    // The walk's choice without the walk where tight_choice can tell (the same row and multiplier: T-0619 ran both
    // over the gate, 15 c-MIR models in four settings and CMS750_4, without a difference).
    if (!tight_choice(jbest, aj, prefer_int, &rbest, &mbest)) {
      const TightRow* tend = o.tight_.data() + o.tight_end_[jbest];
      for (const TightRow* t = o.tight_.data() + o.tight_beg_[jbest]; t != tend; ++t) {
        const Index r = t->r;
        if (row_used_[r]) continue;
        // The row must be tight (its logical at a bound).
        const double mult = -aj / t->val;
        double slack = t->dist * std::abs(mult);
        if (slack > 1e-6) continue;
        if (r >= m0 && !with_cuts) {
          if (own_ == this && i0 < static_cast<Index>(cut_cand_.size())) cut_cand_[i0] |= sign > 0.0 ? 1 : 2;  // sequential paths only
          continue;
        }
        if (r >= m0 && t->len > cut_len) {
          path_saw_long_ = true;
          continue;
        }
        if (prefer_int && !t->has_int) slack += 1.0;
        if (slack < sbest - 1e-12 || (slack <= sbest + 1e-12 && t->ds > dbest_row)) {
          sbest = slack, rbest = r, mbest = mult, dbest_row = t->ds;
        }
      }
    }
    if (rbest < 0) {
      count(naggr + 1, false);
      if (keep && out.size() == out0 && !is_int(jbest)) keep_path(jbest, cap);
      return;
    }
    if (keep) steps_.push_back({rbest, mbest, jbest});
    add_row(rbest, mbest);
    zero_agg(jbest);  // exact elimination
    used_.push_back(rbest);
    row_used_[rbest] = 1;
    has_cut_row = has_cut_row || rbest >= m0;
    if (repeat_on_) key += repeat_row(rbest, mbest) + ((repeat_mode_ & 8) != 0 ? 0 : repeat_col(jbest));
  }
}

void MirSeparator::keep_path(Index blocked, int cap) {
  RetryLog& log = *retry_log_;
  ++log.blocked;
  log.work += static_cast<long long>(nz_.size());
  const double* x = ctx_->x;
  const bool other = std::any_of(nz_.begin(), nz_.end(), [&](Index j) {
    return j < n_ && j != blocked && !is_int(j) && agg_[j] != 0.0 && std::min(x[j] - lower(j), upper(j) - x[j]) > 1e-6;
  });
  if (!other) return;
  log.paths.push_back({log.steps.size(), steps_.size(), blocked, cap});
  log.steps.insert(log.steps.end(), steps_.begin(), steps_.end());
}

void MirSeparator::retry_row(Index j, Index* rbest, double* mbest) {
  const MirSeparator& o = *own_;
  const bool prefer_int = ctx_->data.vub[j].empty() && ctx_->data.vlb[j].empty();
  const double aj = agg_[j];
  work_count_ += o.tight_end_[j] - o.tight_beg_[j];
  *rbest = -1, *mbest = 0.0;
  if (tight_choice(j, aj, prefer_int, rbest, mbest)) return;
  *rbest = -1, *mbest = 0.0;
  double sbest = kInf, dbest = -1.0;  // the walk in aggregate_path, over problem rows
  for (Index k = o.tight_beg_[j]; k < o.tight_end_[j]; ++k) {
    const TightRow& t = o.tight_[k];
    if (row_used_[t.r] || t.r >= ctx_->num_problem_rows) continue;
    const double mult = -aj / t.val;
    double slack = t.dist * std::abs(mult);
    if (slack > 1e-6) continue;
    if (prefer_int && !t.has_int) slack += 1.0;
    if (slack < sbest - 1e-12 || (slack <= sbest + 1e-12 && t.ds > dbest)) {
      sbest = slack, *rbest = t.r, *mbest = mult, dbest = t.ds;
    }
  }
}

double MirSeparator::cover_residuals(bool* moved) {
  *moved = false;
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();  // entry * us: the model's coefficient, exactly
  if (static_cast<Index>(rsum_.size()) != n_) rsum_.assign(n_, ExactSum{});
  bool ok = true;
  for (Index r : used_) {
    const double mult = agg_[n_ + r], us = ctx_->lp.row_unscale(r);  // its logical's coefficient: a row is used once
    for (Index k = R.begin(r); k < R.end(r); ++k) {
      const double a = R.value[k] * us, t = std::abs(mult * a);
      ok = ok && (a == 0.0 || (t > 1e-200 && t < 1e200));  // so that ExactSum::prod has the product's error exactly
      rsum_[R.index[k]].prod(mult, a);
    }
    work_count_ += R.end(r) - R.begin(r);
  }
  double side = 0.0, mag = 0.0;
  long long terms = 0;
  for (Index j : nz_) {
    if (j >= n_) continue;
    const ExactSum s = rsum_[j];
    rsum_[j] = ExactSum{};
    if (!ok) continue;
    // agg_[j] minus the exact sum lies in [dlo, dhi].
    double dlo = 0.0, dhi = 0.0;
    auto difference = [&] {
      const double u = agg_[j] - s.h, v = u - s.l, e = s.err(v);
      dlo = dhi = 0.0;
      if (v != 0.0 || e != 0.0) dlo = std::nextafter(v - e, -kInf), dhi = std::nextafter(v + e, kInf);
    };
    difference();
    const double lo = lower(j), up = upper(j);
    for (int k = 0; k < 8 && agg_[j] != 0.0; ++k) {
      if (dhi > 0.0 && !is_finite(up) && is_finite(lo)) {
        agg_[j] = std::nextafter(agg_[j] - dhi, -kInf);
      } else if (dlo < 0.0 && !is_finite(lo) && is_finite(up)) {
        agg_[j] = std::nextafter(agg_[j] - dlo, kInf);
      } else {
        break;
      }
      *moved = true;
      difference();
    }
    // The largest (agg_[j] - sum) x_j over the bounds: a positive difference needs the upper one, a negative one the
    // lower one.
    double t = -kInf;
    if (dhi > 0.0) {
      ok = ok && is_finite(up);
      t = std::max({t, dhi * up, std::max(dlo, 0.0) * up});
    }
    if (dlo < 0.0) {
      ok = ok && is_finite(lo);
      t = std::max({t, dlo * lo, std::min(dhi, 0.0) * lo});
    }
    if (!ok || (dlo == 0.0 && dhi == 0.0)) continue;
    t = std::nextafter(t, kInf);
    side += t, mag += std::abs(t), ++terms;
  }
  work_count_ += static_cast<long long>(nz_.size());
  if (!ok) return std::numeric_limits<double>::quiet_NaN();
  const double b = side + static_cast<double>(terms + 2) * std::ldexp(mag, -52);  // at least the terms' exact sum
  return b > 0.0 ? std::nextafter(b, kInf) : 0.0;
}

void MirSeparator::separate_retry(long long path_work, std::vector<Cut>& out) {
  const double* x = ctx_->x;
  const SparseMatrix& C = ctx_->lp.scaled_col_matrix();
  const SparseMatrix& A = ctx_->p.A;
  const long long budget = path_work * g_retry_percent.load(std::memory_order_relaxed) / 100;
  MirRetryCounts c;
  c.calls = 1, c.path_work = path_work, c.blocked = retry_.blocked;
  c.second = static_cast<long long>(retry_.paths.size());
  prepare_helpers(1);
  MirSeparator& h = *helpers_[0];
  h.work_count_ = retry_.work;
  h.m1_ = {};
  h.bexact_ = true;  // the transformation's rounding goes into the side too (beta_cover)
  const long long stop_at = g_retry_stop.load(std::memory_order_relaxed);
  long long looks = 0;
  auto stopped = [&] { return (stop_at >= 0 && looks++ >= stop_at) || interrupted_or_expired(); };
  auto over = [&] { return h.work_count_ >= budget || stopped(); };
  for (const RetryPath& path : retry_.paths) {
    if (over()) break;
    ++c.replayed;
    h.clear_agg();
    for (Index r : h.used_) h.row_used_[r] = 0;
    h.used_.clear();
    auto add = [&](const RetryStep& s) {
      h.add_row(s.row, s.mult);
      if (s.col >= 0) h.zero_agg(s.col);
      h.used_.push_back(s.row);
      h.row_used_[s.row] = 1;
    };
    for (size_t k = 0; k < path.count; ++k) add(retry_.steps[path.first + k]);
    bool long_join = false;
    for (int added = 0; added < kRetryRows && static_cast<int>(path.count) - 1 + added < path.cap && !over(); ++added) {
      // The columns that a path would eliminate first, second and third (at equal distances in the order of nz_).
      Index col[kRetryColumns];
      double dist[kRetryColumns];
      int cols = 0;
      for (Index j : h.nz_) {
        if (j >= n_ || is_int(j) || h.agg_[j] == 0.0) continue;
        const double d = std::min(x[j] - lower(j), upper(j) - x[j]);
        if (!(d > 1e-6)) continue;
        int at = cols;
        while (at > 0 && d > dist[at - 1]) --at;
        if (at == kRetryColumns) continue;
        cols = std::min(cols + 1, kRetryColumns);
        for (int k = cols - 1; k > at; --k) col[k] = col[k - 1], dist[k] = dist[k - 1];
        col[at] = j, dist[at] = d;
      }
      h.work_count_ += static_cast<long long>(h.nz_.size());
      RetryStep step{-1, 0.0, -1};
      for (int k = 0; k < cols && step.row < 0; ++k) {
        const Index j = col[k];
        if (added == 0 && j == path.blocked) continue;  // the path found no row for it
        if (tight_beg_[j] < 0) build_tight(j, false);
        if (tight_due_[j]) tight_due_[j] = 0, h.work_count_ += C.end(j) - C.begin(j);
        h.retry_row(j, &step.row, &step.mult);
        step.col = j;
      }
      if (step.row < 0 || step.mult == 0.0 || !std::isfinite(step.mult)) break;
      add(step);
      ++c.joins;
      if (A.end(step.col) - A.begin(step.col) >= 3) ++c.joins_long, long_join = true;
      Cut cut;
      if (!h.try_cut(0.0, &cut)) continue;
      // The first cut ends the path, taken or not. It is taken with the aggregation's rounding in the side.
      bool moved = false;
      const bool in_time = !over();
      const double b = in_time ? h.cover_residuals(&moved) : 0.0;
      if (std::isnan(b)) {
        ++c.open;
      } else if (in_time && (b > 0.0 || moved) && !h.try_cut(b, &cut)) {
        ++c.weak;
      } else if (!in_time || over()) {
        ++c.late;
      } else {
        cut.origin = kMirRetryOrigin;
        out.push_back(std::move(cut));
        ++c.cuts, c.cuts_long += long_join;
      }
      break;
    }
  }
  c.budget_stops = h.work_count_ >= budget && !retry_.paths.empty();
  retry_work_ = c.work = h.work_count_;
  work_count_ += retry_work_;
  add_mir_retry_counts(c);
}

// Two-row aggregations through an integer column (MILP_MIR_PAIRS, default off): the start row and one tight
// row that eliminates an integer column of the start row whose LP value is strictly between its bounds, each
// tried for a c-MIR cut; every such column and every tight row, not one choice per step as on the paths.
// roll3000 (integers in {0, 1, 2} linking demand rows, activation rows and covers): the c-MIR separator alone
// reaches 12122 with the paths and 12510 with these pairs (the paths' integer elimination, one column and one
// row per step, finds none of it; rows of up to 30 entries alone neither); root bound of the whole loop
// 12430 -> 12611 (deterministic, mean of three seeds). Not in separate_chunked (MILP_MIR_PAR).
void MirSeparator::aggregate_pairs(Index i0, double sign, std::vector<Cut>& out) {
  clear_agg();
  add_row(i0, sign);
  pair_cols_.clear();
  // Modes (MILP_MIR_PAIRS): 1 general integers, 2 binaries too, 4 continuous columns only, 5 / 6 = 1 / 2 with the
  // continuous ones. Continuous: b1c1s1 (lot sizing with setup times), c-MIR alone by rows added to a start row,
  // root bound: 0: 8677, 1: 10928, 12: 15313 (optimum 24544.25). The paths add one row per step for one
  // column; stronger bounds are known to be reachable with fewer rows.
  const bool ints = (pair_mode_ & 3) != 0, conts = (pair_mode_ & 4) != 0;
  for (Index j : nz_) {
    if (j >= n_ || agg_[j] == 0.0) continue;
    if (is_int(j)) {
      if (!ints || ((pair_mode_ & 3) == 1 && upper(j) - lower(j) <= 1.0)) continue;
    } else if (!conts) {
      continue;
    }
    if (std::min(ctx_->x[j] - lower(j), upper(j) - ctx_->x[j]) <= 1e-6) continue;
    pair_cols_.push_back({j, agg_[j]});
  }
  // A pair is tried from its first start row only (the other order is the same aggregation), if that row saw
  // this one as a partner: tight and not a variable bound row (build_tight).
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();
  const bool partner = row_dist_[i0] <= kTightDist && R.end(i0) - R.begin(i0) != 2;
  for (const auto& [j, aj] : pair_cols_) {
    use_tight(j);
    int tried = 0;
    for (Index t = tight_beg_[j]; t < tight_end_[j] && tried < pair_rows_; ++t) {
      const Index r = tight_[t].r;
      if (r >= ctx_->num_problem_rows) continue;  // cut rows (MILP_MIR_CUTROWS): the paths only
      if (r == i0 || (pair_done_[r] && partner)) continue;
      ++tried;
      ++pair_tried_;
      clear_agg();
      add_row(i0, sign);
      add_row(r, -aj / tight_[t].val);
      zero_agg(j);  // exact elimination
      Cut cut;
      if (try_cut(0.0, &cut)) out.push_back(std::move(cut)), ++pair_found_;
      if (static_cast<double>(work_count_) >= pair_budget_) return;
    }
  }
}

// The set-packing rows (binaries with sum <= 1 or = 1, up to a common factor), and whether another row is long.
void MirSeparator::long_setup() {
  long_built_ = true, long_on_ = false;
  const MipProblem& p = ctx_->p;
  const SparseMatrix& R = ctx_->lp.scaled_row_matrix();
  const Index m0 = ctx_->num_problem_rows;
  long_pack_.assign(m0, 0);
  for (Index i = 0; i < m0; ++i) {
    const Index len = R.end(i) - R.begin(i);
    if (len < 2) continue;
    const double v = R.value[R.begin(i)];
    bool pack = v != 0.0;
    for (Index k = R.begin(i); k < R.end(i) && pack; ++k) {
      const Index j = R.index[k];
      pack = R.value[k] == v && p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0;
    }
    const double a = v * ctx_->lp.row_unscale(i);
    long_pack_[i] = pack && (a > 0.0 ? p.row_ub[i] : p.row_lb[i]) == a;
    long_on_ = long_on_ || (len > long_row_ && !long_pack_[i]);
  }
}

// MILP_MIR_LONG (T-0714; 50 by default since T-1092): c-MIR cuts from two tight rows, no set-packing rows, the second
// with the multiplier that eliminates a column strictly inside its bounds. Line planning (blp-ic98): the covering
// rows of neighbouring edges share most of their lines, so little is left of two of them; the pairs with the tight
// set-packing rows instead end below the root bound without the step. At the LP point only the columns off their
// bounds (the support, 50 to 100 of a row's 500 to 5000 entries) decide a cut's violation, the slacks of tight rows
// being 0: every distinct pair is rated there (long_rate), and the long_k_ best ones are aggregated in full, by the
// separator's own add_row / try_cut, which alone make the cuts.
double MirSeparator::long_rate(double len) {
  const size_t n = long_a_.size();
  double beta = 0.0, amax = 0.0;
  for (size_t k = 0; k < n; ++k) beta += long_a_[k] * long_z_[k], amax = std::max(amax, std::abs(long_a_[k]));
  double deltas[8];
  int nd = 0;
  for (size_t k = 0; k < n && nd < 8; ++k) {
    const double d = std::abs(long_a_[k]);
    if (d < 1e-6 * amax || d < 1e-9) continue;
    bool dup = false;
    for (int e = 0; e < nd; ++e) dup = dup || std::abs(deltas[e] - d) <= 1e-9 * d;
    if (!dup) deltas[nd++] = d;
  }
  double best = 0.0, best_d = 0.0;
  auto rate = [&](double d) {
    const double bd = beta / d, fl = std::floor(bd), f0 = bd - fl;
    if (std::abs(bd) > 1e8 || f0 < 1e-4 || f0 > 0.999) return;
    const double s = 1.0 / (1.0 - f0);
    double act = -fl, norm = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const double q = long_a_[k] / d, fq = std::floor(q);
      const double g = fq + std::max(0.0, q - fq - f0) * s;
      act += g * long_z_[k], norm += g * g;
    }
    work_count_ += static_cast<long long>(n);
    if (act <= 0.0 || norm <= 0.0) return;
    // The norm over the whole row, as if the support were a sample of it.
    const double e = act / std::sqrt(norm / static_cast<double>(n) * std::max(len, static_cast<double>(n)));
    if (e > best) best = e, best_d = d;
  };
  for (int e = 0; e < nd; ++e) rate(deltas[e]);
  if (const double d = best_d; d > 0.0) rate(d / 2.0), rate(d / 4.0), rate(d / 8.0);
  return best;
}

void MirSeparator::separate_long(std::vector<Cut>& out) {
  if (!long_built_) long_setup();
  if (!long_on_) return;
  const MipProblem& p = ctx_->p;
  const DualSimplex& lp = ctx_->lp;
  const SparseMatrix& R = lp.scaled_row_matrix();
  const Index m0 = ctx_->num_problem_rows;
  const long long w0 = work_count_;
  const double nnz = static_cast<double>(std::max<size_t>(p.A.index.size(), 20000));
  // The first half of the budget is the rating's, so that some of it is left for the cuts.
  const double cap = long_work_ * ctx_->work_scale * nnz;
  double budget = static_cast<double>(w0) + 0.5 * cap;
  auto in_budget = [&] { return static_cast<double>(work_count_) < budget && !interrupted_or_expired(); };
  // The support: per integer column off its closest bound the distance z (complemented there: a -> -a), as transform.
  constexpr Index kAtBound = -1, kOpen = -2;  // kOpen: a row with such a column is left out
  std::vector<Index> pos(n_, kAtBound);
  std::vector<double> z;
  std::vector<char> comp;
  for (Index j = 0; j < n_; ++j) {
    const double l = lower(j), u = upper(j), x = ctx_->x[j];
    if (l == u) continue;
    const bool c = !is_finite(l) || (is_finite(u) && u - x < x - l);
    const double d = c ? u - x : x - l;
    if (d <= 1e-6) continue;
    if (!is_int(j) || !is_finite(d)) {
      pos[j] = kOpen;
      continue;
    }
    pos[j] = static_cast<Index>(z.size());
    z.push_back(d), comp.push_back(c);
  }
  const Index nf = static_cast<Index>(z.size());
  // The tight rows on the support, by row and by column.
  struct Entry { Index at; double a; };  // at: the column's place (by row) or the row's (by column)
  std::vector<Index> rows, beg{0};
  std::vector<Entry> ent;
  for (Index i = 0; i < m0; ++i) {
    if (row_dist_[i] > kTightDist || R.end(i) - R.begin(i) < 2 || long_pack_[i]) continue;
    const double us = lp.row_unscale(i);
    bool ok = true;
    for (Index k = R.begin(i); k < R.end(i) && ok; ++k) {
      const Index f = pos[R.index[k]];
      ok = f != kOpen;
      if (f >= 0) ent.push_back({f, R.value[k] * us});
    }
    work_count_ += R.end(i) - R.begin(i);
    if (!ok || static_cast<Index>(ent.size()) == beg.back()) {
      ent.resize(beg.back());
      continue;
    }
    rows.push_back(i), beg.push_back(static_cast<Index>(ent.size()));
  }
  const Index nr = static_cast<Index>(rows.size());
  std::vector<Index> cbeg(nf + 1, 0), next;
  std::vector<Entry> cent(ent.size());
  for (const Entry& e : ent) ++cbeg[e.at + 1];
  for (Index f = 0; f < nf; ++f) cbeg[f + 1] += cbeg[f];
  next = cbeg;
  for (Index t = 0; t < nr; ++t) {
    for (Index k = beg[t]; k < beg[t + 1]; ++k) cent[next[ent[k].at]++] = {t, ent[k].a};
  }
  std::vector<Index> col_of(nf);
  for (Index j = 0; j < n_; ++j) {
    if (pos[j] >= 0) col_of[pos[j]] = j;
  }
  struct Cand { double rate; Index s, t, f; double ratio, sign; };
  struct Pair { Index t; double ratio; Index f; };
  std::vector<Cand> cand;
  std::vector<Pair> pairs;
  std::vector<double> as(nf, 0.0), ar(nf, 0.0);
  long long nstart = 0, rated = 0;
  for (Index s = 0; s < nr && in_budget(); ++s) {
    const Index i0 = rows[s], len0 = R.end(i0) - R.begin(i0);
    if (len0 <= long_len_) continue;
    ++nstart;
    pairs.clear();
    for (Index k = beg[s]; k < beg[s + 1]; ++k) {
      as[ent[k].at] = ent[k].a;
      for (Index c = cbeg[ent[k].at]; c < cbeg[ent[k].at + 1]; ++c) {
        if (cent[c].at != s) pairs.push_back({cent[c].at, ent[k].a / cent[c].a, ent[k].at});
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
      return a.t != b.t ? a.t < b.t : a.ratio != b.ratio ? a.ratio < b.ratio : a.f < b.f;
    });
    work_count_ += static_cast<long long>(pairs.size());
    Index at = -1;  // the row in ar
    for (size_t q = 0; q < pairs.size() && in_budget(); ++q) {
      const Pair& pr = pairs[q];
      if (q > 0 && pairs[q - 1].t == pr.t && std::abs(pairs[q - 1].ratio - pr.ratio) <= 1e-9 * std::abs(pr.ratio)) continue;
      if (pr.t != at) {
        if (at >= 0) for (Index k = beg[at]; k < beg[at + 1]; ++k) ar[ent[k].at] = 0.0;
        at = pr.t;
        for (Index k = beg[at]; k < beg[at + 1]; ++k) ar[ent[k].at] = ent[k].a;
      }
      const Index total = beg[s + 1] - beg[s] + beg[at + 1] - beg[at];
      const double len = static_cast<double>(len0 + R.end(rows[at]) - R.begin(rows[at]));
      for (const double sign : {1.0, -1.0}) {
        if (!is_finite(sign > 0.0 ? p.row_ub[i0] : p.row_lb[i0])) continue;
        long_a_.clear(), long_z_.clear();
        auto put = [&](Index f, double a) {
          if (f != pr.f && std::abs(a) > 1e-9) long_a_.push_back(comp[f] ? -a : a), long_z_.push_back(z[f]);
        };
        for (Index k = beg[s]; k < beg[s + 1]; ++k) put(ent[k].at, sign * (ent[k].a - pr.ratio * ar[ent[k].at]));
        for (Index k = beg[at]; k < beg[at + 1]; ++k) {
          if (as[ent[k].at] == 0.0) put(ent[k].at, -sign * pr.ratio * ent[k].a);
        }
        work_count_ += total;
        ++rated;
        if (long_a_.empty()) continue;
        const double e = long_rate(len * static_cast<double>(long_a_.size()) / static_cast<double>(total));
        if (e > 1e-4) cand.push_back({e, s, pr.t, pr.f, pr.ratio, sign});
      }
    }
    if (at >= 0) for (Index k = beg[at]; k < beg[at + 1]; ++k) ar[ent[k].at] = 0.0;
    for (Index k = beg[s]; k < beg[s + 1]; ++k) as[ent[k].at] = 0.0;
  }
  const long long wrate = work_count_ - w0;
  const size_t violated = cand.size(), keep = std::min(cand.size(), static_cast<size_t>(long_k_));
  std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(), [](const Cand& a, const Cand& b) {
    return a.rate != b.rate ? a.rate > b.rate : a.s != b.s ? a.s < b.s : a.t != b.t ? a.t < b.t
           : a.ratio != b.ratio ? a.ratio < b.ratio : a.sign < b.sign;
  });
  cand.resize(keep);
  budget = static_cast<double>(w0) + cap;
  long long tried = 0, found = 0;
  for (const Cand& c : cand) {
    if (!in_budget()) break;
    clear_agg();
    add_row(rows[c.s], c.sign);
    add_row(rows[c.t], -c.sign * c.ratio);
    zero_agg(col_of[c.f]);  // exact elimination
    Cut cut;
    ++tried;
    if (try_cut(0.0, &cut)) out.push_back(std::move(cut)), ++found;
  }
  if (std::getenv("MILP_MIR_LONG_STATS")) {
    std::fprintf(stderr,
                 "MIR_LONG round %d: %lld start rows, support %d, %lld pairs rated, %zu violated, %lld tried, %lld cuts,"
                 " work %lld + %lld of %.0f (paths %lld)\n",
                 ctx_->round, nstart, static_cast<int>(nf), rated, violated, tried, found, wrate,
                 work_count_ - w0 - wrate, cap, w0);
  }
}

// sum_i rho_i a_ij over column j alone (rho_i: the logicals' entries in tab_), error-free up to about 2^-100 of its
// terms; 0 where that error hides the sign (on a column at 1e15 such an entry is worth 1e-15 of those terms).
double MirSeparator::open_entry(Index j) const {
  const SparseMatrix& A = ctx_->lp.scaled_col_matrix();
  ExactSum s;
  for (Index k = A.begin(j); k < A.end(j); ++k) {
    const Index i = A.index[k];
    if (const double r = tab_[n_ + i]; r != 0.0) s.prod(r, A.value[k] * ctx_->lp.row_unscale(i));
  }
  const double v = s.h + s.l;
  return std::abs(v) <= s.err(v) ? 0.0 : v;
}

bool MirSeparator::exact_structurals(double amax) {
  const DualSimplex& lp = ctx_->lp;
  const SparseMatrix& R = lp.scaled_row_matrix();
  // Every row's terms rho_i a_ik (rho_i: the logical's entry, exact; a_ik the model's coefficient, exactly
  // R.value * row_unscale) summed per column with their errors: TwoProduct (fma) and TwoSum, the error in tlo_. tnz_
  // holds every column of the rows with rho_i != 0 (pivot_row lists them all), the structurals first (ascending).
  // MILP_MIR_BETA_EXACT (track): also the magnitudes and count of the errors that tlo_ sums (tableau_residuals).
  const bool track = tround_ && bexact_;
  for (Index j : tres_nz_) tres_[j] = 0.0, tres_err_[j] = 0.0;
  tres_nz_.clear();
  for (Index j : tnz_) {
    if (j < n_) continue;
    const double r = tab_[j];
    if (r == 0.0) continue;
    const Index i = j - n_;
    const double us = lp.row_unscale(i);
    for (Index k = R.begin(i); k < R.end(i); ++k) {
      const Index c = R.index[k];
      const double a = R.value[k] * us;
      const double p = r * a, pe = std::fma(r, a, -p);
      const double s = thi_[c] + p, z = s - thi_[c];
      const double es = (thi_[c] - (s - z)) + (p - z);
      tlo_[c] += pe + es;
      thi_[c] = s;
      if (track) tabs_[c] += std::abs(pe) + std::abs(es), ++tcnt_[c];
    }
  }
  // The LP's entries are taken as exact by the derivation (the identity sum_j t_j x_j = 0 holds within sum_j |e_j|
  // |x_j|, e_j their errors): taken from here when that can matter, sum_j |e_j| max(1, |x_j|, |l_j|, |u_j|) (finite
  // bounds) above 0.5e-10 amax (as round_cut's threshold). Otherwise the row stays as the LP computed it (the cuts
  // as without the switch).
  const double* x = ctx_->x;
  double dev = 0.0;
  for (Index j : tnz_) {
    if (j >= n_) break;
    const double e = (thi_[j] + tlo_[j]) - tab_[j];
    if (e == 0.0) continue;
    double w = std::max(1.0, std::abs(x[j]));
    if (is_finite(lower(j))) w = std::max(w, std::abs(lower(j)));
    if (is_finite(upper(j))) w = std::max(w, std::abs(upper(j)));
    dev += std::abs(e) * w;
  }
  const bool take = tround_ && dev > 0.5e-10 * amax;
  for (Index j : tnz_) {
    if (j >= n_) break;
    const double t = thi_[j] + tlo_[j], v0 = take ? t : tab_[j];
    if (take) tab_[j] = t;
    // MILP_TMIR_DROPVAL=2: dev has no bound for a column without one, so there an entry that is mostly error or tiny
    // (its sign decides which bound relaxes it) is the exact one in any case.
    if (open_exact_ && (t != 0.0 || v0 != 0.0) && (!is_finite(lower(j)) || !is_finite(upper(j))) &&
        (std::abs(t) <= 1e-15 * amax || std::abs(t - v0) > kOpenEntryErr * std::abs(t))) {
      const double v = open_entry(j);
      open_changed_ |= v != v0;
      tab_[j] = v;
    }
    if (track) {  // the exact sum thi + tlo minus the entry used, and the bound on that difference's own rounding
      const double dh = thi_[j] - tab_[j], r = dh + tlo_[j];
      const double er = std::ldexp(std::abs(dh) + std::abs(r), -52) +
                        static_cast<double>(2 * tcnt_[j] + 4) * std::ldexp(tabs_[j], -53);
      if (r != 0.0 || er != 0.0) tres_[j] = r, tres_err_[j] = er, tres_nz_.push_back(j);
      tabs_[j] = 0.0, tcnt_[j] = 0;
    }
    thi_[j] = 0.0, tlo_[j] = 0.0;
  }
  if (tmir_exact_debug())
    std::fprintf(stderr, "TMIR-EXACT: row deviation %.6g amax %.6g: %s\n", dev, amax, take ? "exact" : "LP's");
  return take;
}

void MirSeparator::separate_tableau(std::vector<Cut>& out) {
  const MipProblem& p = ctx_->p;
  DualSimplex& lp = ctx_->lp;
  const double* x = ctx_->x;
  const Index m = lp.num_rows();
  std::vector<std::pair<double, Index>> cand;
  for (Index j : lp.basic_vars()) {
    if (j >= n_ || !p.is_int[j]) continue;
    const double f = x[j] - std::floor(x[j]);
    if (f < 0.01 || f > 0.99) continue;
    cand.emplace_back(std::abs(f - 0.5), j);
  }
  std::sort(cand.begin(), cand.end());
  static const size_t kRows = static_cast<size_t>([] {
    const char* v = std::getenv("MILP_TMIR_ROWS");
    return v ? std::atoi(v) : 50;
  }());
  if (cand.size() > kRows) cand.resize(kRows);
  tab_.assign(n_ + m, 0.0);
  tnz_.clear();
  // MILP_TMIR_EXACT (T-0415, on): scaled_near_parallel 4120001 #11540 (rows r1 at 1.2e10 and r2 at 7.6e10, nearly
  // parallel, both tight at the optimum) lost its optimum to a tmir cut violated there by 0.087. The row of b0 has
  // the logicals' entries 4.3e4 and -6.8e3, terms of 5.2e14 that cancel; the LP's entry for p5 (2.68e8 at the
  // optimum) was -1.27e-10 where the exact sum of its terms (up to 3.9e6) is -8.34e-11, so the identity was off by
  // 0.0117 there (exact_structurals), and the cut's own arithmetic lost the rest: the side's terms of 5.2e14 (ulp
  // 0.06) and p5's coefficient, a residue of 2^-29 of the two logicals' 3.8e6 terms, times p5's 2.68e8 (round_cut).
  // Both taken only where they matter; elsewhere the cuts are those without the switch.
  const bool exact = tmir_exact_enabled();
  const int dropval = tmir_dropval_mode();
  tround_ = exact;
  open_exact_ = dropval == 2;
  if (exact || open_exact_) thi_.assign(n_, 0.0), tlo_.assign(n_, 0.0);
  if (exact && bexact_) {  // MILP_MIR_BETA_EXACT: the entries' differences to their exact sums (tableau_residuals)
    tres_.assign(n_, 0.0), tres_err_.assign(n_, 0.0), tabs_.assign(n_, 0.0), tcnt_.assign(n_, 0);
    tres_nz_.clear();
  }
  if (exact) {
    chi_.assign(n_, 0.0), clo_.assign(n_, 0.0), cabs_.assign(n_, 0.0), csum_.assign(n_, 0.0), ccnt_.assign(n_, 0);
    cnz_.clear();
  }
  const long long nnz = static_cast<long long>(p.A.index.size());
  const long long budget = static_cast<long long>(kWorkPerNnz * static_cast<double>(std::max<long long>(nnz, 20000)));
  for (size_t r = 0; r < cand.size(); ++r) {
    const Index jb = cand[r].second;
    if (work_count_ >= budget) {
      if (ctx_->tableau_rows_left) *ctx_->tableau_rows_left = static_cast<long long>(cand.size() - r);
      break;
    }
    for (Index j : tnz_) tab_[j] = 0.0;
    tnz_.clear();
    if (!lp.tableau_row(jb, tab_, tnz_)) continue;
    work_count_ += 4 * static_cast<long long>(tnz_.size());
    double amax = 0.0;
    for (Index j : tnz_) amax = std::max(amax, std::abs(tab_[j]));
    if (ctx_->tableau_max_struct >= 0) {  // MILP_TMIR_DENSE (T-0945; the reason at Search::separate_node)
      const double tiny = 1e-11 * std::max(1.0, amax);  // the base's drop level (below)
      Index ns = 0;
      for (Index j : tnz_) ns += j < n_ && std::abs(tab_[j]) > tiny;
      if (ns > ctx_->tableau_max_struct) {
        if (ctx_->tableau_dense_rows) ++*ctx_->tableau_dense_rows;
        continue;
      }
    }
    open_changed_ = false;
    if ((exact || open_exact_) && exact_structurals(amax)) {
      amax = 0.0;
      for (Index j : tnz_) amax = std::max(amax, std::abs(tab_[j]));
    }
    bool kf_row = false, kf_cut = false;  // MILP_TMIR_KEEPFREE decides in this row; a cut was made in it then
    // MILP_TMIR_DROPVAL=2 changes this row (on a column, not only on logicals); a cut was made in it then
    bool dv_row = open_changed_, dv_col = open_changed_, dv_cut = false;
    for (double sign : {1.0, -1.0}) {
      clear_agg();
      keep_int_ = false;
      bool kept = false;  // MILP_TMIR_DROPVAL=2: an entry stays that 1 leaves out
      if (exact) base_sum_ = ExactSum{};
      tsign_ = sign;
      // The base is the identity sum_j t_j x_j = 0 (structurals and logicals) as sum agg_j x_j
      // <= b. A tiny entry is left out only with its bound: sum_rest <= -a x_j <= -a l_j (a > 0)
      // or -a u_j (a < 0); without a finite bound only at the rounding level of the row itself.
      // Dropping entries up to 1e-11 max |t_j| without the bound made the cuts invalid where a
      // logical has a huge range (neos-4413714-turia, a budget row with rhs 9e8: node cuts
      // violated by the known optimum by up to 0.004, the search reported the bound 46.47 above
      // the optimum 45.37). MILP_TMIR_DROP=1: the old drop.
      // That rounding level is the row's, not the column's: an entry of 4e-14 on a logical at 5e8 is a term of
      // 2e-5, and the base inequality without it was violated by that much at the optimum (search fuzz, implied
      // 1780003 #9434: node cuts closed the optimum's node, OPTIMAL -11050.48 against -17516.45; conflict 1780001
      // #11498, a free column at -2.9e8: 0 against -9). MILP_TMIR_DROPVAL
      // (T-0188, the default; =0 restores the old drop): such an entry is left out only when |t_j| max(1, |x_j|)
      // <= 1e-9 (x_j its LP value); otherwise it stays in the row (the bound substitution takes its finite bound; a
      // free column gives no cut).
      // A nonbasic free column has the LP value 0, so that test passes whatever the column is worth elsewhere: search
      // fuzz, conflict 5070022 #1595 (T-0515), an entry of -6.9e-14 on a free column at 9.67e8 at the optimum, a term
      // of -6.6e-5 that the base inequality lost (OPTIMAL -3.82 against -6). MILP_TMIR_KEEPFREE (T-0517, the default
      // since T-0551; =0 restores the old drop): an entry of a column with both bounds infinite stays in the row,
      // whatever its size.
      // The same holds for a column or a logical with a bound on the other side only: at its bound it passes that test
      // too. T-0758's generator, case149 (tests/data/regression/t0763_case149.mps): a column in units of 2^-57 without
      // an upper bound, an entry of -1.4e-17 left out, and the cut removes integer points by 6.4. MILP_TMIR_DROPVAL=2
      // (T-0763): an entry without a finite relaxing bound stays in the row, whatever its size, so the cut's
      // coefficients hold it and clean_cut decides. Two things belong to that. The LP's entry at this level is mostly
      // its own rounding, often with the wrong sign: exact_structurals takes the exact one, and one that is exactly 0
      // is left out with nothing lost. And an integer column's tiny negative entry has the fraction 1.0 in doubles,
      // which loses the term again in the c-MIR function: such a row's cuts take the fractions from their safe side
      // (keep_int_; cut_frac.hpp).
      double b = 0.0;
      static const bool old_drop = std::getenv("MILP_TMIR_DROP") != nullptr;
      const bool keepfree = tmir_keepfree_enabled();
      const double tiny = 1e-11 * std::max(1.0, amax);
      for (Index j : tnz_) {
        const double v = tab_[j];
        if (v == 0.0) continue;
        if (std::abs(v) <= tiny) {
          if (old_drop) continue;
          const double a = sign * v;
          const double bnd = a > 0 ? lower(j) : upper(j);
          if (is_finite(bnd)) {
            b -= a * bnd;
            if (exact) base_sum_.prod(-a, bnd);
            continue;
          }
          if (std::abs(v) <= 1e-4 * tiny && (!dropval || std::abs(v) * std::max(1.0, std::abs(x[j])) <= 1e-9)) {
            const bool free_col = !is_finite(lower(j)) && !is_finite(upper(j));
            kf_row = kf_row || free_col;
            if (dropval == 2) {
              kept = dv_row = true;
              dv_col = dv_col || j < n_;
              keep_int_ = keep_int_ || is_int(j);
            } else if (!(keepfree && free_col)) {
              continue;
            }
          }
        }
        mark_[j] = 1;
        nz_.push_back(j);
        agg_[j] = sign * v;
      }
      const size_t made = out.size();
      Cut cut;
      // With a kept entry the cut may have a coefficient that clean_cut can only refuse: not handed on then.
      auto add_cut = [&](const char* origin) {
        if (kept) {
          Cut c = cut;
          if (!clean_cut(c, p.col_lb, p.col_ub, std::numeric_limits<Index>::max())) return;
        }
        cut.origin = origin;
        out.push_back(std::move(cut));
      };
      if (try_cut(b, &cut)) add_cut("tmir");
      if (knapsack_ && try_knapsack(&cut, b)) add_cut("tcover");
      kf_cut = kf_cut || (kf_row && out.size() > made);
      dv_cut = dv_cut || (dv_row && out.size() > made);
    }
    if (kf_row) count_tmir_keepfree(kf_cut);
    if (dv_row) count_tmir_dropval(dv_col, dv_cut);
  }
  for (Index j : tnz_) tab_[j] = 0.0;
  tnz_.clear();
  for (Index j : tres_nz_) tres_[j] = 0.0, tres_err_[j] = 0.0;
  tres_nz_.clear();
  tround_ = open_exact_ = keep_int_ = false;
}

void MirSeparator::separate_mcf(std::vector<Cut>& out) {
  if (!net_built_) {
    const auto t0 = clock_now();
    net_ = detect_mcf_network(ctx_->p);
    net_built_ = true;
    if (!net_.empty()) {
      McfCounts c;
      (net_.rule == 2 ? c.nets2 : c.nets1) = 1;
      count_mcf(c);
      if (mcf_modules_enabled()) mcf_search_ = std::make_unique<McfModuleSearch>(ctx_->p, net_);
    }
    if (std::getenv("MILP_MCF_DEBUG")) {
      const double secs = std::chrono::duration<double>(clock_now() - t0).count();
      Index ncap = 0;
      for (const auto& a : net_.arcs) ncap += a.cap_row >= 0;
      std::fprintf(stderr, "MCF network: %d nodes, %d commodities, %zu flow rows, %zu arcs (%d capacitated), detection %.4fs\n",
                   static_cast<int>(net_.num_nodes), static_cast<int>(net_.num_comms), net_.flow_rows.size(),
                   net_.arcs.size(), static_cast<int>(ncap), secs);
    }
  }
  if (net_.empty() || ctx_->round <= 0) return;
  const McfNetwork& N = net_;
  const Index V = N.num_nodes;
  const double* x = ctx_->x;
  DualSimplex& lp = ctx_->lp;
  const long long nnz = static_cast<long long>(ctx_->p.A.index.size());
  static const double work_per_nnz = [] { const char* v = std::getenv("MILP_MCF_WORK"); return v ? std::atof(v) : 200.0; }();
  const long long budget = static_cast<long long>(work_per_nnz * static_cast<double>(std::max<long long>(nnz, 20000)));
  // Contraction order of the arcs: uncapacitated first, then by decreasing relative slack of the capacity
  // row, then by increasing |dual| of a tight capacity row.
  std::vector<std::pair<double, Index>> order;
  for (Index a = 0; a < static_cast<Index>(N.arcs.size()); ++a) {
    const McfNetwork::Arc& arc = N.arcs[a];
    if (arc.tail < 0 || arc.head < 0 || arc.tail == arc.head) continue;
    double key;
    if (arc.cap_row < 0) {
      key = -1e30;
    } else {
      const Index c = arc.cap_row;
      const double side = std::max(std::abs(ctx_->p.row_lb[c]) * is_finite(ctx_->p.row_lb[c]),
                                   std::abs(ctx_->p.row_ub[c]) * is_finite(ctx_->p.row_ub[c]));
      const double rel = row_dist_[c] / (1.0 + side);
      key = rel > 1e-6 ? -1.0 - rel : std::abs(lp.reduced_cost(n_ + c));
    }
    order.emplace_back(key, a);
  }
  std::stable_sort(order.begin(), order.end());
  // Node sets: singletons, then the components of the contraction (at most half of the nodes).
  std::vector<Index> set_start{0}, set_nodes;
  for (Index v = 0; v < V; ++v) set_nodes.push_back(v), set_start.push_back(static_cast<Index>(set_nodes.size()));
  {
    std::vector<Index> parent(V);
    std::vector<std::vector<Index>> members(V);
    for (Index v = 0; v < V; ++v) parent[v] = v, members[v].assign(1, v);
    auto find = [&](Index a) {
      while (parent[a] != a) a = parent[a] = parent[parent[a]];
      return a;
    };
    const size_t max_listed = static_cast<size_t>(std::max<long long>(20 * nnz, 100000));
    for (const auto& [key, a] : order) {
      Index r1 = find(N.arcs[a].tail), r2 = find(N.arcs[a].head);
      if (r1 == r2) continue;
      if (members[r1].size() < members[r2].size()) std::swap(r1, r2);
      parent[r2] = r1;
      members[r1].insert(members[r1].end(), members[r2].begin(), members[r2].end());
      std::vector<Index>().swap(members[r2]);
      if (2 * members[r1].size() > static_cast<size_t>(V) || set_nodes.size() + members[r1].size() > max_listed) continue;
      set_nodes.insert(set_nodes.end(), members[r1].begin(), members[r1].end());
      set_start.push_back(static_cast<Index>(set_nodes.size()));
    }
  }
  std::vector<double> supply(N.num_comms, 0.0);
  std::vector<char> comm_listed(N.num_comms, 0);
  std::vector<Index> comms;
  std::vector<char> cap_added(N.arcs.size(), 0);
  std::vector<Index> caps, cross;
  const Index nsets = static_cast<Index>(set_start.size()) - 1;
  for (Index s = 0; s < nsets && work_count_ < budget; ++s) {
    // Net supply of each commodity in S at the LP point (flow row activity = -logical).
    comms.clear();
    for (Index t = set_start[s]; t < set_start[s + 1]; ++t) {
      const Index v = set_nodes[t];
      for (Index q = N.node_start[v]; q < N.node_start[v + 1]; ++q) {
        const McfNetwork::FlowRow& fr = N.flow_rows[q];
        if (!comm_listed[fr.comm]) comm_listed[fr.comm] = 1, comms.push_back(fr.comm);
        supply[fr.comm] += fr.mult * -x[n_ + fr.row];
      }
      work_count_ += N.node_start[v + 1] - N.node_start[v];
    }
    for (double sigma : {1.0, -1.0}) {
      // sigma = 1: sum_S (outflow - inflow) = supply; commodities with net demand (their inflow arcs need
      // capacity). sigma = -1: the negation; commodities with net supply.
      clear_agg();
      bool any = false;
      for (Index t = set_start[s]; t < set_start[s + 1]; ++t) {
        const Index v = set_nodes[t];
        for (Index q = N.node_start[v]; q < N.node_start[v + 1]; ++q) {
          const McfNetwork::FlowRow& fr = N.flow_rows[q];
          if (sigma * supply[fr.comm] > -1e-6) continue;
          add_row(fr.row, sigma * fr.mult);
          any = true;
        }
      }
      if (!any) continue;
      // Crossing flows with a negative coefficient: substitute their capacity rows.
      cross.clear();
      for (Index j : nz_) {
        if (j < n_ && N.col_arc[j] >= 0 && agg_[j] < -1e-9) cross.push_back(j);
      }
      caps.clear();
      for (Index j : cross) {
        const Index a = N.col_arc[j];
        const Index c = N.arcs[a].cap_row;
        if (c < 0 || cap_added[a] || agg_[j] >= -1e-9 || std::abs(N.col_cap[j]) < 1e-6) continue;
        cap_added[a] = 1, caps.push_back(a);
        add_row(c, -agg_[j] / N.col_cap[j]);
        zero_agg(j);
      }
      for (Index a : caps) cap_added[a] = 0;
      if (caps.empty()) continue;
      Cut cut;
      if (try_cut(0.0, &cut)) {
        cut.origin = "mcf";
        out.push_back(std::move(cut));
      }
      if (knapsack_ && try_knapsack(&cut)) {
        cut.origin = "mcf";
        out.push_back(std::move(cut));
      }
    }
    for (Index k : comms) supply[k] = 0.0, comm_listed[k] = 0;
  }
  mcf_ran_ = mcf_search_ && !mcf_yield_.stopped();
  if (mcf_ran_) separate_mcf_modules(set_start, set_nodes, budget, out);
}

void MirSeparator::note_module_yield(long long selected, long long binding) {
  if (!mcf_ran_ || mcf_yield_.judged()) return;  // no network, or judged already
  mcf_ran_ = false;
  McfCounts c;
  c.stops = mcf_yield_.add(selected, binding);
  c.judged = mcf_yield_.judged();
  if (c.judged > 0) count_mcf(c);
}

void MirSeparator::separate_mcf_modules(const std::vector<Index>& set_start, const std::vector<Index>& set_nodes,
                                        long long budget, std::vector<Cut>& out) {
  constexpr size_t kMaxBases = 200;  // per round
  const McfNetwork& N = net_;
  const long long w0 = work_count_;
  mcf_search_->run(ctx_->p, ctx_->x, set_start, set_nodes, budget, kMaxBases, &mcf_bases_);
  work_count_ += mcf_search_->work();
  McfCounts c;
  c.sets = mcf_search_->sets();
  for (const McfModuleSearch::Base& base : mcf_bases_) {
    clear_agg();
    for (const auto& [i, mult] : base.rows) add_row(i, mult);
    // The flows that cancel: inside the set, and on the arcs whose capacity row is in the base.
    for (Index j : nz_) {
      if (j < n_ && N.col_arc[j] >= 0 && std::abs(agg_[j]) <= 1e-12 * mcf_search_->weight(N.col_comm[j])) zero_agg(j);
    }
    work_count_ += static_cast<long long>(nz_.size());
    forced_delta_ = base.delta;
    Cut cut;
    const bool found = try_cut(0.0, &cut);
    forced_delta_ = 0.0;
    if (!found) continue;
    cut.origin = "mcfmod";
    out.push_back(std::move(cut));
    ++(base.in_place ? c.cuts_place : c.cuts_module);
    c.cuts_flow += base.flow_term;
  }
  clear_agg();
  c.work = work_count_ - w0;
  count_mcf(c);
  if (std::getenv("MILP_MCF_DEBUG")) {
    std::fprintf(stderr, "MCF modules: round %d, %lld node sets, %zu bases (best %.4g), %lld cuts (%lld with a flow term, "
                 "%lld by a capacity in place), work %lld of %lld\n", static_cast<int>(ctx_->round), c.sets, mcf_bases_.size(),
                 mcf_bases_.empty() ? 0.0 : mcf_bases_[0].violation, c.cuts_module + c.cuts_place, c.cuts_flow, c.cuts_place,
                 c.work, budget);
  }
}

// The separator stops after so many calls in a row without a cut, once they have cost this many times the matrix nonzeros
// (at least 20000). pg5_34's row (125 rows, a call costs a few thousand) has its first cut in round 6, when the variable
// bounds' cuts have made the LP point meet the least loads.
constexpr int kCaggIdle = 3;
constexpr long long kCaggIdleWork = 20;

void MirSeparator::separate_cancel_agg(std::vector<Cut>& out) {
  const double* x = ctx_->x;
  work_count_ += cagg_detect_work_;
  cagg_detect_work_ = 0;
  // A call's work: MILP_CANCEL_AGG_WORK (default 50) times the matrix nonzeros (at least 20000).
  static const double work_per_nnz = [] {
    const char* v = std::getenv("MILP_CANCEL_AGG_WORK");
    return v && *v ? std::atof(v) : 50.0;
  }();
  const long long nnz = static_cast<long long>(ctx_->p.A.index.size());
  const long long w0 = work_count_;
  const long long budget = w0 + static_cast<long long>(work_per_nnz * static_cast<double>(std::max<long long>(nnz, 20000)));
  std::vector<std::pair<double, size_t>> order;  // the slack at x, relative to the row's largest term
  for (size_t s = 0; s < cagg_rows_.size(); ++s) {
    const CancelAggRow& r = cagg_rows_[s];
    double slack = r.red_rhs, big = 1e-9;
    for (size_t k = 0; k < r.red_idx.size(); ++k) {
      slack -= r.red_val[k] * x[r.red_idx[k]];
      big = std::max(big, std::abs(r.red_val[k]));
    }
    work_count_ += static_cast<long long>(r.red_idx.size());
    order.emplace_back(slack / big, s);
  }
  std::sort(order.begin(), order.end());
  const size_t first = out.size();
  for (const auto& [slack, s] : order) {
    if (work_count_ >= budget) break;
    const CancelAggRow& r = cagg_rows_[s];
    // sum_k val_k x_k + sum_i mult_i s_i <= shift, s_i = -a_i x: the rows' sides are the logicals' bounds.
    clear_agg();
    auto put = [&](Index j, double v, double scale) {
      mark_[j] = 1, nz_.push_back(j);
      agg_[j] = v;
      if (cancel_ > 0.0) ascale_[j] = scale;
    };
    for (size_t k = 0; k < r.idx.size(); ++k) put(r.idx[k], r.val[k], r.scale[k]);
    for (const CancelAggRow::Term& t : r.rows) put(n_ + t.row, t.mult, std::abs(t.mult));
    work_count_ += static_cast<long long>(nz_.size());
    Cut cut;
    if (try_cut(r.shift, &cut)) {
      cut.origin = "cagg";
      out.push_back(std::move(cut));
    }
    if (knapsack_ && try_knapsack(&cut, r.shift)) {
      cut.origin = "cagg";
      out.push_back(std::move(cut));
    }
  }
  CancelAggCounts c;
  c.cuts = static_cast<long long>(out.size() - first);
  c.sepa_work = work_count_ - w0;
  if (c.cuts > 0) cagg_idle_ = 0, cagg_idle_work_ = 0;
  else ++cagg_idle_, cagg_idle_work_ += c.sepa_work;
  cagg_stopped_ = cagg_idle_ >= kCaggIdle && cagg_idle_work_ >= kCaggIdleWork * std::max<long long>(nnz, 20000);
  c.stopped = cagg_stopped_;
  add_cancel_agg_counts(c);
}

void MirSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  DualSimplex& lp = ctx.lp;
  ctx_ = &ctx;
  n_ = p.num_cols();
  work_count_ = retry_work_ = 0;
  if (mcf_ && (ctx.round <= 0 || (net_built_ && net_.empty()))) return;  // no network: skip the setup below
  if (cagg_) {
    if (ctx.round <= 0) return;
    if (!cagg_built_) {
      CancelAggRows found = detect_cancel_agg(p);
      cagg_built_ = true;
      cagg_rows_ = std::move(found.rows);
      CancelAggCounts c;
      c.calls = 1, c.fired = !cagg_rows_.empty(), c.detect_work = found.work;
      if (c.fired) c.components = found.components, c.sources = static_cast<long long>(cagg_rows_.size());
      for (const CancelAggRow& r : cagg_rows_) c.rows += static_cast<long long>(r.rows.size()), c.cancelled += r.cancelled;
      add_cancel_agg_counts(c);
      // Charged when there is a source row; without one (counted only) every work limit stays where it is without the
      // switch, and with it the search.
      if (c.fired) cagg_detect_work_ = found.work;
      if (std::getenv("MILP_CANCEL_AGG_DEBUG")) {
        std::fprintf(stderr,
                     "CANCEL_AGG: %d rows, %d cols: %d components, %d columns joined, %d clashes, %d inexact ratios, %zu"
                     " source rows; no side %d, no bound %d, multipliers %d, too long %d, too few %d, redundant %d; work"
                     " %lld (%zu nonzeros)\n",
                     static_cast<int>(p.num_rows()), static_cast<int>(n_), static_cast<int>(found.components),
                     static_cast<int>(found.joined), static_cast<int>(found.clashes), static_cast<int>(found.inexact),
                     cagg_rows_.size(), static_cast<int>(found.no_side), static_cast<int>(found.no_bound),
                     static_cast<int>(found.bad_mult), static_cast<int>(found.too_long),
                     static_cast<int>(found.too_few), static_cast<int>(found.redundant), found.work, p.A.index.size());
        for (size_t k = 0; k < cagg_rows_.size() && k < 3; ++k) {
          const CancelAggRow& r = cagg_rows_[k];
          std::fprintf(stderr, "CANCEL_AGG:   %zu rows, %d cancelled, %zu left (%zu of them continuous), rhs %.10g\n",
                       r.rows.size(), static_cast<int>(r.cancelled), r.idx.size(), r.subst.size(), r.red_rhs);
        }
      }
    }
    if (cagg_rows_.empty() || cagg_stopped_) return;
  }
  const long long call_t0 = depth_stats_level() > 0 ? now_ns() : 0;
  {
    const char* v = std::getenv("MILP_NO_AGGCOVER");
    knapsack_ = !(v && *v && v[0] != '0');
    // Opt-in (MILP_FLOWCOVER=1): at 120 s / 4 threads unitcal_7 went from 2/3 seeds solved to 0/3 (root bound
    // +0..10k, but a longer root), dev set / miplib_dev neutral.
    const char* f = std::getenv("MILP_FLOWCOVER");
    flowcover_ = use_flowcover_ && f && *f && f[0] != '0';
    const char* w = std::getenv("MILP_FC_WIN");
    fc_win_ = w ? std::atof(w) : 1e30;
  }
  bexact_ = mir_beta_exact_enabled();
  const Index m = lp.num_rows(), m0 = ctx.num_problem_rows;
  const SparseMatrix& R = lp.scaled_row_matrix();  // entry * row_unscale(row): the model's coefficient, exactly
  agg_.assign(n_ + m, 0.0);
  mark_.assign(n_ + m, 0);
  icoef_.assign(n_, 0.0);
  dense_.assign(n_, 0.0);
  imark_.assign(n_, 0);
  nz_.clear();
  inz_.clear();
  cancel_ = mir_cancel_rel();
  if (cancel_ > 0.0) ascale_.assign(n_ + m, 0.0), iscale_.assign(n_, 0.0);
  const Index max_len = mir_row_len();
  Index tried = 0;
  work_count_ = 0;
  const bool cut_rows = (cut_rows_ & 3) != 0 && (ctx.round > 0 || (cut_rows_ & 4) != 0);
  mrows_ = cut_rows ? m : m0;
  const Index mr = mrows_;
  cut_cand_.assign(par_ && ctx.round > 0 ? 0 : mr > m0 ? m0 : 0, 0);
  row_int_.assign(mr, 0);
  row_used_.assign(mr, 0);
  used_.clear();
  row_dist_.resize(mr);
  tight_beg_.assign(n_, -1);
  tight_end_.assign(n_, -1);
  tight_.clear();
  tight_fast_.resize(n_);  // each entry set when its list is built
  tight_pos_.clear();
  tight_due_.assign(n_, 0);
  bd_slot_.assign(n_, -1);
  bd_cache_.clear();
  term_slot_.assign(n_ + m, kTermNew);
  terms_.clear();
  own_ = this;
  lo_.resize(n_ + m), up_.resize(n_ + m), cls_.resize(n_ + m);
  for (Index j = 0; j < n_; ++j) {
    lo_[j] = p.col_lb[j], up_[j] = p.col_ub[j];
    cls_[j] = is_int_column(j) ? kClsInt : ctx.data.vlb[j].size() + ctx.data.vub[j].size() >= kBdCacheMin ? kClsVb : kClsCont;
  }
  // MILP_LOT_BOUNDS=1 (cut.hpp): a quantity z whose value here lies at one of its variable bounds (z <= 50 x, x a count of
  // lots) is continuous for this call, so that the bound is put in its place, as for a continuous column. Its lots then get
  // a coefficient of their own, and that one is rounded; z's own coefficient, mostly 1, has nothing to round.
  // Exact: an integer column is a continuous one with one more condition. A cut that never uses this condition holds for
  // the model without it, and so for the model; the bound put in is a row of the model. What must not happen is that one
  // step of a cut drops the condition and another one uses it. So the class set here is the only place that says so for the
  // call: whatever builds a cut asks is_int(j), never p.is_int[j], unless it is about binaries (no quantity is one).
  // Only on the aggregations of rows: not on tableau rows, networks or cancelling sums, which are separators of their own.
  if (!ctx.data.quantity.empty() && !tableau_ && !mcf_ && !cagg_) {
    const auto at_bound = [&](Index j) {
      const double x = ctx.x[j], eps = 1e-6 * std::max(1.0, std::abs(x));
      const auto at = [&](const VarBound& vb) { return std::abs(vb.constant + vb.coef * ctx.x[vb.y] - x) <= eps; };
      const std::vector<VarBound>& up = ctx.data.vub[j];
      const std::vector<VarBound>& low = ctx.data.vlb[j];
      return std::any_of(up.begin(), up.end(), at) || std::any_of(low.begin(), low.end(), at);
    };
    for (Index j = 0; j < n_; ++j) {
      if (ctx.data.quantity[j] && at_bound(j)) cls_[j] = kClsVb;
    }
  }
  for (Index j = n_; j < n_ + m; ++j) lo_[j] = lp.var_lower(j), up_[j] = lp.var_upper(j), cls_[j] = kClsCont;
  if (rowtol_) {  // MILP_CUT_ROWTOL: the problem rows integer points meet only within the tolerance (cut rows: none)
    row_inexact_.resize(m0);
    for (Index i = 0; i < m0; ++i) row_inexact_[i] = !cut_row_exact(p, lp, i);
  }
  if (carry_) {  // MILP_CUT_ROWTOL=64: the same rows, and the LP's cut rows with their carries
    row_carry_.assign(m, 0.0);
    for (Index i = 0; i < m; ++i) row_carry_[i] = i < m0 ? (cut_row_exact(p, lp, i) ? 0.0 : kCutRowTol) : lp.row_carry(i);
  }
  for (Index i = 0; i < mr; ++i) {
    ContTerm t;
    row_dist_[i] = bound_distance(n_ + i, &t);
  }
  if (dual_choice_) {
    double cn = 0.0;
    for (Index j = 0; j < n_; ++j) cn += p.cost[j] * p.cost[j];
    cn = std::max(std::sqrt(cn), 1e-9);
    row_dual_.resize(mr);
    for (Index i = 0; i < mr; ++i) row_dual_[i] = std::min(1.0, std::abs(lp.reduced_cost(n_ + i)) / cn);
  }
  if (flowcover_ && !tableau_) {
    row_minact_.assign(m0, 0.0);
    row_maxact_.assign(m0, 0.0);
    for (Index i = 0; i < m0; ++i) {
      double lo = 0.0, hi = 0.0;
      const double us = lp.row_unscale(i);
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        const Index j = R.index[k];
        const double v = R.value[k] * us;
        lo += v * (v > 0 ? p.col_lb[j] : p.col_ub[j]);
        hi += v * (v > 0 ? p.col_ub[j] : p.col_lb[j]);
      }
      row_minact_[i] = std::isnan(lo) ? -kInf : lo;
      row_maxact_[i] = std::isnan(hi) ? kInf : hi;
    }
    work_count_ += static_cast<long long>(p.A.index.size());
  }
  for (Index i = 0; i < mr; ++i) {
    for (Index k = R.begin(i); k < R.end(i) && !row_int_[i]; ++k) row_int_[i] = p.is_int[R.index[k]] && is_int(R.index[k]);
  }
  if (tableau_) {
    separate_tableau(out);
    clear_agg();
    return;
  }
  if (mcf_ || cagg_) {
    if (cagg_) separate_cancel_agg(out);
    else separate_mcf(out);
    clear_agg();
    return;
  }
  // MILP_MIR_MODE1_ADAPT: mode 1 paused or not for the whole call (mode1_update after it).
  const std::chrono::steady_clock::time_point t_call = mode1_params().stats ? std::chrono::steady_clock::now()
                                                                            : std::chrono::steady_clock::time_point{};
  m1_ = {};
  m1_skip_ = mode1_adapts() && m1_paused_;
  const long long nnz = static_cast<long long>(p.A.index.size());
  const double scale = ctx.work_scale * static_cast<double>(std::max<long long>(nnz, 20000));
  // MILP_MIR_WORK = w (default 4000): the work of one call in units of the matrix nonzeros (at least 20000).
  static const double work_per_nnz = [] { const char* v = std::getenv("MILP_MIR_WORK"); return v ? std::atof(v) : kWorkPerNnz; }();
  const long long budget = static_cast<long long>(work_per_nnz * scale);
  int_budget_ = static_cast<long long>(int_work_per_nnz_ * scale);
  {
    // Pure integer models only (neos-4738912-atrato, mixed: 2.3x the root cuts for the same bound, tree 70 s ->
    // TL); on mixed models paths through continuous columns already link the rows.
    bool pure = true;
    for (Index j = 0; j < n_ && pure; ++j) pure = p.is_int[j] || p.col_lb[j] == p.col_ub[j];
    if (!pure) int_budget_ = 0;
  }
  // Pass 0: rows with integer variables (or continuous ones with variable bounds); pass 1: purely
  // continuous rows (e.g. single-commodity flow balances), which reach integers by aggregation only.
  // Start rows used to be the first 5000 in index order: on large models (unitcal_7, 38k rows) the
  // same rows in every round. Now all rows, best first (as SCIP's aggregation separator: tight rows
  // with fractional integers, sparse ones first) until the work budget is used (MILP_MIR_ROW_ORDER=0:
  // index order; MILP_MIR_STARTS: a cap on the start rows). unitcal_7 root 19536281 -> 19564403.
  static const bool scored = [] { const char* v = std::getenv("MILP_MIR_ROW_ORDER"); return !(v && v[0] == '0'); }();
  starts_.clear();
  for (int pass = 0; pass < 2; ++pass) {
    for (Index i0 = 0; i0 < m0; ++i0) {
      const Index len = R.end(i0) - R.begin(i0);
      if (len < 1 || len > max_len) continue;
      bool has_int = false, movable = false;
      int nfrac = 0;
      for (Index k = R.begin(i0); k < R.end(i0); ++k) {
        const Index j = R.index[k];
        has_int = has_int || p.is_int[j] || !ctx.data.vlb[j].empty() || !ctx.data.vub[j].empty();
        movable = movable || std::min(ctx.x[j] - p.col_lb[j], p.col_ub[j] - ctx.x[j]) > 1e-6;
        if (p.is_int[j] && is_int(j)) nfrac += std::abs(ctx.x[j] - std::round(ctx.x[j])) > 1e-6;
      }
      if (has_int != (pass == 0) || (pass == 1 && !movable)) continue;
      double score = 0.0;
      if (scored) {
        const double tight = row_dist_[i0] <= kTightDist ? 1.0 : 1.0 / (1.0 + row_dist_[i0]);
        score = tight * (1.0 + static_cast<double>(nfrac)) / (1.0 + 0.01 * static_cast<double>(len));
      }
      starts_.push_back({static_cast<double>(pass) * 1e30 - score, i0});
    }
  }
  if (scored) std::stable_sort(starts_.begin(), starts_.end());
  static const Index max_starts = [] { const char* v = std::getenv("MILP_MIR_STARTS"); return v ? std::atoi(v) : 1 << 30; }();
  // MILP_MIR_SKIP_REPEAT: node separation (round 0), with bit 4 the root cut loops too; their paths then run on
  // this thread (below), the same cuts at any thread count.
  repeat_on_ = (repeat_mode_ & 3) != 0 && (ctx.round <= 0 || (repeat_mode_ & 4) != 0);
  clear_seen();
  repeats_ = 0;
  // MILP_MIR_DEPTH_YIELD: this call's cap from the earlier calls' counts; the paths count by depth (also for
  // MILP_MIR_DEPTH_STATS) and depth_end_call takes the counts after the start rows' loop.
  const bool dy_phase_ok = (dy_phase_ & (ctx.round > 0 ? 1 : 2)) != 0;
  depth_cap_ = dy_on_ && dy_phase_ok && dy_calls_ >= dy_min_calls_ ? depth_choose() : mir_max_aggr();
  call_depth_ = DepthCounts{};
  depth_acc_ = dy_on_ || depth_stats_level() > 0 ? &call_depth_ : nullptr;
  depth_time_ = depth_stats_level() > 0;
  tight_work_ = 0;
  retry_.clear();
  retry_log_ = ctx.mir_retry ? &retry_ : nullptr;
  if (par_ && ctx.round > 0 && !repeat_on_) {
    // Root cut loops only: node separation (round 0) stays sequential.
    separate_chunked(budget, max_starts, out);
    const long long path_work = work_count_;
    depth_end_call(ctx.round, call_t0, work_count_ >= budget);
    if (long_k_ > 0) separate_long(out);
    if (ctx.mir_retry) separate_retry(path_work, out);
    clear_agg();
    mode1_update(work_count_, t_call);
    return;
  }
  // The stop flag and the deadline are polled per start (neos-5104907-jarama: a node's separation ran 0.6 s past
  // the time limit).
  // With threads (root cut loops), the starts after the integer elimination window run on them, the same cuts
  // and work (separate_ordered; not with the cut rows' second sweep, which reads cut_cand_ of the paths).
  const bool ordered = ctx.threads > 1 && mr == m0 && !repeat_on_;
  for (size_t s = 0; s < starts_.size() && tried < max_starts && work_count_ < budget && !interrupted_or_expired(); ++s) {
    if (ordered && !(int_elim_ && ctx.expensive && ctx.round > 0 && work_count_ < int_budget_)) {
      separate_ordered(s, s + std::min(starts_.size() - s, static_cast<size_t>(max_starts - tried)), budget, out);
      break;
    }
    const Index i0 = starts_[s].second;
    ++tried;
    set_path_cap(s);
    if (is_finite(lo_[n_ + i0])) aggregate_path(i0, 1.0, out);   // the logical is -a x in [-row_ub, -row_lb]
    if (is_finite(up_[n_ + i0])) aggregate_path(i0, -1.0, out);
  }
  const long long path_work = work_count_;
  depth_end_call(ctx.round, call_t0, work_count_ >= budget);
  if (mr > m0) {
    // MILP_MIR_CUTROWS: the second sweep, see cut_rows_. Start rows in the same order, then (bit 2) the tight cut
    // rows themselves.
    const long long budget2 = work_count_ + std::min<long long>(budget, std::max<long long>(work_count_, 1));
    auto in_budget = [&] { return work_count_ < budget2 && !interrupted_or_expired(); };
    for (size_t s = 0; s < starts_.size() && in_budget(); ++s) {
      const Index i0 = starts_[s].second;
      // Bit 8: each path twice, with the cut rows of at most MILP_MIR_CUTROWS_SHORT (10) entries and, where a
      // longer one was passed over, with all of them.
      static const Index short_len = [] { const char* v = std::getenv("MILP_MIR_CUTROWS_SHORT"); return v ? static_cast<Index>(std::atoi(v)) : Index{10}; }();
      const Index len1 = (cut_rows_ & 8) != 0 ? short_len : Index{1 << 30};
      for (int side = 0; side < 2; ++side) {
        if ((cut_cand_[i0] & (1 << side)) == 0) continue;
        const double sg = side == 0 ? 1.0 : -1.0;
        aggregate_path(i0, sg, out, true, len1);
        if (path_saw_long_) aggregate_path(i0, sg, out, true);
      }
    }
    if ((cut_rows_ & 2) != 0) {
      for (Index i0 = m0; i0 < mr && in_budget(); ++i0) {
        const Index len = R.end(i0) - R.begin(i0);
        if (len < 1 || len > max_len || row_dist_[i0] > kTightDist) continue;
        if (is_finite(lo_[n_ + i0])) aggregate_path(i0, 1.0, out, true);
        if (is_finite(up_[n_ + i0])) aggregate_path(i0, -1.0, out, true);
      }
    }
  }
  if (pair_mode_ > 0 && ctx.round > 0) {
    // Root cut loops only, after the paths. Their work per call is at most pair_rel_ times the paths' (flat
    // loops, SepaContext::expensive off: pair_flat_rel_ times; neos-3381206-awhea's rows of 500 entries
    // used up the flat loop's work in three rounds) and pair_work_ per nonzero. Under such a budget the
    // start rows that gave a cut at their last try come first, the others in turn from where the last
    // call stopped; a start row without a cut is passed over for 1, 3, 7, ... calls.
    const double rel = ctx.expensive ? pair_rel_ : pair_flat_rel_;
    const double pair_cap = std::min(pair_work_ * scale, rel * static_cast<double>(std::max<long long>(work_count_, 1)));
    pair_budget_ = static_cast<double>(work_count_) + pair_cap;
    // The pairs take problem rows only (their per-row state is kept over the calls).
    if (mr > m0) std::erase_if(starts_, [&](const auto& st) { return st.second >= m0; });
    pair_done_.assign(m0, 0);
    pair_tried_ = pair_found_ = 0;
    if (static_cast<Index>(pair_next_.size()) != m0) {
      pair_next_.assign(m0, 0), pair_fail_.assign(m0, 0), pair_good_.assign(m0, 0), pair_call_ = 0, pair_cursor_ = 0;
    }
    ++pair_call_;
    const long long w0 = work_count_;
    const size_t ns = starts_.size();
    auto run = [&](Index i0) {
      const long long found0 = pair_found_;
      if (is_finite(p.row_ub[i0])) aggregate_pairs(i0, 1.0, out);
      if (is_finite(p.row_lb[i0])) aggregate_pairs(i0, -1.0, out);
      pair_done_[i0] = 1;
      if (pair_found_ > found0) {
        pair_fail_[i0] = 0, pair_good_[i0] = 1;
      } else {
        pair_fail_[i0] = std::min(pair_fail_[i0] + 1, 4), pair_good_[i0] = 0;
        pair_next_[i0] = pair_call_ + (1 << pair_fail_[i0]);
      }
    };
    auto in_budget = [&] { return static_cast<double>(work_count_) < pair_budget_ && !interrupted_or_expired(); };
    for (size_t s = 0; s < ns && in_budget(); ++s) {
      if (pair_good_[starts_[s].second]) run(starts_[s].second);
    }
    size_t visited = 0;
    for (; visited < ns && in_budget(); ++visited) {
      const Index i0 = starts_[(pair_cursor_ + visited) % ns].second;
      // A row passed over is not marked done: its pairs stay open to the rows that are tried.
      if (pair_done_[i0] || pair_call_ < pair_next_[i0]) continue;
      run(i0);
    }
    pair_cursor_ = ns > 0 ? (pair_cursor_ + visited) % ns : 0;
    if (std::getenv("MILP_MIR_PAIRS_STATS")) {
      std::fprintf(stderr, "PAIRS round %d: %lld tried, %lld cuts, work %lld of %.0f (paths %lld)\n", ctx.round, pair_tried_,
                   pair_found_, work_count_ - w0, pair_cap, w0);
    }
  }
  if (long_k_ > 0 && ctx.round > 0) separate_long(out);
  if (ctx.mir_retry) separate_retry(path_work, out);  // after all the others: their cuts and work as without it

  if (repeats_ > 0) g_repeats.fetch_add(repeats_, std::memory_order_relaxed);
  clear_agg();
  mode1_update(work_count_, t_call);
}

void MirSeparator::mode1_update(long long work, std::chrono::steady_clock::time_point t0) {
  const Mode1Params& prm = mode1_params();
  bool paused_now = false;
  if (mode1_adapts()) {
    if (m1_paused_) {
      m1_pause_skipped_ += m1_.skipped;
      if (m1_pause_skipped_ >= prm.retest) m1_paused_ = false, m1_since_ = 0;
    } else {
      m1_runs_ += m1_.runs, m1_wins_ += m1_.wins, m1_since_ += m1_.runs;
      if (m1_since_ >= prm.warmup) {
        paused_now = static_cast<double>(m1_wins_) < prm.rate * static_cast<double>(m1_runs_);
        if (paused_now) m1_paused_ = true, m1_pause_skipped_ = 0;
        m1_since_ = 0;
      }
    }
  }
  if (prm.stats) {
    Mode1Stats& s = mode1_stats();
    const int ph = ctx_->round > 0 ? 1 : 0;
    s.calls[ph] += 1, s.paused[ph] += m1_skip_, s.work[ph] += work;
    s.ns[ph] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    s.runs[ph] += m1_.runs, s.wins[ph] += m1_.wins, s.skipped[ph] += m1_.skipped, s.pauses[ph] += paused_now;
  }
}

void MirSeparator::prepare_helpers(int count) {
  while (static_cast<int>(helpers_.size()) < count) {
    helpers_.push_back(std::make_unique<MirSeparator>(tableau_, use_flowcover_, mcf_));
  }
  for (int t = 0; t < count; ++t) {
    MirSeparator& h = *helpers_[t];
    h.own_ = this;
    h.ctx_ = ctx_;
    h.n_ = n_;
    h.knapsack_ = knapsack_, h.flowcover_ = flowcover_, h.fc_win_ = fc_win_;
    h.bexact_ = bexact_;
    h.int_budget_ = int_budget_;
    h.int_elim_ = int_elim_, h.int_elim_min_ = int_elim_min_, h.int_elim_max_ = int_elim_max_;
    h.int_elim_general_ = int_elim_general_, h.dual_choice_ = dual_choice_, h.term_check_ = term_check_;
    h.skip_ = skip_, h.skip_check_ = skip_check_;
    h.knap_exit_ = knap_exit_, h.knap_exit_check_ = knap_exit_check_;
    h.depth_time_ = depth_time_, h.depth_acc_ = nullptr;
    h.retry_log_ = nullptr;
    h.agg_.assign(agg_.size(), 0.0);
    h.mark_.assign(mark_.size(), 0);
    h.cancel_ = cancel_;
    if (cancel_ > 0.0) h.ascale_.assign(agg_.size(), 0.0), h.iscale_.assign(n_, 0.0);
    h.icoef_.assign(n_, 0.0);
    h.dense_.assign(n_, 0.0);
    h.imark_.assign(n_, 0);
    h.bd_slot_.assign(n_, -1);
    h.bd_cache_.clear();
    h.term_slot_.assign(term_slot_.size(), kTermNew);
    h.terms_.clear();
    h.nz_.clear();
    h.inz_.clear();
    h.row_used_.assign(row_used_.size(), 0);
    h.used_.clear();
    h.tight_log_ = nullptr;
  }
}

void MirSeparator::separate_ordered(size_t s0, size_t end, long long budget, std::vector<Cut>& out) {
  // After the integer window a path eliminates continuous columns strictly inside their bounds only (the
  // choice in aggregate_path, the same expression): their tight lists are built now, unpaid (tight_due_).
  for (Index j = 0; j < n_; ++j) {
    if (tight_beg_[j] >= 0 || is_int(j)) continue;
    if (std::min(ctx_->x[j] - lower(j), upper(j) - ctx_->x[j]) > 1e-6) build_tight(j, false);
  }
  const int threads = std::max(1, ctx_->threads);
  prepare_helpers(threads);
  if (threads > 1 && (!pool_ || pool_->size() != threads)) pool_ = std::make_unique<WorkerPool>(threads);
  const size_t len = end - s0;
  if (ordered_.size() < len) ordered_.resize(len);
  const long long base = work_count_;
  std::atomic<size_t> next{0};
  std::atomic<long long> finished{0};  // work of the starts finished so far
  std::atomic<bool> stop{false};
  // The stop flag and the deadline belong to the calling thread (the pool's threads keep those of their start).
  const std::thread::id caller = std::this_thread::get_id();
  auto run = [&](int t) {
    MirSeparator& w = *helpers_[t];
    w.work_count_ = base;  // at or above int_budget_ (or the window is off): no path reads it
    while (!stop.load(std::memory_order_relaxed)) {
      if (std::this_thread::get_id() == caller && interrupted_or_expired()) {
        stop.store(true, std::memory_order_relaxed);
        break;
      }
      const size_t c = next.fetch_add(1);
      if (c >= len) break;
      OrderedStart& st = ordered_[c];
      st.cuts.clear();
      st.tight.clear();
      w.tight_log_ = &st.tight;
      if (depth_acc_) st.depth = DepthCounts{};
      w.depth_acc_ = depth_acc_ ? &st.depth : nullptr;
      st.retry.clear();
      w.retry_log_ = retry_log_ ? &st.retry : nullptr;
      w.set_path_cap(s0 + c);
      const long long w0 = w.work_count_;
      const Index i0 = starts_[s0 + c].second;
      w.m1_ = {};
      if (is_finite(lo_[n_ + i0])) w.aggregate_path(i0, 1.0, st.cuts);
      if (is_finite(up_[n_ + i0])) w.aggregate_path(i0, -1.0, st.cuts);
      st.work = w.work_count_ - w0;
      st.m1 = w.m1_;
      if (base + finished.fetch_add(st.work) + st.work >= budget) stop.store(true, std::memory_order_relaxed);
    }
    w.tight_log_ = nullptr;
    w.depth_acc_ = nullptr;
    w.retry_log_ = nullptr;
  };
  if (threads > 1) {
    pool_->run(threads, run);
  } else {
    run(0);
  }
  // Every start taken is finished; they are a prefix of s0 .. end - 1.
  const size_t taken = std::min(next.load(), len);
  size_t c = 0;
  for (; c < taken && work_count_ < budget; ++c) {
    OrderedStart& st = ordered_[c];
    work_count_ += st.work;
    m1_ += st.m1;
    if (depth_acc_) depth_acc_->add(st.depth);
    if (retry_log_) retry_log_->take(st.retry);
    for (Index j : st.tight) {
      if (tight_due_[j]) pay_tight(j);
    }
    for (Cut& cut : st.cuts) out.push_back(std::move(cut));
    st.cuts.clear();
  }
  for (; c < taken; ++c) ordered_[c].cuts.clear();
}

void MirSeparator::separate_chunked(long long budget, Index max_starts, std::vector<Cut>& out) {
  // The paths share only read-only state: the context's problem and LP (row / column matrices, bounds, x),
  // the CutData and this separator's setup. tight_* is built on first use otherwise: all columns first.
  for (Index j = 0; j < n_; ++j) {
    if (tight_beg_[j] < 0) build_tight(j);
  }
  const int threads = std::max(1, ctx_->threads);
  prepare_helpers(threads - 1);
  if (threads > 1 && (!pool_ || pool_->size() != threads)) pool_ = std::make_unique<WorkerPool>(threads);
  static const size_t chunk = [] {
    const char* v = std::getenv("MILP_MIR_PAR_CHUNK");
    return v ? static_cast<size_t>(std::max(1, std::atoi(v))) : kParChunk;
  }();
  chunk_cuts_.resize(chunk);
  chunk_work_.resize(chunk);
  chunk_m1_.resize(chunk);
  Mode1Count m1 = m1_;  // this separator's m1_ is scratch of task 0 below
  DepthCounts* const acc = depth_acc_;
  if (acc) chunk_depth_.resize(chunk);
  RetryLog* const kept = retry_log_;
  if (kept) chunk_retry_.resize(chunk);
  size_t s = 0;
  Index tried = 0;
  while (s < starts_.size() && tried < max_starts && work_count_ < budget && !interrupted_or_expired()) {
    const size_t len = std::min({chunk, starts_.size() - s, static_cast<size_t>(max_starts - tried)});
    const long long w0 = work_count_;
    std::atomic<size_t> next{0};
    // Task t runs on worker t's scratch state (this one or a helper), taking the chunk's starts in turn.
    auto run = [&](int t) {
      MirSeparator& w = t == 0 ? *this : *helpers_[t - 1];
      for (size_t c = next.fetch_add(1); c < len; c = next.fetch_add(1)) {
        const Index i0 = starts_[s + c].second;
        std::vector<Cut>& cuts = chunk_cuts_[c];
        cuts.clear();
        w.work_count_ = w0;
        w.m1_ = {};
        if (acc) chunk_depth_[c] = DepthCounts{};
        w.depth_acc_ = acc ? &chunk_depth_[c] : nullptr;
        if (kept) chunk_retry_[c].clear();
        w.retry_log_ = kept ? &chunk_retry_[c] : nullptr;
        w.set_path_cap(s + c);
        if (is_finite(lo_[n_ + i0])) w.aggregate_path(i0, 1.0, cuts);
        if (is_finite(up_[n_ + i0])) w.aggregate_path(i0, -1.0, cuts);
        chunk_work_[c] = w.work_count_ - w0;
        chunk_m1_[c] = w.m1_;
      }
    };
    if (threads > 1) {
      pool_->run(threads, run);
    } else {
      run(0);
    }
    depth_acc_ = acc, retry_log_ = kept;  // worker 0 is this separator
    for (int t = 0; t + 1 < threads; ++t) helpers_[t]->depth_acc_ = nullptr, helpers_[t]->retry_log_ = nullptr;
    work_count_ = w0;
    for (size_t c = 0; c < len; ++c) {
      for (Cut& cut : chunk_cuts_[c]) out.push_back(std::move(cut));
      chunk_cuts_[c].clear();
      work_count_ += chunk_work_[c];
      m1 += chunk_m1_[c];
      if (acc) acc->add(chunk_depth_[c]);
      if (kept) kept->take(chunk_retry_[c]);
    }
    s += len;
    tried += static_cast<Index>(len);
  }
  m1_ = m1;
}

}  // namespace

long long mir_skip_checked() { return skip_check_counts().skipped.load(); }
void mir_knap_exit_checked(long long* exits, long long* kept_two) {
  *exits = knap_check_counts().exits.load(), *kept_two = knap_check_counts().kept_two.load();
}
long long mir_repeats_met() { return g_repeats.load(); }
double mir_cancel_rel() {
  const double o = g_cancel_override.load(std::memory_order_relaxed);
  return o < 0.0 ? cancel_env() : cancel_value(o);
}
void set_mir_cancel(double rel) { g_cancel_override.store(rel, std::memory_order_relaxed); }
void mir_cancel_counts(long long* relaxed, long long* given_up) {
  *relaxed = g_cancel_counts.relaxed.load(), *given_up = g_cancel_counts.given_up.load();
}
bool mir_beta_exact_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_MIR_BETA_EXACT");
    return v && *v && std::atoi(v) != 0;
  }();
  const int o = g_beta_exact_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}
void set_mir_beta_exact(int mode) { g_beta_exact_override.store(mode, std::memory_order_relaxed); }
MirBetaCounts mir_beta_counts() {
  MirBetaCounts c;
  c.cuts = g_beta_cuts.load(std::memory_order_relaxed);
  c.relaxed = g_beta_relaxed.load(std::memory_order_relaxed);
  c.made = g_beta_made.load(std::memory_order_relaxed);
  c.dropped = g_beta_dropped.load(std::memory_order_relaxed);
  c.tcuts = g_beta_tcuts.load(std::memory_order_relaxed);
  c.tdecided = g_beta_tdecided.load(std::memory_order_relaxed);
  c.tmade = g_beta_tmade.load(std::memory_order_relaxed);
  c.tuncovered = g_beta_tuncovered.load(std::memory_order_relaxed);
  return c;
}

bool mir_retry_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_MIR_RETRY");
    return v && *v && std::atoi(v) != 0;
  }();
  const int o = g_retry_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}
void set_mir_retry(int mode) { g_retry_override.store(mode, std::memory_order_relaxed); }
void set_mir_retry_stop(long long looks) { g_retry_stop.store(looks, std::memory_order_relaxed); }
void set_mir_retry_percent(int percent) {
  g_retry_percent.store(percent < 0 ? kRetryPercent : percent, std::memory_order_relaxed);
}
MirRetryCounts& MirRetryCounts::operator+=(const MirRetryCounts& o) {
  calls += o.calls, blocked += o.blocked, second += o.second, replayed += o.replayed;
  joins += o.joins, joins_long += o.joins_long, cuts += o.cuts, cuts_long += o.cuts_long;
  open += o.open, weak += o.weak, late += o.late, budget_stops += o.budget_stops;
  work += o.work, path_work += o.path_work;
  pooled += o.pooled, repeats += o.repeats, repeats_cagg += o.repeats_cagg, selected += o.selected;
  displaced += o.displaced, binding += o.binding, kept += o.kept, kept_binding += o.kept_binding;
  return *this;
}
MirRetryCounts MirRetryCounts::operator-(const MirRetryCounts& o) const {
  MirRetryCounts d = *this;
  d.calls -= o.calls, d.blocked -= o.blocked, d.second -= o.second, d.replayed -= o.replayed;
  d.joins -= o.joins, d.joins_long -= o.joins_long, d.cuts -= o.cuts, d.cuts_long -= o.cuts_long;
  d.open -= o.open, d.weak -= o.weak, d.late -= o.late, d.budget_stops -= o.budget_stops;
  d.work -= o.work, d.path_work -= o.path_work;
  d.pooled -= o.pooled, d.repeats -= o.repeats, d.repeats_cagg -= o.repeats_cagg, d.selected -= o.selected;
  d.displaced -= o.displaced, d.binding -= o.binding, d.kept -= o.kept, d.kept_binding -= o.kept_binding;
  return d;
}
MirRetryCounts mir_retry_counts() {
  std::lock_guard<std::mutex> lk(g_retry_mu);
  return g_retry_counts;
}
void add_mir_retry_counts(const MirRetryCounts& c) {
  std::lock_guard<std::mutex> lk(g_retry_mu);
  g_retry_counts += c;
}

std::unique_ptr<Separator> make_mir_separator(bool flowcover) { return std::make_unique<MirSeparator>(false, flowcover); }
std::unique_ptr<Separator> make_tableau_mir_separator() { return std::make_unique<MirSeparator>(true); }
std::unique_ptr<Separator> make_mcf_separator() { return std::make_unique<MirSeparator>(false, false, true); }
std::unique_ptr<Separator> make_cancel_agg_separator() {
  return std::make_unique<MirSeparator>(false, false, false, true);
}

}  // namespace milp
