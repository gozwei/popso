// Search fuzz with scaled magnitudes and a planted optimum (T-0110): the search's own steps (cuts, pruning,
// fixings, conflicts) on models whose optimum is known by construction, solved without presolve, so that an invalid
// cut, a wrong pruning or a wrong fixing shows even when the final answer happens to be right.
//
// The models. Each generator builds a model whose integer columns are a small core (at most 16384 assignments; orbfix
// up to 2^17) and whose other columns ("free") are each the only non-core column of their rows: for a fixed core,
// every free column is optimal at an end of the interval its bounds and rows leave it (a closed form). Enumerating the
// core gives the
// optimum and an optimal point (planted), exact to 1e-9 + 1e-13 of each row's magnitude. A guard (in 3 of 4 cases)
// then ties a core binary that the optimum sets to 1 to a market-split system (1 to 3 equations sum_k a_ik u_k =
// b_i g over 6 to 12 binaries u of cost 0, with b the values at a random u* set to 1): the optimal value does not
// change, but a heuristic rarely finds a point with g = 1, so the tree must prove the optimum against a worse
// incumbent, where wrong prunings and fixings lose it. Then the model is moved to large magnitudes, as T-0107's
// presolve fuzz does (tests/test_presolve.cpp, scale_model): continuous columns scaled (1 to 1e5), shifted (10 to
// 1e9, half of the shifts 1e8 to 1e9: the column shift that found T-0107's search faults) or both; general integers
// shifted by integers (scale -1 or 1); rows scaled by up to 1e5 (both capped at a magnitude of 2e9). The planted
// point is mapped with its columns. The families (the faults and sites each one aims at):
//   objint    links x - (K + delta) y = 0 (K 1e5..1e7, delta 1e-4..1e-1, x continuous) priced so that y = 1 costs a
//             whole number plus a fraction against a cover alternative z of a whole cost: the relative
//             implied-integer test took the objective as integral (S1 of the audit T-0109, objint4; fixed in
//             v0.15.1).
//   aggcover  sum b_i - eps z <= cap (eps 1e-11..1e-9) with z <= U w (U 1e7..1e9): eps U buys a unit of capacity;
//             MIR's knapsack dropped -eps z without moving the side (S2, aggcov2; fixed in v0.15.1).
//   zerohalf  sum g_s x_s + (K + phi) p - K q = r (or <=), phi 0, a few ulp of K, or near 1e-9 / the column's range:
//             rows that zero-half takes as integral after rounding a fraction (the audit's doubtful D1).
//   implied   a_x x + A y + sum a_k v_k <= b with a small a_x (1e-3..1e-2), y binary, v small integers that the shift
//             moves to 1e9: the cancellation in implied bounds and variable bounds (doubtful D3, cuts/implied.cpp,
//             cuts/cut.cpp).
//   conflict  a free continuous f = gamma + sum alpha_k y_k (alpha 1e6..1e9) in knapsacks with a coefficient e
//             1e-12..1e-10, half of them with a side a whole number less a fraction (2e-6..8e-2) that e f makes up
//             for some y and not for others: conflict.cpp's drop of a tiny coefficient on a free column (doubtful
//             D2) without moving the side.
//   neartie   conflict's structure with f's equation over two or three y (alphas of 1e8 to 4e9, f's cost as large as
//             the y's), and one y's cost moved so that a point comes to within 2e-6 to about 1e-6 relative of the best
//             one. Solved at gap 0, not moved by scale(), and judged by the answer alone, to 1e-6: a node bound above
//             its box's optimum by less than safe_objective's trust loses the better point (T-0773). It failed until the
//             closing margin followed the gap for a continuous objective (T-0776, MILP_SAFE_CONTOBJ, the default since
//             T-0896). The fault lines are printed with a wrong answer and counted with a right one.
//   intclose  A y - v >= -(V - Delta), Delta / A 1e-8..1e-4: a binary within the integrality tolerance buys the slack
//             (T-0107's W1, integral_point_closes; T-0112).
//   margin    choose one option of value base + delta_k (delta 1e-2..1e1) through v_k >= L_k y_k with costs 1e2..1e4:
//             the shift makes the objective without its offset 1e11 or more, and a relative prune margin of that
//             loses the better option (T-0107's W2, prune_threshold; T-0111).
//   symmetric k identical blocks (2 or 3) of t tasks (2 or 3; weights 1..6, profits 1..5): x_ic (task i in block c)
//             with a row per task (sum_c x_ic <= 1, or = 1 in a third of the cases: packing rows), a capacity row
//             per block (sum_i w_i x_ic <= cap, or <= cap y_c with an opening binary y_c) and a load column
//             L_c = sum_i w_i x_ic per block; beside them m identical items (binaries or integers 0..2, as many as
//             the core leaves room for, up to 4) in a knapsack with an anchor binary whose cost outweighs the rest
//             (the guard's column, so the guard keeps the symmetry). The group: the block permutations (a packing
//             orbitope) times the item permutations (generators outside it): orbital branching and fixing,
//             orbitopal fixing (T-0271). scale() moves the columns of an orbit and the rows they map to each other
//             alike (Spec::col_lead, row_lead), so the scaled model keeps the symmetry unless a row is scaled by
//             a negative factor (then not a packing row).
//   fullorb   as symmetric, k identical blocks (2 or 3) of t tasks (2 to 4; costs -2..3), but most task rows are
//             not packing rows: at least one block (three in eight), at most two, one or two, exactly two, no row,
//             or (one in eight) at most one; tight capacities, opening binaries (3 in 4, costs 2..8) and load
//             columns as in symmetric: a fractional LP as in bin packing. Per block perhaps a count integer
//             v_c <= sum_i x_ic (0..2; a small orbit that is not binary); an anchor binary of a cost that outweighs
//             the rest (the guard's column). The block permutations: an orbitope whose rows are the tasks' and the
//             opening binaries' orbits, few or none of them packing rows (MILP_ORBITOPE_FULL's rows in branching
//             order, and a branching on a count freezing them; T-0272).
//   involution 1 to 3 blocks, each two identical copies of 2 or 3 items (binaries or integers 0..2; weights 1..6,
//             profits 1..5) in a knapsack per copy with a load column per copy, in half of the blocks a row per
//             item over both copies (x_0j + x_1j <= its bound), and a shared row over all items (other weights,
//             the same in both copies) with the anchor: the group is one involution per block, the swap of its
//             copies (for binaries with the item rows, a 2-column packing orbitope), which of the copies comes
//             first drawn per item. The lexicographic reduction (MILP_LEXRED, T-0274) takes the involutions that
//             are not orbitopes; a fixing that loses the optimum is a node exclusion line.
//   orbfix    k copies (2 to 4) of a block of n binary items (4 to 8, at most 16 binaries: this family's core has up
//             to 2^17 assignments): two knapsacks per copy (weights 1..9, capacities 3 to 5 tenths of the weights;
//             in 3 of 4 cases the profits are the first knapsack's weights plus 0..3, else 1..9), in half of the
//             cases a load column per copy, and a link row over all copies with the anchor. The group permutes the
//             copies, with no packing rows: orbital fixing (MILP_ORB_FIX, T-0273) at nodes, from bounds that are not
//             symmetric there (conflicts, inherited reduced-cost fixings; the reach is in the test's summary, most
//             of it without cuts), its prune of a node whose orbit has a 0 and a 1, and its closure of the root's
//             reduced-cost fixings; with MILP_ORBITOPE_FULL the copies are a full orbitope.
//   rowhull   1 to 3 rows over 7 to 12 binaries (perhaps an integer 0..2 beside them) whose coefficients take 2 to 6
//             values (integers up to 30, neighbours K and K + 1..3 with K 50..400, or tenths), covers priced to stay
//             low and packings priced to fill, half of the rows with a continuous column of their own that buys the
//             rest of a cover or takes room in a packing: the rows of MILP_ROW_HULL (cuts/row_hull.hpp, T-0976), whose
//             cuts come from a list of the row's points. scale() moves the sides by up to 1e9 times a coefficient.
//
// The oracle. Each case is solved once (default settings but presolve off, one thread, a node limit of 20000, in
// deterministic mode: one binary gives a case the same verdict in every run and alone; see search_params) with
// MILP_DEBUG_SOL naming a file with the planted point; the solver's DEBUG-SOL lines (level 0 on stdout, the sub-MIPs'
// summaries on stderr) are captured in their order and read. A case fails when
//   - the answer is worse than the planted optimum by more than the gap (rel 1e-4 of |objective|, abs 1e-10) plus
//     1e-13 of the objective's magnitude (|offset| + sum |c_j x_j| at the planted point) plus 1e-9, although the planted
//     point holds in the scaled model to rounding (see below), and worse by as much than that model's exact optimum
//     too; or infeasible or unbounded, although the planted point holds in the scaled model to 1e-6;
//   - a better answer than the planted one is exact (its integers rounded, rows to 1e-9 + 1e-13 of their magnitude),
//     and the unscaled model's answer is so too: the generator's enumeration is wrong (not counted as the solver's
//     failure, but a test failure all the same);
//   - a line says that the search lost the planted point. Lines that hold for any feasible point are faults wherever
//     the point was loaded (the main search, or a sub-MIP whose bounds and rows it fits): a child bound above its
//     objective by more than the slack, a conflict without a cutoff that it violates, a node containing it closed
//     without an incumbent or a cutoff (in the main search). Lines that hold only below the cutoff (a cut it
//     violates, node, cut loop or root: cuts are made on bounds the root's reduced-cost fixing may have tightened; a
//     conflict with a cutoff, a step, a reduced-cost fixing or a branching that excludes it, a node containing it
//     closed) are faults in the main search when the incumbent (the line's cutoff, if it prints one) is missing or
//     worse than the optimum by more than the gap and the slack: a pruning that the gap allows cannot change the
//     answer; nor can a node closed on its integral LP point (the next line makes that point the incumbent), a root
//     "closed" and then solved again, or a branching by orbital fixing (see read_lines). In a sub-MIP (some have a
//     proximity objective) they are counted, not judged; the main search is back at the summary line of each
//     sub-MIP that loaded the point (or at the main search's next incumbent line). A "no child" line whose
//     branching column has the optimum outside the node by more than 1e-6 is counted (its own test is relative: 100
//     at 1e8).
//     The slack: lines print 10 digits, so 1e-9 of the values plus 1e-6 plus 1e-13 of the objective's magnitude. A
//     child bound has 1e-6 max(1, |bound|) in place of the 1e-6 where the gap at it is wider than that (T-0777): the
//     LP's safe_objective returns c^T x when the proven bound is within so much of it, by design, and such a bound
//     cannot cost an answer more than the gap. At a narrower gap it can (T-0773): there the slack stays 1e-6, and the
//     neartie family judges the answers. The two arms of a comparison have T-0777's commit both or neither.
// A worse answer where the planted point misses the scaled model (a bound, a row, integrality; its rows summed with
// compensation) by more than rounding is "generator" (T-0489, T-0517): the scaled model need not have the planted value,
// so the answer is not judged. Rounding is 1e-9 + 1e-13 of the row's magnitude (|side| + sum |a_j x_j|; a bound's is the
// bound), at most 1e-6: what the planting allows and what makes a better answer's point exact. A point that only the
// tolerance admits is nothing the solver owes: conflict 5070023 #2598 misses a row with terms of 8.5e4 by 7.6e-8, and
// the worse answer is the exact optimum. (T-0489's bound was 1e-6 alone.) It is no failure: a line on stdout names the
// case, the miss, where, and the fault lines not judged (the search lost a point the model does not have), and the test
// counts them.
// A worse answer where the planted point holds only to that rounding is judged by the scaled model's exact optimum
// (T-0650; tests/exact_optimum.hpp: the core and the guard enumerated, the other columns in closed form, in exact
// arithmetic). No worse than it, beyond the same gap, is "tolerance-only": the planted point is better by what a row's
// tolerance admits (conflict 4900006 #5626: the row of f missed by 1e-9, and the answer is the exact optimum), which the
// solver does not owe. It is no failure: a line on stdout names the case, the row and the miss of the planted point, the
// exact optimum and the fault lines, which follow it; the summary counts it. Worse is "(wrong)", with the exact optimum.
// The rounding of the model's own data is not excused: a guard row scaled by a factor that is no power of two is missed
// by an ulp at every point with g = 1, and a search that lost g = 1 is wrong. So there are two optima: one where a row
// or bound that has no exact value may be missed by the rounding of its data (2^-53 (terms + 4) times the row's
// magnitude, up to twice that for a column in closed form: a few 1e-15 of it, where a tolerance is 1e-9 + 1e-13 of it),
// one with every row exact. An answer is tolerance-only when it is no worse than the first. Between the two, without a
// point at all, or when the enumeration does not apply (two continuous columns in a row, too many assignments), it stays
// "(wrong)" and says "not decided".
// This changes the judge, not the solver: the two arms of a comparison have T-0650's commit both or neither.
// A better answer whose point is not exact is tolerance-level (counted); so is an infeasible answer where the
// planted point violates the scaled model by more than 1e-6. A case at the node limit, at the time
// limit (MILP_FUZZ_TIME_LIMIT, 300 s; named and counted apart: fuzz_limit.hpp, T-0667) or with a numerical error is
// skipped (counted). An answer that the answer check keeps with NUMERIC is judged as if it were OPTIMAL (T-0670; named
// and counted apart too). The planted point is not loaded by the search when it violates the scaled model by more than
// 1e-6 (absolute; rounding at 1e9): then only the final answer is judged (counted as "not loaded").
//
// Registration and the long fuzz: tests search_random_scaled_<family>_models; MILP_FUZZ_ITERS=<n> cases per test
// (none by default, as the scaled presolve fuzz: every family still hits faults open on main, among them the dual
// simplex stopping above the LP optimum when a long column has a tiny reduced cost),
// MILP_FUZZ_SEED=<seed>; filter search_random_scaled. Run each seed twice, the second time with MILP_LMIP=0 in the
// environment (the local-MIP heuristic finds the guarded optimum more often; its knob is read once per process).
// A change is compared with main on the same seeds, case by case: tools/fuzz_compare.py <main's job> <the change's
// job>, "B only" (each seed and arm a row). MILP_FUZZ_DEFAULT_MODE=1 solves in the default mode, whose verdicts vary
// from run to run. Each test also prints how many of its cases have symmetry (the symmetry detection on the scaled
// model): generators, more than one component (columns moved together by a generator), a packing orbitope, an
// orbitope with binary rows that are not packing rows (detected as with MILP_ORBITOPE_FULL), an involution for the
// lexicographic reduction (search/lexred.hpp); and how many cases made orbital fixings (MILP_ORB_FIX; the searches'
// counters, orbital_fixing_counts): at the root, of them closing the global bounds, at nodes, in probes, and with
// nodes pruned.
// Every random draw is its own statement, and only integer arithmetic, +, -, *, /, round, floor, ceil and nextafter
// turn the draws into data: a seed draws the same models on every compiler and platform. MILP_FUZZ_DUMP=<dir> (an
// existing directory): failing and tolerance-only cases as search_<family>_case<it>.mps with the planted point (one
// value per line, the MILP_DEBUG_SOL format) in .sol, and the unscaled model and point as _ref.mps and _ref.sol;
// MILP_FUZZ_DUMP_CASE=<it> also dumps that case. MILP_FUZZ_ONLY=<it>: only that case is solved, and its DEBUG-SOL lines
// are printed.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/cuts/row_hull.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/lexred.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/obj_shift.hpp"
#include "milp/solver/solver.hpp"
#include "exact_optimum.hpp"
#include "fuzz_limit.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::exact_optimum;
using milp_test::ExactOptimum;

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Random draws, one per call (the callers draw in separate statements).

class Draw {
 public:
  explicit Draw(unsigned seed) : g_(seed) {}
  unsigned raw() { return static_cast<unsigned>(g_()); }
  // Uniform in [lo, hi].
  int uni(int lo, int hi) {
    const unsigned r = raw();
    return lo + static_cast<int>(r % static_cast<unsigned>(hi - lo + 1));
  }
  // Uniform in [0, 1) from 53 random bits.
  double unit() {
    const double hi = static_cast<double>(raw() >> 5);
    const double lo = static_cast<double>(raw() >> 6);
    return (hi * 67108864.0 + lo) / 9007199254740992.0;
  }
  // (1 + 9u) 10^k for k uniform in [lo, hi] (-12 <= lo <= hi <= 12): log-uniform over the decades.
  double mag(int lo, int hi) {
    const int k = uni(lo, hi);
    const double u = unit();
    return (1.0 + 9.0 * u) * pow10(k);
  }
  // -1 with probability 1/n, else 1.
  double sign(int n) { return uni(1, n) == 1 ? -1.0 : 1.0; }

  static double pow10(int k) {
    static const double p[] = {1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0,
                               1e1,   1e2,   1e3,   1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11, 1e12};
    return p[k + 12];
  }

 private:
  std::mt19937 g_;
};

// ---------------------------------------------------------------------------------------------------------------
// Models with a planted optimum.

enum Role { kCore, kFree, kGuard };

constexpr long long kMaxAssignments = 16384;

struct Spec {
  struct Col {
    std::string name;
    double obj, lb, ub;
    VarType type;
    Role role;
  };
  struct Row {
    std::string name;
    double lb, ub;
    std::vector<std::pair<int, double>> terms;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<int> guard_pref;  // core binaries a guard takes first (the first one the optimum sets to 1)
  // scale() moves each column and row as its lead (an earlier one of the same data) is moved: the columns of an orbit
  // and the rows they map to each other keep the model's symmetry. Each its own lead by default.
  std::vector<int> col_lead, row_lead;
  // The core's assignments that plant() enumerates at most: kMaxAssignments but in the orbfix family (its trees reach
  // orbital fixing at nodes more often with more binaries).
  long long max_assignments = kMaxAssignments;

  int col(const std::string& name, double obj, double lb, double ub, VarType type, Role role) {
    cols.push_back({name, obj, lb, ub, type, role});
    col_lead.push_back(static_cast<int>(cols.size()) - 1);
    return static_cast<int>(cols.size()) - 1;
  }
  int row(const std::string& name, double lb, double ub) {
    rows.push_back({name, lb, ub, {}});
    row_lead.push_back(static_cast<int>(rows.size()) - 1);
    return static_cast<int>(rows.size()) - 1;
  }
  void coef(int i, int j, double v) { rows[static_cast<size_t>(i)].terms.emplace_back(j, v); }

  Model model() const {
    ModelBuilder b;
    for (const Col& c : cols) b.add_col(c.name, c.obj, c.lb, c.ub, c.type);
    for (const Row& r : rows) {
      const Index i = b.add_row(r.name, r.lb, r.ub);
      for (const auto& [j, v] : r.terms) b.add_coef(i, static_cast<Index>(j), v);
    }
    return b.build();
  }
};

// Exactness of a row at a point: 1e-9 plus 1e-13 of its magnitude sum |a_ij x_j| (rounding error).
double row_tol(double mag) { return 1e-9 + 1e-13 * mag; }

struct Planted {
  std::vector<double> x;
  double obj = kInf;
  const char* skip = nullptr;  // why there is none
};

// The optimum of s over its core (see the file's comment); guard columns are added after.
Planted plant(const Spec& s) {
  Planted pl;
  const size_t n = s.cols.size(), m = s.rows.size();
  std::vector<size_t> core;
  long long assignments = 1;
  for (size_t j = 0; j < n; ++j) {
    const Spec::Col& c = s.cols[j];
    if (c.role == kGuard) return pl.skip = "guard before planting", pl;
    if (c.role != kCore) continue;
    if (c.type == VarType::Continuous || !is_finite(c.lb) || !is_finite(c.ub)) return pl.skip = "core column", pl;
    core.push_back(j);
    assignments *= static_cast<long long>(c.ub - c.lb) + 1;
    if (assignments > s.max_assignments) return pl.skip = "core too large", pl;
  }
  std::vector<int> row_free(m, -1);
  std::vector<double> row_free_a(m, 0.0);
  std::vector<std::vector<size_t>> free_rows(n);
  for (size_t i = 0; i < m; ++i) {
    for (const auto& [j, a] : s.rows[i].terms) {
      if (s.cols[static_cast<size_t>(j)].role != kFree) continue;
      if (row_free[i] >= 0) return pl.skip = "two free columns in a row", pl;
      row_free[i] = j;
      row_free_a[i] = a;
      free_rows[static_cast<size_t>(j)].push_back(i);
    }
  }
  std::vector<double> x(n, 0.0), act(m), mag(m);
  // A free column's interval from its rows: exact (each side as given) and tolerant (each side widened by the row's
  // tolerance at the core's magnitude: a coefficient of 1e-12 on a column of 1e2 is inside it). The value comes from
  // the exact interval if it is not empty, else from the tolerant one; the rows are checked at it below.
  auto interval = [&](size_t j, bool tolerant, double& lo, double& hi) {
    const Spec::Col& c = s.cols[j];
    lo = c.lb, hi = c.ub;
    for (size_t i : free_rows[j]) {
      const double a = row_free_a[i], tol = tolerant ? row_tol(mag[i]) : 0.0;
      const double rl = s.rows[i].lb - tol, ru = s.rows[i].ub + tol;
      if (a > 0.0) {
        if (is_finite(rl)) lo = std::max(lo, (rl - act[i]) / a);
        if (is_finite(ru)) hi = std::min(hi, (ru - act[i]) / a);
      } else {
        if (is_finite(ru)) lo = std::max(lo, (ru - act[i]) / a);
        if (is_finite(rl)) hi = std::min(hi, (rl - act[i]) / a);
      }
    }
    if (c.type != VarType::Continuous) {
      if (is_finite(lo)) lo = std::ceil(lo - 1e-9);
      if (is_finite(hi)) hi = std::floor(hi + 1e-9);
    }
    return lo <= hi + 1e-12 * std::max(1.0, std::abs(lo));
  };
  // The rows of free column j hold at its value v (each such row has no other free column).
  auto rows_hold = [&](size_t j, double v) {
    for (size_t i : free_rows[j]) {
      const double fx = row_free_a[i] * v;
      const double a = act[i] + fx, tol = row_tol(mag[i] + std::abs(fx));
      if (a < s.rows[i].lb - tol || a > s.rows[i].ub + tol) return false;
    }
    return true;
  };
  for (size_t k : core) x[k] = s.cols[k].lb;
  for (long long t = 0; t < assignments; ++t) {
    if (t > 0) {
      for (size_t k : core) {
        if (x[k] < s.cols[k].ub) {
          x[k] += 1.0;
          break;
        }
        x[k] = s.cols[k].lb;
      }
    }
    std::fill(act.begin(), act.end(), 0.0);
    std::fill(mag.begin(), mag.end(), 0.0);
    for (size_t i = 0; i < m; ++i) {
      for (const auto& [j, a] : s.rows[i].terms) {
        if (s.cols[static_cast<size_t>(j)].role != kCore) continue;
        act[i] += a * x[static_cast<size_t>(j)];
        mag[i] += std::abs(a * x[static_cast<size_t>(j)]);
      }
    }
    bool ok = true;
    for (size_t i = 0; i < m && ok; ++i) {
      if (row_free[i] >= 0) continue;
      const double tol = row_tol(mag[i]);
      ok = act[i] >= s.rows[i].lb - tol && act[i] <= s.rows[i].ub + tol;
    }
    for (size_t j = 0; j < n && ok; ++j) {
      const Spec::Col& c = s.cols[j];
      if (c.role != kFree) continue;
      double lo, hi;
      if (!interval(j, false, lo, hi) && !interval(j, true, lo, hi)) {
        ok = false;
        break;
      }
      const bool from_lo = c.obj > 0.0 || (c.obj == 0.0 && is_finite(lo));
      double v = c.obj > 0.0 ? lo : c.obj < 0.0 ? hi : is_finite(lo) ? lo : is_finite(hi) ? hi : 0.0;
      if (!is_finite(v)) return pl.skip = "unbounded", pl;
      // An integer's end, rounded with the interval's slack of 1e-9 (of the column), can miss a row by more than the
      // row's tolerance when |a| > 1: then the next integer inward is its value, if it holds them. (Without this,
      // zerohalf seed 1110003 #3880 dropped p1 = 1: its q1 = 2 missed zh1 by 1.1e-9 with a = -2, where q1 = 3
      // holds, and the planted optimum was not one.)
      if (c.type != VarType::Continuous && !rows_hold(j, v)) {
        const double w = from_lo ? v + 1.0 : v - 1.0;
        if (w >= c.lb && w <= c.ub && rows_hold(j, w)) v = w;
      }
      x[j] = v;
    }
    if (!ok) continue;
    for (size_t j = 0; j < n && ok; ++j) {  // the rows with a free column, at its value
      if (s.cols[j].role == kFree) ok = rows_hold(j, x[j]);
    }
    if (!ok) continue;
    double obj = 0.0;
    for (size_t j = 0; j < n; ++j) obj += s.cols[j].obj * x[j];
    if (obj < pl.obj) pl.obj = obj, pl.x = x;
  }
  if (pl.x.empty()) pl.skip = "infeasible";
  return pl;
}

bool binary_col(const Spec::Col& c) {
  return c.type == VarType::Binary || (c.type == VarType::Integer && c.lb == 0.0 && c.ub == 1.0);
}

// The guard (see the file's comment) on a core binary at 1 in x (s.guard_pref first); extends x. In 3 of 4 cases.
void add_guard(Spec& s, Draw& d, std::vector<double>& x) {
  const int use = d.uni(0, 3);
  if (use == 0) return;
  int g = -1;
  for (int j : s.guard_pref) {
    if (x[static_cast<size_t>(j)] == 1.0) {
      g = j;
      break;
    }
  }
  for (size_t j = 0; j < s.cols.size() && g < 0; ++j) {
    if (s.cols[j].role == kCore && binary_col(s.cols[j]) && x[j] == 1.0) g = static_cast<int>(j);
  }
  if (g < 0) return;
  const int nu = d.uni(6, 12);
  const int nrows = d.uni(1, 3);
  std::vector<int> ustar;
  int ones = 0;
  for (int k = 0; k < nu; ++k) {
    const int v = d.uni(0, 1);
    ustar.push_back(v);
    ones += v;
  }
  if (ones == 0) {
    const int k = d.uni(0, nu - 1);
    ustar[static_cast<size_t>(k)] = 1;
  }
  std::vector<int> u;
  for (int k = 0; k < nu; ++k) {
    u.push_back(s.col("u" + std::to_string(k), 0.0, 0.0, 1.0, VarType::Binary, kGuard));
    x.push_back(ustar[static_cast<size_t>(k)]);
  }
  for (int i = 0; i < nrows; ++i) {
    const int r = s.row("guard" + std::to_string(i), 0.0, 0.0);
    std::vector<int> used;
    double b = 0.0;
    for (int k = 0; k < nu; ++k) {
      int a = d.uni(1, 199);
      if (i == 0) {  // distinct coefficients in one row: no symmetric u
        while (std::find(used.begin(), used.end(), a) != used.end()) a = a % 199 + 1;
        used.push_back(a);
      }
      s.coef(r, u[static_cast<size_t>(k)], a);
      b += a * ustar[static_cast<size_t>(k)];
    }
    s.coef(r, g, -b);
  }
}

// 0 to 3 binaries with integer costs -1..-5 in a knapsack (weights 1..9, capacity half their sum).
void add_noise(Spec& s, Draw& d) {
  const int nn = d.uni(0, 3);
  if (nn == 0) return;
  const int r = s.row("noise", -kInf, 0.0);
  double cap = 0.0;
  for (int k = 0; k < nn; ++k) {
    const int w = d.uni(1, 9);
    const int c = d.uni(1, 5);
    const int j = s.col("n" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore);
    s.coef(r, j, w);
    cap += w;
  }
  s.rows[static_cast<size_t>(r)].ub = std::floor(cap / 2.0);
}

// ---------------------------------------------------------------------------------------------------------------
// The families (see the file's comment).

Spec objint_model(Draw& d) {
  Spec s;
  const int links = d.uni(1, 3);
  for (int k = 0; k < links; ++k) {
    const std::string t = std::to_string(k);
    const double K = std::round(d.mag(5, 6));
    const double dm = d.mag(-4, -2);
    const double ds = d.sign(2);
    const double c = d.uni(1, 3);
    const double whole = d.uni(1, 2);
    const int ub_kind = d.uni(0, 2);
    const double coef = K + dm * ds;
    const double xub = ub_kind == 0 ? kInf : ub_kind == 1 ? 1e9 : std::ceil(coef);
    const int x = s.col("x" + t, c, 0.0, xub, VarType::Continuous, kFree);
    const int y = s.col("y" + t, -c * (K - whole), 0.0, 1.0, VarType::Binary, kCore);
    const int z = s.col("z" + t, c * whole, 0.0, 1.0, VarType::Binary, kCore);
    const int e = s.row("e" + t, 0.0, 0.0);
    s.coef(e, x, 1.0);
    s.coef(e, y, -coef);
    const int cv = s.row("c" + t, 1.0, kInf);
    s.coef(cv, y, 1.0);
    s.coef(cv, z, 1.0);
    s.guard_pref.push_back(y);
  }
  add_noise(s, d);
  return s;
}

Spec aggcover_model(Draw& d) {
  Spec s;
  const int rows = d.uni(1, 2);
  for (int i = 0; i < rows; ++i) {
    const std::string t = std::to_string(i);
    const int nb = d.uni(2, 4);
    const double eps = d.mag(-11, -10);
    const double U = d.mag(7, 8);
    const int zint = d.uni(0, 1);
    const double frac = 0.1 + 0.8 * d.unit();
    const int wc = d.uni(1, 9);
    const double zu = zint ? std::floor(U) : U;
    const int r = s.row("r" + t, -kInf, 0.0);
    int total = 0;
    for (int k = 0; k < nb; ++k) {
      const int a = d.uni(1, 2);
      const int c = d.uni(1, 3);
      const int b = s.col("b" + t + "_" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore);
      s.coef(r, b, a);
      total += a;
    }
    const int base = d.uni(1, total - 1);
    s.rows[static_cast<size_t>(r)].ub = base + frac;
    const int w = s.col("w" + t, 0.1 * wc, 0.0, 1.0, VarType::Binary, kCore);
    const int z = s.col("z" + t, 0.0, 0.0, zu, zint ? VarType::Integer : VarType::Continuous, kFree);
    s.coef(r, z, -eps);
    const int v = s.row("v" + t, -kInf, 0.0);
    s.coef(v, z, 1.0);
    s.coef(v, w, -zu);
    s.guard_pref.push_back(w);
  }
  return s;
}

Spec zerohalf_model(Draw& d) {
  Spec s;
  const int nx = d.uni(2, 3);
  std::vector<int> xs;
  std::vector<double> xub;
  for (int k = 0; k < nx; ++k) {
    const bool bin = k == 0;
    xs.push_back(s.col("x" + std::to_string(k), -1.0, 0.0, bin ? 1.0 : 3.0, bin ? VarType::Binary : VarType::Integer, kCore));
    xub.push_back(bin ? 1.0 : 3.0);
  }
  s.guard_pref.push_back(xs[0]);
  const int nrows = d.uni(1, 2);
  for (int i = 0; i < nrows; ++i) {
    const std::string t = std::to_string(i);
    const int D = d.uni(1, 12);
    const int pc = d.uni(0, 2);
    const double pcost = pc == 0 ? 0.0 : d.mag(-6, -4) * (pc == 1 ? 1.0 : -1.0);
    const int p = s.col("p" + t, pcost, 0.0, D, VarType::Integer, kCore);
    const int km = d.uni(0, 2);
    const double K = km == 0 ? d.uni(1, 9) : km == 1 ? 2.0 * d.uni(1, 50) : std::round(d.mag(2, 4));
    const int fm = d.uni(0, 3);  // phi: 0, a few ulp of K, near 1e-9 / D, a few ulp on the side
    double phi = 0.0, side_ulps = 0.0;
    if (fm == 1) {
      const int k = d.uni(1, 4);
      const double sg = d.sign(2);
      phi = sg * k * (std::nextafter(K, kInf) - K);
    } else if (fm == 2) {
      static const double near[] = {0.5, 0.9, 1.1, 2.0};
      const int k = d.uni(0, 3);
      const double sg = d.sign(2);
      phi = sg * near[k] * 1e-9 / D;
    } else if (fm == 3) {
      const int k = d.uni(1, 4);
      const double sg = d.sign(2);
      side_ulps = sg * k;
    }
    const int le = d.uni(0, 2) == 0;
    const int q = s.col("q" + t, 0.0, -40.0, D + 40.0, VarType::Integer, kFree);
    double gmax = 0.0;
    std::vector<int> g;
    for (int k = 0; k < nx; ++k) {
      const int gk = d.uni(1, 3);
      g.push_back(gk);
      gmax += gk * xub[static_cast<size_t>(k)];
    }
    double r = d.uni(0, static_cast<int>(gmax));
    if (side_ulps != 0.0 && r != 0.0) r += side_ulps * (std::nextafter(r, kInf) - r);
    const int row = s.row("zh" + t, le ? -kInf : r, r);
    for (int k = 0; k < nx; ++k) s.coef(row, xs[static_cast<size_t>(k)], g[static_cast<size_t>(k)]);
    s.coef(row, p, K + phi);
    s.coef(row, q, -K);
  }
  return s;
}

Spec implied_model(Draw& d) {
  Spec s;
  const int ny = d.uni(1, 2);
  const int nv = d.uni(2, 3);
  const int nrows = d.uni(1, 3);
  std::vector<int> ys, vs, vd;
  for (int k = 0; k < ny; ++k) {
    const double cy = d.mag(-1, 1);
    ys.push_back(s.col("y" + std::to_string(k), cy, 0.0, 1.0, VarType::Binary, kCore));
    s.guard_pref.push_back(ys.back());
  }
  int dsum = 0;
  for (int k = 0; k < nv; ++k) {
    const int D = d.uni(1, 4);
    const int c = d.uni(1, 5);
    vs.push_back(s.col("v" + std::to_string(k), c, 0.0, D, VarType::Integer, kCore));
    vd.push_back(D);
    dsum += D;
  }
  const int need = d.uni(1, std::max(1, dsum / 2));
  const int cov = s.row("cov", need, kInf);
  for (int v : vs) s.coef(cov, v, 1.0);
  for (int i = 0; i < nrows; ++i) {
    const std::string t = std::to_string(i);
    const double X = d.mag(0, 2);
    const double cx = d.mag(0, 2);
    const double ax = d.mag(-3, -2);
    const double fy = 0.3 + 0.7 * d.unit();
    const double u = 0.2 + 0.6 * d.unit();
    const int yk = d.uni(0, ny - 1);
    const int x = s.col("x" + t, -cx, 0.0, X, VarType::Continuous, kFree);
    double b = ax * X * u;
    const int r = s.row("im" + t, -kInf, 0.0);
    s.coef(r, x, ax);
    s.coef(r, ys[static_cast<size_t>(yk)], -ax * X * fy);
    int in = 0;
    for (int k = 0; k < nv; ++k) {
      const int take = d.uni(0, 2);
      if (take == 0 && (in > 0 || k + 1 < nv)) continue;
      const int a = d.uni(1, 9);
      const double sg = d.sign(2);
      const int mk = d.uni(0, vd[static_cast<size_t>(k)]);
      s.coef(r, vs[static_cast<size_t>(k)], sg * a);
      b += sg * a * mk;
      ++in;
    }
    s.rows[static_cast<size_t>(r)].ub = b;
  }
  return s;
}

Spec conflict_model(Draw& d) {
  Spec s;
  const int ny = d.uni(3, 6);
  std::vector<int> ys;
  for (int k = 0; k < ny; ++k) {
    const int c = d.uni(1, 9);
    ys.push_back(s.col("y" + std::to_string(k), -c, 0.0, 1.0, VarType::Binary, kCore));
  }
  const int fc = d.uni(0, 2);
  const double fcost = fc == 0 ? 0.0 : d.mag(-9, -7) * (fc == 1 ? 1.0 : -1.0);
  const int f = s.col("f", fcost, -kInf, kInf, VarType::Continuous, kFree);
  const double gm = d.mag(0, 3);
  const double gs = d.sign(2);
  const int def = s.row("def", gm * gs, gm * gs);
  s.coef(def, f, 1.0);
  int in = 0;
  for (int k = 0; k < ny; ++k) {
    const int take = d.uni(0, 1);
    if (take == 0 && (in > 0 || k + 1 < ny)) continue;
    const double al = d.mag(6, 8);
    const double sg = d.sign(2);
    s.coef(def, ys[static_cast<size_t>(k)], -al * sg);
    ++in;
  }
  const int nk = d.uni(1, 2);
  for (int i = 0; i < nk; ++i) {
    const double e = d.mag(-12, -11);
    const double es = d.sign(2);
    const double u = 0.3 + 0.4 * d.unit();
    const int tight = d.uni(0, 1);  // the side a whole number less a fraction that e f can make up (or not)
    const double F = d.mag(7, 8);
    const double part = 0.2 + 0.6 * d.unit();
    const int r = s.row("kn" + std::to_string(i), -kInf, 0.0);
    double wsum = 0.0;
    for (int k = 0; k < ny; ++k) {
      const int w = d.uni(1, 20);
      s.coef(r, ys[static_cast<size_t>(k)], w);
      wsum += w;
    }
    s.coef(r, f, e * es);
    s.rows[static_cast<size_t>(r)].ub = std::round(wsum * u) - (tight ? part * e * F : 0.0);
  }
  s.guard_pref = ys;
  return s;
}

// Moves the cost of one y so that a point comes a little above the best one: by more than a search at gap 0 may lose
// (the arm's allowance) and, where the objective is large enough, by less than safe_objective's 1e-6 of it. The points
// are the y's assignments with f from row 0; only models whose best point and tie hold every side exactly are tied.
void make_near_tie(Spec& s, const std::vector<int>& ys, int f, Draw& d) {
  struct Point {
    std::vector<char> y;
    double f = 0.0, z = 0.0;
  };
  const size_t ny = ys.size(), uf = static_cast<size_t>(f);
  const auto at = [&](const Spec::Row& r, const std::vector<char>& y, double fv, double* fa) {
    double a = 0.0;
    for (const auto& [j, v] : r.terms) {
      if (j == f) *fa = v, a += v * fv;
      for (size_t k = 0; k < ny; ++k) a += ys[k] == j && y[k] ? v : 0.0;
    }
    return a;
  };
  const auto value = [&](Point& p) {
    p.z = s.cols[uf].obj * p.f;
    for (size_t k = 0; k < ny; ++k) p.z += p.y[k] ? s.cols[static_cast<size_t>(ys[k])].obj : 0.0;
  };
  std::vector<Point> pts;
  for (unsigned mask = 0; mask < 1u << ny; ++mask) {
    Point p;
    for (size_t k = 0; k < ny; ++k) p.y.push_back(static_cast<char>(mask >> k & 1u));
    double fa = 1.0;
    const double rest = at(s.rows[0], p.y, 0.0, &fa);
    p.f = (s.rows[0].ub - rest) / fa;
    bool ok = true;
    for (size_t i = 1; i < s.rows.size() && ok; ++i) ok = at(s.rows[i], p.y, p.f, &fa) <= s.rows[i].ub;
    if (!ok) continue;
    value(p);
    pts.push_back(p);
  }
  const int pick = d.uni(1, 4);
  const double u = d.unit();
  const auto order = [&] {
    std::sort(pts.begin(), pts.end(),
              [](const Point& p, const Point& q) { return p.z < q.z || (p.z == q.z && p.y < q.y); });
  };
  order();
  if (pts.size() <= static_cast<size_t>(pick)) return;
  const Point a = pts[0], b = pts[static_cast<size_t>(pick)];
  const double lo = 2e-6 + 4e-9 * std::abs(a.z), hi = std::max(2.0 * lo, 0.9e-6 * std::abs(a.z));
  const double eps = lo + (hi - lo) * u * u;
  for (size_t k = 0; k < ny; ++k) {
    if (!b.y[k] || a.y[k]) continue;
    double& cost = s.cols[static_cast<size_t>(ys[k])].obj;
    const double old = cost;
    cost -= b.z - a.z - eps;
    for (Point& p : pts) value(p);
    order();
    // a is still the best, by lo at least (other points have this column too).
    if (pts[0].y == a.y && pts[1].z - pts[0].z >= 0.99 * lo) {
      // The guard goes to a y that the best point has and the tie has not: the tie is found first.
      std::vector<int> first, rest;
      for (size_t q = 0; q < ny; ++q) (a.y[q] && !b.y[q] ? first : rest).push_back(ys[q]);
      first.insert(first.end(), rest.begin(), rest.end());
      s.guard_pref = first;
      return;
    }
    cost = old;
    for (Point& p : pts) value(p);
    order();
  }
}

// The conflict family's structure with two best points closer than safe_objective's trust (T-0773, T-0777). The sizes
// are those of T-0773's wrong models. Whole numbers in the equation and powers of two as scales: the planted point
// holds the model exactly, so the exact optimum decides every wrong answer.
Spec neartie_model(Draw& d) {
  Spec s;
  const int ny = d.uni(3, 6);
  const double size = Draw::pow10(d.uni(0, 2));  // the trust is relative to the objective
  std::vector<int> ys;
  for (int k = 0; k < ny; ++k) {
    const int c = d.uni(1, 9);
    ys.push_back(s.col("y" + std::to_string(k), -size * c, 0.0, 1.0, VarType::Binary, kCore));
  }
  // f = (g + sum alpha_k y_k) / unit over two or three y's: one alpha of 1.2e9 to 4e9, the others of 1e8 to 4e8. f's
  // cost makes the large one's y dearer by 0.5 to 4 times the largest cost of a y (or cheaper, in one case of four).
  const double unit = std::ldexp(1.0, -d.uni(0, 4));
  const double large = std::round(1.2e9 + 2.8e9 * d.unit());
  const double by = (0.5 + 3.5 * d.unit()) * 9.0 * size;
  const double fs = d.sign(4);
  const double as = d.sign(2);
  const int f = s.col("f", by * fs * as * unit / large, -kInf, kInf, VarType::Continuous, kFree);
  const double gm = std::round(d.mag(0, 5));
  const double gs = d.sign(2);
  const int def = s.row("def", gm * gs, gm * gs);
  s.coef(def, f, unit);
  const int in = d.uni(2, 3), first = d.uni(0, ny - 1);
  for (int k = 0; k < in; ++k) {
    const double small = std::round(1e8 + 3e8 * d.unit());
    s.coef(def, ys[static_cast<size_t>((first + k) % ny)], -as * (k == 0 ? large : small));
  }
  const int nk = d.uni(1, 3);
  for (int i = 0; i < nk; ++i) {
    const double rs = std::ldexp(1.0, d.uni(0, 20));
    const int r = s.row("kn" + std::to_string(i), -kInf, 0.0);
    double wsum = 0.0;
    for (int k = 0; k < ny; ++k) {
      const int w = d.uni(1, 20);
      s.coef(r, ys[static_cast<size_t>(k)], w * rs);
      wsum += w;
    }
    const double e = d.mag(-12, -11);
    const double es = d.sign(2);
    const int with_f = d.uni(0, 1);
    if (with_f) s.coef(r, f, e * es * unit * rs);
    const double u = 0.3 + 0.4 * d.unit();
    const double part = 0.2 + 0.6 * d.unit();
    s.rows[static_cast<size_t>(r)].ub = (std::round(wsum * u) + part) * rs;
  }
  s.guard_pref = ys;
  make_near_tie(s, ys, f, d);
  return s;
}

Spec intclose_model(Draw& d) {
  Spec s;
  const int np = d.uni(1, 3);
  std::vector<int> ys;
  for (int k = 0; k < np; ++k) {
    const std::string t = std::to_string(k);
    const double V = d.mag(-3, -1);
    const double cv = d.mag(3, 4);
    const double frac = 0.2 + 0.6 * d.unit();
    const double ratio = d.mag(-8, -5);
    const double cy = d.mag(0, 2);
    const double delta = V * frac;
    const double A = delta / ratio;
    const int y = s.col("y" + t, cy, 0.0, 1.0, VarType::Binary, kCore);
    const int v = s.col("v" + t, -cv, 0.0, V, VarType::Continuous, kFree);
    const int r = s.row("ic" + t, -(V - delta), kInf);
    s.coef(r, y, A);
    s.coef(r, v, -1.0);
    ys.push_back(y);
    s.guard_pref.push_back(y);
  }
  const int link = d.uni(0, 1);
  if (np >= 2 && link) {
    const int r = s.row("link", -kInf, np - 1.0);
    for (int y : ys) s.coef(r, y, 1.0);
  }
  add_noise(s, d);
  return s;
}

Spec margin_model(Draw& d) {
  Spec s;
  const int k = d.uni(2, 4);
  const double base = d.mag(0, 2);
  const int one = s.row("one", 1.0, 1.0);
  for (int o = 0; o < k; ++o) {
    const std::string t = std::to_string(o);
    const double delta = d.mag(-2, 0);
    const double c = d.mag(2, 3);
    const double L = d.mag(-2, 0);
    const double span = 1.0 + d.unit();
    const int y = s.col("y" + t, base + delta - c * L, 0.0, 1.0, VarType::Binary, kCore);
    const int v = s.col("v" + t, c, 0.0, L * span, VarType::Continuous, kFree);
    s.coef(one, y, 1.0);
    const int r = s.row("vlb" + t, 0.0, kInf);
    s.coef(r, v, 1.0);
    s.coef(r, y, -L);
    s.guard_pref.push_back(y);
  }
  return s;
}

Spec symmetric_model(Draw& d) {
  Spec s;
  const int k = d.uni(2, 3);     // blocks
  const int t = d.uni(2, 3);     // tasks
  const int open = d.uni(0, 1);  // opening binaries
  const int part = d.uni(0, 2);  // 0: each task in exactly one block
  const int zint = d.uni(0, 1);  // items integers 0..2, else binaries
  std::vector<int> w, p;
  int sumw = 0, maxw = 0, sump = 0;
  for (int i = 0; i < t; ++i) {
    const int wi = d.uni(1, 6);
    const int pi = d.uni(1, 5);
    w.push_back(wi);
    p.push_back(pi);
    sumw += wi, maxw = std::max(maxw, wi), sump += pi;
  }
  const int cap_lo = part == 0 ? std::max(maxw, (sumw + k - 1) / k) : maxw;
  const int cap = d.uni(cap_lo, std::max(cap_lo, sumw - 1));
  const int fopen = d.uni(1, 6);
  const int cl = d.uni(1, 2);
  const int lub = d.uni(0, 1);
  const int pz = d.uni(1, 5);
  const int zub = zint ? 2 : 1;
  int m = d.uni(2, 4);
  // The core: t k assignment binaries, k opening ones, the anchor and m items, at most kMaxAssignments.
  const int bits = t * k + (open ? k : 0) + 1;
  for (;;) {
    long long a = 1LL << bits;
    for (int j = 0; j < m; ++j) a *= zub + 1;
    if (a <= kMaxAssignments || m == 0) break;
    --m;
  }
  std::vector<std::vector<int>> x(static_cast<size_t>(t), std::vector<int>(static_cast<size_t>(k)));
  std::vector<int> y, load;
  for (int c = 0; c < k; ++c) {
    for (int i = 0; i < t; ++i) {
      x[static_cast<size_t>(i)][static_cast<size_t>(c)] =
          s.col("x" + std::to_string(i) + "_" + std::to_string(c), -p[static_cast<size_t>(i)], 0.0, 1.0,
                VarType::Binary, kCore);
    }
    if (open) y.push_back(s.col("y" + std::to_string(c), fopen, 0.0, 1.0, VarType::Binary, kCore));
    load.push_back(s.col("L" + std::to_string(c), 0.25 * cl, 0.0, lub ? cap : kInf, VarType::Continuous, kFree));
    s.col_lead.back() = load[0];
  }
  for (int i = 0; i < t; ++i) {
    const int r = s.row("task" + std::to_string(i), part == 0 ? 1.0 : -kInf, 1.0);
    for (int c = 0; c < k; ++c) s.coef(r, x[static_cast<size_t>(i)][static_cast<size_t>(c)], 1.0);
  }
  int cap0 = -1, load0 = -1;
  for (int c = 0; c < k; ++c) {
    const size_t cc = static_cast<size_t>(c);
    const int rc = s.row("cap" + std::to_string(c), -kInf, open ? 0.0 : cap);
    const int rl = s.row("load" + std::to_string(c), 0.0, 0.0);
    if (c == 0) cap0 = rc, load0 = rl;
    s.row_lead[static_cast<size_t>(rc)] = cap0;
    s.row_lead[static_cast<size_t>(rl)] = load0;
    for (int i = 0; i < t; ++i) {
      const size_t ii = static_cast<size_t>(i);
      s.coef(rc, x[ii][cc], w[ii]);
      s.coef(rl, x[ii][cc], -w[ii]);
    }
    if (open) s.coef(rc, y[cc], -cap);
    s.coef(rl, load[cc], 1.0);
  }
  std::vector<int> z;
  for (int j = 0; j < m; ++j) {
    z.push_back(s.col("z" + std::to_string(j), -pz, 0.0, zub, zint ? VarType::Integer : VarType::Binary, kCore));
    s.col_lead.back() = z[0];
  }
  const int anchor = s.col("a", -(sump + m * zub * pz + 1), 0.0, 1.0, VarType::Binary, kCore);
  s.guard_pref.push_back(anchor);
  if (m > 0) {
    const int a = d.uni(1, 5);
    const int aa = d.uni(1, 5);
    const int room = d.uni(1, std::max(1, m * zub - 1));
    const int r = s.row("items", -kInf, aa + a * room);
    for (int j : z) s.coef(r, j, a);
    s.coef(r, anchor, aa);
  }
  return s;
}

Spec fullorb_model(Draw& d) {
  Spec s;
  const int k = d.uni(2, 3);      // blocks
  int t = d.uni(2, 4);            // tasks
  int open = d.uni(0, 3) != 0;    // opening binaries
  int cnt = d.uni(0, 1);          // count integers v_c <= sum_i x_ic (0..2)
  // The core: t k assignment binaries, k opening ones, k counts and the anchor, at most kMaxAssignments.
  for (;;) {
    long long a = 1LL << (t * k + (open ? k : 0) + 1);
    for (int c = 0; c < k && cnt; ++c) a *= 3;
    if (a <= kMaxAssignments) break;
    if (t > 3) {
      --t;
    } else if (cnt && open) {
      cnt = 0;
    } else if (t > 2) {
      --t;
    } else if (cnt) {
      cnt = 0;
    } else {
      open = 0;
    }
  }
  // Mostly covering rows and costs of 0 or more, tight capacities, costly blocks: the LP is fractional as in bin
  // packing, and the tree has to branch.
  std::vector<int> w, cost, kind;
  int sumw = 0, maxw = 0, sumc = 0;
  for (int i = 0; i < t; ++i) {
    const int wi = d.uni(1, 6);
    const int ci = d.uni(-2, 3);
    const int ki = d.uni(0, 7);
    w.push_back(wi);
    cost.push_back(ci);
    kind.push_back(ki >= 6 ? 0 : ki);  // 0 in three of eight
    sumw += wi, maxw = std::max(maxw, wi), sumc += std::abs(ci);
  }
  const int cap_lo = std::max(maxw, (sumw + k - 1) / k);
  const int cap = d.uni(cap_lo, cap_lo + maxw / 2);
  const int fopen = d.uni(2, 8);
  const int cv = d.uni(-3, 2);
  const int cl = d.uni(1, 2);
  const int lub = d.uni(0, 1);
  std::vector<std::vector<int>> x(static_cast<size_t>(t), std::vector<int>(static_cast<size_t>(k)));
  std::vector<int> y, v, load;
  for (int c = 0; c < k; ++c) {
    for (int i = 0; i < t; ++i) {
      x[static_cast<size_t>(i)][static_cast<size_t>(c)] = s.col("x" + std::to_string(i) + "_" + std::to_string(c),
                                                                cost[static_cast<size_t>(i)], 0.0, 1.0,
                                                                VarType::Binary, kCore);
    }
    if (open) y.push_back(s.col("y" + std::to_string(c), fopen, 0.0, 1.0, VarType::Binary, kCore));
    if (cnt) {
      v.push_back(s.col("v" + std::to_string(c), cv, 0.0, 2.0, VarType::Integer, kCore));
      s.col_lead.back() = v[0];
    }
    load.push_back(s.col("L" + std::to_string(c), 0.25 * cl, 0.0, lub ? cap : kInf, VarType::Continuous, kFree));
    s.col_lead.back() = load[0];
  }
  for (int i = 0; i < t; ++i) {
    // 0: at least one block, 1: at most two, 2: one or two, 3: exactly two, 4: no row, 5: at most one (packing).
    const int ki = kind[static_cast<size_t>(i)];
    if (ki == 4) continue;
    const double lo = ki == 0 || ki == 2 ? 1.0 : ki == 3 ? 2.0 : -kInf;
    const double hi = ki == 0 ? kInf : ki == 5 ? 1.0 : 2.0;
    const int r = s.row("task" + std::to_string(i), lo, hi);
    for (int c = 0; c < k; ++c) s.coef(r, x[static_cast<size_t>(i)][static_cast<size_t>(c)], 1.0);
  }
  int cap0 = -1, load0 = -1, cnt0 = -1;
  for (int c = 0; c < k; ++c) {
    const size_t cc = static_cast<size_t>(c);
    const int rc = s.row("cap" + std::to_string(c), -kInf, open ? 0.0 : cap);
    const int rl = s.row("load" + std::to_string(c), 0.0, 0.0);
    if (c == 0) cap0 = rc, load0 = rl;
    s.row_lead[static_cast<size_t>(rc)] = cap0;
    s.row_lead[static_cast<size_t>(rl)] = load0;
    for (int i = 0; i < t; ++i) {
      const size_t ii = static_cast<size_t>(i);
      s.coef(rc, x[ii][cc], w[ii]);
      s.coef(rl, x[ii][cc], -w[ii]);
    }
    if (open) s.coef(rc, y[cc], -cap);
    s.coef(rl, load[cc], 1.0);
    if (cnt) {
      const int rv = s.row("cnt" + std::to_string(c), -kInf, 0.0);
      if (c == 0) cnt0 = rv;
      s.row_lead[static_cast<size_t>(rv)] = cnt0;
      s.coef(rv, v[cc], 1.0);
      for (int i = 0; i < t; ++i) s.coef(rv, x[static_cast<size_t>(i)][cc], -1.0);
    }
  }
  const int anchor = s.col("a", -(k * (sumc + 2 * std::abs(cv) + fopen) + 1), 0.0, 1.0, VarType::Binary, kCore);
  s.guard_pref.push_back(anchor);
  return s;
}

Spec involution_model(Draw& d) {
  Spec s;
  const int nb = d.uni(1, 3);  // blocks
  std::vector<int> n, zub;     // per block: items, their upper bound
  for (int q = 0; q < nb; ++q) {
    n.push_back(d.uni(2, 3));
    zub.push_back(d.uni(1, 2));
  }
  // The core: two copies of each block's items and the anchor, at most kMaxAssignments.
  for (;;) {
    long long a = 2;
    for (int q = 0; q < nb; ++q) {
      for (int j = 0; j < 2 * n[static_cast<size_t>(q)]; ++j) a *= zub[static_cast<size_t>(q)] + 1;
    }
    if (a <= kMaxAssignments) break;
    size_t big = 0;  // the block of the most item values: one value less, or one item less
    for (size_t q = 1; q < n.size(); ++q) {
      if (n[q] * zub[q] > n[big] * zub[big]) big = q;
    }
    if (zub[big] > 1) --zub[big];
    else --n[big];
  }
  int sump = 0, shared_max = 0;
  std::vector<std::pair<int, int>> shared;  // (column, weight) of the shared row
  for (int q = 0; q < nb; ++q) {
    const size_t qq = static_cast<size_t>(q);
    const std::string tq = std::to_string(q);
    const int cl = d.uni(1, 2);
    const int lub = d.uni(0, 1);
    const int pair_row = d.uni(0, 1);  // a row per item over both copies: x_0j + x_1j <= zub
    std::vector<int> w, p, sw;
    int sumw = 0, maxw = 0;
    for (int j = 0; j < n[qq]; ++j) {
      const int wj = d.uni(1, 6);
      const int pj = d.uni(1, 5);
      const int sj = d.uni(1, 4);
      w.push_back(wj);
      p.push_back(pj);
      sw.push_back(sj);
      sumw += wj * zub[qq], maxw = std::max(maxw, wj), sump += 2 * pj * zub[qq];
    }
    const int cap = d.uni(maxw, std::max(maxw, sumw - 1));
    // The two copies' item columns, side by side; which copy comes first is drawn per item (the order of the
    // lexicographic reduction is by column).
    std::vector<std::vector<int>> x(2, std::vector<int>(static_cast<size_t>(n[qq])));
    for (int j = 0; j < n[qq]; ++j) {
      const size_t jj = static_cast<size_t>(j);
      const int first = d.uni(0, 1);
      for (int k = 0; k < 2; ++k) {
        const int c = k == 0 ? first : 1 - first;
        x[static_cast<size_t>(c)][jj] = s.col("x" + tq + "_" + std::to_string(c) + "_" + std::to_string(j), -p[jj], 0.0,
                                               zub[qq], zub[qq] > 1 ? VarType::Integer : VarType::Binary, kCore);
        if (k == 1) s.col_lead.back() = x[static_cast<size_t>(first)][jj];
        shared.emplace_back(x[static_cast<size_t>(c)][jj], sw[jj]);
        shared_max += sw[jj] * zub[qq];
      }
    }
    int load0 = -1, cap0 = -1, rl0 = -1;
    for (int c = 0; c < 2; ++c) {
      const size_t cc = static_cast<size_t>(c);
      const int load = s.col("L" + tq + "_" + std::to_string(c), 0.25 * cl, 0.0, lub ? cap : kInf, VarType::Continuous,
                             kFree);
      if (c == 0) load0 = load;
      s.col_lead.back() = load0;
      const int rc = s.row("cap" + tq + "_" + std::to_string(c), -kInf, cap);
      const int rl = s.row("load" + tq + "_" + std::to_string(c), 0.0, 0.0);
      if (c == 0) cap0 = rc, rl0 = rl;
      s.row_lead[static_cast<size_t>(rc)] = cap0;
      s.row_lead[static_cast<size_t>(rl)] = rl0;
      for (int j = 0; j < n[qq]; ++j) {
        const size_t jj = static_cast<size_t>(j);
        s.coef(rc, x[cc][jj], w[jj]);
        s.coef(rl, x[cc][jj], -w[jj]);
      }
      s.coef(rl, load, 1.0);
    }
    if (pair_row) {
      for (int j = 0; j < n[qq]; ++j) {
        const size_t jj = static_cast<size_t>(j);
        const int r = s.row("pair" + tq + "_" + std::to_string(j), -kInf, zub[qq]);  // gamma maps it onto itself
        s.coef(r, x[0][jj], 1.0);
        s.coef(r, x[1][jj], 1.0);
      }
    }
  }
  const int anchor = s.col("a", -(sump + 1), 0.0, 1.0, VarType::Binary, kCore);
  s.guard_pref.push_back(anchor);
  const int aa = d.uni(1, 5);
  const int room = d.uni(1, std::max(1, shared_max - 1));
  const int r = s.row("shared", -kInf, aa + room);
  for (const auto& [j, a] : shared) s.coef(r, j, a);
  s.coef(r, anchor, aa);
  return s;
}

Spec orbfix_model(Draw& d) {
  Spec s;
  int k = d.uni(2, 4);  // copies
  int n = d.uni(4, 8);  // items per copy
  // The core: k n item binaries (at most 16) and the anchor, at most 2^17 assignments (Spec::max_assignments). Its
  // enumeration is most of the family's time: at most 20 binaries reached nodes in 36 of 600 cases without cuts, 16 in
  // 26 and 14 in 12, at 41, 7 and 4 s.
  s.max_assignments = 1LL << 17;
  while (k * n > 16) {
    if (n > 4) --n;
    else --k;
  }
  const int corr = d.uni(0, 3) != 0;  // profits w_j + delta (3 in 4): many ties, a long tree
  const int delta = d.uni(0, 3);
  const int load = d.uni(0, 1);  // a load column per copy
  const int cl = d.uni(1, 2);
  std::vector<int> w0, w1, p, lw;
  int sum0 = 0, sum1 = 0, sump = 0, lsum = 0;
  for (int j = 0; j < n; ++j) {
    const int a = d.uni(1, 9);
    const int b = d.uni(1, 9);
    const int q = d.uni(1, 9);
    const int l = d.uni(1, 5);
    w0.push_back(a);
    w1.push_back(b);
    p.push_back(corr ? a + delta : q);
    lw.push_back(l);
    sum0 += a, sum1 += b, sump += p.back(), lsum += l;
  }
  const int f0 = d.uni(3, 5);  // capacities a third to a half of the weights (tenths)
  const int f1 = d.uni(3, 5);
  const int cap0 = sum0 * f0 / 10, cap1 = sum1 * f1 / 10;
  std::vector<std::vector<int>> x(static_cast<size_t>(k), std::vector<int>(static_cast<size_t>(n)));
  int r00 = -1, r10 = -1, rl0 = -1, load0 = -1;
  for (int c = 0; c < k; ++c) {
    const size_t cc = static_cast<size_t>(c);
    const std::string tc = std::to_string(c);
    for (int j = 0; j < n; ++j) {
      const size_t jj = static_cast<size_t>(j);
      x[cc][jj] = s.col("x" + tc + "_" + std::to_string(j), -p[jj], 0.0, 1.0, VarType::Binary, kCore);
      s.col_lead.back() = x[0][jj];
    }
    const int r0 = s.row("kn0_" + tc, -kInf, cap0);
    const int r1 = s.row("kn1_" + tc, -kInf, cap1);
    if (c == 0) r00 = r0, r10 = r1;
    s.row_lead[static_cast<size_t>(r0)] = r00;
    s.row_lead[static_cast<size_t>(r1)] = r10;
    for (int j = 0; j < n; ++j) {
      const size_t jj = static_cast<size_t>(j);
      s.coef(r0, x[cc][jj], w0[jj]);
      s.coef(r1, x[cc][jj], w1[jj]);
    }
    if (load) {
      const int lc = s.col("L" + tc, 0.25 * cl, 0.0, kInf, VarType::Continuous, kFree);
      if (c == 0) load0 = lc;
      s.col_lead.back() = load0;
      const int rl = s.row("load" + tc, 0.0, 0.0);
      if (c == 0) rl0 = rl;
      s.row_lead[static_cast<size_t>(rl)] = rl0;
      for (int j = 0; j < n; ++j) s.coef(rl, x[cc][static_cast<size_t>(j)], -w0[static_cast<size_t>(j)]);
      s.coef(rl, lc, 1.0);
    }
  }
  const int anchor = s.col("a", -(k * sump + 1), 0.0, 1.0, VarType::Binary, kCore);
  s.guard_pref.push_back(anchor);
  const int aa = d.uni(1, 5);
  const int fl = d.uni(3, 5);
  const int r = s.row("link", -kInf, aa + lsum * k * fl / 10);
  for (int c = 0; c < k; ++c) {
    const size_t cc = static_cast<size_t>(c);
    for (int j = 0; j < n; ++j) s.coef(r, x[cc][static_cast<size_t>(j)], lw[static_cast<size_t>(j)]);
  }
  s.coef(r, anchor, aa);
  return s;
}

Spec rowhull_model(Draw& d) {
  Spec s;
  const int nb = d.uni(7, 12);
  const int with_int = d.uni(0, 2) == 0;
  const int kind = d.uni(0, 2);  // all covers, all packings, both
  std::vector<int> x;
  std::vector<double> xub;
  for (int j = 0; j < nb + with_int; ++j) {
    const int c = d.uni(2, 12);
    const int flip = d.uni(0, 1);
    const double cost = kind == 0 || (kind == 2 && flip) ? c : -c;
    const bool bin = j < nb;
    x.push_back(s.col("x" + std::to_string(j), cost, 0.0, bin ? 1.0 : 2.0, bin ? VarType::Binary : VarType::Integer, kCore));
    xub.push_back(bin ? 1.0 : 2.0);
  }
  const int rows = d.uni(1, 3);
  for (int i = 0; i < rows; ++i) {
    const std::string t = std::to_string(i);
    const bool cover = kind == 0 || (kind == 2 && i % 2 == 0);
    const int classes = d.uni(2, 6);
    const int form = d.uni(0, 2);
    const int K = d.uni(50, 400);
    std::vector<double> c;
    for (int k = 0; k < classes; ++k) {
      const int v = d.uni(1, 30);
      const int step = d.uni(0, 3);
      c.push_back(form == 0 ? v : form == 1 ? (k == 0 ? 1.0 : k % 3 + 1.0) * K + step : 0.1 * v);
    }
    const int r = s.row("hull" + t, -kInf, kInf);
    double total = 0.0;
    for (size_t j = 0; j < x.size(); ++j) {
      const int in = d.uni(0, 5);
      const int k = d.uni(0, classes - 1);
      if (in == 0) continue;
      s.coef(r, x[j], c[static_cast<size_t>(k)]);
      total += c[static_cast<size_t>(k)] * xub[j];
    }
    const double share = 0.25 + 0.5 * d.unit();
    const double side = form == 2 ? std::round(10.0 * share * total) / 10.0 : std::round(share * total);
    (cover ? s.rows[static_cast<size_t>(r)].lb : s.rows[static_cast<size_t>(r)].ub) = side;
    const int slack = d.uni(0, 1);
    const int a = d.uni(1, 4);
    const int price = d.uni(1, 30);
    if (slack) {
      const int f = s.col("s" + t, (cover ? 1.0 : -1.0) * price * 5.0 * a / std::max(1.0, total), 0.0, cover ? kInf : total,
                          VarType::Continuous, kFree);
      s.coef(r, f, a);
    }
  }
  s.guard_pref.push_back(x[0]);
  add_noise(s, d);
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// The move to large magnitudes (a sequenced copy of T-0107's scale_model without its link rows; the planted point
// is mapped with the columns).

enum Kind { kScaleCol, kShiftCol, kAffineCol, kShiftInt, kBigShift, kScaleRow, kKinds };
const char* const kKindNames[kKinds] = {"column scaled", "column shifted", "column affine", "integer shifted",
                                        "shift >= 1e8", "row scaled"};

struct Scaled {
  Model ref, m;
  std::vector<double> xref, x;  // the planted optimum in each
  double obj = 0.0;             // its objective
  unsigned kinds = 0;
  std::vector<int> col_lead, row_lead;  // Spec's (empty: each its own)
};

// 10 to 1e9, half of the draws 1e8 to 1e9.
double shift_magnitude(Draw& d) {
  const int big = d.uni(0, 1);
  return big ? d.mag(8, 8) : d.mag(1, 8);
}

void scale(Scaled& s, Draw& d) {
  const Model& r = s.ref;
  Model& m = s.m;
  m = r;
  s.x = s.xref;
  const Index n = r.num_cols(), nr = r.num_rows();
  const size_t un = static_cast<size_t>(n), unr = static_cast<size_t>(nr);
  const auto col_lead = [&](size_t j) { return s.col_lead.empty() ? j : static_cast<size_t>(s.col_lead[j]); };
  const auto row_lead = [&](size_t i) { return s.row_lead.empty() ? i : static_cast<size_t>(s.row_lead[i]); };
  const int pc = d.uni(1, 4);
  const int pr = d.uni(0, 2);
  // Each column's largest |a_ij| and magnitude (bounds, planted value), over the columns it leads (Spec::col_lead).
  std::vector<double> amax(un, 1.0), bmax(un, 1.0);
  for (Index j = 0; j < n; ++j) {
    const size_t jj = static_cast<size_t>(j), lead = col_lead(jj);
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) amax[lead] = std::max(amax[lead], std::abs(r.A.value[p]));
    bmax[lead] = std::max(bmax[lead], std::abs(s.xref[jj]));
    if (is_finite(r.col_lb[jj])) bmax[lead] = std::max(bmax[lead], std::abs(r.col_lb[jj]));
    if (is_finite(r.col_ub[jj])) bmax[lead] = std::max(bmax[lead], std::abs(r.col_ub[jj]));
  }
  std::vector<double> sc(un, 1.0), q(un, 0.0), shifts(un, 0.0);
  std::vector<int> kinds(un, -1);  // the move of each column (-1: none)
  for (Index j = 0; j < n; ++j) {
    const size_t jj = static_cast<size_t>(j), lead = col_lead(jj);
    const double l = r.col_lb[jj], u = r.col_ub[jj];
    double sf = 1.0, shift = 0.0;
    int kind = -1;
    if (lead != jj) {  // as its lead (the same data): no draws
      sf = sc[lead], shift = shifts[lead], kind = kinds[lead];
      if (kind < 0) continue;
    } else {
      const int t = d.uni(1, 4);
      if (t > pc) continue;
      const bool binary = r.col_type[jj] == VarType::Binary ||
                          (r.col_type[jj] == VarType::Integer && r.col_lb[jj] >= 0.0 && r.col_ub[jj] <= 1.0);
      if (r.col_type[jj] == VarType::Continuous) {
        const int pick = d.uni(0, 2);
        kind = pick == 0 ? kScaleCol : pick == 1 ? kShiftCol : kAffineCol;
        if (kind != kShiftCol) {
          const double mg = d.mag(0, 5);
          const double sg = d.sign(4);
          sf = std::min(mg, 1e9 / bmax[jj]) * sg;
        }
        if (kind != kScaleCol) {
          const double mg = shift_magnitude(d);
          const double sg = d.sign(3);
          shift = std::min(mg, 2e9 * std::abs(sf) / amax[jj]) * sg;
        }
      } else if (r.col_type[jj] == VarType::Integer && !binary) {
        kind = kShiftInt;
        sf = d.sign(4);
        const double mg = shift_magnitude(d);
        const double sg = d.sign(3);
        shift = std::round(std::min(mg, 2e9 / amax[jj])) * sg;
      } else {
        continue;
      }
    }
    sc[jj] = sf;
    shifts[jj] = shift;
    kinds[jj] = kind;
    q[jj] = shift / sf;
    double nl = is_finite(l) ? l * sf + shift : (sf > 0 ? -kInf : kInf);
    double nu = is_finite(u) ? u * sf + shift : (sf > 0 ? kInf : -kInf);
    if (sf < 0) std::swap(nl, nu);
    m.col_lb[jj] = nl;
    m.col_ub[jj] = nu;
    m.obj[jj] = r.obj[jj] / sf;
    m.obj_offset -= r.obj[jj] * q[jj];
    s.x[jj] = s.xref[jj] * sf + shift;
    s.kinds |= 1u << kind;
    if (std::abs(shift) >= 1e8) s.kinds |= 1u << kBigShift;
  }
  std::vector<double> dside(unr, 0.0), mag(unr, 1.0);
  for (Index j = 0; j < n; ++j) {
    const size_t jj = static_cast<size_t>(j);
    double cm = 1.0;
    if (is_finite(m.col_lb[jj])) cm = std::max(cm, std::abs(m.col_lb[jj]));
    if (is_finite(m.col_ub[jj])) cm = std::max(cm, std::abs(m.col_ub[jj]));
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) {
      const size_t i = static_cast<size_t>(r.A.index[p]);
      m.A.value[p] = r.A.value[p] / sc[jj];
      dside[i] += r.A.value[p] * q[jj];
      mag[i] = std::max(mag[i], std::abs(m.A.value[p]) * cm);
    }
  }
  for (size_t i = 0; i < unr; ++i) {
    if (is_finite(r.row_lb[i])) m.row_lb[i] = r.row_lb[i] + dside[i], mag[i] = std::max(mag[i], std::abs(m.row_lb[i]));
    if (is_finite(r.row_ub[i])) m.row_ub[i] = r.row_ub[i] + dside[i], mag[i] = std::max(mag[i], std::abs(m.row_ub[i]));
  }
  for (size_t i = 0; i < unr; ++i) mag[row_lead(i)] = std::max(mag[row_lead(i)], mag[i]);
  std::vector<double> rs(unr, 1.0);
  for (size_t i = 0; i < unr; ++i) {
    if (row_lead(i) != i) {  // as its lead: no draws
      rs[i] = rs[row_lead(i)];
      continue;
    }
    const int t = d.uni(1, 3);
    if (t > pr) continue;
    const double mg = d.mag(0, 5);
    const double f = std::min(mg, 2e9 / mag[i]);
    if (f <= 1.0) continue;
    const double sg = d.sign(4);
    rs[i] = f * sg;
    s.kinds |= 1u << kScaleRow;
  }
  for (Index p = 0; p < m.A.nnz(); ++p) m.A.value[p] *= rs[static_cast<size_t>(m.A.index[p])];
  for (size_t i = 0; i < static_cast<size_t>(nr); ++i) {
    double lo = m.row_lb[i] * rs[i], hi = m.row_ub[i] * rs[i];
    if (rs[i] < 0) std::swap(lo, hi);
    m.row_lb[i] = lo, m.row_ub[i] = hi;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The oracle.

// The magnitude of m's objective at x: |offset| + sum |c_j x_j|.
double objective_magnitude(const Model& m, const std::vector<double>& x) {
  double s = std::abs(m.obj_offset);
  for (Index j = 0; j < m.num_cols(); ++j) s += std::abs(m.obj[static_cast<size_t>(j)] * x[static_cast<size_t>(j)]);
  return s;
}

// x with its integers rounded holds every bound and row to 1e-9 + 1e-13 of its magnitude.
bool exact_point(const Model& m, std::vector<double> x) {
  const double rel = 1e-13;
  for (Index j = 0; j < m.num_cols(); ++j) {
    const size_t jj = static_cast<size_t>(j);
    if (is_integral_type(m.col_type[jj])) x[jj] = std::round(x[jj]);
    if (x[jj] < m.col_lb[jj] - 1e-9 - rel * std::abs(m.col_lb[jj])) return false;
    if (x[jj] > m.col_ub[jj] + 1e-9 + rel * std::abs(m.col_ub[jj])) return false;
  }
  std::vector<double> mag(static_cast<size_t>(m.num_rows()), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      mag[static_cast<size_t>(m.A.index[p])] += std::abs(m.A.value[p] * x[static_cast<size_t>(j)]);
    }
  }
  const std::vector<double> act = m.row_activity(x);
  for (size_t i = 0; i < static_cast<size_t>(m.num_rows()); ++i) {
    if (std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) > 1e-9 + rel * mag[i]) return false;
  }
  return true;
}

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
int process_id() { return _getpid(); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
int process_id() { return static_cast<int>(getpid()); }
#endif

// Sends the process's stdout and stderr to one temporary file until text(). The solver logs its level-0 lines to
// stdout; a sub-MIP prints its DEBUG-SOL summary (and RINS its fixings) to stderr (heuristics/submip.cpp), and the
// oracle needs those in their place among the others (T-0158). The logger flushes every line and stderr is unbuffered,
// so each line is one write, and both descriptors share the file's offset: the lines are in the order they were
// printed. (A process that dies in a solve, as a checking switch's abort does, loses what it printed to stderr:
// replay the case with the CLI.)
class CaptureOutput {
 public:
  CaptureOutput() {
    std::fflush(stdout);
    std::fflush(stderr);
    file_ = std::tmpfile();
    if (!file_) return;
    for (int k = 0; k < 2; ++k) {
      const int fd = fd_of(k == 0 ? stdout : stderr);
      saved_[k] = fd_dup(fd);
      if (saved_[k] >= 0 && fd_dup2(fd_of(file_), fd) < 0) fd_close(saved_[k]), saved_[k] = -1;
    }
  }
  CaptureOutput(const CaptureOutput&) = delete;
  CaptureOutput& operator=(const CaptureOutput&) = delete;
  ~CaptureOutput() { text(); }
  // Restores stdout and stderr; returns what was written to them.
  std::string text() {
    std::fflush(stdout);
    std::fflush(stderr);
    for (int k = 0; k < 2; ++k) {
      if (saved_[k] < 0) continue;
      fd_dup2(saved_[k], fd_of(k == 0 ? stdout : stderr));
      fd_close(saved_[k]);
      saved_[k] = -1;
    }
    std::string s;
    if (file_) {
      std::rewind(file_);
      char buf[4096];
      size_t k;
      while ((k = std::fread(buf, 1, sizeof buf, file_)) > 0) s.append(buf, k);
      std::fclose(file_);
      file_ = nullptr;
    }
    return s;
  }

 private:
  std::FILE* file_ = nullptr;
  int saved_[2] = {-1, -1};  // the process's stdout and stderr while captured
};

bool write_point(const std::string& file, const std::vector<double>& x) {
  std::FILE* f = std::fopen(file.c_str(), "w");
  if (!f) return false;
  for (double v : x) std::fprintf(f, "%.17g\n", v);
  return std::fclose(f) == 0;
}

std::string temp_point_file() {
#ifdef _WIN32
  const char* dir = std::getenv("TEMP");
  if (!dir || !*dir) dir = ".";
#else
  const char* dir = std::getenv("TMPDIR");
  if (!dir || !*dir) dir = "/tmp";
#endif
  static int counter = 0;
  return std::string(dir) + "/popso_search_fuzz_" + std::to_string(process_id()) + "_" + std::to_string(++counter) +
         ".sol";
}

enum LineKind {
  kCutNode,
  kCutLoop,
  kRootCut,
  kConflict,
  kExcludeGlobal,
  kExcludeNode,
  kOrbitope,
  kRcFix,
  kChildBound,
  kBranches,
  kNoChild,
  kLpRow,
  kClosed,
  kInfo,
  kUnknown,
  kLineKinds
};
const char* const kLineNames[kLineKinds] = {"node cut",   "cut-loop cut", "root cut", "conflict", "excludes globally",
                                            "excludes at a node", "orbitope", "rcfix", "child bound", "branching",
                                            "no child",   "LP row",       "closed",   "info",     "unknown"};

// The DEBUG-SOL lines of one solve, read (see the file's comment).
struct Lines {
  long loaded = -1;      // values the main search loaded (-1: no line)
  bool violates = false;  // the main search found the point violating its rows
  int count[kLineKinds] = {};
  int faults[kLineKinds] = {};
  int sub_gated = 0;    // lines that hold only below a sub-MIP's cutoff (its objective may be another): not judged
  int within_gap = 0;   // lines that hold only below the cutoff, with an incumbent within the gap of the optimum
  int imprecise = 0;    // "no child" lines where the optimum is outside the node by more than 1e-6
  int lp_above = 0;     // closures whose LP value is above the optimum's (the LP's tolerance), judged as the others
  int integral_lp = 0;  // closures by the node's integral LP point, made the incumbent within the gap (next line)
  int root_redo = 0;    // root "closures" followed by more of the tree: the root was solved again, not closed
  int symmetric = 0;    // branchings whose children drop the point by orbital fixing (out of this fuzz's scope)
  int cut_within_gap = 0;  // cuts violated by the point with the incumbent within the gap (also in within_gap)
  int trusted_bounds = 0;  // child bounds above the optimum by more than the strict slack, inside the LP's trust
  std::vector<std::string> fault_lines;
  std::string all;  // every DEBUG-SOL line
};

double after(const char* line, const char* key) {
  const char* p = std::strstr(line, key);
  return p ? std::strtod(p + std::strlen(key), nullptr) : std::nan("");
}

bool finite_value(double v) { return std::isfinite(v) && std::abs(v) < 1e29; }

// The branching columns of a "no child" line: true if the optimum is inside the node's bounds (1e-6, absolute) on
// each of them, i.e. the branching itself dropped it (the line's own containment test is relative).
bool no_child_inside(const char* p) {
  bool any = false;
  for (const char* q = std::strstr(p, "(value "); q; q = std::strstr(q + 1, "(value ")) {
    char* e = nullptr;
    const double v = std::strtod(q + 7, &e);
    const char* b = std::strstr(e, "node [");
    if (!b) return false;
    const double l = std::strtod(b + 6, &e);
    const double u = std::strtod(e + 1, nullptr);
    if (v < l - 1e-6 || v > u + 1e-6) return false;
    any = true;
  }
  return any;
}

// zint: the planted point's objective without the offset; mag: the objective's magnitude there.
//
// Which lines are faults. A line that holds for every feasible point (a child bound or a closing LP value above
// the point's own objective, a conflict without a cutoff) is a fault wherever the point was loaded: in the main
// search or in a sub-MIP that loaded it (which checked it against its own bounds and rows). A line that holds
// only for points below the cutoff (reductions by the objective, conflicts with a cutoff, reduced-cost fixing,
// nodes closed at or below the optimum's value, branchings dropping a point the propagation left on the edge,
// and cuts: they are made on bounds that the root's reduced-cost fixing may have tightened, without a line) is a
// fault in the main search when there is no incumbent yet or the incumbent is worse than the optimum by more
// than the gap: a pruning the gap allows cannot change the answer (such cuts are counted apart, as a lead: a cut
// made after the optimum's value was found is judged by nothing else). A child bound is c^T x where safe_objective
// trusts it, up to 1e-6 max(1, |c^T x|) above what the LP proves: where the gap is wider than that, a line inside
// it is counted and is no fault (T-0777; conflict 5170002 #8957, right at every gap).
// made after the optimum's value was found is judged by nothing else). In a sub-MIP (its objective may be a
// proximity one) such lines are counted only. A sub-MIP's lines run from its "loaded" line to its summary ("...
// integers fixed, the optimum (...) is inside (...)"), which the thread that ran it prints on stderr when it ends
// (T-0158). The main search is back when every sub-MIP that loaded the point has printed its summary: a count, since
// the helper thread's sub-MIPs (repair, polish) run beside the main search and its own sub-MIPs. A summary that says
// the optimum is outside ends nothing: that sub-MIP's bounds exclude the point, and its load's test is the tighter
// one. A sub-MIP whose cutoff the point does not beat prints no summary; the main search's next incumbent line
// (printed by the main search only) ends every window, as it did alone before T-0158. A node without children is
// reported closed before its integral LP point (rounded, the rest re-solved) becomes the incumbent: a closure
// followed at once by an incumbent line from the LP within the gap of the optimum is no fault (the closure cannot
// change the answer).
// The root is reported closed too when it is solved again (strong branching fixed columns globally, or the root
// heuristics found an incumbent): the line then ends "(the root is solved again)" and is not judged (T-0213), and
// an unmarked root closure followed by another main-search line about a node is no fault (closing the root ends
// the tree). A global fixing's line ("excludes the optimum globally") prints the incumbent it was made under and is
// judged by that one: the root reduced-cost fixing a new incumbent triggers prints before the incumbent's line. A node closed without a cutoff (as infeasible) is a fault in the main search
// only: a sub-MIP closes nodes under its own objective's cutoff, on its integral points and on its limits without
// a line. A branching whose children drop the point by orbital fixing ("orbit 1") is not judged: a symmetric copy
// stays, and symmetry is not this fuzz's subject.
Lines read_lines(const std::string& out, double zint, double offset, double mag, const SolverParams& prm) {
  Lines L;
  int searches = 0;
  int open = 0;            // sub-MIPs that loaded the point and have not printed their summary yet
  bool uncertain = false;  // open > 0: the lines may be a sub-MIP's
  double inc = std::nan("");  // the main search's incumbent, without the offset
  double pending_lp = std::nan("");  // set (the LP value) when the line before was a closure counted as a fault
  bool pending_listed = false;       // whether that closure is in fault_lines
  int root_fault = -2;  // the main search's last root closure counted as a fault: its fault_lines index, -1 if not
                        // listed, -2 for none
  const double slack0 = 1e-6 + 1e-13 * mag;
  auto slack = [&](double v) { return slack0 + 1e-9 * std::max(std::abs(v), std::abs(zint)); };
  auto gap = [&](double ref) { return std::max(prm.mip_rel_gap * std::max(std::abs(ref + offset), 1e-10), prm.mip_abs_gap); };
  // ref worse than the optimum by more than the gap (the gated lines' condition for a fault)
  auto beyond_gap = [&](double ref) { return !finite_value(ref) || ref - zint > gap(ref) + slack(ref); };
  size_t pos = 0;
  while (pos < out.size()) {
    size_t end = out.find('\n', pos);
    if (end == std::string::npos) end = out.size();
    const std::string line = out.substr(pos, end - pos);
    pos = end + 1;
    const size_t at = line.find("DEBUG-SOL: ");
    if (at == std::string::npos) continue;
    L.all += line + "\n";
    const char* p = line.c_str() + at + 11;
    if (std::strncmp(p, "loaded ", 7) == 0) {
      const long nv = std::strtol(p + 7, nullptr, 10);
      if (searches == 0) L.loaded = nv;
      else if (nv > 0) ++open, uncertain = true;
      ++searches;
      continue;
    }
    // The lines on stderr (a sub-MIP's summary, RINS's fixings before its sub-MIP): read for the window only, so
    // that a closure is still followed by its own next line (an LP incumbent).
    if (std::strstr(p, "integers fixed, the optimum (")) {
      ++L.count[kInfo];
      if (open > 0 && std::strstr(p, ") is inside (") && --open == 0) uncertain = false;
      continue;
    }
    if (std::strncmp(p, "RINS ", 5) == 0) {
      ++L.count[kInfo];
      continue;
    }
    if (std::strstr(p, "the point violates the problem") || std::strncmp(p, "  row ", 6) == 0) {
      L.violates = true;
      continue;
    }
    const double closed_lp = pending_lp;
    pending_lp = std::nan("");
    if (root_fault != -2 && !uncertain && std::strncmp(p, "node ", 5) == 0) {
      char* e = nullptr;
      std::strtoll(p + 5, &e, 10);
      if (e != p + 5) {  // a line about a node (not a cut's origin "node ..."): the tree went on after the root
        --L.faults[kClosed], ++L.root_redo;
        if (root_fault >= 0) L.fault_lines.erase(L.fault_lines.begin() + root_fault);
        root_fault = -2;
      }
    }
    if (std::strncmp(p, "incumbent ", 10) == 0) {
      open = 0, uncertain = false;  // printed by the main search only
      char* e = nullptr;
      inc = std::strtod(p + 10, &e) - offset;
      if (std::isfinite(closed_lp) && std::strncmp(e, " (LP)", 5) == 0 && !beyond_gap(inc)) {
        --L.faults[kClosed], ++L.integral_lp;
        if (pending_listed) L.fault_lines.pop_back();
        root_fault = -2;  // (the pending closure is the last line: if it was the root's, it is this one)
      }
    }
    LineKind k = kUnknown;
    bool fault = true;
    // A line that holds only below the cutoff: judged by ref (the cutoff or the incumbent) in the main search.
    auto gated = [&](double ref) {
      if (uncertain) {
        ++L.sub_gated;
        return false;
      }
      if (beyond_gap(ref)) return true;
      ++L.within_gap;
      return false;
    };
    if (std::strstr(p, "cut violated by the debug solution") || std::strstr(p, "root cut row") ||
        std::strstr(p, "dropped root cut")) {
      k = std::strstr(p, "root cut") ? kRootCut : std::strncmp(p, "node ", 5) == 0 ? kCutNode : kCutLoop;
      fault = gated(inc);
      if (!fault && !uncertain) ++L.cut_within_gap;
    } else if (std::strncmp(p, "conflict (", 10) == 0) {
      k = kConflict;
      const double cutoff = after(p, "(cutoff ");
      if (finite_value(cutoff)) fault = gated(cutoff);
    } else if (std::strstr(p, "excludes the optimum globally")) {
      k = kExcludeGlobal;
      // The incumbent the fixing was made under (the line prints it: a new incumbent's own line comes after the
      // root reduced-cost fixing it triggers, T-0213); "inf" when there is none.
      fault = std::strstr(p, "]) inc ") ? gated(after(p, "]) inc ")) : gated(inc);
    } else if (std::strstr(p, "excludes the optimum (col")) {
      k = kExcludeNode;
      fault = gated(inc);
    } else if (std::strstr(p, "orbitope pass failed")) {
      k = kOrbitope;
      fault = gated(inc);
    } else if (std::strstr(p, " rcfix col ")) {
      k = kRcFix;
      const double cutoff = after(p, " cutoff ");
      fault = gated(finite_value(cutoff) ? cutoff - offset : inc);
    } else if (std::strstr(p, "child bound ")) {
      k = kChildBound;
      const double b = after(p, "child bound "), o = after(p, "> optimum ");
      // What safe_objective trusts the LP objective by (T-0773), where the gap at the bound is wider: there it cannot
      // cost the answer more than the gap. A narrower gap (--gap 0, or an offset that cancels most of the bound) has
      // the strict slack.
      const double trust = 1e-6 * std::max(1.0, std::abs(b));
      const double wide = gap(b) > trust ? trust - 1e-6 : 0.0;
      const double over = b - o, strict = slack0 + 1e-9 * std::max(std::abs(b), std::abs(o));
      fault = !(over <= strict + wide);
      if (!fault && !(over <= strict)) ++L.trusted_bounds;
    } else if (std::strstr(p, " branches on ")) {
      k = kBranches;
      if (std::strstr(p, ", orbit 1")) {
        fault = false, ++L.symmetric;  // the children's orbital fixings: a symmetric copy of the point stays
      } else {
        fault = gated(inc);
      }
    } else if (std::strstr(p, "the optimum is in no child")) {
      k = kNoChild;
      if (!no_child_inside(p)) {
        fault = false, ++L.imprecise;
      } else {
        fault = gated(inc);
      }
    } else if (std::strstr(p, "cuts off the optimum")) {
      k = kLpRow;
    } else if (std::strstr(p, "containing the optimum closed")) {
      k = kClosed;
      const double lp = after(p, "LP obj "), ci = after(p, " inc "), cutoff = after(p, " cutoff ");
      const double ref = finite_value(ci) ? ci : cutoff;
      if (finite_value(lp) && lp - zint > slack(lp)) ++L.lp_above;
      if (std::strstr(p, "(the root is solved again)")) {
        // The root's return for another pass (T-0213): not a closure, whatever follows (an LP incumbent that ends
        // the tree, a sub-MIP's lines). The second pass prints its own line if it closes the root.
        ++L.count[k], ++L.root_redo;
        continue;
      }
      // Without an incumbent or a cutoff: closed as infeasible (in the main search; a sub-MIP closes nodes under
      // its own objective's cutoff, on its integral points and on its limits, and says none of it).
      fault = finite_value(ref) || uncertain ? gated(ref) : true;
      if (fault && !uncertain && finite_value(lp)) {
        pending_lp = lp;
        pending_listed = L.fault_lines.size() < 6;
      }
      if (fault && !uncertain && std::strncmp(p, "node 0 depth", 12) == 0) {
        root_fault = L.fault_lines.size() < 6 ? static_cast<int>(L.fault_lines.size()) : -1;
      }
    } else if (std::strstr(p, "gap closed") || std::strncmp(p, "incumbent ", 10) == 0 || std::strstr(p, "canonicalized") ||
               std::strstr(p, "the debug point is") || std::strstr(p, "RINS ")) {
      k = kInfo;
      fault = false;
    } else {
      fault = false;  // a line this oracle does not know: counted
    }
    ++L.count[k];
    if (fault) {
      ++L.faults[k];
      if (L.fault_lines.size() < 6) L.fault_lines.push_back(std::string(p) + (uncertain ? " [after a sub-MIP load]" : ""));
    }
  }
  return L;
}

// MILP_FUZZ_DEFAULT_MODE=1: the solves run in the default (opportunistic) mode, as before the fix below.
bool search_default_mode() {
  static const bool on = [] { const char* v = std::getenv("MILP_FUZZ_DEFAULT_MODE"); return v && std::atoi(v) != 0; }();
  return on;
}

// Deterministic mode, as the scaled presolve fuzz (tests/test_presolve.cpp, scaled_params, T-0128). In the default
// mode, even on one thread and without a time limit, the helper thread's points (feasibility jump, local MIP, the
// conflict search) reach the search whenever the helper finds them, so a case's verdict depends on the machine's
// load. Example: conflict, seed 1110002, MILP_LMIP=0, the first 11343 cases. Two runs on one machine failed 2830
// and 2835 cases; a node and the Mac shared 2812 failures, with 23 and 15 their own. #11342 was wrong on the node
// and passed on the Mac. One binary's verdicts must not vary like that, or a change cannot be compared with main
// case by case (tools/fuzz_compare.py). The helper's budgets before the root's first sync are cut in
// run_search_fuzz.
//
// A family's arm: its gap, and what its answers are judged by.
struct Arm {
  double gap = 1e-4;        // the solves' relative gap
  double allowance = 0.0;   // what an answer may be worse by beside the gap
  bool by_answer = false;   // the fault lines are counted and no failure
  bool moved = true;        // the models go through scale()
};

SolverParams search_params(const Arm& arm = {}) {
  SolverParams p;
  p.mip_rel_gap = arm.gap;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = false;
  p.node_limit = 20000;
  p.time_limit = milp_test::fuzz_time_limit();
  p.deterministic = !search_default_mode();
  return p;
}

struct Outcome {
  SolveResult res;
  Lines lines;
};

double internal_objective(const Model& m, const std::vector<double>& x) {
  double z = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) z += m.obj[static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
  return z;
}

int shifted_cases = 0;  // solves whose columns MILP_OBJ_SHIFT moved (solve_with_point)
int scaled_unit_cases = 0;  // and whose columns MILP_COL_UNIT scaled

// Solves m with x as the debug point (see the file's comment). what: the solve's name in the case's lines.
Outcome solve_with_point(const Model& m, std::vector<double> x, double zint, double mag, const char* what,
                         const Arm& arm = {}) {
  Outcome o;
  // The point and the printed values are the searched problem's, whose columns MILP_OBJ_SHIFT moves and MILP_COL_UNIT
  // then scales (the objective of a point is the same before and after the scaling).
  double offset = m.obj_offset;
  const bool may_shift = objective_shift_enabled(), may_scale = column_units_enabled();
  if (MipProblem p; (may_shift || may_scale) && MipProblem::from_model(m, &p)) {
    if (const ObjectiveShift shift = may_shift ? shift_objective(p, Logger(0)) : ObjectiveShift{}; shift.active()) {
      shift.to_shifted(x);
      offset = p.offset;
      zint = internal_objective(m, x);
      ++shifted_cases;
    }
    const int mode = column_units_mode();
    if (const ColumnUnits units = may_scale ? scale_tiny_columns(p, {}, Logger(0), mode) : ColumnUnits{};
        units.active()) {
      units.to_scaled(x, p);
      ++scaled_unit_cases;
    }
  }
  const std::string file = temp_point_file();
  const bool written = write_point(file, x);
  const SolverParams prm = search_params(arm);
  std::string out;
  {
    milp_test::ScopedEnv env("MILP_DEBUG_SOL", written ? file.c_str() : nullptr);
    CaptureOutput cap;
    o.res = milp_test::fuzz_solve(m, prm, what);
    out = cap.text();
  }
  std::remove(file.c_str());
  o.lines = read_lines(out, zint, offset, mag, prm);
  return o;
}

struct Tally {
  int cases = 0, optimal = 0, skipped = 0, not_planted = 0, not_loaded = 0, failed = 0, wrong = 0, line_failed = 0;
  int numeric = 0;  // of the skipped
  int tolerance = 0, generator = 0, guarded = 0;
  int infeasible_plant = 0;  // an answer worse than a planted point that the scaled model does not have (T-0489)
  int tolerance_only = 0;  // an answer worse than the planted point, no worse than the exact optimum (T-0650)
  long sub_gated = 0, within_gap = 0, imprecise = 0, lp_above = 0, integral_lp = 0, root_redo = 0, symmetric = 0, cut_within_gap = 0;
  long trusted_bounds = 0;
  int lines_only = 0;  // right answers with fault lines in an arm judged by the answer
  int kind_cases[kKinds] = {}, kind_failed[kKinds] = {};
  int lines[kLineKinds] = {}, line_faults[kLineKinds] = {};
};

std::string kind_list(unsigned kinds) {
  std::string s;
  for (int k = 0; k < kKinds; ++k) {
    if (kinds & (1u << k)) s += std::string(s.empty() ? "" : ", ") + kKindNames[k];
  }
  return s.empty() ? "none" : s;
}

const char* answer(const SolveResult& r, char* buf, size_t n) {
  if (r.status == Status::Optimal) std::snprintf(buf, n, "optimal %.12g", r.objective);
  else std::snprintf(buf, n, "%s", to_string(r.status));
  return buf;
}

bool limit_status(Status s) { return s != Status::Optimal && s != Status::Infeasible && s != Status::Unbounded && s != Status::InfeasibleOrUnbounded; }

// The miss of x in m's bounds, integrality and rows that is the largest beside what rounding excuses there (the file's
// comment): by how much (0: nothing), where, and whether it is beyond rounding. Each row's residual is summed
// with the products split by fma and Neumaier's compensation, so it is exact to about an ulp: at 1e9 a plain sum's
// rounding alone is near the 1e-6 it is compared with. (The models are linear.)
struct Miss {
  double by = 0.0, part = 0.0;  // part: by / the rounding allowed
  std::string where = "nothing";
  bool beyond() const { return part > 1.0; }
};

Miss point_miss(const Model& m, const std::vector<double>& x) {
  Miss r;
  auto note = [&r](double by, double mag, const char* what, Index k) {
    const double part = by / std::min(1e-6, 1e-9 + 1e-13 * mag);
    if (part > r.part) r.by = by, r.part = part, r.where = what + std::to_string(k);
  };
  const size_t rows = static_cast<size_t>(m.num_rows());
  // Per row: its terms, then one side at a time is taken off a copy of the sum.
  struct Sum {
    double s = 0.0, c = 0.0;
    void add(double v) {
      const double t = s + v;
      c += std::abs(s) >= std::abs(v) ? (s - t) + v : (v - t) + s;
      s = t;
    }
  };
  std::vector<Sum> act(rows);
  std::vector<double> mag(rows, 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    const size_t jj = static_cast<size_t>(j);
    note(m.col_lb[jj] - x[jj], std::abs(m.col_lb[jj]), "column ", j);
    note(x[jj] - m.col_ub[jj], std::abs(m.col_ub[jj]), "column ", j);
    if (is_integral_type(m.col_type[jj])) note(std::abs(x[jj] - std::round(x[jj])), 0.0, "integer column ", j);
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      const double a = m.A.value[p], pr = a * x[jj];
      Sum& s = act[static_cast<size_t>(m.A.index[p])];
      mag[static_cast<size_t>(m.A.index[p])] += std::abs(pr);
      s.add(pr);
      s.add(std::fma(a, x[jj], -pr));
    }
  }
  for (size_t i = 0; i < rows; ++i) {
    for (const bool lower : {true, false}) {
      const double side = lower ? m.row_lb[i] : m.row_ub[i];
      if (!is_finite(side)) continue;
      Sum s = act[i];
      s.add(-side);
      const double over = s.s + s.c;
      note(lower ? -over : over, mag[i] + std::abs(side), "row ", static_cast<Index>(i));
    }
  }
  return r;
}

// The exact optimum an answer worse than the planted point was judged against (see the file's comment).
struct Reference {
  bool asked = false;  // the verdict took it
  ExactOptimum exact;
  double allowed = 0.0;  // what the answer may be worse by
  // The answer's verdict: 5 tolerance-only (no worse than the exact optimum), 1 wrong.
  int verdict(double objective) const {
    return exact.why.empty() && is_finite(exact.low) && objective - exact.low <= allowed ? 5 : 1;
  }
  std::string text(double objective) const {
    if (!exact.why.empty()) return "not decided: " + exact.why;
    if (!is_finite(exact.low)) return "not decided: no point of the scaled model without a tolerance";
    char low[64], high[64] = "none";
    std::snprintf(low, sizeof low, "%.12g", exact.low);
    if (is_finite(exact.high)) std::snprintf(high, sizeof high, "%.12g", exact.high);
    const std::string by = exact.rounded.empty() ? "" : ", its " + exact.rounded + " missed by the rounding of the data";
    if (verdict(objective) == 5) return std::string("the exact optimum is ") + low + by;
    if (objective - exact.high > allowed) return std::string("the exact optimum is ") + high;
    return std::string("not decided: the exact optimum is ") + low + by + ", and " + high + " without";
  }
};

// The verdict on one answer (see the file's comment): 0 right, 1 wrong, 2 tolerance-level, 3 the generator's error (an
// exact better point), 4 the generator's point is not feasible in m (the answer is not judged), 5 tolerance-only (no
// worse than the exact optimum of m: only a tolerance admits the better planted point), -1 skipped.
int judge_answer(const Model& m, const std::vector<double>& xp, double z, double mag, const SolveResult& r,
                 Reference* reference = nullptr, const Arm& arm = {}) {
  if (limit_status(r.status)) return -1;
  const SolverParams prm = search_params(arm);
  if (r.status != Status::Optimal) {
    return m.violation(xp).max() <= 1e-6 ? 1 : 2;
  }
  const double worse = r.objective - z;
  const double allowed = std::max(prm.mip_rel_gap * std::max(std::abs(r.objective), 1e-10), prm.mip_abs_gap) +
                         1e-13 * mag + 1e-9 + 1e-9 * std::abs(z) + arm.allowance;
  if (worse > allowed) {
    if (point_miss(m, xp).beyond()) return 4;
    const Reference ref{true, exact_optimum(m), allowed};
    if (reference) *reference = ref;
    return ref.verdict(r.objective);
  }
  if (-worse > 2e-6 * std::max(1.0, std::abs(z)) + 1e-13 * mag) {
    return r.has_solution && exact_point(m, r.x) ? 3 : 2;
  }
  return 0;
}

void dump_case(const Scaled& s, const char* name, int it) {
  const char* dir = std::getenv("MILP_FUZZ_DUMP");
  if (!dir) return;
  const std::string base = std::string(dir) + "/search_" + name + "_case" + std::to_string(it);
  write_mps(s.m, base + ".mps");
  write_mps(s.ref, base + "_ref.mps");
  write_point(base + ".sol", s.x);
  write_point(base + "_ref.sol", s.xref);
}

// One case: solve, judge, tally.
void run_case(const Scaled& s, const char* name, unsigned seed, int it, bool only, Tally& t, const Arm& arm) {
  const milp_test::FuzzCase limits(std::string("search ") + name, std::to_string(seed), it);
  // Flushed, so a unit stopped by its limit ends on the running case (T-0193).
  std::printf("  search %s case %d start\n", name, it);
  std::fflush(stdout);
  const double zint = internal_objective(s.m, s.x);
  const double mag = objective_magnitude(s.m, s.x);
  const Outcome o = solve_with_point(s.m, s.x, zint, mag, "the search", arm);
  milp_test::FuzzCase::note(o.res, "the search");
  if (only) std::fprintf(stderr, "%s", o.lines.all.c_str());
  Reference reference;
  int verdict = judge_answer(s.m, s.x, s.obj, mag, o.res, &reference, arm);
  // The unscaled model and its point, solved when needed. An exact better point of the scaled model is the
  // generator's error only if the unscaled model has one too: at a shift's magnitude, 1e-13 of a row's terms can be
  // more than the 1e-9 the planting allowed (a row off by 2e-9 is exact at 1e8).
  Outcome u;
  bool u_solved = false;
  auto unscaled = [&]() -> const Outcome& {
    if (!u_solved) {
      u = solve_with_point(s.ref, s.xref, internal_objective(s.ref, s.xref), objective_magnitude(s.ref, s.xref),
                           "unscaled", arm);
      u_solved = true;
      milp_test::FuzzCase::note(u.res, "unscaled");
    }
    return u;
  };
  if (verdict == 3 && judge_answer(s.ref, s.xref, s.obj, objective_magnitude(s.ref, s.xref), unscaled().res, nullptr,
                                   arm) != 3) {
    verdict = 2;
  }
  if (verdict < 0) {  // named, for tools/fuzz_compare.py: a case that an arm got right and the other skipped (T-0464)
    ++t.skipped;
    t.numeric += o.res.status == Status::NumericalError;
    std::printf("  search %s case %d skipped: the search %s; planted optimal %.12g\n", name, it, to_string(o.res.status),
                s.obj);
    return;
  }
  ++t.cases;
  t.optimal += o.res.status == Status::Optimal;
  const bool loaded = o.lines.loaded > 0 && !o.lines.violates;
  t.not_loaded += !loaded;
  int line_faults = 0;
  if (loaded) {
    for (int k = 0; k < kLineKinds; ++k) {
      t.lines[k] += o.lines.count[k];
      t.line_faults[k] += o.lines.faults[k];
      line_faults += o.lines.faults[k];
    }
    t.sub_gated += o.lines.sub_gated, t.within_gap += o.lines.within_gap;
    t.imprecise += o.lines.imprecise, t.lp_above += o.lines.lp_above, t.integral_lp += o.lines.integral_lp;
    t.root_redo += o.lines.root_redo, t.symmetric += o.lines.symmetric, t.cut_within_gap += o.lines.cut_within_gap;
    t.trusted_bounds += o.lines.trusted_bounds;
  }
  t.tolerance += verdict == 2;
  // (Verdicts 4 and 5: a point that misses the model by less than 1e-6 was loaded, but the model does not have it.)
  const bool by_lines = verdict != 4 && verdict != 5 && line_faults > 0;
  const bool failed = verdict == 1 || verdict == 3 || (by_lines && !arm.by_answer);
  t.lines_only += by_lines && !failed;
  for (int k = 0; k < kKinds; ++k) {
    if (!(s.kinds & (1u << k))) continue;
    ++t.kind_cases[k];
    t.kind_failed[k] += failed;
  }
  const char* dump_only = std::getenv("MILP_FUZZ_DUMP_CASE");
  if (failed || verdict == 5 || (dump_only && std::atoi(dump_only) == it)) dump_case(s, name, it);
  if (verdict == 5) {  // named, for tools/fuzz_compare.py (T-0650); its fault lines follow, also on stdout
    ++t.tolerance_only;
    const Miss miss = point_miss(s.m, s.x);
    char a[64], ua[64];
    std::printf("  search %s case %d tolerance-only: %s against the planted %.12g, whose point misses %s of the scaled "
                "model by %.3g; %s; unscaled: %s; %d fault lines, not a failure\n",
                name, it, answer(o.res, a, sizeof a), s.obj, miss.where.c_str(), miss.by,
                reference.text(o.res.objective).c_str(), answer(unscaled().res, ua, sizeof ua), line_faults);
    if (loaded) {
      for (const std::string& l : o.lines.fault_lines) std::printf("    %s\n", l.c_str());
    }
  }
  if (verdict == 4) {  // named, for tools/fuzz_compare.py (T-0489); on stdout, as the skipped cases are
    ++t.infeasible_plant;
    const Miss miss = point_miss(s.m, s.x);
    char a[64], ua[64];
    std::printf("  search %s case %d generator: %s against the planted %.12g, whose point misses %s of the scaled model "
                "by %.3g; unscaled: %s; %d fault lines not judged\n",
                name, it, answer(o.res, a, sizeof a), s.obj, miss.where.c_str(), miss.by,
                answer(unscaled().res, ua, sizeof ua), line_faults);
  }
  if (!failed) return;
  ++t.failed;
  t.wrong += verdict == 1;
  const std::string exact = reference.asked ? "; " + reference.text(o.res.objective) : "";
  t.generator += verdict == 3;
  t.line_failed += line_faults > 0;
  CHECK(!failed);
  char a[64];
  unscaled();
  char ua[64];
  int u_faults = 0;
  for (int k = 0; k < kLineKinds; ++k) u_faults += u.lines.faults[k];
  std::fprintf(stderr, "  search %s case %d [%s]: %s against the planted %.12g%s%s; %d fault lines%s; unscaled: %s, %d fault lines\n",
               name, it, kind_list(s.kinds).c_str(), answer(o.res, a, sizeof a), s.obj,
               verdict == 1 ? " (wrong)" : verdict == 3 ? " (an exact better point: the generator is wrong)" : "",
               exact.c_str(), line_faults, loaded ? "" : " (point not loaded)", answer(u.res, ua, sizeof ua), u_faults);
  for (const std::string& l : o.lines.fault_lines) std::fprintf(stderr, "    %s\n", l.c_str());
}

int fuzz_iterations(int def) {
  const char* env = std::getenv("MILP_FUZZ_ITERS");
  return env ? std::atoi(env) : def;
}

unsigned fuzz_seed_or(unsigned def) {
  const char* env = std::getenv("MILP_FUZZ_SEED");
  return env ? static_cast<unsigned>(std::atoi(env)) : def;
}

// The symmetry of the cases (the scaled models, as the search's root detection sees them without presolve): cases
// with generators, with more than one component (columns moved together by a generator), with a packing orbitope,
// with an orbitope that has binary rows other than packing rows (the detection of MILP_ORBITOPE_FULL), with an
// involution that MILP_LEXRED would take (search/lexred.hpp: a component of its own, not an orbitope's).
struct SymmetryTally {
  int gens = 0, components = 0, orbitope = 0, full = 0, lexred = 0;
};

void count_symmetry(const Model& m, SymmetryTally& st) {
  MipProblem p;
  MipProblem::from_model(m, &p);
  const Symmetry sym = detect_symmetry(p);
  if (sym.empty()) return;
  ++st.gens;
  std::vector<Index> uf(static_cast<size_t>(p.num_cols()));
  for (size_t j = 0; j < uf.size(); ++j) uf[j] = static_cast<Index>(j);
  const auto root = [&](Index j) {
    while (uf[static_cast<size_t>(j)] != j) {
      const size_t jj = static_cast<size_t>(j);
      uf[jj] = uf[static_cast<size_t>(uf[jj])];
      j = uf[jj];
    }
    return j;
  };
  std::vector<char> moved(uf.size(), 0);
  for (const auto& g : sym.gens) {
    for (const auto& e : g) {  // a generator's support is in one component
      moved[static_cast<size_t>(e.first)] = 1;
      uf[static_cast<size_t>(root(e.first))] = root(g[0].first);
    }
  }
  int comps = 0;
  for (size_t j = 0; j < uf.size(); ++j) comps += moved[j] && root(static_cast<Index>(j)) == static_cast<Index>(j);
  st.components += comps > 1;
  std::vector<char> used(sym.gens.size(), 0);
  st.orbitope += !detect_packing_orbitopes(p, sym, &used).empty();
  st.lexred += !detect_lex_involutions(p, sym, &used).empty();
  const std::vector<Orbitope> full = detect_packing_orbitopes(p, sym, nullptr, true);
  st.full += std::any_of(full.begin(), full.end(), [](const Orbitope& o) { return o.extra > 0; });
}

template <class Gen>
void run_search_fuzz(const char* name, unsigned seed, int def_iters, Gen gen, const Arm& arm = {}) {
  const int iters = fuzz_iterations(def_iters);
  if (iters <= 0) {
    std::printf("  search %s: in the long fuzz only (MILP_FUZZ_ITERS=<n>)\n", name);
    return;
  }
  // Deterministic mode: the helper's work before the search's first sync at the root, which every solve waits for, is
  // cut as in the scaled presolve fuzz (ScaledHelperBudget): its first release MILP_FJ_FIRST_RELEASE 1e5 (1e6 by
  // default) and the conflict search's first pass MILP_CDS_FIRST 1e6 (1e9). A value set in the environment is kept.
  milp_test::ScopedEnv budget;
  std::string settings;
  if (!search_default_mode()) {
    if (!std::getenv("MILP_FJ_FIRST_RELEASE")) budget.set("MILP_FJ_FIRST_RELEASE", "1e5");
    if (!std::getenv("MILP_CDS_FIRST")) budget.set("MILP_CDS_FIRST", "1e6");
    settings = std::string(", helper first release ") + std::getenv("MILP_FJ_FIRST_RELEASE") +
               ", conflict search first pass " + std::getenv("MILP_CDS_FIRST");
  }
  // The arm (the identity line tells a log's two arms apart; tools/fuzz_compare.py).
  if (const char* l = std::getenv("MILP_LMIP")) settings += std::string(", MILP_LMIP=") + l;
  settings += milp_test::fuzz_time_limit_setting();
  const unsigned s0 = fuzz_seed_or(seed);
  std::printf("  search %s: seed %u, %d cases, %s mode%s\n", name, s0, iters,
              search_default_mode() ? "default" : "deterministic", settings.c_str());
  const FixedLpSafeCounts fls0 = fixed_lp_safe_counts();
  Draw d(s0);
  const char* only_env = std::getenv("MILP_FUZZ_ONLY");
  const int only = only_env ? std::atoi(only_env) : -1;
  Tally t;
  SymmetryTally sym;
  // Cases whose solves made orbital fixings (MILP_ORB_FIX, T-0273): the searches' counters before and after the
  // case (its scaled model, and the unscaled one when the case failed).
  struct {
    int any = 0, root = 0, closure = 0, node = 0, probe = 0, pruned = 0;
  } ofix;
  const int shifted_before = shifted_cases, scaled_unit_before = scaled_unit_cases;
  const SbAbsCounts sb0 = sb_abs_counts();
  const RowHullCounts rh0 = row_hull_counts();
  int hull_cases = 0;
  for (int it = 0; it < iters; ++it) {
    Spec spec = gen(d);
    const Planted pl = plant(spec);
    if (pl.skip) {
      if (only < 0 || only == it) ++t.not_planted;
      continue;
    }
    Scaled s;
    s.xref = pl.x;
    s.obj = pl.obj;
    const size_t before = spec.cols.size();
    add_guard(spec, d, s.xref);
    s.ref = spec.model();
    s.col_lead = spec.col_lead;
    s.row_lead = spec.row_lead;
    if (arm.moved) scale(s, d);
    else s.m = s.ref, s.x = s.xref;
    if (only >= 0 && it != only) continue;
    t.guarded += spec.cols.size() > before;
    count_symmetry(s.m, sym);
    const OrbitalFixingCounts o0 = orbital_fixing_counts();
    const long long hull_cuts = row_hull_counts().cuts;
    run_case(s, name, s0, it, only >= 0, t, arm);
    const OrbitalFixingCounts o1 = orbital_fixing_counts();
    hull_cases += row_hull_counts().cuts > hull_cuts;
    ofix.root += o1.root > o0.root;
    ofix.closure += o1.closure > o0.closure;
    ofix.node += o1.node > o0.node;
    ofix.probe += o1.probe > o0.probe;
    ofix.pruned += o1.pruned > o0.pruned;
    ofix.any += o1.root + o1.node + o1.probe > o0.root + o0.node + o0.probe;
  }
  std::printf("  search %s: %d cases (%d optimal), %d failed (%d wrong answers, %d with fault lines, %d generator "
              "errors); %d tolerance-level; %d tolerance-only; %d skipped (limits), %d not planted, %d guarded, %d with "
              "the point not loaded\n",
              name, t.cases, t.optimal, t.failed, t.wrong, t.line_failed, t.generator, t.tolerance, t.tolerance_only,
              t.skipped, t.not_planted, t.guarded, t.not_loaded);
  std::printf("  search %s skipped: %d cases (%d NUMERIC, %d at a limit)%s\n", name, t.skipped, t.numeric,
              t.skipped - t.numeric, milp_test::fuzz_endings().c_str());
  const FixedLpSafeCounts fls1 = fixed_lp_safe_counts();
  std::printf("  search %s fixed leaves by their safe bound (MILP_FIXED_LP_SAFE=%d): %lld judged, %lld closed by a later "
              "LP than the first, %lld given up\n",
              name, fixed_lp_safe_level(), fls1.leaves - fls0.leaves, fls1.second - fls0.second,
              fls1.refused - fls0.refused);
  if (fixed_lp_safe_level() >= 2) {
    std::printf("  search %s repaired points by their LP's safe bound (MILP_FIXED_LP_SAFE=2): %lld judged, %lld not closed "
                "on\n",
                name, fls1.repaired - fls0.repaired, fls1.repaired_open - fls0.repaired_open);
  }
  std::printf("  search %s generator: %d cases not judged (an answer worse than a planted point that misses the scaled "
              "model by more than rounding)\n",
              name, t.infeasible_plant);
  std::printf("  search %s symmetry: %d cases with generators, %d with more than one component, %d with a packing "
              "orbitope, %d with an orbitope of other binary rows (MILP_ORBITOPE_FULL), %d with an involution for the "
              "lexicographic reduction\n",
              name, sym.gens, sym.components, sym.orbitope, sym.full, sym.lexred);
  if (objective_shift_enabled()) {
    std::printf("  search %s objective shift (MILP_OBJ_SHIFT): %d solves with columns shifted\n", name,
                shifted_cases - shifted_before);
  }
  if (column_units_enabled()) {
    std::printf("  search %s tiny columns (MILP_COL_UNIT): %d solves with columns scaled\n", name,
                scaled_unit_cases - scaled_unit_before);
  }
  std::printf("  search %s orbital fixing (MILP_ORB_FIX): %d cases with fixings: %d at the root (%d closing the global "
              "bounds), %d at nodes, %d in probes; %d with nodes pruned by an orbit with a 0 and a 1\n",
              name, ofix.any, ofix.root, ofix.closure, ofix.node, ofix.probe, ofix.pruned);
  if (row_hull_mode() > 0) {
    const RowHullCounts rh1 = row_hull_counts();
    std::printf("  search %s hull cuts (MILP_ROW_HULL): %d cases with cuts, %lld row sides, %lld cuts, %lld in the final LPs\n",
                name, hull_cases, rh1.accepted() - rh0.accepted(), rh1.cuts - rh0.cuts, rh1.final_cuts - rh0.final_cuts);
  }
  const SbAbsCounts sb1 = sb_abs_counts();
  std::printf("  search %s strong-branching child bounds (MILP_SB_ABS_BOUND=%d): %lld children, %lld with a bound that "
              "is not parent plus gain, %lld by more than 1e-9 relative (%lld with parent plus gain above it); %lld "
              "roots closed by one of the two only\n",
              name, sb_abs_bound_enabled() ? 1 : 0, sb1.children - sb0.children, sb1.moved - sb0.moved,
              sb1.differ - sb0.differ, sb1.above - sb0.above, sb1.root - sb0.root);
  std::printf("  search %s lines not judged: %ld below a sub-MIP's cutoff, %ld with the incumbent within the gap, %ld "
              "outside the node by more than 1e-6 (no child), %ld closures by the node's integral LP point, %ld "
              "root closures that were a second root pass, %ld branchings with orbital fixing; %ld cuts violated "
              "with the incumbent within the gap (counted in that above); %ld "
              "closures had an LP value above the optimum's; %ld child bounds above the optimum inside the LP's own "
              "1e-6 relative\n",
              name, t.sub_gated, t.within_gap, t.imprecise, t.integral_lp, t.root_redo, t.symmetric, t.cut_within_gap,
              t.lp_above, t.trusted_bounds);
  if (arm.by_answer) {
    std::printf("  search %s judged by the answer (gap %g, allowance %g): %d right answers with fault lines\n", name,
                arm.gap, arm.allowance, t.lines_only);
  }
  std::printf("  search %s cases (failed):", name);
  for (int k = 0; k < kKinds; ++k) std::printf("%s %s %d (%d)", k ? "," : "", kKindNames[k], t.kind_cases[k], t.kind_failed[k]);
  std::printf("\n  search %s lines (faults):", name);
  bool first = true;
  for (int k = 0; k < kLineKinds; ++k) {
    if (t.lines[k] == 0) continue;
    std::printf("%s %s %d (%d)", first ? "" : ",", kLineNames[k], t.lines[k], t.line_faults[k]);
    first = false;
  }
  std::printf("%s\n", first ? " none" : "");
  if (only < 0) CHECK(t.cases > iters / 2);
}

// The oracle on captured output (T-0213; the lines as the solver prints them, offset 0).
Lines oracle(const std::string& out, double zint, double offset = 0.0, const Arm& arm = {}) {
  return read_lines(out, zint, offset, std::abs(zint), search_params(arm));
}

}  // namespace

// implied 2062001 #1450: accept_incumbent's root reduced-cost fixing prints its line before the new incumbent's,
// so it is judged by the incumbent the line prints (within the gap), not by the one before (beyond it).
TEST(search_fuzz_oracle_global_fixing_judged_by_its_incumbent) {
  const double zint = -3827.198937;
  const std::string head = "DEBUG-SOL: loaded 20 values\nDEBUG-SOL: incumbent -3813.34 (rounding) at 0.01s differs "
                           "from the optimum in 3 integer columns (1 by more than 1)\n";
  const std::string tail = "DEBUG-SOL: incumbent -3827.198928 (fractional diving) at 0.02s differs from the optimum "
                           "in 0 integer columns (0 by more than 1)\n";
  const Lines ok = oracle(head + "DEBUG-SOL: root reduced-cost fixing excludes the optimum globally (col 4 = 1, [0, 0]) "
                                 "inc -3827.198928\n" + tail, zint);
  CHECK_EQ(ok.count[kExcludeGlobal], 1);
  CHECK_EQ(ok.faults[kExcludeGlobal], 0);
  CHECK_EQ(ok.within_gap, 1);
  // A real exclusion: the incumbent the fixing was made under is beyond the gap (a later better one does not help).
  const Lines bad = oracle(head + "DEBUG-SOL: root reduced-cost fixing excludes the optimum globally (col 4 = 1, [0, 0]) "
                                  "inc -3813.34\n" + tail, zint);
  CHECK_EQ(bad.faults[kExcludeGlobal], 1);
  CHECK_EQ(bad.fault_lines.size(), size_t{1});
  // Without an incumbent ("inf"): a fault.
  const Lines none = oracle("DEBUG-SOL: loaded 20 values\nDEBUG-SOL: global conflict propagation excludes the optimum "
                            "globally (col 4 = 1, [0, 0]) inc inf\n" + tail, zint);
  CHECK_EQ(none.faults[kExcludeGlobal], 1);
  // The old line without the incumbent: judged by the last incumbent line, as before.
  const Lines old = oracle(head + "DEBUG-SOL: root reduced-cost fixing excludes the optimum globally (col 4 = 1, [0, 0])\n" +
                           tail, zint);
  CHECK_EQ(old.faults[kExcludeGlobal], 1);
}

// The verdict on a worse answer: wrong only when the planted point is one of the model's to rounding (T-0489, T-0517).
TEST(search_fuzz_judge_planted_point_not_in_the_model) {
  // min x0 over x0 + x1 + x2 - x3 >= 1, x1 and x2 integer.
  ModelBuilder b;
  const double big = 1e18;
  const Index x0 = b.add_col("x0", 1.0, -big, big);
  const Index x1 = b.add_col("x1", 0.0, 0.0, 10.0, VarType::Integer);
  const Index x2 = b.add_col("x2", 0.0, 0.0, 10.0, VarType::Integer);
  const Index x3 = b.add_col("x3", 0.0, -big, big);
  const Index r0 = b.add_row("r0", 1.0, kInf);
  b.add_coef(r0, x0, 1.0);
  b.add_coef(r0, x1, 1.0);
  b.add_coef(r0, x2, 1.0);
  b.add_coef(r0, x3, -1.0);
  const Model m = b.build();
  SolveResult worse;
  worse.status = Status::Optimal;
  worse.objective = 5.0;
  const auto verdict = [&](const std::vector<double>& x) { return judge_answer(m, x, 1.0, 1.0, worse); };
  CHECK(verdict({1.0, 0.0, 0.0, 0.0}) == 1);           // feasible
  CHECK(verdict({1.0 - 1e-10, 0.0, 0.0, 0.0}) == 1);   // rounding
  CHECK(verdict({1.0 - 5e-7, 0.0, 0.0, 0.0}) == 4);    // within the tolerance, far above rounding (1e-9)
  // At terms of 1e6, rounding is 2e-7 (1e-13 of them); above 1e-6 nothing is excused, whatever the magnitude.
  CHECK(verdict({1e6 + 1.0 - 1e-7, 0.0, 0.0, 1e6}) == 1);
  CHECK(verdict({1e6 + 1.0 - 4e-7, 0.0, 0.0, 1e6}) == 4);
  CHECK(verdict({1e9 + 1.0 - 2e-6, 0.0, 0.0, 1e9}) == 4);
  CHECK(verdict({1.0 - 1.5e-6, 0.0, 0.0, 0.0}) == 4);  // a row missed by more
  CHECK(verdict({1.0, 0.0, 1e-5, 0.0}) == 4);          // integrality
  CHECK(verdict({1.0, 0.0, 11.0, 0.0}) == 4);          // a bound
  // 1e16 + 1 rounds to 1e16, so the plain sum of the row is 0; the exact one is 1, and the point is feasible.
  CHECK(m.violation({1e16, 0.0, 1.0, 1e16}).row == 1.0);
  CHECK(verdict({1e16, 0.0, 1.0, 1e16}) == 1);
  CHECK(verdict({1e16, 0.0, 0.0, 1e16}) == 4);
  CHECK(point_miss(m, {1.0 - 1.5e-6, 0.0, 0.0, 0.0}).where == "row 0");
  CHECK(point_miss(m, {1.0, 0.0, 11.0, 0.0}).where == "column 2");
  CHECK(point_miss(m, {1.0, 0.0, 1e-5, 0.0}).where == "integer column 2");
  // A right answer and one without a verdict stay what they were, whatever the point.
  SolveResult r = worse;
  r.objective = 1.0;
  CHECK(judge_answer(m, {0.0, 0.0, 0.0, 0.0}, 1.0, 1.0, r) == 0);
  r.status = Status::Infeasible;
  CHECK(judge_answer(m, {0.0, 0.0, 0.0, 0.0}, 1.0, 1.0, r) == 2);
  r.status = Status::NodeLimit;
  CHECK(judge_answer(m, {0.0, 0.0, 0.0, 0.0}, 1.0, 1.0, r) == -1);
}

// The exact reference of a worse answer (T-0650): no worse than the exact optimum is tolerance-only (5), worse is wrong
// (1), whatever row the planted point misses; where the data's rounding decides, the answer stays wrong.
TEST(search_fuzz_judge_exact_optimum_is_the_reference) {
  SolveResult r;
  r.status = Status::Optimal;
  Reference ref;
  const auto verdict = [&](const Model& m, const std::vector<double>& x, double z, double answer) {
    r.objective = answer;
    ref = Reference();
    return judge_answer(m, x, z, std::abs(z), r, &ref);
  };
  // min -5 y0 - 2 y1 over 3 y0 + 2 y1 <= side.
  const auto knapsack = [](double side) {
    ModelBuilder b;
    const Index y0 = b.add_col("y0", -5.0, 0.0, 1.0, VarType::Binary);
    const Index y1 = b.add_col("y1", -2.0, 0.0, 1.0, VarType::Binary);
    const Index kn = b.add_row("kn", -kInf, side);
    b.add_coef(kn, y0, 3.0);
    b.add_coef(kn, y1, 2.0);
    return b.build();
  };
  // The planted (1, 1) misses the row by 9e-10, which rounding excuses (1e-9 and more): the exact optimum is -5.
  const Model tol = knapsack(5.0 - 9e-10);
  CHECK(!point_miss(tol, {1.0, 1.0}).beyond());
  CHECK(verdict(tol, {1.0, 1.0}, -7.0, -5.0) == 5);
  CHECK(ref.asked && ref.exact.low == -5.0 && ref.exact.high == -5.0);
  CHECK_EQ(ref.text(-5.0), std::string("the exact optimum is -5"));
  CHECK(verdict(tol, {1.0, 1.0}, -7.0, -5.0 + 4e-4) == 5);  // within the gap
  CHECK(verdict(tol, {1.0, 1.0}, -7.0, -7.0) == 0);         // the planted value is as right as before
  CHECK(!ref.asked);
  // Planted faults. 1: the same planted point, and an answer that lost the exact optimum too.
  CHECK(verdict(tol, {1.0, 1.0}, -7.0, -5.0 + 6e-4) == 1);
  CHECK(verdict(tol, {1.0, 1.0}, -7.0, -2.0) == 1);
  CHECK_EQ(ref.text(-2.0), std::string("the exact optimum is -5"));
  // 2: the planted point holds exactly.
  CHECK(verdict(knapsack(5.0), {1.0, 1.0}, -7.0, -5.0) == 1);
  CHECK(ref.exact.low == -7.0 && ref.exact.high == -7.0);
  // 3: a continuous column, min 4 y - x over 0.25 x - 2 y <= 0.5, x in [0, 10]: -6 at y = 1, -2 at y = 0.
  ModelBuilder c;
  const Index y = c.add_col("y", 4.0, 0.0, 1.0, VarType::Binary);
  const Index x = c.add_col("x", -1.0, 0.0, 10.0);
  const Index im = c.add_row("im", -kInf, 0.5);
  c.add_coef(im, x, 0.25);
  c.add_coef(im, y, -2.0);
  CHECK(verdict(c.build(), {1.0, 10.0}, -6.0, -2.0) == 1);
  CHECK(ref.exact.low == -6.0 && ref.exact.high == -6.0);
  // 4: a planted point that only the data's rounding keeps out (0.1 + 0.2 > 0.3 in doubles; the guard's rows after a
  // scaling). No exact point has g = 1, but the loss is not excused.
  ModelBuilder g;
  const Index gg = g.add_col("g", -5.0, 0.0, 1.0, VarType::Binary);
  const Index u0 = g.add_col("u0", 0.0, 0.0, 1.0, VarType::Binary);
  const Index u1 = g.add_col("u1", 0.0, 0.0, 1.0, VarType::Binary);
  const Index eq = g.add_row("guard", 0.0, 0.0);
  g.add_coef(eq, u0, 0.1);
  g.add_coef(eq, u1, 0.2);
  g.add_coef(eq, gg, -0.3);
  const Model guard = g.build();
  CHECK(verdict(guard, {1.0, 1.0, 1.0}, -5.0, 0.0) == 1);
  CHECK(ref.exact.low == -5.0 && ref.exact.high == 0.0);
  CHECK_EQ(ref.text(0.0), std::string("not decided: the exact optimum is -5, its row 0 missed by the rounding of the "
                                      "data, and 0 without"));
  CHECK(verdict(guard, {1.0, 1.0, 1.0}, -5.0, 1.0) == 1);
  CHECK_EQ(ref.text(1.0), std::string("the exact optimum is 0"));
}

// exact_optimum (tests/exact_optimum.hpp): its closed forms, its limits, and the planted optima.
TEST(search_fuzz_exact_optimum) {
  // conflict's rows: f = 0.5 + 1e8 y0 exactly, in a knapsack 2 y0 + 1 y1 + 1e-10 f <= side. At y = (1, 1), 1e-10 f is
  // 0.01 + 5e-11 and the doubles' error, so a side of 3.01 is missed by 5e-11 (as conflict 4900006 #6411's).
  const auto conflict = [](double side) {
    ModelBuilder b;
    const Index y0 = b.add_col("y0", -4.0, 0.0, 1.0, VarType::Binary);
    const Index y1 = b.add_col("y1", -2.0, 0.0, 1.0, VarType::Binary);
    const Index f = b.add_col("f", 0.0, -kInf, kInf);
    const Index def = b.add_row("def", 0.5, 0.5);
    b.add_coef(def, f, 1.0);
    b.add_coef(def, y0, -1e8);
    const Index kn = b.add_row("kn", -kInf, side);
    b.add_coef(kn, y0, 2.0);
    b.add_coef(kn, y1, 1.0);
    b.add_coef(kn, f, 1e-10);
    return b.build();
  };
  const ExactOptimum missed = exact_optimum(conflict(3.01)), held = exact_optimum(conflict(3.0100000001));
  CHECK(missed.why.empty() && missed.low == -4.0 && missed.high == -4.0 && missed.rounded.empty());
  CHECK(held.why.empty() && held.low == -6.0 && held.high == -6.0);
  // aggcover's rows with an integer z of 1e9 values: 3 y0 + 2 y1 - e z <= 4, z <= 1e9 w. The double 1e-9 is above
  // 1e-9, so z = 1e9 gives the unit; the double below it misses that by 1e-16 of the row.
  const auto aggcover = [](double e) {
    ModelBuilder b;
    const Index y0 = b.add_col("y0", -5.0, 0.0, 1.0, VarType::Binary);
    const Index y1 = b.add_col("y1", -2.0, 0.0, 1.0, VarType::Binary);
    const Index w = b.add_col("w", 0.5, 0.0, 1.0, VarType::Binary);
    const Index z = b.add_col("z", 0.0, 0.0, 1e9, VarType::Integer);
    const Index r = b.add_row("r", -kInf, 4.0);
    b.add_coef(r, y0, 3.0);
    b.add_coef(r, y1, 2.0);
    b.add_coef(r, z, -e);
    const Index v = b.add_row("v", -kInf, 0.0);
    b.add_coef(v, z, 1.0);
    b.add_coef(v, w, -1e9);
    return b.build();
  };
  const ExactOptimum whole = exact_optimum(aggcover(1e-9)), below = exact_optimum(aggcover(std::nextafter(1e-9, 0.0)));
  CHECK(whole.why.empty() && whole.low == -6.5 && whole.high == -6.5);
  CHECK(below.why.empty() && below.low == -6.5 && below.high == -5.0 && !below.rounded.empty());
  CHECK(exact_optimum(aggcover(0.5e-9)).low == -5.0);
  // No result: two continuous columns in a row, an unbounded one, too many assignments.
  const auto pair = [](double cost, bool both) {
    ModelBuilder b;
    const Index x0 = b.add_col("x0", cost, 0.0, kInf);
    const Index x1 = b.add_col("x1", 0.0, 0.0, 1.0);
    const Index r = b.add_row("r", 1.0, kInf);
    b.add_coef(r, x0, 1.0);
    if (both) b.add_coef(r, x1, 1.0);
    return b.build();
  };
  CHECK(exact_optimum(pair(1.0, false)).low == 1.0);
  CHECK_EQ(exact_optimum(pair(1.0, true)).why, std::string("row 0 with two columns that are not enumerated"));
  CHECK_EQ(exact_optimum(pair(-1.0, false)).why, std::string("column 0 is unbounded"));
  CHECK_EQ(milp_test::ExactEnumeration(conflict(3.01), 3).run().why, std::string("too many assignments"));
  // Generated cases: the planted optimum is the exact one (to the judge's slack) in all but a few, where a row's
  // tolerance buys the planted point, or the data's rounding a better one.
  int cases = 0, same = 0;
  const auto family = [&](auto gen) {
    Draw d(650001u);
    for (int it = 0; it < 40; ++it) {
      Spec spec = gen(d);
      const Planted pl = plant(spec);
      if (pl.skip) continue;
      Scaled s;
      s.xref = pl.x;
      add_guard(spec, d, s.xref);
      s.ref = spec.model();
      s.col_lead = spec.col_lead, s.row_lead = spec.row_lead;
      scale(s, d);
      const ExactOptimum e = exact_optimum(s.m);
      const double slack = 2e-6 * std::max(1.0, std::abs(pl.obj)) + 1e-13 * objective_magnitude(s.m, s.x);
      CHECK(e.why.empty());
      CHECK(e.low <= e.high);
      ++cases, same += std::abs(e.low - pl.obj) <= slack;
    }
  };
  family(objint_model), family(aggcover_model), family(zerohalf_model), family(implied_model), family(conflict_model);
  family(intclose_model), family(margin_model), family(symmetric_model), family(involution_model);
  family(fullorb_model), family(orbfix_model), family(rowhull_model);
  CHECK(cases > 380);
  CHECK(same >= cases - cases / 50);
}

// zerohalf 2062001 #3173: the root returned for another pass (an incumbent of the root heuristics) is reported
// closed with its LP below the cutoff; the line says so and is not judged, whatever follows (here the second pass's
// incumbents end the tree, no node line comes).
TEST(search_fuzz_oracle_root_solved_again_is_not_a_closure) {
  const double zint = -4.00012080277;
  const std::string head = "DEBUG-SOL: loaded 14 values\nDEBUG-SOL: incumbent -0.0001207590103 (vector-length diving) "
                           "at 0.01s differs from the optimum in 8 integer columns (1 by more than 1)\n";
  const std::string closed = "DEBUG-SOL: node 0 depth 0 containing the optimum closed; LP obj -7.000000001 cutoff "
                             "-0.0001207600103 inc -0.0001207590103";
  const std::string tail = "DEBUG-SOL: incumbent -4.000016093 (rounding) at 0.01s differs from the optimum in 2 "
                           "integer columns (2 by more than 1)\nDEBUG-SOL: incumbent -4.000120759 (LP) at 0.01s differs "
                           "from the optimum in 5 integer columns (0 by more than 1)\n";
  const Lines ok = oracle(head + closed + " (the root is solved again)\n" + tail, zint);
  CHECK_EQ(ok.count[kClosed], 1);
  CHECK_EQ(ok.faults[kClosed], 0);
  CHECK_EQ(ok.root_redo, 1);
  CHECK(ok.fault_lines.empty());
  // The same closure without the mark ends the tree with the incumbent beyond the gap: a fault.
  const Lines bad = oracle(head + closed + "\n" + tail, zint);
  CHECK_EQ(bad.faults[kClosed], 1);
  CHECK_EQ(bad.root_redo, 0);
  CHECK_EQ(bad.fault_lines.size(), size_t{1});
  // Unmarked, followed by a main-search node line: the old rule still clears it.
  const Lines later = oracle(head + closed + "\nDEBUG-SOL: node 40 depth 3 containing the optimum closed; LP obj "
                             "-4.000120802 cutoff -4.000120763 inc -4.000120759\n", zint);
  CHECK_EQ(later.root_redo, 1);
}

// A child bound is judged by safe_objective's own trust, 1e-6 max(1, |bound|), where the gap is wider than it (T-0777).
TEST(search_fuzz_oracle_child_bound_within_the_lp_trust) {
  const std::string load = "DEBUG-SOL: loaded 20 values\n";
  const auto line = [&](double bound, double zint) {
    char b[160];
    std::snprintf(b, sizeof b, "DEBUG-SOL: node 2 down child bound %.12g > optimum %.12g (sb 0)\n", bound, zint);
    return load + b;
  };
  const auto faults = [&](double bound, double zint, double offset = 0.0, const Arm& arm = {}) {
    const Lines l = oracle(line(bound, zint), zint, offset, arm);
    CHECK_EQ(l.count[kChildBound], 1);
    return l.faults[kChildBound];
  };
  // conflict 5170002 #8957, and 7680002 #7400 with MILP_COL_UNIT=1: 1.09e-6 and 5.44e-6 above, right at every gap.
  CHECK_EQ(faults(-16.421060577, -16.4210616685, 0.00043134246), 0);
  CHECK_EQ(faults(-26.4193827532, -26.4193881956), 0);
  CHECK_EQ(oracle(line(-26.4193827532, -26.4193881956), -26.4193881956).trusted_bounds, 1);
  // A bound 2e-6 relative too high is a fault, at every size; below 1 the trust is absolute.
  for (const double z : {-1e6, -26.4193881956, -1.0, 1.0, 26.4193881956, 3e4}) {
    CHECK_EQ(faults(z + 2e-6 * std::abs(z), z), 1);
    CHECK_EQ(faults(z + 0.9e-6 * std::abs(z), z), 0);
  }
  CHECK_EQ(faults(0.01 + 0.9e-6, 0.01), 0);
  CHECK_EQ(faults(0.01 + 2e-6, 0.01), 1);
  // A gap narrower than the trust: the strict slack. At gap 0, and where the offset cancels the objective.
  const Arm tight{0.0, 0.0, false, true}, narrow{1e-7, 0.0, false, true};
  CHECK_EQ(faults(-26.4193827532, -26.4193881956, 0.0, tight), 1);
  CHECK_EQ(faults(-26.4193827532, -26.4193881956, 0.0, narrow), 1);
  CHECK_EQ(faults(-26.4193881956 + 0.9e-6, -26.4193881956, 0.0, tight), 0);
  CHECK_EQ(faults(-26.4193827532, -26.4193881956, 26.5), 1);
}

// The neartie arm's allowance: what a search at gap 0 may lose and what it may not.
TEST(search_fuzz_judge_near_tie_at_gap_0) {
  ModelBuilder b;
  const Index y = b.add_col("y", -20.000003, 0.0, 1.0, VarType::Binary);
  const Index z = b.add_col("z", -20.0, 0.0, 1.0, VarType::Binary);
  const Index r0 = b.add_row("r0", -kInf, 1.0);
  b.add_coef(r0, y, 1.0);
  b.add_coef(r0, z, 1.0);
  const Model m = b.build();
  const Arm arm{0.0, 1e-6, true, false};
  SolveResult r;
  r.status = Status::Optimal;
  r.objective = -20.0;
  CHECK(judge_answer(m, {1.0, 0.0}, -20.000003, 20.0, r, nullptr, arm) == 1);
  CHECK(judge_answer(m, {1.0, 0.0}, -20.000003, 20.0, r) == 0);  // the other families' gap allows it
  r.objective = -20.0000025;
  CHECK(judge_answer(m, {1.0, 0.0}, -20.000003, 20.0, r, nullptr, arm) == 0);
}

// The capture takes stderr too, in the order the lines were written (T-0158: the sub-MIPs' summaries are on stderr).
TEST(search_fuzz_capture_takes_stderr_in_order) {
  std::string s;
  {
    CaptureOutput cap;
    std::printf("DEBUG-SOL: one\n");
    std::fflush(stdout);
    std::fprintf(stderr, "DEBUG-SOL: two\n");
    std::printf("DEBUG-SOL: three\n");
    std::fflush(stdout);
    s = cap.text();
  }
  CHECK_EQ(s, std::string("DEBUG-SOL: one\nDEBUG-SOL: two\nDEBUG-SOL: three\n"));
}

// conflict 1110003 #1029: root sub-MIPs load the point and end without one ("no point, NUMERIC"); their summaries
// (stderr) end their window, and the main search's lines after them are judged again (T-0158). Before, the window
// stayed open until the main search's next incumbent line: here nodes 0-72.
TEST(search_fuzz_oracle_main_search_judged_after_a_sub_mip) {
  const double zint = -15.0;
  const std::string main_load = "DEBUG-SOL: loaded 20 values\n";
  const std::string sub_load = "DEBUG-SOL: loaded 20 values\n";
  const std::string sub_line = "DEBUG-SOL: conflict (infeasible LP, 4 nnz) violated by the optimum (cutoff -14)\n";
  auto summary = [](const char* label, const char* where) {
    return std::string("DEBUG-SOL: ") + label + ": 12 of 20 integers fixed, the optimum (-15) is " + where +
           " (0 integer, 0 continuous bounds exclude it); no point, NUMERIC, 3 nodes, 120 LP iterations, 0.01s\n";
  };
  const std::string main_line = "DEBUG-SOL: conflict (infeasible LP, 5 nnz) violated by the optimum (cutoff -14)\n";
  // The sub-MIP's own line is counted; the main search's after the summary is a fault, without the sub-MIP's tag.
  const Lines ok = oracle(main_load + sub_load + sub_line + summary("RENS", "inside") + main_line, zint);
  CHECK_EQ(ok.sub_gated, 1);
  CHECK_EQ(ok.faults[kConflict], 1);
  CHECK_EQ(ok.count[kInfo], 1);
  CHECK_EQ(ok.fault_lines.size(), size_t{1});
  CHECK(ok.fault_lines.size() == 1 && ok.fault_lines[0].find("sub-MIP") == std::string::npos);
  // Without the summary (stdout only, as captured before): both counted, nothing judged.
  const Lines old = oracle(main_load + sub_load + sub_line + main_line, zint);
  CHECK_EQ(old.sub_gated, 2);
  CHECK_EQ(old.faults[kConflict], 0);
  // Two sub-MIPs that loaded the point at once (the helper's repair or polish beside the main search's): the window
  // ends at the second summary.
  const Lines two = oracle(main_load + sub_load + sub_load + summary("sub-MIP", "inside") + main_line +
                           summary("RINS", "inside") + main_line, zint);
  CHECK_EQ(two.sub_gated, 1);
  CHECK_EQ(two.faults[kConflict], 1);
  // A summary saying the optimum is outside is one of a sub-MIP that did not load it: it ends nothing.
  const Lines out = oracle(main_load + sub_load + summary("sub-MIP", "outside") + main_line, zint);
  CHECK_EQ(out.sub_gated, 1);
  CHECK_EQ(out.faults[kConflict], 0);
  // The main search's incumbent line ends every window (a sub-MIP whose cutoff the point does not beat prints no
  // summary).
  const Lines inc = oracle(main_load + sub_load + sub_load + "DEBUG-SOL: incumbent -10 (RINS) at 0.01s differs from "
                           "the optimum in 3 integer columns (0 by more than 1)\n" + main_line, zint);
  CHECK_EQ(inc.sub_gated, 0);
  CHECK_EQ(inc.faults[kConflict], 1);
  // A summary between a closure and the LP incumbent after it (another thread's) leaves the two adjacent.
  const Lines lp = oracle(main_load + "DEBUG-SOL: node 7 depth 3 containing the optimum closed; LP obj -15 cutoff inf "
                          "inc inf\n" + summary("sub-MIP", "outside") + "DEBUG-SOL: incumbent -15 (LP) at 0.01s "
                          "differs from the optimum in 0 integer columns (0 by more than 1)\n", zint);
  CHECK_EQ(lp.faults[kClosed], 0);
  CHECK_EQ(lp.integral_lp, 1);
}

TEST(search_random_scaled_objint_models) { run_search_fuzz("objint", 1100001u, 0, objint_model); }
TEST(search_random_scaled_aggcover_models) { run_search_fuzz("aggcover", 1100002u, 0, aggcover_model); }
TEST(search_random_scaled_zerohalf_models) { run_search_fuzz("zerohalf", 1100003u, 0, zerohalf_model); }
TEST(search_random_scaled_implied_models) { run_search_fuzz("implied", 1100004u, 0, implied_model); }
TEST(search_random_scaled_conflict_models) { run_search_fuzz("conflict", 1100005u, 0, conflict_model); }
// Near ties at gap 0, judged by the answer: wrong answers until the closing margin followed the gap for a continuous
// objective too (T-0773, T-0776; MILP_SAFE_CONTOBJ, the default since T-0896).
TEST(search_random_scaled_neartie_models) {
  run_search_fuzz("neartie", 1100012u, 0, neartie_model, Arm{0.0, 1e-6, true, false});
}
TEST(search_random_scaled_intclose_models) { run_search_fuzz("intclose", 1100006u, 0, intclose_model); }
TEST(search_random_scaled_margin_models) { run_search_fuzz("margin", 1100007u, 0, margin_model); }
TEST(search_random_scaled_symmetric_models) { run_search_fuzz("symmetric", 1100008u, 0, symmetric_model); }
TEST(search_random_scaled_involution_models) { run_search_fuzz("involution", 1100009u, 0, involution_model); }
TEST(search_random_scaled_fullorb_models) { run_search_fuzz("fullorb", 1100010u, 0, fullorb_model); }
TEST(search_random_scaled_orbfix_models) { run_search_fuzz("orbfix", 1100011u, 0, orbfix_model); }
TEST(search_random_scaled_rowhull_models) { run_search_fuzz("rowhull", 1100013u, 0, rowhull_model); }
