// MILP_LP_OPEN_LIST (T-1173): the check after every optimal solve (the ratio steps' measure, range_gain, the two tests of
// MILP_LP_OPEN_RAY) reads one list of the nonbasic variables with an infinite bound instead of passing over all rows and
// columns several times. Nothing else may change: statuses, values, reduced costs, basis, pivots, work and the checks' own
// counters are compared bit for bit with the switch off (0), on (1) and on beside the full loops (2, which aborts at the
// first difference), on random LPs with every kind of bound and on LPs whose repair moves the point.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/heap_count.hpp"
#include "milp/core/model.hpp"
#include "milp/core/sparse.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Switch {
  explicit Switch(int mode) { DualSimplex::set_open_list(mode); }
  ~Switch() { DualSimplex::set_open_list(-1); }
  Switch(const Switch&) = delete;
  Switch& operator=(const Switch&) = delete;
};

std::size_t at(Index i) { return static_cast<std::size_t>(i); }

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

Lp from_model(const Model& model) {
  return {model.A, model.obj, model.col_lb, model.col_ub, model.row_lb, model.row_ub, model.num_rows(), model.num_cols()};
}

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// The counters of everything the four loops decide.
std::vector<long long> counters() {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return {c.range_checked,    c.range_fired,      c.range_repaired,   c.range_rejected,   c.range_iterations,
          c.range_gaveup,     c.range_repeats,    c.proof_resolves,   c.proof_optimal,    c.implied_bounds,
          c.implied_terms,    c.logical_bounds,   c.logical_terms,    c.ratio_solves,     c.ratio_skipped,
          c.ratio_cols,       c.ratio_capped,     c.ratio_fired,      c.ratio_repaired,   c.ratio_rounds,
          c.ratio_logical_checks, c.ratio_logical_cands, c.ratio_logical_steps, c.floor_measures, c.floor_steps,
          c.floor_repairs,    c.degen_cols,       c.degen_fired,      c.degen_refused,    c.degen_rays,
          c.open_refused,     c.open_unrepaired,  c.open_unseen,      c.open_ray_solves,  c.open_ray_candidates,
          c.open_ray_tested,  c.open_ray_accepted, c.open_row_solves, c.open_row_rows,    c.open_row_scanned,
          c.open_row_work,    c.prop_builds,      c.prop_bounds};
}

// What a run leaves behind, as bits, and the counters' growth in it.
struct Trace {
  std::vector<uint64_t> values;
  std::vector<long long> counts;
  void add(double v) { values.push_back(std::bit_cast<uint64_t>(v)); }
  void add(long long v) { values.push_back(static_cast<uint64_t>(v)); }
  void add(const DualSimplex& lp, LpStatus st, const LpOptions& opt) {
    add(static_cast<long long>(st));
    add(lp.iterations());
    add(lp.work());
    for (Index j = 0; j < lp.num_cols() + lp.num_rows(); ++j) add(static_cast<long long>(lp.status(j)));
    if (st != LpStatus::Optimal) return;
    add(lp.objective());
    for (const double v : lp.col_values()) add(v);
    for (const double v : lp.reduced_costs()) add(v);
    for (const double v : lp.row_duals()) add(v);
    add(lp.safe_excess(opt.tol.dual_feas));
  }
};

// run(trace) with the switch off, on and compared: the same trace. Returns the counters' growth with the switch off.
template <class Run>
std::vector<long long> same_with_the_switch(const Run& run, const char* what) {
  Trace t[3];
  for (int mode = 0; mode < 3; ++mode) {
    const Switch set(mode);
    const std::vector<long long> before = counters();
    run(t[mode]);
    t[mode].counts = counters();
    for (std::size_t k = 0; k < before.size(); ++k) t[mode].counts[k] -= before[k];
  }
  for (int mode = 1; mode < 3; ++mode) {
    if (!CHECK(t[mode].values == t[0].values)) std::printf("  %s: other values at %d\n", what, mode);
    if (!CHECK(t[mode].counts == t[0].counts)) std::printf("  %s: other counters at %d\n", what, mode);
  }
  return t[0].counts;
}

// Nonbasic variables after an optimal solve, by the bounds they have: [0] structurals, [1] logicals.
struct Seen {
  long long free[2] = {}, at_lower[2] = {}, at_upper[2] = {}, boxed[2] = {};
  long long wrong_free = 0;  // free ones with a reduced cost other than 0
  void add(const DualSimplex& lp) {
    for (Index j = 0; j < lp.num_cols() + lp.num_rows(); ++j) {
      if (lp.status(j) == VarStatus::Basic) continue;
      const int k = j < lp.num_cols() ? 0 : 1;
      const bool lo = is_finite(lp.col_lower(j)), up = is_finite(lp.col_upper(j));
      if (lo && up) ++boxed[k];
      else if (lo) ++at_lower[k];
      else if (up) ++at_upper[k];
      else ++free[k], wrong_free += lp.reduced_cost(j) != 0.0;
    }
  }
};

// A feasible LP around a point, bounded up to costs near the dual tolerance: c = A^T y + z with y and z of the signs the
// bounds allow, plus here and there a cost of 1e-10 to 1e-7 of either sign, which the tolerance hides. Columns: from below,
// from above, free, a short box, a long box, fixed; rows of the same kinds.
Lp random_lp(std::mt19937_64& rng) {
  const auto upto = [&](int k) { return static_cast<int>(rng() % static_cast<uint64_t>(k)); };
  const auto real = [&](double a, double b) { return a + (b - a) * (static_cast<double>(rng() >> 11) * 0x1p-53); };
  Lp lp;
  lp.n = 3 + upto(12);
  lp.m = 2 + upto(8);
  std::vector<Index> ri, ci;
  std::vector<double> value, point(at(lp.n)), act(at(lp.m), 0.0), y(at(lp.m)), aty(at(lp.n), 0.0);
  for (double& p : point) p = upto(3) == 0 ? 0.0 : real(-20.0, 20.0);
  // Sets the bounds around p; the sign a reduced cost may have there (0: none, 2: either).
  const auto bounds = [&](double p, double& lo, double& hi) {
    const double off = upto(2) == 0 ? 0.0 : real(0.0, 5.0);
    lo = -kInf, hi = kInf;
    switch (upto(8)) {
      case 0:
      case 1: lo = p - off; return 1;
      case 2:
      case 3: hi = p + off; return -1;
      case 4: return 0;
      case 5: lo = p - off, hi = p + 1.0; return 2;
      case 6: lo = p - off, hi = p + real(1e5, 1e9); return 2;
      default: lo = hi = p; return 2;
    }
  };
  const auto price = [&](int sign) {
    const double v = upto(3) == 0 ? 0.0 : real(0.0, 4.0);
    return sign == 0 ? 0.0 : sign == 2 ? (upto(2) == 0 ? v : -v) : sign * v;
  };
  lp.rl.resize(at(lp.m)), lp.ru.resize(at(lp.m));
  lp.cl.resize(at(lp.n)), lp.cu.resize(at(lp.n)), lp.c.resize(at(lp.n));
  for (Index i = 0; i < lp.m; ++i) {
    for (Index j = 0; j < lp.n; ++j) {
      if (upto(3) != 0) continue;
      double a = static_cast<double>(1 + upto(9)) * (upto(2) == 0 ? 1.0 : -1.0);
      if (upto(5) == 0) a = std::ldexp(a, upto(24) - 18);
      ri.push_back(i), ci.push_back(j), value.push_back(a);
      act[at(i)] += a * point[at(j)];
    }
    y[at(i)] = price(bounds(act[at(i)], lp.rl[at(i)], lp.ru[at(i)]));
  }
  for (std::size_t e = 0; e < value.size(); ++e) aty[at(ci[e])] += y[at(ri[e])] * value[e];
  for (Index j = 0; j < lp.n; ++j) {
    lp.c[at(j)] = aty[at(j)] + price(bounds(point[at(j)], lp.cl[at(j)], lp.cu[at(j)]));
    if (upto(3) == 0) lp.c[at(j)] += std::pow(10.0, real(-10.0, -7.0)) * (upto(2) == 0 ? 1.0 : -1.0);
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, ci, ri, value);
  return lp;
}

// Loads and solves, then a few warm solves after changes of bounds, the last ones on a copy.
void solve_and_go_on(const Lp& lp, uint64_t seed, Trace& t, Seen* seen) {
  std::mt19937_64 rng(seed);
  const LpOptions opt;
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  LpStatus st = s.solve(opt);
  t.add(s, st, opt);
  if (seen != nullptr && st == LpStatus::Optimal) seen->add(s);
  const auto change = [&](DualSimplex& d) {
    const Index j = static_cast<Index>(rng() % static_cast<uint64_t>(lp.n));
    const double lo = lp.cl[at(j)], hi = lp.cu[at(j)];
    switch (rng() % 4) {
      case 0: d.set_col_bounds(j, lo, is_finite(lo) ? lo + 2.0 : 3.0); break;    // the upper side closes
      case 1: d.set_col_bounds(j, is_finite(hi) ? hi - 2.0 : -3.0, hi); break;   // the lower side closes
      case 2: d.set_col_bounds(j, lo, kInf); break;                              // or opens
      default: d.set_col_bounds(j, -kInf, hi); break;
    }
  };
  for (int k = 0; k < 3; ++k) {
    change(s);
    st = s.solve(opt);
    t.add(s, st, opt);
    if (seen != nullptr && st == LpStatus::Optimal) seen->add(s);
  }
  DualSimplex copy(s);  // starts without a list
  change(copy);
  t.add(copy, copy.solve(opt), opt);
  change(s);
  t.add(s, s.solve(opt), opt);
  s = copy;
  change(s);
  t.add(s, s.solve(opt), opt);
}

}  // namespace

// On by default, 0 to 2 from the environment (read once per process).
TEST(lp_open_list_mode) {
  const char* e = std::getenv("MILP_LP_OPEN_LIST");
  CHECK_EQ(DualSimplex::open_list_mode(), e == nullptr ? 1 : std::atoi(e));
  for (int mode = 0; mode < 3; ++mode) {
    const Switch set(mode);
    CHECK_EQ(DualSimplex::open_list_mode(), mode);
  }
}

// One LP by hand from a given basis: x0 free at zero, x1 from below at its lower bound, x2 from above at its upper bound,
// x3 in a box, the row's logical basic. A cost of the wrong sign beyond the dual tolerance makes each of the first three
// enter (with x0 free of cost, x1 and x2 then have no bound); inside it they stay, and the check after the solve sees them.
TEST(lp_open_list_one_of_each_kind) {
  for (const double c : {1e-8, 3e-8, 1.0}) {
    for (int wrong = 0; wrong < 8; ++wrong) {
      Lp lp;
      lp.m = 1, lp.n = 4;
      lp.A = SparseMatrix::from_triplets(4, 1, {0, 1, 2, 3}, {0, 0, 0, 0}, {1.0, 1.0, -1.0, 1.0});
      lp.c = {(wrong & 1) != 0 ? -c : 0.0, (wrong & 2) != 0 ? -c : c, (wrong & 4) != 0 ? c : -c, 1.0};
      lp.cl = {-kInf, 0.0, -kInf, 0.0};
      lp.cu = {kInf, kInf, 0.0, 5.0};
      lp.rl = {-1e6};
      lp.ru = {1e6};
      const bool ray = c == 1.0 && wrong != 0 && (wrong & 1) == 0;
      long long pivots = 0;
      const std::vector<long long> n = same_with_the_switch(
          [&](Trace& t) {
            const LpOptions opt;
            DualSimplex s;
            s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
            s.set_basis(
                Basis{{VarStatus::AtZero, VarStatus::AtLower, VarStatus::AtUpper, VarStatus::AtLower, VarStatus::Basic}});
            const LpStatus st = s.solve(opt);
            CHECK(st == (ray ? LpStatus::Unbounded : LpStatus::Optimal));
            t.add(s, st, opt);
            pivots = s.iterations();
          },
          "one of each kind");
      if (wrong != 0) CHECK(ray || pivots > 0 || n[13] > 0);  // ratio_solves: checks with an open column to measure
    }
  }
}

// Random LPs, each solved cold and then warm after changes of bounds, under the switches that choose which of the four
// loops run and which of them makes the list. Every kind of nonbasic variable stands at the end of some solve, the loops
// find candidates, and repairs move the point.
TEST(lp_open_list_random) {
  struct Setting {
    int ratio, open_ray, refused;
  };
  std::vector<long long> total;
  Seen seen;
  for (const Setting& set : {Setting{2, 2, 3}, Setting{1, 2, 0}, Setting{0, 2, 3}, Setting{2, 1, 0}, Setting{2, 0, 3}}) {
    DualSimplex::set_ratio_range(set.ratio);
    DualSimplex::set_open_ray(set.open_ray);
    DualSimplex::set_refused_bound(set.refused);
    std::mt19937_64 rng(1173);
    const int count = 400;  // in a sanitizer build too (about 2 s): with 50 no candidate for an open ray is met
    for (int k = 0; k < count; ++k) {
      const Lp lp = random_lp(rng);
      const uint64_t seed = rng();
      const std::vector<long long> n =
          same_with_the_switch([&](Trace& t) { solve_and_go_on(lp, seed, t, &seen); }, "random");
      if (total.empty()) total.assign(n.size(), 0);
      for (std::size_t i = 0; i < n.size(); ++i) total[i] += n[i];
    }
  }
  DualSimplex::set_ratio_range(-1);
  DualSimplex::set_open_ray(-1);
  DualSimplex::set_refused_bound(-1);
  std::printf("  nonbasic at the end (structurals, logicals): free %lld, %lld (%lld with a reduced cost); only a lower bound"
              " %lld, %lld; only an upper %lld, %lld; both %lld, %lld\n",
              seen.free[0], seen.free[1], seen.wrong_free, seen.at_lower[0], seen.at_lower[1], seen.at_upper[0],
              seen.at_upper[1], seen.boxed[0], seen.boxed[1]);
  std::printf("  repairs: %lld started, %lld accepted, %lld rejected, %lld pivots; checks with a ratio step to measure %lld;"
              " open columns %lld, open rows %lld\n",
              total[1], total[2], total[3], total[4], total[13], total[34], total[38]);
  CHECK(seen.wrong_free > 0);
  for (int k = 0; k < 2; ++k) CHECK(seen.free[k] > 0 && seen.at_lower[k] > 0 && seen.at_upper[k] > 0 && seen.boxed[k] > 0);
  CHECK(total[1] > 0 && total[2] > 0 && total[4] > 0);  // range_fired, range_repaired, range_iterations
  CHECK(total[13] > 0 && total[34] > 0 && total[38] > 0);
}

// LPs of the regression set whose repair moves the point: the list made before the clean-up is not the one read after it.
// t0503_red3616 measures again on the clean-up's basis and goes on; t0568_red8275 has a logical's step; a proof's re-solve
// (lift_round_case8827 with its integers fixed) comes to its first optimal basis inside the repair.
TEST(lp_open_list_repairs) {
  struct Case {
    const char* name;
    std::vector<std::pair<const char*, double>> fix;
  };
  const Case cases[] = {{"w3_presolved.mps", {}},
                        {"margin_case73.mps", {}},
                        {"margin_case502.mps", {}},
                        {"t0503_red3616.mps", {}},
                        {"t0568_red8275.mps", {}},
                        {"lift_round_case8827.mps", {{"lb2", 1.0}, {"lw2", 0.0}, {"lb1", 1.0}, {"lw1", 0.0}}}};
  long long repaired = 0, pivots = 0, rounds = 0;
  for (const int ratio : {2, 0}) {  // 0: no measure, so the tests of MILP_LP_OPEN_RAY make their own list
    DualSimplex::set_ratio_range(ratio);
    for (const Case& c : cases) {
      const Model model = read_regression(c.name);
      Lp lp = from_model(model);
      for (const auto& [col, v] : c.fix) {
        for (Index j = 0; j < lp.n; ++j)
          if (model.col_names[at(j)] == col) lp.cl[at(j)] = lp.cu[at(j)] = v;
      }
      const std::vector<long long> n =
          same_with_the_switch([&](Trace& t) { solve_and_go_on(lp, 7, t, nullptr); }, c.name);
      repaired += n[2], pivots += n[4], rounds += n[19];
    }
  }
  DualSimplex::set_ratio_range(-1);
  std::printf("  repairs accepted %lld, their pivots %lld, rounds after a second measure %lld\n", repaired, pivots, rounds);
  CHECK(repaired > 0 && pivots > 0 && rounds > 0);
}

// What a solve leaves in the counted heap (core/heap_count.hpp; the deterministic memory limit reads it) once its LP was
// moved away (as race_by_work frees the loser's arrays), and once it is gone: the same with the switch, on a thread's
// first solve too. A buffer that the thread or the LP moved from keeps would stay in the count.
TEST(lp_open_list_heap) {
  if (!heap::enable()) return;  // no block sizes here
#if defined(__GLIBC__)
  constexpr long long kApart = 256;  // as in test_work_race.cpp
#else
  constexpr long long kApart = 0;
#endif
  constexpr Index n = 4000;  // min sum x, sum x >= 1, x >= 0
  std::vector<Index> cols(n), rows(n, 0);
  std::iota(cols.begin(), cols.end(), Index{0});
  const std::vector<double> ones(n, 1.0);
  const SparseMatrix A = SparseMatrix::from_triplets(n, 1, cols, rows, ones);
  long long left[3][4] = {};
  for (int mode = 0; mode < 3; ++mode) {
    const Switch set(mode);
    std::thread([&] {
      for (int k = 0; k < 4; k += 2) {
        const long long before = heap::counted();
        {
          DualSimplex s;
          s.load(A, ones, std::vector<double>(n, 0.0), std::vector<double>(n, kInf), {1.0}, {kInf});
          CHECK(s.solve(LpOptions{}) == LpStatus::Optimal);
          { const DualSimplex away(std::move(s)); }
          left[mode][k] = heap::counted() - before;
        }
        left[mode][k + 1] = heap::counted() - before;
      }
    }).join();
  }
  for (int mode = 1; mode < 3; ++mode)
    for (int k = 0; k < 4; ++k) CHECK(std::llabs(left[mode][k] - left[0][k]) <= kApart);
}

// Whole searches, deterministic: the same nodes, pivots, bound and answer.
TEST(lp_open_list_search) {
  for (const char* name : {"t0503_case3616.mps", "t0568_case8275.mps", "tight_row_case6428.mps", "margin_case502.mps"}) {
    const Model m = read_regression(name);
    for (const bool presolve : {false, true}) {
      same_with_the_switch(
          [&](Trace& t) {
            SolverParams p;
            p.verbosity = 0;
            p.threads = 1;
            p.deterministic = true;
            p.presolve = presolve;
            p.time_limit = 60.0;
            p.mem_limit_mb = milp_test::kTestMemLimitMb;
            const SolveResult r = solve(m, p);
            CHECK(r.status == Status::Optimal);
            t.add(static_cast<long long>(r.status));
            t.add(r.objective);
            t.add(static_cast<long long>(r.stats.nodes));
            t.add(static_cast<long long>(r.stats.lp_iterations));
            for (const double v : r.x) t.add(v);
          },
          name);
    }
  }
}
