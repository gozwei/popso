// Deterministic parallel mode: repeated solves with the same seed and thread count must give
// identical results (node count, LP iterations, objective), also when other threads compete for
// the CPU (the round scheduling, sub-MIP jobs and FJ synchronisation must not depend on timing).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/heap_count.hpp"
#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Multi-dimensional knapsack (maximize): small, but needs a few thousand nodes.
Model random_mkp(std::mt19937& rng, int n, int m) {
  ModelBuilder b;
  b.model().sense = ObjSense::Maximize;
  // Plain modulo instead of std::uniform_int_distribution: the distributions are implementation-
  // defined, the mt19937 sequence is not, so every standard library builds the same instances.
  auto w = [](std::mt19937& g) { return 10 + static_cast<int>(g() % 51); };
  auto noise = [](std::mt19937& g) { return static_cast<int>(g() % 11); };
  std::vector<std::vector<int>> a(m, std::vector<int>(n));
  std::vector<double> sum(m, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) sum[i] += a[i][j] = w(rng);
  }
  // Values correlated with the weights (hard instances).
  for (int j = 0; j < n; ++j) {
    double v = noise(rng);
    for (int i = 0; i < m; ++i) v += a[i][j] / static_cast<double>(m);
    b.add_col("x" + std::to_string(j), std::round(v), 0.0, 1.0, VarType::Binary);
  }
  for (int i = 0; i < m; ++i) {
    const Index row = b.add_row("c" + std::to_string(i), -kInf, std::floor(0.5 * sum[i]));
    for (int j = 0; j < n; ++j) b.add_coef(row, j, a[i][j]);
  }
  return b.build();
}

struct Run {
  Status status;
  double obj;
  long long nodes, iters, work;
  double bound;
};

Run solve_det(const Model& m, int threads, unsigned seed, double work_limit = -1.0, bool deterministic = true) {
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = threads;
  sp.deterministic = deterministic;
  sp.seed = seed;
  sp.mip_rel_gap = 0.0;
  sp.mip_abs_gap = 1e-9;
  sp.node_limit = 200000;
  sp.work_limit = work_limit;
  const SolveResult r = solve(m, sp);
  return {r.status, r.has_solution ? r.objective : kInf, r.stats.nodes, r.stats.lp_iterations, r.stats.work, r.bound};
}

// Runs `f` while two busy threads contend for the CPU (other timings, same deterministic result).
template <class F>
Run contended(F&& f) {
  std::atomic<bool> stop{false};
  std::vector<std::thread> burn;
  for (int k = 0; k < 2; ++k) {
    burn.emplace_back([&stop] {
      volatile double x = 1.0;
      while (!stop.load(std::memory_order_relaxed)) x = x * 1.0000001 + 1e-9;
    });
  }
  const Run r = f();
  stop = true;
  for (auto& th : burn) th.join();
  return r;
}

}  // namespace

TEST(deterministic_mode_reproducible) {
  std::mt19937 rng(2024);
  int multi = 0;
  for (int t = 0; t < 4; ++t) {
    const Model m = random_mkp(rng, 40 + 10 * t, 3);
    const int threads = 2 + t % 3;
    const Run a = solve_det(m, threads, 1 + t);
    // Second run with the CPU contended by busy threads (other timings, same result).
    const Run b = contended([&] { return solve_det(m, threads, 1 + t); });
    const Run c = solve_det(m, threads, 1 + t);
    CHECK(a.status == Status::Optimal);
    CHECK(a.status == b.status && a.status == c.status);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.nodes, c.nodes);
    CHECK_EQ(a.iters, b.iters);
    CHECK_EQ(a.iters, c.iters);
    CHECK_EQ(a.obj, b.obj);
    CHECK_EQ(a.obj, c.obj);
    CHECK(a.work > 0);
    CHECK_EQ(a.work, b.work);  // the work count is a function of the computation (core/work.hpp)
    CHECK_EQ(a.work, c.work);
    multi += a.nodes > 300;  // ~350-1900 nodes on these seeds
    if (std::getenv("MILP_TEST_VERBOSE")) std::printf("  mkp %d: %lld nodes, %lld iterations\n", t, a.nodes, a.iters);
  }
  CHECK(multi >= 2);  // the tree search (rounds, jobs) was exercised
}

// MILP_DET_CLAIM_ORDER (T-1394; on since T-1422): several nodes of one round claim UNBOUNDED, and the proof
// (MILP_QUAD_RAY_SWITCHED) rests on the claim that is kept. MILP_DEBUG_DET_ORDER runs the round's tasks from the first to
// the last (1) or from the last to the first (2), as the threads may take them. Without the switch the two orders end
// UNBOUNDED and NUMERIC here.
TEST(deterministic_claim_order) {
  const char* const lps[] = {  // U-s-curve-7-39 and -47 of T-1356's 80
      "Minimize\n obj: 0.25 x + y + z + 0.5 t0 + 41.25 b0 + 1.5 w\nSubject To\n"
      " r0: [ 2 x ^2 + 4 y ^2 + z ^2 - 100 t0 * b0 ] <= 0\n r1: [ w ^2 - 50 t1 * b1 ] <= 0\n"
      "Bounds\n x free\n y >= 0\n z free\n t0 >= 0\n w free\n t1 >= 0\nGenerals\n x\nBinaries\n b0 b1\nEnd\n",
      "Minimize\n obj: - 1.5 x - y + t0 + 0.5 b0 - 0.25 w\nSubject To\n r0: [ 2 x ^2 + y ^2 - 10 t0 * b0 ] <= 0\n"
      " r1: [ 2 w ^2 - 20 t1 * b1 ] <= 0\n"
      "Bounds\n x free\n -inf <= y <= 0\n t0 >= 0\n w free\n t1 >= 0\nBinaries\n b0 b1\nEnd\n"};
  milp_test::ScopedEnv env("MILP_QUAD_RAY_SWITCHED", "1");
  for (const char* const lp : lps) {
    const Model m = read_lp_string(lp);
    const auto run = [&](const char* on, const char* order) {
      milp_test::ScopedEnv e("MILP_DET_CLAIM_ORDER", on);
      e.set("MILP_DEBUG_DET_ORDER", order);
      return solve_det(m, 4, 1, 3e8);
    };
    std::printf("  without the switch: %s, reversed %s\n", to_string(run("0", "1").status), to_string(run("0", "2").status));
    const Run a = run("1", "1");
    CHECK(a.status == Status::Unbounded);
    for (const char* const order : {"2", "0"}) {
      const Run b = run("1", order);
      CHECK(a.status == b.status);
      CHECK_EQ(a.obj, b.obj);
      CHECK_EQ(a.nodes, b.nodes);
      CHECK_EQ(a.iters, b.iters);
      CHECK_EQ(a.work, b.work);
    }
  }
}

// SolverParams::work_limit: a deterministic search stops (IterationLimit) at the first round barrier past the limit,
// at the same point in every run (also with the CPU contended), with 1 thread (the serial tree) as with several; the
// opportunistic mode ignores the limit.
TEST(deterministic_work_limit) {
  std::mt19937 rng(2024);
  const Model m = random_mkp(rng, 60, 3);
  for (int threads : {1, 3}) {
    const Run full = solve_det(m, threads, 2);
    CHECK(full.status == Status::Optimal);
    CHECK(full.nodes > 300);
    const double limit = 0.5 * static_cast<double>(full.work);
    const Run a = solve_det(m, threads, 2, limit);
    const Run b = contended([&] { return solve_det(m, threads, 2, limit); });
    CHECK(a.status == Status::IterationLimit);
    CHECK(a.status == b.status);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.iters, b.iters);
    CHECK_EQ(a.work, b.work);
    CHECK_EQ(a.obj, b.obj);
    CHECK_EQ(a.bound, b.bound);
    CHECK(static_cast<double>(a.work) >= limit);
    CHECK(a.nodes < full.nodes);
    if (std::getenv("MILP_TEST_VERBOSE"))
      std::printf("  %d threads: full %lld nodes, work %lld; limit %.0f: %lld nodes, work %lld\n", threads, full.nodes,
                  full.work, limit, a.nodes, a.work);
  }
  const Run o = solve_det(m, 2, 2, 1.0, false);
  CHECK(o.status == Status::Optimal);
}

namespace {

// Set covering (minimize): each column covers a row with probability 1/25, costs 1-100; a row no column covers gets
// one. Its root (LP, cut rounds, heuristics, strong branching) costs far more work than the limits below.
Model random_cover(std::mt19937& rng, int rows, int cols) {
  ModelBuilder b;
  for (int j = 0; j < cols; ++j) {
    b.add_col("x" + std::to_string(j), 1.0 + static_cast<double>(rng() % 100), 0.0, 1.0, VarType::Binary);
  }
  for (int i = 0; i < rows; ++i) {
    const Index row = b.add_row("r" + std::to_string(i), 1.0, kInf);
    bool any = false;
    for (int j = 0; j < cols; ++j) {
      if (rng() % 25 == 0) b.add_coef(row, j, 1.0), any = true;
    }
    if (!any) b.add_coef(row, static_cast<Index>(rng() % static_cast<unsigned>(cols)), 1.0);
  }
  return b.build();
}

}  // namespace

// SolverParams::work_limit inside the root (T-0315): a limit far below the root's work stops the root itself (its LP,
// a cut round, a root heuristic), at the same point in every run (also with the CPU contended), within twice the
// limit, with the limit's status and a valid bound. Before, the root ran to its end and the limit was first tested
// after it (11 of T-0293's symmetric models ran to the clock at 3-8 times --work-limit).
TEST(deterministic_work_limit_root) {
  std::mt19937 rng(315);
  const Model m = random_cover(rng, 300, 900);
  const bool verbose = std::getenv("MILP_TEST_VERBOSE") != nullptr;
  // The root alone (node limit 1): its work, the reference for the limits below.
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = 2;
  sp.deterministic = true;
  sp.seed = 1;
  sp.node_limit = 1;
  const SolveResult root = solve(m, sp);
  CHECK(root.stats.work > 0);
  if (verbose) std::printf("  root: %lld work, bound %.6g, status %d\n", root.stats.work, root.bound, static_cast<int>(root.status));
  // The root with a node limit of 1 costs 4.9e8, its first pass (before a restart) about 1.5e8 to 2e8. At 0.02 the
  // stop ends the cut loop (in round 9's LP), at 0.05 to 0.2 the root heuristics (RENS's sub-MIP, its tree too,
  // with the task's stop). Since T-0598 (MILP_ROOT_LANE_SPLIT=1) each of the two lanes of root heuristics has half the
  // work left: at 0.2 one lane ends with work to spare, the root ends under the stop and the tree starts on the rest
  // (3 nodes on the Mac), so there only the stop and its repetition are checked. Before T-0315 each
  // of these ended at the root's end, 1.7e8 (3.5x at 0.1). Below about 0.01 the first step (presolve to the first LP)
  // is more than the limit.
  for (double share : {0.02, 0.05, 0.1, 0.2}) {
    const double limit = share * static_cast<double>(root.stats.work);
    const Run a = solve_det(m, 2, 1, limit);
    const Run b = contended([&] { return solve_det(m, 2, 1, limit); });
    if (verbose) {
      std::printf("  limit %.0f (%.3f of the root): status %d, %lld nodes, %lld iterations, work %lld (%.2fx), bound %.6g, obj %.6g\n",
                  limit, share, static_cast<int>(a.status), a.nodes, a.iters, a.work, static_cast<double>(a.work) / limit,
                  a.bound, a.obj);
    }
    CHECK(a.status == Status::IterationLimit);
    CHECK(a.status == b.status);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.iters, b.iters);
    CHECK_EQ(a.work, b.work);
    CHECK_EQ(a.obj, b.obj);
    CHECK_EQ(a.bound, b.bound);
    CHECK(static_cast<double>(a.work) >= limit);
    CHECK(static_cast<double>(a.work) <= 2.0 * limit);
    if (share <= 0.1) {  // the stop is inside the root
      CHECK(a.nodes <= 1);
      CHECK(a.bound <= root.bound + 1e-6);  // no better than the whole root's bound
    }
    if (is_finite(a.obj)) CHECK(a.bound <= a.obj + 1e-6);
  }
}

namespace {

// More instance types for the memory tests (same construction on every standard library).
// General-integer knapsack (maximize): integers in [0, 3], weights and values correlated.
Model random_gik(std::mt19937& rng, int n, int m) {
  ModelBuilder b;
  b.model().sense = ObjSense::Maximize;
  std::vector<std::vector<int>> a(m, std::vector<int>(n));
  std::vector<double> sum(m, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) sum[i] += a[i][j] = 20 + static_cast<int>(rng() % 61);
  }
  for (int j = 0; j < n; ++j) {
    double v = static_cast<int>(rng() % 9);
    for (int i = 0; i < m; ++i) v += a[i][j] / static_cast<double>(m);
    b.add_col("y" + std::to_string(j), std::round(v), 0.0, 3.0, VarType::Integer);
  }
  for (int i = 0; i < m; ++i) {
    const Index row = b.add_row("k" + std::to_string(i), -kInf, std::floor(0.7 * sum[i]));
    for (int j = 0; j < n; ++j) b.add_coef(row, j, a[i][j]);
  }
  return b.build();
}

// Market split with slacks (minimize, mixed): m equality knapsacks over n binaries, coefficients
// 0..99, right-hand sides half the row sums; continuous slacks in both directions are penalised.
Model random_msplit(std::mt19937& rng, int n, int m) {
  ModelBuilder b;
  for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary);
  for (int i = 0; i < m; ++i) {
    std::vector<int> a(n);
    long long sum = 0;
    for (int j = 0; j < n; ++j) sum += a[j] = static_cast<int>(rng() % 100);
    const Index sp = b.add_col("sp" + std::to_string(i), 1.0, 0.0, kInf);
    const Index sm = b.add_col("sm" + std::to_string(i), 1.0, 0.0, kInf);
    const Index row = b.add_row("e" + std::to_string(i), static_cast<double>(sum / 2), static_cast<double>(sum / 2));
    for (int j = 0; j < n; ++j) b.add_coef(row, j, a[j]);
    b.add_coef(row, sp, 1.0);
    b.add_coef(row, sm, -1.0);
  }
  return b.build();
}

MipResult solve_capped(const MipProblem& p, Logger& log, long long cap, int threads, bool det, unsigned seed) {
  SolverParams sp;
  sp.verbosity = log.verbosity();
  sp.threads = threads;
  sp.deterministic = det;
  sp.seed = seed;
  sp.mip_rel_gap = 0.0;
  sp.mip_abs_gap = 1e-9;
  sp.node_limit = 2000000;
  SearchOptions opts;
  opts.check_resident = false;  // the cap applies to the tree memory alone
  opts.mem_limit_bytes = cap;
  Timer timer;
  return branch_and_bound(p, sp, log, timer, opts);
}

// Where an answer's objective may lie: between the optimum with rows and bounds relaxed by the feasibility
// tolerance 1e-6 (integers exact) and the exact optimum.
struct Band {
  double relaxed, optimum;
};

// random_msplit's band, by enumeration of the n binaries (Gray code). With d = |a_i x - b_i|, row i costs d;
// relaxed by e, its side moves towards a_i x and both slacks go down to -e: it costs max(0, d - e) - 2e.
Band msplit_band(const MipProblem& p, int n) {
  const double e = 1e-6;
  std::vector<double> act(static_cast<size_t>(p.num_rows()), 0.0);
  Band band{kInf, kInf};
  unsigned x = 0;
  for (unsigned k = 1;; ++k) {
    double exact = 0.0, relaxed = 0.0;
    for (size_t i = 0; i < act.size(); ++i) {
      const double d = std::abs(act[i] - p.row_lb[i]);
      exact += d;
      relaxed += std::max(0.0, d - e) - 2.0 * e;
    }
    band.optimum = std::min(band.optimum, exact);
    band.relaxed = std::min(band.relaxed, relaxed);
    if (k == 1u << n) return band;
    Index j = 0;  // the binary that flips next
    while (!(k >> j & 1u)) ++j;
    x ^= 1u << j;
    const double step = (x >> j & 1u) ? 1.0 : -1.0;
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) act[p.A.index[q]] += step * p.A.value[q];
  }
}

// A search whose tree outgrows the cap drains it and still proves the optimum: the opportunistic
// 1-thread run and the deterministic 2- and 4-thread runs on every seed (deterministic decisions
// are taken at round barriers only, so a round must not carry the tree past the stop threshold),
// the deterministic ones reproducibly. Returns the number of capped runs that drained; *gradual:
// those that left drain mode again with the bound risen during drain mode (the k deepest : 1 best
// bound alternation).
// msplit_n > 0: the model is random_msplit's with that many binaries. Its continuous slacks let a point feasible
// within 1e-6 cost a few 1e-6 less than the optimum, and which point a search ends with depends on its path (an
// opportunistic one's also on when the local-search thread beside it delivers, with 1 thread too): on Linux the
// reference once ended at 0.9999972674 and every capped run at 1 (T-0505). Two right answers may thus differ by more
// than 1e-6, so each is judged by itself: the point feasible within 1e-6, the objective in the band. The other
// models are pure integer and have one right objective.
int check_memory_case(const char* name, const Model& m, long long cap, int seeds, int* gradual = nullptr,
                      int msplit_n = 0) {
  const char* only = std::getenv("MILP_TEST_MEMCASE");  // debugging: run this case only
  if (only && std::string(only) != name) return 1 + 2 * seeds;
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  const bool verbose = std::getenv("MILP_TEST_VERBOSE") != nullptr;
  Logger log(verbose && std::getenv("MILP_TEST_VERBOSE")[0] == '2' ? 2 : 0);
  const MipResult ref = solve_capped(p, log, -1, 1, false, 1);
  const Band band = msplit_n > 0 ? msplit_band(p, msplit_n) : Band{ref.objective - 1e-6, ref.objective};
  auto judge = [&](const MipResult& r, const char* what, int threads, bool det, unsigned seed) {
    const double viol = r.has_solution ? p.max_violation(r.x) : kInf;
    const bool in_band = r.objective >= band.relaxed - 1e-12 && r.objective <= band.optimum + 1e-6;
    const bool feasible = viol <= 1e-6 + 1e-12;  // 1e-12: the rounding of a row's activity (terms up to 99)
    if (r.status != Status::Optimal || !in_band || !feasible) {
      std::printf("  %s%s: %d threads%s seed %u: status %d, %lld nodes, obj %.10g (right: %.10g to %.10g), violation %.3g\n",
                  name, what, threads, det ? " deterministic" : "", seed, static_cast<int>(r.status), r.nodes,
                  r.objective, band.relaxed, band.optimum, viol);
    }
    CHECK(r.status == Status::Optimal);
    CHECK(in_band);
    CHECK(feasible);
  };
  judge(ref, " without the cap", 1, false, 1);
  int drained = 0, grad = 0;
  auto check = [&](const MipResult& r, int threads, bool det, unsigned seed) {
    judge(r, "", threads, det, seed);
    drained += r.mem_drains > 0;
    grad += r.mem_drain_exits > 0 && r.mem_drain_rise > 0.0;
  };
  const MipResult a = solve_capped(p, log, cap, 1, false, 1);
  check(a, 1, false, 1);
  long long nodes[2] = {0, 0};
  for (int threads : {2, 4}) {
    for (int s = 1; s <= seeds; ++s) {
      const MipResult b = solve_capped(p, log, cap, threads, true, static_cast<unsigned>(s));
      check(b, threads, true, static_cast<unsigned>(s));
      nodes[threads / 4] += b.nodes;
      if (s == 1) {  // rerun: identical
        const MipResult c = solve_capped(p, log, cap, threads, true, 1u);
        CHECK(c.status == b.status);
        CHECK_EQ(b.nodes, c.nodes);
        CHECK_EQ(b.lp_iterations, c.lp_iterations);
        CHECK_EQ(b.objective, c.objective);
        CHECK_EQ(b.mem_drains, c.mem_drains);
        CHECK_EQ(b.mem_drain_exits, c.mem_drain_exits);
      }
    }
  }
  if (verbose) {
    std::printf("  %s: %lld nodes without the cap; with %lld bytes: %lld (1 thread), mean %lld / %lld (2 / 4 threads"
                " deterministic); %d of %d runs drained, %d left drain mode with the bound risen\n",
                name, ref.nodes, cap, a.nodes, nodes[0] / seeds, nodes[1] / seeds, drained, 1 + 2 * seeds, grad);
  }
  if (gradual) *gradual = grad;
  return drained;
}

}  // namespace

// Memory limit: a search whose tree outgrows a tiny cap drops stored bases, drains the tree depth
// first and still proves the optimum (a right answer, as without the cap), in both modes; the
// deterministic one stays reproducible. Several seeds and thread counts (the drain must not depend
// on a lucky seed) and instance types. The drain is gradual: runs leave drain mode again, with the
// bound risen while in it (its best-bound pops).
TEST(memory_limit_drains_tree) {
  static const long long cap = std::getenv("MILP_TEST_MEMCAP") ? std::atoll(std::getenv("MILP_TEST_MEMCAP")) : 0;
  static const int seeds =
      std::getenv("MILP_TEST_MEMSEEDS") ? std::atoi(std::getenv("MILP_TEST_MEMSEEDS")) : milp_test::sanitized_count(6, 3);
  {
    // ~7000 nodes without the cap, 8000-26000 with it. The cap leaves the drain room: between the
    // drain threshold (75%) and the stop (95%) fit ~250 open nodes of ~160 B, far more than a few
    // plunges add before they prune. Measured (T-0037): every run proves the optimum from 75 KB to
    // 400 KB, with the cut switches of check_cuts_valid set too; the first failures at 50 KB (the
    // old instance, mkp 90 x 4 at 80 KB, had ~80 nodes of room and failed at 65, 72 and 75 KB).
    std::mt19937 rng(8);
    int g = 0;
    const int d = check_memory_case("mkp", random_mkp(rng, 100, 4), cap > 0 ? cap : 200000, seeds, &g);
    CHECK(d >= 1 + seeds);  // the cap binds
    if (cap == 0 && !std::getenv("MILP_TEST_MEMCASE")) CHECK(g >= seeds);
  }
  {
    std::mt19937 rng(5);
    int g = 0;
    const int d = check_memory_case("gik", random_gik(rng, 60, 3), cap > 0 ? cap : 100000, seeds, &g);
    CHECK(d >= 1 + seeds);
    if (cap == 0 && !std::getenv("MILP_TEST_MEMCASE")) CHECK(g >= seeds);
  }
  {
    // 3 rows: no zero-slack split, the proof needs a tree (with 24 columns and 2 rows the local-MIP
    // heuristic finds a zero split at once and most runs end before the cap binds).
    std::mt19937 rng(3);
    const int d = check_memory_case("msplit", random_msplit(rng, 20, 3), cap > 0 ? cap : 60000, seeds, nullptr, 20);
    CHECK(d >= 1 + seeds);
  }
}

// Deterministic mode with the counted heap (SearchOptions::heap_base, T-0063): the memory limit is decided on the
// counted bytes, reproducibly; the resident size stops a run only as a safety net above 1.2 times the limit, and
// says so (MipResult::mem_resident_stop). The base is moved far off to force each path: a base far above the count
// leaves only the safety net (any process holds more than 1.2 x 1 MB), one far below stops at the first test.
TEST(deterministic_memory_counted_heap) {
  CHECK(heap::enable());
  std::mt19937 rng(8);
  MipProblem p;
  CHECK(MipProblem::from_model(random_mkp(rng, 100, 4), &p));
  Logger log(0);
  for (int threads : {1, 2}) {
    auto run = [&](long long base) {
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = threads;
      sp.deterministic = true;
      sp.seed = 1;
      sp.node_limit = 2000000;
      SearchOptions opts;
      opts.heap_base = base;
      opts.mem_limit_bytes = 1 << 20;
      Timer timer;
      return branch_and_bound(p, sp, log, timer, opts);
    };
    const MipResult net = run(heap::counted() + (1LL << 40));
    CHECK(net.status == Status::MemoryLimit);
    CHECK(net.mem_resident_stop);
    const MipResult a = run(heap::counted() - (1LL << 40));
    const MipResult b = run(heap::counted() - (1LL << 40));
    CHECK(a.status == Status::MemoryLimit);
    CHECK(!a.mem_resident_stop);
    CHECK(b.status == Status::MemoryLimit);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.lp_iterations, b.lp_iterations);
  }
}

// The node cut pool keeps a cut deleted from the pool while a stored basis refers to it. A basis stored with a cut
// that is no longer held (deleted with no basis referring to it, or its copy freed when the last one went, maybe
// earlier in the same round of the deterministic search) holds the storing worker's own copy, so a node that later
// starts from that basis finds every pool row of it (T-0192). Before, it found none and started its LP cold, and in
// deterministic mode whether the copy was still there depended on the order of two threads within a round (T-0190:
// glass4 at 2 threads, 873265 or 797217 nodes). A pool of 64 cuts turns over fast enough for gap_medium_1 to reach
// the case within a few thousand nodes: without the fix these runs start 15 (1 thread) and 10 (2 threads) warm
// starts cold. The count of cuts held again is the same in both runs too: it is taken per round, not per freed copy,
// which depended on the threads' order while the search was the same (T-1063, failed once on Windows).
TEST(deterministic_pool_held_cut) {
  Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/gap_medium_1.mps");
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  milp_test::ScopedEnv env("MILP_POOL_MAX", "64");  // read per search
  const bool verbose = std::getenv("MILP_TEST_VERBOSE") != nullptr;
  Logger log(0);
  for (int threads : {1, 2}) {
    auto run = [&] {
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = threads;
      sp.deterministic = true;
      sp.seed = 1;
      sp.node_limit = 4000;
      Timer timer;
      return branch_and_bound(p, sp, log, timer);
    };
    const MipResult a = run();
    const MipResult b = run();
    if (verbose) {
      std::printf("  gap_medium_1, pool of 64, %d threads: %lld nodes, %lld cuts held again, %lld cold warm starts\n",
                  threads, a.nodes, a.pool_reheld, a.pool_held_misses);
    }
    CHECK(a.pool_reheld > 0);  // the case is reached
    CHECK_EQ(a.pool_held_misses, 0LL);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.lp_iterations, b.lp_iterations);
    CHECK_EQ(a.pool_reheld, b.pool_reheld);
  }
}

// MILP_TMIR_YIELD (T-1043, search/tmir_yield.hpp): 1 only counts, so the search is the one without the switch, to the
// last unit of the separator's and the nodes' work; every cut made is in one of the four outcomes; 2 (the rule acts)
// stays reproducible, and is the search without the switch too where the rule skips no call. The trees differ between
// machines, so the cases are far from the edge: the node pool refused every tableau cut of mkp400's dense rows (400
// entries; it takes cuts of up to 120), 56 calls at one thread for the streak of 30, and all calls of mkp_small_1 were
// useful.
TEST(deterministic_tmir_yield) {
  const bool verbose = std::getenv("MILP_TEST_VERBOSE") != nullptr;
  Logger log(0);
  struct Case {
    const char* name;
    int threads;
    long long nodes;
    int skips;  // calls to skip: 1 there are, 0 there are none, -1 not asked for (more workers, fewer calls each)
  };
  for (const auto& [name, threads, nodes, skips] :
       {Case{"mkp400", 1, 4000, 1}, Case{"mkp400", 2, 12000, -1}, Case{"mkp_small_1", 1, 1500, 0},
        Case{"mkp_small_1", 2, 1500, 0}}) {
    std::mt19937 rng(2024);
    Model m = skips != 0 ? random_mkp(rng, 400, 5)
                         : read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/" + name + ".mps");
    MipProblem p;
    CHECK(MipProblem::from_model(m, &p));
    auto run = [&, threads = threads, nodes = nodes](const char* mode) {
      milp_test::ScopedEnv env("MILP_TMIR_YIELD", mode);  // read per search
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = threads;
      sp.deterministic = true;
      sp.seed = 1;
      sp.node_limit = nodes;
      Timer timer;
      return branch_and_bound(p, sp, log, timer);
    };
    const MipResult off = run("0"), count = run("1"), a = run("2"), b = run("2");
    const TmirYieldTally& t = count.tmir_yield;
    if (verbose) {
      std::printf("  %s, %d threads: off %lld nodes, %lld tableau calls\n%s  acting: %lld nodes\n%s", name, threads,
                  off.nodes, off.tmir_calls, tmir_yield_text(t, "test").c_str(), a.nodes,
                  tmir_yield_text(a.tmir_yield, "test").c_str());
    }
    CHECK(off.tmir_calls > 0);
    CHECK_EQ(off.tmir_yield.c[0].calls, 0LL);
    CHECK_EQ(count.nodes, off.nodes);
    CHECK_EQ(count.lp_iterations, off.lp_iterations);
    CHECK_EQ(count.tmir_calls, off.tmir_calls);
    CHECK_EQ(count.tmir_work, off.tmir_work);
    CHECK_EQ(count.tmir_node_work, off.tmir_node_work);
    CHECK_EQ(count.bound, off.bound);
    CHECK_EQ(t.c[0].calls + t.c[1].calls, off.tmir_calls);
    if (skips >= 0) CHECK_EQ(t.c[1].calls > 0, skips > 0);  // the case is reached
    if (skips != 0) CHECK_EQ(t.c[0].useful + t.c[1].useful, 0LL);
    CHECK_EQ(a.tmir_yield.c[1].calls > 0, t.c[1].calls > 0);  // the same search up to the first call skipped
    if (t.c[1].calls == 0) {
      CHECK_EQ(a.nodes, off.nodes);
      CHECK_EQ(a.lp_iterations, off.lp_iterations);
      CHECK_EQ(a.tmir_calls, off.tmir_calls);
      CHECK_EQ(a.tmir_work, off.tmir_work);
      CHECK_EQ(a.tmir_node_work, off.tmir_node_work);
      CHECK_EQ(a.bound, off.bound);
    }
    for (const TmirYieldTally::Class& c : t.c) {
      CHECK_EQ(c.made, c.refused + c.dropped + c.dup + c.selected);
      CHECK(c.dropped >= 0 && c.useful + c.empty <= c.calls);
      // Two threads: the cuts are published at the round barrier, and only a pool scan adds them. The one-thread tree
      // adds them at once.
      if (threads > 1) CHECK_EQ(c.applied, 0LL);
    }
    CHECK_EQ(a.tmir_yield.c[0].calls, a.tmir_calls);
    CHECK_EQ(a.tmir_yield.c[1].made, 0LL);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.lp_iterations, b.lp_iterations);
    CHECK_EQ(a.tmir_work, b.tmir_work);
    CHECK_EQ(a.tmir_yield.c[1].calls, b.tmir_yield.c[1].calls);
  }
}

// MILP_TMIR_DENSE (T-0945): at nodes the tableau c-MIR separator skips the rows with more structural entries than the
// factor times the node pool's max_nnz. gap_medium_1's rows have up to 2.1 times it: at 1.5 most are skipped, and the
// search stays reproducible; at 4 no row can be skipped (the limit is above n), and the search is the one without the
// switch, its separator's work included (the count it adds is not charged).
TEST(deterministic_tmir_dense) {
  Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/gap_medium_1.mps");
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  const bool verbose = std::getenv("MILP_TEST_VERBOSE") != nullptr;
  Logger log(0);
  for (int threads : {1, 2}) {
    auto run = [&](const char* dense) {
      milp_test::ScopedEnv env("MILP_TMIR_DENSE", dense);  // read per search
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = threads;
      sp.deterministic = true;
      sp.seed = 1;
      sp.node_limit = 1500;
      Timer timer;
      return branch_and_bound(p, sp, log, timer);
    };
    const MipResult off = run("0"), wide = run("4"), a = run("1.5"), b = run("1.5");
    if (verbose) {
      std::printf("  gap_medium_1, %d threads: off %lld nodes, %lld tableau calls, work %lld; at 1.5 %lld nodes, %lld calls, "
                  "work %lld, %lld rows skipped\n",
                  threads, off.nodes, off.tmir_calls, off.tmir_work, a.nodes, a.tmir_calls, a.tmir_work, a.tmir_dense_rows);
    }
    CHECK(off.tmir_calls > 0);
    CHECK_EQ(off.tmir_dense_rows, 0LL);
    CHECK_EQ(wide.tmir_dense_rows, 0LL);
    CHECK_EQ(wide.nodes, off.nodes);
    CHECK_EQ(wide.lp_iterations, off.lp_iterations);
    CHECK_EQ(wide.tmir_calls, off.tmir_calls);
    CHECK_EQ(wide.tmir_work, off.tmir_work);
    CHECK(a.tmir_dense_rows > 0);
    CHECK(a.tmir_calls > 0);
    // Less work per call (the rows skipped make no cuts).
    CHECK(static_cast<double>(a.tmir_work) / a.tmir_calls < 0.5 * static_cast<double>(off.tmir_work) / off.tmir_calls);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK_EQ(a.lp_iterations, b.lp_iterations);
    CHECK_EQ(a.tmir_dense_rows, b.tmir_dense_rows);
    CHECK_EQ(a.tmir_work, b.tmir_work);
  }
}
