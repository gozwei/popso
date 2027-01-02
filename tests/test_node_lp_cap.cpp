// MILP_NODE_LP_CAP (T-0513, on by default since T-0591): the search's cap on one tree node's LP
// (DualSimplex::set_node_cap) and what the search does with a node whose LP stopped at it (requeued once, then
// branched without its LP). The default cap (the root LP's work, at least 5e9 units) is never reached by a small
// model, so these force a tiny one (set_node_lp_cap, the setter form of MILP_NODE_LP_CAP=1e-9 with
// MILP_NODE_LP_CAP_MIN) to reach the capped paths: the optimum must not move.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// set_node_lp_cap for the scope, then back to the environment's.
struct Cap {
  Cap(double rel, double min) { set_node_lp_cap(rel, min); }
  ~Cap() { set_node_lp_cap(-1.0, -1.0); }
  Cap(const Cap&) = delete;
  Cap& operator=(const Cap&) = delete;
};

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
#endif

// What f printed to stdout (the logger's lines).
std::string stdout_of(const std::function<void()>& f) {
  std::fflush(stdout);
  std::FILE* file = std::tmpfile();
  if (!file) return {};
  const int saved = fd_dup(fd_of(stdout));
  if (saved < 0 || fd_dup2(fd_of(file), fd_of(stdout)) < 0) {
    if (saved >= 0) fd_close(saved);
    std::fclose(file);
    return {};
  }
  f();
  std::fflush(stdout);
  fd_dup2(saved, fd_of(stdout));
  fd_close(saved);
  std::string s;
  std::rewind(file);
  char buf[4096];
  size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, file)) > 0) s.append(buf, k);
  std::fclose(file);
  return s;
}

// The numbers of the search's "Node LP caps" line (capped, requeued, branched without LP; -1 each: no line).
struct CapLine {
  long long capped = -1, requeued = -1, unsolved = -1;
};

CapLine cap_line(const std::string& out) {
  CapLine c;
  const std::string key = "Node LP caps (MILP_NODE_LP_CAP, sub-MIPs included): capped ";
  const size_t at = out.rfind(key);
  if (at == std::string::npos) return c;
  long long a = 0, b = 0, rq = 0, un = 0;
  if (std::sscanf(out.c_str() + at + key.size(),
                  "%lld (%lld at the relative cap, %lld at the work left), requeued %lld, branched without LP %lld",
                  &c.capped, &a, &b, &rq, &un) == 5) {
    c.requeued = rq;
    c.unsolved = un;
  }
  return c;
}

// Multi-dimensional knapsack (maximize), test_deterministic.cpp's: a few hundred to a few thousand nodes.
Model random_mkp(unsigned seed, int n, int m) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  b.model().sense = ObjSense::Maximize;
  auto w = [](std::mt19937& g) { return 10 + static_cast<int>(g() % 51); };
  auto noise = [](std::mt19937& g) { return static_cast<int>(g() % 11); };
  std::vector<std::vector<int>> a(m, std::vector<int>(n));
  std::vector<double> sum(m, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) sum[i] += a[i][j] = w(rng);
  }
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

struct RandomLp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
};

// Bounded random LP (test_lp.cpp's): all columns boxed, never unbounded.
RandomLp random_lp(unsigned seed, Index m, Index n) {
  std::mt19937 rng(seed);
  RandomLp lp;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < m; ++i)
      if (rng() % 100 < 30) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 21) - 10);
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  for (Index j = 0; j < n; ++j) {
    lp.c.push_back(static_cast<int>(rng() % 21) - 10);
    lp.cl.push_back(-static_cast<double>(rng() % 5));
    lp.cu.push_back(static_cast<double>(rng() % 5));
  }
  for (Index i = 0; i < m; ++i) {
    lp.rl.push_back(-static_cast<double>(rng() % 30));
    lp.ru.push_back(static_cast<double>(rng() % 30));
  }
  return lp;
}

struct LpRun {
  LpStatus st;
  double obj;
  long long iters, work;
  bool capped;
};

// A cold solve; cap: the node cap's work units after the load (-1: none).
LpRun solve_lp(const RandomLp& r, long long cap) {
  DualSimplex lp;
  lp.load(r.A, r.c, r.cl, r.cu, r.rl, r.ru);
  if (cap >= 0) lp.set_node_cap(lp.work() + cap, true);
  const long long w0 = lp.work(), i0 = lp.iterations();
  const LpStatus st = lp.solve(LpOptions{});
  return {st, st == LpStatus::Optimal ? lp.objective() : 0.0, lp.iterations() - i0, lp.work() - w0, lp.capped()};
}

}  // namespace

// The default: on (T-0591), and the setter turns it off and back.
TEST(node_lp_cap_default_on) {
  if (std::getenv("MILP_NODE_LP_CAP") != nullptr) return;
  const Model m = random_mkp(11, 20, 3);
  for (const double rel : {-1.0, 0.0}) {
    const Cap cap(rel, -1.0);
    SolverParams p;
    p.presolve = false;
    p.verbosity = 2;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    SolveResult r;
    const std::string out = stdout_of([&] { r = solve(m, p); });
    const CapLine c = cap_line(out);
    std::printf("  rel %g: %s, %lld nodes, cap line capped %lld\n", rel, to_string(r.status),
                static_cast<long long>(r.stats.nodes), c.capped);
    CHECK(r.status == Status::Optimal);
    if (r.stats.nodes > 1) {
      // Printed at verbosity 2 with 0 (no LP of a small model reaches 5e9 units), not at all when off.
      CHECK(c.capped == (rel < 0.0 ? 0 : -1));
    }
  }
}

// set_node_cap: a solve that ends below the cap takes the path it takes without one (iterations, work, objective
// bit for bit); a cap below that stops it with TimeLimit and capped(); the next solve without the cap finishes.
TEST(node_lp_cap_dual_simplex) {
  int stopped = 0;
  for (unsigned seed = 1; seed <= 8; ++seed) {
    const RandomLp r = random_lp(seed, 60, 90);
    const LpRun free = solve_lp(r, -1);
    REQUIRE(free.st == LpStatus::Optimal);
    CHECK(!free.capped);
    const LpRun under = solve_lp(r, free.work + 1);
    CHECK(under.st == free.st);
    CHECK(!under.capped);
    CHECK(under.iters == free.iters);
    CHECK(under.work == free.work);
    CHECK(under.obj == free.obj);
    if (free.iters < 10) continue;
    const LpRun half = solve_lp(r, free.work / 2);
    std::printf("  seed %u: %lld iterations, work %lld; at half the work: %s after %lld iterations, capped %d\n", seed,
                free.iters, free.work, to_string(half.st), half.iters, static_cast<int>(half.capped));
    CHECK(half.st == LpStatus::TimeLimit);
    CHECK(half.capped);
    CHECK(half.iters < free.iters);
    ++stopped;
    // The same object: lift the cap and solve on from where it stopped.
    DualSimplex lp;
    lp.load(r.A, r.c, r.cl, r.cu, r.rl, r.ru);
    lp.set_node_cap(lp.work() + free.work / 2, true);
    CHECK(lp.solve(LpOptions{}) == LpStatus::TimeLimit);
    CHECK(lp.capped());
    lp.set_node_cap(-1, false);
    CHECK(lp.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK(!lp.capped());
    CHECK_NEAR(lp.objective(), free.obj, 1e-9 * (1.0 + std::abs(free.obj)));
  }
  CHECK(stopped >= 4);
}

// A forced tiny cap (MILP_NODE_LP_CAP=1e-9, MILP_NODE_LP_CAP_MIN=kCapMin in setter form) on small MIPs,
// deterministic at 1 and 2 threads: the optimum is the one without caps, the line counts capped node LPs, and the
// counts are this solve's (the second solve prints its own, not the process's sum).
TEST(node_lp_cap_forced_tiny) {
  constexpr double kCapMin = 2000.0;
  struct Case {
    unsigned seed;
    int n, m;
  };
  for (const Case k : {Case{3, 30, 5}, Case{7, 35, 4}, Case{12, 40, 3}}) {
    const Model model = random_mkp(k.seed, k.n, k.m);
    for (const int threads : {1, 2}) {
      double obj[2];
      long long capped[2] = {0, 0};
      for (const int forced : {0, 1}) {
        const Cap cap(forced ? 1e-9 : 0.0, forced ? kCapMin : -1.0);
        SolverParams p;
        p.presolve = false;
        p.mip_rel_gap = 0.0;
        p.mip_abs_gap = 1e-9;
        p.verbosity = 2;  // the counters
        p.threads = threads;
        p.deterministic = true;
        p.time_limit = 120.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        const NodeLpCapCounts c0 = node_lp_cap_counts();
        SolveResult r;
        const std::string out = stdout_of([&] { r = solve(model, p); });
        const NodeLpCapCounts c1 = node_lp_cap_counts();
        const CapLine line = cap_line(out);
        const long long counted = (c1.rel - c0.rel) + (c1.det - c0.det);
        std::printf("  mkp %u (%d x %d), %d threads, forced %d: %s %.10g, %lld nodes; capped %lld (line %lld), "
                    "requeued %lld, branched without LP %lld\n",
                    k.seed, k.n, k.m, threads, forced, to_string(r.status), r.objective,
                    static_cast<long long>(r.stats.nodes), counted, line.capped, line.requeued, line.unsolved);
        CHECK(r.status == Status::Optimal);
        obj[forced] = r.objective;
        capped[forced] = counted;
        if (forced) {
          CHECK(line.capped == counted);  // this solve's, not the process's
          CHECK(line.requeued == c1.requeued - c0.requeued);
          CHECK(line.unsolved == c1.unsolved - c0.unsolved);
        } else {
          CHECK(line.capped == -1);  // off: no line
        }
      }
      CHECK(capped[0] == 0);
      CHECK(capped[1] > 0);
      CHECK_NEAR(obj[1], obj[0], 1e-6);
    }
  }
}
