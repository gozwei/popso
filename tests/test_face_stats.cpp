// MILP_FACE_STATS (face_stats.hpp, T-1159; off): statistics of the LP's optimal face at the root and at sampled nodes.
// Which nodes are sampled; the trace of DualSimplex::degenerate_moves (the moves are those without it, the point within
// the budget is a point of the face); a sample leaves the LP it reads, that LP's later solves and the thread's work count
// as they were; a search with the switch on is the search without it, and sub-MIPs are left out.

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/face_stats.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// An LP with mostly zero costs (a large optimal face) over columns in [0, 1].
struct FaceLp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  std::vector<char> is_int;
};

FaceLp face_lp(std::mt19937& rng) {
  FaceLp p;
  const Index m = 4 + static_cast<Index>(rng() % 15), n = 8 + static_cast<Index>(rng() % 30);
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < m; ++i) {
      if (rng() % 100 < 35) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 9) - 3);
    }
    p.c.push_back(rng() % 4 == 0 ? static_cast<int>(rng() % 7) - 3 : 0);
    p.is_int.push_back(rng() % 5 != 0);
  }
  p.A = SparseMatrix::from_triplets(n, m, J, I, V);
  p.cl.assign(static_cast<size_t>(n), 0.0);
  p.cu.assign(static_cast<size_t>(n), 1.0);
  for (Index i = 0; i < m; ++i) {
    p.rl.push_back(rng() % 3 == 0 ? -kInf : -static_cast<double>(rng() % 3));
    p.ru.push_back(0.5 + static_cast<double>(rng() % 6) * 0.5);
  }
  return p;
}

void load(DualSimplex& s, const FaceLp& p) { s.load(p.A, p.c, p.cl, p.cu, p.rl, p.ru); }

bool same_lp(const DualSimplex& a, const DualSimplex& b) {
  const Index k = a.num_cols() + a.num_rows();
  if (k != b.num_cols() + b.num_rows() || a.work() != b.work() || a.iterations() != b.iterations()) return false;
  if (a.objective() != b.objective() || a.get_basis().status != b.get_basis().status) return false;
  if (!std::equal(a.x(), a.x() + k, b.x())) return false;
  for (Index j = 0; j < k; ++j) {
    if (a.reduced_cost(j) != b.reduced_cost(j) || a.var_lower(j) != b.var_lower(j) || a.var_upper(j) != b.var_upper(j)) {
      return false;
    }
  }
  return true;
}

// min sum of the misses y of kRows equality knapsacks over the same binaries, which cost nothing.
std::string knapsacks(unsigned seed) {
  constexpr int kRows = 3, kCols = 24;
  std::mt19937 rng(seed);
  std::string obj = "Minimize\n obj:", rows = "\nSubject To\n", bounds = "Bounds\n", names = "Binary\n";
  for (int i = 0; i < kRows; ++i) {
    const std::string s = std::to_string(i);
    int sum = 0;
    rows += " r" + s + ":";
    for (int j = 0; j < kCols; ++j) {
      const int a = 20 + static_cast<int>(rng() % 80);
      sum += a;
      rows += " + " + std::to_string(a) + " x" + std::to_string(j);
    }
    rows += " + u" + s + " - v" + s + " = " + std::to_string(sum / 2) + "\n";
    obj += " + u" + s + " + v" + s;
    bounds += " 0 <= u" + s + " <= 500\n 0 <= v" + s + " <= 500\n";
  }
  for (int j = 0; j < kCols; ++j) names += " x" + std::to_string(j);
  return obj + rows + bounds + names + "\nEnd\n";
}

struct Run {
  int threads = 1;
  bool sub = false;    // as a sub-MIP
  bool cuts = false;   // the root's cut loop, which has the root sample
};

MipResult solve(const std::string& text, const Run& run) {
  MipResult r;
  const Model m = read_lp_string(text);
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return r;
  SolverParams p;
  p.verbosity = 0;
  p.threads = run.threads;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.node_limit = 1500;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SearchOptions opts;
  opts.check_resident = false;
  opts.sub_mip_heuristics = !run.sub;
  opts.feasibility_jump = false;
  opts.root_heuristics = false;
  opts.root_cuts = run.cuts;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

bool same_search(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations && a.lp_work == b.lp_work &&
         a.bound == b.bound && a.objective == b.objective && a.x == b.x;
}

}  // namespace

// The samples of a tree whose nodes come in any order: every kStride-th node of a depth and worker, no more than the
// model's share, what earlier searches took left out; no other depth, and none without a start.
TEST(face_stats_sampler) {
  FaceSampler none;
  CHECK(!none.due(5));
  for (int workers : {1, 3, 8}) {
    for (const FaceSampler::Counts& before : {FaceSampler::Counts{}, FaceSampler::Counts{40, 7, 79}}) {
      FaceSampler::Counts taken{};
      for (int w = 0; w < workers; ++w) {
        FaceSampler s;
        s.start(before, workers, w);
        for (int i = 0; i < 400; ++i) {
          for (int depth : {0, 4, 5, 6, 10, 15, 20, 40}) {
            const int k = FaceSampler::kind(depth);
            const bool due = s.due(depth);
            s.branched(depth);
            if (k < 0) {
              CHECK(!due);
            } else if (due) {
              CHECK_EQ(i % FaceSampler::kStride[static_cast<size_t>(k)], 0);
              ++taken[static_cast<size_t>(k)];
            }
          }
        }
      }
      for (size_t k = 0; k < taken.size(); ++k) CHECK_EQ(taken[k] + before[k], FaceSampler::kSamples[k]);
    }
  }
  CHECK_EQ(FaceSampler::kSamples[0] + FaceSampler::kSamples[1] + FaceSampler::kSamples[2], 200);
}

// The trace: the same moves as without it, their counts, and the point within the budget feasible at the same objective.
TEST(face_stats_trace) {
  std::mt19937 rng(1159);
  int moved = 0, cut_short = 0;
  for (int t = 0; t < 300; ++t) {
    const FaceLp p = face_lp(rng);
    DualSimplex a;
    load(a, p);
    if (a.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const double z0 = a.objective();
    DualSimplex b = a;
    DualSimplex::MoveTrace tr;
    tr.budget = 1 + static_cast<long long>(rng() % 2000);
    const long long w0 = b.work();
    const long long plain = a.degenerate_moves(p.is_int, LpOptions{}, 1000);
    CHECK_EQ(b.degenerate_moves(p.is_int, LpOptions{}, 1000, -1, nullptr, &tr), plain);
    CHECK_EQ(b.work() - w0, tr.end.work);
    CHECK(tr.setup <= tr.within.work && tr.within.work <= tr.end.work);
    CHECK_EQ(tr.end.pivots + tr.end.flips, plain);
    const size_t n = p.c.size();
    REQUIRE(tr.within.x.size() == n && tr.end.x.size() == n);
    CHECK(std::equal(tr.end.x.begin(), tr.end.x.end(), b.x()));
    for (const DualSimplex::MoveTrace::Point* q : {&tr.within, &tr.end}) {
      long long swaps = 0;
      for (const auto& row : q->swaps) {
        for (long long v : row) swaps += v;
      }
      CHECK_EQ(swaps, q->pivots);
      double z = 0.0;
      for (size_t j = 0; j < n; ++j) {
        z += p.c[j] * q->x[j];
        CHECK(q->x[j] >= -1e-7 && q->x[j] <= 1.0 + 1e-7);
      }
      CHECK_NEAR(z, z0, 1e-6 * std::max(1.0, std::abs(z0)));
    }
    const long long within = tr.within.pivots + tr.within.flips;
    CHECK(within == 0 || tr.within.work <= tr.budget);
    CHECK(tr.end.work > tr.budget || within == plain);
    REQUIRE(a.solve(LpOptions{}) == LpStatus::Optimal);
    REQUIRE(b.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK(same_lp(a, b));
    moved += plain > 0;
    cut_short += within > 0 && within < plain;
  }
  CHECK(moved > 30);
  CHECK(cut_short > 5);
}

// A sample leaves its LP as it was, bit for bit, and with it what the LP does next; its work is not the thread's.
TEST(face_stats_sample_leaves_the_lp) {
  std::mt19937 rng(1160);
  int moved = 0, fewer = 0;
  for (int t = 0; t < 200; ++t) {
    const FaceLp p = face_lp(rng);
    DualSimplex a;
    load(a, p);
    if (a.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const Index n = a.num_cols();
    DualSimplex twin = a;
    const long long count0 = work::now();
    const FaceSample s = face_sample(a, p.is_int, Tolerances{}, 1000000);
    CHECK_EQ(work::now(), count0);
    CHECK(same_lp(a, twin));
    CHECK(s.zero <= s.nonbasic && s.frac <= s.ints);
    CHECK(s.again == LpStatus::Optimal);
    CHECK_NEAR(s.again_shift, 0.0, 1e-7 * std::max(1.0, std::abs(a.objective())));
    std::vector<Index> fracs;
    for (Index j = 0; j < n; ++j) {
      const double v = a.x()[j];
      if (p.is_int[static_cast<size_t>(j)] && std::abs(v - std::round(v)) > Tolerances{}.integrality) fracs.push_back(j);
    }
    CHECK_EQ(static_cast<int>(fracs.size()), s.frac);
    CHECK_EQ(face_integral(fracs, std::vector<double>(a.x(), a.x() + n), Tolerances{}.integrality), 0);
    moved += s.moves.end.pivots > 0;
    fewer += s.frac_end < s.frac;
    // A branching on each of them: the same solve.
    const Index j = static_cast<Index>(rng() % static_cast<unsigned>(n));
    const double side = rng() % 2 ? 1.0 : 0.0;
    a.set_col_bounds(j, side, side);
    twin.set_col_bounds(j, side, side);
    CHECK(a.solve(LpOptions{}) == twin.solve(LpOptions{}));
    CHECK(same_lp(a, twin));
  }
  CHECK(moved > 30);
  CHECK(fewer > 10);
}

// The search with the switch on is the one without it: status, nodes, LP iterations, LP work, bound and point, with the
// root's cut loop and without it. The samples are there, and none is taken with the switch off or in a sub-MIP.
TEST(face_stats_leaves_the_search) {
  milp_test::ScopedEnv env("MILP_FACE_STATS", nullptr);
  const FaceStatsTotals& tot = face_stats_totals();
  const int models = milp_test::sanitized_count(6, 2);
  for (int k = 0; k < models; ++k) {
    const std::string text = knapsacks(100u + static_cast<unsigned>(k));
    for (const Run& run : {Run{1, false, false}, Run{4, false, false}, Run{4, false, true}, Run{1, true, false}}) {
      env.set("MILP_FACE_STATS", nullptr);
      const long long root0 = tot.root.load(), nodes0 = tot.nodes.load(), moved0 = tot.moved.load();
      const MipResult off = solve(text, run);
      CHECK_EQ(tot.root.load() + tot.nodes.load(), root0 + nodes0);
      env.set("MILP_FACE_STATS", "1");
      const MipResult on = solve(text, run);
      CHECK(same_search(off, on));
      CHECK_EQ(tot.root.load() - root0, run.cuts ? 1LL : 0LL);
      if (run.sub) CHECK_EQ(tot.nodes.load(), nodes0);
      else CHECK(tot.nodes.load() > nodes0 && tot.moved.load() > moved0);
      CHECK_EQ(static_cast<long long>(on.face_samples[0] + on.face_samples[1] + on.face_samples[2]),
               tot.nodes.load() - nodes0);
    }
  }
}
