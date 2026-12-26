// MILP_LOCALCUT_STATS (localcut_stats.hpp, T-1165; off): what the separators find with a node's own bounds against the
// global ones. Which nodes are sampled; a node whose bound gives a cut that the global bounds do not; on random boxes, by
// enumeration, the cuts of the global arms hold at every point of the model and the node's at every point of its box; a
// sample leaves the LP it reads, that LP's later solves and the thread's work count as they were; a search with the
// switch on is the search without it, and sub-MIPs are left out.

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/localcut_stats.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

void load(DualSimplex& lp, const MipProblem& p) { lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub); }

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

// Rows of small coefficients over kBin binaries, an integer in [0, 4] and a continuous column in [0, 6].
constexpr Index kBin = 7, kInt = kBin, kCont = kBin + 1;

MipProblem random_model(std::mt19937& rng) {
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  for (Index j = 0; j < kBin; ++j) {
    b.add_col("b" + std::to_string(j), static_cast<double>(-draw(1, 9)), 0.0, 1.0, VarType::Binary);
  }
  b.add_col("i", static_cast<double>(-draw(1, 9)), 0.0, 4.0, VarType::Integer);
  b.add_col("c", static_cast<double>(-draw(1, 5)), 0.0, 6.0, VarType::Continuous);
  const int rows = draw(2, 5);
  for (int i = 0; i < rows; ++i) {
    int sum = 0;
    std::vector<std::pair<Index, int>> terms;
    for (Index j = 0; j <= kCont; ++j) {
      if (draw(0, 99) >= 60) continue;
      const int a = draw(0, 4) == 0 ? -draw(1, 9) : draw(1, 12);
      terms.emplace_back(j, a);
      if (a > 0) sum += a * (j < kBin ? 1 : 3);
    }
    const Index r = b.add_row("r" + std::to_string(i), -kInf, static_cast<double>(sum * draw(35, 70) / 100));
    for (const auto& [j, a] : terms) b.add_coef(r, j, static_cast<double>(a));
  }
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  return p;
}

// The points of p with its integers in [lb, ub]: for each value of the integers the ends of what the rows leave to the
// continuous column.
std::vector<std::vector<double>> points(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub) {
  std::vector<std::vector<double>> all;
  std::vector<double> x = lb;
  while (true) {
    std::vector<double> act(static_cast<size_t>(p.num_rows()), 0.0), of_c = act;
    for (Index j = 0; j <= kCont; ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const size_t i = static_cast<size_t>(p.A.index[static_cast<size_t>(k)]);
        const double a = p.A.value[static_cast<size_t>(k)];
        if (j == kCont) of_c[i] += a;
        else act[i] += a * x[static_cast<size_t>(j)];
      }
    }
    double lo = lb[static_cast<size_t>(kCont)], hi = ub[static_cast<size_t>(kCont)];
    for (size_t i = 0; i < act.size(); ++i) {
      const double room = p.row_ub[i] - act[i];
      if (of_c[i] > 0.0) hi = std::min(hi, room / of_c[i]);
      else if (of_c[i] < 0.0) lo = std::max(lo, room / of_c[i]);
      else if (room < 0.0) hi = lo - 1.0;
    }
    if (lo <= hi) {
      for (const double c : {lo, hi}) x[static_cast<size_t>(kCont)] = c, all.push_back(x);
    }
    size_t j = 0;
    while (j <= static_cast<size_t>(kInt) && x[j] >= ub[j]) x[j] = lb[j], ++j;
    if (j > static_cast<size_t>(kInt)) return all;
    x[j] += 1.0;
  }
}

int violated(const std::vector<Cut>& rows, const std::vector<std::vector<double>>& points) {
  int bad = 0;
  for (const Cut& c : rows) {
    for (const std::vector<double>& x : points) bad += c.activity(x.data()) > c.rhs + 1e-6 * std::max(1.0, std::abs(c.rhs));
  }
  return bad;
}

// min sum of the misses of three equality knapsacks over the same binaries, which cost nothing: trees without a cutoff
// that closes much.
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
  bool sub = false;   // as a sub-MIP
  bool cuts = false;  // the root's cut loop: cut rows and probing's cut data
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

// Every kStride-th node of a depth and worker, no more than the model's share, what earlier searches took left out; no
// other depth, and none without a start.
TEST(localcut_stats_sampler) {
  LocalCutSampler none;
  CHECK(!none.take(5));
  int total = 0;
  for (const int k : LocalCutSampler::kSamples) total += k;
  CHECK_EQ(total, 200);
  for (int workers : {1, 3, 8}) {
    for (const LocalCutSampler::Counts& before : {LocalCutSampler::Counts{}, LocalCutSampler::Counts{32, 7, 55, 60}}) {
      LocalCutSampler::Counts taken{};
      for (int w = 0; w < workers; ++w) {
        LocalCutSampler s;
        s.start(before, workers, w);
        for (int i = 0; i < 400; ++i) {
          for (int depth : {0, 4, 5, 6, 10, 15, 20, 39, 40, 41}) {
            const int k = LocalCutSampler::kind(depth);
            const bool due = s.take(depth);
            if (k < 0) {
              CHECK(!due);
            } else if (due) {
              CHECK_EQ(i % LocalCutSampler::kStride[static_cast<size_t>(k)], 0);
              ++taken[static_cast<size_t>(k)];
            }
          }
        }
      }
      for (size_t k = 0; k < taken.size(); ++k) CHECK_EQ(taken[k] + before[k], std::max(before[k], LocalCutSampler::kSamples[k]));
    }
  }
}

// x <= 10 y at a node with x <= 3: x <= 3 y holds there and nowhere else, and takes the node's bound from -1.5 to 0. The
// global arms have no cut: the row is tight, and the tableau row rests on the node's bound.
TEST(localcut_stats_node_bound) {
  ModelBuilder b;
  b.add_col("x", -1.0, 0.0, 10.0, VarType::Continuous);
  b.add_col("y", 5.0, 0.0, 1.0, VarType::Binary);
  const Index r = b.add_row("link", -kInf, 0.0);
  b.add_coef(r, 0, 1.0);
  b.add_coef(r, 1, -10.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  CutData data;
  data.build(p);
  DualSimplex lp;
  load(lp, p);
  lp.set_col_bounds(0, 0.0, 3.0);
  REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(lp.objective(), -1.5, 1e-9);
  LpOptions opt;
  for (const double cutoff : {kInf, -0.5}) {
    opt.objective_cutoff = cutoff;
    const LocalCutSample s = localcut_sample(p, data, p.col_lb, p.col_ub, lp, opt, 77);
    CHECK_EQ(s.tight, 1);
    CHECK_EQ(s.lp_work, 77);
    CHECK(!s.stopped);
    for (const LocalCutArm* a : {&s.global, &s.tableau}) {
      CHECK(a->rows.empty() && !a->closed);
      CHECK_EQ(a->objective, lp.objective());
    }
    REQUIRE(!s.local.rows.empty());
    CHECK(s.local.rows[0].efficacy > 0.1);
    CHECK(s.local.sep_work() > 0 && s.local.lp_work > 0);
    CHECK_EQ(s.local.closed, cutoff == -0.5);
    if (cutoff == kInf) CHECK_NEAR(s.local.objective, 0.0, 1e-7);
    const std::string line = s.line(1.0, 0.0);
    CHECK(line.find("z=-1.5 ") == 0 && line.find(" lpwork=77 tight=1 stopped=0 | G ") != std::string::npos);
    CHECK(line.find(" | T ") < line.find(" | L ") && line.find(" | L ") != std::string::npos);
  }
}

// Random boxes within random models: what each arm's cuts may cut off, and what a sample leaves behind.
TEST(localcut_stats_sample) {
  std::mt19937 rng(1165);
  int globals = 0, locals = 0, only_local = 0, tighter = 0, cut_model = 0;
  const int models = milp_test::sanitized_count(400, 8);
  for (int t = 0; t < models; ++t) {
    const MipProblem p = random_model(rng);
    CutData data;
    data.build(p);
    DualSimplex a;
    load(a, p);
    if (a.solve(LpOptions{}) != LpStatus::Optimal) continue;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    for (int k = 0; k < 3; ++k) {
      const size_t j = rng() % static_cast<size_t>(kCont + 1);
      const double mid = p.is_int[j] ? std::floor(0.5 * (lb[j] + ub[j])) : 0.5 * (lb[j] + ub[j]);
      if (rng() % 3 == 0) lb[j] = p.is_int[j] ? std::min(mid + 1.0, ub[j]) : mid;
      else ub[j] = mid;
      a.set_col_bounds(static_cast<Index>(j), lb[j], ub[j]);
    }
    if (a.solve(LpOptions{}) != LpStatus::Optimal) continue;
    DualSimplex twin = a;
    const long long count0 = work::now();
    const LocalCutSample s = localcut_sample(p, data, p.col_lb, p.col_ub, a, LpOptions{}, a.work());
    CHECK_EQ(work::now(), count0);
    CHECK(same_lp(a, twin));
    const auto everywhere = points(p, p.col_lb, p.col_ub), here = points(p, lb, ub);
    CHECK_EQ(violated(s.global.rows, everywhere), 0);
    CHECK_EQ(violated(s.tableau.rows, everywhere), 0);
    CHECK_EQ(violated(s.local.rows, here), 0);
    cut_model += violated(s.local.rows, everywhere) > 0;
    for (const LocalCutArm* arm : {&s.global, &s.tableau, &s.local}) {
      int chosen = 0;
      for (const LocalCutArm::Found& f : arm->found) {
        CHECK(f.chosen <= f.cuts && f.binding <= f.chosen && (f.cuts > 0) == (f.efficacy > 0.0));
        chosen += f.chosen;
      }
      CHECK_EQ(chosen, static_cast<int>(arm->rows.size()));
      CHECK(chosen <= 20);
      CHECK(arm->closed || arm->objective >= a.objective() - 1e-7 * std::max(1.0, std::abs(a.objective())));
      CHECK(!arm->closed || here.empty());  // no cutoff: an arm is closed only where the box has no point
    }
    globals += !s.global.rows.empty();
    locals += !s.local.rows.empty();
    only_local += s.global.rows.empty() && !s.local.rows.empty();
    tighter += s.local.closed || s.local.objective > s.global.objective + 1e-6;
    // A branching: the same solve.
    const Index j = static_cast<Index>(rng() % static_cast<unsigned>(kBin));
    const double side = rng() % 2 ? 1.0 : 0.0;
    a.set_col_bounds(j, side, side);
    twin.set_col_bounds(j, side, side);
    CHECK(a.solve(LpOptions{}) == twin.solve(LpOptions{}));
    CHECK(same_lp(a, twin));
  }
  if (models >= 400) {
    CHECK(globals > 50 && locals > 50);
    CHECK(only_local > 0 && tighter > 20);
    CHECK(cut_model > 20);  // cuts of the node alone, which the global arms must not have
  }
}

// The search with the switch on is the one without it: status, nodes, LP iterations, LP work, bound and point, with the
// root's cut loop and without it. The samples are there, and none is taken with the switch off or in a sub-MIP.
TEST(localcut_stats_leaves_the_search) {
  milp_test::ScopedEnv env("MILP_LOCALCUT_STATS", nullptr);
  const LocalCutTotals& tot = localcut_totals();
  const int models = milp_test::sanitized_count(4, 2);
  long long cuts = 0;
  for (int k = 0; k < models; ++k) {
    const std::string text = knapsacks(200u + static_cast<unsigned>(k));
    for (const Run& run : {Run{1, false, false}, Run{4, false, false}, Run{4, false, true}, Run{1, true, false}}) {
      env.set("MILP_LOCALCUT_STATS", nullptr);
      const long long samples0 = tot.samples.load(), cuts0 = tot.local_cuts.load();
      const MipResult off = solve(text, run);
      CHECK_EQ(tot.samples.load(), samples0);
      env.set("MILP_LOCALCUT_STATS", "1");
      const MipResult on = solve(text, run);
      CHECK(same_search(off, on));
      const long long samples = tot.samples.load() - samples0;
      CHECK_EQ(samples > 0, !run.sub);
      CHECK(samples <= 200);
      long long told = 0;
      for (const int c : on.localcut_samples) told += c;
      CHECK_EQ(told, samples);
      cuts += tot.local_cuts.load() - cuts0;
    }
  }
  CHECK(cuts > 0);
}
