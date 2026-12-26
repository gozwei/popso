// MILP_NODE_PROBE_STATS (node_probe.hpp, T-1160; off): what probes by propagation alone would find at sampled tree nodes.
// The counts on a model small enough to read; on random boxes the same counts from a second, plain computation, with the
// node's bounds and the counter's copy as they were; the sampling; and in the search: the tree, its LP iterations and the
// point are those of the switch off, and sub-MIPs are left out.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/node_probe.hpp"
#include "milp/search/propagation.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Fracs = std::vector<std::pair<Index, double>>;

// x0 = 0 fails (z >= 1 and z <= 0); y >= 5 at x1 = 0 and y >= 4 at x1 = 1, and the same for the continuous c; x2 = 1
// moves x3, x2 = 0 nothing.
MipProblem fixture() {
  ModelBuilder b;
  for (const char* name : {"x0", "x1", "x2", "x3", "z"}) b.add_col(name, 1.0, 0.0, 1.0, VarType::Binary);
  b.add_col("y", 1.0, 0.0, 10.0, VarType::Integer);
  b.add_col("c", 1.0, 0.0, 10.0, VarType::Continuous);
  int rows = 0;
  const auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& terms) {
    const Index r = b.add_row("r" + std::to_string(rows++), lo, hi);
    for (const auto& [j, a] : terms) b.add_coef(r, j, a);
  };
  row(1.0, kInf, {{0, 1.0}, {4, 1.0}});
  row(0.0, kInf, {{0, 1.0}, {4, -1.0}});
  row(5.0, kInf, {{5, 1.0}, {1, 5.0}});
  row(0.0, kInf, {{5, 1.0}, {1, -4.0}});
  row(5.0, kInf, {{6, 1.0}, {1, 5.0}});
  row(0.0, kInf, {{6, 1.0}, {1, -4.0}});
  row(-kInf, 1.0, {{2, 1.0}, {3, 1.0}});
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  return p;
}

// Rows of a few small coefficients over binaries, integers in [0, 6] and continuous columns in [0, 6].
MipProblem random_model(std::mt19937& rng, int cols, int rows) {
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  for (int j = 0; j < cols; ++j) {
    const int kind = j < cols / 2 ? 0 : draw(0, 2);
    b.add_col("v" + std::to_string(j), static_cast<double>(draw(-3, 3)), 0.0, kind == 0 ? 1.0 : 6.0,
              kind == 0 ? VarType::Binary : kind == 1 ? VarType::Integer : VarType::Continuous);
  }
  for (int i = 0; i < rows; ++i) {
    std::set<int> used;
    while (static_cast<int>(used.size()) < 4) used.insert(draw(0, cols - 1));
    const int rhs = draw(0, 5);
    const Index r = b.add_row("r" + std::to_string(i), i % 3 == 0 ? static_cast<double>(rhs - 4) : -kInf,
                              static_cast<double>(rhs));
    for (int j : used) {
      const int a = draw(1, 4);
      b.add_coef(r, static_cast<Index>(j), static_cast<double>(draw(0, 1) == 0 ? -a : a));
    }
  }
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  return p;
}

// The counts a second time: a new propagator and new copies for every side.
NodeProbeNode plain(const MipProblem& p, const DomainPropagator& like, double cutoff, const std::vector<double>& lb,
                    const std::vector<double>& ub, Fracs fracs, const std::vector<Index>& fixed) {
  const auto go = [&](std::vector<double>& l, std::vector<double>& u, const std::vector<Index>& seeds, long long* work) {
    DomainPropagator d(p);
    d.enable_objective();
    d.set_objective_cutoff(cutoff);
    d.continuous = like.continuous, d.robust = like.robust, d.objective = like.objective;
    std::vector<Index> t;
    const bool ok = d.propagate(l, u, seeds, t);
    if (work) *work += d.last_work;
    return ok;
  };
  NodeProbeNode r;
  fracs.erase(std::remove_if(fracs.begin(), fracs.end(), [&](const auto& c) {
    return !p.is_int[c.first] || lb[c.first] != 0.0 || ub[c.first] != 1.0;
  }), fracs.end());
  std::stable_sort(fracs.begin(), fracs.end(), [](const auto& a, const auto& b) {
    return std::abs(a.second - 0.5) < std::abs(b.second - 0.5);
  });
  if (fracs.size() > 20) fracs.resize(20);
  std::vector<Index> seeds = fixed;
  for (const auto& c : fracs) seeds.push_back(c.first);
  std::vector<double> l0 = lb, u0 = ub;
  if (!go(l0, u0, seeds, nullptr)) {
    r.closed = true;
    return r;
  }
  std::set<std::pair<Index, bool>> bounds;
  for (const auto& c : fracs) {
    const Index j = c.first;
    if (l0[j] == u0[j]) continue;
    ++r.binaries;
    std::vector<double> l[2] = {l0, l0}, u[2] = {u0, u0};
    bool ok[2];
    for (int v = 0; v < 2; ++v) {
      l[v][j] = u[v][j] = v;
      ok[v] = go(l[v], u[v], {j}, &r.work);
      r.sides += !ok[v];
    }
    r.failing += !ok[0] || !ok[1];
    r.closed = r.closed || (!ok[0] && !ok[1]);
    if (!ok[0] || !ok[1]) continue;
    for (Index k = 0; k < p.num_cols(); ++k) {
      if (k == j) continue;
      if (l[0][k] > l0[k] && l[1][k] > l0[k]) bounds.insert({k, false});
      if (u[0][k] < u0[k] && u[1][k] < u0[k]) bounds.insert({k, true});
    }
  }
  r.bounds = static_cast<int>(bounds.size());
  for (const auto& b : bounds) r.int_bounds += p.is_int[b.first] != 0;
  return r;
}

// min w y, a x + y = b in blocks of two rows over nine binaries: trees of some hundred nodes without cuts.
MipProblem blocks(unsigned seed) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  for (int k = 0; k < 3; ++k) {
    const std::string s = std::to_string(k) + "_";
    std::vector<Index> x;
    for (int j = 0; j < 9; ++j) x.push_back(b.add_col("x" + s + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary));
    for (int i = 0; i < 2; ++i) {
      int sum = 0;
      std::vector<int> a;
      for (int j = 0; j < 9; ++j) a.push_back(draw(20, 90)), sum += a.back();
      const double rhs = static_cast<double>(sum * draw(35, 65) / 100);
      const Index r = b.add_row("r" + s + std::to_string(i), rhs, rhs);
      for (int j = 0; j < 9; ++j) b.add_coef(r, x[static_cast<size_t>(j)], static_cast<double>(a[static_cast<size_t>(j)]));
      const std::string t = s + std::to_string(i);
      const double w = static_cast<double>(draw(1, 5));
      b.add_coef(r, b.add_col("p" + t, w, 0.0, 60.0, VarType::Continuous), 1.0);
      b.add_coef(r, b.add_col("m" + t, w, 0.0, 60.0, VarType::Continuous), -1.0);
    }
  }
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  return p;
}

MipResult solve(const MipProblem& q, int threads, bool sub) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.node_limit = 400;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SearchOptions opts;  // the main search's tree: no cuts, no root heuristics
  opts.check_resident = false;
  opts.sub_mip_heuristics = !sub;
  opts.feasibility_jump = false;
  opts.root_heuristics = false;
  opts.root_cuts = false;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

bool same_tree(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations && a.bound == b.bound && a.x == b.x;
}

}  // namespace

TEST(node_probe_fixture) {
  const MipProblem p = fixture();
  DomainPropagator like(p);
  like.robust = true;
  const std::vector<double> lb = p.col_lb, ub = p.col_ub;
  const Fracs fracs = {{0, 0.5}, {1, 0.4}, {2, 0.3}, {5, 0.5}};  // y is no binary
  NodeProbe np(p);
  for (const bool cont : {false, true, false}) {
    like.continuous = cont;
    np.run(like, kInf, lb, ub, fracs, {});
    np.lp_pair(1, false, true);  // a side the propagation does not close
    NodeProbeNode r = np.finish(5, 7, false, 1000000);
    CHECK_EQ(r.binaries, 3);
    CHECK_EQ(r.failing, 1);
    CHECK_EQ(r.sides, 1);
    CHECK_EQ(r.lp_sides, 0);
    CHECK_EQ(r.bounds, cont ? 2 : 1);
    CHECK_EQ(r.int_bounds, 1);
    CHECK(!r.closed && r.gives() && r.counts());
    CHECK(r.work > 0);
    CHECK(lb == p.col_lb && ub == p.col_ub);
    CHECK(np.copy_lb() == lb && np.copy_ub() == ub);  // nothing to propagate at the node itself
  }
  // With y fixed and x0's side closed by an LP probe as well, nothing new is left.
  std::vector<double> l = lb, u = ub;
  l[5] = u[5] = 7.0;
  np.run(like, kInf, l, u, fracs, {});
  np.lp_pair(0, true, false);
  NodeProbeNode r = np.finish(5, 8, false, 1000000);
  CHECK_EQ(r.sides, 1);
  CHECK_EQ(r.lp_sides, 1);
  CHECK_EQ(r.bounds, 0);
  CHECK(!r.gives());
  // Neither does a node count that its LP probes closed, nor one whose LP took less than ten times the probes' Work.
  np.run(like, kInf, lb, ub, fracs, {});
  CHECK(!np.finish(5, 9, true, 1000000).gives());
  np.run(like, kInf, lb, ub, fracs, {});
  r = np.finish(5, 10, false, 0);
  r.lp_work = 10 * r.work;
  CHECK(r.gives() && !r.counts());
  r.lp_work += 1;
  CHECK(r.counts());
  // A column fixed after the node's propagation: what follows from it is where the probes start, and no find of theirs.
  l = lb, u = ub;
  u[1] = 0.0;
  np.run(like, kInf, l, u, {{0, 0.5}, {2, 0.3}}, {1});
  r = np.finish(5, 11, false, 1000000);
  CHECK_EQ(r.bounds, 0);
  CHECK_EQ(np.copy_lb()[5], 5.0);
  CHECK_EQ(l[5], 0.0);
}

// Random boxes, one counter for all nodes of a model: the counts of the plain computation, the node's bounds untouched,
// the copy back at the bounds its probes started from.
TEST(node_probe_plain) {
  std::mt19937 rng(1160);
  int wrong = 0, moved = 0;
  long long sides = 0, bounds = 0, closed = 0, more = 0;
  const int models = 150;  // in a sanitizer build too (under 1 s): the first 7 do not reach every case counted below
  for (int k = 0; k < models; ++k) {
    const MipProblem p = random_model(rng, 60, 45);
    DomainPropagator like(p);
    like.enable_objective();
    like.robust = true;
    NodeProbe np(p);
    for (int node = 0; node < 6; ++node) {
      like.continuous = rng() % 2 == 0;
      std::vector<double> lb = p.col_lb, ub = p.col_ub;
      std::vector<Index> fixed;
      for (int d = 0; d < node; ++d) {
        const Index j = static_cast<Index>(rng() % 30);
        lb[j] = ub[j] = static_cast<double>(rng() % 2);
        fixed.push_back(j);
      }
      Fracs fracs;
      for (Index j = 0; j < p.num_cols(); ++j) {
        if (p.is_int[j] && rng() % 4 != 0) fracs.emplace_back(j, static_cast<double>(1 + rng() % 15) / 16.0);
      }
      const double cutoff = rng() % 2 == 0 ? kInf : 10.0;
      const std::vector<double> lb0 = lb, ub0 = ub;
      np.run(like, cutoff, lb, ub, fracs, fixed);
      const NodeProbeNode r = np.finish(5, node, false, 0), q = plain(p, like, cutoff, lb0, ub0, fracs, fixed);
      wrong += r.binaries != q.binaries || r.failing != q.failing || r.sides != q.sides || r.bounds != q.bounds ||
               r.int_bounds != q.int_bounds || r.closed != q.closed || r.work != q.work;
      moved += lb != lb0 || ub != ub0 || np.copy_lb() != np.base_lb() || np.copy_ub() != np.base_ub();
      sides += r.sides, bounds += r.bounds, closed += r.closed, more += r.binaries == 20;
    }
  }
  CHECK_EQ(wrong, 0);
  CHECK_EQ(moved, 0);
  CHECK(sides > 0 && bounds > 0 && closed > 0 && more > 0);
}

// Every node at depth 5, every fourth at 10 and 20, none elsewhere; the workers' shares add up to 200 at most.
TEST(node_probe_sampling) {
  const MipProblem p = fixture();
  for (const int workers : {1, 8}) {
    int all = 0;
    for (int t = 0; t < workers; ++t) {
      NodeProbe np(p);
      int n5 = 0, n10 = 0, n20 = 0;
      for (int k = 0; k < 4; ++k) n5 += np.take(5, workers), n10 += np.take(10, workers), n20 += np.take(20, workers);
      CHECK_EQ(n5, 4);
      CHECK_EQ(n10, 1);
      CHECK_EQ(n20, 1);
      CHECK(!np.take(4, workers) && !np.take(6, workers) && !np.take(0, workers) && !np.take(40, workers));
      for (int k = 0; k < 2000; ++k) n5 += np.take(5, workers), n10 += np.take(10, workers), n20 += np.take(20, workers);
      all += n5 + n10 + n20;
    }
    CHECK_EQ(all, 200);
  }
}

// The deterministic tree with the switch on is the one with it off, at one and at four threads; the same nodes are
// sampled again; a sub-MIP samples none.
TEST(node_probe_trees) {
  milp_test::ScopedEnv env("MILP_NODE_PROBE_STATS", nullptr);
  NodeProbeTotals& t = node_probe_totals();
  const int models = milp_test::sanitized_count(8, 2);
  int differs = 0, sub_differs = 0;
  long long seen = 0;
  for (int k = 0; k < models; ++k) {
    const MipProblem p = blocks(1160u + static_cast<unsigned>(k));
    for (const int threads : {1, 4}) {
      env.set("MILP_NODE_PROBE_STATS", nullptr);
      long long n0 = t.nodes;
      const MipResult off = solve(p, threads, false), sub_off = solve(p, threads, true);
      CHECK_EQ(t.nodes - n0, 0LL);
      env.set("MILP_NODE_PROBE_STATS", "1");
      long long got[2][3];
      for (auto& g : got) {
        const long long n = t.nodes, s = t.sides, b = t.bounds;
        differs += !same_tree(off, solve(p, threads, false));
        g[0] = t.nodes - n, g[1] = t.sides - s, g[2] = t.bounds - b;
      }
      CHECK(got[0][0] == got[1][0] && got[0][1] == got[1][1] && got[0][2] == got[1][2]);
      seen += got[0][0];
      n0 = t.nodes;
      sub_differs += !same_tree(sub_off, solve(p, threads, true));
      CHECK_EQ(t.nodes - n0, 0LL);
    }
  }
  CHECK_EQ(differs, 0);
  CHECK_EQ(sub_differs, 0);
  CHECK(seen > 0);
}
