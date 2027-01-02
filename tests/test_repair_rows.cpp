// MILP_REPAIR_ROWS (T-1370; 3 since T-1422; solver/postsolve.hpp): the rows of the problem before presolve that the point
// of the reduced problem's LP misses are added to that LP, before the LP over the whole problem is tried. What presolve
// carries into a long row's side is imitated: the check is asked about the presolved problem with some sides moved by
// 6e-6, so that every point of the reduced problem's LP misses those rows by that much, whatever the platform's rounding.
// The whole solves are of two small models whose rows' terms of 1e14 and more do it by themselves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kMove = 6e-6;

SolverParams test_params(int threads, bool det, double time_limit) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = threads;
  params.deterministic = det;
  params.time_limit = time_limit;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  return params;
}

RepairRowsCounts since(const RepairRowsCounts& a) {
  RepairRowsCounts c = repair_rows_counts();
  c.tried -= a.tried, c.held -= a.held, c.left -= a.left, c.lps -= a.lps, c.work -= a.work;
  return c;
}

bool same(const RepairRowsCounts& a, const RepairRowsCounts& b) {
  return a.tried == b.tried && a.held == b.held && a.left == b.left && a.lps == b.lps && a.work == b.work;
}

void print(const char* what, const RepairRowsCounts& c) {
  std::printf("  %s: %lld tried, %lld held, %lld left, %lld LPs, work %lld\n", what, c.tried, c.held, c.left, c.lps, c.work);
}

// Presolve with nothing but the substitution of the free columns: u and v below.
PresolveOptions few_steps() {
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.parallel_cols = o.dominated_cols = false;
  o.dual_fixing = o.dual_aggregation = o.aggregation = o.probing = o.sparsify = o.merge_items = false;
  o.substitution_fill = 10000;
  return o;
}

// What the check is asked about: p0 is presolved, p is the problem that the answer has to hold.
struct Asking {
  MipProblem p0, p;
  Presolver pre;
  Index z = 0;                // an integer column
  std::vector<double> start;  // a point for the check, z = 1 and the continuous columns at 0: they do not matter

  void presolve(const PresolveOptions& o) {
    REQUIRE(pre.run(p0, o, Logger(0)) == PresolveStatus::Reduced);
    std::vector<double> at(static_cast<size_t>(p0.num_cols()), 0.0);
    at[static_cast<size_t>(z)] = 1.0;
    start = pre.crush(at);
  }
};

// `rows` long rows, each over 40 columns of its own in [0, 10] and the integer z, the first over the free columns u and v
// as well, which presolve substitutes:
//   sum_j a_j x_rj (+ 3 u - v) + 2 z >= 100 + r  (or = that), u = 1 + x_00 + 2 x_01, v = 2 u + x_02,
// and one row over every x_rj, which is never tight: a column in one equation alone would be taken out with it.
// `extra` (optional) adds to the model before it is read. p0 is presolved; p is p0 with the long rows' sides up by kMove.
struct LongRows : Asking {
  Index first = 0;  // the first long row
  Index u = 0, v = 0;

  explicit LongRows(int rows, bool equation = false, const PresolveOptions& o = few_steps(),
                    const std::function<void(ModelBuilder&, Index)>& extra = {}) {
    ModelBuilder b;
    z = b.add_col("z", 5.0, 0.0, 3.0, VarType::Integer);
    u = b.add_col("u", 0.0, -kInf, kInf);
    v = b.add_col("v", 0.0, -kInf, kInf);
    const Index x = v + 1;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < 40; ++j) {
        b.add_col("x" + std::to_string(r) + "_" + std::to_string(j), 1.0 + 0.0137 * j + 0.31 * r, 0.0, 10.0);
      }
    }
    const Index def_u = b.add_row("def_u", 1.0, 1.0), def_v = b.add_row("def_v", 0.0, 0.0);
    b.add_coef(def_u, u, 1.0), b.add_coef(def_u, x, -1.0), b.add_coef(def_u, x + 1, -2.0);
    b.add_coef(def_v, v, 1.0), b.add_coef(def_v, u, -2.0), b.add_coef(def_v, x + 2, -1.0);
    first = def_v + 1;
    for (int r = 0; r < rows; ++r) {
      const Index i = b.add_row("long" + std::to_string(r), 100.0 + r, equation ? 100.0 + r : kInf);
      for (int j = 0; j < 40; ++j) b.add_coef(i, x + 40 * r + j, 1.0 + 0.125 * ((3 * j) % 7));
      if (r == 0) b.add_coef(i, u, 3.0), b.add_coef(i, v, -1.0);
      b.add_coef(i, z, 2.0);
    }
    const Index all = b.add_row("all", -kInf, 390.0 * rows);
    for (Index j = 0; j < 40 * rows; ++j) b.add_coef(all, x + j, 1.0);
    if (extra) extra(b, first);
    REQUIRE(MipProblem::from_model(b.build(), &p0));
    p = p0;
    for (int r = 0; r < rows; ++r) {
      const size_t i = static_cast<size_t>(first + r);
      p.row_lb[i] += kMove;
      if (equation) p.row_ub[i] += kMove;
    }
    presolve(o);
  }
};

struct Asked {
  bool yes = false;
  KeptPoint held;
  RepairRowsCounts counts;
};

// One question to a new check, with `rounds` as the switch.
void ask(const Asking& m, const char* rounds, Asked* a, double time_limit = 60.0) {
  const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", rounds);
  const Timer timer;
  const SolverParams params = test_params(1, false, time_limit);
  const auto check = incumbent_check(m.p, m.pre, params, timer, {}, &a->held);
  const RepairRowsCounts before = repair_rows_counts();
  a->yes = check(m.start, 1e6, nullptr);
  a->counts = since(before);
}

// As a model: x0 is free, x2's coefficient in the equation is 2^52, and the optimum -4490 has x1 = 2^52 * 898.
Model far_out() {
  return read_mps_string(
      "NAME far_out\nROWS\n N OBJ\n E R0\n G R1\n L R2\nCOLUMNS\n"
      " X0 R1 1.0\n X0 R2 -1.0\n X1 R0 1.0\n X1 R1 -1.0\n X1 R2 1.0\n X2 OBJ -5.0\n X2 R0 -4503599627370496.0\n X2 R1 3.0\n"
      "RHS\n b R2 3.0\nBOUNDS\n MI b X0\n PL b X0\n UP b X2 898.0\nENDATA\n");
}

// T-1316's items/3b-case.mps. x1 is free, and a repaired point can lie far out: on arm64 the first does, where terms of
// 1e14 hide a miss of 0.016 from the plain sums; with gcc on x86-64 the rounding is another one. The optimum is x0 = 4,
// objective -12.
Model hidden_miss() {
  return read_mps_string(
      "NAME hidden_miss\nROWS\n N OBJ\n L R0\n E R1\n L R2\n L R3\n E R4\nCOLUMNS\n"
      " X0 OBJ -3.0\n X0 R0 -1048576.0\n X0 R1 1.0\n X1 R0 64.0\n X1 R3 8192.0\n X2 R1 1.0\n X2 R2 -1.0\n"
      " X3 R3 -16.0\n X3 R4 -3145728.0\n X4 R1 -1.0\n X4 R2 1.0\n X4 R4 1.0\n"
      "RHS\n b R2 4.0\nBOUNDS\n MI b X1\n PL b X1\nENDATA\n");
}

}  // namespace

TEST(repair_rows_switch) {
  const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", nullptr);
  CHECK(repair_rows() == 3);  // the default since T-1422
  for (const auto& [text, value] :
       std::vector<std::pair<const char*, int>>{{"2", 2}, {"0", 0}, {"-1", 0}, {"99", 20}, {"", 3}}) {
    const milp_test::ScopedEnv set("MILP_REPAIR_ROWS", text);
    CHECK(repair_rows() == value);
  }
}

// How a row before presolve moves with the reduced problem's point is what fold_row says, through columns that were
// substituted, one of them into the other's equation, and one that was fixed.
TEST(repair_rows_fold_row) {
  PresolveOptions o = few_steps();
  o.bound_tightening = true;
  Index gone = -1;
  const LongRows m(2, false, o, [&](ModelBuilder& b, Index first) {
    gone = b.add_col("gone", 1.0, 4.0, 4.0);
    b.add_coef(first, gone, 0.5);
  });
  const MipProblem& q = m.pre.reduced();
  REQUIRE(q.num_cols() == m.p0.num_cols() - 3);  // u, v and `gone`
  std::mt19937 rng(1370);
  const auto draw = [&](double lo, double hi) { return lo + (hi - lo) * (rng() / 4294967296.0); };
  for (int t = 0; t < 40; ++t) {
    std::vector<double> g(static_cast<size_t>(m.p0.num_cols()));
    for (double& a : g) a = rng() % 3 ? draw(-5.0, 5.0) : 0.0;
    g[static_cast<size_t>(m.u)] = draw(1.0, 5.0), g[static_cast<size_t>(m.v)] = draw(1.0, 5.0);
    g[static_cast<size_t>(gone)] = 1.0;
    std::vector<double> used = g, r;
    const long long work = work::now();
    REQUIRE(m.pre.fold_row(used, &r));
    CHECK(work::now() > work);
    REQUIRE(static_cast<Index>(r.size()) == q.num_cols());
    std::vector<double> z1(r.size()), z2(r.size());
    for (size_t k = 0; k < r.size(); ++k) z1[k] = draw(0.0, 3.0), z2[k] = draw(0.0, 3.0);
    const std::vector<double> x1 = m.pre.postsolve(z1), x2 = m.pre.postsolve(z2);
    double before = 0.0, after = 0.0;
    for (size_t j = 0; j < g.size(); ++j) before += g[j] * (x1[j] - x2[j]);
    for (size_t k = 0; k < r.size(); ++k) after += r[k] * (z1[k] - z2[k]);
    CHECK_NEAR(before, after, 1e-9);
  }
}

// One long row, then the most rows that are taken: one LP, whose point holds p. Without the switch the LP over p gives
// the same answer. An equation is another matter: the reduced problem's LP holds it already, at presolve's side, and has
// no point with the moved one beside it; the LP over p follows as without the switch.
TEST(repair_rows_missed_rows_join_the_lp) {
  struct Case {
    int rows;
    bool equation;
  };
  for (const auto& [rows, equation] : {Case{1, false}, Case{8, false}, Case{1, true}}) {
    const LongRows m(rows, equation);
    CHECK_EQ(m.pre.reduced().num_cols(), m.p0.num_cols() - 2);
    Asked off, on;
    ask(m, "0", &off);
    ask(m, "3", &on);
    bool ok = CHECK(off.yes) && CHECK(same(off.counts, RepairRowsCounts{}));
    ok = CHECK(on.yes && on.counts.tried == 1 && on.counts.held == (equation ? 0 : 1) && on.counts.left == 0 &&
               on.counts.lps == 1) && ok;
    ok = CHECK(on.counts.work > 0) && CHECK_NEAR(on.held.objective, off.held.objective, 1e-4) && ok;
    REQUIRE(!on.held.x.empty());
    ok = CHECK(m.p.max_violation(on.held.x) <= 1e-6) && CHECK(on.held.x[static_cast<size_t>(m.z)] == 1.0) && ok;
    if (!ok) {
      print("on", on.counts);
      std::printf("  %d rows, equation %d, %d of %d columns left: objective %.12g, without the switch %.12g\n", rows,
                  equation, m.pre.reduced().num_cols(), m.p0.num_cols(), on.held.objective, off.held.objective);
    }
  }
}

// Of a merged pair of columns the row over the reduced problem has one coefficient.
TEST(repair_rows_merged_pair) {
  PresolveOptions o = few_steps();
  o.parallel_cols = true;
  Index a = -1;
  const LongRows m(1, false, o, [&](ModelBuilder& b, Index first) {
    a = b.add_col("a", 0.25, 0.0, 8.0);
    b.add_col("b", 0.25, 0.0, 9.0);
    b.add_coef(first, a, 1.5), b.add_coef(first, a + 1, 1.5);
  });
  REQUIRE(m.pre.stats().parallel_cols == 1);
  Asked on;
  ask(m, "3", &on);
  CHECK(on.yes && on.counts.tried == 1 && on.counts.held == 1 && on.counts.lps == 1);
  REQUIRE(!on.held.x.empty());
  CHECK(m.p.max_violation(on.held.x) <= 1e-6);
  // A point between the pair's bounds: the cheapest columns, both at their upper bounds.
  CHECK_NEAR(on.held.x[static_cast<size_t>(a)] + on.held.x[static_cast<size_t>(a) + 1], 17.0, 1e-6);
}

// Today's path, without an LP: more than 8 missed rows, and items merged in presolve.
TEST(repair_rows_left_to_the_lp_over_the_problem) {
  const LongRows many(9);
  PresolveOptions o = few_steps();
  o.merge_items = true;
  LongRows items(1, false, o, [](ModelBuilder& b, Index) {
    // Six items over three bins of 4, at different costs per bin.
    const Index y = b.add_col("y0", 1.0, 0.0, 1.0, VarType::Integer);
    for (int k = 1; k < 18; ++k) b.add_col("y" + std::to_string(k), 1.0 + k % 3, 0.0, 1.0, VarType::Integer);
    Index bin[3];
    for (Index& i : bin) i = b.add_row("bin", -kInf, 4.0);
    for (int k = 0; k < 6; ++k) {
      const Index i = b.add_row("item", 1.0, 1.0);
      for (int s = 0; s < 3; ++s) b.add_coef(i, y + 3 * k + s, 1.0), b.add_coef(bin[s], y + 3 * k + s, 1.0);
    }
  });
  REQUIRE(items.pre.stats().merged_items > 0);
  std::vector<double> g(static_cast<size_t>(items.p0.num_cols()), 1.0), r;
  CHECK(!items.pre.fold_row(g, &r));
  // The point asked for has four items in the first bin and two in the second.
  std::vector<double> x(static_cast<size_t>(items.p0.num_cols()), 0.0);
  x[static_cast<size_t>(items.z)] = 1.0;
  for (size_t k = 0; k < 6; ++k) x[x.size() - 18 + 3 * k + (k < 4 ? 0 : 1)] = 1.0;
  items.start = items.pre.crush(x);
  for (const LongRows* m : {&many, static_cast<const LongRows*>(&items)}) {
    Asked on;
    ask(*m, "3", &on);
    const bool ok = CHECK(on.yes) && CHECK(on.counts.left == 1 && on.counts.tried == 0 && on.counts.lps == 0);
    if (!ok) print(m == &many ? "9 rows" : "items", on.counts);
    REQUIRE(!on.held.x.empty());
    CHECK(m->p.max_violation(on.held.x) <= 1e-6);
  }
}

// No round starts past the time limit or interrupted.
TEST(repair_rows_limits) {
  const LongRows m(1);
  {
    Asked late;
    ask(m, "3", &late, 0.0);
    if (!(CHECK(late.counts.tried == 0 && late.counts.lps == 0 && late.counts.held == 0))) print("time limit 0", late.counts);
  }
  std::atomic<bool> stop{true};
  const InterruptScope interrupt(&stop);
  Asked cut;
  ask(m, "3", &cut);
  if (!(CHECK(!cut.yes) && CHECK(cut.counts.tried == 0 && cut.counts.lps == 0))) print("interrupted", cut.counts);
}

// Nor at the solve's work limit (MILP_ORIG_LP_WORK, T-1372; the thread's work::LimitScope), and the repair's LPs stop
// there. The check under limits up to its own work: it goes no further than without one, and ends with that run's answer
// and point or with no verdict, nothing kept. Some of the limits fall inside a repair's LP.
TEST(repair_rows_obey_the_work_limit) {
  const LongRows m(1);
  const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", "3");
  const Timer timer;
  const SolverParams params = test_params(1, true, 60.0);
  struct Call {
    bool yes = false;
    KeptPoint held;
    RepairRowsCounts counts;
    long long work = 0, stopped = 0;
  };
  const auto call = [&](long long left, Call* c) {
    const auto check = incumbent_check(m.p, m.pre, params, timer, {}, &c->held);
    const RepairRowsCounts before = repair_rows_counts();
    const long long w = work::now(), stopped = orig_lp_stopped();
    const work::LimitScope limit(left >= 0 ? w + left : -1);
    c->yes = check(m.start, 1e6, nullptr);
    c->work = work::now() - w, c->counts = since(before), c->stopped = orig_lp_stopped() - stopped;
  };
  Call base;
  call(-1, &base);
  REQUIRE(base.yes && base.counts.held == 1 && base.work > 20);
  int in_repair = 0;
  const long long step = std::max(1LL, base.work / 500);
  for (long long left = 0; left <= base.work + step; left += step) {
    Call c;
    call(left, &c);
    bool ok = CHECK(c.work <= base.work) && CHECK(c.counts.lps <= base.counts.lps);
    if (left > base.work) ok = CHECK(c.yes) && ok;
    if (c.yes) {
      ok = CHECK(c.work == base.work && c.held.x == base.held.x) && ok;
    } else {
      ok = CHECK(c.held.x.empty() && c.held.refused_objective == kInf && c.counts.held == 0) && CHECK(c.work >= left) && ok;
      if (c.counts.lps > 0 && c.stopped > 0) ++in_repair;
    }
    if (!ok) {
      std::printf("  %lld of %lld units left: %d, %lld used\n", left, base.work, c.yes ? 1 : 0, c.work);
      print("under the limit", c.counts);
      break;
    }
  }
  if (!CHECK(in_repair > 0)) print("no limit fell inside the repair's LP; without a limit", base.counts);
}

// The answer is kept with the repair's Work and counts: they count again whenever the same integers are asked for, so
// that it does not matter which thread asked first.
TEST(repair_rows_kept_answer_counts_again) {
  const LongRows m(1);
  const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", "3");
  const Timer timer;
  const SolverParams params = test_params(1, false, 60.0);
  KeptPoint held;
  const auto check = incumbent_check(m.p, m.pre, params, timer, {}, &held);
  RepairRowsCounts counts[2];
  long long work[2];
  for (int again = 0; again < 2; ++again) {
    const RepairRowsCounts before = repair_rows_counts();
    const long long w = work::now();
    CHECK(check(m.start, 1e6, nullptr));
    work[again] = work::now() - w, counts[again] = since(before);
  }
  const bool ok = CHECK(work[0] == work[1]) && CHECK(same(counts[0], counts[1])) && CHECK(counts[0].held == 1) &&
                  CHECK(work[0] > counts[0].work);
  if (!ok) {
    print("first", counts[0]), print("again", counts[1]);
    std::printf("  work of the check %lld, again %lld\n", work[0], work[1]);
  }
}

// A deterministic search with 4 threads whose points are all repaired: two runs count the same, and end at the optimum
// that the check gives without the switch.
TEST(repair_rows_deterministic_search) {
  const LongRows m(1, false, few_steps(), [](ModelBuilder& b, Index first) {
    std::mt19937 rng(13701);
    Index knapsack[3];
    for (Index& i : knapsack) i = b.add_row("knapsack", -kInf, 200.0);
    for (int j = 0; j < 25; ++j) {
      const double cost = -static_cast<double>(20 + rng() % 40);
      const Index y = b.add_col("y" + std::to_string(j), cost, 0.0, 1.0, VarType::Integer);
      for (const Index i : knapsack) b.add_coef(i, y, static_cast<double>(10 + rng() % 40));
      b.add_coef(first, y, -0.5);
    }
  });
  const auto run = [&](const char* rounds, RepairRowsCounts* counts, long long* work) {
    const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", rounds);
    const Timer timer;
    const SolverParams params = test_params(4, true, 60.0);
    KeptPoint held;
    SearchOptions opts;
    opts.check_resident = opts.feasibility_jump = opts.root_heuristics = opts.root_cuts = false;
    opts.sub_mip_heuristics = false;
    opts.incumbent_check = incumbent_check(m.p, m.pre, params, timer, {}, &held);
    const RepairRowsCounts before = repair_rows_counts();
    const long long w = work::now();
    const MipResult r = branch_and_bound(m.pre.reduced(), params, Logger(0), timer, opts);
    *work = work::now() - w, *counts = since(before);
    CHECK(r.status == Status::Optimal && r.has_solution);
    CHECK(m.p.max_violation(held.x) <= 1e-6);
    return r;
  };
  RepairRowsCounts counts[3];
  long long work[3];
  const MipResult a = run("3", &counts[0], &work[0]), b = run("3", &counts[1], &work[1]);
  const MipResult off = run("0", &counts[2], &work[2]);
  bool ok = CHECK(a.nodes == b.nodes && a.objective == b.objective && a.x == b.x) && CHECK(work[0] == work[1]);
  ok = CHECK(same(counts[0], counts[1])) && CHECK(same(counts[2], RepairRowsCounts{})) && ok;
  ok = CHECK(counts[0].held >= 2 && counts[0].held == counts[0].tried && counts[0].left == 0) && ok;
  ok = CHECK_NEAR(a.objective, off.objective, 1e-4 * std::abs(off.objective)) && ok;
  if (!ok) {
    print("first", counts[0]), print("second", counts[1]);
    std::printf("  nodes %lld, %lld, off %lld; objective %.12g, %.12g, off %.12g; work %lld, %lld\n", a.nodes, b.nodes,
                off.nodes, a.objective, b.objective, off.objective, work[0], work[1]);
  }
}

// Whole solves. The first model has no answer without the switch: every point of the reduced problem's LP misses a row, and
// so do those of the LPs over the model.
TEST(repair_rows_solve) {
  const Model m = far_out();
  const auto run = [&](const char* rounds, const SolverParams& params, RepairRowsCounts* counts) {
    const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", rounds);
    const RepairRowsCounts before = repair_rows_counts();
    const SolveResult r = solve(m, params);
    *counts = since(before);
    return r;
  };
  for (const int threads : {1, 4}) {
    const SolverParams params = test_params(threads, true, 60.0);
    RepairRowsCounts off_counts, counts, again_counts;
    const SolveResult off = run("0", params, &off_counts), on = run("3", params, &counts);
    const SolveResult again = run("3", params, &again_counts);
    bool ok = CHECK(off.status != Status::Optimal) && CHECK(same(off_counts, RepairRowsCounts{}));
    ok = CHECK(on.status == Status::Optimal && on.has_solution) && CHECK_NEAR(on.objective, -4490.0, 1e-6) && ok;
    ok = CHECK(counts.held >= 1 && counts.held == counts.tried) && CHECK(same(counts, again_counts)) && ok;
    ok = CHECK(on.stats.work == again.stats.work && on.stats.nodes == again.stats.nodes) && ok;
    if (!ok) {
      print("on", counts);
      std::printf("  %d threads: %s without the switch, %s %.12g with it, work %lld, again %lld\n", threads,
                  to_string(off.status), to_string(on.status), on.objective, static_cast<long long>(on.stats.work),
                  static_cast<long long>(again.stats.work));
    }
  }
  // Nothing to repair without presolve, without the check, and with no time.
  RepairRowsCounts counts;
  SolverParams plain = test_params(1, true, 60.0);
  plain.presolve = false;
  run("3", plain, &counts);
  if (!CHECK(same(counts, RepairRowsCounts{}))) print("no presolve", counts);
  {
    const milp_test::ScopedEnv check("MILP_INC_ORIG", "0");
    run("3", test_params(1, true, 60.0), &counts);
    if (!CHECK(same(counts, RepairRowsCounts{}))) print("MILP_INC_ORIG=0", counts);
  }
  run("3", test_params(1, true, 0.0), &counts);
  if (!CHECK(counts.tried == 0 && counts.lps == 0)) print("no time", counts);
}

// A point whose miss the plain sums do not see is refused, and the LP over the problem gives the answer. Presolve takes the
// free column far = 2^39 + x out with its row (it leaves an equation whose side is 1e12 or more). The repair moves x from
// 10 to 10.0000065, and far, whose doubles are 1.2e-4 apart, stays: its row is missed by 6.5e-6, and the plain sum, rounded
// to 6e-5 itself, says by nothing.
TEST(repair_rows_miss_hidden_by_the_plain_sums) {
  Asking m;
  ModelBuilder b;
  m.z = b.add_col("z", 5.0, 0.0, 3.0, VarType::Integer);
  const Index x = b.add_col("x", 1.0, 0.0, 50.0), w = b.add_col("w", 3.0, 0.0, 50.0), far = b.add_col("far", 0.0, -kInf, kInf);
  const Index row = b.add_row("row", 12.0, kInf), def = b.add_row("def", 0x1p39, 0x1p39), all = b.add_row("all", -kInf, 90.0);
  b.add_coef(row, x, 1.0), b.add_coef(row, w, 1.0), b.add_coef(row, m.z, 2.0);
  b.add_coef(def, far, 1.0), b.add_coef(def, x, -1.0);
  b.add_coef(all, x, 1.0), b.add_coef(all, w, 1.0);
  REQUIRE(MipProblem::from_model(b.build(), &m.p0));
  m.p = m.p0;
  m.p.row_lb[static_cast<size_t>(row)] += kMove;
  m.presolve(few_steps());
  REQUIRE(m.pre.reduced().num_cols() == 3);  // not far
  // The point that the repair comes to.
  const std::vector<double> moved = {1.0, 10.0 + kMove + 5e-7, 0.0, 0x1p39 + 10.0};
  CHECK(m.p.max_violation(moved) == 0.0 && m.p.max_violation_exact(moved, 0.0) > 5e-6);
  for (const char* rounds : {"0", "1", "3"}) {
    Asked a;
    ask(m, rounds, &a);
    bool ok = CHECK(a.yes) && CHECK_NEAR(a.held.objective, 15.0 + kMove, 1e-6);
    if (rounds[0] == '0') ok = CHECK(same(a.counts, RepairRowsCounts{})) && ok;
    else ok = CHECK(a.counts.tried == 1 && a.counts.held == 0 && a.counts.lps == 1) && ok;
    if (!ok) print(rounds, a.counts);
  }
}

// A row missed again has its sides moved in the LP, where it is already. In p the second column of a merged pair has a
// coefficient 1 % smaller than in the presolved problem; the first is at its bound, so that the second takes every change
// and a round leaves 1 % of the miss: 0.08, 8e-4, 8e-6, none.
TEST(repair_rows_later_rounds_move_the_sides) {
  Asking m;
  ModelBuilder b;
  m.z = b.add_col("z", 5.0, 0.0, 3.0, VarType::Integer);
  const Index first = b.add_col("first", 1.0, 0.0, 8.0), second = b.add_col("second", 1.0, 0.0, 9.0);
  const Index w = b.add_col("w", 3.0, 0.0, 50.0);
  const Index row = b.add_row("row", 22.0, kInf), all = b.add_row("all", -kInf, 90.0);
  for (const Index j : {first, second}) b.add_coef(row, j, 1.5), b.add_coef(all, j, 1.0);
  b.add_coef(row, w, 1.0), b.add_coef(row, m.z, 2.0), b.add_coef(all, w, 1.0);
  REQUIRE(MipProblem::from_model(b.build(), &m.p0));
  m.p = m.p0;
  for (Index k = m.p.A.begin(second); k < m.p.A.end(second); ++k) {
    if (m.p.A.index[k] == row) m.p.A.value[k] = 1.485;
  }
  PresolveOptions o = few_steps();
  o.parallel_cols = true;
  m.presolve(o);
  REQUIRE(m.pre.stats().parallel_cols == 1);
  struct Case {
    const char* rounds;
    int held, lps;
  };
  for (const auto& [rounds, held, lps] : {Case{"1", 0, 1}, Case{"2", 0, 2}, Case{"3", 1, 3}}) {
    Asked a;
    ask(m, rounds, &a);
    bool ok = CHECK(a.yes) && CHECK(a.counts.tried == 1 && a.counts.held == held && a.counts.lps == lps);
    REQUIRE(!a.held.x.empty());
    ok = CHECK(m.p.max_violation(a.held.x) <= 1e-6) && CHECK_NEAR(a.held.x[static_cast<size_t>(first)], 8.0, 1e-9) && ok;
    ok = CHECK_NEAR(a.held.x[static_cast<size_t>(second)], 8.0 / 1.485, 1e-6) && ok;
    if (!ok) print(rounds, a.counts);
  }
}

// The whole solve of a model whose repaired points can lie far out: the answer is the same with the switch and without.
// How many rounds it takes is the platform's rounding.
TEST(repair_rows_far_out_model) {
  const Model m = hidden_miss();
  for (const char* rounds : {"0", "1", "3"}) {
    const milp_test::ScopedEnv env("MILP_REPAIR_ROWS", rounds);
    const RepairRowsCounts before = repair_rows_counts();
    const SolveResult r = solve(m, test_params(1, true, 60.0));
    const RepairRowsCounts c = since(before);
    bool ok = CHECK(r.status == Status::Optimal && r.has_solution) && CHECK_NEAR(r.objective, -12.0, 1e-6);
    ok = CHECK(m.violation(r.x).max() <= 1e-6) && ok;
    if (rounds[0] == '0') ok = CHECK(same(c, RepairRowsCounts{})) && ok;
    ok = CHECK(c.held <= c.tried && c.lps <= (rounds[0] - '0') * c.tried) && ok;
    if (!ok) {
      print(rounds, c);
      std::printf("  %s %.12g\n", to_string(r.status), r.objective);
    }
  }
}
