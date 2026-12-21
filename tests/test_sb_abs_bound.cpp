// MILP_SB_ABS_BOUND (T-0684): a strong-branching probe hands on its child's bound as the LP gave it, not rebuilt as
// the parent's objective plus the gain. An outside review's model: min -2^-8 x - 2^48 y, x and y binary, y <= 2 x,
// y <= 2 - 2 x. The root LP is x = 1/2, y = 1, about -2^48; either value of x forces y = 0, so the children's bounds
// are 0 and -2^-8. Each gain rounds to 2^48, parent plus gain is 0 for both, and the incumbent 0 of the down child
// cuts off the up child with the optimum: OPTIMAL 0 without presolve, cuts and heuristics, since v0.17.1.
// Every case's optimum is found by enumeration, and the bounds assigned to the root's two children are checked against
// the optimum of each child.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/branch_score.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Case {
  int y_exp = 48;         // y's cost: -2^y_exp (minimize)
  int x_exp = -8;         // x's: -2^x_exp for the child that holds the optimum
  bool maximize = false;  // the opposite sense, both costs negated
  double offset = 0.0;    // a constant in the objective
  bool mirror = false;    // the optimum in the down child: x in {-1, 0} with a positive cost
  std::string name() const {
    return "y 2^" + std::to_string(y_exp) + ", x 2^" + std::to_string(x_exp) + (maximize ? ", max" : "") +
           (mirror ? ", mirrored" : "") + (offset != 0.0 ? ", offset" : "");
  }
};

std::string num(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%+.17g", v);
  return buf;
}

// The case in minimize form: the costs, and the rows y <= 2 (x - lo), y <= 2 (lo + 1 - x) with x in {lo, lo + 1}.
struct Data {
  double cx, cy;
  int lo;
};
Data data(const Case& c) {
  const double a = std::ldexp(1.0, c.x_exp);
  return {c.mirror ? a : -a, -std::ldexp(1.0, c.y_exp), c.mirror ? -1 : 0};
}

std::string lp_text(const Case& c) {
  const Data d = data(c);
  const double s = c.maximize ? -1.0 : 1.0;
  std::string t = c.maximize ? "Maximize\n" : "Minimize\n";
  t += " obj: " + num(s * d.cx) + " x " + num(s * d.cy) + " y";
  if (c.offset != 0.0) t += " " + num(c.offset);
  t += "\nSubject To\n a: y - 2 x <= " + num(-2.0 * d.lo) + "\n b: y + 2 x <= " + num(2.0 * d.lo + 2.0);
  t += "\nBounds\n " + std::to_string(d.lo) + " <= x <= " + std::to_string(d.lo + 1);
  t += "\n 0 <= y <= 1\nGeneral\n x y\nEnd\n";
  return t;
}

// The least objective (minimize form, without the offset) over the integer points with x = lo (child 0) and
// x = lo + 1 (child 1). Every number is a small integer or one power of two: exact.
void enumerate(const Case& c, double* child) {
  const Data d = data(c);
  for (int k = 0; k < 2; ++k) {
    child[k] = kInf;
    const int x = d.lo + k;
    for (int y = 0; y <= 1; ++y) {
      if (y > 2 * (x - d.lo) || y > 2 * (d.lo + 1 - x)) continue;
      child[k] = std::min(child[k], d.cx * x + d.cy * y);
    }
  }
}

struct Run {
  MipResult r;
  int made = 0;                         // branchings of the root
  double bound[2] = {-kInf, -kInf};  // the bounds its down and up child got
  SbAbsCounts n;                        // what the counter added
};

Run solve_exposed(const Case& c, int threads, bool det) {
  Run out;
  const Model m = read_lp_string(lp_text(c));
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return out;
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 30.0;
  p.mem_limit_mb = 2000;
  // No cuts and no heuristics, as a sub-MIP's search without them, but with the root's probes.
  milp_test::ScopedEnv env("MILP_ROOT_SB_SUBMIP", "1");
  env.set("MILP_NO_FP", "1");
  SearchOptions opts;
  opts.check_resident = false;
  opts.sub_mip_heuristics = false;
  opts.root_heuristics = false;
  opts.root_cuts = false;
  opts.on_children = [&](long long node, Index, double down, double up) {
    if (node != 0) return;  // the root's only: one thread
    ++out.made;
    out.bound[0] = down, out.bound[1] = up;
  };
  Logger log(0);
  Timer timer;
  const SbAbsCounts n0 = sb_abs_counts();
  out.r = branch_and_bound(q, p, log, timer, opts);
  const SbAbsCounts n1 = sb_abs_counts();
  out.n.children = n1.children - n0.children;
  out.n.moved = n1.moved - n0.moved;
  out.n.differ = n1.differ - n0.differ;
  out.n.above = n1.above - n0.above;
  out.n.root = n1.root - n0.root;
  return out;
}

// The answer is the enumerated optimum, and no child's bound lies above its own.
bool right(const Case& c, const Run& s, const double* child) {
  const double best = std::min(child[0], child[1]);
  const double want = best + (c.maximize ? -c.offset : c.offset);  // the search's objective: minimize form
  bool ok = s.r.status == Status::Optimal && s.r.has_solution && std::abs(s.r.objective - want) <= 1e-12 &&
            std::abs(s.r.bound - want) <= 1e-9 && s.made == 1;
  for (int k = 0; k < 2; ++k) ok = ok && s.bound[k] <= child[k] + 1e-12;
  if (!ok) {
    std::fprintf(stderr, "  %s: %s, objective %.17g (want %.17g), bound %.17g, %d branchings, children %.17g %.17g "
                 "(optima %.17g %.17g)\n", c.name().c_str(), to_string(s.r.status), s.r.objective, want, s.r.bound,
                 s.made, s.bound[0], s.bound[1], child[0], child[1]);
  }
  return ok;
}

// Every cost of y from 2^30 to 2^52 with three costs of x; the opposite sense, the mirrored form and an offset.
std::vector<Case> cases() {
  std::vector<Case> cs;
  for (int e = 30; e <= 52; ++e) {
    for (const int x : {-2, -8, -14}) {
      for (const bool maximize : {false, true}) {
        for (const bool mirror : {false, true}) {
          Case c;
          c.y_exp = e, c.x_exp = x, c.maximize = maximize, c.mirror = mirror;
          cs.push_back(c);
          c.offset = 8.0;
          cs.push_back(c);
        }
      }
    }
  }
  return cs;
}

}  // namespace

// The review's model and its mirror image: off, the child with the optimum -2^-8 gets parent plus gain, 0, as the other
// one does; on, each child gets its own bound. The wrong bound is checked, not the answer 0 it led to: here the 1-opt
// step takes the first point, 0, to the optimum (the review's run has it off, MILP_NO_LOCALSEARCH, read once per
// process; with it this test's search of the review's model answers OPTIMAL 0 too).
TEST(sb_abs_bound_review_case) {
  for (const bool mirror : {false, true}) {
    Case c;
    c.mirror = mirror;
    double child[2];
    enumerate(c, child);
    CHECK_EQ(child[mirror ? 1 : 0], 0.0);
    CHECK_EQ(child[mirror ? 0 : 1], -0.00390625);
    milp_test::ScopedEnv env("MILP_SB_ABS_BOUND", "0");
    const Run off = solve_exposed(c, 1, true);
    CHECK_EQ(off.bound[0], 0.0);
    CHECK_EQ(off.bound[1], 0.0);
    env.set("MILP_SB_ABS_BOUND", "1");
    const Run on = solve_exposed(c, 1, true);
    CHECK(right(c, on, child));
    for (int k = 0; k < 2; ++k) CHECK_NEAR(on.bound[k], child[k], 1e-12);
    // The counter says so in both runs: two children, one of them with parent plus gain above its bound.
    for (const Run* s : {&off, &on}) {
      CHECK_EQ(s->n.children, 2);
      CHECK_EQ(s->n.differ, 1);
      CHECK_EQ(s->n.above, 1);
      CHECK_EQ(s->n.root, 0);
    }
  }
}

// Nothing set (the default since T-0722): the review's model and three of its siblings that 0 answers wrongly. Each
// child gets its own bound, as with 1; with 0 both get 0. The answers of the program: tests/cli/test_regressions.py.
TEST(sb_abs_bound_default) {
  const struct {
    int y_exp, x_exp;
    bool maximize;
  } models[] = {{48, -8, false}, {50, -4, true}, {52, -2, false}, {44, -14, false}};
  milp_test::ScopedEnv env("MILP_SB_ABS_BOUND", nullptr);
  CHECK(sb_abs_bound_enabled());
  for (const auto& m : models) {
    Case c;
    c.y_exp = m.y_exp, c.x_exp = m.x_exp, c.maximize = m.maximize;
    double child[2];
    enumerate(c, child);
    const Run s = solve_exposed(c, 1, true);
    CHECK(right(c, s, child));
    for (int k = 0; k < 2; ++k) CHECK_NEAR(s.bound[k], child[k], 1e-12);
    CHECK_EQ(s.n.children, 2);
    CHECK_EQ(s.n.above, 1);
    env.set("MILP_SB_ABS_BOUND", "0");
    const Run off = solve_exposed(c, 1, true);
    for (const double b : off.bound) CHECK_EQ(b, 0.0);
    env.set("MILP_SB_ABS_BOUND", nullptr);
  }
}

// On: every case has its optimum, and both children get their own LP's bound (here the child's optimum).
TEST(sb_abs_bound_costs_senses_offsets) {
  milp_test::ScopedEnv env("MILP_SB_ABS_BOUND", "1");
  int bad = 0, n = 0, differ = 0;
  for (const Case& c : cases()) {
    double child[2];
    enumerate(c, child);
    const Run s = solve_exposed(c, 1, true);
    bool ok = right(c, s, child);
    for (int k = 0; k < 2; ++k) {
      if (std::abs(s.bound[k] - child[k]) > 1e-12) {
        ok = false;
        std::fprintf(stderr, "  %s: %s child's bound %.17g, its optimum %.17g\n", c.name().c_str(), k ? "up" : "down",
                     s.bound[k], child[k]);
      }
    }
    ++n, bad += !ok, differ += s.n.differ > 0;
  }
  CHECK_EQ(n, 23 * 3 * 8);
  CHECK_EQ(bad, 0);
  CHECK(differ > 0);  // the cases reach what the switch changes
}

// The same in the opportunistic search and with several threads.
TEST(sb_abs_bound_threads) {
  milp_test::ScopedEnv env("MILP_SB_ABS_BOUND", "1");
  const struct {
    int threads;
    bool det;
  } modes[] = {{1, false}, {4, false}, {4, true}};
  for (const auto& mode : modes) {
    for (const bool mirror : {false, true}) {
      Case c;
      c.mirror = mirror;
      double child[2];
      enumerate(c, child);
      const Run s = solve_exposed(c, mode.threads, mode.det);
      CHECK(right(c, s, child));
      for (int k = 0; k < 2; ++k) CHECK_NEAR(s.bound[k], child[k], 1e-12);
    }
  }
}

// One probe stopped at its iteration limit: its child keeps the root's bound (a score, no bound), the other child gets
// its own LP's, and the root's bound is not lifted (that takes both).
TEST(sb_abs_bound_one_side_truncated) {
  milp_test::ScopedEnv env("MILP_SB_ABS_BOUND", "1");
  env.set("MILP_ROOT_SB_ITERS", "2");
  int bad = 0, n = 0, one_sided = 0;
  for (const Case& c : cases()) {
    double child[2];
    enumerate(c, child);
    const Run s = solve_exposed(c, 1, true);
    const double root = -std::ldexp(1.0, c.y_exp);  // within 1 of the root LP's value
    bool ok = right(c, s, child);
    int own = 0;
    for (int k = 0; k < 2; ++k) {
      const bool is_own = std::abs(s.bound[k] - child[k]) <= 1e-12;
      const bool is_root = std::abs(s.bound[k] - root) <= 1.0;
      own += is_own;
      ok = ok && (is_own || is_root);
    }
    ok = ok && own == s.n.children;  // a bound from a probe: exactly the children counted
    if (!ok) {
      std::fprintf(stderr, "  %s: children %.17g %.17g (optima %.17g %.17g), %lld counted\n", c.name().c_str(),
                   s.bound[0], s.bound[1], child[0], child[1], s.n.children);
    }
    ++n, bad += !ok, one_sided += own == 1;
  }
  CHECK_EQ(bad, 0);
  CHECK_EQ(one_sided, n);
}

// When two bounds count as different (sb_bounds_differ): by more than 1e-9, relative above 1.
TEST(sb_abs_bound_counter_threshold) {
  CHECK(!sb_bounds_differ(5.0, 5.0));
  CHECK(!sb_bounds_differ(-kInf, -kInf));
  CHECK(sb_bounds_differ(0.0, -kInf));
  CHECK(sb_bounds_differ(-kInf, 0.0));
  CHECK(sb_bounds_differ(0.0, -0.00390625));
  CHECK(!sb_bounds_differ(0.0, -1e-10));
  CHECK(!sb_bounds_differ(1e12, 1e12 + 100.0));
  CHECK(sb_bounds_differ(1e12, 1e12 + 2000.0));
}
