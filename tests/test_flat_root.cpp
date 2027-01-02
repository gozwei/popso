// MILP_FLAT_ROOT (T-1383; on since T-1422): after a flat root cut loop on a problem without an objective the tree has
// neither the cut probing's data nor the loop's dropped cuts. Which loops are flat (CutLoopStats::flat); searches of
// packing models without an objective, where the rule acts, against the switch off; the same models with an objective,
// where the switch changes nothing; a loop that ends on an infeasible LP, whose cuts and conflicts stay.
// (CutData::drop_probing against a fresh build: cuts_probing_on_threads_same_data in test_cuts.cpp.)

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

MipProblem problem(ModelBuilder& b) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  return p;
}

// Items into bins, each item into one bin: the LP has room (every item spread over the bins), the integers little or
// none. With costs != 0 an item costs differently in every bin.
MipProblem packing(unsigned seed, bool costs) {
  std::mt19937 rng(seed);
  const Index items = 10, bins = 3;
  std::vector<int> size(static_cast<size_t>(items));
  int all = 0;
  for (int& s : size) all += s = 200 + static_cast<int>(rng() % 600);
  const double room = std::ceil(all / static_cast<double>(bins)) + 4.0 * (seed % 4);
  ModelBuilder b;
  for (Index i = 0; i < items; ++i) {
    for (Index k = 0; k < bins; ++k) {
      b.add_col("x" + std::to_string(i) + "_" + std::to_string(k), costs ? 1.0 + static_cast<double>(rng() % 30) : 0.0, 0.0,
                1.0, VarType::Integer);
    }
  }
  Index r = 0;
  for (Index i = 0; i < items; ++i, ++r) {
    b.add_row("one" + std::to_string(i), 1.0, 1.0);
    for (Index k = 0; k < bins; ++k) b.add_coef(r, i * bins + k, 1.0);
  }
  for (Index k = 0; k < bins; ++k, ++r) {
    b.add_row("room" + std::to_string(k), -kInf, room);
    for (Index i = 0; i < items; ++i) b.add_coef(r, i * bins + k, size[static_cast<size_t>(i)]);
  }
  return problem(b);
}

// Three binaries of which no two may be 1 together, and two must be: the LP has (1/2, 1/2, 1/2), the clique
// cut leaves it empty.
MipProblem triangle() {
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Integer);
  for (Index i = 0; i < 3; ++i) {
    b.add_row("pair" + std::to_string(i), -kInf, 1.0);
    b.add_coef(i, i, 1.0);
    b.add_coef(i, (i + 1) % 3, 1.0);
  }
  b.add_row("some", 1.25, kInf);
  for (Index j = 0; j < 3; ++j) b.add_coef(3, j, 1.0);
  return problem(b);
}

MipResult search(const MipProblem& p, const char* mode) {
  milp_test::ScopedEnv env("MILP_FLAT_ROOT", mode);  // read per search
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = 1;
  sp.deterministic = true;
  sp.seed = 1;
  sp.node_limit = 20000;
  Timer timer;
  return branch_and_bound(p, sp, Logger(0), timer);
}

bool same_search(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations &&
         a.has_solution == b.has_solution && a.objective == b.objective && a.probed_facts == b.probed_facts;
}

}  // namespace

TEST(flat_root_which_loops) {
  CutLoopStats s;
  s.bound_before = s.bound_after = 0.0;
  CHECK(s.flat(0));
  CHECK(!s.flat(3));  // cut rows left in the LP
  s.bound_after = 0.01;
  CHECK(!s.flat(0));
  s.bound_after = 0.0;
  s.cut_off = true;
  CHECK(!s.flat(0));
  s.cut_off = false;
  s.initial_infeasible = true;
  CHECK(!s.flat(0));
}

TEST(flat_root_no_objective) {
  int acted = 0, had = 0;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    const MipProblem p = packing(seed, false);
    const MipResult off = search(p, "0"), on = search(p, "1");
    std::printf("  seed %u: %s %lld nodes, %lld facts; on %s %lld nodes, %lld facts%s\n", seed, to_string(off.status),
                off.nodes, off.probed_facts, to_string(on.status), on.nodes, on.probed_facts, on.flat_root ? ", acted" : "");
    CHECK(!off.flat_root);
    CHECK_EQ(on.status, off.status);
    CHECK_EQ(on.has_solution, off.has_solution);
    if (on.flat_root) {
      CHECK_EQ(on.probed_facts, 0LL);
      ++acted;
      had += off.probed_facts > 0;
    } else {
      CHECK(same_search(on, off));
    }
  }
  CHECK(acted > 0);
  CHECK(had > 0);  // the probing had found something that the tree then went without
}

TEST(flat_root_objective_keeps_probing) {
  int moved = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    const MipProblem p = packing(seed, true);
    const MipResult off = search(p, "0"), on = search(p, "1");
    std::printf("  seed %u, objective: %s %lld nodes, %lld facts\n", seed, to_string(on.status), on.nodes, on.probed_facts);
    CHECK(!on.flat_root);
    CHECK(same_search(on, off));
    moved += on.probed_facts > 0;
  }
  CHECK(moved > 0);
}

// With MILP_CUT_OFF_KEEP (on since T-1389) such a loop keeps its rows; without it they are gone, as after a flat loop.
TEST(flat_root_infeasible_loop_keeps_probing) {
  const MipProblem p = triangle();
  for (const bool keep : {false, true}) {
    const milp_test::ScopedSwitch set(OnceSwitch::CutOffKeep, keep ? 1.0 : 0.0);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Timer timer;
    const CutLoopStats cs = cut_loop(p, lp, CutLoopOptions{}, Logger(0), timer, kInf);
    CHECK(cs.cut_off && !cs.initial_infeasible);
    CHECK_EQ(lp.num_rows() > p.num_rows(), keep);
    CHECK(!cs.flat(lp.num_rows() - p.num_rows()));
    CHECK(!cs.flat(0));
    const MipResult off = search(p, "0"), on = search(p, "1");
    CHECK_EQ(on.status, Status::Infeasible);
    CHECK(!on.flat_root);
    CHECK(same_search(on, off));
  }
}
