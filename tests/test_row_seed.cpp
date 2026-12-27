// Tests for row seeding (lp/row_seed.hpp; MILP_ROOT_ROW_SEED, off by default): an LP solved from the basis of a scratch LP
// over a part of its rows ends as the cold solve does, on bounded, infeasible, unbounded and degenerate LPs and on their
// permutations; every way of giving up leaves no basis; MILPs end the same with the switch on.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/row_seed.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index n = 0, m = 0;
};

enum class Kind { Bounded, Degenerate, Infeasible, Unbounded, Guarded };

// n columns, m rows of two or three entries (one in twenty: half the columns) that a random point of the box satisfies.
// Degenerate: that point is zero and most sides are met with equality there. Infeasible: the last two rows contradict
// each other. Unbounded: column 0 grows without limit and no row holds it. Guarded: column 0 has no upper bound,
// but one row holds it.
Lp random_lp(std::mt19937& rng, Index n, Index m, Kind kind) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Lp lp;
  lp.n = n, lp.m = m;
  std::vector<double> x(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) {
    const double ub = pick(1, 4);
    lp.c.push_back(u(rng) < 0.4 ? pick(-5, 5) : 0.0);
    lp.cl.push_back(0.0), lp.cu.push_back(ub);
    x[j] = kind == Kind::Degenerate ? 0.0 : pick(0, 4) * ub / 4.0;
  }
  const bool open = kind == Kind::Unbounded || kind == Kind::Guarded;
  if (open) lp.c[0] = -1.0, lp.cu[0] = kInf;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index i = 0; i < m; ++i) {
    std::vector<Index> cols(static_cast<size_t>(n));
    std::iota(cols.begin(), cols.end(), 0);
    std::shuffle(cols.begin(), cols.end(), rng);
    cols.resize(static_cast<size_t>(u(rng) < 0.05 ? std::max<Index>(2, n / 2) : pick(2, 3)));
    double act = 0.0;
    for (Index j : cols) {
      double a = pick(1, 3) * (u(rng) < 0.5 ? 1.0 : -1.0);
      if (open && j == 0) a = -std::abs(a);  // "<=" rows: growing column 0 only helps
      J.push_back(j), I.push_back(i), V.push_back(a);
      act += a * x[j];
    }
    const bool equality = !open && u(rng) < 0.03;
    const double slack = u(rng) < (kind == Kind::Degenerate ? 0.8 : 0.3) ? 0.0 : pick(1, 3);
    lp.rl.push_back(equality ? act : -kInf);
    lp.ru.push_back(equality ? act : act + slack);
  }
  if (kind == Kind::Infeasible) {  // x_1 - x_2 <= -1 and >= 1, in rows of their own
    for (Index i = m; i < m + 2; ++i) {
      J.push_back(1), I.push_back(i), V.push_back(i == m ? 1.0 : -1.0);
      J.push_back(2), I.push_back(i), V.push_back(i == m ? -1.0 : 1.0);
      lp.rl.push_back(-kInf), lp.ru.push_back(-1.0);
    }
    lp.m += 2;
  }
  if (kind == Kind::Guarded) {
    J.push_back(0), I.push_back(m), V.push_back(1.0);
    J.push_back(1), I.push_back(m), V.push_back(1.0);
    lp.rl.push_back(-kInf), lp.ru.push_back(50.0 + x[0] + x[1]);
    lp.m += 1;
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, J, I, V);
  return lp;
}

// The family whose rows come back: the cost is on column 0 alone (t, maximized), long rows t <= y + sum w x link it to
// columns without a cost, and the m short rows hold where all of these are 0, so that only the scratch LP's optima
// violate them. n >= 8. Degenerate: half of the short rows are x_a <= x_b. Infeasible: one row wants three ones among
// five columns whose pairs exclude each other; no short row violated at the start says so. Unbounded: y has no upper
// bound and no row holds it. Guarded: a short row does, so the LP is bounded and its first scratch LP is not.
Lp linked_lp(std::mt19937& rng, Index n, Index m, Kind kind) {
  auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const bool open = kind == Kind::Unbounded || kind == Kind::Guarded;
  Lp lp;
  lp.n = n;
  lp.c.assign(static_cast<size_t>(n), 0.0), lp.cl.assign(static_cast<size_t>(n), 0.0), lp.cu.assign(static_cast<size_t>(n), 1.0);
  lp.c[0] = -1.0, lp.cu[0] = open ? kInf : 1000.0;
  lp.cu[1] = open ? kInf : 0.0;  // y
  std::vector<Index> J, I;
  std::vector<double> V;
  auto add = [&](Index i, Index j, double v) { J.push_back(j), I.push_back(i), V.push_back(v); };
  auto row = [&](double lo, double up) { return lp.rl.push_back(lo), lp.ru.push_back(up), lp.m++; };
  for (int k = 0; k < 3; ++k) {
    const Index i = row(-kInf, 0.0);
    add(i, 0, 1.0), add(i, 1, -1.0);
    for (Index j = 2; j < n; ++j) add(i, j, -pick(1, 9));
  }
  if (kind == Kind::Infeasible) {
    const Index need = row(3.0, kInf);
    for (Index j = 2; j < 7; ++j) add(need, j, 1.0);
    for (Index a = 2; a < 7; ++a) {
      for (Index b = a + 1; b < 7; ++b) {
        const Index i = row(-kInf, 1.0);
        add(i, a, 1.0), add(i, b, 1.0);
      }
    }
  }
  if (kind == Kind::Guarded) {
    const Index i = row(-kInf, 5.0);
    add(i, 1, 1.0), add(i, 2, 1.0);
  }
  for (Index k = 0; k < m; ++k) {
    const Index a = pick(2, n - 1), b = 2 + (a - 2 + pick(1, n - 3)) % (n - 2);
    const bool order = kind == Kind::Degenerate && pick(0, 1) == 0;
    const Index i = row(-kInf, order ? 0.0 : pick(2, 5) / 2.0);
    add(i, a, order ? 1.0 : pick(1, 3)), add(i, b, order ? -1.0 : pick(1, 3));
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, J, I, V);
  return lp;
}

Lp permuted(const Lp& a, std::mt19937& rng) {
  std::vector<Index> pc(static_cast<size_t>(a.n)), pr(static_cast<size_t>(a.m));
  std::iota(pc.begin(), pc.end(), 0), std::iota(pr.begin(), pr.end(), 0);
  std::shuffle(pc.begin(), pc.end(), rng), std::shuffle(pr.begin(), pr.end(), rng);
  Lp b = a;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < a.n; ++j) {
    b.c[pc[j]] = a.c[j], b.cl[pc[j]] = a.cl[j], b.cu[pc[j]] = a.cu[j];
    for (Index k = a.A.begin(j); k < a.A.end(j); ++k) J.push_back(pc[j]), I.push_back(pr[a.A.index[k]]), V.push_back(a.A.value[k]);
  }
  for (Index i = 0; i < a.m; ++i) b.rl[pr[i]] = a.rl[i], b.ru[pr[i]] = a.ru[i];
  b.A = SparseMatrix::from_triplets(a.n, a.m, J, I, V);
  return b;
}

struct Solved {
  LpStatus status = LpStatus::NumericalError;
  double objective = 0.0;
  long long iterations = 0;
};

Solved solve_lp(const Lp& p, const Basis* start) {
  DualSimplex lp;
  lp.load(p.A, p.c, p.cl, p.cu, p.rl, p.ru);
  if (start) lp.set_basis(*start);
  Solved s;
  s.status = lp.solve(LpOptions());
  s.objective = s.status == LpStatus::Optimal ? lp.objective() : 0.0;
  s.iterations = lp.iterations();
  return s;
}

// The screen and the caps open, small batches: tiny LPs go through several rounds.
RowSeedOptions tiny_options() {
  RowSeedOptions o;
  o.min_rows = 1, o.min_ratio = 1.0, o.max_mean_length = 100.0;
  o.max_start = 1.0, o.max_violated = 1.0, o.max_share = 1.0;
  o.min_batch = 3, o.batch = 0.1, o.max_reentry = 1000.0;
  o.stall_rounds = 1000;
  return o;
}

RowSeed seed(const Lp& p, const RowSeedOptions& o) { return seed_rows(p.A, p.c, p.cl, p.cu, p.rl, p.ru, o); }

}  // namespace

TEST(row_seed_matches_the_cold_solve) {
  std::mt19937 rng(1048);
  const int count = milp_test::sanitized_count(60, 4);
  for (int k = 0; k < 10; ++k) {
    const Kind kind = static_cast<Kind>(k % 5);
    const bool linked = k >= 5;
    // No part of an unbounded LP's rows bounds it. The guarded linked LP's row that does is not among the first ones.
    const bool open = kind == Kind::Unbounded || (linked && kind == Kind::Guarded);
    int bases = 0, rounds = 0, tried = 0;
    long long reentered = 0, omitted = 0, cold_iterations = 0, seeded_iterations = 0;
    for (int t = 0; t < count; ++t) {
      const Index n = 8 + static_cast<Index>(rng() % 13), m = n * (5 + static_cast<Index>(rng() % 10));
      const Lp base = linked ? linked_lp(rng, n, m, kind) : random_lp(rng, n, m, kind);
      const Solved want = solve_lp(base, nullptr);
      const LpStatus expected = kind == Kind::Infeasible  ? LpStatus::Infeasible
                                : kind == Kind::Unbounded ? LpStatus::Unbounded
                                                          : LpStatus::Optimal;
      CHECK(want.status == expected);
      for (int perm = 0; perm < 3; ++perm) {
        const Lp p = perm == 0 ? base : permuted(base, rng);
        RowSeedOptions o = tiny_options();
        o.seed = static_cast<unsigned>(1 + perm);
        const RowSeed s = seed(p, o);
        ++tried;
        CHECK(s.rounds > 0);
        CHECK(s.basis.empty() == (s.outcome != RowSeedOutcome::Basis));
        CHECK(s.start_rows + s.omitted == p.m);
        CHECK(s.final_rows == s.start_rows + s.reentered);
        // An unbounded scratch LP says nothing about the LP and leaves no basis; the others always end with one here.
        if (open) {
          CHECK(s.outcome == RowSeedOutcome::Unbounded);
          continue;
        }
        if (!CHECK(s.outcome == RowSeedOutcome::Basis)) continue;
        CHECK(s.infeasible == (kind == Kind::Infeasible));
        ++bases, rounds += s.rounds, reentered += s.reentered, omitted += s.omitted;
        CHECK(basis_consistent(s.basis, p.cl, p.cu, p.rl, p.ru));
        const Solved got = solve_lp(p, &s.basis);
        CHECK(got.status == want.status);
        CHECK_NEAR(got.objective, want.objective, 1e-6 * std::max(1.0, std::abs(want.objective)));
        cold_iterations += want.iterations, seeded_iterations += got.iterations;
      }
    }
    if (open) continue;
    CHECK(bases == tried);
    CHECK(omitted > 0);
    if (linked) {
      CHECK(rounds > 2 * bases);  // more than two rounds on average
      CHECK(reentered > 3 * bases);
    }
    // The full LP is left with nothing to do but a few tolerance pivots.
    if (kind != Kind::Infeasible) CHECK(seeded_iterations * 10 <= cold_iterations);
  }
}

TEST(row_seed_gives_up_with_nothing_changed) {
  std::mt19937 rng(7);
  const Lp p = linked_lp(rng, 20, 297, Kind::Bounded);  // 300 rows
  REQUIRE(seed(p, tiny_options()).rounds >= 3);         // else there is nothing to give up on
  auto outcome = [&](auto&& change) {
    RowSeedOptions o = tiny_options();
    change(o);
    const RowSeed s = seed(p, o);
    CHECK(s.outcome == RowSeedOutcome::Basis || s.basis.empty());
    return s;
  };
  // The screen: no scratch LP is made.
  RowSeed s = outcome([](RowSeedOptions& o) { o.min_rows = 301; });
  CHECK(s.outcome == RowSeedOutcome::Shape && s.rounds == 0);
  s = outcome([](RowSeedOptions& o) { o.min_ratio = 16.0; });
  CHECK(s.outcome == RowSeedOutcome::Shape && s.rounds == 0);
  s = outcome([](RowSeedOptions& o) { o.max_mean_length = 1.5; });
  CHECK(s.outcome == RowSeedOutcome::Shape && s.rounds == 0);
  s = outcome([](RowSeedOptions& o) { o.max_start = 0.001; });
  CHECK(s.outcome == RowSeedOutcome::Start && s.rounds == 0);
  s = outcome([](RowSeedOptions& o) { o.max_violated = 0.0, o.long_factor = 1e9; });  // the rows of t, not as long ones
  CHECK(s.violated_box > 0 && s.outcome == RowSeedOutcome::Violated && s.rounds == 0);
  s = outcome([](RowSeedOptions& o) { o.memory_limit = 1000; });
  CHECK(s.outcome == RowSeedOutcome::Memory && s.rounds == 0);
  // The rounds' caps and stops.
  s = outcome([](RowSeedOptions&) {});
  CHECK(s.outcome == RowSeedOutcome::Basis && s.rounds > 1);
  s = outcome([](RowSeedOptions& o) { o.max_rounds = 1; });
  CHECK(s.outcome == RowSeedOutcome::Rounds && s.rounds == 1);
  s = outcome([](RowSeedOptions& o) { o.min_batch = 0, o.max_reentry = 0.0; });
  CHECK(s.outcome == RowSeedOutcome::Reentry && s.rounds == 1);
  s = outcome([](RowSeedOptions& o) { o.work_limit = 1; });
  CHECK(s.outcome == RowSeedOutcome::Work);
  s = outcome([](RowSeedOptions& o) { o.time_limit = 0.0; });
  CHECK(s.outcome == RowSeedOutcome::Stopped);
  std::atomic<bool> stop{true};
  s = outcome([&](RowSeedOptions& o) { o.stop = &stop; });
  CHECK(s.outcome == RowSeedOutcome::Stopped);
  // The checkpoint sees all scratch iterations, also those of solves shorter than its interval.
  long long calls = 0;
  s = outcome([&](RowSeedOptions& o) { o.checkpoint_every = 2, o.checkpoint = [&](long long) { return ++calls, true; }; });
  CHECK(s.outcome == RowSeedOutcome::Basis && calls >= s.iterations / 2 - 1);
  s = outcome([](RowSeedOptions& o) { o.checkpoint_every = 2, o.checkpoint = [](long long) { return false; }; });
  CHECK(s.outcome == RowSeedOutcome::Stopped);
  // An empty LP, and one without rows.
  Lp none;
  CHECK(seed(none, tiny_options()).outcome == RowSeedOutcome::Shape);
}

TEST(row_seed_basis_consistent) {
  // One column in [0, inf), two rows: x <= 4 (its logical in [-4, inf)) and a free one.
  const std::vector<double> cl{0.0}, cu{kInf}, rl{-kInf, -kInf}, ru{4.0, kInf};
  auto ok = [&](VarStatus a, VarStatus b, VarStatus c) {
    Basis s;
    s.status = {a, b, c};
    return basis_consistent(s, cl, cu, rl, ru);
  };
  CHECK(ok(VarStatus::AtLower, VarStatus::Basic, VarStatus::Basic));
  CHECK(ok(VarStatus::Basic, VarStatus::AtLower, VarStatus::Basic));
  CHECK(!ok(VarStatus::AtUpper, VarStatus::Basic, VarStatus::Basic));  // no upper bound
  CHECK(!ok(VarStatus::Basic, VarStatus::AtUpper, VarStatus::Basic));  // the row has no lower side
  CHECK(!ok(VarStatus::Basic, VarStatus::Basic, VarStatus::Basic));    // too many
  CHECK(ok(VarStatus::Basic, VarStatus::Basic, VarStatus::AtZero));
  CHECK(!basis_consistent(Basis(), cl, cu, rl, ru));
}

// Whole solves: t <= weighted sums of binaries under many conflicts, the objective on t alone, so that few rows decide
// and the conflicts come back in part. The switch changes the root LP's start only.
TEST(row_seed_milp_same_answers) {
  std::mt19937 rng(77);
  const RowSeedCounts before = row_seed_counts();
  const int count = milp_test::sanitized_count(12, 4);
  for (int t = 0; t < count; ++t) {
    const Index n = 14 + static_cast<Index>(rng() % 8);
    ModelBuilder mb;
    mb.model().sense = ObjSense::Maximize;
    for (Index j = 0; j < n; ++j) mb.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary);
    const Index z = mb.add_col("t", 1.0, 0.0, 40.0);
    const bool infeasible = t % 4 == 3;
    for (int k = 0; k < 3; ++k) {  // t - sum w x <= 0
      const Index i = mb.add_row("s" + std::to_string(k), -kInf, 0.0);
      mb.add_coef(i, z, 1.0);
      for (Index j = 0; j < n; ++j) mb.add_coef(i, j, -static_cast<double>(1 + rng() % 9));
    }
    if (infeasible) {  // more ones than the conflicts below allow: a whole clique's
      const Index i = mb.add_row("need", 2.0, kInf);
      for (Index j = 0; j < 5; ++j) mb.add_coef(i, j, 1.0);
    }
    for (Index a = 0; a < n; ++a) {
      for (Index b = a + 1; b < n; ++b) {
        if (!(infeasible && b < 5) && rng() % 100 >= 65) continue;
        const Index i = mb.add_row("e" + std::to_string(a) + "_" + std::to_string(b), -kInf, 1.0);
        mb.add_coef(i, a, 1.0);
        mb.add_coef(i, b, 1.0);
      }
    }
    const Model m = mb.build();
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = 1 + det;
      params.deterministic = det != 0;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      SolveResult r[2];
      for (int on = 0; on < 2; ++on) {
        const milp_test::ScopedEnv sw("MILP_ROOT_ROW_SEED", on ? "1" : nullptr);
        const milp_test::ScopedEnv small("MILP_ROOT_ROW_SEED_ROWS", "1");
        const milp_test::ScopedEnv plain("MILP_PRESOLVE_OFF", "all");  // merged conflicts leave no tall root LP
        r[on] = solve(m, params);
      }
      CHECK(r[0].status == (infeasible ? Status::Infeasible : Status::Optimal));
      CHECK(r[1].status == r[0].status);
      CHECK(r[1].has_solution == r[0].has_solution);
      if (!r[0].has_solution || !r[1].has_solution) continue;
      CHECK_NEAR(r[1].objective, r[0].objective, 1e-6 * std::max(1.0, std::abs(r[0].objective)));
      CHECK(m.violation(r[1].x).max() <= 1e-6);
    }
  }
  const RowSeedCounts after = row_seed_counts();
  CHECK(after.tried > before.tried);
  CHECK(after.bases > before.bases);
}
