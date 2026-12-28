// Tests for the conflict search (heuristics/cdsearch.hpp). On small random pure-integer problems, with a budget
// that lets the search finish, it must find a point exactly when enumeration finds one and report infeasibility
// exactly otherwise: a learned clause that cut off a feasible point would show as a missed point or a wrong
// infeasibility. Every returned point must be feasible, the bounds must be restored exactly at every return to the
// root, and runs must be reproducible.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/heuristics/cdsearch.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

MipProblem build(const Model& m) {
  MipProblem p;
  bool ok = MipProblem::from_model(m, &p);
  REQUIRE(ok);
  return p;
}

// Random rows over binaries and small general integers; `tight` rows of each kind.
MipProblem random_ip(unsigned seed, int cols, int rows, bool general) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  for (int j = 0; j < cols; ++j) {
    const bool gen = general && rng() % 3 == 0;
    b.add_col("x" + std::to_string(j), static_cast<double>(rng() % 7) - 3.0, gen ? -1.0 : 0.0, gen ? 2.0 : 1.0,
              gen ? VarType::Integer : VarType::Binary);
  }
  for (int i = 0; i < rows; ++i) {
    const int len = 2 + static_cast<int>(rng() % 4);
    std::vector<int> js;
    std::vector<double> as;
    double lo = 0.0, hi = 0.0;
    for (int t = 0; t < len; ++t) {
      const int j = static_cast<int>(rng() % cols);
      if (std::find(js.begin(), js.end(), j) != js.end()) continue;
      const double a = static_cast<double>(1 + rng() % 4) * (rng() % 3 == 0 ? -1.0 : 1.0);
      js.push_back(j), as.push_back(a);
      lo += std::min(-a, 2 * a), hi += std::max(-a, 2 * a);  // generous range of the activity
    }
    const double mid = std::round(lo + (hi - lo) * (0.25 + 0.5 * static_cast<double>(rng() % 100) / 100.0));
    const int kind = static_cast<int>(rng() % 4);
    const Index r = kind == 0   ? b.add_row("r" + std::to_string(i), -kInf, mid)
                    : kind == 1 ? b.add_row("r" + std::to_string(i), mid, kInf)
                    : kind == 2 ? b.add_row("r" + std::to_string(i), mid, mid)
                                : b.add_row("r" + std::to_string(i), mid - 1.0, mid + 1.0);
    for (size_t t = 0; t < js.size(); ++t) b.add_coef(r, static_cast<Index>(js[t]), as[t]);
  }
  return build(b.build());
}

// Harder for propagation: long equality and narrow range rows over 16 columns; with `planted` the sides are
// taken from a hidden point (feasible), else at random (mostly infeasible, proven only by search).
MipProblem subset_rows(unsigned seed, bool planted, bool general) {
  std::mt19937 rng(seed);
  const int cols = 15 + static_cast<int>(rng() % 4), rows = 8 + static_cast<int>(rng() % 8);
  ModelBuilder b;
  std::vector<double> hidden(cols), lo(cols), hi(cols);
  for (int j = 0; j < cols; ++j) {
    const bool gen = general && rng() % 4 == 0;
    lo[j] = 0.0, hi[j] = gen ? 2.0 : 1.0;
    hidden[j] = lo[j] + static_cast<double>(rng() % static_cast<unsigned>(hi[j] - lo[j] + 1.0));
    b.add_col("x" + std::to_string(j), 0.0, lo[j], hi[j], gen ? VarType::Integer : VarType::Binary);
  }
  for (int i = 0; i < rows; ++i) {
    const int len = 5 + static_cast<int>(rng() % 4);
    std::vector<int> js;
    std::vector<double> as;
    double act = 0.0, amin = 0.0, amax = 0.0;
    for (int t = 0; t < len; ++t) {
      const int j = static_cast<int>(rng() % cols);
      if (std::find(js.begin(), js.end(), j) != js.end()) continue;
      const double a = rng() % 5 == 0 ? 2.0 : 1.0;  // cardinality-like rows: weak propagation
      js.push_back(j), as.push_back(a);
      act += a * hidden[j], amin += std::min(a * lo[j], a * hi[j]), amax += std::max(a * lo[j], a * hi[j]);
    }
    const double side = planted ? act : std::round(amin + (amax - amin) * static_cast<double>(30 + rng() % 40) / 100.0);
    const double width = 0.0;
    const Index r = b.add_row("r" + std::to_string(i), side - width, side);
    for (size_t t = 0; t < js.size(); ++t) b.add_coef(r, static_cast<Index>(js[t]), as[t]);
  }
  return build(b.build());
}

// Whether some integer point within the bounds satisfies all rows (odometer over the columns).
bool enumerate_feasible(const MipProblem& p) {
  const Index n = p.num_cols();
  std::vector<double> x(p.col_lb);
  for (;;) {
    if (p.max_violation(x) <= 1e-6) return true;
    Index j = 0;
    while (j < n && x[j] >= p.col_ub[j]) x[j] = p.col_lb[j], ++j;
    if (j == n) return false;
    x[j] += 1.0;
  }
}

}  // namespace

TEST(cdsearch_complete_on_small_problems) {
  int feasible = 0, infeasible = 0;
  long long conflicts = 0, learned = 0;
  for (unsigned seed = 1; seed <= static_cast<unsigned>(milp_test::sanitized_count(600, 4)); ++seed) {
    const bool general = seed % 2 == 0;
    MipProblem p = seed % 3 == 0 ? random_ip(seed, 9 + static_cast<int>(seed % 4), 3 + static_cast<int>(seed % 8), general)
                                 : subset_rows(seed, seed % 3 == 1, general);
    const bool want = enumerate_feasible(p);
    CdsLimits lim;
    lim.effort = 200000000;
    lim.seed = seed;
    lim.check = true;
    lim.minimize = (seed / 5) % 2 == 1;
    lim.restart_unit = 1 + static_cast<int>(seed % 5);  // frequent restarts: the root commit is exercised
    std::vector<double> x;
    CdsStats st;
    const bool got = conflict_search(p, lim, x, &st);
    CHECK(st.applicable);
    CHECK(!st.check_failed);
    CHECK(got == want);
    if (got) CHECK(p.max_violation(x) <= 1e-6);
    if (!got) CHECK(st.infeasible == !want);
    if (got) CHECK(!st.infeasible);
    (want ? feasible : infeasible)++;
    conflicts += st.conflicts, learned += st.learned;
  }
  std::printf("  cdsearch: %d feasible, %d infeasible, %lld conflicts, %lld learned\n", feasible, infeasible, conflicts, learned);
  CHECK(feasible >= milp_test::sanitized_count(100, 4));
  CHECK(infeasible >= milp_test::sanitized_count(100, 4));
  CHECK(learned > milp_test::sanitized_count(500, 4));
  CHECK(conflicts >= learned);
}

// Clauses over the length limit are not kept, only followed (jump back, other side as a decision). The search
// is then not complete, but what it returns must still be right: a point is feasible, and "infeasible" is
// claimed only when enumeration agrees.
TEST(cdsearch_long_clauses_sound) {
  int found = 0, missed = 0;
  long long longc = 0;
  for (unsigned seed = 1; seed <= 300; ++seed) {
    const bool general = seed % 2 == 0;
    MipProblem p = seed % 3 == 0 ? random_ip(seed, 9 + static_cast<int>(seed % 4), 3 + static_cast<int>(seed % 8), general)
                                 : subset_rows(seed, seed % 3 == 1, general);
    const bool want = enumerate_feasible(p);
    CdsLimits lim;
    lim.effort = 20000000;
    lim.seed = seed;
    lim.check = true;
    lim.max_lits = 1 + static_cast<Index>(seed % 3);
    std::vector<double> x;
    CdsStats st;
    const bool got = conflict_search(p, lim, x, &st);
    CHECK(!st.check_failed);
    if (got) CHECK(want && p.max_violation(x) <= 1e-6);
    if (st.infeasible) CHECK(!want && !got);
    if (want) (got ? found : missed)++;
    longc += st.long_clauses;
  }
  std::printf("  cdsearch long clauses: %d found, %d missed, %lld long clauses\n", found, missed, longc);
  CHECK(longc > 500);
  CHECK(found > 5 * missed);
}

TEST(cdsearch_reproducible_and_hint) {
  for (unsigned seed = 1; seed <= 40; ++seed) {
    MipProblem p = random_ip(1000 + seed, 30, 34, seed % 2 == 0);
    CdsLimits lim;
    lim.effort = 20000000;
    lim.seed = seed;
    std::vector<double> x1, x2;
    CdsStats s1, s2;
    const bool g1 = conflict_search(p, lim, x1, &s1), g2 = conflict_search(p, lim, x2, &s2);
    CHECK(g1 == g2);
    CHECK(s1.effort == s2.effort && s1.conflicts == s2.conflicts && s1.decisions == s2.decisions);
    if (g1) {
      CHECK(x1 == x2);
      // Started from a feasible point, the search walks straight to it.
      CdsLimits hl = lim;
      hl.hint = &x1;
      std::vector<double> y;
      CdsStats sh;
      CHECK(conflict_search(p, hl, y, &sh));
      CHECK(sh.conflicts == 0);
      CHECK(y == x1);
    }
  }
}

namespace {

// The least objective over the integer points that satisfy all rows (kInf: none), in steps of the prover.
double enumerate_best(const MipProblem& p, const CdsProver& pr) {
  const Index n = p.num_cols();
  std::vector<double> x(p.col_lb);
  double best = kInf;
  for (;;) {
    if (pr.units(x) < best && p.max_violation(x) <= 1e-6) best = pr.units(x);
    Index j = 0;
    while (j < n && x[j] >= p.col_ub[j]) x[j] = p.col_lb[j], ++j;
    if (j == n) return best;
    x[j] += 1.0;
  }
}

// Two dense equality rows over binaries, which hold at a hidden point or miss it by one: dozens of conflicts.
MipProblem dense_equalities(unsigned seed) {
  std::mt19937 rng(seed * 31u + 7u);
  ModelBuilder b;
  const int n = 12 + static_cast<int>(rng() % 3);
  std::vector<double> hidden(static_cast<size_t>(n));
  for (int j = 0; j < n; ++j) {
    b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary);
    hidden[j] = static_cast<double>(rng() % 2);
  }
  for (int i = 0; i < 2; ++i) {
    std::vector<double> a(static_cast<size_t>(n));
    double act = i == 0 && seed % 4 == 0 ? 1.0 : 0.0;
    for (int j = 0; j < n; ++j) a[j] = static_cast<double>(rng() % 40) - 4.0, act += a[j] * hidden[j];
    const Index r = b.add_row("e" + std::to_string(i), act, act);
    for (int j = 0; j < n; ++j) {
      if (a[j] != 0.0) b.add_coef(r, j, a[j]);
    }
  }
  return build(b.build());
}

// Those, and the models of cdsearch_complete_on_small_problems, with an objective: small costs times a step. In half
// of them the rows are multiplied by a number of their own, with rounding errors (relative 1e-13) in every coefficient
// and the sides up to 5e-7 too tight, which the tolerance allows: as presolve may leave them, and worse.
MipProblem with_costs(unsigned seed) {
  const bool general = seed % 4 < 2;
  MipProblem p = seed % 3 == 0   ? random_ip(seed, 8 + static_cast<int>(seed % 4), 3 + static_cast<int>(seed % 8), general)
                 : seed % 3 == 1 ? dense_equalities(seed)
                                 : subset_rows(seed, seed % 6 != 2, general);
  std::mt19937 rng(seed * 7919u + 5u);
  const double steps[] = {1.0, 3.0, 0.5, 0.75, 1000.0};
  const double step = steps[seed % 5];
  for (double& c : p.cost) c = step * (static_cast<double>(rng() % 15) - 5.0);
  if (seed % 2 == 0) {
    const double units[] = {1.0, 0.25, 1.0 / 3.0, 1.0 / 7.0, 0.01, 2.5, 1.0 / 3.0 / 7.0};
    std::vector<double> unit(static_cast<size_t>(p.num_rows()));
    for (Index i = 0; i < p.num_rows(); ++i) {
      unit[i] = units[rng() % 7];
      const double tight = 1e-7 * static_cast<double>(rng() % 6);
      p.row_lb[i] = p.row_lb[i] * unit[i] + tight, p.row_ub[i] = p.row_ub[i] * unit[i] - tight;
    }
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        p.A.value[k] *= unit[p.A.index[k]] * (1.0 + 1e-13 * (static_cast<double>(rng() % 21) - 10.0));
      }
    }
  }
  return p;
}

}  // namespace

// The prover against full enumeration, with the objective row: run in pieces from no solution, each point it finds
// tightens the row, and it ends with the optimal value, or without a point exactly where there is none.
TEST(cdprover_matches_enumeration) {
  int optimal = 0, infeasible = 0, points = 0;
  long long conflicts = 0, pieces = 0;
  for (unsigned seed = 1; seed <= static_cast<unsigned>(milp_test::sanitized_count(300, 10)); ++seed) {
    const MipProblem p = with_costs(seed);
    CdsLimits lim;
    lim.seed = seed;
    lim.check = true;
    lim.restart_unit = 1 + static_cast<int>(seed % 5);
    std::string why;
    const auto pr = CdsProver::make(p, lim, &why);
    REQUIRE(pr != nullptr);
    const double want = enumerate_best(p, *pr);
    const long long piece = seed % 4 == 0 ? 1000000000LL : 200 + 97 * static_cast<long long>(seed % 50);
    double best = kInf;
    for (int k = 0; k < 2000000 && pr->state() != CdsProver::State::Empty; ++k) {
      const CdsProver::State s = pr->advance(piece);
      ++pieces;
      REQUIRE(s != CdsProver::State::GaveUp);
      if (s != CdsProver::State::Point) continue;
      const double u = pr->units(pr->point());
      CHECK(p.max_violation(pr->point()) <= 1e-6);
      CHECK(u < pr->below());
      CHECK(u < best);
      best = u;
      pr->tighten(u);
      CHECK(pr->below() == u);
      ++points;
    }
    CHECK(pr->state() == CdsProver::State::Empty);
    CHECK(!pr->stats().check_failed);
    CHECK(best == want);
    (want < kInf ? optimal : infeasible)++;
    conflicts += pr->stats().conflicts;
  }
  std::printf("  cdprover: %d optimal, %d infeasible, %d points, %lld conflicts, %lld pieces\n", optimal, infeasible,
              points, conflicts, pieces);
  CHECK(optimal >= milp_test::sanitized_count(100, 20));
  CHECK(infeasible >= milp_test::sanitized_count(30, 30));
  CHECK(points > optimal);
}

// Told the optimal value, it proves it; told a value that is not optimal, it finds the better point and proves nothing.
TEST(cdprover_wrong_best_refuted) {
  int proved = 0, refuted = 0;
  for (unsigned seed = 1; seed <= static_cast<unsigned>(milp_test::sanitized_count(200, 10)); ++seed) {
    const MipProblem p = with_costs(seed);
    CdsLimits lim;
    lim.seed = seed + 11;
    const auto ref = CdsProver::make(p, lim);
    REQUIRE(ref != nullptr);
    const double want = enumerate_best(p, *ref);
    if (!(want < kInf)) continue;
    const auto right = CdsProver::make(p, lim), wrong = CdsProver::make(p, lim);
    right->tighten(want);
    CHECK(right->advance(1000000000LL) == CdsProver::State::Empty);
    ++proved;
    wrong->tighten(want + 1.0 + static_cast<double>(seed % 3));
    REQUIRE(wrong->advance(1000000000LL) == CdsProver::State::Point);
    CHECK(wrong->units(wrong->point()) >= want);
    CHECK(wrong->units(wrong->point()) < wrong->below());
    CHECK(p.max_violation(wrong->point()) <= 1e-6);
    ++refuted;
  }
  std::printf("  cdprover: %d optimal values proved, %d wrong ones refuted\n", proved, refuted);
  CHECK(proved >= milp_test::sanitized_count(80, 20));
}

// A better solution from outside tightens the row in the middle of the search: the clauses stay, the answer is the same.
TEST(cdprover_tightened_midway) {
  int midway = 0;
  long long kept = 0;
  for (unsigned seed = 1; seed <= static_cast<unsigned>(milp_test::sanitized_count(200, 10)); ++seed) {
    const MipProblem p = with_costs(seed);
    CdsLimits lim;
    lim.seed = seed;
    lim.check = true;
    const auto pr = CdsProver::make(p, lim);
    REQUIRE(pr != nullptr);
    const double want = enumerate_best(p, *pr);
    if (!(want < kInf)) continue;
    // From a solution 6 steps off, 4, 2, 1 steps off and the optimum come one after the other.
    double best = want + 6.0;
    pr->tighten(best);
    for (const double off : {4.0, 2.0, 1.0, 0.0}) {
      for (int k = 0; k < 3 && pr->state() == CdsProver::State::Open; ++k) {
        if (pr->advance(400) == CdsProver::State::Point) {
          best = std::min(best, pr->units(pr->point()));
          pr->tighten(best);
        }
      }
      CHECK(pr->state() != CdsProver::State::Empty || best == want);
      if (want + off < best && pr->state() == CdsProver::State::Open) {
        const long long learned = pr->stats().learned;
        midway += learned > 0;
        kept += learned;
        best = want + off;
        pr->tighten(best);
        CHECK(pr->stats().learned == learned);
        CHECK(pr->below() == best);
      }
    }
    while (pr->state() == CdsProver::State::Open) {
      if (pr->advance(100000) == CdsProver::State::Point) {
        best = std::min(best, pr->units(pr->point()));
        pr->tighten(best);
      }
    }
    CHECK(pr->state() == CdsProver::State::Empty);
    CHECK(!pr->stats().check_failed);
    CHECK(best == want);
  }
  std::printf("  cdprover: row tightened %d times after %lld learned clauses\n", midway, kept);
  CHECK(midway >= milp_test::sanitized_count(50, 25));
}

// In pieces of any size it does what it does in one go.
TEST(cdprover_pieces_change_nothing) {
  for (unsigned seed = 1; seed <= 60; ++seed) {
    const MipProblem p = with_costs(seed);
    CdsLimits lim;
    lim.seed = seed;
    const auto a = CdsProver::make(p, lim), b = CdsProver::make(p, lim);
    REQUIRE(a != nullptr && b != nullptr);
    const CdsProver::State end = a->advance(1000000000LL);
    CdsProver::State s = CdsProver::State::Open;
    while (s == CdsProver::State::Open) s = b->advance(1 + static_cast<long long>(seed % 7) * 50);
    CHECK(s == end);
    CHECK(a->stats().conflicts == b->stats().conflicts && a->stats().decisions == b->stats().decisions);
    CHECK(a->stats().effort == b->stats().effort);
    if (end == CdsProver::State::Point) CHECK(a->point() == b->point());
  }
}

// Large integral data, just within the sums the prover allows: exact where a tolerance of 1e-6 of the activity would
// let rows that miss by 1 pass (and bounds be off by many units). All seeds in a sanitizer build too: about 1 in 10 is
// infeasible, the first is seed 23, and the 200 take a tenth of a second there.
TEST(cdprover_exact_on_large_data) {
  int optimal = 0, infeasible = 0;
  for (unsigned seed = 1; seed <= 200; ++seed) {
    std::mt19937 rng(seed);
    ModelBuilder b;
    const int n = 10;
    const double big = 1e12 + static_cast<double>(rng() % 1000);
    std::vector<double> a(n), hidden(n);
    double act = 0.0;
    for (int j = 0; j < n; ++j) {
      b.add_col("x" + std::to_string(j), static_cast<double>(rng() % 9) - 4.0, 0.0, 1.0, VarType::Binary);
      a[j] = big + static_cast<double>(rng() % 40);
      hidden[j] = static_cast<double>(rng() % 2);
      act += a[j] * hidden[j];
    }
    // An equality that only exact sums can judge: subsets of one size differ by a few units in 1e13.
    const Index r = b.add_row("r", act + static_cast<double>(seed % 3), act + static_cast<double>(seed % 3));
    for (int j = 0; j < n; ++j) b.add_coef(r, j, a[j]);
    const MipProblem p = build(b.build());
    double want = kInf;
    CdsLimits lim;
    lim.seed = seed;
    const auto pr = CdsProver::make(p, lim);
    REQUIRE(pr != nullptr);
    for (int mask = 0; mask < (1 << n); ++mask) {
      std::vector<double> x(n);
      double s = 0.0;
      for (int j = 0; j < n; ++j) x[j] = (mask >> j) & 1, s += a[j] * x[j];
      if (s == p.row_ub[0]) want = std::min(want, pr->units(x));
    }
    double best = kInf;
    while (pr->state() == CdsProver::State::Open) {
      if (pr->advance(100000) != CdsProver::State::Point) continue;
      double s = 0.0;
      for (int j = 0; j < n; ++j) s += a[j] * pr->point()[j];
      CHECK(s == p.row_ub[0]);
      best = pr->units(pr->point());
      pr->tighten(best);
    }
    CHECK(pr->state() == CdsProver::State::Empty);
    CHECK(best == want);
    (want < kInf ? optimal : infeasible)++;
  }
  std::printf("  cdprover on large data: %d optimal, %d infeasible\n", optimal, infeasible);
  CHECK(optimal >= 60);
  CHECK(infeasible >= 10);
}

namespace {

struct TestRow {
  std::vector<double> a;
  double lo, hi;
};

MipProblem from_rows(const std::vector<double>& cost, double ub, const std::vector<TestRow>& rows) {
  ModelBuilder b;
  for (size_t j = 0; j < cost.size(); ++j) b.add_col("x" + std::to_string(j), cost[j], 0.0, ub, VarType::Integer);
  for (size_t i = 0; i < rows.size(); ++i) {
    const Index r = b.add_row("r" + std::to_string(i), rows[i].lo, rows[i].hi);
    for (size_t j = 0; j < cost.size(); ++j) {
      if (rows[i].a[j] != 0.0) b.add_coef(r, static_cast<Index>(j), rows[i].a[j]);
    }
  }
  return build(b.build());
}

// The feasible points (within the search's tolerance of 1e-6 per row) of least objective below `threshold`; how many
// feasible points there are.
struct Enumerated {
  int feasible = 0, better = 0;
  double best = kInf;
  std::vector<double> x;
};
Enumerated enumerate_values(const MipProblem& p, double threshold = kInf) {
  Enumerated e;
  std::vector<double> x(p.col_lb);
  for (;;) {
    if (p.max_violation(x) <= 1e-6) {
      const double v = p.objective(x) - p.offset;
      ++e.feasible;
      e.better += v < threshold;
      if (v < e.best) e.best = v, e.x = x;
    }
    size_t j = 0;
    while (j < x.size() && x[j] >= p.col_ub[j]) x[j] = p.col_lb[j], ++j;
    if (j == x.size()) return e;
    x[j] += 1.0;
  }
}

// What the search prunes from on, for costs that are not integral (Search::prune_threshold).
double pruned_from(double v) { return v - std::max(1e-9, 1e-9 * std::abs(v)); }

}  // namespace

// Models that have a point only through the fraction of a coefficient or a side: the relaxation has to keep it. Each
// says so itself: with coefficients and sides rounded the plain way it would be empty.
TEST(cdprover_keeps_what_a_fraction_holds) {
  struct Case {
    const char* what;
    std::vector<double> cost;
    double ub;
    std::vector<TestRow> rows;
  };
  const double third = 1.0 / 3.0;
  const std::vector<Case> cases = {
      {"0.334 + 0.333 + 0.333 = 1", {1, 1, 1}, 1, {{{0.334, 0.333, 0.333}, 1.0, kInf}}},
      {"the side 1.998, where 1s would give 1", {1, 1}, 1, {{{0.999, 0.999}, -kInf, 1.998}, {{1, 1}, 2, kInf}}},
      {"a side missed by half the tolerance", {1, 1}, 1, {{{1, 1}, -kInf, 1.9999995}, {{1, 1}, 2, kInf}}},
      {"the same from below", {1, 1}, 1, {{{1, 1}, 2.0000005, kInf}}},
      {"thirds whose sum rounds below 1", {1, 1, 1}, 1, {{{third, third, third}, 1.0, 1.0}}},
      {"thirds off by 1e-10, an equality", {1, 1, 1}, 3, {{{third + 1e-10, third - 1e-10, third}, 3.0, 3.0}}},
      {"a coefficient just below 2", {1, 1}, 4, {{{1.9999999, 1}, -kInf, 7.9999996}, {{1, 0}, 4, kInf}}},
      {"a small coefficient that is left out", {-1, 1}, 1, {{{1, -1e-5}, -kInf, 0.99999}, {{1, 0}, 1, kInf}}},
      {"decimals on an equality", {1, 2, 3}, 5, {{{0.1, 0.2, 0.7}, 2.6, 2.6}, {{0, 0, 1}, 3, kInf}}},
      {"bnatt400's row, tight", {1, 1, 1}, 1, {{{0.33299999981054, 0.66599999991044, 0.90000000000044}, 1.89899999972142, kInf}}},
  };
  for (const Case& c : cases) {
    const MipProblem p = from_rows(c.cost, c.ub, c.rows);
    const Enumerated e = enumerate_values(p);
    std::string why;
    const auto pr = CdsProver::make(p, CdsLimits{}, &why);
    if (pr == nullptr) std::printf("  %s: refused, %s\n", c.what, why.c_str());
    REQUIRE(pr != nullptr);
    CHECK(e.feasible > 0);
    CHECK(pr->relaxed().rows > 0);
    CHECK(pr->relaxed().move > 0.0 && pr->relaxed().move <= 0.01);
    double best = kInf;
    while (pr->state() != CdsProver::State::Empty) {
      REQUIRE(pr->advance(1000000) != CdsProver::State::GaveUp);
      if (pr->state() == CdsProver::State::Point) best = pr->units(pr->point()), pr->tighten(best);
    }
    if (!(best <= pr->units(e.x))) std::printf("  %s: lost (%g, best %g)\n", c.what, best, pr->units(e.x));
    CHECK(best <= pr->units(e.x));  // "no point" came only after the best point, or one of the relaxation past it
  }
}

// The same at random: a hidden point, coefficients off their multiples by up to 1e-3 of one, and sides exactly at the
// hidden point's sums, or up to 9e-7 past them. "No point" is never said where there is one.
TEST(cdprover_random_fractions) {
  int alone = 0, only_better = 0, taken = 0, proofs = 0, weak = 0, kept = 0;
  const int count = milp_test::sanitized_count(12000, 10);
  for (int seed = 1; seed <= count; ++seed) {
    std::mt19937 rng(static_cast<unsigned>(seed) * 6271u + 3u);
    const int n = 3 + static_cast<int>(rng() % 3), m = 2 + static_cast<int>(rng() % 3);
    const double ub = 1.0 + static_cast<double>(rng() % 3);
    const double units[] = {1.0, 0.1, 1.0 / 3.0, 0.001, 2.5, 1.0 / 7.0};
    const double offs[] = {0.0, 1e-12, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3};
    std::vector<double> hidden(static_cast<size_t>(n)), cost(static_cast<size_t>(n));
    for (double& h : hidden) h = static_cast<double>(rng() % static_cast<unsigned>(ub + 1.0));
    const double cost_unit = units[rng() % 6];
    for (double& c : cost) c = cost_unit * (static_cast<double>(rng() % 21) - 10.0);
    std::vector<TestRow> rows;
    for (int i = 0; i < m; ++i) {
      const double unit = units[rng() % 6], off = offs[rng() % 7];
      TestRow r;
      double act = 0.0;
      for (int j = 0; j < n; ++j) {
        const double wobble = off * (static_cast<double>(rng() % 2001) / 1000.0 - 1.0);
        r.a.push_back(unit * (static_cast<double>(rng() % 15) - 5.0 + wobble));
        act += r.a.back() * hidden[j];
      }
      const double past = rng() % 2 ? 9e-7 * static_cast<double>(rng() % 1000) / 1000.0 : 0.0;
      const unsigned kind = rng() % 3;
      r.lo = kind == 0 ? -kInf : act + (kind == 1 ? past : 0.0);
      r.hi = kind == 1 ? kInf : act - (kind == 0 ? past : 0.0);
      rows.push_back(std::move(r));
    }
    const MipProblem p = from_rows(cost, ub, rows);
    const Enumerated e = enumerate_values(p);
    REQUIRE(e.feasible > 0);
    alone += e.feasible == 1;
    CdsLimits lim;
    lim.seed = static_cast<unsigned>(seed);
    lim.check = true;
    // Without a solution: "no point" would be wrong.
    const auto first = CdsProver::make(p, lim);
    if (first == nullptr) continue;
    ++taken;
    CHECK(first->advance(1000000000LL) == CdsProver::State::Point);
    // From the worst feasible point on, as the search would: whatever better is left has to be found.
    const auto pr = CdsProver::make(p, lim);
    std::vector<double> x = e.x;
    {
      MipProblem q = p;
      for (double& c : q.cost) c = -c;
      x = enumerate_values(q).x;
    }
    for (;;) {
      const double inc = p.objective(x) - p.offset;
      const Enumerated left = enumerate_values(p, pruned_from(inc));
      only_better += left.better == 1;
      pr->cut(x, pruned_from(inc));
      if (pr->state() != CdsProver::State::Open) break;  // its row is as it was: too weak for a proof
      const CdsProver::State s = pr->advance(1000000000LL);
      if (s == CdsProver::State::Empty) {
        CHECK(left.better == 0);
        ++proofs;
        break;
      }
      REQUIRE(s == CdsProver::State::Point);
      if (p.max_violation(pr->point()) > 1e-6 || !(p.objective(pr->point()) - p.offset < inc)) {
        ++weak;  // a point of the relaxation only: no proof, no answer
        break;
      }
      x = pr->point();
      ++kept;
    }
  }
  std::printf("  cdprover fractions: %d of %d models taken, %d with one feasible point, %d times one better point; %d"
              " proofs, %d points, %d without an answer\n", taken, count, alone, only_better, proofs, kept, weak);
  CHECK(taken >= milp_test::sanitized_count(2000, 10));
  CHECK(alone >= milp_test::sanitized_count(2000, 10));
  CHECK(only_better >= milp_test::sanitized_count(500, 10));
  CHECK(proofs >= milp_test::sanitized_count(2000, 10));
  CHECK(weak > 0 || count < 12000);
}

// Rows that only their fractions make empty, by less than the relaxation gives away: it finds a point that the model
// refuses. No proof, and no wrong one.
TEST(cdprover_too_weak_is_no_proof) {
  // (1 + 1e-5) x + y <= 2.000005 and x + y >= 2 over binaries: missed by 5e-6, and 1e-5 times 2 is given away.
  const MipProblem p = from_rows({1, 1}, 1, {{{1.00001, 1}, -kInf, 2.000005}, {{1, 1}, 2, kInf}});
  CHECK(enumerate_values(p).feasible == 0);
  const auto pr = CdsProver::make(p, CdsLimits{});
  REQUIRE(pr != nullptr);
  CHECK(pr->relaxed().rows == 1);
  REQUIRE(pr->advance(1000000) == CdsProver::State::Point);
  CHECK(p.max_violation(pr->point()) > 1e-6);
  // Costs off their step by 1e-4: the relaxed row still holds the best solution. The prover finds it again, and never
  // says that nothing better exists.
  const MipProblem q = from_rows({1.0001, 0.9999, 3.14159265358979e-4, std::sqrt(2.0) * 1e-4}, 1, {{{1, 1, 1, 1}, 1, 1}});
  const auto po = CdsProver::make(q, CdsLimits{});
  REQUIRE(po != nullptr);
  CHECK(po->relaxed().cost_move > 0.0);
  const std::vector<double> best = enumerate_values(q).x;
  po->cut(best, pruned_from(q.objective(best)));
  CHECK(po->units(best) < po->below());
  REQUIRE(po->advance(1000000) == CdsProver::State::Point);
  CHECK(!(q.objective(po->point()) < q.objective(best)));
}

// Costs without an exact step (tenths, thirds, hundredths with rounding): the relaxed objective row proves the optimum
// against the threshold that the search prunes from, and refutes a solution that is not optimal.
TEST(cdprover_relaxed_objective) {
  int proved = 0, refuted = 0, relaxed = 0;
  const int count = milp_test::sanitized_count(300, 10);
  for (int seed = 1; seed <= count; ++seed) {
    MipProblem p = with_costs(static_cast<unsigned>(seed));
    std::mt19937 rng(static_cast<unsigned>(seed) * 127u + 1u);
    const double units[] = {0.1, 1.0 / 3.0, 0.01, 0.7, 12.34};
    const double unit = units[seed % 5], noise = seed % 2 ? 0.0 : 1e-14;
    for (double& c : p.cost) {
      c = unit * (static_cast<double>(rng() % 15) - 5.0) * (1.0 + noise * (static_cast<double>(rng() % 21) - 10.0));
    }
    const Enumerated e = enumerate_values(p);
    if (e.feasible == 0) continue;
    CdsLimits lim;
    lim.seed = static_cast<unsigned>(seed);
    const auto pr = CdsProver::make(p, lim), wrong = CdsProver::make(p, lim);
    REQUIRE(pr != nullptr && wrong != nullptr);
    relaxed += pr->relaxed().cost_move > 0.0;
    pr->cut(e.x, pruned_from(e.best));
    CHECK(pr->advance(1000000000LL) == CdsProver::State::Empty);
    CHECK(pr->units(e.x) >= pr->below());
    ++proved;
    MipProblem q = p;
    for (double& c : q.cost) c = -c;
    const std::vector<double> worst = enumerate_values(q).x;
    const double v = p.objective(worst) - p.offset;
    if (!(e.best < pruned_from(v))) continue;
    wrong->cut(worst, pruned_from(v));
    REQUIRE(wrong->advance(1000000000LL) == CdsProver::State::Point);
    CHECK(p.objective(wrong->point()) - p.offset < v);
    CHECK(p.max_violation(wrong->point()) <= 1e-6);
    ++refuted;
  }
  std::printf("  cdprover relaxed objective: %d of them relaxed, %d optimal values proved, %d wrong ones refuted\n",
              relaxed, proved, refuted);
  CHECK(proved >= milp_test::sanitized_count(100, 10));
  CHECK(refuted >= milp_test::sanitized_count(60, 10));
  CHECK(relaxed >= milp_test::sanitized_count(80, 10));
}

// No prover where its arithmetic would not be exact.
TEST(cdprover_guard) {
  // x + a y >= side over integers in [0, 3], cost (c, 1); one of the parts replaced.
  const auto make = [](double a, double side, double c, double ub, VarType type) {
    ModelBuilder b;
    b.add_col("x", c, 0.0, 3.0, VarType::Integer);
    b.add_col("y", 1.0, 0.0, ub, type);
    const Index r = b.add_row("r", side, kInf);
    b.add_coef(r, 0, 1.0), b.add_coef(r, 1, a);
    return build(b.build());
  };
  const auto why = [](const MipProblem& p) {
    std::string s;
    const auto pr = CdsProver::make(p, CdsLimits{}, &s);
    CHECK((pr == nullptr) == !s.empty());
    if (!s.empty()) std::printf("  refused: %s\n", s.c_str());
    return s;
  };
  const VarType I = VarType::Integer;
  CHECK(why(make(2.0, 2.0, 1.0, 3.0, I)).empty());
  CHECK(why(make(2.0, 2.0, 0.5, 3.0, I)).empty());  // the step 0.5
  // Rows with a step: integral once multiplied (by 2, 3, 10). Any side will do.
  CHECK(why(make(0.5, 1.75, 1.0, 3.0, I)).empty());
  CHECK(why(make(1.0 / 3.0, 2.0, 1.0, 3.0, I)).empty());
  CHECK(why(make(0.1, 1.05, 1.0, 3.0, I)).empty());
  {  // a row of bnatt400 after presolve: the step 0.009 under errors of 2e-10
    ModelBuilder b;
    const double coef[] = {-0.333, -0.333, 0.33299999981054007, 0.66599999991044001, 0.90000000000044, 0.33299999984384004};
    for (int j = 0; j < 6; ++j) b.add_col("x" + std::to_string(j), 1.0, 0.0, 1.0, VarType::Binary);
    const Index r = b.add_row("r", -kInf, 4.4000914023456517e-13);
    for (int j = 0; j < 6; ++j) b.add_coef(r, j, coef[j]);
    CHECK(why(build(b.build())).empty());
  }
  // Without one: no multiple up to 1e4 is integral within what may be lost.
  CHECK(why(make(std::sqrt(2.0), 2.0, 1.0, 3.0, I)).find("fractional coefficient") != std::string::npos);
  CHECK(why(make(3.14159265358979, 2.0, 1.0, 3.0, I)).find("fractional coefficient") != std::string::npos);
  CHECK(why(make(std::ldexp(1.0, -14), 2.0, 1.0, 1000.0, I)).find("fractional coefficient") != std::string::npos);
  CHECK(why(make(std::ldexp(1.0, -14), 2.0, 1.0, 3.0, I)).empty());  // left out: it is worth 2e-4 at most
  CHECK(why(make(1.001, 2.0, 1.0, 3.0, I)).empty());  // a step of 0.001: the multiple 1000
  CHECK(why(make(1.0 + 1e-5, 2.0, 1.0, 3.0, I)).empty());  // no step, but as 1 it moves the side by 4e-5 only
  CHECK(why(make(2.0, 2.0, 1.0, 3.0, VarType::Continuous)).find("continuous") != std::string::npos);
  CHECK(why(make(2.0, 2.0, 1.0, kInf, I)).find("no bound") != std::string::npos);
  CHECK(why(make(2.0, 2.0, 1.0 / 3.0, 3.0, I)).empty());  // no exact step: relaxed
  CHECK(why(make(2.0, 2.0, std::sqrt(2.0), 3.0, I)).find("objective") != std::string::npos);
  // Sums: 2^50 (3 + 1) + 3 + 1 passes 2^52, so would 2^53 itself; 2^49 does not.
  CHECK(why(make(std::ldexp(1.0, 50), 2.0, 1.0, 3.0, I)).find("2^53") != std::string::npos);
  CHECK(why(make(std::ldexp(1.0, 53), 2.0, 1.0, 3.0, I)).find("2^53") != std::string::npos);
  CHECK(why(make(std::ldexp(1.0, 49), 2.0, 1.0, 3.0, I)).empty());
  CHECK(why(make(2.0, std::ldexp(1.0, 53), 1.0, 3.0, I)).find("2^53") != std::string::npos);
  CHECK(why(make(2.0, 2.0, std::ldexp(1.0, 53), 3.0, I)).find("objective") != std::string::npos);
  // Each side of its own: one that is not a number is refused, beside a good one too, and so is a large one.
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::ldexp(1.0, 53)}) {
    MipProblem p = make(2.0, 2.0, 1.0, 3.0, I);
    p.row_ub[0] = bad;
    CHECK(why(p).find("2^53") != std::string::npos);
    p.row_lb[0] = -bad, p.row_ub[0] = 9.0;
    CHECK(why(p).find("2^53") != std::string::npos);
  }
  // The tolerance of a row with a step is the search's: k (nnz + 1) eps sum |a_j x_j|, where that is above 1e-6.
  {
    milp_test::ScopedEnv k("MILP_INT_SLACK_K", "1e14");
    CHECK(why(make(0.5, 1.75, 1.0, 3.0, I)).find("fractional coefficient") != std::string::npos);
    CHECK(why(make(2.0, 2.0, 1.0, 3.0, I)).empty());  // integral: nothing to round
    k.set("MILP_INT_SLACK_K", "2");
    CHECK(why(make(0.5, 1.75, 1.0, 3.0, I)).empty());
  }
}

TEST(cdsearch_out_of_scope) {
  ModelBuilder b;
  b.add_col("x", 1.0, 0, 1, VarType::Binary);
  b.add_col("y", 1.0, 0, 5, VarType::Continuous);
  const Index r = b.add_row("r", 1.0, kInf);
  b.add_coef(r, 0, 1.0), b.add_coef(r, 1, 1.0);
  MipProblem p = build(b.build());
  std::vector<double> x;
  CdsStats st;
  CHECK(!conflict_search(p, CdsLimits{}, x, &st));
  CHECK(!st.applicable && !st.infeasible);
}
