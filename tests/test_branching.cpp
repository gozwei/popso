// Tests for the branching score corrections (Shah-Dey), the probabilistic lookahead stopping
// rule (Mexi et al.) and the strong-branching probe pair (MILP_SB_PAIRSTOP) in search/branch_score.hpp.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/branch_score.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Expected tree size of the abstract model after one more strong-branching call minus the current
// one, computed directly: t_i = 2^(d*+1) - 1 + 2i, E[t_{i+1}] = sum_d (2^(d+1) - 1) P(min(d*, D) = d)
// + 2(i+1) with P(D <= d) = P(g >= G / d).
double expected_change(const LookaheadSample& s, double G, double best_g, int dist) {
  const int dstar = static_cast<int>(std::ceil(G / best_g));
  double e = 0.0, below = 0.0;
  for (int d = 1; d < dstar; ++d) {
    const double pd = s.survival(G / d, dist) - (d > 1 ? s.survival(G / (d - 1), dist) : 0.0);
    e += (std::ldexp(1.0, d + 1) - 1.0) * pd;
    below += pd;
  }
  e += (std::ldexp(1.0, dstar + 1) - 1.0) * (1.0 - below);
  return e + 2.0 - (std::ldexp(1.0, dstar + 1) - 1.0);
}

// probe_pair with child gains g_dn / g_up: the result and the directions probed, in order.
ProbePair pair_of(bool stop, int n_dn, int n_up, double g_dn, double g_up, std::vector<int>* order) {
  order->clear();
  return probe_pair(stop, n_dn, n_up, [&](int dir) {
    order->push_back(dir);
    return dir < 0 ? g_dn : g_up;
  });
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Random integer programs with equality rows: integers in [0, 3], rows sum a x = b (a in 1..9) through a random
// point; with odd_row, row 0 has even coefficients and an odd right-hand side (no integer point, the LP is
// feasible). Children of a branching are often infeasible on one side or on both.
Model equality_ip(std::mt19937& rng, int n, int m, bool odd_row) {
  ModelBuilder b;
  std::uniform_int_distribution<int> cost(-5, 9), coef(1, 9), val(0, 3);
  std::vector<double> x0;
  for (int j = 0; j < n; ++j) {
    b.add_col("x" + std::to_string(j), cost(rng), 0.0, 3.0, VarType::Integer);
    x0.push_back(val(rng));
  }
  for (int r = 0; r < m; ++r) {
    std::vector<std::pair<Index, double>> terms;
    for (int j = 0; j < n; ++j)
      if (rng() % 3 != 0) terms.emplace_back(j, (odd_row && r == 0 ? 2 : 1) * coef(rng));
    if (terms.empty()) continue;
    double act = 0.0;
    for (auto& t : terms) act += t.second * x0[t.first];
    if (odd_row && r == 0) act += 1.0;
    const Index row = b.add_row("r" + std::to_string(r), act, act);
    for (auto& t : terms) b.add_coef(row, t.first, t.second);
  }
  return b.build();
}

}  // namespace

TEST(branch_score_plain_is_product) {
  BranchScoreRule r;
  CHECK_NEAR(branch_score(2.0, 3.0, r), 6.0, 1e-12);
  CHECK_NEAR(branch_score(0.0, 3.0, r), 3e-6, 1e-15);
  // Plain scores do not cap: a gain beyond any gap counts in full.
  r.gap = 1.0;
  CHECK_NEAR(branch_score(10.0, 3.0, r), 30.0, 1e-12);
}

TEST(branch_score_capped_gains) {
  BranchScoreRule r;
  r.cap = true;
  r.gap = 5.0;
  CHECK_NEAR(branch_score(10.0, 3.0, r), 15.0, 1e-12);
  CHECK_NEAR(branch_score(kInf, 3.0, r), 15.0, 1e-12);  // a pruned child counts the gap
  CHECK_NEAR(branch_score(kInf, kInf, r), 25.0, 1e-12);
  // Without an incumbent nothing is capped.
  r.gap = kInf;
  CHECK_NEAR(branch_score(10.0, 3.0, r), 30.0, 1e-12);
  // A capped candidate no longer beats a balanced one it would win against in the product.
  r.gap = 4.0;
  BranchScoreRule plain;
  CHECK(branch_score(100.0, 1.0, plain) > branch_score(3.0, 3.0, plain));
  CHECK(branch_score(100.0, 1.0, r) < branch_score(3.0, 3.0, r));
}

TEST(branch_score_minmax_exponents) {
  BranchScoreRule r;
  r.minmax = true;
  CHECK_NEAR(branch_score(2.0, 8.0, r), std::pow(2.0, 0.3) * std::pow(8.0, 0.7), 1e-12);
  CHECK_NEAR(branch_score(8.0, 2.0, r), std::pow(2.0, 0.3) * std::pow(8.0, 0.7), 1e-12);
  r.cap = true;
  r.gap = 4.0;
  CHECK_NEAR(branch_score(2.0, 8.0, r), std::pow(2.0, 0.3) * std::pow(4.0, 0.7), 1e-12);
}

TEST(branch_score_asymmetry) {
  double a_dn = -1, a_up = -1;
  // Too few leaves: no correction.
  asymmetry_exponents(2, 3, 4, 4, 0.15, 10, &a_dn, &a_up);
  CHECK(a_dn == 0.0 && a_up == 0.0);
  // Infeasible / integral leaves decide (>= 10 and >= 5% of all): more after down branchings.
  asymmetry_exponents(30, 10, 200, 200, 0.15, 10, &a_dn, &a_up);
  CHECK_NEAR(a_up, 0.15 * 0.5, 1e-12);
  CHECK(a_dn == 0.0);
  // Under 5% of all leaves: all leaves decide (rebalancing), here more after up branchings.
  asymmetry_exponents(6, 6, 100, 300, 0.15, 10, &a_dn, &a_up);
  CHECK_NEAR(a_dn, 0.15 * 0.5, 1e-12);
  CHECK(a_up == 0.0);
  BranchScoreRule r;
  r.a_up = 0.1;
  CHECK_NEAR(branch_score(2.0, 3.0, r), 6.0 * std::pow(3.0, 0.1), 1e-12);
}

TEST(lookahead_fit_and_survival) {
  LookaheadSample s;
  CHECK(s.survival(1.0, 0) == 0.0);
  for (double g : {1.0, 2.0, 3.0}) s.add(g);
  s.add(0.0);
  CHECK(s.nonzero() == 3 && s.size() == 4);
  // Exponential: point mass 1/4 at zero, rate 1 / mean = 0.5.
  CHECK_NEAR(s.survival(0.0, 0), 0.75, 1e-12);
  CHECK_NEAR(s.survival(2.0, 0), 0.75 * std::exp(-1.0), 1e-12);
  // Pareto: x_m = 1, alpha = 3 / (ln 2 + ln 3).
  const double alpha = 3.0 / std::log(6.0);
  CHECK_NEAR(s.survival(0.5, 1), 0.75, 1e-12);
  CHECK_NEAR(s.survival(4.0, 1), 0.75 * std::pow(4.0, -alpha), 1e-12);
}

TEST(lookahead_stopping_rule) {
  LookaheadSample s;
  for (double g : {1.0, 1.5, 0.5, 2.0, 1.0}) s.add(g);
  // No incumbent (no gap): no model, keep probing; a candidate that closes the gap: stop.
  CHECK(s.worth_more(kInf, 1.0, 0));
  CHECK(!s.worth_more(1.5, 2.0, 0));
  // Far from closing the gap: another candidate may shorten the tree a lot.
  CHECK(s.worth_more(20.0, 2.0, 0));
  // Gains far below what would change d*: stop (d* = 2 needs g >= 10 to improve).
  LookaheadSample small;
  for (double g : {0.01, 0.02, 0.015, 0.01}) small.add(g);
  CHECK(!small.worth_more(10.0, 5.0, 0));
  // The rule agrees with the direct expected tree-size comparison.
  for (int dist = 0; dist < 2; ++dist) {
    for (double G : {3.0, 7.5, 12.0, 40.0}) {
      for (double best : {0.8, 1.7, 2.5, 6.0}) {
        if (best >= G) continue;
        const bool direct = expected_change(s, G, best, dist) < 0.0;
        CHECK(s.worth_more(G, best, dist) == direct);
      }
    }
  }
}

TEST(probe_pair_default_probes_both_sides) {
  // Off: down, then up, whatever the gains and the observation counts.
  std::vector<int> order;
  ProbePair r = pair_of(false, 5, 0, kInf, 2.0, &order);
  CHECK(order == std::vector<int>({-1, 1}));
  CHECK(!is_finite(r.dn));
  CHECK_NEAR(r.up, 2.0, 0.0);
  CHECK_EQ(r.skipped, 0);
  r = pair_of(false, 0, 5, kInf, kInf, &order);
  CHECK(order == std::vector<int>({-1, 1}));
  CHECK(!is_finite(r.dn) && !is_finite(r.up));
}

TEST(probe_pair_stop_order_by_observations) {
  // The side with fewer observations first, ties down; a finite first side: the other is probed too.
  std::vector<int> order;
  ProbePair r = pair_of(true, 3, 1, 1.5, 2.5, &order);
  CHECK(order == std::vector<int>({1, -1}));
  CHECK_NEAR(r.dn, 1.5, 0.0);
  CHECK_NEAR(r.up, 2.5, 0.0);
  CHECK_EQ(r.skipped, 0);
  r = pair_of(true, 1, 3, 1.5, 2.5, &order);
  CHECK(order == std::vector<int>({-1, 1}));
  CHECK_EQ(r.skipped, 0);
  r = pair_of(true, 2, 2, 1.5, kInf, &order);
  CHECK(order == std::vector<int>({-1, 1}));  // a cut-off second side changes nothing
  CHECK(!is_finite(r.up));
  CHECK_EQ(r.skipped, 0);
}

TEST(probe_pair_stop_skips_partner_of_cut_off_side) {
  // A cut-off first side: the partner is not probed; its gain stays 0 (finite), so the caller branches on the
  // candidate (one side cut off) -- also when the partner is infeasible too: that child prunes itself.
  std::vector<int> order;
  ProbePair r = pair_of(true, 4, 0, 3.0, kInf, &order);
  CHECK(order == std::vector<int>({1}));
  CHECK(!is_finite(r.up));
  CHECK_NEAR(r.dn, 0.0, 0.0);
  CHECK_EQ(r.skipped, -1);
  r = pair_of(true, 0, 0, kInf, 3.0, &order);
  CHECK(order == std::vector<int>({-1}));
  CHECK(!is_finite(r.dn));
  CHECK_NEAR(r.up, 0.0, 0.0);
  CHECK_EQ(r.skipped, 1);
  r = pair_of(true, 0, 0, kInf, kInf, &order);  // both infeasible: one probe, one side reported cut off
  CHECK(order == std::vector<int>({-1}));
  CHECK(!is_finite(r.dn) && is_finite(r.up));
  CHECK_EQ(r.skipped, 1);
}

TEST(sb_pairstop_same_answers) {
  // MILP_SB_PAIRSTOP=1 (read per solve) gives the optimum or the infeasibility found without it, opportunistic
  // and deterministic. Without presolve the equality rows leave many strong-branching candidates with a cut-off
  // child (and some with both children infeasible, which the search no longer prunes at the parent).
  std::mt19937 rng(29);
  SolverParams params;
  params.verbosity = 0;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 3000;
  params.presolve = false;
  int compared = 0, infeasible = 0;
  for (int t = 0; t < 30; ++t) {
    Model m = equality_ip(rng, 24 + static_cast<int>(rng() % 12), 3 + static_cast<int>(rng() % 3), t % 5 == 4);
    params.threads = 1 + t % 2;
    params.deterministic = t % 4 == 1;
    set_env("MILP_SB_PAIRSTOP", nullptr);
    const SolveResult r0 = solve(m, params);
    set_env("MILP_SB_PAIRSTOP", "1");
    const SolveResult r1 = solve(m, params);
    set_env("MILP_SB_PAIRSTOP", nullptr);
    if (r0.status == Status::Infeasible || r1.status == Status::Infeasible) {
      CHECK(r0.status == Status::Infeasible && r1.status == Status::Infeasible);
      ++infeasible;
      continue;
    }
    if (r0.status != Status::Optimal || r1.status != Status::Optimal) continue;
    CHECK_NEAR(r1.objective, r0.objective, 1e-6 * std::max(1.0, std::abs(r0.objective)));
    ++compared;
  }
  CHECK(compared >= 10);
  CHECK(infeasible >= 1);
}
