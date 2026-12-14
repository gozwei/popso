// Tests for the branching score corrections (Shah-Dey), the probabilistic lookahead stopping
// rule (Mexi et al.), the strong-branching probe pair (MILP_SB_PAIRSTOP), the reuse of probe
// LP points (MILP_SB_REUSE) and the stop beyond the iteration budget (MILP_SB_STOP) in
// search/branch_score.hpp.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/sparse.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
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
    // A failure names the case and prints both runs' status, objective, bound and nodes, and the tolerance.
    const double tol = 1e-6 * std::max(1.0, std::abs(r0.objective));
    const SolveResult* runs[2] = {&r0, &r1};
    std::string what = "case " + std::to_string(t) + " (" + (t % 5 == 4 ? "infeasible" : "feasible") + " model, " +
                       std::to_string(params.threads) + " threads, " +
                       (params.deterministic ? "deterministic" : "opportunistic") + "):";
    for (int k = 0; k < 2; ++k) {
      char s[200];
      std::snprintf(s, sizeof s, " MILP_SB_PAIRSTOP=%d %s obj %.12g bound %.12g nodes %lld;", k,
                    to_string(runs[k]->status), runs[k]->objective, runs[k]->bound,
                    static_cast<long long>(runs[k]->stats.nodes));
      what += s;
    }
    char tail[40];
    std::snprintf(tail, sizeof tail, " tol %g", tol);
    what += tail;
    if (r0.status == Status::Infeasible || r1.status == Status::Infeasible) {
      ::milp_test::check(r0.status == Status::Infeasible && r1.status == Status::Infeasible, __FILE__, __LINE__,
                         what.c_str());
      ++infeasible;
      continue;
    }
    if (r0.status != Status::Optimal || r1.status != Status::Optimal) continue;
    if (!CHECK_NEAR(r1.objective, r0.objective, tol))
      std::fprintf(stderr, "  sb_pairstop_same_answers: %s\n", what.c_str());
    ++compared;
  }
  CHECK(compared >= 10);
  CHECK(infeasible >= 1);
}

TEST(sb_reliability_threshold_reaches_zero_with_stop) {
  // Full threshold up to half the budget, linear down to the floor at the budget (rounded to the nearest).
  CHECK_EQ(sb_reliability(0.0, 1000.0, 4, 1, false), 4);
  CHECK_EQ(sb_reliability(500.0, 1000.0, 4, 1, false), 4);
  CHECK_EQ(sb_reliability(750.0, 1000.0, 4, 1, false), 3);  // 1 + round(1.5)
  CHECK_EQ(sb_reliability(900.0, 1000.0, 4, 1, false), 2);  // 1 + round(0.6)
  CHECK_EQ(sb_reliability(1000.0, 1000.0, 4, 1, false), 1);
  // Beyond the budget: the floor without the stop (probes for ever), 0 with it (no candidate is probed).
  CHECK_EQ(sb_reliability(1000.5, 1000.0, 4, 1, false), 1);
  CHECK_EQ(sb_reliability(1e12, 1000.0, 4, 1, false), 1);
  CHECK_EQ(sb_reliability(1000.5, 1000.0, 4, 1, true), 0);
  CHECK_EQ(sb_reliability(1e12, 1000.0, 4, 1, true), 0);
  // The stop changes nothing within the budget.
  for (double sb : {0.0, 400.0, 600.0, 999.0, 1000.0}) {
    CHECK_EQ(sb_reliability(sb, 1000.0, 4, 1, true), sb_reliability(sb, 1000.0, 4, 1, false));
  }
}

TEST(sb_budget_shared_is_scip_and_highs_budget) {
  // One worker: 0.125 x (node + root LP iterations) + 25000 while at most two restarts happened, then 0.5 x + 100000.
  CHECK_NEAR(sb_budget_shared(80000.0, 40000.0, 0, 1), 40000.0, 1e-9);
  CHECK_NEAR(sb_budget_shared(80000.0, 40000.0, 2, 1), 40000.0, 1e-9);
  CHECK_NEAR(sb_budget_shared(80000.0, 40000.0, 3, 1), 160000.0, 1e-9);
  CHECK_NEAR(sb_budget_shared(0.0, 0.0, 0, 0), 25000.0, 1e-9);  // no worker count: one
  // Four workers: each gets its own node iterations' share plus a quarter of the root's and of the offset, so
  // the parts add up to the shared budget.
  const double node[4] = {10000.0, 0.0, 250000.0, 3333.0};
  double sum = 0.0, all = 0.0;
  for (double n : node) sum += sb_budget_shared(n, 40000.0, 1, 4), all += n;
  CHECK_NEAR(sum, sb_budget_shared(all, 40000.0, 1, 1), 1e-6);
  CHECK_NEAR(sb_budget_shared(10000.0, 40000.0, 1, 4), 0.125 * 20000.0 + 6250.0, 1e-9);
}

TEST(sb_stop_same_answers) {
  // MILP_SB_STOP=1 and 2 (read per solve) give the optimum or the infeasibility found without them, opportunistic and
  // deterministic. MILP_SB_BUDGET (read per solve) shrinks popso's budget so that the stop of =1 acts after a few
  // probes on these small trees; =2 runs with its own budget (25000 iterations or more: the stop rarely acts here).
  // Each run is checked against the truth the construction gives: a model with the odd row is infeasible (even
  // coefficients, odd right-hand side), any other has the point x0. A run may end at the node limit before it proves
  // either (the odd-row cases are opportunistic, and such runs vary with the machine's load: T-0348), so only the runs
  // that ended compare; a point on an odd-row model is wrong whatever the status. A failure names the case and prints
  // the three runs' statuses, objectives, bounds and nodes, and with MILP_FUZZ_DUMP=<dir> writes the model to
  // <dir>/sb_stop_case<t>.mps.
  std::mt19937 rng(31);
  SolverParams params;
  params.verbosity = 0;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 3000;
  params.presolve = false;
  int compared = 0, infeasible = 0, moved = 0;
  for (int t = 0; t < 24; ++t) {
    const bool odd = t % 6 == 5;
    Model m = equality_ip(rng, 16 + static_cast<int>(rng() % 8), 3 + static_cast<int>(rng() % 3), odd);
    params.threads = 1 + t % 2;
    params.deterministic = t % 3 != 2;
    set_env("MILP_SB_STOP", nullptr);
    set_env("MILP_SB_BUDGET", "0.01");
    const SolveResult r0 = solve(m, params);
    set_env("MILP_SB_STOP", "1");
    const SolveResult r1 = solve(m, params);
    set_env("MILP_SB_BUDGET", nullptr);
    set_env("MILP_SB_STOP", "2");
    const SolveResult r2 = solve(m, params);
    set_env("MILP_SB_STOP", nullptr);
    const SolveResult* runs[3] = {&r0, &r1, &r2};
    bool all_infeasible = true, any_infeasible = false, wrong = false;
    for (const SolveResult* r : runs) {
      const bool inf = r->status == Status::Infeasible || r->status == Status::InfeasibleOrUnbounded;
      wrong = wrong || (odd ? r->status == Status::Optimal || r->has_solution : inf);
      all_infeasible = all_infeasible && r->status == Status::Infeasible;
      any_infeasible = any_infeasible || inf;
    }
    std::string what = "case " + std::to_string(t) + " (" + (odd ? "infeasible" : "feasible") + " model, " +
                       std::to_string(params.threads) + " threads, " +
                       (params.deterministic ? "deterministic" : "opportunistic") + "):";
    for (int k = 0; k < 3; ++k) {
      char s[200];
      std::snprintf(s, sizeof s, " MILP_SB_STOP=%d %s obj %.12g bound %.12g nodes %lld;", k, to_string(runs[k]->status),
                    runs[k]->objective, runs[k]->bound, static_cast<long long>(runs[k]->stats.nodes));
      what += s;
    }
    if (!::milp_test::check(!wrong, __FILE__, __LINE__, what.c_str())) {
      const char* dir = std::getenv("MILP_FUZZ_DUMP");
      if (dir) write_mps(m, std::string(dir) + "/sb_stop_case" + std::to_string(t) + ".mps");
    } else if (any_infeasible && !all_infeasible) {
      std::fprintf(stderr, "  sb_stop_same_answers: not every run proved the infeasibility: %s\n", what.c_str());
    }
    if (odd) {
      if (all_infeasible) ++infeasible;
      continue;
    }
    if (r0.status != Status::Optimal || r1.status != Status::Optimal || r2.status != Status::Optimal) continue;
    const double tol = 1e-6 * std::max(1.0, std::abs(r0.objective));
    const bool near1 = CHECK_NEAR(r1.objective, r0.objective, tol);
    const bool near2 = CHECK_NEAR(r2.objective, r0.objective, tol);
    if (!near1 || !near2) std::fprintf(stderr, "  sb_stop_same_answers: %s tol %g\n", what.c_str(), tol);
    ++compared;
    if (params.deterministic && r1.stats.nodes != r0.stats.nodes) ++moved;  // the stop changed the tree
  }
  CHECK(compared >= 10);
  CHECK(infeasible >= 1);
  CHECK(moved >= 1);
}

TEST(hunt_same_answers) {
  // Solution hunting (MILP_HUNT=1, T-0294; read per solve) gives the optimum or the infeasibility found without it,
  // opportunistic and deterministic (the round barriers set the mode there). MILP_HUNT_NODES=0: the mode acts from
  // the condition's first test on (no strong branching, best-estimate selection, more dives and sub-MIPs, node
  // pumps without an incumbent), and ends for good when the bound moves.
  std::mt19937 rng(31);
  SolverParams params;
  params.verbosity = 0;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 3000;
  params.presolve = false;
  int compared = 0, infeasible = 0;
  set_env("MILP_HUNT_NODES", "0");
  for (int t = 0; t < 30; ++t) {
    Model m = equality_ip(rng, 24 + static_cast<int>(rng() % 12), 3 + static_cast<int>(rng() % 3), t % 5 == 4);
    params.threads = 1 + t % 3;
    params.deterministic = t % 2 == 1;
    set_env("MILP_HUNT", nullptr);
    const SolveResult r0 = solve(m, params);
    set_env("MILP_HUNT", "1");
    const SolveResult r1 = solve(m, params);
    set_env("MILP_HUNT", nullptr);
    if (r0.status == Status::Infeasible || r1.status == Status::Infeasible) {
      // An infeasibility proof never meets a point; the other arm may stop at the node limit (opportunistic runs
      // vary with the machine's load: #14, three threads, ends INFEASIBLE or at the limit, with the switch off too).
      CHECK(!r0.has_solution && !r1.has_solution);
      infeasible += r0.status == Status::Infeasible && r1.status == Status::Infeasible;
      continue;
    }
    if (r0.status != Status::Optimal || r1.status != Status::Optimal) continue;
    CHECK_NEAR(r1.objective, r0.objective, 1e-6 * std::max(1.0, std::abs(r0.objective)));
    ++compared;
  }
  set_env("MILP_HUNT_NODES", nullptr);
  CHECK(compared >= 10);
  CHECK(infeasible >= 1);
}

TEST(sb_reuse_probe_point_caps_on_a_small_model) {
  // MILP_SB_REUSE rule (a). min -x1 - 1.2 x2 - x3 over the odd cycle x1 + x2 <= 1, x2 + x3 <= 1, x1 + x3 <= 1,
  // x in [0, 1]: the node LP is (0.5, 0.5, 0.5) with objective -1.6, and every column is a candidate (positions 0-2).
  // Probing x1 down gives (0, 1, 0), gain 0.4: x2 at its ceiling, x3 at its floor; up gives (1, 0, 0), gain 0.6.
  const SparseMatrix A = SparseMatrix::from_triplets(3, 3, {0, 1, 1, 2, 0, 2}, {0, 0, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 1});
  DualSimplex lp;
  lp.load(A, {-1.0, -1.2, -1.0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {-kInf, -kInf, -kInf}, {1.0, 1.0, 1.0});
  LpOptions o;
  REQUIRE(lp.solve(o) == LpStatus::Optimal);
  const double obj = lp.objective();
  CHECK_NEAR(obj, -1.6, 1e-9);
  const std::vector<double> node(lp.x(), lp.x() + 3);
  for (double v : node) CHECK_NEAR(v, 0.5, 1e-9);
  // A probe of column j with bounds [lb, ub]: its gain, and the columns' values at its point in x.
  std::vector<double> x;
  auto probe = [&](Index j, double lb, double ub) {
    lp.set_col_bounds(j, lb, ub);
    const LpStatus st = lp.solve(o);
    CHECK(st == LpStatus::Optimal);
    const double g = lp.objective() - obj;
    x.assign(lp.x(), lp.x() + 3);
    lp.set_col_bounds(j, 0.0, 1.0);
    return g;
  };
  SbReuse rz;
  rz.reset(node);
  int obs = 0;
  auto count = [&](size_t, int, double) { ++obs; };
  const double g_dn = probe(0, 0.0, 0.0);
  CHECK_NEAR(g_dn, 0.4, 1e-9);
  CHECK_EQ(rz.add_point(1, x.data(), g_dn, 1e-6, 1e-6, count), 2);
  CHECK_NEAR(rz.cap_up(1), 0.4, 1e-9);
  CHECK(!is_finite(rz.cap_dn(1)));
  CHECK_NEAR(rz.cap_dn(2), 0.4, 1e-9);
  CHECK(!is_finite(rz.cap_up(2)));
  const double g_up = probe(0, 1.0, 1.0);
  CHECK_NEAR(g_up, 0.6, 1e-9);
  CHECK_EQ(rz.add_point(1, x.data(), g_up, 1e-6, 1e-6, count), 2);
  CHECK_NEAR(rz.cap_dn(1), 0.6, 1e-9);
  CHECK_NEAR(rz.cap_dn(2), 0.4, 1e-9);  // the smaller cap stays
  CHECK_EQ(obs, 0);                      // no gain within the tolerance: no observation
  CHECK(!is_finite(rz.cap_dn(0)) && !is_finite(rz.cap_up(0)));  // positions before `from` are not capped
  // The caps hold: the candidates' own probes gain at most their caps.
  CHECK(probe(1, 0.0, 0.0) <= rz.cap_dn(1) + 1e-9);
  CHECK(probe(1, 1.0, 1.0) <= rz.cap_up(1) + 1e-9);
  CHECK(probe(2, 0.0, 0.0) <= rz.cap_dn(2) + 1e-9);
  // x2's gains are both known from the caps (0.6 down, 0.4 up): with x1 probed (score 0.6 x 0.4) it cannot win and
  // is not probed; against a lower best it is. x3 has a side without a cap: probed.
  BranchScoreRule r;
  auto score = [&](double d, double u) { return branch_score(d, u, r); };
  const double best = score(g_dn, g_up);
  SbAnswer a = sb_answer(rz.cap_dn(1), rz.cap_up(1), false, false, -1.0, best, score);
  CHECK(!a.probe && !a.rule_b);
  CHECK_NEAR(a.dn, 0.6, 1e-9);
  CHECK_NEAR(a.up, 0.4, 1e-9);
  a = sb_answer(rz.cap_dn(1), rz.cap_up(1), false, false, -1.0, 0.5 * best, score);
  CHECK(a.probe);
  a = sb_answer(rz.cap_dn(2), rz.cap_up(2), false, false, -1.0, best, score);
  CHECK(a.probe);
  // Its pseudocost side, when reliable by its observations, makes it known: 0.4 x 0.5 < best, not probed.
  a = sb_answer(rz.cap_dn(2), 0.5, false, true, -1.0, best, score);
  CHECK(!a.probe && !a.rule_b);
}

TEST(sb_reuse_zero_gains_and_the_1e3_rule) {
  // A point of zero gain: the candidates integral in it get one observation per side and node, and those sides need
  // no probe (rule (a)).
  SbReuse rz;
  rz.reset({0.5, 2.3, 7.8, 4.5});
  std::vector<std::pair<size_t, int>> obs;
  auto rec = [&](size_t i, int d, double g) {
    obs.emplace_back(i, d);
    CHECK(g <= 1e-6);
  };
  const double x[] = {0.0, 2.0, 8.0, 4.5};
  CHECK_EQ(rz.add_point(1, x, 0.0, 1e-6, 1e-6, rec), 2);
  CHECK(obs == (std::vector<std::pair<size_t, int>>{{1, -1}, {2, 1}}));
  CHECK(rz.zero_dn(1) && !rz.zero_up(1) && rz.zero_up(2) && !rz.zero_dn(2) && !rz.zero_dn(3) && !rz.zero_up(3));
  CHECK(!is_finite(rz.cap_dn(0)) && !is_finite(rz.cap_dn(3)) && !is_finite(rz.cap_up(3)));
  CHECK_EQ(rz.add_point(1, x, 0.0, 1e-6, 1e-6, rec), 2);  // the same point again: no second observation
  CHECK_EQ(obs.size(), 2u);
  BranchScoreRule r;
  auto score = [&](double d, double u) { return branch_score(d, u, r); };
  // A zero-gain side and a side reliable by its observations: not probed, whatever the best score.
  SbAnswer a = sb_answer(rz.cap_dn(1), 3.0, rz.zero_dn(1), true, -1.0, -1.0, score);
  CHECK(!a.probe && !a.rule_b);
  // One side known, the other not: probed without rule (b).
  a = sb_answer(2e-4, kInf, true, false, -1.0, 1.0, score);
  CHECK(a.probe);
  // Rule (b) with m = 1e-3 (the best min side 1): the known side 2e-4 <= m, both gains count at most m, and the score
  // 2e-4 x 1e-3 is below the best: not probed, by rule (b) alone.
  a = sb_answer(2e-4, kInf, true, false, 1e-3, 1.0, score);
  CHECK(!a.probe && a.rule_b);
  CHECK_NEAR(a.dn, 2e-4, 1e-15);
  CHECK_NEAR(a.up, 1e-3, 1e-15);
  // Before any best score it is probed (one side still needs a probe) ...
  a = sb_answer(2e-4, kInf, true, false, 1e-3, -1.0, score);
  CHECK(a.probe);
  // ... unless both sides are at most m.
  a = sb_answer(5e-4, 8e-4, false, false, 1e-3, -1.0, score);
  CHECK(!a.probe && a.rule_b);
  // A known side above m: probed.
  a = sb_answer(2e-3, kInf, true, false, 1e-3, 1.0, score);
  CHECK(a.probe);
  // A cap at most m (both rules): the side without a cap counts m.
  a = sb_answer(3e-4, kInf, false, false, 1e-3, 1e-3, score);
  CHECK(!a.probe && a.rule_b);
  // After a fixing at the node the caps and marks go; a side marked but without a known gain is not settled.
  rz.clear_caps();
  CHECK(!is_finite(rz.cap_dn(1)) && !is_finite(rz.cap_up(2)) && !rz.zero_dn(1) && !rz.zero_up(2));
  a = sb_answer(kInf, 3.0, true, true, -1.0, 1e9, score);
  CHECK(a.probe);
  // The same point now observes again (the node's LP changed).
  CHECK_EQ(rz.add_point(1, x, 0.0, 1e-6, 1e-6, rec), 2);
  CHECK_EQ(obs.size(), 4u);
}

TEST(sb_reuse_same_answers) {
  // MILP_SB_REUSE=1, 2, 3 (read per solve) give the optimum or the infeasibility found without it, opportunistic and
  // deterministic. Without presolve the equality rows give many probes. Each run is checked against the truth the
  // construction gives (as in sb_stop_same_answers): a model with the odd row has no integer point, any other has the
  // point x0. The odd-row models run deterministic and every run must prove the infeasibility: opportunistic, case 11
  // took from 11 to over 3000 nodes on Linux with the switch off too, and a run that stopped at the node limit failed
  // the test now and then (T-0348). A feasible model may stop at the node limit (a tree bigger than the limit in every
  // run, or an opportunistic run's longer path) and has no optimum to compare then, so the four runs of a model are
  // checked against each other's evidence: no run's point is better than any run's bound, and runs that ended optimal
  // agree. A failure names the case and prints every run's status, objective, bound and nodes; with
  // MILP_FUZZ_DUMP=<dir> it writes the model to <dir>/sb_reuse_case<t>.mps.
  std::mt19937 rng(31);
  SolverParams params;
  params.verbosity = 0;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 3000;
  params.presolve = false;
  int compared = 0, infeasible = 0;
  const char* const reuse[4] = {nullptr, "1", "2", "3"};
  for (int t = 0; t < 16; ++t) {
    const bool odd = t % 6 == 5;
    Model m = equality_ip(rng, 14 + static_cast<int>(rng() % 6), 3 + static_cast<int>(rng() % 3), odd);
    params.threads = 1 + t % 2;
    params.deterministic = odd || t % 4 == 1;  // case 11 ran opportunistic before T-0348
    SolveResult r[4];
    for (int k = 0; k < 4; ++k) {
      set_env("MILP_SB_REUSE", reuse[k]);
      r[k] = solve(m, params);
    }
    set_env("MILP_SB_REUSE", nullptr);
    std::string what = "case " + std::to_string(t) + " (" + (odd ? "infeasible" : "feasible") + " model, " +
                       std::to_string(params.threads) + " threads, " +
                       (params.deterministic ? "deterministic" : "opportunistic") + "):";
    for (int k = 0; k < 4; ++k) {
      char s[200];
      std::snprintf(s, sizeof s, " MILP_SB_REUSE=%s %s obj %.12g bound %.12g nodes %lld;", reuse[k] ? reuse[k] : "0",
                    to_string(r[k].status), r[k].objective, r[k].bound, static_cast<long long>(r[k].stats.nodes));
      what += s;
    }
    // The truth (odd row: every run proves the infeasibility and has no point; otherwise no run claims it), and the
    // evidence of the four runs against each other (tolerance relative to the point's objective).
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
      const bool inf = r[i].status == Status::Infeasible || r[i].status == Status::InfeasibleOrUnbounded;
      if (odd ? r[i].status != Status::Infeasible || r[i].has_solution : inf) ok = false;
      if (!r[i].has_solution) continue;
      const double tol = 1e-6 * std::max(1.0, std::abs(r[i].objective));
      for (int j = 0; j < 4; ++j) {
        if (r[i].objective < r[j].bound - tol) ok = false;  // a point better than a bound (its own included)
        if (r[i].status == Status::Optimal && r[j].status == Status::Optimal &&
            std::abs(r[i].objective - r[j].objective) > tol)
          ok = false;
      }
    }
    if (!::milp_test::check(ok, __FILE__, __LINE__, what.c_str())) {
      const char* dir = std::getenv("MILP_FUZZ_DUMP");
      if (dir) write_mps(m, std::string(dir) + "/sb_reuse_case" + std::to_string(t) + ".mps");
    }
    for (int k = 1; k < 4; ++k) {
      infeasible += r[0].status == Status::Infeasible && r[k].status == Status::Infeasible;
      compared += r[0].status == Status::Optimal && r[k].status == Status::Optimal;
    }
  }
  CHECK(compared >= 30);
  CHECK(infeasible >= 3);
}
