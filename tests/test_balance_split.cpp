// MILP_BALANCE_SPLIT (T-0745; solver/balance_split.hpp; 3 by default since T-0993): the indicators fixed to 1 by the sizes of their
// categories and the balanced split, against every assignment of the items on tiny models. Then the proof broken on purpose
// as the control of those tests (models near the form, where the broken step takes them), what the recogniser refuses, the
// limits, and whole solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/balance_split.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct ModeScope {
  explicit ModeScope(int mode, int broken = 0) { set_balance_split_mode(mode), set_balance_split_break(broken); }
  ~ModeScope() {
    set_balance_split_mode(-1), set_balance_split_break(-1);
    balance_split_hooks() = {};
    pack_repair_hooks() = {};
  }
};

// The same on every platform.
int draw(std::mt19937& rng, int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); }

template <class T>
void mix(std::vector<T>& v, std::mt19937& rng) {
  for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng() % k]);
}

// A category: per bin the items its count adds up (one set for the form), the target, the counts' bounds, an indicator
// (and whether it is at 1 already), and per bin which of the two deviation rows the model has (both for the form).
struct Cat {
  std::vector<std::vector<int>> in;
  bool paid = true, on = false;
  long long t = 1;
  std::vector<long long> lb, ub;  // per bin
  std::vector<char> up, down;
};

// Items that choose one of K bins, as this test sees them, and the model of them.
struct Bal {
  int n = 4, K = 2;
  std::vector<Cat> cats;
  bool at_most = false;    // the choice rows "<= 1" (not the form)
  unsigned order = 0;      // 0: rows and columns as built; else the seed of a shuffle, rows negated at random

  void add(const std::vector<int>& items, bool paid, long long t, long long lb = 0, long long ub = 1000) {
    Cat c;
    c.in.assign(static_cast<size_t>(K), items);
    c.paid = paid, c.t = t;
    c.lb.assign(static_cast<size_t>(K), lb), c.ub.assign(static_cast<size_t>(K), ub);
    c.up.assign(static_cast<size_t>(K), 1), c.down.assign(static_cast<size_t>(K), 1);
    cats.push_back(std::move(c));
  }
  void total(long long lb, long long ub) {
    std::vector<int> all(static_cast<size_t>(n));
    std::iota(all.begin(), all.end(), 0);
    add(all, false, 1, lb, ub);
  }
  int x(int i, int k) const { return i * K + k; }
  int f(int g, int k) const { return n * K + g * K + k; }
  // The columns: x, then F, then A of the paid categories in order.
  int a(int g) const {
    int at = n * K + static_cast<int>(cats.size()) * K;
    for (int h = 0; h < g; ++h) at += cats[static_cast<size_t>(h)].paid;
    return at;
  }
  int cols() const { return a(static_cast<int>(cats.size())); }

  struct Row {
    double lb, ub;
    std::vector<std::pair<int, double>> coefs;
  };
  struct Col {
    double cost, lb, ub;
    bool binary;
    bool continuous = false;
  };
  void form(std::vector<Col>& cs, std::vector<Row>& rs) const {
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < K; ++k) cs.push_back({0, 0, 1, true});
    for (const Cat& c : cats)
      for (int k = 0; k < K; ++k) {
        cs.push_back({0, static_cast<double>(c.lb[static_cast<size_t>(k)]), static_cast<double>(c.ub[static_cast<size_t>(k)]), false});
      }
    for (const Cat& c : cats) {
      if (c.paid) cs.push_back({1, c.on ? 1.0 : 0.0, 1, true});
    }
    for (int i = 0; i < n; ++i) {
      Row r{at_most ? -kInf : 1.0, 1.0, {}};
      for (int k = 0; k < K; ++k) r.coefs.push_back({x(i, k), 1.0});
      rs.push_back(r);
    }
    for (size_t g = 0; g < cats.size(); ++g) {
      const Cat& c = cats[g];
      for (int k = 0; k < K; ++k) {
        Row r{0, 0, {{f(static_cast<int>(g), k), 1.0}}};
        for (const int i : c.in[static_cast<size_t>(k)]) r.coefs.push_back({x(i, k), -1.0});
        rs.push_back(r);
        if (!c.paid) continue;
        const int A = a(static_cast<int>(g)), F = f(static_cast<int>(g), k);
        const double t = static_cast<double>(c.t);
        if (c.up[static_cast<size_t>(k)]) rs.push_back({-kInf, t, {{F, 1.0}, {A, -1.0}}});
        if (c.down[static_cast<size_t>(k)]) rs.push_back({t, kInf, {{F, 1.0}, {A, 1.0}}});
      }
    }
  }
  Model model(const std::function<void(std::vector<Col>&, std::vector<Row>&)>& change = {}) const {
    std::vector<Col> cs;
    std::vector<Row> rs;
    form(cs, rs);
    if (change) change(cs, rs);
    std::vector<int> cp(cs.size()), rp(rs.size());
    std::iota(cp.begin(), cp.end(), 0), std::iota(rp.begin(), rp.end(), 0);
    std::mt19937 rng(order);
    std::vector<char> neg(rs.size(), 0);
    if (order) {
      mix(cp, rng), mix(rp, rng);
      for (char& v : neg) v = rng() % 3 == 0;
    }
    std::vector<int> where(cs.size());
    for (size_t k = 0; k < cp.size(); ++k) where[static_cast<size_t>(cp[k])] = static_cast<int>(k);
    ModelBuilder b;
    std::vector<Index> row(rs.size());
    for (size_t k = 0; k < rp.size(); ++k) {
      const Row& r = rs[static_cast<size_t>(rp[k])];
      const bool s = neg[k];
      row[static_cast<size_t>(rp[k])] = b.add_row("r" + std::to_string(rp[k]), s ? -r.ub : r.lb, s ? -r.lb : r.ub);
    }
    for (size_t k = 0; k < cp.size(); ++k) {
      const Col& c = cs[static_cast<size_t>(cp[k])];
      b.add_col("c" + std::to_string(cp[k]), c.cost, c.lb, c.ub,
                c.continuous ? VarType::Continuous : c.binary ? VarType::Binary : VarType::Integer);
    }
    for (size_t q = 0; q < rp.size(); ++q) {
      const size_t at = static_cast<size_t>(rp[q]);
      for (const auto& [j, v] : rs[at].coefs) b.add_coef(row[at], where[static_cast<size_t>(j)], neg[q] ? -v : v);
    }
    return b.build();
  }
  // Every assignment of the items (or none, with at_most): the least cost, and per paid category whether a point has its
  // indicator at 0.
  struct Truth {
    bool feasible = false;
    long long opt = 0;
    std::vector<char> zero;
  };
  Truth truth() const {
    Truth out;
    out.zero.assign(cats.size(), 0);
    const int choices = K + (at_most ? 1 : 0);
    std::vector<int> bin(static_cast<size_t>(n), 0);
    std::vector<long long> best_a(cats.size());
    for (;;) {
      bool ok = true;
      long long cost = 0;
      std::vector<char> zero(cats.size(), 0);
      for (size_t g = 0; g < cats.size() && ok; ++g) {
        const Cat& c = cats[g];
        bool can0 = !c.on, can1 = true;
        for (int k = 0; k < K; ++k) {
          long long v = 0;
          for (const int i : c.in[static_cast<size_t>(k)]) v += bin[static_cast<size_t>(i)] == k;
          if (v < c.lb[static_cast<size_t>(k)] || v > c.ub[static_cast<size_t>(k)]) ok = false;
          if (!c.paid) continue;
          const bool up = c.up[static_cast<size_t>(k)], down = c.down[static_cast<size_t>(k)];
          if ((up && v > c.t) || (down && v < c.t)) can0 = false;
          if ((up && v - 1 > c.t) || (down && v + 1 < c.t)) can1 = false;
        }
        if (!c.paid) continue;
        if (!can0 && !can1) ok = false;
        cost += can0 ? 0 : 1;
        zero[g] = can0;
      }
      if (ok) {
        if (!out.feasible || cost < out.opt) out.opt = cost;
        out.feasible = true;
        for (size_t g = 0; g < cats.size(); ++g) out.zero[g] |= zero[g];
      }
      int i = 0;
      while (i < n && ++bin[static_cast<size_t>(i)] == choices) bin[static_cast<size_t>(i++)] = 0;
      if (i == n) break;
    }
    return out;
  }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

// Tiny models of the form: 2 to 7 items in 2 or 3 bins, the total with bounds in most, one to five categories of random
// items (overlapping), their targets often the sizes over K, at times not; counts' bounds loose or tight.
Bal random_bal(std::mt19937& rng) {
  Bal q;
  q.K = draw(rng, 2, 3);
  q.n = draw(rng, 2, q.K == 2 ? 7 : 6);
  const int cats = draw(rng, 1, 5);
  for (int g = 0; g < cats; ++g) {
    std::vector<int> items;
    for (int i = 0; i < q.n; ++i) {
      if (rng() % 2) items.push_back(i);
    }
    if (items.empty()) items.push_back(draw(rng, 0, q.n - 1));
    const long long s = static_cast<long long>(items.size());
    long long t = std::max(1LL, s / q.K);
    if (rng() % 3 == 0) t = draw(rng, 1, std::max(1, static_cast<int>(s)));
    long long lb = 0, ub = 1000;
    if (rng() % 3 == 0) lb = draw(rng, 0, static_cast<int>(t)), ub = draw(rng, static_cast<int>(t) - 1, static_cast<int>(t) + 2);
    if (ub < lb) ub = lb;
    q.add(items, rng() % 6 != 0, t, lb, ub);
    if (rng() % 8 == 0) q.cats.back().on = true;
    if (rng() % 5 == 0) {  // bounds of their own in each bin
      Cat& c = q.cats.back();
      for (int k = 0; k < q.K; ++k) {
        c.lb[static_cast<size_t>(k)] = draw(rng, 0, static_cast<int>(s));
        c.ub[static_cast<size_t>(k)] = draw(rng, static_cast<int>(c.lb[static_cast<size_t>(k)]), static_cast<int>(s) + 1);
      }
    }
  }
  if (rng() % 6 != 0) {
    const long long lo = q.n / q.K, least = rng() % 2 ? lo : 0;
    q.total(least, rng() % 2 ? lo + (q.n % q.K != 0) : q.n);
  }
  if (rng() % 3) q.order = static_cast<unsigned>(rng() % 100000) + 1;
  return q;
}

// Odd cycles of categories of two items, each one per bin in two bins: every size is K t, and no point has them all.
Bal odd_cycle(int n) {
  Bal q;
  q.n = n, q.K = 2;
  for (int i = 0; i < n; ++i) q.add({i, (i + 1) % n}, true, 1);
  return q;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

BalanceSplitCounts minus(const BalanceSplitCounts& a, const BalanceSplitCounts& b) {
  BalanceSplitCounts d;
  d.scans = a.scans - b.scans, d.early = a.early - b.early, d.recognised = a.recognised - b.recognised;
  d.proofs = a.proofs - b.proofs, d.fixed = a.fixed - b.fixed, d.already = a.already - b.already;
  d.tried = a.tried - b.tried, d.points = a.points - b.points, d.misses = a.misses - b.misses;
  d.capped = a.capped - b.capped, d.invalid = a.invalid - b.invalid, d.used = a.used - b.used;
  d.lost = a.lost - b.lost, d.refused = a.refused - b.refused, d.accepted = a.accepted - b.accepted;
  d.work = a.work - b.work, d.scan_work = a.scan_work - b.scan_work;
  return d;
}

// The generator of the task (seeds 300 to 319 there): K bins of q items each, five attributes of 12 levels; in each bin
// every level of every attribute has q / 12 items. Two levels of each of the first four attributes and four of the fifth
// stay so; the others in pairs, one item of the pair's second level moved to its first in one to three bins. One exact
// level of the fifth attribute is left out of the model. Bins of q items exactly; the counts' bounds loose.
Bal planted(std::mt19937& rng, int K, int q) {
  Bal b;
  b.K = K, b.n = K * q;
  const int t = q / 12;
  // level[item][attribute]
  std::vector<std::vector<int>> level(static_cast<size_t>(b.n), std::vector<int>(5));
  for (int k = 0; k < K; ++k) {
    for (int at = 0; at < 5; ++at) {
      std::vector<int> v(static_cast<size_t>(q));
      for (int s = 0; s < q; ++s) v[static_cast<size_t>(s)] = s / t;
      mix(v, rng);
      for (int s = 0; s < q; ++s) level[static_cast<size_t>(k * q + s)][static_cast<size_t>(at)] = v[static_cast<size_t>(s)];
    }
  }
  std::vector<std::vector<int>> exact(5);
  for (int at = 0; at < 5; ++at) {
    std::vector<int> lv(12);
    std::iota(lv.begin(), lv.end(), 0);
    mix(lv, rng);
    const int keep = at < 4 ? 2 : 4;
    exact[static_cast<size_t>(at)].assign(lv.begin(), lv.begin() + keep);
    for (int p = keep; p + 1 < 12; p += 2) {
      const int first = lv[static_cast<size_t>(p)], second = lv[static_cast<size_t>(p + 1)];
      std::vector<int> bins(static_cast<size_t>(K));
      std::iota(bins.begin(), bins.end(), 0);
      mix(bins, rng);
      const int moves = draw(rng, 1, std::min(3, K));
      for (int m = 0; m < moves; ++m) {
        const int k = bins[static_cast<size_t>(m)];
        std::vector<int> of;
        for (int s = 0; s < q; ++s) {
          if (level[static_cast<size_t>(k * q + s)][static_cast<size_t>(at)] == second) of.push_back(k * q + s);
        }
        level[static_cast<size_t>(of[rng() % of.size()])][static_cast<size_t>(at)] = first;
      }
    }
  }
  // Forget the planting: the items in a random order.
  std::vector<int> perm(static_cast<size_t>(b.n));
  std::iota(perm.begin(), perm.end(), 0);
  mix(perm, rng);
  for (int at = 0; at < 5; ++at) {
    for (int l = 0; l < 12; ++l) {
      if (at == 4 && l == exact[4][0]) continue;
      std::vector<int> items;
      for (int i = 0; i < b.n; ++i) {
        if (level[static_cast<size_t>(perm[static_cast<size_t>(i)])][static_cast<size_t>(at)] == l) items.push_back(i);
      }
      b.add(items, true, t, 0, q);
    }
  }
  b.total(q, q);
  return b;
}

// Twelve items in three bins, five categories (two of them forced by their sizes), the bins' totals; rows and columns
// shuffled.
Bal small_bal() {
  Bal b;
  b.n = 12, b.K = 3;
  b.add({0, 1, 2, 3, 4, 5}, true, 2);
  b.add({3, 4, 5, 6, 7}, true, 2);
  b.add({6, 7, 8, 9, 10, 11}, true, 2);
  b.add({0, 2, 4, 6, 8, 10}, true, 2);
  b.add({1, 2, 3, 9}, true, 1);
  b.total(4, 4);
  b.order = 74507;
  return b;
}

}  // namespace

// Every indicator the proof fixes is 1 at every point of the model; how often it fixes one, and how often one that it
// leaves is 1 at every point all the same, are the signs that the test tests something.
TEST(balance_split_fixings_hold_tiny_models) {
  std::mt19937 rng(74501);
  int fixed = 0, left = 0, models = 0, infeasible = 0;
  const int iters = 3000;
  for (int t = 0; t < iters; ++t) {
    const Bal q = random_bal(rng);
    const Model m = q.model();
    const MipProblem p = problem(m);
    BalanceSplitInstance in;
    long long work = 0;
    bool early = false;
    const char* why = balance_split_read(p, {}, &in, &work, &early);
    if (why) continue;  // without the total, some items in no count
    ++models;
    const Bal::Truth truth = q.truth();
    infeasible += !truth.feasible;
    const std::vector<int> proof = balance_split_prove(in);
    REQUIRE(proof.size() == static_cast<size_t>(in.paid));
    for (Index g = 0; g < in.paid; ++g) {
      // The category of this indicator in q: the paid ones in the order of their columns.
      const Index col = in.indicator[static_cast<size_t>(g)];
      int which = -1;
      for (size_t h = 0; h < q.cats.size(); ++h) {
        if (!q.cats[h].paid) continue;
        // The column's name is c<its index in q's columns>.
        if (m.col_names[static_cast<size_t>(col)] == "c" + std::to_string(q.a(static_cast<int>(h)))) which = static_cast<int>(h);
      }
      REQUIRE(which >= 0);
      const Cat& c = q.cats[static_cast<size_t>(which)];
      CHECK_EQ(static_cast<long long>(in.size[static_cast<size_t>(g)]), static_cast<long long>(c.in[0].size()));
      CHECK_EQ(in.target[static_cast<size_t>(g)], c.t);
      if (proof[static_cast<size_t>(g)] > 0) {
        CHECK(!truth.zero[static_cast<size_t>(which)]);
        ++fixed;
      } else if (truth.feasible && !truth.zero[static_cast<size_t>(which)] && !c.on) {
        ++left;
      }
    }
  }
  CHECK(models > iters / 2);
  CHECK(fixed > iters / 4);
  CHECK(left >= 5);
  CHECK(infeasible > 0);
}

// The odd cycle: every size agrees with its target, nothing is fixed, and still no point has every indicator at 0.
TEST(balance_split_odd_cycle_fixes_nothing) {
  for (const int n : {3, 5, 7}) {
    Bal q = odd_cycle(n);
    const Bal::Truth truth = q.truth();
    REQUIRE(truth.feasible);
    CHECK_EQ(truth.opt, 1LL);
    for (const char z : truth.zero) CHECK(z);
    const MipProblem p = problem(q.model());
    BalanceSplitInstance in;
    REQUIRE(balance_split_read(p, {}, &in, nullptr, nullptr) == nullptr);
    for (const int v : balance_split_prove(in)) CHECK_EQ(v, 0);
    // The construction's targets are every count at its target: no split has them.
    MipProblem s = p;
    const BalanceSplitReport r = balance_split(s, 3, true, 1);
    CHECK(r.recognised && r.fixed == 0 && r.x.empty() && r.placed.reason != nullptr);
    CHECK(s.col_lb == p.col_lb && s.col_ub == p.col_ub);
    ModeScope scope(3);
    const SolveResult sr = solve(q.model(), quiet());
    CHECK(sr.status == Status::Optimal);
    CHECK_NEAR(sr.objective, 1.0, 1e-9);
    // The even cycle has its point.
    q = odd_cycle(n + 1);
    MipProblem e = problem(q.model());
    const BalanceSplitReport re = balance_split(e, 3, true, 1);
    CHECK(!re.x.empty());
    CHECK_EQ(re.objective, 0.0);
  }
}

// Models near the form, each the one that a broken step takes for it: a count of one bin over other items, a target at a
// count's bound, a count with one side of its deviation, choices of at most one.
Bal near_bal(std::mt19937& rng, int kind) {
  Bal q = random_bal(rng);
  q.order = 0;
  Cat& c = q.cats[0];
  c.paid = true;
  if (kind == 2) {  // one more or one fewer item in one bin's count
    const int k = draw(rng, 0, q.K - 1), i = draw(rng, 0, q.n - 1);
    std::vector<int>& v = c.in[static_cast<size_t>(k)];
    const auto at = std::find(v.begin(), v.end(), i);
    if (at == v.end()) v.push_back(i);
    else if (v.size() > 1) v.erase(at);
  } else if (kind == 3 && q.n >= q.K) {  // the target at a count's bound in some bins, the size K t
    const int t = draw(rng, 1, q.n / q.K);
    std::vector<int> items(static_cast<size_t>(q.n));
    std::iota(items.begin(), items.end(), 0);
    mix(items, rng);
    items.resize(static_cast<size_t>(q.K * t));
    std::sort(items.begin(), items.end());
    c.in.assign(static_cast<size_t>(q.K), items);
    c.t = t;
    for (int k = 0; k < q.K; ++k) {
      const size_t b = static_cast<size_t>(k);
      c.lb[b] = 0, c.ub[b] = 1000;
      if (rng() % 2) continue;
      if (rng() % 2) c.lb[b] = t, c.ub[b] = t + draw(rng, 0, 2);
      else c.ub[b] = t, c.lb[b] = std::max(0, t - draw(rng, 0, 2));
    }
  } else if (kind == 4) {  // one side of one count's deviation
    const int k = draw(rng, 0, q.K - 1);
    (rng() % 2 ? c.up : c.down)[static_cast<size_t>(k)] = 0;
  } else if (kind == 5) {
    q.at_most = true;
  }
  if (rng() % 2) q.order = static_cast<unsigned>(rng() % 100000) + 1;
  return q;
}

// The steps broken on purpose: each fixes an indicator that some point has at 0 (or 1 to 0), on the models near the form;
// unbroken, none. The test above would see each of them.
TEST(balance_split_broken_proofs_are_seen) {
  std::mt19937 rng(74502);
  int wrong[6] = {}, seen[6] = {};
  const int iters = 1500;
  for (int t = 0; t < iters; ++t) {
    const int kind = 1 + t % 5;
    const Bal q = kind == 1 ? random_bal(rng) : near_bal(rng, kind);
    const Bal::Truth truth = q.truth();
    const Model m = q.model();
    for (const int broken : {0, kind}) {
      ModeScope scope(1, broken);
      MipProblem p = problem(m);
      const BalanceSplitReport r = balance_split(p, 1, false, 0);
      if (!r.recognised) continue;
      ++seen[broken];
      // Each fixed column against the truth of its category.
      for (const Index j : r.fixed_cols) {
        for (size_t h = 0; h < q.cats.size(); ++h) {
          if (q.cats[h].paid && m.col_names[static_cast<size_t>(j)] == "c" + std::to_string(q.a(static_cast<int>(h)))) {
            wrong[broken] += truth.zero[h] != 0;
          }
        }
      }
      if (!r.zeroed_cols.empty() && truth.feasible) {
        // Fixed to 0: wrong where every point has it at 1.
        for (size_t h = 0; h < q.cats.size(); ++h) {
          for (const Index j : r.zeroed_cols) {
            if (m.col_names[static_cast<size_t>(j)] == "c" + std::to_string(q.a(static_cast<int>(h)))) wrong[broken] += !truth.zero[h];
          }
        }
      }
    }
  }
  CHECK_EQ(wrong[0], 0);
  CHECK(seen[0] > iters / 4);
  for (int broken = 1; broken <= 5; ++broken) {
    CHECK(seen[broken] > 0);
    CHECK(wrong[broken] > 0);
  }
  // Unbroken, the near models are refused (2, 4, 5) or proven within what holds (3).
  std::mt19937 again(74503);
  for (int t = 0; t < milp_test::sanitized_count(300, 10); ++t) {
    const int kind = 2 + t % 4;
    const Bal q = near_bal(again, kind);
    MipProblem p = problem(q.model());
    const BalanceSplitReport r = balance_split(p, 3, true, 0);
    if (kind != 3) {
      // A model of the form after all where the change undid itself (the only item of a count).
      const std::vector<std::vector<int>>& in = q.cats[0].in;
      const bool same = kind == 2 && std::all_of(in.begin(), in.end(), [&](const std::vector<int>& v) { return v == in[0]; });
      CHECK(same || !r.recognised);
    }
  }
}

// What the recogniser refuses, each by one change of a model it takes.
TEST(balance_split_recognition_is_strict) {
  Bal base;
  base.n = 6, base.K = 2;
  base.add({0, 1, 2, 3}, true, 2);
  base.add({2, 3, 4}, true, 1);  // forced: 3 != 2
  base.add({1, 4, 5}, false, 1, 1, 2);
  base.total(3, 3);
  // Columns: x 0..11, F 12..19 (category g bin k: 12 + 2 g + k), A 20, 21. Rows: choices 0..5, then per category its
  // count rows with the deviation rows after each (paid: count, up, down per bin).
  using Col = Bal::Col;
  using Row = Bal::Row;
  const auto take = [&](const std::function<void(std::vector<Col>&, std::vector<Row>&)>& change, Bal q) {
    MipProblem p = problem(q.model(change));
    const BalanceSplitReport r = balance_split(p, 3, true, 0);
    return r;
  };
  const auto refused = [&](const std::function<void(std::vector<Col>&, std::vector<Row>&)>& change) {
    const BalanceSplitReport r = take(change, base);
    return !r.recognised && r.reason != nullptr && r.x.empty() && r.fixed == 0;
  };
  const BalanceSplitReport good = take({}, base);
  REQUIRE(good.recognised);
  CHECK_EQ(good.paid, 2);
  CHECK_EQ(good.others, 2);
  CHECK_EQ(good.fixed, 1);
  CHECK_EQ(good.by_size, 1);
  CHECK(!good.x.empty());
  CHECK_EQ(good.objective, 1.0);
  CHECK(!refused({}));
  // The row of a count: F_00 - x00 - x10 - x20 - x30 = 0 is row 6; its deviations rows 7 and 8.
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].lb = r[6].ub = 1; }));                       // a side
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs[1].second = -2; }));                  // a coefficient
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs[0].second = 2; }));                   // the count's
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs[1].second = 1; }));                   // a sign
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs.pop_back(); }));                      // a member missing
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs.push_back({8, -1.0}); }));             // one more (x40)
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs[1].first = 1; }));                    // x01 in bin 0's count
  CHECK(refused([](auto&, std::vector<Row>& r) { r[6].coefs.push_back({13, -1.0}); }));            // a second count
  // A target, a side and a coefficient of one deviation.
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].ub = 3; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].ub = 2.5; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[8].lb = 3; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].lb = 0; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].coefs[1].second = -2; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].coefs[0].second = 2; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].coefs[1].second = 1; }));  // F + A <= t
  CHECK(refused([](auto&, std::vector<Row>& r) { r.erase(r.begin() + 7); }));       // one side only
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].ub = r[8].lb = 0; }));       // a target of 0
  CHECK(refused([](auto&, std::vector<Row>& r) { r[7].coefs.push_back({0, 1.0}); }));
  // One indicator shared by two categories, or two in one.
  CHECK(refused([](auto&, std::vector<Row>& r) {
    for (Row& row : r)
      for (auto& [j, v] : row.coefs)
        if (j == 21) j = 20;
  }));
  CHECK(refused([](std::vector<Col>& c, std::vector<Row>& r) {
    c.push_back({1, 0, 1, true});
    r[10].coefs[1].first = 22, r[11].coefs[1].first = 22;
  }));
  // The choices.
  CHECK(refused([](auto&, std::vector<Row>& r) { r[0].lb = -kInf; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[0].lb = r[0].ub = 2; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[0].coefs[0].second = 2; }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[0].coefs.pop_back(); }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r[0].coefs.push_back({2, 1.0}); }));  // x10 in two choices
  // The columns.
  CHECK(refused([](std::vector<Col>& c, auto&) { c[0].ub = 2, c[0].binary = false; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[0].lb = 1; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[0].cost = 1; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[12].cost = 1e-9; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[20].cost = 2; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[20].ub = 0; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[20].ub = 2, c[20].binary = false; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[12].lb = c[12].ub = 1e13; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[12].lb = -3, c[12].ub = -1; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[12].continuous = true; }));
  CHECK(refused([](std::vector<Col>& c, auto&) { c[0].continuous = true; }));
  CHECK(!refused([](std::vector<Col>& c, auto&) { c[12].lb = -5, c[12].ub = 1e30; }));  // say nothing
  CHECK(!refused([](std::vector<Col>& c, auto&) { c[20].lb = 1; }));  // at 1 already
  // Other columns and rows.
  CHECK(refused([](std::vector<Col>& c, auto&) { c.push_back({0, 0, 1, true}); }));  // in no row
  CHECK(refused([](std::vector<Col>& c, std::vector<Row>& r) {
    c.push_back({0, 0, 5, false});
    r[6].coefs.push_back({22, 1.0});
  }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r.push_back({-kInf, 3, {{0, 1.0}, {2, 1.0}}}); }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r.push_back({0, 0, {{12, 1.0}, {14, -1.0}}}); }));
  CHECK(refused([](auto&, std::vector<Row>& r) { r.push_back({1, 1, {{12, 1.0}}}); }));
  // A category without an indicator twice: which count is which is not told.
  {
    Bal twice = base;
    twice.add({1, 4, 5}, false, 1, 0, 3);
    CHECK(!take({}, twice).recognised);
  }
  // An item in no count: its bins cannot be told.
  {
    Bal q = base;
    q.cats.pop_back();
    q.cats.pop_back();
    q.add({0, 1, 2, 3, 4}, false, 1, 0, 5);  // item 5 in none
    CHECK(!take({}, q).recognised);
  }
  // The objective and the model.
  {
    Model m = base.model();
    m.sense = ObjSense::Maximize;
    MipProblem p = problem(m);
    CHECK(!balance_split(p, 3, true, 0).recognised);
    m = base.model();
    m.obj_offset = 1;
    p = problem(m);
    CHECK(!balance_split(p, 3, true, 0).recognised);
  }
  // Every early reason is told before anything is allocated.
  for (const auto& change : std::vector<std::function<void(std::vector<Col>&, std::vector<Row>&)>>{
           [](std::vector<Col>& c, auto&) { c[0].cost = 0.5; },
           [](std::vector<Col>& c, auto&) { c[3].continuous = true; },
           [](std::vector<Col>& c, auto&) { c[20].cost = 2; },
           [](auto&, std::vector<Row>& r) { r[7].lb = 0; },
           [](auto&, std::vector<Row>& r) { r[0].lb = r[0].ub = 2; },
       }) {
    MipProblem p = problem(base.model(change));
    const BalanceSplitReport r = balance_split(p, 3, true, 0);
    CHECK(r.early && !r.recognised && r.scratch_bytes == 0);
  }
  // Sizes: refused at once.
  BalanceSplitLimits lim;
  MipProblem p = problem(base.model());
  lim.max_cols = p.num_cols() - 1;
  BalanceSplitReport r = balance_split(p, 3, true, 0, lim);
  CHECK(!r.recognised && r.early);
  lim = {}, lim.max_items = 5;
  r = balance_split(p, 3, true, 0, lim);
  CHECK(!r.recognised && !r.early);
  // The scratch: a cap below what the tables can take refuses before they are allocated; at the bound it is taken.
  lim = {}, lim.max_scratch_bytes = balance_split_scratch_bound(p) - 1;
  r = balance_split(p, 3, true, 0, lim);
  CHECK(!r.recognised && r.early && r.scratch_bytes == 0);
  CHECK(r.reason != nullptr && std::string(r.reason) == "the scratch");
  lim.max_scratch_bytes = balance_split_scratch_bound(p);
  r = balance_split(p, 3, true, 0, lim);
  CHECK(r.recognised && r.scratch_bytes > 0 && r.scratch_bytes <= lim.max_scratch_bytes);
  // 64 categories with the total, not 65.
  for (const int cats : {63, 64}) {
    Bal q;
    q.n = 12, q.K = 2;
    for (int a = 0, g = 0; a < q.n && g < cats; ++a)
      for (int b = a + 1; b < q.n && g < cats; ++b, ++g) q.add({a, b}, true, 1);
    q.total(6, 6);
    MipProblem pq = problem(q.model());
    CHECK_EQ(balance_split(pq, 1, false, 0).recognised, cats == 63);
  }
}

// The proof fixes the lower bounds only; nothing else of p moves, and an indicator at 1 already is counted once.
TEST(balance_split_fixes_only_the_proven) {
  Bal q;
  q.n = 6, q.K = 2;
  q.add({0, 1, 2, 3}, true, 2);          // 4 = 2 x 2: not fixed
  q.add({2, 3, 4}, true, 1);             // 3: fixed
  q.add({0, 4}, true, 1);                // 2 = 2 x 1, but bin 0's count cannot be 1: fixed by the bounds
  q.cats.back().ub[0] = 0;
  q.add({1, 5}, true, 1);
  q.cats.back().on = true;               // 2 = 2 x 1 and at 1 already: not proven, at 1
  q.add({0, 2, 5}, true, 1);
  q.cats.back().on = true;               // 3, at 1 already: proven, not fixed again
  q.total(3, 3);
  const MipProblem p = problem(q.model());
  MipProblem s = p;
  const BalanceSplitReport r = balance_split(s, 1, true, 0);
  REQUIRE(r.recognised);
  CHECK_EQ(r.by_size, 2);
  CHECK_EQ(r.by_bounds, 1);
  CHECK_EQ(r.already, 1);
  CHECK_EQ(r.fixed, 2);
  CHECK(r.x.empty() && !r.tried_point);
  for (Index j = 0; j < p.num_cols(); ++j) {
    const bool fixed = std::find(r.fixed_cols.begin(), r.fixed_cols.end(), j) != r.fixed_cols.end();
    CHECK_EQ(s.col_lb[j], fixed ? 1.0 : p.col_lb[j]);
    CHECK_EQ(s.col_ub[j], p.col_ub[j]);
  }
  CHECK(s.row_lb == p.row_lb && s.row_ub == p.row_ub && s.cost == p.cost);
  // Mode 2: the same targets, nothing fixed.
  s = p;
  const BalanceSplitReport two = balance_split(s, 2, true, 0);
  CHECK_EQ(two.fixed, 0);
  CHECK(s.col_lb == p.col_lb);
  ModeScope scope(1);
  const Bal::Truth truth = q.truth();
  REQUIRE(truth.feasible);
  const SolveResult sr = solve(q.model(), quiet());
  CHECK(sr.status == Status::Optimal);
  CHECK_NEAR(sr.objective, static_cast<double>(truth.opt), 1e-9);
}

// The points: each holds the model (it is checked against every row before it is returned) and is never below the least
// cost; the same seed gives the same point.
TEST(balance_split_points_hold) {
  std::mt19937 rng(74504);
  int points = 0, optimal = 0, models = 0;
  const int iters = milp_test::sanitized_count(2000, 10);
  for (int t = 0; t < iters; ++t) {
    const Bal q = random_bal(rng);
    const MipProblem p = problem(q.model());
    MipProblem s = p;
    const BalanceSplitReport r = balance_split(s, 2, true, static_cast<std::uint64_t>(t));
    if (!r.recognised) continue;
    ++models;
    CHECK(!r.invalid);
    CHECK(r.scratch_bytes > 0 && r.scratch_bytes <= balance_split_scratch_bound(p));
    MipProblem s2 = p;
    const BalanceSplitReport again = balance_split(s2, 2, true, static_cast<std::uint64_t>(t));
    CHECK(r.x == again.x && r.placed.iterations == again.placed.iterations && r.work == again.work);
    if (r.x.empty()) {
      CHECK(r.placed.reason != nullptr);
      continue;
    }
    ++points;
    long long objective = -1;
    CHECK(integer_point_holds(p, r.x, &objective));
    CHECK_EQ(static_cast<double>(objective), r.objective);
    const Bal::Truth truth = q.truth();
    REQUIRE(truth.feasible);
    // Its indicators at 1 are those proven (or at 1 in the model): the least cost.
    CHECK_EQ(objective, truth.opt);
    optimal += objective == truth.opt;
  }
  CHECK(models > iters / 2);
  CHECK(points > models / 4);
  CHECK_EQ(optimal, points);
}

// The generator of the task: every forced indicator found, and a point with all of them and no other (the least cost).
TEST(balance_split_planted_generator) {
  for (const int seed : {300, 301, 302}) {
    std::mt19937 rng(static_cast<unsigned>(seed));
    const int K = seed == 302 ? 5 : 7, q = seed == 301 ? 192 : 180;
    const Bal b = planted(rng, K, q);
    MipProblem p = problem(b.model());
    const long long bound = balance_split_scratch_bound(p);
    const BalanceSplitReport r = balance_split(p, 3, true, static_cast<std::uint64_t>(seed));
    REQUIRE(r.recognised);
    CHECK_EQ(r.items, K * q);
    CHECK_EQ(r.paid, 59);
    CHECK_EQ(r.fixed, 48);
    CHECK(!r.x.empty());
    CHECK_EQ(r.objective, 48.0);
    CHECK(r.scratch_bytes > 0 && r.scratch_bytes <= bound);
  }
  if (milp_test::kSanitized) return;
  // A whole solve: the fixings make the bound, the point the answer.
  std::mt19937 rng(303);
  const Bal b = planted(rng, 7, 180);
  ModeScope scope(3);
  SolverParams sp = quiet();
  sp.node_limit = 0;
  const SolveResult r = solve(b.model(), sp);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, 48.0);
}

// The solves with the switch at 0 to 3 agree with every assignment's least cost; a start, no presolve, the point offered.
TEST(balance_split_solves_match_the_oracle) {
  // A few of these are fleets too (fleet_agg.hpp), and the solve of the added-up model would be a scan of its own.
  const milp_test::ScopedEnv fleet("MILP_FLEET_AGG", "0");
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  const int iters = it_env ? std::atoi(it_env) : 200;  // sanitizer builds too: the counts below need them, and it is cheap
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 74505u);
  const BalanceSplitCounts all0 = balance_split_counts();
  int infeasible = 0;
  for (int t = 0; t < iters; ++t) {
    const Bal q = random_bal(rng);
    const Model m = q.model();
    const Bal::Truth truth = q.truth();
    infeasible += !truth.feasible;
    for (int mode = 0; mode <= 3; ++mode) {
      ModeScope scope(mode);
      const BalanceSplitCounts c0 = balance_split_counts();
      SolverParams sp = quiet();
      sp.presolve = t % 4 != 1;
      sp.seed = static_cast<unsigned>(t);
      const SolveResult r = solve(m, sp);
      const BalanceSplitCounts c = minus(balance_split_counts(), c0);
      CHECK_EQ(c.scans, mode > 0 ? 1LL : 0LL);
      CHECK(mode != 2 || c.fixed == 0);
      CHECK(mode != 1 || c.points == 0);
      CHECK_EQ(c.invalid, 0LL);
      if (!truth.feasible) {
        CHECK(r.status == Status::Infeasible);
        CHECK(!r.has_solution);
        continue;
      }
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, static_cast<double>(truth.opt), 1e-6);
      CHECK_NEAR(r.bound, static_cast<double>(truth.opt), 1e-6);
      CHECK(m.violation(r.x).max() <= 1e-9);
      if (mode == 0 || t % 5 != 0) continue;
      // With the answer as a start: the proof alone.
      const BalanceSplitCounts s0 = balance_split_counts();
      const SolveResult s = solve(m, sp, r.x);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, static_cast<double>(truth.opt), 1e-6);
      CHECK_EQ(minus(balance_split_counts(), s0).points, 0LL);
      CHECK_EQ(minus(balance_split_counts(), s0).scans, 1LL);
    }
  }
  const BalanceSplitCounts all = minus(balance_split_counts(), all0);
  if (it_env) {
    std::printf("  %d models (%d infeasible); %lld scans, %lld recognised, %lld indicators fixed in %lld models, %lld "
                "points offered: %lld lost, %lld not taken, %lld taken; %lld misses\n",
                iters, infeasible, all.scans, all.recognised, all.fixed, all.proofs, all.points, all.lost, all.refused,
                all.accepted, all.misses);
  }
  CHECK(all.proofs > iters / 4);
  CHECK(all.accepted > iters / 10);
}

// A whole solve with a broken proof ends with a wrong answer on the near models: the test above would see it.
TEST(balance_split_broken_proofs_give_wrong_answers) {
  std::mt19937 rng(74506);
  int wrong[6] = {};
  for (int t = 0; t < milp_test::sanitized_count(500, 5); ++t) {
    const int kind = 1 + t % 5;
    // Break 1 shows on models whose indicators cannot all be 0 together, as the odd cycles.
    const Bal q = kind == 1 ? (t / 5 % 2 ? random_bal(rng) : odd_cycle(3 + 2 * (t / 10 % 3))) : near_bal(rng, kind);
    const Bal::Truth truth = q.truth();
    for (const int broken : {0, kind}) {
      ModeScope scope(1, broken);
      const SolveResult r = solve(q.model(), quiet());
      const bool right = truth.feasible ? r.status == Status::Optimal && std::abs(r.objective - static_cast<double>(truth.opt)) < 1e-6
                                        : r.status == Status::Infeasible;
      wrong[broken] += !right;
    }
  }
  CHECK_EQ(wrong[0], 0);
  for (int broken = 1; broken <= 5; ++broken) CHECK(wrong[broken] > 0);
}

// A corrupted point is refused by the model or lost in the searched problem, and the answer stays.
TEST(balance_split_corrupted_points_set_no_cutoff) {
  const Model m = small_bal().model();
  ModeScope scope(2);
  set_balance_split_mode(0);
  const SolveResult off = solve(m, quiet());
  set_balance_split_mode(2);
  REQUIRE(off.status == Status::Optimal);
  const std::vector<std::function<void(std::vector<double>&)>> corrupt = {
      [](std::vector<double>& x) { std::fill(x.begin(), x.end(), 0.0); },
      [](std::vector<double>& x) { *(std::find(x.begin(), x.end(), 1.0)) = 0.0; },  // an item in no bin
      [](std::vector<double>& x) { *(std::find(x.begin(), x.end(), 1.0)) = 0.5; },
      [](std::vector<double>& x) { *(std::find(x.begin(), x.end(), 1.0)) = std::nan(""); },
  };
  for (size_t k = 0; k < corrupt.size(); ++k) {
    for (int where = 0; where < 2; ++where) {
      if (where == 0) balance_split_hooks().constructed = corrupt[k];
      else pack_repair_hooks().projected = corrupt[k];
      const BalanceSplitCounts c0 = balance_split_counts();
      const SolveResult r = solve(m, quiet());
      const BalanceSplitCounts c = minus(balance_split_counts(), c0);
      balance_split_hooks() = {}, pack_repair_hooks() = {};
      CHECK(r.status == off.status);
      CHECK_EQ(r.objective, off.objective);
      CHECK_EQ(r.stats.nodes, off.stats.nodes);
      CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
      CHECK_EQ(c.accepted, 0LL);
      CHECK_EQ(c.invalid, where == 0 ? 1LL : 0LL);
      CHECK_EQ(c.points, where == 0 ? 0LL : 1LL);
    }
  }
}

// The construction's limits and the solve's at every poll: no point then, the fixings the same.
TEST(balance_split_limits) {
  std::mt19937 rng(74508);
  const Bal b = planted(rng, 7, 72);
  const MipProblem p = problem(b.model());
  MipProblem s = p;
  const BalanceSplitReport all = balance_split(s, 3, true, 5);
  REQUIRE(all.recognised && !all.x.empty() && all.fixed > 0);
  BalanceSplitLimits lim;
  lim.budget = 1000;
  s = p;
  BalanceSplitReport r = balance_split(s, 3, true, 5, lim);
  CHECK(r.x.empty() && r.placed.capped && r.placed.reason != nullptr);
  CHECK(r.placed.work >= lim.budget && r.placed.work < all.placed.work / 4);
  CHECK(r.fixed_cols == all.fixed_cols);
  lim = {}, lim.split_iterations = 1;
  s = p;
  r = balance_split(s, 3, true, 5, lim);
  CHECK(r.x.empty() && !r.placed.capped && r.placed.reason != nullptr);
  int polls = 0;
  lim = {}, lim.stop = [&](long long) { return ++polls, false; };
  s = p;
  CHECK(balance_split(s, 3, true, 5, lim).x == all.x);
  REQUIRE(polls > 3);
  for (int at = 1; at <= polls; ++at) {
    int k = 0;
    long long last = 0;
    lim.stop = [&](long long work) {
      CHECK(work >= last);
      last = work;
      return ++k >= at;
    };
    s = p;
    r = balance_split(s, 3, true, 5, lim);
    CHECK(r.fixed_cols == all.fixed_cols);
    CHECK(r.x.empty() ? r.placed.capped : r.x == all.x);
  }
  // The solve's limits: not run, and the answer the solve's (on a small model: the solves without it end).
  ModeScope scope(3);
  const Model small = small_bal().model();
  const auto counted = [&](const Model& model, const SolverParams& params, const std::vector<double>& start = {}) {
    const BalanceSplitCounts c0 = balance_split_counts();
    const SolveResult sr = solve(model, params, start);
    CHECK(!sr.has_solution || model.violation(sr.x).max() <= 1e-9);
    return minus(balance_split_counts(), c0);
  };
  SolverParams sp = quiet();
  CHECK_EQ(counted(small, sp).scans, 1LL);
  sp.work_limit = 0;
  CHECK_EQ(counted(small, sp).scans, 0LL);
  sp = quiet(), sp.time_limit = 0.0;
  CHECK_EQ(counted(small, sp).scans, 0LL);
  sp = quiet(), sp.mem_limit_mb = 1;
  CHECK_EQ(counted(small, sp).scans, 0LL);
  std::atomic<bool> interrupt{true};
  sp = quiet(), sp.interrupt = &interrupt;
  CHECK_EQ(counted(small, sp).scans, 0LL);
  // A race is offered the point once.
  sp = quiet(), sp.deterministic = false, sp.threads = 2, sp.racing = 2;
  BalanceSplitCounts c = counted(small, sp);
  CHECK_EQ(c.points, 1LL);
  CHECK(c.lost + c.refused + c.accepted <= 1);
  // A node limit of 0: the proof's bound, the point's answer.
  const Model m = b.model();
  sp = quiet(), sp.node_limit = 0;
  const SolveResult z = solve(m, sp);
  CHECK(z.bound >= static_cast<double>(all.fixed) - 1e-9);
  // The callback has the point in the model's columns first.
  sp = quiet();
  int calls = 0;
  sp.on_incumbent = [&](const std::vector<double>& x, double objective, double bound) {
    ++calls;
    CHECK(m.violation(x).max() <= 1e-9);
    CHECK(bound <= objective + 1e-9);
    return true;
  };
  const SolveResult cb = solve(m, sp);
  CHECK(calls >= 1);
  CHECK(cb.status == Status::Optimal);
  CHECK_EQ(cb.objective, all.objective);
  // A user start: the proof, no point.
  c = counted(m, quiet(), all.x);
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.fixed, static_cast<long long>(all.fixed));
  CHECK_EQ(c.tried, 0LL);
  // Several objectives and logical constraints: not such a model.
  const auto scans = [&](const Model& model) {
    const BalanceSplitCounts c0 = balance_split_counts();
    const SolveResult sr = solve(model, quiet());
    CHECK(sr.status == Status::Optimal);
    return minus(balance_split_counts(), c0).scans;
  };
  CHECK_EQ(scans(small), 1LL);
  Model two = small;
  Objective second;
  second.name = "second", second.priority = -1, second.cols = {1}, second.coefs = {1.0};
  two.objectives.push_back(second);
  CHECK_EQ(scans(two), 0LL);
  Model sos = small;
  sos.sos.push_back({"s", 1, {1, 2}, {1.0, 2.0}});
  CHECK_EQ(scans(sos), 0LL);
  // The duals are the model's: the indicators' bounds are set back.
  sp = quiet(), sp.duals = 2;
  set_balance_split_mode(0);
  const SolveResult d0 = solve(small, sp);
  REQUIRE(d0.status == Status::Optimal);
  for (const int mode : {1, 3}) {
    set_balance_split_mode(mode);
    const SolveResult d = solve(small, sp);
    CHECK(d.status == Status::Optimal);
    CHECK_EQ(d.objective, d0.objective);
    CHECK_EQ(d.has_duals, d0.has_duals);
    CHECK(d.reduced_cost == d0.reduced_cost);
    CHECK(d.row_dual == d0.row_dual);
  }
}

// The switch off: nothing is read, counted or changed.
TEST(balance_split_off_is_off) {
  std::mt19937 rng(74509);
  ModeScope scope(0);
  for (int t = 0; t < 20; ++t) {
    const Bal q = random_bal(rng);
    const BalanceSplitCounts c0 = balance_split_counts();
    const SolveResult r = solve(q.model(), quiet());
    const BalanceSplitCounts c = minus(balance_split_counts(), c0);
    CHECK_EQ(c.scans + c.early + c.recognised + c.tried + c.points + c.scan_work + c.work, 0LL);
    CHECK(r.status == Status::Optimal || r.status == Status::Infeasible);
  }
}
