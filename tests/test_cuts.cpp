// Tests for the cutting-plane separators and the root cut loop. The key test
// is validity: every generated cut must be satisfied by every feasible
// (mixed-)integer point of small random problems.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/cuts/mcf.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Number of random instances; scaled by MILP_TEST_SCALE for long stress runs.
int iters(int base) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_TEST_SCALE");
  return v ? base * std::max(1, std::atoi(v)) : base;
}

std::map<std::string, int> g_origin_count;

MipProblem make_problem(const Model& m) {
  MipProblem p;
  bool ok = MipProblem::from_model(m, &p);
  (void)ok;
  return p;
}

// Calls f(x_int) for every assignment of the (bounded) integer variables;
// continuous entries of x are left at 0.
template <class F>
void enumerate_ints(const MipProblem& p, F&& f) {
  const Index n = p.num_cols();
  std::vector<double> x(n, 0.0);
  for (Index j = 0; j < n; ++j) x[j] = p.is_int[j] ? p.col_lb[j] : 0.0;
  for (;;) {
    f(x);
    Index j = 0;
    for (; j < n; ++j) {
      if (!p.is_int[j]) continue;
      if (x[j] < p.col_ub[j]) {
        x[j] += 1.0;
        break;
      }
      x[j] = p.col_lb[j];
    }
    if (j == n) return;
  }
}

// Solves min cost x over the continuous variables with the integers fixed at x_int.
// Returns +inf if infeasible, -inf if unbounded.
double solve_fixed(const MipProblem& p, const std::vector<double>& x_int, const std::vector<double>& cost,
                   std::vector<double>* xout = nullptr) {
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) lb[j] = ub[j] = x_int[j];
  }
  DualSimplex lp;
  lp.load(p.A, cost, lb, ub, p.row_lb, p.row_ub);
  LpOptions o;
  o.perturb = false;
  const LpStatus st = lp.solve(o);
  if (st == LpStatus::Infeasible) return kInf;
  if (st == LpStatus::Unbounded) return -kInf;
  if (st != LpStatus::Optimal) return kInf;
  if (xout) *xout = lp.col_values();
  return lp.objective();
}

// Max violation of `cut` over all feasible mixed-integer points (<= 0 means valid).
double cut_max_violation(const MipProblem& p, const Cut& cut) {
  std::vector<double> c(p.num_cols(), 0.0);
  for (size_t k = 0; k < cut.idx.size(); ++k) c[cut.idx[k]] -= cut.val[k];
  double worst = -kInf;
  enumerate_ints(p, [&](const std::vector<double>& x) {
    const double v = solve_fixed(p, x, c);
    if (v == kInf) return;  // infeasible assignment
    worst = std::max(worst, -v - cut.rhs);
  });
  return worst;
}

// Optimal objective (internal min sense, with offset) by enumeration.
double enumerate_optimum(const MipProblem& p) {
  double best = kInf;
  enumerate_ints(p, [&](const std::vector<double>& x) { best = std::min(best, solve_fixed(p, x, p.cost)); });
  return best == kInf || best == -kInf ? best : best + p.offset;
}

// Small random MILP: integers in [-1, 3] or binaries, bounded continuous
// variables, random rows (some knapsack-like), variable bounds and a demand
// row. Rows are built around a random point x0, so most instances are feasible.
Model random_mip(std::mt19937& rng, bool mixed, bool big = false) {
  ModelBuilder b;
  const int ni = big ? 8 + rng() % 12 : 2 + rng() % 4;
  const int nc = mixed ? (big ? 2 + rng() % 8 : 1 + rng() % 3) : 0;
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  const bool frac = rng() % 2;
  auto coef = [&](int range) {
    double v = static_cast<int>(rng() % (2 * range + 1)) - range;
    if (frac) v += std::round(U(rng) * 100) / 100.0;
    return v;
  };
  std::vector<Index> ints, conts;
  std::vector<double> x0;
  for (int j = 0; j < ni; ++j) {
    const bool bin = rng() % 2;
    const double lo = bin ? 0 : -1.0 + static_cast<int>(rng() % 2), up = bin ? 1 : 3;
    ints.push_back(b.add_col("i" + std::to_string(j), coef(10), lo, up, bin ? VarType::Binary : VarType::Integer));
    x0.push_back(lo + static_cast<int>(rng() % static_cast<unsigned>(up - lo + 1)));
  }
  for (int j = 0; j < nc; ++j) {
    const double lo = rng() % 3 == 0 ? -2.0 : 0.0, up = 5.0 + rng() % 10;
    conts.push_back(b.add_col("c" + std::to_string(j), coef(10), lo, up));
    x0.push_back(lo + (up - lo) * (0.5 + 0.5 * U(rng)));
  }
  const int nr = big ? 4 + rng() % 12 : 1 + rng() % 4;
  for (int r = 0; r < nr; ++r) {
    std::vector<std::pair<Index, double>> terms;
    for (Index j : ints) {
      if (rng() % 3 == 0) continue;
      terms.emplace_back(j, rng() % 4 == 0 ? coef(9) : std::abs(coef(9)) + 1.0);
    }
    for (Index j : conts) {
      if (rng() % 2) terms.emplace_back(j, coef(5));
    }
    if (terms.empty()) continue;
    double act = 0.0;
    for (auto& t : terms) act += t.second * x0[t.first];
    const double slack = rng() % 3 == 0 ? 0.0 : std::round(std::abs(U(rng)) * 800) / 100.0;
    const int kind = rng() % 4;
    double lo = -kInf, up = act + slack;
    if (kind == 1) lo = act - slack, up = kInf;
    if (kind == 2) lo = act - slack - std::abs(coef(5));
    if (kind == 3) lo = up = std::round(act * 100) / 100.0;
    const Index row = b.add_row("r" + std::to_string(r), lo, up);
    for (auto& t : terms) b.add_coef(row, t.first, t.second);
  }
  // Variable upper / lower bounds x_c <= u y + d, x_c >= l y.
  for (Index c : conts) {
    if (rng() % 3 == 0) continue;
    const Index y = ints[rng() % ints.size()];
    const double u = 1.0 + rng() % 8, d = rng() % 3 == 0 ? 1.0 : 0.0;
    if (rng() % 4 == 0) {
      const Index row = b.add_row("vlb", -kInf, 0.0);  // l y - x <= 0
      b.add_coef(row, c, -1.0);
      b.add_coef(row, y, 1.0 + rng() % 3);
    } else {
      const Index row = b.add_row("vub", rng() % 2 ? -kInf : -20.0, d);
      b.add_coef(row, c, 1.0);
      b.add_coef(row, y, -u);
    }
  }
  // A demand-like row to make fixed-charge structure binding.
  if (!conts.empty() && rng() % 2) {
    const Index row = b.add_row("dem", 1.0 + rng() % 6, kInf);
    for (Index c : conts) b.add_coef(row, c, 1.0);
  }
  b.model().sense = rng() % 2 ? ObjSense::Minimize : ObjSense::Maximize;
  return b.build();
}

// Small random fixed-charge network: flows x_a >= 0 with x_a <= u_a y_a (y binary or
// integer "modules"), node balances with supplies/demands (equalities or inequalities),
// sometimes a minimum flow x_a >= l_a y_a and a budget row on the y. Built around a
// feasible point (flow along a random spanning arborescence plus random extra flow).
Model random_fcnf(std::mt19937& rng, bool big = false) {
  ModelBuilder b;
  const int nn = big ? 5 + rng() % 6 : 3 + rng() % 2;
  const int na = big ? nn + 4 + rng() % 10 : nn + rng() % 3;
  std::vector<std::pair<int, int>> arcs;
  for (int v = 1; v < nn; ++v) arcs.emplace_back(static_cast<int>(rng() % v), v);  // arborescence from 0
  while (static_cast<int>(arcs.size()) < na) {
    const int i = rng() % nn, j = rng() % nn;
    if (i != j) arcs.emplace_back(i, j);
  }
  std::vector<double> flow(arcs.size(), 0.0), dem(nn, 0.0);
  for (size_t a = 0; a < arcs.size(); ++a) {
    flow[a] = rng() % 3 == 0 ? 0.0 : static_cast<double>(rng() % 7);
    dem[arcs[a].second] += flow[a];
    dem[arcs[a].first] -= flow[a];
  }
  const bool modules = rng() % 3 == 0;
  std::vector<Index> x, y;
  for (size_t a = 0; a < arcs.size(); ++a) {
    const double u = modules ? 2.0 + rng() % 4 : std::max(flow[a], 1.0) + rng() % 12;
    const double ymax = modules ? 3.0 : 1.0;
    x.push_back(b.add_col("x" + std::to_string(a), 0.1 * (rng() % 10), 0.0, rng() % 4 == 0 ? 20.0 : kInf));
    y.push_back(b.add_col("y" + std::to_string(a), 1.0 + rng() % 20, 0.0, ymax,
                          modules ? VarType::Integer : VarType::Binary));
    if (modules && flow[a] > ymax * u) flow[a] = ymax * u;  // keep the point roughly feasible
    const Index r = b.add_row("vub" + std::to_string(a), -kInf, 0.0);
    b.add_coef(r, x[a], 1.0), b.add_coef(r, y[a], -u);
    if (rng() % 5 == 0) {
      const Index r2 = b.add_row("vlb" + std::to_string(a), -kInf, 0.0);  // x >= l y
      b.add_coef(r2, x[a], -1.0), b.add_coef(r2, y[a], 1.0);
    }
  }
  for (int v = 0; v < nn; ++v) {
    // inflow - outflow (=|>=|<=) demand
    const int kind = rng() % 4;
    const double d = dem[v];
    const Index r = b.add_row("bal" + std::to_string(v), kind == 2 ? -kInf : d, kind == 1 ? kInf : d);
    for (size_t a = 0; a < arcs.size(); ++a) {
      if (arcs[a].second == v) b.add_coef(r, x[a], 1.0);
      if (arcs[a].first == v) b.add_coef(r, x[a], -1.0);
    }
  }
  if (rng() % 3 == 0) {
    const Index r = b.add_row("budget", -kInf, static_cast<double>(arcs.size()) - 1.0);
    for (Index j : y) b.add_coef(r, j, 1.0);
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

// Small random multi-commodity network design (n5-3 like): per-commodity flows x_ak >= 0 on a
// bidirected tree plus extra arcs, single-commodity balances (purely continuous rows), arc
// capacity rows sum_k x_ak <= c1 y_a1 (+ c2 y_a2) with integer modules y, sometimes an
// aggregated arc flow column f_a = sum_k x_ak with f_a <= capacity instead.
Model random_mcnd(std::mt19937& rng) {
  ModelBuilder b;
  const int nn = 3 + rng() % 2;
  std::vector<std::pair<int, int>> arcs;
  for (int v = 1; v < nn; ++v) {
    const int u = rng() % v;
    arcs.emplace_back(u, v);
    if (rng() % 2) arcs.emplace_back(v, u);
  }
  while (arcs.size() < static_cast<size_t>(nn) + 1) {
    const int i = rng() % nn, j = rng() % nn;
    if (i != j) arcs.emplace_back(i, j);
  }
  const int nk = 2 + rng() % 2;
  const double c1 = 2.0 + rng() % 3, c2 = 5.0 + rng() % 5;
  const bool two_modules = rng() % 2;
  const bool aggregated = rng() % 3 == 0;
  std::vector<std::vector<Index>> x(arcs.size());
  for (size_t a = 0; a < arcs.size(); ++a) {
    const Index y1 = b.add_col("y1_" + std::to_string(a), 3.0 + rng() % 5, 0.0, two_modules ? 1.0 : 2.0,
                               VarType::Integer);
    const Index y2 = two_modules ? b.add_col("y2_" + std::to_string(a), 6.0 + rng() % 5, 0.0, 1.0, VarType::Integer) : -1;
    const Index cap = b.add_row("cap" + std::to_string(a), -kInf, 0.0);
    for (int k = 0; k < nk; ++k) x[a].push_back(b.add_col("x" + std::to_string(a) + "_" + std::to_string(k), 0.1 * (rng() % 5), 0.0, kInf));
    if (aggregated) {
      const Index f = b.add_col("f" + std::to_string(a), 0.0, 0.0, kInf);
      const Index def = b.add_row("def" + std::to_string(a), 0.0, 0.0);
      b.add_coef(def, f, 1.0);
      for (Index j : x[a]) b.add_coef(def, j, -1.0);
      b.add_coef(cap, f, 1.0);
    } else {
      for (Index j : x[a]) b.add_coef(cap, j, 1.0);
    }
    b.add_coef(cap, y1, -c1);
    if (y2 >= 0) b.add_coef(cap, y2, -c2);
  }
  for (int k = 0; k < nk; ++k) {
    const int o = rng() % nn;
    int d = rng() % nn;
    if (d == o) d = (o + 1) % nn;
    const double dem = 1.0 + rng() % 4;
    for (int v = 0; v < nn; ++v) {
      // outflow - inflow = supply (+dem at the origin, -dem at the destination)
      const double s = v == o ? dem : v == d ? -dem : 0.0;
      const int kind = rng() % 5;  // mostly equalities, sometimes >= at the origin
      const Index r = b.add_row("bal" + std::to_string(k) + "_" + std::to_string(v), s, kind == 0 && v == o ? kInf : s);
      for (size_t a = 0; a < arcs.size(); ++a) {
        if (arcs[a].first == v) b.add_coef(r, x[a][k], 1.0);
        if (arcs[a].second == v) b.add_coef(r, x[a][k], -1.0);
      }
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

// Random multi-commodity network design for the network cut-set separator: arcs (directed) or edges
// (undirected: one flow column per direction and commodity, both in the edge's capacity row) with
// capacity rows sum_k x <= c y (y binary or a small integer module count), commodity balances
// (outflow - inflow = supply, sometimes as inequalities), optionally per-commodity linking x_k <= d_k y.
// `big`: more nodes and commodities (for the solver, not for enumeration).
// totals: every arc also has its total flow T_a = sum of its flow columns (an equation with unit coefficients,
// which looks like a flow row) and a second capacity row on T_a, as in n5-3.
Model random_netdesign(std::mt19937& rng, bool undirected, bool big = false, bool totals = false) {
  ModelBuilder b;
  const int nn = big ? 5 + rng() % 4 : 3 + rng() % 2;
  std::vector<std::pair<int, int>> arcs;
  for (int v = 1; v < nn; ++v) arcs.emplace_back(static_cast<int>(rng() % v), v);
  const int extra = big ? 3 + rng() % 6 : rng() % 2;
  for (int t = 0; t < extra; ++t) {
    const int i = rng() % nn, j = rng() % nn;
    if (i != j) arcs.emplace_back(i, j);
  }
  if (!undirected) {
    const size_t na = arcs.size();
    for (size_t a = 0; a < na; ++a) {
      if (rng() % 2) arcs.emplace_back(arcs[a].second, arcs[a].first);
    }
  }
  const int nk = big ? 2 + rng() % 3 : 1 + rng() % 2;
  const bool modules = rng() % 2;
  const bool linking = !modules && rng() % 2;
  std::vector<double> dem(nk);
  for (int k = 0; k < nk; ++k) dem[k] = 1.0 + rng() % 5;
  const double c = modules ? 2.0 + rng() % 4 : 3.0 + rng() % 6;
  std::vector<std::vector<std::vector<Index>>> x(arcs.size());  // [arc][commodity][direction]
  for (size_t a = 0; a < arcs.size(); ++a) {
    const Index y = b.add_col("y" + std::to_string(a), 2.0 + rng() % 9, 0.0, modules ? 2.0 : 1.0,
                              modules ? VarType::Integer : VarType::Binary);
    const Index cap = b.add_row("cap" + std::to_string(a), -kInf, 0.0);
    b.add_coef(cap, y, -c);
    x[a].resize(nk);
    for (int k = 0; k < nk; ++k) {
      for (int dir = 0; dir < (undirected ? 2 : 1); ++dir) {
        const Index j = b.add_col("x" + std::to_string(a) + "_" + std::to_string(k) + "_" + std::to_string(dir),
                                  0.1 * (rng() % 5), 0.0, kInf);
        x[a][k].push_back(j);
        b.add_coef(cap, j, 1.0);
        if (linking) {
          const Index lk = b.add_row("lk", -kInf, 0.0);
          b.add_coef(lk, j, 1.0), b.add_coef(lk, y, -dem[k]);
        }
      }
    }
    if (totals) {
      const Index tot = b.add_col("T" + std::to_string(a), 0.0, 0.0, kInf);
      const Index def = b.add_row("def" + std::to_string(a), 0.0, 0.0);
      b.add_coef(def, tot, -1.0);
      for (int k = 0; k < nk; ++k) {
        for (Index j : x[a][k]) b.add_coef(def, j, 1.0);
      }
      const Index cap2 = b.add_row("capT" + std::to_string(a), -kInf, 0.0);
      b.add_coef(cap2, tot, 1.0), b.add_coef(cap2, y, -c);
    }
  }
  for (int k = 0; k < nk; ++k) {
    const int o = rng() % nn;
    int d = rng() % nn;
    if (d == o) d = (o + 1) % nn;
    for (int v = 0; v < nn; ++v) {
      const double s = v == o ? dem[k] : v == d ? -dem[k] : 0.0;
      const int kind = rng() % 6;  // mostly equalities, sometimes >= at the origin or <= at the destination
      const double lo = kind == 0 && v == d ? -kInf : s, up = kind == 1 && v == o ? kInf : s;
      const Index r = b.add_row("bal" + std::to_string(k) + "_" + std::to_string(v), lo, up);
      for (size_t a = 0; a < arcs.size(); ++a) {
        for (size_t dir = 0; dir < x[a][k].size(); ++dir) {
          const int tail = dir == 0 ? arcs[a].first : arcs[a].second, head = dir == 0 ? arcs[a].second : arcs[a].first;
          if (tail == v) b.add_coef(r, x[a][k][dir], 1.0);
          if (head == v) b.add_coef(r, x[a][k][dir], -1.0);
        }
      }
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

// Random network design with integer capacity modules, with its structure (MILP_MCF_MODULES, T-0977): 3-5 nodes (big:
// 6-8), 1-4 commodities, per arc 2-3 module columns of common sizes and sometimes a constant capacity,
//   sum_k x_ak <= base_a + sum_m size_m y_am,
// undirected: both directions of every commodity share it; totals: the arcs' total flows and their equations, as in
// n5-3. wide: the module counts are unbounded in effect (no enumeration), else at most 2^10 assignments.
struct ModuleNet {
  int nodes = 0;
  bool undirected = false;
  std::vector<std::pair<int, int>> arcs;
  std::vector<int> from, to;  // per commodity
  std::vector<double> demand, base, size;
  std::vector<std::vector<Index>> y;                 // [arc][module]
  std::vector<std::vector<std::vector<Index>>> x;  // [arc][commodity][direction]
  Model m;
};

ModuleNet random_modules(std::mt19937& rng, bool undirected, bool totals, bool wide, bool big = false) {
  ModuleNet N;
  ModelBuilder b;
  N.undirected = undirected;
  N.nodes = big ? 6 + rng() % 3 : 3 + rng() % 3;
  for (int v = 1; v < N.nodes; ++v) N.arcs.emplace_back(static_cast<int>(rng() % v), v);
  const size_t max_arcs = big ? 2 * static_cast<size_t>(N.nodes) : wide ? 7 : 5;
  while (N.arcs.size() < max_arcs && (big || rng() % 4)) {
    const int i = rng() % N.nodes, j = rng() % N.nodes;
    if (i != j) N.arcs.emplace_back(i, j);
  }
  const int nk = 1 + rng() % 4;
  const size_t nm = N.arcs.size() <= 3 || wide || big ? 2 + rng() % 2 : 2;
  N.size = {2.0 + rng() % 3, 5.0 + rng() % 5, 11.0 + rng() % 7};
  if (rng() % 3 == 0) N.size[1] = 3.0 * N.size[0];  // sizes that divide each other
  N.size.resize(nm);
  const bool bases = rng() % 3 == 0;
  N.x.resize(N.arcs.size()), N.y.resize(N.arcs.size());
  for (size_t a = 0; a < N.arcs.size(); ++a) {
    N.base.push_back(bases && rng() % 2 ? 1.0 + rng() % 3 : 0.0);
    const Index cap = b.add_row("cap" + std::to_string(a), -kInf, N.base[a]);
    const Index cap2 = totals ? b.add_row("capT" + std::to_string(a), -kInf, N.base[a]) : -1;
    for (size_t t = 0; t < nm; ++t) {
      const Index y = b.add_col("y" + std::to_string(a) + "_" + std::to_string(t),
                                (1.0 + 0.8 * N.size[t]) * (0.7 + 0.1 * (rng() % 7)), 0.0, wide ? 1000.0 : big ? 3.0 : 1.0,
                                VarType::Integer);
      N.y[a].push_back(y);
      b.add_coef(cap, y, -N.size[t]);
      if (totals) b.add_coef(cap2, y, -N.size[t]);
    }
    const Index def = totals ? b.add_row("def" + std::to_string(a), 0.0, 0.0) : -1;
    if (totals) {
      const Index tot = b.add_col("T" + std::to_string(a), 0.0, 0.0, kInf);
      b.add_coef(def, tot, -1.0), b.add_coef(cap2, tot, 1.0);
    }
    N.x[a].resize(nk);
    for (int k = 0; k < nk; ++k) {
      for (int dir = 0; dir < (undirected ? 2 : 1); ++dir) {
        const Index j = b.add_col("x" + std::to_string(a) + "_" + std::to_string(k) + "_" + std::to_string(dir),
                                  0.1 * (rng() % 5), 0.0, kInf);
        N.x[a][k].push_back(j);
        b.add_coef(cap, j, 1.0);
        if (totals) b.add_coef(def, j, 1.0);
      }
    }
  }
  for (int k = 0; k < nk; ++k) {
    int o = rng() % N.nodes, d = rng() % N.nodes;
    if (d == o) d = (o + 1) % N.nodes;
    if (!undirected && o > d) std::swap(o, d);  // the tree's arcs lead to larger nodes
    N.from.push_back(o), N.to.push_back(d);
    N.demand.push_back(1.0 + 0.5 * (rng() % 9));
    for (int v = 0; v < N.nodes; ++v) {
      const double s = v == o ? N.demand[k] : v == d ? -N.demand[k] : 0.0;
      const Index r = b.add_row("bal" + std::to_string(k) + "_" + std::to_string(v), s, s);
      for (size_t a = 0; a < N.arcs.size(); ++a) {
        for (size_t dir = 0; dir < N.x[a][k].size(); ++dir) {
          if ((dir == 0 ? N.arcs[a].first : N.arcs[a].second) == v) b.add_coef(r, N.x[a][k][dir], 1.0);
          if ((dir == 0 ? N.arcs[a].second : N.arcs[a].first) == v) b.add_coef(r, N.x[a][k][dir], -1.0);
        }
      }
    }
  }
  b.model().sense = ObjSense::Minimize;
  N.m = b.build();
  return N;
}

// The cut-set cut of the contract (mcf.hpp, McfModuleSearch), written out: S as a mask of nodes, the commodities that
// must cross into S (rev: out of S, the same for S's complement; both: either way, undirected only), the arcs of `cap`
// (a mask) by their capacity and the others by their flow, the divisor delta:
//   sum_{A1} x_a / (delta f) + sum_{A2} sum_m (floor(c_m / delta) + min(1, frac(c_m / delta) / f)) y_am >= ceil(D / delta),
// D less the constant capacities of A2. False if there is no such cut (no demand, f out of the c-MIR's range).
// wrong: 1 the side one too large; 2 f of the divisor delta2; 3 a commodity counted that does not cross.
bool module_cut(const ModuleNet& N, unsigned S, int mode, unsigned cap, double delta, Cut* cut, int wrong = 0,
                double delta2 = 0.0) {
  double D = 0.0;
  bool extra = false;
  std::vector<int> dir(N.from.size(), 0);  // 1: into S, -1: out of S, 0: not counted
  for (size_t k = 0; k < N.from.size(); ++k) {
    const bool o = S >> N.from[k] & 1, d = S >> N.to[k] & 1;
    if (!o && d && mode != 1) dir[k] = 1;
    if (o && !d && mode != 0) dir[k] = -1;
    if (dir[k] != 0) D += N.demand[k];
    if (wrong == 3 && dir[k] == 0 && !extra) D += N.demand[k], extra = true;
  }
  if (wrong == 3 && !extra) return false;
  std::vector<size_t> flow, capacity;
  for (size_t a = 0; a < N.arcs.size(); ++a) {
    const bool t = S >> N.arcs[a].first & 1, h = S >> N.arcs[a].second & 1;
    if (t == h || (!N.undirected && (mode == 0 ? t : h))) continue;
    (cap >> a & 1 ? capacity : flow).push_back(a);
    if (cap >> a & 1) D -= N.base[a];
  }
  if (D <= 1e-6 || flow.size() + capacity.size() == 0) return false;
  auto frac = [](double v) { return v - std::floor(v); };
  double f = frac(D / delta);
  if (f < 1.001e-3 || f > 0.9999) return false;
  const double side = std::ceil(D / delta) + (wrong == 1);
  if (wrong == 2) {
    f = frac(D / delta2);
    if (f < 1.001e-3 || f > 0.9999) return false;
  }
  cut->idx.clear(), cut->val.clear();
  for (size_t a : flow) {
    for (size_t k = 0; k < N.from.size(); ++k) {
      for (size_t r = 0; r < N.x[a][k].size() && dir[k] != 0; ++r) {
        const int head = r == 0 ? N.arcs[a].second : N.arcs[a].first;
        if ((S >> head & 1) == (dir[k] > 0)) cut->idx.push_back(N.x[a][k][r]), cut->val.push_back(-1.0 / (delta * f));
      }
    }
  }
  for (size_t a : capacity) {
    for (size_t t = 0; t < N.size.size(); ++t) {
      const double q = N.size[t] / delta;
      const double c = std::floor(q + 1e-12) + std::min(1.0, std::max(0.0, q - std::floor(q + 1e-12)) / f);
      if (c > 0.0) cut->idx.push_back(N.y[a][t]), cut->val.push_back(-c);
    }
  }
  cut->rhs = -side;
  return true;
}

// The feasible assignments of the integer columns.
std::vector<std::vector<double>> feasible_ints(const MipProblem& p) {
  std::vector<std::vector<double>> out;
  const std::vector<double> zero(p.num_cols(), 0.0);
  enumerate_ints(p, [&](const std::vector<double>& x) {
    if (solve_fixed(p, x, zero) != kInf) out.push_back(x);
  });
  return out;
}

// cut_max_violation over those assignments.
double cut_violation_at(const MipProblem& p, const Cut& cut, const std::vector<std::vector<double>>& points) {
  std::vector<double> c(p.num_cols(), 0.0);
  for (size_t k = 0; k < cut.idx.size(); ++k) c[cut.idx[k]] -= cut.val[k];
  double worst = -kInf;
  for (const std::vector<double>& x : points) worst = std::max(worst, -solve_fixed(p, x, c) - cut.rhs);
  return worst;
}

// Runs the cut loop with the given separators and checks every cut.
void check_cuts_valid(const MipProblem& p, const CutLoopOptions& opt, int* ncuts, int* ninvalid) {
  // Flow cover cuts are opt-in in the solver; the validity tests always include them.
  // Restored on return: the switches must not leak into the tests after this one (T-0037).
  milp_test::ScopedEnv env("MILP_FLOWCOVER", "1");
  env.set("MILP_MIR_INTAGG", "1");
  env.set("MILP_MIR_INTAGG_GENERAL", "0");  // integer path aggregation through binaries too
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  cut_loop(p, lp, opt, log, timer, kInf, &cuts);
  for (const Cut& c : cuts) {
    ++*ncuts;
    ++g_origin_count[c.origin];
    const double viol = cut_max_violation(p, c);
    if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
      ++*ninvalid;
      std::fprintf(stderr, "  invalid %s cut (violation %g):", c.origin, viol);
      for (size_t k = 0; k < c.idx.size(); ++k) std::fprintf(stderr, " %+g x%d", c.val[k], c.idx[k]);
      std::fprintf(stderr, " <= %g\n", c.rhs);
    }
  }
}

CutLoopOptions only(bool gomory, bool cover, bool mir, bool clique = false, bool mcf = false) {
  CutLoopOptions o;
  o.gomory = gomory, o.cover = cover, o.mir = mir, o.clique = clique, o.mcf = mcf || (gomory && cover && mir && clique);
  o.max_rounds = 10;
  o.stall_rounds = 100;
  return o;
}

}  // namespace

TEST(cuts_cover_knapsack) {
  // max x1 + x2 + x3 + x4  s.t. 5x1 + 5x2 + 5x3 + 9x4 <= 9: cover x1+x2+x3 (+ lifted x4) <= 1.
  ModelBuilder b;
  for (int j = 0; j < 4; ++j) b.add_col("x" + std::to_string(j), 1.0, 0, 1, VarType::Binary);
  Index r = b.add_row("k", -kInf, 9.0);
  for (int j = 0; j < 4; ++j) b.add_coef(r, j, j == 3 ? 9.0 : 5.0);
  b.model().sense = ObjSense::Maximize;
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, true, false), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, -1.8, 1e-9);
  CHECK_NEAR(st.bound_after, -1.0, 1e-6);
  REQUIRE(!cuts.empty());
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

// MILP_CUT_ROWTOL (T-0178, cut.hpp): a model row is exact when its coefficients are integers on integer columns
// (integers, and implied integers with integral bounds) and its finite sides are integral; every other row is
// inexact. The LP's row scaling (powers of two) is undone exactly, a large integral coefficient included.
TEST(cuts_row_exact) {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0, 5, VarType::Integer);
  const Index y = b.add_col("y", 0.0, -2, 7, VarType::Integer);
  const Index c = b.add_col("c", 0.0, 0, 4);    // continuous
  const Index zi = b.add_col("zi", 0.0, 0, 3);  // implied integer, integral bounds
  const Index zf = b.add_col("zf", 0.0, 0, 2.5);  // implied integer, a fractional bound
  struct RowCase {
    double lo, up;
    std::vector<std::pair<Index, double>> terms;
    bool exact;
  };
  const std::vector<RowCase> rows = {
      {-kInf, 7.0, {{x, 2.0}, {y, 3.0}}, true},
      {-4.0, -4.0, {{x, 2.0}, {y, 3.0}}, true},              // equation
      {-1.0, 9.0, {{x, 2.0}, {y, -3.0}}, true},              // ranged
      {5.0, kInf, {{x, 123456789.0}, {y, 3.0}}, true},       // scaled by the LP
      {-kInf, 7.0, {{x, 2.0}, {y, 1.5}}, false},             // fractional coefficient
      {-kInf, 7.0, {{x, 3e-7}, {y, 1.0}}, false},            // tiny fractional coefficient
      {-kInf, 7.5, {{x, 2.0}, {y, 3.0}}, false},             // fractional side
      {-0.5, 7.0, {{x, 2.0}, {y, 3.0}}, false},              // fractional other side
      {3.999999, 3.999999, {{x, 3.0}, {y, 2.0}}, false},     // equation with a fractional side
      {-kInf, 7.0, {{x, 2.0}, {c, 1.0}}, false},             // continuous column
      {-kInf, 7.0, {{x, 2.0}, {zi, 1.0}}, true},             // implied integer with integral bounds
      {-kInf, 7.0, {{x, 2.0}, {zf, 1.0}}, false},            // implied integer with a fractional bound
  };
  for (const RowCase& rc : rows) {
    const Index r = b.add_row("r", rc.lo, rc.up);
    for (const auto& [j, a] : rc.terms) b.add_coef(r, j, a);
  }
  MipProblem p = make_problem(b.build());
  p.implied_int.assign(p.num_cols(), 0);
  p.implied_int[zi] = p.implied_int[zf] = 1;
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  for (Index i = 0; i < static_cast<Index>(rows.size()); ++i) {
    if (!CHECK(cut_row_exact(p, lp, i) == rows[i].exact)) std::printf("  row %d\n", static_cast<int>(i));
  }
}

namespace {

// The root cut loop on p with MILP_CUT_ROWTOL = rowtol: the most any of its cuts cuts off one of the points
// (sum val x - rhs; <= 0: every point kept), and the number of cuts.
double rowtol_cut_depth(const MipProblem& p, const CutLoopOptions& opt, const char* rowtol,
                        const std::vector<std::vector<double>>& points, int* ncuts) {
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", rowtol);
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  cut_loop(p, lp, opt, log, timer, kInf, &cuts);
  *ncuts = static_cast<int>(cuts.size());
  double depth = -kInf;
  for (const Cut& cut : cuts) {
    for (const std::vector<double>& x : points) {
      double s = 0.0;
      for (size_t k = 0; k < cut.idx.size(); ++k) s += cut.val[k] * x[cut.idx[k]];
      depth = std::max(depth, s - cut.rhs);
    }
  }
  return depth;
}

// The integer points meet an inexact row of p only within the row tolerance 1e-6 (T-0157): with the switch off
// (0) the separator's cuts cut some of them off, with its part on (`bit`) or all of it (1) they keep every one.
void check_rowtol_keeps_points(const char* what, const MipProblem& p, const CutLoopOptions& opt, const char* bit,
                               const std::vector<std::vector<double>>& points) {
  int n_off = 0, n_bit = 0, n_all = 0;
  const double off = rowtol_cut_depth(p, opt, "0", points, &n_off);
  const double on_bit = rowtol_cut_depth(p, opt, bit, points, &n_bit);
  const double on_all = rowtol_cut_depth(p, opt, "1", points, &n_all);
  bool ok = CHECK(off > 1e-8);
  ok = CHECK(on_bit <= 1e-12) && ok;
  ok = CHECK(on_all <= 1e-12) && ok;
  if (!ok) {
    std::printf("  %s: off %d cuts, depth %g; MILP_CUT_ROWTOL=%s %d cuts, depth %g; =1 %d cuts, depth %g\n", what,
                n_off, off, bit, n_bit, on_bit, n_all, on_all);
  }
}

}  // namespace

// GMI: min -x0 s.t. 3 x0 + 2 x1 + 2 x2 = rhs, x integer in [0, 5], rhs 3.9999997 or 3.9999991. No integer point
// meets the equation exactly; (0, 2, 0), (0, 1, 1) and (0, 0, 2) meet it within 3e-7 resp. 9e-7, inside the
// tolerance. The LP vertex has x0 = rhs / 3, and the GMI cut from it (x1 + x2 >= 2 + 3 (4 - rhs) / 2 in effect)
// cuts off all three points.
TEST(cuts_rowtol_gmi_keeps_tolerance_points) {
  for (const double rhs : {3.9999997, 3.9999991}) {
    ModelBuilder b;
    for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), j == 0 ? -1.0 : 0.0, 0, 5, VarType::Integer);
    const Index r = b.add_row("e", rhs, rhs);
    b.add_coef(r, 0, 3.0), b.add_coef(r, 1, 2.0), b.add_coef(r, 2, 2.0);
    const MipProblem p = make_problem(b.build());
    check_rowtol_keeps_points("gomory", p, only(true, false, false), "2", {{0, 2, 0}, {0, 1, 1}, {0, 0, 2}});
  }
}

// T-0157's search fuzz case 1110001 #9392 (tests/data/regression/t0157_zerohalf_case9392.mps): equations with data
// about 1e9 that the planted optimum meets only within 2.6e-7.
TEST(cuts_rowtol_t0157_case9392_keeps_planted_point) {
  const MipProblem p =
      make_problem(read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0157_zerohalf_case9392.mps"));
  const std::vector<std::vector<double>> planted = {{1, 0, 289253, 47619048, 34482762, 3}};
  check_rowtol_keeps_points("gomory 9392", p, only(true, false, false), "6", planted);
}

// c-MIR: max 5 x0 + 4 x1 + 4 x2 s.t. 5 x0 + 3 x1 + 3 x2 <= 4.9999995, x integer in [0, 3]. (1, 0, 0) exceeds the
// capacity by 5e-7 only; the c-MIR cut with delta 3 (x0 + x1 + x2 <= 1 with x0's coefficient 1 + 5e-7) cuts it
// off by about 3.7e-7 without the switch.
TEST(cuts_rowtol_mir_keeps_tolerance_points) {
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), j == 0 ? 5.0 : 4.0, 0, 3, VarType::Integer);
  const Index r = b.add_row("k", -kInf, 4.9999995);
  b.add_coef(r, 0, 5.0), b.add_coef(r, 1, 3.0), b.add_coef(r, 2, 3.0);
  b.model().sense = ObjSense::Maximize;
  const MipProblem p = make_problem(b.build());
  check_rowtol_keeps_points("mir", p, only(false, false, true), "8", {{1, 0, 0}});
}

// Knapsack cover: max 5 x0 + 5 x1 + 4 x2 s.t. 5 x0 + 5 x1 + 3 x2 <= 9.9999995, binaries; LP (1, 0.4, 1). The
// items 0 and 1 exceed the capacity by 5e-7 only: the cover x0 + x1 <= 1 cuts off (1, 1, 0), which meets the row
// within the tolerance.
TEST(cuts_rowtol_cover_keeps_tolerance_points) {
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), j == 2 ? 4.0 : 5.0, 0, 1, VarType::Binary);
  const Index r = b.add_row("k", -kInf, 9.9999995);
  for (int j = 0; j < 3; ++j) b.add_coef(r, j, j == 2 ? 3.0 : 5.0);
  b.model().sense = ObjSense::Maximize;
  const MipProblem p = make_problem(b.build());
  check_rowtol_keeps_points("cover", p, only(false, true, false), "16", {{1, 1, 0}});
}

// Cliques from rows: max x0 + x1 + x2 + 0.8 x3 s.t. 5 x0 + 5 x1 + 5 x2 + 3 x3 <= 9.9999995, binaries; LP
// (1, 0.4, 0, 1). Two of x0, x1, x2 exceed the capacity by 5e-7 only: with the old margin they conflict, and the
// clique x0 + x1 + x2 <= 1 cuts off their pairs, which meet the row within the tolerance.
TEST(cuts_rowtol_clique_keeps_tolerance_points) {
  ModelBuilder b;
  for (int j = 0; j < 4; ++j) b.add_col("x" + std::to_string(j), j == 3 ? 0.8 : 1.0, 0, 1, VarType::Binary);
  const Index r = b.add_row("k", -kInf, 9.9999995);
  for (int j = 0; j < 4; ++j) b.add_coef(r, j, j == 3 ? 3.0 : 5.0);
  b.model().sense = ObjSense::Maximize;
  const MipProblem p = make_problem(b.build());
  check_rowtol_keeps_points("clique", p, only(false, false, false, true), "32",
                            {{1, 1, 0, 0}, {1, 0, 1, 0}, {0, 1, 1, 0}});
}

TEST(cuts_clique_from_conflicts) {
  // max x0 + x1 + x2  s.t. x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1: LP 1.5, clique x0 + x1 + x2 <= 1.
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), 1.0, 0, 1, VarType::Binary);
  for (int r = 0; r < 3; ++r) {
    Index row = b.add_row("p", -kInf, 1.0);
    b.add_coef(row, r, 1.0);
    b.add_coef(row, (r + 1) % 3, 1.0);
  }
  b.model().sense = ObjSense::Maximize;
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, -1.5, 1e-9);
  CHECK_NEAR(st.bound_after, -1.0, 1e-6);
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

TEST(cuts_clique_extended_to_maximal) {
  // max x0 + x1 + x2 - 0.1 x3, all pairs conflict (x3 with each other one too): LP x0 = x1 = x2 = 1/2,
  // x3 = 0. The violated clique x0 + x1 + x2 <= 1 is extended by x3 (LP value 0) to a maximal one.
  ModelBuilder b;
  for (int j = 0; j < 4; ++j) b.add_col("x" + std::to_string(j), j < 3 ? 1.0 : -0.1, 0, 1, VarType::Binary);
  for (int u = 0; u < 4; ++u) {
    for (int v = u + 1; v < 4; ++v) {
      Index row = b.add_row("p", -kInf, 1.0);
      b.add_coef(row, u, 1.0);
      b.add_coef(row, v, 1.0);
    }
  }
  b.model().sense = ObjSense::Maximize;
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, -1.5, 1e-9);
  CHECK_NEAR(st.bound_after, -1.0, 1e-6);
  REQUIRE(!cuts.empty());
  size_t clique_len = 0;
  for (const Cut& c : cuts) {
    if (std::string(c.origin) == "clique") clique_len = std::max(clique_len, c.idx.size());
  }
  CHECK_EQ(clique_len, 4u);
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

TEST(cuts_gomory_textbook) {
  // max x2  s.t. 3x1 + 2x2 <= 6, -3x1 + 2x2 <= 0, x integer >= 0. LP (1, 1.5), IP value 1.
  ModelBuilder b;
  Index x1 = b.add_col("x1", 0.0, 0, kInf, VarType::Integer);
  Index x2 = b.add_col("x2", 1.0, 0, kInf, VarType::Integer);
  Index r0 = b.add_row("r0", -kInf, 6.0), r1 = b.add_row("r1", -kInf, 0.0);
  b.add_coef(r0, x1, 3.0), b.add_coef(r0, x2, 2.0), b.add_coef(r1, x1, -3.0), b.add_coef(r1, x2, 2.0);
  b.model().sense = ObjSense::Maximize;
  MipProblem p = make_problem(b.build());
  p.col_ub = {3.0, 4.0};  // bounded for the enumeration (not binding)
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(true, false, false), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, -1.5, 1e-9);
  CHECK(st.bound_after > -1.5 + 1e-3);
  CHECK(st.bound_after <= -1.0 + 1e-6);
  REQUIRE(!cuts.empty());
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-6);
}

TEST(cuts_mir_fixed_charge) {
  // min y + 0.01 x  s.t. x >= 4, x <= 10 y, y binary: MIR on the aggregation gives y >= 1.
  ModelBuilder b;
  Index x = b.add_col("x", 0.01, 0, 10);
  Index y = b.add_col("y", 1.0, 0, 1, VarType::Binary);
  Index r0 = b.add_row("dem", 4.0, kInf), r1 = b.add_row("vub", -kInf, 0.0);
  b.add_coef(r0, x, 1.0), b.add_coef(r1, x, 1.0), b.add_coef(r1, y, -10.0);
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, 0.44, 1e-9);
  CHECK_NEAR(st.bound_after, 1.04, 1e-6);
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

TEST(cuts_clean_relaxes_tiny_coefficients) {
  std::vector<double> lb{0.0, -2.0, 1.0}, ub{4.0, 3.0, 1.0};
  Cut c;
  c.idx = {0, 1, 2};
  c.val = {1.0, -1e-8, 5.0};  // x2 fixed at 1, tiny coefficient on x1
  c.rhs = 10.0;
  REQUIRE(clean_cut(c, lb, ub, 100));
  REQUIRE(c.idx.size() == 1u);
  CHECK_EQ(c.idx[0], 0);
  // x0 <= 10 - 5 - (-1e-8 * 3) (+ safety), scaled by 1/2 (power of two to max |a| in [0.5, 1)).
  CHECK(c.rhs * 2.0 >= 5.0 + 3e-8 - 1e-12);
  CHECK(c.rhs * 2.0 <= 5.0 + 1e-7);
  // Tiny coefficient on a variable without a finite bound in the needed direction: rejected.
  std::vector<double> lb2{0.0, -kInf}, ub2{4.0, 3.0};
  Cut d;
  d.idx = {0, 1};
  d.val = {1.0, 1e-8};
  d.rhs = 1.0;
  CHECK(!clean_cut(d, lb2, ub2, 100));
}

TEST(cuts_random_validity_pure_integer) {
  std::mt19937 rng(11);
  int ncuts = 0, ninvalid = 0;
  for (int t = 0; t < iters(500); ++t) {
    MipProblem p = make_problem(random_mip(rng, false));
    check_cuts_valid(p, only(true, false, false), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, true, false), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  pure integer: %d cuts checked, %d invalid (", ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(ncuts > 100);
  CHECK_EQ(ninvalid, 0);
}

TEST(cuts_random_validity_mixed) {
  std::mt19937 rng(23);
  int ncuts = 0, ninvalid = 0;
  for (int t = 0; t < iters(500); ++t) {
    MipProblem p = make_problem(random_mip(rng, true));
    check_cuts_valid(p, only(true, false, false), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, true, false), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(false, false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  mixed: %d cuts checked, %d invalid (", ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(ncuts > 100);
  CHECK_EQ(ninvalid, 0);
}

// Every probing implication and literal conflict holds at every feasible mixed-integer point.
TEST(cuts_probing_implications_valid) {
  std::mt19937 rng(37);
  long long pairs = 0, imps = 0;
  int bad = 0;
  for (int t = 0; t < iters(300); ++t) {
    MipProblem p = make_problem(random_mip(rng, t % 2 == 1));
    CutData d;
    d.build(p);
    d.probe(p, nullptr, 1000000);
    const std::vector<double> zero(p.num_cols(), 0.0);
    enumerate_ints(p, [&](const std::vector<double>& x) {
      if (solve_fixed(p, x, zero) == kInf) return;  // infeasible assignment
      for (Index l = 0; l + 1 < static_cast<Index>(d.conflict_start.size()); ++l) {
        for (Index k = d.conflict_start[l]; k < d.conflict_start[l + 1]; ++k) {
          const Index m = d.conflict_lit[k];
          auto val = [&](Index lit) { return (lit & 1) ? 1.0 - x[lit / 2] : x[lit / 2]; };
          if (val(l) + val(m) > 1.5) ++bad;
        }
      }
      for (const ProbeImplication& im : d.probe_imps) {
        const double b = im.v0 + (im.v1 - im.v0) * x[im.y];
        if (im.upper ? x[im.x] > b + 1e-6 : x[im.x] < b - 1e-6) ++bad;
      }
    });
    pairs += static_cast<long long>(d.conflict_lit.size()) / 2;
    imps += static_cast<long long>(d.probe_imps.size());
  }
  std::printf("  %lld literal conflicts, %lld implied bounds checked\n", pairs, imps);
  CHECK(pairs > 50);
  CHECK(imps > 10);
  CHECK_EQ(bad, 0);
}

namespace {

// A model for the cut probing: binaries in packing, covering and implication rows, general integers and continuous
// columns behind binaries (x <= u y), time chains, and rows that fix a binary when it is probed. Some upper bounds
// are infinite or beyond CutData::kMaxDerived.
Model random_probe_model(std::mt19937& rng) {
  ModelBuilder b;
  const int nb = 30 + static_cast<int>(rng() % 170), ni = 4 + static_cast<int>(rng() % 30), nc = 4 + static_cast<int>(rng() % 40);
  std::vector<Index> bin, other;
  std::vector<double> up;
  for (int j = 0; j < nb; ++j) bin.push_back(b.add_col("b" + std::to_string(j), 1.0, 0, 1, VarType::Binary));
  for (int j = 0; j < ni + nc; ++j) {
    const unsigned k = rng() % 8;
    up.push_back(k == 0 ? kInf : k == 1 ? 1e12 : 2.0 + static_cast<double>(rng() % 20));
    other.push_back(b.add_col("x" + std::to_string(j), 1.0, 0.0, up.back(), j < ni ? VarType::Integer : VarType::Continuous));
  }
  auto pick = [&](const std::vector<Index>& from, size_t count) {
    std::vector<Index> s;
    while (s.size() < std::min(count, from.size())) {
      const Index j = from[rng() % from.size()];
      if (std::find(s.begin(), s.end(), j) == s.end()) s.push_back(j);
    }
    return s;
  };
  const int nr = nb / 2 + static_cast<int>(rng() % static_cast<unsigned>(nb));
  for (int r = 0; r < nr; ++r) {
    const std::string name = "r" + std::to_string(r);
    const unsigned kind = rng() % 6;
    if (kind == 0) {  // at most one, or exactly one
      const Index i = b.add_row(name, rng() % 4 == 0 ? 1.0 : -kInf, 1.0);
      for (Index j : pick(bin, 2 + rng() % 9)) b.add_coef(i, j, 1.0);
    } else if (kind == 1) {  // y <= sum
      const Index i = b.add_row(name, 0.0, kInf);
      const std::vector<Index> s = pick(bin, 2 + rng() % 3);
      for (size_t k = 0; k < s.size(); ++k) b.add_coef(i, s[k], k == 0 ? -1.0 : 1.0);
    } else if (kind == 2) {  // columns behind a binary
      const size_t at = rng() % other.size();
      const Index i = b.add_row(name, -kInf, 0.0);
      b.add_coef(i, bin[rng() % bin.size()], -(is_finite(up[at]) ? up[at] : 50.0));
      b.add_coef(i, other[at], 1.0);
      if (rng() % 2) b.add_coef(i, other[(at + 1) % other.size()], 1.0);
    } else if (kind == 3) {  // time chain: x_a + d <= x_b + M (1 - y)
      const std::vector<Index> s = pick(other, 2);
      const double M = 5.0 + static_cast<double>(rng() % 20);
      const Index i = b.add_row(name, -kInf, M - 1.0 - 0.25 * static_cast<double>(rng() % 9));
      b.add_coef(i, s[0], 1.0), b.add_coef(i, s[1], -1.0), b.add_coef(i, bin[rng() % bin.size()], M);
    } else if (kind == 4) {  // demand over columns and binaries
      const Index i = b.add_row(name, 1.0 + static_cast<double>(rng() % 6), kInf);
      for (Index j : pick(other, 1 + rng() % 3)) b.add_coef(i, j, 1.0);
      for (Index j : pick(bin, 1 + rng() % 3)) b.add_coef(i, j, 0.5 + static_cast<double>(rng() % 5));
    } else {  // knapsack; now and then an item that does not fit
      const Index i = b.add_row(name, -kInf, 9.0);
      for (Index j : pick(bin, 3 + rng() % 6)) b.add_coef(i, j, 1.0 + static_cast<double>(rng() % (rng() % 8 == 0 ? 12 : 7)));
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

// All that the probing leaves, order and bits included.
bool same_cut_data(const CutData& a, const CutData& b) {
  auto same_vbs = [](const std::vector<std::vector<VarBound>>& u, const std::vector<std::vector<VarBound>>& v) {
    return std::equal(u.begin(), u.end(), v.begin(), v.end(), [](const auto& s, const auto& t) {
      return std::equal(s.begin(), s.end(), t.begin(), t.end(), [](const VarBound& p, const VarBound& q) {
        return p.y == q.y && p.coef == q.coef && p.constant == q.constant;
      });
    });
  };
  return a.probed == b.probed && a.conflict_start == b.conflict_start && a.conflict_lit == b.conflict_lit &&
         a.num_implied_vbs == b.num_implied_vbs && a.num_huge_derived == b.num_huge_derived && same_vbs(a.vlb, b.vlb) &&
         same_vbs(a.vub, b.vub) &&
         std::equal(a.probe_imps.begin(), a.probe_imps.end(), b.probe_imps.begin(), b.probe_imps.end(),
                    [](const ProbeImplication& p, const ProbeImplication& q) {
                      return p.x == q.x && p.y == q.y && p.v0 == q.v0 && p.v1 == q.v1 && p.upper == q.upper;
                    });
}

}  // namespace

// The probing on several threads (MILP_CUT_PROBE_PAR) leaves the same data as on one, bit for bit, whatever number of
// threads is free from batch to batch: without a limit, with the work used up in the middle of a batch, and with a
// stop at one of the looks at the clock.
TEST(cuts_probing_on_threads_same_data) {
  std::mt19937 rng(1193);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int bad = 0, in_batch = 0, stopped = 0;
  size_t imps = 0, pairs = 0, vbs = 0, huge = 0, on_threads = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(120, 2)); ++t) {
    const MipProblem p = make_problem(random_probe_model(rng));
    std::vector<double> x(static_cast<size_t>(p.num_cols()));
    for (double& v : x) v = rng() % 2 ? U(rng) : 0.0;
    CutData built;
    built.build(p);
    CutData all = built;
    const ProbeRun whole = all.probe(p, x.data(), 1LL << 40);
    imps += all.probe_imps.size(), pairs += all.conflict_lit.size() / 2, huge += all.num_huge_derived;
    vbs += all.num_implied_vbs;
    for (int k = 0; k < 6; ++k) {
      const bool half = k == 1 || k == 2 || k == 4, clock = k >= 3 && k < 5;
      const long long limit = half ? 1 + static_cast<long long>(U(rng) * static_cast<double>(whole.work)) : 1LL << 40;
      const int stop_at = 1 + static_cast<int>(rng() % 3);
      const int most = 2 + k % 3;
      int looks = 0;
      auto stop = [&] { return clock && ++looks == stop_at; };
      CutData one = built, many = built;
      many.probe_serial_work = 0, many.probe_par_work = 0;
      const ProbeRun a = one.probe(p, k == 5 ? nullptr : x.data(), limit, stop);
      const int looks_one = std::exchange(looks, 0);
      const ProbeRun b = many.probe(p, k == 5 ? nullptr : x.data(), limit, stop,
                                    [&] { return k % 2 ? most : 1 + static_cast<int>(rng() % static_cast<unsigned>(most)); });
      bad += !same_cut_data(one, many) || a.probes != b.probes || a.work != b.work || looks != looks_one;
      on_threads += b.on_threads;
      in_batch += half && !(clock && looks == stop_at) && b.beyond > 0;
      stopped += clock && looks == stop_at;
      CHECK(a.on_threads == 0 && b.threads <= most && b.beyond <= b.on_threads);
    }
    // Without the probing's data (MILP_FLAT_ROOT, T-1383): what build(p) alone gives, and not probed again.
    all.drop_probing(p);
    CHECK(all.probed);
    all.probed = false;
    CHECK(same_cut_data(all, built));
  }
  std::printf("  %zu implied bounds, %zu conflicts, %zu variable bounds, %zu too large; %zu probes on threads, the work"
              " used up inside a batch %d times, the clock %d times\n", imps, pairs, vbs, huge, on_threads, in_batch, stopped);
  CHECK_EQ(bad, 0);
  CHECK(imps > 0 && pairs > 0 && vbs > 0 && huge > 0 && on_threads > 0);
  CHECK(in_batch > 0 && stopped > 0);
}

// The same at the cap on the conflicts (4 million), with the work limits that start the threads as in a solve.
TEST(cuts_probing_on_threads_same_data_at_the_conflict_cap) {
  ModelBuilder b;
  const Index row = b.add_row("one", -kInf, 1.0);
  for (int j = 0; j < 2100; ++j) b.add_coef(row, b.add_col("b" + std::to_string(j), -1.0, 0, 1, VarType::Binary), 1.0);
  const MipProblem p = make_problem(b.build());
  CutData one, many;
  one.build(p), many.build(p);
  const ProbeRun r1 = one.probe(p, nullptr, 1LL << 40), r4 = many.probe(p, nullptr, 1LL << 40, {}, [] { return 4; });
  CHECK(same_cut_data(one, many));
  CHECK(r1.probes == r4.probes && r1.work == r4.work);
  CHECK(r1.probes < 2100);  // the cap came first
  CHECK(r4.threads == 4 && r4.on_threads > 0);
}

// MILP_CUT_PROBE_PAR=2 (CutLoopOptions::probe_gap_stop): no probing where the incumbent closes the gap already.
TEST(cuts_probing_not_at_a_closed_gap) {
  std::mt19937 rng(1193);
  int with_probing = 0;
  for (int t = 0; t < 40; ++t) {
    const MipProblem p = make_problem(random_probe_model(rng));
    bool probed[4];
    for (int k = 0; k < 4; ++k) {
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      CutLoopOptions o;
      o.max_rounds = 0, o.max_rounds_cheap = 0;
      o.probe_gap_stop = (k & 1) != 0;
      o.gap_closed = [k](double) { return (k & 2) != 0; };
      CutData d;
      d.build(p);
      cut_loop(p, lp, o, Logger(0), Timer(), kInf, nullptr, &d);
      probed[k] = d.probed;
    }
    with_probing += probed[0];  // (none where the LP is infeasible or its point is integral)
    CHECK(probed[1] == probed[0] && probed[2] == probed[0] && !probed[3]);
  }
  CHECK(with_probing > 0);
}

namespace {

// Small random unit commitment (unitcal like): commitment binaries y_gt, power split into segments
// p_gtk with sum_k p_gtk <= P_g y_gt (several continuous columns on one binary), a minimum output
// row, a reserve column r_gt in r + sum_k p <= P_g y (VUB of r only through a longer row), startup
// s_gt >= y_t - y_{t-1}, ramping rows on the segment sums and per-period demand / reserve rows.
Model random_unit_commitment(std::mt19937& rng) {
  ModelBuilder b;
  const int G = 2, T = 2 + rng() % 2;
  std::vector<std::vector<Index>> y(G), r(G);
  std::vector<std::vector<std::vector<Index>>> pw(G);
  double total_cap = 0.0;
  for (int g = 0; g < G; ++g) {
    const double P = 5.0 + rng() % 10, Pmin = 1.0 + rng() % 3, ramp = 2.0 + rng() % 6;
    const int K = 2 + rng() % 2;
    total_cap += P;
    pw[g].resize(T);
    for (int t = 0; t < T; ++t) {
      const std::string gt = std::to_string(g) + "_" + std::to_string(t);
      y[g].push_back(b.add_col("y" + gt, 2.0 + rng() % 10, 0, 1, VarType::Binary));
      r[g].push_back(b.add_col("r" + gt, 0.1 * (rng() % 3), 0.0, rng() % 2 ? kInf : 0.5 * P));
      const Index cap = b.add_row("cap" + gt, -kInf, 0.0), mn = b.add_row("min" + gt, 0.0, kInf);
      const Index res = b.add_row("res" + gt, -kInf, 0.0);
      b.add_coef(cap, y[g][t], -P), b.add_coef(mn, y[g][t], -Pmin), b.add_coef(res, y[g][t], -P);
      b.add_coef(res, r[g][t], 1.0);
      for (int k = 0; k < K; ++k) {
        const double seg = std::round(P / K + (rng() % 3)) ;
        const Index pk = b.add_col("p" + gt + "_" + std::to_string(k), 1.0 + rng() % 4 + 0.5 * k, 0.0, seg);
        pw[g][t].push_back(pk);
        b.add_coef(cap, pk, 1.0), b.add_coef(mn, pk, 1.0), b.add_coef(res, pk, 1.0);
      }
      if (t > 0) {
        const Index s = b.add_col("s" + gt, 1.0 + rng() % 5, 0.0, 1.0);
        const Index su = b.add_row("su" + gt, -kInf, 0.0);  // y_t - y_{t-1} - s <= 0
        b.add_coef(su, y[g][t], 1.0), b.add_coef(su, y[g][t - 1], -1.0), b.add_coef(su, s, -1.0);
        const Index rp = b.add_row("ramp" + gt, -ramp, ramp);
        for (Index pk : pw[g][t]) b.add_coef(rp, pk, 1.0);
        for (Index pk : pw[g][t - 1]) b.add_coef(rp, pk, -1.0);
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    const double dem = std::round((0.2 + 0.6 * (rng() % 100) / 100.0) * total_cap) + 0.5 * (rng() % 2);
    const Index d = b.add_row("dem" + std::to_string(t), dem, kInf);
    const Index rr = b.add_row("rreq" + std::to_string(t), 1.0 + rng() % 4, kInf);
    for (int g = 0; g < G; ++g) {
      for (Index pk : pw[g][t]) b.add_coef(d, pk, 1.0);
      b.add_coef(rr, r[g][t], 1.0);
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

}  // namespace

// Variable bounds in the cut data store (two-variable rows, implied by longer rows, probing) must
// hold at every feasible point, and the c-MIR / implied bound / flow cover cuts using them must be
// valid (enumeration over the binaries).
TEST(cuts_implied_variable_bounds_valid) {
  std::mt19937 rng(4242);
  long long vbs = 0;
  int bad = 0, ncuts = 0, ninvalid = 0, models = 0;
  for (int t = 0; t < iters(200); ++t) {
    MipProblem p = make_problem(t % 2 == 0 ? random_unit_commitment(rng) : random_mip(rng, true));
    CutData d;
    d.build(p);
    d.probe(p, nullptr, 1000000);
    const Index n = p.num_cols();
    for (Index j = 0; j < n; ++j) {
      for (int side = 0; side < 2; ++side) {
        for (const VarBound& vb : side ? d.vlb[j] : d.vub[j]) {
          Cut c;  // x - coef y <= constant (VUB) or -x + coef y <= -constant (VLB)
          const double s = side ? -1.0 : 1.0;
          c.idx = {j, vb.y};
          c.val = {s, -s * vb.coef};
          c.rhs = s * vb.constant;
          ++vbs;
          const double viol = cut_max_violation(p, c);
          if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
            ++bad;
            std::fprintf(stderr, "  invalid %s x%d %s %g + %g y%d (violation %g)\n", side ? "VLB" : "VUB", j,
                         side ? ">=" : "<=", vb.constant, vb.coef, vb.y, viol);
          }
        }
      }
    }
    if (enumerate_optimum(p) == kInf) continue;
    ++models;
    CutLoopOptions o = only(false, false, true);
    o.implied_bound = true;
    check_cuts_valid(p, o, &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  %lld variable bounds checked (%d invalid); %d models, %d cuts checked, %d invalid (", vbs, bad, models,
              ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(vbs > 500);
  CHECK(ncuts > 100);
  CHECK_EQ(bad, 0);
  CHECK_EQ(ninvalid, 0);
}

namespace {

CutLoopOptions only_zerohalf() {
  CutLoopOptions o = only(false, false, false, false);
  o.implied_bound = false;
  o.zerohalf = true;
  return o;
}

// Small pure/mixed integer problems with integral coefficients (the zero-half case):
// odd-cycle like pair rows, equations with small coefficients, ranged rows, general
// integers with shifted bounds and a few continuous columns.
Model random_zerohalf_mip(std::mt19937& rng) {
  ModelBuilder b;
  const int ni = 3 + rng() % 4, nc = rng() % 3 == 0 ? 1 + rng() % 2 : 0;
  std::vector<Index> cols;
  std::vector<double> x0;
  for (int j = 0; j < ni; ++j) {
    const bool bin = rng() % 2;
    const double lo = bin ? 0.0 : -1.0 + static_cast<int>(rng() % 3), up = bin ? 1.0 : lo + 1 + rng() % 3;
    cols.push_back(b.add_col("i" + std::to_string(j), static_cast<int>(rng() % 11) - 5.0, lo, up,
                             bin ? VarType::Binary : VarType::Integer));
    x0.push_back(lo + static_cast<int>(rng() % static_cast<unsigned>(up - lo + 1)));
  }
  for (int j = 0; j < nc; ++j) {
    cols.push_back(b.add_col("c" + std::to_string(j), static_cast<int>(rng() % 5) - 2.0, 0.0, 1.0 + rng() % 3));
    x0.push_back(0.5);
  }
  const int nr = 2 + rng() % 5;
  for (int r = 0; r < nr; ++r) {
    std::vector<std::pair<Index, double>> terms;
    for (Index j = 0; j < static_cast<Index>(cols.size()); ++j) {
      if (rng() % 2) continue;
      double a = static_cast<int>(rng() % 7) - 3.0;
      if (a == 0.0) a = 1.0;
      if (j >= ni && rng() % 2) a *= 0.5;  // non-integral continuous coefficients are allowed
      terms.emplace_back(j, a);
    }
    if (terms.empty()) continue;
    double act = 0.0;
    for (auto& t : terms) act += t.second * x0[t.first];
    act = std::floor(act);
    const int kind = rng() % 4;
    const double slack = rng() % 3;
    double lo = -kInf, up = act + slack + (rng() % 2);
    if (kind == 1) lo = act - slack, up = kInf;
    if (kind == 2) lo = act - slack - 1;
    if (kind == 3 && nc == 0) lo = up = act;
    // Some rows scaled by 1/2 or 1/3 (integral only after scaling).
    const double sc = rng() % 4 == 0 ? 0.5 : rng() % 6 == 0 ? 1.0 / 3.0 : 1.0;
    const Index row = b.add_row("r" + std::to_string(r), is_finite(lo) ? lo * sc : lo, is_finite(up) ? up * sc : up);
    for (auto& t : terms) b.add_coef(row, t.first, t.second * sc);
  }
  b.model().sense = rng() % 2 ? ObjSense::Minimize : ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(cuts_zerohalf_odd_cycle) {
  // max x0 + x1 + x2  s.t. x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1: LP 1.5; the sum of the three
  // rows halved gives x0 + x1 + x2 <= 1.
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), 1.0, 0, 1, VarType::Binary);
  for (int r = 0; r < 3; ++r) {
    Index row = b.add_row("p", -kInf, 1.0);
    b.add_coef(row, r, 1.0);
    b.add_coef(row, (r + 1) % 3, 1.0);
  }
  b.model().sense = ObjSense::Maximize;
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only_zerohalf(), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, -1.5, 1e-9);
  CHECK_NEAR(st.bound_after, -1.0, 1e-6);
  REQUIRE(!cuts.empty());
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

TEST(cuts_zerohalf_random_validity) {
  std::mt19937 rng(77);
  int ncuts = 0, ninvalid = 0;
  for (int t = 0; t < iters(1500); ++t) {
    MipProblem p = make_problem(random_zerohalf_mip(rng));
    check_cuts_valid(p, only_zerohalf(), &ncuts, &ninvalid);
    if (t % 3 == 0) {
      MipProblem q = make_problem(random_mip(rng, t % 2 == 0));
      check_cuts_valid(q, only_zerohalf(), &ncuts, &ninvalid);
    }
  }
  std::printf("  zerohalf: %d cuts checked, %d invalid\n", ncuts, ninvalid);
  g_origin_count.clear();
  CHECK(ncuts > 50);
  CHECK_EQ(ninvalid, 0);
}

TEST(cuts_zerohalf_near_integral_coefficient) {
  // min -x1 - x2 - x6  s.t.  2 x1 + 2 x2 + 2 x6 + 99999.99995 x3 - 1e5 x4 = 3, x1, x2, x6 in [0, 3], x3, x4 in
  // [0, 60000], all integer. The equation's coefficient 99999.99995 is 5e-5 off an integer: a relative integrality
  // test took it as 1e5, and halving gave x1 + x2 + x6 + 5e4 x3 - 5e4 x4 <= 1, which cuts off both feasible points
  // x3 = x4 = 20000, x1 + x2 + x6 = 2 and x3 = x4 = 60000, x1 + x2 + x6 = 3 (T-0106's zerohalf2; T-0101). Likewise
  // 1.9999999985 x3 - 2 x4 with x3, x4 up to 2e9: the fraction 1.5e-9 is 3 units of the row there. Since v0.5.0;
  // no model was seen to give a wrong answer from it. A coefficient now counts as integral only if its fraction times
  // its column's range is at most 1e-9 (or a few ulp). With the coefficient exactly integral (f = 0) the row is
  // all even with an odd side, the model has no integer point, and zero-half still finds its cut for 2 x3 - 2 x4
  // (for 1e5 x3 - 1e5 x4 the cut's efficacy is too small to keep: 0.5 against a norm of 7e4).
  for (const double big : {1e5, 2.0}) {
    auto separate = [&](double f) {
      ModelBuilder b;
      const Index row = b.add_row("e", 3.0, 3.0);
      for (int j = 0; j < 3; ++j) b.add_coef(row, b.add_col("x" + std::to_string(j), -1.0, 0, 3, VarType::Integer), 2.0);
      const double ub = big == 2.0 ? 2e9 : 60000;
      b.add_coef(row, b.add_col("x3", 0.0, 0, ub, VarType::Integer), big - f);
      b.add_coef(row, b.add_col("x4", 0.0, 0, ub, VarType::Integer), -big);
      MipProblem p = make_problem(b.build());
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> found;
      cut_loop(p, lp, only_zerohalf(), log, timer, kInf, &found);
      return found;
    };
    const std::vector<Cut> exact = separate(0.0);
    std::printf("  zerohalf integral coefficient %g: %zu cuts\n", big, exact.size());
    if (big == 2.0) CHECK(!exact.empty());
    const std::vector<Cut> cuts = separate(big == 2.0 ? 1.5e-9 : 5e-5);
    const std::vector<std::vector<double>> points =
        big == 2.0 ? std::vector<std::vector<double>>{{3, 0, 0, 2e9, 2e9}, {1, 1, 1, 2e9, 2e9},
                                                      {2, 0, 0, 666666667, 666666667}, {3, 3, 3, 666666667, 666666674}}
                   : std::vector<std::vector<double>>{{2, 0, 0, 20000, 20000}, {1, 1, 0, 20000, 20000},
                                                      {3, 0, 0, 60000, 60000}, {1, 1, 1, 60000, 60000}};
    std::printf("  zerohalf near-integral coefficient %g: %zu cuts\n", big, cuts.size());
    for (const std::vector<double>& x : points) {
      for (const Cut& c : cuts) {
        double lhs = 0.0;
        for (size_t k = 0; k < c.idx.size(); ++k) lhs += c.val[k] * x[c.idx[k]];
        if (lhs > c.rhs + 1e-6) {
          std::printf("   cut:");
          for (size_t k = 0; k < c.idx.size(); ++k) std::printf(" %+g x%d", c.val[k], c.idx[k]);
          std::printf(" <= %g cuts off a feasible point (%g)\n", c.rhs, lhs);
        }
        CHECK(lhs <= c.rhs + 1e-6 * std::max(1.0, std::abs(c.rhs)));
      }
    }
  }
}

TEST(cuts_random_validity_fixed_charge_network) {
  std::mt19937 rng(57);
  int ncuts = 0, ninvalid = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(400, 4)); ++t) {
    MipProblem p = make_problem(random_fcnf(rng));
    check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  fixed-charge network: %d cuts checked, %d invalid (", ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(ncuts > milp_test::sanitized_count(300, 4));
  CHECK_EQ(ninvalid, 0);
}

TEST(cuts_random_validity_multicommodity_network) {
  // c-MIR paths from purely continuous balance rows through module capacity rows.
  std::mt19937 rng(91);
  int ncuts = 0, ninvalid = 0, feasible = 0;
  for (int t = 0; t < iters(150); ++t) {
    Model m = random_mcnd(rng);
    MipProblem p = make_problem(m);
    if (enumerate_optimum(p) == kInf) continue;
    ++feasible;
    check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  multi-commodity network: %d feasible, %d cuts checked, %d invalid (", feasible, ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(ncuts > 100);
  CHECK_EQ(ninvalid, 0);
}

namespace {

// Line planning in small: a line runs at one of a few frequencies (a set-packing row over its binaries, at times an
// equation), an edge needs a capacity from the lines over it (a covering row with integer coefficients; neighbouring
// edges share most lines). Some models have a general integer or a continuous column in the edges' rows, and rows
// with both sides finite.
Model random_line_plan(std::mt19937& rng) {
  ModelBuilder b;
  const int nl = 3 + rng() % 2, nf = 2 + rng() % 2, ne = 3 + rng() % 4;
  std::vector<std::vector<Index>> x(nl);
  for (int l = 0; l < nl; ++l) {
    const double base = 20.0 + static_cast<int>(rng() % 30);
    const Index row = b.add_row("line" + std::to_string(l), rng() % 6 == 0 ? 1.0 : -kInf, 1.0);
    for (int f = 0; f < nf; ++f) {
      x[l].push_back(b.add_col("x" + std::to_string(l) + "_" + std::to_string(f), base * (0.5 + f) + static_cast<int>(rng() % 9),
                               0.0, 1.0, VarType::Binary));
      b.add_coef(row, x[l][f], 1.0);
    }
  }
  Index extra = -1;
  const unsigned kind = rng() % 4;
  if (kind == 0) extra = b.add_col("y", 35.0, 0.0, 2.0, VarType::Integer);
  if (kind == 1) extra = b.add_col("s", 9.0, 0.0, 10.0);
  for (int e = 0; e < ne; ++e) {
    std::vector<Index> idx;
    std::vector<double> val;
    double most = 0.0;
    for (int l = 0; l < nl; ++l) {
      if (rng() % 5 == 0) continue;
      const double cap = 3.0 + static_cast<int>(rng() % 9);
      for (int f = 0; f < nf; ++f) idx.push_back(x[l][f]), val.push_back(cap * (f + 1));
      most += cap * nf;
    }
    if (idx.empty()) continue;
    if (extra >= 0 && rng() % 2) idx.push_back(extra), val.push_back(kind == 0 ? 4.0 : 1.0);
    const double need = std::floor(most * (0.3 + 0.05 * static_cast<int>(rng() % 8)));
    const Index row = b.add_row("edge" + std::to_string(e), need, rng() % 5 == 0 ? need + 6.0 : kInf);
    for (size_t k = 0; k < idx.size(); ++k) b.add_coef(row, idx[k], val[k]);
  }
  return b.build();
}

}  // namespace

// MILP_MIR_LONG (T-0714): the pairs of tight covering rows chosen on the LP support. Every cut of the c-MIR loop holds
// at every feasible point (with the separator's threads path in every third model), and over the models the loop's
// bound with the step is above the one without, never above the optimum.
TEST(cuts_mir_long_pairs_valid) {
  milp_test::ScopedEnv env("MILP_MIR_LONG", nullptr);
  env.set("MILP_MIR_LONG_LEN", "3");  // the models' rows are short: without these the step leaves them alone
  env.set("MILP_MIR_LONG_ROW", "4");
  std::mt19937 rng(714);
  int ncuts = 0, ninvalid = 0, feasible = 0, higher = 0, lower = 0, above = 0;
  double sum[2] = {0.0, 0.0};
  for (int t = 0; t < iters(200); ++t) {
    const MipProblem p = make_problem(random_line_plan(rng));
    const double opt = enumerate_optimum(p);
    if (opt == kInf) continue;
    ++feasible;
    env.set("MILP_MIR_PAR", t % 3 == 2 ? "1" : nullptr);
    double bound[2];
    for (int on = 0; on < 2; ++on) {
      env.set("MILP_MIR_LONG", on ? nullptr : "0");  // on: the default
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      bound[on] = cut_loop(p, lp, only(false, false, true), log, timer, kInf).bound_after + p.offset;
      above += bound[on] > opt + 1e-6 * std::max(1.0, std::abs(opt));
      sum[on] += bound[on];
    }
    higher += bound[1] > bound[0] + 1e-6, lower += bound[1] < bound[0] - 1e-6;
    if (t % 4 == 0) check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);  // with the step; an enumeration a cut
  }
  std::printf("  line plans: %d feasible, %d cuts checked, %d invalid; the bounds sum to %.2f without the step, %.2f with"
              " it (%d higher, %d lower)\n", feasible, ncuts, ninvalid, sum[0], sum[1], higher, lower);
  g_origin_count.clear();
  CHECK(ncuts > milp_test::sanitized_count(300, 4));
  CHECK_EQ(ninvalid, 0);
  CHECK_EQ(above, 0);
  CHECK(higher > lower);
  CHECK(sum[1] > sum[0]);
}

// MILP_DEBUG_MIR_TERMS=1: every c-MIR transformation (paths, also in chunks on threads, tableau rows, network
// cut-sets) is compared with the column-by-column version from before the per-call terms (transform_ref), and the
// run aborts on the first difference: the kept terms must give the same transformation to the bit.
TEST(cuts_mir_terms_match_reference) {
  milp_test::ScopedEnv env("MILP_DEBUG_MIR_TERMS", "1");
  env.set("MILP_ROOT_TMIR", "1");
  std::mt19937 rng(131);
  int ncuts = 0, ninvalid = 0;
  for (int t = 0; t < iters(90); ++t) {
    milp_test::ScopedEnv par("MILP_MIR_PAR", t % 3 == 2 ? "1" : nullptr);
    MipProblem p = make_problem(t % 3 == 0 ? random_fcnf(rng) : t % 3 == 1 ? random_mcnd(rng) : random_mip(rng, true));
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  std::printf("  c-MIR terms against the reference transformation: %d cuts checked, %d invalid\n", ncuts, ninvalid);
  g_origin_count.clear();
  CHECK(ncuts > 300);
  CHECK_EQ(ninvalid, 0);
}

// T-0285: best_cut skips the c-MIR candidates whose violation a bound shows negative, with the same cuts and work
// count. MILP_MIR_SKIP_CHECK=1 runs every best_cut (paths, also in chunks on threads, tableau rows, network cut-sets)
// also as before and evaluates every skipped candidate: the run aborts on a skipped candidate with efficacy > 0 or
// on any difference. Then the cut loops with the skip (default) and without (MILP_MIR_SKIP=0) give the same cuts and
// bound to the bit.
TEST(cuts_mir_skip_matches_reference) {
  const long long skipped0 = mir_skip_checked();
  {
    milp_test::ScopedEnv env("MILP_MIR_SKIP_CHECK", "1");
    env.set("MILP_ROOT_TMIR", "1");
    std::mt19937 rng(137);
    int ncuts = 0, ninvalid = 0;
    for (int t = 0; t < iters(90); ++t) {
      milp_test::ScopedEnv par("MILP_MIR_PAR", t % 3 == 2 ? "1" : nullptr);
      MipProblem p = make_problem(t % 3 == 0 ? random_fcnf(rng) : t % 3 == 1 ? random_mcnd(rng) : random_mip(rng, true));
      check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
    }
    std::printf("  c-MIR skip against the reference: %d cuts checked, %d invalid, %lld skipped candidates verified\n",
                ncuts, ninvalid, mir_skip_checked() - skipped0);
    g_origin_count.clear();
    CHECK(ncuts > 300);
    CHECK_EQ(ninvalid, 0);
  }
  milp_test::ScopedEnv env("MILP_ROOT_TMIR", "1");
  env.set("MILP_FLOWCOVER", "1");
  env.set("MILP_MIR_INTAGG", "1");
  env.set("MILP_MIR_INTAGG_GENERAL", "0");
  std::mt19937 rng(139);
  int loops = 0, ncuts = 0, ndiff = 0;
  for (int t = 0; t < iters(30); ++t) {
    const MipProblem p = make_problem(t % 3 == 0 ? random_fcnf(rng, true) : t % 3 == 1 ? random_mcnd(rng) : random_mip(rng, true, true));
    std::vector<Cut> ref;
    double ref_bound = 0.0;
    // Without the skip, with it, with it and the check.
    for (int arm = 0; arm < 3; ++arm) {
      milp_test::ScopedEnv s("MILP_MIR_SKIP", arm == 0 ? "0" : nullptr);
      s.set("MILP_MIR_SKIP_CHECK", arm == 2 ? "1" : nullptr);
      s.set("MILP_MIR_PAR", t % 2 ? "1" : nullptr);
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      const CutLoopStats st = cut_loop(p, lp, only(true, true, true, true), log, timer, kInf, &cuts);
      ++loops;
      if (arm == 0) {
        ref = std::move(cuts), ref_bound = st.bound_after, ncuts += static_cast<int>(ref.size());
        continue;
      }
      bool same = cuts.size() == ref.size() && std::memcmp(&st.bound_after, &ref_bound, sizeof(double)) == 0;
      for (size_t k = 0; same && k < cuts.size(); ++k) {
        const Cut &a = cuts[k], &b = ref[k];
        same = a.idx == b.idx && a.val.size() == b.val.size() &&
               std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) == 0 &&
               std::memcmp(&a.rhs, &b.rhs, sizeof(double)) == 0 && std::strcmp(a.origin, b.origin) == 0;
      }
      if (!same) {
        ++ndiff;
        std::fprintf(stderr, "  model %d, arm %d: %zu cuts, bound %.17g; MILP_MIR_SKIP=0 %zu cuts, bound %.17g\n", t, arm,
                     cuts.size(), st.bound_after, ref.size(), ref_bound);
      }
    }
  }
  std::printf("  c-MIR skip on and off: %d cut loops, %d cuts without the skip, %d differ, %lld skipped candidates "
              "verified in all\n",
              loops, ncuts, ndiff, mir_skip_checked() - skipped0);
  CHECK(ncuts > 1000);
  CHECK_EQ(ndiff, 0);
  CHECK(mir_skip_checked() - skipped0 > 1000);
}

// T-0297: try_knapsack returns early when the aggregation has fewer than two binaries that could enter the knapsack.
// MILP_MIR_KNAP_EXIT_CHECK=1 walks those aggregations anyway and aborts if one reaches two knapsack items; then the
// cut loops with the exit (default) and without (MILP_MIR_KNAP_EXIT=0) give the same cuts and bound to the bit.
TEST(cuts_mir_knap_exit_matches_walk) {
  long long exits0 = 0, two0 = 0, exits = 0, two = 0;
  mir_knap_exit_checked(&exits0, &two0);
  milp_test::ScopedEnv env("MILP_ROOT_TMIR", "1");
  env.set("MILP_FLOWCOVER", "1");
  env.set("MILP_MIR_INTAGG", "1");
  std::mt19937 rng(149);
  int loops = 0, ncuts = 0, ndiff = 0;
  for (int t = 0; t < iters(45); ++t) {
    const MipProblem p = make_problem(t % 3 == 0 ? random_fcnf(rng, true) : t % 3 == 1 ? random_mcnd(rng) : random_mip(rng, true, true));
    std::vector<Cut> ref;
    double ref_bound = 0.0;
    // Without the exit, with it, the check.
    for (int arm = 0; arm < 3; ++arm) {
      milp_test::ScopedEnv s("MILP_MIR_KNAP_EXIT", arm == 0 ? "0" : nullptr);
      s.set("MILP_MIR_KNAP_EXIT_CHECK", arm == 2 ? "1" : nullptr);
      s.set("MILP_MIR_PAR", t % 2 ? "1" : nullptr);
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      const CutLoopStats st = cut_loop(p, lp, only(true, true, true, true), log, timer, kInf, &cuts);
      ++loops;
      if (arm == 0) {
        ref = std::move(cuts), ref_bound = st.bound_after, ncuts += static_cast<int>(ref.size());
        continue;
      }
      bool same = cuts.size() == ref.size() && std::memcmp(&st.bound_after, &ref_bound, sizeof(double)) == 0;
      for (size_t k = 0; same && k < cuts.size(); ++k) {
        const Cut &a = cuts[k], &b = ref[k];
        same = a.idx == b.idx && a.val.size() == b.val.size() &&
               std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) == 0 &&
               std::memcmp(&a.rhs, &b.rhs, sizeof(double)) == 0 && std::strcmp(a.origin, b.origin) == 0;
      }
      if (!same) {
        ++ndiff;
        std::fprintf(stderr, "  model %d, arm %d: %zu cuts, bound %.17g; MILP_MIR_KNAP_EXIT=0 %zu cuts, bound %.17g\n", t,
                     arm, cuts.size(), st.bound_after, ref.size(), ref_bound);
      }
    }
  }
  mir_knap_exit_checked(&exits, &two);
  std::printf("  knapsack exit on and off: %d cut loops, %d cuts without the exit, %d differ; %lld exits verified, %lld "
              "walks with two or more items\n",
              loops, ncuts, ndiff, exits - exits0, two - two0);
  CHECK(ncuts > 500);
  CHECK_EQ(ndiff, 0);
  CHECK(exits - exits0 > 100);
  CHECK(two - two0 > 100);
}

// A cut loop with threads > 1 runs a round's separators as tasks on the threads and c-MIR's start rows (after
// the integer-elimination window) on all of them: the cuts added, their order and the bound must be those of
// one thread, to the bit. MILP_DEBUG_SEPA_PAR=1 also separates every round of the threaded loops a second time
// on one thread and aborts on the first differing cut.
TEST(cuts_parallel_separation_same_cuts) {
  milp_test::ScopedEnv env("MILP_DEBUG_SEPA_PAR", "1");
  env.set("MILP_ROOT_TMIR", "1");
  env.set("MILP_FLOWCOVER", "1");
  env.set("MILP_MIR_INTAGG", "1");
  env.set("MILP_MIR_INTAGG_GENERAL", "0");
  std::mt19937 rng(211);
  int loops = 0, ncuts = 0, ndiff = 0;
  for (int t = 0; t < iters(45); ++t) {
    const int kind = t % 4;
    const MipProblem p = make_problem(kind == 0   ? random_fcnf(rng, true)
                                      : kind == 1 ? random_mcnd(rng)
                                                  : random_mip(rng, kind == 2, true));
    CutLoopOptions o = only(true, true, true, true);
    std::vector<Cut> ref;
    double ref_bound = 0.0;
    for (int threads : {1, 2, 4}) {
      o.threads = threads;
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      const CutLoopStats st = cut_loop(p, lp, o, log, timer, kInf, &cuts);
      ++loops;
      if (threads == 1) {
        ref = std::move(cuts), ref_bound = st.bound_after, ncuts += static_cast<int>(ref.size());
        continue;
      }
      bool same = cuts.size() == ref.size() && std::memcmp(&st.bound_after, &ref_bound, sizeof(double)) == 0;
      for (size_t k = 0; same && k < cuts.size(); ++k) {
        const Cut &a = cuts[k], &b = ref[k];
        same = a.idx == b.idx && a.val.size() == b.val.size() &&
               std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) == 0 &&
               std::memcmp(&a.rhs, &b.rhs, sizeof(double)) == 0 && std::strcmp(a.origin, b.origin) == 0;
      }
      if (!same) {
        ++ndiff;
        std::fprintf(stderr, "  model %d, %d threads: %zu cuts, bound %.17g; one thread: %zu cuts, bound %.17g\n", t,
                     threads, cuts.size(), st.bound_after, ref.size(), ref_bound);
      }
    }
  }
  std::printf("  parallel separation: %d cut loops at 1, 2 and 4 threads, %d cuts at one thread, %d differ\n", loops,
              ncuts, ndiff);
  CHECK(ncuts > 5000);
  CHECK_EQ(ndiff, 0);
}

TEST(cuts_mcf_network_detection) {
  // Directed: 3 nodes, 2 commodities, arcs 0->1, 1->2, 0->2 with capacity rows x_a1 + x_a2 <= 4 y_a.
  {
    ModelBuilder b;
    const std::vector<std::pair<int, int>> arcs{{0, 1}, {1, 2}, {0, 2}};
    std::vector<std::vector<Index>> x(3);
    for (size_t a = 0; a < arcs.size(); ++a) {
      const Index y = b.add_col("y", 1.0, 0, 1, VarType::Binary);
      const Index cap = b.add_row("cap", -kInf, 0.0);
      b.add_coef(cap, y, -4.0);
      for (int k = 0; k < 2; ++k) {
        x[a].push_back(b.add_col("x", 0.0, 0, kInf));
        b.add_coef(cap, x[a][k], 1.0);
      }
    }
    for (int k = 0; k < 2; ++k) {
      for (int v = 0; v < 3; ++v) {
        // inflow - outflow = demand (negated orientation for commodity 1)
        const double s = k == 0 ? 1.0 : -1.0, d = v == 2 ? 2.0 : v == 0 ? -2.0 : 0.0;
        const Index r = b.add_row("bal", s * d, s * d);
        for (size_t a = 0; a < arcs.size(); ++a) {
          if (arcs[a].second == v) b.add_coef(r, x[a][k], s);
          if (arcs[a].first == v) b.add_coef(r, x[a][k], -s);
        }
      }
    }
    MipProblem p = make_problem(b.build());
    const McfNetwork net = detect_mcf_network(p);
    CHECK_EQ(net.num_nodes, 3);
    CHECK_EQ(net.num_comms, 2);
    CHECK_EQ(static_cast<int>(net.arcs.size()), 3);
    for (const auto& a : net.arcs) CHECK(a.cap_row >= 0 && a.tail >= 0 && a.head >= 0 && a.tail != a.head);
    // Both commodities oriented alike (commodity 1's rows are negated in the model): the multiplied
    // sides (supplies) agree per node.
    std::vector<double> supply(6, std::numeric_limits<double>::quiet_NaN());
    for (const auto& fr : net.flow_rows) {
      const double s = p.row_lb[fr.row] * fr.mult;
      if (std::isnan(supply[fr.node])) supply[fr.node] = s;
      CHECK_NEAR(supply[fr.node], s, 1e-12);
    }
  }
  // Undirected: one edge capacity row per edge shared by both directions of both commodities.
  {
    std::mt19937 rng(5);
    int found = 0;
    for (int t = 0; t < 20; ++t) {
      MipProblem p = make_problem(random_netdesign(rng, true));
      const McfNetwork net = detect_mcf_network(p);
      if (net.empty()) continue;
      ++found;
      Index cap = 0;
      for (const auto& a : net.arcs) cap += a.cap_row >= 0;
      CHECK(cap > 0);
      CHECK(net.num_nodes >= 2);
    }
    CHECK(found >= 15);
  }
  // No network: a knapsack with continuous columns.
  {
    ModelBuilder b;
    const Index y = b.add_col("y", 1.0, 0, 1, VarType::Binary);
    const Index x1 = b.add_col("x1", 1.0, 0, 5), x2 = b.add_col("x2", 1.0, 0, 5);
    const Index r = b.add_row("r", -kInf, 4.0);
    b.add_coef(r, x1, 1.0), b.add_coef(r, x2, 1.0), b.add_coef(r, y, 3.0);
    MipProblem p = make_problem(b.build());
    CHECK(detect_mcf_network(p).empty());
  }
}

TEST(cuts_mcf_detection_with_total_rows) {
  // Directed: 3 nodes, 4 commodities, arcs 0->1, 1->2, 0->2 with capacity rows sum_k x_ak <= 9 y_a, and for
  // every arc its total flow T_a = sum_k x_ak with T_a <= 9 y_a (n5-3). Every flow column is then in three
  // equations with unit coefficients: without MILP_MCF_LONG no flow row is left, with it the totals' rows
  // (the longest) are dropped and the network is found.
  ModelBuilder b;
  const std::vector<std::pair<int, int>> arcs{{0, 1}, {1, 2}, {0, 2}};
  const int nk = 4;
  std::vector<std::vector<Index>> x(3);
  for (size_t a = 0; a < arcs.size(); ++a) {
    const Index y = b.add_col("y", 1.0, 0, 1, VarType::Binary);
    const Index cap = b.add_row("cap", -kInf, 0.0);
    b.add_coef(cap, y, -9.0);
    const Index tot = b.add_col("T", 0.0, 0, kInf);
    const Index def = b.add_row("def", 0.0, 0.0);
    b.add_coef(def, tot, -1.0);
    for (int k = 0; k < nk; ++k) {
      x[a].push_back(b.add_col("x", 0.0, 0, kInf));
      b.add_coef(cap, x[a][k], 1.0);
      b.add_coef(def, x[a][k], 1.0);
    }
    const Index cap2 = b.add_row("capT", -kInf, 0.0);
    b.add_coef(cap2, tot, 1.0), b.add_coef(cap2, y, -9.0);
  }
  for (int k = 0; k < nk; ++k) {
    for (int v = 0; v < 3; ++v) {
      const double d = v == 2 ? 2.0 : v == 0 ? -2.0 : 0.0;
      const Index r = b.add_row("bal", d, d);
      for (size_t a = 0; a < arcs.size(); ++a) {
        if (arcs[a].second == v) b.add_coef(r, x[a][k], 1.0);
        if (arcs[a].first == v) b.add_coef(r, x[a][k], -1.0);
      }
    }
  }
  MipProblem p = make_problem(b.build());
  g_mcf_drop_long = 0;
  CHECK(detect_mcf_network(p).empty());
  g_mcf_drop_long = 1;
  const McfNetwork net = detect_mcf_network(p);
  g_mcf_drop_long = -1;
  CHECK_EQ(net.num_nodes, 3);
  CHECK_EQ(net.num_comms, nk);
  Index capacitated = 0;
  for (const auto& a : net.arcs) capacitated += a.cap_row >= 0 && a.tail >= 0 && a.head >= 0 && a.tail != a.head;
  CHECK_EQ(static_cast<int>(capacitated), 3);
  CHECK_EQ(static_cast<int>(net.flow_rows.size()), 3 * nk);
}

TEST(cuts_mcf_total_rows_random_validity) {
  // As cuts_mcf_random_validity on network design models that carry total-flow equations, with the detection
  // rule of MILP_MCF_LONG on: every cut holds at every feasible point (enumeration of the design columns, an
  // LP over the flows), and the rule does find networks there (mcf cuts appear).
  std::mt19937 rng(211);
  int ncuts = 0, ninvalid = 0, feasible = 0, found = 0, found_off = 0;
  for (int t = 0; t < iters(200); ++t) {
    Model m = random_netdesign(rng, t % 2 == 1, false, true);
    MipProblem p = make_problem(m);
    g_mcf_drop_long = 0;
    found_off += !detect_mcf_network(p).empty();
    g_mcf_drop_long = 1;
    found += !detect_mcf_network(p).empty();
    if (enumerate_optimum(p) != kInf) {
      ++feasible;
      check_cuts_valid(p, only(false, false, false, false, true), &ncuts, &ninvalid);
      check_cuts_valid(p, only(true, true, true, true, true), &ncuts, &ninvalid);
    }
    g_mcf_drop_long = -1;
  }
  const int nmcf = g_origin_count["mcf"];
  std::printf("  network cut-sets with total rows: %d feasible, networks found %d (rule off: %d), %d cuts checked (%d mcf), %d invalid\n",
              feasible, found, found_off, ncuts, nmcf, ninvalid);
  g_origin_count.clear();
  CHECK(found > found_off);
  CHECK(nmcf > 20);
  CHECK_EQ(ninvalid, 0);
}

TEST(cuts_mcf_random_validity) {
  // Network cut-set cuts alone (and with all separators) on small random network design models: every cut
  // holds at every feasible point (enumeration of the design columns, an LP over the flows).
  std::mt19937 rng(73);
  int ncuts = 0, ninvalid = 0, feasible = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(160, 4)); ++t) {
    Model m = t % 4 == 0 ? random_mcnd(rng) : t % 4 == 1 ? random_fcnf(rng) : random_netdesign(rng, t % 4 == 3);
    MipProblem p = make_problem(m);
    if (enumerate_optimum(p) == kInf) continue;
    ++feasible;
    check_cuts_valid(p, only(false, false, false, false, true), &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true, true), &ncuts, &ninvalid);
  }
  const int nmcf = g_origin_count["mcf"];
  std::printf("  network cut-sets: %d feasible, %d cuts checked (%d mcf), %d invalid (", feasible, ncuts, nmcf, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(nmcf > milp_test::sanitized_count(50, 4));
  CHECK_EQ(ninvalid, 0);
}

TEST(cuts_mcf_modules_formula) {
  // The contract's cut (module_cut) for random node sets, commodities, splits and divisors holds at every feasible
  // point; the three wrong versions of it do not: the test sees such errors.
  std::mt19937 rng(977);
  int nets = 0, cuts = 0, invalid = 0;
  int tried[4] = {0, 0, 0, 0}, violated[4] = {0, 0, 0, 0};
  for (int t = 0; t < iters(milp_test::sanitized_count(120, 4)); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, false);
    const MipProblem p = make_problem(N.m);
    const auto points = feasible_ints(p);
    if (points.empty()) continue;
    ++nets;
    for (int c = 0; c < 6; ++c) {
      const unsigned S = 1 + rng() % ((1u << N.nodes) - 2), cap = rng() % 4 == 0 ? ~0u : rng();
      const int mode = rng() % (N.undirected ? 3 : 2);
      const double delta = N.size[rng() % N.size.size()], delta2 = N.size[rng() % N.size.size()];
      for (int wrong = 0; wrong < 4; ++wrong) {
        Cut cut;
        if ((wrong == 2 && delta2 == delta) || !module_cut(N, S, mode, cap, delta, &cut, wrong, delta2)) continue;
        const bool bad = cut_violation_at(p, cut, points) > 1e-6 * std::max(1.0, std::abs(cut.rhs));
        ++tried[wrong], violated[wrong] += bad;
        cuts += wrong == 0, invalid += wrong == 0 && bad;
      }
    }
  }
  std::printf("  cut-set cuts with modules, written out: %d networks, %d cuts, %d invalid; violated with the side one too "
              "large %d of %d, with another divisor's f %d of %d, with a commodity that does not cross %d of %d\n",
              nets, cuts, invalid, violated[1], tried[1], violated[2], tried[2], violated[3], tried[3]);
  CHECK(cuts > milp_test::sanitized_count(200, 4));
  CHECK_EQ(invalid, 0);
  for (int wrong = 1; wrong < 4; ++wrong) CHECK(violated[wrong] > 0);
}

TEST(cuts_mcf_modules_best_set) {
  // The search against the best cut of the contract over all node sets, commodities by direction, splits and divisors, at
  // LP points of small networks: its best base is never better than that (its grade is the violation of a real cut) and
  // nearly always as good (the sets of these networks are few steps from a node or an arc).
  std::mt19937 rng(978);
  set_mcf_modules(1);
  int nets = 0, points = 0, over = 0, equal = 0, flow_terms = 0, places = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(1200, 4)); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, true);
    const MipProblem p = make_problem(N.m);
    const McfNetwork net = detect_mcf_network(p);
    // Not the generated one: nodes not told apart, or a single commodity's totals taken for flow rows.
    if (net.num_nodes != N.nodes || net.num_comms != static_cast<Index>(N.from.size())) continue;
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions()) != LpStatus::Optimal) continue;  // no way for a commodity (directed arcs)
    if (t % 4 != 0) {
      CutLoopOptions opt = only(true, false, true);  // the point after 1-3 rounds of other cuts: arcs with slack capacity
      opt.max_rounds = t % 4;
      Logger log(0);
      Timer timer;
      cut_loop(p, lp, opt, log, timer, kInf);
    }
    ++nets;
    std::vector<double> x = lp.col_values();
    x.resize(p.num_cols());
    const SparseMatrix R = p.A.transpose();
    std::vector<double> xs = x;
    for (Index i = 0; i < p.num_rows(); ++i) {
      double act = 0.0;
      for (Index k = R.begin(i); k < R.end(i); ++k) act += R.value[k] * x[R.index[k]];
      xs.push_back(-act);
    }
    std::vector<double> divisors = N.size;
    for (double c : N.base) {
      if (c > 0.0) divisors.push_back(c);
    }
    double best = 0.0;
    for (unsigned S = 1; S + 1 < 1u << N.nodes; ++S) {
      for (int mode = 0; mode < (N.undirected ? 3 : 1); ++mode) {
        for (unsigned cap = 0; cap < 1u << N.arcs.size(); ++cap) {
          for (double d : divisors) {
            Cut cut;
            if (!module_cut(N, S, mode, cap, d, &cut)) continue;
            best = std::max(best, (cut.activity(x.data()) - cut.rhs) / std::max(1.0, -cut.rhs));
          }
        }
      }
    }
    McfModuleSearch search(p, net);
    std::vector<McfModuleSearch::Base> bases;
    search.run(p, xs.data(), {0}, {}, 100000000, 200, &bases);
    const double found = bases.empty() ? 0.0 : bases[0].violation;
    for (size_t k = 1; k < bases.size(); ++k) CHECK(bases[k].violation <= bases[k - 1].violation + 1e-9);
    if (best <= 1e-4 && found == 0.0) continue;
    ++points;
    over += found > best + 1e-6;
    equal += found > best - 1e-6;
    flow_terms += !bases.empty() && bases[0].flow_term, places += !bases.empty() && bases[0].in_place;
  }
  set_mcf_modules(-1);
  std::printf("  module search against all sets: %d networks, %d with a violated cut, best found in %d (%d with a flow term, "
              "%d by a capacity in place), graded above it in %d\n", nets, points, equal, flow_terms, places, over);
  CHECK(points > milp_test::sanitized_count(60, 4));
  CHECK_EQ(over, 0);
  CHECK(equal >= points * 9 / 10);
  CHECK(flow_terms > 0);
}

TEST(cuts_mcf_modules_random_validity) {
  // MILP_MCF_MODULES: every cut of the cut loop, with the network separator alone and with all, holds at every feasible
  // point (enumeration of the module counts, an LP over the flows).
  std::mt19937 rng(979);
  set_mcf_modules(1);
  g_origin_count.clear();
  const McfCounts c0 = mcf_counts();
  int nets = 0, checked = 0, invalid = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(60, 4)); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, false);
    const MipProblem p = make_problem(N.m);
    const auto points = feasible_ints(p);
    if (points.empty()) continue;
    ++nets;
    for (int all = 0; all < (t % 5 == 0 ? 2 : 1); ++all) {
      const CutLoopOptions opt = only(all, all, all, all, true);
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      cut_loop(p, lp, opt, log, timer, kInf, &cuts);
      for (const Cut& c : cuts) {
        ++checked, ++g_origin_count[c.origin];
        const double viol = cut_violation_at(p, c, points);
        if (viol <= 1e-6 * std::max(1.0, std::abs(c.rhs))) continue;
        ++invalid;
        std::fprintf(stderr, "  network %d: %s cut violated by %g\n", t, c.origin, viol);
      }
    }
  }
  set_mcf_modules(-1);
  const McfCounts c1 = mcf_counts();
  const int nmod = g_origin_count["mcfmod"];
  g_origin_count.clear();
  std::printf("  cut-sets with modules: %d networks, %d cuts checked (%d mcfmod), %d invalid; counted: %lld and %lld networks "
              "by rule, %lld sets, cuts %lld by a size, %lld by a capacity in place, %lld with a flow term, %lld in a final "
              "LP\n", nets, checked, nmod, invalid, c1.nets1 - c0.nets1, c1.nets2 - c0.nets2, c1.sets - c0.sets,
              c1.cuts_module - c0.cuts_module, c1.cuts_place - c0.cuts_place, c1.cuts_flow - c0.cuts_flow,
              c1.lp_cuts - c0.lp_cuts);
  CHECK(nmod > milp_test::sanitized_count(50, 4));
  CHECK_EQ(invalid, 0);
  CHECK(c1.nets2 > c0.nets2 && c1.cuts_module > c0.cuts_module && c1.cuts_flow > c0.cuts_flow && c1.lp_cuts > c0.lp_cuts);
}

TEST(cuts_mcf_modules_same_optimum) {
  // Larger networks: the solver finds the same optimum with MILP_MCF_MODULES as without cuts, and every cut of the
  // separator holds at that optimum.
  std::mt19937 rng(980);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 20000;
  int solved = 0, checked = 0, bad = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(24, 4)); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, false, true);
    SolveResult r0;
    {
      milp_test::ScopedEnv no_cuts("MILP_NO_CUTS", "1");
      r0 = solve(N.m, params);
    }
    if (r0.status != Status::Optimal) continue;
    ++solved;
    const MipProblem p = make_problem(N.m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Logger log(0);
    Timer timer;
    std::vector<Cut> cuts;
    set_mcf_modules(1);
    cut_loop(p, lp, only(false, false, false, false, true), log, timer, kInf, &cuts);
    for (const Cut& c : cuts) {
      ++checked;
      bad += c.activity(r0.x.data()) - c.rhs > 1e-6 * std::max(1.0, std::abs(c.rhs));
    }
    const SolveResult r1 = solve(N.m, params);
    set_mcf_modules(-1);
    if (r1.status != Status::Optimal) continue;
    CHECK_NEAR(r1.objective, r0.objective, 1e-6 * std::max(1.0, std::abs(r0.objective)));
  }
  std::printf("  larger networks with modules: %d solved, %d cuts checked against optima, %d violated\n", solved, checked, bad);
  CHECK(solved >= milp_test::sanitized_count(12, 4));
  CHECK(checked > milp_test::sanitized_count(20, 4));
  CHECK_EQ(bad, 0);
}

TEST(cuts_mcf_yield_rule) {
  // MILP_MCF_YIELD_STOP's rule (McfYield): judged once, after kRounds rounds, by the share of the selected cuts that bind.
  auto stopped = [](std::vector<std::pair<int, int>> rounds) {
    McfYield y;
    int stops = 0;
    for (size_t k = 0; k < rounds.size(); ++k) {
      stops += y.add(rounds[k].first, rounds[k].second);
      CHECK_EQ(y.judged(), k + 1 >= static_cast<size_t>(McfYield::kRounds));
      CHECK(y.judged() || !y.stopped());
    }
    CHECK_EQ(stops, y.stopped() ? 1 : 0);  // told once
    return y.stopped();
  };
  CHECK(stopped({{0, 0}, {0, 0}, {0, 0}}));           // selects nothing
  CHECK(stopped({{200, 0}, {131, 0}, {200, 0}}));     // selects, and nothing binds
  CHECK(stopped({{40, 5}, {30, 5}, {30, 4}}));        // 14 of 100
  CHECK(!stopped({{40, 5}, {30, 5}, {30, 5}}));       // 15 of 100
  CHECK(!stopped({{0, 0}, {0, 0}, {1, 1}}));          // one late cut that binds
  CHECK(!stopped({{75, 36}, {100, 25}, {71, 19}}));   // n5-3's first rounds
  CHECK(!stopped({{75, 36}, {100, 25}, {71, 19}, {50, 0}, {50, 0}, {50, 0}, {200, 0}}));  // not judged again
  CHECK(!stopped({{0, 0}, {0, 0}}));                  // too early
}

TEST(cuts_mcf_yield_stop_separator) {
  // The network separator at one LP point: told that none of its module cuts is selected, it makes the same cuts for
  // McfYield::kRounds calls and then none by modules, its other cut-sets unchanged and its work smaller; told that they
  // bind, or told nothing (the switch off), it goes on.
  std::mt19937 rng(1017);
  set_mcf_modules(1);
  auto same = [](const Cut& a, const Cut& b) {
    return a.idx == b.idx && a.val == b.val && a.rhs == b.rhs && std::strcmp(a.origin, b.origin) == 0;
  };
  auto is_module = [](const Cut& c) { return std::strcmp(c.origin, "mcfmod") == 0; };
  int points = 0, plain_cuts = 0;
  for (int t = 0; t < iters(40); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, false, true);
    const MipProblem p = make_problem(N.m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    CutData data;
    data.build(p);
    const double* x = lp.x();
    const std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
    const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 1};
    std::vector<Cut> first;
    make_mcf_separator()->separate(ctx, first);
    const long long modules = std::count_if(first.begin(), first.end(), is_module);
    if (modules == 0) continue;
    ++points;
    std::vector<Cut> plain;
    std::copy_if(first.begin(), first.end(), std::back_inserter(plain), [&](const Cut& c) { return !is_module(c); });
    plain_cuts += static_cast<int>(plain.size());
    for (int told = 0; told < 3; ++told) {  // 0: nothing selected; 1: all selected and binding; 2: not told
      const McfCounts c0 = mcf_counts();
      std::unique_ptr<Separator> sep = make_mcf_separator();
      long long full_work = 0;
      for (int call = 0; call < McfYield::kRounds + 2; ++call) {
        std::vector<Cut> cuts;
        sep->separate(ctx, cuts);
        const bool stopped = told == 0 && call >= McfYield::kRounds;
        const std::vector<Cut>& want = stopped ? plain : first;
        CHECK(cuts.size() == want.size() && std::equal(cuts.begin(), cuts.end(), want.begin(), same));
        if (call == 0) full_work = sep->work();
        CHECK(stopped ? sep->work() < full_work : sep->work() == full_work);
        if (told < 2) sep->note_module_yield(told * modules, told * modules);
      }
      const McfCounts c1 = mcf_counts();
      CHECK_EQ(c1.judged - c0.judged, told < 2 ? 1 : 0);
      CHECK_EQ(c1.stops - c0.stops, told == 0 ? 1 : 0);
    }
  }
  set_mcf_modules(-1);
  std::printf("  module search's yield stop: %d LP points with module cuts, %d other cuts there\n", points, plain_cuts);
  CHECK(points > 20);
}

TEST(cuts_mcf_yield_stop_cut_loop) {
  // The cut loop feeds the rule: off, no loop is judged; on, a loop that is not stopped adds the cuts of the loop without
  // the switch, a stopped one may add others, and each of them holds at the optimum. Also with the separators on two
  // threads, where MILP_DEBUG_SEPA_PAR's second set of separators (told the same) aborts on any difference.
  std::mt19937 rng(1018);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.node_limit = 20000;
  milp_test::ScopedEnv check("MILP_DEBUG_SEPA_PAR", "1");
  set_mcf_modules(1);
  int loops = 0, bad = 0;
  long long judged = 0, stops = 0;
  for (int t = 0; t < iters(40); ++t) {
    const ModuleNet N = random_modules(rng, t % 2 == 1, t % 3 == 0, false, true);
    const MipProblem p = make_problem(N.m);
    const bool all = t % 4 == 3;
    std::vector<Cut> cuts[3];  // off; on; on with two threads
    McfCounts d[3];
    for (int on = 0; on < 3; ++on) {
      set_mcf_yield_stop(on > 0 ? 1 : 0);
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      CutLoopOptions opt = only(all, all, all, all, true);
      opt.threads = on == 2 ? 2 : 1;
      Logger log(0);
      Timer timer;
      const McfCounts c0 = mcf_counts();
      cut_loop(p, lp, opt, log, timer, kInf, &cuts[on]);
      const McfCounts c1 = mcf_counts();
      d[on].judged = c1.judged - c0.judged, d[on].stops = c1.stops - c0.stops;
    }
    set_mcf_yield_stop(-1);
    ++loops, judged += d[1].judged, stops += d[1].stops;
    CHECK_EQ(d[0].judged, 0);
    CHECK_EQ(d[0].stops, 0);
    auto same = [](const std::vector<Cut>& a, const std::vector<Cut>& b) {
      return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Cut& c, const Cut& e) {
        return c.idx == e.idx && c.val == e.val && c.rhs == e.rhs;
      });
    };
    if (d[1].stops == 0) CHECK(same(cuts[0], cuts[1]));
    CHECK(same(cuts[1], cuts[2]));
    if (d[1].stops == 0) continue;
    SolveResult r;
    {
      milp_test::ScopedEnv no_cuts("MILP_NO_CUTS", "1");
      r = solve(N.m, params);
    }
    if (r.status != Status::Optimal) continue;
    for (const Cut& c : cuts[1]) bad += c.activity(r.x.data()) - c.rhs > 1e-6 * std::max(1.0, std::abs(c.rhs));
  }
  set_mcf_modules(-1);
  std::printf("  module search's yield stop: %d cut loops, %lld judged, %lld stopped, %d cuts violated\n", loops, judged, stops,
              bad);
  CHECK(judged > stops);
  CHECK(stops > 0);
  CHECK_EQ(bad, 0);
}

TEST(cuts_mir_multicommodity_cut_set) {
  // Two commodities from node 0 to node 1 (demands 3 and 4) over one arc with modules of size 5:
  // x_1 + x_2 <= 5 y, x_1 = 3, x_2 = 4. The LP takes y = 1.4; the balance rows aggregated with the
  // capacity row give 5 y >= 7, and its c-MIR y >= 2.
  ModelBuilder b;
  const Index y = b.add_col("y", 1.0, 0, 10, VarType::Integer);
  const Index x1 = b.add_col("x1", 0.0, 0, kInf), x2 = b.add_col("x2", 0.0, 0, kInf);
  const Index cap = b.add_row("cap", -kInf, 0.0);
  b.add_coef(cap, x1, 1.0), b.add_coef(cap, x2, 1.0), b.add_coef(cap, y, -5.0);
  const Index b1 = b.add_row("bal1", 3.0, 3.0), b2 = b.add_row("bal2", 4.0, 4.0);
  b.add_coef(b1, x1, 1.0), b.add_coef(b2, x2, 1.0);
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, 1.4, 1e-9);
  CHECK_NEAR(st.bound_after, 2.0, 1e-6);
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

TEST(cuts_mir_single_node_flow_cover) {
  // Demand node with inflow arcs from a transshipment node: x1 + x2 - x3 = 2, x_a <= 10 y_a.
  // The LP takes y1 = 0.2 + ...; the flow cover x1 <= 2 y1 + x3 (+ x2 terms) must close it.
  ModelBuilder b;
  Index x1 = b.add_col("x1", 0.0, 0, kInf), x2 = b.add_col("x2", 0.0, 0, kInf), x3 = b.add_col("x3", 0.0, 0, kInf);
  Index y1 = b.add_col("y1", 5.0, 0, 1, VarType::Binary), y2 = b.add_col("y2", 7.0, 0, 1, VarType::Binary);
  Index y3 = b.add_col("y3", 1.0, 0, 1, VarType::Binary);
  Index r = b.add_row("bal", 2.0, 2.0);
  b.add_coef(r, x1, 1.0), b.add_coef(r, x2, 1.0), b.add_coef(r, x3, -1.0);
  for (auto [xa, ya] : {std::pair{x1, y1}, {x2, y2}, {x3, y3}}) {
    Index v = b.add_row("vub", -kInf, 0.0);
    b.add_coef(v, xa, 1.0), b.add_coef(v, ya, -10.0);
  }
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, 1.0, 1e-9);  // y1 = 0.2
  CHECK_NEAR(st.bound_after, 5.0, 1e-6);   // y1 = 1
  for (const Cut& c : cuts) CHECK(cut_max_violation(p, c) <= 1e-9);
}

// Lifted flow cover cuts on random single-node flow sets: inflow arcs x_j <= u_j y_j (some with a
// minimum flow x_j >= l_j y_j, some without an arc binary), outflow arcs, binaries directly in the
// balance row, b as <=, >= or =. Every flow cover cut must be valid (enumeration), and some must be
// produced.
TEST(cuts_flow_cover_random_single_node) {
  // Flow covers replace c-MIR cuts here whenever more efficacious (by default only where c-MIR fails).
  milp_test::ScopedEnv env("MILP_FC_WIN", "1");
  std::mt19937 rng(2026);
  int ncuts = 0, ninvalid = 0, nfc = 0;
  for (int t = 0; t < iters(300); ++t) {
    ModelBuilder b;
    const int nin = 2 + rng() % 4, nout = rng() % 3;
    std::vector<std::pair<Index, double>> terms;
    for (int k = 0; k < nin + nout; ++k) {
      const bool in = k < nin;
      const double u = 1.0 + rng() % 12 + (rng() % 2 ? 0.5 : 0.0);
      const Index x = b.add_col("x" + std::to_string(k), in ? -1.0 - rng() % 5 : 0.5 * (rng() % 3), 0.0,
                                rng() % 4 == 0 ? u - 1.0 + 0.25 * (rng() % 4) : kInf);
      terms.emplace_back(x, in ? 1.0 : -1.0);
      if (rng() % 6 == 0) continue;  // no arc binary: only the simple bound (if any) or none
      const Index y = b.add_col("y" + std::to_string(k), 1.0 + rng() % 9, 0.0, 1.0, VarType::Binary);
      const Index r = b.add_row("vub" + std::to_string(k), -kInf, 0.0);
      b.add_coef(r, x, 1.0), b.add_coef(r, y, -u);
      if (rng() % 4 == 0) {
        const Index r2 = b.add_row("vlb" + std::to_string(k), -kInf, 0.0);
        b.add_coef(r2, x, -1.0), b.add_coef(r2, y, 0.5 + rng() % 2);
      }
    }
    for (int k = 0; k < static_cast<int>(rng() % 2); ++k) {  // a binary directly in the balance row
      const Index y = b.add_col("z" + std::to_string(k), -1.0 - rng() % 4, 0.0, 1.0, VarType::Binary);
      terms.emplace_back(y, rng() % 2 ? 3.0 + rng() % 4 : -(3.0 + rng() % 4));
    }
    const double d = 2.0 + rng() % 15 + (rng() % 2 ? 0.5 : 0.0);
    const int kind = rng() % 3;
    const Index r = b.add_row("bal", kind == 0 ? -kInf : d, kind == 1 ? kInf : d);  // <=, >=, =
    for (auto& [j, v] : terms) b.add_coef(r, j, v);
    b.model().sense = rng() % 2 ? ObjSense::Minimize : ObjSense::Maximize;
    MipProblem p = make_problem(b.build());
    if (enumerate_optimum(p) == kInf || enumerate_optimum(p) == -kInf) continue;
    check_cuts_valid(p, only(false, false, true), &ncuts, &ninvalid);
  }
  nfc = g_origin_count["flowcover"];
  std::printf("  single-node flow sets: %d cuts checked (%d flow cover), %d invalid\n", ncuts, nfc, ninvalid);
  g_origin_count.clear();
  CHECK(nfc > 30);
  CHECK_EQ(ninvalid, 0);
}

// Tableau c-MIR cuts at "nodes": random integer bounds tightened in the LP (not in the problem), so
// the tableau rows mix local bounds into the LP point; the cuts use global bounds only and must be
// valid for every feasible point of the problem.
TEST(cuts_tableau_mir_valid_at_nodes) {
  std::mt19937 rng(71);
  int ncuts = 0, ninvalid = 0, nodes = 0;
  for (int t = 0; t < iters(400); ++t) {
    MipProblem p = make_problem(t % 3 == 2 ? random_fcnf(rng) : random_mip(rng, t % 3 == 1));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (!p.is_int[j] || rng() % 3 != 0 || !is_finite(p.col_lb[j]) || !is_finite(p.col_ub[j])) continue;
      const double l = p.col_lb[j], u = p.col_ub[j];
      if (u <= l) continue;
      const double v = l + static_cast<double>(rng() % static_cast<unsigned>(u - l + 1));
      if (rng() % 2) lp.set_col_bounds(j, l, v);
      else lp.set_col_bounds(j, v, u);
    }
    LpOptions o;
    if (lp.solve(o) != LpStatus::Optimal) continue;
    ++nodes;
    CutData data;
    data.build(p);
    const double* x = lp.x();
    std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
    SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
    std::vector<Cut> cuts;
    make_tableau_mir_separator()->separate(ctx, cuts);
    for (Cut& c : cuts) {
      if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
      ++ncuts;
      const double viol = cut_max_violation(p, c);
      if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
        ++ninvalid;
        std::fprintf(stderr, "  invalid %s cut (violation %g)\n", c.origin, viol);
      }
    }
  }
  std::printf("  tableau c-MIR at nodes: %d node LPs, %d cuts checked, %d invalid\n", nodes, ncuts, ninvalid);
  CHECK(ncuts > 100);
  CHECK_EQ(ninvalid, 0);
}

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Random MILP with many rows for the c-MIR start loop (several chunks of start rows): rows of 3-8 entries over
// general integers in [0, 9] (and continuous columns in [0, 20] when mixed), tight or nearly so at a random point.
Model random_mir_rows(std::mt19937& rng, int rows, bool mixed) {
  ModelBuilder b;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int ni = rows / 2, nc = mixed ? rows / 3 : 0;
  std::vector<double> x0;
  for (int j = 0; j < ni; ++j) {
    b.add_col("i" + std::to_string(j), static_cast<double>(static_cast<int>(rng() % 21) - 10), 0, 9, VarType::Integer);
    x0.push_back(static_cast<double>(rng() % 10));
  }
  for (int j = 0; j < nc; ++j) {
    b.add_col("c" + std::to_string(j), static_cast<double>(static_cast<int>(rng() % 21) - 10), 0, 20);
    x0.push_back(20.0 * U(rng));
  }
  const int n = ni + nc;
  for (int r = 0; r < rows; ++r) {
    std::vector<Index> cols;
    const int len = 3 + static_cast<int>(rng() % 6);
    while (static_cast<int>(cols.size()) < len) {
      const Index j = static_cast<Index>(rng() % static_cast<unsigned>(n));
      if (std::find(cols.begin(), cols.end(), j) == cols.end()) cols.push_back(j);
    }
    std::vector<double> vals;
    double act = 0.0;
    for (Index j : cols) {
      double v = static_cast<double>(1 + rng() % 9) * (rng() % 3 == 0 ? -1.0 : 1.0);
      if (rng() % 2) v += std::round(U(rng) * 100) / 100.0;
      vals.push_back(v);
      act += v * x0[j];
    }
    const double slack = rng() % 2 ? 0.0 : std::round(U(rng) * 300) / 100.0;
    const int kind = static_cast<int>(rng() % 3);
    const Index row = kind == 0 ? b.add_row("r", -kInf, act + slack)
                      : kind == 1 ? b.add_row("r", act - slack, kInf)
                                  : b.add_row("r", act - slack, act + slack);
    for (size_t k = 0; k < cols.size(); ++k) b.add_coef(row, cols[k], vals[k]);
  }
  return b.build();
}

}  // namespace

// MILP_MIR_PAR=1: the root c-MIR start rows in chunks on SepaContext::threads threads. The cuts (and their
// order) must not depend on the thread count, also where the work budget or the integer elimination budget
// ends the starts within the call (small work_scale); with neither binding (mixed model, full budget) they
// must equal the sequential separation's.
TEST(cuts_mir_parallel_thread_count_independent) {
  std::mt19937 rng(97);
  auto same = [](const std::vector<Cut>& a, const std::vector<Cut>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
      if (a[k].idx != b[k].idx || a[k].val != b[k].val || a[k].rhs != b[k].rhs) return false;
      if (std::string(a[k].origin) != b[k].origin) return false;
    }
    return true;
  };
  int compared = 0, total = 0, seq_compared = 0;
  for (int t = 0; t < iters(12); ++t) {
    const bool mixed = t % 2 == 1;
    MipProblem p = make_problem(random_mir_rows(rng, 150 + 50 * (t % 4), mixed));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    LpOptions o;
    if (lp.solve(o) != LpStatus::Optimal) continue;
    CutData data;
    data.build(p);
    const double* x = lp.x();
    std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
    for (double ws : {1e-5, 1e-4, 1e-3, 1.0}) {
      SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 1};
      ctx.work_scale = ws;
      set_env("MILP_MIR_PAR", "1");
      std::unique_ptr<Separator> sep = make_mir_separator();
      set_env("MILP_MIR_PAR", nullptr);
      std::vector<Cut> ref;
      sep->separate(ctx, ref);  // 1 thread
      total += static_cast<int>(ref.size());
      for (int threads : {2, 3, 4}) {
        ctx.threads = threads;
        std::vector<Cut> cuts;
        sep->separate(ctx, cuts);
        CHECK(same(ref, cuts));
        ++compared;
      }
      if (mixed && ws == 1.0) {
        ctx.threads = 1;
        std::vector<Cut> seq;
        make_mir_separator()->separate(ctx, seq);
        CHECK(same(ref, seq));
        ++seq_compared;
      }
    }
  }
  std::printf("  parallel c-MIR: %d comparisons (%d sequential), %d cuts at 1 thread\n", compared, seq_compared, total);
  CHECK(compared > 60);
  CHECK(seq_compared > 3);
  CHECK(total > 200);
}

// MILP_MIR_SKIP_REPEAT (T-0296): a path aggregation met again within the call is not tried for cuts again. Node
// separation (round 0) with bit 2 (the path ends at its first repeat), the work budget not binding: the cuts are
// those without the switch less the ones after a path's first repeat, in the same order. Bits 1 and 2 meet repeats
// and take less work. With bit 4 (root cut loops too) the cuts do not depend on the thread count; without it the
// root's cuts are the ones without the switch. Cut loops with the switch give valid cuts.
TEST(cuts_mir_skip_repeat) {
  auto eq = [](const Cut& a, const Cut& b) {
    return a.idx == b.idx && a.val.size() == b.val.size() &&
           std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) == 0 &&
           std::memcmp(&a.rhs, &b.rhs, sizeof(double)) == 0 && std::strcmp(a.origin, b.origin) == 0;
  };
  auto same = [&](const std::vector<Cut>& a, const std::vector<Cut>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
      if (!eq(a[k], b[k])) return false;
    }
    return true;
  };
  auto subsequence = [&](const std::vector<Cut>& a, const std::vector<Cut>& b) {  // a in b, in order
    size_t k = 0;
    for (const Cut& c : b) k += k < a.size() && eq(a[k], c);
    return k == a.size();
  };
  const long long rep0 = mir_repeats_met();
  std::mt19937 rng(229);
  long long work_off = 0, work_skip = 0, work_end = 0;
  int models = 0, cuts_off = 0, cuts_skip = 0, cuts_end = 0, compared = 0;
  for (int t = 0; t < iters(12); ++t) {
    MipProblem p = make_problem(random_mir_rows(rng, 150 + 50 * (t % 4), true));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    LpOptions o;
    if (lp.solve(o) != LpStatus::Optimal) continue;
    ++models;
    CutData data;
    data.build(p);
    const double* x = lp.x();
    std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
    SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
    auto run = [&](const char* mode, int round, int threads, long long* work) {
      set_env("MILP_MIR_SKIP_REPEAT", mode);
      std::unique_ptr<Separator> sep = make_mir_separator();
      set_env("MILP_MIR_SKIP_REPEAT", nullptr);
      ctx.round = round, ctx.threads = threads;
      std::vector<Cut> cuts;
      sep->separate(ctx, cuts);
      if (work) *work += sep->work();
      return cuts;
    };
    const std::vector<Cut> off = run(nullptr, 0, 1, &work_off);
    const std::vector<Cut> skip = run("1", 0, 1, &work_skip);
    const std::vector<Cut> end = run("2", 0, 1, &work_end);
    cuts_off += static_cast<int>(off.size()), cuts_skip += static_cast<int>(skip.size()), cuts_end += static_cast<int>(end.size());
    CHECK(subsequence(end, off));
    for (const char* mode : {"5", "6"}) {
      const std::vector<Cut> one = run(mode, 1, 1, nullptr);
      for (int threads : {2, 4}) {
        CHECK(same(one, run(mode, 1, threads, nullptr)));
        ++compared;
      }
    }
    CHECK(same(run("1", 1, 4, nullptr), run(nullptr, 1, 4, nullptr)));
  }
  const long long met = mir_repeats_met() - rep0;
  std::printf("  c-MIR repeats: %d models, %lld repeats met; node separation cuts / work: off %d / %lld, skip %d / %lld, "
              "end %d / %lld; %d thread comparisons at the root\n",
              models, met, cuts_off, work_off, cuts_skip, work_skip, cuts_end, work_end, compared);
  CHECK(models > 8);
  CHECK(met > 100);
  CHECK(work_skip < work_off);
  CHECK(work_end < work_off);
  CHECK(cuts_end < cuts_off);
  CHECK(compared > 30);
  // Root cut loops with the rule (both ways, and with the key of rows and signs only): valid cuts.
  std::mt19937 rng2(233);
  for (const char* mode : {"5", "6", "13"}) {
    milp_test::ScopedEnv env("MILP_MIR_SKIP_REPEAT", mode);
    int ncuts = 0, ninvalid = 0;
    for (int t = 0; t < iters(30); ++t) {
      MipProblem p = make_problem(t % 3 == 0 ? random_fcnf(rng2) : t % 3 == 1 ? random_mcnd(rng2) : random_mip(rng2, true));
      check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
    }
    g_origin_count.clear();
    std::printf("  c-MIR repeats, MILP_MIR_SKIP_REPEAT=%s: %d cuts checked, %d invalid\n", mode, ncuts, ninvalid);
    CHECK(ncuts > 100);
    CHECK_EQ(ninvalid, 0);
  }
}

namespace {

// MILP_CUT_JUDGE at a mode for the time of the scope.
struct CutJudgeScope {
  const int before = g_cut_judge;
  explicit CutJudgeScope(int mode) { g_cut_judge = mode; }
  CutJudgeScope(const CutJudgeScope&) = delete;
  CutJudgeScope& operator=(const CutJudgeScope&) = delete;
  ~CutJudgeScope() { g_cut_judge = before; }
};

void check_cover_lifting_valid() {
  // GNS-lifted covers checked against every 0/1 point of random knapsacks.
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int ncuts = 0, ninvalid = 0, nfrac = 0;
  for (int t = 0; t < iters(3000); ++t) {
    const int n = 2 + static_cast<int>(rng() % 9);
    std::vector<double> w(n), z(n);
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
      w[k] = rng() % 3 == 0 ? 1.0 + rng() % 20 : 1.0 + std::round(U(rng) * 2000) / 100.0;
      sum += w[k];
      z[k] = rng() % 3 == 0 ? 1.0 : rng() % 3 == 0 ? 0.0 : U(rng);
    }
    const double b = std::round(U(rng) * sum * 100) / 100.0;
    std::vector<double> coef;
    double rhs = 0.0;
    if (!knapsack_cover_cut(w, z, b, coef, rhs)) continue;
    ++ncuts;
    for (double c : coef) nfrac += c != std::floor(c);
    double worst = -kInf;
    for (int mask = 0; mask < (1 << n); ++mask) {
      double lw = 0.0, lc = 0.0;
      for (int k = 0; k < n; ++k) {
        if (mask >> k & 1) lw += w[k], lc += coef[k];
      }
      if (lw <= b + 1e-9) worst = std::max(worst, lc - rhs);
    }
    if (worst > 1e-9) ++ninvalid;
  }
  std::printf("  lifted knapsack covers: %d cuts checked, %d with fractional lifting, %d invalid\n", ncuts, nfrac,
              ninvalid);
  CHECK(ncuts > 300);
  CHECK(nfrac > 0);
  CHECK_EQ(ninvalid, 0);
}

// Bit for bit: -0.0 is not 0.0 and a NaN equals itself.
bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }
bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double u, double v) { return same_bits(u, v); });
}

}  // namespace

TEST(cuts_knapsack_cover_lifting_valid) {
  for (int mode = 0; mode < 2; ++mode) {
    const CutJudgeScope judge(mode);
    check_cover_lifting_valid();
  }
}

TEST(cuts_judge_cover_equals_reference) {
  // MILP_CUT_JUDGE: knapsack_cover_cut with the trial judged before the sort gives the old function's result bit for
  // bit, on random trials that reach each of its exits. Mode 2 makes the same comparison and would abort.
  std::mt19937 rng(1425);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned>(k)); };
  int ndiff = 0, all_fit = 0, support_fits = 0, no_cover = 0, not_violated = 0, cut = 0, carry = 0, long_cuts = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(40000, 4)); ++t) {
    const int n = t % 4 == 0 ? 2 + pick(299) : t % 4 == 1 ? 2 + pick(39) : 2 + pick(9);
    const int wkind = pick(5), zkind = pick(5);
    std::vector<double> w(n), z(n);
    const double w0 = 1.0 + pick(9);
    double sum = 0.0, largest = 0.0, support = 0.0, activity = 0.0, rest = 0.0;
    for (int k = 0; k < n; ++k) {
      w[k] = wkind == 0   ? w0                                    // all equal
             : wkind == 1 ? 1.0 + pick(3)                         // many equal
             : wkind == 2 ? 1.0 + std::round(U(rng) * 1e4) / 1e2  // two decimals
             : wkind == 3 ? std::pow(10.0, 6.0 * U(rng) - 2.0)    // far apart
                          : 1e-3 + U(rng);
      const double zs[] = {0.0, 1.0, U(rng), 1e-10, 1.0 + 1e-7, 1.0 + 1e-10, -1e-9, 0.5};
      z[k] = zkind == 0   ? zs[pick(8)]
             : zkind == 1 ? zs[pick(2)]                                    // integral
             : zkind == 2 ? (pick(4) == 0 ? U(rng) : zs[pick(2)])          // as an LP point
             : zkind == 3 ? (pick(8) == 0 ? zs[pick(8)] : 0.9 + 0.1 * U(rng))
                          : (pick(3) == 0 ? 1.0 : 0.5);                    // equal keys
      sum += w[k], largest = std::max(largest, w[k]), activity += w[k] * std::min(1.0, std::max(0.0, z[k]));
      support += z[k] > 1e-9 ? w[k] : 0.0;
      rest += z[k] > 1e-9 ? std::max(0.0, z[k] - 1.0) : std::max(0.0, z[k]);
    }
    // The capacity: anywhere, below the largest weight, where the LP point makes the row tight, or beside the sum of
    // all weights or of the support, where the exits change.
    const double beside[] = {0.0, 1e-12, 1e-9, 1e-7, 1e-6 * (1.0 - 1e-9), 1e-6, 1e-6 * (1.0 + 1e-9), 2e-6, 1e-3};
    const double off = beside[pick(9)] * (pick(2) ? 1.0 : -1.0);
    const int bkind = pick(6);
    double b = bkind == 0   ? U(rng) * sum
               : bkind == 1 ? U(rng) * largest
               : bkind == 2 ? activity
               : bkind == 3 ? sum + off * std::max(1.0, sum)
               : bkind == 4 ? support + off * std::max(1.0, support)
                            : std::floor(activity);
    if (pick(200) == 0) b = -b;
    for (const bool all : {false, true}) {
      std::vector<double> coef[2];
      double rhs[2] = {-7.0, -7.0};
      bool got[2];
      for (int mode = 0; mode < 2; ++mode) {
        const CutJudgeScope judge(mode);
        got[mode] = knapsack_cover_cut(w, z, b, coef[mode], rhs[mode], all);
      }
      bool same = got[0] == got[1];
      // Without a cut neither the coefficients nor rhs are read, but for `all`.
      if (got[0] || all) same = same && same_bits(rhs[0], rhs[1]) && same_bits(coef[0], coef[1]);
      if (!same) {
        if (ndiff++ > 0) continue;
        std::printf("  trial %d differs: b %.17g, all %d, cut %d / %d, %zu / %zu coefficients, rhs %g / %g\n", t, b, all,
                    got[0], got[1], coef[0].size(), coef[1].size(), rhs[0], rhs[1]);
        for (size_t k = 0; k < std::min(coef[0].size(), coef[1].size()); ++k) {
          std::printf("    w %.17g z %.17g: %.17g / %.17g\n", w[k], z[k], coef[0][k], coef[1][k]);
        }
        continue;
      }
      {
        const CutJudgeScope judge(2);
        std::vector<double> c;
        double r = 0.0;
        CHECK(knapsack_cover_cut(w, z, b, c, r, all) == got[0]);
      }
      if (!all || !(b >= 0.0)) continue;
      const bool filled = coef[1].size() == w.size(), fits = support <= b && n * rest <= 1e-7;
      if (sum <= b + 1e-6 * std::max(1.0, b)) {
        ++all_fit;
        CHECK(!got[1] && !filled);
      } else if (!filled) {
        ++no_cover;
      } else {
        support_fits += fits, carry += fits && !got[1];
        CHECK(!fits || !got[1]);
        not_violated += !fits && !got[1];
        cut += got[1], long_cuts += got[1] && rhs[1] >= 20.0;
      }
    }
  }
  std::printf("  cover trials: %d all fit, %d support fits, %d no cover, %d not violated, %d cuts (%d of more than 20 items)\n",
              all_fit, support_fits, no_cover, not_violated, cut, long_cuts);
  CHECK_EQ(ndiff, 0);
  CHECK(all_fit > 100);
  CHECK(support_fits > 100);
  CHECK(carry > 100);
  CHECK(no_cover > 100);
  CHECK(not_violated > 100);
  CHECK(cut > 100);
  CHECK(long_cuts > 20);
}

TEST(cuts_judge_clean_cut_equals_reference) {
  // MILP_CUT_JUDGE: clean_cut without its index sort gives the old function's result bit for bit: columns ascending or
  // mixed, met twice or three times, fixed, with an infinite bound; coefficients zero, tiny, cancelling, infinite, NaN.
  std::mt19937 rng(1419);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned>(k)); };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  int ndiff = 0, taken[4] = {}, refused[4] = {}, dense = 0, unbounded = 0, non_finite = 0, empty = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(40000, 4)); ++t) {
    // The widths change from cut to cut: what an exit leaves in the function's scratch would show in the next ones.
    const int n = t % 8 == 0 ? 1 + pick(9000) : t % 8 < 4 ? 1 + pick(300) : 1 + pick(20);
    std::vector<double> lb(n), ub(n);
    for (int j = 0; j < n; ++j) {
      const int kind = pick(12);
      lb[j] = kind == 0 ? -kInf : kind == 1 ? -3.5 : kind == 2 ? 0.1 : 0.0;
      ub[j] = kind == 2 ? 0.1 : kind == 3 ? kInf : kind == 4 ? 1e7 : 1.0;
    }
    Cut c;
    const int kind = pick(4);  // 0: ascending; 1: mixed; 2: some columns twice; 3: some three times or more
    const int len = pick(20) == 0 ? 0 : 1 + pick(std::min(n, 200));
    std::vector<int> cols;
    for (int k = 0; k < len; ++k) cols.push_back(pick(n));
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    const size_t distinct = cols.size();
    for (size_t k = 0; k < distinct; ++k) {
      for (int more = 1; more < kind && pick(4) == 0; ++more) cols.push_back(cols[k]);
    }
    if (kind == 3 && distinct > 0) cols.push_back(cols[0]), cols.push_back(cols[0]);
    if (kind > 0) std::shuffle(cols.begin(), cols.end(), rng);
    const double scale = std::pow(10.0, 8.0 * U(rng) - 4.0);
    const int vkind = pick(3);  // 0: of one size; 1: with zeros and small ones; 2: with those at the threshold
    for (size_t k = 0; k < cols.size(); ++k) {
      double v = (pick(2) ? 1.0 : -1.0) * (vkind == 2 ? 1.0 : 0.1 + U(rng));
      if (vkind == 1 && pick(6) == 0) v = pick(2) ? 0.0 : pick(2) ? 1e-7 * v : -0.0;
      if (vkind == 2 && pick(4) == 0) v *= 1e-6 * (1.0 + (pick(5) - 2) * 4e-7);
      c.idx.push_back(static_cast<Index>(cols[k])), c.val.push_back(scale * v);
    }
    if (pick(40) == 0 && !c.val.empty()) c.val[pick(static_cast<int>(c.val.size()))] = pick(2) ? nan : -kInf;
    c.rhs = pick(60) == 0 ? (pick(2) ? kInf : nan) : pick(60) == 0 ? 1e13 * scale : scale * (U(rng) * 20.0 - 10.0);
    c.tol = pick(2) ? 0.0 : scale * 1e-6 * U(rng);
    const Index max_nnz = static_cast<Index>(pick(3) ? 1000 : std::max(0, static_cast<int>(distinct) - pick(6)));
    bool infinite_bound = false, bad = !std::isfinite(c.rhs);
    for (size_t k = 0; k < c.idx.size(); ++k) {
      infinite_bound = infinite_bound || !is_finite(lb[c.idx[k]]) || !is_finite(ub[c.idx[k]]);
      bad = bad || !std::isfinite(c.val[k]);
    }
    Cut d[2] = {c, c};
    bool got[2];
    for (int mode = 0; mode < 2; ++mode) {
      const CutJudgeScope judge(mode);
      got[mode] = clean_cut(d[mode], lb, ub, max_nnz);
    }
    bool same = got[0] == got[1];
    if (got[0]) {  // what a refused cut holds is not read
      same = same && d[0].idx == d[1].idx && same_bits(d[0].val, d[1].val) && same_bits(d[0].rhs, d[1].rhs) &&
             same_bits(d[0].tol, d[1].tol);
    }
    if (!same) {
      if (ndiff++ == 0) std::printf("  cut %d differs: kind %d, %zu entries, taken %d / %d\n", t, kind, cols.size(), got[0], got[1]);
      continue;
    }
    (got[1] ? taken : refused)[kind] += 1;
    empty += cols.empty(), non_finite += bad;
    CHECK(!got[1] || (!bad && !cols.empty() && static_cast<Index>(d[1].idx.size()) <= max_nnz));
    if (!got[1] && !bad && !cols.empty() && std::abs(c.rhs) < 1e6 * scale) {
      dense += static_cast<Index>(distinct) > max_nnz;
      unbounded += static_cast<Index>(distinct) <= max_nnz && infinite_bound && vkind == 1;
    }
    const CutJudgeScope judge(2);
    CHECK(clean_cut(c, lb, ub, max_nnz) == got[0]);
  }
  std::printf("  cleaned cuts, taken / refused: ascending %d / %d, mixed %d / %d, twice %d / %d, three times %d / %d;\n"
              "  refused: %d too dense, %d small at an infinite bound; %d not finite, %d empty\n",
              taken[0], refused[0], taken[1], refused[1], taken[2], refused[2], taken[3], refused[3], dense, unbounded,
              non_finite, empty);
  CHECK_EQ(ndiff, 0);
  for (int k = 0; k < 4; ++k) CHECK(taken[k] > 100 && refused[k] > 100);
  CHECK(dense > 100);
  CHECK(unbounded > 20);
  CHECK(non_finite > 100);
  CHECK(empty > 100);
  // Two columns for a limit of one, the second just below the size at which it is removed: the old test before the sort
  // counts it as staying, so both refuse; at a limit of two both take the cut with one column.
  for (int mode = 0; mode < 3; ++mode) {
    const CutJudgeScope judge(mode);
    for (const bool ascending : {true, false}) {
      Cut c;
      c.idx = ascending ? std::vector<Index>{0, 1} : std::vector<Index>{1, 0};
      c.val = ascending ? std::vector<double>{1.0, 1e-6 * (1.0 - 5e-7)} : std::vector<double>{1e-6 * (1.0 - 5e-7), 1.0};
      c.rhs = 1.0;
      Cut d = c;
      const std::vector<double> lb(2, 0.0), ub(2, 1.0);
      CHECK(!clean_cut(c, lb, ub, 1));
      CHECK(clean_cut(d, lb, ub, 2));
      CHECK_EQ(static_cast<int>(d.idx.size()), 1);
    }
  }
}

TEST(cuts_aggregated_knapsack_cover) {
  // Demand 7 at a node fed by three arcs of capacity 4 (x_a <= 4 y_a, cost y_a): the balance row with
  // the VUBs substituted is the knapsack 4 y1 + 4 y2 + 4 y3 >= 7, whose cover cut y1 + y2 + y3 >= 2
  // closes the LP bound 1.75 -> 2.
  ModelBuilder b;
  std::vector<Index> x, y;
  for (int a = 0; a < 3; ++a) x.push_back(b.add_col("x" + std::to_string(a), 0.0, 0, kInf));
  for (int a = 0; a < 3; ++a) y.push_back(b.add_col("y" + std::to_string(a), 1.0, 0, 1, VarType::Binary));
  const Index r = b.add_row("bal", 7.0, 7.0);
  for (int a = 0; a < 3; ++a) {
    b.add_coef(r, x[a], 1.0);
    const Index v = b.add_row("vub" + std::to_string(a), -kInf, 0.0);
    b.add_coef(v, x[a], 1.0), b.add_coef(v, y[a], -4.0);
  }
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopStats st = cut_loop(p, lp, only(false, false, true), log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, 1.75, 1e-9);
  CHECK_NEAR(st.bound_after, 2.0, 1e-6);
  bool aggcover = false;
  for (const Cut& c : cuts) {
    aggcover = aggcover || std::string(c.origin) == "aggcover";
    CHECK(cut_max_violation(p, c) <= 1e-9);
  }
  CHECK(aggcover);
}

TEST(cuts_aggregated_knapsack_cover_tiny_coefficient) {
  // min -b1 - b2 + 0.1 w  s.t.  b1 + b2 - 1e-9 z <= 1.6, z <= 1e9 w, z integer in [0, 1e9]: the optimum is
  // b1 = b2 = w = 1, z = 1e9 (-1.9). The aggregated knapsack dropped -1e-9 z without moving the capacity by its bound
  // (a whole unit at 1e9): b1 + b2 <= 1.6 gave the cover b1 + b2 <= 1, which cuts the optimum off (T-0109's aggcov1;
  // since v0.5.0). aggcov2 ties w to a market split, so that only the search can find the optimum: without presolve,
  // default settings, -1 (T-0101).
  for (const bool split : {false, true}) {
    ModelBuilder b;
    const Index b1 = b.add_col("b1", -1.0, 0, 1, VarType::Binary), b2 = b.add_col("b2", -1.0, 0, 1, VarType::Binary);
    const Index w = b.add_col("w", 0.1, 0, 1, VarType::Binary), z = b.add_col("z", 0.0, 0, 1e9, VarType::Integer);
    const Index r = b.add_row("r", -kInf, 1.6), v = b.add_row("v", -kInf, 0.0);
    b.add_coef(r, b1, 1.0), b.add_coef(r, b2, 1.0), b.add_coef(r, z, -1e-9);
    b.add_coef(v, z, 1.0), b.add_coef(v, w, -1e9);
    if (!split) {
      MipProblem p = make_problem(b.build());
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      cut_loop(p, lp, only(false, false, true), log, timer, kInf, &cuts);
      const std::vector<double> opt = {1, 1, 1, 1e9};
      for (const Cut& c : cuts) {
        double lhs = 0.0;
        for (size_t k = 0; k < c.idx.size(); ++k) lhs += c.val[k] * opt[c.idx[k]];
        if (!CHECK(lhs <= c.rhs + 1e-6)) std::fprintf(stderr, "  %s cut violated by the optimum (%g)\n", c.origin, lhs - c.rhs);
      }
      continue;
    }
    // T-0109's market split: sum_k m_k u_k = (590, 922, 837) w over 24 binaries (solutions exist, hard to find).
    static const double m[24][3] = {{51, 25, 23}, {29, 38, 84}, {60, 90, 83}, {93, 90, 91}, {16, 84, 34}, {19, 17, 57},
                                    {78, 83, 22}, {22, 84, 80}, {56, 60, 18}, {84, 16, 82}, {17, 38, 17}, {74, 15, 89},
                                    {37, 81, 36}, {14, 27, 73}, {21, 47, 97}, {65, 63, 78}, {63, 28, 64}, {18, 79, 50},
                                    {40, 25, 69}, {21, 83, 84}, {80, 49, 68}, {64, 81, 56}, {17, 97, 48}, {82, 33, 41}};
    Index row[3];
    for (int t = 0; t < 3; ++t) row[t] = b.add_row("m" + std::to_string(t), 0.0, 0.0);
    b.add_coef(row[0], w, -590), b.add_coef(row[1], w, -922), b.add_coef(row[2], w, -837);
    for (int k = 0; k < 24; ++k) {
      const Index u = b.add_col("u" + std::to_string(k), 0.0, 0, 1, VarType::Binary);
      for (int t = 0; t < 3; ++t) b.add_coef(row[t], u, m[k][t]);
    }
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.presolve = false;
    const SolveResult res = solve(b.build(), params);
    CHECK(res.status == Status::Optimal);
    CHECK_NEAR(res.objective, -1.9, 1e-6);
  }
}

TEST(cuts_degenerate_bin_packing) {
  // Identical bins k (capacity 10): 6 a_k + 5 b_k <= 10 y_k, a_k <= 1, b_k <= 2, demands
  // sum a = 3, sum b = 2. LP 2.8 = 28 / 10 with every bin interchangeable (dual degenerate);
  // the optimum is 4. With the default loop policy (stall rule, slack removal, re-added
  // dropped cuts) the bound must move and every cut, re-added ones included, stay valid.
  const int bins = 4;
  ModelBuilder b;
  std::vector<Index> a, bb, y;
  for (int k = 0; k < bins; ++k) {
    a.push_back(b.add_col("a" + std::to_string(k), 0.0, 0, 1, VarType::Integer));
    bb.push_back(b.add_col("b" + std::to_string(k), 0.0, 0, 2, VarType::Integer));
    y.push_back(b.add_col("y" + std::to_string(k), 1.0, 0, 1, VarType::Binary));
    Index r = b.add_row("cap", -kInf, 0.0);
    b.add_coef(r, a[k], 6.0), b.add_coef(r, bb[k], 5.0), b.add_coef(r, y[k], -10.0);
  }
  Index da = b.add_row("da", 3.0, 3.0), db = b.add_row("db", 2.0, 2.0);
  for (int k = 0; k < bins; ++k) b.add_coef(da, a[k], 1.0), b.add_coef(db, bb[k], 1.0);
  MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  Logger log(0);
  Timer timer;
  std::vector<Cut> cuts;
  CutLoopOptions opt;
  CutLoopStats st = cut_loop(p, lp, opt, log, timer, kInf, &cuts);
  CHECK_NEAR(st.bound_before, 2.8, 1e-9);
  CHECK(st.bound_after > 2.8 + 1e-3);
  CHECK(st.bound_after <= 4.0 + 1e-6);
  REQUIRE(!cuts.empty());
  // Pure integer: check each cut against every feasible point directly.
  int invalid = 0;
  enumerate_ints(p, [&](const std::vector<double>& x) {
    if (p.max_violation(x) > 1e-9) return;
    for (const Cut& c : cuts) invalid += c.activity(x.data()) > c.rhs + 1e-9;
  });
  CHECK(invalid == 0);
}

TEST(cuts_row_aging_keeps_validity) {
  // CutLoopOptions::cut_age: slack cut rows stay for a few re-solves; at the end every cut row
  // with a basic logical leaves. Random pure integer models: all cuts valid, the bound at most the
  // optimum, and only rows with nonbasic logicals left.
  std::mt19937 rng(43);
  int checked = 0;
  for (int t = 0; t < iters(60); ++t) {
    Model m = random_mip(rng, false);
    MipProblem p = make_problem(m);
    const double opt = enumerate_optimum(p);
    if (opt == kInf) continue;
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Logger log(0);
    Timer timer;
    std::vector<Cut> cuts;
    CutLoopOptions o;
    o.cut_age = 3;
    CutLoopStats st = cut_loop(p, lp, o, log, timer, kInf, &cuts);
    if (st.rounds == 0) continue;
    CHECK(st.bound_after <= opt + 1e-6 * std::max(1.0, std::abs(opt)));
    for (Index i = p.num_rows(); i < lp.num_rows(); ++i) CHECK(!lp.row_is_basic(i));
    int invalid = 0;
    enumerate_ints(p, [&](const std::vector<double>& x) {
      if (p.max_violation(x) > 1e-9) return;
      for (const Cut& c : cuts) invalid += c.activity(x.data()) > c.rhs + 1e-9;
    });
    CHECK(invalid == 0);
    ++checked;
  }
  CHECK(checked > 5);
}

TEST(cuts_cheap_gap_stops_cheap_rounds) {
  // CutLoopOptions::cheap_gap (MILP_CHEAP_GAP, T-0278): the rounds after max_rounds stop once the last
  // cheap_gap_rounds rounds gained less than cheap_gap x (cutoff - bound). Without a cutoff the loop is unchanged;
  // a share of 1 against a far cutoff leaves no cheap round; the integer step exception never stops earlier.
  std::mt19937 rng(47);
  int checked = 0;
  for (int t = 0; t < iters(120); ++t) {
    Model m = random_mip(rng, t % 2 == 1, true);
    MipProblem p = make_problem(m);
    auto rounds = [&](double share, double cutoff, bool integral) {
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      CutLoopOptions o;
      o.max_rounds = 1;
      o.max_rounds_cheap = 30;
      o.cheap_gap = share;
      o.cheap_gap_rounds = 1;
      o.obj_integral = integral;
      if (share > 0.0) o.cheap_gap_cutoff_fn = [cutoff] { return cutoff; };
      return cut_loop(p, lp, o, log, timer, kInf).rounds;
    };
    const int off = rounds(0.0, kInf, false);
    if (off <= 1) continue;
    CHECK(rounds(1.0, kInf, false) == off);
    CHECK(rounds(1.0, 1e9, false) == 1);
    const int plain = rounds(0.5, 1e3, false);
    CHECK(plain >= 1 && plain <= off);
    CHECK(rounds(0.5, 1e3, true) >= plain);
    ++checked;
  }
  CHECK(checked > 3);
}

TEST(cuts_end_to_end_matches_enumeration) {
  std::mt19937 rng(37);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  int solved = 0;
  for (int t = 0; t < iters(500); ++t) {
    Model m = t % 7 == 6 ? random_mcnd(rng) : t % 3 == 2 ? random_fcnf(rng) : random_mip(rng, t % 2 == 1);
    MipProblem p = make_problem(m);
    const double opt = enumerate_optimum(p);  // internal min sense
    SolveResult r = solve(m, params);
    if (opt == kInf) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    REQUIRE(r.status == Status::Optimal);
    const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    CHECK_NEAR(sense * r.objective, opt, 1e-6 * std::max(1.0, std::abs(opt)));
    ++solved;
  }
  std::printf("  end to end: %d feasible instances solved\n", solved);
  CHECK(solved > 100);
}

namespace {

void set_no_cuts(bool on) {
#ifdef _WIN32
  _putenv_s("MILP_NO_CUTS", on ? "1" : "");
#else
  if (on) setenv("MILP_NO_CUTS", "1", 1);
  else unsetenv("MILP_NO_CUTS");
#endif
}

}  // namespace

TEST(cuts_larger_random_satisfied_by_optimum) {
  // Bigger instances (no enumeration): every cut must hold at the optimum found
  // without cuts, and solving with cuts must give the same objective.
  std::mt19937 rng(41);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 5000;
  int checked = 0, bad = 0;
  for (int t = 0; t < iters(150); ++t) {
    Model m = t % 4 == 3 ? random_fcnf(rng, true) : random_mip(rng, t % 3 != 0, true);
    set_no_cuts(true);
    SolveResult r0 = solve(m, params);
    set_no_cuts(false);
    if (r0.status != Status::Optimal) continue;
    MipProblem p = make_problem(m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Logger log(0);
    Timer timer;
    std::vector<Cut> cuts;
    cut_loop(p, lp, only(true, true, true, true), log, timer, kInf, &cuts);
    for (const Cut& c : cuts) {
      ++checked;
      const double viol = c.activity(r0.x.data()) - c.rhs;
      if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
        ++bad;
        std::fprintf(stderr, "  %s cut violated by optimum: %g\n", c.origin, viol);
      }
    }
    SolveResult r1 = solve(m, params);
    if (r1.status != Status::Optimal) continue;
    if (std::abs(r1.objective - r0.objective) > 1e-6 * std::max(1.0, std::abs(r0.objective))) {
      std::fprintf(stderr, "  instance %d: objective %.12g with cuts, %.12g without\n", t, r1.objective, r0.objective);
      if (const char* f = std::getenv("MILP_TEST_DUMP")) {
        Model mm = m;
        for (size_t i = 0; i < mm.row_names.size(); ++i) mm.row_names[i] = "r" + std::to_string(i);
        write_mps(mm, f + std::to_string(t) + ".mps");
      }
    }
    CHECK_NEAR(r1.objective, r0.objective, 1e-6 * std::max(1.0, std::abs(r0.objective)));
  }
  std::printf("  larger: %d cuts checked against optima, %d violated\n", checked, bad);
  CHECK(checked > 200);
  CHECK_EQ(bad, 0);
}

TEST(cuts_mcf_satisfied_by_optimum) {
  // Larger random network design models: every network cut-set cut holds at the optimum found without
  // cuts, and the solver with cuts finds the same optimum.
  std::mt19937 rng(97);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 1e-9;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 20000;
  int checked = 0, bad = 0, solved = 0;
  for (int t = 0; t < iters(40); ++t) {
    Model m = random_netdesign(rng, t % 2 == 1, true);
    set_no_cuts(true);
    SolveResult r0 = solve(m, params);
    set_no_cuts(false);
    if (r0.status != Status::Optimal) continue;
    ++solved;
    MipProblem p = make_problem(m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Logger log(0);
    Timer timer;
    std::vector<Cut> cuts;
    cut_loop(p, lp, only(false, false, false, false, true), log, timer, kInf, &cuts);
    for (const Cut& c : cuts) {
      ++checked;
      const double viol = c.activity(r0.x.data()) - c.rhs;
      if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
        ++bad;
        std::fprintf(stderr, "  %s cut violated by optimum: %g\n", c.origin, viol);
      }
    }
    SolveResult r1 = solve(m, params);
    if (r1.status != Status::Optimal) continue;
    CHECK_NEAR(r1.objective, r0.objective, 1e-6 * std::max(1.0, std::abs(r0.objective)));
  }
  std::printf("  network design: %d solved, %d mcf cuts checked against optima, %d violated\n", solved, checked, bad);
  CHECK(solved >= 20);
  CHECK(checked > 20);
  CHECK_EQ(bad, 0);
}

TEST(search_implied_integer_objective_bound) {
  // min z with z = c * (y1 + ... + y5) (z continuous), 2 (y1 + ... + y5) >= 3: the LP gives 1.5 c.
  // For c = 1, z is implied integer, so the bound rounds up to the optimum 2 at the root; for
  // c = 0.3 it must not be rounded (optimum 0.6).
  set_no_cuts(true);
  for (double c : {1.0, 0.3}) {
    ModelBuilder b;
    const Index z = b.add_col("z", 1.0, 0.0, 100.0);
    const Index eq = b.add_row("eq", 0.0, 0.0), cover = b.add_row("cover", 3.0, kInf);
    b.add_coef(eq, z, 1.0);
    for (int k = 0; k < 5; ++k) {
      const Index y = b.add_col("y" + std::to_string(k), 0.0, 0, 1, VarType::Binary);
      b.add_coef(eq, y, -c);
      b.add_coef(cover, y, 2.0);
    }
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.presolve = false;
    params.node_limit = 1;
    SolveResult r = solve(b.build(), params);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, 2.0 * c, 1e-6);
    CHECK(r.bound <= 2.0 * c + 1e-6);
    if (c == 1.0) CHECK(r.bound >= 2.0 - 1e-6);
  }
  set_no_cuts(false);
}

namespace {

// Random small model with products of a binary and another column written out by rows (the four McCormick rows of
// w = b y, some left out or weakened), rows over the factors (among them "the binaries of a group sum to 1"), and
// rows with two or three columns around a binary that carry products implicitly. Built around a feasible point.
Model random_product_model(std::mt19937& rng) {
  ModelBuilder b;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int nb = 2 + static_cast<int>(rng() % 2), ny = 1 + static_cast<int>(rng() % 3);
  std::vector<Index> bin, fac;
  std::vector<double> x0, lo, up;
  auto cost = [&] { return static_cast<double>(static_cast<int>(rng() % 21) - 10); };
  const int one = static_cast<int>(rng() % static_cast<unsigned>(nb));
  const bool group = rng() % 2;  // the binaries sum to 1
  for (int k = 0; k < nb; ++k) {
    bin.push_back(b.add_col("b" + std::to_string(k), cost(), 0, 1, VarType::Binary));
    x0.push_back(group ? (k == one ? 1.0 : 0.0) : static_cast<double>(rng() % 2));
    lo.push_back(0.0), up.push_back(1.0);
  }
  for (int k = 0; k < ny; ++k) {
    const bool integer = rng() % 3 == 0;
    const double l = static_cast<double>(static_cast<int>(rng() % 4) - 1);  // -1 .. 2
    const double u = l + 1.0 + static_cast<double>(rng() % 3);
    fac.push_back(b.add_col("y" + std::to_string(k), cost(), l, u, integer ? VarType::Integer : VarType::Continuous));
    x0.push_back(integer ? l + static_cast<double>(rng() % static_cast<unsigned>(u - l + 1)) : l + (u - l) * std::round(U(rng) * 8) / 8.0);
    lo.push_back(l), up.push_back(u);
  }
  auto row = [&](const std::vector<std::pair<Index, double>>& terms, int kind, double slack) {
    double act = 0.0;
    for (auto& [j, v] : terms) act += v * x0[j];
    const Index r = kind == 0 ? b.add_row("r", -kInf, act + slack) : kind == 1 ? b.add_row("r", act - slack, kInf) : b.add_row("r", act, act);
    for (auto& [j, v] : terms) b.add_coef(r, j, v);
  };
  // Products.
  for (int kb = 0; kb < nb; ++kb) {
    for (int ky = 0; ky < ny; ++ky) {
      if (rng() % 4 == 0) continue;
      const Index x = bin[kb], y = fac[ky];
      const double l = lo[y], u = up[y];
      const Index w = b.add_col("w" + std::to_string(kb) + "_" + std::to_string(ky), cost(), std::min(0.0, l), std::max(0.0, u));
      x0.push_back(x0[x] * x0[y]);
      lo.push_back(std::min(0.0, l)), up.push_back(std::max(0.0, u));
      // w <= u x, w >= l x, w <= y - l (1 - x), w >= y - u (1 - x); each sometimes left out, sometimes with a
      // bound weaker than the column's.
      const double uu = u + (rng() % 4 == 0 ? 1.0 : 0.0), ll = l - (rng() % 4 == 0 ? 1.0 : 0.0);
      auto add = [&](std::vector<std::pair<Index, double>> t, double rl, double ru) {
        const Index r = b.add_row("mc", rl, ru);
        for (auto& [j, v] : t) b.add_coef(r, j, v);
      };
      if (rng() % 5) add({{w, 1.0}, {x, -uu}}, -kInf, 0.0);
      if (rng() % 5) add({{w, 1.0}, {x, -ll}}, 0.0, kInf);
      if (rng() % 5) add({{w, 1.0}, {y, -1.0}, {x, -ll}}, -kInf, -ll);
      if (rng() % 5) add({{w, 1.0}, {y, -1.0}, {x, -uu}}, -uu, kInf);
    }
  }
  const Index n = static_cast<Index>(x0.size());
  if (group) {
    std::vector<std::pair<Index, double>> t;
    for (Index j : bin) t.emplace_back(j, 1.0);
    row(t, 2, 0.0);
  }
  // Rows over the binaries with coefficients +-1, tight at the point: literals that exclude each other.
  for (int r = 0; r < static_cast<int>(rng() % 3); ++r) {
    std::vector<std::pair<Index, double>> t;
    for (Index j : bin) {
      if (rng() % 3) t.emplace_back(j, rng() % 2 ? 1.0 : -1.0);
    }
    if (t.size() >= 2) row(t, static_cast<int>(rng() % 2), 0.0);
  }
  // Rows over the factors and the products.
  const int rows = 2 + static_cast<int>(rng() % 4);
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<Index, double>> t;
    const int len = std::min<int>(n, 2 + static_cast<int>(rng() % 3));
    while (static_cast<int>(t.size()) < len) {
      const Index j = static_cast<Index>(rng() % static_cast<unsigned>(n));
      if (std::find_if(t.begin(), t.end(), [&](auto& e) { return e.first == j; }) != t.end()) continue;
      double v = static_cast<double>(1 + rng() % 4) * (rng() % 2 ? 1.0 : -1.0);
      if (rng() % 3 == 0) v += 0.5;
      t.emplace_back(j, v);
    }
    row(t, static_cast<int>(rng() % 3), rng() % 2 ? 0.0 : std::round(U(rng) * 20) / 10.0);
  }
  b.model().sense = rng() % 2 ? ObjSense::Minimize : ObjSense::Maximize;
  return b.build();
}

}  // namespace

// RLT cuts (cuts/rlt.cpp): products found from the rows, row sides times a factor's distance to a bound. Every cut
// must hold for every feasible point; checked at the LP optimum and at random points of the box (the point only
// selects the estimators).
TEST(cuts_rlt_valid) {
  milp_test::ScopedSwitch relations(OnceSwitch::RltCliques, 1.0);
  relations.set(OnceSwitch::RltImplied, 1.0);
  std::mt19937 rng(20261124);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int ncuts = 0, ninvalid = 0, models = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(300, 4)); ++t) {
    MipProblem p = make_problem(random_product_model(rng));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    LpOptions o;
    if (lp.solve(o) != LpStatus::Optimal) continue;
    ++models;
    CutData data;
    data.build(p);
    if (t % 2) data.probe(p, nullptr, 1000000);  // conflicts between literals found by probing
    auto sep = make_rlt_separator();
    for (int pt = 0; pt < 4; ++pt) {
      const double* x = lp.x();
      std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
      if (pt > 0) {
        for (Index j = 0; j < p.num_cols(); ++j) xs[j] = p.col_lb[j] + (p.col_ub[j] - p.col_lb[j]) * U(rng);
      }
      SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, pt};
      std::vector<Cut> cuts;
      sep->separate(ctx, cuts);
      for (Cut& c : cuts) {
        if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
        ++ncuts;
        const double viol = cut_max_violation(p, c);
        if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
          ++ninvalid;
          if (ninvalid <= 5) std::fprintf(stderr, "  invalid %s cut (violation %g, model %d, point %d)\n", c.origin, viol, t, pt);
        }
      }
    }
  }
  std::printf("  RLT: %d models, %d cuts checked, %d invalid\n", models, ncuts, ninvalid);
  CHECK(ncuts > milp_test::sanitized_count(500, 4));
  CHECK_EQ(ninvalid, 0);
}

// RLT cuts on rows with shifted integers (bounds of 1e8 to 1e9, unit width): the constants of the relations cancel and
// are divided by a small determinant, so plain doubles move a cut by far more than the pool's margin (T-0635: search
// fuzz, planted optima cut off by up to 1.7e-4; the first model is its case implied 6350003 #6095). Each row holds
// exactly at a planted point, so each cleaned cut must too: no tolerance, the activity summed with error-free
// transformations.
TEST(cuts_rlt_shifted_rows_exact) {
  milp_test::ScopedSwitch relations(OnceSwitch::RltCliques, 1.0);  // as in cuts_rlt_valid
  relations.set(OnceSwitch::RltImplied, 1.0);
  // rhs - a x, right to about 1e-30 of the terms.
  auto slack = [](const std::vector<std::pair<Index, double>>& t, const std::vector<double>& x, double rhs) {
    double hi = 0.0, lo = 0.0, sum = 0.0, r_hi, r_lo;
    for (auto& [j, v] : t) exact::dot2_add(hi, lo, v, x[j]), sum += std::abs(v * x[j]);
    exact::dot2_finish(rhs, hi, lo, sum, static_cast<double>(t.size()), r_hi, r_lo);
    return r_hi;
  };
  std::mt19937 rng(20261218);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int models = 0, ncuts = 0, ninvalid = 0, over = 0;
  double worst = 0.0;
  for (int t = 0; t < iters(milp_test::sanitized_count(3000, 100)); ++t) {
    ModelBuilder b;
    std::vector<double> x0;
    if (t == 0) {
      const Index y0 = b.add_col("y0", 0.23109032455188327, 0.0, 1.0, VarType::Binary);
      const Index y1 = b.add_col("y1", 0.10281132339277228, 0.0, 1.0, VarType::Binary);
      const Index v0 = b.add_col("v0", 3.0, -141462914.0, -141462912.0, VarType::Integer);
      const Index v1 = b.add_col("v1", 3.0, 0.0, 3.0, VarType::Integer);
      const Index c0 = b.add_col("x0", -6.002718676511472, 0.0, 6.628796829803462);
      const Index c1 = b.add_col("x1", -9.661770163282029, 0.0, 53.23521129626299);
      const Index cov = b.add_row("cov", -141462912.0, kInf);
      const Index im0 = b.add_row("im0", -kInf, 0.037157356131625116), im1 = b.add_row("im1", -kInf, 1131703304.0275323);
      b.add_coef(cov, v0, 1.0), b.add_coef(cov, v1, 1.0);
      b.add_coef(im0, y1, -0.036151430036370086), b.add_coef(im0, v1, 4.0), b.add_coef(im0, c0, 0.007645668543636197);
      b.add_coef(im1, y0, -0.06690549218824961), b.add_coef(im1, v0, -8.0), b.add_coef(im1, c1, 0.0020227986225666416);
      x0 = {0.0, 1.0, -141462912.0, 0.0, 6.628796829803462, 53.23521129626299};
    } else {
      const int nb = 1 + static_cast<int>(rng() % 2), nv = 1 + static_cast<int>(rng() % 2), nc = 1 + static_cast<int>(rng() % 2);
      std::vector<Index> bin, shifted, cont;
      auto cost = [&] { return std::round((U(rng) * 2.0 - 1.0) * 100.0) / 10.0; };
      for (int k = 0; k < nb; ++k) bin.push_back(b.add_col("y", cost(), 0.0, 1.0, VarType::Binary)), x0.push_back(static_cast<double>(rng() % 2));
      for (int k = 0; k < nv; ++k) {
        const double l = std::round((U(rng) * 2.0 - 1.0) * (rng() % 2 ? 1e9 : 1e8)), w = 1.0 + static_cast<double>(rng() % 2);
        shifted.push_back(b.add_col("v", cost(), l, l + w, VarType::Integer));
        x0.push_back(l + static_cast<double>(rng() % static_cast<unsigned>(w + 1.0)));
      }
      for (int k = 0; k < nc; ++k) {
        const double u = U(rng) * 60.0;
        cont.push_back(b.add_col("x", cost(), 0.0, u)), x0.push_back(rng() % 2 ? u : u * U(rng));
      }
      const int rows = 2 + static_cast<int>(rng() % 3);
      for (int r = 0; r < rows; ++r) {
        auto sign = [&] { return rng() % 2 ? 1.0 : -1.0; };
        std::vector<std::pair<Index, double>> row;
        if (rng() % 4) row.emplace_back(bin[rng() % bin.size()], sign() * U(rng) * (rng() % 2 ? 0.1 : 5.0));
        row.emplace_back(shifted[rng() % shifted.size()], sign() * static_cast<double>(1 + rng() % 8) * (rng() % 4 ? 1.0 : U(rng)));
        row.emplace_back(cont[rng() % cont.size()], sign() * U(rng) * (rng() % 2 ? 0.01 : 3.0));
        double rhs = 0.0;
        for (auto& [j, v] : row) rhs += v * x0[j];
        while (slack(row, x0, rhs) < 0.0) rhs = std::nextafter(rhs, kInf);
        const bool flip = rng() % 2;  // the same row as >=
        const Index i = flip ? b.add_row("r", -rhs, kInf) : b.add_row("r", -kInf, rhs);
        for (auto& [j, v] : row) b.add_coef(i, j, flip ? -v : v);
      }
    }
    const MipProblem p = make_problem(b.build());
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    LpOptions o;
    if (lp.solve(o) != LpStatus::Optimal) continue;
    ++models;
    CutData data;
    data.build(p);
    auto sep = make_rlt_separator();
    for (int pt = 0; pt < 3; ++pt) {
      const double* x = lp.x();
      std::vector<double> xs(x, x + p.num_cols() + lp.num_rows());
      if (pt > 0) {
        for (Index j = 0; j < p.num_cols(); ++j) xs[j] = p.col_lb[j] + (p.col_ub[j] - p.col_lb[j]) * U(rng);
      }
      SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, pt};
      std::vector<Cut> cuts;
      sep->separate(ctx, cuts);
      for (Cut& c : cuts) {
        if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
        ++ncuts;
        std::vector<std::pair<Index, double>> row;
        for (size_t k = 0; k < c.idx.size(); ++k) row.emplace_back(c.idx[k], c.val[k]);
        const double s = slack(row, x0, c.rhs);
        if (s < 0.0) ++ninvalid, worst = std::max(worst, -s);
        over += s < -1e-6;
      }
    }
  }
  std::printf("  RLT on shifted rows: %d models, %d cuts checked, %d cut off the planted point (%d by more than 1e-6, worst %g)\n",
              models, ncuts, ninvalid, over, worst);
  CHECK(ncuts > 0);
  CHECK_EQ(ninvalid, 0);
}

// The RLT stage (CutLoopOptions::rlt_stage, MILP_RLT=3, T-0635). Undone (a share of the gap that no stage closes):
// the LP, the dropped cuts, the statistics and the thread's work count are those of the loop without it, bit for bit,
// and the next solves take the same path. Kept (any gain): the rows it adds hold for every feasible point.
// With a budget (rlt_budget, MILP_RLT=4, T-0680): a probe without the sign, stopped at its budget or not, leaves no
// trace either, and a stage it lets through is the one without a budget, bit for bit.
TEST(cuts_rlt_stage_undone_exactly_and_valid) {
  std::mt19937 rng(20261217);
  Logger log(0);
  struct Run {
    DualSimplex lp;
    std::vector<Cut> cuts, dropped;
    CutLoopStats st;
    long long work = 0;
  };
  auto run = [&](const MipProblem& p, bool full, bool stage, double gain, double budget, Run& r) {
    r.lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    // Few rounds, or one of implied bound and zero-half cuts only: that leaves something to the stage.
    CutLoopOptions o = full ? only(true, true, true, true) : only(false, false, false);
    o.max_rounds = full ? 3 : 1, o.max_rounds_cheap = 0;
    o.rlt_stage = stage, o.rlt_gain = gain, o.rlt_budget = budget;
    if (gain == 0.0) o.rlt_row_share = 0.0;  // kept whatever the rows
    // A far cutoff that only the stage reads: without one its share is that of the loop's gain, and of a loop that
    // gained nothing any gain keeps the stage.
    if (gain > 1.0) o.rlt_cutoff_fn = [] { return 1e7; };
    Timer timer;
    const long long w0 = work::now();
    r.st = cut_loop(p, r.lp, o, log, timer, kInf, &r.cuts, nullptr, &r.dropped);
    r.work = work::now() - w0;
  };
  auto same_cut = [](const Cut& a, const Cut& b) { return a.idx == b.idx && a.val == b.val && a.rhs == b.rhs; };
  const RltStageCounts c0 = rlt_stage_counts();
  int models = 0, tried = 0, kept = 0, ncuts = 0, ninvalid = 0, differ = 0, let_through = 0, other = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(300, 4)); ++t) {
    const MipProblem p = make_problem(random_product_model(rng));
    const bool full = t % 2 == 0;
    Run off, undone, on, on_budget;
    run(p, full, false, 0.0, 0.0, off);
    if (off.lp.num_rows() == 0 || !std::isfinite(off.st.bound_after)) continue;
    ++models;
    // No budget, one that ends within the probe's first round, and one that does not end it (these models' loops are small).
    run(p, full, true, 1e30, t % 3 == 0 ? 0.0 : t % 3 == 1 ? 0.5 : 1e6, undone);
    tried += undone.cuts.size() > off.cuts.size();  // the stage added cuts to its copy
    auto same = [&] {
      const DualSimplex &a = off.lp, &b = undone.lp;
      if (a.num_rows() != b.num_rows() || a.work() != b.work() || off.work != undone.work) return false;
      if (off.st.rounds != undone.st.rounds || off.st.cuts_added != undone.st.cuts_added) return false;
      if (off.st.bound_after != undone.st.bound_after || off.st.resolve_iterations != undone.st.resolve_iterations) return false;
      if (a.get_basis().status != b.get_basis().status || a.col_values() != b.col_values()) return false;
      if (off.dropped.size() != undone.dropped.size()) return false;
      for (size_t k = 0; k < off.dropped.size(); ++k) {
        if (!same_cut(off.dropped[k], undone.dropped[k])) return false;
      }
      return true;
    };
    bool ok = same();
    // Both go on alike: each integer column's bounds halved in turn, then solved.
    for (Index j = 0; ok && j < p.num_cols(); ++j) {
      if (p.col_ub[j] - p.col_lb[j] < 1.0) continue;
      const double mid = std::floor(0.5 * (p.col_lb[j] + p.col_ub[j]));
      LpOptions lo;
      LpStatus sa, sb;
      off.lp.set_col_bounds(j, p.col_lb[j], mid), undone.lp.set_col_bounds(j, p.col_lb[j], mid);
      sa = off.lp.solve(lo), sb = undone.lp.solve(lo);
      ok = sa == sb && off.lp.work() == undone.lp.work() && off.lp.col_values() == undone.lp.col_values();
      off.lp.set_col_bounds(j, p.col_lb[j], p.col_ub[j]), undone.lp.set_col_bounds(j, p.col_lb[j], p.col_ub[j]);
    }
    if (!ok) {
      ++differ;
      if (differ <= 5) {
        std::fprintf(stderr,
                     "  undone stage left a trace (model %d): rows %d/%d, LP work %lld/%lld, work %lld/%lld, rounds %d/%d, "
                     "bound %.17g/%.17g, dropped %zu/%zu, same basis %d, same point %d\n",
                     t, off.lp.num_rows(), undone.lp.num_rows(), off.lp.work(), undone.lp.work(), off.work, undone.work,
                     off.st.rounds, undone.st.rounds, off.st.bound_after, undone.st.bound_after, off.dropped.size(),
                     undone.dropped.size(), off.lp.get_basis().status == undone.lp.get_basis().status,
                     off.lp.col_values() == undone.lp.col_values());
      }
    }
    run(p, full, true, 0.0, 0.0, on);
    kept += on.st.rounds > off.st.rounds;
    run(p, full, true, 0.0, 1e6, on_budget);
    if (on_budget.st.rounds > off.st.rounds) {
      ++let_through;
      const DualSimplex &a = on.lp, &b = on_budget.lp;
      if (on.st.rounds != on_budget.st.rounds || on.st.bound_after != on_budget.st.bound_after || a.num_rows() != b.num_rows() ||
          a.work() != b.work() || a.get_basis().status != b.get_basis().status || a.col_values() != b.col_values() ||
          on.work >= on_budget.work) {
        ++other;
      }
    }
    for (size_t k = off.cuts.size(); k < on.cuts.size(); ++k) {
      const Cut& c = on.cuts[k];
      ++ncuts;
      const double viol = cut_max_violation(p, c);
      if (viol > 1e-6 * std::max(1.0, std::abs(c.rhs))) {
        ++ninvalid;
        if (ninvalid <= 5) std::fprintf(stderr, "  invalid %s cut (violation %g, model %d)\n", c.origin, viol, t);
      }
    }
    if (on.st.rounds > off.st.rounds) CHECK(on.st.bound_after > off.st.bound_after);
  }
  std::printf("  RLT stage: %d models, cuts added on %d, kept on %d, %d cuts checked, %d invalid, %d undone with a trace\n",
              models, tried, kept, ncuts, ninvalid, differ);
  const RltStageCounts c1 = rlt_stage_counts();
  std::printf("  with a budget: %d kept, %d of them not as without; %lld probes let through, %lld of these stages undone\n",
              let_through, other, c1.extended - c0.extended, c1.in_vain - c0.in_vain);
  CHECK(tried > 0);
  CHECK(kept > 0);
  CHECK_EQ(ninvalid, 0);
  CHECK_EQ(differ, 0);
  CHECK(let_through > 0);
  CHECK_EQ(other, 0);
  CHECK(c1.extended - c0.extended >= let_through);
}

namespace {

// Random small model for the one-sided implied-integer rule: binaries and a general integer, continuous z with
// integral bounds that rows bound from one side by integer expressions (some rows with a fractional
// coefficient or another continuous column, where the rule must not apply), rows that bound z from the other
// side with fractional data and other continuous columns, and costs of either sign.
Model random_one_sided_model(std::mt19937& rng) {
  ModelBuilder b;
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  std::vector<Index> ints, zs, ys;
  for (int k = uni(2, 3); k > 0; --k) ints.push_back(b.add_col("b", uni(-4, 4), 0, 1, VarType::Binary));
  if (uni(0, 1)) ints.push_back(b.add_col("g", uni(-3, 3), 0, 2, VarType::Integer));
  for (int k = uni(1, 2); k > 0; --k) {
    const double c = uni(0, 3) == 0 ? 0.0 : static_cast<double>(uni(-3, 3)) + (uni(0, 4) == 0 ? 0.5 : 0.0);
    zs.push_back(b.add_col("z", c, uni(0, 1) ? 0.0 : -1.0, 2.0));
  }
  for (int k = uni(0, 2); k > 0; --k) ys.push_back(b.add_col("y", uni(-3, 3) + 0.5, 0.0, 2.5));
  auto pick = [&](const std::vector<Index>& v) { return v[static_cast<size_t>(uni(0, static_cast<int>(v.size()) - 1))]; };
  // Rows bounding a z by integers: z >= sum a x - c or z <= sum a x + c.
  for (Index z : zs) {
    for (int r = uni(1, 2); r > 0; --r) {
      const bool lower = uni(0, 2) != 0;
      const Index row = lower ? b.add_row("def", static_cast<double>(-uni(0, 2)), kInf) : b.add_row("def", -kInf, static_cast<double>(uni(0, 3)));
      b.add_coef(row, z, 1.0);
      for (int t = uni(1, 2); t > 0; --t) {
        double a = static_cast<double>(uni(1, 2)) * (lower ? -1.0 : (uni(0, 1) ? 1.0 : -1.0));
        if (uni(0, 9) == 0) a += 0.5;  // not integral: the rule must not use this row
        b.add_coef(row, pick(ints), a);
      }
      if (zs.size() > 1 && uni(0, 4) == 0) b.add_coef(row, zs[0] == z ? zs[1] : zs[0], lower ? -1.0 : 1.0);
      if (!ys.empty() && uni(0, 9) == 0) b.add_coef(row, pick(ys), 1.0);  // a continuous column: no rule
    }
  }
  // Rows with fractional data over z, y and the integers.
  for (int r = uni(1, 3); r > 0; --r) {
    const int kind = uni(0, 2);
    const double side = uni(1, 5) + 0.5;
    const Index row = kind == 0 ? b.add_row("cap", -kInf, side) : kind == 1 ? b.add_row("cov", -side / 2.0, kInf) : b.add_row("rng", -side, side);
    for (Index z : zs) {
      if (uni(0, 2)) b.add_coef(row, z, (uni(0, 1) ? 1.0 : -1.0) * (uni(1, 2) + (uni(0, 1) ? 0.5 : 0.0)));
    }
    for (Index y : ys) {
      if (uni(0, 1)) b.add_coef(row, y, uni(0, 1) ? 1.5 : -1.0);
    }
    if (uni(0, 1)) b.add_coef(row, pick(ints), static_cast<double>(uni(-2, 2)) + 0.5);
  }
  b.model().sense = uni(0, 1) ? ObjSense::Minimize : ObjSense::Maximize;
  return b.build();
}

}  // namespace

// The one-sided implied-integer rule (presolve/implied_int.hpp): declaring the flagged columns integer must not
// change the optimal value. Both optima by enumeration of the integers with an LP for the rest.
TEST(implied_integers_one_sided_keeps_optimum) {
  std::mt19937 rng(20261125);
  int flagged = 0, models = 0, with_flag = 0, bad = 0;
  for (int t = 0; t < iters(600); ++t) {
    MipProblem p = make_problem(random_one_sided_model(rng));
    const std::vector<char> two = detect_implied_integers(p, true, 1e-9, nullptr, 0);
    const std::vector<char> one = detect_implied_integers(p, true, 1e-9, nullptr, 1);
    int k = 0;
    for (Index j = 0; j < p.num_cols(); ++j) {
      CHECK(!two[j] || one[j]);  // the one-sided rule only adds
      k += one[j] && !two[j];
    }
    const double opt = enumerate_optimum(p);
    if (opt == kInf || opt == -kInf) continue;
    ++models;
    if (k == 0) continue;
    ++with_flag, flagged += k;
    MipProblem q = p;
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (one[j]) q.is_int[j] = 1;
    }
    const double opt_int = enumerate_optimum(q);
    if (!(std::abs(opt_int - opt) <= 1e-7 * std::max(1.0, std::abs(opt)))) {
      if (++bad <= 5) std::fprintf(stderr, "  model %d: optimum %.9g, with the flagged columns integer %.9g\n", t, opt, opt_int);
    }
  }
  std::printf("  one-sided implied integers: %d feasible models, %d with new flags (%d columns), %d changed optima\n", models,
              with_flag, flagged, bad);
  CHECK(with_flag > 60);
  CHECK_EQ(bad, 0);
}

namespace {

// Lot sizing: items with stocks over T periods, production x_t <= cap y_t (y binary), balances
// s_t-1 + x_t - s_t = d_t (or >= d_t), optionally a second level (the component's balance has the end item's
// production as its demand) and a shared capacity row per period.
Model random_lot_sizing(std::mt19937& rng) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  ModelBuilder b;
  const int T = 3 + static_cast<int>(rng() % 3);
  const int items = 1 + static_cast<int>(rng() % 2);
  const bool two_level = items == 2 && rng() % 2 == 0;
  std::vector<std::vector<Index>> x(items), y(items), s(items);
  for (int i = 0; i < items; ++i) {
    const double cap = rng() % 3 == 0 ? 6.0 + std::floor(10.0 * U(rng)) : 100.0;
    for (int t = 0; t < T; ++t) {
      x[i].push_back(b.add_col("x" + std::to_string(i) + "_" + std::to_string(t), std::floor(3.0 * U(rng)), 0.0, kInf));
      y[i].push_back(b.add_col("y" + std::to_string(i) + "_" + std::to_string(t), 5.0 + std::floor(20.0 * U(rng)), 0.0, 1.0, VarType::Binary));
      s[i].push_back(b.add_col("s" + std::to_string(i) + "_" + std::to_string(t), 1.0 + std::floor(2.0 * U(rng)), 0.0, kInf));
      const Index vub = b.add_row("vub" + std::to_string(i) + "_" + std::to_string(t), -kInf, 0.0);
      b.add_coef(vub, x[i][t], 1.0), b.add_coef(vub, y[i][t], -cap);
    }
  }
  for (int i = 0; i < items; ++i) {
    for (int t = 0; t < T; ++t) {
      const bool comp = two_level && i == 1;
      const double d = comp ? 0.0 : std::floor(6.0 * U(rng));
      const Index r = b.add_row("bal" + std::to_string(i) + "_" + std::to_string(t), d, rng() % 4 == 0 ? kInf : d);
      if (t > 0) b.add_coef(r, s[i][t - 1], 1.0);
      b.add_coef(r, x[i][t], 1.0), b.add_coef(r, s[i][t], -1.0);
      if (comp) b.add_coef(r, x[0][t], -1.0);
    }
  }
  if (items == 2 && rng() % 2 == 0) {
    for (int t = 0; t < T; ++t) {
      const Index r = b.add_row("cap" + std::to_string(t), -kInf, 8.0 + std::floor(8.0 * U(rng)));
      for (int i = 0; i < items; ++i) b.add_coef(r, x[i][t], 1.0), b.add_coef(r, y[i][t], 1.0 + std::floor(2.0 * U(rng)));
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

}  // namespace

// MILP_MIR_CUTROWS: cut rows of the LP as start rows and as rows added to an aggregation, at nodes too, each path
// with the short cut rows and with all (15).
// Every cut of the loop stays valid on lot sizing, fixed-charge network and general mixed models.
// One random stream of models in four parts, each its own test (the whole took 137 s on the Linux server, the tail
// of every check, whose tests run as processes side by side: T-0349). The models are dealt to the parts in groups
// of four (one of each kind), group g to part g mod 4, which spreads the slow stretches of the stream; every part
// draws all the models from the same stream and checks its own, so the four together check exactly the models and
// cuts the single test did (17843 cuts on the Mac), and each part asserts a quarter of the old count.
namespace {
constexpr int kMirCutRowsParts = 4;
void mir_cut_rows_valid_part(int part) {
  set_env("MILP_MIR_CUTROWS", "15");
  std::mt19937 rng(20261125);
  int ncuts = 0, ninvalid = 0, nmodels = 0;
  const int n = iters(milp_test::sanitized_count(400, 8));
  for (int t = 0; t < n; ++t) {
    Model m = t % 4 == 3 ? random_fcnf(rng) : t % 4 == 2 ? random_mip(rng, true) : random_lot_sizing(rng);
    if (t / 4 % kMirCutRowsParts != part) continue;  // another part's model: drawn only to keep the stream
    ++nmodels;
    MipProblem p = make_problem(m);
    CutLoopOptions o = only(false, false, true);
    o.max_rounds = 20;
    check_cuts_valid(p, o, &ncuts, &ninvalid);
    check_cuts_valid(p, only(true, true, true, true), &ncuts, &ninvalid);
  }
  set_env("MILP_MIR_CUTROWS", nullptr);
  std::printf("  c-MIR with cut rows, part %d of %d (%d of %d models): %d cuts checked, %d invalid (", part + 1,
              kMirCutRowsParts, nmodels, n, ncuts, ninvalid);
  for (auto& [k, v] : g_origin_count) std::printf(" %s %d", k.c_str(), v);
  std::printf(" )\n");
  g_origin_count.clear();
  CHECK(ncuts > milp_test::sanitized_count(1000, 8) / kMirCutRowsParts);
  CHECK_EQ(ninvalid, 0);
}
}  // namespace

TEST(cuts_mir_cut_rows_valid_1of4) { mir_cut_rows_valid_part(0); }
TEST(cuts_mir_cut_rows_valid_2of4) { mir_cut_rows_valid_part(1); }
TEST(cuts_mir_cut_rows_valid_3of4) { mir_cut_rows_valid_part(2); }
TEST(cuts_mir_cut_rows_valid_4of4) { mir_cut_rows_valid_part(3); }

// Lot sizing with capacities and two levels: the cuts that count are (l, S)-like inequalities, c-MIR cuts of a
// balance row plus a cut of an earlier round (one period, or one level, per round). With the cut rows in the
// aggregations the c-MIR loop alone closes more of the gap than from the model rows (uncapacitated single-level
// models are closed either way), and never passes the optimum.
TEST(cuts_mir_cut_rows_lot_sizing_bound) {
  std::mt19937 rng(7);
  int better = 0, worse = 0;
  double sum[2] = {0.0, 0.0}, sum_opt = 0.0;
  for (int t = 0; t < 60; ++t) {
    MipProblem p = make_problem(random_lot_sizing(rng));
    const double opt = enumerate_optimum(p);
    if (opt == kInf || opt == -kInf) continue;
    double bound[2];
    for (int on = 0; on < 2; ++on) {
      set_env("MILP_MIR_CUTROWS", on ? "1" : nullptr);
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      Logger log(0);
      Timer timer;
      std::vector<Cut> cuts;
      CutLoopOptions o = only(false, false, true);
      o.max_rounds = 40;
      const CutLoopStats st = cut_loop(p, lp, o, log, timer, kInf, &cuts);
      bound[on] = st.bound_after + p.offset;
      CHECK(bound[on] <= opt + 1e-6 * std::max(1.0, std::abs(opt)));
      sum[on] += bound[on];
    }
    sum_opt += opt;
    better += bound[1] > bound[0] + 1e-6;
    worse += bound[1] < bound[0] - 1e-6;
  }
  set_env("MILP_MIR_CUTROWS", nullptr);
  std::printf("  lot sizing, 60 models: c-MIR bounds sum to %.2f from model rows, %.2f with cut rows (optima %.2f); %d higher, %d lower\n",
              sum[0], sum[1], sum_opt, better, worse);
  CHECK(better >= 3);
  CHECK(worse < better);  // a heuristic: the later rounds differ
  CHECK(sum[1] > sum[0] + 5.0);
}
