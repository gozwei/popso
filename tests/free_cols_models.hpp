#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"

// Small models of the shape of neos-4984115-canche and neos-5018451-chiese for MILP_FREE_COLS (T-1369; the enumeration is
// T-1316's), with an exact optimum by enumeration: tests/test_free_cols.cpp solves them as they are, the scaled family
// free_columns of tests/test_presolve.cpp at large magnitudes.

namespace milp_test {

// Draws from g; two of them never in one expression whose order the language leaves open.
struct Draw {
  explicit Draw(std::mt19937& rng) : g(rng) {}
  int in(int lo, int hi) { return lo + static_cast<int>(g() % static_cast<unsigned>(hi - lo + 1)); }
  template <std::size_t N>
  double of(const double (&v)[N]) {
    return v[static_cast<std::size_t>(in(0, static_cast<int>(N) - 1))];
  }
  std::mt19937& g;
};

// Equations p x - q y - K z = r with x and y free and z an integer whose coefficient K is far above theirs (150 to 3e6).
//  own:   every unit has its own y. Rows G x + H y + v >= h, v in [0, R], where M = G q/p + H has full row rank and the costs
//         are the rows' combination lam >= 0: for fixed z every row is tight at an optimum, which has a closed form.
//  chain: y is the x before it, so one free column t = x_0 is left, and every row has two or more of the x: for fixed z an
//         interval for t.
// And one row sum w z <= cap. With pair: two more free columns f and g, alone in two rows f + g >= a z + b, and satellites
// s_k = f + r_k, r_k in [0, range_k]. f's cost and the satellites' add up to g's cost in the decimals and seldom in the
// doubles: f and g then differ in the last digits of their costs, which is a ray of the stored model and none of the one meant.
struct FreeColUnits {
  int cap = 0;
  bool chain = false, pair = false;
  std::vector<double> p, q, K, r, c, e, d, h, f, R, lam;  // chain: c over x_0 ... x_n; e, f, R and lam are empty
  std::vector<std::vector<double>> G, H;                  // chain: G over x_0 ... x_n; H is empty
  std::vector<int> zmax, w;
  double cost_f = 0.0, cost_g = 0.0;                // the pair's costs,
  std::vector<double> sat_cost, sat_range, pair_b;  // its satellites', and its two rows
  std::vector<std::vector<double>> pair_a;

  milp::Model model() const {
    using milp::Index;
    using milp::kInf;
    using milp::VarType;
    milp::ModelBuilder b;
    std::vector<Index> x, y, z;
    for (std::size_t i = 0; i < c.size(); ++i) x.push_back(b.add_col("x" + std::to_string(i), c[i], -kInf, kInf, VarType::Continuous));
    for (std::size_t i = 0; i < e.size(); ++i) y.push_back(b.add_col("y" + std::to_string(i), e[i], -kInf, kInf, VarType::Continuous));
    for (std::size_t i = 0; i < d.size(); ++i) z.push_back(b.add_col("z" + std::to_string(i), d[i], 0.0, zmax[i], VarType::Integer));
    for (std::size_t i = 0; i < z.size(); ++i) {
      const Index def = b.add_row("def" + std::to_string(i), r[i], r[i]);
      b.add_coef(def, chain ? x[i + 1] : x[i], p[i]);
      b.add_coef(def, chain ? x[i] : y[i], -q[i]);
      b.add_coef(def, z[i], -K[i]);
    }
    for (std::size_t k = 0; k < G.size(); ++k) {
      const Index row = b.add_row("need" + std::to_string(k), h[k], kInf);
      for (std::size_t i = 0; i < x.size(); ++i) {
        if (G[k][i] != 0.0) b.add_coef(row, x[i], G[k][i]);
      }
      for (std::size_t i = 0; i < y.size(); ++i) {
        if (H[k][i] != 0.0) b.add_coef(row, y[i], H[k][i]);
      }
      if (!chain) b.add_coef(row, b.add_col("v" + std::to_string(k), f[k], 0.0, R[k], VarType::Continuous), 1.0);
    }
    const Index row = b.add_row("cap", -kInf, cap);
    for (std::size_t i = 0; i < z.size(); ++i) b.add_coef(row, z[i], w[i]);
    if (pair) {
      const Index cf = b.add_col("f", cost_f, -kInf, kInf, VarType::Continuous);
      const Index cg = b.add_col("g", cost_g, -kInf, kInf, VarType::Continuous);
      for (std::size_t k = 0; k < pair_a.size(); ++k) {
        const Index both = b.add_row("pair" + std::to_string(k), pair_b[k], kInf);
        b.add_coef(both, cf, 1.0);
        b.add_coef(both, cg, 1.0);
        for (std::size_t i = 0; i < z.size(); ++i) {
          if (pair_a[k][i] != 0.0) b.add_coef(both, z[i], -pair_a[k][i]);
        }
      }
      for (std::size_t k = 0; k < sat_cost.size(); ++k) {
        const Index s = b.add_col("s" + std::to_string(k), sat_cost[k], -kInf, kInf, VarType::Continuous);
        const Index u = b.add_col("u" + std::to_string(k), 0.0, 0.0, sat_range[k], VarType::Continuous);
        const Index sat = b.add_row("sat" + std::to_string(k), 0.0, 0.0);
        b.add_coef(sat, s, 1.0);
        b.add_coef(sat, cf, -1.0);
        b.add_coef(sat, u, -1.0);
      }
    }
    return b.build();
  }

  // The optimum over the continuous columns for these z; false if there is none.
  bool value(const std::vector<int>& z, long double* best) const {
    long double obj = 0.0L;
    for (std::size_t i = 0; i < z.size(); ++i) obj += static_cast<long double>(d[i]) * z[i];
    if (pair) {
      long double t = -milp::kInf;
      for (std::size_t k = 0; k < pair_a.size(); ++k) {
        long double at = pair_b[k];
        for (std::size_t i = 0; i < z.size(); ++i) at += static_cast<long double>(pair_a[k][i]) * z[i];
        t = std::max(t, at);
      }
      obj += static_cast<long double>(cost_g) * t;
      for (std::size_t k = 0; k < sat_cost.size(); ++k) {
        obj += static_cast<long double>(std::min(sat_cost[k], 0.0)) * sat_range[k];
      }
    }
    if (!chain) {
      std::vector<long double> at(z.size());
      for (std::size_t i = 0; i < z.size(); ++i) {
        at[i] = (static_cast<long double>(K[i]) * z[i] + r[i]) / p[i];
        obj += c[i] * at[i];
      }
      for (std::size_t k = 0; k < G.size(); ++k) {
        long double need = h[k];
        for (std::size_t i = 0; i < z.size(); ++i) need -= G[k][i] * at[i];
        obj += lam[k] * need - static_cast<long double>(std::max(0.0, lam[k] - f[k])) * R[k];
      }
      *best = obj;
      return true;
    }
    std::vector<long double> al{1.0L}, be{0.0L};  // x_i = al_i t + be_i
    for (std::size_t i = 0; i < z.size(); ++i) {
      al.push_back(al[i] * q[i] / p[i]);
      be.push_back((q[i] * be[i] + static_cast<long double>(K[i]) * z[i] + r[i]) / p[i]);
    }
    long double cost = 0.0L, lo = -milp::kInf, hi = milp::kInf;
    for (std::size_t i = 0; i < c.size(); ++i) cost += c[i] * al[i], obj += c[i] * be[i];
    for (std::size_t k = 0; k < G.size(); ++k) {
      long double a = 0.0L, need = h[k];
      for (std::size_t i = 0; i < c.size(); ++i) a += G[k][i] * al[i], need -= G[k][i] * be[i];
      if (a > 0.0L) {
        lo = std::max(lo, need / a);
      } else if (a < 0.0L) {
        hi = std::min(hi, need / a);
      } else if (need > 1e-9L) {
        return false;
      }
    }
    if (lo > hi + 1e-9L) return false;
    *best = obj + cost * (cost > 0.0L ? lo : hi);  // rows 0 and 1 hold t on both sides
    return true;
  }

  // The optimum over every z; false if the model has no point.
  bool enumerate(double* best) const {
    std::vector<int> z(zmax.size(), 0);
    bool any = false;
    *best = milp::kInf;
    for (;;) {
      int used = 0;
      for (std::size_t i = 0; i < z.size(); ++i) used += w[i] * z[i];
      long double v = 0.0L;
      if (used <= cap && value(z, &v)) any = true, *best = std::min(*best, static_cast<double>(v));
      std::size_t j = 0;
      while (j < z.size() && z[j] == zmax[j]) z[j++] = 0;
      if (j == z.size()) return any;
      ++z[j];
    }
  }
};

// The units' data are multiples of small powers of two, so that every cost and every sum of the reference is exact; the
// pair's costs are multiples of 0.005, which are not.
// margin: for models that are scaled afterwards, by factors that round the costs. Each direction in which the free columns
// can go without end then has a cost well above 0: as many rows as units, every multiplier lam positive (a chain has no such
// direction). Without it some directions cost exactly 0, and a cost rounded below 0 makes the scaled model unbounded.
inline FreeColUnits random_free_col_units(std::mt19937& rng, bool chain, bool pair, bool margin = false) {
  static const double kK[] = {150.0, 999.5, 12345.25, 40000.0, 200000.0, 3000000.0}, kP[] = {1.0, 1.0, 1.0, -1.0, 2.0, 0.5};
  static const double kG[] = {0.0, 0.0, 1.0, 1.0, -1.0, 0.5, 2.0, 3.0}, kE[] = {0.1, 0.2, 0.3, 0.7, 0.05, 0.015, 0.45};
  Draw draw(rng);
  FreeColUnits u;
  u.chain = chain;
  u.pair = pair;
  const int units = draw.in(2, 6);
  const std::size_t n = static_cast<std::size_t>(units);
  int weight = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double p = draw.of(kP);
    u.p.push_back(chain ? std::abs(p) : p);
    u.q.push_back(draw.in(0, 3) ? 1.0 : 2.0);
    const double sign = draw.in(0, 3) ? 1.0 : -1.0;
    u.K.push_back(sign * draw.of(kK));
    u.r.push_back(draw.in(0, 2) ? 0.0 : draw.in(-40, 40) * 0.25);
    u.zmax.push_back(draw.in(1, 3));
    u.w.push_back(draw.in(1, 5));
    weight += u.w.back() * u.zmax.back();
  }
  u.cap = draw.in(weight / 4 + 1, weight);
  if (!chain) {
    for (std::size_t i = 0; i < n; ++i) u.c.push_back(draw.in(-4, 8) * 0.25);
    const std::size_t rows = static_cast<std::size_t>(draw.in(margin ? units : 1, units));
    for (std::size_t k = 0; k < rows; ++k) {  // M upper triangular in its first columns
      std::vector<double> g(n, 0.0), h(n, 0.0);
      for (std::size_t i = k; i < n; ++i) g[i] = draw.of(kG), h[i] = draw.of(kG);
      if (g[k] * u.q[k] / u.p[k] + h[k] == 0.0) h[k] += 1.0;
      u.G.push_back(g), u.H.push_back(h);
      u.lam.push_back(draw.in(margin ? 1 : 0, 8) * 0.25);
      u.f.push_back(draw.in(0, 10) * 0.25);
      u.R.push_back(draw.in(1, 200) * 0.5);
      u.h.push_back(draw.in(-400, 400) * 0.25);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const double s = u.q[i] / u.p[i];
      double e = -u.c[i] * s, net = u.c[i];
      for (std::size_t k = 0; k < rows; ++k) e += u.lam[k] * (u.G[k][i] * s + u.H[k][i]), net -= u.lam[k] * u.G[k][i];
      u.e.push_back(e);
      u.d.push_back(std::abs(u.K[i]) * draw.in(-6, 3) * 0.0625 - u.K[i] / u.p[i] * net);  // what one more z is worth in all
    }
  } else {
    for (std::size_t i = 0; i <= n; ++i) u.c.push_back(draw.in(-4, 8) * 0.25);
    for (std::size_t i = 0; i < n; ++i) u.d.push_back(std::abs(u.K[i]) * draw.in(-6, 6) * 0.0625);
    std::vector<double> x{draw.in(-400, 400) * 0.25};  // a point that holds every row, so most models have an answer
    int used = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const int z = draw.in(0, u.zmax[i]);
      used += u.w[i] * z;
      x.push_back((u.q[i] * x[i] + u.K[i] * z + u.r[i]) / u.p[i]);
    }
    u.cap = std::max(u.cap, used);
    const int rows = draw.in(2, 5);
    for (int k = 0; k < rows; ++k) {
      std::vector<double> g(n + 1, 0.0);
      if (k == 0) {
        g[0] = 1.0, g[n] = 1.0;
      } else if (k == 1) {
        g[static_cast<std::size_t>(draw.in(0, 1))] = -1.0, g[2] = -1.0;
      } else {
        for (double& v : g) v = draw.of(kG);
        if (g[0] == 0.0) g[0] = 1.0;
        if (g[1] == 0.0) g[1] = -1.0;
      }
      double at = 0.0;
      for (std::size_t i = 0; i <= n; ++i) at += g[i] * x[i];
      const int slack = draw.in(0, 40);
      const double unit = draw.in(0, 1) ? 0.25 : 1000.0;
      const bool out = k == 1 && draw.in(0, 9) == 0;  // often no point at all
      u.G.push_back(g);
      u.h.push_back(at - slack * unit + (out ? 1e6 : 0.0));
    }
  }
  if (pair) {
    const int total = draw.in(1, 200), sats = draw.in(1, 3);  // in units of 0.005, so that the decimals add up exactly
    int rest = total;
    for (int k = 0; k < sats; ++k) {
      int v = 0;
      if (draw.in(0, 3)) {  // a large cost that f's own takes back
        const int sign = draw.in(0, 1) ? 1 : -1;
        v = sign * draw.in(2000, 400000);
      } else {
        v = static_cast<int>(std::lround(draw.of(kE) * 200.0));
      }
      u.sat_cost.push_back(v / 200.0);
      rest -= v;
      u.sat_range.push_back(draw.in(1, 20));
    }
    u.cost_f = rest / 200.0;
    u.cost_g = total / 200.0;
    for (int k = 0; k < 2; ++k) {
      std::vector<double> a;
      for (std::size_t i = 0; i < n; ++i) a.push_back(draw.in(-6, 6));
      u.pair_a.push_back(a);
      u.pair_b.push_back(draw.in(-20, 20));
    }
  }
  return u;
}

}  // namespace milp_test
