// The safe dual bound evaluated error-free (T-0212, MILP_LP_SAFE_EXACT, 1 by default since T-0530 with
// MILP_RAY_INT_TOL: the bound and the Farkas check; 2, the bound alone, from T-0526 to then;
// src/milp/lp/exact_dot.hpp).
//
// The error bounds are checked against exact arithmetic: every double is an integer times a power of two, so sums
// and products of doubles are dyadic rationals, held here exactly (Dyadic: a big integer and an exponent).
// - dot2_finish's bound on c - sum a_k y_k against the exact value, on random dot products: small and wide magnitudes,
//   heavy cancellation, long ones, and products in the subnormal range.
// - safe_bound (both settings) against the exact Lagrangian of random LPs with boxed columns, among them columns at
//   1e8 to 1e9 in narrow boxes (t0162's shape), for random and optimal duals: never above it, and with the switch
//   the gap within a few eps of the Lagrangian itself.
// - The Farkas check (farkas_bound, which shares the code): a proof whose margin is below the plain rounding term, and
//   the solve's condition on it: a margin within the tolerance is none (a model whose optimum such a proof cut off).
// - safe_objective with MILP_SAFE_OBJINT's closing margin: below by the plain rounding term alone, not error-free.
// - T-0197's t0162_tight_row683: the node LP's rounding term (0.158 plain), and the MIP with MILP_IMPLBD_MARGIN on,
//   which churned to the time limit on it.
// - The values (T-0526): 2 is the bound alone; the Farkas check is error-free only at 1, whose rays, without
//   MILP_RAY_INT_TOL, closed every node of near_parallel 1430005 #2768 that held the solver's point.
// - MILP_RAY_INT_TOL (T-0524, on by default since T-0530): the tolerance of those rays counts the integer columns
//   too; at 1 with it #2768 finishes as at 2.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/heuristics/lattice.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "fuzz_limit.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

// (-1)^neg mag 2^exp, mag a little-endian magnitude without leading zero limbs (empty: zero).
struct Dyadic {
  bool neg = false;
  std::vector<uint32_t> mag;
  int exp = 0;
  bool zero() const { return mag.empty(); }
};

void trim(std::vector<uint32_t>& a) {
  while (!a.empty() && a.back() == 0) a.pop_back();
}

Dyadic from_double(double d) {
  Dyadic r;
  if (d == 0.0) return r;
  int e = 0;
  const double f = std::frexp(std::abs(d), &e);  // [0.5, 1)
  const uint64_t m = static_cast<uint64_t>(std::ldexp(f, 53));
  r.neg = d < 0.0;
  r.mag = {static_cast<uint32_t>(m), static_cast<uint32_t>(m >> 32)};
  r.exp = e - 53;
  trim(r.mag);
  return r;
}

std::vector<uint32_t> shl(const std::vector<uint32_t>& a, int bits) {
  if (a.empty()) return a;
  const int limbs = bits / 32, rest = bits % 32;
  std::vector<uint32_t> r(a.size() + static_cast<size_t>(limbs) + 1, 0);
  for (size_t i = 0; i < a.size(); ++i) {
    const uint64_t v = static_cast<uint64_t>(a[i]) << rest;
    r[i + static_cast<size_t>(limbs)] |= static_cast<uint32_t>(v);
    r[i + static_cast<size_t>(limbs) + 1] |= static_cast<uint32_t>(v >> 32);
  }
  trim(r);
  return r;
}

int cmp_mag(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  for (size_t i = a.size(); i-- > 0;) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

std::vector<uint32_t> add_mag(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  std::vector<uint32_t> r(std::max(a.size(), b.size()) + 1, 0);
  uint64_t carry = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    const uint64_t v = carry + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
    r[i] = static_cast<uint32_t>(v);
    carry = v >> 32;
  }
  trim(r);
  return r;
}

std::vector<uint32_t> sub_mag(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {  // a >= b
  std::vector<uint32_t> r(a.size(), 0);
  int64_t borrow = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int64_t v = static_cast<int64_t>(a[i]) - borrow - (i < b.size() ? static_cast<int64_t>(b[i]) : 0);
    borrow = v < 0 ? 1 : 0;
    if (v < 0) v += int64_t{1} << 32;
    r[i] = static_cast<uint32_t>(v);
  }
  trim(r);
  return r;
}

Dyadic negate(Dyadic x) {
  if (!x.zero()) x.neg = !x.neg;
  return x;
}

Dyadic add(const Dyadic& x, const Dyadic& y) {
  if (x.zero()) return y;
  if (y.zero()) return x;
  const int e = std::min(x.exp, y.exp);
  const std::vector<uint32_t> X = shl(x.mag, x.exp - e), Y = shl(y.mag, y.exp - e);
  Dyadic r;
  r.exp = e;
  if (x.neg == y.neg) {
    r.mag = add_mag(X, Y);
    r.neg = x.neg;
  } else {
    const int c = cmp_mag(X, Y);
    if (c == 0) return Dyadic{};
    r.mag = c > 0 ? sub_mag(X, Y) : sub_mag(Y, X);
    r.neg = c > 0 ? x.neg : y.neg;
  }
  return r;
}

Dyadic mul(const Dyadic& x, double d) {
  const Dyadic y = from_double(d);
  if (x.zero() || y.zero()) return Dyadic{};
  Dyadic r;
  r.mag.assign(x.mag.size() + y.mag.size() + 1, 0);
  for (size_t i = 0; i < x.mag.size(); ++i) {
    uint64_t carry = 0;
    for (size_t k = 0; k < y.mag.size(); ++k) {
      const uint64_t v = static_cast<uint64_t>(x.mag[i]) * y.mag[k] + r.mag[i + k] + carry;
      r.mag[i + k] = static_cast<uint32_t>(v);
      carry = v >> 32;
    }
    for (size_t k = i + y.mag.size(); carry != 0; ++k) {
      const uint64_t v = static_cast<uint64_t>(r.mag[k]) + carry;
      r.mag[k] = static_cast<uint32_t>(v);
      carry = v >> 32;
    }
  }
  trim(r.mag);
  r.exp = x.exp + y.exp;
  r.neg = x.neg != y.neg;
  return r;
}

int sign(const Dyadic& x) { return x.zero() ? 0 : x.neg ? -1 : 1; }
int cmp(const Dyadic& x, const Dyadic& y) { return sign(add(x, negate(y))); }
Dyadic abs_of(Dyadic x) {
  x.neg = false;
  return x;
}

// For messages only.
double approx(const Dyadic& x) {
  double v = 0.0;
  for (size_t i = 0; i < x.mag.size(); ++i) v += std::ldexp(static_cast<double>(x.mag[i]), x.exp + 32 * static_cast<int>(i));
  return x.neg ? -v : v;
}

// Switches MILP_LP_SAFE_EXACT to mode for the scope, then back to the environment.
struct SafeExact {
  explicit SafeExact(int mode) { DualSimplex::set_safe_exact(mode); }
  ~SafeExact() { DualSimplex::set_safe_exact(-1); }
};

// Switches MILP_RAY_INT_TOL to mode for the scope, then back to the environment.
struct RayIntTol {
  explicit RayIntTol(int mode) { DualSimplex::set_ray_int_tol(mode); }
  ~RayIntTol() { DualSimplex::set_ray_int_tol(-1); }
};

// MILP_SAFE_OFFSET_TOL off for the scope, whatever the environment: where the model's constant cancels part of the
// objective it evaluates the bound error-free with MILP_LP_SAFE_EXACT=0 too.
struct NoOffsetTol {
  NoOffsetTol() { DualSimplex::set_safe_offset_tol(0); }
  ~NoOffsetTol() { DualSimplex::set_safe_offset_tol(-1); }
};

// A random double: mantissa in [1, 2), exponent in [lo, hi], random sign.
double rnd(std::mt19937_64& rng, int lo, int hi) {
  std::uniform_real_distribution<double> m(1.0, 2.0);
  std::uniform_int_distribution<int> e(lo, hi);
  const double v = std::ldexp(m(rng), e(rng));
  return rng() % 2 ? v : -v;
}

}  // namespace

// The default: 1 when the environment does not set MILP_LP_SAFE_EXACT (read once per process): the safe bound and
// the Farkas check error-free (T-0530, with MILP_RAY_INT_TOL on; 2 from T-0526 to then).
TEST(lp_safe_exact_default_on) {
  if (std::getenv("MILP_LP_SAFE_EXACT") != nullptr) return;
  CHECK(DualSimplex::safe_exact_mode() == 1);
  CHECK(DualSimplex::safe_exact_enabled());
  CHECK(DualSimplex::safe_exact_rays());
}

// The values: 0 neither half, 1 both, 2 the bound alone; any other value overriding is 1, as any other value of the
// environment is.
TEST(lp_safe_exact_values) {
  struct Want {
    int mode, value;
    bool bound, rays;
  };
  for (const Want w : {Want{0, 0, false, false}, Want{1, 1, true, true}, Want{2, 2, true, false},
                       Want{3, 1, true, true}}) {
    SafeExact sw(w.mode);
    CHECK(DualSimplex::safe_exact_mode() == w.value);
    CHECK(DualSimplex::safe_exact_enabled() == w.bound);
    CHECK(DualSimplex::safe_exact_rays() == w.rays);
  }
}

// dot2_add / dot2_finish against the exact r = c - sum a_k y_k: |r - (r_hi + r_lo)| <= e / 2 (the room the safe bound
// takes), |r_lo| <= u |r_hi|, hi the plain sum bit for bit, and e of the second order where the plain bound
// k eps (|c| + sum |a y|) is of the first.
TEST(lp_safe_exact_dot2_bound) {
  std::mt19937_64 rng(2120001);
  int trials = 0, cancelling = 0;
  double worst = 0.0;  // largest |error| / (e / 2)
  for (int regime = 0; regime < 5; ++regime) {
    for (int t = 0; t < 400; ++t) {
      // 0: magnitudes 2^[-4, 4]; 1: 2^[-60, 60]; 2: cancellation (c the plain sum, products 2^[-30, 30]);
      // 3: long (up to 3000 products) with cancellation; 4: products near and below the smallest normal.
      const int k = regime == 3 ? 500 + static_cast<int>(rng() % 2500) : 1 + static_cast<int>(rng() % 60);
      const int lo = regime == 0 ? -4 : regime == 1 ? -60 : regime == 4 ? -545 : -30;
      const int hi = regime == 0 ? 4 : regime == 1 ? 60 : regime == 4 ? -505 : 30;
      std::vector<double> a(k), y(k);
      for (int i = 0; i < k; ++i) a[i] = rnd(rng, lo, hi), y[i] = rnd(rng, lo, hi);
      double plain = 0.0, abs_sum = 0.0;
      for (int i = 0; i < k; ++i) {
        const double p = a[i] * y[i];
        plain += p;
        abs_sum += std::abs(p);
      }
      double c = rnd(rng, lo, hi);
      if (regime == 2 || regime == 3 || (regime == 4 && t % 2 == 0)) c = plain, ++cancelling;
      if (regime == 4 && t % 4 == 1) c = 0.0;
      double h = 0.0, l = 0.0;
      for (int i = 0; i < k; ++i) exact::dot2_add(h, l, a[i], y[i]);
      CHECK(h == plain);
      double r_hi = 0.0, r_lo = 0.0;
      const double e = exact::dot2_finish(c, h, l, abs_sum, k, r_hi, r_lo);
      ++trials;
      Dyadic r = from_double(c);
      for (int i = 0; i < k; ++i) r = add(r, negate(mul(from_double(a[i]), y[i])));
      const Dyadic err = add(add(r, negate(from_double(r_hi))), negate(from_double(r_lo)));
      Dyadic twice = abs_of(err);
      if (!twice.zero()) twice.exp += 1;
      if (!CHECK(cmp(twice, from_double(e)) <= 0)) {
        std::printf("  regime %d trial %d k %d: |error| %.3g above e / 2 = %.3g (r %.17g)\n", regime, t, k,
                    approx(abs_of(err)), e / 2, approx(r));
      }
      CHECK(std::abs(r_lo) <= 0.5 * kEps * std::abs(r_hi));
      if (e > 0.0) worst = std::max(worst, 2.0 * std::abs(approx(err)) / e);
      // Second order: (k + 2)^2 eps^2 sum |a y| + eps |lo2| (|lo2| <= (k + 2) eps (|c| + sum |a y|)) + (k + 2) tiny.
      const double kk = k + 2.0;
      const double second = kk * kk * kEps * kEps * abs_sum + kk * kEps * kEps * (std::abs(c) + abs_sum) +
                            kk * std::numeric_limits<double>::denorm_min();
      CHECK(e <= 1.01 * second);
    }
  }
  std::printf("  %d dot products (%d cancelling): largest |error| / (e / 2) = %.3g\n", trials, cancelling, worst);
  CHECK(trials == 2000);
}

// safe_bound against the exact Lagrangian on random LPs whose columns are boxed and whose rows have both sides (so no
// tolerance charge enters): never above it either way; with the switch, the gap within 6 eps |L| + 16 (n + m + 2)^2
// eps^2 T (T: the Lagrangian's terms, sum |y_i b_i| + sum (|c_j| + sum_i |a_ij y_i|) max(|l_j|, |u_j|)).
TEST(lp_safe_exact_lagrangian_random) {
  std::mt19937_64 rng(2120002);
  int cases = 0, tighter = 0, much = 0, optimal_y = 0;
  for (int t = 0; t < 400; ++t) {
    const int regime = t % 3;  // 0: integers; 1: magnitudes 2^[-20, 20]; 2: t0162's shape (narrow boxes at 1e8-1e9)
    const Index m = 1 + static_cast<Index>(rng() % 12), n = 1 + static_cast<Index>(rng() % 16);
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index j = 0; j < n; ++j)
      for (Index i = 0; i < m; ++i)
        if (rng() % 100 < 45) {
          J.push_back(j), I.push_back(i);
          V.push_back(regime == 0 ? static_cast<double>(static_cast<int>(rng() % 21) - 10) : rnd(rng, -20, 20));
        }
    const SparseMatrix A = SparseMatrix::from_triplets(n, m, J, I, V);
    std::vector<double> c(n), cl(n), cu(n), rl(m), ru(m);
    for (Index j = 0; j < n; ++j) {
      c[j] = regime == 0 ? static_cast<double>(static_cast<int>(rng() % 21) - 10) : rnd(rng, -20, 20);
      if (regime == 2 && rng() % 2) {
        cl[j] = std::abs(rnd(rng, 27, 30));
        cu[j] = cl[j] + std::abs(rnd(rng, -12, -6));
      } else {
        cl[j] = -std::abs(rnd(rng, -3, regime == 0 ? 3 : 20));
        cu[j] = std::abs(rnd(rng, -3, regime == 0 ? 3 : 20));
      }
    }
    // Sides around the activity at the boxes' midpoints, so that the LP is often feasible.
    for (Index i = 0; i < m; ++i) {
      double act = 0.0;
      for (size_t p = 0; p < I.size(); ++p)
        if (I[p] == i) act += V[p] * 0.5 * (cl[J[p]] + cu[J[p]]);
      const double w = std::max(1.0, std::abs(act)) * std::ldexp(1.0, -static_cast<int>(rng() % 30));
      rl[i] = act - w;
      ru[i] = rng() % 4 == 0 ? rl[i] : act + w;
    }
    DualSimplex s;
    s.load(A, c, cl, cu, rl, ru);
    std::vector<std::vector<double>> ys;
    if (s.solve(LpOptions{}) == LpStatus::Optimal) ys.push_back(s.row_duals()), ++optimal_y;
    for (int k = 0; k < 2; ++k) {
      std::vector<double> y(m);
      for (double& v : y) v = rng() % 5 == 0 ? 0.0 : rnd(rng, -20, 20);
      ys.push_back(y);
    }
    for (const std::vector<double>& y : ys) {
      // The exact Lagrangian and its terms' size T.
      Dyadic L;
      double T = 0.0;
      std::vector<Dyadic> r(n);
      std::vector<double> ra(n, 0.0);
      for (Index j = 0; j < n; ++j) r[j] = from_double(c[j]), ra[j] = std::abs(c[j]);
      for (Index i = 0; i < m; ++i) {
        if (y[i] == 0.0) continue;
        const double side = y[i] > 0.0 ? rl[i] : ru[i];
        L = add(L, mul(from_double(y[i]), side));
        T += std::abs(y[i] * side);
      }
      for (size_t p = 0; p < I.size(); ++p) {
        r[J[p]] = add(r[J[p]], negate(mul(from_double(V[p]), y[I[p]])));
        ra[J[p]] += std::abs(V[p] * y[I[p]]);
      }
      for (Index j = 0; j < n; ++j) {
        const Dyadic at_l = mul(r[j], cl[j]), at_u = mul(r[j], cu[j]);
        L = add(L, cmp(at_l, at_u) <= 0 ? at_l : at_u);
        T += ra[j] * std::max(std::abs(cl[j]), std::abs(cu[j]));
      }
      double sb[2];
      for (int mode = 0; mode < 2; ++mode) {
        SafeExact sw(mode);
        sb[mode] = s.safe_bound(y, 1e-7);
        if (!CHECK(std::isfinite(sb[mode])) || !CHECK(cmp(from_double(sb[mode]), L) <= 0)) {
          std::printf("  case %d regime %d switch %d: bound %.17g above the Lagrangian %.17g\n", t, regime, mode,
                      sb[mode], approx(L));
        }
      }
      ++cases;
      const double l = approx(L);
      const double N = static_cast<double>(n + m + 2);
      const double allowed = 6.0 * kEps * std::abs(l) + 16.0 * N * N * kEps * kEps * T + 1e-300;
      if (!CHECK(l - sb[1] <= allowed)) {
        std::printf("  case %d regime %d: gap %.3g > %.3g (L %.17g, T %.3g; plain gap %.3g)\n", t, regime, l - sb[1],
                    allowed, l, T, l - sb[0]);
      }
      if (l - sb[1] < l - sb[0]) ++tighter;
      if (l - sb[1] < 1e-3 * (l - sb[0])) ++much;
    }
  }
  std::printf("  %d Lagrangians (%d LPs with optimal duals): switch on tighter in %d, by 1000x in %d\n", cases,
              optimal_y, tighter, much);
  // 1048 Lagrangians on the Mac, 1047 tighter, 124 by 1000x (mostly optimal duals: their r_j of basic columns cancel
  // to 0, where the plain term is eps times the products, times the column's bound).
  CHECK(cases >= 1000);
  CHECK(optimal_y >= 50);
  CHECK(tighter >= cases * 9 / 10);
  CHECK(much >= cases / 20);
}

// A Lagrangian of 2 made of terms of 1e16: min x0 - x1, x0 in [1e16 + 2, 3e16], x1 fixed at 1e16 (no rows needed, but
// one row x0 - x1 >= 2 with y = 0 or 1 alike). The plain rounding term, 2 eps (2e16) for the products and k eps |c_j|
// max(|l_j|, |u_j|) for the reduced costs, is 26.6 (y = 0): the bound is -24.6. Error-free it is 1.7e-14.
TEST(lp_safe_exact_cancelling_terms) {
  const double big = 1e16;  // spacing 2 at this magnitude: big + 2 is a double
  SparseMatrix A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, -1.0});
  DualSimplex s;
  s.load(A, {1.0, -1.0}, {big + 2.0, big}, {3 * big, big}, {2.0}, {kInf});
  for (int mode = 0; mode < 3; ++mode) {  // 2: the bound error-free, as at 1
    SafeExact sw(mode);
    for (const double y : {0.0, 1.0}) {
      const double sb = s.safe_bound({y}, 1e-7);
      std::printf("  switch %d, y %g: bound %.17g, rounding term %.3g\n", mode, y, sb, s.safe_round());
      CHECK(sb <= 2.0);
      if (mode != 0) CHECK(sb >= 2.0 - 1e-13);  // 2 eps |L| and the compensated sum's (n eps)^2 S: 1.7e-14
      else CHECK(sb < 0.0);
    }
  }
}

// The Farkas check shares the code: x0 - x1 >= b with x0 in [0, 1e16 + 2] and x1 fixed at 1e16 has no point for b > 2;
// y = 1 proves it with a margin of b - 2 among terms of 1e16. Plain, the rounding term (22.2) hides the proof of b = 3
// and of b = 16; error-free it is 4.5e-14. A solve takes such a ray for a proof where its margin is above what a point
// may miss the row by, 4 ulp of 1e16 (8.9): b = 16 is INFEASIBLE with the switch, b = 3 is not. No conflict is learned
// from that ray (ray_rechecked(): plain arithmetic refuses it); one that plain arithmetic proves is as before.
// MILP_LP_SAFE_EXACT=2 (the default since T-0526) leaves the Farkas check plain, as 0 does.
TEST(lp_safe_exact_farkas_margin) {
  const double big = 1e16;
  const SparseMatrix A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, -1.0});
  for (const double b : {3.0, 16.0}) {
    const double margin = b - 2.0;
    for (int mode = 0; mode < 3; ++mode) {
      SafeExact sw(mode);
      DualSimplex s;
      s.load(A, {0.0, 0.0}, {0.0, big}, {big + 2.0, big}, {b}, {kInf});
      const double fb = s.farkas_bound({1.0}, 1e-9);
      const double round = s.safe_round();
      const LpStatus st = s.solve(LpOptions{});
      std::printf("  side %g, switch %d: Farkas bound %.17g, rounding term %.3g; the LP solved: %s\n", b, mode, fb,
                  round, to_string(st));
      CHECK(fb <= margin);
      if (mode == 1) CHECK(fb >= margin - 1e-13);
      else CHECK(fb <= 0.0);
      CHECK((st == LpStatus::Infeasible) == (mode == 1 && b == 16.0));  // else a numerical error (Mac)
      CHECK(s.ray_rechecked() == (mode == 1 && b == 16.0));
      s.set_row_bounds(0, 1e3, kInf);  // only the last solve's: the margin of 998 is above the plain rounding term
      CHECK(s.solve(LpOptions{}) == LpStatus::Infeasible);
      CHECK(!s.ray_rechecked());
      s.set_row_bounds(0, 0.0, kInf);
      CHECK(s.solve(LpOptions{}) == LpStatus::Optimal);
      CHECK(!s.ray_rechecked());
    }
  }
}

// MILP_RAY_INT_TOL (T-0524, on by default since T-0530) is on when the environment does not set it; 0 turns it off.
TEST(lp_safe_exact_ray_int_tol_default_on) {
  if (std::getenv("MILP_RAY_INT_TOL") != nullptr) return;
  CHECK(DualSimplex::ray_int_tol_enabled());
  {
    RayIntTol off(0);
    CHECK(!DualSimplex::ray_int_tol_enabled());
  }
  CHECK(DualSimplex::ray_int_tol_enabled());
}

// MILP_RAY_INT_TOL (T-0524): 1e8 x0 - x1 >= 16 with x0 in [0, 1e8] and x1 = 1e16 is infeasible by 16, which only the
// error-free evaluation proves (terms of 1e16, as in lp_safe_exact_farkas_margin). ray_tolerance without x0 is 4 ulp
// of 1e16 (8.9) and 1e-6 for the row and x1; x0 adds 1e-6 |1e8| = 100. A continuous x0 counts so at every setting: the
// ray is refused. An integer x0 (set_integer_columns) counted for nothing, and the ray was taken for a proof
// (MILP_LP_SAFE_EXACT=1); with the switch it counts as a continuous one does, and the ray is refused and counted
// (CheckCounts::ray_int_refused). The switch accepts no ray that is refused without it. At 0 and 2 the Farkas check
// is plain, and the switch is not asked.
TEST(lp_safe_exact_ray_int_tol_lp) {
  const double big = 1e16;
  const SparseMatrix A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1e8, -1.0});  // CSC: 2 columns, 1 row
  for (int mode = 0; mode < 3; ++mode) {
    SafeExact sw(mode);
    for (const int ints : {0, 1}) {
      RayIntTol rt(ints);
      for (const bool integer : {false, true}) {
        DualSimplex s;
        s.load(A, {0.0, 0.0}, {0.0, big}, {1e8, big}, {16.0}, {kInf});
        if (integer) s.set_integer_columns({1, 0});
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const LpStatus st = s.solve(LpOptions{});
        const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
        const long long refused = c1.ray_int_refused - c0.ray_int_refused;
        std::printf("  switch %d, MILP_RAY_INT_TOL %d, x0 %s: %s, error-free rays %lld, refused for the integers %lld\n",
                    mode, ints, integer ? "integer" : "continuous", to_string(st), c1.exact_rays - c0.exact_rays,
                    refused);
        const bool proof = mode == 1 && integer && ints == 0;
        CHECK((st == LpStatus::Infeasible) == proof);  // else a numerical error
        CHECK(s.ray_rechecked() == proof);
        CHECK((c1.exact_rays > c0.exact_rays) == (mode == 1));
        CHECK((refused > 0) == (mode == 1 && integer && ints == 1));
      }
    }
  }
}

// The search fuzz's search_involution 2120007 #924 (columns shifted by 4e8, optimum -25): a child's ray proves its LP
// empty by less than 1e-6 on each row and column is worth, and the plain rounding term refuses it. Taken for a proof
// because its error-free margin is above 0, the child with the optimum was closed: OPTIMAL -5.5 (T-0212).
// MILP_RAY_INT_TOL (T-0524) only adds to that tolerance: the optimum stays with it too.
TEST(lp_safe_exact_farkas_tolerance_mip) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0212_involution924.mps");
  for (int run = 0; run < 4; ++run) {  // MILP_LP_SAFE_EXACT 0, 1, 2; 3: 1 with MILP_RAY_INT_TOL
    const int mode = run == 3 ? 1 : run;
    SafeExact sw(mode);
    RayIntTol rt(run == 3 ? 1 : 0);
    for (unsigned seed = 0; seed < 3; ++seed) {
      SolverParams p;
      p.verbosity = 0;
      p.threads = 1;
      p.deterministic = true;
      p.presolve = false;
      p.seed = seed;
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, p);
      std::printf("  switch %d%s, seed %u: %s, objective %.10g, %lld nodes\n", mode,
                  run == 3 ? " MILP_RAY_INT_TOL 1" : "", seed, to_string(r.status), r.objective, r.stats.nodes);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -25.0, 1e-5);
    }
  }
}

// T-0197: t0162_tight_row683's node LP in ay2 <= 0 and dx1 in [519682987, 519682988] (the domain bisection's nodes):
// the safe bound for its own duals was 0.158 below the LP objective -235.0705 from the rounding term alone (az2 at
// 7.2e8 in a box of width 0.0025, products y_i b_i up to 1e14). Error-free the term is about 1e-13.
TEST(lp_safe_exact_t0162_node_lp) {
  const NoOffsetTol pinned;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0162_tight_row683.mps");
  std::vector<double> lb = m.col_lb, ub = m.col_ub;
  for (size_t j = 0; j < m.col_names.size(); ++j) {
    if (m.col_names[j] == "ay2") ub[j] = 0.0;
    if (m.col_names[j] == "dx1") lb[j] = 519682987.0, ub[j] = 519682988.0;
  }
  double round[3] = {0.0, 0.0, 0.0}, bound[3] = {0.0, 0.0, 0.0}, obj = 0.0;
  for (int mode = 0; mode < 3; ++mode) {  // 2: the bound error-free, as at 1
    SafeExact sw(mode);
    DualSimplex lp;
    lp.load(m.A, m.obj, lb, ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
    obj = lp.objective() + m.obj_offset;
    bound[mode] = lp.safe_bound(lp.row_duals(), 1e-7) + m.obj_offset;
    round[mode] = lp.safe_round();
    std::printf("  switch %d: LP objective %.10g, safe bound %.10g, rounding term %.3g\n", mode, obj, bound[mode],
                round[mode]);
    // safe_objective: the plain bound first; below the objective, so with the switch the error-free one decides,
    // and it clears the objective: the node LP is not below.
    bool below = false;
    const double so = lp.safe_objective(1e-7, &below) + m.obj_offset;
    // Plain arithmetic's verdict, which reduced-cost fixing and a cutoff conflict go by, stays below (T-0507).
    CHECK(lp.safe_plain().below);
    CHECK(!lp.safe_plain().rounding_only);
    CHECK(lp.safe_plain().value + m.obj_offset < obj - 0.1);
    if (mode == 0) {
      CHECK(below);
      CHECK(so == bound[0]);
    } else {
      CHECK(!below);
      CHECK(so == obj);
    }
  }
  // Mac: 0.158 and 1.08e-13; the bounds -235.2110614 and -235.0708895. On the base of 77b0a26 the LP ended this node
  // at -235.0705033, 3.9e-4 above what its duals prove (its point held the rows only within the tolerance: T-0197,
  // section 4), and both bounds were below; main's LP at 6abe045 ends it at -235.0708895, 1.2e-13 above the
  // error-free bound.
  CHECK(round[0] > 0.01);
  CHECK(round[1] < 1e-11);
  CHECK(bound[1] > bound[0] + 0.1);
  CHECK(bound[1] >= obj - 1e-3);
  CHECK(round[2] == round[1]);
  CHECK(bound[2] == bound[1]);
}

// With MILP_SAFE_OBJINT's closing margin (T-0458): min 3 x + 5 z - 3 w, x + z + w >= 2 u + 100, w in [u - 1, u],
// u = 1e8 + 1: 300, from terms of 6e8. The plain rounding term (1.3e-6) is within safe_objective's 1e-6 relative
// but beyond a tenth of the margin 1e-6: below, by the rounding alone. The error-free bound supports the objective.
TEST(lp_safe_exact_closing_margin) {
  if (!DualSimplex::safe_bound_enabled()) return;
  const double u = 1e8 + 1.0;
  const SparseMatrix a = SparseMatrix::from_triplets(3, 1, {0, 1, 2}, {0, 0, 0}, {1.0, 1.0, 1.0});
  for (int mode = 0; mode < 3; ++mode) {  // 2: the bound error-free, as at 1
    SafeExact sw(mode);
    DualSimplex lp;
    lp.load(a, {3.0, 5.0, -3.0}, {0.0, 0.0, u - 1.0}, {kInf, kInf, u}, {2.0 * u + 100.0}, {kInf});
    const LpOptions opt;
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    CHECK_NEAR(lp.objective(), 300.0, 1e-7);
    bool below = true;
    CHECK(lp.safe_objective(opt.tol.dual_feas, &below) == lp.objective());  // no margin: the plain bound clears it
    CHECK(!below);
    lp.set_closing_margin(1e-6, 0.0, kInf);
    const double v = lp.safe_objective(opt.tol.dual_feas, &below);
    std::printf("  switch %d: objective %.17g, with the margin %.17g, rounding term %.3g\n", mode, lp.objective(), v,
                lp.safe_round());
    CHECK(below == (mode == 0));
    CHECK(lp.safe_rounding_only() == (mode == 0));
    // Either way, reduced-cost fixing counts from the plain bound (T-0507).
    CHECK(lp.safe_plain().rounding_only);
    CHECK(lp.safe_plain().value < lp.objective() - 1e-7);
    CHECK(lp.safe_plain().uncarried == lp.safe_plain().value);
    if (mode == 0) {
      CHECK(v < lp.objective() - 1e-7);
      CHECK(lp.safe_round() > 1e-7);
    } else {
      CHECK(v == lp.objective());
      CHECK(lp.safe_round() < 1e-10);
    }
  }
}

// T-0197: with MILP_IMPLBD_MARGIN on, the root's implied-bound cut no longer removes the tolerance point at -235.1752
// and the search splits dx1 by bisection under nodes whose safe bound sits 0.158 below the incumbent: TIME_LIMIT
// (2.2M nodes in 30 s, 2 threads deterministic, on the Mac). With the error-free bound the nodes close: OPTIMAL at
// -235.0541 in 4 nodes. MILP_INT_CLOSE (T-0211, rule 2; on by default since T-0286) closes these nodes by itself, so
// it is off here: the test is the switch's alone. The switch off runs to a node limit, not the clock.
TEST(lp_safe_exact_t0162_margin_mip) {
  const NoOffsetTol pinned;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0162_tight_row683.mps");
  const milp_test::ScopedEnv no_close("MILP_INT_CLOSE", "0");
  set_implbd_margin(1);
  for (int mode = 0; mode < 3; ++mode) {  // 2: the bound error-free, as at 1
    SafeExact sw(mode);
    SolverParams p;
    p.verbosity = 0;
    p.threads = 2;
    p.deterministic = true;
    p.mip_rel_gap = 0.0;
    p.mip_abs_gap = 1e-9;
    p.time_limit = 60.0;
    p.node_limit = 20000;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const SolveResult r = solve(m, p);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  switch %d: %s, objective %.10g, %lld nodes; %lld LPs confirmed error-free, %lld conflicts and %lld"
                " fixings left out\n", mode, to_string(r.status), r.objective, r.stats.nodes,
                c1.exact_confirmed - c0.exact_confirmed, c1.exact_unlearned - c0.exact_unlearned,
                c1.exact_unfixed - c0.exact_unfixed);
    // At an LP that only the error-free bound confirms, nothing is learned or fixed in plain arithmetic (T-0507).
    CHECK((c1.exact_confirmed > c0.exact_confirmed) == (mode != 0));
    CHECK((c1.exact_unlearned + c1.exact_unfixed > c0.exact_unlearned + c0.exact_unfixed) == (mode != 0));
    CHECK(r.has_solution);
    CHECK(r.objective >= -235.0555);
    CHECK(r.objective <= -235.053);
    if (mode == 0) {
      CHECK(r.status == Status::NodeLimit);
    } else {
      CHECK(r.status == Status::Optimal);
      CHECK(r.stats.nodes <= 100);
    }
  }
  set_implbd_margin(-1);
}

// T-0523, T-0526: the near_parallel fuzz model 1430005 #2768 (T-0511's run 4b; optimum -2.683730859). Its equation r1
// has coefficients 488018.9999999702 and -488019 (terms of 3.3e13 at the optimum), which its feasible points meet only
// with an integer column fractional by about 6e-8. At MILP_LP_SAFE_EXACT=1 rays that only the error-free check
// accepts, at 1.1 times ray_tolerance (which gives integer columns no slack), closed every node holding such a point:
// no solution in 60 s, 100k nodes, on x86-64 and arm64 alike. At 2, the default (the bound error-free, the Farkas check
// plain), and at 0: OPTIMAL in 67 nodes, as v0.17.0. Not deterministic: that mode's root takes 0.9 s here (twice:
// the postsolved point misses a row, and the model is solved again without presolve) where the default takes 0.07 s.
// The statuses here and in the next two tests are the search's: the returned point misses r1 by 0.0030, and the answer
// check (MILP_ANSWER_EXACT, on by default since T-0670) makes the OPTIMAL a NUMERIC.
TEST(lp_safe_exact_near_parallel2768) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0526_near_parallel2768.mps");
  for (const int mode : {2, 0}) {
    SafeExact sw(mode);
    for (unsigned seed = 0; seed < 3; ++seed) {
      SolverParams p;
      p.verbosity = 0;
      p.threads = 1;
      p.seed = seed;
      p.time_limit = 60.0;
      p.node_limit = 5000;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      bool checked = false;
      const SolveResult r = milp_test::solve_unchecked(m, p, &checked);
      std::printf("  switch %d, seed %u: %s%s, objective %.10g, %lld nodes\n", mode, seed, to_string(r.status),
                  checked ? " (NUMERIC by the answer check)" : "", r.objective,
                  static_cast<long long>(r.stats.nodes));
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -2.683730859, 1e-6);
      CHECK(r.stats.nodes < 2000);
    }
  }
}

// T-0524: the same model at MILP_LP_SAFE_EXACT=1 with MILP_RAY_INT_TOL=1. The rays that closed every node holding its
// optimum (c1 = 68183050.00000006) have an error-free margin of 1.1 times ray_tolerance without the integer columns and
// a thirtieth of it with them: refused, the nodes are branched on, and the solve finishes as at 2 (T-0523's prototype:
// 67 nodes, v0.17.0's count). Without the switch, at 1, a short run has no solution. That arm runs with
// MILP_LATTICE_PAIR=0: the lattice step (default since T-0590) finds the optimum at the root and the fault it shows
// no longer appears. The refused rays are in the solve again without presolve, which MILP_INC_ORIG=1 (default since
// T-1092) spares: 0 here; the next test has the defaults.
TEST(lp_safe_exact_ray_int_tol_near_parallel2768) {
  const milp_test::ScopedEnv inc_orig("MILP_INC_ORIG", "0");
  // MILP_OBJ_STEP (on by default since T-1317) ends the search before such a ray at 4 threads
  const milp_test::ScopedObjStep step_off(0);
  // so do the cuts that MILP_CUT_OFF_KEEP keeps (on since T-1389): the same optimum, and no such ray
  const milp_test::ScopedSwitch keep_off(OnceSwitch::CutOffKeep, 0.0);
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0526_near_parallel2768.mps");
  SafeExact sw(1);
  const auto params = [](int threads, unsigned seed, long long nodes) {
    SolverParams p;
    p.verbosity = 0;
    p.threads = threads;
    p.seed = seed;
    p.time_limit = 60.0;
    p.node_limit = nodes;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    return p;
  };
  {
    RayIntTol off(0);
    set_lattice_pair_mode(0);
    const SolveResult r = milp_test::solve_unchecked(m, params(1, 0, 300));
    set_lattice_pair_mode(-1);
    std::printf("  MILP_RAY_INT_TOL 0: %s, %s, %lld nodes\n", to_string(r.status),
                r.has_solution ? "a solution" : "no solution", static_cast<long long>(r.stats.nodes));
    CHECK(r.status != Status::Optimal);
  }
  RayIntTol on(1);
  for (const int threads : {1, 4}) {
    for (unsigned seed = 0; seed < (threads == 1 ? 3u : 1u); ++seed) {
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult r = milp_test::solve_unchecked(m, params(threads, seed, 5000));
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  MILP_RAY_INT_TOL 1, %d threads, seed %u: %s, objective %.10g, %lld nodes; %lld rays refused for"
                  " the integers\n", threads, seed, to_string(r.status), r.objective,
                  static_cast<long long>(r.stats.nodes), c1.ray_int_refused - c0.ray_int_refused);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -2.683730859, 1e-6);
      CHECK(r.stats.nodes < 2000);
      CHECK(c1.ray_int_refused > c0.ray_int_refused);
    }
  }
}

// T-0530: the defaults (MILP_LP_SAFE_EXACT=1 with MILP_RAY_INT_TOL=1) are that pair: #2768 finishes with nothing set.
// Its refused rays are those of the solve again without presolve: none since MILP_INC_ORIG=1 (T-1092) spares it, and none
// there either with MILP_CUT_OFF_KEEP (on since T-1389), so that case runs without it.
TEST(lp_safe_exact_default_near_parallel2768) {
  if (std::getenv("MILP_LP_SAFE_EXACT") != nullptr || std::getenv("MILP_RAY_INT_TOL") != nullptr) return;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0526_near_parallel2768.mps");
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  p.node_limit = 5000;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  for (const char* inc_orig : {static_cast<const char*>(nullptr), "0"}) {
    const milp_test::ScopedEnv env("MILP_INC_ORIG", inc_orig);
    milp_test::ScopedSwitch keep;
    if (inc_orig) keep.set(OnceSwitch::CutOffKeep, 0.0);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const SolveResult r = milp_test::solve_unchecked(m, p);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  MILP_INC_ORIG %s: %s, objective %.10g, %lld nodes; %lld rays refused for the integers\n",
                inc_orig ? inc_orig : "not set", to_string(r.status), r.objective, static_cast<long long>(r.stats.nodes),
                c1.ray_int_refused - c0.ray_int_refused);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -2.683730859, 1e-6);
    CHECK(r.stats.nodes < 2000);
    CHECK(!inc_orig || c1.ray_int_refused > c0.ray_int_refused);
  }
}
