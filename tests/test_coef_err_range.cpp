// MILP_COEF_ERR_RANGE (T-0772; off): what the stored coefficients leave out of a row enters its recorded rounding at the
// size its columns can still have, not at the one they had when the coefficient was rounded.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;

namespace {

constexpr double kEps = 0x1p-52;
constexpr double kWide = 0x1p28;  // the range a column has when its coefficient is rounded

// One presolve: the bounds it leaves z (kept, with w1 and w2, by two rows that nothing else touches), and its counts.
struct Bounds {
  double lb = -kInf, ub = kInf;
  long long count = 0;
  PresolveStats stats;
};
Bounds bounds_of(const Model& m, Index z, const PresolveOptions& o) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  Bounds r;
  const long long total = Presolver::coef_err_range_total();
  REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  r.stats = pre.stats();
  r.count = r.stats.coef_err_range;
  CHECK_EQ(Presolver::coef_err_range_total() - total, r.count);
  const auto& map = pre.col_map();
  for (size_t k = 0; k < map.size(); ++k) {
    if (map[k] == z) r.lb = pre.reduced().col_lb[k], r.ub = pre.reduced().col_ub[k];
  }
  return r;
}

// Presolve's singleton rows and fixed columns only; each test adds the steps it is about.
PresolveOptions bare() {
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.dual_fixing = o.aggregation = o.substitution = false;
  o.probing = o.parallel_cols = o.dominated_cols = o.dual_aggregation = o.sparsify = o.group_prop = false;
  o.int_divisors = o.keep_members = o.lift_live = false;
  return o;
}

struct Mini {
  ModelBuilder b;
  Index col(double cost, double lb, double ub, VarType t = VarType::Continuous) {
    return b.add_col("c" + std::to_string(b.model().num_cols()), cost, lb, ub, t);
  }
  Index wide(VarType t = VarType::Continuous) { return col(0.0, -kWide, kWide, t); }
  void row(double lb, double ub, const std::vector<std::pair<Index, double>>& coefs) {
    const Index r = b.add_row("r" + std::to_string(b.model().num_rows()), lb, ub);
    for (const auto& [j, v] : coefs) b.add_coef(r, j, v);
  }
  Index z() {  // a free column that stays, parallel to no other
    const Index j = col(0.0, -kInf, kInf), w1 = col(0.0, -kInf, kInf), w2 = col(0.0, -kInf, kInf);
    row(-1e15, 1e15, {{j, 1.0}, {w1, 1.0}, {w2, 1.0}});
    row(-1e15, 1e15, {{w1, 1.0}, {w2, -1.0}});
    return j;
  }
  // Closes the sum of `of` to [lo, hi], some rounds from now: lo - u <= sum <= hi + u, 0 <= u <= u2, .., the last one
  // <= 0. In this order a round's pass over the rows closes one column of the chain.
  void late(const std::vector<std::pair<Index, double>>& of, double lo, double hi, int rounds = 4) {
    Index u = col(1.0, 0.0, kInf);
    std::vector<std::pair<Index, double>> up = of, low = of;
    up.push_back({u, -1.0}), low.push_back({u, 1.0});
    row(-kInf, hi, up);
    row(lo, kInf, low);
    for (int k = 1; k < rounds; ++k) {
      const Index next = col(1.0, 0.0, kInf);
      row(-kInf, 0.0, {{u, 1.0}, {next, -1.0}});
      u = next;
    }
    row(-kInf, 0.0, {{u, 1.0}});
  }
  void late(Index x, double v, int rounds = 4) { late({{x, 1.0}}, v, v, rounds); }
};

// What the two settings of the switch leave z, against its exact bound: on, not inside it, not further out than without
// it, and nearly all of what the bound was too far out is gone.
struct Tally {
  long long PresolveStats::*step = nullptr;  // the step that the test is about: `stepped`, the cases where both took it
  double left = 1e-3;                        // the share of the distance that may stay
  double allow = 0.0;                        // what else may stay
  int cases = 0, loose = 0, counted = 0, stepped = 0;
  explicit Tally(long long PresolveStats::*s = nullptr, double l = 1e-3) : step(s), left(l) {}
  void add(const char* what, const Model& m, Index z, PresolveOptions o, double exact, bool upper) {
    o.fixed_value_err = true;
    o.coef_err_range = false;
    const Bounds off = bounds_of(m, z, o);
    o.coef_err_range = true;
    const Bounds on = bounds_of(m, z, o);
    CHECK_EQ(off.count, 0);
    const double s = upper ? 1.0 : -1.0;
    const double b_off = s * (upper ? off.ub : off.lb), b_on = s * (upper ? on.ub : on.lb), e = s * exact;
    const double tol = 8.0 * kEps * std::max({1.0, std::abs(b_off), std::abs(e)});
    if (!CHECK(std::isfinite(b_off) && std::isfinite(b_on) && b_off >= e - tol && b_on >= e - tol &&
               b_on <= b_off + tol && b_on - e <= left * (b_off - e) + allow + tol)) {
      std::printf("  %s: bound %.17g, with the switch %.17g, exactly %.17g (count %lld)\n", what, s * b_off, s * b_on, exact,
                  on.count);
    }
    ++cases;
    loose += b_off > e + 2.0 * allow + 1e3 * tol;
    counted += on.count > 0;
    stepped += step && off.stats.*step > 0 && on.stats.*step > 0;
  }
  // Every case had a bound too far out without the switch, and the switch at work.
  void check() const {
    CHECK(cases > 0);
    CHECK_EQ(loose, cases);
    CHECK_EQ(counted, cases);
    if (step) CHECK_EQ(stepped, cases);
  }
};

// (t - c x) / d where a x = s.
double bound_at(double a, double s, double c, double t, double d) {
  ExactSum e;
  e.add(a, t), e.add(-c, s);
  return e.value() / (a * d);
}

// p x + q y = r, with |q| the larger one (y is eliminated), and a x + b y in another row.
struct Two {
  double p, q, r, a, b;
  // q times the other row with y = (r - p x) / q in it: x's coefficient, and the side that goes with s.
  double coef() const { return a * q - b * p; }
  double side(double s) const { return q * s - b * r; }
};
const Two kTwo[] = {{3, 7, 11, 2, 5},     {5, 49, -100, 13, 23},  {-9, 61, 250, 2, -31}, {7, -25, 3, 9, 19},
                    {11, 83, 77, -13, 47}, {1, 3, -500, 5, 1},     {10, 21, 8, -4, 17},   {-3, -13, 400, 6, 29}};

}  // namespace

TEST(coef_err_range_substitution) {
  // ratio 7562 #6025: y = (r - p x) / q goes into a x + b y = s, where x's new coefficient is rounded while x has its
  // whole range. The row then fixes x, where that rounding is next to nothing, and c x + d z <= t is z's row: exactly
  // z <= (t - c x) / d. y by the substitution or the aggregation step; the second row in large numbers as well.
  for (const bool agg : {false, true}) {
    Tally t(agg ? &PresolveStats::aggregations : &PresolveStats::substitutions);
    for (const Two& w : kTwo) {
      for (const double s : {1.0, -270.0, 1001.0}) {
        for (const double k : {1.0, 12582917.0}) {
          for (const double c : {0x1p24, -0x3p22}) {
            for (const double d : {0.375, -0.5}) {
              const double side = std::round(c * (w.side(s) / w.coef())) + 2.5;
              Mini m;
              const Index x = m.wide(), y = m.col(0.0, -0x1p32, 0x1p32), z = m.z();
              m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
              m.row(k * s, k * s, {{x, k * w.a}, {y, k * w.b}});
              m.row(-kInf, side, {{x, c}, {z, d}});
              PresolveOptions o = bare();
              (agg ? o.aggregation : o.substitution) = true;
              t.add(agg ? "aggregation" : "substitution", m.b.build(), z, o, bound_at(w.coef(), w.side(s), c, side, d),
                    d > 0.0);
            }
          }
        }
      }
    }
    t.check();
  }
}

TEST(coef_err_range_substituted_twice) {
  // y2 = (r2 - p2 y) / q2 goes into a x + b y + b2 y2 = s: y's coefficient there is rounded. Then y = (r - p x) / q does,
  // and what the row left out of y is a term of x from now on: at y's own bounds it would stay at its first size.
  Tally t(&PresolveStats::substitutions);
  for (const Two& w : kTwo) {
    for (const Two& v : kTwo) {
      const double p2 = v.p, q2 = v.q, r2 = v.r, b2 = v.b, s = 37.0, c = 0x5p22, d = 0.375;
      // q q2 times the row: (a q q2 - p (b q2 - b2 p2)) x = s q q2 - b2 r2 q - r (b q2 - b2 p2).
      const double b = w.b * q2 - b2 * p2, coef = w.a * w.q * q2 - w.p * b;
      const double of = s * w.q * q2 - b2 * r2 * w.q - w.r * b;
      if (b == 0.0 || std::abs(coef) < 100.0) continue;
      const double side = std::round(c * (of / coef)) + 2.5;
      Mini m;
      const Index x = m.wide(), y = m.col(0.0, -0x1p32, 0x1p32), y2 = m.col(0.0, -0x1p36, 0x1p36), z = m.z();
      m.row(r2, r2, {{y, p2}, {y2, q2}});
      m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
      m.row(s, s, {{x, w.a}, {y, w.b}, {y2, b2}});
      m.row(-kInf, side, {{x, c}, {z, d}});
      PresolveOptions o = bare();
      o.substitution = true;
      t.add("substituted twice", m.b.build(), z, o, bound_at(coef, of, c, side, d), true);
    }
  }
  CHECK(t.cases >= 40);
  t.check();
}

TEST(coef_err_range_wider_by_the_equation) {
  // As before, but y has bounds of its own, far inside the ones that its equation gives it (which stays as x's row). The
  // term in x is the larger one at first: the record keeps the smaller, and what x's bounds then take off the list counts
  // only once it is below that. x (an integer column: not itself the one that goes) is closed later, with a x + b y +
  // b2 y2 + d z <= s as z's row.
  Tally t(&PresolveStats::substitutions);
  for (const Two& w : kTwo) {
    for (const Two& v : kTwo) {
      for (const double at : {3.0, -11.0}) {
        for (const double few : {0x1p10, 0x1p16}) {
          const double p2 = v.p, q2 = v.q, r2 = v.r, b2 = v.b, s = 37.0, d = 0x1p-10;
          const double b = w.b * q2 - b2 * p2, coef = w.a * w.q * q2 - w.p * b;
          const double of = s * w.q * q2 - b2 * r2 * w.q - w.r * b;
          if (b == 0.0) continue;
          Mini m;
          const Index x = m.wide(VarType::Integer), y = m.col(0.0, -few, few);
          const Index y2 = m.col(0.0, -0x1p36, 0x1p36), z = m.z();
          m.row(r2, r2, {{y, p2}, {y2, q2}});
          m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
          m.row(-kInf, s, {{x, w.a}, {y, w.b}, {y2, b2}, {z, d}});
          m.late(x, at);
          PresolveOptions o = bare();
          o.substitution = true;
          ExactSum e;  // q q2 d z <= of - coef x
          e.add(of), e.add(-coef, at);
          t.add("wider by the equation", m.b.build(), z, o, e.value() / (w.q * q2 * d), true);
        }
      }
    }
  }
  CHECK(t.cases >= 160);
  t.check();
}

TEST(coef_err_range_propagation) {
  // a x + b y + d z + u / 1024 <= s with u in [0, 1]: propagation bounds z, y being substituted out and x (an integer
  // column) closed to two values later. Its own allowance, 1e-12 of the row's terms, stays.
  Tally t(&PresolveStats::substitutions, 0.5);
  for (const Two& w : kTwo) {
    for (const double at : {3.0, -11.0}) {
      for (const double d : {0x1p-6, -0x1p-6}) {
        const double s = 37.0;
        Mini m;
        const Index x = m.wide(VarType::Integer), y = m.col(0.0, -0x1p32, 0x1p32), z = m.z(), u = m.col(0.0, 0.0, 1.0);
        m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
        m.row(-kInf, s, {{x, w.a}, {y, w.b}, {z, d}, {u, 0x1p-10}});
        m.late({{x, 1.0}}, at, at + 1.0);
        PresolveOptions o = bare();
        o.substitution = o.bound_tightening = true;
        // d z <= (side(s) - coef x) / q, the most over x.
        const double v0 = (w.side(s) - w.coef() * at) / w.q, v1 = (w.side(s) - w.coef() * (at + 1.0)) / w.q;
        t.add("propagation", m.b.build(), z, o, std::max(v0, v1) / d, d > 0.0);
      }
    }
  }
  t.check();
}

TEST(coef_err_range_propagated_bound) {
  // The bound of a continuous column that propagation makes of a row: M in doubles, exactly M - g |q / coef| from
  // |coef / q| x + g v >= |coef / q| M with v <= 1 (or the mirror image, an upper bound). x goes there by dual fixing
  // once v is closed, and what its value is off enters c x + d z <= side: the term of x in the first row is at M then.
  Tally t(&PresolveStats::substitutions);
  for (const Two& w : kTwo) {
    for (const double M : {1.0, -5.0, 7.0}) {
      for (const double g : {0x1p-40, 0x5p-42}) {
        for (const double up : {1.0, -1.0}) {  // x at its lower bound, at its upper one
          const double y0 = w.r, r = w.p * M + w.q * y0, s = w.a * M + w.b * y0;  // x = M, y = y0
          const double sg = w.coef() * w.q > 0.0 ? up : -up, c = up * 0x1p24, d = 3.0 * 0x1p-7, side = c * M + 0.1;
          Mini m;
          const Index x = m.wide(), y = m.col(0.0, -0x1p32, 0x1p32), v = m.col(1.0, 0.0, 1.0), z = m.z();
          m.row(r, r, {{x, w.p}, {y, w.q}});
          m.row(sg * s, kInf, {{x, sg * w.a}, {y, sg * w.b}, {v, g}});
          m.row(-kInf, side, {{x, c}, {z, d}});
          m.late(v, 1.0);
          PresolveOptions o = bare();
          o.substitution = o.bound_tightening = o.dual_fixing = true;
          ExactSum e;  // |coef| d z <= |coef| (side - c M) + |c q| g
          const double k = std::abs(w.coef());
          e.add(k, side), e.add(-c * k, M), e.add(std::abs(c * w.q) * g);
          t.add("propagated bound", m.b.build(), z, o, e.value() / (k * d), true);
        }
      }
    }
  }
  t.check();
}

TEST(coef_err_range_forced_bound) {
  // The forcing row x + t <= M takes x to the value that propagation has just found for its other side, without
  // propagation's margin. What is off then is the rounding of x's own coefficient a - k p, of terms near 1e3 (sparsify:
  // it keeps the side and the record apart), and that is at M, not over the range that x had, 2^8. Where the most of that
  // term is at M anyway (its sign), the two settings agree.
  const double c0 = 0x1p8, d = 3.0 * 0x1p-7;  // (a row is not forced where a larger c pays for its slack)
  Tally t(&PresolveStats::sparsify_rows, 0.0);
  t.allow = c0 / d * (5.0 * 0x1p-43 + 0x1p8 * 4.0 * kEps);  // the term at M, and the rounding of x's value
  for (const double p : {0.1, 0.7, -1.3}) {
    for (const double k : {275.0, -550.0, 811.0}) {
      for (const double M : {5.0, -7.0}) {  // (a row with a side of 1 is not forced at propagation's margin)
        for (const double up : {1.0, -1.0}) {  // x at its lower bound, at its upper one
          const double r = 19.0, c = up * c0, side = c * M + 0.1, a = k * p + up, g = 0x1p-40;
          ExactSum coef, of;
          coef.add(a), coef.add(-k, p);
          const double s = coef.value() * M + k * r;
          of.add(s), of.add(-k, r);
          Mini m;
          const Index x = m.col(0.0, -0x1p8, 0x1p8), v = m.wide(), w = m.wide(), u = m.col(-1.0, 0.0, 1.0), z = m.z();
          const Index h = m.col(0.0, 0.0, 1.0);  // (it keeps the row from being a singleton)
          m.row(r, r, {{x, p}, {v, 7.0}, {w, 11.0}});
          m.row(s, kInf, {{x, a}, {v, 7.0 * k}, {w, 11.0 * k}, {h, g}});
          m.row(-kInf, up * M, {{x, up}, {u, 1.0}});
          m.row(-kInf, side, {{x, c}, {z, d}});
          PresolveOptions o = bare();
          o.sparsify = o.bound_tightening = true;
          ExactSum e;  // coef d z against coef side - c (of - g)
          e.add(coef, side), e.add(of, -c), e.add(c * g);
          t.add("forced bound", m.b.build(), z, o, e.value() / (coef.value() * d), true);
        }
      }
    }
  }
  CHECK_EQ(t.stepped, t.cases);
  CHECK(t.loose >= 8);
}

TEST(coef_err_range_sparsify) {
  // e: p x + 7 v + 11 w = r times -k goes into a x + 7 k v + 11 k w = s, with p no short double: x's coefficient a - k p
  // is rounded over x's whole range, and the row then closes x. Where sparsify_tol divides the row, the list with it.
  for (const bool divided : {false, true}) {
    Tally t(divided ? &PresolveStats::sparsify_scaled : &PresolveStats::sparsify_rows);
    for (const double p : {0.1, 0.7, -1.3}) {
      for (const double k : {2.75, -5.5, 0.625}) {
        if (divided && std::abs(k) < 1.0) continue;  // (a row that a factor of at least 1 went into is divided)
        for (const double a : {1.1, -3.7}) {
          for (const double c : {0x1p24, -0x3p23}) {
            const double r = 19.0, s = 100.0, d = 0.375;
            ExactSum coef, of;
            coef.add(a), coef.add(-k, p);
            of.add(s), of.add(-k, r);
            const double side = std::round(c * (of.value() / coef.value())) + 2.5;
            Mini m;
            const Index x = m.wide(), v = m.wide(), w = m.wide(), z = m.z();
            m.row(r, r, {{x, p}, {v, 7.0}, {w, 11.0}});
            m.row(s, s, {{x, a}, {v, 7.0 * k}, {w, 11.0 * k}});
            m.row(-kInf, side, {{x, c}, {z, d}});
            PresolveOptions o = bare();
            o.sparsify = true;
            o.sparsify_tol = divided;
            ExactSum e;  // coef d z against coef side - c of
            e.add(coef, side), e.add(of, -c);
            t.add(divided ? "sparsify, divided" : "sparsify", m.b.build(), z, o, e.value() / (coef.value() * d), true);
          }
        }
      }
    }
    t.check();
  }
}

TEST(coef_err_range_parallel_rows) {
  // a x + b y + l d z against one side, y substituted out, is l times the row k x + d z against another. One of the two
  // stays, the one with the larger coefficients, with the nearer side: that row's own or the other's, and then with what
  // the other's had left out and what its own coefficients leave out of it, and no longer with what its own side had left
  // out. x closes after the merge. Upper and lower sides; l < 0: one becomes the other.
  // The step finds the pair by a hash of llround(1e6 d / k), and k is an ulp off the substitution's own coefficient where
  // the compiler does not fuse that one (x86): no case may have 1e6 d / k at a half. With d = 2^-4 the nearest is 0.055
  // away; with 2^-6 two cases were at one (32812.5, 76562.5) and merged on arm64 only.
  Tally t(&PresolveStats::parallel_rows), plain(&PresolveStats::parallel_rows);
  for (const Two& w : kTwo) {
    for (const double l : {0.25, 0.3, 4.0, -0.25, -0.7, -3.0}) {
      for (const double at : {3.0, -11.0}) {
        for (const bool upper : {true, false}) {  // the side of z that the two rows bound
          const double s = 37.0, d = 0x1p-4, far = 1e7;
          const double hashed = std::abs(1e6 * d * l * w.q / w.coef());
          CHECK(std::abs(hashed - std::floor(hashed) - 0.5) > 0.01);
          const double f = w.b / w.q, k = std::fma(-f, w.p, w.a) / l;  // the substitution's coefficient over l
          auto model = [&](double side, double plain_side, Index* z) {
            Mini m;
            const Index x = m.wide(VarType::Integer), y = m.col(0.0, -0x1p32, 0x1p32);
            *z = m.z();
            const bool up = (l > 0.0) == upper;
            m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
            m.row(up ? -kInf : side, up ? side : kInf, {{x, w.a}, {y, w.b}, {*z, l * d}});
            m.row(upper ? -kInf : plain_side, upper ? plain_side : kInf, {{x, k}, {*z, d}});
            m.late(x, at, 6);
            return m.b.build();
          };
          PresolveOptions o = bare();
          o.substitution = o.parallel_rows = true;
          Index z = 0;
          {
            const Model m = model(s, upper ? far : -far, &z);
            ExactSum e;  // q l d z against side(s) - coef x
            e.add(w.side(s)), e.add(-w.coef(), at);
            t.add("parallel rows", m, z, o, e.value() / (w.q * l * d), upper);
          }
          if (std::abs(l) > 1.0) {  // the substitution's row stays and loses its own side
            const Model m = model((l > 0.0) == upper ? far : -far, s, &z);
            ExactSum e;  // d z against s - k x
            e.add(s), e.add(-k, at);
            plain.add("parallel rows, the plain row's side", m, z, o, e.value() / d, upper);
          }
        }
      }
    }
  }
  t.check();
  CHECK(plain.loose > 0);  // (l = 4 leaves nothing out of the plain row's side)
  CHECK_EQ(plain.counted, plain.cases);
  CHECK_EQ(plain.stepped, plain.cases);
}

TEST(coef_err_range_shifted_column) {
  // x's coefficient in z's row is rounded while x is about S, 8e8. K y2 - K x = -K S has y2 substituted out of a row
  // with a large F, so x is shifted to its bound first (keep_magnitude) and is a small number from then on. What the row
  // left out of S is not smaller for that.
  Tally t(&PresolveStats::mag_shifts, 1.0);
  for (const Two& w : kTwo) {
    for (const double S : {812531894.0, 603979781.0}) {
      for (const double at : {0.0, 5.0}) {
        const double K = 1024.0, F = 512.0 * K, d = 0x1p-6, s = 37.0;
        Mini m;
        const Index x = m.col(0.0, S, S + 0x1p20), y2 = m.col(0.0, -kInf, kInf), z = m.z(), far = m.z();
        const Index y = m.col(0.0, -0x1p34, 0x1p34);
        m.row(w.r, w.r, {{x, w.p}, {y, w.q}});
        m.row(-kInf, s, {{x, w.a}, {y, w.b}, {z, d}});
        m.row(-K * S, -K * S, {{y2, K}, {x, -K}});
        m.row(-kInf, 1e9, {{y2, F}, {far, 1.0}});
        m.late(x, S + at);
        PresolveOptions o = bare();
        o.substitution = true;
        ExactSum e;  // q d z <= side(s) - coef x
        e.add(w.side(s)), e.add(-w.coef(), S + at);
        t.add("shifted column", m.b.build(), z, o, e.value() / (w.q * d), true);
      }
    }
  }
  CHECK(t.cases > 0);
  CHECK_EQ(t.stepped, t.cases);
}

TEST(coef_err_range_parallel_columns) {
  // x1's coefficient in z's row is rounded over x1's range; x2's is twice the stored one. The two are then merged into
  // Y = x1 + 2 x2, which is closed at a small number, where x1 may still be anything in its range: the term stays.
  Tally t(&PresolveStats::parallel_cols, 1.0);
  for (const Two& w : kTwo) {
    for (const double at : {0.0, 9.0}) {
      const double s = 37.0, d = 0x1p-6, stored = std::fma(-(w.b / w.q), w.p, w.a);
      Mini m;
      const Index x1 = m.wide(), x2 = m.col(0.0, -kWide / 2, kWide / 2), y = m.col(0.0, -0x1p32, 0x1p32), z = m.z();
      m.row(w.r, w.r, {{x1, w.p}, {y, w.q}});
      m.row(-kInf, s, {{x1, w.a}, {x2, 2.0 * stored}, {y, w.b}, {z, d}});
      m.late({{x1, 1.0}, {x2, 2.0}}, at, at, 6);
      PresolveOptions o = bare();
      o.substitution = o.parallel_cols = true;
      // x1 + 2 x2 = at: d z <= s - b r / q - stored at - (coef / q - stored) x1, the most over x1 in its range.
      ExactSum left;  // q times what the stored coefficient leaves out
      left.add(w.coef()), left.add(-w.q, stored);
      ExactSum e;
      e.add(w.side(s)), e.add(-w.q * at, stored);
      const double most = std::abs(left.value()) * kWide;
      t.add("parallel columns", m.b.build(), z, o,
            (e.value() + std::copysign(most, w.q)) / (w.q * d), true);
    }
  }
  CHECK(t.cases > 0);
  CHECK_EQ(t.stepped, t.cases);
}

namespace {

// Whether presolve with options o keeps the point: it is one of the reduced problem, and postsolve gives it back.
bool keeps(const Model& m, const PresolveOptions& o, const std::vector<double>& point, PresolveStats& stats) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  const PresolveStatus status = pre.run(p, o, Logger(0));
  stats = pre.stats();
  if (status != PresolveStatus::Reduced) return false;
  const MipProblem& q = pre.reduced();
  std::vector<double> x, act(q.row_lb.size(), 0.0);
  for (size_t k = 0; k < pre.col_map().size(); ++k) {
    x.push_back(point[pre.col_map()[k]]);
    if (x[k] < q.col_lb[k] - 1e-6 || x[k] > q.col_ub[k] + 1e-6) return false;
    for (Index t = q.A.begin(static_cast<Index>(k)); t < q.A.end(static_cast<Index>(k)); ++t) act[q.A.index[t]] += q.A.value[t] * x[k];
  }
  for (size_t i = 0; i < act.size(); ++i) {
    if (act[i] < q.row_lb[i] - 1e-6 || act[i] > q.row_ub[i] + 1e-6) return false;
  }
  const std::vector<double> back = pre.postsolve(x);
  for (size_t j = 0; j < point.size(); ++j) {
    if (std::abs(back[j] - point[j]) > 1e-6 * std::max(1.0, std::abs(point[j]))) return false;
  }
  return true;
}

// A x + B y + (the row's other columns) <= s with p x + q y = 0: A is the double nearest to B p / q, so the row loses x
// with y, and what is left out of x over x's whole range moves its side out by up to 0.5, until x is closed at `at`.
struct Hidden {
  Mini m;
  std::vector<double> point;
  Hidden(const Two& w, double B, double at, double s, const std::vector<std::array<double, 4>>& cols, int ints) {
    const Index x = m.wide(VarType::Integer), y = m.col(0.0, -0x1p36, 0x1p36);
    point = {at, -w.p * at / w.q};
    std::vector<std::pair<Index, double>> row = {{x, B * w.p / w.q}, {y, B}};
    for (const auto& [cost, ub, coef, value] : cols) {  // (the last `ints` of them are integer)
      const bool integer = point.size() >= 2 + cols.size() - ints;
      row.push_back({m.col(cost, 0.0, ub, integer ? VarType::Integer : VarType::Continuous), coef});
      point.push_back(value);
    }
    m.row(0.0, 0.0, {{x, 0x1p16 * w.p}, {y, 0x1p16 * w.q}});  // (so that B / q is a factor that substitution takes)
    m.row(-kInf, s, row);
    m.late(x, at, 6);
  }
  Model model() {
    point.resize(m.b.model().num_cols(), 0.0);
    return m.b.build();
  }
};

}  // namespace

TEST(coef_err_range_steps_on_a_moved_side) {
  // A side that has moved out for x's range comes back in once x is closed. What a step made of the row in between must
  // hold there too: each step below meets a row that its rule fits as the side lies, by up to 0.5, and not exactly.
  struct Case {
    const char* what;
    void (*set)(PresolveOptions&);
    double s;
    std::vector<std::array<double, 4>> cols;  // cost, upper bound, coefficient, value
    int ints;
    bool kept;  // whether the point is one that the model needs, or one that it excludes
  };
  const std::vector<Case> cases = {
      // t + u >= 5.3, u the dearer one: t <= 5.3 by its dual bound, and (5.3, 0) is the optimum.
      {"dual bound", [](PresolveOptions& o) { o.dual_fixing = true; }, -5.3, {{1, 50, -1, 5.3}, {2, 3, -1, 0}}, 0, true},
      // t + u >= 5.3 with u <= 5.29 the cheaper one: t is needed for the last 0.01.
      {"dominated", [](PresolveOptions& o) { o.dominated_cols = true; }, -5.3, {{2, 50, -1, 0.01}, {1, 5.29, -1, 5.29}}, 0, true},
      // w + j - 6 k <= 0.5 with w <= 5.51: k = 1 leaves w at most 5.5 beside j = 1.
      {"dual aggregation", [](PresolveOptions& o) { o.dual_aggregation = true; }, 0.5,
       {{-10, 5.51, 1, 5.51}, {-1e-3, 1, 1, 0}, {1, 1, -6, 1}}, 2, true},
      // w + 20 t <= 25.3 with w <= 10: the row is t's side only, w stays free to 10 at t = 0 and to 5.3 at t = 1.
      {"coefficient, t = 0", [](PresolveOptions& o) { o.coef_tightening = true; }, 25.3, {{0, 10, 1, 10}, {0, 1, 20, 0}}, 1, true},
      {"coefficient, t = 1", [](PresolveOptions& o) { o.coef_tightening = true; }, 25.3, {{0, 10, 1, 5.3}, {0, 1, 20, 1}}, 1, true},
      // w + t <= 5.3 with w <= 2.6, t <= 2.71: not redundant.
      {"redundant", [](PresolveOptions&) {}, 5.3, {{0, 2.6, 1, 2.6}, {0, 2.71, 1, 2.71}}, 0, false},
  };
  for (const Case& c : cases) {
    for (const Two& w : kTwo) {
      for (const double B : {12582917.0, -100000007.0}) {
        for (const double at : {3.0, -11.0}) {
          Hidden h(w, B, at, c.s, c.cols, c.ints);
          const Model m = h.model();
          PresolveOptions o = bare();
          o.substitution = true;
          c.set(o);
          o.coef_err_range = true;
          PresolveStats st;
          if (!CHECK(keeps(m, o, h.point, st) == c.kept)) {
            std::printf("  %s: p %g q %g B %g at %g\n", c.what, w.p, w.q, B, at);
          }
          CHECK(st.substitutions > 0 && st.coef_err_range > 0);
        }
      }
    }
  }
}

TEST(coef_err_range_exact_coefficients) {
  // A substitution without rounding has nothing to take again: no count, the same bounds. And an infinite side has no
  // record: the count stays 0 where the other one's is exact.
  for (const bool agg : {false, true}) {
    Mini m;
    const Index x = m.wide(), y = m.col(0.0, -0x1p32, 0x1p32), z = m.z();
    m.row(11.0, 11.0, {{x, 3.0}, {y, 4.0}});
    m.row(7.0, 7.0, {{x, 2.0}, {y, 5.0}});
    m.row(-kInf, 1e7, {{x, 0x1p20}, {z, 0.375}});
    PresolveOptions o = bare();
    (agg ? o.aggregation : o.substitution) = true;
    const Model model = m.b.build();
    const Bounds off = bounds_of(model, z, o);
    o.coef_err_range = true;
    const Bounds on = bounds_of(model, z, o);
    CHECK_EQ(on.count, 0);
    CHECK(std::isfinite(on.ub));
    CHECK_EQ(on.ub, off.ub);
    CHECK_EQ(on.lb, off.lb);
  }
}

TEST(coef_err_range_model) {
  // ratio 7562 #6025, the whole solve: with MILP_FIXED_VALUE_ERR alone a side of row 0 moves out by 0.255 and the point
  // misses the row (the answer then comes from a solve without presolve); with this switch beside it the model is solved.
  // As shipped MILP_SINGLETON_OUT (on since T-0938) moves the singleton rows' bounds outward as well, and the point misses
  // a row by 2.4e-6: NUMERIC, or right, and never another verdict (INFEASIBLE with MILP_FARKAS_FREE_TOL=0).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0772_ratio6025.mps");
  const double opt = 4915970552628356.0;
  const milp_test::ExactOptimum e = milp_test::exact_optimum(m);
  if (e.why.empty()) CHECK(std::abs(e.high - opt) <= 1.0);
  const milp_test::ScopedEnv value("MILP_FIXED_VALUE_ERR", "1"), on("MILP_COEF_ERR_RANGE", "1");
  for (int s = 0; s < 8; ++s) {
    const bool shipped = s & 4;
    const milp_test::ScopedEnv out("MILP_SINGLETON_OUT", shipped ? nullptr : "0");
    SolverParams p;
    p.verbosity = 0;
    p.threads = s & 1 ? 4 : 1;
    p.deterministic = s & 2;
    p.time_limit = 30.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const long long n0 = Presolver::coef_err_range_total();
    const SolveResult r = solve(m, p);
    CHECK(Presolver::coef_err_range_total() > n0);
    const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-9 * opt;
    if (!CHECK(right || (shipped && r.status == Status::NumericalError))) {
      std::printf("  setting %d: %s %.17g\n", s, to_string(r.status), r.objective);
    }
  }
}

TEST(coef_err_range_option) {
  CHECK(PresolveOptions{}.coef_err_range);  // on by default since T-0830
  milp_test::ScopedEnv env("MILP_COEF_ERR_RANGE", nullptr);
  CHECK(PresolveOptions::from_env().coef_err_range);
  env.set("MILP_COEF_ERR_RANGE", "1");
  CHECK(PresolveOptions::from_env().coef_err_range);
  env.set("MILP_COEF_ERR_RANGE", "0");
  CHECK(!PresolveOptions::from_env().coef_err_range);
}
