// MILP_FIXED_VALUE_ERR (T-0756; off): the rounding of a fixed continuous column's own value enters the records of the
// rows it goes into, so that a later singleton row gives its column no bound inside the exact one.

#include <algorithm>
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
  const long long total = Presolver::fixed_value_err_total();
  REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  r.stats = pre.stats();
  r.count = r.stats.fixed_value_err;
  CHECK_EQ(Presolver::fixed_value_err_total() - total, r.count);
  const auto& map = pre.col_map();
  for (size_t k = 0; k < map.size(); ++k) {
    if (map[k] == z) r.lb = pre.reduced().col_lb[k], r.ub = pre.reduced().col_ub[k];
  }
  return r;
}

// Presolve's singleton rows and fixed columns only; each test adds the steps it is about. A singleton row's quotient is
// kept as rounded: moved outward (singleton_out, on by default since T-0938) it hides the loss that the record is about,
// and an equation of two such quotients fixes nothing. Tally::add runs that setting beside the two.
PresolveOptions bare() {
  PresolveOptions o;
  o.singleton_out = false;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.dual_fixing = o.aggregation = o.substitution = false;
  o.probing = o.parallel_cols = o.dominated_cols = o.dual_aggregation = o.sparsify = o.group_prop = false;
  o.int_divisors = o.keep_members = o.lift_live = false;
  return o;
}

struct Mini {
  ModelBuilder b;
  Index col(double cost, double lb, double ub) {
    return b.add_col("c" + std::to_string(b.model().num_cols()), cost, lb, ub);
  }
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
};

// What the two settings of the switch leave z, against its exact bound: on, not inside it, and never further out than
// the further of the exact bound and the one without the switch (the record is the error itself, not an allowance).
struct Tally {
  long long PresolveStats::*step = nullptr;  // the step that the test is about: `stepped`, the cases where both took it
  int cases = 0, cut = 0, counted = 0, stepped = 0;
  explicit Tally(long long PresolveStats::*s = nullptr) : step(s) {}
  void add(const char* what, const Model& m, Index z, PresolveOptions o, double exact, bool upper) {
    o.fixed_value_err = false;
    const Bounds off = bounds_of(m, z, o);
    o.fixed_value_err = true;
    const Bounds on = bounds_of(m, z, o);
    CHECK_EQ(off.count, 0);
    const double s = upper ? 1.0 : -1.0;
    const double b_off = s * (upper ? off.ub : off.lb), b_on = s * (upper ? on.ub : on.lb), e = s * exact;
    const double tol = 8.0 * kEps * std::max({1.0, std::abs(b_off), std::abs(e)});
    if (!CHECK(std::isfinite(b_off) && std::isfinite(b_on) && b_on >= e - tol && b_on <= std::max(b_off, e) + tol)) {
      std::printf("  %s: bound %.17g, with the switch %.17g, exactly %.17g (count %lld)\n", what, s * b_off, s * b_on, exact,
                  on.count);
    }
    // As shipped, the quotients moved outward too: maybe further out, maybe no bound at all, never inside the exact one.
    o.singleton_out = true;
    const Bounds out = bounds_of(m, z, o);
    const double b_out = s * (upper ? out.ub : out.lb);
    if (!CHECK(b_out >= e - tol)) {
      std::printf("  %s: bound %.17g with singleton_out too, exactly %.17g\n", what, s * b_out, exact);
    }
    ++cases;
    cut += b_off < e - 1e6 * tol;  // the bound without the switch is inside the exact one, by far more than an ulp
    counted += on.count > 0;
    stepped += step && off.stats.*step > 0 && on.stats.*step > 0;
  }
};

struct Pair {
  double a, s;  // a x = s, whose quotient is no double
};
const Pair kPairs[] = {{3.0, 1.0},    {3.0, 2.0},    {5.0, 7.0},     {7.0, 11.0},      {7.0, 12.0},
                       {25.0, 18.0},  {49.0, 1001.0}, {380.5625, 2560.0}, {11.0, 5000.0}, {-3.0, 4.0},
                       {-7.0, 9.0},   {-25.0, -7.0}, {13.0, -100.0}, {3.0, -20000.0}};

}  // namespace

TEST(fixed_value_err_quotient) {
  // a x = s fixes x at the double nearest s / a, c x + d z <= t is then z's row: z <= (t - c s / a) / d exactly. And
  // the same by choice: a x <= s with a cost that puts x at that bound (dual fixing), c negative.
  Tally t;
  for (const bool early : {false, true}) {  // MILP_FIXED_SIDE_EXACT
    for (const Pair& q : kPairs) {
      for (const double c : {std::ldexp(5.0, 30), -std::ldexp(3.0, 28)}) {
        for (const double d : {std::ldexp(1.0, -10), -std::ldexp(1.0, -8)}) {
          for (const bool choice : {false, true}) {
            if (choice && c > 0.0) continue;
            const double side = std::round(c * (q.s / q.a)) + 3.0;
            Mini m;
            const Index x = m.col(choice ? -1.0 : 0.0, -kInf, kInf), z = m.z();
            m.row(choice && q.a > 0.0 ? -kInf : q.s, choice && q.a < 0.0 ? kInf : q.s, {{x, q.a}});
            m.row(-kInf, side, {{x, c}, {z, d}});
            PresolveOptions o = bare();
            o.dual_fixing = choice;
            o.fixed_side_exact = early;
            ExactSum e;  // a d z <= a side - c s
            e.add(q.a, side), e.add(-c, q.s);
            t.add(choice ? "quotient, by choice" : "quotient", m.b.build(), z, o, e.value() / (q.a * d), d > 0.0);
          }
        }
      }
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_chain) {
  // iint 6839 #2447's two steps: a x = s, then c x + y = t fixes y at t - c x with x's error c times in it, then
  // f y + d z <= u bounds z: exactly z <= (u - f (t - c s / a)) / d.
  Tally t;
  for (const bool early : {false, true}) {
    for (const Pair& q : kPairs) {
      for (const double c : {192.0, -std::ldexp(3.0, 9)}) {
        for (const double f : {std::ldexp(3.0, 28), -std::ldexp(1.0, 30)}) {
          const double side = std::round(c * (q.s / q.a)) + 2.0, d = std::ldexp(1.0, -8);
          const double u = std::round(f * (side - c * (q.s / q.a))) + 1.0;
          Mini m;
          const Index x = m.col(0.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z();
          m.row(q.s, q.s, {{x, q.a}});
          m.row(side, side, {{x, c}, {y, 1.0}});
          m.row(-kInf, u, {{y, f}, {z, d}});
          PresolveOptions o = bare();
          o.fixed_side_exact = early;
          ExactSum e;  // a d z <= a u - f a t + f c s
          e.add(q.a, u), e.add(-f * q.a, side), e.add(f * c, q.s);
          t.add("chain", m.b.build(), z, o, e.value() / (q.a * d), true);
        }
      }
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_aggregation) {
  // x <= s / a goes over to y by x + p y = q (p = 1/2: x is the one eliminated): y >= (q - s / a) / p, where the cost puts
  // y; c y + d z <= t is then z's row. agg_round (on by default) moves y's bound out by its rounding, so that the stored
  // row is the wider one: nothing to cure, and the switch changes nothing. Without it the bound is inside as often as not.
  for (const bool widened : {false, true}) {
    Tally t;
    for (const Pair& q : kPairs) {
      for (const double rhs : {0.0, 17.0, -3.0}) {
        const double p = 0.5, c = std::ldexp(3.0, 29), d = std::ldexp(1.0, -9);
        const double side = std::round(c * ((rhs - q.s / q.a) / p)) + 2.0;
        Mini m;
        const Index x = m.col(0.0, -kInf, kInf), y = m.col(1.0, -kInf, kInf), z = m.z();
        m.row(q.a > 0.0 ? -kInf : q.s, q.a > 0.0 ? q.s : kInf, {{x, q.a}});
        m.row(rhs, rhs, {{x, 1.0}, {y, p}});
        m.row(-kInf, side, {{y, c}, {z, d}});
        PresolveOptions o = bare();
        o.aggregation = o.dual_fixing = true;
        o.agg_round = widened;
        ExactSum e;  // a p d z <= a p side - c (a q - s)
        e.add(q.a * p, side), e.add(-c * q.a, rhs), e.add(c, q.s);
        t.add(widened ? "aggregation, widened" : "aggregation", m.b.build(), z, o, e.value() / (q.a * p * d), true);
      }
    }
    CHECK(widened ? t.cut == 0 : t.cut >= t.cases / 8);
    CHECK_EQ(t.counted, t.cases);
  }
}

TEST(fixed_value_err_substitution) {
  // x <= s / a is substituted out of the equation c x + d z = t, which stays as z's row with x's bound in its side:
  // z >= (t - c s / a) / d for c, d > 0. No column is fixed here.
  Tally t;
  for (const Pair& q : kPairs) {
    if (std::abs(q.s / q.a) > 1e2) continue;  // a side of more than 1e12: not substituted (keep_magnitude)
    for (const double c : {std::ldexp(5.0, 30), -std::ldexp(3.0, 28)}) {
      for (const double d : {std::ldexp(1.0, -10), -std::ldexp(1.0, -8)}) {
        const double side = std::round(c * (q.s / q.a)) + 3.0;
        Mini m;
        const Index x = m.col(0.0, -kInf, kInf), z = m.z();
        m.row(q.a > 0.0 ? -kInf : q.s, q.a > 0.0 ? q.s : kInf, {{x, q.a}});
        m.row(side, side, {{x, c}, {z, d}});
        PresolveOptions o = bare();
        o.substitution = true;
        ExactSum e;  // a d z against a t - c s
        e.add(q.a, side), e.add(-c, q.s);
        t.add("substitution", m.b.build(), z, o, e.value() / (q.a * d), (c > 0.0) != (d > 0.0));
      }
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_closed_domain) {
  // iint 6839 #7199: k x + g y = k M with y in [0, 1]: x <= M exactly, and x >= M - g / k, whose nearest double is M too,
  // so that x is fixed at M. With y = 1 the next row leaves z more: z <= (t - c (M - g / k)) / d. (d is no power of two:
  // an implied bound for z that is an integer would be taken without a margin.)
  Tally t;
  for (const bool early : {false, true}) {
    for (const double M : {1048576.0, 1048577.0, 3145728.0}) {
      for (const double k : {1.0, 1.5, 1.9609375}) {
        for (const double g : {std::ldexp(1.0, -36), std::ldexp(5.0, -38)}) {
          const double c = std::ldexp(1.0, 18), d = std::ldexp(3.0, -17), side = c * M + std::ldexp(1.0, -8);
          Mini m;
          const Index x = m.col(0.0, -kInf, kInf), y = m.col(0.0, 0.0, 1.0), z = m.z();
          m.row(k * M, k * M, {{x, k}, {y, g}});
          m.row(-kInf, side, {{x, c}, {z, d}});
          PresolveOptions o = bare();
          o.bound_tightening = true;
          o.fixed_side_exact = early;
          ExactSum e;  // k d z <= k t - c k M + c g
          e.add(k, side), e.add(-c, k * M), e.add(c, g);
          t.add("closed domain", m.b.build(), z, o, e.value() / (k * d), true);
        }
      }
    }
  }
  CHECK_EQ(t.cut, t.cases);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_equation_with_a_range) {
  // s2 <= k x <= s, s2 the double below s: both quotients are stored as the same q, above the one and below the other.
  // c x + d v = t then fixes v, whose value has a range too, and f v + g z <= 0.1 needs its least for f > 0, its most
  // for f < 0: the equation's two records are not to be mixed up.
  Tally t;
  for (int i = 1; i < 32; i += 2) {
    const double k = 1.5 + i / 64.0;
    for (double s = std::ldexp(1.9, 20); s < std::ldexp(1.9, 20) + 40.0; s += 1.0) {
      const double s2 = std::nextafter(s, 0.0), q = s / k;
      if (s2 / k != q || !(std::fma(-q, k, s) > 0.0) || !(std::fma(-q, k, s2) < 0.0)) continue;
      for (const double c : {std::ldexp(3.0, 28), -std::ldexp(3.0, 28)}) {
        for (const double f : {1.0, -1.0}) {
          const double d = 0.0625, g = std::ldexp(1.0, -6), side = std::round(c * q) + 2.0;
          Mini m;
          const Index x = m.col(0.0, -kInf, kInf), v = m.col(0.0, -kInf, kInf), z = m.z();
          m.row(s2, s, {{x, k}});
          m.row(side, side, {{x, c}, {v, d}});
          m.row(-kInf, 0.1, {{v, f}, {z, g}});
          ExactSum e;  // k d g z <= 0.1 k d - f (k t - c k x), k x at s or at s2
          e.add(k * d, 0.1), e.add(-f * k, side), e.add(f * c, f * c > 0.0 ? s : s2);
          t.add("equation", m.b.build(), z, bare(), e.value() / (k * d * g), true);
        }
      }
    }
  }
  CHECK(t.cases >= 40);
  CHECK(t.cut >= t.cases / 2);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_parallel_columns) {
  // x1 <= s1 / a1 and x2 <= s2 / a2, parallel columns merged into y = x1 + 2 x2, which dual fixing then puts at its upper
  // bound: the first row holds it back until the second has bounded v, which is after the merge. -c y + d z <= t is then
  // z's row. parcol_round (on by default) moves y's bound out, as agg_round does.
  for (const bool widened : {false, true}) {
    Tally t(&PresolveStats::parallel_cols);
    for (const Pair& q : kPairs) {
      for (const Pair& r :{Pair{7.0, 5.0}, Pair{3.0, 100.0}, Pair{25.0, -3.0}}) {
        // The side + 2.1 and no large x1: propagation's first bound for z is then no integer, as above.
        if (q.a < 0.0 || std::abs(q.s / q.a) > 1e3) continue;
        const double c = std::ldexp(1.0, 30), d = std::ldexp(1.0, -9);
        const double most = q.s / q.a + 2.0 * (r.s / r.a), side = std::round(-c * most) + 2.1;
        Mini m;
        const Index x1 = m.col(0.0, -kInf, kInf), x2 = m.col(0.0, -kInf, kInf), v = m.col(0.0, -kInf, kInf);
        const Index u = m.col(0.0, 1.0, kInf), z = m.z();
        m.row(-kInf, most + 20.0, {{x1, 1.0}, {x2, 2.0}, {v, 1.0}});
        m.row(10.0, 10.0, {{v, 1.0}, {u, 2.0}});
        m.row(-kInf, q.s, {{x1, q.a}});
        m.row(-kInf, r.s, {{x2, r.a}});
        m.row(-kInf, side, {{x1, -c}, {x2, -2.0 * c}, {z, d}});
        PresolveOptions o = bare();
        o.parallel_cols = o.bound_tightening = o.dual_fixing = true;
        o.parcol_round = widened;
        ExactSum e;  // a1 a2 d z <= a1 a2 t + c a2 s1 + 2 c a1 s2
        e.add(q.a * r.a, side), e.add(c * r.a, q.s), e.add(2.0 * c * q.a, r.s);
        t.add(widened ? "parallel columns, widened" : "parallel columns", m.b.build(), z, o, e.value() / (q.a * r.a * d),
              true);
      }
    }
    CHECK(widened ? t.cut == 0 : t.cut >= t.cases / 8);
    CHECK_EQ(t.stepped, t.cases);
  }
}

TEST(fixed_value_err_forcing_row) {
  // x >= s / a and y >= (7 a - s) / a with x + y <= 7: a forcing row puts both at their bounds, here against z as well
  // as for it (c of either sign): z <= (t - c s / a) / d. MILP_FORCING_EXACT (on by default since T-0830) leaves a row
  // whose exact slack is not zero unforced, and nothing is fixed in it: off, its default before, every case is forced
  // and counted; on, every case is either counted or a row it kept.
  for (const bool fexact : {false, true}) {
    Tally t;
    int kept = 0;
    for (const Pair& q : kPairs) {
      for (const double c : {std::ldexp(1.0, 29), -std::ldexp(3.0, 27)}) {  // (more of it, and an ulp of slack forbids it)
        const double d = std::ldexp(1.0, -10), side = std::round(c * (q.s / q.a)) + 2.1, rest = 7.0 * q.a - q.s;
        Mini m;
        const Index x = m.col(0.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z();
        m.row(q.a > 0.0 ? q.s : -kInf, q.a > 0.0 ? kInf : q.s, {{x, q.a}});
        m.row(q.a > 0.0 ? rest : -kInf, q.a > 0.0 ? kInf : rest, {{y, q.a}});
        m.row(-kInf, 7.0, {{x, 1.0}, {y, 1.0}});
        m.row(-kInf, side, {{x, c}, {z, d}});
        PresolveOptions o = bare();
        o.bound_tightening = true;
        o.forcing_locks = 0;  // forced also where the bounds' rounding leaves the row a slack of an ulp
        o.forcing_exact = fexact;
        ExactSum e;  // a d z <= a t - c s
        e.add(q.a, side), e.add(-c, q.s);
        const Model model = m.b.build();
        t.add("forcing row", model, z, o, e.value() / (q.a * d), true);
        o.fixed_value_err = true;
        const Bounds on = bounds_of(model, z, o);
        kept += on.stats.forcing_exact_kept > 0;
        CHECK(on.count == 0 || on.stats.forcing_exact_kept == 0);
      }
    }
    CHECK(t.cut >= t.cases / 8);
    CHECK_EQ(t.counted + kept, t.cases);
    CHECK(fexact ? kept > 0 : kept == 0);
  }
}

TEST(fixed_value_err_dual_bound) {
  // x >= s / a with a cost. x + y >= s / a + 2 holds at that bound once propagation has y >= 7 (y + g >= 10, g <= 3), in
  // the round's order after the rows were looked at: the dual bound of x is its lower bound. Then z <= (t - c s / a) / d.
  // And the same turned round (w = -1). (d is no power of 2: propagation would find an integer bound on z, the spacing of
  // the doubles at c x over d, and takes one without its margin.)
  Tally t(&PresolveStats::dual_bounds);
  for (const Pair& q : kPairs) {
    for (const double w : {1.0, -1.0}) {
      const double c = std::ldexp(5.0 * w, 30), d = std::ldexp(3.0, -11), side = std::round(c * (q.s / q.a)) + 2.1;
      Mini m;
      const auto col = [&](double cost, double most) {
        return most < kInf ? m.col(cost, std::min(0.0, w * most), std::max(0.0, w * most)) : m.col(cost, -kInf, kInf);
      };
      const auto row = [&](bool least, double s, const std::vector<std::pair<Index, double>>& coefs) {
        m.row(least ? s : -kInf, least ? kInf : s, coefs);
      };
      const Index x = col(w, kInf), y = col(w, kInf), g = col(-w, 3.0), z = m.z();
      row(w * q.a > 0.0, q.s, {{x, q.a}});
      row(w > 0.0, q.s / q.a + 2.0 * w, {{x, 1.0}, {y, 1.0}});
      row(w > 0.0, 10.0 * w, {{y, 1.0}, {g, 1.0}});
      m.row(-kInf, side, {{x, c}, {z, d}});
      PresolveOptions o = bare();
      o.bound_tightening = o.dual_fixing = true;
      ExactSum e;
      e.add(q.a, side), e.add(-c, q.s);
      t.add("dual bound", m.b.build(), z, o, e.value() / (q.a * d), true);
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
  CHECK_EQ(t.stepped, t.cases);
}

TEST(fixed_value_err_dominated_column) {
  // x >= s / a is dominated by the cheaper v, which has no upper bound (v + x >= t0): x goes to its lower bound.
  Tally t(&PresolveStats::dominated);
  for (const Pair& q : kPairs) {
    for (const double c : {std::ldexp(5.0, 30), std::ldexp(3.0, 28)}) {
      const double d = std::ldexp(1.0, -10), side = std::round(c * (q.s / q.a)) + 3.0;
      Mini m;
      const Index x = m.col(2.0, -kInf, kInf), v = m.col(1.0, 0.0, kInf), z = m.z();
      m.row(q.a > 0.0 ? q.s : -kInf, q.a > 0.0 ? kInf : q.s, {{x, q.a}});
      m.row(std::ceil(q.s / q.a) + 5.0, kInf, {{x, 1.0}, {v, 1.0}});
      m.row(-kInf, side, {{x, c}, {z, d}});
      PresolveOptions o = bare();
      o.dominated_cols = true;
      ExactSum e;
      e.add(q.a, side), e.add(-c, q.s);
      t.add("dominated column", m.b.build(), z, o, e.value() / (q.a * d), true);
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
  CHECK_EQ(t.stepped, t.cases);
}

TEST(fixed_value_err_shifted_column) {
  // a x >= s + a S: x is S and a bit, S about 8e8. K y - K x = -K S has y substituted out; F S would be 4e14, so x is
  // shifted to its bound first (keep_magnitude). Dual fixing then puts the shifted column at its bound, where
  // F y + d z <= t gives z <= (t - F s / a) / d. (x + w <= 1e15 keeps x from being the one substituted.)
  Tally t(&PresolveStats::mag_shifts);
  for (const Pair& q : kPairs) {
    for (const double S : {812531894.0, 603979781.0}) {
      const double K = 1024.0, F = 512.0 * K, d = std::ldexp(1.0, -10);
      const double bound = q.s + q.a * S, side = std::round(F * (q.s / q.a)) + 3.0;
      ExactSum whole;  // the data are the doubles they stand for
      whole.add(1.0, bound), whole.add(-1.0, q.s), whole.add(-q.a, S);
      CHECK_EQ(whole.value(), 0.0);
      Mini m;
      const Index x = m.col(1.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z(), w = m.z();
      m.row(q.a > 0.0 ? bound : -kInf, q.a > 0.0 ? kInf : bound, {{x, q.a}});
      m.row(-K * S, -K * S, {{y, K}, {x, -K}});
      m.row(-kInf, side, {{y, F}, {z, d}});
      m.row(-kInf, 1e15, {{x, 1.0}, {w, 1.0}});
      PresolveOptions o = bare();
      o.substitution = o.dual_fixing = true;
      ExactSum e;  // a d z <= a t - F s
      e.add(q.a, side), e.add(-F, q.s);
      t.add("shifted column", m.b.build(), z, o, e.value() / (q.a * d), true);
    }
  }
  CHECK(t.cut >= t.cases / 8);
  CHECK_EQ(t.counted, t.cases);
  CHECK_EQ(t.stepped, t.cases);
}

TEST(fixed_value_err_bounds_met_within_rounding) {
  // x <= k s / a of a row of its own, and later x >= k y with a y = s (or the first below and the second above): one value
  // exactly, two doubles a few ulps apart or in the wrong order, and then the domain is closed at the older one. Either
  // way z <= (t - c k s / a) / d. The second bound by a singleton row, or carried over from y's by x = k y: that one is
  // not moved out first (agg_round off), and does come out beyond the other.
  for (const bool carried : {false, true}) {
    Tally t(carried ? &PresolveStats::aggregations : nullptr);
    for (const Pair& q : kPairs) {
      for (double k = 3.0; k <= 31.0; k += 2.0) {
        if (carried && std::fma(-(k * q.s / q.a), q.a, k * q.s) == 0.0) continue;  // x's own bound is exact
        for (const bool above : {true, false}) {                                   // x's own row
          for (const double c : {std::ldexp(5.0, 30), -std::ldexp(5.0, 30)}) {
            const double d = std::ldexp(1.0, -10), side = std::round(c * (k * q.s / q.a)) + 3.0;
            const bool less = above == (q.a > 0.0);
            Mini m;
            const Index x = m.col(c > 0.0 ? 1.0 : -1.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z();
            m.row(carried && !less ? -kInf : q.s, carried && less ? kInf : q.s, {{y, q.a}});
            m.row(above || carried ? 0.0 : -kInf, above && !carried ? kInf : 0.0, {{x, 1.0}, {y, -k}});
            m.row(less ? -kInf : k * q.s, less ? k * q.s : kInf, {{x, q.a}});
            m.row(-kInf, side, {{x, c}, {z, d}});
            PresolveOptions o = bare();
            o.dual_fixing = true;
            o.aggregation = carried;
            o.agg_round = 0;
            ExactSum e;  // a d z <= a t - c k s
            e.add(q.a, side), e.add(-c * k, q.s);
            t.add("bounds met", m.b.build(), z, o, e.value() / (q.a * d), true);
          }
        }
      }
    }
    CHECK(t.cut >= t.cases / 8);
    CHECK_EQ(t.counted, t.cases);
    if (carried) CHECK_EQ(t.stepped, t.cases);
  }
}

TEST(fixed_value_err_widened_bound) {
  // a x + g >= s + 1 with g <= 1 bounds x from below, by s / a less propagation's margin (1e-11 of it), and x + y <= T
  // then y from above by that much more than T - s / a, where y + h >= T - s / a + 1 with h <= 1 forces it: the margin
  // is in y's value, and c y + d z <= t gives z <= (t - c (T - s / a)) / d. (That row is the first: propagation would
  // else bound z from y's value before that is in the side, and reads no record.)
  Tally t;
  for (const Pair& q : kPairs) {
    if (q.a < 0.0 || std::abs(q.s / q.a) > 500.0) continue;  // (a margin times c over 1e-6 forbids the forcing)
    const double T = 8.0, c = 64.0, d = std::ldexp(1.0, -10), side = c * (T - q.s / q.a) + 0.1;
    Mini m;
    const Index x = m.col(0.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z();
    const Index g = m.col(0.0, 0.0, 1.0), h = m.col(0.0, 0.0, 1.0);
    m.row(-kInf, side, {{y, c}, {z, d}});
    m.row(q.s + 1.0, kInf, {{x, q.a}, {g, 1.0}});
    m.row(-kInf, T, {{x, 1.0}, {y, 1.0}});
    m.row(T - q.s / q.a + 1.0, kInf, {{y, 1.0}, {h, 1.0}});
    PresolveOptions o = bare();
    o.bound_tightening = true;
    o.forcing_locks = 0;
    ExactSum e;  // a d z <= a t - c a T + c s
    e.add(q.a, side), e.add(-c * T, q.a), e.add(c, q.s);
    t.add("widened bound", m.b.build(), z, o, e.value() / (q.a * d), true);
  }
  CHECK(t.cut >= t.cases / 2);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_refused_integer) {
  // The same with MILP_IMPLIED_MARGIN (T-0729) on in both arms, and x + K g + q f >= S with g, f <= 1: in doubles x >= N,
  // exactly x >= N - r, r what fl(K + q) is short of K + q. The integer N is refused and another value than the computed
  // one is stored, so y's value has r and that step's own rounding outward: the record is the exact bound against what
  // is stored. (The last row is for its 1024 x: the step lets pass an integer that no row of x sees by 1e-9.)
  Tally t(&PresolveStats::implied_margin);
  for (const double K : {0x1p24, 0x1.8p24}) {
    for (const double q : {0.1, 0.7, 1.0 / 3.0, 2.3, 5.1}) {
      const double sum = K + q, N = 3.0, S = sum + N, T = 8.0, c = 64.0, d = std::ldexp(1.0, -10);
      const double side = c * (T - N) + 0.1;
      ExactSum r;
      r.add(1.0, K), r.add(1.0, q), r.add(-1.0, sum);
      if (!(r.value() > 1e-11) || S - sum != N) continue;  // rounded up: N is not inside the exact bound
      Mini m;
      const Index x = m.col(0.0, -kInf, kInf), y = m.col(0.0, -kInf, kInf), z = m.z();
      const Index g = m.col(0.0, 0.0, 1.0), f = m.col(0.0, 0.0, 1.0), h = m.col(0.0, 0.0, 1.0);
      m.row(-kInf, side, {{y, c}, {z, d}});
      m.row(S, kInf, {{x, 1.0}, {g, K}, {f, q}});
      m.row(-kInf, T, {{x, 1.0}, {y, 1.0}});
      m.row(T - N + 1.0, kInf, {{y, 1.0}, {h, 1.0}});
      m.row(-1e15, 1e15, {{x, 1024.0}, {m.col(0.0, -kInf, kInf), 1.0}});
      PresolveOptions o = bare();
      o.bound_tightening = o.implied_margin = true;
      o.forcing_locks = 0;
      ExactSum e;  // d z <= side - c (T - (S - K - q))
      e.add(1.0, side), e.add(-c, T), e.add(c, S), e.add(-c, K), e.add(-c, q);
      t.add("refused integer", m.b.build(), z, o, e.value() / d, true);
    }
  }
  CHECK(t.cases >= 4);
  CHECK_EQ(t.stepped, t.cases);
  CHECK_EQ(t.counted, t.cases);
}

TEST(fixed_value_err_models) {
  // The three models of T-0683's round 12 (the adversary's family iint, seed 6839), the whole solve and presolve alone.
  // 2447 and 6724 are answered OPTIMAL at a worse point at default settings (arm64): a singleton row cuts the optimum
  // off. 7199 so with MILP_FIXED_SIDE_EXACT=1, else NUMERIC with the optimum, whose point misses a row in doubles.
  struct Case {
    const char* file;
    double opt;
    bool numeric;
  };
  for (const Case& c : {Case{"t0756_iint2447.mps", -15727.0, false}, Case{"t0756_iint6724.mps", -7152.0, false},
                        Case{"t0756_iint7199.mps", -3330.0, true}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const milp_test::ExactOptimum e = milp_test::exact_optimum(m);
    if (e.why.empty()) CHECK_EQ(e.high, c.opt);
    const milp_test::ScopedEnv on("MILP_FIXED_VALUE_ERR", "1");
    for (const char* early : {"0", "1"}) {
      const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", early);
      for (int s = 0; s < 4; ++s) {
        SolverParams p;
        p.verbosity = 0;
        p.threads = s & 1 ? 4 : 1;
        p.deterministic = s & 2;
        // The default gap of 15727 is 1.6: which point in it ends the search depends on the threads.
        if (s == 1) p.mip_rel_gap = 0.0, p.mip_abs_gap = 0.0;
        p.time_limit = 30.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        const long long n0 = Presolver::fixed_value_err_total();
        const SolveResult r = solve(m, p);
        CHECK(Presolver::fixed_value_err_total() > n0);
        if (!CHECK((r.status == Status::Optimal || (c.numeric && r.status == Status::NumericalError)) && r.has_solution &&
                   std::abs(r.objective - c.opt) <= 1e-6 * std::abs(c.opt))) {
          std::printf("  %s, fixed sides %s, setting %d: %s %.12g\n", c.file, early, s, to_string(r.status), r.objective);
        }
      }
    }
  }
}

TEST(fixed_value_err_option) {
  CHECK(PresolveOptions{}.fixed_value_err);  // on by default since T-0830
  milp_test::ScopedEnv env("MILP_FIXED_VALUE_ERR", nullptr);
  CHECK(PresolveOptions::from_env().fixed_value_err);
  env.set("MILP_FIXED_VALUE_ERR", "1");
  CHECK(PresolveOptions::from_env().fixed_value_err);
  env.set("MILP_FIXED_VALUE_ERR", "0");
  CHECK(!PresolveOptions::from_env().fixed_value_err);
}

TEST(fixed_value_err_exact_values) {
  // Values without rounding: the model's own bounds, quotients that are doubles, integer columns. Nothing to record.
  for (const bool integer : {false, true}) {
    Mini m;
    const Index x = m.b.add_col("x", 0.0, 0.1, 0.1), z = m.z();
    const Index y = m.b.add_col("y", 0.0, -kInf, kInf, integer ? VarType::Integer : VarType::Continuous);
    m.row(12.0, 12.0, {{y, 4.0}});
    m.row(-kInf, 1e9, {{x, 1e9}, {y, 1e7}, {z, 0.125}});
    const Model model = m.b.build();
    PresolveOptions o = bare();
    o.fixed_value_err = true;
    const Bounds on = bounds_of(model, z, o);
    o.fixed_value_err = false;
    const Bounds off = bounds_of(model, z, o);
    CHECK_EQ(on.count, 0);
    CHECK(std::isfinite(on.ub));
    CHECK_EQ(on.ub, off.ub);
  }
  {
    // x >= 5 + 1e-8 against x <= 5: closed at 5 within the tolerance, which is no rounding.
    Mini m;
    const Index x = m.col(0.0, -kInf, 5.0), z = m.z();
    m.row(5.0 + 1e-8, kInf, {{x, 1.0}});
    m.row(-kInf, 6e9, {{x, 1e9}, {z, 0.125}});
    PresolveOptions o = bare();
    o.fixed_value_err = true;
    const Bounds on = bounds_of(m.b.build(), z, o);
    CHECK_EQ(on.count, 0);
    CHECK(std::abs(on.ub - 8e9) <= 1.0);
  }
  {
    // x <= 10 / 3, rounded, and then x <= 3, a dual bound (no row needs more: x + y >= 3), which holds as written. Once
    // x + v <= 100 has gone with v, dual fixing puts x there: the old bound's rounding is no longer x's.
    Mini m;
    const Index x = m.col(0.0, 0.0, kInf), y = m.col(1.0, 0.0, kInf), v = m.col(0.0, 0.0, kInf), z = m.col(-1.0, -1e3, 1e3);
    const Index w = m.col(-1.0, -1e3, 1e3);
    m.row(-kInf, 10.0, {{x, 3.0}});
    m.row(3.0, kInf, {{x, 1.0}, {y, 1.0}});
    m.row(-kInf, 100.0, {{x, 1.0}, {v, 1.0}});
    m.row(-kInf, -2.9e6, {{x, -1e6}, {z, 1.0}, {w, 1.0}});
    PresolveOptions o = bare();
    o.dual_fixing = o.fixed_value_err = true;
    const Bounds on = bounds_of(m.b.build(), z, o);
    CHECK(on.stats.dual_bounds > 0);
    CHECK(on.stats.fixed_cols >= 2);
    CHECK_EQ(on.count, 0);
  }
}
