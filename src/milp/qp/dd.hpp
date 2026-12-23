#pragma once
// Double-double arithmetic, for sums whose terms cancel (reduced costs,
// activities), where the rounding of one double, times a bound of 1e9, is not small.

#include <cmath>

namespace milp {

// The unevaluated sum hi + lo of two doubles (106 bits). A sum or product of k terms is off by at most k * kDdUlp * the sum
// of their sizes.
constexpr double kDdUlp = 1e-30;

struct Dd {
  double hi = 0.0, lo = 0.0;
  void add(double b, double bl = 0.0) {
    const double t = hi + b, z = t - hi;
    const double e = (hi - (t - z)) + (b - z);
    const double l = lo + bl + e;
    hi = t + l;
    lo = l - (hi - t);
  }
  void add_product(double a, const Dd& b) {  // += a * b
    const double q = a * b.hi;
    const double e = std::fma(a, b.hi, -q), f = std::fma(a, b.lo, e);
    add(q, f);
  }
  void add(const Dd& b) { add(b.hi, b.lo); }
  void add_product(const Dd& a, const Dd& b) {
    const double q = a.hi * b.hi;
    const double e = std::fma(a.hi, b.hi, -q), f = std::fma(a.hi, b.lo, e), g = std::fma(a.lo, b.hi, f);
    add(q, g);
  }
};

}  // namespace milp
