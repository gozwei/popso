#pragma once

// Error-free transformations for the LP's safe dual bound (T-0212; DualSimplex::lagrangian_safe's `exact`, which
// MILP_LP_SAFE_EXACT and MILP_FARKAS_RECHECK ask for).
//
// The safe bound's rounding term was a bound on the plain arithmetic: k eps (|c_j| + sum_i |a_ij y_i|) on each
// reduced cost, times the column's bound, and 2 eps |t| on each product t of the Lagrangian. Both scale with the
// terms, not with the result: T-0197's t0162_tight_row683 has a column at 7.2e8 in a box of width 0.0025 and products
// y_i b_i of 1e14 around an objective of -235, a rounding term of 0.158. With every product split exactly into
// p + q (TwoProduct by an fma) and every addition of the reduced cost's products error-free (TwoSum, the errors
// summed aside: Dot2 of Ogita, Rump and Oishi, "Accurate sum and dot product", SIAM J. Sci. Comput. 26 (2005)), kept
// as a double-double r_hi + r_lo, the term falls to the compensated sum's own (about eps |result|): 1e-13 there.
//
// Rounding model: round to nearest, eps = 2u (DBL_EPSILON), tiny = the smallest subnormal. An addition is exact or
// has relative error at most u (no underflow error: a subnormal sum is exact); a product or an fma has relative error
// at most u plus an absolute tiny / 2. These functions are written so that no compiler contraction applies (each
// product is its own statement or an explicit fma): the error-free parts rely on p being the rounded product.

#include <cmath>
#include <limits>

namespace milp::exact {

// a + b = s + two_sum_err(a, b, s) exactly for s = fl(a + b) (Knuth's TwoSum: any magnitudes, no overflow).
inline double two_sum_err(double a, double b, double s) {
  const double bb = s - a;
  return (a - (s - bb)) + (b - bb);
}

// One product of a dot product sum_k a_k y_k kept as hi + lo: hi the plain running sum of the rounded products
// (bit for bit what `hi += a * y` computes), lo the running sum of hi's addition errors and the products' rounding
// errors. The caller also keeps abs_sum += |a y| (rounded) and the count of products.
inline void dot2_add(double& hi, double& lo, double a, double y) {
  const double p = a * y;
  const double s = hi + p;
  lo += two_sum_err(hi, p, s) + std::fma(a, y, -p);
  hi = s;
}

// r = c - sum_k a_k y_k from dot2_add's hi and lo over `count` products whose rounded magnitudes summed (plainly) to
// abs_sum: sets r_hi + r_lo (|r_lo| <= u |r_hi|, r_lo = 0 when r_hi = 0) and returns e with
//   |r - (r_hi + r_lo)| <= e / 2      (e: at least twice the bound, with room for the caller's own rounding).
// The bound (k = count): c - hi = d + err exactly (TwoSum); the products' errors q_k (|q_k| <= u |p_k| + tiny / 2)
// and hi's addition errors (|e_k| <= u |hi_k| <= u (1 + u)^k sum |p|) sum to at most (k + 1) u (1 + gamma_k) sum |p|,
// and lo is their sum within gamma_2k of that: 2 k (k + 1) u^2 (1 + O(k u)) sum |p|, which (k + 2)^2 eps^2 abs_sum
// covers twice over (for k up to about 1e7); lo2 = fl(err - lo) has error at most u |lo2| (round to nearest: half an
// ulp of the exact value, at most u times the rounded one; a subnormal difference is exact), which eps |lo2| covers
// twice; the products' underflow k tiny / 2 ((k + 2) tiny). r_hi + r_lo = d + lo2 exactly (TwoSum).
inline double dot2_finish(double c, double hi, double lo, double abs_sum, double count, double& r_hi, double& r_lo) {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::denorm_min();
  const double d = c - hi;
  const double lo2 = two_sum_err(c, -hi, d) - lo;
  r_hi = d + lo2;
  r_lo = two_sum_err(d, lo2, r_hi);
  const double k = count + 2.0;
  const double ke = k * eps;
  return ke * ke * abs_sum + eps * std::abs(lo2) + k * tiny;
}

}  // namespace milp::exact
