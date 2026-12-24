#pragma once
// The dual ratio test's divisions put off until they are needed (MILP_LP_LAZY_HARRIS, T-1071).
//
// The bound flipping ratio test takes the ratio u / a of every candidate (u its reduced cost, not below 0, a its pivot
// row entry), but most iterations end in the first Harris group: of the candidates outside it only the fact that their
// ratio is above the group's bound h is used. Where the exponents alone show that, the division waits:
//
//   u >= 2^e(u), a < 2^(e(a) + 1), h < 2^(e(h) + 1), so with e(u) >= e(a) + e(h) + 3
//   u / a > 2^(e(u) - e(a) - 1) >= 2^(e(h) + 2) > 2 h,
//
// and rounding is monotone: the ratio as computed, an overflow to infinity included, is above h too. h only falls
// during the pass, and a ratio above it would not have lowered it. So the pass ends with the same h, and a test
// "ratio <= h" fails for the record whether it holds the ratio or +infinity, which is what it is given. When bound
// flips pass the first group, settle() makes the divisions left over, before anything else reads the records.
//
// +infinity is the mark. A ratio that is infinite when computed looks the same and is divided once more, to the same
// infinity. Everything but positive normal numbers takes the division at once: zeros (free columns among them), negative
// reduced costs, subnormals, infinities, NaN, and any candidate while h is itself none (at first it is infinite).

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "milp/core/types.hpp"

namespace milp::lazyratio {

inline constexpr std::size_t kMinCandidates = 32;  // shorter lists are divided at once
inline constexpr Index kMinCols = 1024;            // the size rule (eligible)
inline constexpr long long kMinColLength = 8;
inline constexpr unsigned kMargin = 3;  // e(u) - e(a) - e(h) at least; 2 is the least that is right

// The size rule, on the first presolved problem of a solve; 0 columns: not known, never.
inline bool eligible(Index cols, long long nonzeros) {
  return cols >= kMinCols && nonzeros >= kMinColLength * static_cast<long long>(cols);
}

// Whether a ratio test may put divisions off: its tolerance is finite and not negative and its list long enough.
inline bool applies(double dtol, std::size_t count) {
  return dtol >= 0.0 && dtol < std::numeric_limits<double>::infinity() && count >= kMinCandidates;
}

// Sign and exponent field: 1 to 2046 for the positive normal numbers, and only for them.
inline unsigned exponent_field(double v) { return static_cast<unsigned>(std::bit_cast<std::uint64_t>(v) >> 52); }
inline bool positive_normal(unsigned field) { return field - 1u < 2046u; }

// The bound's exponent field, or a value that no candidate reaches.
inline constexpr unsigned kNever = 1u << 16;
inline unsigned bound_field(double h) {
  const unsigned e = exponent_field(h);
  return positive_normal(e) ? e : kNever;
}

// The exponents of u and a show that u / a is above the bound with the field eh. Margin: for the tests' wrong variant.
template <unsigned Margin = kMargin>
inline bool beyond(double u, double a, unsigned eh) {
  const unsigned eu = exponent_field(u), ea = exponent_field(a);
  return eu + (1023u - Margin) >= ea + eh && positive_normal(eu) && positive_normal(ea);
}

// The pass over the candidates: the ratio field holds the reduced cost on entry and the ratio, or +infinity for a
// division put off, on return. Returns the group's bound (h on entry: infinity) and adds the number put off to *left.
template <unsigned Margin = kMargin, class Record>
double first_pass(Record* cd, std::size_t count, double dtol, double h, std::size_t* left) {
  std::size_t put_off = 0;
  unsigned eh = bound_field(h);
  for (std::size_t t = 0; t < count; ++t) {
    const double u = cd[t].ratio, a = cd[t].abs_alpha;
    if (beyond<Margin>(u, a, eh)) {
      cd[t].ratio = std::numeric_limits<double>::infinity();
      ++put_off;
      continue;
    }
    const double ratio = std::max(u, 0.0) / a;
    cd[t].ratio = ratio;
    if (ratio < h) {
      h = std::min(h, ratio + dtol / a);
      eh = bound_field(h);
    }
  }
  *left += put_off;
  return h;
}

// The divisions put off, for the records cd[0 .. count) in their order, from the moves and reduced costs that the pass
// read (both unchanged since). Returns their number.
template <class Record>
std::size_t settle(Record* cd, std::size_t count, const std::int8_t* move, const double* d) {
  std::size_t divisions = 0;
  for (std::size_t t = 0; t < count; ++t) {
    if (cd[t].ratio != std::numeric_limits<double>::infinity()) continue;
    const int mv = move[cd[t].j];
    const double u = mv == 2 ? 0.0 : mv * d[cd[t].j];
    cd[t].ratio = std::max(u, 0.0) / cd[t].abs_alpha;
    ++divisions;
  }
  return divisions;
}

}  // namespace milp::lazyratio
