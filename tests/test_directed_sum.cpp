// core/directed_sum.hpp (T-1067): exact sums of doubles and of products, against 64-bit integers.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>

#include "milp/core/directed_sum.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// `sum` holds exactly `s`: the double at or above it, the one at or below it, and one of them as the nearest.
void check_sum(const DirectedSum& sum, int64_t s) {
  const double up = sum.up(), down = sum.down(), nearest = sum.nearest();
  REQUIRE(sum.known() && std::abs(up) < 0x1p62 && std::abs(down) < 0x1p62);
  CHECK_EQ(sum.sign(), s > 0 ? 1 : s < 0 ? -1 : 0);
  // From 2^53 on every double is an integer; below that every integer is a double.
  CHECK(static_cast<int64_t>(up) >= s && static_cast<int64_t>(down) <= s);
  CHECK(up == down ? static_cast<int64_t>(up) == s : std::nextafter(down, kInfinity) == up);
  CHECK(nearest == up || nearest == down);
}

}  // namespace

TEST(directed_sum_against_integers) {
  std::mt19937_64 rng(1067);
  auto below = [&](int bits) { return static_cast<int64_t>(rng() >> (64 - bits)) * (rng() % 2 ? 1 : -1); };
  int inexact = 0;
  const int count = milp_test::sanitized_count(20000, 10);
  for (int i = 0; i < count; ++i) {
    DirectedSum sum, other;
    int64_t s = 0, o = 0;
    const int terms = 1 + static_cast<int>(rng() % 10);
    for (int k = 0; k < terms; ++k) {
      const bool there = rng() % 4 == 0;
      if (rng() % 3 == 0) {  // a product that needs up to 57 bits
        const int64_t a = below(29), b = below(28);
        (there ? other : sum).add_product(static_cast<double>(a), static_cast<double>(b));
        (there ? o : s) += a * b;
      } else {  // a double of any size below 2^57
        const int bits = 1 + static_cast<int>(rng() % 52), up = static_cast<int>(rng() % static_cast<unsigned>(58 - bits));
        const int64_t v = below(bits) * (int64_t{1} << up);
        (there ? other : sum).add(static_cast<double>(v));
        (there ? o : s) += v;
      }
    }
    check_sum(sum, s);
    check_sum(other, o);
    inexact += sum.up() != sum.down();
    DirectedSum both = sum;
    both.add(other, -1.0);
    check_sum(both, s - o);
    both.add(other, 1.0), both.add(sum, -1.0);  // everything cancels
    check_sum(both, 0);
    CHECK(both.up() == 0.0 && both.down() == 0.0);
  }
  CHECK(inexact > count / 20);
}

TEST(directed_sum_neighbours) {
  for (const double sign : {1.0, -1.0}) {
    for (const int far : {54, 60, 200, 900}) {
      DirectedSum sum;
      sum.add(sign);
      sum.add(std::ldexp(1.0, -far));
      CHECK_EQ(sum.up(), std::nextafter(sign, 2.0));
      CHECK_EQ(sum.down(), sign);
      sum.add(-sign);
      CHECK_EQ(sum.up(), std::ldexp(1.0, -far));
      CHECK_EQ(sum.down(), std::ldexp(1.0, -far));
    }
  }
  // The subtraction of T-1067: 2^-18 - 2^37 + 2^37.
  DirectedSum sum;
  for (const double v : {0x1p-18, -0x1p37, 0x1p37}) sum.add(v);
  CHECK_EQ(sum.nearest(), 0x1p-18);
  // Half of a last place, and a trace beyond it.
  DirectedSum half;
  half.add(1.0), half.add(0x1p-53), half.add(0x1p-200);
  CHECK_EQ(half.up(), 1.0 + 0x1p-52);
  CHECK_EQ(half.down(), 1.0);
}

TEST(directed_sum_not_known) {
  auto unknown = [](const DirectedSum& s) { return !s.known() && s.up() == kInfinity && s.down() == -kInfinity && std::isnan(s.nearest()); };
  DirectedSum infinite, large, product, small, taken;
  infinite.add(kInfinity);
  CHECK(unknown(infinite));
  large.add(1.7e308), large.add(1.7e308), large.add(-1.7e308);
  CHECK(unknown(large));
  product.add_product(0x1p600, 0x1p600);
  CHECK(unknown(product));
  small.add_product(0x1p-500, 0x1p-500);  // its error may be no double
  CHECK(unknown(small));
  taken.add(1.0), taken.add(small, -1.0);
  CHECK(unknown(taken));
  DirectedSum most;
  most.add(std::numeric_limits<double>::max());
  CHECK(most.known() && most.up() == std::numeric_limits<double>::max());
  most.add(1.0);
  CHECK(most.known() && most.up() == kInfinity && most.down() == std::numeric_limits<double>::max());
  DirectedSum none;
  none.add_product(0.0, kInfinity);  // no term
  CHECK(none.known() && none.sign() == 0 && none.up() == 0.0 && none.down() == 0.0);
}
