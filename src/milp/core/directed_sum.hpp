#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace milp {

// The exact sum of doubles and of products of two doubles, kept as doubles that do not overlap, the largest last (Shewchuk's
// expansions), and the doubles next to it on either side. Not known once a term is not finite, a sum overflows or a product
// is so small that its rounding error may be no double: up() is then infinity and down() -infinity.
class DirectedSum {
 public:
  void add(double v) {
    if (v == 0.0) return;
    size_t w = 0;
    for (const double e : parts_) {
      const double s = v + e, z = s - v, err = (v - (s - z)) + (e - z);
      if (err != 0.0) parts_[w++] = err;
      v = s;
    }
    parts_.resize(w);
    if (v != 0.0) parts_.push_back(v);
    known_ = known_ && std::isfinite(v);
  }
  void add_product(double a, double b) {
    if (a == 0.0 || b == 0.0) return;
    const double q = a * b;
    known_ = known_ && std::isfinite(q) && std::abs(q) >= kLeastProduct;
    add(std::fma(a, b, -q));
    add(q);
  }
  // Adds sign (1 or -1) times the other sum.
  void add(const DirectedSum& other, double sign) {
    known_ = known_ && other.known_;
    for (const double e : other.parts_) add(sign * e);
  }

  bool known() const { return known_; }
  int sign() const { return parts_.empty() ? 0 : parts_.back() > 0.0 ? 1 : -1; }  // of a known sum
  double up() const { return known_ ? next(1.0) : kInfinity; }       // not below the sum: the sum itself if it is a double
  double down() const { return known_ ? next(-1.0) : -kInfinity; }   // not above it
  double nearest() const { return known_ ? next(0.0) : std::numeric_limits<double>::quiet_NaN(); }

 private:
  static constexpr double kInfinity = std::numeric_limits<double>::infinity();
  static constexpr double kLeastProduct = 0x1p-900;

  double next(double way) const {
    if (parts_.empty()) return 0.0;
    size_t i = parts_.size() - 1;
    double s = parts_[i], rest = 0.0;
    while (i > 0 && rest == 0.0) {  // the first rest has the sign of all that is left: the parts do not overlap
      const double e = parts_[--i], t = s;
      s = t + e;
      rest = e - (s - t);
    }
    if (!std::isfinite(s)) return way == 0.0 ? s : way * kInfinity;
    return way * rest > 0.0 ? std::nextafter(s, way * kInfinity) : s;
  }

  std::vector<double> parts_;
  bool known_ = true;
};

}  // namespace milp
