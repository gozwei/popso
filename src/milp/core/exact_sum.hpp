#pragma once

#include <cmath>

namespace milp {

// A sum with the rounding errors of its additions and products kept aside (Ogita, Rump, Oishi: Dot2): the result as
// if computed in twice the precision and then rounded.
class ExactSum {
 public:
  explicit ExactSum(double v) : sum_(v) {}
  void add(double a) {
    const double t = sum_ + a;
    const double z = t - sum_;
    err_ += (sum_ - (t - z)) + (a - z);
    sum_ = t;
  }
  void add_product(double a, double b) {
    const double p = a * b;
    err_ += std::fma(a, b, -p);
    add(p);
  }
  void add_product(double a, double b, double c) {
    const double p = a * b;
    err_ += std::fma(a, b, -p) * c;
    add_product(p, c);
  }
  double value() const { return sum_ + err_; }
  // What value() lost when it was rounded to a double: the sum less value().
  double value_error() const {
    const double v = sum_ + err_;
    const double z = v - sum_;
    return (sum_ - (v - z)) + (err_ - z);
  }

 private:
  double sum_, err_ = 0.0;
};

}  // namespace milp
