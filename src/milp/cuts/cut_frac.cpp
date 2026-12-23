#include "milp/cuts/cut_frac.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

#include "milp/core/types.hpp"

namespace milp {

namespace {
std::atomic<int> g_override{-1};
std::atomic<long long> g_again[3], g_lost[3], g_refused[3];
}  // namespace

bool cut_frac_safe_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_CUT_FRAC_SAFE");
    return v == nullptr || *v == '\0' || std::atoi(v) != 0;  // on by default since T-0771; 0: off
  }();
  const int o = g_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_cut_frac_safe(int mode) { g_override.store(mode, std::memory_order_relaxed); }

// With N = floor(a / delta) exactly, the function is the larger of two lines in a: delta N, and the line through
// (delta (N + f0), delta N) and (delta (N + 1), delta (N + 1)). So the larger of two lower bounds is a lower bound and
// no comparison of the fraction with f0 has to be right. The second line is written as a sum of terms of one sign,
//   N >= 0:   delta N + (a - delta N - delta f0) / (1 - f0)       (below the first line when the bracket is negative)
//   N <= -1:  delta (N + 1) - (delta (N + 1) - a) / (1 - f0)      (N = -1: a / (1 - f0)),
// and the differences a - delta N and delta (N + 1) - a are doubles (the remainder of |a| / delta), which the fma
// gives exactly: the value is off by at most 5 roundings of 2^-53, relative.
double mir_coef_below(double a, double delta, double f0) {
  const double q = a / delta;
  // Beyond 2^52 a double has no fraction: F(q) >= q - f0 for every q.
  if (!(std::abs(q) < 0x1p52)) return std::nextafter(a - delta, -kInf);
  double fl = std::floor(q);
  if (fl == q && std::fma(-q, delta, a) < 0.0) fl -= 1.0;  // q was rounded up to an integer
  const double flat = delta * fl;
  const double below = std::fma(delta, fl, -flat) < 0.0 ? std::nextafter(flat, -kInf) : flat;
  double v;
  if (fl >= 0.0) {
    const double rest = std::fma(-fl, delta, a), over = std::fma(-f0, delta, rest);
    if (over <= 0.0) return below;
    v = flat + over / (1.0 - f0);
  } else {
    const double gap = std::fma(fl + 1.0, delta, -a);
    v = delta * (fl + 1.0) - gap / (1.0 - f0);
  }
  return std::max(below, v - 0x1p-50 * std::abs(v));
}

double mir_side_loss(double beta, double delta, double fl, double f0) {
  // beta - delta fl is a double for beta >= 0, else within 2^-53 of its size, which is below delta.
  const double rest = std::fma(-delta, fl, beta), over = std::fma(-delta, f0, rest) + 0x1p-52 * delta;
  return std::max(0.0, over) / (1.0 - f0) * (1.0 + 0x1p-50);
}

// f = a - floor(a) is exact but for a in (-1/2, 0), and (floor(a) + 1) - a but for a in (0, 1/2); there each is off by
// a rounding of a number above 1/2. The smaller of the two quotients is the function (both are 1 at f = f0).
double gmi_coef(double a, double f0) {
  const double fl = std::floor(a);
  if (fl == a) return 0.0;
  const double f = a - fl, g = (fl + 1.0) - a;
  return std::min(f / f0, g / (1.0 - f0));
}

void LogicalReach::add(double v, double lb, double ub) {
  if (v == 0.0) return;
  const double t = v * ((v > 0.0) == at_upper_ ? lb : ub);  // the least s where s is at its upper bound, else the largest
  act_ += t, size_ += std::abs(t), ++terms_;
}

// Each product, each sum and the difference are off by at most 2^-53 of size_, which is itself rounded: 2^-52 for each
// is more than all of that.
double LogicalReach::value() const {
  if (!is_finite(size_)) return kInf;
  const double reach = at_upper_ ? bound_ - act_ : act_ - bound_;
  return std::max(0.0, reach + static_cast<double>(terms_ + 4) * 0x1p-52 * size_);
}

CutFracCounts cut_frac_counts() {
  CutFracCounts c;
  for (int k = 0; k < 3; ++k) {
    c.again[k] = g_again[k].load(std::memory_order_relaxed);
    c.lost[k] = g_lost[k].load(std::memory_order_relaxed);
    c.refused[k] = g_refused[k].load(std::memory_order_relaxed);
  }
  return c;
}

void count_cut_frac(CutFracKind kind, bool lost) {
  g_again[static_cast<int>(kind)].fetch_add(1, std::memory_order_relaxed);
  if (lost) g_lost[static_cast<int>(kind)].fetch_add(1, std::memory_order_relaxed);
}

void count_cut_frac_refused(CutFracKind kind) {
  g_refused[static_cast<int>(kind)].fetch_add(1, std::memory_order_relaxed);
}

}  // namespace milp
