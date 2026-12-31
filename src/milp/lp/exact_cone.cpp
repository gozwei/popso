#include "milp/lp/exact_cone.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/types.hpp"

namespace milp::exact {

namespace {

// An integer of any size: its sign, and the 32-bit words of its magnitude from the lowest on (0: none).
struct Int {
  std::vector<uint32_t> w;
  bool neg = false;
  int sign() const { return w.empty() ? 0 : neg ? -1 : 1; }
  void trim() {
    while (!w.empty() && w.back() == 0) w.pop_back();
    if (w.empty()) neg = false;
  }
};

// v 2^shift, shift >= 0.
Int shifted(uint64_t v, int shift, bool neg) {
  Int r;
  r.w.assign(static_cast<size_t>(shift / 32), 0);
  const int s = shift % 32;
  const uint64_t low = v << s, high = s > 0 ? v >> (64 - s) : 0;
  for (const uint64_t t : {low, high}) r.w.push_back(static_cast<uint32_t>(t)), r.w.push_back(static_cast<uint32_t>(t >> 32));
  r.neg = neg;
  r.trim();
  return r;
}

Int product(const Int& a, const Int& b, long long& work) {
  Int r;
  if (a.w.empty() || b.w.empty()) return r;
  work += static_cast<long long>(a.w.size() * b.w.size());
  r.w.assign(a.w.size() + b.w.size(), 0);
  for (size_t i = 0; i < a.w.size(); ++i) {
    uint64_t carry = 0;
    for (size_t k = 0; k < b.w.size(); ++k) {
      carry += static_cast<uint64_t>(a.w[i]) * b.w[k] + r.w[i + k];
      r.w[i + k] = static_cast<uint32_t>(carry);
      carry >>= 32;
    }
    r.w[i + b.w.size()] = static_cast<uint32_t>(carry);
  }
  r.neg = a.neg != b.neg;
  r.trim();
  return r;
}

bool smaller(const Int& a, const Int& b) {  // in magnitude
  if (a.w.size() != b.w.size()) return a.w.size() < b.w.size();
  return std::lexicographical_compare(a.w.rbegin(), a.w.rend(), b.w.rbegin(), b.w.rend());
}

Int difference(Int a, Int b) {  // a - b
  if (a.neg == b.neg || a.w.empty() || b.w.empty()) {
    if (a.w.empty()) a.neg = b.neg;
    const bool swap = smaller(a, b);
    if (swap) std::swap(a, b);
    int64_t borrow = 0;
    for (size_t k = 0; k < a.w.size(); ++k) {
      const int64_t t = static_cast<int64_t>(a.w[k]) - (k < b.w.size() ? b.w[k] : 0) + borrow;
      a.w[k] = static_cast<uint32_t>(t);
      borrow = t < 0 ? -1 : 0;
    }
    if (swap) a.neg = !a.neg;
  } else {
    if (a.w.size() < b.w.size()) a.w.resize(b.w.size(), 0);
    uint64_t carry = 0;
    for (size_t k = 0; k < a.w.size(); ++k) {
      carry += static_cast<uint64_t>(a.w[k]) + (k < b.w.size() ? b.w[k] : 0);
      a.w[k] = static_cast<uint32_t>(carry);
      carry >>= 32;
    }
    if (carry > 0) a.w.push_back(static_cast<uint32_t>(carry));
  }
  a.trim();
  return a;
}

void halve(Int& a, int bits) {  // the magnitude over 2^bits
  a.w.erase(a.w.begin(), a.w.begin() + std::min<std::ptrdiff_t>(bits / 32, static_cast<std::ptrdiff_t>(a.w.size())));
  if (const int s = bits % 32; s > 0) {
    for (size_t k = 0; k < a.w.size(); ++k)
      a.w[k] = (a.w[k] >> s) | (k + 1 < a.w.size() ? a.w[k + 1] << (32 - s) : 0u);
  }
  a.trim();
}

// a / d where d divides a: from the lowest word up, each word of the quotient by the inverse of d's odd part modulo 2^32.
Int quotient(Int a, Int d, long long& work) {
  if (a.w.empty()) return a;
  int twos = 0;
  while (((d.w[static_cast<size_t>(twos / 32)] >> (twos % 32)) & 1u) == 0) ++twos;
  halve(a, twos), halve(d, twos);
  uint32_t inverse = d.w[0];  // right modulo 2^3; each step doubles the bits
  for (int k = 0; k < 4; ++k) inverse *= 2u - d.w[0] * inverse;
  const size_t n = a.w.size() - d.w.size() + 1;
  work += static_cast<long long>(n * std::min(n, d.w.size()));
  for (size_t i = 0; i < n; ++i) {
    const uint32_t q = a.w[i] * inverse;
    uint64_t carry = 0;  // of q d, and the borrow
    for (size_t k = 0; i + k < n; ++k) {
      if (k >= d.w.size() && carry == 0) break;
      carry += k < d.w.size() ? static_cast<uint64_t>(q) * d.w[k] : 0;
      const uint32_t low = static_cast<uint32_t>(carry);
      carry = (carry >> 32) + (a.w[i + k] < low ? 1 : 0);
      a.w[i + k] -= low;
    }
    a.w[i] = q;
  }
  a.w.resize(n);
  a.neg = a.neg != d.neg;
  a.trim();
  return a;
}

// The value, rounded, as a double of size [1/2, 1) times 2^e (as std::frexp).
double rounded(const Int& a, int& e) {
  double v = 0.0;
  const size_t n = a.w.size(), from = n > 3 ? n - 3 : 0;
  for (size_t k = n; k-- > from;) v = v * 0x1p32 + a.w[k];
  v = std::frexp(a.neg ? -v : v, &e);
  e += static_cast<int>(32 * from);
  return v;
}

}  // namespace

ConeResult cone_ray(const SparseMatrix& A, const std::vector<double>& cl, const std::vector<double>& cu,
                    const std::vector<double>& rl, const std::vector<double>& ru, long long max_work,
                    bool limits) {
  ConeResult r;
  const size_t n = static_cast<size_t>(A.num_major), m = static_cast<size_t>(A.num_minor) - 1;
  if (static_cast<long long>(m + 1) > max_work / 1024 / static_cast<long long>(std::max<size_t>(n, 1))) return r;
  // Row i of t, over den: the basic variable i as a sum of the nonbasic ones; row m: the cost. Variables 0 .. n - 1: the
  // columns; n + i: (A d)_i, times a power of two that makes the row's entries integers.
  std::vector<std::vector<Int>> t(m + 1, std::vector<Int>(n));
  Int den = shifted(1, 0, false);
  const auto parts = [](double v, int& e) {  // |v| = integer 2^e, the integer odd
    const double f = std::frexp(std::abs(v), &e);
    uint64_t u = static_cast<uint64_t>(std::ldexp(f, 53));
    e -= 53;
    while (!(u & 1u)) u >>= 1, ++e;
    return u;
  };
  std::vector<int> low(m + 1, std::numeric_limits<int>::max());
  for (Index j = 0; j < A.num_major; ++j) {
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      int e = 0;
      if (A.value[k] != 0.0) parts(A.value[k], e), low[A.index[k]] = std::min(low[A.index[k]], e);
    }
  }
  for (Index j = 0; j < A.num_major; ++j) {
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      if (A.value[k] == 0.0) continue;
      int e = 0;
      const uint64_t u = parts(A.value[k], e);
      t[A.index[k]][j] = shifted(u, e - low[A.index[k]], A.value[k] < 0.0);
    }
  }
  std::vector<size_t> basic(m), nonbasic(n);
  for (size_t i = 0; i < m; ++i) basic[i] = n + i;
  for (size_t j = 0; j < n; ++j) nonbasic[j] = j;
  // May the variable move up (s = 1) or down (s = -1) from 0?
  const auto open = [&](size_t v, int s) {
    if (v < n) return !is_finite(s > 0 ? cu[v] : cl[v]);
    return !is_finite(s > 0 ? ru[v - n] : rl[v - n]);
  };
  long long look = 0;  // the work at which the limits are looked at next
  for (;; ++r.pivots) {
    // Bland's rule: of the improving columns and of the rows that stop the entering one, each time the first variable.
    size_t in = n, out = m;
    for (size_t j = 0; j < n; ++j) {
      const int s = -t[m][j].sign();
      if (s != 0 && open(nonbasic[j], s) && (in == n || nonbasic[j] < nonbasic[in])) in = j;
    }
    if (in == n) {
      r.answer = ConeAnswer::None;
      return r;
    }
    const int dir = -t[m][in].sign();
    for (size_t i = 0; i < m; ++i) {
      const int s = dir * t[i][in].sign();
      if (s != 0 && !open(basic[i], s) && (out == m || basic[i] < basic[out])) out = i;
    }
    if (out == m) {
      // The ray: the entering variable moves by dir, the basic ones by their entries over den.
      r.answer = ConeAnswer::Ray;
      r.ray.assign(n, 0.0);
      std::vector<int> e(n, 0);
      const auto put = [&](size_t v, const Int& x) {
        if (v < n && x.sign() != 0) r.ray[v] = dir * rounded(x, e[v]);
      };
      put(nonbasic[in], den);
      for (size_t i = 0; i < m; ++i) put(basic[i], t[i][in]);
      int top = std::numeric_limits<int>::min();
      for (size_t j = 0; j < n; ++j) top = r.ray[j] != 0.0 ? std::max(top, e[j]) : top;
      double big = 0.0;
      for (size_t j = 0; j < n; ++j) r.ray[j] = std::ldexp(r.ray[j], e[j] - top), big = std::max(big, std::abs(r.ray[j]));
      for (double& v : r.ray) v /= big;
      return r;
    }
    // The entering variable and the one it meets change places.
    const Int p = t[out][in];
    for (size_t i = 0; i <= m; ++i) {
      if (i == out) continue;
      for (size_t j = 0; j < n; ++j) {
        if (j == in) continue;
        Int a = product(t[i][j], p, r.work);
        if (t[i][in].sign() != 0 && t[out][j].sign() != 0) a = difference(std::move(a), product(t[i][in], t[out][j], r.work));
        t[i][j] = quotient(std::move(a), den, r.work);
        ++r.work;
        if (limits && r.work >= look) {  // some milliseconds
          look = r.work + 1'000'000;
          if (interrupted_or_expired()) return r;
        }
      }
      if (r.work > max_work) return r;
    }
    for (size_t j = 0; j < n; ++j)
      if (j != in && !t[out][j].w.empty()) t[out][j].neg = !t[out][j].neg;
    t[out][in] = den;
    den = p;
    std::swap(basic[out], nonbasic[in]);
    if (den.neg) {
      den.neg = false;
      for (std::vector<Int>& row : t)
        for (Int& v : row)
          if (!v.w.empty()) v.neg = !v.neg;
    }
  }
}

}  // namespace milp::exact
