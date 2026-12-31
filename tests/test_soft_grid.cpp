// MILP_SOFT_GRID (T-0734; solver/soft_grid.hpp; 2 by default since T-0802): the grid certificate of a sum of independent
// penalties on binary decisions, against an exact oracle that reads nothing but the model: every assignment of the
// binaries, in fixed point of 2^-90. The first tests look at the certificate alone (its E, its bound at and next to every
// grid boundary, what it must refuse), with its proof broken on purpose as their control; the others at whole solves: the
// gap that it closes, limits, interrupts, failed node LPs, restarts, starts with slack, solves side by side and nested
// ones, and the default.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/soft_grid.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- exact arithmetic ---------------------------------------------------------------------------------------------

constexpr int kBits = 90;

// The oracle would not be exact: a double that is no multiple of 2^-90 was read, or a result does not fit.
bool g_inexact = false;

// Units of 2^-90 in a signed 128-bit integer of two limbs, two's complement: magnitudes below 2^30 here, so products with
// 100 fit. Written out because MSVC has no __int128 and builds these tests as well (the public CI).
struct Fix {
  int64_t hi = 0;
  uint64_t lo = 0;

  constexpr Fix(long long units = 0) : hi(units < 0 ? -1 : 0), lo(static_cast<uint64_t>(units)) {}
  constexpr Fix(uint64_t h, uint64_t l) : hi(static_cast<int64_t>(h)), lo(l) {}
  constexpr uint64_t high() const { return static_cast<uint64_t>(hi); }

  friend constexpr bool operator==(const Fix&, const Fix&) = default;
  friend constexpr auto operator<=>(const Fix&, const Fix&) = default;  // hi with its sign first, then lo

  friend constexpr Fix operator-(const Fix& a) { return Fix(0 - a.high() - (a.lo != 0 ? 1u : 0u), 0 - a.lo); }
  friend Fix operator+(const Fix& a, const Fix& b) {
    const uint64_t low = a.lo + b.lo;
    const Fix r(a.high() + b.high() + (low < a.lo ? 1u : 0u), low);
    if ((a.hi < 0) == (b.hi < 0) && (r.hi < 0) != (a.hi < 0)) g_inexact = true;
    return r;
  }
  friend Fix operator-(const Fix& a, const Fix& b) { return a + -b; }
  Fix& operator+=(const Fix& b) { return *this = *this + b; }
  Fix& operator-=(const Fix& b) { return *this = *this - b; }

  friend constexpr Fix operator<<(const Fix& a, int s) {  // 0 <= s < 128
    if (s == 0) return a;
    return s >= 64 ? Fix(a.lo << (s - 64), 0) : Fix(a.high() << s | a.lo >> (64 - s), a.lo << s);
  }

  // |k| < 2^32: the lower limb in halves.
  friend Fix operator*(long long k, const Fix& v) {
    const uint64_t m = k < 0 ? 0 - static_cast<uint64_t>(k) : static_cast<uint64_t>(k), half = 0xffffffffu;
    const Fix a = v < 0 ? -v : v;
    const uint64_t p0 = m * (a.lo & half), p1 = m * (a.lo >> 32) + (p0 >> 32), carry = p1 >> 32;
    if (m > half || (m != 0 && a.high() > (static_cast<uint64_t>(INT64_MAX) - carry) / m)) g_inexact = true;
    const Fix r(m * a.high() + carry, p1 << 32 | (p0 & half));
    return (k < 0) == (v < 0) ? r : -r;
  }
};
constexpr Fix kOne = Fix(1) << kBits;

Fix fix(double v) {
  if (v == 0.0) return 0;
  int e = 0;
  const double f = std::frexp(v, &e);
  const int s = e - 53 + kBits;
  if (!std::isfinite(v) || s > 70 || s <= -62) {
    g_inexact = true;
    return 0;
  }
  const auto m = static_cast<long long>(std::ldexp(f, 53));  // v = m 2^(e - 53)
  if (s >= 0) return Fix(m) << s;
  const long long d = 1LL << -s;
  if (m % d != 0) {
    g_inexact = true;
    return 0;
  }
  return m / d;
}

Fix abs_fix(Fix v) { return v < 0 ? -v : v; }

// |100 v - k| for the nearest integer k.
Fix off_grid(Fix v) {
  const Fix p = 100 * v;
  const Fix r(p.high() & ((uint64_t{1} << (kBits - 64)) - 1), p.lo);  // p - floor(p), of either sign
  return std::min(r, kOne - r);
}

// The double after (or before) v, next to 0 a step that the fixed point still holds.
double step_from(double v, double to) {
  return std::abs(v) < 1e-9 ? v + std::copysign(std::ldexp(1.0, -80), to) : std::nextafter(v, to);
}

// The double nearest to v, rounded once: the bits shifted out stay in the last one.
double number(Fix v) {
  const Fix a = abs_fix(v);
  uint64_t high = a.high(), low = a.lo;
  int e = -kBits;
  for (; high != 0; high >>= 1, ++e) low = low >> 1 | (low & 1) | high << 63;
  const double d = std::ldexp(static_cast<double>(low), e);
  return v < 0 ? -d : d;
}

// ---- the oracle -----------------------------------------------------------------------------------------------------

// The exact optimum of a model of binaries (at most 12) and continuous columns of which no row holds two, each with the
// entry 1 or -1 in its rows: for every assignment each continuous column at the least value its bounds and rows allow.
// visit: called with the value of every assignment that satisfies the other rows. False: no assignment does.
bool optimum(const Model& m, Fix* z, const std::function<void(Fix)>& visit = nullptr) {
  const Index n = m.num_cols(), rows = m.num_rows();
  std::vector<Index> bin, pos(static_cast<size_t>(n), -1);
  for (Index j = 0; j < n; ++j) {
    if (m.col_type[j] != VarType::Continuous) pos[static_cast<size_t>(j)] = static_cast<Index>(bin.size()), bin.push_back(j);
  }
  if (bin.size() > 12) return false;
  struct Row {
    std::vector<std::pair<Index, Fix>> x;
    Index y = -1;
    bool positive = false, has_lo = false, has_hi = false;
    Fix lo = 0, hi = 0;
  };
  std::vector<Row> r(static_cast<size_t>(rows));
  for (Index i = 0; i < rows; ++i) {
    Row& q = r[static_cast<size_t>(i)];
    if (m.row_lb[i] > -kInf) q.has_lo = true, q.lo = fix(m.row_lb[i]);
    if (m.row_ub[i] < kInf) q.has_hi = true, q.hi = fix(m.row_ub[i]);
  }
  for (Index j = 0; j < n; ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      Row& q = r[static_cast<size_t>(m.A.index[k])];
      const double v = m.A.value[k];
      if (pos[static_cast<size_t>(j)] >= 0) {
        q.x.push_back({pos[static_cast<size_t>(j)], fix(v)});
      } else {
        if (q.y >= 0 || std::abs(v) != 1.0) g_inexact = true;  // not a model for this oracle
        q.y = j, q.positive = v > 0.0;
      }
    }
  }
  std::vector<Fix> cost(static_cast<size_t>(n)), least(static_cast<size_t>(n)), most(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) {
    cost[static_cast<size_t>(j)] = fix(m.obj[j]);
    if (pos[static_cast<size_t>(j)] < 0 && (m.obj[j] != std::floor(m.obj[j]) || m.obj[j] < 0.0)) g_inexact = true;
  }
  bool any = false;
  for (unsigned s = 0; s < 1u << bin.size(); ++s) {
    for (Index j = 0; j < n; ++j) {
      if (pos[static_cast<size_t>(j)] >= 0) continue;
      least[static_cast<size_t>(j)] = fix(m.col_lb[j]);
      most[static_cast<size_t>(j)] = m.col_ub[j] < kInf ? fix(m.col_ub[j]) : Fix(1) << 125;
    }
    bool ok = true;
    for (const Row& q : r) {
      Fix a = 0;
      for (const auto& [j, v] : q.x) a += s >> j & 1u ? v : 0;
      if (q.y < 0) {
        ok = ok && !(q.has_lo && a < q.lo) && !(q.has_hi && a > q.hi);
        continue;
      }
      Fix& lo = least[static_cast<size_t>(q.y)];
      Fix& hi = most[static_cast<size_t>(q.y)];
      if (q.positive) {  // lo <= a + y <= hi
        if (q.has_lo) lo = std::max(lo, q.lo - a);
        if (q.has_hi) hi = std::min(hi, q.hi - a);
      } else {
        if (q.has_hi) lo = std::max(lo, a - q.hi);
        if (q.has_lo) hi = std::min(hi, a - q.lo);
      }
    }
    Fix f = fix(m.obj_offset);
    for (Index j = 0; j < n && ok; ++j) {
      const Index b = pos[static_cast<size_t>(j)];
      if (b >= 0) {
        f += s >> b & 1u ? cost[static_cast<size_t>(j)] : 0;
      } else {
        ok = least[static_cast<size_t>(j)] <= most[static_cast<size_t>(j)];
        f += static_cast<long long>(m.obj[j]) * least[static_cast<size_t>(j)];  // a whole number, see above
      }
    }
    if (!ok) continue;
    if (visit) visit(f);
    if (!any || f < *z) *z = f;
    any = true;
  }
  return any;
}

// ---- models ---------------------------------------------------------------------------------------------------------

using Rng = std::mt19937_64;
int pick(Rng& rng, int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint64_t>(hi - lo + 1)); }

// k/100 as a double; moved off the grid by up to `off` (of either sign) where off is not 0.
double datum(Rng& rng, int k, double off) {
  const double v = k / 100.0;
  return off == 0.0 ? v : v + off * (pick(rng, -1000, 1000) / 1000.0);
}

// Penalties on random subsets of binaries with entries of both signs (some 0: left out), rows over the binaries alone.
// second: one penalty gets a further row, y >= 0.003.
Model random_model(Rng& rng, double off, bool second = false) {
  ModelBuilder b;
  const int n = pick(rng, 2, 8), pen = pick(rng, 1, 4), other = pick(rng, 0, 2);
  for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Integer);
  const int top = pick(rng, 0, 2) == 0 ? 30 : 400;
  Index first = -1;
  for (int i = 0; i < pen; ++i) {
    const Index y = b.add_col("y" + std::to_string(i), 1.0, 0.0, kInf);
    if (i == 0) first = y;
    const Index r = b.add_row("p" + std::to_string(i), -kInf, datum(rng, pick(rng, -top, top), off));
    b.add_coef(r, y, -1.0);
    for (int j = 0; j < n; ++j) {
      const int k = pick(rng, -top, top);
      if (pick(rng, 0, 3) > 0 && k != 0) b.add_coef(r, j, datum(rng, k, off));
    }
  }
  for (int i = 0; i < other; ++i) {
    const Index r = b.add_row("o" + std::to_string(i), pick(rng, 0, 1) ? 1.0 : -kInf, n);
    for (int j = 0; j < n; ++j) b.add_coef(r, j, pick(rng, 0, 1) ? 1.0 : 2.0);
  }
  if (second) {
    const Index r = b.add_row("second", -kInf, -0.003);
    b.add_coef(r, first, -1.0);
  }
  return b.build();
}

std::shared_ptr<const SoftGridCertificate> certificate(const Model& m, const char** reason, int broken = 0,
                                                       double tol = 1e-6) {
  long long scanned = 0;
  auto c = SoftGridCertificate::recognize(m, tol, reason, &scanned, broken);
  CHECK(scanned >= 0 && scanned <= m.num_cols() + 2LL * m.num_rows() + m.num_nonzeros());
  CHECK((c == nullptr) == (**reason != '\0'));
  return c;
}

struct Tally {
  long long models = 0, refused = 0, bounds = 0, raised = 0;
  long long outside = 0;  // values off every interval, or an E below the sum it stands for
  long long above = 0;    // bounds above what the optimum allows
  long long loose = 0;    // bounds that stop a whole step short
};

// The certificate of one model against the oracle: every bound L that is right within the trust (optimum z >= L - T) has
// to give L2 <= z - m delta, at, next to and between the grid's boundaries.
void judge_bounds(const Model& m, int broken, Tally* t) {
  ++t->models;
  const char* reason = "";
  const auto cert = certificate(m, &reason, broken);
  if (!cert) {
    ++t->refused;
    return;
  }
  // E against D + m delta, both exact.
  Fix dist = 0;
  std::vector<char> penalty(static_cast<size_t>(m.num_rows()), 0);
  Index pen = 0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (m.col_type[j] == VarType::Continuous) penalty[static_cast<size_t>(m.A.index[m.A.begin(j)])] = 1, ++pen;
  }
  for (Index i = 0; i < m.num_rows(); ++i) dist += penalty[static_cast<size_t>(i)] ? off_grid(fix(m.row_ub[i])) : 0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      if (penalty[static_cast<size_t>(m.A.index[k])] && m.A.value[k] != -1.0) dist += off_grid(fix(m.A.value[k]));
    }
  }
  const Fix slack = pen * fix(1e-6), e = fix(cert->allowance());
  if (100 * e < dist + 100 * slack) ++t->outside;
  Fix z = 0;
  const bool any = optimum(m, &z, [&](Fix f) { t->outside += off_grid(f) > dist; });
  if (!any) return;
  const double dz = number(z);
  const double step = broken == 1 ? 0.1 : 0.01;
  const auto kz = static_cast<long long>(std::floor(dz / step));
  for (const double trust : {0.0, SoftGridCertificate::trust(dz), 1e-3}) {
    std::vector<double> bounds = {-1e6, -1.0, 0.0, dz, dz + trust, dz - 1e-9, dz + trust - 1e-9, dz - 0.004, dz - 0.011};
    for (long long k = kz - 3; k <= kz + 1; ++k) {
      for (const double off : {cert->allowance() + trust, -cert->allowance() + trust, cert->allowance(), trust, 0.0}) {
        bounds.push_back(static_cast<double>(k) * step + off);
      }
    }
    for (const double b : bounds) {
      double l = b;
      for (int u = 0; u < 3; ++u) l = step_from(l, -kInf);
      for (int u = 0; u < 7; ++u, l = step_from(l, kInf)) {
        if (fix(l) - fix(trust) > z) break;  // not a bound that the search may hand over
        const SoftGridCertificate::Raise r = cert->raise(l, trust);
        ++t->bounds;
        if (!r.ok) {
          ++t->above;  // these are all ordinary numbers
          continue;
        }
        if (fix(r.value) > z - slack) ++t->above;
        if (r.value > l) ++t->raised;
        // No step short: L2 is at least the first interval's lower end that L - T reaches, within the roundings.
        if (broken == 0) {
          const auto k0 = static_cast<long long>(r.k0);
          const Fix ulps = (1 + std::abs(k0)) * (Fix(1) << (kBits - 48));  // some ulps of 100 L2
          const Fix a = 100 * (fix(l) - fix(trust) - e);
          if (!(a > (k0 - 1) * kOne)) ++t->above;
          if (a > k0 * kOne + ulps || abs_fix(100 * fix(r.value) - k0 * kOne + 100 * e) > ulps) ++t->loose;
        }
      }
    }
  }
}

Tally judge_family(int broken, int count, uint64_t seed) {
  Tally t;
  Rng rng(seed);
  for (int i = 0; i < count; ++i) {
    // On the grid, off it by the rounding of the data's doubles; just off it; near the most that E allows.
    const double off = i % 3 == 0 ? 0.0 : i % 3 == 1 ? 1e-7 : 2e-4;
    judge_bounds(random_model(rng, off, broken == 2 && i % 2 == 0), broken, &t);
  }
  return t;
}

// Items on bins (each on one) with several resources, the overflow of every bin in each a penalty: the weights
// w[(i * bins + k) * res + q] >= 0 and cap[k * res + q]. The exact optimum by every placement.
struct Shape {
  int items = 8, bins = 3, res = 3, hi = 12, spread = 2;  // weights 1..hi hundredths, by bin up to spread apart
};
struct Soft {
  Model m;
  std::vector<double> w, cap;
  Shape shape;
  Fix best = 0;
};

Soft placement(Rng& rng, const Shape& sh, double off) {
  Soft s;
  s.shape = sh;
  ModelBuilder b;
  const size_t nb = static_cast<size_t>(sh.bins), ni = static_cast<size_t>(sh.items), nr = static_cast<size_t>(sh.res);
  s.w.resize(ni * nb * nr), s.cap.resize(nb * nr);
  for (size_t q = 0; q < nr; ++q) {
    int total = 0;
    for (size_t i = 0; i < ni; ++i) {
      const int base = pick(rng, 1, sh.hi);
      int least = base + sh.spread;
      for (size_t k = 0; k < nb; ++k) {
        const int v = std::max(1, base + pick(rng, -sh.spread, sh.spread));
        s.w[(i * nb + k) * nr + q] = datum(rng, v, off), least = std::min(least, v);
      }
      total += least;
    }
    for (size_t k = 0; k < nb; ++k) s.cap[k * nr + q] = datum(rng, total / sh.bins - pick(rng, 0, 2), off);
  }
  for (size_t i = 0; i < ni * nb; ++i) b.add_col("x" + std::to_string(i), 0.0, 0.0, 1.0, VarType::Integer);
  for (size_t c = 0; c < nb * nr; ++c) {
    const Index y = b.add_col("y" + std::to_string(c), 1.0, 0.0, kInf);
    const Index r = b.add_row("cap" + std::to_string(c), -kInf, s.cap[c]);
    b.add_coef(r, y, -1.0);
    for (size_t i = 0; i < ni; ++i) b.add_coef(r, static_cast<Index>(i * nb + c / nr), s.w[(i * nb + c / nr) * nr + c % nr]);
  }
  for (size_t i = 0; i < ni; ++i) {
    const Index r = b.add_row("one" + std::to_string(i), 1.0, 1.0);
    for (size_t k = 0; k < nb; ++k) b.add_coef(r, static_cast<Index>(i * nb + k), 1.0);
  }
  s.m = b.build();
  // Depth first over the placements, exact. No weight is negative: an overflow only grows.
  std::vector<Fix> load(nb * nr), w(ni * nb * nr);
  for (size_t c = 0; c < nb * nr; ++c) load[c] = -fix(s.cap[c]);
  for (size_t j = 0; j < w.size(); ++j) w[j] = fix(s.w[j]);
  bool any = false;
  std::function<void(size_t)> go = [&](size_t i) {
    Fix f = 0;
    for (const Fix v : load) f += std::max<Fix>(v, 0);
    if (any && f >= s.best) return;
    if (i == ni) {
      s.best = f, any = true;
      return;
    }
    for (size_t k = 0; k < nb; ++k) {
      for (size_t q = 0; q < nr; ++q) load[k * nr + q] += w[(i * nb + k) * nr + q];
      go(i + 1);
      for (size_t q = 0; q < nr; ++q) load[k * nr + q] -= w[(i * nb + k) * nr + q];
    }
  };
  go(0);
  return s;
}

// A placement whose least cost lies between lo and hi above the optimum, as a point of the model; empty when none does.
std::vector<double> placement_above(const Soft& s, double lo, double hi) {
  const size_t nb = static_cast<size_t>(s.shape.bins), ni = static_cast<size_t>(s.shape.items), nr = static_cast<size_t>(s.shape.res);
  std::vector<double> load(nb * nr), x(static_cast<size_t>(s.m.num_cols()), 0.0);
  for (size_t c = 0; c < load.size(); ++c) load[c] = -s.cap[c];
  const double z = number(s.best);
  std::function<bool(size_t)> go = [&](size_t i) {
    double f = 0.0;
    for (const double v : load) f += std::max(v, 0.0);
    if (f > z + hi) return false;
    if (i == ni) return f >= z + lo;
    for (size_t k = 0; k < nb; ++k) {
      for (size_t q = 0; q < nr; ++q) load[k * nr + q] += s.w[(i * nb + k) * nr + q];
      x[i * nb + k] = 1.0;
      if (go(i + 1)) return true;
      x[i * nb + k] = 0.0;
      for (size_t q = 0; q < nr; ++q) load[k * nr + q] -= s.w[(i * nb + k) * nr + q];
    }
    return false;
  };
  if (!go(0)) return {};
  for (size_t c = 0; c < load.size(); ++c) x[ni * nb + c] = std::max(0.0, load[c]);
  return x;
}

SolverParams params(double gap, int threads = 1, bool det = true) {
  SolverParams p;
  p.mip_rel_gap = gap;
  p.threads = threads;
  p.deterministic = det;
  p.verbosity = std::getenv("MILP_TEST_VERBOSE") ? 2 : 0;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Any end of a solve, judged: the bound not above the exact optimum, a point that holds and is not better than the
// optimum by more than its slacks, and OPTIMAL only within the gap asked for (claim: the search's own least claim).
bool answer_ok(const Soft& s, const SolveResult& r, const SolverParams& p) {
  const double z = number(s.best), own = 1e-6 * std::max(1.0, std::abs(z));
  bool ok = r.bound <= z + own;
  if (r.has_solution) ok = ok && s.m.violation(r.x).max() <= 1e-6 + 1e-12 && r.objective >= z - 1e-6 * s.shape.bins * s.shape.res - 1e-9;
  if (r.status == Status::Optimal) {
    ok = ok && r.has_solution && r.objective - z <= std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(r.objective)) + own;
  }
  ok = ok && r.status != Status::Infeasible && r.status != Status::Unbounded && r.status != Status::InfeasibleOrUnbounded;
  if (!ok) {
    std::printf("  %d items, %d bins, %d resources: %s objective %.12g bound %.12g, the optimum %.12g, gap %g\n",
                s.shape.items, s.shape.bins, s.shape.res, to_string(r.status), r.objective, r.bound, z, p.mip_rel_gap);
  }
  return ok;
}

SolveResult run(const Soft& s, const char* mode, const SolverParams& p, const std::vector<double>& start = {}) {
  milp_test::ScopedEnv env("MILP_SOFT_GRID", mode);
  env.set("MILP_DEBUG_SOFT_GRID_OFTEN", "1");
  return solve(s.m, p, start);
}

SoftGridCounts since(const SoftGridCounts& a) {
  SoftGridCounts b = soft_grid_counts();
  b.models -= a.models, b.certified -= a.certified, b.calls -= a.calls;
  b.closes -= a.closes, b.answers -= a.answers, b.refused -= a.refused;
  return b;
}

// Without cuts and primal heuristics the small models need a tree.
struct Plain {
  milp_test::ScopedEnv env;
  milp_test::ScopedSwitch once;
  Plain() {
    for (const char* k : {"MILP_NO_CUTS", "MILP_NO_FP"}) env.set(k, "1");
    for (const OnceSwitch s : {OnceSwitch::NoNodeCuts, OnceSwitch::NoDive, OnceSwitch::NoSubMip, OnceSwitch::NoFj,
                               OnceSwitch::NoRootLns, OnceSwitch::NoLocalSearch}) {
      once.set(s, 1.0);
    }
  }
};

}  // namespace

// ---- the certificate ------------------------------------------------------------------------------------------------

// The oracle's arithmetic, against results that doubles hold exactly: of both signs and across its two limbs.
TEST(soft_grid_fixed_point) {
  CHECK(!g_inexact);
  Rng rng(29);
  const int top = 1 << 24;
  for (int i = 0; i < 2000; ++i) {
    const double unit = std::ldexp(1.0, -pick(rng, 24, kBits));
    const int k = pick(rng, -top, top), grid = pick(rng, -top, top);
    const double a = pick(rng, -top, top), b = i % 8 ? pick(rng, -top, top) : a;
    const Fix x = fix(a * unit), y = fix(b * unit);
    CHECK(x + y == fix((a + b) * unit) && x - y == fix((a - b) * unit) && -x == fix(-a * unit));
    CHECK(k * x == fix(k * a * unit));
    CHECK((x < y) == (a < b) && (x > y) == (a > b) && (x == y) == (a == b) && (x < 0) == (a < 0.0));
    CHECK(number(x) == a * unit && abs_fix(x) == fix(std::abs(a) * unit));
    const int r = std::abs(grid % 1024 * 100 % 1024);
    CHECK(off_grid(fix(grid / 1024.0)) == fix(std::min(r, 1024 - r) / 1024.0));
  }
  // A carry into the upper limb, and one rounding on the way to a double.
  CHECK(fix(std::ldexp(1.0, 63 - kBits)) + fix(std::ldexp(1.0, 63 - kBits)) == Fix(1, 0));
  CHECK(Fix(1, 0) - 1 == Fix(0, ~uint64_t{0}) && Fix(-1) + 1 == 0);
  const Fix tie = kOne + (Fix(1) << (kBits - 53));
  CHECK(number(tie) == 1.0 && number(tie + 1) == std::nextafter(1.0, 2.0) && number(-tie - 1) == std::nextafter(-1.0, -2.0));
  CHECK(!g_inexact);
  // What does not fit is seen.
  const std::function<Fix()> bad[] = {[] { return fix(std::ldexp(1.0, -kBits - 1)); }, [] { return fix(std::ldexp(1.0, 40)); },
                                      [] { return fix(kInf); }, [] { return (Fix(1) << 126) + (Fix(1) << 126); },
                                      [] { return 100 * (Fix(1) << 121); }, [] { return (1LL << 32) * Fix(1); }};
  for (const auto& f : bad) {
    g_inexact = false;
    f();
    CHECK(g_inexact);
  }
  g_inexact = false;
}

// Every value of every assignment lies in an interval, E is not below what it stands for, and no bound that is right
// within the trust is raised above the optimum less the slack that a returned point may take.
TEST(soft_grid_bounds_against_every_assignment) {
  for (const uint64_t seed : {1, 2, 3}) {
    const Tally t = judge_family(0, milp_test::sanitized_count(300, 5), seed);
    std::printf("  seed %d: %lld models, %lld refused, %lld bounds, %lld raised; outside %lld, above %lld, loose %lld\n",
                static_cast<int>(seed), t.models, t.refused, t.bounds, t.raised, t.outside, t.above, t.loose);
    CHECK(!g_inexact);
    CHECK_EQ(t.outside, 0);
    CHECK_EQ(t.above, 0);
    CHECK_EQ(t.loose, 0);
    CHECK(t.refused < t.models / 3);  // those further from the grid than E allows
    CHECK(t.raised > t.bounds / 10);
  }
}

// The control of the test above: with one step of the proof broken the same judgement fails. 1: the wrong grid; 2: a
// further row on a penalty; 3: the data's deviation left out; 4: no trust, and the bound moved up by a step.
TEST(soft_grid_broken_proofs_are_seen) {
  for (const int broken : {1, 2, 3, 4}) {
    const Tally t = judge_family(broken, milp_test::sanitized_count(300, 5), 1);
    std::printf("  proof broken at step %d: %lld models, outside %lld, above %lld of %lld\n", broken, t.models, t.outside,
                t.above, t.bounds);
    CHECK(!g_inexact);
    CHECK(t.above > 0);
  }
}

// A further row y >= 0.003 takes the optimum off the grid: the true certificate refuses the model, and with that look
// left out the bound would be wrong.
TEST(soft_grid_second_row_is_unsound) {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0.0, 1.0, VarType::Integer), y = b.add_col("y", 1.0, 0.0, kInf);
  const Index r = b.add_row("p", -kInf, 1.0);
  b.add_coef(r, x, 0.5), b.add_coef(r, y, -1.0);
  const Index q = b.add_row("second", -kInf, -0.003);
  b.add_coef(q, y, -1.0);
  const Model m = b.build();
  Fix z = 0;
  REQUIRE(optimum(m, &z));
  CHECK(z == fix(0.003));
  const char* reason = "";
  CHECK(certificate(m, &reason) == nullptr);
  const auto wrong = certificate(m, &reason, 2);
  REQUIRE(wrong != nullptr);
  CHECK(fix(wrong->raise(0.0029, 0.0).value) > z);
}

// One term changed at a time: each has to be refused.
TEST(soft_grid_refuses_each_changed_term) {
  struct Parts {
    ModelBuilder b;
    Index x[3], y[2], p[2], o;
    Parts() {
      for (Index& j : x) j = b.add_col("x", 0.0, 0.0, 1.0, VarType::Integer);
      for (Index& j : y) j = b.add_col("y", 1.0, 0.0, kInf);
      for (Index& i : p) i = b.add_row("p", -kInf, 0.25);
      o = b.add_row("o", 1.0, 2.0);
    }
    Model done() {
      for (int i = 0; i < 2; ++i) {
        b.add_coef(p[i], y[i], -1.0);
        for (const Index j : x) b.add_coef(p[i], j, 0.35 - 0.8 * i);
      }
      for (const Index j : x) b.add_coef(o, j, 1.0);
      return b.build();
    }
  };
  const char* reason = "";
  {
    Parts q;
    const Model m = q.done();
    const auto c = certificate(m, &reason);
    REQUIRE(c != nullptr);
    CHECK(c->penalties() == 2 && c->entries() == 6);
    CHECK(c->allowance() >= 2e-6 && c->allowance() < 2.1e-6);
  }
  // Before the build (rows and columns added), and on the built model.
  struct Case {
    const char* what;
    std::function<void(Parts&)> add;
    std::function<void(Model&)> change;
  };
  const auto entry = [](Model& m, Index row, Index col) -> double& {
    for (Index k = m.A.begin(col); k < m.A.end(col); ++k) {
      if (m.A.index[k] == row) return m.A.value[k];
    }
    static double none = 0.0;
    CHECK(false);
    return none;
  };
  const double undefined = std::nan("");
  const std::vector<Case> cases = {
      {"a second row y >= 0.003", [](Parts& q) { q.b.add_coef(q.b.add_row("s", 0.003, kInf), q.y[0], 1.0); }, {}},
      {"a second row -y <= 0", [](Parts& q) { q.b.add_coef(q.b.add_row("s", -kInf, 0.0), q.y[0], -1.0); }, {}},
      {"a row over two penalties", [](Parts& q) { q.b.add_coef(q.p[0], q.y[1], -1.0); }, {}},
      {"a penalty in both rows", [](Parts& q) { q.b.add_coef(q.p[1], q.y[0], -1.0); }, {}},
      {"two penalties in one row, each once",
       [](Parts& q) {
         const Index z = q.b.add_col("z", 1.0, 0.0, kInf);
         q.b.add_coef(q.p[0], z, -1.0);
       },
       {}},
      {"a penalty in no row", [](Parts& q) { q.b.add_col("z", 1.0, 0.0, kInf); }, {}},
      {"a costed continuous column in the other row",
       [](Parts& q) { q.b.add_coef(q.o, q.b.add_col("z", 1.0, 0.0, kInf), 1.0); }, {}},
      {"a continuous column without cost", [](Parts& q) { q.b.add_coef(q.o, q.b.add_col("z", 0.0, 0.0, kInf), 1.0); }, {}},
      {"a cost on a binary", {}, [](Model& m) { m.obj[0] = 0.01; }},
      {"a tiny cost on a binary", {}, [](Model& m) { m.obj[2] = -1e-300; }},
      {"a cost that is not a number", {}, [=](Model& m) { m.obj[1] = undefined; }},
      {"a penalty's cost 2", {}, [](Model& m) { m.obj[3] = 2.0; }},
      {"a penalty's cost next to 1", {}, [](Model& m) { m.obj[4] = std::nextafter(1.0, 0.0); }},
      {"a penalty's cost -1", {}, [](Model& m) { m.obj[3] = -1.0; }},
      {"a penalty's lower bound 0.003", {}, [](Model& m) { m.col_lb[3] = 0.003; }},
      {"a penalty's lower bound -1", {}, [](Model& m) { m.col_lb[3] = -1.0; }},
      {"a free penalty", {}, [](Model& m) { m.col_lb[4] = -kInf; }},
      {"a penalty's upper bound", {}, [](Model& m) { m.col_ub[4] = 1e9; }},
      {"a penalty's bound that is not a number", {}, [=](Model& m) { m.col_ub[4] = undefined; }},
      {"an integer penalty", {}, [](Model& m) { m.col_type[3] = VarType::Integer; }},
      {"a semi-continuous penalty", {}, [](Model& m) { m.col_type[3] = VarType::SemiContinuous; }},
      {"a general integer", {}, [](Model& m) { m.col_ub[0] = 2.0; }},
      {"a fixed binary", {}, [](Model& m) { m.col_lb[0] = 1.0; }},
      {"a continuous x", {}, [](Model& m) { m.col_type[0] = VarType::Continuous; }},
      {"a penalty's entry 1", {}, [=](Model& m) { entry(m, 0, 3) = 1.0; }},
      {"a penalty's entry next to -1", {}, [=](Model& m) { entry(m, 0, 3) = std::nextafter(-1.0, 0.0); }},
      {"a penalty row with a lower side", {}, [](Model& m) { m.row_lb[0] = -50.0; }},
      {"a penalty row that is an equation", {}, [](Model& m) { m.row_lb[1] = m.row_ub[1]; }},
      {"a penalty row turned round", {}, [](Model& m) { m.row_lb[0] = m.row_ub[0], m.row_ub[0] = kInf; }},
      {"a penalty row's side not a number", {}, [=](Model& m) { m.row_ub[0] = undefined; }},
      {"a penalty row's side off the grid", {}, [](Model& m) { m.row_ub[0] = 0.255; }},
      {"a penalty row's side beyond 1e6", {}, [](Model& m) { m.row_ub[0] = 1e6 + 1.0; }},
      {"an entry off the grid", {}, [=](Model& m) { entry(m, 1, 2) = 0.355; }},
      {"an entry beyond 1e6", {}, [=](Model& m) { entry(m, 1, 2) = -std::nextafter(1e6, kInf); }},
      {"an entry next to 0", {}, [=](Model& m) { entry(m, 1, 2) = 1e-31; }},
      {"an entry not a number", {}, [=](Model& m) { entry(m, 1, 2) = undefined; }},
      {"an infinite entry in the other row", {}, [=](Model& m) { entry(m, 2, 2) = kInf; }},
      {"the other row's side not a number", {}, [=](Model& m) { m.row_lb[2] = undefined; }},
      {"an objective constant", {}, [](Model& m) { m.obj_offset = 0.5; }},
      {"a maximization", {}, [](Model& m) { m.sense = ObjSense::Maximize; }},
      {"a second objective", {}, [](Model& m) { m.objectives.emplace_back(); }},
      {"a quadratic objective", {}, [](Model& m) { m.add_q(0, 0, 1.0); }},
      {"a quadratic row", {}, [](Model& m) { m.add_qrow(2, 0, 1, 1.0); }},
      {"an SOS constraint", {}, [](Model& m) { m.sos.emplace_back(); }},
      {"an indicator constraint", {}, [](Model& m) { m.indicators.emplace_back(); }},
      {"an entry given twice", {}, [](Model& m) { m.A.index[m.A.begin(0) + 1] = m.A.index[m.A.begin(0)]; }},
  };
  for (const Case& c : cases) {
    Parts q;
    if (c.add) c.add(q);
    Model m = q.done();
    if (c.change) c.change(m);
    reason = "";
    const bool refused = certificate(m, &reason) == nullptr;
    if (!refused) std::printf("  taken: %s\n", c.what);
    CHECK(refused);
  }
}

TEST(soft_grid_limits) {
  const auto wide = [](int pen, int bins, double a) {
    ModelBuilder b;
    for (int j = 0; j < bins; ++j) b.add_col("x", 0.0, 0.0, 1.0, VarType::Integer);
    for (int i = 0; i < pen; ++i) {
      const Index y = b.add_col("y", 1.0, 0.0, kInf), r = b.add_row("p", -kInf, 1.0);
      b.add_coef(r, y, -1.0);
      for (int j = 0; j < bins; ++j) b.add_coef(r, j, a);
    }
    return b.build();
  };
  const char* reason = "";
  CHECK(certificate(wide(64, 3, 0.25), &reason) != nullptr);
  CHECK(certificate(wide(65, 3, 0.25), &reason) == nullptr);
  CHECK(certificate(wide(50, 200, 0.25), &reason) != nullptr);  // 10,000 entries
  CHECK(certificate(wide(51, 200, 0.25), &reason) == nullptr);
  CHECK(certificate(wide(1, 3, 1e6), &reason) != nullptr);
  CHECK(certificate(wide(1, 3, std::nextafter(1e6, kInf)), &reason) == nullptr);
  CHECK(certificate(wide(0, 3, 1.0), &reason) == nullptr);
  CHECK(certificate(wide(1, 0, 1.0), &reason) == nullptr);
  // The allowance: three entries 0.0016 off are 0.0048 and the slack 1e-6; 0.0017 off they are more than 0.005.
  CHECK(certificate(wide(1, 3, 0.2516), &reason) != nullptr);
  CHECK(certificate(wide(1, 3, 0.2517), &reason) == nullptr);
  // A wider feasibility tolerance stands in E once per penalty; a narrower one does not lower it.
  const auto loose = certificate(wide(4, 3, 0.25), &reason, 0, 1e-4), tight = certificate(wide(4, 3, 0.25), &reason, 0, 1e-9);
  REQUIRE(loose != nullptr && tight != nullptr);
  CHECK(loose->allowance() >= 4e-4 && tight->allowance() >= 4e-6);
  CHECK(certificate(wide(64, 3, 0.25), &reason, 0, 1e-4) == nullptr);
  // Bounds without a certificate's use.
  const auto c = certificate(wide(1, 3, 0.25), &reason);
  REQUIRE(c != nullptr);
  for (const double l : {kInf, -kInf, std::nan(""), 1e13, -1e13}) CHECK(!c->raise(l, 0.0).ok);
  for (const double t : {kInf, std::nan(""), -1.0}) CHECK(!c->raise(1.0, t).ok);
}

TEST(soft_grid_point_and_gap) {
  ModelBuilder b;
  for (int j = 0; j < 2; ++j) b.add_col("x", 0.0, 0.0, 1.0, VarType::Integer);
  const Index y = b.add_col("y", 1.0, 0.0, kInf), r = b.add_row("p", -kInf, 0.5), o = b.add_row("o", 1.0, 2.0);
  b.add_coef(r, 0, 1e6), b.add_coef(r, 1, 1.0), b.add_coef(r, y, -1.0);
  b.add_coef(o, 0, 1.0), b.add_coef(o, 1, 1.0);
  const Model m = b.build();
  CHECK(soft_grid_point(m, {0.0, 1.0, 0.5}).ok);
  CHECK_EQ(soft_grid_point(m, {0.0, 1.0, 0.5}).objective, 0.5);
  CHECK(soft_grid_point(m, {0.0, 1.0, 0.75}).ok);  // a slack above its least value is a point like any other
  CHECK(soft_grid_point(m, {1e-9, 1.0, 0.501}).ok);
  // x0 = -4e-7 hides 0.4 of the row: the rounded point misses it.
  CHECK(!soft_grid_point(m, {-4e-7, 1.0, 0.1}).ok);
  CHECK(!soft_grid_point(m, {0.0, 1.0 - 2e-6, 0.5}).ok);
  CHECK(!soft_grid_point(m, {0.0, 1.0, 0.5 - 2e-6}).ok);
  CHECK(!soft_grid_point(m, {0.0, 0.0, 0.0}).ok);
  CHECK(!soft_grid_point(m, {0.0, 1.0}).ok);
  CHECK(!soft_grid_point(m, {}).ok);
  CHECK(!soft_grid_point(m, {0.0, 1.0, std::nan("")}).ok);
  CHECK(!soft_grid_point(m, {0.0, 1.0, kInf}).ok);
  CHECK(soft_grid_gap_closed(1.0, 1.0, 0.0, 0.0));
  CHECK(!soft_grid_gap_closed(1.0, std::nextafter(1.0, 0.0), 0.0, 0.0));
  CHECK(!soft_grid_gap_closed(1.0, std::nextafter(1.0, 2.0), 1.0, 1.0));  // a bound above the point closes nothing
  CHECK(soft_grid_gap_closed(100.0, 99.9999, 0.0, 1.1e-6));
  CHECK(!soft_grid_gap_closed(100.0, 99.9999, 0.0, 0.9e-6));
  CHECK(!soft_grid_gap_closed(1.0, -kInf, kInf, kInf) && !soft_grid_gap_closed(kInf, 1.0, kInf, kInf));
}

// ---- whole solves ---------------------------------------------------------------------------------------------------

// Off, logging and on, over gaps down to 0 and data on and just off the grid: the same search for 0 and 1 (the work
// differs by the scan), never more nodes with 2, and every answer against the exact optimum. MILP_FOLD_INT at 0: a model
// with a certificate is not folded, so its scan would be in the work of the solve without the switch alone.
TEST(soft_grid_solves_against_the_optimum) {
  // MILP_OBJ_STEP (on by default since T-1317) closes these gaps itself
  const milp_test::ScopedObjStep step_off(0);
  milp_test::ScopedEnv env;
  env.set("MILP_FOLD_INT", "0");
  Rng rng(7);
  const SoftGridCounts c0 = soft_grid_counts();
  const Shape shapes[] = {{9, 3, 4, 6, 1}, {8, 4, 2, 6, 1}, {10, 3, 3, 12, 2}, {9, 3, 3, 40, 3}};
  long long nodes_off = 0, nodes_on = 0, fewer = 0, solves = 0;
  const int count = milp_test::sanitized_count(40, 8);
  for (int i = 0; i < count; ++i) {
    env.set("MILP_NO_CUTS", i % 2 ? "1" : nullptr);
    const milp_test::ScopedSwitch node_cuts(OnceSwitch::NoNodeCuts, i % 2 ? 1.0 : 0.0);
    const double off = i % 3 == 0 ? 0.0 : i % 3 == 1 ? 1e-9 : 1e-5;
    const Soft s = placement(rng, shapes[static_cast<size_t>(i) % 4], off);
    for (const double gap : {1e-4, 1e-6, 1e-8, 0.0}) {
      const SolverParams p = params(gap);
      const SolveResult a = run(s, "0", p);
      const SolveResult b = run(s, "1", p);
      const SolveResult c = run(s, "2", p);
      ++solves;
      CHECK(answer_ok(s, a, p) && answer_ok(s, c, p));
      CHECK(a.status == b.status && a.objective == b.objective && a.bound == b.bound && a.x == b.x);
      CHECK_EQ(a.stats.nodes, b.stats.nodes);
      CHECK_EQ(a.stats.lp_iterations, b.stats.lp_iterations);
      CHECK(b.stats.work > a.stats.work && b.stats.work - a.stats.work <= s.m.num_cols() + 2LL * s.m.num_rows() + s.m.num_nonzeros());
      CHECK(c.stats.nodes <= a.stats.nodes);
      if (a.status == Status::Optimal) CHECK(c.status == Status::Optimal);
      nodes_off += a.stats.nodes, nodes_on += c.stats.nodes, fewer += c.stats.nodes < a.stats.nodes;
    }
  }
  const SoftGridCounts n = since(c0);
  std::printf("  %lld solves: nodes %lld off, %lld on (%lld solves with fewer); answers on the certificate %lld, refused "
              "%lld\n", solves, nodes_off, nodes_on, fewer, n.answers, n.refused);
  CHECK(!g_inexact);
  CHECK_EQ(n.models, 2 * solves);  // one look per solve with the switch on: no nested solve takes part
  CHECK_EQ(n.certified, 2 * solves);
  CHECK_EQ(n.refused, 0);
  CHECK(n.answers > 0 && fewer > 0);
}

// The proof broken in whole searches, from a start that a wrong bound would call optimal: the next multiple of 1/10 for
// step 1, the next of 1/100 for step 4, for step 3 a point of the optimum's own interval that the narrow E takes for its end. The exact judgement has to see
// it, or it would not see a wrong certificate either; with the proof whole the same starts are improved to the optimum.
// The search alone, its root without cuts and heuristics by its options.
TEST(soft_grid_broken_proofs_give_wrong_answers) {
  const auto search = [](const Soft& s, const std::vector<double>& start, int broken) {
    const char* reason = "";
    SearchOptions o;
    o.start = start;
    o.root_cuts = o.root_heuristics = o.root_lns = o.feasibility_jump = false;
    o.soft_grid.use = std::make_shared<SoftGridUse>();
    o.soft_grid.use->cert = certificate(s.m, &reason, broken);
    o.soft_grid.use->mode = 2, o.soft_grid.use->often = true;
    o.soft_grid.check = [&s](const std::vector<double>& x) { return soft_grid_point(s.m, x); };
    const SolverParams p = params(1e-4);
    MipProblem q;
    const Logger log(p.verbosity);
    const Timer timer;
    REQUIRE(MipProblem::from_model(s.m, &q) && o.soft_grid.use->cert);
    return branch_and_bound(q, p, log, timer, o);
  };
  Rng rng(11);
  const Shape shapes[] = {{7, 3, 3, 12, 2}, {8, 3, 3, 25, 3}, {7, 4, 2, 12, 1}};
  // The sanitizer build tries fewer starts, and more only until one answer is wrong: up to the ordinary build's 20, which
  // has 4 wrong at step 3 (its first 2 have none; T-0889). The ordinary build tries 20 at every step.
  const int full = 20, want = milp_test::sanitized_count(full, 8);
  for (const int step : {1, 3, 4}) {
    int tried = 0, wrong = 0, on_it = 0;
    for (int i = 0; i < 4000 && (tried < want || (wrong == 0 && tried < full)); ++i) {
      const Soft s = placement(rng, shapes[i % 3], step == 3 ? 2e-5 : 0.0);
      const double z = number(s.best);
      double lo = 0.01 - 1e-6, hi = 0.01 + 1e-6;  // of the start above z
      if (step == 1) {
        const double up = std::floor(z * 10.0 + 1.0 + 1e-9) / 10.0 - z;
        lo = up - 1e-6, hi = up + 1e-6;
      } else if (step == 3) {
        const double l2 = std::round(z * 100.0) / 100.0 - 1e-6 * s.shape.bins * s.shape.res;  // without the data's part of E
        if (z > l2 - 3e-6) continue;
        lo = l2 - z, hi = lo + 0.9e-4 * z;
      }
      const std::vector<double> start = placement_above(s, lo, hi);
      if (z < 0.05 || start.empty()) continue;
      ++tried;
      const double own = 1e-6 * std::max(1.0, z);
      const MipResult good = search(s, start, 0), r = search(s, start, step);
      CHECK(good.status == Status::Optimal && good.bound <= z + own && good.objective <= z * (1.0 + 1e-4) + own);
      on_it += good.soft_grid;
      wrong += r.bound > z + own || (r.status == Status::Optimal && r.objective > z * (1.0 + 1e-4) + own);
    }
    std::printf("  proof broken at step %d: %d of %d answers wrong (whole: none, %d of them on the certificate)\n", step,
                wrong, tried, on_it);
    CHECK(tried >= want && tried <= full);
    if (!milp_test::kSanitized) CHECK_EQ(tried, full);
    CHECK(wrong > 0);
  }
}

// A stop at every early node count, and node LPs that fail: an open search claims nothing from the certificate, and
// after a failed LP there is none.
TEST(soft_grid_limits_and_lost_nodes) {
  const Plain plain;
  Rng rng(3);
  for (int i = 0; i < 4; ++i) {
    const Soft s = placement(rng, {8, 3, 3, 12, i}, i % 2 ? 1e-7 : 0.0);
    for (long long limit = 0; limit < 60; limit = limit < 8 ? limit + 1 : limit * 3 / 2) {
      SolverParams p = params(1e-6, 1 + i % 2);
      p.node_limit = limit;
      CHECK(answer_ok(s, run(s, "2", p), p));
    }
    for (const char* every : {"1", "2", "5", "11"}) {
      const milp_test::ScopedEnv fail("MILP_DEBUG_LP_FAIL", every);
      const SolverParams p = params(1e-6);
      const SolveResult a = run(s, "0", p);
      const SolveResult c = run(s, "2", p);
      CHECK(answer_ok(s, a, p) && answer_ok(s, c, p));
      if (a.status == Status::Optimal) CHECK(c.status == Status::Optimal);
    }
  }
}

// Interrupts from outside and from the callback, several threads, deterministic and not.
TEST(soft_grid_interrupted) {
  const Plain plain;
  Rng rng(5);
  const Soft s = placement(rng, {9, 3, 3, 12, 2}, 1e-8);
  int stopped = 0;
  for (const bool det : {false, true}) {
    for (const int us : {0, 200, 500, 1000, 2000, 4000, 8000, 16000}) {
      std::atomic<bool> flag{false};
      SolverParams p = params(1e-8, 3, det);
      p.interrupt = &flag;
      std::thread setter([&] {
        std::this_thread::sleep_for(std::chrono::microseconds(us));
        flag = true;
      });
      const SolveResult r = run(s, "2", p);
      setter.join();
      stopped += r.status == Status::Interrupted;
      CHECK(answer_ok(s, r, p));
      CHECK(r.status == Status::Optimal || r.status == Status::Interrupted);
    }
    SolverParams p = params(1e-8, 2, det);
    int calls = 0;
    p.on_incumbent = [&](const std::vector<double>&, double, double bound) {
      CHECK(bound <= number(s.best) + 1e-6 * std::max(1.0, number(s.best)));  // also while the search runs
      return ++calls >= 2;
    };
    CHECK(answer_ok(s, run(s, "2", p), p));
  }
  std::printf("  %d of 16 solves stopped by the flag\n", stopped);
}

// Presolve and restarts in between: the certificate is the model's, the incumbent is judged in the model's columns. The
// optimum as the start, so that the root fixes columns and restarts, and a gap that the certificate can close (E is up to
// 1.2e-5 here): `after` counts the restarted solves that end on it.
TEST(soft_grid_restarts) {
  Rng rng(22);
  long long solves = 0, restarts = 0, restarted = 0, after = 0;
  const SoftGridCounts c0 = soft_grid_counts();
  milp_test::ScopedEnv env;
  env.set("MILP_RESTART_FRAC", "0.001").set("MILP_RESTART_FRAC2", "0.001").set("MILP_RESTART_MIN", "1");
  env.set("MILP_RESTART_MINRED", "0").set("MILP_RESTART_WORK", "1e9").set("MILP_MAX_RESTARTS", "5");
  const Shape shapes[] = {{16, 2, 3, 40, 5}, {12, 2, 4, 40, 5}, {10, 3, 3, 40, 3}, {14, 2, 3, 25, 3}};
  const int count = milp_test::sanitized_count(40, 8);
  for (int i = 0; i < count; ++i) {
    const Soft s = placement(rng, shapes[i % 4], i % 2 ? 1e-6 : 0.0);
    const std::vector<double> start = placement_above(s, -1e-9, 1e-9);
    CHECK(!start.empty());
    for (const int threads : {1, 3}) {
      SolverParams p = params(i % 8 ? 3e-4 : 0.0, threads);
      p.seed = static_cast<unsigned>(i);
      const SoftGridCounts before = soft_grid_counts();
      const SolveResult r = run(s, "2", p, start);
      const long long more = r.stats.restarts + r.stats.tree_restarts;
      ++solves, restarts += more, restarted += more > 0;
      if (more > 0) after += since(before).answers;
      CHECK(answer_ok(s, r, p));
      CHECK(r.status == Status::Optimal);
    }
  }
  const SoftGridCounts n = since(c0);
  std::printf("  %lld solves, %lld of them with %lld restarts; answers on the certificate %lld, %lld after a restart; "
              "refused %lld\n", solves, restarted, restarts, n.answers, after, n.refused);
  CHECK(after > 0);
  CHECK_EQ(n.models, solves);
  CHECK_EQ(n.refused, 0);
}

// A start whose penalties lie above their least values, off the grid: an upper bound like any other.
TEST(soft_grid_start_with_slack) {
  const Plain plain;
  Rng rng(17);
  for (int i = 0; i < 6; ++i) {
    const Soft s = placement(rng, {8, 3, 1, 25, 4}, 0.0);
    for (const double more : {0.0, 0.0031, 0.5}) {
      std::vector<double> start(static_cast<size_t>(s.m.num_cols()), 0.0);
      std::vector<double> load(3, 0.0);
      for (size_t j = 0; j < 8; ++j) start[j * 3 + j % 3] = 1.0, load[j % 3] += s.w[j * 3 + j % 3];
      for (size_t k = 0; k < 3; ++k) start[24 + k] = std::max(0.0, load[k] - s.cap[k]) + more;
      const SolverParams p = params(1e-6);
      const SolveResult r = run(s, "2", p, start);
      CHECK(answer_ok(s, r, p));
      CHECK(r.status == Status::Optimal);
    }
  }
}

// The same process, again and at once: a deterministic solve with the certificate does not depend on the others.
TEST(soft_grid_solves_side_by_side) {
  const Plain plain;
  Rng rng(19);
  // Not one E, not one number of penalties: a certificate taken from the wrong solve would show.
  const Soft s[3] = {placement(rng, {9, 2, 4, 12, 2}, 0.0), placement(rng, {8, 3, 3, 12, 0}, 1e-5),
                     placement(rng, {7, 4, 2, 12, 2}, 1e-7)};
  const milp_test::ScopedEnv env("MILP_SOFT_GRID", "2");  // set once: the threads only read it
  const SolverParams p = params(1e-6);
  std::vector<SolveResult> alone, again(3), both(6);
  for (const Soft& q : s) alone.push_back(solve(q.m, p));
  for (size_t i = 0; i < 3; ++i) again[i] = solve(s[i].m, p);
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(s[i % 3].m, p); });
  for (std::thread& q : t) q.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    for (const SolveResult* r : {&again[i % 3], &both[i]}) {
      CHECK(answer_ok(s[i % 3], *r, p));
      CHECK(a.status == r->status && a.objective == r->objective && a.bound == r->bound && a.x == r->x);
      CHECK_EQ(a.stats.nodes, r->stats.nodes);
    }
  }
}

// Nothing set is 2 (T-0802): the same solve in every field, answers on the certificate among them; 0 is off, without even
// a look at the model.
TEST(soft_grid_default) {
  const Plain plain;
  // MILP_OBJ_STEP (on by default since T-1317) closes these gaps itself
  const milp_test::ScopedObjStep step_off(0);
  Rng rng(802);
  long long answers = 0;
  for (int i = 0; i < 12; ++i) {
    const Soft s = placement(rng, {9, 3, 4, 6, 1}, i % 2 ? 1e-9 : 0.0);
    const SolverParams p = params(1e-4);
    const SoftGridCounts c0 = soft_grid_counts();
    const SolveResult set = run(s, "2", p);
    const SoftGridCounts n = since(c0);
    const SoftGridCounts c1 = soft_grid_counts();
    const SolveResult unset = run(s, nullptr, p);
    const SoftGridCounts d = since(c1);
    CHECK(answer_ok(s, unset, p));
    CHECK(set.status == unset.status && set.objective == unset.objective && set.bound == unset.bound && set.x == unset.x);
    CHECK_EQ(set.stats.nodes, unset.stats.nodes);
    CHECK_EQ(set.stats.lp_iterations, unset.stats.lp_iterations);
    CHECK_EQ(set.stats.work, unset.stats.work);
    CHECK_EQ(d.models, 1);
    CHECK_EQ(d.closes, n.closes);
    CHECK_EQ(d.answers, n.answers);
    answers += d.answers;
    const SoftGridCounts c2 = soft_grid_counts();
    CHECK(answer_ok(s, run(s, "0", p), p));
    CHECK_EQ(since(c2).models, 0);
  }
  std::printf("  12 models with nothing set: %lld answers on the certificate\n", answers);
  CHECK(answers > 0);
  CHECK(!g_inexact);
}

// Solves that a solve makes itself get no certificate: the stages of several objectives, the reformulated model of an
// indicator. (Sub-MIPs: soft_grid_solves_against_the_optimum and soft_grid_restarts count one look per solve.)
TEST(soft_grid_not_in_nested_solves) {
  Rng rng(23);
  Soft s = placement(rng, {5, 2, 1, 25, 4}, 0.0);
  CHECK(!SearchOptions{}.soft_grid);  // what a sub-MIP starts from
  const SoftGridCounts c0 = soft_grid_counts();
  const SolverParams p = params(1e-6);
  Model two = s.m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  o.priority = -1;
  two.objectives.push_back(o);
  const milp_test::ScopedEnv env("MILP_SOFT_GRID", "2");
  CHECK(solve(two, p).status == Status::Optimal);
  CHECK_EQ(since(c0).models, 0);
  Model semi = s.m;
  semi.col_type[0] = VarType::SemiContinuous;
  semi.col_lb[0] = 1.0;
  CHECK(solve(semi, p).status == Status::Optimal);
  CHECK_EQ(since(c0).models, 0);
  CHECK(solve(s.m, p).status == Status::Optimal);
  CHECK_EQ(since(c0).models, 1);
}
