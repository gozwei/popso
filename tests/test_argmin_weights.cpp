// MILP_ARGMIN_WEIGHTS (T-0964; solver/argmin_weights.hpp; 2 by default since T-0993): groups of values over a few weights and which of
// them is the smallest, solved by a search over the weights. The oracle shares nothing with it. The data are integers times one
// unit. The weights with one pattern of ties and gaps are a polytope whose corners lie on k - 1 of the planes "two days of a
// group are equal", "a day is its gap above another one" and "a weight is 0": all of these corners are gone through in integer
// arithmetic, so the best of those that are solutions is the optimum. The first tests look at the search alone (its answers, its
// bound at every region, its proof broken on purpose as their control, each of its exits at every place it can fall), the next
// at what is read from a model, the others at whole solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/argmin_weights.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- models and the oracle ----------------------------------------------------------------------------------------

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}
template <class V>
auto& at(V& v, int i) {
  return v[static_cast<size_t>(i)];
}
using Ints = std::vector<long long>;
long long dot(const Ints& a, const Ints& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0LL); }

// The groups in the form "smallest", in units.
struct Day {
  Ints r;  // per weight
  long long gap = 1;
};
struct Group {
  std::vector<Day> days;
  int marked = -1;
  double gain = 0.0;
};
struct Data {
  int k = 0;
  double unit = 1.0;
  std::vector<Group> groups;
};

struct Vertex {
  Ints w;      // not negative, a multiple of the weights
  double gain;
};

// The gains at the weights a / sum(a); -1: not a solution.
double gains(const Data& d, const Ints& a) {
  const long long sum = std::accumulate(a.begin(), a.end(), 0LL);
  double value = 0.0;
  for (const Group& g : d.groups) {
    long long low = INT64_MAX;
    for (const Day& t : g.days) low = std::min(low, dot(t.r, a));
    for (size_t t = 0; t < g.days.size(); ++t) {
      const long long over = dot(g.days[t].r, a) - low;
      if (over > 0 && over < g.days[t].gap * sum) return -1.0;
      if (over == 0 && static_cast<int>(t) == g.marked) value += g.gain;
    }
  }
  return value;
}

// Every solution at a corner of the planes.
std::vector<Vertex> vertices(const Data& d) {
  const size_t k = static_cast<size_t>(d.k);
  std::set<Ints> planes;  // normals: the weights' sum is 1, so a constant c is c times it
  const auto plane = [&](Ints n) {
    long long g = 0;
    for (const long long v : n) g = std::gcd(g, v);
    if (g == 0) return;
    const long long lead = *std::find_if(n.begin(), n.end(), [](long long v) { return v != 0; });
    for (long long& v : n) v /= lead > 0 ? g : -g;
    planes.insert(n);
  };
  for (size_t i = 0; i < k; ++i) {
    Ints n(k, 0);
    n[i] = 1;
    plane(n);
  }
  for (const Group& g : d.groups) {
    for (const Day& a : g.days) {
      for (const Day& b : g.days) {
        if (&a == &b) continue;
        Ints n(k);
        for (size_t i = 0; i < k; ++i) n[i] = a.r[i] - b.r[i];
        plane(n);
        for (long long& v : n) v -= a.gap;
        plane(n);
      }
    }
  }
  const std::vector<Ints> all(planes.begin(), planes.end());
  std::set<Ints> seen;
  std::vector<Vertex> out;
  // The vectors that are 0 on the planes taken so far, by a basis.
  const std::function<void(size_t, const std::vector<Ints>&)> take = [&](size_t next, const std::vector<Ints>& basis) {
    if (basis.size() == 1) {
      Ints a = basis[0];
      if (std::accumulate(a.begin(), a.end(), 0LL) < 0) {
        for (long long& v : a) v = -v;
      }
      if (*std::min_element(a.begin(), a.end()) < 0 || !seen.insert(a).second) return;
      const double value = gains(d, a);
      if (value >= 0.0) out.push_back({a, value});
      return;
    }
    for (size_t j = next; j + basis.size() <= all.size() + 1; ++j) {
      size_t p = 0;
      while (p < basis.size() && dot(all[j], basis[p]) == 0) ++p;
      if (p == basis.size()) continue;
      const long long dp = dot(all[j], basis[p]);
      std::vector<Ints> less;
      for (size_t b = 0; b < basis.size(); ++b) {
        if (b == p) continue;
        const long long db = dot(all[j], basis[b]);
        Ints v(k);
        long long g = 0;
        for (size_t i = 0; i < k; ++i) g = std::gcd(g, v[i] = basis[b][i] * dp - basis[p][i] * db);
        for (long long& x : v) x /= g;
        less.push_back(std::move(v));
      }
      take(j + 1, less);
    }
  };
  std::vector<Ints> unit(k, Ints(k, 0));
  for (size_t i = 0; i < k; ++i) unit[i][i] = 1;
  take(0, unit);
  return out;
}

double best_of(const std::vector<Vertex>& v) {  // -1: no solution
  double best = -1.0;
  for (const Vertex& a : v) best = std::max(best, a.gain);
  return best;
}

// Small groups. Any: planted weights at which about half of the marked days are smallest. Ties: days that tie with the
// smallest one at the planted weights, along planes of their own. Gaps: days exactly their gap above it there. Copies: equal
// days, and days that are less than a gap above another one everywhere or nearly so. Zeros: a day that is 0, among values
// of both signs.
enum class Kind { Any, Ties, Gaps, Copies, Zeros };
constexpr Kind kKinds[] = {Kind::Any, Kind::Ties, Kind::Gaps, Kind::Copies, Kind::Zeros};

struct Shape {
  int k, groups, days, most, gap;  // values up to `most`, gaps up to `gap`
};

Data drawn_data(Rng& rng, const Shape& s, Kind kind, int weighted) {
  Data d;
  d.k = s.k;
  Ints plan(static_cast<size_t>(s.k));
  for (long long& v : plan) v = draw(rng, kind == Kind::Any ? 0 : 1, 3);
  if (std::accumulate(plan.begin(), plan.end(), 0LL) == 0) plan[0] = 1;
  const long long sum = std::accumulate(plan.begin(), plan.end(), 0LL);
  for (int g = 0; g < s.groups; ++g) {
    Group group;
    const int days = draw(rng, 2, s.days), gap = draw(rng, 1, s.gap);
    for (int t = 0; t < days; ++t) {
      Day day;
      day.gap = draw(rng, 0, 3) ? gap : draw(rng, 1, s.gap);
      for (int i = 0; i < s.k; ++i) day.r.push_back(draw(rng, kind == Kind::Zeros ? -s.most / 2 : 0, s.most));
      group.days.push_back(day);
    }
    const auto low = [&] {
      int m = 0;
      for (int t = 1; t < days; ++t) m = dot(at(group.days, t).r, plan) < dot(at(group.days, m).r, plan) ? t : m;
      return m;
    };
    const int m = low();
    for (int t = 0; t < days; ++t) {
      Day& day = at(group.days, t);
      if (t == m || (t != (m + 1) % days && draw(rng, 0, 1))) continue;
      if (kind == Kind::Ties || kind == Kind::Gaps) {
        // The smallest day plus something that is 0 at the plan, or its gap there.
        const int i = draw(rng, 0, s.k - 1), j = (i + draw(rng, 1, s.k - 1)) % s.k, c = draw(rng, 0, 1) ? 1 : -1;
        day.r = at(group.days, m).r;
        at(day.r, i) += c * at(plan, j), at(day.r, j) -= c * at(plan, i);
        if (kind == Kind::Gaps) {
          for (long long& v : day.r) v += day.gap;
        }
      } else if (kind == Kind::Copies) {
        day.r = at(group.days, m).r;
        if (draw(rng, 0, 1)) at(day.r, draw(rng, 0, s.k - 1)) += draw(rng, 1, s.gap + 1);
      } else if (kind == Kind::Zeros && t == (m + 1) % days) {
        std::fill(day.r.begin(), day.r.end(), 0);
      }
    }
    if (g == 0 || draw(rng, 0, 4)) {
      group.marked = draw(rng, 0, 1) ? low() : draw(rng, 0, days - 1);
      group.gain = weighted == 0 ? 1.0 : weighted == 1 ? draw(rng, 1, 9) : 0.1 * draw(rng, 1, 30);
    }
    d.groups.push_back(group);
  }
  (void)sum;
  return d;
}

// A model as a list of columns and rows, to be changed entry by entry before it is built.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Continuous;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
  };
  std::vector<Col> cols;
  std::vector<Row> rows;
  ObjSense sense = ObjSense::Minimize;
  std::vector<int> w, m, first;     // columns: the weights, per group M; first: its first day
  std::vector<int> z, p;            // per day
  int simplex = 0;                  // rows
  std::vector<int> cover;           // per group
  std::vector<int> on, off, below, value;  // per day
};

// The constant of the days that are not chosen: the least that cuts nothing.
double least_constant(const Data& d, const Group& g) {
  long long most = 0;
  for (int i = 0; i < d.k; ++i) {
    long long lo = INT64_MAX, hi = INT64_MIN;
    for (const Day& t : g.days) lo = std::min(lo, at(t.r, i)), hi = std::max(hi, at(t.r, i));
    most = std::max(most, hi - lo);
  }
  return static_cast<double>(std::max(most, 1LL)) * d.unit;
}

// sign -1: the largest value counts. tight: bounds and constants that just cut nothing (exact for a unit that is a power of 2).
Draft draft(const Data& d, double sign = 1.0, bool tight = false, ObjSense sense = ObjSense::Minimize) {
  Draft m;
  m.sense = sense;
  const auto col = [&](double cost, double lb, double ub, VarType type) {
    m.cols.push_back({cost, lb, ub, type});
    return static_cast<int>(m.cols.size()) - 1;
  };
  const auto row = [&](double lb, double ub, std::vector<std::pair<int, double>> a) {
    m.rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(m.rows.size()) - 1;
  };
  std::vector<std::pair<int, double>> ones;
  for (int i = 0; i < d.k; ++i) {
    m.w.push_back(col(0.0, 0.0, tight ? 1.0 : kInf, VarType::Continuous));
    ones.emplace_back(m.w.back(), 1.0);
  }
  m.simplex = row(1.0, 1.0, ones);
  for (const Group& g : d.groups) {
    const auto bounds = [&](long long lo, long long hi) {
      const double a = static_cast<double>(lo) * d.unit, b = static_cast<double>(hi) * d.unit;
      if (tight) return sign > 0.0 ? std::make_pair(a, b) : std::make_pair(-b, -a);
      return lo >= 0 && sign > 0.0 ? std::make_pair(0.0, kInf) : std::make_pair(-kInf, kInf);
    };
    long long least = INT64_MAX, largest = INT64_MIN;
    for (const Day& t : g.days) {
      least = std::min(least, *std::min_element(t.r.begin(), t.r.end()));
      largest = std::max(largest, *std::max_element(t.r.begin(), t.r.end()));
    }
    const auto [mlo, mhi] = bounds(least, largest);
    const int M = col(0.0, mlo, mhi, VarType::Continuous);
    m.m.push_back(M);
    m.first.push_back(static_cast<int>(m.z.size()));
    const double u = least_constant(d, g) * (tight ? 1.0 : 1.5);
    std::vector<std::pair<int, double>> all;
    for (size_t t = 0; t < g.days.size(); ++t) {
      const Day& day = g.days[t];
      const double e = static_cast<double>(day.gap) * d.unit, gain = static_cast<int>(t) == g.marked ? g.gain : 0.0;
      const int z = col(gain == 0.0 ? 0.0 : sense == ObjSense::Minimize ? -gain : gain, 0.0, 1.0, VarType::Binary);
      const auto [lo, hi] = bounds(*std::min_element(day.r.begin(), day.r.end()), *std::max_element(day.r.begin(), day.r.end()));
      const int p = col(0.0, lo, hi, VarType::Continuous);
      std::vector<std::pair<int, double>> def{{p, -1.0}};
      for (int i = 0; i < d.k; ++i) {
        if (at(day.r, i) != 0) def.emplace_back(at(m.w, i), sign * static_cast<double>(at(day.r, i)) * d.unit);
      }
      m.z.push_back(z), m.p.push_back(p);
      m.value.push_back(row(0.0, 0.0, def));
      m.below.push_back(row(0.0, kInf, {{p, sign}, {M, -sign}}));
      m.on.push_back(row(-kInf, u, {{z, u}, {p, sign}, {M, -sign}}));
      m.off.push_back(row(e, kInf, {{z, e}, {p, sign}, {M, -sign}}));
      all.emplace_back(z, 1.0);
    }
    m.cover.push_back(row(1.0, kInf, all));
  }
  return m;
}

// The model: as written, or with the rows, columns and entries in a random order, random names, and half of the rows written
// the other way round. place: where each column of the draft went.
Model build(const Draft& d, Rng* rng = nullptr, std::vector<int>* place = nullptr) {
  std::vector<int> cols(d.cols.size()), rows(d.rows.size());
  std::iota(cols.begin(), cols.end(), 0);
  std::iota(rows.begin(), rows.end(), 0);
  if (rng) shuffle(*rng, cols), shuffle(*rng, rows);
  std::vector<int> to(cols.size());
  ModelBuilder b;
  for (const int j : cols) {
    const Draft::Col& c = at(d.cols, j);
    const std::string name = rng ? "v" + std::to_string((*rng)()) + "_" + std::to_string(j) : "x" + std::to_string(j);
    at(to, j) = static_cast<int>(b.add_col(name, c.cost, c.lb, c.ub, c.type));
  }
  for (const int i : rows) {
    const Draft::Row& r = at(d.rows, i);
    const bool turn = rng && draw(*rng, 0, 1);
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i),
                                turn ? 0.0 - r.ub : r.lb, turn ? 0.0 - r.lb : r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, at(to, j), turn ? -v : v);
  }
  if (place) *place = to;
  Model m = b.build();
  m.sense = d.sense;
  return m;
}

ArgminInstance read(const Model& m) {
  ArgminInstance in;
  const char* reason = "";
  long long looked = 0;
  const bool ok = argmin_weights_read(m, &in, &reason, &looked);
  if (!ok) std::printf("  refused: %s\n", reason);
  REQUIRE(ok);
  return in;
}

// The reason why it is not read; empty if it is.
std::string refused(const Model& m, long long* looked = nullptr) {
  ArgminInstance in;
  const char* reason = "";
  long long seen = -1;
  const bool ok = argmin_weights_read(m, &in, &reason, &seen);
  if (looked) *looked = seen;
  CHECK_EQ(ok, *reason == '\0');
  return reason;
}

double told(const ArgminInstance& in, int64_t units) { return std::ldexp(static_cast<double>(units), in.exponent); }
bool same(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

// A finished search with the optimum, whose point is one of the model itself with that objective; -1: without a point.
bool right(const Model& m, const ArgminInstance& in, const ArgminResult& r, double best) {
  if (r.end != ArgminEnd::Complete || r.has_point != (best >= 0.0) || r.bound != (r.has_point ? r.value : -1)) return false;
  if (!r.has_point) return true;
  const std::vector<double> x = argmin_weights_point(in, r.w, m.num_cols());
  return same(told(in, r.value), best) && m.violation(x).max() <= 1e-9 &&
         same(std::abs(m.objective_value(x)), best);
}

// The unit so that the largest value is about 1 and a gap of 1 is a small part of it, or a power of 2.
double some_unit(int i, const Shape& s) {
  return i % 3 == 0 ? 1.0 : i % 3 == 1 ? std::ldexp(1.0, -std::ilogb(static_cast<double>(s.most)) - 1) : 1.0 / (s.most + 7.0);
}

// Few weights with many groups and fine gaps, more of them with less.
const std::vector<Shape> kShapes = {{2, 6, 5, 20, 3},  {3, 5, 4, 12, 3},    {4, 4, 3, 9, 3},      {5, 3, 3, 6, 2},   {3, 4, 3, 3000, 4},
                                    {2, 5, 6, 20000, 9}, {6, 2, 3, 6, 2},   {4, 3, 3, 400, 20},   {7, 2, 2, 4, 1},   {8, 2, 2, 3, 1}};

}  // namespace

// ---- the search ---------------------------------------------------------------------------------------------------

// MILP_FUZZ_ITERS / MILP_FUZZ_SEED: more models, another seed (the long fuzz).
TEST(argmin_weights_against_the_exact_optimum) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  Rng rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 1u);
  const int count = it_env ? std::max(1, std::atoi(it_env)) : milp_test::sanitized_count(1500, 15);
  int none = 0, zero = 0;
  long long regions = 0, most = 0, dead = 0, failed = 0, closed = 0, unproven = 0;
  for (int i = 0; i < count; ++i) {
    const Shape& s = at(kShapes, i % static_cast<int>(kShapes.size()));
    Data d = drawn_data(rng, s, kKinds[i / 10 % 5], i % 7 % 3);
    d.unit = some_unit(i / 50, s);
    const double best = best_of(vertices(d));
    const Model m = build(draft(d, i % 2 ? 1.0 : -1.0, false, i % 4 < 2 ? ObjSense::Minimize : ObjSense::Maximize), &rng);
    const ArgminInstance in = read(m);
    const ArgminResult r = argmin_weights_search(in, {});
    const bool ok = right(m, in, r, best);
    CHECK(ok);
    if (!ok) {
      std::printf("  model %d (%d weights, kind %d): best %g, search end %d point %d value %g bound %g, %lld regions, %lld tiny\n", i, d.k,
                  i / 10 % 5, best, static_cast<int>(r.end), r.has_point, told(in, r.value), told(in, r.bound), r.regions, r.tiny);
    }
    none += best < 0.0, zero += best == 0.0;
    regions += r.regions, most = std::max(most, r.regions);
    dead += r.dead, failed += r.failed, closed += r.closed, unproven += r.unproven;
  }
  std::printf("  %d models, %d without a solution, %d of value 0; %lld regions (at most %lld), %lld dead, %lld closed by an LP, %lld "
              "points failed a gap, %lld LPs unproven\n", count, none, zero, regions, most, dead, closed, failed, unproven);
  if (count >= 1500) CHECK(none > 20 && dead > 100 && failed > 100 && closed > 100);
}

namespace {

// Whether the weights a / sum(a) lie in the region with these corners. A share of a corner is 0 or far above 1e-9 for the small
// integers of the tests, so a point on a face is in it.
bool inside(const std::vector<double>& corners, const Ints& a) {
  const int k = static_cast<int>(a.size());
  const double sum = static_cast<double>(std::accumulate(a.begin(), a.end(), 0LL));
  std::vector<std::vector<double>> s(a.size(), std::vector<double>(a.size() + 1));
  for (int i = 0; i < k; ++i) {
    for (int c = 0; c < k; ++c) at(at(s, i), c) = at(corners, c * k + i);
    at(at(s, i), k) = static_cast<double>(at(a, i)) / sum;
  }
  for (int c = 0; c < k; ++c) {
    int p = c;
    for (int i = c + 1; i < k; ++i) p = std::abs(at(at(s, i), c)) > std::abs(at(at(s, p), c)) ? i : p;
    std::swap(at(s, c), at(s, p));
    REQUIRE(at(at(s, c), c) != 0.0);
    for (int i = 0; i < k; ++i) {
      const double f = i == c ? 0.0 : at(at(s, i), c) / at(at(s, c), c);
      for (int j = c; j <= k; ++j) at(at(s, i), j) -= f * at(at(s, c), j);
    }
  }
  for (int c = 0; c < k; ++c) {
    if (at(at(s, c), k) / at(at(s, c), c) < -1e-9) return false;
  }
  return true;
}

std::vector<double> weights_of(const Ints& a) {
  std::vector<double> w;
  const double sum = static_cast<double>(std::accumulate(a.begin(), a.end(), 0LL));
  for (const long long v : a) w.push_back(static_cast<double>(v) / sum);
  return w;
}

const std::vector<Shape> kSmall = {{2, 4, 4, 9, 3}, {3, 4, 4, 9, 3}, {4, 3, 3, 6, 2}, {3, 3, 3, 30, 4}};

}  // namespace

// The bound of every region that the search makes, and again after an LP: no solution in it has more, and a region without one
// may hold none. So for each step of the proof alone as well: without the LP, without the test for dead regions.
TEST(argmin_weights_bound_at_every_region) {
  Rng rng(2);
  long long regions = 0, held = 0, none = 0;
  for (int i = 0; i < milp_test::sanitized_count(240, 10); ++i) {
    Data d = drawn_data(rng, at(kSmall, i % 4), kKinds[i / 4 % 5], i % 3);
    d.unit = some_unit(i / 20, at(kSmall, i % 4));
    const std::vector<Vertex> all = vertices(d);
    const ArgminInstance in = read(build(draft(d)));  // the weights in the oracle's order
    ArgminOptions o;
    o.lp = i % 3 != 1, o.dead = i % 3 != 2, o.regions = 400;
    int bad = 0;
    o.look = [&](const std::vector<double>& corners, int64_t bound) {
      ++regions, none += bound < 0;
      for (const Vertex& v : all) {
        if (!inside(corners, v.w)) continue;
        ++held;
        bad += bound < 0 || told(in, bound) < v.gain - 1e-9;
      }
    };
    const ArgminResult r = argmin_weights_search(in, o);
    CHECK_EQ(bad, 0);
    CHECK(r.bound >= 0 || all.empty());
    CHECK(told(in, r.bound) >= best_of(all) - 1e-9);
    if (r.has_point) CHECK(told(in, r.value) <= best_of(all) + 1e-9);
  }
  std::printf("  %lld regions and bounds, %lld without a solution; %lld solutions in them\n", regions, none, held);
  CHECK(regions > 100 && none > 10 && held > 100);
}

namespace {

// Values with all 53 bits, and in each group two days that tie with the marked one at one point only where all groups' lines
// meet: a / 2^s. The computed values miss the ties there by their rounding. Every group's marked day is smallest at it.
Data rounded_ties(Rng& rng, int k, int groups) {
  Data d;
  d.k = k;
  d.unit = 0x1p-53;
  const auto big = [&](int bits) {
    const uint64_t high = rng();
    return static_cast<long long>((high << 32 | rng()) >> (64 - bits));
  };
  for (int g = 0; g < groups; ++g) {
    Group group;
    for (int t = 0; t < 3; ++t) group.days.push_back({Ints(static_cast<size_t>(k)), 1LL << 46});
    Ints& r = group.days[0].r;
    for (long long& v : r) v = (1LL << 51) + big(51);
    // At (1, 1) / 2, or (1, .., 1, 2, ..) / 2^s: what is added is 0 there.
    Ints v(static_cast<size_t>(k), 0);
    long long sum = 0;
    for (int i = 0; i + 1 < k; ++i) sum += at(v, i) = (big(48) - (1LL << 47)) * 2;
    v.back() = k == 2 ? -sum : -sum / 2;
    for (int i = 0; i < k; ++i) at(group.days[1].r, i) = at(r, i) + at(v, i), at(group.days[2].r, i) = at(r, i) - at(v, i);
    group.marked = 0;
    group.gain = 1.0;
    d.groups.push_back(group);
  }
  return d;
}

}  // namespace

// The control of the tests above: each step of the proof broken on purpose must give a wrong end that they would see.
TEST(argmin_weights_broken_proofs_are_seen) {
  for (int broken = 0; broken <= 5; ++broken) {
    Rng rng(3);
    int wrong = 0, lost = 0;
    const int count = milp_test::sanitized_count(300, 5);
    for (int i = 0; i < count; ++i) {
      const Shape& s = at(kSmall, i % 4);
      Data d = drawn_data(rng, s, kKinds[i / 4 % 5], i % 3);
      d.unit = some_unit(i / 20, s);
      const std::vector<Vertex> all = vertices(d);
      const double best = best_of(all);
      const Model m = build(draft(d));  // the weights in the oracle's order, for the witness
      const ArgminInstance in = read(m);
      ArgminOptions o;
      o.broken = broken;
      o.regions = broken == 4 ? 3 : 4000;
      for (const Vertex& v : all) {
        if (v.gain == best) o.witness = weights_of(v.w);
      }
      const ArgminResult r = argmin_weights_search(in, o);
      const bool bad = r.end == ArgminEnd::Complete ? !right(m, in, r, best) : told(in, r.bound) < best - 1e-9;
      CHECK(broken != 0 || r.end == ArgminEnd::Complete);
      wrong += bad;
      // The witness tells of each loss. (It can also be lost where another best solution is found.)
      CHECK(r.lost != nullptr || !bad || best < 0.0);
      CHECK(r.lost == nullptr || broken != 0);
      lost += r.lost != nullptr;
    }
    // The margin: ties that hold exactly and are missed by the rounding of the values. Without an LP, which finds the point first;
    // the search then has no end, but for a proof that is wrong.
    int rounded = 0;
    for (int i = 0; i < 400; ++i) {
      const int k = 2 + i % 2, groups = 12;
      const Data d = rounded_ties(rng, k, groups);
      REQUIRE(gains(d, k == 2 ? Ints{1, 1} : Ints{1, 1, 2}) == groups);
      const Model m = build(draft(d), &rng);
      const ArgminInstance in = read(m);
      ArgminOptions o;
      o.broken = broken == 4 ? 0 : broken;
      o.lp = false;
      o.regions = 300;
      o.accept = [](const std::vector<double>&, int64_t) { return false; };
      const ArgminResult r = argmin_weights_search(in, o);
      rounded += told(in, r.bound) < groups;
      o.lp = true, o.accept = nullptr, o.regions = kArgminRegions;
      if (broken == 0) CHECK(right(m, in, argmin_weights_search(in, o), groups));
    }
    std::printf("  proof step %d left out: %d of %d wrong, %d lost by a named step; ties missed by rounding: %d of 400\n", broken, wrong,
                count, lost, rounded);
    if (broken == 1) CHECK(rounded > 0);
    if (broken == 0) CHECK(wrong == 0 && rounded == 0);
    if (broken >= 2 && !milp_test::kSanitized) CHECK(wrong > 0);
  }
}

// Each exit at every place it can fall: the bound holds, and the point is one.
TEST(argmin_weights_ends_at_every_place) {
  Rng rng(4);
  int capped = 0, stopped = 0, with_point = 0, refused = 0;
  for (int i = 0; i < 40; ++i) {
    const Data d = drawn_data(rng, at(kSmall, i % 4), kKinds[i % 5], i % 3);
    const double best = best_of(vertices(d));
    const Model m = build(draft(d), &rng);
    const ArgminInstance in = read(m);
    const ArgminResult whole = argmin_weights_search(in, {});
    REQUIRE(right(m, in, whole, best));
    const auto check = [&](const ArgminResult& r) {
      CHECK(told(in, r.bound) >= best - 1e-9);
      if (r.has_point) {
        CHECK(told(in, r.value) <= best + 1e-9 && r.value <= r.bound);
        CHECK(m.violation(argmin_weights_point(in, r.w, m.num_cols())).max() <= 1e-9);
      }
      with_point += r.has_point;
    };
    int64_t last = in.total();
    for (long long n = 0; n <= std::min(whole.regions, 60LL); ++n) {
      ArgminOptions o;
      o.regions = n;
      ArgminResult r = argmin_weights_search(in, o);
      check(r);
      CHECK(r.end == (n < whole.regions ? ArgminEnd::Cap : ArgminEnd::Complete) && r.regions <= n);
      CHECK(r.bound <= last);  // more regions, no worse a bound
      last = r.bound;
      capped += r.end == ArgminEnd::Cap;
      long long polls = 0;
      o.regions = kArgminRegions;
      o.stop = [&] { return ++polls > n; };
      r = argmin_weights_search(in, o);
      check(r);
      CHECK(r.end == (n < whole.regions ? ArgminEnd::Stopped : ArgminEnd::Complete) && r.regions == std::min(n, whole.regions));
      stopped += r.end == ArgminEnd::Stopped;
    }
    ArgminOptions o;
    o.bytes = 0;
    check(argmin_weights_search(in, o));
    CHECK(argmin_weights_search(in, o).end == (whole.regions > 0 ? ArgminEnd::Cap : ArgminEnd::Complete));
    const long long before = work::now();
    argmin_weights_search(in, {});
    const long long all = work::now() - before;
    CHECK(all > whole.regions);
    for (const long long part : {0LL, all / 3, all / 2}) {
      o = {};
      o.work = part;
      const long long start = work::now();
      const ArgminResult r = argmin_weights_search(in, o);
      check(r);
      if (r.end == ArgminEnd::Cap) CHECK(work::now() - start >= part);
    }
    // A point that is refused is no point, and nothing is concluded from it.
    o = {};
    o.regions = 200;
    o.accept = [](const std::vector<double>&, int64_t) { return false; };
    const ArgminResult r = argmin_weights_search(in, o);
    CHECK(!r.has_point && r.w.empty() && told(in, r.bound) >= best - 1e-9);
    CHECK(best < 0.0 || r.end == ArgminEnd::Cap);
    refused += r.refused > 0;
  }
  std::printf("  %d searches at a cap, %d stopped, %d of all with a point, %d with refused ones\n", capped, stopped, with_point, refused);
  CHECK(capped > 20 && stopped > 20 && with_point > 20 && refused > 2);
}

// Gains as integers: never below the gain, by less than one unit above it, and their sum fits.
TEST(argmin_weights_units_of_the_gains) {
  Rng rng(5);
  for (int i = 0; i < 2000; ++i) {
    std::vector<double> gain;
    for (int n = draw(rng, 1, 40); n > 0; --n) {
      const double mantissa = 1.0 + draw(rng, 0, 1 << 20) * 0x1p-20;
      const double v = std::ldexp(mantissa, i % 4 == 0 ? 0 : draw(rng, -i % 200, i % 200));
      gain.push_back(draw(rng, 0, 4) ? v : 0.0);
    }
    if (i % 4 == 0) std::fill(gain.begin(), gain.end(), 1.0);
    int e = 0;
    const std::vector<int64_t> units = argmin_weights_units(gain, &e);
    int64_t sum = 0;
    double total = 0.0;
    for (size_t g = 0; g < gain.size(); ++g) {
      CHECK(gain[g] > 0.0 ? units[g] >= 1 : units[g] == 0);
      const double back = std::ldexp(static_cast<double>(units[g]), e);
      CHECK(back >= gain[g] && back <= gain[g] * (1.0 + 0x1p-52) + std::ldexp(1.0, e));
      sum += units[g], total += gain[g];
    }
    CHECK(sum >= 0 && sum < (int64_t{1} << 62));
    if (total > 0.0) CHECK(std::ldexp(1.0, e) <= 0x1p-59 * total);
    // Equal gains are equal units.
    if (i % 4 == 0) CHECK(std::all_of(units.begin(), units.end(), [&](int64_t u) { return u == units[0]; }));
  }
  int e = 1;
  CHECK(argmin_weights_units({0.0, 0.0}, &e) == std::vector<int64_t>({0, 0}) && e == 0);
}

// ---- the reader ---------------------------------------------------------------------------------------------------

// Every entry of the instance against the model that was written, whatever its order and names, and the numbers looked at.
TEST(argmin_weights_reads_any_order) {
  Rng rng(6);
  for (int i = 0; i < milp_test::sanitized_count(400, 8); ++i) {
    const Shape& s = at(kShapes, i % static_cast<int>(kShapes.size()));
    Data d = drawn_data(rng, s, kKinds[i / 10 % 5], i % 3);
    const bool tight = i % 2 == 0;
    d.unit = tight ? std::ldexp(1.0, -draw(rng, 0, 12)) : 1.0 / (s.most + 7.0);
    const double sign = i / 2 % 2 ? 1.0 : -1.0;
    Draft w = draft(d, sign, tight, i / 4 % 2 ? ObjSense::Minimize : ObjSense::Maximize);
    if (i % 5 == 0) {  // a day that is 0, by an equation with any entry
      for (const int r : w.value) {
        if (at(w.rows, r).a.size() == 1) at(w.rows, r).a[0].second = 2.5;
      }
    }
    if (i % 5 == 1) at(w.rows, w.simplex).a.front().second = 1.0, at(w.rows, w.below[0]).a = {{w.p[0], 3.0 * sign}, {w.m[0], -3.0 * sign}};
    std::vector<int> place;
    const Model m = build(w, i % 8 ? &rng : nullptr, &place);
    ArgminInstance in;
    const char* reason = "";
    long long looked = 0;
    REQUIRE(argmin_weights_read(m, &in, &reason, &looked));
    CHECK(looked > m.A.nnz() && looked < 8LL * (m.A.nnz() + m.num_cols() + m.num_rows()));
    CHECK(in.sign == sign && in.weights == d.k && in.groups() == static_cast<Index>(d.groups.size()));
    REQUIRE(in.days() == static_cast<Index>(w.z.size()) && in.value.size() == w.z.size() * in.k());
    int seen = 0;
    for (int g = 0; g < in.groups(); ++g) {
      int from = 0;
      while (at(place, at(w.m, from)) != at(in.m, g)) ++from;
      const Group& group = at(d.groups, from);
      CHECK_EQ(at(in.first, g + 1) - at(in.first, g), static_cast<Index>(group.days.size()));
      for (Index t = at(in.first, g); t < at(in.first, g + 1); ++t, ++seen) {
        int day = 0;
        while (at(place, at(w.z, at(w.first, from) + day)) != at(in.z, t)) ++day;
        CHECK_EQ(at(in.p, t), at(place, at(w.p, at(w.first, from) + day)));
        CHECK_EQ(at(in.gap, t), static_cast<double>(at(group.days, day).gap) * d.unit);
        CHECK_EQ(at(in.marked, g) == t, group.marked == day);
        for (int c = 0; c < d.k; ++c) {
          int i2 = 0;
          while (at(place, at(w.w, i2)) != at(in.w, c)) ++i2;
          CHECK_EQ(at(in.value, t * d.k + c), static_cast<double>(at(at(group.days, day).r, i2)) * d.unit);
        }
      }
      CHECK(group.marked < 0 ? at(in.gain, g) == 0 : same(told(in, at(in.gain, g)), group.gain));
    }
    CHECK_EQ(seen, static_cast<int>(w.z.size()));
  }
}

// One change of the model, each of them with its reason: nothing else is read.
TEST(argmin_weights_reads_nothing_else) {
  Rng rng(7);
  using Change = std::function<void(Draft&)>;
  const auto row = [](Draft& m, int i) -> Draft::Row& { return at(m.rows, i); };
  const auto drop = [](Draft& m, int i) { m.rows.erase(m.rows.begin() + i); };
  const std::vector<std::pair<const char*, Change>> changes = {
      // The controls of the task.
      {"numbers", [&](Draft& m) { m.rows.push_back({-kInf, 1.0, {{m.z[0], 1.0}, {m.z.back(), 1.0}}}); }},
      {"without a value and a smallest", [&](Draft& m) { drop(m, m.below[1]); }},
      {"continuous column with a cost", [&](Draft& m) { at(m.cols, m.w[0]).cost = -0.5; }},
      {"another number of integer columns", [&](Draft& m) { at(m.cols, m.w[0]).type = VarType::Integer; }},
      {"not their sum", [&](Draft& m) {  // one day over a column of its own beside the weights
         m.cols.push_back({0.0, 0.0, 1.0, VarType::Continuous});
         row(m, m.value[0]).a.emplace_back(static_cast<int>(m.cols.size()) - 1, 1.0);
       }},
      // Others, most of them with the numbers of rows, columns and entries kept.
      {"equation with a smallest value", [&](Draft& m) { row(m, m.value[0]).a[1].first = m.m[1]; }},
      {"covering row that is not over one group", [&](Draft& m) { row(m, m.cover[0]).a = {{m.z[0], 1.0}, {m.z.back(), 1.0}}; }},
      {"covering row that is not over one group", [&](Draft& m) { row(m, m.cover[0]).a.pop_back(); }},
      {"covering row that is not over one group", [&](Draft& m) { row(m, m.cover[0]).a[0].second = 2.0; }},
      {"two covering rows of one group", [&](Draft& m) { row(m, m.cover[0]).a = row(m, m.cover[1]).a; }},
      {"not a covering row", [&](Draft& m) { row(m, m.cover[0]).lb = 2.0; }},
      {"not a covering row", [&](Draft& m) { row(m, m.cover[0]).ub = 1.0; }},
      {"not a covering row", [&](Draft& m) { std::swap(row(m, m.cover[0]).lb, row(m, m.cover[0]).ub), row(m, m.cover[0]).lb = -kInf; }},
      {"without a value and a smallest", [&](Draft& m) { row(m, m.below[0]).a[1].first = m.p[1]; }},
      {"inequality that is not between a value and a smallest", [&](Draft& m) {
         std::swap(row(m, m.below[0]).a[1].first, row(m, m.below[at(m.first, 1)]).a[0].first);
       }},
      {"held against the wrong smallest", [&](Draft& m) {
         std::swap(row(m, m.below[0]).a[1].first, row(m, m.below[at(m.first, 1)]).a[1].first);
       }},
      {"held against the wrong smallest", [&](Draft& m) { for (auto& e : row(m, m.below[0]).a) e.second = -e.second; }},
      {"held against the wrong smallest", [&](Draft& m) { row(m, m.below[0]).a[0].second *= 2.0; }},
      {"inequality that is not between two", [&](Draft& m) { row(m, m.below[0]).lb = -1.0; }},
      {"inequality that is not between two", [&](Draft& m) { row(m, m.below[0]).ub = 9.0; }},
      {"two rows of one kind", [&](Draft& m) {  // the second day's place in both of its rows but the last two to the first one
         std::swap(row(m, m.value[0]).a[0].first, row(m, m.below[1]).a[0].first);
         std::swap(row(m, m.value[1]), row(m, m.below[1]));
       }},
      {"side is not the entry", [&](Draft& m) { row(m, m.on[0]).ub += 1.0; }},
      {"side is not the entry", [&](Draft& m) { row(m, m.off[0]).lb *= 2.0; }},
      {"no side or with two", [&](Draft& m) { row(m, m.on[0]).lb = -50.0; }},
      {"difference of two columns", [&](Draft& m) { row(m, m.on[0]).a[1].second *= 2.0; }},
      {"smallest and largest", [&](Draft& m) {
         for (auto& e : row(m, m.on[0]).a) e.second = e.first == m.z[0] ? e.second : -e.second;
       }},
      {"two rows of one kind", [&](Draft& m) { row(m, m.on[0]) = row(m, m.off[0]); }},
      {"binary of two values", [&](Draft& m) { row(m, m.on[0]).a[1].first = m.p[1], row(m, m.on[1]).a[1].first = m.p[0]; }},
      {"binary of two values", [&](Draft& m) { row(m, m.on[0]).a[2].first = m.m[1]; }},
      {"value with two equations", [&](Draft& m) { std::swap(row(m, m.value[0]).a[0].first, row(m, m.below[1]).a[0].first); }},
      {"equation of two values", [&](Draft& m) { std::swap(row(m, m.value[0]).a[1].first, row(m, m.below[1]).a[0].first); }},
      {"value whose own entry is not 1", [&](Draft& m) { row(m, m.value[0]).a[0].second = 2.0; }},
      {"value with a constant", [&](Draft& m) { row(m, m.value[0]).lb = row(m, m.value[0]).ub = 1.0; }},
      {"not their sum", [&](Draft& m) { row(m, m.simplex).lb = row(m, m.simplex).ub = 2.0; }},
      {"not their sum", [&](Draft& m) { row(m, m.simplex).a[0].second = 2.0; }},
      {"not their sum", [&](Draft& m) { row(m, m.simplex).a.pop_back(); }},
      {"an inequality that is not between two", [&](Draft& m) { row(m, m.simplex).ub = kInf; }},
      {"bounds cut the simplex", [&](Draft& m) { at(m.cols, m.w[0]).lb = 0.1; }},
      {"bounds cut the simplex", [&](Draft& m) { at(m.cols, m.w[0]).ub = 0.9; }},
      {"bounds are not 0 and 1", [&](Draft& m) { at(m.cols, m.z[0]).ub = 0.0; }},
      {"bounds are not 0 and 1", [&](Draft& m) { at(m.cols, m.z[0]).lb = 1.0; }},
      {"does not reward", [&](Draft& m) { at(m.cols, m.z[0]).cost = 1.0; }},
      {"no costs", [&](Draft& m) { for (const int j : m.z) at(m.cols, j).cost = 0.0; }},
      {"two costs in a group", [&](Draft& m) { at(m.cols, m.z[0]).cost = at(m.cols, m.z[1]).cost = -1.0; }},
      {"continuous column with a cost", [&](Draft& m) { at(m.cols, m.p[0]).cost = 1e-12; }},
      {"continuous column with a cost", [&](Draft& m) { at(m.cols, m.m[0]).cost = 1.0; }},
      {"another number of integer columns", [&](Draft& m) { at(m.cols, m.p[0]).type = VarType::Integer; }},
      {"not a linear model", [&](Draft& m) { at(m.cols, m.p[0]).type = VarType::SemiContinuous, at(m.cols, m.p[0]).ub = 50.0; }},
  };
  std::set<std::string> seen;
  for (size_t c = 0; c < changes.size(); ++c) {
    int named = 0;  // in another order another row may be the first that is wrong
    for (int i = 0; i < 12; ++i) {
      Data d = drawn_data(rng, {3 + i % 2, 3, 3, 9, 2}, Kind::Any, 1);
      // Two days or more, no value without weights, the first group's cost on its last day.
      for (Group& g : d.groups) {
        for (Day& t : g.days) {
          for (long long& v : t.r) v += 1;
        }
      }
      d.groups[0].marked = static_cast<int>(d.groups[0].days.size()) - 1, d.groups[0].gain = 2.0;
      Draft w = draft(d, i % 3 ? 1.0 : -1.0);
      CHECK(refused(build(w, &rng)).empty());
      changes[c].second(w);
      const std::string why = refused(build(w, i % 4 ? &rng : nullptr));
      CHECK(!why.empty());
      named += why.find(changes[c].first) != std::string::npos;
      seen.insert(why);
    }
    CHECK(named > 0);
    if (named == 0) std::printf("  change %zu: never \"%s\"\n", c, changes[c].first);
  }
  std::printf("  %zu changes, %zu reasons\n", changes.size(), seen.size());
}

// Bounds and constants that just cut nothing are read, and those one unit in the last place tighter are not.
TEST(argmin_weights_bounds_that_can_cut) {
  Rng rng(8);
  for (int i = 0; i < 60; ++i) {
    Data d = drawn_data(rng, {3, 3, 3, 9, 2}, kKinds[i % 5], 0);
    d.unit = 0.125;
    const double sign = i % 2 ? 1.0 : -1.0;
    const Draft w = draft(d, sign, true);
    CHECK(refused(build(w, &rng)).empty());
    const int day = draw(rng, 0, static_cast<int>(w.z.size()) - 1), g = draw(rng, 0, 2);
    const auto inward = [&](Draft::Col& c, bool low) { (low ? c.lb : c.ub) = std::nextafter(low ? c.lb : c.ub, low ? kInf : -kInf); };
    for (const bool low : {true, false}) {
      Draft x = w;
      inward(at(x.cols, at(x.p, day)), low);
      CHECK_EQ(refused(build(x, &rng)), std::string("a value whose bounds can cut"));
      x = w;
      inward(at(x.cols, at(x.m, g)), low);
      CHECK_EQ(refused(build(x, &rng)), std::string("a smallest value whose bounds can cut"));
    }
    // The constant of the day that is farthest above another one at a corner.
    Draft x = w;
    for (const int r : x.on) {
      const double u = std::nextafter(at(x.rows, r).ub, 0.0);
      at(x.rows, r).ub = at(x.rows, r).a[0].second = u;
    }
    const bool all_equal = std::all_of(d.groups.begin(), d.groups.end(), [](const Group& q) {
      return std::all_of(q.days.begin(), q.days.end(), [&](const Day& t) { return t.r == q.days[0].r; });
    });
    CHECK_EQ(refused(build(x, &rng)), std::string(all_equal ? "" : "a constant that can cut a day that is not chosen"));
  }
}

// The numbers of rows, columns and entries alone settle nearly every other model, and gaps have to stand out from the rounding.
TEST(argmin_weights_sizes) {
  Rng rng(9);
  long long looked = -1;
  ModelBuilder b;
  CHECK(!refused(b.build(), &looked).empty() && looked == 0);
  // One weight and nine are too few and too many: other numbers than the model's.
  for (const int k : {1, 9}) {
    Data d;
    d.k = k;
    for (int g = 0; g < 3; ++g) d.groups.push_back({{{Ints(static_cast<size_t>(k), 2), 1}, {Ints(static_cast<size_t>(k), 1), 1}}, 0, 1.0});
    CHECK(!refused(build(draft(d), &rng)).empty());
  }
  // A group of one day.
  Data d = drawn_data(rng, {3, 3, 3, 9, 2}, Kind::Any, 0);
  d.groups[1].days.resize(1), d.groups[1].marked = 0;
  CHECK(!refused(build(draft(d), &rng)).empty());
  // Gaps from 1e-2 to 1e-6 at values around 1 are held apart from their rounding, 1e-12 is not; nor any gap at values of 1e6.
  d = drawn_data(rng, {3, 3, 3, 9, 1}, Kind::Any, 0);
  for (const double e : {1e-2, 1e-4, 1e-5, 1e-6, 1e-12}) {
    Draft w = draft(d);
    for (const int r : w.off) at(w.rows, r).lb = at(w.rows, r).a[0].second = e;
    CHECK_EQ(refused(build(w, &rng)), std::string(e > 1e-9 ? "" : "a gap too small for the size of the values"));
  }
  d.unit = 1e6;
  CHECK_EQ(refused(build(draft(d), &rng)), std::string("a gap too small for the size of the values"));
}

TEST(argmin_weights_reads_linear_models_only) {
  Rng rng(10);
  const Model m = build(draft(drawn_data(rng, {3, 3, 3, 9, 2}, Kind::Any, 0)), &rng);
  CHECK(refused(m).empty());
  Model x = m;
  x.obj_offset = 1.0;
  CHECK_EQ(refused(x), std::string("an objective constant"));
  x = m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  x.objectives.push_back(o);
  CHECK_EQ(refused(x), std::string("not a linear model with one objective"));
}

// ---- whole solves -------------------------------------------------------------------------------------------------

namespace {

SolverParams quiet(int threads = 1, bool det = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// A result that may be returned, judged by the optimum (best: the most that can be gained, -1: no solution): a point of the
// model, a bound that holds, a verdict that is so.
bool holds(const Model& m, const SolveResult& r, double best, const SolverParams& p) {
  const double gain = m.sense == ObjSense::Minimize ? -r.objective : r.objective, slack = 1e-6 * (1.0 + best);
  const double bound = m.sense == ObjSense::Minimize ? -r.bound : r.bound;
  if (r.status == Status::Infeasible) return best < 0.0 && !r.has_solution;
  if (best < 0.0) return r.status != Status::Optimal && !r.has_solution;
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || gain > best + slack)) return false;
  if (bound < best - 1e-9 * (1.0 + best)) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && best - gain <= std::max(p.mip_abs_gap, p.mip_rel_gap * best) + slack;
}

ArgminCounts since(const ArgminCounts& c) {
  const ArgminCounts n = argmin_weights_counts();
  return {n.looked - c.looked, n.tried - c.tried, n.complete - c.complete, n.capped - c.capped, n.stopped - c.stopped};
}

// Gaps that the solver's tolerance does not reach.
const std::vector<Shape> kCoarse = {{3, 3, 3, 9, 3}, {2, 4, 4, 9, 3}, {4, 3, 3, 6, 2}, {5, 2, 3, 5, 2}};
Data coarse(Rng& rng, int i) {
  Data d = drawn_data(rng, at(kCoarse, i % 4), kKinds[i / 4 % 5], i % 3);
  if (i % 2) d.unit = 1.0 / 16.0;
  return d;
}

}  // namespace

TEST(argmin_weights_solves_against_the_optimum) {
  Rng rng(11);
  const int count = milp_test::sanitized_count(100, 10);
  int none = 0;
  for (int i = 0; i < count; ++i) {
    const Data d = coarse(rng, i);
    const Model m = build(draft(d, i % 3 ? 1.0 : -1.0, i % 5 == 0, i % 7 ? ObjSense::Minimize : ObjSense::Maximize), &rng);
    const double best = best_of(vertices(d));
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    ArgminCounts before = argmin_weights_counts();
    const SolveResult off = [&] {
      const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "0");
      return solve(m, p);
    }();
    CHECK(off.status == (best < 0.0 ? Status::Infeasible : Status::Optimal) && holds(m, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    for (const char* mode : {"1", static_cast<const char*>(nullptr)}) {  // not set: 2
      const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", mode);
      before = argmin_weights_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).tried == 1 && since(before).complete == 1);
      CHECK(r.status == off.status && holds(m, r, best, p) && !r.gap_open);
      if (mode || best < 0.0) continue;
      CHECK(r.stats.nodes == 0 && r.stats.lp_iterations == 0 && r.stats.work > 0);
      CHECK(m.violation(r.x).max() <= 1e-9 && same(std::abs(r.objective), best));
      CHECK_EQ(r.bound, r.objective);
    }
    none += best < 0.0;
  }
  std::printf("  %d models, %d without a solution\n", count, none);
  if (!milp_test::kSanitized) CHECK(none > 0);
}

// Models with another row, with the search on: the ordinary solve's, up to the entries looked at.
TEST(argmin_weights_changed_models_are_solved) {
  Rng rng(12);
  for (int i = 0; i < milp_test::sanitized_count(30, 5); ++i) {
    Draft w = draft(coarse(rng, i));
    if (i % 3 == 0) w.rows.push_back({-kInf, 1.0, {{w.z[0], 1.0}, {w.z.back(), 1.0}}});
    if (i % 3 == 1) at(w.cols, w.w[0]).cost = -0.5;
    if (i % 3 == 2) at(w.cols, w.w[0]).type = VarType::Integer;
    const Model m = build(w, &rng);
    const SolverParams p = quiet();
    const SolveResult off = [&] {
      const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "0");
      return solve(m, p);
    }();
    const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
    const ArgminCounts before = argmin_weights_counts();
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    CHECK(off.status == r.status && off.x == r.x && off.bound == r.bound && off.stats.nodes == r.stats.nodes);
    CHECK_EQ(off.stats.lp_iterations, r.stats.lp_iterations);
    CHECK(r.stats.work >= off.stats.work && r.stats.work < off.stats.work + 1000);
  }
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong.
TEST(argmin_weights_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
  for (const int broken : {0, 2, 3, 4, 5}) {  // 1: argmin_weights_broken_proofs_are_seen has the ties that show it
    const milp_test::ScopedEnv how("MILP_DEBUG_ARGMIN_WEIGHTS", std::to_string(broken).c_str());
    const milp_test::ScopedEnv cap("MILP_DEBUG_ARGMIN_WEIGHTS_REGIONS", broken == 4 ? "3" : "4000");
    Rng rng(13);
    int wrong = 0;
    const int count = 200;
    for (int i = 0; i < count; ++i) {
      const Data d = coarse(rng, i);
      const Model m = build(draft(d), &rng);
      SolverParams p = quiet();
      p.mip_rel_gap = 0.0;
      wrong += !holds(m, solve(m, p), best_of(vertices(d)), p);
    }
    std::printf("  proof step %d left out: %d of %d wrong\n", broken, wrong, count);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// Past a cap the ordinary solve answers, with the best point so far as its start; its bound is no worse than the search's.
TEST(argmin_weights_cap_goes_on) {
  Rng rng(14);
  int capped = 0, tightened = 0;
  for (int i = 0; i < milp_test::sanitized_count(24, 4); ++i) {
    const Data d = coarse(rng, i);
    const Model m = build(draft(d), &rng);
    const double best = best_of(vertices(d));
    const ArgminInstance in = read(m);
    const long long all = argmin_weights_search(in, {}).regions;
    for (const char* mode : {"1", "2"}) {
      const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", mode);
      for (const long long regions : {1LL, 2LL, all / 2, all}) {
        if (regions < 1) continue;
        const milp_test::ScopedEnv cap("MILP_DEBUG_ARGMIN_WEIGHTS_REGIONS", std::to_string(regions).c_str());
        ArgminCounts before = argmin_weights_counts();
        SolverParams p = quiet(1 + i % 2, i % 4 < 2);
        SolveResult r = solve(m, p);
        const ArgminCounts n = since(before);
        CHECK(n.tried == 1 && n.capped == (regions < all) && n.complete == (regions >= all));
        CHECK(r.status == (best < 0.0 ? Status::Infeasible : Status::Optimal) && holds(m, r, best, p));
        capped += static_cast<int>(n.capped);
        if (n.capped == 0 || best < 0.0) continue;
        // No node for the ordinary solve: the bound of mode 2 is at least that of the regions, and mode 1 says nothing of it.
        ArgminOptions o;
        o.regions = regions;
        const double bound = told(in, argmin_weights_search(in, o).bound);
        p = quiet();
        p.time_limit = 60.0;
        p.work_limit = 1.0 + static_cast<double>(m.A.nnz()) * 200.0;
        r = solve(m, p);
        CHECK(holds(m, r, best, p));
        if (*mode == '2') CHECK(-r.bound <= std::max(bound, r.has_solution ? -r.objective : 0.0) + 1e-9);
        tightened += *mode == '2' && r.status != Status::Optimal && is_finite(r.bound);
      }
    }
  }
  std::printf("  %d solves past a cap, %d ended at the work limit with a bound\n", capped, tightened);
  CHECK(capped > 10);
}

// The better bound only, never beyond the answer's own objective, and OPTIMAL only for a limit whose gap it closes.
TEST(argmin_weights_tightened_bounds) {
  Model low, high;
  high.sense = ObjSense::Maximize;
  SolverParams p;
  p.mip_rel_gap = 1e-4, p.mip_abs_gap = 1e-10;
  const auto result = [](Status s, bool point, double objective, double bound) {
    SolveResult r;
    r.status = s, r.has_solution = point, r.objective = objective, r.bound = bound;
    return r;
  };
  for (const double sign : {1.0, -1.0}) {
    const Model& m = sign > 0.0 ? low : high;
    const auto check = [&](Status s, bool point, double objective, double bound, double proven, bool changed, Status then, double left) {
      SolveResult r = result(s, point, sign * objective, sign * bound);
      CHECK_EQ(argmin_weights_tighten(m, p, sign * proven, r), changed);
      CHECK(r.status == then && r.bound == sign * left && r.objective == sign * objective);
    };
    check(Status::TimeLimit, true, -21.0, -95.0, -41.0, true, Status::TimeLimit, -41.0);
    check(Status::TimeLimit, true, -41.0, -95.0, -41.0, true, Status::Optimal, -41.0);
    check(Status::NodeLimit, true, -41.0, -95.0, -40.0, true, Status::Optimal, -41.0);  // a point within the tolerance
    check(Status::Interrupted, true, -41.0, -95.0, -41.0, true, Status::Interrupted, -41.0);
    check(Status::MemoryLimit, false, kInf, -95.0, -41.0, true, Status::MemoryLimit, -41.0);
    check(Status::TimeLimit, false, kInf, -kInf, -41.0, true, Status::TimeLimit, -41.0);
    check(Status::TimeLimit, true, -21.0, -30.0, -41.0, false, Status::TimeLimit, -30.0);
    check(Status::Optimal, true, -41.0, -41.002, -41.0, true, Status::Optimal, -41.0);
    check(Status::Infeasible, false, kInf, kInf, -41.0, false, Status::Infeasible, kInf);
  }
}

// The limits of the solve: the status of the limit, at most a point, and a bound that holds.
TEST(argmin_weights_limits_of_the_solve) {
  Rng rng(15);
  const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
  Data d;
  Model m;
  SolveResult whole;
  double best = -1.0;
  long long regions = 0;
  int points = 0;
  for (int tries = 0; regions < 40 || points < 2; ++tries) {  // one that takes a while, and finds a point on its way
    REQUIRE(tries < 5000);
    d = drawn_data(rng, {3, 10, 4, 30, 3}, Kind::Any, 1);
    m = build(draft(d), &rng);
    points = 0;
    ArgminOptions o;
    o.accept = [&](const std::vector<double>&, int64_t) { return ++points > 0; };
    regions = argmin_weights_search(read(m), o).regions;
  }
  best = best_of(vertices(d));
  SolverParams p = quiet();
  whole = solve(m, p);
  REQUIRE(whole.status == Status::Optimal);
  p.time_limit = 0.0;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::TimeLimit && holds(m, r, best, p) && !r.has_solution);
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  r = solve(m, p);
  CHECK(r.status == Status::Interrupted && holds(m, r, best, p) && !r.has_solution);
  // The work limit, anywhere: reached, the solve ends with it, and the same limit gives the same end.
  int stopped = 0, with_point = 0;
  for (int k = 0; k <= 40; ++k) {
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 40.0;
    const ArgminCounts before = argmin_weights_counts();
    r = solve(m, p);
    CHECK(holds(m, r, best, p));
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(is_finite(r.bound) && static_cast<double>(r.stats.work) <= p.work_limit + 200000.0);
      ++stopped;
      with_point += r.has_solution;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.bound == r.bound && again.stats.work == r.stats.work);
  }
  std::printf("  %lld regions; %d of 41 work limits reached, %d with a point\n", regions, stopped, with_point);
  CHECK(stopped > 5 && with_point > 0);
  {  // Mode 1 says nothing of the bound, not at a limit either.
    const milp_test::ScopedEnv one("MILP_ARGMIN_WEIGHTS", "1");
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) / 2.0;
    r = solve(m, p);
    CHECK(r.status == Status::IterationLimit && !is_finite(r.bound));
  }
  // A memory limit too low for the regions: not tried, the ordinary solve has its say.
  const Data small = coarse(rng, 0);
  const Model s = build(draft(small));
  p = quiet();
  p.mem_limit_mb = 0;
  const ArgminCounts before = argmin_weights_counts();
  r = solve(s, p);
  CHECK(holds(s, r, best_of(vertices(small)), p));
  CHECK(since(before).looked == 1 && since(before).tried == 0);
}

// The callback and the trace see each better point; a callback that stops keeps the point it stopped on.
TEST(argmin_weights_callback_and_trace) {
  Rng rng(16);
  const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
  int points = 0, stops = 0;
  for (int i = 0; i < 200; ++i) {
    const Data d = drawn_data(rng, {3, 5, 4, 12, 3}, kKinds[i % 5], 1);
    const Model m = build(draft(d), &rng);
    const double best = best_of(vertices(d));
    if (best <= 0.0) continue;
    SolverParams p = quiet();
    p.trace_incumbents = true;
    double last = kInf;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double bound) {
      CHECK(objective < last && bound <= -best && m.violation(point).max() <= 1e-9 && m.objective_value(point) == objective);
      last = objective;
      x = point;
      ++calls;
      return false;
    };
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && same(-last, best) && x == r.x);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK(r.incumbent_trace.back().last_objective == r.objective);
    CHECK_EQ(r.incumbent_trace.front().source, std::string("weight search"));
    points += calls;
    if (calls < 2) continue;
    int before_stop = 0;
    p.on_incumbent = [&](const std::vector<double>& point, double, double) {
      x = point;
      return ++before_stop >= 1;
    };
    const SolveResult s = solve(m, p);
    CHECK(s.status == Status::Interrupted && before_stop == 1 && s.has_solution && s.x == x);
    CHECK(holds(m, s, best, p));
    ++stops;
  }
  std::printf("  %d points reported, %d solves stopped\n", points, stops);
  CHECK(points > 60 && stops > 5);
}

// What the search does not handle goes to the ordinary solve before the model is looked at.
TEST(argmin_weights_leaves_to_the_ordinary_solve) {
  Rng rng(17);
  const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
  Data d;
  double best = -1.0;
  while (best <= 0.0) best = best_of(vertices(d = coarse(rng, 0)));
  const Model m = build(draft(d), &rng);
  const std::vector<double> start = argmin_weights_point(read(m), argmin_weights_search(read(m), {}).w, m.num_cols());
  const ArgminCounts c0 = argmin_weights_counts();
  SolverParams p = quiet();
  CHECK(holds(m, solve(m, p, start), best, p));
  p.duals = 2;
  CHECK(holds(m, solve(m, p), best, p));
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(m, solve(m, p), best, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", "1e9");
    p = quiet();
    CHECK(holds(m, solve(m, p), best, p));
  }
  {
    const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
    CHECK(solve(m, quiet()).status == Status::Unknown);
  }
  CHECK_EQ(since(c0).looked, 0);
  // The stages of several objectives are solves of a solve.
  Model two = m;
  Objective o;
  o.cols = {0};
  o.coefs = {0.0};
  o.priority = -1;
  two.objectives.push_back(o);
  solve(two, quiet());
  CHECK_EQ(since(c0).tried, 0);
}

// Solves side by side give what they give alone.
TEST(argmin_weights_solves_side_by_side) {
  Rng rng(18);
  const milp_test::ScopedEnv env("MILP_ARGMIN_WEIGHTS", "2");
  std::vector<Model> m;
  while (m.size() < 3) {
    const Data d = drawn_data(rng, {3, 5, 4, 12, 3}, Kind::Ties, 1);
    if (best_of(vertices(d)) > 0.0) m.push_back(build(draft(d), &rng));
  }
  const SolverParams p = quiet();
  std::vector<SolveResult> alone, both(6);
  for (const Model& k : m) alone.push_back(solve(k, p));
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(m[i % 3], p); });
  for (std::thread& k : t) k.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    CHECK(a.status == Status::Optimal && a.status == both[i].status && a.x == both[i].x && a.bound == both[i].bound);
    CHECK_EQ(a.stats.work, both[i].stats.work);
  }
}
