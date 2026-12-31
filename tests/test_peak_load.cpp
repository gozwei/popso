// MILP_PEAK_LOAD (T-0738; solver/peak_load.hpp; 4 by default): the bound on the peak of a load and the placement, against
// every choice of placements on tiny models. The bound's two sides are computed here a second time, the knapsack by every
// set of jobs. Then the proof broken on purpose as the control of those tests, what is read from a model, the limits, and
// whole solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/peak_load.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Weights = std::vector<long long>;

struct ModeScope {
  explicit ModeScope(int mode, int broken = 0) { set_peak_load_mode(mode), set_peak_load_break(broken); }
  ~ModeScope() {
    set_peak_load_mode(-1), set_peak_load_break(-1);
    pack_repair_hooks() = {};
  }
};

// The same on every platform.
int draw(std::mt19937& rng, int lo, int hi) {
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

template <class T>
void mix(std::vector<T>& v, std::mt19937& rng) {
  for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng() % k]);
}

// Jobs, resource rows and placements as this test sees them.
struct Peak {
  struct Place {
    int job;
    std::vector<int> rows;  // increasing
  };
  std::vector<long long> w;
  int rows = 2;
  std::vector<Place> places;
  std::vector<int> row_at;    // the model's rows: k < jobs the row of job k, else the resource row k - jobs
  int height_at = 0;          // the height's place among the columns
  bool int_height = false;
  int fixed = 0;              // columns fixed to 0 before the others, with costs and entries of any kind

  int jobs() const { return static_cast<int>(w.size()); }
  void add(int job, int first, int length) {
    Place p{job, {}};
    for (int t = first; t < first + length; ++t) p.rows.push_back(t);
    places.push_back(std::move(p));
  }
  Model model() const {
    ModelBuilder m;
    std::vector<Index> row(w.size() + static_cast<size_t>(rows));
    std::vector<int> at = row_at;
    if (at.empty()) at.resize(row.size()), std::iota(at.begin(), at.end(), 0);
    for (const int k : at) {
      const bool job = k < jobs();
      row[k] = m.add_row((job ? "job" : "row") + std::to_string(job ? k : k - jobs()), job ? 1 : -kInf, job ? 1 : 0);
    }
    for (int f = 0; f < fixed; ++f) {
      const Index j = m.add_col("f" + std::to_string(f), f % 2 ? 0 : 1 + f, 0, 0, f % 3 ? VarType::Integer : VarType::Continuous);
      if (f % 4 != 0) m.add_coef(row[static_cast<size_t>(f) % row.size()], j, 0.5 + f);
    }
    auto height = [&] {
      const Index h = m.add_col("h", 1, 0, kInf, int_height ? VarType::Integer : VarType::Continuous);
      for (int t = 0; t < rows; ++t) m.add_coef(row[w.size() + t], h, -1);
    };
    for (size_t c = 0; c < places.size(); ++c) {
      if (static_cast<int>(c) == height_at) height();
      const Index j = m.add_col("x" + std::to_string(c), 0, 0, 1, c % 2 ? VarType::Binary : VarType::Integer);
      m.add_coef(row[places[c].job], j, 1);
      for (const int t : places[c].rows) m.add_coef(row[w.size() + t], j, static_cast<double>(w[places[c].job]));
    }
    if (height_at >= static_cast<int>(places.size())) height();
    return m.build();
  }
  // The least peak over every choice of one placement per job.
  long long optimum() const {
    std::vector<long long> load(static_cast<size_t>(rows), 0);
    long long best = std::accumulate(w.begin(), w.end(), 0LL);
    std::function<void(int)> rec = [&](int i) {
      const long long peak = *std::max_element(load.begin(), load.end());
      if (peak >= best) return;
      if (i == jobs()) {
        best = peak;
        return;
      }
      for (const Place& p : places) {
        if (p.job != i) continue;
        for (const int t : p.rows) load[t] += w[i];
        rec(i + 1);
        for (const int t : p.rows) load[t] -= w[i];
      }
    };
    rec(0);
    return best;
  }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

PeakLoadInstance read(const Peak& q) {
  const MipProblem p = problem(q.model());
  PeakLoadInstance in;
  long long work = 0;
  const char* why = peak_load_read(p, {}, &in, &work);
  REQUIRE(why == nullptr);
  return in;
}

// A resource row of the instance as a row of q: the model's rows may be in another order.
std::vector<int> row_names(const Peak& q) {
  std::vector<int> names;
  for (const int k : q.row_at) {
    if (k >= q.jobs()) names.push_back(k - q.jobs());
  }
  if (names.empty()) names.resize(static_cast<size_t>(q.rows)), std::iota(names.begin(), names.end(), 0);
  return names;
}

// 2 to 6 jobs on 2 to 8 rows with one to four placements each. Kind 0: intervals of one length per job; 1: any sets of
// rows; 2: intervals with a gap. Some placements twice; rows and columns in a random order in two of three.
Peak random_peak(std::mt19937& rng, int kind) {
  Peak q;
  const int n = draw(rng, 2, 6), most = draw(rng, 2, 16);
  q.rows = draw(rng, 2, 8);
  for (int i = 0; i < n; ++i) {
    q.w.push_back(draw(rng, 1, most));
    const int length = draw(rng, 1, q.rows), count = draw(rng, 1, 4);
    for (int c = 0; c < count; ++c) {
      Peak::Place p{i, {}};
      if (kind == 1) {
        for (int t = 0; t < q.rows; ++t) {
          if (rng() % 2) p.rows.push_back(t);
        }
      } else {
        const int first = draw(rng, 0, q.rows - length);
        for (int t = first; t < first + length; ++t) {
          if (kind == 0 || t == first || t + 1 == first + length || rng() % 3) p.rows.push_back(t);
        }
      }
      if (p.rows.empty()) p.rows.push_back(draw(rng, 0, q.rows - 1));
      q.places.push_back(p);
      if (rng() % 8 == 0) q.places.push_back(p);
    }
  }
  q.height_at = draw(rng, 0, static_cast<int>(q.places.size()));
  q.int_height = rng() % 2;
  q.fixed = rng() % 3 ? 0 : draw(rng, 1, 5);
  if (rng() % 3) {
    if (kind != 0) mix(q.places, rng);
    q.row_at.resize(static_cast<size_t>(n + q.rows));
    std::iota(q.row_at.begin(), q.row_at.end(), 0);
    mix(q.row_at, rng);
    if (kind == 0) {  // the resource rows stay in order among themselves
      int t = n;
      for (int& k : q.row_at) {
        if (k >= n) k = t++;
      }
    }
  }
  return q;
}

Weights random_weights(std::mt19937& rng, int rows) {
  Weights mu;
  const int kind = draw(rng, 0, 3);  // all 1; some 0; small; large
  for (int t = 0; t < rows; ++t) {
    mu.push_back(kind == 0 ? 1 : kind == 1 ? draw(rng, 0, 1) : kind == 2 ? draw(rng, 0, 9) : draw(rng, 0, 1 << 20));
  }
  if (std::accumulate(mu.begin(), mu.end(), 0LL) == 0) mu[rng() % mu.size()] = 1;
  return mu;
}

// K(capacity) by every set of jobs.
long long most_profit(const std::vector<long long>& w, long long capacity, int divisor) {
  long long best = 0;
  for (uint32_t s = 0; s < uint32_t{1} << w.size(); ++s) {
    long long load = 0, profit = 0;
    for (size_t i = 0; i < w.size(); ++i) {
      if (s >> i & 1) load += w[i], profit += w[i] / divisor;
    }
    if (load <= capacity) best = std::max(best, profit);
  }
  return best;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

PeakLoadCounts minus(const PeakLoadCounts& a, const PeakLoadCounts& b) {
  PeakLoadCounts d;
  d.scans = a.scans - b.scans, d.recognised = a.recognised - b.recognised, d.bounds = a.bounds - b.bounds;
  d.points = a.points - b.points, d.misses = a.misses - b.misses, d.capped = a.capped - b.capped;
  d.invalid = a.invalid - b.invalid, d.used = a.used - b.used, d.lost = a.lost - b.lost;
  d.refused = a.refused - b.refused, d.accepted = a.accepted - b.accepted;
  return d;
}

// The instance of the spec's certificate: 20 jobs on 91 rows, the weights 4 on one row, 2 on six and 1 on the others, and
// one placement per job of the given weight. Only the demands and the q are the pilot's.
struct Known {
  Peak q;
  Weights mu;
};
Known known_certificate() {
  Known k;
  k.q.w = {23, 30, 15, 12, 23, 2, 19, 14, 4, 14, 4, 12, 3, 23, 27, 2, 17, 15, 31, 8};
  const std::vector<long long> least = {33, 32, 30, 29, 27, 21, 19, 19, 19, 17, 16, 13, 13, 12, 7, 7, 5, 5, 4, 2};
  k.q.rows = 91;
  k.mu.assign(91, 1);
  k.mu[0] = 4;
  for (const int t : {2, 3, 9, 85, 89, 90}) k.mu[t] = 2;
  for (int i = 0; i < k.q.jobs(); ++i) {
    Peak::Place p{i, {}};  // rows of weight 1 (10 .. 84), from a place of their own
    for (long long t = 0; t < least[i]; ++t) p.rows.push_back(10 + (i * 11 + static_cast<int>(t)) % 75);
    std::sort(p.rows.begin(), p.rows.end());
    k.q.places.push_back(p);
  }
  return k;
}

// Jobs as intervals on a line of rows, every start allowed.
Peak free_intervals(std::mt19937& rng, int jobs, int rows, int most) {
  Peak q;
  q.rows = rows;
  for (int i = 0; i < jobs; ++i) {
    q.w.push_back(draw(rng, 1, most));
    const int length = draw(rng, 1, std::max(1, rows / 2));
    for (int first = 0; first + length <= rows; ++first) q.add(i, first, length);
  }
  return q;
}

}  // namespace

// The bound of random weights, of the LP's and of both together never exceeds the least peak, and its sides are the ones
// computed here. How often it beats the largest demand and the plain average is the sign that the test tests something.
TEST(peak_load_bounds_hold_tiny_models) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 738u);
  const int iters = it_env ? std::atoi(it_env) : milp_test::sanitized_count(3000, 10);
  int better = 0, tight = 0, rounded = 0;
  for (int t = 0; t < iters; ++t) {
    const Peak q = random_peak(rng, t % 3);
    const PeakLoadInstance in = read(q);
    const std::vector<int> name = row_names(q);
    CHECK_EQ(in.jobs(), q.jobs());
    CHECK_EQ(in.rows, q.rows);
    CHECK(in.demand.size() == q.w.size());
    CHECK_EQ(in.column.size(), q.places.size());
    const long long opt = q.optimum(), total = in.total_demand();
    std::vector<Weights> mu = {Weights(static_cast<size_t>(q.rows), 1)};
    for (int v = 0; v < 3; ++v) mu.push_back(random_weights(rng, q.rows));
    const PeakLoadProof r = peak_load_prove(in, mu, total);
    CHECK(r.reason == nullptr && !r.capped);
    CHECK(r.bound <= opt);
    CHECK(r.bound >= in.largest_demand());
    CHECK_EQ(r.capacity, r.bound - 1);
    if (r.divisor > 0) {
      const PeakLoadSides s = peak_load_sides(in, mu[r.prices], r.capacity, r.divisor);
      CHECK(s.violated());
      CHECK_EQ(s.need, r.sides.need), CHECK_EQ(s.weight, r.sides.weight), CHECK_EQ(s.most, r.sides.most);
    }
    // The plain average: demands times their least numbers of rows over the rows.
    long long area = 0;
    for (int i = 0; i < q.jobs(); ++i) {
      size_t least = static_cast<size_t>(q.rows);
      for (const Peak::Place& p : q.places) {
        if (p.job == i) least = std::min(least, p.rows.size());
      }
      area += q.w[i] * static_cast<long long>(least);
    }
    const long long simple = std::max(in.largest_demand(), (area + q.rows - 1) / q.rows);
    CHECK(r.bound >= simple);  // divisor 1 and equal weights
    better += r.bound > simple, tight += r.bound == opt && r.divisor > 0, rounded += r.divisor > 1;
    // One pair of weights and divisor, all of it computed here.
    const Weights& m = mu[1 + t % 3];
    const int d = draw(rng, 1, 16);
    const long long c = draw(rng, 0, static_cast<int>(total) + 2);
    long long need = 0;
    for (int i = 0; i < q.jobs(); ++i) {
      long long least = -1;
      for (const Peak::Place& p : q.places) {
        if (p.job != i) continue;
        long long s = 0;
        for (size_t k = 0; k < name.size(); ++k) {
          if (std::find(p.rows.begin(), p.rows.end(), name[k]) != p.rows.end()) s += m[k];
        }
        if (least < 0 || s < least) least = s;
      }
      need += q.w[i] / d * least;
    }
    const PeakLoadSides s = peak_load_sides(in, m, c, d);
    CHECK(s.reason == nullptr);
    CHECK_EQ(s.need, need);
    CHECK_EQ(s.weight, std::accumulate(m.begin(), m.end(), 0LL));
    CHECK_EQ(s.most, most_profit(q.w, c, d));
    if (c >= opt) CHECK(!s.violated());  // a peak that some point has
    // The whole of it, with the LP's weights and a point.
    if (t % 4 == 0) {
      const MipProblem p = problem(q.model());
      const PeakLoadReport all = peak_load(p, 2, true, static_cast<unsigned>(t), -1);
      CHECK(all.recognised && all.lp_ok && !all.contradiction && !all.invalid);
      CHECK(all.lp_value <= static_cast<double>(opt) + 1e-6);
      CHECK(all.bound <= opt);
      if (!all.x.empty()) {
        CHECK(all.objective >= static_cast<double>(opt));
        CHECK_EQ(q.model().violation(all.x).max(), 0.0);
        CHECK_EQ(q.model().objective_value(all.x), all.objective);
      }
    }
  }
  if (it_env) std::printf("  %d models: %d bounds above the simple ones, %d tight, %d by a divisor above 1\n", iters, better, tight, rounded);
  CHECK(better > iters / 20);
  CHECK(tight > iters / 10);
  CHECK(rounded > iters / 100);
}

// Every step of the proof broken on purpose gives a bound above the least peak on some model: the test above sees it.
TEST(peak_load_broken_proofs_are_seen) {
  for (int broken = 1; broken <= 4; ++broken) {
    std::mt19937 rng(7380);
    int wrong = 0;
    for (int t = 0; t < milp_test::sanitized_count(600, 3); ++t) {
      const Peak q = random_peak(rng, t % 3);
      const PeakLoadInstance in = read(q);
      const std::vector<Weights> mu = {Weights(static_cast<size_t>(q.rows), 1), random_weights(rng, q.rows)};
      const long long opt = q.optimum();
      CHECK(peak_load_prove(in, mu, in.total_demand()).bound <= opt);
      wrong += peak_load_prove(in, mu, in.total_demand(), {}, broken).bound > opt;
    }
    CHECK(wrong > 5);
  }
}

// 403 against 100 x 4 at a peak of 52 with divisor 10, nothing at 53, and the plain weighting fails at 52.
TEST(peak_load_known_certificate) {
  const Known k = known_certificate();
  const PeakLoadInstance in = read(k.q);
  PeakLoadSides s = peak_load_sides(in, k.mu, 52, 10);
  CHECK_EQ(s.need, 403LL);
  CHECK_EQ(s.weight, 100LL);
  CHECK_EQ(s.most, 4LL);
  CHECK(s.violated());
  s = peak_load_sides(in, k.mu, 53, 10);
  CHECK_EQ(s.need, 403LL);
  CHECK_EQ(s.weight * s.most, 500LL);
  CHECK(!s.violated());
  CHECK(!peak_load_sides(in, k.mu, 52, 1).violated());
  for (int d = 1; d <= 32; ++d) CHECK(!peak_load_sides(in, k.mu, 53, d).violated());
  const PeakLoadProof r = peak_load_prove(in, {k.mu}, 104);
  CHECK_EQ(r.bound, 53LL);
  CHECK_EQ(r.capacity, 52LL);
  CHECK_EQ(r.divisor, 10);
  CHECK_EQ(r.sides.need, 403LL);
  // Equality is no violation: one unit of weight less on the jobs' side.
  CHECK_EQ(peak_load_prove(in, {k.mu}, 51).bound, 52LL);  // no capacity above the given one is refuted
}

// Both sides equal: two jobs of demand 3 on every row, peak 6. At 5 the sides are 12 and 2 x 3 = 6; at 6 both are 12.
TEST(peak_load_equality_is_no_violation) {
  Peak q;
  q.rows = 2;
  q.w = {3, 3};
  q.add(0, 0, 2), q.add(1, 0, 2);
  const PeakLoadInstance in = read(q);
  CHECK(peak_load_sides(in, {1, 1}, 5, 1).violated());
  const PeakLoadSides s = peak_load_sides(in, {1, 1}, 6, 1);
  CHECK_EQ(s.need, 12LL);
  CHECK_EQ(s.weight * s.most, 12LL);
  CHECK(!s.violated());
  CHECK_EQ(peak_load_prove(in, {{1, 1}}, 100).bound, 6LL);
  CHECK_EQ(peak_load_prove(in, {{1, 1}}, 100, {}, 1).bound, 7LL);  // the control
  CHECK_EQ(q.optimum(), 6LL);
}

// The ends of the integer ranges, and weights that are refused: no bound from them beyond the largest demand.
TEST(peak_load_integers_and_unsafe_weights) {
  Peak q;
  q.rows = PeakLoadLimits::kMaxRows;
  const long long top = PeakLoadLimits::kMaxDemand, heavy = PeakLoadLimits::kMaxWeight;
  for (int i = 0; i < PeakLoadLimits::kMaxJobs; ++i) q.w.push_back(top), q.add(i, 0, q.rows);
  const PeakLoadInstance in = read(q);
  const Weights most(static_cast<size_t>(q.rows), heavy);
  PeakLoadLimits lim;
  const PeakLoadSides s = peak_load_sides(in, most, top, 1, lim);
  CHECK(s.reason == nullptr);
  CHECK_EQ(s.need, 1LL << 50);    // 64 jobs x 2^16 x 256 rows x 2^20
  CHECK_EQ(s.weight, 1LL << 28);
  CHECK_EQ(s.most, 1LL << 16);
  CHECK(s.violated());
  // The knapsack's table ends at 2^16: no more than the largest demand, and the reason says so.
  PeakLoadProof r = peak_load_prove(in, {most}, in.total_demand(), lim);
  CHECK_EQ(r.bound, top);
  CHECK(r.reason != nullptr);
  r = peak_load_prove(in, {most}, top, lim);
  CHECK_EQ(r.bound, top + 1);
  lim.max_capacity = in.total_demand(), lim.max_steps = 300000000;  // room for divisor 1
  if (!milp_test::kSanitized) CHECK_EQ(peak_load_prove(in, {most}, in.total_demand(), lim).bound, in.total_demand());
  // One job more than fits is another model; here the weights.
  lim = {};
  Weights bad = most;
  bad[7] = heavy + 1;
  CHECK(peak_load_sides(in, bad, 10, 1).reason != nullptr);
  CHECK(!peak_load_sides(in, bad, 10, 1).violated());
  bad[7] = -1;
  CHECK(peak_load_sides(in, bad, 10, 1).reason != nullptr);
  const Weights none(static_cast<size_t>(q.rows), 0), few(3, 1);
  CHECK(peak_load_sides(in, none, 10, 1).reason != nullptr);
  CHECK(peak_load_sides(in, few, 10, 1).reason != nullptr);
  CHECK(peak_load_sides(in, most, -1, 1).reason != nullptr);
  CHECK(peak_load_sides(in, most, lim.max_capacity + 1, 1).reason != nullptr);
  CHECK(peak_load_sides(in, most, 10, 0).reason != nullptr);
  r = peak_load_prove(in, {bad, none, few}, top, lim);
  CHECK_EQ(r.bound, top);
  CHECK_EQ(r.divisor, 0);
  CHECK(r.reason != nullptr);
  CHECK_EQ(peak_load_prove(in, {bad, most}, top, lim).prices, 1);
}

// What the recogniser refuses, each by one change of a model it takes; nothing is allocated for it.
TEST(peak_load_recognition_is_strict) {
  Peak base;
  base.rows = 4;
  base.w = {5, 3, 2};
  for (int i = 0; i < 3; ++i)
    for (int f = 0; f <= 2; ++f) base.add(i, f, 2);
  base.fixed = 2;
  // Columns: 2 fixed, h, then the placements (job i at f: 3 + 3 i + f). Rows: 3 jobs, 4 resource rows.
  const Model good = base.model();
  REQUIRE(peak_load(problem(good), 2, true, 0, -1).recognised);
  auto refused = [&](const std::function<void(Model&)>& change) {
    Model m = good;
    change(m);
    const PeakLoadReport r = peak_load(problem(m), 2, true, 0, -1);
    return !r.recognised && r.reason != nullptr && r.x.empty() && r.bound == 0 && r.scratch_bytes == 0 && r.lp_work == 0;
  };
  auto coef = [](Model& m, Index row, Index col) -> double& {
    for (Index k = m.A.begin(col); k < m.A.end(col); ++k)
      if (m.A.index[k] == row) return m.A.value[k];
    REQUIRE(false);
    return m.A.value[0];
  };
  CHECK(!refused([](Model&) {}));
  // The exactly-one rows.
  CHECK(refused([](Model& m) { m.row_ub[0] = 2; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = -kInf; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = 0; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = m.row_ub[0] = 2; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = m.row_ub[0] = 1 + 1e-12; }));
  CHECK(refused([&](Model& m) { coef(m, 0, 3) = 2; }));
  CHECK(refused([&](Model& m) { coef(m, 0, 3) = 1 + 1e-12; }));
  CHECK(refused([&](Model& m) { coef(m, 0, 3) = -1; }));
  // The resource rows.
  CHECK(refused([](Model& m) { m.row_ub[3] = 1; }));
  CHECK(refused([](Model& m) { m.row_ub[3] = -1e-12; }));
  CHECK(refused([](Model& m) { m.row_lb[3] = -100; }));
  CHECK(refused([](Model& m) { m.row_lb[3] = 0; }));
  CHECK(refused([](Model& m) { m.row_ub[3] = kInf; }));
  // The demands.
  CHECK(refused([&](Model& m) { coef(m, 3, 3) = 4; }));
  CHECK(refused([&](Model& m) { coef(m, 3, 3) = 5.5, coef(m, 4, 3) = 5.5; }));
  CHECK(refused([&](Model& m) { coef(m, 3, 3) = coef(m, 4, 3) = -5; }));
  CHECK(refused([&](Model& m) { coef(m, 3, 3) = coef(m, 4, 3) = 6; }));  // another than the job's other placements
  CHECK(refused([&](Model& m) { coef(m, 3, 3) = coef(m, 4, 3) = 1e9; }));
  // The height.
  CHECK(refused([&](Model& m) { coef(m, 3, 2) = -2; }));
  CHECK(refused([&](Model& m) { coef(m, 3, 2) = 1; }));
  CHECK(refused([&](Model& m) { coef(m, 3, 2) = -1 + 1e-12; }));
  CHECK(refused([](Model& m) { m.obj[2] = 2; }));
  CHECK(refused([](Model& m) { m.obj[2] = -1; }));
  CHECK(refused([](Model& m) { m.obj[2] = 0; }));
  CHECK(refused([](Model& m) { m.col_ub[2] = 100; }));
  CHECK(refused([](Model& m) { m.sense = ObjSense::Maximize; }));
  CHECK(refused([](Model& m) { m.obj_offset = 1; }));
  // The columns fixed to 0 (the first has a cost).
  CHECK(refused([](Model& m) { m.col_ub[0] = 1; }));
  CHECK(refused([](Model& m) { m.col_ub[0] = 1e-12; }));
  CHECK(refused([](Model& m) { m.col_lb[0] = m.col_ub[0] = 1; }));
  CHECK(!refused([](Model& m) { m.col_ub[1] = 1e-12; }));  // integer: MipProblem::from_model makes it 0
  CHECK(refused([](Model& m) { m.col_ub[1] = 1; }));
  CHECK(refused([](Model& m) { m.col_lb[1] = -1; }));
  // The placements.
  CHECK(refused([](Model& m) { m.obj[3] = 1e-9; }));
  CHECK(refused([](Model& m) { m.col_type[3] = VarType::Continuous; }));
  CHECK(refused([](Model& m) { m.col_ub[3] = 2; }));
  CHECK(!refused([](Model& m) { m.col_ub[3] = 0.5; }));  // integer: closed, as below
  CHECK(refused([](Model& m) { m.col_lb[3] = 1; }));
  CHECK(refused([](Model& m) { m.col_lb[3] = -1; }));
  CHECK(!refused([](Model& m) { m.col_ub[3] = 0; }));  // closed: one placement less
  CHECK(refused([](Model& m) { m.col_ub[3] = m.col_ub[4] = m.col_ub[5] = 0; }));  // a job without any
  // The height may have a bound of its own below.
  CHECK(!refused([](Model& m) { m.col_lb[2] = 3.5; }));
  CHECK(!refused([](Model& m) { m.col_lb[2] = -kInf; }));
  // Columns of other forms.
  auto with = [&](const std::function<void(ModelBuilder&)>& add) {
    ModelBuilder b;
    for (int i = 0; i < 2; ++i) b.add_row("j" + std::to_string(i), 1, 1);
    for (int t = 0; t < 3; ++t) b.add_row("r" + std::to_string(t), -kInf, 0);
    const Index h = b.add_col("h", 1, 0, kInf);
    for (int t = 0; t < 3; ++t) b.add_coef(2 + t, h, -1);
    for (int i = 0; i < 2; ++i) {
      const Index x = b.add_col("x" + std::to_string(i), 0, 0, 1, VarType::Binary);
      b.add_coef(i, x, 1), b.add_coef(2 + i, x, 3);
    }
    add(b);
    return peak_load(problem(b.build()), 1, false, 0, -1).recognised;
  };
  CHECK(with([](ModelBuilder&) {}));
  CHECK(!with([](ModelBuilder& b) {  // two jobs at once
    const Index x = b.add_col("y", 0, 0, 1, VarType::Binary);
    b.add_coef(0, x, 1), b.add_coef(1, x, 1), b.add_coef(2, x, 3);
  }));
  CHECK(!with([](ModelBuilder& b) {  // no job
    const Index x = b.add_col("y", 0, 0, 1, VarType::Binary);
    b.add_coef(2, x, 3);
  }));
  CHECK(!with([](ModelBuilder& b) {  // no row
    const Index x = b.add_col("y", 0, 0, 1, VarType::Binary);
    b.add_coef(0, x, 1);
  }));
  CHECK(!with([](ModelBuilder& b) {  // a second height
    const Index x = b.add_col("g", 1, 0, kInf);
    for (int t = 0; t < 3; ++t) b.add_coef(2 + t, x, -1);
  }));
  CHECK(!with([](ModelBuilder& b) {  // a height in two of the three rows
    const Index r = b.add_row("more", -kInf, 0);
    b.add_coef(r, 1, 3);
  }));
  CHECK(!with([](ModelBuilder& b) {  // another kind of row
    const Index r = b.add_row("more", 0, kInf);
    b.add_coef(r, 1, 1);
  }));
  // Sizes: nothing is looked at.
  PeakLoadLimits lim;
  const MipProblem p = problem(good);
  lim.max_cols = p.num_cols() - 1;
  CHECK(!peak_load(p, 2, true, 0, -1, lim).recognised);
  CHECK_EQ(peak_load(p, 2, true, 0, -1, lim).scan_work, 0LL);
  lim = {}, lim.max_nnz = p.A.nnz() - 1;
  CHECK(!peak_load(p, 2, true, 0, -1, lim).recognised);
  auto sized = [](int jobs, int rows) {
    Peak q;
    q.rows = rows;
    for (int i = 0; i < jobs; ++i) q.w.push_back(1), q.add(i, i % rows, 1);
    return peak_load(problem(q.model()), 1, false, 0, -1).recognised;
  };
  CHECK(sized(2, 2));
  CHECK(!sized(1, 2));
  CHECK(!sized(2, 1));
  CHECK(sized(64, 256));
  CHECK(!sized(65, 256));
  CHECK(!sized(64, 257));
  CHECK(!sized(10, 400));
}

// The points: each holds the model, and is under the height it was made for.
TEST(peak_load_placements_hold) {
  std::mt19937 rng(73801);
  int optimal = 0, missed = 0, gaps = 0, nested = 0;
  const int iters = milp_test::sanitized_count(1500, 10);
  for (int t = 0; t < iters; ++t) {
    const Peak q = random_peak(rng, t % 3);
    const PeakLoadInstance in = read(q);
    const long long opt = q.optimum();
    PeakLoadLimits lim;
    lim.max_attempts = 200;
    const PeakLoadPlacement r = peak_load_place(in, opt, static_cast<unsigned>(t), lim);
    // The same again: the generator is its own, and starts from the seed.
    const PeakLoadPlacement again = peak_load_place(in, opt, static_cast<unsigned>(t), lim);
    CHECK(r.choice == again.choice && r.attempts == again.attempts && r.visits == again.visits);
    if (r.choice.empty()) {
      REQUIRE(r.reason != nullptr);
      CHECK_EQ(r.attempts, 0LL);  // of the form: the heights go on to one that every order fits under
      ++(std::string(r.reason).find("gap") != std::string::npos ? gaps : nested);
      CHECK(t % 3 != 0 || std::string(r.reason).find("gap") == std::string::npos);
      continue;
    }
    CHECK(r.reason == nullptr);
    REQUIRE(r.choice.size() == q.w.size());
    std::vector<long long> load(static_cast<size_t>(in.rows), 0);
    for (Index i = 0; i < in.jobs(); ++i) {
      CHECK(r.choice[i] >= in.job_start[i] && r.choice[i] < in.job_start[i + 1]);
      for (Index k = in.support_start[r.choice[i]]; k < in.support_start[r.choice[i] + 1]; ++k) load[in.support[k]] += in.demand[i];
    }
    CHECK_EQ(*std::max_element(load.begin(), load.end()), r.peak);
    CHECK(r.peak >= opt);
    CHECK(r.peak <= r.height);
    ++(r.peak == opt ? optimal : missed);
  }
  CHECK(optimal > iters / 4);
  CHECK(gaps > 0);
}

// A placement that a saturated row refuses takes the ones over that row with it: the walk finds exactly the first place
// that fits. A job next to loads that leave one place, from both sides (the random bit).
TEST(peak_load_walk_finds_the_only_place) {
  for (int hole = 0; hole <= 17; ++hole) {
    Peak q;
    q.rows = 20;
    // Two walls of demand 5 leave the rows hole .. hole + 2 free; a job of demand 4 and length 3 has every start.
    if (hole > 0) q.w.push_back(5), q.add(q.jobs() - 1, 0, hole);
    if (hole < 17) q.w.push_back(5), q.add(q.jobs() - 1, hole + 3, 17 - hole);
    q.w.push_back(1);
    for (int f = 0; f <= 17; ++f) q.add(q.jobs() - 1, f, 3);
    const PeakLoadInstance in = read(q);
    for (unsigned seed = 0; seed < 8; ++seed) {
      const PeakLoadPlacement r = peak_load_place(in, 5, seed);
      REQUIRE(!r.choice.empty());
      CHECK_EQ(r.peak, 5LL);
      CHECK_EQ(r.heights, 1);
      CHECK_EQ(r.choice.back(), in.job_start[in.jobs() - 1] + hole);
    }
  }
}

// Jobs whose placements lie one inside another, or with a gap, get no point and the same bound.
TEST(peak_load_unordered_placements_are_left) {
  Peak q;
  q.rows = 5;
  q.w = {4, 3};
  q.add(0, 0, 4), q.add(0, 1, 2), q.add(1, 0, 2), q.add(1, 3, 2);
  PeakLoadReport r = peak_load(problem(q.model()), 2, true, 0, -1);
  CHECK(r.recognised && r.x.empty());
  CHECK_EQ(r.placed.attempts, 0LL);
  CHECK_EQ(r.bound, 4LL);
  q.places[1].rows = {0, 2};
  r = peak_load(problem(q.model()), 2, true, 0, -1);
  CHECK(r.recognised && r.x.empty());
  CHECK(r.bound >= 4 && r.bound <= q.optimum());
}

// A valid bound that no point has: three jobs of demand 2 and two rows, each on one row, have the average 3 and the peak
// 4. The attempts end, the height goes up, and the bound stays.
TEST(peak_load_miss_proves_nothing) {
  Peak q;
  q.rows = 3;
  q.w = {3, 3, 3, 3};
  // A cycle of pairs of rows, and one job that has to be on row 1.
  q.places = {{0, {0, 1}}, {1, {1, 2}}, {2, {0, 1}}, {2, {1, 2}}, {3, {0}}, {3, {2}}};
  REQUIRE(q.optimum() == 9);
  const PeakLoadInstance in = read(q);
  PeakLoadLimits lim;
  lim.max_attempts = 50;
  const PeakLoadPlacement p = peak_load_place(in, 7, 1, lim);
  CHECK_EQ(p.peak, 9LL);
  CHECK(p.capped);
  CHECK_EQ(p.heights, 3);  // 7, 8, 10
  CHECK_EQ(p.attempts, 101LL);
  const PeakLoadReport r = peak_load(problem(q.model()), 2, true, 1, -1, lim);
  CHECK(r.bound <= 9);
  CHECK_EQ(r.bound, peak_load(problem(q.model()), 1, true, 1, -1, lim).bound);
  // No height left: no point, and the reason.
  lim.max_heights = 2;
  const PeakLoadPlacement none = peak_load_place(in, 7, 1, lim);
  CHECK(none.choice.empty() && none.capped && none.reason != nullptr);
  CHECK_EQ(none.attempts, 100LL);
  lim = {}, lim.max_visits = 1000;
  const PeakLoadPlacement cut = peak_load_place(in, 7, 1, lim);
  CHECK(cut.choice.empty() && cut.capped && cut.visits < 1200);
  lim = {}, lim.max_height_visits = 500;
  CHECK_EQ(peak_load_place(in, 7, 1, lim).peak, 9LL);
}

// The knapsack's limits, and the solve's at every poll: what is proven by then stays true.
TEST(peak_load_limits) {
  std::mt19937 rng(7383);
  const Peak q = free_intervals(rng, 24, 40, 60);
  const MipProblem p = problem(q.model());
  PeakLoadLimits few;
  few.max_attempts = 40;  // the height goes up soon: short runs
  const PeakLoadReport all = peak_load(p, 2, true, 3, -1, few);
  REQUIRE(all.recognised && !all.x.empty() && all.bound > 0);
  CHECK(static_cast<double>(all.bound) <= all.objective);
  PeakLoadLimits lim;
  lim.max_steps = 20000;
  PeakLoadReport r = peak_load(p, 1, true, 3, -1, lim);
  CHECK(r.proof.capped);
  CHECK(r.proof.steps <= lim.max_steps);
  CHECK(r.bound > 0 && r.bound <= all.bound);
  CHECK(r.x.empty());
  // No LP: equal weights and the total demand as the table's size.
  lim = few, lim.lp_work = 0;
  r = peak_load(p, 2, true, 3, -1, lim);
  CHECK(!r.lp_ok);
  CHECK(r.bound > 0 && r.bound <= static_cast<long long>(all.objective));
  CHECK_EQ(r.proof.prices <= 0, true);
  CHECK(!r.x.empty());
  int polls = 0;
  lim = few, lim.stop = [&](long long) { return ++polls, false; };
  CHECK_EQ(peak_load(p, 2, true, 3, -1, lim).objective, all.objective);
  REQUIRE(polls > 3);
  for (int at = 1; at <= polls; ++at) {
    int k = 0;
    long long last = 0;
    lim.stop = [&](long long work) {
      CHECK(work >= last);
      last = work;
      return ++k >= at;
    };
    r = peak_load(p, 2, true, 3, -1, lim);
    CHECK(r.bound > 0 && r.bound <= static_cast<long long>(all.objective));
    CHECK(!r.contradiction && !r.invalid);
    CHECK(r.x.empty() ? r.placed.reason != nullptr : r.objective >= static_cast<double>(all.bound));
  }
  // A work stop of the solve ends the LP too.
  const long long w0 = work::now();
  r = peak_load(p, 1, false, 3, w0 + 1000);
  CHECK(!r.lp_ok);
  CHECK(r.bound > 0);
}

// Mode 4: mode 2 where the certificate is above the LP's value rounded up, else, and without an LP value, nothing.
TEST(peak_load_guard_leaves_what_the_lp_says) {
  CHECK_EQ(peak_load_rounded_lp(4.5), 5LL);
  CHECK_EQ(peak_load_rounded_lp(5.0), 5LL);
  CHECK_EQ(peak_load_rounded_lp(5.0 + 1e-7), 5LL);
  CHECK_EQ(peak_load_rounded_lp(5.0 - 1e-7), 5LL);
  CHECK_EQ(peak_load_rounded_lp(5.0 + 1e-5), 6LL);
  CHECK_EQ(peak_load_rounded_lp(1e300), 0LL);
  // Jobs that go on one of two rows each.
  auto two_rows = [](const Weights& w) {
    Peak q;
    q.rows = 2, q.w = w;
    for (int i = 0; i < q.jobs(); ++i) q.add(i, 0, 1), q.add(i, 1, 1);
    return q;
  };
  auto same = [](const PeakLoadReport& a, const PeakLoadReport& b) {
    return !b.held_back && a.bound == b.bound && a.x == b.x && a.objective == b.objective && a.work == b.work &&
           a.placed.attempts == b.placed.attempts;
  };
  auto left_alone = [](const PeakLoadReport& r) {
    return r.recognised && r.held_back && r.bound == 0 && r.x.empty() && !r.tried_point && r.placed.attempts == 0 &&
           r.placed.visits == 0;
  };
  auto counted = [](const Model& m, int mode, SolveResult* r) {
    ModeScope scope(mode);
    const PeakLoadCounts c0 = peak_load_counts();
    *r = solve(m, quiet());
    CHECK(r->status == Status::Optimal);
    return minus(peak_load_counts(), c0);
  };
  SolveResult off, on;
  // Three of demand 3: the LP says 4.5, so 5, and two of them share a row: 6.
  const Model above = two_rows({3, 3, 3}).model();
  const MipProblem pa = problem(above);
  const PeakLoadReport full = peak_load(pa, 2, true, 0, -1);
  CHECK(full.lp_ok);
  CHECK_NEAR(full.lp_value, 4.5, 1e-6);
  CHECK_EQ(full.bound, 6LL);
  CHECK_EQ(full.objective, 6.0);
  CHECK(same(full, peak_load(pa, 4, true, 0, -1)));
  const PeakLoadReport no_point = peak_load(pa, 4, false, 0, -1);  // beside a user's start
  CHECK(no_point.bound == 6 && no_point.x.empty() && !no_point.held_back);
  PeakLoadCounts c = counted(above, 4, &on);
  CHECK(c.bounds == 1 && c.points == 1);
  CHECK_EQ(on.objective, 6.0);
  // Demands 3 and 2: the LP says 2.5, so 3, and so does the certificate. Mode 2 acts, mode 4 does not.
  const Model equal = two_rows({3, 2}).model();
  const MipProblem pe = problem(equal);
  const PeakLoadReport two = peak_load(pe, 2, true, 0, -1);
  CHECK(two.bound == 3 && !two.x.empty() && two.placed.attempts > 0);
  const PeakLoadReport held = peak_load(pe, 4, true, 0, -1);
  CHECK(left_alone(held));
  CHECK_EQ(held.proof.bound, 3LL);
  counted(equal, 0, &off);
  c = counted(equal, 4, &on);
  CHECK(c.scans == 1 && c.recognised == 1 && c.bounds == 0 && c.points == 0 && c.used == 0 && c.misses == 0);
  CHECK_EQ(on.objective, off.objective);
  CHECK_EQ(on.stats.nodes, off.stats.nodes);
  CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
  // The LP relaxation stopped: the certificate would be above, and there is nothing to say so.
  PeakLoadLimits lim;
  lim.lp_work = 0;
  const PeakLoadReport blind = peak_load(pa, 2, true, 0, -1, lim);
  CHECK(!blind.lp_ok && blind.bound == 6);
  const PeakLoadReport stopped = peak_load(pa, 4, true, 0, -1, lim);
  CHECK(!stopped.lp_ok && left_alone(stopped));
  CHECK_EQ(stopped.proof.steps, 0LL);
  // Any models: one or the other, by the bound that mode 2 proves.
  std::mt19937 rng(12950);
  int acted = 0, left = 0;
  for (int t = 0; t < milp_test::sanitized_count(300, 10); ++t) {
    const MipProblem p = problem(random_peak(rng, t % 3).model());
    const PeakLoadReport a = peak_load(p, 2, true, static_cast<unsigned>(t), -1);
    const PeakLoadReport b = peak_load(p, 4, true, static_cast<unsigned>(t), -1);
    REQUIRE(a.lp_ok && b.lp_ok);
    const bool more = a.bound > peak_load_rounded_lp(a.lp_value);
    ++(more ? acted : left);
    CHECK(more ? same(a, b) : left_alone(b));
  }
  CHECK(acted > 0 && left > 0);
}

// The solves with the switch at 0 to 4 agree with the least peak; a start, no presolve, several threads, restarts too.
TEST(peak_load_solves_match_the_oracle) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  const int iters = it_env ? std::atoi(it_env) : milp_test::sanitized_count(150, 5);
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 7384u);
  const PeakLoadCounts all0 = peak_load_counts();
  for (int t = 0; t < iters; ++t) {
    const Peak q = random_peak(rng, t % 3);
    const Model m = q.model();
    const double opt = static_cast<double>(q.optimum());
    for (int mode = 0; mode <= 4; ++mode) {
      ModeScope scope(mode);
      const PeakLoadCounts c0 = peak_load_counts();
      SolverParams sp = quiet();
      sp.presolve = t % 4 != 1;
      sp.seed = static_cast<unsigned>(t);
      const SolveResult r = solve(m, sp);
      const PeakLoadCounts c = minus(peak_load_counts(), c0);
      CHECK_EQ(c.scans, mode > 0 ? 1LL : 0LL);
      CHECK_EQ(c.recognised, mode > 0 ? 1LL : 0LL);
      CHECK(mode != 3 || c.bounds == 0);
      CHECK(mode > 1 || c.points == 0);
      CHECK(mode != 4 || c.bounds > 0 || c.points == 0);  // held back: neither
      CHECK_EQ(c.invalid, 0LL);
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, opt, 1e-6);
      CHECK_NEAR(r.bound, opt, 1e-6);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (mode == 0 || t % 5 != 0) continue;
      // With the point as a start: its bound alone.
      const PeakLoadCounts s0 = peak_load_counts();
      const SolveResult s = solve(m, sp, r.x);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, opt, 1e-6);
      CHECK_EQ(minus(peak_load_counts(), s0).points, 0LL);
      CHECK_EQ(minus(peak_load_counts(), s0).scans, 1LL);
    }
  }
  const PeakLoadCounts all = minus(peak_load_counts(), all0);
  if (it_env) {
    std::printf("  %d models; %lld scans, %lld recognised, %lld bounds, %lld points offered: %lld lost, %lld not taken, "
                "%lld taken; %lld misses\n", iters, all.scans, all.recognised, all.bounds, all.points, all.lost,
                all.refused, all.accepted, all.misses);
  }
  CHECK(all.bounds > iters / 4);
  CHECK(all.accepted > 10);
}

// A whole solve with a broken proof ends with a wrong answer: the test above would see it.
TEST(peak_load_broken_proofs_give_wrong_answers) {
  std::mt19937 rng(7385);
  int wrong[5] = {};
  for (int t = 0; t < milp_test::sanitized_count(150, 3); ++t) {
    const Peak q = random_peak(rng, t % 3);
    const double opt = static_cast<double>(q.optimum());
    for (int broken = 0; broken <= 4; ++broken) {
      ModeScope scope(1, broken);
      const SolveResult r = solve(q.model(), quiet());
      wrong[broken] += r.status != Status::Optimal || std::abs(r.objective - opt) > 1e-6;
    }
  }
  CHECK_EQ(wrong[0], 0);
  for (int broken = 1; broken <= 4; ++broken) CHECK(wrong[broken] > 0);
  // With the point: the two contradict each other, and neither is used.
  Peak q;
  q.rows = 2;
  q.w = {3, 3};
  q.add(0, 0, 2), q.add(1, 0, 2);
  const MipProblem p = problem(q.model());
  ModeScope scope(2, 1);
  const PeakLoadReport r = peak_load(p, 2, true, 0, -1);
  CHECK_EQ(r.proof.bound, 7LL);
  CHECK(r.contradiction && r.bound == 0 && r.x.empty());
  SolverParams sp = quiet();
  const SolveResult s = solve(q.model(), sp);
  CHECK(s.status == Status::Optimal);
  CHECK_EQ(s.objective, 6.0);
}

// With nothing set the mode is 4 (T-1304). The environment is read once per process, so this holds only where it is silent.
TEST(peak_load_default) {
  const char* v = std::getenv("MILP_PEAK_LOAD");
  if (v && *v) return;
  CHECK_EQ(peak_load_mode(), 4);
  ModeScope scope(0);
  CHECK_EQ(peak_load_mode(), 0);
}

// A corrupted point is refused by the model or lost in the searched problem, and the answer stays.
TEST(peak_load_corrupted_points_set_no_cutoff) {
  std::mt19937 rng(7386);
  const Peak q = free_intervals(rng, 8, 12, 9);
  const Model m = q.model();
  ModeScope scope(3);
  SolveResult off;
  set_peak_load_mode(0);
  off = solve(m, quiet());
  set_peak_load_mode(3);
  REQUIRE(off.status == Status::Optimal);
  const std::vector<std::function<void(std::vector<double>&)>> corrupt = {
      [](std::vector<double>& x) { std::fill(x.begin(), x.end(), 0.0); },
      [](std::vector<double>& x) { x[0] -= 1.0; },                                 // the height a unit too low
      [](std::vector<double>& x) { *(std::find(x.rbegin(), x.rend(), 1.0)) = 0.0; },  // a job left out
      [](std::vector<double>& x) { *(std::find(x.rbegin(), x.rend(), 1.0)) = std::nan(""); },
  };
  for (size_t k = 0; k < corrupt.size(); ++k) {
    for (int where = 0; where < 2; ++where) {
      (where == 0 ? pack_repair_hooks().constructed : pack_repair_hooks().projected) = corrupt[k];
      const PeakLoadCounts c0 = peak_load_counts();
      const SolveResult r = solve(m, quiet());
      const PeakLoadCounts c = minus(peak_load_counts(), c0);
      pack_repair_hooks() = {};
      CHECK(r.status == off.status);
      CHECK_EQ(r.objective, off.objective);
      CHECK_EQ(r.stats.nodes, off.stats.nodes);
      CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
      CHECK_EQ(c.accepted, 0LL);
      CHECK_EQ(c.invalid, where == 0 ? 1LL : 0LL);
      CHECK_EQ(c.points, where == 0 ? 0LL : 1LL);
    }
  }
}

// Equal placements: the point uses the copy that presolve keeps.
TEST(peak_load_point_survives_equal_columns) {
  std::mt19937 rng(7387);
  Peak q = free_intervals(rng, 8, 12, 9);
  const std::vector<Peak::Place> once = q.places;
  for (int copies = 1; copies <= 3; ++copies) {
    ModeScope scope(2);
    const PeakLoadCounts c0 = peak_load_counts();
    const SolveResult r = solve(q.model(), quiet());
    const PeakLoadCounts c = minus(peak_load_counts(), c0);
    CHECK(r.status == Status::Optimal);
    CHECK_EQ(c.points, 1LL);
    CHECK_EQ(c.lost, 0LL);
    q.places.insert(q.places.end(), once.begin(), once.end());
  }
}

// The limits of a solve: the bound is the proof's wherever it stops; the callback has the point in the model's columns;
// other kinds of models and other objectives are left alone; the duals are the model's.
TEST(peak_load_in_a_solve) {
  std::mt19937 rng(7388);
  const Peak q = free_intervals(rng, 9, 12, 12);
  const Model m = q.model();
  const PeakLoadReport made = peak_load(problem(m), 2, true, 0, -1);
  REQUIRE(made.bound > 0 && !made.x.empty());
  ModeScope scope(1);
  SolverParams sp = quiet();
  sp.node_limit = 0;
  SolveResult r = solve(m, sp);
  CHECK(r.bound >= static_cast<double>(made.bound));
  CHECK(!r.has_solution || r.bound <= r.objective);
  auto counted = [&](const Model& model, const SolverParams& params, const std::vector<double>& start) {
    const PeakLoadCounts c0 = peak_load_counts();
    const SolveResult s = solve(model, params, start);
    CHECK(!s.has_solution || model.violation(s.x).max() <= 1e-6);
    return minus(peak_load_counts(), c0);
  };
  set_peak_load_mode(2);
  // Nothing left of a limit: not run.
  sp = quiet(), sp.work_limit = 0;
  CHECK_EQ(counted(m, sp, {}).scans, 0LL);
  sp = quiet(), sp.time_limit = 0.0;
  CHECK_EQ(counted(m, sp, {}).scans, 0LL);
  sp = quiet(), sp.mem_limit_mb = 1;
  CHECK_EQ(counted(m, sp, {}).scans, 0LL);
  std::atomic<bool> interrupt{true};
  sp = quiet(), sp.interrupt = &interrupt;
  CHECK_EQ(counted(m, sp, {}).scans, 0LL);
  // The callback, and a stop there.
  sp = quiet();
  double first = kInf;
  int calls = 0;
  sp.on_incumbent = [&](const std::vector<double>& x, double objective, double bound) {
    if (++calls == 1) first = objective;
    CHECK_EQ(m.violation(x).max(), 0.0);
    CHECK(bound <= objective);
    return true;
  };
  r = solve(m, sp);
  CHECK_EQ(first, made.objective);
  CHECK(r.has_solution);
  // A race is offered the point once.
  sp = quiet(), sp.deterministic = false, sp.threads = 2, sp.racing = 2;
  PeakLoadCounts c = counted(m, sp, {});
  CHECK_EQ(c.points, 1LL);
  CHECK(c.lost + c.refused + c.accepted <= 1);
  // Several objectives and logical constraints: not such a model.
  Model two = m;
  Objective second;
  second.name = "second", second.priority = -1, second.cols = {1}, second.coefs = {1.0};
  two.objectives.push_back(second);
  CHECK_EQ(counted(two, quiet(), {}).scans, 0LL);
  Model sos = m;
  sos.sos.push_back({"s", 1, {1, 2}, {1.0, 2.0}});
  CHECK_EQ(counted(sos, quiet(), {}).scans, 0LL);
  // The duals: the height has a bound of its own at 0 only, so its reduced cost is 0 and the rows' duals sum to its cost.
  sp = quiet(), sp.duals = 2;
  for (const int mode : {1, 2}) {
    set_peak_load_mode(mode);
    r = solve(m, sp);
    REQUIRE(r.status == Status::Optimal);
    REQUIRE(r.has_duals);
    CHECK_NEAR(r.reduced_cost[0], 0.0, 1e-9);
    CHECK_NEAR(std::accumulate(r.row_dual.begin() + q.jobs(), r.row_dual.end(), 0.0), -1.0, 1e-9);
  }
  // A bound of the user above the proof's is kept, also where it is above every point's peak.
  for (const double lb : {static_cast<double>(made.bound) + 0.5, 1e5 + 0.5}) {
    Model up = m;
    up.col_lb[0] = lb;
    set_peak_load_mode(0);
    const SolveResult off = solve(up, quiet());
    set_peak_load_mode(2);
    c = counted(up, quiet(), {});
    CHECK_EQ(c.bounds, 0LL);
    r = solve(up, quiet());
    CHECK(r.status == Status::Optimal && off.status == Status::Optimal);
    CHECK_NEAR(r.objective, off.objective, 1e-9);
  }
}
