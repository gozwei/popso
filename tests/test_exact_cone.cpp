// recession_ray_exact (T-0850, lp/exact_cone.hpp): whether a small cone has an improving ray, in exact arithmetic.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/recession.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Verdict = RecessionResult::Verdict;

RecessionResult exact_cone(const Model& m) {
  std::vector<double> c = m.obj;
  if (m.sense == ObjSense::Maximize)
    for (double& v : c) v = -v;
  return recession_ray_exact(m.A, c, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
}

Model regression(const char* name) { return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name); }

// min -x1 with x_k <= 2^p x_k+1, x >= 0; stopped: the last x is at most 1.
std::string chain(int p, int steps, bool stopped) {
  std::string s = "Minimize\n obj: - x1\nSubject To\n";
  for (int k = 1; k <= steps; ++k)
    s += " r" + std::to_string(k) + ": x" + std::to_string(k) + " - " + std::to_string(1LL << p) + " x" + std::to_string(k + 1) + " <= 0\n";
  return s + "Bounds\n" + (stopped ? " x" + std::to_string(steps + 1) + " <= 1\n" : "") + "End\n";
}

}  // namespace

// The truth was computed in rationals. Of the t0850 models the LP over the cone loses some (T-0850): rounded copies of
// rows, in chains, or with a zero in the ray.
TEST(exact_cone_rounded_copies) {
  for (const char* f : {"t0795_ray10143.mps", "t0795_ray4070.mps", "t0795_ray10329.mps", "t0850_ray1026.mps", "t0850_ray1843.mps",
                        "t0850_ray2426.mps", "t0850_ray1818.mps", "t0850_ray2033.mps", "t0850_ray7107.mps"}) {
    const RecessionResult r = exact_cone(regression(f));
    if (!CHECK(r.verdict == Verdict::Ray && !r.ray.empty())) std::printf("  %s: %s\n", f, to_string(r.verdict));
  }
  for (const char* f : {"t0795_noray6770.mps", "t0795_noray8393.mps"}) {
    const RecessionResult r = exact_cone(regression(f));
    if (!CHECK(r.verdict == Verdict::None && r.ray.empty())) std::printf("  %s: %s\n", f, to_string(r.verdict));
  }
}

// a/b and c/d are neighbours, a d - b c = 1 with numbers of 50 bits and more: the two rows differ by 2e-31 of their terms,
// which no working precision short of the exact one tells from two copies.
TEST(exact_cone_neighbouring_ratios) {
  const std::string r1 = " r1: 4503599639716173 x - 4503600615024817 y ", r2 = " r2: 1260343464430139 x - 1260343737372668 y ";
  const std::string head = "Minimize\n obj: - x - y\nSubject To\n";
  CHECK(exact_cone(read_lp_string(head + r1 + "= 0\n" + r2 + "= 0\nEnd\n")).verdict == Verdict::None);
  CHECK(exact_cone(read_lp_string(head + r1 + "<= 5\n" + r2 + ">= -5\nEnd\n")).verdict == Verdict::None);
  const RecessionResult r = exact_cone(read_lp_string(head + r1 + ">= -5\n" + r2 + "<= 5\nEnd\n"));
  CHECK(r.verdict == Verdict::Ray && r.ray.size() == 2 && std::abs(r.ray[0] / r.ray[1] - 1.0) < 1e-6);
  CHECK(exact_cone(read_lp_string(head + r1 + "= 0\n r2: 9007199279432346 x - 9007201230049634 y = 0\nEnd\n")).verdict == Verdict::Ray);
}

TEST(exact_cone_chains) {
  for (int p = 10; p <= 60; p += 10) {
    for (int steps = 1; steps <= 6; ++steps) {
      const RecessionResult r = exact_cone(read_lp_string(chain(p, steps, false)));
      // x_k+1 = 2^-p x_k, the largest entry x1
      if (!CHECK(r.verdict == Verdict::Ray && r.ray[steps] == std::ldexp(r.ray[0], -p * steps)))
        std::printf("  2^%d, %d: %s\n", p, steps, to_string(r.verdict));
      CHECK(exact_cone(read_lp_string(chain(p, steps, true))).verdict == Verdict::None);
    }
  }
}

TEST(exact_cone_trivial) {
  CHECK(exact_cone(read_lp_string("Minimize\n obj: 0 x\nSubject To\n r: x >= 1\nEnd\n")).verdict == Verdict::None);
  CHECK(exact_cone(read_lp_string("Minimize\n obj: x + y\nSubject To\n r: x + y >= 1\nEnd\n")).verdict == Verdict::None);
  CHECK(exact_cone(read_lp_string("Minimize\n obj: - x\nSubject To\n r: x >= 1\nEnd\n")).verdict == Verdict::Ray);
  CHECK(exact_cone(read_lp_string("Minimize\n obj: - x\nSubject To\n r: x >= 1\nBounds\n x <= 9\nEnd\n")).verdict == Verdict::None);
  // A free column falls as well as it rises, and a gain of any size counts.
  const RecessionResult r = exact_cone(read_lp_string("Minimize\n obj: 1e-12 x\nSubject To\n r: x + y <= 1\nBounds\n x free\nEnd\n"));
  CHECK(r.verdict == Verdict::Ray && r.ray[0] < 0.0 && r.ray[1] == 0.0);
  CHECK(exact_cone(read_lp_string("Minimize\n obj: 1e-310 x - y\nSubject To\n r: x + y >= 1\nEnd\n")).verdict == Verdict::Undecided);
}

// Dense cones of 53-bit numbers, so that the tableau's entries take hundreds of bits. Planted: a ray that every row lets
// pass, or multipliers that prove that there is none. And a cone too large for a tableau is given up.
TEST(exact_cone_planted) {
  std::mt19937 rng(850);
  const auto u = [&] { return static_cast<double>(rng()) / 4294967296.0 + 0x1p-33; };  // in (0, 1), no library distribution
  const auto u2 = [&] {  // in (-1, 1)
    const double v = u();
    return v - u();
  };
  int rays = 0, pivots = 0;
  for (int it = 0; it < 120; ++it) {
    const Index n = 3 + it % 8, m = 2 + it % 7;
    const bool ray = it % 2 == 0;
    std::vector<double> d(n), y(m), cost(n, 0.0);
    for (double& v : d) v = u();
    for (double& v : y) v = u();
    std::vector<std::vector<double>> a(m, std::vector<double>(n));
    for (std::vector<double>& row : a) {
      double along = 0.0;
      for (Index j = 0; j < n; ++j) row[j] = u2() * 0.7, along += row[j] * d[j];
      if (ray && along < 0.0)
        for (double& v : row) v = -v;
    }
    double gain = 0.0;
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < m; ++i) cost[j] += a[i][j] * y[i];
      cost[j] = ray ? u2() : cost[j] + 1e-9;
      gain += cost[j] * d[j];
    }
    if (ray && gain > 0.0)
      for (double& v : cost) v = -v;
    SparseMatrix A;
    A.num_minor = m;
    for (Index j = 0; j < n; ++j) {
      for (Index i = 0; i < m; ++i) A.index.push_back(i), A.value.push_back(a[i][j]);
      A.start.push_back(A.nnz()), ++A.num_major;
    }
    const std::vector<double> zero_n(n, 0.0), inf_n(n, kInf), zero_m(m, 0.0), inf_m(m, kInf);
    const RecessionResult r = recession_ray_exact(A, cost, zero_n, inf_n, zero_m, inf_m);
    if (!CHECK(r.verdict == (ray ? Verdict::Ray : Verdict::None))) std::printf("  %d: %s\n", it, to_string(r.verdict));
    pivots += static_cast<int>(r.iterations);
    if (r.verdict != Verdict::Ray) continue;
    ++rays;
    double obj = 0.0;
    for (Index j = 0; j < n; ++j) obj += cost[j] * r.ray[j], CHECK(r.ray[j] >= 0.0);
    CHECK(obj < 0.0);
    for (Index i = 0; i < m; ++i) {
      double act = 0.0;
      for (Index j = 0; j < n; ++j) act += a[i][j] * r.ray[j];
      CHECK(act >= -1e-12);  // each entry rounded
    }
  }
  CHECK(rays == 60 && pivots > 120);

  const Index big = 1000;
  SparseMatrix A;
  A.num_minor = big;
  for (Index j = 0; j < big; ++j) A.index.push_back(j), A.value.push_back(1.0), A.start.push_back(A.nnz()), ++A.num_major;
  const std::vector<double> zero(big, 0.0), inf(big, kInf), cost(big, -1.0);
  CHECK(recession_ray_exact(A, cost, zero, inf, zero, inf).verdict == Verdict::Undecided);
}
