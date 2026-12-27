// MILP_RANGE_REPAIR_STOP (T-1200): neos-5018451-chiese's root spent 4790 of its 4877 s in one range repair's clean-up.
// A pivot on a tiny entry (MILP_REPAIR_TINY_BLOCK) left a singular basis, the factorization put a logical in place of a
// column, and the clean-up came back to the same pivot; each factorization read a row as long as its kernel again for
// every column of every search, in no work count. With the switch the clean-up ends after kTinySingular such bases, the
// search looks the entries up by an index, and such a factorization is charged what it did.

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/lu.hpp"
#include "milp/lp/simplex.hpp"
#include "col_scale.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedSwitch;

namespace {

// min -1e-8 t + z, 5e-12 t + z <= 1e-3, t in [0, 1e9], z in [0, 10], beside k rows that hold their own columns only.
// t's reduced cost is within the dual tolerance, its range makes 10 of objective of it: the range repair enters t. The tiny
// row blocks at t = 2e8, and the basis with t for its logical is singular to the factorization (5e-12 against 1e-11): t
// leaves again.
Model tiny_row(Index k) {
  ModelBuilder b;
  const Index t = b.add_col("t", -1e-8, 0.0, 1e9, VarType::Continuous);
  const Index r = b.add_row("tiny", -kInf, 1e-3);
  b.add_coef(r, t, 5e-12);
  // Without z the row's scale makes t's entry large.
  b.add_coef(r, b.add_col("z", 1.0, 0.0, 10.0, VarType::Continuous), 1.0);
  for (Index i = 0; i < k; ++i) {
    const Index x = b.add_col("x" + std::to_string(i), -1.0, 0.0, 10.0, VarType::Continuous);
    const Index y = b.add_col("y" + std::to_string(i), -2.0, 0.0, 10.0, VarType::Continuous);
    const Index c = b.add_row("c" + std::to_string(i), -kInf, 12.0);
    b.add_coef(c, x, 1.0), b.add_coef(c, y, 1.0);
  }
  return b.build();
}

struct Columns {
  Index m = 0;
  std::vector<Index> start{0}, index;
  std::vector<double> value;
};

// Every column has an entry in row 0 (one large, the others below the pivot threshold against it) and two or three
// elsewhere: the kernel is the whole basis, each pivot changes row 0, and each search asks it for many columns.
Columns long_row(Index m, unsigned seed) {
  std::mt19937 rng(seed);
  Columns b;
  b.m = m;
  for (Index c = 0; c < m; ++c) {
    b.index.push_back(0), b.value.push_back(c == 0 ? 1000.0 : 1.0 + static_cast<double>(rng() % 50) / 16.0);
    const Index a = 1 + c % (m - 1), n = 1 + (c + 1) % (m - 1);
    const Index d = 1 + static_cast<Index>(rng() % static_cast<unsigned>(m - 1));
    b.index.push_back(a), b.value.push_back(2.0 + static_cast<double>(rng() % 9));
    b.index.push_back(n), b.value.push_back(1.0 + static_cast<double>(rng() % 5));
    if (d != a && d != n) b.index.push_back(d), b.value.push_back(1.0 + static_cast<double>(rng() % 7) / 4.0);
    b.start.push_back(static_cast<Index>(b.index.size()));
  }
  return b;
}

struct Factored {
  std::vector<std::pair<Index, Index>> replaced;
  Index nnz = 0;
  long long work = 0;
  // DualSimplex::factor_charge less the usual charge, for a usual one just under a quarter of the work and just above.
  long long above = 0, below = 0;
  std::vector<double> x;  // ftran, then btran, of a dense right-hand side
};

Factored factor(const Columns& b, bool on) {
  const ScopedSwitch s(OnceSwitch::RangeRepairStop, on ? 1.0 : 0.0);
  Factored f;
  LuFactor lu;
  lu.factorize(b.m, b.start, b.index, b.value, &f.replaced);
  f.nnz = lu.factor_nnz();
  f.work = lu.row_index_work();
  const long long quarter = f.work / DualSimplex::kFactorOver;
  f.above = DualSimplex::factor_charge(quarter - 1, lu) - (quarter - 1);
  f.below = DualSimplex::factor_charge(quarter + 1, lu) - (quarter + 1);
  HVector h;
  h.resize(b.m);
  for (Index i = 0; i < b.m; ++i) h.dense[i] = 1.0 + static_cast<double>(i % 17), h.nz[h.count++] = i;
  lu.ftran(h);
  f.x = h.dense;
  h.count = 0;
  for (Index i = 0; i < b.m; ++i) h.dense[i] = 1.0 + static_cast<double>(i % 13), h.nz[h.count++] = i;
  lu.btran(h);
  f.x.insert(f.x.end(), h.dense.begin(), h.dense.end());
  return f;
}

}  // namespace

// Without the switch the clean-up runs to its cap (1000 + 2 m pivots) on this LP; with it, it ends at kTinySingular
// bases. The repair is rejected in both, and the solve ends at the same point.
TEST(range_repair_stop_ends_the_cycle_on_singular_bases) {
  const Model m = tiny_row(40);
  const milp_test::ColScale unscaled(0);  // a scaled column has no tiny entry
  long long pivots[2] = {0, 0}, work[2] = {0, 0};
  double objective[2] = {0.0, 0.0};
  for (const int on : {0, 1}) {
    const ScopedSwitch s(OnceSwitch::RangeRepairStop, on);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    REQUIRE(lp.solve(LpOptions()) == LpStatus::Optimal);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    objective[on] = lp.objective();
    pivots[on] = c1.range_iterations - c0.range_iterations;
    work[on] = lp.work();
    std::printf("  switch %d: objective %.12g, %lld repairs, %lld repaired, %lld pivots, %lld tiny, %lld singular, %lld"
                " ended, work %lld\n",
                on, objective[on], c1.range_fired - c0.range_fired, c1.range_repaired - c0.range_repaired, pivots[on],
                c1.tiny_blocks - c0.tiny_blocks, c1.tiny_singular - c0.tiny_singular, c1.tiny_ended - c0.tiny_ended,
                work[on]);
    CHECK(c1.range_fired == c0.range_fired + 1 && c1.range_repaired == c0.range_repaired);
    CHECK(c1.tiny_ended - c0.tiny_ended == on);
    if (on == 1) CHECK(c1.tiny_singular - c0.tiny_singular == DualSimplex::kTinySingular);
  }
  CHECK(pivots[0] >= 1000);
  CHECK(pivots[1] <= 3 * DualSimplex::kTinySingular);
  CHECK(work[1] < work[0]);
  CHECK(objective[0] == objective[1]);
}

// The index changes no factor. The factorization's work is known with the switch only, and is the charge where it is
// more than kFactorOver times the usual one.
TEST(range_repair_stop_indexes_a_long_kernel_row) {
  for (const Index m : {40, 1500, 4000}) {
    for (const unsigned seed : {1u, 2u, 3u}) {
      const Columns b = long_row(m, seed);
      const Factored off = factor(b, false), on = factor(b, true);
      if (seed == 1)
        std::printf("  m %d: %zu entries, factor %d, %zu replaced, work with the index %lld\n", static_cast<int>(m),
                    b.index.size(), static_cast<int>(on.nnz), on.replaced.size(), on.work);
      CHECK(off.nnz == on.nnz && off.replaced == on.replaced && off.x.size() == on.x.size());
      CHECK(std::memcmp(off.x.data(), on.x.data(), off.x.size() * sizeof(double)) == 0);
      CHECK(off.work == 0);
      CHECK((on.work > 0) == (m > 40));
      CHECK(off.above == 0 && off.below == 0 && on.below == 0);
      CHECK(on.above == (on.work > 0 ? on.work - (on.work / DualSimplex::kFactorOver - 1) : 0));
    }
  }
}
