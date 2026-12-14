// The node cut pool's scan arena (MILP_POOL_ARENA, search/pool_arena.hpp): after any mix of appends, kills
// and compactions, every live id's row is its cut's (entries, rhs and tableau flag bit for bit) and its
// activity equals Cut::activity bit for bit.

#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/search/pool_arena.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

// Every id against the reference: live ones must hold their cut's row, killed ones must say so.
bool agrees(const PoolArena& a, const std::vector<std::shared_ptr<Cut>>& cuts, const std::vector<char>& dead,
            const std::vector<double>& x) {
  if (a.size() != cuts.size()) return false;
  size_t live = 0;
  for (size_t id = 0; id < cuts.size(); ++id) {
    if (a.dead(id) != (dead[id] != 0)) return false;
    if (dead[id]) continue;
    const Cut& c = *cuts[id];
    const PoolArena::Row r = a.row(id);
    if (r.n != c.idx.size() || a.len(id) != r.n || !same_bits(r.rhs, c.rhs)) return false;
    if (a.tableau(id) != (c.origin[0] == 't')) return false;
    for (size_t k = 0; k < r.n; ++k) {
      if (r.idx[k] != c.idx[k] || !same_bits(r.val[k], c.val[k])) return false;
    }
    if (!same_bits(row_activity(r.idx, r.val, r.n, x.data()), c.activity(x.data()))) return false;
    live += r.n;
  }
  return a.entries() == live + a.garbage();
}

}  // namespace

TEST(pool_arena_rows_agree) {
  std::mt19937_64 rng(3890001);
  const Index ncols = 60;
  const char* origins[] = {"", "mir", "tmir", "gomory", "tcover", "cover"};
  int mid_compactions = 0;
  for (int run = 0; run < 40; ++run) {
    PoolArena a;
    std::vector<std::shared_ptr<Cut>> cuts;
    std::vector<char> dead;
    std::vector<double> x(static_cast<size_t>(ncols));
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    int compactions = 0;
    const int ops = 400 + static_cast<int>(rng() % 1600);
    // Out of 10 ops: appends, then kills (2 to 5: some runs grow, some churn), then one compaction attempt.
    const unsigned appends = 7 - static_cast<unsigned>(run % 4);
    for (int op = 0; op < ops; ++op) {
      const unsigned what = static_cast<unsigned>(rng() % 10);
      if (what < appends || cuts.empty()) {
        // Append: a cut with up to 100 entries (some empty), mixed magnitudes; now and then a deleted one.
        if (rng() % 12 == 0) {
          cuts.push_back(nullptr);
          dead.push_back(1);
          a.append(nullptr);
        } else {
          auto c = std::make_shared<Cut>();
          const size_t n = rng() % 101;
          for (size_t k = 0; k < n; ++k) {
            c->idx.push_back(static_cast<Index>(rng() % static_cast<uint64_t>(ncols)));
            const double mag = std::ldexp(1.0, static_cast<int>(rng() % 60) - 30);
            c->val.push_back(unit(rng) * mag);
          }
          c->rhs = unit(rng) * 1e3;
          c->origin = origins[rng() % 6];
          cuts.push_back(c);
          dead.push_back(0);
          a.append(c.get());
        }
      } else if (what < 9) {
        // Kill a random id (maybe one already killed: repeats do nothing).
        const size_t id = rng() % cuts.size();
        dead[id] = 1;
        a.kill(id);
      } else {
        compactions += a.maybe_compact() ? 1 : 0;
      }
      if (op % 17 == 0) {
        for (double& v : x) v = unit(rng) * std::ldexp(1.0, static_cast<int>(rng() % 20) - 10);
        REQUIRE(agrees(a, cuts, dead, x));
      }
    }
    // Kill most of what is left and compact: the garbage goes, the survivors keep their rows.
    for (size_t id = 0; id < cuts.size(); ++id) {
      if (rng() % 4 != 0) {
        dead[id] = 1;
        a.kill(id);
      }
    }
    const bool due = a.garbage() >= PoolArena::kMinGarbage && a.garbage() > a.entries() - a.garbage();
    const bool did = a.maybe_compact();
    CHECK(did == due);
    if (did) CHECK(a.garbage() == 0);
    compactions += did ? 1 : 0;
    REQUIRE(agrees(a, cuts, dead, x));
    // Appends after a compaction land behind the survivors.
    auto c = std::make_shared<Cut>();
    c->idx = {1, 7, 3};
    c->val = {0.5, -2.0, 1e-9};
    c->rhs = 4.0;
    c->origin = "tmir";
    cuts.push_back(c);
    dead.push_back(0);
    a.append(c.get());
    REQUIRE(agrees(a, cuts, dead, x));
    CHECK(a.tableau(cuts.size() - 1));
    mid_compactions += compactions - (did ? 1 : 0);
  }
  CHECK(mid_compactions >= 10);  // compactions between checks, with rows appended and killed after them
}

TEST(pool_arena_compacts_only_past_the_live_entries) {
  PoolArena a;
  std::vector<std::shared_ptr<Cut>> cuts;
  // 3 cuts of 3000 entries: killing one leaves 3000 garbage (< kMinGarbage), two leave 6000 > 3000 live.
  for (int q = 0; q < 3; ++q) {
    auto c = std::make_shared<Cut>();
    for (Index k = 0; k < 3000; ++k) {
      c->idx.push_back(k);
      c->val.push_back(static_cast<double>(q + 1) + 1e-3 * static_cast<double>(k));
    }
    c->rhs = q;
    cuts.push_back(c);
    a.append(c.get());
  }
  a.kill(0);
  CHECK(a.garbage() == 3000);
  CHECK(!a.maybe_compact());
  a.kill(0);  // a repeat does nothing
  CHECK(a.garbage() == 3000);
  a.kill(2);
  CHECK(a.garbage() == 6000);
  CHECK(a.maybe_compact());
  CHECK(a.entries() == 3000);
  CHECK(a.garbage() == 0);
  CHECK(a.len(0) == 0 && a.len(2) == 0 && a.len(1) == 3000);
  const PoolArena::Row r = a.row(1);
  CHECK(r.idx[0] == 0 && r.idx[2999] == 2999);
  CHECK(same_bits(r.val[10], cuts[1]->val[10]));
  CHECK(same_bits(r.rhs, 1.0));
}
