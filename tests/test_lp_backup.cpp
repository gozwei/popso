// MILP_OA_LP_BACKUP (T-1128; search/lp_backup.hpp): the root's LP sub-MIP waits for the other root heuristics of a cone
// model. The rules, and whole solves of tiny cone selections whose optimum is enumerated in integers, with the switch
// off and on, with the other tasks' points lost or broken and with the time gone before the sub-MIP's turn
// (MILP_DEBUG_LP_BACKUP). The order of the log and the linear controls: test_oa_lp_backup in
// tests/cli/test_regressions.py.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/lp_backup.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// One item of each group, the weights adding up to `weight`; the point (sum of the items' coordinates less the target)
// has the length t, and t + the items' costs is minimized. Coordinates and costs in eighths, so exact in doubles.
struct Selection {
  using Item = std::array<int, 4>;  // x, y, cost, weight
  std::vector<std::vector<Item>> groups;
  int weight = 0, x0 = 0, y0 = 0;
  int cap = 1600;  // of t, in eighths
};

// The value (sqrt(d) + c) / 8 of a choice, d and c integers.
struct Value {
  int64_t d = 0, c = 0;
  double number() const { return (std::sqrt(static_cast<double>(d)) + static_cast<double>(c)) / 8.0; }
};

// sqrt(a.d) + a.c < sqrt(b.d) + b.c, in integers.
bool less(const Value& a, const Value& b) {
  const int64_t k = b.c - a.c;
  if (k >= 0) {  // sqrt(a.d) < sqrt(b.d) + k
    const int64_t m = a.d - b.d - k * k;
    return m < 0 || m * m < 4 * k * k * b.d;
  }
  const int64_t m = b.d - a.d - k * k;  // sqrt(a.d) + |k| < sqrt(b.d)
  return m > 0 && 4 * k * k * a.d < m * m;
}

struct Optimum {
  Value value;
  std::vector<double> x;  // the solver's columns: t, the items, u, v
};

// The best choice (worst: the poorest one, for a start) by enumeration; none: infeasible.
std::optional<Optimum> enumerate(const Selection& s, bool worst = false) {
  std::optional<Optimum> best;
  std::vector<size_t> pick(s.groups.size(), 0);
  const size_t per = s.groups[0].size();
  for (;;) {
    Selection::Item sum{0, 0, 0, 0};
    for (size_t g = 0; g < pick.size(); ++g)
      for (size_t k = 0; k < sum.size(); ++k) sum[k] += s.groups[g][pick[g]][k];
    const int64_t dx = sum[0] - s.x0, dy = sum[1] - s.y0;
    const Value v{dx * dx + dy * dy, sum[2]};
    if (sum[3] == s.weight && v.d <= static_cast<int64_t>(s.cap) * s.cap &&
        (!best || (worst ? less(best->value, v) : less(v, best->value)))) {
      Optimum o;
      o.value = v;
      o.x.push_back(std::sqrt(static_cast<double>(v.d)) / 8.0);
      for (size_t g = 0; g < pick.size(); ++g)
        for (size_t j = 0; j < per; ++j) o.x.push_back(pick[g] == j ? 1.0 : 0.0);
      o.x.push_back(static_cast<double>(dx) / 8.0);
      o.x.push_back(static_cast<double>(dy) / 8.0);
      best = std::move(o);
    }
    size_t g = 0;
    while (g < pick.size() && ++pick[g] == per) pick[g++] = 0;
    if (g == pick.size()) return best;
  }
}

// n in [lo, hi], the same on every platform.
int draw(std::mt19937& rng, int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); }

Selection selection(unsigned seed, size_t groups, size_t per) {
  std::mt19937 rng(seed);
  Selection s;
  s.groups.resize(groups);
  for (auto& g : s.groups) {
    for (size_t j = 0; j < per; ++j)
      g.push_back({draw(rng, -24, 24), draw(rng, -24, 24), draw(rng, 0, 12), draw(rng, 3, 40)});
    s.weight += g[static_cast<size_t>(draw(rng, 0, static_cast<int>(per) - 1))][3];
  }
  s.x0 = draw(rng, -20, 20);
  s.y0 = draw(rng, -20, 20);
  return s;
}

std::string term(double c, const std::string& name) {
  return (c < 0 ? " - " : " + ") + std::to_string(std::abs(c)) + " " + name;
}

// ConeAndBall: beside the cone a convex quadratic row that is none and never binds. Linear: t is the larger of |u| and
// |v| instead of the length.
enum class Norm { Cone, ConeAndBall, Linear };

Model model_of(const Selection& s, Norm norm = Norm::Cone) {
  std::array<std::string, 4> row;
  std::string one, names;
  for (size_t g = 0; g < s.groups.size(); ++g) {
    one += " one" + std::to_string(g) + ":";
    for (size_t j = 0; j < s.groups[g].size(); ++j) {
      const std::string z = "z" + std::to_string(g) + "_" + std::to_string(j);
      for (size_t k = 0; k < row.size(); ++k) row[k] += term(s.groups[g][j][k] / (k == 3 ? 1.0 : 8.0), z);
      one += " + " + z;
      names += " " + z;
    }
    one += " = 1\n";
  }
  const std::string rows = norm == Norm::Linear ? " a: u - t <= 0\n b: u + t >= 0\n c: v - t <= 0\n d: v + t >= 0\n"
                           : norm == Norm::Cone ? " cone: [ u^2 + v^2 - t^2 ] <= 0\n"
                                                : " cone: [ u^2 + v^2 - t^2 ] <= 0\n ball: [ u^2 + v^2 ] <= 1000000\n";
  std::string lp = "min\n t" + row[2] + "\nst\n";
  lp += " lx: - u" + row[0] + " = " + std::to_string(s.x0 / 8.0) + "\n";
  lp += " ly: - v" + row[1] + " = " + std::to_string(s.y0 / 8.0) + "\n";
  lp += one + " weight:" + row[3] + " = " + std::to_string(s.weight) + "\n" + rows;
  lp += "bounds\n -100 <= u <= 100\n -100 <= v <= 100\n 0 <= t <= " + std::to_string(s.cap / 8.0) + "\n";
  return read_lp_string(lp + "binary\n" + names + "\nend\n");
}

struct Run {
  SolveResult r;
  LpBackupCounts n;  // of this solve
};

// Without the feasibility jump, whose points come before the root heuristics and leave the switch nothing to do.
Run run(const Model& m, int threads, const char* on, const char* debug = nullptr, const std::vector<double>& start = {},
        double time_limit = 60.0, std::atomic<bool>* interrupt = nullptr) {
  const milp_test::ScopedSwitch no_fj(OnceSwitch::NoFj, 1.0);
  const milp_test::ScopedEnv sw("MILP_OA_LP_BACKUP", on), dbg("MILP_DEBUG_LP_BACKUP", debug);
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = time_limit;
  p.interrupt = interrupt;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.mip_rel_gap = 1e-9;
  p.mip_abs_gap = 1e-9;
  const LpBackupCounts a = lp_backup_counts();
  Run out;
  out.r = solve(m, p, start);
  const LpBackupCounts b = lp_backup_counts();
  out.n.deferred = b.deferred - a.deferred;
  out.n.rescues = b.rescues - a.rescues;
  out.n.accepted = b.accepted - a.accepted;
  out.n.no_budget = b.no_budget - a.no_budget;
  return out;
}

// The enumerated answer, a point of the model at it, and a bound that does not pass it.
bool right(const Model& m, const SolveResult& r, const std::optional<Optimum>& best) {
  if (!best) return r.status == Status::Infeasible && !r.has_solution;
  const double z = best->value.number(), tol = 1e-6 * std::max(1.0, std::abs(z));
  return r.status == Status::Optimal && r.has_solution && std::abs(r.objective - z) <= tol && r.bound <= z + tol &&
         m.violation(r.x).max() <= 1e-6;
}

bool none(const LpBackupCounts& n) { return n.deferred == 0 && n.rescues == 0 && n.accepted == 0 && n.no_budget == 0; }

}  // namespace

TEST(lp_backup_defers_only_beside_another_task_and_a_dive) {
  CHECK(lp_backup_defer(true, true, false, 1, 1));
  CHECK(lp_backup_defer(true, true, false, 3, 4));
  CHECK(!lp_backup_defer(false, true, false, 3, 4));  // off
  CHECK(!lp_backup_defer(true, false, false, 3, 4));  // not a cone model
  CHECK(!lp_backup_defer(true, true, true, 3, 4));    // a point already
  CHECK(!lp_backup_defer(true, true, false, 0, 4));   // the dives alone beside it
  CHECK(!lp_backup_defer(true, true, false, 3, 0));   // no dive
}

TEST(lp_backup_next_step) {
  CHECK(lp_backup_next(true, false) == LpBackupNext::NotNeeded);
  CHECK(lp_backup_next(true, true) == LpBackupNext::NotNeeded);
  CHECK(lp_backup_next(false, false) == LpBackupNext::Run);
  CHECK(lp_backup_next(false, true) == LpBackupNext::NoBudget);
}

TEST(lp_backup_cone_models) {
  MipProblem p;
  CHECK(!all_quad_rows_are_cones(p));  // linear
  QuadRow cone, ball;
  cone.cone = true;
  p.quad_rows = {cone, cone};
  CHECK(all_quad_rows_are_cones(p));
  p.quad_rows = {cone, ball};
  CHECK(!all_quad_rows_are_cones(p));
  p.quad_rows = {cone};
  p.bilinear.emplace_back();
  CHECK(!all_quad_rows_are_cones(p));  // a product left to spatial branching
}

TEST(lp_backup_enumeration_compares_in_integers) {
  for (int64_t d1 = 0; d1 < 30; ++d1)
    for (int64_t d2 = 0; d2 < 30; ++d2)
      for (int64_t c = -6; c <= 6; ++c) {
        const double gap = std::sqrt(static_cast<double>(d2)) + static_cast<double>(c) - std::sqrt(static_cast<double>(d1));
        CHECK(less({d1, 0}, {d2, c}) == (gap > 1e-9));  // sums of two roots and an integer this small: 0 or over 1e-9
      }
}

// The other tasks as they are (nullptr), their points lost ("1") and refused ("2"): the optimum every time, and the held
// back sub-MIP runs exactly where the root is left without an incumbent.
TEST(lp_backup_same_optimum_off_and_on) {
  LpBackupCounts plain, lost, refused;
  const int models = milp_test::sanitized_count(18, 6);
  for (int t = 0; t < models; ++t) {
    const Selection s = t % 3 == 0 ? selection(100u + static_cast<unsigned>(t), 4, 4)
                        : t % 3 == 1 ? selection(100u + static_cast<unsigned>(t), 3, 6)
                                     : selection(100u + static_cast<unsigned>(t), 5, 3);
    const Model m = model_of(s);
    const std::optional<Optimum> best = enumerate(s);
    REQUIRE(best.has_value());
    for (const int threads : {1, 4}) {
      const Run off = run(m, threads, nullptr);
      CHECK(right(m, off.r, best));
      CHECK(none(off.n));
      const Run on = run(m, threads, "1");
      CHECK(right(m, on.r, best));
      CHECK(on.n.rescues + on.n.no_budget <= on.n.deferred);
      CHECK(on.n.accepted <= on.n.rescues);
      plain.deferred += on.n.deferred, plain.rescues += on.n.rescues;
      const Run a = run(m, threads, "1", "1"), b = run(m, threads, "1", "2");
      for (const Run* x : {&a, &b}) {
        CHECK(right(m, x->r, best));
        CHECK(x->n.deferred == on.n.deferred);
        CHECK(x->n.rescues == x->n.deferred);  // no point of the others was taken
        CHECK(x->n.no_budget == 0);
      }
      lost.deferred += a.n.deferred, lost.accepted += a.n.accepted;
      refused.deferred += b.n.deferred, refused.accepted += b.n.accepted;
    }
  }
  CHECK(plain.deferred > 0);
  CHECK(plain.rescues < plain.deferred);  // the others' point made some needless
  CHECK(lost.accepted > 0);               // and where it was lost or refused, the sub-MIP's was taken
  CHECK(refused.accepted > 0);
}

// The nearest choice is just out of reach of t's bound, or no choice has the weight: infeasible off and on, whatever
// becomes of the tasks. A task that waited or failed proves nothing.
TEST(lp_backup_infeasible_stays_infeasible) {
  long long deferred = 0;
  int tried = 0;
  for (unsigned seed = 1; tried < milp_test::sanitized_count(8, 4); ++seed) {
    REQUIRE(seed < 200);
    Selection s = selection(300u + seed, 4, 4);
    if (seed % 2 == 0) {
      Selection free = s;
      for (auto& g : free.groups)
        for (auto& item : g) item[2] = 0;
      const int64_t d = enumerate(free)->value.d;  // the least length of any choice
      const int reach = static_cast<int>(std::sqrt(static_cast<double>(d)));
      if (reach < 4) continue;
      s.cap = reach - 2;
    } else {
      s.weight += 1;
      if (enumerate(s)) continue;
    }
    ++tried;
    REQUIRE(!enumerate(s).has_value());
    const Model m = model_of(s);
    for (const int threads : {1, 4}) {
      CHECK(right(m, run(m, threads, nullptr).r, std::nullopt));
      for (const char* debug : {static_cast<const char*>(nullptr), "1", "2"}) {
        const Run on = run(m, threads, "1", debug);
        CHECK(right(m, on.r, std::nullopt));
        CHECK(on.n.accepted == 0);
        CHECK(on.n.rescues == on.n.deferred);  // no point exists: it runs whenever it was held back
        deferred += on.n.deferred;
      }
    }
  }
  CHECK(deferred > 0);
}

// Where the switch has nothing to do it does nothing: no sub-MIPs, no dives, a start point, a quadratic row that is no
// cone, no quadratic row.
TEST(lp_backup_leaves_other_roots_alone) {
  const Selection s = selection(104, 3, 6);
  const Model m = model_of(s);
  const std::optional<Optimum> best = enumerate(s);
  REQUIRE(best.has_value());
  const Run held = run(m, 1, "1");
  CHECK(held.n.deferred == 1);  // the model the others are compared with
  {
    const milp_test::ScopedSwitch off(OnceSwitch::NoSubMip, 1.0);
    const Run r = run(m, 1, "1");
    CHECK(right(m, r.r, best));
    CHECK(none(r.n));
  }
  {
    const milp_test::ScopedSwitch off(OnceSwitch::NoDive, 1.0);
    const Run r = run(m, 1, "1");
    CHECK(right(m, r.r, best));
    CHECK(none(r.n));
  }
  const Run started = run(m, 1, "1", nullptr, enumerate(s, true)->x);
  CHECK(right(m, started.r, best));
  CHECK(none(started.n));
  const Model mixed = model_of(s, Norm::ConeAndBall);
  const Run r = run(mixed, 1, "1");
  CHECK(right(mixed, r.r, best));
  CHECK(none(r.n));
  const Model linear = model_of(s, Norm::Linear);
  const Run off = run(linear, 1, nullptr), on = run(linear, 1, "1");
  CHECK(off.r.status == Status::Optimal && on.r.status == Status::Optimal);
  CHECK(on.r.objective == off.r.objective);
  CHECK(on.r.stats.work == off.r.stats.work);
  CHECK(none(on.n));
}

// The other tasks last until the time limit, or an interrupt, and find nothing: the held back sub-MIP is not started,
// counted as such, and the answer claims nothing.
TEST(lp_backup_budget_ends_before_the_rescue) {
  const Selection s = selection(104, 3, 6);
  const Model m = model_of(s);
  const std::optional<Optimum> best = enumerate(s);
  REQUIRE(best.has_value());
  for (const int threads : {1, 4}) {
    for (const bool by_interrupt : {false, true}) {
      std::atomic<bool> stop{false}, ended{false};
      const long long before = lp_backup_counts().deferred;
      std::thread watch([&] {  // interrupts the solve once its sub-MIP is held back
        while (by_interrupt && !ended && lp_backup_counts().deferred == before) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (by_interrupt) stop = true;
      });
      const Run r = run(m, threads, "1", "3", {}, by_interrupt ? 60.0 : milp_test::kSanitized ? 5.0 : 1.0, &stop);
      ended = true;
      watch.join();
      CHECK(r.n.deferred == 1);
      CHECK(r.n.no_budget == 1);
      CHECK(r.n.rescues == 0 && r.n.accepted == 0);
      CHECK(r.r.status == (by_interrupt ? Status::Interrupted : Status::TimeLimit));
      CHECK(!r.r.has_solution);
      CHECK(r.r.bound <= best->value.number() + 1e-6);
    }
  }
}
