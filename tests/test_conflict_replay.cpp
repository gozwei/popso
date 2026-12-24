// MILP_CONFLICT_REPLAY (conflict_replay.hpp; off): clauses learned from propagation failures without the literals that
// their other literals imply. The shorter clause holds for every feasible point better than its cutoff (by
// enumeration, over small systems with signed rows, a continuous column, clauses that hold below a cutoff only, and
// stored implications); the clauses the analysis gives beside it are the ones it gives without the switch. A literal
// dropped without a proof, and a proof whose clause holds below a smaller cutoff left out, are refused or shown wrong
// by the same enumeration. Small searches with the switch on give the enumerated optimum.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/conflict.hpp"
#include "milp/search/conflict_replay.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"
#include "milp/search/trail.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Bound {
  Index col;
  bool up;  // x <= val, else x >= val
  double val;
};
Bound ge(Index j, double v) { return {j, false, v}; }
Bound le(Index j, double v) { return {j, true, v}; }

// Not all of these bounds hold (for points better than the cutoff).
std::shared_ptr<Conflict> forbid(std::vector<Bound> b, double cutoff = kInf) {
  std::sort(b.begin(), b.end(), [](const Bound& x, const Bound& y) {
    return x.col != y.col ? x.col < y.col : x.up < y.up;
  });
  auto c = std::make_shared<Conflict>();
  for (const Bound& l : b) c->idx.push_back(l.col), c->val.push_back(l.val), c->upper.push_back(l.up ? 1 : 0);
  c->cutoff = cutoff;
  return c;
}

bool same_clause(const Conflict& a, const Conflict& b) {
  return a.idx == b.idx && a.val == b.val && a.upper == b.upper && a.rhs == b.rhs && a.cutoff == b.cutoff;
}

// Integer columns with bounds [0, ub] and a trail written by hand.
struct Hand {
  explicit Hand(std::vector<double> ub) : gub(std::move(ub)), glb(gub.size(), 0.0), is_int(gub.size(), 1) {
    trail.init(static_cast<Index>(gub.size()), 1000);
  }
  void decide(const Bound& b) {
    ++trail.level;
    trail.push(b.col, b.up, b.val, BoundTrail::kDecision);
  }
  // Clause c gives bound b; its other literals hold already.
  void by_clause(const Bound& b, const std::shared_ptr<Conflict>& c) {
    held.push_back(c);
    trail.push(b.col, b.up, b.val, BoundTrail::kConflict, -1, c.get(), reason_level(*c, b.col));
  }
  // Column j at v (0 or 1) gives it.
  void by_implication(const Bound& b, Index j, int v) {
    trail.push(b.col, b.up, b.val, BoundTrail::kImpl, 2 * j + v, nullptr, trail.bound_level(j, v == 0));
  }
  void by_row(const Bound& b, int level) { trail.push(b.col, b.up, b.val, BoundTrail::kRow, 0, nullptr, level); }
  int reason_level(const Conflict& c, Index skip) const {
    int l = 0;
    for (size_t k = 0; k < c.idx.size(); ++k) {
      if (c.idx[k] != skip) l = std::max(l, trail.bound_level(c.idx[k], c.upper[k] != 0));
    }
    return l;
  }
  // The failure: all literals of c hold.
  void fail(const std::shared_ptr<Conflict>& c) {
    held.push_back(c);
    trail.fail_conflict(c.get());
  }
  std::vector<Conflict> analyze(int max_clauses, ConflictReplay* replay) const {
    std::vector<Conflict> out;
    const SparseMatrix rows;
    analyze_propagation_conflict(trail, rows, {}, {}, is_int, glb, gub, 50, max_clauses, out, false, nullptr, false,
                                 replay);
    return out;
  }
  bool replay(const Conflict& c, ConflictReplay& r, Conflict& out) const {
    return replay_clause(trail, is_int, glb, gub, c, r, out);
  }
  bool check(const Conflict& c, const std::vector<int>& steps, Conflict& shorter) const {
    long long entries = 0;
    return check_replay(trail, is_int, glb, gub, c, steps, 2000, &entries, shorter);
  }

  std::vector<double> gub, glb;
  std::vector<char> is_int;
  BoundTrail trail;
  std::vector<std::shared_ptr<Conflict>> held;
};

// An integer point and its objective.
struct Point {
  std::vector<double> x;
  double obj;
};

bool clause_holds(const Conflict& c, const std::vector<Point>& points) {
  for (const Point& p : points) {
    if (p.obj < c.cutoff && c.violated_by(p.x, 0.0)) return false;
  }
  return true;
}

// The points of the box [0, ub] with the objective cost x that every clause given admits at its cutoff.
std::vector<Point> points_of(const std::vector<double>& ub, const std::vector<double>& cost,
                             const std::vector<std::shared_ptr<Conflict>>& clauses) {
  std::vector<Point> out;
  std::vector<double> x(ub.size(), 0.0);
  while (true) {
    double obj = 0.0;
    for (size_t j = 0; j < x.size(); ++j) obj += cost[j] * x[j];
    bool ok = true;
    for (const auto& c : clauses) ok = ok && !(obj < c->cutoff && c->violated_by(x, 0.0));
    if (ok) out.push_back({x, obj});
    size_t j = 0;
    while (j < x.size() && x[j] == ub[j]) x[j++] = 0.0;
    if (j == x.size()) return out;
    x[j] += 1.0;
  }
}

Conflict without(const Conflict& c, size_t k) {
  Conflict s = c;
  const auto at = static_cast<std::ptrdiff_t>(k);
  s.idx.erase(s.idx.begin() + at), s.val.erase(s.val.begin() + at), s.upper.erase(s.upper.begin() + at);
  return s;
}

}  // namespace

// a, b and c forbidden together, a gives b: a and c are forbidden. The analysis' other clause is the one without the
// switch, and so is everything where nothing can be dropped.
TEST(conflict_replay_fixture) {
  enum { a, b, c };
  Hand h({1, 1, 1});
  const auto imp = forbid({ge(a, 1), le(b, 0)});
  const auto abc = forbid({ge(a, 1), ge(b, 1), ge(c, 1)});
  h.decide(ge(a, 1));
  h.by_clause(ge(b, 1), imp);
  h.decide(ge(c, 1));
  h.fail(abc);
  const std::vector<Conflict> plain = h.analyze(2, nullptr);
  REQUIRE(plain.size() == 2);
  CHECK(same_clause(plain[0], *abc));
  ConflictReplay r;
  std::vector<int> steps;
  r.steps = &steps;
  const std::vector<Conflict> out = h.analyze(2, &r);
  REQUIRE(out.size() == 2);
  CHECK(same_clause(out[0], *forbid({ge(a, 1), ge(c, 1)})));
  CHECK(out[0].replayed);
  CHECK(same_clause(out[1], plain[1]));
  CHECK(!out[1].replayed);
  CHECK(steps == std::vector<int>{1});
  CHECK_EQ(r.clauses, 1);
  CHECK_EQ(r.eligible, 1);
  CHECK_EQ(r.shrunk, 1);
  CHECK_EQ(r.lits_in, 3);
  CHECK_EQ(r.dropped, 1);
  CHECK_EQ(r.scoped, 0);
  const std::vector<Point> points = points_of({1, 1, 1}, {0, 0, 0}, {imp, abc});
  CHECK(clause_holds(out[0], points));

  // The invalid variant: a, on which b rests, dropped too, or a or c instead of b. The check refuses each, and each
  // forbids a feasible point.
  for (size_t k = 0; k < 2; ++k) {
    Conflict bad = without(out[0], k);
    CHECK(!h.check(*abc, steps, bad));
    CHECK(!clause_holds(bad, points));
  }
  for (const size_t k : {size_t{0}, size_t{2}}) {
    Conflict bad = without(*abc, k);
    CHECK(!h.check(*abc, steps, bad));
    CHECK(!clause_holds(bad, points));
  }
  // The right literal, but no step that proves it; or a step that is none.
  Conflict s = without(*abc, 1);
  CHECK(!h.check(*abc, {}, s));
  CHECK(!h.check(*abc, {0, 1}, s));
  CHECK(!h.check(*abc, {7}, s));
  CHECK(h.check(*abc, {1}, s));
  // Nothing left, nothing dropped, or a literal that is not the original's.
  Conflict none = without(without(without(*abc, 0), 0), 0);
  CHECK(!h.check(*abc, {1}, none));
  Conflict all = *abc;
  CHECK(!h.check(*abc, {1}, all));
  Conflict other = *forbid({le(a, 1), ge(c, 1)});
  CHECK(!h.check(*abc, {1}, other));
}

// The shorter clause holds only where the clause that proves it does; the analysis' second clause keeps its own cutoff.
TEST(conflict_replay_cutoff) {
  enum { a, b, c, d };
  const std::vector<double> ub(4, 1.0), cost = {3, -2, 3, 0};
  // a gives b below 5 only; a = 1, b = 0, c = 1 has 6.
  const auto imp = forbid({ge(a, 1), le(b, 0)}, 5.0);
  const auto abc = forbid({ge(a, 1), ge(b, 1), ge(c, 1)}, 10.0);
  Hand h(ub);
  h.decide(ge(d, 1));
  h.decide(ge(a, 1));
  h.by_clause(ge(b, 1), imp);
  h.decide(ge(c, 1));
  h.fail(abc);
  const std::vector<Conflict> plain = h.analyze(2, nullptr);
  ConflictReplay r;
  const std::vector<Conflict> out = h.analyze(2, &r);
  REQUIRE(plain.size() == 2 && out.size() == 2);
  CHECK_EQ(plain[0].cutoff, 10.0);
  CHECK(same_clause(out[0], *forbid({ge(a, 1), ge(c, 1)}, 5.0)));
  CHECK(same_clause(out[1], plain[1]));
  CHECK_EQ(r.scoped, 1);
  const std::vector<Point> points = points_of(ub, cost, {imp, abc});
  CHECK(clause_holds(out[0], points));
  // The invalid variant: the original's cutoff kept.
  Conflict bad = out[0];
  bad.cutoff = plain[0].cutoff;
  CHECK(!clause_holds(bad, points));
  // A smaller cutoff of the original stays; a cutoff that is no number, or below which there is nothing, proves nothing.
  for (const double co : {4.0, std::nan(""), -kInf}) {
    abc->cutoff = std::isnan(co) || co == -kInf ? 10.0 : co;
    imp->cutoff = co == 4.0 ? 5.0 : co;
    ConflictReplay q;
    Conflict s;
    CHECK_EQ(h.replay(*abc, q, s), co == 4.0);
    if (co == 4.0) CHECK_EQ(s.cutoff, 4.0);
    else CHECK_EQ(q.rejected, 1);
  }
}

// a gives b and b gives a: only the later one on the trail goes, whichever it is.
TEST(conflict_replay_circular) {
  enum { a, b, c, d };
  const auto ab = forbid({ge(a, 1), le(b, 0)}), ba = forbid({ge(b, 1), le(a, 0)});
  const auto abc = forbid({ge(a, 1), ge(b, 1), ge(c, 1)});
  const auto da = forbid({ge(d, 1), le(a, 0)}), db = forbid({ge(d, 1), le(b, 0)});
  const std::vector<Point> points = points_of({1, 1, 1, 1}, {0, 0, 0, 0}, {ab, ba, abc, da, db});
  for (const bool a_first : {true, false}) {
    Hand h({1, 1, 1, 1});
    h.decide(ge(d, 1));
    h.by_clause(a_first ? ge(a, 1) : ge(b, 1), a_first ? da : db);
    h.by_clause(a_first ? ge(b, 1) : ge(a, 1), a_first ? ab : ba);
    h.decide(ge(c, 1));
    h.fail(abc);
    ConflictReplay r;
    const std::vector<Conflict> out = h.analyze(1, &r);
    REQUIRE(out.size() == 1);
    CHECK(same_clause(out[0], *forbid({a_first ? ge(a, 1) : ge(b, 1), ge(c, 1)})));
    CHECK_EQ(r.at_decision, 1);
    CHECK(clause_holds(out[0], points));
    Conflict bad = *forbid({ge(c, 1)});
    CHECK(!h.check(*abc, {1, 2}, bad));
    CHECK(!clause_holds(bad, points));
  }
  // Entries that name each other as reasons (no propagation writes them): the earlier one has nothing before it.
  for (const bool a_first : {true, false}) {
    Hand h({1, 1, 1, 1});
    h.trail.level = 1;
    h.by_clause(a_first ? ge(a, 1) : ge(b, 1), a_first ? ba : ab);
    h.by_clause(a_first ? ge(b, 1) : ge(a, 1), a_first ? ab : ba);
    h.decide(ge(c, 1));
    ConflictReplay r;
    Conflict s;
    REQUIRE(h.replay(*abc, r, s));
    CHECK(same_clause(s, *forbid({a_first ? ge(a, 1) : ge(b, 1), ge(c, 1)})));
    Conflict bad = *forbid({ge(c, 1)});
    CHECK(!h.check(*abc, {0, 1}, bad));
  }
}

// Through a column that is not in the clause, from a stored implication, and through literals dropped one after another.
TEST(conflict_replay_chain) {
  enum { a, b, c, e, x };
  const std::vector<double> ub = {1, 1, 1, 1, 5};
  const auto ae = forbid({ge(a, 1), le(e, 0)}), eb = forbid({ge(e, 1), le(b, 0)}, 7.0);
  const auto bx = forbid({ge(b, 1), le(x, 2)});
  Hand h(ub);
  h.decide(ge(a, 1));
  h.by_clause(ge(e, 1), ae);
  h.by_clause(ge(b, 1), eb);
  h.by_clause(ge(x, 3), bx);
  h.decide(ge(c, 1));
  const auto all = forbid({ge(a, 1), ge(b, 1), ge(c, 1), ge(x, 2)});
  ConflictReplay r;
  std::vector<int> steps;
  r.steps = &steps;
  Conflict s;
  REQUIRE(h.replay(*all, r, s));
  CHECK(same_clause(s, *forbid({ge(a, 1), ge(c, 1)}, 7.0)));
  CHECK_EQ(r.dropped, 2);
  CHECK(steps == (std::vector<int>{1, 2, 3}));
  // Without the step through e nothing is proved.
  Conflict t = s;
  CHECK(!h.check(*all, {2, 3}, t));

  // b = 0 gives x <= 1, and a = 0 gives b = 0.
  Hand k(ub);
  k.decide(le(a, 0));
  k.by_implication(le(b, 0), a, 0);
  k.by_implication(le(x, 1), b, 0);
  k.decide(ge(c, 1));
  ConflictReplay q;
  REQUIRE(k.replay(*forbid({le(a, 0), ge(c, 1), le(x, 2)}), q, s));
  CHECK(same_clause(s, *forbid({le(a, 0), ge(c, 1)})));
}

// Integer columns: the value the clause states counts, not the one the trail has.
TEST(conflict_replay_integer_values) {
  enum { x, y, z };
  const std::vector<double> ub = {5, 5, 1};
  const auto imp = forbid({ge(x, 3), ge(y, 3)});  // x >= 3 gives y <= 2
  const auto run = [&](const std::shared_ptr<Conflict>& c, ConflictReplay& r, Conflict& s) {
    Hand h(ub);
    h.decide(ge(x, 4));
    h.by_clause(le(y, 2), imp);
    h.decide(ge(z, 1));
    return h.replay(*c, r, s);
  };
  Conflict s;
  for (const double need : {2.0, 4.0}) {
    ConflictReplay r;
    REQUIRE(run(forbid({ge(x, 3), le(y, need), ge(z, 1)}), r, s));
    CHECK(same_clause(s, *forbid({ge(x, 3), ge(z, 1)})));
  }
  // The clause says x >= 2 only: y <= 2 does not follow, though x >= 4 on this trail; the point (2, 3, 1) shows it.
  const auto weak = forbid({ge(x, 2), le(y, 2), ge(z, 1)});
  ConflictReplay r;
  CHECK(!run(weak, r, s));
  CHECK_EQ(r.eligible, 1);
  CHECK_EQ(r.at_decision, 1);
  Hand h(ub);
  h.decide(ge(x, 4));
  h.by_clause(le(y, 2), imp);
  h.decide(ge(z, 1));
  Conflict bad = without(*weak, 1);
  CHECK(!h.check(*weak, {1}, bad));
  CHECK(!clause_holds(bad, points_of(ub, {0, 0, 0}, {imp, weak})));
}

// Rows, linear conflicts, decisions, continuous columns and values that are no integers justify nothing.
TEST(conflict_replay_unsupported) {
  enum { a, b, c };
  const auto abc = forbid({ge(a, 1), ge(b, 1), ge(c, 1)});
  const auto linear = std::make_shared<Conflict>();  // a - b <= 0
  linear->idx = {a, b}, linear->val = {1.0, -1.0};
  for (int kind = 0; kind < 6; ++kind) {
    Hand h({1, 1, 1});
    h.decide(ge(a, 1));
    if (kind == 0) h.by_row(ge(b, 1), 1);
    if (kind == 1) h.trail.push(b, false, 1.0, BoundTrail::kConflict, -1, linear.get(), 1);
    if (kind == 2) h.decide(ge(b, 1));
    if (kind == 3) h.by_clause(ge(b, 1), forbid({ge(a, 0.5), le(b, 0)}));
    if (kind == 4) h.trail.push(b, false, 1.0, BoundTrail::kConflict, -1, nullptr, 1);
    if (kind == 5) h.by_clause(ge(b, 1), forbid({ge(a, 1), le(b, 0)})), h.is_int[a] = 0;
    h.decide(ge(c, 1));
    ConflictReplay r;
    Conflict s;
    CHECK(!h.replay(*abc, r, s));
    CHECK_EQ(r.clauses, 1);
    CHECK_EQ(r.shrunk, 0);
    CHECK_EQ(r.eligible, kind == 3 || kind == 5 ? 1 : 0);
    CHECK_EQ(r.at_row, kind == 0 ? 1 : 0);
    CHECK_EQ(r.at_linear, kind == 1 ? 1 : 0);
    CHECK_EQ(r.at_other, kind >= 3 ? 1 : 0);
  }
  // A clause that does not give the entry's bound.
  Hand h({1, 3, 1});
  h.decide(ge(a, 1));
  h.by_clause(ge(b, 2), forbid({ge(a, 1), le(b, 0)}));
  h.decide(ge(c, 1));
  ConflictReplay r;
  Conflict s;
  CHECK(!h.replay(*forbid({ge(a, 1), ge(b, 2), ge(c, 1)}), r, s));
}

// The limit ends the reading within a reason: the clause is then the original or one that is proved, and never more
// entries are read than the limit says.
TEST(conflict_replay_limit) {
  const int n = 12;
  std::vector<double> ub(n + 2, 1.0);
  Hand h(ub);
  std::vector<Bound> lits = {ge(0, 1)}, before = {ge(0, 1)};
  std::vector<std::shared_ptr<Conflict>> given;
  h.decide(ge(0, 1));
  for (Index j = 1; j <= n; ++j) {  // columns 0 .. j - 1 together give column j
    std::vector<Bound> why = before;
    why.push_back(le(j, 0));
    given.push_back(forbid(why));
    h.by_clause(ge(j, 1), given.back());
    before.push_back(ge(j, 1)), lits.push_back(ge(j, 1));
  }
  h.decide(ge(n + 1, 1));
  lits.push_back(ge(n + 1, 1));
  given.push_back(forbid(lits));
  const Conflict& c = *given.back();
  const std::vector<Point> points = points_of(ub, std::vector<double>(ub.size(), 0.0), given);
  int partial = 0;
  size_t last = c.idx.size();
  for (long long limit = 0; limit <= 600; ++limit) {
    ConflictReplay r;
    r.limit = limit;
    Conflict s;
    const bool ok = h.replay(c, r, s);
    CHECK(r.entries <= limit);
    CHECK_EQ(r.rejected, 0);
    const size_t len = ok ? s.idx.size() : c.idx.size();
    CHECK(ok ? r.shrunk == 1 && len < c.idx.size() : r.stops == 1);
    CHECK(len <= last);  // a larger limit drops no fewer
    last = len;
    if (ok && len > 2) ++partial;
    if (ok) CHECK(clause_holds(s, points));
  }
  CHECK_EQ(last, size_t{2});
  CHECK(partial > 0);
}

namespace {

struct RandomStats {
  int failures = 0, shrunk = 0, dropped = 0, scoped = 0, bad = 0, differs = 0, unsorted = 0;
  int cut_off = 0;      // analyses that met the limit
  int dropped_bad = 0;  // one more literal dropped: forbids a feasible point
  int dropped_taken = 0;  // one more literal dropped and accepted by the check, although it forbids one below the cutoff
                          // that the check sets (it may accept: a later step can imply a literal that was kept)
  int scope_bad = 0;    // the original's cutoff kept: forbids a feasible point better than it
};

// Random systems of integer columns (binaries or a few values, also negative ones) with signed rows, one continuous
// column among them, and clauses that hold below a cutoff of their own; random dives with rows, clauses and stored
// implications; every failure analysed with and without shortening. Points: the integer parts of all feasible points
// with the best objective they have.
void random_dives(unsigned seed, int systems, RandomStats& st) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  for (int t = 0; t < systems; ++t) {
    const int ni = draw(5, 8), nr = draw(1, 3);
    const bool cont = draw(0, 1) != 0;
    const int n = ni + (cont ? 1 : 0);
    ModelBuilder mb;
    std::vector<int> cost;
    for (int j = 0; j < ni; ++j) {
      const int lo = draw(0, 3) == 0 ? -1 : 0, hi = draw(0, 2) == 0 ? lo + 2 : lo + 1;
      cost.push_back(draw(-5, 5));
      mb.add_col("i" + std::to_string(j), cost.back(), lo, hi, VarType::Integer);
    }
    if (cont) mb.add_col("y", 1.0, 0.0, 4.0);
    for (int i = 0; i < nr; ++i) {
      std::vector<std::pair<Index, double>> terms;
      double most = 0.0;
      for (int j = 0; j < n; ++j) {
        if (draw(0, 2) == 0) continue;
        const int a = draw(0, 1) ? draw(1, 5) : -draw(1, 5);
        terms.emplace_back(j, a);
        most += std::abs(a);
      }
      if (terms.empty()) continue;
      const Index row = mb.add_row("r" + std::to_string(i), -kInf, std::floor(most * draw(20, 70) / 100.0));
      for (const auto& [j, a] : terms) mb.add_coef(row, j, a);
    }
    const Model m = mb.build();
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    const SparseMatrix rows = p.A.transpose();
    std::vector<Point> points;
    std::vector<double> x(static_cast<size_t>(n), 0.0);
    for (int j = 0; j < ni; ++j) x[j] = p.col_lb[j];
    while (true) {
      double lo = 0.0, hi = 4.0, obj = 0.0;
      bool ok = true;
      for (Index i = 0; i < p.num_rows(); ++i) {
        double act = 0.0, g = 0.0;
        for (Index k = rows.begin(i); k < rows.end(i); ++k) {
          if (rows.index[k] < ni) act += rows.value[k] * x[rows.index[k]];
          else g = rows.value[k];
        }
        if (g > 0.0) hi = std::min(hi, (p.row_ub[i] - act) / g);
        else if (g < 0.0) lo = std::max(lo, (p.row_ub[i] - act) / g);
        else ok = ok && act <= p.row_ub[i];
      }
      for (int j = 0; j < ni; ++j) obj += cost[j] * x[j];
      if (ok && lo <= hi + 1e-9) points.push_back({x, obj + (cont ? lo : 0.0)});
      int j = 0;
      while (j < ni && x[j] == p.col_ub[j]) x[j] = p.col_lb[j], ++j;
      if (j == ni) break;
      x[j] += 1.0;
    }
    if (points.empty()) continue;

    BoundTrail trail;
    trail.init(n, 10000);
    ConflictPool pool(n, 400);
    DomainPropagator prop(p);
    // Clauses that hold below the best objective of the points they forbid: a few of any kind in every second system,
    // and those that say more in all.
    std::vector<double> objs;
    for (const Point& pt : points) objs.push_back(pt.obj);
    std::sort(objs.begin(), objs.end());
    for (int q = 0; q < 60; ++q) {
      std::vector<Bound> b;
      for (int j = 0; j < ni; ++j) {
        if (draw(0, ni) > 2) continue;
        const int v = draw(static_cast<int>(p.col_lb[j]), static_cast<int>(p.col_ub[j]) - 1);
        b.push_back(draw(0, 1) ? le(j, v) : ge(j, v + 1));
      }
      if (b.empty()) continue;
      auto c = forbid(b);
      for (const Point& pt : points) {
        if (c->violated_by(pt.x, 0.0)) c->cutoff = std::min(c->cutoff, pt.obj);
      }
      if (q < 14 ? t % 2 == 0 : c->cutoff > objs[objs.size() / 3]) pool.add(c, 0);
    }
    // Implications of 0-1 columns that hold at every point.
    std::vector<std::vector<Bound>> implied(2 * static_cast<size_t>(ni));
    for (int j = 0; j < ni; ++j) {
      for (int v = 0; v < 2 && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; ++v) {
        for (int k = 0; k < ni; ++k) {
          if (k == j) continue;
          double lo = kInf, hi = -kInf;
          for (const Point& pt : points) {
            if (pt.x[j] == v) lo = std::min(lo, pt.x[k]), hi = std::max(hi, pt.x[k]);
          }
          if (lo > hi) continue;
          if (lo > p.col_lb[k]) implied[2 * j + v].push_back(ge(k, lo));
          if (hi < p.col_ub[k]) implied[2 * j + v].push_back(le(k, hi));
        }
      }
    }

    for (int dive = 0; dive < 25; ++dive) {
      std::vector<double> lb = p.col_lb, ub = p.col_ub;
      trail.clear();
      prop.trail = &trail;
      bool ok = true;
      const auto propagate = [&](std::vector<Index> seeds) {
        for (int pass = 0; pass < 6 && ok && !seeds.empty(); ++pass) {
          std::vector<Index> tight;
          if (dive % 4 == 0) {  // else the rows only show in the points
            ok = prop.propagate(lb, ub, seeds, tight);
            if (!ok) return;
          }
          for (size_t q = 0; q < seeds.size() && ok; ++q) {
            const Index j = seeds[q];
            if (j >= ni || lb[j] != ub[j] || p.col_lb[j] != 0.0 || p.col_ub[j] != 1.0) continue;
            for (const Bound& b : implied[2 * static_cast<size_t>(j) + (lb[j] > 0.5 ? 1 : 0)]) {
              if (b.up ? ub[b.col] <= b.val : lb[b.col] >= b.val) continue;
              trail.push(b.col, b.up, b.val, BoundTrail::kImpl, 2 * j + (lb[j] > 0.5 ? 1 : 0), nullptr,
                         trail.bound_level(j, lb[j] < 0.5));
              (b.up ? ub : lb)[b.col] = b.val;
              tight.push_back(b.col);
              if (lb[b.col] > ub[b.col]) {
                trail.fail_crossing(b.col);
                ok = false;
                break;
              }
            }
          }
          if (!ok) return;
          seeds.insert(seeds.end(), tight.begin(), tight.end());
          std::vector<Index> next;
          ok = pool.propagate(p.is_int, p.col_lb, p.col_ub, lb, ub, seeds, next, dive, &trail);
          next.insert(next.end(), tight.begin(), tight.end());
          seeds = next;
        }
      };
      std::vector<Index> decided;
      for (int level = 0; level < 8 && ok; ++level) {
        std::vector<Index> free_cols;
        for (int j = 0; j < ni; ++j) {
          if (lb[j] < ub[j]) free_cols.push_back(j);
        }
        if (free_cols.empty()) break;
        const Index j = free_cols[rng() % free_cols.size()];
        const int v = draw(static_cast<int>(lb[j]), static_cast<int>(ub[j]) - 1);
        ++trail.level;
        const bool up = draw(0, 1) != 0;
        (up ? ub[j] : lb[j]) = up ? v : v + 1;
        trail.push(j, up, up ? v : v + 1, BoundTrail::kDecision);
        if (dive % 2) decided.push_back(j);  // as the search does with a node's path
        else propagate({j});
      }
      if (ok && !decided.empty()) propagate(decided);
      prop.trail = nullptr;
      if (ok) continue;
      ++st.failures;
      std::vector<Conflict> plain, out;
      analyze_propagation_conflict(trail, prop.rows(), prop.row_lb(), prop.row_ub(), p.is_int, p.col_lb, p.col_ub, 50,
                                   3, plain);
      ConflictReplay r;
      std::vector<int> steps;
      r.steps = &steps;
      const bool all = draw(0, 3) != 0;
      if (!all) r.limit = draw(0, 60);
      analyze_propagation_conflict(trail, prop.rows(), prop.row_lb(), prop.row_ub(), p.is_int, p.col_lb, p.col_ub, 50,
                                   3, out, false, nullptr, false, &r);
      st.differs += plain.size() != out.size() || r.entries > r.limit;
      st.cut_off += r.stops > 0;
      for (size_t k = 0; k < std::min(plain.size(), out.size()); ++k) {
        st.bad += !clause_holds(out[k], points) || !clause_holds(plain[k], points);
        if (k > 0 || !out[k].replayed) {
          st.differs += !same_clause(out[k], plain[k]);
          continue;
        }
        ++st.shrunk;
        st.dropped += static_cast<int>(plain[k].idx.size() - out[k].idx.size());
        st.scoped += out[k].cutoff < plain[k].cutoff;
        st.differs += out[k].idx.size() >= plain[k].idx.size() || out[k].cutoff > plain[k].cutoff;
        for (size_t l = 0; l < out[k].idx.size(); ++l) st.differs += !(l == 0 || out[k].idx[l - 1] <= out[k].idx[l]);
        Conflict wide = out[k];
        wide.cutoff = plain[k].cutoff;
        st.scope_bad += !clause_holds(wide, points);
        if (!all) continue;
        for (size_t l = 0; l < out[k].idx.size(); ++l) {
          Conflict less = without(out[k], l);
          st.dropped_bad += !clause_holds(less, points);
          long long entries = 0;
          st.dropped_taken += check_replay(trail, p.is_int, p.col_lb, p.col_ub, plain[k], steps, 2000, &entries, less) &&
                              !clause_holds(less, points);
        }
      }
      for (Conflict& c : out) pool.add(std::make_shared<Conflict>(std::move(c)), dive);
    }
  }
}

}  // namespace

TEST(conflict_replay_random_systems) {
  RandomStats st;
  random_dives(41, milp_test::sanitized_count(6000, 6), st);
  std::printf("  %d failures, %d clauses shortened by %d literals (%d with a smaller cutoff), %d analyses at the limit;"
              " invalid variants: %d wrong with one literal less (%d accepted), %d wrong with the wider cutoff\n",
              st.failures, st.shrunk, st.dropped, st.scoped, st.cut_off, st.dropped_bad, st.dropped_taken, st.scope_bad);
  CHECK_EQ(st.bad, 0);
  CHECK_EQ(st.differs, 0);
  const int many = milp_test::sanitized_count(100, 6);  // as the number of systems
  CHECK(st.shrunk > many);
  CHECK(st.scoped > 10);
  CHECK(st.cut_off > 10);
  // The enumeration sees what the proof and the cutoff are for.
  CHECK(st.dropped_bad > many);
  CHECK_EQ(st.dropped_taken, 0);
  CHECK(st.scope_bad > 0);
}

namespace {

// min c x, A x <= b, 0 <= x <= u, x integer, and one continuous column y in [0, 3] with cost 1 in some rows (as -y).
struct Tiny {
  int n = 0;
  std::vector<int> c, u, b, y;
  std::vector<std::vector<int>> a;
  std::vector<int> order;  // of the columns in the enumeration
};

// Sums of a few binaries x that are even or odd (sum x - 2 z = 0 or 1, z integer), and one row in which y makes up for
// what is missing: the relaxation says little, failures come from propagation.
Tiny tiny(unsigned seed) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Tiny t;
  const int nx = 34, sums = 22;
  t.n = nx + sums;
  for (int j = 0; j < t.n; ++j) t.c.push_back(j < nx ? draw(-9, 9) : 0), t.u.push_back(j < nx ? 1 : 2);
  const std::vector<int> none(static_cast<size_t>(t.n), 0);
  std::vector<int> hidden(static_cast<size_t>(nx));  // a point that keeps the sums feasible
  for (int& v : hidden) v = draw(0, 1);
  for (int i = 0; i < sums; ++i) {
    std::vector<int> row = none, neg = none;
    int odd = 0;
    for (int k = 0; k < 5; ++k) row[draw(0, nx - 1)] = 1;
    for (int j = 0; j < nx; ++j) odd ^= row[j] & hidden[j];
    row[nx + i] = -2;
    for (int j = 0; j < t.n; ++j) neg[j] = -row[j];
    t.a.push_back(row), t.b.push_back(odd), t.y.push_back(0);
    t.a.push_back(neg), t.b.push_back(-odd), t.y.push_back(0);
  }
  std::vector<int> row = none;
  for (int j = 0; j < nx; ++j) row[j] = draw(-3, 3);
  int at = 0;
  for (int j = 0; j < nx; ++j) at += row[j] * hidden[j];
  t.a.push_back(row), t.b.push_back(at - 1), t.y.push_back(1);
  std::vector<char> placed(static_cast<size_t>(sums), 0);
  for (int j = 0; j < nx; ++j) {  // each z as soon as its sum is known
    t.order.push_back(j);
    for (int i = 0; i < sums; ++i) {
      const std::vector<int>& s = t.a[2 * static_cast<size_t>(i)];
      if (placed[i] || std::any_of(s.begin() + j + 1, s.begin() + nx, [](int v) { return v != 0; })) continue;
      placed[i] = 1;
      t.order.push_back(nx + i);
    }
  }
  return t;
}

std::string lp_text(const Tiny& t) {
  const auto terms = [&](const std::vector<int>& v) {
    std::string s;
    for (int j = 0; j < t.n; ++j) {
      if (v[j]) s += (v[j] < 0 ? " - " : " + ") + std::to_string(std::abs(v[j])) + " x" + std::to_string(j);
    }
    return s;
  };
  std::string s = "Minimize\n obj:" + terms(t.c) + " + y\nSubject To\n";
  for (size_t i = 0; i < t.a.size(); ++i) {
    s += " r" + std::to_string(i) + ":" + terms(t.a[i]) + (t.y[i] ? " - y" : "") + " <= " + std::to_string(t.b[i]) + "\n";
  }
  s += "Bounds\n 0 <= y <= 3\n";
  for (int j = 0; j < t.n; ++j) s += " 0 <= x" + std::to_string(j) + " <= " + std::to_string(t.u[j]) + "\n";
  s += "General\n";
  for (int j = 0; j < t.n; ++j) s += " x" + std::to_string(j);
  return s + "\nEnd\n";
}

// The optimum by enumeration, column by column: a prefix ends where a row cannot hold any more or the objective cannot
// come below the best point's.
double enumerate(const Tiny& t) {
  const size_t m = t.a.size();
  std::vector<int> least(m, 0);  // each row's activity: the prefix's plus the least of the columns after it
  int rest = 0;                  // the same for the objective
  for (size_t i = 0; i < m; ++i) {
    for (int j = 0; j < t.n; ++j) least[i] += std::min(0, t.a[i][j]) * t.u[j];
  }
  for (int j = 0; j < t.n; ++j) rest += std::min(0, t.c[j]) * t.u[j];
  int best = 1000000;
  const auto walk = [&](const auto& self, int at, int obj) -> void {
    int y = 0;
    for (size_t i = 0; i < m; ++i) {
      const int over = least[i] - t.b[i];
      if (over > (t.y[i] ? 3 : 0)) return;
      if (t.y[i]) y = std::max(y, over);
    }
    if (obj + y >= best) return;
    if (at == t.n) {
      best = obj + y;
      return;
    }
    const int j = t.order[at];
    for (int v = 0; v <= t.u[j]; ++v) {
      const auto move = [&](int sign) {
        for (size_t i = 0; i < m; ++i) least[i] += sign * (t.a[i][j] * v - std::min(0, t.a[i][j]) * t.u[j]);
      };
      move(1);
      self(self, at + 1, obj + t.c[j] * v - std::min(0, t.c[j]) * t.u[j]);
      move(-1);
    }
  };
  walk(walk, 0, rest);
  return best;
}

struct Run {
  int threads = 1;
  bool det = true;
  double gap = 0.0;
  long long node_limit = -1;
  bool main_search = true;
  double cutoff = kInf;
};

MipResult search(const Tiny& t, const Run& how) {
  MipResult r;
  const Model m = read_lp_string(lp_text(t));
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return r;
  SolverParams p;
  p.verbosity = 0;
  p.threads = how.threads;
  p.deterministic = how.det;
  p.time_limit = 30.0;
  p.node_limit = how.node_limit;
  p.mip_rel_gap = how.gap;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SearchOptions opts;  // the tree alone: no cuts, no root heuristics
  opts.check_resident = false;
  opts.sub_mip_heuristics = how.main_search;
  opts.root_heuristics = false;
  opts.root_cuts = false;
  opts.cutoff = how.cutoff;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

}  // namespace

// The pool counts what the shortened clauses among its clauses do.
TEST(conflict_replay_uses_counted) {
  for (const bool shortened : {false, true}) {
    ConflictPool pool(3, 10);
    const auto c = forbid({ge(0, 1), ge(1, 1), ge(2, 1)});
    c->replayed = shortened;
    pool.add(c, 0);
    std::vector<double> lb = {1, 1, 0}, ub = {1, 1, 1};
    std::vector<Index> tight;
    CHECK(pool.propagate({1, 1, 1}, {0, 0, 0}, {1, 1, 1}, lb, ub, {0, 1}, tight, 1));
    CHECK_EQ(ub[2], 0.0);
    CHECK_EQ(pool.last_replayed_hits(), shortened ? 1 : 0);
    CHECK(pool.propagate({1, 1, 1}, {0, 0, 0}, {1, 1, 1}, lb, ub, {}, tight, 2));
    CHECK_EQ(pool.last_replayed_hits(), 0);
  }
}

// The enumerated optimum in both queue drivers, at three gaps, and with a cutoff from outside above the optimum and at
// it (nothing better exists); safe bounds and true points where the nodes are limited.
TEST(conflict_replay_search_enumeration) {
  milp_test::ScopedEnv env("MILP_CONFLICT_REPLAY", "2");
  const int models = milp_test::sanitized_count(8, 4);
  const long long given0 = conflict_replay_totals().clauses, shrunk0 = conflict_replay_totals().shrunk;
  const long long used0 = conflict_replay_totals().used;
  int bad = 0;
  for (int k = 0; k < models; ++k) {
    const Tiny t = tiny(300u + static_cast<unsigned>(k));
    const double want = enumerate(t);
    for (const Run& how : {Run{1, true}, Run{4, true}, Run{1, false}, Run{4, false}, Run{4, true, 1e-6},
                           Run{4, true, 0.01}, Run{1, true, 0.0, 0}, Run{1, true, 0.0, 1}, Run{4, true, 0.0, 1},
                           Run{1, true, 0.0, -1, true, want + 3.0}, Run{4, true, 0.0, -1, true, want}}) {
      const MipResult r = search(t, how);
      const double tol = 1e-6 + how.gap * std::abs(want);
      bool ok = r.bound <= want + tol;
      if (r.has_solution) ok = ok && r.objective >= want - 1e-6;
      if (how.cutoff == want) {
        ok = !r.has_solution;
      } else if (how.node_limit < 0 || r.status == Status::Optimal) {
        ok = ok && r.status == Status::Optimal && r.has_solution && r.objective <= want + tol;
      }
      if (ok) continue;
      ++bad;
      std::fprintf(stderr, "  model %d, %d threads%s, gap %g, node limit %lld: %s, objective %.17g, bound %.17g, want %g\n",
                   k, how.threads, how.det ? " deterministic" : "", how.gap, how.node_limit, to_string(r.status),
                   r.objective, r.bound, want);
    }
  }
  CHECK_EQ(bad, 0);
  std::printf("  %lld of %lld clauses shortened, used %lld times\n", conflict_replay_totals().shrunk - shrunk0,
              conflict_replay_totals().clauses - given0, conflict_replay_totals().used - used0);
  CHECK(conflict_replay_totals().shrunk > shrunk0);  // the models reach it
}

// The whole solver, with presolve, cuts and restarts.
TEST(conflict_replay_solve_enumeration) {
  milp_test::ScopedEnv env("MILP_CONFLICT_REPLAY", "2");
  int bad = 0;
  for (unsigned k = 0; k < static_cast<unsigned>(milp_test::sanitized_count(8, 4)); ++k) {
    const Tiny t = tiny(700 + k);
    SolverParams p;
    p.verbosity = 0;
    p.threads = k % 2 ? 4 : 1;
    p.deterministic = true;
    p.time_limit = 30.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(read_lp_string(lp_text(t)), p);
    bad += r.status != Status::Optimal || std::abs(r.objective - enumerate(t)) > 1e-6;
  }
  CHECK_EQ(bad, 0);
}

// Off, below the number of clauses it opens at, and in a sub-MIP nothing is shortened; the deterministic tree with it
// is the same every time.
TEST(conflict_replay_where) {
  const Tiny t = tiny(311);
  const Run det{4, true};
  Run sub = det;
  sub.main_search = false;
  const long long given0 = conflict_replay_totals().clauses;
  search(t, det);
  {
    milp_test::ScopedEnv env("MILP_CONFLICT_REPLAY", "0");
    search(t, det);
  }
  CHECK_EQ(conflict_replay_totals().clauses.load(), given0);
  milp_test::ScopedEnv env("MILP_CONFLICT_REPLAY", "2");
  search(t, sub);
  CHECK_EQ(conflict_replay_totals().clauses.load(), given0);
  const MipResult one = search(t, det);
  const long long given1 = conflict_replay_totals().clauses;
  CHECK(given1 > given0);
  const MipResult two = search(t, det);
  CHECK_EQ(conflict_replay_totals().clauses - given1, given1 - given0);
  CHECK_EQ(one.nodes, two.nodes);
  CHECK_EQ(one.lp_iterations, two.lp_iterations);
  CHECK_EQ(one.objective, two.objective);
  // From the 32nd clause of the search on: fewer are given than from the start.
  env.set("MILP_CONFLICT_REPLAY", "1");
  const long long given2 = conflict_replay_totals().clauses;
  search(t, det);
  CHECK(conflict_replay_totals().clauses - given2 < given1 - given0);
}
