// MILP_SB_CHILD_TIE (sb_child_tie.hpp, T-1077; off): strong branching's zero-gain ties decided by how many of the node's
// fractional columns the two child points leave fractional. The rule by itself: its fixture, equal counts, what is no
// measurement, uncounted lists, repeated passes, and an oracle that tells the rule from near misses of it. In the search:
// the enumerated optima in both queue drivers, also with the closed children's bounds (MILP_SB_PROOF=2) and in searches
// stopped early; the count alone leaves the tree as it is; sub-MIPs are left out.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/sb_child_tie.hpp"
#include "milp/search/sb_proof.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// One probed candidate of a pass.
struct Probe {
  size_t pos;
  double dn = 0.0, up = 0.0;
  bool ex_dn = true, ex_up = true;
  SbChildCount down, high;
};
struct Pass {
  std::vector<Probe> probes;
  size_t win = 0;
  bool interrupted = false;
};

Probe tied(size_t pos, int down, int high) {
  Probe p;
  p.pos = pos, p.down.left = down, p.high.left = high;
  return p;
}

SbChildTie::Choice run(SbChildTie& ct, const Pass& p) {
  ct.clear();
  for (const Probe& q : p.probes) ct.add(q.pos, q.dn, q.up, q.ex_dn, q.ex_up, q.down, q.high);
  if (p.interrupted) ct.interrupted();
  return ct.choose(p.win);
}
SbChildTie::Choice run(const Pass& p) {
  SbChildTie ct;
  return run(ct, p);
}

// The specification's example: tied gains, counts (5, 1) for the winner and (3, 3) for the other candidate.
Pass fixture() {
  Pass p;
  p.probes = {tied(0, 5, 1), tied(1, 3, 3)};
  return p;
}

// The rule written a second time, and near misses of it, each wrong in one place.
enum class Slip {
  None,
  BestChild,      // the child that leaves fewer decides
  Sum,            // the two children's sum decides
  TakesEven,      // an equal count replaces the winner
  LastOfEqual,    // the last of the equal counts
  LimitedCounts,  // gains at the iteration limit count as measurements
  OneSide,        // one side at the floor makes a tie
  AnyWinner,      // a winner that is not at the floor is replaced too
  ZeroForLong,    // an uncounted list reads as no fractional column
};
const Slip kSlips[] = {Slip::BestChild,     Slip::Sum,     Slip::TakesEven, Slip::LastOfEqual,
                       Slip::LimitedCounts, Slip::OneSide, Slip::AnyWinner, Slip::ZeroForLong};

size_t oracle(const Pass& p, Slip slip) {
  if (p.interrupted) return p.win;
  const auto floor_side = [&](double g, bool exact) { return g <= 1e-6 && (exact || slip == Slip::LimitedCounts); };
  const auto tie = [&](const Probe& q) {
    const bool d = floor_side(q.dn, q.ex_dn), u = floor_side(q.up, q.ex_up);
    return slip == Slip::OneSide ? d || u : d && u;
  };
  const auto value = [&](const Probe& q) {
    const int d = q.down.left, u = q.high.left;
    if (slip == Slip::BestChild) return std::min(d, u);
    return slip == Slip::Sum ? d + u : std::max(d, u);
  };
  int most = std::numeric_limits<int>::max();
  size_t at = p.win;
  bool winner = slip == Slip::AnyWinner;
  for (const Probe& q : p.probes) {
    if (!tie(q)) continue;
    if ((q.down.left < 0 || q.high.left < 0) && slip != Slip::ZeroForLong) return p.win;
    if (q.pos == p.win) winner = true, most = value(q);
  }
  if (!winner) return p.win;
  for (const Probe& q : p.probes) {
    if (!tie(q) || q.pos == p.win) continue;
    const int v = value(q);
    if (v < most || (v == most && (slip == Slip::TakesEven || (slip == Slip::LastOfEqual && at != p.win)))) most = v, at = q.pos;
  }
  return at;
}

// Few different counts and gains, so that ties, equal counts and candidates off the floor are common.
Pass random_pass(std::mt19937& rng) {
  static const double kGains[] = {0.0, 0.0, 0.0, 0.0, 1e-9, 1e-6, 2e-6, 1.0};
  Pass p;
  const size_t n = 1 + rng() % 6;
  const unsigned uncounted = rng() % 4;  // 0: no side of the pass is counted, 1: some are not, else all are
  const auto count = [&] { return uncounted == 0 || (uncounted == 1 && rng() % 8 == 0) ? -1 : static_cast<int>(rng() % 5); };
  for (size_t i = 0; i < n; ++i) {
    const int down = count(), high = count();
    Probe q = tied(i, down, high);
    q.dn = kGains[rng() % 8], q.up = kGains[rng() % 8];
    q.ex_dn = rng() % 8 != 0, q.ex_up = rng() % 8 != 0;
    p.probes.push_back(q);
  }
  p.win = rng() % 8 == 0 ? n : rng() % n;  // n: a winner that was not probed
  p.interrupted = rng() % 16 == 0;
  return p;
}

// min w y, a x + y = b, x binary, 0 <= y <= kMiss: kBlocks blocks of kRows rows over the same kCols columns, which share
// nothing. The columns of x cost nothing, so a node's point moves between them at no cost and both children of most
// candidates keep the objective; branching on a column of one row may settle the other row's.
constexpr int kBlocks = 3, kRows = 2, kCols = 9, kMiss = 20;
struct Block {
  int a[kRows][kCols], b[kRows], w[kRows];
};
struct Tiny {
  std::vector<Block> blocks;
  int optimum = 0;  // over every point of every block
};

// The block's optimum by enumeration; -1: no point.
int enumerate(const Block& k) {
  int best = -1;
  for (unsigned x = 0; x < (1u << kCols); ++x) {
    int cost = 0;
    for (int i = 0; i < kRows && cost >= 0; ++i) {
      int y = k.b[i];
      for (int j = 0; j < kCols; ++j) y -= ((x >> j) & 1u) != 0 ? k.a[i][j] : 0;
      cost = y < 0 || y > kMiss ? -1 : cost + k.w[i] * y;
    }
    if (cost >= 0 && (best < 0 || cost < best)) best = cost;
  }
  return best;
}

Tiny tiny(unsigned seed) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Tiny t;
  while (static_cast<int>(t.blocks.size()) < kBlocks) {
    Block k;
    for (int i = 0; i < kRows; ++i) {
      int sum = 0;
      for (int j = 0; j < kCols; ++j) k.a[i][j] = draw(20, 90), sum += k.a[i][j];
      k.b[i] = sum * draw(35, 65) / 100;
      k.w[i] = draw(1, 5);
    }
    const int best = enumerate(k);
    if (best < 0) continue;
    t.blocks.push_back(k);
    t.optimum += best;
  }
  return t;
}

std::string lp_text(const Tiny& t) {
  std::string obj = "Minimize\n obj:", rows = "\nSubject To\n", bounds = "Bounds\n", names = "Binary\n";
  for (size_t b = 0; b < t.blocks.size(); ++b) {
    const Block& k = t.blocks[b];
    const std::string s = std::to_string(b) + "_";
    for (int i = 0; i < kRows; ++i) {
      const std::string y = "y" + s + std::to_string(i);
      obj += " + " + std::to_string(k.w[i]) + " " + y;
      rows += " r" + s + std::to_string(i) + ":";
      for (int j = 0; j < kCols; ++j) rows += " + " + std::to_string(k.a[i][j]) + " x" + s + std::to_string(j);
      rows += " + " + y + " = " + std::to_string(k.b[i]) + "\n";
      bounds += " 0 <= " + y + " <= " + std::to_string(kMiss) + "\n";
    }
    for (int j = 0; j < kCols; ++j) names += " x" + s + std::to_string(j);
  }
  return obj + rows + bounds + names + "\nEnd\n";
}

struct Run {
  int threads = 1;
  bool det = true;
  long long node_limit = -1;
  bool sub = false;  // as a sub-MIP
};

MipResult solve(const Tiny& t, const Run& run) {
  MipResult r;
  const Model m = read_lp_string(lp_text(t));
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return r;
  SolverParams p;
  p.verbosity = 0;
  p.threads = run.threads;
  p.deterministic = run.det;
  p.time_limit = 30.0;
  p.node_limit = run.node_limit;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SearchOptions opts;  // the main search's tree: no cuts, no root heuristics
  opts.check_resident = false;
  opts.sub_mip_heuristics = !run.sub;
  opts.feasibility_jump = false;
  opts.root_heuristics = false;
  opts.root_cuts = false;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

struct Mode {
  int threads;
  bool det;
};
const Mode kModes[] = {{1, true}, {4, true}, {1, false}, {4, false}};

long long acted() {
  long long s = 0;
  for (int k = 1; k < kSbTieKinds; ++k) s += sb_child_tie_totals().what[k].load();
  return s;
}

bool same_tree(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations && a.x == b.x;
}

}  // namespace

// The winner's worse child leaves 5 columns, the other candidate's 3; with (3, 2) against (3, 3) the winner stays.
TEST(sb_child_tie_fixture) {
  SbChildTie::Choice c = run(fixture());
  CHECK(c.what == SbTie::Changed);
  CHECK_EQ(c.pos, size_t{1});
  Pass p;
  p.probes = {tied(0, 3, 2), tied(1, 3, 3)};
  c = run(p);
  CHECK(c.what == SbTie::Even);
  CHECK_EQ(c.pos, size_t{0});
  p.win = 1;  // from the other end too
  CHECK_EQ(run(p).pos, size_t{1});
}

// Among equal counts the first of the pass's order is taken, whatever its position; a winner with the fewest stays.
TEST(sb_child_tie_order) {
  Pass p;
  p.probes = {tied(4, 5, 5), tied(7, 2, 3), tied(2, 3, 1), tied(1, 4, 4)};
  p.win = 4;
  CHECK_EQ(run(p).pos, size_t{7});
  p.win = 2;
  CHECK(run(p).what == SbTie::Kept);
  CHECK_EQ(run(p).pos, size_t{2});
}

// What makes a tie, and what is no measurement.
TEST(sb_child_tie_gate) {
  const auto none = [](const Pass& p) {
    const SbChildTie::Choice c = run(p);
    return c.what == SbTie::None && c.pos == p.win;
  };
  Pass p = fixture();
  p.win = 2;  // the winner was not probed
  CHECK(none(p));
  p = fixture();
  p.probes.pop_back();  // no other candidate
  CHECK(none(p));
  for (size_t who = 0; who < 2; ++who) {
    p = fixture();
    p.probes[who].ex_up = false;  // a zero gain at the iteration limit
    CHECK(none(p));
    p = fixture();
    p.probes[who].dn = 2e-6;  // one side above the floor
    CHECK(none(p));
    p = fixture();
    p.probes[who].up = kInf;  // a closed child
    CHECK(none(p));
    p = fixture();
    p.probes[who].dn = std::numeric_limits<double>::quiet_NaN();
    CHECK(none(p));
  }
  p = fixture();
  p.probes[1].dn = 1e-6;  // the floor itself: the score is the winner's
  CHECK(run(p).what == SbTie::Changed);
  // Uncounted (a list above kMaxList), or a pass with a probe the clock stopped.
  p = fixture();
  for (Probe& q : p.probes) q.down.left = q.high.left = -1;
  CHECK(run(p).what == SbTie::Long);
  CHECK_EQ(run(p).pos, p.win);
  p = fixture();
  p.interrupted = true;
  CHECK(run(p).what == SbTie::Interrupted);
  CHECK_EQ(run(p).pos, p.win);
}

// A column fractional in a child only is no part of the choice; the full counts say when it would have turned it.
TEST(sb_child_tie_new_columns) {
  Pass p = fixture();
  for (Probe& q : p.probes) q.down.full = q.down.left, q.high.full = q.high.left;
  CHECK(!run(p).reversed);
  p.probes[1].high.full = 5;  // two new columns: even
  CHECK(!run(p).reversed);
  p.probes[1].high.full = 6;
  const SbChildTie::Choice c = run(p);
  CHECK(c.what == SbTie::Changed && c.reversed);
  CHECK_EQ(c.pos, size_t{1});
}

// A second pass over a node (a restart of the selection) sees nothing of the first.
TEST(sb_child_tie_passes) {
  SbChildTie ct;
  Pass first = fixture();
  first.interrupted = true;
  CHECK(run(ct, first).what == SbTie::Interrupted);
  CHECK(run(ct, fixture()).what == SbTie::Changed);
  Pass one = fixture();
  one.probes.pop_back();
  CHECK(run(ct, one).what == SbTie::None);
  CHECK_EQ(ct.ties(), size_t{1});
}

// The rule is the oracle's on every pass; each near miss is told from it.
TEST(sb_child_tie_oracle_and_slips) {
  std::mt19937 rng(1077);
  int wrong = 0, changed = 0;
  std::vector<int> caught(std::size(kSlips), 0);
  for (int k = 0; k < 20000; ++k) {
    const Pass p = random_pass(rng);
    const size_t want = oracle(p, Slip::None);
    const SbChildTie::Choice c = run(p);
    wrong += c.pos != want || (c.what == SbTie::Changed) != (want != p.win);
    changed += want != p.win;
    for (size_t s = 0; s < std::size(kSlips); ++s) caught[s] += oracle(p, kSlips[s]) != want;
  }
  CHECK_EQ(wrong, 0);
  CHECK(changed > 100);
  for (size_t s = 0; s < caught.size(); ++s) {
    if (!CHECK(caught[s] > 0)) std::fprintf(stderr, "  slip %zu is not told from the rule\n", s);
  }
}

// The enumerated optima with the switch on, in both drivers, with the closed children's bounds; stopped after few
// nodes, the bound and the point still hold.
TEST(sb_child_tie_enumeration) {
  milp_test::ScopedEnv on("MILP_SB_CHILD_TIE", "1"), proof("MILP_SB_PROOF", "2");
  const int models = milp_test::sanitized_count(30, 3);
  const long long changed0 = sb_child_tie_totals().of(SbTie::Changed), given0 = sb_proof_totals().given;
  int bad = 0;
  for (int k = 0; k < models; ++k) {
    const Tiny t = tiny(5000u + static_cast<unsigned>(k));
    const int want = t.optimum;
    for (const Mode& mode : kModes) {
      for (const long long limit : {-1LL, 0LL, 1LL, 9LL}) {
        Run how;
        how.threads = mode.threads, how.det = mode.det, how.node_limit = limit;
        const MipResult r = solve(t, how);
        bool ok = r.bound <= want + 1e-6 && (!r.has_solution || r.objective >= want - 1e-6);
        if (limit < 0) ok = ok && r.status == Status::Optimal && r.has_solution && std::abs(r.objective - want) <= 1e-6;
        if (ok) continue;
        ++bad;
        std::fprintf(stderr, "  model %d, %d threads%s, node limit %lld: %s, objective %.17g, bound %.17g, want %d\n", k,
                     mode.threads, mode.det ? " deterministic" : "", limit, to_string(r.status), r.objective, r.bound,
                     want);
      }
    }
  }
  CHECK_EQ(bad, 0);
  CHECK(sb_child_tie_totals().of(SbTie::Changed) > changed0);  // the models reach the rule
  CHECK(sb_proof_totals().given > given0);                     // and closed children beside it
}

// Off by default; the count alone sees the branchings and leaves the deterministic tree, its probes' LP iterations
// included; the switch on takes other trees; a sub-MIP is left out.
TEST(sb_child_tie_trees) {
  milp_test::ScopedEnv env("MILP_SB_CHILD_TIE", nullptr);
  const int models = milp_test::sanitized_count(20, 4);
  int count_differs = 0, on_differs = 0, sub_differs = 0;
  long long seen = 0;
  for (int k = 0; k < models; ++k) {
    const Tiny t = tiny(5000u + static_cast<unsigned>(k));
    Run how, sub;
    how.threads = 2, sub.sub = true;
    env.set("MILP_SB_CHILD_TIE", nullptr);
    const long long acted0 = acted();
    const MipResult off = solve(t, how), sub_off = solve(t, sub);
    CHECK_EQ(acted() - acted0, 0LL);
    env.set("MILP_SB_CHILD_TIE", "2");
    const long long changed0 = sb_child_tie_totals().of(SbTie::Changed);
    count_differs += !same_tree(off, solve(t, how));
    seen += sb_child_tie_totals().of(SbTie::Changed) - changed0;
    env.set("MILP_SB_CHILD_TIE", "1");
    on_differs += !same_tree(off, solve(t, how));
    const long long acted1 = acted();
    sub_differs += !same_tree(sub_off, solve(t, sub));
    CHECK_EQ(acted() - acted1, 0LL);
  }
  CHECK_EQ(count_differs, 0);
  CHECK_EQ(sub_differs, 0);
  CHECK(seen > 0);
  CHECK(on_differs > 0);
}
