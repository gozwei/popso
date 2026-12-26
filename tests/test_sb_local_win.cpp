// MILP_SB_LOCAL_WIN (sb_local_win.hpp, T-1069; off): an unprobed winner of strong branching held against the candidates
// measured at the node. The rule by itself: its fixture, ties, what is no measurement, numbers that overflow, and an
// oracle that tells the rule from near misses of it. In the search: the enumerated optima in both queue drivers, also
// with the closed children's bounds (MILP_SB_PROOF=2) and in searches stopped early; the count alone leaves the tree as
// it is; an objective constant moves nothing; sub-MIPs are left out.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/sb_local_win.hpp"
#include "milp/search/sb_proof.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// One pass: the candidates in its order, the winner, and the number of unreliable candidates.
struct Probe {
  size_t pos;
  double dn, up;
  bool exact;
};
struct Pass {
  std::vector<Probe> probes;
  size_t win = 0;
  bool reliable = false;
  double dn = 0.0, up = 0.0;
  size_t unreliable = 0;
  bool interrupted = false;
};

SbLocalWin::Choice run(SbLocalWin& lw, const Pass& p) {
  lw.clear();
  for (const Probe& q : p.probes) lw.add(q.pos, q.dn, q.up, q.exact);
  if (p.interrupted) lw.interrupted();
  return lw.choose(p.win, p.reliable, p.dn, p.up, p.unreliable);
}
SbLocalWin::Choice run(const Pass& p) {
  SbLocalWin lw;
  return run(lw, p);
}

// The specification's example: measured (1, 1) and (1, 2), the unprobed winner predicted at (100, 0.03).
Pass fixture() {
  Pass p;
  p.probes = {{0, 1.0, 1.0, true}, {1, 1.0, 2.0, true}};
  p.win = 2, p.dn = 100.0, p.up = 0.03, p.unreliable = 3;
  return p;
}

// The rule written a second time, and near misses of it, each wrong in one place.
enum class Slip {
  None,
  CapsReliable,    // a reliable winner is held against the pairs too
  LosesTies,       // an equal product replaces the winner
  LimitedCounts,   // gains at the iteration limit count as measurements
  LowerMedian,     // the lower of the two middle gains
  LastOfEqual,     // the last of equal measured products
  NoCap,           // the prediction as it is
  OnePair,         // one measured pair opens the gate
  AllProbed,       // the gate also opens when every unreliable candidate was probed
};
const Slip kSlips[] = {Slip::CapsReliable, Slip::LosesTies, Slip::LimitedCounts, Slip::LowerMedian,
                       Slip::LastOfEqual,  Slip::NoCap,     Slip::OnePair,       Slip::AllProbed};

size_t oracle(const Pass& p, Slip slip) {
  std::vector<double> dn, up;
  double best = 0.0;
  size_t at = p.win;
  for (const Probe& q : p.probes) {
    if (q.pos == p.win) return p.win;
    if (!q.exact && slip != Slip::LimitedCounts) continue;
    dn.push_back(q.dn), up.push_back(q.up);
    const double s = std::max(q.dn, 1e-6) * std::max(q.up, 1e-6);
    if (s > best || (slip == Slip::LastOfEqual && s == best)) best = s, at = q.pos;
  }
  if (dn.size() < (slip == Slip::OnePair ? 1u : 2u)) return p.win;
  if (p.unreliable + (slip == Slip::AllProbed ? 1u : 0u) <= p.probes.size()) return p.win;
  if ((p.reliable && slip != Slip::CapsReliable) || p.interrupted) return p.win;
  const auto cap = [&](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const double hi = v[v.size() / 2], lo = v[(v.size() - 1) / 2];
    return slip == Slip::NoCap ? kInf : 4.0 * (slip == Slip::LowerMedian ? lo : 0.5 * (lo + hi)) + 1e-6;
  };
  const double s = std::max(std::min(p.dn, cap(dn)), 1e-6) * std::max(std::min(p.up, cap(up)), 1e-6);
  return s < best || (slip == Slip::LosesTies && s == best) ? at : p.win;
}

// Gains from a short list, so that ties, floors and equal medians are common.
Pass random_pass(std::mt19937& rng) {
  static const double kGains[] = {0.0, 0.03, 0.25, 0.5, 1.0, 1.0, 2.0, 4.0, 100.0};
  const auto gain = [&] { return kGains[rng() % 9]; };
  Pass p;
  const size_t n = 2 + rng() % 7, probed = rng() % (n + 1);
  for (size_t i = 0; i < probed; ++i) p.probes.push_back({i, gain(), gain(), rng() % 4 != 0});
  p.win = rng() % 8 == 0 ? rng() % n : n - 1;
  p.reliable = rng() % 4 == 0;
  p.unreliable = probed + rng() % 3;
  p.interrupted = rng() % 16 == 0;
  p.dn = gain(), p.up = gain();
  return p;
}

// min c x, A x <= b, x binary, in kBlocks blocks of kCols columns and kRows rows that share nothing, so that a node has
// more fractional columns than probes and the optimum is the sum of the blocks'. The costs of the first kHeavy blocks are
// 100 times the others': their gains are what the columns without a history of their own are predicted by.
constexpr int kBlocks = 9, kHeavy = 4, kCols = 6, kRows = 6;
struct Tiny {
  int n = kBlocks * kCols, m = kBlocks * kRows;
  std::vector<int> c, b;
  std::vector<std::vector<int>> a;
};

Tiny tiny(unsigned seed) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Tiny t;
  for (int j = 0; j < t.n; ++j) t.c.push_back(-draw(5, 60) * (j < kHeavy * kCols ? 100 : 1));
  for (int i = 0; i < t.m; ++i) {
    std::vector<int> row(static_cast<size_t>(t.n), 0);
    int most = 0;
    for (int j = 0; j < kCols; ++j) {
      const int v = draw(0, 2) == 0 ? 0 : draw(1, 40);
      row[static_cast<size_t>(i / kRows * kCols + j)] = v, most += v;
    }
    t.a.push_back(row);
    t.b.push_back(most * draw(40, 60) / 100);
  }
  return t;
}

std::string lp_text(const Tiny& t) {
  const auto terms = [&](const std::vector<int>& v) {
    std::string s;
    for (int j = 0; j < t.n; ++j) {
      s += (v[j] < 0 ? " - " : " + ") + std::to_string(std::abs(v[j])) + " x" + std::to_string(j);
    }
    return s;
  };
  std::string s = "Minimize\n obj:" + terms(t.c) + "\nSubject To\n";
  for (int i = 0; i < t.m; ++i) s += " r" + std::to_string(i) + ":" + terms(t.a[i]) + " <= " + std::to_string(t.b[i]) + "\n";
  s += "Binary\n";
  for (int j = 0; j < t.n; ++j) s += " x" + std::to_string(j);
  return s + "\nEnd\n";
}

// The optimum: every point of every block.
int enumerate(const Tiny& t) {
  int sum = 0;
  for (int b = 0; b < kBlocks; ++b) {
    int best = 0;  // the zero point holds
    for (unsigned x = 1; x < (1u << kCols); ++x) {
      const auto dot = [&](const std::vector<int>& v) {
        int s = 0;
        for (int j = 0; j < kCols; ++j) s += ((x >> j) & 1u) != 0 ? v[static_cast<size_t>(b * kCols + j)] : 0;
        return s;
      };
      bool ok = true;
      for (int i = b * kRows; i < (b + 1) * kRows; ++i) ok = ok && dot(t.a[i]) <= t.b[i];
      if (ok) best = std::min(best, dot(t.c));
    }
    sum += best;
  }
  return sum;
}

struct Run {
  int threads = 1;
  bool det = true;
  long long node_limit = -1;
  double offset = 0.0;
  bool sub = false;    // as a sub-MIP
  bool exact = false;  // no gap tolerance: the relative one moves with an objective constant, switch or not
};

MipResult solve(const Tiny& t, const Run& run) {
  MipResult r;
  const Model m = read_lp_string(lp_text(t));
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return r;
  q.offset += run.offset;
  SolverParams p;
  p.verbosity = 0;
  p.threads = run.threads;
  p.deterministic = run.det;
  p.time_limit = 30.0;
  p.node_limit = run.node_limit;
  if (run.exact) p.mip_rel_gap = p.mip_abs_gap = 0.0;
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
  for (int k = 1; k < kSbWinKinds; ++k) s += sb_local_win_totals().what[k].load();
  return s;
}

bool same_tree(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations && a.x == b.x;
}

}  // namespace

// The raw product 3 wins, the capped one of about 0.12 loses to the measured 2; a reliable winner stays.
TEST(sb_local_win_fixture) {
  Pass p = fixture();
  CHECK(p.dn * p.up > 2.0);
  SbLocalWin::Choice c = run(p);
  CHECK(c.what == SbWin::Changed);
  CHECK_EQ(c.pos, size_t{1});
  p.reliable = true;
  c = run(p);
  CHECK(c.what == SbWin::Reliable);
  CHECK_EQ(c.pos, size_t{2});
}

// Only a strict loss replaces the winner, and of equal measured products the first is taken.
TEST(sb_local_win_ties) {
  Pass p = fixture();
  p.dn = 1.0, p.up = 2.0;  // below both caps: the product is 2, the best measured one
  CHECK(run(p).what == SbWin::Kept);
  p.up = std::nextafter(2.0, 0.0);
  CHECK(run(p).what == SbWin::Changed);
  p = fixture();
  p.probes = {{0, 1.0, 2.0, true}, {1, 2.0, 1.0, true}};
  CHECK_EQ(run(p).pos, size_t{0});
  p.probes = {{4, 2.0, 1.0, true}, {3, 1.0, 2.0, true}};  // by the pass's order, not by position
  CHECK_EQ(run(p).pos, size_t{4});
  p.probes = {{0, 0.0, 0.0, true}, {1, 0.0, 0.0, true}};  // everything at the floor: 1e-6 against caps of 1e-6
  CHECK(run(p).what == SbWin::Kept);
}

// What the gate needs, and what is no measurement.
TEST(sb_local_win_gate) {
  Pass p = fixture();
  p.unreliable = 2;  // every unreliable candidate was probed
  CHECK(run(p).what == SbWin::Shut);
  p = fixture();
  p.win = 1;  // the winner was probed (a closed child ends the pass this way)
  CHECK(run(p).what == SbWin::Shut);
  p = fixture();
  p.probes[0].exact = false;  // one pair is left
  CHECK(run(p).what == SbWin::Shut);
  // A finite gain at the iteration limit: a probe, but in neither the medians nor the choice.
  p = fixture();
  p.probes.push_back({3, 50.0, 50.0, false});
  p.unreliable = 4;
  CHECK_EQ(run(p).pos, size_t{1});
  p.unreliable = 3;
  CHECK(run(p).what == SbWin::Shut);
  // One side interrupted: the pass is left as it is.
  p = fixture();
  p.probes.push_back({3, 0.0, 1.0, false});
  p.unreliable = 4;
  p.interrupted = true;
  CHECK(run(p).what == SbWin::Interrupted);
  CHECK_EQ(run(p).pos, p.win);
}

// Gains, caps and products that are not finite leave the winner.
TEST(sb_local_win_numbers) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto kept = [](const Pass& p) {
    const SbLocalWin::Choice c = run(p);
    return c.what == SbWin::Numbers && c.pos == p.win;
  };
  for (const double bad : {nan, kInf}) {
    for (int k = 0; k < 4; ++k) {
      Pass p = fixture();
      (k == 0 ? p.dn : k == 1 ? p.up : k == 2 ? p.probes[0].dn : p.probes[1].up) = bad;
      CHECK(kept(p));
    }
  }
  Pass p = fixture();
  p.probes[0].dn = p.probes[0].up = 1e200;  // the product overflows
  CHECK(kept(p));
  p = fixture();
  p.probes[0].dn = p.probes[1].dn = 1e308;  // four times the median does
  p.probes[0].up = p.probes[1].up = 0.5;
  CHECK(kept(p));
}

// A second pass over a node sees nothing of the first.
TEST(sb_local_win_passes) {
  SbLocalWin lw;
  Pass first = fixture();
  first.interrupted = true;
  CHECK(run(lw, first).what == SbWin::Interrupted);
  CHECK(run(lw, fixture()).what == SbWin::Changed);
  Pass none = fixture();
  none.probes.clear();
  CHECK(run(lw, none).what == SbWin::Shut);
  CHECK_EQ(lw.probes() + lw.pairs(), size_t{0});
}

// The rule is the oracle's on every pass; each near miss is told from it.
TEST(sb_local_win_oracle_and_slips) {
  std::mt19937 rng(1069);
  int wrong = 0, changed = 0;
  std::vector<int> caught(std::size(kSlips), 0);
  for (int k = 0; k < 20000; ++k) {
    const Pass p = random_pass(rng);
    const size_t want = oracle(p, Slip::None);
    const SbLocalWin::Choice c = run(p);
    wrong += c.pos != want || (c.what == SbWin::Changed) != (want != p.win);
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
TEST(sb_local_win_enumeration) {
  milp_test::ScopedEnv on("MILP_SB_LOCAL_WIN", "1"), proof("MILP_SB_PROOF", "2");
  const int models = milp_test::sanitized_count(30, 3);
  const long long changed0 = sb_local_win_totals().of(SbWin::Changed), given0 = sb_proof_totals().given;
  int bad = 0;
  for (int k = 0; k < models; ++k) {
    const Tiny t = tiny(3000u + static_cast<unsigned>(k));
    const int want = enumerate(t);
    for (const Mode& mode : kModes) {
      for (const long long limit : {-1LL, 0LL, 1LL, 9LL}) {
        Run how;
        how.threads = mode.threads, how.det = mode.det, how.node_limit = limit;
        // To the end at gap 0: the default 1e-4 of an optimum of -36203 lets a search with several threads stop at -36201.
        how.exact = limit < 0;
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
  CHECK(sb_local_win_totals().of(SbWin::Changed) > changed0);  // the models reach the rule
  CHECK(sb_proof_totals().given > given0);                     // and closed children beside it
}

// Off by default; the count alone sees the branchings and leaves the deterministic tree, its probes' LP iterations
// included; the switch on takes other trees; an objective constant changes nothing; a sub-MIP is left out.
TEST(sb_local_win_trees) {
  milp_test::ScopedEnv env("MILP_SB_LOCAL_WIN", nullptr);
  const int models = milp_test::sanitized_count(20, 4);
  int count_differs = 0, on_differs = 0, offset_differs = 0, sub_differs = 0;
  long long seen = 0, left = 0;
  for (int k = 0; k < models; ++k) {
    const Tiny t = tiny(3000u + static_cast<unsigned>(k));
    Run how, sub, shifted;
    how.threads = shifted.threads = 2, how.exact = shifted.exact = true, sub.sub = true, shifted.offset = 1048576.0;
    env.set("MILP_SB_LOCAL_WIN", nullptr);
    const long long acted0 = acted();
    const MipResult off = solve(t, how), sub_off = solve(t, sub);
    CHECK_EQ(acted() - acted0, 0LL);
    env.set("MILP_SB_LOCAL_WIN", "2");
    const long long changed0 = sb_local_win_totals().of(SbWin::Changed);
    const long long left0 = sb_local_win_totals().of(SbWin::Reliable);
    count_differs += !same_tree(off, solve(t, how));
    seen += sb_local_win_totals().of(SbWin::Changed) - changed0;
    left += sb_local_win_totals().of(SbWin::Reliable) - left0;
    env.set("MILP_SB_LOCAL_WIN", "1");
    const MipResult on = solve(t, how);
    on_differs += !same_tree(off, on);
    offset_differs += !same_tree(on, solve(t, shifted));
    const long long acted1 = acted();
    sub_differs += !same_tree(sub_off, solve(t, sub));
    CHECK_EQ(acted() - acted1, 0LL);
  }
  CHECK_EQ(count_differs, 0);
  CHECK_EQ(offset_differs, 0);
  CHECK_EQ(sub_differs, 0);
  CHECK(seen > 0);
  CHECK(left > 0);  // reliable winners behind an open gate: none, were a node judged by the probes of the nodes before it
  CHECK(on_differs > 0);
}
