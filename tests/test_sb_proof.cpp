// MILP_SB_PROOF (sb_proof.hpp, T-1044; 2 by default): the children strong branching has closed, followed through the tree.
// Counting (1) changes nothing: the answers of small integer models are the enumerated optima in both queue drivers, the
// deterministic tree is the one without it, and no followed child ends against its probe. Handing the proof on (2) gives
// the closed child the probe's cutoff as its bound: the answers stay the enumerated ones, also below a cutoff from
// outside, with rows of the nodes' own, and in searches stopped early; a closure that does not fit gives no bound.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/node_store.hpp"
#include "milp/search/sb_proof.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// min c x, A x <= b, 0 <= x <= u, x integer; every number a small integer. With q: also sum q_j x_j^2 <= qb, q > 0.
struct Tiny {
  int n = 0, m = 0;
  std::vector<int> c, u, b, q;
  int qb = 0;
  std::vector<std::vector<int>> a;
};

Tiny tiny(unsigned seed, int n = 9, int m = 4) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Tiny t;
  t.n = n, t.m = m;
  for (int j = 0; j < t.n; ++j) t.c.push_back(-draw(5, 40)), t.u.push_back(draw(1, 2));
  for (int i = 0; i < t.m; ++i) {
    std::vector<int> row;
    int most = 0;
    for (int j = 0; j < t.n; ++j) row.push_back(draw(-4, 30)), most += std::max(0, row.back()) * t.u[j];
    t.a.push_back(row);
    t.b.push_back(most * draw(30, 55) / 100);
  }
  return t;
}

Tiny tiny_quadratic(unsigned seed) {
  Tiny t = tiny(seed);
  int most = 0;
  for (int j = 0; j < t.n; ++j) {
    t.q.push_back(1 + static_cast<int>((seed + 7u * static_cast<unsigned>(j)) % 9u));
    most += t.q[j] * t.u[j] * t.u[j];
  }
  t.qb = most * 2 / 5;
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
  if (!t.q.empty()) {
    s += " q: [";
    for (int j = 0; j < t.n; ++j) s += " + " + std::to_string(t.q[j]) + " x" + std::to_string(j) + " ^ 2";
    s += " ] <= " + std::to_string(t.qb) + "\n";
  }
  s += "Bounds\n";
  for (int j = 0; j < t.n; ++j) s += " 0 <= x" + std::to_string(j) + " <= " + std::to_string(t.u[j]) + "\n";
  s += "General\n";
  for (int j = 0; j < t.n; ++j) s += " x" + std::to_string(j);
  return s + "\nEnd\n";
}

// The optimum by complete enumeration.
int enumerate(const Tiny& t) {
  std::vector<int> x(t.n, 0);
  int best = 1 << 30;
  while (true) {
    bool ok = true;
    for (int i = 0; ok && i < t.m; ++i) {
      int s = 0;
      for (int j = 0; j < t.n; ++j) s += t.a[i][j] * x[j];
      ok = s <= t.b[i];
    }
    if (ok && !t.q.empty()) {
      int s = 0;
      for (int j = 0; j < t.n; ++j) s += t.q[j] * x[j] * x[j];
      ok = s <= t.qb;
    }
    if (ok) {
      int z = 0;
      for (int j = 0; j < t.n; ++j) z += t.c[j] * x[j];
      best = std::min(best, z);
    }
    int j = 0;
    while (j < t.n && x[j] == t.u[j]) x[j++] = 0;
    if (j == t.n) return best;
    ++x[j];
  }
}

MipResult solve(const Tiny& t, int threads, bool det, double cutoff = kInf, long long node_limit = -1) {
  MipResult r;
  const Model m = read_lp_string(lp_text(t));
  MipProblem q;
  if (!CHECK(MipProblem::from_model(m, &q))) return r;
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 30.0;
  p.node_limit = node_limit;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SearchOptions opts;  // the tree alone: no cuts, no heuristics
  opts.check_resident = false;
  opts.sub_mip_heuristics = false;
  opts.root_heuristics = false;
  opts.root_cuts = false;
  opts.cutoff = cutoff;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

// Through the whole solver: a quadratic row reaches the search only from there. Its tangents are rows of the nodes' own.
SolveResult solve_quadratic(const Tiny& t, int threads, bool det) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(read_lp_string(lp_text(t)), p);
}

SbClosure closure(SbClose kind, double cutoff) {
  SbClosure c;
  c.var = 3, c.dir = 1, c.kind = kind, c.cutoff = cutoff, c.iters = 7, c.node = 20, c.side = 2.0;
  return c;
}

SbChildRun child_run(int outcome, double cutoff) {
  SbChildRun r;
  r.outcome = outcome, r.cutoff = cutoff, r.lp = outcome > 2;
  return r;
}

struct Mode {
  int threads;
  bool det;
};
const Mode kModes[] = {{1, true}, {4, true}, {1, false}, {4, false}};

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
#endif

// What f printed to stdout (the logger's lines).
std::string stdout_of(const std::function<void()>& f) {
  std::fflush(stdout);
  std::FILE* file = std::tmpfile();
  if (!file) return {};
  const int saved = fd_dup(fd_of(stdout));
  if (saved < 0 || fd_dup2(fd_of(file), fd_of(stdout)) < 0) {
    if (saved >= 0) fd_close(saved);
    std::fclose(file);
    return {};
  }
  f();
  std::fflush(stdout);
  fd_dup2(saved, fd_of(stdout));
  fd_close(saved);
  std::string s;
  std::rewind(file);
  char buf[4096];
  size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, file)) > 0) s.append(buf, k);
  std::fclose(file);
  return s;
}

// The solve's lines of MILP_SB_PROOF=2 in a log: how many, and the last one's numbers.
struct ProofLine {
  int lines = 0;
  long long used = -1, used_main = -1, used_sub = -1, refused = -1, refused_main = -1, refused_sub = -1;
};

ProofLine proof_line(const std::string& out) {
  const std::string head = "Strong branching's closed children (MILP_SB_PROOF; every search of the solve, sub-MIPs "
                           "included): ";
  ProofLine l;
  for (size_t at = out.find(head); at != std::string::npos; at = out.find(head, at + 1)) {
    ++l.lines;
    CHECK_EQ(std::sscanf(out.c_str() + at + head.size(),
                         "%lld got the probe's cutoff as their bound (main search %lld, sub-MIPs %lld), %lld did not "
                         "(main search %lld, sub-MIPs %lld)",
                         &l.used, &l.used_main, &l.used_sub, &l.refused, &l.refused_main, &l.refused_sub), 6);
  }
  return l;
}

struct NoOwner : bnb::BasisOwner {
  void basis_released(const bnb::PackedBasis&) override {}
};

}  // namespace

// Both drivers, one and several threads: the enumerated optimum, and no closed child that ends against its probe.
TEST(sb_proof_count_enumeration) {
  milp_test::ScopedEnv env("MILP_SB_PROOF", "1");
  const int models = milp_test::sanitized_count(40, 4);
  for (const Mode& mode : kModes) {
    const long long made0 = sb_proof_totals().made, seen0 = sb_proof_totals().seen;
    const long long against0 = sb_proof_totals().against;
    int bad = 0;
    for (int k = 0; k < models; ++k) {
      const Tiny t = tiny(1000u + static_cast<unsigned>(k));
      const int want = enumerate(t);
      const MipResult r = solve(t, mode.threads, mode.det);
      if (r.status == Status::Optimal && r.has_solution && std::abs(r.objective - want) <= 1e-6) continue;
      ++bad;
      std::fprintf(stderr, "  model %d, %d threads%s: %s, objective %.17g, want %d\n", k, mode.threads,
                   mode.det ? " deterministic" : "", to_string(r.status), r.objective, want);
    }
    CHECK_EQ(bad, 0);
    CHECK(sb_proof_totals().made > made0);  // the models reach what is counted
    CHECK(sb_proof_totals().seen > seen0);
    CHECK_EQ(sb_proof_totals().against - against0, 0);
  }
}

// The deterministic tree is the same with and without the count.
TEST(sb_proof_count_same_tree) {
  int differ = 0;
  for (unsigned k = 0; k < 20; ++k) {
    const Tiny t = tiny(2000 + k);
    milp_test::ScopedEnv env("MILP_SB_PROOF", "0");
    const long long made0 = sb_proof_totals().made;
    const MipResult off = solve(t, 2, true);
    CHECK_EQ(sb_proof_totals().made - made0, 0);
    env.set("MILP_SB_PROOF", "1");
    const MipResult on = solve(t, 2, true);
    differ += off.nodes != on.nodes || off.lp_iterations != on.lp_iterations || off.objective != on.objective ||
              off.x != on.x;
  }
  CHECK_EQ(differ, 0);
}

// Which closures count as proofs, and which ends of the child speak against one.
TEST(sb_proof_classes) {
  CHECK(!closure(SbClose::None, 5.0).certain());
  CHECK(!closure(SbClose::Unsure, 5.0).certain());  // infeasible within the tolerances only
  for (const SbClose k : {SbClose::Infeasible, SbClose::Stopped, SbClose::Bound}) {
    CHECK(closure(k, 5.0).certain());
    SbClosure c = closure(k, 5.0);
    c.own_rows = true;  // rows of the node's own hold in the child too
    CHECK(c.certain());
    c.orbital = true;
    CHECK(!c.certain());
    c.orbital = false, c.dropped = true;
    CHECK(!c.certain());
  }

  SbProofObs obs;
  SbClosure found;
  CHECK(!obs.find(11, found));
  long long id = 10;
  const auto end = [&](const SbClosure& c, int outcome, double cutoff) {
    obs.made(++id, c, false);
    REQUIRE(obs.find(id, found));
    CHECK_EQ(found.cutoff, c.cutoff);
    const bool ok = obs.ended(id, c, child_run(outcome, cutoff));
    CHECK(!obs.find(id, found));
    return ok;
  };
  const SbClosure inf = closure(SbClose::Infeasible, 5.0), cut = closure(SbClose::Stopped, 5.0);
  CHECK(end(inf, 3, 5.0));   // its LP is infeasible again
  CHECK(end(cut, 0, 4.0));   // closed by its path at a tighter cutoff
  CHECK(!end(cut, 8, 5.0));  // branched at the probe's cutoff: against
  CHECK(!end(inf, 7, 4.0));  // an integral end: against, an infeasible LP rests on the cutoff too
  CHECK(end(cut, 8, 6.0));   // the cutoff was relaxed since: the closure says nothing
  CHECK(end(inf, 8, 6.0));
  CHECK(end(closure(SbClose::Unsure, 5.0), 8, 5.0));  // no proof, no contradiction
  CHECK_EQ(obs.against(), 2);
  CHECK_EQ(obs.sum(SbProofObs::kInfeasible).seen, 3);
  CHECK_EQ(obs.sum(SbProofObs::kStopped).seen, 3);
  CHECK_EQ(obs.sum(SbProofObs::kExcluded).seen, 1);
  CHECK_EQ(obs.sum(SbProofObs::kStopped).lp, 2);
}

// The bound a closure gives its child, and what takes it away: anything that does not fit the child exactly.
TEST(sb_proof_closure_bound) {
  const auto bound = [](const SbClosure& c) { return sb_closure_bound(c, 20, 3, 1, 2.0); };
  for (const SbClose k : {SbClose::Infeasible, SbClose::Stopped, SbClose::Bound}) {
    const SbClosure c = closure(k, 5.0);
    CHECK_EQ(bound(c), 5.0);  // the cutoff, for an infeasible LP too
    CHECK_EQ(sb_closure_bound(c, 21, 3, 1, 2.0), -kInf);   // stale: of a node before this one
    CHECK_EQ(sb_closure_bound(c, 20, 4, 1, 2.0), -kInf);   // of another column
    CHECK_EQ(sb_closure_bound(c, 20, 3, -1, 2.0), -kInf);  // of the open side
    CHECK_EQ(sb_closure_bound(c, 20, 3, 1, 1.0), -kInf);   // the child reaches beyond the region probed
    SbClosure d = c;
    d.own_rows = true;  // the node's own rows are lost with it
    CHECK_EQ(bound(d), -kInf);
    d = c, d.orbital = true;
    CHECK_EQ(bound(d), -kInf);
    d = c, d.dropped = true;
    CHECK_EQ(bound(d), -kInf);
    d = c, d.cutoff = kInf;  // no cutoff: no finite bound to hand on
    CHECK_EQ(bound(d), -kInf);
    d = c, d.node = -1;  // never filled in
    CHECK_EQ(sb_closure_bound(d, -1, 3, 1, 2.0), -kInf);
  }
  CHECK_EQ(bound(closure(SbClose::None, 5.0)), -kInf);  // open, or stopped at the iteration limit
  CHECK_EQ(bound(closure(SbClose::Unsure, 5.0)), -kInf);
  CHECK_EQ(bound(SbClosure{}), -kInf);
}

// At its use the bound meets the cutoff of that moment: the queue drops the child at the probe's cutoff or a lower one,
// and hands it out for its own processing at a higher one.
TEST(sb_proof_bound_at_the_queue) {
  const double z = sb_closure_bound(closure(SbClose::Stopped, 5.0), 20, 3, 1, 2.0);
  for (const double now : {4.0, 5.0, 6.0}) {
    for (const bool det : {false, true}) {
      NoOwner owner;
      bnb::NodePool pool(1, &owner);
      bnb::Node child;
      child.id = 41, child.bound = z;
      pool.push(std::move(child));
      bnb::Node out;
      const std::atomic<double> cutoff{now};
      const std::atomic<bool> stop{false};
      const bool got = det ? pool.try_pop(now, &out, false) : pool.pop(0, cutoff, stop, &out, false);
      CHECK_EQ(got, now > 5.0);
      if (got) CHECK_EQ(out.id, 41LL);
      if (got && !det) pool.done(0);
    }
  }
}

// The enumerated optima with the proof handed on, in both drivers: alone, with a cutoff from outside just above the
// optimum, at it (nothing better exists) and far above it, with rows of the nodes' own, and stopped early, where the
// bound and the point found must still hold.
TEST(sb_proof_use_enumeration) {
  milp_test::ScopedEnv env("MILP_SB_PROOF", "3");
  const int models = milp_test::sanitized_count(40, 4);
  for (const Mode& mode : kModes) {
    const long long given0 = sb_proof_totals().given, against0 = sb_proof_totals().against;
    int bad = 0;
    const auto expect = [&](bool ok, const char* what, int k, const MipResult& r, int want) {
      if (ok) return;
      ++bad;
      std::fprintf(stderr, "  %s, model %d, %d threads%s: %s, objective %.17g, bound %.17g, want %d\n", what, k,
                   mode.threads, mode.det ? " deterministic" : "", to_string(r.status), r.objective, r.bound, want);
    };
    const auto solved = [](const MipResult& r, int want) {
      return r.status == Status::Optimal && r.has_solution && std::abs(r.objective - want) <= 1e-6;
    };
    for (int k = 0; k < models; ++k) {
      const Tiny t = tiny(1000u + static_cast<unsigned>(k));
      const int want = enumerate(t);
      MipResult r = solve(t, mode.threads, mode.det);
      expect(solved(r, want), "alone", k, r, want);
      r = solve(t, mode.threads, mode.det, want);
      expect(!r.has_solution, "cutoff at the optimum", k, r, want);
      r = solve(t, mode.threads, mode.det, want + 1.0);
      expect(solved(r, want), "cutoff above the optimum", k, r, want);
      r = solve(t, mode.threads, mode.det, want + 60.0);
      expect(solved(r, want), "loose cutoff", k, r, want);
      for (const long long nodes : {3, 9, 27}) {
        r = solve(t, mode.threads, mode.det, kInf, nodes);
        expect(r.bound <= want + 1e-6 && (!r.has_solution || r.objective >= want - 1e-6), "stopped early", k, r, want);
      }
      const Tiny q = tiny_quadratic(1000u + static_cast<unsigned>(k));
      const int qwant = enumerate(q);
      const auto s = solve_quadratic(q, mode.threads, mode.det);
      if (s.status == Status::Optimal && std::abs(s.objective - qwant) <= 1e-6) continue;
      ++bad;
      std::fprintf(stderr, "  quadratic row, model %d, %d threads%s: %s, objective %.17g, want %d\n", k, mode.threads,
                   mode.det ? " deterministic" : "", to_string(s.status), s.objective, qwant);
    }
    CHECK_EQ(bad, 0);
    CHECK(sb_proof_totals().given > given0);  // the models reach the switch
    CHECK_EQ(sb_proof_totals().against - against0, 0);
  }
}

// The solve's line counts the sub-MIPs' closures: the main search stops after its first node, its root heuristics'
// sub-MIPs use closures. The count is the solve's own: the same solve again prints the same numbers, and one without a
// search zeros. Nothing is printed with the switch off or by a count alone; with nothing set it is on.
TEST(sb_proof_solve_line) {
  const auto run = [](const Tiny& t, long long node_limit) {
    SolverParams p;
    p.verbosity = 2;  // the counters
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.node_limit = node_limit;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const Model m = read_lp_string(lp_text(t));
    return proof_line(stdout_of([&] { solve(m, p); }));
  };
  milp_test::ScopedEnv env("MILP_SB_PROOF", "0");
  CHECK_EQ(run(tiny(3000, 50, 12), 1).lines, 0);
  env.set("MILP_SB_PROOF", "1");
  CHECK_EQ(run(tiny(3000, 50, 12), 1).lines, 0);
  env.set("MILP_SB_PROOF", nullptr);
  int sub_only = 0;
  long long in_tree = 0;
  for (unsigned k = 0; k < 4; ++k) {
    const Tiny t = tiny(3000 + k, 50, 12);
    const SbProofCounts before = sb_proof_counts();
    const ProofLine a = run(t, 1);
    const SbProofCounts after = sb_proof_counts();
    CHECK_EQ(a.lines, 1);
    CHECK_EQ(a.used, a.used_main + a.used_sub);
    CHECK_EQ(a.refused, a.refused_main + a.refused_sub);
    CHECK_EQ(a.used, after.given - before.given);
    CHECK_EQ(a.used_sub, after.given_sub - before.given_sub);
    CHECK_EQ(a.refused, after.refused - before.refused);
    CHECK_EQ(a.refused_sub, after.refused_sub - before.refused_sub);
    sub_only += a.used_main == 0 && a.used_sub > 0;
    const ProofLine b = run(t, 1);
    CHECK_EQ(b.lines, 1);
    CHECK_EQ(b.used_main, a.used_main);
    CHECK_EQ(b.used_sub, a.used_sub);
    CHECK_EQ(b.refused, a.refused);
    const ProofLine whole = run(t, -1);  // with its tree the main search has its own
    CHECK_EQ(whole.lines, 1);
    in_tree += whole.used_main;
  }
  CHECK(sub_only > 0);
  CHECK(in_tree > 0);
  Tiny none = tiny(3000);  // no row cuts anything off: solved without a search
  for (int& b : none.b) b = 10000;
  const ProofLine z = run(none, -1);
  CHECK_EQ(z.lines, 1);
  CHECK_EQ(z.used, 0);
  CHECK_EQ(z.refused, 0);
}
