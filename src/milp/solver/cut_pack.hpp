#pragma once
// MILP_CUT_PACK (T-0741; 1 by default since T-0898, 0: off; read once per solve): the most edge-disjoint cuts of one
// graph, written as a binary linear model with S interchangeable slots, each of which may choose a cut and is paid for it,
// and the edges shared between the slots. The linear relaxation pays every slot (graph20-20-1rand: -37 against an optimum
// of -9), and the slots are the same: the tree search goes through many orders of one collection of cuts. A cut of the
// graph is the XOR of the incidence vectors of the vertices on its one side; with a rank of at most 19 all of them are a
// few hundred thousand bit masks, and the most disjoint ones a short search over them.
//
// The model, as read (before presolve, shifts or any other transformation), for S from 2 to 64 slots and m from 2 to 63
// edges: minimize c x, no constant, over columns with bounds exactly 0 and 1 that are integer:
//   per slot s: an activation column x_s with cost -1, its local vertex columns (one of them fixed at 0 by an equation
//   "u = 0" of its own) and an edge column y_se for each edge e, with exactly the four inequalities of y_se = u XOR v of
//   the two distinct vertex columns u, v of the slot that the edge joins in this slot:
//     y >= u - v, y >= v - u, y <= u + v, y <= 2 - u - v
//   (in any order, any sign of the row and either side: a row "sum over T of z minus the sum over the others <= |T| - 1"
//   with an odd set T of the three columns, each of the four sets once), and the activation row x_s <= sum_e y_se.
//   per edge e: the equation sum_s y_se + slack_e = 1 with a column slack_e of its own, of cost 0, in no other row.
// Nothing else: every row, column and entry is one of these (4 S m + 2 S + m rows; 14 S m + 2 S + m entries, all 1 or -1),
// every cost other than the activation columns' is exactly 0, no vertex column is in two slots. Nothing is compared within
// a tolerance, and nothing is concluded from a name, from an order or from the sizes alone.
//
// Why the optimum is the most disjoint nonempty cuts. In a slot, y_se = u XOR v for the edge's two vertices, so the slot's
// edges with y = 1 are the cut of its vertices with u = 1: the XOR of the incidence vectors (over the edges) of these
// vertices, the fixed one never among them. The span of the incidence vectors of a slot's free vertices is the set of
// its cuts. A paid slot has a nonempty cut (activation row), and the edge equations allow each edge in one slot's cut at
// most: the paid slots' cuts are disjoint and nonempty. Conversely k <= S disjoint nonempty vectors of the span are the
// cuts of k slots, if every slot has the same span: each lifts to the vertices of its slot, the other slots are 0 and
// the slacks fill the edges that no cut has. So the optimum is minus the most disjoint nonempty vectors of the common
// span, at most S and at most the rank (disjoint nonzero vectors are independent).
//
// The spans are compared exactly: the reduced row echelon form of each slot's incidence vectors, over the field of two
// elements and the same order of the edges (the edge equations'), is the same for every slot. The same rank is not
// enough.
//
// The search. Every nonzero vector of the span once, by a Gray code over the reduced basis; ordered by size, ties in the
// order of the enumeration. A greedy packing from the smallest gives the first count. Then for each larger count t up to
// min(S, rank): is there a packing of t? A depth-first search in increasing order: with k vectors still to choose and e
// edges still free, the next (the smallest of the k) has at most floor(e / k) edges (the size bound). So each collection is
// tried once, and only a search that ends without one excludes t. And the rank bound: k disjoint nonzero vectors that
// are 0 on the edges used so far are independent vectors of the span's subspace that is 0 there, so its dimension (the
// rank less that of the basis cut down to the used edges) is k at least; for the last vector any of that subspace will
// do, and the elimination that finds the dimension gives one.
//
// What may be said: OPTIMAL only when the search for the next count has ended without a packing. Every packing that
// becomes the best one is first lifted and checked on the model itself, its rows without any miss and its objective
// exactly minus its size. A cap or a limit leaves at most such a point, and nothing about the bound.
//   0: nothing, not even the look at the model.
//   1: the attempt. After a cap the ordinary solve goes on with what is left of the limits, and the best point as its start.
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch: 0 or 1 (unset or empty: 1; larger values as 1).
int cut_pack_mode();
// MILP_DEBUG_CUT_PACK, for the control of the exact tests only (tests/test_cut_pack.cpp, tools/adversary.sh cutpack):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the size bound is floor(e / (k +
// 1)); 2: the slots' spans are compared by their rank only, and the first slot's is searched; 3: a cap reached is taken
// for the end of the search; 4: the sides of the XOR rows are not looked at; 5: the rank bound asks for one dimension
// more than the vectors still to be chosen.
int cut_pack_break();
// MILP_DEBUG_CUT_PACK_SCANS=n, for the same tests: the cap on vectors looked at by the searches for the larger counts (0:
// the default).
long long cut_pack_debug_scans();
// MILP_DEBUG_CUT_PACK_GREEDY=n, for the same tests: the greedy packing stops at n vectors (n >= 1; 0: the default, no
// stop), so that the searches find the larger counts. On small graphs the greedy packing is nearly always the best one.
int cut_pack_debug_greedy();

// The model in the form that the search reads. Edge e is the e-th edge equation in the order of the rows.
struct CutPackInstance {
  static constexpr Index kMinSlots = 2, kMaxSlots = 64, kMinEdges = 2, kMaxEdges = 63;
  static constexpr int kMaxRank = 19;
  Index slots = 0, edges = 0, cols = 0;
  int rank = 0;
  std::vector<Index> activation;       // per slot, its column x
  std::vector<Index> slack;            // per edge, its column
  std::vector<Index> edge_col;         // per slot s and edge e at s * edges + e, the column y_se
  // Per slot, its vertex columns but the fixed one: at most 64, as a slot with more has a rank above 19 (n vertices in c
  // components have the rank n - c, and each component but the fixed vertex's has two vertices at least).
  std::vector<std::vector<Index>> free_vertices;
  // Per slot, the reduced basis of its span (pivot = the lowest edge of a vector, the others 0 there; by pivots) and per
  // vector the free vertices whose XOR it is (bit v: free_vertices[s][v]).
  std::vector<std::vector<uint64_t>> basis, combo;
  long long bytes() const;
};

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at. The
// numbers of rows and entries come first; a model with others costs no more than that.
bool cut_pack_read(const Model& model, CutPackInstance* out, const char** reason, long long* looked, int broken = 0);

// The full point of disjoint nonempty vectors of the span, the i-th in slot i (empty if one is not in the span or there
// are more than slots). And the cuts of a point whose values are all within 1e-6 of 0 or 1: per paid slot its edges; empty
// with *ok false for a point that is no such point.
std::vector<double> cut_pack_point(const CutPackInstance& in, const std::vector<uint64_t>& cuts);
std::vector<uint64_t> cut_pack_cuts(const CutPackInstance& in, const std::vector<double>& x, bool* ok);

// The cap on vectors looked at by the searches for the counts above the greedy packing's, together (the enumeration and the
// greedy packing look at each vector once at most). Graph20-20-1rand's searches look at about half a million; a windmill
// of eight triangles at 81 million.
inline constexpr long long kCutPackScans = 2000000;
// The most nonzero vectors of a span: 2^19 - 1.
inline constexpr long long kCutPackVectors = (1LL << CutPackInstance::kMaxRank) - 1;

struct CutPackOptions {
  long long scans = kCutPackScans;
  // Asked at the start, after the enumeration, after each better packing found and every kPoll units of the searches'
  // work (core/work.hpp: a vector looked at is 2, a step 4 and half the square of the rank); true ends the search.
  std::function<bool()> stop;
  // Each packing better than the best so far; it becomes the best one if this returns true. False ends the search.
  std::function<bool(const std::vector<uint64_t>& cuts)> accept;
  // A known packing for debugging (empty: none): CutPackResult::lost names the first step that drops it while it has more
  // vectors than the best one.
  std::vector<uint64_t> witness;
  int broken = 0;
  int greedy = CutPackInstance::kMaxSlots;  // the most vectors of the greedy packing (at least 1)
  static constexpr long long kPoll = 16384;
};

enum class CutPackEnd {
  Complete,  // the search for the next count ended without a packing, or the count is min(S, rank): the best is optimal
  Scans,     // the cap
  Stopped,   // CutPackOptions::stop
  Refused,   // CutPackOptions::accept
};

struct CutPackResult {
  CutPackEnd end = CutPackEnd::Complete;
  std::vector<uint64_t> best;  // the best packing (empty: none)
  long long vectors = 0;      // nonzero vectors of the span
  long long scans = 0;        // vectors looked at by the greedy packing and the searches
  long long calls = 0;        // steps of the searches that chose a vector
  int greedy = 0;             // the greedy packing's count
  const char* lost = nullptr;  // CutPackOptions::witness
};

// The search over the span of slot 0. Its work is added to this thread's count (core/work.hpp) as it goes.
CutPackResult cut_pack_search(const CutPackInstance& in, const CutPackOptions& options);

// What one solve of the caller did, for its line "Detector MILP_CUT_PACK=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the search's proof, so not a point at a cap or a limit.
struct CutPackRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves that
// read the model; tried: those that started a search; and how it ended, one each: a proof, the cap, a limit or an
// interrupt of the solve, a point that the model refused.
struct CutPackCounts {
  long long looked = 0, tried = 0, proven = 0, capped = 0, stopped = 0, refused = 0;
};
CutPackCounts cut_pack_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on rest of the work
// limit (as given where nothing was searched) and with `point` as its start (empty: none).
struct CutPackAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
};
// found: each better point, as it is found, with its objective.
CutPackAttempt cut_pack_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                              const Timer& timer, const Logger& log,
                              const std::function<void(const std::vector<double>&, double)>& found, CutPackRecord* record);

}  // namespace milp
