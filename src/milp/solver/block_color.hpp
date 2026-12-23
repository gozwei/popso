#pragma once
// MILP_BLOCK_COLOR (T-0744; 1 by default since T-0898, 0: off; read once per solve): the least number of colors of a
// conflict graph, proven by coloring each of its biconnected blocks on its own, in place of the tree search. Written as a
// binary linear model with a column for each object and color, its linear relaxation has the bound 1 (every object 1/K of
// each color), and the symmetry of the colors leaves the search no way to raise it; a block of a few dozen objects is
// colored or proven uncolorable in a few hundred steps.
//
// The model, as read (before presolve, shifts or any other transformation): minimize the sum of the activations over
// binary columns (integer, bounds exactly 0 and 1):
//   K activation columns y_c with cost 1, K from 2 to 32; their order gives the colors their numbers.
//   n K choice columns x_ic with cost 0, n >= 1.
//   n equations "the sum of the choices of object i is 1" (side exactly 1), each choice in exactly one of them with entry
//   exactly 1. The object of a choice is its equation.
//   G rows "x_ic + x_jc (+ x_lc) - y_c <= 0" (sides exactly -inf and 0), the groups: in each exactly one activation with
//   entry -1, and two or three choices with entry 1. The color of a choice is the activation of its rows.
// Nothing else: every row, column and entry is one of these. Each choice is in exactly two groups, both of one color,
// and each object has exactly one choice of each color (the guard of the first version: the chromatic index of a graph
// whose vertices have degree 2 or 3 is such a model). The sorted lists of the groups of the colors, each group its
// sorted objects, are all the same, compared member by member. Nothing is compared within a tolerance, and nothing is
// concluded from a name, from the sizes or from counts of entries.
//
// Why the optimum is the chromatic number chi of the graph on the objects in which two objects are joined when they
// share a group (the groups of any one color, as they are the same in all), where chi <= K:
//   A coloring with k <= K colors is a point of cost k: x_ic = 1 for the color c of i, y_c = 1 for the colors used. An
//   equation holds; a group of color c holds at most one object of color c, as its objects are joined, and y_c = 1 if it
//   holds one.
//   A point of cost k is a coloring with at most k colors: each object has one color by its equation. Two objects of a
//   group S that have the same color c break the row of S in color c (2 > y_c <= 1), as S is a group of every color. An
//   object of color c is in a group of color c (each choice is in two), so y_c >= x_ic = 1 for each color used.
//
// The proof. The graph's blocks (its biconnected components, single edges included) by one iterative traversal; a block
// of more than 32 objects ends the attempt. chi is the largest chi of a block: the lower bound as a block is part of the
// graph; the upper one as the blocks of a connected graph form a tree, in which a block can be colored after the one it
// hangs on, at the one object they share, by exchanging two colors of its own.
//   k starts at the largest group, a clique. Each block is colored with k colors by a search of the colorings: the
//   next object is the one with the most different colors among its neighbors, then the most neighbors in the block,
//   then the first; it takes each color used so far that none of its neighbors has, and the first color not used so
//   far. The colors not used are alike: a coloring that gives the object any of them is one that gives it the first, with
//   two colors exchanged. So a search that ends without a coloring proves that the block needs more than k colors, and k
//   grows by one; the block is colored again, and the blocks after it start at the larger k.
//   The blocks are taken in the reverse of the order in which the traversal closes them: each shares at most one
//   object with the blocks before it (checked as it goes; two end the attempt). Its own colors are exchanged so that the
//   shared object keeps its color. The whole coloring is then checked on every edge, and the point on the model's rows
//   and objective, which must be k.
//
// What may be said: OPTIMAL with bound k only for the whole proof and a point checked on the model. Any cap (2,000 calls
// of one block's search, kBlockColorCalls in the whole solve), a block too large, more than K colors needed (the model
// would be infeasible; the first version says nothing) or a point that the model refuses leaves nothing: the ordinary
// solve goes on with what is left of the limits. A limit or an interrupt of the solve ends it at once, with no point and
// no bound.
//   0: nothing, not even the look at the model.
//   1: the attempt.
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch: 0 or 1 (unset or empty: 1; larger values as 1).
int block_color_mode();
// MILP_DEBUG_BLOCK_COLOR, for the control of the exact tests only (tests/test_block_color.cpp, tools/adversary.sh color):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the colors used so far are taken
// as alike as those not used, so the search takes only the first of them that is allowed (and the first unused one);
// 2: the groups of the colors after the first are not compared, and the point is not checked on the model; 3: a block's
// search ended by its cap counts as exhausted; 4: the colors of a block are not exchanged at the object it shares, and
// neither the edges nor the point are checked.
int block_color_break();
// MILP_DEBUG_BLOCK_COLOR_CALLS=n, for the same tests: the cap on the calls of one block's search (0: the default).
long long block_color_debug_calls();

// The model in the form that the search reads.
struct ColorInstance {
  static constexpr Index kMinColors = 2, kMaxColors = 32;
  Index colors = 0;                 // K
  Index objects = 0;                // n
  Index cols = 0;                   // of the model
  std::vector<Index> activation;    // per color, its column
  std::vector<Index> choice;        // per object i and color c at i K + c, its column
  std::vector<Index> start, adj;    // the graph: object i's neighbors are adj[start[i] .. start[i + 1]), sorted
  Index clique = 0;                 // the largest group
  long long edges() const { return static_cast<long long>(adj.size()) / 2; }
  long long bytes() const;
};

// The graph alone, for the tests of the search: the edges in any order, repeats merged; a loop or an object out of range
// gives the empty instance. Its columns: the K activations, then object i's choices at K + i K + c.
ColorInstance block_color_graph(Index objects, const std::vector<std::pair<Index, Index>>& edges, Index colors,
                                Index clique);

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at.
// The numbers of rows, columns and entries come first, and the memory that the attempt would hold (*scratch, against
// budget bytes; over it the reason is kBlockColorMemory); a model with others costs no more than that.
inline constexpr char kBlockColorMemory[] = "not enough memory";  // an array: one address in every file
bool block_color_read(const Model& model, ColorInstance* out, const char** reason, long long* looked,
                      long long* scratch, long long budget, int broken = 0);

// The blocks, in the order of the proof: members[start[b] .. start[b + 1]) for block b, sorted. False, with the reason,
// where a block has more than kMaxBlock objects. Objects without neighbors are in no block.
struct ColorBlocks {
  static constexpr Index kMaxBlock = 32;
  std::vector<Index> start{0}, members;
  Index count() const { return static_cast<Index>(start.size()) - 1; }
  Index largest = 0;
};
bool block_color_split(const ColorInstance& in, ColorBlocks* out, const char** reason, long long* looked);

// The full point of a coloring with colors below K, and the coloring of a point whose values are all within 1e-6 of 0 or
// 1, with one choice of each object at 1; empty for any other.
std::vector<double> block_color_point(const ColorInstance& in, const std::vector<Index>& color);
std::vector<Index> block_color_colors(const ColorInstance& in, const std::vector<double>& x);

// Calls of the search in the whole solve. At most 32 objects a block and 2,000 calls a test.
inline constexpr long long kBlockColorCalls = 4000000;
inline constexpr long long kBlockColorTestCalls = 2000;

struct BlockColorOptions {
  long long calls = kBlockColorCalls;
  long long test_calls = kBlockColorTestCalls;
  // Asked at the start and every kPoll calls; true ends the search.
  std::function<bool()> stop;
  // A known coloring for debugging (empty: none): BlockColorResult::lost names the first step that excludes it.
  std::vector<Index> witness;
  int broken = 0;
  static constexpr long long kPoll = 4096;
};

enum class BlockColorEnd {
  Complete,  // every block colored: the coloring's colors are the least number
  Calls,     // a cap on the calls
  Stopped,   // BlockColorOptions::stop
  Palette,   // more colors needed than the model has
  Shared,    // a block that shares more than one object with the blocks before it
  Improper,  // the coloring put together breaks an edge
};

struct BlockColorResult {
  BlockColorEnd end = BlockColorEnd::Complete;
  Index colors = 0;              // the lower bound reached; with Complete the least number of colors
  std::vector<Index> color;      // per object, with Complete
  long long calls = 0, tests = 0, most = 0;  // calls in all, tests (a block at one k), the most calls of one test
  Index raised = 0;              // times a block's exhausted search raised the bound
  const char* lost = nullptr;    // BlockColorOptions::witness
};

// The search. Its work is added to this thread's count (core/work.hpp) as it goes.
BlockColorResult block_color_search(const ColorInstance& in, const ColorBlocks& blocks, const BlockColorOptions& options);

// What one solve of the caller did, for its line "Detector MILP_BLOCK_COLOR=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the proof's.
struct BlockColorRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves
// that read the model; tried: those that started the search; and how it ended, one each: a proof, a cap, a limit or an
// interrupt of the solve, nothing concluded (too many colors, two shared objects, a coloring or a point refused).
// large: models read whose graph has a block too large, so not tried.
struct BlockColorCounts {
  long long looked = 0, tried = 0, proven = 0, capped = 0, stopped = 0, refused = 0, large = 0;
};
BlockColorCounts block_color_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on the rest of the
// work limit (as given where nothing was searched).
struct BlockColorAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
};
// found: the point of the proof, with its objective, before it is the answer.
BlockColorAttempt block_color_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log,
                                    const std::function<void(const std::vector<double>&, double)>& found,
                                    BlockColorRecord* record);

}  // namespace milp
