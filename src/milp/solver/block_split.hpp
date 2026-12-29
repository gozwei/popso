#pragma once
// MILP_BLOCK_SPLIT=1 (T-1285; the default since T-1289; 0: off): a presolved problem that falls into independent blocks
// is solved block by block, each as a presolved problem of its own (solver.cpp), and not in one tree. The blocks' points
// are joined into one point of the problem, their bounds added up into one bound. One tree over k blocks has to close the
// product of their trees; T-1281 counted three public models that end by their blocks and not as a whole (nsa,
// neos-3075395-nile, neos-4703857-ahuroa).
//
// The blocks. Columns that share a row are in one block (the connected components over the rows). Nothing else links two
// columns of a presolved problem: cliques, implied bounds and symmetries are derived from it by each search. Problems
// with implications, quadratic rows or products are not split. The components without an integer column go together into
// one block, the continuous rest. The split has to be a real one: two blocks or more with integer columns, the largest
// with at most nine tenths of them, compared in integers. More than kMaxBlocks blocks are not split either: each is a
// solve with a presolve, a root and threads of its own.
//
// The order and the limits. One block after the other, each with all threads, the one with the fewest integer columns
// first. Size does not say which block is hard: of ghoulomb4-9-10i's three the middle one takes 1.2e11 of work and the
// largest 6e8. So the first pass over the blocks may use a tenth of what is left of each limit (time, work, nodes), shared
// by the blocks still to come; what one leaves is the next one's. Every block has had its turn then, and most are closed.
// The passes after it share all that is left among the blocks still open, which go on from their points. A block that is
// the only one open has all that is left at once. In deterministic mode the work is shared and not the time: by the work
// limit, or an estimate of what the time limit allows if that is less, so that the clock decides nothing before the limit
// itself does. That estimate can be far too high: the passes start at a fiftieth of it and go up tenfold. A solve without
// a time limit shares as if it had one of ten minutes: an interrupt then finds a point of every block. The last block of a
// pass that shares all there is has no share but the limits themselves.
//
// The answer is the whole problem's:
// - OPTIMAL if every block has a point and the joined objective, with the constant, is within the caller's gap of the
//   summed bounds. The blocks' own gaps do not add up to it where their objectives cancel each other or the constant
//   (T-1281: ahuroa's 240 blocks, each at 1e-6, were 1.5e-6 apart together). Then the blocks with the largest gaps are
//   solved again from their points, to an absolute gap that is enough, a few times at most.
// - INFEASIBLE if one block is.
// - At a limit or an interrupt that status, the joined point if every block has one, and the summed bound. A block that was
//   not solved yet counts with what its costs and its columns' bounds say (block_floor); where that is -infinity, so is the
//   sum.
// - Any other end of a block (UNBOUNDED, INF_OR_UNBD, NUMERIC) proves nothing for the whole: an unbounded block beside an
//   infeasible one is an infeasible problem. The split is given up and the caller solves the whole problem with what is
//   left of the limits.

#include <functional>
#include <optional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

class Logger;
class Timer;

// MILP_BLOCK_SPLIT: 0 (off) or 1 (the default).
int block_split_mode();

struct Block {
  std::vector<Index> cols, rows;  // of the whole problem, ascending
  Index ints = 0;                 // integer columns among them
};

struct BlockSplit {
  static constexpr size_t kMaxBlocks = 1000;
  std::vector<Block> blocks;  // by integer columns, columns and first column, ascending
  size_t with_ints = 0;       // blocks with integer columns
  Index ints = 0, largest = 0;  // integer columns in all and in the block with the most
};

// The rule for a real split; `largest` of `ints` integer columns in one block.
inline bool real_split(size_t with_ints, Index largest, Index ints) {
  return with_ints >= 2 && 10LL * largest <= 9LL * ints;
}

// The blocks of q, if it has a real split and may be split; the log says why not where there is more than one block.
std::optional<BlockSplit> split_blocks(const MipProblem& q, const Logger& log);

// Block b of q as a problem of its own, its columns and rows in b's order, without q's constant.
MipProblem block_problem(const MipProblem& q, const Block& b);

// The least that b's columns can cost within their bounds.
double block_floor(const MipProblem& q, const Block& b);

// The gap that OPTIMAL allows at the objective v (with the constant), as gap_check.cpp measures the answer.
double allowed_gap(const SolverParams& params, double v);

// What solve_blocks needs of the solver.
struct BlockSolver {
  // Solves a block with these limits and options.
  std::function<MipResult(const MipProblem& b, const SolverParams& params, const Logger& log, const SearchOptions& o)> solve;
  // The limit of the whole solve that is reached after `nodes` nodes, as a status (Unknown: none).
  std::function<Status(long long nodes)> limit;
};

// Solves q by its blocks with the options o of q's search. True: *out is q's result. False: q is to be solved whole;
// if blocks were solved before the split was given up, out->discarded is set, with their nodes and LP iterations, the summed
// bound, and in resolve_start the joined point if there is one that o.incumbent_check takes. Only before the
// first search of a solve.
bool solve_blocks(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                  const SearchOptions& o, const BlockSolver& solver, MipResult* out);

// Counted over the process (tests).
struct BlockSplitCounts {
  long long splits = 0;     // problems solved by their blocks, those given up included
  long long solves = 0;     // solves of a block
  long long capped = 0;     // of them those that ended at their share of a limit
  long long tightened = 0;  // of them those made because the blocks' gaps added up to too much
  long long given_up = 0;
  long long declined = 0;  // problems of more than one block that were not split
};
BlockSplitCounts block_split_counts();

}  // namespace milp
