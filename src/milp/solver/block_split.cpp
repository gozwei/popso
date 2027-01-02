#include "milp/solver/block_split.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <thread>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

namespace milp {

int block_split_mode() {
  const char* v = std::getenv("MILP_BLOCK_SPLIT");
  return !v || !*v || std::atoi(v) > 0 ? 1 : 0;  // on by default since T-1289
}

namespace {

std::atomic<long long> g_splits{0}, g_solves{0}, g_capped{0}, g_tightened{0}, g_given_up{0}, g_declined{0};

// The part of each limit that the first pass over the blocks may use.
constexpr double kFirstPass = 0.1;
// Deterministic mode: the work that a second of the time limit stands for, per thread. Low for most (a count is about 1 ns),
// but the many small LPs of a tiny block made 1.4e7 a second (cuts_tmir_exact_near_parallel436's model: its first block took
// the whole time limit). So a pass's part of this estimate starts at a fiftieth and grows tenfold a pass.
constexpr double kWorkPerSecond = 5e8;
constexpr double kFirstEstimate = 0.02, kEstimateGrowth = 10.0;
// Without a time limit the passes are made as if this many seconds were left: an interrupt finds a point of every block then.
constexpr double kHorizon = 600.0;
// How often the blocks' gaps are tightened before the split is given up.
constexpr int kMaxTighten = 3;
// The search prunes at a relative 1e-9 below its incumbent (branch_and_bound.cpp, prune_threshold): what a closed block may
// be off by without its bound saying so.
constexpr double kPruneMargin = 1e-9;

}  // namespace

BlockSplitCounts block_split_counts() {
  return {g_splits.load(), g_solves.load(), g_capped.load(), g_tightened.load(), g_given_up.load(), g_declined.load()};
}

std::optional<BlockSplit> split_blocks(const MipProblem& q, const Logger& log) {
  const Index n = q.num_cols(), m = q.num_rows();
  if (n == 0 || !q.implications.empty() || q.nonlinear() || q.quadratic()) return std::nullopt;
  work::add(static_cast<long long>(q.A.nnz()) + n + m);
  // Columns joined over the rows: the root of a component is its first column.
  std::vector<Index> parent(static_cast<size_t>(n));
  std::iota(parent.begin(), parent.end(), Index{0});
  const auto root = [&parent](Index j) {
    while (parent[j] != j) j = parent[j] = parent[parent[j]];
    return j;
  };
  std::vector<Index> first(static_cast<size_t>(m), -1);  // of each row, a column in it
  for (Index j = 0; j < n; ++j) {
    for (Index k = q.A.begin(j); k < q.A.end(j); ++k) {
      Index& f = first[q.A.index[k]];
      if (f < 0) {
        f = j;
        continue;
      }
      const Index a = root(f), b = root(j);
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
  }
  std::vector<Index> ints(static_cast<size_t>(n), 0);  // by root
  for (Index j = 0; j < n; ++j) ints[root(j)] += q.is_int[j] != 0;
  BlockSplit s;
  std::vector<Index> block(static_cast<size_t>(n), -1);  // by root
  Index rest = -1;
  for (Index j = 0; j < n; ++j) {
    const Index r = root(j);
    Index& at = ints[r] > 0 ? block[r] : rest;
    if (at < 0) {
      at = static_cast<Index>(s.blocks.size());
      s.blocks.emplace_back();
      s.blocks.back().ints = ints[r];
      s.with_ints += ints[r] > 0;
      s.ints += ints[r];
      s.largest = std::max(s.largest, ints[r]);
    }
    s.blocks[at].cols.push_back(j);
  }
  if (s.blocks.size() < 2) return std::nullopt;
  const char* fault = nullptr;
  if (!real_split(s.with_ints, s.largest, s.ints)) {
    fault = s.with_ints < 2 ? "one block has all integer columns" : "one block has more than 90% of the integer columns";
  } else if (s.blocks.size() > BlockSplit::kMaxBlocks) {
    fault = "too many blocks";
  }
  for (Index i = 0; i < m && !fault; ++i) {
    if (first[i] >= 0) {
      const Index r = root(first[i]);
      s.blocks[ints[r] > 0 ? block[r] : rest].rows.push_back(i);
    } else if (q.row_lb[i] > 0.0 || q.row_ub[i] < 0.0) {
      fault = "a row without columns does not hold";  // the whole search judges it
    }
  }
  if (fault) {
    ++g_declined;
    log.log(1, "Blocks: the presolved problem has %zu independent blocks, %zu with integer columns, the largest with %d of %d; "
               "not split: %s (MILP_BLOCK_SPLIT)\n",
            s.blocks.size(), s.with_ints, s.largest, s.ints, fault);
    return std::nullopt;
  }
  std::sort(s.blocks.begin(), s.blocks.end(), [](const Block& a, const Block& b) {
    if (a.ints != b.ints) return a.ints < b.ints;
    if (a.cols.size() != b.cols.size()) return a.cols.size() < b.cols.size();
    return a.cols.front() < b.cols.front();
  });
  return s;
}

MipProblem block_problem(const MipProblem& q, const Block& b) {
  MipProblem p;
  const size_t n = b.cols.size(), m = b.rows.size();
  p.display_sense = q.display_sense;
  p.cost.reserve(n), p.col_lb.reserve(n), p.col_ub.reserve(n), p.is_int.reserve(n);
  p.row_lb.reserve(m), p.row_ub.reserve(m);
  for (const Index i : b.rows) p.row_lb.push_back(q.row_lb[i]), p.row_ub.push_back(q.row_ub[i]);
  p.A.num_minor = static_cast<Index>(m);
  for (const Index j : b.cols) {
    p.cost.push_back(q.cost[j]);
    p.col_lb.push_back(q.col_lb[j]);
    p.col_ub.push_back(q.col_ub[j]);
    p.is_int.push_back(q.is_int[j]);
    if (!q.implied_int.empty()) p.implied_int.push_back(q.is_implied_int(j));
    if (!q.implied_frac.empty()) p.implied_frac.push_back(q.implied_frac_of(j));
    for (Index k = q.A.begin(j); k < q.A.end(j); ++k) {
      const auto at = std::lower_bound(b.rows.begin(), b.rows.end(), q.A.index[k]);
      p.A.index.push_back(static_cast<Index>(at - b.rows.begin()));
      p.A.value.push_back(q.A.value[k]);
    }
    p.A.start.push_back(static_cast<Index>(p.A.index.size()));
  }
  p.A.num_major = static_cast<Index>(n);
  return p;
}

double block_floor(const MipProblem& q, const Block& b) {
  ExactSum sum(0.0);
  for (const Index j : b.cols) {
    if (q.cost[j] == 0.0) continue;
    const double v = q.cost[j] > 0.0 ? q.col_lb[j] : q.col_ub[j];
    if (!is_finite(v)) return -kInf;
    sum.add_product(q.cost[j], v);
  }
  return sum.value();
}

double allowed_gap(const SolverParams& params, double v) {
  const double a = std::abs(v);
  return std::max({params.mip_abs_gap, params.mip_rel_gap * std::max(a, 1e-10), 1e-9 * std::max(1.0, a)});
}

namespace {

// A block and what its solves have shown. Objectives and bounds are internal (minimization), without q's constant.
struct Part {
  bool closed = false;  // its last solve ended with a proof
  bool stuck = false;   // it ended at the memory limit: another solve would, too
  bool started = false;
  bool integral = false;  // its objective is an integer at every point: the search prunes there by that
  double target = -1.0;   // >= 0: the absolute gap asked of it, in place of the caller's gaps
  std::vector<double> x;  // its best point (empty: none)
  double objective = kInf;
  double bound = -kInf, root_bound = -kInf;
  std::vector<double> refused_x, polish_x;
  double gap() const { return std::max(0.0, objective - bound); }
};

class BlockRun {
 public:
  BlockRun(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer, const SearchOptions& o,
           const BlockSolver& solver, const BlockSplit& split)
      : q_(q), params_(params), log_(log), timer_(timer), o_(o), solver_(solver), split_(split),
        parts_(split.blocks.size()) {}

  bool solve(MipResult* out);

 private:
  enum class End { None, Answer, GiveUp };

  void init();
  void begin_pass(int pass);
  // One solve of block k, with `turns` blocks (k included) still to come in this pass.
  End turn(size_t k, size_t turns, bool first);
  SearchOptions block_options(size_t k, const MipProblem& b) const;
  // The limits of a turn. Returns whether they are all that is left to the whole solve (no share of a limit).
  bool set_limits(size_t turns, SolverParams& p, SearchOptions& o) const;
  bool tighten();  // false: it cannot get better
  bool complete() const {
    return std::all_of(parts_.begin(), parts_.end(), [](const Part& p) { return !p.x.empty(); });
  }
  size_t open_blocks() const {
    return static_cast<size_t>(
        std::count_if(parts_.begin(), parts_.end(), [](const Part& p) { return !p.closed && !p.stuck; }));
  }
  std::vector<double> joined() const;
  double joined_bound(double Part::*bound = &Part::bound) const;
  // What the blocks' gaps may add up to at the whole's objective v: the caller's gap, less the blocks' pruning margins as far
  // as they exceed the one that a search of the whole has. Negative: the margins alone are too much.
  double gap_room(double v) const;
  // The joined point is within that of the summed bounds. *margin: it is not, and no smaller gap of the blocks helps.
  bool gap_closed(bool* margin = nullptr) const;
  void report() const;
  void fill(Status status, MipResult* out) const;

  const MipProblem& q_;
  const SolverParams& params_;
  const Logger& log_;
  const Timer& timer_;
  const SearchOptions& o_;
  const BlockSolver& solver_;
  const BlockSplit& split_;
  std::vector<Part> parts_;
  Status status_ = Status::Unknown;  // of the answer (End::Answer)
  const char* why_ = "";             // End::GiveUp
  int tighten_rounds_ = 0;
  // Where this pass's budget and the whole one end, on the timer, the work count and the nodes so far.
  double pass_time_ = kInf, time_end_ = kInf, pass_work_ = kInf, work_end_ = kInf, pass_nodes_ = kInf;
  double estimate_end_ = kInf;  // where the time limit ends on the work count, estimated
  bool all_ = false;            // this pass may use all that is left
  MipResult sum_;  // nodes, iterations, restarts and presolve counts over all solves
};

std::vector<double> restricted(const std::vector<double>& x, const Block& b) {
  std::vector<double> y;
  y.reserve(b.cols.size());
  for (const Index j : b.cols) y.push_back(x[j]);
  return y;
}

void place(const std::vector<double>& y, const Block& b, std::vector<double>& x) {
  for (size_t c = 0; c < b.cols.size(); ++c) x[b.cols[c]] = y[c];
}

void BlockRun::init() {
  const bool start = static_cast<Index>(o_.start.size()) == q_.num_cols();
  for (size_t k = 0; k < parts_.size(); ++k) {
    const Block& b = split_.blocks[k];
    Part& part = parts_[k];
    part.bound = part.root_bound = block_floor(q_, b);
    part.integral = std::all_of(b.cols.begin(), b.cols.end(), [this](Index j) {
      return q_.cost[j] == 0.0 || (q_.is_int[j] && q_.cost[j] == std::floor(q_.cost[j]));
    });
    if (!start) continue;
    // A start may hold in some blocks only; there it is their first point.
    const MipProblem p = block_problem(q_, b);
    std::vector<double> x = restricted(o_.start, b);
    if (!(p.max_violation(x) <= 1e-6)) continue;
    part.objective = p.objective(x);
    part.x = std::move(x);
  }
}

std::vector<double> BlockRun::joined() const {
  std::vector<double> x(static_cast<size_t>(q_.num_cols()), 0.0);
  for (size_t k = 0; k < parts_.size(); ++k) place(parts_[k].x, split_.blocks[k], x);
  return x;
}

double BlockRun::joined_bound(double Part::*bound) const {
  ExactSum sum(q_.offset);
  for (const Part& part : parts_) {
    if (!is_finite(part.*bound)) return -kInf;
    sum.add(part.*bound);
  }
  return sum.value();
}

double BlockRun::gap_room(double v) const {
  double pruned = 0.0;
  for (const Part& part : parts_) {
    if (!part.integral) pruned += kPruneMargin * std::abs(part.objective);
  }
  const double own = kPruneMargin * std::max(static_cast<double>(parts_.size()), std::abs(v));
  return allowed_gap(params_, v) - std::max(0.0, pruned - own);
}

bool BlockRun::gap_closed(bool* margin) const {
  if (margin) *margin = false;
  if (!complete()) return false;
  ExactSum objective(q_.offset), gap(0.0);
  for (const Part& part : parts_) {
    if (!is_finite(part.bound)) return false;
    objective.add(part.objective);
    gap.add(part.objective), gap.add(-part.bound);
  }
  const double room = gap_room(objective.value());
  if (margin) *margin = room < 0.0;
  return gap.value() <= room;
}

// The joined point for the callback and the trace, after a block's solve: the search of a block reports only what it finds
// while the others have points, and a block that presolve solves reports nothing.
void BlockRun::report() const {
  if ((!o_.on_incumbent && !o_.on_trace) || !complete()) return;
  const std::vector<double> x = joined();
  const double objective = q_.objective(x);
  if (o_.on_trace) o_.on_trace(q_.display_sense * objective, "blocks", timer_.elapsed());
  if (o_.on_incumbent) o_.on_incumbent(x, std::min(joined_bound(), objective));
}

SearchOptions BlockRun::block_options(size_t k, const MipProblem& b) const {
  const Block& block = split_.blocks[k];
  const Part& part = parts_[k];
  SearchOptions o = o_;  // the caller's options and switches; below, what speaks of the whole problem
  o.block_split_done = true;
  o.first_rows = o.first_cols = 0, o.first_nnz = 0;  // set again by the block's presolve
  o.presolve_cutoff = kInf, o.presolve_bound = -kInf;
  o.group_lns.clear();
  o.soft_grid = {};
  // The block's presolve checks the points of its search against the block. The joined one is judged against the problem
  // before the first presolve (solve, then the caller's postsolve).
  o.refused_check = nullptr;
  o.incumbent_check = nullptr;
  o.start = part.x;
  o.start_objective = part.x.empty() ? kInf : part.objective;
  if (part.started || static_cast<Index>(o_.candidate.size()) != q_.num_cols()) {
    o.candidate.clear();  // offered once
  } else {
    o.candidate = restricted(o_.candidate, block);
    o.candidate_objective = b.objective(o.candidate);
  }
  if (!o_.pc_init.empty()) o.pc_init = o_.pc_init.mapped(block.cols);
  o.debug_point.clear();
  if (static_cast<Index>(o_.debug_point.size()) == q_.num_cols()) o.debug_point = restricted(o_.debug_point, block);
  o.on_incumbent = nullptr;
  o.take_offered = nullptr;
  o.on_trace = nullptr;
  if (!o_.on_incumbent && !o_.on_trace) return o;
  // A point of this block is one of the whole problem only with a point of every other block.
  std::vector<double> others(static_cast<size_t>(q_.num_cols()), 0.0);
  ExactSum objective(q_.offset), bound(q_.offset);
  bool bounded = true;
  for (size_t l = 0; l < parts_.size(); ++l) {
    if (l == k) continue;
    if (parts_[l].x.empty()) return o;
    place(parts_[l].x, split_.blocks[l], others);
    objective.add(parts_[l].objective);
    if (is_finite(parts_[l].bound)) bound.add(parts_[l].bound);
    else bounded = false;
  }
  if (o_.on_incumbent) {
    const double rest = bounded ? bound.value() : -kInf;
    o.on_incumbent = [&block, others, rest, own = part.bound, outer = o_.on_incumbent](const std::vector<double>& y,
                                                                                       double lb) {
      std::vector<double> x = others;
      place(y, block, x);
      outer(x, rest + std::max(lb, own));
    };
  }
  if (o_.on_trace) {
    o.on_trace = [rest = q_.display_sense * objective.value(), outer = o_.on_trace](double value, const char* source,
                                                                                    double time) {
      outer(rest + value, source, time);
    };
  }
  return o;
}

void BlockRun::begin_pass(int pass) {
  const bool first = pass == 0;
  const double part = first ? kFirstPass : 1.0;
  all_ = !first;
  const bool timed = params_.time_limit < 1e9;
  const double seconds = timed ? params_.time_limit : kHorizon;
  // An end that is only estimated is moved on when it is near.
  const auto renewed = [first](double now, double end, double whole) {
    return first || end - now < kFirstPass * whole ? now + whole : end;
  };
  if (params_.deterministic) {
    const double now = static_cast<double>(work::now());
    const int threads = params_.threads > 0 ? params_.threads : static_cast<int>(std::thread::hardware_concurrency());
    estimate_end_ = renewed(now, estimate_end_, kWorkPerSecond * std::max(1, threads) * seconds);
    work_end_ = o_.work_stop >= 0 ? std::min(estimate_end_, static_cast<double>(o_.work_stop)) : estimate_end_;
    const double estimated = std::min(1.0, kFirstEstimate * std::pow(kEstimateGrowth, pass));
    pass_work_ = std::min(now + part * (work_end_ - now), now + estimated * (estimate_end_ - now));
    all_ = pass_work_ >= work_end_;
  } else {
    const double now = timer_.elapsed();
    time_end_ = timed ? params_.time_limit : renewed(now, time_end_, seconds);
    pass_time_ = now + part * (time_end_ - now);
  }
  if (params_.node_limit >= 0) {
    const double now = static_cast<double>(sum_.nodes);
    pass_nodes_ = now + part * (static_cast<double>(params_.node_limit) - now);
  }
}

bool BlockRun::set_limits(size_t turns, SolverParams& p, SearchOptions& o) const {
  if (params_.node_limit >= 0) p.node_limit = std::max(0LL, params_.node_limit - sum_.nodes);
  if (open_blocks() == 1 || (all_ && turns == 1)) return true;
  // A solve overruns its limit a little; the blocks after it still get a turn.
  const auto share = [turns](double now, double pass_end, double end) {
    return std::max(pass_end - now, 0.01 * (end - now)) / static_cast<double>(turns);
  };
  bool capped = false;
  if (is_finite(pass_time_)) {
    const double now = timer_.elapsed();
    capped = true;
    p.time_limit = std::min(p.time_limit, now + share(now, pass_time_, time_end_));
  }
  if (is_finite(pass_work_)) {
    const double now = static_cast<double>(work::now());
    capped = true;
    const long long stop = static_cast<long long>(now + share(now, pass_work_, work_end_));
    o.work_stop = o.work_stop >= 0 ? std::min(o.work_stop, stop) : stop;
  }
  if (is_finite(pass_nodes_)) {
    const double now = static_cast<double>(sum_.nodes);
    capped = true;
    const long long nodes = static_cast<long long>(share(now, pass_nodes_, static_cast<double>(params_.node_limit)));
    p.node_limit = std::min(p.node_limit, std::max(1LL, nodes));
  }
  return !capped;
}

BlockRun::End BlockRun::turn(size_t k, size_t turns, bool first) {
  const Block& block = split_.blocks[k];
  Part& part = parts_[k];
  const MipProblem b = block_problem(q_, block);
  SearchOptions o = block_options(k, b);
  SolverParams p = params_;
  p.mip_abs_gap = part.target >= 0.0 ? part.target : params_.mip_abs_gap / static_cast<double>(parts_.size());
  if (part.target >= 0.0) p.mip_rel_gap = 0.0;
  const bool whole = set_limits(turns, p, o);
  // With many blocks the first pass logs one line a block, and what their searches say one level up.
  const Logger quiet(log_.verbosity() - 1, true);
  const bool brief = first && !whole && parts_.size() > 10;
  const double t0 = timer_.elapsed();
  const long long work0 = work::now();
  ++g_solves;
  MipResult mr = solver_.solve(b, p, brief ? quiet : log_, o);
  part.started = true;
  sum_.nodes += mr.nodes;
  sum_.lp_iterations += mr.lp_iterations;
  sum_.restarts += mr.restarts;
  sum_.tree_restarts += mr.tree_restarts;
  sum_.presolve.singleton_out += mr.presolve.singleton_out;
  sum_.presolve.forcing_short += mr.presolve.forcing_short;
  sum_.presolve.subst_roundoff += mr.presolve.subst_roundoff;
  sum_.mem_resident_stop = sum_.mem_resident_stop || mr.mem_resident_stop;
  sum_.incumbent_refused = sum_.incumbent_refused || mr.incumbent_refused;

  End end = End::None;
  if (mr.restart || std::isnan(mr.bound) || (mr.has_solution && mr.x.size() != block.cols.size())) {
    end = End::GiveUp, why_ = "a block's search did not finish";
  } else if (mr.status == Status::Infeasible && !mr.has_solution && !part.x.empty() &&
             (mr.refused_x.empty() || !(mr.refused_objective < part.objective))) {
    // Nothing better than the point it started from. Not where it refused a better one: that may be a point of the problem
    // before presolve, and the search of the whole has it judged there (the next branch).
    part.closed = true;
    part.bound = part.objective;
  } else if (mr.status == Status::Infeasible) {
    if (mr.refused_x.empty()) {
      end = End::Answer, status_ = Status::Infeasible;
    } else {
      end = End::GiveUp, why_ = "a block ended infeasible, but refused a point";  // MILP_INT_SLACK
    }
  } else if (mr.status == Status::Optimal || mr.status == Status::TimeLimit || mr.status == Status::NodeLimit ||
             mr.status == Status::IterationLimit || mr.status == Status::MemoryLimit ||
             mr.status == Status::Interrupted) {
    part.closed = mr.status == Status::Optimal;
    part.stuck = mr.status == Status::MemoryLimit;
    if (mr.has_solution) {
      const double objective = b.objective(mr.x);
      if (part.x.empty() || objective < part.objective) {
        part.objective = objective;
        part.x = std::move(mr.x);
        part.polish_x = std::move(mr.polish_x);
        sum_.polish_refused = std::max(sum_.polish_refused, mr.polish_refused);
      }
    }
    if (mr.refused_x.size() == block.cols.size() && mr.refused_objective < part.objective) {
      part.refused_x = std::move(mr.refused_x);
    }
    if (is_finite(mr.root_bound)) part.root_bound = std::max(part.root_bound, mr.root_bound);
    if (is_finite(mr.bound)) part.bound = std::max(part.bound, mr.bound);
    if (!part.x.empty()) part.bound = std::min(part.bound, part.objective);
  } else {
    end = End::GiveUp, why_ = "a block ended without an answer for the whole";
  }
  char point[40] = "none";
  if (!part.x.empty()) std::snprintf(point, sizeof point, "%.10g", q_.display_sense * part.objective);
  log_.summary("Block %zu of %zu (%d columns, %d integer): %s%s, %lld nodes, work %lld, bound %.10g, point %s (%.2fs)\n",
               k + 1, parts_.size(), b.num_cols(), block.ints, to_string(mr.status), !whole && !part.closed ? " (its share)" : "",
               mr.nodes, work::now() - work0, q_.display_sense * part.bound, point, timer_.elapsed() - t0);
  if (end != End::None) return end;
  report();
  if (gap_closed()) {
    status_ = Status::Optimal;
    return End::Answer;
  }
  if (interrupted() || mr.status == Status::Interrupted) {
    status_ = Status::Interrupted;
    return End::Answer;
  }
  const Status limit = solver_.limit(sum_.nodes);
  if (limit != Status::Unknown) {
    status_ = limit;
    return End::Answer;
  }
  if (part.closed || part.stuck) return End::None;
  if (whole) {  // stopped a little early at a limit of the whole solve
    status_ = mr.status;
    return End::Answer;
  }
  ++g_capped;
  return End::None;
}

// Every block is closed, and together they miss the caller's gap. The blocks with the largest gaps are opened again,
// enough of them that the others' gaps take at most half of what is allowed, each for an equal part of the rest.
bool BlockRun::tighten() {
  if (tighten_rounds_++ == kMaxTighten) return false;
  std::vector<size_t> order(parts_.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) { return parts_[a].gap() > parts_[b].gap(); });
  double left = 0.0;
  for (const Part& part : parts_) left += part.gap();
  const double allowed = gap_room(q_.objective(joined())), missed = left;
  size_t opened = 0;
  while (opened < order.size() && left > 0.5 * allowed) left -= parts_[order[opened++]].gap();
  const double target = 0.9 * (allowed - std::max(0.0, left)) / static_cast<double>(std::max<size_t>(1, opened));
  size_t again = 0;
  for (size_t i = 0; i < opened; ++i) {
    Part& part = parts_[order[i]];
    if (part.gap() <= target) continue;
    part.target = target;
    part.closed = false;
    ++again;
  }
  log_.log(1, "Blocks: their gaps add up to %.3g, and %.3g is allowed at the whole objective; %zu solved again to %.3g each\n",
           missed, allowed, again, target);
  g_tightened += static_cast<long long>(again);
  return again > 0;
}

void BlockRun::fill(Status status, MipResult* out) const {
  *out = sum_;
  out->status = status;
  if (status == Status::Infeasible) {
    out->bound = kInf;
    return;
  }
  out->bound = joined_bound();
  out->root_bound = joined_bound(&Part::root_bound);
  if (!complete()) return;
  out->has_solution = true;
  out->x = joined();
  out->objective = q_.objective(out->x);
  out->bound = std::min(out->bound, out->objective);
  out->root_bound = std::min(out->root_bound, out->bound);
  out->claimed = allowed_gap(params_, out->objective);
  // Points that a block's search or final polish refused, each with the other blocks' points; the caller judges them on the
  // problem before presolve, as those of a whole search.
  const auto compose = [&](std::vector<double> Part::*point) {
    std::vector<double> x;
    for (size_t k = 0; k < parts_.size(); ++k) {
      if ((parts_[k].*point).size() != split_.blocks[k].cols.size()) continue;
      if (x.empty()) x = out->x;
      place(parts_[k].*point, split_.blocks[k], x);
    }
    return x;
  };
  out->refused_x = compose(&Part::refused_x);
  if (!out->refused_x.empty()) out->refused_objective = q_.objective(out->refused_x);
  if (out->polish_refused > 0.0) out->polish_x = compose(&Part::polish_x);
}

bool BlockRun::solve(MipResult* out) {
  ++g_splits;
  init();
  End end = End::None;
  for (int pass = 0; end == End::None; ++pass) {
    std::vector<size_t> open;
    for (size_t k = 0; k < parts_.size(); ++k) {
      if (!parts_[k].closed && !parts_[k].stuck) open.push_back(k);
    }
    if (open.empty()) {
      if (std::any_of(parts_.begin(), parts_.end(), [](const Part& p) { return p.stuck; })) {
        end = End::Answer, status_ = Status::MemoryLimit;
        break;
      }
      bool margin = false;
      if (gap_closed(&margin)) {
        end = End::Answer, status_ = Status::Optimal;
      } else if (margin || !tighten()) {
        end = End::GiveUp, why_ = "the blocks' gaps add up to more than the whole allows";
      }
      continue;
    }
    begin_pass(pass);
    for (size_t i = 0; i < open.size() && end == End::None; ++i) end = turn(open[i], open.size() - i, pass == 0);
  }
  if (end == End::Answer && status_ == Status::Optimal && o_.incumbent_check && !interrupted()) {
    // MILP_INC_ORIG: the joined point against the problem before presolve, as a search does with each incumbent.
    const std::vector<double> x = joined();
    if (!o_.incumbent_check(x, q_.objective(x), nullptr)) {
      end = End::GiveUp, why_ = "the joined point violates the problem before presolve (MILP_INC_ORIG)";
      sum_.incumbent_refused = true;
    }
  }
  if (end == End::GiveUp) {
    ++g_given_up;
    MipResult known;
    fill(Status::Unknown, &known);
    // Nothing left for the whole problem: what the blocks have shown is the answer.
    const Status limit = interrupted() ? Status::Interrupted : solver_.limit(sum_.nodes);
    log_.log(1, "Blocks: given up, %s; %s (%lld nodes, %.2fs; MILP_BLOCK_SPLIT)\n", why_,
             limit == Status::Unknown ? "solving the whole problem" : "no limit is left for the whole problem", sum_.nodes,
             timer_.elapsed());
    if (limit != Status::Unknown) {
      *out = std::move(known);
      out->status = limit;
      return true;
    }
    *out = MipResult();
    out->discarded = true;
    out->nodes = known.nodes;
    out->lp_iterations = known.lp_iterations;
    out->bound = known.bound;
    if (known.has_solution && !sum_.incumbent_refused) {
      // As a start it cuts off every worse point: one that is none of the problem before presolve would leave no answer.
      if (o_.incumbent_check && !o_.incumbent_check(known.x, known.objective, nullptr)) {
        log_.log(1, "Blocks: the joined point violates the problem before presolve (MILP_INC_ORIG); not a start\n");
      } else {
        out->resolve_start = std::move(known.x);
      }
    }
    return false;
  }
  fill(status_, out);
  char point[40] = "none";
  if (out->has_solution) std::snprintf(point, sizeof point, "%.10g", q_.display_sense * out->objective);
  log_.log(1, "Blocks: joined, %s: bound %.10g, point %s (%lld nodes, %.2fs; MILP_BLOCK_SPLIT)\n", to_string(status_),
           q_.display_sense * out->bound, point, out->nodes, timer_.elapsed());
  return true;
}

}  // namespace

bool solve_blocks(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                  const SearchOptions& o, const BlockSolver& solver, MipResult* out) {
  // Before the first search of a solve only, and not under a limit or a cutoff that speaks of one search.
  if (block_split_mode() <= 0 || o.block_split_done || o.int_fold_done || o.sst_done || !o.sub_mip_heuristics ||
      o.restarts_done + o.tree_restarts_done > 0 || is_finite(o.cutoff) || o.solution_limit > 0 || o.iteration_limit >= 0 ||
      o.work_limit >= 0) {
    return false;
  }
  const std::optional<BlockSplit> split = split_blocks(q, log);
  if (!split) return false;
  if (params.node_limit >= 0 && params.node_limit < static_cast<long long>(split->blocks.size())) {
    ++g_declined;
    log.log(1, "Blocks: %zu independent blocks; not split: the node limit does not reach for a root each (MILP_BLOCK_SPLIT)\n",
            split->blocks.size());
    return false;
  }
  std::string sizes;
  const size_t shown = std::min<size_t>(split->blocks.size(), 8);
  for (size_t i = 0; i < shown; ++i) {
    const Block& b = split->blocks[split->blocks.size() - 1 - i];
    char text[80];
    std::snprintf(text, sizeof text, "%s%d/%zu/%zu", i ? ", " : "", b.ints, b.cols.size(), b.rows.size());
    sizes += text;
  }
  log.log(1, "Blocks: the presolved problem falls into %zu independent blocks, %zu with integer columns; solved one by one "
             "(MILP_BLOCK_SPLIT). Integer columns/columns/rows, the largest first: %s%s\n",
          split->blocks.size(), split->with_ints, sizes.c_str(), shown < split->blocks.size() ? ", ..." : "");
  return BlockRun(q, params, log, timer, o, solver, *split).solve(out);
}

}  // namespace milp
