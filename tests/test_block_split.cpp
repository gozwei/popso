// MILP_BLOCK_SPLIT (T-1285; solver/block_split.hpp; on by default): a presolved problem of independent blocks solved block
// by block. The first tests look at the blocks themselves; the next ones give solve_blocks a solver that answers from a
// script, so that every end of a block, every gap and every share of a limit can be set; the last ones compare whole
// solves with the switch on and off, on small problems whose optimum is known by going through every point.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/block_split.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

struct Col {
  double cost, lb, ub;
  bool integer = true;
};
struct Row {
  double lb, ub;
  std::map<Index, double> terms;
};

MipProblem problem(const std::vector<Col>& cols, const std::vector<Row>& rows) {
  MipProblem q;
  for (const Col& c : cols) {
    q.cost.push_back(c.cost), q.col_lb.push_back(c.lb), q.col_ub.push_back(c.ub), q.is_int.push_back(c.integer);
  }
  std::vector<Index> major, minor;
  std::vector<double> value;
  for (const Row& r : rows) {
    for (const auto& [j, v] : r.terms) major.push_back(j), minor.push_back(q.num_rows()), value.push_back(v);
    q.row_lb.push_back(r.lb), q.row_ub.push_back(r.ub);
  }
  q.A = SparseMatrix::from_triplets(q.num_cols(), q.num_rows(), major, minor, value);
  return q;
}

Model model_of(const MipProblem& q) {
  Model m;
  m.obj = q.cost, m.obj_offset = q.offset;
  m.col_lb = q.col_lb, m.col_ub = q.col_ub, m.row_lb = q.row_lb, m.row_ub = q.row_ub;
  m.A = q.A;
  for (Index j = 0; j < q.num_cols(); ++j) {
    m.col_type.push_back(q.is_int[j] ? VarType::Integer : VarType::Continuous);
    m.col_names.push_back("x" + std::to_string(j));
  }
  for (Index i = 0; i < q.num_rows(); ++i) m.row_names.push_back("r" + std::to_string(i));
  return m;
}

// The problems side by side, their columns interleaved (the first of each, then the second of each, ...).
MipProblem beside(const std::vector<MipProblem>& parts) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<std::vector<Index>> at(parts.size());
  Index most = 0;
  for (const MipProblem& p : parts) most = std::max(most, p.num_cols());
  for (Index j = 0; j < most; ++j) {
    for (size_t k = 0; k < parts.size(); ++k) {
      const MipProblem& p = parts[k];
      if (j >= p.num_cols()) continue;
      at[k].push_back(static_cast<Index>(cols.size()));
      cols.push_back({p.cost[j], p.col_lb[j], p.col_ub[j], p.is_int[j] != 0});
    }
  }
  double offset = 0.0;
  for (size_t k = 0; k < parts.size(); ++k) {
    const MipProblem& p = parts[k];
    const size_t row = rows.size();
    for (Index i = 0; i < p.num_rows(); ++i) rows.push_back({p.row_lb[i], p.row_ub[i], {}});
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
        rows[row + static_cast<size_t>(p.A.index[e])].terms[at[k][static_cast<size_t>(j)]] = p.A.value[e];
      }
    }
    offset += p.offset;
  }
  MipProblem q = problem(cols, rows);
  q.offset = offset;
  return q;
}

// Binary columns in dense rows of two-digit weights, half of their sum the side: presolve has nothing to do there. A gain
// per column (sign -1), or a cost with the rows as coverings (sign 1).
MipProblem knapsacks(unsigned seed, int n, int m, double sign = -1.0) {
  Rng rng(seed);
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (int j = 0; j < n; ++j) cols.push_back({sign * draw(rng, 20, 60), 0, 1});
  for (int i = 0; i < m; ++i) {
    Row r{-kInf, kInf, {}};
    double sum = 0.0;
    for (int j = 0; j < n; ++j) sum += r.terms[j] = draw(rng, 10, 60);
    (sign < 0 ? r.ub : r.lb) = std::floor(0.5 * sum);
    rows.push_back(r);
  }
  return problem(cols, rows);
}

// Its optimal value, by going through every point; kInf: none.
double optimum(const MipProblem& p) {
  std::vector<double> x = p.col_lb;
  double best = kInf;
  for (;;) {
    if (p.max_violation(x) <= 1e-9) best = std::min(best, p.objective(x));
    size_t j = 0;
    for (; j < x.size() && x[j] == p.col_ub[j]; ++j) x[j] = p.col_lb[j];
    if (j == x.size()) return best;
    x[j] += 1.0;
  }
}

SolverParams quiet_params() {
  SolverParams params;
  params.time_limit = 60;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 1e-6;
  return params;
}

SolveResult solve_with(const MipProblem& q, const char* split, const SolverParams& params) {
  milp_test::ScopedEnv env("MILP_BLOCK_SPLIT", split);
  return solve(model_of(q), params);
}

// OPTIMAL at the value, with a point that holds and a bound within the gap.
bool optimal_at(const MipProblem& q, const SolveResult& r, double value, const SolverParams& params) {
  const double allowed = allowed_gap(params, value) + 1e-7;
  return CHECK(r.status == Status::Optimal) && CHECK(r.has_solution) && CHECK(q.max_violation(r.x) <= 1e-6) &&
         CHECK_NEAR(q.objective(r.x), value, allowed) && CHECK_NEAR(r.objective, value, allowed) &&
         CHECK(r.bound <= value + 1e-7) && CHECK(r.objective - r.bound <= allowed);
}

// Solves q on and off, on one thread, on two, and in deterministic mode; `splits`: whether the switch may take it;
// `given_up`: whether it gives the split up again.
void compare(const MipProblem& q, double value, bool splits, bool given_up = false) {
  for (const int mode : {0, 1, 2}) {
    SolverParams params = quiet_params();
    params.threads = mode == 0 ? 1 : 2;
    params.deterministic = mode == 2;
    const SolveResult off = solve_with(q, "0", params);
    optimal_at(q, off, value, params);
    const BlockSplitCounts before = block_split_counts();
    const SolveResult on = solve_with(q, "1", params);
    const BlockSplitCounts after = block_split_counts();
    optimal_at(q, on, value, params);
    CHECK(after.splits - before.splits == (splits ? 1 : 0));
    CHECK(after.given_up - before.given_up == (given_up ? 1 : 0));
    if (!splits) {  // the same path: the same tree and answer
      if (mode != 1) CHECK(on.x == off.x && on.stats.nodes == off.stats.nodes);
    } else if (mode == 2) {
      const SolveResult again = solve_with(q, "1", params);
      CHECK(again.x == on.x && again.bound == on.bound && again.stats.nodes == on.stats.nodes &&
            again.stats.work == on.stats.work);
    }
  }
}

// A solver for solve_blocks that answers from a script: a block is known by its number of columns.
struct Script {
  using Answer = std::function<MipResult(const MipProblem& b, const SolverParams& params, const SearchOptions& o)>;
  std::map<Index, Answer> answers;
  std::vector<Index> calls;  // the blocks solved, in this order
  std::function<Status(long long)> limit = [](long long) { return Status::Unknown; };

  bool run(const MipProblem& q, const SolverParams& params, const SearchOptions& o, MipResult* out) {
    milp_test::ScopedEnv env("MILP_BLOCK_SPLIT", "1");
    BlockSolver solver;
    solver.solve = [this](const MipProblem& b, const SolverParams& p, const Logger&, const SearchOptions& bo) {
      calls.push_back(b.num_cols());
      return answers.at(b.num_cols())(b, p, bo);
    };
    solver.limit = limit;
    return solve_blocks(q, params, Logger(0), Timer(), o, solver, out);
  }
};

// A block's answer with its columns all at `at`, `gap` above the bound.
MipResult answer(const MipProblem& b, Status status, double at, double gap = 0.0) {
  MipResult mr;
  mr.status = status;
  mr.nodes = 10;
  mr.lp_iterations = 100;
  if (std::isfinite(at)) {
    mr.has_solution = true;
    mr.x.assign(static_cast<size_t>(b.num_cols()), at);
    mr.objective = b.objective(mr.x);
    mr.bound = mr.objective - gap;
  }
  return mr;
}
Script::Answer ends(Status status, double at, double gap = 0.0) {
  return [=](const MipProblem& b, const SolverParams&, const SearchOptions&) { return answer(b, status, at, gap); };
}

// A chain of n integer columns in [0, 9] with the given cost each: a block that is known by n.
MipProblem chain(int n, double cost, bool integer = true) {
  std::vector<Row> rows;
  for (Index j = 0; j + 1 < n; ++j) rows.push_back({-kInf, 18, {{j, 1}, {j + 1, 1}}});
  return problem(std::vector<Col>(static_cast<size_t>(n), Col{cost, 0, 9, integer}), rows);
}

}  // namespace

TEST(block_split_blocks) {
  // Two integer blocks, and two components without an integer column: one rest.
  const MipProblem q = beside({chain(4, 1), chain(2, 1, false), chain(3, 2), chain(3, 1, false)});
  const std::optional<BlockSplit> s = split_blocks(q, Logger(0));
  CHECK(s.has_value());
  if (!s) return;
  CHECK(s->blocks.size() == 3 && s->with_ints == 2 && s->ints == 7 && s->largest == 4);
  CHECK(s->blocks[0].ints == 0 && s->blocks[0].cols.size() == 5 && s->blocks[0].rows.size() == 3);
  CHECK(s->blocks[1].ints == 3 && s->blocks[2].ints == 4);
  std::vector<int> cols(static_cast<size_t>(q.num_cols()), 0), rows(static_cast<size_t>(q.num_rows()), 0);
  for (const Block& b : s->blocks) {
    for (const Index j : b.cols) ++cols[static_cast<size_t>(j)];
    for (const Index i : b.rows) ++rows[static_cast<size_t>(i)];
    CHECK(std::is_sorted(b.cols.begin(), b.cols.end()) && std::is_sorted(b.rows.begin(), b.rows.end()));
  }
  CHECK(std::all_of(cols.begin(), cols.end(), [](int c) { return c == 1; }));
  CHECK(std::all_of(rows.begin(), rows.end(), [](int c) { return c == 1; }));
  // The block of three columns is what it was alone.
  const MipProblem b = block_problem(q, s->blocks[1]), alone = chain(3, 2);
  CHECK(b.cost == alone.cost && b.col_lb == alone.col_lb && b.col_ub == alone.col_ub && b.is_int == alone.is_int);
  CHECK(b.row_lb == alone.row_lb && b.row_ub == alone.row_ub);
  CHECK(b.A.start == alone.A.start && b.A.index == alone.A.index && b.A.value == alone.A.value);
  CHECK(b.A.num_major == 3 && b.A.num_minor == 2);
  // The floor of its costs: 0 at the lower bounds, 9 each with the sign turned.
  CHECK(block_floor(q, s->blocks[1]) == 0.0);
  MipProblem turned = q;
  for (double& c : turned.cost) c = -c;
  CHECK(block_floor(turned, s->blocks[1]) == -54.0);
  turned.col_ub[static_cast<size_t>(s->blocks[1].cols[2])] = kInf;
  CHECK(block_floor(turned, s->blocks[1]) == -kInf);
}

TEST(block_split_real_split) {
  CHECK(real_split(2, 9, 10) && !real_split(2, 10, 11) && !real_split(1, 5, 10));
  CHECK(real_split(6, 126, 140) && !real_split(6, 127, 140));  // n5-3 stands at 126 of 140
  const auto split = [](const MipProblem& q) { return split_blocks(q, Logger(0)).has_value(); };
  CHECK(split(beside({chain(9, 1), chain(1, 1)})) && !split(beside({chain(10, 1), chain(1, 1)})));
  CHECK(!split(chain(5, 1)));                               // one block
  CHECK(!split(beside({chain(5, 1), chain(5, 1, false)})));  // one with integer columns
  // Rows without columns: left out if they hold; else the whole search says so.
  MipProblem q = beside({chain(3, 1), chain(3, 1)});
  q.row_lb.push_back(-1), q.row_ub.push_back(0), ++q.A.num_minor;
  CHECK(split(q));
  q.row_lb.back() = 1, q.row_ub.back() = 2;
  CHECK(!split(q));
  // Implications link columns beside the rows.
  q = beside({chain(3, 1), chain(3, 1)});
  q.implications.emplace_back();
  CHECK(!split(q));
}

TEST(block_split_join) {
  // Two blocks, the smaller one first; the constant is the whole's.
  MipProblem q = beside({chain(4, 1), chain(3, 2)});
  q.offset = 1000;
  Script script;
  script.answers = {{3, ends(Status::Optimal, 2)}, {4, ends(Status::Optimal, 1)}};
  MipResult mr;
  CHECK(script.run(q, quiet_params(), {}, &mr));
  CHECK(script.calls == (std::vector<Index>{3, 4}));
  CHECK(mr.status == Status::Optimal && mr.has_solution && mr.objective == 1016 && mr.bound == 1016);
  CHECK(mr.nodes == 20 && mr.lp_iterations == 200 && q.objective(mr.x) == 1016);
  // One infeasible block is enough, and the ones after it are not solved.
  script.calls.clear();
  script.answers[3] = ends(Status::Infeasible, kInf);
  CHECK(script.run(q, quiet_params(), {}, &mr));
  CHECK(mr.status == Status::Infeasible && !mr.has_solution && mr.bound == kInf);
  CHECK(script.calls == std::vector<Index>{3});
  // Unless the solve that says so had a start: nothing is better than that.
  SearchOptions o;
  o.start.assign(7, 0.0);
  script.answers[4] = ends(Status::Infeasible, kInf);
  CHECK(script.run(q, quiet_params(), o, &mr));
  CHECK(mr.status == Status::Optimal && mr.objective == 1000 && mr.bound == 1000);
}

TEST(block_split_given_up) {
  const MipProblem q = beside({chain(4, 1), chain(3, 2)});
  // An unbounded block proves nothing: the other one may be infeasible. The same for the other ends without an answer.
  for (const Status end : {Status::Unbounded, Status::InfeasibleOrUnbounded, Status::NumericalError, Status::Unknown}) {
    Script script;
    script.answers = {{3, ends(Status::Optimal, 2)}, {4, ends(end, 1)}};
    MipResult mr;
    const long long before = block_split_counts().given_up;
    CHECK(!script.run(q, quiet_params(), {}, &mr));
    CHECK(mr.discarded && !mr.has_solution && mr.nodes == 20 && mr.lp_iterations == 200);
    CHECK(mr.resolve_start.empty());
    CHECK(mr.bound == 12.0);  // 12 of the block that was solved, and the other one's costs from below
    CHECK(block_split_counts().given_up == before + 1);
    // With nothing left of a limit the answer is that limit's.
    script.limit = [](long long nodes) { return nodes >= 20 ? Status::NodeLimit : Status::Unknown; };
    CHECK(script.run(q, quiet_params(), {}, &mr));
    CHECK(mr.status == Status::NodeLimit && !mr.has_solution && mr.bound == 12.0);
  }
  // A restart that a block's search asked for and did not get: not a finished search, whatever its status.
  Script script;
  script.answers = {{3, ends(Status::Optimal, 2)}, {4, [](const MipProblem& b, const SolverParams&, const SearchOptions&) {
                      MipResult mr = answer(b, Status::Optimal, 1);
                      mr.restart = true;
                      return mr;
                    }}};
  MipResult mr;
  CHECK(!script.run(q, quiet_params(), {}, &mr) && mr.discarded);
}

TEST(block_split_refused_point) {
  // A block's second solve ends infeasible beside its start of 3, but refused a point: at 0 the whole is not OPTIMAL at the
  // start; the search of all of it is to judge such a point. One that is no better than the start changes nothing.
  const MipProblem q = beside({chain(4, 2), chain(3, 1)});
  SolverParams params = quiet_params();
  params.node_limit = 1000;
  for (const double at : {0.0, 1.0, 2.0}) {
    int solves = 0;
    Script script;
    script.answers = {{4, ends(Status::Optimal, 1)}, {3, [&](const MipProblem& b, const SolverParams&, const SearchOptions& o) {
                        if (solves++ == 0) return answer(b, Status::NodeLimit, 1, 2);
                        CHECK(o.start_objective == 3);
                        MipResult mr = answer(b, Status::Infeasible, kInf);
                        mr.refused_x.assign(3, at);
                        mr.refused_objective = b.objective(mr.refused_x);
                        return mr;
                      }}};
    MipResult mr;
    const bool answered = script.run(q, params, {}, &mr);
    CHECK(solves == 2 && answered == (at > 0.0));
    if (answered) {
      CHECK(mr.status == Status::Optimal && mr.objective == 11 && mr.bound == 11);
    } else {
      CHECK(mr.discarded && !mr.has_solution && mr.bound == 9);  // the bound of its first solve
      CHECK(q.objective(mr.resolve_start) == 11);
    }
  }
}

TEST(block_split_start_checked) {
  // Given up with a joined point: it is the start of the whole only if the check on the problem before presolve takes it.
  const MipProblem q = beside({chain(4, 1), chain(3, 2)});
  Script script;
  script.answers = {{3, ends(Status::Optimal, 2)}, {4, ends(Status::Optimal, 1, 0.5)}};
  for (const bool holds : {true, false}) {
    int asked = 0;
    SearchOptions o;
    o.incumbent_check = [&](const std::vector<double>& x, double objective, std::vector<double>*) {
      ++asked;
      CHECK(objective == 16 && q.objective(x) == 16);
      return holds;
    };
    MipResult mr;
    CHECK(!script.run(q, quiet_params(), o, &mr));
    CHECK(asked == 1 && mr.discarded && mr.bound == 15.5 && mr.resolve_start.empty() == !holds);
  }
}

TEST(block_split_start_checked_solve) {
  // The same in whole solves: t0674_tight_row1721_scaled.mps has no exact solution, and the joined point of its presolved
  // problem misses the pair by 0.665. As the start it cut the search off, and the time limit came without a point.
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  MipProblem a, b;
  CHECK(MipProblem::from_model(read_mps(dir + "t1087_near_parallel939.mps"), &a));
  CHECK(MipProblem::from_model(read_mps(dir + "t0674_tight_row1721_scaled.mps"), &b));
  const MipProblem q = beside({a, b});
  SolverParams params = quiet_params();
  params.deterministic = true;
  params.time_limit = 20;
  const SolveResult off = solve_with(q, "0", params);
  CHECK(off.status == Status::Optimal && off.has_solution);
  const long long before = block_split_counts().given_up;
  const SolveResult on = solve_with(q, "1", params);
  CHECK(block_split_counts().given_up == before + 1);
  CHECK(on.status == Status::Optimal && on.has_solution);
  CHECK_NEAR(on.objective, off.objective, 1e-4);
  CHECK_NEAR(on.objective, 64.8242, 1e-3);
}

TEST(block_split_gap_and_margins) {
  // Objectives of 1.2e6 and -1.2e6 that are no integers: their pruning margins are 2.4e-3, and 3e-3 is allowed. Gaps of
  // 2e-3 fit beside that, but not with the margins; gaps of 5e-4 do.
  const MipProblem q = beside({chain(3, 100000.25), chain(4, -50000.125), chain(9, 1, false)});
  SolverParams params = quiet_params();
  params.mip_abs_gap = 3e-3;
  Script script;
  std::vector<double> asked;
  double closest = 0.0;
  const auto half = [&](double at) {
    return [&, at](const MipProblem& b, const SolverParams& p, const SearchOptions&) {
      if (p.mip_rel_gap == 0.0) asked.push_back(p.mip_abs_gap);
      return answer(b, Status::Optimal, at, p.mip_rel_gap == 0.0 ? std::max(closest, 0.5 * p.mip_abs_gap) : 1e-3);
    };
  };
  script.answers = {{9, ends(Status::Optimal, 1)}, {3, half(4)}, {4, half(6)}};
  MipResult mr;
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::Optimal && mr.objective == 9.0);
  CHECK(!asked.empty() && 2 * asked[0] <= 6e-4);
  CHECK(mr.objective - mr.bound + 2.4e-3 <= 3e-3 + 1e-7);
  // Blocks that stay at 1e-3 each: never OPTIMAL.
  closest = 1e-3;
  CHECK(!script.run(q, params, {}, &mr) && mr.discarded);
  // Margins that alone are too much: given up at once, no block is solved again.
  params.mip_abs_gap = 2e-3;
  script.calls.clear();
  CHECK(!script.run(q, params, {}, &mr) && mr.discarded);
  CHECK(script.calls.size() == 3);
}

TEST(block_split_whole_gap) {
  // Objectives of 1.2e6 and -1.2e6: a relative 1e-6 of each is 1.2, and the whole's objective is 9.
  const MipProblem q = beside({chain(3, 100000), chain(4, -50000), chain(9, 1, false)});
  SolverParams params = quiet_params();
  std::vector<double> asked;
  Script script;
  const auto tight = [&asked](double at) {
    return [&asked, at](const MipProblem& b, const SolverParams& p, const SearchOptions& o) {
      const double value = b.cost[0] * at * b.num_cols();
      const double gap = 0.99 * std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(value));
      if (p.mip_rel_gap == 0.0) {
        asked.push_back(p.mip_abs_gap);
        CHECK(!o.start.empty() && o.start_objective == value);  // from its point
      }
      return answer(b, Status::Optimal, at, gap);
    };
  };
  script.answers = {{9, ends(Status::Optimal, 1)}, {3, tight(4)}, {4, tight(6)}};
  MipResult mr;
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::Optimal);
  CHECK(mr.objective == 9.0 && mr.objective - mr.bound <= allowed_gap(params, 9.0));
  CHECK(script.calls == (std::vector<Index>{9, 3, 4, 3, 4}) && asked.size() == 2);
  // The same with a constant that takes the whole's objective to 0.
  MipProblem shifted = q;
  shifted.offset = -9.0;
  params.mip_abs_gap = 1e-3;
  CHECK(script.run(shifted, params, {}, &mr));
  CHECK(mr.status == Status::Optimal && mr.objective == 0.0 && mr.bound >= -1e-3);
  // Blocks that do not get closer than 0.5: given up, never OPTIMAL. The joined point is the whole's start.
  script.answers[3] = ends(Status::Optimal, 4, 0.5);
  CHECK(!script.run(q, params, {}, &mr));
  CHECK(mr.discarded && q.objective(mr.resolve_start) == 9.0 && mr.bound <= 8.5 && mr.bound > 8.0);
  // A large constant that allows more than the blocks' gaps: closed although a block is still open.
  shifted.offset = 1e9;
  script.calls.clear();
  script.answers[4] = ends(Status::TimeLimit, 6, 0.5);
  CHECK(script.run(shifted, params, {}, &mr));
  CHECK(mr.status == Status::Optimal && script.calls.size() == 3);
}

TEST(block_split_limits) {
  // Three blocks; the middle one needs 600 nodes, the others 10. Of 1000 the first pass may use 100.
  const MipProblem q = beside({chain(4, -1), chain(3, -1), chain(5, -1)});
  SolverParams params = quiet_params();
  params.node_limit = 1000;
  Script script;
  script.limit = [](long long nodes) { return nodes >= 1000 ? Status::NodeLimit : Status::Unknown; };
  std::vector<long long> caps;
  int need = 600;
  script.answers = {{3, ends(Status::Optimal, 9)},
                    {5, ends(Status::Optimal, 9)},
                    {4, [&](const MipProblem& b, const SolverParams& p, const SearchOptions&) {
                       caps.push_back(p.node_limit);
                       const bool done = p.node_limit < 0 || p.node_limit >= need;
                       MipResult mr = answer(b, done ? Status::Optimal : Status::NodeLimit, done ? 9 : 5, done ? 0.0 : 10);
                       mr.nodes = done ? need : p.node_limit;
                       return mr;
                     }}};
  MipResult mr;
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::Optimal && mr.objective == -108 && mr.nodes == 665);
  CHECK(script.calls == (std::vector<Index>{3, 4, 5, 4}));
  CHECK(caps == (std::vector<long long>{45, 935}));  // half of the 90 left to the pass; then all that is left
  // Not enough: the limit's status, the joined point and the summed bound.
  need = 2000;
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::NodeLimit && mr.has_solution && mr.nodes == 1000);
  CHECK(mr.objective == -92 && mr.bound == -102);
  CHECK(q.max_violation(mr.x) == 0.0);
  // The limit before the last block: no point, and the costs of the two others from below in the bound (-36, -45).
  params.node_limit = 6;
  need = 1;
  script.limit = [](long long nodes) { return nodes >= 6 ? Status::NodeLimit : Status::Unknown; };
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::NodeLimit && !mr.has_solution && mr.bound == -108);
  // Fewer nodes than blocks: not split.
  params.node_limit = 2;
  CHECK(!script.run(q, params, {}, &mr) && !mr.discarded);
}

TEST(block_split_work_shares) {
  // Deterministic mode shares the work limit. The middle block needs 6e8 of 1e9, the last one would take all it gets.
  const MipProblem q = beside({chain(4, -1), chain(3, -1), chain(5, -1)});
  SolverParams params = quiet_params();
  params.deterministic = true;
  Script script;
  SearchOptions o;
  const long long begin = work::now();
  o.work_stop = begin + 1000000000;
  script.limit = [&](long long) { return work::now() >= o.work_stop ? Status::IterationLimit : Status::Unknown; };
  const auto needs = [](long long units) {
    return [units](const MipProblem& b, const SolverParams& p, const SearchOptions& bo) {
      CHECK(bo.work_stop > work::now() && p.time_limit == 60);  // the clock is not shared
      const bool done = units <= bo.work_stop - work::now();
      work::add(done ? units : bo.work_stop - work::now());
      return answer(b, done ? Status::Optimal : Status::IterationLimit, done ? 9 : 5, done ? 0.0 : 10);
    };
  };
  script.answers = {{3, needs(1000)}, {4, needs(600000000)}, {5, needs(1000)}};
  MipResult mr;
  CHECK(script.run(q, params, o, &mr));
  CHECK(mr.status == Status::Optimal && script.calls == (std::vector<Index>{3, 4, 5, 4}));
  // Two that need more than there is: each has had its half when the limit comes.
  o.work_stop = work::now() + 1000000000;
  script.calls.clear();
  script.answers = {{3, needs(1000)}, {4, needs(4000000000)}, {5, needs(4000000000)}};
  CHECK(script.run(q, params, o, &mr));
  CHECK(mr.status == Status::IterationLimit && mr.has_solution && mr.objective == -72 && mr.bound == -92);
  CHECK(script.calls == (std::vector<Index>{3, 4, 5, 4, 5}));
}

TEST(block_split_estimated_shares) {
  // Deterministic mode with a time limit alone: what it stands for in work is an estimate, which a tiny block's many small
  // LPs miss by a factor of 35. The passes start low and grow, and the last block of a small pass is capped, too.
  const MipProblem q = beside({chain(4, -1), chain(3, -1), chain(5, -1)});
  SolverParams params = quiet_params();
  params.deterministic = true;
  params.threads = 1;
  params.time_limit = 60;  // 3e10 of work by the estimate
  Script script;
  std::vector<double> shares;
  const auto needs = [&](long long units) {
    return [&shares, units](const MipProblem& b, const SolverParams& p, const SearchOptions& bo) {
      CHECK(p.time_limit == 60);  // the clock is not shared
      const long long share = bo.work_stop >= 0 ? bo.work_stop - work::now() : units;
      shares.push_back(bo.work_stop >= 0 ? static_cast<double>(share) : kInf);
      const bool done = units <= share;
      work::add(done ? units : share);
      return answer(b, done ? Status::Optimal : Status::IterationLimit, done ? 9 : 5, done ? 0.0 : 10);
    };
  };
  script.answers = {{3, needs(1000)}, {4, needs(1000000000)}, {5, needs(1000000000)}};
  MipResult mr;
  CHECK(script.run(q, params, {}, &mr));
  CHECK(mr.status == Status::Optimal && script.calls == (std::vector<Index>{3, 4, 5, 4, 5}));
  CHECK(shares.size() == 5);
  if (shares.size() != 5) return;
  CHECK(shares[0] <= 0.02 * 3e10 / 3 && shares[1] <= 0.02 * 3e10 / 2 && shares[2] <= 0.02 * 3e10);
  CHECK(shares[3] >= 5 * shares[1] && shares[3] <= 0.2 * 3e10 / 2);
  CHECK(shares[4] == kInf);  // the only one still open
}

TEST(block_split_no_limits) {
  // Without any limit a block that takes long still leaves the others a turn: in each mode the first pass is capped.
  const MipProblem q = beside({chain(4, -1), chain(3, -1)});
  for (const bool deterministic : {false, true}) {
    SolverParams params = quiet_params();
    params.time_limit = kInf;
    params.deterministic = deterministic;
    int solves = 0;
    Script script;
    script.answers = {{4, ends(Status::Optimal, 9)}, {3, [&](const MipProblem& b, const SolverParams& p, const SearchOptions& o) {
                        const bool capped = deterministic ? o.work_stop >= 0 : p.time_limit < 1e9;
                        CHECK(capped == (solves == 0));
                        CHECK(deterministic ? p.time_limit == kInf : o.work_stop < 0);
                        return solves++ == 0 ? answer(b, deterministic ? Status::IterationLimit : Status::TimeLimit, 5, 5)
                                             : answer(b, Status::Optimal, 9);
                      }}};
    MipResult mr;
    CHECK(script.run(q, params, {}, &mr));
    CHECK(mr.status == Status::Optimal && mr.objective == -63);
    CHECK(script.calls == (std::vector<Index>{3, 4, 3}));
  }
}

TEST(block_split_callback_points) {
  // Points are reported once every block has one, joined, with the whole's bound.
  MipProblem q = beside({chain(4, 1), chain(3, 2)});
  q.offset = 100;
  std::vector<std::pair<double, double>> seen;
  SearchOptions o;
  o.on_incumbent = [&](const std::vector<double>& x, double bound) {
    CHECK(q.max_violation(x) == 0.0);
    seen.push_back({q.objective(x), bound});
  };
  Script script;
  script.answers = {{3, ends(Status::Optimal, 2)}, {4, [](const MipProblem& b, const SolverParams&, const SearchOptions& bo) {
                      if (bo.on_incumbent) bo.on_incumbent(std::vector<double>(4, 3.0), 1.0);
                      return answer(b, Status::Optimal, 1);
                    }}};
  MipResult mr;
  CHECK(script.run(q, quiet_params(), o, &mr));
  CHECK(seen == (std::vector<std::pair<double, double>>{{124, 113}, {116, 116}}));
}

// Whole solves, with the switch and without.

TEST(block_split_two_and_three_blocks) {
  const MipProblem a = knapsacks(1, 12, 4), b = knapsacks(2, 11, 4), c = knapsacks(3, 13, 3, 1.0);
  const double va = optimum(a), vb = optimum(b), vc = optimum(c);
  compare(beside({a, b}), va + vb, true);
  compare(beside({a, b, c}), va + vb + vc, true);
}

TEST(block_split_constant_and_signs) {
  // The gap is the whole's: objectives of both signs, scaled up, whose sum with the constant is small.
  MipProblem q;
  for (const double part : {0.0, 0.37}) {
    MipProblem a = knapsacks(4, 12, 4), b = knapsacks(5, 12, 4, 1.0);
    for (double& v : a.cost) v *= 1e4 + part;
    for (double& v : b.cost) v *= 1e4 + 2 * part;
    q = beside({a, b});
    const double value = optimum(a) + optimum(b);
    compare(q, value, true);
    // With integer costs a block's bound is exact. With others its search prunes within a relative 1e-9 of its own
    // objective, 4e-3 here, and nothing it can be asked for makes that the 1e-6 that the whole's allows.
    q.offset = std::round(-value) + 1.0;
    compare(q, value + q.offset, true, part > 0.0);
  }
  // A constant beside which the blocks' objectives are small.
  q = beside({knapsacks(6, 12, 4), knapsacks(7, 12, 4)});
  q.offset = 5e7;
  SolverParams params = quiet_params();
  const SolveResult on = solve_with(q, "1", params), off = solve_with(q, "0", params);
  CHECK(on.status == Status::Optimal && off.status == Status::Optimal);
  CHECK(on.objective - on.bound <= allowed_gap(params, on.objective));
  CHECK_NEAR(on.objective, off.objective, 2 * allowed_gap(params, on.objective));
}

TEST(block_split_infeasible_block) {
  // An equation over even numbers and one odd side would fall to presolve; two over random weights that no point meets
  // together do not.
  const auto equations = [](unsigned seed) {
    Rng rng(seed);
    std::vector<Row> rows;
    for (int i = 0; i < 2; ++i) {
      Row r{0, 0, {}};
      double sum = 0.0;
      for (Index j = 0; j < 14; ++j) sum += r.terms[j] = draw(rng, 100, 999);
      r.lb = r.ub = std::floor(0.5 * sum);
      rows.push_back(r);
    }
    return problem(std::vector<Col>(14, Col{1, 0, 1}), rows);
  };
  const MipProblem none = equations(8);
  CHECK(optimum(none) == kInf);
  const MipProblem q = beside({knapsacks(9, 15, 4), none, knapsacks(10, 12, 4)});
  const long long before = block_split_counts().splits;
  for (const bool deterministic : {false, true}) {
    SolverParams params = quiet_params();
    params.deterministic = deterministic;
    for (const char* split : {"0", "1"}) {
      const SolveResult r = solve_with(q, split, params);
      CHECK(r.status == Status::Infeasible && !r.has_solution);
    }
  }
  CHECK(block_split_counts().splits == before + 2);
}

TEST(block_split_unbounded_block) {
  // Unbounded: x - y <= 5 with both growing. Beside a block with an optimum the whole is unbounded, beside one without a
  // point it is infeasible.
  const MipProblem ray = problem({{-2, 0, kInf}, {1, 0, kInf}, {-1, 0, kInf}},
                                 {{-kInf, 5, {{0, 1}, {1, -1}}}, {-kInf, 7, {{0, 2}, {1, -2}, {2, 3}}}});
  // Pairs of five columns exclude each other, and two of them are to be taken.
  std::vector<Row> rows{{2, kInf, {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}}}};
  for (Index i = 0; i < 5; ++i) {
    for (Index j = i + 1; j < 5; ++j) rows.push_back({-kInf, 1, {{i, 1}, {j, 1}}});
  }
  const MipProblem none = problem(std::vector<Col>(5, Col{1, 0, 1}), rows);
  const MipProblem some = knapsacks(11, 12, 4);
  for (const MipProblem& q : {beside({ray, some}), beside({ray, none}), beside({ray, none, some})}) {
    const SolverParams params = quiet_params();
    const SolveResult off = solve_with(q, "0", params), on = solve_with(q, "1", params);
    CHECK(on.status == off.status);
    CHECK(on.status != Status::Optimal);
  }
}

TEST(block_split_continuous_rest) {
  // A block without an integer column: a covering of 6 rows over 8 continuous columns.
  Rng rng(12);
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (int j = 0; j < 8; ++j) cols.push_back({static_cast<double>(draw(rng, 5, 20)), 0, 10, false});
  for (int i = 0; i < 6; ++i) {
    Row r{static_cast<double>(draw(rng, 30, 60)), kInf, {}};
    for (Index j = 0; j < 8; ++j) r.terms[j] = draw(rng, 1, 9);
    rows.push_back(r);
  }
  const MipProblem lp = problem(cols, rows), a = knapsacks(13, 12, 4), b = knapsacks(14, 12, 4);
  const SolveResult alone = solve_with(lp, "0", quiet_params());
  CHECK(alone.status == Status::Optimal);
  compare(beside({a, lp, b}), optimum(a) + alone.objective + optimum(b), true);
}

TEST(block_split_default) {
  // With nothing set, or set to nothing, the switch is on (T-1289); 0 is the search without it.
  const MipProblem a = knapsacks(13, 12, 4), b = knapsacks(14, 12, 4);
  const MipProblem q = beside({a, b});
  SolverParams params = quiet_params();
  params.deterministic = true;
  const SolveResult on = solve_with(q, "1", params);
  for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
    const bool off = value != nullptr && *value == '0';
    const long long before = block_split_counts().splits;
    const SolveResult r = solve_with(q, value, params);
    CHECK(block_split_counts().splits == before + (off ? 0 : 1));
    optimal_at(q, r, optimum(a) + optimum(b), params);
    if (!off) CHECK(r.x == on.x && r.bound == on.bound && r.stats.nodes == on.stats.nodes && r.stats.work == on.stats.work);
  }
}

TEST(block_split_not_real) {
  // 15 of 16 integer columns in one block, and a problem of one block: not taken, and the answer path of the switch off.
  const MipProblem a = knapsacks(15, 15, 4);
  const MipProblem small = problem({{-3, 0, 4}}, {{-kInf, 7, {{0, 2}}}});
  compare(beside({a, small}), optimum(a) + optimum(small), false);
  compare(a, optimum(a), false);
}

TEST(block_split_stops) {
  // Limits that stop in the second block or in the third, wherever they fall: a bound that holds, and a point that holds
  // with its objective, or none.
  const MipProblem a = knapsacks(16, 14, 4), b = knapsacks(17, 17, 5), c = knapsacks(18, 18, 5);
  const MipProblem q = beside({a, b, c});
  const double value = optimum(a) + optimum(b) + optimum(c);
  SolverParams params = quiet_params();
  params.deterministic = true;
  const SolveResult whole = solve_with(q, "1", params);
  optimal_at(q, whole, value, params);
  int stopped = 0, points = 0;
  const auto check = [&](const SolverParams& p, Status limit) {
    const SolveResult r = solve_with(q, "1", p);
    CHECK(r.status == limit || r.status == Status::Optimal);
    if (r.status == Status::Optimal) {
      optimal_at(q, r, value, p);
      return;
    }
    ++stopped;
    CHECK(r.bound <= value + 1e-6 && std::isfinite(r.bound));
    if (!r.has_solution) return;
    ++points;
    CHECK(q.max_violation(r.x) <= 1e-6);
    CHECK_NEAR(q.objective(r.x), r.objective, 1e-6);
    CHECK(r.objective >= value - 1e-6);
  };
  for (const int part : {2, 5, 10, 25, 50, 80}) {
    SolverParams p = params;
    p.node_limit = std::max(1LL, whole.stats.nodes * part / 100);
    check(p, Status::NodeLimit);
    p = params;
    p.work_limit = static_cast<double>(whole.stats.work) * part / 100.0;
    check(p, Status::IterationLimit);
  }
  CHECK(stopped >= 6 && points >= 1);
}

TEST(block_split_random) {
  // Random blocks of general and binary integers and continuous columns, inequalities and equations, both signs of cost and
  // coefficient: the same verdict and value with the switch as without.
  const char* more = std::getenv("BLOCK_SPLIT_RANDOM");  // a longer run by hand
  const int count = more ? std::atoi(more) : 60;
  long long splits = 0;
  for (int t = 0; t < count; ++t) {
    Rng rng(static_cast<unsigned>(1000 + t));
    std::vector<MipProblem> parts;
    const int blocks = draw(rng, 2, 4);
    for (int k = 0; k < blocks; ++k) {
      const int n = draw(rng, 5, 9), m = draw(rng, 2, 4);
      std::vector<Col> cols;
      std::vector<Row> rows;
      for (int j = 0; j < n; ++j) {
        const bool integer = draw(rng, 0, 9) < 8;
        cols.push_back({draw(rng, -20, 40) / (draw(rng, 0, 3) ? 1.0 : 7.0), 0, integer && draw(rng, 0, 1) ? 1.0 : draw(rng, 2, 6),
                        integer});
      }
      for (int i = 0; i < m; ++i) {
        Row r{-kInf, kInf, {}};
        double middle = 0.0, reach = 0.0;
        for (Index j = 0; j < n; ++j) {
          if (draw(rng, 0, 9) < 2) continue;
          const double a = draw(rng, 3, 40) * (draw(rng, 0, 5) ? 1.0 : -1.0);
          r.terms[j] = a;
          middle += 0.5 * a * cols[static_cast<size_t>(j)].ub;
          reach += 0.5 * std::abs(a) * cols[static_cast<size_t>(j)].ub;
        }
        if (r.terms.empty()) continue;
        const double side = std::floor(middle + reach * draw(rng, -5, 5) / 10.0);
        const int kind = draw(rng, 0, 9);
        if (kind < 6) r.ub = side;
        else if (kind < 9) r.lb = side;
        else r.lb = r.ub = side;
        rows.push_back(r);
      }
      parts.push_back(problem(cols, rows));
    }
    MipProblem q = beside(parts);
    q.offset = t % 3 == 0 ? draw(rng, -2000, 2000) : 0.0;
    SolverParams params = quiet_params();
    params.deterministic = t % 2 != 0;
    params.threads = 1 + t % 4 / 2;
    const long long before = block_split_counts().splits;
    const SolveResult off = solve_with(q, "0", params), on = solve_with(q, "1", params);
    splits += block_split_counts().splits - before;
    CHECK(on.status == off.status && on.has_solution == off.has_solution);
    if (on.has_solution && off.status == Status::Optimal) optimal_at(q, on, off.objective, params);
  }
  CHECK(splits > count / 4);
}

TEST(block_split_start_and_callback) {
  // A start that the user gives, and a callback that stops at the first point: the points it sees are the model's.
  const MipProblem a = knapsacks(19, 13, 4), b = knapsacks(20, 14, 4);
  const MipProblem q = beside({a, b});
  const double value = optimum(a) + optimum(b);
  milp_test::ScopedEnv env("MILP_BLOCK_SPLIT", "1");
  SolverParams params = quiet_params();
  int calls = 0;
  double last = kInf;
  params.on_incumbent = [&](const std::vector<double>& x, double objective, double bound) {
    ++calls;
    CHECK(q.max_violation(x) <= 1e-6);
    CHECK_NEAR(q.objective(x), objective, 1e-6);
    CHECK(objective < last && bound <= value + 1e-6);
    last = objective;
    return false;
  };
  const std::vector<double> none(static_cast<size_t>(q.num_cols()), 0.0);
  optimal_at(q, solve(model_of(q), params, none), value, params);
  CHECK(calls >= 1);
  params.on_incumbent = [&](const std::vector<double>&, double, double) { return true; };
  const SolveResult r = solve(model_of(q), params);
  CHECK(r.status == Status::Interrupted || r.status == Status::Optimal);
  CHECK(r.has_solution && q.max_violation(r.x) <= 1e-6 && r.bound <= value + 1e-6);
}
