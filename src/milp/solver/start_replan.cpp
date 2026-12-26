#include "milp/solver/start_replan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>

#include "milp/core/once_switch.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/work.hpp"
#include "milp/search/propagation.hpp"

namespace milp {

namespace {

constexpr double kTol = 1e-6;
constexpr double kIntTol = 1e-5;  // a plan's integer value read from a file

// A row's activity or a column's value that has to go up or down by `amount`.
struct Move {
  Index at = 0;
  bool up = false;
  double amount = 0.0;
};

// The moves of one level, each (index, direction) once with the largest amount asked for; those of earlier levels are
// not taken again.
class MoveSet {
 public:
  explicit MoveSet(Index n) {
    for (auto& s : slot_) s.assign(static_cast<size_t>(n), kNew);
  }
  void add(Index at, bool up, double amount) {
    Index& s = slot_[up][static_cast<size_t>(at)];
    if (s == kDone) return;
    if (s == kNew) {
      s = static_cast<Index>(moves_.size());
      moves_.push_back({at, up, amount});
    } else {
      moves_[static_cast<size_t>(s)].amount = std::max(moves_[static_cast<size_t>(s)].amount, amount);
    }
  }
  // Ends the level: its moves.
  std::vector<Move> take() {
    for (const Move& m : moves_) slot_[m.up][static_cast<size_t>(m.at)] = kDone;
    std::vector<Move> out;
    out.swap(moves_);
    return out;
  }

 private:
  static constexpr Index kNew = -1, kDone = -2;
  std::vector<Index> slot_[2];
  std::vector<Move> moves_;
};

}  // namespace

bool start_replan_enabled() {
  const char* v = std::getenv("MILP_START_REPLAN");
  return v && std::atoi(v) != 0 && !once_switch_on(OnceSwitch::NoSubMip);  // off by default
}

ReplanHood replan_hood(const MipProblem& p, const std::vector<double>& start, const ReplanCaps& caps) {
  ReplanHood h;
  const Index n = p.num_cols(), m = p.num_rows();
  // The work goes on the thread's count however this ends.
  struct WorkGuard {
    const ReplanHood& h;
    ~WorkGuard() { work::add(h.work); }
  } guard{h};
  auto refuse = [&](const char* why) {
    h.refused = why;
    h.lb.clear();
    h.ub.clear();
    return h;
  };
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return refuse("not a linear MILP");
  if (static_cast<Index>(start.size()) != n) return refuse("not a complete plan");

  // The plan inside today's bounds: an option that is gone (its upper bound now 0) is no longer selected.
  std::vector<double> x(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) {
    const double v = start[j];
    if (!std::isfinite(v)) return refuse("not a complete plan");
    const double r = p.is_int[j] ? std::round(v) : v;
    if (std::abs(v - r) > kIntTol) return refuse("not an integer plan");
    x[j] = std::min(std::max(r, p.col_lb[j]), p.col_ub[j]);
    h.moved += std::abs(x[j] - r) > kTol;
    h.ints += p.is_int[j] && p.col_lb[j] < p.col_ub[j];
  }
  std::vector<double> act(static_cast<size_t>(m), 0.0);
  for (Index j = 0; j < n; ++j) {
    if (x[j] == 0.0) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) act[p.A.index[k]] += p.A.value[k] * x[j];
  }
  h.work += n + p.A.nnz();
  MoveSet row_moves(m), col_moves(n);
  std::vector<Index> violated;
  for (Index i = 0; i < m; ++i) {
    const double over = act[i] - p.row_ub[i], under = p.row_lb[i] - act[i];
    if (!(over > kTol) && !(under > kTol)) continue;
    violated.push_back(i);
    row_moves.add(i, under > kTol, std::max(over, under));
  }
  h.violated_rows = static_cast<Index>(violated.size());
  if (violated.empty()) return refuse("no row is violated");
  if (h.violated_rows + h.moved > caps.violated) return refuse("too many violated constraints");

  const std::shared_ptr<const SparseMatrix> rows = DomainPropagator::shared_rows(p);
  h.work += p.A.nnz();
  long long left = caps.work_factor * static_cast<long long>(p.A.nnz()) + 100000;
  if (caps.work >= 0) left = std::min(left, caps.work - h.work);
  auto spend = [&](long long w) {
    h.work += w;
    left -= w;
  };
  const Index max_free = std::min(caps.free_ints, h.ints / 2);
  DomainPropagator prop(p, rows);
  std::vector<char> is_free(static_cast<size_t>(n), 0);
  std::vector<Index> seeds, tightened;  // the seeds put every violated row and every row of a freed column on the queue
  for (Index i : violated) {
    if (rows->begin(i) < rows->end(i)) seeds.push_back(rows->index[rows->begin(i)]);
  }
  for (std::vector<Move> need = row_moves.take(); !need.empty(); need = row_moves.take()) {
    if (h.levels == caps.levels) return refuse("the chain of exchanges is too long");
    ++h.levels;
    h.rows += static_cast<Index>(need.size());
    if (h.rows > caps.rows) return refuse("too many rows in reach");
    // The columns whose move relieves these rows.
    for (const Move& r : need) {
      for (Index k = rows->begin(r.at); k < rows->end(r.at); ++k) {
        const Index j = rows->index[k];
        const double a = rows->value[k];
        const bool up = (a > 0) == r.up;
        const double room = up ? p.col_ub[j] - x[j] : x[j] - p.col_lb[j];
        if (!(room > (p.is_int[j] ? 0.5 : kTol))) continue;  // fixed by the caller, or at that end already
        double step = r.amount / std::abs(a);
        if (p.is_int[j]) step = std::max(1.0, std::ceil(step - kTol));
        col_moves.add(j, up, std::min(step, room));
      }
      spend(rows->end(r.at) - rows->begin(r.at));
      if (left <= 0) return refuse("the work cap is reached");
    }
    const std::vector<Move> moves = col_moves.take();
    for (const Move& c : moves) {
      if (is_free[c.at]) continue;
      is_free[c.at] = 1;
      h.free_ints += p.is_int[c.at];
      seeds.push_back(c.at);
    }
    if (h.free_ints > max_free) return refuse("too many decisions in reach");
    // The rows that these moves break, each by itself.
    for (const Move& c : moves) {
      for (Index k = p.A.begin(c.at); k < p.A.end(c.at); ++k) {
        const Index i = p.A.index[k];
        const double a = act[i] + (c.up ? 1.0 : -1.0) * p.A.value[k] * c.amount;
        if (a > p.row_ub[i] + kTol) row_moves.add(i, false, a - p.row_ub[i]);
        if (a < p.row_lb[i] - kTol) row_moves.add(i, true, p.row_lb[i] - a);
      }
      spend(p.A.end(c.at) - p.A.begin(c.at));
      if (left <= 0) return refuse("the work cap is reached");
    }
    if (h.free_ints == 0) continue;  // continuous columns only: their linking rows are next
    h.lb = p.col_lb;
    h.ub = p.col_ub;
    for (Index j = 0; j < n; ++j) {
      if (p.is_int[j] && !is_free[j]) h.lb[j] = h.ub[j] = x[j];
    }
    std::vector<double> lb = h.lb, ub = h.ub;
    prop.work_limit = left;
    const bool open = prop.propagate(lb, ub, seeds, tightened);
    spend(prop.last_work + n);
    if (open && left > 0) return h;
    if (left <= 0) return refuse("the work cap is reached");
  }
  return refuse("no decision in reach repairs it");
}

}  // namespace milp
