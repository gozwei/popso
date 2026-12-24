#include "milp/presolve/dicut_rows.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <unordered_set>

#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

namespace {

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, networks{0}, components{0}, nodes{0}, switched{0}, sinks{0}, with_cuts{0}, with_rows{0},
      exhausted{0}, rounds{0}, flows{0}, sets{0}, cuts{0}, rows{0}, detect_work{0}, separate_work{0}, lp_work{0},
      detect_ns{0}, ns{0}, scratch{0};
};
AtomicCounts g_counts;

long long bytes_of(const std::vector<DicutRow>& rows) {
  long long b = static_cast<long long>(rows.capacity() * sizeof(DicutRow));
  for (const DicutRow& r : rows) b += static_cast<long long>(r.coef.capacity() * sizeof(r.coef[0]));
  return b;
}

// A start for the first LP. A binary y with a cost f >= 0 and one entry, in a row x <= u y with x >= 0, is x / u in an
// optimal solution of the relaxation: with f / u added to x's cost and x <= u, both the row and y can go. What is left of
// a network with 53000 arcs is a flow problem on its 230 nodes. The optimal basis of the small problem gives one of the
// whole: y basic in its row, the row at its side; where x stands at a bound that came from u, x is basic and y at its
// bound. Empty: fewer than half of the rows go, or no optimum. Any basis is a valid start: nothing rests on this one.
Basis switch_start(const MipProblem& p, const LpOptions& options, long long* iterations) {
  const Index n = p.num_cols(), m = p.num_rows();
  struct Switch {
    Index len = 0, y = -1, x = -1;
    double b = 0.0, u = 0.0;
  };
  std::vector<Switch> row(static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) ++row[p.A.index[k]].len;
  }
  for (Index j = 0; j < n; ++j) {
    if (p.A.end(j) - p.A.begin(j) != 1 || !p.is_int[j] || p.col_lb[j] != 0.0 || !(p.col_ub[j] > 0.0) ||
        !is_finite(p.col_ub[j]) || !(p.cost[j] >= 0.0)) {
      continue;
    }
    const Index i = p.A.index[p.A.begin(j)];
    const double b = p.A.value[p.A.begin(j)];
    const bool side = b < 0.0 ? p.row_ub[i] == 0.0 && !is_finite(p.row_lb[i])
                              : b > 0.0 && p.row_lb[i] == 0.0 && !is_finite(p.row_ub[i]);
    if (row[i].len == 2 && row[i].y < 0 && side) row[i].y = j, row[i].b = b;
  }
  std::vector<double> cost = p.cost, ub = p.col_ub;
  std::vector<Index> tight(static_cast<size_t>(n), -1);  // the row that gave a column its bound here
  Index gone = 0;
  for (Index j = 0; j < n; ++j) {
    if (!(p.col_lb[j] >= 0.0)) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      Switch& r = row[p.A.index[k]];
      const double a = p.A.value[k];
      if (r.y < 0 || r.y == j || a == 0.0 || (a > 0.0) == (r.b > 0.0)) continue;
      r.x = j, r.u = std::abs(r.b / a);
      cost[j] += p.cost[r.y] / r.u;
      if (const double most = r.u * p.col_ub[r.y]; most < ub[j]) ub[j] = most, tight[j] = p.A.index[k];
      ++gone;
    }
  }
  work::add(3 * p.A.nnz() + n + m);
  if (2 * static_cast<long long>(gone) < m) return {};
  // The small problem.
  std::vector<Index> new_row(static_cast<size_t>(m), -1), column;
  std::vector<char> is_switch(static_cast<size_t>(n), 0);
  std::vector<double> c, lb, up, rlo, rup;
  for (Index i = 0; i < m; ++i) {
    if (row[i].x >= 0) {
      is_switch[row[i].y] = 1;
    } else {
      new_row[i] = static_cast<Index>(rlo.size());
      rlo.push_back(p.row_lb[i]), rup.push_back(p.row_ub[i]);
    }
  }
  SparseMatrix A;
  A.num_minor = static_cast<Index>(rlo.size());
  for (Index j = 0; j < n; ++j) {
    if (is_switch[j]) continue;
    if (!(p.col_lb[j] <= ub[j])) return {};
    column.push_back(j);
    c.push_back(cost[j]), lb.push_back(p.col_lb[j]), up.push_back(ub[j]);
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (new_row[p.A.index[k]] >= 0) A.index.push_back(new_row[p.A.index[k]]), A.value.push_back(p.A.value[k]);
    }
    A.start.push_back(static_cast<Index>(A.index.size()));
  }
  A.num_major = static_cast<Index>(column.size());
  DualSimplex lp;
  lp.load(A, c, lb, up, rlo, rup);
  const LpStatus st = lp.solve(options);
  *iterations += lp.iterations();
  if (st != LpStatus::Optimal) return {};
  // Its basis, in the whole problem.
  const Basis small = lp.get_basis();
  const size_t small_cols = column.size();
  Basis b;
  b.status.assign(static_cast<size_t>(n + m), VarStatus::Basic);
  for (Index i = 0; i < m; ++i) {
    // The logical of a row is minus its activity: at its lower bound with the row at its upper side.
    b.status[n + i] = new_row[i] >= 0 ? small.status[small_cols + static_cast<size_t>(new_row[i])]
                                      : (row[i].b < 0.0 ? VarStatus::AtLower : VarStatus::AtUpper);
  }
  for (size_t k = 0; k < small_cols; ++k) {
    const Index j = column[k];
    b.status[j] = small.status[k];
    if (small.status[k] == VarStatus::AtUpper && tight[j] >= 0) {
      b.status[j] = VarStatus::Basic, b.status[row[tight[j]].y] = VarStatus::AtUpper;
    }
  }
  return b;
}

}  // namespace

DicutLoopResult find_dicut_rows(const MipProblem& p, const DicutLoopOptions& opt) {
  DicutLoopResult r;
  const Timer timer;
  DicutNetwork net = detect_dicut_network(p, opt.detect);
  r.detect_work = net.work, r.copies = net.copies, r.bounds = net.bounds;
  r.detect_seconds = r.seconds = timer.elapsed();
  work::add(net.work);
  if (net.empty()) return r;
  r.components = static_cast<Index>(net.components.size()), r.nodes = net.num_nodes();
  r.arcs = static_cast<Index>(net.arcs.size()), r.switched = net.switched;
  r.sinks = static_cast<Index>(net.sinks.size());
  const long long network_bytes = static_cast<long long>(
      net.arcs.size() * (sizeof(DicutNetwork::Arc) + 2 * sizeof(Index)) +
      static_cast<size_t>(net.num_nodes()) * (sizeof(double) + 3 * sizeof(Index)));

  const int max_rounds = r.copies + r.bounds > 0 ? std::max(opt.max_rounds, opt.max_rounds_read) : opt.max_rounds;

  DicutSeparator separator(std::move(net), opt.separate);
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  LpOptions options;
  // The loop's own work stop. One of the solve that comes earlier stays in force.
  const long long own_stop = opt.max_work > 0 ? work::now() + opt.max_work : -1;
  const work::StopScope scope(own_stop);
  long long start_iterations = 0;
  if (opt.crash) {
    options.time_limit = opt.time_limit;
    const long long before = work::now();
    const Basis start = switch_start(p, options, &start_iterations);
    r.lp_work += work::now() - before;
    if (!start.empty()) lp.set_basis(start);
  }
  auto solve = [&] {
    options.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
    const long long before = work::now();
    const LpStatus st = lp.solve(options);
    r.lp_work += work::now() - before;
    return st;
  };
  const Index m0 = p.num_rows();
  std::vector<DicutRow> in_lp, found, tight;
  std::vector<int> age;
  std::unordered_set<uint64_t> present;
  std::vector<double> history;
  r.ended = "no LP optimum";
  while (solve() == LpStatus::Optimal) {
    const double bound = lp.objective();
    if (history.empty()) r.bound_before = bound, r.first_lp_work = r.lp_work;
    r.bound_after = bound;
    history.push_back(bound);
    const std::vector<double> x(lp.x(), lp.x() + p.num_cols());
    // The rows that bind here are the result if the loop ends now.
    tight.clear();
    for (const DicutRow& c : in_lp) {
      if (c.activity(x.data()) <= c.rhs * (1.0 + 1e-6)) tight.push_back(c);
    }
    r.scratch_bytes = std::max(r.scratch_bytes, network_bytes + separator.scratch_bytes() + bytes_of(in_lp) +
                                                    bytes_of(found) + bytes_of(tight));
    if (opt.on_round) opt.on_round(r.rounds, bound, r.added, static_cast<int>(in_lp.size()));
    r.ended = "rounds";
    if (r.rounds >= max_rounds) break;
    r.ended = "limit";
    if ((opt.stop && opt.stop()) || work::stop_reached() || timer.elapsed() >= opt.time_limit) break;
    const size_t h = history.size();
    r.ended = "slow gain";
    if (h > 5 && bound - history[h - 6] < 1e-3 * (bound - history[0])) break;
    // Rows that have been slack for some rounds leave.
    std::vector<Index> gone;
    size_t w = 0;
    for (size_t k = 0; k < in_lp.size(); ++k) {
      age[k] = lp.row_is_basic(m0 + static_cast<Index>(k)) ? age[k] + 1 : 0;
      if (age[k] >= 3) {
        gone.push_back(m0 + static_cast<Index>(k));
        present.erase(in_lp[k].hash);
        continue;
      }
      if (w != k) in_lp[w] = std::move(in_lp[k]), age[w] = age[k];
      ++w;
    }
    in_lp.resize(w), age.resize(w);
    if (!gone.empty()) lp.remove_rows(gone);

    found.clear();
    const long long s0 = separator.stats().work;
    separator.separate(x.data(), found);
    if (opt.keep_all) r.all.insert(r.all.end(), found.begin(), found.end());
    r.separate_work += separator.stats().work - s0;
    work::add(separator.stats().work - s0);
    std::sort(found.begin(), found.end(), [](const DicutRow& a, const DicutRow& b) {
      return a.violation != b.violation ? a.violation > b.violation : a.hash < b.hash;
    });
    std::vector<Index> start{0}, index;
    std::vector<double> value, lo, up;
    for (DicutRow& c : found) {
      if (static_cast<int>(lo.size()) >= opt.max_rows_per_round) break;
      if (!present.insert(c.hash).second) continue;
      // In the LP divided by the right side: rows of one size.
      for (const auto& [j, a] : c.coef) index.push_back(j), value.push_back(a / c.rhs);
      start.push_back(static_cast<Index>(index.size()));
      lo.push_back(1.0), up.push_back(kInf);
      in_lp.push_back(std::move(c)), age.push_back(0);
    }
    r.ended = "no more cuts";
    if (lo.empty()) break;
    lp.add_rows(static_cast<Index>(lo.size()), start, index, value, lo, up);
    r.added += static_cast<int>(lo.size());
    ++r.rounds;
    r.ended = "no LP optimum";
  }
  if (own_stop >= 0 && work::now() >= own_stop) r.exhausted = true, r.ended = "work limit";
  r.binding = static_cast<int>(tight.size());
  if (!(r.bound_after - r.bound_before >= opt.min_gain * std::max(1.0, std::abs(r.bound_after)))) tight.clear();
  r.rows = std::move(tight);
  r.stats = separator.stats();
  r.lp_iterations = start_iterations + lp.iterations();
  r.seconds = timer.elapsed();
  return r;
}

DicutCounts dicut_counts() {
  const AtomicCounts& g = g_counts;
  DicutCounts c;
  c.scans = g.scans, c.networks = g.networks, c.components = g.components, c.nodes = g.nodes;
  c.switched = g.switched, c.sinks = g.sinks, c.with_cuts = g.with_cuts, c.with_rows = g.with_rows;
  c.exhausted = g.exhausted, c.rounds = g.rounds, c.flows = g.flows, c.sets = g.sets, c.cuts = g.cuts, c.rows = g.rows;
  c.detect_work = g.detect_work, c.separate_work = g.separate_work, c.lp_work = g.lp_work;
  c.detect_ns = g.detect_ns, c.ns = g.ns, c.scratch_bytes = g.scratch;
  return c;
}

void count_dicut(const DicutLoopResult& r) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.detect_work += r.detect_work;
  g.detect_ns += std::llround(1e9 * r.detect_seconds);
  if (!r.found()) return;
  ++g.networks;
  g.components += r.components, g.nodes += r.nodes, g.switched += r.switched, g.sinks += r.sinks;
  g.with_cuts += r.stats.found > 0, g.with_rows += !r.rows.empty(), g.exhausted += r.exhausted;
  g.rounds += r.rounds, g.flows += r.stats.flows, g.sets += r.stats.sets, g.cuts += r.stats.found;
  g.rows += static_cast<long long>(r.rows.size());
  g.separate_work += r.separate_work, g.lp_work += r.lp_work;
  g.ns += std::llround(1e9 * (r.seconds - r.detect_seconds)), g.scratch += r.scratch_bytes;
}

MipProblem with_dicut_rows(const MipProblem& p, const std::vector<DicutRow>& rows) {
  MipProblem q = p;
  const Index n = p.num_cols(), m0 = p.num_rows();
  std::vector<Index> extra(static_cast<size_t>(n) + 1, 0);  // new entries of the columns before j
  for (const DicutRow& r : rows) {
    q.row_lb.push_back(r.rhs);
    q.row_ub.push_back(kInf);
    for (const auto& [j, v] : r.coef) ++extra[static_cast<size_t>(j) + 1];
  }
  std::partial_sum(extra.begin(), extra.end(), extra.begin());
  // Each column moves up by the new entries before it, the last one first, and has room for its own behind it.
  SparseMatrix& A = q.A;
  A.num_minor = m0 + static_cast<Index>(rows.size());
  A.index.resize(A.index.size() + static_cast<size_t>(extra[n]));
  A.value.resize(A.index.size());
  std::vector<Index> end(static_cast<size_t>(n));  // where the next new entry of a column goes
  for (Index j = n - 1; j >= 0; --j) {
    const Index from = p.A.begin(j), to = p.A.end(j);
    end[j] = to + extra[j];
    std::move_backward(A.index.begin() + from, A.index.begin() + to, A.index.begin() + end[j]);
    std::move_backward(A.value.begin() + from, A.value.begin() + to, A.value.begin() + end[j]);
  }
  for (Index j = 0; j <= n; ++j) A.start[j] += extra[j];
  for (size_t i = 0; i < rows.size(); ++i) {  // row by row: each column's rows stay ascending
    for (const auto& [j, v] : rows[i].coef) {
      A.index[end[j]] = m0 + static_cast<Index>(i);
      A.value[end[j]++] = v;
    }
  }
  return q;
}

}  // namespace milp
