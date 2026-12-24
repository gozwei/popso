#include "milp/lp/row_seed.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

namespace milp {
namespace {

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Row activities at x, and the sums of their terms' absolute values (what the rounding error of an activity goes by).
void activities(const SparseMatrix& A, const double* x, std::vector<double>& act, std::vector<double>& size) {
  std::fill(act.begin(), act.end(), 0.0);
  std::fill(size.begin(), size.end(), 0.0);
  for (Index j = 0; j < A.num_major; ++j) {
    const double v = x[j];
    if (v == 0.0) continue;
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const double t = A.value[k] * v;
      act[A.index[k]] += t;
      size[A.index[k]] += std::abs(t);
    }
  }
  work::add(A.nnz());
}

// How far an activity is outside [lb, ub], beyond `tol` and the rounding of its sum; 0 if it is not.
double violation(double act, double size, double lb, double ub, double tol) {
  const double v = std::max(lb - act, act - ub);
  return v > tol + 1e-13 * size ? v : 0.0;
}

long long memory_estimate(long long nnz, long long rows, long long cols) {
  // The simplex keeps its matrix by rows and by columns, a factorization and some twenty arrays over all variables.
  return 72 * nnz + 320 * (rows + cols);
}

std::atomic<long long> g_calls{0}, g_tried{0}, g_bases{0};

}  // namespace

RowSeedCounts row_seed_counts() {
  RowSeedCounts c;
  c.calls = g_calls.load(std::memory_order_relaxed);
  c.tried = g_tried.load(std::memory_order_relaxed);
  c.bases = g_bases.load(std::memory_order_relaxed);
  return c;
}

const char* to_string(RowSeedOutcome o) {
  switch (o) {
    case RowSeedOutcome::Basis: return "basis found";
    case RowSeedOutcome::Shape: return "not a tall sparse LP";
    case RowSeedOutcome::Start: return "too many starting rows";
    case RowSeedOutcome::Violated: return "too many omitted rows violated at the box point";
    case RowSeedOutcome::Memory: return "memory";
    case RowSeedOutcome::Reentry: return "too many omitted rows violated at a scratch optimum";
    case RowSeedOutcome::Stall: return "violated rows stopped falling";
    case RowSeedOutcome::Growth: return "scratch LP grew too large";
    case RowSeedOutcome::Rounds: return "round limit";
    case RowSeedOutcome::Work: return "work limit";
    case RowSeedOutcome::Unbounded: return "scratch LP unbounded";
    case RowSeedOutcome::Numerical: return "scratch LP without a verdict";
    case RowSeedOutcome::Stopped: return "stopped";
  }
  return "?";
}

bool basis_consistent(const Basis& b, const std::vector<double>& col_lb, const std::vector<double>& col_ub,
                      const std::vector<double>& row_lb, const std::vector<double>& row_ub) {
  const size_t n = col_lb.size(), m = row_lb.size();
  if (b.status.size() != n + m) return false;
  size_t basic = 0;
  for (size_t j = 0; j < n + m; ++j) {
    // A logical is minus its row's activity: its lower bound is the row's upper one.
    const bool lower = j < n ? is_finite(col_lb[j]) : is_finite(row_ub[j - n]);
    const bool upper = j < n ? is_finite(col_ub[j]) : is_finite(row_lb[j - n]);
    switch (b.status[j]) {
      case VarStatus::Basic: ++basic; break;
      case VarStatus::AtLower:
        if (!lower) return false;
        break;
      case VarStatus::AtUpper:
        if (!upper) return false;
        break;
      case VarStatus::AtZero:
        if (lower || upper) return false;
        break;
    }
  }
  return basic == m;
}

RowSeed seed_rows(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                  const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                  const RowSeedOptions& opt) {
  RowSeed r;
  const Timer timer;
  const Index n = A.num_major, m = A.num_minor;
  const long long nnz = A.nnz();
  r.rows = m, r.cols = n;
  g_calls.fetch_add(1, std::memory_order_relaxed);
  auto end = [&](RowSeedOutcome o) {
    g_tried.fetch_add(r.rounds > 0, std::memory_order_relaxed);
    g_bases.fetch_add(o == RowSeedOutcome::Basis, std::memory_order_relaxed);
    r.outcome = o;
    r.time = timer.elapsed();
    if (r.rounds == 0) r.screen_time = r.time;
    return r;
  };
  if (n == 0 || m < std::max<Index>(1, opt.min_rows) || static_cast<double>(m) < opt.min_ratio * static_cast<double>(n) ||
      static_cast<double>(nnz) > opt.max_mean_length * static_cast<double>(m))
    return end(RowSeedOutcome::Shape);

  // The screen's two points: zero projected into the box, and the bound each cost prefers (where that one is infinite,
  // the projected zero, and the rows that can hold the column back are guards).
  std::vector<double> x0(static_cast<size_t>(n)), x1(static_cast<size_t>(n));
  std::vector<Index> length(static_cast<size_t>(m), 0);
  std::vector<char> in(static_cast<size_t>(m), 0);  // in the scratch LP
  for (Index j = 0; j < n; ++j) {
    x0[j] = std::min(std::max(0.0, col_lb[j]), col_ub[j]);
    x1[j] = cost[j] > 0.0 ? col_lb[j] : cost[j] < 0.0 ? col_ub[j] : x0[j];
    const bool open = !is_finite(x1[j]);
    if (open) x1[j] = x0[j];
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const Index i = A.index[k];
      ++length[i];
      // cost < 0: the column wants to grow, cost > 0: to fall.
      if (open && A.value[k] != 0.0 && is_finite((A.value[k] > 0.0) == (cost[j] < 0.0) ? row_ub[i] : row_lb[i])) in[i] = 1;
    }
  }
  work::add(nnz);
  const double long_row = opt.long_factor * static_cast<double>(nnz) / static_cast<double>(m);
  std::vector<double> act(static_cast<size_t>(m)), size(static_cast<size_t>(m));
  activities(A, x0.data(), act, size);
  long long rows = 0, held = 0;  // rows and nonzeros of the scratch LP
  for (Index i = 0; i < m; ++i) {
    const bool guard = in[i];
    if (row_lb[i] == row_ub[i]) ++r.equalities, in[i] = 1;
    else if (static_cast<double>(length[i]) > long_row) ++r.long_rows, in[i] = 1;
    else if (guard) ++r.guards;
    else if (violation(act[i], size[i], row_lb[i], row_ub[i], opt.tol.primal_feas) > 0.0) ++r.violated_zero, in[i] = 1;
    if (in[i]) ++rows, held += length[i];
  }
  const double row_cap = opt.max_start * static_cast<double>(m), nnz_cap = opt.max_start * static_cast<double>(nnz);
  auto too_large = [&] { return static_cast<double>(rows) > row_cap || static_cast<double>(held) > nnz_cap; };
  r.start_rows = static_cast<Index>(rows), r.start_nnz = held;
  if (too_large()) return end(RowSeedOutcome::Start);
  activities(A, x1.data(), act, size);
  const Index left = m - static_cast<Index>(rows);
  for (Index i = 0; i < m; ++i) {
    if (in[i] || !(violation(act[i], size[i], row_lb[i], row_ub[i], opt.tol.primal_feas) > 0.0)) continue;
    ++r.violated_box, in[i] = 1;
    ++rows, held += length[i];
  }
  r.start_rows = static_cast<Index>(rows), r.start_nnz = held;
  if (static_cast<double>(r.violated_box) > opt.max_violated * static_cast<double>(left)) return end(RowSeedOutcome::Violated);
  if (too_large()) return end(RowSeedOutcome::Start);
  r.omitted = m - r.start_rows;
  const long long full_memory = memory_estimate(nnz, m, n);
  r.memory = full_memory + memory_estimate(held, rows, n);
  if (opt.memory_limit >= 0 && r.memory > opt.memory_limit) return end(RowSeedOutcome::Memory);
  r.screen_time = timer.elapsed();

  // The simplex holds a row to the primal tolerance after scaling it by a power of two near 1 / sqrt(largest x
  // smallest entry), never more loosely than unscaled: the same here. Violations are compared by distance.
  std::vector<double> tol(static_cast<size_t>(m), opt.tol.primal_feas), norm(static_cast<size_t>(m), 0.0);
  {
    std::vector<double>&large = act, &small = size;
    std::fill(large.begin(), large.end(), 0.0);
    std::fill(small.begin(), small.end(), kInf);
    for (Index j = 0; j < n; ++j) {
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        const Index i = A.index[k];
        const double a = std::abs(A.value[k]);
        if (a == 0.0) continue;
        large[i] = std::max(large[i], a), small[i] = std::min(small[i], a);
        norm[i] += a * a;
      }
    }
    for (Index i = 0; i < m; ++i) {
      if (norm[i] == 0.0) {
        norm[i] = 1.0;
        continue;
      }
      norm[i] = std::sqrt(norm[i]);
      tol[i] *= std::min(1.0, std::sqrt(large[i] * small[i]));
    }
    work::add(nnz);
  }

  std::vector<Index> row_of;                          // the scratch LP's rows
  std::vector<Index> place(static_cast<size_t>(m), -1);  // a row's position among those added now
  row_of.reserve(static_cast<size_t>(rows));
  DualSimplex lp;
  {
    std::vector<double> lb, ub;
    for (Index i = 0; i < m; ++i) {
      if (!in[i]) continue;
      place[i] = static_cast<Index>(row_of.size());
      row_of.push_back(i);
      lb.push_back(row_lb[i]), ub.push_back(row_ub[i]);
    }
    SparseMatrix S;
    S.num_minor = static_cast<Index>(rows);
    S.index.reserve(static_cast<size_t>(held)), S.value.reserve(static_cast<size_t>(held));
    S.start.reserve(static_cast<size_t>(n) + 1);
    for (Index j = 0; j < n; ++j) {
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        if (const Index i = place[A.index[k]]; i >= 0) S.index.push_back(i), S.value.push_back(A.value[k]);
      }
      S.start.push_back(static_cast<Index>(S.index.size()));
    }
    S.num_major = n;
    lp.load(S, cost, col_lb, col_ub, lb, ub);
    work::add(nnz);
    for (const Index i : row_of) place[i] = -1;
  }
  lp.set_seed(opt.seed);
  if (opt.work_limit >= 0) lp.set_work_limit(opt.work_limit);

  auto full_basis = [&] {
    const Basis s = lp.get_basis();
    Basis b;
    b.status.assign(static_cast<size_t>(n) + static_cast<size_t>(m), VarStatus::Basic);
    std::copy(s.status.begin(), s.status.begin() + n, b.status.begin());
    const size_t logicals = static_cast<size_t>(n);
    for (size_t k = 0; k < row_of.size(); ++k) b.status[logicals + static_cast<size_t>(row_of[k])] = s.status[logicals + k];
    return b;
  };
  auto finish = [&](RowSeedOutcome o) {
    r.final_rows = static_cast<Index>(rows), r.final_nnz = held;
    r.reentered = r.final_rows - r.start_rows;
    r.iterations = lp.iterations(), r.work = lp.work();
    if (o == RowSeedOutcome::Basis) {
      r.basis = full_basis();
      if (!basis_consistent(r.basis, col_lb, col_ub, row_lb, row_ub)) {
        r.basis = {};
        o = RowSeedOutcome::Numerical;
      }
    }
    return end(o);
  };

  struct Violated {
    double distance;
    uint64_t order;
    Index row;
  };
  std::vector<Violated> cand;
  Index fewest = m;
  int since = 0;             // rounds since `fewest` fell, and the work they took
  long long since_work = 0;
  long long unreported = 0;  // iterations since the last checkpoint
  std::vector<Index> start, index;
  std::vector<double> value, lb, ub;
  for (;;) {
    LpOptions lo;
    lo.tol = opt.tol;
    lo.stop = opt.stop;
    lo.time_limit = opt.time_limit - timer.elapsed();
    long long reported = 0;
    if (opt.checkpoint && opt.checkpoint_every > 0) {
      lo.checkpoint_every = opt.checkpoint_every;
      lo.checkpoint = [&](long long it) {
        reported = it;
        return opt.checkpoint(it);
      };
    }
    if (lo.time_limit <= 0.0) return finish(RowSeedOutcome::Stopped);
    const long long it0 = lp.iterations(), work0 = lp.work();
    const LpStatus st = lp.solve(lo);
    ++r.rounds;
    if (st == LpStatus::Infeasible) {
      r.infeasible = true;
      return finish(RowSeedOutcome::Basis);
    }
    if (st == LpStatus::Unbounded) return finish(RowSeedOutcome::Unbounded);
    if (st == LpStatus::TimeLimit)
      return finish(opt.work_limit >= 0 && lp.work() >= opt.work_limit ? RowSeedOutcome::Work : RowSeedOutcome::Stopped);
    if (st != LpStatus::Optimal) return finish(RowSeedOutcome::Numerical);
    if (interrupted_or_expired() || (opt.stop && opt.stop->load(std::memory_order_relaxed))) return finish(RowSeedOutcome::Stopped);
    // Many short solves reach no checkpoint of their own: their iterations are added up.
    unreported += lp.iterations() - it0 - reported;
    while (opt.checkpoint && opt.checkpoint_every > 0 && unreported >= opt.checkpoint_every) {
      unreported -= opt.checkpoint_every;
      if (!opt.checkpoint(opt.checkpoint_every)) return finish(RowSeedOutcome::Stopped);
    }

    activities(A, lp.x(), act, size);
    cand.clear();
    for (Index i = 0; i < m; ++i) {
      if (in[i]) continue;
      if (const double v = violation(act[i], size[i], row_lb[i], row_ub[i], tol[i]); v > 0.0)
        cand.push_back({v / norm[i], mix(static_cast<uint64_t>(i) ^ (static_cast<uint64_t>(opt.seed) << 32)), i});
    }
    const Index violated = static_cast<Index>(cand.size());
    if (r.rounds == 1) r.first_violated = violated;
    r.last_violated = violated;
    if (violated == 0) return finish(RowSeedOutcome::Basis);
    const double most = std::max(static_cast<double>(opt.min_batch), opt.max_reentry * static_cast<double>(rows + n));
    if (static_cast<double>(violated) > most) return finish(RowSeedOutcome::Reentry);
    since = violated < fewest ? 0 : since + 1;
    since_work = violated < fewest ? 0 : since_work + (lp.work() - work0);
    fewest = std::min(fewest, violated);
    if (since >= opt.stall_rounds && static_cast<double>(since_work) > opt.stall_share * static_cast<double>(lp.work()))
      return finish(RowSeedOutcome::Stall);
    if (r.rounds >= opt.max_rounds) return finish(RowSeedOutcome::Rounds);

    // The most violated ones, equal distances in an order that does not follow the rows' order.
    const double share = opt.batch * static_cast<double>(rows);
    const size_t batch = static_cast<size_t>(std::max(static_cast<double>(opt.min_batch), share));
    auto before = [](const Violated& a, const Violated& b) {
      return a.distance != b.distance ? a.distance > b.distance : a.order != b.order ? a.order < b.order : a.row < b.row;
    };
    if (cand.size() > batch) {
      std::nth_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(batch), cand.end(), before);
      cand.resize(batch);
    }
    std::sort(cand.begin(), cand.end(), before);
    long long more = 0;
    for (const Violated& c : cand) more += length[c.row];
    if (static_cast<double>(rows + static_cast<long long>(cand.size())) > opt.max_share * static_cast<double>(m) ||
        static_cast<double>(held + more) > opt.max_share * static_cast<double>(nnz))
      return finish(RowSeedOutcome::Growth);
    r.memory = full_memory + memory_estimate(held + more, rows + static_cast<long long>(cand.size()), n);
    if (opt.memory_limit >= 0 && r.memory > opt.memory_limit) return finish(RowSeedOutcome::Memory);
    start.assign(1, 0);
    lb.clear(), ub.clear();
    for (size_t k = 0; k < cand.size(); ++k) {
      const Index i = cand[k].row;
      place[i] = static_cast<Index>(k);
      start.push_back(start.back() + length[i]);
      lb.push_back(row_lb[i]), ub.push_back(row_ub[i]);
    }
    index.resize(static_cast<size_t>(more)), value.resize(static_cast<size_t>(more));
    std::vector<Index> fill(start.begin(), start.end() - 1);
    for (Index j = 0; j < n; ++j) {
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        if (const Index q = place[A.index[k]]; q >= 0) index[fill[q]] = j, value[fill[q]++] = A.value[k];
      }
    }
    work::add(nnz);
    lp.add_rows(static_cast<Index>(cand.size()), start, index, value, lb, ub);
    for (const Violated& c : cand) {
      place[c.row] = -1, in[c.row] = 1;
      row_of.push_back(c.row);
    }
    rows += static_cast<long long>(cand.size()), held += more;
  }
}

}  // namespace milp
