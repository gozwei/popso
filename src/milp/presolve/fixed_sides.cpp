#include "milp/presolve/fixed_sides.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace milp {

namespace {

std::atomic<long long> g_folded{0}, g_folded_rel{0}, g_moved{0}, g_moved_rel{0}, g_carries{0}, g_early{0}, g_scaled{0};

// A row to fold: its sides without the fixed columns, exact (stored_side) and as the plain sums give them.
struct RowFold {
  Index i;
  double lb, ub;
  double plain_lb, plain_ub;
  Index terms;
  double abs_sum;
  bool scaled;  // value 1 of the switch does not fold it, or to other sides
};

// A column at 0 moves no side.
bool is_fixed(const MipProblem& p, Index j) {
  return p.col_lb[j] == p.col_ub[j] && p.col_lb[j] != 0.0 && is_finite(p.col_lb[j]);
}

// The rows of p to fold (fold_fixed_columns).
std::vector<RowFold> rows_to_fold(const MipProblem& p) {
  std::vector<RowFold> out;
  if (p.quadratic() || p.nonlinear()) return out;
  std::vector<FixedPart> part;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (!is_fixed(p, j)) continue;
    if (part.empty()) part.resize(static_cast<size_t>(p.num_rows()));
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) {
      if (p.A.value[q] != 0.0) part[static_cast<size_t>(p.A.index[q])].add(p.A.value[q], p.col_lb[j]);
    }
  }
  // Value 2: the least |a| of the unfixed columns, in the rows with fixed ones.
  std::vector<double> least;
  if (fixed_side_exact_level() >= 2 && !part.empty()) {
    least.assign(part.size(), kInf);
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.col_lb[j] == p.col_ub[j]) continue;
      for (Index q = p.A.begin(j); q < p.A.end(j); ++q) {
        const size_t k = static_cast<size_t>(p.A.index[q]);
        if (part[k].count > 0 && p.A.value[q] != 0.0) least[k] = std::min(least[k], std::abs(p.A.value[q]));
      }
    }
  }
  for (size_t k = 0; k < part.size(); ++k) {
    const FixedPart& f = part[k];
    const Index i = static_cast<Index>(k);
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    const bool has_lb = is_finite(lb), has_ub = is_finite(ub);
    if (f.count == 0 || (!has_lb && !has_ub)) continue;
    RowFold r{i, lb, ub, lb - f.hi, ub - f.hi, f.count, f.abs_sum, false};
    const double error = least.empty() ? kFixedSideError : fixed_side_error(least[k]);
    double rounding = f.rounding;
    if (has_lb) rounding += std::abs(exact::two_sum_err(lb, -f.hi, r.plain_lb));
    if (has_ub && ub != lb) rounding += std::abs(exact::two_sum_err(ub, -f.hi, r.plain_ub));
    if (!f.rounds(rounding, error)) continue;
    const auto side = [&](double s, bool lower, double err) {
      double hi = 0.0, lo = 0.0;
      const double e = exact::dot2_finish(s, f.hi, f.lo, f.abs_sum, static_cast<double>(f.count), hi, lo);
      return lb == ub ? hi : stored_side(hi, lo, 0.5 * e, lower, err);
    };
    if (has_lb) r.lb = side(lb, true, error);
    if (has_ub) r.ub = side(ub, false, error);
    if ((has_lb && !std::isfinite(r.lb)) || (has_ub && !std::isfinite(r.ub))) continue;
    r.scaled = error < kFixedSideError &&
               (!f.rounds(rounding, kFixedSideError) || (has_lb && r.lb != side(lb, true, kFixedSideError)) ||
                (has_ub && r.ub != side(ub, false, kFixedSideError)));
    out.push_back(r);
  }
  return out;
}

}  // namespace

int fixed_side_exact_level() {
  const char* v = std::getenv("MILP_FIXED_SIDE_EXACT");
  return v ? std::clamp(std::atoi(v), 0, 2) : 2;  // the default since T-0830
}

FixedSideCounts fixed_side_counts() {
  FixedSideCounts c;
  c.folded = g_folded.load(std::memory_order_relaxed);
  c.folded_rel = g_folded_rel.load(std::memory_order_relaxed);
  c.moved = g_moved.load(std::memory_order_relaxed);
  c.moved_rel = g_moved_rel.load(std::memory_order_relaxed);
  c.carries = g_carries.load(std::memory_order_relaxed);
  c.early = g_early.load(std::memory_order_relaxed);
  c.scaled = g_scaled.load(std::memory_order_relaxed);
  return c;
}

void add_fixed_side_counts(const FixedSideCounts& c) {
  g_folded.fetch_add(c.folded, std::memory_order_relaxed);
  g_folded_rel.fetch_add(c.folded_rel, std::memory_order_relaxed);
  g_moved.fetch_add(c.moved, std::memory_order_relaxed);
  g_moved_rel.fetch_add(c.moved_rel, std::memory_order_relaxed);
  g_carries.fetch_add(c.carries, std::memory_order_relaxed);
  g_early.fetch_add(c.early, std::memory_order_relaxed);
  g_scaled.fetch_add(c.scaled, std::memory_order_relaxed);
}

void FixedColumnFold::undo(MipProblem& p, const SparseMatrix& A) const {
  if (!active()) return;
  p.A = A;
  for (const RowSides& r : rows) p.row_lb[r.i] = r.lb, p.row_ub[r.i] = r.ub;
}

bool FixedColumnFold::restore_values(const MipProblem& p, std::vector<double>& x) const {
  std::vector<double> y = x;
  for (const Index j : cols) y[static_cast<size_t>(j)] = p.col_lb[j];
  if (y == x || !(p.max_violation_exact(y, 0.0) <= p.max_violation_exact(x, 0.0))) return false;
  x = std::move(y);
  return true;
}

bool fixed_columns_round(const MipProblem& p) { return !rows_to_fold(p).empty(); }

void FixedColumnFold::complete_reduced_costs(const MipProblem& p, const SparseMatrix& A, const std::vector<double>& y,
                                             std::vector<double>& d) const {
  std::vector<char> folded(static_cast<size_t>(p.num_rows()), 0);
  for (const RowSides& r : rows) folded[static_cast<size_t>(r.i)] = 1;
  for (Index j = 0; active() && j < p.num_cols(); ++j) {
    if (!is_fixed(p, j)) continue;
    for (Index q = A.begin(j); q < A.end(j); ++q) {
      if (folded[static_cast<size_t>(A.index[q])]) d[static_cast<size_t>(j)] -= A.value[q] * y[static_cast<size_t>(A.index[q])];
    }
  }
}

FixedColumnFold fold_fixed_columns(MipProblem& p, const Logger& log, bool count) {
  FixedColumnFold out;
  const std::vector<RowFold> rows = rows_to_fold(p);
  if (rows.empty()) return out;
  FixedSideCounts n;
  std::vector<char> folded(static_cast<size_t>(p.num_rows()), 0);
  for (const RowFold& r : rows) {
    folded[static_cast<size_t>(r.i)] = 1;
    out.rows.push_back({r.i, p.row_lb[r.i], p.row_ub[r.i]});
    ++n.folded;
    n.scaled += r.scaled;
    n.folded_rel += (is_finite(r.lb) && side_changed_rel(r.plain_lb, r.lb)) ||
                    (is_finite(r.ub) && side_changed_rel(r.plain_ub, r.ub));
    log.log(3, "  fixed columns: row %d, %d terms of magnitude %.3g in all: sides [%.17g, %.17g], plainly [%.17g, %.17g]\n",
            r.i, r.terms, r.abs_sum, r.lb, r.ub, r.plain_lb, r.plain_ub);
    p.row_lb[r.i] = r.lb;
    p.row_ub[r.i] = r.ub;
  }
  Index to = 0, begin = 0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    const Index end = p.A.end(j);
    const bool drop = is_fixed(p, j);
    const Index kept = to;
    for (Index q = begin; q < end; ++q) {
      if (drop && folded[static_cast<size_t>(p.A.index[q])]) continue;
      p.A.index[to] = p.A.index[q];
      p.A.value[to] = p.A.value[q];
      ++to;
    }
    if (to - kept < end - begin) out.cols.push_back(j);
    begin = end;
    p.A.start[j + 1] = to;
  }
  p.A.index.resize(static_cast<size_t>(to));
  p.A.value.resize(static_cast<size_t>(to));
  if (!count) return out;
  add_fixed_side_counts(n);
  log.log(1, "Fixed columns: folded exactly into the sides of %lld rows, %lld of them moved by more than 1e-9 "
          "(MILP_FIXED_SIDE_EXACT)\n", n.folded, n.folded_rel);
  return out;
}

}  // namespace milp
