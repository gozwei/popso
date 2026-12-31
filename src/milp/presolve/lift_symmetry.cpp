#include "milp/presolve/lift_symmetry.hpp"

#include <algorithm>
#include <cmath>

#include "milp/core/timer.hpp"
#include "milp/search/symmetry.hpp"

namespace milp {

namespace {

constexpr double kMinOrder = 2.0;  // log10 of the smallest group looked at
constexpr double kLoss = 1.0;      // log10 of the factor that counts as losing it

}  // namespace

std::vector<size_t> lift_order(const ProbingResult& pr) {
  std::vector<size_t> order(pr.lifts.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t u, size_t v) {
    const ProbingResult::Lift &a = pr.lifts[u], &b = pr.lifts[v];
    return a.fill != b.fill ? !a.fill : (a.fill && a.score > b.score);
  });
  return order;
}

MipProblem with_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, size_t count) {
  const Index m = q.num_rows();
  std::vector<const ProbingResult::Lift*> lift(m, nullptr);  // the row's lifting (at most one)
  for (size_t k = 0; k < count; ++k) lift[pr.lifts[order[k]].row] = &pr.lifts[order[k]];
  std::vector<double> coef(m, 0.0), amax(m, 0.0);  // of the lifted rows: the lifted column's entry, the largest one
  std::vector<Index> tc, tr;
  std::vector<double> tv;
  for (Index j = 0; j < q.num_cols(); ++j) {
    for (Index p = q.A.begin(j); p < q.A.end(j); ++p) {
      const Index i = q.A.index[p];
      if (lift[i]) amax[i] = std::max(amax[i], std::abs(q.A.value[p]));
      if (lift[i] && lift[i]->col == j) {
        coef[i] = q.A.value[p];
      } else {
        tc.push_back(j), tr.push_back(i), tv.push_back(q.A.value[p]);
      }
    }
  }
  MipProblem l = q;
  for (Index i = 0; i < m; ++i) {
    if (!lift[i]) continue;
    // As PresolveWork::apply_lifts, in <= form: c x + ... <= b.
    const ProbingResult::Lift& f = *lift[i];
    const double s = f.upper ? 1.0 : -1.0;
    double& side = f.upper ? l.row_ub[i] : l.row_lb[i];
    double c = s * coef[i] + (f.one ? f.delta : -f.delta), b = s * side - (f.one ? 0.0 : f.delta);
    if (std::abs(c) <= 1e-9 * amax[i]) {
      if (c < 0.0) b -= c;
      c = 0.0;
    }
    side = s * b;
    if (c != 0.0) tc.push_back(f.col), tr.push_back(i), tv.push_back(s * c);
  }
  l.A = SparseMatrix::from_triplets(q.num_cols(), m, tc, tr, tv);
  return l;
}

LiftChoice choose_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, long long max_fill,
                        double time_left) {
  LiftChoice r;
  for (; r.under_cap < order.size(); ++r.under_cap) {
    const bool fill = pr.lifts[order[r.under_cap]].fill;
    if (fill && max_fill <= 0) break;
    max_fill -= fill;
  }
  r.take = r.under_cap;
  if (order.empty() || !(time_left > 0.0)) return r;
  const Timer timer;
  struct Order {
    double log10 = 0.0;
    bool partial = false;  // the detection stopped early: the group's order is at least this
  };
  auto detect = [&](const MipProblem& p) {
    SymmetryOptions so;
    so.time_limit = std::max(0.0, time_left - timer.elapsed());
    const Symmetry g = detect_symmetry(p, so);
    r.work += g.work;
    r.clock_stop = r.clock_stop || (g.aborted && !g.work_stop);
    return Order{g.log10_order(), g.aborted};
  };
  // A partial group of q serves as it is: what is lost of it is lost of the whole group.
  const Order before = detect(q);
  r.order_before = r.order_capped = r.order_taken = before.log10;
  if (r.clock_stop) return r;
  if (r.order_before < kMinOrder) {
    r.no_group = true;
    return r;
  }
  auto order_with = [&](size_t count) { return count == 0 ? before : detect(with_lifts(q, pr, order, count)); };
  auto lost = [&](const Order& after) { return !after.partial && after.log10 <= r.order_before - kLoss; };
  const Order capped = order_with(r.under_cap);
  r.order_capped = r.order_taken = capped.log10;
  if (r.clock_stop || !lost(capped)) return r;
  r.acts = true;
  auto tied = [&](size_t k) {  // the cap's order cannot tell liftings k - 1 and k apart
    const ProbingResult::Lift &a = pr.lifts[order[k - 1]], &b = pr.lifts[order[k]];
    return a.fill && b.fill && std::abs(a.score - b.score) <= 1e-9 * std::abs(a.score);
  };
  if (r.take < order.size()) {
    while (r.take > 0 && tied(r.take)) --r.take;
  }
  Order taken = capped;
  if (r.take < r.under_cap) taken = order_with(r.take);
  r.order_taken = taken.log10;
  if (lost(taken)) r.take = 0, r.order_taken = r.order_before;
  return r;
}

}  // namespace milp
