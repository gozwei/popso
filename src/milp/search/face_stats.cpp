#include "milp/search/face_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

#include "milp/core/work.hpp"

namespace milp {

namespace {

bool integral(double v, double itol) {
  const double f = v - std::floor(v);
  return f <= itol || f >= 1.0 - itol;
}

int fractional(const std::vector<char>& is_int, const double* x, double itol) {
  int n = 0;
  for (size_t j = 0; j < is_int.size(); ++j) n += is_int[j] && !integral(x[j], itol);
  return n;
}

}  // namespace

int face_integral(const std::vector<Index>& cols, const std::vector<double>& x, double itol) {
  int n = 0;
  for (Index j : cols) n += static_cast<size_t>(j) < x.size() && integral(x[static_cast<size_t>(j)], itol);
  return n;
}

FaceSample face_sample(const DualSimplex& lp, const std::vector<char>& is_int, const Tolerances& tol, long long lp_work) {
  FaceSample s;
  long long spent = 0;
  work::Collect collect(&spent);
  const auto copy = std::make_unique<DualSimplex>(lp);
  DualSimplex& c = *copy;
  c.set_weight_threads(1);
  c.set_work_limit(-1);
  const Index n = c.num_cols(), m = c.num_rows();
  for (Index k = 0; k < n + m; ++k) {
    if (c.status(k) == VarStatus::Basic || c.var_lower(k) == c.var_upper(k)) continue;
    ++s.nonbasic;
    if (std::abs(c.reduced_cost(k)) <= 1e-9) ++s.zero;
  }
  for (Index j = 0; j < n; ++j) s.ints += is_int[j] && c.col_lower(j) < c.col_upper(j);
  const double itol = tol.integrality, z0 = c.objective();
  s.frac = fractional(is_int, c.x(), itol);
  s.lp_work = std::max(0LL, lp_work);
  LpOptions o;
  o.tol = tol;
  s.moves.budget = s.lp_work;
  // The pivot limit of the root cut loop's calls (cut_loop.cpp).
  c.degenerate_moves(is_int, o, std::max<long long>(200, 10LL * s.frac), s.lp_work, nullptr, &s.moves);
  // No row or no factorization: no moves, the LP's own point.
  for (std::vector<double>* x : {&s.moves.within.x, &s.moves.end.x}) {
    if (x->empty()) x->assign(c.x(), c.x() + n);
  }
  s.frac_within = fractional(is_int, s.moves.within.x.data(), itol);
  s.frac_end = fractional(is_int, s.moves.end.x.data(), itol);
  const long long w0 = c.work(), i0 = c.iterations();
  o.iteration_limit = 1000;
  s.again = c.solve(o);
  s.again_work = c.work() - w0, s.again_iters = c.iterations() - i0;
  s.again_x.assign(c.x(), c.x() + n);
  s.frac_again = fractional(is_int, s.again_x.data(), itol);
  s.again_shift = s.again == LpStatus::Optimal ? c.objective() - z0 : 0.0;
  return s;
}

std::string FaceSample::line(const std::vector<Index>& cands, double itol) const {
  char buf[512];
  std::snprintf(buf, sizeof buf, "nonbasic=%lld zero=%lld ints=%d frac=%d lpwork=%lld setup=%lld cands=%d",
                static_cast<long long>(nonbasic), static_cast<long long>(zero), ints, frac, lp_work, moves.setup,
                static_cast<int>(cands.size()));
  std::string s = buf;
  const auto point = [&](const char* name, const DualSimplex::MoveTrace::Point& p, int left) {
    std::snprintf(buf, sizeof buf, " | %s work=%lld pivots=%lld flips=%lld swaps=%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld"
                  " frac=%d gone=%d", name, p.work, p.pivots, p.flips, p.swaps[0][0], p.swaps[0][1], p.swaps[0][2],
                  p.swaps[1][0], p.swaps[1][1], p.swaps[1][2], p.swaps[2][0], p.swaps[2][1], p.swaps[2][2], left,
                  face_integral(cands, p.x, itol));
    s += buf;
  };
  point("within", moves.within, frac_within);
  point("end", moves.end, frac_end);
  std::snprintf(buf, sizeof buf, " | again status=%d work=%lld iters=%lld frac=%d gone=%d shift=%.3g",
                static_cast<int>(again), again_work, again_iters, frac_again, face_integral(cands, again_x, itol),
                again_shift);
  return s + buf;
}

}  // namespace milp
