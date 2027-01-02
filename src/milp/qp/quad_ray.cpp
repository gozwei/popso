#include "milp/qp/quad_ray.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"

namespace milp {

bool quad_ray_enabled() {
  const char* e = std::getenv("MILP_QUAD_RAY");
  return !(e && *e == '0');
}

int quad_ray_point_level() {
  const char* e = std::getenv("MILP_QUAD_RAY_POINT");
  return e && *e ? std::clamp(std::atoi(e), 0, 3) : 3;  // 3 by default since T-1325, 2 since T-1317
}

bool quad_ray_point_enabled() { return quad_ray_point_level() > 0; }

int quad_ray_product_level() {
  const char* e = std::getenv("MILP_QUAD_RAY_PRODUCT");
  if (!quad_ray_enabled() || (e && *e == '0')) return 0;
  return e && *e ? std::clamp(std::atoi(e), 1, 2) : 2;  // 2 by default since T-1422, 1 since T-1389
}

bool quad_ray_product_enabled() { return quad_ray_product_level() > 0; }

bool quad_ray_switched_enabled() {
  const char* e = std::getenv("MILP_QUAD_RAY_SWITCHED");
  return quad_ray_enabled() && !(e && *e == '0');  // on by default since T-1389
}

namespace {

// Above this many columns in a row's quadratic part only the tangent at its point is added (each tangent is dense in them).
constexpr size_t kAroundCols = 300;
// The refinement of the direction LP's cost: solves at most, the bits of the first cost it goes below (a direction found by
// it falls by more than that share of its terms), and the multiplier from which a row or a column is held at 0.
constexpr int kRefine = 6, kRefineBits = 43;
constexpr double kHeld = 1e-5;
// The most powers of t on a curve (each frees at least one more quadratic row).
constexpr int kCurveLevels = 8;

// The side of a recession row: 0 where the model's side is finite.
double cone_lo(double v) { return is_finite(v) ? 0.0 : -kInf; }
double cone_hi(double v) { return is_finite(v) ? 0.0 : kInf; }

// The LP over a cone of directions: columns within dl, du and rows of M within rl, ru, all 0 or infinite.
struct Cone {
  std::vector<double> dl, du, rl, ru;
};

// Does c^T d fall without end over the cone? Proven: along d (the first n columns). None: no, with the rows' duals in y.
// `cost`: c, 0 for the columns from n on. Takes its arguments by value: the refinement changes them.
QuadRay::Verdict falls(const SparseMatrix& M, Index n, const std::vector<double>& c, std::vector<double> cost, Cone k,
                       const Timer& timer, double time_limit, std::vector<double>& d, std::vector<double>& y) {
  const Index cols = static_cast<Index>(k.dl.size()), all = static_cast<Index>(k.rl.size());
  std::vector<double>&dl = k.dl, &du = k.du, &rl = k.rl, &ru = k.ru;
  std::vector<double> yk;
  y.assign(static_cast<size_t>(all), 0.0);
  // The costs by a power of two to a largest one in [1, 2): the LP's dual tolerance is absolute. A direction whose cost is
  // below that beside its terms (-1/8 of terms of 1e7, where a square's large target is in the linear costs) is optimal at 0
  // all the same. So the cost is refined: with duals y and reduced costs z, c^T d = y^T M d + z^T d, whose terms are >= 0 but
  // for the tolerance; the rows and columns that cost something are held at 0, which leaves the cost c - M^T y of the held
  // rows on the others, summed without rounding error, and the LP is solved for that one, scaled again.
  int first = 0, ex = 0;
  for (int refined = 0;; ++refined) {
    double cmax = 0.0;
    for (Index j = 0; j < cols; ++j) {
      if (dl[j] != du[j]) cmax = std::max(cmax, std::abs(cost[j]));
    }
    if (!std::isfinite(cmax)) return QuadRay::Unknown;
    if (cmax == 0.0 && refined > 0) break;
    const int step = cmax > 0.0 ? -std::ilogb(cmax) : 0;
    ex += step;
    if (refined == 0) first = ex;
    if (refined == kRefine || ex - first > kRefineBits) break;  // what is left is rounding
    for (double& v : cost) v = std::ldexp(v, step);
    DualSimplex lp;
    lp.load(M, cost, dl, du, rl, ru);
    LpOptions o;
    o.time_limit = std::max(0.1, time_limit - timer.elapsed());
    LpStatus st = lp.solve(o);
    if (st == LpStatus::NumericalError) {
      lp.reset_basis();
      o.perturb = false;
      st = lp.solve(o);
    }
    if (st == LpStatus::Unbounded && lp.primal_ray(d)) {
      d.resize(static_cast<size_t>(n));
      ExactSum fall(0.0);
      double size = 0.0;
      for (Index j = 0; j < n; ++j) fall.add_product(c[j], d[j]), size += std::abs(c[j] * d[j]);
      if (refined == 0 || fall.value() < -std::ldexp(size, -kRefineBits)) return QuadRay::Proven;
      d.clear();
      break;
    }
    if (st != LpStatus::Optimal || !lp.row_duals(yk)) {
      // A refinement cut off by the time limit has not looked: no answer (MILP_QUAD_DESCENT; without it, as before).
      if (refined == 0 || (st == LpStatus::TimeLimit && quad_descent_enabled())) return QuadRay::Unknown;
      break;  // the tolerance's answer stands
    }
    for (Index i = 0; i < all; ++i) {
      if (rl[i] != ru[i] && std::abs(yk[i]) > kHeld) rl[i] = ru[i] = 0.0;
      if (rl[i] != ru[i]) yk[i] = 0.0;
      y[i] += std::ldexp(yk[i], -ex);
    }
    for (Index j = 0; j < cols; ++j) {
      ExactSum z(cost[j]);
      for (Index e = M.begin(j); e < M.end(j); ++e) z.add_product(-M.value[e], yk[M.index[e]]);
      cost[j] = z.value();
      if (cost[j] > kHeld ? is_finite(dl[j]) : cost[j] < -kHeld && is_finite(du[j])) dl[j] = du[j] = 0.0;
    }
  }
  return QuadRay::None;
}

}  // namespace

QuadRay quad_ray(const MipProblem& p, Index rows, const SparseMatrix* Q, const std::vector<double>& lb,
                 const std::vector<double>& ub, const std::vector<double>& x, double time_limit) {
  QuadRay r;
  const Index n = p.num_cols();
  // Without the linear check there is no proof.
  if (!p.bilinear.empty() || !DualSimplex::ray_verify_enabled()) return r;
  std::vector<double> dl(static_cast<size_t>(n)), du(static_cast<size_t>(n)), cost(p.cost);
  for (Index j = 0; j < n; ++j) dl[j] = cone_lo(lb[j]), du[j] = cone_hi(ub[j]);
  for (const Implication& im : p.implications) {
    const bool open = static_cast<Index>(x.size()) == n && std::round(x[im.z]) != im.zval;
    if (!open) dl[im.col] = du[im.col] = 0.0;
  }
  std::vector<Index> J, I;
  std::vector<double> V, rl, ru;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.index[k] < rows) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
    }
  }
  for (Index i = 0; i < rows; ++i) rl.push_back(cone_lo(p.row_lb[i])), ru.push_back(cone_hi(p.row_ub[i]));
  const auto new_row = [&](double lo, double hi) {
    rl.push_back(lo), ru.push_back(hi);
    return static_cast<Index>(rl.size()) - 1;
  };
  const auto entry = [&](Index row, Index col, double v) { J.push_back(col), I.push_back(row), V.push_back(v); };
  // Rows S d = 0 of a quadratic form given by its monomials c x_i x_j (S its Hessian), one per column in it.
  std::vector<Index> hess(static_cast<size_t>(n), -1);
  const auto hessian = [&](Index i, Index j, double c) {
    for (const Index k : {i, j}) {
      if (hess[k] < 0) hess[k] = new_row(0.0, 0.0);
    }
    entry(hess[i], j, i == j ? 2.0 * c : c);
    if (i != j) entry(hess[j], i, c);
  };
  if (Q) {
    for (Index j = 0; j < Q->num_major; ++j) {
      for (Index k = Q->begin(j); k < Q->end(j); ++k) hessian(Q->index[k], j, (Q->index[k] == j ? 0.5 : 1.0) * Q->value[k]);
    }
  }
  struct Held {
    Index linear = -1;                          // the row of the linear part
    std::vector<std::pair<Index, Index>> hess;  // (column, its row S d = 0)
  };
  std::vector<Held> held(p.quad_rows.size());
  bool cones = false;
  for (size_t s = 0; s < p.quad_rows.size(); ++s) {
    const QuadRow& q = p.quad_rows[s];
    if (q.cone) {
      cones = true;
      const Index head = new_row(-kInf, 0.0);
      for (const auto& [j, h] : q.cone_h) entry(head, j, -h);
      for (const auto& a : q.cone_a) {
        if (a.empty()) continue;
        const Index size = static_cast<Index>(dl.size());  // a column >= |a_m d|
        dl.push_back(0.0), du.push_back(kInf), cost.push_back(0.0);
        entry(head, size, 1.0);
        for (const double sign : {1.0, -1.0}) {
          const Index row = new_row(-kInf, 0.0);
          for (const auto& [j, v] : a) entry(row, j, sign * v);
          entry(row, size, -1.0);
        }
      }
      continue;
    }
    std::fill(hess.begin(), hess.end(), -1);
    for (size_t k = 0; k < q.qc.size(); ++k) {
      if (q.qc[k] != 0.0) hessian(q.qi[k], q.qj[k], q.qc[k]);
    }
    for (Index j = 0; j < n; ++j) {
      if (hess[j] >= 0) held[s].hess.emplace_back(j, hess[j]);
    }
    held[s].linear = new_row(cone_lo(q.lo), cone_hi(q.hi));
    for (size_t k = 0; k < q.idx.size(); ++k) entry(held[s].linear, q.idx[k], q.val[k]);
  }
  const Index cols = static_cast<Index>(dl.size()), all = static_cast<Index>(rl.size());
  const Timer timer;
  std::vector<double> y;
  Cone cone{std::move(dl), std::move(du), std::move(rl), std::move(ru)};
  r.verdict = falls(SparseMatrix::from_triplets(cols, all, J, I, V), n, p.cost, cost, cone, timer, time_limit, r.d, y);
  if (r.verdict != QuadRay::None) return r;
  if (cones) {
    r.verdict = QuadRay::Unknown;
  } else {
    // No straight direction. A curve: a direction e that costs nothing and gives quadratic rows room (g_s^T e < 0 at
    // S_s e = 0) pays for any d in them, so their rows S_s d = 0 go, and the question is asked again.
    std::vector<size_t> tight;
    for (size_t s = 0; s < held.size(); ++s) {
      const QuadRow& q = p.quad_rows[s];
      if (held[s].linear >= 0 && q.epigraph < 0 && !held[s].hess.empty() && !q.idx.empty() &&
          is_finite(q.lo) != is_finite(q.hi)) {
        tight.push_back(s);
      }
    }
    SparseMatrix M;
    if (!tight.empty()) {
      for (Index j = 0; j < n; ++j) {
        if (p.cost[j] != 0.0) entry(all, j, p.cost[j]);
      }
      cone.rl.push_back(-kInf), cone.ru.push_back(0.0);
      M = SparseMatrix::from_triplets(cols, all + 1, J, I, V);
    }
    std::vector<double> e, unused;
    for (int level = 0; level < kCurveLevels && !tight.empty() && timer.elapsed() < time_limit; ++level) {
      std::vector<double> gain(static_cast<size_t>(n), 0.0);
      for (const size_t s : tight) {
        const QuadRow& q = p.quad_rows[s];
        double largest = 0.0;
        for (const double v : q.val) largest = std::max(largest, std::abs(v));
        if (!(largest > 0.0) || !std::isfinite(largest)) continue;
        const double scale = std::ldexp(is_finite(q.hi) ? 1.0 : -1.0, -std::ilogb(largest));
        for (size_t k = 0; k < q.idx.size(); ++k) gain[q.idx[k]] += scale * q.val[k];
      }
      if (falls(M, n, gain, gain, cone, timer, time_limit, e, unused) != QuadRay::Proven) break;
      const size_t before = tight.size();
      std::erase_if(tight, [&](size_t s) {
        const QuadRow& q = p.quad_rows[s];
        ExactSum g(0.0);
        double size = 0.0;
        for (size_t k = 0; k < q.idx.size(); ++k) {
          g.add_product(q.val[k], e[q.idx[k]]);
          size += std::abs(q.val[k] * e[q.idx[k]]);
        }
        if (!((is_finite(q.hi) ? g.value() : -g.value()) < -std::ldexp(size, -kRefineBits))) return false;
        for (const auto& [j, row] : held[s].hess) cone.rl[row] = -kInf, cone.ru[row] = kInf;
        return true;
      });
      if (tight.size() == before) break;
      if (falls(M, n, p.cost, p.cost, cone, timer, time_limit, r.d, unused) == QuadRay::Proven) {
        r.verdict = QuadRay::Proven;
        r.curve = true;
        return r;
      }
      r.d.clear();
    }
  }
  // c = A^T y + sum_s (S_s w_s + g_s y_s) up to the bounds' reduced costs, y_s <= 0 for an upper side: S_s w_s + g_s y_s =
  // y_s (g_s + S_s v_s) with v_s = w_s / y_s, the gradient of row s at v_s.
  r.at.resize(p.quad_rows.size());
  for (size_t s = 0; s < held.size(); ++s) {
    if (held[s].linear < 0) continue;
    const QuadRow& q = p.quad_rows[s];
    double wmax = 0.0, curved = 0.0, linear = 0.0;
    for (const auto& [j, row] : held[s].hess) wmax = std::max(wmax, std::abs(y[row]));
    double ys = y[held[s].linear];
    if (ys == 0.0 && wmax == 0.0) continue;
    // A multiplier of 0 with w_s != 0 is a limit of tangents ever farther out: g_s y_s at 1e-4 of the size of S_s w_s, or
    // without a linear part any length of v will do. The epigraph's is 1, eta's cost.
    for (const double c : q.qc) curved = std::max(curved, std::abs(c));
    for (const double c : q.val) linear = std::max(linear, std::abs(c));
    const double size = linear > 0.0 ? curved / linear * wmax : wmax;
    if (q.epigraph < 0 && !(std::abs(ys) >= 1e-9 * size)) {
      const double far = linear > 0.0 ? 1e-4 * size : size;
      ys = is_finite(q.hi) ? -far : far;
    }
    r.at[s].assign(static_cast<size_t>(n), 0.0);
    for (const auto& [j, row] : held[s].hess) {
      r.at[s][j] = y[row] / ys;
      if (!std::isfinite(r.at[s][j])) r.at[s][j] = 0.0;
    }
  }
  return r;
}

namespace {

// d by the least multiple k / min |d_int| with k <= 12 that makes its integer columns integral (false: none does).
bool integral_ray(const MipProblem& p, std::vector<double>& d) {
  const Index n = p.num_cols();
  double least = kInf;
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j] && d[j] != 0.0) least = std::min(least, std::abs(d[j]));
  }
  if (!is_finite(least)) return true;
  for (int k = 1; k <= 12; ++k) {
    const double s = k / least;
    bool ok = true;
    for (Index j = 0; j < n && ok; ++j) {
      const double v = d[j] * s;
      ok = !p.is_int[j] || std::abs(v - std::round(v)) <= 1e-9 * std::max(1.0, std::abs(v));
    }
    if (!ok) continue;
    for (Index j = 0; j < n; ++j) d[j] = p.is_int[j] ? std::round(d[j] * s) : d[j] * s;
    return true;
  }
  return false;
}

// A rotated cone sum_k c_k x_k^2 <= k u z + (linear part) with a column z of finite bounds, z >= 0, and u >= 0: with z at
// x[z] a plain convex row. At its upper bound it holds wherever the cone does, at a point's value on the points that share it.
struct Switched {
  Index u = -1, z = -1;
  double gain = 0.0;  // k x[z]
};

// Puts row there; z < 0 and the row unchanged where it is no such cone.
Switched at_switch(const MipProblem& p, const std::vector<double>& x, QuadRow& row) {
  Switched c;
  if (!row.cone || !is_finite(row.hi) || is_finite(row.lo)) return c;
  double k = 0.0;
  for (size_t e = 0; e < row.qc.size(); ++e) {
    if (row.qc[e] == 0.0) continue;
    if (row.qi[e] == row.qj[e]) {
      if (row.qc[e] < 0.0) return {};
      continue;
    }
    if (c.u >= 0 || row.qc[e] > 0.0) return {};
    c.u = row.qi[e], c.z = row.qj[e], k = -row.qc[e];
  }
  if (c.u < 0) return {};
  const auto closed = [&](Index j) { return p.col_lb[j] >= 0.0 && is_finite(p.col_ub[j]); };
  if (!closed(c.z)) std::swap(c.u, c.z);
  if (!closed(c.z) || !(p.col_lb[c.u] >= 0.0)) return {};
  c.gain = k * (p.is_int[c.z] ? std::round(x[c.z]) : x[c.z]);
  for (size_t e = 0; e < row.qc.size(); ++e) {
    if (row.qi[e] != row.qj[e]) row.qc[e] = 0.0;
  }
  row.idx.push_back(c.u), row.val.push_back(-c.gain);
  row.cone = false;
  return c;
}

// x with the products' factors at the bound farther from their value, one after another where the point stays feasible: at
// a factor of 0 the other one moves nothing (cost -z, z <= u y is unbounded, but not along any direction from u = 0).
std::vector<double> factors_moved(const MipProblem& p, std::vector<double> x) {
  for (const Bilinear& b : p.bilinear) {
    for (const Index j : {b.x, b.y}) {
      const double to = std::abs(p.col_ub[j] - x[j]) > std::abs(x[j] - p.col_lb[j]) ? p.col_ub[j] : p.col_lb[j];
      if (!is_finite(to) || to == x[j]) continue;
      std::vector<double> y = x;
      y[j] = to;
      for (const Bilinear& c : p.bilinear) y[c.w] = y[c.x] * y[c.y];
      if (p.max_violation(y) <= 1e-6) x = std::move(y);
    }
  }
  return x;
}

// Above this many products factors_moved is not asked for (it checks the whole point twice for each).
constexpr size_t kMovedProducts = 100;

// Both factors of a product in motion (MILP_QUAD_RAY_PRODUCT=2): w = x y then moves with the square of the step, in the sign
// of d_x d_y, and pays for anything linear. No LP says that, so its directions are asked for one way of every factor.
// A factor's part in a direction is at least 1 / far of its product's: a small one costs the LP its accuracy, a large one the
// directions whose factors cost more than far times what the product gains.
constexpr double kBothFar[] = {1024.0, 1048576.0};

// The sign of w's move per product: the one that no row, bound or cost of p stands against, else that in d, a direction of p
// without the products.
std::vector<int> product_signs(const MipProblem& p, const std::vector<Bilinear>& products, const std::vector<double>& d) {
  std::vector<int> sign;
  for (const Bilinear& b : products) {
    bool up = is_finite(p.col_ub[b.w]) || p.cost[b.w] > 0.0, down = is_finite(p.col_lb[b.w]) || p.cost[b.w] < 0.0;
    const auto side = [&](double v, double lo, double hi) {
      if (v == 0.0) return;
      up = up || is_finite(v > 0.0 ? hi : lo);
      down = down || is_finite(v > 0.0 ? lo : hi);
    };
    for (Index k = p.A.begin(b.w); k < p.A.end(b.w); ++k) side(p.A.value[k], p.row_lb[p.A.index[k]], p.row_ub[p.A.index[k]]);
    for (const QuadRow& q : p.quad_rows) {
      for (size_t k = 0; k < q.idx.size(); ++k) {
        if (q.idx[k] == b.w) side(q.val[k], q.lo, q.hi);
      }
    }
    sign.push_back(up != down ? (down ? 1 : -1) : d[b.w] < 0.0 ? -1 : 1);
  }
  return sign;
}

// Adds to q's rows, for every product whose factors are open for its sign: |d_w| <= far |d_x|, |d_w| <= far |d_y| and
// |d_x| + |d_y| <= far |d_w|, so that w moves exactly if both factors do; lb, ub: open one way for these factors, for one
// open both ways that of `side` first. Every other product moves so too if its factors have got their ways from others (its w
// then in their sign, whatever stands against it), else it is linear: a factor without a way is held at its value in x, of
// two the one between finite bounds, which cannot move anyway.
// False: no product has both factors open.
bool both_factors(MipProblem& q, const std::vector<Bilinear>& products, const std::vector<double>& x, std::vector<int> sign,
                  int side, double far, std::vector<double>& lb, std::vector<double>& ub) {
  std::vector<int> way(static_cast<size_t>(q.num_cols()), 0);
  const auto open = [&](Index j, int s) { return (way[j] == 0 || way[j] == s) && !is_finite(s > 0 ? ub[j] : lb[j]); };
  std::vector<char> moves(products.size(), 0);
  bool any = false;
  for (size_t k = 0; k < products.size(); ++k) {
    const Bilinear& b = products[k];
    for (const int s : {side, -side}) {
      const int t = sign[k] * s;
      if (!open(b.x, s) || !open(b.y, t) || (b.x == b.y && s != t)) continue;
      way[b.x] = s, way[b.y] = t;
      moves[k] = 1, any = true;
      break;
    }
  }
  if (!any) return false;
  for (size_t k = 0; k < products.size(); ++k) {
    const int s = way[products[k].x] * way[products[k].y];
    if (!moves[k] && s != 0) moves[k] = 1, sign[k] = s;
  }
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < q.num_cols(); ++j) {
    for (Index k = q.A.begin(j); k < q.A.end(j); ++k) J.push_back(j), I.push_back(q.A.index[k]), V.push_back(q.A.value[k]);
  }
  Index row = q.num_rows();
  const auto entry = [&](Index col, double v) { J.push_back(col), I.push_back(row), V.push_back(v); };
  const auto end_row = [&](double lo) { q.row_lb.push_back(lo), q.row_ub.push_back(0.0), ++row; };
  for (size_t k = 0; k < products.size(); ++k) {
    const Bilinear& b = products[k];
    if (moves[k]) {
      for (const Index j : {b.x, b.y}) {
        (way[j] > 0 ? lb : ub)[j] = 0.0;  // finite: closed that way
        entry(b.w, sign[k]), entry(j, -far * way[j]), end_row(-kInf);
      }
      for (const Index j : {b.x, b.y}) entry(j, way[j]);
      entry(b.w, -far * sign[k]), end_row(-kInf);
      continue;
    }
    const bool second = way[b.y] == 0 && (way[b.x] != 0 || (is_finite(lb[b.y]) && is_finite(ub[b.y])));
    const Index held = second ? b.y : b.x, other = second ? b.x : b.y;
    lb[held] = ub[held] = 0.0;
    entry(b.w, 1.0);
    if (held != other) entry(other, -(q.is_int[held] ? std::round(x[held]) : x[held]));
    end_row(0.0);
  }
  q.A = SparseMatrix::from_triplets(q.num_cols(), row, J, I, V);
  return true;
}

}  // namespace

QuadRay product_ray(const MipProblem& p, Index rows, const std::vector<std::vector<double>>& points, double time_limit) {
  const Timer timer;
  const auto left = [&] { return time_limit - timer.elapsed(); };
  if (!(left() > 0.0)) return {};
  const Index n = p.num_cols();
  // The model's own rows (the search's tangents follow from the quadratic ones), without the products.
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.index[k] < rows) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
    }
  }
  MipProblem own = p;
  own.A = SparseMatrix::from_triplets(n, rows, J, I, V);
  own.row_lb.resize(static_cast<size_t>(rows)), own.row_ub.resize(static_cast<size_t>(rows));
  own.bilinear.clear();

  // No way down whatever the products are and the switches allow?
  MipProblem q = own;
  q.implications.clear();
  std::vector<Switched> cones(p.quad_rows.size());
  for (size_t s = 0; s < cones.size(); ++s) cones[s] = at_switch(p, p.col_ub, q.quad_rows[s]);
  QuadRay wide = quad_ray(q, rows, nullptr, p.col_lb, p.col_ub, {}, left());
  if (wide.verdict != QuadRay::Proven) {
    // The cone's tangent that is the plain row's at v: where the cone touches, x = v, z at its bound, u = c v^2 / (k z).
    for (size_t s = 0; s < cones.size() && !wide.at.empty(); ++s) {
      if (cones[s].z < 0 || wide.at[s].empty()) continue;
      if (!(cones[s].gain > 0.0)) {  // never on: around the centre
        wide.at[s].clear();
        continue;
      }
      const QuadRow& row = p.quad_rows[s];
      double square = 0.0;
      for (size_t k = 0; k < row.qc.size(); ++k) {
        if (row.qi[k] == row.qj[k]) square += row.qc[k] * wide.at[s][row.qi[k]] * wide.at[s][row.qi[k]];
      }
      wide.at[s][cones[s].z] = p.col_ub[cones[s].z];
      wide.at[s][cones[s].u] = square / cones[s].gain;
    }
    return wide;
  }

  // One: from a feasible point, with its switches. An implication says what its cone says (0 at z = 0), and quad_ray keeps
  // to it, so improving_ray, which refuses implications, may do without.
  MipProblem whole = own;
  whole.bilinear = p.bilinear;
  whole.implications.clear();
  std::vector<double> lb, ub;
  const auto ask = [&](Index m, const std::vector<double>& x) {
    return left() > 0.0 ? quad_ray(q, m, nullptr, lb, ub, x, left()) : QuadRay{};
  };
  const auto hold_products = [&] {
    for (const Bilinear& b : p.bilinear) {
      for (const Index j : {b.x, b.y, b.w}) lb[j] = ub[j] = 0.0;  // finite bounds: no part in a direction
    }
  };
  std::vector<std::vector<double>> from;
  for (const std::vector<double>& x : points) {
    if (static_cast<Index>(x.size()) == n) from.push_back(x);
  }
  const bool any = !from.empty();
  const std::vector<int> signs =
      quad_ray_product_level() > 1 ? product_signs(own, p.bilinear, wide.d) : std::vector<int>();
  if (any && !p.bilinear.empty() && p.bilinear.size() <= kMovedProducts) from.push_back(factors_moved(p, from.front()));
  for (const std::vector<double>& x : from) {
    q = own;
    std::vector<double> held = x;
    if (p.bilinear.empty()) {
      // The points hold within 1e-6 only: a continuous switch that close to its bound may be 0, and then its cone is off.
      for (Index j = 0; j < n; ++j) {
        if (!p.is_int[j] && x[j] - p.col_lb[j] <= 1e-6) held[j] = p.col_lb[j];
      }
    }
    for (QuadRow& row : q.quad_rows) at_switch(p, held, row);
    lb = p.col_lb, ub = p.col_ub;
    QuadRay ray = ask(rows, x);
    if (ray.verdict != QuadRay::Proven) continue;
    if (p.bilinear.empty()) {
      ray.from = x;
      return ray;
    }
    if (!ray.curve) {
      std::vector<double> d = ray.d;
      if (integral_ray(p, d) && improving_ray(whole, x, d)) return ray;
    }
    // Where the products are linear: all their columns held, then one factor of each.
    hold_products();
    ray = ask(rows, x);
    if (ray.verdict == QuadRay::Proven) return ray;
    for (const bool first : {true, false}) {
      lb = p.col_lb, ub = p.col_ub;
      std::vector<Index> Jh = J, Ih = I;
      std::vector<double> Vh = V;
      Index m = rows;
      for (const Bilinear& b : p.bilinear) {  // w = x_i y: the direction's part in w is x_i times that in y
        const Index i = first ? b.x : b.y, j = first ? b.y : b.x;
        lb[i] = ub[i] = 0.0;
        const double at = p.is_int[i] ? std::round(x[i]) : x[i];
        Jh.push_back(b.w), Ih.push_back(m), Vh.push_back(1.0);
        if (at != 0.0 && j != i) Jh.push_back(j), Ih.push_back(m), Vh.push_back(-at);
        ++m;
      }
      q.A = SparseMatrix::from_triplets(n, m, Jh, Ih, Vh);
      q.row_lb.resize(static_cast<size_t>(m), 0.0), q.row_ub.resize(static_cast<size_t>(m), 0.0);
      ray = ask(m, x);
      if (ray.verdict == QuadRay::Proven) return ray;
    }
    if (signs.empty()) continue;
    // Where both factors of a product move.
    double low = 0.0;  // rows on w with the factors' bounds ask that much of far
    for (const Bilinear& b : p.bilinear) low = std::max(low, std::ceil(std::abs(x[b.x]) + std::abs(x[b.y])));
    for (const auto& [size, side] : {std::pair{kBothFar[0], 1}, {kBothFar[0], -1}, {kBothFar[1], 1}, {kBothFar[1], -1}}) {
      const double far = size + low;
      q = own;
      for (QuadRow& row : q.quad_rows) at_switch(p, x, row);
      lb = p.col_lb, ub = p.col_ub;
      if (!both_factors(q, p.bilinear, x, signs, side, far, lb, ub)) break;
      ray = ask(q.num_rows(), x);
      if (ray.verdict != QuadRay::Proven || ray.curve || !integral_ray(p, ray.d)) continue;
      // The square passes what it pays for, at most far |d_x| a step, after far / |d_y| steps: the proof's points start there.
      double least = kInf;
      for (const Bilinear& b : p.bilinear) {
        if (ray.d[b.x] != 0.0 && ray.d[b.y] != 0.0) least = std::min({least, std::abs(ray.d[b.x]), std::abs(ray.d[b.y])});
      }
      if (improving_ray(whole, x, ray.d, std::ceil(far / std::min(least, 1.0)))) return ray;
    }
  }
  if (any) return {};
  // No point is known: a way down from whatever point there is, with the cones and the implications as they are.
  q = own, lb = p.col_lb, ub = p.col_ub;
  hold_products();
  QuadRay ray = ask(rows, {});
  return ray.verdict == QuadRay::Proven ? ray : QuadRay{};
}

bool quad_descent_enabled() {
  const char* e = std::getenv("MILP_QUAD_DESCENT");
  return e && *e && *e != '0';
}

bool no_descent_by_signs(const MipProblem& p, const SparseMatrix& Q, std::vector<double>& lo, std::vector<double>& hi,
                         Index own_rows) {
  const Index n = p.num_cols(), m = own_rows < 0 ? p.num_rows() : std::min(own_rows, p.num_rows());
  lo.resize(static_cast<size_t>(n)), hi.resize(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) lo[j] = cone_lo(p.col_lb[j]), hi[j] = cone_hi(p.col_ub[j]);
  const auto closed = [&] {
    for (Index j = 0; j < n; ++j) {
      if ((p.cost[j] < 0.0 && hi[j] > 0.0) || (p.cost[j] > 0.0 && lo[j] < 0.0)) return false;
    }
    return true;
  };
  if (closed()) return true;
  // The rows of A, then one of Q d = 0 per column.
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.index[k] < m) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
    }
  }
  for (Index j = 0; j < Q.num_major; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      const Index i = Q.index[k];
      J.push_back(j), I.push_back(m + i), V.push_back(Q.value[k]);
      if (i != j) J.push_back(i), I.push_back(m + j), V.push_back(Q.value[k]);
    }
  }
  const SparseMatrix cols = SparseMatrix::from_triplets(n, m + n, J, I, V), rows = cols.transpose();
  // count[side][i]: the columns whose term in row i can be positive (side 1) or negative (side 0).
  const auto can = [&](Index j, double v, int side) { return ((v > 0.0) == (side == 1) ? hi[j] : -lo[j]) > 0.0; };
  std::vector<Index> count[2];
  std::vector<char> queued(static_cast<size_t>(m + n), 1);
  std::vector<Index> queue;
  for (const int side : {0, 1}) count[side].assign(static_cast<size_t>(m + n), 0);
  for (Index i = m + n - 1; i >= 0; --i) {
    queue.push_back(i);
    for (Index k = rows.begin(i); k < rows.end(i); ++k) {
      for (const int side : {0, 1}) count[side][i] += can(rows.index[k], rows.value[k], side);
    }
  }
  const auto close = [&](Index j, bool up) {
    (up ? hi : lo)[j] = 0.0;
    for (Index k = cols.begin(j); k < cols.end(j); ++k) {
      const Index i = cols.index[k];
      --count[(cols.value[k] > 0.0) == up ? 1 : 0][i];
      if (!queued[i]) queued[i] = 1, queue.push_back(i);
    }
  };
  while (!queue.empty()) {
    const Index i = queue.back();
    queue.pop_back();
    queued[i] = 0;
    for (const int side : {0, 1}) {
      // The row's sum must not be negative (side 1: a finite lower side) or not positive (side 0: a finite upper side).
      if (i < m && !is_finite(side == 1 ? p.row_lb[i] : p.row_ub[i])) continue;
      if (count[side][i] > 1 || count[1 - side][i] == 0) continue;
      // Without a term of that sign the others are 0; with one column's only, that column's term has that sign.
      const bool none = count[side][i] == 0;
      for (Index k = rows.begin(i); k < rows.end(i); ++k) {
        const Index j = rows.index[k];
        const double v = rows.value[k];
        if (can(j, v, 1 - side) && (none || can(j, v, side))) close(j, (v > 0.0) == (side == 0));
      }
    }
  }
  return closed();
}

int bounding_tangents(MipProblem& p, const QuadRay& ray, const std::vector<double>& centre, int round) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<double> grad(static_cast<size_t>(n), 0.0);
  std::vector<std::pair<Index, double>> g;
  std::vector<Index> J, I;
  std::vector<double> V;
  Index row = m;
  const auto tangent = [&](const QuadRow& q, const std::vector<double>& v) {
    double rhs = 0.0;
    if (q.epigraph >= 0) {  // without rounding error, the side rounded up
      QuadRow e = q;
      e.exact = true;
      if (!e.linearize(v.data(), grad, g, rhs)) return;
    } else {
      if (!q.linearize(v.data(), grad, g, rhs)) return;
    }
    if (q.epigraph < 0 && !(q.cone && q.cone_own_side)) {
      // The side is a sum of terms that cancel: what their rounding can have taken from it.
      double size = std::abs(q.cone_h0) + std::sqrt(q.cone_gamma) + (is_finite(q.hi) ? std::abs(q.hi) : 0.0) +
                    (is_finite(q.lo) ? std::abs(q.lo) : 0.0);
      for (const double b : q.cone_b) size += std::abs(b);
      for (const auto& [j, c] : g) size += std::abs(c * v[j]);
      if (!q.cone) size += q.magnitude(v.data());
      rhs += 4.0 * (static_cast<double>(q.qc.size() + q.idx.size()) + 4.0) * std::numeric_limits<double>::epsilon() * size;
    }
    for (const auto& [j, c] : g) J.push_back(j), I.push_back(row), V.push_back(c);
    ++row;
    p.row_lb.resize(static_cast<size_t>(row), -kInf);
    p.row_ub.resize(static_cast<size_t>(row), kInf);
    p.row_ub.back() = rhs;  // not push_back(rhs): gcc 15 takes the reference for a dangling one (-Wdangling-pointer)
  };
  for (size_t s = 0; s < p.quad_rows.size(); ++s) {
    const QuadRow& q = p.quad_rows[s];
    const bool own = s < ray.at.size() && !ray.at[s].empty();
    std::vector<double> v = own ? ray.at[s] : centre;
    v.resize(static_cast<size_t>(n), 0.0);
    tangent(q, v);
    std::vector<Index> cols(q.qi);
    cols.insert(cols.end(), q.qj.begin(), q.qj.end());
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    if (cols.size() > kAroundCols) continue;
    for (const Index j : cols) {
      const double vj = v[j], step = std::pow(1e3, round) * std::max(1.0, std::abs(vj));
      for (const double side : {step, -step}) {
        v[j] = vj + side;
        tangent(q, v);
      }
      v[j] = vj;
    }
  }
  if (row == m) return 0;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
  }
  p.A = SparseMatrix::from_triplets(n, row, J, I, V);
  return static_cast<int>(row - m);
}

double objective_rounding(const MipProblem& p, const std::vector<double>& x) {
  double size = std::abs(p.offset);
  for (Index j = 0; j < p.num_cols(); ++j) size += std::abs(p.cost[j] * x[j]);
  for (const QuadRow& q : p.quad_rows) {
    if (q.epigraph < 0) continue;
    for (size_t k = 0; k < q.qc.size(); ++k) size += std::abs(q.qc[k] * x[q.qi[k]] * x[q.qj[k]]);
  }
  return std::numeric_limits<double>::epsilon() * size;
}

}  // namespace milp
