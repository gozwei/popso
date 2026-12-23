// T-0978: MILP_CANCEL_AGG (cuts/cancel_agg.hpp; off by default), the row sums in which the continuous columns cancel.
// The family is pg5_34's structure: items with a least and a largest load over a few capacities, continuous amounts
// x_ik, a binary per item, integers beside the binaries in the capacities, columns that do not cancel, noise rows. An
// integer assignment is feasible if the amounts exist: a transportation problem, decided in closed form (minimum cut).
//  - every source row is recomputed as the combination of its rows in exact arithmetic, and holds at every feasible
//    assignment; the two controls (a row taken with the multiplier of the wrong sign, a left-over column replaced by
//    its other bound) are refused by the first check and cut feasible assignments off;
//  - every cut made from them holds at every feasible assignment;
//  - solve() with the switch finds the enumerated optimum.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cancel_agg.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

int iters(int base) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_TEST_SCALE");
  return v ? base * std::max(1, std::atoi(v)) : base;
}

struct SwitchOverride {
  ~SwitchOverride() { set_cancel_agg(-1); }
};

MipProblem problem_of(const Model& m) {
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  return p;
}

struct Instance {
  Model m;
  std::vector<std::vector<double>> points;  // the feasible assignments (a full vector, continuous columns 0)
  double optimum = kInf;                    // only integer columns have costs
  bool decimal = false;                     // rows scaled by decimals: the data is rounded
};

Instance make_instance(std::mt19937& rng) {
  auto pick = [&](std::initializer_list<double> v) { return v.begin()[rng() % v.size()]; };
  auto range = [&](int lo, int hi) {
    return static_cast<double>(lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)));
  };
  Instance out;
  out.decimal = rng() % 4 == 0;
  auto row_scale = [&] {
    return out.decimal ? pick({1.0, 23.99, 0.1, 1.7}) : pick({1.0, 1.0, 2.0, 0.5, 3.0, -1.0, -2.0});
  };
  const int items = 3 + static_cast<int>(rng() % 6), caps = 2 + static_cast<int>(rng() % 3);
  ModelBuilder b;
  // Amounts in the units of the loads: x'_ik = a_ik x_ik <= u_ik (0: no such column).
  std::vector<double> least(items), most(items), cap(caps);
  std::vector<std::vector<double>> a(items, std::vector<double>(caps)), u(items, std::vector<double>(caps, 1e6));
  double load = 0.0;
  for (int i = 0; i < items; ++i) {
    least[i] = range(5, 30), most[i] = least[i] + (rng() % 5 == 0 ? 0.0 : range(1, 25));
    load += least[i];
  }
  const double part = 0.35 + 0.1 * static_cast<double>(rng() % 6);
  for (int k = 0; k < caps; ++k) cap[k] = std::max(4.0, std::round(load * part / caps) + range(-3, 3));
  std::vector<Index> z(items);
  std::vector<double> cost;
  auto int_col = [&](const char* name, double c, double hi) {
    cost.push_back(c);
    return b.add_col(name, c, 0.0, hi, hi == 1.0 ? VarType::Binary : VarType::Integer);
  };
  for (int i = 0; i < items; ++i) z[i] = int_col("z", -range(1, 20), 1.0);
  const bool has_n = rng() % 2 == 0, has_y = rng() % 2 == 0;
  const Index n = has_n ? int_col("n", -range(1, 6), 3.0) : -1;
  const Index y = has_y ? int_col("y", range(0, 4), 1.0) : -1;
  std::vector<double> use(caps, 0.0);
  std::vector<std::vector<Index>> x(items, std::vector<Index>(caps, -1));
  for (int i = 0; i < items; ++i) {
    for (int k = 0; k < caps; ++k) {
      if (rng() % 8 == 0 && k != i % caps) {
        u[i][k] = 0.0;
        continue;
      }
      a[i][k] = pick({1.0, 1.0, 2.0, 3.0, 0.5, 1.5});
      const int kind = static_cast<int>(rng() % 5);
      if (kind == 0) u[i][k] = range(4, 20);  // x' <= u z: a row of two entries, a variable bound
      x[i][k] = b.add_col("x", 0.0, 0.0, kind == 1 || out.decimal ? 128.0 : kInf);
      if (kind == 0) {
        const Index r = b.add_row("arc", -kInf, 0.0);
        b.add_coef(r, x[i][k], a[i][k]), b.add_coef(r, z[i], -u[i][k]);
      }
    }
  }
  using Terms = std::vector<std::pair<Index, double>>;
  auto add_scaled = [&](const char* name, double s, double lo, double hi, const Terms& t) {
    const auto times = [&](double v) { return is_finite(v) ? s * v : (s > 0 ? v : -v); };
    const Index r = b.add_row(name, s > 0 ? times(lo) : times(hi), s > 0 ? times(hi) : times(lo));
    for (const auto& [j, v] : t) b.add_coef(r, j, s * v);
  };
  for (int i = 0; i < items; ++i) {
    std::vector<std::pair<Index, double>> t;
    for (int k = 0; k < caps; ++k) {
      if (x[i][k] >= 0) t.emplace_back(x[i][k], a[i][k]);
    }
    t.emplace_back(z[i], 0.0);
    t.back().second = -least[i];
    if (least[i] == most[i]) {
      add_scaled("load", row_scale(), 0.0, 0.0, t);
      continue;
    }
    add_scaled("least", row_scale(), 0.0, kInf, t);
    t.back().second = -most[i];
    if (rng() % 6 != 0) add_scaled("most", row_scale(), -kInf, 0.0, t);
    else most[i] = 1e6;
  }
  // Left-over columns: e w in one capacity, w in [lo, hi] or w <= 6 y.
  std::vector<double> gain(caps, 0.0), gain_y(caps, 0.0);
  for (int k = 0; k < caps; ++k) {
    std::vector<std::pair<Index, double>> t;
    for (int i = 0; i < items; ++i) {
      if (x[i][k] >= 0) t.emplace_back(x[i][k], a[i][k]);
    }
    if (has_n && rng() % 3 != 0) use[k] = range(1, 6), t.emplace_back(n, use[k]);
    if (rng() % 3 == 0) {
      const double e = pick({-1.0, -2.0, 1.0, 2.0}), lo = range(0, 2), hi = lo + range(1, 5);
      if (has_y && e < 0 && rng() % 2) {
        const Index w = b.add_col("w", 0.0, 0.0, 6.0), r = b.add_row("open", -kInf, 0.0);
        b.add_coef(r, w, 1.0), b.add_coef(r, y, -6.0);
        t.emplace_back(w, e), gain_y[k] = -e * 6.0;
      } else {
        t.emplace_back(b.add_col("w", 0.0, lo, hi), e);
        gain[k] = e < 0 ? -e * hi : -e * lo;
      }
    }
    add_scaled("cap", row_scale(), -kInf, cap[k], t);
  }
  // Noise: a row over the binaries, one with continuous columns of its own, one that holds an amount a third time.
  std::vector<double> noise(items, 0.0);
  double noise_rhs = 1e6;
  if (rng() % 2) {
    noise_rhs = 3.0;
    const Index r = b.add_row("noise", -kInf, noise_rhs);
    for (int i = 0; i < items; ++i) noise[i] = range(0, 2), b.add_coef(r, z[i], noise[i]);
  }
  if (rng() % 2) {
    const Index r = b.add_row("own", 1.0, kInf);
    b.add_coef(r, b.add_col("q", 0.0, 0.0, 5.0), 1.0), b.add_coef(r, b.add_col("q", 0.0, 0.0, 5.0), 2.0);
    b.add_coef(r, z[0], 1.0);
  }
  if (rng() % 4 == 0) {
    const Index r = b.add_row("third", -kInf, 5000.0);
    for (int i = 0; i < 2; ++i) b.add_coef(r, x[i][i % caps], 1.0 + i);
  }
  out.m = b.build();

  std::vector<double> pt(static_cast<size_t>(out.m.num_cols()), 0.0);
  for (int mask = 0; mask < (1 << items); ++mask) {
    double act = 0.0, zcost = 0.0;
    for (int i = 0; i < items; ++i) {
      pt[z[i]] = mask >> i & 1;
      act += noise[i] * pt[z[i]], zcost += cost[i] * pt[z[i]];
    }
    if (act > noise_rhs) continue;
    for (int vn = 0; vn <= (has_n ? 3 : 0); ++vn) {
      for (int vy = 0; vy <= (has_y ? 1 : 0); ++vy) {
        // Every set S of capacities takes what the others cannot bring: sum_i (L_i - sum_{k not in S} u_ik)^+ <= c(S).
        bool ok = true;
        for (int s = 0; s < (1 << caps) && ok; ++s) {
          double room = 0.0, need = 0.0;
          for (int k = 0; k < caps; ++k) {
            const double c = cap[k] - use[k] * vn + gain[k] + gain_y[k] * vy;
            if (c < 0.0) ok = false;
            if (s >> k & 1) room += c;
          }
          for (int i = 0; i < items; ++i) {
            double rest = pt[z[i]] * least[i];
            for (int k = 0; k < caps; ++k) rest -= s >> k & 1 ? 0.0 : pt[z[i]] * u[i][k];
            need += std::max(0.0, rest);
          }
          ok = ok && need <= room;
        }
        if (!ok) continue;
        if (has_n) pt[n] = vn;
        if (has_y) pt[y] = vy;
        out.points.push_back(pt);
        out.optimum = std::min(out.optimum, zcost + (has_n ? cost[n] * vn : 0.0) + (has_y ? cost[y] * vy : 0.0));
      }
    }
  }
  return out;
}

// The row that the terms and the replacements stand for, recomputed exactly from the problem: "" if r is that row and
// every side and every bound in it is one that the problem has, else what is wrong. exact: the model's data is, so no
// number of the sum may be rounded either.
std::string wrong_with(const MipProblem& p, const CancelAggRow& r, bool exact) {
  const SparseMatrix R = p.A.transpose();
  const Index n = p.num_cols();
  std::vector<milp_test::ExactSum> sum(static_cast<size_t>(n));
  std::vector<double> big(static_cast<size_t>(n), 0.0);
  milp_test::ExactSum rhs;
  double rhs_size = 1.0;
  const auto near = [&](const milp_test::ExactSum& s, double v, double size) {
    milp_test::ExactSum d = s;
    d.add(-v);
    return exact ? d.sign() == 0 : std::abs(d.value()) <= 1e-13 * size;
  };
  if (r.rows.size() < 2) return "fewer than two rows";
  for (const CancelAggRow::Term& t : r.rows) {
    if (!(std::abs(t.mult) > 0.0)) return "a multiplier of 0";
    const double side = t.mult > 0 ? p.row_ub[t.row] : p.row_lb[t.row];
    if (!is_finite(side)) return "a multiplier of the wrong sign for its row";
    rhs.add(t.mult, side);
    rhs_size = std::max(rhs_size, std::abs(t.mult * side));
    for (Index k = R.begin(t.row); k < R.end(t.row); ++k) {
      sum[R.index[k]].add(t.mult, R.value[k]);
      big[R.index[k]] = std::max(big[R.index[k]], std::abs(t.mult * R.value[k]));
    }
  }
  std::vector<char> left(static_cast<size_t>(n), 0), replaced(static_cast<size_t>(n), 0);
  for (size_t k = 0; k < r.idx.size(); ++k) {
    left[r.idx[k]] = 1;
    if (!near(sum[r.idx[k]], r.val[k], big[r.idx[k]])) return "a coefficient that is not its rows' sum";
  }
  Index cancelled = 0;
  for (Index j = 0; j < n; ++j) {
    if (left[j] || big[j] == 0.0) continue;
    cancelled += !p.is_int[j] && p.col_lb[j] < p.col_ub[j];
    if (sum[j].sign() == 0) continue;
    const double v = sum[j].value(), bound = v > 0 ? p.col_lb[j] : p.col_ub[j];
    if (exact || std::abs(v) > 1e-9 * big[j] || !is_finite(bound)) return "a column missing that does not cancel";
    rhs.add(-v, bound);
  }
  if (cancelled != r.cancelled || cancelled < 1) return "a wrong count of cancelled columns";
  if (!near(rhs, r.rhs, rhs_size)) return "a wrong right side";
  // The reduced row: only the order of the source rows and the test for a redundant one read it, and a variable bound's
  // quotient (x <= 2 / 3 z) is rounded in it.
  const auto close = [](milp_test::ExactSum s, double v, double size) {
    s.add(-v);
    return std::abs(s.value()) <= 1e-13 * size;
  };
  std::vector<milp_test::ExactSum> red(static_cast<size_t>(n));
  for (size_t k = 0; k < r.idx.size(); ++k) {
    if (p.is_int[r.idx[k]]) red[r.idx[k]].add(r.val[k]), replaced[r.idx[k]] = 1;
  }
  milp_test::ExactSum red_rhs;
  red_rhs.add(r.rhs);
  for (const CancelAggRow::Subst& s : r.subst) {
    if (p.is_int[s.col] || !left[s.col] || replaced[s.col]) return "a replacement of a column that is not left over";
    replaced[s.col] = 1;
    const auto at = std::lower_bound(r.idx.begin(), r.idx.end(), s.col) - r.idx.begin();
    if (s.val != r.val[at]) return "a replacement with another coefficient";
    bool known = false;
    if (s.y < 0) {
      known = is_finite(s.constant) && s.coef == 0.0 && s.constant == (s.val > 0 ? p.col_lb[s.col] : p.col_ub[s.col]);
    } else if (s.val < 0) {
      for (Index k = p.A.begin(s.col); k < p.A.end(s.col) && !known; ++k) {
        const Index i = p.A.index[k];
        const double c = p.A.value[k], side = c > 0 ? p.row_ub[i] : p.row_lb[i];
        if (R.end(i) - R.begin(i) != 2 || !is_finite(side)) continue;
        const Index other = R.index[R.begin(i)] == s.col ? R.begin(i) + 1 : R.begin(i);
        known = R.index[other] == s.y && side / c == s.constant && -R.value[other] / c == s.coef;
      }
      red[s.y].add(s.val, s.coef);
    }
    if (!known) return "a left-over column replaced by the wrong bound";
    red_rhs.add(-s.val, s.constant);
  }
  for (size_t k = 0; k < r.idx.size(); ++k) {
    if (!replaced[r.idx[k]]) return "a left-over column without a replacement";
  }
  for (size_t k = 0; k < r.red_idx.size(); ++k) {
    const double v = r.red_val[k];
    if (!close(red[r.red_idx[k]], v, std::max(1.0, std::abs(v)))) return "a wrong reduced coefficient";
    red[r.red_idx[k]] = milp_test::ExactSum();
  }
  for (Index j = 0; j < n; ++j) {
    if (!close(red[j], 0.0, 1.0)) return "a reduced coefficient missing";
  }
  return close(red_rhs, r.red_rhs, std::max(rhs_size, std::abs(r.red_rhs))) ? "" : "a wrong reduced right side";
}

// By how much the reduced row is missed at the worst of the points (> 0: it cuts one off).
double worst_miss(const CancelAggRow& r, const std::vector<std::vector<double>>& points) {
  double worst = -kInf;
  for (const std::vector<double>& x : points) {
    milp_test::ExactSum s;
    for (size_t k = 0; k < r.red_idx.size(); ++k) s.add(r.red_val[k], x[r.red_idx[k]]);
    s.add(-r.red_rhs);
    worst = std::max(worst, s.value());
  }
  return worst;
}

// r's sum computed again from its terms and replacements as they are, right or wrong (the controls): a term whose side
// is infinite takes the row's other side.
CancelAggRow summed_again(const MipProblem& p, const CancelAggRow& r) {
  CancelAggRow o;
  o.rows = r.rows, o.subst = r.subst;
  const SparseMatrix R = p.A.transpose();
  std::map<Index, double> sum, red;
  for (const CancelAggRow::Term& t : r.rows) {
    const double side = t.mult > 0 ? p.row_ub[t.row] : p.row_lb[t.row];
    o.rhs += t.mult * (is_finite(side) ? side : t.mult > 0 ? p.row_lb[t.row] : p.row_ub[t.row]);
    for (Index k = R.begin(t.row); k < R.end(t.row); ++k) sum[R.index[k]] += t.mult * R.value[k];
  }
  o.red_rhs = o.rhs;
  for (const auto& [j, v] : sum) {
    if (std::abs(v) < 1e-9) {
      o.cancelled += !p.is_int[j];
      continue;
    }
    o.idx.push_back(j), o.val.push_back(v), o.scale.push_back(std::abs(v));
    if (p.is_int[j]) red[j] += v;
  }
  for (const CancelAggRow::Subst& s : r.subst) {
    o.red_rhs -= s.val * s.constant;
    if (s.y >= 0) red[s.y] += s.val * s.coef;
  }
  for (const auto& [j, v] : red) {
    if (v != 0.0) o.red_idx.push_back(j), o.red_val.push_back(v);
  }
  return o;
}

// The largest violation of the cut over the feasible points: at every assignment for a cut on integer columns, else
// with the best amounts (an LP) at the assignments where its integer part is largest.
double worst_violation(const MipProblem& p, const Cut& c, const std::vector<std::vector<double>>& points) {
  std::vector<double> obj(static_cast<size_t>(p.num_cols()), 0.0);
  bool continuous = false;
  for (size_t k = 0; k < c.idx.size(); ++k) {
    if (!p.is_int[c.idx[k]]) continuous = true, obj[c.idx[k]] = -c.val[k];
  }
  std::vector<std::pair<double, size_t>> order;
  for (size_t t = 0; t < points.size(); ++t) {
    double act = -c.rhs;
    for (size_t k = 0; k < c.idx.size(); ++k) act += p.is_int[c.idx[k]] ? c.val[k] * points[t][c.idx[k]] : 0.0;
    order.emplace_back(-act, t);
  }
  std::sort(order.begin(), order.end());
  if (order.empty()) return -kInf;
  if (!continuous) return -order[0].first;
  double worst = -kInf;
  for (size_t t = 0; t < order.size() && t < 40; ++t) {
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.is_int[j]) lb[j] = ub[j] = points[order[t].second][j];
    }
    DualSimplex lp;
    lp.load(p.A, obj, lb, ub, p.row_lb, p.row_ub);
    LpOptions o;
    o.perturb = false;
    if (lp.solve(o) == LpStatus::Optimal) worst = std::max(worst, -lp.objective() - order[t].first);
  }
  return worst;
}

}  // namespace

// Every source row of the family is its rows' exact combination and holds at every feasible assignment; the controls
// fail both ways.
TEST(cancel_agg_rows_exact) {
  std::mt19937 rng(20261221);
  int models = 0, fired = 0, rows = 0, exact_rows = 0, bad = 0, missed = 0, tight = 0;
  int sign_controls = 0, sign_caught = 0, sign_cut = 0, bound_controls = 0, bound_caught = 0, bound_cut = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(1500, 15)); ++t) {
    const Instance f = make_instance(rng);
    if (f.points.empty()) continue;
    ++models;
    const MipProblem p = problem_of(f.m);
    const CancelAggRows found = detect_cancel_agg(p);
    fired += !found.rows.empty();
    for (const CancelAggRow& r : found.rows) {
      ++rows, exact_rows += !f.decimal;
      const std::string why = wrong_with(p, r, !f.decimal);
      const double miss = worst_miss(r, f.points);
      if (!why.empty() && ++bad <= 5) std::fprintf(stderr, "  model %d: %s\n", t, why.c_str());
      if (miss > 1e-9 && ++missed <= 5) std::fprintf(stderr, "  model %d: a feasible point cut off by %g\n", t, miss);
      tight += miss > -1e-9;
      // A row of a node taken with its other side's row: the continuous part still cancels.
      for (size_t k = 0; k < r.rows.size(); ++k) {
        const SparseMatrix R = p.A.transpose();
        const auto entries = [&](Index i) {
          std::map<Index, double> e;
          for (Index q = R.begin(i); q < R.end(i); ++q) {
            if (!p.is_int[R.index[q]]) e[R.index[q]] = R.value[q];
          }
          return e;
        };
        const std::map<Index, double> own = entries(r.rows[k].row);
        CancelAggRow w = r;
        bool made = false;
        for (Index i = 0; i < p.num_rows() && !made; ++i) {
          const std::map<Index, double> e = entries(i);
          if (i == r.rows[k].row || e.size() != own.size() || e.size() < 2) continue;
          const double ratio = own.begin()->second / e.begin()->second;
          made = std::equal(own.begin(), own.end(), e.begin(), [&](const auto& u, const auto& v) {
            return u.first == v.first && std::abs(u.second - ratio * v.second) < 1e-9;
          });
          if (made) w.rows[k] = {i, r.rows[k].mult * ratio};
        }
        if (!made) continue;
        std::sort(w.rows.begin(), w.rows.end(), [](const auto& u, const auto& v) { return u.row < v.row; });
        w = summed_again(p, w);
        ++sign_controls;
        sign_caught += !wrong_with(p, w, false).empty();
        sign_cut += worst_miss(w, f.points) > 1e-6;
      }
      for (size_t k = 0; k < r.subst.size(); ++k) {
        CancelAggRow w = r;
        CancelAggRow::Subst& s = w.subst[k];
        s.y = -1, s.coef = 0.0, s.constant = s.val > 0 ? p.col_ub[s.col] : p.col_lb[s.col];
        if (!is_finite(s.constant)) continue;
        w = summed_again(p, w);
        ++bound_controls;
        bound_caught += !wrong_with(p, w, false).empty();
        bound_cut += worst_miss(w, f.points) > 1e-6;
      }
    }
  }
  std::printf("  row sums: %d models, %d with a source row, %d rows (%d of exact data), %d wrong, %d cut a feasible "
              "point off, %d tight at one\n  controls: wrong sign %d (%d refused, %d cut a feasible point off), wrong "
              "bound %d (%d refused, %d cut a feasible point off)\n",
              models, fired, rows, exact_rows, bad, missed, tight, sign_controls, sign_caught, sign_cut, bound_controls,
              bound_caught, bound_cut);
  CHECK_EQ(bad, 0);
  CHECK_EQ(missed, 0);
  CHECK(fired * 2 > models);
  CHECK_EQ(sign_caught, sign_controls);
  CHECK_EQ(bound_caught, bound_controls);
  CHECK(sign_cut > milp_test::sanitized_count(100, 100));
  CHECK(bound_cut > milp_test::sanitized_count(20, 20));
}

// Every cut made from the source rows holds at every feasible assignment, at the LP's point and at random points.
TEST(cancel_agg_cuts_valid) {
  std::mt19937 rng(978);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int models = 0, at_lp = 0, cuts = 0, on_ints = 0, invalid = 0;
  for (int t = 0; t < iters(milp_test::sanitized_count(600, 15)); ++t) {
    const Instance f = make_instance(rng);
    if (f.points.empty()) continue;
    const MipProblem p = problem_of(f.m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions()) != LpStatus::Optimal) continue;
    ++models;
    CutData data;
    data.build(p);
    const std::unique_ptr<Separator> sep = make_cancel_agg_separator();
    for (int pt = 0; pt < 6; ++pt) {
      std::vector<double> xs(lp.x(), lp.x() + p.num_cols() + lp.num_rows());
      for (Index j = 0; pt > 0 && j < p.num_cols(); ++j) {
        if (p.is_int[j]) xs[j] = p.col_lb[j] + (p.col_ub[j] - p.col_lb[j]) * (rng() % 3 ? U(rng) : 1.0);
      }
      const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, pt + 1};
      std::vector<Cut> made;
      sep->separate(ctx, made);
      for (Cut& c : made) {
        if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
        CHECK(std::strcmp(c.origin, "cagg") == 0);
        ++cuts, at_lp += pt == 0;
        on_ints += std::all_of(c.idx.begin(), c.idx.end(), [&](Index j) { return p.is_int[j] != 0; });
        const double v = worst_violation(p, c, f.points);
        if (v > 1e-6 * std::max(1.0, std::abs(c.rhs)) && ++invalid <= 5) {
          std::fprintf(stderr, "  model %d point %d: a feasible point cut off by %g\n", t, pt, v);
        }
      }
    }
  }
  std::printf("  cuts from row sums: %d models, %d cuts (%d at the LP's point, %d on integer columns only), %d "
              "invalid\n",
              models, cuts, at_lp, on_ints, invalid);
  CHECK(cuts > milp_test::sanitized_count(300, 60));
  CHECK_EQ(invalid, 0);
}

// solve() with the switch finds the enumerated optimum, with and without presolve.
TEST(cancel_agg_solve_enumerated) {
  SwitchOverride restore;
  std::mt19937 rng(34);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.mip_rel_gap = params.mip_abs_gap = 1e-9;
  int solved = 0, bad = 0;
  const CancelAggCounts c0 = cancel_agg_counts();
  for (int t = 0; t < iters(milp_test::sanitized_count(400, 15)); ++t) {
    const Instance f = make_instance(rng);
    for (int mode = 0; mode < 2; ++mode) {
      params.presolve = mode == 0;
      set_cancel_agg(1);
      const SolveResult r = solve(f.m, params);
      const double tol = 1e-6 * std::max(1.0, std::abs(f.optimum));
      const bool right = f.points.empty() ? r.status == Status::Infeasible
                                          : r.status == Status::Optimal && std::abs(r.objective - f.optimum) <= tol;
      ++solved;
      if (!right && ++bad <= 5) {
        std::fprintf(stderr, "  model %d, presolve %d: status %d, objective %.10g for %.10g\n", t, params.presolve,
                     static_cast<int>(r.status), r.objective, f.optimum);
      }
    }
  }
  const CancelAggCounts c1 = cancel_agg_counts();
  std::printf("  solves with row sums: %d, %d wrong; %lld of %lld cut loops with a source row, %lld cuts, %lld in the "
              "last LPs\n",
              solved, bad, c1.fired - c0.fired, c1.calls - c0.calls, c1.cuts - c0.cuts, c1.kept - c0.kept);
  CHECK_EQ(bad, 0);
  CHECK(c1.fired - c0.fired > milp_test::sanitized_count(100, 100));
  CHECK(c1.cuts - c0.cuts > milp_test::sanitized_count(20, 20));
}

// The detection's rules on small problems by hand.
TEST(cancel_agg_detection_rules) {
  // Two items over two capacities: 2 x00 + 2 x01 >= 14 z0, 3 x10 + x11 >= 9 z1, x00 + 3 x10 <= c0, x01 + x11 <= 5. The
  // sum is 7 z0 + 9 z1 <= c0 + 5. factor: the scale of the first item's row.
  auto model = [](double c0, double factor, bool other_ratio) {
    ModelBuilder b;
    const Index z0 = b.add_col("z0", -1.0, 0.0, 1.0, VarType::Binary);
    const Index z1 = b.add_col("z1", -1.0, 0.0, 1.0, VarType::Binary);
    std::vector<Index> x;
    for (int k = 0; k < 4; ++k) x.push_back(b.add_col("x", 0.0, 0.0, 50.0));
    const Index i0 = b.add_row("i0", 0.0, kInf), i1 = b.add_row("i1", 0.0, kInf);
    const Index k0 = b.add_row("k0", -kInf, c0), k1 = b.add_row("k1", -kInf, 5.0);
    b.add_coef(i0, x[0], 2.0 * factor), b.add_coef(i0, x[1], 2.0 * factor), b.add_coef(i0, z0, -14.0 * factor);
    b.add_coef(i1, x[2], 3.0), b.add_coef(i1, x[3], other_ratio ? 2.0 : 1.0), b.add_coef(i1, z1, -9.0);
    b.add_coef(k0, x[0], 1.0), b.add_coef(k0, x[2], 3.0), b.add_coef(k1, x[1], 1.0), b.add_coef(k1, x[3], 1.0);
    return b.build();
  };
  {
    const MipProblem p = problem_of(model(8.0, 1.0, false));
    const CancelAggRows r = detect_cancel_agg(p);
    if (!CHECK_EQ(r.rows.size(), static_cast<size_t>(1))) return;
    const CancelAggRow& s = r.rows[0];
    CHECK_EQ(s.rows.size(), static_cast<size_t>(4));
    CHECK_EQ(s.cancelled, static_cast<Index>(4));
    CHECK(s.subst.empty());
    if (!CHECK_EQ(s.red_idx.size(), static_cast<size_t>(2))) return;
    CHECK_EQ(s.red_val[0] * 9.0, s.red_val[1] * 7.0);
    CHECK_EQ(s.red_rhs * 7.0, s.red_val[0] * 13.0);
    CHECK_EQ(wrong_with(p, s, true), std::string());
    CHECK(detect_cancel_agg(p, 1).rows.empty());  // more nonzeros than the limit
    CHECK_EQ(detect_cancel_agg(p, 1).too_long, static_cast<Index>(1));
  }
  {  // 16 <= 11 + 5: redundant.
    const CancelAggRows r = detect_cancel_agg(problem_of(model(11.0, 1.0, false)));
    CHECK(r.rows.empty());
    CHECK_EQ(r.redundant, static_cast<Index>(1));
  }
  {  // The cycle's other ratio: one column does not cancel, and is left over at its bound.
    const CancelAggRows r = detect_cancel_agg(problem_of(model(8.0, 1.0, true)));
    CHECK_EQ(r.clashes, static_cast<Index>(1));
    CHECK_EQ(r.joined, static_cast<Index>(3));
    for (const CancelAggRow& s : r.rows) CHECK_EQ(s.cancelled, static_cast<Index>(3));
  }
  {  // 47.98 for 2 (4799 / 100): a small rational, but no double. 1590.4415864: none, the columns are not joined.
    const MipProblem p = problem_of(model(8.0, 23.99, false));
    const CancelAggRows r = detect_cancel_agg(p);
    if (!CHECK_EQ(r.rows.size(), static_cast<size_t>(1))) return;
    CHECK_EQ(r.rows[0].cancelled, static_cast<Index>(4));
    CHECK_EQ(wrong_with(p, r.rows[0], false), std::string());
    const CancelAggRows q = detect_cancel_agg(problem_of(model(8.0, 1590.4415864, false)));
    CHECK(q.rows.empty());
    CHECK_EQ(q.inexact, static_cast<Index>(2));
  }
}

// Without a source row the solve is the one without the switch.
TEST(cancel_agg_no_row_identical) {
  SwitchOverride restore;
  std::mt19937 rng(5);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  int same = 0;
  long long calls = 0;
  for (int t = 0; t < 20; ++t) {
    ModelBuilder b;  // a fixed-charge knapsack: each continuous column in one row and its variable bound
    const Index r = b.add_row("r", 40.0, kInf), k = b.add_row("k", -kInf, 60.0);
    for (int j = 0; j < 14; ++j) {
      const double u = static_cast<double>(3 + rng() % 9);
      const Index y = b.add_col("y", static_cast<double>(5 + rng() % 20), 0.0, 1.0, VarType::Binary);
      const Index x = b.add_col("x", static_cast<double>(1 + rng() % 4), 0.0, u);
      const Index v = b.add_row("v", -kInf, 0.0);
      b.add_coef(v, x, 1.0), b.add_coef(v, y, -u), b.add_coef(r, x, 1.0);
      b.add_coef(k, y, static_cast<double>(4 + rng() % 7));
    }
    const Model m = b.build();
    SolveResult res[2];
    for (int on = 0; on < 2; ++on) {
      set_cancel_agg(on);
      const CancelAggCounts c0 = cancel_agg_counts();
      res[on] = solve(m, params);
      const CancelAggCounts c1 = cancel_agg_counts();
      CHECK_EQ(c1.fired, c0.fired);
      if (on) calls += c1.calls - c0.calls;
      else CHECK_EQ(c1.calls, c0.calls);
    }
    same += res[0].stats.work == res[1].stats.work && res[0].stats.nodes == res[1].stats.nodes &&
            res[0].objective == res[1].objective && res[0].x == res[1].x;
  }
  std::printf("  no source row: %d of 20 solves identical, %lld detections\n", same, calls);
  CHECK_EQ(same, 20);
  CHECK(calls > 0);
}
