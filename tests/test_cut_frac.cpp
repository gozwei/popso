// T-0758: MILP_CUT_FRAC_SAFE (src/milp/cuts/cut_frac.hpp). A Gomory or MIR cut takes the fraction of a coefficient as
// a - floor(a), which is 1.0 in doubles for a = -5.5e-17: the term is lost, and on a column with a range of 2^53 it was
// worth 1. Every check here is in exact arithmetic (ExactSum), and each test runs with the switch off as its control.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/genres.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"
#include "milp/search/trail.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;

namespace {

// Restores the switches to the environment.
struct FracOverride {
  ~FracOverride() { set_cut_frac_safe(-1), set_tmir_dropval(-1); }
};

double uniform(std::mt19937& rng, double lo, double hi) {
  return lo + (hi - lo) * (static_cast<double>(rng()) / 4294967296.0);
}

// A coefficient of one of the kinds that the rounding can move over an integer multiple of delta, or any other.
double random_coef(std::mt19937& rng, double delta) {
  const double sign = rng() % 2 ? 1.0 : -1.0;
  switch (rng() % 5) {
    case 0: return sign * uniform(rng, 0.5, 1.0) * std::ldexp(1.0, -static_cast<int>(rng() % 80));
    case 1: {  // an integer multiple of delta, a few last bits beside it
      double a = delta * static_cast<double>(rng() % 9) * sign;
      for (unsigned k = rng() % 3; k > 0; --k) a = std::nextafter(a, sign * kInf);
      return a;
    }
    case 2: return sign * static_cast<double>(rng() % 12);
    case 3: return sign * uniform(rng, 0.0, 1e6);
    default: return sign * uniform(rng, 0.0, 10.0);
  }
}

}  // namespace

// The two bounds and the GMI coefficient against their definitions. Control: the plain formulas miss them.
TEST(cut_frac_functions_exact) {
  std::mt19937 rng(758);
  int above = 0, loose = 0, side = 0, gmi = 0, plain_above = 0, plain_gmi = 0;
  const int n = 200000;
  for (int t = 0; t < n; ++t) {
    const double delta = rng() % 2 ? static_cast<double>(1 + rng() % 9) : uniform(rng, 1e-3, 1e3);
    const double f0 = rng() % 4 == 0 ? uniform(rng, 1e-4, 1e-2) : uniform(rng, 1e-2, 0.999);
    const double a = random_coef(rng, delta);
    // N = floor(a / delta), by the sign of a - delta N.
    double fl = std::floor(a / delta);
    for (;;) {
      ExactSum r;
      r.add(a), r.add(-delta, fl);
      if (r.sign() < 0) {
        fl -= 1.0;
        continue;
      }
      r.add(-delta);
      if (r.sign() < 0) break;
      fl += 1.0;
    }
    ExactSum flat;  // delta N
    flat.add(delta, fl);
    // v - delta N, and (1 - f0) (v - the sloped line) = v - v f0 + f0 delta N - a + f0 delta.
    const auto over_flat = [&](double v) {
      ExactSum s;
      s.add(v), s.add(flat, -1.0);
      return s;
    };
    const auto over_slope = [&](double v) {
      ExactSum s;
      s.add(v), s.add(-v, f0), s.add(flat, f0), s.add(-a), s.add(f0, delta);
      return s;
    };
    const double v = mir_coef_below(a, delta, f0);
    if (over_flat(v).sign() > 0 && over_slope(v).sign() > 0) ++above;
    const double w = v + 0x1p-48 * std::abs(v);  // not far below either line
    if (over_flat(w).sign() < 0 || over_slope(w).sign() < 0) ++loose;
    const double q = a / delta, fq = q - std::floor(q);
    const double plain = delta * (std::floor(q) + std::max(0.0, fq - f0) / (1.0 - f0));
    if (over_flat(plain - 0x1p-48 * std::abs(plain)).sign() > 0 && over_slope(plain - 0x1p-48 * std::abs(plain)).sign() > 0) {
      ++plain_above;
    }
    // The side: a as beta. loss (1 - f0) >= beta - delta (N' + f0), N' and f0' as mir.cpp computes them.
    const double fb = std::floor(q), f = q - fb;
    if (f > 1e-4 && f < 0.999) {
      const double loss = mir_side_loss(a, delta, fb, f);
      ExactSum s;
      s.add(a), s.add(-delta, fb), s.add(-delta, f), s.add(-loss), s.add(loss, f);
      if (loss < 0.0 || s.sign() > 0 || loss > 0x1p-48 * std::max(delta, std::abs(a)) / (1.0 - f)) ++side;
    }
    // GMI: min(f / f0, (1 - f) / (1 - f0)), f = a - floor(a) exactly.
    const double e = 0x1p-50, fa = std::floor(a);
    const auto off = [&](double g, double rel, bool up) {  // the sign of g - (1 + rel) x the rising or falling part
      ExactSum s;
      if (up) {
        s.add(g, f0), s.add(-a, 1.0 + rel), s.add(fa, 1.0 + rel);
      } else {
        s.add(g), s.add(-g, f0), s.add(-(1.0 + rel)), s.add(a, 1.0 + rel), s.add(-fa, 1.0 + rel);
      }
      return s.sign();
    };
    const auto close = [&](double g) {
      return off(g, e, true) <= 0 && off(g, e, false) <= 0 && (off(g, -e, true) >= 0 || off(g, -e, false) >= 0);
    };
    if (!close(gmi_coef(a, f0))) ++gmi;
    const double fj = a - fa;
    if (!close(fj <= f0 ? fj / f0 : (1.0 - fj) / (1.0 - f0))) ++plain_gmi;
  }
  std::printf("  %d coefficients: c-MIR above the exact value %d (plain formula %d), far below %d; side %d; GMI off %d "
              "(plain formula %d)\n", n, above, plain_above, loose, side, gmi, plain_gmi);
  CHECK_EQ(above, 0);
  CHECK_EQ(loose, 0);
  CHECK_EQ(side, 0);
  CHECK_EQ(gmi, 0);
  CHECK(plain_above > 0);
  CHECK(plain_gmi > 0);
  // The four values the task is about.
  CHECK_EQ(gmi_coef(-0x1p-54, 0.5), 0x1p-53);
  CHECK(mir_coef_below(-0x1p-54, 1.0, 0.5) <= -0x1p-53);
  CHECK(mir_coef_below(-0x1p-54, 1.0, 0.5) >= -0x1.0001p-53);
  CHECK_EQ(gmi_coef(3.0, 0.5), 0.0);
  CHECK_EQ(mir_coef_below(3.0, 1.0, 0.5), 3.0);
}

namespace {

// A small pure integer problem in ordinary units with one column t in units of 2^-k: range U 2^k, entries and cost
// c 2^-k, k = 30 .. 58, so all data are doubles and t 2^-k runs over [0, U] in steps of 2^-k (one in five: no U).
struct TinyModel {
  MipProblem p;
  Index t = 0;
  double unit = 1.0;  // 2^k
};

bool random_tiny(std::mt19937& rng, TinyModel& out) {
  ModelBuilder b;
  const int n = 2 + static_cast<int>(rng() % 3), m = 1 + static_cast<int>(rng() % 3);
  out.unit = std::ldexp(1.0, 30 + static_cast<int>(rng() % 29));
  for (int j = 0; j < n; ++j) {
    const double lo = -static_cast<double>(rng() % 4);
    b.add_col("x" + std::to_string(j), static_cast<double>(rng() % 11) - 5.0, lo, lo + 1.0 + rng() % 6, VarType::Integer);
  }
  const double entry[] = {-3, -2, -1, -0.5, 0.5, 1, 2, 3};
  const double range[] = {2, 4, 8, 20};
  const double cost = entry[rng() % 8], upper = range[rng() % 4];
  out.t = b.add_col("t", cost / out.unit, 0.0, rng() % 5 == 0 ? kInf : upper * out.unit, VarType::Integer);
  bool used = false;
  for (int i = 0; i < m; ++i) {
    const double rhs = static_cast<double>(rng() % 19) - 9.0;
    const Index r = rng() % 2 ? b.add_row("r" + std::to_string(i), -kInf, rhs) : b.add_row("r" + std::to_string(i), rhs, kInf);
    for (int j = 0; j < n; ++j) {
      if (rng() % 4 != 0) b.add_coef(r, j, (rng() % 2 ? 1.0 : -1.0) * static_cast<double>(1 + rng() % 7));
    }
    if (i == 0 || rng() % 3 == 0) b.add_coef(r, out.t, entry[rng() % 8] / out.unit), used = true;
  }
  return used && MipProblem::from_model(b.build(), &out.p);
}

// Integer points: every assignment of the small columns with t at both ends of what the rows leave it, rounded inwards
// to a multiple of 2^-20 units. All sums here are of small multiples of 2^-21 and exact in doubles.
std::vector<std::vector<double>> points(const TinyModel& tm) {
  const MipProblem& p = tm.p;
  const Index n = p.num_cols();
  std::vector<std::vector<double>> out;
  std::vector<double> x = p.col_lb;
  for (;;) {
    double lo = 0.0, hi = is_finite(p.col_ub[tm.t]) ? p.col_ub[tm.t] / tm.unit : 64.0;
    bool ok = true;
    for (Index i = 0; i < p.num_rows(); ++i) {
      double act = 0.0, c = 0.0;
      for (Index j = 0; j < n; ++j) {
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          if (p.A.index[k] != i) continue;
          if (j == tm.t) c = p.A.value[k] * tm.unit;
          else act += p.A.value[k] * x[j];
        }
      }
      if (c == 0.0) {
        ok = ok && act >= p.row_lb[i] && act <= p.row_ub[i];
        continue;
      }
      double l = (p.row_lb[i] - act) / c, u = (p.row_ub[i] - act) / c;
      if (c < 0.0) std::swap(l, u);
      lo = std::max(lo, std::ceil(l * 0x1p20) * 0x1p-20), hi = std::min(hi, std::floor(u * 0x1p20) * 0x1p-20);
    }
    if (ok && lo <= hi) {
      for (double v : {lo, hi}) {
        x[tm.t] = v * tm.unit;
        out.push_back(x);
      }
    }
    Index j = 0;
    for (; j < n; ++j) {
      if (j == tm.t) continue;
      if (x[j] < p.col_ub[j]) {
        x[j] += 1.0;
        break;
      }
      x[j] = p.col_lb[j];
    }
    if (j == n) return out;
  }
}

struct Tally {
  int cuts = 0, cut_off = 0;   // cuts after clean_cut; of them, those that cut off an integer point
  double depth = 0.0;          // the deepest such cut (largest coefficient in [0.5, 1))
  long long again = 0, lost = 0, refused = 0;  // the switch's counts
};

// The separators first .. separators - 1 (Gomory, c-MIR, tableau c-MIR) on the root LP.
void run_separators(const MipProblem& p, const std::vector<std::vector<double>>& pts, int separators, Tally (&tally)[3],
                    int first = 0) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  if (lp.solve(LpOptions()) != LpStatus::Optimal) return;
  CutData data;
  data.build(p);
  const std::vector<double> xs(lp.x(), lp.x() + p.num_cols() + lp.num_rows());
  const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
  for (int s = first; s < separators; ++s) {
    const int kind = static_cast<int>(s == 0 ? CutFracKind::Gomory : CutFracKind::Mir);
    const CutFracCounts c0 = cut_frac_counts();
    std::vector<Cut> cuts;
    (s == 0 ? make_gomory_separator() : s == 1 ? make_mir_separator() : make_tableau_mir_separator())->separate(ctx, cuts);
    const CutFracCounts c1 = cut_frac_counts();
    Tally& y = tally[s];
    y.again += c1.again[kind] - c0.again[kind], y.lost += c1.lost[kind] - c0.lost[kind];
    y.refused += c1.refused[kind] - c0.refused[kind];
    for (Cut& c : cuts) {
      if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
      ++y.cuts;
      double worst = 0.0;
      for (const std::vector<double>& x : pts) {
        ExactSum act;
        for (size_t k = 0; k < c.idx.size(); ++k) act.add(c.val[k], x[c.idx[k]]);
        act.add(-c.rhs);
        if (act.sign() > 0) worst = std::max(worst, act.value());
      }
      if (worst > 0.0) ++y.cut_off, y.depth = std::max(y.depth, worst);
    }
  }
}

}  // namespace

// Each separator alone on the root LP of random problems with one tiny column: no cut may cut off an integer point, by
// any amount. Off (the control): every separator has cuts that do, Gomory and c-MIR by far more than a tolerance.
TEST(cut_frac_separators_keep_integer_points) {
  FracOverride restore;
  const char* name[] = {"Gomory", "c-MIR", "tableau c-MIR"};
  for (int mode = 0; mode < 2; ++mode) {
    set_cut_frac_safe(mode);
    std::mt19937 rng(7580);
    Tally tally[3];
    int models = 0;
    // The sanitizer build draws a tenth of the problems, and at 0 more only until each separator has cut off a point by
    // what the checks below ask (its first tenth has none for the tableau c-MIR: the first comes at about 5400 models on the Mac; T-0889). The ordinary build draws 20000 in both.
    const int full = 20000;
    const auto faults_seen = [&] {
      for (int s = 0; s < 3; ++s)
        if (tally[s].cut_off == 0 || (s < 2 && tally[s].depth <= 1e-3)) return false;
      return true;
    };
    for (int t = 0; t < full && (t < milp_test::sanitized_count(full, 10) || (mode == 0 && !faults_seen())); ++t) {
      TinyModel tm;
      if (!random_tiny(rng, tm)) continue;
      const std::vector<std::vector<double>> pts = points(tm);
      if (pts.empty()) continue;
      ++models;
      // The tableau c-MIR's base row leaves a tiny entry out where its column has no bound to move it to
      // (MILP_TMIR_DROPVAL): another matter than the fraction, so that separator gets the bounded columns only. The
      // others: the next test.
      run_separators(tm.p, pts, is_finite(tm.p.col_ub[tm.t]) ? 3 : 2, tally);
    }
    for (int s = 0; s < 3; ++s) {
      const Tally& y = tally[s];
      std::printf("  MILP_CUT_FRAC_SAFE=%d, %s: %d models, %d cuts, %d cut off an integer point (by up to %g); built "
                  "again %lld, with a term lost %lld, refused %lld\n",
                  mode, name[s], models, y.cuts, y.cut_off, y.depth, y.again, y.lost, y.refused);
      CHECK(y.cuts > 100);
      if (mode == 0) {
        CHECK(y.cut_off > 0);
        if (s < 2) CHECK(y.depth > 1e-3);
        CHECK_EQ(y.again, 0);
      } else {
        CHECK_EQ(y.cut_off, 0);
        CHECK(y.lost > 0);
        if (s < 2) CHECK(y.refused > 0);  // a column without a bound
      }
    }
  }
}

// T-0763, MILP_TMIR_DROPVAL: the same problems where the tiny column has no upper bound. At 1 (the control) the tableau
// c-MIR's base row leaves the column's negative entry out, and cuts cut off integer points by up to 6; at 2 (the default
// since T-0771) the entry stays and none does, with either value of MILP_CUT_FRAC_SAFE. The columns with a bound: 2
// changes no cut.
TEST(tmir_dropval_keeps_integer_points) {
  FracOverride restore;
  for (int frac = 0; frac < 2; ++frac) {
    set_cut_frac_safe(frac);
    int bounded_cuts[3] = {0, 0, 0};
    for (int mode = 1; mode <= 2; ++mode) {
      set_tmir_dropval(mode);
      std::mt19937 rng(7580);
      Tally open[3], bounded[3];
      int models = 0;
      const TmirDropvalCounts c0 = tmir_dropval_counts();
      for (int t = 0; t < milp_test::sanitized_count(20000, 10); ++t) {
        TinyModel tm;
        if (!random_tiny(rng, tm)) continue;
        const std::vector<std::vector<double>> pts = points(tm);
        if (pts.empty()) continue;
        const bool bound = is_finite(tm.p.col_ub[tm.t]);
        models += !bound;
        run_separators(tm.p, pts, 3, bound ? bounded : open, 2);
      }
      const TmirDropvalCounts c1 = tmir_dropval_counts();
      const Tally& y = open[2];
      bounded_cuts[mode] = bounded[2].cuts;
      std::printf("  MILP_TMIR_DROPVAL=%d, MILP_CUT_FRAC_SAFE=%d: %d models, %d cuts, %d cut off an integer point (by up to "
                  "%g); rows changed %lld, %lld with a cut, on a column %lld, %lld with a cut; %d cuts on columns with a "
                  "bound\n", mode, frac, models, y.cuts, y.cut_off, y.depth, c1.rows - c0.rows, c1.cuts - c0.cuts,
                  c1.col_rows - c0.col_rows, c1.col_cuts - c0.col_cuts, bounded[2].cuts);
      CHECK(y.cuts > 50);
      if (mode == 1) {
        CHECK(y.cut_off > 0);
        CHECK(y.depth > 1e-2);
        CHECK_EQ(c1.rows, c0.rows);
      } else {
        CHECK_EQ(y.cut_off, 0);
        CHECK(c1.col_rows > c0.col_rows);
      }
    }
    CHECK_EQ(bounded_cuts[1], bounded_cuts[2]);
  }
}

// One of them: min 4 x0 + 4 x1 + 2^-56 t, -7 x0 - 6 x1 - 2^-58 t <= 3, x0 in [-1, 1], x1 in [0, 4], t >= 0, all integer.
// The row of the basic x0 has 2^-58 / 7 for t. Without it the cut holds for x0 and x1 alone, and the points that need
// t > 0 (x0 = -1, x1 = 0, t = 2^60: 7 <= 3 + 4) are cut off.
TEST(tmir_dropval_case149) {
  FracOverride restore;
  TinyModel tm;
  REQUIRE(MipProblem::from_model(read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0763_case149.mps"), &tm.p));
  tm.t = 2, tm.unit = 0x1p57;
  REQUIRE(!is_finite(tm.p.col_ub[tm.t]));
  const std::vector<std::vector<double>> pts = points(tm);
  REQUIRE(!pts.empty());
  for (int mode = 1; mode <= 2; ++mode) {
    set_tmir_dropval(mode);
    const TmirDropvalCounts c0 = tmir_dropval_counts();
    Tally tally[3];
    run_separators(tm.p, pts, 3, tally, 2);
    const TmirDropvalCounts c1 = tmir_dropval_counts();
    const Tally& y = tally[2];
    std::printf("  MILP_TMIR_DROPVAL=%d: %d cuts, %d cut off an integer point (by up to %g); rows changed %lld\n", mode,
                y.cuts, y.cut_off, y.depth, c1.rows - c0.rows);
    if (mode == 1) {
      CHECK(y.cut_off > 0);
      CHECK_EQ(c1.rows, c0.rows);
    } else {
      CHECK_EQ(y.cut_off, 0);
      CHECK(c1.col_rows > c0.col_rows);
    }
  }
}

// The range of an integer slack by its row's activity (T-0784) against the exact one: never below it, and not far
// above. Controls: the difference without the rounding's allowance is below it, also where the side that does not count
// is infinite.
TEST(cut_frac_logical_reach_exact) {
  std::mt19937 rng(784);
  int below = 0, loose = 0, plain_below = 0, plain_below_open = 0, open = 0, infinite = 0, finite = 0;
  const int n = 100000;
  for (int t = 0; t < n; ++t) {
    const bool at_upper = rng() % 2;
    const double bound = std::ldexp(uniform(rng, -1.0, 1.0), static_cast<int>(rng() % 50));
    LogicalReach reach(bound, at_upper);
    ExactSum exact;  // the reach
    exact.add(at_upper ? bound : -bound);
    double plain = at_upper ? bound : -bound, size = std::abs(bound);
    bool half_open = false, unbounded = false;
    for (int k = static_cast<int>(rng() % 12); k >= 0; --k) {
      const double v = rng() % 8 ? std::ldexp(uniform(rng, -1.0, 1.0), static_cast<int>(rng() % 40)) : 0.0;
      double lb = uniform(rng, -1e6, 1e6), ub = lb + uniform(rng, 0.0, 1e6);
      const bool use_lb = (v > 0.0) == at_upper;
      if (rng() % 4 == 0) (use_lb ? ub : lb) = use_lb ? kInf : -kInf, half_open |= v != 0.0;
      if (rng() % 100 == 0) (use_lb ? lb : ub) = use_lb ? -kInf : kInf, unbounded |= v != 0.0;
      reach.add(v, lb, ub);
      const double b = use_lb ? lb : ub;
      if (v == 0.0 || !is_finite(b)) continue;
      exact.add(at_upper ? -v : v, b);
      const double term = (at_upper ? -v : v) * b;
      plain += term, size += std::abs(term);
    }
    const double r = reach.value();
    if (unbounded) {
      ++infinite, finite += is_finite(r);
      continue;
    }
    open += half_open;
    const auto over = [&](double v) {  // the sign of v - max(0, the exact reach)
      if (exact.sign() <= 0) return v > 0.0 ? 1 : v < 0.0 ? -1 : 0;
      ExactSum d;
      d.add(v), d.add(exact, -1.0);
      return d.sign();
    };
    below += over(r) < 0;
    loose += over(r - 1e-14 * size) > 0;
    const bool short_of = over(std::max(0.0, plain)) < 0;
    plain_below += short_of, plain_below_open += half_open && short_of;
  }
  std::printf("  %d rows (%d with an infinite side that does not count, %d without a bound): below the exact reach %d "
              "(without the allowance %d, %d of them with such a side), far above %d\n",
              n, open, infinite, below, plain_below, plain_below_open, loose);
  CHECK_EQ(below, 0);
  CHECK_EQ(loose, 0);
  CHECK(plain_below > 0);
  CHECK(plain_below_open > 0);
  CHECK(infinite > 0);
  CHECK_EQ(finite, 0);
}

namespace {

// The Gomory cuts of the root LP as the separator gives them, and how many were built again.
std::vector<Cut> gomory_cuts(const MipProblem& p, long long& again) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  std::vector<Cut> cuts;
  if (lp.solve(LpOptions()) != LpStatus::Optimal) return cuts;
  CutData data;
  data.build(p);
  const std::vector<double> xs(lp.x(), lp.x() + p.num_cols() + lp.num_rows());
  const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
  const CutFracCounts c0 = cut_frac_counts();
  make_gomory_separator()->separate(ctx, cuts);
  again = cut_frac_counts().again[0] - c0.again[0];
  return cuts;
}

double beyond(const Cut& c, const std::vector<double>& x) {
  ExactSum act;
  for (size_t k = 0; k < c.idx.size(); ++k) act.add(c.val[k], x[c.idx[k]]);
  act.add(-c.rhs);
  return act.value();
}

}  // namespace

// The integer slack of a one-sided row, which has no finite range in the LP (T-0784).
// Wide: 2^54 x + 2^50 z >= 2^53 at x = 1/2. The slack's entry is -2^-54, its fraction 1.0 in doubles, and the row lets
// it go up to 2^55: without its term the cut is z / 8 >= 1 and cuts off (1, 0). It must be built again.
// Small: M x + w + M q = M / 2 + 3, w + z <= 3 at x = 1/2, w = 3. The second row's slack has the entry -1 / M, whose
// fraction is off by its last bits, a share of up to 1e-9 of the coefficient: too much without a range. But the slack is
// at most 3, so that is worth 1e-15 or less, and the cut must stay as it is, bit for bit.
TEST(cut_frac_slack_range) {
  FracOverride restore;
  {
    ModelBuilder b;
    const Index x = b.add_col("x", 1.0, 0.0, 3.0, VarType::Integer), z = b.add_col("z", 1.0, 0.0, 9.0, VarType::Integer);
    const Index r = b.add_row("r", 0x1p53, kInf);
    b.add_coef(r, x, 0x1p54), b.add_coef(r, z, 0x1p50);
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    for (int mode = 0; mode < 2; ++mode) {
      set_cut_frac_safe(mode);
      long long again = 0;
      const std::vector<Cut> cuts = gomory_cuts(p, again);
      REQUIRE(cuts.size() == 1);
      const double over = beyond(cuts[0], {1.0, 0.0});
      std::printf("  wide slack, MILP_CUT_FRAC_SAFE=%d: built again %lld, the point (1, 0) beyond the cut by %g\n", mode,
                  again, over);
      CHECK_EQ(again, mode);
      if (mode == 0) CHECK(over > 0.5);
      else CHECK(over <= 0.0);
    }
  }
  const double M = 15599930.0;  // 1 - 1 / M is rounded up, by 0.9 of the most it can be
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0.0, 3.0, VarType::Integer), w = b.add_col("w", -1.0, 0.0, 9.0, VarType::Integer);
  const Index z = b.add_col("z", 1.0, 0.0, 3.0, VarType::Integer), q = b.add_col("q", 10.0, 0.0, 1.0, VarType::Continuous);
  const Index r0 = b.add_row("r0", M / 2 + 3.0, M / 2 + 3.0), r1 = b.add_row("r1", -kInf, 3.0);
  b.add_coef(r0, x, M), b.add_coef(r0, w, 1.0), b.add_coef(r0, q, M);
  b.add_coef(r1, w, 1.0), b.add_coef(r1, z, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  std::vector<Cut> cuts[2];
  for (int mode = 0; mode < 2; ++mode) {
    set_cut_frac_safe(mode);
    long long again = 0;
    cuts[mode] = gomory_cuts(p, again);
    REQUIRE(cuts[mode].size() == 1);
    CHECK_EQ(again, 0);
  }
  CHECK(cuts[0][0].idx == cuts[1][0].idx && cuts[0][0].val == cuts[1][0].val && cuts[0][0].rhs == cuts[1][0].rhs);
  double largest = 0.0;
  for (double v : cuts[1][0].val) largest = std::max(largest, std::abs(v));
  // The control: the slack's charge with and without a range.
  const double a = -1.0 / M, exact = gmi_coef(a, 0.5), e = exact - (1.0 - (a - std::floor(a))) / 0.5;
  REQUIRE(e > 0.0);
  GmiLoss open, small;
  open.add(e, kInf, e / exact), small.add(e, 3.0, e / exact);
  std::printf("  small slack: not built again; its charge %g by its range, %g without one, the limit %g\n", small.total(),
              open.total(), kCutFracShare * largest);
  CHECK(open.total() > kCutFracShare * largest);
  CHECK(small.total() <= kCutFracShare * largest);
}

namespace {

// A small pure integer problem whose rows are multiplied by 1 or 2^30 to 2^54 each: a row's slack is integer, has no
// finite range in the LP and entries of about 2^-30 to 2^-54 in the tableau, while its row lets it go up to 2^30 to 2^60.
// pts: all its integer points.
bool random_scaled_rows(std::mt19937& rng, MipProblem& p, std::vector<std::vector<double>>& pts) {
  ModelBuilder b;
  const int n = 2 + static_cast<int>(rng() % 3), m = 1 + static_cast<int>(rng() % 3);
  std::vector<double> lb(n), ub(n);
  for (int j = 0; j < n; ++j) {
    lb[j] = -static_cast<double>(rng() % 4), ub[j] = lb[j] + 1.0 + rng() % 6;
    b.add_col("x" + std::to_string(j), static_cast<double>(rng() % 11) - 5.0, lb[j], ub[j], VarType::Integer);
  }
  std::vector<std::vector<double>> a(m, std::vector<double>(n, 0.0));  // a x <= side, in small integers
  std::vector<double> side(m);
  for (int i = 0; i < m; ++i) {
    const double unit = rng() % 3 ? std::ldexp(1.0, 30 + static_cast<int>(rng() % 25)) : 1.0;
    const bool ge = rng() % 2;
    side[i] = static_cast<double>(rng() % 19) - 9.0;
    const Index r = ge ? b.add_row("r" + std::to_string(i), -side[i] * unit, kInf)
                       : b.add_row("r" + std::to_string(i), -kInf, side[i] * unit);
    for (int j = 0; j < n; ++j) {
      if (rng() % 4 == 0) continue;
      a[i][j] = (rng() % 2 ? 1.0 : -1.0) * static_cast<double>(1 + rng() % 7);
      b.add_coef(r, j, (ge ? -a[i][j] : a[i][j]) * unit);
    }
  }
  pts.clear();
  for (std::vector<double> x = lb;;) {
    bool ok = true;
    for (int i = 0; i < m && ok; ++i) {
      double act = 0.0;
      for (int j = 0; j < n; ++j) act += a[i][j] * x[j];
      ok = act <= side[i];
    }
    if (ok) pts.push_back(x);
    int j = 0;
    while (j < n && x[j] == ub[j]) x[j] = lb[j], ++j;
    if (j == n) break;
    x[j] += 1.0;
  }
  return !pts.empty() && MipProblem::from_model(b.build(), &p);
}

}  // namespace

// The Gomory separator on random problems where the lost term is a row's slack (T-0784): no cut may cut off an integer
// point. Off (the control): some do, by far more than a tolerance.
TEST(cut_frac_slacks_keep_integer_points) {
  FracOverride restore;
  for (int mode = 0; mode < 2; ++mode) {
    set_cut_frac_safe(mode);
    std::mt19937 rng(7840);
    Tally tally[3];
    int models = 0;
    for (int t = 0; t < milp_test::sanitized_count(20000, 10); ++t) {
      MipProblem p;
      std::vector<std::vector<double>> pts;
      if (!random_scaled_rows(rng, p, pts)) continue;
      ++models;
      run_separators(p, pts, 1, tally);
    }
    const Tally& y = tally[0];
    std::printf("  MILP_CUT_FRAC_SAFE=%d: %d models, %d cuts, %d cut off an integer point (by up to %g); built again %lld, "
                "with a term lost %lld, refused %lld\n", mode, models, y.cuts, y.cut_off, y.depth, y.again, y.lost, y.refused);
    CHECK(y.cuts > 100);
    if (mode == 0) {
      CHECK(y.cut_off > 0);
      CHECK(y.depth > 1e-3);
      CHECK_EQ(y.again, 0);
    } else {
      CHECK_EQ(y.cut_off, 0);
      CHECK(y.lost > 0);
    }
  }
}

// The reasons' MIR step (genres.cpp). With g = 2^-12 and z in [0, 1e9]:
//   r0: x + (1 - g/3 + h) y - 2^-54 z <= 5 - g,   r1: x + 0.75 w >= 2.75.
// The decisions z <= 0, w <= 0 and y >= 2 give x <= 2 after rounding, and r1 fails. r0 reduced with divisor 1 has f0 = 1 - g, y's
// coefficient 2/3 + h/g and z's -2^-54/g, which came out as 0. The learned constraint, about 2/3 y - 0.75 w <= 1.25,
// then cuts off (x, y, w, z) = (2, 3, 1, 1e9), which 3 h < 1e9 2^-54 makes feasible, by 3 h/g = 2e-4.
TEST(cut_frac_conflict_keeps_integer_point) {
  FracOverride restore;
  const double g = 0x1p-12, eps = 0x1p-54, zmax = 1e9, h = 0x1p-26;
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0.0, 9.0, VarType::Integer), y = b.add_col("y", 0.0, 0.0, 6.0, VarType::Integer);
  const Index w = b.add_col("w", 0.0, 0.0, 1.0, VarType::Integer), z = b.add_col("z", 0.0, 0.0, zmax, VarType::Integer);
  const Index r0 = b.add_row("r0", -kInf, 5.0 - g), r1 = b.add_row("r1", 2.75, kInf);
  const double c = 1.0 - g / 3.0 + h;
  b.add_coef(r0, x, 1.0), b.add_coef(r0, y, c), b.add_coef(r0, z, -eps);
  b.add_coef(r1, x, 1.0), b.add_coef(r1, w, 0.75);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  const std::vector<double> point = {2.0, 3.0, 1.0, zmax};
  {
    ExactSum s;
    s.add(2.0), s.add(3.0, c), s.add(-eps, zmax), s.add(-5.0), s.add(g);
    REQUIRE(s.sign() <= 0);
    REQUIRE(2.0 + 0.75 >= 2.75);
  }
  for (int mode = 0; mode < 2; ++mode) {
    set_cut_frac_safe(mode);
    DomainPropagator prop(p);
    BoundTrail trail;
    trail.init(4, 100);
    prop.trail = &trail;
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    std::vector<Index> tight;
    ++trail.level;
    ub[z] = 0.0, trail.push(z, true, 0.0, BoundTrail::kDecision);
    ++trail.level;
    ub[w] = 0.0, trail.push(w, true, 0.0, BoundTrail::kDecision);
    ++trail.level;
    lb[y] = 2.0, trail.push(y, false, 2.0, BoundTrail::kDecision);
    REQUIRE(!prop.propagate(lb, ub, {y}, tight));
    GenresInfo info;
    Conflict learned;
    const CutFracCounts c0 = cut_frac_counts();
    REQUIRE(analyze_genres(trail, prop.rows(), prop.row_lb(), prop.row_ub(), p.is_int, p.col_lb, p.col_ub, GenresOptions(),
                           learned, &info));
    const CutFracCounts c1 = cut_frac_counts();
    const int kind = static_cast<int>(CutFracKind::Conflict);
    double act = 0.0;
    for (size_t k = 0; k < learned.idx.size(); ++k) act += learned.val[k] * point[learned.idx[k]];
    std::printf("  MILP_CUT_FRAC_SAFE=%d: %d MIR steps, %zu entries, side %.9g, the feasible point beyond it by %g; built "
                "again %lld\n", mode, info.mir, learned.idx.size(), learned.rhs, act - learned.rhs,
                c1.again[kind] - c0.again[kind]);
    CHECK(info.mir > 0);
    if (mode == 0) {
      CHECK(learned.violated_by(point, 1e-6));
      CHECK_EQ(c1.again[kind], c0.again[kind]);
    } else {
      CHECK(!learned.violated_by(point, 1e-9));
      CHECK(c1.lost[kind] > c0.lost[kind]);
    }
  }
}

// Whole solves. t0758_tiny70 and t0758_tiny674 (T-0759): a continuous column in units of 2^-55 that presolve's dual
// rule finds implied integer; -35 and -6 at default settings since v0.5.0, the optima are -35.5 and -7.5. The same with
// the column declared integer, where no presolve rule helps: its steps of 2^-55 change the optimum by less than 1e-5.
// t0758_m81 and t0758_m203 (T-0696): m81 answered -19 for -20 with MILP_LMIP=0 (a node's c-MIR cut; that switch is
// read once per process: run this test with it set). What the solve answers with the switch off is printed only (it
// hangs on the LP's path); the separator test has the control.
TEST(cut_frac_pinned_models) {
  FracOverride restore;
  struct Case {
    const char* file;
    bool declare;  // the last column declared integer
    double opt;
  };
  const Case cases[] = {{"t0758_tiny70.mps", false, -35.5}, {"t0758_tiny674.mps", false, -7.5},
                        {"t0758_tiny70.mps", true, -35.5},  {"t0758_tiny674.mps", true, -7.5},
                        {"t0758_m81.mps", false, -20.0},    {"t0758_m203.mps", false, -16.0}};
  int wrong_off = 0;
  for (const Case& c : cases) {
    Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    if (c.declare) m.col_type.back() = VarType::Integer;
    for (int mode = 0; mode < 2; ++mode) {
      set_cut_frac_safe(mode);
      for (int threads : {1, 2}) {
        SolverParams prm;
        prm.verbosity = 0;
        prm.threads = threads;
        prm.deterministic = threads > 1;
        prm.time_limit = 60.0;
        prm.mem_limit_mb = milp_test::kTestMemLimitMb;
        const CutFracCounts c0 = cut_frac_counts();
        const SolveResult r = solve(m, prm);
        const CutFracCounts c1 = cut_frac_counts();
        const bool right = r.status == Status::Optimal && std::abs(r.objective - c.opt) <= 1e-5;
        std::printf("  %s%s, MILP_CUT_FRAC_SAFE=%d, %s: %s, objective %.10g (optimum %g); Gomory %lld, MIR %lld built "
                    "again\n", c.file, c.declare ? " (column declared integer)" : "", mode,
                    threads > 1 ? "deterministic, 2 threads" : "1 thread", to_string(r.status), r.objective, c.opt,
                    c1.again[0] - c0.again[0], c1.again[1] - c0.again[1]);
        if (mode == 0) {
          wrong_off += r.status == Status::Optimal && !right;
          CHECK_EQ(c1.again[0] + c1.again[1] + c1.again[2], c0.again[0] + c0.again[1] + c0.again[2]);
        } else {
          CHECK(right);
        }
      }
    }
  }
  std::printf("  wrong OPTIMAL with the switch off: %d\n", wrong_off);
}
