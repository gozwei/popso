// Random models whose root LP is unbounded (T-0230, for MILP_ROOT_UNBD_FEAS of T-0170): UNBOUNDED only where a
// feasible point exists.
//
// The models. Integer columns x (bounds [0, U]), a gadget on columns of its own, and continuous columns w >= 0 with
// no upper bound. A planted ray d > 0 over w (integers 1..3, d_0 = 1) improves the objective (c_w d < 0) and keeps
// every row: B_i d = 0 on equations and ranged rows, <= 0 on rows "<=", >= 0 on rows ">=" (w_0 is in every row with
// a w column and its coefficient makes up the target). So the LP relaxation is unbounded wherever it is feasible,
// and the MILP is unbounded if it has a feasible point and infeasible otherwise. The rows are built around a point
// (x*, g*, w*): integral in the feasible half; in the infeasible half the gadget's columns take the fractional values
// of its LP point, so the LP relaxation is feasible (the root LP ends unbounded) and no integer point exists.
// Gadgets (each row scaled by 1..1e6):
//   parity    sum_k 2 e_k g_k = R (e_k 1..3, g_k general integers): R even (a planted g*) or odd (no integer point;
//             the LP point moves the last g by 1 / (2 e_last));
//   cycle     an odd cycle of 2k + 1 binaries, b_i + b_{i+1} >= 1 for each edge and sum b <= k + 1 (the point
//             1, 0, 1, ..., 0, 1) or <= k + 1/2 (no integer point; the LP point is all 1/2).
// Rows over a random subset of all columns (integer coefficients up to 9 times 1..1e5); a row with a gadget column is
// never an equation and has a slack of at least its scale on each finite side (the fractional point is not exact).
//
// The judgement, per case: on the infeasible half INFEASIBLE or INF_OR_UNBD, never UNBOUNDED or OPTIMAL; on the
// feasible half UNBOUNDED with a point that holds (1e-6 of the rows' magnitudes), and with MILP_ROOT_UNBD_FEAS on
// (its default 1, or a positive value in the environment; read once per process) never INF_OR_UNBD: the root's
// sub-MIP settles it whatever the helpers' timing. With the switch off INF_OR_UNBD there is counted, not failed.
// A time limit or a numerical error is skipped (counted). The cases cycle through the settings: deterministic or
// default mode, 1 or 4 threads, presolve on or off (case it: it % 2, it / 2 % 2, it / 4 % 2).
//
// The long fuzz: MILP_FUZZ_ITERS=<n> cases (64 by default), MILP_FUZZ_SEED=<seed>; filter unbounded_random. The
// lines have the search fuzz's form (family "unbdroot"), so tools/fuzz_compare.py reads them; the default mode's
// cases vary from run to run. Draws are integers of std::mt19937 (the same models on every platform).
//
// The near-rays (T-0681, for MILP_LP_RAY_VERIFY; family "nearray", with the same seed and case variables): a ray that a
// finite row side blocks with a coefficient of 2^-20 to 2^-52 of the row's largest, beside the same model without that
// row side, where it is a true ray; described at make_near_ray. The oracle is the construction: an optimal point and,
// for an LP, its row duals are planted and checked in exact arithmetic (each number is an integer of a few bits times a
// power of two). The test turns the switch on unless the environment sets it (0: the shipped behaviour, whose UNBOUNDED
// answers for bounded models are then failures).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "fuzz_limit.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

class Rand {
 public:
  explicit Rand(unsigned seed) : g_(seed) {}
  // An integer in [lo, hi].
  int in(int lo, int hi) {
    const unsigned span = static_cast<unsigned>(hi - lo + 1);
    return lo + static_cast<int>(g_() % span);
  }
  bool coin() { return in(0, 1) == 1; }
  double pow10(int hi) {
    const int e = in(0, hi);
    double s = 1.0;
    for (int k = 0; k < e; ++k) s *= 10.0;
    return s;
  }

 private:
  std::mt19937 g_;
};

struct Case {
  Model m;
  bool feasible = false;
  const char* gadget = "";
  std::vector<double> point;  // the planted point (feasible half) or the LP point (infeasible half)
};

struct Row {
  std::vector<Index> cols;
  std::vector<double> vals;
  double lb = -kInf, ub = kInf;
};

Case make_case(Rand& r) {
  Case c;
  c.feasible = r.coin();
  std::vector<double> obj, lb, ub, x;
  std::vector<VarType> type;
  auto add_col = [&](double o, double l, double u, VarType t, double v) {
    obj.push_back(o), lb.push_back(l), ub.push_back(u), type.push_back(t), x.push_back(v);
    return static_cast<Index>(obj.size()) - 1;
  };
  std::vector<Row> rows;
  std::vector<char> gadget_col;

  // Integer columns.
  const int nx = r.in(2, 8);
  const int ux = r.in(0, 2) == 0 ? 1 : r.in(0, 1) ? 3 : 10;
  for (int j = 0; j < nx; ++j) add_col(r.in(-5, 5), 0.0, ux, VarType::Integer, r.in(0, ux));
  gadget_col.assign(obj.size(), 0);

  // The gadget.
  if (r.coin()) {
    c.gadget = "parity";
    const int p = r.in(2, 4);
    const int ug = 3;
    Row row;
    double v = 0.0;
    int e_last = 1;
    for (int k = 0; k < p; ++k) {
      const int e = r.in(1, 3);
      const int g = k == p - 1 ? r.in(0, ug - 1) : r.in(0, ug);
      const Index j = add_col(r.in(-5, 5), 0.0, ug, VarType::Integer, g);
      gadget_col.push_back(1);
      row.cols.push_back(j), row.vals.push_back(2.0 * e);
      v += 2.0 * e * g;
      e_last = e;
    }
    double rhs = v;
    if (!c.feasible) {
      rhs = v + 1.0;
      x.back() += 1.0 / (2.0 * e_last);
    }
    const double s = r.pow10(6);
    for (double& a : row.vals) a *= s;
    row.lb = row.ub = rhs * s;
    rows.push_back(row);
  } else {
    c.gadget = "cycle";
    const int k = r.in(1, 3);
    const int n = 2 * k + 1;
    std::vector<Index> b;
    for (int i = 0; i < n; ++i) {
      const double v = c.feasible ? (i % 2 == 0 ? 1.0 : 0.0) : 0.5;
      b.push_back(add_col(r.in(-5, 5), 0.0, 1.0, VarType::Integer, v));
      gadget_col.push_back(1);
    }
    for (int i = 0; i < n; ++i) {
      const double s = r.pow10(6);
      Row row;
      row.cols = {b[i], b[(i + 1) % n]};
      row.vals = {s, s};
      row.lb = s;
      rows.push_back(row);
    }
    const double s = r.pow10(6);
    Row row;
    for (int i = 0; i < n; ++i) row.cols.push_back(b[i]), row.vals.push_back(s);
    row.ub = (c.feasible ? k + 1.0 : k + 0.5) * s;
    rows.push_back(row);
  }
  const Index n_int = static_cast<Index>(obj.size());

  // The ray's columns: w >= 0, d integers 1..3 with d_0 = 1; costs with c_w d < 0.
  const int nw = r.in(1, 4);
  std::vector<int> d(nw);
  std::vector<Index> w(nw);
  for (int l = 0; l < nw; ++l) {
    d[l] = l == 0 ? 1 : r.in(1, 3);
    w[l] = add_col(0.0, 0.0, kInf, VarType::Continuous, r.in(0, 5));
    gadget_col.push_back(0);
  }
  double cd = 0.0;
  for (int l = 1; l < nw; ++l) {
    obj[w[l]] = r.in(-5, 5);
    cd += obj[w[l]] * d[l];
  }
  obj[w[0]] = -r.in(1, 5) - cd;
  const double cs = r.pow10(3);
  for (double& o : obj) o *= cs;

  // Random rows around the point.
  const int m = r.in(1, 6);
  for (int i = 0; i < m; ++i) {
    Row row;
    bool has_gadget = false;
    double bd = 0.0;  // B_i d over w_1.. (w_0 last)
    for (Index j = 0; j < n_int; ++j) {
      if (r.in(0, 2) != 0) continue;
      row.cols.push_back(j), row.vals.push_back(r.coin() ? r.in(1, 9) : -r.in(1, 9));
      has_gadget = has_gadget || gadget_col[j];
    }
    bool has_w = false;
    for (int l = 1; l < nw; ++l) {
      if (r.coin()) continue;
      const int a = r.coin() ? r.in(1, 9) : -r.in(1, 9);
      row.cols.push_back(w[l]), row.vals.push_back(a);
      bd += a * d[l];
      has_w = true;
    }
    if (!has_w && r.coin()) has_w = true;  // w_0 alone
    // Kind: 0 equation (not with gadget columns), 1 "<=", 2 ">=", 3 ranged.
    int kind = r.in(0, 3);
    if (kind == 0 && has_gadget) kind = 3;
    if (has_w) {
      const int target = kind == 1 ? -r.in(0, 2) : kind == 2 ? r.in(0, 2) : 0;
      const double a0 = target - bd;  // d_0 = 1
      if (a0 != 0.0) row.cols.push_back(w[0]), row.vals.push_back(a0);
    }
    if (row.cols.empty()) continue;
    double act = 0.0;
    for (size_t t = 0; t < row.cols.size(); ++t) act += row.vals[t] * x[row.cols[t]];
    const double lo_slack = has_gadget ? r.in(1, 3) : r.in(0, 3);
    const double up_slack = has_gadget ? r.in(1, 3) : r.in(0, 3);
    const double lo = std::floor(act) - lo_slack, up = std::ceil(act) + up_slack;
    if (kind == 0) row.lb = row.ub = act;
    if (kind == 1) row.ub = up;
    if (kind == 2) row.lb = lo;
    if (kind == 3) row.lb = lo, row.ub = up;
    const double s = r.pow10(5);
    for (double& a : row.vals) a *= s;
    if (row.lb > -kInf) row.lb *= s;
    if (row.ub < kInf) row.ub *= s;
    rows.push_back(row);
  }

  ModelBuilder b;
  for (size_t j = 0; j < obj.size(); ++j) {
    b.add_col("c" + std::to_string(j), obj[j], lb[j], ub[j], type[j]);
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    const Index ri = b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
    for (size_t t = 0; t < rows[i].cols.size(); ++t) b.add_coef(ri, rows[i].cols[t], rows[i].vals[t]);
  }
  c.m = b.build();
  c.point = x;
  return c;
}

// Largest row violation relative to the row's magnitude at x (plus 1), and the bound and integrality violations.
double rel_violation(const Model& m, const std::vector<double>& x) {
  const Model::Violation v = m.violation(x);
  const std::vector<double> act = m.row_activity(x);
  std::vector<double> mag(m.num_rows(), 1.0);
  const SparseMatrix& A = m.A;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = A.begin(j); k < A.end(j); ++k) mag[A.index[k]] += std::abs(A.value[k] * x[j]);
  }
  double worst = std::max(v.bound, v.integrality);
  for (Index i = 0; i < m.num_rows(); ++i) {
    const double over = std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]);
    worst = std::max(worst, over / mag[i]);
  }
  return worst;
}

bool switch_on() {
  const char* e = std::getenv("MILP_ROOT_UNBD_FEAS");
  return e == nullptr || *e == '\0' ? true : std::atof(e) > 0;  // default 1 (T-0230)
}

int env_int(const char* name, int def) {
  const char* e = std::getenv(name);
  return e != nullptr && *e != '\0' ? std::atoi(e) : def;
}

}  // namespace

TEST(unbounded_random_root_ray_models) {
  const int iters = env_int("MILP_FUZZ_ITERS", milp_test::sanitized_count(64, 4));
  const unsigned seed = static_cast<unsigned>(env_int("MILP_FUZZ_SEED", 2300001));
  const int only = env_int("MILP_FUZZ_ONLY", -1);
  const bool on = switch_on();
  std::printf("  search unbdroot: seed %u, %d cases, mixed mode\n", seed, iters);
  std::printf("  unbdroot: MILP_ROOT_UNBD_FEAS %s\n", on ? "on" : "off");
  Rand r(seed);
  int cases = 0, failed = 0, wrong = 0, skipped = 0, numeric = 0, unsettled = 0, feas = 0, unbounded = 0,
      infeasible = 0, inf_or_unbd = 0;
  for (int it = 0; it < iters; ++it) {
    Case c = make_case(r);
    if (only >= 0 && it != only) continue;
    SolverParams params;
    params.verbosity = only >= 0 ? 2 : 0;
    params.deterministic = it % 2 == 1;
    params.threads = it / 2 % 2 == 1 ? 4 : 1;
    params.presolve = it / 4 % 2 == 1;
    params.seed = static_cast<unsigned>(it);
    params.time_limit = 30.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    const milp_test::FuzzCase limits("search unbdroot", std::to_string(seed), it, params.time_limit);
    const SolveResult res = milp_test::fuzz_solve(c.m, params, "the search");
    milp_test::FuzzCase::note(res, "the search");
    if (res.status == Status::TimeLimit || res.status == Status::NumericalError ||
        res.status == Status::MemoryLimit || res.status == Status::IterationLimit) {
      ++skipped;
      numeric += res.status == Status::NumericalError;
      std::printf("  search unbdroot case %d skipped: the search %s; planted %s\n", it, to_string(res.status),
                  c.feasible ? "UNBOUNDED" : "INFEASIBLE");
      continue;
    }
    ++cases;
    feas += c.feasible;
    unbounded += res.status == Status::Unbounded;
    infeasible += res.status == Status::Infeasible;
    inf_or_unbd += res.status == Status::InfeasibleOrUnbounded;
    const char* why = nullptr;
    bool is_wrong = false;
    if (c.feasible) {
      if (rel_violation(c.m, c.point) > 1e-9) {
        why = "the planted point does not hold (generator)";
      } else if (res.status == Status::Unbounded) {
        if (!res.has_solution || rel_violation(c.m, res.x) > 1e-6) why = "UNBOUNDED without a point that holds";
      } else if (res.status == Status::InfeasibleOrUnbounded) {
        ++unsettled;
        if (on) why = "INF_OR_UNBD with the switch on";
      } else {
        why = "wrong status on a feasible unbounded model";
        is_wrong = true;
      }
    } else {
      if (res.status != Status::Infeasible && res.status != Status::InfeasibleOrUnbounded) {
        why = "wrong status on an infeasible model";
        is_wrong = true;
      }
    }
    if (why == nullptr) continue;
    ++failed;
    wrong += is_wrong;
    CHECK(why == nullptr);
    std::fflush(stdout);
    std::fprintf(stderr, "  search unbdroot case %d [%s %s, %s, %d threads, presolve %s]: %s: %s\n", it,
                 c.feasible ? "feasible" : "infeasible", c.gadget, params.deterministic ? "deterministic" : "default",
                 params.threads, params.presolve ? "on" : "off", to_string(res.status), why);
  }
  std::printf("  search unbdroot: %d cases (0 optimal), %d failed (%d wrong answers); %d skipped (limits); %d feasible, "
              "%d unsettled (INF_OR_UNBD on a feasible model)\n",
              cases, failed, wrong, skipped, feas, unsettled);
  std::printf("  search unbdroot skipped: %d cases (%d NUMERIC, %d at a limit)%s\n", skipped, numeric,
              skipped - numeric, milp_test::fuzz_endings().c_str());
  std::printf("  unbdroot statuses: %d UNBOUNDED, %d INFEASIBLE, %d INF_OR_UNBD\n", unbounded, infeasible, inf_or_unbd);
  if (only < 0) CHECK(cases > iters / 2);
}

namespace {

struct NearRay {
  Model m;
  bool bounded = false;
  bool integer = false;        // x is integer
  const char* form = "";
  double opt = 0.0, tol = 0.0;  // bounded: the optimum; an answer further away is wrong
  std::vector<double> point;    // bounded: attains opt; else feasible
  std::vector<double> dir;      // else: an improving ray
  std::vector<double> dual;     // bounded LP: row duals that prove opt
};

// Columns w (1 to 4, >= 0 or free) with a direction d (d_0 = 1, else 1..3), x in [0, U] or [0, inf), and 0 to 3 columns
// v in [0, 3] of cost >= 0. a^T w with integers a and a^T d = 1; the objective on w is -u a^T w, so d improves it by u.
// The blocker holds a^T w; M is 1, 3 or 5 times 2^20..2^50:
//   cap       a^T w + M x <= R, x in [0, U]: optimum -u R, at x = 0; or a^T w - M x <= R: -u (R + M U), at x = U;
//   equation  the same with =;
//   tent      a^T w - M x <= 0 and a^T w + N x <= (M + N) q / 4, x >= 0, N = M, 3 M or M / 3: optimum -u M q / 4 at
//             x = q / 4, with x integer the better of the two integers beside it (case A of T-0681: a = 1, N = M, q = 2).
// R is M q / 4 or a small integer (not with x at U and M > 2^43). The unbounded half has the cap or the equation left
// out (ray d), or the tent's second row (ray x = 1, w = M d). Up to 3 neutral rows over w and v around 0 keep every step
// t d: B_i d = 0 (equations, ranged rows) or <= 0 ("<="). The optimal point is w = t d, v = 0, with t = a^T w. Then rows
// are multiplied by 2^-8..2^8, columns w scaled by 2^-6..2^6, some negated, "<=" rows written as ">=", and rows and
// columns shuffled.
NearRay make_near_ray(Rand& r) {
  NearRay c;
  c.bounded = r.coin();
  c.integer = r.in(0, 2) == 0;
  struct Col {
    double obj, lb, ub, at, dir;
    bool integer;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<double> dual;
  const int nw = r.in(1, 4);
  std::vector<int> d(nw), a(nw);
  a[0] = 1;
  for (int l = 0; l < nw; ++l) {
    d[l] = l == 0 ? 1 : r.in(1, 3);
    if (l > 0) a[l] = r.in(-3, 3), a[0] -= a[l] * d[l];
  }
  const int u = r.in(1, 5);
  for (int l = 0; l < nw; ++l) {
    cols.push_back({static_cast<double>(-u * a[l]), r.in(0, 3) == 0 ? -kInf : 0.0, kInf, 0.0, static_cast<double>(d[l]), false});
  }
  const Index x = static_cast<Index>(cols.size());
  const int form = r.in(0, 2);
  c.form = form == 0 ? "cap" : form == 1 ? "equation" : "tent";
  const double M = std::ldexp(2.0 * r.in(0, 2) + 1.0, r.in(20, 50));
  const int q = r.in(1, 12);
  const auto blocker = [&](double ax, double lb, double ub, double y) {
    Row row;
    for (int l = 0; l < nw; ++l) {
      if (a[l] != 0) row.cols.push_back(l), row.vals.push_back(a[l]);
    }
    row.cols.push_back(x), row.vals.push_back(ax);
    row.lb = lb, row.ub = ub;
    rows.push_back(row), dual.push_back(y);
  };
  double t = 0.0, slope = M;  // the optimal a^T w; how much of it a unit of x moves
  if (form < 2) {
    const int U = r.in(1, 4);
    const bool rising = r.coin();
    // (R + M U with R = q needs the bits of both: beyond 2^43 the products with it would be rounded.)
    const double R = r.coin() || (rising && M > 0x1p43) ? M * q / 4 : q;
    cols.push_back({0.0, 0.0, static_cast<double>(U), rising && c.bounded ? U : 0.0, 0.0, c.integer});
    t = rising ? R + M * U : R;
    if (c.bounded) blocker(rising ? -M : M, form == 1 ? R : -kInf, R, -u);
  } else {
    const int k = r.in(0, 2);
    const double N = k == 0 ? M : 3.0 * M, P = k == 2 ? N : M, Q = k == 2 ? M : N;  // a^T w <= P x, <= R - Q x
    const double R = (P + Q) * q / 4;
    double at = q / 4.0;
    t = P * at;
    if (c.integer) {
      const double lo = std::floor(at), up = R - Q * (lo + 1.0);
      at = up > P * lo ? lo + 1.0 : lo;
      t = std::max(up, P * lo);
    }
    slope = P + Q;
    cols.push_back({0.0, 0.0, kInf, c.bounded ? at : 0.0, c.bounded ? 0.0 : 1.0, c.integer});
    blocker(-P, -kInf, 0.0, -u * Q / (P + Q));
    if (c.bounded) blocker(Q, -kInf, R, -u * P / (P + Q));
    if (!c.bounded) {
      for (int l = 0; l < nw; ++l) cols[l].dir = P * d[l];
    }
  }
  const int nv = r.in(0, 3);
  for (int l = 0; l < nv; ++l) cols.push_back({static_cast<double>(r.in(0, 5)), 0.0, 3.0, 0.0, 0.0, r.coin() && c.integer});
  if (c.bounded) {
    for (int l = 0; l < nw; ++l) cols[l].at = t * d[l];
    c.opt = -u * t;
    c.tol = 1e-6 + 2e-6 * u * (t + slope);  // x off by 1e-6 moves a^T w by 1e-6 slope
  }

  // The neutral rows.
  const int mn = r.in(0, 3);
  for (int i = 0; i < mn; ++i) {
    const int kind = r.in(0, 2);  // an equation, "<=", ranged
    Row row;
    double bd = 0.0;
    for (int l = 1; l < nw; ++l) {
      if (r.coin()) continue;
      const int b = r.coin() ? r.in(1, 9) : -r.in(1, 9);
      row.cols.push_back(l), row.vals.push_back(b);
      bd += b * d[l];
    }
    const double b0 = (kind == 1 ? -r.in(0, 2) : 0) - bd;
    if (b0 != 0.0) row.cols.push_back(0), row.vals.push_back(b0);
    for (int l = 0; l < nv; ++l) {
      if (r.coin()) row.cols.push_back(x + 1 + l), row.vals.push_back(r.coin() ? r.in(1, 9) : -r.in(1, 9));
    }
    if (row.cols.empty()) continue;
    row.ub = kind == 0 ? 0.0 : r.in(0, 3);
    if (kind != 1) row.lb = kind == 0 ? 0.0 : -r.in(0, 3);
    rows.push_back(row), dual.push_back(0.0);
  }

  // The disguise.
  for (int l = 0; l < nw; ++l) {
    const double s = std::ldexp(r.coin() ? 1.0 : -1.0, r.in(-6, 6));  // w = s w'
    Col& w = cols[l];
    w.obj *= s, w.at /= s, w.dir /= s;
    const double lb = w.lb > -kInf ? w.lb / s : -kInf;
    if (s < 0.0) w.ub = w.lb > -kInf ? lb : kInf, w.lb = -kInf;
    for (Row& row : rows) {
      for (size_t k = 0; k < row.cols.size(); ++k) row.vals[k] *= row.cols[k] == l ? s : 1.0;
    }
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    const double s = std::ldexp(r.coin() ? 1.0 : -1.0, r.in(-8, 8));
    Row& row = rows[i];
    for (double& v : row.vals) v *= s;
    row.lb *= s, row.ub *= s, dual[i] /= s;  // (an infinite side changes its sign with s)
    if (s < 0.0) std::swap(row.lb, row.ub);
  }
  const auto shuffled = [&](size_t n) {
    std::vector<Index> p(n);
    for (size_t k = 0; k < n; ++k) {
      const int at = r.in(0, static_cast<int>(k));
      p[k] = p[at], p[at] = static_cast<Index>(k);
    }
    return p;
  };
  const std::vector<Index> pc = shuffled(cols.size()), pr = shuffled(rows.size());
  std::vector<Index> where(cols.size());
  ModelBuilder b;
  for (size_t k = 0; k < cols.size(); ++k) {
    const Col& w = cols[pc[k]];
    where[pc[k]] = b.add_col("c" + std::to_string(k), w.obj, w.lb, w.ub, w.integer ? VarType::Integer : VarType::Continuous);
    c.point.push_back(w.at), c.dir.push_back(w.dir);
  }
  for (size_t k = 0; k < rows.size(); ++k) {
    const Row& row = rows[pr[k]];
    const Index ri = b.add_row("r" + std::to_string(k), row.lb, row.ub);
    for (size_t e = 0; e < row.cols.size(); ++e) b.add_coef(ri, where[row.cols[e]], row.vals[e]);
    c.dual.push_back(dual[pr[k]]);
  }
  c.m = b.build();
  return c;
}

// The oracle, checked on the model itself; nullptr if it holds. The point keeps every row and bound and (bounded) attains
// opt; for an LP the duals give the same value; the ray of an unbounded model keeps every finite side and improves.
// No rounding: the sums are exact.
const char* near_ray_fault(const NearRay& c) {
  const Model& m = c.m;
  const Model::Violation v = m.violation(c.point);
  if (v.bound != 0.0 || v.row != 0.0 || v.integrality != 0.0) return "the planted point does not hold";
  double obj = 0.0, slope = 0.0, dual_obj = 0.0;
  std::vector<double> ad(m.num_rows(), 0.0);
  bool dual_ok = true, ray_ok = true;
  for (Index j = 0; j < m.num_cols(); ++j) {
    obj += m.obj[j] * c.point[j], slope += m.obj[j] * c.dir[j];
    if ((c.dir[j] > 0.0 && is_finite(m.col_ub[j])) || (c.dir[j] < 0.0 && is_finite(m.col_lb[j]))) ray_ok = false;
    double z = m.obj[j];
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      ad[m.A.index[k]] += m.A.value[k] * c.dir[j], z -= m.A.value[k] * c.dual[m.A.index[k]];
    }
    if (z == 0.0) continue;
    const double at = z > 0.0 ? m.col_lb[j] : m.col_ub[j];
    if (is_finite(at)) dual_obj += z * at;
    else dual_ok = false;
  }
  for (Index i = 0; i < m.num_rows(); ++i) {
    if ((ad[i] > 0.0 && is_finite(m.row_ub[i])) || (ad[i] < 0.0 && is_finite(m.row_lb[i]))) ray_ok = false;
    const double y = c.dual[i];
    if (y == 0.0) continue;
    const double at = y > 0.0 ? m.row_lb[i] : m.row_ub[i];
    if (is_finite(at)) dual_obj += y * at;
    else dual_ok = false;
  }
  if (!c.bounded) return ray_ok && slope < 0.0 ? nullptr : "the planted ray is none";
  if (obj != c.opt) return "the planted point does not attain the optimum";
  if (!c.integer && !(dual_ok && dual_obj == c.opt)) return "the planted duals do not prove the optimum";
  return nullptr;
}

}  // namespace

TEST(unbounded_random_near_rays) {
  const int iters = env_int("MILP_FUZZ_ITERS", milp_test::sanitized_count(64, 4));
  const unsigned seed = static_cast<unsigned>(env_int("MILP_FUZZ_SEED", 6810001));
  const int only = env_int("MILP_FUZZ_ONLY", -1);
  const char* e = std::getenv("MILP_LP_RAY_VERIFY");
  struct Switch {
    explicit Switch(int mode) { DualSimplex::set_ray_verify(mode); }
    ~Switch() { DualSimplex::set_ray_verify(-1); }
  } const set(e == nullptr || *e == '\0' ? 1 : -1);
  std::printf("  search nearray: seed %u, %d cases, mixed mode\n", seed, iters);
  std::printf("  nearray: MILP_LP_RAY_VERIFY %s\n", DualSimplex::ray_verify_enabled() ? "on" : "off");
  Rand r(seed);
  int cases = 0, failed = 0, wrong = 0, skipped = 0, numeric = 0, optimal = 0, near_unbounded = 0, near_numeric = 0,
      rays = 0, ray_unbounded = 0, ray_numeric = 0, unsettled = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int it = 0; it < iters; ++it) {
    const NearRay c = make_near_ray(r);
    if (only >= 0 && it != only) continue;
    SolverParams params;
    params.verbosity = only >= 0 ? 2 : 0;
    params.deterministic = it % 2 == 1;
    params.threads = it / 2 % 2 == 1 ? 4 : 1;
    // c.tol is under the default gap of a large optimum: in it the threads' order would choose the point.
    if (params.threads > 1 && !params.deterministic) params.mip_rel_gap = 0.0, params.mip_abs_gap = 0.0;
    params.presolve = it / 4 % 2 == 1;
    params.seed = static_cast<unsigned>(it);
    params.time_limit = 30.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    const milp_test::FuzzCase limits("search nearray", std::to_string(seed), it, params.time_limit);
    const char* why = near_ray_fault(c);
    const char* planted = c.bounded ? "OPTIMAL" : "UNBOUNDED";
    rays += !c.bounded;
    bool is_wrong = false;
    Status st = Status::NumericalError;
    double obj = 0.0;
    if (why == nullptr) {
      const SolveResult res = milp_test::fuzz_solve(c.m, params, "the search");
      milp_test::FuzzCase::note(res, "the search");
      st = res.status, obj = res.objective;
      if (st == Status::TimeLimit || st == Status::NumericalError || st == Status::MemoryLimit ||
          st == Status::IterationLimit) {
        ++skipped;
        numeric += st == Status::NumericalError;
        (c.bounded ? near_numeric : ray_numeric) += st == Status::NumericalError;
        std::printf("  search nearray case %d skipped: the search %s; planted %s\n", it, to_string(st), planted);
        continue;
      }
      if (c.bounded) {
        optimal += st == Status::Optimal, near_unbounded += st == Status::Unbounded;
        is_wrong = st != Status::Optimal || !(std::abs(obj - c.opt) <= c.tol);
      } else if (st == Status::InfeasibleOrUnbounded) {
        ++unsettled;
      } else {
        ray_unbounded += st == Status::Unbounded;
        is_wrong = st != Status::Unbounded;
      }
    }
    ++cases;
    if (why == nullptr && !is_wrong) continue;
    ++failed;
    wrong += is_wrong;
    CHECK(why == nullptr && !is_wrong);
    std::fflush(stdout);
    std::fprintf(stderr, "  search nearray case %d [%s %s%s, %s, %d threads, presolve %s]: ", it,
                 c.bounded ? "bounded" : "unbounded", c.form, c.integer ? " integer" : "",
                 params.deterministic ? "deterministic" : "default", params.threads, params.presolve ? "on" : "off");
    if (why) std::fprintf(stderr, "%s (generator)\n", why);
    else if (!c.bounded) std::fprintf(stderr, "%s %.17g against the planted UNBOUNDED (wrong)\n", to_string(st), obj);
    else std::fprintf(stderr, "%s %.17g against the planted %.17g (wrong)\n", to_string(st), obj, c.opt);
  }
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  std::printf("  search nearray: %d cases (%d optimal), %d failed (%d wrong answers); %d skipped (limits); %d rays, "
              "%d unsettled (INF_OR_UNBD on a feasible model)\n",
              cases, optimal, failed, wrong, skipped, rays, unsettled);
  std::printf("  search nearray skipped: %d cases (%d NUMERIC, %d at a limit)%s\n", skipped, numeric, skipped - numeric,
              milp_test::fuzz_endings().c_str());
  std::printf("  nearray: bounded: %d UNBOUNDED, %d NUMERIC; unbounded: %d UNBOUNDED, %d NUMERIC\n", near_unbounded,
              near_numeric, ray_unbounded, ray_numeric);
  std::printf("  nearray claims: %lld, %lld proven, %lld refined, %lld single column, %lld refused, %lld solved again, "
              "%lld given up\n",
              c1.ray_verify_claims - c0.ray_verify_claims, c1.ray_verify_proven - c0.ray_verify_proven,
              c1.ray_verify_refined - c0.ray_verify_refined, c1.ray_verify_column - c0.ray_verify_column,
              c1.ray_verify_refused - c0.ray_verify_refused,
              c1.ray_verify_retries - c0.ray_verify_retries, c1.ray_verify_final - c0.ray_verify_final);
  if (only < 0) CHECK(cases > iters / 2);
}
