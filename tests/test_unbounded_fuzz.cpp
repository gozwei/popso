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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/solver/solver.hpp"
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
    const SolveResult res = solve(c.m, params);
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
  std::printf("  search unbdroot skipped: %d cases (%d NUMERIC, %d at a limit)\n", skipped, numeric, skipped - numeric);
  std::printf("  unbdroot statuses: %d UNBOUNDED, %d INFEASIBLE, %d INF_OR_UNBD\n", unbounded, infeasible, inf_or_unbd);
  if (only < 0) CHECK(cases > iters / 2);
}
