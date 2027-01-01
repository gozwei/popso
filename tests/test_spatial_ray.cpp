// MILP_SPATIAL_RAY (T-0204): a search with products tests a new incumbent that moved along columns with an open
// bound for an improving ray from it (improving_ray), and answers UNBOUNDED with that incumbent when one holds.
// Models from nc_fuzz seed 9503 --open-bounds (T-0201's report): unbounded nonconvex models whose spatial branching
// doubled an open column, the incumbents climbing until the time limit; and bounded ones whose incumbents were
// tested and kept no ray.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Sets the switches for one scope and removes them at its end.
struct EnvScope {
  std::vector<const char*> names;
  EnvScope(std::initializer_list<std::pair<const char*, const char*>> vars) {
    for (const auto& [n, v] : vars) {
      set_env(n, v);
      names.push_back(n);
    }
  }
  ~EnvScope() {
    for (const char* n : names) set_env(n, nullptr);
  }
};

SolveResult solve_nc(const char* text, bool det, unsigned seed, double time_limit) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = det;
  p.seed = seed;
  p.mip_rel_gap = 1e-6;
  p.time_limit = time_limit;
  p.mem_limit_mb = 2000;
  return solve(read_lp_string(text), p);
}

// The linear part of an LP text as a MipProblem (columns in the order they first appear).
MipProblem linear_mip(const std::string& text) {
  MipProblem p;
  CHECK(MipProblem::from_model(read_lp_string(text), &p));
  return p;
}

// Unbounded, with the rays of T-0201's report. Without the switch each ran to the time limit (or ended NUMERIC
// before MILP_INC_FINITE).
// nc47 (max): x3 to +inf (x0 = 0, x1 = 0, x2 = -3, x4 = 0 gives 3 + 5 t).
const char* kNc47 =
    "Maximize\n obj: + 0 x0 + 5 x1 - 1 x2 + 5 x3 - 2 x4 + [ - 2 x0 * x2 + 2 x1 * x3 - 2 x0 * x3 ] / 2\n"
    "Subject To\n l0: + 2 x0 - 3 x1 - 3 x2 - 2 x3 + 2 x4 <= 3\nBounds\n 0 <= x0 <= 1\n 0 <= x1 <= 1\n"
    " -5 <= x2 <= -3\n x3 free\nGeneral\n x0 x2\nBinary\n x4\nEnd\n";
// nc160 (max): x0 to +inf with x2 = 1, x1 = -1, x3 = 4, x4 = 7.
const char* kNc160 =
    "Maximize\n obj: + 4 x0 + 4 x1 - 5 x2 + 4 x3 + 0 x4 + [ 2 x3 * x4 + 6 x0 * x2 + 2 x3^2 + 4 x1 * x2 ] / 2\n"
    "Subject To\n l0: - 4 x0 + 4 x1 + 3 x2 - 1 x3 - 4 x4 <= 12\n l1: - 3 x0 + 0 x1 - 4 x2 + 2 x3 + 3 x4 <= 2\n"
    " l2: - 4 x0 - 2 x1 + 3 x2 + 0 x3 - 2 x4 <= 19\nBounds\n x0 free\n -3 <= x1 <= -1\n 0 <= x3 <= 4\n"
    " 1 <= x4 <= 7\nBinary\n x2\nEnd\n";
// nc175 (min, no rows): x3 to +inf with x1 = -5.
const char* kNc175 =
    "Minimize\n obj: + 1 x0 + 5 x1 + 0 x2 + 0 x3 + 4 x4 + [ 6 x1 * x3 + 4 x0 * x3 + 6 x2^2 ] / 2\nSubject To\n"
    "Bounds\n 0 <= x0 <= 2\n -5 <= x1 <= 1\n x2 >= -5\n x3 >= 1\n -3 <= x4 <= 7\nEnd\n";
// nc6 (min): x2 to +inf (an integer).
const char* kNc6 =
    "Minimize\n obj: + 0 x0 + 2 x1 - 4 x2 + 1 x3\nSubject To\n q0: 0 x0 + 0 x2 + 3 x3 + [ 3 x2 * x3 ] >= 29\n"
    " q1: 0 x0 - 2 x1 + 1 x2 + [ - 1 x0 * x3 - 3 x1 * x2 - 3 x0 * x2 ] <= -1\n"
    " q2: 0 x0 + 2 x0 + 0 x3 + [ - 2 x0 * x3 ] <= 7\nBounds\n x0 >= 1\n x1 >= 0\n x2 >= 0\n -3 <= x3 <= 3\n"
    "General\n x0 x1 x2\nEnd\n";
// nc58 (min): x2 to +inf.
const char* kNc58 =
    "Minimize\n obj: + 2 x0 + 0 x1 - 2 x2 - 2 x3 + [ - 6 x0^2 ] / 2\nSubject To\n"
    " q0: 0 x0 + 1 x0 + 1 x2 - 2 x3 + [ 2 x1 * x2 + 1 x0 * x3 + 1 x0^2 ] <= 20\n"
    " q1: 0 x0 + 2 x0 - 3 x2 + 3 x3 + [ - 4 x0 * x2 - 3 x0 * x3 ] <= -6\n l0: - 2 x0 + 1 x1 - 3 x2 - 4 x3 <= 20\n"
    "Bounds\n -5 <= x0 <= 5\n x1 >= -5\n x2 >= 0\n 1 <= x3 <= 5\nGeneral\n x0 x1 x3\nEnd\n";
// nc86 (min): x0 to +inf with x1 = -3, x2 = 1, x3 = -3.
const char* kNc86 =
    "Minimize\n obj: - 1 x0 - 2 x1 + 4 x2 + 2 x3 + [ 2 x1 * x3 - 6 x3^2 ] / 2\nSubject To\n"
    " q0: 0 x0 - 1 x3 + [ 1 x2 * x3 + 2 x0 * x1 + 1 x1^2 + 3 x0 * x2 ] <= 6\n"
    " q1: 0 x0 + 0 x1 + 2 x3 + [ 2 x0 * x1 ] <= 22\n"
    " q2: 0 x0 - 2 x0 + 0 x1 + 0 x2 + 1 x3 + [ 3 x1 * x3 + 1 x0 * x1 - 2 x0 * x3 ] >= -3\n"
    "Bounds\n x0 >= -3\n -3 <= x1 <= 3\n 1 <= x2 <= 2\n -3 <= x3 <= 7\nGeneral\n x1 x2\nEnd\n";
// nc32 (max): x0 to +inf with x2 = 0, x1 = 4.
const char* kNc32 =
    "Maximize\n obj: + 2 x0 + 2 x1 - 4 x2 + [ - 10 x1 * x2 - 6 x2^2 - 4 x0 * x2 ] / 2\nSubject To\n"
    " q0: 0 x0 - 2 x1 + 3 x2 + [ 3 x0 * x1 ] >= 18\n l0: - 1 x0 + 3 x1 - 2 x2 <= 13\nBounds\n x0 >= -5\n"
    " 0 <= x1 <= 4\nGeneral\n x0 x1\nBinary\n x2\nEnd\n";

// Bounded, with columns open on one side. nc49 (max): optimum 8 (SCIP; popso runs to the time limit at 8).
const char* kNc49 =
    "Maximize\n obj: + 1 x0 - 3 x1 + 0 x2 - 3 x3 + 5 x4 + [ - 4 x1 * x4 + 2 x1 * x3 - 2 x2 * x3 ] / 2\n"
    "Subject To\n q0: 0 x0 + [ 2 x1 * x3 - 1 x1 * x2 + 1 x0 * x3 ] <= 8\n"
    " l0: - 3 x0 + 4 x1 + 3 x2 - 3 x3 + 4 x4 <= 17\n l1: + 4 x0 - 4 x1 + 1 x2 - 2 x3 - 1 x4 <= 0\n"
    " l2: - 4 x0 + 3 x1 - 2 x2 - 3 x3 + 1 x4 <= 13\nBounds\n x1 >= 0\n x2 >= 0\n x3 >= 1\n 0 <= x4 <= 2\n"
    "Binary\n x0\nEnd\n";
// nc137 (min): optimum -8.51963724537602 (SCIP); an incumbent tested, no ray.
const char* kNc137 =
    "Minimize\n obj: - 1 x0 - 3 x1 + 4 x2 - 5 x3 + 5 x4 - 2 x5 + [ 2 x1 * x2 - 2 x4 * x5 ] / 2\nSubject To\n"
    " q0: 0 x0 + 0 x0 - 3 x1 - 1 x3 + [ - 2 x0 * x3 + 1 x0 * x5 - 1 x2 * x5 ] <= 0\n"
    " q1: 0 x0 - 1 x1 - 1 x3 + [ - 2 x5^2 + 3 x3 * x4 - 1 x1^2 - 2 x0 * x2 ] <= -9\n"
    " q2: 0 x0 + 0 x3 + 2 x4 + 3 x5 + [ 2 x0 * x3 + 1 x1 * x4 ] <= 5\n"
    " l0: + 3 x0 + 2 x1 - 4 x2 - 1 x3 + 4 x4 - 3 x5 <= 20\n l1: + 4 x0 + 2 x1 - 4 x2 - 3 x3 + 3 x4 + 1 x5 <= 4\n"
    "Bounds\n 1 <= x0 <= 2\n x1 free\n 0 <= x2 <= 1\n 1 <= x3 <= 2\n 1 <= x4 <= 3\n x5 >= -3\nEnd\n";
// nc188 (min): optimum -48 (SCIP -48.0000013); two incumbents tested, no ray.
const char* kNc188 =
    "Minimize\n obj: + 2 x0 + 0 x1 + 3 x2 + [ - 4 x1^2 - 4 x0 * x1 + 2 x0 * x2 ] / 2\nSubject To\n"
    " q0: 0 x0 + [ 1 x1 * x2 - 1 x0 * x1 - 3 x0 * x2 ] <= 30\nBounds\n x0 >= -3\n 0 <= x1 <= 2\n -3 <= x2 <= -2\nEnd\n";

}  // namespace

TEST(spatial_ray_switch) {
  {
    EnvScope env{{"MILP_SPATIAL_RAY", nullptr}};
    CHECK(!spatial_ray_check());  // off by default
  }
  EnvScope env{{"MILP_SPATIAL_RAY", "1"}};
  CHECK(spatial_ray_check());
}

// improving_ray on small problems: min -w, w = x y (columns x, y, w), x in [1, 2], y >= 0, and one row.
TEST(spatial_ray_function_products) {
  auto problem = [](const std::string& row, const std::string& extra_bounds = "", const std::string& ints = "") {
    MipProblem p = linear_mip("Minimize\n obj: 0 x + 0 y - w\nSubject To\n r: " + row + "\nBounds\n 1 <= x <= 2\n" +
                              (extra_bounds.empty() ? " y >= 0\n" : extra_bounds) + " w free\n" + ints + "End\n");
    Bilinear b;
    b.w = 2, b.x = 0, b.y = 1;
    p.bilinear.push_back(b);
    return p;
  };
  const std::vector<double> up{0.0, 1.0, 0.0};
  {
    const MipProblem p = problem("w - 2 y <= 0");
    CHECK(improving_ray(p, {1.0, 1.0, 1.0}, up));  // w - 2 y = -(1 + t)
    CHECK(improving_ray(p, {2.0, 1.0, 2.0}, up));  // w - 2 y = 0: the slope cancels exactly
    CHECK(improving_ray(p, {1.0, 1.0, 999.0}, {0.0, 1.0, 123.0}));  // w is the product, whatever x0 and d hold there
    CHECK(!improving_ray(p, {1.0, 1.0, 1.0}, {0.0, -1.0, 0.0}));  // y below 0
    CHECK(!improving_ray(p, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}));  // no direction
    CHECK(!improving_ray(p, {1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}));  // x beyond 2
  }
  // A near miss: at x = 2, w - 1.999999 y = 1e-6 (1 + t) leaves the row.
  CHECK(!improving_ray(problem("w - 1.999999 y <= 0"), {2.0, 1.0, 2.0}, up));
  // Eventually within: at x = 1, w - 0.5 y = 0.5 (1 + t) passes 5 at t = 9, and a row on t alone.
  CHECK(!improving_ray(problem("w - 0.5 y <= 5"), {1.0, 1.0, 1.0}, up));
  CHECK(improving_ray(problem("- w + 0.5 y <= 5"), {1.0, 1.0, 1.0}, up));
  // y bounded above: no ray.
  CHECK(!improving_ray(problem("w - 2 y <= 0", " 0 <= y <= 10\n"), {1.0, 1.0, 1.0}, up));
  // y integer: d integral there, x0 within 1e-6 of an integer.
  {
    const MipProblem p = problem("w - 2 y <= 0", "", "General\n y\n");
    CHECK(improving_ray(p, {1.0, 1.0, 1.0}, up));
    CHECK(improving_ray(p, {1.0, 3.0 + 1e-9, 3.0}, {0.0, 2.0, 0.0}));
    CHECK(!improving_ray(p, {1.0, 1.0, 1.0}, {0.0, 0.5, 0.0}));
    CHECK(!improving_ray(p, {1.0, 1.5, 1.5}, up));
  }
  // The objective must fall: min +w has no improving ray along y.
  {
    MipProblem p = problem("w - 2 y <= 0");
    p.cost[2] = 1.0;
    CHECK(!improving_ray(p, {1.0, 1.0, 1.0}, up));
  }
}

// A square: min -w, w = y^2, with a row -w + y <= 5 (-t^2 leads), and one that the square leaves.
TEST(spatial_ray_function_square) {
  auto problem = [](const std::string& row) {
    MipProblem p = linear_mip("Minimize\n obj: 0 y - w\nSubject To\n r: " + row + "\nBounds\n y >= 0\n w free\nEnd\n");
    Bilinear b;
    b.w = 1, b.x = 0, b.y = 0;
    p.bilinear.push_back(b);
    return p;
  };
  CHECK(improving_ray(problem("- w + y <= 5"), {1.0, 1.0}, {1.0, 0.0}));
  CHECK(!improving_ray(problem("w - 1000 y <= 5"), {1.0, 1.0}, {1.0, 0.0}));
  // `after` (T-1365): 1e6 y - w falls below its start only beyond y = 1e6, and a row the square leaves is left from there too.
  MipProblem p = problem("- w + y <= 5");
  p.cost[0] = 1e6;
  CHECK(!improving_ray(p, {1.0, 1.0}, {1.0, 0.0}));
  CHECK(improving_ray(p, {1.0, 1.0}, {1.0, 0.0}, 1048576.0));
  CHECK(improving_ray(p, {1.0, 1.0}, {1e9, 0.0}, 1024.0));  // a direction that long: the three points still differ
  CHECK(!improving_ray(problem("w - 1000 y <= 5"), {1.0, 1.0}, {1.0, 0.0}, 1048576.0));
}

// Two squares that cancel: v - w = y (z - y) = 1e-6 y with z = y + 1e-6 leaves the row at y = 5e6. That coefficient counts from
// x0; among the squares' terms at `after` it would be rounding (T-1365's review).
TEST(spatial_ray_function_cancel) {
  MipProblem p = linear_mip("Minimize\n obj: 0 y + 0 z - w + 0 v\nSubject To\n r: v - w <= 5\nBounds\n y >= 0\n z >= 0\n"
                            " w free\n v free\nEnd\n");
  for (const Index y : {0, 1}) {
    Bilinear b;
    b.w = 2 + y, b.x = 0, b.y = y;
    p.bilinear.push_back(b);
  }
  for (const double after : {0.0, 1024.0, 1048576.0, 1e9}) {
    CHECK(!improving_ray(p, {0.0, 1e-6, 0.0, 0.0}, {1.0, 1.0, 0.0, 0.0}, after));
    CHECK(improving_ray(p, {0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 0.0, 0.0}, after));  // v = w
  }
}

// An epigraph column (a convex quadratic objective): min -x + eta, eta >= y^2 (columns x, y, eta).
TEST(spatial_ray_function_epigraph) {
  MipProblem p = linear_mip("Minimize\n obj: - x + 0 y + eta\nSubject To\nBounds\n x >= 0\n y free\n eta free\nEnd\n");
  QuadRow q;
  q.idx = {2};
  q.val = {-1.0};
  q.qi = {1};
  q.qj = {1};
  q.qc = {1.0};
  q.hi = 0.0;
  q.epigraph = 2;
  p.quad_rows.push_back(q);
  CHECK(improving_ray(p, {0.0, 3.0, 9.0}, {1.0, 0.0, 0.0}));     // eta stays at 9
  CHECK(improving_ray(p, {0.0, 3.0, -50.0}, {1.0, 0.0, 7.0}));   // eta computed from its row
  CHECK(!improving_ray(p, {0.0, 3.0, 9.0}, {0.0, 1.0, 0.0}));    // eta = y^2 rises
  CHECK(!improving_ray(p, {0.0, 3.0, 9.0}, {1.0, 1e-3, 0.0}));   // -t + (3 + 1e-3 t)^2: the square leads
}

// x meets m within 1e-6: bounds and integrality absolutely, a row relative to its largest term.
bool point_feasible(const Model& m, const std::vector<double>& x) {
  if (x.size() != static_cast<size_t>(m.num_cols())) return false;
  const Model::Violation v = m.violation(x);
  if (!(v.bound <= 1e-6) || !(v.integrality <= 1e-6)) return false;
  std::vector<double> act(m.num_rows(), 0.0), big(m.num_rows(), 1.0);
  auto add = [&](Index row, double t) {
    act[row] += t;
    big[row] = std::max(big[row], std::abs(t));
  };
  for (Index j = 0; j < m.num_cols(); ++j)
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) add(m.A.index[p], m.A.value[p] * x[j]);
  for (size_t k = 0; k < m.qr_val.size(); ++k) add(m.qr_row[k], m.qr_val[k] * x[m.qr_i[k]] * x[m.qr_j[k]]);
  for (Index i = 0; i < m.num_rows(); ++i)
    if (!(std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) <= 1e-6 * big[i])) return false;
  return true;
}

// The seven unbounded models: UNBOUNDED with a point that is feasible, deterministic and in the default mode, seed 1.
// How far out the ray starts is checked in deterministic mode only (T-0384). In the default mode the order of the
// nodes depends on the threads' timing, and on kNc86 the ray is found at the first incumbent from a bounded child of
// a branching that has doubled x0: at |objective| 2^7 to 2^30 with MILP_LP_LOGICAL_RANGE=0, and to 2.7e11 with it on
// (the default). The rule gives those children a finite bound where it was -inf, so best-first takes their unbounded
// sibling, whose bound is -inf, for some doublings more. The answer is right either way: there the test asks for the
// status, a feasible point and a time (0.2 s at most in 512 runs of either setting, 64 copies at once on 8 threads;
// the median 1.3 times as long with the rule).
TEST(spatial_ray_unbounded_models) {
  EnvScope env{{"MILP_SPATIAL_RAY", "1"}};
  const char* models[] = {kNc47, kNc160, kNc175, kNc6, kNc58, kNc86, kNc32};
  for (const char* m : models) {
    for (const bool det : {true, false}) {
      const auto start = std::chrono::steady_clock::now();
      const SolveResult r = solve_nc(m, det, 1, 20.0);
      const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
      CHECK(r.status == Status::Unbounded);
      CHECK(r.has_solution);
      CHECK(point_feasible(read_lp_string(m), r.x));
      CHECK(took.count() < 10.0);
      if (det) CHECK(std::abs(r.objective) < 1e9);  // the ray's start, not a point far along it
    }
  }
}

// Bounded models with open columns: never UNBOUNDED; their answers as without the switch.
TEST(spatial_ray_bounded_models) {
  EnvScope env{{"MILP_SPATIAL_RAY", "1"}};
  for (const bool det : {true, false}) {
    const SolveResult r49 = solve_nc(kNc49, det, 1, 2.0);
    CHECK(r49.status != Status::Unbounded && r49.status != Status::InfeasibleOrUnbounded);
    CHECK(r49.has_solution);
    CHECK_NEAR(r49.objective, 8.0, 1e-6);
    const SolveResult r137 = solve_nc(kNc137, det, 1, 20.0);
    CHECK(r137.status == Status::Optimal);
    CHECK_NEAR(r137.objective, -8.51963724537602, 1e-5);
    const SolveResult r188 = solve_nc(kNc188, det, 1, 20.0);
    CHECK(r188.status == Status::Optimal);
    CHECK_NEAR(r188.objective, -48.0, 1e-5);
  }
}
