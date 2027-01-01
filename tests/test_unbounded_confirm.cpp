// MILP_UNBD_CONFIRM (T-0983; on by default since T-1304): UNBOUNDED needs a ray of the model in exact arithmetic, whichever
// solve claims it. The proofs in doubles take a miss of up to 1e-22 of a row's terms for 0, and such a miss may be all that
// bounds a model with unbounded columns. MILP_UNBD_ORIG (test_unbounded_original.cpp) judges the presolved search's claims only.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/ray_refine.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// tools/adversary, copy 7299 #608: the fourth row is the second times 1 + 1e-9, rounded, and = 0; along it the second falls
// by 3.6e-25. Bounded: the optimum is -1.48e25, at a point of that size.
const char* const k608 =
    "Minimize\n obj: 5 X0 + X1 + 5 X2 - 5 X3\nSubject To\n"
    " R0: 0.11999999988 X1 + 0.6000000006 X2 = 0\n R1: 2.47 X1 - 2 X3 + 4.1 X0 >= -1\n"
    " R2: 1.2 X1 + 6 X2 >= -1\n R4: 1.2 X1 + 6 X2 <= 1000\n"
    " R3: 2.4700000024700004 X1 - 2.000000002 X3 + 4.1000000041 X0 = 0\nBounds\n X1 free\n X3 free\nEnd\n";

// Two bounded models of test_unbounded_original.cpp, where the presolved search's claim is refused: without presolve
// nothing judged it.
const char* const kApart =
    "Minimize\n obj: - x - y\nSubject To\n r1: 4503599639716173 x - 4503600615024817 y <= 4503599639716173\n"
    " r2: 1260343464430139 x - 1260343737372668 y >= -1260343464430139\nEnd\n";
const char* const k9689 =
    "Minimize\n obj: 5 x0 + 4 x1 - 4 x2\nSubject To\n r0: 1.249 x0 + 3.7 x1 - 3.6 x2 >= -1000\n"
    " r1: - 8 x1 - 8.4 x2 <= 1000000\n r2: - 0.62449999993755 x0 - 1.849999999815 x1 + 1.79999999982 x2 >= -1\n"
    "Bounds\n x0 <= 2\nGenerals\n x0\nEnd\n";

// min 1.5 x - 5 y, a x - b y >= -1 and a2 x - b2 y = 0, x >= 0, y free. With n > 0 also n columns z >= 0 in n rows
// z_k + z_k+1 <= 1: at 700 the cone is too large for exact arithmetic.
Model rows_and_copy(double a, double b, double a2, double b2, int n) {
  char rows[160];
  std::snprintf(rows, sizeof rows, " r: %.17g x - %.17g y >= -1\n q: %.17g x - %.17g y = 0\n", a, b, a2, b2);
  std::string s = std::string("Minimize\n obj: 1.5 x - 5 y\nSubject To\n") + rows;
  for (int k = 0; k < n; ++k)
    s += " s" + std::to_string(k) + ": z" + std::to_string(k) + " + z" + std::to_string((k + 1) % n) + " <= 1\n";
  return read_lp_string(s + "Bounds\n y free\nEnd\n");
}

// min -x_n + min(1, f^n) x_0 / 100 with x_k+1 = f x_k - s_k and s_k + s_k+1 <= 3: every ray moves all of x_0 .. x_n.
Model chain(int n, double f) {
  char factor[40], price[40];
  std::snprintf(factor, sizeof factor, "%.17g", f);
  std::snprintf(price, sizeof price, "%.17g", 0.01 * std::fmin(1.0, std::pow(f, n)));
  std::string s = std::string("Minimize\n obj: ") + price + " x0 - x" + std::to_string(n) + "\nSubject To\n";
  for (int k = 0; k < n; ++k) {
    const std::string i = std::to_string(k), j = std::to_string(k + 1);
    s += " c" + i + ": x" + j + " - " + factor + " x" + i + " + s" + i + " = 0\n d" + i + ": s" + i + " + s" + std::to_string((k + 1) % n) + " <= 3\n";
  }
  return read_lp_string(s + "End\n");
}

// The switch (nullptr: not set), and the defaults of those that the answers depend on, whatever the environment says.
struct Confirm {
  explicit Confirm(const char* value) : env("MILP_UNBD_CONFIRM", value) {
    env.set("MILP_UNBD_ORIG", nullptr).set("MILP_LP_BAND_RAY", nullptr).set("MILP_NODE_BAND_RAY", nullptr);
    env.set("MILP_NUMERIC_RESOLVE", nullptr).set("MILP_LP_RAY_CONE", nullptr).set("MILP_PRESOLVE_OFF", nullptr);
    DualSimplex::set_ray_verify(1);
    DualSimplex::set_ray_zero(0);
  }
  Confirm(const Confirm&) = delete;
  Confirm& operator=(const Confirm&) = delete;
  ~Confirm() {
    DualSimplex::set_ray_verify(-1);
    DualSimplex::set_ray_zero(-1);
  }
  milp_test::ScopedEnv env;
};

SolveResult run(const Model& m, bool presolve, int threads = 1, double time_limit = 20.0) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.presolve = presolve;
  p.time_limit = time_limit;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

UnboundedConfirmCounts since(const UnboundedConfirmCounts& a) {
  const UnboundedConfirmCounts b = unbounded_confirm_counts();
  return {b.asked - a.asked, b.columns - a.columns, b.claimed - a.claimed, b.exact - a.exact,
          b.lps - a.lps,     b.rays - a.rays,       b.refuted - a.refuted, b.work - a.work,
          b.kept - a.kept};
}

void print(const char* what, bool presolve, const SolveResult& s, const UnboundedConfirmCounts& c) {
  std::printf("  %s, presolve %d: %s, bound %g; %lld asked, %lld columns, %lld claimed, %lld exact, %lld LPs, %lld rays, "
              "%lld refuted, %lld kept\n", what, presolve, to_string(s.status), s.bound, c.asked, c.columns, c.claimed, c.exact,
              c.lps, c.rays, c.refuted, c.kept);
}

}  // namespace

// At 0 the fault is there, which keeps the test of the cure honest, and nothing is asked. On (nothing set, or 1) the answer
// is NUMERIC with the point that the solve had.
TEST(unbounded_confirm_608) {
  const Model m = read_lp_string(k608);
  for (const bool presolve : {true, false}) {
    {
      const Confirm off("0");
      const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
      const SolveResult s = run(m, presolve);
      if (!CHECK(s.status == Status::Unbounded && since(c0).asked == 0)) print("off", presolve, s, since(c0));
    }
    for (const char* value : {static_cast<const char*>(nullptr), "", "1"}) {
      const Confirm on(value);
      for (const int threads : {1, 4}) {
        const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
        const SolveResult s = run(m, presolve, threads);
        const UnboundedConfirmCounts c = since(c0);
        if (!CHECK(s.status == Status::NumericalError && s.bound == -kInf && c.asked == 1 && c.exact == 1 && c.refuted == 1 &&
                   c.columns + c.claimed + c.lps + c.rays == 0))
          print("on", presolve, s, c);
        CHECK(s.has_solution && m.violation(s.x).max() <= 1e-6);
      }
    }
  }
}

// The answer of a maximization: its bound is +inf.
TEST(unbounded_confirm_maximize) {
  Model m = read_lp_string(k608);
  m.sense = ObjSense::Maximize;
  for (double& c : m.obj) c = 0.0 - c;
  const Confirm on("1");
  const SolveResult s = run(m, true);
  CHECK(s.status == Status::NumericalError && s.bound == kInf);
}

TEST(unbounded_confirm_without_presolve) {
  for (const char* text : {kApart, k9689}) {
    const Model m = read_lp_string(text);
    {
      const Confirm off("0");
      const SolveResult s = run(m, false);
      if (!CHECK(s.status == Status::Unbounded)) print("off", false, s, {});
    }
    const Confirm on("1");
    const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
    const SolveResult s = run(m, false);
    const UnboundedConfirmCounts c = since(c0);
    if (!CHECK(s.status == Status::NumericalError && c.asked == 1 && c.refuted == 1)) print("on", false, s, c);
  }
}

// In a cone too large for exact arithmetic the solve's own ray and that of the cone's LP are judged over their two columns:
// refused where the copy is a rounded one (the first row falls by 4e-26 of its terms), kept where it is the row times
// 1 + 2^-20, exactly.
TEST(unbounded_confirm_large_cone) {
  const double f = 1.0 + std::ldexp(1.0, -20);
  for (const bool ray : {false, true}) {
    for (const int n : {0, 700}) {
      const Model m =
          ray ? rows_and_copy(1.25, 2.0, 1.25 * f, 2.0 * f, n) : rows_and_copy(1.2, 2.0, 1.2000000012, 2.000000002, n);
      for (const bool presolve : {true, false}) {
        {
          const Confirm off("0");
          const SolveResult s = run(m, presolve);
          if (!CHECK(s.status == Status::Unbounded)) print("off", presolve, s, {});
        }
        const Confirm on("1");
        const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
        const SolveResult s = run(m, presolve);
        const UnboundedConfirmCounts c = since(c0);
        if (!CHECK(s.status == (ray ? Status::Unbounded : Status::NumericalError) && c.asked <= 1 && c.claimed + c.rays <= ray))
          print(ray ? "a ray" : "no ray", presolve, s, c);
        if (!presolve && !CHECK(c.asked == 1 && c.claimed == ray && c.lps == (!ray && n > 0) && c.exact == (!ray && n == 0)))
          print(ray ? "a ray" : "no ray", presolve, s, c);
      }
    }
  }
}

// A true ray that gains 2^-30 of its price in a large cone, whose LP sees none: the solve's own ray keeps the answer. The
// copy is rounded the other way: along it the first row rises by less than 1e-22 of its terms.
TEST(unbounded_confirm_claimed_ray) {
  Model m = rows_and_copy(31.8, 1.4, 31.800000031800003, 1.4000000014, 700);
  m.obj[0] = 113.57142846565695;
  for (const bool presolve : {true, false}) {
    {
      const Confirm off("0");
      const SolveResult s = run(m, presolve);
      if (!CHECK(s.status == Status::Unbounded)) print("2^-30, off", presolve, s, {});
    }
    const Confirm on("1");
    const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
    const SolveResult s = run(m, presolve);
    const UnboundedConfirmCounts c = since(c0);
    if (!CHECK(s.status == Status::Unbounded && c.asked == 1 && c.claimed == 1 && c.lps == 0)) print("2^-30", presolve, s, c);
  }
}

// True rays keep the answer: of near copies, of a single column and of a MIP.
TEST(unbounded_confirm_keeps_true_rays) {
  const Confirm on("1");
  for (const char* f : {"t0850_ray1026.mps", "t0850_ray1843.mps", "t0850_ray2426.mps", "t0957_ray_1_8.mps"}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + f);
    const SolveResult s = run(m, true);
    if (!CHECK(s.status == Status::Unbounded && s.bound == -kInf)) print(f, true, s, {});
  }
  const Model mip = read_lp_string(
      "Minimize\n obj: - x - y - z\nSubject To\n r1: x - y <= 1\n r2: 3 x - 3 y >= -3\n r3: 2 z + w <= 5\nBounds\n z <= 3\n w <= 3\n"
      "Generals\n x z\nEnd\n");
  const Model free_column = read_lp_string("Minimize\n obj: - x + y\nSubject To\n r1: x + y >= 1\n r2: y + z <= 4\nEnd\n");
  for (const bool presolve : {true, false}) {
    const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
    const SolveResult a = run(mip, presolve), b = run(free_column, presolve);
    const UnboundedConfirmCounts c = since(c0);
    if (!CHECK(a.status == Status::Unbounded && b.status == Status::Unbounded && c.refuted == 0)) {
      print("mip", presolve, a, c);
      print("column", presolve, b, c);
    }
    if (!presolve) CHECK(c.asked == 2 && c.columns == 1 && c.claimed + c.rays == 1);
  }
}

// Neither an infeasible model nor a bounded one is asked for a ray.
TEST(unbounded_confirm_other_answers) {
  const Confirm on("1");
  const Model infeasible =
      read_lp_string("Minimize\n obj: - x\nSubject To\n r1: x - y <= 1\n r2: u + v >= 3\n r3: u + v <= 2\nEnd\n");
  const Model bounded = read_lp_string("Minimize\n obj: - x\nSubject To\n r1: x + y <= 1\nEnd\n");
  const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
  for (const bool presolve : {true, false}) {
    CHECK(run(infeasible, presolve).status == Status::Infeasible);
    CHECK(run(bounded, presolve).status == Status::Optimal);
  }
  CHECK(since(c0).asked == 0);
}

// True rays that move more columns than the exact cone takes are proven by their refinement (T-1296), not only kept.
TEST(unbounded_confirm_long_ray) {
  const struct {
    int n;
    double f;
  } cases[] = {{40, 1.0}, {1000, 1.0}, {300, 1.01}, {1000, 1.01}, {300, 0.99}};
  for (const auto& e : cases) {
    const Model m = chain(e.n, e.f);
    const std::string what = std::to_string(e.n) + " columns at " + std::to_string(e.f);
    for (const bool presolve : {true, false}) {
      {
        const Confirm off("0");
        CHECK(run(m, presolve).status == Status::Unbounded);
      }
      const Confirm on("1");
      const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
      const SolveResult s = run(m, presolve);
      const UnboundedConfirmCounts c = since(c0);
      if (!CHECK(s.status == Status::Unbounded && c.refuted + c.kept == 0)) print(what.c_str(), presolve, s, c);
      if (!presolve && !CHECK(c.asked == 1 && c.claimed + c.rays == 1)) print(what.c_str(), presolve, s, c);
    }
  }
}

namespace {

// The chain's ray in doubles: x_k = f^k, and s_k = 0; with f = 1.01 its rounding misses the rows.
std::vector<double> chain_ray(const Model& m, double f) {
  std::vector<double> ray(static_cast<size_t>(m.num_cols()), 0.0);
  for (size_t j = 0; j < ray.size(); ++j)
    if (m.col_names[j][0] == 'x') ray[j] = std::pow(f, std::stoi(m.col_names[j].substr(1)));
  return ray;
}

RecessionResult settle(const Model& m, const std::vector<double>& ray) {
  return recession_ray_settle(m.A,m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub, ray);
}

}  // namespace

// The refinement proves nothing false. A cycle x_k+1 <= f x_k, x_0 <= g x_n has a ray if and only if g f^n >= 1: at f = 1 a
// last factor one ulp under 1 leaves none, though the ray of ones misses its row by 1e-16 only.
TEST(unbounded_confirm_long_cycle) {
  const int n = 200;
  for (const double g : {1.0, 1.0 - std::ldexp(1.0, -53), 1.0 + std::ldexp(1.0, -52)}) {
    std::string s = "Minimize\n obj: - x" + std::to_string(n) + "\nSubject To\n";
    char f[40];
    std::snprintf(f, sizeof f, "%.17g", g);
    for (int k = 0; k < n; ++k)
      s += " c" + std::to_string(k) + ": x" + std::to_string(k + 1) + " - x" + std::to_string(k) + " <= 0\n";
    s += std::string(" z: x0 - ") + f + " x" + std::to_string(n) + " <= 0\nEnd\n";
    const Model m = read_lp_string(s);
    const RecessionResult r = settle(m, std::vector<double>(static_cast<size_t>(m.num_cols()), 1.0));
    if (!CHECK((r.verdict == RecessionResult::Verdict::Ray) == (g >= 1.0)))
      std::printf("  a factor of 1 %+g: verdict %d\n", g - 1.0, static_cast<int>(r.verdict));
  }
}

// The refinement against the exact cone, where that is small enough: a x - b y >= 0 and a copy of it, rounded, = 0, with a
// tail of columns y >= t_1 >= t_2 ... The sign of a miss of 1e-17 of the terms, or less, decides whether there is a ray.
TEST(unbounded_confirm_refinement_is_a_proof) {
  std::mt19937_64 rng(1296);
  int proven = 0, rays = 0, wrong = 0;
  constexpr int kCases = 400;
  for (int i = 0; i < kCases; ++i) {
    const double a = static_cast<double>(1 + rng() % 999) / 10.0, b = static_cast<double>(1 + rng() % 99) / 10.0;
    const double d = i % 3 == 0 ? 1e-9 : i % 3 == 1 ? 1e-12 : std::ldexp(1.0, -20), a2 = a * (1.0 + d), b2 = b * (1.0 + d);
    char rows[200];
    std::snprintf(rows, sizeof rows, " r: %.17g x - %.17g y >= 0\n q: %.17g x - %.17g y = 0\n", a, b, a2, b2);
    std::string s = std::string("Minimize\n obj: - t3\nSubject To\n") + rows;
    s += " t: t1 - y <= 0\n u: t2 - 0.7 t1 <= 0\n v: t3 - 0.9 t2 <= 0\nEnd\n";
    const Model m = read_lp_string(s);
    std::vector<double> ray(static_cast<size_t>(m.num_cols()), 0.0);
    for (size_t j = 0; j < ray.size(); ++j) {
      const std::string& c = m.col_names[j];
      ray[j] = c == "x" ? b2 / a2 : c == "y" || c == "t1" ? 1.0 : c == "t2" ? 0.7 : 0.7 * 0.9;
    }
    const RecessionResult e = recession_ray_exact(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    CHECK(e.verdict != RecessionResult::Verdict::Undecided);
    const bool ok = refine_ray(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub, ray, 100'000'000).proven;
    proven += ok, rays += e.verdict == RecessionResult::Verdict::Ray;
    wrong += ok && e.verdict != RecessionResult::Verdict::Ray;
  }
  std::printf("  %d models, %d with a ray, %d proven by the refinement, %d of them wrongly\n", kCases, rays, proven, wrong);
  CHECK(wrong == 0 && rays < kCases && 10 * proven >= 9 * rays);
}

// The confirmation ends at the time limit, both the refinement and the exact cone, and then main's answer stays.
TEST(unbounded_confirm_time_limit) {
  const Model m = chain(1000, 1.01);
  const std::vector<double> ray = chain_ray(m, 1.01);
  const RecessionResult whole = settle(m, ray);
  CHECK(whole.verdict == RecessionResult::Verdict::Ray);
  {
    const DeadlineScope over(0.0);
    const RecessionResult r = settle(m, ray);
    if (!CHECK(r.verdict == RecessionResult::Verdict::Undecided && r.work < whole.work / 10))
      std::printf("  verdict %d, work %lld of %lld\n", static_cast<int>(r.verdict), r.work, whole.work);
  }
  // The exact cone, by itself.
  const Model small = chain(15, 1.01);
  const auto exact = [&](bool limits) {
    return recession_ray_exact(small.A,small.obj, small.col_lb, small.col_ub, small.row_lb, small.row_ub, limits);
  };
  const DeadlineScope over(0.0);
  CHECK(exact(false).verdict == RecessionResult::Verdict::Ray);
  CHECK(exact(true).verdict == RecessionResult::Verdict::Undecided);
}

// A solve that a limit ends never ends NUMERIC: before the root LP has a ray it ends with the limit's status, between the
// ray and the first feasible point INF_OR_UNBD (a ray, no point), after the point, in the confirmation too, UNBOUNDED.
TEST(unbounded_confirm_solve_limit) {
  const Confirm on("1");
  SolverParams p;
  p.verbosity = 0, p.threads = 1, p.deterministic = true, p.presolve = false;
  p.time_limit = 1000.0;  // decides nothing here
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  for (const int n : {300, 1000}) {
    const Model m = chain(n, 1.01);
    const auto at_work = [&](double limit) {
      SolverParams q = p;
      q.work_limit = limit;
      return solve(m, q);
    };
    // The least work limit at which the root LP ends with its ray, by bisection: no count of one machine stands here.
    const SolveResult whole = solve(m, p);
    CHECK(whole.status == Status::Unbounded && whole.has_solution);
    long long before = 0, ray = whole.stats.work + 1;
    CHECK(at_work(static_cast<double>(before)).status == Status::IterationLimit);
    CHECK(at_work(static_cast<double>(ray)).status == Status::Unbounded);
    while (ray - before > 1) {
      const long long mid = before + (ray - before) / 2;
      (at_work(static_cast<double>(mid)).status == Status::IterationLimit ? before : ray) = mid;
    }
    const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
    const SolveResult s = at_work(static_cast<double>(ray));
    if (!CHECK(s.status == Status::InfeasibleOrUnbounded && !s.has_solution)) print("a ray, no point", false, s, since(c0));
    // Stopped at the first point, so before the confirmation: the answer stays, unconfirmed.
    SolverParams q = p;
    q.on_incumbent = [](const std::vector<double>&, double, double) { return true; };
    const UnboundedConfirmCounts c1 = unbounded_confirm_counts();
    const SolveResult u = solve(m, q);
    const UnboundedConfirmCounts c = since(c1);
    if (!CHECK(u.status == Status::Unbounded && u.has_solution && c.asked == 1 && c.kept == 1 && c.claimed == 0))
      print("stopped at the point", false, u, c);
  }
  // By the clock: which of the three it is depends on the machine, but for no time at all.
  const Model m = chain(5000, 1.01);
  CHECK(run(m, false, 1, 0.0).status == Status::TimeLimit);
  for (const double limit : {0.02, 0.1, 0.3}) {
    const UnboundedConfirmCounts c0 = unbounded_confirm_counts();
    const SolveResult s = run(m, false, 1, limit);
    if (!CHECK(s.status == Status::TimeLimit || (s.status == Status::InfeasibleOrUnbounded && !s.has_solution) ||
               (s.status == Status::Unbounded && s.has_solution)))
      print("a short limit", false, s, since(c0));
  }
}
