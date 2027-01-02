// popso_offer_solution (pull request 5, T-1395): a solution handed to a solve from another thread. What is checked is
// what the function promises, and never by a sleep: a solve returns nothing worse than an offer it was given in time, an
// offer after that is the next solve's, a point that is no solution of the model is refused. Where two threads have to
// be at certain places at the same time, they wait for each other at POPSO_TEST_POINT, which only this copy of the C API
// has.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Set while no other thread runs.
std::function<void(std::string_view)> g_at_point;

void at_point(std::string_view where) {
  if (g_at_point) g_at_point(where);
}

}  // namespace

#define POPSO_STATIC
#define POPSO_TEST_POINT(where) at_point(where)
#include "../src/api/popso_c.cpp"

#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/exact_cover.hpp"
#include "test_framework.hpp"

namespace {

struct Free {
  void operator()(popso_model* m) const { popso_free(m); }
};
using Handle = std::unique_ptr<popso_model, Free>;

// g_at_point for the time of the scope.
class AtPoint {
 public:
  explicit AtPoint(std::function<void(std::string_view)> f) { g_at_point = std::move(f); }
  AtPoint(const AtPoint&) = delete;
  AtPoint& operator=(const AtPoint&) = delete;
  ~AtPoint() { g_at_point = nullptr; }
};

// A place that a thread waits for another one to reach. The time is for a test that would hang otherwise.
class Reached {
 public:
  void set() {
    std::lock_guard<std::mutex> lk(mu_);
    set_ = true;
    cv_.notify_all();
  }
  bool wait() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(120), [this] { return set_; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool set_ = false;
};

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

void set_params(popso_model* m, int threads, bool presolve = true) {
  CHECK_EQ(popso_set_param(m, "threads", threads), POPSO_OK);
  CHECK_EQ(popso_set_param(m, "time_limit", 120.0), POPSO_OK);
  CHECK_EQ(popso_set_param(m, "mem_limit", static_cast<double>(milp_test::kTestMemLimitMb)), POPSO_OK);
  CHECK_EQ(popso_set_param(m, "presolve", presolve), POPSO_OK);
  m->params.trace_incumbents = true;
}

// min c x, A x >= b, x >= 0 and integer. Column n + j is column j again at a higher cost: presolve removes it.
constexpr int kTwins = 30;
Handle covering(unsigned seed) {
  Rng rng(seed);
  Handle m(popso_create());
  constexpr int rows = 20;
  for (int twin = 0; twin < 2; ++twin) {
    for (int j = 0; j < kTwins; ++j) {
      const double cost = twin ? m->model.obj[static_cast<size_t>(j)] + 7.0 : draw(rng, 20, 60);
      CHECK_EQ(popso_add_var(m.get(), 0.0, POPSO_INFINITY, cost, POPSO_INTEGER, nullptr, nullptr), POPSO_OK);
    }
  }
  for (int i = 0; i < rows; ++i) {
    std::vector<int> cols;
    std::vector<double> vals;
    for (int j = 0; j < kTwins; ++j) {
      if (j % rows != i && draw(rng, 0, 4) != 0) continue;
      const double v = draw(rng, 1, 4);
      cols.insert(cols.end(), {j, kTwins + j});
      vals.insert(vals.end(), {v, v});
    }
    CHECK_EQ(popso_add_row(m.get(), static_cast<int>(cols.size()), cols.data(), vals.data(), draw(rng, 3, 11),
                           POPSO_INFINITY, nullptr, nullptr), POPSO_OK);
  }
  return m;
}

int num_vars(const Handle& m) { return popso_num_vars(m.get()); }

int offer(const Handle& m, const std::vector<double>& x) {
  return popso_offer_solution(m.get(), x.data(), static_cast<int>(x.size()));
}

double objective(const Handle& m) {
  double v = std::numeric_limits<double>::quiet_NaN();
  CHECK_EQ(popso_get_objective(m.get(), &v), POPSO_OK);
  return v;
}

std::vector<double> solution(const Handle& m) {
  std::vector<double> x(static_cast<size_t>(num_vars(m)));
  CHECK_EQ(popso_get_solution(m.get(), x.data(), num_vars(m)), POPSO_OK);
  return x;
}

bool traced(const Handle& m, const char* source) {
  for (const milp::IncumbentEvent& e : m->result.incumbent_trace) {
    if (e.source == source) return true;
  }
  return false;
}

// Whether an offer waits for a solve.
bool waiting(const Handle& m) {
  std::lock_guard<std::mutex> lk(m->offered.mu);
  return !m->offered.x.empty();
}

// The last error without a handle, which is where popso_offer_solution leaves its own.
bool refused(int code, const char* why) {
  return code == POPSO_ERROR_INVALID_ARGUMENT && std::string(popso_last_error(nullptr)).find(why) != std::string::npos;
}

}  // namespace

// The solve begins while another thread is inside the offer. The solve has rows to merge into the matrix that the offer
// reads: it has to wait until the offer has done so.
TEST(offer_while_a_solve_begins) {
  const Handle m = covering(1);
  set_params(m.get(), 2);
  const std::vector<double> x(static_cast<size_t>(num_vars(m)), 11.0);
  REQUIRE(!m->pend_val.empty());
  Reached inside, tried;
  bool met_offer = false, met_solve = false, locked = false;
  int code = -1;
  {
    const AtPoint at([&](std::string_view where) {
      if (where == "offer reads the model") {
        inside.set();
        met_solve = tried.wait();
      } else if (where == "solve begins") {
        met_offer = inside.wait();
        locked = !m->matrix_mu.try_lock();
        if (!locked) m->matrix_mu.unlock();
        tried.set();
      }
    });
    std::thread other([&] { code = offer(m, x); });
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
    other.join();
  }
  CHECK(met_offer && met_solve);
  CHECK(locked);
  CHECK_EQ(code, POPSO_OK);
  CHECK_EQ(popso_get_status(m.get()), POPSO_STATUS_OPTIMAL);
  CHECK(objective(m) <= m->model.objective_value(x));
}

// Between two solves an offer may meet the queries that merge the pending rows as well (seen by a thread sanitizer).
TEST(offer_beside_a_query) {
  for (unsigned seed = 0; seed < 20; ++seed) {
    const Handle m = covering(seed);
    const std::vector<double> x(static_cast<size_t>(num_vars(m)), 11.0);
    const long long pending = static_cast<long long>(m->pend_val.size());
    int code = -1;
    std::thread other([&] { code = offer(m, x); });
    CHECK_EQ(popso_num_nonzeros(m.get()), pending);
    other.join();
    CHECK_EQ(code, POPSO_OK);
    CHECK(waiting(m));
  }
}

TEST(offer_of_no_solution_is_refused) {
  const Handle m = covering(2);
  const size_t n = static_cast<size_t>(num_vars(m));
  const std::vector<double> x(n, 11.0);
  CHECK(refused(offer(m, std::vector<double>(n - 1, 11.0)), "one value per variable"));
  CHECK(refused(offer(m, std::vector<double>(n + 1, 11.0)), "one value per variable"));
  CHECK(refused(offer(m, {}), "one value per variable"));
  CHECK(refused(popso_offer_solution(m.get(), nullptr, static_cast<int>(n)), "one value per variable"));
  CHECK(refused(popso_offer_solution(nullptr, x.data(), static_cast<int>(n)), "null model handle"));
  CHECK(refused(offer(m, std::vector<double>(n, 11.5)), "violates the model"));  // every row holds
  CHECK(refused(offer(m, std::vector<double>(n, 0.0)), "violates the model"));
  constexpr double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  for (const double bad : {11.0 + 1e-3, -1.0, nan, inf, -inf}) {
    std::vector<double> y = x;
    y[3] = bad;
    CHECK(refused(offer(m, y), "violates the model"));
  }
  CHECK(!waiting(m));
  // The better one stays, in whichever order they come.
  const std::vector<double> better(n, 10.0), worse(n, 12.0);
  CHECK_EQ(offer(m, x), POPSO_OK);
  CHECK_EQ(offer(m, worse), POPSO_OK);
  CHECK(m->offered.x == x);
  CHECK_EQ(offer(m, better), POPSO_OK);
  CHECK(m->offered.x == better);
}

// Integer values within the tolerance are rounded: they make no offer better than it is. Where the model does not hold the
// rounded point, the one given stays.
TEST(offer_with_integers_off_by_the_tolerance) {
  const Handle m = covering(2);
  const size_t n = static_cast<size_t>(num_vars(m));
  const std::vector<double> x(n, 11.0);
  for (const double off : {-4e-7, 0.0, 4e-7}) {
    CHECK_EQ(offer(m, std::vector<double>(n, 11.0 + off)), POPSO_OK);
    CHECK(m->offered.x == x);
    CHECK_EQ(m->offered.key.load(), m->model.objective_value(x));
  }
  // y <= 1e6 b
  const Handle big(popso_create());
  CHECK_EQ(popso_add_var(big.get(), 0.0, 1.0, 1.0, POPSO_BINARY, nullptr, nullptr), POPSO_OK);
  CHECK_EQ(popso_add_var(big.get(), 0.0, 1.0, -1.0, POPSO_CONTINUOUS, nullptr, nullptr), POPSO_OK);
  const int cols[2] = {0, 1};
  const double vals[2] = {-1e6, 1.0};
  CHECK_EQ(popso_add_row(big.get(), 2, cols, vals, -POPSO_INFINITY, 0.0, nullptr, nullptr), POPSO_OK);
  const std::vector<double> given = {5e-7, 0.5};
  CHECK_EQ(offer(big, given), POPSO_OK);
  CHECK(big->offered.x == given);
}

// The offered point uses the columns that presolve removes. No search can take it, and the solve still returns nothing
// worse, also when it is stopped before it has looked for anything.
TEST(offer_that_presolve_removes) {
  int stopped_without = 0;
  for (unsigned seed = 10; seed < 16; ++seed) {
    const Handle m = covering(seed);
    set_params(m.get(), 2);
    REQUIRE(popso_solve(m.get()) == POPSO_OK);
    REQUIRE(popso_get_status(m.get()) == POPSO_STATUS_OPTIMAL);
    const double optimum = objective(m);
    std::vector<double> x = solution(m);
    for (size_t j = 0; j < kTwins; ++j) x[kTwins + j] += std::exchange(x[j], 0.0);
    const double value = m->model.objective_value(x);
    REQUIRE(value > optimum + 1.0);
    {
      milp::MipProblem p;
      REQUIRE(milp::MipProblem::from_model(m->model, &p));
      milp::Presolver pre;
      REQUIRE(pre.run(p, milp::PresolveOptions(), milp::Logger(0)) == milp::PresolveStatus::Reduced);
      REQUIRE(pre.reduced().max_violation(pre.crush(x)) > 0.5);
    }
    CHECK_EQ(offer(m, x), POPSO_OK);
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
    CHECK_EQ(popso_get_status(m.get()), POPSO_STATUS_OPTIMAL);
    CHECK_NEAR(objective(m), optimum, 1e-6);
    CHECK(!traced(m, "offered"));
    CHECK(!waiting(m));
    // Stopped at once.
    CHECK_EQ(popso_set_param(m.get(), "time_limit", 0.0), POPSO_OK);
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
    stopped_without += !popso_has_solution(m.get()) || objective(m) > value + 1e-6;
    CHECK_EQ(offer(m, x), POPSO_OK);
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
    CHECK_EQ(popso_get_status(m.get()), POPSO_STATUS_TIME_LIMIT);
    REQUIRE(popso_has_solution(m.get()) == 1);
    CHECK(objective(m) <= value + 1e-6);
    CHECK(m->model.violation(solution(m)).max() <= 1e-6);
    // Without presolve the search has it before its own first point.
    set_params(m.get(), 2, false);
    CHECK_EQ(offer(m, x), POPSO_OK);
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
    CHECK_NEAR(objective(m), optimum, 1e-6);
    REQUIRE(!m->result.incumbent_trace.empty());
    CHECK_EQ(m->result.incumbent_trace.front().source, std::string("offered"));
  }
  CHECK(stopped_without > 0);  // otherwise the stopped solves above show nothing
}

// An offer after the solve's last look at it is the next solve's; one that a solve has read is gone with that solve.
TEST(offer_that_comes_too_late) {
  const Handle m = covering(3);
  set_params(m.get(), 2);
  REQUIRE(popso_solve(m.get()) == POPSO_OK);
  const std::vector<double> best = solution(m);
  const double optimum = objective(m);
  CHECK_EQ(popso_set_param(m.get(), "time_limit", 0.0), POPSO_OK);
  int code = -1;
  {
    const AtPoint at([&](std::string_view where) {
      if (where == "solve ended") std::thread([&] { code = offer(m, best); }).join();
    });
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  }
  CHECK_EQ(code, POPSO_OK);
  CHECK(!popso_has_solution(m.get()) || objective(m) > optimum + 1e-6);  // this solve did not have it
  CHECK(waiting(m));
  CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  REQUIRE(popso_has_solution(m.get()) == 1);
  CHECK_NEAR(objective(m), optimum, 1e-6);
  CHECK(!waiting(m));
  // A solve that has read one, and then a better one too late.
  const std::vector<double> poor(best.size(), 11.0);
  CHECK_EQ(offer(m, poor), POPSO_OK);
  {
    const AtPoint at([&](std::string_view where) {
      if (where == "solve ended") code = offer(m, best);
    });
    CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  }
  CHECK(waiting(m));
  CHECK(m->offered.x == best);
  // A deterministic solve takes none, and keeps none for later.
  CHECK_EQ(popso_set_param(m.get(), "deterministic", 1.0), POPSO_OK);
  CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  CHECK(!popso_has_solution(m.get()) || objective(m) > optimum + 1e-6);
  CHECK(!waiting(m));
}

// A set partition is enumerated (MILP_EXACT_COVER), without a look at an offer. Stopped by a limit, the solve returns the
// offer all the same.
TEST(offer_beside_a_model_class) {
  Rng rng(4);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  const Handle m(popso_create());
  constexpr int rows = 14, cols = 400;
  std::vector<std::vector<int>> in_row(rows);
  for (int j = 0; j < cols; ++j) {
    const int k = j < rows ? 1 : draw(rng, 3, rows / 2);
    CHECK_EQ(popso_add_var(m.get(), 0.0, 1.0, j < rows ? draw(rng, 50, 130) : draw(rng, 70, 160) + 10 * k, POPSO_BINARY,
                           nullptr, nullptr), POPSO_OK);
    std::vector<char> has(rows, 0);
    for (int left = k; left > 0;) {
      const int i = j < rows ? j : draw(rng, 0, rows - 1);
      if (has[static_cast<size_t>(i)]) continue;
      has[static_cast<size_t>(i)] = 1, --left;
      in_row[static_cast<size_t>(i)].push_back(j);
    }
  }
  for (const std::vector<int>& r : in_row) {
    const std::vector<double> ones(r.size(), 1.0);
    CHECK_EQ(popso_add_row(m.get(), static_cast<int>(r.size()), r.data(), ones.data(), 1.0, 1.0, nullptr, nullptr), POPSO_OK);
  }
  set_params(m.get(), 1);
  const milp::ExactCoverCounts before = milp::exact_cover_counts();
  REQUIRE(popso_solve(m.get()) == POPSO_OK);
  REQUIRE(milp::exact_cover_counts().optimal == before.optimal + 1);
  const double optimum = objective(m);
  const std::vector<double> best = solution(m);
  CHECK_EQ(popso_set_param(m.get(), "time_limit", 0.0), POPSO_OK);
  CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  CHECK(!popso_has_solution(m.get()) || objective(m) > optimum + 1e-6);
  int calls = 0;
  const auto count = [](void* data, double, double, const double*, int) { return ++*static_cast<int*>(data), 0; };
  CHECK_EQ(popso_set_incumbent_callback(m.get(), count, &calls), POPSO_OK);
  CHECK_EQ(offer(m, best), POPSO_OK);
  CHECK_EQ(popso_solve(m.get()), POPSO_OK);
  CHECK_EQ(milp::exact_cover_counts().stopped, before.stopped + 2);
  CHECK_EQ(popso_get_status(m.get()), POPSO_STATUS_TIME_LIMIT);
  REQUIRE(popso_has_solution(m.get()) == 1);
  CHECK_NEAR(objective(m), optimum, 1e-6);
  CHECK(m->result.bound <= objective(m));
  CHECK(solution(m) == best);
  CHECK(calls > 0);
  CHECK(traced(m, "offered"));
}

// Solves that work on other columns or for another objective do not look at an offer, also where the caller is C++ and
// nothing has refused it before.
TEST(offer_is_not_for_every_model) {
  for (int kind = 0; kind < 3; ++kind) {
    const Handle m = covering(5);
    set_params(m.get(), 2);
    if (kind == 1) {
      const int var = 0;
      const double one = 1.0;
      CHECK_EQ(popso_add_objective(m.get(), 1, &var, &one, 0.0, -1, 1.0, 0.0, 0.0, nullptr, nullptr), POPSO_OK);
    } else if (kind == 2) {
      const int pair[2] = {0, 1};
      CHECK_EQ(popso_add_sos(m.get(), POPSO_SOS1, 2, pair, nullptr, nullptr, nullptr), POPSO_OK);
    }
    const std::vector<double> x(static_cast<size_t>(num_vars(m)), 11.0);
    if (kind > 0) CHECK(refused(offer(m, x), "only for linear models"));
    CHECK_EQ(popso_num_nonzeros(m.get()), static_cast<long long>(m->model.A.nnz()));  // merges the rows
    milp::OfferedSolution offered;
    offered.x = x, offered.key = m->model.objective_value(x);
    milp::SolverParams params = m->params;
    params.offered = &offered;
    CHECK(milp::solve(m->model, params).status == milp::Status::Optimal);
    CHECK_EQ(offered.read, kind == 0);
  }
}
