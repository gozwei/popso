/* Tests of the C API (include/popso.h), compiled as C99. */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200112L /* setenv */
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "popso.h"

static int failures = 0;
static int checks = 0;
static int trace = 0; /* C_API_TRACE=1: print every check's line (to find a crash) */

#define CHECK(cond)                                                       \
  do {                                                                    \
    int ok_;                                                              \
    ++checks;                                                             \
    if (trace) fprintf(stderr, "  line %d\n", __LINE__);                 \
    ok_ = (cond) != 0;                                                    \
    if (trace) fprintf(stderr, "  line %d done\n", __LINE__);            \
    if (!ok_) {                                                           \
      ++failures;                                                         \
      fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond); \
    }                                                                     \
  } while (0)

#define CHECK_OK(call) CHECK((call) == POPSO_OK)
#define CHECK_NEAR(a, b) CHECK(fabs((a) - (b)) <= 1e-6 * (1.0 + fabs(b)))

/* max 5x + 4y + 3z  s.t.  2x + 3y + z <= 5,  4x + y + 2z <= 11,  3x + 4y + 2z <= 8,  x, y, z >= 0 integer.
 * Optimum 13 at (2, 0, 1). */
static popso_model* build_small(void) {
  popso_model* m = popso_create();
  int x, y, z;
  CHECK(m != NULL);
  CHECK_OK(popso_set_model_name(m, "small"));
  CHECK_OK(popso_add_var(m, 0.0, POPSO_INFINITY, 5.0, POPSO_INTEGER, "x", &x));
  CHECK_OK(popso_add_var(m, 0.0, POPSO_INFINITY, 4.0, POPSO_INTEGER, "y", &y));
  CHECK_OK(popso_add_var(m, 0.0, POPSO_INFINITY, 3.0, POPSO_INTEGER, NULL, &z));
  CHECK(x == 0 && y == 1 && z == 2);
  {
    const int starts[4] = {0, 3, 6, 9};
    const int cols[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    const double vals[9] = {2, 3, 1, 4, 1, 2, 3, 4, 2};
    const double ub[3] = {5, 11, 8};
    CHECK_OK(popso_add_rows(m, 3, starts, cols, vals, NULL, ub, NULL));
  }
  CHECK_OK(popso_set_objective_sense(m, POPSO_MAXIMIZE));
  return m;
}

static void test_basics(void) {
  const char* v = popso_version();
  CHECK(v != NULL && strlen(v) > 0);
  CHECK(strcmp(popso_status_string(POPSO_STATUS_OPTIMAL), "OPTIMAL") == 0);
  CHECK(strcmp(popso_status_string(12345), "INVALID") == 0);
  /* Null handles are rejected, with a per-thread error message. */
  CHECK(popso_solve(NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(strlen(popso_last_error(NULL)) > 0);
  popso_free(NULL);
}

static void test_build_and_solve(void) {
  popso_model* m = build_small();
  double obj, bound, gap, t, x[3], lb, ub, c;
  int open = -1;
  long long nodes;
  int vt;
  CHECK(popso_num_vars(m) == 3);
  CHECK(popso_num_rows(m) == 3);
  CHECK(popso_num_nonzeros(m) == 9);
  CHECK(strcmp(popso_get_var_name(m, 2), "C2") == 0);
  CHECK(strcmp(popso_get_row_name(m, 0), "R0") == 0);
  CHECK(popso_get_var_name(m, 3) == NULL);
  CHECK(popso_find_var(m, "y") == 1);
  CHECK(popso_find_var(m, "nope") == -1);
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, &c, &vt));
  CHECK(lb == 0.0 && isinf(ub) && c == 5.0 && vt == POPSO_INTEGER);
  CHECK_OK(popso_get_row(m, 1, &lb, &ub));
  CHECK(isinf(lb) && lb < 0 && ub == 11.0);
  CHECK(popso_get_objective_sense(m) == POPSO_MAXIMIZE);

  CHECK(popso_get_status(m) == POPSO_STATUS_NOT_SOLVED);
  CHECK(popso_get_objective(m, &obj) == POPSO_ERROR_NOT_SOLVED);
  CHECK(popso_get_gap_open(m, &open) == POPSO_ERROR_NOT_SOLVED);
  CHECK(strlen(popso_last_error(m)) > 0);

  CHECK_OK(popso_solve(m));
  CHECK(strlen(popso_last_error(m)) == 0);
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK(popso_has_solution(m) == 1);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 13.0);
  CHECK_OK(popso_get_bound(m, &bound));
  CHECK_NEAR(bound, 13.0);
  CHECK_OK(popso_get_gap(m, &gap));
  CHECK(gap <= 1e-4);
  CHECK_OK(popso_get_gap_open(m, &open));
  CHECK(open == 0);
  CHECK(popso_get_gap_open(m, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_get_node_count(m, &nodes));
  CHECK(nodes >= 0);
  CHECK_OK(popso_get_solve_time(m, &t));
  CHECK(t >= 0.0);
  CHECK(popso_get_solution(m, x, 2) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_get_solution(m, x, 3));
  CHECK_NEAR(x[0], 2.0);
  CHECK_NEAR(x[1], 0.0);
  CHECK_NEAR(x[2], 1.0);

  /* A change discards the result; a tighter bound changes the optimum. */
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 1.0));
  CHECK(popso_get_status(m) == POPSO_STATUS_NOT_SOLVED);
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK(obj < 13.0 - 1e-6);

  /* Objective constant and coefficients. */
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, POPSO_INFINITY));
  CHECK_OK(popso_set_objective_constant(m, 100.0));
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 113.0);
  {
    const int vars[1] = {0};
    const double vals[1] = {1.0};
    CHECK_OK(popso_set_objective(m, 1, vars, vals)); /* max x + 100 */
  }
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 102.0); /* x <= 2 from 3x + 4y + 2z <= 8 */
  popso_free(m);
}

static void test_errors_and_params(void) {
  popso_model* m = popso_create();
  double v;
  const int bad_col[1] = {5};
  const double one[1] = {1.0};
  CHECK(popso_add_var(m, 0.0, 1.0, 0.0, 7, "x", NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_num_vars(m) == 0);
  CHECK(popso_add_var(m, NAN, 1.0, 0.0, POPSO_CONTINUOUS, "x", NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_add_var(m, -3.0, 9.0, 1.0, POPSO_BINARY, "b", NULL));
  CHECK_OK(popso_get_var(m, 0, &v, NULL, NULL, NULL));
  CHECK(v == 0.0); /* binary bounds are clamped to [0, 1] */
  CHECK(popso_add_row(m, 1, bad_col, one, 0.0, 1.0, "r", NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_num_rows(m) == 0);
  CHECK(popso_set_var_bounds(m, 3, 0.0, 1.0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(strstr(popso_last_error(m), "out of range") != NULL);

  CHECK(popso_set_param(m, "no_such_param", 1.0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_set_param(m, "threads", 1.5) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_set_param(m, "deterministic", 2.0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_set_param(m, "threads", 2));
  CHECK_OK(popso_set_param(m, "time_limit", 30));
  CHECK_OK(popso_set_param(m, "mip_gap", 1e-6));
  CHECK_OK(popso_set_param(m, "seed", 7));
  CHECK_OK(popso_set_param(m, "deterministic", 1));
  CHECK_OK(popso_set_param(m, "node_limit", 1000));
  CHECK_OK(popso_get_param(m, "mem_limit", &v));
  CHECK(v >= 4096.0); /* the limit in effect: half of the machine's memory, at least 4096 MB */
  CHECK_OK(popso_set_param(m, "mem_limit", 512));
  CHECK_OK(popso_get_param(m, "mem_limit", &v));
  CHECK(v == 512.0);
  CHECK_OK(popso_set_param(m, "presolve", 0));
  CHECK(popso_set_param(m, "lp_method", 3) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_get_param(m, "lp_method", &v));
  CHECK(v == 0.0); /* auto */
  CHECK_OK(popso_set_param(m, "lp_method", 2));
  CHECK_OK(popso_get_param(m, "lp_method", &v));
  CHECK(v == 2.0);
  CHECK_OK(popso_get_param(m, "threads", &v));
  CHECK(v == 2.0);
  CHECK_OK(popso_get_param(m, "verbosity", &v));
  CHECK(v == 0.0); /* the library is silent by default */
  CHECK_OK(popso_get_param(m, "mip_gap", &v));
  CHECK(v == 1e-6);
  CHECK_OK(popso_get_param(m, "presolve", &v));
  CHECK(v == 0.0);
  CHECK(popso_read_mps(m, "/nonexistent/dir/model.mps") == POPSO_ERROR_IO);
  CHECK(popso_num_vars(m) == 1); /* unchanged */
  CHECK(popso_write_solution(m, "x.sol") == POPSO_ERROR_NOT_SOLVED);
  popso_free(m);
}

static void test_infeasible_and_lp(void) {
  popso_model* m = popso_create();
  const int cols[2] = {0, 1};
  const double ones[2] = {1.0, 1.0};
  double obj, x[2];
  CHECK_OK(popso_add_vars(m, 2, NULL, NULL, NULL, NULL, NULL));
  CHECK_OK(popso_add_row(m, 2, cols, ones, 3.0, POPSO_INFINITY, "lo", NULL));
  CHECK_OK(popso_add_row(m, 2, cols, ones, -POPSO_INFINITY, 2.0, "hi", NULL));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_INFEASIBLE);
  CHECK(popso_has_solution(m) == 0);
  CHECK(popso_get_objective(m, &obj) == POPSO_ERROR_NO_SOLUTION);
  popso_free(m);

  /* LP: min x + y  s.t.  x + 2y >= 2,  3x + y >= 3  ->  (0.8, 0.6), objective 1.4. */
  m = popso_create();
  {
    const double c[2] = {1.0, 1.0};
    const char* names[2] = {"x", "y"};
    const double a1[2] = {1.0, 2.0}, a2[2] = {3.0, 1.0};
    CHECK_OK(popso_add_vars(m, 2, NULL, NULL, c, NULL, names));
    CHECK_OK(popso_add_row(m, 2, cols, a1, 2.0, POPSO_INFINITY, NULL, NULL));
    CHECK_OK(popso_add_row(m, 2, cols, a2, 3.0, POPSO_INFINITY, NULL, NULL));
  }
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 1.4);
  CHECK_OK(popso_get_solution(m, x, 2));
  CHECK_NEAR(x[0], 0.8);
  CHECK_NEAR(x[1], 0.6);
  /* LP duals (default duals = 1): y = (0.4, 0.2), reduced costs 0, both rows at their lower bounds. */
  {
    double y[2], d[2], v;
    int vs[2], rs[2];
    CHECK_OK(popso_get_param(m, "duals", &v));
    CHECK(v == 1.0);
    CHECK(popso_has_duals(m) == 1);
    CHECK_OK(popso_get_duals(m, y, 2));
    CHECK_NEAR(y[0], 0.4);
    CHECK_NEAR(y[1], 0.2);
    CHECK_OK(popso_get_reduced_costs(m, d, 2));
    CHECK(fabs(d[0]) < 1e-9 && fabs(d[1]) < 1e-9);
    CHECK(popso_has_basis(m) == 1);
    CHECK_OK(popso_get_basis(m, vs, rs));
    CHECK(vs[0] == POPSO_BASIS_BASIC && vs[1] == POPSO_BASIS_BASIC);
    CHECK(rs[0] == POPSO_BASIS_LOWER && rs[1] == POPSO_BASIS_LOWER);
    CHECK_OK(popso_get_basis(m, NULL, rs));
    /* Maximizing -x - y: the same point, duals of the opposite sign. */
    {
      const int all[2] = {0, 1};
      const double neg[2] = {-1.0, -1.0};
      CHECK_OK(popso_set_objective(m, 2, all, neg));
      CHECK_OK(popso_set_objective_sense(m, POPSO_MAXIMIZE));
    }
    CHECK_OK(popso_solve(m));
    CHECK_OK(popso_get_duals(m, y, 2));
    CHECK_NEAR(y[0], -0.4);
    CHECK_NEAR(y[1], -0.2);
    CHECK_OK(popso_set_param(m, "duals", 0));
    CHECK_OK(popso_solve(m));
    CHECK(popso_has_duals(m) == 0 && popso_has_basis(m) == 0);
    CHECK(popso_get_basis(m, vs, rs) == POPSO_ERROR_NO_SOLUTION);
    CHECK(popso_set_param(m, "duals", 3) == POPSO_ERROR_INVALID_ARGUMENT);
  }
  popso_free(m);
}

/* Incumbent callback: records the objectives; stops after `stop_after` calls (0: never). */
struct cb_state {
  int calls;
  int stop_after;
  int num_vars;
  double objectives[64];
  double bounds[64];
};

static int record_incumbent(void* data, double objective, double bound, const double* x, int num_vars) {
  struct cb_state* s = (struct cb_state*)data;
  (void)x;
  if (s->calls < 64) {
    s->objectives[s->calls] = objective;
    s->bounds[s->calls] = bound;
  }
  ++s->calls;
  s->num_vars = num_vars;
  return s->stop_after > 0 && s->calls >= s->stop_after;
}

static void test_control_and_fixed_duals(void) {
  popso_model* m = build_small();
  struct cb_state st;
  double obj, y[3], d[3];
  int k;
  memset(&st, 0, sizeof st);
  CHECK(popso_interrupt(NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  /* An interrupt while no solve runs does not affect the next solve. */
  CHECK_OK(popso_interrupt(m));
  CHECK_OK(popso_set_incumbent_callback(m, record_incumbent, &st));
  CHECK_OK(popso_set_param(m, "duals", 2));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK(st.calls >= 1 && st.num_vars == 3);
  CHECK_NEAR(st.objectives[st.calls - 1], 13.0);
  /* Maximization: strictly better but for the last call, the returned solution. */
  for (k = 1; k + 1 < st.calls && k < 64; ++k) CHECK(st.objectives[k] > st.objectives[k - 1]);
  for (k = 0; k < st.calls && k < 64; ++k) CHECK(st.bounds[k] >= st.objectives[k] - 1e-9);
  /* Fixed-MIP duals: every variable is integer, so y = 0 and d = c. */
  CHECK(popso_has_duals(m) == 2);
  CHECK_OK(popso_get_duals(m, y, 3));
  CHECK_OK(popso_get_reduced_costs(m, d, 3));
  CHECK(y[0] == 0.0 && y[1] == 0.0 && y[2] == 0.0);
  CHECK_NEAR(d[0], 5.0);
  CHECK_NEAR(d[2], 3.0);
  CHECK_OK(popso_set_incumbent_callback(m, NULL, NULL));
  st.calls = 0;
  CHECK_OK(popso_solve(m));
  CHECK(st.calls == 0);
  popso_free(m);

  /* A callback that asks to stop at the first incumbent of a harder model. */
  m = popso_create();
  if (popso_read_mps(m, POPSO_SOURCE_DIR "/benchmarks/instances/cflp_medium_1.mps") == POPSO_OK) {
    memset(&st, 0, sizeof st);
    st.stop_after = 1;
    CHECK_OK(popso_set_param(m, "threads", 2));
    CHECK_OK(popso_set_incumbent_callback(m, record_incumbent, &st));
    CHECK_OK(popso_solve(m));
    CHECK(popso_get_status(m) == POPSO_STATUS_INTERRUPTED);
    CHECK(st.calls == 1);
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK(obj <= st.objectives[0] + 1e-6 * fabs(obj));
    CHECK(strcmp(popso_status_string(POPSO_STATUS_INTERRUPTED), "INTERRUPTED") == 0);
  }
  popso_free(m);
}

/* Hands over a solution at the first incumbent, and stops the solve. */
struct offer_state {
  popso_model* m;
  const double* x;
  int calls;
  int code;
};

static int offer_at_first(void* data, double objective, double bound, const double* x, int num_vars) {
  struct offer_state* s = (struct offer_state*)data;
  (void)objective;
  (void)bound;
  (void)x;
  if (s->calls++ == 0) s->code = popso_offer_solution(s->m, s->x, num_vars);
  return 1;
}

static void test_offer_solution(void) {
  const double best[3] = {2, 0, 1}, other[3] = {0, 0, 4}, broken[3] = {9, 9, 9};
  const int pair[2] = {0, 1};
  popso_model* m = build_small();
  double obj, optimum;
  CHECK(popso_offer_solution(NULL, best, 3) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_offer_solution(m, best, 2) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_offer_solution(m, broken, 3) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(strstr(popso_last_error(NULL), "violates the model") != NULL);
  /* A change of the model drops an offer: x <= 1 leaves 12 at (0, 0, 4). */
  CHECK_OK(popso_offer_solution(m, best, 3));
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 1.0));
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 12.0);
  CHECK_OK(popso_offer_solution(m, other, 3));
  CHECK_OK(popso_add_sos(m, POPSO_SOS1, 2, pair, NULL, NULL, NULL));
  CHECK(popso_offer_solution(m, other, 3) == POPSO_ERROR_INVALID_ARGUMENT);
  popso_free(m);

  m = popso_create();
  if (popso_read_mps(m, POPSO_SOURCE_DIR "/benchmarks/instances/cflp_medium_1.mps") == POPSO_OK) {
    const int n = popso_num_vars(m);
    double* x = (double*)malloc(sizeof(double) * (size_t)n);
    struct cb_state st;
    struct offer_state s;
    CHECK_OK(popso_set_param(m, "threads", 2));
    CHECK_OK(popso_solve(m));
    CHECK_OK(popso_get_objective(m, &optimum));
    CHECK_OK(popso_get_solution(m, x, n));
    /* Before a solve that stops at its first incumbent, whichever that is: nothing worse is returned. */
    memset(&st, 0, sizeof st);
    st.stop_after = 1;
    CHECK_OK(popso_set_incumbent_callback(m, record_incumbent, &st));
    CHECK_OK(popso_offer_solution(m, x, n));
    CHECK_OK(popso_solve(m));
    CHECK(st.calls == 1);
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK(obj <= optimum + 1e-6 * fabs(optimum));
    /* During a solve that stops right after it. */
    s.m = m, s.x = x, s.calls = 0, s.code = -1;
    CHECK_OK(popso_set_incumbent_callback(m, offer_at_first, &s));
    CHECK_OK(popso_solve(m));
    CHECK(s.calls == 1 && s.code == POPSO_OK);
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK(obj <= optimum + 1e-6 * fabs(optimum));
    free(x);
  }
  popso_free(m);
}

static void test_files_and_start(void) {
  const char* mps = POPSO_BINARY_DIR "/c_api_test_small.mps";
  const char* sol = POPSO_BINARY_DIR "/c_api_test_small.sol";
  popso_model* m = build_small();
  popso_model* r;
  double obj;
  CHECK_OK(popso_write_mps(m, mps));
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_write_solution(m, sol));
  popso_free(m);

  r = popso_create();
  CHECK_OK(popso_read_mps(r, mps));
  CHECK(popso_num_vars(r) == 3 && popso_num_rows(r) == 3);
  CHECK(popso_get_objective_sense(r) == POPSO_MAXIMIZE);
  CHECK(popso_find_var(r, "x") == 0);
  /* A complete start read from the solution file. */
  CHECK_OK(popso_read_start(r, sol));
  CHECK_OK(popso_solve(r));
  CHECK(popso_get_status(r) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(r, &obj));
  CHECK_NEAR(obj, 13.0);
  /* A partial start (x = 2), and a start that cannot be completed (x = 2, y = 2 violates row 0). */
  {
    const int vars[2] = {0, 1};
    const double vals[2] = {2.0, 2.0};
    CHECK_OK(popso_set_start(r, 1, vars, vals));
    CHECK_OK(popso_solve(r));
    CHECK_OK(popso_get_objective(r, &obj));
    CHECK_NEAR(obj, 13.0);
    CHECK_OK(popso_set_start(r, 2, vars, vals));
    CHECK_OK(popso_solve(r));
    CHECK_OK(popso_get_objective(r, &obj));
    CHECK_NEAR(obj, 13.0);
  }
  CHECK(popso_set_start(r, 2, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_clear_start(r));
  CHECK(popso_read_start(r, POPSO_BINARY_DIR "/c_api_test_missing.sol") == POPSO_ERROR_IO);
  popso_free(r);

  /* A generated benchmark instance. */
  r = popso_create();
  CHECK_OK(popso_read_mps(r, POPSO_SOURCE_DIR "/benchmarks/instances/knapsack_tiny_1.mps"));
  CHECK_OK(popso_set_param(r, "threads", 1));
  CHECK_OK(popso_solve(r));
  CHECK(popso_get_status(r) == POPSO_STATUS_OPTIMAL);
  popso_free(r);
  remove(mps);
  remove(sol);
}

static int write_text(const char* filename, const char* text) {
  FILE* f = fopen(filename, "w");
  int ok;
  if (!f) return 0;
  ok = fputs(text, f) >= 0;
  return fclose(f) == 0 && ok;
}

/* What the readers warn about is there for the program, also at verbosity 0 (T-1346). */
static void test_read_warnings(void) {
  const char* mps = POPSO_BINARY_DIR "/c_api_test_warn.mps";
  const char* lp = POPSO_BINARY_DIR "/c_api_test_warn.lp";
  const char* w;
  double lb, ub;
  popso_model* m = popso_create();
  CHECK(popso_num_read_warnings(NULL) == -1);
  CHECK(popso_get_read_warning(NULL, 0) == NULL);
  CHECK(popso_num_read_warnings(m) == 0);
  CHECK(popso_get_read_warning(m, 0) == NULL);

  CHECK(write_text(mps, "NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\n y obj 1\nBOUNDS\n FX BND x 0\n UP BND x 4\n"
                        " UP BND y -1\nENDATA\n"));
  CHECK_OK(popso_read_mps(m, mps));
  CHECK(popso_num_read_warnings(m) == 2);
  w = popso_get_read_warning(m, 0);
  CHECK(w != NULL && strstr(w, "c_api_test_warn.mps:9: warning: column 'x' has an earlier line for its upper bound"));
  w = popso_get_read_warning(m, 1);
  CHECK(w != NULL && strstr(w, "negative upper bound on column 'y'"));
  CHECK(popso_get_read_warning(m, 2) == NULL);
  CHECK(popso_get_read_warning(m, -1) == NULL);
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, NULL)); /* the later line holds */
  CHECK(lb == 0.0 && ub == 4.0);

  /* A read that fails and a change of the model leave them. */
  CHECK(popso_read_mps(m, "/nonexistent/dir/model.mps") == POPSO_ERROR_IO);
  CHECK(write_text(mps, "NAME t\nROWS\n N obj\nCOLUMNS\n x nope 1\nENDATA\n"));
  CHECK(popso_read_mps(m, mps) == POPSO_ERROR_PARSE);
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 1.0));
  CHECK(popso_num_read_warnings(m) == 2);

  /* The next read replaces them: an LP file with one, an MPS file with none. */
  CHECK(write_text(lp, "min\n x\nst\n x >= -10\nbounds\n x <= -1\nend\n"));
  CHECK_OK(popso_read_lp(m, lp));
  CHECK(popso_num_read_warnings(m) == 1);
  w = popso_get_read_warning(m, 0);
  CHECK(w != NULL && strstr(w, "negative upper bound on variable 'x'"));
  CHECK(write_text(mps, "NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n MI BND x\n UP BND x 4\nENDATA\n"));
  CHECK_OK(popso_read_mps(m, mps));
  CHECK(popso_num_read_warnings(m) == 0);
  popso_free(m);
  remove(mps);
  remove(lp);
}

static void set_switch(const char* name, const char* value) { /* NULL: unset */
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

/* min x + y  s.t.  x y = 4,  1 <= x, y <= 4: 4 at (2, 2). The start (1, 1) misses the product; its objective 2 is no
 * bound on the answer (MILP_START_CHECK, T-1357; on by default since T-1389), and a start that holds stays one. */
static void test_start_that_misses(void) {
  popso_model* m = popso_create();
  const int vars[2] = {0, 1};
  const double ones[2] = {1.0, 1.0};
  const double twos[2] = {2.0, 2.0};
  const double* starts[2];
  double obj;
  int k, row = -1;
  starts[0] = ones;
  starts[1] = twos;
  CHECK_OK(popso_add_var(m, 1.0, 4.0, 1.0, POPSO_CONTINUOUS, "x", NULL));
  CHECK_OK(popso_add_var(m, 1.0, 4.0, 1.0, POPSO_CONTINUOUS, "y", NULL));
  CHECK_OK(popso_add_row(m, 0, NULL, NULL, 4.0, 4.0, "c", &row));
  CHECK_OK(popso_add_qrow_terms(m, row, 1, &vars[0], &vars[1], &ones[0]));
  CHECK_OK(popso_set_param(m, "threads", 1));
  set_switch("MILP_START_CHECK", NULL);
  for (k = 0; k < 2; ++k) {
    CHECK_OK(popso_set_start(m, 2, vars, starts[k]));
    CHECK_OK(popso_solve(m));
    CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK(fabs(obj - 4.0) <= 4e-4);
  }
  popso_free(m);
}

/* Semi-continuous variables, SOS constraints and indicator constraints.
 * min x + 10 y + 3 b + 0.1 u + 0.2 v  s.t.  x + y >= 1, u + v >= 1 (u, v SOS1, the larger index preferred
 * by cost), x semi-continuous in {0} u [2, 5]; indicator b = 0 -> x <= 0 (x needs b = 1).
 * Optimum: x = 2, b = 1, u = 1: 2 + 3 + 0.1 = 5.1 (y = 1 instead costs 10). */
static void test_logical(void) {
  popso_model* m = popso_create();
  int x, y, b, u, v, k, idx = -1, vt;
  double obj, sol[5], lb, ub;
  CHECK_OK(popso_add_var(m, 2.0, 5.0, 1.0, POPSO_SEMICONTINUOUS, "x", &x));
  CHECK_OK(popso_add_var(m, 0.0, POPSO_INFINITY, 10.0, POPSO_CONTINUOUS, "y", &y));
  CHECK_OK(popso_add_var(m, 0.0, 1.0, 3.0, POPSO_BINARY, "b", &b));
  CHECK_OK(popso_add_var(m, 0.0, 4.0, 0.1, POPSO_CONTINUOUS, "u", &u));
  CHECK_OK(popso_add_var(m, 0.0, 4.0, 0.2, POPSO_CONTINUOUS, "v", &v));
  CHECK_OK(popso_get_var(m, x, &lb, &ub, NULL, &vt));
  CHECK(vt == POPSO_SEMICONTINUOUS && lb == 2.0 && ub == 5.0);
  {
    const int c1[2] = {x, y}, c2[2] = {u, v};
    const double one[2] = {1.0, 1.0};
    CHECK_OK(popso_add_row(m, 2, c1, one, 1.0, POPSO_INFINITY, "dem", NULL));
    CHECK_OK(popso_add_row(m, 2, c2, one, 1.0, POPSO_INFINITY, "uv", NULL));
    CHECK_OK(popso_add_sos(m, POPSO_SOS1, 2, c2, NULL, "s", &idx));
    CHECK(idx == 0 && popso_num_sos(m) == 1);
  }
  {
    const double w[2] = {1.0, 1.0};
    const int c2[2] = {u, v};
    CHECK(popso_add_sos(m, 3, 2, c2, NULL, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_add_sos(m, POPSO_SOS2, 2, c2, w, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT); /* equal weights */
  }
  {
    const double one = 1.0;
    CHECK_OK(popso_add_indicator(m, b, 0, 1, &x, &one, -POPSO_INFINITY, 0.0, "off", &idx));
    CHECK(idx == 0 && popso_num_indicators(m) == 1);
    CHECK(popso_add_indicator(m, y, 1, 1, &x, &one, -POPSO_INFINITY, 0.0, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_add_indicator(m, b, 2, 1, &x, &one, -POPSO_INFINITY, 0.0, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  }
  CHECK_OK(popso_set_param(m, "threads", 1));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 5.1);
  CHECK_OK(popso_get_solution(m, sol, 5));
  CHECK_NEAR(sol[x], 2.0);
  CHECK_NEAR(sol[b], 1.0);
  CHECK_NEAR(sol[u], 1.0);
  CHECK(fabs(sol[v]) <= 1e-9);
  {
    /* Round trip through MPS. */
    const char* mps = POPSO_BINARY_DIR "/c_api_test_logical.mps";
    popso_model* r = popso_create();
    CHECK_OK(popso_write_mps(m, mps));
    CHECK_OK(popso_read_mps(r, mps));
    CHECK(popso_num_vars(r) == 5 && popso_num_rows(r) == 2 && popso_num_sos(r) == 1 && popso_num_indicators(r) == 1);
    CHECK_OK(popso_solve(r));
    CHECK_OK(popso_get_objective(r, &obj));
    CHECK_NEAR(obj, 5.1);
    popso_free(r);
    remove(mps);
  }
  /* Semi-integer type through popso_set_var_type. */
  CHECK_OK(popso_add_var(m, 3.0, 6.0, -1.0, POPSO_CONTINUOUS, "k", &k));
  CHECK_OK(popso_set_var_type(m, k, POPSO_SEMIINTEGER));
  {
    const double half = 0.5;
    CHECK_OK(popso_add_row(m, 1, &k, &half, -POPSO_INFINITY, 2.2, "kcap", NULL)); /* k <= 4.4 -> k = 4 */
  }
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 1.1);
  popso_free(m);
  /* LP-format reader. */
  m = popso_create();
  CHECK(popso_read_lp(m, POPSO_BINARY_DIR "/c_api_test_missing.lp") == POPSO_ERROR_IO);
  popso_free(m);
}

/* Quadratic objective: set / add / get, solve, nonconvex status, MPS round trip. */
static void test_quadratic(void) {
  popso_model* m = popso_create();
  int x, y, n;
  double obj;
  CHECK_OK(popso_add_var(m, -10.0, 10.0, -2.0, POPSO_CONTINUOUS, "x", &x));
  CHECK_OK(popso_add_var(m, -10.0, 10.0, -4.0, POPSO_CONTINUOUS, "y", &y));
  {
    /* Invalid entries are rejected before anything is solved. */
    const int bad0 = 7, ok0 = 0;
    const double v0 = 1.0;
    CHECK(popso_add_q_entries(m, 1, &bad0, &ok0, &v0) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_set_q(m, 1, &ok0, &bad0, &v0) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK(popso_num_q_nonzeros(m) == 0);
  }
  {
    /* x^2 + y^2 + x y: Q_xx = 2, Q_yy = 2, Q_xy = 1 (upper triangle given: stored lower). */
    const int rows[3] = {0, 1, 0}, cols[3] = {0, 1, 1};
    const double vals[3] = {2.0, 1.0, 1.0};
    CHECK_OK(popso_set_q(m, 3, rows, cols, vals));
    CHECK_OK(popso_add_q_entries(m, 1, &y, &y, &vals[1])); /* Q_yy = 1 + 1 */
  }
  CHECK(popso_num_q_nonzeros(m) == 3);
  {
    int r[3], c[3];
    double v[3];
    CHECK(popso_get_q(m, 2, r, c, v) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK_OK(popso_get_q(m, 3, r, c, v));
    CHECK(r[0] == 0 && c[0] == 0 && v[0] == 2.0);
    CHECK(r[1] == 1 && c[1] == 0 && v[1] == 1.0);
    CHECK(r[2] == 1 && c[2] == 1 && v[2] == 2.0);
  }
  /* min x^2 + y^2 + x y - 2 x - 4 y: x = 0, y = 2, objective -4. */
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, -4.0);
  {
    /* Duals: none for rows yet, reduced costs 0 at the interior optimum; then x + y <= 1:
     * x = -0.5, y = 1.5, row dual -1.5 (upper bound active, minimization), objective -3.25. */
    double d[2], yr[1];
    int row;
    const int rc[2] = {0, 1};
    const double rv[2] = {1.0, 1.0};
    CHECK(popso_has_duals(m) == 1);
    CHECK_OK(popso_get_reduced_costs(m, d, 2));
    CHECK(fabs(d[0]) < 1e-6 && fabs(d[1]) < 1e-6);
    CHECK(popso_get_reduced_costs(m, d, 1) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK_OK(popso_add_row(m, 2, rc, rv, -POPSO_INFINITY, 1.0, "cap", &row));
    CHECK(popso_has_duals(m) == 0);
    CHECK(popso_get_duals(m, yr, 1) == POPSO_ERROR_NOT_SOLVED);
    CHECK_OK(popso_solve(m));
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK_NEAR(obj, -3.25);
    CHECK_OK(popso_get_duals(m, yr, 1));
    CHECK_NEAR(yr[0], -1.5);
    CHECK_OK(popso_get_reduced_costs(m, d, 2));
    CHECK(fabs(d[0]) < 1e-6 && fabs(d[1]) < 1e-6);
    CHECK_OK(popso_set_row_bounds(m, row, -POPSO_INFINITY, POPSO_INFINITY));
    CHECK_OK(popso_solve(m));
  }
  {
    const char* mps = POPSO_BINARY_DIR "/c_api_test_q.mps";
    popso_model* r = popso_create();
    CHECK_OK(popso_write_mps(m, mps));
    CHECK_OK(popso_read_mps(r, mps));
    CHECK(popso_num_q_nonzeros(r) == 3);
    CHECK_OK(popso_solve(r));
    CHECK_OK(popso_get_objective(r, &obj));
    CHECK_NEAR(obj, -4.0);
    popso_free(r);
    remove(mps);
  }
  {
    /* An integer x: x in {0, 1}: x = 0, y = 2 still optimal; then a nonconvex objective. */
    CHECK_OK(popso_set_var_type(m, x, POPSO_INTEGER));
    CHECK_OK(popso_solve(m));
    CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
    CHECK(popso_has_duals(m) == 0); /* MIQP: no duals */
    {
      double yr[1];
      CHECK(popso_get_duals(m, yr, 1) == POPSO_ERROR_NO_SOLUTION);
    }
    const int r = 1, c = 1;
    const double v = -5.0;
    CHECK_OK(popso_add_q_entries(m, 1, &r, &c, &v));
    /* Not convex any more: solved by spatial branch-and-bound since v0.10 (no NONCONVEX status). */
    CHECK_OK(popso_solve(m));
    CHECK(popso_get_status(m) != POPSO_STATUS_NONCONVEX);
    CHECK(strcmp(popso_status_string(POPSO_STATUS_NONCONVEX), "NONCONVEX") == 0);
    const int bad = 7;
    CHECK(popso_add_q_entries(m, 1, &bad, &c, &v) == POPSO_ERROR_INVALID_ARGUMENT);
  }
  CHECK_OK(popso_set_q(m, 0, NULL, NULL, NULL));
  CHECK(popso_num_q_nonzeros(m) == 0);
  n = popso_num_q_nonzeros(NULL);
  CHECK(n == -1);
  popso_free(m);
}

static void test_quadratic_rows(void) {
  /* max x + y s.t. x^2 + y^2 <= 2 (optimum 2 at (1, 1)); then y integer and x^2 + 3 y^2 <= 7 (x = 2, y = 1). */
  popso_model* m = popso_create();
  int x, y, row, n;
  double obj, x_sol[2];
  CHECK_OK(popso_add_var(m, -10.0, 10.0, 1.0, POPSO_CONTINUOUS, "x", &x));
  CHECK_OK(popso_add_var(m, -10.0, 10.0, 1.0, POPSO_CONTINUOUS, "y", &y));
  CHECK_OK(popso_set_objective_sense(m, POPSO_MAXIMIZE));
  CHECK_OK(popso_add_row(m, 0, NULL, NULL, -POPSO_INFINITY, 2.0, "disk", &row));
  {
    const int v1[3] = {0, 1, 1}, v2[3] = {0, 1, 7};
    const double c[3] = {0.5, 1.0, 1.0};
    CHECK(popso_add_qrow_terms(m, row, 3, v1, v2, c) == POPSO_ERROR_INVALID_ARGUMENT); /* variable 7 */
    CHECK(popso_add_qrow_terms(m, 5, 1, v1, v2, c) == POPSO_ERROR_INVALID_ARGUMENT);   /* row 5 */
    CHECK(popso_num_qrow_terms(m, row) == 0);
    CHECK_OK(popso_add_qrow_terms(m, row, 2, v1, v2, c));
    CHECK_OK(popso_add_qrow_terms(m, row, 1, v1, v2, c)); /* x^2 twice: 0.5 + 0.5 */
  }
  CHECK(popso_num_qrow_terms(m, row) == 2);
  CHECK(popso_num_qrow_terms(m, 3) == -1);
  {
    int a[2], b[2];
    double c[2];
    CHECK(popso_get_qrow_terms(m, row, 1, a, b, c) == POPSO_ERROR_INVALID_ARGUMENT);
    CHECK_OK(popso_get_qrow_terms(m, row, 2, a, b, c));
    CHECK(a[0] == 0 && b[0] == 0 && c[0] == 1.0);
    CHECK(a[1] == 1 && b[1] == 1 && c[1] == 1.0);
  }
  CHECK_OK(popso_set_param(m, "threads", 1));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 2.0);
  CHECK(popso_has_duals(m) == 1);
  {
    double y[1];
    CHECK_OK(popso_get_duals(m, y, 1));
    CHECK(fabs(y[0] - 0.5) <= 1e-5); /* maximizing, upper side active: (1, 1) = 0.5 grad(x^2 + y^2) */
  }
  {
    const int v1 = 1, v2 = 1;
    const double c = 2.0;
    CHECK_OK(popso_add_qrow_terms(m, row, 1, &v1, &v2, &c)); /* x^2 + 3 y^2 */
  }
  CHECK_OK(popso_set_row_bounds(m, row, -POPSO_INFINITY, 7.0));
  CHECK_OK(popso_set_var_type(m, y, POPSO_INTEGER));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, 3.0);
  CHECK_OK(popso_get_solution(m, x_sol, 2));
  CHECK_NEAR(x_sol[0], 2.0);
  CHECK_NEAR(x_sol[1], 1.0);
  /* A lower side on a convex row is not convex: spatial branch-and-bound since v0.10 (no NONCONVEX status). */
  CHECK_OK(popso_set_row_bounds(m, row, 1.0, POPSO_INFINITY));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) != POPSO_STATUS_NONCONVEX);
  n = popso_num_qrow_terms(NULL, 0);
  CHECK(n == -1);
  popso_free(m);
}

static void test_cone_duals(void) {
  /* min t + 3 z s.t. x + 2 y + z >= 5, |(x, y)| <= t, z >= 1: t is the distance of the line x + 2 y = 4 from the
   * origin, 4 / sqrt(5), at (0.8, 1.6), and one more on the right side costs 1 / sqrt(5). In t the cone row
   * x^2 + y^2 - t^2 <= 0 has the gradient -2 t: 1 + 2 t y_cone = 0. Then z's reduced cost is 3 - 1 / sqrt(5). */
  popso_model* m = popso_create();
  const double s = sqrt(5.0);
  const int lin[3] = {0, 1, 3}, cone[3] = {0, 1, 2};
  const double a[3] = {1.0, 2.0, 1.0}, q[3] = {1.0, 1.0, -1.0};
  double obj, y[2], d[4];
  int row;
  CHECK_OK(popso_add_var(m, -POPSO_INFINITY, POPSO_INFINITY, 0.0, POPSO_CONTINUOUS, "x", NULL));
  CHECK_OK(popso_add_var(m, -POPSO_INFINITY, POPSO_INFINITY, 0.0, POPSO_CONTINUOUS, "y", NULL));
  CHECK_OK(popso_add_var(m, 0.0, POPSO_INFINITY, 1.0, POPSO_CONTINUOUS, "t", NULL));
  CHECK_OK(popso_add_var(m, 1.0, POPSO_INFINITY, 3.0, POPSO_CONTINUOUS, "z", NULL));
  CHECK_OK(popso_add_row(m, 3, lin, a, 5.0, POPSO_INFINITY, "line", NULL));
  CHECK_OK(popso_add_row(m, 0, NULL, NULL, -POPSO_INFINITY, 0.0, "cone", &row));
  CHECK_OK(popso_add_qrow_terms(m, row, 3, cone, cone, q));
  CHECK_OK(popso_set_param(m, "threads", 1));
  for (int duals = 0; duals <= 2; ++duals) { /* the parameter is for LPs and MILPs */
    CHECK_OK(popso_set_param(m, "duals", duals));
    CHECK_OK(popso_solve(m));
    CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
    CHECK_OK(popso_get_objective(m, &obj));
    CHECK(fabs(obj - (4.0 / s + 3.0)) <= 1e-5);
    CHECK(popso_has_duals(m) == 1);
    CHECK(popso_has_basis(m) == 0);
    CHECK_OK(popso_get_duals(m, y, 2));
    CHECK(fabs(y[0] - 1.0 / s) <= 1e-5);  /* >= 0 at an active lower side */
    CHECK(fabs(y[1] + s / 8.0) <= 1e-5);  /* <= 0 at an active upper side */
    CHECK_OK(popso_get_reduced_costs(m, d, 4));
    CHECK(fabs(d[0]) <= 1e-5 && fabs(d[1]) <= 1e-5 && fabs(d[2]) <= 1e-5);
    CHECK(fabs(d[3] - (3.0 - 1.0 / s)) <= 1e-5);
  }
  /* With an integer variable there are none, whatever the parameter says. */
  CHECK_OK(popso_set_var_type(m, 0, POPSO_INTEGER));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK(popso_has_duals(m) == 0);
  CHECK(popso_get_duals(m, y, 2) == POPSO_ERROR_NO_SOLUTION);
  popso_free(m);
}

static void test_objectives(void) {
  /* max x + 2y + 3 (priority 2, may lose 0.5), then 2 (z - x) - (y - z) (priority 1, blended);
   * x + y + z <= 7, x - y >= -2, x integer in [0, 10], y in [0, 5], z binary. */
  popso_model* m = popso_create();
  int x, y, z, idx = -1;
  double v, sol[3];
  const int c1[3] = {0, 1, 2}, c2[2] = {0, 1};
  const double a1[3] = {1.0, 1.0, 1.0}, a2[2] = {1.0, -1.0};
  const int o2[2] = {0, 2}, o3[2] = {1, 2};
  const double w2[2] = {-1.0, 1.0}, w3[2] = {1.0, -1.0};
  const int bad[1] = {9};
  CHECK_OK(popso_add_var(m, 0.0, 10.0, 1.0, POPSO_INTEGER, "x", &x));
  CHECK_OK(popso_add_var(m, 0.0, 5.0, 2.0, POPSO_CONTINUOUS, "y", &y));
  CHECK_OK(popso_add_var(m, 0.0, 1.0, 0.0, POPSO_BINARY, "z", &z));
  CHECK_OK(popso_add_row(m, 3, c1, a1, -POPSO_INFINITY, 7.0, "c1", NULL));
  CHECK_OK(popso_add_row(m, 2, c2, a2, -2.0, POPSO_INFINITY, "c2", NULL));
  CHECK_OK(popso_set_objective_sense(m, POPSO_MAXIMIZE));
  CHECK_OK(popso_set_objective_constant(m, 3.0));
  CHECK(popso_num_objectives(m) == 1);
  CHECK(popso_num_objectives(NULL) == -1);
  CHECK_OK(popso_set_objective_attributes(m, 2, 1.0, 0.5, 0.01));
  CHECK_OK(popso_add_objective(m, 2, o2, w2, 0.0, 1, 2.0, 1e-6, 0.0, "second", &idx));
  CHECK(idx == 1);
  CHECK_OK(popso_add_objective(m, 2, o3, w3, 0.0, 1, -1.0, 1e-6, 0.0, "third", &idx));
  CHECK(idx == 2);
  CHECK(popso_num_objectives(m) == 3);
  CHECK(popso_add_objective(m, 1, bad, w2, 0.0, 0, 1.0, 0.0, 0.0, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_add_objective(m, 2, o2, w2, 0.0, 0, 1.0, -1.0, 0.0, NULL, NULL) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_set_objective_attributes(m, 0, 1.0, 0.0, -2.0) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK(popso_get_objective_value(m, 0, &v) == POPSO_ERROR_NOT_SOLVED);
  CHECK_OK(popso_set_param(m, "verbosity", 0.0));
  CHECK_OK(popso_set_param(m, "threads", 1.0));
  CHECK_OK(popso_set_param(m, "mip_gap", 0.0));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective_value(m, 0, &v));
  CHECK_NEAR(v, 13.5);
  CHECK_OK(popso_get_objective(m, &v));
  CHECK_NEAR(v, 13.5);
  CHECK_OK(popso_get_objective_value(m, 1, &v));
  CHECK_NEAR(v, -3.0);
  CHECK_OK(popso_get_objective_value(m, 2, &v));
  CHECK_NEAR(v, 3.75);
  CHECK(popso_get_objective_value(m, 3, &v) == POPSO_ERROR_INVALID_ARGUMENT);
  CHECK_OK(popso_get_bound(m, &v));
  CHECK_NEAR(v, 14.0);
  CHECK_OK(popso_get_solution(m, sol, 3));
  CHECK_NEAR(sol[0], 3.0);
  CHECK_NEAR(sol[1], 3.75);
  /* Without the further objectives: the first one alone, 14. */
  CHECK_OK(popso_clear_objectives(m));
  CHECK(popso_num_objectives(m) == 1);
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &v));
  CHECK_NEAR(v, 14.0);
  popso_free(m);
}

/* min x^2 - 7 x - z, x + z <= 9, z binary, x of type vtype with the bounds 0..5 set after it was added. */
static popso_model* build_square(int vtype) {
  popso_model* m = popso_create();
  const int cols[2] = {0, 1}, zero = 0;
  const double ones[2] = {1.0, 1.0}, two = 2.0;
  CHECK_OK(popso_add_var(m, 0.0, 1.0, -7.0, vtype, "x", NULL));
  CHECK_OK(popso_add_var(m, 0.0, 1.0, -1.0, POPSO_BINARY, "z", NULL));
  CHECK_OK(popso_add_row(m, 2, cols, ones, -POPSO_INFINITY, 9.0, "r", NULL));
  CHECK_OK(popso_set_q(m, 1, &zero, &zero, &two));
  CHECK_OK(popso_set_param(m, "threads", 1));
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 5.0));
  return m;
}

/* MILP_BINARY_BOUNDS (on by default since T-1389): bounds set on a binary variable are cut to [0, 1]. */
static void test_binary_bounds(void) {
  popso_model* m;
  double lb, ub, obj, x[2];
  int vt;

  /* Off: the bounds stay as given, and x^2 is taken as x: x = 5 (-11), the optimum of neither reading. */
  set_switch("MILP_BINARY_BOUNDS", "0");
  m = build_square(POPSO_BINARY);
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, &vt));
  CHECK(lb == 0.0 && ub == 5.0 && vt == POPSO_BINARY);
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, -11.0);
  popso_free(m);

  /* On, as with nothing set: x in 0..1, x = 1. */
  set_switch("MILP_BINARY_BOUNDS", NULL);
  m = build_square(POPSO_BINARY);
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, &vt));
  CHECK(lb == 0.0 && ub == 1.0 && vt == POPSO_BINARY);
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_OPTIMAL);
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, -7.0);
  CHECK_OK(popso_get_solution(m, x, 2));
  CHECK_NEAR(x[0], 1.0);
  /* Infinite bounds, and bounds inside [0, 1], which stay. */
  CHECK_OK(popso_set_var_bounds(m, 0, -POPSO_INFINITY, POPSO_INFINITY));
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, NULL));
  CHECK(lb == 0.0 && ub == 1.0);
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 0.0));
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, NULL));
  CHECK(lb == 0.0 && ub == 0.0);
  /* No value left: POPSO_OK, and the model is infeasible; other bounds make it feasible again. */
  CHECK_OK(popso_set_var_bounds(m, 0, 2.0, 5.0));
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, NULL));
  CHECK(lb == 2.0 && ub == 1.0);
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_INFEASIBLE);
  CHECK_OK(popso_set_var_bounds(m, 0, -5.0, -1.0));
  CHECK_OK(popso_solve(m));
  CHECK(popso_get_status(m) == POPSO_STATUS_INFEASIBLE);
  CHECK_OK(popso_set_var_bounds(m, 0, 0.0, 5.0));
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, -7.0);
  popso_free(m);

  /* A general integer keeps 0..5: x = 3 or 4. */
  m = build_square(POPSO_INTEGER);
  CHECK_OK(popso_get_var(m, 0, &lb, &ub, NULL, NULL));
  CHECK(lb == 0.0 && ub == 5.0);
  CHECK_OK(popso_solve(m));
  CHECK_OK(popso_get_objective(m, &obj));
  CHECK_NEAR(obj, -13.0);
  popso_free(m);
}

#define RUN(t)                     \
  do {                             \
    fprintf(stderr, "c_api: %s\n", #t); \
    t();                           \
  } while (0)

int main(void) {
  /* Unbuffered, so a crash still shows which test was running. */
  setvbuf(stdout, NULL, _IONBF, 0);
  setvbuf(stderr, NULL, _IONBF, 0);
  trace = getenv("C_API_TRACE") != NULL;
  RUN(test_basics);
  RUN(test_quadratic);
  RUN(test_quadratic_rows);
  RUN(test_cone_duals);
  RUN(test_logical);
  RUN(test_build_and_solve);
  RUN(test_errors_and_params);
  RUN(test_infeasible_and_lp);
  RUN(test_files_and_start);
  RUN(test_read_warnings);
  RUN(test_start_that_misses);
  RUN(test_control_and_fixed_duals);
  RUN(test_offer_solution);
  RUN(test_objectives);
  RUN(test_binary_bounds);
  if (failures) {
    fprintf(stderr, "c_api: %d of %d checks failed\n", failures, checks);
    return 1;
  }
  printf("c_api: all %d checks passed\n", checks);
  return 0;
}
