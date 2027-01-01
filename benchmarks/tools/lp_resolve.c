/* An LP solved again after small changes, through popso's C interface. lp_resolve.py writes the two files, builds this
 * program, runs it and reads its output; by hand:
 *
 *   cc -std=c99 -O2 -Iinclude benchmarks/tools/lp_resolve.c build/libpopso.dylib -Wl,-rpath,$PWD/build -o lp_resolve
 *   ./lp_resolve week-6.mps week-6.changes <seconds a solve may take> <MB>
 *
 * The file of changes has a line each, in the order in which they are made:
 *   C <column> <lower> <upper>     new bounds of a column
 *   R <row> <lower> <upper>        new sides of a row
 *   S <label>                      solve now
 * Columns and rows are numbered from 0 in the order of the MPS file; inf and -inf stand for no bound.
 *
 * Output: "version <popso's>", "size <rows> <columns> <nonzeros>", then a line a solve, the unchanged LP's first
 * (label "first"): solve <label> <seconds for the changes> <seconds for the solve> <processor seconds for the solve>
 * <status> <objective>. The solve's time ends when the program has the objective.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L /* clock_gettime */
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "popso.h"

typedef struct {
  char kind; /* C, R or S */
  int index;
  double lb, ub;
  char label[32];
} step;

static void die(const char* what, const char* why) {
  fprintf(stderr, "lp_resolve: %s: %s\n", what, why);
  exit(2);
}

static void check(const popso_model* m, int code, const char* what) {
  if (code != POPSO_OK) die(what, popso_last_error(m));
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static step* read_changes(const char* filename, size_t* count) {
  FILE* f = fopen(filename, "r");
  size_t n = 0, room = 1024;
  step* steps = malloc(room * sizeof *steps);
  step s = {0};
  if (!f) die(filename, "cannot be opened");
  if (!steps) die(filename, "out of memory");
  while (fscanf(f, " %c", &s.kind) == 1) {
    const int ok = s.kind == 'S' ? fscanf(f, "%31s", s.label) == 1
                                 : (s.kind == 'C' || s.kind == 'R') &&
                                       fscanf(f, "%d %lf %lf", &s.index, &s.lb, &s.ub) == 3;
    if (!ok) die(filename, "a line is not C, R or S with its values");
    if (n == room) {
      room *= 2;
      steps = realloc(steps, room * sizeof *steps);
      if (!steps) die(filename, "out of memory");
    }
    steps[n++] = s;
  }
  fclose(f);
  *count = n;
  return steps;
}

static void solve(popso_model* m, const char* label, double change_seconds) {
  double objective = NAN, seconds;
  const clock_t cpu = clock();
  const double start = now();
  check(m, popso_solve(m), "popso_solve");
  if (popso_has_solution(m)) check(m, popso_get_objective(m, &objective), "popso_get_objective");
  seconds = now() - start;
  printf("solve %s %.9f %.9f %.6f %s %.17g\n", label, change_seconds, seconds,
         (double)(clock() - cpu) / CLOCKS_PER_SEC, popso_status_string(popso_get_status(m)), objective);
  fflush(stdout);
}

int main(int argc, char** argv) {
  size_t count = 0, k;
  step* steps;
  popso_model* m;
  double start;
  if (argc != 5) die("usage", "lp_resolve <model.mps> <changes> <seconds a solve may take> <MB>");
  steps = read_changes(argv[2], &count);
  m = popso_create();
  if (!m) die("popso_create", "out of memory");
  check(m, popso_read_mps(m, argv[1]), argv[1]);
  check(m, popso_set_param(m, "threads", 1), "threads");
  check(m, popso_set_param(m, "time_limit", atof(argv[3])), "time_limit");
  check(m, popso_set_param(m, "mem_limit", atof(argv[4])), "mem_limit");
  printf("version %s\n", popso_version());
  printf("size %d %d %lld\n", popso_num_rows(m), popso_num_vars(m), popso_num_nonzeros(m));
  solve(m, "first", 0.0);
  start = now();
  for (k = 0; k < count; ++k) {
    const step* s = &steps[k];
    if (s->kind == 'C') {
      check(m, popso_set_var_bounds(m, s->index, s->lb, s->ub), "popso_set_var_bounds");
    } else if (s->kind == 'R') {
      check(m, popso_set_row_bounds(m, s->index, s->lb, s->ub), "popso_set_row_bounds");
    } else {
      solve(m, s->label, now() - start);
      start = now();
    }
  }
  popso_free(m);
  free(steps);
  return 0;
}
