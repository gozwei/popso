# LP engine stress tests

- `lu_random.cpp` — random sparse/singular bases: factorize, eta updates, ftran/btran residuals (dense and
  HVector solves), plus large LP-like bases (m up to 1500). `./lu_random [updates]`; `FRESH=1` refactors after
  the updates (separates factorization error from eta-update error); `THR=<u>` sets the pivot threshold.
- `lp_random.cpp` — random LPs (all bound types, ranged rows): KKT check of optimal answers, and
  dumps every LP + our status to `lps.txt`. `./lp_random <trials> [size]`: size 10 gives LPs up to
  400 x 600 that exercise the Markowitz kernel and dense LU block (HiGHS may report 'unknown' on some).
- `dive_bench.cpp` — LP engine benchmark and warm-start checker on a MIP model: simulates the node LP sequence of
  a depth-first search (bound changes, warm solves, backtracking via `restore_state`/`set_basis`, iteration-limited
  probes) and reports us/solve and us/iteration. `./dive_bench model.mps [solves] [check_every]`; `check_every=k`
  compares every k-th warm solve with a cold solve (status + objective).
- `MILP_LU_STATS=1` (any program) — per-factorization stats on stderr and a total at exit.
- `MILP_LU_HYPER=1` / `=2` (any program) — LU solves always use the dense loops / always the hyper-sparse
  path (default: hyper-sparse when the right-hand side and the predicted result are below 10% density).
- `xcheck.py lps.txt` — re-solves every dumped LP with HiGHS and reports status/objective mismatches.

```
c++ -std=c++20 -O2 -Isrc tools/lpcheck/lp_random.cpp src/milp/lp/*.cpp src/milp/core/*.cpp -o lp_random
./lp_random 3000 && .venv/bin/python tools/lpcheck/xcheck.py lps.txt
c++ -std=c++20 -O2 -Isrc tools/lpcheck/dive_bench.cpp src/milp/lp/*.cpp src/milp/core/*.cpp src/milp/io/mps_reader.cpp -o dive_bench
```

# Search debugging switches (environment variables)

- `MILP_DEBUG_SOL=<file>` — file with a known optimal point (one value per line, column order).
  Logs every node whose bounds contain that point when it gets closed, and gap-closure events.
  HiGHS can produce such a file: `h.getSolution().col_value`. Also reports every learned conflict
  constraint that the point violates although it is better than the cutoff the conflict relies on.
- `MILP_CHECK_LP=1` — re-solves every node LP from scratch and reports warm/fresh mismatches.
- `MILP_NO_SB=1`, `MILP_NO_DIVE=1` — disable strong branching / diving heuristics.
- `MILP_NO_CONFLICT=1` — disable conflict analysis (dual proofs of infeasible / cut-off nodes).
- `MILP_DEBUG_CLOCK_SCALE=<f>` (default 1: off) — the solver's clock runs f times as fast as the real one
  (`src/milp/core/timer.hpp`: every `Timer`, deadline and clock reading goes through it), so `f=4` behaves like
  a machine four times slower without being one (time limits included: they are reached f times sooner).
  A `--deterministic` run must give the same counts at any f: a count that moves is a decision the clock makes.
  The sweep: `benchmarks/ab.py --det` with the same binary on both arms and `--b-env MILP_DEBUG_CLOCK_SCALE=4`,
  with a time limit no arm reaches (or `--work-limit`); every changed pair is such a leak (T-0055).
  "No arm reaches" means the scaled arm too: give `-t` well over f times the slowest normal run. Rules that take a
  share of the time left act f times sooner as well (the root cut loop stops at 20% of it, `cut_loop.cpp`): a pair
  that moves only with a time limit and not without one is such a rule (k1mushroom at `-t 2400`, f=4), a pair
  whose scaled arm stops at the limit is no evidence at all (neos-1456979).
- `MILP_DEBUG_LP_TRACE=<file>[:level]` (default off; level 2 when not given) — a state-hash trace of the
  simplex (`src/milp/lp/lp_trace.hpp`): one line per event with 64-bit hashes of the bits it computed, so two
  builds that compute the same LP iterates write the same file. Level 1: each solve (input, result), iteration
  (entering, leaving, steps, pivot, bound flips), refactorization (`refac why=cap|work|unst|forced`),
  factorization (pivot order, L, U, dense block) and LU update (`upd ft` or `upd pf why=...`; `why=dense` is
  Forrest-Tomlin's fall-back), and the full state (x, d, DSE weights, basis, statuses) every 100th iteration;
  level 2 adds every pivot row (`prow p=lanes|col|row`, its entries order-free and its list order), ftran and
  btran (`ft*`/`bt`, path `h`/`d` hyper-sparse or dense, `.f1`/`.f2` a failed hyper-sparse search, U solve `.uc`
  column loop, `.un` counting sinks, `.us` sink-row sweep, `.up` column copy; the result's nonzeros) and the
  state every 20th iteration; level 3 the state every iteration. Lines of other threads than the first are
  tagged `T<k> `. Off it costs one predictable branch per call site, none in an inner loop.
  `tools/lp_identity.py OLD NEW` (binaries or revisions) runs a family of generated LPs and node-LP
  workloads with it on both builds and reports the first differing event of each (T-0067).
