<p align="center"><img src="docs/popso-banner.png" alt="popso" width="640"></p>

# popso

[![ci](https://github.com/gozwei/popso/actions/workflows/ci.yml/badge.svg)](https://github.com/gozwei/popso/actions/workflows/ci.yml)

**popso** (Polkowski's Optimization Solver) is an open-source solver for **mixed-integer linear programs (MILP)** and **linear programs
(LP)**, since v0.4 for **convex quadratic programs (QP)** and **mixed-integer convex quadratic programs (MIQP)**, and, since v0.8, for
**convex quadratically constrained and second-order cone programs** (QCQP / MIQCQP, SOCP / MISOCP) and quadratic models over
binaries, convex or not. It is written from scratch in C++20 using only the standard library.

This is a fun side project by [Marcin Polkowski](https://marcinpolkowski.com). The goal is
a fully open-source solver that holds its own against the best solvers on real
problems. It is built with heavy use of AI coding agents. More problem classes are planned.

![MIPLIB: instances solved vs. time](docs/miplib_core.svg)

On a 63-instance [MIPLIB 2017](https://miplib.zib.de) subset popso v0.24.0 solves more
instances, and is faster overall, than the open-source solvers HiGHS and SCIP (2 minutes per
instance; popso has been tuned on this set):

| solver | solved | shifted geomean (s) |
|---|---|---|
| popso v0.24.0 | 63/63 | 2.5 |
| HiGHS 1.15.1 (one tree-search worker) | 53/63 | 18.9 |
| SCIP 10.0 | 50/63 | 21.3 |

In this table and in the next two results popso searched with 4 threads, HiGHS with one worker and
SCIP with one thread. HiGHS ran with `threads=4` but without its option `parallel`, and version
1.15.1 then uses one worker for its tree search. The numbers stand as measured; a rerun with
`parallel=on` follows.

On 43 harder instances of the same collection, which no solver finished in 2 minutes when they were
chosen, popso v0.19.0 solves 22 with a 10-minute limit, HiGHS 1.15.1 solves 12 and SCIP 10.0 solves
6. On the full 240-instance MIPLIB 2017 benchmark set (2 minutes, another machine), on which popso
has been developed, popso v0.19.0 solves 113, against 71 for HiGHS 1.15.1 and 58 for SCIP 10.0. On
346 models with quadratic constraints, second-order cones or nonconvex quadratics over binaries
from [QPLIB](https://qplib.zib.de) and [CBLIB](https://cblib.zib.de) (2 minutes, 1 thread, another
machine) popso v0.19.0 solves 195 and SCIP 10.0 solves 101.

These numbers come from single runs and have caveats. See **[BENCHMARKS.md](BENCHMARKS.md)** for
the setup, per-instance results, the hard instances, the full benchmark set, the generated benchmark
families, the quadratic models and popso's progress across versions, and
**[CHANGELOG.md](CHANGELOG.md)** for what each version can do.

## Install

```sh
pip install popso                    # the popso command and the Python API
brew install gozwei/popso/popso      # the popso command, the C library and popso.h (macOS, Linux)
```

The pip wheels cover Linux (x86_64 and ARM, aarch64; glibc 2.28 or newer), macOS 11+ (Apple silicon
and Intel) and Windows (x86_64); on other platforms pip builds from source, which needs CMake and a
C++20 compiler. The Homebrew formula builds the release from source.

The Linux x86_64 wheel carries a second copy of the `popso` command and of the library, compiled for
x86-64-v3 (AVX2, BMI1/2, LZCNT, MOVBE: Intel processors since Haswell, AMD since Zen). On a processor
that has it, `popso` runs that copy and the Python package loads it, about 4% faster with the same
results and the same search; `popso --version` then ends in "(x86-64-v3)". Other processors run the
baseline x86-64 code. `MILP_X86_V3=0` in the environment keeps the baseline code on any processor. A
build from source gets the copies with `-DPOPSO_X86_V3=ON` (gcc 12 or later, x86-64 Linux).

Then:

```sh
popso model.mps --time-limit 60      # MPS, LP or CBF files, plain or gzipped
popso --help
```

## Build

To build from a source checkout, you need CMake ≥ 3.20 and a C++20 compiler (clang, gcc or MSVC). No
other dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPOPSO_BUILD_TESTS=ON
cmake --build build -j 4
./build/popso_tests            # unit tests
```

On Windows with Visual Studio, add `--config Release` to the build command; the binaries are
then in `build/Release/`.

`cmake --install build --prefix <dir>` installs the `popso` executable into `<dir>/bin` (it needs
no other file at run time), the shared library with the C API into `<dir>/lib` (`bin` on Windows)
and `popso.h` into `<dir>/include`.

The solver is developed and benchmarked on macOS (Apple silicon). Continuous integration
builds it and runs the unit tests and a small end-to-end check on Linux (gcc and clang),
macOS (clang) and Windows (MSVC).

## Usage

```sh
./build/popso model.mps --sol model.sol --time-limit 60 --threads 4
```

The solver reads a model in MPS format (free or fixed) or in the CPLEX LP format and prints
a summary. Besides continuous, integer and binary variables, models may have
semi-continuous and semi-integer variables, SOS1/SOS2 constraints and indicator
constraints (MPS `SC`/`SI` bounds, `SOS` and `INDICATORS` sections; LP `Semi-Continuous` and
`SOS` sections and `b = 1 -> ...` constraints). The objective may have a convex quadratic part
(see [Quadratic objectives](#quadratic-objectives-qp-and-miqp) below). The format is chosen by the file extension (`.lp` is LP, anything else MPS,
case-insensitive); `--format lp|mps` overrides it. Gzip-compressed files (`model.mps.gz`, `model.lp.gz`, or any
file starting with the gzip magic bytes) are decompressed while reading (at most 16 GiB of decompressed data,
a guard against corrupt or malicious files; C++ `milp::set_gzip_max_output`), so MIPLIB's `.mps.gz` files can be
used directly:

```
Status: OPTIMAL
Objective: 12574
Bound: 12574
Gap: 0.0000%
Nodes: 1
Time: 0.003s
```

`Status: NUMERIC` **with an objective** means that popso found a solution, but does not call it optimal because the
numbers are too large for its arithmetic. At its end popso computes every constraint of the model at the solution
without rounding error. If one with a term (coefficient times value) of about 1.7e10 or more is missed by more than
the tolerance of 1e-6, the status is NUMERIC in place of OPTIMAL, of a limit or of INTERRUPTED, and a line
`WARNING: the returned point misses ...` names the constraint, the miss and the term. The same is computed with the
solution's integer variables rounded to the nearest integer (popso accepts them within a small tolerance of one); a miss
that only this shows has the line `WARNING: with its integer columns rounded the returned point misses ...`. The
objective may still be right, but this solution does not meet the model to 1e-6. Smaller numbers usually help: another
unit for the variable or the constraint. `MILP_ANSWER_EXACT=1` in the environment keeps the status and only warns,
`MILP_ANSWER_EXACT=0` turns the check off, and `MILP_ANSWER_EXACT_ROUND=0` only its second part. (NUMERIC without
either warning means that the solve itself ran into numerical trouble.) The C and Python interfaces call this status
`NUMERICAL_ERROR`.

`Status: OPTIMAL` means that the search closed the requested gap (`--gap`, default 1e-4). After it, popso cleans the
solution up in the model as read, and that can move the objective a little, while the bound stays. If the two then end
farther apart than requested, the status stays OPTIMAL, a line `WARNING: the gap reached is ...` says so, and the
`Gap:` line gives the gap reached, as in `Gap: 0.0010% (9.645e-06, above the requested 1e-06)`. It is rare: mostly
with a requested gap of 1e-6 or less, and at the default gap on small models with very large numbers. The C and Python
interfaces tell it by `popso_get_gap_open` and `result.gap_open`.

A model with a convex quadratic objective, linear constraints and only continuous variables needs no search. There popso
computes a bound from the solution and its dual values, and `--gap` limits the distance between the two:
`Status: OPTIMAL` means that the bound proves the solution to within the requested gap (or to within 1e-6, if less is
requested). If it does not, the status is NUMERIC, the solution and the bound are still printed, and a log line
`QP: the bound ... proves the point ... to a gap of ...` gives the distance. The same holds for a continuous model with
convex quadratic constraints where the interior-point method stops short of its accuracy. If the solution is then found
and not proven, popso looks for a proof with a limited amount of work, and without one the status is NUMERIC with that
solution. `MILP_QP_BOUND=0` in the environment gives the behaviour up to v0.18.0: OPTIMAL means that the method reached
its own accuracy, and with linear constraints the bound printed is the objective again, not a proof.

For a quadratic model that is not convex, where popso solves it by spatial branch-and-bound, OPTIMAL always means that
the bound proves the solution to within the requested gap (or 1e-6). Where the gap is open at the end of the
search, popso searches once more from the solution found, and log lines `Spatial gap: ...` give the gap that is proven.
If it stays open, the status is TIME_LIMIT or NODE_LIMIT where the time limit or your own node limit ended that second
search, and NUMERIC in every other case, a memory limit reached in it among them.

With `--sol` it also writes the solution as a plain `name value` file:

```
# Solution for model knapsack_small_1
# Status = OPTIMAL
# Objective value = 12574
x0 0
x1 1
...
```

| option | meaning |
|---|---|
| `--sol <file>` | write the solution file |
| `--start <file>` | starting solution in the same `name value` format; may be partial (see below) |
| `--duals <file>` | write row duals and reduced costs (`row <name> <value>` / `col <name> <value>` lines) of an LP or continuous QP; for a MILP the fixed-MIP duals (see [Dual values](#dual-values)) |
| `--format <mps\|lp>` | input format (default: from the file extension) |
| `--time-limit <sec>` | wall-clock time limit (default: none). It is also checked while a finished subproblem's own rows leave the LP |
| `--threads <n>` | number of threads (0 = all cores, the default) |
| `--gap <rel>` | relative optimality gap at which the search stops (default 1e-4); the answer's own gap can end slightly above it (see above). For a continuous quadratic model: the distance within which the bound must prove the solution |
| `--deterministic` | reproducible parallel search (slower; the default is opportunistic). Large root LPs are solved by both LP methods at the same time as in the default mode, but the solver's count of work decides which one wins, not the clock |
| `--seed <n>` | random seed |
| `--racing <k>` | run k differently seeded searches at the same time |
| `--mem-limit <MB>` | approximate memory cap for the search tree (default: half of the machine's memory, at least 4096; in a Linux container or batch job with a memory limit of its own, half of that limit) |
| `--node-limit <n>` | stop after n branch-and-bound nodes |
| `--work-limit <w>` | with `--deterministic`: stop once the solve's work count (the `Work:` line, about 1 ns a unit) reaches w. Integer models with quadratic constraints or cones stop late, as the work of the interior-point method is not counted; models with a quadratic objective, and continuous ones with quadratic constraints or cones, may ignore the limit |
| `--no-presolve` | disable presolve |
| `--lp-method <m>` | LP algorithm for a pure LP and the MIP root LP: `auto` (default), `simplex` or `barrier` |
| `--verbosity <0-3>` | 0 silent, 1 summary (default): sizes, root LP, cuts, progress of the search, answer, warnings; 2 also the counters of the solver's parts, 3 debug |
| `--profile <file>` | after the solve, write a JSON profile of the model and the run (see below) |
| `--write-anon <file>` | write an anonymized copy of the model as MPS and exit (see below; `--solve` solves as well) |
| `--version` | print the version |

**Starting solutions.** `--start` takes a solution file, for example one written by an earlier run
with `--sol`. A complete feasible start becomes the first incumbent. If only some values are given, or
the start is infeasible, the given integer values are fixed and the rest is completed by a short
sub-MIP. If that fails, the start is ignored and the log says so.

**Interrupting.** Ctrl-C (SIGINT) stops the solve within a fraction of a second; popso prints the
usual summary with the status `INTERRUPTED` and the best solution found so far (and writes `--sol` /
`--duals` files as usual). If the final check refuses that solution, the status is `NUMERIC`, as after a limit (see
"`Status: NUMERIC` with an objective" above). A second Ctrl-C ends the process at once.

**Models that cannot be shared.** `--write-anon anon.mps` writes a copy with generic names (`x1..`,
`c1..`), rows and columns shuffled (`--anon-seed <n>`, default 1; `--anon-keep-order` keeps the order)
and every number unchanged (up to an ulp on a ranged row MPS cannot express; popso warns): a model to
debug the solver on, without its meaning. `--anon-map map.txt` writes the private
`new_name original_name` mapping, which stays with you. `--profile profile.json` writes aggregate
statistics only: sizes, column types, row classes (MIPLIB 2017 classification), coefficient ranges,
presolve and run statistics and the incumbent trace (time, objective, the heuristic that found it), with
no names, no per-row or per-column data and no paths.

### Dual values

- **LPs** solved to optimality: row duals y and reduced costs d = c - A'y of an optimal basis. Presolve
  maps only primal solutions back (several of its reductions, such as dual fixing, dominated and
  parallel columns or substitutions, have no simple dual postsolve), so the duals are not carried
  through it: after the solve, the postsolved optimal point is turned into an optimal basis of the
  original LP (a crossover from the point, then a few simplex iterations, usually none or a handful;
  about 1 s for the 5000 x 8000 `randlp_large`, whose solve takes 24 s). Duals of an optimal basis are
  optimal, and every optimal primal-dual pair is complementary, so the duals fit the returned solution
  whether presolve ran or not. The basis comes with them (C API `popso_get_basis`, Python
  `Result.var_basis` / `Result.constr_basis`).
- **MILPs**: the "fixed-MIP" duals, those of the LP with every integer variable fixed at its value in
  the solution (with `--duals`, the C API parameter `duals` = 2 or Python `solve(duals=2)`), computed
  after the solve. They are the duals of an *optimal* basis of that fixed LP. When the solve stopped
  early (time or node limit, interrupt), the incumbent's continuous part need not be optimal for the
  fixed LP; the duals then belong to the fixed LP's optimum and need not be complementary to the
  returned solution's continuous values (the log says so: "the fixed LP's optimum ... is better than
  the incumbent's"). The returned solution itself is never changed.
- Recovered LP and fixed-MIP duals are checked against the solution: if their basis does not
  reproduce the solution's objective (relative tolerance 1e-6; for fixed-MIP duals, if it is worse)
  they are dropped ("Duals: dropped" in the log, no duals returned). An interrupt or the time limit
  (at least 1 s is allowed for the recovery) also gives up on them.
- **Continuous QPs**, and continuous models with convex quadratic constraints or second-order cones: from the
  interior point's final point (see below).
- Signs, in the model's objective sense: when minimizing, y_i >= 0 at an active row lower bound and
  <= 0 at an upper one, d_j >= 0 at a variable's lower bound and <= 0 at its upper one; the opposite
  when maximizing.
- Not for MIQPs and for models with semi-continuous variables, SOS or indicator constraints.

### Quadratic objectives (QP and MIQP)

The objective can be `c'x + 1/2 x'Qx` with a symmetric Q. In MPS, Q comes in a `QUADOBJ` section
(one triangle; an off-diagonal entry stands for both Q_ij and Q_ji) or in a `QMATRIX` / CPLEX
`QSECTION` section (the whole matrix). In the LP format, the quadratic terms go in brackets in the
objective:

```
Minimize
 obj: - x - 2 y + [ 2 x ^ 2 + 2 x * y + 4 y ^ 2 ] / 2
Subject To
 c1: x + y <= 3
End
```

- A **convex** objective (Q positive semidefinite when minimizing, negative semidefinite when
  maximizing) is solved by the methods above. popso checks convexity before solving (a sparse
  factorization of the scaled Q); Q that is semidefinite only up to a relative 1e-6 (round-off in
  the input) is accepted with as much added to its diagonal as it lacks. With continuous variables
  the bound still holds for the objective as given, as long as bounds or constraints limit every
  variable concerned; if one has no limits, the bound is that of the objective with twice that
  increase on its diagonal (so up to 2e-6 relative), and a line `WARNING: the bound is that of
  the objective with the increased diagonal` says so. Over a wide range of these variables the
  increase can be worth more than the requested gap. If all of them have limits, popso then halves
  their range, again and again, until the gap is closed: at most 1,000 parts (or `--node-limit` if
  that is less), each one a solve of the whole model, counted in the line `Nodes:`. If the parts are
  used up first, the status is NODE_LIMIT, with the best solution and the bound so far. If the
  better solution comes from such a part, there are no dual values.
  **This holds for continuous models with linear constraints only.** With integer variables, and in every model with
  quadratic constraints, a form that is convex only up to that 1e-6 (the objective, or a constraint) is not taken as
  convex. What it lacks is separated from it, as a multiple of each variable's square. For binary and fixed variables
  that costs nothing. Elsewhere a linear function takes the square's place where the difference is within the tolerances
  (1e-7 of a constraint's side, half of the objective's gap), and the rest goes to spatial branch-and-bound (see below),
  which can take much longer. OPTIMAL then means a gap of at most 1e-6 where the requested gap is less, as for a model
  that is not convex. Spatial branch-and-bound does not take logical constraints (semi-continuous variables, SOS,
  indicators): with them the status can be NONCONVEX or NUMERIC.
  A form that lacks less than 1e-10 of its diagonal is not taken as convex either, also in a continuous model with linear
  constraints, down to the rounding of the test itself (5e-15 of the diagonal for two variables, 1e-10 for 474 or more
  that are connected by products). Only where what it lacks is worth at most 1e-7 of the constraint's side (of 1 if the
  side is smaller, and for the objective of a model that is not such a continuous one) does it still count as convex.
  With `MILP_NEAR_CONVEX=1` in the environment a form that lacks less than 1e-10 counts as convex, and the answer can be
  wrong where the variables have a very wide range. It can also take less time on such a model.
  With `MILP_NEAR_CONVEX=0` every form that is convex up to 1e-6 is taken as convex, as in v0.28.0 and older versions. The
  answer can then be wrong where the variables have a wide range, with a status that does not say so: minimizing
  `(x^2 - 2.000001 x y + y^2) / 2` over integers from 0 to 10,000 gives OPTIMAL at -49.9 for an optimum of -50, and with
  the constraint `x^2 - 2.000001 x y + y^2 <= -80` popso says INFEASIBLE although x = y = 8,945 holds it.
  An objective can also be convex only together with the equality constraints: it has products with
  variables that have no square of their own, and an equation defines each of these variables. popso
  puts the equations into the products, and where the objective is convex then, it counts as convex.
  An objective that is **not convex** goes to spatial branch-and-bound (since v0.10, see below).
  A nonconvex objective whose quadratic terms all involve **binaries** (products of two
  binaries, a binary's square, a binary times a column with finite bounds, any term with a fixed
  column) is linearized exactly (a product of binaries becomes a new column y with
  y >= x_i + x_j - 1, y <= x_i, y <= x_j; a binary times a bounded column takes the four McCormick
  rows, exact at a binary) and solved as a MILP.
- **Presolve** for quadratic models removes fixed and empty columns (their quadratic terms move
  into the linear part), fixes columns without quadratic terms by dual arguments, turns
  singleton rows into bounds and drops empty and redundant rows; no column is substituted.
- **Continuous QPs** are solved by the conic interior-point method (homogeneous self-dual
  embedding, Q in the Newton system), with the barrier method (Q in the augmented system; the
  normal equations when Q is diagonal) for anything it does not end with an optimum (an
  infeasible or unbounded QP, numerical trouble). There is no crossover and no basis: the
  result is the primal point, the objective and the **dual values** (row duals y and reduced
  costs d = c + Qx - A'y of the final interior point, so complementarity holds to the method's
  tolerance; when minimizing, y >= 0 at an active lower row bound and <= 0 at an upper one, the
  opposite when maximizing). Infeasible and unbounded QPs are confirmed by the simplex method on
  auxiliary LPs.
- **MIQPs** (integer variables, linear constraints, convex objective) are solved by
  branch-and-bound on QP relaxations: the root by the barrier, the nodes by a dual active-set
  method warm-started from the parent node. Node bounds are Lagrangian bounds that stay valid for
  inexact solves, and they also tighten integer bounds (reduced-cost fixing). The search uses
  domain propagation, reliability branching, rounding, a QP dive and feasibility jump on a
  linearized objective; it is single-threaded and deterministic. With 2 or more threads (default
  mode), it races the outer approximation in the MILP search (the objective's epigraph row and its
  tangent planes) on the other threads: the first to finish stops the other, else the better
  incumbent with the tighter bound is reported (`MILP_MIQP_RACE=0`: the MIQP search alone).
  The bound printed can be above the optimum by up to the requested gap, because solutions that are
  better than the incumbent by less than the gap may be dropped without the bound showing it; the
  status and the solution are right within the gap. `MILP_MIQP_GAP_BOUND=1` (off by default) keeps
  the bound at or below the optimum (it solves the dropped parts after the search, and shows a
  difference within `--abs-gap` as a gap of 0); so does `--gap 0` with `--abs-gap 0`, which takes longer.
- **Sums of squares of integer variables** (a diagonal Q whose columns are all integer, e.g.
  squared integer target errors, plus any linear terms) are solved as a MILP instead, with the full
  MILP machinery (presolve, cuts, parallel search): each square x^2 of an integer is exactly the
  maximum of its tangent lines at the integers, and popso adds those tangents around the continuous
  relaxation's point, checks every solution against the exact objective and adds more where needed.
  This relaxation is much tighter than the continuous x^2, often closing the gap at the root.
- Cutting planes are not used for MIQPs solved by this branch-and-bound yet.

The C API sets Q with `popso_set_q` / `popso_add_q_entries` (and reads it with
`popso_get_q`) and returns the duals of a continuous QP with `popso_get_duals` /
`popso_get_reduced_costs` (`popso_has_duals`); in Python, products of variables in
`set_objective` make a quadratic objective, and `Result.duals` / `Result.reduced_costs` (or
`r.dual(constr)`, `r.reduced_cost(var)`) hold the duals:

```python
x = m.add_var(lb=-10, ub=10, name="x")
y = m.add_var(lb=-10, ub=10, vtype=popso.INTEGER, name="y")
m.set_objective((x - 1) ** 2 + x * y + 2 * y * y - 3 * y)   # a popso.QuadExpr
r = m.solve()
```

### Quadratic constraints (convex QCQP and MIQCQP, since v0.8)

Rows may have quadratic terms: `a'x + x'Q_i x <= b` (or `>= b`). In MPS they come in a `QCMATRIX
<row>` section per row (the whole symmetric matrix, no 1/2) or a CPLEX `QSECTION <row>`; in the LP
format in brackets on the constraint's left side:

```
Maximize
 obj: x + y
Subject To
 disk: [ x ^ 2 + y ^ 2 ] <= 2
 c2: x - 3 y + [ x ^ 2 + 2 x * y + 3 y ^ 2 ] <= 10
General
 y
End
```

- Each quadratic row must be **convex**: one finite side, its quadratic part positive
  semidefinite towards a finite upper side (negative semidefinite towards a lower side), or a
  **second-order cone** over the columns' bounds: `x1^2 + ... + xk^2 <= t^2` with `t >= 0`
  (weights, shifts and a constant allowed: one sheet of a hyperboloid) and the rotated
  `x1^2 + ... + xk^2 <= c u v` with `u, v >= 0`. Rows whose quadratic terms all involve
  **binaries** (as for the objective above), convex or not, are linearized exactly and become
  linear rows of the MILP (a quadratic knapsack row over 262 binaries, QPLIB_10010: optimal in
  10 s, where tangent planes left a 2.3% gap after 60 s). Ranged rows, equalities and other rows
  that are **not convex** go to spatial branch-and-bound.
- **Nonconvex models** (since v0.10): every product `x_i x_j` of a nonconvex row or objective
  becomes a new column with its McCormick rows (a square: its secant and tangents); convex rows
  stay as they are. The search keeps each product exact by adding the McCormick rows of a node's
  bounds and by branching on the factors, continuous ones included, until every product holds to
  1e-6. This is a first version: it is exact and tested against SCIP on random models, but its
  relaxations are plain McCormick, so expect it to be slow on dense nonconvex QPs. A factor needs
  finite bounds to get McCormick rows; popso derives them from the linear and quadratic rows where
  it can and otherwise branches until the domain is bounded, which may not terminate if the model
  itself is unbounded. Models with logical constraints (indicators, SOS, semi-continuous columns)
  and a nonconvex quadratic part are still reported as `NONCONVEX`, as is every nonconvex model
  with `MILP_SPATIAL=0`.
- Such models, continuous or mixed-integer, are solved by **outer approximation inside the MILP
  search**: the quadratic rows stay out of the LP and are represented by gradient cuts (tangent
  planes) added at the start, in the root cut loop and at every node whose LP point violates them
  (at an integral point of a model with cones alone, until three rounds in a row leave it in place);
  every candidate solution is checked against the exact rows, and one that violates only them gets
  its continuous part from the fixed-integer outer approximation. The sides of the tangent planes are
  summed without rounding error, so that a row such as `(x - y)^2 <= 1` keeps its feasible points where
  the columns are around a billion. In a model with cones alone, a
  candidate that owes part of its value to the feasibility tolerance is replaced by the proven
  optimum of its integer values, where the solver finds one, and a node with all integers fixed
  does not close on a point of the interior-point method without such a proof (one exception: where
  the solver finds that no point with these integer values holds the constraints within 1e-9). A
  convex quadratic objective goes along as an epigraph row. So the MILP machinery (cuts, heuristics,
  parallel tree) applies; presolve, symmetry handling and restarts are off for these models for now.
- **Continuous** models are solved by a **conic interior-point method** (homogeneous self-dual,
  Nesterov-Todd scaling, as in ECOS) on the second-order cone form: each convex quadratic row
  becomes a rotated cone through a factor of its matrix. With integer variables its optimum gives
  the first tangent planes, so the root LP starts at the continuous relaxation's bound. A
  continuous model gets **dual values** too (row duals, a quadratic row's multiplier, reduced costs
  d = c + Qx - A'y - sum_q y_q grad q(x); at a cone's apex the row has no finite multiplier, and its
  value, 0 or a very large number, says nothing; `MILP_CONE_APEX_DUAL=1`, off by default, makes it 0
  wherever the conic method's last steps go to an apex); no basis. Where the interior-point method stops
  short of its accuracy, its point is OPTIMAL only if a bound from its dual values proves it within
  the requested gap (or 1e-6, as for a continuous QP above): over each quadratic row's tangent, or
  with the quadratic rows in the objective. Otherwise the outer approximation goes on from that point
  with a limited amount of work, and the answer is NUMERIC with that point where this proves nothing
  better.
- The answer `UNBOUNDED` of a convex model with quadratic rows, second-order cones among them, comes with a point
  that holds every constraint within 1e-6. Where no such point is found in time, the answer is `INF_OR_UNBD`. The
  direction without end is proven for a model without second-order cones. With them it is the conic method's
  certificate, which holds within tolerances only: should that be wrong on a model that is feasible and bounded, the
  answer is still `UNBOUNDED`.

Conic models can also be read in the **CBF** format of CBLIB (`.cbf`, `.cbf.gz`, or `--format cbf`): cones
F, L+, L-, L= and Q, QR on variables and on affine rows (a member that is not a single column gets its own
column), integers; semidefinite and exponential / power cones are rejected.

The C API adds a row's terms with `popso_add_qrow_terms` (monomial coefficients: `(i, j, c)` is
`c x_i x_j`) and reads them with `popso_get_qrow_terms`; in Python, comparing a quadratic
expression makes a quadratic constraint:

```python
m.add_constr(x * x + y ** 2 <= 2, name="disk")
m.add_constr(t >= (z - 2.6) * (z - 2.6))   # an epigraph: t >= (z - 2.6)^2
```

### Several objectives

A model can have several linear objectives, each with a **priority**, a **weight** and two
**tolerances**. All are optimized in the model's sense (a negative weight turns one around):

- Objectives are solved in stages by descending priority (lexicographic optimization). A later stage
  may make an earlier stage's value worse by at most `max(abs_tol, rel_tol * |value|)`.
- Objectives of the same priority are blended: their stage optimizes the sum of `weight * objective`,
  and its tolerances are the largest of its members.
- Defaults: priority 0, weight 1, `abs_tol` 1e-6, `rel_tol` 0. So objectives added without a priority
  are simply summed.

```python
m.set_objective(cost, sense=popso.MINIMIZE)
m.set_objective_attributes(priority=2, rel_tol=0.01)     # cost first; later stages may give up 1% of it
m.add_objective(late_jobs, priority=1, name="lateness")  # then lateness
m.add_objective(overtime, priority=0, name="overtime")   # then overtime
r = m.solve()
r.objectives        # [cost, lateness, overtime] at the solution
```

Each stage is an ordinary solve of the model with one more row per earlier stage, and starts from the
solution of the stage before. The **time limit covers all stages**; a stage that stops at a limit ends
the sequence with its best solution, which still respects the earlier stages. Deterministic mode is
deterministic over the whole sequence. Where the model is not convex, each stage follows the rule for
OPTIMAL given under [Usage](#usage). The result reports every objective's value; the bound is that
of the first objective when it alone has the highest priority. No dual values are returned, and the
objectives must be linear.

In files: an MPS file gives every objective as an `N` row with four numbers after its name
(` N  cost  2  1  1e-06  0.01`: priority, weight, absolute and relative tolerance), with the
constants as negated `RHS` entries (an `N` row without the numbers after the first one is ignored, as
before); an LP file starts with `Minimize multi-objectives` and lists each objective as
`name: Priority=2 Weight=1 AbsTol=1e-06 RelTol=0.01` followed by its expression. Both are the
conventions other solvers use for such files. The C API has `popso_add_objective`,
`popso_set_objective_attributes` and `popso_get_objective_value`; the command line prints one
`Objective k (name, priority p): value` line per objective.

### C library

The build also produces a shared library (`build/libpopso.dylib`, `libpopso.so` or `popso.dll`) with
a C API declared in [`include/popso.h`](include/popso.h):

```c
#include "popso.h"

popso_model* m = popso_create();
int x, y;
popso_add_var(m, 0.0, 10.0, 3.0, POPSO_INTEGER, "x", &x);
popso_add_var(m, 0.0, POPSO_INFINITY, 4.0, POPSO_CONTINUOUS, "y", &y);
int cols[2] = {x, y};
double vals[2] = {1.0, 2.0};
popso_add_row(m, 2, cols, vals, -POPSO_INFINITY, 14.0, "c1", NULL);  /* x + 2y <= 14 */
popso_set_objective_sense(m, POPSO_MAXIMIZE);
popso_set_param(m, "time_limit", 10.0);
if (popso_solve(m) == POPSO_OK && popso_has_solution(m)) {
  double obj, sol[2];
  popso_get_objective(m, &obj);
  popso_get_solution(m, sol, 2);
}
popso_free(m);
```

Models can also be read with `popso_read_mps` or `popso_read_lp` (plain or gzipped). What the reader found odd in the
file, such as two lines for the same bound of a column, is not printed by default: `popso_num_read_warnings` gives the
number of warnings of the last read and `popso_get_read_warning` the text of each. `popso_add_sos` and
`popso_add_indicator` add SOS1/SOS2 and indicator constraints, and the variable types
`POPSO_SEMICONTINUOUS` and `POPSO_SEMIINTEGER` make a variable 0 or within its bounds. Functions return error codes, and
`popso_last_error` describes the last failure. Separate models can be solved from different threads
at the same time. The library prints nothing unless you set the `verbosity` parameter.

Dual values (see [Dual values](#dual-values)) come from `popso_get_duals` / `popso_get_reduced_costs`
and the basis from `popso_get_basis`; `popso_has_duals` returns 1 for the duals of LPs and of continuous
convex quadratic models, 2 for fixed-MIP duals (parameter `duals`: 0 none, 1 LPs, the default, 2 also
MILPs). A running solve can be stopped from another thread or a signal handler, and new incumbents can
be followed with a callback:

```c
static int on_incumbent(void* data, double objective, double bound, const double* x, int n) {
  printf("incumbent %g (bound %g)\n", objective, bound);
  return 0;  /* nonzero stops the solve */
}

popso_set_incumbent_callback(m, on_incumbent, NULL);
popso_solve(m);              /* another thread may call popso_interrupt(m) */
```

`popso_interrupt` is a single atomic store (async-signal-safe); the solve stops within a fraction of a
second with status `POPSO_STATUS_INTERRUPTED` and the best solution so far. With several objectives no
later stage is solved; if none was left, the status is the solve's own (such as `POPSO_STATUS_OPTIMAL`).
If the final check refuses the solution, the status is `POPSO_STATUS_NUMERICAL_ERROR`, as after a limit, and
the solution is still returned. The request is cleared when `popso_solve` starts.

Callback calls are serialized and come at deterministic points with the `deterministic` parameter. The
solution is in the model's variables (presolve and reformulations undone); during the search it is
feasible within the tolerances. Each call but the last has a strictly better objective (in the model's
sense) than the one before. The last call is the solution the solve returns, as it is; it can be slightly
worse than an earlier one (or equally good), because it has passed a final check and cleanup. Returning
nonzero stops the solve like `popso_interrupt`; after that there are no further calls (and with several
objectives no later stage is solved), so the returned solution can differ from the last one reported. The
status is `POPSO_STATUS_INTERRUPTED`, or the solve's own (such as `POPSO_STATUS_OPTIMAL`) if it was
finished by then, as on its final call; a solution that the final check refuses gives
`POPSO_STATUS_NUMERICAL_ERROR` here too.

A heuristic of your own can run beside the solve: `popso_offer_solution(m, x, n)`, called from its
thread, hands popso a solution, which becomes the incumbent if it is better than the search's own.
Any thread may call it, while a solve runs or between solves, but not while another thread changes
the model.

`popso_solve` starts afresh every time. A program that solves nearly the same LP many times (a decomposition,
column generation, a rolling plan) can load it once and go on from the last basis after each change:

```c
popso_lp* lp;
if (popso_lp_create(m, &lp) != POPSO_OK) puts(popso_last_error(m));  /* the LP relaxation of m */
popso_lp_solve(lp);
double lower = -POPSO_INFINITY, upper = 12.0;
popso_lp_set_row_bounds(lp, 1, &row, &lower, &upper);
popso_lp_solve(lp);                                                  /* starts from the last basis */
if (popso_lp_get_status(lp) == POPSO_STATUS_OPTIMAL) popso_lp_get_duals(lp, y, rows);
if (popso_lp_get_status(lp) == POPSO_STATUS_INFEASIBLE) popso_lp_get_dual_ray(lp, y, rows, NULL, 0);
popso_lp_free(lp);
```

Bounds and costs can change, and rows and variables can be added and deleted. Every solve gives the status and,
with it, the objective, the solution, dual values and reduced costs, or a ray that proves the LP infeasible or
unbounded. Such an LP runs in the calling thread; several can be used at the same time, each in its own thread.

### Python

The Python package in [`python/`](python) uses `ctypes` to load the shared library. It needs no
compiled extension and no third-party packages.

```python
import popso

m = popso.Model("example")
x = m.add_var(ub=10, vtype=popso.INTEGER, name="x")
y = m.add_var(name="y")
m.add_constr(x + 2 * y <= 14)
m.add_constr(3 * x - y >= 0)
m.set_objective(3 * x + 4 * y, sense=popso.MAXIMIZE)
m.set_start({x: 4})             # optional, may be partial
r = m.solve(time_limit=10, threads=4)
print(r.status, r.objective, r.bound, r[x], r["y"], r.nodes, r.time)

m2 = popso.read_mps("model.mps.gz")             # plain or gzipped
print(m2.read_warnings)                         # what was odd in the file (a list of str)

# Dual values: LPs by default, fixed-MIP duals with duals=2
r = m.solve(duals=2)
print(r.duals, r.reduced_costs, r.fixed_mip_duals)

# Following the incumbents; returning True stops the solve (status "INTERRUPTED" unless it was finished)
m.set_incumbent_callback(lambda objective, bound, x: print(objective, bound))
r = m.solve()

# From another thread while solve() runs: a solution found by other means, one value per variable
m.offer_solution(values)

# Logical constraints
b = m.add_var(vtype=popso.BINARY, name="b")
z = m.add_var(lb=2, ub=8, vtype=popso.SEMICONTINUOUS, name="z")   # z = 0 or 2 <= z <= 8
m.add_indicator(b, 0, z <= 0)                                     # b = 0 -> z <= 0
m.add_sos([x, y, z], weights=[1, 2, 3], type=popso.SOS1)          # at most one nonzero
```

Ctrl-C during `solve()` stops the solve cleanly: `solve()` returns the result with status
`"INTERRUPTED"` and the best solution so far instead of raising `KeyboardInterrupt` (the native solve
runs on a helper thread while the main thread waits). `m.interrupt()` does the same from another
thread. If the final check refuses that solution, the status is `"NUMERICAL_ERROR"`, as after a limit, and
the solution is still in the result. An exception raised in the incumbent callback stops the solve and is
re-raised by `solve()`.

**CVXPY.** The package has an adapter for [CVXPY](https://www.cvxpy.org) 1.7 or later, which takes the solver as an
object:

```python
import cvxpy as cp
from popso.cvxpy_solver import POPSO

x = cp.Variable(3, integer=True)
problem = cp.Problem(cp.Minimize(cp.norm(x - [0.2, 1.7, -0.6])), [cp.sum(x) == 2])
problem.solve(solver=POPSO(), time_limit=60)
```

It solves linear problems and problems with norms, sums of squares and other expressions that CVXPY writes with
second-order cones, with integer and boolean variables too; exponential, power and semidefinite cones are not covered.
The options are the parameters of `Model.solve`. Without integer variables the constraints get their dual values.
`help(popso.cvxpy_solver)` says how the statuses are translated and what the adapter does not do.

Install it with pip; the package also puts the `popso` command on your PATH:

```sh
pip install popso          # wheels for Linux, macOS and Windows (which ones: see Install above)
pip install .              # from a source checkout: builds with CMake (3.20+, a C++20 compiler)
```

From a source checkout without installing, add `python/` to `PYTHONPATH`. The library is then
found in `build/`, or you can point `POPSO_LIBRARY` at it.

**PuLP.** The package has an adapter for [PuLP](https://github.com/coin-or/pulp) 4, which PuLP then finds by its name:

```python
import pulp
import popso.pulp_solver        # adds POPSO_CMD to PuLP's solvers

problem.solve(pulp.getSolver("POPSO_CMD", timeLimit=60))
```

It runs the `popso` command. The other options are `gapRel`, `gapAbs`, `maxNodes`, `threads`, `warmStart`, `logPath`,
`msg`, `mip`, `keepFiles`, `path` and `options` (a list of the command's own). LPs also get dual values and reduced
costs (`constraint.pi`, `variable.dj`). `help(popso.pulp_solver)` says what the adapter does not give.

## What's inside

- **QP and MIQP:** convexity test by a sparse factorization of the scaled Hessian; the conic
  interior-point method and the barrier method with the Hessian in the augmented system; branch-and-bound with a warm-started dual
  active-set QP solver at the nodes, safe Lagrangian bounds, reliability branching and QP-based
  heuristics. A continuous variable measured in such a small unit that all its coefficients are tiny beside the others
  is brought to an ordinary unit first (in linear models too). Sums of squares of integer variables are solved as a MILP with exact tangent rows.
- **LP:** bounded dual simplex with hyper-sparse LU factorization, Forrest–Tomlin updates and
  dual steepest-edge pricing, plus a primal simplex for cleanup (after a restart, the first LP's cleanup
  uses a second primal loop). Its check of the bounds after each
  solve reads only the variables that can matter. A repair of a solution whose tiny pivots keep giving singular
  bases is given up. An interior-point (barrier)
  method: Mehrotra predictor-corrector with Gondzio correctors, AMD ordering and a supernodal
  sparse Cholesky factorization (normal equations or augmented system; its large dense blocks are
  packed for the cache, except in MSVC builds), and a crossover to an
  optimal basis. Large pure LPs, and the root LPs of large MILPs, run both methods at the same time by
  default; with `--deterministic` too, where the count of work decides the winner, not the clock. An answer
  `UNBOUNDED` of a linear model is checked in exact arithmetic, and is `NUMERIC` if the check refutes it.
- **Logical constraints:** semi-continuous and semi-integer variables, SOS1/SOS2 and
  indicator constraints, reformulated with binaries and big-M rows whose coefficients come
  from bound propagation; without finite bounds, branching on the binary enforces the
  constraint in the subtree.
- **Presolve:** singleton rows and columns, bound, coefficient and GCD tightening, parallel rows
  and columns, dual fixing and dual bound strengthening, dominated columns, aggregation and
  substitution, probing, clique merging and clique extension, implications of binaries that exclude each other merged
  into one row before probing, and so the bounds that such binaries give another column; where a model has the products of
  a variable with every member of an exactly-one constraint, the equation that their sum is the variable; all with full
  postsolve. A coefficient is never tightened, not even by rounding, below what its row needs. Each new
  solution of the presolved model is checked against the original model during the search. Where
  identical variables are solved as one sum, only the final answer is; from half of the time limit
  on, the best solution of the sums is split back into the variables while the search runs. A better
  solution that the check finds while it repairs one takes its place. A linear model that falls into
  independent parts after presolve is solved part by part.
- **Cutting planes:**
  - Gomory mixed-integer cuts;
  - c-MIR cuts on aggregated rows, and on pairs of very long covering rows;
  - lifted knapsack covers;
  - clique, implied-bound and zero-half cuts; the probing that finds implied bounds and conflicts for them runs on the
    threads that are free at the root;
  - tableau cuts at tree nodes;
  - a dynamic cut pool.
- **Primal heuristics:**
  - simple rounding, diving and local search; at a root that already has a solution, one dive guided by it in place of
    four;
  - the feasibility pump and feasibility jump;
  - large-neighbourhood sub-MIPs: RINS, RENS and crossover; a solution of theirs that misses a constraint slightly after
    its presolve is undone is repaired, not dropped;
  - where every job is placed once and the largest load is minimized, a proven bound on that load and a placement that
    meets it, used where the bound says more than the LP relaxation;
  - where items are cut from or packed into bins of one cost, a proven bound on the number of bins from the whole
    fillings that a bin can hold, and a solution made of such fillings;
  - lattice basis reduction for a first solution of a few equations over many integer variables.
- **Branch-and-bound:**
  - reliability branching on pseudocosts with strong branching, whose proofs close subproblems at once;
  - branching on sums of integer variables too, where a trial at the root LP finds one that beats every single variable;
  - where a few integer variables leave a network once they have values, branching on these few first;
  - the step between the values that the objective can take, also where its costs are fractions or its variables are
    continuous ones that rows of integer variables hold: a subproblem less than one step better than the best solution
    is dropped;
  - node-level domain propagation and conflict analysis;
  - where every variable is an integer one after presolve, a search by learned clauses beside the tree, whose proof that
    no solution, or no better one, exists ends the solve;
  - reduced-cost fixing and objective propagation with clique implications;
  - symmetry handling (orbital branching, orbitopes, symmetry-breaking reductions from a
    stabilizer chain);
  - equal vehicles of a fleet, each with its own copy of the arcs, solved as one flow first;
  - root and in-tree restarts.
- **Parallelism:** multithreaded tree search, either opportunistic or fully deterministic
  (`--deterministic` gives the same result on every run with the same thread count). In the
  opportunistic mode a thread branches its node before it starts a sub-MIP in the tree, so that the
  other threads can work on that part of the tree meanwhile, and the tree starts beside the last
  root heuristic instead of waiting for it. A run that
  stops at `--mem-limit` stops on the memory the solver counts itself, at deterministic points: the
  same on machines with the same system in most runs; a stop within a few MB of the limit can still
  differ between runs (about 2 MB of the count is not yet deterministic). Above 1.2 times the limit
  the resident size stops it, with the log line "Memory limit by resident size (not reproducible)".
  The default limit depends on the machine's memory, and so does whether the barrier method may start on
  a large root LP: a deterministic run that reaches either can differ between machines with different
  memory. Set `--mem-limit` where the run must be the same everywhere.
- **Robustness:** every result is checked against reference solvers. The search tree's
  memory use is bounded. A numerical failure in a node LP is recovered from instead of
  dropping that part of the tree.

## Current limitations

- **Problem classes:** LP, MILP, convex QP / MIQP, and (since v0.8) convex QCQP / MIQCQP and
  SOCP / MISOCP (quadratic rows, or the conic benchmark format CBF with linear, quadratic and
  rotated cones), and (since v0.10) nonconvex QP / QCQP / MIQCQP by spatial branch-and-bound. No
  semidefinite or exponential cones, no general nonlinear constraints.
- **Quadratic models:** a basic presolve only, no cutting planes in the MIQP branch-and-bound, which
  is single-threaded (with 2 or more threads it races the outer approximation in the parallel MILP
  search); its node QP solver keeps a dense copy of the Hessian, so MIQPs with more than 3000
  columns fall back to the much slower barrier at every node. Dual values for continuous QPs come
  from the interior point (no basis); none for MIQPs. The incumbent callback is not called for
  quadratic objectives.
- **Quadratic constraints:** presolve, symmetry handling and restarts are off for these models;
  in deterministic mode the tangent cuts found at nodes are applied only between the rounds of the
  parallel search, so such models can be much slower there. Rows are judged to the absolute 1e-6
  tolerance (a cone by the distance in its norm form), which matters for rows on a scale far
  below 1. Dual values only for continuous models.
- **Model features:** semi-continuous variables, SOS constraints and indicator constraints
  are reformulated with binary variables (big-M rows where bounds allow). There is no
  specialized branching on SOS sets, and presolve is skipped for models with constraints
  that have no finite big-M. No other general constraints (abs, min/max, piecewise-linear
  objectives).
- **Input and interfaces:**
  - MPS, LP-format and CBF input only (plain or gzipped; no bzip2 / xz).
  - The only callback is the incumbent callback (no cut, branching or heuristic callbacks, no
    progress callback). LP duals are recovered after the solve from the optimal point, which costs
    a crossover and a few simplex iterations on the original LP. No dual values for models with
    semi-continuous variables, SOS or indicator constraints, and no Farkas or unboundedness rays.
- **LP algorithms:** the barrier solver is new and not tuned yet; its factorization is slower
  than in mature solvers. It has no homogeneous self-dual model: when it only suspects an
  infeasible or unbounded LP, the simplex confirms it. MIP root LPs use the dual simplex unless
  `--lp-method barrier` is given.
- **Numbers:** see [Numerical limits](#numerical-limits) below.
- **Maturity:** this is young software. It is tuned on a limited benchmark set, and
  performance varies from instance to instance and with the random seed. Expect rough edges.

### Numerical limits

<!-- For the next writer: when a release cures a class below, change or remove its entry in that release. -->

popso computes in double precision. With `OPTIMAL` it aims at a solution that meets every constraint and bound to 1e-6
(absolute), has every integer variable within 1e-6 of a whole number, and has an objective within the requested gap
(`--gap`, default 1e-4 relative) of the bound. At the end it computes the constraints and bounds once more at the
solution, without rounding error, and a second time with the integer variables rounded (SOS sets and indicator
constraints are not part of this check). What it does about a miss of more than 1e-6 there depends on the model:

- In a linear model, a miss in a constraint with a term (coefficient times value) of about 1.7e10 or more, or in a
  bound of a variable with a value of that size, makes the status `NUMERIC`: a refusal, not a wrong answer. With
  smaller numbers the status **stays `OPTIMAL`**, and a line `WARNING: the returned point misses ...` or
  `WARNING: with its integer columns rounded the returned point misses ...` names the constraint or variable and the
  miss. So read the warnings, or set `MILP_ANSWER_EXACT=2` in the environment: then every such miss gives `NUMERIC`.
- In a model with quadratic terms every miss gives `NUMERIC`, apart from what rounding explains at the size of the
  constraint's largest term. In the outer approximation and in the search for models that are not convex such a miss may
  be at most 1e-6 times 1 plus the size of the constraint's side.

In rare cases the gap ends above the requested one: the status stays `OPTIMAL`, with a line `WARNING: the gap reached
is ...`. [Usage](#usage) has the details of both statuses.

popso's answers are tested on many thousands of small constructed models, built to sit where a rounding in presolve,
the LP or the search must decide, and whose exact optimum is known from rational arithmetic. Where all numbers of these
test models stay within 1e6, a wrong answer is rare, and those we know are of the second or the last kind below. The
classes where popso can still be wrong:

- **Numbers beyond about 1e6.** Nearly all the wrong answers we know of are on models where the coefficients of one
  constraint or one variable differ by a factor of more than about 1e6, or a right-hand side, a bound or the costs
  span more than that, or the optimal solution has values beyond 1e6. An example is the equation
  `-7.63e-05 x0 - 1.14e-04 x2 - 186276.1191857861 x1 + 1.86e-09 x3 = -20862925.349036925`, with coefficients from
  1e-9 to 2e5, beside one ordinary row; popso up to v0.17.9 answered it `INFEASIBLE`, and now finds its optimum. On
  others of this kind popso can still answer `INFEASIBLE` although there is a solution, or
  `OPTIMAL` with a worse objective than the best one; more often it answers `NUMERIC`. What to do: choose units so
  that the numbers of each row and each variable stay within a few orders of magnitude. A second solve with
  `--no-presolve` is a useful check: it gave the right answer on most of the wrong ones of this class that we know,
  and where the two answers differ, trust neither. Two of the defaults that guard against such answers belong
  together: do not set `MILP_FARKAS_FREE_TOL=0` in the environment without `MILP_SINGLETON_OUT=0`, or a model with
  numbers near 5e15 can be answered `INFEASIBLE` although it has a solution.
- **Constraints that are copies of each other up to their last digits.** Two rows that differ only by 1e-9 relative
  or less, where that small difference decides the optimum or is all that bounds the model, such as the equations
  `0.0609 x3 + 0.53 x1 + 0.027 x0 = 1.2062` and
  `0.18270000000018272 x3 + 1.58999999999841 x1 + 0.081 x0 = 3.618599999999872`: the second is three times the first
  up to 1e-12. Minimizing `-5 x0 + 3 x1 - x3`, plus three variables outside these rows, popso answers `OPTIMAL`
  with -260.57363 as both the objective and the bound, but the optimum is -260.57396: the bound is wrong. Such
  a wrong answer needs no large numbers, but it is rare: `OPTIMAL` with an objective worse than the best one. Far more
  often popso answers `NUMERIC`, also where such rows are all that bounds the model (up to v0.26.0 often `UNBOUNDED`).
  What to do: if the rows mean the same, write them alike or drop one; if their
  difference matters, make it larger than 1e-9 relative. A second solve with `--no-presolve` can expose such an answer
  but gives no better one: on the few wrong ones we know it ended `NUMERIC`, or was wrong as well.
- **An objective or a coefficient that is the small difference of huge terms.** Equations such as `x1 = 5 x0` link
  variables whose values reach 1e12 and more, and the costs of those variables cancel up to a remainder 2^-40
  (1e-12) or less of their size. For example: minimize `-320.00000000000085 x0 + 64 x1` with `x1 = 5 x0` and
  `x1 <= 43980465111040`, whose optimum -7.5 lies at `x0 = 8796093022208`; popso answers 0. Presolve's substitution
  of the equations can round such a remainder away. What to do: where you can, substitute such equations yourself
  and give the variable its net cost. `MILP_SUBST_EXACT=1` in the environment (off by default, for its cost in
  presolve time) keeps the remainders exact and gave the right answer on most of the wrong ones we know;
  `--no-presolve` helped on fewer of them.
- **Integer variables with coefficients of about 1e9 and more,** in a row whose side admits a whole value only up
  to a miss of a few millionths, for example `-9126805504 x0 >= -9126805503.999992` with `x0` binary: `x0 = 1`
  misses this row by 8e-6, more than the tolerance, but by only 1e-15 of its coefficient. popso can take such a
  value and answer `OPTIMAL` with an objective better than the true optimum. All such answers we know came with the line
  `WARNING: with its integer columns rounded the returned point misses ...`, and `MILP_ANSWER_EXACT=2` turned each into
  `NUMERIC`. What to do: divide such a row by its coefficient, so that the tolerance applies to the variable, or round
  its side to the value you mean.
- **Continuous convex QPs with constraint sides of about 1e12.** On two real models of the Maros-Meszaros set,
  BOYD1 and BOYD2 (sides up to 3.75e12; of 270 continuous QPs we checked, only these two), popso up to v0.17.9
  answers `OPTIMAL` with the right objective, but at a solution that misses some constraints by more than the 1e-6
  tolerance (by up to 0.03): the QP solver measures its residual relative to the side, which at 1e12 allows far
  more than 1e-6. Since then the final check covers quadratic models too, and a solution that misses is moved onto the
  constraints: both models end `OPTIMAL` at a solution that meets them. Where no such solution is found close by, or its
  objective is not within the requested gap of the bound, popso answers `NUMERIC`, with a warning that names the worst
  row. What to do then: state such rows in larger units, for example every row whose side exceeds 1e6 divided by 1e6.
  That is a looser demand, not a more accurate solution: 1e-6 of the larger unit is 1 in the original one.
- **Nearly unbounded linear programs:** popso calls a linear program optimal when no reduced cost has the wrong
  sign by more than 1e-7. A model whose objective improves without limit, but by less than about
  1e-7 for each unit of the variable that moves most, passes that test with a finite solution. Before it answers,
  popso therefore looks for such a direction in exact arithmetic, and nearly always ends `UNBOUNDED` (up to v0.17.9
  mostly `OPTIMAL`, in v0.18.0 `NUMERIC`). In rare cases it still ends `NUMERIC`, where the solution at hand misses a
  constraint, or `OPTIMAL`, or, with integer variables, at a limit. If such small costs matter, multiply the objective
  by a constant, or use a larger unit for that variable. Neither always works.

## Repository layout

```
src/milp/      the solver: core/ io/ lp/ presolve/ cuts/ heuristics/ search/ solver/
include/       public C API header (popso.h)
src/api/       C API implementation (shared library popso)
python/        Python bindings (ctypes) and their tests
apps/          command-line front end
tests/         unit tests (own small harness, standard library only) and C API tests
benchmarks/    instance generators, reference results, benchmark runner (Python)
docs/          plots
```

## Thanks

Contributions from outside have made popso better:

- **[Clay Cantrell](https://github.com/claycantrell)**: a benchmark report on real scheduling models (issue 1) that
  showed where a feasible start was not used, and the two changes that came of it. A start that presolve's reductions
  cut off is repaired and becomes the first solution (pull request 2, v0.8.3), and the search stops at the root when a
  solution found earlier already meets the gap (pull request 3, v0.8.4).
- **[Seunghyun Kang](https://github.com/iswy1310)**: `popso_offer_solution` in C and `Model.offer_solution` in Python,
  which hand a solution found by other means to a running solve from another thread (pull request 5, v0.30.0).

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Marcin Polkowski.

## Contact

Questions, ideas or interesting models to try? Get in touch via
[marcinpolkowski.com](https://marcinpolkowski.com).
