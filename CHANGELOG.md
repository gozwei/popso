# Changelog

## v0.30.0 — 2027-01-01

popso can be used in more places now: as a solver of CVXPY and of PuLP, as an LP that stays loaded while bounds, costs,
rows and variables change (C interface), and with solutions that another program finds while it runs. The command's
default log is short. And eighteen defaults change. Three of them repair wrong answers on quadratic models, and six end
public models that v0.29.0 does not end within the same limits, or search them in fewer nodes. At 4 threads no clear
difference in time to v0.29.0 was measured on the MIPLIB 2017 benchmark set.

A program that reads the counters in the command's log has to ask for `--verbosity 2` now; the first entry says what
moved.

**The command's default log is short.** `popso model.mps` now prints what a user needs: the size of the model and its
size after presolve, the root LP, the cuts, the progress of the search, a restart from within the tree, a limit that was
reached, and the answer with its bound, gap, nodes, LP iterations, work and time; every warning and error stays. The
counters of the solver's parts, many of them named after internal switches, moved to `--verbosity 2`, which prints what
it printed before: every line of the old default log is in it. For the small example knapsack_small_1 the default log
has 12 lines instead of 35, and `--verbosity 2` has about 180. The search does not change.

- **A program that reads counters from the default log has to ask for `--verbosity 2`.** Every earlier version knows that
  option too, and prints its whole default log with it. The lines `Status:`, `Objective:`, `Bound:`, `Gap:`, `Nodes:`,
  `LP iterations:`, `Work:` and `Time:` are where they were.
- Where these notes or older ones say that the log has a line for a feature, that line is now printed with
  `--verbosity 2`, unless it is a warning or about a starting or offered solution.
- The library is still silent by default. With its parameter `verbosity` at 1 it prints the short log as well.

**popso as a solver of CVXPY.** The Python package has an adapter for CVXPY 1.7 or later: after
`from popso.cvxpy_solver import POPSO`, `problem.solve(solver=POPSO())` solves a CVXPY problem with popso. It takes linear
problems and problems with second-order cones, both also with integer and boolean variables, and popso's parameters as
options. Without integer variables the constraints get their dual values, with CVXPY's signs. CVXPY and numpy are needed
only by this module. Not covered: exponential, power and semidefinite cones, warm starts, and quadratic objectives as
they are (CVXPY turns them into cones). CVXPY's own solver tests for linear, quadratic and second-order cone problems run
on it in the public CI, with CVXPY 1.10.0: 25 of 28 pass, and `tests/cvxpy/cvxpy_suite.py` says why the other three do
not.

**The header `popso.h` on dual values.** It said that models with convex quadratic constraints have none. Continuous
ones do since v0.10.0, as the README says; the header, `Result`'s documentation and the error messages now say so. The
README and the header also say what a cone's constraint reports at the apex.

**A solution found by other means can be handed to a running solve.** `popso_offer_solution(m, x, num_vars)` in C and
`Model.offer_solution(values)` in Python take a solution from any thread, for example from a heuristic of your own that
runs beside the solve. If it is better than the search's own, it becomes the incumbent, and the solve returns nothing
worse. Offered between two solves, it goes to the next one. The function was contributed by Seunghyun Kang (pull request
5).

- A solution that violates the model by more than 1e-6 or has the wrong number of values is refused with an error.
- It has no effect on a solve with the deterministic parameter.
- It is refused for models with quadratic terms, several objectives, SOS or indicator constraints or semi-continuous
  variables.
- It must not be called while another thread changes the model.

**A loaded LP in the C interface.** Some programs solve nearly the same LP many times, such as a decomposition, column
generation or a rolling plan. `popso_solve` starts afresh every time. Now `popso_lp_create` loads the LP relaxation of a
model once, and `popso_lp_solve` goes on from the last basis after each change. `include/popso.h` describes the functions
in its last section.

- Bounds and costs can change, and rows and variables can be added and deleted. The coefficients of the rows and variables
  that are there cannot change. A new variable is not in the basis, so column generation goes on from the last solution.
  If a deleted variable was in the basis, a row takes its place there.
- An optimal LP comes with its objective, solution, dual values and reduced costs. An infeasible LP comes with a ray that
  proves it, except where a variable's or a row's own bounds contradict each other. An unbounded LP comes with a feasible
  point and a direction without end. Every ray is checked on the LP itself before it is returned, and a direction without
  end is also confirmed in exact arithmetic, unless it is too large for that. The basis can be read, stored and set.
- Speed, on two LPs of a small power system's week (`benchmarks/tools/lp_resolve.py`, one thread, the fastest of three
  runs, Apple M4, HiGHS 1.15.1), in seconds a re-solve after new plant capacities / after a new demand: with 7,026 rows
  0.014 / 0.018 (`popso_solve` 0.063 / 0.061, HiGHS 0.017 / 0.022), with 35,130 rows 0.13 / 0.34 (`popso_solve` 1.19 /
  1.16, HiGHS 0.15 / 0.33). There is no presolve, so the first solve can take longer than `popso_solve`: 1.6 seconds
  instead of 1.3 on the larger LP (HiGHS 1.0).
- A loaded LP runs in the calling thread. Several can be used at the same time, each in its own thread.

`popso_solve` and the search do not change. The Python package does not have the loaded LP yet.

**Eighteen more defaults change.** They build on those of v0.29.0: four of them are the next value of a switch whose value
before it is the default there, and four more were opt-in there, two of them with a lower value. Three repair wrong
answers on quadratic models, six solve models that were not solved before or make their search shorter, and the others
act on limits, on repeatability or on the work of single steps. No speed is claimed. Each was measured on against off,
on development versions after v0.27.0. Unless a line says otherwise, the MIPLIB 2017 models ran with 4 threads,
`--deterministic`, seeds 1 to 3, a work limit of 2e11 and 3 GB of memory. The models named as solved are the ones that
the changes were found and built on. What a change costs is named with it.

Four more were tried together with these and stay off, each with its reason in its own entry below:
`MILP_LOT_BOUNDS=3` (one answer too good by more than rounding allows), `MILP_PRESOLVE_DEADLINE=2` (up to 1.5 times the
work on three models), `MILP_LP_REFINE_SKIP=1` (more memory on large models) and `MILP_MIR_NODE_YIELD=1` (more work in
all on the models where it acts).

**A quadratic form that misses convexity by very little is no longer taken as convex either.** The change that v0.29.0
made (`MILP_NEAR_CONVEX=1`) still counts a form as convex if it misses convexity by less than 1e-10 of its diagonal.
Where the variables can be very large that is a wrong answer too: minimizing `y - x` over variables up to 1,000,000 with
`x^2 - 2.0000000001 x y + y^2 <= 4` ended OPTIMAL at -2, and the optimum is -10.198. Now these forms are treated like
the others that are not convex. `MILP_NEAR_CONVEX=2` is now the default; `1` gives the old behaviour.

- Of 240 new small models made for this, the old value answers 117 wrong with one thread and 116 with four, and the new
  one none. The right answers rise from 99 to 223 with one thread and from 100 to 227 with four.
- The cost: the models take longer. 15 that the old value answers right with one thread, and 12 with four, now end at
  the limit of 20 s with a valid bound and without a proof. On 150 convex models whose form is singular or almost, and
  on the 400 that v0.29.0's notes name, no right proof is lost.
- Two cases are not covered. Where 474 or more variables are connected by products, a miss below 1e-10 is still not
  seen. And in a continuous model with linear constraints whose variables have no upper bounds, an unbounded objective
  of this kind can still end OPTIMAL, with a warning that the bound is that of a changed objective.
- One public model loses its proof. In the file of QPLIB_2881 numbers such as 16/3 are rounded to 5.333333333, and so 700
  of its 720 quadratic constraints, as they are written, miss convexity by 3e-11 of their largest eigenvalue. With the
  value `1` popso takes them for convex and proves the optimum of 0.0309 in less than a second. Now it finds the same
  solution and ends at the limit with a bound of 1333 (30 s with 4 threads on seeds 1, 2 and 3). `MILP_NEAR_CONVEX=1`
  brings the proof back, for models that are known to be convex.

**A wrong answer on a quadratic constraint that is almost a second-order cone is repaired.** popso could answer OPTIMAL
with a value that is not the optimum, or INFEASIBLE for a model that has solutions, where a constraint is a cone shifted
far from zero plus a small constant. `x^2 <= (t - 1000000)^2 + 1`, written out, has the constant 1000000000001 on its
right side. Without the last 1 it is a cone, with it the constraint is not convex. popso dropped such a remainder up to
1e-12 of the right side, here the whole 1, and so cut off solutions: a model in integers with this constraint ended
OPTIMAL 1, and the optimum is 3. It takes a right side of about 1e12 to lose a 1, and of 1e9 to lose 0.001. v0.12.1 and
v0.27.0 to v0.29.0 have this fault, and so do the versions between that were tried. Now the remainder must also be
within the rounding error of the constraint's own numbers to be dropped (0.004 in the example); with a larger one the
model is solved as a nonconvex one. popso never drops a remainder now that it kept before. `MILP_CONE_REST=1` is now the
default (opt-in in v0.29.0); `0` gives the old behaviour.

- Of 200 small integer models constructed around this fault 31 got a wrong answer (30 OPTIMAL, one INFEASIBLE). Now all
  200 answers are right.
- Of 100 models whose shifts cancel each other, with a shift of 1e8, two are still answered wrong, as before.
- In the 608 models of the QPLIB and CBLIB test sets the same constraints are taken for cones as before.

**No answer on a quadratic model is worse than a point that popso holds.** On a quadratic model popso could end OPTIMAL
at a worse value than that of its own starting point, which the search had put aside because it missed one of the
search's approximations of the objective. This was seen where the objective is almost convex. Now popso compares the
answer with that point and with a start given by the user. If the point holds on the whole model and is better by more
than the requested gap, the solve ends NUMERIC with the point as its solution, and a bound that it contradicts is
withdrawn. `MILP_START_BEATS=1` is now the default; `0` gives the old behaviour.

- It was built on six constructed models with two integer variables and an objective that misses convexity by 1e-12 to
  1e-10. On one of them popso answered OPTIMAL with -5.49992, and the optimum is -8.00000. With this change alone the
  six end NUMERIC with the right point, at 1 and 4 threads, with and without `--deterministic`. With
  `MILP_NEAR_CONVEX=2`, above, the search itself finds their optimum, so this is a net for what is left.
- On the 81 constructed models of that family, with `MILP_NEAR_CONVEX=1`, 33 answers are wrong with the change and 40
  without, and no right answer is lost. It does not repair a proof: where popso holds no better point a wrong answer
  stays.
- A point that misses a constraint or bound by more than 1e-9 changes nothing: its better value may come from the
  tolerance. Linear models and models with several objectives are not looked at.

**UNBOUNDED is proven again where two factors of a product grow together.** Since an UNBOUNDED answer on a model with
products of variables needs a proof (`MILP_QUAD_RAY_PRODUCT=1`, v0.29.0), popso could lose a right one: it did not find
the proof where the objective falls only if both factors of a product move. Now it looks for such directions too.
`MILP_QUAD_RAY_PRODUCT=2` is now the default (opt-in in v0.29.0); `1` gives the old behaviour.

- Of 60 small models constructed to be unbounded only this way or to look so, the old value loses 27 of the 40 right
  UNBOUNDED answers and the new one none, and none of the 20 with an optimum ends UNBOUNDED. In two further sets of
  models of this kind, 28 and 50, all end UNBOUNDED now.
- What can still be lost, with NUMERIC in place of a right UNBOUNDED, is a model that is unbounded only through a
  product set equal to a variable that is itself in the objective, or only through products that act against each other
  in one constraint. v0.29.0's notes have examples.

**`--deterministic` repeats where two parts of the search find a model unbounded at the same time.** With several
threads the deterministic mode works in rounds, and a round's results are put together in a fixed order. A finding that
the model is unbounded did not keep to it: it stopped the other threads of its round at once, wherever they were, and
where two were found in one round the one written last was kept. So the numbers of nodes and LP iterations could differ
from run to run on such models, in every version since v0.5.0. In v0.29.0 the answer could differ too, UNBOUNDED in one
run and none in the next, because the proof that it asks for (`MILP_QUAD_RAY_SWITCHED`, `MILP_QUAD_RAY_PRODUCT`) starts
from the point that was kept. Now the round is finished, and the first finding in the fixed order is kept. It concerns
`--deterministic` with several threads only. `MILP_DET_CLAIM_ORDER=1` is now the default; `0` gives the old behaviour.

- On the ten unbounded ones of the 80 small models in v0.29.0's notes whose constraints are switched by binaries, 20
  runs each with 4 threads and one seed, 9 had between 2 and 7 different outcomes (status, objective, nodes, LP
  iterations, work), and 5 ended without an answer in some of the runs. Now each has one outcome in all 20 runs,
  UNBOUNDED.
- On all 80, two runs of each with 4 threads, every answer is right in both, with `MILP_QUAD_RAY_PRODUCT` at `1` and at
  `2`.

**An odd/even check before the search.** Some models have no solution because an even number would have to equal an odd
one: added up, a few of their equations over integer variables have even coefficients only and an odd right-hand side.
With fractional values these equations hold, so the search had to go through the cases one by one. Now presolve looks
for such equations first and answers INFEASIBLE when it finds them. It also uses constraints that counting shows to be
tight. If 9 teams are to meet each other once in 8 rounds, the 36 matches need all 72 places that 9 teams have in 8
rounds. So every team has to play in every round, and that is impossible with an odd number of teams. The model only
says that a team plays *at most* once a round, so popso adds up what such constraints offer and what the others need. If
the two are equal, all of them must hold with equality, and the check may use them as equations. `MILP_PARITY_INFEAS=2`
is now the default; `1` (opt-in in v0.29.0) is the check without the counting, and `0` gives the old behaviour.

- ponderthis0517-inf (MIPLIB 2017, 975 variables) is answered INFEASIBLE before the search, with seeds 1, 2 and 3.
  Without the counting it is not solved after 1.4 million nodes. mipcc27-06, -07, -08 and -38 of the 2027 MIP
  competition's infeasible models (183 to 665 variables) end in presolve too. Without the check the first three are not
  proven on seeds 1 to 3 (a work limit of 2e10), and mipcc27-38 takes 1,490 nodes on seed 1.
- The check uses only equations whose variables are all integer and whose numbers are all whole and below 2^53, and it
  adds the equations up once more, exactly, before it answers. It does not use the variables' bounds. The constraints
  counted have integer variables with whole lower bounds, and whole coefficients of one sign, all at most 2^31. If the
  offer is larger than the need by a single unit, nothing follows and the search is as before.
- It runs at most once per solve, on linear models without semi-continuous or semi-integer variables, indicators or SOS.
  It does not run where popso answers without presolve, or where it first rebuilds the model or adds constraints of its
  own to it, as it does on many fixed-charge networks (it adds constraints to 18 of the 290 public models tried).
- The cost: it reads the constraints a few times more, which on very short solves is a noticeable part of the work (14 %
  on enlight_hard), and 0.2 % over all models tried. On 5 of the 290, with thousands of linked equations, it gives up at
  a work limit and the solve goes on as before.

**Infeasible because of too many equal parts.** Take a plan for 130 persons who are all alike. The first and the last
period of a day together ask for 131 of them, and nobody can work in both. So there is no plan, but ordinary cutting
planes do not show it: each of them restricts one person, and the relaxation gives the same work to another. Now popso
looks at this before the first relaxation, if the model has symmetries and no solution is known yet. It solves a small
relaxation in which all variables that the symmetries exchange are added up, and it cuts that one off with constraints
that hold for the sums. If nothing is left, popso checks the proof on the constraints of the whole model. It answers
INFEASIBLE only if the proof leaves more room than the feasibility tolerance is worth on all of them together. Otherwise
the search is the one without the change. `MILP_ORBIT_PROOF=1` is now the default; `0` gives the old behaviour.

- neos-3988577-wolgan (MIPLIB 2017) is such a plan. It is answered INFEASIBLE before the search with seeds 1, 2 and 3,
  with a work of 1.4e9. Without the change it is not solved after 956 to 1,185 nodes.
- It is the only public model known that this ends: none of 448 others is.
- The cost is lost wherever there is no such proof. Where the look for symmetries stopped at its limit, it is made once
  more with up to ten times as much work. Over 38 solved models, most of them chosen because the change does something
  there, the work grows by 0.3 %. Three of them are much slower: neos-5041756-cobark, which is unbounded and ends at
  once, takes 15 times the work (0.14e9 instead of 0.01e9), neos-3148108-pahi 1.7 times and neos-780889 1.4 times.
- It runs where the symmetries leave at most half as many groups of variables as there are variables. It does not run
  with `--symmetry off`, on quadratic models, after a restart, and in the smaller problems of the heuristics. Work was
  counted, not time.

**Equal items are put in order along the longest axis, also in models with an objective.** Where a model places equal
items, such as boxes in a container, every placement exists many times over, once for each way to swap the items. popso
can add constraints that allow one order of the items only, but did so only in models without an objective. Now it also
does so in models with an objective, for variables that are positions: any two of them are kept apart by a constraint
with a binary variable that says which one comes first. It starts with the axis that has the widest range. Models
without an objective are solved as before. The log has a line with the numbers where it acts. `MILP_SST_CONT=2` is now
the default; `-1` gives the old behaviour, and `0` adds no such constraints to any model.

- pigeon-13 and pigeon-20 (MIPLIB 2017, optima -12000 and -19000) are solved on all three seeds, and on none without it.
  pigeon-08 takes 1,149 to 1,761 nodes instead of 147,787 to 171,449. These are the models that it was built on.
- It can cost good solutions. Two more models on which it acts are solved neither with it nor without it. On
  graphdraw-opmanager the best solution at the work limit is 13% better with it on one seed, and 6% and 13% worse on the
  two others. On ns1849932, where all runs stop at the memory limit, a solution was found on one of the first three
  seeds without it and on none with it; on six more seeds neither finds one.
- On ten other models, where it does not act, the search is the same. Presolve takes up to 0.005% more work there, for
  its check whether the change could act.

**The questions about a standing bound end where they get no answers.** With `MILP_LEVEL_CLIMB=1`, the default of
v0.29.0, popso asks whether there is a solution with the value of a bound that stands still. It asks in rounds, each
with twice the budget of the one before, and goes on as long as the search itself has cost as much: up to half of all
work, also where nothing comes of it. Now popso asks no more once more rounds have ended without a result (no value
ruled out, no solution found) than with one. So a first round without a result is also the last, and every round with
one lets one without pass. `MILP_LEVEL_CLIMB=2` is now the default; `1` goes on as described, and `0` asks no such
questions.

- In runs from before fifteen of v0.29.0's defaults changed (20 models, 32 runs), 24 runs are solved with the value 0,
  25 with 1 and 27 with 2. mrcpspj30-53-3i is solved with all three seeds, as with the value 1, and l2p12,
  nexp-150-20-8-5 and piperout-27 keep what the value 1 gains there. No run that is solved with the value 0 is lost.
- supportcase34 and neos-3118745-obra, which the value 1 no longer solves with seed 3, are solved with all three seeds,
  with 1.03 to 1.05 and 1.00 times the work of the value 0.
- The known costs: neos-3118745-obra also loses what the value 1 gains with seeds 1 and 2 (0.18 and 0.08 times the work
  of the value 0), since its first round has no result there and a later one does. And one round alone can be expensive:
  at the limit nursesched-medium04 still has a solution of 545 and 551 (seeds 1 and 2) instead of 434 and 384 with the
  value 0, neos-1601936 12 instead of 4.
- The rule was chosen after looking at runs of these same models, so the numbers say little about others.

**The search starts afresh where the root's cuts gave nothing.** While popso adds cuts at the root, it tries out
variables, and what it learns there helps to build cuts in the whole search. In some models without an objective this
does harm: none of the root's cuts is of use and all are removed again, and then at every node what was learned fills
the few places for cuts with others of the same kind. Now popso forgets it there, together with the removed cuts, if the
model has no objective and no cut of the root has stayed. The log says where. The smaller problems of the heuristics are
searched as before. `MILP_FLAT_ROOT=1` is now the default; `0` gives the old behaviour.

- mipcc27-01 and mipcc27-03 of the 2027 MIP competition's infeasible models are proven on all three of the seeds 7 to 9,
  which were not used while it was built, and on none without it (a work limit of 2e10). On seeds 1 to 3 the first is
  proven on all three and the second on one. mipcc27-02, a model of the same family, is not proven on seeds 7 to 9.
- On 57 models without an objective or from that competition (seeds 7 to 9) no proof and no solution is lost. The work
  is 0.914 times as much over the runs with a work of 1e9 or more, and 0.983 over the shorter ones. Three models take
  more than 5% more, all of them short: mipcc27-47, -48 and -49.

**A solution that misses a long constraint by presolve's rounding is repaired in the smaller model.** popso searches the
model that presolve leaves and checks each solution found there in your model. Along a very long constraint the rounding
of presolve's steps can add up to more than the tolerance of 1e-6: in neos-5018451-chiese (MIPLIB 2017), now that
presolve removes its free variables (`MILP_FREE_COLS=3`, v0.29.0), the solutions miss one with 264,247 variables by
about 6.5e-6. popso then solved an LP over the whole original model for each of them, which takes minutes there. Now the
constraints that a solution misses, at most eight, are first added to the LP of the smaller model, up to three times. A
solution counts only if every linear constraint of your model holds within 1e-6, summed without rounding error; if none
does, the LP over the original model follows as before. `MILP_REPAIR_ROWS=3` is now the default (`k`: up to k times);
`0` gives the old behaviour.

- neos-5018451-chiese is solved on seeds 1 to 3. Without the change each run ends at its work limit after more than 20
  minutes, still at the first node, with a solution 25 % off. It is the only model known that this solves.
- On 18 other models (with `MILP_FREE_COLS=0`) no status, solution value, bound or node count changes. The cost is the
  sums: 2.3 % more work on drayage-100-23, a short run, and 0.01 % more over the 15 of them that are solved.
- Of 74,000 small constructed models with free variables and very large coefficients, 69 that ended without an answer
  (NUMERIC) are solved. No right answer is lost and none becomes wrong.

**The check of a solution on the model before presolve stops at the work limit.** popso checks a solution that it finds
on the model as it was before presolve, and solves up to three linear programs where the solution needs a repair there.
These did not look at the limit that `--work-limit` sets for `--deterministic` runs, and on a large model one check can
take minutes. Now they get what is left of the limit. A solution whose check is stopped there is not used, since nothing
is known about it; the log counts these, and the run ends at the limit with the best solution that passed. After the
search, where a solution still has to be brought back to the original model, these linear programs get 1% of the limit
more (at least 1e9 units, at most 1e10), so that a run does not lose its only solution at the last step. A solve that
ends before its limit is the same as before. `MILP_ORIG_LP_WORK=1` is now the default; `0` gives the old behaviour.

- The cost: a run can end without a solution that it would have confirmed past the limit. neos-5018451-chiese (MIPLIB
  2017) ended at 11.6 times its limit, with a solution 25 % off; with this change alone it ends at the limit without
  one. With `MILP_REPAIR_ROWS=3`, above, whose linear programs stop at the work limit too, it is solved to the optimum
  with seeds 1 to 3, at 3% to 4% of the limit.
- 18 other models (one seed, from before fifteen of v0.29.0's defaults changed) have the same answer, nodes and work.
- With several threads, each can use all that was left of the limit when its round of the search began. Where several
  have a long check in the same round, a run can still end well above the limit.
- The checks of solutions of models with quadratic terms are not covered.

**Quadratic constraints far from the origin, giving up sooner on very long rows.** This makes the third cost that
v0.29.0's notes name with `MILP_OA_SIDE_EXACT=2` smaller. popso has a second method for convex quadratic constraints,
which it does not use where a constraint with products of its variables has more than about 2,080 columns; then only the
linear approximations are left. Now each series of them stops once it has taken as much work as a proof is allowed, a
limit that grows with the number of entries of the constraints. `MILP_OA_SIDE_EXACT=3` is now the default; `2` gives the
old behaviour.

- On a Mac 24 constructed models without a solution, eight each over 4,097, 8,193 and 16,385 columns, end in 0.4 to 2
  seconds with up to 0.6 GB (six of them with more than 0.3 GB), still without an answer. Before, the fastest took 4
  seconds, eight were not done after 30, and they took up to 1.7 GB.
- On 3,132 small constructed models no right answer is lost.
- The limit holds for each series, not for the whole search: a model with integer variables, where one series follows
  another, can still run to its time limit, as two such models over 4,097 columns with 20 binaries do.

**The first heuristic on nonconvex quadratic models counts its work.** Before the search on a model with products of
variables, popso looks for a solution by fixing some of the variables and solving what is left, again and again, for at
most a fifth of the time limit. With `--deterministic` this had two faults. Most of the work of the interior-point
method in it was not counted, so a run could take much longer than its `--work-limit` says. And because the heuristic
stopped by the clock, two equal runs could do different work. Now this work is counted, and in runs with
`--deterministic` the heuristic gets a share of the work instead of the time: a fifth of what is left of the work limit,
or 1.2e10 if there is none. Without `--deterministic` only the count changes. `MILP_QUAD_FIX_WORK=3` is now the default;
with `2` (opt-in in v0.29.0, as `1`) each step of the heuristic gets a fixed part of the share, `1` only counts, and `0`
gives the old behaviour.

- On QPLIB_10035 and QPLIB_10036 (`--deterministic`, a work limit of 2e10, on machines with other jobs) runs took 28 to
  53 seconds, and equal runs did different work. Now they take 11 to 14 seconds, and three runs of each do the same
  work.
- On 210 nonconvex QPLIB models with the same limits and 300 seconds 8 that had no solution get one and none loses its
  own; of the 81 other solutions one is better (QPLIB_3697), the rest are the same. No proven answer changes. These
  numbers were measured with `MILP_OA_SIDE_EXACT=1`.
- The cost: one long step can use the whole share, and the heuristic then ends without a solution, as on 8 of the 210.
  It can go over its share, by up to 1.7e9 on these models, and with a short time limit and no work limit it can take
  the whole run. The search after it can still go over the work limit.

**Dual values of a linear program without solving it a second time.** popso solves an LP after presolve, and then has to
find dual values and a basis for the LP as you gave it. It started that from the solution's values alone, and where many
constraints are tight at once that says little about the basis: the second step could take many times the simplex
iterations of the first. Now it starts from the optimal basis of the presolved LP. `MILP_DUALS_BASIS=1` is now the
default; `0` gives the old behaviour. Simplex iterations for the LP itself, which stay the same, and for its dual values
before and now:

| MIPLIB 2017 model, integers relaxed | the LP | dual values, before | dual values, now |
|---|---|---|---|
| neos-827175 | 4,870 | 63,994 | 262 |
| rmatr200-p5 | 12,995 | 59,612 | 0 |
| unitcal_7 | 15,379 | 151,192 | 1 |

- Over 71 such LPs the iterations for the dual values fall from 471,313 to 19,893. Status and objective are the same on
  all of them, and all dual values hold on the LP as given, checked in higher precision. Where an LP has several optimal
  dual solutions, you can get another one than before.
- Three of the 71 take more iterations for the dual values: mipcc27-17 2,655 instead of 1,607 (with the LP itself 4,110
  instead of 3,062), snp-02-004-104 8,939 instead of 8,802 and mcsched 62 instead of 50, both under 1% of the whole.
  What is left is mostly variables that presolve fixed.
- It does nothing for the dual values of a model with integer variables, for quadratic models, and where presolve merged
  constraints or the search was restarted.

**A check at the end of every linear program made cheaper.** When a linear program is solved, popso looks once more for
reduced costs of the wrong sign. Now it goes through the variables in blocks of 128. The search, the work count and the
answers are the same. In deterministic runs (1 thread, seed 1) on 113 MIPLIB 2017 models popso executes 0.4% fewer
instructions; no times were measured. `MILP_LP_DUALCOUNT_BLOCK=1` is now the default; `0` gives the old behaviour.

**Reduced costs recomputed over fewer rows.** The simplex method recomputes the reduced costs of all columns from the
duals of the rows at intervals. Most of these duals are often zero. Now popso goes through the rows with a nonzero dual
instead of through every column, where those rows hold less than half of the matrix. The numbers are the same, and so is
the search. `MILP_LP_DUALS_BY_ROW=1` is now the default (opt-in in v0.29.0); `0` gives the old behaviour, and `2`
computes both ways and aborts at the first difference, for tests.

**Presolve no longer drops a constraint `x + y <= 1` without a replacement.** Presolve replaces constraints that allow
at most one of two binary variables by fewer constraints over more of them. When only one such constraint was left to
replace, it was removed and nothing put in its place. The search could then end with a solution that violates it; popso
checks every solution against the original model, refused this one, and solved the model a second time without presolve.
Now such a constraint stays. No wrong answer is known from this, only the lost time, and that on small constructed
models: in 5-second runs of the 240 models of the MIPLIB 2017 benchmark set 17 lost such constraints, 16 of them only in
the smaller problems popso solves on the way, and none was solved twice because of it. `MILP_CLIQUE_MERGE_KEEP=1` is now
the default; `0` gives the old behaviour. The log at `--verbosity 2` says how many constraints were kept this way.

**Speed at 4 threads: no clear difference to v0.29.0.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to
3, 120 s, 4 threads, a gap of 1e-6, the same machine, Linux x86-64 on an AMD EPYC 4465P, `--mem-limit 8192`) the time
against v0.29.0 is 0.985 [0.957, 1.005] (90% interval; shifted geometric means 27.5 s and 28.0 s). The interval contains
1, so these runs do not show that popso got faster. 363 of 720 runs are solved against 362 (121 on each seed against
120, 120 and 122), none is answered wrong and none crashed. The versions were not compared at 8 threads.

- neos-3988577-wolgan, which has no solution, ends INFEASIBLE in 2.5 to 3.1 s on each seed (`MILP_ORBIT_PROOF`). v0.29.0
  ends at the limit of 120 s without an answer. The change was built on this model.
- Without it the time is 0.999 [0.990, 1.007], with 360 of 717 runs solved against 362. It was picked out after the
  result was known.
- On the 201 models on which the deterministic runs show none of the eighteen changes at work, and the same number of
  nodes, the time is 1.002 [0.993, 1.011], and 326 of 603 runs are solved against 327.
- Seven runs are gained: neos-3988577-wolgan on each seed, glass4 on two, and blp-ic98 and brazil3 on one each. Six are
  lost: neos-3216931-puriri on two seeds, and brazil3, rocI-4-11, tbfp-network and triptim1 on one each. But for
  neos-3988577-wolgan this is within chance: a search with several threads does not repeat exactly.

**Deterministic runs: 377 of 720 runs solved against v0.29.0's 374.** On the 240 models of the MIPLIB 2017 benchmark set
(`--deterministic`, seeds 1 to 3, 2 threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and
no run is lost. The three new runs are neos-3988577-wolgan, on each seed (`MILP_ORBIT_PROOF`); it is the one model of
the 240 that the items above name as newly solved. The 374 runs that both versions solve take the same work in all
(0.9999 times v0.29.0's), and on most models the search is the same to the node.

- More work on a seed: enlight_hard 1.18 times on each and neos-1354092 1.06 to 1.07 times, both very short solves in
  which the odd/even check (`MILP_PARITY_INFEAS`) is a noticeable part, and mzzv42z 1.05, 1.01 and 0.94 times.
- Less work: fhnw-binpack4-4 0.49, 0.84 and 0.60 times and neos-631710 0.84 times on one seed (`MILP_FLAT_ROOT` acts on
  both).
- At the work limit fast0507 has a solution of 175 instead of 176 on one seed. No other solution is better or worse.

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test),
one thread each, no answer is wrong, and one proof is lost: QPLIB_2881, by `MILP_NEAR_CONVEX`, as its item says. Eleven
others end differently, all within a limit on the nodes, the work or the time. Three have a solution at the limit where
v0.29.0 has none (QPLIB_3513, QPLIB_3620 and QPLIB_3872), QPLIB_8777 has none where v0.29.0 has one
(`MILP_QUAD_FIX_WORK`), and QPLIB_3734 has a worse one. QPLIB_3794, QPLIB_3840, QPLIB_3856 and QPLIB_3863 reach the
limit of 50 nodes, where v0.29.0 stops at the work limit in the root, and QPLIB_3177 stops at the work limit after 178
nodes instead of at 200. QPLIB_2635 is solved as before. These models were not timed.

**Opt-in: models with lot sizes.** In some planning models an integer quantity `x` is limited by an integer number of
lots `z`, as in `x <= 50 z`. With `MILP_LOT_BOUNDS=3` popso changes two things. In its mixed-integer rounding cuts it
replaces such a quantity by its limit in lots where the LP solution has it at that limit, as it already does for
continuous variables. This happens only in models where at least a tenth of the integer variables are such quantities,
and the log then has a line with their number. And when popso tries branches on sums of integer variables at the root
(level `3` of `MILP_SUM_COLS`, in the default since v0.28.0), it goes on past the limit on the effort as long as every
sum tried was better than the best single variable, up to 40 sums. `1` is only the first change, `2` only the second.
Off by default, because of the first item below.

- With the switch popso can answer too good a value. On one small constructed model with terms of 7e11, on Linux, it ends
  OPTIMAL at a value 1.4e-6 better than the optimum, more than the 1e-6 that popso allows for rounding; without the switch
  the value is right. On another one, with terms of 6e11, the same value ends NUMERIC and not OPTIMAL.
- neos-5051588-culgoa (MIPLIB 2017, optimum 134.5), the model that both were built on, is solved on seeds 1 to 3 with
  about a ninth of the work limit, and on none without the switch. These are deterministic runs of a development version
  after v0.27.0 (4 threads, a work limit of 2e11), with `MILP_LIFT_SYM=3`, `MILP_MPS_BV_KEEP=1`,
  `MILP_PRESOLVE_DEADLINE=1` and `MILP_START_CHECK=1` set both times. No times were compared.
- Of 19 other MIPLIB 2017 models run the same way (seed 1; three of them with a work limit of 2e10) it acts on one:
  mappingmesh3x3mpeg2i is solved with it and without it, with 6% more nodes and 7% less work. The other 18 runs are the
  same to the node.

**Opt-in: more steps of presolve stop at the time limit.** `MILP_PRESOLVE_DEADLINE=2` does what `1` does, and these steps
look at the limit while they work too:

- probing (fixing a yes/no variable both ways to see what follows) and the lengthening of "at most one of these"
  constraints. What they have found by then is kept; a test that was cut short counts for nothing;
- the search for groups of variables that can be added up (`MILP_FOLD_INT`). Stopped, it changes nothing;
- the search for symmetry after presolve. Stopped, it adds no constraints and fixes nothing.

No further step of presolve starts once the limit has passed. When the added-up variables have to be separated again after
the search, this value allows less extra time under a time limit below 40 seconds: at least 0.75 seconds, not 2. A
solution whose separation needs longer than that is lost, and the solve goes on without the step. The work of these steps
is counted more fully than before, so a run that ends at a work limit can end a few nodes earlier. Reading the model, the
other work after presolve and the first LP can still pass the limit on large models, and so can presolve itself in
deterministic mode, where it goes by the work and not by the clock. Off by default, because of its work count: in
deterministic runs (4 threads) it takes 1.5 times the work on mzzv42z, 1.4 times on neos-3148108-pahi and 1.25 times on a
model of the 2027 competition, with the same answers.

**Opt-in: a check at the end of every linear program left out where it cannot matter.** When a linear program is solved,
popso checks the values once more with a residual of twice the usual precision, and corrects them if the objective is
off. With `MILP_LP_REFINE_SKIP=1` it does this only where an estimate from numbers it already has allows a correction at
all; with `2` it computes every check and stops the program if the estimate was wrong once. The search, the work count
and the answers are the same. In deterministic runs of a development version (1 thread, seed 1) on 113 MIPLIB 2017 models
popso executes 1.0% fewer instructions; no times were measured. The log at `--verbosity 2` counts the checks left out.
It is off by default because of its memory: it keeps two numbers for each constraint in every linear program that popso
holds. On snp-02-004-104, with 4 threads, that is about 20 MB of 2,850, and with a memory limit of 3 GB 10 of 16 runs
ended at the limit that end with the optimum without it.

**Opt-in: fewer attempts at rounding cuts where they find nothing.** At the nodes of the search popso tries to build
mixed-integer rounding cuts from sums of constraints. On some models this takes a large part of the time and no cut
comes of it. With `MILP_MIR_NODE_YIELD=1` it pauses: after three rounds of cuts in a row that gave none that was used it
leaves out two rounds, and twice as many after each further one, up to 64.

- On ten models chosen because these attempts were dear there, popso executes 0.852 times as many instructions, and the
  same 28 of 30 runs are solved. The work count hardly shows it (0.948), since it charges little for these attempts.
- On ten other models whose search it changes, the same 27 of 30 runs are solved with 0.976 times the instructions;
  without ns1830653 it is 1.002, so no gain is shown there. Single runs can get worse: neos5 takes 1.27 times and
  mik-250-20-75-4 1.20 times the instructions on one seed each.
- It is off by default because of the searches that it makes longer. In deterministic runs of this release's defaults with
  it on, on 240 MIPLIB 2017 models (2 threads, seeds 1 to 3, a work limit of 2e11), the 113 runs solved with and without
  these defaults in which it acts take 1.0% more work, which is 0.5% of the work of all runs. The four runs that were
  solved before and no longer were are runs in which it acts: net12 on two seeds, gen-ip054 and mushroom-best on one each.
  The work count does not contain the instructions that it saves.

**Opt-in: two steps of the cut generation look before they sort.** popso tries many knapsack cover cuts, and most trials end
without a cut. With `MILP_CUT_JUDGE=1` a trial looks first whether all items of the knapsack fit into it, or all that the LP
solution uses, and otherwise sorts only as many items as the cover needs. The step that cleans a new cut no longer sorts its
columns either. With `2` popso computes both the old and the new way and stops the program at the first difference. The cuts,
the search, the work count and the answers are the same. In deterministic runs of a development version (4 threads, seed 1) on
112 MIPLIB 2017 models popso executes 0.9% fewer instructions in all, and 0.4% fewer without ic97_potential, the model that
gains most (12%); no times were measured. It is off by default.

**Opt-in: a heuristic at the root checks its fixings once, not after every step.** While popso has no feasible point, one
of its first heuristics fixes most integer variables at values of the LP solution, group by group, and solves the small
model that is left. After every group it ran presolve on a copy of the whole model, only to see whether the fixings
contradict each other. With `MILP_LP_RENS_LATE=1` it fixes all groups first and judges the result once, where it can with
the presolve that the small model gets anyway. Only if the fixings contradict each other are they chosen again with the
checks. In deterministic runs of a development version (4 threads, seeds 1 to 3) on the 16 MIPLIB 2017 models where this
step runs and the search ends, popso executes 5.7% fewer instructions on average, and 2.1% fewer without neos-1122047, the
model that gains most (46%); no times were measured. The same runs are solved with the same number of nodes, and none of
them takes more than 0.7% more instructions. Under a work limit the search can differ where fixings are chosen again, since
the repeated step counts as work. The log at `--verbosity 2` counts the checks. It is off by default.

**Opt-in: the dual of a cone constraint is 0 where the cone shrinks to its tip.** For a continuous model with constraints
like `x^2 + y^2 <= t^2` popso also gives each constraint's dual value. At an optimum where all variables of such a cone
are 0, its tip, no finite number is right, and popso gives 0 if it gets within 1e-7 of the tip. The method often stops a
little earlier, and the dual was then a huge number that means nothing: -1038788 for `min 0.6 x + 0.7999 y + t`, where it
stops at `t = 5e-7`. With `MILP_CONE_APEX_DUAL=1` popso looks at how the cone changed over the method's last steps, and the
dual is 0 where they lead to the tip. Solutions, objective values and bounds stay as they are. Off by default.

- On the 157 models of the CBLIB set with their integer variables made continuous (all of them have some), status, solution
  and objective are the same with it on every model. Duals change on three: clay0304h (8 duals of about -1e7),
  uflquad-psc-20-100 (3, up to -2e7) and uflquad-psc-20-150 (154, up to -1e8) are 0 with it. 145 of the models have duals.
- A cone that is not at its tip keeps its dual as long as its share of the objective is above the method's accuracy, about
  1e-8 of the objective value. Below that it can get 0, which is wrong. Where the objective is large this is not a small
  number: at an objective of 2.5 million a cone that adds 0.03 got 0 instead of -1.5 million. Without the switch such a
  dual is mostly inaccurate too, from about 10% (-1.33 million in this example) to many times off.
- Where the cone's own dual vector is at its limit too, the huge or arbitrary number can remain.

**Opt-in: a constraint that alone holds back a continuous variable becomes an equation.** Often the objective wants a
continuous variable as small (or as large) as possible, and only one constraint stops it, as in `y >= x1 + x2` where `y`
costs something. Then some optimal solution has that constraint tight. With `MILP_PRESOLVE_DUAL_EQ=2` presolve makes it
an equation and takes the variable out of the model. It does this only from the point on where at least one constraint
in twenty has this shape; `--verbosity 2` prints a line when that happens. map06 (MIPLIB 2017) has 27,994 constraints
after presolve instead of 50,203.

Counted on 30 public models in deterministic runs of a development version after v0.28.0 (4 threads, a work limit of
2e11, 3 GB of memory, four other opt-in settings on in both runs). map06 and map18 were run with three seeds, the others
with one, which makes 34 pairs of runs:

- map06 is solved with seeds 1 and 2, at 0.70 and 0.87 of the limit, and with seed 3 it ends with a much better bound.
  Without the switch no seed solves it. map18 is solved with all three seeds instead of one.
- No run that is solved without the switch is lost, and no run loses its solution. The 20 runs that are solved both ways
  take 0.83 times the work in all: map14860-20 0.49, map18 (seed 2) 0.65, neos-3075395-nile 0.68 and nexp-150-20-1-5
  0.69 times. supportcase37 takes 1.12 times the work, Test3 1.05 and net12 1.02.
- Ten runs are open both ways. The bound at the limit is better with the switch in seven of them, among them b1c1s1,
  b2c1s1 and map16715-04, and the same on ofi. It is worse on a1c1s1 (10593.0 instead of 10738.6), where the cuts at the
  root gain less on the smaller model, and on neos-3083784-nive (15271.0 instead of 16333.4), where the cause is not
  known. An earlier count showed the same with two more seeds. The best solution is worse on b1c1s1 and stockholm, and the
  same or better on the rest.
- ofi had a solution only with the switch, in a run that ended at 2.5 times the work limit, because the check of the
  solution on the model before presolve did not stop there. Since `MILP_ORIG_LP_WORK=1` (above) is the default it does
  stop, and ofi ends at the limit without a solution.
- Known costs from that earlier count: neos-3611447-jijia, which takes well under a second, needs 0.21 and 0.85 times the
  work with two seeds and 2.5 times with the third. The first linear program and cuts of stockholm take 4.4 times the
  work. One large linear program, gfd-schedulen180f7d50m30k18, takes 1.3 times the instructions.
- In 240,000 small generated problems no wrong answer came from the switch. One of them, solved without it, ends NUMERIC
  with the right solution and no bound: the smaller model meets a weak point of the search that is there without the
  switch too. Off by default.

**Opt-in: bounds from two constraints that differ in one variable.** Where `f + 5 z <= 10` and `f + 2 z >= 4` have the
same terms `f` in all other variables, they say `3 z <= 6`, whatever `f` is. The solver sees this only once the other
variables are fixed. With `MILP_NEAR_ROWS=1` presolve looks for such groups of constraints, also where `z` is in only one
of the two or a constraint is a multiple of the other, and tightens the bounds of integer variables `z`.

- neos-5157194-moruya (MIPLIB 2017, infeasible), the model that this was built on: 148 binary variables are fixed and the
  model ends INFEASIBLE in presolve. Without the switch popso runs out of memory on it.
- It uses only terms that are equal to the last bit, or exact multiples of each other, and it allows both constraints
  their tolerance of 1e-6 before it rules a value out. But a value may be ruled out by little: on neos-5157194-moruya by
  0.001 to 0.028 in constraints with numbers of 1e8. Another solver, which takes 0.9999999999 for a 1, can find a point
  there. popso counts integer variables as exact.
- On 24 other public models it changes the presolved model. In deterministic runs of them (one seed, 4 threads, a work
  limit of 2e11, 3 GB of memory, nineteen other opt-in settings on in both runs) the same seven are solved with and
  without the switch, with 0.90 times the work in all, which is mostly one model (gasprod1-3, 0.29). The 17 that are not
  solved were run with three seeds: momentum1 ends without a solution on two of them, where it has one on all three
  without the switch; three runs of other models gain one; where both have a solution, it is better with the switch in 11
  runs and worse in 14, and on rocII-5-11 it is worse on all three seeds.
- It runs at most once per solve, on models that popso has not rebuilt or scaled before, and not in the smaller problems
  of the heuristics. It reads the constraints a few times more, which on very short solves is a noticeable part of the
  work. Off by default.

**Opt-in: integer variables that no solution moves are fixed at the root.** In a few models a large part of the integer
variables is at a bound in every solution of the relaxation, because the constraints together hold them there. No single
constraint shows it, so presolve does not see it. With `MILP_CENTRE_FIX=1` popso solves the relaxation once more without
its objective, which ends in the middle of the feasible set. The integer variables that are at a bound even there are
the candidates. A second linear problem then has to prove, with its rounding errors accounted for, that no integer
solution moves any of them. Only then are they fixed and is the model presolved again; without the proof nothing is
fixed.

In deterministic runs of a development version after v0.27.0 (4 threads, a work limit of 2e11, 3 GB of memory):

- neos-1601936 (MIPLIB 2017, optimum 3), the model that this was built on: 774 of the 3,570 integer variables are fixed.
  It is solved with seeds 1 and 3, after 1,247 and 4,161 nodes; without the switch it is solved with none of the seeds 1
  to 3. With seed 2 it is not solved either way, and the best solution at the limit is worse, 111 instead of 7.
- On three other models chosen for it nothing is fixed. On satellites3-25 the attempt takes 70% of the work limit, and the
  bound at the limit is -39 instead of -38. satellites2-25 ends with the same solution and bound, and datt256 does not
  get as far as the attempt.
- On ten models on which it should not act the attempt is not made, and the runs are the same.
- Where it is made for nothing it can be dear. uccase12, which popso solves, takes 42% more work with the switch, for the
  same answer after the same 17 nodes (one run, 1 thread).

The attempt is made only where the first relaxation took a work of 1e9 or more (`MILP_CENTRE_FIX_MIN_LP`), and it may take
up to three times that relaxation's work (`MILP_CENTRE_FIX_WORK`), which is lost where nothing can be fixed. Work was
counted, not time. The switch does nothing without presolve, with `MILP_NO_RESTART=1`, where several searches race
(`--racing`), and in the smaller problems of the heuristics. Off by default.

`MILP_CENTRE_FIX=2` asks for a stronger proof and bounds the cost. popso accepts solutions that miss a constraint by up to
1e-6. Where a model has very large coefficients, such a miss can be worth a whole unit in a variable that value 1 has
fixed, and value 1 can then end with a worse answer, or call a model infeasible that has solutions only within that
tolerance. With value 2 no feasible point within the tolerance moves the fixed variables: what such points could add
counts against the proof. In 160 small models built to show this, value 1 ends with a worse answer on 7 and with
INFEASIBLE on 16 that have a solution, value 2 on none.

With value 2 the attempt also gets at most 1% of what is left of the work limit (`MILP_CENTRE_FIX_SHARE`; outside
deterministic mode of the time limit too). Before the second relaxation it spends up to a tenth of that on a test: it tries
to move a random sample of at most 21 of the variables off their bounds, and goes on only where this shows that the
relaxation holds one of them. The sample misses a set that could be fixed with odds of at most 1 in 100, but a set is also
given up where the test or the second relaxation does not fit into the limit, so value 2 can fix nothing where value 1
does. `MILP_CENTRE_FIX_SAMPLE=0` leaves the test out. In deterministic runs of a development version after v0.28.0 (4
threads, a work limit of 2e11, 3 GB of memory):

- neos-1601936 is solved with three of the seeds 1 to 6, and with none of them without the switch. This is fewer than the
  four that had been asked of it beforehand. With the other three seeds the best solution at the limit is better than
  without the switch (111, 9 and 5 instead of 22227, 42149 and 305).
- On twelve other models (three seeds each) the attempt ends with the test and fixes nothing. They take 0.2% more work in
  all, 1.8% at most in one run, for the same answers after the same number of nodes. uccase12 takes 0.7% more instead of
  42%.
- On satellites3-25 the test ends without an answer. The attempt takes 0.07% of the work limit instead of 70%, and the
  bound at the limit is the same as without the switch.

**popso as a solver of PuLP.** The Python package has an adapter for PuLP 4: after `import popso.pulp_solver`,
`problem.solve(pulp.getSolver("POPSO_CMD"))` solves a PuLP problem with popso. It runs the `popso` command and gives
PuLP the status, the solution, the slacks and the bound, for an LP also dual values and reduced costs, and it takes a
time limit, gaps, a node limit, a number of threads, a start from the variables' values and a file for the log. PuLP is
needed only by this module. A problem with special ordered sets is refused, because PuLP leaves them out of the file
that popso reads; `help(popso.pulp_solver)` lists what else the adapter does not give. PuLP's own solver tests run on
it in the public CI, with PuLP 4.4.0.

**Two bound lines in an MPS file for the same bound of a column give a warning.** `FX 0`, then `UP 4` was read as 0 to
4 without a word. The later line still holds (`BV` has its own rule since v0.29.0), now with a warning, once for each column
and bound. When many columns are like this, the first ones are named and the others counted. The usual pairs, such as
`MI` with `UP` or `LO` with `UP`, give none.

**The warnings of the file readers can be read from C and Python.** The library prints nothing by default, so a program
never heard that a model file was odd. Now `popso_num_read_warnings` and `popso_get_read_warning` give the warnings of
the last `popso_read_mps` or `popso_read_lp`, and in Python `Model.read_warnings` is the list of them.

**Opt-in: the bound of a mixed-integer quadratic model stays at or below the optimum.** Fault: for a model with integer
variables, linear constraints and a convex quadratic objective popso could print a bound that is above the optimum
(below it when maximizing), by at most the requested gap. The status and the solution were right within that gap, but
the bound was not proven: a small model with the optimum 1001.16 ended OPTIMAL at 1001.2 with the bound 1001.2 and a gap
of 0 at default settings. The search may drop solutions that are better than the best one found by less than the gap, and
the bound did not show it. The fault is in v0.4.2 and in every later version that was tried, v0.27.0 included. With
`MILP_MIQP_GAP_BOUND=1` the bound takes these solutions into account; the tree search, the solution and the status are
the same. When the search has closed its gap, popso also solves the parts that it dropped (at most 1,000 relaxations and
a few seconds), so that a bound that was right stays as it is and one that was not becomes the optimum. Where that limit,
or the time limit, comes first, the bound can be lower than without the switch, within the requested gap. With the switch
a difference between objective and bound that is within `--abs-gap` is printed as a gap of 0: for an objective of 0 and a
bound of -5.6e-11 the line read 56%. Off by default; without it `--gap 0` avoids the fault up to the absolute gap, but
takes longer.

**A mistake on the command line gets a short answer.** After an unknown option, a missing or bad value or a missing model
file, popso prints the error and the line `Try 'popso --help'.`, no longer the whole help text. The exit status is still
2.

**The README thanks the contributors.** Its new section "Thanks" names those whose reports and code are part of popso.

**Known issues:**
- Of the three kinds of wrong answers on quadratic models that v0.29.0 lists, all are cured on the models that they were
  found on: the cone with a constant (`MILP_CONE_REST`), the form that misses convexity by less than 1e-10, and with it
  the answer OPTIMAL where a better solution exists (`MILP_NEAR_CONVEX`). What stays of them:
  - Two kinds of models that miss convexity by less than 1e-10 are not covered: where 474 or more variables are
    connected by products, and continuous models with linear constraints and an unbounded objective of this kind. The
    item above says more.
  - Two of 100 constructed models with cones whose shifts of 1e8 cancel each other are still answered wrong.
  - Some models that were answered right need longer or lose their proof, among them QPLIB_2881, which is named above
    with the way round. Of the 81 constructed models behind v0.29.0's list 40 ended wrong with the old values, and now
    none is off by more than the gap. But six that were exact are now up to 7e-5 off optima of 0.001 to 0.01, because
    the default gap of 1e-4 counts as an absolute one below an objective of 1, and two end at the time limit with a
    valid bound. A smaller `--gap` asks for more.
- `--deterministic` with several threads repeats now on the unbounded models that v0.29.0 lists, and the heuristic for
  nonconvex models no longer stops by the clock there. QPLIB_10021 and QPLIB_10051, on the list since v0.27.0, gave the
  same answer and counts in six equal runs each, and QPLIB_5577 in three (one thread, one machine without other load).
  It was not tried on a machine with other jobs, where the differences were seen.
- On a model with integer variables and a convex quadratic objective the reported bound can lie above the optimum by up
  to the gap (1001.2 for an optimum of 1001.16). The solution is right within the gap. `MILP_MIQP_GAP_BOUND=1` (opt-in,
  above) repairs the bound, and `--gap 0` avoids the fault.
- Quadratic constraints far from the origin are not always answered: of the sets of 594 and 2,407 models that v0.28.0's
  notes name, 3 and 583 ended without an answer in v0.29.0, and none wrongly. They were not counted anew; in the part of
  them that ran with this version's defaults no right answer is lost.
- A model with one long convex quadratic constraint that has no solution still ends without an answer where the
  constraint has more than about 2,080 columns. It gives up sooner now, but with integer variables it can run to its
  time limit. `MILP_OA_SIDE_EXACT=0` is the way back to v0.27.0's behaviour.
- With `MILP_CONIC_SPARSE=1` (opt-in) a convex constraint with cross terms and 4,000 to 8,000 columns can take as long
  as the time limit and 0.5 to 1.6 GB of memory.
- A short time limit can still be overrun on large models. Of ten that were run again with a limit of 5 seconds (4
  threads), the command for square41 ended 3.2 to 3.8 seconds late, most of it the reading of the file, which the limit
  does not count; the solve itself ended 0.6 to 1.1 seconds late. With the old values it is about the same. The other
  commands ended at most 0.7 seconds late, and neos-5018451-chiese, 1.4 seconds late with the old values, is solved in
  time. neos-4984115-canche, which v0.29.0's list says keeps its limit, ended 2.2 seconds late in one run of a
  development version after this one: where the limit falls into the check of a new solution, two linear programs can
  still take a second each.
- neos-3118745-obra takes longer on two of three seeds than in v0.29.0, as the item on `MILP_LEVEL_CLIMB` says; with
  that, it and supportcase34, which v0.29.0 lists, are solved on all three seeds.
- Six models take about 1.2 to 1.6 times as long at 4 threads as with v0.29.0 in the same measurement (seeds 1, 2 and
  3): neos-4738912-atrato 49, 86 and 38 s instead of 39, 30 and 32 s, nexp-150-20-8-5 27, 77 and 33 s instead of 12, 72
  and 30 s, netdiversion 82, 76 and 49 s instead of 51, 63 and 48 s, neos5 73, 51 and 29 s instead of 66, 32 and 27 s,
  n2seq36q 16, 15 and 96 s instead of 26, 20 and 25 s, and sct2 21, 12 and 18 s instead of 10, 19 and 13 s. In the
  deterministic runs both versions search the same number of nodes on each of them. neos-2978193-inde, which v0.29.0
  lists, takes 11, 11 and 20 s instead of 16, 38 and 13 s, also with the same nodes there.
- neos-3216931-puriri is solved at 4 threads on one of the three seeds within 120 s. v0.29.0 solves it on all three, on
  two of them in 116 and 118 s, just below the limit. The deterministic runs, which do not solve it, have the same
  number of nodes in both versions.
- neos-933966 takes 25, 9 and 31 s at 4 threads, and v0.29.0 30, 7 and 34 s in the same measurement. v0.22.0 took 9 to
  14 s in v0.23.0's measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at the root again.
- supportcase33 is solved at 4 threads by neither version on any of the three seeds. In its own measurement v0.29.0
  solved it on one, and v0.23.0 on two. `MILP_CDS_PROVE=0` turns off v0.24.0's second search, which takes a part of the
  threads' time there.
- momentum1 has no solution at the time limit on seed 1 at 4 threads, where v0.29.0 has one. Neither version solves it
  on any seed. In the deterministic runs both search the same number of nodes on it. rd-rplusc-21, which v0.29.0 lists
  without a solution, has one on all three seeds now and with v0.29.0 on two in the same measurement; neither version
  solves it.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it, and blp-ic98 is slower at 8
  threads than in v0.24.0, as v0.25.0 lists it. Neither was measured again.
- The three points that v0.26.0 lists for models solved part by part (`MILP_BLOCK_SPLIT=1`) stay. They were not measured
  again.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions, with a solution each time. In the
  deterministic runs, with a limit of 3000 MB, neos-5114902-kasavu and neos-848589 end with MEMORY_LIMIT on all three
  seeds and neos-5049753-cuanza and savsched1 on one, the same runs as in v0.29.0.
- The other known issues stay as v0.29.0 and the releases before it list them. Of the 38,000 linear models built to
  break the solver 291 are answered wrongly, the same ones as in v0.29.0. One that v0.29.0 answers ends NUMERIC now
  (`MILP_REPAIR_ROWS`); its answer held only within the tolerances.

## v0.29.0 — 2027-01-01

Seventeen more small defaults change. Eight of them repair wrong answers, on quadratic models and where a binary
variable is given other bounds. Of the others, which act on few models each, five solve eight MIPLIB 2017 models that
v0.28.0 does not solve within the same limits. On the benchmark set at 4 threads the time is 2% less than v0.28.0's.
Most of that is on two models; without them there is no clear difference.

Unless a line says otherwise, the numbers given with each change are from development versions after v0.26.0 or v0.27.0,
the switch on against off, and the MIPLIB 2017 models ran with 4 threads, `--deterministic`, seeds 1 to 3, a work limit
of 2e11 and 3 GB of memory. The models named as solved are the ones that the changes were found and built on. What a
change costs is named with it. v0.28.0 does not have these switches, or not the values named here, unless a line says
so.

The known issues at the end say which wrong answers of v0.28.0's list are gone and which stay. One is new.

**An UNBOUNDED answer needs a point with second-order cones too.** A continuous model with a cone, such as `x^2 <= y z`,
and an objective that falls without end along it was answered UNBOUNDED without a look for a feasible point, also where
there is none. Now the rule that the other models with convex quadratic constraints already follow holds for these
models as well: UNBOUNDED only with a point that holds every constraint within 1e-6, INFEASIBLE if it is proven that
there is no point, and INF_OR_UNBD if neither is found within the time limit. The direction without end is still the
conic method's certificate, which holds within tolerances only: should that be wrong on a model that is feasible and
bounded, the answer is UNBOUNDED as before. `MILP_QUAD_RAY_POINT=3` is now the default; `2` gives the behaviour of
v0.28.0.

- In a set of 300 small models constructed around this fault, 75 of the 80 infeasible ones without integer variables
  ended UNBOUNDED, and all 75 end INFEASIBLE now. All 114 right UNBOUNDED answers stay, and none of the 60 bounded
  models ends UNBOUNDED.
- The search for a point takes time. At a time limit of 2 seconds a constructed model with 1,000 cone columns ends
  INF_OR_UNBD instead of UNBOUNDED (at 20 seconds it ends UNBOUNDED), and one with 3,000 does so at 20 seconds too.

**Cutting stock and bin packing by whole fillings of a bin.** For a model that has one integer variable per item and bin
(`sum of size * x <= capacity * y` for each bin, a demand for each item, and the number of open bins minimized), popso
now proves a lower bound on the number of bins from the fillings that a bin can hold (Gilmore and Gomory), in integer
arithmetic, and adds it as one row; without presolve the row is not added, and the bound counts only in the answer. It
also looks for a solution made of such fillings. Every bin must have the same cost, and the sizes and capacities at most
four decimals; any other model is left as it is. The log has a line with the bound and the number of bins of the
solution. `MILP_PATTERN_BOUND=1` is now the default (opt-in in v0.28.0); `0` gives the old behaviour.

- neos-3530903-gauja (optimum 168) and neos-3426085-ticino (optimum 225), both MIPLIB 2017, are solved at the first node
  on seeds 1 to 3, without the switch on none (4 threads, `--deterministic`, a work limit of 2e11, 3 GB of memory).
- neos-3381206-awhea, neos-824661 and neos-826224 are solved on all three seeds with it and without it.
- On a model with many different sizes the bound can take a part of a second and give nothing: 0.33 seconds on a
  constructed model with 500 bins and 297 sizes.

**A `BV` line in an MPS file keeps the bounds given before it.** Where a file gives a column a bound line and then a
`BV` line (`FX 0`, then `BV`), popso took the bounds 0 and 1 and forgot the earlier line, without a warning: a variable
that the file fixes at 0 was free to be 1. The answer was then that of another model. This fault is in every version so
far, v0.28.0 included. Now both lines hold: the earlier bounds stay, cut to 0 and 1, with a warning. If no value is left
(`FX 3`, then `BV`), the model is INFEASIBLE. LP files were read this way already. In every other case a later line
still replaces the bounds it names (`UP 3`, then `UP 5`: 5). `MILP_MPS_BV_KEEP=1` is now the default; `0` gives the old
behaviour.

- The opposite order is repaired too. After `BV`, then `UP 5`, popso used the bounds 0 and 5 but still called the variable
  binary, and where such a variable has a square in the objective it could report a wrong optimum: for `x^2 - 6x - z` with
  `x + z <= 9`, `x` from 0 to 5 and `z` binary it reported -6, and the minimum is -10. Now such a variable is a general
  integer. This fault is in every version from v0.7.0 on.
- Model 23 of the public set of the 2027 MIP competition has 2921 columns with a `BV` line after another one, and no
  solution: popso reported solutions of it, and now ends INFEASIBLE at the first node on seeds 1 to 3. No other model of
  popso's test sets (MIPLIB 2017 benchmark set, QPLIB, CBLIB and its own) has such a column.

**Bounds set on a binary variable through the C and Python interfaces are cut to 0 and 1.** `popso.h` says that the
bounds of a `POPSO_BINARY` variable are clamped to 0 and 1, and adding a variable does so, but `popso_set_var_bounds`
(in Python `x.ub = 5` or `x.lb = -1`) stored any bounds as given. Where such a variable has a square in the objective,
popso could then report a wrong optimum: for `x^2 - 7x - z` with `x + z <= 9`, `z` binary and `x.ub = 5` on a binary `x`
it reported -11 as optimal, while the minimum is -7 for `x` from 0 to 1 and -13 for `x` from 0 to 5. Now the bounds are
cut to 0 and 1, so the answer is -7; if no value is left (bounds 2 and 5), the call succeeds and the model is
INFEASIBLE. A variable that is meant to take other values needs the type `POPSO_INTEGER`. The solver also replaces the
square of a variable by the variable only where its bounds are within 0 and 1, whatever its type. The fault is in
v0.26.0, v0.27.0 and v0.28.0 too. Models read from files are not affected by the first part. `MILP_BINARY_BOUNDS=1` is
now the default; `0` gives the old behaviour.

**Quadratic constraints far from the origin, with less time and memory on long rows.** `MILP_OA_SIDE_EXACT=2` does what
`1`, the default of v0.28.0, does, but every attempt to prove that a model, or a part of the search, has no solution
from what the conic method found gets a limit on its work that grows with the number of entries of the constraints, and
it no longer stores a matrix as large as the square of a row's length. The search also stops adding approximations once
the answer is settled, and with `--deterministic` the last improvement of the solution has a limit on its work, as it
has without that option. `MILP_OA_SIDE_EXACT=2` is now the default; `1` gives the behaviour of v0.28.0, and `0` that of
v0.27.0.

- On the three sets named in v0.28.0's notes (3,132 small constructed models) every answer is the same with `2` as with
  `1`.
- The first two long constructed models named in v0.28.0's notes end with the same right answers in 0.2 seconds and 0.09
  GB (2,049 columns) and in 0.3 seconds and 0.02 GB (4,097 columns), and the three without a solution end in 0.6 seconds
  and 0.2 GB, still without an answer.
- Two costs of `1` stay in part. The limit on a proof is about half a second, and a model can ask for more than one, so
  models like those three still take longer than at `0`. And without `MILP_CONIC_SPARSE=1` models like the first two over
  4,097 and 16,385 columns end without an answer at `0`, `1` and `2`, on a slow x86 machine after 0.05 and 0.12 seconds at
  `0` and after 1.05 and 1.62 seconds at `2` (on a Mac 0.4 and 0.3 seconds), because more rounds of approximations are
  tried.
- A third cost stays in full: above about 2,080 columns `2` saves nothing on models without a solution. Constructed ones
  over 4,097 and 16,385 columns take 7 and 30 seconds and 0.5 and 1.7 GB at `1` and `2`, and 0.02 and 0.06 seconds at `0`,
  without an answer at any of them.

**UNBOUNDED with products of variables needs a proof.** A quadratic model that has both a product of two variables and a
convex quadratic constraint could end UNBOUNDED although it has an optimum: popso took a direction of its linear
relaxation for one of the model. It happened where the constraint is switched by a binary, such as `x^2 <= 100 t b`, and
variables have no bounds, and, more rarely, without a binary where the bounds of a product's factor are almost but not
quite equal (closer than 1e-9). `min t - x + 7 b` with `x^2 <= 100 t b` and `u v <= 0.5` (`u`, `v` between 0 and 1) is
such a model; its optimum is -18. v0.13.0, v0.26.0, v0.27.0 and v0.28.0 have this fault. Now the answer is UNBOUNDED
only where a direction or curve of the whole model is proven; otherwise popso bounds the relaxation and searches again,
which can end without an answer. `MILP_QUAD_RAY_PRODUCT=1` is now the default; `0` gives the old behaviour.

- Of 400 small models constructed around this fault 121 with an optimum ended UNBOUNDED. Now 110 of them end OPTIMAL at
  the right value and 11 at the work limit without an answer; no other answer of the 400 changes, and all 72 right
  UNBOUNDED answers stay.
- The cost: a right UNBOUNDED can be lost. popso does not find the proof where the objective falls only if both factors
  of a product move together. Of 24 constructed models of this kind, all unbounded and answered so before, 13 now end
  NUMERIC; in a second set 29 of 50 right UNBOUNDED answers are lost in this way, and 19 wrong ones are gone. The proof
  starts from the solution at hand, so it can depend on which one that is: with `MILP_QUAD_RAY_SWITCHED=0` it is 12 of
  the 24.
- `MILP_QUAD_RAY_PRODUCT=2` (off by default) also looks for directions in which both factors grow, and answers UNBOUNDED
  there. Of 60 small models constructed to be unbounded only this way or to look so, `1` loses 27 of the 40 right
  UNBOUNDED answers and `2` none; at `1` and `2` none of the 20 with an optimum ends UNBOUNDED (at `0` 13).
- What `2` can still lose, with NUMERIC in place of a right UNBOUNDED, is a model that is unbounded only through a
  product set equal to a variable that is itself in the objective (`z = u v` in place of `z <= u v`), or only through
  products that act against each other in one constraint: `z <= 3 u v - u^2 - v^2`, where some proportions of the
  factors pay and others do not, or `z <= u v - p q` with `u = v = p = q + 5`, where the leading terms cancel.
- On 300 other small quadratic models, which have no products, every answer is the same as before.

**A wrong OPTIMAL on quadratic models is repaired.** v0.28.0 has this fault, the first wrong answer under its known
issues, and so has every version since v0.10.0 at the latest. popso could take a continuous variable for an integer
because its linear constraints alone would make it one, although it also stands in a quadratic constraint or a product.
If the objective then looked like a whole number, the search stopped too early, and the answer could be wrong by less
than one unit of the objective, which is a lot where all its values are small. Besides the models named there, one with
a nonconvex quadratic objective alone could have the fault, if variables in its products have no finite bounds. Now such
a variable is not taken for an integer. That covers models with a convex quadratic objective and semi-continuous
variables too, on which no wrong answer was seen. `MILP_IMPLINT_QUAD=1` is now the default; `0` gives the old behaviour.

- Of 1,600 small models constructed around this fault 301 ended OPTIMAL at a wrong value. Now all 301 end at the
  optimum, no right answer is lost and none becomes wrong.
- Of 607 models of QPLIB and CBLIB the change matters on 4, and no answer changes: QPLIB_10041 is solved with it and
  without it, and the other three end at the work limit without a solution both times.
- Where the early stop happened to give the right answer, the search now takes longer and can end at a limit instead. On
  small continuous models with limits on products the work rises 35 times on average where the quadratic part is in a
  constraint and 198 times where it is in the objective, one model 9,216 times; none of them takes half a second.
- Models with integer variables and a convex quadratic objective are concerned too, where popso solves them by linear
  approximations. Of 30 small ones, solved in this way alone with a low work limit (5e8), 5 that ended OPTIMAL and one
  that ended NUMERIC now end at the limit, all six with the right solution. What it costs on larger models is not known.

**Branching on counts that presolve removed.** Some models have an integer variable that only counts others, for example
the number of machines in use. Presolve replaces it by the sum that it stands for, which makes the model smaller, but
the search could then no longer branch on it. Now popso finds these counts again, sums of eight or more variables only.
It tries them at the root where the sums of level `3`, the default of v0.28.0, give nothing and where no branch on a
single variable that it tries raises the bound on both sides. If a branch on one of them still raises the bound on both
sides after the root's cuts, they go into the model as integer variables and the root is solved again. The log has a
line with the number of sums added. `MILP_SUM_COLS=4` is now the default; `3` leaves the counts out, as v0.28.0 does,
and `0` all sums.

- neos-555884 (optimum 1232700) is solved on all three seeds with a tenth of the work limit or less, with `3` on none.
- On 14 other models the same runs are solved, with the same number of nodes and 0.01% more work in all, one short run
  with 6% more (piperout-27). neos-555343, a model of the same family, stays unsolved with it and without it.

**UNBOUNDED for models without products whose constraints are switched by binaries.** Where a binary switches a convex
quadratic constraint on, such as `4 z^2 <= 2 t b`, and an objective falls without end along it, popso did not find the
proof. It bounded the relaxation far out instead, and rounding there could cut off feasible points: most such models
ended without an answer, and one ended OPTIMAL at -39903169.27 although it is unbounded. Models with an optimum could
end OPTIMAL at a wrong value in the same way: of 1,660 small random models with switched constraints 2 did. v0.27.0 and
v0.28.0 have this fault, since `MILP_QC_SIDE_CAP=1` is the default; v0.26.0 ends NUMERIC on the unbounded model. Now
popso looks for the way down from the feasible points that its search has found, with the binaries as they are there,
and the bounds far out no longer lose the constraint's small terms. Models with integer variables, a constraint of this
kind and no product of two variables elsewhere are concerned; for models with such a product see `MILP_QUAD_RAY_PRODUCT`
above. `MILP_QUAD_RAY_SWITCHED=1` is now the default; `0` gives the old behaviour.

- Of 80 small models constructed around this fault, 66 were answered right, 13 ended without an answer and one was
  wrong, with 1 thread and with 4. Now all 80 are answered right with 1 thread: the 10 unbounded ones end UNBOUNDED, the
  70 others OPTIMAL. With 4 threads up to four of the 80 end without an answer, from run to run not the same ones.
- On 184 quadratic models of CBLIB and QPLIB every answer is the same with it and without it.
- A continuous variable that switches the constraint can count as on by the tolerance alone. With `x^2 <= 100 t z`, `z`
  from 0 to 1 and `0.01 z <= k`, where `k` has to be 0, a point with `z = 1e-5` holds within 1e-6, and `min -x + 3 k`
  then ends UNBOUNDED, although the exact optimum is 0 (it ended OPTIMAL at -1.6e-4 before).

**Presolve keeps interchangeable parts of a model interchangeable.** Probing strengthens constraints by adding entries
to them, best first, up to a limit. Where a model consists of equal parts, the limit could strengthen some of the parts
and leave the others as they were; they were then no longer equal, and the search could not use the symmetry. Now
presolve stops earlier in that list, where the parts stay equal, or leaves the step out if there is no such place. It
never adds more entries than before. It does so only where the search can use the equal parts for more than its choice
of branches (packing orbitopes, or symmetry-breaking constraints in a model without an objective); elsewhere the search
is the same as before. The log has a line with the numbers where it acts. It stops at the time limit, and does nothing
with `--symmetry off`. `MILP_LIFT_SYM=3` is now the default; `0` gives the old behaviour. `1` (opt-in in v0.28.0) acts
on every model with equal parts, and `2` is `3` with a dearer check beforehand.

- no-ip-64999 and no-ip-65059 (both infeasible) and neos-3581454-haast (optimum 2295) are solved on six seeds, three of
  them not used while it was built, and on none without it.
- On 12 other models the same runs are solved, with 0.02% more work in all. Where it does nothing it cost at most 0.15%
  of a run's work, for the check. Where it acts on a model that is solved anyway it can cost more: neos-3209519-ruhr
  takes 0.8% to 1.6% more work, for one more node.

**A start that does not hold no longer limits the answer.** On a model with quadratic terms popso could answer INFEASIBLE
for a model that has solutions, or report a solution worse than the optimum as OPTIMAL. It refused a starting point that
violates a constraint, but kept the point's objective value as a limit that the answer must beat. Now the objective value
of a refused point limits nothing, whoever found the point. A start that you give is also checked on the whole model
first, by the rule for popso's own answers (every constraint, bound and integer within 1e-6). If it does not hold, only
the values of its integer variables are kept, as a hint, and the log says what it violates. `MILP_START_CHECK=1` is now
the default; `0` gives the old behaviour.

- With a start that you give (`--start`, `popso_set_start`, Python's `set_start`): minimize `x + y` with `x y = 4` and
  `x`, `y` from 1 to 4, started from `x = y = 1`, was answered INFEASIBLE, and the optimum is 4. This reached models
  with products of variables and with nonconvex quadratic objectives, and, with two or more threads and without
  `--deterministic`, models with integer variables and a convex quadratic objective: a portfolio of 40 assets, started
  from the best portfolio for a lower return target, ended INFEASIBLE.
- Without a start, on models with products of variables, and rarely: popso looks for a first point itself, and where the
  products are around 1e6 that point can hold on the model only within a tolerance and still be refused. Of 1,500 models
  generated for this case 5 were answered INFEASIBLE although exact arithmetic finds a solution, and 7 more although there
  is one within the tolerance of 1e-6. Now all 12 have a solution.
- Linear models do not have this fault: their start was checked before it was used. It is in v0.13.0, v0.17.8, v0.26.0,
  v0.27.0 and v0.28.0, and probably in the versions between them.
- The cost: a model that has a solution only within the tolerance, and none exactly, can now end at a limit without a
  solution where the objective of the refused point used to shorten the search (1 of the 1,500 models).

**Presolve stops at the time limit.** Presolve looked at the time limit only in the smaller problems of the heuristics,
not in the presolve of the model itself. On a model with many equations that let presolve replace one variable by others
it could run far past a short limit. Now presolve looks at the limit between its steps and before each of these
replacements, and goes on with what it has done so far. In deterministic mode it does not read the clock: it stops at
the work limit, and at a fixed amount of work for each second of the time limit that is left to it. The log says where
presolve was stopped. The smaller problems that popso solves on the way have limits of their own, and their presolves
stop at those. A solve in which no presolve reaches its limit is the same as before. `MILP_PRESOLVE_DEADLINE=1` is now
the default; `0` gives the old behaviour.

- neos-4984115-canche (MIPLIB 2017) ended 37 seconds after a time limit of 5 seconds, and with the check 0.13 seconds
  after it (one run each).
- The other steps of presolve are not interrupted, and the steps after it can still run past the limit on large models: of
  241 public models five ended 1.1 to 3 seconds after a limit of 5 seconds, with the check too.

**A bound that stands still is asked as a problem of its own.** Where the objective can only take whole values, or
multiples of some number, the search often cannot move its bound: every open node has the value that the root ended with.
popso now asks whether there is a solution with that value or a better one, and solves the root's problem again with this
as a condition. Often the condition alone fixes many variables, and presolve and cuts start from there. If there is no
such solution, the next value is a proven bound and is asked next; if there is one, it is the new best solution. This
happens only where the condition fixes at least a tenth of the integer variables, not before the search has cost twice as
much as the root, and in all it costs at most about as much as the search itself. The log says for each value how it
ended. It does nothing without presolve, with `MILP_NO_RESTART=1`, where several searches race (`--racing`), and in the
smaller problems of the heuristics. `MILP_LEVEL_CLIMB=1` is now the default; `0` gives the old behaviour.

- mrcpspj30-53-3i (optimum 34) is solved on all three seeds, at a quarter of the work limit; without the switch it ends at
  the limit with a solution of 35 or 36 and the bound 30.
- 19 other models (23 runs, 9 models chosen because the switch acts on them on some seed, 10 because it should not act):
  the same 19 runs are solved with the switch and without it. neos-3118745-obra needs 0.18 times the work, l2p12 0.82,
  nexp-150-20-8-5 and piperout-27 between 0.14 and 1.00. On the 10 others the runs are the same.
- The known cost: supportcase34 needs 1.28 and 1.69 times the work on two seeds. Few of the values asked there get an
  answer, and the work on the others is lost; by the rule above that is at most about twice the work in all. On the third
  seed supportcase34 is no longer solved within the work limit, nor is neos-3118745-obra on one seed of three.
- Where a model is not solved either way, less work is left for finding solutions: at the limit nursesched-medium04 has
  the bound 234 instead of 233 but a solution of 545 instead of 434, neos-1601936 the same bound and 12 instead of 4.

**A quadratic form that is almost convex is no longer taken as convex.** popso accepts a quadratic form that misses
convexity by up to 1e-6 of its diagonal, since input is often rounded. For a continuous model with linear constraints its
bound accounts for that. For every other model it did not, and the answer could be wrong: with integer variables and such
an objective at least since v0.4.2, with such a quadratic constraint at least since v0.12.1 (older versions were not
tried). Minimizing `x + y` over integers from 0 to 10,000 with `x^2 - 2.000001 x y + y^2 <= -80` ended INFEASIBLE, and the
optimum is 17,890; another constructed model ended OPTIMAL at 0, and its optimum is -45. The wider the range of the
variables, the likelier the fault. Now the missing part is separated from the form: it costs nothing on binary variables,
is covered by the tolerances where it is small, and goes to spatial branch-and-bound where it is not.
`MILP_NEAR_CONVEX=1` is now the default; `0` gives the old behaviour.

- On 400 small models made for this, with known optima, variables that range up to 10 to 10,000 and forms that miss
  convexity by 1e-9 to 9e-7 of the diagonal, the status or the optimum was wrong on 114 with one thread and on 108 with
  four, and only the bound on 14 and 18 more. Now none is wrong, and no right proof is lost. On 238 further constructed
  models 140 wrong answers are gone, and 2 proofs with one thread and 4 with four now end at a limit of 20 s, with the
  right solution and a valid bound. Where such a form stands beside a ball of 25 or 36 variables, a model that took less
  than 0.1 s takes 1 to 6 s.
- 31 of the 452 QPLIB models have such a form, and none in CBLIB. 28 of the 31 are proven as before, all with the
  published objective. It can take much longer (seconds for QPLIB_2635, which took 0.03 s), and on the other three
  (QPLIB_2696, QPLIB_3049 and QPLIB_3326) popso now finds no solution in 120 s where it found a poor one.
- Spatial branch-and-bound does not take logical constraints. Of 449 small random models with such an objective beside
  semi-continuous variables, SOS or indicators 76 now end NONCONVEX or NUMERIC, and nearly all of these were answered
  right before.
- A form that misses convexity by less than 1e-10 of its diagonal still counts as convex. With variables up to 1,000,000
  that can be a wrong answer too: minimizing `y - x` over that range with `x^2 - 2.0000000001 x y + y^2 <= 4` ends OPTIMAL
  at -2 for an optimum of -10.198.

**Presolve replaces variables in long constraints without searching them from the start.** Where an equation lets presolve
replace one variable by others, it looked for the variables in every constraint concerned by going through the constraint
from its beginning, several times for each replacement. In a model with a constraint of about 270,000 variables and
130,000 such replacements this was nearly all of presolve's time. Now presolve keeps an index of the long constraints. The
replacements, their order and their arithmetic are the same, and so are the presolved model and the search after it. The
log at `--verbosity 3` counts the entries looked at. `MILP_SUBST_INDEX=1` is now the default; `0` gives the old behaviour.

- On neos-4984115-canche (MIPLIB 2017) presolve looks at 116 million entries instead of 151 billion.

**Cuts that prove a part of the search infeasible are kept.** popso adds cuts in rounds, and at the end it removed the
cuts of a series that had not moved the bound. In a model without an objective the bound never moves, so cuts that had
just made the relaxation infeasible were removed too, and the search had to find the proof again. Now such cuts stay,
provided the relaxation is still infeasible with them when it is solved once more. The log has a line that counts these
cases. `MILP_CUT_OFF_KEEP=1` is now the default; `0` gives the old behaviour.

- Measured on the 50 infeasible public models of the 2027 MIP competition and 7 models of MIPLIB 2017 without an
  objective, with a work limit of 2e10. The same 130 of the 171 runs are solved, with 8% less work in all, and no answer
  changes. Three models make nearly all of the difference, mipcc27-21, mipcc27-27 and mipcc27-37.
- The largest cost is 3% more work, on fhnw-binpack4-4.
- One constructed model of popso's tests, with terms of 5e13 in a constraint, now ends OPTIMAL at a point that holds
  within the tolerance; it ended NUMERIC before. In the default mode with 1 thread that takes 550,000 nodes (15 s)
  instead of 4.

**Presolve removes more free variables.** In some models continuous variables without any bound are only sums of others:
neos-4984115-canche (MIPLIB 2017) has thousands of equations `x - y - 200000 z = 0` with x and y free and z an integer.
Presolve kept x because of the large coefficient of z beside it, and it kept pairs of free variables that are the same in
every constraint because their costs differ in the 15th digit, by the rounding of presolve's own steps. Along such a pair
the objective falls without end as the numbers are stored, so popso had no finite bound at any node. Now both go. Two
costs of your model that differ are not taken as equal by it, however close they are. What changes by design: a model that
is unbounded only by the rounding of its costs can now be solved. `MILP_FREE_COLS=3` is now the default; `0` gives the old
behaviour (`1`: only the first rule, `2`: only the second).

- neos-4984115-canche is solved on all three seeds, without the switch on none.
- The known cost: of 36,000 small constructed models 44 end without an answer (NUMERIC) that had one before, and 185 the
  other way round; none is answered wrongly. With all of this version's changes, on 648,000 other small models built to
  test presolve, it is 60 against 169, 57 of the 60 in the family with free columns; no answer is newly wrong.
- The first rule can also remove a variable before the second one sees its pair: such a model can stay UNBOUNDED with
  `3` where `2` alone solves it. And 1 of 705 other small models whose costs balance only in their decimals, not as the
  numbers are stored, ends UNBOUNDED instead of OPTIMAL.

**Speed at 4 threads: 2% less time, most of it on two models.** On the 240 models of the MIPLIB 2017 benchmark set
(seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, the same machine, Linux x86-64 on an AMD EPYC 4465P, `--mem-limit 8192`)
the time against v0.28.0 is 0.976 [0.952, 0.995] (90% interval; shifted geometric means 27.7 s and 28.5 s). 366 of 720
runs are solved against 360 (122, 119 and 125 on the three seeds against 122, 118 and 120), none is answered wrong and
none crashed. The versions were not compared at 8 threads.

- neos-631710 is solved on each seed in 9 to 11 s; v0.28.0 takes 88 s on one seed and does not solve it in 120 s on the
  other two. neos-3381206-awhea takes 0.2 s instead of 2.5 to 10 s. On both `MILP_PATTERN_BOUND` proves before the
  search that the best solution cannot use fewer bins (203 and 453).
- Without these two the time is 0.992 [0.984, 1.001], with 360 of 714 runs solved against 356. The two were picked out
  after the result was known, and neos-3381206-awhea is one of the models that the change was tried on. On other models
  the gain can be smaller, or there can be none.
- On the 169 models on which the deterministic runs show none of the seventeen changes at work, and the same number of
  nodes, the time is 1.001 [0.994, 1.008], and both versions solve 278 of 507 runs.
- Nine runs are gained: neos-631710 on two seeds, glass4 on two, and lectsched-5-obj, neos-3216931-puriri, net12,
  rocI-4-11 and supportcase33 on one each. Three are lost: brazil3, supportcase33 and tbfp-network on one each. But for
  neos-631710 this is within chance: a search with several threads does not repeat exactly.
- ns1116954 takes 6 to 9 s instead of 4 to 5 s; its presolve makes the check of `MILP_LIFT_SYM`.

**Deterministic runs: 374 of 720 runs solved against 371.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no model is lost on every seed. Four
runs are new: neos-631710 on two seeds, neos-2746589-doon and ns1116954 on one each. One is lost: lectsched-5-obj on
seed 3 (`MILP_LEVEL_CLIMB`). That is within chance. The 370 runs that both versions solve take 0.4% less work in all;
without fhnw-binpack4-4 and piperout-27, on which some of the changes were measured before, it is 0.2% less. None of the
models that the items above name as newly solved is among the 240.

- More than 1.2 times the work on a seed: traininstance6 (1.5 to 1.8 times on each), ex9 (1.25 times on each),
  lectsched-5-obj (1.5 times on seed 1), n2seq36q (1.4 times on one seed, half on another), neos-3083819-nubu (1.4 and
  1.2 times on two seeds, 0.85 on the third) and nu25-pr12 (1.45 times on one seed). On ex9 it is the check of
  `MILP_LIFT_SYM`, with the same search. On the others `MILP_LEVEL_CLIMB` acts, and on the four of them that solve on
  seed 1 with other work, turning it off there gives v0.28.0's search back.
- Less than 0.8 times the work on each seed: neos-3381206-awhea (0.05 to 0.06, `MILP_PATTERN_BOUND`) and fhnw-binpack4-4
  (0.24 to 0.29; `MILP_CUT_OFF_KEEP` and `MILP_LIFT_SYM` both act there).
- At the work limit some models have a worse solution: brazil3 251 instead of 25 and comp21-2idx 132 instead of 97 (one
  seed each), csched007 on all three seeds (405 instead of 352 on one), fast0507 and rail507 176 instead of 175 on two
  seeds each. traininstance2 has a better one on two seeds and graphdraw-domain on one.

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test),
one thread each, no answer is wrong and no proven answer is lost. Seven models end differently, all by
`MILP_NEAR_CONVEX`. QPLIB_2696, QPLIB_3049 and QPLIB_3326 have no solution at the limit, where v0.28.0 has a poor one.
QPLIB_10057 and QPLIB_10060 are solved within 50 nodes now. QPLIB_2635 is solved as before and needs 16 nodes instead of
none. QPLIB_3554 has a worse solution at 50 nodes; without that limit both versions solve it. These models were not
timed.

**Opt-in: a cure for a wrong answer on a quadratic constraint that is almost a second-order cone.** popso can answer
OPTIMAL with a value that is not the optimum, or INFEASIBLE for a model that has solutions, where a constraint is a cone
shifted far from zero plus a small constant. `x^2 <= (t - 1000000)^2 + 1`, written out, has the constant 1000000000001
on its right side. Without the last 1 it is a cone, with it the constraint is not convex. popso dropped such a remainder
up to 1e-12 of the right side, here the whole 1, and so cut off solutions: a model in integers with this constraint ends
OPTIMAL 1, and the optimum is 3. It takes a right side of about 1e12 to lose a 1, and of 1e9 to lose 0.001. v0.12.1,
v0.27.0 and v0.28.0 have this fault, and so do the versions between them that were tried. With `MILP_CONE_REST=1` the
remainder must also be within the rounding error of the constraint's own numbers to be dropped (0.004 in the example);
with a larger one the model is solved as a nonconvex one. The switch never makes popso drop a remainder that it keeps
without it. Off by default.

- Of 200 small integer models constructed around this fault 31 get a wrong answer without the switch (30 OPTIMAL, one
  INFEASIBLE). With it all 200 answers are right.
- In the 608 models of the QPLIB and CBLIB test sets the same constraints are taken for cones with it and without it.

**Opt-in: the first heuristic on nonconvex quadratic models counts its work.** Before the search on a model with
products of variables, popso looks for a solution by fixing some of the variables and solving what is left, again and
again, for at most a fifth of the time limit. With `--deterministic` this has two faults. Most of the work of the
interior-point method in it is not counted, so a run can take much longer than its `--work-limit` says. And because the
heuristic stops by the clock, two equal runs can do different work. With `MILP_QUAD_FIX_WORK=1` this work is counted.
With `2` the heuristic also gets, in runs with `--deterministic`, a share of the work instead of the time: a fifth of
what is left of the work limit, or 1.2e10 if there is none. Without `--deterministic`, `2` is the same as `1`. On
QPLIB_10035 and QPLIB_10036 (`--deterministic`, a work limit of 2e10, 4 threads, on machines with other jobs) runs took
28 to 53 seconds with `MILP_OA_SIDE_EXACT=1` (the default is `2` now), and equal runs did different work. With `2` they
took 12 to 14 seconds, and three runs of each did the same work. On 210 nonconvex QPLIB models with the same limits, 300
seconds and 3 GB of memory, `2` loses the solution of one (QPLIB_8815) and finds one for 8 that had none; no proven
answer changes. The heuristic can go over its share by up to 1e9 to repair a solution, and with a short time limit and
no work limit it can take the whole run. The search after it can still go over the work limit. Off by default.

**Opt-in: an odd/even check before the search.** Some models have no solution because an even number would have to equal
an odd one: added up, a few of their equations over integer variables have even coefficients only and an odd right-hand
side. With fractional values these equations hold, so the search had to go through the cases one by one. With
`MILP_PARITY_INFEAS=1` presolve looks for such equations first and answers INFEASIBLE when it finds them.

- mipcc27-06, -07, -08 and -38 of the 2027 MIP competition's infeasible models (183 to 665 variables) end in presolve.
  Without the switch the first three are not proven on seeds 1 to 3 (4 threads, `--deterministic`, a work limit of 2e10,
  3 GB of memory), and mipcc27-38 takes 1,490 nodes on seed 1.
- The check uses only equations whose variables are all integer and whose numbers are all whole and below 2^53, and it
  adds the equations up once more, exactly, before it answers. It does not use the variables' bounds.
- It runs at most once per solve, on linear models without semi-continuous or semi-integer variables, indicators or SOS.
  It does not run where popso answers without presolve, or where it first rebuilds the model or adds constraints of its
  own to it, as it does on many fixed-charge networks (it adds constraints to 18 of the 290 public models tried).
- It reads the constraints once more, which on very short solves is a noticeable part of the work (14 % on enlight_hard).
  On 5 of the 290 models, with thousands of linked equations, it gives up at a work limit and the solve goes on as
  before. Off by default.

**Opt-in: reduced costs recomputed over fewer rows.** The simplex method recomputes the reduced costs of all columns from
the duals of the rows at intervals. Most of these duals are often zero. With `MILP_LP_DUALS_BY_ROW=1` popso then goes
through the rows with a nonzero dual instead of through every column, where those rows hold less than half of the matrix.
The numbers are the same, and so is the search. `MILP_LP_DUALS_BY_ROW=2` computes both ways and aborts at the first
difference, for tests. Off by default.

**The reference runs of HiGHS search the tree with several workers.** v0.27.0 corrected the published MIPLIB comparisons:
HiGHS had searched the tree with one worker. `benchmarks/reference.py`, which runs HiGHS and SCIP, now sets
`parallel=on` when it is given more than one thread. The published results are not measured again yet. popso itself does
not change.

- Each new result stores the processor time of the solve and the thread options that the solver reports. The run prints
  how many cores each solver used on the models that ran into the time limit, and warns when HiGHS used about one although
  more threads were asked for.
- `--resume` solves a stored result again unless its record names the same solver version and the same options. The
  records from before this change name neither, so all of those results are solved again and replaced: give such a run an
  `--out` file of its own to keep them.
- `benchmarks/requirements.txt` pins the versions of the published runs (HiGHS 1.15.1, SCIP 10.0.2). It needs Python 3.12
  or newer.

**A wheel for Linux on ARM.** From this release on `pip install popso` installs a ready wheel on Linux on ARM (aarch64)
with glibc 2.28 or newer, as it does on Linux on x86-64. Before, pip built popso from source there. The wheel is built
with gcc 14 on an ARM machine and tested there before the upload: a small LP, MILP and QP with known answers, through the
command and through Python.

**Benchmarks: the models popso was developed on, and a set it was not.** `benchmarks/sets/dev_models.txt` lists the
1,832 public models that popso was developed on, among them the 285 MIPLIB models named below.
`benchmarks/sets/heldout.txt` is a held-out set of 31 older MIPLIB models that popso had never been run on when the set
was fixed (2026-12-31). `benchmarks/miplib/download.py --heldout` fetches it; its rules are in `benchmarks/README.md`.
Nothing changes in the solver.

**Known issues:**
- The wrong answers on quadratic models that v0.28.0 lists are cured on the models that they were found on, but for the
  three kinds below. Each cure has a switch, named with its item above. What they cost is named there too: some models
  that are unbounded, or that have a form that is almost convex, now end without an answer.
- Three kinds of wrong answers stay or are new. All were found on small models built to look for faults:
  - *A second-order cone with a constant*, as in v0.28.0. A quadratic constraint with a very large right-hand side that
    is a cone up to a constant is read as the cone, and the constant is dropped: a constructed model with a side of 1e12
    ends at 1, and its optimum is 3. `MILP_CONE_REST=1` avoids it.
  - *A quadratic constraint or objective that misses convexity by less than 1e-10 of its diagonal.* It is still treated
    as convex, as in v0.28.0: minimize `y - x` with `x^2 - 2.0000000001 x y + y^2 <= 4` and `x`, `y` between 0 and
    1,000,000 ends at -2, and the optimum is -10.198. Of 81 constructed models of this kind 40 end wrong, and 34 did
    before this version's changes; the 6 more are the next kind. We know no switch that avoids it in every case;
    `MILP_CONIC=0` together with `MILP_OA_INT_NLP=0` does here.
  - *New in this version: OPTIMAL, but a better solution exists, where v0.28.0 ended NUMERIC.* On a model with
    whole-number variables and an objective that misses convexity by less than 1e-10 of its diagonal, popso's linear
    approximation can cut off the optimum. v0.28.0 noticed on some of them that its own first solution was better than
    the bound, and gave no answer. With `MILP_START_CHECK=1` that solution no longer counts, and the answer is the worse
    one: -5.49992 for an optimum of -8 on one of them. It happens on 6 of 20 such models. `MILP_START_CHECK=0` brings
    the NUMERIC back.
- With `--deterministic` and several threads, the answer for an unbounded quadratic model whose convex constraints are
  switched by binaries can differ from run to run: UNBOUNDED in one, no answer in another. Of 10 small constructed
  models of this kind, 5 ended without an answer in some of 20 equal runs with 4 threads. No wrong answer was seen. With
  one thread (`--threads 1`) all 10 end UNBOUNDED.
- `--deterministic` does not repeat exactly on some other quadratic models either, as v0.27.0 lists it for QPLIB_10021,
  QPLIB_5577 and QPLIB_10051. One cause is a heuristic for nonconvex models that stops by the clock;
  `MILP_QUAD_FIX_WORK=2` gives it a share of the work instead.
- On a model with integer variables and a convex quadratic objective the reported bound can lie above the optimum by up
  to the gap (1001.2 for an optimum of 1001.16). The solution is right within the gap. `--gap 0` gives the exact optimum
  there.
- Quadratic constraints far from the origin are not always answered: of the sets of 594 and 2,407 models that v0.28.0's
  notes name, 3 and 583 end without an answer. None is answered wrongly.
- A model with one long convex quadratic constraint that has no solution can take much longer and much more memory than
  in v0.27.0: constructed ones over 4,097 and 16,385 columns 7 and 30 seconds and 0.5 and 1.7 GB, without an answer. Up
  to about 2,080 columns `MILP_OA_SIDE_EXACT=2` has shortened it. `MILP_OA_SIDE_EXACT=0` is the way back.
- With `MILP_CONIC_SPARSE=1` (opt-in) a convex constraint with cross terms and 4,000 to 8,000 columns can take as long
  as the time limit and 0.5 to 1.6 GB of memory.
- A short time limit can still be overrun on large models, in the steps after presolve: of 241 public models five ended
  1.1 to 3 seconds after a limit of 5 seconds. neos-4984115-canche, named in v0.28.0's list, keeps it now.
- supportcase34 takes 1.3 and 1.7 times the work on two seeds and is not solved within a work limit of 2e11 on the
  third, and neos-3118745-obra is not on one seed of three. `MILP_LEVEL_CLIMB=0` is the way back for both.
- neos-933966 takes 19 to 32 s at 4 threads, and v0.28.0 20 to 39 s in the same measurement. It is still slower than in
  v0.22.0, which took 9 to 14 s in v0.23.0's measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves
  it at the root again.
- netdiversion takes 66, 85 and 61 s at 4 threads on the three seeds, and v0.28.0 62, 70 and 63 s in the same
  measurement; neos-2978193-inde takes 24, 28 and 9 s, and v0.28.0 21, 15 and 12 s. Both were faster in v0.27.0, as
  v0.28.0's notes list it. In the deterministic runs both versions search the same number of nodes on each of them.
- supportcase33 is solved at 4 threads on one of the three seeds, as by v0.28.0, on another one. v0.23.0 solved it on two.
  `MILP_CDS_PROVE=0` turns off v0.24.0's second search, which takes a part of the threads' time there.
- rd-rplusc-21 has no solution at the time limit of 120 seconds on any of the three seeds at 4 threads. v0.28.0 has one
  on all three in the same measurement, and on two of three in its own. Neither version solves the model there. On
  twelve other seeds, with 600 seconds on other machines, this version has a solution on 8, and on 9 with its seventeen
  changes at their old values; one of those 9 runs solved the model. We read the difference as chance.
- momentum1 has no solution at the time limit on seed 3 at 4 threads, where v0.28.0 has one. Neither version solves it
  on any seed. In the deterministic runs both search the same number of nodes on it.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it, and blp-ic98 is slower at 8
  threads than in v0.24.0, as v0.25.0 lists it. Neither was measured again.
- The three points that v0.26.0 lists for models solved part by part (`MILP_BLOCK_SPLIT=1`) stay. They were not measured
  again.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions, with a solution each time. In the
  deterministic runs, with a limit of 3000 MB, neos-5114902-kasavu and neos-848589 end with MEMORY_LIMIT on all three
  seeds and neos-5049753-cuanza and savsched1 on one, the same runs as in v0.28.0.
- The other known issues stay as v0.28.0 and the releases before it list them. Of the 38,000 linear models built to
  break the solver 291 are answered wrongly, the same ones as in v0.28.0.

## v0.28.0 — 2026-12-31

Six more small defaults change. Each acts on few models: four of them solve six MIPLIB 2017 models that v0.27.0 does not
solve within the same limits, and two turn wrong answers on models with quadratic constraints into right ones or into no
answer. On the benchmark set at 4 threads the time is 3% less than v0.27.0's. All of that is on six models; on the other 234
the time is the same.

Unless a line says otherwise, the numbers given with each change are from development versions after v0.26.0, the switch on
against off. The MIPLIB 2017 models ran with 4 threads, `--deterministic`, seeds 1 to 3, a work limit of 2e11 and 3 GB of
memory. The models named as solved are the ones that the changes were found and built on. What a change costs is named with
it.

The known issues at the end name several kinds of wrong answers on quadratic models. Some of them are not in v0.27.0's
list; v0.27.0 has these faults too.

**An UNBOUNDED answer of a model with convex quadratic constraints needs a point that holds, except with second-order
cones.** Some infeasible models with quadratic constraints and large numbers were answered UNBOUNDED: the direction
without end was proven, but the point it started from missed a constraint. Now a model without second-order cones is
answered UNBOUNDED only with a point that holds every constraint within 1e-6 and has integers in the integer columns,
INFEASIBLE if it is proven that there is no point, and INF_OR_UNBD if neither is found within the time limit. A model
with second-order cones can still end UNBOUNDED on the conic method's certificate alone, without a point, and then also
where it is infeasible. `MILP_QUAD_RAY_POINT=2` is now the default (opt-in in v0.27.0); `0` gives the old behaviour.

- Of 120 pairs of small constructed models all 43 right UNBOUNDED answers stay, none is wrong, and 39 of 42 infeasible
  models that ended INF_OR_UNBD end INFEASIBLE. Four infeasible models that ended UNBOUNDED end INFEASIBLE (two are the
  test models t1010_inf_r993_156 and t1010_inf_r993_270).
- The search for a point takes time. At a time limit of 2 seconds five dense constructed models with 950 to 1,400
  columns (d950-1, d950-2, d1400-1, d1400-2, d1020-r2) end INF_OR_UNBD instead of UNBOUNDED.

**Quadratic constraints far from the origin.** popso solves a model with convex quadratic constraints by linear
approximations of them. Where the variables are large and the constraint's own side is small, such as `(x - y)^2 <= 1`
around a billion, the rounding of these approximations was larger than the side: feasible points were cut off, and
points far outside were accepted. Now both sums are carried without rounding error, and the relaxation is solved once
more in variables measured from its own solution, which can also prove that the model has no solution. If the search
still ends without a solution, its nearest point is moved onto the constraints. `MILP_OA_SIDE_EXACT=1` is now the
default (opt-in in v0.27.0); `0` gives the old behaviour.

- On three sets of 594, 2,407 and 130 small constructed models the right answers rise from 336, 1,179 and 73 to 591,
  1,682 and 108. None of these right answers is lost, and none becomes wrong. These counts leave out the models that are
  UNBOUNDED: with this change and the one above together, one of the 116 such models of the second set that were
  answered right (F-9562-136) ends INF_OR_UNBD instead.
- Two results in the notes of v0.27.0 change with it. The four constructed infeasible models named there with
  `MILP_QC_SIDE_CAP=1` end INFEASIBLE instead of NUMERIC, and the solution of the test model t1010_freem_r993_231, named
  with `MILP_OA_START_HOLDS=1`, has an objective within 1e-4 of the optimum instead of 1e-9.
- On a long row it costs time and memory: a constructed model with one sparse convex row over 2,049 columns takes 1.8
  seconds and 0.5 GB instead of 0.03 seconds and 0.09 GB (the answer was wrong before and is right now), and with
  `MILP_CONIC_SPARSE=1` one over 4,097 columns 3.3 seconds and 0.9 GB instead of 0.04 seconds and 0.02 GB (without an
  answer before). Where such a model has no solution and popso does not find the proof, the cost can be higher: three
  models over 2,049 columns with coefficients of two decimals take 16 to 20 seconds and 0.7 GB instead of 0.1 seconds and
  0.15 GB, without an answer both times. Longer rows without a solution cost more; see the known issues.

**Presolve adds the sums of products with an exactly-one constraint.** Where a model has the products `y_i = x z_i` of a
variable `x >= 0` with every member `z_i` of an exactly-one constraint, the sum of the `y_i` is `x`, which its LP
relaxation does not know. Presolve now adds that equation, only where the constraints fix every product exactly.
`MILP_PRODUCT_PARTITION=3` is now the default (opt-in in v0.27.0); `0` gives the old behaviour, and so does the name
`product_partition` in `MILP_PRESOLVE_OFF`. Levels 1 and 2 also add inequalities where a model states one side of its
products.

- neos-4300652-rahue is solved on all three seeds, with 4 threads and with 2, without the switch on none.
- neos-3755335-nizao, solved with it and without it, takes 33% to 55% more work.

**Branching on sums of integer variables.** Where many integer variables can stand in for each other, a branch on one of
them changes little, but a branch on their sum does. popso now reads such sums off the constraints that also have
continuous variables, tries them once at the root LP with a fixed limit on the effort, and adds the ones that beat the
best single variable to the model as integer variables. A model without such a sum is searched as before. The log has a
line with the number of sums added. `MILP_SUM_COLS=3` is now the default (opt-in in v0.27.0); `0` gives the old behaviour.

- sct2 (with 4 threads and with 2) and opt1217 are solved on all three seeds, without the switch on none.
- fiball, solved with it and without it, takes 1.3 to 2.4 times the work with 4 threads and 1.5 to 3.0 times with 2.
- exp-1-500-5-5 takes about 1.2 times the work: sums are tried on it and none is added.
- neos-574665 goes both ways: of nine seeds 2 are solved without the switch and 4 with it, and neither of those 2 is
  among the 4.

**The decisions before the flows.** In many network design and location models a few integer variables decide what is
opened, and once they have values the many others (flows, assignments) form a network, whose LP relaxation has a
whole-number optimum by itself. popso now looks for such a split and, where the first group is at most a tenth of the
integer variables, branches on it as long as one of its variables is fractional, and on the others only after that. Only
the order of branching changes, not what is proved. Linear models only; where the order is in use the log has a line
with the sizes of both groups. `MILP_BRANCH_NET=1` is now the default (v0.27.0 does not have this switch); `0` gives the
old behaviour.

- neos-1324574 is solved on all three seeds, without the switch on none.
- neos-827015 (seed 1) is not solved to the end with it or without it, and its solution at the limit is worse with it:
  2.4555 instead of 2.3196, to be minimized.

**The step of the objective in two more cases.** If the optimum can only be a multiple of some number, a node whose
bound is less than one step below the best solution can be dropped. popso knows this for integral costs, where the step
is 1, and now also finds the step where the costs of the integer variables are fractions with a common divisor (0.1,
0.2, 0.5), and where the objective is on continuous variables whose constraints otherwise have integer variables only
(minimize `z` with `z >= 160 x + 320 y`). The log says which step is in use. A solution whose objective is a little
above a multiple counts as that multiple only within rounding error. `MILP_OBJ_STEP=4` is now the default (v0.27.0 does
not have this value); `0` gives the old behaviour.

- nsrand-ipx and neos-948346 are solved on all three seeds, without the switch on none.
- Six other models with such a step (b-ball, neos-3696678-lyvia, neos-807639, neos-953928, neos-954925, neos-956971) are
  solved on every seed with it and without it, with 0.5% more work in all, from 14% less to 1.5% more by model; the most
  is neos-807639's, 9% more on one of its seeds.
- neos-2746589-doon takes 0.86 times the work on one seed and 1.43 times on another (2 threads).

**Speed at 4 threads: 3% less time, all of it on six models.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1
to 3, 120 s, 4 threads, a gap of 1e-6, the same machine, Linux x86-64 on an AMD EPYC 4465P, `--mem-limit 8192`) the time
against v0.27.0 is 0.969 [0.945, 0.991] (90% interval; shifted geometric means 28.3 s and 29.2 s). 360 of 720 runs are
solved against 348 (120 on each of the three seeds against 116, 114 and 118), none is answered wrong and none crashed. The
versions were not compared at 8 threads.

- The gain is on models that the changes were found or tried on, with the same seeds. On other models it can be smaller, or
  there can be none.
- sct2 and neos-4300652-rahue are solved on all three seeds, in 8 to 18 s and in 20 to 22 s, and by v0.27.0 on none. mas76
  takes less than 1 s instead of 7 to 8 s, mcsched 22 to 27 s instead of 69 to 81 s, and roll3000 10 to 15 s instead of 11
  to 25 s. mas74 is solved on all three seeds (76 to 82 s), and by v0.27.0 on one.
- Without sct2 and neos-4300652-rahue the time is 0.985 [0.969, 0.999], with 354 of 714 runs solved against 348. Without all
  six it is 0.999 [0.993, 1.006], with 342 of 702 against 338. The six were picked out after the result was known.
- nexp-150-20-8-5, where sums of variables are added, takes 32 to 35 s instead of 24 to 32 s.
- Among the 220 models on which none of the six changes acts, one run is lost (supportcase33 on seed 3) and five are gained:
  supportcase33 on seed 1, neos-3216931-puriri, neos-631710 and tbfp-network on seed 2, lectsched-5-obj on seed 3. This is
  within chance: a search with several threads does not repeat exactly.

**Deterministic runs: 371 of 720 runs solved against 365.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no run that v0.27.0 solves is lost. The
six new runs are neos-4300652-rahue and sct2 on each seed. The runs that both versions solve take 5.8% less work in all; half
of that is mcsched, and most of the rest mas74 and roll3000. By model the work is 0.97 [0.93, 1.00] (128 models, 90%
interval), so for a typical model this is no gain beyond chance.

- More than 1.2 times the work on a seed: fiball, exp-1-500-5-5, neos-2746589-doon and swath3 (one seed; the other two take
  0.5 and 0.7 times).
- At the work limit 50v-10 has a worse solution on all three seeds. gmu-35-40 has a worse one on two seeds and a better one
  on the third, csched007 a worse one on one seed and a better one on two.

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), one
thread each, no answer is wrong and none is lost. Two test models that ended NUMERIC end OPTIMAL, and QPLIB_8815 has a
solution at the limit where it had none. At the limits QPLIB_3745 and QPLIB_3678 have a worse solution than with v0.27.0,
QPLIB_3857, QPLIB_7579 and QPLIB_10007 a better one. The work is the same (between 0.999 and 1.006 by set). The models with
cones were not timed again.

- With a work limit QPLIB_10035 and QPLIB_10036 take 2 to 2.5 times as long as before (`MILP_OA_SIDE_EXACT`): the conic
  method's work is not counted in Work by default (`MILP_QP_WORK=1` counts it). A time limit is kept as before.

**Opt-in: presolve keeps interchangeable parts of a model interchangeable.** Probing strengthens constraints by adding
entries to them, best first, up to a limit. Where a model consists of equal parts, the limit could strengthen some of the
parts and leave the others as they were; they were then no longer equal, and the search could not use the symmetry. With
`MILP_LIFT_SYM=1` presolve stops earlier in that list, where the parts stay equal, or leaves the step out if there is no
such place. It never adds more entries than without the switch. The log has a line with the numbers where it acts. It
stops at the time limit, and does nothing with `--symmetry off`. In deterministic runs of development versions after
v0.26.0 (seeds 1 to 3, 4 threads, a work limit of 2e11) no-ip-64999 and no-ip-65059 (MIPLIB 2017, both infeasible) end
INFEASIBLE on all three seeds, and on none without it. These are the models that it was built on. A single run of
another model can take much longer or much less time with it. Off by default.

**Opt-in: cutting stock and bin packing by whole fillings of a bin.** For a model that has one integer variable per item
and bin (`sum of size * x <= capacity * y` for each bin, a demand for each item, and the number of open bins minimized),
`MILP_PATTERN_BOUND=1` proves a lower bound on the number of bins from the fillings that a bin can hold (Gilmore and
Gomory), in integer arithmetic, and adds it as one row. It also looks for a solution made of such fillings. Every bin must
have the same cost, and the sizes and capacities at most four decimals; any other model is left as it is. The log has a
line with the bound and the number of bins of the solution. neos-3530903-gauja (optimum 168) and neos-3426085-ticino
(optimum 225), both MIPLIB 2017, are solved with it at the first node on seeds 1 to 3, and without it on none of them (4
threads, `--deterministic`, a work limit of 2e11, 3 GB of memory). Off by default.

**Known issues:**
- Five kinds of wrong answers that v0.27.0 lists. This version does not cure them, but for one case of the second:
  - *OPTIMAL, but a better solution exists*, where a continuous variable with a whole-number cost stands in a quadratic
    constraint or a product, and with two or more threads in a model with integer variables, a convex quadratic objective and
    linear constraints. The answer can be wrong by less than one unit of the objective. `MILP_NO_IMPLINT=1` avoids it. Linear
    models do not have it.
  - *INFEASIBLE with a start that violates a constraint.* Give a quadratic model no start (`--start`, `popso_set_start`,
    Python's `set_start`), or one that meets every constraint. With another start, models with a product of two variables or a
    nonconvex objective can end INFEASIBLE although they have a solution. So can a model with integer variables, a convex
    quadratic objective and linear constraints, with two or more threads; there `MILP_MIQP_RACE=0` or `--deterministic`
    avoids it as well. A model whose only quadratic part is a convex constraint is not affected any more. Linear models do
    not have this fault.
  - *INFEASIBLE without a start*, rarely, on models with products of variables. `MILP_SPATIAL_FIX=0` avoids it.
  - *UNBOUNDED for a model with an optimum*, where a product of two variables stands beside a convex quadratic constraint that
    a binary switches. `MILP_OA_CONE_IMPL=0` avoids the wrong answer, but the example in v0.27.0's list then ends at the time
    limit, with the right solution. More rarely it happens without a binary, where the bounds of a product's factors are
    almost equal (closer than about 1e-9). Making them equal avoids it.
  - *A `BV` line in an MPS file beside another bound of the same variable.* Leave the `BV` line out and mark the variable as
    an integer instead.
- Four kinds of wrong answers that v0.27.0 has too and does not list. All were found on small models built to look for faults:
  - *Constraints switched by binaries, without a product.* A model with two or more constraints such as `x^2 <= 2 t b`, each
    switched by its own binary `b`, can end OPTIMAL with a solution that is not the best, or OPTIMAL although it is unbounded.
    For example, minimize `0.75 x - 1.5 y + 2 t + 0.75 u + s + b + 0.75 c` with `2 x^2 + y^2 <= 2 t b`, `u^2 <= 10 s c`,
    `y, t, s >= 0`, `x` and `u` free and `b`, `c` binary ends at 1.3437, and the optimum is -0.65625. We know no switch that
    avoids it in every case: `MILP_OA_CONE_IMPL=0` gives the right answer here, and not on another such model.
  - *An infeasible model answered UNBOUNDED*, where a second-order cone leaves a direction that costs nothing. Of 80 such
    infeasible models without integers 75 are answered so, and of 40 with integers none. `MILP_CONIC=0` avoids the wrong
    answer on all of them; most then end INF_OR_UNBD.
  - *A quadratic constraint or objective that is almost convex.* If it misses convexity by less than about 1e-6 of its
    diagonal, it is treated as convex, and the answer can be INFEASIBLE or a worse solution called OPTIMAL. For example,
    minimize `y - 1.01 x` with `x^2 - 2.00000009 x y + y^2 <= 4` and `x`, `y` between 0 and 100000 ends at -1001.9955, and
    the optimum is -1030.0621. Models with and without integers are affected. We know no switch that avoids it in every case;
    `MILP_CONIC=0` together with `MILP_OA_INT_NLP=0` does here and for some other constraints.
  - *A second-order cone with a constant.* A quadratic constraint with a very large right-hand side that is a cone up to a
    constant is read as the cone, and the constant is dropped: a constructed model with a side of 1e12 ends at 1, and its
    optimum is 3.
- On a model with integer variables and a convex quadratic objective the reported bound can lie above the optimum by up to the
  gap (1001.2 for an optimum of 1001.16). The solution is right within the gap. `--gap 0` gives the exact optimum there.
- Quadratic constraints far from the origin are not always answered: of the sets of 594 and 2,407 models above 3 and 583 end
  without an answer. None is answered wrongly.
- A model with one long convex quadratic constraint that has no solution can take much longer and much more memory than in
  v0.27.0 (`MILP_OA_SIDE_EXACT`). Constructed ones over 2,049, 4,097 and 16,385 columns take 17 to 21 seconds and 0.7 GB, 7
  seconds and 0.5 GB, and 29 seconds and 1.7 GB, or their time limit, which is kept; v0.27.0 gave up within 0.2 seconds.
  Neither has an answer. `MILP_OA_SIDE_EXACT=0` is the way back.
- With `MILP_CONIC_SPARSE=1` (opt-in) a convex constraint with cross terms and 4,000 to 8,000 columns can take as long as the
  time limit and 0.5 to 1.6 GB of memory.
- `--deterministic` does not repeat exactly on every quadratic model, as v0.27.0 lists it for QPLIB_10021, QPLIB_5577 and
  QPLIB_10051. One cause is a heuristic for nonconvex models that stops by the clock (it fixes variables and solves the rest).
- neos-4984115-canche does not keep a short time limit: with `--time-limit 5` it ends after 40 to 43 seconds, in presolve.
  v0.27.0 does the same.
- neos-933966 takes 22 to 34 s at 4 threads, and v0.27.0 10 to 43 s in the same measurement. It is still slower than in
  v0.22.0, which took 9 to 14 s in v0.23.0's measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at
  the root again.
- netdiversion takes 98, 65 and 48 s at 4 threads on the three seeds instead of 45, 50 and 50 s, net12 101, 108 and 59 s
  instead of 82, 73 and 101 s, and neos-2978193-inde 21, 18 and 9 s instead of 17, 14 and 9 s. In the deterministic runs both
  versions search the same number of nodes on each of them.
- supportcase33 is solved at 4 threads on one of the three seeds, as by v0.27.0, on another one. v0.23.0 solved it on two.
  `MILP_CDS_PROVE=0` turns off v0.24.0's second search, which takes a part of the threads' time there.
- rd-rplusc-21 has no solution at the time limit on seed 2 at 4 threads, as in v0.27.0, and cmflsp50-24-8-8 none on seed 3,
  where v0.27.0 has one. Neither version solves them on any seed.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it, and blp-ic98 is slower at 8 threads
  than in v0.24.0, as v0.25.0 lists it. Neither was measured again.
- The three points that v0.26.0 lists for models solved part by part (`MILP_BLOCK_SPLIT=1`) stay. They were not measured again.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions, with a solution each time. In the
  deterministic runs, with a limit of 3000 MB, it does so too, as does neos-848589; neos-5049753-cuanza and savsched1 do on one
  seed, as in v0.27.0.
- The other known issues stay as v0.27.0 and the releases before it list them. Of the 38,000 linear models built to break the
  solver 291 are answered wrongly, the same ones as in v0.27.0.

## v0.27.0 — 2026-12-31

Six small defaults change. Each acts on few models: one solves a MIPLIB 2017 model that v0.26.0 does not solve within the
same limits, one repairs solutions that were thrown away, and four turn wrong answers on quadratic and unbounded models
into right ones or into `NUMERIC`. On the other models of the benchmark set the time is the same, and no speed is claimed.
Unless a line says otherwise, the numbers given with each change are from development versions after v0.26.0, the switch on
against off.

The known issues at the end name five kinds of wrong answers that were found after v0.26.0. They are in this version and
in earlier ones, each with a way to avoid it.

**Correction: in the published MIPLIB comparisons HiGHS searched the tree with one worker, not with four.** HiGHS 1.15.1
ran with `threads=4` but without its option `parallel`, and it then uses one worker for its tree search; popso searched
with 4 threads. README.md, BENCHMARKS.md and the plots now say so. The numbers stand as measured, and a rerun with
`parallel=on` follows.

- Affected are the results of HiGHS on the 63 instances (53 solved), the 43 hard ones (12 solved) and the 240 of the
  benchmark set (71 solved; 63 and 74 in earlier runs), popso's lead over them, and the entries below, from v0.1.0 to
  v0.11.0, that give these results.
- Not affected are the comparisons on generated and on quadratic models, which ran with 1 thread, and popso's own results.

**A sub-MIP's solution that is slightly off is repaired.** A solution found by a heuristic's smaller problem (a sub-MIP)
can miss a constraint by a little more than the tolerance of 1e-6 once it is carried back through that problem's
presolve, and was then dropped. Now its continuous variables are first solved again with the integers fixed, in the
presolved smaller problem at a tolerance of 1e-9 and, if that is not enough, in the smaller problem before its presolve;
it is kept if it then holds. The log has a line with the number repaired and dropped, if there was any.
`MILP_SUBMIP_REPAIR=1` is now the default (v0.26.0 does not have this switch); `0` gives the old behaviour.

- On transportmoment (MIPLIB 2017) a solution is found on all three seeds, without the repair on one of them (4 threads,
  `--deterministic`, seeds 1 to 3, a work limit of 3.2e11, 3 GB of memory, a gap of 1e-6). It is not solved to the end.
- istanbul-no-cutoff and uccase12 (a work limit of 2e10) have a solution on every seed with it and without it, and none
  is worse with it. These are models that the change was found and built on.
- In the 720 deterministic runs below it acts on 9, of five models. uccase12 (all three seeds) is solved with 3 to 9% less
  work and supportcase7 (one seed) with 35% less. At the work limit rocII-5-11 has a better solution on two seeds and the
  same on the third, and neos-5093327-huahum a worse one on one seed (7090 instead of 6818). On neos-3656078-kumeu a
  solution was tried and dropped, and the search is the same.

**A bound on the peak of a load, only where it says more than the LP relaxation.** For a model that places every job
once and minimizes the largest load of a row, popso can prove a lower bound by a knapsack argument and look for a
placement that meets it. It uses them only if the proven bound is above the LP relaxation's value rounded up; every
other model is left as it is. `MILP_PEAK_LOAD=4` is now the default (v0.26.0 does not have this value); `0` gives the
old behaviour.

- bppc4-08 (MIPLIB 2017), the model that this was built on, is solved on all three seeds (optimum 53), without the
  switch on none (with 2 threads and with 4, `--deterministic`, seeds 1 to 3, a work limit of 2e11, 3 GB of memory).
- On 45 of 45 models generated for the test, of five kinds, it is not used: the bound says no more than the relaxation
  there.

**An answer UNBOUNDED is confirmed in exact arithmetic.** On a bounded linear model whose rows are nearly copies of each
other, popso could take a rounding error for a direction without end and answer UNBOUNDED. Now that direction is checked
in exact arithmetic, and the answer is NUMERIC if it is none. Directions that move thousands of variables are checked
too. Where the check would be too large, or the time limit ends it, the answer stays UNBOUNDED and the log says that it
is not confirmed. `MILP_UNBD_CONFIRM=1` is now the default (v0.26.0 does not have this switch); `0` gives the old
behaviour.

- On two sets of 394 and 363 small constructed models, each solved with and without presolve, 160 and 148 answers were
  wrong, all of them UNBOUNDED; now they are NUMERIC. None of the 389 and 356 right answers is lost.
- On 246 constructed models that are truly unbounded 483 of 492 solves end UNBOUNDED, with the check and without it. The
  other 9 end NUMERIC in both.

**Three changes for quadratic models.** They were measured together, on 3,232 small constructed quadratic models: no
answer becomes wrong, none of the 1,626 right answers is lost, 25 wrong answers become right and 18 become NUMERIC; 45
stay wrong. A wrong answer here is also a solution that misses a constraint by more than 1e-6 relative to its side.

- *A solution far from the origin.* popso accepts a miss of a quadratic model's constraint that rounding explains at the
  size of the constraint's largest term. Far from the origin that excused any miss, and an infeasible model could end
  OPTIMAL. In the outer approximation and in the search for models that are not convex such a miss may now be at most
  1e-6 times 1 plus the size of the constraint's side. A solution that misses by more is moved onto the constraints, and
  if that fails the answer is NUMERIC. Of 1,207 constructed infeasible models 4 ended OPTIMAL (one is the test model
  t0956_sumsq20_g1e-6); now these are NUMERIC, not INFEASIBLE. `MILP_QC_SIDE_CAP=1` is now the default (v0.26.0 does not
  have this switch); `0` gives the old behaviour.
- *INFEASIBLE although a solution is at hand.* The outer approximation could refuse its first solution, still use its
  objective as a cutoff, and end INFEASIBLE. Where that solution meets every constraint the search now runs once more
  without it, and the answer has a solution. The test model t1010_freem_r993_231 ended INFEASIBLE on arm64; now it is
  NUMERIC with a solution whose objective is within 1e-9 of the optimum. `MILP_OA_START_HOLDS=1` is now the default
  (v0.26.0 does not have this switch); `0` gives the old behaviour.
- *Variables in tiny units beside ordinary ones.* A product of a variable in a very small unit and an ordinary one no
  longer keeps the first in its unit. The test model t1010_nc_555107_640_tiny ended OPTIMAL with -14.5456 for a maximum
  of -14.53347; now it has the right one. `MILP_COL_UNIT_QUAD=2` is now the default; `1`, the default of v0.26.0, gives
  the old behaviour.

**Speed at 4 threads: one model solved, the same time on the other 239.** On the 240 models of the MIPLIB 2017 benchmark
set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, the same machine, Linux x86-64 on an AMD EPYC 4465P, `--mem-limit
8192`) the time against v0.26.0 is 0.985 [0.948, 1.008] (90% interval; shifted geometric means 29.2 s and 29.7 s). 345 of
720 runs are solved against 346 (115, 116 and 114 on the three seeds against 113, 117 and 116), none is answered wrong and
none crashed. No speed is claimed, and the versions were not compared at 8 threads.

- The whole difference in time is bppc4-08. It is solved on all three seeds in less than 1 s, and by v0.26.0 on none.
- On the other 239 models the time is 1.004 [0.997, 1.011], with 342 of 717 runs solved against 346. Gained there: blp-ic98
  on seed 1, brazil3 on seed 2, neos-3216931-puriri on seed 1. Lost: brazil3 on seed 1, blp-ic98, neos-631710 and
  tbfp-network on seed 2, net12, supportcase33 and supportcase40 on seed 3. v0.26.0 solved these seven after 80 to 108 s of
  the 120 s. This is within chance: a search with several threads does not repeat exactly, and in the deterministic runs
  both versions search the same number of nodes on each of them. v0.26.0 itself solves 346 runs here and solved 355 in its
  own measurement on the same seeds.

**Deterministic runs: 365 of 720 runs solved against 362.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no run that v0.26.0 solves is lost. The
three new runs are bppc4-08 on each seed. Five models search another tree on at least one seed, bppc4-08 through the bound
on the peak and the other four through a repaired solution. On the 127 models that both versions solve on some seed the
work is the same (0.9985 [0.9962, 1.0000], 90% interval).

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), one
thread each, every model ends with the same status and the same objective as in v0.26.0: no answer is wrong and none is
lost. The three changes for quadratic models act on models built to be hard for them, and on none of these. The models with
cones were not timed again.

**Opt-in: a level of `MILP_PRODUCT_PARTITION` that adds equations only.** Where a model has the products `y_i = x z_i` of
a variable `x >= 0` with every member `z_i` of an exactly-one constraint, the sum of the `y_i` is `x`, which its LP
relaxation does not know. With `MILP_PRODUCT_PARTITION=3` presolve adds that equation, and only where the constraints fix
every product exactly; levels 1 and 2 also add inequalities where a model states one side of its products. Off by default.

**Opt-in: branching on sums of integer variables.** Where many integer variables can stand in for each other, a branch on
one of them changes little, but a branch on their sum does. With `MILP_SUM_COLS=3` popso reads such sums off the
constraints that also have continuous variables, tries them once at the root LP with a fixed limit on the effort, and adds
the ones that beat the best single variable to the model as integer variables. A model without such a sum is searched as
before. The log has a line with the number of sums added. Off by default.

**Opt-in: more work on better solutions while the best one is poor.** During the search popso solves smaller copies of
the model, with many variables fixed, around its best solution. Normally they get a small part of the work, whatever the
gap. With `MILP_LNS_POOR=0.25` they may use up to that share of it (here a quarter) as long as the gap is above 10% and
the search has been running for a while, and they may leave more variables free than usual when the smaller copies hold
nothing better. Once the gap is 10% or less, no further call gets the larger share, but the search does not go back to
what it is without the switch: the work already used and the lower number of fixed variables still count, and popso can
then try fewer of the smaller copies than it would without the switch. It is for runs that end at a limit with a poor
solution: a model that is solved to the end can take longer with it. In deterministic runs of a development version after
v0.26.0 (55 models of the MIPLIB 2017 benchmark set, seeds 1 to 3, 4 threads, a work limit of 2e11) the solution at the
limit was on average slightly closer to the best known one (a mean gap of 0.154 instead of 0.157), the same 66 of 165
runs were solved, and those took 3% more work in all, single runs up to 14% more. Off by default.

**Known issues:**
- Five kinds of wrong answers were found after v0.26.0, most of them on small models built to look for faults. All five are
  in v0.26.0 and in earlier versions too, and this version does not cure them:
  - *OPTIMAL, but a better solution exists.* `MILP_NO_IMPLINT=1` avoids it. It can happen where a continuous variable with a
    whole-number cost stands in a quadratic constraint or a product: the answer can then be wrong by less than one unit of
    the objective. For example, minimize `z` with `z >= 0.1 u^2 + 0.15 v^2`, `u v <= 0.5`, `u + v >= 1.5` and
    `0 <= u, v <= 3` ends at 0.3375, and the optimum is 0.1375. With two or more threads a model with integer variables, a
    convex quadratic objective and linear constraints can have it too. Linear models do not.
  - *INFEASIBLE with a start that violates a constraint.* Give a quadratic model no start (`--start`, `popso_set_start`,
    Python's `set_start`), or one that meets every constraint. With another start, models with a product of two variables, a
    nonconvex objective or a convex quadratic constraint can end INFEASIBLE although they have a solution. So can a model with
    integer variables, a convex quadratic objective and linear constraints, with two or more threads: a portfolio of 40
    assets, started from the best portfolio for a lower return target, ended INFEASIBLE. There `MILP_MIQP_RACE=0` or
    `--deterministic` avoids it as well. Linear models do not have this fault.
  - *INFEASIBLE without a start*, rarely, on models with products of variables. `MILP_SPATIAL_FIX=0` avoids it. popso refuses
    a first point that it found itself, but keeps the point's objective as a limit. This happened on 12 of 1,500 models built
    for it, with fractions in the data, and on none of 1,200 with whole numbers. 5 of the 12 have an exact solution, the
    other 7 one within the tolerance of 1e-6.
  - *UNBOUNDED for a model with an optimum*, where a product of two variables stands beside a convex quadratic constraint that
    a binary switches: `min t - x + 7 b` with `x^2 <= 100 t b`, `u v <= 0.5`, `t >= 0` and `u`, `v` between 0 and 1 has the
    optimum -18. `MILP_OA_CONE_IMPL=0` avoids the wrong answer, but this model then ends at the time limit, with the right
    solution. More rarely it happens without a binary, where the bounds of a product's factors are almost equal (closer than
    about 1e-9). Making them equal avoids it.
  - *A `BV` line in an MPS file beside another bound of the same variable.* Leave the `BV` line out and mark the variable as
    an integer instead. After `FX 0` and then `BV` popso uses the bounds 0 and 1 without a warning, and so solves another
    model. One public model is known to have such lines, model 23 of the public set of the 2027 MIP competition: popso
    reports solutions of it, and it has none. After `BV` and then `UP 5` the bounds are 0 and 5, but where such a variable
    has a square in the objective the answer can be a wrong optimum.
- What the changes for quadratic models do not cure:
  - Constraints far from the origin (`(x - y)^2 <= 1` around a billion) can still give a wrong answer. Of 594 small feasible
    models built for this 35 are answered wrongly: 30 are OPTIMAL with a wrong objective, 5 INFEASIBLE.
  - An infeasible model with convex quadratic constraints and large numbers can still be answered UNBOUNDED: the direction
    without end is proven, but the point it starts from misses a constraint. Four constructed test models are.
  - Two switches for the first two points are in this version, `MILP_OA_SIDE_EXACT=1` and `MILP_QUAD_RAY_POINT`. They are not
    finished and stay off.
  - An answer OPTIMAL can have become `NUMERIC` where the objective was right within its tolerance and the solution missed a
    constraint by more than 1e-6 relative to its side: six constructed models, by 5e-5 to 0.1.
- `--deterministic` does not repeat exactly on every quadratic model. In six runs of QPLIB_10021 (one thread, a work limit of
  5e9) the bound at the limit was 0 in two and 7265.1 in four, with the new defaults and with the old ones alike. On
  QPLIB_5577 and QPLIB_10051 only the number of LP iterations changes from run to run.
- neos-631710, supportcase33 and tbfp-network are solved at 4 threads on none of the three seeds, and by v0.26.0 on one each
  (see above: within chance; it was not tested again). v0.23.0 solved supportcase33 on two. `MILP_CDS_PROVE=0` turns off
  v0.24.0's second search, which takes a part of the threads' time there.
- rd-rplusc-21 has no solution at the time limit on seed 3 at 4 threads. v0.26.0 has one there, and solves the model on no
  seed either.
- neos-2978193-inde takes 14, 17 and 31 s at 4 threads on the three seeds instead of 9, 29 and 13 s. In the deterministic
  runs both versions search the same number of nodes on it.
- neos-933966 is still slower than in v0.22.0: it takes 22 to 37 s at 4 threads, and v0.22.0 took 9 to 14 s in v0.23.0's
  measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at the root again.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it. It was not measured again.
- blp-ic98 is slower at 8 threads than in v0.24.0, as v0.25.0 lists it. It was not measured there again. n2seq36q, listed
  there for 4 threads, takes 19 to 41 s in these runs, and v0.26.0 20 to 41 s.
- The three points that v0.26.0 lists for models solved part by part (`MILP_BLOCK_SPLIT=1`) stay: a large objective constant
  at the default gap, small node limits, and parts that are numerically hard by themselves. They were not measured again.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions, on seed 2 without a solution, where
  v0.26.0 has one. In the deterministic runs, with a limit of 3000 MB, it does so too, as does neos-848589;
  neos-5049753-cuanza and savsched1 do on one seed, as in v0.26.0.
- The other known issues stay as v0.26.0 and the releases before it list them. Of the 38,000 linear models built to break the
  solver 291 are answered wrongly, the same ones as in v0.26.0.

## v0.26.0 — 2026-12-29

One default changes: a model that falls into independent parts is solved part by part. This solves three MIPLIB 2017
models that v0.25.0 does not solve within the same limits, and a fourth much sooner. Few models have such parts, and the
others are searched as before. An interrupted solve can also end with another status.

**A model that falls into independent parts is solved part by part.** After presolve popso looks for groups of variables
that share no constraint with each other. If at least two groups have integer variables and none has more than 90% of
them, each group is solved as a model of its own, the smallest first, and not all of them in one search tree. The
solutions are put together, and the answer is OPTIMAL only if the whole objective is within the gap asked for. The log
has a line for the split and one for each group. `MILP_BLOCK_SPLIT=1` is now the default (v0.25.0 does not have this
switch); `0` gives the old behaviour.

- It was compared with v0.25.0 on 13 MIPLIB 2017 models that are split (4 threads, 300 s, seeds 1 to 3, a gap of 1e-6,
  Linux x86-64 on an AMD EPYC 4465P, `--mem-limit 8192`, and 10000 for neos-4703857-ahuroa). No answer is wrong. These
  are models that the change was found and built on.
  - neos-3075395-nile (4 to 68 s), neos-4703857-ahuroa (8 to 9 s) and neos-5052403-cygnet (74 to 77 s) are solved on all
    three seeds, and by v0.25.0 on none.
  - nsa is solved on all three seeds in at most 1 s. v0.25.0 solves it on one, after 252 s.
  - The other nine are solved by both versions on every seed. The longest of them, ghoulomb4-9-10i, takes 129 to 142 s
    instead of 121 to 145 s.
- Before the release the first four models were also solved in deterministic runs in which the old behaviour does not
  solve them (4 threads, seeds 1 and 2, a work limit of 2e11, 900 s, 3 GB of memory, a gap of 1e-6; development versions
  after v0.25.0). On two other models, ds and bts4-cta, the solution at the limit was worse there on one of the two
  seeds.
- Of the 240 models of the MIPLIB 2017 benchmark set it splits three: n5-3, neos-5052403-cygnet and neos-2746589-doon.
  In the last one it is not the model itself that falls apart, but a smaller one that popso makes from it by adding up
  equal vehicles, and solves on the way.
- Each group first gets a share of a tenth of the time, work and node limits, so that one hard group does not keep the
  others from their turn; the groups still open then share the rest. With `--deterministic` and no work limit the shares
  start smaller and grow, because the work that fits into the time limit is only estimated.
- If a group ends unbounded or `NUMERIC`, the whole model is solved as before, within what is left of the limits. Models
  with quadratic terms are not split.

**Speed at 4 threads: the same time on 240 models.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3,
120 s, 4 threads, a gap of 1e-6, the same machine, `--mem-limit 8192`) the time against v0.25.0 is 0.991 [0.979, 1.002]
(90% interval; shifted geometric means 28.0 s and 28.3 s). 355 of 720 runs are solved against 352 (121, 119 and 115 on
the three seeds against 121, 117 and 114), none is answered wrong and none crashed. No speed is claimed, and the
versions were not compared at 8 threads.

- neos-5052403-cygnet is new on all three seeds, after 52 to 60 s. This is the split. n5-3 takes 2.2 to 2.7 s instead of
  1.6 to 2.4 s.
- On the 237 models that are not split the time is 0.994 [0.984, 1.004], and both versions solve 346 of 711 runs. Gained
  there: blp-ic98 and neos-631710 on seed 2, tbfp-network on seed 3. Lost: roi2alpha3n4 on seed 1, tbfp-network on seed
  2, tr12-30 on seed 3. This is within chance: a search with several threads does not repeat exactly. v0.25.0 itself
  solves 352 runs here and solved 344 in its own measurement on the same seeds.

**Deterministic runs: 362 of 720 runs solved against 359.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no run that v0.25.0 solves is lost.
The three new runs are neos-5052403-cygnet on each seed. Only the three models that are split search another tree; two
runs that stop at the work limit end one node earlier, because the look for groups counts as work. On the 126 models
that both versions solve the work is the same (0.9994 [0.9981, 1.0002], 90% interval).

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test),
one thread each, every model ends with the same status as in v0.25.0: no answer is wrong and none is lost. The models
with cones were not timed again.

**Changed: an interrupted solve ends `NUMERIC` if its solution fails the final check.** At its end popso computes the
model's constraints at the solution once more, without rounding error. A solution that this check refuses has long
turned the statuses OPTIMAL and TIME_LIMIT (and the other limits) into `NUMERIC`, `NUMERICAL_ERROR` in the C and Python
interfaces. After Ctrl-C, `popso_interrupt`, `Model.interrupt()` or a stop by the incumbent callback the status stayed
`INTERRUPTED`, with only a warning in the log. Now it is `NUMERIC` there too, and the solution is still returned.

- An interrupted solve whose solution passes the check, or that has none, is `INTERRUPTED` as before.
- In a linear model the check refuses a solution only where a constraint with a term of about 1.7e10 or more is missed
  by more than 1e-6 (or a bound of a variable with a value of that size), so linear models with ordinary numbers see no
  change. In a model with quadratic terms it refuses every miss of more than 1e-6 that rounding does not explain.

**Known issues:**
- New with the split, and seen only on models built for tests, two of them side by side in one model.
  `MILP_BLOCK_SPLIT=0` is the way back for each:
  - A model with an objective constant of 4.6e10, beside an independent second model, is answered 0.035 above its
    optimum at the default gap. With `--gap 1e-6` it is right.
  - At a small node limit a model solved by parts can end without a solution where v0.25.0 has one. This was seen at a
    limit of 40 nodes and not at 400.
  - A model solved by parts can end `NUMERIC` or at the time limit where the undivided solve answers, when one of its
    parts is numerically hard by itself. Of 3,000 such pairs of models this happened in 7, all with nearly parallel
    constraints, and the opposite in 16.
- Four models did worse than with v0.25.0 on one seed of the timed runs with 4 threads. None of them is split, and in
  the deterministic runs both versions search the same number of nodes on each. This is within chance; it was not tested
  again.
  - roi2alpha3n4, tbfp-network and tr12-30 are not solved on one seed each, where v0.25.0 solved them after 88 to 114 s
    of the 120 s. v0.26.0 solves tbfp-network and tr12-30 on the two other seeds (v0.25.0 tbfp-network on one of these),
    and roi2alpha3n4 on none.
  - momentum1 has no solution at the time limit on seed 1. v0.25.0 has one there, and does not solve the model either.
- neos-3381206-awhea takes 9.5, 2.3 and 11.4 s at 4 threads on the three seeds instead of 4.9, 2.6 and 5.8 s. It is not
  split, and in the deterministic runs both versions search the same number of nodes on it.
- supportcase33 is solved at 4 threads on one of the three seeds, after 80 s (by v0.25.0 on the same one, after 104 s).
  v0.23.0 solved it on two. `MILP_CDS_PROVE=0` turns off v0.24.0's second search, which takes a part of the threads'
  time there.
- neos-933966 is still slower than in v0.22.0: it takes 21 to 34 s at 4 threads, and v0.22.0 took 9 to 14 s in v0.23.0's
  measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at the root again.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it; the cause is its default
  `MILP_VI_BINARY_EARLY=1`.
- blp-ic98 is slower at 8 threads than in v0.24.0, as v0.25.0 lists it. It was not measured there again. n2seq36q,
  listed there for 4 threads, takes 15 to 26 s in these runs, and v0.25.0 23 to 30 s.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions. In the deterministic runs, with a
  limit of 3000 MB, it does so too, as does neos-848589; neos-5049753-cuanza and savsched1 do on one seed, as in
  v0.25.0.
- The other known issues stay as v0.25.0 and the releases before it list them. Of the 38,000 models built to break the
  solver 291 are answered wrongly, the same ones as in v0.25.0.

## v0.25.0 — 2026-12-28

Three defaults change. Two of them let fewer threads wait, which saves time at 8 threads and a little at 4. The third
keeps a restarted search from staying in one LP until the time limit, seen on sing44. Each is described below with the
way back to the old behaviour.

**Speed at 8 threads: 6% less time on 71 models.** The time against v0.24.0 is 0.937 [0.903, 0.970] (90% interval;
shifted geometric means 15.5 s and 16.6 s). 117 of 142 runs are solved against 116 (trento1 on seed 2 is new, after 118
of the 120 s), and none is answered wrong. The runs use seeds 1 and 2, 120 s, 8 threads and a gap of 1e-6, one run at a
time, on Linux x86-64 (AMD EPYC 4465P, 12 cores). The 71 models are from the MIPLIB 2017 benchmark set and were chosen by
v0.23.0's runs with 4 threads: the 56 that it solves on at least two of three seeds and that take it 5 s or more, and of
those that it solves on no seed the 15 with the smallest gap.

- The gain is on the 30 models where v0.23.0's root or its threads waited for a second or more in a run with 8 threads.
  There the time is 0.855 [0.803, 0.910], with 54 of 60 runs solved by both versions. The two changes for threads were
  tried on these models before the release. On the other 41 the time is 1.001 [0.970, 1.035], so no gain is shown there,
  though a new default acts on 35 of them.
- Short runs gain more than long ones. The seconds of all 142 runs together are 2.4% fewer (4961 against 5083, with an
  unsolved run counted as 120 s).
- Five models are faster by more than 1.4 times on both seeds: dano3_3, neos-1445765, ns1208400, rmatr100-p10 and
  rococoC10-001000. None is slower by that much on both seeds. Single models can differ by about as much when the same
  program runs twice. One is slower by more than 1.2 times on both: mcsched, with 23 and 24 s instead of 17 and 19 s.

**Speed at 4 threads: 2% less time on 240 models, no more of them solved.** On the 240 models of the MIPLIB 2017
benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, the same machine) the time against v0.24.0 is 0.980 [0.971,
0.989] (90% interval; shifted geometric means 30.0 s and 30.6 s). Both versions solve 344 of 720 runs (113, 116 and 115
on the three seeds against 113, 115 and 116), none is answered wrong and none crashed.

- Most of the gain is on the 30 models where threads waited: the time is 0.898 [0.855, 0.945] there, with 75 of 90 runs
  solved against 73. On the other 210 it is 0.993 [0.986, 0.999], with 269 of 630 against 271.
- The seconds of all 720 runs together are 0.7% fewer (51189 against 51569, with an unsolved run counted as 120 s).
- Gained: lectsched-5-obj, neos-3216931-puriri, neos-631710 and tbfp-network on seed 2, netdiversion on seed 1. Lost:
  mas74 on seeds 2 and 3, glass4 and supportcase33 on seed 2, neos-3216931-puriri on seed 1. v0.25.0 solves mas74, glass4
  and supportcase33 on no seed; v0.24.0 solves them on one or two, after 83 to 120 s of the 120 s.
- Five runs lost and five gained is within chance: a search with several threads does not repeat exactly. v0.24.0 itself
  solves 344 runs here and solved 350 in its own measurement on the same seeds. lectsched-5-obj is one of the
  differences: v0.24.0 solved it there on two seeds and solves it here on none.
- Three models are faster by more than 1.4 times on two of the three seeds: CMS750_4, dano3_3 and neos-1445765. None is
  slower by that much on two. One is slower by more than 1.2 times on two: neos-1456979, with 1.4 to 1.6 s instead of 0.8
  to 1.3 s.
- Both versions ran with `--mem-limit 8192`.

**Deterministic runs: 359 of 720 runs solved against 356.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no run that v0.24.0 solves is lost.
mushroom-best and neos-662469 on seed 1 and gmu-35-50 on seed 2 are new. Of the three changes only the one for restarts
acts in these runs. 223 of the 240 models have the same number of nodes on every seed, and each of the other 17 restarted
where it differs. The three new runs come from another path after a restart, so no gain is claimed. On the 124 models that
both versions solve the work is the same (1.0000 [0.9995, 1.0003], 90% interval).

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), one
thread each, every model ends with the same status as in v0.24.0: no answer is wrong and none is lost. The models with
cones were not timed again.

**With several threads, fewer of them stand idle beside a sub-MIP.** In the default mode a thread that is about to search
for a better solution in a sub-MIP now branches its node first and gives both halves to the other threads. Before, that
part of the tree was closed to them until the sub-MIP ended, and on a small tree they had nothing else to do.
`MILP_LNS_BRANCH_FIRST=1` is now the default (opt-in in v0.24.0); `0` gives the old behaviour.

- Runs with one thread and deterministic runs (`--deterministic`) do not change.

**With several threads, the tree no longer waits for the last root heuristic.** In the default mode the search used to
wait at the root until every heuristic there had ended, often for a single one on one thread while the other threads
stood idle. Now the tree starts beside that last one, where a solution is known and the root is not about to restart,
and the root's rounds of sub-MIPs around the best solution run beside the tree too. `MILP_ROOT_TREE_EARLY=2` is now the
default (v0.24.0 does not have this switch); `0` gives the old behaviour.

- Runs with one thread and deterministic runs (`--deterministic`) do not change. The measurements above are of this change
  and the one before it together.

**After a restart, the first LP no longer runs to the time limit on sing44.** When the search restarts from its root, the
clean-up that ends the first LP now uses the second of popso's two primal simplex loops. On sing44 the first one could
take thousands of steps there without moving, until the time was over. `MILP_LP_PRIMAL2_RESTART=1` is now the default
(v0.24.0 does not have this switch); `0` gives the old behaviour.

- The gain is a smaller gap at the time limit. No further model is solved and no speed is claimed.
- In the runs with 8 threads above, v0.24.0 does not finish that LP on seed 2 before the limit of 120 s. v0.25.0 finishes
  it 33 s into the run and searches 567 nodes, and the gap at the end is 0.196% instead of 0.256%. On seed 1 v0.24.0 does
  not restart and ends with a gap of 0.168%; v0.25.0 restarts and ends with 0.177%.
- In the runs with 4 threads v0.24.0 restarts on seeds 2 and 3 and searches no node after that before the limit; its gaps
  at the end are 0.256% and 0.253%. v0.25.0 restarts on seeds 1 and 2 and goes on searching. On seed 2 its gap is 0.228%,
  on seed 1 it is 0.255% where v0.24.0, which does not restart there, has 0.242%, and on seed 3, without a restart, 0.249%.
- On six other restarted roots, each compared from the same state of the LP with a development version just before
  v0.24.0, the clean-up took at most 1.002 times the work.
- Every run that restarts can take another path from there, also with one thread and with `--deterministic`.

**Fixed: a root value and its reduced costs could be read by another thread while the root was processed a second time**,
so that the two did not belong together and a variable could be fixed wrongly. No wrong answer from this is known. The
runs above were made before this fix, which adds a lock, and before a smaller one that makes two statistics safe to read
from another thread. Neither changes a step of the search.

**Known issues:**
- blp-ic98 is slower at 8 threads: 32 and 43 s instead of 26 and 38 s on the two seeds. At 4 threads it is faster on one
  seed, slower on one and unsolved by both versions on the third.
- n2seq36q is slower at 4 threads: 23.1, 23.2 and 54.7 s instead of 22.1, 22.5 and 23.7 s on the three seeds. At 8 threads
  it is faster (9.5 and 13.2 s instead of 14.2 and 17.5 s).
- For both, the three switches above, each at `0`, give v0.24.0's search back.
- supportcase33 is solved on none of the three seeds at 4 threads. v0.24.0 solves it on one here and on none in its own
  measurement; v0.23.0 solved it on two. `MILP_CDS_PROVE=0` turns off v0.24.0's second search, which takes a part of the
  threads' time there.
- neos-933966 is still about three times slower than in v0.22.0: it takes 23 to 48 s at 4 threads, and v0.22.0 took 9 to
  14 s in v0.23.0's measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at the root again.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it; the cause is its default
  `MILP_VI_BINARY_EARLY=1`.
- The solver can use more memory than `--mem-limit` allows. In the runs with 4 threads, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions. In the deterministic runs, with a limit
  of 3000 MB, it does so too, as does neos-848589; neos-5049753-cuanza and savsched1 do on one seed, as in v0.24.0.
- The other known issues stay as v0.24.0 and the releases before it list them. Of the 38,000 models built to break the
  solver 291 are answered wrongly, as many as in v0.24.0, and each of them ends exactly as there.

## v0.24.0 — 2026-12-27

Two defaults change. popso may use half of the machine's memory instead of 4 GB, and pure integer models get a second way
to be proved, which solves three benchmark models that v0.23.0 does not. Each is described below with the way back to the
old behaviour.

**Speed on linear models: three more models solved, no proven change on the others.** On the 240 models of the MIPLIB
2017 benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux x86-64 on an AMD EPYC 4465P) the time against
v0.23.0 is 0.986 [0.965, 1.003] (90% interval; shifted geometric means 29.7 s and 30.1 s). 350 of 720 runs are solved
against 345 (119, 115 and 116 on the three seeds against 118, 112 and 115), none is answered wrong and none crashed. The
gain comes from bnatt400, bnatt500 and lectsched-5-obj; without them the time is 0.999 [0.988, 1.008], with 342 runs
solved against 345.

- In deterministic runs the second search runs on 57 of the 240 models. On these the time is 0.930 [0.853, 0.996]. On the
  54 without the three it is 0.983 [0.947, 1.017]; ns1208400, which gains much, is one of the 54, and without it too the
  time is 0.993 [0.960, 1.024]. On 165 models the second search cannot run, so both versions do the same search: the time
  is 1.004 [0.995, 1.012] there, which shows the noise of the comparison. The other 18 end before it would start in the
  deterministic runs.
- Gained: bnatt400 and bnatt500 on all three seeds, lectsched-5-obj on seeds 1 and 3, neos-631710 on seed 1,
  comp07-2idx, mas74 and supportcase40 on seed 2, and net12 on seed 3.
- Lost: supportcase33 on seeds 1 and 3 (see below), neos-631710 on seed 2, tbfp-network on seed 3; and, on models where
  the second search cannot run, graphdraw-domain and triptim1 on seed 1, neos-3216931-puriri on seed 2 and rocI-4-11 on
  seed 3. triptim1 has no solution at the end of that run; v0.23.0 proves it after 91 s, and on seeds 2 and 3 both do.
- A search with several threads does not repeat exactly: nexp-150-20-8-5, where the second search cannot run either, takes
  44, 27 and 62 s on the three seeds against 28, 83 and 35 s.
- Both versions ran with `--mem-limit 8192`, so the new default memory limit is not in these numbers.

**Deterministic runs: 356 of 720 runs solved against 349.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2
threads, a work limit of 2e11, the default gap of 1e-4) none is answered wrong and no model is lost on all three seeds.
On the 121 models that both versions solve the work is 1.009 [0.998, 1.020] of v0.23.0's (90% interval). 200 of the 240
models have the same number of nodes on every seed.

- Gained: bnatt400 and bnatt500 on all three seeds, lectsched-5-obj on seeds 1 and 3, comp07-2idx on seed 2. Lost:
  radiationm40-10-02 on seed 2 and supportcase33 on seed 3.
- The second search has a price. ns1208400 gains from it; on the 23 other models that it runs on and that both versions
  solve the work is 1.064 [1.020, 1.116] of v0.23.0's.

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), one
thread each, every model ends with the same status as in v0.23.0: no answer is wrong and none is lost. The second search
starts on none of them. The models with cones were not timed again.

**The default memory limit is now half of the machine's memory, at least 4096 MB.** It was 4096 MB on every machine.
This is `--mem-limit`, and `mem_limit` in the C and Python interfaces; a limit you set yourself is taken as before. In a
Linux container or batch job with a memory limit of its own, popso takes half of that limit where it is the smaller one.

- On a machine with more than 8 GB, popso may now use more than 4 GB without being told to. To keep the old limit, set
  `--mem-limit 4096`.
- Large models gain the barrier method at the root, which popso does not start when it already holds 40% of the limit or
  the factorization would be too large for it.
- A deterministic run (`--deterministic`) that reaches the limit, or that rule for the barrier method, can now differ
  between machines with different memory. Set `--mem-limit` where the run must be the same everywhere.
- Reading `mem_limit` without setting it gives the limit in effect. `--verbosity 2` prints it at the start, and the line
  "Memory limit reached" names it.

**A second way to prove the result of a pure integer model.** Where every variable is an integer one after presolve,
popso now runs a second search beside the branch-and-bound tree. It learns a clause from each dead end, as a SAT solver
does. When it has shown that no solution exists, the solve ends as INFEASIBLE; when it has shown that none is better than
the best one found, the solve ends as OPTIMAL. `MILP_CDS_PROVE=1` is the new default (`0` gives the old behaviour).

- It helps where the tree's bound does not move. In the timed runs above bnatt400 is solved on all three seeds (9 to
  12 s), bnatt500 on all three (43 to 68 s, infeasible) and lectsched-5-obj on two (85 and 113 s); v0.23.0 solves none of
  these nine runs. In the deterministic runs the counts are the same. ns1208400 takes 4 to 7 s instead of 9 to 15 s.
- Some models get slower, because it takes a part of the threads' time. supportcase33 is solved on none of the three
  timed seeds, where v0.23.0 solves two (after 98 and 109 of the 120 s). In the deterministic runs neos-3381206-awhea
  takes 1.25 to 1.83 times the work, though it is not slower in the timed ones. Two short timed runs are slower on two of
  the three seeds, for a reason not looked for: nursesched-sprint02 (5.7, 6.4 and 6.8 s instead of 3.4, 6.6 and 3.8 s)
  and neos859080 (0.2, 0.7 and 1.5 s instead of 4.8, 0.4 and 0.9 s).
- neos-555343, which is not in the set, no longer ends within a work limit of 2e11 on any of three seeds in deterministic
  runs of a development version; without the second search it took 0.6e11 to 1.3e11.
- It runs only where its arithmetic is exact. A model with a continuous variable left after presolve, or with a row that
  no multiple makes integral, is solved as before; with `--verbosity 2` a line of the log that starts with "Clause
  learner as a prover" says why. It gives its memory back when the tree needs it.

**Known issues:**
- neos-933966 is still about three times slower than in v0.22.0: it takes 27 to 48 s here, and v0.22.0 took 9 to 14 s in
  v0.23.0's measurement on the same machine. In v0.23.0 `MILP_INC_DIVE_PACE=0` proves it at the root again.
- acc-tight5 can still get much dearer than in v0.22.0 on some seeds, as v0.23.0 lists it; the cause is its default
  `MILP_VI_BINARY_EARLY=1`.
- The solver can use more memory than `--mem-limit` allows. In the timed runs, with a limit of 8192 MB,
  neos-5114902-kasavu ends with MEMORY_LIMIT on all three seeds in both versions. In the deterministic runs, with a limit
  of 3000 MB, it does so too, as does neos-848589; neos-5049753-cuanza and savsched1 do on one seed. Each of these
  deterministic runs ends exactly as in v0.23.0.
- The other known issues stay as v0.23.0 and the releases before it list them. Of the 38,000 models built to break the
  solver 291 are answered wrongly, as many as in v0.23.0, and each of them ends exactly as there.

## v0.23.0 — 2026-12-26

Six internal switches have a new default. One starts the search sooner where the root has a solution, two merge rows in
presolve, two end steps that could run on for minutes, and one spreads a step at the root over free threads. Each is
described below with the value that gives the old behaviour. More MPS files can be read.

**Speed on linear models: no change on average.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3,
120 s, 4 threads, a gap of 1e-6, Linux x86-64 on an AMD EPYC 4465P) the time against v0.22.0 is 1.001 [0.989, 1.014]
(90% interval; shifted geometric means 30.8 s for both). 341 of 720 runs are solved against 337 (114, 113 and 114 on the
three seeds against 112, 112 and 113), none is answered wrong and none crashed. On the 179 models whose search differs
from v0.22.0's in deterministic runs the time is 0.998 [0.984, 1.016].

- Two solved runs are lost: comp07-2idx on seed 2, which v0.22.0 solves in 5.6 s, and tbfp-network on seed 3. Six are
  gained: brazil3 and tbfp-network on seed 2, neos-631710 and net12 on seed 3, supportcase33 and triptim1 on seed 1.
- neos-933966 takes about three times as long on every seed (33 to 41 s against 9 to 14 s); see the known issues.
- Solutions at the end of a run are better than v0.22.0's in 107 of the 720 runs, worse in 104, and the same (to 1e-4,
  or none in both) in the others. A run without a solution counts as worse than one with. Better on all three seeds:
  leo1, map16715-04, neos-3024952-loue, neos-4763324-toguru, neos-4954672-berkel, ns1760995, sp97ar and uct-subprob.
  Worse on all three: cmflsp50-24-8-8 (see below), co-100 (6.00, 5.96 and 3.86 million against 2.69, 2.68 and
  3.81 million) and proteindesign121hz512p9 (by less than 0.5%).

**Deterministic runs: as many models solved.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2 threads, a
work limit of 2e11, the default gap of 1e-4) 349 of 720 runs are solved, as in v0.22.0, and none is answered wrong. No
model is lost or gained on all three seeds. The work on the 118 models that both versions solve is 0.971 [0.934, 1.010]
of v0.22.0's (90% interval): the interval contains 1, so this does not prove a gain. decomp2 takes 1.6 times the work on
every seed (about 2 s), pg 0.62 to 0.67.

- Lost: blp-ic98 and comp07-2idx on seed 2, mushroom-best, neos-2746589-doon and ns1116954 on seed 1, neos-631710 on
  seeds 1 and 2. Gained: gen-ip054, ns1116954 and radiationm40-10-02 on seed 2, gfd-schedulen180f7d50m30k18 and
  neos-631710 on seed 3, savsched1 and supportcase33 on seed 1.

**Three models have runs that end without a solution where v0.22.0 has one:**

- academictimetablesmall: in the deterministic runs v0.22.0 ends with a solution on two of three seeds and v0.23.0 on
  none. `MILP_VI_BINARY_EARLY=0` gives both back. In the timed runs v0.22.0 has one on seeds 1 and 3, and v0.23.0 on
  seed 1 only, a worse one (1853 against 1455).
- rd-rplusc-21: in the deterministic runs v0.23.0 has none on one seed of three, and `MILP_VI_AGG=0` gives it back. In
  the timed runs each version has none on one seed.
- cmflsp50-24-8-8, in the timed runs: the solution is about 5% worse than v0.22.0's on seeds 1 and 2, and on seed 3
  there is none. This did not repeat. Three more runs with the same settings all end with a solution that is better than
  v0.22.0's or within 1% of it, and so do three runs with all six switches at their old values. So no switch is found to
  cause it; a search with several threads does not repeat exactly. In the deterministic runs both versions give the same
  result.

**Models with second-order cones and integer variables: no change in speed.** Timed on 64 CBLIB models (the same
machine, seeds and limits), the time against v0.22.0 is 0.999 [0.989, 1.009] (90% interval), with 133 of 192 runs solved
against 132. One solved run is lost (o7_ar2_1 on seed 1, which v0.22.0 proves after 116 of the 120 s) and two are gained
(b1bigflowc on seed 2, classical_50_0 on seed 1). No answer is wrong, and no run ends NUMERIC with either version.

**Quadratic models.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test),
one thread each, no answer is wrong and none is lost. One model built for the test ends OPTIMAL instead of NUMERIC.

**Known issues:**
- neos-933966 is about three times slower. In the timed runs v0.22.0 proves it at the root, and v0.23.0 needs 209 to 552
  nodes. With `MILP_INC_DIVE_PACE=0` v0.23.0 proves it at the root again, on all three seeds.
- acc-tight5 can get much dearer: in deterministic runs with 4 threads it takes 199 times v0.22.0's work on seed 2, and
  0.95 and 0.72 on seeds 1 and 3. The cause is `MILP_VI_BINARY_EARLY=1`.
- The solver can use more memory than `--mem-limit` allows. In deterministic runs with a limit of 3000 MB
  neos-5114902-kasavu reached 7.2 to 8.2 GB before it stopped with MEMORY_LIMIT. v0.22.0 reached 4.6 to 5.1 GB there and
  ended at the work limit, with worse solutions (732, 736 and 728 against 681, 691 and 726). With `MILP_INC_DIVE_PACE=0`
  v0.23.0 ends as v0.22.0 does (tried on seed 1). In the timed runs, with a limit of 8192 MB, both versions end with
  MEMORY_LIMIT on all three seeds. Neither solves the model.
- Presolve can answer a model wrongly that has numbers of 2^34 (1.7e10) and more beside numbers near 1, as v0.21.0 lists
  it. Nothing has changed in this release.
- The other known issues stay as v0.22.0, v0.21.0, v0.20.0, v0.19.0 and v0.18.0 list them, except QPLIB_8585, which now
  stops at its time limit. Of the 38,000 models built to break the solver 291 are answered wrongly, as many as in
  v0.22.0, and each of them ends exactly as there.

**All changes:**
- **QPLIB_8585 stops at its time limit.** The step that takes a finished subproblem's own rows out of the LP looked at
  no limit, and on this model it went on for minutes after the time was up. It now ends at the time limit, the work
  limit or an interrupt. With a limit of 300 s (one thread) v0.23.0 ends after 300.1 s; v0.21.0 took 701 s on such a
  machine and v0.22.0 599 s. `MILP_PIVOT_OUT_STOP=1` is the new default (`0` gives the old behaviour). Measured with a
  development version on the 176 QPLIB and CBLIB models that reach the step and end before their time limit: the same
  answer, bound, nodes and LP iterations with and without it.
- **Cut generation at the root uses free threads for its probing.** Before the first cuts the solver fixes binary
  variables one after the other to see what follows from each. That now runs on the threads that have nothing to do at
  that time. The result is the same to the last bit, whatever the number of threads. `MILP_CUT_PROBE_PAR=1` is the new
  default (`0` gives the old behaviour). Measured with development versions on 14 MIPLIB 2017 models where this step
  takes 0.05 s or more (4 threads, two seeds): it takes 0.58 to 0.65 of the time (median). It is a small part of most
  solves, so a whole solve gains much less. In 20 of 20 deterministic pairs the nodes, LP iterations, work and answer
  are equal.
- **An LP repair that goes round in circles is given up.** When a finished LP turns out to be not quite optimal, popso
  repairs it with a few more pivots. If those pivots are tiny they can lead back to the same place again and again: on
  neos-5018451-chiese one such repair took 4,790 s of a root of 4,877 s, and neither the work limit nor the `Work:` line
  saw it. The repair now ends after 10 such rounds, very long rows are searched by an index, and a factorization that
  does far more than its size suggests is charged what it did. `MILP_RANGE_REPAIR_STOP=1` is the new default (`0` gives
  the old behaviour). With it the cuts of that model take 16 to 30 s instead of 870 s and more; the model is still not
  solved. **The `Work:` line can be higher on a few models, and a work limit can end them at another place.** Measured
  with development versions on 130 models (deterministic, two threads, a work limit of 1e11): 121 give the same result
  with the same work, and none of the nine others gets another objective.
- **One dive instead of four at a root that already has a solution.** The solver used to run up to four diving
  heuristics at the root whether it had a solution or not. Where it has one, it now runs only the dive that is guided by
  that solution, and goes on to the search sooner. `MILP_INC_DIVE_PACE=3` is the new default (`0` gives the old
  behaviour). Measured with a development version on 285 public MIPLIB models (deterministic, 4 threads, two seeds): on
  the 128 that it changes and that both versions solve, the work is 0.928 of what it was [0.892, 0.966] (90% interval).
  It is not a gain on every model: at the second seed 53 take less work and 10 take more, neos-953928 takes 2.5 to 4.7
  times the work by this change alone (with the next change it takes much less than before), and over the two seeds
  three runs no longer end within the work limit and two new ones do. The timed runs of v0.23.0 (above) show no gain in
  speed.
- **Presolve merges rows of yes/no variables that exclude each other earlier.** Rows such as `x1 <= y` and `x2 <= y`,
  where at most one of `x1` and `x2` can be 1, become the one row `x1 + x2 <= y`, which is smaller and stronger. This
  now happens once before probing, where the rows that go are worth the search for them. `MILP_VI_BINARY_EARLY=1` is the
  new default (`0` gives the old behaviour). The gain is mostly on one model: neos-953928 takes 0.02 of the work (137
  rows replace 10,503), and in v0.23.0, with all six new defaults, 0.017 to 0.019 of v0.22.0's on three seeds. Measured
  with a development version on the 12 of 285 public MIPLIB models that it was seen to change (deterministic, 4 threads,
  two seeds), the work is 0.71 of what it was, and 0.98 without neos-953928. Single runs can get much dearer: acc-tight5
  takes 199 times the work at one of the two seeds. The timed runs of v0.23.0 (above) show no gain in speed.
- **Presolve merges the bounds that such variables give an integer or continuous variable.** `y >= 3 x1` and
  `y >= 2 x2`, where at most one of `x1` and `x2` can be 1, become `y >= 3 x1 + 2 x2`. `MILP_VI_AGG=1` is the new
  default (`0` gives the old behaviour, `2` merges the rows of yes/no variables in every round too). Measured in the
  same way on the 12 models that it was seen to change: the work is 0.86 of what it was, and 0.97 without the best
  model, neos-4391920-timok, which takes 0.22 (in v0.23.0, with all six new defaults, 0.19 to 0.24 of v0.22.0's on three
  seeds). At one of the two seeds l2p12 no longer ends within the work limit and cvrpsimple2i now does, and
  drayage-25-32 takes 2.4 times the work. The timed runs of v0.23.0 (above) show no gain in speed.
- **More MPS files are read.** A field that starts with `$` after the fields of a line now starts a comment, and the
  `LAZYCONS` section is accepted: lazy constraints must hold, so they are read as ordinary rows, and the `Model` line
  says how many there were. Names that start with `$` still work. Four MIPLIB models that were refused can now be read:
  rvb-sub, neos-5044663-wairoa, diameterc-msts-v40a100d5i and diameterc-mstc-v20a190d5i.
- The benchmark tools' MPS reader takes `$` comments and the `LAZYCONS` section, as popso's reader does.
- **Fixed: `MILP_PRESOLVE_OFF=all` turns off every presolve reduction except the basic ones again.** Six that became
  defaults over time were not on its list and stayed on. They now also have names of their own there: `vi_agg`,
  `vi_binary_early`, `merge_items`, `parity_fix`, `group_prop` and `int_div`. Nothing changes where the variable is not
  set.

## v0.22.0 — 2026-12-26

Six internal switches have a new default. Three act on models with quadratic constraints or cones and integer variables:
fewer NUMERIC answers, a cause of wrong OPTIMAL answers removed, and `--work-limit` now ends such solves. One lets
`--deterministic` solve large root LPs with both LP methods, and two save time in the linear algebra. Each is described
below with the value that gives the old behaviour.

**Models with second-order cones and integer variables: faster, and none of the timed runs ends NUMERIC.** Timed on 64
CBLIB models (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux x86-64 on an AMD EPYC 4465P), the time against
v0.21.0 is 0.883 [0.815, 0.940] (90% interval), with 135 of 192 runs solved against 129; none is lost. On the 42 of them
that take v0.21.0 a second or more it is 0.855 [0.767, 0.933], 69 runs against 63. The changes were developed on 30 of
the 64, and the gain is larger there: 0.817 [0.708, 0.926]. On the 34 others it is 0.945 [0.906, 0.988]. v0.21.0 ends 4
of the 192 runs NUMERIC, this version none. No answer is wrong.

- Slower by a factor of more than 1.10 on every seed: classical_50_1 (14 s to 21 s).
- The six gained runs: flay05m on all three seeds, flay04m on seed 3, flay05h on seed 1 and no7_ar3_1 on seed 2.

**A work limit now ends models that ignored it.** On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and
models built for the test), one thread each, the CBLIB and QPLIB models with a limit on the nodes and on the work, no
answer is wrong. One model built for the test ends OPTIMAL instead of NUMERIC. 186 models end at the work limit, against
55 in v0.21.0. Among them are 14 for which v0.21.0 had a proof or a solution that is now missing. With
`MILP_OA_WORK_LIMIT=0` it is there again for all 14.

- For 12 of them v0.21.0 had it only because it went past the limit, by a factor of 1.3 to 9. Four now end without the
  proof (QPLIB_3676, QPLIB_3690, uflquad-nopsc-30-300, uflquad-psc-30-300), one without the proof and without a solution
  (QPLIB_8505), and seven that had a solution and no proof end without a solution (QPLIB_1451, QPLIB_3513, QPLIB_3620,
  QPLIB_3621, QPLIB_3651, QPLIB_3725, QPLIB_3872).
- uflquad-nopsc-30-200 and uflquad-psc-30-200 were proven within the limit of 2e10. The new treatment of candidate
  solutions (`MILP_OA_HONEST=1`, below) takes 1.8 times the work there, so the limit comes first. By the clock it need
  not be slower: in the timed runs above uflquad-nopsc-30-200 is solved on all three seeds in 0.753 of v0.21.0's time
  (uflquad-psc-30-200 is not among those models).

**Speed: no change on linear models.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3, 120 s,
4 threads, a gap of 1e-6, the same machine) the time against v0.21.0 is 1.001 [0.991, 1.011] (90% interval; shifted
geometric means 30.9 s against 30.8 s). 337 of 720 runs are solved against 339 (112, 112 and 113 on the three seeds
against 113, 112 and 114), none is answered wrong and none crashed.

Single timed runs differ, because a search with several threads does not repeat exactly. Four solved runs are lost
(neos-3216931-puriri on seed 1, supportcase33 on seeds 1 and 3, tbfp-network on seed 2) and two are gained (mas74 on
seed 2, netdiversion on seed 1). supportcase33 is not solved on any seed now, and v0.21.0 solves it on those two; in the
timed runs for v0.21.0's release neither v0.21.0 nor v0.20.0 solved it on any seed. In deterministic runs both versions
give the same result on these three models with a lost run, on all three seeds.

**Deterministic runs: one more model solved.** On the same 240 models (`--deterministic`, seeds 1 to 3, 2 threads, a work
limit of 2e11, the default gap of 1e-4) 349 of 720 runs are solved against 346, none is answered wrong and none is
lost. triptim1 is new, on every seed. The work on the 118 models that both versions solve is 0.996 [0.990, 1.000] of
v0.21.0's. On 67 models both LP methods were set to run on the first LP on at least one seed, and 46 of them take another
path than in v0.21.0 on some seed: the 16 on which the interior-point method wins, and 30 others. Every other model gives
the same result with the same work, except n3div36, which v0.21.0 did not finish on one seed before its time ran out.
`MILP_DET_ROOT_RACE=0` gives the old behaviour.

**Known issues:**
- **QPLIB_8585 passes its time limit.** With a limit of 300 s it ended after 599 s (one thread), and v0.21.0 after 701 s
  on another machine of the same kind. The time is spent in one loop at the root that looks neither at the clock nor at
  the work. This release has no cure for it.
- One deterministic run has no solution where v0.21.0 has one: s250r10 on seed 3. The interior-point method solves its
  first LP there, and the search goes another way. On seeds 1 and 2 its solutions are better than v0.21.0's.
- Presolve can answer a model wrongly that has numbers of 2^34 (1.7e10) and more beside numbers near 1, as v0.21.0 lists
  it. It is seen only on small models built for the test, and `--no-presolve` gives the right answer on the cases seen.
  Nothing has changed in this release.
- Some CBLIB models with second-order cones and integer variables ended NUMERIC at a gap of 1e-6 in v0.21.0: flay04m,
  flay05m, sssd-strong-15-4, sssd-strong-25-8 (missing from v0.21.0's list), sssd-strong-30-4, sssd-strong-30-8 and
  sssd-weak-25-8. In this release's 192 timed runs no model does; flay04m, flay05m, sssd-strong-15-4 and
  sssd-strong-30-4 are among them. The three others were run with development versions only: sssd-strong-25-8 ends
  OPTIMAL on the seed where it was NUMERIC, sssd-weak-25-8 ends OPTIMAL on one seed of two, and its other run and both
  runs of sssd-strong-30-8 were stopped by a work limit before the end. For sssd-strong-30-8 no cure is shown.
- For the same reason an OPTIMAL value can be slightly too good on a model that is very sensitive to the tolerance. In
  this release's timed runs turbine07_lowb, which v0.21.0 lists, ends within 1e-6 of the optimum of 0.8993113 on all
  three seeds; v0.21.0 gave 0.8993081 on one.
- The other known issues stay as v0.21.0, v0.20.0, v0.19.0 and v0.18.0 list them. Of the 38,000 models built to break the
  solver 291 are answered wrongly, as many as in v0.21.0, and each of them ends exactly as there.

**All changes:**
- **Faster interior-point method on large LPs.** Its matrix factorization now copies the large dense blocks into an order
  that suits the processor's cache, and each thread applies the updates that it has computed. The result is the same to
  the last bit. `MILP_CHOL_PACK=1` is the new default (`0` gives the old behaviour). **In builds with MSVC (Windows) the
  default stays `0`**, because a unit test of the new code failed there and the cause is not known. Measured with
  development versions (4 threads, 120 s, three seeds) on the 8 large MIPLIB 2017 models of the test half whose root LP
  the interior-point method ends: the root LP is ready after 0.839 of the time without the change. Most of that is two
  models, triptim1 (0.58) and rail02 (0.66); without them it is 0.942. In this release's timed runs of whole solves
  (above) neither gains: triptim1 takes 68 to 116 s, and v0.21.0 took 68 to 96 s; rail02 is not solved within 120 s by
  either. The factorization needs no more memory, but a solve that gets further in the same time can. Models whose root
  LP the dual simplex ends gain nothing.
- **`--work-limit` stops integer models with quadratic constraints or cones too.** Such a model, solved by outer
  approximation, ignored the limit without a word. Now the solve ends with the status ITERATION_LIMIT, as on a linear
  model. `MILP_OA_WORK_LIMIT=1` is the new default (`0` gives the old behaviour). The stop can come late, because the work
  of the interior-point method is not counted and the limit is tested between the rounds of the parallel search only. Of
  6 runs with a limit of 2e10 (development version, 3 CBLIB models, two seeds) all stopped within 0.1% of it. In this
  release's runs on quadratic models (above) the limit was passed by up to 38% (QPLIB_3879, which stopped at 6.88e9 with
  a limit of 5e9). Models with a quadratic objective, and continuous models with quadratic constraints or cones, may
  still ignore the limit; `MILP_QP_WORK=1` (off by default) makes it hold for all of them. Solves without
  `--deterministic` are as before, and so are solves without `--work-limit`, with one rare exception: on a continuous
  model with quadratic constraints or cones, a deterministic search that has to prove the interior-point method's answer
  has a limit of its own, and the search's steps now see that limit when it runs out. `--help` now lists the option.
- **`--deterministic` solves large root LPs with both LP methods, as the default mode does.** Until now it used the dual
  simplex alone. Now, with two or more threads and `--lp-method auto`, the dual simplex and the interior-point method
  start on the first LP of a pure LP with 10,000 nonzeros or more, or of a MILP with 200,000 or more, after presolve. The
  solver's own count of work decides which one wins, not the clock, so a run still repeats exactly.
  `MILP_DET_ROOT_RACE=1` is the new default (`0` gives the old behaviour). On such models a deterministic run can now take
  another path than in v0.21.0, and the `Work:` line counts the winner's work. Measured with development versions
  (4 threads, a work limit of 2e11) on the 36 MIPLIB 2017 models of the test half that are large enough: the
  interior-point method wins 9, and the first LP is solved in 0.807 of the work (geometric mean; 0.871 without the best
  model, neos-3988577-wolgan at 0.056). Where the dual simplex wins, the work of the first LP is as before, but the
  search after it can take another path. No answer was wrong, no proof or solution was lost, and all repeated runs were
  equal. What this release's runs show on all 240 models is above. The second method uses other threads and more memory.
  A run can still end above its work limit: buildingenergy ends 38% above it, with this switch and without it.
- **Less work after each LP solve.** After every LP that it solves to optimality, the dual simplex checks how far the
  answer can be trusted. That check passed over all rows and columns several times to find the few variables with an
  infinite bound; now it lists them once. The answers, the node counts and the `Work:` count are the same as before.
  `MILP_LP_OPEN_LIST=1` is the new default (`0` gives the old behaviour). Measured with development versions in
  deterministic runs with one thread on the test half of the MIPLIB 2017 benchmark set: all 126 compared runs took
  the identical path, and this part of the check is 3.47 times faster. It is a small part of a solve: in this release's
  timed runs whole solves of linear models take the same time as in v0.21.0 (above).
- **Models with second-order cones and integer variables: more proofs, less work, fewer NUMERIC answers.** A candidate
  solution may miss a cone by the feasibility tolerance of 1e-6, and its objective can then be a little better than its
  integer values allow. The search closed on such values, and at the end could not confirm the optimum: the status was
  NUMERIC. Now such a candidate is first replaced by the proven optimum of its integer values; where none is found, it
  is judged as before. This acts on models whose quadratic rows are all cones. `MILP_OA_HONEST=1` is the new default
  (`0` gives the old behaviour). Measured with a development version on the 79 CBLIB models of the test half (two seeds,
  4 threads, deterministic, a gap of 1e-6 and a work limit of 2e10 that also counts the interior-point method): 80 of
  158 runs end with a proven optimum instead of 73, none is lost, NUMERIC answers fall from 2 to 0, and the work on the
  runs solved both ways is 0.476 of what it was (geometric mean; 0.510 without the best model). The largest increase of
  a model is 15% (robust_50_3). This release's timed runs are above. In its one-thread runs, where the interior-point
  method is not counted, the work on the 63 CBLIB models that both versions solve is 0.854 of v0.21.0's, and the largest
  increase is by a factor of 1.98 (uflquad-psc-30-150). The `Work:` count can also rise although the solve does no more:
  LP solves, which count, take the place of solves by the interior-point method, which do not. On the 17 QPLIB models
  that both versions solve the count is 1.22 times v0.21.0's; with the interior-point method counted too
  (`MILP_QP_WORK=1`) this default takes 0.93 of the work. On one of them, QPLIB_3677, the work itself is 1.95 times as
  much. A `--work-limit` can therefore stop such a model earlier than in v0.21.0.
- **Models with second-order cones and integer variables: a cause of wrong OPTIMAL answers is removed.** When all integer
  variables of a node are fixed, the search could close the node on a point of the interior-point method. Such a point
  holds the constraints, but it need not be the best one for these integer values. The answer could then be OPTIMAL with
  a value that is not the optimum. Now the node closes only on what is proven for its integer values; without that proof
  it stays open, and the solve ends with the status NUMERIC and a bound that is right. `MILP_OA_LEAF_PROOF=1` is the new
  default (`0` gives the old behaviour). The fault was seen on small generated models only, whose optimum is known by
  enumeration: of 448, 42 ended OPTIMAL with a wrong value, now none (development version). Of the 42, 29 now give the
  right answer, and 13 end NUMERIC with the bound at the optimum. Every model that was right before still is. Of the 79
  CBLIB models of the test half, 78 are solved exactly as before, and on the other one only the work differs. One gap is
  left: where the solver finds that no point with these integer values holds the constraints within 1e-9, the node still
  closes on the interior-point method's point.

## v0.21.0 — 2026-12-25

Two internal switches have a new default. One cures a known issue of v0.20.0: a solution that the search had could be
missing at the time limit. The other saves repeated work on models with second-order cones and integer variables. Each is
described below with the value that gives the old behaviour. Every other model is searched as by v0.20.0.

**Speed: no change on linear models.** None was expected and none is measured. On the 240 models of the MIPLIB 2017
benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux x86-64 on an AMD EPYC 4465P) the time against
v0.20.0 is 1.003 [0.996, 1.009] (90% interval; shifted geometric means 30.9 s against 30.8 s). 335 of 720 runs are
solved against 336 (112, 113 and 110 on the three seeds against 111, 113 and 112), none is answered wrong and none
crashed. In deterministic runs of the same models (three seeds, 2 threads, work limit 2e11, the default gap of 1e-4) both
versions solve the same 346 of 720 runs, and none is answered wrong. There 238 of the 240 models give the same result
with the same work on every seed. The other two, n3div36 and markshare2, were each stopped on one seed by the clock or by
the memory limit, at another point of the same search. If a model that both versions search alike, and on which neither
change acts, counts as equal in the timed runs, the ratio is 1.0000. It is 1.0001 [1.0000, 1.0003] if
neos-4722843-widden counts as measured: its variables are added up as neos-631710's are (below), but it is solved
before the change begins to act.

Single timed runs differ all the same, because a search with several threads does not repeat exactly. Five runs are lost
(blp-ic98 and brazil3 on seed 1, neos-3216931-puriri on seeds 2 and 3, tbfp-network on seed 3) and four are gained
(neos-3216931-puriri, netdiversion and tbfp-network on seed 1, blp-ic98 on seed 2). brazil3 is not solved on any seed
now, and v0.20.0 solves it on that one only. v0.20.0 differs from itself by as much: run twice on the same seeds, the
second time loses four solved runs and gains four, and four runs end without a solution where the first time has one.

**Two single runs end without a solution where v0.20.0 has one**, momentum1 on seed 3 and neos-4532248-waihi on seed 2,
both at the time limit. It is the other way round in two, cmflsp50-24-8-8 on seed 1 and neos-631710 on seed 2. Neither
new default can act on momentum1 or neos-4532248-waihi, and in deterministic runs both versions give the same result on
them on all three seeds. Which solution a search with several threads has at the time limit depends on the timing of its
threads. momentum1 is seen to vary in this way with v0.20.0 alone; for neos-4532248-waihi it is one run, and v0.20.0 has
a solution in both of its runs on that seed.

**Models with second-order cones and integer variables: faster on some, no gain on the models that were new to the
change.** Timed on 64 CBLIB models on which the change acts (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, the same
machine), the time against v0.20.0 is 0.955 [0.911, 0.991], with 130 of 192 runs solved against 131. On the 45 of them
that take v0.20.0 a second or more it is 0.940 [0.883, 0.988], 73 runs against 74. The change was developed on 30 of the
64, and the gain is theirs: 0.912 [0.835, 0.976]. On the 34 others it is 0.995 [0.966, 1.025], which is no gain. One
model, flay04m, carries almost half of it (without it 0.975 [0.951, 0.999] on the other 63): v0.20.0 ends it without a
proof on one of its three seeds, and that counts as the full 120 s. No answer is wrong.

- Slower by a factor of more than 1.10 on every seed: b1bigflowc (51 s to 70 s), sssd-strong-15-4 (2.1 s to 2.7 s),
  sssd-weak-30-4 (1.0 s to 1.5 s) and sssd-weak-20-4 (0.2 s to 0.3 s). Counted in work instead of time, 16 to 60 seeds of
  each do not show a loss from the change (1.05 [0.96, 1.15] over the four, a 95% interval), and on sssd-weak-20-4 it
  acted in none of 120 runs; on b1bigflowc a loss of up to about 1.3 is not excluded. `MILP_OA_STALL=0` gives v0.20.0's
  search back.
- Two runs are lost, no7_ar3_1 on seed 2 and no7_ar5_1 on seed 1, which took v0.20.0 88 and 94 s. no7_ar5_1 is still
  solved on the two other seeds; no7_ar3_1 is not solved on any seed now, and v0.20.0 solves it on that one only. One run
  is gained: flay04m on seed 2.

On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), run with a limit on the
nodes, no answer is wrong, none is lost and none is gained.

**Known issues:**
- Presolve can answer a model wrongly that has numbers of 2^34 (1.7e10) and more beside numbers near 1: INFEASIBLE
  although it has a solution, or OPTIMAL with a solution that is not the best one. Two of its steps, probing and the one
  that uses "at most one of these" constraints, lose the small numbers in the rounding of the large ones. It is seen only
  on small models built for the test, on fewer than 1 in 100 of them. `--no-presolve` gives the right answer on the cases
  seen. This release has no cure for it.
- Some CBLIB models with second-order cones and integer variables end NUMERIC at a gap of 1e-6: flay04m,
  sssd-strong-15-4, sssd-strong-30-4, sssd-strong-30-8 and sssd-weak-25-8 on some seeds, and flay05m on every seed tried
  that got to the end of its search (in the timed runs v0.20.0 was still searching at the limit of 120 s). The solution
  returned is valid within the tolerance of 1e-6, and the bound is 1.0 to 4.0 millionths away from it. The cause is
  known: a point that misses a cone by less than the tolerance is taken as a solution, and it can be better than anything
  its integers allow exactly; popso then does not find the proof for it. v0.20.0 does the same.
- For the same reason an OPTIMAL value can be slightly too good on a model that is very sensitive to the tolerance.
  turbine07_lowb ended at 0.8992907 on one seed, by a point within the tolerance of 1e-6, where the optimum is 0.8993113.
  This too is as in v0.20.0.
- The other known issues stay as v0.20.0, v0.19.0 and v0.18.0 list them, except neos-631710's, which is cured (below). Of
  the 38,000 models built to break the solver 291 are answered wrongly, as many as in v0.20.0, and no family of them has
  more or fewer than there.

**All changes:**
- **Known issue of v0.20.0 cured: neos-631710 could end at the time limit without a solution although the search had
  one.** Where many integer variables of a model are interchangeable, popso solves it with those variables added up, and
  the solution has to be split back into the single variables. It did that after the search only, in a short time beyond
  the time limit, and if the split did not end in it, the solution and the bound were both lost. Now a thread beside the
  search splits the best solution from half of the time limit on, so it is there at the end, and the bound is kept in
  any case. `MILP_FOLD_SPLIT_EARLY=1` is the new default (new since v0.20.0; `0` gives the old behaviour, `2` begins
  with the first solution). Measured with development versions on neos-631710 (4 threads, Linux x86-64): the solution
  of 203 and the bound of 189 are there in 6 of 6 runs at 120 s and 4 of 4 at 60 s, before in 2 of 6 and 1 of 4, and
  the runs end within 0.6 s of the limit, before up to 6.6 s after it. In this release's timed runs (120 s) it ends with
  that solution on three seeds of three, v0.20.0 on two. A solve without a time limit, or one that ends in the first half
  of it, is as before. With `--deterministic` the thread changes nothing but what is returned at a time limit, or after
  an interrupt, when the split after the search fails. At limits well below 60 s the split of a model of this size
  (167,052 variables) may still not be ready.
- **Less repeated work on models with second-order cones and integer variables.** popso represents a cone by tangent
  planes, and where the integers of a subproblem have their values and its point still misses a cone by a little, it adds
  another tangent and solves again, up to 200 times. Often such a point stays exactly where it is, because it already
  meets every new tangent within the tolerance of the LP. Now these rounds end after three in a row that change nothing.
  The point is then checked as before, so nothing is taken as proven that was not proven before.
  `MILP_OA_STALL=1` is the new default (new since v0.20.0; `0` gives the old behaviour). It acts only on models whose
  quadratic constraints are all second-order cones. Measured with development versions in deterministic runs (4 threads,
  a gap of 1e-6) on the CBLIB models that had no part in the development: it acts on 34 of 79, and on the 17 of them that
  are solved the work is 0.885 of that without it (two seeds). With the work of the interior-point method counted too it
  is 0.937, measured on 14 of the 17 at one seed only. Most of the gain is on models solved in less than a second (0.975
  on the others). No answer is wrong and no solved model is lost. In this release's timed runs the saving does not show on
  these 34 models (above). The search can take another course, so a single model can become slower, or end NUMERIC where
  it was OPTIMAL (seen on flay04m, on 1 of 12 seeds). A solve in which the rule ended such rounds prints the line
  "Tangent rounds ended at an integral point that stays".

## v0.20.0 — 2026-12-24

Eight internal switches have a new default. Two change the search on common kinds of model: popso keeps what strong
branching proves, and it has stronger cuts for models with very long covering constraints. Two recognise a rare kind of
model and solve it, or start it, with a method of its own: planning a fleet of equal vehicles, and a few equations over
many integer variables. Four are corrections: one cures a wrong optimum, and three belong to a check that keeps a false
solution from replacing a true one. Each is described below with the value that gives the old behaviour.

**Speed: a gain on models of two rare forms, no change on the others.** On the 240 models of the MIPLIB 2017 benchmark
set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux x86-64 on an AMD EPYC 4465P) the time against v0.19.0 is
0.962 [0.914, 0.998] (90% interval; shifted geometric means 31.1 s against 32.3 s). 336 of 720 runs are solved against
331 (112 on each seed against 110, 111 and 110), none is answered wrong and none crashed. Three newly solved models
carry all of that gain: neos-1456979 and neos-2746589-doon (`MILP_FLEET_AGG=1`) and ns1952667 (`MILP_LATTICE_EQ=1`).
v0.19.0 solves none of them in 120 s; now each is solved on all three seeds, in 1 to 10 s. They are also the models that
these two methods were developed on. On the other 237 the time is 1.003 [0.994, 1.011], with 327 runs solved against 331.

In deterministic runs of the 240 models (three seeds, 2 threads, work limit 2e11, the default gap of 1e-4) 346 of 720
runs are solved against 331 (115, 116 and 115 on the three seeds against 110, 112 and 109), and none is answered wrong.
Solved on every seed only by the new version: blp-ic98, neos-1456979, neos-2746589-doon and ns1952667. No model is lost
on every seed. Lost on one seed: supportcase26 and supportcase33 (seed 1; each is solved on another seed), gen-ip054
(seed 2, the only seed on which v0.19.0 solves it) and neos-3216931-puriri (seed 3, below). On the 112 models solved by
both, the work is the same within the noise, 1.017 [0.992, 1.044].

On 4,820 quadratic models (from CBLIB, QPLIB and Maros-Meszaros, and models built for the test), run with a limit on the
nodes, no answer is wrong, none is lost and five more are solved.

**Slower models, and runs that are lost.** In the timed runs 21 of the 240 models are faster by a factor of more than
1.10 and 19 are slower by more than that. neos-3381206-awhea is the one that is slower by more than that on every seed
(1.51 times: 6.7 s to 10.1 s, the shifted geometric mean of its three seeds). The slowest others that take a second or
more are 30n20b8 (1.64: 2.1 s to 3.5 s, most of it on one seed), mcsched (1.38: 56 s to 77 s), neos-960392 (1.35: 1.8 s
to 2.4 s) and neos5 (1.26: 35 s to 44 s). Ten runs are gained: the nine of the three models above, and blp-ic98 on
seed 1. Five are lost: brazil3 and mas74 on seed 2, net12 on seed 3, netdiversion and supportcase33 on seed 1. v0.19.0
needed 87 to 118 s for them. brazil3 is not solved on any seed now, and v0.19.0 solves it on that one only; each of the
other four is still solved on another seed. One run ends without a solution where v0.19.0 has one (neos-631710, seed 1,
known issues). The other way round it is six, neos-2746589-doon and ns1952667 on every seed.

**Three models can end without a solution where v0.19.0 has one**, each on one of the three deterministic seeds, at the
limit on the work. In the same runs it is the other way round in eight: neos-2746589-doon and ns1952667 on every seed,
milo-v12-6-r2-40-1 on two.
- bab6 (seed 2; v0.19.0 has a solution of -274756.4843 there, and neither version has one on the other two seeds) and
  neos-3216931-puriri (seed 3; v0.19.0 solves it there): `MILP_MIR_LONG=0` gives v0.19.0's result back. The additional
  cuts lead the search another way.
- rd-rplusc-21 (seed 3; v0.19.0 has a solution of 165923.1371): `MILP_COEF_TIGHT_ROUND=0` gives a solution back. That
  switch cures a wrong answer (below), so it stays on.

In the timed runs none of the three loses a solution. bab6 has none on any seed in either version. neos-3216931-puriri
is solved on all three seeds by both, in 79, 73 and 118 s against 110, 81 and 118 s. rd-rplusc-21 is not solved by
either, and its solution is better than v0.19.0's on every seed.

**A fault of every release since v0.12.1 is cured:** a wrong optimum on constraints with one very large coefficient
(`MILP_COEF_TIGHT_ROUND=1`, below).

**Known issues:**
- Presolve can answer a model wrongly that has numbers of 2^34 (1.7e10) and more beside numbers near 1: INFEASIBLE
  although it has a solution, or OPTIMAL with a solution that is not the best one. Two of its steps, probing and the one
  that uses "at most one of these" constraints, lose the small numbers in the rounding of the large ones. It is seen only
  on small models built for the test, on fewer than 1 in 100 of them. `--no-presolve` gives the right answer on the cases
  seen. This release has no cure for it.
- neos-631710 can end at the time limit without a solution although the search has one, of 203. popso solves this model
  with its interchangeable variables added up (`MILP_FOLD_INT`), and at the time limit it still has to split the
  solution back into the 167,052 variables of the model. It allows itself 5% of the time limit for that (at least 2 s, at
  most 10 s), so 6 s at a limit of 120 s, and here the split takes from 3 s to more than 6 s. With 4 threads and 120 s it
  ended without a solution in 5 of 9 runs, v0.19.0 in 2 of 9; these are too few runs to tell the two versions apart.
- flay04m, a CBLIB model with second-order cones, ends NUMERIC at a gap of 1e-6 (120 s, 1 thread, Linux x86-64): on three
  seeds of three, on two of three in v0.19.0. The solution is valid, and the bound is 1.4 to 2.8 millionths away from
  it. v0.9.0 solved it. sssd-strong-15-4, which v0.19.0 ends the same way on two of three seeds, is OPTIMAL on all three
  now, though no change was made for it.
- The other known issues stay as v0.19.0 and v0.18.0 list them. Of the 38,000 models built to break the solver 291 are
  answered wrongly (293 in v0.19.0); no right answer became a wrong one, and 11 that had no answer have one.

**All changes:**
- **What strong branching proves is no longer proved a second time.** Before popso splits a subproblem in two it tries
  the split on several variables, for a few simplex iterations each. Such a try can prove that one of the two sides
  holds nothing better than the best solution known. popso used that proof only to choose the variable, and proved the
  same again when it came to that side. Now it keeps the proof and drops the side at once. `MILP_SB_PROOF=2` is the
  new default (new since v0.19.0; `0` gives the old behaviour). Measured with a development version after v0.19.0 on
  the 102 models of the MIPLIB 2017 benchmark set that popso can solve in about this time (seeds 1 to 3, 120 s, 4
  threads), the time is 0.983 [0.968, 0.999] (90% interval) of that without the change, and 293 of 306 runs are solved
  instead of 291. On all 240 models in deterministic runs, counted in work instead of time, there is no saving (1.011
  [0.994, 1.029]), with 334 of 720 runs solved instead of 331. This release's timed runs of the 240 models show no
  gain from it either (Speed, above). The search takes another course on most models, so a single model can become
  faster or slower.
- **Stronger cuts for models with very long covering constraints, such as line planning.** There every connection has
  to be served by some of hundreds or thousands of possible lines, and neighbouring connections have most of these
  lines in common. popso left constraints with more than 500 entries out when it added constraints up to make rounding
  cuts. Now it also combines pairs of them: it rates the pairs at the few variables that are not at a bound in the
  relaxation, and takes the best 50. A model without such a constraint is solved as before. `MILP_MIR_LONG=50` is the
  new default (new since v0.19.0; `0` gives the old behaviour). Measured with development versions after v0.19.0 at
  120 s and 4 threads, three seeds each: on nine line-planning models 5 of 27 runs are solved instead of 3, in 0.976
  [0.947, 1.000] (90% interval) of the time; on the 33 other models of the MIPLIB 2017 benchmark set whose first
  relaxation it changes there is no gain in time (1.007 [0.986, 1.031]), with 30 of 99 runs solved instead of 32. In
  this release's timed runs 4 of the 27 line-planning runs are solved and 3 with v0.19.0; the new one is blp-ic98.
- **Faster: planning a fleet of equal vehicles.** Many routing and shift models give every vehicle its own copy of the
  same trips. Equal vehicles can then change places in any plan, and a search proves everything again for each such
  change. popso recognises such a fleet, adds its equal vehicles up into one flow, solves that much smaller model, and
  splits the result into a route for each vehicle again. It is optimal where the routes meet every constraint of your
  model and cost what the smaller model proves; otherwise the ordinary search goes on, with a bound that the smaller
  model proved. `MILP_FLEET_AGG=1` is the new default (new since v0.19.0; `0` gives the old behaviour). Two models of
  the MIPLIB 2017 benchmark set have this form. Without the change neither is solved in 120 s with 4 threads; now one is
  solved in about 1 s and the other in 6 to 14 s, on all three seeds. 28 others, tried as a control, are searched as
  before; looking for a fleet took at most 0.6% of the time on the two of them where it takes longest. A model with
  numbers of a billion or more is not treated this way.
- **Cured: a search that had a solution could end at the time limit without one (v0.17.2 to v0.19.0).** Of the 240
  models of the MIPLIB 2017 benchmark set v0.19.0 does it on milo-v12-6-r2-40-1 (3 of 6 runs, 120 s, 4 threads). The
  simplified model that presolve makes held, within its tolerance, a point that the model itself does not. That point
  replaced the true solution, the final check refused it, and no time was left to solve again. Now popso checks each
  new solution against the model itself during the search: the false point is refused when it is found, and the best
  solution that passed is the answer. With the check that model ends with a valid solution in 9 of 9 runs. (On
  neos-631710 it can still happen, for another reason: known issues.)
  `MILP_INC_ORIG=1` is the new default (new since v0.19.0; `0` gives the old behaviour). The check costs little: on
  102 models of that set the time is 1.008 [0.994, 1.023] (90% interval) of that without it, and on all 240, in
  deterministic runs counted in work, 1.016 [1.001, 1.036]. A model with a million nonzeros or more can need more
  memory during the search than with v0.19.0, because popso then keeps the model as it was given at hand for the
  check. Where popso solves identical variables as one sum, it checks new solutions on the summed model and only the
  answer on the model itself, since splitting every solution again took up to 3.2 times the work of a solve without
  the check. This is `MILP_INC_ORIG_FOLD_LAZY=1`, also the default (`0` checks every solution on the model itself).
  A solution that misses the model by a rounding error is repaired for the check, and the repaired one can be much
  better. The search now goes on from that one. On two models with many repairs, three seeds each, the same work covers
  0.96 of the nodes that it covers without the check; when the better solution was not used it covered 0.54. This is
  `MILP_INC_ORIG_TAKE=1`, also the default (`0` uses the repair only for the check).
- **Cured: a wrong optimum on constraints with one very large coefficient (up to v0.19.0).** Where a coefficient of
  1e11 or more on a yes/no variable stands beside small ones, presolve shrinks it to the size the constraint needs.
  The result could be rounded to slightly less than that. The variable alone then no longer met the constraint, and
  popso gave a worse solution as `OPTIMAL`, without a warning: minimizing `5 y + 9 x` with
  `137438953472 y + 4.04 x >= 4.05323929` and both variables 0 or 1, it answered 14 instead of 5. Now the result is
  never below the size needed. `MILP_COEF_TIGHT_ROUND=1` is the new default (new since v0.19.0; `0` gives the old
  behaviour). Of 24,000 small test models with one coefficient of 1e11 to 1e13, 2,280 were answered wrong without the
  change and none with it. It changes the simplified model of 28 of the 240 models of the MIPLIB 2017 benchmark set,
  in the last digits. In deterministic runs of these 28 the same 8 are solved with and without it, and no loss shows:
  the work is 0.941 [0.808, 1.030] (90% interval) of that without the change. That is no gain either: it comes from one
  model, on which other random seeds go both ways.
- **A first solution for models made of a few equations over many integer variables.** Such a model asks how often to
  take each of many items so that several totals come out exactly. Rounding a relaxed solution almost never meets all
  totals at once, and popso could run to its time limit without any solution. Now it recognises the form, and where
  the first relaxation gave no solution it looks for one with a method made for exact equations (lattice basis
  reduction). `MILP_LATTICE_EQ=1` is the new default (new since v0.19.0; `0` gives the old behaviour). One model of the
  MIPLIB 2017 benchmark set has this form. v0.19.0 finds no solution for it in 120 s; now it is solved within a few
  seconds in 6 of 6 runs. The method proves nothing, and in small tests it found nothing where every variable was
  yes/no and there were five equations or more. It is tried once and then gives up: on four larger models made for the
  test, with up to 90 equations and 100,000 variables, it found nothing and took 0.1 to 2.4 s. Models of any other form
  are solved as before.
- **`MILP_START_REPLAN=1` (new, off by default) repairs a complete integer start that a small change of the data made
  infeasible.** Such a plan (a site lost some capacity, a machine is not available, a demand grew) was dropped when its
  decisions, all kept, no longer fitted. With the switch popso frees the decisions behind the violated constraints,
  keeps the others and looks once for a feasible plan, within the limits that a start has anyway. On 7 changed plans
  made for the test 6 were dropped without it; it saved 5 of them, and no run ended with a worse objective at the same
  work limit. The first solution can come later: in two of the five it did, after 48% and 76% more work, at about half
  the cost of the first solution found without the repair.

## v0.19.0 — 2026-12-23

This release is about speed. Twenty-eight internal switches have a new default. Ten make popso faster, most of them on
kinds of model that are common in planning, routing, network design and scheduling; eight recognise a rare kind of model
and solve it, or start it, with a method of its own; ten are corrections, eight of them for quadratic models. Each is
described below with the value that gives the old behaviour. Where an entry calls a switch "new since v0.17.9",
v0.18.0 had it too, turned off.

**One change of behaviour:** a continuous model with a convex quadratic objective or constraint is answered OPTIMAL only
where a bound proves the solution. In rare cases the status is now NUMERIC (`NUMERICAL_ERROR` in the C and Python
interfaces) for a solution that v0.18.0 called OPTIMAL (the first entry below).

**Speed.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux
x86-64 on an AMD EPYC 4465P) the time against v0.18.0 is 0.727 [0.653, 0.802] (90% interval; shifted geometric means
32.5 s against 45.1 s). 326 of 720 runs are solved against 292 (111, 109 and 106 on the three seeds against 98, 98 and
96), none is answered wrong and none crashed. The gain has two parts. Thirteen models are solved only by the new version,
34 of their 39 runs: app1-2, assign1-5-8, brazil3, both chromaticindex models, csched008, glass4, k1mushroom,
neos-1354092, neos-3046615-murg, peg-solitaire-a3, splice1k1 and tr12-30. On the other 227 the time is 0.862
[0.810, 0.913], with 292 runs solved by each. One run (rocI-4-11, seed 1) is answered OPTIMAL -6020303 in both versions,
where the known optimum is -6020203; its solution meets the constraints within the tolerance of 1e-6.

In deterministic runs of the 240 models (one seed, 2 threads, work limit 2e11, the default gap of 1e-4) 108 are solved
against 96, none is lost and none is answered wrong. New are the thirteen above without brazil3 and glass4, and pg5_34.
The timed runs were made on the release candidate before five switches for continuous quadratic models went on; in
deterministic runs the release searches all 240 models as that candidate did.

**Slower models, and runs that are lost.** Of the 240 models 48 are faster by a factor of more than 1.10 and 14 are
slower by more than that. sp150x300d takes about twice as long on every seed, 0.1 s now. The slowest others are
nu25-pr12 (1.80 times: 4.2 s to 7.5 s, the shifted geometric mean of its three seeds), nursesched-sprint02 (1.48: 6.5 s
to 9.6 s, slower on every seed), neos-3627168-kasai (1.34) and net12 (1.32); nu25-pr12 and nursesched-sprint02 take the
same path in both versions in the deterministic runs. 40 runs are gained and six lost: mas74, supportcase40 and
tbfp-network on seed 2, netdiversion on seed 1, supportcase33 and supportcase40 on seed 3. Each of these models is still
solved on another seed. On two unsolved models, academictimetablesmall and neos-4532248-waihi, seed 2 ends without a
solution where v0.18.0 has one. The other way round it is 11 runs: seven are solved now, and four have a first solution
(academictimetablesmall, milo-v12-6-r2-40-1, momentum1 and rd-rplusc-21, one seed each).

On momentum1, which popso does not solve, one of three deterministic runs ends at the limit on the work without a
solution where v0.18.0 has one of 147675.04; on the other two both have one, each the better one once. The cause is one
more cut at the root (`MILP_CANCEL_AGG=1`), after which the search takes another path. In the timed runs it has a solution
on all three seeds (128449.30, 115553.86 and 115559.54), and v0.18.0 on two (115551.08 and 115586.97 on the last two).

**Known issues of v0.18.0 that are gone:**
- An unbounded model with an integer variable in a direction that gains less than the solver's tolerance ran to its
  limit, and without such a variable it was mostly NUMERIC. Nearly all of both are answered UNBOUNDED now
  (`MILP_NODE_BAND_RAY=1`, `MILP_LP_BAND_RAY=1`).
- Models with integer variables, a convex quadratic objective or constraint and constraints `x <= M z` with M about 1e9
  could be answered INFEASIBLE, or OPTIMAL with a solution that is not the best one (`MILP_OA_PROOF=1`). Of the 1,057
  such models with a quadratic constraint v0.18.0 answered 20 wrongly, ended 143 NUMERIC and returned a false solution
  for 17 of these; now all are right.
- Continuous models with a convex quadratic constraint and large numbers were answered INFEASIBLE although they have a
  solution (`MILP_CONIC_INFEAS=1`). Of 9,600 models with hardly any room around their solution 15 still are.
- A false solution where a binary variable, off its integer by a millionth, opens a quadratic constraint or multiplies a
  variable with a huge bound (`MILP_QUAD_INT_SLACK=1`). The nonconvex model in tiny units that was answered -8 for
  -8.472222222 is right with the same switch.
- Quadratic models with variables in tiny units (`MILP_COL_UNIT_QUAD=1` with `MILP_QP_BOUND=3`, `MILP_QP_SUBST=1` and
  `MILP_QP_DEFECT=1`). Of 3,030 such models that are not convex 6 stay wrong.

**The other known issues of v0.18.0 stay as they are listed there**, among them small models whose numbers differ widely
in size (of the 38,000 models built to break the solver 293 are answered wrongly, as in v0.18.0; 35 that had no answer
are now right), a linear program answered INFEASIBLE where one constraint is almost a multiple of another one, and a
quadratic model that is unbounded only along a very flat direction.

**All changes:**

- **On continuous models with a convex quadratic objective or convex quadratic constraints OPTIMAL now means that a bound
  proves it.** `MILP_QP_BOUND=3` is now the default (new since v0.18.0, which had `2` to opt in to; `0` gives the old
  behaviour). Until now such a model was answered OPTIMAL when the method that solves it stopped, and with linear
  constraints the bound printed was the objective again. Now popso computes a bound from the solution and its dual values.
  The status is OPTIMAL where that bound proves the solution to within the requested gap, or to within 1e-6 where less is
  asked. Otherwise it is NUMERIC, with the solution and the bound, and the log line
  `QP: the bound ... proves the point ... to a gap of ...` gives the distance. Where Q is convex only up to rounding popso
  increases its diagonal a little, and that could give an unbounded model an optimum, answered OPTIMAL. The direction
  along which the model as read improves without end now counts, and the answer is UNBOUNDED.
  - Why v0.18.0 shipped with this off: with `MILP_QP_BOUND=2` five convex QPLIB models with quadratic constraints
    (QPLIB_2468, QPLIB_2784, QPLIB_2862, QPLIB_3185 and QPLIB_3312) ran to the time limit without a bound. Their
    variables have no limits of their own, only those that a quadratic constraint gives them, and there the smallest
    error in a dual value left no bound at all.
  - What is new in `3`: the quadratic constraints go into the objective with their dual values, which gives these
    variables curvature, and the dual values are corrected for the other variables without limits. All five models are
    OPTIMAL in 0.1 to 6 s, as in v0.18.0, now proven to gaps of 8e-9 to 4e-7. Where a solution is still not proven, the
    linear approximations get a limited amount of work, and the answer is then NUMERIC with that solution, not a run to
    the time limit.
  - This default and those of the next three entries belong together and were measured together, against the settings of
    v0.18.0:

    | models | number | wrong answers | right answers lost |
    |---|---|---|---|
    | Maros-Meszaros, QPLIB, CBLIB, and small models with a quadratic constraint | 4,820 | 17 → 0 | 0 |
    | bounded variables, Q with a tiny negative eigenvalue (`--gap 1e-4`, the default) | 2,379 | 68 → 0 | 1 |
    | the same, `--gap 1e-6` | 2,379 | 110 → 0 | 1 |
    | random models with exactly known answers, half with numbers of 1e3 and more | 7,800 | 237 → 228 | 3 |
    | built to be unbounded | 1,100 | 22 → 14 | 0 |

    Of the first row 34 models that had no answer (NUMERIC) are now right. A right answer that is lost ends NUMERIC. What
    stays wrong in the last two rows is as in v0.18.0: mostly models with large numbers in a quadratic constraint,
    answered INFEASIBLE, and unbounded ones answered OPTIMAL.
  - Time is unchanged within the noise of the measurement: a ratio of 1.022 on Maros-Meszaros, 1.043 on QPLIB, 1.054 on
    CBLIB, where every model takes the same path as before, and 0.839 on the small models. One model takes longer by a
    factor: QPLIB_3247 0.7 s instead of 0.04, for the proof.
- **Fixed: wrong answers on quadratic models with variables in small units** (default settings, every release since
  v0.10.0; a known issue since v0.17.9). A continuous variable measured in a small unit has tiny coefficients. In a model
  with a quadratic objective or quadratic constraints popso could leave such a variable far from its place and answer
  OPTIMAL with a wrong objective, or INFEASIBLE or UNBOUNDED. It started at units of about 2^-15 (3e-5 of the ordinary
  one). Two least-squares models with variables in units of 2^-30 were answered 48.31 for the optimum 27.32 and 328.8 for
  20.61. `MILP_COL_UNIT_QUAD=1`, opt-in since v0.17.9, is now the default (`0` gives the old behaviour): a variable whose
  coefficients are all below 2^-12 (about 1/4000) of the largest ones in its constraints is brought to an ordinary unit
  for the solve. The solution is returned and checked in the model's own unit, and the model solved again without the
  change where it does not hold there.
  - Why v0.18.0 shipped with it off: QPLIB_8515, a convex QPLIB model that is OPTIMAL in 0.05 s without it, had no solution
    at the time limit with it. The next entry is the cure.
  - Before and after, on small random models with variables in small units (one thread, `--gap 1e-6`; measured with the
    entry above and the next one):

    | models in small units | number | wrong answers | no answer (NUMERIC, time limit, refused) |
    |---|---|---|---|
    | quadratic objective, continuous variables | 17,194 | 1237 → 0 | 2921 → 0 |
    | quadratic objective, with integer variables | 7,059 | 276 → 0 | 1139 → 4 |
    | quadratic objective, with SOS, indicators or the like | 2,845 | 102 → 0 | 1714 → 1 |
    | with a quadratic constraint | 6,183 | 706 → 0 | 264 → 2 |
    | not convex | 3,030 | 83 → 6 | 216 → 2 |

    The six nonconvex models that stay wrong are wrong in the same way without the switch.
- **A quadratic objective that is convex only together with the equality constraints is solved as a convex one**
  (`MILP_QP_SUBST=1`, new and on by default; `0` turns it off). Such an objective has products with variables that have no
  square of their own, and an equation defines each of these variables. Taken alone it is not convex, and popso either
  took the products for rounding errors (in small units) or searched for a solution by spatial branch-and-bound. Now each
  of these variables is replaced in the objective by what its equation says, where the objective is then convex. The
  constraints stay as they are, and the objective and the dual values are reported for the model as it was read. If the
  objective of the solution, computed from the model as read, differs by more than the requested gap, the model is solved
  again without the change.
  - QPLIB_8515, with 8,001 such variables, is OPTIMAL in 0.05 s, as in v0.18.0. The previous entry's change alone lost it.
  - Of 400 random models built to be of this kind, some in small units, 28 were answered wrongly before, all of them in
    small units, and none is with the three changes so far.
- **Where Q is convex only up to rounding, a continuous model is split into parts until its answer is proven**
  (`MILP_QP_DEFECT=1` and `MILP_QP_SHIFT_MARGIN=1`, now the defaults; both were in v0.18.0, off and not listed there).
  Rounded input can leave Q with a tiny negative eigenvalue. popso increases the diagonal of Q by as much as it lacks and
  solves the convex model. Over a wide range of the variables that increase is worth more than the requested gap: a model
  with 4 variables between -1000 and 1000 was answered OPTIMAL 0 at `--gap 1e-6`, and its optimum is -2.46e-4. The first
  entry's bound allows for the increase, so with it alone such a model ends NUMERIC. Now the range of the variables with
  an increased diagonal is halved, again and again, until the bound proves the best solution to within the requested gap
  (or 1e-6). In each part the increase is worth less, by the square of the width.
  - Why v0.18.0 shipped with this off: it acts only together with `MILP_QP_BOUND` at 2 or 3.
  - On 2,379 such models with bounded variables the first three changes alone turn 51 right answers into NUMERIC at the
    default gap and 132 at `--gap 1e-6`. With this one it is 1 at each, and none is wrong, where 68 and 110 were wrong in
    v0.18.0.
  - The search takes at most 1,000 parts, or `--node-limit` if that is less, and each is a solve of the whole model; the
    line `Nodes:` counts them. If they do not close the gap, the status is NODE_LIMIT with the best solution and the bound
    so far. If the better solution comes from a part, the answer has no dual values. Every variable with an increased
    diagonal needs finite limits, given or implied by the constraints; otherwise nothing is split.
  - `MILP_QP_SHIFT_MARGIN=1` keeps the bound of a narrowed range below the minimum: a test of convexity had let through a
    matrix that was not quite convex, and one bound came out as -1.53e-4 for the optimum -2.46e-4. `MILP_QP_DEFECT=1`
    turns it on by itself, so its own value matters only with `MILP_QP_DEFECT=0`.

- **Faster: routing and sequencing models whose order comes from start times** (`t_j >= t_i + d - M (1 - x_ij)`, the
  Miller-Tucker-Zemlin constraints). `MILP_ORDER_CYCLE=1` is now the default (new since v0.17.9; `0` gives the old
  behaviour). The linear program sees next to nothing of such constraints, so the chosen arcs could close a cycle there,
  which no solution can. popso now reads the graph from the constraints and adds cycle and subtour cuts at the root,
  where a short trial shows that they raise the bound. In deterministic runs with three seeds, MIPLIB's swath1 takes
  at most 0.049 times the work, swath3 at most 0.114, and two built travelling salesman models at most 0.011. A model
  without such a graph is solved as before.

- **Faster: production planning models in which the continuous amounts link two kinds of constraints** (what each item
  needs, what each machine or period can give). `MILP_CANCEL_AGG=1` is now the default (new since v0.17.9; `0` gives the
  old behaviour). Added up with the right factors, such constraints lose their continuous variables, and what is left is
  a knapsack over the integer ones, from which popso now builds cuts at the root. In deterministic runs with two seeds
  the MIPLIB models pg5_34 and pg take at most 0.12 and 0.34 times the work and unitcal_7 at most 0.69; over the 31
  models named for it the work is 0.886 times what it was, and 24 of 62 runs are solved instead of 21. Two runs took more
  than 3 % longer: timtab1 (1.13, one of two seeds) and thor50dday (1.07, one of two seeds). A model without such a sum is
  solved as before.

- **Faster: models with constraints over many integer variables but few different coefficients**, such as "enough trains
  of 238 and of 322 seats". `MILP_ROW_HULL=1` is now the default (new since v0.17.9; `0` gives the old behaviour). popso
  lists the smallest (or largest) combinations that meet such a constraint, with up to six different coefficients, and
  takes the cuts at the root from their exact convex hull, which rounding with one divisor misses. MIPLIB's roll3000 takes
  0.44 times the work over six seeds (deterministic); on n3div36, which is not solved in 150 seconds, the gap of the bound
  goes from 12.1 % to 5.1 %. A model without such a constraint is solved as before.

- **Faster: network design models in which capacity is bought in whole units** (cables, trains, machines).
  `MILP_MCF_MODULES=1` is now the default (new since v0.17.9; `0` gives the old behaviour). popso looks for groups of
  nodes whose demand needs more units than the linear program pays for, and rounds the capacity across the cut up; it
  also recognises networks whose constraints carry totals beside the flows. MIPLIB's n5-3 takes at most 0.18 times the
  work and 31 to 48 nodes instead of about 1000 (three seeds, deterministic). On 50v-10 and cost266-UUE, unsolved with
  and without, the bound is better after the same work on all six runs. The search for such groups has a price where they
  bring nothing: 7 to 16% of the work on beasleyC3 (ten seeds, without the next entry's constraints), which with it took
  1.04 times the work (90% interval 0.78 to 1.39). Beside the next entry's constraints h80x6320d takes 1.29 times the work
  with it (1.21 to 1.37, twelve seeds), which is still 0.64 times the work without both. A model without a network is
  solved as before.

- **Faster: network design models in which goods flow through a network whose links must be opened first** (one kind of
  goods, a fixed cost for each link; also planning when to produce and what to stock). `MILP_DICUT=1` is now the default
  (new since v0.18.0; `0` gives the old behaviour). To the linear program a link that carries little is hardly open and
  costs next to nothing. Before presolve, popso now looks for groups of places whose demand cannot be met without opening
  more of the links into them, and adds a constraint for each. In deterministic runs with three seeds the MIPLIB models
  p200x1188c, mc11 and beasleyC3 take 0.029, 0.034 and 0.060 times the work, tr12-30 0.26, exp-1-500-5-5 0.34 and
  h80x6320d 0.54. On thor50dday, which stays unsolved, the bound after 120 seconds is 36539 instead of 27374. A model
  without such a network is solved as before.

- **Faster: models in which a few weights decide which option of each group is the best** (which portfolio, which plan
  comes first on each day). `MILP_ARGMIN_WEIGHTS=2` is now the default (new since v0.17.9; `0` gives the old behaviour).
  popso recognises such a model and searches over the weights instead of over the thousands of yes/no variables that say
  which option it is. MIPLIB's app1-2 was not solved in 200 seconds and is now proven at -41 without a search tree, as is
  app1-1 at -3. The other 238 models of that benchmark set are solved as before.

- **Faster: data mining models that look for the best rule** (which few of some dozens of properties to use, so that the
  examples it covers are worth the most). `MILP_ITEMSET_ENUM=2` is now the default (new since v0.18.0; `0` gives the old
  behaviour). Every one of the thousands of yes/no variables for the examples is decided by the few for the properties;
  popso recognises this and goes through the sets of properties instead, with exact sums. MIPLIB's splice1k1 and
  k1mushroom, which three and two of three runs did not solve in 200 seconds, and hypothyroid-k1, which took 5 to 9, are
  proven optimal at -394, -3288 and -2851 in less than 0.1 seconds after reading, without a search tree. No other model
  of that benchmark set has this form.

- **Faster: models that divide items into equal groups and pay for every property that is not spread evenly.**
  `MILP_BALANCE_SPLIT=3` is now the default (new since v0.17.9; `0` gives the old behaviour). popso proves from the counts
  alone which properties cannot be spread evenly, and builds a division that is even in all the others by halving the
  groups again and again. MIPLIB's neos-1354092, for which popso found no solution before, is proven optimal at 46 in 0.3
  seconds. A model without that structure is solved as before.

- **Faster: assignment and routing models with several identical items** (trucks of one kind, orders for the same
  product). `MILP_MERGE_ITEMS=1` is now the default (new since v0.17.9; `0` gives the old behaviour). Presolve finds items
  that can be exchanged without changing anything and solves for how many of them take each option instead of which one;
  the solution is split up again afterwards. In a timed comparison with twelve seeds the MIPLIB models neos-957323,
  neos-960392, drayage-25-23, drayage-100-23 and fiball take 0.022, 0.080, 0.066, 0.170 and 0.190 times as long. It
  acts on 12 of the 240 models of the benchmark set; on the other seven of them the time is 0.971 times what it was.

- **Faster: models in which most of the integer variables are interchangeable.** `MILP_FOLD_INT=1` is now the default (new
  since v0.17.9; `0` gives the old behaviour). After presolve popso looks for groups of integer variables of which only
  the sum matters, and solves for the sums where a proof shows that every sum can be split up again. It does so only where
  at most half of the variables remain. MIPLIB's neos-4722843-widden takes 0.175 times the work (one seed). On the five
  models of the entry above the items are merged first and nothing is left to fold.

- **Fixed: wrong answers on models with a quadratic objective and integer variables where the interior-point method fails
  at the root** (since v0.16.0). `MILP_OA_PROOF=1` is now the default (new since v0.17.9; `0` gives the old behaviour).
  The outer approximation takes over such a model, and once all integer variables were fixed it took the interior-point
  method's word that nothing feasible is left, although that word can be wrong; the best solution could be lost with it. It
  now asks for a proof on the model's own constraints, and otherwise solves the rest again. This ends v0.18.0's known
  issue of the constraints `x + M z <= M` and `x <= M z` with `M` around 1e9: the 10 wrong answers of 1471 generated
  models are right, and no right answer is lost. On QPLIB_3871 (300 seconds, 4 threads, seeds 0 to 2) 252 cases had been
  closed that way; its best solution goes from 250.90 to 204.37, 202.18 and 200.48 (best known 197.33).

- **Fixed: models with a convex quadratic constraint and large numbers answered INFEASIBLE although they have a
  solution** (v0.17.9's known issue). `MILP_CONIC_INFEAS=1` is now the default (new since v0.17.9; `0` gives the old
  behaviour). The interior-point method's claim that no solution exists is now given as the answer, or used in the
  search, only if the model's own constraints prove it. Of 2,295 generated models with a known solution 292 were
  answered INFEASIBLE and none is now; of 9,600 whose constraint leaves hardly any room, 1,284 and now 15. No answer
  changes on the 33 quadratic models, the 138 of Maros and Meszaros and the 157 of CBLIB. The price: where popso cannot
  prove a right claim, a model without a solution ends NUMERIC (44 of 1,000 that miss one by only 1e-6 of their data).

- **Fixed: a wrong solution where a binary or integer variable multiplies a variable with a huge or no bound, or opens a
  quadratic constraint through a large coefficient** (v0.17.9's known issue, since v0.10.0). `MILP_QUAD_INT_SLACK=1` is
  now the default (new since v0.17.9; `0` gives the old behaviour). An integer variable may be off its integer by a
  millionth; times a large number that hid a violated constraint. popso now checks such a constraint with the integer
  variables rounded and put into it. Of 3,060 generated models 30 ended OPTIMAL at a wrong value and 1 does now; 201
  stopped at a limit with a solution that is none, and none does; 507 ended NUMERIC and 5 do. No right answer is lost.

- **Fixed: some unbounded models ended NUMERIC instead of UNBOUNDED.** `MILP_LP_BAND_RAY=1` is now the default (new
  since v0.17.9; `0` gives the old behaviour). Where a model is unbounded only in a direction that gains less per unit
  than the solver's tolerance (1e-7), popso said since v0.18.0 that it has no proof. It now asks, before it gives that
  answer, whether the model has any direction that improves without end, checks it in exact arithmetic and answers
  UNBOUNDED. Of 2,960 such random models 2,832 ended NUMERIC and 3 do now (2,816 and 8 without presolve); no answer
  became wrong.

- **Fixed: with an integer variable in such a direction the solve did not end by itself** (v0.18.0's known issue).
  `MILP_NODE_BAND_RAY=1` is now the default (new since v0.18.0; `0` gives the old behaviour). The search split the range
  of that variable again and again, and what lay beyond each split was unbounded as before. It now asks once, the first
  time that a subproblem gives no bound, whether the model has a direction that improves without end, checks it in exact
  arithmetic and answers UNBOUNDED. Of 1,908 runs of unbounded models of this kind 1,686 ended at their time limit of 3
  seconds and none does now. Of 7,626 runs of all such models 7,605 are now answered UNBOUNDED; 2 still end at the limit,
  10 NUMERIC, 7 OPTIMAL and 2 INF_OR_UNBD. None of 10,134 runs of similar models that are bounded or have no solution is
  answered UNBOUNDED; 2 of them that ran to the limit before now end NUMERIC.

- **Eight more rare kinds of model are recognised and solved by a method of their own, or started from a solution of
  their own** (new defaults). As with the four kinds that v0.18.0 recognises, popso looks at the model as it is read, and
  for any other model the search is unchanged; the looks cost at most 0.4% of the work (on one model; 0.25% or less on the
  others). Of the 240 models of the MIPLIB 2017 benchmark set nine are of these kinds. The other 231 have the same status,
  objective, bound, nodes and simplex iterations as before (one thread, deterministic, a limit of 1e10 on the work), 8 of
  them once that limit is raised by the looks, which count as work. No answer is wrong: on the random models of popso's
  search and presolve tests (three seeds) the eight change no result, and small random models of six of the kinds with a
  known exact optimum are all answered right (3,600 of each kind). The other two kinds only get a first solution, which is
  checked against the model in exact integers. All this was measured before most of v0.18.0's corrections were added.

  | model (4 threads, 120 s, gap 1e-6, 12 seeds) | solved | time, new / old (90% interval) | to switch it off |
  |---|---|---|---|
  | enlight_hard | 12 → 12 | 0.42 (0.39 to 0.44) | `MILP_PARITY_FIX=0` |
  | assign1-5-8 | 0 → 12 | 0.023 (0.022 to 0.025) | `MILP_PARTITION_MAX=0` |
  | neos-3046615-murg | 0 → 12 | 0.016 (0.015 to 0.017) | `MILP_SCHED_PRED=0` |
  | neos-1171737 | 6 → 12 | 0.029 (0.023 to 0.037) | `MILP_PAIRED_PATTERNS=0` |
  | chromaticindex512-7 | 0 → 12 | 0.0092 (0.0090 to 0.0093) | `MILP_BLOCK_COLOR=0` |
  | chromaticindex1024-7 | 0 → 12 | 0.0099 (0.0098 to 0.0101) | `MILP_BLOCK_COLOR=0` |
  | graph20-20-1rand | 12 → 12 | 0.024 (0.020 to 0.029) | `MILP_CUT_PACK=0` |
  | peg-solitaire-a3 | 0 → 12 | 0.013 (0.012 to 0.013) | `MILP_STAGE_BEAM=0` |
  | csched008 | 0 → 12 | 0.021 (0.015 to 0.037) | `MILP_CUMULATIVE=0` |

  An unsolved run counts as 120 s, so the ratios of models that the old version does not solve are too close to 1. The
  ratio is taken after adding 1 s to each time. The new run is faster in all 108 pairs. Eight of the nine models take less
  than 2.5 s on every seed. csched008 takes 0.6 to 1.6 s on 11 of the 12 seeds and 55 s on the other one, where popso's own
  method reached its limit and the ordinary search had to find the schedule.

  Solved without a search tree (enlight_hard, assign1-5-8, both chromaticindex models and graph20-20-1rand on all 12 seeds,
  csched008 on 11 of them):

  - **Parity equations**: integer equations in which 0-1 variables have the coefficient 1 or -1 and one integer variable
    of its own has 2 or -2 say whether the number of ones is odd or even. Where several of them together leave each 0-1
    variable only one value, presolve fixes them all. The linear program sees nothing of this.
  - **Partitions with the largest load paid**: 4 to 32 items go into bins of given sizes, all equal but for at most one,
    and for each item the largest of its loads over the bins is paid. Solved by going through the partitions, with exact
    integer costs. There is a limit on this work; where it is out of reach popso gives up early and the ordinary search
    goes on.
  - **Coloring a conflict graph with the fewest colors** (2 to 32 colors; each object is in two groups for each color, such
    as an edge at its two ends): each block of the graph is colored on its own.
  - **The most disjoint cuts of a graph** (2 to 64 slots that may each take a cut, 2 to 63 edges, each in one cut at most):
    popso lists the cuts and searches for the most disjoint ones. This work has a limit too; graphs with a vertex joined to
    everything can reach it, and are left to the ordinary search.
  - **The shortest schedule of jobs that share one resource**, written with a 0-1 variable for each job and start time:
    popso proves one deadline after the other impossible, and places the jobs within the first that is not. Both steps have
    a limit. On csched008 7 of 60 other seeds reach it (one thread, deterministic); the ordinary search then goes on from
    the bound that is proven, and can take long.

  Given more to work with, and then searched as before:

  - **Jobs on one machine with a 0-1 variable for each order**: popso adds constraints that say that a job cannot start
    before the jobs placed ahead of it are done. This is `MILP_SCHED_PRED=2`, an opt-in switch in v0.18.0 and now the
    default; v0.18.0's entry describes it.
  - **Repeated blocks under common ceilings** (as neos-1171737: every block may take a few of the same goods, each good has
    one ceiling over all blocks, and as much as possible is to be placed): popso lists what one block can hold, and looks
    for one filling per block that meets every ceiling exactly.
  - **Sequences of moves on 0-1 states** (as peg-solitaire-a3: one move in each stage, and the last state counts): popso
    looks for a sequence of moves by a beam search, which goes on from the most promising states of each stage.

  The last two run only where no starting solution is given, and prove nothing: a solution they find is checked in exact
  integers and given to the search as its first one. The log names a method only where it knew the model, or where its
  switch is set; `--verbosity 2` shows all the looks. The constraints added to scheduling models have a line
  `Schedule rows (...)` of the same kind.

## v0.18.0 — 2026-12-23

Forty-two internal switches have a new default. Thirty-eight of them are corrections, nearly all for wrong answers on
models whose numbers are very large, very small or far apart; four recognise rare kinds of model and solve them by a
method of their own. Each is described under the changes below, with its price and the value that gives the old
behaviour. **Upgrading is recommended for models of these kinds:**
- A quadratic objective with integer variables and large coefficients, such as constraints `x <= M z`. Of 600 random
  models for each M, v0.17.9 answers 38 wrongly at M = 1e9 and 116 at 1e10, and returns the optimum of 49, 169 and 136
  as NUMERIC at 1e6, 1e7 and 1e8; this release none (`MILP_QP_PRESOLVE_ROWS=1` and two more).
- A convex quadratic objective or constraint with variables that are free or have wide bounds. 513 of 4,000 random
  models that have an optimum were answered UNBOUNDED, now none (`MILP_QUAD_RAY=1`).
- Quadratic constraints: a solution could miss one by up to 1.5e-3, with ordinary numbers too (`MILP_QC_POINT=1`). And
  quadratic models that are not convex: 24 of 511 random ones were answered OPTIMAL with a solution worse than the
  optimum by more than the gap allows, now none (`MILP_SPATIAL_GAP=1`).
- Linear and mixed-integer models with variables in tiny units, or with a variable that has only tiny coefficients and a
  very large range: 259 of 10,000 random models with such a continuous variable and 53 of 1,018 with such an integer one
  were answered wrongly, now none (`MILP_COL_UNIT=3`, `MILP_LP_COL_SCALE=2` and three more).
- Linear and mixed-integer models whose numbers differ widely in size. Of 100,000 small random ones 263 were answered
  wrongly, now 23. On 38,000 small models of 19 kinds, most of them built to break the solver, wrong answers go from 669
  to 293: 231 are right now and 146 end NUMERIC, and one that had no answer is wrong.

This release does not make popso faster on most models (the figures are below). The gain is on the four rare kinds that
it now recognises.

**The price of the corrections.** NUMERIC (`NUMERICAL_ERROR` in the C and Python interfaces) means: the solution and its
objective are returned, but popso does not claim that they are optimal. Each entry below gives its own price; in short:
- Some right answers end NUMERIC: 40 of the 38,000 models above, where 303 that had no answer are now right. 33 of the
  40 are unbounded only in a direction that gains less than the solver's tolerance, for which popso used to give a
  finite optimum. Of 4,074 random models with quadratic constraints 11 go from OPTIMAL to NUMERIC.
- Of the 513 convex quadratic models above, 182 now end NUMERIC and 2 at the time limit; the others are right.
- Quadratic models that are not convex: of the right answers on 1,217 random ones 14 end NUMERIC at the default gap, and
  at `--gap 1e-6` 41 end NUMERIC and 18 at the time limit of 80 s. Where popso has to search a second time, a small
  model can take far longer: the worst one that finished took 773 times the instructions.
- A linear model with an integer variable that is unbounded only below the tolerance can run until its limit (known
  issues).
- A search can take another path. Most of what the 240 models of the MIPLIB 2017 benchmark set and our quadratic test
  sets show is small and goes both ways, but with a low node limit five quadratic models now end without the answer they
  had. slay07h and slay09m (CBLIB) were OPTIMAL within 200 nodes and now stop there; without the limit they are OPTIMAL
  as before, after 229 and 278 nodes instead of 149 and 193. On no7_ar25_1 and achtziger_stolpe07-5.1flowc (CBLIB, 200
  nodes) and QPLIB_2958 (50 nodes) no solution is found within the limit, where one was. Without it no7_ar25_1 is
  OPTIMAL in 90 s instead of 134 s, and QPLIB_2958 has the same solution as before at 300 s; achtziger_stolpe07-5.1flowc
  has none at 300 s, where v0.17.9 has one of 45.09. The reason is the same in all five: the simplex method decides ties
  by a new rule (`MILP_LP_RATIO_DEGEN=2`, in the entry on optima missed by the simplex method), ends at another vertex,
  and the search branches differently. `MILP_LP_RATIO_DEGEN=0` gives the old rule.

**Speed.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux
x86-64 on an AMD EPYC 4465P) the time against v0.17.9 is 0.948 [0.895, 0.992] (90% interval; shifted geometric means
45.1 s against 47.6 s). 286 of 720 runs are solved against 282 (95, 94 and 97 on the three seeds against 94, 92 and
96), none is answered wrong and none crashed. **All of the gain comes from the four models that popso now recognises**
(supportcase18, qap10, eil33-2 and neos-911970: 12 of their 12 runs solved against 7). On the other 236 the time is
1.006 [0.996, 1.017], no significant difference, with 274 runs solved against 275. One run (rocI-4-11, seed 1, stopped
at the time limit) returns -6020303 where the known optimum is -6020203; its solution meets the constraints within the
tolerance of 1e-6, as in some runs of earlier releases.

In deterministic runs of the 240 models (2 threads, work limit 2e11, the default gap of 1e-4) 98 are solved against 96
(supportcase18 and supportcase26 gained, none lost) and none is answered wrong; 168 runs have the same status,
objective, bound and number of nodes as v0.17.9's. The timed runs were made on the release candidate while two switches
for quadratic models, now off again, were still on; in deterministic runs the release searches all 240 models as that
candidate did. The set of 63 models of ordinary size and the quadratic models were not timed for this release. In work,
on the quadratic models that both versions solve under the node limits of our tests, it is 0.998 on 63 CBLIB models (at
most 2.41 on one) and 1.033 on 18 QPLIB models (at most 1.54).

On single models of the 240, 20 take more than 1.10 times as long and 18, the four above among them, are faster by more
than that factor. The slowest are nu25-pr12 (2.44 times: 4.0 s to 9.8 s, the shifted geometric mean of its three
seeds), app1-1 (2.25: 3.7 s to 8.3 s), neos-960392 (1.28) and neos-1171737 (1.27). Slower by more than 10% on every
seed are only four short ones, by at most 1.1 s: neos-787933 (1.20), neos17 (1.17), decomp2 (1.15) and swath1 (1.14).
The fastest apart from the four are nursesched-sprint02 (0.62: 8.7 s to 5.4 s), roll3000 (0.76) and ns1830653 (0.77).
Lost are neos-1171737 on seeds 2 and 3, mas74, rococoC10-001000 and triptim1 on seed 1, and pg5_34 and tbfp-network on
seed 3. Gained are supportcase18 on all three seeds, neos-911970 on seeds 1 and 2, neos-1171737 and supportcase33 on
seed 1, supportcase40 on seed 2, and mas74, neos-4722843-widden and ran14x18-disj-8 on seed 3.

**Corrections to the notes of v0.17.9:**
- "5 of 1,060 random convex models" with a quadratic constraint and a large M answered wrongly was too low. On 1,057 of
  these models (three are left out: in two of them the reference itself was wrong, one is a tie) v0.17.9 answers 36
  wrongly at default settings: 14 through the integer tolerance, for M from 1e6 to 1e12, and 22 at M = 1e9 or more
  INFEASIBLE or with a solution that is not the best one. It is 20 now, all of the second kind (known issues).
- "One of 400 convex models built to be unbounded" is answered OPTIMAL: more models show it more often (known issues).

**Known issues.** Most were found on small random models built to break the solver. Where a switch helps, the entry
names it, with what it is known to cost; nearly all of these switches are off by default. Where an entry names none,
this release has none for it. The cases of the randomized tests known to be answered wrongly are listed in
`tests/data/fuzz_known_wrong.txt`. What v0.17.9's list has and this one does not is fixed by the entries below.

Quadratic models:
- **A model with integer variables, a convex quadratic objective or constraint, and constraints such as `x <= M z` can
  be answered INFEASIBLE although it has a solution, or OPTIMAL with a solution that is not the best one, when M is
  about 1e9 or more** (since v0.16.0). It happens where the interior-point method fails at the root and the outer
  approximation takes over: 10 of 1,471 random models with a quadratic objective and M = 1e9 (11 with `--no-presolve`),
  and 20 of 1,057 with a quadratic constraint and M from 1e6 to 1e12, all 20 at M = 1e9 or more. `MILP_OA_PROOF=1` gives
  the right answer on all of them. On the 1,057 it also answers 153 of the 160 that end NUMERIC, and loses no right
  answer.
- Models with large coefficients still end NUMERIC at times, often with the optimum as the solution: 143 of those 1,057
  models, and the last rows of the table in the entry on `MILP_QP_PRESOLVE_ROWS=1` below. That table also has the wrong
  answers left: 5 of 4,560 models where several variables share such a constraint, and 91 of 7,200 with coefficients up
  to 1e9 whose constraints cross or touch.
- A binary variable within the integer tolerance of 0 or 1 can open a quadratic constraint with a large M, and the
  solution returned is then better than any real one. This release does not call such a solution OPTIMAL on any of the
  1,057 models (v0.17.9: 14), but 17 of them end NUMERIC with one; two of the 17 have no solution at all.
  `MILP_QUAD_INT_SLACK=1` gives the right answer on 16 of the 17, and lost no right answer on our models.
- The same tolerance where a binary variable multiplies a variable with a huge or no bound: a nonconvex model with the
  optimum 3 stops at its time limit with the solution -2.25e15, and a model with the product of a binary and a variable
  with bounds of 1e12 to 1e16 ends NUMERIC with -6695.2 for -6251.626 (OPTIMAL in v0.10.0 to v0.17.9).
  `MILP_QUAD_INT_SLACK=1` avoids both false solutions.
- A model that is unbounded can be answered OPTIMAL when its objective falls along a direction, or a curve, by less than
  about 1e-9 of its largest coefficient (for instance costs near 1e7): at default settings 12 of 2,200 convex models
  built to be unbounded (one with integer variables, 11 continuous or mixed; one thread), 3 of 1,200 whose squares sit
  in a constraint, and 18 of 1,672 that are unbounded only along a curve; v0.7.1 has it already. `MILP_QUAD_DESCENT=1`
  (off by default) answers all of them UNBOUNDED or INF_OR_UNBD (T-0818).
- A continuous model with a convex quadratic constraint can be answered INFEASIBLE although it has a solution, when its
  numbers are large: 292 of 2,295 models built around a solution, 1,284 of 9,600 that have little room around it, 149 of
  8,300 with squares of low rank, and 73 of 800 whose constraint is shifted away from the origin. `MILP_CONIC_INFEAS=1`
  (off by default) gives INFEASIBLE only where the constraints prove it: 0, 15, 0 and 0 of these are then wrong. Its
  price: 8 of about 11,000 models of low rank that have no solution are answered OPTIMAL with it. In another set of
  small models of that kind, of 1,305 right answers INFEASIBLE 8 became OPTIMAL and 23 NUMERIC. On 33 quadratic test
  models, 138 Maros-Meszaros and 157 CBLIB models it changes no answer.
- Two bounds lie beyond the optimum, by 3e-5 and 7e-6, on models with a constant above 1e8 in the objective; with more
  than 3000 variables the bounds come from the interior-point method itself and are not checked.
- Variables in tiny units (a unit of 2^-15, about 3e-5, or less): wrong answers and NUMERIC, since v0.10.0. Of 1,437
  models with a quadratic constraint and such variables 17 are answered wrongly and 34 end NUMERIC (58 and 31 in
  v0.17.9). `MILP_COL_UNIT_QUAD=1` together with `MILP_QP_BOUND=2` answers all of them right; both are off by default,
  and the entries below say why.
- A nonconvex model with variables in tiny units, right in v0.17.9, is answered OPTIMAL -8 where -8.472222222 is
  possible. One generated model is known; it is right with `MILP_FIXED_SIDE_EXACT=0`, and in ordinary units.
- Five small nonconvex models whose optimum lies just below 0 (to -7.5e-7) are answered 0 at `--gap 0`.

Linear and mixed-integer models with a wide range of magnitudes:
- **A small model whose numbers differ widely in size can still be answered wrongly**: OPTIMAL with an objective that is
  too poor, and rarely INFEASIBLE or UNBOUNDED. It is 23 of 100,000 random models at default settings (30 without
  presolve). Chains of products of large factors (`p = P q`, `w = P p`) are the worst kind known: 240 and 44 of 2,000
  models of two kinds of the test above, and 2,125 of 16,000 of the hardest one. The simplest of them, minimize -q with
  p = P q, w = P p, v = w - q, w - v <= 1 and all variables >= 0, was answered 0 for -1; it now ends NUMERIC with 0,
  from P = 2^25 (3.4e7) on at default settings and from 2^19 on with `--no-presolve`, and is right for smaller P.
  `MILP_SUBST_EXACT=1` gives -1 for P = 2^25 and 2^26.
- A bounded linear program whose values differ by a factor of 2^74 (2e22) or more can still be answered UNBOUNDED, and
  from 2^60 on it ends NUMERIC (v0.17.9's notes have the example).
- **A linear program that is unbounded only below the solver's tolerance.** Where the objective improves by less than
  about 1e-7 for each unit of a variable, popso does not see that the model is unbounded (README). It mostly answers
  NUMERIC now, with a finite solution, and in rare cases still OPTIMAL: 10 of 104,000 random models at default settings
  and 8 without presolve. With an integer variable in such a direction the search may not end by itself and runs to its
  limit with the bound -inf (or inf, when maximizing). Set a limit, or a bound on the variable.
- The same along the slack of a constraint, with improvements of 1e-7 to 2.3e-5 per unit: 8 of 40,000 random models
  built near unbounded ones are answered OPTIMAL (44 before).
- **A model that is truly unbounded can still end NUMERIC, INF_OR_UNBD or at its limit, in rare cases.** Of the 1,010
  random unbounded models of the entry on `MILP_LP_RAY_CONE=1`, 3 get no answer UNBOUNDED: in one the new linear program
  does not find the direction, in one no feasible point of ordinary size is found beside the direction, and one ends
  INF_OR_UNBD before the new step. A model with quadratic or other nonlinear parts or with indicator constraints does
  not get the new step at all. There a direction that needs a tiny step of another variable, as in x2 + 1e-9 x3 >= -1e6
  with x3 falling and x2 rising by 1e-9 for each unit of it, can end NUMERIC where versions before v0.17.9 answered
  UNBOUNDED; `MILP_LP_RAY_VERIFY=0` does so too.
- **A bounded model in which one constraint is almost a multiple of another one is usually not solved**, where nothing
  but the difference between the two, about 1e-11 relative or less, bounds it: the answer is NUMERIC or a limit (it was
  UNBOUNDED: the entry on `MILP_UNBD_ORIG=1`). Example: maximize x + y with x - y <= 1, 3 x - 3.0000000000000004 y >= -3
  and x, y >= 0. On these numbers y is at most 1.4e16. When the two are equations, the answer can also be a wrong
  optimum, because presolve reads the rounding of their difference as a constraint of its own. That is rare since
  `MILP_SUBST_ROUNDOFF=1` is the default (its entry is below): 1 of the 6,000 generated models of that entry is answered
  so (-221913.37 for the optimum -221913.68), where it was 4, and none of 20,000 more. `MILP_COPY_DIFF=1` (off by
  default) replaces one of two such constraints by their exact difference before any other step: that model is then
  right, 49 of the 26,000 that end NUMERIC are right as well, and 10 answered right end NUMERIC. With `--no-presolve`,
  two constraints that agree to 1e-22 relative are still taken for copies of each other, and the answer can be
  UNBOUNDED.
- **A linear program can be answered INFEASIBLE although it has a solution, when one constraint is almost a multiple of
  another one and a variable has a bound on one side only.** The proof of infeasibility combines the two constraints,
  and the small number left on that variable (2e-13 in one model, 5e-11 in another) is taken for rounding error. Of
  10,000 small random models with such pairs of constraints, 3 are answered so with `--no-presolve`, by every release
  tried since v0.7.1, and 2 of them at default settings too. One of them, with 5 constraints and 6 variables, has its
  optimum at -4.76e16 but also solutions of ordinary size: x = (-820453, 971659, 971659, 0, 610176, -971659) meets every
  constraint within 7.7e-10. At default settings that one is answered OPTIMAL 1303095.09, at one of those solutions
  (UNBOUNDED in v0.17.9). `MILP_FARKAS_INF_FLOOR=1` (off by default; its entry is below) stops these answers: of the 3,
  one is then answered right and two end NUMERIC, with `--no-presolve` and at default settings. `MILP_FARKAS_FREE_TOL=1`
  does not stop them.
- A coefficient that is a real but very small difference of two large ones (2^-44 to 2^-48 of them) can be lost when a
  variable is substituted: 773 of 8,480 models built for it are answered OPTIMAL with an objective worse than the
  optimum (4,325 before; the entry on `MILP_SUBST_ROUNDOFF=1`), 664 of them with `--no-presolve` too.
- Some linear programs with very large numbers were answered INFEASIBLE although they have a solution. They end NUMERIC
  now; popso still does not find their solution.
- Presolve can take the bound that a constraint implies for a variable as tighter than it is, when the constraint's
  terms are very large: -168 for the optimum -24576, and -12962 for -12991 (`MILP_IMPLIED_MARGIN=1` gives the right
  answer on both).
- An integer variable with a very large coefficient can be returned a rounding step off its value, with an objective
  better than the optimum: 8 of 2,000 random models with coefficients around 4e9 (7 in v0.17.9). popso prints a warning
  that a constraint is missed with the rounded values. `MILP_INT_SLACK=1` gives the right answer on the new one (the
  entry on variables with only tiny coefficients).
- A presolve test model with nearly parallel constraints is answered -72.99999 for -69.99999 (`MILP_ACCEPT_EXACT=1`
  gives the right answer).
- A constraint with a single variable left after presolve, with a small coefficient: 9 of 31,000 random models were
  still wrong with the seven presolve switches; seven of the 9 are right with `MILP_SINGLETON_OUT=1`, now a default as
  well.
- On models whose constraint terms reach 1e10 an integer variable off its integer within the tolerance can hide a missed
  constraint: four generated models are known. With `--no-presolve` they end NUMERIC with the wrong objective, some of
  them at default settings too (v0.17.8's entry).
- Presolve can drop as redundant a constraint that lies within 1e-9 of its side and is needed: 16 of 72,000 presolve
  test models built for it, since v0.7.1 or earlier. The solver notices that the presolved answer misses the model and
  solves again without presolve: the answer is right, at the cost of a second solve (`MILP_REDUNDANT_ABS=1` avoids it
  for a constraint of a single binary variable).
- A continuous variable with only tiny coefficients that is alone in one of its constraints: 33 of 4,000 random linear
  programs, through the library interface, are answered OPTIMAL though unbounded (the entry on such variables). The
  other variables in tiny units of v0.17.9's list are right now, quadratic models apart (above).

Gaps and bounds:
- An integer variable may come out of the search up to 1e-6 off a whole number. Where that makes the objective better by
  less than 1e-6 (relative, or absolute below 1), it is still reported so.
- With `--no-presolve` one generated model, rescaled, answers -42.9218398 for the optimum -42.9262985 (v0.17.7 too).

Kept from v0.17.7's list:
- On a constructed model with a constraint side near 2e9, presolve drops a side it should keep. The solver notices that
  the presolved answer misses the model and solves again without presolve: the answer is right, at the cost of a second
  solve (since v0.17.5; `MILP_REDUNDANT_ABS=1` avoids it).
- A single-threaded solve can still run to its limit on some models with nearly parallel constraints, through v0.17.2's
  propagation fix (`MILP_PROP_ROBUST`), as v0.17.3 said.
- An answer can miss the optimum by an amount at the tolerance's scale: one generated model answers -0.1383747 for the
  exact optimum -0.138368.
- In deterministic mode, the reported bound of one generated model is lowered below its answer (-0.1091026 for
  -0.1090008; the default mode reports -0.10902). The answer is right within the tolerance (the exact optimum is
  -0.1089957).
- v0.17.1's other known issues stay, as v0.17.5 listed them: a single-threaded solve that runs to its time limit without
  finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut tolerance's costs
  (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), NUMERIC endings, the LP's range of a variable
  bounded only by several constraints, nonconvex quadratic models without bounds, and answers that differ between
  platforms.

**Changes in this release:**

- **Fixed: a search could be answered OPTIMAL before it was finished, after a restart.** popso may stop a search and
  start it again on the smaller model it has reached by then. If the answer of the restarted, presolved model fails its
  check, that model is solved once more without presolve. This last search could ask for another restart, which nothing
  acted on, and its best solution so far was reported as OPTIMAL. It now runs to its end. No model is known on which this
  happened by itself. With the failed check forced, drayage-25-23 was answered 101344.27 on four of six seeds; it is
  101282.65 on all six now.
- **Fixed: wrong answers on models in which a variable has only tiny coefficients and a very large range** (default
  settings, every release since v0.5.0). Such a variable can be worth a lot: a coefficient of 2.8e-17 times a range of
  7.2e17 is 20. popso could take it for zero at several places, and then answer OPTIMAL with an objective that is too
  poor, INFEASIBLE for a model that has a solution, or a finite optimum for an unbounded one. Four corrections, opt-in
  in v0.17.9, are now on by default as a group. They belong together: each of the first three alone can turn a right
  answer wrong. With them v0.17.9's known issues "Integer variables with no coefficient above about 2^-36", "Cuts that
  lose a tiny term", "A cut can lose the term of a variable", "A cut built from a row of the simplex tableau" and "A
  continuous variable whose coefficients are all tiny" are fixed on every generated model they were counted on, but for
  a few that now end without a proof.
  - The linear programs also scale a variable, not only the constraints, when its coefficient is less than a millionth
    (2^-20) of the largest one in every constraint it is in (`MILP_LP_COL_SCALE`, now 2: integer variables too; 1 is
    continuous ones only). A model with 3 constraints and 4 integer variables was answered INFEASIBLE; it has the
    optimum 2 and is answered so now. A linear program without such a variable is solved exactly as before.
  - The Gomory and mixed-integer rounding cuts, and the same rounding step in conflict analysis, allow for the rounding
    error of a coefficient's fractional part, weighted with the variable's range (`MILP_CUT_FRAC_SAFE`, now 1). A model
    with 1 constraint and 4 variables was answered -35 for the optimum -35.5, because a cut lost the variable and
    removed the optimum.
  - The cuts built from the rows of the simplex tableau keep a tiny entry of a variable that has no bound on the side
    that would make up for leaving it out (`MILP_TMIR_DROPVAL`, now 2). A model with 2 constraints and 5 variables shows
    why the group is one: with `MILP_CUT_FRAC_SAFE` alone it is answered -19 for the optimum -21, with all four -21.
  - The local search heuristic measures a solution without rounding error before it hands it over (`MILP_LMIP_EXACT`,
    now 1). "Maximize y, y <= M x, y <= M (1 - x)" with an integer x ended NUMERIC in every deterministic solve with M
    from 2^35 up. Now it ends OPTIMAL at the optimum 0, within the tolerance, up to the M = 2^52 that was tried.
  - Small models generated to have such a variable, at default settings:

    | the variable | models | wrong in v0.17.9 | wrong now | no answer now |
    |---|---|---|---|---|
    | integer, without an upper bound | 1018 | 53 | 0 | 4 |
    | integer, with an upper bound | 4726 | 26 | 0 | 0 |
    | integer, and a wrong cut was found in the model (deterministic mode) | 637 | 122 | 0 | 3 |
    | continuous | 10,000 | 259 | 0 | 13 |

    "No answer" is a stop at the limit set for the test, or NUMERIC. In the third row 15 more of the models cannot be
    read, by any version. The example v0.17.9 gives for the last row, -6.25 for the optimum -10.75, ends NUMERIC at
    -6.25 with presolve, and is right without.
  - On 80,000 random models with coefficients over a wide range, compared with the same version without the four: wrong
    answers go from 21 to 16 at default settings and from 15 to 9 without presolve, NUMERIC from 4195 to 4012 and from
    4514 to 3903. No right answer became wrong. 5 right answers became NUMERIC at default settings and 7 without
    presolve. One model changes, without presolve, from NUMERIC to the optimum of the model as doubles can hold it: 12,
    where exact arithmetic has -3. Every point of doubles worth -3 misses a constraint by 2.1e-6 or more, and the
    tolerance is 1e-6. These counts are from ARM processors. On x86 wrong answers go from 20 to 16 and from 15 to 8, 5
    and 6 right answers became NUMERIC, none became wrong, and that one model stays NUMERIC.
  - **Known issue: one of 38,000 other generated models, which ended NUMERIC, now gets a wrong OPTIMAL**, -15 for the
    optimum -2. It has 3 constraints and 3 variables. An integer variable with the coefficient 4.3e9 is returned as
    0.9999999999999996; with the value 1 a constraint is missed by 1.9e-6, and popso prints a warning that says so. The
    step that accepts such a value is older than this change and answers 7 other models of that set wrongly with and
    without it. `MILP_INT_SLACK=1` gives the right answer here. By the generator's family, seed and number: intabs 1
    #1203.
  - **Known issue, as in v0.17.9: such a variable that is alone in one of its constraints is not covered.** Through the
    library interface, of 4,000 random linear programs with one (1,053 of them unbounded) 33 were answered OPTIMAL
    though unbounded, with the scaling and without it. When that constraint was added after a first solve, 68 were
    without the scaling and 32 with it; 3 of the 32 are right without it.
  - What the four cost in time was not measured for this change alone. In deterministic runs of the 240 models of the
    MIPLIB 2017 benchmark set the search changed on 84, no answer was wrong, and the work was 0.999 times what it was
    (measured before the two groups of corrections below were added).
  - The old values (`MILP_LP_COL_SCALE=0`, `MILP_CUT_FRAC_SAFE=0`, `MILP_TMIR_DROPVAL=1`, `MILP_LMIP_EXACT=0`) restore
    the old behaviour. The log has a line for each correction that acted; without those lines the search is the one
    before.

- **Fixed: linear programs with very large numbers answered INFEASIBLE although they have a solution** (v0.17.9's known
  issue; default settings). `MILP_FARKAS_FREE_TOL=1` is now the default (opt-in since v0.17.2; `0` gives the old
  behaviour). A proof of infeasibility may not leave out a variable without bounds; popso did so when the variable's
  reduced cost was below 1e-13, which it took for rounding noise even where its error bound is far smaller. Now such a
  proof is refused. Models that only this fault answered INFEASIBLE end NUMERIC: popso claims nothing, and does not find
  their answer. It is on now because `MILP_LP_COL_SCALE`, which finds the answer of many of them, is on by default too.

- **Fixed: wrong answers on linear models with continuous variables in tiny units** (known issues of v0.17.9; default
  settings, with and without presolve, every release since v0.5.0). `MILP_COL_UNIT=3` is now the default (opt-in in
  v0.17.9; `0` gives the old behaviour). A continuous variable whose coefficients are all tiny beside the others of their
  constraints, with a range so wide that its terms still count, could be treated as if it did nothing: OPTIMAL with a
  wrong objective, INFEASIBLE, or NUMERIC. Its unit is now changed by a power of two, which is exact, before presolve, and
  the solution comes back in the model's own unit and is checked there. It covers start times in tiny units in job-shop
  and indicator constraints, SOS sets, and linear models whose variables are all in tiny units. The log counts the
  variables; a model without such a variable is solved as before.

- **Fixed: a mixed-integer answer slightly better than any solution with whole integer values** (default settings; since
  v0.17.0 on the models known). `MILP_INT_SLACK_MARGIN=1` is now the default (new since v0.17.9; `0` gives the old
  behaviour). An integer variable may come out of the search up to 1e-6 off a whole number; where its objective
  coefficient turned that offset into a better objective, popso reported it: -0.4752458961 for -0.4752431813. Now the
  point with whole values is taken where the offsets are worth more than 1e-6 of the objective (relative, at least 1e-6
  absolute). A limit: a gain below that is still reported (one generated model answers 7.4e-7 too good in some runs at 4
  threads).

- **Fixed: a simplex solution off by the rounding error of its own correction** (default settings; since v0.17.2).
  `MILP_LP_REFINE_STEPS=4` is now the default (new since v0.17.9; `0` gives the old behaviour). popso corrects the
  solution of a linear program once where rounding error has moved its objective. With two constraints that are nearly
  multiples of each other one correction can be far too small. It is now repeated, up to four times more, until it no
  longer matters; if it does not settle, the linear program is solved again or the answer is NUMERIC. The model of the
  known issue, two constraints equal up to a factor and 5e-13, now returns the optimum -125786163.5 instead of
  -125784786.1; its status stays NUMERIC (the entry on optima missed by the simplex method, below).

- **Changed: presolve recognises an infeasible constraint with a very large right-hand side** (no answer changes on the
  models known). `MILP_ROW_INFEAS_ABS=1` is now the default (opt-in since v0.17.8; `0` gives the old behaviour). popso let
  a constraint pass that the variables' bounds miss by up to 1e-6 of its right-hand side: at 6.3e6, a miss of 5. The
  answer was right all the same, because the solution is checked against the original model and a failed check starts a
  second solve without presolve. Now presolve answers INFEASIBLE itself where the original model, with the tolerance of
  1e-6 allowed on every constraint and bound, proves it, and the second solve is mostly not needed.

- **Fixed: a wrong optimum where two proportional constraints are merged** (default settings with presolve; since v0.15.0;
  one model of the randomized tests known, on arm64). `MILP_PARALLEL_CARRY_OUT=1` is now the default (new since v0.17.9;
  `0` gives the old behaviour). Presolve gave the merged constraint its right-hand side with the rounding error added
  back, but rounded that sum to the nearest number, which can lie 2.4e-8 inside the exact one: 8.49e-6 for the optimum
  4.12e-6. The side is now rounded outward.

- **Fixed: a wrong optimum where a constraint with a single variable gives that variable its bound** (v0.17.9's known
  issue; default settings with presolve, every release since v0.7.1). `MILP_SINGLETON_OUT=1` (opt-in since v0.17.8) and
  `MILP_ANSWER_REPAIR=1` (new since v0.17.9) are now the defaults; `0` gives the old behaviour of each. Presolve took
  the bound as the nearest number, which lies inside the exact one half the time: `25 x <= 3599984` gave a bound 1.4e-11
  too small, and a model with 3 constraints and 3 variables answered 1 for the optimum 0. The bound is now rounded
  outward. A solution on such a bound can miss its constraint by more than 1e-6 where the numbers are very large; then
  the variable is moved to the neighbouring number that meets it, instead of answering NUMERIC. A solve in which no such
  bound was moved is the same as before; the log counts both. The price: a solution that misses a constraint by more
  than that ends NUMERIC, on about 1 in 1000 of the models built for this fault; about ten times as many that ended
  NUMERIC are now answered. Do not set `MILP_FARKAS_FREE_TOL=0` (its own entry above) beside these: one built model with
  numbers near 5e15 is then answered INFEASIBLE.

- **Fixed: an answer worse than a solution that the search had already found** (mostly with `--gap 0`; since v0.7.1 at
  least). `MILP_POLISH_POOL=1` is now the default (new since v0.17.9; `0` gives the old behaviour). A solution that was
  better only by its tiny constraint violations could replace an exact one; popso then repairs the last solution at the
  end, and the repaired one was worse than the one it had replaced: 3.930009 for the optimum 3.928861. Now the earlier
  solution is returned where it is better and as feasible. The search itself does not change.

- **Fixed: optima missed by the simplex method on models with very small costs or coefficients and very wide ranges, and
  on three ordinary-looking constraints with a factor of 16 million** (every setting; since v0.7.1 or earlier). Six
  corrections are now on by default (three of them, and the first form of a fourth, were opt-in in v0.17.9). They
  belong together: the first one alone turned two unproven answers (NUMERIC) of 60,000 small random models into wrong
  ones.
  - A variable with a very small cost and a very wide range could be left where it was. The simplex method took a reduced
    cost (what the objective gains per unit of a variable) below about 1e-13 for rounding noise, whatever the range. A
    cost of 8.5e-14 over a range of 6.4e9 is worth 5.5e-4: a model with 4 constraints and 4 variables answered -14.2476
    for the optimum -14.25. The noise is now measured from the rounding error of the linear program at hand
    (`MILP_LP_DUAL_FLOOR_REL`).
  - After such a variable was found, the step that corrects the LP could be judged over one basis only, where it is zero
    or too short, and the correction was dropped. `min -q` with `p >= 16777216 q`, `v <= p - q`, `p - v <= 1` and all
    variables >= 0 was answered 0; the optimum is -1 (`MILP_LP_RATIO_DEGEN`, now 2).
  - The same step was lost for a variable whose coefficients are all tiny (below about 1e-14)
    (`MILP_LP_STEP_FTRAN_SCALE`).
  - Where such a correction was refused, the LP still gave a bound, by an estimate, and the search closed subproblems by
    it. Such an LP now gives no bound (`MILP_LP_REFUSED_BOUND`, now 3; its own entry is below).
  - When all integer variables were fixed, the LP's value was believed even where the bound that is safe against rounding
    did not confirm it. Now such an answer is called **NUMERIC** (not proven), with the safe bound, and no longer OPTIMAL
    (`MILP_FIXED_LP_SAFE`, now 2; its own entry is below). A few right answers on models with extreme numbers are NUMERIC
    for the same reason: solution and objective are the ones from before. With `--gap 0` this can also happen where the
    safe bound is only a little below the solution (472.0047785 for 472.0047866); with the default gap such a model is
    still OPTIMAL.
  - So that fewer right answers end that way, the proof is also tried with the LP's dual values refined beyond double
    precision, and with the solution's objective added up without rounding error (`MILP_FIXED_LP_POINT`).
  - A model with two constraints that are multiples of each other up to 5e-13 was answered -125784786.1, OPTIMAL, for
    the optimum -125786163.5 (since v0.17.2). It is NUMERIC now (with the solution of the entry
    on `MILP_LP_REFINE_STEPS` above).
  - Of 100,000 small random models with a wide range of coefficients 263 were answered wrong at default settings. Now 23
    are: 145 of the 263 are right and 95 NUMERIC. 24 right answers became NUMERIC, 11 went the other way, and none became
    wrong. Without presolve wrong answers go from 678 to 30, and 43 right answers became NUMERIC.
  - On models built to have this fault, chains of products (`p = P q`, `w = P p` with a large P), the old version was
    wrong far more often. Of 25,000 of one kind 393 were answered wrong at default settings and 13,029 without presolve;
    now 0 and 11 are. Of 16,000 of a harder kind 3,243 and 9,596 were wrong; now 2,125 and 534 are.
  - **These corrections alone gave some of these built models that ended NUMERIC a wrong OPTIMAL**, a solution that is not
    the best one. `MILP_FARKAS_FREE_TOL=1`, on by default since this release too (its own entry above), stops that on
    every case listed below: they are right or NUMERIC. With `MILP_FARKAS_FREE_TOL=0` most are wrong again. The numbers
    here are without it. No model from practice, and none of the random ones above, did this. All but three of the cases
    need `--no-presolve`. In the deterministic mode they are 2 models with presolve and 9 without, of 209,000. In the
    default mode with 4 threads the answer changes from run to run, so the models whose answer the corrections change
    were run many times: at least 30 times with the old version, 300 times with the new one. The old version was wrong at
    least once on 1,101 of them with presolve and on 9,034 without, the new one on 2 and 35; when the models found wrong
    were run again, on 1,100 and 9,026 against 3 and 34. But 14 were wrong more often than before: 1 with presolve and
    13 without. On those 14 the old version gave no answer (NUMERIC) in nearly every run. In the last series of 4,200
    runs the new one was right in 2,808, wrong in 407 (300 of them one model) and NUMERIC in the rest.
    With `MILP_FARKAS_FREE_TOL=1` none of the 14 was wrong in 8,400 runs, nor in 4,200 more with the other new defaults
    of the entries above beside it (3,372 right, 828 NUMERIC).
    The cases, by the name of the generator's family, seed and number, are listed here so that they can be found again.
    Deterministic: prod 7300 #5851 and 7301 #1104 (with and without presolve); prod 7299 #2023 and #3392, 7301 #2680,
    chain 1 #4787, 3 #2662, 849 #957 and 8491 #935 (without). More often wrong in the default mode, with the wrong runs
    of 300 in four series; all without presolve but the one marked:

        prod 7299  #1295    5, 15, 18, 22     #2023  300, 300, 300, 300   #2263    4, 0, 17, 1
        prod 7300   #592   24, 9, 20, 15      #1072    4, 2, 2, 0         #1475    8, 3, 0, 0
                   #3325   20, 14, 25, 14     #3567    1, 1, 0, 0         #4360   16, 4, 13, 12
        prod 7301  #3143    1, 0, 1, 1        #3261   19, 15, 29, 19      #5397   36, 55, 4, 20
                   #5361    5, 1, 3, 2        #5361 with presolve    3, 1, 2, 1
    The old version was wrong in none of these runs but for #2263 (0, 1, 0, 0), #1072 (0, 26, 0, 0) and #3325
    (0, 5, 2, 1).
  - **Some unbounded models end NUMERIC and no longer OPTIMAL.** Where a model is unbounded only in a direction that gains
    less per unit than the solver's tolerance (1e-7), popso does not see that it is unbounded. Until now it answered
    OPTIMAL with a finite value; now it says that it has no proof. Of 104,000 random models with a wide range of
    coefficients this concerns 2,938 at default settings and 2,935 without presolve; of 4,000 with copied constraints 1
    and 1; none in the other families, and none of the 240 benchmark models. 10 and 8 of the 104,000 still end OPTIMAL.
  - **Known issue: with an integer variable in such a direction the solve may not end by itself.** The search branches
    until a limit, with the bound -inf, where it answered OPTIMAL before: `min -x + (1 - 2^-30) y` with `x <= y` and x or
    y integer. No benchmark model and none of the random ones above is known to do this.
  - The price in time is small. On the 16 models of MIPLIB 2017 where a correction acts in the default mode (12 pairs of
    runs each, four threads, 120 s) the new version takes 0.998 times as long (90% interval 0.983 to 1.012) and solves as
    many runs, 37 of 192: swath3 is lost with one seed and glass4 gained with one. 12 of the 16 reach the limit in both,
    which pulls that ratio towards 1. pk1 is slower: 1.075 times as long (1.031 to 1.122); 48 other seeds gave 1.04.
    swath1 takes 1.07 times as long, with a wide interval (0.93 to 1.26).
  - In the deterministic mode the corrections act on 13 of 240 models of MIPLIB 2017. No answer is lost there, and
    supportcase26 is solved within the work limit, which it was not before; the 13 take 0.98 times the work.
  - Each of the six variables set to `0` restores its old behaviour, for comparison only. The log has a line for each
    correction that acted. Without those lines the search is the one before.

- **Fixed: wrong answers from rounding error in presolve. Seven switches are now on by default** (`MILP_FIXED_SIDE_EXACT=2`,
  `MILP_PARALLEL_EQ=1`, `MILP_DOM_CARRY=1`, `MILP_DOM_CARRY_ROUND=1`, `MILP_FORCING_EXACT=1`, `MILP_FIXED_VALUE_ERR=1`,
  `MILP_COEF_ERR_RANGE=1`; each one `=0` gives the old behaviour). Presolve now allows for the rounding error of what it
  computes in seven more places: what fixed variables contribute to a constraint, an equation dropped beside a parallel
  constraint, a variable that another one dominates (also where variables fixed in the same constraint brought only the
  feasibility tolerance), a constraint that forces its variables to their bounds, the value at which it fixes a
  continuous variable, and a constraint's recorded rounding error after a substitution. Six of them were opt-in in
  v0.17.9; `MILP_DOM_CARRY_ROUND` is new. They are switched on together because they were measured together, and
  `MILP_FIXED_VALUE_ERR` is not to be used without `MILP_COEF_ERR_RANGE`. Where none of them changes a constraint, the
  solve is the same as before; the log counts what each one changed.
  - Fixed with them: v0.17.9's known issue of fixed variables whose terms cancel each other. In a built example 24 fixed
    integer variables contribute 1.07e-5 to a constraint, popso computed 0 and answered 0 for the optimum 1 (every
    release since v0.7.1, with and without presolve). It now answers 1.
  - Fixed with them: a false INFEASIBLE (since v0.17.1). On models with fixed variables of large terms, a cut at a node
    of the search could be built from a rounded right-hand side and cut off every solution: a built model with the
    optimum -6 was answered INFEASIBLE in 14 of 500 runs at default settings on v0.17.8, and in none of 500 now. Of
    15,000 such models, 416 were answered wrongly before and none now.
  - Fixed with them: one of the two presolve test models that v0.17.9's known issues name with the parallel constraints,
    32.75 for 28.75.
  - Measured with the first six on 185,000 random models built to be hard to round: wrong answers go from 5280 to
    2379, and the switches make no right answer wrong (four models of the table's last kind are answered wrongly in some
    runs and not in others, as often without the switches as with them). The seventh, `MILP_DOM_CARRY_ROUND`, was
    measured on top of the six on the 112,000 of them of the kinds where `MILP_DOM_CARRY` acts: the same wrong answers,
    and where it acts every answer right with and without it. v0.17.9's known issues about an equation proportional to
    another constraint, a very large right-hand side with a very small coefficient, a constraint with a single variable
    and the dominated-variable step are the first, second and fourth row.

    | models built around | number | wrong answers | right → NUMERIC |
    |---|---|---|---|
    | parallel constraints, one of them an equation | 32,000 | 2656 → 0 | 0 |
    | a constraint left with one variable, a small pivot | 31,000 | 203 → 9 | 75 |
    | sides divided by a coefficient (four kinds) | 49,000 | 40 → 0 | 0 |
    | bounds that are no doubles, carried by equations | 23,000 | 7 → 0 | 0 |
    | the ratio test of the linear programs | 20,000 | 40 → 40 | 0 |
    | the carried tolerance of cut rows | 10,000 | 6 → 6 | 4 |
    | coefficients of 2^-40 to 2^-53 of their terms (two kinds) | 20,000 | 2328 → 2324 | 0 |

  - The price: 79 models that were answered right end NUMERIC, 75 of the kind "a constraint left with one variable" and
    4 of the kind "carried tolerance of cut rows". With all seven on, other random models showed three more: two of the
    first kind among 38,000, and an infeasible model among the 1,080,000 of the presolve tests. 9 of the first kind stay
    wrong; all 9 were wrong before. Seven of them are answered right with `MILP_SINGLETON_OUT=1`, which is on by default
    now too (its own entry above) and is not part of these numbers.
  - No price in time was found: 0.998 times the time (90% interval 0.991 to 1.003) on 19 models of the MIPLIB 2017
    benchmark set, 12 runs each with four threads: the 18 whose solve the seven change in deterministic runs, and
    neos-1171448 (1.03 times; with the first six alone 1.15 times, because `MILP_DOM_CARRY` refused steps there for the
    feasibility tolerance alone, which `MILP_DOM_CARRY_ROUND` lets through again). 83 runs were solved where it was 84:
    one run of ns1830653 reached the time limit, a model whose time varies by a quarter from run to run and is the same
    on average (0.995).

- **Fixed: OPTIMAL for a solution slightly worse than the optimum, at `--gap 0` or another gap below 1e-5, on models
  whose objective is not integral** (since v0.17.1; earlier releases gave the same solution as NUMERIC). A part of the
  search was closed when its linear program proved a bound only to within 1e-6 of the objective (relative), so a better
  solution within that distance could be lost: a model with five variables and two constraints was answered
  -53.58745399 for -53.58745700 at `--gap 0`. Such a bound is now trusted only within a tenth of what the gap asked for
  allows, but never less than 1e-6 (or `--abs-gap` where that is larger; so at `--gap 0` an answer near 50 is exact to
  about 1e-6, not 5e-5), nor less than the objective's own rounding where a constant cancels most of it. An objective
  between -1 and 1 (its constant term aside) is not affected, nor is a model with quadratic terms (in the objective or
  in constraints), except that the linear subproblems a nonconvex one is solved through (spatial branch-and-bound) get
  the new rule too: on 511 small nonconvex models no answer went from right to wrong or back, 18 of 1022 solves at
  `--gap 1e-6` took a slightly different path, and nothing changed at the default gap. Five known small nonconvex
  quadratic models whose optimum lies just below 0 (to -7.5e-7) are still answered 0 at `--gap 0`, left to a fix of
  their own. On 12000 small random models built to have solutions that close together, at gap 0 and at 1e-9, 50 to 59
  wrong answers in each setting became right and no right answer was lost.
  Who is affected: solves of linear models with `--gap` below 1e-5, `--gap 1e-6` included, whose objective has
  continuous variables or costs that are not integers. The price: on those random models at gap 0 about 4% more nodes
  (10% in the default, not deterministic, mode). In work that is 1.03 times as much in the deterministic mode and 1.26
  times in the default mode; the worst group of them, without presolve, took 2.01 times as much. At `--gap 1e-6` it is
  about 1% more work on them; on random badly scaled
  models at gap 0 about 1 right answer in 10000 now ends NUMERIC or at the node limit. On the 152 models of the
  MIPLIB 2017 benchmark set whose objective is continuous, at gap 0 (deterministic, with a work limit): the same work
  in all, one model more solved, and the 50 solved either way took 1.6% more work, swath3 2.2 times as much and
  roll3000 1.3 times; at `--gap 1e-6` 0.6% less work in all and the same 53 solved. At the default gap of 1e-4
  nothing changes, except where a constant in the objective cancels most of it (on the 240 models of that set every
  solve was the same).
  `MILP_SAFE_CONTOBJ=0` restores the old behaviour; the log counts where the new rule acts.

- **Fixed: an unbounded linear program could be answered OPTIMAL when its direction of unbounded improvement runs along
  the slack of a constraint** (v0.17.9's known issue; default settings; `MILP_LP_OPEN_RAY=1` gives the old behaviour,
  `0` also turns off the check of v0.17.5). The simplex method reads the reduced cost of a constraint's slack against
  the dual tolerance at the constraint's own scale, so an improvement of 6e-7 to 5e-6 for each unit of a variable could
  stay hidden inside the tolerance, and the linear program was called optimal. Where v0.17.5 looks again at variables
  with tiny coefficients, an optimal solve now also looks at such constraints (at most 8 for each linear program),
  follows each one's direction with the current factorization, and answers UNBOUNDED only when the direction is proven,
  in exact arithmetic, to keep every constraint and bound and to improve the objective; otherwise the answer stands.
  - The four generated models of the known issue are answered UNBOUNDED, with and without presolve, in the default and
    the deterministic mode (one thread). Of the 2,924 random unbounded models named there, 6 end OPTIMAL instead of 9;
    each of the 6 improves by less than 5e-8 per unit, inside the tolerance band (README). Of the 3,076 bounded models
    made with them none is newly answered UNBOUNDED (15 are, with presolve, before and after: near copies of a
    constraint, known issue).
  - On 40,000 small random models built near unbounded ones (deterministic, one thread), unbounded models that improve
    by 1e-7 or more per unit and were answered OPTIMAL go from 44 to 8 (45 to 8 with `--no-presolve`); 9 inside the band
    and 2 that ended NUMERIC are answered UNBOUNDED too. No answer became wrong, and the randomized tests of presolve,
    the search and unbounded models give the same failures as before.
  - On the 240 models of the MIPLIB 2017 benchmark set (deterministic runs, 2 threads, a work limit) no answer changes
    and no direction is accepted. A constraint's direction is measured on 8 of them, at a cost of at most 1.1% of the
    solve's work (supportcase42) and 0.0006% or less on the other seven; the other 232 take the same path as before.
    supportcase42 is unsolved at 600 seconds in both versions (3 seeds, 4 threads).
  - Not fixed: 8 of those 40,000 models, with 3 to 6 variables and an improvement of 1e-7 to 2.3e-5 per unit, are still
    answered OPTIMAL. Below about 1e-7 per unit the tolerance band stays as the README says.

- **Changes to v0.17.9's entry "Fixed: wrong answers on models with a quadratic objective and integer variables"**
  (`MILP_MIQP_CHECK`):
  - The fault it leaves at `M` = 1e9 and more, where the outer approximation takes over from the interior-point method,
    is the first of the known issues above. `MILP_OA_PROOF=1` (off by default) cures it on every model known (T-0839).
  - The 22 models with variables without a bound that it left answered UNBOUNDED although they have an optimum: fixed by
    `MILP_QUAD_RAY=1`, three entries below (T-0857).

- **Fixed: models with a quadratic objective and large coefficients, such as constraints `x <= M z` with a large `M`,
  answered OPTIMAL with a solution that misses a constraint, or NUMERIC at the optimum** (default settings; the first
  in every release since v0.5.0, the second since v0.17.9). Presolve turned a constraint into a bound that it rounded
  as if it were noise, and dropped it: minimize a convex quadratic function with `x <= 933000000 z`, `x = 20.75` and an
  integer z; z has to be 1, and popso answered with z = 0. Two constraints that contradict each other by a little at
  large numbers (`x >= 1000000400` and `x <= 1000000000`) were answered OPTIMAL instead of INFEASIBLE, and an equation
  with a small coefficient (`0.001 z = 1.0000005`) INFEASIBLE although z = 1000 meets it within the tolerance. And the
  search held a constraint such as `x + 1e9 z <= 1e9` to a tolerance that grows with its size, up to 1e5, so that it
  could not settle the bound of the optimum and ended NUMERIC there. Linear models are not affected. Three switches that
  were opt-in in v0.17.9 are now the default: `MILP_QP_PRESOLVE_ROWS=1`, `MILP_MIQP_ROW_RULE=1` and
  `MILP_ANSWER_EXACT_QUAD=1`. They belong together and were measured together, before and after, on small random models
  with one thread and `--gap 1e-6` (1e-7 in the last row):

  | models | number | wrong answers | NUMERIC | of these, the optimum as solution |
  |---|---|---|---|---|
  | `x <= M z` or `x + M z <= M`, `M` = 1e6 | 600 | 0 → 0 | 49 → 0 | 49 → 0 |
  | the same, `M` = 1e7 | 600 | 0 → 0 | 169 → 0 | 169 → 0 |
  | the same, `M` = 1e8 | 600 | 0 → 0 | 136 → 0 | 136 → 0 |
  | the same, `M` = 1e9 | 600 | 38 → 0 | 125 → 37 | 113 → 29 |
  | the same, `M` = 1e10 | 600 | 116 → 0 | 50 → 44 | 39 → 23 |
  | such constraints shared by several variables, `M` = 1e6 to 1e9 | 4,560 | 36 → 5 | 952 → 311 | 887 → 248 |
  | `l z <= x <= M z`, `M` = 1e2 to 1e9, z binary or 0 to 3 | 4,200 | 59 → 0 | 0 → 0 | 0 → 0 |
  | constraints with coefficients up to 1e9 whose sides cross or touch | 7,200 | 546 → 91 | 67 → 143 | |

  - What is new. Presolve drops a constraint only where the bounds and fixed values that replace it keep it within its
    own tolerance, 1e-6 plus rounding; where it can neither do that nor prove the model infeasible, it leaves the
    model as it is (`MILP_QP_PRESOLVE_ROWS=1`, now the default; opt-in in v0.17.9). The search takes a constraint for
    missed when it is missed by more than 1e-7 plus rounding at the size of its largest term, and solves a node whose
    integer variables are all fixed once more before it leaves that node's bound unsettled (`MILP_MIQP_ROW_RULE=1`, now
    the default; opt-in in v0.17.9). And popso checks the solution it returns for a model with a quadratic objective or
    quadratic constraints, as it does for linear models since v0.17.8: constraints, bounds and integrality are measured
    on the model as read, without rounding error, and a second time with the integer variables rounded. A miss of more
    than 1e-6, plus rounding at the size of the constraint's largest term, makes popso solve the model once more without
    presolve, where presolve took part; without a solution that holds the status is NUMERIC, not OPTIMAL
    (`MILP_ANSWER_EXACT_QUAD=1`, now the default; opt-in in v0.17.9). SOS and indicator constraints are not checked
    there, nor whether the objective is the best possible. Where nothing is refused, the solve is the same as before;
    the log counts what each change did.
  - With `--no-presolve` the plain big-M models above were right but NUMERIC in 48, 168, 129, 162 and 171 of 600 (`M` =
    1e6 to 1e10); now in 0, 0, 0, 63 and 75. With four threads they were wrong in 38 and 116 at `M` = 1e9 and 1e10, and
    are wrong in none. In the last row the wrong answers were 379 solutions that miss a constraint (now none), 154
    INFEASIBLE although a solution holds (now 77) and 13 OPTIMAL with a worse objective than another solution that holds
    (now 14); all 91 left are wrong before as well. With `--no-presolve` it is 325 → 8.
  - v0.17.9's known issues, as they are now:
    - "A model with a quadratic objective and large coefficients can be answered OPTIMAL with a solution that misses one
      of its constraints" and "A mixed-integer model with a convex quadratic objective and constraints `x <= M z` can
      still be answered wrongly at default settings when M is large": fixed by this entry (the rows at `M` = 1e9 and
      1e10 above; T-0786).
    - The 22 models with constraints `x <= M z` that v0.17.9's entry "Fixed: wrong answers on models with a quadratic
      objective and integer variables" leaves wrong, by a separate fault in presolve: right. On that entry's 23,200
      solves (its five kinds of models, one and four threads, `--no-presolve` and `--deterministic`) the 66 wrong
      answers, all of them from these big-M models, are right, and no right answer is lost (T-0786).
    - A model with constraints `x + M z <= M` or `x <= M z`, `M` of 1e6 or more and a small bound on x, that ends
      NUMERIC although the solution returned is the optimum: none such is left up to `M` = 1e8 in the table above. What
      is left are models from `M` = 1e9 on: of 600, 37 still end NUMERIC at `M` = 1e9 and 44 at `M` = 1e10, 29 and 23 of
      them with the optimum as the solution (one thread; with `--no-presolve` 63 and 75; T-0831).
    - The 10 of 1,471 models with `M` = 1e9 that are answered wrongly where the outer approximation takes over have a
      fault of their own, which this does not fix: with `MILP_QP_PRESOLVE_ROWS=1` they were wrong as well (T-0839).
  - The price: some right answers end NUMERIC or at the time limit. Of the 4,560 models with shared constraints, 20
    (13 with `--no-presolve`), 19 of them with the optimum as the solution. Of the 7,200 in the last row, 4, and 4 with
    `--no-presolve`, two of these at the time limit (10 s): there the search solves 84084 and 30720 nodes with fixed
    integer variables again, and they end INFEASIBLE as before with a longer limit.
  - The price in time: none on 17 QPLIB models with integer variables and a quadratic objective (four threads, three
    seeds: 1.001, 90% interval 0.997 to 1.006). Of the 138 Maros-Meszaros QPs, 136 take the same time. The other two,
    BOYD1 and BOYD2, would end NUMERIC by this check alone, after twice the time: the next entry is about them.
  - Each switch set to 0 gives the old behaviour. `MILP_MIQP_ROW_RULE` was measured only with
    `MILP_QP_PRESOLVE_ROWS=1`: set the second to 0 only together with the first.

- **Fixed: quadratic models with very large right-hand sides (about 1e12) answered OPTIMAL with a solution that misses
  constraints** (every release since v0.7.1 that was tried). BOYD1 and BOYD2 of the Maros-Meszaros set, with sides up
  to 3.75e12, were answered with the right objective at solutions that miss constraints by 0.03 and by 7e-4: the
  interior-point method measures its error relative to the side. The check of the entry above refuses such a solution.
  popso now moves it onto the constraints first, by the smallest movement it finds, and takes the result if it passes
  the check and its own objective is within the requested gap of the bound (`MILP_QP_BRING_BACK=1`, a new default).
  BOYD1 ends OPTIMAL at -61735219.62 and BOYD2 at 21.25676701, with no constraint missed.
  - Both that movement and the one that corrects quadratic constraints (`MILP_QC_POINT=1`, two entries below) now
    measure a miss as the check does, with the side subtracted before anything is rounded.
  - The price: the movement takes 0.14 s on BOYD1 (of 2.8 s) and 0.06 s on BOYD2 (of 42 s). With the check alone both
    models were solved a second time, without presolve, and then ended NUMERIC, after about twice as many instructions.
  - `MILP_QP_BRING_BACK=0` gives the old behaviour: NUMERIC on these two models, after that second solve. Linear models
    are not affected.

- **Fixed: models with a convex quadratic objective or convex quadratic constraints answered UNBOUNDED although they
  have an optimum** (default settings; every release from v0.15.1 on that was tried, probably since v0.10.2). It takes
  variables without a bound, or with bounds of 1e9, and mostly coefficients of 1e3 and more. popso replaces the
  quadratic terms by linear approximations, or uses an interior-point method, and took their UNBOUNDED for the model's.
  It now answers UNBOUNDED only when it has a direction along which the model itself improves without end, or a curve
  as in: minimize x with x^2 <= y and y free. Otherwise it adds linear approximations further out and searches again.
  - Evidence: 4000 small random models that have an optimum, computed in exact arithmetic; half have a quadratic
    constraint, half have coefficients of 1e3 to 1e5. 513 were answered UNBOUNDED wrongly, now none. Of these, 329 are
    answered right, 182 end **NUMERIC** and 2 at the time limit of 10 s, where popso claims nothing. No right answer was
    lost, and of 800 models built to be unbounded, every one answered UNBOUNDED before still is.
  - The same holds for 1600 models built around such curves: 553 improve without end only along one, and all 534 of
    these that were answered UNBOUNDED still are. 10 of the other 19 are wrongly answered OPTIMAL, before and now.
  - Also fixed by this: models without integer variables that have no solution at all, answered UNBOUNDED. Of 800 models
    built to have none, 98 were; now 52 of these are answered INFEASIBLE, 44 INF_OR_UNBD and 1 NUMERIC. One still is
    UNBOUNDED: it misses having a solution by a millionth of its constraint's terms.
  - A solution found this way must satisfy every quadratic constraint within 1e-6 as it stands. Values of 1e9 have
    squares of 1e18, whose rounding error alone is more than 100, so a solution that looks right there can be far off.
    popso corrects it where it can and answers NUMERIC where it cannot.
  - No answer changes on models where no such UNBOUNDED came up, which includes all of the Maros-Meszaros set and the
    QPLIB models with integer variables that we test with. The proof solves one or two small linear programs more. The
    largest cost we saw is 5% of the time, on LISWET9.
  - `MILP_QUAD_RAY=0` gives the old behaviour.

- **Fixed: solutions that miss a quadratic constraint** (every release since v0.10.0, the first one that reads quadratic
  constraints; default settings). A model with a quadratic constraint, with ordinary numbers too, could be answered
  OPTIMAL with a solution that misses the constraint by up to 1.5e-3. The objective was close to the optimum. The
  tolerance is 1e-6. A solution that misses by more is now moved onto the constraint, with its objective computed again
  (`MILP_QC_POINT=1`, now the default; `0` gives the old behaviour), also where a model that is not convex is solved by
  spatial branch-and-bound.
  - Before and after, on small random models in ordinary units with one thread and `--gap 1e-6`. This was measured with
    the opt-in switches of the next two entries on as well:

    | models | number | solution misses a constraint | no answer (NUMERIC) |
    |---|---|---|---|
    | with a quadratic constraint | 6,183 | 217 → 0 | 0 → 4 |
    | with quadratic constraints and integer variables | 2,400 | 276 → 0 | 0 → 28 |
    | not convex | 3,030 | 3 → 0 | 0 → 1 |

    None of these models is answered with a wrong objective, before or after. The 1 in the last row comes from
    `MILP_QP_BOUND=2`, not from this change. With this change alone, measured earlier on 1,917 continuous models with a
    quadratic constraint, 56 solutions that miss it became none, 1 model ended NUMERIC and no right answer was lost.
  - The price: a model can end NUMERIC, with the solution and the bound that is proven, where the solution on the
    constraint is further from the bound than the requested gap. 25 of the 28 integer models above missed a constraint
    before. The other 3 have second-order cones; their solutions are 1.1e-6 to 3.5e-5 from the bound, and they are
    OPTIMAL at the default gap. Of 7,800 random models with exact optima, 1 ends NUMERIC at the default gap.
  - Time is unchanged, with all three switches on: a ratio of 1.000 (90% interval 0.999 to 1.001) on 21 generated
    quadratic models, 63 runs with four threads on x86-64 Linux. On the 138 Maros-Meszaros models the answers are the
    same.

- **New opt-in switch, off by default: with `MILP_QP_BOUND=2` a continuous quadratic model is called OPTIMAL only where
  a bound proves it.**
  - Without it, as in v0.17.9, such a model is answered OPTIMAL when the method that solves it stops. With linear
    constraints the bound printed is the objective again. Where Q is convex only up to rounding, it can lie above a
    feasible solution: on 138 of 1,283 small models of that kind.
  - With it popso computes a bound from the solution and its dual values. The status is OPTIMAL where that bound proves
    the solution to within the requested gap, or to within 1e-6 where less is asked. Otherwise it is NUMERIC, and the log
    line `QP: the bound ... proves the point ... to a gap of ...` gives the distance. Where the interior-point method
    stops short of its accuracy on a model with quadratic constraints, its solution counts only if its dual values over
    each constraint's tangent prove it; otherwise the linear approximations go on from that solution. A Q that is convex
    only up to rounding gets the least increase of its diagonal that makes it convex, in steps from 1e-10 to 1e-6, not
    1e-6 at once. Where a variable concerned has no limits, the bound is that of the objective with twice that increase
    (up to 2e-6), and a WARNING line says so.
  - Why it is not the default: five convex QPLIB models with quadratic constraints, QPLIB_2468, QPLIB_2784, QPLIB_2862,
    QPLIB_3185 and QPLIB_3312, are answered OPTIMAL in 0.1 to 6 s without it. With it they run to the time limit (300 s
    tried) with the same solution and no bound: the interior-point method stops just short of its accuracy, its dual
    values prove nothing by this rule, and the linear approximations do not find a bound of their own.
  - What it cures: of 5,525 small models built around a known optimum, with curvature from 1e-9, 65 were answered wrongly
    and 98 not at all; with it, `MILP_QC_POINT=1` and `MILP_COL_UNIT_QUAD=1` (the next entry) none is wrong and 9 are not
    answered. The bound reported lay above the optimum in 90 of them, and does in none.
  - What else it costs: 8 right answers of those 5,525 end NUMERIC, where the curvature of 1e-9 to 1e-6 leaves the bound
    unproven; so do one nonconvex model of 3,030, 2 of 7,800 random models with exact optima at the default gap, and of
    400 models with a Q of low rank written with 7 to 9 digits 1 at the default gap and 11 at `--gap 1e-6`.
  - It costs most where the variables are bounded, mostly 100 and more apart, and Q has a negative eigenvalue under 1e-6
    relative, which popso reads as convex. Of 1,283 such models 43 right answers end NUMERIC at the default gap and 93 at
    `--gap 1e-6`, with the proven gap in the log. 26 others (42 at `--gap 1e-6`) are answered wrongly without it and
    NUMERIC with it.
  - Of 1,300 models built to be unbounded the 857 answered UNBOUNDED still are. Of the 22 answered OPTIMAL (a known issue
    of v0.17.9) 8 end NUMERIC with it. A model that is unbounded and whose Q is convex only up to rounding is answered
    OPTIMAL without it, as in v0.17.9 (the increase of the diagonal gives it an optimum), and UNBOUNDED with it.

- **Quadratic models with variables in small units: `MILP_COL_UNIT_QUAD=1`, opt-in since v0.17.9, stays off by
  default,** so the known issue of v0.17.9 with such variables is still there. A continuous variable measured in a small
  unit has tiny coefficients. In a model with a quadratic objective or quadratic constraints popso can leave such a
  variable far from its place and answer OPTIMAL with a wrong objective, or INFEASIBLE or UNBOUNDED. It starts at units
  of about 2^-15 (3e-5 of the ordinary one). Two least-squares models with variables in units of 2^-30 are answered 48.31
  for the optimum 27.32 and 328.8 for 20.61.
  - With the switch a variable whose coefficients are all below 2^-12 (about 1/4000) of the largest ones in its
    constraints is brought to an ordinary unit for the solve. The solution is returned and checked in the model's own
    unit, and the model solved again without the change where it does not hold there. If your model has such variables,
    set the switch, or choose their unit so that their coefficients are not far below the others.
  - Why it is not the default: QPLIB_8515, a convex QPLIB model, is answered OPTIMAL in 0.05 s without it. With it popso
    has no solution at the time limit.
  - Without and with it, on small random models with variables in small units (one thread, `--gap 1e-6`). This was
    measured with `MILP_QC_POINT=1` and `MILP_QP_BOUND=2` going on together with it:

    | models in small units | number | wrong answers | solution misses a constraint | no answer (NUMERIC, time limit, refused) |
    |---|---|---|---|---|
    | quadratic objective, continuous variables | 17,194 | 1238 → 0 | 5 → 0 | 2920 → 0 |
    | quadratic objective, with integer variables | 7,059 | 375 → 0 | 0 → 0 | 1460 → 7 |
    | quadratic objective, with SOS, indicators or the like | 2,845 | 146 → 0 | 0 → 0 | 1761 → 2 |
    | with a quadratic constraint | 6,183 | 760 → 0 | 441 → 0 | 318 → 4 |
    | not convex | 3,030 | 85 → 4 | 6 → 0 | 413 → 2 |

    The same models in ordinary units are answered with the right objective without it.
  - What else it costs: at `--gap 1e-6` a right answer ends NUMERIC on 4 of the 7,059 integer models and 1 of the 2,845
    with SOS (the search in the ordinary unit does not settle its bound), and on 1 of the 3,030 nonconvex ones.
  - On models that are not convex it changes the path of spatial branch-and-bound. That mattered while this route could
    answer OPTIMAL with its gap open: on 511 small nonconvex models with bounded variables 3 right answers turned wrong
    (4 at `--gap 1e-6`) and 1 wrong one right. With the next entry's change none of the 511 is answered wrongly. The 4
    nonconvex models in the table that stay wrong (units of 2^-19 to 2^-23) are wrong without the switch too, two of them
    INFEASIBLE.
  - `MILP_CONIC_COL_SIZE=1` (the interior-point method judges the size of a variable by its constraints and quadratic
    terms) is off as well: it turned three right answers wrong.

- **Fixed: a nonconvex quadratic model answered OPTIMAL although the gap was still open, at times with a solution worse
  than the optimum by more than the gap asked for** (default settings; the known issue of v0.17.9 with the 511 random
  nonconvex models). popso solves such a model by spatial branch-and-bound. It now answers OPTIMAL there only where the
  gap proven for the solution returned is within the requested one: at most the larger of `--gap` and 1e-6, relative to
  max(1, |objective|), or at most `--abs-gap` (`MILP_SPATIAL_GAP=1`, now the default; `0` gives the old behaviour).
  - The search measures its solutions with the products of variables as its relaxation holds them, each within 1e-6 of
    the true product, and computed the true objective only at the end. Where large terms of the objective cancel each
    other these errors add up, and popso answered OPTIMAL with `WARNING: the gap reached is ...`. Now, where the gap is
    still open at that point, popso searches again from that solution with every product computed exactly, for at most
    100000 nodes and within the limits given. It answers OPTIMAL where that closes the gap. Otherwise the status is
    TIME_LIMIT or NODE_LIMIT where the time limit or your own node limit stopped it, and NUMERIC in every other case, a
    memory limit reached in this second search among them. The log prints the gap proven. In a model with several
    objectives each stage follows this rule.
  - Before and after, on small random nonconvex models (2 to 7 variables bounded by 1 to 1000; one thread, 80 s),
    against optima computed separately:

    | models | `--gap` | wrong answers | OPTIMAL with the warning | right answers lost: NUMERIC | time limit |
    |---|---|---|---|---|---|
    | the 511 of the known issue | 1e-4 (default) | 24 → 0 | 117 → 0 | 5 | 0 |
    | the same | 1e-6 | 39 → 0 | 239 → 0 | 15 | 6 |
    | 547 others | 1e-4 (default) | 29 → 0 | 127 → 0 | 6 | 0 |
    | the same | 1e-6 | 45 → 0 | 262 → 0 | 17 | 8 |
    | 159 more | 1e-4 (default) | 7 → 0 | 44 → 0 | 3 | 0 |
    | the same | 1e-6 | 13 → 0 | 75 → 0 | 9 | 4 |

    The wrong answers were off by up to 6.6% (of the objective, or of 1 where that is larger). Of these 157 answers 70
    are right now, 85 end NUMERIC and 2 at the time limit. No right answer became wrong. The counts of this entry, before
    and after, were taken with `MILP_COL_UNIT_QUAD=1` and `MILP_QP_BOUND=2` on, which are off by default (the two entries
    above). That OPTIMAL needs a proven gap on this route does not depend on them.
  - The price: the right answers lost, 14 at the default gap and 59 at `--gap 1e-6`. They are on models whose objective
    is almost convex: the matrix has a negative eigenvalue, but a tiny one, at most 1.4e-6 of its largest (1.5e-5 on one
    model). popso bounds each product by itself, and that cannot prove so small a gap there. The solution and the gap
    proven are still reported.
  - On 6,060 models of other random nonconvex families, with quadratic constraints and integer variables, half of them
    in very small units, at `--gap 1e-6`: 28 were OPTIMAL with the warning, now none, and no right answer is lost.
  - Time: a solve whose gap holds is the same as before. Where popso searches again it takes on average about twice the
    instructions if that closes the gap, and 5 to 11 times if it ends NUMERIC. Single small models take far longer: 12
    of 443 such solves took more than 100 times the instructions. The worst that finished took 773 times (from 0.1 s to
    74 s); another went from 0.06 s to the time limit of 80 s. None of the 223 nonconvex QPLIB models that go to spatial
    branch-and-bound was searched again in 60 s. Linear models and convex quadratic ones do not get there.

- **Four rare kinds of model are now recognised and solved by a method of their own** (new defaults). popso looks at the
  model as it is read. For any other model the search is unchanged, and the look costs at most 0.19% of the work (on one
  model; under 0.003% on the others). Of the 240 models of the MIPLIB 2017 benchmark set each kind has one; the other 236
  have the same status, objective, bound, nodes and simplex iterations as before (one thread, deterministic, the same
  work limit). No answer is wrong: on the random models of popso's search and presolve tests (three seeds) the four
  methods change no result, and small random models of each kind with a known exact optimum are all answered right (3,000
  set partitions, 3,000 assignments, 36,000 packings, 4,500 sums of penalties).

  | model (4 threads, 120 s, gap 1e-6, 12 seeds) | solved | time, new / old (90% interval) | to switch it off |
  |---|---|---|---|
  | eil33-2 | 12 → 12 | 0.035 (0.032 to 0.039) | `MILP_EXACT_COVER=0` |
  | supportcase18 | 1 → 12 | 0.013 (0.011 to 0.017) | `MILP_PACK_REPAIR=0` |
  | qap10 | 12 → 12 | 0.026 (0.025 to 0.027) | `MILP_ASSIGN_ENUM=0` |
  | neos-911970 | 6 → 12 | 0.19 (0.09 to 0.41) | `MILP_SOFT_GRID=0` |

  An unsolved run counts as 120 s, so the ratios of models that the old version does not solve are too close to 1. The
  ratio is taken after adding 1 s to each time. On the first three models the new run is faster in all 36 pairs, on
  neos-911970 in 7 of 12.

  - **Small dense set partitions** (choose columns so that each row is covered exactly once, at least cost, with up to 63
    rows and 6,400 columns, most of them in three rows or more) are solved by going through the covers, with exact integer
    costs. There is a limit on this work; past it the ordinary search goes on. On four larger test models that reach the
    limit this costs 0.6 to 2.3 s (x86-64 server).
  - **Bin packing with equal bins** (pack items into as few bins as possible, where an item may be allowed in some bins
    only): popso packs the items itself, tries to empty one more bin, and gives the result to the search as a first
    solution. It does so only where no starting solution is given.
  - **Small quadratic assignments** (3 to 10 objects to as many places, with a variable for every product and integer costs
    that are not negative) are solved by going through the permutations.
  - **Independent penalties on binary decisions**: the model minimizes the sum of 1 to 64 continuous penalties of cost 1,
    each the amount by which one constraint on binary variables is exceeded, and its numbers are multiples of 1/100 or
    very close to them. Then the optimum is close to a multiple of 1/100 too, and a lower bound that has passed one
    multiple can be raised to the next. The raised bound is used only where it ends the search; the solution is checked
    against the original model once more, and the log says that the answer rests on it.
    - neos-911970 in the table: on 5 of the 12 seeds the new run was the slower one, by 0.2 to 1.5 s (1.05 to 1.68 times,
      by the table's measure); both versions end within 3 s there. The gain is on the other seven, six of which the old
      version does not solve in 120 s.
    - neos-911970 on 48 other seeds: 48 solved instead of 33, in 0.31 of the time (90% interval 0.21 to 0.45). On 16 of the
      48 the new run was the slower one: with four threads the time of one seed changes from run to run.
    - In deterministic runs (4 threads, 600 s, 60 seeds) 60 are solved instead of 49, and on the 49 that both solve the
      number of nodes falls to 0.54 of what it was. 39 answers rest on the raised bound; the other 21 searches are unchanged.
    - It matters at a small gap tolerance. At the default, 1e-4, both versions solve all 12 seeds tried (deterministic);
      the nodes fall to 0.90 and the work to 0.95, and 6 of the 12 searches are unchanged.
  - The log names a method only where it knew the model, or where its switch is set; `--verbosity 2` shows all four looks.

- **New default: after a refused direction popso looks for the true one** (`MILP_LP_RAY_CONE=1`; `0` gives the old
  behaviour). The check of v0.17.9 (`MILP_LP_RAY_VERIFY=1`) judges the one direction that the linear program names.
  Where that one breaks a constraint by a hair although the model is unbounded along a direction close by, the solve
  ended NUMERIC or ran to its limit. Now a second, small linear program looks for a direction of unbounded improvement
  itself, in which coefficients of any size count.
  - What it finds goes through the same check on the model's own numbers. Only a direction that passes, together with a
    feasible point, gives UNBOUNDED. Where it finds none, nothing is claimed and the solve goes on as before.
  - Of 1010 random unbounded models made for this, 1007 are answered UNBOUNDED. Before, it was 877 with presolve and 832
    without. None of the 990 bounded models made with them is answered UNBOUNDED.
  - It runs at most once for the root of the search, and once more when the model is solved again without presolve. On
    none of the 240 models of the MIPLIB 2017 benchmark set does it run. Models with quadratic or other nonlinear parts
    and models with indicator constraints do not get it yet. The log counts these linear programs.
- **Fixed: a bounded linear or mixed-integer model answered UNBOUNDED after presolve, when one constraint is almost a
  multiple of another one or when presolve's rounding gives the model a direction of unbounded improvement** (default
  settings; the first in every release tried since v0.7.1, the second since v0.17.9). If nothing but the difference
  between two such constraints, about 1e-11 relative or less, bounds the model, presolve drops one of the two or rounds
  their difference away, and what is left is unbounded; and a substitution rounded by one unit in the last place can turn
  a direction along which the objective does not change into one along which it improves. The answer was judged on the
  model after presolve. popso now looks for the direction of unbounded improvement in the model as it was given, in exact
  arithmetic where the model is small (`MILP_UNBD_ORIG=1`, now the default; `0` gives the old behaviour). If there is
  none, the model is solved again without presolve.
  - A model of the first kind is usually still not solved: you see NUMERIC, or a limit, where UNBOUNDED was wrong
    (known issues above). Measured on 6,000 generated models of this kind, with one and with four threads: wrong
    answers UNBOUNDED 54 → 0, no right answer changed; 21 such models found earlier now end NUMERIC (15) or at a limit
    (6). One more such model, the one with its optimum at -4.76e16 in the known issues above ("A linear program can be
    answered INFEASIBLE although it has a solution"), is now answered OPTIMAL 1303095.09 at one of its solutions of
    ordinary size, where it was answered UNBOUNDED: solved again without presolve, its linear program is taken for
    infeasible there, and the solution found with presolve is kept as the answer. With `MILP_FARKAS_INF_FLOOR=1` it
    ends NUMERIC. A model of the second kind is solved: of 11,568 random models built near unbounded ones, the one
    that v0.17.9 answers UNBOUNDED (OPTIMAL in v0.17.1 to v0.17.8, and with `--no-presolve`) is answered OPTIMAL at its
    optimum, -13194139533312, and of 36,000 more such models the one answered UNBOUNDED before this change is answered
    OPTIMAL at its optimum, -2267742732288; the 18,053 of them that are unbounded are answered UNBOUNDED, as before.
  - Models that are unbounded are answered UNBOUNDED as before: of 6,000 models built to be unbounded or nearly so, every
    one answered UNBOUNDED before still is (2,864).
  - Only an answer UNBOUNDED after presolve is checked, so other solves do not change; on none of the 240 models of the
    MIPLIB 2017 benchmark set does the check run. It takes under a second on a small model, and on a larger one the time
    of a linear program of the model's size, plus the second solve if the answer does not hold.
  - v0.17.9's known issues "A bounded model can be answered UNBOUNDED after presolve when two of its constraints are near
    copies of each other" (39 of 4,000 random models: none now) and "A bounded model can be answered UNBOUNDED when
    presolve's rounding gives it a direction of unbounded improvement": fixed by this entry. The one model of the first
    issue answered OPTIMAL -125784786.1 for -125786163.52 ends NUMERIC now, with the optimum as its solution
    (`MILP_LP_REFINE_STEPS=4`, above).
- **Fixed: a bounded model answered OPTIMAL with a far worse objective after presolve had substituted a variable out of
  two equations in turn** (default settings since v0.16.0; earlier releases answered UNBOUNDED). Each substitution
  rounds the coefficients it computes. Where a second one cancels a coefficient, what is left can be nothing but the
  rounding of the first, magnified by the cancellation. In a generated model of five constraints and four variables, a
  constraint kept 1.1e-13 times a variable, all that was left of 29.5 - 29.5, took it for a real coefficient, and popso
  answered OPTIMAL 0 for the optimum -2^46 (-7.0e13). Presolve now keeps, for each coefficient, the digits that the
  substitutions have rounded away. Where a cancelled coefficient would have stayed, its exact value decides: it goes
  where that is 0 or too small to matter, and stays, stored at its exact value, where it is a real difference. A
  constraint left with nothing but such coefficients, a near copy of the equation substituted, has its side stored at
  its exact value as well, moved outward by the most that the terms that went can add up to over their variables'
  ranges; a term that would go as rounding stays there if its variable has no bound. Where the solution computed back
  from the presolved model misses a constraint by more than 1e-6, the substituted variables are computed again from the
  exact coefficients. `MILP_SUBST_ROUNDOFF=0` gives the old behaviour.
  - Evidence, on models built for this and judged in exact arithmetic, with today's defaults except where noted. Of
    3,392 solves of models whose third constraint keeps only such rounding, 680 were answered OPTIMAL with a wrong
    objective, now none, and 219 that ended NUMERIC are now answered right. In 12,720 more models what is left is a real
    difference of 2^-44 to 2^-48 times a variable with a range up to 2^36. In 8,480 of them the optimum is larger than
    2e-6, the tolerance the objective is judged with. There all 232 answered right still are. Of 4,325 answered OPTIMAL
    with an objective worse than the optimum, 3,041 are now right and 511 end NUMERIC. The other 773 stay worse; with
    `--no-presolve` 664 of them are worse too and 109 end NUMERIC. Of 3,499 that ended NUMERIC, 828 are now right. The
    other 4,240 say little, as the answer 0 counts as right there; none answered right is lost. On 11,432 such models
    with wide ranges, 2 of 7,126 answered right (within the tolerance) now end NUMERIC; both end NUMERIC with
    `--no-presolve`.
  - Of 2,000 random models with a variable substituted twice (`tools/adversary.sh subst2`), 167 were answered OPTIMAL
    with an objective worse than the optimum, now 7; all 7 are worse with `--no-presolve` too. 376 that were lost or
    NUMERIC are now right, and 6 answered right now end NUMERIC, 4 of them NUMERIC with `--no-presolve` as well. Of
    4,000 more on two new seeds, 295 were lost, now 28, all of them lost with `--no-presolve` too; one of the 28 ended
    NUMERIC before (6e-5 worse than its optimum). 5 answered right there now end NUMERIC, and none became wrong. Of
    2,000 random models with two nearly parallel equations (`tools/adversary.sh copy`), 3 answered OPTIMAL with an
    objective worse than the optimum are now right (2) or NUMERIC (1), an unbounded one answered OPTIMAL is now answered
    UNBOUNDED, 2 that ended NUMERIC are right, and no other verdict changed. Of 50,000 random models with near copies
    whose sides are not 0 (`tools/adversary.sh copyb`; in half of them with more finite ranges), 48 wrong answers are
    now right (46) or NUMERIC (2) and 22 that ended NUMERIC are right. No right answer became wrong, 6 now end NUMERIC,
    and one model that ended NUMERIC is answered OPTIMAL 0.05% worse than its optimum. These 50,000 were run before
    `MILP_ANSWER_REPAIR=1` and the eight switches that became defaults with it (above). 10,000 of them, run again with
    today's defaults: 15 wrong answers are now right (13) or NUMERIC (2), 3 that ended NUMERIC are right, no right one
    changed, and that one model is answered as before. One generated model (`tools/adversary.sh prod`, seed 1, model
    316) that ended NUMERIC was answered OPTIMAL -34 for the optimum -39 by the solve without presolve; with the simplex
    switches above it ends NUMERIC again.
  - `MILP_ANSWER_REPAIR=1` (above) now also acts in a solve where this correction changed something. Without that, 11
    more of the first 2,000 `subst2` models answered right with `MILP_SUBST_ROUNDOFF=0` ended NUMERIC.
  - On random models planted with an optimum next to a ray (186,573 solves over 13 seeds and 3 more of models unbounded
    at the root, presolve on and off, one and four threads; run before the simplex switches and the seven presolve
    switches above became defaults), the one wrong answer, the first model above, is now right, and no answer became
    wrong. 6 answered right ended NUMERIC in that run, all solved in the mode that is not deterministic, and 33 the
    other way. Run again three times at each setting, none of the 6 is right at the old setting and NUMERIC at the new
    one: five give the same answer at both, and one ends NUMERIC at the old setting and on two of three runs at the new.
  - The counts above are from Apple silicon, where a multiply and the add after it are rounded once. On x86-64 (gcc,
    default target) they are rounded apart, so the same generated models round differently in presolve (measured with a
    build that rounds as x86-64 does). The model above is still answered OPTIMAL 0 with `MILP_SUBST_ROUNDOFF=0` and
    right without it. There, with today's defaults, all 1,446 answered right among the 8,480 models still are (so are
    the 1,104 that v0.17.9 answers right), and 1,688 answered OPTIMAL with a worse objective, 1 answered wrongly and 172
    that ended NUMERIC are now right. Among the other 4,240, whose optimum is at most 2e-6, 45 of the 3,194 answered
    right end NUMERIC; v0.17.9 answers all 45 OPTIMAL. All give an objective below 1e-7 in size: presolve's solution
    misses a constraint, and the second solve, without presolve, is not proven (`MILP_FIXED_LP_SAFE`, above). 21 more
    are better than the optimum by over 2e-6, within the constraints' tolerance, and right with `--no-presolve`. Of the
    3,392 solves, 67 wrong answers are now right, and no right one changed. Of the 11,432 with wide ranges, no right one
    changed. Of the first 2,000 `subst2` models, 51 were lost, now 10, all lost with `--no-presolve` too. 221 that were
    lost or NUMERIC are now right, and one answered right now ends NUMERIC, as it does with `--no-presolve`. Of the
    2,000 `copy` models, 2 lost ones and 9 that ended NUMERIC are now right, and an unbounded one answered OPTIMAL is
    now answered UNBOUNDED. Of 30,000 `copyb` models (run before the nine switches, as above), 28 wrong answers and 17
    NUMERIC are now right, 4 right ones end NUMERIC and none of the right ones became wrong. On the near-ray models, run
    on x86-64, no answer is wrong at either setting. 2 answered right end NUMERIC, both solved with four threads and
    without presolve, where the setting does not act, and 11 went the other way.
  - On 240 benchmark models presolve does the same as before: the presolved models are the same, and the new path is
    taken in none. Two further checks were made before the switch treated a near copy's side and unbounded variables as
    it does now. Solved in full, the presolves of the searches below the root included, the 240 took the new path in
    none either, and three models solved at either setting took the same search. The presolve fuzz, 12,000 random models
    for each of its tests on three new seeds, gave the same verdict for every model at either setting.
- Opt-in switch, off by default: `MILP_ANSWER_RETRY=1` goes on where the final check of the answer (v0.17.8) would end
  the solve NUMERIC. popso looks for a solution near the refused one that holds every constraint to 1e-6 without
  rounding error, and then solves the model once more without presolve, starting from it and accepting only such
  solutions. If that proves an optimum, it is the answer; if not, the answer stays NUMERIC, as without the switch. It
  also stays NUMERIC where the second optimum is worse than what the integer values of the refused solution may still
  allow, by a bound of their own: the second solve can make the same rounding error as the first. Where no solution has
  those integer values there is no such bound, and the model is solved again only if each constraint's terms, without
  those of fixed variables, add up to less than 2^34. The second solve is limited to twice the effort of the first, at
  least about a second, and to the limits given. A solve that stopped at a limit is not repeated: its solution is
  replaced by the nearby one, if there is one. The log says what was done. On 2651 tiny generated models that ended
  NUMERIC, nearly all by a constraint with terms of 1e10 and more, 1948 end OPTIMAL with the switch (about 10 without
  it), all with the right objective. For 582 of the other 703 no solution in double precision was found that reaches the
  optimum. Solves whose answer passes the check are unchanged.
- Fixed, with `MILP_LP_COL_SCALE=1` or `=2` only: when a linear program's "unbounded" was not confirmed, it was solved
  once more without any internal scaling, and the scaling of such variables then stayed off for every later solve of that
  linear program. The variable was lost again, and an unbounded linear program could be answered with a finite optimum.
  The scaling now comes back at the next solve. The log says how often it was taken off and put back.
- Fixed, with `MILP_LP_COL_SCALE=1` or `=2` only: a variable whose coefficients became tiny in all its constraints only
  after the linear program had been set up (its first constraint was added later, or its only constraint with an
  ordinary coefficient was removed) was not scaled, and was lost as without the switch. Such variables are now looked
  for again when constraints are added or removed. The log says in how many solves that was done, and in how many it
  changed the scaling.
- New switch, on by default with the value 3 (the entry on optima missed by the simplex method):
  `MILP_LP_REFUSED_BOUND=2` takes no bound from a linear program in which a variable could still improve the objective
  and no measured step says by how much, or in which the repair of such a variable was refused; the search then
  branches, or ends NUMERIC. Until now it closed such a node by an estimate. `min -q; p = 2^40 q; v = p - q; p - v <= 3`
  with q integer was answered 0, OPTIMAL, for -3 without presolve. Together with `MILP_LP_RATIO_DEGEN=2`,
  `MILP_LP_DUAL_FLOOR_REL=1` and `MILP_FIXED_LP_SAFE=1` (all on by default now, the last with 2) none of 450 such chains
  from 2^12 to 2^56 is answered wrong, with or without presolve; from 2^48 to 2^53 some end at the time limit. Use it
  only together with them: alone it cures few such models, and one small model without presolve went from NUMERIC to a
  wrong OPTIMAL (-41.0045 for -53). `=1` needs both, a refused repair and a step that was not measured, and leaves some
  chains wrong. Not cured by 1 and 2 is a small model in which one unit of the variable improves the objective by less
  than about 3e-14: the solver can lose that number, and takes the variable for one that gains nothing.
  `MILP_LP_REFUSED_BOUND=3` is 2 and also finds these variables, by computing the dual values once more to a higher
  accuracy. Three small models without presolve that were answered wrong with 2 (-45.0077 for -64, -22.0089 for -27.5,
  -37 for -45; the first also with presolve) end NUMERIC with 3. It too needs the switches above. The log counts these
  linear programs.
- New value, now the default (the entry on optima missed by the simplex method): `MILP_FIXED_LP_SAFE=2` does what `=1`
  does (v0.17.8: a subproblem in which every integer variable is fixed is closed only on a proven bound) and asks for
  that proof in one more place. Where the solution of such a subproblem misses a constraint by a rounding step, a second
  linear program corrects it; its result was taken for the best one there even if nothing proved it. On a small model
  with two variables near 1e13, run with `--no-presolve`, `MILP_LP_REFUSED_BOUND=2`, `MILP_LP_RATIO_DEGEN=2`,
  `MILP_LP_DUAL_FLOOR_REL=1` and `MILP_LP_STEP_FTRAN_SCALE=1`, the wrong answers go from 86 to 0 in 1000 runs with 4
  threads, and from 79 to 0 with 8, against `=1`. A right answer can become NUMERIC where the second program is right
  but not proven: 24 of 7200 small random models without presolve, none with it. Wrong answers with another cause
  remain. The log counts these solutions.
- Opt-in switch, off by default: `MILP_SCHED_PRED=1|2` adds constraints to scheduling models before presolve. Where a
  model says for every two jobs of a set, through an integer start time each and a binary variable per order, that one
  must end before the other starts, a job cannot start before the jobs placed ahead of it are done; their durations
  then add up, which the pairwise constraints do not say to the linear program. The value 1 adds one constraint per job,
  counted from the earliest start of the set; 2 adds one per job and earliest start up to its own. Only complete sets of
  3 to 32 jobs written in exact integers are taken. On neos-3046615-murg (one thread, deterministic) popso proves the
  optimum 1600 with the value 2 on each of 40 seeds, in 5557 to 86147 nodes (median 9072; the long runs are those that
  find the optimum late), and without the switch it stops at 100000 nodes with a bound near 500 (three seeds). It is the
  only model of popso's 240 benchmark models on which the switch does anything. The model that `MILP_PRESOLVE_DUMP`
  writes has the added constraints.
- Opt-in switch, off by default: `MILP_FARKAS_INF_FLOOR=1` stops a linear program's proof of infeasibility from taking a
  small number as rounding error when it is larger than the rounding error that number can have. The proof weighs the
  constraints so that, for each variable bounded on one side only, the weighted coefficients must not point toward the
  open side. A sum smaller than 1e-13 times the size of its terms was taken for zero there, even where its own rounding
  error is far smaller, so the proof could be accepted although the model has a solution (known issues above). With the
  switch such a proof is refused, and the linear program is solved on, or the search branches without it. On 69,000
  small random models built to break the solver (138,000 solves, with and without presolve, one thread,
  `--deterministic`) 10 wrong answers on 6 models change: 2 are right and 8 end NUMERIC. No right answer becomes wrong.
  6 right answers on 5 models end NUMERIC, 3 of them on models that have no solution (of 30,437 such right answers).
  Without the switch such a proof can hold only within the tolerance; the model is then solved again with the tolerance
  widened, and that solve can reopen the linear program. With the switch the proof is refused before that solve, and one
  model that was answered OPTIMAL ends NUMERIC. The log counts the numbers taken as certain.
- Tests: `ctest` passes in the public source tree: two CLI regression tests that need a development tool left out of
  the published source now skip there (`test_detector_line_of_pack_repair`, `test_peak_load_generated`).

- Still open from v0.17.9, its known issue "A model that is unbounded only up to the rounding of its data can now end
  NUMERIC, or run to its limit, where popso answered UNBOUNDED": of its 36 random models, the 3 that are unbounded along
  another direction than the one the linear program named are answered UNBOUNDED again, by `MILP_LP_RAY_CONE=1`, the new
  default above. The other 33 are bounded or infeasible on their stored numbers.
- **Documentation: the README has a section "Numerical limits"** under "Current limitations": what popso
  checks before it answers OPTIMAL and when it only warns, the kinds of models on which it can still answer wrongly
  (numbers beyond about 1e6, constraints that are near copies of each other, costs that cancel up to a tiny remainder,
  integer variables with coefficients of about 1e9 and more, continuous convex QPs with constraint sides of about
  1e12, nearly unbounded linear programs), and what to do about each.

## v0.17.9 — 2026-12-20

Five changed defaults and one fix. On models with a quadratic objective and integer variables popso now checks its own
steps (`MILP_MIQP_CHECK=1`) and sums the quadratic objective of its outer approximation without rounding error
(`MILP_OA_EXACT=1`). A linear program's "unbounded" is judged on the model's own numbers before it is believed
(`MILP_LP_RAY_VERIFY=1`), and where that leaves the root of a presolved model without an answer the model is solved again
without presolve (`MILP_NUMERIC_RESOLVE=2`). Strong branching passes on its bounds as computed (`MILP_SB_ABS_BOUND=1`).
The fix: a crash on models with a million or more nonzeros. **Upgrading is recommended for two things:**
- Models with a quadratic objective and integer variables. Every release since v0.7.1 could answer them wrongly at
  default settings, small ones with ordinary numbers among them: OPTIMAL with a solution that is not the best one, or
  INFEASIBLE although they have a solution (the entry "Fixed: wrong answers on models with a quadratic objective and
  integer variables" below). On 600 random models with constraints `x <= M z` for each M, with one thread, v0.17.8
  answers 75, 115, 149, 135 and 183 wrongly at M = 1e6, 1e7, 1e8, 1e9 and 1e10; this release 0, 0, 0, 31 and 113. All
  but one of the wrong answers left come from presolve (known issues below).
- The linear programs whose answers the entries of the three new linear defaults name: a bounded model answered
  UNBOUNDED where a tiny coefficient beside a very large one bounds it, and a wrong OPTIMAL where the objective of the
  root's linear program is so large that its rounding hides the optimum.

This release cures none of the wrong answers listed under the known issues.

**The price of the checks.** NUMERIC (`NUMERICAL_ERROR` in the C and Python interfaces) means: the solution and its
objective are returned, but popso does not claim that they are optimal. Some right answers now end this way:
- Models with a quadratic objective, integer variables and constraints `x <= M z` with a large M, on one thread: of
  v0.17.8's right answers on the 600 random models above, 29 of 525 end NUMERIC at M = 1e6, 110 of 485 at 1e7, 106 of
  451 at 1e8, 73 of 440 at 1e9 and 25 of 402 at 1e10. In all of them but one the solution returned is the optimum. With
  the two opt-in switches `MILP_MIQP_ROW_RULE=1` and `MILP_QP_PRESOLVE_ROWS=1` together (described below) it is 0, 0,
  0, 1 and 4, and none of these models is answered wrongly. The two switches are to become defaults in the next
  release.
- On two sets of random models with a quadratic objective and integer variables, 23,200 solves with one thread: 2 right
  answers end NUMERIC and 43 now stop at the time limit; none becomes wrong, and the wrong answers go from 2161 to 88,
  all of them wrong in v0.17.8 too.
- Models that are unbounded can end NUMERIC, or run to their limit, where popso answered UNBOUNDED
  (`MILP_LP_RAY_VERIFY=1`): 36 of 108,000 random models, most of them with constraints that are multiples of each other
  up to the rounding of their data (33 of the 36 are bounded or infeasible on their numbers as stored, 3 are unbounded
  along another direction), and 86 of 12,000 solves of random models whose direction of unbounded improvement needs a
  tiny step of another variable. Both are described under the known issues below.

**Speed.** On the 240 models of the MIPLIB 2017 benchmark set (seeds 1 to 3, 120 s, 4 threads, a gap of 1e-6, Linux
x86-64 on an AMD EPYC 4465P) the time against v0.17.8 is 1.001 [0.991, 1.013] (90% interval: no significant
difference; shifted geometric means 47.3 s for both). 283 of 720 runs are solved against 285 (96, 96 and 91 on the three
seeds against 96, 95 and 94), and none is answered wrong. One run crashed: the crash fixed in this release. On the set of
63 models of ordinary size (seeds 0 to 2, 120 s, 4 threads) the time is 1.026 [0.996, 1.061], and 1.010 [0.989, 1.032]
without neos-911970; both solve 182 of 189 runs, with no wrong answer. This pair ran on the same Linux server, not on
the Mac as for earlier releases, so its figures cannot be compared with theirs. neos-911970 is the known cost of
`MILP_SB_ABS_BOUND=1` (its entry below). In deterministic runs of the 240 models (2 threads, work limit 2e11) 233 runs are
identical to v0.17.8's, 93 models are solved against 94 (snp-02-004-104 now stops at the work limit), and none is answered
wrong. Models with a quadratic objective (4 threads, 60 s, three seeds): 1.004 [0.996, 1.013] on 33 generated models (96
of 99 runs solved by each), 1.002 [0.994, 1.011] on 17 QPLIB models (12 of 51 solved by each). QPLIB_4270 takes 115.7 s
against 113.9 s (12 seeds, 300 s: 1.016, 90% interval 0.960 to 1.076); the slowdown the quadratic checks had brought it
before their release, 1.41, is gone (its entry below).

On single models of the 240, 15 take more than 1.10 times as long and 19 are faster by more than that factor. The slowest
are neos-911970 (2.91 times: 10.9 s to 31.6 s, the shifted geometric mean of its three seeds), netdiversion (1.75),
app1-1 (1.46) and neos-1171737 (1.38); the fastest are neos-960392 (0.69), CMS750_4 (0.71) and neos-3381206-awhea (0.72,
5.5 s to 3.9 s). Only netdiversion and mas76 (1.24) are slower by more than 10% on every seed.
Lost are neos-1171737, netdiversion and pg5_34 on seed 3, neos-911970 on seed 1 and supportcase33 on seeds 1 and 3;
gained are mas74 and tbfp-network on seed 1, rococoC10-001000 on seed 2 and neos-3216931-puriri on seed 3. Of the 63
models 14 are slower than 1.10 (neos-911970 2.92, app1-1 1.54, CMS750_4 1.46) and 7 faster (swath3 0.78); most of these
go both ways from seed to seed.

**Corrections to the notes of v0.17.8:**
- neos-3381206-awhea was not slower in v0.17.8: its time in the default mode spreads widely from run to run. Its
  deterministic search is identical on six seeds, the check of the answer takes under 1 ms, and twelve new pairs on the
  Linux server give 0.663 [0.474, 0.928] against v0.17.7, where v0.17.7 against itself gives 0.789 [0.428, 1.453]. In
  this release's measurement it is among the faster ones (above).
- The price of v0.17.8's checks did not say that `MILP_ROOT_CONTRADICT=1`, a default since v0.17.8, can turn a right
  answer NUMERIC. A generated model answered OPTIMAL -20 by v0.17.7 ends NUMERIC -20 in v0.17.8 and in this release
  (one thread, default mode); with `--no-presolve` or `--deterministic` it is OPTIMAL -20. The solution is the optimum.
- The near ties under v0.17.8's "Gaps and bounds" were all counted with `--no-presolve`, and 43 of the 50 were seen only
  with `MILP_COL_UNIT=1`, a switch that v0.17.8 did not have (this release has it, off by default). The "7 of them with
  no other setting changed" are 7 with `--no-presolve`. With presolve, at default settings, it is 9 of 5000.
- v0.17.8's "unexplained crash" on neos-848589 is most likely the one fixed in this release: the same model and seed
  crashed at about the same time (30 s) in the tests of v0.17.5 and in those of this release before the fix, and that
  second crash was traced and fixed.

**Known issues.** Most were found on small random models built to break the solver. Where a switch of this release
helps, the entry names it, with what it is known to cost; these switches are off by default and are described under the
changes below or in earlier sections. Where an entry names none, this release has none for it. The cases of the
randomized tests known to be answered wrongly are listed in `tests/data/fuzz_known_wrong.txt`.

Quadratic models:
- **A mixed-integer model with a convex quadratic objective and constraints `x <= M z` can still be answered wrongly at
  default settings when M is large.** Presolve breaks such a constraint (since v0.5.0): of 600 random models with one
  thread, 31 are wrong at M = 1e9 and 113 at M = 1e10, and none with `MILP_QP_PRESOLVE_ROWS=1` and
  `MILP_MIQP_ROW_RULE=1` together; minimize 0.5625 x^2 - 20.53125 x + 6.625 z + 187.34765625 with x <= 9.33e8 z,
  x = 20.75 and z integer in 0..3 is answered 3.515625 for the optimum 10.140625.
- At M = 1e9 a second fault is left, with and without presolve: 10 of 1,471 random models are answered wrongly at
  default settings (since v0.16.0). The cure is in work.
- A binary variable within the integer tolerance of 0 or 1 can open a quadratic constraint with a large M, and popso
  answers OPTIMAL at a wrong value: 5 of 1,060 random convex models at default settings, with and without presolve. One
  of them is infeasible and answered OPTIMAL -13.54. Two of them are answered so by every release since v0.10.0 (the
  first to read them), a third since v0.16.0.
- A model with a convex quadratic objective and variables that are free or have wide bounds can be answered UNBOUNDED
  although it has an optimum: 513 of 4,000 random continuous models, from v0.15.1 at least. With integer variables 22 of
  1,200 random models are (the entry of the quadratic fix below); of 13 such models that v0.17.5 answers so, v0.15.0
  answers three so and v0.7.1 none.
- A model that is unbounded can be answered OPTIMAL: one of 400 convex models built to be unbounded is, with a solution
  of 1.3e13 (18 in v0.17.8).
- A continuous model with a convex quadratic constraint can be answered INFEASIBLE although it has a solution, when its
  numbers are large: 46 of 200 models built for it, 246 of 1,800 fresh ones, and 73 of 800 whose constraint is shifted
  away from the origin.
- A continuous model with a quadratic constraint can be answered OPTIMAL with a solution that violates the constraint by
  up to 1.5e-3 (absolute), with ordinary numbers: 17 of 482 random models (v0.17.8's count).
- Two bounds lie beyond the optimum, by 3e-5 and 7e-6, on models with a constant above 1e8 in the objective; with more
  than 3000 variables the bounds come from the interior-point method itself and are not checked.
- Variables in tiny units (a unit of 2^-20, about 1e-6, or less): wrong answers and NUMERIC, since v0.10.0; with
  `MILP_COL_UNIT_QUAD=1` they are right (details below).
- A nonconvex model can be answered OPTIMAL with a solution that is worse than the optimum by more than the requested
  gap; popso prints a warning that the gap reached is above the requested one. Of 511 random nonconvex models (one
  thread, 20 s) 23 are answered so at `--gap 1e-4` and 39 at `--gap 1e-6`, worse by up to 9% of the objective.
- A false solution through the integer tolerance where a binary variable multiplies a variable with a huge or no
  bound: a nonconvex model with the optimum 3 stops at its time limit with the solution -2.25e15, and a model with
  the product of a binary and a variable with bounds of 1e12 to 1e16 is answered OPTIMAL -6695.2 for -6251.626, in every
  release since v0.10.0.

Linear and mixed-integer models with a wide range of magnitudes:
- A bounded linear program whose values differ by a factor of 2^74 (2e22) or more can still be answered UNBOUNDED
  (details below).
- A bounded model can be answered UNBOUNDED after presolve when two of its constraints are near copies of each other:
  39 of 4,000 random models built for it, all right with `--no-presolve`. One more model of that kind is answered
  OPTIMAL -125784786.1 for -125786163.52 with presolve.
- A bounded model can be answered UNBOUNDED when presolve's rounding gives it a direction of unbounded improvement: the
  "unbounded" of a linear program is judged on the model after presolve, where a substitution rounded by one unit in the
  last place can turn a direction along which the objective does not change into one along which it improves. One of
  11,568 random models built near unbounded ones, right in v0.17.8 and with `--no-presolve`. Judging the claim on the
  model as given cures it; that is to become the default in the next release.
- A model that is unbounded up to the rounding of its data, or whose direction of unbounded improvement needs a tiny
  step of another variable, can end NUMERIC (the price above; details below).
- A linear program that is unbounded can be answered OPTIMAL when its direction of unbounded improvement runs along the
  slack of a constraint, a direction that the check of this release does not try: four generated models whose objective
  improves by 6e-7 to 5e-6 per unit without end are answered OPTIMAL at default settings (one of them OPTIMAL 0). Of
  2,924 fresh random unbounded models 9 end OPTIMAL, 3 of them beyond the tolerance band of the next entry.
- The tolerance band: a linear program whose objective improves by less than about 1e-7 per unit of its variables
  (the dual tolerance) can be answered OPTIMAL instead of UNBOUNDED (README).
- **A small model whose numbers differ widely in size can be answered wrongly, with values of ordinary size too**
  (default settings): OPTIMAL with an objective that is too poor, INFEASIBLE or UNBOUNDED, from one value or bound of
  2^26 (6.7e7) or more beside ordinary entries. v0.17.8 counted 68 wrong of 20000 random models on one seed and 52 on
  another; the false UNBOUNDED among them are what `MILP_LP_RAY_VERIFY=1`, now the default, answers. Of the opt-in
  switches for a part of the rest, `MILP_LP_DUAL_FLOOR_REL=1` gives the optimum on 29 of 55 wrong ones of the first seed
  but alone turns two NUMERIC answers of 40000 models into a wrong OPTIMAL; `MILP_FIXED_LP_SAFE=1` answers NUMERIC for
  11 of 19 wrong ones and turns 2 of 7500 right answers NUMERIC; `MILP_LP_RATIO_DEGEN=2` and `MILP_LP_COL_SCALE=1` give
  more right answers (their entries below). The cure is in work as a group of these switches.
- Presolve can take the bound that a constraint implies for a variable as tighter than it is, when the constraint's
  terms are very large: -168 for the optimum -24576 (details below; `MILP_IMPLIED_MARGIN=1` gives the right answer).
- A chain of products of large factors loses the last term: minimize -q with p = P q, w = P p, v = w - q, w - v <= 1
  and all variables >= 0 is answered 0 for -1 from P = 2^25 (3.4e7) at default settings, from P = 2^12 with
  `--no-presolve` (`MILP_SUBST_EXACT=1` gives the right answer for P = 2^25 and 2^26). One generated model of that kind
  is answered -30.0015 for -35 with `--deterministic` and one thread.
- A bounded integer model is answered OPTIMAL 0 for the optimum -2^46: presolve keeps the rounding error of a second
  substitution as data and reads a coefficient as 0. 94 of 394 models built for it are answered wrongly.
- Presolve can fix an integer variable at the wrong value through the dominated-variable step (every release since
  v0.7.1): 7 of 20000 random models. `MILP_DOM_CARRY=1` cures all 7, and costs: 4 of 750 random models with a very wide
  range of magnitudes are answered worse with it (2 INFEASIBLE, 2 NUMERIC).
- Presolve can fix the variables of a constraint with a very large right-hand side and a very small coefficient
  although the constraint leaves one of them room (every release since v0.7.1): 76 of 50000 random models. With
  `MILP_FORCING_EXACT=1` none of the 76 is wrong; a few of them end NUMERIC with the right objective.
- Presolve can take the bound that a constraint with a single variable gives as a rounding step tighter than it is
  (every release since v0.7.1): 203 of 40000 random models built for this and the entry above. With
  `MILP_SINGLETON_OUT=1` 33 are wrong; it turns 310 right answers NUMERIC, and 104 go the other way.
- Presolve can make a small model infeasible, or lose its optimum, when an equation and another constraint have
  proportional coefficients (every release since v0.7.1): 156 of 2250 random models built for it. `MILP_PARALLEL_EQ=1`
  cures most of them, and with `MILP_DOM_CARRY=1` as well none is wrong. The same kind: two presolve test models,
  32.75 for 28.75 (cured by `MILP_PARALLEL_EQ=1`) and -72.99999 for -69.99999, wrong in v0.17.8 too.
- Presolve can store a side of a constraint that it gives back rounded inward by 2.4e-8, and a model can then lose its
  optimum: one presolve test model is answered 8.49e-6 for 4.12e-6 (64-bit ARM builds; since v0.15.0). None of 100,000
  random models is answered wrongly this way.
- On a presolve test model with nearly parallel constraints the dual simplex method stops at a wrong vertex of the
  presolved model: 107.8998208 for 107.454892454, right with `--no-presolve` (v0.16.0 to v0.17.5 answer the same,
  v0.15.0 INFEASIBLE).
- Products of fixed integer variables whose rounding errors add up: a constraint with 12 products of 1.07e10 is answered
  0 for 1, with and without presolve (160 of 320 models of this form). Where 24 fixed integer variables contribute 1.07e-5
  through terms around 1e10 that cancel, popso computes 0 (since v0.7.1 at least; `MILP_FIXED_SIDE_EXACT=1` gives the
  right answer).
- On models whose constraint terms reach 1e10 an integer variable off its integer within the integrality tolerance can
  hide a missed constraint: four generated models known, with `--no-presolve`, now NUMERIC with the wrong objective
  (v0.17.8's entry).
- Some linear programs with very large numbers are answered INFEASIBLE although they have a solution
  (`MILP_FARKAS_FREE_TOL=1` answers NUMERIC; its entry below has its costs).
- Presolve can drop as redundant a constraint that lies within 1e-9 of its side and is needed (with
  `MILP_REDUNDANT_ABS=1` it goes as a constraint of a single binary variable): 16 of 72,000 presolve test models built
  for it, since v0.7.1 or earlier. The solver notices that the presolved answer misses the model and solves again
  without presolve: the answer is right, at the cost of a second solve.

Variables in tiny units (coefficients far below the others of their constraints, with values so large that their terms
still count; every release back to v0.5.0): such a variable can be lost, and popso answers OPTIMAL with a wrong
objective, INFEASIBLE, or NUMERIC. The same models in ordinary units are answered right: rescale the variable. Details
below.
- Continuous variables: 259 of 10000 random models built for this are wrong; `MILP_COL_UNIT=1` gives the right answer.
- Integer variables with no coefficient above about 2^-36: 53 of 1018 are wrong, most of them INFEASIBLE;
  `MILP_LP_COL_SCALE=2` with `MILP_CUT_FRAC_SAFE=1` gives the right answers, except where such a variable is alone in a
  constraint.
- Cuts that lose a tiny term: 8 of 10000 models wrong (`MILP_CUT_FRAC_SAFE=1`), and cuts from the simplex tableau that
  remove integer points (`MILP_TMIR_DROPVAL=2`).
- Models with indicator constraints, SOS sets or job-shop constraints whose start times are in a tiny unit (2^-38,
  about 4e-12, or less), and linear models with every variable in a unit of 2^-45: wrong answers, NUMERIC or time
  limits (592 of 1000 job-shop models INFEASIBLE); `MILP_COL_UNIT=2` gives the right answers.
- Quadratic models: see above.

Gaps and bounds:
- An integer variable can be returned within the integer tolerance of its value but not on it (1.00000095 or
  87.00000095, say), with a cost so large that the reported objective is better than the optimum by 2.3e-6 to 3.2e-6.
  Four randomized test models: -0.4752458961 for -0.4752431813 (v0.17.7 too), -0.1631240739 for -0.1631217305 (since
  v0.17.0) and 0.0192261978 for 0.0192285381 (since v0.17.0), with and without presolve, and 0.1220112746 for
  0.1220144757 at `--gap 0` (since v0.17.1). The integers are the right ones; with them rounded the solution has the
  optimum.
- With `--gap 0` or `--gap 1e-9` popso can answer OPTIMAL with a solution that is worse than the optimum by less than
  1e-6 of it where several solutions have nearly the same objective: 9 of 5000 random models with such near ties at
  default settings (corrected above). None was found at the default gap.
- With `--gap 0` in deterministic mode the answer can be worse than the optimum by more than the tolerance (since v0.7.1
  at least): 3.930009004 for 3.928860933, and 21 of 1500 random models built for it. popso prints a warning that the gap
  reached is above the requested one.
- With `--no-presolve` one generated model, rescaled, answers -42.9218398 for the optimum -42.9262985 (v0.17.7 too).

Kept from v0.17.7's list:
- On a constructed model with a constraint side near 2e9, presolve drops a side it should keep. The solver notices that
  the presolved answer misses the model and solves again without presolve: the answer is right, at the cost of a second
  solve (since v0.17.5; `MILP_REDUNDANT_ABS=1` avoids it).
- A single-threaded solve can still run to its limit on some models with nearly parallel constraints, through
  v0.17.2's propagation fix (`MILP_PROP_ROBUST`), as v0.17.3 said.
- An answer can miss the optimum by an amount at the tolerance's scale: one generated model answers -0.1383747 for
  the exact optimum -0.138368.
- In deterministic mode, the reported bound of one generated model is lowered below its answer (-0.1091026 for
  -0.1090008; the default mode reports -0.10902). The answer is right within the tolerance (the exact optimum is
  -0.1089957).
- v0.17.1's other known issues stay, as v0.17.5 listed them: a single-threaded solve that runs to its time limit
  without finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut
  tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), NUMERIC endings, the LP's range
  of a variable bounded only by several constraints, nonconvex quadratic models without bounds, and answers that differ
  between platforms.

**Changes in this release:**

- **Fixed: a crash (segmentation fault) on models with a million or more nonzeros when a heuristic's solution is
  refused by the final check**; v0.17.0 to v0.17.8. The check read the model's matrix while it was set aside to save
  memory during the search; it now takes the matrix back first (a line at verbosity 1 says so). That costs the memory
  setting it aside saves, 12 bytes a nonzero and 4 a column (13 MB to 328 MB on the 30 of the 240 MIPLIB models with a
  million nonzeros or more), and only in a run that calls the check: none of 120 runs of those 30 models did.
  `MILP_DEBUG_LOAN_NNZ=k` in the environment, for tests only, sets the matrix aside from k nonzeros on instead of a
  million.
- Docs: the README names the dual tolerance 1e-7 and says that an LP improving by less than about 1e-7 per unit can be answered OPTIMAL instead of UNBOUNDED.
- **Fixed: a reported bound slightly beyond the true optimum.** popso stops as soon as a solution is within the gap
  tolerance of the best value the objective could have from the variables' bounds alone. It then reported the bound of
  the first LP relaxation where that was tighter, and on models with very small costs (below the LP's tolerance of
  1e-7) on variables with a wide range that bound can be wrong: `Bound: -8.5` and a gap of 0 where the optimum is
  -8.500045776. In the default mode this came and went from run to run; with `--deterministic` it was there in every
  run. The bound reported is now the one from the variables' bounds, so the `Gap:` line of such a solve can show a small
  gap, within the requested relative or absolute one, instead of 0. Where the optimum itself is almost 0 (1e-11, say)
  that can be a large percentage of it. Status, solution and search are unchanged.

- **Fixed: wrong answers on models with a quadratic objective and integer variables** (every release since v0.7.1,
  default settings). Such a model, even a small one, could be answered OPTIMAL with a solution that is not the best
  one, or INFEASIBLE although it has a solution. A common trigger is a constraint `x <= M z` that lets `x` be positive
  only where the 0/1 variable `z` is 1, with a large `M`. Models with SOS sets or indicator constraints, and models
  whose variables have bounds of 1e6 and more, are affected too. The search now checks its own steps. This and the next
  entry were switched on together and measured together, before and after, on small random models with one thread:

  | models | number | wrong answers | bound beyond the optimum | OPTIMAL with the gap open |
  |---|---|---|---|---|
  | constraints `x <= M z`, `M` up to 1e9 | 1800 | 513 → 22 | 497 → 0 | 0 → 0 |
  | variables with bounds up to 1e9 | 7300 | 36 → 0 | 30 → 0 | 107 → 2 |
  | variables without a lower or an upper bound | 1200 | 48 → 22 | 19 → 2 | 86 → 2 |
  | SOS sets and indicator constraints | 1500 | 13 → 0 | 14 → 0 | 1 → 0 |
  | small numbers only | 4000 | 34 → 0 | 34 → 0 | 0 → 0 |

  - No right answer became wrong. With four threads, on 2000 of the models with bounds up to 1e9, wrong answers go from
    4 to 0 and open gaps from 29 to 0.
  - Where the search has a part that it cannot settle, the answer is NUMERIC instead of OPTIMAL. Where rounding
    matters, the lower bound is computed in double-double arithmetic. The log counts what the checks did.
  - The price: some models no longer finish. Of the 15,800 models, 25 that had been answered right now stop at the time
    limit (10 s) or the memory limit (500 or 800 MB), nearly all of them with bounds up to 1e9, and two more end
    NUMERIC. 16 of these 27 had been called OPTIMAL with the gap still open. With 60 s and 2000 MB, 5 of the 25 finish;
    the other 20 return the optimum, not proven. With four threads 17 of 2000 models no longer finish;
    11 of these 17 had been called OPTIMAL with the gap still open.
  - The price in memory: two small models need 940 MB instead of 480, and 800 MB instead of 100. With less they end
    MEMORY_LIMIT, with the optimum as the solution.
  - The price in time, with four threads: 0.7% on 33 generated quadratic models, and 0.6% on 17 QPLIB models, which is
    within the noise. The largest was on QPLIB_4270, 162 s instead of 114. It came from the next entry
    (`MILP_OA_EXACT`), not from this one, and it is gone: the outer approximation now computes its tangents without a
    sort, with the same results. On 12 seeds QPLIB_4270 takes 1.02 times what it took before both changes (90% interval
    0.98 to 1.07). With one thread, instructions rise by 4% on average over 36 models, and by 35% at most.
  - At `--gap 1e-9` an OPTIMAL answer can report a gap slightly larger than requested, up to 4e-8: 66 of 2600 models,
    32 before.
  - Not fixed here:
    - 22 models with constraints `x <= M z` are still answered wrong, by a separate fault in presolve. They are right
      with `--no-presolve` (T-0786), and with `MILP_QP_PRESOLVE_ROWS=1` (below).
    - Known issue: a model with constraints `x + M z <= M` or `x <= M z`, `M` of 1e6 or more and a small bound on x, can
      end NUMERIC although the solution returned is the optimum. Of 600 such models with `M` = 1e7, 184 end NUMERIC; 128
      of them are answered right with `MILP_MIQP_CHECK=0`. `MILP_MIQP_ROW_RULE=1` (off by default) settles most of these
      up to `M` = 1e9. Use it only together with `MILP_QP_PRESOLVE_ROWS=1` (T-0831).
    - 22 models with variables without a bound are answered UNBOUNDED although they have an optimum (T-0800).
    - Known issue: a model that is unbounded can be answered OPTIMAL. Of 400 models built to be unbounded 18 were. One
      still is, with a solution of 1.3e13; the other 17 now stop at a limit or end NUMERIC (T-0818).
    - Two bounds are still beyond the optimum, by 3e-5 and 7e-6, on models with a constant above 1e8 in the objective.
    - With more than 3000 variables the bounds come from the interior-point method itself and are not checked.
  - `MILP_MIQP_CHECK=0` gives the old behaviour.

- **Fixed: the outer approximation no longer answers OPTIMAL while its own bound leaves the gap open.** This method
  solves a convex quadratic objective with integer variables by linear approximations in the MILP search. Default
  settings use it in three cases: with two threads or more, as one arm of a race; with one thread, after the usual
  search fails numerically; and for a quadratic objective beside quadratic constraints. `MILP_MIQP_OA=1` uses it always.
  On a model of five integer variables with bounds up to 1e9 it answered OPTIMAL 39.0625 with the bound
  -12.38; the optimum is 0.0625. There were two faults:
  - The squares of values near 1e9 are 1e18, and their sum, which is small, was wrong by tens. The quadratic objective
    is now summed without rounding error on this route. The same rounding could put the bound on the wrong side of the
    objective: five more models ended OPTIMAL that way, one with 4.04 and the bound 11.29 where the optimum is 0.
  - A solution could be recorded with a better objective than its own values give, and the search stopped on it
    (0.5000134583 for 0.5 at `--gap 1e-6`). The objective is now always that of the solution, and the approximation is
    refined until it fits the requested gap, with up to 200 steps instead of 50 once all integer variables are fixed.
  - If the gap is still open at the end, the status is **NUMERIC** instead of OPTIMAL, with a warning. The solution
    and the bound are returned as before.
  - Evidence, all with `MILP_MIQP_OA=1`: of 600 small models with big-M constraints at `--gap 1e-6`, 48 ended OPTIMAL
    with the gap open (26 of them by more than twice the request) and 4 NUMERIC; now all 600 are right with the gap
    closed. Of 1000 models with bounds up to 1e9 at the default gap, 22 ended OPTIMAL with the gap open and 3 more
    were wrong; now there are none of either. 962 are solved and 38 stop at the time limit of 10 s, where 33 did
    before. The model above is one of those: it ends with the optimum 0.0625 as its solution, not proven. Of 800 small
    random models at `--gap 1e-9`, 31 ended OPTIMAL with the gap open and 24 NUMERIC; now none do.
  - `MILP_OA_EXACT=0` gives the old behaviour.

- Known issue: some linear programs with very large numbers are answered INFEASIBLE although they have a solution, at
  default settings. The opt-in switch `MILP_FARKAS_FREE_TOL=1` (since v0.17.2, still off by default) stops that answer,
  and its costs are now measured. A proof of infeasibility may not leave out a variable without bounds. popso does so
  when the variable's reduced cost is below 1e-13, which it takes for rounding noise even where its error bound is far
  smaller. Five generated models of at most six variables, whose solutions need values above 1e13 or whose constraints
  span 14 orders of magnitude, are answered INFEASIBLE, with and without presolve. Two have an optimum and three are
  unbounded. With the switch they end NUMERIC: popso claims nothing, and does not find their answer.
  - What else it cures: on 40000 further models of that kind, the 5 that only this fault answers INFEASIBLE end NUMERIC
    too. Of 1018 models with an integer variable without an upper bound and with very small coefficients, 47 are
    wrongly answered INFEASIBLE, and none with the switch: within 5000 nodes 8 get the right answer, 26 get none, and 13
    are answered OPTIMAL, which is wrong too (10 are unbounded, 3 have a better solution).
  - Why it stays off: it can cost a right answer. 33 of the 1018 models, rightly answered UNBOUNDED by default, get no
    answer within 5000 nodes, and one of them is wrongly answered OPTIMAL after 5701. One of the 40000 models, and one
    in the random tests, rightly answered INFEASIBLE by default, end without an answer.
  - The log counts every place where the switch acts, over all linear programs of a solve. On 233 of the 240 models of
    the MIPLIB 2017 benchmark set it acts nowhere.

- **Fixed: a bounded model answered UNBOUNDED** when only a tiny coefficient, beside a very large one in the same
  constraint, bounds it (every release since v0.6.1, default settings; v0.5.0 and v0.6.0 answer the first two models
  below right). Maximize y with y - M x <= 0, y + M x <= M and x, y >= 0: the optimum is M / 2, but for M = 2^48
  (2.8e14) and above popso answered UNBOUNDED, and from about M = 2^38 (2.7e11) up to there NUMERIC or UNBOUNDED; with
  an integer x it could answer UNBOUNDED as well. The numbers need not be that large: maximize x with
  0.09375 x + 100663296 y = 1, x >= 0 and 0 <= y <= 1 has the optimum 10.67 and was answered UNBOUNDED. The constraint
  is scaled by its largest coefficient, and the small one, then about 1e-9 or less, was lost as rounding noise when the
  solver asked what stops the variable. Up to v0.16.1 the answer was INF_OR_UNBD (infeasible or unbounded), which is
  wrong too. Both models now give their optimum, for every M up to 2^52 that was tried. With an integer x the answer is
  still NUMERIC at M = 2^35 and 2^36, and with `--deterministic` from 2^35 on: the local search finds a solution there
  that holds only by rounding.
  - What is new (`MILP_LP_RAY_VERIFY=1`, now the default): an "unbounded" of a linear program is judged on the model's
    own numbers before it is believed. The direction of unbounded improvement is computed again to twice the working
    precision and must keep every constraint and bound and improve the objective, from a point that is feasible. Where
    it does not, the linear program is solved once more without its internal row scaling; if that claims a direction
    that fails too, the answer is NUMERIC. On 34 small random models that were answered UNBOUNDED wrongly (45 runs, with
    and without presolve) the answer is now the optimum in 22 runs and NUMERIC in 23. The log counts the directions
    judged, refused and solved again, over every linear program of the solve.
  - Models that are unbounded on their own numbers stay UNBOUNDED, with few exceptions (known issues below). Presolve
    rounds coefficients when it combines constraints, and the direction that fits the model exactly can miss the
    presolved constraints by that rounding. Where the root linear program of the presolved model ends without a
    confirmed direction, popso therefore solves the model again without presolve (`MILP_NUMERIC_RESOLVE=2`, now the
    default; `1` solves again after every presolved search that ends NUMERIC, `0` never). The log says so. And where a
    tiny coefficient does stop the direction that a linear program names, popso looks for a single variable that
    improves the objective and that no constraint or bound stops: the model is then unbounded all the same.
  - `MILP_LP_RAY_VERIFY=0` gives the old behaviour. What is left is in the known issues below.
- Opt-in switch, off by default: `MILP_LMIP_EXACT=1` makes the local search heuristic (Local-MIP) measure a solution
  without rounding error before it hands it over, as the final check of the answer does. Without it the heuristic can
  hand over a solution that only rounding makes feasible, and the solve then ends NUMERIC although the optimum was in
  reach. This is what is left of the fix "a bounded model answered UNBOUNDED" above when x is an integer: "maximize y,
  y <= M x, y <= M (1 - x)" (optimum 0) ends NUMERIC in every deterministic solve with M from 2^35 up, and in some
  solves in default mode. With the switch all of them give the optimum, up to the M = 2^52 that was tried: the heuristic
  goes on searching from the refused solution. A search in which it refuses nothing is unchanged. The log counts the
  solutions refused.
- Opt-in switch, off by default: `MILP_LP_COL_SCALE=1` also scales a variable inside the linear programs, not only the
  constraints. It applies to a continuous variable whose coefficient is less than a millionth (2^-20) of the largest one
  in every constraint it is in. Without it such a coefficient can be taken for zero and the optimum is missed: one
  small model is answered -0.00000002, OPTIMAL, for -960. A linear program without such a variable is solved exactly as
  before. On 10000 small random linear programs with a wide range of coefficients it gave 36 more right answers (about 60
  more without presolve) and lost none. Some such models are still answered wrong. The log counts the variables scaled,
  over every linear program of the solve.
- Opt-in switch, off by default: `MILP_LP_COL_SCALE=2` scales integer variables by the same rule as well. Without it a
  small integer model with such a variable can be called infeasible although it has a solution, or be given a finite
  optimum although it is unbounded: at default settings popso answers 53 of 1018 small generated models with one such
  variable wrong when that variable has no upper bound, and 26 of 4726 when it has one. With the value 2 and
  `MILP_CUT_FRAC_SAFE=1` (below) none of them is answered wrong at default settings, and no right answer is lost. Use
  the two together: without the second a cut can still lose the variable. Not covered: such a variable that is alone in
  one of its constraints. The log also counts the integer variables among those scaled.
- Opt-in switch, off by default: `MILP_LP_RATIO_DEGEN=1` or `=2` finds more linear programs whose answer stops short of
  the optimum because the first step of the way to it has length zero (`=1`) or is short (`=2`, which includes `=1`).
  One model with three constraints and a coefficient of 2^24 is answered 0, OPTIMAL, for -1 without it. On 40000 small
  random linear programs with a wide range of coefficients, `=2` gave 94 more right answers in place of wrong ones
  without presolve and 2 more with it; one right answer without presolve became NUMERIC. Some such models are still
  answered wrong. The log counts the variables concerned.
- `MILP_LP_RATIO_DEGEN` now also works together with `MILP_LP_DUAL_FLOOR_REL` (both off by default): a variable under the
  old noise floor whose first step has length zero gets the same nominal step, so the repair starts for it too. Two
  models with a product of 2^22 and 2^23 (`min -q; p = P q; w = P p; v = w - q; w - v <= 1`, no presolve) were answered
  0, OPTIMAL, for -1 with every LP switch on; they now end NUMERIC or right. With either switch alone, or none, nothing
  changes.
- `MILP_LP_RATIO_DEGEN` (off by default) no longer accepts a value where a variable that could improve the objective seems
  to be stopped by nothing: it goes on only if the linear program is proven unbounded there, else the value is not called
  optimal. Such a variable can be one whose only blocking coefficient was rounded away (below 1e-14). `min -q; p = 2^47 q;
  v = p - q; p - v <= 1` without presolve was answered 0, OPTIMAL, for -1 with every LP switch on; it now ends NUMERIC, as
  do such chains up to the 2^56 that was tried, and an unbounded model of that form, which was answered 0 as well. On
  40000 small random linear programs no right answer was lost. The log counts these cases. Not cured: with an integer
  variable in the model such a chain is still answered wrong without presolve (from 2^40, with and without the switch).
- Opt-in switch, off by default: `MILP_SUBST_EXACT=1` makes presolve keep a coefficient or a cost that is tiny beside
  the two numbers it is the difference of, when it can tell that the difference is exact. By default presolve takes such
  a remainder for rounding error and drops it when it replaces a variable by means of an equation. Where the remainder
  is the only thing that bounds a variable, the answer is wrong: minimize -q with p = P q, w = P p, v = w - q,
  w - v <= 1 and all variables >= 0 has the optimum -1 and is answered 0, OPTIMAL, for P = 2^25 and 2^26 (v0.7.1 and
  v0.17.5 answer so too). So is minimize 64 x - (192 + 3/2^k) v with x = 3 v, 0 <= x <= 3 * 2^(k-1) and v >= 0: the
  optimum is -1.5, the answer 0 for k = 41 to 45. With the switch both are right. It holds for equations whose numbers
  stay exact (integers and short binary fractions, divided by powers of two); with P = 33554433 in the first model the
  answer is still 0. The log counts the coefficients and costs kept.
- Opt-in switch, off by default: `MILP_IMPLIED_MARGIN=1` makes presolve check an integer before it takes it as the bound
  that a constraint implies for a continuous variable. Where the integer cuts off values that the constraint allows, the
  exact bound is used. It is the cure for the known issue on such bounds below. The log counts the bounds it changed;
  where none is changed, the solve is the same as without the switch. What it costs in time is not measured yet.
- **Fixed: a wrong OPTIMAL where the objective of the root's linear program is so much larger than the optimum that its
  rounding hides the optimum** (since v0.17.1, and seen only with presolve, cuts and heuristics all switched off;
  `MILP_SB_ABS_BOUND=0` restores the old behaviour). Found by an outside review: minimize -2^-8 x - 2^48 y with x and y
  binary, y <= 2 x and y <= 2 - 2 x has the optimum -0.00390625 at x = 1, and was answered 0. Strong branching computes
  a bound for each of the two subproblems of a branching; the search rebuilt that bound as the parent's objective plus
  the gain, and the rounding of that sum (here at the size of 2^48) lifted it above the subproblem's optimum, which was
  then cut off. Now the subproblems get the bounds as computed. Of 36 models of this form, 12 were answered wrongly that
  way (their two costs are a factor of 2^54, 1.8e16, or more apart), now none. With the default settings no wrong answer
  of this kind is known. The log counts the subproblems whose two bounds differ.
  - Of 20000 random models built for this fault, with all three switched off, 161 were answered wrongly and 1593 were
    NUMERIC; now none is wrong and 435 are NUMERIC. 37 of the 435 had an accepted answer before: there the search meets
    a point that beats the true optimum through the feasibility tolerance, and the exact bound now shows it.
  - The cost: on the 240 models of the MIPLIB 2017 benchmark set the search takes another path on 7 (deterministic
    runs, 2 threads, a work limit); as many models are solved as before (96), and none answers wrong. With 4 threads the
    two bounds differ on 10 models. Timed at a gap tolerance of 1e-6 and 120 s, nine of them end at the time or memory
    limit either way. The tenth, neos-911970, takes 1.65 times as long on 12 seeds (90% interval 0.65 to 4.20), 1.00
    times on 48 further seeds (0.70 to 1.44) and 1.11 times on all 60 (0.79 to 1.57). Its time varies that much by
    itself: two runs of the same program on the 48 seeds differ by a factor of 1.23 (0.88 to 1.73). In deterministic
    runs (one seed, 2 and 4 threads) nodes, simplex iterations and work are the same with either bound. So no slowdown
    is shown, but one of some percent on that model is not excluded.
- Opt-in switch, off by default: `MILP_FIXED_SIDE_EXACT=1` computes without rounding error what fixed variables (lower
  bound = upper bound) contribute to a constraint, both for those fixed in the model and for those that presolve fixes.
  It cures the known issue below about fixed variables whose terms cancel each other. The log counts the constraints it
  changed; where none is changed, the solve is the same as without the switch. Known case where the switch makes the
  answer wrong: a model with 5 constraints and 6 variables and the optimum -3330 is answered OPTIMAL -3313 with it, and
  NUMERIC with the right -3330 without it. Presolve takes a bound from a constraint with one variable left and does not
  allow for the rounding of a continuous variable fixed before; the switch brings the constraint to that step earlier.
  This is 1 of 140,000 random models built to have very large numbers; 1538 of them are answered wrongly only without
  the switch. With `MILP_FIXED_VALUE_ERR=1` beside it (next entry) the model is answered as without it.
  `MILP_FIXED_SIDE_EXACT=2` does the same and also corrects an error below 1e-9 where the constraint's
  other coefficients are so small that it matters: with fixed terms near 5e6 and coefficients near 1e-5, a model of 2
  constraints and 6 variables with the optimum -17 was answered OPTIMAL -16.9972, and others INFEASIBLE.
- Opt-in switch, off by default: `MILP_FIXED_VALUE_ERR=1` makes presolve keep track of the rounding error in the value
  at which it fixes a continuous variable. When such a variable leaves a constraint, the error, times its coefficient,
  counts as part of the rounding error of the constraint's right-hand side, and a bound taken from the constraint later
  allows for it. Without the switch the error is lost there: with coefficients of 1e6 and more it can be worth a unit in
  another variable, whose best value is then cut off. Two models with integer data were answered wrongly at default
  settings for this reason (-15703 for the optimum -15727, and -7131 for -7152). The error is computed from the
  operations that gave the value, not assumed; it is 0 for values that come from the model as they are. The log counts
  how often an error was added to a constraint; where the count is 0, the solve is the same as without the switch. Of
  240,000 random models built to have very large or very small numbers, 98 are answered wrongly only without the switch.
  Known case where the switch makes the answer wrong, 1 of the 240,000: a model with 4 constraints and 3 variables and
  the optimum 4.915970553e15 is answered INFEASIBLE with it. Presolve's looser bound gives a solution that misses a
  constraint by 0.26, popso then solves again without presolve, and that solve answers INFEASIBLE with and without the
  switch. With `MILP_COEF_ERR_RANGE=1` beside it (next entry) the answer is the optimum, and with
  `MILP_FARKAS_FREE_TOL=1` beside it NUMERIC.
- Opt-in switch, off by default: `MILP_COEF_ERR_RANGE=1` makes presolve's record of a constraint's rounding error as
  small as the variables' present bounds allow. When a variable is substituted out of a constraint, the new coefficients
  are rounded, and the error was counted once, times the largest value each variable could have at that moment. A
  variable with a range of 2.7e8 that was fixed at -698.6 later still counted with its whole range, and a bound taken
  from the constraint was too loose by as much. With the switch presolve computes the error again from the bounds of the
  moment before it uses the record, and a right-hand side that was loosened by the error is tightened again by what the
  error has shrunk. The log counts how often a record became smaller; where the count is 0, the solve is
  the same as without the switch. It is meant to be used together with `MILP_FIXED_VALUE_ERR=1`.
- Opt-in switch, off by default: `MILP_CUT_FRAC_SAFE=1` makes the Gomory and mixed-integer rounding cuts, and the same
  rounding step in conflict analysis, allow for the rounding error of a coefficient's fractional part, weighted with the
  variable's range (in a Gomory cut also for a constraint's slack, with the range that the bounds of the constraint's
  variables leave it). Where that error is more than a quarter of the cut's safety margin, the cut is built again from
  coefficients rounded to the safe side, or left out. It cures the wrong answers of the known issue below about a cut
  that loses a tiny coefficient. The log counts such cuts; without any, the search is the one without the switch. Of
  637 small random models with an integer variable of that kind, picked because a wrong cut was found in each, 122 are
  answered wrongly by default and 43 with the switch. Known cases where the switch makes the answer wrong, 3 of the 637:
  the objective has no limit and the default answer UNBOUNDED is right, but with the switch the answer is OPTIMAL. One
  unit of the variable is worth less than 1e-15 in their objective, which the linear programs take for nothing. With
  `MILP_LP_COL_SCALE=2` (above) beside this switch all 3 are UNBOUNDED again.
- Opt-in value, not the default: `MILP_TMIR_DROPVAL=2` makes the cuts built from the rows of the simplex tableau keep a
  tiny entry of a variable that has no bound on the side that would make up for leaving it out (the known issue below
  about such cuts). The entry is computed again without rounding error. The log counts the tableau rows this changes;
  without any, the search is the one without it. On the 240 models of the MIPLIB 2017 benchmark set it changes rows on
  167; what it costs in time is not measured yet. The default stays 1, which leaves the entry out where the variable's
  value in the relaxation makes it negligible.
- Opt-in switch, off by default: `MILP_RLT=4` is `MILP_RLT=3` (after the root's cut rounds, further rounds with RLT
  cuts for products of variables, kept only when they close a share of the gap) behind a cheap probe. The probe runs
  rounds with the RLT cuts alone within 3% of the root's work so far (`MILP_RLT_BUDGET=0.029`, a little less for the
  last step), and the full rounds run only when the probe's bound has risen by what keeps them (`MILP_RLT_SIGN=1`, a
  factor on that gain). A try that the probe ends costs at most those 3%; full rounds that it lets through have no
  such limit and can still be undone (2 of 262 tries on 240 MIPLIB models; on drayage-25-23 that cost 48% of the
  root's work, 0.07 s of a 2.5 s solve). The budget counts work units, not time, so deterministic runs repeat. With
  either value the log says how many tries the solve made, how many were kept, and what the others cost.
- Opt-in switch, off by default: `MILP_COL_UNIT=1` measures a continuous variable whose coefficients are all tiny in a
  larger unit, before presolve. Its coefficients and cost are multiplied by a power of two and its bounds divided by it,
  which is exact, and the solution is returned in the model's own unit and checked there. It applies to a variable whose
  coefficient is less than a millionth (2^-20) of the largest one in every constraint it is in. It cures the wrong
  answers of the known issue below about such variables, with and without presolve. Variables with a quadratic term, and
  those in an indicator constraint or an SOS set or with a semi-continuous range, are left as they are. The log counts
  the variables.
- Opt-in switch, off by default: `MILP_COL_UNIT=2` does the same for two more kinds of variables (1 is unchanged). The
  first: variables in an indicator constraint or an SOS set, or with a semi-continuous range. The second: variables that
  meet each other in constraints where every coefficient is tiny, such as the order of two start times; a constraint of
  that kind no longer counts as evidence that its variables are in an ordinary unit. That takes in a linear model where
  every variable is in a tiny unit, if a constraint's right-hand side is 1 or more. It cures the wrong answers of the
  known issues below about start times in indicator and job-shop constraints and about such linear models. Variables
  with a quadratic term are still left as they are. A solution that does not hold in the model's own unit, and cannot be
  repaired there without a worse objective, makes popso solve the model again without the larger unit. The answer then
  reports the weaker of the two bounds, with a warning if that leaves the gap open.
- Opt-in switch, off by default: `MILP_COL_UNIT=3` is 2 for models whose variables are in several tiny units (1 and 2
  are unchanged). With 2, a variable just above the limit of a millionth (2^-20) counts as one in an ordinary unit, and
  it keeps the variables that it meets in constraints with only tiny coefficients from being scaled: a linear model with
  2 variables and 2 constraints answers OPTIMAL -11.846 for the optimum -12.027, with the switch off, at 1 and at 2.
  With 3 the limit for such variables and constraints is a thousandth (2^-10), and a model is still only scaled if one
  of its coefficients, or a constraint with a right-hand side of 1 or more, is below a millionth.
- Opt-in switch, off by default: `MILP_COL_UNIT_QUAD=1` does what `MILP_COL_UNIT=2` does for models with a quadratic
  objective or quadratic constraints, convex or not. `MILP_COL_UNIT` leaves such models alone and this switch leaves
  linear models alone, so the two can be set independently. Here a variable counts as tiny below 2^-12 (about 1/4000) of
  the largest coefficient, since these models go wrong earlier. It cures the wrong answers of the known issue below about
  quadratic objectives; a model that also has integer variables, indicator constraints or SOS can still be answered
  wrongly with it, by a separate fault of the search that such models have in ordinary units too. A solution that does not
  hold in the model's own unit makes popso solve the model again without the larger unit. If that is not possible or gives
  no answer, popso repairs the solution and reports it with the bound already proven; without a repaired solution that is
  as good the status is NUMERIC.
- Opt-in switch, off by default: with `MILP_QP_PRESOLVE_ROWS=1` the presolve for models with a quadratic objective drops
  a constraint only where the bounds and fixed values that replace it keep it within its own tolerance (1e-6, plus
  rounding). It cures the known issue below about such models with large coefficients. Where presolve can neither keep a
  constraint within its tolerance nor prove the model infeasible, it leaves the model as it is. On models where it
  changes no decision the solve is the same as without the switch, and the log counts the decisions. The solution can
  still miss a constraint with large coefficients by a little, because the solver meets bounds and constraints within
  its own tolerance and the solution of a quadratic model is checked again only with the next switch.
- Opt-in switch, off by default: with `MILP_ANSWER_EXACT_QUAD=1` popso checks the solution it returns for a model with a
  quadratic objective or quadratic constraints, as it does for linear models since v0.17.8. Constraints, bounds and
  integrality are measured on the model as read, without rounding error, and a second time with the integer variables
  rounded. A miss of more than 1e-6, plus rounding at the size of the constraint's largest term, makes popso solve the
  model once more without presolve, where presolve took part; without a solution that holds the status is NUMERIC, not
  OPTIMAL. Where the solution holds the solve is the same as without the switch. SOS and indicator constraints are not
  checked, nor whether the objective is the best possible.
- `benchmarks/ab.py --pool` refuses result files that are not the same comparison on other seeds (revision, options,
  limits, judge, models, a repeated seed, or one of these not recorded) and names each mismatch; exit code 2. Times
  measured on different kinds of machine (system, number of CPUs, processor) are refused too; comparisons of counts
  (`--det`) may come from any machine. Result files written by earlier versions lack some of this and have to be run
  again to be pooled.

**Known issues found since v0.17.8, in detail** (the list at the top of this section sums them up):
- **A bounded linear program whose values differ by a factor of 2^74 (2e22) or more can still be answered UNBOUNDED.**
  The new check above takes a term of a constraint that is 1e22 times smaller than the constraint's largest term for
  zero. Maximize w with p = P q, w = P p, v = w - q, w - v <= 1 and all variables at least 0: q is at most 1, so the
  optimum is P^2, but from P = 2^37 (1.4e11) on the answer is UNBOUNDED, with and without presolve. From P = 2^30
  (1.1e9) to 2^36 the answer is now NUMERIC; it was UNBOUNDED.
- **A model that is unbounded only up to the rounding of its data can now end NUMERIC, or run to its limit, where popso
  answered UNBOUNDED.** Where one constraint is another one times a decimal number, say 7 x - 8 y and
  0.7000000000000001 x - 0.8 y, the rounded coefficients are no exact multiples. On the numbers as they are stored, the
  direction of unbounded improvement along the one then runs into the other, at values around 1e16, and the new check
  refuses it. Of 108,000 random models, most of them with such constraints, 36 lost the answer UNBOUNDED in a solve with
  or without presolve: 33 are bounded or infeasible on their stored numbers, 3 are unbounded along another direction than
  the one the linear program named. A bound on the variables concerned gives an answer, and `MILP_LP_RAY_VERIFY=0` gives
  UNBOUNDED as before.
- **A model that is truly unbounded can end NUMERIC, or run to its limit, when its direction of unbounded improvement
  needs a tiny step of another variable.** The linear program takes a step below its tolerance for none and names the
  direction without it. That direction breaks a constraint by as little, so the new check refuses it, and no other
  direction is tried. Example: minimize 5 x0 + 5 x2 + 5 x3 with 2 x0 <= 0, -6 x0 + x2 + 1e-9 x3 >= -1e6,
  -4 x1 + 4 x2 + 4.5 x3 <= 10, 0.2 x0 <= 1, x0, x1, x2 >= 0 and x3 free. It improves without end as x3 falls and x2
  rises by 1e-9 for each unit of it; the linear program names x3 alone. Earlier versions answer UNBOUNDED, and so does
  `MILP_LP_RAY_VERIFY=0`. Seen in 86 of 12,000 solves of random models made for this, most of them with coefficients in
  one constraint that differ by a factor of 1e13 or more.
- A wrong objective is possible when the fixed variables of a constraint have terms (coefficient times value) around
  1e10 that cancel each other. Their sum is rounded, and what is left of it can be wrong by more than the tolerance of
  1e-6. In a built example 24 fixed integer variables contribute 1.07e-5 to a constraint and popso computes 0, so it
  answers 0 for the optimum 1. This is not new: all eleven releases checked, v0.7.1 to v0.17.5, answer so, with and
  without presolve. `MILP_FIXED_SIDE_EXACT=1` (above) gives the right answer.
- A cut can lose the term of a variable with a tiny coefficient and a very large range, and popso then answers OPTIMAL
  with an objective that is too poor. Default settings, every release since v0.5.0: a model with 1 constraint and 4
  variables answers -35 for the optimum -35.5. One variable has the coefficient 2.8e-17 and may go up to 7.2e17, so its
  term is worth up to 20. A cut takes the fractional part of each coefficient divided by a common number; that of a
  negative number closer to 0 than 5.5e-17 is computed as 1 instead of just below it, the coefficient in the cut comes
  out as 0, and the cut removes the optimum. The variable is an integer one, or a continuous one that presolve finds to
  take integer values only. Found by random models built to have such a variable: 8 of 10000 are answered wrongly
  through this step. With `MILP_CUT_FRAC_SAFE=1` (above) all 8 are right.
- A cut built from a row of the simplex tableau can remove feasible integer points when a variable with a tiny
  coefficient has no upper bound. The row leaves the variable's tiny entry out because the variable is 0 in the
  relaxation, although it may be large elsewhere. Found by random models built to have such a variable: on the first
  relaxation of 1018 of them, 61 of 551 such cuts remove an integer point. With `MILP_TMIR_DROPVAL=2` (above) none does.
  Later in the search, where the variable can be large in the relaxation, such a cut can still lose the term in the way
  of the issue above; `MILP_CUT_FRAC_SAFE=1` prevents that, so the two switches belong together. Such a cut rarely
  changes the answer by itself. 637 models that have one were solved with and without the value 2 (one thread, 20
  seconds, deterministic and default mode; 61 undecided at default settings in deterministic mode): at default settings
  none is answered wrongly through this step alone. With `MILP_CUT_FRAC_SAFE=1` one is, a model with 2 constraints and 5
  variables that answers -19 for the optimum -21; with both switches it answers -21.
- A continuous variable whose coefficients are all tiny, with a range so large that its terms still count, can be
  treated as if it did nothing. popso then answers OPTIMAL with an objective that is too poor, or NUMERIC. Default
  settings, with and without presolve, every release since v0.5.0: a model with 5 constraints and 5 variables answers
  -6.25 for the optimum -10.75. One variable has the coefficients 8.9e-16 and the cost -1.1e-15 and may go up to 2.3e16,
  so it is worth up to 25 in the objective. Its cost and its coefficients are below several fixed tolerances of the
  solver. Found by random models built to have such a variable: 259 of 10000 are answered wrongly and 203 more NUMERIC;
  with the variable in a larger unit all 10000 are right. `MILP_COL_UNIT=1` (above) does that. In a model of your own,
  choose the unit of a variable so that its coefficients are not far below the others of their constraints.
- The same with indicator constraints: three scheduling models whose start times are measured in units of 2^-45 (about
  3e-14) answer OPTIMAL 390 for the optimum 383, OPTIMAL 1316 for 1239, and INFEASIBLE for 1570, at default settings. In
  units of 2^-30 (about 1e-9) all three are right. The same kind of unit in models with SOS sets gives NUMERIC or runs
  to the time limit. `MILP_COL_UNIT=2` (above) gives the right answer in all of these.
- The same with job-shop constraints (the order of two start times, with a binary variable): when all start times are
  measured in a unit of 2^-38 (about 4e-12) or less, popso answers INFEASIBLE for models that have a solution. Found by
  random models with 4 to 6 jobs, at default settings: of 1000 with units from 2^-30 to 2^-50, 592 are answered
  INFEASIBLE and one with a wrong objective, none of these in a unit of 2^-37 or larger. Where only some of the start
  times are in a tiny unit, three larger models give NUMERIC or run to the time limit, also in units of 2^-30. With
  `MILP_COL_UNIT=2` (above) all 1000 and the three are right.
- The same in linear models where every variable is in a tiny unit: with units of 2^-45 (about 3e-14) three benchmark
  models answer OPTIMAL 720536 for the optimum 219809, OPTIMAL -1143.5 for -1621.4, and OPTIMAL -10417 for -33311, at
  default settings. `MILP_COL_UNIT=2` (above) gives the right answer in all three.
- The same with a quadratic objective or convex quadratic constraints, where it starts at less tiny units (default
  settings, every release since v0.10.0): two least-squares models with 12 and 73 of their continuous variables measured
  in units of 2^-30 (about 1e-9) answer OPTIMAL 48.31 for the optimum 27.32, and OPTIMAL 328.8 for 20.61, with and
  without presolve. With 7 variables in units of 2^-25 (about 3e-8) the first one answers 28.03. Of 2169 random convex
  models with some variables in units of 2^-20 (about 1e-6) to 2^-45, 803 are answered wrongly and 954 NUMERIC; in
  units of 2^-15 (about 3e-5) to 2^-19 it is 12 and 225 of 1150. With quadratic constraints the wrong answer can also
  be INFEASIBLE. With `MILP_COL_UNIT_QUAD=1` (above) all of these are right except one in units of 2^-15 to 2^-19,
  which stays NUMERIC. In a model of your own, choose the unit of such a variable so that its coefficients are not far below
  the others.
- **A model with a quadratic objective and large coefficients can be answered OPTIMAL with a solution that misses one of
  its constraints** (default settings, every release since v0.5.0; with `--no-presolve` the answers are right). Minimize
  a convex quadratic function with `x <= 933000000 z`, `x = 20.75` and an integer z: z has to be 1, and popso answers
  with z = 0. Presolve turns the constraint into `z >= 2.2e-8`, rounds that to 0 as if it were noise, and drops the
  constraint. Two constraints on one variable that contradict each other by a little at large numbers (`x >= 1000000400`
  and `x <= 1000000000`) are also answered OPTIMAL instead of INFEASIBLE, and an equation with a small coefficient
  (`0.001 z = 1.0000005`) INFEASIBLE although z = 1000 meets it within the tolerance. Found by random models with
  constraints `x <= M z` and M up to 1e9: 6 of 600 are answered wrongly through this step. Linear models are not
  affected. `MILP_QP_PRESOLVE_ROWS=1` (above) gives the right answer in all of these.
- Presolve can cut off the optimum of a small model when the large terms of a constraint cancel each other, and popso
  then answers OPTIMAL with an objective that is too poor. Default settings, not new: a linear program with 4
  constraints and 4 variables answers -168 for the optimum -24576 (v0.7.1 does too), and a model with 4 constraints and
  5 variables answers -12962 for -12991 (v0.7.1: INFEASIBLE, also wrong). Presolve derives a bound for a
  continuous variable from such a constraint and allows for the rounding error of its terms, except where the bound
  computes to an integer or to just before one: then it took the integer. In the second model that is 432 where the
  constraint allows 433.07. `MILP_IMPLIED_MARGIN=1` (above) gives the right answer on both.

## v0.17.8 — 2026-12-19

Four changed defaults and one fix. popso now checks the solution it returns against the model without rounding error,
once as it is (`MILP_ANSWER_EXACT=3`) and once with its integer variables rounded (`MILP_ANSWER_EXACT_ROUND=1`); it no
longer answers OPTIMAL with a solution that contradicts what its own search proved (`MILP_ROOT_CONTRADICT=1`); it gives
up a linear program that repeats the same steps for ever (`MILP_PRIMAL_CYCLE_EXIT=1`); and small models with a quadratic
objective no longer crash it (no switch). **Upgrading is recommended for two things:**
- A model with nearly parallel constraints and very large numbers that was answered OPTIMAL with a solution outside the
  tolerance now ends NUMERIC. In the randomized tests of this change (11 seeds of 12000 generated models each) 22 answers
  were wrong, all with `--no-presolve`: 19 of them are now NUMERIC, 3 are still OPTIMAL. Four generated models known to
  be answered wrongly at default settings are NUMERIC now as well.
- Small models with a quadratic objective, nonconvex ones with quadratic constraints among them, no longer crash popso.

This release cures none of the wrong answers listed under the known issues. Some of them end NUMERIC now; their entries
say so.

**The price of the checks.** NUMERIC (`NUMERICAL_ERROR` in the C and Python interfaces) means for you: the solution and
its objective are returned, but popso does not claim that they are optimal. Some right answers now end this way too.
Against v0.17.7 these are:
- 3052 answers of the randomized tests on x86-64, 2997 of them on models with nearly parallel constraints;
- 2551 of 19753 right answers (12.9%) on small random models built to pass a rounding error on from one constraint to
  the next;
- 28 of 19195 right answers on small random models with a wide range of magnitudes;
- none on the 240 models of the MIPLIB 2017 benchmark set, and none in the checks that every change has to pass.

**Speed.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads, a gap of 1e-6, on Linux
x86-64), the time against v0.17.7 is 1.006 [0.993, 1.019] (90% interval: no significant difference), and 285 of 720
runs are solved against 286, with no wrong answer. On a set of 63 models of ordinary size (120 s, 4 threads, macOS on
Apple silicon) the first three seeds give 1.048 [1.023, 1.078], slower, and three further seeds 0.947 [0.926, 0.968],
faster; the six together give 0.997 [0.980, 1.013], with no wrong answer. We read the 1.048 as other load on that
machine and not as a slowdown: what this release changes acts almost only after the search, and in deterministic runs
of the 240 models (2 threads, 600 s, work limit 2e11) 238 runs are identical to v0.17.7's. The same 94 models are solved
there by both, and none is answered wrong.

On single models of the 240, 20 take more than 1.10 times as long and 19 are faster by more than that factor. By name:
neos-911970 is not solved in 120 s on seed 1 (2.9 s before) and takes 1.5 s and 4.9 s on the other two seeds; its time in
the default mode varies from run to run. neos-3381206-awhea is slower on all three seeds (2.9, 1.8 and 4.5 s before; 4.4,
7.4 and 8.9 s now), and the cause is not known yet. Lost are also mas74, neos-1171737, net12 and pg5_34 on seed 3,
n2seq36q on seed 2 and triptim1 on seed 1; gained are tbfp-network on seeds 1 and 3, gen-ip002, neos-1171737 and
supportcase33 on seed 1 and supportcase18 on seed 2.

**Known issues.** No wrong answer is known to be new in this release. Most of these were found on small random models
built to break the solver. Where a switch helps, the entry names it, with what it is known to cost; unless an entry says
otherwise, these switches are off by default and described under the changes below. Where an entry names none, this
release has none for it.

Quadratic models:
- **A mixed-integer model with a convex quadratic objective can be answered wrongly, with ordinary numbers too** (default
  settings, every release tried back to v0.7.1): OPTIMAL with an objective that is too poor, or INFEASIBLE although the
  model has a solution. Please verify answers on such models by other means. The cure is in work. On small random models:
  - without special structure, 18 of 1772 are answered OPTIMAL with a wrong objective (938.82 for 929.75 on a model with
    14 variables);
  - where a constraint `x <= M z` ties a continuous variable to a binary one (M up to 1e9), 170 of 600 are wrong (28%);
  - with SOS or indicator constraints, 7 of 957 are wrong;
  - where every variable has finite but wide bounds (up to 1e9), 23 of 1000 are wrong: they end OPTIMAL with the gap still
    open or with a wrong bound, one of them INFEASIBLE although it has a solution of 288.90625. The bound is wrong in 5
    to 7 of them, depending on the run. Most of the answers are near the optimum; the worst are 7.578 for 0.078125 and
    85.5625 for 0.0625.
- On the same kind of model presolve can return a solution that breaks a constraint `x <= M z` (since v0.5.0; 6 of 600
  random models, right with `--no-presolve`, which does not help with the faults above). Minimize
  0.5625 x^2 - 20.53125 x + 6.625 z + 187.34765625 with x <= 9.33e8 z, x = 20.75 and z integer in 0..3: the optimum is
  10.140625 at z = 1, and popso answers 3.515625 with z = 0.
- A mixed-integer model with a convex quadratic objective and continuous variables that are free or bounded on one side
  can be answered UNBOUNDED although its objective is a sum of squares: 13 of 600 random models. v0.17.5 answers all 13
  this way, v0.15.0 three of them, v0.7.1 none.
- A continuous model with a quadratic constraint can be answered OPTIMAL with a solution that violates the constraint by
  up to 1.5e-3 (absolute), with ordinary numbers: 17 of 482 random models. The new check of the returned solution does
  not cover quadratic constraints.
- A quadratic model with variables in tiny units (a unit that multiplies the variable's coefficients by 2^-25, about
  3e-8, or less) can be answered OPTIMAL with a wrong objective, or NUMERIC (since v0.10.0). A small least-squares
  model with the optimum 27.3184 answers 28.0257 at 2^-25 and 48.3092 at 2^-30. In units of 2^-20 to 2^-45, 803 of 2169
  random convex models are wrong and 954 NUMERIC; wrong are also 258 of 579 with quadratic constraints and 73 of 551 with
  integer variables.

Linear and mixed-integer models with a wide range of magnitudes:
- **A bounded linear program can be answered UNBOUNDED when only a tiny coefficient, beside a very large one in the same
  constraint, bounds it** (every release since v0.6.1, default settings; v0.5.0 and v0.6.0 answer the first two models
  below right). Maximize y with y - M x <= 0, y + M x <= M and x, y >= 0: the optimum is M / 2, but for M = 2^48
  (2.8e14) and above popso answers UNBOUNDED, and from about M = 2^38 (2.7e11) up to there NUMERIC or UNBOUNDED. The
  numbers need not be that large: maximize x with 0.09375 x + 100663296 y = 1, -x <= 0 (a constraint of its own, without
  which the answer is right), x >= 0 and 0 <= y <= 1 has the optimum 10.67 and is answered UNBOUNDED. The constraint is
  scaled by its largest coefficient, and the small one, then about 1e-9 or less, is lost as rounding noise when the
  solver asks what stops the variable. Up to v0.16.1 the answer was INF_OR_UNBD (infeasible or unbounded), which is wrong
  too; since v0.17.0 it is UNBOUNDED. With an integer x in the first model the answer can be UNBOUNDED as well.
  `MILP_LP_RAY_VERIFY=1` gives the optimum on both models, for every M up to 2^52 that was tried; on other models of this
  kind it can answer NUMERIC. It costs true answers: on the random models of its test 55 that are unbounded were no
  longer answered UNBOUNDED (54 NUMERIC, one at the time limit), all with presolve on.
- **A small model whose numbers differ widely in size can be answered wrongly, with values of ordinary size too**
  (default settings): OPTIMAL with an objective that is too poor, INFEASIBLE or UNBOUNDED. In a linear program one value
  or bound of 2^26 (6.7e7) or more beside ordinary entries is enough. Of 20000 random models with at most 6 constraints
  and 8 variables, 68 are wrong on one seed and 52 on another; examples are -0.000305166 for the optimum -0.000511169,
  and -2.2e-08 for -960.0000000224. Three switches help with a part:
  - `MILP_LP_RAY_VERIFY=1` with the UNBOUNDED ones (above).
  - `MILP_LP_DUAL_FLOOR_REL=1` gives the optimum on 29 of 55 wrong ones of the first seed. On 40000 such models it ends
    53 wrong answers (52 right, one NUMERIC) and loses no right one, but two that were NUMERIC become a wrong OPTIMAL.
  - `MILP_FIXED_LP_SAFE=1` finds no better solution but answers NUMERIC for 11 of 19 wrong ones; it also turns 2 of 7500
    right answers into NUMERIC.
- Presolve can take the bound that a constraint implies for a variable as tighter than it is, when the constraint's terms
  are very large and the bound is computed close to an integer: a linear program with 4 constraints and 4 variables, terms
  of 1.5e20 and a coefficient of 2.7e12 answers -168 for the optimum -24576.
- A chain of products of large factors loses the last term. Minimize -q with p = P q, w = P p, v = w - q, w - v <= 1 and
  all variables >= 0: the optimum is -1, and popso answers 0, OPTIMAL, from P = 2^25 (3.4e7) at default settings
  (P = 2^24 in v0.7.1), and from P = 2^12 with `--no-presolve`. With three constraints p >= Q q, v <= p - q and
  p - v <= 1 it happens from Q = 2^24 (1.7e7) at default settings, since v0.7.1.
- Presolve can fix an integer variable at the wrong value, and popso then answers OPTIMAL with an objective that is too
  poor. Default settings, every release since v0.7.1, and not only with very large numbers in the solution: a model with
  3 constraints and 4 variables, whose largest coefficient is 8e8 and whose optimal solution lies between -1 and 1,
  answers -1 for the optimum -2. It takes a constraint in which two integer variables have coefficients much larger
  than what the other variables can contribute. Presolve shrinks those two coefficients (2 and 1048576 to 1.7e-6 in this
  model), the rounding error of the right-hand side keeps its size, and the dominated-variable step divides by the small
  coefficient without allowing for that error. 7 of 20000 random models are answered wrongly this way.
  `MILP_DOM_CARRY=1` cures all 7; so does `--no-presolve`. Its cost: 4 of 750 random models with a very wide range of
  magnitudes are answered worse with it (2 INFEASIBLE, 2 NUMERIC).
- Presolve can fix the variables of a constraint with a very large right-hand side and a very small coefficient,
  although the constraint leaves one of them room. popso then answers INFEASIBLE for a model that has a solution, or
  OPTIMAL with an objective that is too poor. Default settings, every release since v0.7.1: a model with 3 constraints
  and 3 variables answers 1 for the optimum 0. It has the equation `5.96e-8 x1 + 6.65625 x2 = 763592954.625`, a
  constraint that keeps `6.65625 x2` at or below the same number, and `x1` can be at most 1. The largest value of the
  left-hand side is 5.96e-8 above the right-hand side, half a rounding step of a number of that size, so it is computed
  as equal to it: presolve concludes that both variables are at their upper bounds, and `x1 = 1` costs 1 where `x1 = 0`
  is allowed. 76 of 50000 random models are answered wrongly through this step. With `MILP_FORCING_EXACT=1` none of the
  76 is. On a few such models the solution then misses a constraint by more than 1e-6, and the status is NUMERIC with
  the right objective.
- Presolve can take the bound that a constraint with a single variable gives as a rounding step tighter than it is, fix
  the variable there, and lose the optimum: `25 x <= 3599984` gives x <= 143999.36, whose nearest double is 1.4e-11 too
  small, and an equation `100 x + 2.98e-7 y = ...` then moves y by 0.005. A model with 3 constraints and 3 variables
  answers 1 for the optimum 0 (in every release tried since v0.7.1; right with `--no-presolve`). Of 40000 random models
  built for this and for the entry above 203 are wrong; with `MILP_SINGLETON_OUT=1` 33 are, all of them by the fault of
  the entry above. Its cost: 310 right answers became NUMERIC, and 104 went the other way.
- Presolve can make a small model infeasible, or lose its optimum, when an equation and another constraint have
  proportional coefficients. Default settings, every release since v0.7.1, and not only with large numbers in the
  solution: a model with 2 constraints and 4 variables whose solution is `x0 = 3, x1 = 0` answers INFEASIBLE. It takes
  an equation with a large term that presolve moves to the right-hand side (here 5.7e8, from a fixed variable) and small
  coefficients on what is left (here 0.015 and 0.005). The right-hand side is then off by the rounding error of the
  large number, 5e-8, and merging the equation into the proportional constraint `3 x0 + x1 >= 1` divides that error by
  the ratio of the two (0.005): `3 x0 + x1 = 8.99999` instead of 9. With `MILP_PARALLEL_EQ=1`, and with
  `--no-presolve`, this model is answered right. Random models built for this shape show that it is not rare there:
  156 of 2250 are answered wrongly through this step, 11 of them through a second fault as well, which this switch does
  not cure (`MILP_DOM_CARRY=1` does: with both switches none of the 2250 is wrong).
- Products of fixed integer variables whose rounding errors add up: a constraint with 12 products of 1.07e10, each
  rounded down by 8.9e-7, has the optimum 1 and is answered 0, OPTIMAL, with and without presolve. Half of the models of
  this form are wrong (160 of 320). This release has no cure; `MILP_ANSWER_EXACT=4` answers NUMERIC on that model instead,
  and turned 61 more right answers of the randomized tests into NUMERIC.
- Since v0.17.1: where the objective of the root's linear program is so much larger than the optimum that its rounding
  hides the optimum, the search can answer OPTIMAL with a wrong objective. Found by an outside review: minimize
  -2^-8 x - 2^48 y with x and y binary, y <= 2 x and y <= 2 - 2 x has the optimum -0.00390625 at x = 1, and is answered
  0 with presolve, cuts and heuristics all switched off. With the default settings this model is answered right. Of 36
  models of this form the 12 whose two costs are a factor of 2^54 (1.8e16) or more apart are answered wrongly that way.
  The eight earlier versions tried, v0.7.1 to v0.17.0, answer all 36 right. `MILP_SB_ABS_BOUND=1` cures it, as
  `MILP_ROOT_SB=0` does.
- On models whose constraint terms reach 1e10 a wrong objective is still possible. Where the new check sees the miss, the
  status is NUMERIC, and `MILP_HOLDS_EXACT=1` can find the right one. Where it sees nothing, the status is OPTIMAL.
  Neither of these is new:
  - The solution meets every constraint as returned, but an integer variable is off its integer within the integrality
    tolerance, and with the integer itself a constraint would be missed. Four generated models are known, all with
    `--no-presolve`; with presolve their answers are right. One answers 146.3471867 for the optimum 148.3490515: a
    variable comes back as 268432408.00000054, and at 268432408 a constraint with the coefficient 179 is missed by
    9.1e-5. The others answer 174.1635235 for 176.1655308, 244.6993965 for 249.7002251 and, with its integer
    variables shifted, 171.6535654 for 178.6557404. The status is now NUMERIC on all four (the check with rounded
    integer variables); the objective is still the wrong one.
  - The randomized tests call an answer right when popso's solves with and without presolve agree on it. Of 60 such
    answers on these models that were compared with the exact optimum, 3 were wrong by 1 to 2: both solves agreed on an
    objective that no solution reaches. These three are now NUMERIC, because their solutions miss a constraint. How
    many wrong answers of this kind miss none is not known.

Variables in tiny units:
- **A variable in a tiny unit, with coefficients near 1e-17 beside values near 1e17, can be lost, and popso answers
  OPTIMAL with a wrong objective at default settings** (every release back to v0.5.0). **The same models in ordinary
  units are answered right: rescale the variable.**
  - Continuous variables (coefficients and cost of about 2^-34 to 2^-56, a range of 2^34 or more): 259 of 10000 random
    models built for this are wrong, one of them -6.25 for -10.75, and 203 NUMERIC. `MILP_FIXED_LP_SAFE=1` makes 251 of
    the 259 NUMERIC.
  - Integer variables with no coefficient above about 2^-36: 53 of 1018 are wrong, most of them INFEASIBLE; 26 more are
    answered OPTIMAL although they are unbounded. v0.7.1, the oldest release tried, does the same.
  - A cut built from such a coefficient can remove the optimum: a model with one constraint and 4 variables answers -35
    for the optimum -35.5 (v0.5.0 on).
  - Models with indicator constraints: three scheduling models are right with their variables in units of 2^-20 and
    2^-30 and wrong in units of 2^-45 (390 for 383, 1316 for 1239, INFEASIBLE for 1570). A model with SOS sets ends
    NUMERIC or at its time limit there.

Gaps and bounds:
- With `--gap 0` or `--gap 1e-9` popso can answer OPTIMAL with a solution that is worse than the optimum by less than 1e-6
  of it, where several solutions have nearly the same objective: 50 of 10000 random models with such near ties over all
  settings tried, 7 of them with no other setting changed. The status is OPTIMAL since v0.17.1 and was NUMERIC before.
  None was found at the default gap.
- With `--gap 0` in deterministic mode the answer can be worse than the optimum by more than the tolerance (since v0.7.1
  at least): a model answers 3.930009004 for 3.928860933, 3e-4 too high, and 21 of 1500 random models built for it, about
  one in 70, are worse than they should be. popso prints a warning that the gap reached is above the requested one. Not
  seen at the default gap or in the default mode. The cure is in work.
- Without presolve the reported bound can lie slightly beyond the optimum while the solution is right: -8.5 where the
  optimum is -8.500045776. Six random models are known; in the default mode about half of their runs show it.
- An integer variable can be returned within the integer tolerance of its value but not on it (87.00000095), with a cost
  so large that the reported objective is better than the optimum by more than 1e-6 (here by 2.7e-6: -0.4752458961 for
  -0.4752431813, with and without presolve, in v0.17.7 too). The integers are the right ones, and with that variable
  rounded the same solution has the exact optimum.
- With `--no-presolve` one generated model, rescaled, answers -42.9218398 for the optimum -42.9262985; v0.17.7 gives the
  same answer, and with presolve it is right. The other models that the randomized tests are known to answer wrongly are
  listed in `tests/data/fuzz_known_wrong.txt`.

Kept from v0.17.7's list:
- On a constructed model with a constraint side near 2e9, presolve drops a side it should keep. The solver notices that
  the presolved answer misses the model and solves again without presolve: the answer is right, at the cost of a second
  solve (since v0.17.5; `MILP_REDUNDANT_ABS=1` avoids it).
- One unexplained crash (segmentation fault) of v0.17.5 on a large model of the MIPLIB 2017 benchmark set (neos-848589,
  Linux x86-64, 4 threads), in 39 runs. It has not been reproduced and its cause is not known; it is not the crash fixed
  in this release. If popso crashes for you, `MILP_CRASH_TRACE=1` makes it write where.
- A single-threaded solve can still run to its limit on some models with nearly parallel constraints, through
  v0.17.2's propagation fix (`MILP_PROP_ROBUST`), as v0.17.3 said.
- An answer can miss the optimum by an amount at the tolerance's scale: one generated model answers -0.1383747 for
  the exact optimum -0.138368.
- In deterministic mode, the reported bound of one generated model is lowered below its answer (-0.1091026 for
  -0.1090008; the default mode reports -0.10902). The answer is right within the tolerance (the exact optimum is
  -0.1089957).
- v0.17.1's other known issues stay, as v0.17.5 listed them: a single-threaded solve that runs to its time limit
  without finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut
  tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), NUMERIC endings, the LP's range
  of a variable bounded only by several constraints, nonconvex quadratic models without bounds, and answers that differ
  between platforms.

**Changes in this release:**

- **Fixed: a crash (segmentation fault) on small models with a convex quadratic objective** (since v0.7.0, default
  settings, with and without presolve). When every squared variable is an integer, or takes integer values because of
  a constraint, popso solves the model as a MILP, and first solves its continuous relaxation. If each squared variable
  stood alone in an equality constraint with an integer right-hand side (`min x^2` with a constraint `x = 3`), the
  relaxation was sent the same way again, without end. Models with quadratic constraints reach this too once those
  constraints leave one variable (since v0.10.2): 2 of 1200 small random nonconvex models crashed. The
  relaxation is now always solved as a continuous quadratic program, and so is every model without an integer
  variable. Answers of models that did not crash are unchanged.

- **A correction to the root-time figures of v0.17.3: on twelve seeds that no job had used, the change measures 0.978,
  and 0.991 corrected.** The 0.980 on the 240 models and the 0.969 on three seeds of 102 models were partly measured
  on pairs the screen had already timed (204 of the 480 pairs of the 240-model confirmation). On the 102-model set
  with twelve unused seeds (31 to 42, 833 pairs), the time with the change on over off is 0.978 (0.961 to 0.995); with
  the drift of the models it does not touch taken out (z 2.11), 0.991 (0.978 to 1.001). 782 runs are solved against
  777, and none answers wrong. The notes of released versions are not rewritten.

- **Progress tool: the pooled left B/A is also printed without the largest 5% of models**, and its docstring holds the
  measured noise floor (T-0711: identical programs across two jobs move 9.5% of the pairs at the limit).

- **OPTIMAL with the requested gap left open now says so.** After the search has closed its gap, popso cleans the
  solution up in the model as read, which can move the objective while the bound stays: binkar10_1 at `--gap 1e-6`
  ends with a gap of 9.6e-6. Such a solve now prints `WARNING: the gap reached is ...`, and the `Gap:` line adds the gap
  reached, as in `Gap: 0.0010% (9.645e-06, above the requested 1e-06)`. New: `popso_get_gap_open` in the C interface,
  `Result.gap_open` in Python, `gap_open` in the `--profile` file. Status, answer and search are unchanged.

- **A solution is checked against the model without rounding error, and one that fails because of its very large
  numbers is no longer called OPTIMAL** (`MILP_ANSWER_EXACT=3`, now the default). popso's feasibility tolerance is
  1e-6. Where a constraint has a term (coefficient times value) of 2^34, about 1.7e10, or more, half a rounding step of
  that term is above 1e-6: a sum in double precision cannot tell whether the constraint is met, and it hid misses of
  1.1e-6 and more. Now the solution that a solve returns is checked at its very end against the model as read, with
  sums computed error-free (as if in twice the precision of a double). If it misses a constraint that has a term of
  2^34 or more (or a bound of a variable whose value is that large) by more than 1e-6, the status is **NUMERIC**
  instead of OPTIMAL (or of a time, node, memory or iteration limit). The solution and its objective are returned as
  before: NUMERIC with a solution means that the objective may be right, but this solution does not meet the model to
  1e-6. NUMERIC is the command line's word; the C and Python interfaces call the status `NUMERICAL_ERROR`. Any other
  miss above 1e-6 gives a warning, and the status stays.
  - What you see: every solve prints a line `Exact check of the returned point` with its counts, and a solution that
    misses adds a warning such as
    `WARNING: the returned point misses 1 row by more than 1e-6 in exact arithmetic (MILP_ANSWER_EXACT): worst r12 by
    5.722e-06, by 0 in double arithmetic, largest term 6.32e+11; 1 of them with a term of 2^34 or more` (on one line).
  - The check is made twice, the second time with the solution's integer variables rounded to the nearest integer
    (`MILP_ANSWER_EXACT_ROUND=1`, now the default). popso accepts an integer variable within a small tolerance of an
    integer, and a constraint with very large coefficients can be met only through that distance. The status follows
    the worse of the two checks. A miss that only the rounded solution has gives a warning of its own (`WARNING: with
    its integer columns rounded the returned point misses ...`). The count line says how many integer variables are
    more than 1e-9 off an integer, by how much at most, and what the rounded solution misses. The solution returned is
    not rounded.
  - To change it: `MILP_ANSWER_EXACT=0` turns the check off (the old behaviour), `1` only warns, and `2` answers
    NUMERIC for every miss above 1e-6, whatever the terms. `MILP_ANSWER_EXACT_ROUND=0` leaves out the second check.
  - Which models: those with coefficients, bounds or solution values so large that their products reach 1e10. None of
    the 240 models of the MIPLIB 2017 benchmark set returns a solution that misses. The search is the same on every
    model, only the status can differ. Four generated models known to be answered below the optimum at default settings
    (since v0.16.0 at least) now say NUMERIC with that objective: 138.2561049 for the optimum 144.2587983, by a
    solution that misses a constraint by 1.1e-6 on terms up to 5e10; -78.2562935 for -73.2562935 (2.9e-6 on terms up
    to 4e10); -27.7372260 for -19.1435081 (0.001 on terms up to 8e13); and -16.5349190 for an optimum of -12.1838462
    or higher (0.004 on terms up to 6e13).
  - What it catches: not every wrong answer. In the randomized tests of this change, 11 seeds of 12000 models each
    that are built to have such numbers and nearly parallel constraints, 12 models are answered wrongly with
    `--no-presolve`, as generated or in the rescaled and shifted form that the tests also solve (22 wrong answers in
    all). 19 of the 22 are now NUMERIC, 5 of them only by the check with rounded integer variables; 3 are still OPTIMAL.
  - The price: on the same kind of models about 12% of the answers whose objective agrees between popso's own solves
    are NUMERIC too (8284 of about 70000). In 63% of those the returned integer values by themselves break a constraint
    by more than 1e-6, so no correction of the other variables could save the solution. The check with rounded integer
    variables adds few: 8 such answers on nine seeds, where the first check alone ends about 12540. Smaller numbers in
    the model (another unit for the variable or the constraint) avoid this.
  - Not checked: models with a quadratic objective or quadratic rows, indicator constraints and SOS sets. An integer
    variable within the tolerance of an integer gives no warning by itself; only what rounding it breaks does.
- **Fixed: a solve that never ended because a linear program repeated the same steps for ever** (since v0.16.0 at
  least; default settings; `MILP_PRIMAL_CYCLE_EXIT=0` restores the old behaviour). On a generated model with 6
  constraints and 11 variables (nearly parallel constraints, terms above 1e9) the primal simplex method cycled in the
  first linear program of the root's cut rounds, so popso ran to any time limit without proving an answer (v0.7.1 to
  v0.15.0 answer INFEASIBLE there, which is wrong). Such a linear program is now given up and the search goes on
  without it: the optimum 125.3641349 is proven in about a second. The log counts the linear programs ended this way.
  None occurs on the 240 models of the MIPLIB 2017 benchmark set, whose searches are unchanged.
- Opt-in switch, off by default: `MILP_HOLDS_EXACT=1` measures without rounding error also where a solution of the
  presolved model is checked against the original constraints, and refuses it beyond the feasibility tolerance of
  1e-6. A refused solution is handled as one the old check refuses: the search goes on, or popso solves again without
  presolve. The log counts the refusals. With it the first two of the four generated models above are answered OPTIMAL
  with the right objective; the other two stay as they are. Solves with `--no-presolve` are unchanged. Known costs:
  the solve without presolve does not measure its solutions this way and can take the refused one again (the new check
  above then ends it NUMERIC), and it can find no solution at all. One generated model whose optimum popso returns at
  once, by a solution that misses a constraint by 0.003 (so NUMERIC now), runs to its time limit with the switch and
  returns nothing.
- Opt-in switch, off by default: `MILP_HOLDS_EXACT=2` refuses the same solutions as `MILP_HOLDS_EXACT=1` (above) but
  does not lose them. The solve without presolve that follows a refusal is bounded, and if it does not prove an
  optimum whose solution holds every constraint, popso returns the refused solution with the status NUMERIC. The
  generated model that returns nothing with the value 1 ends in about a second with its solution (-17.2562254). The
  log says how each such solve ended.
- Opt-in switch, off by default: `MILP_LP_RAY_VERIFY=1` judges every "unbounded" of a linear program on the model's own
  numbers before it is believed. The direction of unbounded improvement is computed again to twice the working
  precision and must keep every constraint and bound and improve the objective, from a point that is feasible. Where it
  does not, the linear program is solved once more without its internal row scaling; if that claims a direction that
  fails too, the answer is NUMERIC, never UNBOUNDED. On the bounded models answered UNBOUNDED in the known issues above
  it gives the optimum; on 34 small random ones of that kind (45 runs, with and without presolve) it gave the optimum in
  22 runs and NUMERIC in 23. The log counts the directions judged, refused and solved again, over every linear program
  of the solve.
- Opt-in value, off by default: `MILP_ANSWER_EXACT=4` answers NUMERIC also where the solution misses a constraint
  without a term of 2^34 by clearly more than rounding explains: by more than 1e-6 plus 4 rounding steps (units in the
  last place) of the constraint's largest term, or a bound by more than 1e-6 plus 4 steps of the variable's value. In a
  constraint with many products below 2^34 the rounding of each one can add up: a model with 12 products of 1.07e10,
  each rounded down by 8.9e-7, has the optimum 1 and is answered 0, OPTIMAL by default with only the warning, NUMERIC
  with this value. The solution and its objective are kept, and the warning names the constraint.
- Opt-in switch, off by default: `MILP_PARALLEL_EQ=1` makes presolve allow for the rounding error of an equation when it
  merges the equation into a constraint with proportional coefficients. It is the cure for the known issue on such
  constraints above. The log counts the pairs of constraints where it changed something.
- Opt-in switch, off by default: `MILP_FORCING_EXACT=1` makes presolve allow for rounding error before it decides that a
  constraint can be met in one way only and fixes all its variables. Where the slack that the rounding hid leaves a
  variable visible room, the constraint stays. It cures the wrong answers of the known issue above about a constraint
  with a very large right-hand side and a very small coefficient. The log counts the constraints decided otherwise. What
  it costs in time is not measured yet.
- Opt-in switch, off by default: `MILP_ROW_INFEAS_ABS=1` makes presolve report a constraint as infeasible when the
  variables' bounds miss it by more than the feasibility tolerance of 1e-6 and the original model, with that tolerance
  allowed on every constraint and bound, proves it. By default presolve lets a miss of up to 1e-6 of the right-hand side
  pass: at a right-hand side of 6.3e6, a miss of 5. The answer was right all the same on every model tried, because the
  solution is checked against the original model and a failed check starts a second solve without presolve. With the
  switch that second solve is mostly not needed. The log counts the constraints.
- Opt-in switch, off by default: `MILP_FINAL_POLISH_WORK=0.01` bounds the work of the final clean-up of the solution
  in a deterministic search with `--work-limit`. That clean-up solves one linear program after the search and had no
  work limit: buildingenergy (2 threads, `--work-limit 2e11`) ended at 1.39 times its limit through it. With the
  switch it stops at the work limit or, if that is later, after the given share of it (here 1%), and a stopped
  clean-up returns the solution as the search found it. Runs without `--work-limit` are unchanged.
- Opt-in switch, off by default: `MILP_SB_ABS_BOUND=1` gives the two subproblems of a branching the bounds that strong
  branching computed for them. Without it each bound is rebuilt as the parent's objective plus the gain, and where the
  parent's objective is very large the rounding of that sum can lift the bound above the subproblem's optimum, which is
  then cut off (the known issue above about the objective of the root's linear program). The log counts the subproblems
  whose two bounds differ.
- Opt-in switch, off by default: `MILP_DOM_CARRY=1` makes presolve's dominated-variable step allow for the rounding
  error of a constraint before it fixes a variable or lowers its upper bound, and leave the variable alone where that
  error could change the decision. It cures the wrong answers of the known issue above about presolve fixing an integer
  variable at the wrong value. The log counts the variables decided otherwise.
- Opt-in switch, off by default: `MILP_SINGLETON_OUT=1` makes presolve round a bound that it takes from a constraint with
  a single variable outward, so that the bound is never tighter than the exact one. It cures the wrong answers of the
  known issue above about such a bound. On the random models built for it 310 right answers become NUMERIC, because their
  solution misses a constraint with very large terms in exact arithmetic, and 104 go the other way.
- Opt-in switch, off by default: `MILP_LP_DUAL_FLOOR_REL=1` makes the simplex method judge whether a reduced cost is
  rounding noise by the size of the numbers it was computed from, not by a fixed limit of 1e-13. A variable with a tiny
  cost is then no longer left where it is. What it cures, and two answers it makes worse, are in the known issue above on
  small models whose numbers differ widely. What it costs in time is not measured yet.
- Opt-in switch, off by default: `MILP_FIXED_LP_SAFE=1` closes a subproblem in which every integer variable is fixed only
  when a bound that is safe against rounding proves it; otherwise the answer is NUMERIC. It finds no better solution, but
  a wrong OPTIMAL of this kind ends NUMERIC. The known issue above has its figures.
- The search no longer answers OPTIMAL with a solution that contradicts what the search itself proved: a root LP
  proven infeasible (often only within the feasibility tolerance), or a bound for the whole problem that the solution
  beats by more than the gap tolerance plus 1e-5 of the objective's magnitude (this part needs
  `MILP_INC_BELOW_BOUND`, on by default). `MILP_ROOT_CONTRADICT=0` gives the old behaviour. The solver then looks
  for a direction of unbounded improvement from that solution (the moves between its solutions, then the root LP
  solved again from the solution); a direction proven against the model's rows and bounds gives UNBOUNDED with the
  solution, otherwise the answer is NUMERIC with the solution and no bound. Such a solution meets the rows only within
  the 1e-6 tolerance, so UNBOUNDED is the answer for the model with that tolerance, as the OPTIMAL before was; the
  exact model is infeasible. On 282 randomized models of this kind (unbounded before scaling) that were answered
  OPTIMAL, all 282 now answer UNBOUNDED in every mode. Three randomized models that were answered with a wrong OPTIMAL
  (a solution about 2 beyond the bound the search proved, its equation row of 1e14-sized terms missed by less than
  one rounding step) now answer NUMERIC with that solution. Every solve now prints a line `Incumbents against a
  proven verdict` that counts such solutions.

## v0.17.7 — 2026-12-17

Four changes of behaviour and a diagnostic: the root's cut rounds stop as soon as the gap is closed, presolve decides
by an error bound which variables it may substitute out, a deterministic run with `--work-limit` stops close to its
limit (two changes), and popso can write a report when it crashes. This release cures no wrong answer, and none is
known to be new in it. Who has v0.17.6 need not upgrade for correctness; for v0.17.2 to v0.17.5, what v0.17.6 says
below still holds.

**Speed.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads, a gap of 1e-6, on Linux
x86-64), the time against v0.17.6 is 1.009 [0.992, 1.030] (90% interval: no significant difference), and 281 of 720
runs are solved against 280, with no wrong answer. **That run was made before the cut rounds' change
(`MILP_CUTLOOP_FRESH=1`) became the default**; that change was timed by itself on the seven models it acts on, and its
entry below has the numbers. Lost are neos-911970 on seeds 2 and 3, supportcase33 on seeds 1 and 3 and
neos-3216931-puriri on seed 3; gained net12 on seeds 2 and 3, glass4 and tbfp-network on seed 3,
neos-4722843-widden on seed 1 and supportcase40 on seed 2. neos-911970 was run again on twelve more seeds: the
same build solves it on 5, v0.17.6 on 6. Slower by name in the three seeds, and not run again: neos-1171737 takes
1.46 times as long, neos-2978193-inde 1.42, netdiversion 1.34, ns1208400 1.33, nu25-pr12 1.31 and neos-3216931-puriri
1.30. Faster: traininstance6 takes 0.46 of the time (presolve's change; 0.74 over the twelve seeds of its entry
below), neos-3381206-awhea 0.54, glass4 0.59 and neos-4738912-atrato 0.67. Three seeds do not prove a
difference on a single model.

With all the changes in place: on a set of 63 models of ordinary size (three seeds, 120 s, 4 threads, macOS on Apple
silicon) the time is 0.979 [0.933, 1.022], also no significant difference, with 186 of 189 runs solved by both and no
wrong answer; rocI-4-11's answer in one run is -6020303 against the reference -6020203, within the feasibility
tolerance. In deterministic runs of the 240 models (2 threads, 600 s, work limit 2e11) the same 94 are solved and none
answers wrong. The runs that end more than 5% past the work limit go from 40 to 2: buildingenergy, at 1.386 times the
limit, and neos-5093327-huahum, at 1.063.

**Known issues**, all on constructed models with very large numbers unless said otherwise:
- **A correction: three answers that the notes of v0.17.2, v0.17.3 and v0.17.5 list as wrong are right.** With the Local
  MIP heuristic off (`MILP_LMIP=0`) and `--no-presolve`, three generated models answer -4, -2 and -7.8038, and the notes
  gave -9, -6 and -11.0000005 as their optima. Those were the values of the solutions the models were generated around.
  In exact arithmetic these solutions miss a constraint, by 3e-11 to 4e-10, and popso's three answers are the exact
  optima. popso's feasibility tolerance of 1e-6 admits such points, so at default settings it finds them and
  still answers -9, -6 and -11.0000005: on these models the answer depends on the settings, within the tolerance.
- On a constructed model with a constraint side near 2e9, presolve drops a side it should keep. The solver notices that
  the presolved answer misses the model and solves again without presolve: the answer is right, at the cost of a second
  solve (since v0.17.5; `MILP_REDUNDANT_ABS=1` avoids it).
- One unexplained crash (segmentation fault) of v0.17.5 on a large model of the MIPLIB 2017 benchmark set (neos-848589,
  Linux x86-64, 4 threads), in 39 runs. It has not been reproduced and its cause is not known. No run crashed in the
  timed comparison above. If popso crashes for you, `MILP_CRASH_TRACE=1` (below) makes it write where.
- With `--no-presolve`, a generated model with nearly parallel constraints answers 244.699 for the optimum 249.700
  (since v0.11.0 at least; right with presolve): the solution's rounded point misses a constraint with terms above
  3e10 by 2.8e-5, which the rounding allowance for terms of that size accepts.
- A single-threaded solve can still run to its limit on some models with nearly parallel constraints, through
  v0.17.2's propagation fix (`MILP_PROP_ROBUST`), as v0.17.3 said.
- An answer can miss the optimum by an amount at the tolerance's scale: one generated model answers -0.1383747 for
  the exact optimum -0.138368 (earlier notes gave -0.1383594, which is not the exact optimum either).
- In deterministic mode, the reported bound of one generated model is lowered below its answer (-0.1091026 for
  -0.1090008; the default mode reports -0.10902). The answer is right within the tolerance (the exact optimum is
  -0.1089957).
- v0.17.1's other known issues stay, as v0.17.5 listed them: a single-threaded solve that runs to its time limit
  without finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut
  tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), NUMERIC endings, the LP's range
  of a variable bounded only by several constraints, nonconvex quadratic models without bounds, and answers that differ
  between platforms.

**Changes in this release:**

- **The root's cut rounds stop again as soon as the gap is closed** (default `MILP_CUTLOOP_FRESH=1`; `=0` restores the
  old rounds). Since v0.17.2 the rounds stop only when a bound that is safe against rounding closes the gap as well.
  After a round had removed constraints that no longer mattered, the data for that bound was missing, and the
  rounds went on although nothing was left to gain. The solver now recomputes the data first. On the 240 models of the
  MIPLIB 2017 benchmark set this acts on seven (one seed, 120 s). Timed on those seven (12 seeds, 4 threads):
  comp07-2idx takes 0.70 of the time (9.0 s to 6.0 s, faster on every seed), piperout-08 0.92 and sp150x300d 0.97;
  the other four are between 0.98 and 1.00. Every run was solved, and none answered wrong.
- **Every search caps one node LP's work, so a deterministic search with `--work-limit` no longer runs far past its
  limit on one long node LP** (defaults `MILP_NODE_LP_CAP=1` and `MILP_FARKAS_RETRY_CAP=1`). The search tested the
  work limit only between rounds, and a single node LP had no limit but the clock: some models ended far past the limit
  (2 threads, `--work-limit 2e11`: satellites2-60-fs at 7.9 times the limit, satellites2-40 at 5.5,
  neos-3555904-turama at 3.4 and momentum1 at 1.9; now at 1.00 to 1.03). In every search, default mode included, each
  node LP now stops at the root LP's work (at least 5e9 units), and under `--work-limit` also at its share of the
  work left, whichever comes first; a node whose LP stopped goes back to the queue once and is then branched without
  its LP, so no part of the tree is lost. The retry of an unverified infeasibility proof and the primal loop after
  dual phase 1 get an iteration cap as well. Searches whose LPs stay under the caps are unchanged. `=0` restores
  either. A node LP whose infeasibility proof holds only within the tolerance, and whose widened re-solve stops at
  the cap, now stops at the cap too: before, it was taken as infeasible and the node was closed (a wrong answer in a
  search fuzz run with the cap forced to its minimum). Under `--work-limit` the re-solve of a point below the proven
  bound (`MILP_INC_BELOW_BOUND`) stops at the work left as well, and a point whose re-solve stopped there is refused
  and its node branched: taken, it lowered the bound to a wrong answer (a #3871 reproducer at some work limits).
- **The root heuristics of a deterministic search with `--work-limit` share the work left** (default
  `MILP_ROOT_LANE_SPLIT=1`). They run on several threads, and each thread could use all the work left, so a root that
  reached the limit there ended up to as many times past it as there were threads. Each thread now gets an equal share.
  `=0` restores the old budget. Runs without `--work-limit` are unchanged.
- **Added: a crash report (diagnostic, off).** With `MILP_CRASH_TRACE=1`, popso on Linux and macOS writes the
  signal, the fault address, the crashing thread's stack bounds (naming a stack overflow) and its backtrace to
  stderr when it dies of SIGSEGV, SIGBUS, SIGFPE, SIGILL or SIGABRT, then ends as before.
- **Changed: presolve aggregates by an error bound instead of a fixed limit** (default settings; `MILP_AGG_PIVOT=1`
  restores the limit of 1000, `0` turns threshold pivoting off). Substituting a variable out of an equation is
  declined when a point that holds the equation only to 1e-9 would miss another constraint by more than the
  feasibility tolerance; an equation between integer variables with integer coefficients is accepted at any factor,
  since it carries no such miss. The limit of 1000 was the same bound fitted to four known cases; the derived form
  keeps their cure and lets through sound aggregations the limit declined. It acts in the presolve of the model and
  in a restart's presolve, not in the sub-MIPs'. On the 240 models of the MIPLIB 2017 benchmark set (deterministic
  runs, 2 threads, a work limit) 12 take another path: on 11 the presolved model changes, on drayage-25-23 a
  restart's; three of the 12 are solved either way, the other nine stop at a limit either way, and none answers
  wrong. Timed against the limit (120 s, 4 threads): traininstance6 takes 0.74 of the time (12 seeds),
  drayage-25-23 0.96 (60 seeds), neos-3083819-nubu 0.99 (24 seeds); s250r10 at 900 s is solved on 1 of 3 seeds
  instead of none; the other eight stop at 120 s in both settings on every seed timed.

## v0.17.6 — 2026-12-15

A patch release for one fault: v0.17.5 with a memory error fixed, and nothing else. **v0.17.2, v0.17.3, v0.17.4 and
v0.17.5 have the fault at default settings; upgrading from them is recommended.** No wrong answer is known from it.
It was found by our own test under a memory checker; no user reported it. v0.17.5's known issues, listed below, all
stay.

- **Fixed: a memory fault in the root's cut rounds at default settings** (v0.17.2 to v0.17.5). When a round of cuts
  had removed constraints that no longer mattered and the bound then reached the best known solution, the solver read
  and wrote past the end of a block of its memory. The process could crash, or continue with damaged memory. It
  could happen only on models whose objective takes whole-number steps (such as integer costs on integer variables),
  in the search itself or in the smaller searches of the heuristics. Older versions reach the fault only with a
  setting that is off by default: v0.17.1 with `MILP_SAFE_OBJINT=1` or `MILP_CUTLOOP_RCFIX=1`, v0.7.0 to v0.17.0 with
  `MILP_CUTLOOP_RCFIX=1`. The check now uses no data of the old constraints, and the cut rounds go on. There is no
  switch.

**Cost.** Where the old check happened to end the cut rounds, the root may do a few more: of six models that reach the
fault, one did (sp150x300d, 0.038 s instead of 0.020 s on one seed, about 5 ms more on two others). This release was
not timed on the benchmark sets.

## v0.17.5 — 2026-12-14

A release of correctness fixes. It cures three wrong answers at default settings, all found by our own randomized
tests on generated models (no user reported any of them): on macOS on Apple silicon, a model that has a solution was
answered INFEASIBLE at 1 thread (new in v0.17.1); after a restart of the search, a worse solution was returned as
optimal (7 for the optimum 4, with `--gap 0` in deterministic mode and at 4 threads; new in v0.17.1); and an
unbounded model was answered OPTIMAL in deterministic mode (every release since v0.7.1). It cures an equally old
fault of presolve: where the terms of a constraint, or the bounds of two merged columns, nearly cancel, rounding
could cut off the optimum (10.99999886 for 0.99999862864 on macOS on Apple silicon, every release since v0.7.1; 9.99
for -2.7e-8, since v0.5.0), found by generated models directed at it. It also cures v0.17.3's known issue about the
simplex method's range repair (-7.3479 for -7.3748 at default settings), and a solution feasible only within the
tolerance can no longer lower the proven bound below the optimum. The entries below give each with its numbers. One
change is for speed: the root spends less time on cut rounds and heuristics that have stopped paying. On the MIPLIB
2017 benchmark set no run of either version answers wrong. Upgrading is recommended.

**Cost.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads, a gap of 1e-6, on Linux
x86-64), the time against v0.17.4 is 0.993 [0.984, 1.003] (90% interval: no significant difference), and 281 of 720
runs are solved against 284, with no wrong answer: lost are net12 on seed 1, supportcase40 and tbfp-network on seed
2, and neos-3216931-puriri, neos-4722843-widden, ran14x18-disj-8 and supportcase33 on seed 3; gained glass4 and
mas74 on seed 1, net12 on seed 2 and neos-1171737 on seed 3. No model is lost on more than one seed, each lost run
was solved by v0.17.4 at 61 to 104 s of the 120, and on its other seeds each lost model is solved by this release as
often as by v0.17.4 (net12 more often), so the difference is within chance. Slower by name in those runs: roll3000
takes 1.47 times as long, nu25-pr12 1.43, graph20-20-1rand 1.30 and tbfp-network 1.26. One run of that set crashed
(see the known issues). On a set of 63 models of ordinary size (three seeds, 120 s, 4 threads, macOS on Apple
silicon) the time is 0.993 [0.962, 1.026], with 184 of 189 runs solved against 186 (lost neos-911970 and neos-960392
on seed 1 and rocI-4-11 on seed 2, gained rocI-4-11 on seed 0), no wrong answer; rocI-4-11's answer is -6020303
against the reference -6020203 in two runs of this release and one of v0.17.4, within the feasibility tolerance. In
deterministic runs of the 240 models (2 threads, 600 s, work limit 2e11), 94 are solved against 92 (roll3000 and
snp-02-004-104 gained, none lost), and none answers wrong. Costs of single changes, measured with each: rocI-4-11,
which the old setting solved close to the work limit in deterministic mode, is no longer solved there
(`MILP_SIDE_NEAREST`); mik-250-20-75-4 takes 1.03 times as long over 36 seeds (`MILP_DUALBD_ERR` with
`MILP_PARCOL_ROUND`); one generated model of the randomized tests that v0.17.4 answers right now ends NUMERIC, and
is answered right with `MILP_NUMERIC_RESOLVE=1` (`MILP_SIDE_NEAREST`); the root-time change alone, on two seeds of
the 240 models, took 0.980 times as long and solved 191 runs instead of 193, and on three seeds of 102 models 0.969
times as long (its entry has the details).

**Known issues**, all on models with very large numbers unless said otherwise:
- On a constructed model with a constraint side near 2e9, presolve drops a side it should keep (it takes the side
  as redundant within 1e-9 of its size). The solver notices that the presolved answer misses the model and solves
  again without presolve: the answer is right, at the cost of a second solve. New in this release on that model
  (the presolve bounds fix leads presolve onto the old step); `MILP_REDUNDANT_ABS=1` avoids it.
- One unexplained crash (segmentation fault) in 39 runs of one large model of the MIPLIB 2017 benchmark set
  (neos-848589) on Linux x86-64 at 4 threads, about 9 s after its root linear program. It was not seen again in the
  36 runs made to reproduce it (with the address sanitizer and under a debugger among them). It is under
  investigation.
- With the Local MIP heuristic off (`MILP_LMIP=0`) and `--no-presolve`, three generated models answer -4 for -9, -2
  for -6 and -7.8038 for -11.0000005 (since v0.7.1 at least; right at default settings): a node's linear program is
  closed on a proof of infeasibility that holds only within the tolerance. `MILP_FARKAS_TOL_VERIFY=1` cures the first
  two, and with `MILP_FARKAS_FREE_TOL=1` the third (both off by default).
- With `--no-presolve`, a generated model with nearly parallel constraints answers 244.699 for the optimum 249.700
  (since v0.11.0 at least; right with presolve): the solution's rounded point misses a constraint with terms above
  3e10 by 2.8e-5, which the rounding allowance for terms of that size accepts.
- A single-threaded solve can still run to its limit on some models with nearly parallel constraints, through
  v0.17.2's propagation fix (`MILP_PROP_ROBUST`), as v0.17.3 said.
- v0.17.1's other known issues stay, as v0.17.3 listed them: a single-threaded solve that runs to its time limit
  without finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut
  tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), an answer that misses the
  optimum by an amount at the tolerance's scale (-0.1383747 for -0.1383594 on one generated model), a right answer
  whose reported bound is lowered below it (-0.1091026 for -0.1090008, now in deterministic mode only: the default
  mode reports -0.10902), NUMERIC endings, the LP's range of a variable bounded only by several constraints,
  nonconvex quadratic models without bounds, and answers that differ between platforms.

**Changes in this release:**

- **Fixed: on macOS on Apple silicon, a generated model with nearly parallel constraints was answered INFEASIBLE at 1
  thread, although it has a solution** (since v0.17.1; default settings; `MILP_SIDE_NEAREST=0` restores the old
  behaviour). When presolve substitutes a variable out of a constraint, the constraint's new side is now the number
  nearest its exact value (one rounding instead of two), and a side that would end up tighter than exact is moved out
  to the exact value. The model (optimum -117.931211754) is answered right at 1 and 4 threads, deterministic or not,
  on macOS on Apple silicon and on x86-64; it was right with `--no-presolve`, at 4 threads, and on x86-64 before.
  This closes the known issue of v0.17.3 and v0.17.4 about it. On the 240 models of the MIPLIB 2017 benchmark set
  (deterministic runs, 2 threads, a work limit), presolve gives a different model for 9, and a side is stored
  differently somewhere in the solve (in presolve, or in the presolves of sub-problems and restarts) on 45; 94 models
  are solved instead of 95, and none answers wrong. The one lost is rocI-4-11, which the old setting solved close to
  the work limit (at 1.71e11 of 2e11); on six further seeds neither setting solves it and the new one ends with as
  good a solution or a better one on each, so that loss is within chance. Two models solved by both take another path
  (istanbul-no-cutoff, roll3000). In the randomized presolve tests (29 tests, 12000 cases on each of four seeds), no
  case answers wrong that did not before; one generated model that was answered right now gets no answer (NUMERIC: the
  linear program's numbers are too poor to trust), and is answered right with `MILP_NUMERIC_RESOLVE=1`. Times were
  not compared.

- **Fixed: after a restart of the search the solution found before it could be dropped for a worse one**
  (default settings; `MILP_RESTART_KEEP_INC=0` restores the old behaviour). When the root (or the tree) is restarted
  with a solution in hand, the restarted search is told that solution's value and looks only for better ones; its
  smaller model need not hold that solution itself, and it could end with a worse one of its own and return it as
  optimal. The better of the two is now returned. This closes v0.17.4's known issue: a generated model with very
  large numbers answered 7 for the optimum 4 with `--gap 0` in deterministic mode (at 1 and 4 threads) and with 4
  threads in the default mode, since v0.17.1; it now answers 4. The search itself is unchanged. On the 240 models of
  the MIPLIB 2017 benchmark set (deterministic runs, 2 threads, a work limit) the earlier solution is kept on three
  (neos-4532248-waihi, swath3, uccase12), where the two values differ only in the eleventh digit.

- **Fixed: an unbounded model could be answered OPTIMAL when a variable without a bound on its improving side had
  only tiny coefficients** (default settings; `MILP_LP_OPEN_RAY=0` restores the old behaviour). This closes the
  known issue of v0.17.2, v0.17.3 and v0.17.4 about an unbounded generated model. The simplex method reads a reduced
  cost against the dual tolerance unscaled, so a variable whose entries are about 0.005 kept an improving reduced
  cost of 8.5e-8 inside the tolerance, and the linear program was called optimal. An optimal solve now looks again at
  such variables (at most 3, measured on the column scaled to entries near 1), follows each one's direction with the
  current factorization, and answers UNBOUNDED only when the direction is proven, in exact arithmetic, to keep every
  constraint and bound and to improve the objective; otherwise the answer stands. The generated model was answered
  OPTIMAL in deterministic mode and by its linear program alone in every mode (every release since v0.7.1); it is
  answered UNBOUNDED now, in the default and the deterministic mode, at 1 and 4 threads, with presolve and without,
  and as a linear program alone. Of 1428 unbounded generated models of the randomized tests, it is the only answer
  that moves. On the 240 models of the MIPLIB 2017 benchmark set (deterministic runs, 2 threads, a work limit;
  measured before this release's other changes to the default search, against `MILP_LP_OPEN_RAY=0`), every model
  that finishes takes the same path (the same nodes and simplex iterations) and none answers wrong: ten variables,
  all in one model, are looked at again over all 240, and refused.

- **Fixed: presolve could cut off the optimum of a model with continuous variables whose bounds nearly cancel, when
  it merged two parallel columns** (every release since v0.5.0; default settings; `MILP_PARCOL_ROUND=0` restores the
  old behaviour). Two continuous columns that differ only by a factor are merged into one, whose bounds are sums such
  as `lb1 + s lb2`. Where the two terms nearly cancel, the sum rounded to the nearest number could be tighter than the
  exact one and leave out the optimum: on a model such as `tests/data/regression/t0545_parcol845.mps` the answer was
  9.99 for the optimum -2.7e-8. The merged bounds are now widened by their rounding, and the solution is split back
  within both columns' bounds.

- **Fixed: presolve could cut off the optimum when it bounded a variable by a constraint whose terms nearly cancel**
  (every release since v0.7.1; default settings; `MILP_DUALBD_ERR=0` restores the old behaviour). A bound that
  presolve derives for a column from the activity of a constraint (dual bound strengthening) now keeps a margin of
  that activity's rounding error. Where the constraint's terms cancel (terms of 1.4e11 summing to 3e-5), the error
  exceeded the margin of 1e-6 and the bound cut every optimal point: a generated model was answered 10.99999886 for the
  optimum 0.99999862864 on macOS on Apple silicon.

  The two changes are measured together. On 6600 generated models of this kind (directed to make the bounds cancel),
  the default settings lost the optimum on 175 on macOS on Apple silicon and on 372 in a build without fused
  multiply-adds; they now lose it on none. The cost: on 12 and 21 of those models the answer is now the one
  `--no-presolve` already gave, a solution that misses a constraint by slightly more than 1e-6 and is accepted under
  the constraints' rounding allowance, below the optimum (a known issue of the solve without presolve). On the 240
  models of the MIPLIB 2017 benchmark set (deterministic runs, 2 threads, a work limit), presolve gives a different
  model for 8 (of the same size), the search takes another path (other node or LP iteration counts) on 11, one of
  them stopped by the time limit either way, and only the work differs on 6 more; as many models are solved as before
  (96), and none answers wrong. Six of those 17 are solved. Five of them take as long as before (timed on 12 seeds,
  120 s, 4 threads: 0.96 to 1.00 times the old time each, and mik-250-20-75-4 1.03 on 36 seeds); the sixth,
  snp-02-004-104, does not finish within 120 s either way.

- **Fixed: a linear program could stop at a point that is not optimal when a constraint unbounded on one side had a
  dual value of the wrong sign within the tolerance** (default settings; `MILP_LP_RATIO_RANGE=1` restores the
  behaviour of v0.17.2 and v0.17.3, `0` the one before v0.17.2's ratio-test fix). This closes v0.17.3's known issue
  about the simplex method's range repair. Since v0.17.2 the check of an optimal solve measures by the ratio test how
  far a variable unbounded on one side can still move; a constraint's slack (by how much the constraint is not tight)
  was still counted as able to move 1. The slacks are now measured too, within the same limit of 16 solves per check.
  A generated model of the scaled fuzz tests (two constraints after presolve) was answered with -7.3479 for the
  optimum -7.3748 (every release since v0.7.1 at least; right with `--no-presolve`): a slack whose move lets a
  variable rise by 7.5e5 at a cost of -7.2e-8 was counted by 1. It is answered right now, at 1 and 4 threads,
  deterministic or not, with presolve and without, on macOS on Apple silicon and on x86-64. On the 240 models of the
  MIPLIB 2017 benchmark set (deterministic runs, 2 threads, a work limit), a slack is measured in 12 solves and
  changes a range repair in one (supportcase42: 94 repairs instead of 33, in the same 466 nodes); the same 94 models
  are solved, none answers wrong, and each solved model takes the same path as before (the same nodes and simplex
  iterations) with at most 1.007 times the work (geometric mean 1.0001). A slack that is not measured still counts in
  the work, so 15 of the runs that stop at the work limit stop a little sooner (at most 0.2% fewer simplex
  iterations), with the same solution and, on two models, a bound weaker by at most 0.003%. Times were not compared.

- **Fixed: a solution feasible only within the tolerance could lower the proven bound below the optimum and be
  returned as optimal** (default settings; `MILP_INC_BELOW_BOUND=0` restores the old behaviour). A point from a
  heuristic, a node's linear program or the user's start that comes in below the bound the search has proven is now
  solved again over its integer values with a tolerance of 1e-9. If the loss is what its violations of the
  constraints explain, the re-solved point is taken instead and the bound stands; otherwise the bound is in doubt
  and the point is kept as before. No point is refused. This closes two of v0.17.3's known issues: the Local MIP
  heuristic's point that missed a constraint by 1.5e-6 after the root had proved the optimum (22.999994 for 23, in
  the solve of a generated model's presolved model inside the randomized tests) gives way to the optimum, and the
  generated model whose reported bound was lowered below its right answer (-0.1091026 for -0.1090008) reports
  -0.10902 in the default mode (in deterministic mode it stays at -0.10910, the local search's points coming in
  above the bound proven at the root). A model solved with `--no-presolve` answered 15.999997 for 16 (a
  local-search point 3e-6 below the bound); it now answers 16. With the propagation of v0.17.1
  (`MILP_PROP_ROBUST=0`), the generated model that answered -0.0056 for 0 with `--no-presolve` answers -2.2e-6, as
  it does at default settings since v0.17.2. On the 240 models of the MIPLIB 2017 benchmark set (deterministic runs,
  2 threads, a work limit), every model that is solved or stops at the work limit takes the same path as before
  (the same nodes, simplex iterations and work): the same 92 are solved, and none answers wrong.

- **Faster: the root no longer spends time on cut rounds and heuristics that have stopped paying, and a run ends
  when its search does** (default settings; `MILP_CHEAP_GAP=0 MILP_ROOT_DIVE_REL=0 MILP_ROOT_REPAIR_CAP=0
  MILP_ROOT_HEUR_RULE=0 MILP_LNS_END_STOP=0` restores the old behaviour, and each part can be switched off alone).
  Five changes, measured together:
  - once a solution is known, the cut loop's extra cheap rounds stop when their last 20 rounds closed less than 2%
    of the gap left (`MILP_CHEAP_GAP=0.02`; this acts mostly in sub-MIPs, which start with a cutoff: on app1-1
    their rounds closed 0.1 to 3% of the gap per 20 rounds, at about 60 ms a round);
  - each root dive's iteration budget is at most twice the initial root LP's iterations or 15000, whichever is
    larger (30000 for the vector-length dive); it was twice the whole root's, cut loop included, which after a long
    cut loop let the dives run for minutes in deterministic mode (`MILP_ROOT_DIVE_REL=2`,
    `MILP_ROOT_DIVE_MIN=15000`, `MILP_ROOT_DIVE_VL_MIN=30000`);
  - the re-solves that check a root heuristic's solution end within that heuristic's own time cap
    (`MILP_ROOT_REPAIR_CAP=1`; on dano3_5 they took about 16 s against the dives' cap of about 5 s);
  - with 4 threads or more, the root heuristics run beside the tree instead of before it, unless their solution is
    likely to lead the search or the tree would gain nothing: no solution yet, a restart within reach, a small gap
    or a stalled bound (`MILP_ROOT_HEUR_RULE=4`; on n5-3 they took 5.0 s of its 5.7 s root on every seed);
  - the tree's sub-MIPs and dives stop when the search ends instead of running to their own limits
    (`MILP_LNS_END_STOP=1`; snp-02-004-104 waited 6 to 15 s for them after its gap had closed, and now takes
    0.74 of its time).

  The last three act in the default (opportunistic) mode only. Over the 102 models of the screening set (120 s, 4
  threads) the time is 0.971 times as long on 12 seeds (90% interval 0.954 to 0.988), with 1151 runs solved instead
  of 1155 (the two models behind most of that, neos-3216931-puriri and supportcase33, solved 39 runs instead of 34
  on 24 further seeds), and 0.969 (0.941 to 0.998) on three further seeds, with 292 runs solved instead of 287; on
  the 240 models of the MIPLIB 2017 benchmark set, two seeds, 0.980 (0.967 to 0.992), with 191 runs solved instead
  of 193: five models lost one run each that the old defaults had solved at 80 to 103 s of the 120 (glass4,
  rocI-4-11, supportcase33, traininstance6, triptim1) and three gained one. On 12 further seeds of those five models
  alone the new defaults solve 36 runs against 32 (glass4 2 against 3, the four others as many or more), so that
  loss is within chance. Measured once more with this release's other changes in place (all but the bound guard,
  `MILP_INC_BELOW_BOUND`, above), on three further seeds of the 102 models: 0.986 (0.959 to 1.013), with 285 runs
  solved instead of 286. No answer is wrong in any of these runs.

## v0.17.4 — 2026-12-13

v0.17.4 is v0.17.3 with a build fix for Windows (MSVC). v0.17.3 was tagged but never published: its source does
not compile with MSVC. For users this release is the one that follows v0.17.2, and **everything listed under
v0.17.3 below is new in it**. The solver is v0.17.3's: only a local name changed.

- **Fixed: the source did not compile with MSVC** (Windows): a local constant had the name of a function, and MSVC
  took the function inside a lambda. The constant is renamed; nothing else changes.

**Known issues**, beyond v0.17.3's below: a generated model with very large numbers answers 7 for the optimum 4
when solved with `--gap 0 --deterministic` (at 1 and 4 threads; since v0.17.1; right at the default gap and in the
default mode): the root is restarted, and the restarted search returns its own solution and drops the better one
found before the restart. `MILP_MAX_RESTARTS=0` avoids it.

## v0.17.3 — 2026-12-13

Tagged, not published (it does not compile with MSVC); use v0.17.4.

A patch release. It gives back what v0.17.2 cost on constructed models with very large numbers and nearly parallel
constraints, and closes v0.17.2's known issue of a wrong answer with `MILP_FARKAS_TOL_MODEL` set to 0 or 1. In the
randomized tests on Linux x86-64 at a gap of 0, against v0.17.2, 3220 models that stopped at the node limit or
ended NUMERIC are now answered, and 7 that v0.17.2 answered no longer are (5 stop at the node limit and 2 end
NUMERIC; none is answered wrong); against v0.17.1, measured on the lattice step's own build, 3283 are gained and 56
lost. Of the 30 models that v0.17.2's release sampled from those it no longer answered (its known issue), v0.17.2
leaves 12 unfinished in 60 s at 1 thread and 2 at 4 threads on Linux x86-64 (11 of the 29 that v0.17.1 finishes at
1 thread); this release finishes all 30 at both thread counts. Of a second sample of 30, from the models v0.17.1
left at the node limit or NUMERIC in the randomized tests, it finishes all 30 at both (v0.17.2: 27 at 1 thread, 30
at 4). The model of v0.17.2's known issue (3 for the optimum 6) now answers 6 with `MILP_FARKAS_TOL_MODEL` unset, 0
and 1; it was right at default settings already. No model of the randomized tests that v0.17.2 answers right is
answered wrong, and of a stored collection of generated models with very large numbers, none moves between right,
within the tolerance and wrong (deterministic runs, macOS on Apple silicon). On the MIPLIB 2017 benchmark set no
run of either version answers wrong.

**Cost.** This release has no timed run of the whole MIPLIB 2017 benchmark set. The lattice step acts on none of
its 240 models; the probing change meets a bound (sub-MIPs included) on 83 of them at default settings, and on
some others under other limits. In deterministic runs against v0.17.2 (macOS on Apple silicon, 2 threads, a gap of
1e-6, 600 s, work limit 2e11), over all 240 models: 92 solved against 94, none answers wrong. roll3000 is lost
(v0.17.2 proves its optimum at 8973 nodes and 1.42e11 work; this release reaches the work limit after 11462 nodes
with the same solution, 12890) and snp-02-004-104 is lost at the limit's edge (v0.17.2 proves it at 2.03e11 work,
this release is stopped by the 600 s clock at 1.95e11). 68 models take another search path: 64 through the probing
change (63 of the 83, and buildingenergy, which meets such a bound under these limits only), map16715-04 through
the forcing rule (its work only), and 3 stopped by the clock at another point (run longer, this release's runs are
the same as those of the build with the probing change alone, not compared with v0.17.2).

The probing change measured alone (`MILP_PROBE_CARRY_ROUND` off against on, on one build; off is v0.17.2's
behaviour of that switch): deterministic at the default gap on the 83 models (macOS on Apple silicon, 2 threads),
34 solved against 32 (neos-4413714-turia and rocI-4-11 gained), none lost (roll3000 is solved both ways, in 4458
nodes against 4407) and none answers wrong; the work over the 34 is 0.986 times as much [0.937, 1.040]. Timed, on
the 38 of the 83 that some run solves (six seeds, 120 s, 4 threads, Linux x86-64), the time is 0.987 times as long
[0.966, 1.009]; 165 of 186 runs are solved against 166: neos-3216931-puriri, which ends near the 120 s limit
either way, is lost on one seed, and over 18 seeds is solved 12 times against 14, within chance.

**Known issues**, all on models with very large numbers unless said otherwise:
- An unbounded generated model is answered OPTIMAL in deterministic mode (UNBOUNDED in the default mode), and its
  linear program alone is called optimal in every mode: a variable without a bound on its improving side has a
  reduced cost (8.5e-8) that hides inside the dual tolerance (every release since v0.7.1).
- **A generated model with nearly parallel constraints is answered INFEASIBLE at 1 thread** (default and
  deterministic mode) for the optimum -117.931 on macOS on Apple silicon (since v0.17.1; v0.17.0 answers it right):
  presolve stores the side of a substituted constraint 5.28e-6 tighter than its exact value, the optimum misses it
  by 1.59e-6, and strong branching at the root closes the branch that holds the optimum on a proof of infeasibility
  that holds only within the tolerance. At 4 threads and with `--no-presolve` it is answered right, and x86-64
  builds run on macOS (under Rosetta) answer it right at default settings; Linux was not checked.
  `MILP_SIDE_RECORD=2` avoids it (answered right at 1 and 4 threads, on macOS on Apple silicon, in v0.17.1, v0.17.2
  and this release).
- In a run with more than one thread, the Local MIP heuristic's helper can hand over a point that misses a
  constraint by 1.5e-6 after the root has proved the optimum; inside the randomized tests the solve of one
  generated model's presolved model kept it (since v0.17.0); the full solve answers right.
  `MILP_INC_BELOW_BOUND=1` (off by default) avoids it.
- **The simplex method's range repair can accept a basis that is not optimal**, after presolve: a generated model
  of the scaled fuzz tests answers -7.3479 for -7.3748 at default settings (since v0.10.2 at least); with
  `--no-presolve` it is answered right. It has no cure yet.
- With `--no-presolve`, a generated model with nearly parallel constraints answers 244.699 for the optimum 249.700
  (since v0.11.0 at least; right with presolve): the solution's rounded point misses a constraint with terms above
  3e10 by 2.8e-5, which the rounding allowance for terms of that size accepts.
- **A single-threaded solve can still run to its limit on some models with nearly parallel constraints**, through
  v0.17.2's propagation fix (`MILP_PROP_ROBUST`): its allowance for rounding keeps nodes open that cannot hold a
  solution in exact arithmetic. Of the 45 generated models that fix left at the node limit or NUMERIC in the
  randomized tests (Linux x86-64), 32 are answered again with the lattice step; v0.17.2's example (44 nodes in
  v0.17.0, 159,000 nodes and the time limit in v0.17.2) is now solved at 1 and 4 threads (macOS on Apple
  silicon). `MILP_PROP_ROBUST=0` also brings back the wrong answers the fix cures.
- With the Local MIP heuristic off (`MILP_LMIP=0`) and `--no-presolve`, three generated models answer -4 for -9, -2
  for -6 and -7.8038 for -11.0000005 (since v0.7.1 at least; right at default settings): a node's linear program is
  closed on a proof of infeasibility that holds only within the tolerance. `MILP_FARKAS_TOL_VERIFY=1` cures the first
  two, and with `MILP_FARKAS_FREE_TOL=1` the third (both off by default).
- v0.17.1's other known issues stay, as v0.17.2 listed them: a single-threaded solve that runs to its time limit
  without finding any solution, a model whose optimum meets a constraint only within the tolerance, the cut
  tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), an answer that misses the
  optimum by an amount at the tolerance's scale (-0.1383747 for -0.1383594 on one generated model), a right answer
  whose reported bound is lowered below it (-0.1091026 for -0.1090008), NUMERIC endings, the LP's range of a
  variable bounded only by several constraints, nonconvex quadratic models without bounds, and answers that differ
  between platforms.

**Changes in this release:**

- **Generated models with nearly parallel constraints find a solution at the root more often** (default
  `MILP_LATTICE_PAIR=1`; `MILP_LATTICE_PAIR=0` restores the old behaviour). An equation of integer variables in
  which two coefficients nearly cancel (to within 1e-9 of their size) holds at integer points only on a narrow
  lattice that the linear program does not see, and a solve could reach its node limit without finding any solution.
  When the root ends without a solution, the search now tries the few integer values of such a pair nearest the
  root's point, each in a small sub-problem with the pair fixed and its terms folded into the constraint without
  rounding error; a point found is checked like any other. This gives back what v0.17.2's Gomory cut fix cost on
  these models (v0.17.2's known issue), and more: in the randomized tests on Linux x86-64 at a gap of 0, 3220
  models that stopped at the node limit or ended NUMERIC are now answered and 6 that were answered no longer are (5 stop
  at the node limit, their proof no longer fitting in it, and 1 ends NUMERIC), none wrong; against v0.17.1, 3283
  gained and 56 lost. Of v0.17.2's sampled models that v0.17.1 finishes in under a second and v0.17.2 does not in
  60 s, all 16 runs (15 models, 1 and 4 threads) now finish, with v0.17.1's answers, in under 0.3 s on macOS. The
  model of v0.17.2's Gomory cut fix (-13.814) is answered right at 1, 2 and 4 threads as before. The step acts on
  no model of the benchmark sets: none of the 240 MIPLIB 2017 models has such a pair, and looking for one costs
  0.22 s summed over the 240 and at most 0.04 s on one model (square47).

- **Probing allows only the rounding a constraint carries when it bounds a continuous variable**, not the share of
  the 1e-6 feasibility tolerance that presolve's substitutions and sparsification also carry into it (default
  settings; `MILP_PROBE_CARRY_ROUND=0` restores v0.17.2's behaviour). This closes the known issue of v0.17.2 about a
  generated model that answered 3 for the optimum 6 with `MILP_FARKAS_TOL_MODEL` set to 0 or 1: probing left a
  bound on a continuous variable looser by a share of the tolerance, a second coefficient lift then went through,
  and sparsification left a constraint that cut off the optimum by 6.8e-13. It now answers 6 at every setting. On
  the rare constructed models where v0.17.2's probing fix (`MILP_PROBE_CARRY`) makes the solver discard its
  presolve, the presolved solution now meets the original constraints and is kept. The other answers are the same.
  Of the 240 models of the MIPLIB 2017 benchmark set, 36 presolve differently and 83 meet such a bound in some
  presolve of the solve (sub-MIPs included); in deterministic runs 34 of the 83 are solved instead of 32, none
  answers wrong, and the work over the 34 is 0.986 times as much [0.937, 1.040]. Over six seeds (120 s, 4 threads)
  on the 38 of them that some run solves, the time is 0.987 times as long [0.966, 1.009], and 165 of 186 runs are
  solved instead of 166 (neos-3216931-puriri, which ends near the time limit either way: over 18 seeds 12 solved
  instead of 14, within chance).

- **Presolve keeps fewer of the constraints it could only just force** (default `MILP_FORCING_LOCKS=3`). Since
  v0.17.1, presolve keeps such a constraint when the tiny slack left over could be worth something to another
  constraint; it now does so only when that slack would move the other constraint by at least 1e-9 (v0.17.1: 1e-12).
  The three generated models that v0.17.1's change cured stay right (929.7806, 1.482651 and 0). The rule no longer
  changes the presolved model of any of the 240 MIPLIB models of the benchmark set (under 1e-12 it changed
  irish-electricity); a heuristic's sub-problem can still be presolved differently. `MILP_FORCING_LOCKS=2` gives
  v0.17.1's rule, `0` the rule before it.

- Opt-in switch, off by default, used together with `MILP_FARKAS_TOL_VERIFY=1`: `MILP_FARKAS_TOL_VERIFY_EXACT=1`
  checks a proof that the widened re-solve refused once more without rounding errors, and closes the linear program
  when the proof then holds. Alone, `MILP_FARKAS_TOL_VERIFY=1` gives up such programs, and a solve ends NUMERIC
  where the proof failed its check only by rounding: one model of the regression tests and 37 generated models of
  the scaled fuzz tests that are answered right without it. With the switch 35 of the 37 and that model are
  answered right again, and the two models of `MILP_FARKAS_TOL_VERIFY=1` (-9 and -6) stay right. At `=2`, a node
  with every integer variable fixed that is still left open is also decided by its linear program with the
  constraints relaxed by 1e-6.

## v0.17.2 — 2026-12-13

A release of correctness fixes, again for models with very large numbers (coefficients, bounds or objective
constants of about 1e8 and more). It cures the wrong answers that v0.17.0 and v0.17.1 brought in at default
settings, in a full solve, all seen on generated models of the randomized tests: INFEASIBLE for -8.99 (new in
v0.17.1) and INFEASIBLE for 0.5 (new in v0.17.0), both from a proof of infeasibility that held only within the
tolerance, after presolve had substituted variables out; -9.209 for -13.814 at 2 and 4 threads (new in v0.17.0;
a Gomory cut from an inexact row); and INFEASIBLE for -6.4375 (new in v0.17.0, on macOS on Apple silicon;
presolve's aggregation). It also cures older wrong answers at default settings: on macOS on Apple silicon,
-3.17e-08 for -7 (since v0.7.1 at least; presolve's aggregation); three models whose optimum sparsification of
nearly parallel constraints cut off, in some runs only (since v0.15.1); five small models whose linear program
stopped short of its optimum after presolve (since v0.11.0 at least); ten models whose optimum presolve's
probing lost after coefficient lifting (all five of them checked in older releases are answered wrong since
v0.16.0); two more closed on a proof of infeasibility that held only within the tolerance (since v0.7.1 at
least), and one answered 203.05 for 197.93 in deterministic mode; 17 generated models of the search's randomized
tests, solved without presolve, whose optimum the search closed on rounding errors; and, with the Local MIP
heuristic off and without presolve, a cut from a row with a variable without bounds (-3.822 for -6, since
v0.16.0). The entries below give each with its numbers. Of a stored collection of 1041 generated models with very
large numbers from the randomized tests, neither v0.17.1 nor this release answers any wrong (deterministic
runs); one model that v0.17.1 answers now ends NUMERIC, through the propagation fix (`MILP_PROP_ROBUST`). On the
MIPLIB 2017 benchmark set no run of either version answers wrong. Upgrading is recommended.

**Cost.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads, a gap of 1e-6), the
time against v0.17.1 is 1.007 [0.986, 1.024] (no significant difference), and 284 of 720 runs are solved against
286, with no wrong answer: lost are neos-1171737, pg5_34 and supportcase33 on seed 3 and netdiversion and
supportcase40 on seed 1, gained glass4 and neos-911970 on seed 2 and tbfp-network on seed 1. On a set of 63
models of ordinary size (three seeds, 120 s, 4 threads) the time is 0.988 [0.940, 1.040], with 188 of 189 runs
solved against 185. In deterministic runs of the 240 models (2 threads, 600 s), 151 take another search path, 94
are solved by both versions (net12 is lost, snp-02-004-104 gained), none answers wrong, and the work is 0.991
times as much [0.975, 1.006]. Slower by name: in those deterministic runs CMS750_4 takes 1.81 times the work,
through the aggregation fix (`MILP_AGG_ROUND=1`; its timed runs took 0.74, 0.37 and 0.52 times as long), and
neos-2987310-joes 1.61, roll3000 1.59, drayage-100-23 1.47, supportcase7 1.46 and unitcal_7 1.35 times; in the
timed runs comp07-2idx takes 1.62 times as long (above 1.3 on every seed), neos-4738912-atrato 1.76,
neos-1171737 1.66 and neos-960392 1.62. traininstance6 takes 0.83, 2.39 and 0.77 times as long on the three
seeds, with 0.70 of the work in the deterministic run. `MILP_AGG_ROUND=0` gives the old aggregation, at the old
risk of wrong answers.

Constructed models with very large numbers and nearly parallel constraints finish about as often as with
v0.17.1, but not the same ones. In the randomized tests on Linux x86-64 at a gap of 0, 261 models that v0.17.1
answers now stop at the node limit (236) or end NUMERIC (25), and 274 that v0.17.1 left there (226 at the node
limit, 48 NUMERIC) are now answered; none of them gets a wrong answer in either version. At default settings,
with 60 s: of 30 models sampled from the 261, each of which v0.17.1 finishes in under a second, this release
leaves 11 unfinished at 1 thread and 2 at 4 threads (it has found the optimum; the proven bound stays short of
it); of 30 sampled from the 274, it finishes 20 at 1 thread and 16 at 4 threads that v0.17.1 does not, and none
of either sample the other way. The losses come from the Gomory cut fix (`MILP_GMI_REAGG=3`): of the lost sampled
models, the 8 that stop the same way on macOS (1 thread) finish with `MILP_GMI_REAGG=0` as with v0.17.1,
and none of them with the propagation fix, the ratio-test fix or the mixed-integer rounding fix turned off; in
the randomized tests the propagation fix's own cost (see the known issues) is part of the 261, not measured
apart. A step that gives most of them back (`MILP_LATTICE_PAIR`) is merged after this release, off by default.

**Known issues**, all on models with very large numbers unless said otherwise:
- Constructed models with nearly parallel constraints: some that v0.17.1 finishes no longer do, and the reverse
  (the paragraph above).
- An unbounded generated model is answered OPTIMAL in deterministic mode (UNBOUNDED in the default mode), and its
  linear program alone is called optimal in every mode: a variable without a bound on its improving side has a
  reduced cost (8.5e-8) that hides inside the dual tolerance (every release since v0.7.1).
- With `MILP_FARKAS_TOL_MODEL` set to 0 or 1 (not the default), a generated model answers 3 for the optimum 6:
  probing leaves a bound looser by a share of the 1e-6 tolerance, and a coefficient lift and sparsification then
  leave a constraint of rounding error alone that cuts off the optimum by 6.8e-13. It is right at default settings;
  `MILP_PROBE_CARRY=0` or `MILP_PROBE_CARRY_ROUND=1` avoids it.
- In a run with more than one thread, the Local MIP heuristic's helper can hand over a point that misses a
  constraint by 1.5e-6 after the root has proved the optimum; inside the randomized tests the solve of one
  generated model's presolved model kept it (since v0.17.0); the full solve answers right.
  `MILP_INC_BELOW_BOUND=1` (off by default) avoids it.
- **The simplex method's range repair can accept a basis that is not optimal**, after presolve: a generated model
  of the scaled fuzz tests answers -7.3479 for -7.3748 at default settings (since v0.10.2 at least); with
  `--no-presolve` it is answered right. The bound that the repair misses is a constraint's infinite side, which the
  ratio-test fix below (`MILP_LP_RATIO_RANGE`) does not measure; it has no cure yet.
- With `--no-presolve`, a generated model with nearly parallel constraints answers 244.699 for the optimum 249.700
  (since v0.11.0 at least; right with presolve): the solution's rounded point misses a constraint with terms above
  3e10 by 2.8e-5, which the rounding allowance for terms of that size accepts.
- **A single-threaded solve can run to its time limit on models with nearly parallel constraints**, through the
  propagation fix below (`MILP_PROP_ROBUST`): its allowance for rounding keeps nodes open that cannot hold a solution
  in exact arithmetic, and their linear programs end without a verified proof. One generated model that v0.17.0
  solves in 44 nodes (0.16 s) runs 159,000 nodes in 20 s and stops at the limit. In the randomized tests on Linux
  x86-64 at a gap of 0, against the program without that fix, 32 models that were answered stop at the node limit
  and 13 end NUMERIC, where 27 and 18 others are now answered. `MILP_PROP_ROBUST=0` answers all 45 again, but
  also brings back the wrong answers the fix cures.
- With the Local MIP heuristic off (`MILP_LMIP=0`) and `--no-presolve`, three generated models answer -4 for -9, -2
  for -6 and -7.8038 for -11.0000005 (since v0.7.1 at least; right at default settings): a node's linear program is
  closed on a proof of infeasibility that holds only within the tolerance. `MILP_FARKAS_TOL_VERIFY=1` cures the first
  two, and with `MILP_FARKAS_FREE_TOL=1` the third (both off by default, below).
- v0.17.1's other known issues stay, except where an entry below closes one: a single-threaded solve that runs to
  its time limit without finding any solution, a model whose optimum meets a constraint only within the tolerance,
  the cut tolerance's costs (neos-3402294-bobin is still not solved in 120 s at a gap of 1e-6), an answer that
  misses the optimum by an amount at the tolerance's scale (-0.1383747 for -0.1383594 on one generated model; the
  other that v0.17.1 named, -1.67e-6 for -3.21e-5, is answered right now), a right answer whose reported
  bound is lowered below it (-0.1091026 for -0.1090008), NUMERIC endings, the LP's range of a variable bounded only
  by several constraints, nonconvex quadratic models without bounds, and answers that differ between platforms.
  The model that answered -0.0056 for 0 with `--no-presolve` now answers within 2.2e-6 on macOS on Apple silicon
  (Linux x86-64 not re-checked).

**Changes in this release:**

- **Fixed: presolve's probing could lose the optimum of a model with very large numbers** (values of about 1e8 and
  more; default settings; `MILP_PROBE_CARRY=0` restores the old behaviour). Coefficient lifting and sparsification
  can leave a constraint tighter than its exact form by their rounding. Probing read such a constraint as an exact
  bound on a continuous variable, and could then fix an integer variable against the optimum. It now allows for the
  rounding recorded for the constraint. Ten generated models of the scaled fuzz tests returned a worse solution as
  optimal, among them 3.94 for -2.74, 42.7 for -25.7, 53.6 for 0.95 and 5.56 for -24.9 (of five checked in older
  releases, all are answered wrong since v0.16.0, and v0.10.0, v0.11.0 and v0.15.0 answer four of them INFEASIBLE).
  This closes the known issue of v0.17.1 and v0.17.0 about probing after coefficient lifting and sparsification. On
  rare constructed models the solver now discards its presolve and solves the model again without it (none of 240
  MIPLIB models). The cost: of the 240 models of the MIPLIB 2017 benchmark set, 47 presolve differently; in deterministic runs 96 are solved
  instead of 93, none answers wrong, and the work is 0.987 times as much [0.974, 0.999]; over six seeds (120 s, 4
  threads) the time is 1.0006 times as long [0.9962, 1.0049], and 549 of 990 runs are solved instead of 553 (the
  four all pg5_34, within the spread of two identical programs); rocI-4-11 takes 0.81 times as long.

- **Fixed: presolve's sparsification could cut off the optimum of a model with very large numbers, in some runs
  only** (default settings since v0.15.1; `MILP_SPARSIFY_PARALLEL=0` restores the old behaviour). Combining two
  nearly parallel constraints could leave a new constraint that was only their rounding error, with coefficients of
  about 1e-10; the LP's scaling read it as a real bound. Sparsification no longer makes such a combination. Three
  generated models answered 0.7431 for -8.0717, 10.318 for 6.362 and 58.745 for 33.918 whenever the Local MIP
  heuristic did not find the optimum first (always with `MILP_LMIP=0`). With more than one thread the helper thread
  usually found it first, so the answer could differ between runs of the same model. Of 240 MIPLIB models, eleven
  meet such a combination in some presolve of the solve (sub-MIPs included); in deterministic runs none of them is
  solved or lost because of it.

- **Fixed (macOS on Apple silicon builds, since v0.7.1 at least): presolve could lose the optimum of a model with
  very large numbers** (default settings; `MILP_AGG_ROUND=0` restores the old behaviour). When presolve eliminates a
  continuous variable through an equation, it carries that variable's bound over to the other variable in the
  equation. Where the terms of that bound nearly cancel, the bound came out a few rounding units tighter than the
  exact one (Apple silicon computes it with a fused multiply-add; Linux and Windows on x86-64 round it differently
  and gave the right answer), and probing then cut off the optimum. Presolve now widens such a bound by its
  rounding. One generated model of the randomized tests answered -3.17e-08 for the optimum -7 at default settings;
  it now answers -7. Another answered INFEASIBLE for the optimum -6.4375 (since v0.17.0; v0.7.1, v0.15.0, v0.16.0
  and v0.16.1 answer it right); it is answered right now, and INFEASIBLE again with `MILP_AGG_ROUND=0`. Of 240
  MIPLIB models, 9 presolve slightly differently, and 34 meet such a bound in some presolve of the solve (sub-MIPs
  included); in deterministic runs none of them answers wrong. The cost: in those deterministic runs (2 threads,
  600 s) 23 models take another search path and the 17 solved among the compared models stay solved; the work
  over the 23 is 1.068 times as much, over the seven solved among them 1.249, and CMS750_4, a model solved in
  seconds, takes 4.0 times the work (5.8e9 to 23.4e9); rd-rplusc-21 ends at the work limit without a solution,
  where it had one.

- **Fixed: a linear program could be called infeasible although it had a solution, when a variable without a bound
  had a tiny entry in the infeasibility proof** (default settings; `MILP_FARKAS_STRICT=0` restores the old
  behaviour). The proof was checked with such a variable near its current value; a solution with the variable much
  further away was missed. The check now refuses such a proof and the simplex method lets the variable move; where
  no proof is found, the node is branched on instead of closed. A proof refused this way is evaluated once more
  without rounding errors and accepted if it then holds by more than the feasibility tolerance can explain
  (`MILP_FARKAS_RECHECK=0` turns that off). Seen on generated models of the scaled fuzz tests with values of about
  1e9: in deterministic mode on one thread one answered 203.05 for the optimum 197.93 (v0.17.0 and v0.17.1 too), and
  another was answered INFEASIBLE in some runs at 1 thread. This closes the known issue of v0.17.1 about a proof of
  infeasibility accepted although it holds only within the tolerance. The cost: in deterministic runs of all 240
  models of the MIPLIB 2017 benchmark set, 18 take another search path, the same 94 are solved and none answers
  wrong; the work over the 18 is 1.015 times as much (over all 240, 1.001; swath1, the slowest of the three solved
  among them, 1.024). No timed comparison was made.

- **Fixed: a linear program could be called infeasible although it had a point within the feasibility tolerance of
  the model's own constraints, on models with very large numbers** (default settings; `MILP_FARKAS_TOL_MODEL=0`
  restores the old behaviour). The simplex method scales the constraints and took the tolerance on the scaled ones:
  on a constraint scaled up by 8 to 2048, a fraction of the model's 1e-6. A proof of infeasibility that holds only
  within the tolerance was re-solved with the bounds widened by that smaller tolerance, and the program closed when no
  point turned up; a proof beyond it was accepted at once. With it the node that held the optimum was closed. Such a
  proof is now measured against the model's own tolerance as well, and the program re-solved with its bounds widened
  by that; a point within the model's tolerance keeps it open. Four generated models of the scaled fuzz tests were
  answered wrong at default settings: INFEASIBLE for -8.99 (since v0.17.1; sparsify 1430006 #3706), INFEASIBLE for 0.5
  (since v0.17.0; sparsify 5640002 #4462), 0.5 for 0 and INFEASIBLE for 5 (since v0.7.1 at least; substitution 5610001
  #4735 and 5620002 #9779); a linear program with two variables and points only within 1e-6 of its constraints was
  answered INFEASIBLE. All five are answered right now. On a few generated models whose points lie only within the
  tolerance, a solve now runs to its node limit where it answered INFEASIBLE before; more of them are solved where
  they ended NUMERIC before. The cost: in deterministic runs of all 240 models of the MIPLIB 2017 benchmark set, 18
  take another search path and 94 are solved, as before; on those 18 (six seeds, 120 s, 4 threads) the time is 1.017
  times as long [0.993, 1.054] (traininstance6 is the slowest, 1.19 times as long over 18 seeds [0.98, 1.45]).

- **Models with very large numbers and nearly parallel constraints finish more often** (default settings;
  `MILP_LP_SAFE_EXACT=2`, `MILP_RAY_INT_TOL=0` and `MILP_CONF_GLOBAL_EMPTY=0` each restore v0.17.1's behaviour of
  their part). A proof that a node's linear program is infeasible (a Farkas ray) is now also evaluated without
  rounding errors (`MILP_LP_SAFE_EXACT=1`), with the tolerance of the integer variables allowed for in it
  (`MILP_RAY_INT_TOL=1`). v0.17.1 left this off because such proofs could close nodes that hold a feasible point
  whose integer variables are fractional by about 1e-8; those proofs are now refused. And a conflict learned in the
  search that no point within the global bounds can meet now ends the search, with the best solution found as the
  optimum (`MILP_CONF_GLOBAL_EMPTY=1`), where the search used to run on to its limit. Measured on this change alone,
  before the propagation fix below (`MILP_PROP_ROBUST`) and the tolerance fix above (`MILP_FARKAS_TOL_MODEL`): in the
  randomized tests on Linux x86-64 at a gap of 0, 859 models that v0.17.0 left at the node limit got their answer
  (v0.17.1: 834), and 62 that it answered stopped at the limit (v0.17.1: 63; 11 more ended NUMERIC, as in v0.17.1);
  none of them got a wrong answer. The two later fixes move these counts by a few tens either way, without a wrong
  answer: the propagation fix leaves 32 answered models at the limit and 13 NUMERIC and answers 27 and 18 others; the
  tolerance fix loses 5 and gains 25. At default settings of this release, with 60 s: of the 30 models sampled from
  v0.17.1's 63, two stay unfinished that v0.17.0 finishes, both at 1 thread only (v0.17.1: 2; one of them is the
  propagation fix's known issue above); of the 30 sampled from the 834, v0.17.0 finishes 19 at 1 thread and 24 at 4
  threads, v0.17.1 29 and 29, this release 30 and 30. This closes v0.17.1's known issue about models
  whose optimal solution is found at once but not proven (the solve ran to its time limit with the gap open), and
  removes the reason `MILP_LP_SAFE_EXACT=1` was not the default. The known issue of a single-threaded solve that runs
  to its time limit without finding any solution stays, and so does the one of a model whose optimum meets a
  constraint only within the tolerance. On the 240 models of the MIPLIB 2017 benchmark set, in deterministic runs,
  30 take another search path, the same 94 are solved, none answers wrong, and the work over the 30 is 0.998; the six
  solved models among them take 0.93 times as long (six seeds, 120 s, 4 threads; 90% interval 0.88-0.98), none
  slower than 1.03.

- **Fixed: the search could close the node that holds the optimum on rounding errors, on models with very large
  numbers** (default settings; `MILP_SAFE_OBJINT=0` and `MILP_PROP_ROBUST=0` restore the old behaviour of each
  part). A solution one step worse than the optimum was returned as optimal. Two causes:
  - when the objective takes only integer values, a node is closed once its bound is within 1e-6 of the next
    better integer, but the bound, taken from the linear program, was trusted up to 1e-6 of its own value: at -10
    an error of 1.3e-6 closed the root over the optimum (`MILP_SAFE_OBJINT`: the linear program's bound is now
    trusted only within a tenth of that margin);
  - propagation computed what a constraint leaves for a variable as the difference of huge terms (4.5e13 - 4.5e13),
    whose rounding error made the variable's bounds cross and closed the node (`MILP_PROP_ROBUST`: the propagators
    allow for the rounding of their sums).
  Seen on 17 generated models of the search's randomized tests, solved without presolve (some only with the local
  search off, `MILP_LMIP=0`): -9 for -10, -3 for -6, -4 for -5, -15 for -16 and others; v0.17.0 gives the same answers on
  six of them. On generated models with nearly parallel constraints a solve can now stop at its limit or end NUMERIC
  where it found the optimum before, and the reverse on others (the numbers are under the known issues above).
  The cost: on 63 models of the MIPLIB 2017 benchmark set (nine seeds, 120 s, 4 threads) the time is 1.013 times
  as long [0.992, 1.033], and 548 of 567 runs are solved instead of 546 (neos-911970 is the slowest, 1.7 times as
  long). In deterministic runs of all 240 models, 133 take another search path and 93 are solved instead of 92.

- **Fixed: a Gomory cut could cut off the optimum of a model with very large numbers** (default settings since
  v0.17.0; `MILP_GMI_REAGG=0` restores the old behaviour, `MILP_GMI_REAGG=1` builds every Gomory cut from the
  recomputed row). The cut is built from a row of the simplex tableau, and where the row's entries come from
  cancelling large terms they can be inexact by far more than the cut's safety margin covers. Each Gomory cut is
  now checked against the row recomputed from its multipliers without rounding error, and built from that row where
  the two differ by more than the margin. A generated model with nearly parallel constraints and terms of about
  3.5e13 answered -9.209 for the optimum -13.814 at 2 and 4 threads (at 1 thread the solve ran to its time limit);
  it is answered right at 1, 2 and 4 threads now. Such a cut has been possible since v0.11.0; the wrong answer shows
  since v0.17.0, whose refined LP solutions make the wrong point findable. This closes the known issue of v0.17.0
  and v0.17.1 about Gomory cuts. The cost falls on generated models with nearly parallel constraints, where the
  cuts from the recomputed rows are as tight but a solve can reach its node limit before it finds any solution: in
  the randomized tests on Linux x86-64 at a gap of 0, 207 models that were answered now stop at the node limit (195)
  or end NUMERIC (12), and 95 others are now answered, none wrong; against v0.17.1 this release answers 13 more of
  those tests in all, and 24 fewer of the models with nearly parallel constraints. The 60 models sampled in the
  entry above finish as before. In deterministic runs of all 240 models of the MIPLIB 2017 benchmark set, 68 build
  a cut from a recomputed row, the same 94 are solved and none answers wrong; over 102 models (three seeds, 120 s,
  4 threads) the time is 0.998 times as long [0.970, 1.023].

- **Fixed: a linear program could stop at a point that is not optimal when a variable unbounded on one side had a
  reduced cost of the wrong sign within the tolerance** (default settings; `MILP_LP_RATIO_RANGE=0` restores the old
  behaviour). Each optimal solve is checked against the bound its duals prove, and a repair moves the variables
  that the check finds too far from it. Where no constraint bounds such a variable on its open side, the check
  counted the distance it can still move as 1, though only the simplex ratio test limits it, by up to millions on
  the models seen; the small reduced cost times that distance was a real loss of objective, and the repair stayed
  silent. The distance is now measured by the ratio test (one solve with the basis per such column, at most 16 per
  check). Five small generated models of the scaled fuzz tests (one to five constraints) were answered after
  presolve with a worse solution reported as optimal: 460.16 for 21.12, -3.4036 for -3.4107, -1.67e-6 for
  -3.23e-5, 4.48e-8 for -5.79e-6 and -1.50e-7 for -1.34e-5 (every release since v0.11.0 at least; right with
  `--no-presolve`). All five are answered right now, on macOS on Apple silicon and on x86-64. Of the six models
  of the range-repair known issue this closes five; the sixth stays (the known issues above). The cost: in
  deterministic runs of all 240 models of the MIPLIB 2017 benchmark set (2 threads, 600 s), the distance is
  measured on 8 and the repair moves a solution on one (supportcase42); one (sct2) takes another search path, and
  the others the same nodes and LP iterations; the same 94 are solved and none answers wrong. The work over the
  12 models where the check runs is 0.997 times as much (supportcase42 0.966, sct2 0.9993, the others within
  1.00002). No timed comparison was made.

- **Fixed: a mixed-integer rounding cut could cut off the optimum when a variable without bounds had a tiny entry in
  its row of the simplex tableau** (default settings; `MILP_TMIR_KEEPFREE=0` restores the old behaviour). The cut
  is built from a tableau row with its tiny entries left out, which is safe where the entry times the variable's
  value is negligible. A variable without bounds that is not in the basis has the value 0 there, so its entry was
  always left out, however far the variable can move in other solutions. Such entries are now kept. With the Local
  MIP heuristic off (`MILP_LMIP=0`) and `--no-presolve`, a generated model answered -3.822 for -6 (since v0.16.0;
  v0.15.0 ended NUMERIC): an entry of -6.9e-14 on a variable at 9.67e8 in the optimum was left out. It is answered
  right now, on macOS on Apple silicon and on x86-64. The cost:
  in deterministic runs of all 240 models of the MIPLIB 2017 benchmark set (2 threads, 600 s), such an entry occurs
  in one model (supportcase42, in 2550 rows, none of which gives a cut there); it takes the same search path with
  1.00003 times the work, the others are unchanged, the same 94 are solved and none answers wrong. No timed
  comparison was made.

- **Faster on most x86-64 Linux processors: the Linux wheel carries an x86-64-v3 copy of the command and of the
  library** (`MILP_X86_V3=0` keeps the baseline code). On a processor with x86-64-v3 (AVX2, BMI1/2, LZCNT, MOVBE:
  Intel since Haswell, AMD since Zen), `popso` runs the copy and the Python package loads it; `popso --version` then
  ends in "(x86-64-v3)". The search is the same: on the 144 models of the fast screen set over seeds 1 to 3, the
  status, objective, nodes, LP iterations and work are identical in all 432 runs at 1 and at 4 threads, and the time
  is 0.963 times as long at 1 thread and 0.961 at 4 threads (90% intervals 0.958-0.968 and 0.956-0.965; the slowest
  models 1.02 to 1.07 times as long, with the same counts). Other processors run the baseline code, as before. The
  copies double the wheel's size: from 5.4 MB to about 10.7 MB (installed, from 10 MB to 21 MB). A build from source
  gets the copies with `-DPOPSO_X86_V3=ON` (gcc 12 or later, x86-64 Linux).

- Opt-in switch, off by default: `MILP_PROBE_CARRY_ROUND=1` lets probing allow only the rounding a constraint
  carries when it bounds a continuous variable, not the share of the 1e-6 feasibility tolerance that presolve's
  substitutions and sparsification also carry into it. On the rare constructed models where the probing fix above
  (`MILP_PROBE_CARRY`) makes the solver discard its presolve, the presolved solution then meets the original
  constraints and is kept. The answers are the same; the default presolve is unchanged.
- Opt-in switch, off by default: `MILP_FARKAS_TOL_VERIFY=1` keeps a node's linear program open when its proof of
  infeasibility holds only within the feasibility tolerance and the re-solve with the bounds widened by that
  tolerance ends with a proof that does not check. Such a program was closed anyway, and with it the node that
  held the optimum, a point feasible within the tolerance through a variable without bounds whose tiny coefficient
  the simplex method could not pivot on. Two generated models with very large numbers answered -4 for -9 and -2 for
  -6 when the Local MIP heuristic did not find the optimum first (`MILP_LMIP=0`, without presolve, since v0.7.1 at
  least; right at default settings). With the switch they are answered right.
- Opt-in switch, off by default: `MILP_FARKAS_FREE_TOL=1` makes a linear program's proof of infeasibility allow
  for the feasibility tolerance at a variable without bounds. The proof bounded such a variable by what a constraint
  implies for it, from the constraint's exact side; a constraint whose coefficient on the variable is tiny lets the
  variable move very far within the tolerance (5.5e-18: by 1.8e8 for a tolerance of 1e-9). The bound now comes from
  the side widened by the constraint's tolerance. Also, the proof no longer drops such a variable's tiny but
  certain reduced cost (3.5e-14, its error bound 3e-29) as rounding noise. A generated model with very large
  numbers answered -7.8038 for -11.0000005 (`MILP_LMIP=0`, without presolve, since v0.7.1 at least; right at
  default settings); with this switch and `MILP_FARKAS_TOL_VERIFY=1` it is answered right.

## v0.17.1 — 2026-12-11

A release of correctness fixes, again mostly for models with very large numbers (coefficients, bounds or
objective constants of about 1e8 and more). It cures one of the two wrong answers that v0.17.0 named as new in
it (a generated model that answered -24 for -25); the other, a model solved with `--no-presolve`, stays (see the
known issues). It also cures two more wrong answers new in v0.17.0 (presolve's bounds for a group of binaries of
which exactly one is 1), and older wrong answers with default settings, by these causes: cuts built from the
rounding residue of coefficients that should cancel; cuts that ignored the 1e-6 feasibility tolerance of the
constraints they come from; presolve's rounding on models with very large numbers (merged parallel constraints,
the sides left after fixing a variable, nearly integral continuous variables, probing's lifting, groups of
variables of which exactly one is set); presolve's sparsification; and constraints that presolve fixes at their
bounds (forcing constraints). Of a stored collection of 1041 generated models with very large numbers from the
randomized tests, v0.17.0 answers 23 wrong without presolve and 28 with it, this release none of them
(deterministic runs). Models with
ordinary magnitudes give the same answers: in deterministic runs of the 240 models of the MIPLIB 2017 benchmark
set against v0.17.0, 177 take another search path, none answers wrong, 94 are solved against 95, and the work over
the set is the same (1.001, 90% interval 0.976-1.026). Upgrading is recommended.

**Cost.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads, a gap of 1e-6), the
time against v0.17.0 is 1.010 [0.993, 1.029] (no significant difference), and 286 of 720 runs are solved against
294, with no wrong answer. One model is lost on all three seeds, neos-3402294-bobin, and neos-911970 on one (1.5 s
with v0.17.0), both through the cut tolerance (see below). On a set of 63 models of ordinary size (three seeds)
the time is 1.022 [0.969, 1.074], also no significant difference, with 186 of 189 runs solved against 188. These
runs, and the deterministic ones above, measured the release before its last two changes (`MILP_SIDE_EXACT` back
off by default, and `MILP_LP_SAFE_EXACT=2` in place of 1). In deterministic runs the first changes the search on
11 of the 240 models (work 1.006 over them, the same 94 solved, no wrong answer; the two of them solved within the
limit took 1.08 times (app1-1) and 1.02 times (istanbul-no-cutoff) as long over six seeds), the second on 1
(unsolved by both, the same 94 solved).

The largest change of behaviour is that cuts now allow for the 1e-6 feasibility tolerance of the constraints they
come from (`MILP_CUT_ROWTOL`). It cures wrong answers, and has these costs. At a gap tolerance of 1e-6 (the
benchmark's setting) neos-3402294-bobin is no longer solved in 120 s (14 to 27 s with v0.17.0); at the default gap
of 1e-4 it is still solved (deterministic runs, three seeds). More generally, at a gap of 0 or far below the
default a model can now fail to finish where v0.17.0 finished, with the right answer found and the proven bound a
little short of it; at the default gap it ends as before. With presolve off and a gap of 0, an answer can now sit
at the edge of the tolerance where v0.17.0's was nearly exact (seen on generated models, all within it). On
rocI-4-11 popso may now report -6020303 where the known optimum is -6020203: the reported point meets every
constraint and bound within the feasibility tolerance of 1e-6, which this model's optimum depends on. Cuts no
longer remove such points. `MILP_CUT_ROWTOL=0` gives the old behaviour, at the old risk of wrong answers.

**Known issues**, all on models with very large numbers unless said otherwise:
- Constructed models with very large numbers, nearly all with nearly parallel constraints, finish more often than
  with v0.17.0, but not always: in the randomized tests on Linux x86-64 at a gap of 0, 834 models that v0.17.0 left
  at the node limit now get their answer, and 63 that it answered stop at the limit (11 more end NUMERIC); none of
  them gets a wrong answer. At default settings, with 60 s: of 30 models sampled from the 63, this release leaves 2
  unfinished that v0.17.0 finishes (one of them at 1 thread only); of 30 sampled from the 834, v0.17.0 finishes 19
  at 1 thread and 24 at 4 threads, this release 29 and 29. The three known issues under the changes below describe
  the kinds.
- The cut tolerance's costs, said in the cost paragraph above: neos-3402294-bobin at a gap of 1e-6, solves that do
  not finish at a gap of 0, and answers at the edge of the tolerance (rocI-4-11).
- A generated model solved with `--no-presolve` answers -0.0056 for 0 (new in v0.17.0; v0.16.1 answers within
  2.2e-6): a node's LP point at the edge of the tolerance, below the proven bound, is accepted and the bound lowered
  to it. `MILP_INC_BELOW_BOUND=1` (off by default) gives -2.2e-6. On another generated model the answer is right
  (-0.1090008) but the reported bound is lowered the same way, to -0.1091026; with that switch it is -0.10902.
- Wrong answers on constructed models whose search learns from conflicts, when presolve and the Local MIP heuristic
  are off (`MILP_LMIP=0`). They are old (v0.17.0 and v0.16.1 give them too), and with presolve, the default, they
  are right. For one of them, at 4 threads, this release gives the wrong answer far more often than v0.17.0 did (67
  of 80 runs against 2 of 80), since a heuristic now finds the point early. `MILP_SAFE_OBJINT=1` (off by default)
  cures most of them.
- Presolve can still move a point across the 1e-6 tolerance, and the search can still lose the optimum at such
  magnitudes. The final check catches most such cases and solves the model again without presolve, but some
  generated models of the randomized scaled tests still end with a worse value claimed as optimal. Of the 20 that
  v0.17.0 named, this release answers 15 right. By cause:
  - presolve's probing, after coefficient lifting and sparsification, fixes a binary against the optimum when a
    row carries rounding at about 1e8 (5 models, four of them v0.17.0's; misses of 6.7 to 68).
    `MILP_PROBE_CARRY=1` (off by default) cures all five;
  - the reported optimum misses the true one by an amount at the tolerance's scale (2 models: -0.1383747 for
    -0.1383594, and -1.67e-6 for -3.21e-5, the second right with `--no-presolve`);
  - a node's proof of infeasibility is accepted although it holds only within the tolerance (1 model, with
    `--deterministic` at 1 thread and rarely otherwise: 203.05 for 197.93). `MILP_FARKAS_STRICT=1` (off by
    default) cures it.
- Two generated models end without an answer (NUMERIC) where v0.16.1 answered them (named by v0.17.0; not
  re-tested for this release).
- The LP can still stop above its optimum, and the search lose the optimum, when the range of a variable with no
  bound on one side follows only from several constraints together: on constructed models only, none found in the
  MIPLIB 2017 benchmark set or the search fuzz tests. `MILP_LP_IMPLIED_PROP=1` (off by default) cures the known
  cases.
- A solve can end without an answer (NUMERIC): when no solution passes the final 1e-6 check because of rounding
  errors at large magnitudes, or when a proof of infeasibility does not verify (at times with the optimum as the
  solution). A model that refuses very many such points can run to the time limit. This is rare.
- Nonconvex quadratic models with variables that have no bound (any magnitudes): an unbounded model is mostly
  still not recognised as UNBOUNDED: the solve runs to its time limit with a finite point whose objective is below
  1e30. Of 600 random such models, 71 are unbounded: 61 ran to the time limit (objectives up to 9.8e29) and 10
  were reported UNBOUNDED (v0.17.0's count). Read such an objective as unbounded, or give such variables bounds.
- `--deterministic` repeats its results on one platform, but the search path, and on models with very large
  numbers the answer, can differ between macOS on Apple silicon and Linux x86-64 builds.

**Changes in this release:**

- **Fixed: a cut could remove the optimum of a model with very large numbers through the rounding of a bound**
  (default settings; `MILP_IMPLBD_MARGIN=0` restores the old behaviour). The implied-bound cuts, and the variable
  bounds that c-MIR cuts and flow covers substitute, come from a difference of numbers as large as 2e9 divided by a
  small coefficient, and its rounding could move such a bound past the optimum. They are now relaxed by that
  rounding error. Two generated models of the scaled fuzz tests returned a slightly worse solution as optimal at 1
  thread: 6.079343 for 6.079284, and 6.882592 for 6.882529. This closes the known issue of v0.17.0 about
  implied-bound cuts. No cost was measurable: on 63 MIPLIB models over nine seeds the time is 1.008 times as long,
  [0.992, 1.025].
- Fixed: presolve could lose the optimum by an amount at the tolerance's scale and report a slightly worse
  solution as optimal (929.8077 for 929.7806, 1.482655 for 1.482651 and 6.2e-6 for 0, on three generated models
  with values of up to about 1e9). Where a constraint can only just be met, presolve fixes its variables at their
  bounds; the tiny slack left over could be worth something to another constraint with large coefficients. Such a
  constraint is now kept. `MILP_FORCING_LOCKS=0` gives the old behaviour. On irish-electricity (MIPLIB), which
  neither version solves, the gap at a fixed amount of work was 1.14 times as large when this was measured (18
  seeds); on the code it was merged into, 12 seeds show no such loss (0.94 times, 90% interval 0.81 to 1.10).
- **Fixed: presolve's sparsification could lose the optimum of a model with very large numbers** (default settings;
  `MILP_SPARSIFY_TOL=0` restores the old behaviour). When presolve adds a multiple of an equation to another
  constraint to remove nonzeros, a solution that meets both within the feasibility tolerance could miss the new
  constraint by many times that. Five generated models of the scaled fuzz tests, wrong in v0.17.0: four answered one
  unit worse than their optimum (-154.9 for -155.9, -48.8 for -49.8, -138.6 for -139.6, -6656.3 for -6657.3; at 1
  thread or with `--deterministic`), and one answered -36.7 for -38.7 or, at 1 thread, INFEASIBLE. Such a constraint
  is now scaled down so that the tolerance still covers it.
- **Fixed: a solve could end NUMERIC although it held the optimum, when the linear program at the root failed
  numerically** (default settings; `MILP_ROOT_UNSOLVED=0` restores the old behaviour). When the root node's linear
  program could not be solved even after the recovery steps (for instance a continuous variable whose coefficient
  is tiny beside one near 1e9 in the same constraint, which the simplex method cannot pivot on), the search dropped
  the root and reported NUMERIC whatever solution it had found. The root is now branched like any other node whose
  linear program fails. In the randomized search tests about 3,700 of 504,000 runs ended NUMERIC this way, nearly
  all on models with coefficients near 1e9; now 7 do, and the runs that now finish are right at the model's
  tolerance.
- **Fixed: a linear program could stop well above its optimum when a constraint's dual value had the wrong sign
  within the tolerance on the constraint's unbounded side** (default settings; `MILP_LP_LOGICAL_RANGE=0` restores
  the old behaviour). The LP's safe bound now proves such a constraint with its activity bound over the column
  bounds, and the range repair can move its slack there, so the repair sees the objective such a dual hides. Seen
  with v0.16.1 and v0.17.0 too: a randomized model from presolve's tests answered 36.00 for the optimum -21.44, and
  an LP from another answered -0.062 for -3.097.
- **Fixed: wrong answers that presolve's rounding caused on models with very large numbers** (values of about
  1e8 and more; default settings; each variable set to 0 restores the old behaviour of its part). Each answer was
  feasible, only worse than the optimum, and returned as optimal (one model was reported INFEASIBLE). The cases
  are generated models of the scaled fuzz tests, wrong in v0.17.0:
  - when presolve merged two parallel constraints, a side taken from the dropped one could be a rounding step too
    tight: three models answered 9 for 10, 26.6 for 22.6 and 5 for 10.3 (`MILP_PARALLEL_CARRY`: such a side gets
    back the rounding recorded for it, up to the kept constraint's own side);
  - after presolve fixed a variable, a constraint's side could stay tighter than its exact value, and a later
    coefficient tightening cut off the optimum: six models answered 28 for 24, 5 for 0, -3 for -1, -40 for -43,
    7.75 for 5.25 and INFEASIBLE for 9 (`MILP_FIX_SIDE_EXACT`: the side is moved out to its exact value);
  - presolve took a continuous variable within 1e-9 of an integer as integer, although a constraint multiplied
    that distance by a large coefficient: three models answered -13.95 for -16.94, -4.21 for -6.78 and -8.83 for
    -9.42, the last two at 1 thread only (`MILP_IMPLINT_ROWDIST`: such a variable stays continuous);
  - presolve's probing tightened the coefficients of a constraint that only its own rounding kept from being
    redundant, and so made a constraint of the rounding: four models answered 19.9 for -13.3, 68.4 for -19.4,
    -46.1 for -93.1 and 6 for 2 (`MILP_LIFT_CARRY`: such a constraint is left as it is).
  `MILP_SIDE_EXACT=1` (off by default) moves an equation's side to its exact value before presolve multiplies it
  into other constraints.
  Of v0.17.0's known issues this cures the models under presolve's substitutions, its merging of parallel
  constraints and probing's lifting of constraints, and the two whose cause was not known.
- **Fixed: two wrong answers new in v0.17.0**, and an older one of the same cause. Where exactly one of a group of
  binary variables is 1, presolve derives bounds from the other constraints; it allowed for rounding by the size of
  the bound, not by the constraint's own tolerance, so a constraint with a tiny coefficient (1e-7 or less) left by
  earlier steps could cut off the optimum. A feasible model with coefficients up to 37,000 was reported INFEASIBLE
  (its optimum is 31), and one with coefficients of about 1000 answered 2.5 for 0; v0.16.1 answers both correctly.
  The model of v0.17.0's known issue under "a group of variables of which exactly one is set" answered -15 for -20.
  `MILP_GROUP_TOL=0` gives the old behaviour.
- **Fixed: a cut could remove the optimum of a model with very large numbers through its own rounding** (default
  settings; `MILP_TMIR_EXACT=0` restores the old behaviour). A mixed-integer rounding cut built from a row of the
  simplex tableau carried the rounding error of terms that nearly cancel, so a worse solution could be returned as
  optimal, or a feasible model reported INFEASIBLE: two generated models of the scaled fuzz tests, with constraints
  of about 1e10, answered -153.17 for -157.19 and INFEASIBLE for -104.94. Such a cut is now built from accurately
  computed coefficients and relaxed by its own rounding error where that error matters.
- **Fixed: a cut built from rounding residue could remove the optimum** (default settings; `MILP_MIR_CANCEL=0`
  restores the old behaviour). When a mixed-integer rounding cut combined constraints, a variable's coefficient
  that should have cancelled to 0 could stay as a rounding residue (1e-6 left of terms of 5.6e4), and the cut then
  fixed the variable on the strength of that noise. Three generated models of the fuzz tests, with five constraints
  and variables of about 1e9, returned a worse solution as optimal: 92.85 for 54.89, 238.71 for 221.02 and 320.45
  for 267.69; v0.16.1 and v0.17.0 do too. Such a coefficient is now taken out of the cut at the variable's bound.
- **Fixed: a cut could remove an optimum that meets a constraint only within the feasibility tolerance** (default
  settings; `MILP_CUT_ROWTOL=0` gives the old behaviour). A solution may miss a constraint by up to 1e-6, but a cut
  was derived as if the constraint held exactly, so it could remove such a solution: a worse one was returned as
  optimal, or a feasible model reported INFEASIBLE. A decision of the search that rests on such a cut now allows for
  the tolerance. Seen on generated models with very large numbers: -24 for -25 (new in v0.17.0, right in v0.16.1),
  -26 for -27 and 2 for 0. Of v0.17.0's known issues this cures three: the cuts derived from an equation met only
  within the tolerance (in the known cases), the model that answered -24, and the one that answered 2.
  The cost: on the 240 models of the MIPLIB 2017 benchmark set (six seeds, 120 s, 4 threads), the time is 1.019
  times as long [1.001, 1.042], and 521 of 966 runs are solved instead of 525. neos-911970 is slower (4 of its 6 runs
  solved instead of 6), and see the known issue below. At a gap tolerance of 0, an objective can move by about 1e-6
  of its value, as the solution may now use the tolerance.
- **Known issue:** through the fix above, at a gap tolerance of 1e-6 (the benchmark's setting) neos-3402294-bobin is
  no longer solved in 120 s (14 to 27 s with v0.17.0 in the release comparison, three seeds); at the default gap of
  1e-4 it is still solved (deterministic runs, three seeds).
- **Models with very large numbers are solved more reliably** (default settings). The search drops a node when a bound
  computed from its linear program still holds after an allowance for rounding errors. On models with terms of 1e10
  and more that allowance could exceed what there was to prove, and nodes that were done stayed open: the solve ran to
  its limit, or ended without an answer. Such a bound is now evaluated again without rounding errors
  (`MILP_LP_SAFE_EXACT=2`, the default). `MILP_LP_SAFE_EXACT=1` also evaluates a proof that a node's linear program is
  infeasible (a Farkas ray) without rounding errors, and accepts it when only that evaluation proves it. It is not the
  default, because such proofs can close nodes that hold a feasible point whose integer variables are fractional by
  about 1e-8 (models with nearly parallel constraints and terms of 1e13: no solution found in the time limit, where
  v0.17.0 answered at once). `MILP_LP_SAFE_EXACT=0` restores v0.17.0's behaviour.
- **Known issue:** through this change the solver can take much longer on a model whose optimum meets a constraint only
  within the feasibility tolerance (1e-6) and which has very many solutions of nearly the same value, as two nearly
  parallel constraints can give (431077.99999997 x beside 431078 x). The node with the optimum now has a correct bound,
  slightly worse than the solution's value, so it is explored late. One generated model, solved before with
  `--deterministic` at 2 and 4 threads, now runs to its time limit there; a slightly changed copy of it does with
  `--no-presolve` at 1 thread.
- **Known issue:** on some models with nearly parallel constraints and very large coefficients, the solver can find
  the optimal solution at once and then fail to prove it: the solve runs to its time limit with the gap open, where
  v0.17.0 finished in a few nodes. The answer it reports is right. `MILP_LP_SAFE_EXACT=0` avoids it, at the cost of
  other models of this kind that v0.17.1 solves and v0.17.0 does not.
- **Known issue:** on some models with nearly parallel constraints and very large coefficients, a single-threaded
  solve can run to its time limit without finding any solution, where v0.17.0 finished in a few nodes. Running with
  more than one thread avoids it; `MILP_LP_LOGICAL_RANGE=0` also does, but brings back a wrong answer on other models.
- Fixed: the objective reported for a solution could differ from the solution's own when terms of about 1e12 and
  more cancel in it (an objective constant of 6.5e12: 0.15409 reported for a solution worth 0.15457). It is now
  summed without that rounding error, in the result, the solution file, the C and Python APIs and the incumbent
  callback; the search, the solution, the bound and the status are as before. On such a model the search still
  computes with the rounding, so an OPTIMAL result can now show a gap above the tolerance, or an objective slightly
  beyond its bound (the gap is the distance between the two, whichever side the objective is on).
  `MILP_OBJ_EXACT=0` gives the old sum.
- Fixed: a solution slightly worse than the optimum returned as optimal, or a bound slightly beyond it, when large
  objective terms cancel against a large objective constant (a generated model with a constant of 4.9e12: 242.3046
  for 242.3038). A variable with such a term (1e10 or more) and bounds close together is now solved as its distance
  from a whole number near them, so the search computes the objective at its own size. Other models are solved as
  before. `MILP_OBJ_SHIFT=0` gives the old behaviour.
- Fixed: the incumbent callback (C, C++ and Python) could be given a solution that violates the model, and then
  never be given the one the solve returns; a callback that stopped the solve on such a solution left it with none.
  Seen mostly on models with very large numbers. Every solution handed out is now checked first. The result of a
  solve that the callback does not stop is as before.
- Fixed: with several objectives, an incumbent callback that asked to stop on the last call of a stage was ignored:
  the later stages ran, with more calls, and the status was OPTIMAL. The solve now ends after that stage with its
  solution, and the status is INTERRUPTED (OPTIMAL if no stage was left).
- Fixed: with several objectives, an interrupt (Ctrl-C, `popso_interrupt`, Python's `interrupt()`) that came as a
  stage finished let the next stage start, which could call the incumbent callback again. The solve now ends after
  the finished stage with its solution, and the status is INTERRUPTED (OPTIMAL if no stage was left).
- Changed: the incumbent callback's last call is now always the solution the solve returns. It can be slightly worse
  than an earlier call, because the solution has passed a final check and cleanup; the calls before it strictly
  improve, as before. No call is made after the callback has asked to stop. `MILP_CB_CHECK=0` gives the old
  behaviour, for this and for the fix of the callback's solutions that violate the model.
- Changed: the conflict pool keeps its conflicts in one contiguous block of memory (`MILP_CONF_ARENA`, now on by
  default; `MILP_CONF_ARENA=0` restores the old layout): the same search and the same results, about 3% less time on
  models that use the pool heavily.

## v0.17.0 — 2026-12-09

A release of correctness fixes, mostly for models with very large numbers (coefficients, bounds or objective
constants of about 1e8 and more), where with default settings a worse solution could be returned as optimal or a
node holding the optimum closed. The causes cured: presolve implying a bound from a constraint's leftover rounding,
dropping a nearly cancelled coefficient, or substituting through an equation with a large factor; the LP stopping
above its optimum through rounding noise in its values or a repair blocked by a tiny entry, and the search then
fixing or closing on it; a Gomory cut's own rounding; objective comparisons whose margins ignored a large
constant; and nodes with every integer fixed whose remaining LP is badly scaled. Two of these wrong answers came
with this release's development and were never in a release; the others are older. Also fixed: an unbounded model
could end INF_OR_UNBD, an OPTIMAL answer could report a bound above its objective, and `--work-limit` did not stop
a deterministic solve inside the root. Models with ordinary magnitudes give the same answers: in deterministic
runs of the 240 models of the MIPLIB 2017 benchmark set against v0.16.1, 51 take another search path, none answers
wrong, and 95 are solved against 94 (measured before the last four fixes, which change the path of 9 of them).
Upgrading is recommended.

**Cost.** None measured: on the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads), the
time against v0.16.1 is 0.997 [0.981, 1.011] (the same), and 288 of 720 runs are solved against 287, with no wrong
answer.
That run measured the release candidate before its last four fixes; against it, this release takes another path
on 9 of the 240 models in deterministic runs and answers them alike.

**Known issues**, all on models with very large numbers unless said otherwise:
- A feasible model can still be reported INFEASIBLE, or the optimum lost, when a cut is derived from an equation
  that integer points meet only within the feasibility tolerance (1e-6), for example an equation with data of about
  1e9. `MILP_CUT_ROWTOL=1` (off by default) derives the cuts as if such rows were widened by the tolerance and cures
  the known cases, at about 4% more time on the MIPLIB 2017 benchmark set.
- The implied-bound cuts, and the variable bounds that c-MIR cuts and flow covers substitute, come from a
  difference of numbers as large as 2e9 divided by a coefficient as small as 1e-8; its rounding can move such a
  bound a few units past the optimum (no wrong answer of this kind is known). `MILP_IMPLBD_MARGIN=1` (off by
  default) relaxes them by the rounding error; it slows some models.
- The LP can still stop above its optimum, and the search lose the optimum, when the range of a variable with no
  bound on one side follows only from several constraints together: on constructed models only, none found in the
  MIPLIB 2017 benchmark set or the search fuzz tests. `MILP_LP_IMPLIED_PROP=1` (off by default) cures the known
  cases.
- A solve can end without an answer (NUMERIC): when no solution passes the final 1e-6 check because of rounding
  errors at large magnitudes, or when a proof of infeasibility does not verify (at times with the optimum as the
  solution). A model that refuses very many such points can run to the time limit. This is rare.
- Nonconvex quadratic models with variables that have no bound (any magnitudes): an unbounded model is mostly
  still not recognised as UNBOUNDED: the solve runs to its time limit with a finite point whose objective is below
  1e30. Of 600 random such models, 71 are unbounded: 61 ran to the time limit (objectives up to 9.8e29) and 10
  were reported UNBOUNDED. Read such an objective as unbounded, or give such variables bounds.
- `--deterministic` repeats its results on one platform, but the search path, and on models with very large
  numbers the answer, can differ between macOS on Apple silicon and Linux x86-64 builds.
- Presolve can still move a point of such a model across the 1e-6 tolerance, and the search can still lose the
  optimum at such magnitudes. The final check catches most such cases and solves the model again without presolve,
  but 20 generated models of the randomized scaled tests (constructed models with values of about 1e8 and more)
  still end with a worse value claimed as optimal; v0.16.1 answers every one of them wrong too. By cause:
  - presolve's probing, after coefficient lifting and sparsification, fixes a binary against the optimum when a
    row carries rounding at about 1e8 (5 models, misses of 6.7 to 68);
  - presolve's substitution carries an equation's recorded rounding, multiplied, into the rows it substitutes
    into (2 models, misses of 2.5 and 4);
  - presolve can merge two parallel constraints whose sides differ only within their own rounding, so that points
    that meet both exact constraints become feasible only within the tolerance (2 models, misses of 1 and 4).
    `MILP_PARALLEL_CROSS=1` (off by default) cures one of them: two parallel rows are merged only when their
    exact sides cross too;
  - presolve's probing can lift a constraint that only its own rounding keeps from being redundant (2 models, -3
    for -1 and 68.4 for -19.4). `MILP_LIFT_CARRY=1` (off by default) cures both: a row redundant within its
    tolerance and carried rounding is not lifted;
  - presolve rounds the bounds it derives for a group of variables of which exactly one is set with a tolerance
    of 1e-6 of the bound, not the rows' own (1 model, -15 for -20). `MILP_GROUP_TOL=1` (off by default) cures it;
  - the search reads a side of an integral constraint that lies within 1e-6 of an integer as it is (1 model, 1
    thread only, 2 for 0). `MILP_INT_ROW_SIDE=1` (off by default) cures it;
  - the LP stops above its optimum when the dual value of a constraint's slack has the wrong sign within the
    tolerance on the constraint's unbounded side (1 model, 36.0 for -21.4). `MILP_LP_LOGICAL_RANGE=1` (off by
    default) cures it;
  - the reported optimum misses the true one by an amount at the tolerance's scale (3 models: 2.9e-5 relative,
    6.2e-6 and 6.4e-6 absolute); seen with bounds tightened by presolve and with a start point that is feasible
    only within the tolerance;
  - after the search has closed, a late heuristic solution that is feasible only within the tolerance can become
    the incumbent and lower the reported bound to it (1 model, right-hand side of 1e8, miss 1.1e-4);
  - two models, cause not known: one at 1 thread only (-4.21 for -6.78), and one with nearly parallel
    constraints (-8.83 for -9.42).
- Two wrong answers that v0.16.1 did not give, both on generated models with very large numbers:
  - a model with presolve now hits the first issue above (a cut from an equation met only within the tolerance)
    and answers -24 for -25 at 4 threads and in deterministic mode: presolve's new pivot rule gives a different
    presolved model. `MILP_CUT_ROWTOL=128` (off by default) cures it, and so does `MILP_AGG_PIVOT=0`;
  - a model solved with `--no-presolve`: a node's LP point at the edge of the tolerance, below the proven bound, is
    accepted and the bound lowered to it (-0.0056 for 0; v0.16.1 answers within 2.2e-6). No switch cures it yet.
- Two generated models with very large numbers now end without an answer (NUMERIC) where v0.16.1 answered them.

**Changes in this release:**

- **Fixed: four wrong answers on models with very large numbers** (default settings; each variable set to 0
  restores the old behaviour of its part). Each answer was feasible, only worse than the optimum, and returned as
  optimal:
  - presolve could cut off the optimum of a model with a big-M equation of about 1e8 or more beside a continuous
    variable whose bound is of that size: after a constraint was combined twice with that equation, its remaining
    rounding error implied a bound on the continuous variable that cut the optimum. A generated model of the scaled
    fuzz tests answered 58.745 for 33.918; wrong since v0.15.2 or earlier (`MILP_PRESOLVE_CARRY_GAIN`: such a
    bound is not applied when the rounding the constraint carries reaches the old bound);
  - the search could lose the optimum through reduced-cost fixing when the LP stopped above its optimum with a
    variable at a large bound whose other side is unbounded and whose small reduced cost has the wrong sign: the
    LP's safe bound charged that reduced cost exactly what it dropped, so the LP passed as proven and its bound
    fixed a binary that the optimum needs. A generated model answered 447.85 for 430.838; wrong since v0.15.2 or
    earlier (`MILP_SAFE_HIDDEN`: the LP is repaired, and an LP still affected is not used for fixing);
  - the LP's repair of such a solve could step past a basic variable whose entry is below 1e-9 and be rejected, so
    the LP stayed above its optimum and the search closed a node that held the optimum: a generated model answered
    552.878 for 545.169 (`MILP_REPAIR_TINY_BLOCK`: such an entry now blocks the repair's step where it would push
    its variable past its bound). Never in a release: the threshold pivoting of this release exposed it;
  - presolve could cut off the optimum when a constraint reduced to one continuous variable took that variable's
    bound from sides that carry the rounding of earlier steps: a generated model answered -35.25 for -47.25
    (`MILP_SINGLETON_CARRY`: the bound is widened by that rounding). Never in a release: the threshold pivoting of
    this release exposed it.

  The same fixes cure six further generated models of these tests that answered worse than the optimum; five of
  them were wrong in v0.16.1 too. On the 240 models of the MIPLIB 2017 benchmark set, in deterministic runs, 9 take
  another path in the search and none is newly solved or lost.
- **Fixed: a node holding the optimum could end without a solution when every integer variable is fixed and a
  constraint is left with a single continuous variable of tiny coefficient** (default settings;
  `MILP_REDUCED_POINT=0` restores the old behaviour). The linear program scales such a constraint and holds it far
  tighter than the model's tolerance, so a point the model accepts was reported infeasible and the search could end
  at a worse objective. Such constraints now become bounds on their variable, and the point found is accepted only
  if it meets every constraint at the model's tolerance.
- **Fixed: a node holding the optimum could be closed as infeasible when every integer variable is fixed and
  the remaining linear program is badly scaled** (default settings; `MILP_REDUCED_TOL=0` restores the old
  behaviour). When the linear program of such a node fails numerically, the solver solves it again over the
  continuous variables alone, with the integers' contribution moved into the constraint sides. A constraint left
  with only tiny coefficients was then held to a tolerance far tighter than the model's, and a miss of about 1e-10
  counted as proof of infeasibility: the search could end OPTIMAL at a worse objective. Such constraints are now
  judged at the model's own tolerance, and an infeasibility verdict is taken only when it holds at that tolerance.
- **Fixed: a Gomory cut could remove the optimum through its own rounding error on models with entries near 1e9**
  (default settings; `MILP_GMI_ROUND=0` restores the old behaviour). A Gomory cut's right-hand side now covers its
  own rounding error.
- **Fixed: a worse solution could be returned as optimal on models whose objective has a large constant**
  (default settings; `MILP_REPAIR_MARGIN=0`, `MILP_OBJINT_MARGIN=0` and `MILP_OBJ_MARGIN=0` each restore the old
  behaviour of one part; seen with v0.16.0 and v0.16.1 too). The search and postsolve compared objective values
  with margins that did not fit models where a large constant, 1e9 and more, cancels a large part of the objective
  or dwarfs it. Most were 1e-6 of the objective counted with its constant, thousands of units on such a model, and
  a worse point passed as being as good as the best:
  - a point whose integers are integral only within the tolerance was taken when its exactly integral repair lost
    less than that margin. Three randomized models from presolve's tests (constants 4.6e9 to 6.7e10) answered
    6.4402 for the optimum 6.9949, 1.8112 for 2.0031, and at `--gap 0` -241889741.8 for -241889715.8
    (`MILP_REPAIR_MARGIN`; the LP correction below already cures the second);
  - with an integral objective, the search prunes the nodes that cannot beat the best solution by a whole unit,
    with a margin of 1e-6 that is lost to rounding once the objective's variable part reaches about 3e10. A
    benchmark model with one more integer variable, fixed at 1e12 and cancelled by the constant -1e12, answered
    1388 for 1387 without presolve (`MILP_OBJINT_MARGIN`; the margin is now 1e-13 of that part when larger);
  - a node closed as solved when the rounded point of its nearly integral LP solution came within the margin of
    the LP's bound, and postsolve's repair, polishing and rounding took points within it. A two-variable big-M
    model with the constant 1e12 answered 1e12 for 999999900001 at `--gap 1e-9` without presolve
    (`MILP_OBJ_MARGIN`).

  These margins now measure the objective without its constant (or with it, if that is smaller), never exceed the
  gap the answer claims, and keep the rounding error of the sums. No answer that was right changed in the search
  and presolve fuzz tests (three new seeds). No cost: on the 240 models of the MIPLIB 2017 benchmark set,
  deterministic, no run takes another path (T-0329, T-0331, T-0333, T-0337).
- **Fixed: the search no longer churns on integral nodes that only rounding keeps open** (default settings;
  `MILP_INT_CLOSE=0` restores the old behaviour). A node whose LP solution is integral and no better than the
  incumbent now closes as pruned when only the rounding of the objective's sums, or the rounding term of the safe
  dual bound, kept it open. On models with a large objective offset or large coefficients the search otherwise
  bisected a cheap general integer until its node limit: in the randomized scaled tests about 15 of 12000 models per
  seed ended at the node limit, now 0 to 4, and no test case goes from right to wrong. Such a node closes on the
  LP's optimal status and its verified integral point, not on the safe bound, so on badly scaled models an
  OPTIMAL answer holds there to the LP's accuracy. No model of the benchmark set changes (T-0211, T-0286).
- **Fixed: the LP could stop above its optimum, and the search lose the optimum, through rounding noise in one
  basic value on a model with large numbers** (default settings; `MILP_LP_REFINE=0` restores the old behaviour;
  a known issue of v0.16.1, seen with v0.15.2 and v0.16.0 too). At the LP's final optimality verdict the values of
  the basic variables come from the simplex's updates, and the check they pass is relative to each row's terms: in
  a row whose terms are about 5e9, a variable stood at 4.5e-6 instead of 0, and through a large cost the LP
  returned -65.75 instead of its optimum -82.14; the search closed the root above the integer optimum and returned
  a worse solution as optimal. The LP now computes each row's residual exactly at that verdict and corrects the
  basic values once by it when that lowers the objective. No answer that was right changed in the search and
  presolve fuzz tests (three new seeds; the two cases that differ are presolve faults that an imprecise reference
  solve had hidden). On the 240 models of the MIPLIB 2017 benchmark set (deterministic mode) 2 solves take a
  different path, both at the limit in either setting, and the same 94 are solved. The correction costs about 1%
  of the root LP's time on average; on the model where it costs most by count (neos-4647030-tutaki) the root's time
  is unchanged within noise (1.003 over six seeds).
- **Fixed: presolve could drop a nearly cancelled coefficient and relax its row far beyond the tolerance**
  (default settings; `MILP_SUBST_DROP_CAP=0` restores the old behaviour). Substituting a variable could leave a
  coefficient that cancelled to within 1e-9 of its terms but still moved the row by 0.0014 on a binary; presolve
  dropped it and a randomized test model ended at 76.45 for the optimum 77.45. Such a coefficient now stays when
  dropping it would relax the row by more than 1e-9. Three of the 240 benchmark models presolve differently
  (irish-electricity, radiationm40-10-02, uccase9) (T-0300).

- **Fixed: `--work-limit` now also stops a deterministic solve inside the root node.** Before, the work limit was
  first checked after the root. A root that cost more than the limit ran to its end or to the time limit, so the
  `Work:` line of such a run depended on the machine. On 11 of 85 symmetric MIPLIB models, `--work-limit 1e11`
  ran to the 300 s clock at 3 to 8 times the limit, in the first LP, the cut rounds, a root heuristic or the
  feasibility-jump helper's repair. These phases now check the deterministic work count:
  - the simplex iterations;
  - each cut round;
  - each root heuristic, and the sub-MIPs and their trees;
  - root strong branching;
  - the helper's sub-MIPs.

  A run that reaches the limit inside the root ends with `ITERATION_LIMIT`, at the same work in every run, and
  keeps the bound of the unfinished root. On the 11 models (2 threads), 8 now end within 1% of the limit. The
  other three end at 1.39 to 1.78 times it. On two of them the root heuristics run on two threads, and each
  thread may use all the work that was left. On the third the root waits for the helper's repair. Runs without
  `--work-limit`, and runs that are not deterministic, are unchanged.

- **Fixed: an unbounded model that has solutions could end INF_OR_UNBD instead of UNBOUNDED** (default settings;
  `MILP_ROOT_UNBD_FEAS=0` restores the old behaviour). When the first linear relaxation showed that the objective
  improves without limit before any solution was known, the solver stopped and could not tell "unbounded" from
  "infeasible". Whether a solution had already come in depended on thread timing: on one model, 1 to 3 runs in 10
  at 1 thread ended INF_OR_UNBD. The solver now looks for a solution first (a short search that ignores the
  objective) and answers UNBOUNDED when it finds one. Models with a finite optimum never reach this step, so
  nothing else changes.
- **Fixed: an OPTIMAL answer could report a bound above its own objective** (minimizing; below it when
  maximizing). When the final clean-up of the answer re-solves its continuous variables exactly and finds a
  better objective than the search's last solution, the answer took the better objective but kept the bound the
  search had closed at: one model ended OPTIMAL 545.7415168 with the bound 545.7446753. The bound is now the
  answer's objective in that case, in the log, the result and the API alike; status, objective and solution are
  unchanged (`MILP_POLISH_BOUND=0` restores the old bound).
- **Fixed: presolve switches now also reach the presolves inside the sub-MIP heuristics** (`MILP_PRESOLVE_OFF`,
  `MILP_PRESOLVE_ON`, `MILP_PROBING_EFFORT`, `MILP_PROBE_EXACT_SLACK`, `MILP_DUALBD_ROWEPS` and the other presolve
  variables). Those presolves ran with the built-in defaults whatever the environment said, so a switch documented
  as restoring the old behaviour (e.g. `MILP_PROBE_EXACT_SLACK=0`, `MILP_DUALBD_ROWEPS=0`) did not restore it
  there. With no variable set nothing changes; threshold pivoting (`MILP_AGG_PIVOT`) stays off in sub-MIP
  presolves, as it was measured.
- **Changed: presolve no longer substitutes a variable out of an equation when that magnifies the equation's
  tolerance more than 1000 times** (threshold pivoting, default settings; `MILP_AGG_PIVOT=0` restores the old
  behaviour, `MILP_AGG_PIVOT_MAX` sets the factor). Such a substitution adds the equation into the variable's
  other rows with a large factor, so a solution that holds the equation only to within 1e-9 can miss those rows
  by more than the tolerance, and the presolved model can cut off the optimum. On four models of the randomized
  tests (factors 1030 to 172766) presolve alone ended at a worse optimum; the solver still answered right there
  only because it checks the presolved search's answer and solves again without presolve. A two-variable equation
  now eliminates its other variable instead when that one is within the limit. The limit of 1000 is fitted to
  those four cases: the nearest one's factor is 1030, so it has almost no margin, and a criterion derived from the
  tolerances is to replace it. Of the 240 MIPLIB 2017 benchmark models, 13 presolve differently and none answers
  differently. Cost (six seeds, 4 threads): traininstance6 about 3.2x slower (16 s to 53 s; its presolved model
  keeps 2131 rows instead of 534), neos-2987310-joes 1.26x, neos-3083819-nubu unchanged; the other ten are not
  solved within the limits either way.
- **Changed: presolve finds again the equivalent variables it lost in v0.15.1** on models like neos-1445765
  (probing's equivalences use the exact propagation slack: `MILP_PROBE_EXACT_SLACK=2`, now the default;
  `=0` restores the old behaviour, `=1` also lets the liftings use it). Three of the 240 benchmark models
  change; neos-1445765 goes from unsolved in 120 s to about 18 s, the other two take the same time.
- **Changed: a solution that the presolved model refuses only by rounding is checked against the original
  model** (default settings; `MILP_INT_SLACK_ORIG=0` restores the old behaviour). The search may find a point
  whose integer variables are integral only to within the tolerance, and whose integers, once rounded, break a
  row of the presolved model. Such a point used to be refused. When it was the optimum, presolve alone ended at
  a worse solution, or reported the model infeasible. The solver still answered right only because it checks
  the presolved search's answer and then solves again without presolve. Now the solver rounds the integers and
  re-solves the continuous variables on the original model. It takes the point when the point holds there at
  its objective, and the answer's integers come out exactly integral. A point that would not improve on the
  incumbent is not checked. The cured cases are three randomized models from presolve's tests: one ended
  INFEASIBLE (optimum -18), the others at -18.5 for -23.5 and 8 for 10. With threshold pivoting on by default,
  presolve now keeps those optima itself. On the randomized tests the check also turns 103 presolve-alone
  answers that were right only to within the tolerance into exact ones. Of the benchmark models, one (dano3_5)
  takes a different path: about 8% slower over six seeds, solved in every one.
- **Changed: c-MIR knapsack cover tries on aggregations that cannot hold two binaries return early.** Results are
  unchanged, and the separator is about 10% faster on models like n5-3 (`MILP_MIR_KNAP_EXIT=0` restores the old path).
- **Cheaper c-MIR cut selection.** For each aggregated row, c-MIR tries several divisors and keeps the one whose
  cut is violated most. A bound on the violation, a few operations per divisor, now rules out the divisors that
  cannot give a violated cut before their cut is worked out (80% of them on six cut-heavy MIPLIB models). The
  cuts are bit for bit the same, and so are the iterations and the search (`MILP_MIR_SKIP=0` restores the old
  path). Time of the whole run, one thread, deterministic, three runs in each arm: pg -16%, tr12-30 -10%, mc11
  -6%, dano3_5 -5%, n5-3 -5%, swath1 -3%.

## v0.16.1 — 2026-12-07

A release of two correctness fixes, for two wrong answers with default settings that v0.16.0 named as known issues
and that are older than it. Presolve could answer INFEASIBLE on a feasible model with very large coefficients. A
nonconvex quadratic model with variables that have no bound could be answered OPTIMAL with the objective 1.8e308,
or lose a solution it had found. Upgrading is recommended.

**Cost.** None measured: in deterministic runs of the 240 models of the MIPLIB 2017 benchmark set against
v0.16.0, no model's search changed. 223 ran identically (the same nodes, LP iterations and answer); the other
17 stop at the time or memory limit unsolved in both versions, where the stopping point depends on timing.

**Known issues**, all on models with very large numbers unless said otherwise:
- A feasible model can still be reported INFEASIBLE, or the optimum lost, when a cut is derived from an equation
  that integer points meet only within the feasibility tolerance (1e-6), for example an equation with data of about
  1e9. `MILP_CUT_ROWTOL=1` (off by default) derives the cuts as if such rows were widened by the tolerance and cures
  the known cases, at about 4% more time on the MIPLIB 2017 benchmark set.
- The implied-bound cuts, and the variable bounds that c-MIR cuts and flow covers substitute, come from a
  difference of numbers as large as 2e9 divided by a coefficient as small as 1e-8; its rounding can move such a
  bound a few units past the optimum (no wrong answer of this kind is known). `MILP_IMPLBD_MARGIN=1` (off by
  default) relaxes them by the rounding error; it slows some models.
- The LP can still stop above its optimum, and the search lose the optimum, when the range of a variable with no
  bound on one side follows only from several constraints together: on constructed models only, none found in the
  MIPLIB 2017 benchmark set or the search fuzz tests. `MILP_LP_IMPLIED_PROP=1` (off by default) cures the known
  cases.
- The LP can stop above its optimum through rounding at values near 1e9: its updated values can carry an error
  that passes its checks, relative to rows with terms of about 1e9, and through a large coefficient moves the
  objective by whole units; the search can then lose the optimum (a generated model of the scaled fuzz tests, wrong
  in v0.15.2 and v0.16.0 too). `MILP_LP_REFINE=1` (off by default) refines the LP's values with an exact residual
  at its final verdict and cures the known cases.
- A solve can end without an answer (NUMERIC): when no solution passes the final 1e-6 check because of rounding
  errors at large magnitudes, or when a proof of infeasibility does not verify (at times with the optimum as the
  solution). A model that refuses very many such points can run to the time limit. This is rare.
- Nonconvex quadratic models with variables that have no bound (any magnitudes): an unbounded model is mostly
  still not recognised as UNBOUNDED: the solve runs to its time limit with a finite point whose objective is below
  1e30. Of 600 random such models, 71 are unbounded: 61 ran to the time limit (objectives up to 9.9e29), 8 were
  reported UNBOUNDED and 2 INF_OR_UNBD. Read such an objective as unbounded, or give such variables
  bounds. A few such models end without an answer (NUMERIC: 1 of the 600; on 400 of them v0.16.0 had 11; its
  solution misses a constraint by slightly more than the 1e-6 tolerance).
- Presolve can still move a point of such a model across the 1e-6 tolerance: the presolved model's optimum can
  then be one integer unit off, or lose the optimum. The final check usually catches the latter and solves the
  model again without presolve, but a few generated models ended with a worse value or INFEASIBLE.
- `--deterministic` repeats its results on one platform, but the search path, and on models with very large
  numbers the answer, can differ between macOS on Apple silicon and Linux x86-64 builds.

**Changes in this release:**

- **Fixed: presolve could declare a model infeasible although it has solutions, when an integer variable has a
  very large coefficient in a constraint** (default settings; `MILP_DUALBD_ROWEPS=0` restores the old behaviour).
  Presolve caps an integer variable whose cost pulls it down at the smallest value its constraints need, rounded
  up to an integer after allowing 1e-9 for rounding error. That 1e-9 was counted in the variable's units, so
  through a coefficient of 1.8e6 it let a constraint fall short by 1.8e-3, far beyond the feasibility tolerance:
  on the model where this was found, a need of 9.3e-10 was rounded down to 0, the variable was fixed at 0, and
  the model was declared infeasible (seen with v0.15.2 and v0.16.0). The allowance is now at most 1e-9 in each
  constraint's own units. In the presolve fuzz tests on three new seeds (29 tests, 12000 models each), 2 models
  that were wrongly declared infeasible are now solved right, and no answer that was right changed. No cost: on
  the 240 models of the MIPLIB 2017 benchmark set the presolved models are all unchanged (92 of them use this step).
- **Fixed: a nonconvex quadratic model with variables that have no bound could be reported OPTIMAL with the
  objective 1.8e308, or end without an answer (NUMERIC) although it has a finite optimum** (default settings;
  `MILP_INC_FINITE=0` restores the old behaviour; a known issue of v0.16.0). On such models the search can follow
  a variable with no bound to astronomically large values, and it took solutions there: one at 1.8e308 (the largest
  number a double holds, which still counts as finite) ended the search and was reported as the optimum of a model
  that is unbounded, and on a model with the optimum 8 a solution at 6e307, which met the constraints only within
  the allowance for rounding errors at that size, replaced the solution 8 and was then refused by the final check.
  The search now takes no solution with a value that is not finite or at 1e30 or beyond, nor one whose objective
  is not finite or improves beyond 1e30 (below -1e30 when minimizing, above 1e30 when maximizing) while a variable
  with a cost has no bound in the improving direction; no answer carries such a solution. Other objectives beyond
  1e30 are taken as before: one that the variables' bounds limit, or one beyond 1e30 on the worse side (a covering
  model with costs of 1e29 answers OPTIMAL 1.1e31, as with `MILP_INC_FINITE=0`). Where the search refuses a node's
  own solution, it answers neither OPTIMAL nor INFEASIBLE: a model whose optimum lies beyond 1e30 along a variable
  with no bound may end NUMERIC, and the log counts the refused solutions. On 400 random such models (two
  seeds) the wrong OPTIMAL (1 model) is gone, the models that ended NUMERIC fall from 11 to 1, and no answer that
  was right changed; on 400 random nonconvex models with bounds nothing changed. No cost: on the 240 models of the
  MIPLIB 2017 benchmark set no solve changed (deterministic mode), and the search fuzz tests give the same results.
  An unbounded nonconvex model is still not recognised as UNBOUNDED: the solve runs to its time limit, now with a
  solution whose objective is below 1e30.
- **New switch, off by default: `MILP_LP_IMPLIED_PROP=1`.** When a variable with no bound on one side has a reduced
  cost inside the tolerance, the LP measures how far it could move by the bound that its constraints imply. Until
  now only a bound from a single constraint was found; when the range follows only from several constraints
  together, the variable counted as moving one unit, and the LP could stop above its optimum. The switch finds such
  bounds by propagating bounds through all constraints and cures the two constructed models where this was seen
  (with presolve, which removes such a variable there, they were already right). It stays off because the case was
  not found anywhere else: in the root LPs of the 240 models of the MIPLIB 2017 benchmark set and 119 test models
  (1.7 million LP solves) it changes no LP by more than the tolerance, and in the search fuzz tests (18 million LP
  solves) the case does not occur, while the propagation costs time where it runs (8 s of a 35 s root on
  neos-2746589-doon).
- **Known issue (still open): a feasible model can be reported INFEASIBLE, or a worse solution returned, when a
  cut is derived from an equation that integer points meet only within the feasibility tolerance (1e-6)**
  (v0.15.2's first known issue, its cut half). Gomory and c-MIR cuts from such a row can remove every integer
  point that satisfies it only within the tolerance. `MILP_CUT_ROWTOL=1` (off by default) builds every cut to
  stay valid for all points that the source rows' tolerances admit, and fixes such cases: in the search fuzz
  (presolve off, six seeds of 12000 models in 7 families, with and without `MILP_LMIP=0`), the Gomory, c-MIR,
  cover and clique cuts that removed the known optimum go from 34 to 2, and the wrong answers from 166 to 148.
  It stays off because it costs time: on the MIPLIB 2017 benchmark set (102 models, three seeds, 120 s,
  4 threads), the time is 1.037 [1.003, 1.079] and 281 runs are solved against 286 (neos-3402294-bobin 21 s
  against the time limit, nw04 1.5 times slower; swath3 a third faster). No wrong answer was seen with either
  setting there. (T-0178, T-0194)

## v0.16.0 — 2026-12-07

A release of correctness fixes: more wrong answers and hangs with default settings on models whose coefficients,
bounds or values reach about a million and more. On such models the solver could return a worse solution as
optimal or report a feasible model INFEASIBLE, and an LP could cycle without end (seen on macOS on Apple silicon).
On any model, `--deterministic` with two or more threads could give different results from one run to the next.
Models with ordinary magnitudes give the same answers; some of them take another search path. Upgrading is
recommended.

**Cost.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds, 120 s, 4 threads), the time against
v0.15.2 is 0.995 [0.985, 1.004], and the solved count is within noise (283 against 287 of 720 runs), with no wrong
answer. In deterministic runs, 47 of the 240 models take a different path, and the same 94 are solved.

**Known issues**, all on models with very large numbers unless said otherwise:
- A feasible model can still be reported INFEASIBLE, or the optimum lost, when a cut is derived from an equation
  that integer points meet only within the feasibility tolerance (1e-6), for example an equation with data of about
  1e9. `MILP_CUT_ROWTOL=1` (off by default) derives the cuts as if such rows were widened by the tolerance and cures
  the known cases, at about 4% more time on the MIPLIB 2017 benchmark set.
- The implied-bound cuts, and the variable bounds that c-MIR cuts and flow covers substitute, come from a
  difference of numbers as large as 2e9 divided by a coefficient as small as 1e-8; its rounding can move such a
  bound a few units past the optimum (no wrong answer of this kind is known). `MILP_IMPLBD_MARGIN=1` (off by
  default) relaxes them by the rounding error; it slows some models.
- The LP can still stop above its optimum, and the search lose the optimum, when the range of a variable with no
  bound on one side follows only from several constraints together.
- A solve can end without an answer (NUMERIC): when no solution passes the final 1e-6 check because of rounding
  errors at large magnitudes, or when a proof of infeasibility does not verify (at times with the optimum as the
  solution). A model that refuses very many such points can run to the time limit. This is rare.
- Nonconvex quadratic models with variables that have no bound (any magnitudes): the search can follow such a
  variable to astronomically large values (1e149 to 1e308). An unbounded model is not recognised as UNBOUNDED: the
  solve runs to its time limit with such a point, ends without an answer (NUMERIC), or reports OPTIMAL with the
  objective 1.8e308 (1 of 200 random such models; v0.15.2 did so on 2). A model with a finite optimum can end
  without an answer (NUMERIC) where v0.15.2 stopped at its time limit with the solution (1 of the 200): a point at
  such values is accepted during the search and refused by the final check. In all, 5 to 7 of the 200 end NUMERIC,
  against 2 to 3 with v0.15.2. Give such variables bounds, and read an objective beyond 1e30 as unbounded.
- Presolve can still move a point of such a model across the 1e-6 tolerance: the presolved model's optimum can
  then be one integer unit off, or lose the optimum. The final check usually catches the latter and solves the
  model again without presolve, but a few generated models ended with a worse value or INFEASIBLE.
- `--deterministic` repeats its results on one platform, but the search path, and on models with very large
  numbers the answer, can differ between macOS on Apple silicon and Linux x86-64 builds.

**Changes in this release:**

- **Fixed: a solve could run until its time limit, or for ever without one, when an LP of the search kept
  swapping the same two variables in and out of its basis** (default settings; `MILP_LP_CYCLE_EXIT=0` restores the
  old behaviour). On a badly scaled cut row (coefficients near 7.5e5 on integers up to 4.8e6), every swap's
  rounding error left one of the two variables just outside its bounds, so the dual simplex undid the swap on the
  next step and never stopped; a time limit ended such a solve, a node limit did not. Whether a model runs into
  such a cycle depends on the rounding of the platform: the model where this was found cycles on macOS on Apple
  silicon with v0.11.1, v0.12.0, v0.13.1 and v0.15.2 (not with v0.11.0), and not on Linux x86-64. An LP that
  comes back to exactly the same basis and values 100 times in a row now gives up as a numerical failure, and the search recovers the node as it does after any other LP failure. On the model where
  this was found, the solve now finishes optimal in 5 nodes and 0.06 s; before, it stopped at its time limit at
  the third node. No cost measured: on the 240 models of the MIPLIB 2017 benchmark set, deterministic, no run
  takes another path because of it (one, swath3, differed between the two runs, and differs the same way between
  repeat runs without the change), and the work over all 240 is 1.000; the fuzz tests are unchanged.
- **Fixed: the LP could still stop above its optimum on models with large numbers when several variables with
  shorter ranges together made the difference, and a worse solution could be returned as optimal** (default
  settings; `MILP_LP_RANGE_REPAIR=1` restores the old behaviour). v0.15.2's check of each optimal LP against the
  bound its own duals prove re-solved the LP only where a single variable's range was long enough to explain the
  difference inside the dual tolerance. It now re-solves wherever all the variables' ranges together explain it,
  and it solves again every proof of infeasibility the LP could not verify; the result is kept only under the same
  tests as before. This is v0.15.2's opt-in `MILP_LP_RANGE_REPAIR=2`, now the default, and it fixes the second
  half of v0.15.2's second known issue (the first, a range that follows only from several constraints together,
  remains). The search's log (verbosity 1) has a line, "LP range repair, wider form: …", that counts its attempts.
  In the scaled presolve fuzz on three new seeds (17 families, 36000 models each), 9 cases that failed are now
  right, and no answer that was right became wrong; in the search fuzz one case that failed a check now passes, the
  others fail as before, and 561 fewer solves end with a limit status instead of an answer, of 72000 in the family
  concerned. Of 1041 stored models with large numbers, solved with and without presolve, 6 wrong answers are now
  right and none that was right changed. Cost: on the 240 models of the MIPLIB 2017 benchmark set, deterministic,
  25 took another path on an earlier build (13 of them unsolved either way), 94 are solved either way, and the
  work over all 240 is 1.000 [0.999, 1.000]; with the current code, none of the 30 models that took another path
  in this or an earlier measurement does so before the time limit. On 27 of them (three seeds, 120 s, earlier
  build), the time is 1.014 [0.999, 1.041], and 15 runs are solved in both settings.
- **Fixed: fewer solves end without an answer (NUMERIC) on models with very large numbers since v0.15.2**
  (default settings; `MILP_LP_IMPLIED_RANGE=1` restores v0.15.2's behaviour). Since v0.15.2 the LP refuses a proof
  of infeasibility that relies on a variable with no bound on one side moving only a short way when one of its
  constraints lets it move far, and tries to repair the LP with primal simplex steps. In that repair, such a
  variable could take its whole range in one step, past a constraint whose coefficient in it was below the
  simplex's pivot threshold (1e-9 of the variable's largest coefficient). The repaired point broke that
  constraint and was rejected, so the LP ended NUMERIC, the search gave up the node, and the solve ended NUMERIC,
  at times with the optimum as its solution. In that repair, every coefficient of such a variable may now stop its
  step. In the scaled presolve fuzz (`timewindow` family, 36000 models on three seeds, solved without presolve),
  the solves that end NUMERIC fall from 182 to 147, with no wrong answer (131 with `MILP_LP_IMPLIED_RANGE=0`, the
  behaviour before v0.15.2, which also gave 9 wrong answers). A model that v0.15.2 ended NUMERIC at default settings, with the
  optimum as its solution, now ends OPTIMAL. The other 16 families of that fuzz and the search fuzz are
  unchanged. This narrows v0.15.2's known issue of solves ending NUMERIC where v0.15.1 answered; the cases left
  need a variable's range that follows from several constraints together, or are in the root LP's proof. Cost:
  none measured; on the 240 models of the MIPLIB 2017 benchmark set, deterministic, no run takes another path.
- **Fixed: `--deterministic` with two or more threads could give different node counts and results from one run
  to the next** (since v0.10.0). The search keeps a cut deleted from its node cut pool for as long as the saved
  warm-start basis of an open node refers to it. When one thread dropped the last such basis while another thread
  saved a new basis that still used the cut, the order of the two decided whether the cut was kept, and with it
  whether a later node started its LP from that basis or from scratch. From there the search took another path:
  glass4 at two threads stopped at the same work limit after 873265 or 797217 nodes, depending on the machine's
  load. The thread that saves the basis now keeps the cut, so both orders end the same. The same cold start also
  happened, reproducibly, in the default mode and at one thread, when a cut deleted while no saved basis referred
  to it was needed later; that is gone too. Deterministic runs that never reached such a node keep their counts.
  The log at verbosity 2 has a new line, "cut pool holds: …", that counts the cuts kept this way and any node
  that still started without its cut (none expected).
- **Fixed: a feasible model could be reported INFEASIBLE, or a worse solution returned as optimal, when an LP of
  the search had solutions only within the feasibility tolerance** (default settings; `MILP_FARKAS_TOL=0` restores
  the old behaviour). The dual simplex closed such an LP on a proof of infeasibility that holds for the exact
  constraints but not once they are relaxed by the feasibility tolerance (1e-6) that the rest of the solver
  accepts. The search then closed a node or a strong-branching child that held the optimum, on models whose
  optimum meets some constraint only within the tolerance: with default settings, models with large numbers whose
  rows presolve's rounding left short by less than 1e-6; with presolve off, also small models of ordinary
  magnitudes that are feasible only within the tolerance. Such an LP is now solved again with the bounds of its
  continuous variables widened by less than the tolerance, and its solution is used when every variable stays
  within the tolerance of its bounds; integer variables keep their bounds. The search's log (verbosity 1) has a
  new line, "Farkas within tolerance: …", that counts such LPs. This is v0.15.2's opt-in `MILP_FARKAS_TOL=2`, now
  the default. Of v0.15.2's first known issue, it fixes the LP's proofs; a cut derived from an equation that
  holds only within the tolerance can still lose the optimum. In the scaled presolve fuzz on three new seeds (17
  families, 36000 models each), 10 cases that failed are now right, and no answer that was right became wrong;
  the search fuzz is unchanged. Cost: on the 240 models of the MIPLIB 2017 benchmark set, deterministic, 21 take
  another path, 94 are solved either way, and the work over all 240 is 1.001 [0.999, 1.003]. On those 21 (three
  seeds, 120 s), the time is 0.995 [0.980, 1.010]: 18 runs are solved against 19, with glass4 solved once more
  and mas74, which takes about the time limit, twice less.
- **Fixed: a worse solution could be returned as optimal when a variable with no bound on one side had a reduced
  cost below 1e-11 at a node's LP** (default settings; `MILP_LP_LAGR_RANGE=0` restores the old behaviour). The dual
  simplex stops an LP as soon as its objective passes the incumbent's cutoff. That stop is confirmed by a
  Lagrangian bound, which counted such a variable's tiny reduced cost as zero, with a small charge scaled by its
  current value and finite bounds. That charge does not bound the variable's share of the objective when the
  variable can grow without limit and takes a large value at the optimum. The node then closed on a bound above the
  optimum. In the search fuzz, two models with a free variable at about 1e9 returned -9 for the optimum -10, with
  presolve off and the Local MIP heuristic off (`MILP_LMIP=0`, which otherwise finds the optimum first). No case is
  known with default settings. Such a variable now takes its term at the bound that one of its constraints implies
  on that side, and the stop is refused where no constraint implies one, so the LP is solved on. On three new
  seeds of the search fuzz (7 families, 12000 models each, with and without `MILP_LMIP=0`), 3 cases that failed
  are now right or end with a limit status, and no right answer became wrong. 79 more solves end with a limit
  status (NUMERIC) instead of an answer, of about 68000 in the family concerned. Cost: on the 240 models of the
  MIPLIB 2017 benchmark set, deterministic, 13 take another path, 94 are solved either way, and the work over all
  240 is 1.001 [0.999, 1.004]. On those 13 (three seeds, 120 s), the time is 0.978 [0.920, 1.019], and 9 runs are
  solved against 8. pk1 is 1.13 times slower (about 1.25 times the work), and swath3 is about a third faster.
- **Fixed: the search could learn a conflict constraint that removes the optimum when a variable with no bound on
  one side had a tiny coefficient in it** (default settings; `MILP_CONFLICT_FREEDROP=0` restores the old
  behaviour). When a node's LP is infeasible or cannot beat the incumbent, the search combines the LP's constraints
  into a conflict constraint and uses it in the rest of the tree. A term whose coefficient was below 1e-11 of the
  largest was left out as round-off when its variable had no bound on the side the constraint needs. When the
  coefficient is the variable's real reduced cost and the variable takes a large value at the optimum, the
  constraint without that term removes the optimum, and a worse solution can be returned as optimal. No wrong
  answer is known with default settings: in the search fuzz (presolve off), such constraints removed the optimum
  of two models whose answers stayed right, and with a cut setting under development a model with a free variable
  at about 1e9 returned -13.0 for the optimum -18.4. Such a term is now left out only when it is the residue of a
  cancellation (below 1e-13 of the sum of the magnitudes it came from); otherwise it stays in the constraint, or
  the constraint is not learned. The search's log (verbosity 1) has a new line, "Conflict proofs keeping a tiny
  term on an unbounded column: …", that counts them. On nine seeds of the search fuzz (7 families, 12000 models
  each, with and without `MILP_LMIP=0`), 4 cases that failed a check now pass, and no right answer became wrong.
  Cost: on the 240 models of the MIPLIB 2017 benchmark set, deterministic, 7 take another path (5 of them stop at
  the work limit either way), 89 are solved either way, and the work over all 240 is 1.000 [0.999, 1.000].
- **Fixed: a solve with a time, node or work limit could end with no solution, or run more nodes than its node
  limit, when the solver set aside the answer found on the presolved model and solved the model again without
  presolve** (default settings). The solver does this when the solution found on the presolved model does not hold
  on the original model, or when the presolved search rejected a better point that does hold on it. That second
  solve started only from the user's starting solution, if any, and had a node limit of its own: a limit reached
  before or during it could end the solve with no solution although the first search had found one, the node
  limit was in effect counted twice, and only the second solve's nodes were reported. The second solve now starts
  from the first search's solution (mapped back to the original model, and repaired where it misses a
  constraint), returns that solution with the limit's status when no time, nodes or work are left, gets only what
  is left of the node limit, and reports the nodes and LP iterations of both searches. This path is rare.
- **Fixed: on constraints whose terms reach about 1e13, the answer could differ between x86-64 and arm64 builds and
  be worse than the best solution within the check of rounded integers** (default settings, v0.15.2's known issue;
  `MILP_INT_SLACK=3` is the new default, `=2` restores v0.15.2's check). v0.15.2 checked a solution's rounded
  integers against each constraint within the rounding error the constraint's terms can carry (about 0.1 on such a
  constraint), but the LP's solution itself still to within 1e-6, where such a sum cannot be computed to better
  than about 0.004. LP solutions one or two rounding steps past such a constraint were then dropped as infeasible
  without the search excluding their integer values, and a worse solution taken within the allowance closed the
  tree: the known test model answered 0 on x86-64 and -1 on arm64. Now the LP's solution is checked with the same
  allowance as its rounded integers. When rounding its integers breaks, beyond the allowance, a constraint that the
  LP's solution meets only within the allowance, the search branches to exclude those integer values; and it no
  longer branches on an integer column that is only a few rounding steps from its integer. The test model now
  answers -1 on both platforms, with and without presolve. 240 set, deterministic, against `=2`: no run changed
  (224 identical, 16 unsolved by both at the time or memory limit), 94 solved in both, no wrong answer. In the
  search fuzz (six seeds, both `MILP_LMIP` settings) the failing cases are the same. In the scaled presolve fuzz
  (seeds 1430001-1430003) the failures went from 205 to 203 (arm64) and from 209 to 207 (x86-64), with no new
  wrong answer (one x86-64 case is newly counted: its presolved search runs the same at both settings and ends 1.0
  worse, and only now does the comparison solve without presolve give a verdict; the full solve, which re-solves
  it without presolve, answers it right at both). `near_integral` failures 2, 1 and 5 became 1, 0 and 5, and the
  models of that family ending NUMERIC 17, 11 and 12 became 3, 1 and 1. Of T-0124's 1746 `lift_round` models,
  1745 are right without presolve and 1746 with it, as before. A reported solution may now miss such a
  constraint by up to that allowance. (The scaled presolve fuzz figures were measured with the fuzz's judge before
  T-0152's; under the current judge both settings fail the same 37 cases.) (T-0172)
- **Fixed: a worse solution could be returned as optimal on models with variables whose values are about 1e8 or
  larger** (default settings; `MILP_TMIR_DROPVAL=0` restores the old behaviour). The cuts read from the simplex
  tableau (tableau c-MIR) left out an entry of about 1e-14 when its variable had no bound on the side the cut
  needed. With the variable at 1e8 or more, the term it stood for is 1e-5 to 1e-4, and the cuts built on that row
  were violated by the optimum by as much. The search then closed the part of the tree that held the optimum: in
  the search fuzz, with presolve off, three models returned -11050.48 for the optimum -17516.45, 0 for -9, and
  10.188 for 10.062. Such an entry is now left out only when its term at the LP's solution is at most 1e-9;
  otherwise it stays in the cut's row, and a variable with no bound on either side then gives no cut. On three new
  seeds of the search fuzz (7 families, 12000 models each, with and without `MILP_LMIP=0`), 3 failing runs now
  pass, among them two wrong answers (one model, both settings), and no run that passed now fails. Cost: none
  measured. On the 240 models of the MIPLIB 2017 benchmark set, deterministic, no search changed: 16 models that
  stop at the work limit either way count slightly more work (less than one part in a million) for the same nodes,
  LP iterations, solution and bound; the same 89 are solved, and the work over all 240 is 1.000. These numbers were
  measured before several of the other changes above. A second rule, for the implied-bound cuts and the variable
  bounds that c-MIR cuts and flow covers substitute, stays off (`MILP_IMPLBD_MARGIN=1` turns it on): those bounds
  come from a difference of numbers as large as 2e9 divided by a coefficient as small as 1e-8, and its rounding can
  move a bound up to 8 units past the optimum (no wrong answer of this kind is known); the switch relaxes the
  difference by its rounding error first. It slowed several benchmark models, and one stored test model that solved
  in 2 nodes no longer finished within 60 s.

## v0.15.2 — 2026-12-05

A patch release: fixes for wrong answers with default settings on models whose coefficients, bounds,
right-hand sides or objective constants reach about a million and more. On such models the solver could return a
worse solution as optimal, or call a feasible model infeasible or a bounded model unbounded. Models with ordinary
magnitudes run as in v0.15.1, except where the entries below say so. Upgrading is recommended.

**Cost.** On the 240 models of the MIPLIB 2017 benchmark set (three seeds), the time against v0.15.1 is 0.997
[0.989, 1.006], and the solved count is within noise (289 against 292 of 720 runs). In deterministic runs, about 50
of the 240 models take a different path, and one more model is solved (dano3_5).

**Known issues**, all on models with very large numbers; none is known on the benchmark sets:
- A feasible model can still be reported INFEASIBLE, or a worse solution returned, when the LP's proof of
  infeasibility, or a cut derived from an equation, holds only within the feasibility tolerance (1e-6).
  `MILP_FARKAS_TOL=2` (off by default, see below) treats the LP's proofs.
- The LP can still stop above its optimum, and the search lose the optimum, when the range of a variable with no
  bound on one side follows only from several constraints together, or when several variables with shorter ranges
  together make the difference (`MILP_LP_RANGE_REPAIR=2`, off by default, re-solves the latter).
- A solve can end without an answer (NUMERIC) where v0.15.1 answered: when no solution passes the final 1e-6 check
  because of rounding errors at large magnitudes, or when a proof of infeasibility no longer verifies. A model that
  refuses very many such points can run to the time limit. This is rare.
- Presolve can still move a point of such a model across the 1e-6 tolerance: the presolved model's optimum can
  then be one integer unit off, or lose the optimum. The final check usually catches the latter and solves the model
  again without presolve, but a few generated models ended with a worse value or INFEASIBLE.
- On constraints whose terms reach about 1e13, where double precision cannot resolve a sum below about 0.01, the
  answer with the new default check of rounded integers (`MILP_INT_SLACK=2`, below) can differ between x86-64 and
  arm64 builds, and can be worse than the best point within that check's rounding allowance. One test model is
  known: optimal value -1 on arm64 and 0 on x86-64; it has no solution in exact arithmetic. `MILP_INT_SLACK=0`
  gives the old behaviour there. Being worked on.

**Changes in this release:**

- **Fixed: the LP could stop above its optimum when a variable with no bound on one side has a reduced cost inside
  the dual tolerance and a constraint lets it move far** (default settings, with presolve and without;
  `MILP_LP_IMPLIED_RANGE=0` restores the old behaviour). The dual simplex stops when every reduced cost is within
  the dual tolerance (1e-7). Its checks measured a variable at its bound, with no bound on the side it would move
  to, as able to move max(1, |x|) units. A reduced cost of -2.8e-8 then counted as a gap of 2.8e-8, while one
  equation let the variable move 4.9e5 units and the LP's value stood 0.0139 above its optimum. The range repair
  stayed silent, the LP's proven bound was the value itself, and an infeasibility proof could pass the same way.
  In the search, such an LP closed a branch that held the optimum (a strong-branching child, a node, a
  reduced-cost fixing), and a worse solution was returned as optimal. Now these checks measure such a variable up
  to the bound that one of its constraints implies from the other variables' bounds, with a bound on the rounding
  errors. The repair then re-solves, the proven bound counts the hidden objective, a proof that relies on it is
  refused, and the repair's clean-up no longer stops on a direction that a constraint bounds as if it were a ray.
  In the search fuzz on three seeds, the cases whose answer or proofs cut off the planted optimum fell from 21063
  to 217, with no new wrong answer. In the scaled presolve fuzz (`timewindow`, 36000 models on three seeds, with
  presolve, one thread), 12 models that returned a worse solution as optimal are now right, and 2 end NUMERIC
  with the optimum as their solution. In the other 16 families, every answer with presolve is unchanged.
  MIPLIB 240 set, deterministic: all 240 runs identical. Known issue: on models with very large numbers,
  a solve may now end without an answer (NUMERIC) where its proof of infeasibility no longer verifies. This is
  rare, and it never gave a wrong answer in our tests (T-0151).
- **Fixed: a bounded model could be reported UNBOUNDED when a column with large coefficients holds another
  column in a row** (default settings, v0.14.0 to v0.15.1). The check of the LP's unbounded ray took its entries
  below 1e-9 of the largest as zero, even when such an entry was what kept a row satisfied: for example, a binary
  moving by 2.7e-10 with a coefficient of 2e9 against a free column with a coefficient of 0.5, or, after presolve,
  binaries moving by 8.7e-10 with a coefficient of 13728 against a column with a coefficient of 1.2e-5. Such an entry
  now refuses the ray, and the simplex goes on with that variable as a blocker. `MILP_UNB_RAY_OLD=1` restores the
  old rule (T-0147, T-0156).
- **Fixed: Presolve: an aggregation or substitution no longer drops a coefficient that cancels to within 1e-14
  of its terms when the term it leaves out exceeds 1e-9** (the row was not relaxed, which could cut off the
  optimum); a column is taken as implied integer only when its summed distance from an integer is at most 1e-9
  (`MILP_PRESOLVE_OFF=subst_keep`, `implint_frac` restore the old behaviour) (T-0138).
- **Fixed: a worse solution could be returned as optimal when the objective has a large constant**
  (default settings, also without presolve, since v0.5.0). The search discarded parts of the tree that could
  improve the best solution by less than 1e-9 of its objective value, but measured that value without the
  objective's constant. When the variable terms and the constant are both large and cancel (variables with
  large lower bounds, such as quantities near 1e8 with costs near 1000, and a constant of the opposite sign,
  given in the model or made by presolve from fixed variables), the objective is small but the allowance was
  not: 86 at an objective value of 14.7, and the solver stopped at 14.68 while the optimum was 2.6. The
  allowance is now 1e-9 of the objective value with its constant (and never more than before).
- **Fixed: Presolve: a forcing row with a slack below the tolerance no longer fixes a costed continuous column at its
  bound** where the optimum puts it just off it (the optimum could be off by |c| s / |a|, e.g. 1.4e-4). The column
  is fixed where the row is exact, or the row is not forced. `MILP_PRESOLVE_OFF=forcing_price` restores the old rule.
- **Fixed: the LP could stop short of its optimum on models with large magnitudes and report it as optimal**
  (default settings). When the optimum moves a continuous variable over a long range (a million units and
  more) at a reduced cost inside the dual tolerance, the simplex stopped at a worse point and called it optimal.
  With a large objective constant, the check against the LP's own proven (safe) bound missed it, and a worse
  solution could be returned as optimal. In the same way, a node LP with every integer fixed could end in an
  infeasibility proof that did not hold. The LP now checks each optimal result against what its duals prove,
  relative to the objective's displayed value. Where the two disagree and a single variable's range is long
  enough to move the value by more than the default gap (1e-4) inside the dual tolerance, it re-solves with
  the dual tolerance scaled to the variables' ranges. It keeps the result only if the two then agree; otherwise
  the search uses the proven bound. `MILP_LP_RANGE_REPAIR=0` turns this off. `MILP_LP_RANGE_REPAIR=2` (off by
  default) also re-solves where only many shorter variables together cause the difference.
  A side effect until the search is fixed as well: on models with coefficients of 1e8 and more on integer
  variables, the answer can now be a point that is integral only within the integrality tolerance (1e-6), where
  before it was the exact optimum. A binary at 1 - 3.5e-9 with a coefficient of 4e8 gives its constraint 1.4
  units of room that the rounded point does not have. The search accepts such points today. Before this fix,
  the LP's wrong value often kept the search away from them, so those old answers were right by luck.
- **Fixed: presolve could call a model with an optimum unbounded over a rounding error in the objective**
  (default settings, since v0.1.0). When presolve replaces a variable by others through an equation, it moves
  the variable's cost onto them. A cost that cancels exactly could be left at its rounding error: replacing y
  in -0.4 x - 0.2 y = -0.25 gave x the cost 6 - 3 * -0.4 / -0.2 = -8.9e-16, and x, with no upper bound and
  no constraint left to hold it, was taken as unbounded. The solver, its sub-MIPs and restarts then searched
  the model without presolve, so the answer was right (-6.25) but the reductions were lost. A cost within
  1e-14 of its terms is now 0 (MILP_PRESOLVE_OFF=cost_cancel keeps the rounding error).
- **Fixed: presolve could round an integer variable's bound past the optimal solution** (default settings,
  v0.7.1 at least). Presolve derives bounds from the constraints and rounds an integer variable's bound to a whole
  number, allowing for the feasibility tolerance. After presolve has eliminated a variable through a large
  equation, the constraints it went into also carry that equation's tolerance times the factor of the
  elimination, and the rounding did not allow for it: 0.038 carried into a constraint whose coefficient was
  0.0232 made x <= 137.9 into x <= 137 where the optimal solution has x = 138, and INFEASIBLE was returned for
  the optimum -14. The rounding now allows for what the constraint carries, and so does the test that fixes
  every variable of a constraint with no room left.
- **Fixed: probing could call a feasible model infeasible over presolve's rounding** (default settings, since
  v0.5.0). Probing tries each binary variable at 0 and at 1 and calls the model infeasible when both fail. It
  tested the constraints with the bare tolerance, while the steps before it had already moved their right-hand
  sides by rounding errors that presolve itself allows: 17.03 x + 8.515 y = 103751810.80924606, off by 1.04e-6 at
  the optimal solution after steps at 2e9, failed at both values of y, and INFEASIBLE was returned for the
  optimum 58.75. Probing now allows each constraint the same as presolve does.
- **Fixed: presolve could fix the variables of a constraint whose room mattered elsewhere** (default
  settings, since v0.5.0). A constraint is taken as forcing (every variable at the bound that minimizes or
  maximizes its activity) when the room it has left is within the feasibility tolerance, in the constraint
  and in each variable's units. But a variable that moves by that little can still move another constraint
  where its coefficient is large: x + y >= 999.9999991 fixed x at 1 where the optimal solution has
  x = 0.9999991, and in 1e5 x + w <= 100000.95 the difference of 0.09 cut off w = 1, so 0.999 was returned for
  the optimum -0.001. The room times the variable's largest coefficient in its other constraints must now be
  within the tolerance too.
- **Fixed: two presolve steps could move a feasible model past its tolerance** (default settings, since
  v0.5.0). Aggregation, which uses an equation in two variables to replace one by the other, rounded the
  bounds of the integer variable it keeps with a tolerance up to a million times smaller than the equation
  allows: a range ending 1.08e-7 short of 1 lost the value 1 that the optimal solution needs, and the model
  was called infeasible. And a continuous variable fixed by a constraint at its bound took the bound with the
  small safety margin presolve adds to bounds it derives (2.2500000000299583 for 2.25): through a coefficient
  of 1.45e6 in another constraint the margin grew to 4.35e-5, enough for presolve to call the model
  infeasible, or for the solution to need a repair afterwards. Aggregation now rounds with the equation's
  tolerance in the kept variable's units, and such a variable is fixed at the bound without the margin.
- **Fixed: presolve could call a feasible model infeasible over its own rounding** (default settings, since
  v0.5.0). As presolve fixes and substitutes variables it updates the right-hand sides of the constraints they
  stand in, each update with the rounding error of the values involved, and a substituted or merged constraint
  leaves its feasibility tolerance behind in the others. Presolve still compared with the bare tolerance (1e-6)
  when a constraint was left without variables, when a constraint on one variable gave that variable bounds
  that crossed, and when two parallel constraints disagreed: 2.4e-6 left of a right-hand side that had been
  1.4e10, or a disagreement of 5.8e-17 between two parallel constraints, gave INFEASIBLE for a model with an
  optimum. Each constraint now records what presolve's steps carried into it, and these tests allow the
  tolerance plus that record. An integer variable bounded by a one-variable constraint is no longer rounded past
  a value it holds within the integrality tolerance (x = 1 + 1.3e-7 became 2).
- **Fixed: aggregation and substitution could give a wrong optimal value or call a feasible model infeasible**
  (default settings, since v0.1.0). When presolve eliminated a variable through an equation, the other
  constraints it appeared in took on a multiple of that equation. When another integer variable of the
  equation had large bounds (about 1e8), those constraints reached right-hand sides of 1e10 to 1e14, where
  the rounding of a single number exceeds the feasibility tolerance of 1e-6. The error outlived the later
  cancellation: the optimum was cut off (-61 instead of -63), or the model was found infeasible. Presolve now
  keeps its results within the model's own largest magnitude, or 5.6e8 if that is larger. A step that would go
  beyond first moves the large variables to start from one of their bounds, so it no longer carries their size.
  If that is not enough, the step is skipped. Models whose steps stay within that limit (all 240 of the
  benchmark set) presolve exactly as before.
- **Fixed: presolve could merge two variables whose coefficients were not quite in proportion** (default
  settings, since v0.5.0). Two variables whose columns of coefficients agreed in proportion within 1e-12 of
  their size were replaced by one: 999999999.99995 next to 1e9 counted as the same, and the merged model left
  out 5e-5 times one of the variables, 1.5 at its value of 30000. A later step then called a feasible model
  infeasible. The variables are now merged only if each difference, times the range of the variable that is
  removed, stays within 1e-9 (or is round-off of the arithmetic itself).
- **Fixed: sparsification could drop a coefficient that did not quite cancel** (default settings, since
  v0.6.0). When presolve added a multiple of an equation to a constraint, a resulting coefficient within 1e-13
  of the two it came from was set to zero: -5e-5 next to 1e9, at a variable value of 30000, moved the
  constraint by 1.5 and cut off the optimum. Such a coefficient is now dropped only if, times its variable's
  range, it stays within 1e-9; otherwise the two constraints are not combined.
- **Fixed: presolve could merge two constraints that were not quite parallel** (default settings, since
  v0.5.0). Two constraints were taken as multiples of each other when their coefficients, divided by the first
  one, agreed within 1e-12, which is a relative 1e-10 or more for values below 0.01. The right-hand side carried
  over from the constraint that was removed could then be off by 1e-4 or more in the one kept: a variable was
  rounded to the wrong integer and a worse solution returned as optimal, or the two constraints were found to
  contradict each other and a feasible model was called infeasible. The constraints are now merged only if
  what the merged model leaves out, each coefficient's difference times its variable's range, adds up to at
  most a tenth of the feasibility tolerance (1e-7 by default).
- **Fixed: a continuous variable defined through another one could still be taken as integer** (default
  settings, since v0.5.0). With v0.15.1's fix on continuous variables taken as integer, a variable equal to
  2000 times another plus integers passed the test, because the other one passed it (within 8e-10 of an
  integer) and 2000 is an integer: yet the first variable was 1.6e-6 away from an integer, and presolve rounded
  its bound 3999.9999988 down to 3999, cutting off the optimum. Each term now counts with the other variable's
  own distance from an integer, times the coefficient, and must stay within 1e-9. The search's test of whether
  the objective is integral uses the same rule.
- **Fixed: a worse solution could be returned as optimal when part of the search tree was given up for
  numerical reasons** (default settings, also without presolve, since v0.7.0). When the search cannot solve a
  part of the tree reliably it gives it up and reports the result as numerically uncertain, with the bound of
  the part it gave up. But the final bound was never allowed below the root LP's objective, and that objective
  is not always a proven bound: on a model with very large coefficients and variable ranges (a variable with a
  range of 300 million, its reduced cost off by 0.00000003, within the tolerance), the root LP stopped 8.9 above
  the true LP bound, that floor hid the part given up, and a solution of -0.75 was returned as optimal while the
  optimum is -9.61. The floor now takes the root LP's proven (safe) bound; such a result is now reported as
  numerically uncertain (NUMERIC) with a bound of -9.61. Where the part given up happened to hold nothing
  better, the result used to be right and is now reported as NUMERIC too.
- **Fixed: a solution several percent worse than the optimum could be returned as optimal** (seen with 1
  thread, with and without presolve, since v0.7.0). The best solution found may violate a constraint by up to the
  feasibility tolerance (0.000001); at the end the solver re-solves its continuous variables with the integer
  variables fixed, at a much tighter tolerance, and took the result whatever it cost. On a model with very
  large coefficients, removing a violation of 0.00000012 on a constraint with a right-hand side of 810 million
  made the solution 6% worse (-24.78 instead of -26.32), and it was still reported as optimal, with a printed
  gap of 6.2%. An optimal result now keeps the re-solved solution only if its objective stays within the gap
  tolerance of the bound, and otherwise returns the solution the search found (`MILP_FINAL_POLISH_CLAIM=0`
  restores the old polish, whose too-costly result the final check below then reports as NUMERIC). A final
  check no longer reports a result as optimal when its objective and bound are farther apart than the gap
  tolerance: such a result is reported as numerically uncertain (NUMERIC), with a warning in the log.
- **Fixed: since the fix above, a solution slightly better than the optimum could be returned as optimal where
  v0.15.1 returned the optimum** (default settings, models with large coefficients). The fix above kept the
  search's solution whenever the re-solve at the tight tolerance cost more than the gap tolerance, also where that
  cost is only what the tolerance itself is worth: a violation of 0.0000001 on a constraint whose activity is of
  the order of 4.4 million was worth 0.005 of the objective, and -24.7093 was returned for the optimum -24.7041. The
  re-solved solution is now returned, as optimal, when its loss is at most twice what the violations it removes
  are worth by the re-solve's dual values (with the rounding of the constraint activities), and those violations
  are only rounding (each within 1e-9 plus 1e-13 of the constraint's activity magnitude). Its printed gap
  can then exceed the gap tolerance by that loss: the bound is the search's, at the feasibility tolerance. Otherwise
  the search's solution is kept as before: on the 6% case above the dual values give the violation no worth, and a
  violation beyond rounding says the search worked at the tolerance, where the optimum may have other integer values
  than the re-solved solution (it was 1.5e-4 better on a small model, against a gap tolerance of 1e-4).
  `MILP_FINAL_POLISH_CLAIM=1` restores the rule of the fix above (`=0` the old polish), `MILP_FINAL_POLISH_EXACT=0`
  drops the rounding condition. In the scaled presolve fuzz (seeds 1430001-1430003) the 33 cases of this kind now
  pass (T-0153).
- **Fixed: a wrong answer on models with very large coefficients on integer columns in rows with very large
  sides** (default settings, since v0.5.0). The search closed a part of the tree at its LP value when the LP
  solution's integer columns were integral only within the integrality tolerance, even when the same point with
  the integers exactly rounded was much worse: a binary at 0.00000055 with a coefficient of 6.1 million is
  worth 3.4 in a row whose side is 2 billion. Better solutions in that part of the tree were lost; on three
  generated models the answer was 28% to 75% worse than the optimum. That part of the tree now stays open
  unless the point with exact integers reaches the LP value, and the search branches on the integer column
  whose rounding changes the most; once every integer column is fixed there, it closes at the value of the
  point with exact integers. `MILP_INT_CLOSE_EXACT=0` restores the old behaviour.
- **Changed: a point whose integers are integral only within the integrality tolerance is no longer accepted when
  rounding them breaks the constraints** (default settings; `MILP_INT_SLACK=0` restores the old acceptance). An
  integer off by 1e-8, times a coefficient of 1e8, gives a constraint a unit of room the rounded point does not have.
  Such points were returned as optimal below the true optimum, and some models that are infeasible were reported
  feasible. Now the search first tries the rounded integers with the continuous variables re-solved, also with the
  constraints relaxed by just under the feasibility tolerance (1e-6). When that LP fails numerically, it is solved
  once more over the continuous variables alone. If no repair holds, the search branches on the variable instead of
  taking the point. When the presolved model loses its solutions this way, the model is solved again without
  presolve. On T-0124's 1746 `lift_round` fuzz models, 1745 now give the exact optimum, without presolve and with it
  (v0.15.1: 1298 without presolve). Two regression models of T-0116 that had an optimum only through such points, and
  are infeasible exactly, are now INFEASIBLE (also with the default of the next entry). Known cost of this first
  version, now `MILP_INT_SLACK=1` (the next entry lists which of the models below the default now solves): where no
  repaired point passes the 1e-6 check (by a rounding error at
  activities near 1e10, or a few units of 1e-6 on rows with large coefficients), the search drops the node and ends
  NUMERIC instead of OPTIMAL. In the scaled presolve fuzz (seeds 1410001-1410003), with presolve:
  `implint_round` 1410002 #6892 and #5706, `lift_round` 1410001 #5918, 1410002 #4367 and 1410003 #1657, and
  `near_integral` 1410002 #5415 and 1410003 #9352, and `structured` 1410003 #3889 (NUMERIC), and `near_integral`
  1410003 #3798 (time limit). Without presolve: 10 models, among them `lift_round` 1410002 #8296. Unscaled: 5
  `implint_round` models. `random` 1410002 #5354 runs to the time limit after refusing half a million points
  (T-0160). Known interaction, fixed by the LP change above (T-0151): without presolve, a few models with
  coefficients near 1e9 that ended NUMERIC could end OPTIMAL above the optimum, because an LP fault elsewhere had
  already cut the optimum off; with that fix none of the 11 known cases is wrong. 240 set, deterministic, the switch on
  against off: 222 runs identical, `dano3_5` now solved (93 -> 94 solved), no wrong answer, work ratio 0.992 (T-0141).
- **Fixed: after the change above, models with large constraint terms whose constraints were multiplied by a constant
  could answer about 1.0 worse than the optimum, or INFEASIBLE** (default settings; `MILP_INT_SLACK=2` is the new
  default, `=1` keeps the strict check of the change above, `=0` turns the check off). The change above checked a
  solution with its integers rounded against each constraint to within 1e-6. A constraint whose terms add up to 1e9
  or more cannot tell its value that finely. Once scaled, its stored coefficients and the sum of its terms are each
  off by more than that. Checked to the last digit (error-free arithmetic), the optima of these scaled models also
  miss their scaled constraints, by what the scaled data cannot represent. So the same model answered differently
  depending on how its constraints were scaled. Now a constraint counts as broken only by more than 1e-6 or, where
  larger, what it can represent: 2 (n + 1) x 2.2e-16 times the sum of its terms' magnitudes, where n is its number
  of nonzeros (`MILP_INT_SLACK_K` sets the 2). The larger of the two, not their sum: presolve halves or doubles
  constraints, and with the sum a solution refused against a constraint passed once presolve had halved it (a scaled
  `timewindow` model answered 97.894 for the optimum 279.744). A repaired point (the rounded integers with the
  continuous variables re-solved) within that allowance and at the same objective also counts as a solution, but
  only from the constraints as they are, not relaxed. Solutions whose rounded integers break a constraint by more
  than that are still refused, so the change above keeps its gain: of T-0124's 1746 `lift_round` models, 1745 are
  right without presolve and 1746 with it. In the scaled presolve fuzz (`near_integral`, seeds 1430001-1430003), the
  failures went from 104, 89 and 99 to 2, 1 and 5 (v0.15.1: 2, 1, 3). The two over v0.15.1, seed 1430003 #6685 and
  #11073, come from presolve alone, and the full solve answers them right. Some of the models that were answered wrong
  now end NUMERIC instead, as with the check off: 17, 11 and 12 end NUMERIC (`=1`: 9, 2 and 5; check off: 19, 12 and
  12). The T-0116 model `near_integral3235` stays INFEASIBLE: once scaled, its data
  cannot hold the optimum of the model before scaling (-6588.928368), and it is infeasible in exact arithmetic, also
  with its constraints relaxed by 1e-6. Of the models the change above listed as ending NUMERIC or at the time limit,
  the scaled ones now end OPTIMAL at the answers they gave with the check off (to within 1e-8), except `lift_round`
  1410001 #5918, 1410002 #4367 and 1410003 #1657 with presolve, and `lift_round` 1410002 #8296, 1410003 #10325, #6140
  and #8380 and `sparsify` 1410003 #11092 without. Those still end NUMERIC. Their only repaired points break a
  constraint by just over 1e-6 even in exact arithmetic (#8296 by 1.013e-6 on a constraint that can represent
  0.64e-6). All 5 unscaled ones are solved. 240 set, deterministic, against `MILP_INT_SLACK=1`: no run changed (223
  identical, 17 unsolved by both), `dano3_5` stays solved, 94 solved in both, no wrong answer (T-0164).
- Opt-in switch, off by default: `MILP_DOMCOL_RESUME=1` runs presolve's dominated-columns step in slices of
  bounded work, each starting where the last one stopped, and also checks candidate rows with more than 1000
  entries. The default presolve is unchanged.
- Opt-in switch, off by default: `MILP_PROBE_EXACT_SLACK=1` lets probing's liftings round a coefficient to an
  integer again when what stands in the way is only the small margin probing's own propagation adds to the
  bounds it derives for continuous variables (1e-11 of their size). Since v0.15.1's fix of the liftings, such
  coefficients stay just short of the integer (0.99999999988 for 1, 399999.99996 for 400000), and later steps,
  zero-half cuts among them, no longer take the constraint as integral. With the switch, probing recomputes
  those bounds without the margin, exactly where the data allow it (integral data) and otherwise with a bound
  on the rounding, and rounds only where that is proved. The same switch gives probing's equivalences back
  where v0.15.1's fix of the equivalences refused them only for that margin: a continuous variable whose range
  under each value of a binary is a single point once the margin is removed (within a few units of the last
  digit) is again replaced by an equation with the binary. The default presolve is unchanged.
- Opt-in switch, off by default: `MILP_FARKAS_TOL=2` makes the LP's proof of infeasibility honour the feasibility
  tolerance (1e-6). When an LP of the search has no exact solution but a point meets every constraint and bound
  within the tolerance, the dual simplex re-solves it with the bounds of the continuous variables widened by less
  than the tolerance and returns that point, instead of closing the branch. Without it, the search can report
  such a model INFEASIBLE, or return a worse solution, for example on presolved models whose rows presolve's
  rounding left short by less than 1e-6. Integer variables keep their bounds. `MILP_FARKAS_TOL=1` only counts
  such LPs. The default search is unchanged.

## v0.15.1 — 2026-12-04

A patch release: ten fixes in presolve, the cut separators and the search that could give wrong answers with
default settings, and one for a rare crash. The ten have one thing in common: they show on models with values
of about a million and more (large coefficients, bounds, offsets or right-hand sides), where a tolerance or a
rounding that is harmless at ordinary sizes amounts to a whole unit or more. The solver could then return a
worse solution as optimal or call a feasible model infeasible. Upgrading is recommended.

- **Fixed: probing's equivalences could give a wrong optimal value or call a feasible model infeasible**
  (default settings, since v0.5.0; upgrading is recommended). When a continuous variable's range under each
  value of a binary was narrow next to its size (up to 1e-8 of it), presolve's probing took the variable as
  fixed at one value under each and replaced it by an exact equation with the binary. The true values could
  lie anywhere in those ranges, and the equation's error, times large coefficients, ended up on the binary's
  coefficient or on a constraint's right-hand side: a later step could then fix the binary to a value no
  optimal solution has, or find the model infeasible. Models where continuous variables of large magnitude
  (times, big-M quantities) are tied to binaries by equations were the ones at risk. Probing now takes such an
  equation only when the variable's range is a single point.
- **Fixed: probing's liftings could cut off the optimal solution** (default settings, since v0.6.0). A lifted
  coefficient within 1e-8 of an integer, relative to its size, was rounded to that integer even when that made
  the constraint stronger than probing had proved: at a coefficient of 1.6e7 the constraint became 0.09 too
  strong, and a worse solution was returned as optimal. The coefficient is now rounded up only as far as
  probing's bounds allow.
- **Fixed: continuous variables could be taken as integer** (default settings, since v0.5.0). The test of
  whether a continuous variable can only take integer values accepted a ratio of coefficients, or a right-hand
  side over a coefficient, as integral when it was within 1e-9 of an integer relative to its size: a fraction
  of 0.16 at 2e8. Presolve then rounded the variable's bounds inward past its optimal values. The search uses
  the same test to decide whether every solution has an integral objective value, and could then stop at a
  solution up to 1 worse than the optimum, also without presolve. A fraction now passes only if, times the
  range of the variable it multiplies, it stays within 1e-9 (or it is round-off of the arithmetic itself).
  Such a variable is still only near an integer, and a large cost multiplies that distance (5e-10 times a cost
  of 1e6 is 5e-4): the search now takes the objective as integral only if the costs times these distances,
  carried through variables defined by one another, stay within 1e-6.
- **Fixed: presolve could fix the variables of a constraint that still had room** (default settings, since
  v0.5.0). A constraint was taken as forcing (every variable at the bound that minimizes or maximizes its
  activity) when that activity was within 1e-9 of the right-hand side relative to its size, 0.1 at 1e8. The
  room left could let a variable with a small coefficient move by a whole unit, and fixing it cut off the
  optimum. The room must now be within the feasibility tolerance, in the constraint and in each variable's
  units.
- **Fixed: sparsification could round a coefficient by a whole unit's effect** (default settings, since
  v0.6.0). When presolve combined two constraints of integer variables to cancel entries, it rounded each new
  coefficient that was within 1e-9 of an integer relative to its size: 999999.9995 became 1e6, which at a
  variable value of 2000 moved the constraint by a whole unit and cut off the optimum. A coefficient is now
  rounded only if its fraction times its variable's range is within 1e-9.
- **Fixed: presolve could bound an integer variable below what the optimal solutions need** (default
  settings, since v0.5.0). When costs and constraints show that a variable need not go beyond a value, an
  integer variable's bound was that value rounded to an integer within 1e-9 of it relative to its size: at
  1e8 + 0.05 the bound became 1e8, and a costlier variable had to make up the 0.05. The value is now rounded
  outward, after taking off rounding error only (1e-9).
- **Fixed: dominated-column reduction could call a feasible model infeasible** (default settings, since
  v0.5.0). A variable was fixed at its lower bound because another variable, no costlier, could cover its
  constraints, even when a constraint stayed short of its right-hand side by up to 1e-9 of its size (0.05 at
  1e8). A costlier variable then had to make up the difference, and a later step on the same constraint found
  the model infeasible. The shortfall is now limited to the feasibility tolerance, in the constraint and in the
  variable's units.
- **Fixed: dual aggregation could cut off the optimal solution** (default settings, since v0.7.0). The step
  that sets a variable equal to a binary took a constraint as satisfied with the binary at 1 even when it was
  short by up to 1e-9 of its right-hand side relative to its size (0.05 at 1e8). The solutions that use that
  room were cut off, and a worse one was returned as optimal. The shortfall is now limited as in the fix above.
- **Fixed: aggregated knapsack cover cuts could cut off the optimal solution** (default settings, with or
  without presolve, since v0.5.0). An integer variable with a coefficient of at most 1e-9 was left out of the
  knapsack without moving its capacity by the variable's bound: at a bound of 1e9 that took a whole unit off the
  capacity, and the cover cut removed the optimum. The variable now moves the capacity like the others (no cut
  when that bound is infinite). The same knapsack is built in the tableau and multi-commodity flow separators.
- **Fixed: zero-half cuts could be invalid on integer variables with large bounds** (default settings, since
  v0.5.0). The separator took a coefficient as integral when it was within 1e-9 of an integer relative to its
  size: at 1.9999999985 on a variable up to 2e9 the cut ignored up to 3 units of the constraint. No model was
  seen to give a wrong answer from it. A coefficient now passes only if its fraction times its variable's range
  is within 1e-9, as in presolve.
- **Fixed: a rare crash (segmentation fault) while solving the root LP.** With two or more threads (the
  default uses every core), the root LP of a MIP with at least 200000 nonzeros after presolve, or of an LP
  with at least 10000, is solved by the dual simplex and the barrier side by side. When the dual simplex
  finished while the barrier was still forming its first system of normal equations, the barrier went on to
  solve with a factorization that had never been computed and could crash the process (eilA101-2 with 4
  threads: 2 of about 190 runs). In v0.13.1, v0.14.0 and v0.15.0; before v0.13.1 the same case only gave a
  starting point that was then thrown away. The barrier now stops there, and no other result changes.
- **Changed: some models solve more slowly.** Presolve and the zero-half cuts now decline steps that were not
  safe on such values, also on models where they happened to give the right answer. 37 of the 240 models of the
  MIPLIB 2017 benchmark set run differently. In a deterministic comparison with v0.15.0 (2 threads, 600 s),
  106 instead of 110 models are solved (neos-1445765, glass4, neos-1171737 and neos-1456979 no longer are, none
  is gained) and the time over the set is about 2% higher. No wrong answer in either. The safe part of the
  declined reductions is being worked on.
- **Known issues:** on models with values of about a million and more, further rare cases of a wrong optimal
  value or a wrong "infeasible" are known and are being fixed for v0.15.2 (infeasibility verdicts within
  rounding, substitution, nearly parallel rows and columns, and two in the search). On a new randomized test
  with such values, v0.15.0 gives a wrong answer with default settings in about 3.3% of the cases and v0.15.1
  in about 0.2%. A few cases that v0.15.0 happened to solve right now fail through one of those remaining
  faults (192 of 576000; none through the new fixes). `--no-presolve` avoids most, but not all, of them.

## v0.15.0 — 2026-12-04

Cheaper work below the root and root cut separation on the idle threads, with the same results: the search
makes the same choices as in v0.14.0, and the same runs give the same node and iteration counts. Fixes for
deterministic mode (counts and memory-limit stops independent of the machine's speed) and a data race in the
root heuristics. Side by side with v0.14.0 (120 s, 4 threads): 2% less time on the MIPLIB 2017 benchmark set
(90% interval 0.5-3%), 289 of 720 runs solved against 291; 189 of 189 on both sides and 6% less time on the
63-instance development set (3-9%). Over three seeds the benchmark set is at 95, 98 and 96 solved (46.1, 45.3,
45.1 s). No wrong answer in any run.

- **The Linux wheel needs glibc 2.28 or newer** (manylinux_2_28, as since v0.14.0's wheel on PyPI): the
  compiler of the older manylinux2014 image lacks parts of C++20 the solver uses.
- **Fixed: a data race in the root heuristics.** With more than one thread, the feasibility pump read the
  root LP's point through a buffer of the LP that the dives and the LP-guided sub-MIP copied at the same
  time (found by ThreadSanitizer). The copies never used that buffer, so no result changed; the pump now
  reads the point without writing to the shared LP.
- **Fixed: deterministic mode gave other counts on a slower machine.** With one thread, the tree's
  neighbourhood searches still had time caps, and so did the heuristics inside every sub-MIP and the
  completion of a start point; a cap that is reached on a slower or busier machine changes the search.
  They are now bounded by work and iteration limits only. dano3_5 with one thread and 2000 nodes: 320 nodes
  at normal speed, 352 on the efficiency cores; now 320 on both. On the 119 test instances the counts are
  unchanged at one and two threads. Nor do the steps that took a share of the time left any more (the root
  cut loop, the LP-guided sub-MIP, the cut rounds after root strong branching, the crossover of a folded root
  LP, the feasibility jump of the quadratic search): in deterministic mode their own round, work and effort
  limits bound them, as without a time limit, so a run that ends before its time limit gives the same counts
  at any time limit. `MILP_DET_NO_CLOCK=0` restores the old behaviour.
- **Fixed: in deterministic mode the memory limit stopped a run at a different point on another machine.**
  The stop was decided on the resident size, which depends on the allocator and the machine. Deterministic
  mode now counts the bytes the solver allocates itself and decides the stop on that count at
  deterministic points: the same on machines with the same system in most runs. A stop within a few MB of
  the limit can still differ between runs (about 2 MB of the count is not yet deterministic), and the
  count differs between macOS and Linux. The resident size stops a run only above 1.2 times the limit,
  with its own log line ("Memory limit by resident size (not reproducible)"). Two threads, 1500 MB, four
  runs on three Linux machines: neos-4722843-widden stopped at 781 nodes in all four, supportcase18 at
  798498 nodes in three of four (with the first version of the count: 435 or 468 nodes, and 795447 or 805226). Default mode is
  unchanged, and its speed too (time per node 1.002 of before, with the counting on). `MILP_DET_MEM_COUNT=0`
  restores the old behaviour.
- **Fixed: gcc builds for a CPU with fused multiply-add failed three unit tests** (`-march=native`,
  `POPSO_NATIVE=ON`, x86-64-v3; v0.14.0 on the public CI's runner). gcc fused multiplies and adds across
  statements, differently in code written to compute the same bits two ways (the dense LU solve by sink
  rows and the column loop it stands in for, the packed Cholesky products): the results differed in the
  last bits (at most 7e-12 relative, the same nonzero patterns). gcc now compiles the solver with
  `-ffp-contract=off`. The default x86-64 target has no fused multiply-add: default gcc builds and the
  Linux wheel get the same machine code as before; clang and MSVC builds are not affected.
- **Faster dense forward LU solves on node LPs.** The forward solve of one to three vectors through the whole
  factor keeps its arrays in registers, reads every vector's value at a step before storing any, writes the
  Forrest-Tomlin spike's index list in one pass, and applies the entries of a column of the upper triangular
  factor four at a time. The values are bit for bit the same and so are the iterations and the search. Time in
  these solves on four MIPLIB node searches: -3% to -10%; time per node of the tree search after the root, one
  thread, ten MIPLIB instances: -1.1% (geomean; beasleyC3 -2.0%, istanbul-no-cutoff -1.9%).
- **Less work before and after each node LP's iterations.** The passes a dual simplex solve makes around its
  iterations (reduced costs, the count of wrong-signed ones, the step direction of each variable, the
  placement of the nonbasic variables, the list of infeasible rows) no longer branch on whether each variable
  is basic. The values are bit for bit the same and so are the iterations and the search. Time per node of
  the tree search after the root, one thread, ten MIPLIB instances: -1.6% (geomean of two runs in each
  order; air05 and 30n20b8 -2.7%, mc11 -2.3%).
- **Cheaper c-MIR separation.** Each step of an aggregation path used to substitute the bounds of every
  continuous variable of the aggregated row again; the substituted term of a variable is now worked out once
  per separation round, and each step only redoes the sums, in the same order. The cuts are bit for bit the
  same and so are the iterations and the search. Time per node of the tree search after the root, one thread,
  nineteen MIPLIB instances: -2.4% (geomean of a run in each order; pg5_34 and swath3 -9%, n5-3 -7%); pg
  -10%, swath1 -10%, mc11 -5%, dano3_5 -3%.
- **Faster weights for new cut rows at the start of a node LP.** Each row added since the last solve gets its
  steepest-edge weight from one backward solve with the basis factor. Where those solves take the dense
  loops, up to eight now run together in one pass over the factor, each with the operations it had alone,
  and the weight is summed in the pass that clears the result. The weights are bit for bit the same and so
  are the iterations and the search. Time in these solves on binkar10_1: -51%. Time per node of the tree
  search after the root, one thread (geomean of a run in each order): binkar10_1 -5.6%, beasleyC3 -2.4%,
  timtab1 -1.4%, mc11 -0.4%; nineteen MIPLIB instances -0.4% (CMS750_4 -3.2%).
- **Root cut separation on the idle threads.** With more than one thread, the separators of a root cut round
  run side by side and c-MIR's aggregations are spread over all threads; their results are put together in the
  one-thread order, so the cuts, their order and the search stay the same at any thread count (also in
  `--deterministic`). At 4 threads, root separation takes 0.46x the time on five MIPLIB instances (mean;
  dano3_5 1.56 s -> 0.58 s, istanbul-no-cutoff 1.89 s -> 0.89 s) and the root 0.91x on twenty (geomean,
  three seeds). `MILP_DEBUG_SEPA_PAR=1` separates each such round a second time on one thread and aborts at the
  first cut (or work count) that differs.

## v0.14.0 — 2026-12-03

A faster LP engine and two fixes for slow finishes. Apart from the snap of round-off values and the repair LPs,
the search makes the same choices as in v0.13.0: the same runs give the same node and iteration counts. Side by side
with v0.13.1 (120 s, 4 threads): 291 of 720 runs solved against 286 and 2% less time on the MIPLIB 2017 benchmark set
(90% interval 1-3%), 189 of 189 against 187 and 10% less on the 63-instance development set (7-14%). Over three
seeds the benchmark set is at 98, 97 and 96 solved (47.5, 46.7, 47.6 s). No wrong answer in any run.

- **Fixed: the search went on for an objective a rounding error from the optimum.** When an accepted
  solution has cost columns within a rounding error of their better bound (1e-16 to 1e-11 next to a bound of
  exactly 0), they are now put onto that bound. Before, the objective stayed slightly off (1.1e-8 on cbs-cta)
  and the search kept going until it had proved an exact value: cbs-cta 3.2 s -> 0.5 s. In a screen with
  and without it: 283 runs solved against 278, no wrong answer, time level. `MILP_INC_SNAP=0` switches it off.
- **Fixed: slow repair of a postsolved solution.** When the solution mapped back to the original model misses
  a row by slightly more than the tolerance, the solver repairs it with an LP over the continuous columns.
  That LP now runs with the cost perturbation of the ordinary LP solves: on a degenerate model of 10,590 rows,
  each of the two repair LPs took 11.5 s before and takes 1.4 s and 2.4 s now. `MILP_POLISH_PERTURB=0` switches
  it off.
- **Fixed: deterministic mode (`--deterministic`) holds the time limit.** Fixed-integer re-solves of
  near-feasible points and the root fix-propagate-repair heuristic no longer run past it (dano3_5 with a
  60 s limit ended at 86-103 s, now at about 60.6 s). `MILP_DET_DEADLINE=0` restores the old behaviour.
- **Faster dual simplex pricing.** The choice of the leaving row keeps the largest score of each block of 64
  candidates and recomputes only the blocks that changed, instead of scoring every infeasible row at every
  iteration. Same rows are chosen as before. Two root LPs, one thread: 6.5 s -> 4.7 s and 3.1 s -> 2.1 s.
- **Cheaper pivot row in the dual simplex.** On LPs with long columns, the dot products that make up the pivot
  row run four columns side by side, and building the row from sparse rows no longer branches on entries it
  meets for the first time. Every value is the same as before, to the last bit. Time per iteration on the
  relaxations of square41 and square47 down 34%, on s100 down 6%.
- **Faster LU factorization.** The pivot search skips columns that cannot supply a stable pivot until they
  change, and entries that cannot beat the best one so far; same pivots as before. Root LP of
  irish-electricity 30.2 s -> 25.6 s, neos-3988577-wolgan 60.1 s -> 55.3 s. Setting up a factorization no
  longer makes a second copy of the basis.
- **Faster LU solves on tall LPs.** In the dual simplex the solve with the upper triangular factor handles
  the rows that only collect entries (on a tall LP's basis, the slack rows, which hold nearly all of the
  factor) row by row instead of scattering into them column by column. The solve for the steepest-edge
  weights also only counts its nonzeros instead of listing them. The values are bit for bit the same and so
  are the iterations. Time per dual simplex iteration on a root LP, one thread: supportcase10 -12%,
  ns1760995 -12%, opm2-z10-s4 -15%.
- **Less bookkeeping per dual simplex iteration.** The ratio test no longer branches on every entry of the
  pivot row, the steepest-edge update reuses a sum the pivot row already computes, and the bounds the pricing
  reads lie together. The values are bit for bit the same and so are the iterations and the search. Time per
  node of the tree search after the root, one thread, ten MIPLIB instances: -5.4% (geomean; from -1.5% on
  swath1 and -2.5% on mc11 to -10% on air05 and dano3_5).
- **Cheaper LU refactorization in the tree's LPs.** Setting up a factorization, its triangular part, the
  sparse and dense kernel and the copies built afterwards do less work: no clearing of arrays the size of the
  basis, a column singleton's row found without a scan, and fewer passes. The factor is bit for bit the same, and
  so are the iterations and the search. In the tree's LPs, one thread, the factorization takes 25-29% less time
  on four MIPLIB instances. Time per node of the tree search after the root, one thread, ten MIPLIB instances:
  -2.6% (geomean; from -0.4% on swath1 to -4.2% on mc11).
- **Cheaper LU solves on node LPs.** The hypersparse solves often first count how far a vector's nonzeros
  spread and then find it too far for that path; a bound kept per factorization now settles most of those
  cases without the count. The solve for a steepest-edge weight visits only the steps of the upper
  triangular factor its vector reaches. The values are bit for bit the same and so are the iterations and
  the search. Time per node of the tree search after the root, one thread, ten MIPLIB instances: -1.1%
  (geomean; mc11 -2.9%, beasleyC3 -2.8%).
- **Cut rows added and removed in place.** The tree's LPs append new cut rows to the column-wise matrix and
  filter removed ones out, instead of rebuilding it at each change. Same results; on swath3 the share of the
  tree's time spent there went from 4.8% to 2.5%.

## v0.13.1 — 2026-12-02

A fix for a wrong answer, nothing else: v0.13.0 plus this fix. Upgrading is recommended.

- **Fixed: a cutting plane that is not valid could remove the optimal solution**, and the solver then
  reported a worse objective value as optimal. During cut separation the solver probes binary variables
  (tries each value and propagates the bounds). When one value of a binary is infeasible but the propagation
  does not prove it, the bounds derived from that probe could grow to absurd sizes (up to 1e308), and an
  aggregated knapsack cover cut built on such a bound could cut off the true optimum. Seen on a small
  generated model solved without presolve (`--no-presolve`): 23.0333 reported as optimal instead of 21.1.
  With presolve on (the default) it was not seen: none of the 240 MIPLIB 2017 benchmark instances meets the
  condition with presolve, one does without. The cuts no longer use derived bounds beyond +-1e9; elsewhere
  the search is v0.13.0's. Present in every release checked (v0.7.1 to v0.13.0), most likely since v0.5.0.

## v0.13.0 — 2026-11-25

Models with several objectives. The MILP search is v0.12.1's: the same runs give the same results and node
counts.

- **Several objectives.** A model can carry further linear objectives, each with a priority, a weight and an
  absolute and a relative tolerance. They are optimized in stages by descending priority (lexicographic
  optimization); objectives of one priority are blended by their weights; a later stage may give up at most
  the tolerance of an earlier stage's value. Each stage is an ordinary solve with one more row per earlier
  stage, starting from the previous solution; the time limit covers the whole sequence, and deterministic
  mode stays deterministic. Available in the C++ model (`Model::objectives`), the C API
  (`popso_add_objective`, `popso_set_objective_attributes`, `popso_get_objective_value`), Python
  (`Model.add_objective`, `Result.objectives`), MPS files (`N` rows with priority, weight and tolerances
  after the name, read and written) and LP files (`multi-objectives` section, read). Checked against
  enumeration on small models with ties, weights of both signs and tolerances.

## v0.12.1 — 2026-11-23

Four more defaults for the MILP search and one fix. Side by side with v0.12.0 (120 s, 4 threads): 193 of 480
runs solved against 185 and 4% less time on the MIPLIB 2017 benchmark set, 183 of 189 against 180 and 9% less
on the 63-instance development set. Over three seeds the benchmark set is at 94, 95 and 96 solved (49.0, 48.4,
47.6 s). No wrong answer in any run.

- **Fixed: a solution lost at the time limit on very large models.** When the solution of the presolved
  problem, mapped back, misses a row of the original model by slightly more than the tolerance (substitutions
  amplify a 1e-7 slack to 2e-6), the solver repairs it with an LP over the continuous columns. That LP ran on
  the original model with whatever time was left; at a time limit on a model of 800,000 columns it had one
  second, failed, and the run ended without any solution although the search held one (supportcase12: 2-4 of
  12 seeds; since v0.11 at least). The repair now runs in the presolved problem first, which is small, and may
  take up to a twentieth of the time limit beyond it (2-10 s) when the alternative is no solution.
- **Heuristics between root cut rounds.** After each round's LP the root rounds the point, and idle threads
  run one task each of a dive on a copy of the LP, RENS, or RINS once a solution exists; a kind that keeps
  failing waits longer each time, and the root never waits for a task. The heuristics after the loop are
  skipped where the loop already did their work. Good solutions arrive during the cut loop instead of after
  it. MIPLIB 2017 benchmark set, two pairs of seeds: time ratio 0.98 and 0.99 with 3 and 1 more runs solved;
  development set 0.97. Not in deterministic mode. `MILP_CUTLOOP_HEUR=0` switches it off.
- **Flat root LPs.** On a model whose root bound does not move in the cut rounds and whose first LP point is
  very fractional (at least 15% of the integer columns), the root now makes degenerate pivots inside the LP's
  optimal face that push 0/1 columns toward their rounding, and keeps the cuts that are binding afterwards
  instead of removing every cut of a loop that did not move the bound. The LP value is unchanged; the vertex
  is far less fractional and branching has something to decide on (CMS750_4: 1391 fractional columns -> under
  100; 60-113 s and 34-126k nodes -> 3-6 s and 45-277 nodes at 4 threads). The first call is a short trial
  and the rule stops when it does not pay; on the benchmark set it acts on this one instance and costs under a
  second elsewhere. `MILP_DEGEN_MOVES=0 MILP_FLAT_CUTS=0` switch it off.
- **Presolve: integer columns with a common divisor, and two repairs.** An integer column that an equation
  shows to be a multiple of g (plus an offset), such as X = 10 (a - b), is replaced by X = g X' + r; a one-of
  group that encodes X by its value then loses the members that are no multiple of g. Probing no longer lifts
  a row that its own fixings in the same pass made redundant (such rows stayed alive with entries of other
  binaries), and of two complementary binaries the one that is a member of a packing or partitioning row is
  the one kept. Models that multiply two integers through value encodings shrink most (traininstance6: 2804 x
  1172 -> 534 x 272 after presolve, unsolved in 120 s -> 10 s at 4 threads; rd-rplusc-21 loses 40% of its
  rows); the benchmark set as a whole is unchanged in time. `MILP_INT_DIV=0`, `MILP_LIFT_LIVE=0` and
  `MILP_KEEP_MEMBERS=0` switch them off.
- **Slow root LPs.** When a root cut round's re-solve would cost more than the whole LP work before the first
  round (and at least a few seconds), the round is discarded and the cut loop ends; root strong branching ends
  after the first probe that learns nothing when a single child costs half a second or more. Both are measured
  on the simplex work clock, so they are reproducible. Ordinary roots never reach the thresholds; on large
  models the root phase gets shorter (supportcase22 95 -> 34 s, square47 121 -> 99 s). MIPLIB 2017 benchmark
  set, two pairs of seeds: solved 173 -> 180 and 175 -> 178 of 480 runs, time ratio 0.97 and 0.98.
  `MILP_SLOW_ROOT=0` switches it off.

## v0.12.0 — 2026-11-20

Performance. On the MIPLIB 2017 benchmark set (240 instances, 120 s, 4 threads) this version solves 95, 94 and
95 instances over three seeds at a shifted geometric mean of 50.8, 50.1 and 49.1 s (v0.11.0: 84, 85, 88 at 56.7,
55.4, 54.6 s); side by side with v0.11.1 on two further seeds it solves 186 of 480 runs against 171 and takes 9%
less time, on the 63-instance development set 20% less (177 of 189 against 173). No wrong answer in any run.

- **First solutions.** The conflict search (an LP-free depth-first search that learns clauses from dead ends) runs
  by default on pure-integer models; it finds a first solution on models where the root LP takes minutes
  (rail02 at 36 s, s100 at 7 s on an M4 Pro, 4 threads).
- **Steepest-edge weights travel with a node's stored basis** by default, so a node taken from the queue does not
  start from recomputed weights.
- **Memory.** The barrier's setup no longer allocates the factor of a linear-system form it only analyzes for a
  comparison (neos-5104907-jarama: peak 11.0 -> 3.0 GB under an 8 GB limit). Every LP copy keeps two matrix
  copies where it kept four, the root LP is moved instead of copied, the original model's matrix is released during the
  search of a large model, and the propagators of all threads share one row copy (square47: peak 6.3 -> 3.7 GB).
- **Time limit.** The LU factorization inside the crossover checks the limit at every step of a large kernel
  (highschool1-aigio returned 140-160 s past a 600 s limit, now 6 s). The open nodes of a long search are freed in
  parallel, and not at all by the command-line program once its limit has passed (7-8 s late after a 600 s run of
  a small model with millions of nodes); node cut separation and the barrier's normal equations check the limit.
- **Cut selection prefers short cuts.** A cut longer than 8 times the model's average row length competes with
  its score discounted by the square root of the excess and is dropped when too weak for its length: always for
  the tableau families (Gomory, tableau MIR, zero-half), for the other families in the root loop only once the
  bound has stopped moving, and in node rounds. Long cut rows stay in the tree's LPs and make every basis
  factorization denser (after the root, a fresh factor was 2-30x the first one's on a third of the tree
  instances). MIPLIB 2017 benchmark set (240, 120 s, 4 threads, two seeds): solved 172 -> 183 of 480 runs, time
  ratio 0.96; on the 63-instance development set over three seeds 175 -> 181 of 189, ratio 0.92 (unitcal_7 116
  -> 44 s, swath3 limit -> 45 s). `MILP_CUT_DENSE=0` restores the old selection.
- **Fixed: a round-off "equivalence" from probing.** A continuous column that both probes of a binary leave at
  the same value up to round-off was substituted as y = c + 3e-11 x, which left a coefficient of that size in a
  row. The solver's check of the postsolved point caught the resulting wrong point and solved again without
  presolve, so answers were right, at the cost of a second solve (since v0.10.0; found by the randomized
  presolve tests at 12,000 cases).
- **Presolve propagates over one-of groups.** Where a row says that exactly (or at most) one of a set of
  binaries is 1, another row's activity over that set is the chosen member's coefficient, not the sum: a start
  column S = sum t x_t gets its window, and a bound on S removes the options outside it. Integer cost columns are
  then tested at their cheapest value and move up by one while the propagation proves it infeasible.
  Time-indexed scheduling models gain most (30n20b8: both resource levels 0 -> 2 in presolve, the first LP
  already gives the optimal value 302, 107 s -> 4 s at 4 threads); over the development set the rest is
  unchanged. `MILP_GROUP_PROP=0` switches it off.
- **Probing uses the idle threads.** Presolve probes up to four candidates side by side from the same bounds and
  applies their results in candidate order, so the reductions depend on the batch size, not on timing (probing
  time ex10 3.1 -> 1.6 s, neos8 1.7 -> 0.7 s, mzzv11 2.3 -> 1.1 s at 4 threads; supportcase7 64 -> 41 s end to
  end). One thread probes as before. `MILP_PROBE_PAR=0` switches it off.
- **Faster with the same search:** three changes in the dual simplex iteration (about 2% per node), node
  propagation skips rows and learned conflicts it already found idle (20-48% less propagation time where it is
  heavy), sparse triangular solves give up a too-large symbolic search sooner on very large bases, and the clique
  extension in presolve does its counting once (square47: 10.9 -> 2.0 s over a run). The end of a dual simplex
  solve computes the duals once instead of twice, path aggregation for MIR cuts reads packed candidate rows
  (CMS750_4: 15% less time), and models with very cheap nodes do less fixed work per node (2-11% less time per
  node on mas74, mas76, pk1, markshare_4_0).
- **Threads.** Workers no longer wait on the lock of the shared conflict log at every node (5-8% of worker
  time on models with very cheap nodes at 4 threads).
- **Barrier.** An LP whose primal residual stops improving under the regularized normal equations is refined
  against the unregularized system, and the choice between the two linear-system forms counts the cost of the
  solves as well as of the factorization (supportcase19's root LP no longer stalls).

## v0.11.1 — 2026-11-15

A correctness fix; nothing else changes.

- **Wrong optimum after two restarts.** When the search restarted, found nothing better than its incumbent, and
  restarted again, the cutoff of the last search was taken from the incumbent's image under the previous
  presolve, which a dual reduction can move below the incumbent's objective and below the optimum. The last
  root was then cut off and the incumbent was reported as optimal. Seen on neos-3083819-nubu (x86,
  `--deterministic --seed 76`, 4 threads): 6313945 reported, the optimum is 6307996. The incumbent's own
  objective is now carried through every restart. The one-restart case was fixed in v0.6.3; all versions from
  v0.7.0 to v0.11.0 have the two-restart case. It was rare: one run in several hundred of that instance, none
  seen on another instance.


## v0.11.0 — 2026-11-13

A release of fixes and groundwork for the MILP search; the search itself is unchanged apart from what is listed.

- **Time limit.** Three places ran past it on large models:
  - the barrier's factorization lost its stop flag and deadline when the symbolic analysis replaced the factor
    (highschool1-aigio: 7 s past a 40 s limit); the dense kernel now also checks by work done;
  - the crossover's LU factorizations had neither a stop flag nor a deadline;
  - symmetry detection scanned all cells from the start at every level of its first path, which no budget
    counted (supportcase12 without presolve, 800,000 columns: 26 s, now 0.85 s with the same result), and its
    time cap could exceed the time left.
- **Memory limit.** The root heuristics run as many tasks at a time as the memory limit leaves room for (each a
  copy of the root LP). neos-3402454-bohle and gfd-schedulen180f7d50m30k18 passed 10 GB with four tasks at once
  under an 8 GB limit; they now stay inside it.
- **Domain propagation** is faster with the same search: a row that cannot tighten any bound skips the tightening
  pass, the data for conflict analysis is computed at a row's first tightening instead of every visit, and finite
  bounds take a short path in the activity sums. On instances with dense knapsack rows the tree runs 20-27% faster
  (mas74 81 -> 59 s, gen-ip002 91 -> 73 s on an M4 Pro, 4 threads).
- **Deterministic mode: a work clock.** The dual simplex counts its work (about one unit per nanosecond, measured
  on 21 models), sub-MIPs take a work budget, and the root heuristics of `--deterministic` use the same caps as
  the default mode, expressed in work instead of LP iterations times model size. Results stay bit-identical from
  run to run.
- **Benchmarks.** The full MIPLIB 2017 benchmark set (240 instances, 120 s, 4 threads) with seeds 0, 1, 2: 84, 85
  and 88 solved (HiGHS 74, SCIP 65), no wrong answer; BENCHMARKS.md has the per-instance table, now generated by
  `tools/bench_report.py`.
- Opt-in switches for experiments, off by default (no measurable gain on the 63-instance set yet):
  `MILP_ROOT_LNS_ASYNC=4` (the root's closing LNS rounds run beside the tree), and for deterministic mode
  `MILP_DET_HEUR_SYNC=1`, `MILP_DET_CUT_SYNC=1` (the background heuristics' solutions enter before the root
  heuristics and at every cut round), `MILP_DET_LNS_GAP_SCALE=1`, `MILP_DET_EARLY_LNS=5e9` (mutation sub-MIPs
  during the root on the work clock).

## v0.10.2 — 2026-11

- Nonconvex models: a first-solution heuristic before the search ("fix-and-solve"). The columns of a vertex cover
  of the products' graph are fixed at a point's values, which leaves a model without nonconvex terms; its solution
  is a solution of the model, and the solve repeats with another cover while the objective improves. Where the
  fixed model is infeasible, the two sides alternate while minimizing the violation of the rows (slack columns),
  from up to four starting points. A fifth of the time limit at most; `MILP_SPATIAL_FIX=0` turns it off. On
  QPLIB's 261 nonconvex instances (120 s) popso now returns a solution on 135 (v0.10.1: 111); the number proven
  optimal is unchanged (23).
- Nonconvex models, opt-in: `MILP_SPATIAL_OBBT=1` tightens the factors' bounds over the relaxation before the
  search (each factor minimized and maximized, with the objective cutoff of the solution in hand). Off by default:
  no gain on QPLIB's nonconvex set.

## v0.10.1 — 2026-11

- **Fix (wrong answer in v0.10.0):** in spatial branch-and-bound a product with an integer factor was judged at
  the factor's LP value. A binary at 1e-8 (integral within the tolerance) times an unbounded factor at 5e8 then
  counted as a product of about 5, and such a point could be returned as a solution although no point with the
  binary at 0 satisfies the row (found by the fuzz test: an incumbent of 2.9e17 on a model whose optimum is 63).
  Integer factors now count at their rounded values, in the search and in the final check of the solution.
- Nonconvex models whose products all have a binary factor once the factors' implied bounds are known (bounds from
  the linear rows, not only the columns' own) are linearized exactly and solved as MILPs. A general integer factor
  with a range of at most 255 counts through its binary expansion (`x = l + sum c_k b_k`, so
  `z x = l z + sum c_k z b_k`). `MILP_SPATIAL_LINEARIZE=0` turns it off.

## v0.10.0 — 2026-11

- **Nonconvex quadratic models** are solved by spatial branch-and-bound instead of ending with the status
  `NONCONVEX`. Every product `x_i x_j` of a quadratic row that is not convex, and of the objective if that is
  not convex, becomes a column with its McCormick rows over the factors' bounds (a square: its secant and
  tangents); convex rows and a convex objective stay as they are (outer approximation). At a point that
  satisfies everything else, the search adds the McCormick rows of the node's own bounds to that node's LP and
  branches on a factor of the most violated product, continuous columns included, until every product holds to
  1e-6. Product bounds follow the factors' bounds at every node, and factor bounds follow the products'.
  - Factors without finite bounds get them from the linear rows, from the square terms of the quadratic rows and
    from the convex part of the model (the column minimized and maximized there) where possible; otherwise a
    product has only the McCormick rows its finite bounds allow, and the search branches until the domain is
    bounded. A model that is itself unbounded may then run to the time limit without a verdict.
  - The solution is checked on the model as given (products recomputed from the factors); a point that violates a
    row by more than 1.5e-6 relative is not returned.
  - `NONCONVEX` remains for nonconvex models with logical constraints (indicators, SOS, semi-continuous columns)
    and with `MILP_SPATIAL=0`.
  - This is a first version with plain McCormick relaxations: exact, and checked against SCIP on random models
    (`benchmarks/tools/nc_fuzz.py`), but slow on dense nonconvex QPs. On QPLIB's 261 nonconvex instances with continuous or general integer
    variables it proves 22 optimal in 120 s (SCIP: 30); see BENCHMARKS.
- Benchmark harness: `benchmarks/tools/qplib.py --nonconvex` converts QPLIB's 261 nonconvex instances with
  continuous or general integer variables (`benchmarks/sets/qplib_nonconvex.txt`); the reference wrapper takes
  the gap and SCIP's feasibility tolerance from `POPSO_REF_GAP` / `POPSO_REF_SCIP_FEASTOL` for comparison runs
  under popso's own settings.

## v0.9.0 — 2026-11

- Mixed-integer models with quadratic constraints get a light presolve before the convexity check and the cone
  detection. Cone members that are only copies of other columns (a continuous column whose one linear row is an
  equality with one other column, as conic benchmark format conversions define every member) are replaced by
  those columns in the quadratic rows (pure scalings only, so a cone stays a cone); and a constraint `sum q x^2 <= c t` whose `x` are
  switched off by one binary `y` (`x <= u y`, `x >= 0`) becomes the rotated cone `sum q x^2 <= c t y` (the
  perspective reformulation: the same integer points, a tighter relaxation; fixed columns in such a row's
  quadratic terms are folded first). The model keeps its columns and rows, and the solution is checked against
  the model as given, with a solve of the model as given if the check fails. `MILP_QUAD_PRESOLVE=0` turns it off.
  Bounds of the columns in quadratic rows can also be tightened from the linear rows
  (`MILP_QUAD_PRESOLVE_BOUNDS=1`; off by default: no gain on CBLIB overall).
- Rotated cones switched by a binary (`x^2 <= c u z`, `z` binary) are enforced as implications (`z = 0` fixes
  `x = 0`; an integral point that violates one is branched on `z`) where no row with a big-M says so: tangent
  cuts reach `x = 0` only in the limit there. `MILP_OA_CONE_IMPL=0` turns it off.
- An integral node point that violates the quadratic constraints after a round of tangent cuts has its continuous
  part solved by the conic interior-point method with the integers fixed: a feasible point becomes an incumbent
  candidate and gives tangent cuts at the subproblem's optimum, an infeasible assignment gives cuts from the
  infeasibility certificate. Cones that the fixings flatten (no interior) are handled as the linear constraints
  they are. `MILP_OA_INT_NLP=0` turns it off.
- `--deterministic` with quadratic constraints: the tangent cuts of a node are rows of that node's LP while it
  is processed (they reach the shared cut pool at the next synchronization point as before), so integral points
  that violate the constraints are cut off at the node, as in the default mode.
- The QP barrier accepts a point by each row's own violation (relative to that row's side), no longer relative
  to the largest side of all rows.
- Probing no longer runs away on continuous columns whose domains have shrunk to rounding errors: two such
  columns could tighten each other by 1e-18 per step without end, and the record of the steps took the memory
  (neos-5104907-jarama: 9 to 15 GB after the root, now 1.8 GB). Such a column counts as fixed, and one probe's
  chain of bound changes is capped.
- The simplex's primal loop switches to Bland's rule after many pivots in one call: with Dantzig pricing it
  could cycle on a degenerate vertex (one node LP of CBLIB's clay0305h ran into the time limit).
- Two opt-in settings for runs that start with an incumbent (issue #4): `MILP_ROOT_LNS_FIRST=1` runs the root's
  neighbourhood searches before the dives, `MILP_ROOT_LNS_ADAPT=f` lets them continue while they improve the
  incumbent, up to the fraction `f` of the time left. Neither is a default: on the warm-start benchmark set
  their effect is inside the run-to-run noise.
- Benchmark harness: `run.py --save-sols DIR` keeps verified feasible solutions as start files, `run.py --starts
  DIR` and `ab.py --starts DIR` run with them (warm-start benchmarks; `benchmarks/sets/warmstart.txt`), and
  `ab.py --primal` also compares the primal gap of the final solutions.

## v0.8.4 — 2026-11

- The root stops at once when an incumbent found before the root LP ended (a user start, feasibility jump, the
  local MIP) already meets the gap tolerance at the root bound; before, the test ran only when a new incumbent
  arrived, and the search went on with the root heuristics, strong branching and the tree. Opportunistic mode.
  Contributed by Clay Cantrell (#3).

## v0.8.3 — 2026-11

- A user start that presolve's dual reductions cut off (its presolved image violates rows although the start is
  feasible) is repaired: its integer values outside the violated rows are kept and the rest is completed by a small
  sub-MIP, which becomes the first incumbent. Before, the start only bounded the search, and the heuristics that
  start from an incumbent had nothing to work with (a 43k-column scheduling model: no solution beyond the start in
  39 s; with the repair optimal in 11 s). The log says when a start is repaired or only bounds the search.
  `MILP_START_REPAIR=0` turns it off. Contributed by Clay Cantrell (#1, #2).
- Solution / start files: a line starting with `#` is a comment unless it reads `<column> <value>` for a column
  whose name starts with `#` (valid in LP files; such a start was ignored entirely).
- CLI: `--abs-gap <abs>` sets the absolute MIP gap (the C API's and Python's `mip_abs_gap`).

## v0.8.2 — 2026-11

The first release on PyPI (`pip install popso`; v0.8.1's wheels were never uploaded). macOS wheels (Apple silicon
and Intel, macOS 11+) build on the current GitHub macOS runners: number parsing and formatting fall back to
`strtod` / `snprintf` where the macOS deployment target predates the system library's floating-point `from_chars`
(macOS 26) or `to_chars` (13.3). No solver changes.

## v0.8.1 — 2026-11

`pip install popso`: wheels for Linux (x86_64), macOS (Apple silicon and Intel, 11+) and Windows (x86_64) with the
`popso` command and the Python bindings, published to PyPI by the release workflow; `pip install .` builds from a
source checkout (CMake, a C++20 compiler). The Python package's metadata moved to the top-level `pyproject.toml`
(scikit-build-core; the version comes from CMakeLists.txt). No solver changes.

## v0.8.0 — 2026-11

Quadratic constraints and cones: convex quadratically constrained models (QCQP / MIQCQP) and second-order cone
programs (SOCP / MISOCP), read from MPS `QCMATRIX`, LP-format brackets in constraints or the conic benchmark format
CBF, solved by outer approximation inside the MILP search with a new conic interior-point method for continuous
models and root relaxations; products of binaries in constraints and objectives are linearized exactly, so
nonconvex models over binaries are solved as MILPs. Continuous QPs go through the conic method first, MIQPs race the
MIQP search against the outer approximation. On QPLIB and CBLIB (1 thread, 120 s) popso solves 186 of 346 models,
SCIP 101 (from its 300 s references). The MILP search is unchanged apart from fixes (core set: no regression).

**Quadratic constraints (convex)**
- Models may have quadratic terms in their constraints: MPS `QCMATRIX` (and CPLEX's `QSECTION <row>`), LP-format
  `[ ... ]` on a constraint's left side; they are written back as `QCMATRIX` and carried by `--write-anon`.
- Solved by outer approximation inside the MILP search, for continuous and mixed-integer models alike: each convex
  quadratic row (positive semidefinite towards a finite upper side, negative semidefinite towards a finite lower side;
  ranged or nonconvex rows are reported as such) is kept out of the LP and represented by gradient cuts, from tangent
  planes at the start, the root cut loop, and at every node while the LP point violates it; every candidate point is
  checked against the rows, and one that only violates them gets its continuous part from the fixed-integer outer
  approximation. A convex quadratic objective goes along as the epigraph row 1/2 x' Q x - eta <= 0. Presolve,
  symmetry handling and restarts are off for these models for now. 240 random convex MIQCQPs (2 to 9 columns,
  continuous / integer / binary, quadratic objectives in a quarter) agree with SCIP 10 within 1e-5, except three
  where SCIP's answer profits from its 1e-6 tolerance on a degenerate row.
- Second-order cones written as quadratic rows are accepted although their quadratic part is indefinite:
  `x'x <= t^2` (and with weights, shifts and a constant: one sheet of a hyperboloid) over `t >= 0`, and the rotated
  `x'x <= c u v` over `u, v >= 0`. Their cuts are tangents of the norm form `||x|| - t <= 0`, and a point is judged
  by that form too: the squared form's tolerance would let a column reach `sqrt(1e-6)` at the cone's apex. The
  benchmark harness's verifier does the same (a SCIP point with `x^2 <= t^2 + 9e-10` at `t = 0`, i.e. `|x| = 3e-5`,
  no longer passes as a better optimum).
- A conic interior-point method (homogeneous self-dual embedding, Nesterov-Todd scaling, Mehrotra predictor-corrector,
  as in ECOS) solves the continuous relaxation in second-order cone form: convex quadratic rows become rotated cones
  through a factor of their matrix, cones stay cones. Continuous models are solved by it outright (the 13 continuous
  convex QCQPs of QPLIB in 0.03 to 4.2 s each, objectives within 1e-6 of QPLIB's; the outer approximation solved one
  of them in 60 s); with integer variables, its optimum gives the first tangents, so the root LP starts at the
  relaxation's bound. `MILP_CONIC=0` turns it off. A convex quadratic objective enters the conic method directly
  (Clarabel's embedding), not through a cone.
- Continuous QPs are solved by the conic method first, with row duals and reduced costs from its duals; anything but
  an optimum or the time limit goes to the QP barrier (it claimed three feasible Maros-Meszaros QPs with objectives of
  1e9-1e12 infeasible). The barrier stalls on some QPs (QPLIB_8559 / 8567: no solution in 60 s; conic 5 s). QPLIB QPs
  (server, 120 s): 20 -> 22 of 25 solved, shifted geomean 0.83; Maros-Meszaros (132, 60 s): 123 -> 125, 0.96, the same
  objectives. `MILP_QP_CONIC=0`: the barrier only.
- MIQP (default mode, 2 threads or more): the MIQP branch-and-bound (1 thread) races the outer approximation in the
  MILP search (the other threads); the first conclusive answer stops the other, else the better incumbent with the
  tighter bound. QPLIB MIQP + generated MIQPs (120 s): the same 19 solved at the same speed, and incumbents where
  neither finishes (QPLIB_5577 / 5924: none before, now within 0.03% / 0.2% of QPLIB's optimum). `MILP_MIQP_RACE=0`
  turns it off.
- Quadratic rows: the fixed-integer repair of a candidate point (its continuous part re-solved with the integers
  fixed, the conic method as the fallback) is remembered by integer assignment, so a repeated assignment costs
  nothing. Deterministic mode, which has no node outer approximation, repaired the same points node after node:
  portqc_hard_1 went from the time limit at 60 s to optimal in 2.2 s (3 repairs, 1021 repeats).
- The LP-guided sub-MIP heuristic's dive re-solves (restoring an LP point after a failed fixing) respect its time
  budget: on CBLIB uflquad-nopsc-30-300 (45300 rows) one ran 30 s past a 1.4 s budget, ending a 30 s run at 49 s.
- Deterministic mode: a round of the parallel search ends at its next node once the time limit has passed. Nodes
  whose work the round budget does not count (the fixed-integer repair of an integral point that violates quadratic
  rows) made one round run past the limit: portqc_hard_1 at 60 s ended after 91.7 s, now 60.3 s.
- Outer approximation at nodes: a fractional LP point is branched on once the quadratic rows' violations are below
  1e-4 (was 1e-7; integral points still need 1e-7): CBLIB (157, 30 s) solved 96 -> 102, shifted geomean 0.85; at 1e-7
  sssd-strong-20-8 spent about 13 rounds of cuts per node (37.9 -> 4.3 s). `MILP_OA_NODE_TOL` sets it.
- Conic method: a stall ends it (the worst residual or gap not halved in 10 iterations on the way to an optimum: its
  best iterate within 1e-6, else a numerical error and the caller's fallback): QPLIB_10038 crept for 45 iterations of
  0.9 s to the time limit, now the QP barrier takes over after 22 s.
- Conic method: optimal also requires the primal and dual objectives to agree, relative to the objective with its
  constant (Clarabel's gap): s'z alone, relative to `c'x + 1/2 x'Px`, let Maros-Meszaros GOULDQP3 (a constant of
  ~29648 cancelling it) end at 2.062811 against the optimum 2.062784.
- Products of binaries are linearized exactly: in a quadratic row whose terms all involve binaries (a product of two
  binaries becomes a column y with y >= x_i + x_j - 1, y <= x_i, y <= x_j; a binary's square the binary; a binary
  times a column with finite bounds a column with the four McCormick rows; a term with a fixed column a linear term),
  convex or not, the row becomes linear; likewise a nonconvex objective whose terms all qualify, so such models (QPLIB
  classes QBL, QBN, LBQ, QBQ) are solved as MILPs instead of reported `NONCONVEX`. On QPLIB's quadratic knapsack rows
  (class LMC) the linear rows propagate and cut much better than tangent planes: QPLIB_10010 optimal in 10 s
  (2.3% gap at 60 s before), 8 of 10 within 60 s (2.5 to 29 s; SCIP 6 of 12 in 300 s). Only the side of y = x_i x_j
  that a row or the objective needs is written (one row per product in a <= row with positive coefficients). `MILP_QBIN_LINEARIZE=0` turns it off (else: at most
  that many new columns, default 200000), `MILP_QBIN_CONT=0` keeps binary-bounded products quadratic,
  `MILP_QBIN_OBJ=2` linearizes convex objectives too (0: none).
- MIQP: when the MIQP search's QP relaxations fail numerically without a solution, the outer approximation in the
  MILP search takes over (QPLIB_10040 / 10057 / 10060, nearly singular Q accepted as convex up to the 1e-6
  perturbation: NUMERIC in 0.1 s, now OPTIMAL in 0.1-0.4 s).
- A cone row's violation is its norm form's distance relative to the cone's constants only (as a linear row's to its
  side), no longer relative to the head: a rotated cone written as `(u - v)^2 + 4 x^2 <= (u + v)^2` (CBLIB's clay
  instances, through affine member columns) let `x` reach 1.5 at `u = 0, v = 6575`, and clay0304h ended "optimal"
  6% below its optimum (37877.8 vs 40262.39). The benchmark harness verifies cones the same way.
- The reported bound of a search ended by an incumbent within the gap of the root LP bound (or the trivial bound) is
  that bound, no longer the incumbent itself (which claimed a zero gap while the optimum could lie up to the gap
  below it).
- QP: a barrier iterate with a NaN part could be kept as the best one and reported optimal with objective `nan`
  (QPLIB_10034: after its first point was retried for violating the rows by 2e-6); now such an iterate is a
  numerical error, and when the retry fails the first point is returned (marked approximate).
- QP: a barrier point that violates the rows by more than 1e-6 is first projected onto the violated and active rows
  (a sparse least-squares correction, the columns clipped to their bounds), before the slower retry without scaling
  (QPLIB_9002: 5e-5 -> 6e-7, 0.14 s instead of 2.0 s; QPLIB_10034: 2.2e-6 -> 9e-10 where the retry failed).
- QP convexity check: a cross term of at most 1e-6 (relative) on a column without a square term is accepted with that
  much added to the two diagonals (QPLIB_8515: `1.5625e-8 x2 x3` with no `x3^2`, reported nonconvex; QPLIB counts it
  convex), within the tolerance already documented for round-off in Q.
- Duals for continuous models with quadratic constraints, from the conic method: row duals (a quadratic row's
  multiplier included) and reduced costs `d = c + Qx - A'y - sum_q y_q grad q(x)` (`--duals`, `popso_get_duals`, Python
  `Result.duals`).
- MPS files are read as a stream (gzip data decompressed in pieces, names kept, the rest of each line dropped): the
  whole text is no longer in memory (QPLIB_10007, a dense `QCMATRIX` of 19 million lines: 1.59 -> 1.06 GB peak).
- MILP: the feasibility-jump helper reports its best point at most every 3e7 effort units (~0.1 s) after the first
  (`MILP_FJ_REPORT`, before 0: every improving point; savsched1's 2335 points cost 8.4 s of checks). Core set, 4 seeds:
  time ratio 0.986 [0.955, 1.019], solved 218 -> 219 of 252.
- CBF input (the conic benchmark format of CBLIB, versions 1-3): `.cbf` / `.cbf.gz` or `--format cbf`; cones F, L+,
  L-, L=, Q and QR on variables and rows become bounds, linear rows and cone rows.
- A fixed-integer subproblem whose outer approximation stops short of the quadratic rows' tolerance (a cone's apex) is
  solved by the conic method instead (CBLIB estein4_A ended NUMERIC: nodes dropped as failed LPs).
- Time limit: the crossover's LU factorization now stops at the deadline (every 64 pivots); a large root basis kept
  highschool1-aigio running 3 minutes past a 120 s limit at 12 threads.
- Mixed-integer conic models: the relaxation's integers rounded and fixed, the continuous rest by the conic method,
  give a first incumbent when feasible.
- C API: `popso_add_qrow_terms`, `popso_num_qrow_terms`, `popso_get_qrow_terms` (monomial coefficients: `(i, j, c)`
  is `c x_i x_j`). Python: comparing a quadratic expression with `<=` / `>=` gives a quadratic constraint
  (`m.add_constr(x * x + y ** 2 <= 2)`), `Model.get_qrow_terms(row)` reads one back; a quadratic `==` is a
  `TypeError` (not convex).
- `MILP_MIQP_OA=1` (opt-in): other convex MIQPs the same way instead of the MIQP branch-and-bound. Correct on the
  generated MIQP families (objectives within 1e-7 of the MIQP search), but much slower on their dense objectives
  (miqprand_medium 11 s against 0.02 s): gradient cuts are a weak model of a dense quadratic, which the MIQP search
  solves exactly at every node.
- Benchmarks: generated MIQCQP families `portqc` (cardinality-constrained portfolio under a risk budget, a dense or
  factor-model quadratic row) and `qcrand` (random convex quadratic rows over general integers), tiny to hard, with
  SCIP references; the harness's MPS reader and verifier take `QCMATRIX` / `QSECTION <row>`.
  `benchmarks/tools/qplib.py` fetches QPLIB's convex instances and converts them to MPS, checking each conversion
  against QPLIB's published solution point.

## v0.7.0 — 2026-11

MILP: objective propagation with clique implications, a root cut loop that backs off on wide models,
faster clique and c-MIR separation, the trivial objective bound (zero-objective models end at the first
feasible point), presolve substitution with bounds implied by other rows and dual aggregation onto
variable upper bounds, a concurrent barrier on large MIP roots, safe dual bounds, and a faster
`--deterministic` mode. MIQP: sums of squares of integer variables are solved as a MILP with exact
tangent rows. New tooling to share a model or its profile without its data (`--write-anon`,
`--profile`). Several correctness fixes, also released as v0.6.2 and v0.6.3.

**Benchmarks**
- 63-instance MIPLIB 2017 subset (120 s, 4 threads), seeds 0 / 1 / 2: 61 / 60 / 63 solved, shifted
  geometric mean 9.4 / 8.7 / 7.9 s (v0.6.0: 59 / 61 / 59, 9.0 / 9.2 / 9.0 s); over all 189 runs 184
  solved and 8.7 s against 179 and 9.0 s.
- Full MIPLIB 2017 benchmark set, 240 instances (AMD EPYC 4465P, Linux, 120 s, 4 threads, references
  measured on the same machine): 89 solved, shifted geometric mean 56.0 s (HiGHS 74 / 66.3 s, SCIP 65 /
  69.1 s); 11 solved by popso only, 7 by HiGHS or SCIP but not popso. (v0.6.0's run was on an Intel
  i7-7700K: 75 solved, HiGHS 63, SCIP 53.)
- 43 hard MIPLIB 2017 instances (600 s, 4 threads): 16 solved, shifted geometric mean 298.5 s (v0.6.0: 18,
  281.5 s; HiGHS 12, SCIP 6). Solved again: neos-1171737, neos-1456979; not solved in this run: app1-2,
  csched007, icir97_tension, supportcase26 (seed-dependent: with seed 1, v0.6.3 and v0.7.0 each solve
  csched007 only).
- Generated models (1 thread, 120 s): 152 of 153 solved (v0.6.0: 146 of 148), including the new
  `sqtrack` family (production targets in squares of integers, 0.02-0.14 s each).

**Root cut loop on wide models**
- Separators back off: one none of whose cuts was selected sits out the next 2^(k-1) - 1 rounds after its
  k-th such call in a row, and runs every round again once a cut of it is selected. Only calls worth at
  least 1e7 work units (~10 ms; the separator's own count, at least one pass over the matrix) count, so
  small models keep their cut loop. On the 41 large-LP MIPLIB roots over a third of the separation time
  went to calls without a kept or selected cut (opm2-z10-s4: clique cuts, 2.4 s per round, none found;
  snp-02-004-104 and uccase12: c-MIR ~1 s per round after round 3). `MILP_SEPA_BACKOFF=0`: off.
- Gomory cuts stop a round after 20 tableau rows in a row too dense for the cut pool, when the previous
  round's rows gave no cut and the round's work has reached 1e7 units. neos-4413714-turia (190k columns)
  computed 500 such rows per round from round 5 on: Gomory 11.4 -> 1.5 s, first root LP and cuts 29.6 ->
  21.8 s with 39 instead of 26 rounds (Mac, 2 threads). `MILP_GOMORY_DENSE_STOP=0`: off.
- The cut loop's work budgets count the work the separators report (Gomory's tableau rows, c-MIR's
  aggregations, implied-bound checks, clique graph scans) instead of a Gomory estimate (`MILP_SEPA_WORK=0`:
  the estimate), and a plateau after the bound moved ends the extra cheap rounds once its work exceeds the
  cap of the flat rounds at the start (lectsched-5-obj: 17 rounds / 14 s without gain, its root 33 -> 10 s;
  `MILP_PLATEAU_WORK=0`: off).
- `MILP_CUT_PROFILE=1` (verbosity 2) logs per round and separator the time, work, candidates, cuts kept,
  selected and binding, and the re-solve's work and bound gain.

**Objective propagation with clique implications**
- Once an incumbent is known, a binary whose value 1 (or 0) forces other binaries off their cheaper value
  through the rows (two items of a row side that cannot both be 1: for a x + C y <= C with C = sum a, y
  and every item) is fixed when the objective of those forced moves alone exceeds the room between the
  bound the column bounds give and the incumbent. Applied between the root cut rounds (the fixings stay in
  the root LP) and with every later incumbent (global bounds; the root is processed again when they cut
  off its LP solution). Like reduced-cost fixing, it keeps every point better than the incumbent.
  hypothyroid-k1 (Mac, 4 threads, 3 runs): 83-85 s -> 3-6 s, solved at the root in 2.8-2.9 s (local
  MIP's incumbent at 1.3 s fixes 74 binaries: root LP -2902.85 -> -2851, the optimum); `--deterministic`
  2 threads 72 -> 52 s (68 fixings at the root node). `MILP_OBJ_CLIQUES=0`: off.

**Trivial objective bound**
- The search starts from the bound the column bounds alone give (offset + sum of min(c_j lb_j, c_j ub_j) over
  the presolved model; the offset for a zero or constant objective), and ends as soon as an incumbent meets
  it: status OPTIMAL with that bound, after postsolve as usual. In the default (opportunistic) mode the stop
  also interrupts whatever still runs for the search (root LP, cut loop, heuristics, sub-MIPs).
  ns1116954 (zero objective): local MIP's point at 3.4 s used to wait for the 131k-row root LP (50 s; 56 s
  in all, or the time limit with bound -inf); now OPTIMAL at 3.4 s. Smaller gains where the optimum is the
  trivial bound (the only core instances where it triggers; 4 threads, seeds 0-2): decomp2 0.34 -> 0.14 s,
  cbs-cta 3.2 -> 3.0 s, neos-3004026-krka 0.29 -> 0.20 s.
  Runs stopped at a limit report the trivial bound instead of -inf where it is better. `--deterministic`
  takes incumbents at deterministic points only and stops there (no interrupt), so deterministic runs stay
  reproducible; they are unchanged where no incumbent meets the bound. `MILP_TRIVIAL_BOUND=0`: off.
- `--deterministic`: the feasibility-jump / local-MIP helper's points also enter during a long initial root
  LP, every 5000 simplex iterations (deterministic points; `MILP_DET_ROOT_SYNC=k`: every k, 0: off). The helper
  used to stop after a few milliseconds of work until the root LP and its cut loop had finished. ns1116954
  (2 threads): OPTIMAL at 22 s, was the time limit without an incumbent (local MIP's point was taken too
  late). Runs whose initial root LP needs fewer than 5000 iterations are unchanged.

**Presolve: substitution with bounds implied by other rows**
- A column substituted out of an equation counts as implied free also when its other rows imply its
  bounds (given the bounds of their other columns), not only the equation itself: the equation is then
  removed instead of kept as the column's bounds. Rows whose coefficient is more than 10x smaller than
  the equation's are not used (postsolve would move their tolerance into the equation).
  `MILP_PRESOLVE_OFF=subst_implied` turns it off.
- Such substitutions, and those that keep the equation, may add up to 8 nonzeros (before: none for a
  kept equation) for continuous columns; a kept equation only after the first probing pass and not for a
  column with a variable bound (`x <= u y`: the cut separators aggregate through those flows; beasleyC3
  and mc11 went from ~15 s to the 120 s limit without this rule). `MILP_PRESOLVE_OFF=subst_fill`.
- Presolved sizes: csched008 294 x 1496 -> 277 x 1466 (rows x columns), csched007 345 x 1749 -> 326 x
  1712, milo-v12-6-r2-40-1 4045 x 1749 -> 3813 x 1560, neos-4954672-berkel 771 x 672 -> 713 x 634,
  uct-subprob 1607 x 1824 -> 1268 x 1335, rocI-4-11 2802 x 1246 -> 2473 x 978, mzzv11 8336 -> 7872 rows,
  mzzv42z 6263 -> 6054.
- miplib_wide_core (120 s, 4 threads, seeds 1-2; the same binary with both knobs off vs on): 0.950x (90%
  CI 0.918-0.983), solved 119 -> 123 of 126; roll3000 34 -> 19 s, 30n20b8 TL -> 79 s, n2seq36q 44 -> 30 s,
  beasleyC3 17 -> 12 s; eil33-2 43 -> 62 s.

**Root cut loop stops when the gap is closed**
- The root cut loop does no further round once the incumbent closes the gap at the LP bound (incumbents
  from the helper threads arrive while it runs). cbs-cta: the incumbent 0, equal to the root bound, came
  at 1.8 s and 13 more flat cut rounds took the root to 8.2 s; now 2.6 s. `--deterministic` compares with
  the incumbent at the loop's start, so deterministic runs are unchanged. `MILP_CUT_GAP_STOP=0`: off.

**Branching on flat objectives (opt-in, off by default)**
- `MILP_FLAT_HYBRID=1`: when every candidate's pseudocost score is at the zero-gain floor, the conflict and
  inference scores decide. On sct2 and csched008 (the plateaus it was made for) the bounds do not move
  either way; verbosity 2 prints how many nodes branched without pseudocost gains.

**Adaptive large-neighbourhood search (opt-in, off by default)**
- `MILP_ALNS=1`: the tree's sub-MIP heuristics are chosen by a bandit that scores each neighbourhood by
  the improvement it finds per unit of LP work, mutation fixing rates adapt after every call, and two
  neighbourhoods join: proximity search (Fischetti and Monaci: minimize the distance to the incumbent
  under an objective cutoff, stop at the first point, recentre) and graph-induced mutation (free the
  integers near a random one in the variable-row graph). A fixing neighbourhood already searched to the
  end without a better point is not solved again. glass4 reaches its optimum through a chain of
  proximity steps in 0.3 s. On 79 MIPLIB instances where v0.6.0 ends more than 1% from the best known
  value, the mean primal gap at 120 s moves 0.316 -> 0.305 (not significant), and the core set is about
  2% slower, so it stays off. `benchmarks/tools/primal_gap.py` compares final primal gaps of two sides.

**Sharing models and profiles**
- `--write-anon FILE` writes the model as MPS with generic names (x1.., c1.., s1.., i1..), rows, columns,
  SOS sets and indicators in a seeded shuffled order (`--anon-seed N`, `--anon-keep-order`) and the numbers
  unchanged, so a model can be shared for debugging without its meaning; `--anon-map FILE` writes the
  name mapping for the user only. The exported model has the same optimum (tested on MILP, QP, MIQP, SOS,
  indicator and semi-continuous models).
- `--profile FILE` writes a JSON profile of the model and the run, with no names and no data: sizes, column
  types, row classes (the MIPLIB 2017 constraint classification), coefficient and bound ranges, row
  lengths, presolved sizes, status / times / nodes / bounds, and the incumbents over time with what found
  them.
- The MPS writer now writes ranged rows so that they read back exactly whenever MPS can express them.

**Presolve: dual aggregation onto variable upper bounds**
- A binary column x with cost <= 0 whose only up-lock is a one-sided row with a binary y, where the row
  holds at y = 1 whatever its other columns are and admits no x = 1 at y = 0 (sum_S a_k x_k <= (sum_S
  a_k) y, or x <= y), equals y in some optimal solution and is substituted by y.
  `MILP_PRESOLVE_OFF=dual_agg` turns it off.
- neos-787933: 61944 aggregations, presolved 1897 x 236376 -> 131 x 1339 (was 1897 x 63708), optimal
  in 1.1 s (was the 120 s limit; HiGHS times out too). The rule fires on 3 core and 20 of the 240
  benchmark instances; on those 21 (120 s, 4 seeds): 0.810x, solved 25 -> 28 of 84.

**Large MIP roots: concurrent barrier**
- MIP roots with at least 200k nonzeros after presolve run the barrier next to the dual simplex once the
  simplex has run 2 s (opportunistic mode, 2 or more threads; `--deterministic` stays on the dual
  simplex), and the first to finish wins. After a barrier root, the root's cut, dive and LNS budgets
  count the iterations the dual simplex would have needed, the vector-length dive runs first with up to
  the barrier's time, and the crossover basis gets exact pricing weights. triptim1: no root LP within 120
  s before; now optimal at the root (50 s on 2 threads). `MILP_CONCURRENT_MIP_NNZ=0`: off.
- An incumbent equal to the root LP bound ends the search at once, also while root heuristics still
  run (opportunistic mode; `MILP_ROOT_GAP_STOP=0`: off).
- A search stopped before the root's children exist reports at least the root LP bound
  (`MILP_ROOT_BOUND_FLOOR=0`: off).
- Large-LP MIPLIB set (41 instances with 150k-1.2M nonzeros, 2 seeds): 0.988x, solved 11 -> 12 of 82;
  rail01 and neos-3988577-wolgan get a root bound within the limit (-84 instead of the trivial -1767, 119
  instead of 0). Core set unchanged in path (0.989x).

**Safe dual bounds**
- Each node LP's bound is checked against the Lagrangian bound of the LP's own duals, computed on the
  unscaled data with rounding error terms (Neumaier and Shcherbina). Where that bound is more than 1e-6
  relative below the LP objective (a dual infeasibility the scaled tolerances hid), it is used as the
  node's bound for pruning, the children and the reported bound, and the node is not closed by an
  integral LP point or used for reduced-cost fixing. The dual simplex's early stop at the cutoff carries
  the same error terms. It fires on a few MIPLIB models by 1e-6 to 5e-5 relative (app1-1, beasleyC3,
  neos17, swath1), costs 10-30 us per LP, and with the LP row-scaling fix undone it keeps var-smallemery-m6j6
  from a wrong OPTIMAL. `MILP_SAFE_BOUND=0`: off.
- The dual simplex's optimality test holds its dual feasibility tolerance (1e-7) for the row duals in the
  units of the model's rows, not of the internally scaled ones: on a row scaled up by 2^k the old test let
  duals of the wrong sign by up to 2^k x 1e-7 through, and the LP stopped with its objective above its
  optimum (the firings above). Such solves now go on with primal simplex pivots, so the node bounds are
  both valid and tight: the safe bound fires 4 times on the core set instead of 119 (deterministic, 60 s),
  at about 1e-6 relative, for under 0.1% more LP iterations. With the row-scaling fix of 0.6.1 undone,
  var-smallemery-m6j6's root LP reaches its optimum -156.06 (was -139.80). `MILP_LP_UNSCALED_DUAL=0`: off.
  Together with the next item, miplib_wide_core (120 s, 2 threads, seeds 1-4, both off vs on): 1.016x (90%
  CI 0.986-1.047), solved 211 -> 209 of 252, within the noise of these runs.
- An LP reported infeasible (node, strong branching probe, dive step, cut round, sub-MIP) now comes with a
  dual ray verified on the unscaled data with the same rounding error terms: the rows' sides weighted by
  the ray must exceed what the ray's combination of columns can reach over the column bounds. A ray that
  fails is retried once from a fresh factorization; if it fails again the LP counts as unsolved (a node is
  then branched on without it) instead of pruning. On the core set about 30k infeasible LPs are checked
  with no failure (5 pass only after the retry). `MILP_FARKAS_CHECK=0`: off.

**Root Gomory cuts keep tiny tableau entries**
- Gomory mixed-integer cuts left tableau entries below 1e-11 out of the row without their bounds, the
  same hole as the node tableau cuts fixed in v0.6.1 (no violated root cut was seen). They are now kept
  and removed later together with their bounds. Core set (120 s, 4 seeds): 0.987x, solved 210 -> 215 of
  252. `MILP_GOMORY_KEEP_TINY=0`: the old drop.

**Objective cutoff propagated on the global bounds**
- Each new incumbent propagates c x <= cutoff over the global bounds; the integer tightenings become
  global like root reduced-cost fixings and count for the restart rules. neos-4413714-turia (min z with
  z >= sum_k d_ik x_ik): the first incumbent fixes 95.7% of its 190k binaries, the root restarts on a
  3660 x 8478 model, and the run ends optimal in 74-92 s (was the 120 s limit). `MILP_GLOBAL_OBJPROP=0`:
  off.

**Zero-objective (feasibility) models**
- Symmetry: SST rows also on orbits of continuous columns, by default only when the objective is zero
  (`MILP_SST_CONT=1`: all models, `0`: off); on models with an objective they slowed the search.
- Branching: the flat-objective hybrid rule (conflict and inference scores) is on by default when the
  objective is zero, with conflict scores recorded; the inference history counts the node's own branching
  only.
- The cut pool's per-node rounds count propagation prunes as evidence on zero objectives (almost every
  leaf closes by propagation there; 90% of the run went into pool rounds).
- fhnw-binpack4-4 (infeasible 2D packing): proved infeasible in 3-6 s (was the 120 s limit; SCIP 14-17
  s). Zero-objective MIPLIB set (7 instances, 4 seeds): solved 12 -> 16 of 28.

**Parallel c-MIR separation at the root (opt-in, off by default)**
- `MILP_MIR_PAR=1`: the root cut loops' c-MIR start rows run on the search's threads (less the
  feasibility-jump helper while it runs), in fixed chunks of 64 with the work budgets checked between
  chunks, so the cuts are the same for any thread count. 4 threads (Mac): app1-1 root 14-15 -> 7-10 s,
  h80x6320d 17-21 -> 12-13 s. Off: unchanged.

**Faster clique separation**
- The clique separator's greedy growth tested each candidate literal against its own neighbour list;
  it now counts, per literal, the clique members it is adjacent to (updated only when a member joins).
  The same cuts (checked round by round on six MIPLIB models), much cheaper on dense conflict graphs:
  qap10's clique separation took 0.2-2.5 s per round; its root now fits 25 cut rounds instead of 11
  in the same time share (bound 335.50 -> 336.13) and the solve takes 37.1 s instead of 42.5 s (4
  threads). `MILP_CLIQUE_COUNT=0`: the old test.

**ZI rounding at the nodes (opt-in, off by default)**
- `MILP_ZIROUND=1`: where simple (lock) rounding fails (root, every 8th node), ZI rounding (Wallace 2010, as SCIP's
  zirounding) shifts each fractional integer variable to an integer within the slack its rows and bounds
  leave at the current point, up to three passes. It stops in a search thread after 1000 calls with fewer
  than 1% feasible points (a call is a pass over the matrix). beasleyC3: its optimum 754 from ZI rounding
  (4 threads, seeds 1-2: 16.6 / 13.1 -> 15.4 / 11.0 s); `2`: at every node. Off by default: no measurable gain
  on the MIPLIB core set.

**Fewer incumbent updates from local MIP**
- Local MIP walks through long chains of slightly better feasible points and reported every one: on
  roll3000 40874 points in 2 s, 25904 of them new incumbents 0.29 apart, each with the incumbent checks,
  root reduced-cost fixing, and an incumbent callback, trace and log entry. After its first point it now
  reports the best point at most every 3e7 effort units (~0.1 s) and at its end; the search itself is
  unchanged (roll3000: the same 40874 points, 112 incumbent updates, local MIP's phase 2.1 -> 0.9 s).
  Default mode only (`--deterministic` takes the points at its sync points as before).
  `MILP_LMIP_REPORT=0`: every point.

**Deterministic mode: fewer waits for sub-MIP jobs**
- `--deterministic` runs sub-MIPs found during the tree beside the tree rounds and lets each result enter at
  the first round barrier where the tree has done enough LP work for it; the barrier waits while a job may
  still finish below that point. The job's credit per round is now the round's LP work / threads (was / the
  threads not running jobs, which credited a running job with several threads' work per round), it enters at
  2x its LP iterations (`MILP_DET_JOB_FACTOR`, was 1x), and sub-MIP jobs report progress after every root LP
  of their cut loop. pk1 at 4 threads: barrier waits 2.5 -> 0.5 s, 7.2 -> 6.0 s. MIPLIB core set
  (deterministic, 4 threads, 2 seeds): time ratio 0.973 [0.955, 0.989], solved 112 -> 111.
  `MILP_DET_JOB_SHARE=0 MILP_DET_JOB_FACTOR=1`: the old credit.

**Squares of integer columns solved as a MILP**
- A quadratic objective that is a sum of squares of integer columns (Q diagonal, every column with a
  nonzero entry integer, or continuous but implied integer by an equality row such as e = sum x - T over
  integer columns; convex in the model's sense; plus any linear terms) is solved as a MILP: on a
  binary x^2 = x; on a general integer, with d = x - c around a center c, d^2 = max over integers k of
  (2k + 1) d - k(k + 1), so a column t >= the tangents for k within 25 of the center (and a coarse grid
  beyond) stands for d^2. The centers come from the continuous relaxation; each MILP is a relaxation of the
  model (its bound is valid), its solution is scored with the exact objective, and where a value falls
  outside its tangents a window is added and the MILP solved again (at most 10 times). The tangents give the
  convex hull of x^2 on the integers, a much tighter relaxation than the continuous x^2 the MIQP search
  branches on. A user's model (141637 rows, 137899 integer columns, 265 squared integer errors): no
  incumbent after 180 s with the MIQP search (its root dive solves a barrier QP per step), optimal at the
  root in 10.9 s now (relaxation 6.8 s, MILP 4.1 s). `MILP_SQ_MILP=0`: the MIQP search; `MILP_SQ_WINDOW`,
  `MILP_SQ_ROUNDS`, `MILP_SQ_CENTER=0` (no relaxation, centers at 0).
- The MIQP search's dives stop after max(2 s, 3x the root relaxation's time) and log their relaxations and
  time: its root dive solved up to 200 barrier QPs before the tree (on that model 5-12 s each, with no log
  line); now 5 relaxations, 40 s, then the tree with its progress lines.

**Root heuristics beside the tree (opt-in, off by default)**
- `MILP_ROOT_HEUR_ASYNC=k`: with at least k threads (default mode), the first root's heuristics (dives,
  RENS, the root LNS rounds) run on a quarter of the threads (`MILP_ROOT_HEUR_SHARE`) while the tree starts on
  the others; the heuristic threads join the tree when done, and an in-tree restart is checked as soon as
  their incumbents have fixed columns. Their time caps (RENS up to 3x the root's time, the LNS rounds at
  least the root's time) did not shrink with more threads: at 12 threads they were 40-50% of n5-3's and
  kasai's solve time. Mac, 4 threads: n5-3 19.2 -> 15.5 s, kasai 32.9 -> 25.0 s, mc11 unchanged.

**Fixes**
- A root that ends past the time limit no longer starts a restart or a tree round (deterministic
  ns1116954: 123.4 -> 120.0 s with a 120 s limit).
- Wrong optimal answer after a restart whose presolve removed the incumbent (also in v0.6.3).
- The final solution no longer profits from the feasibility tolerance: an incumbent accepted within it (LP
  points and sub-MIP solutions may leave rows up to 1e-6 beyond their sides) could carry an objective a little
  better than the optimum (MIPLIB map16715-04: -111.00075 with 257 rows exactly 1e-6 beyond their sides, optimum
  -111; fastxgemm-n2r6s0t2: 229.9997 for 230). The search's final incumbent, if it violates a row or bound by more
  than 1e-9, has its continuous part re-solved with the integers fixed at a 1e-9 tolerance (once, at most 2 s).
  `MILP_FINAL_POLISH=0`: off.
- Memory on large roots: the root's concurrent barrier is not started when the solver already holds 40% of the
  memory limit, and gives up after its symbolic analysis when its factor would not fit in half the limit less
  that (MIPLIB gfd-schedulen180f7d50m30k18, neos-5104907-jarama and neos-5114902-kasavu went past 10 GB with an
  8 GB limit in the barrier).
- `--deterministic`: the root LP's waits for the feasibility-jump / local-MIP helper end at the time limit
  (MIPLIB gfd-schedulen180f7d50m30k18 with 12 runs at a time: killed at 144 s with a 120 s limit).
- Time limit on large roots: when the root's dual simplex stopped at the time limit, the concurrent barrier was
  not told to stop, and its crossover ran on (MIPLIB savsched1, 120 s limit: ended at 180-215 s; now 120.3 s).

## v0.6.3 — 2026-11

A correctness fix on top of v0.6.2. The benchmark numbers of v0.6.0 still apply.

**Fixes**
- Wrong optimal answer after a restart whose presolve removed the incumbent: a restarted search gets the
  incumbent before the restart as its start, mapped through the restart's presolve. A dual reduction of
  that presolve may remove the point (another optimal point is kept); the mapped point was then rejected,
  and its objective, which is not the incumbent's, became the restarted search's cutoff. Below the optimum,
  the search found nothing better and the old incumbent came back as optimal (MIPLIB neos-3083819-nubu,
  `--deterministic --threads 2 --seed 4` on x86: 6315970 reported optimal, optimum 6307996). The cutoff of a
  rejected start is now the start's own objective.

## v0.6.2 — 2026-11

A correctness fix on top of v0.6.1. The benchmark numbers of v0.6.0 still apply.

**Fixes**
- Wrong optimal answer after two root restarts: when the first restarted search found nothing better
  than the incumbent it started from, the second restart was handed that start in the previous
  problem's columns; the second restarted root was pruned against the mismatched point and the old
  incumbent came back as optimal (MIPLIB drayage-25-23 on x86: 101344.27 reported optimal, optimum
  101282.65). The restart now passes the start in the restarted problem's columns, and a start whose
  size does not match the problem is ignored with a warning.

## v0.6.1 — 2026-11

Correctness and time-limit fixes on top of v0.6.0. The benchmark numbers of v0.6.0 still apply.

**Fixes**
- LP row scaling: entries below 1e-9 of a row's largest no longer set its geometric scale. A data-noise
  coefficient (MIPLIB var-smallemery-m6j6: 8.9e-16 next to 106.75) scaled the row by 2^22, so the dual
  simplex's 1e-7 tolerance on its logical accepted an unscaled reduced cost of 0.138: the root LP
  stopped at -139.80 instead of -156.06, and a run claimed OPTIMAL at -141.53 (optimum -149.38).
- Node tableau c-MIR cuts dropped tableau entries below 1e-11 of the row's largest without their
  bounds, which is not a relaxation where a column has a huge range (MIPLIB neos-4413714-turia: a
  budget row with right-hand side 9e8; cuts violated by the optimum, a reported bound 46.47 above the
  optimum 45.37). A tiny entry now leaves only with its bound.
- Conflict analysis could read conflicts already freed by the bounded per-worker conflict pool: adding
  a learned conflict could drop conflicts the node's bound trail still referred to (MIPLIB
  neos-2657525-crna: a crash in 1 of 24 runs at 4 threads; none in 48 runs now).
- Root cut loop: when the root cuts do not move the bound and are removed, the LP continues from the
  initial LP's optimal basis. Removing a cut row whose slack was nonbasic dropped the whole basis and
  the LP was re-solved from scratch (MIPLIB triptim1: that re-solve ran for the rest of a 300 s run).
- Time limits: root dives are capped by the time left when each dive starts, not when it is queued
  (`--deterministic`, 2 threads: ns1116954 ended at 235 s with a 120 s limit, now at 122 s), and
  feasibility jump checks the time limit before publishing each point (savsched1 ran 6 s past it).
- Deterministic runs give different node counts than v0.6.0 where the changed cuts or LP scaling apply.

## v0.6.0 — 2026-11

MILP: presolve sparsify, probing liftings over repeated passes with kept implications, repeated root
restarts, cheaper roots, budgets for the heuristics' LPs, a column-scaled cost perturbation in the dual
simplex, faster Forrest-Tomlin updates and compact open-node storage. Time limits are kept on very large
models.

**Benchmarks**
- Full MIPLIB 2017 benchmark set, 240 instances (Intel i7-7700K, Linux, 120 s, 4 threads), first run:
  75 solved, shifted geometric mean 62.5 s (HiGHS 63 / 76.2 s, SCIP 53 / 77.5 s); 10 solved by popso
  only, 7 by HiGHS or SCIP but not popso.
- 63-instance MIPLIB 2017 subset (120 s, 4 threads), seeds 0 / 1 / 2: 59 / 61 / 59 solved, shifted
  geometric mean 9.0 / 9.2 / 9.0 s (v0.5.0: 58 / 59 / 61, 10.7 / 10.8 / 9.9 s); about 14% faster over
  the three seeds (all 189 runs: 9.0 s against 10.5 s, 179 against 178 solved).
- 43 hard MIPLIB 2017 instances (600 s, 4 threads): 18 solved, shifted geometric mean 281.5 s (v0.5.0:
  15, 324.9 s; HiGHS 12, SCIP 6). Newly solved: app1-2, graphdraw-domain, icir97_tension,
  neos-3216931-puriri, supportcase18; glass4 534 -> 23 s. neos-1171737 and neos-1456979 are now
  unsolved at 600 s.
- Generated models (1 thread, 120 s): 146 of 148 solved, as v0.5.0 (binpack_hard_1 and gap_hard_1).
- Measured with the release candidate; the fixes since then are listed below (Time limits on large
  models, Fixes).

**Node-LP incumbents re-solved warm at a tight tolerance**
- When a node LP point is integral but, rounded, violates the model by more than 1e-9, the node LP is
  re-solved from its basis with the integer columns fixed and primal tolerance 1e-9. Its 1e-6 slack could
  grow past the model check after postsolve (dano3_5: 2.7e-6), and the cold fixed-integer re-solves that
  repaired such points could run out of time on large LPs (dano3_5: 30k iterations), so the solve was
  repeated without presolve and ended without a solution. `MILP_POLISH_LP=0` turns it off.
- miplib_wide_core (120 s, 4 threads, seeds 1-2): neutral, 1.026x (90% CI 0.994-1.060), solved 120 -> 121
  of 126.

**Presolve: sparsify**
- Equations are added to the rows of their shortest column, `r += lambda e`, when that cancels more
  entries of r than it adds (two-row nonzero cancellation, as in HiGHS's presolve). Equations of at
  most 50 entries, |lambda| <= 1e3, a row's coefficient range may not grow beyond 1e6; rows of integer
  columns with integral coefficients stay integral; set partitioning equations are not used and set
  packing / covering / partitioning rows are not changed (their cliques). It runs when the other
  reductions are exhausted, before the clique extension and probing (which find more on the sparser
  rows), up to 3 times; the following rounds remove the singleton and doubleton rows it creates. Rows
  only: no postsolve; LP and fixed-MIP duals are computed on the original rows as before.
- Root gap closed by the presolved LP (presolve only): app1-1 1.2% -> 9.4% (3603 x 1206 / 24.7k ->
  3332 x 1008 / 22.7k), app1-2 0.4% -> 16.5% (39555 x 13265 / 274k -> 38175 x 12342 / 236k; its
  presolve 2 -> 5 s, mostly probing), mzzv42z 39.2% -> 46.0%, mzzv11 34.4% -> 35.8%; fewer nonzeros on
  ran14x18-disj-8 (10.3k -> 8.0k), neos-4954672-berkel, trento1 (947 columns fewer), n5-3,
  neos-3083819-nubu, dano3_3 / dano3_5.
- The hard instances it was made for (300 s, 4 threads, one seed): neos-3216931-puriri 116 -> 70 s
  (202 -> 70 nodes), trento1 gap 0.075% -> 0.028%, neos-4954672-berkel 8.39% -> 8.22%,
  ran14x18-disj-8 56 -> 54 s; app1-2's dual bound reaches the optimum -41 (main: -43; root bound -239
  -> -66), its incumbent is worse (-22 vs -30).
- miplib_wide_core (120 s, 4 threads, seeds 1-2): neutral, 1.010x (90% CI 0.974-1.050), solved 121 ->
  118 of 126 (near-limit instances whose presolved model it does not change). On the 10 instances
  whose presolved model it changes 1.07x: rows combined with equations lose knapsack / MIR structure
  for the cut separators (sp150x300d 0.1 -> 1 s, root bound 69 -> 65; n5-3; neos859080), against
  neos-3083819-nubu (2-5x faster) and dano3_5. `MILP_PRESOLVE_OFF=sparsify` turns it off.
- Equations with a continuous column that has a variable bound (an inequality with continuous columns
  of one sign and integer columns of the other: `x <= u y`, `sum of flows <= 7 y1 + 31 y2`) are not
  used: the cut separators aggregate through those columns (flow balances with variable upper bounds
  on sp150x300d, neos-4954672-berkel and ran14x18-disj-8; arc totals cancelled out of n5-3's capacity
  rows). Their root bounds come back (sp150x300d 65 -> 69, the optimum; n5-3, berkel, ran14x18-disj-8),
  the presolve gains above stay. miplib_wide_core against sparsify without it: 0.965x (90% CI
  0.931-0.996), solved 118 -> 119 of 126; sp150x300d 1.0 -> 0.1 s. `MILP_PRESOLVE_OFF=sparsify_protect`
  turns the rule off.
- Fixed on the way (also on main): two wrong answers of the presolve on small models: GCD tightening of
  a row whose upper side lay just below a multiple of the gcd by round-off (declared infeasible), and a
  round-off coefficient (1.4e-17 on a free integer column) taken as a substitution pivot.

**Heuristic LP budgets**
- Tree dives get a share of the search's LP iterations that follows their success, as SCIP's diving
  heuristics: 5% x (1 + 10 (new incumbents + 1) / (dives + 1)) per thread, at most the previous 10%
  (10% for the first 10 dives, 5.5% after 100 without a new incumbent), and a dive starts only when the
  budget left covers a whole dive (the mean of the thread's finished dives; after a dive that ended at its
  limit, twice its iterations): a dive cut off by the budget finds nothing (pg5_34: 13 of 42 tree dives).
  `MILP_DIVE_ADAPT=0`: the flat 10%.
- Without an incumbent the guided root dive is skipped: it repeated the fractional dive exactly (same LP,
  same choices), in every sub-MIP root and in roots without a start point. `MILP_DIVE_DEDUP=0`: both.
- Sub-MIPs that look for an improvement (RINS, mutation, crossover, local branching, RENS with an
  incumbent) no longer run the feasibility pump: it ignores their cutoff, and its points were nearly
  always worse than the incumbent (6 sub-MIP incumbents from 94 pumps on 13 core instances) while it took
  a quarter to a half of those sub-MIPs' LP iterations (pg5_34, pg, nu25-pr12). `MILP_SUB_FP=1`: the pump.
- A `Heuristics:` summary line: tree dives (calls, points, new incumbents, limit hits, LP iterations) and
  tree sub-MIPs (calls, new incumbents, LP iterations, of them in the sub-MIPs' own dives and pumps).
- miplib_wide_core (120 s, 4 threads, seeds 1-2): solved 121 / 121 of 126, shifted geomean 0.987x (90% CI
  0.962-1.013), first incumbents and final gaps unchanged; more nodes in the same time where both sides
  stop at the limit (rocI-4-11 +18% / +79%, swath3 +46%).

**Probing: liftings, repeated passes, kept implications**
- Probing lifts one-sided rows with what fixing a binary x implies: when the bounds that x = v
  implies leave a row `a y <= b` a slack delta it can never use, x enters the row (x = 1:
  `a_x += delta`; x = 0: `a_x -= delta`, `b -= delta`). At most one lifting per row per pass, never
  equations or ranged rows, new entries capped at 10% of the nonzeros per pass. E.g. `y <= 100 x`
  becomes `y <= 5 x` when x = 1 forces y <= 5 through other rows.
- Probing runs up to 3 passes while a pass fixes, substitutes or lifts something, each with half the
  previous work limit and at most the work the previous one used.
- Implications between binaries found by probing (x = v forces y = w) are kept and propagated
  together with the rows by later probes and passes, so they also work backwards (y = 1 - w forces
  x = 1 - v) where the rows alone do not show it.
- Binaries are no longer substituted out of equations before the first probing pass: probing may
  fix them (neos-3216931-puriri: a binary y = sum of 96 binaries cannot be 0, which turns five such
  rows into partitioning rows).
- Root gap closed by the presolved LP (presolve only): neos-3216931-puriri 1.0% -> 12.3% (LP 58940
  -> 60354), mzzv11 19.2% -> 34.4%, mzzv42z 18.4% -> 39.2% (8769 x 9116 / 126k -> 6250 x 6444 / 74k);
  app1-1, app1-2 and milo-v12-6-r2-40-1 unchanged. At the root (2 threads) the bound after cuts on
  puriri goes 59231 -> 62214 (optimum 71320); mzzv42z is solved at the root (31 -> 19 s), mzzv11 in
  2 nodes. The probing work grows (mzzv42z 179M -> 444M units, presolve about 2x; puriri 21M -> 46M).
- miplib_wide_core (120 s, 4 threads, seeds 1-2, against the same main): solved 119 -> 118 of 126,
  shifted geomean 0.954x (90% CI 0.873-1.034); faster in every run on neos-950242 (8 -> 1-2 s),
  piperout-27 (6 -> 2 s), neos-3381206-awhea and drayage-100-23, slower on cbs-cta (2.4 -> 6.0 s: the
  heuristics find its objective-0 solution later).
- Knobs: `MILP_PRESOLVE_OFF=probing_lift`, `probing_passes` (one pass), `probing_implications`,
  `probing_keep` (all four: the previous presolve); `MILP_PROBING_PASSES=<n>`; opt-in
  `MILP_PRESOLVE_ON=probing_cliques` (the implications x = 1 => y = 0 also extend set-packing rows
  in the clique extension; no better than the liftings alone, and more nonzeros).

**Cheaper roots**
- A root whose restart is already due (enough integer columns fixed by reduced-cost fixing before the
  probes) skips root strong branching; the restarted root probes the smaller problem. The test is the
  restart rule itself, with the root's cost so far (a restart that would be refused keeps the probes), and
  it applies only to roots with some LP work (`MILP_RESTART_SKIP_SB_WORK`, 2e7 iterations x (rows +
  columns)): quick roots keep their probes, which can settle the root (exp-1-500-5-5). h80x6320d (2
  threads): 34.1 / 42.1 / 34.9 s -> 29.9 / 40.4 / 33.4 s; irp (4 threads) 6.5 / 4.6 -> 2.9 / 2.3 s.
  `MILP_RESTART_SKIP_SB=0`: probes in every root.
- With an incumbent known before the root heuristics (from local MIP or FJ), RENS now runs beside the
  dives with that incumbent as its cutoff, as without one, instead of after them with their best point:
  when the dives find the optimum, RENS can only fail and ran to its cap (h80x6320d: 10 s). h80x6320d with
  the above: 29.7 s shifted geomean over 3 seeds (34.3 s without). `MILP_ROOT_MERGE_INC=0`: the old order.
- Restarted roots from the second restart on run their dives, RENS and root LNS only if the search before
  improved the incumbent; an improvement below the gap tolerance (copies of the same point) no longer
  counts (h80x6320d `--deterministic`: 45.2 -> 32.7 s). `MILP_RESTART_IMPROVED_GAP=0`: the old test.
- The root-LP sub-MIP (runs without an incumbent; the root waits for it) gets a budget relative to the
  root: at most max(0.5 s, the root's time) (was max(2 s, ...)), deterministic max(5e7, 3x the root LP
  work) work units (was twice that with a 2e8 floor), and it stops after a first sub-MIP that is
  infeasible, where the LP accepted the fixings and lower fixing rates are guesses. enlight_hard: root 1.15
  -> 0.37 s (`--deterministic`, 2.9 -> 2.1 s). `MILP_LP_RENS_REL=0`: the old caps.
- A root strong-branching pass stops after 4 probes in a row that learn nothing (a child at the iteration
  limit, no fixing): dano3_3 26k probe iterations in 3 passes -> 3-4k (2 threads, 3 seeds: 42.5 -> 35.7 s
  shifted geomean); qap10's root 45 -> 40 s. `MILP_ROOT_SB_ABORT=k`: after k (0: off).
- The root cut loop's cap on flat rounds (the bound not moving on a dual degenerate LP) is now in work units
  instead of wall-clock time, the same in `--deterministic` mode (which had no cap): LP work plus an
  estimate of the separation, at most max(2e8, 3x the initial LP's work). The rounds no longer depend on
  the machine's load (neos-3381206-awhea needs 7 flat rounds, which a loaded machine could cut off), and
  neos-960392's 12 flat rounds in `--deterministic` mode become 1 (124 -> 89 s). `MILP_FLAT_WORK=0`: the
  time cap; `MILP_FLAT_WORK_MIN`: the floor.
- miplib_wide_core (120 s, 4 threads, seeds 1-2, against the code before these changes): solved 120 ->
  122 of 126, shifted geometric mean 10.48 -> 9.25 s (0.892x, 90% CI 0.850-0.935), on a busy machine: part
  of it is neos-3381206-awhea (22.8 / 8.7 -> 3.7 / 3.6 s), whose flat cut rounds the time cap had cut off.
  `MILP_FJ_FIRST=1` stays opt-in (an earlier combined A/B with it: 0.991x; no gain of its own here).

**Dual simplex: column-scaled cost perturbation**
- The dual simplex's cost perturbation, 5e-7 (1 + |c_j|)(1 + random) times a cost scale, now uses the
  column's largest entry (after row scaling) in place of the 1, which is what HiGHS's perturbation of
  its column-scaled LP amounts to. On columns with large entries the old perturbation sat at the level
  of the dual tolerance, where the ratio test's Harris groups tie: csched008's cold root LP crawled at
  its optimal value for ~4900 iterations (HiGHS 1458 in all). The DSE weights now also follow the
  primal simplex pivots that clean up after the perturbation is removed, instead of being reset to 1
  (every warm start from such a basis had unit weights).
- miplib_wide_core (120 s, 4 threads, 4 seeds): 241 -> 245 of 252 solved, shifted geomean 0.977x (90%
  CI 0.946-1.011); root LPs of long degenerate models cheaper (csched008 -24%, dano3 -16%); warm
  re-solves from the same vertex about as before (+2% iterations). `MILP_LP_PERTURB_COLSCALE=0`,
  `MILP_LP_PRIMAL_DSE=0` restore the old behaviour. Measured and left off: perturbing the logicals,
  an objective-stagnation trigger for the cold-solve boost, a signed Harris bound (knobs listed in
  PLAN.md).

**Repeated root restarts (pseudocost carry-over opt-in)**
- The root restarts (presolve again with the root's global fixings and cut rows) now chain: after
  the first one (at 10% of the integer columns newly fixed at the root, as before, at least 10
  columns, was 20) a restarted root restarts again at 10%, up to 4 times (`MILP_MAX_RESTARTS`, was
  1). From the second on a restart needs the presolve after the previous one to have removed at
  least 5% of the integer columns, and the restarted roots so far plus the last one's cost again
  must stay within the first root's cost: its LP work in `--deterministic` mode (so the decision is
  reproducible), its time otherwise (at least 5% of the time limit). Restarted roots from the
  second restart on are cheaper: at most 5 cut rounds (the earlier roots' cuts are carried as
  rows), and the root dives, RENS and root LNS run only if the search before the restart improved
  the incumbent.
- miplib_wide_core + mas74 (120 s, 4 threads, seeds 1-2, both sides on the same main): 122 / 122 of
  128 solved, shifted geomean 1.000x (90% CI 0.968-1.034), measured with the first restart at 5%;
  with it back at 10% the three quick instances that restarted only at 5% (binkar10_1, neos-911970,
  neos17: 0.4-1.4 s slower in both seeds) do not restart, about 0.986x. Chained restarts:
  drayage-25-23 8.8 / 7.6 -> 6.0 / 5.7 s, swath3 solved on one seed (62 s, both TL before),
  h80x6320d 31 / 38 -> 32 / 40 s, swath1 6.8 / 6.2 -> 8.7 / 6.9 s.
- Opt-in `MILP_RESTART_PC`: restarted searches start from the pseudocosts (and inference history)
  of the search before, mapped through the new presolve: `=1` as history with counts capped at the
  reliability threshold (`MILP_RESTART_PC_CAP`), `=2` as estimates only for columns without
  observations of their own. Off by default: on core instances that restart, both needed ~15-25%
  more LP iterations (deterministic runs; mas76 1.60M -> 2.51M / 2.70M, drayage-25-23 46k -> 63k /
  97k).
- Knobs: `MILP_RESTART_FRAC`, `MILP_RESTART_FRAC2`, `MILP_RESTART_MIN`, `MILP_RESTART_MINRED`,
  `MILP_RESTART_WORK`, `MILP_RESTART_ROUNDS`; the old rule is `MILP_MAX_RESTARTS=1
  MILP_RESTART_MIN=20` (identical search). The command line prints the number of restarts;
  `SolveStats` has `restarts` and `tree_restarts`.

**Interrupts and the time limit during the root cut probing**
- The probing that collects implied bounds and literal conflicts before the root cut loop now
  checks the interrupt flag (every 64 probes): an interrupt landing there took up to 1.2-2.2 s to
  stop the solve on cflp_hard_1 (2 threads), now ~0.02 s.
- It also stops at the time limit: its work budget alone could take 6.5 s (fiball, 1 thread), so
  short time limits ran over (fiball at a 4 s limit now ends at 4.04 s).

**Compact open-node storage, gradual memory drain**
- The queue of open nodes keeps a packed 88-byte record per node (was a 112-byte node) with 20-byte
  heap keys that grow by 1.25x (were 24 bytes, doubling), chunked slots that compact under memory
  pressure, warm-start bases stored as single allocations with a 16-byte header (were ~144 bytes for
  a small basis), and the branching bound of an open node inline instead of a bound-path segment of
  its own. gen-ip054 at ~490k open nodes: 493 -> ~265 bytes per open node (334 -> ~220 without
  stored bases); in drain mode at a 300 MB cap 375 -> 200 bytes. Node selection and the applied
  bounds are unchanged: --deterministic runs that stay clear of the memory limit give the same
  nodes, LP iterations and results as before.
- Under --mem-limit: the memory states are decided on the bytes the open nodes use (the hard stop on
  what is allocated); once the limit gets close, queued nodes that an improved incumbent has pruned
  are dropped; drain mode alternates deepest-first pops with best-bound pops (k : 1, k adapted so that
  the tree shrinks slowly; all deepest first close to the stop) and ends below 70% of the limit
  (was 60%), so the bound keeps moving while the tree drains. gen-ip054 at --mem-limit 300 (2
  threads, 300 s): the bound was frozen at 6794.70 from 122 s on; now 6801.41 at the end, still
  rising in drain mode.

**Faster Forrest-Tomlin updates on large sparse bases**
- When the entering column was solved densely, the simplex copied the whole m-row result into the
  update's spike and the update then tested every row. The dense solve now copies only blocks of 8
  rows that hold a nonzero and lists them, and the update reads only those (same entries in the same
  order, so the search is unchanged). Same deterministic work, 2 threads: rmatr100-p10 35.0 ->
  29.8 s, unitcal_7 (160 nodes) 99 -> 91 s, ns1208400 20.0 -> 19.5 s, h80x6320d unchanged. Profiling
  the strong-branching probes found no other per-probe overhead (state restore 0.1-1.2% of probe
  time; a probe iteration costs what an iteration of the root's late cut-round re-solves costs).

**Strong-branching control and score corrections**
- Dynamic strong-branching reliability, on by default (`MILP_SB_DYN=2`): reliability falls from 4
  towards 1 as strong-branching iterations exceed half of the node LP iterations. miplib_wide_core
  (120 s, 4 threads, seeds 1-2, x86-64 Linux machine): solved 109 -> 114 of 126, shifted geomean
  18.45 -> 17.96 s (0.975x); 30n20b8 now solved on both seeds, neos-3381206-awhea 41.7 -> 16.5 s;
  slower neos-3627168-kasai (1.39x). `MILP_SB_DYN=0` turns it off, `=3` uses only the probe
  iteration limit of twice the average node LP, `=1` both.
- Opt-in (off by default): `MILP_SD` (bits), score corrections after Shah and Dey for reliability and root strong
  branching: 1 = child gains capped at the node's gap to the incumbent, 2 = `q_min^0.3 q_max^0.7`
  instead of the product, 4 = an asymmetry factor from the direction of the last branching of the
  infeasible / integral leaves (`MILP_SD_ETA`, default 0.15).
- Opt-in: `MILP_PL` (1 exponential, 2 Pareto fit), probabilistic lookahead after Mexi et al.; once the best
  candidate has not changed for 0.6x the lookahead, probing stops when one more candidate is not
  expected to shrink the abstract tree implied by the gap and the gains seen at the node.
- Opt-in: `MILP_APS` (discount factor), ancestral pseudocosts, used at nodes where every candidate is
  reliable in both its own and its ancestral pseudocosts.
- Deterministic runs on miplib_wide_core (2 threads, node limit 10000, 90 s) against the v0.5.0 defaults:
  `MILP_SD=7` and `MILP_PL=1` change nodes by -1.4% / +1.4% and LP iterations by +6% / +0.6% on the
  instances both solve, with gaps on the unsolved ones better on about as many as worse;
  `MILP_SB_DYN=2` cuts strong branching from 35% to 28% of the LP iterations for 11% more nodes at
  the same total iterations and closes more gap on unsolved instances (7 better, 3 worse);
  `MILP_SB_DYN=1` loses on unitcal_7 and mc11 (longer probes).

**Feasibility jump before local MIP (opt-in, off by default)**
- `MILP_FJ_FIRST=1`: the helper thread runs its first feasibility-jump attempt before the local-MIP
  search instead of after it. Local MIP without a solution restarts until its whole budget is used
  (3e9 effort, 5-10 s, longer on a loaded machine), so on instances where FJ finds points at once and
  local MIP does not, the root ran without an incumbent: neos-3381206-awhea, FJ's first point at
  0.2-0.6 s in v0.4.0, none from local MIP in 30 s on a loaded machine (FJ never ran before the
  thread's deadline). With the knob (2 threads): 4 seeds, shifted geomean 3.86 -> 3.03 s (v0.4.0 3.12 s);
  on a loaded machine 30.4 -> 9.7 s (v0.4.0 15.8 s). Off: the same search as before.

**Time limits on large models**
- Phases that ran past the time limit on large MIPLIB 2017 models (bab2 was stopped by the benchmark runner
  after 144 s at a 120 s limit):
  - Packing-orbitope detection: one work budget for all symmetry components, checked per hashed column (was
    per component, between passes): bab2 several minutes -> 0.7 s.
  - Symmetry-breaking (SST) reductions: the work budget is also checked while the orbits are scored.
  - Sub-MIP presolve stops with the sub-MIP (its stop flag and time limit; the feasibility-jump repair on
    supportcase19, 1.4M columns, ended 4 s late).
  - Probing liftings that add a new entry append it without searching the column: ns1760995's probing 37.6
    -> 2.8 s (~200k new entries per pass), the same presolved model.
- Deterministic runs are unchanged.

**Tree-size-estimation restarts (opt-in, off by default)**
- `MILP_EST_RESTART=1`: the search counts its closed leaves per depth (tree weight: the sum of
  2^-depth, independent of the order in which leaves close, so `--deterministic` reads the same value)
  and estimates the tree size from it with HiGHS's windowed secant. When the estimate stays more than
  20 r times the nodes so far (r from the share of columns fixed) and the gap hardly shrinks, the
  search restarts once (presolve again with what the tree fixed), within the first half of the time
  limit. Verbosity 2 prints the tree weight. miplib_wide_core plus 5 larger instances (120 s, 4 threads,
  seeds 1-2): solved 125 -> 121 of 136, 1.021x (90% CI 0.990-1.055): its restarts are mostly on big
  trees (mas74) that a restart only sets back. Knobs `MILP_EST_FACTOR`, `MILP_EST_GATE`,
  `MILP_EST_MIN_NODES`, `MILP_EST_TRACE`.

**Cut management knobs (opt-in, off by default)**
- Diagnostics: `MILP_CUT_TRACE=1` logs the root cut rounds (candidates, rejections as too parallel or
  over the round limit, re-added and re-separated cuts, rows removed by age); verbosity 2 adds each
  search's node time split (LP solves, cut-round re-solves, separation per separator, pool scans) and
  pool churn; `MILP_POOL_TRACE=1` per progress line.
- Knobs: `MILP_CUT_AGE=k` (root cut rows stay until k + 1 re-solves in a row found them slack),
  `MILP_POOL_DEDUP=1` (pool cuts with the coefficients of a live cut map to it),
  `MILP_POOL_AGE_NEW=k` (pool rows that never bound leave after k slack node LPs), `MILP_POOL_PAR`,
  `MILP_POOL_SPARSE`, `MILP_NODE_SEP_WORK`. miplib_wide_core (120 s, 4 threads, seeds 1-2): dedup +
  aging of new rows 1.002x (90% CI 0.968-1.040), root row aging 1.016x (0.961-1.072); unset, the search
  is unchanged.

**Fixes**
- Probing could prove a feasible model infeasible: a continuous column whose implied bounds crossed
  within the tolerance was fixed at the midpoint, which could lie outside its current domain, and over a
  long row such crossed bounds added up (neos-5104907-jarama: INFEASIBLE after 3 s, optimum 935, in
  the second probing pass). The column is now fixed inside its domain.
- The benchmark verifier (`benchmarks/lib/mps.py`) took indented lines starting with `*` for comments
  and dropped irish-electricity's right-hand sides (its RHS vector is named `*RHS*`), so correct
  solutions were reported infeasible. Only a `*` in column 1 starts a comment now.

## v0.5.0 — 2026-11

MILP: root strong branching, network cut-set cuts, a local-search primal heuristic and earlier
root heuristics, conflict analysis by generalized resolution, presolve of long equations and
implied integers. Also LP and fixed-MIP dual values, interrupts, an incumbent callback and gzipped
input.

**Benchmarks**
- 43 hard MIPLIB 2017 instances (600 s, 4 threads): 15 solved, shifted geometric mean 324.9 s
  (v0.3.0: 9, 468.9 s; HiGHS 12, SCIP 6). Newly solved: nexp-150-20-8-5 (16 s), tr12-30,
  supportcase26, neos-1171737, neos-1456979, fhnw-binpack4-48; all nine solved before still are
  (csched007 326 -> 171 s, gen-ip054 541 -> 217 s; glass4 356 -> 534 s).
- 63-instance MIPLIB 2017 subset (120 s, 4 threads), seeds 0 / 1 / 2: 58 / 59 / 61 solved, shifted
  geometric mean 10.7 / 10.8 / 9.9 s (v0.4.0: 59 / 59 / 58, 10.5 / 10.9 / 11.4 s); about 4% faster
  over the three seeds.
- Generated models (1 thread, 120 s): 146 of 148 solved (v0.4.0: 147); the difference is
  binpack_hard_1, which depends on the seed in both versions.

**Root strong branching rounds**
- After the root cut loop and the root heuristics, the root strong-branches the fractional
  candidates in pseudocost order (dual simplex warm starts from the root basis, at most
  root LP iterations / 10 clamped to [100, 500] iterations per child, stop after 8 candidates
  without a better score, total budget 0.5x the root LP iterations + 5000). A candidate whose one
  child is infeasible or cut off is fixed to the other side globally; the root is then processed
  again (propagation of the fixings, LP, up to 5 cut rounds that keep the earlier cut rows,
  another pass) while passes fix and budget remains. The probes initialise the pseudocosts, the
  root branches on the best probed candidate with its children's exact bounds, and
  max over candidates of the smaller child bound is a global bound. Not in sub-MIP heuristics.
  Knobs: `MILP_ROOT_SB=0` off, `MILP_ROOT_SB_WORK`, `_OFS`, `_ITERS`, `_CANDS`, `_LOOKAHEAD`,
  `_PASSES`, `_CUTS`, `_SUBMIP=1`.
- Root gap (miplib_wide_core, mean share of the root gap closed): 66.8 -> 67.3% (SCIP 64.6%), app1-1
  78 -> 92.5% (SCIP 95%), seymour1 43 -> 48%; root time shifted geomean 3.86 -> 4.06 s.
- End to end (miplib_wide_core, 120 s, 4 threads, A and B back to back): on the 35 instances
  where root strong branching fixes columns or moves the root bound, 0.968x shifted geomean over seeds
  1, 2 (1.010 / 0.928; solved 34 -> 33 / 33 -> 34), swath3 78 -> 31 s, timtab1 14 -> 6 s, ns1830653
  94 -> 49 s; slower h80x6320d, mzzv11. Root time on the other 28: 1.045x. --deterministic
  cflp_medium_1: 7286 -> 3623 nodes.
- `CutLoopOptions::keep_rows`: a cut loop on an LP that already has cut rows only removes its own.

**Interfaces: dual values, interrupts, incumbent callback, gzipped input**
- LP duals: row duals, reduced costs and the optimal basis of LPs solved to optimality. Presolve
  only postsolves primal points, so the duals are recovered in the original space after the solve:
  a crossover (primal push only; `crossover()` now accepts a point without duals) from the
  postsolved optimal point gives a basis of the original LP, and the simplex finishes it (primal
  first). The duals of that optimal basis are complementary to the returned solution (any optimal
  primal-dual pair is), with or without presolve; the primal solution and all search statistics are
  unchanged. Cost: 0-75 cleanup iterations on the generated instances, < 0.01 s up to the medium
  ones, 0.9 s on randlp_large (24 s solve). New `solver/duals.hpp`.
- Fixed-MIP duals: the duals of the LP with the integer columns fixed at the incumbent, after the
  solve, on request (`SolverParams::duals` = 2; 1 = LPs only, 0 = none). Not for models with
  logical constraints (SOS, indicators, semi-continuous) or quadratic objectives.
- Exposed as before for QPs: CLI `--duals <file>` (also sets fixed-MIP duals for MILPs; a comment
  line marks them), C API `popso_get_duals` / `popso_get_reduced_costs` with the new parameter
  `duals` (default 1 in the C API and Python, 0 in the CLI without `--duals`), `popso_has_duals`
  returns 2 for fixed-MIP duals, new `popso_has_basis` / `popso_get_basis` (`POPSO_BASIS_BASIC`,
  `_LOWER`, `_UPPER`, `_ZERO`); Python `Result.duals`, `reduced_costs`, `fixed_mip_duals`,
  `var_basis`, `constr_basis` (`popso.BASIC`, `AT_LOWER`, `AT_UPPER`, `AT_ZERO`), `solve(duals=2)`.
- Interrupts: `SolverParams::interrupt` (an `std::atomic<bool>*`); once set, the solve stops with
  the existing status `Interrupted` (C `POPSO_STATUS_INTERRUPTED`) and the best solution so far. The
  flag is installed as a thread-local pointer (`core/interrupt.hpp`) that every solver thread
  inherits, and polled by the branch-and-bound loops (opportunistic and deterministic), the simplex
  iterations, the barrier iterations, its Cholesky factorization (per supernode and panel) and CG
  refinement, the cut loop, presolve rounds and probing, symmetry detection, feasibility jump,
  diving, the feasibility pump, sub-MIP retries and the MIQP search. Measured stop latency after
  the request: 3-40 ms (cflp_hard root and tree, randlp_large in the barrier, which took up to
  1.5 s before the factorization and CG checks). Separate models in different threads do not
  interrupt each other. C API `popso_interrupt(m)` (one lock-free atomic store: thread-safe and
  async-signal-safe; the request is cleared when `popso_solve` starts). CLI: SIGINT (`std::signal`)
  stops the solve and prints the normal summary; a second Ctrl-C ends the process. Python:
  `Model.interrupt()`; Ctrl-C during `solve()` returns the result with status `"INTERRUPTED"` (the
  native solve runs on a helper thread when called from the main thread).
- Incumbent callback: `SolverParams::on_incumbent(x, objective, bound)` / C
  `popso_set_incumbent_callback(m, fn, user_data)` with `int fn(void* user_data, double objective,
  double bound, const double* x, int num_vars)`, Python `Model.set_incumbent_callback(fn)` with
  `fn(objective, bound, x)`. The point is mapped back through presolve, symmetry reductions,
  restarts and logical reformulations to the model's columns; calls are serialized, strictly
  improving and, in deterministic mode, made at the deterministic merge points (identical sequences
  across runs); the final postsolved solution is reported too if it improves. A nonzero / true
  return (or a Python exception, re-raised by `solve()`) stops the solve like an interrupt; no calls
  follow. Not for quadratic objectives.
- Gzipped input: `.mps.gz` / `.lp.gz` (any file starting with the gzip magic bytes, whatever its
  name) are decompressed while reading by a from-scratch inflate (`io/gzip.hpp`, RFC 1951/1952:
  stored, fixed- and dynamic-Huffman blocks, all header flags, concatenated members, CRC-32 and
  length checks; streaming input and output with a 32 KB window; ~280 MB/s). MIPLIB `.mps.gz` files
  can be read directly (`benchmarks/miplib/download.py` still unpacks them).
- No change to search results: `--deterministic --threads 2` gives the same nodes / LP iterations
  (cflp_medium 7286 / 269906, gap_medium 8551 / 186860, lotsize_medium 7469 / 160109) at the same
  speed (time ratios 0.99-1.004).
- Tests: `lp_duals_kkt_random` (150 random LPs with every bound and row type and presolvable
  structure, minimization and maximization, presolve on and off: stationarity, sign conditions,
  complementarity <= 1e-7, strong duality, square basis), `lp_duals_generated_instances` (randlp,
  transport, 20 lpsanity LPs), `fixed_mip_duals_match_fixed_lp` (80 random MILPs: the fixed-MIP duals
  are optimal for the LP with the integers fixed, against its own solve), interrupt tests (preset
  flag, flag set from a thread during the search, LP / barrier / MIQP paths, scope inheritance),
  incumbent callback order / determinism / stop, gzip test vectors made with Python's zlib (levels
  0-9, Huffman-only strategy, all header flags, two members, 368 KB with window slides, byte-by-byte
  input), corrupt and truncated data, gzipped model files; C API and Python tests for all of it
  (including a simulated Ctrl-C).

**Primal heuristics: earlier incumbents**
- Local-MIP style local search (new `heuristics/lmip.hpp`, after Lin et al., "Local-MIP", 2024/25):
  tight moves, lift moves and breakthrough moves with weighted constraint scores, run first on the
  feasibility-jump thread (default effort 3e9, about 5-10 s; random restarts while no solution is
  known); in opportunistic mode the thread then restarts it from each new incumbent with the
  incumbent as cutoff, at most 5% of the elapsed time. Single-threaded root heuristic study: a first
  feasible point on 58 of 63 core instances (feasibility jump alone: 50) and 36 of 43 hard ones (28).
  Measured end to end (miplib_wide_core, 120 s, 4 threads, seeds 1-2, x86-64 Linux machine): solved 102 ->
  109 of 126, shifted geomean 20.2 -> 18.4 s. `MILP_LMIP=0` turns it off.
- Root-LP sub-MIP (`lp_rens` in `heuristics/submip`), run at the root when no incumbent exists:
  RENS with relaxed, checked fixing. Integer columns that are integral in the root LP are fixed in
  batches (largest |reduced cost| first, then the longest columns), each batch propagated, the LP
  re-solved and the restricted problem presolved (light probing); a batch the LP or presolve rejects
  is undone and split, a single rejected column stays free; with no integral column left the least
  fractional one is rounded. The sub-MIP on the remaining domain is retried with a bisection on the
  fixing rate (exhausted: fix less; limit hit: fix more), and when the two bounds meet the fixings
  between them are left free and the dive starts again from the target (0.7). Work budget in
  deterministic mode (2x the root sub-MIP iteration cap), time otherwise (max(2 s, root time),
  at most 10% of the remaining time). `MILP_NO_LP_RENS=1` turns it off.
- Root heuristics without an incumbent run the sub-MIP heuristics (RENS, feasibility pump,
  root-LP sub-MIP) and the four dives as one parallel batch (sub-MIPs first) instead of dives first;
  in opportunistic mode every point is published as soon as its task ends (blp-ic98: first
  incumbent 8 s instead of 16-21 s). `MILP_NO_ROOT_MERGE`, `MILP_NO_EARLY_PUBLISH`.
- Root LNS rounds get at least 3 s (deterministic: 4x the LP iterations) when the incumbent is more
  than 1% above the root bound (`MILP_ROOT_LNS_POOR`, seconds; 0 = off).
- Tree LNS: on slow nodes the sub-MIPs no longer wait 100 nodes between calls; 10 nodes and 50000
  search LP iterations since the last call suffice (`MILP_LNS_ITER_GAP`, 0 = off). The share of LP
  work they may use is unchanged.
- RINS caps its fixing rate: when the agreement between LP point and incumbent fixes > 60% and the
  sub-MIP is exhausted (often already in presolve: nexp-150-20-8-5 fixed 95%), the next RINS
  leaves a random subset of the agreeing columns free down to 10% below that rate (at least 50%);
  a limit hit raises the cap again (`MILP_NO_RINS_CAP`).
- Measured (60 instances of miplib_wide_core, 120 s, 4 threads, seeds 1-2, A and B back to
  back): solved 110 -> 113 of 120, shifted geomean 13.67 -> 12.17 s (ratio 0.898, 90% CI
  [0.832, 0.969]); blp-ic98 first incumbent 12.6-21 s -> 5.6-8 s. neos-3216931-puriri still has no
  incumbent in 120 s.

**Cutting planes and presolve**
- Network cut-set cuts (new `cuts/mcf.hpp`, separator "mcf", root cut loop): multi-commodity flow
  structure is detected (flow conservation rows, arc or undirected edge capacity rows with integer
  design columns, nodes shared by the commodities), and for single nodes and the node sets formed by
  contracting the non-binding arcs, the flow rows of the set plus the capacity rows of the crossing
  arcs give c-MIR / aggregated cover cuts (as SCIP's mcf separator). nexp-150-20-8-5: root bound
  92.4 -> 230.2 (optimum 231), solved in 22 s (4 threads; before: not solved in 600 s). `MILP_MCF=0`
  turns it off.
- Presolve no longer substitutes continuous columns with an objective coefficient out of an equation
  when the equation does not imply their bounds (the bounds became the row's sides and the columns'
  variable bounds were lost to the c-MIR path aggregation): tr12-30 root bound 127730 -> ~130000
  (optimum 130596), solved in 274 s (4 threads; before: not solved in 600 s).
  `MILP_PRESOLVE_ON=subst_bounded` restores the old behavior.

**Presolve: long equations, implied integers**
- Column singletons are substituted out of equations of any length (the 1000-entry limit now only
  applies to non-singleton pivots), implied free singletons also when their coefficient is small
  relative to the row (objective-defining rows z = c^T x: blp-ic98 z with 1 vs 1973), implied free
  ones first; a singleton that does not qualify no longer keeps the other columns from being tried.
  Presolved nonzeros: blp-ic98 191.7k -> 169.6k, leo1 114.2k -> 107.4k, swath1/3 31.7k -> 25.5k,
  mcsched 7.4k -> 4.5k, germanrr 168.6k -> 157.9k, sct2 20.1k -> 19.0k (HiGHS: 175k / 107k / 25.5k /
  4.6k / 158k / 18.8k).
- Dual bound strengthening keeps an integral continuous bound integral (csched008's makespan bound
  was 190.000000191: a relative 1e-9 margin on top of an exact 190).
- Implied integers (`presolve/implied_int.hpp`): continuous columns integral in every feasible point
  with integral integers (primal rule: an equation whose other columns are (implied) integer with
  integral ratios and side, iterated to a fixed point) or movable to an integral value without loss
  (dual rule: integral bounds and only such rows). Stored as `MipProblem::implied_int` (not
  `is_int`): never branched on, not required for feasibility; their bounds are rounded; used for
  objective integrality (replaces the one-level equation check of the search) and treated as integers
  by the c-MIR and Gomory separators (with integral bounds). csched008 212 of 212 continuous columns,
  csched007 292/292, uct-subprob 1445/1445, neos-3216931-puriri 159/159, trento1 668/683,
  neos-827175 10248/10248; csched007/008 and uct-subprob now have an integral objective.
  `MILP_PRESOLVE_OFF=implint` / `implint_dual` switch the detection / the dual rule off.
- Measured (A and B back to back, 4 threads, 2 seeds, 120 s): 46 of the 63 core instances
  presolve to byte-identical models (unchanged search, presolve time 9.68 vs 9.57 s); on the 17 others
  solved 15 / 13 (seed 1) and 13 / 15 (seed 2), geomean time ratio 0.957, WRONG 0 (irp 0.44, eil33-2
  0.58; swath3 / CMS750_4 lost a seed-1 solve). At 300 s: csched007 solved (288 s; was 2.9% gap),
  uct-subprob optimum 314 found and bound 295.4 -> 298, sct2 gap 0.025% -> 0.017%; csched008 bound still
  171; blp-ic98 35% fewer nodes (denser objective), bound 4454.7 -> 4450.5, incumbent 4508.4 -> 4504.9.
- Tests: long objective-row substitution, singleton blocking, integral dual bound, primal chain and
  dual (makespan) detection, a fractional start for an implied integer, 800 random implied-integer
  models (presolve on / off and an objective-scaled reference without objective integrality), LP
  duals with a substituted 1200-entry objective row.

**Conflict analysis**
- Cut-based conflict analysis by generalized resolution (new `search/genres.hpp`, after Mexi et al.,
  "Cut-based conflict analysis in mixed integer programming", IJOC 2025): an infeasible or cut-off
  node's dual proof is resolved against the reason constraints of the trail's bound changes, with
  c-MIR reduction of the intermediate constraints, and the learned linear constraints are used next
  to the existing conflict clauses. Validity tests by enumeration on random pure-integer and mixed
  models. Measured (miplib_wide_core, 120 s, 4 threads, 3 seeds, A and B back to back): seed 1
  solved 58 -> 60 of 63 at the same shifted geomean; seeds 2-3 solved 104 -> 105 of 126, shifted
  geomean 20.16 -> 19.77 s. `MILP_GENRES=0` turns it off (`2`: conflict clauses only where the
  resolution fails).

**Fixes**
- binkar10_1 (`--gap 1e-6`) sometimes ended OPTIMAL at a worse objective (6742.22-6743.43 for the
  optimum 6742.200024; reproducible with `--deterministic --threads 2 --seed 4`). Presolve
  substitutes its penalty columns (cost 1e6, column singletons of equations) out, so their bound
  becomes a row of the presolved problem; an LP point may violate that row within the feasibility
  tolerance, and postsolve, which clamps the substituted column into its bound, moved the violation
  into the objective (2.5e-8 x 1e6). The search's incumbent and proof were for the presolved value
  (6742.1993); the postsolved point was 0.026 worse. Now a postsolved point whose objective came out
  worse than the search's gets its continuous columns re-optimized (integers fixed, LP at primal
  tolerance 1e-9; 6742.200024 here), and the better point is kept (new `solver/postsolve.hpp`). The
  search is unchanged.
- A search stopped by a limit or an interrupt right after an in-tree restart reported its bound
  as -inf; it now keeps the bound from before the restart.
- Gzip input: the decompressed size is capped (default 16 GiB, `milp::set_gzip_max_output`), so a
  small high-ratio file can no longer exhaust memory; the error names the file and the limit.
- LP and fixed-MIP duals are dropped (with a log line) when the basis they come from does not
  reproduce the solution's objective (relative 1e-6; fixed-MIP: may be better than the incumbent,
  which is logged). Documented what fixed-MIP duals mean after an early stop (the fixed LP's
  optimum, not necessarily complementary to the incumbent's continuous part).
- The dual recovery (crossover and simplex cleanup) now honours interrupts and the time limit
  (at least 1 s) and gives up on the duals when stopped; the crossover used to ignore both.
- C++ API: a stop requested by the incumbent callback set the caller's `SolverParams::interrupt`
  flag, so reusing the params interrupted the next solve at once. The callback now uses an
  internal flag; the caller's flag is only read (`InterruptScope` takes two flags).
- Python: any exception (not only KeyboardInterrupt) escaping the wait in `solve()` now interrupts
  the native solve and waits for the helper thread, which used to keep running on a model that
  could be freed.
- Time limit inside the barrier: checked with the interrupt's fine-grained checks (Cholesky
  supernodes and panels, CG refinement) through a thread-local deadline (`DeadlineScope`,
  `interrupted_or_expired()`); `--time-limit 0.0001` on randlp_large stops after 0.5 s instead of
  7 s.

## v0.4.2 — 2026-11

**Fixes**
- Diving heuristics could loop forever (and grow memory until the limit) on an integer column
  whose LP value lies just outside an integer bound (x = ub + 1e-6, within the LP's tolerance):
  rounding it does not change its domain. Such columns are no longer chosen. MIPLIB
  graphdraw-domain: from the 2 GB memory limit to optimal in 293 s (4 threads, 357 MB).

## v0.4.1 — 2026-11

**Fixes**
- Windows (MSVC): C API calls that reject their arguments deep inside the library (for example
  `popso_add_q_entries` with an out-of-range variable index) aborted the process instead of
  returning `POPSO_ERROR_INVALID_ARGUMENT`. The shared library is now compiled with `/EHs`
  instead of MSVC's default `/EHsc`, which assumes that `extern "C"` functions never throw.

## v0.4.0 — 2026-11

New problem classes: convex quadratic programs (QP) and mixed-integer convex quadratic programs
(MIQP): a quadratic objective `c'x + 1/2 x'Qx` with linear constraints. Also better c-MIR cuts
and symmetry-breaking reductions for MILP.

**Benchmarks**
- 63-instance MIPLIB 2017 subset (120 s, 4 threads): 59 solved, shifted geometric mean 10.5 s
  (v0.3.0: 60, 11.4 s); over three seeds 10.5 / 10.9 / 11.4 s against 11.4 / 11.4 / 11.1 s.
  The instance count differs by two instances just above the time limit.
- Generated models, now 148 including 18 QPs and MIQPs (1 thread): 147 solved; SCIP solves 134,
  HiGHS 125 of the 130 it handles (no SOS, indicator or MIQP).
- Maros–Meszaros convex QP test set: all 97 convex problems of the 98 smallest, 32 of the 40
  larger ones (60 s).

**Quadratic objectives**
- Model: a symmetric Q stored as its lower triangle. Input: MPS `QUADOBJ` (one triangle),
  `QMATRIX` and CPLEX `QSECTION` (whole matrix); LP-format objective terms
  `[ 2 x ^ 2 + 3 x * y ] / 2`. The MPS writer writes `QUADOBJ`. Quadratic constraints (MPS
  `QCMATRIX` or a `QSECTION` of another row, brackets in LP constraints) are rejected with a
  "not supported yet" error.
- Convexity check before solving (sparse Cholesky of the unit-diagonal scaled Q plus a tiny
  shift; a negative pivot means a negative eigenvalue). A nonconvex objective (concave
  objective when maximizing) gets the new status `NONCONVEX` (C API `POPSO_STATUS_NONCONVEX`).
- Continuous QPs: the barrier method with Q in the Newton system (augmented system, or the normal
  equations when Q is diagonal), no crossover; infeasibility and unboundedness are confirmed
  by the simplex on auxiliary LPs. Once the dual regularization's error dominates the primal
  residual, the Newton systems are refined against the unregularized matrix (problems with
  large optimal duals such as YAO stalled otherwise).
- Dual values of continuous QPs: row duals and reduced costs (d = c + Qx - A'y) of the
  barrier's final point, in the model's objective sense. CLI `--duals <file>` (`row <name>
  <value>` / `col <name> <value>` lines), C API `popso_has_duals`, `popso_get_duals`,
  `popso_get_reduced_costs`, Python `Result.duals`, `Result.reduced_costs`, `Result.dual(c)`,
  `Result.reduced_cost(x)`. Not for MIQPs (LPs and MILPs: see "Interfaces" below).
- Presolve for quadratic models (QP and MIQP): fixed and empty columns (their quadratic terms
  folded into the costs and the objective constant), dual fixing of columns without quadratic
  terms, empty, free and singleton rows, redundant row sides and infeasibility from row
  activities, integer bounds from activities (MIQP). No column substitution, so the Hessian
  stays as it is; the duals are carried back (a singleton row whose bound is active takes the
  reduced cost of its column). The convexity test runs on the presolved Hessian (a cross term
  with a fixed column is linear).
- MIQPs: branch-and-bound (best bound with plunging, domain propagation of the rows),
  deterministic. The root relaxation is solved by the barrier; the nodes by a dual active-set
  method (Goldfarb–Idnani on the KKT system of the working set: dense Cholesky of the free
  columns' Hessian plus a Schur complement of the active rows, later working-set changes as
  borders of that factorization), warm-started from the parent's working set and, when it is
  still cached, its factorization; a singular Hessian gets a tiny proximal term. Node bounds
  are safe Lagrangian bounds (valid for any primal point and row multipliers by convexity),
  which also give reduced-cost tightening of integer bounds at the nodes and at the root.
  Reliability branching (strong branching by the active-set method on candidates with fewer
  than 4 pseudocost observations), plunging into the child with the smaller pseudocost
  estimate. Heuristics: rounding, a QP dive and feasibility jump on the objective linearized
  at the root solution. The barrier remains the fallback when the active-set method fails.
  Compared with barrier relaxations at every node: miqprand_large 4.9 s -> 0.3 s,
  miqprand_hard (new) 43 s -> 2.7 s, miqpport_hard (new) 13.4 s -> 0.8 s.
- C API: `popso_set_q`, `popso_add_q_entries`, `popso_num_q_nonzeros`, `popso_get_q`. Python:
  `popso.QuadExpr` (products and squares of variables and linear expressions) in
  `set_objective`, `Model.get_q()`.
- Benchmarks: new families `portfolio`, `lsq` (constrained least squares) and the MIQPs
  `miqpport` (cardinality-constrained portfolio) and `miqprand`; the solution checker
  recomputes quadratic objectives; `benchmarks/tools/qp_fuzz.py` compares random QPs and MIQPs
  with HiGHS and SCIP; `benchmarks/tools/maros_meszaros.py` fetches and converts the
  Maros–Meszaros QP test set. The 16 generated QP/MIQP instances are solved in a shifted
  geometric mean of 0.25 s (2 threads; references: HiGHS 1.5 s on 14, SCIP 5.6 s on 12).
- Maros–Meszaros (qpbenchmark's collection, 2 threads): the 98 problems up to 60 KB are all
  solved (97 convex, 1.8 s in total; VALUES is reported as nonconvex); of the 40 larger ones
  (60 s limit) 32 are solved (BOYD1/2, CONT-300, EXDATA among them); LISWET1, 7-10 and 12 end
  with a numerical error and CVXQP1_L / CVXQP3_L at the time limit.

**Symmetry**
- Symmetry-breaking reductions from a stabilizer chain (Schreier-Sims table / SST): after
  presolve, leaders whose orbit contains columns in conflict with them (a row forbids both at
  1) give x_leader >= x_follower rows and fix the conflicting followers to 0, then the search
  continues in (a subgroup of) the leader's stabilizer. Used when the fixings remove at least
  10% of the columns; the problem is presolved again and the remaining symmetry is handled as
  before (packing orbitopes, orbital branching). cod105: 1024 -> 341 columns, solved at the
  root (12 s -> 1-3 s).
- CLI `--symmetry on|off` (default on) switches all symmetry handling.

**Fixes**
- Barrier: inequality rows with fixed columns had their slack bounds shifted twice (the
  crossover repaired the point, so LP results were right, but the interior solution was not).

**Cutting planes**
- c-MIR path aggregation now eliminates a continuous column through the tight row with the largest
  LP dual (the rows that prove the LP bound) instead of the first tight row found (not for columns
  with a simple variable upper bound x <= u y, where the old order suits fixed-charge paths). On the
  63-instance MIPLIB subset the root node closes 65.2% of the root gap on average (63.8% before;
  SCIP 64.6% with node limit 1); neos17 goes from 18% to 94% of its root gap closed and solves in
  about 1 s instead of 4-6 s. End to end the subset is unchanged (60 s / 120 s A/Bs within noise).

## v0.3.1 — 2026-11

Benchmark update; the solver is the same as in v0.3.0.

- BENCHMARKS.md: new section on 43 hard MIPLIB 2017 instances (those of the 106-instance
  development set that no solver finishes within 120 s), run with a 10-minute limit. popso solves
  9, HiGHS 12, SCIP 6; set file `benchmarks/sets/miplib_hard.txt`.
- HiGHS and SCIP reference results for these instances at 600 s.
- `plot_profile.py`: `--tmin` and `--ymax` to zoom the time and count axes.

## v0.3.0 — 2026-11

New capabilities: an interior-point (barrier) LP solver and the logical modelling features real
models use — semi-continuous variables, SOS1/SOS2 and indicator constraints.

**Benchmarks**
- 63-instance MIPLIB 2017 subset (120 s, 4 threads): 60 solved, shifted geometric mean 11.4 s
  (unchanged from v0.2.1: this release adds features, not MILP speed).
- Generated models, now 130 including three families with logical constraints (1 thread):
  129 solved; SCIP solves 122 of 130, HiGHS 117 of the 122 it can read.
- LP relaxations of the MIPLIB instances: the new default `--lp-method auto` is about 27% faster
  than the dual simplex alone. BENCHMARKS.md has a new plot of popso's progress across versions.

**Barrier (interior-point) LP solver**
- New LP algorithm, written from scratch like the rest: Mehrotra's predictor-corrector
  primal-dual method with Gondzio's centrality correctors, on the presolved and scaled problem
  (geometric scaling; free variables, ranges and two-sided bounds handled directly).
- Linear algebra: an approximate minimum degree ordering (AMD) and a supernodal sparse Cholesky
  factorization, multithreaded for large dense blocks. Each solve picks the cheaper of the normal
  equations and the regularized augmented system (factored as a quasi-definite LDL^T, which suits
  LPs with far more rows than columns and is the form a future QP solver needs). Dense columns in
  the normal equations go through a Sherman–Morrison–Woodbury update; every solve is refined
  iteratively.
- Crossover to an optimal basis: dual and primal push phases, then a short simplex cleanup, so
  the answer is an exact vertex as with the simplex.
- `--lp-method auto|simplex|barrier` (C API parameter `lp_method`: 0, 1, 2; the Python bindings
  also take the names). The method is used for a pure LP and for the root LP of a MIP. `auto`
  (the default) runs the dual simplex and the barrier at the same time on large pure LPs and
  takes the first to finish (not in `--deterministic` mode, where it stays with the simplex);
  MIP root LPs stay with the simplex unless `barrier` is chosen.
- On LP relaxations of 69 MIPLIB instances (4 threads), `auto` takes 27% less time than the
  dual simplex alone in shifted geometric mean and 44% less in total; the barrier alone is about
  as fast as HiGHS' interior-point solver (shifted geometric mean 0.40 s vs 0.43 s, with
  crossover). Examples: chromaticindex512-7 20 s -> 1.6 s, dano3_3 6.2 s -> 2.7 s, qap10
  3.4 s -> 1.1 s, rmatr200-p5 5.9 s -> 2.9 s, brazil3 2.4 s -> 0.8 s.

**Model features**
- Semi-continuous and semi-integer variables (x = 0 or lb <= x <= ub), SOS1 and SOS2
  constraints, and indicator constraints (if a binary variable takes a given value, a linear
  constraint must hold).
- They are read from MPS files (`SC`/`SI` bounds, `SOS` section, `INDICATORS` section) and LP
  files (`Semi-Continuous` section, `SOS` section with `S1::`/`S2::` entries, and indicator
  constraints written `name: b = 1 -> x + y <= 5`). The MPS writer writes them, so models
  round-trip.
- C API: `POPSO_SEMICONTINUOUS` and `POPSO_SEMIINTEGER` variable types, `popso_add_sos`,
  `popso_add_indicator`, `popso_num_sos`, `popso_num_indicators`, and `popso_read_lp` for LP
  files. Python: `SEMICONTINUOUS`/`SEMIINTEGER` variable types, `Model.add_sos`,
  `Model.add_indicator(b, 1, x + y <= 5)` and `popso.read_lp`.
- How they are solved: the solver adds a binary variable for each semi-continuous variable, SOS
  member or SOS2 segment and links it with big-M rows; an indicator constraint becomes a big-M
  row. The big-M values come from the variable bounds, tightened by bound propagation over the
  model rows. Presolve, cuts, heuristics and branching then work as for any MILP, and the
  final solution is checked against the original constraints. When no finite bound exists (or
  it would exceed 1e6), the constraint is not relaxed by a big-M: the solver branches on its
  binary variable and enforces the constraint in that subtree. Presolve is skipped for such
  models.
- Testing: unit tests compare small models with optima found by enumeration, using both the
  big-M form and branching only, and `benchmarks/tools/logical_fuzz.py` compares random small
  models with SCIP. Three new generated benchmark families, `semilot` (minimum
  lot sizes), `pwlnet` (transportation with piecewise-linear concave costs, plant opening and
  single sourcing) and `indsched` (single-machine scheduling with indicator disjunctions and no
  big-M), have reference answers from SCIP (and from HiGHS for `semilot`). The benchmark
  checker verifies the new constraints.

## v0.2.1 — 2026-11

A patch release: faster root cuts on pure integer models and a robustness fix for deterministic
parallel mode under tight memory limits.

**Benchmarks**
- 63-instance MIPLIB 2017 subset (120 s, 4 threads): 60 solved, shifted geometric mean 11.3 s
  (v0.2.0: 12.4 s). See [BENCHMARKS.md](BENCHMARKS.md).

**Solver**
- Deterministic parallel mode (`--deterministic`) now drains the search tree reliably near the
  memory cap (`--mem-limit`). Before, a parallel deterministic run could stop with `MEMORY_LIMIT`
  where a 1-thread run under the same cap proved optimality. The work between two
  synchronization points is now sized so that the tree stays below the cap. Reruns stay
  identical, and runs that stay well below the cap are unchanged.

**Root cuts**
- c-MIR path aggregation continues through general integer columns on pure integer models (root cut loop,
  work-capped, not on dual degenerate root LPs): mzzv11 / mzzv42z are now solved at the root (4 threads:
  51 s -> 17 s and 15 s -> 3.3 s).
- Clique cuts are extended to maximal cliques by zero-valued literals.
- `benchmarks/tools/rootgap.py`: root gap closed per instance vs SCIP / HiGHS (node limit 1) and the known
  optimum; the solver prints a machine-readable `ROOTSTAT` line after each root.

## v0.2.0 — 2026-11

popso becomes usable as a library and on all three major platforms: a C API and Python bindings,
starting solutions, an LP-format reader, CI on Linux, macOS and Windows, a stronger presolve and a
more robust LP factorization.

**Benchmarks**
- 63-instance MIPLIB 2017 subset (120 s, 4 threads): 60 solved (v0.1.0: 59), shifted geometric
  mean 12.4 s (v0.1.0: 13.2 s); HiGHS solves 53, SCIP 50. 118 generated models (1 thread): 116
  solved. See [BENCHMARKS.md](BENCHMARKS.md).

**Solver**
- Stronger presolve:
  - clique extension: set-packing rows grow with conflicting binaries, dominated packing rows are
    dropped, and binaries that conflict with a whole equality row are fixed;
  - dual bound strengthening and GCD-based tightening of integer rows;
  - a set-cover rule for dominated columns;
  - faster probing that also tightens continuous bounds.

  On the MIPLIB subset the presolved models now close more of the root gap on average than
  SCIP's or HiGHS's presolve, and presolve takes about 30% less time than in v0.1.0.
- LP factorization: an update that would make the factorization inaccurate (a very large row
  multiplier in the Forrest–Tomlin update) now triggers a refactorization instead of carrying the
  error forward.

**Library API**
- C API in `include/popso.h`, built as the shared library `popso` (`libpopso.so`,
  `libpopso.dylib`, `popso.dll`). It can build models (variables, sparse rows, objective) or read
  MPS files, and it sets parameters, solves, and queries status, objective, bound, gap, node count,
  time and the solution. It can also write MPS and solution files. Calls return error codes, and
  `popso_last_error` gives a message. Separate models can be solved from different threads.
- Python bindings (`python/popso`), using `ctypes` with no compiled extension and no
  dependencies. They support linear expressions (`m.add_constr(x + 2 * y <= 5)`), a result object
  that can be indexed by variable or name, parameters, and starting solutions. The package can be
  installed with pip.

**Starting solutions**
- `--start <file>` reads a starting solution in the `name value` format that `--sol` writes. A
  complete feasible start becomes the first incumbent. A partial or infeasible start keeps its
  integer values and is completed by a short sub-MIP; if that fails it is ignored, and the log
  says so. Starts are also available in the C API and in Python.

**Input / output**
- CPLEX LP-format reader (`.lp` files, as written by CPLEX, HiGHS, SCIP and modelling
  tools): objective constant, ranged rows (`lo <= expr <= hi`), all bound forms
  (`free`, `-inf`/`+inf`, fixed, double-sided), General/Binary sections, comments and
  case-insensitive keywords. Quadratic terms, indicator constraints, semi-continuous
  variables and SOS are rejected with a clear "not supported yet" error and line number.
- The command line picks the reader by file extension (`.lp` vs `.mps`, case-insensitive);
  `--format mps|lp` overrides it.
- Testing: a pure-Python LP writer in the benchmark modeller and
  `benchmarks/tools/lp_crosscheck.py`, which checks that every benchmark instance read as
  LP gives exactly the same model as the MPS file, and solves LP files written by HiGHS
  and SCIP.

**Platforms**
- Continuous integration on GitHub Actions: every push and pull request is built and tested on
  Linux (gcc and clang), macOS (clang) and Windows (MSVC). Each build runs the unit tests, the
  C API and Python binding tests, and solves the tiny benchmark instances with independently
  verified answers. A separate Linux build runs the unit and C API tests under
  AddressSanitizer and UndefinedBehaviorSanitizer.
- Builds without warnings with gcc 15 and clang. The new CMake option `POPSO_WERROR` turns
  warnings into errors.
- Builds with gcc on macOS (the macOS system headers used for memory measurement did not
  compile with gcc).
- Windows/MSVC: `windows.h` no longer defines `min`/`max` macros, there are no warnings about
  standard C functions such as `getenv`, and the MSVC warning set matches the gcc/clang one.
- Benchmark runner: `benchmarks/run.py` needs only the Python standard library unless it runs
  the reference solvers. It finds `popso.exe` and `build/Release/` on Windows, works there
  without `ps`, and has a `--strict` flag that fails when an instance is not solved.

## v0.1.0 — 2026-11

First public release: a complete, multithreaded LP/MILP solver written from scratch in
C++20, using only the standard library.

**Solves**
- Linear programs (LP) and mixed-integer linear programs (MILP) with continuous, integer
  and binary variables, ranged rows and free variables.
- It proves optimality, infeasibility or unboundedness.
- On a 63-instance MIPLIB 2017 subset it solves 59 within 120 s on 4 threads, against 53
  for HiGHS and 50 for SCIP. On 118 generated models it solves 116 on 1 thread, against
  113 for HiGHS and 111 for SCIP. See [BENCHMARKS.md](BENCHMARKS.md).

**Input / output**
- MPS reader (free and fixed format, including RANGES, OBJSENSE and integer markers).
- Solution file output (`name value` per line), plus a summary of status, objective, bound,
  gap, nodes and time.
- Command-line interface with time, gap, node and memory limits, thread count, seed,
  deterministic mode and racing.

**LP engine**
- Bounded dual simplex.
- LU factorization with Forrest–Tomlin updates and hyper-sparse solves.
- Dual steepest-edge pricing, cost perturbation, and a primal simplex for cleanup.
- Warm starts from stored bases throughout the tree.

**Presolve**
- Removes singleton rows and columns, parallel rows and columns, and dominated columns.
- Tightens bounds and coefficients.
- Aggregates and substitutes variables.
- Probing with implications, and clique merging.
- Full postsolve; restarts after root fixings.

**Cutting planes**
- Gomory mixed-integer cuts and c-MIR cuts on aggregated rows (with variable-bound
  substitution).
- Lifted knapsack covers, also on aggregated rows.
- Clique, implied-bound and zero-half cuts.
- Tableau cuts at tree nodes.
- A dynamic cut pool with aging.

**Primal heuristics**
- Rounding, diving, local search.
- Feasibility pump and feasibility jump.
- Large-neighbourhood sub-MIPs (RINS, RENS, crossover) with a solution pool.

**Branch-and-bound**
- Branching: reliability branching on pseudocosts with strong branching.
- Pruning:
  - node-level domain propagation;
  - conflict analysis;
  - reduced-cost fixing.
- Symmetry: orbital fixing and packing orbitopes.
- Restarts at the root and in the tree.
- Node selection mixes best bound and best estimate.
- Recovery from numerical failures in node LPs.

**Parallelism and resources**
- Multithreaded tree search, opportunistic by default.
- A deterministic mode that gives the same result on every run with the same thread count.
- Search-tree memory stays within a configurable cap, using compact node storage; near the
  cap the solver finishes off open nodes rather than creating new ones.

**Known limitations**
- No quadratic or nonlinear models.
- No SOS or indicator constraints, and no semi-continuous variables.
- No LP-format reader, no library API, and no barrier/interior-point LP method.
