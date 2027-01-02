# Benchmarks

How the solver compares with the open-source solvers [HiGHS](https://highs.dev) and
[SCIP](https://www.scipopt.org). Every answer is checked independently: the returned
solution must be feasible, and its objective must match the known optimum.

_Last updated 2027-01-01 for popso v0.30.0. The first section (63 MIPLIB instances: table and plot) is v0.24.0's, beside
earlier runs of HiGHS and SCIP, and "popso over time" goes up to v0.24.0. The tables and plots of the other sections
still show v0.19.0; the eleven releases since then were each measured against the one before on the 240 instances
([release by release](#release-by-release-on-the-240-instances), at its end), v0.25.0 at 8 threads too on 71 of them,
and v0.21.0, v0.22.0 and v0.23.0 on 64 CBLIB models too. v0.20.0's gain over v0.19.0 there comes from three newly solved
models, and on the other 237 the two take the same time; v0.21.0, v0.22.0 and v0.23.0 each take the same time as the
release before. v0.24.0 solves three models that v0.23.0 does not, and on the other 237 the two take the same time.
v0.25.0 takes 2% less time than v0.24.0 at 4 threads and solves as many runs, and at 8 threads, on the 71, it takes 6%
less time. v0.26.0 takes the same time as v0.25.0 at 4 threads and solves 355 runs against 352. v0.27.0 takes the same
time as v0.26.0 at 4 threads and solves 345 runs against 346, with one model new and the others within chance. v0.28.0
takes 3% less time than v0.27.0 at 4 threads and solves 360 runs against 348; all of the time saved is on six models,
and on the other 234 the two take the same time. v0.29.0 takes 2% less time than v0.28.0 at 4 threads and solves 366
runs against 360; most of the time saved is on two models, and on the other 238 there is no clear difference. v0.30.0
takes the same time as v0.29.0 at 4 threads and solves one run more, 363 of 720 against 362, which is within chance.
None of these five was timed at 8 threads. On the CBLIB models v0.22.0 is faster than v0.21.0, and v0.23.0 takes the
same time as v0.22.0; the seven releases after it were not timed on them. The 240-instance MIPLIB table and plot are
v0.19.0's, with HiGHS and SCIP measured in the same job at the same relative gap (1e-6). The hard-instance table and
plot are v0.19.0's too, beside earlier runs of HiGHS and SCIP, and so is the section on generated instances, likewise
beside earlier runs. The section on quadratic constraints and cones is v0.19.0's, beside earlier runs of HiGHS and SCIP;
its nonconvex subsection is v0.10.2's._

## Setup

- Machine: Apple M4 Pro (12 cores, 24 GB), macOS (the 240-instance run and the quadratic models:
  see their sections).
- Versions: HiGHS 1.15.1 (highspy) and SCIP 10.0 (PySCIPOpt), with default settings except for the time limit, the
  memory limit, the gaps and the number of threads.
- **HiGHS searched the tree with one worker in the three MIPLIB comparisons** (the 63, the 43 hard and the 240
  instances). It ran with `threads=4` but without its option `parallel`, and HiGHS 1.15.1 then uses one worker for the
  tree search; it uses more only with `parallel=on`. popso searched with 4 threads. The numbers stand as measured; a rerun
  with `parallel=on` follows. The generated and the quadratic models ran with 1 thread and are not affected.
- Time limit: 120 s per instance. Memory cap: 2–2.8 GB per solver process.
- Scoring:
  - **Solved** means the solver proved optimality, infeasibility or unboundedness within the
    time limit, and the answer passed the independent check.
  - **Shifted geometric mean** of the run times uses a shift of 1 s; an unsolved instance
    counts as 120 s. Lower is better.
- Gap tolerance: popso runs at a relative gap of 1e-6; the reference solvers run at 1e-9, except in the 240-instance
  run, where all three run at 1e-6.
- Caveats:
  - The popso numbers in the MIPLIB tables come from a single seed; the text gives the other seeds where they were run.
  - The v0.8.0 numbers ("popso over time") were measured with the release candidate. The release adds only a gcc-15
    build fix, and conic QP points clipped to their bounds (a change of ~1e-16).
  - The reference times were measured separately, partly while other jobs were running (not in the 240-instance run:
    there the three solvers shared one job on an otherwise empty machine).
  - Read small differences as noise.

## MIPLIB 2017 subset

This run: popso v0.24.0, HiGHS 1.15.1, SCIP 10.0. 63 instances from [MIPLIB 2017](https://miplib.zib.de), listed in
[`benchmarks/sets/miplib_wide_core.txt`](benchmarks/sets/miplib_wide_core.txt). popso uses
4 threads. HiGHS ran with `threads=4` but without `parallel`, so its tree search used one worker ([Setup](#setup));
SCIP's branch-and-bound is single-threaded.

**How the 63 instances were chosen.** They are a filtered subset of the official MIPLIB 2017
*benchmark* set: instances classified "easy" (known optimum) with at most about 200k nonzeros,
keeping those that at least one of HiGHS, SCIP or popso solves within 120 s, so that every
instance gives a meaningful time. This makes it a practical development set rather than an
unbiased sample, and popso has been tuned on it. The [full 240-instance benchmark
set](#full-miplib-2017-benchmark-set-240-instances) is below.

![MIPLIB: instances solved vs. time](docs/miplib_core.svg)

| solver | solved | shifted geomean (s) |
|---|---|---|
| popso v0.24.0 | 63/63 | 2.5 |
| HiGHS 1.15.1 (one tree-search worker) | 53/63 | 18.9 |
| SCIP 10.0 | 50/63 | 21.3 |

popso v0.24.0 is fastest on 57 of the 63 instances (HiGHS 4, SCIP 2). The table and the plot are seed 0. popso solves all
63 instances with each of the seeds 0, 1 and 2, with a shifted geometric mean of 2.5 / 2.7 / 2.5 s; over all 189 runs that
is 2.6 s (v0.8.0: 184 solved and 8.5 s). None of its answers was wrong. The closest call is rocI-4-11, which takes 66, 50
and 120 s on the three seeds: with seed 2 it ends 0.3 s before the time limit. With seeds 1 and 2 its objective is slightly
better than the known optimum (-6020303 against -6020203): the solution meets the constraints within the tolerance of
1e-6, and the runs count as solved.

Since v0.18.0 popso recognises the structure of some models and solves them, or starts them, with a method of their own
([the list for v0.19.0](#full-miplib-2017-benchmark-set-240-instances)). Six of these 63 are among them: app1-1, eil33-2,
enlight_hard, neos-1171448, neos-911970 and qap10; the kinds of model added after v0.19.0 do not occur among the 63. On
the other 57, popso v0.24.0 solves all 57 with seed 0, shifted geometric mean 2.9 s (HiGHS 1.15.1: 47 and 18.7 s, SCIP
10.0: 44 and 23.4 s).

<details><summary>Per instance (seconds; TL = time limit; bold = fastest)</summary>

| instance | popso v0.24.0 | HiGHS 1.15.1 | SCIP 10.0 |
|---|---|---|---|
| 30n20b8 | **0.8** | TL | 116.6 |
| CMS750_4 | **3.9** | TL | 77.0 |
| air05 | **8.7** | 16.8 | 21.8 |
| app1-1 | **0.0** | 14.7 | 3.8 |
| beasleyC3 | **0.7** | 12.3 | 9.1 |
| binkar10_1 | **1.0** | 23.0 | 16.6 |
| cbs-cta | **0.1** | 31.7 | 13.5 |
| cod105 | **0.5** | 62.9 | 32.7 |
| dano3_3 | **14.2** | 38.4 | 58.8 |
| dano3_5 | **29.4** | TL | TL |
| decomp2 | **0.3** | 2.1 | 1.0 |
| drayage-100-23 | **0.2** | 0.3 | 3.9 |
| drayage-25-23 | **0.2** | 0.9 | 8.7 |
| eil33-2 | **0.1** | 54.2 | 47.8 |
| enlight_hard | 0.0 | 6.4 | **0.0** |
| exp-1-500-5-5 | **0.1** | 2.5 | 1.3 |
| fiball | **0.1** | 57.1 | TL |
| h80x6320d | 9.5 | **8.5** | 71.9 |
| irp | **2.0** | 13.8 | 10.8 |
| mas76 | **4.4** | 59.2 | 34.9 |
| mc11 | **0.4** | 22.9 | 9.6 |
| mik-250-20-75-4 | **1.7** | 8.6 | 17.1 |
| mzzv11 | **7.8** | 44.4 | TL |
| mzzv42z | **1.9** | 26.1 | 69.3 |
| n2seq36q | **7.0** | 50.7 | 78.2 |
| n5-3 | **2.0** | 11.0 | 29.4 |
| neos-1122047 | **0.8** | 2.9 | 1.8 |
| neos-1171448 | **2.4** | 79.4 | 6.0 |
| neos-1445765 | **15.1** | 43.3 | 20.0 |
| neos-1582420 | **2.9** | 14.5 | 16.9 |
| neos-2978193-inde | **17.3** | 21.5 | TL |
| neos-3004026-krka | **0.4** | TL | 35.1 |
| neos-3083819-nubu | **1.2** | 5.3 | 3.9 |
| neos-3381206-awhea | 1.4 | **0.4** | 1.4 |
| neos-3627168-kasai | **6.0** | 48.7 | 74.4 |
| neos-4738912-atrato | **20.7** | TL | TL |
| neos-827175 | **1.4** | 2.0 | 2.8 |
| neos-911970 | **1.6** | 4.8 | 6.1 |
| neos-950242 | **1.0** | 19.0 | TL |
| neos-960392 | **1.0** | 4.8 | TL |
| neos17 | **0.8** | 4.7 | 3.5 |
| neos5 | **24.8** | 45.4 | TL |
| neos859080 | **0.2** | 0.7 | 0.3 |
| ns1208400 | **4.9** | 37.7 | TL |
| ns1830653 | **31.8** | TL | 72.0 |
| nu25-pr12 | 2.2 | **1.9** | 2.1 |
| p200x1188c | **0.0** | 0.3 | 2.4 |
| pg | **0.8** | 3.0 | 11.9 |
| pg5_34 | **1.3** | TL | TL |
| piperout-08 | **0.6** | 10.4 | 7.7 |
| piperout-27 | **1.1** | 15.5 | 6.4 |
| pk1 | **5.6** | TL | 57.8 |
| qap10 | **0.0** | 35.5 | 68.3 |
| rmatr100-p10 | **5.3** | 41.8 | 87.8 |
| rocI-4-11 | 66.0 | TL | **46.3** |
| rococoC10-001000 | **29.5** | TL | TL |
| roll3000 | **4.7** | 19.5 | 28.6 |
| seymour1 | **9.7** | 79.0 | 33.7 |
| sp150x300d | 0.0 | **0.0** | 0.2 |
| swath1 | **0.4** | 8.8 | 8.6 |
| swath3 | **1.7** | 60.4 | TL |
| timtab1 | **4.5** | 35.1 | 27.9 |
| unitcal_7 | **10.1** | 102.6 | TL |

</details>

## Hard MIPLIB instances (10-minute limit)

This run: popso v0.19.0, HiGHS 1.15.1, SCIP 10.0. The 63 instances above were selected from a wider 106-instance set
(MIPLIB 2017 benchmark set, "easy", at most about 200k nonzeros). The remaining 43 are the ones that none of popso
(the version of that time), HiGHS or SCIP solved within 120 s. They are listed in
[`benchmarks/sets/miplib_hard.txt`](benchmarks/sets/miplib_hard.txt) and were run with a
600 s limit, otherwise with the same settings as above: popso with 4 threads, HiGHS with `threads=4` but without
`parallel`, so that its tree search used one worker, and SCIP with one thread. All have known optimal values, so every
answer is checked.

![MIPLIB hard instances: instances solved vs. time](docs/miplib_hard.svg)

| solver | solved | shifted geomean (s) |
|---|---|---|
| popso v0.19.0 | 22/43 | 129.1 |
| HiGHS 1.15.1 (one tree-search worker) | 12/43 | 487.5 |
| SCIP 10.0 | 6/43 | 564.7 |

The table and the plot are one run with seed 0. None of popso's answers was wrong. 18 of the 43 stay unsolved by all
three solvers at 10 minutes. popso v0.19.0 is fastest on 22 instances and HiGHS on 3. popso solves 12 that neither
reference solver does (app1-2, chromaticindex512-7, fhnw-binpack4-48, glass4, gmu-35-40, mas74, neos-1171737,
supportcase18, supportcase26, supportcase40, trento1, wachplan); HiGHS solves three that popso does not (blp-ic98,
neos-1456979, sct2), and SCIP one of them (neos-1456979). HiGHS hit its memory limit on supportcase18; popso's
peak in this run was 1744 MB, under its 2048 MB limit on all 43.

popso's run shared the machine with other work: the load average was between about 10 and 19 on the 12 cores when it was
looked at, and popso ran at low priority. Its times are therefore rather too long than too short.

The eight instances that v0.19.0 left unsolved with a gap below 1 % (50v-10, blp-ic98, cost266-UUE, gmu-35-50,
icir97_tension, neos-1456979, reblock115, sct2) ran once more with the same binary, seed and settings on a less loaded
machine (load average 5 to 11, median 7.7). popso v0.19.0 solved icir97_tension in that second run (475 s); the other
seven stayed unsolved. The table, the plot and the count of 22 are the first run's. On gmu-35-50 the second run peaked at
2094 MB, slightly over the limit.

Five of the 43 are among the models whose structure v0.18.0 and v0.19.0 recognise
([the list](#full-miplib-2017-benchmark-set-240-instances)): app1-2, chromaticindex512-7, csched008, neos-1171737 and
supportcase18, each solved in under 1 s. On the other 38, popso v0.19.0 solves 17, shifted geometric mean 236.0 s (HiGHS 11
and 491.8 s, SCIP 5 and 560.5 s).

Earlier versions solved 9 (v0.3.0, shifted geometric mean 468.9 s), 15 (v0.5.0, 324.9 s), 18 (v0.6.0, 281.5 s) and 16
(v0.7.0, 298.5 s) of these instances. Against v0.7.0's run, v0.19.0 gains app1-2, chromaticindex512-7, csched007, csched008,
gmu-35-40, supportcase26 and trento1 and loses neos-1456979 (170 s with v0.7.0). It is also slower on glass4 (399 s against
49 s), graphdraw-domain (383 s against 206 s), wachplan (401 s against 334 s) and nexp-150-20-8-5 (24 s against 13 s).
These are single runs, and several of these instances depend on the seed.
Unlike the 63-instance set, this set was not used for tuning until v0.5.0; since then several of its
instances have been development targets.

<details><summary>Per instance (seconds; TL = time limit; bold = fastest)</summary>

| instance | popso v0.19.0 | HiGHS 1.15.1 | SCIP 10.0 |
|---|---|---|---|
| 50v-10 | TL | TL | TL |
| app1-2 | **0.1** | TL | TL |
| blp-ic98 | TL | **571.3** | TL |
| bppc4-08 | TL | TL | TL |
| chromaticindex512-7 | **0.1** | TL | TL |
| cost266-UUE | TL | TL | TL |
| csched007 | **235.0** | 566.6 | TL |
| csched008 | **0.7** | 152.9 | 585.9 |
| fhnw-binpack4-48 | **0.1** | TL | TL |
| gen-ip054 | **181.9** | 395.7 | TL |
| germanrr | TL | TL | TL |
| glass4 | **399.5** | TL | TL |
| gmu-35-40 | **223.3** | TL | TL |
| gmu-35-50 | TL | TL | TL |
| graphdraw-domain | **383.4** | 490.7 | 409.7 |
| ic97_potential | TL | TL | TL |
| icir97_tension | TL | TL | TL |
| leo1 | TL | TL | TL |
| lotsize | TL | TL | TL |
| mas74 | **68.8** | TL | TL |
| mcsched | **57.8** | 248.3 | 149.9 |
| milo-v12-6-r2-40-1 | TL | TL | TL |
| neos-1171737 | **0.8** | TL | TL |
| neos-1456979 | TL | **325.2** | 425.5 |
| neos-3216931-puriri | **58.0** | 191.3 | TL |
| neos-4338804-snowy | TL | TL | TL |
| neos-4387871-tavua | TL | TL | TL |
| neos-4954672-berkel | TL | TL | TL |
| neos-5107597-kakapo | TL | TL | TL |
| neos-933966 | **5.1** | TL | 577.9 |
| nexp-150-20-8-5 | **23.7** | 127.4 | TL |
| ran14x18-disj-8 | **34.5** | 344.1 | TL |
| reblock115 | TL | TL | TL |
| rmatr200-p5 | TL | TL | TL |
| rococoB10-011000 | TL | TL | TL |
| sct2 | TL | **270.6** | TL |
| supportcase18 | **0.3** | TL | TL |
| supportcase26 | **129.1** | TL | TL |
| supportcase40 | **50.4** | TL | TL |
| tr12-30 | **43.1** | 162.7 | 386.4 |
| trento1 | **300.0** | TL | TL |
| uct-subprob | TL | TL | TL |
| wachplan | **401.4** | TL | TL |

</details>

## Full MIPLIB 2017 benchmark set (240 instances)

All 240 instances of the official MIPLIB 2017 benchmark set, without selection
([`benchmarks/sets/miplib_benchmark.txt`](benchmarks/sets/miplib_benchmark.txt)). The reference
values are MIPLIB's own (232 optimal, 7 infeasible, 1 best known), so every answer is checked.
This run (popso v0.19.0, HiGHS 1.15.1, SCIP 10.0) used a second machine:

- Machine: AMD EPYC 4465P (12 cores, 24 hardware threads, 62 GB), Linux.
- Settings: 120 s per instance, memory cap 8 GB per solver process, relative gap 1e-6 for all three solvers. Scoring as
  above.
- Threads: popso 4. HiGHS ran with `threads=4` but without `parallel`, so its tree search used one worker
  ([Setup](#setup)). SCIP's branch-and-bound is single-threaded.
- Load: all runs of the three solvers were made in one job, mixed with each other, six at a time, with nothing else on
  the machine. Every solver therefore ran beside about the same neighbours. A full machine slows every program, so these
  times compare with each other and not with times measured elsewhere. The HiGHS and SCIP results are in
  [`benchmarks/reference/miplib_benchmark_epyc_gap1e-6.json`](benchmarks/reference/miplib_benchmark_epyc_gap1e-6.json).
- Seeds: popso ran with seeds 1, 2 and 3 and solved 113, 112 and 114 instances, shifted geometric means 30.8, 30.7 and
  30.1 s. The table and the plot show seed 1, the middle run by instances solved. HiGHS and SCIP ran once.
- No solver gave a wrong answer. On rocI-4-11 with seed 1, popso stopped at the time limit with a solution better than the
  known optimum (-6020303 against -6020203) that meets the constraints within the tolerance of 1e-6; it is not
  counted as solved.
- The tables and the plot come from [`tools/bench_report.py`](tools/bench_report.py).

**popso has been developed on this set**, so the comparison favours it. In particular, v0.18.0 and v0.19.0 contain
reductions that recognise the structure of 20 of these 240 models and solve them, or start them, with a method of their
own; popso solves all 20 with every seed. Over the three seeds, popso's time relative to the other solvers is (ratio of shifted
geometric means, 90% interval in brackets; below 1 means popso is faster; popso with 4 threads, HiGHS with one tree-search
worker, SCIP with one thread):

| models | popso / HiGHS | popso / SCIP |
|---|---|---|
| all 240 | 0.44 [0.38, 0.50] | 0.42 [0.36, 0.48] |
| the 220 without those 20 | 0.57 [0.52, 0.64] | 0.52 [0.46, 0.59] |

For other models, expect the second row at best. The 20 models are app1-1, app1-2, assign1-5-8, chromaticindex1024-7,
chromaticindex512-7, csched008, eil33-2, enlight_hard, graph20-20-1rand, hypothyroid-k1, k1mushroom, neos-1171448,
neos-1171737, neos-1354092, neos-3046615-murg, neos-911970, peg-solitaire-a3, qap10, splice1k1 and supportcase18.

![MIPLIB 2017 benchmark set: instances solved vs. time](docs/miplib_benchmark.svg)

| solver | solved | shifted geomean (s) |
|---|---|---|
| popso | 113/240 | 30.8 |
| HiGHS (one tree-search worker) | 71/240 | 71.0 |
| SCIP | 58/240 | 74.6 |

No solver solves 125 of the 240 instances within 2 minutes. popso is fastest on 102 instances (HiGHS 8, SCIP
5) and solves 36 that neither reference solver does (30n20b8, app1-2, assign1-5-8, brazil3,
chromaticindex1024-7, chromaticindex512-7, CMS750_4, comp07-2idx, dano3_5, fhnw-binpack4-48,
gfd-schedulen180f7d50m30k18, graphdraw-domain, k1mushroom, mcsched, mushroom-best, neos-1171737, neos-1354092,
neos-3046615-murg, neos-3216931-puriri, neos-4738912-atrato, neos-933966, net12, netdiversion,
nexp-150-20-8-5, ns1644855, ns1830653, peg-solitaire-a3, pg5_34, ran14x18-disj-8, rococoC10-001000, splice1k1,
supportcase18, supportcase40, tbfp-network, tr12-30, traininstance6). Two are solved by another solver and not
by popso, with any of the three seeds: uccase12 (HiGHS) and rocI-4-11 (SCIP).

<details><summary>Per instance (seconds; TL = time limit; bold = fastest)</summary>

| instance | popso | HiGHS | SCIP |
|---|---|---|---|
| 30n20b8 | **6.4** | TL | TL |
| 50v-10 | TL | TL | TL |
| academictimetablesmall | TL | TL | TL |
| air05 | **9.0** | 19.6 | 26.3 |
| app1-1 | **0.0** | 17.5 | 6.4 |
| app1-2 | **0.1** | TL | TL |
| assign1-5-8 | **2.0** | TL | TL |
| atlanta-ip | TL | TL | TL |
| b1c1s1 | TL | TL | TL |
| bab2 | TL | TL | TL |
| bab6 | TL | TL | TL |
| beasleyC3 | **1.3** | 23.0 | 18.0 |
| binkar10_1 | **1.8** | 16.5 | 20.9 |
| blp-ar98 | TL | TL | TL |
| blp-ic98 | TL | TL | TL |
| bnatt400 | TL | TL | TL |
| bnatt500 | TL | TL | TL |
| bppc4-08 | TL | TL | TL |
| brazil3 | **75.4** | TL | TL |
| buildingenergy | TL | TL | TL |
| cbs-cta | **0.8** | 42.2 | 19.4 |
| chromaticindex1024-7 | **0.2** | TL | TL |
| chromaticindex512-7 | **0.1** | TL | TL |
| cmflsp50-24-8-8 | TL | TL | TL |
| CMS750_4 | **17.0** | TL | TL |
| co-100 | TL | TL | TL |
| cod105 | **0.8** | 71.1 | 39.9 |
| comp07-2idx | **5.4** | TL | TL |
| comp21-2idx | TL | TL | TL |
| cost266-UUE | TL | TL | TL |
| cryptanalysiskb128n5obj14 | TL | TL | TL |
| cryptanalysiskb128n5obj16 | TL | TL | TL |
| csched007 | TL | TL | TL |
| csched008 | **0.9** | 119.0 | TL |
| cvs16r128-89 | TL | TL | TL |
| dano3_3 | **21.1** | 52.8 | 76.4 |
| dano3_5 | **56.3** | TL | TL |
| decomp2 | **0.3** | 11.6 | 1.2 |
| drayage-100-23 | **0.3** | 0.6 | 5.4 |
| drayage-25-23 | **0.3** | 1.0 | 11.9 |
| dws008-01 | TL | TL | TL |
| eil33-2 | **0.9** | 51.0 | 84.3 |
| eilA101-2 | TL | TL | TL |
| enlight_hard | 0.0 | 8.0 | **0.0** |
| ex10 | **5.0** | 21.9 | TL |
| ex9 | **3.2** | 9.5 | 25.2 |
| exp-1-500-5-5 | **0.1** | 2.7 | 1.9 |
| fast0507 | TL | TL | TL |
| fastxgemm-n2r6s0t2 | TL | TL | TL |
| fhnw-binpack4-4 | **4.8** | TL | 20.6 |
| fhnw-binpack4-48 | **0.2** | TL | TL |
| fiball | **0.3** | 63.2 | TL |
| gen-ip002 | TL | TL | TL |
| gen-ip054 | TL | TL | TL |
| germanrr | TL | TL | TL |
| gfd-schedulen180f7d50m30k18 | **35.7** | TL | TL |
| glass-sc | TL | TL | TL |
| glass4 | TL | TL | TL |
| gmu-35-40 | TL | TL | TL |
| gmu-35-50 | TL | TL | TL |
| graph20-20-1rand | **0.0** | TL | 4.2 |
| graphdraw-domain | **109.9** | TL | TL |
| h80x6320d | **13.5** | 13.8 | 107.9 |
| highschool1-aigio | TL | TL | TL |
| hypothyroid-k1 | **0.2** | 8.2 | 8.3 |
| ic97_potential | TL | TL | TL |
| icir97_tension | TL | TL | TL |
| irish-electricity | TL | TL | TL |
| irp | **3.4** | 13.5 | 11.6 |
| istanbul-no-cutoff | **26.0** | TL | 68.3 |
| k1mushroom | **0.4** | TL | TL |
| lectsched-5-obj | TL | TL | TL |
| leo1 | TL | TL | TL |
| leo2 | TL | TL | TL |
| lotsize | TL | TL | TL |
| mad | TL | TL | TL |
| map10 | TL | TL | TL |
| map16715-04 | TL | TL | TL |
| markshare2 | TL | TL | TL |
| markshare_4_0 | **8.0** | 94.7 | 87.5 |
| mas74 | TL | TL | TL |
| mas76 | **7.9** | 50.5 | 44.6 |
| mc11 | **0.7** | 38.7 | 17.3 |
| mcsched | **49.9** | TL | TL |
| mik-250-20-75-4 | **3.1** | 14.1 | 31.8 |
| milo-v12-6-r2-40-1 | TL | TL | TL |
| momentum1 | TL | TL | TL |
| mushroom-best | **43.0** | TL | TL |
| mzzv11 | **9.4** | 70.6 | TL |
| mzzv42z | **4.0** | 33.4 | 93.4 |
| n2seq36q | **32.8** | 58.4 | 94.0 |
| n3div36 | TL | TL | TL |
| n5-3 | **2.4** | 25.7 | 51.0 |
| neos-1122047 | **2.3** | 3.6 | 4.7 |
| neos-1171448 | **6.3** | TL | 7.3 |
| neos-1171737 | **0.9** | TL | TL |
| neos-1354092 | **0.7** | TL | TL |
| neos-1445765 | **15.6** | 56.8 | 28.0 |
| neos-1456979 | TL | TL | TL |
| neos-1582420 | **6.2** | 26.9 | 22.3 |
| neos-2075418-temuka | TL | TL | TL |
| neos-2657525-crna | TL | TL | TL |
| neos-2746589-doon | TL | TL | TL |
| neos-2978193-inde | **15.4** | 17.9 | TL |
| neos-2987310-joes | **5.0** | 6.4 | 14.1 |
| neos-3004026-krka | **0.8** | TL | 54.0 |
| neos-3024952-loue | TL | TL | TL |
| neos-3046615-murg | **1.1** | TL | TL |
| neos-3083819-nubu | **2.4** | 9.5 | 10.5 |
| neos-3216931-puriri | **83.0** | TL | TL |
| neos-3381206-awhea | 11.7 | 4.5 | **1.9** |
| neos-3402294-bobin | TL | TL | TL |
| neos-3402454-bohle | TL | TL | TL |
| neos-3555904-turama | TL | TL | TL |
| neos-3627168-kasai | **8.3** | 55.5 | 113.8 |
| neos-3656078-kumeu | TL | TL | TL |
| neos-3754480-nidda | TL | TL | TL |
| neos-3988577-wolgan | TL | TL | TL |
| neos-4300652-rahue | TL | TL | TL |
| neos-4338804-snowy | TL | TL | TL |
| neos-4387871-tavua | TL | TL | TL |
| neos-4413714-turia | 61.0 | **14.0** | TL |
| neos-4532248-waihi | TL | TL | TL |
| neos-4647030-tutaki | TL | TL | TL |
| neos-4722843-widden | **23.9** | 106.7 | TL |
| neos-4738912-atrato | **24.6** | TL | TL |
| neos-4763324-toguru | TL | TL | TL |
| neos-4954672-berkel | TL | TL | TL |
| neos-5049753-cuanza | TL | TL | TL |
| neos-5052403-cygnet | TL | TL | TL |
| neos-5093327-huahum | TL | TL | TL |
| neos-5104907-jarama | TL | TL | TL |
| neos-5107597-kakapo | TL | TL | TL |
| neos-5114902-kasavu | TL | TL | TL |
| neos-5188808-nattai | TL | TL | TL |
| neos-5195221-niemur | TL | TL | TL |
| neos-631710 | TL | TL | TL |
| neos-662469 | TL | TL | TL |
| neos-787933 | **0.8** | TL | 1.1 |
| neos-827175 | 5.2 | **2.6** | 3.2 |
| neos-848589 | TL | TL | TL |
| neos-860300 | 34.0 | **10.7** | 16.4 |
| neos-873061 | TL | TL | TL |
| neos-911970 | **2.8** | 24.0 | 11.5 |
| neos-933966 | **12.6** | TL | TL |
| neos-950242 | **1.8** | 14.0 | TL |
| neos-957323 | **0.6** | 41.7 | TL |
| neos-960392 | **1.0** | 7.8 | TL |
| neos17 | **2.2** | 4.9 | 5.2 |
| neos5 | **60.5** | 82.7 | TL |
| neos8 | 1.7 | 4.0 | **1.2** |
| neos859080 | 3.7 | 1.0 | **0.5** |
| net12 | **57.4** | TL | TL |
| netdiversion | **72.9** | TL | TL |
| nexp-150-20-8-5 | **60.0** | TL | TL |
| ns1116954 | 4.5 | **3.5** | TL |
| ns1208400 | **11.0** | 58.9 | TL |
| ns1644855 | **105.4** | TL | TL |
| ns1760995 | TL | TL | TL |
| ns1830653 | **27.6** | TL | TL |
| ns1952667 | TL | TL | TL |
| nu25-pr12 | **3.1** | 5.2 | 3.3 |
| nursesched-medium-hint03 | TL | TL | TL |
| nursesched-sprint02 | **9.7** | 16.7 | 50.8 |
| nw04 | **7.3** | 41.1 | 49.8 |
| opm2-z10-s4 | TL | TL | TL |
| p200x1188c | **0.1** | 0.6 | 4.3 |
| peg-solitaire-a3 | **0.5** | TL | TL |
| pg | **1.2** | 4.0 | 18.2 |
| pg5_34 | **3.4** | TL | TL |
| physiciansched3-3 | TL | TL | TL |
| physiciansched6-2 | **5.5** | 7.1 | TL |
| piperout-08 | **2.1** | 39.9 | 10.9 |
| piperout-27 | **6.2** | 33.5 | 7.7 |
| pk1 | **9.8** | TL | 83.9 |
| proteindesign121hz512p9 | TL | TL | TL |
| proteindesign122trx11p8 | TL | TL | TL |
| qap10 | **0.0** | 79.5 | 94.4 |
| radiationm18-12-05 | TL | TL | TL |
| radiationm40-10-02 | TL | TL | TL |
| rail01 | TL | TL | TL |
| rail02 | TL | TL | TL |
| rail507 | TL | TL | TL |
| ran14x18-disj-8 | **52.6** | TL | TL |
| rd-rplusc-21 | TL | TL | TL |
| reblock115 | TL | TL | TL |
| rmatr100-p10 | **9.7** | 58.9 | TL |
| rmatr200-p5 | TL | TL | TL |
| rocI-4-11 | TL | TL | **68.9** |
| rocII-5-11 | TL | TL | TL |
| rococoB10-011000 | TL | TL | TL |
| rococoC10-001000 | **69.0** | TL | TL |
| roi2alpha3n4 | TL | TL | TL |
| roi5alpha10n8 | TL | TL | TL |
| roll3000 | **9.0** | 36.1 | 40.4 |
| s100 | TL | TL | TL |
| s250r10 | TL | TL | TL |
| satellites2-40 | TL | TL | TL |
| satellites2-60-fs | TL | TL | TL |
| savsched1 | TL | TL | TL |
| sct2 | TL | TL | TL |
| seymour | TL | TL | TL |
| seymour1 | **11.2** | 89.4 | 38.2 |
| sing326 | TL | TL | TL |
| sing44 | TL | TL | TL |
| snp-02-004-104 | TL | TL | TL |
| sorrell3 | TL | TL | TL |
| sp150x300d | 0.1 | **0.1** | 0.3 |
| sp97ar | TL | TL | TL |
| sp98ar | TL | TL | TL |
| splice1k1 | **0.4** | TL | TL |
| square41 | TL | TL | TL |
| square47 | TL | TL | TL |
| supportcase10 | TL | TL | TL |
| supportcase12 | TL | TL | TL |
| supportcase18 | **0.4** | TL | TL |
| supportcase19 | TL | TL | TL |
| supportcase22 | TL | TL | TL |
| supportcase26 | TL | TL | TL |
| supportcase33 | 112.7 | **96.9** | TL |
| supportcase40 | **103.9** | TL | TL |
| supportcase42 | TL | TL | TL |
| supportcase6 | TL | TL | TL |
| supportcase7 | **27.2** | 65.7 | TL |
| swath1 | **0.7** | 10.6 | 27.3 |
| swath3 | **3.2** | 91.3 | TL |
| tbfp-network | **58.2** | TL | TL |
| thor50dday | TL | TL | TL |
| timtab1 | **6.6** | 41.1 | 60.8 |
| tr12-30 | **82.7** | TL | TL |
| traininstance2 | TL | TL | TL |
| traininstance6 | **36.1** | TL | TL |
| trento1 | TL | TL | TL |
| triptim1 | 105.4 | **84.7** | TL |
| uccase12 | TL | **98.2** | TL |
| uccase9 | TL | TL | TL |
| uct-subprob | TL | TL | TL |
| unitcal_7 | **27.7** | 89.4 | TL |
| var-smallemery-m6j6 | TL | TL | TL |
| wachplan | TL | TL | TL |

</details>

### Release by release on the 240 instances

Each release ran against the one before, side by side on the same machine, in jobs of their own. The load
differs from job to job, so compare the numbers within a pair, not across pairs or with the table above.

This page showed v0.15.0 until v0.19.0 replaced it. v0.15.0 solved 95, 98 and 96 instances over seeds 1, 2 and 3,
shifted geometric means 46.1, 45.3 and 45.1 s, against v0.14.0's 100, 95 and 96 at 46.5, 46.2 and 46.2 s: 2% less time
(90% interval 0.5-3%), no wrong answer. HiGHS (74 solved, also with one tree-search worker) and SCIP (65) stood beside it with a gap
of 1e-9, measured at another time on a less loaded machine, so their numbers do not compare with the table above either.

v0.15.1 and v0.15.2 fix wrong answers on models with very large numbers: v0.15.1 solved 106 against
v0.15.0's 110 in one deterministic run (2% more time), and v0.15.2, over seeds 1, 2 and 3, took the time of
v0.15.1 (0.997, 90% interval 0.989-1.006) and solved 289 of 720 runs against 292.

v0.16.0 (more such fixes),
over seeds 1, 2 and 3, solved 97, 94 and 92 against v0.15.2's 100, 94 and 93 (283 of 720 runs against 287,
within noise), shifted geometric mean 46.7 s against 47.0 s: the same time (0.995, 90% interval 0.985-1.004),
no wrong answer.

v0.16.1 (two more such fixes) runs the same search as v0.16.0 on the 240 models
(deterministic: 223 runs identical, the other 17 unsolved at the time or memory limit in both), so v0.16.0's
numbers stand for it.

v0.17.0 (more such fixes), over seeds 1, 2 and 3, solved 94, 98 and 96 against v0.16.1's
96, 96 and 95 (288 of 720 runs against 287), shifted geometric mean 46.6 s against 46.7 s: the same time
(0.997, 90% interval 0.981-1.011), no wrong answer. That run measured the release candidate before its last
four fixes; in deterministic runs they change the search on 9 of the 240 models, with the same answers.

v0.17.1 (more such fixes), over seeds 1, 2 and 3, solved 92, 94 and 100 against v0.17.0's 97, 98 and 99 (286 of
720 runs against 294), shifted geometric mean 47.3 s against 46.9 s: no significant difference (1.010, 90%
interval 0.993-1.029), no wrong answer and no answer counted as within the feasibility tolerance.
neos-3402294-bobin is lost on all three seeds, at this gap of 1e-6 (see the changelog's known issues). That run
measured the release before its last two changes; in deterministic runs the first changes the search on 11 of
the 240 models and the second on 1, each with the same 94 solved and no wrong answer.

v0.17.2 (more such fixes), over seeds 1, 2 and 3, solved 92, 97 and 95 against v0.17.1's 93, 95 and 98 (284 of
720 runs against 286), shifted geometric mean 47.8 s against 47.5 s: no significant difference (1.007, 90%
interval 0.986-1.024), no wrong answer and no answer counted as within the feasibility tolerance.

v0.17.4 (v0.17.3, tagged but not published, with a build fix for Windows) was not timed again on the whole
set. In deterministic runs of all 240 against v0.17.2 (a gap of 1e-6, 600 s, work limit 2e11) it solves 92 against 94 (roll3000 reaches the work limit, snp-02-004-104 the time limit
at its edge), with no wrong answer; 68 models take another search path, 64 of them through its probing change.
That change measured alone (switch off against on, on one build): deterministic at the default gap, 34 of the
83 models it touches are solved against 32, and over six seeds the 38 of them that some run solves take 0.987
times as long (90% interval 0.966-1.009), 165 of 186 runs solved against 166.

v0.17.5 (correctness fixes and a faster root), over seeds 1, 2 and 3 on a Linux x86-64 server, solved 94, 92 and
95 against v0.17.4's 93, 93 and 98 (281 of 720 runs against 284; no model lost on more than one seed, within
chance): the same time (0.993, 90% interval 0.984-1.003), no wrong answer. One run (neos-848589, seed 2) crashed;
it has not been reproduced (see the changelog's known issues). In deterministic runs of all 240 (2 threads,
600 s, work limit 2e11) it solves 94 against v0.17.4's 92 (roll3000 and snp-02-004-104 gained, none lost), with
no wrong answer.

v0.17.6 (v0.17.5 with a memory fault fixed) was not timed against v0.17.5.

v0.17.7 (cut rounds that stop when the gap is closed, presolve's substitutions by an error bound, work limits held),
over seeds 1, 2 and 3 on the same Linux server, solved 94, 93 and 94 against v0.17.6's 94, 92 and 94 (281 of 720
runs against 280), shifted geometric mean 48.4 s against 48.0 s: no significant difference (1.009, 90% interval
0.992-1.030), no wrong answer. That run was made before the cut rounds' change became the default; timed by itself on
the seven models it acts on (12 seeds), it takes 0.929 of the time (90% interval 0.850-0.985), every run solved. In
deterministic runs of all 240 (2 threads, 600 s, work limit 2e11) the release solves the same 94 models as v0.17.6,
with no wrong answer, and 2 runs end more than 5% past the work limit instead of 40.

v0.17.8 (two exact checks of the returned answer, the end of a linear program that cycled, a crash fixed), over
seeds 1, 2 and 3 on the same Linux server, solved 97, 94 and 94 against v0.17.7's 95, 94 and 97 (285 of 720 runs
against 286), shifted geometric mean 46.9 s against 46.6 s: no significant difference (1.006, 90% interval
0.993-1.019), no wrong answer. In deterministic runs of all 240 (2 threads, 600 s, work limit 2e11) the release
solves the same 94 models as v0.17.7, with no wrong answer, and 238 of the 240 runs are identical.

v0.17.9 (checks of the search on models with a quadratic objective and integer variables, three checks of the
answers of linear programs, a crash fixed), over seeds 1, 2 and 3 on the same Linux server, solved 96, 96 and 91
against v0.17.8's 96, 95 and 94 (283 of 720 runs against 285), shifted geometric mean 47.3 s against 47.3 s: no
significant difference (1.001, 90% interval 0.991-1.013), no wrong answer. One run (neos-848589, seed 2) crashed;
that is the crash fixed in this release, and the run was made before the fix. In deterministic runs of all 240
(2 threads, work limit 2e11) the release solves 93 models against v0.17.8's 94 (snp-02-004-104 reaches the work
limit), with no wrong answer, and 233 of the 240 runs are identical. The 63 instances of the first section, against
v0.17.8 over seeds 0, 1 and 2, ran on the same Linux server through the job queue, not on the Mac as for earlier
releases: 1.026 (90% interval 0.996-1.061), and 1.010 (0.989-1.032) without neos-911970; 182 of the 189 runs are
solved by each, with no wrong answer.

v0.18.0 (38 corrections, nearly all for wrong answers on models with very large or very small numbers, and four rare
kinds of model recognised and solved by a method of their own), over seeds 1, 2 and 3 on the same Linux server, solved
95, 94 and 97 against v0.17.9's 94, 92 and 96 (286 of 720 runs against 282), shifted geometric mean 45.1 s against
47.6 s: 0.948 (90% interval 0.895-0.992), no wrong answer. One answer (rocI-4-11, seed 1) is counted as within the
feasibility tolerance. All of the gain comes from the four models recognised, one of each kind (supportcase18, qap10,
eil33-2, neos-911970): on the other 236 it is the same time (1.006, 90% interval 0.996-1.017), with 274 runs solved
against 275. That run measured the release candidate before two switches for quadratic models went back to off; in
deterministic runs the release searches all 240 models as that candidate did. In deterministic runs of all 240 against
v0.17.9 (2 threads, work limit 2e11, the default gap of 1e-4) it solves 98 against 96 (supportcase18 and supportcase26
gained, none lost), with no wrong answer, and 168 of the 240 runs are identical. This comparison
did not include the 63 instances of the first section.

v0.19.0 (ten switches that make popso faster, most of them on common kinds of model, eight more rare kinds recognised,
and ten corrections), over seeds 1, 2 and 3 on the same Linux server, solved 111, 109 and 106 against v0.18.0's 98, 98
and 96 (326 of 720 runs against 292), shifted geometric mean 32.5 s against 45.1 s: 0.727 (90% interval 0.653-0.802),
no wrong answer. One answer (rocI-4-11, seed 1) is counted as within the feasibility tolerance, as v0.18.0's is.
Thirteen models are solved by the new version only (34 of their 39 runs); on the other 227 it is 0.862 (90% interval
0.810-0.913), with 292 runs solved by each. That run measured the release candidate before five switches for continuous
quadratic models went on; in deterministic runs the release searches all 240 models as that candidate did. In
deterministic runs of all 240 against v0.18.0 (one seed, 2 threads, work limit 2e11, the default gap of 1e-4) it solves
108 against 96, none lost, with no wrong answer. This comparison did not include the 63 instances of the first section;
v0.19.0's run on them is in ["popso over time"](#popso-over-time).

v0.20.0 (what strong branching proves is kept, stronger cuts for very long covering constraints, two rare kinds of model
recognised, and four corrections), over seeds 1, 2 and 3 on the same Linux server, solved 112, 112 and 112 against
v0.19.0's 110, 111 and 110 (336 of 720 runs against 331), shifted geometric mean 31.1 s against 32.3 s: 0.962 (90%
interval 0.914-0.998), no wrong answer. Three newly solved models carry all of the gain: neos-1456979,
neos-2746589-doon and ns1952667, solved on every seed in 1 to 10 s, and by v0.19.0 on none. Their two kinds of structure
are the ones that v0.20.0 recognises, and these three are the models the two methods were developed on. On the other 237
it is the same time (1.003, 90% interval 0.994-1.011), with 327 runs solved against 331. In deterministic runs of all 240
(seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) it solves 346 of 720 runs against 331, no model
lost on every seed, with no wrong answer. The 63 instances of the first section, the hard, the generated and the quadratic
instances were not timed again.

v0.21.0 (a solution that v0.20.0 could lose at the time limit is kept, and less repeated work on models with
second-order cones and integer variables), over seeds 1, 2 and 3 on the same Linux server, solved 112, 113 and 110
against v0.20.0's 111, 113 and 112 (335 of 720 runs against 336), shifted geometric mean 30.9 s against 30.8 s: the same
time (1.003, 90% interval 0.996-1.009), no wrong answer. Neither change was expected to make a difference on this set: in
deterministic runs of all 240 (seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) both versions solve
the same 346 of 720 runs, with no wrong answer. On 64 CBLIB models on which the second change acts, timed in the same way
at 4 threads, v0.21.0 takes 0.955 of v0.20.0's time (90% interval 0.911-0.991) and solves 130 of 192 runs against 131.
The gain is on the 30 of them that the change was developed on (0.912, 0.835-0.976); on the 34 others there is none
(0.995, 0.966-1.025). The 63 instances of the first section, the hard and the generated instances and the tables on
quadratic models were not timed again.

v0.22.0 (fewer NUMERIC answers and less work on models with second-order cones and integer variables, a work limit that
ends such solves too, and both LP methods on large root LPs in deterministic runs), over seeds 1, 2 and 3 on the same
Linux server, solved 112, 112 and 113 against v0.21.0's 113, 112 and 114 (337 of 720 runs against 339), shifted
geometric mean 30.9 s against 30.8 s: the same time (1.001, 90% interval 0.991-1.011), no wrong answer. In deterministic
runs of all 240 (seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) it solves 349 of 720 runs against
346, with no wrong answer and none lost; triptim1 is new, on all three seeds. On 64 CBLIB models, timed in the same way at
4 threads, v0.22.0 takes 0.883 of v0.21.0's time (90% interval 0.815-0.940) and solves 135 of 192 runs against 129. On
the 30 of them that the changes were developed on it is 0.817 (0.708-0.926), and on the 34 others 0.945 (0.906-0.988).
The 63 instances of the first section, the hard and the generated instances and the tables on quadratic models were not
timed again.

v0.23.0 (one guided dive at a root that already has a solution, rows of binaries that exclude each other merged in
presolve, and two steps ended that could run on for minutes), over seeds 1, 2 and 3 on the same Linux server, solved
114, 113 and 114 against v0.22.0's 112, 112 and 113 (341 of 720 runs against 337), shifted geometric mean 30.8 s for
both: the same time (1.001, 90% interval 0.989-1.014), no wrong answer. On the 179 models whose search differs from
v0.22.0's in the deterministic runs it is 0.998 (0.984-1.016). neos-933966 takes about three times as long on every seed
(33 to 41 s against 9 to 14 s). In deterministic runs of all 240 (seeds 1, 2 and 3, 2 threads, work limit 2e11, the
default gap of 1e-4) both versions solve 349 of 720 runs, with no wrong answer and no model lost on every seed. On 64
CBLIB models, timed in the same way at 4 threads, v0.23.0 takes the same time as v0.22.0 (0.999, 90% interval
0.989-1.009) and solves 133 of 192 runs against 132. The 63 instances of the first section, the hard and the generated
instances and the tables on quadratic models were not timed again.

v0.24.0 (a clause learner that proves pure integer models beside the tree, and a default memory limit of half the
machine's memory), over seeds 1, 2 and 3 on the same Linux server, solved 119, 115 and 116 against v0.23.0's 118, 112 and
115 (350 of 720 runs against 345), shifted geometric mean 29.7 s against 30.1 s: 0.986 (90% interval 0.965-1.003), no
wrong answer. Three newly solved models carry the difference: bnatt400, bnatt500 and lectsched-5-obj, which v0.24.0
solves on 8 of 9 runs and v0.23.0 on none. Without them it is the same time (0.999, 90% interval 0.988-1.008), with 342
runs solved against 345. On the 57 models where the clause learner runs in the deterministic runs it is 0.930
(0.853-0.996), and on the 165 where it cannot run, so that both versions do the same search, 1.004 (0.995-1.012). Both
versions ran with a memory limit of 8192 MB, so the new default limit is not part of this comparison. In deterministic
runs of all 240 (seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) v0.24.0 solves 356 of 720 runs
against 349, with no wrong answer and no model lost on every seed. This comparison did not include the 63 instances of the
first section, whose v0.24.0 run is described there. The hard and the generated instances, the 64 CBLIB models and the
tables on quadratic models were not timed again.

v0.25.0 (with several threads fewer of them wait beside a sub-MIP and at the root, and a restarted root's first LP ends
with another clean-up), over seeds 1, 2 and 3 on the same Linux server at 4 threads, solved 113, 116 and 115 against
v0.24.0's 113, 115 and 116 (344 of 720 runs for both), shifted geometric mean 30.0 s against 30.6 s: 0.980 (90% interval
0.971-0.989), no wrong answer. On the 30 models where v0.23.0's root or its threads waited it is 0.898 (0.855-0.945), on
the other 210 it is 0.993 (0.986-0.999). At 8 threads the two were compared on 71 of the 240 models, seeds 1 and 2, one run
at a time: v0.25.0 takes 0.937 of v0.24.0's time (90% interval 0.903-0.970; 15.5 s against 16.6 s) and solves 117 of 142
runs against 116, no wrong answer. The 71 were chosen by v0.23.0's runs at 4 threads: the 56 that it solves on at least
two of three seeds and that take it 5 s or more, and the 15 with the smallest gaps of those that it solves on no seed. The
gain at 8 threads is on the same 30 models, which are all among the 71 (0.855, 0.803-0.910); on the other 41 it
is the same time (1.001, 0.970-1.035). The two changes for threads were tried on these 30 models and on the same seeds
before the release, so neither gain is confirmed on new data. In deterministic runs of all 240 (seeds 1, 2 and 3, 2
threads, work limit 2e11, the default gap of 1e-4) v0.25.0 solves 359 of 720 runs against 356, with no wrong answer and
no run lost. The 63 instances of the first section, the hard and the generated instances, the 64 CBLIB models and the
tables on quadratic models were not timed again.

v0.26.0 (a model that falls into independent parts after presolve is solved part by part), over seeds 1, 2 and 3 on the
same Linux server at 4 threads, solved 121, 119 and 115 against v0.25.0's 121, 117 and 114 (355 of 720 runs against 352),
shifted geometric mean 28.0 s against 28.3 s: 0.991 (90% interval 0.979-1.002), no wrong answer. It splits three of the
240 models: n5-3, neos-2746589-doon and neos-5052403-cygnet, which is new on all three seeds. On the other 237 it is the
same time (0.994, 0.984-1.004), and each solves 346 of 711 runs. On 13 MIPLIB 2017 models that are split, most of them not
among the 240 (the same machine, 4 threads, seeds 1 to 3, a time limit of 300 s), v0.26.0 solves all 39 runs and v0.25.0
28: neos-3075395-nile, neos-4703857-ahuroa and neos-5052403-cygnet are solved on every seed instead of none, nsa on every
seed instead of one, in at most 1 s instead of 252 s, and the other nine by both. The change was found and built on such
models, so this shows where it helps and not how often. In deterministic runs of all 240 (seeds 1, 2 and 3, 2 threads,
work limit 2e11, the default gap of 1e-4) v0.26.0 solves 362 of 720 runs against 359, with no wrong answer and no run
lost. The versions were not compared at 8 threads. The 63 instances of the first section, the hard and the generated
instances, the 64 CBLIB models and the tables on quadratic models were not timed again.

v0.27.0 (six small defaults, each of which acts on few models), over seeds 1, 2 and 3 on the same Linux server at 4
threads, solved 115, 116 and 114 against v0.26.0's 113, 117 and 116 (345 of 720 runs against 346), shifted geometric mean
29.2 s against 29.7 s: 0.985 (90% interval 0.948-1.008), no wrong answer. The difference in time is one model: bppc4-08 is
solved on every seed in less than 1 s, and by v0.26.0 on none in 120 s. On the other 239 it is the same time (1.004,
0.997-1.011), with 342 of 717 runs solved against 346; seven are lost there and three gained, which is within chance.
v0.26.0 itself solves 346 runs here and solved 355 in its own measurement on the same seeds. In deterministic runs of all
240 (seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) v0.27.0 solves 365 of 720 runs against 362,
with no wrong answer and no run lost; the three new ones are bppc4-08. That change was found and built on this model, so
it shows where it helps and not how often. The versions were not compared at 8 threads. The 63 instances of the first
section, the hard and the generated instances, the 64 CBLIB models and the tables on quadratic models were not timed again.

v0.28.0 (six more small defaults, each of which acts on few models), over seeds 1, 2 and 3 on the same Linux server at 4
threads, solved 120 on each seed against v0.27.0's 116, 114 and 118 (360 of 720 runs against 348), shifted geometric mean
28.3 s against 29.2 s: 0.969 (90% interval 0.945-0.991), no wrong answer. All of the time saved is on six models: sct2 and
neos-4300652-rahue, which v0.27.0 solves on no seed in 120 s and v0.28.0 on all three in 8 to 22 s, and mas74, mas76,
mcsched and roll3000. On the other 234 it is the same time (0.999, 0.993-1.006), with 342 of 702 runs solved against 338;
one is lost there and five gained, which is within chance. In deterministic runs of all 240 (seeds 1, 2 and 3, 2 threads,
work limit 2e11, the default gap of 1e-4) v0.28.0 solves 371 of 720 runs against 365, with no wrong answer and no run lost;
the six new ones are sct2 and neos-4300652-rahue. The changes were found and tried on models of this set, and the split into
six and 234 models was made after the result was known, so this shows where they help and not how often: on models outside
the set the gain can be smaller or none. The versions were not compared at 8 threads. The 63 instances of the first section,
the hard and the generated instances, the 64 CBLIB models and the tables on quadratic models were not timed again.

v0.29.0 (seventeen more small defaults, each of which acts on few models), over seeds 1, 2 and 3 on the same Linux server at
4 threads, solved 122, 119 and 125 against v0.28.0's 122, 118 and 120 (366 of 720 runs against 360), shifted geometric mean
27.7 s against 28.5 s: 0.976 (90% interval 0.952-0.995), no wrong answer. Most of the time saved is on two models:
neos-631710, which v0.28.0 solves on one seed in 88 s and v0.29.0 on all three in 9 to 11 s, and neos-3381206-awhea, which
takes 0.2 s instead of 2.5 to 10 s. On the other 238 there is no clear difference (0.992, 0.984-1.001), with 360 of 714
runs solved against 356; three are lost there and seven gained, which is within chance. In deterministic runs of all 240
(seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) v0.29.0 solves 374 of 720 runs against 371, with no
wrong answer; four are gained, two of them neos-631710, and one is lost. The split into two and 238 models was made after
the result was known, and some of the changes were tried on models of this set, so this shows where they help and not how
often: on models outside the set the gain can be smaller or none. The versions were not compared at 8 threads. The 63
instances of the first section, the hard and the generated instances, the 64 CBLIB models and the tables on quadratic models
were not timed again.

v0.30.0 (eighteen more defaults: cures of wrong answers on quadratic models, proofs for a few models and less work in
places), over seeds 1, 2 and 3 on the same Linux server at 4 threads, solved 121 on each seed against v0.29.0's 120, 120
and 122 (363 of 720 runs against 362), shifted geometric mean 27.5 s against 28.0 s: 0.985 (90% interval 0.957-1.005),
no wrong answer. The interval contains 1, so no gain in time is shown. One model moves the figure: neos-3988577-wolgan,
which has no solution, ends INFEASIBLE in 2.5 to 3.1 s on all three seeds, and v0.29.0 does not end on it in 120 s. On
the other 239, a split made after the result was known, the two take the same time (0.999, 0.990-1.007), with 360 of 717
runs solved against 362; six are lost there and four gained, which is within chance. In deterministic runs of all 240
(seeds 1, 2 and 3, 2 threads, work limit 2e11, the default gap of 1e-4) v0.30.0 solves 377 of 720 runs against 374, with
no wrong answer; the three new ones are neos-3988577-wolgan on each seed, and none is lost. The 374 runs that both solve
take the same work. The versions were not compared at 8 threads. The 63 instances of the first section, the hard and the
generated instances, the 64 CBLIB models and the tables on quadratic models were not timed again.

## Generated instances

163 models from random families of increasing size
([`benchmarks/instances/`](benchmarks/instances), produced by
[`benchmarks/generators/`](benchmarks/generators)):
- scheduling and lot-sizing (job shop, lot sizing, time-indexed);
- routing and networks (TSP, CVRP, fixed-charge network design, transport);
- combinatorial models (knapsack, multi-dimensional knapsack, set cover and packing, bin
  packing, generalized assignment, subset sum, pigeonhole);
- facility location (CFLP);
- random LPs and MILPs;
- models with logical constraints: minimum lot sizes with semi-continuous variables
  (`semilot`), networks with piecewise-linear costs, plant closing and single sourcing via
  SOS1/SOS2, indicator and semi-continuous constraints (`pwlnet`), and single-machine
  scheduling with indicator disjunctions (`indsched`);
- convex quadratic programs: portfolio optimization (`portfolio`), constrained least squares
  (`lsq`), and the MIQPs cardinality-constrained portfolio (`miqpport`), random
  convex MIQPs (`miqprand`) and production targets in squares of integers (`sqtrack`);
- convex quadratic constraints (since v0.8): portfolios with a risk constraint and cardinality
  limits (`portqc`) and random convex MIQCQPs (`qcrand`);
- hand-written LP/MIP edge cases (infeasible, unbounded, degenerate, empty rows, free
  variables, objective sense).

This run: popso v0.19.0, HiGHS 1.15.1, SCIP 10.0, all with 1 thread and counted at 120 s; the HiGHS and SCIP times are from
earlier runs on the same machine, some with a longer limit (an answer after 120 s counts as unsolved). HiGHS cannot read the 8 models with SOS or indicator constraints and has
no MIQP solver and no quadratic constraints; its counts are over the other 130 models. Three MIQPs and two models with
quadratic constraints (portqc_large_1, qcrand_large_1) have no proven reference
optimum; popso's optimal answers there are consistent with the known bounds and count as solved.

![Generated instances: instances solved vs. time](docs/generated.svg)

| solver | solved | shifted geomean (s) |
|---|---|---|
| popso v0.19.0 | 161/163 | 0.6 |
| HiGHS 1.15.1 | 125/130 | 1.3 |
| SCIP 10.0 | 145/163 | 2.1 |

The popso numbers are one run with seed 0; none of its answers was wrong. popso v0.19.0 leaves gap_hard_1 and
qcrand_hard_1 unsolved (SCIP 10.0 solves neither; HiGHS 1.15.1 times out on gap_hard_1 and does not read qcrand_hard_1).
Two of the models that count as unsolved for HiGHS and SCIP, lpsanity_negative_ub_0 and lpsanity_mip_negative_ub_0, are
no time limits, although the table below shows them as TL: MPS readers differ on what a negative upper bound without a
lower bound means, and the reference answer, derived by hand, uses the reading that popso follows.

With popso v0.19.0 the `sqtrack` models take 0.02-0.14 s each (the squares as a MILP with tangent rows), and the
quadratic-constraint families `portqc` and `qcrand` at most 0.3 s up to the large ones and 4.1 s on portqc_hard_1 (SCIP
10.0 reaches no proven optimum within the limit on portqc_large_1, portqc_hard_1 and qcrand_large_1). The `tsp` models take
at most 2.4 s because popso, since v0.19.0, recognises the order constraints of their formulation and adds subtour cuts; with
these cuts switched off, popso v0.19.0 needs 29 s for tsp_large_1 and 27 s for tsp_hard_1. Without the five `tsp` models the
shifted geometric means are 0.6 s (popso v0.19.0), 1.2 s (HiGHS 1.15.1, on the models it reads) and 2.0 s (SCIP 10.0).

popso's run shared the machine with other work, at low priority: the load average was between 6 and 15 on the 12 cores. Its
times are therefore rather too long than too short.

<details><summary>Per instance (seconds; TL = time limit; bold = fastest)</summary>

| instance | popso v0.19.0 | HiGHS 1.15.1 | SCIP 10.0 |
|---|---|---|---|
| binpack_hard_1 | 16.1 | 26.8 | **3.1** |
| binpack_large_1 | **0.0** | 0.1 | 0.3 |
| binpack_medium_1 | 0.0 | **0.0** | 0.0 |
| binpack_small_1 | 0.0 | 0.0 | **0.0** |
| binpack_tiny_1 | 0.0 | 0.0 | **0.0** |
| cflp_hard_1 | 56.4 | **47.7** | TL |
| cflp_large_1 | 44.6 | **25.7** | TL |
| cflp_medium_1 | 6.1 | **6.0** | 8.3 |
| cflp_small_1 | **0.1** | 0.8 | 0.6 |
| cflp_tiny_1 | 0.0 | 0.0 | **0.0** |
| cvrp_large_1 | **2.7** | 9.0 | 10.5 |
| cvrp_medium_1 | **0.8** | 1.2 | 2.1 |
| cvrp_small_1 | **0.1** | 0.1 | 0.1 |
| cvrp_tiny_1 | 0.0 | 0.0 | **0.0** |
| gap_hard_1 | TL | TL | TL |
| gap_large_1 | **8.1** | 12.6 | 82.4 |
| gap_medium_1 | **1.0** | 12.1 | 5.1 |
| gap_small_1 | **0.1** | 0.6 | 0.4 |
| gap_tiny_1 | 0.0 | 0.0 | **0.0** |
| indsched_large_1 | 0.3 | - | **0.0** |
| indsched_medium_1 | 0.0 | - | **0.0** |
| indsched_small_1 | 0.0 | - | **0.0** |
| indsched_tiny_1 | 0.0 | - | **0.0** |
| jobshop_hard_1 | **4.8** | 17.2 | 37.1 |
| jobshop_large_1 | **6.7** | 25.4 | 28.2 |
| jobshop_medium_1 | 0.4 | **0.3** | 8.0 |
| jobshop_small_1 | 0.2 | **0.0** | 0.5 |
| jobshop_tiny_1 | 0.0 | 0.0 | **0.0** |
| knapsack_large_1 | **0.0** | 0.1 | 0.3 |
| knapsack_medium_1 | 0.0 | 0.0 | **0.0** |
| knapsack_small_1 | 0.0 | 0.0 | **0.0** |
| knapsack_tiny_1 | 0.0 | 0.0 | **0.0** |
| lotsize_hard_1 | **14.2** | 92.7 | 82.1 |
| lotsize_large_1 | **5.2** | 11.9 | 14.9 |
| lotsize_medium_1 | **2.4** | 6.6 | 6.9 |
| lotsize_small_1 | **0.2** | 0.3 | 0.5 |
| lotsize_tiny_1 | 0.0 | 0.0 | **0.0** |
| lpsanity_beale_cycling_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_degenerate_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_dual_degenerate_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_empty_col_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_empty_row_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_empty_row_infeasible_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_extra_free_row_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_feasible_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_fixed_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_fixed_format_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_freevars_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_illscaled_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_inconsistent_eq_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_infeasible_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_infeasible_bounds_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_klee_minty_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_mip_equality_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_knapsack_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_marker_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_marker_defaults_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_mixed_bounds_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_negative_ub_0 | **0.0** | TL | TL |
| lpsanity_mip_parity_infeasible_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_mip_unbounded_0 | 0.0 | **0.0** | 0.1 |
| lpsanity_negative_lb_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_negative_ub_0 | **0.0** | TL | TL |
| lpsanity_objoffset_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_objsense_inline_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_objsense_maximize_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_ranges_0 | 0.0 | **0.0** | 0.0 |
| lpsanity_redundant_eq_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_unbounded_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_unbounded_free_0 | 0.0 | 0.0 | **0.0** |
| lpsanity_upper_only_0 | 0.0 | 0.0 | **0.0** |
| lsq_large_1 | **1.3** | 2.0 | TL |
| lsq_medium_1 | **0.1** | 0.1 | TL |
| lsq_small_1 | 0.0 | **0.0** | 0.3 |
| lsq_tiny_1 | 0.0 | **0.0** | 0.0 |
| miqpport_hard_1 | **0.9** | - | TL |
| miqpport_large_1 | **0.3** | - | 13.4 |
| miqpport_medium_1 | **0.1** | - | 1.2 |
| miqpport_small_1 | **0.0** | - | 0.6 |
| miqpport_tiny_1 | **0.0** | - | 0.1 |
| miqprand_hard_1 | **2.7** | - | TL |
| miqprand_large_1 | **0.4** | - | TL |
| miqprand_medium_1 | **0.0** | - | 35.6 |
| miqprand_small_1 | **0.0** | - | TL |
| miqprand_tiny_1 | **0.0** | - | 0.1 |
| mkp_hard_1 | **4.9** | 43.9 | 22.6 |
| mkp_large_1 | **0.8** | 4.5 | 3.1 |
| mkp_medium_1 | **0.6** | 2.3 | 4.7 |
| mkp_small_1 | **0.0** | 0.1 | 0.1 |
| mkp_tiny_1 | 0.0 | 0.0 | **0.0** |
| netdesign_hard_1 | **8.8** | 30.9 | 36.4 |
| netdesign_large_1 | **0.3** | 5.4 | 4.1 |
| netdesign_medium_1 | **0.1** | 0.4 | 1.2 |
| netdesign_small_1 | 0.0 | 0.0 | **0.0** |
| netdesign_tiny_1 | 0.0 | 0.0 | **0.0** |
| pigeon_large_1 | 0.0 | **0.0** | 0.2 |
| pigeon_medium_1 | 0.0 | **0.0** | 0.1 |
| pigeon_small_1 | 0.0 | **0.0** | 0.0 |
| pigeon_tiny_1 | 0.0 | 0.0 | **0.0** |
| portfolio_large_1 | 0.1 | **0.0** | 1.2 |
| portfolio_medium_1 | 0.1 | **0.0** | 7.9 |
| portfolio_small_1 | 0.0 | **0.0** | 0.0 |
| portfolio_tiny_1 | 0.0 | **0.0** | 0.0 |
| portqc_hard_1 | **4.1** | - | TL |
| portqc_large_1 | **0.1** | - | TL |
| portqc_medium_1 | **0.1** | - | 1.0 |
| portqc_small_1 | **0.0** | - | 0.4 |
| portqc_tiny_1 | 0.0 | - | **0.0** |
| pwlnet_large_1 | **1.4** | - | 5.1 |
| pwlnet_medium_1 | **0.1** | - | 0.2 |
| pwlnet_small_1 | 0.0 | - | **0.0** |
| pwlnet_tiny_1 | 0.0 | - | **0.0** |
| qcrand_hard_1 | TL | - | TL |
| qcrand_large_1 | **0.3** | - | TL |
| qcrand_medium_1 | **0.0** | - | 0.4 |
| qcrand_small_1 | **0.0** | - | 0.2 |
| qcrand_tiny_1 | 0.0 | - | **0.0** |
| randlp_large_1 | **15.2** | 39.9 | 65.1 |
| randlp_medium_1 | 0.0 | **0.0** | 0.5 |
| randlp_small_1 | 0.0 | **0.0** | 0.0 |
| randmilp_hard_1 | **52.4** | TL | 71.9 |
| randmilp_large_1 | **8.4** | 25.3 | 21.2 |
| randmilp_medium_1 | **0.2** | 0.2 | 0.2 |
| randmilp_small_1 | 0.0 | 0.0 | **0.0** |
| randmilp_tiny_1 | 0.0 | 0.0 | **0.0** |
| semilot_large_1 | 1.9 | **1.3** | TL |
| semilot_medium_1 | 0.1 | 0.1 | **0.0** |
| semilot_small_1 | 0.0 | 0.0 | **0.0** |
| semilot_tiny_1 | 0.0 | 0.0 | **0.0** |
| setcover_hard_1 | **0.5** | 2.7 | 3.8 |
| setcover_large_1 | **0.5** | 2.4 | 4.2 |
| setcover_medium_1 | **0.1** | 1.1 | 0.7 |
| setcover_small_1 | 0.0 | 0.0 | **0.0** |
| setcover_tiny_1 | 0.0 | 0.0 | **0.0** |
| setpack_hard_1 | **37.2** | TL | TL |
| setpack_large_1 | **2.3** | 9.9 | 8.5 |
| setpack_medium_1 | **0.1** | 1.1 | 1.0 |
| setpack_small_1 | 0.0 | 0.0 | **0.0** |
| setpack_tiny_1 | 0.0 | 0.0 | **0.0** |
| sqtrack_hard_1 | **0.1** | - | 1.8 |
| sqtrack_large_1 | **0.0** | - | 0.3 |
| sqtrack_medium_1 | **0.0** | - | 0.0 |
| sqtrack_small_1 | **0.0** | - | 1.7 |
| sqtrack_tiny_1 | **0.0** | - | 0.0 |
| subsetsum_medium_1 | **1.3** | 3.6 | 3.9 |
| subsetsum_small_1 | **0.0** | 0.0 | 0.0 |
| timeidx_hard_1 | **11.0** | 18.0 | 34.3 |
| timeidx_large_1 | **3.6** | 11.9 | 27.0 |
| timeidx_medium_1 | 0.4 | 1.1 | **0.3** |
| timeidx_small_1 | 0.1 | 0.0 | **0.0** |
| timeidx_tiny_1 | 0.0 | 0.0 | **0.0** |
| transinf_medium_1 | 0.0 | 0.0 | **0.0** |
| transinf_small_1 | 0.0 | 0.0 | **0.0** |
| transport_large_1 | **0.1** | 0.4 | 2.7 |
| transport_medium_1 | 0.0 | **0.0** | 0.0 |
| transport_small_1 | 0.0 | **0.0** | 0.0 |
| tsp_hard_1 | **2.4** | 106.1 | TL |
| tsp_large_1 | **0.1** | 68.9 | 115.1 |
| tsp_medium_1 | **0.0** | 6.3 | 3.7 |
| tsp_small_1 | **0.0** | 0.4 | 0.3 |
| tsp_tiny_1 | 0.0 | 0.0 | **0.0** |
| unbdmilp_medium_1 | 0.0 | **0.0** | 0.2 |
| unbdmilp_small_1 | 0.0 | **0.0** | 0.0 |

</details>

## Quadratic constraints and cones (QPLIB, CBLIB)

popso solves models with quadratic constraints and second-order cones since v0.8. This section shows popso v0.19.0,
SCIP 10.0 and HiGHS 1.15.1 on public libraries:

- [QPLIB](https://qplib.zib.de) (CC BY 4.0), converted from its LP files with
  [`benchmarks/tools/qplib.py`](benchmarks/tools/qplib.py). Each conversion is checked with QPLIB's
  published solution point, which must be feasible with the published objective. The sets are:
  - the 27 convex QCQP / MIQCQP instances (13 continuous, 14 mixed-integer);
  - 17 convex QPs;
  - 17 convex MIQPs;
  - the 128 nonconvex instances whose variables are all binary (classes QBL, QBN, LBQ, QBQ).
    popso linearizes their products exactly.
- [CBLIB](https://cblib.zib.de): 157 mixed-integer second-order cone programs, converted from CBF
  with [`benchmarks/tools/cblib.py`](benchmarks/tools/cblib.py).

Setup:
- Machine: AMD EPYC 4465P (12 cores, 24 hardware threads, Linux).
- popso v0.19.0: 1 thread, 120 s, gap 1e-6, one run per instance, up to twelve at a time. Other measurements ran on the
  machine at the same time (mostly 12 to 20 busy threads in all).
- SCIP 10.0: 1 thread, 300 s, feasibility tolerance 1e-9, from an earlier session with six to eight runs at a time; a SCIP
  time counts as solved if it is at most 120 s.
- HiGHS 1.15.1 has no quadratic constraints; it appears only on the QPs (1 thread, 300 s, six runs at a time, also
  earlier).
- Every returned point is verified. Quadratic rows are checked to 1e-6, scaled by their terms'
  magnitude; a cone is checked by the distance in its norm form, so a point near a cone's tip
  cannot use the squared form's looser tolerance. Reference points that fail this check (SCIP's on
  some cones) are dropped.
- Six references carry a wider comparison tolerance, with a note: models where the 1e-6
  feasibility tolerance itself moves the optimum, such as cones of radius 7e-4.

![Quadratic constraints and cones: instances solved vs. time](docs/quadratic.svg)

| set | instances | popso v0.19.0 solved (geomean s) | SCIP 10.0 | HiGHS 1.15.1 |
|---|---|---|---|---|
| QPLIB convex QCQP / MIQCQP | 27 | 21 (9.3) | 6 (90.2) | - |
| QPLIB convex QP | 17 | 15 (4.1) | 0 (120.0) | 7/17 (45.1) |
| QPLIB convex MIQP | 17 | 4 (45.4) | 0 (120.0) | - |
| QPLIB nonconvex over binaries | 128 | 42 (47.5) | 8 (113.5) | - |
| CBLIB MISOCP | 157 | 113 (13.1) | 87 (23.5) | - |
| **all** | 346 | **195** (20.9) | 101 (55.2) | |

Shifted geometric means of the run times: shift 1 s, an unsolved instance counts as 120 s.

Notes (popso v0.19.0 unless another version is named):
- **Against v0.9.0,** the version shown here before (196 solved, 20.3 s): v0.19.0 solves 7 instances that v0.9.0 did not
  and misses 8 that it solved, all 8 in CBLIB. Six of these reach the time limit (`clay0305h`, `clay0305m`, `no7_ar5_1`,
  `shortfall_50_3`, `slay10h`, `sssd-strong-25-8`). On the other two, `flay04m` and `sssd-strong-15-4`, v0.19.0 stops with
  the status NUMERIC: it returns a verified solution but does not claim that it is optimal. They count as unsolved.
- **Continuous QCQPs:** the conic interior-point method solves QPLIB's 13 continuous convex QCQPs
  in 0.1 to 13 s each; SCIP solves 1 of them within 300 s (verified).
- **Quadratic knapsack rows (QPLIB class LMC):** one dense quadratic row over binaries. Linearized
  exactly, it is solved as a MILP; popso solves 8 of 12 within 120 s, SCIP 5 (6 within 300 s).
- **Nonconvex models over binaries:** with 300 s and 4 threads, a development version of popso
  shortly before v0.8.0 proved 47 of the 128 optimal and SCIP 10.0 proved 13 (1 thread); v0.19.0 was not run at these
  settings. In that run the objectives were equal where both finished, and equal to QPLIB's; where neither
  finished, popso's solution was better on 68 of 70. The 42 objectives of v0.19.0's run in the table equal QPLIB's too.
- **CBLIB:** by family, popso solves more instances than SCIP in 10 of the 25 families and fewer
  in 4: the layout families `no7` and `o7` (with `o8` and `o9`), `shortfall` and `sssd-strong`. v0.8 solved 108 of the 157,
  v0.9.0 117 and v0.19.0 solves 113. Since v0.9 the presolve for quadratic models turns the `uflquad-nopsc`
  constraints into their perspective cones, and integral points are completed by the conic method with the integers fixed.
- **QPs:** popso tries the conic method first and falls back to the QP barrier. SCIP finishes none
  of the 17 within 300 s; HiGHS finishes 7, with the same objectives where both finish (to 1e-5).

<details><summary>Per instance (seconds; TL = time limit; NUM = stopped with status NUMERIC; - = no reference run)</summary>

| instance | set | popso v0.19.0 | SCIP 10.0 | HiGHS 1.15.1 |
|---|---|---|---|---|
| QPLIB_10001 | QCQP | **1.3** | 13.7 | - |
| QPLIB_10002 | QCQP | **17.9** | 41.7 | - |
| QPLIB_10003 | QCQP | 50.5 | TL | - |
| QPLIB_10004 | QCQP | TL | TL | - |
| QPLIB_10005 | QCQP | TL | TL | - |
| QPLIB_10006 | QCQP | TL | TL | - |
| QPLIB_10007 | QCQP | TL | TL | - |
| QPLIB_10008 | QCQP | **24.1** | 96.9 | - |
| QPLIB_10009 | QCQP | **16.9** | 25.4 | - |
| QPLIB_10010 | QCQP | 15.5 | **14.9** | - |
| QPLIB_10011 | QCQP | 58.5 | TL | - |
| QPLIB_10012 | QCQP | 32.3 | TL | - |
| QPLIB_2456 | QCQP | 0.4 | TL | - |
| QPLIB_2468 | QCQP | 1.5 | TL | - |
| QPLIB_2482 | QCQP | 0.1 | TL | - |
| QPLIB_2519 | QCQP | 0.2 | TL | - |
| QPLIB_2626 | QCQP | 0.7 | TL | - |
| QPLIB_2676 | QCQP | **0.1** | 57.8 | - |
| QPLIB_2784 | QCQP | 0.2 | TL | - |
| QPLIB_2862 | QCQP | 6.8 | TL | - |
| QPLIB_3029 | QCQP | 0.2 | TL | - |
| QPLIB_3088 | QCQP | 0.2 | TL | - |
| QPLIB_3105 | QCQP | 4.4 | TL | - |
| QPLIB_3185 | QCQP | 1.8 | TL | - |
| QPLIB_3312 | QCQP | 12.6 | TL | - |
| QPLIB_3678 | QCQP | TL | TL | - |
| QPLIB_7579 | QCQP | TL | TL | - |
| QPLIB_10034 | QP | 25.8 | - | TL |
| QPLIB_10038 | QP | 44.9 | - | TL |
| QPLIB_8495 | QP | 1.4 | - | TL |
| QPLIB_8500 | QP | TL | - | TL |
| QPLIB_8515 | QP | 0.2 | - | TL |
| QPLIB_8559 | QP | **16.5** | - | 30.5 |
| QPLIB_8567 | QP | **18.6** | - | 28.0 |
| QPLIB_8602 | QP | TL | - | TL |
| QPLIB_8616 | QP | **0.2** | - | 26.0 |
| QPLIB_8785 | QP | 4.0 | - | TL |
| QPLIB_8790 | QP | 0.4 | - | TL |
| QPLIB_8792 | QP | **0.3** | - | 3.1 |
| QPLIB_8845 | QP | 0.2 | - | TL |
| QPLIB_8906 | QP | 0.6 | - | **0.2** |
| QPLIB_8938 | QP | **0.2** | - | 76.0 |
| QPLIB_8991 | QP | **0.2** | - | 2.0 |
| QPLIB_9002 | QP | 1.4 | - | TL |
| QPLIB_10050 | MIQP | 0.3 | TL | - |
| QPLIB_10056 | MIQP | 0.2 | TL | - |
| QPLIB_10069 | MIQP | 0.1 | TL | - |
| QPLIB_3547 | MIQP | TL | TL | - |
| QPLIB_3694 | MIQP | TL | TL | - |
| QPLIB_3698 | MIQP | TL | TL | - |
| QPLIB_3708 | MIQP | 9.7 | TL | - |
| QPLIB_3792 | MIQP | TL | TL | - |
| QPLIB_3861 | MIQP | TL | TL | - |
| QPLIB_3871 | MIQP | TL | TL | - |
| QPLIB_3913 | MIQP | TL | TL | - |
| QPLIB_3980 | MIQP | TL | TL | - |
| QPLIB_4270 | MIQP | TL | TL | - |
| QPLIB_5527 | MIQP | TL | TL | - |
| QPLIB_5543 | MIQP | TL | TL | - |
| QPLIB_5577 | MIQP | TL | TL | - |
| QPLIB_5924 | MIQP | TL | TL | - |
| QPLIB_0067 | binary | 25.1 | **14.3** | - |
| QPLIB_0633 | binary | TL | TL | - |
| QPLIB_0752 | binary | TL | TL | - |
| QPLIB_10040 | binary | 0.2 | TL | - |
| QPLIB_10041 | binary | 2.1 | TL | - |
| QPLIB_10042 | binary | 0.1 | TL | - |
| QPLIB_10043 | binary | 0.4 | TL | - |
| QPLIB_10044 | binary | 1.0 | TL | - |
| QPLIB_10045 | binary | 2.5 | TL | - |
| QPLIB_10046 | binary | 0.2 | TL | - |
| QPLIB_10047 | binary | 2.1 | TL | - |
| QPLIB_10048 | binary | 59.0 | TL | - |
| QPLIB_10049 | binary | 2.1 | TL | - |
| QPLIB_10051 | binary | 2.2 | TL | - |
| QPLIB_10052 | binary | 1.1 | TL | - |
| QPLIB_10053 | binary | 1.1 | TL | - |
| QPLIB_10054 | binary | 28.8 | TL | - |
| QPLIB_10055 | binary | 1.1 | TL | - |
| QPLIB_10057 | binary | 1.5 | TL | - |
| QPLIB_10058 | binary | 85.7 | TL | - |
| QPLIB_10059 | binary | TL | TL | - |
| QPLIB_10060 | binary | 0.5 | TL | - |
| QPLIB_10061 | binary | TL | TL | - |
| QPLIB_10062 | binary | 2.4 | TL | - |
| QPLIB_10063 | binary | TL | TL | - |
| QPLIB_10064 | binary | 2.4 | TL | - |
| QPLIB_10065 | binary | 1.3 | TL | - |
| QPLIB_10066 | binary | 0.5 | TL | - |
| QPLIB_10067 | binary | 0.6 | TL | - |
| QPLIB_10068 | binary | TL | TL | - |
| QPLIB_10070 | binary | TL | TL | - |
| QPLIB_10071 | binary | 0.3 | TL | - |
| QPLIB_10072 | binary | 0.4 | TL | - |
| QPLIB_10073 | binary | 0.6 | TL | - |
| QPLIB_10074 | binary | 9.4 | TL | - |
| QPLIB_1976 | binary | TL | TL | - |
| QPLIB_2017 | binary | TL | TL | - |
| QPLIB_2022 | binary | TL | TL | - |
| QPLIB_2029 | binary | TL | TL | - |
| QPLIB_2036 | binary | TL | TL | - |
| QPLIB_2047 | binary | 108.8 | TL | - |
| QPLIB_2055 | binary | TL | TL | - |
| QPLIB_2060 | binary | TL | TL | - |
| QPLIB_2067 | binary | TL | TL | - |
| QPLIB_2073 | binary | TL | TL | - |
| QPLIB_2077 | binary | TL | TL | - |
| QPLIB_2085 | binary | TL | TL | - |
| QPLIB_2087 | binary | 95.2 | TL | - |
| QPLIB_2096 | binary | TL | TL | - |
| QPLIB_2315 | binary | TL | TL | - |
| QPLIB_2357 | binary | TL | TL | - |
| QPLIB_2359 | binary | TL | TL | - |
| QPLIB_2492 | binary | TL | TL | - |
| QPLIB_2512 | binary | TL | TL | - |
| QPLIB_2733 | binary | TL | TL | - |
| QPLIB_2880 | binary | TL | TL | - |
| QPLIB_2957 | binary | TL | TL | - |
| QPLIB_3307 | binary | TL | TL | - |
| QPLIB_3347 | binary | TL | TL | - |
| QPLIB_3361 | binary | TL | TL | - |
| QPLIB_3380 | binary | 51.0 | TL | - |
| QPLIB_3402 | binary | TL | TL | - |
| QPLIB_3413 | binary | TL | TL | - |
| QPLIB_3506 | binary | TL | TL | - |
| QPLIB_3565 | binary | 86.2 | **63.1** | - |
| QPLIB_3584 | binary | TL | TL | - |
| QPLIB_3587 | binary | TL | TL | - |
| QPLIB_3614 | binary | TL | TL | - |
| QPLIB_3642 | binary | TL | TL | - |
| QPLIB_3650 | binary | TL | TL | - |
| QPLIB_3693 | binary | TL | TL | - |
| QPLIB_3703 | binary | TL | TL | - |
| QPLIB_3705 | binary | TL | TL | - |
| QPLIB_3706 | binary | TL | TL | - |
| QPLIB_3709 | binary | TL | TL | - |
| QPLIB_3714 | binary | **21.3** | 79.8 | - |
| QPLIB_3738 | binary | TL | TL | - |
| QPLIB_3745 | binary | TL | TL | - |
| QPLIB_3750 | binary | TL | TL | - |
| QPLIB_3751 | binary | 101.5 | TL | - |
| QPLIB_3752 | binary | TL | TL | - |
| QPLIB_3757 | binary | TL | TL | - |
| QPLIB_3762 | binary | **30.9** | 76.4 | - |
| QPLIB_3772 | binary | TL | TL | - |
| QPLIB_3775 | binary | TL | TL | - |
| QPLIB_3803 | binary | TL | TL | - |
| QPLIB_3815 | binary | 62.8 | **55.6** | - |
| QPLIB_3822 | binary | TL | TL | - |
| QPLIB_3832 | binary | TL | TL | - |
| QPLIB_3834 | binary | TL | TL | - |
| QPLIB_3838 | binary | TL | TL | - |
| QPLIB_3841 | binary | TL | TL | - |
| QPLIB_3850 | binary | TL | TL | - |
| QPLIB_3852 | binary | **71.3** | 75.4 | - |
| QPLIB_3860 | binary | TL | TL | - |
| QPLIB_3865 | binary | TL | TL | - |
| QPLIB_3877 | binary | TL | TL | - |
| QPLIB_3883 | binary | TL | TL | - |
| QPLIB_3923 | binary | TL | TL | - |
| QPLIB_3931 | binary | TL | TL | - |
| QPLIB_5721 | binary | TL | TL | - |
| QPLIB_5725 | binary | TL | TL | - |
| QPLIB_5755 | binary | 3.6 | TL | - |
| QPLIB_5875 | binary | TL | TL | - |
| QPLIB_5881 | binary | TL | TL | - |
| QPLIB_5882 | binary | TL | TL | - |
| QPLIB_5909 | binary | TL | TL | - |
| QPLIB_5922 | binary | TL | TL | - |
| QPLIB_5935 | binary | TL | TL | - |
| QPLIB_5944 | binary | **29.9** | 68.2 | - |
| QPLIB_5962 | binary | TL | TL | - |
| QPLIB_5971 | binary | TL | TL | - |
| QPLIB_5980 | binary | 57.9 | TL | - |
| QPLIB_6324 | binary | TL | TL | - |
| QPLIB_6487 | binary | TL | TL | - |
| QPLIB_6597 | binary | TL | TL | - |
| QPLIB_6647 | binary | TL | TL | - |
| QPLIB_6757 | binary | TL | TL | - |
| QPLIB_6764 | binary | TL | TL | - |
| QPLIB_6799 | binary | TL | TL | - |
| QPLIB_6941 | binary | TL | TL | - |
| QPLIB_7127 | binary | **0.5** | 20.1 | - |
| QPLIB_7139 | binary | 55.8 | TL | - |
| QPLIB_7144 | binary | TL | TL | - |
| QPLIB_7149 | binary | TL | TL | - |
| QPLIB_7154 | binary | TL | TL | - |
| QPLIB_7159 | binary | TL | TL | - |
| QPLIB_7164 | binary | TL | TL | - |
| achtziger_stolpe06-6.1flowc | CBLIB | 0.4 | TL | - |
| achtziger_stolpe06-6.2flowc | CBLIB | TL | TL | - |
| achtziger_stolpe06-6.5bflowc | CBLIB | TL | TL | - |
| achtziger_stolpe06-6.5flowc | CBLIB | 88.8 | TL | - |
| achtziger_stolpe07-5.1flowc | CBLIB | TL | TL | - |
| achtziger_stolpe07-5.2bflowc | CBLIB | TL | TL | - |
| achtziger_stolpe07-5.2flowc | CBLIB | 101.1 | TL | - |
| achtziger_stolpe07-5.3flowc | CBLIB | 5.6 | TL | - |
| b1bigflowc | CBLIB | TL | TL | - |
| classical_200_0 | CBLIB | TL | TL | - |
| classical_200_1 | CBLIB | TL | TL | - |
| classical_50_0 | CBLIB | TL | TL | - |
| classical_50_1 | CBLIB | 59.3 | TL | - |
| classical_50_2 | CBLIB | 42.2 | TL | - |
| classical_50_3 | CBLIB | TL | TL | - |
| classical_50_4 | CBLIB | 93.0 | TL | - |
| clay0203h | CBLIB | 2.2 | **1.3** | - |
| clay0203m | CBLIB | 1.8 | **0.6** | - |
| clay0204h | CBLIB | 10.8 | **7.6** | - |
| clay0204m | CBLIB | 46.0 | **1.5** | - |
| clay0205h | CBLIB | 73.1 | **30.7** | - |
| clay0205m | CBLIB | 79.0 | **9.7** | - |
| clay0303h | CBLIB | 5.9 | TL | - |
| clay0303m | CBLIB | 7.2 | **1.1** | - |
| clay0304h | CBLIB | 12.5 | TL | - |
| clay0304m | CBLIB | 25.7 | **3.8** | - |
| clay0305h | CBLIB | TL | 34.2 | - |
| clay0305m | CBLIB | TL | 14.1 | - |
| du-opt | CBLIB | 4.1 | **3.1** | - |
| du-opt5 | CBLIB | 2.7 | **1.4** | - |
| estein4_A | CBLIB | 0.1 | TL | - |
| estein4_B | CBLIB | **0.1** | 0.9 | - |
| estein4_C | CBLIB | 0.1 | TL | - |
| estein4_nr22 | CBLIB | 0.2 | TL | - |
| estein5_A | CBLIB | 4.7 | TL | - |
| estein5_B | CBLIB | 1.5 | TL | - |
| estein5_C | CBLIB | 2.8 | TL | - |
| estein5_nr1 | CBLIB | 1.9 | TL | - |
| estein5_nr21 | CBLIB | 3.7 | TL | - |
| ex1223a | CBLIB | **0.0** | 0.0 | - |
| fac3 | CBLIB | 0.1 | TL | - |
| flay02h | CBLIB | 0.1 | TL | - |
| flay02m | CBLIB | 0.2 | TL | - |
| flay03h | CBLIB | 1.4 | TL | - |
| flay03m | CBLIB | 0.7 | TL | - |
| flay04h | CBLIB | 19.0 | TL | - |
| flay04m | CBLIB | NUM | TL | - |
| flay05h | CBLIB | TL | TL | - |
| flay05m | CBLIB | TL | TL | - |
| flay06h | CBLIB | TL | TL | - |
| flay06m | CBLIB | TL | TL | - |
| gbd | CBLIB | **0.0** | 0.0 | - |
| m3 | CBLIB | **0.1** | 0.2 | - |
| m6 | CBLIB | 3.1 | **1.8** | - |
| m7 | CBLIB | 6.1 | **3.2** | - |
| m7_ar25_1 | CBLIB | 6.6 | **2.8** | - |
| m7_ar2_1 | CBLIB | 9.5 | **6.8** | - |
| m7_ar3_1 | CBLIB | 19.6 | **5.6** | - |
| m7_ar4_1 | CBLIB | 4.8 | **2.6** | - |
| m7_ar5_1 | CBLIB | 19.8 | **10.5** | - |
| netmod_dol2 | CBLIB | **14.8** | 25.3 | - |
| netmod_kar1 | CBLIB | **3.2** | 8.2 | - |
| netmod_kar2 | CBLIB | **2.4** | 7.8 | - |
| no7_ar25_1 | CBLIB | 116.9 | **44.2** | - |
| no7_ar2_1 | CBLIB | 43.5 | **21.1** | - |
| no7_ar3_1 | CBLIB | TL | 73.1 | - |
| no7_ar4_1 | CBLIB | TL | TL | - |
| no7_ar5_1 | CBLIB | TL | 62.0 | - |
| nvs03 | CBLIB | **0.0** | 0.0 | - |
| o7 | CBLIB | TL | TL | - |
| o7_2 | CBLIB | TL | TL | - |
| o7_ar25_1 | CBLIB | TL | TL | - |
| o7_ar2_1 | CBLIB | TL | 84.3 | - |
| o7_ar3_1 | CBLIB | TL | TL | - |
| o7_ar4_1 | CBLIB | TL | TL | - |
| o7_ar5_1 | CBLIB | TL | TL | - |
| o8_ar4_1 | CBLIB | TL | TL | - |
| o9_ar4_1 | CBLIB | TL | TL | - |
| pp-n10-d10 | CBLIB | **0.0** | 0.1 | - |
| pp-n10-d10000 | CBLIB | **0.1** | 3.3 | - |
| pp-n100-d10 | CBLIB | **2.5** | 5.4 | - |
| pp-n100-d10000 | CBLIB | TL | TL | - |
| pp-n1000-d10 | CBLIB | TL | TL | - |
| pp-n1000-d10000 | CBLIB | TL | TL | - |
| robust_100_0 | CBLIB | TL | TL | - |
| robust_100_1 | CBLIB | TL | TL | - |
| robust_50_0 | CBLIB | **0.9** | 1.3 | - |
| robust_50_1 | CBLIB | 1.5 | TL | - |
| robust_50_2 | CBLIB | 2.4 | TL | - |
| robust_50_3 | CBLIB | 2.2 | TL | - |
| robust_50_4 | CBLIB | 41.2 | TL | - |
| shortfall_100_0 | CBLIB | TL | TL | - |
| shortfall_100_1 | CBLIB | TL | TL | - |
| shortfall_50_0 | CBLIB | TL | 35.2 | - |
| shortfall_50_1 | CBLIB | 44.9 | **3.9** | - |
| shortfall_50_2 | CBLIB | 55.3 | **6.1** | - |
| shortfall_50_3 | CBLIB | TL | 26.5 | - |
| shortfall_50_4 | CBLIB | 117.5 | **11.6** | - |
| slay04h | CBLIB | **0.9** | 1.7 | - |
| slay04m | CBLIB | **0.5** | 0.5 | - |
| slay05h | CBLIB | **0.9** | 1.1 | - |
| slay05m | CBLIB | **0.5** | 0.6 | - |
| slay06h | CBLIB | **1.9** | 4.4 | - |
| slay06m | CBLIB | **0.8** | 1.3 | - |
| slay07h | CBLIB | **3.3** | 3.6 | - |
| slay07m | CBLIB | 2.1 | **1.0** | - |
| slay08h | CBLIB | 8.2 | **6.3** | - |
| slay08m | CBLIB | 1.8 | **1.6** | - |
| slay09h | CBLIB | 27.5 | **15.1** | - |
| slay09m | CBLIB | 3.8 | **1.2** | - |
| slay10h | CBLIB | TL | TL | - |
| slay10m | CBLIB | 18.8 | **12.4** | - |
| sssd-strong-15-4 | CBLIB | NUM | 3.3 | - |
| sssd-strong-15-8 | CBLIB | **8.0** | 23.4 | - |
| sssd-strong-20-4 | CBLIB | **0.9** | 1.7 | - |
| sssd-strong-20-8 | CBLIB | **26.3** | 78.0 | - |
| sssd-strong-25-4 | CBLIB | **0.8** | 5.1 | - |
| sssd-strong-25-8 | CBLIB | TL | TL | - |
| sssd-strong-30-4 | CBLIB | 8.1 | **5.0** | - |
| sssd-strong-30-8 | CBLIB | **61.8** | 69.0 | - |
| sssd-weak-15-4 | CBLIB | 5.3 | **3.7** | - |
| sssd-weak-15-8 | CBLIB | **8.6** | 13.3 | - |
| sssd-weak-20-4 | CBLIB | **0.6** | 3.5 | - |
| sssd-weak-20-8 | CBLIB | **35.8** | 38.7 | - |
| sssd-weak-25-4 | CBLIB | **1.3** | 1.8 | - |
| sssd-weak-25-8 | CBLIB | 54.7 | TL | - |
| sssd-weak-30-4 | CBLIB | **5.5** | 8.1 | - |
| sssd-weak-30-8 | CBLIB | 79.1 | TL | - |
| tls12 | CBLIB | TL | TL | - |
| tls2 | CBLIB | **0.2** | 0.4 | - |
| tls4 | CBLIB | 10.5 | **7.1** | - |
| tls5 | CBLIB | TL | TL | - |
| tls6 | CBLIB | TL | TL | - |
| tls7 | CBLIB | TL | TL | - |
| turbine07 | CBLIB | 0.1 | **0.0** | - |
| turbine07GF | CBLIB | **0.0** | 0.0 | - |
| turbine07_aniso | CBLIB | 0.0 | TL | - |
| turbine07_lowb | CBLIB | **1.0** | 1.9 | - |
| turbine07_lowb_aniso | CBLIB | 0.9 | **0.5** | - |
| turbine54 | CBLIB | **0.3** | 0.4 | - |
| turbine54GF | CBLIB | **0.0** | 0.0 | - |
| uflquad-nopsc-10-100 | CBLIB | **0.7** | 7.4 | - |
| uflquad-nopsc-10-150 | CBLIB | **1.9** | 7.2 | - |
| uflquad-nopsc-20-100 | CBLIB | **5.2** | 41.7 | - |
| uflquad-nopsc-20-150 | CBLIB | **3.3** | 64.5 | - |
| uflquad-nopsc-30-100 | CBLIB | **16.2** | 61.4 | - |
| uflquad-nopsc-30-150 | CBLIB | **2.6** | 54.0 | - |
| uflquad-nopsc-30-200 | CBLIB | 18.3 | TL | - |
| uflquad-nopsc-30-300 | CBLIB | 76.8 | TL | - |
| uflquad-psc-10-100 | CBLIB | **0.6** | 2.6 | - |
| uflquad-psc-10-150 | CBLIB | **1.9** | 5.8 | - |
| uflquad-psc-20-100 | CBLIB | **6.2** | 21.0 | - |
| uflquad-psc-20-150 | CBLIB | **8.7** | 39.5 | - |
| uflquad-psc-30-100 | CBLIB | **13.9** | 32.7 | - |
| uflquad-psc-30-150 | CBLIB | **2.7** | 27.1 | - |
| uflquad-psc-30-200 | CBLIB | 9.4 | TL | - |
| uflquad-psc-30-300 | CBLIB | 101.7 | TL | - |

</details>

### Nonconvex models with continuous or general integer variables (since v0.10)

QPLIB's 261 nonconvex instances that are not purely binary
([`benchmarks/sets/qplib_nonconvex.txt`](benchmarks/sets/qplib_nonconvex.txt), converted with
`benchmarks/tools/qplib.py --nonconvex`). v0.10 solves them by spatial branch-and-bound with plain
McCormick relaxations. This is a first version, and SCIP is ahead on this set.

Setup: same machine, twelve 1-thread runs at a time; popso v0.10.2 and SCIP 10.0 with 1 thread,
120 s, gap 1e-6, each with its default feasibility tolerance. An instance counts as solved when the
solver proves optimality and the objective agrees with the one QPLIB publishes (to 1e-4 relative).

| | popso | SCIP |
|---|---|---|
| proven optimal within 120 s (of 261) | 23 | **30** |
| returns a solution within 120 s | 135 | - |
| objectives that differ from QPLIB's | 0 | 0 |
| solved by both | 18 | 18 |
| solved only by this solver | 5 | 12 |
| shifted geomean (s) | 92.6 | 92.7 |

By QPLIB class (popso / SCIP / instances): LMQ 13 / 19 / 133, LCQ 4 / 4 / 52, QML 5 / 3 / 11,
LGQ 0 / 2 / 3, QIL 1 / 1 / 2, QMQ 0 / 1 / 1; neither solver proves any of the other 59 (QCQ 30,
DCQ 7, QCL 6, CMQ 6, CCQ 4, and 6 more).

Notes:
- popso returns a solution on 135 of the 261 (v0.10.0: 110; v0.10.2 looks for a first solution before the
  search by fixing one factor of every product and solving what is left); every returned point is verified on
  the model as given. No run ended with an error or over the memory limit. Of SCIP's runs, 15 ended with an
  error and 4 at the memory limit; they count as unsolved.
- Where popso stops at the time limit, it is mostly the dual bound that is missing: plain McCormick
  rows are weak on dense products, and there are no RLT or other strengthened relaxations yet.
- On QPLIB_5927 popso's point (objective 39.14) is better than the value listed by QPLIB (169.57);
  SCIP's solution checker accepts the point on the converted model.

<details><summary>Per instance, where either solver finishes (seconds; TL = time limit)</summary>

| instance | class | popso | SCIP |
|---|---|---|---|
| QPLIB_0031 | QML | TL | **25.8** |
| QPLIB_0684 | LMQ | TL | **108.6** |
| QPLIB_2167 | LMQ | TL | **27.7** |
| QPLIB_2635 | LCQ | **0.0** | 30.9 |
| QPLIB_2698 | LCQ | TL | **63.2** |
| QPLIB_2702 | QML | 62.3 | **40.2** |
| QPLIB_2714 | LCQ | 1.0 | **0.3** |
| QPLIB_2881 | LCQ | **0.1** | TL |
| QPLIB_2882 | LMQ | **94.8** | TL |
| QPLIB_3060 | QML | 101.4 | **68.9** |
| QPLIB_3122 | QML | **8.9** | TL |
| QPLIB_3247 | LCQ | 0.7 | **0.4** |
| QPLIB_3279 | LMQ | TL | **2.3** |
| QPLIB_3496 | LGQ | TL | **3.6** |
| QPLIB_3514 | LMQ | **0.7** | 2.2 |
| QPLIB_3554 | QML | **31.4** | TL |
| QPLIB_3620 | LMQ | TL | **50.9** |
| QPLIB_3622 | LMQ | **5.1** | 6.6 |
| QPLIB_3624 | LMQ | **4.6** | 11.3 |
| QPLIB_3643 | LGQ | TL | **15.6** |
| QPLIB_3645 | LMQ | 42.4 | **8.4** |
| QPLIB_3646 | LMQ | **0.7** | 2.4 |
| QPLIB_3676 | LMQ | **16.6** | 38.5 |
| QPLIB_3677 | LMQ | **2.2** | 11.2 |
| QPLIB_3690 | LMQ | **6.2** | 18.3 |
| QPLIB_3725 | LMQ | TL | **87.5** |
| QPLIB_3727 | LMQ | **0.3** | 1.2 |
| QPLIB_3790 | QML | **0.7** | TL |
| QPLIB_3813 | LMQ | **1.3** | 3.6 |
| QPLIB_3814 | QMQ | TL | **0.4** |
| QPLIB_3816 | LMQ | TL | **119.3** |
| QPLIB_4805 | LMQ | TL | **112.6** |
| QPLIB_8153 | LMQ | 0.7 | **0.3** |
| QPLIB_8381 | LMQ | 7.9 | **3.6** |
| QPLIB_9048 | QIL | 66.5 | **30.2** |

</details>

## popso over time

The same 63 MIPLIB instances and settings (seed 0), for released versions (each measured once,
partly with other jobs running, so differences of a few percent are noise).

![popso versions: instances solved vs. time](docs/versions.svg)

| version | solved | shifted geomean (s) |
|---|---|---|
| v0.1.0 | 59/63 | 13.2 |
| v0.2.0 | 60/63 | 12.4 |
| v0.2.1 | 60/63 | 11.3 |
| v0.3.0 | 60/63 | 11.4 |
| v0.4.0 | 59/63 | 10.5 |
| v0.5.0 | 58/63 | 10.7 |
| v0.6.0 | 59/63 | 9.0 |
| v0.7.0 | 61/63 | 9.4 |
| v0.8.0 | 62/63 | 8.8 |
| v0.13.1 | 62/63 | 5.3 |
| v0.14.0 | 63/63 | 4.6 |
| v0.15.0 | 63/63 | 4.2 |
| v0.17.0 | 63/63 | 4.7 |
| v0.17.1 | 60/63 | 5.2 |
| v0.17.4 | 61/63 | 4.8 |
| v0.17.6 | 61/63 | 4.6 |
| v0.17.7 | 62/63 | 7.2 |
| v0.19.0 | 62/63 | 2.9 |
| v0.24.0 | 63/63 | 2.5 |

v0.3.0 adds new features (barrier LP, logical constraints) rather than MILP speed, so its
MIPLIB numbers match v0.2.1. v0.4.0 (new: QP / MIQP, better c-MIR aggregation, symmetry-breaking
reductions) is a few percent faster over three seeds; it solves one instance fewer in this run
because two instances close to the 120 s limit just miss it (both finish in 113 s and 157 s
with a longer limit). v0.5.0 (root strong branching, network cut-set cuts, a local-search
heuristic and earlier root heuristics, conflict analysis, presolve of long equations and implied
integers) is about 4% faster than v0.4.0 over three seeds (shifted geometric mean of all 189 runs
10.5 s against 10.9 s, 178 against 176 solved); on this set its single seed-0 run is no faster.
Most of its gains are on the hard instances. v0.6.0 (repeated root restarts, probing liftings and
sparsify in presolve, cheaper roots, budgets for the heuristics' LPs, a column-scaled cost
perturbation in the dual simplex, compact open-node storage) is about 14% faster than v0.5.0 over
three seeds (shifted geometric mean of all 189 runs 9.0 s against 10.5 s, 179 against 178 solved)
and solves 18 of the 43 hard instances against 15. v0.7.0 (objective propagation with clique
implications, a root cut loop that backs off on wide models, faster clique and c-MIR separation, the trivial
objective bound, presolve substitution with implied bounds, a concurrent barrier on large roots) solves
two more in this seed-0 run at a slightly higher geometric mean; over three seeds it is about 4% faster
than v0.6.0 (all 189 runs: 8.7 s against 9.0 s, 184 against 179 solved). v0.8.0 (quadratic
constraints and cones; the MILP search unchanged apart from fixes) solves 62 in this run; over three
seeds it is about 2% faster than v0.7.0 (all 189 runs: 8.5 s against 8.7 s, 184 solved each).
v0.9.0 to v0.13.0 were not measured on this set; v0.13.1 is v0.13.0 with one fix to the cuts, and its MILP
search is v0.12.1's. v0.13.1 and v0.14.0 (a faster LP engine, the snap of round-off values, faster repair LPs)
ran side by side in one session, over seeds 0, 1 and 2: v0.14.0 solved all 189 runs against 187 and took 10%
less time (shifted geometric mean of all 189 runs 4.7 s against 5.3 s, 90% interval 7-14%). v0.14.0 and
v0.15.0 (cheaper work below the root, cut separation on the root's idle threads) ran side by side in another
session, over seeds 0, 1 and 2: both solved all 189 runs, and v0.15.0 took 6% less time (4.3 s against 4.6 s,
90% interval 3-9%); v0.14.0's row is from that session (4.5 s in its first one).
The rows from v0.17.0 on come from separate sessions with different load on the machine, so small differences between them
say nothing about the versions. A second run of v0.17.0 a day later solved 62 in 5.2 s, and v0.17.7's 7.2 s was probably
measured on a busy machine. Versions between v0.15.0 and v0.24.0 without a row have no seed-0 run of the release at these
settings. The unsolved runs in these rows are rocI-4-11 (v0.17.1 to v0.19.0), neos-911970 (v0.17.1 to v0.17.6) and swath3 (v0.17.1).
v0.19.0 solves 187 of its 189 runs over seeds 0, 1 and 2 (shifted geometric mean 2.8 s), against 189 (4.3 s) for v0.15.0;
part of the gain comes from the recognised structures named [above](#miplib-2017-subset). v0.24.0 solves all 189 (2.6 s);
its runs and v0.19.0's were made on different days, so the difference in time between the two is not a measured gain.
The plot shows v0.8.0, v0.17.0, v0.19.0 and v0.24.0.

## Other solvers

This page compares popso with open-source solvers only, so that anyone can reproduce every
number. For independent comparisons that include commercial solvers see Hans Mittelmann's
[benchmarks for optimization software](https://plato.asu.edu/bench.html).

## Reproduce

```sh
python3 -m venv .venv && .venv/bin/pip install -r benchmarks/requirements.txt
.venv/bin/python benchmarks/miplib/download.py --wide          # MIPLIB files (not in the repo)
.venv/bin/python benchmarks/run.py --solver build/popso --set miplib_wide_core -t 120 --threads 4 --mem-limit 2048
.venv/bin/python benchmarks/run.py --solver build/popso --set miplib_hard -t 600 --threads 4 --mem-limit 2048
.venv/bin/python benchmarks/miplib/download.py --benchmark     # all 240 (~640 MB)
.venv/bin/python benchmarks/run.py --solver build/popso --set miplib_benchmark -t 120 --threads 4 --mem-limit 8192 \
    --reference benchmarks/reference/miplib_benchmark_epyc_gap1e-6.json
.venv/bin/python benchmarks/run.py --solver build/popso -t 120 --threads 1 --mem-limit 2048
# tables and plots from a result file
.venv/bin/python benchmarks/tools/readme_table.py benchmarks/results/<run>.json --solvers popso,highs,scip
.venv/bin/python benchmarks/tools/plot_profile.py benchmarks/results/<run>.json --popso-version v0.19.0 --title "..." --out docs/<name>.svg
```

The reference results (HiGHS, SCIP) are produced by `benchmarks/reference.py`; see
[benchmarks/README.md](benchmarks/README.md). `requirements.txt` pins the solver versions of the published results.
`reference.py` now sets HiGHS's `parallel=on` when it is given more than one thread, which the published runs did not
([Setup](#setup)), so its results for HiGHS at `--threads 4` differ from the ones on this page.
