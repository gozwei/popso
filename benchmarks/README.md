# Benchmarks

Test instances, reference results and the benchmark runner for the MILP
solver.  Everything here is Python (3.10+); the solver itself never depends
on it.

```
benchmarks/
  requirements.txt        highspy, pyscipopt, numpy at the versions of the published reference results (Python 3.12+; for
                          reference solves and generators; run.py needs only the standard library)
  generators/
    lp_sanity.py          hand-written tiny LP/MIP edge cases (MPS text)
    families.py           random instance families (model builders on lib/modeler.py)
    generate.py           driver: size table, deterministic seeds, writes MPS
  instances/              generated .mps files (committed)
  instances/fast/         the fast screen set's generated instances (.mps.gz, generate.py --fast; committed)
  reference.py            HiGHS / SCIP reference solves -> reference/solutions.json
  reference/
    solutions.json        reference status/objective/bound/times per instance (committed)
    miplib_solu.json      MIPLIB benchmark set (240): official .solu status/values, .gz sizes,
                          subset HiGHS times (committed)
    heldout_solu.json     held-out set: published status/values, address, .gz size and SHA-256 (committed)
  miplib/download.py      downloads the MIPLIB 2017 instances (dir is gitignored, but for:)
  miplib/solu_corrections.txt  corrections to the official .solu values (committed; lib/solu.py
                          applies them for every reader of the known optima)
  sets/                   instance lists for run.py / reference.py / ab.py --set
    dev_models.txt        names, not paths: every public model popso was developed on, with where it was first named
    heldout.txt           the held-out set: for a release's own reading only (rules below)
  run.py                  benchmark runner for our solver (verifies every answer)
  expected_solved.txt     what the development gate (tools/gate.sh) solves in each mode: run.py --expect-solved
  results/                run.py output: <timestamp>_<git-sha>.json/.csv (.jsonl while running)
  lib/                    shared helpers: MPS reader + verifier, modeler + MPS/LP writers, .sol I/O, solver wrappers
  tools/highs_cli.py      HiGHS-based stand-in implementing our CLI contract (harness tests)
  tools/lp_crosscheck.py  LP-reader check: every instance as LP must read to the same model as its MPS
                          file (--highs N / --scip N: also solve LP files written by HiGHS / SCIP)
  tools/qc_fuzz.py        random convex MIQCQPs / MISOCPs (quadratic rows) and the quadratic families, checked in exact
                          fractions, with SCIP beside popso (see "Random quadratic models")
  tools/nc_fuzz.py        the same for random nonconvex quadratic models
  tools/quad_families.py  the families both draw from; tools/quad_judge.py: the judge and driver of both
  tools/qplib.py          QPLIB's convex instances as MPS (checked with QPLIB's solution points); --binary:
                          its nonconvex instances over binaries (sets/qplib_binary)
  tools/cblib.py          CBLIB's mixed-integer SOC instances (CBF) as MPS with quadratic cone rows
  tools/mipcc27.py        the 50 infeasible public models of the 2027 MIP competition: download, run, table
  reference/mipcc27_infeasible.json  their status, sizes and SHA-256 (committed)
  tools/infeasible32.py   Mittelmann's 32 infeasible models (sets/infeasible32.txt): job units, reader
  tools/release_compare.py  popso, HiGHS and SCIP on shuffled copies of a set, one job: "For a release" below
  tools/lp_resolve.py, .c an LP solved again after small changes: popso from Python, from C and loaded, against HiGHS
  tools/merge_refs.py     merges reference.py output files (e.g. from another machine) into solutions.json
```

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r benchmarks/requirements.txt
```

All tooling is open source: the generators build models with a tiny
pure-Python modelling layer (`lib/modeler.py`: variables, linear
expressions, constraints, MPS writer; only numpy is needed), and the
reference solves use HiGHS and SCIP.

**README tables.** `tools/readme_table.py <run.json>` prints the summary and
per-instance comparison tables (popso vs HiGHS / SCIP) used in the
top-level README.

## Memory and parallelism (shared machine!)

The development machine has 24 GB shared with the user's apps and other
agents.  Rules for all tooling here:

* **At most 3 solver processes at a time** in total.  `run.py` runs
  instances sequentially by default (`--jobs 1`); `reference.py` defaults to
  `--jobs 2`.  Never start several runners concurrently.
* **Every solver process is memory-capped** (`--mem-limit MB`, default 2048):
  * `run.py` passes `--mem-limit <MB>` to our solver (which should stop
    with `# Status = MEMORY_LIMIT`) and additionally kills it if its resident
    set size exceeds 125% of the limit (class `memlimit`, counted unsolved);
  * `reference.py` sets RLIMIT_AS/RLIMIT_DATA in the worker (enforced on
    Linux, mostly ignored by macOS), SCIP `limits/memory`,
    and an RSS watchdog in the parent kills the worker at 110% (status
    `memlimit`; `MemoryError` is reported the same way).
  * Use `--no-solver-mem-flag` if a solver binary does not accept
    `--mem-limit` yet (watchdog only).
* The RSS watchdog lives in `lib/proc.py` (`ps`-based, portable to macOS).

## Instances

Names are `<family>_<size>_<seed>.mps` (free MPS, uncompressed), sizes
`tiny < small < medium < large < hard`.  The hand-written edge cases are
`lpsanity_<case>_0.mps`.  Regenerate with

```sh
.venv/bin/python benchmarks/generators/generate.py              # all
.venv/bin/python benchmarks/generators/generate.py --only tsp   # one family
```

Generation is deterministic (seed derived from family/size/seed via SHA-256;
numpy `default_rng`).  Changing a family's code changes its instances, so
re-run `reference.py` for it afterwards.

130 instances: 96 generated (23 families) + 34 hand-written `lpsanity_*`.
Cells: `vars x cons` and the HiGHS 1.15 reference time (1 thread, gap 1e-9,
2-6 solves running concurrently, Apple M-series); non-optimal status noted.

| family | tiny | small | medium | large | hard |
|---|---|---|---|---|---|
| knapsack (0-1, uncorr/weak/strong) | 10x1 0.0s | 50x1 0.0s | 200x1 0.0s | 1000x1 0.1s |  |
| mkp (Chu-Beasley) | 10x2 0.0s | 30x5 0.1s | 60x5 2.3s | 100x5 4.5s | 100x10 43.9s |
| setcover | 20x10 0.0s | 100x50 0.0s | 500x200 1.1s | 1000x400 2.4s | 1000x500 2.7s |
| setpack | 20x10 0.0s | 100x50 0.0s | 200x100 1.1s | 400x200 9.9s | 500x250 161s |
| binpack (assignment form.) | 21x11 0.0s | 52x19 0.0s | 260x44 0.0s | 697x73 0.1s | 874x82 26.8s |
| gap (type D) | 24x11 0.0s | 100x25 0.6s | 200x45 12.1s | 600x70 12.6s | 700x80 >600s |
| cflp (single source) | 36x44 0.0s | 310x340 0.8s | 1220x1280 6.0s | 4040x4140 25.7s | 6050x6170 47.7s |
| netdesign (multicommodity FC) | 56x71 0.0s | 234x298 0.0s | 784x964 0.4s | 4100x4900 5.4s | 6630x7880 30.9s |
| tsp (MTZ) | 24x22 0.0s | 99x92 0.4s | 399x382 6.3s | 1224x1192 68.9s | 2499x2452 106s |
| cvrp (MTZ loads) | 35x31 0.0s | 63x57 0.1s | 99x91 1.2s | 143x133 9.0s |  |
| lotsize (CLSP, setup times) | 28x20 0.0s | 104x72 0.3s | 300x204 6.6s | 465x315 11.9s | 740x500 92.7s |
| jobshop (big-M disjunctive) | 19x27 0.0s | 41x64 0.0s | 127x216 0.3s | 289x512 25.4s | 276x500 17.2s |
| timeidx (P\|r_j\|sum w_jC_j) | 69x25 0.0s | 732x101 0.0s | 2167x148 1.1s | 7917x291 11.9s | 16416x405 18.0s |
| randmilp (B/I/C mixed) | 10x6 0.0s | 40x25 0.0s | 100x60 0.2s | 150x100 25.3s | 200x120 137s |
| unbdmilp (integer ray) |  | 30x20 unbounded | 150x100 unbounded |  |  |
| pigeon (pairwise, infeasible) | 20x45 | 56x204 | 110x561 | 210x1485 (large) |  |
| subsetsum (infeasible) |  | 12x1 0.0s | 22x4 3.6s |  |  |
| transinf (LP-infeasible) |  | 40x13 | 1500x80 |  |  |
| transport (LP) |  | 200x30 0.0s | 5000x150 0.0s | 45000x450 0.4s |  |
| randlp (LP) |  | 50x30 0.0s | 1000x600 0.0s | 8000x5000 39.9s |  |
| semilot (min lot sizes, SC/SI) | 8x3 0.0s | 25x5 0.0s | 60x10 0.1s | 150x20 1.3s |  |
| pwlnet (SOS2 costs, SOS1, indicators)\* | 30x10+3 0.0s | 80x20+5 0.0s | 208x36+8 0.2s | 576x64+12 5.1s |  |
| indsched (indicator disjunctions)\* | 10x0+12 0.0s | 21x0+30 0.0s | 36x0+56 0.0s | 55x0+90 0.0s |  |

\* SCIP reference time: HiGHS reads semi-continuous variables but not SOS or
indicator constraints (the 12 instances of the three logical-constraint
families have SCIP references, `semilot` also HiGHS ones; they are not in
the counts below; `+k`: k indicator constraints besides the rows).

HiGHS time distribution over all 118: 72 <= 0.1 s, 11 in 0.1-1 s, 15 in
1-10 s, 14 in 10-60 s, 3 in 60-120 s, 2 in 120-600 s, 1 time-out
(gap_hard_1).  Statuses: 100 optimal, 13 infeasible, 5 unbounded.  The
pigeonhole instances are trivial for solvers with clique reasoning but
exponential for plain B&B.

### MPS conventions (what our reader must implement)

Verified against HiGHS 1.15 and SCIP 10 with the `lpsanity_*`
cases (see `generators/lp_sanity.py` for the hand-derived answers):

* Default bounds `[0, +inf)`.  **MARKER integers with no BOUNDS entry at all
  are binary `[0, 1]`**; any BOUNDS entry for such a column (even just `LO`
  or `MI`) restores `ub = +inf`.  (Both solvers agree.)
* `MI` sets `lb = -inf` only; `PL` sets `ub = +inf`; `BV` = integer in [0,1];
  `LI`/`UI` make the column integer; `FR`, `FX` as usual.
* **`BV` after another bound line of the column keeps those bounds**, cut to
  `[0, 1]`: `FX 0`, then `BV` is a column fixed at 0; `FX 3`, then `BV` has no
  value, so the model is infeasible.  HiGHS and SCIP keep the 0 too.  Any
  other later line replaces the bounds it names (`UP 3`, then `UP 5`: 5).
  `lib/mps.py` and the solver's reader both have this rule (with
  `MILP_MPS_BV_KEEP=0` the reader's `BV` sets `[0, 1]` again).
* **Only the first set named in `BOUNDS` is used**; the lines of other sets are
  ignored with a warning, by the solver's reader and by `lib/mps.py`.
* **Negative `UP` on a column without explicit lower bound sets `lb = -inf`**
  (CPLEX convention, which we follow).  HiGHS 1.15 and SCIP keep
  `lb = 0` (-> infeasible, SCIP even fails on the integer case), so for
  `lpsanity_negative_ub_0` and `lpsanity_mip_negative_ub_0` the reference
  is the hand-derived answer only (`HAND_DERIVED_ONLY`).
* RANGES: `L`: `[rhs-|R|, rhs]`, `G`: `[rhs, rhs+|R|]`, `E`: `R>0 ->
  [rhs, rhs+R]`, `R<0 -> [rhs+R, rhs]`.
* RHS on the objective row = **negated** objective constant.
* Only the first `N` row is the objective; further `N` rows are ignored
  (HiGHS 1.15 wrongly applies an RHS given on an extra N row as objective
  offset; our test case avoids that).
* `OBJSENSE` may be a section (`OBJSENSE` / `    MAX`) or inline
  (`OBJSENSE MAX`, as `lib/modeler.py` writes it); `MAXIMIZE`/`MINIMIZE` also occur.
* `lib/modeler.py` writes integer columns with infinite upper bound as
  `LI <col> 0` (to defeat the implicit-binary rule).

## Reference results

```sh
.venv/bin/python benchmarks/reference.py --jobs 3 --time-limit 600
.venv/bin/python benchmarks/reference.py 'benchmarks/instances/tsp_*' --update
```

Each (instance, solver) pair runs in a subprocess (single thread, relative
and absolute MIP gap 1e-9, hard kill at 1.5x the limit).  Every returned
solution is re-verified with `lib/mps.py` (our own reader), which therefore
also cross-checks the reader against two independent MPS parsers.
`reference/solutions.json` contains per instance: `num_vars`, `num_cons`,
`num_nonzeros`, `num_integers`, `num_binaries`, `sense`, the consensus
`status` / `objective` / `bound`, `agree` + `notes` (disagreements,
verification failures) and per solver `status`, `objective`, `bound`, `time`,
`nodes`, `verify` (new results also `cpu_time` and `thread_options`, see
"Cores used" below).

Both solvers agree on all 118 instances (after the fixes below) and
every returned solution verifies.  Things found while building the set:

* `negative_ub` semantics differ (see above); HiGHS also applies an RHS on
  a second N row as an objective offset.
* With an integrality tolerance of 1e-5 a solver "solved" the infeasible
  subset-sum instance with x = 7.6e-6 (coefficients now scaled down);
  solutions failing our verification get no vote.
* A random MILP with 4-decimal right-hand sides let a solver find a
  "better" optimum by exploiting the 1e-6 feasibility tolerance (others
  disagreed by 0.2%); right-hand sides are now exact 2-decimal values.
* `gap_hard_1`: HiGHS and SCIP time out at 600 s; the reference is the best
  incumbent and bound (status `timelimit`).
* `reference.py --recompute` re-derives the consensus of the stored entries
  from their per-solver results without solving.
* `--update` re-solves only the given instances and keeps the rest; `meta`
  then describes the last run.

## MIPLIB 2017 subset

```sh
.venv/bin/python benchmarks/miplib/download.py          # SUBSET -> benchmarks/miplib/*.mps
.venv/bin/python benchmarks/run.py --solver build/popso --miplib -t 300
```

48 instances of the MIPLIB 2017 benchmark set (all "easy", <= 150k
nonzeros) that HiGHS 1.15 solves single-threaded within ~2 min (0.1 s to
130 s; 47 optimal + 1 infeasible, neos859080).  They were selected by
running all 128 candidates (`download.py --candidates`, ~260 MB) with HiGHS
(120-300 s limit); 80 timed out.  `reference/miplib_solu.json` holds, per
instance, the official status/objective from `miplib2017-v37.solu`, size
statistics, and the HiGHS status/time from the selection run.  `run.py
--miplib` uses these as reference (only the subset in that file is run).
Corrections: `miplib/solu_corrections.txt` (tracked, .solu format, a comment
per entry saying why and since when) overrides official values we know to be
off; `lib/solu.py` applies it in `download.py`, `run.py`, `reference.py` and
the tools, and the official value stays in `miplib_solu.json` as
`solu_official`.  `python3 benchmarks/lib/solu.py NAME` prints the corrected
value.  A correction changes the reference value only, never the checking.
Today two entries. `binkar10_1` is 6742.200024 (HiGHS, SCIP and popso prove it);
the official 6741.38 comes from a MIPLIB solution with integrality/bound
violations of 8.2e-7, i.e. it exploits the 1e-6 tolerances (rounding it gives
6742.2001). The best known value of `neos-4531126-vouga` is 525030.8846193; the
official 13216.63 is not feasible with exact integers.

### Wide set (`sets/miplib_wide.txt`, 106 instances)

```sh
.venv/bin/python benchmarks/miplib/download.py --wide        # 106 .mps, ~340 MB
.venv/bin/python benchmarks/run.py --solver build/popso --set miplib_wide -t 120 --threads 4
.venv/bin/python benchmarks/ab.py --a A/milp --b B/milp --set miplib_wide_core -t 120 ...
```

The 48 above plus 58 more instances of the benchmark set (`WIDE_EXTRA` in
`download.py`): all "easy", <= 200k nonzeros; every candidate that HiGHS left
with a small gap (< ~10%) at 120 s single-threaded, a diverse mix of harder
candidates and 8 instances with 150k-200k nonzeros.  HiGHS (`threads=4`
without `parallel`: HiGHS 1.15.1 then searches the tree with one worker) and
SCIP (single-threaded; it has no parallel B&B) reference runs with 120 s are in
`reference/solutions.json` (entries carry `ref_runs` with limits/threads;
`meta.updates` lists the partial runs).  At 120 s only 62 of the 106 are
solved by any of HiGHS / SCIP / popso; `sets/miplib_wide_core.txt` (63) is
those plus binkar10_1, the useful subset for 120 s A/B runs.

`run.py --set NAME` (repeatable; a file or a name in `sets/`) runs a list
file, `ab.py --set` forwards it.  `--miplib` alone still runs the 48-subset
(`sets.subset` in `miplib_solu.json`).  For MIPLIB instances `run.py` takes
the reference status/objective from the official .solu value when it is
proven (also when a reference solver timed out), and reference times from
`solutions.json` (run with `--threads 4`; one tree-search worker in HiGHS, see
above) in preference to the 1-thread selection-run times in `miplib_solu.json`; a reference solver whose optimum contradicts
the .solu value counts as unsolved.

### Full benchmark set (`sets/miplib_benchmark.txt`, 240 instances)

The official MIPLIB 2017 benchmark set (list from
<https://miplib.zib.de/downloads/benchmark-v2.test>; status/values from
`miplib2017-v37.solu`: 232 optimal, 7 infeasible, 1 best known
(supportcase22, 110)).  The files stay gzipped (popso and `lib/mps.py` read
`.mps.gz`): **~640 MB** to download (largest: square47 82 MB, square41 41 MB,
neos-3402454-bohle 40 MB; uncompressed it would be several GB).

```sh
# 1. download (skips files already present; re-run it after failures)
.venv/bin/python benchmarks/miplib/download.py --benchmark
# 2. the run (~7-8 h at 120 s: <= 240 x (120 s + grace) plus verification)
.venv/bin/python benchmarks/run.py --solver build/popso --set miplib_benchmark \
    -t 120 --threads 4 --mem-limit 4096 --tag benchmark
# 2b. after an interruption (crash, Ctrl-C, reboot): the same command plus
#     --resume benchmarks/results/<stamp>_<sha>_benchmark.jsonl   (printed at the start)
# 3. reference solves in a file of their own (up to ~16 h; see "References" below)
.venv/bin/python benchmarks/reference.py --set miplib_benchmark --resume \
    --time-limit 120 --threads 4 --jobs 1 --mem-limit 4096 \
    --out benchmarks/results/reference_benchmark.json
```

* **Download checks.** The site publishes no checksums.  `download.py
  --benchmark` accepts a file when its byte count matches the HTTP
  Content-Length and the size recorded in `miplib_solu.json` (`gz_bytes`,
  taken with HEAD requests by `download.py --solu-only --benchmark`), and the
  whole gzip stream decompresses with valid CRCs.  Present files are skipped
  when their size matches (`--verify` re-checks their CRC too).  Names
  after `--benchmark` download only those.
* **Incremental results / resume.** `run.py` appends every finished instance
  to `results/<stamp>_<sha>[_tag].jsonl` (fsync'ed), so a crash loses at
  most the instance in progress; the `.jsonl` is replaced by the usual
  `.json`/`.csv` at the end.  `--resume FILE` (a `.jsonl`, or a finished
  `.json`) skips the instances recorded there, appends to it and writes the
  final files under its name; the solver command with its options (the mode),
  time limit, threads, gap, memory limit and tolerances must match the original run (else it refuses), a different
  commit only warns, and `meta.resumed` records each continuation.  `--redo
  error,memlimit` with `--resume` re-runs instances of those classes.  Ctrl-C
  or SIGTERM kills the running solver and prints the resume command; after a
  SIGKILL of the runner the solver child finishes on its own time limit.
* **Memory.** The solver gets `--mem-limit` plus the RSS watchdog (125%).
  The Python verifier (reads the MPS file: ~6x the uncompressed size, e.g.
  440 MB for supportcase22's 74 MB) runs in its own process under an RSS
  cap, `--verify-mem-limit` (default 4096 MB) / `--verify-timeout` (900 s);
  if it is exceeded the instance is an `error` with a `verifier:` message
  (re-run with `--resume ... --redo error --verify-mem-limit 8192`).  The
  largest instances (square41/47) probably need that.
* **Classification against MIPLIB values.** `infeasible` instances: a
  verified feasible solution is `WRONG` (whatever status the solver claims),
  `INFEASIBLE` is `ok`.  `best_known` (unproven) values: a verified objective
  better than the best known one is fine (`noref` if claimed optimal,
  `improves_best_known` in the record); claiming optimality with a *worse*
  objective, or infeasibility, is `WRONG`.  Proven optima behave as before
  (better verified solution or worse "optimal" claim = `WRONG`).  When
  `solutions.json` has a time-limit reference for a best-known instance, the
  better of its incumbent and the .solu value is used.
* **References.** The 106 wide-set instances have HiGHS/SCIP runs at
  120 s / `--threads 4` in `solutions.json`.  In those runs HiGHS got `threads=4`
  without `parallel`, so the tree search of HiGHS 1.15.1 used one worker.
  `reference.py` now sets `parallel=on` when more than one thread is asked for.
  `reference.py --resume` skips an (instance, solver) pair only when its last
  `ref_runs` record names the same solver version, `--time-limit`, `--threads`,
  gaps and solver options.  The records in `solutions.json` name neither the
  version nor the options, so they do not count: without an `--out` of its own the
  command above would solve the 106 again and **replace their stored results**.
  It solves all 240 (x 2 solvers, <= 120 s each plus reading: up to ~16 h with
  `--jobs 1`).  The file is rewritten atomically after every finished instance
  (never run two writers on it at once); after an interruption the same command
  continues.  `--set` works with any list and combines with positional paths.
  Both reference solvers read `.mps.gz`.
* **Cores used.** Each result has `cpu_time`, the solve's processor time, beside
  `time`, and `thread_options`, what the solver reports after the solve
  (HiGHS `threads` and `parallel`, SCIP `lp/threads`).  At its end `reference.py`
  prints each solver's mean `cpu_time / time` over the models that ran into the
  time limit, and warns when it is below 1.5 although more than one thread was
  asked for; `--merge` does the same over all its parts.  SCIP's search has one
  thread, so it gets no warning.  Results stored before have neither field.
* **The x86 reference run.** `reference/miplib_benchmark_x86.json` holds
  HiGHS and SCIP on all 240 instances from the second machine of
  BENCHMARKS.md (Intel i7-7700K, Linux; 120 s, `--threads 4`, so again
  one tree-search worker in HiGHS and one thread in SCIP; 8 GB), in the
  format of `solutions.json`.  `run.py --reference FILE`,
  `readme_table.py --reference FILE` and `plot_profile.py --reference FILE`
  use it instead of `solutions.json`.

### Development models and the held-out set (`sets/dev_models.txt`, `sets/heldout.txt`)

`sets/dev_models.txt` names every public model that popso's records name or a
job ever ran, with where each was first named and how it was used: 1,832 names
on 2026-12-31, of them 1,019 of MIPLIB 2017's 1,065 (the rest have over 2
million nonzeros).  Speeds measured on these models may owe something to tuning.

`sets/heldout.txt` is for the other question: how a release does on models it
was not tuned on.  It has 31 models of MIPLIB 2010, 2003 and 3.0 (3.4 MB) that
popso had never been run on when the set was fixed, on 2026-12-31; its header has
the rule by which they were chosen.  They are older and smaller than today's
models, and one or two more or less solved say little.  The set's rules:

* **No task has a held-out model as its target, and no default is chosen on the
  set.**  Nobody reads a held-out model's log or structure to find an idea.
* **It runs for a release**, with the release's own settings, and all of it: not
  for daily comparisons, not in part, not for a switch.
* **A model that must be debugged** (a wrong answer, a crash) **moves to the
  development list**: its line leaves `heldout.txt` and is added at the end of
  `dev_models.txt` with the date and the reason.  A wrong answer is still
  investigated before anything else; the rule only says what the model is
  afterwards.
* **A model is never added because of how popso does on it.**  New models come
  in by a rule fixed before the first run, and none of them may be in
  `dev_models.txt`.
* A public number on the set names the release, the date of the set and how many
  models have left it.

```sh
.venv/bin/python benchmarks/miplib/download.py --heldout    # from miplib2010.zib.de; size and SHA-256 checked
# at a release only:
.venv/bin/python benchmarks/run.py --solver build/popso --set heldout \
    --miplib-solu benchmarks/reference/heldout_solu.json -t 120 --threads 4 --mem-limit 4096 --tag heldout
```

## The infeasible models of the 2027 MIP competition

```sh
python3 benchmarks/tools/mipcc27.py download                   # 43 MB -> benchmarks/miplib/mipcc27-01.mps.gz, ...
python3 benchmarks/tools/mipcc27.py run --solver build/popso   # which of them popso proves, at what Work and time
```

The 50 public models of the [2027 MIP competition](https://www.mixedinteger.org/2027/competition/)
([repository](https://github.com/mixedinteger/MIPcc27), `public_set/`; CC0 1.0). None has a solution, so
what counts is the proof. `sets/mipcc27_infeasible.txt` lists them for `run.py --set`, to be used with
`--reference benchmarks/reference/mipcc27_infeasible.json`, which says infeasible for each; without it
run.py has nothing to compare an answer with.

The second command runs popso in deterministic mode (4 threads, at most 2e10 Work and 3000 MB a run):
seed 1 on every model, then seeds 2 and 3 on the models that seed 1 did not prove. Its table has a line a
run (columns, rows, share of integer columns, status, Work, nodes, time) and ends with the models proved on
every seed run, on some and on none. A run that gives a solution is WRONG, whatever its status, and makes
the exit status 1. Work and nodes repeat on machines of one kind; the time is the machine's.
Model names, `--seeds`, `--threads`, `--work-limit` and `--time-limit` change the selection and the limits;
`mipcc27.py table <files or folders>` prints the table of finished runs again.

## Mittelmann's infeasible MILP benchmark

```sh
python3 benchmarks/miplib/download.py --infeasible32          # 124 MB -> benchmarks/miplib/<name>.mps.gz
python3 benchmarks/tools/infeasible32.py units > units.jsonl  # job units (tools/jobq.py: development repository only)
python3 benchmarks/tools/infeasible32.py read <job folder>    # status by model and seed, proved of 96
```

`sets/infeasible32.txt` lists its 32 models, all from the MIPLIB 2017 collection and all infeasible
(`reference/miplib_solu.json`): **a point reported on any of them is a wrong answer**. A run is 4 threads,
`--deterministic`, `--work-limit 1e11` and 3000 MB (8192 MB for neos-2075418-temuka and neos-5157194-moruya);
it counts as proved when popso says INFEASIBLE. The reader prints a reported point, OPTIMAL or UNBOUNDED as
WRONG and then exits with status 1. A release is compared with the previous one by the proved count.

## An LP solved again after small changes

```sh
.venv/bin/python benchmarks/tools/lp_resolve.py                # both LPs, 3 runs each: about 2 minutes
.venv/bin/python benchmarks/tools/lp_resolve.py --lp 6:20      # the smaller one only (areas:changes)
```

Benders decomposition, column generation and rolling plans solve nearly the same LP many times. The command prints the
seconds a re-solve takes from popso's Python package, from C (`tools/lp_resolve.c`, which it compiles with `cc`), with
the loaded LP of the C interface (`popso_lp`, the same program) and from HiGHS, each with one thread, with the versions
of popso, HiGHS, numpy and Python and the machine's load. It needs popso's shared library (`build/`, or `--build DIR`),
numpy and highspy, the last two at the versions of `requirements.txt`.

The two LPs are one week of a small power system, hour by hour: 6 areas (7,026 rows, 12,096 columns, 20 changes) and 30
areas (35,130 rows, 60,480 columns, 8 changes). The changes are in turns new capacities for three plants (upper bounds
of up to 504 columns) and a new demand in every area and hour (the sides of 1,008 or 5,040 rows). The program writes
each LP as an MPS file and its changes as a text file, and all four read these. HiGHS and the loaded LP go on from the
last basis; `popso_solve`, from Python and from C, starts every solve from nothing.

After every change all four must say optimal, with objectives that agree to 1e-7 (relative); otherwise the command
names the change and its exit status is 1. Every solve's times are in `lp_resolve.json` in the run's folder under
`results/`.

## Running our solver

CLI contract: `milp <model.mps> --sol <out.sol> --time-limit <s> --threads <n> --mem-limit <MB> --gap <rel>`,
writing a `.sol` file in the common "name value" format (`# Status = OPTIMAL|INFEASIBLE|UNBOUNDED|
TIME_LIMIT|MEMORY_LIMIT|...`, `# Objective value = v`, then `name value` lines; only the
header for infeasible/unbounded).

```sh
.venv/bin/python benchmarks/run.py --solver build/popso                      # all generated, 60 s
.venv/bin/python benchmarks/run.py --solver build/popso --max-size small -t 10   # quick smoke test
.venv/bin/python benchmarks/run.py --solver build/popso --families tsp,cvrp -t 120
.venv/bin/python benchmarks/run.py --solver build/popso 'benchmarks/instances/lpsanity_*'
.venv/bin/python benchmarks/run.py --solver ".venv/bin/python benchmarks/tools/highs_cli.py"  # harness self-test
```

For each instance the runner parses the `.sol` file (stdout is ignored),
then **verifies** it independently: bounds, integrality and every row within
1e-6 **absolute**, the tolerance popso states, whatever the size of the side
(quadratic rows relative to their terms, cones in norm form, as popso measures
them), and recomputes the objective.  Each result records the violation three
ways: absolute (`abs_viol`, the verdict's), relative to max(1,|side|)
(`max_viol`, `feasible_rel`: the verdict's before T-0686, and still that of the
reference solvers' points) and with the integers rounded (`band`).  It then
compares with the reference:

| class   | meaning |
|---------|---------|
| `ok`    | proven status matches the reference; for optimal, objective within rel. 1e-6 (`--opt-tol`) |
| `noref` | solved and verified, no proven reference to compare to |
| `unsolved` | time, node or iteration limit, interrupted, `NUMERIC`, `NONCONVEX`, `UNKNOWN`: no claim, and nothing wrong detected. What such a run does report is judged: a point that misses the model by more than 1e-6, or a bound on the wrong side, is `WRONG` at these statuses too. One exception: `NUMERIC` vouches for no answer, so a point it returns that misses the model is a hint, and the run stays `unsolved`, named "numeric point off" (record field `numeric_point_off`: the miss, where, the point's objective; the record has no `objective`). A `NUMERIC` point that holds is judged like any other |
| `memlimit` | `# Status = MEMORY_LIMIT`, or killed by the RSS watchdog |
| `error` | nothing to judge: non-zero exit, missing or malformed `.sol` (no status, or one not in the contract; a value, objective or bound that is not finite), killed after limit + grace, the verifier failed |
| `WRONG` | infeasible solution, objective mismatch, claimed optimal but worse than reference, verified solution better than the reference optimum, wrong infeasible/unbounded claim; at any status, a reported bound beyond the verified solution's or the reference's objective; `OPTIMAL` with the `--gap` open and no reference that proves the answer (where one does, the run is `ok`, its line says "gap open" and the record has `gap_open`) |

`--gap` (default 1e-6) is passed to the solver as `--gap <rel>` and recorded
in the result JSON; the correctness check always uses `--opt-tol` (1e-6), so
running with a looser gap (e.g. the solver's default 1e-4) will flag
suboptimal "optimal" answers as WRONG.  Note: the reference HiGHS/SCIP
solves did *not* use their default gaps (1e-4 / 0) but relative and
absolute gap 1e-9, so the reference objectives are optimal to ~1e-9; the
reference times are therefore slightly pessimistic versus default settings.

Any `WRONG` is printed with a banner and makes the exit code 1.  The `.sol`
and log of failing runs are kept in `results/tmp/`.  Note the 1e-6 optimality
tolerance: the solver must close the gap to ~1e-6 relative (or the absolute
equivalent) before claiming `OPTIMAL`.

Summary: #solved, #wrong, #unsolved, #errors, "gap open n" (the `ok` runs whose own
bound leaves the gap open, above), "numeric point off n" (the `NUMERIC` runs whose point misses
the model, above; `ab.py` counts both per arm) and the shifted geometric mean of the time (shift 1 s, unsolved/wrong counted at the time limit), next to
the same metric for the HiGHS and SCIP reference times on the same instances
(capped at the run's time limit).  Results are written to
`results/<timestamp>_<git-sha>.json` and `.csv` (the sha gets `-dirty` when
`src/`, `apps/` or `CMakeLists.txt` have uncommitted changes).  With `-j 1` a
result has `cpu_time`, the run's processor seconds: `cpu_time / time` is the
number of cores it used.

`tools/highs_cli.py` implements the CLI on top of HiGHS; `FAKE_BUG=perturb|
objective|infeasible|suboptimal` injects defects to check that the runner
catches them.  It legitimately fails the two negative-UP sanity cases
(HiGHS reads them differently).

## For a release

```sh
.venv/bin/python benchmarks/tools/release_compare.py run --set miplib_benchmark --solver build/popso \
    -t 120 --threads 4 --copies 3 --ref-copies 1 --out-dir <folder>
.venv/bin/python benchmarks/tools/release_compare.py table <folder>     # the tables of the runs in it again
```

The comparison of popso, HiGHS and SCIP that is published with a release comes from one command, so that all
three are measured on one machine, in the same hours, with the same limits. (The times that `run.py` prints
for HiGHS and SCIP are the stored ones of `reference.py`, from another day.) A set is any list file, by path
or by its name in `sets/`.

- **Shuffled copies.** Every run is on a copy of its model with rows and columns in another order and all names
  replaced (`popso --write-anon`, `--anon-seed` 1, 2, ...). The numbers and so the known optimum stay. The
  solvers get the same files; the records hold their SHA-256 and the table says so if they differ. `--copies` is
  the number of copies for popso, `--ref-copies` that for HiGHS and SCIP (default: as many; with fewer they get
  the first ones).
- **The same limits.** Time, threads, memory, relative gap (1e-6) and absolute gap (1e-9) are the same for all.
  HiGHS gets `parallel=on` with more than one thread. SCIP's search has one thread, whatever the limit.
  The memory limit does not bind all in the same way: popso gets it as its option and is killed at 125% of it;
  SCIP gets 80% of it as its own limit, HiGHS has no option for it, and both are killed at 110%. On Linux these
  two also cannot reserve more address space than the limit.
- **The same judge.** The answers of all three are held against the same references by the rules of `run.py`. One
  difference: a point of popso must hold within 1e-6 absolute, one of HiGHS or SCIP within 1e-6 of the size of
  the side.
- **What is timed.** popso's time is that of its whole process, with reading the file. That of HiGHS and SCIP is
  the solve alone.

The output names every solver's version and options, and popso's commit or the hash of its binary, for a build
between two releases has the version of the last one. Then come two tables:

1. per solver: the models solved on each copy, the wrong answers, the runs that ended at the memory limit or
   failed, the mean time, and the cores used by the runs that hit the time limit;
2. per pair of solvers: the runs that both, only one and neither solved, the wrong answers, and the ratio of
   the times with its 90% interval. Times are shifted geometric means (shift 1 s; a run that is wrong or
   unsolved counts with the time limit). A model's copies are averaged first, and the interval is a bootstrap
   over the models.

Every wrong answer is named with its reason. A model without a proven reference is named too: the judge has nothing
that confirms an answer there, so an optimum counts as solved when its point holds and nothing known refutes it. On
these models the runs are held against each other, and runs that cannot all be right are listed as contradictions (a
claimed optimum and a better point of another run, also of the same solver on another copy or of a run that hit the
limit). The tables do not count them as wrong, so settle each one before the numbers are published; a point that is
better only by using the tolerance is possible.

The exit status is 1 when popso has a wrong answer or a failed run, when a contradiction has a run of popso in it,
when runs are missing, and when runs do not belong together (other versions, options, files or machines).

Runs go one at a time, the three solvers of a model one after the other. With `--queue <name>`, where the checkout
has the job queue (`tools/jobq.py`), each run is a unit of one timed job instead, with the solvers mixed so that
each has about the same runs of the others beside it; `--popso-commit <tag>` names the build. That command submits
the job and ends, and `table` fetches what has finished. The tables say how many runs were beside a run on average.
`--dry-run` prints the number of runs and their order without running any. The same command again does only the runs
that are missing. `--first <n>` takes the first models of a set, for a trial.

## A/B experiments (`ab.py`)

Compare two solver builds over several seeds (runs are interleaved A/B per seed):

```sh
.venv/bin/python benchmarks/ab.py --a /path/to/baseline/milp --b build/popso --seeds 1,2,3 -t 60 $(cat benchmarks/sets/dev.txt)
```

Reports wrong answers, crashes and invalid runs (class `error`, or a record in one arm only): any of them in either
arm is "NOT A PASS" and exit code 1, and a pair with a wrong or invalid arm counts at a ratio of 1. Then solved
counts, shifted geometric means, the B/A ratio with a 90% bootstrap CI over instances, per-family ratios and the
largest per-instance changes. `benchmarks/sets/dev.txt` is the standard development set (instances taking ~0.5–60 s). The solver's `--deterministic` flag gives
reproducible parallel runs (identical trees for identical seed/threads) for debugging; speed comparisons use the
default opportunistic mode over several seeds.

`benchmarks/sets/fast.txt` (144 instances: 49 MIPLIB, 20 gate instances, 75 generated by `generate.py --fast`)
holds instances the default solves in about 2-30 s with stable times, for a first screen of solve-time changes at
`-t 60` (a three-seed A/B in about 21 minutes on 24 threads, resolving effects of about 3%); its header says how it
was built and calibrated, and what each instance exercises (presolve, probing, cut families, strong branching, tree).

## Random quadratic models (`tools/nc_fuzz.py`, `tools/qc_fuzz.py`)

Two testers draw small random quadratic models, solve each with popso and with SCIP, and judge every answer:

```sh
.venv/bin/python benchmarks/tools/nc_fuzz.py --n 1000 --seed 5                    # nonconvex: the default mix
.venv/bin/python benchmarks/tools/qc_fuzz.py --n 1000 --seed 5                    # convex, and the families
.venv/bin/python benchmarks/tools/nc_fuzz.py --kind eqprod,switched --n 200       # some kinds only
.venv/bin/python benchmarks/tools/nc_fuzz.py --arm "" --arm "MILP_IMPLINT_QUAD=0" # each model with both settings
```

The default mix takes its kinds in turn:

| kind | tester | models |
|---|---|---|
| `random` | nc | a few bounded columns, random products and squares in the objective and the rows (`--open-bounds`: some columns with one bound or none) |
| `qcqp`, `soc` | qc | convex quadratic rows (sums of squares); second-order cones written as quadratic rows |
| `above` | both | the objective is one variable above a small quadratic form (`min z`, `z >= form`), alone or in linear rows too |
| `eqprod` | both | equations between products (`w1 w2 = c w3 w4`), a product equal to a number |
| `switched` | both | cones switched by a binary (`x^2 <= k t b`), most of them beside products; one in five without the binaries; bounded, unbounded and infeasible ones |
| `open` | both | columns without bounds: factors without an upper bound, free columns |

The last four (`tools/quad_families.py`, T-1334) are plain models as people write them. They are there because the older
kinds found nothing on versions that answered such models wrongly. A seed gives the same models again, and `--kind
random`, `--kind qcqp` and `--kind soc` give the models that the seed gave before the four were added. The default mix
of a seed is another one than before: compare two runs of a tester only where both have the same kinds.

**The judge** (`tools/quad_judge.py`) trusts no solver. It reads the model with its own reader and checks every point,
popso's and SCIP's, in exact fractions: rows, bounds, integers. The better point that holds decides; a claim of
infeasibility is refuted by any point that holds. Where a family has its optimum by enumeration or by a formula, or is
unbounded or infeasible by construction, that decides. The bound that popso prints is held against the same optimum and
points. Each answer is

* `right`;
* `WRONG` (exit status 1), with the reason;
* `band`: better than the optimum by what a miss of at most 1e-6 is worth (the rule of `lib/verdict.py`);
* `limit`: popso claims nothing (a time limit, `NUMERIC`);
* `open`: nothing decides it, SCIP's word alone stands against popso's, or SCIP ended at its limit. Read these by hand.

Every answer that is not plainly right gets a line with its model file (`--out DIR` keeps the files), and a table by kind
ends the run. A line `FORMULA` says that a point refutes the optimum the family states: a fault of the tester.
`--records FILE` writes a JSON line per model. SCIP's own answers can be wrong by its tolerance: at the apex of a cone
its 1e-6 lets a column reach about 1e-3, and such a point refutes nothing.
