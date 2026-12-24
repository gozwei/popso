#!/bin/bash
# Development gates, run before every commit that touches the solver (Mac: inside one bench slot):
#   python3 tools/bench_slot.py -- bash tools/gate.sh [build-dir]
# 1. ctest (unit, CLI tooling, C API, Python);
# 2. identity: deterministic node / LP iteration counts that must not change unless a change is meant to alter
#    the search (Mac, 2 threads): cflp_medium_1 2906 / 192240, gap_medium_1 4943 / 129618, mas74 (2000 nodes) 2017 / 21639;
# 3. the gate instances (119, medium and smaller) in both modes: solved 119 / 119, WRONG 0;
# 4. the quadratic families in both modes (32 / 33 default, 32 / 33 deterministic; qcrand_hard_1 open in both).
# Exit status 1, after a line "gate: FAILED: <what>" for each miss, when a part did not run or did not finish (no
# build, no ctest count, an identity line without its numbers, a benchmark line missing, cut off or of 0 instances)
# or itself failed (ctest, run.py's exit status, errors above 0). Two things are left to the reader of the output:
# identity counts other than those above, and unsolved instances. Test: tools/gate_selftest.sh.
#
# The above is --keep-going (or GATE_KEEP_GOING=1), which runs every part to its end, in that order. By default (T-0803):
# - The gate stops at the first failure: after its "gate: FAILED:" line comes "gate: stopped at the first failure
#   (<part>; <n> of 6 parts not run)", and what still runs is ended. Two more things are failures then: an instance
#   left unsolved that benchmarks/expected_solved.txt has as solved in that mode, and, on a Mac, identity counts other
#   than those above. The three identity lines are all printed before that one stops the gate, so a commit that is meant
#   to move the search gets its new counts; with them in the text above it passes.
# - What is likely to fail runs first: identity; a few instances that failed in past gates; then ctest and the four
#   run.py parts by failures per second, and in each what the commit changes, what failed before, the shortest next.
#   tools/gate_record.py has the record of past gates and the rules.
# - ctest's two workers share the unit tests (T-0813): they run in two parts, each a process of its own, with the other
#   suites before the second; each test once, unit is still one test of ctest's count. tools/gate_ctest.py says how.
#   --serial (or GATE_SERIAL=1) runs them in one process, as ctest does and --keep-going too: for a failure that may
#   come from what an earlier test left in the process, or from its absence.
# A gate that passes prints the same lines in all three ways, in the order the parts ran.
# A gate that is ended from outside (Ctrl-C, SIGTERM: the queue's time limit, a cancelled job) prints "gate: interrupted
# (<part>; ...)", exits 143 and is in the record as stopped, which is no failure of a test (T-0826).
# Beside the lines it leaves <build-dir>/gate-verdict.json (T-0814; in a job of the queue, among the job's output files):
# every test and model with its result, for tools/gate_verdict.py check, which says whether the gate passed.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
# Started without a slot on the development Mac: takes one by itself (tools/local_cap.py; elsewhere there is no such file).
if [ -z "$POPSO_BENCH_SLOT" ] && [ -f tools/local_cap.py ] && python3 tools/local_cap.py --here; then
  exec python3 tools/bench_slot.py -- bash tools/gate.sh "$@"
fi
keep=${GATE_KEEP_GOING:-0} serial=${GATE_SERIAL:-0} B=
for a; do
  case $a in
    --keep-going) keep=1 ;;
    --serial) serial=1 ;;
    *) B=${B:-$a} ;;
  esac
done
B=${B:-build}
failed=0 part=build left=6 begun=$SECONDS  # left: the parts that have not run, beside this one
tmp=$(mktemp -d) || exit 1                 # the plan of this run (gate_record.py plan), and what it did (... outcome)
trap 'rm -rf "$tmp"' EXIT
date +%s > "$tmp/begun"
verdict=${GATE_VERDICT:-${POPSO_UNIT_OUT:-$B}/gate-verdict.json}
rm -f "$verdict"  # (a run that is killed leaves none)

finish() {  # <exit status> [<the part that was interrupted>]
  trap '' HUP INT TERM  # the outcome is written once, whole
  echo "$((SECONDS - begun)) $part" >> "$tmp/seconds"
  [ "$part" = build ] || [ ! -f tools/gate_record.py ] ||
    python3 tools/gate_record.py outcome --dir "$tmp" --build "$B" --status "$1" --interrupted "${2:-}" > /dev/null 2>&1 ||
    echo "gate: the record of past gates did not get this run"
  [ "$part" = build ] || [ ! -f tools/gate_verdict.py ] ||
    python3 tools/gate_verdict.py write --dir "$tmp" --build "$B" --status "$1" --out "$verdict" ||
    echo "gate: no verdict was written ($verdict)"
  exit "$1"
}
interrupted() {  # (bash comes here once the command it waits for has ended: the signal goes to the whole process tree)
  echo "$part" > "$tmp/stopped"
  echo "gate: interrupted ($part; $left of 6 parts not run)"
  finish 143 "$part"
}
trap interrupted HUP INT TERM
stop() {
  echo "$part" > "$tmp/stopped"
  echo "gate: stopped at the first failure ($part; $left of 6 parts not run)"
  finish 1
}
fail() {
  echo "gate: FAILED: $*" | tee -a "$tmp/failures"
  failed=1
  [ -s "$tmp/failed" ] || date +%s > "$tmp/failed_at"
  echo "$part" >> "$tmp/failed"
  [ "$keep" = 1 ] || [ "$part" = identity ] || stop
}
next() {  # <part>
  [ "$part" = build ] || echo "$((SECONDS - begun)) $part" >> "$tmp/seconds"
  part=$1 left=$((left - 1)) begun=$SECONDS
}

[ -d "$B" ] || fail "no build folder $B"
for x in popso popso_tests; do
  [ ! -d "$B" ] || { [ -f "$B/$x" ] && [ -x "$B/$x" ]; } || fail "no executable $B/$x"
done
[ $failed = 0 ] || exit 1

parts=$'ctest\nidentity\ngates default\nquadratic default\ngates --deterministic\nquadratic --deterministic'
note=$(python3 tools/gate_record.py plan --dir "$tmp" 2> /dev/null) || note="gate: no tools/gate_record.py here: the order without a record"
if [ "$keep" != 1 ]; then
  [ -z "$note" ] || echo "$note"
  [ -s "$tmp/parts" ] || printf '%s\n' "$parts" | grep -v identity > "$tmp/parts"
  touch "$tmp/suites" "$tmp/tests" "$tmp/front"
  [ "$serial" != 1 ] || touch "$tmp/serial"
  parts=$'identity\n'$(cat "$tmp/parts")
fi

run_ctest() {
  local out rc
  (cd "$B" && ctest -N) > "$tmp/list.ctest" 2> /dev/null  # (before the tests run: it empties their log)
  "$B"/popso_tests --list > "$tmp/list.unit" 2> /dev/null
  if [ "$keep" = 1 ]; then
    out=$(cd "$B" && ctest -j 2 2>&1)
  else
    out=$(GATE_PID=$$ python3 tools/gate_ctest.py $([ ! -f "$tmp/serial" ] || echo --serial) "$B" "$tmp" 2>&1)
  fi
  rc=$?
  grep -E "tests passed|Failed|\*\*\*|^gate: " <<< "$out"
  # A failed test: "ctest failed: <test>: <subtest>" lines and its whole output ("| " lines), from ctest's LastTest.log.
  if [ "$keep" = 1 ]; then
    python3 tools/ctest_failures.py "$B"
  else
    python3 tools/ctest_failures.py "$B" --stopped "$(cat "$tmp/ended" 2> /dev/null)"
  fi
  grep -qE "tests passed.* out of [1-9][0-9]*" <<< "$out" || fail "ctest: no count of tests run"
  [ $rc = 0 ] || fail "ctest: exit status $rc"
}

identity() {  # <name> <popso's arguments>
  local name=$1 line got
  shift
  line="$name: $("$B"/popso --threads 2 --deterministic "$@" | grep -E '^Nodes:|^LP iter' | tr '\n' ' ')"
  echo "$line" | tee -a "$tmp/identity"
  if ! [[ $line =~ ^$name:\ Nodes:\ +([0-9]+)\ LP\ iterations:\ +([0-9]+)\ *$ ]]; then
    fail "identity $name: no node and LP iteration counts"
  elif [ "$keep" != 1 ] && [ "$(uname -s)" = Darwin ]; then
    got="${BASH_REMATCH[1]} / ${BASH_REMATCH[2]}"
    head -n 12 tools/gate.sh | grep -qE "$name (\(2000 nodes\) )?$got\b" ||
      fail "identity $name: $got is not the count in the header of tools/gate.sh"
  fi
}
run_identity() {
  for i in cflp_medium_1 gap_medium_1; do
    identity $i benchmarks/instances/$i.mps
  done
  identity mas74 --node-limit 2000 benchmarks/miplib/mas74.mps
  [ $failed = 0 ] || [ "$keep" = 1 ] || stop
}

whole='^instances ([0-9]+)  solved [0-9]+  unsolved [0-9]+  memlimit [0-9]+  errors ([0-9]+)  WRONG [0-9]+, in band [0-9]+  CRASH [0-9]+(  |$)'
run_bench() {  # <gates|quadratic> <default|--deterministic> [<n>: only the first n instances; the next call has the rest]
  local label="$1 $2" mode=${2#default} first=${3:-0} file=$1_$2 select opts out rc line
  case $1 in
    gates) select=(--max-size medium) ;;
    quadratic) select=(--families portqc,qcrand,portfolio,lsq,miqpport,miqprand,sqtrack) ;;
  esac
  .venv/bin/python benchmarks/run.py --list "${select[@]}" > "$tmp/list.$file" 2> /dev/null
  opts=()
  if [ "$keep" != 1 ]; then
    opts=(--stop-on-failure --expect-solved benchmarks/expected_solved.txt)
    [ ! -s "$tmp/order.$file" ] || opts+=(--order "$tmp/order.$file")
    [ "$first" = 0 ] || opts+=(--first "$first")
    [ ! -s "$tmp/begun.$file" ] || opts+=(--resume "$(cat "$tmp/begun.$file")")
  fi
  # A results file of its own for each part: run.py names it by the second, and parts that share one resume each other's.
  opts+=(--tag "gate$$_$1_${2#--}")
  out=$(.venv/bin/python benchmarks/run.py --solver "$B/popso $mode" "${select[@]}" -t 60 --threads 2 --mem-limit 2048 "${opts[@]}" 2>&1)
  rc=$?
  line=$(grep -E '^instances' <<< "$out")
  if [ "$first" != 0 ] && [ $rc = 0 ]; then
    sed -n 's/^results: //p' <<< "$out" > "$tmp/begun.$file"
    return
  fi
  sed -n "s/^results: /$label"$'\t'"/p" <<< "$out" >> "$tmp/results"
  if [[ $line == *"(stopped at the first failure)"* ]]; then
    echo "$label, stopped: $line"
    fail "$label: $(sed -n 's/^stopped at the first failure: //p' <<< "$out")"
  fi
  if [ -z "$line" ]; then
    fail "$label: no benchmark line (last output: $(tail -n 1 <<< "$out"))"
  else
    sed "s/^/$label: /" <<< "$line"
    if ! [[ $line =~ $whole ]]; then
      fail "$label: the benchmark line is cut off"
    elif [ "${BASH_REMATCH[1]}" -eq 0 ]; then
      fail "$label: 0 instances"
    elif [ "${BASH_REMATCH[2]}" -ne 0 ]; then
      fail "$label: errors ${BASH_REMATCH[2]}"
    fi
  fi
  [ $rc = 0 ] || fail "$label: run.py: exit status $rc"
}

while read -r -u 3 what mode; do
  next "$what${mode:+ $mode}"
  case $what in
    ctest) run_ctest ;;
    identity)
      run_identity
      # The instances that failed in past gates, ahead of all the parts; each part goes on from there.
      [ "$keep" = 1 ] || while read -r -u 4 n what mode; do
        next "$what $mode"
        run_bench "$what" "$mode" "$n"
        left=$((left + 1))
      done 4< "$tmp/front" ;;
    *) run_bench "$what" "$mode" ;;
  esac
done 3<<< "$parts"
finish $failed
