#!/bin/bash
# Development gates, run before every commit that touches the solver (Mac: inside one bench slot):
#   python3 tools/bench_slot.py -- bash tools/gate.sh [build-dir]
# 1. ctest (unit, CLI tooling, C API, Python);
# 2. identity: deterministic node / LP iteration counts that must not change unless a change is meant to alter
#    the search (Mac, 2 threads): cflp_medium_1 3068 / 129049, gap_medium_1 3439 / 96982, mas74 (2000 nodes) 2049 / 21358;
# 3. the gate instances (119, medium and smaller) in both modes: solved 119 / 119, WRONG 0;
# 4. the quadratic families in both modes (32 / 33 default, 31 / 33 deterministic; qcrand_hard_1 / portqc_hard_1 open).
# Exit status 1, after a line "gate: FAILED: <what>" for each miss, when a part did not run or did not finish (no
# build, no ctest count, an identity line without its numbers, a benchmark line missing, cut off or of 0 instances)
# or itself failed (ctest, run.py's exit status, errors above 0). Two things are left to the reader of the output:
# identity counts other than those above, and unsolved instances. Test: tools/gate_selftest.sh.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
B=${1:-build}
failed=0
fail() { echo "gate: FAILED: $*"; failed=1; }

[ -d "$B" ] || fail "no build folder $B"
for x in popso popso_tests; do
  [ ! -d "$B" ] || { [ -f "$B/$x" ] && [ -x "$B/$x" ]; } || fail "no executable $B/$x"
done
[ $failed = 0 ] || exit 1

out=$(cd "$B" && ctest -j 2 2>&1)
rc=$?
grep -E "tests passed|Failed|\*\*\*" <<< "$out"
# A failed test: "ctest failed: <test>: <subtest>" lines and its whole output ("| " lines), from ctest's LastTest.log.
python3 tools/ctest_failures.py "$B"
grep -qE "tests passed.* out of [1-9][0-9]*" <<< "$out" || fail "ctest: no count of tests run"
[ $rc = 0 ] || fail "ctest: exit status $rc"

identity() {  # <name> <popso's arguments>
  local name=$1 line
  shift
  line="$name: $("$B"/popso --threads 2 --deterministic "$@" | grep -E '^Nodes|^LP iter' | tr '\n' ' ')"
  echo "$line"
  [[ $line =~ ^$name:\ Nodes:\ +[0-9]+\ LP\ iterations:\ +[0-9]+\ *$ ]] || fail "identity $name: no node and LP iteration counts"
}
for i in cflp_medium_1 gap_medium_1; do
  identity $i benchmarks/instances/$i.mps
done
identity mas74 --node-limit 2000 benchmarks/miplib/mas74.mps

whole='^instances ([0-9]+)  solved [0-9]+  unsolved [0-9]+  memlimit [0-9]+  errors ([0-9]+)  WRONG [0-9]+, in band [0-9]+  CRASH [0-9]+(  |$)'
bench() {  # <gates|quadratic> <mode> <run.py's arguments>
  local label="$1 ${2:-default}" mode=$2 out rc line
  shift 2
  out=$(.venv/bin/python benchmarks/run.py --solver "$B/popso $mode" "$@" -t 60 --threads 2 --mem-limit 2048 2>&1)
  rc=$?
  line=$(grep -E '^instances' <<< "$out")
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
for mode in "" "--deterministic"; do
  bench gates "$mode" --max-size medium
  bench quadratic "$mode" --families portqc,qcrand,portfolio,lsq,miqpport,miqprand,sqtrack
done
exit $failed
