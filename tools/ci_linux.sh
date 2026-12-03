#!/bin/bash
# Mirrors .github/workflows/ci.yml on Linux: gcc 15 / clang 21 Release -Werror builds with the tests and the tiny
# end-to-end runs (both modes), the unit tests of gcc builds for an FMA target and by gcc 14 (the wheel's compiler),
# and the clang ASan + UBSan build with the unit and C API tests. Run it on the
# benchmark server before tagging a release: tools/remote_bench.sh -d -c HEAD -n ci<ver> -- bash tools/ci_linux.sh
export ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
for cfg in "gcc g++-15" "clang clang++-21"; do
  set -- $cfg
  echo "=== $1"
  cmake -S . -B ci-$1 -DCMAKE_BUILD_TYPE=Release -DPOPSO_BUILD_TESTS=ON -DPOPSO_WERROR=ON -DCMAKE_CXX_COMPILER=$2 > ci-$1.cfg.log 2>&1 || { echo "configure failed"; tail -20 ci-$1.cfg.log; continue; }
  nice cmake --build ci-$1 --parallel 6 > ci-$1.build.log 2>&1 || { echo "build failed"; grep -E 'error|warning' ci-$1.build.log | head -20; continue; }
  ctest --test-dir ci-$1 --output-on-failure 2>&1 | tail -4
  python benchmarks/run.py --solver ci-$1/popso --sizes tiny -t 20 --threads 2 --mem-limit 1000 --no-save --strict 2>&1 | grep -E '^instances|WRONG'
  python benchmarks/run.py --solver "ci-$1/popso --deterministic" --sizes tiny -t 20 --threads 2 --mem-limit 1000 --no-save --strict 2>&1 | grep -E '^instances|WRONG'
  # Two restarts with a rejected start (v0.11.1): x86 builds reported 6313945 here, the optimum is 6307996.
  [ -f benchmarks/miplib/neos-3083819-nubu.mps.gz ] && ci-$1/popso benchmarks/miplib/neos-3083819-nubu.mps.gz --threads 4 \
    --seed 76 --deterministic --time-limit 100 --mem-limit 4000 --gap 1e-6 | grep -E '^Objective' | grep -q 6307996 \
    || echo "nubu seed 76: WRONG or missing"
done
# The unit and C API tests for gcc targets that differ from this machine's default (T-0078): the public CI's
# runner got FMA code from the same g++ 15 package and flags (its failures of v0.14.0's bit-identity tests came
# back here with -march=x86-64-v3, not with the default x86-64), and the Linux wheel is built in the
# manylinux_2_28 image by gcc 14 (no container runtime here: the distribution's g++-14 stands in for it).
for cfg in "gcc-fma g++-15 -march=x86-64-v3" "gcc14 g++-14"; do
  set -- $cfg
  echo "=== $1"
  cmake -S . -B ci-$1 -DCMAKE_BUILD_TYPE=Release -DPOPSO_BUILD_TESTS=ON -DPOPSO_WERROR=ON -DCMAKE_CXX_COMPILER=$2 "-DCMAKE_CXX_FLAGS=${3-}" > ci-$1.cfg.log 2>&1 || { echo "configure failed"; tail -20 ci-$1.cfg.log; continue; }
  nice cmake --build ci-$1 --parallel 6 > ci-$1.build.log 2>&1 || { echo "build failed"; grep -E 'error|warning' ci-$1.build.log | head -20; continue; }
  ci-$1/popso_tests 2>&1 | grep -E '^\[FAIL\]|^[0-9]+ tests, '
  ctest --test-dir ci-$1 --output-on-failure -E '^(unit|python)$' 2>&1 | tail -3
done
echo "=== asan"
cmake -S . -B ci-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPOPSO_BUILD_TESTS=ON -DPOPSO_SANITIZE=ON -DPOPSO_WERROR=ON -DCMAKE_CXX_COMPILER=clang++-21 -DCMAKE_C_COMPILER=clang-21 > ci-asan.cfg.log 2>&1 || { echo "configure failed"; tail -20 ci-asan.cfg.log; exit 1; }
nice cmake --build ci-asan --parallel 6 > ci-asan.build.log 2>&1 || { echo "build failed"; grep -E 'error|warning' ci-asan.build.log | head -20; exit 1; }
ctest --test-dir ci-asan --output-on-failure -E '^python$' 2>&1 | tail -6
