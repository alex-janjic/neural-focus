#!/usr/bin/env bash
# Runs the automated test-suite. usage: ./scripts/test.sh [--quick] [--sanitizers]
#   --quick       skip the 10-minute continuous-processing test
#   --sanitizers  additionally build & run ASan+UBSan and TSan configurations
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
QUICK=0; SAN=0
for a in "$@"; do case "$a" in --quick) QUICK=1 ;; --sanitizers) SAN=1 ;; *) die "unknown option $a" ;; esac; done
[[ -x "$ROOT/build/release/nf_tests" ]] || "$ROOT/scripts/build.sh" release
cmake --build "$ROOT/build/release" --target nf_tests >/dev/null
FILTER="*"
[[ $QUICK == 1 ]] && FILTER="-Streaming.TenMinutes*"
step "Unit + integration tests (release)"
"$ROOT/build/release/nf_tests" --gtest_filter="$FILTER" --gtest_brief=1
ok "release tests passed"
if [[ $SAN == 1 ]]; then
  step "AddressSanitizer + UndefinedBehaviorSanitizer"
  cmake -S "$ROOT" -B "$ROOT/build/asan" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNF_SANITIZER="address;undefined" >/dev/null
  cmake --build "$ROOT/build/asan" --target nf_tests >/dev/null
  ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$ROOT/build/asan/nf_tests" --gtest_filter='-Streaming.TenMinutes*:*AllocationFree*' --gtest_brief=1
  ok "ASan+UBSan clean"
  step "ThreadSanitizer"
  cmake -S "$ROOT" -B "$ROOT/build/tsan" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNF_SANITIZER="thread" >/dev/null
  cmake --build "$ROOT/build/tsan" --target nf_tests >/dev/null
  TSAN_OPTIONS=halt_on_error=1 "$ROOT/build/tsan/nf_tests" \
    --gtest_filter='RingBuffer.*:Streaming.Concurrent*:Engine.MultipleInstances*:Engine.Bypass*' --gtest_brief=1
  ok "TSan clean"
  step "Leak check (macOS leaks)"
  leaks --atExit -- "$ROOT/build/release/nf_tests" --gtest_filter='Enhancer.*:NeuralGraph.*:Engine.Multiple*:Streaming.Repeated*' --gtest_brief=1 | grep -E "leaks for" 
fi
