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
  # leaks must attach to the process (task_for_pid). On an unattended machine (CI) that
  # authorisation would wait forever for a GUI prompt, so run it as root there instead. A hard
  # time limit turns any other hang into a failure instead of a stuck job.
  LEAKS=(leaks)
  if [[ -n "${CI:-}" ]] && sudo -n true 2>/dev/null; then LEAKS=(sudo -n leaks); fi
  LEAKS_LOG="$(mktemp -t nf_leaks)"
  set +e
  perl -e 'alarm shift; exec @ARGV or die "exec: $!"' 900 \
    "${LEAKS[@]}" --atExit -- "$ROOT/build/release/nf_tests" \
    --gtest_filter='Enhancer.*:NeuralGraph.*:Engine.Multiple*:Streaming.Repeated*' --gtest_brief=1 \
    >"$LEAKS_LOG" 2>&1
  LEAKS_RC=$?
  set -e
  grep -E "leaks for|PASSED|FAILED" "$LEAKS_LOG" || true
  if [[ $LEAKS_RC == 142 ]]; then rm -f "$LEAKS_LOG"; die "leak check timed out after 15 minutes"; fi
  if ! grep -qE "^Process [0-9]+: 0 leaks for" "$LEAKS_LOG"; then
    tail -40 "$LEAKS_LOG" >&2; rm -f "$LEAKS_LOG"; die "leak check failed (exit $LEAKS_RC)"
  fi
  rm -f "$LEAKS_LOG"
  ok "no leaks"
fi
