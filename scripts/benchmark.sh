#!/usr/bin/env bash
# Runs measurements and regenerates benchmarks/results/report.html.
# usage: ./scripts/benchmark.sh [--quality] [--soak MINUTES] [--stress-soak MINUTES]
#   default: performance benchmark only (fast)
#   --quality       rebuild the evaluation set and score all systems (downloads ~2 GB of public datasets once)
#   --soak N        real-time paced soak test of N minutes
#   --stress-soak N soak with all cores busy and memory churn
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/common.sh"
QUALITY=0; SOAK=0; STRESS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quality) QUALITY=1 ;;
    --soak) SOAK="$2"; shift ;;
    --stress-soak) STRESS="$2"; shift ;;
    *) die "unknown option $1" ;;
  esac; shift
done
[[ -x "$ROOT/build/release/nf_bench" ]] || "$ROOT/scripts/build.sh" release
RES="$ROOT/benchmarks/results"; mkdir -p "$RES"
PY="$ROOT/.venv/bin/python"
step "Performance benchmark"
"$ROOT/build/release/nf_bench" --model "$ROOT/models/dpdfnet2_48khz_hr.nfm" --speech "$ROOT/tests/audio/ref_noisy_48k.wav" \
  --hops 30000 --json "$RES/performance.json" | tee "$RES/performance.log"
if [[ $QUALITY == 1 ]]; then
  step "Quality evaluation"
  "$ROOT/benchmarks/scripts/fetch_datasets.sh"
  "$PY" "$ROOT/benchmarks/scripts/make_dataset.py"
  [[ -x "$ROOT/third_party/reference/deep-filter" ]] || "$ROOT/benchmarks/scripts/fetch_references.sh"
  "$PY" "$ROOT/benchmarks/scripts/evaluate.py" --systems noisy,df3,dpdfnet2,dpdfnet8,native,native75,native50,native25
  "$PY" "$ROOT/benchmarks/scripts/make_samples.py"
fi
if [[ $SOAK != 0 ]]; then
  step "Soak test ($SOAK min)"
  "$ROOT/build/release/nf_bench" --model "$ROOT/models/dpdfnet2_48khz_hr.nfm" --speech "$ROOT/tests/audio/ref_noisy_48k.wav" \
    --soak "$SOAK" --json "$RES/soak_60min.json" | tee "$RES/soak_60min.log"
fi
if [[ $STRESS != 0 ]]; then
  step "Stress soak ($STRESS min)"
  "$ROOT/build/release/nf_bench" --model "$ROOT/models/dpdfnet2_48khz_hr.nfm" --speech "$ROOT/tests/audio/ref_noisy_48k.wav" \
    --soak "$STRESS" --stress --json "$RES/soak_stress.json" | tee "$RES/soak_stress.log"
fi
step "Report"
"$PY" "$ROOT/benchmarks/scripts/report.py"
ok "open $RES/report.html"
