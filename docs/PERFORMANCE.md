# Performance

Machine: Apple M5 Max, 128 GB, macOS 27.2.1. Release build (`-O3`, arm64, NEON). Raw data:
`benchmarks/results/performance.json`, `soak_60min.json`, `soak_stress.json`,
`au_host_results.json`. Regenerate with `./scripts/benchmark.sh [--soak 60] [--stress-soak 15]`.

## Neural inference (one 10 ms hop: STFT, network, iSTFT)

| Thread | mean | median | p95 | p99 | p99.9 | max | RTF |
|---|---|---|---|---|---|---|---|
| default (high-QoS user thread) | 0.945 ms | 0.929 | 1.039 | 1.310 | 1.752 | 3.511 | 0.095 |
| Mach time-constraint, **no** audio workgroup | 2.751 ms | 2.756 | 3.948 | 4.190 | 6.165 | 28.5 | 0.275 |

- Run-to-run variance: the final rerun on the release build (`performance.log`, 2026-12-07)
  measured mean 0.881 / p99 0.926 / max 1.18 ms on the default thread and mean 3.55 / p99 4.10 /
  max 8.30 ms on the time-constraint thread. The table above is the earlier run; both are real
  measurements, and the time-constraint figures depend on which core cluster the scheduler picks.
- Heap allocations during 30,000 hops: **0** (dyld-interposed malloc counter).
- **Measured inside Wave Link 3.5.0 on this Mac:** 1.28 ms (last hop), 2.29 ms (maximum
  since load) per hop, at 44.1 kHz with 512-sample blocks. Read from the plug-in's diagnostics
  panel.
- The time-constraint row is a pessimistic configuration. A real-time thread that is not part
  of the device's audio workgroup can be scheduled on efficiency cores. Real hosts render
  plug-ins on the CoreAudio IO thread, which belongs to the workgroup. The Wave Link
  measurement (≈1.3 ms) sits close to the default-thread row.
- Optimisation history (`NeuralGraph::runProfiled`):
  - First native version: 1.18 ms.
  - Vectorised GRU gates (vForce) and sigmoid, 1×64 GEMV tile, branch-free depthwise 1-D
    convolution: 0.90 ms.
  - Remaining time splits about evenly between GRU recurrences (27 %), convolutions (28 %)
    and GEMM (25 %).
  - A k-unrolled lane-FMA GEMM tile gave no measurable gain and was reverted.
- Model initialisation: 5.2 ms. Memory: +24.6 MB RSS per instance (10.3 MB weights, 5.6 MB
  activations, 1.2 MB pre-transposed weights, rest allocator/FFT).
- Core ML / GPU / ANE were not used. CPU inference already has more than 10× headroom, and
  nothing requires a GPU.

## Audio callback cost (`AudioEngine::process`, stereo, Voice Focus 75 %)

The callback that completes a 10 ms hop carries the inference. Other callbacks only copy and
filter.

| Rate | Block | Period ms | Mean ms | p99 ms | Max ms | CPU % of one core | Latency |
|---|---|---|---|---|---|---|---|
| 48 kHz | 64 | 1.33 | 0.125 | 0.981 | 2.558 | 9.40 | 2879 (60.0 ms) |
| 48 kHz | 128 | 2.67 | 0.250 | 0.990 | 1.106 | 9.37 | 2879 (60.0 ms) |
| 48 kHz | 256 | 5.33 | 0.498 | 0.993 | 1.107 | 9.33 | 2879 (60.0 ms) |
| 48 kHz | 480 | 10.00 | 0.948 | 1.107 | 1.697 | 9.47 | 2879 (60.0 ms) |
| 48 kHz | 512 | 10.67 | 1.018 | 1.948 | 3.039 | 9.53 | 2879 (60.0 ms) |
| 48 kHz | 1024 | 21.33 | 2.009 | 2.926 | 3.032 | 9.41 | 2879 (60.0 ms) |
| 96 kHz | 64 | 0.67 | 0.064 | 0.967 | 1.543 | 9.52 | 5918 (61.6 ms) |
| 96 kHz | 128 | 1.33 | 0.128 | 1.000 | 1.565 | 9.60 | 5918 (61.6 ms) |
| 96 kHz | 256 | 2.67 | 0.256 | 1.023 | 1.215 | 9.60 | 5918 (61.6 ms) |
| 96 kHz | 480 | 5.00 | 0.473 | 1.003 | 1.210 | 9.46 | 5918 (61.6 ms) |
| 96 kHz | 512 | 5.33 | 0.505 | 1.016 | 1.137 | 9.48 | 5918 (61.6 ms) |
| 96 kHz | 1024 | 10.67 | 1.010 | 1.917 | 2.018 | 9.47 | 5918 (61.6 ms) |
| 44.1 kHz | 64 | 1.45 | 0.136 | 0.973 | 1.134 | 9.39 | 2709 (61.4 ms) |
| 44.1 kHz | 128 | 2.90 | 0.272 | 0.984 | 1.073 | 9.38 | 2709 (61.4 ms) |
| 44.1 kHz | 256 | 5.80 | 0.545 | 1.002 | 1.065 | 9.38 | 2709 (61.4 ms) |
| 44.1 kHz | 480 | 10.88 | 1.022 | 1.915 | 2.091 | 9.39 | 2709 (61.4 ms) |
| 44.1 kHz | 512 | 11.61 | 1.091 | 1.948 | 2.095 | 9.40 | 2709 (61.4 ms) |
| 44.1 kHz | 1024 | 23.22 | 2.180 | 2.925 | 2.988 | 9.39 | 2709 (61.4 ms) |

Buffer under/overruns: 0 in every configuration. **Small-buffer limitation:** at 64 samples
(48 kHz) and 64–128 samples (96 kHz), p99 approaches or exceeds the callback period. Those
callbacks carry a whole hop of inference, so hosts at those settings may glitch.
**Recommendation: ≥128 samples at 48 kHz, ≥256 at 96 kHz.**

## Latency

| | 44.1 kHz | 48 kHz | 96 kHz |
|---|---|---|---|
| Model algorithmic (window + 4 hops in-graph), hop-synchronous | 2205 | 2400 | 4800 |
| Hop buffering for arbitrary block sizes (proven worst case) | 440 | 479 | 958 |
| Resampler round trip | 64 | 0 | 160 |
| **Total reported = measured** | **2709 (61.43 ms)** | **2879 (59.98 ms)** | **5918 (61.65 ms)** |

Measured by sub-sample cross-correlation in `EngineRate.ReportedLatencyMatchesMeasuredDelay`
(error < 0.001 samples). The installed AU also passes the bit-exact delayed-input check in
`nf_auhost` at all three rates.
Target "ideally < 30 ms / max 50 ms": **not met**. See MODEL_SELECTION.md for the trade-off.

## Stability

### 60-minute real-time soak
`nf_bench --soak 60`: 48 kHz stereo, 512-sample callbacks paced in real time on a time-constraint
thread (the pessimistic E-core configuration above), noisy speech, Voice Focus 75 %.

Measured 2026-12-07 on the final build (`benchmarks/results/soak_60min.json`):

| Metric | Value |
|---|---|
| Duration | 3599.8 s wall clock, 337,500 callbacks, 360,000 model hops |
| Callback time | mean 3.43 ms, median 3.29, p99 6.71, p99.9 7.84, **max 8.37 ms** (deadline 10.67 ms) |
| Deadline misses | **0** |
| Max single hop | 4.91 ms |
| Underruns / overruns / overload fallbacks / model faults / non-finite | 0 / 0 / 0 / 0 / 0 |
| RSS | 46.4 MB, flat for all 120 samples taken every 30 s; 49.1 MB after the run's final statistics pass (benchmark-side sorting, not the engine) |

This is the slow E-core thread configuration; on the default thread configuration, callbacks are about 3× faster.

### Stress soak (all cores busy + memory churn)
`nf_bench --soak 15 --stress`: one busy thread per core; every fourth thread repeatedly allocates
and touches 64–70 MB.

Measured 2026-12-07 (`benchmarks/results/soak_stress.json`):

| Metric | Value |
|---|---|
| Duration | 899.9 s, 84,375 callbacks, 90,000 hops |
| Callback time | mean 1.33 ms, p99 2.62, p99.9 2.81, **max 3.13 ms** |
| Deadline misses | **0**; underruns, overruns, fallbacks, faults and non-finite samples: 0 |
| RSS | 2436 MB process-wide, which is the stress threads' deliberate memory churn; it stayed constant from t = 30 s to the end |

Callbacks were faster under stress than idle. With every core loaded, the scheduler keeps the
cluster at P-core performance levels and does not park the audio thread on an efficiency core.
This matches the E-core finding above.

### Other stability evidence
- 10-minute continuous stream test (60,000 hops, random block sizes, overload protection on):
  0 underruns, overruns or non-finite samples; maximum hop 3.2 ms.
- AddressSanitizer + UndefinedBehaviorSanitizer: 54/54 tests clean (allocation-counting tests
  excluded because ASan replaces malloc). ThreadSanitizer: concurrency and lifecycle tests clean.
  macOS `leaks`: 0 leaks.
