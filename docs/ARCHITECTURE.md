# Architecture

## Overview

```
Audio Unit host (Wave Link, Logic, …)
   │  arbitrary block sizes (1 … 4096), 44.1 / 48 / 96 kHz, mono or stereo
   ▼
NeuralFocusProcessor::processBlock            src/plugin/PluginProcessor.cpp
   ▼
AudioEngine::process                          src/audio/AudioEngine.cpp
   │  split into ≤128-sample chunks (nothing depends on the host block size)
   ├─ input sanitising (NaN/Inf → 0) + input meter
   ├─ channel routing → mono model input  (stereo: see "Stereo behaviour")
   ├─ dry path: per-channel integer DelayLine of exactly `latency` samples
   └─ neural path:
        host rate ──PolyphaseResampler──► 48 kHz         src/audio/Resampler.cpp
        480-sample hop accumulator
        DpdfnetEnhancer::processHop (synchronous)        src/inference/DpdfnetEnhancer.cpp
          sliding 960 window × Vorbis → vDSP real DFT (481 bins)
          NeuralGraph::run  (DPDFNet-2: normalisation, mask, deep filter, GRU state)
          validity check → state feedback / fallback mixing
          inverse DFT × Vorbis → 50 % overlap-add → 480 samples
        48 kHz ──PolyphaseResampler──► host rate
        SPSC FIFO primed with `prefill` zeros (proven worst-case hop buffering)
   ├─ latency-aligned mix: out = α·dry + (1−α)·routing·wet      (α from Voice Focus)
   ├─ bypass cross-fade (20 ms) between processed and dry (same latency)
   └─ output safety (non-finite → dry, clamp ±8) + output meter + reduction estimate
   ▼
host
```

## Neural inference

### Model and format
The pinned ONNX file (`models/manifest.json`) is converted offline by `tools/convert_model.py`
into `.nfm`, a static-shape program for the native executor:

- ONNX shape inference with every dimension required static.
- Constant folding of everything that does not depend on the inputs (via
  `onnx.reference`).
- View ops (Reshape/Squeeze/Unsqueeze/Flatten/Identity) become zero-copy aliases.
- `Gather(scalar)` and `Split` are lowered to strided `Slice`; `Pow(x, 2)` becomes `Square`.
- All attributes and constant operands are resolved into integer/float parameter lists.

The output is deterministic (checksummed in the manifest) and the weights are copied
bit-for-bit.

### Executor (`src/inference/NeuralGraph.cpp`)
- `load()` parses with bounds checks and rejects malformed, truncated or unsupported images.
  Corrupted-image fuzzing is in the tests. It validates every node's shapes, plans one arena
  for all activations, pre-transposes constant GEMM/GRU weights, sizes one shared scratch
  buffer and runs one warm-up pass.
- `run()` executes 541 nodes (20 op kinds: element-wise with broadcasting, ReduceSum, Slice,
  Concat, Transpose, Pad, Conv2D incl. depthwise and im2col, MatMul, Gemm, LayerNorm,
  bidirectional GRU with `linear_before_reset`).
- The hot loops are a NEON GEMM (`Gemm.cpp`; 4×16 and 1×64 register tiles), a NEON GEMV,
  vForce `vvexpf`/`vvtanhf` and `vDSP_dotpr`. Accelerate's `cblas_sgemm`/`vDSP_mmul` are not used
  because they allocate on every call (measured).
- **Real-time property:** `run()` performs no allocation, locking, system call or I/O. This is
  verified by `NeuralGraph.RunIsAllocationFreeAndDeterministic` with a dyld-interposed malloc
  counter.

### Pre/post-processing (`DpdfnetEnhancer`)
These steps match `real_time_demo.py` exactly:
- Vorbis window `w[n] = sin(π/2·sin²(π(n+½)/960))`.
- Un-normalised rFFT (vDSP forward is 2×DFT, so it is scaled by ½).
- irFFT with 1/N.
- Window again, then OLA where w² sums to 1.

Recurrent state is a single vector (56,436 floats). It is initialised from the model metadata
(`erb_norm_init`, `spec_norm_init`), fed back every hop and reset by `reset()`.

Validation:
- `OnnxParity.*`: per-frame comparison of the graph against ONNX Runtime C++ on real speech.
  Relative error 2.4e-7.
- `Reference.NativeEngineMatchesPythonReference`: whole engine against the Python/ORT reference
  stream. 126 dB SNR, maximum error 4.6e-7.

## Threading model

| Thread | Work |
|---|---|
| Host audio thread | `processBlock` → `AudioEngine::process`, including neural inference (synchronous) |
| Message thread | construction (model load + checksum), `prepareToPlay` (allocation), editor, 30 Hz UI timer |
| Host automation | parameter writes (JUCE atomics) |

The audio thread shares only lock-free atomics with the rest: APVTS raw parameter values,
`EngineStats`. ThreadSanitizer is run on a test that reproduces this pattern.

**Why synchronous inference rather than a worker thread.** ONNX Runtime was measured at
~1,700 allocations per run, so it was ruled out for the audio thread. A worker thread would
then be required, and it cannot return a hop before the callback after the one that completed
it, so it adds a full host block on top of the model's latency (60 ms + 10.7 ms at 512
samples). The native executor is allocation-free and takes 0.95 ms per 10 ms hop (p99 1.3 ms),
so running it inline adds no latency. The only cost is that the callback containing a hop
boundary carries that 1 ms. Consequence: hosts with very small buffers can glitch. At 64 samples
and 96 kHz the period is 0.67 ms, so use ≥128-sample buffers (see TROUBLESHOOTING). Wave Link
was measured using 512-sample blocks.

## Buffer and latency management

Total reported latency, identical for every strength and bypass state:

```
L = resampler round trip + 2400·(fs/48000) + prefill
```

| Rate | Resampler | Model (hop-sync) | Prefill | **Total** |
|---|---|---|---|---|
| 44.1 kHz | 64 | 2205 | 440 | **2709 samples = 61.4 ms** |
| 48 kHz | 0 | 2400 | 479 | **2879 samples = 60.0 ms** |
| 96 kHz | 160 | 4800 | 958 | **5918 samples = 61.6 ms** |

- **Prefill** is the exact worst-case shortage of hop output for arbitrary block sizes. At
  prepare time the engine simulates the converters with 1-sample blocks, the finest possible
  granularity, which bounds every other block pattern. The FIFO is primed with that many zeros.
  Tests confirm zero underruns and overruns for block sizes 1…2048, random block sequences and
  10-minute streams.
- **Resampler round trips are integers by construction.** 96 kHz uses linear-phase filters of
  N = 161 taps each way (round trip N−1). 44.1 kHz uses N = 160·64+1 at the 7.056 MHz virtual
  rate (round trip (N−1)/160). So the dry `DelayLine` is an exact integer delay, and blending
  is phase-coherent, verified by `EngineRate.WetPathIsAlignedWithDryPath`.
- The reported latency is checked against measurement by
  `EngineRate.ReportedLatencyMatchesMeasuredDelay` (cross-correlation, error < 0.001 samples)
  and, through the installed AU, by `nf_auhost` (bit-exact at 0 %).

## Sample-rate conversion
`PolyphaseResampler` is a Kaiser-windowed sinc (β = 9) polyphase filter for rational ratios.
Phases are stored reversed for `vDSP_dotpr` over a mirrored history ring. It is allocation-free
after `configure()` and bit-identical regardless of input chunking.

| Rate | Measured passband round-trip SNR | Alias / image rejection |
|---|---|---|
| 96 kHz | > 50 dB (0.4–16 kHz) | 30 kHz alias < −70 dB |
| 44.1 kHz | > 50 dB (0.4–16 kHz) | 23 kHz image < −60 dB |

Other rates (22.05, 88.2, 176.4, 192 kHz) are refused by `prepare()`. The plug-in then passes
audio through unprocessed with zero latency and the UI shows "Unsupported sample rate".

## Voice Focus (strength) and blending
The control maps to the dry share α. This is the model authors' attenuation-limit formulation,
applied in the time domain with exact latency alignment:

```
α(s) = 10^(−36·s/20) · (1 − s⁴)
```

| Strength | α | Limit on noise reduction |
|---|---|---|
| 0 % | 1 | none: bit-exact delayed input |
| 25 % | ≈0.35 | ≈ −9 dB |
| 50 % | ≈0.12 | ≈ −19 dB |
| 75 % (default) | ≈0.030 | ≈ −30 dB |
| 100 % | 0 | model output only |

Measured noise reduction: 8.9 / 17.9 / 27.5 / 39.6 dB at 25 / 50 / 75 / 100 %. Strength is
smoothed per sample with a 30 ms one-pole.

## Stereo behaviour
Wave Link presents microphones as stereo. The model runs **once** per instance on a mono
signal derived from a routing analysis (0.4 s energy and correlation window, 20 ms smoothed
transitions):

| Input | Model input | Wet output |
|---|---|---|
| Identical or correlated channels (normal mic) | (L+R)/2 | both channels |
| One channel ≥30 dB quieter (mic on one side) | the active channel | active channel only; silent channel stays silent |
| Anti-phase (corr < −0.5) | (L−R)/2 | L, and −wet on R (polarity preserved, no cancellation) |

The dry share (strength < 100 %) always uses each channel's own delayed signal. So dual-mono
input stays bit-identical between channels, and the CPU cost does not double.

## Failure recovery
- **Non-finite or exploding model output** (NaN/Inf or |X| > 1e6):
  1. Recurrent state resets.
  2. For 8 hops (80 ms) the output spectrum is the latency-aligned input spectrum X[t−4]
     instead of the model's.
  3. The model then fades back in over 4 hops.
  The STFT overlap gives a smooth 10 ms crossfade at each switch. Covered by
  `Enhancer.RecoversFromInferenceFailure`.
- **Missing or corrupt model** (checksum verified at load): the processor still runs. The
  engine passes the aligned input (same latency) and the UI shows "Model unavailable".
- **Overload:** if three consecutive hops each take > 5 ms (50 % of real time), the model is
  bypassed through the same aligned fallback for 2 s and then re-warmed.
- **Host bypass / power button** cross-fade 20 ms to the dry path with the same latency. The
  model is skipped while fully bypassed (no CPU) and re-warmed on return.
- **Hostile input** (NaN/Inf/1e6) is sanitised. Output is clamped to ±8 (+18 dBFS) only as a
  last-resort speaker guard.

## Plug-in lifecycle
- **Constructor (message thread):** locate `Contents/Resources` via `dladdr` (works for any
  install location), read and SHA-256-verify the 10 MB model, build the executor (≈5 ms measured
  for the build step). Never on the audio thread.
- **`prepareToPlay`:** configure resamplers, compute prefill and latency, allocate,
  `setLatencySamples()`.
- **`processBlock` / `processBlockBypassed`:** real-time path.
- **Destruction:** standard RAII. The editor stops its timer before destruction; the
  LookAndFeel is detached first.
- **State:** APVTS XML (`strength`, `bypass`, plug-in version). Parameter IDs carry version
  hint 1 for stable automation.

## Parameters
| ID | Name | Range | Default | Notes |
|---|---|---|---|---|
| `strength` | Voice Focus | 0–100 % (AU hosts see 0–1 normalised, text "75%") | 75 % | smoothed 30 ms |
| `bypass` | Bypass | bool | off | host bypass parameter (`getBypassParameter`); also the power button |

## Testing strategy
- **Unit tests:** ring buffer (including a 2M-item concurrent test), delay line, resampler
  (round trip, chunk invariance, aliasing), GEMM vs naive, executor (allocation-free,
  deterministic, corrupt/missing/truncated images, checksum), enhancer (perfect
  reconstruction, allocation-free, silence/low-level/clipping/NaN, fault recovery, reset,
  repeated init), engine (bit-exact 0 %, measured vs reported latency, dry/wet alignment, block
  sizes 1…2048 and random, mono/stereo routing, multiple instances, bypass and strength
  smoothness, allocation-free, hostile input, reset).
- **Integration tests:** native vs ONNX Runtime per frame; native vs Python reference stream;
  SI-SDR improvement on noisy speech and preservation of clean speech; 10-minute stream;
  repeated prepare across rates; abrupt onsets and level extremes; concurrent UI and automation
  (TSan).
- **Installed-AU tests:** `auval -strict`; `nf_auhost` (AudioToolbox host). It covers discovery,
  latency at 3 rates × 2 layouts, bit-exact alignment with random block sizes, host bypass,
  real noise reduction, automation, ClassInfo state, 4 concurrent instances, the Cocoa view,
  and 10 load/unload cycles.
- **Sanitizers:** ASan+UBSan and TSan configurations (`./scripts/test.sh --sanitizers`); macOS
  `leaks`.
- **Performance and stability:** `nf_bench` (hop percentiles, callback costs, CPU, memory),
  60-minute real-time soak, and a stress soak with all cores busy plus memory churn.
- **Quality:** the 248-item evaluation above for candidates and the production engine at each
  strength.
