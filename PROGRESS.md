# Progress

Last updated: 2026-12-07. Status: **v1.0.0 complete**. All phases are done; the only remaining
item is a manual listening check in Wave Link (see "Outstanding").

## Completed
| Phase | Result |
|---|---|
| 1 Research / environment | macOS 27.2.1, M5 Max, CLT only (no Xcode); cmake/ninja/uv installed via brew. docs/RESEARCH.md |
| 2 Candidates + reference inference | DPDFNet-2/-8 (ORT Python streaming port of real_time_demo.py), DeepFilterNet3 (official 0.5.6 binary). benchmarks/scripts/reference.py |
| 3 Quality + performance benchmark | 248-item reproducible set; SI-SDR/STOI/PESQ/DNSMOS/noise reduction/HF. docs/MODEL_SELECTION.md |
| 4 Selection + integration | DPDFNet-2 48 kHz HR; ONNX → .nfm converter (tools/convert_model.py); native allocation-free executor |
| 5 Streaming engine | AudioEngine: chunking, resampling (integer-latency), hop FIFO with proven prefill, aligned dry/wet, bypass, routing, safety |
| 6 AU plug-in | JUCE 9.0.7, aufx/Nfoc/Nfcs, com.neuralfocus.audio, AU_SANDBOX_SAFE, model bundled + SHA-256 checked at load |
| 7 UI | matches the reference design; measured meters, noise-reduction readout and diagnostics panel |
| 8 Tests | 59 GoogleTest tests (unit + integration), nf_auhost harness (53 checks) |
| 9 Reference validation | native vs Python/ORT stream: 126 dB SNR; graph vs ORT C++: 2.4e-7 relative error |
| 10 Optimisation | 1.18 → 0.95 ms per hop (vForce GRU gates, 1×64 GEMV tile, depthwise fast path) |
| 11 Stability | 10-min test, 60-min real-time soak, stress soak, ASan/UBSan/TSan/leaks clean |
| 12 Package / install | dist/Neural-Focus-1.0.0-macOS-arm64.zip + .pkg (ad-hoc signed); installed to ~/Library/Audio/Plug-Ins/Components |
| 13 AU validation | `auval -strict -v aufx Nfoc Nfcs` passes; nf_auhost all checks pass |
| 14 Wave Link | Wave Link 3.5.0: discovered after restart, added to HyperX QuadCast 2 chain, UI opened, processing at 44.1 kHz/512 (0 faults), knob works |
| 15–16 Review + fixes | independent review done; findings and fixes listed below; full rebuild re-validated (59/59 tests, ASan/UBSan 54/54, TSan 9/9, 0 leaks, auval -strict, nf_auhost all pass) |
| 17 Docs / release | README, ARCHITECTURE, RESEARCH, MODEL_SELECTION, PERFORMANCE, TROUBLESHOOTING, notices, CHANGELOG |

## Key technical decisions
- **Synchronous inference on the audio thread, using a custom executor.** ONNX Runtime does
  ~1,700 allocations per run (measured). A worker thread would add a host block of latency on
  top of 60 ms. The executor is allocation-free (tested) and needs 0.95 ms per 10 ms hop.
- **No Accelerate sgemm.** It allocates on every call (measured). Own NEON GEMM instead.
- **Own polyphase resampler**, so the round trip is an integer number of samples and dry/wet
  blending is phase-exact.
- **Strength = latency-aligned dry/wet** (the model authors' attenuation-limit formulation).
  Mapping: α = 10^(−36s/20)·(1−s⁴).
- **Stereo:** one model per instance on routed mono, with silent-channel and anti-phase handling.
- **AGPLv3** (JUCE open-source option). Apache-2.0 model.

## Benchmarks (see docs/PERFORMANCE.md, benchmarks/results/report.html)
- Noisy set: SI-SDR 5.83 → 16.67 dB; PESQ 1.51 → 2.80; STOI 0.859 → 0.926; DNSMOS OVRL 2.37 → 3.11.
- Latency 2879 samples (60.0 ms) at 48 kHz, 2709 (61.4 ms) at 44.1 kHz, 5918 (61.6 ms) at 96 kHz.
- CPU ≈ 9.4 % of one core; RSS +24.6 MB per instance.

## Review findings fixed
- Model loader hardened against malformed files: operator arity, input ids, tensor-size overflow cap
  (2^28), Concat/Transpose/ReduceSum/LayerNorm/MatMul shape checks; converter raises instead of asserting.
- Data races: model failure counter and engine sample rate are atomics (TSan test added).
- Stereo routing gains are delayed by the plug-in latency so a channel switch lines up with the
  delayed audio (regression test `Engine.StereoRoutingFollowsChannelSwitchWithLatencyAlignment`).
- Noise-reduction meter computed per channel-sample; resampler counts dropped outputs (must stay 0).
- `reset()` handles host transport resets; offline renders disable the wall-clock overload fallback;
  model-load exceptions cannot escape into the host; UI warns when the host buffer is too small.

## Outstanding
- **Manual:** speak into the QuadCast 2 in Wave Link (the channel was muted during automated
  verification) and A/B Voice Focus 0 % vs 75 %.
- Optional: disable *Elgato Noise Removal* in the same chain; move Neural Focus first if
  Wave Link allows reordering.
- Not possible without credentials: Developer ID signing and notarization (scripts/package.sh supports both).

## Known issues and limitations
- Latency 60 ms exceeds the 50 ms target (inherent to DPDFNet; DeepFilterNet3 would give 40 ms).
- Host buffers below 128 samples can glitch (inference lands in one callback).
- No meaningful dereverberation; babble is attenuated, not separated.
- The .pkg payload lists AppleDouble entries for the system `com.apple.provenance` attribute;
  they are applied as attributes on install (harmless).

## How to resume
`./scripts/bootstrap.sh && ./scripts/build.sh && ./scripts/test.sh --quick && ./scripts/install.sh && ./scripts/validate.sh`.
To rerun the quality evaluation: `./scripts/benchmark.sh --quality` (downloads ~2 GB of datasets once).
