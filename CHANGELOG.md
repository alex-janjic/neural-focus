# Changelog

## 1.0.0 (2026-12-07)

First release.

- Audio Unit effect `aufx Nfoc Nfcs` ("Neural Focus"), bundle id `com.neuralfocus.audio`, arm64,
  macOS 13+.
- DPDFNet-2 48 kHz HR pretrained model (Apache-2.0) running on a native, allocation-free inference
  engine on the audio thread. Validated against ONNX Runtime and the official Python streaming
  algorithm.
- 44.1 / 48 / 96 kHz with integer-latency polyphase resampling; mono and stereo, with analysed
  routing for stereo; arbitrary and changing block sizes.
- Voice Focus control (0–100 %, default 75 %): latency-aligned, smoothed blend with the original.
  Power and host bypass with constant latency and a 20 ms crossfade.
- Exact latency reporting (2879 samples at 48 kHz).
- Failure recovery: aligned fallback on model faults, overload protection, missing or corrupt
  model detection by SHA-256.
- UI: Voice Focus knob and slider, power/status, measured input/output meters, measured
  noise-reduction readout, model/latency/version footer and a diagnostics panel.
- Tooling: pinned bootstrap, build/test/benchmark/validate/install/uninstall/package scripts,
  59 automated tests, sanitizer configurations, native AU host harness, evaluation pipeline and
  HTML report.
