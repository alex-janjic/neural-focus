# Neural Focus: notes for agents

macOS AU (JUCE 9.0.7, C++20, CMake+Ninja, CLT only, no Xcode) running DPDFNet-2 speech enhancement
synchronously on the audio thread through a custom allocation-free executor.

## Commands
- `./scripts/bootstrap.sh`: pinned deps + model (idempotent). `./scripts/build.sh [release|debug]`.
- `./scripts/test.sh [--quick] [--sanitizers]`, then `./build/release/nf_tests --gtest_filter=...`.
- `./scripts/install.sh` then `./scripts/validate.sh` (auval + `nf_auhost` on the INSTALLED component).
- `./scripts/benchmark.sh [--quality] [--soak N] [--stress-soak N]` regenerates `benchmarks/results/report.html`.
- Python (offline only) lives in `.venv` (uv, Python 3.12). Pins are in `tools/requirements.txt`.

## Invariants (tests enforce these; do not weaken them)
- `NeuralGraph::run`, `DpdfnetEnhancer::processHop` and `AudioEngine::process` must not allocate,
  lock or do I/O (`*AllocationFree*` tests use a dyld malloc interposer).
  Accelerate `cblas_sgemm`/`vDSP_mmul` allocate per call: use `nf::gemm`.
- Reported latency == measured latency, constant across strength and bypass.
  Strength 0 % and bypass are bit-exact delayed input.
- Output must not depend on the host block size (bit-exact across 1…2048 and random blocks).
- Native output must match the Python/ORT reference (`tests/audio/ref_dpdfnet2_python.wav`, > 60 dB).
- Model file checksum is pinned in `models/manifest.json` and checked at CMake time and plug-in load.

## Gotchas
- JUCE exposes float params to AU hosts normalised 0–1 (`nf_auhost` maps percent onto the range).
- When reinstalling while a host has the plug-in loaded, replace the bundle (rm + copy, as
  install.sh does); never overwrite the mapped binary in place.
- A time-constraint thread without an audio workgroup may run on E-cores (~3× slower inference);
  `nf_bench` reports both thread configurations.
- macOS `/bin/bash` is 3.2: no associative arrays in scripts.
- Wave Link must be fully quit and relaunched to rescan AUs. The measured Wave Link engine ran at 44.1 kHz with 512-sample blocks.

See PROGRESS.md for status and docs/ for architecture, research, model selection and performance.
