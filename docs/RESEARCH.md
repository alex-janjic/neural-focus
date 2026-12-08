# Research findings

Research carried out 2026-12-07 on this machine (macOS 27.2.1, Apple M5 Max, Command Line Tools
only, CMake 4.5.1, Ninja 1.13.2). Every claim below was checked against source files, published
artefacts or a local experiment; experiment results are marked *measured*.

## Elgato Wave Link (host)

Sources: docs.elgato.com/wave-link/audio-effects/getting-started and /packaging.

- On macOS Wave Link loads **Audio Units only** ("VST formats are not supported on Mac").
- Plug-ins "must support sample rates of 48 kHz and 96 kHz".
- "The maximum block size on Mac is not fixed and can vary, even between calls of your
  plugin's process method." → nothing may assume a host block size.
- Distribution: a single `.component`, or a `.pkg`/`.app` installer; a zip may contain only
  `.component` files (or one installer) at its root. `scripts/package.sh` follows this.
- Channel layout, latency handling, UI and signing are not specified. Discovery is normal AU
  registration; Wave Link scans at launch, so it must be restarted after installing.
- Wave Link 3.2+ no longer runs sandboxed, but 3.1 release notes mention a crash with
  non-sandbox-safe AUs, so the plug-in sets `AU_SANDBOX_SAFE` and keeps every resource inside
  its own bundle.
- *Measured in Wave Link 3.5.0 on this Mac:* the engine ran at **44.1 kHz with 512-sample
  blocks** (main output: Bluetooth headphones). The microphone channel is presented in stereo.
  The 44.1 kHz support was therefore required in practice.

## JUCE

- Latest release **9.0.7** (`ae9ad0d7bc5f7a96d11c69b23c1560132aadb99a`, 2026-12-07). Licence:
  AGPLv3 **or** commercial JUCE 9 EULA. Neural Focus is published under AGPLv3; a closed-source
  distribution would need a commercial JUCE licence.
- CMake ≥ 3.22; works with CMake 4.5 and Ninja using Command Line Tools only (no Xcode).
  *Measured:* `examples/CMake/AudioPlugin` built 60/60 steps as AU after enabling the
  `add_subdirectory(JUCE)` line.
- Without `CMAKE_OSX_DEPLOYMENT_TARGET` the binary requires the build machine's macOS (27.2);
  the project pins 13.0.
- `PLUGIN_CODE` must have exactly one upper-case letter (`Nfoc`), manufacturer code at least
  one (`Nfcs`). Non-discrete float parameters are exposed to AU hosts normalised 0–1 with
  text conversion (`juce_audio_plugin_client_AU_1.mm`), e.g. "75%".
- Latency is reported with `setLatencySamples()`; the AU wrapper publishes it as
  `kAudioUnitProperty_Latency` (*measured* via `nf_auhost`).

## ONNX Runtime

- Latest **1.32.0** (`onnxruntime-osx-arm64-1.32.0.tgz`, SHA-256
  `8ddca23f…c043`), MIT, dynamic library only, CoreML EP included.
- *Measured:* one `Session::Run` of DPDFNet-2 with pre-bound I/O performs **~1,680 heap
  allocations** (DPDFNet-8: ~3,590), counted with a dyld-interposed `malloc`. ORT therefore
  cannot run on the audio thread. A worker thread would add at least one host block of latency
  on top of the model's own (see ARCHITECTURE.md §Threading). ORT is used only as the reference
  in tests.
- *Measured:* Apple Accelerate `cblas_sgemm` and `vDSP_mmul` also perform one allocation per call
  for M > 1, so they are not used on the audio thread. `vDSP_DFT_Execute`, `vvexpf`, `vvtanhf`,
  `vDSP_dotpr` and `cblas_sgemv` performed none.
- Core ML / BNNSGraph was not adopted. The native executor already runs DPDFNet-2 at RTF ≈ 0.09 on
  one core with zero allocations, and an Apple Silicon accelerator path would add conversion
  risk (ONNX → Core ML) for no audio-thread benefit.

## DPDFNet (Ceva-IP)

- Code https://github.com/ceva-ip/DPDFNet (`9bd9844a`), weights
  https://huggingface.co/Ceva-IP/DPDFNet (revision `dd6818d0…`). **Apache-2.0 for both.**
- Every published ONNX file is a **stateful one-frame streaming graph**: inputs `spec`
  `[1,1,481,2]` and `state_in` `[56436]` (DPDFNet-2) or `[90228]` (DPDFNet-8); outputs
  `spec_e` and `state_out`. The initial state is zeros plus the `erb_norm_init` /
  `spec_norm_init` vectors from the model metadata.
- DSP outside the graph (matches `real_time_demo.py`): 960-sample window, hop 480, Vorbis
  window, un-normalised 960-point rFFT, then the graph, then irFFT (1/N), window and 50 % OLA
  (w²+w²=1). Magnitude normalisation, masks and the 5-tap deep filter (order 5, lookahead 2)
  run inside the graph.
- Hop-synchronous latency **2400 samples (50 ms)**: 1 hop of framing + 4 hops inside the graph.
  The README's "~10–20 ms" ignores the in-graph delay.
- The ops used are static-shape (Conv, GRU, Gemm, MatMul, LayerNorm, element-wise ops, slicing),
  so they are suitable for a small native executor.
- The attenuation limit is offline-only in the repo: `out = α·noisy[t−4] + (1−α)·enhanced[t]`.
  The live demo mixes without delay compensation; Neural Focus does not copy that.
- Published metrics cover only the 16 kHz models. They favour DPDFNet over DeepFilterNet3 on
  low-SNR sets, with compute 4–12× higher.

## DeepFilterNet3

- https://github.com/Rikorose/DeepFilterNet (v0.5.6, `978576aa`), MIT OR Apache-2.0 (code and
  weights).
- Official ONNX export = three graphs (`enc`, `erb_dec`, `df_dec`) whose GRU state and
  convolution history are **not** exposed. Calling them per frame resets state every frame, so
  real-time use needs tract's pulsed mode (Rust `libDF`), a re-export (e.g. the torchDF fork:
  single graph with 45,304-float state, requires torch 1.13–2.1) or a third-party conversion.
- Latency **30 ms** hop-synchronous (480 OLA + 2 frames lookahead), i.e. 40 ms with arbitrary
  host blocks. The low-latency variant has no lookahead (10 ms) but larger, slower networks.
- The `libDF` C API and LADSPA plug-in allocate and block on the calling thread. The LADSPA
  plug-in sleep-polls a worker, which is not real-time safe.
- Reference used here: the official `deep-filter` 0.5.6 aarch64 binary (SHA-256 `4601e7f4…`),
  run with `-D` (delay compensation).

## Resampling

Libraries considered: r8brain-free-src (MIT), libsamplerate (BSD-2), speexdsp (BSD) and JUCE
built-ins. A small in-house Kaiser-windowed polyphase resampler (`src/audio/Resampler.cpp`) was
chosen. It was not a quality compromise (passband SNR > 50 dB, alias rejection > 70 dB,
*measured* in tests). The reason is that its exact linear-phase group delay can be designed so
the 44.1/96 kHz round trip is an **integer number of host samples**. That keeps dry/wet blending
phase-coherent and the reported latency exact.

## Other native integrations (not audited, listed in DPDFNet COMMUNITY.md)

obs-dpdfnet (C++/ORT), Outsidepro Arts VST3, JenyaDereverb2 (VST3/AU), HushMic (Rust),
sherpa-onnx and iky1e Core ML conversions. None was reused: all rely on ORT/Core ML calls on
the audio thread or on worker threads with extra buffering, which conflicts with this project's
real-time requirements.
